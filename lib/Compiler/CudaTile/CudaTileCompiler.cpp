// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Compiler/CudaTile/CudaTileCompiler.h"

#include "tensor_ir/Artifact/TensorIRArtifact.h"
#include "tensor_ir/Compiler/CudaTile/CudaTileFrontend.h"
#include "tensor_ir/Compiler/CudaTile/Pipelines.h"
#include "tensor_ir/Dialect/TensorIR.h"
#include "tensor_ir/Runtime/HostRuntimeAbi.h"
#include "tensor_ir/Support/Status.h"
#include "tensor_ir/Support/TileIRAssembly.h"

#include "mlir/Pass/PassManager.h"
#include "mlir/Support/Timing.h"

#include "llvm/ADT/SmallString.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"

#include "cuda_tile/Bytecode/Writer/BytecodeWriter.h"
#include <cassert>
#include <optional>

static std::string createUniqueReproducerDir(const std::string &dir) {
  auto stripTrailingSlash = [](llvm::SmallString<128> &path) {
    while (path.size() > 1 && llvm::sys::path::is_separator(path.back())) {
      path.pop_back();
    }
  };

  if (dir.empty()) {
    return {};
  }

  llvm::SmallString<128> reproducerPath(dir);
  if (auto ec = llvm::sys::fs::make_absolute(reproducerPath)) {
    llvm::errs() << "failed to read the absolute path for mlir reproducer: "
                 << ec.message() << "\n";
    return {};
  }

  stripTrailingSlash(reproducerPath);
  if (auto ec = llvm::sys::fs::create_directories(
          llvm::sys::path::parent_path(reproducerPath))) {
    llvm::errs() << "failed to create the parent directory for mlir "
                    "reproducer: "
                 << ec.message() << "\n";
    return {};
  }

  llvm::SmallString<128> uniqueReproducerDir;
  if (auto ec = llvm::sys::fs::createUniqueDirectory(reproducerPath,
                                                     uniqueReproducerDir)) {
    llvm::errs() << "failed to create a unique directory for mlir reproducer: "
                 << ec.message() << "\n";
    return {};
  }
  return std::string(uniqueReproducerDir);
}

namespace mlir::nv_tensor_ir::backend::cuda_tile {

bool CudaTileCompiler::canCompile(mlir::ModuleOp module,
                                  const CompilerInvocation &options) const {
  if (!options.validate().ok()) {
    return false;
  }
  return compiler::cuda_tile::isCudaTileFrontendSupported(module, options);
}

StatusOr<std::unique_ptr<::tensor_ir::rt::TensorIRArtifact>>
CudaTileCompiler::compile(mlir::ModuleOp module,
                          const CompilerInvocation &options) {
  TIR_RETURN_IF_ERROR(options.validate());

  CompilerInvocation effectiveInvocation = options;
  effectiveInvocation.debug.reproducerDir =
      createUniqueReproducerDir(options.debug.reproducerDir);

  const auto &debug = effectiveInvocation.debug;
  mlir::DefaultTimingManager timingManager;
  timingManager.setEnabled(debug.enableTiming);
  auto timing = timingManager.getRootScope().nest("compile");
  std::function<void(mlir::ModuleOp)> onTensorIRReady;
  auto frontendOr = compiler::cuda_tile::lowerTensorIRToCudaTile(
      module, effectiveInvocation, &timing, std::move(onTensorIRReady));
  if (failed(frontendOr)) {
    return Status::CompilationError(
        "Failed to lower TensorIR to CudaTile dialect");
  }
  compiler::cuda_tile::CudaTileFrontendResult frontend = std::move(*frontendOr);

  std::string remarksYaml;
  llvm::SmallVector<char, 0> tileirBytecode;
  TIR_ASSIGN_OR_RETURN(
      auto bytecodeVersion,
      resolveBytecodeVersion(options.cudaTile.bytecodeVersion));
  llvm::raw_svector_ostream os(tileirBytecode);
  if (failed(mlir::cuda_tile::writeBytecode(os, frontend.cudaTileModule,
                                            bytecodeVersion))) {
    return Status::CompilationError("Failed to write tile-ir bytecode");
  }

  if (!debug.dumpTileIRBCPath.empty()) {
    std::error_code ec;
    llvm::raw_fd_ostream bcOs(debug.dumpTileIRBCPath, ec,
                              llvm::sys::fs::OF_None);
    if (ec) {
      llvm::errs() << "Warning: cannot dump Tile IR bytecode to '"
                   << debug.dumpTileIRBCPath << "': " << ec.message() << "\n";
    } else {
      bcOs.write(tileirBytecode.data(), tileirBytecode.size());
    }
  }

  auto compiledTarget = options.getKernelSmTarget();
  if (failed(compiledTarget)) {
    return Status::InvalidArgument("Invalid target SM '" +
                                   options.deviceTarget.kernelTarget + "'");
  }
  ::tensor_ir::rt::DeviceImage binary = ::tensor_ir::rt::TileIRBytecode{
      std::move(tileirBytecode), bytecodeVersion};
  TIR_ASSIGN_OR_RETURN(auto filters,
                       resolveRemarkFilters(options.optimizationRemarks));
  if (options.cudaTile.artifactKind == ArtifactKind::Cubin ||
      filters.isEnabled()) {
    const auto &tileirBinary =
        std::get<::tensor_ir::rt::TileIRBytecode>(binary);
    llvm::raw_string_ostream remarksStream(remarksYaml);
    auto assemblyTiming = timing.nest("Assemble CUDA Tile bytecode");
    TIR_ASSIGN_OR_RETURN(
        auto cubin, assembleTileIRToCubin(tileirBinary.bytes, *compiledTarget,
                                          bytecodeVersion, options,
                                          remarksStream, assembler_));
    if (cubin && options.cudaTile.artifactKind == ArtifactKind::Cubin) {
      binary = ::tensor_ir::rt::Cubin{std::move(*cubin)};
    }
  }

  std::optional<::tensor_ir::rt::HostModule> hostModule;
  std::string entrypointName = frontend.runtimeKernelName;
  if (options.getEffectiveHostTarget() == HostTarget::Native) {
    auto object = (*frontend.module)
                      ->getAttrOfType<DenseI8ResourceElementsAttr>(
                          TensorIRDialect::getNativeObjectAttrName());
    auto entries = (*frontend.module)
                       ->getAttrOfType<ArrayAttr>(
                           TensorIRDialect::getNativeEntrypointsAttrName());
    auto triple = (*frontend.module)
                      ->getAttrOfType<StringAttr>(
                          TensorIRDialect::getNativeTripleAttrName());
    auto bytes = object ? object.tryGetAsArrayRef() : std::nullopt;
    llvm::SmallVector<std::string> launchEntries;
    if (entries) {
      for (Attribute entry : entries) {
        auto name = dyn_cast<StringAttr>(entry);
        if (name && name.getValue().starts_with(TENSOR_IR_HOST_ENTRY_PREFIX)) {
          launchEntries.push_back(name.str());
        }
      }
    }
    if (!triple || !bytes || bytes->empty() || launchEntries.size() != 1) {
      return Status::CompilationError(
          "Native host object or entry symbol is missing");
    }
    entrypointName = launchEntries.front();
    hostModule = ::tensor_ir::rt::HostModule{
        llvm::SmallVector<char, 0>(bytes->begin(), bytes->end()),
        TENSOR_IR_HOST_ABI_VERSION_1, triple.str()};
  }

  std::optional<std::array<int32_t, 3>> staticGrid;
  if (!frontend.useRuntimeGrid) {
    staticGrid = compiler::cuda_tile::computeStaticGridSize(frontend);
  }
  return ::tensor_ir::rt::TensorIRArtifact::create(
      frontend.runtimeKernelName, frontend.entryFunctionName, std::move(binary),
      *compiledTarget, std::move(frontend.argLayout), staticGrid,
      frontend.usesPDL, std::move(hostModule), std::move(entrypointName),
      std::move(remarksYaml));
}

//===----------------------------------------------------------------------===//
// CudaTileCompiler — analyzeModule
//===----------------------------------------------------------------------===//

StatusOr<std::vector<::tensor_ir::TileCandidate>>
CudaTileCompiler::analyzeModule(mlir::ModuleOp module,
                                const CompilerInvocation &opts) {
  TIR_RETURN_IF_ERROR(opts.validate());
  llvm::SmallVector<mlir::nv_tensor_ir::GraphOp> graphOps;
  module.walk([&](mlir::nv_tensor_ir::GraphOp g) { graphOps.push_back(g); });
  if (graphOps.size() != 1) {
    return Status::CompilationError(
        "analyzeModule: expected exactly one graph op, got " +
        std::to_string(graphOps.size()));
  }
  mlir::nv_tensor_ir::GraphOp graphOp = graphOps.front();

  bool hasTileHint =
      !opts.codegen.tileSize.empty() ||
      graphOp->hasAttr(
          mlir::nv_tensor_ir::TensorIRDialect::getTileSizeAttrName()) ||
      graphOp->hasAttr(
          mlir::nv_tensor_ir::TensorIRDialect::getTileCandidatesAttrName());
  if (opts.cudaTile.maxTileCandidates <= 0 && !hasTileHint) {
    return Status::CompilationError(
        "analyzeModule: maxTileCandidates must be > 0 or tile hint provided");
  }

  mlir::PassManager pm(module->getContext());
  TIR_RETURN_IF_ERROR(buildGraphAnalysisPipeline(pm, opts));
  if (failed(pm.run(module))) {
    return Status::CompilationError(
        "analyzeModule: graph analysis pipeline failed");
  }

  if (!opts.codegen.tileSize.empty()) {
    return std::vector<::tensor_ir::TileCandidate>{};
  }

  auto candidatesAttr = graphOp->getAttrOfType<mlir::ArrayAttr>(
      mlir::nv_tensor_ir::TensorIRDialect::getTileCandidatesAttrName());
  auto tileSizeAttr = graphOp->getAttrOfType<mlir::DenseI32ArrayAttr>(
      mlir::nv_tensor_ir::TensorIRDialect::getTileSizeAttrName());
  if (!candidatesAttr && !tileSizeAttr) {
    return Status::CompilationError(
        "analyzeModule: no tile_candidates or tile_size after analysis");
  }
  if (!candidatesAttr) {
    candidatesAttr = mlir::ArrayAttr::get(graphOp.getContext(), {tileSizeAttr});
  }

  std::vector<::tensor_ir::TileCandidate> result;
  for (auto attr : candidatesAttr) {
    auto arr = mlir::dyn_cast<mlir::DenseI32ArrayAttr>(attr);
    if (!arr) {
      return Status::CompilationError(
          "analyzeModule: tile_candidates element is not DenseI32ArrayAttr");
    }
    ::tensor_ir::TileCandidate c;
    auto values = arr.asArrayRef();
    c.shape.assign(values.begin(), values.end());
    result.push_back(std::move(c));
  }
  return result;
}

} // namespace mlir::nv_tensor_ir::backend::cuda_tile
