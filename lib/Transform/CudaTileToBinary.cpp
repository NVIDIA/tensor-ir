// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Dialect/TensorIR.h"
#include "tensor_ir/Options/BytecodeVersionOptions.h"
#include "tensor_ir/Support/TileIRAssembly.h"
#include "tensor_ir/Transform/Passes.h"

#include "mlir/IR/AsmState.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/raw_ostream.h"

#include "cuda_tile/Bytecode/Writer/BytecodeWriter.h"
#include "cuda_tile/Dialect/CudaTile/IR/Ops.h"

namespace mlir::nv_tensor_ir {
#define GEN_PASS_DEF_CUDATILETOBINARYPASS
#include "tensor_ir/Transform/Passes.h.inc"
} // namespace mlir::nv_tensor_ir

using namespace mlir;
using namespace mlir::nv_tensor_ir;

static void attachCompilation(ModuleOp module, ArrayRef<char> bytes,
                              CudaTileBinaryFormat format, StringRef target,
                              std::optional<cuda_tile::BytecodeVersion> version,
                              ArrayRef<Attribute> kernels, StringAttr remarks) {
  OpBuilder builder(module.getContext());
  auto type = RankedTensorType::get({static_cast<int64_t>(bytes.size())},
                                    builder.getI8Type());
  auto blob = HeapAsmResourceBlob::allocateAndCopyInferAlign(
      bytes, /*dataIsMutable=*/false);
  auto resource = DenseI8ResourceElementsAttr::get(type, "cuda_tile_binary",
                                                   std::move(blob));
  DenseI32ArrayAttr versionAttr;
  if (version) {
    versionAttr = builder.getDenseI32ArrayAttr(
        {version->getMajor(), version->getMinor(), version->getTag()});
  }
  auto binary = CudaTileBinaryAttr::get(module.getContext(), resource, format,
                                        target, versionAttr);
  auto compilation = CudaTileCompilationAttr::get(
      module.getContext(), binary, builder.getArrayAttr(kernels), remarks);
  module->setAttr(TensorIRDialect::getCudaTileCompilationAttrName(),
                  compilation);
}

static void dumpCudaTileIR(ModuleOp module, bool printIR, StringRef dumpPath) {
  if (printIR) {
    for (auto gpuModule : module.getOps<cuda_tile::ModuleOp>()) {
      llvm::errs() << "// -----// Dumped CudaTile IR //----- //\n";
      gpuModule.print(llvm::errs());
      llvm::errs() << "\n";
    }
  }
  if (dumpPath.empty()) {
    return;
  }
  std::error_code error;
  llvm::raw_fd_ostream stream(dumpPath, error);
  if (error) {
    llvm::errs() << "Warning: cannot dump CudaTile IR to '" << dumpPath
                 << "': " << error.message() << "\n";
    return;
  }
  module.print(stream);
}

namespace {
struct CudaTileToBinaryPass
    : nv_tensor_ir::impl::CudaTileToBinaryPassBase<CudaTileToBinaryPass> {
  using Base::Base;
  CudaTileToBinaryPass(const CudaTileToBinaryPassOptions &options,
                       TileIRAssemblerProvider assembler)
      : Base(options), assembler(assembler) {}

private:
  TileIRAssemblerProvider assembler = TileIRAssemblerProvider::Automatic;

public:
  void runOnOperation() override;
};
} // namespace

std::unique_ptr<Pass> nv_tensor_ir::createCudaTileToBinaryPass(
    const CudaTileToBinaryPassOptions &options,
    TileIRAssemblerProvider assembler) {
  return std::make_unique<CudaTileToBinaryPass>(options, assembler);
}

void CudaTileToBinaryPass::runOnOperation() {
  ModuleOp module = getOperation();
  auto target = SmTarget::fromString(kernelTarget);
  if (failed(target)) {
    module.emitError("invalid kernel target '") << kernelTarget << "'";
    return signalPassFailure();
  }
  auto deviceModules = module.getOps<cuda_tile::ModuleOp>();
  if (!llvm::hasSingleElement(deviceModules)) {
    module.emitError(
        "binary translation requires exactly one CUDA Tile module");
    return signalPassFailure();
  }
  cuda_tile::ModuleOp deviceModule = *deviceModules.begin();
  auto entries = deviceModule.getOps<cuda_tile::EntryOp>();
  if (entries.empty()) {
    deviceModule.emitError(
        "binary translation requires at least one CUDA Tile entry");
    return signalPassFailure();
  }
  const bool setSingleProcessAffinity = llvm::hasSingleElement(entries);

  SmallVector<Attribute> kernels;
  bool usesPDL = false;
  for (cuda_tile::EntryOp entry : entries) {
    bool entryUsesPDL = false;
    if (target->getComputeCapabilityVersion() >= 90) {
      entryUsesPDL = entry
                         .walk([](cuda_tile::GdcWaitTkoOp) {
                           return WalkResult::interrupt();
                         })
                         .wasInterrupted();
    }
    usesPDL |= entryUsesPDL;
    if (auto metadata = entry->getAttrOfType<KernelMetadataAttr>(
            TensorIRDialect::getKernelMetadataAttrName())) {
      metadata = KernelMetadataAttr::get(&getContext(), entry.getSymName(),
                                         metadata.getSignature(), entryUsesPDL,
                                         metadata.getStaticGrid());
      entry->setAttr(TensorIRDialect::getKernelMetadataAttrName(), metadata);
      kernels.push_back(metadata);
    }
  }
  if (!kernels.empty() && kernels.size() != llvm::range_size(entries)) {
    deviceModule.emitError(
        "kernel metadata must be present on every entrypoint");
    return signalPassFailure();
  }
  dumpCudaTileIR(module, printCudaTileIR, dumpCudaTileIRPath);

  auto resolvedVersion =
      backend::cuda_tile::resolveBytecodeVersion(bytecodeVersion);
  if (!resolvedVersion.ok()) {
    module.emitError(resolvedVersion.status().message());
    return signalPassFailure();
  }
  auto minimumPDLVersion = cuda_tile::BytecodeVersion::fromVersion(13, 4);
  if (usesPDL && *resolvedVersion < *minimumPDLVersion) {
    module.emitError("auto-gdc-insertion=conservative requires CUDA Tile "
                     "bytecode 13.4 or newer");
    return signalPassFailure();
  }

  llvm::SmallVector<char, 0> bytecode;
  llvm::raw_svector_ostream stream(bytecode);
  if (failed(
          cuda_tile::writeBytecode(stream, deviceModule, *resolvedVersion))) {
    module.emitError("failed to write CUDA Tile bytecode");
    return signalPassFailure();
  }
  if (!dumpTileIRBCPath.empty()) {
    std::error_code error;
    llvm::raw_fd_ostream output(dumpTileIRBCPath, error,
                                llvm::sys::fs::OF_None);
    if (error) {
      llvm::errs() << "Warning: cannot dump Tile IR bytecode to '"
                   << dumpTileIRBCPath << "': " << error.message() << "\n";
    } else {
      output.write(bytecode.data(), bytecode.size());
    }
  }
  CompilerInvocation assemblyOptions;
  assemblyOptions.codegen.tileirasPath = tileirasPath;
  assemblyOptions.codegen.cudaToolkitPath = cudaToolkitPath;
  assemblyOptions.optimizationRemarks.remarksFilter = remarksFilter;
  assemblyOptions.optimizationRemarks.remarksPassedFilter = remarksPassedFilter;
  assemblyOptions.optimizationRemarks.remarksMissedFilter = remarksMissedFilter;
  assemblyOptions.optimizationRemarks.remarksFailedFilter = remarksFailedFilter;
  assemblyOptions.optimizationRemarks.remarksAnalysisFilter =
      remarksAnalysisFilter;
  assemblyOptions.optimizationRemarks.remarksOutputFile = remarksOutputFile;
  auto filters = resolveRemarkFilters(assemblyOptions.optimizationRemarks);
  if (!filters.ok()) {
    module.emitError(filters.status().message());
    return signalPassFailure();
  }
  StringAttr remarks;
  if (artifactKind == ArtifactKind::Cubin || filters->isEnabled()) {
    std::string remarksYaml;
    llvm::raw_string_ostream remarksStream(remarksYaml);
    auto cubin = assembleTileIRToCubin(bytecode, *target, *resolvedVersion,
                                       assemblyOptions, remarksStream,
                                       assembler, setSingleProcessAffinity);
    if (!cubin.ok()) {
      module.emitError(cubin.status().message());
      return signalPassFailure();
    }
    if (!remarksYaml.empty()) {
      remarks = StringAttr::get(&getContext(), remarksYaml);
    }
    if (*cubin && artifactKind == ArtifactKind::Cubin) {
      attachCompilation(module, **cubin, CudaTileBinaryFormat::Cubin,
                        target->toString(), std::nullopt, kernels, remarks);
      return;
    }
  }
  attachCompilation(module, bytecode, CudaTileBinaryFormat::TileIR,
                    target->toString(), *resolvedVersion, kernels, remarks);
}
