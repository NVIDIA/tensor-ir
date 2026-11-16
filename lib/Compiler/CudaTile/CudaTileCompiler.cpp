// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Compiler/CudaTile/CudaTileCompiler.h"

#include "tensor_ir/Artifact/TensorIRArtifact.h"
#include "tensor_ir/Compiler/CudaTile/Pipelines.h"
#include "tensor_ir/Dialect/TensorIR.h"
#include "tensor_ir/Runtime/HostRuntimeAbi.h"
#include "tensor_ir/Support/Status.h"
#include "tensor_ir/Transform/TranslateToArtifact.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Pass/PassManager.h"

#include "llvm/ADT/SmallString.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"

#include <array>
#include <cassert>
#include <cstdint>
#include <optional>

using namespace mlir;
using namespace mlir::nv_tensor_ir;
namespace rt = tensor_ir::rt;

static StatusOr<rt::ArgDesc> translateRuntimeArgument(Type type) {
  auto shaped = dyn_cast<ShapedType>(type);
  Type elementType = shaped ? shaped.getElementType() : type;
  std::optional<rt::ElementType> runtimeType =
      toRuntimeElementType(elementType);
  if (!runtimeType) {
    std::string message;
    llvm::raw_string_ostream stream(message);
    stream << "kernel argument element type " << elementType
           << " is not a recognized TensorIR runtime dtype";
    return Status::CompilationError(std::move(message));
  }
  if (!shaped) {
    TIR_ASSIGN_OR_RETURN(auto descriptor,
                         rt::ScalarArgDesc::create(*runtimeType));
    return rt::ArgDesc(descriptor);
  }
  if (!shaped.hasRank()) {
    return Status::CompilationError("kernel argument must be ranked");
  }
  std::optional<ArrayRef<int64_t>> strides;
  if (auto memref = dyn_cast<MemRefType>(type)) {
    if (auto layout = dyn_cast<StridedLayoutAttr>(memref.getLayout())) {
      strides = layout.getStrides();
    } else if (!memref.getLayout().isIdentity()) {
      return Status::CompilationError(
          "kernel argument memref requires an identity or strided layout");
    }
  }
  TIR_ASSIGN_OR_RETURN(
      auto descriptor,
      rt::TensorArgDesc::create(*runtimeType, shaped.getShape(), strides));
  return rt::ArgDesc(std::move(descriptor));
}

/// Translate the host entry `hostName`, with TENSOR_IR_HOST_ENTRY_PREFIX
/// already removed, into its runtime entrypoint.
static StatusOr<rt::Entrypoint> translateEntrypoint(StringRef hostName,
                                                    FunctionType signature) {
  StringRef name = hostName;
  if (!name.consume_back(TENSOR_IR_ENTRY_SUFFIX)) {
    return Status::CompilationError(
        "Native host entry symbol " TENSOR_IR_HOST_ENTRY_PREFIX +
        hostName.str() + " does not name a TensorIR host entry");
  }
  rt::Entrypoint builder;
  builder.name = name.str();
  SmallVector<Type> arguments(signature.getInputs());
  llvm::append_range(arguments, signature.getResults());
  for (Type argument : arguments) {
    TIR_ASSIGN_OR_RETURN(auto descriptor, translateRuntimeArgument(argument));
    builder.args.push_back(std::move(descriptor));
  }
  return builder;
}

static StatusOr<rt::DeviceImage>
translateBinary(CudaTileBinaryAttr compiledBinary) {
  auto bytes = compiledBinary ? compiledBinary.getData().tryGetAsArrayRef()
                              : std::nullopt;
  if (!bytes || bytes->empty()) {
    return Status::CompilationError("Compiled CUDA Tile binary is missing");
  }

  llvm::SmallVector<char, 0> binaryBytes(bytes->begin(), bytes->end());
  if (compiledBinary.getFormat() == CudaTileBinaryFormat::Cubin) {
    return rt::DeviceImage(rt::Cubin{std::move(binaryBytes)});
  }
  assert(compiledBinary.getFormat() == CudaTileBinaryFormat::TileIR);
  std::optional<::mlir::cuda_tile::BytecodeVersion> version;
  if (auto versionAttr = compiledBinary.getBytecodeVersion()) {
    auto components = versionAttr.asArrayRef();
    version = ::mlir::cuda_tile::BytecodeVersion::fromVersion(
        components[0], components[1], components[2]);
    if (!version) {
      return Status::CompilationError(
          "Compiled CUDA Tile bytecode version is invalid");
    }
  }
  return rt::DeviceImage(rt::TileIRBytecode{std::move(binaryBytes), version});
}

static StatusOr<std::unique_ptr<rt::TensorIRArtifact>>
translateToTensorIRArtifact(ModuleOp module) {
  ModuleInfo moduleInfo(module);
  auto compilation = moduleInfo.getCudaTileCompilation();

  if (!compilation || compilation.getKernels().empty()) {
    return Status::CompilationError(
        "Compiled CUDA Tile binary or kernel metadata is missing");
  }
  auto compiledBinary = compilation.getBinary();
  FailureOr<SmTarget> target = SmTarget::fromString(compiledBinary.getTarget());
  if (failed(target)) {
    return Status::CompilationError("Compiled CUDA Tile target is invalid");
  }

  TIR_ASSIGN_OR_RETURN(rt::DeviceImage binary, translateBinary(compiledBinary));

  DenseI8ResourceElementsAttr object = moduleInfo.getNativeHostObject();
  if (!object) {
    return Status::CompilationError("Native host object is required");
  }
  ArrayAttr nativeEntries = moduleInfo.getNativeEntrypoints();
  StringAttr triple = moduleInfo.getNativeTriple();
  auto hostBytes = object.tryGetAsArrayRef();
  if (!triple || !hostBytes || hostBytes->empty() || !nativeEntries ||
      !llvm::all_of(nativeEntries, llvm::IsaPred<EntrypointMetadataAttr>)) {
    return Status::CompilationError(
        "Native host object or entry symbols are missing");
  }
  rt::HostModule hostModule{
      llvm::SmallVector<char, 0>(hostBytes->begin(), hostBytes->end()),
      triple.str()};
  std::vector<rt::Kernel> kernels;
  std::vector<rt::Entrypoint> entrypoints;
  for (Attribute attribute : compilation.getKernels()) {
    auto metadata = dyn_cast<KernelMetadataAttr>(attribute);
    if (!metadata) {
      return Status::CompilationError(
          "Compiled kernel metadata record is invalid");
    }
    std::optional<std::array<int32_t, 3>> staticGrid;
    if (DenseI32ArrayAttr grid = metadata.getStaticGrid()) {
      staticGrid = {grid[0], grid[1], grid[2]};
    }
    kernels.push_back(rt::Kernel{metadata.getKernelName().str(),
                                 metadata.getUsesPdl(), staticGrid});
  }
  for (Attribute attribute : nativeEntries) {
    auto exported = cast<EntrypointMetadataAttr>(attribute);
    StringRef hostName = exported.getName();
    if (!hostName.consume_front(TENSOR_IR_HOST_ENTRY_PREFIX)) {
      continue;
    }
    TIR_ASSIGN_OR_RETURN(
        auto entry, translateEntrypoint(hostName, exported.getSignature()));
    entrypoints.push_back(std::move(entry));
  }
  std::string moduleName = module.getSymName().value_or("tensor_ir_rtk").str();
  auto remarks = compilation.getRemarks();
  return rt::TensorIRArtifact::create(
      std::move(moduleName), std::move(binary), *target, std::move(kernels),
      std::move(entrypoints), std::move(hostModule),
      remarks ? remarks.str() : std::string());
}

static bool isSupportedTensorIrOp(Operation *op) {
  return isa<GraphOp, ResultsOp,
             // Data movement.
             TransposeOp, ConcatenateOp, ScanSliceOp, SliceOp, ReshapeOp,
             BroadcastOp, DimOp,
             // Type conversion.
             ConvertOp,
             // Unary pointwise.
             AbsOp, CeilOp, FloorOp, NegOp, NegIOp, SqrtOp, RsqrtOp, ExpOp,
             Exp2Op, ExpM1Op, LogOp, Log2Op, Log1POp, SinOp, SinhOp, CosOp,
             CoshOp, TanOp, ErfOp,
             // Activations.
             TanhFwdOp, ReluFwdOp, SigmoidFwdOp, GeluFwdOp, GeluApproxTanhFwdOp,
             ReciprocalOp, SoftplusFwdOp, SwishFwdOp, EluFwdOp,
             // Binary pointwise.
             AddOp, SubOp, MulOp, DivOp, ModOp, RemOp, MaxOp, MinOp, PowOp,
             Atan2Op, AddSquareOp, XorOp, ShiftLeftOp, ShiftRightOp, MulHighOp,
             FmaOp,
             // Constants and broadcast.
             ConstantOp, SplatOp, IotaOp,
             // Comparison and logical.
             CmpOp, BinarySelectOp, AndOp, OrOp, LogicalNotOp,
             // Reduction.
             ReduceOp, ReduceUDOp, YieldOp,
             // Matmul.
             MatmulOp,
             // Arith dialect ops used inside reductions.
             arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::DivFOp,
             arith::RemFOp, arith::MaximumFOp, arith::MinimumFOp, arith::NegFOp,
             arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::MaxSIOp,
             arith::MaxUIOp, arith::MinSIOp, arith::MinUIOp, arith::AndIOp,
             arith::OrIOp, arith::XOrIOp, arith::CmpFOp, arith::CmpIOp,
             arith::SelectOp, arith::ConstantOp>(op);
}

/// Lightweight legality check that avoids running graph analysis or conversion
/// so that `canCompile` remains cheap.
static bool isSupportedGraph(GraphOp graphOp) {
  WalkResult walk = graphOp.walk([](Operation *op) {
    if (isa<DynamicDimsOpInterface>(op) &&
        failed(nv_tensor_ir::detail::verifyDynamicDimsOpInterface(op))) {
      return WalkResult::interrupt();
    }
    if (!isSupportedTensorIrOp(op)) {
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  if (walk.wasInterrupted()) {
    return false;
  }

  SmallVector<Type> arguments(graphOp.getArgumentTypes());
  llvm::append_range(arguments, graphOp.getResultTypes());
  for (Type argument : arguments) {
    auto descriptor = translateRuntimeArgument(argument);
    if (!descriptor.ok()) {
      graphOp.emitOpError(descriptor.status().message());
      return false;
    }
  }
  return true;
}

static bool hasSupportedGraphs(ModuleOp module) {
  auto graphs = module.getOps<GraphOp>();
  return !graphs.empty() && llvm::all_of(graphs, isSupportedGraph);
}

static std::string createUniqueReproducerDir(StringRef dir) {
  llvm::SmallString<128> reproducerPath(dir);
  if (auto ec = llvm::sys::fs::make_absolute(reproducerPath)) {
    llvm::errs() << "failed to read the absolute path for mlir reproducer: "
                 << ec.message() << "\n";
    return {};
  }

  while (reproducerPath.size() > 1 &&
         llvm::sys::path::is_separator(reproducerPath.back())) {
    reproducerPath.pop_back();
  }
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

/// Configure timing, IR printing, IR tree dumps, and reproducer emission. Each
/// compilation writes its reproducer into a fresh directory under
/// `debug.reproducerDir`.
static void configureDebugInstrumentation(ModuleOp module, PassManager &pm,
                                          const CompilerDebugOptions &debug) {
  if (debug.enableTiming) {
    pm.enableTiming();
  }
  if (debug.printIRAfterAll || !debug.printIRTreeDir.empty()) {
    module->getContext()->disableMultithreading();
  }
  if (debug.printIRAfterAll && !debug.printIRTreeDir.empty()) {
    llvm::errs()
        << "Warning: both --print-ir-after-all and --print-ir-tree-dir are "
           "set; using --print-ir-tree-dir and skipping stderr IR dumps.\n";
  }

  if (!debug.reproducerDir.empty()) {
    std::string reproducerDir = createUniqueReproducerDir(debug.reproducerDir);
    if (!reproducerDir.empty()) {
      llvm::SmallString<128> reproducerFile(reproducerDir);
      llvm::sys::path::append(reproducerFile, "tensor-to-cuda-tile.mlir");
      makeReproducer(pm.getOpAnchorName(), pm.getPasses(),
                     module.getOperation(), reproducerFile,
                     /*disableThreads=*/true);
    }
  }

  auto printNever = [](Pass *, Operation *) { return false; };
  auto printAlways = [](Pass *, Operation *) { return true; };
  if (!debug.printIRTreeDir.empty()) {
    pm.enableIRPrintingToFileTree(
        printNever, printAlways, /*printModuleScope=*/true,
        /*printAfterOnlyOnChange=*/false, /*printAfterOnlyOnFailure=*/false,
        debug.printIRTreeDir, OpPrintingFlags());
  } else if (debug.printIRAfterAll) {
    pm.enableIRPrinting(printNever, printAlways, /*printModuleScope=*/true,
                        /*printAfterOnlyOnChange=*/false,
                        /*printAfterOnlyOnFailure=*/false, llvm::errs(),
                        OpPrintingFlags());
  }
}

namespace mlir::nv_tensor_ir::backend::cuda_tile {

bool CudaTileCompiler::canCompile(ModuleOp module,
                                  const CompilerInvocation &options) const {
  return options.validate().ok() && hasSupportedGraphs(module);
}

StatusOr<std::unique_ptr<::tensor_ir::rt::TensorIRArtifact>>
CudaTileCompiler::compile(ModuleOp module, const CompilerInvocation &options) {
  TIR_RETURN_IF_ERROR(options.validate());
  if (!hasSupportedGraphs(module)) {
    return Status::CompilationError("Expected supported TensorIR graphs");
  }

  OwningOpRef<ModuleOp> compiled(module.clone());
  PassManager pm(module.getContext());
  buildCudaTileCompilationPipeline(pm, options, assembler_);
  configureDebugInstrumentation(*compiled, pm, options.debug);

  if (failed(pm.run(*compiled))) {
    return Status::CompilationError("CUDA Tile compilation pipeline failed");
  }
  return translateToTensorIRArtifact(*compiled);
}

StatusOr<std::vector<::tensor_ir::TileCandidate>>
CudaTileCompiler::analyzeModule(ModuleOp module,
                                const CompilerInvocation &opts) {
  TIR_RETURN_IF_ERROR(opts.validate());
  auto graphOps = llvm::to_vector(module.getOps<GraphOp>());
  if (graphOps.size() != 1) {
    return Status::CompilationError(
        "analyzeModule: expected exactly one graph op, got " +
        std::to_string(graphOps.size()));
  }
  GraphOp graphOp = graphOps.front();

  bool hasTileHint =
      !opts.codegen.tileSize.empty() ||
      graphOp->hasAttr(TensorIRDialect::getTileSizeAttrName()) ||
      graphOp->hasAttr(TensorIRDialect::getTileCandidatesAttrName());
  if (opts.cudaTile.maxTileCandidates <= 0 && !hasTileHint) {
    return Status::CompilationError(
        "analyzeModule: maxTileCandidates must be > 0 or tile hint provided");
  }

  PassManager pm(module->getContext());
  buildGraphAnalysisPipeline(pm, opts);
  if (failed(pm.run(module))) {
    return Status::CompilationError(
        "analyzeModule: graph analysis pipeline failed");
  }

  if (!opts.codegen.tileSize.empty()) {
    return std::vector<::tensor_ir::TileCandidate>{};
  }

  auto candidatesAttr = graphOp->getAttrOfType<ArrayAttr>(
      TensorIRDialect::getTileCandidatesAttrName());
  auto tileSizeAttr = graphOp->getAttrOfType<DenseI32ArrayAttr>(
      TensorIRDialect::getTileSizeAttrName());
  if (!candidatesAttr && !tileSizeAttr) {
    return Status::CompilationError(
        "analyzeModule: no tile_candidates or tile_size after analysis");
  }
  if (!candidatesAttr) {
    candidatesAttr = ArrayAttr::get(graphOp.getContext(), {tileSizeAttr});
  }

  std::vector<::tensor_ir::TileCandidate> result;
  for (Attribute attr : candidatesAttr) {
    auto arr = dyn_cast<DenseI32ArrayAttr>(attr);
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
