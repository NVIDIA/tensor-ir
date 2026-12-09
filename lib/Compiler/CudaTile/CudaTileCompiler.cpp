// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Compiler/CudaTile/CudaTileCompiler.h"

#include "tensor_ir/Artifact/TensorIRArtifact.h"
#include "tensor_ir/Compiler/CudaTile/Pipelines.h"
#include "tensor_ir/Conversion/TensorToCudaTile/TensorToCudaTile.h"
#include "tensor_ir/Dialect/TensorIR.h"
#include "tensor_ir/Runtime/HostRuntimeAbi.h"
#include "tensor_ir/Support/Status.h"
#include "tensor_ir/Transform/TranslateToArtifact.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/Pass/PassManager.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"

#include <array>
#include <cassert>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <queue>
#include <set>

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
             // Shape assumptions and normalized computations.
             AssumeShapeOp, ComputeOp,
             // Data movement.
             TransposeOp, ConcatenateOp, ScanSliceOp, SliceOp, ReshapeOp,
             tensor::CollapseShapeOp, tensor::ExpandShapeOp, BroadcastOp, DimOp,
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
             ConstantOp, SplatOp, IotaOp, FromIndexOp,
             // Comparison and bitwise.
             CmpOp, BinarySelectOp, AndOp, OrOp, NotOp,
             // Reduction.
             ReduceOp, ReduceUDOp, YieldOp,
             // Matmul.
             MatmulOp, ContractionOp,
             // Arith dialect ops used inside reductions.
             arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::DivFOp,
             arith::RemFOp, arith::MaximumFOp, arith::MinimumFOp, arith::NegFOp,
             arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::MaxSIOp,
             arith::MaxUIOp, arith::MinSIOp, arith::MinUIOp, arith::AndIOp,
             arith::OrIOp, arith::XOrIOp, arith::CmpFOp, arith::CmpIOp,
             arith::SelectOp, arith::ConstantOp>(op);
}

/// Source legality check shared by `canCompile` and compilation. Every reason
/// for rejecting the graph is diagnosed.
static bool isSupportedGraph(GraphOp graphOp,
                             const CompilerInvocation &options) {
  WalkResult walk = graphOp.walk([](Operation *op) {
    if (isa<DynamicDimsOpInterface>(op) &&
        failed(nv_tensor_ir::detail::verifyDynamicDimsOpInterface(op))) {
      return WalkResult::interrupt();
    }
    if (!isSupportedTensorIrOp(op)) {
      op->emitOpError("is not supported by the CUDA Tile backend");
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  if (walk.wasInterrupted()) {
    return false;
  }
  if (failed(tensor_to_cuda_tile::validateCudaTileTypes(graphOp, options))) {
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

/// Returns whether `module` has graphs and the backend supports all of them,
/// and diagnoses the reason when it does not.
static bool hasSupportedGraphs(ModuleOp module,
                               const CompilerInvocation &options) {
  auto graphs = module.getOps<GraphOp>();
  if (graphs.empty()) {
    emitError(module.getLoc()) << "expected an nv_tensor_ir.graph";
    return false;
  }
  return llvm::all_of(
      graphs, [&](GraphOp graph) { return isSupportedGraph(graph, options); });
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

/// Runs `pm` on `module` with the debug instrumentation requested by `debug`.
static LogicalResult runPipeline(PassManager &pm, ModuleOp module,
                                 const CompilerDebugOptions &debug) {
  configureDebugInstrumentation(module, pm, debug);

  return pm.run(module);
}

namespace mlir::nv_tensor_ir::backend::cuda_tile {

bool CudaTileCompiler::canCompile(ModuleOp module,
                                  const CompilerInvocation &options) const {
  if (!options.validate().ok()) {
    return false;
  }
  // canCompile is a query, so the reasons for rejecting the module are not
  // reported.
  ScopedDiagnosticHandler discardDiagnostics(
      module.getContext(), [](Diagnostic &) { return success(); });
  return hasSupportedGraphs(module, options);
}

StatusOr<std::unique_ptr<::tensor_ir::rt::TensorIRArtifact>>
CudaTileCompiler::compile(ModuleOp module, const CompilerInvocation &options) {
  TIR_RETURN_IF_ERROR(options.validate());
  if (!hasSupportedGraphs(module, options)) {
    return Status::CompilationError("Expected supported TensorIR graphs");
  }

  OwningOpRef<ModuleOp> compiled(module.clone());
  PassManager pm(module.getContext());
  buildCudaTileCompilationPipeline(pm, options, assembler_);
  if (failed(runPipeline(pm, *compiled, options.debug))) {
    return Status::CompilationError("CUDA Tile compilation pipeline failed");
  }
  return translateToTensorIRArtifact(*compiled);
}

FailureOr<OwningOpRef<ModuleOp>>
CudaTileCompiler::lower(ModuleOp module, const CompilerInvocation &options) {
  if (Status status = options.validate(); !status.ok()) {
    emitError(module.getLoc()) << status.message();
    return failure();
  }
  if (!hasSupportedGraphs(module, options)) {
    return failure();
  }

  OwningOpRef<ModuleOp> lowered(module.clone());
  PassManager pm(module.getContext());
  buildTensorToCudaTileConversionPipeline(pm, options);
  if (failed(runPipeline(pm, *lowered, options.debug))) {
    return failure();
  }
  return lowered;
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

  StringRef tileName = TensorIRDialect::getTileSizeAttrName();
  StringRef candidatesName = TensorIRDialect::getTileCandidatesAttrName();
  bool hasTileHint = !opts.codegen.tileSize.empty();
  graphOp.walk([&](Operation *op) {
    hasTileHint |= op->hasAttr(tileName) || op->hasAttr(candidatesName);
  });
  if (opts.cudaTile.maxTileCandidates <= 0 && !hasTileHint) {
    return Status::CompilationError(
        "analyzeModule: maxTileCandidates must be > 0 or tile hint provided");
  }

  // The analysis pipeline bufferizes the program, so it analyzes a copy.
  OwningOpRef<ModuleOp> analyzed(module.clone());
  PassManager pm(module->getContext());
  buildGraphAnalysisPipeline(pm, opts);
  if (failed(pm.run(*analyzed))) {
    return Status::CompilationError(
        "analyzeModule: graph analysis pipeline failed");
  }

  if (!opts.codegen.tileSize.empty()) {
    return std::vector<::tensor_ir::TileCandidate>{};
  }

  auto readCandidates =
      [&](Operation *op) -> StatusOr<std::vector<::tensor_ir::TileCandidate>> {
    ArrayAttr candidates = op->getAttrOfType<ArrayAttr>(candidatesName);
    if (auto tile = op->getAttrOfType<DenseI32ArrayAttr>(tileName)) {
      candidates = ArrayAttr::get(op->getContext(), {tile});
    }
    if (!candidates || candidates.empty()) {
      return Status::CompilationError(
          "analyzeModule: no tile_candidates or tile_size after analysis");
    }
    std::vector<::tensor_ir::TileCandidate> result;
    for (Attribute attr : candidates) {
      auto shape = dyn_cast<DenseI32ArrayAttr>(attr);
      if (!shape) {
        return Status::CompilationError(
            "analyzeModule: tile_candidates element is not DenseI32ArrayAttr");
      }
      result.push_back({std::vector<int32_t>(shape.asArrayRef().begin(),
                                             shape.asArrayRef().end())});
    }
    return result;
  };
  llvm::SmallVector<func::FuncOp> functions;
  for (auto function : analyzed->getOps<func::FuncOp>()) {
    if (function->hasAttr(TensorIRDialect::getBufferizedProgramAttrName())) {
      functions.push_back(function);
    }
  }
  if (functions.size() != 1) {
    return Status::CompilationError(
        "analyzeModule: expected exactly one bufferized program");
  }
  func::FuncOp function = functions.front();
  if (function->hasAttr(tileName) || function->hasAttr(candidatesName)) {
    return readCandidates(function);
  }

  llvm::SmallVector<ComputeOp> computes(
      function.getBody().front().getOps<ComputeOp>());
  if (computes.empty()) {
    return Status::CompilationError(
        "analyzeModule: no normalized computations");
  }
  std::vector<std::vector<::tensor_ir::TileCandidate>> choices;
  for (ComputeOp compute : computes) {
    TIR_ASSIGN_OR_RETURN(auto candidates, readCandidates(compute));
    choices.push_back(std::move(candidates));
  }

  // Enumerate complete configurations by the sum of their per-computation
  // ranks.
  using RankedChoice = std::pair<size_t, std::vector<size_t>>;
  std::priority_queue<RankedChoice, std::vector<RankedChoice>,
                      std::greater<RankedChoice>>
      pending;
  std::set<std::vector<size_t>> visited;
  std::vector<size_t> first(choices.size(), 0);
  pending.emplace(0, first);
  visited.insert(std::move(first));
  size_t limit = opts.cudaTile.maxTileCandidates > 0
                     ? static_cast<size_t>(opts.cudaTile.maxTileCandidates)
                     : std::numeric_limits<size_t>::max();
  std::vector<::tensor_ir::TileCandidate> result;
  while (!pending.empty() && result.size() < limit) {
    auto [rank, indices] = pending.top();
    pending.pop();
    ::tensor_ir::TileCandidate config;
    for (auto [computation, index] : llvm::enumerate(indices)) {
      const auto &shape = choices[computation][index].shape;
      config.shape.insert(config.shape.end(), shape.begin(), shape.end());
    }
    result.push_back(std::move(config));
    for (size_t computation = 0; computation < choices.size(); ++computation) {
      if (indices[computation] + 1 == choices[computation].size()) {
        continue;
      }
      auto next = indices;
      ++next[computation];
      if (visited.insert(next).second) {
        pending.emplace(rank + 1, std::move(next));
      }
    }
  }
  // Record the configurations on the graph so that compilation selects the
  // best one.
  SmallVector<Attribute> configurations;
  for (const ::tensor_ir::TileCandidate &config : result) {
    configurations.push_back(
        DenseI32ArrayAttr::get(module.getContext(), config.shape));
  }
  graphOp->setAttr(candidatesName,
                   ArrayAttr::get(module.getContext(), configurations));
  return result;
}

} // namespace mlir::nv_tensor_ir::backend::cuda_tile
