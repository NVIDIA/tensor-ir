// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Conversion/TensorToCudaTile/TensorToCudaTile.h"

#include "tensor_ir/Conversion/TensorToCudaTile/TensorToCudaTileInternal.h"
#include "tensor_ir/Options/BytecodeVersionOptions.h"
#include "tensor_ir/Options/Options.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Debug.h"

#include "LegacyAffineMap.h"
#include "MinVersionInfo.h"
#include "cuda_tile/Dialect/CudaTile/IR/Ops.h"
#include <cstdint>

#define DEBUG_TYPE "convert-tensor-to-cuda-tile"

namespace mlir::nv_tensor_ir {
#define GEN_PASS_DEF_CUDATILETYPEPREFLIGHTPASS
#define GEN_PASS_DEF_TENSORTOCUDATILECONVERSIONPASS
#include "tensor_ir/Conversion/TensorToCudaTile/Passes.h.inc"
} // namespace mlir::nv_tensor_ir

using namespace mlir;
using namespace mlir::nv_tensor_ir;

Type nv_tensor_ir::getCudaTileEvaluationType(Operation *op) {
  Type evaluationType = getEvaluationElementType(op);
  if (!evaluationType.isF16() && !evaluationType.isBF16()) {
    return evaluationType;
  }
  auto exp = dyn_cast<ExpOp>(op);
  if (isa<ErfOp>(op) ||
      (exp && exp.getRoundingMode() == ExpRoundingMode::Approx)) {
    return Float32Type::get(op->getContext());
  }
  return evaluationType;
}

namespace {

struct CudaTileTypeSupport {
  std::optional<SmTarget> target;
  cuda_tile::BytecodeVersion targetBytecodeVersion;
};

static bool isCudaTileElementType(Type type) {
  if (auto integer = dyn_cast<IntegerType>(type)) {
    switch (integer.getWidth()) {
    case 1:
    case 8:
    case 16:
    case 32:
    case 64:
      return true;
    default:
      return false;
    }
  }
  bool supported = type.isF16() || type.isBF16() || type.isF32() ||
                   type.isTF32() || type.isF64() ||
                   isa<Float4E2M1FNType, Float8E4M3FNType, Float8E5M2Type,
                       Float8E8M0FNUType>(type);
  return supported;
}

/// Returns the oldest compute capability whose CUDA Tile backend accepts
/// \p type. Keep these rows synchronized with CUDA Tile architecture
/// verification.
static int32_t getMinCudaTileComputeCapability(Type type) {
  if (isa<Float8E4M3FNType, Float8E5M2Type>(type)) {
    return 89;
  }
  if (isa<Float8E8M0FNUType, Float4E2M1FNType>(type)) {
    return 100;
  }
  return 0;
}

static LogicalResult checkCudaTileType(Operation *owner, Type type,
                                       StringRef valueKind, unsigned index,
                                       bool concreteTile,
                                       const CudaTileTypeSupport &support) {
  auto shapedType = dyn_cast<ShapedType>(type);
  Type elementType = shapedType ? shapedType.getElementType() : type;
  if (!isa<FloatType, IntegerType>(elementType)) {
    return success();
  }
  bool fourBit = isa<Float4E2M1FNType>(elementType);
  std::optional<cuda_tile::BytecodeVersion> minBytecode =
      getMinCudaTileBytecodeVersion(elementType);

  std::optional<InFlightDiagnostic> diag;
  auto reject = [&]() -> InFlightDiagnostic & {
    return diag.emplace(owner->emitError());
  };
  if (!isCudaTileElementType(elementType)) {
    reject() << "CUDA Tile cannot represent element type " << elementType;
  } else if (fourBit && (!shapedType ||
                         (shapedType.hasRank() && shapedType.getRank() == 0))) {
    reject() << "CUDA Tile cannot represent rank-0 element type " << elementType
             << "; 4-bit tiles must contain packed pairs of elements";
  } else if (fourBit && concreteTile && isa<RankedTensorType>(type) &&
             shapedType.hasStaticShape() &&
             shapedType.getNumElements() % 2 != 0) {
    reject() << "CUDA Tile cannot represent odd-element type " << elementType
             << "; 4-bit tiles must contain packed pairs of elements";
  } else if (support.target &&
             support.target->getComputeCapabilityVersion() <
                 getMinCudaTileComputeCapability(elementType)) {
    reject() << "CUDA Tile target " << support.target->toString()
             << " does not support element type " << elementType;
  } else if (minBytecode && support.targetBytecodeVersion < *minBytecode) {
    reject() << "element type " << elementType
             << " requires CUDA Tile bytecode version "
             << minBytecode->toString()
             << " or newer, but target-bytecode-version is "
             << support.targetBytecodeVersion.toString();
  } else if (fourBit && isa<MemRefType>(type) &&
             cast<MemRefType>(type).getMemorySpace()) {
    reject() << "CUDA Tile packed 4-bit memory access does not support "
                "non-default memory spaces for element type 'f4E2M1FN'";
  } else {
    return success();
  }
  return *diag << " used by " << valueKind << " #" << index;
}

/// Source operations that are not normalized by `tir-expand-ops` and therefore
/// must already satisfy the direct CUDA Tile pointwise contract.
static bool requiresDirectPointwiseValidation(Operation *op) {
  if (auto cmp = dyn_cast<CmpOp>(op)) {
    Type elementType = cmp.getLhs().getType().getElementType();
    // ExpandOps promotes exact fp8 comparisons to f16. Other comparison
    // element types must already be directly lowerable.
    return !isa<Float8E4M3FNType, Float8E5M2Type>(elementType);
  }
  return isa<ConvertOp, IotaOp, BinarySelectOp, MatmulOp, arith::AddFOp,
             arith::SubFOp, arith::MulFOp, arith::DivFOp, arith::RemFOp,
             arith::MaximumFOp, arith::MinimumFOp, arith::NegFOp, arith::CmpFOp,
             arith::SelectOp>(op);
}

static LogicalResult checkCudaTileTypes(Operation *root,
                                        const CudaTileTypeSupport &support) {
  WalkResult result = root->walk<WalkOrder::PreOrder>([&](Operation *op) {
    // Outlined-kernel conversion keeps top-level host functions and LLVM
    // functions recursively legal, so their types are outside the CUDA Tile
    // ABI. Kernel functions remain checked because they are nested in a
    // gpu.module.
    if (isa<ModuleOp>(root) &&
        (isa<LLVM::LLVMFuncOp>(op) ||
         (isa<func::FuncOp>(op) && op->getParentOp() == root))) {
      return WalkResult::skip();
    }

    auto check = [&](Type type, StringRef valueKind, unsigned index,
                     bool concreteTile) {
      return checkCudaTileType(op, type, valueKind, index, concreteTile,
                               support);
    };

    if (auto graph = dyn_cast<GraphOp>(op)) {
      for (auto [index, type] : llvm::enumerate(graph.getArgumentTypes())) {
        if (failed(check(type, "graph argument", index,
                         /*concreteTile=*/false))) {
          return WalkResult::interrupt();
        }
      }
      for (auto [index, type] : llvm::enumerate(graph.getResultTypes())) {
        if (failed(check(type, "graph result", index,
                         /*concreteTile=*/false))) {
          return WalkResult::interrupt();
        }
      }
      return WalkResult::advance();
    }

    bool concreteTile = !op->getParentOfType<GraphOp>();
    for (auto [index, value] : llvm::enumerate(op->getResults())) {
      if (failed(check(value.getType(), "result", index, concreteTile))) {
        return WalkResult::interrupt();
      }
    }
    for (Region &region : op->getRegions()) {
      for (Block &block : region) {
        for (auto [index, argument] : llvm::enumerate(block.getArguments())) {
          if (failed(check(argument.getType(), "block argument", index,
                           concreteTile))) {
            return WalkResult::interrupt();
          }
        }
      }
    }
    if (requiresDirectPointwiseValidation(op) &&
        failed(tensor_to_cuda_tile::validatePointwiseOpLowerable(op))) {
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return success(!result.wasInterrupted());
}

static bool isRankedFp4TensorWithRank(Type type, size_t rank) {
  auto tensor = dyn_cast<RankedTensorType>(type);
  return tensor && static_cast<size_t>(tensor.getRank()) == rank &&
         isa<Float4E2M1FNType>(tensor.getElementType());
}

static LogicalResult checkKnownFp4TileSize(GraphOp graph,
                                           ArrayRef<int32_t> tileSize) {
  if (tileSize.empty() ||
      llvm::any_of(tileSize, [](int32_t extent) { return extent % 2 == 0; })) {
    return success();
  }

  auto hasAffectedType = [&](TypeRange types) {
    return llvm::any_of(types, [&](Type type) {
      return isRankedFp4TensorWithRank(type, tileSize.size());
    });
  };
  if (hasAffectedType(graph.getArgumentTypes()) ||
      hasAffectedType(graph.getResultTypes())) {
    return graph.emitError(
        "CUDA Tile selected tile size has an odd element count for element "
        "type 'f4E2M1FN'; 4-bit tiles must contain packed pairs of elements");
  }

  WalkResult result = graph.walk([&](Operation *op) {
    if (hasAffectedType(op->getResultTypes())) {
      op->emitError(
          "CUDA Tile selected tile size has an odd element count for element "
          "type 'f4E2M1FN'; 4-bit tiles must contain packed pairs of elements");
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return success(!result.wasInterrupted());
}

static SmallVector<int32_t> getKnownTileSize(GraphOp graph,
                                             ArrayRef<int32_t> optionTileSize) {
  if (!optionTileSize.empty()) {
    return SmallVector<int32_t>(optionTileSize);
  }
  if (auto tileSize = graph->getAttrOfType<DenseI32ArrayAttr>(
          TensorIRDialect::getTileSizeAttrName())) {
    return SmallVector<int32_t>(tileSize.asArrayRef());
  }
  if (auto candidates = graph->getAttrOfType<ArrayAttr>(
          TensorIRDialect::getTileCandidatesAttrName());
      candidates && !candidates.empty()) {
    if (auto first = dyn_cast<DenseI32ArrayAttr>(candidates[0])) {
      return SmallVector<int32_t>(first.asArrayRef());
    }
  }
  return {};
}

static LogicalResult
checkSourceBytecodeRequirements(GraphOp graph,
                                cuda_tile::BytecodeVersion targetVersion,
                                bool enableExperimentalCudaTileOps) {
  WalkResult result = graph.walk([&](Operation *op) {
    std::optional<cuda_tile::BytecodeVersion> minimum;
    StringRef feature;
    if (isa<Atan2Op>(op)) {
      minimum = getMinCudaTileBytecodeVersion<cuda_tile::Atan2Op>();
      feature = "atan2";
    } else if (auto exp = dyn_cast<ExpOp>(op);
               exp && exp.getRoundingMode() == ExpRoundingMode::Approx) {
      minimum = getMinCudaTileBytecodeVersion<ExpApproxRounding>();
      feature = "approximate exp";
    } else if (auto neg = dyn_cast<NegIOp>(op);
               neg && neg.getOverflow() != IntegerOverflow::NONE) {
      minimum = getMinCudaTileBytecodeVersion<NegIOverflow>();
      feature = "integer negation overflow modes";
    } else if (isa<SigmoidFwdOp, SwishFwdOp, SoftplusFwdOp>(op)) {
      Type elementType = getElementTypeOrSelf(op->getResult(0).getType());
      if (getComputeElementType(elementType) != elementType) {
        minimum = getMinCudaTileBytecodeVersion<ExpApproxRounding>();
        feature = "promoted exponential composite";
      }
    }
    if (!minimum || targetVersion >= *minimum) {
      return WalkResult::advance();
    }
    op->emitError() << feature << " requires CUDA Tile bytecode version "
                    << minimum->toString()
                    << " or newer, but target-bytecode-version is "
                    << targetVersion.toString();
    return WalkResult::interrupt();
  });
  return success(!result.wasInterrupted());
}

static LogicalResult checkSourceTypes(GraphOp graph, const SmTarget &target,
                                      StringRef bytecodeVersion) {
  StatusOr<cuda_tile::BytecodeVersion> version =
      backend::cuda_tile::resolveBytecodeVersion(bytecodeVersion);
  if (!version.ok()) {
    return graph.emitError("target-bytecode-version: ")
           << version.status().message();
  }
  return checkCudaTileTypes(graph, {std::optional<SmTarget>(target), *version});
}

static LogicalResult checkSourceTypes(GraphOp graph, StringRef kernelTarget,
                                      StringRef bytecodeVersion) {
  FailureOr<SmTarget> target = SmTarget::fromString(kernelTarget);
  if (failed(target)) {
    return graph.emitError("invalid kernel-target '") << kernelTarget << "'";
  }
  return checkSourceTypes(graph, *target, bytecodeVersion);
}

} // namespace

LogicalResult
tensor_to_cuda_tile::validateCudaTileTypes(GraphOp graph,
                                           const CompilerInvocation &options) {
  FailureOr<SmTarget> target = options.getKernelSmTarget();
  if (failed(target)) {
    return graph.emitError("invalid kernel-target '")
           << options.deviceTarget.kernelTarget << "'";
  }
  if (failed(
          checkSourceTypes(graph, *target, options.cudaTile.bytecodeVersion))) {
    return failure();
  }
  if (options.cudaTile.codegenStrategy ==
      CudaTileCodegenStrategy::LayoutPropagation) {
    SmallVector<int32_t> tileSize =
        getKnownTileSize(graph, options.codegen.tileSize);
    if (failed(checkKnownFp4TileSize(graph, tileSize))) {
      return failure();
    }
  }
  StatusOr<cuda_tile::BytecodeVersion> version =
      backend::cuda_tile::resolveBytecodeVersion(
          options.cudaTile.bytecodeVersion);
  if (!version.ok()) {
    return failure();
  }
  bool enableExperimentalCudaTileOps = false;
  return checkSourceBytecodeRequirements(graph, *version,
                                         enableExperimentalCudaTileOps);
}

namespace {

class CudaTileTypePreflightPass
    : public nv_tensor_ir::impl::CudaTileTypePreflightPassBase<
          CudaTileTypePreflightPass> {
public:
  using nv_tensor_ir::impl::CudaTileTypePreflightPassBase<
      CudaTileTypePreflightPass>::CudaTileTypePreflightPassBase;

  void runOnOperation() override {
    if (failed(checkSourceTypes(getOperation(), kernelTarget,
                                targetBytecodeVersion))) {
      signalPassFailure();
    }
  }
};

class TensorToCudaTileConversionPass
    : public nv_tensor_ir::impl::TensorToCudaTileConversionPassBase<
          TensorToCudaTileConversionPass> {

public:
  using nv_tensor_ir::impl::TensorToCudaTileConversionPassBase<
      TensorToCudaTileConversionPass>::TensorToCudaTileConversionPassBase;

  void runOnOperation() override {
    LLVM_DEBUG({
      llvm::dbgs() << "Running TensorToCudaTileConversionPass\n"
                   << "  num_ctas: " << num_ctas << "\n"
                   << "  occupancy: " << occupancy << "\n"
                   << "  num_warps: " << num_warps << "\n"
                   << "  persistence: "
                   << static_cast<int>(
                          static_cast<PersistenceMode>(persistence))
                   << "\n"
                   << "  sm_count: " << sm_count << "\n";
    });

    // Verify the pass options and the IR state.
    // The error (if any) is emitted by the validation functions.
    if (failed(validatePassOptions())) {
      return signalPassFailure();
    }

    auto resolvedBytecodeVersion =
        backend::cuda_tile::resolveBytecodeVersion(targetBytecodeVersion);
    if (!resolvedBytecodeVersion.ok()) {
      getOperation().emitError("target-bytecode-version: ")
          << resolvedBytecodeVersion.status().message();
      return signalPassFailure();
    }
    CudaTileTypeSupport typeSupport{/*target=*/std::nullopt,
                                    *resolvedBytecodeVersion};
    if (failed(validateModule(typeSupport))) {
      return signalPassFailure();
    }

    MLIRContext *ctx = &getContext();
    bool enableExperimentalCudaTileOps = false;
    int32_t minCTAsPerSM = 1;

    // Graphs lower with the affine-map strategy. Without graphs, the module
    // holds a tiled program that layout propagation formed and outlined.
    if (getOperation().getOps<GraphOp>().empty()) {
      if (failed(rejectLayoutAnalysisAttributes())) {
        return signalPassFailure();
      }

      if (num_ctas > 1) {
        WalkResult persistence = getOperation().walk([&](scf::ForOp loop) {
          if (!loop.getLowerBound().getDefiningOp<gpu::BlockIdOp>()) {
            return WalkResult::advance();
          }
          loop.emitError(
              "static persistent kernels are incompatible with CGA clusters "
              "(num-ctas > 1)");
          return WalkResult::interrupt();
        });
        if (persistence.wasInterrupted()) {
          return signalPassFailure();
        }
      }

      auto optimizationHints =
          tensor_to_cuda_tile::createEntryOptimizationHints(
              ctx, num_ctas, occupancy, num_warps, minCTAsPerSM);
      if (failed(tensor_to_cuda_tile::convertKernels(
              getOperation(), optimizationHints, enableExperimentalCudaTileOps,
              *resolvedBytecodeVersion))) {
        return signalPassFailure();
      }

      if (failed(validateBytecodeVersion(getOperation(),
                                         *resolvedBytecodeVersion))) {
        return signalPassFailure();
      }
      return;
    }

    bool hasGpuKernels =
        getOperation()
            .walk([&](func::FuncOp func) {
              return func->hasAttr(gpu::GPUDialect::getKernelFuncAttrName())
                         ? WalkResult::interrupt()
                         : WalkResult::advance();
            })
            .wasInterrupted();
    if (hasGpuKernels) {
      getOperation()->emitError(
          "affine-map conversion does not accept outlined gpu.kernel input");
      return signalPassFailure();
    }

    CodegenOptions codegenOptions;
    codegenOptions.tileSize.assign(tile_size.begin(), tile_size.end());
    codegenOptions.ctaCount = num_ctas;
    CudaTileOptions cudaTileOptions;
    cudaTileOptions.bytecodeVersion = targetBytecodeVersion;
    cudaTileOptions.warpCount = num_warps;
    cudaTileOptions.occupancy = occupancy;
    cudaTileOptions.smCount = sm_count;
    cudaTileOptions.persistenceMode = persistence;
    cudaTileOptions.codegenStrategy = CudaTileCodegenStrategy::AffineMap;
    std::unique_ptr<tensor_to_cuda_tile::AffineMapConversionState> state =
        tensor_to_cuda_tile::createAffineMapConversionState(ctx, codegenOptions,
                                                            cudaTileOptions);

    // Convert all graph operations.
    auto result = getOperation()->walk([&](GraphOp graphOp) {
      LLVM_DEBUG(llvm::dbgs() << "Converting graph operation: "
                              << graphOp.getName() << "\n");
      if (failed(state->start(graphOp))) {
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    if (result.wasInterrupted()) {
      return signalPassFailure();
    }

    // Create the CUDA Tile module and move converted functions into it.
    cuda_tile::ModuleOp newModuleOp = createModuleOp();
    Block &body = newModuleOp.getBody().front();

    LLVM_DEBUG(llvm::dbgs() << "Moving converted graphs into module: "
                            << newModuleOp.getSymName() << "\n");
    getOperation().walk([&](cuda_tile::EntryOp entryOp) {
      if (entryOp->getParentOp() != newModuleOp) {
        entryOp->moveBefore(&body, body.end());
      }
    });
    if (failed(validateBytecodeVersion(getOperation(),
                                       *resolvedBytecodeVersion))) {
      return signalPassFailure();
    }
  }

private:
  /// Reject transient layout-analysis state at the explicit conversion
  /// boundary. Grid formation consumes these attributes and replaces them with
  /// verified TensorIR view types and SSA coordinates.
  LogicalResult rejectLayoutAnalysisAttributes() {
    SmallVector<StringRef> names{TensorIRDialect::getTileSizeAttrName(),
                                 TensorIRDialect::getTileCandidatesAttrName()};
    WalkResult result =
        getOperation().walk([&](Operation *op) {
          for (StringRef name : names) {
            if (!op->hasAttr(name)) {
              continue;
            }
            op->emitError()
                << "layout-propagation conversion does not accept analysis "
                   "attribute '"
                << name << "'; run TensorIR tiled-program formation first";
            return WalkResult::interrupt();
          }
          return WalkResult::advance();
        });
    return success(!result.wasInterrupted());
  }

  /// Verify the correctness of the pass options.
  /// If any of the options are not supported, emit an error and return failure.
  LogicalResult validatePassOptions() {
    auto loc = UnknownLoc::get(&getContext());

    if (num_ctas == 16) {
      return emitError(loc)
             << "num_ctas = 16 is currently not supported, requires driver to "
                "support `cudaFuncAttributeNonPortableClusterSizeAllowed`";
    }
    if (num_ctas < 1 || num_ctas > 8) {
      return emitError(loc)
             << "num_ctas must be in range [1, 8], got " << num_ctas;
    }
    if (occupancy < 1) {
      return emitError(loc) << "occupancy must be >= 1, got " << occupancy;
    }
    if (num_warps < 1) {
      return emitError(loc) << "num_warps must be >= 1, got " << num_warps;
    }
    if (persistence == PersistenceMode::Static &&
        !getOperation().getOps<GraphOp>().empty()) {
      if (num_ctas > 1) {
        return emitError(loc)
               << "Static persistent kernels are incompatible with CGA "
                  "clusters (num_ctas > 1). Use num_ctas=1 for persistent "
                  "kernels or disable persistence for CGA kernels.";
      }
      if (sm_count < 1) {
        return emitError(loc)
               << "Static persistent kernels require sm_count >= 1, but got "
               << sm_count;
      }
    }

    return success();
  }

  /// Verify the assumptions about the IR state.
  LogicalResult validateModule(const CudaTileTypeSupport &typeSupport) {
    mlir::ModuleOp op = getOperation();

    if (!op.getBodyRegion().hasOneBlock()) {
      return op->emitError("expect only one block in the module");
    }
    if (!op.getOps<cuda_tile::ModuleOp>().empty()) {
      return op->emitError("module has already been converted to CUDA Tile");
    }
    if (failed(checkCudaTileTypes(op, typeSupport))) {
      return failure();
    }
    WalkResult result = op.walk([&](MatmulOp matmulOp) {
      if (!matmulOp.getAcc()) {
        return WalkResult::advance();
      }
      if (auto func = matmulOp->getParentOfType<func::FuncOp>();
          func && func->hasAttr(gpu::GPUDialect::getKernelFuncAttrName())) {
        return WalkResult::advance();
      }
      matmulOp.emitError(
          "custom accumulator is not supported by TensorToCudaTile");
      return WalkResult::interrupt();
    });
    if (result.wasInterrupted()) {
      return failure();
    }

    // tir-expand-ops replaces composite operations, materializes the CUDA Tile
    // evaluation type of arithmetic, and rewrites built-in reductions as add,
    // mul, max, or min reductions in their evaluation type.
    WalkResult unexpanded = op.walk([&](Operation *nested) {
      if (!isa<TensorIRDialect>(nested->getDialect())) {
        return WalkResult::advance();
      }
      bool expanded = true;
      if (isa<EluFwdOp, ExpM1Op, GeluApproxTanhFwdOp, GeluFwdOp, Log1POp,
              SigmoidFwdOp, SoftplusFwdOp, SwishFwdOp>(nested)) {
        expanded = false;
      } else if (auto reduce = dyn_cast<ReduceOp>(nested);
                 reduce &&
                 reduce.getReductionMode() != ReductionMode::customize) {
        // The reduction lowering rejects the customize mode, which
        // tir-expand-ops cannot rewrite.
        Type evaluationType = getCudaTileEvaluationType(reduce);
        expanded =
            reduce.isPrimitiveReduction() &&
            reduce.getInput().getType().getElementType() == evaluationType &&
            reduce.getType().getElementType() == evaluationType;
      } else if (nested->hasTrait<OpTrait::Elementwise>() &&
                 nested->getNumOperands() > 0) {
        expanded = getElementTypeOrSelf(nested->getOperand(0).getType()) ==
                   getCudaTileEvaluationType(nested);
      }
      if (!expanded) {
        nested->emitOpError(
            "requires tir-expand-ops before CUDA Tile conversion");
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    if (unexpanded.wasInterrupted()) {
      return failure();
    }

    return success();
  }

  /// Create a new `cuda_tile::ModuleOp` in the built-in module.
  cuda_tile::ModuleOp createModuleOp() {
    mlir::ModuleOp op = getOperation();

    // Insert the new module at the end of the built-in module.
    IRRewriter rewriter(&getContext());
    rewriter.setInsertionPointToEnd(&op.getBodyRegion().front());
    return cuda_tile::ModuleOp::create(
        rewriter, op.getLoc(), tensor_to_cuda_tile::getCudaTileModuleName(op));
  }
};

} // namespace
