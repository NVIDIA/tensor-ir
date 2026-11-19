// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef TENSOR_IR_CONVERSION_TENSORTOCUDATILE_TENSORTOCUDATILEINTERNAL_H_
#define TENSOR_IR_CONVERSION_TENSORTOCUDATILE_TENSORTOCUDATILEINTERNAL_H_

/// Library-internal plumbing for the TensorIR-to-CudaTile conversion. These
/// declarations implement the default `layout_propagation` codegen strategy
/// and the helpers it shares with the legacy `affine_map` strategy declared in
/// `lib/Conversion/TensorToCudaTile/LegacyAffineMap.h`. They are not part of
/// the public interface consumed by backend code.

#include "tensor_ir/Conversion/TensorToCudaTile/TensorToCudaTile.h"
#include "tensor_ir/Dialect/TensorIR.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Operation.h"
#include "mlir/Transforms/DialectConversion.h"

#include "cuda_tile/Bytecode/Common/Version.h"
#include "cuda_tile/Dialect/CudaTile/IR/Attributes.h"
#include "cuda_tile/Dialect/CudaTile/IR/Types.h"
#include <optional>

namespace mlir::nv_tensor_ir {
namespace tensor_to_cuda_tile {

/// ----- Implemented in `KernelConversion.cpp` --------------------------------

/// Name of the CUDA Tile module created inside `module`: `cuda_tile_<name>`
/// for a named module, `cuda_tile_module` otherwise.
std::string getCudaTileModuleName(ModuleOp module);

/// Convert destination-passing functions marked `gpu.kernel` and nested in
/// `gpu.module` operations from the staged tiled-program contract to CUDA Tile
/// entries. Memref arguments are expanded to pointer/size/stride ABI arguments;
/// retained host wrappers produced by `outline-tensor-ir-kernel` are resolved
/// through `gpu.launch_func` and consumed before kernel conversion. After the
/// GPU modules are consumed, the enclosing module's `gpu.container_module`
/// staging attribute is removed.
LogicalResult convertKernels(ModuleOp module,
                             cuda_tile::OptimizationHintsAttr optimizationHints,
                             bool enableExperimentalCudaTileOps,
                             cuda_tile::BytecodeVersion targetBytecodeVersion);

/// ----- Implemented in `ComputeOps.cpp` --------------------------------------

/// Populate conversions for tile-shaped TensorIR compute. These patterns use
/// only converted SSA operands and result types; they do not consult layout
/// analysis.
void registerComputePatterns(RewritePatternSet &patterns,
                             const TypeConverter &typeConverter,
                             bool enableExperimentalCudaTileOps,
                             cuda_tile::BytecodeVersion targetBytecodeVersion);

/// Verify the state-free type and shape contract of a matmul in a tiled
/// kernel. Emits a diagnostic on `op` when the contract is invalid.
LogicalResult validateMatmulLowerable(MatmulOp op);

/// Emit the CUDA Tile implementation of a validated pointwise operation.
/// `operands` must contain the strategy-adapted values in source operand order.
/// Shared by both codegen strategies.
LogicalResult lowerPointwiseOp(
    Operation *op, ArrayRef<Value> operands, cuda_tile::TileType resultType,
    ConversionPatternRewriter &rewriter, bool enableExperimentalCudaTileOps,
    cuda_tile::BytecodeVersion targetBytecodeVersion);

/// Whether the staged reduction-body conversion can lower this floating-point
/// comparison predicate.
bool isReductionBodyCmpFPredicateSupported(arith::CmpFPredicate predicate);

/// ----- Implemented in `PointwiseOps.cpp` ------------------------------------

/// Shared per-op legality check for pointwise operations. This is a pure
/// predicate over the op's element types / attributes: it does not consult the
/// rewriter or any conversion-driver state. It is invoked by the pointwise
/// conversion patterns of both codegen strategies.
///
/// On failure the diagnostic is emitted on `op`, matching the error that the
/// conversion pattern would have produced.
LogicalResult validatePointwiseOpLowerable(Operation *op);

/// Verify that a splat input is scalar before either codegen strategy lowers
/// it.
LogicalResult validateSplatOpLowerable(SplatOp op);

/// Shared pre-rewrite legality check for `ConstantOp`. Constants do not have
/// the `Elementwise` trait and use this check directly. Pure predicate over
/// the constant's result type and value attribute (a tensor-typed constant
/// must be a splat literal);
/// it does not consult the rewriter or the type converter. Shared by both
/// codegen strategies and emits the diagnostic on `op`.
LogicalResult validateConstantOpLowerable(ConstantOp op);

/// Shared state-free builders used by both codegen strategies.
Value buildExp(OpBuilder &rewriter, Location loc, Value tile,
               ExpRoundingMode mode);
Value buildErfApprox(OpBuilder &rewriter, Location loc, Value tile);

/// ----- Implemented in `EmitHelpers.cpp` -------------------------------------

/// Convert an element's representation without constructing a tile.
Type convertElementType(MLIRContext *context, Type type);

/// Construct an actual compute or ABI tile without reporting diagnostics.
/// Returns a null type on failure.
cuda_tile::TileType getTileType(ArrayRef<int64_t> shape, Type elementType);

/// Validate a tile type before conversion, reporting invalid types at loc.
LogicalResult validateTileType(Location loc, ArrayRef<int64_t> shape,
                               Type elementType);

/// Report FP4 results, region arguments, or reduction combines of `op` that
/// would need scalar CUDA Tile tiles. Nested operations are not visited.
LogicalResult validateFP4Representable(Operation *op);

/// Create load/store optimization hints. Returns null when `allowTma` is true
/// and `latency` is negative, which are the CUDA Tile defaults.
cuda_tile::OptimizationHintsAttr
createLoadStoreOptimizationHints(MLIRContext *ctx, bool allowTma,
                                 int32_t latency);

/// Create entry-point optimization hints with all launch options present.
cuda_tile::OptimizationHintsAttr
createEntryOptimizationHints(MLIRContext *ctx, int32_t numCTAs,
                             int32_t occupancy, int32_t numWarps,
                             int32_t minCTAsPerSM = 1);

/// Create constant tile (floating-point).
///
/// \param type Shaped type with the original element type.
Value createConstant(OpBuilder &rewriter, Location loc, ShapedType type,
                     double value);

/// Create constant tile (integer).
///
/// \param type Shaped type with the converted element type (signless).
Value createConstant(OpBuilder &rewriter, Location loc, ShapedType type,
                     int64_t value);

/// Get signedness enum value for the given TensorIR integer type.
cuda_tile::Signedness getSignedness(Type type);

/// Reduction emission helper.
/// Currently supports only floating-point types.
struct ReductionEmissionHelper {
  ReductionMode mode;
  Type elementType;

  /// Get the identity value for the reduction operation.
  /// - add, amax, avg, norm1, norm2: 0.0 (additive identity)
  /// - mul, mul_no_zeros: 1.0 (multiplicative identity)
  /// - max: -infinity (all values are greater)
  /// - min: +infinity (all values are smaller)
  Attribute getIdentity(OpBuilder &rewriter);

  /// Build the prologue transformation for a reduction operation.
  /// - amax, norm1: Takes absolute value.
  /// - norm2: Squares the value.
  /// - mul_no_zeros: Replaces zeros with ones.
  /// - other modes: passthrough.
  Value buildPrologue(OpBuilder &rewriter, Value inputTile);

  /// Build the reduction transformation for a reduction operation.
  /// - add, avg, norm1, norm2: Add the value to the accumulator.
  /// - mul, mul_no_zeros: Multiply the value by the accumulator.
  /// - max, amax: Select the maximum value.
  /// - min: Select the minimum value.
  Value buildReduction(OpBuilder &rewriter, Value accumulator, Value tile);

  /// Build the epilogue transformation for a reduction operation.
  /// - norm2: Applies square root (L2 norm).
  /// - avg: Divides by reduction size for average.
  /// - other modes: passthrough.
  Value buildEpilogue(OpBuilder &rewriter, Value outputTile,
                      int64_t reductionSize);
};

} // namespace tensor_to_cuda_tile
} // namespace mlir::nv_tensor_ir

#endif // TENSOR_IR_CONVERSION_TENSORTOCUDATILE_TENSORTOCUDATILEINTERNAL_H_
