// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef TENSOR_IR_LIB_TRANSFORM_CONTRACTIONTILING_H
#define TENSOR_IR_LIB_TRANSFORM_CONTRACTIONTILING_H

/// Building blocks that grid formation uses to strip-mine the contracting
/// dimensions of reductions and matrix products. Grid formation materializes
/// contraction operands one strip at a time inside an `scf.for` nest whose
/// induction variables are the contracting tile coordinates; these helpers
/// choose strip extents, build the loop nest, neutralize out-of-bounds strip
/// elements, and combine strips into the carried accumulators.

#include "tensor_ir/Dialect/TensorIR.h"

#include "mlir/Dialect/SCF/IR/SCF.h"

#include <optional>

namespace mlir::nv_tensor_ir {

/// Partition a contracting shape into power-of-two strip extents whose product
/// does not exceed `reductionTileSize`. Available bits are distributed evenly
/// across dimensions, rounding up so earlier dimensions receive larger strips.
SmallVector<int64_t>
calculateReductionTileShape(ArrayRef<int64_t> reductionShape,
                            int64_t reductionTileSize);

/// Return the neutral identity of an add, mul, max, or min reduction for
/// `elementType`, or null for other modes.
Attribute getReductionIdentity(OpBuilder &builder, ReductionMode mode,
                               Type elementType);

/// Create a constant tensor filled with `value`.
Value createSplatConstant(OpBuilder &builder, Location loc,
                          RankedTensorType type, Attribute value);

/// Return the load padding that keeps out-of-bounds strip elements of `tile`
/// neutral for a built-in reduction, or null when the strip must be masked.
TilePaddingAttr
getReductionLoadPadding(OpBuilder &builder, ReductionMode mode,
                        Attribute identity, Value tile,
                        ArrayRef<int64_t> contractingDimensions);

/// Return the load padding that keeps out-of-bounds strip elements of every
/// tile in `tiles` neutral for the user-defined reduction `reduce`, or null
/// when the strips must be masked.
TilePaddingAttr
getReductionLoadPadding(OpBuilder &builder, ReduceUDOp reduce, ValueRange tiles,
                        ArrayRef<int64_t> contractingDimensions);

/// Return the load that produces `tile` when padding that load keeps every
/// out-of-bounds contracting element of `tile` equal to the neutral value
/// `padding`, or null, and set `padding` to the padding of that load.
/// Transposes, broadcasts of parallel dimensions, and floating-point
/// conversions preserve the padding. An absolute value or a square is
/// nonnegative, so zero load padding is also neutral for its maximum.
/// Broadcasting a contracting dimension needs a mask, because the load cannot
/// pad that axis. A load that already carries a different padding is shared
/// with another contraction, so it cannot be padded again.
LoadOp getPaddableLoad(Value tile, ArrayRef<int64_t> contractingDimensions,
                       TilePaddingAttr &padding);

/// Return a mask of shape `tiles` that is true for the in-bounds elements of
/// the contracting strips with extents `tiles` over full extents `extents` at
/// strip coordinates `coordinates` (null for a dimension that has a single
/// strip). Returns null when every strip is full.
Value createContractionMask(OpBuilder &builder, Location loc,
                            ArrayRef<int64_t> extents, ArrayRef<int64_t> tiles,
                            ArrayRef<Value> coordinates);

/// Expand a contraction mask from createContractionMask to an operand strip of
/// shape `tileShape` whose contracting dimensions are `contractingDimensions`.
/// Returns null for a null mask.
Value expandContractionMask(OpBuilder &builder, Location loc, Value mask,
                            ArrayRef<int64_t> contractingDimensions,
                            ArrayRef<int64_t> tileShape);

/// Replace the elements of `tile` where `mask` is false with `neutral`.
Value applyPaddingMask(OpBuilder &builder, Location loc, Value tile, Value mask,
                       Attribute neutral);

/// Loop nest over the contracting dimensions that need more than one strip.
struct ContractionLoopNest {
  /// Generated loops, from outermost to innermost.
  SmallVector<scf::ForOp> loops;
  /// Strip coordinate of each contracting dimension; null for a dimension
  /// whose extent fits in a single strip.
  SmallVector<Value> coordinates;
  /// Accumulators carried into the innermost loop body.
  SmallVector<Value> carried;
};

/// Create the loop nest at the builder's insertion point and leave the
/// insertion point before the innermost yield. `initialValues` seed the
/// carried accumulators. `lowerBound` and `upperBound` override the strip
/// range of a single contracting dimension.
ContractionLoopNest createContractionLoopNest(OpBuilder &builder, Location loc,
                                              ArrayRef<int64_t> extents,
                                              ArrayRef<int64_t> tiles,
                                              ValueRange initialValues,
                                              Value lowerBound = {},
                                              Value upperBound = {});

/// Yield `values` from the innermost loop and each loop's results from its
/// parent.
void setContractionLoopYields(ArrayRef<scf::ForOp> loops, ValueRange values);

/// Combine the carried accumulator with a strip using `accumulation`: add,
/// mul, max, or min.
Value createAccumulatorStep(OpBuilder &builder, Location loc,
                            ReductionMode accumulation, Value accumulator,
                            Value tile);

/// Lift the scalar body of `reduce` to elementwise operations combining the
/// carried `accumulators` with the strip `tiles` of shape `tileShape`.
FailureOr<SmallVector<Value>>
liftReductionBody(ReduceUDOp reduce, ValueRange accumulators, ValueRange tiles,
                  ArrayRef<int64_t> tileShape, OpBuilder &builder);

/// Return true if the untiled computation producing `value` contains another
/// contraction.
bool hasNestedContraction(Value value);

} // namespace mlir::nv_tensor_ir

#endif // TENSOR_IR_LIB_TRANSFORM_CONTRACTIONTILING_H
