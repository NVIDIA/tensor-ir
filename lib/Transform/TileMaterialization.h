// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//===- TileMaterialization.h - Tiles of normalized computations -*- C++ -*-===//
//
// Grid formation materializes a computation tile by tile. A tile is a
// statically shaped box of a tensor addressed by tile coordinates; operations
// describe the tiles of their operands through TileableOpInterface maps.
//
//===----------------------------------------------------------------------===//

#ifndef TENSOR_IR_TRANSFORM_TILEMATERIALIZATION_H
#define TENSOR_IR_TRANSFORM_TILEMATERIALIZATION_H

#include "tensor_ir/Dialect/TensorIR.h"

#include "mlir/IR/PatternMatch.h"

#include "llvm/ADT/STLFunctionalExtras.h"

namespace mlir::nv_tensor_ir {

/// A tile: its static shape and its tile coordinates.
struct TileBox {
  SmallVector<int64_t> shape;
  SmallVector<Value> coordinates;
};

/// The tensor operands of `op`, in operand order.
inline auto getTensorOperands(Operation *op) {
  return llvm::make_filter_range(op->getOperands(), [](Value value) {
    return isa<RankedTensorType>(value.getType());
  });
}

/// The tile of `operand` that the tile of shape `shape` at `coordinates` of a
/// tile domain reads through `map`. Operand dimensions that `map` does not
/// map to a domain dimension, and unit operand dimensions, take extent 1 and
/// the coordinate `getZero` returns.
TileBox getOperandTile(Value operand, AffineMap map,
                       ArrayRef<Value> coordinates, ArrayRef<int64_t> shape,
                       llvm::function_ref<Value()> getZero);

/// The number of tiles of size `tile` that cover `extent`, as a static index
/// attribute or an index value.
OpFoldResult createTileCount(OpBuilder &builder, Location loc,
                             OpFoldResult extent, int64_t tile);

/// The product of `factors`, as a static index attribute or an index value.
/// Fails if a static partial product overflows.
FailureOr<OpFoldResult> createProduct(OpBuilder &builder, Location loc,
                                      ArrayRef<OpFoldResult> factors);

/// Materialize a producer at tile coordinates in its own tensor axes.
using TileMaterializationCallback = llvm::function_ref<FailureOr<Value>(
    Value, ArrayRef<Value>, ArrayRef<int64_t>, TilePaddingAttr)>;

/// Materialize a tensor dimension as a static index attribute or runtime index.
using ExtentMaterializationCallback =
    llvm::function_ref<FailureOr<OpFoldResult>(Value, int64_t)>;

/// Emit reduction loops and materialize their producers directly in each loop.
/// Returns the requested tile of every result in operation-result order.
FailureOr<SmallVector<Value>>
materializeReductionTiles(Operation *op, ArrayRef<int64_t> outputShape,
                          ArrayRef<Value> coordinates,
                          int64_t reductionTileSize, RewriterBase &builder,
                          TileMaterializationCallback materialize,
                          ExtentMaterializationCallback materializeExtent);

} // namespace mlir::nv_tensor_ir

#endif // TENSOR_IR_TRANSFORM_TILEMATERIALIZATION_H
