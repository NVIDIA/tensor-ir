// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Dialect/TensorIR.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/IRMapping.h"

#include "llvm/ADT/STLExtras.h"

using namespace mlir;
using namespace mlir::nv_tensor_ir;

//===----------------------------------------------------------------------===//
// TileableOpInterface
//===----------------------------------------------------------------------===//

FailureOr<SmallVector<AffineMap>>
nv_tensor_ir::detail::getDefaultTileOperandMaps(Operation *op) {
  auto domain = dyn_cast<IterationDomainOpInterface>(op);
  if (!domain) {
    return failure();
  }
  // Renumber the loops so that the dimensions of the first result come
  // first, followed by the remaining loops in loop order.
  MLIRContext *context = op->getContext();
  AffineMap result = domain.getResultIndexingMaps().front();
  SmallVector<AffineExpr> replacements(result.getNumDims());
  for (auto [axis, expr] : llvm::enumerate(result.getResults())) {
    if (auto dim = dyn_cast<AffineDimExpr>(expr)) {
      replacements[dim.getPosition()] = getAffineDimExpr(axis, context);
    }
  }
  unsigned next = result.getNumResults();
  for (AffineExpr &expr : replacements) {
    if (!expr) {
      expr = getAffineDimExpr(next++, context);
    }
  }
  SmallVector<AffineMap> maps;
  for (auto [operand, map] : llvm::zip_equal(domain.getDataOperands(),
                                             domain.getOperandIndexingMaps())) {
    if (isa<RankedTensorType>(operand->get().getType())) {
      maps.push_back(map.replaceDimsAndSymbols(replacements, {}, next, 0));
    }
  }
  return maps;
}

FailureOr<SmallVector<Value>>
nv_tensor_ir::detail::cloneOverTiles(Operation *op, OpBuilder &builder,
                                     ArrayRef<Value> operands,
                                     ArrayRef<int64_t> shape) {
  if (auto domain = dyn_cast<IterationDomainOpInterface>(op);
      domain && domain.hasReductionLoops()) {
    return op->emitOpError("iterates reduction loops that tile generation "
                           "does not cover");
  }
  IRMapping mapping;
  SmallVector<unsigned> dropped;
  for (auto [index, original, operand] :
       llvm::enumerate(op->getOperands(), operands)) {
    if (operand) {
      mapping.map(original, operand);
    } else {
      dropped.push_back(index);
    }
  }
  Operation *clone = builder.clone(*op, mapping);
  for (unsigned index : llvm::reverse(dropped)) {
    clone->eraseOperand(index);
  }
  SmallVector<Value> results;
  for (Value result : clone->getResults()) {
    if (auto type = dyn_cast<RankedTensorType>(result.getType())) {
      result.setType(RankedTensorType::get(shape, type.getElementType()));
    }
    results.push_back(result);
  }
  return results;
}

/// An operand tile that already has the tile shape is the broadcast tile.
FailureOr<SmallVector<Value>>
BroadcastOp::generateTile(OpBuilder &builder, ArrayRef<Value> operands,
                          ArrayRef<int64_t> shape, ValueRange coordinates) {
  auto type =
      RankedTensorType::get(shape, getOutput().getType().getElementType());
  Value input = operands.front();
  if (input.getType() == type) {
    return SmallVector<Value>{input};
  }
  return SmallVector<Value>{
      BroadcastOp::create(builder, getLoc(), type, input).getResult()};
}

/// A reshape that only inserts or removes unit dimensions maps the non-unit
/// input dimensions, in order, to the non-unit output dimensions.
FailureOr<SmallVector<AffineMap>>
nv_tensor_ir::detail::getUnitReshapeTileOperandMaps(
    MLIRContext *context, ArrayRef<int64_t> inputShape,
    ArrayRef<int64_t> outputShape) {
  SmallVector<AffineExpr> exprs;
  size_t outputAxis = 0;
  auto skipUnits = [&] {
    while (outputAxis < outputShape.size() && outputShape[outputAxis] == 1) {
      ++outputAxis;
    }
  };
  for (int64_t extent : inputShape) {
    if (extent == 1) {
      exprs.push_back(getAffineConstantExpr(0, context));
      continue;
    }
    skipUnits();
    if (outputAxis == outputShape.size() || outputShape[outputAxis] != extent) {
      return failure();
    }
    exprs.push_back(getAffineDimExpr(outputAxis++, context));
  }
  skipUnits();
  if (outputAxis != outputShape.size()) {
    return failure();
  }
  return SmallVector<AffineMap>{
      AffineMap::get(outputShape.size(), 0, exprs, context)};
}

FailureOr<SmallVector<AffineMap>> ReshapeOp::getTileOperandMaps() {
  ArrayRef<int64_t> inputShape = getInput().getType().getShape();
  ArrayRef<int64_t> outputShape = getOutput().getType().getShape();
  FailureOr<SmallVector<AffineMap>> maps =
      detail::getUnitReshapeTileOperandMaps(getContext(), inputShape,
                                            outputShape);
  if (failed(maps)) {
    return failure();
  }
  bool inNormalizedCompute = isa_and_present<ComputeOp>((*this)->getParentOp());
  auto inputDyn = getInput().getDefiningOp<DynamicDimsOpInterface>();
  bool hasBothDynamicDims = !getDynamicDims().empty() && inputDyn &&
                            !inputDyn.getDynamicDims().empty();
  unsigned inputResultNumber =
      inputDyn ? cast<OpResult>(getInput()).getResultNumber() : 0;
  for (auto [inputAxis, expr] : llvm::enumerate(maps->front().getResults())) {
    auto dim = dyn_cast<AffineDimExpr>(expr);
    if (!dim || !ShapedType::isDynamic(inputShape[inputAxis])) {
      continue;
    }
    if (hasBothDynamicDims) {
      if (inputDyn.getDimensionSize(inputResultNumber, inputAxis) !=
          getDimensionSize(0, dim.getPosition())) {
        return failure();
      }
    } else if (!inNormalizedCompute) {
      return failure();
    }
  }
  return maps;
}

/// A slice from the origin with unit strides shares tile coordinates with its
/// input.
FailureOr<SmallVector<AffineMap>> SliceOp::getTileOperandMaps() {
  if (llvm::any_of(getStarts(), [](int64_t start) { return start != 0; }) ||
      llvm::any_of(getStrides(), [](int64_t stride) { return stride != 1; })) {
    return failure();
  }
  return SmallVector<AffineMap>{AffineMap::getMultiDimIdentityMap(
      getOutput().getType().getRank(), getContext())};
}

/// The elements of a tile beyond the slice are outside the slice's
/// destination, so the input tile is the slice tile.
FailureOr<SmallVector<Value>> SliceOp::generateTile(OpBuilder &builder,
                                                    ArrayRef<Value> operands,
                                                    ArrayRef<int64_t> shape,
                                                    ValueRange coordinates) {
  return SmallVector<Value>{operands.front()};
}

FailureOr<SmallVector<Value>> ConstantOp::generateTile(OpBuilder &builder,
                                                       ArrayRef<Value> operands,
                                                       ArrayRef<int64_t> shape,
                                                       ValueRange coordinates) {
  auto splat = dyn_cast<SplatElementsAttr>(getValue());
  if (!splat) {
    return emitOpError("requires a splat value to be tiled");
  }
  auto type = RankedTensorType::get(
      shape, cast<RankedTensorType>(getType()).getElementType());
  auto value = cast<TypedAttr>(
      DenseElementsAttr::get(type, splat.getSplatValue<Attribute>()));
  return SmallVector<Value>{
      ConstantOp::create(builder, getLoc(), type, value).getResult()};
}

FailureOr<SmallVector<Value>>
FromIndexOp::generateTile(OpBuilder &builder, ArrayRef<Value> operands,
                          ArrayRef<int64_t> shape, ValueRange coordinates) {
  Type elementType = getResult().getType().getElementType();
  Value scalar = operands.front();
  auto resultType = RankedTensorType::get(shape, elementType);
  if (llvm::all_of(shape, [](int64_t extent) { return extent == 1; })) {
    Value result = FromIndexOp::create(builder, getLoc(), resultType, scalar);
    return SmallVector<Value>{result};
  }
  SmallVector<int64_t> unitShape(shape.size(), 1);
  auto unitType = RankedTensorType::get(unitShape, elementType);
  Value unit = FromIndexOp::create(builder, getLoc(), unitType, scalar);
  Value result =
      BroadcastOp::create(builder, getLoc(), resultType, unit, ValueRange{});
  return SmallVector<Value>{result};
}

/// The tile at coordinate `c` along the iota dimension holds `c * extent`
/// plus a local iota. Floating-point iotas count in unsigned integers.
FailureOr<SmallVector<Value>> IotaOp::generateTile(OpBuilder &builder,
                                                   ArrayRef<Value> operands,
                                                   ArrayRef<int64_t> shape,
                                                   ValueRange coordinates) {
  Location loc = getLoc();
  Type element = getOutput().getType().getElementType();
  auto integer = element.isFloat()
                     ? builder.getIntegerType(32, /*isSigned=*/false)
                     : cast<IntegerType>(element);
  auto indexType = RankedTensorType::get(shape, integer);
  Value local =
      IotaOp::create(builder, loc, indexType, getDimension(), ValueRange{});
  Value extent =
      arith::ConstantIndexOp::create(builder, loc, shape[getDimension()]);
  Value origin =
      arith::MulIOp::create(builder, loc, coordinates[getDimension()], extent);
  Value scalar = arith::IndexCastOp::create(
      builder, loc, builder.getIntegerType(integer.getWidth()), origin);
  if (scalar.getType() != integer) {
    scalar = UnrealizedConversionCastOp::create(builder, loc,
                                                TypeRange{integer}, scalar)
                 .getResult(0);
  }
  Value offset = SplatOp::create(builder, loc, indexType, scalar, ValueRange{});
  Value result = AddOp::create(builder, loc, local, offset);
  if (element.isFloat()) {
    auto signlessType = RankedTensorType::get(shape, builder.getI32Type());
    result =
        UnrealizedConversionCastOp::create(builder, loc, signlessType, result)
            .getResult(0);
    result = arith::UIToFPOp::create(
        builder, loc, RankedTensorType::get(shape, element), result);
  }
  return SmallVector<Value>{result};
}
