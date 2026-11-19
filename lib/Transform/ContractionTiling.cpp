// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "ContractionTiling.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Transforms/RegionUtils.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/MathExtras.h"

#include <limits>

using namespace mlir;
using namespace mlir::nv_tensor_ir;

SmallVector<int64_t>
nv_tensor_ir::calculateReductionTileShape(ArrayRef<int64_t> reductionShape,
                                          int64_t reductionTileSize) {
  SmallVector<int64_t> tileShape;
  for (auto [index, size] : llvm::enumerate(reductionShape)) {
    int64_t maximum = int64_t{1} << llvm::Log2_64_Ceil(uint64_t(size));
    size_t remainingDimensions = reductionShape.size() - index;
    int bitsPerDimension = llvm::divideCeil(
        llvm::countr_zero(uint64_t(reductionTileSize)), remainingDimensions);
    int64_t mean = int64_t{1} << bitsPerDimension;
    tileShape.push_back(std::min(mean, maximum));
    reductionTileSize /= tileShape.back();
  }
  return tileShape;
}

/// Neutral values:
/// - add: 0.0 for float, 0 for integer.
/// - mul: 1.0 for float, 1 for integer.
/// - max: -infinity for float, signed/unsigned minimum for integer.
/// - min: +infinity for float, signed/unsigned maximum for integer.
Attribute nv_tensor_ir::getReductionIdentity(OpBuilder &builder,
                                             ReductionMode mode,
                                             Type elementType) {
  auto getInteger = [&](const APInt &value) {
    return builder.getIntegerAttr(elementType, value);
  };
  switch (mode) {
  case ReductionMode::add:
    return elementType.isFloat()
               ? Attribute(builder.getFloatAttr(elementType, 0.0))
               : Attribute(
                     getInteger(APInt(elementType.getIntOrFloatBitWidth(), 0)));
  case ReductionMode::mul:
    return elementType.isFloat()
               ? Attribute(builder.getFloatAttr(elementType, 1.0))
               : Attribute(
                     getInteger(APInt(elementType.getIntOrFloatBitWidth(), 1)));
  case ReductionMode::max: {
    if (elementType.isFloat()) {
      return builder.getFloatAttr(elementType,
                                  -std::numeric_limits<double>::infinity());
    }
    unsigned width = elementType.getIntOrFloatBitWidth();
    return getInteger(elementType.isSignedInteger()
                          ? APInt::getSignedMinValue(width)
                          : APInt::getMinValue(width));
  }
  case ReductionMode::min: {
    if (elementType.isFloat()) {
      return builder.getFloatAttr(elementType,
                                  std::numeric_limits<double>::infinity());
    }
    unsigned width = elementType.getIntOrFloatBitWidth();
    return getInteger(elementType.isSignedInteger()
                          ? APInt::getSignedMaxValue(width)
                          : APInt::getMaxValue(width));
  }
  default:
    return {};
  }
}

Value nv_tensor_ir::createSplatConstant(OpBuilder &builder, Location loc,
                                        RankedTensorType type,
                                        Attribute value) {
  auto dense =
      cast<DenseTypedElementsAttr>(DenseElementsAttr::get(type, value));
  return ConstantOp::create(builder, loc, type, cast<TypedAttr>(dense));
}

LoadOp nv_tensor_ir::getPaddableLoad(Value tile,
                                     ArrayRef<int64_t> contractingDimensions,
                                     TilePaddingAttr &padding) {
  SmallVector<int64_t> dimensions(
      cast<RankedTensorType>(tile.getType()).getRank(), -1);
  for (int64_t dimension : contractingDimensions) {
    dimensions[dimension] = dimension;
  }
  Value value = tile;
  while (Operation *op = value.getDefiningOp()) {
    if (auto load = dyn_cast<LoadOp>(op)) {
      TilePaddingAttr existing = load.getPaddingAttr();
      return !existing || existing == padding ? load : LoadOp();
    }
    auto square = dyn_cast<MulOp>(op);
    if (isa<AbsOp>(op) || (square && square.getLhs() == square.getRhs())) {
      if (padding.getValue() == TilePadding::NegInf) {
        padding = TilePaddingAttr::get(op->getContext(), TilePadding::Zero);
      }
      value = op->getOperand(0);
      continue;
    }
    if (auto transpose = dyn_cast<TransposeOp>(op)) {
      SmallVector<int64_t> inputDimensions(dimensions.size());
      for (auto [resultDimension, inputDimension] :
           llvm::enumerate(transpose.getPermutation())) {
        inputDimensions[inputDimension] = dimensions[resultDimension];
      }
      dimensions = std::move(inputDimensions);
      value = transpose.getInput();
      continue;
    }
    if (auto broadcast = dyn_cast<BroadcastOp>(op)) {
      auto inputShape = broadcast.getInput().getType().getShape();
      auto outputShape = broadcast.getOutput().getType().getShape();
      for (auto [dimension, inputExtent, outputExtent] :
           llvm::zip_equal(dimensions, inputShape, outputShape)) {
        if (dimension >= 0 && inputExtent != outputExtent) {
          return {};
        }
      }
      value = broadcast.getInput();
      continue;
    }
    if (auto reshape = dyn_cast<ReshapeOp>(op)) {
      // Loads restore their degenerate dimensions with a reshape that only
      // inserts unit dimensions. Pair the remaining dimensions in order.
      ArrayRef<int64_t> inputShape = reshape.getInput().getType().getShape();
      ArrayRef<int64_t> outputShape = reshape.getOutput().getType().getShape();
      auto isNonUnit = [](int64_t extent) { return extent != 1; };
      if (!llvm::equal(llvm::make_filter_range(inputShape, isNonUnit),
                       llvm::make_filter_range(outputShape, isNonUnit))) {
        return {};
      }
      SmallVector<int64_t> inputDimensions(inputShape.size(), -1);
      auto output = llvm::seq<size_t>(outputShape.size()).begin();
      for (auto [inputDimension, inputExtent] : llvm::enumerate(inputShape)) {
        if (inputExtent == 1) {
          continue;
        }
        while (outputShape[*output] == 1) {
          ++output;
        }
        inputDimensions[inputDimension] = dimensions[*output++];
      }
      dimensions = std::move(inputDimensions);
      value = reshape.getInput();
      continue;
    }
    auto convert = dyn_cast<ConvertOp>(op);
    if (!convert ||
        !isa<FloatType>(convert.getInput().getType().getElementType()) ||
        !isa<FloatType>(convert.getOutput().getType().getElementType())) {
      return {};
    }
    value = convert.getInput();
  }
  return {};
}

/// The contraction needs zero for add, -infinity for float max, and +infinity
/// for float min.
TilePaddingAttr
nv_tensor_ir::getReductionLoadPadding(OpBuilder &builder, ReductionMode mode,
                                      Attribute identity, Value tile,
                                      ArrayRef<int64_t> contractingDimensions) {
  TilePaddingAttr padding;
  switch (mode) {
  case ReductionMode::add:
    padding = TilePaddingAttr::get(builder.getContext(), TilePadding::Zero);
    break;
  case ReductionMode::max:
    if (isa<FloatAttr>(identity)) {
      padding = TilePaddingAttr::get(builder.getContext(), TilePadding::NegInf);
    }
    break;
  case ReductionMode::min:
    if (isa<FloatAttr>(identity)) {
      padding = TilePaddingAttr::get(builder.getContext(), TilePadding::PosInf);
    }
    break;
  default:
    break;
  }
  if (!padding || !getPaddableLoad(tile, contractingDimensions, padding)) {
    return {};
  }
  return padding;
}

/// Check that the body of `reduce` combines each accumulator with its input
/// using AddFOp/AddIOp for Zero, MaximumFOp for NegInf, or MinimumFOp for
/// PosInf padding.
static bool reductionBodyPreservesPadding(ReduceUDOp reduce,
                                          TilePadding padding) {
  Block &body = reduce.getBodyRegion().front();
  auto yield = cast<YieldOp>(body.getTerminator());
  size_t inputCount = reduce.getNumOperands();
  if (body.getNumArguments() != inputCount * 2 ||
      yield.getNumOperands() != inputCount) {
    return false;
  }
  for (size_t index = 0; index < inputCount; ++index) {
    Operation *combiner = yield.getOperand(index).getDefiningOp();
    if (!combiner || combiner->getNumOperands() != 2 ||
        combiner->getNumResults() != 1) {
      return false;
    }
    Value accumulator = body.getArgument(index);
    Value input = body.getArgument(inputCount + index);
    if (!((combiner->getOperand(0) == accumulator &&
           combiner->getOperand(1) == input) ||
          (combiner->getOperand(0) == input &&
           combiner->getOperand(1) == accumulator))) {
      return false;
    }
    switch (padding) {
    case TilePadding::Zero:
      if (!isa<arith::AddFOp, arith::AddIOp>(combiner)) {
        return false;
      }
      break;
    case TilePadding::NegInf:
      if (!isa<arith::MaximumFOp>(combiner)) {
        return false;
      }
      break;
    case TilePadding::PosInf:
      if (!isa<arith::MinimumFOp>(combiner)) {
        return false;
      }
      break;
    default:
      return false;
    }
  }
  return true;
}

/// All inputs must share one identity, and the combiner must preserve it.
TilePaddingAttr
nv_tensor_ir::getReductionLoadPadding(OpBuilder &builder, ReduceUDOp reduce,
                                      ValueRange tiles,
                                      ArrayRef<int64_t> contractingDimensions) {
  if (reduce.getIdentity().empty()) {
    return {};
  }
  Attribute identity = reduce.getIdentity()[0];
  Type elementType = cast<TypedAttr>(identity).getType();
  TilePadding padding;
  if (identity ==
      getReductionIdentity(builder, ReductionMode::add, elementType)) {
    padding = TilePadding::Zero;
  } else if (isa<FloatAttr>(identity) &&
             identity == getReductionIdentity(builder, ReductionMode::max,
                                              elementType)) {
    padding = TilePadding::NegInf;
  } else if (isa<FloatAttr>(identity) &&
             identity == getReductionIdentity(builder, ReductionMode::min,
                                              elementType)) {
    padding = TilePadding::PosInf;
  } else {
    return {};
  }

  TilePaddingAttr loadPadding;
  for (auto [tile, tileIdentity] :
       llvm::zip_equal(tiles, reduce.getIdentity())) {
    auto tilePadding = TilePaddingAttr::get(builder.getContext(), padding);
    if (tileIdentity != identity ||
        !getPaddableLoad(tile, contractingDimensions, tilePadding) ||
        (loadPadding && tilePadding != loadPadding)) {
      return {};
    }
    loadPadding = tilePadding;
  }
  if (!reductionBodyPreservesPadding(reduce, padding)) {
    return {};
  }
  return loadPadding;
}

/// Combine `combined` with a mask over `contractionTileShape` that is true
/// where strip dimension `dimension` is in bounds. Returns `combined` when the
/// dimension's strips are always full.
static Value updateContractionMask(OpBuilder &builder, Location loc,
                                   Value combined, int64_t extent, int64_t tile,
                                   size_t dimension,
                                   ArrayRef<int64_t> contractionTileShape,
                                   Value coordinate) {
  if (extent % tile == 0) {
    return combined;
  }

  Type indexElementType = IntegerType::get(
      builder.getContext(), 32, IntegerType::SignednessSemantics::Unsigned);
  auto indexType = RankedTensorType::get({tile}, indexElementType);
  Value offsetTile;
  if (coordinate) {
    Value tileSize = arith::ConstantIndexOp::create(builder, loc, tile);
    Value offset = arith::MulIOp::create(builder, loc, coordinate, tileSize);
    Value signless =
        arith::IndexCastOp::create(builder, loc, builder.getI32Type(), offset);
    Value converted = UnrealizedConversionCastOp::create(
                          builder, loc, TypeRange{indexElementType}, signless)
                          .getResult(0);
    offsetTile =
        SplatOp::create(builder, loc, indexType, converted, ValueRange{});
  }
  Value indices = IotaOp::create(builder, loc, indexType, /*dimension=*/0,
                                 /*dynamic_sizes=*/ValueRange{});
  if (offsetTile) {
    indices = AddOp::create(builder, loc, indexType, offsetTile, indices);
  }

  Value bound =
      createSplatConstant(builder, loc, indexType,
                          builder.getIntegerAttr(indexElementType, extent));
  Value mask =
      CmpOp::create(builder, loc, Comparator::lt, indices, bound).getResult();
  if (contractionTileShape.size() > 1) {
    SmallVector<int64_t> expandedShape(contractionTileShape.size(), 1);
    expandedShape[dimension] = tile;
    mask = ReshapeOp::create(
        builder, loc, RankedTensorType::get(expandedShape, builder.getI1Type()),
        mask);
    if (expandedShape != contractionTileShape) {
      mask = BroadcastOp::create(
          builder, loc,
          RankedTensorType::get(contractionTileShape, builder.getI1Type()),
          mask);
    }
  }
  return combined ? AndOp::create(builder, loc, combined, mask) : mask;
}

Value nv_tensor_ir::createContractionMask(OpBuilder &builder, Location loc,
                                          ArrayRef<int64_t> extents,
                                          ArrayRef<int64_t> tiles,
                                          ArrayRef<Value> coordinates) {
  Value mask;
  for (auto [index, extent, tile, coordinate] :
       llvm::enumerate(extents, tiles, coordinates)) {
    mask = updateContractionMask(builder, loc, mask, extent, tile, index, tiles,
                                 coordinate);
  }
  return mask;
}

/// Insert the non-contracting dimensions at extent one, then broadcast them.
Value nv_tensor_ir::expandContractionMask(
    OpBuilder &builder, Location loc, Value mask,
    ArrayRef<int64_t> contractingDimensions, ArrayRef<int64_t> tileShape) {
  if (!mask) {
    return {};
  }
  auto maskType = cast<RankedTensorType>(mask.getType());
  SmallVector<int64_t> expandedShape(tileShape.size(), 1);
  for (auto [dimension, tile] :
       llvm::zip_equal(contractingDimensions, maskType.getShape())) {
    expandedShape[dimension] = tile;
  }
  Type maskElementType = builder.getI1Type();
  if (!llvm::equal(maskType.getShape(), expandedShape)) {
    mask = ReshapeOp::create(
        builder, loc, RankedTensorType::get(expandedShape, maskElementType),
        mask);
  }
  if (expandedShape != tileShape) {
    mask = BroadcastOp::create(
        builder, loc, RankedTensorType::get(tileShape, maskElementType), mask);
  }
  return mask;
}

Value nv_tensor_ir::applyPaddingMask(OpBuilder &builder, Location loc,
                                     Value tile, Value mask,
                                     Attribute neutral) {
  if (!mask) {
    return tile;
  }
  auto tileType = cast<RankedTensorType>(tile.getType());
  Value neutralTile = createSplatConstant(builder, loc, tileType, neutral);
  return BinarySelectOp::create(builder, loc, tileType, mask, tile,
                                neutralTile);
}

/// Loops iterate from 0 to ceil(extent / tile) with step 1.
ContractionLoopNest nv_tensor_ir::createContractionLoopNest(
    OpBuilder &builder, Location loc, ArrayRef<int64_t> extents,
    ArrayRef<int64_t> tiles, ValueRange initialValues, Value lowerBound,
    Value upperBound) {
  ContractionLoopNest result;
  result.coordinates.resize(extents.size());
  result.carried.assign(initialValues.begin(), initialValues.end());
  Value zero;
  Value one;
  for (auto [index, extent, tile] : llvm::enumerate(extents, tiles)) {
    if (extent <= tile && !lowerBound) {
      continue;
    }
    if (!one) {
      zero = arith::ConstantIndexOp::create(builder, loc, 0);
      one = arith::ConstantIndexOp::create(builder, loc, 1);
    }
    Value upper = upperBound;
    if (!upper) {
      upper = arith::ConstantIndexOp::create(builder, loc,
                                             llvm::divideCeil(extent, tile));
    }
    Value lower = lowerBound ? lowerBound : zero;
    auto loop =
        scf::ForOp::create(builder, loc, lower, upper, one, result.carried);
    result.loops.push_back(loop);
    result.coordinates[index] = loop.getInductionVar();
    result.carried.assign(loop.getRegionIterArgs().begin(),
                          loop.getRegionIterArgs().end());
    builder.setInsertionPointToEnd(loop.getBody());
    auto yield = scf::YieldOp::create(builder, loc, result.carried);
    builder.setInsertionPoint(yield);
  }
  return result;
}

void nv_tensor_ir::setContractionLoopYields(ArrayRef<scf::ForOp> loops,
                                            ValueRange values) {
  assert(!loops.empty() && "expected at least one contraction loop");
  auto setYield = [&](scf::ForOp loop, ValueRange yielded) {
    auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
    yield.getResultsMutable().assign(yielded);
  };
  setYield(loops.back(), values);
  for (size_t index = loops.size() - 1; index > 0; --index) {
    scf::ForOp inner = loops[index];
    setYield(loops[index - 1], inner.getResults());
  }
}

Value nv_tensor_ir::createAccumulatorStep(OpBuilder &builder, Location loc,
                                          ReductionMode accumulation,
                                          Value accumulator, Value tile) {
  switch (accumulation) {
  case ReductionMode::add:
    return AddOp::create(builder, loc, accumulator, tile);
  case ReductionMode::mul:
    return MulOp::create(builder, loc, accumulator, tile);
  case ReductionMode::max:
    return MaxOp::create(builder, loc, accumulator, tile);
  case ReductionMode::min:
    return MinOp::create(builder, loc, accumulator, tile);
  default:
    llvm_unreachable("expected an accumulation mode");
  }
}

/// Scalar block arguments map to tile-shaped values, with an
/// UnrealizedConversionCastOp when the element types differ. Scalar arith
/// operations are cloned with ranked tensor result types, and the yielded
/// values become the updated accumulators.
FailureOr<SmallVector<Value>>
nv_tensor_ir::liftReductionBody(ReduceUDOp reduce, ValueRange accumulators,
                                ValueRange tiles, ArrayRef<int64_t> tileShape,
                                OpBuilder &builder) {
  Block &body = reduce.getBodyRegion().front();
  size_t inputCount = reduce.getNumOperands();
  if (body.getNumArguments() != inputCount * 2 ||
      accumulators.size() != inputCount || tiles.size() != inputCount) {
    return reduce.emitError(
        "user-defined reduction body does not match its inputs");
  }

  IRMapping mapping;
  for (size_t index = 0; index < inputCount; ++index) {
    auto mapBodyArgument = [&](BlockArgument argument,
                               Value tensor) -> LogicalResult {
      auto tensorType = dyn_cast<RankedTensorType>(tensor.getType());
      if (!tensorType) {
        return reduce.emitError(
            "strip-mined reduction body expects tensor values");
      }
      auto liftedType = RankedTensorType::get(tileShape, argument.getType());
      if (tensorType != liftedType) {
        tensor = UnrealizedConversionCastOp::create(
                     builder, reduce.getLoc(), TypeRange{liftedType}, tensor)
                     .getResult(0);
      }
      mapping.map(argument, tensor);
      return success();
    };
    if (failed(mapBodyArgument(body.getArgument(index), accumulators[index])) ||
        failed(mapBodyArgument(body.getArgument(inputCount + index),
                               tiles[index]))) {
      return failure();
    }
  }

  auto liftConstant = [&](arith::ConstantOp constant) -> LogicalResult {
    if (!constant.getType().isIntOrFloat()) {
      return constant.emitError(
          "strip mining requires an integer or floating-point constant");
    }
    auto type = RankedTensorType::get(tileShape, constant.getType());
    auto value = cast<TypedAttr>(
        DenseElementsAttr::get(type, ArrayRef<Attribute>{constant.getValue()}));
    auto tensorConstant =
        arith::ConstantOp::create(builder, constant.getLoc(), type, value);
    mapping.map(constant.getResult(), tensorConstant);
    return success();
  };

  // The body may capture scalars, including constants hoisted by canonicalize.
  // Map these before cloning so every operand (including yields) is tile-shaped.
  llvm::SetVector<Value> captures;
  getUsedValuesDefinedAbove(reduce.getBodyRegion(), captures);
  for (Value capture : captures) {
    if (auto constant = capture.getDefiningOp<arith::ConstantOp>()) {
      if (failed(liftConstant(constant))) {
        return failure();
      }
      continue;
    }
    Type elementType = capture.getType();
    if (!elementType.isIntOrFloat()) {
      return reduce.emitError(
          "strip mining requires integer or floating-point captures");
    }
    auto liftedType = RankedTensorType::get(tileShape, elementType);
    Value scalar = capture;
    // TensorIR integer tensors use explicit signedness, unlike scalar arith.
    if (auto integer = dyn_cast<IntegerType>(elementType);
        integer && integer.isSignless() && integer.getWidth() != 1) {
      elementType = IntegerType::get(builder.getContext(), integer.getWidth(),
                                     IntegerType::Signed);
      scalar = UnrealizedConversionCastOp::create(
                   builder, reduce.getLoc(), TypeRange{elementType}, scalar)
                   .getResult(0);
    }
    Value tensor = SplatOp::create(
        builder, reduce.getLoc(), RankedTensorType::get(tileShape, elementType),
        scalar, ValueRange{});
    if (tensor.getType() != liftedType) {
      tensor = UnrealizedConversionCastOp::create(builder, reduce.getLoc(),
                                                  TypeRange{liftedType}, tensor)
                   .getResult(0);
    }
    mapping.map(capture, tensor);
  }

  for (Operation &operation : body.without_terminator()) {
    if (operation.getDialect() !=
            builder.getContext()->getLoadedDialect<arith::ArithDialect>() ||
        operation.getNumRegions() != 0) {
      return operation.emitError(
          "strip mining only supports arithmetic operations in a "
          "user-defined reduction body");
    }
    if (auto constant = dyn_cast<arith::ConstantOp>(operation)) {
      if (failed(liftConstant(constant))) {
        return failure();
      }
      continue;
    }
    if (operation.getNumResults() != 1 ||
        !operation.getResult(0).getType().isIntOrFloat()) {
      return operation.emitError(
          "strip mining requires single-result scalar arithmetic");
    }
    Operation *clone = builder.clone(operation, mapping);
    clone->getResult(0).setType(
        RankedTensorType::get(tileShape, operation.getResult(0).getType()));
    mapping.map(operation.getResult(0), clone->getResult(0));
  }

  auto yield = cast<YieldOp>(body.getTerminator());
  SmallVector<Value> results;
  results.reserve(yield.getNumOperands());
  for (auto [index, result] : llvm::enumerate(yield.getOperands())) {
    Value mapped = mapping.lookupOrNull(result);
    if (!mapped) {
      return yield.emitError(
          "user-defined reduction yield is not produced by its body");
    }
    Type accumulatorType = accumulators[index].getType();
    if (mapped.getType() != accumulatorType) {
      mapped = UnrealizedConversionCastOp::create(
                   builder, yield.getLoc(), TypeRange{accumulatorType}, mapped)
                   .getResult(0);
    }
    results.push_back(mapped);
  }
  return results;
}

static bool hasNestedContraction(Value value, DenseSet<Operation *> &seen) {
  Operation *op = value.getDefiningOp();
  if (!op || !seen.insert(op).second) {
    return false;
  }
  if (auto domain = dyn_cast<IterationDomainOpInterface>(op);
      domain && domain.hasReductionLoops()) {
    return true;
  }
  return llvm::any_of(op->getOperands(), [&](Value operand) {
    return isa<RankedTensorType>(operand.getType()) &&
           hasNestedContraction(operand, seen);
  });
}

bool nv_tensor_ir::hasNestedContraction(Value value) {
  DenseSet<Operation *> seen;
  return ::hasNestedContraction(value, seen);
}
