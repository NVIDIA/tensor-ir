// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Analysis/ComputeBoundary.h"
#include "tensor_ir/Utils/Utils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Transforms/RegionUtils.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/MathExtras.h"

#include "TileMaterialization.h"
#include <cstdint>
#include <limits>

using namespace mlir;
using namespace mlir::nv_tensor_ir;

static SmallVector<int64_t>
calculateReductionTileShape(ArrayRef<int64_t> reductionShape,
                            int64_t reductionTileSize) {
  SmallVector<int64_t> tileShape;
  for (auto [index, size] : llvm::enumerate(reductionShape)) {
    int64_t maximum = ShapedType::isDynamic(size)
                          ? reductionTileSize
                          : int64_t{1} << llvm::Log2_64_Ceil(uint64_t(size));
    size_t remainingDimensions = reductionShape.size() - index;
    int bitsPerDimension = llvm::divideCeil(
        llvm::countr_zero(uint64_t(reductionTileSize)), remainingDimensions);
    int64_t mean = int64_t{1} << bitsPerDimension;
    tileShape.push_back(std::min(mean, maximum));
    reductionTileSize /= tileShape.back();
  }
  return tileShape;
}

/// Return the neutral identity attribute of an add, mul, max, or min reduction
/// for an element type, or null for other modes.
///
/// Neutral values:
/// - add: 0.0 for float, 0 for integer.
/// - mul: 1.0 for float, 1 for integer.
/// - max: -infinity for float, signed/unsigned minimum for integer.
/// - min: +infinity for float, signed/unsigned maximum for integer.
static Attribute getIdentity(OpBuilder &builder, ReductionMode mode,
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

/// Create a constant tensor filled with a splat attribute value.
static Value createSplat(OpBuilder &builder, Location loc,
                         RankedTensorType type, Attribute value) {
  auto dense =
      cast<DenseTypedElementsAttr>(DenseElementsAttr::get(type, value));
  return ConstantOp::create(builder, loc, type, cast<TypedAttr>(dense));
}

/// Whether `op` is an absolute value or a square, whose results are
/// nonnegative and whose zero and positive infinite inputs map to themselves.
static bool isNonnegativeUnary(Operation *op) {
  if (isa<AbsOp>(op)) {
    return true;
  }
  auto square = dyn_cast<MulOp>(op);
  return square && square.getLhs() == square.getRhs();
}

/// Return whether `elementType` can represent `padding` without loss or NaN.
static bool representsPadding(Type elementType, TilePadding padding) {
  auto floatType = dyn_cast<FloatType>(elementType);
  switch (padding) {
  case TilePadding::Zero:
    return !floatType ||
           APFloat::semanticsHasZero(floatType.getFloatSemantics());
  case TilePadding::NegZero:
    return floatType &&
           APFloat::semanticsHasZero(floatType.getFloatSemantics()) &&
           APFloat::semanticsHasSignedRepr(floatType.getFloatSemantics());
  case TilePadding::NaN:
    return floatType && APFloat::semanticsHasNaN(floatType.getFloatSemantics());
  case TilePadding::PosInf:
    return floatType && APFloat::semanticsHasInf(floatType.getFloatSemantics());
  case TilePadding::NegInf:
    return floatType &&
           APFloat::semanticsHasInf(floatType.getFloatSemantics()) &&
           APFloat::semanticsHasSignedRepr(floatType.getFloatSemantics());
  }
  llvm_unreachable("unhandled TilePadding");
}

/// Whether `op` forwards `padding` produced by out-of-bounds loads of its
/// operand: it only moves data, or converts between floating-point types whose
/// destination type represents `padding`.
static bool forwardsPadding(Operation *op, TilePadding padding) {
  if (isa<TransposeOp, BroadcastOp, ReshapeOp>(op)) {
    return true;
  }
  auto convert = dyn_cast<ConvertOp>(op);
  return convert &&
         isa<FloatType>(convert.getInput().getType().getElementType()) &&
         representsPadding(convert.getOutput().getType().getElementType(),
                           padding);
}

/// Return whether out-of-bounds coordinates along the contracting dimensions
/// of `value` load padding: they reach a varying dimension of a boundary load
/// through operations that forward padding. An absolute value or a square is
/// nonnegative, so zero padding is also neutral for its maximum: `padding`
/// changes from negative infinity to zero when the chain contains one.
static bool isLoadPaddingNeutral(Value value,
                                 ArrayRef<int64_t> contractingDimensions,
                                 TilePadding &padding) {
  auto type = cast<RankedTensorType>(value.getType());
  SmallVector<bool> contracting(type.getRank(), false);
  for (int64_t dimension : contractingDimensions) {
    contracting[dimension] = type.getDimSize(dimension) != 1;
  }
  while (true) {
    // Boundary buffer views enumerate distinct elements along every
    // dimension, so out-of-bounds coordinates load padding, provided that the
    // loaded element type represents it: a type without infinities, such as
    // f8E4M3FN, has no infinite padding.
    Operation *op = value.getDefiningOp();
    if (getInputBuffer(value) || isa_and_present<LoadOp>(op)) {
      return representsPadding(
          cast<ShapedType>(value.getType()).getElementType(), padding);
    }
    if (!op) {
      return false;
    }
    auto tileable = dyn_cast<TileableOpInterface>(op);
    bool nonnegative = isNonnegativeUnary(op);
    if (!tileable) {
      return false;
    }
    FailureOr<SmallVector<AffineMap>> maps = tileable.getTileOperandMaps();
    if (failed(maps) || (!nonnegative && maps->size() != 1)) {
      return false;
    }
    TilePadding nextPadding = nonnegative && padding == TilePadding::NegInf
                                  ? TilePadding::Zero
                                  : padding;
    if (!(nonnegative || forwardsPadding(op, nextPadding))) {
      return false;
    }
    padding = nextPadding;
    Value input = *getTensorOperands(op).begin();
    auto inputType = cast<RankedTensorType>(input.getType());
    SmallVector<bool> inputContracting(inputType.getRank(), false);
    size_t reached = 0;
    for (auto [axis, expr] : llvm::enumerate(maps->front().getResults())) {
      auto dim = dyn_cast<AffineDimExpr>(expr);
      if (dim && contracting[dim.getPosition()] &&
          inputType.getDimSize(axis) != 1) {
        inputContracting[axis] = true;
        ++reached;
      }
    }
    // A contracting dimension that the input does not enumerate repeats one
    // input element, which is in bounds.
    if (reached != static_cast<size_t>(llvm::count(contracting, true))) {
      return false;
    }
    contracting = std::move(inputContracting);
    value = input;
  }
}

/// Determine the hardware TilePadding attribute for a built-in reduction.
///
/// The padding is TilePadding::Zero for add, NegInf for float max, and PosInf
/// for float min. Returns null if load padding is not neutral.
static TilePaddingAttr getReductionLoadPadding(OpBuilder &builder,
                                               ReduceOp reduce,
                                               Attribute identity) {
  TilePadding padding;
  switch (reduce.getReductionMode()) {
  case ReductionMode::add:
    padding = TilePadding::Zero;
    break;
  case ReductionMode::max:
    if (!isa<FloatAttr>(identity)) {
      return {};
    }
    padding = TilePadding::NegInf;
    break;
  case ReductionMode::min:
    if (!isa<FloatAttr>(identity)) {
      return {};
    }
    padding = TilePadding::PosInf;
    break;
  default:
    return {};
  }
  SmallVector<int64_t> dimensions(reduce.getDimensions().begin(),
                                  reduce.getDimensions().end());
  if (!isLoadPaddingNeutral(reduce.getInput(), dimensions, padding)) {
    return {};
  }
  return TilePaddingAttr::get(builder.getContext(), padding);
}

/// Inspect a user-defined reduction body to verify that its combiner operation
/// is compatible with the requested hardware load padding.
///
/// Checks that the body combines the accumulator with the input operand
/// using AddFOp/AddIOp for Zero, MaximumFOp for NegInf, or MinimumFOp for
/// PosInf.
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

/// Determine the hardware TilePadding attribute for a user-defined reduction,
/// verifying that all inputs share an identity and that the combiner preserves
/// that identity.
static TilePaddingAttr getReductionLoadPadding(OpBuilder &builder,
                                               ReduceUDOp reduce) {
  if (reduce.getIdentity().empty()) {
    return {};
  }
  Attribute identity = reduce.getIdentity()[0];
  Type elementType = cast<TypedAttr>(identity).getType();
  TilePadding padding;
  if (identity == getIdentity(builder, ReductionMode::add, elementType)) {
    padding = TilePadding::Zero;
  } else if (isa<FloatAttr>(identity) &&
             identity ==
                 getIdentity(builder, ReductionMode::max, elementType)) {
    padding = TilePadding::NegInf;
  } else if (isa<FloatAttr>(identity) &&
             identity ==
                 getIdentity(builder, ReductionMode::min, elementType)) {
    padding = TilePadding::PosInf;
  } else {
    return {};
  }

  SmallVector<int64_t> dimensions(reduce.getDimensions().begin(),
                                  reduce.getDimensions().end());
  std::optional<TilePadding> loadPadding;
  for (auto [operand, operandIdentity] :
       llvm::zip_equal(reduce.getInputs(), reduce.getIdentity())) {
    TilePadding operandPadding = padding;
    if (operandIdentity != identity ||
        !isLoadPaddingNeutral(operand, dimensions, operandPadding) ||
        (loadPadding && operandPadding != *loadPadding)) {
      return {};
    }
    loadPadding = operandPadding;
  }
  if (!reductionBodyPreservesPadding(reduce, padding)) {
    return {};
  }
  return TilePaddingAttr::get(builder.getContext(), *loadPadding);
}

/// Build or update a boolean mask tensor indicating valid in-bounds elements
/// along a contracting dimension.
///
/// When contracting extents do not evenly divide the tile size and load padding
/// cannot be used, this creates a 1D coordinate tensor using IotaOp, offsets it
/// by `coordinate * tile`, compares against `extent` with CmpOp(lt), and
/// expands/broadcasts across the contracting tile shape. Combines with previous
/// dimension masks via AndOp.
static Value updateContractionMask(OpBuilder &builder, Location loc,
                                   Value combined, OpFoldResult extent,
                                   int64_t tile, size_t dimension,
                                   ArrayRef<int64_t> contractionTileShape,
                                   Value coordinate = {}) {
  if (auto value = getConstantIntValue(extent); value && *value % tile == 0) {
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

  Value extentValue = getValueOrCreateConstantIndexOp(builder, loc, extent);
  Value signlessBound = arith::IndexCastOp::create(
      builder, loc, builder.getI32Type(), extentValue);
  Value unsignedBound =
      UnrealizedConversionCastOp::create(
          builder, loc, TypeRange{indexElementType}, signlessBound)
          .getResult(0);
  Value bound =
      SplatOp::create(builder, loc, indexType, unsignedBound, ValueRange{});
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

/// Reshape a contraction mask to match the full rank of a source operand by
/// inserting singleton dimensions (extent 1) for non-contracting axes.
static Value reshapeContractionMask(OpBuilder &builder, Location loc,
                                    Value mask, ArrayRef<int64_t> sourceShape,
                                    ArrayRef<int64_t> contractingDimensions,
                                    ArrayRef<int64_t> contractionTileShape) {
  if (!mask) {
    return {};
  }
  if (!llvm::is_sorted(contractingDimensions)) {
    auto order =
        llvm::to_vector(llvm::seq<int64_t>(0, contractingDimensions.size()));
    llvm::sort(order, [&](int64_t lhs, int64_t rhs) {
      return contractingDimensions[lhs] < contractingDimensions[rhs];
    });
    auto transposedShape = llvm::map_to_vector(
        order, [&](int64_t index) { return contractionTileShape[index]; });
    mask = TransposeOp::create(
        builder, loc,
        RankedTensorType::get(transposedShape, builder.getI1Type()), mask,
        order);
  }
  SmallVector<int64_t> expandedShape(sourceShape.size(), 1);
  for (auto [dimension, extent] :
       llvm::zip_equal(contractingDimensions, contractionTileShape)) {
    expandedShape[dimension] = extent;
  }
  if (!llvm::equal(cast<RankedTensorType>(mask.getType()).getShape(),
                   expandedShape)) {
    mask = ReshapeOp::create(
        builder, loc, RankedTensorType::get(expandedShape, builder.getI1Type()),
        mask);
  }
  return mask;
}

/// Broadcast singleton non-contracting dimensions of a mask to match the full
/// source operand shape.
static Value broadcastContractionMask(OpBuilder &builder, Location loc,
                                      Value mask,
                                      ArrayRef<int64_t> sourceShape) {
  if (!mask || llvm::equal(cast<RankedTensorType>(mask.getType()).getShape(),
                           sourceShape)) {
    return mask;
  }
  return BroadcastOp::create(
      builder, loc, RankedTensorType::get(sourceShape, builder.getI1Type()),
      mask);
}

/// Replace out-of-bounds tile elements (where mask is false) with the neutral
/// identity value using BinarySelectOp.
static Value applyPaddingMask(OpBuilder &builder, Location loc, Value tile,
                              Value mask, Attribute neutral) {
  if (!mask) {
    return tile;
  }
  auto tileType = cast<RankedTensorType>(tile.getType());
  Value neutralTile = createSplat(builder, loc, tileType, neutral);
  return BinarySelectOp::create(builder, loc, tileType, mask, tile,
                                neutralTile);
}

/// Emit the reduction combining operation, an add, mul, max, or min, between the
/// carried accumulator and the current tile.
static Value createAccumulatorStep(OpBuilder &builder, Location loc,
                                   ReductionMode mode, Value accumulator,
                                   Value tile) {
  switch (mode) {
  case ReductionMode::add:
    return AddOp::create(builder, loc, accumulator, tile);
  case ReductionMode::mul:
    return MulOp::create(builder, loc, accumulator, tile);
  case ReductionMode::max:
    return MaxOp::create(builder, loc, accumulator, tile);
  case ReductionMode::min:
    return MinOp::create(builder, loc, accumulator, tile);
  default:
    return {};
  }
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

/// Lift a scalar user-defined reduction body (ReduceUDOp) into elementwise
/// tensor operations operating over tile-shaped values.
///
/// Maps scalar block arguments to tensor tiles (inserting UnrealizedConversionCastOp
/// if types differ), clones scalar arith operations with ranked tensor result
/// types, and maps the terminator yields to updated accumulator tiles.
static FailureOr<SmallVector<Value>>
liftReductionBody(ReduceUDOp reduce, ValueRange accumulators, ValueRange tiles,
                  ArrayRef<int64_t> tileShape, const IRMapping &scalarMapping,
                  RewriterBase &builder) {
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
    Value scalar = scalarMapping.lookup(capture);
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
    builder.modifyOpInPlace(clone, [&] {
      clone->getResult(0).setType(
          RankedTensorType::get(tileShape, operation.getResult(0).getType()));
    });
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

namespace {
/// A tile of the tile domain of a reduction: its result dimensions, then its
/// reduction loops in loop order.
struct ReductionTileDomain {
  SmallVector<int64_t> shape;
  SmallVector<Value> coordinates;
  /// The extent and the tile size of each reduction loop.
  SmallVector<OpFoldResult> reductionShape;
  SmallVector<int64_t> reductionTileShape;
  /// The map from the tile domain to each tensor operand.
  SmallVector<AffineMap> maps;
};
} // namespace

static FailureOr<ReductionTileDomain>
getReductionTileDomain(Operation *op, ArrayRef<int64_t> outputShape,
                       ArrayRef<Value> coordinates, int64_t reductionTileSize,
                       OpBuilder &builder,
                       ExtentMaterializationCallback materializeExtent) {
  auto domain = cast<IterationDomainOpInterface>(op);
  FailureOr<SmallVector<AffineMap>> maps =
      cast<TileableOpInterface>(op).getTileOperandMaps();
  if (failed(maps)) {
    return op->emitOpError("does not read tiles of its operands");
  }
  ReductionTileDomain plan;
  plan.maps = std::move(*maps);
  SmallVector<int64_t> loopRanges = domain.getStaticLoopRanges();
  for (int64_t loop : domain.getReductionDims()) {
    OpFoldResult extent = builder.getIndexAttr(loopRanges[loop]);
    // A dynamic loop has the extent of the first data operand dimension that
    // indexes it.
    if (ShapedType::isDynamic(loopRanges[loop])) {
      AffineExpr dim = builder.getAffineDimExpr(loop);
      for (auto [operand, map] : llvm::zip_equal(
               domain.getDataOperands(), domain.getOperandIndexingMaps())) {
        if (std::optional<unsigned> axis = map.getResultPosition(dim)) {
          MLIR_ASSIGN_OR_RETURN(extent,
                                materializeExtent(operand->get(), *axis));
          break;
        }
      }
    }
    if (auto constant = getConstantIntValue(extent);
        constant && *constant <= 0) {
      return op->emitError("reductions require positive contracting extents");
    }
    plan.reductionShape.push_back(extent);
  }
  SmallVector<int64_t> staticShape =
      llvm::map_to_vector(plan.reductionShape, [](OpFoldResult extent) {
        return getConstantIntValue(extent).value_or(ShapedType::kDynamic);
      });
  plan.reductionTileShape =
      calculateReductionTileShape(staticShape, reductionTileSize);
  // A reduction over a nested contraction, or in a scan_slice body, where it
  // may read the loop-carried carry tile, covers its static reduction extent
  // in one tile.
  if (!isa<ContractionOp>(op)) {
    DenseSet<Operation *> seen;
    if (llvm::none_of(staticShape, ShapedType::isDynamic) &&
        (isa<ScanSliceOp>(op->getParentOp()) ||
         llvm::any_of(op->getOperands(), [&](Value value) {
           return hasNestedContraction(value, seen);
         }))) {
      plan.reductionTileShape = staticShape;
    }
  }
  plan.shape.assign(outputShape.begin(), outputShape.end());
  llvm::append_range(plan.shape, plan.reductionTileShape);
  Value zero = arith::ConstantIndexOp::create(builder, op->getLoc(), 0);
  plan.coordinates.assign(coordinates.begin(), coordinates.end());
  plan.coordinates.resize(plan.shape.size(), zero);
  return plan;
}

/// Builds an scf.for loop nest that carries `initial` over the tiles of each
/// reduction loop of `domain` that one tile does not cover, and fills its body
/// with `bodyBuilder`. The body receives the loop induction variables, the
/// carried values, and, if `buildMask` is set, the in-bounds mask of the
/// reduction tile; `domain` holds the reduction coordinates of the body.
/// Non-null `lowerBound` and `upperBound` replace the tile bounds of a single
/// reduction loop. Returns the results of the loop nest, or of the body
/// without loops.
static bool hasTiledReductionLoop(const ReductionTileDomain &domain,
                                  bool hasExplicitBounds = false) {
  if (hasExplicitBounds) {
    return !domain.reductionShape.empty();
  }
  for (auto [extent, tile] :
       llvm::zip_equal(domain.reductionShape, domain.reductionTileShape)) {
    std::optional<int64_t> staticExtent = getConstantIntValue(extent);
    if (!staticExtent || *staticExtent > tile) {
      return true;
    }
  }
  return false;
}

static FailureOr<SmallVector<Value>> buildReductionLoopNest(
    OpBuilder &builder, Location loc, ReductionTileDomain &domain,
    ValueRange initial, bool buildMask,
    function_ref<FailureOr<SmallVector<Value>>(ValueRange, ValueRange, Value)>
        bodyBuilder,
    Value lowerBound = {}, Value upperBound = {}) {
  assert((!lowerBound || domain.reductionShape.size() == 1) &&
         "explicit bounds require a single reduction loop");
  Value zero = arith::ConstantIndexOp::create(builder, loc, 0);
  Value one = arith::ConstantIndexOp::create(builder, loc, 1);
  SmallVector<Value> lowerBounds, upperBounds, steps;
  SmallVector<size_t> tiled;
  for (auto [index, extent, tile] :
       llvm::enumerate(domain.reductionShape, domain.reductionTileShape)) {
    std::optional<int64_t> staticExtent = getConstantIntValue(extent);
    if (staticExtent && *staticExtent <= tile && !lowerBound) {
      continue;
    }
    tiled.push_back(index);
    lowerBounds.push_back(lowerBound ? lowerBound : zero);
    upperBounds.push_back(
        upperBound
            ? upperBound
            : getValueOrCreateConstantIndexOp(
                  builder, loc, createTileCount(builder, loc, extent, tile)));
    steps.push_back(one);
  }
  size_t firstReduction = domain.shape.size() - domain.reductionShape.size();
  auto emitBody = [&](ValueRange ivs,
                      ValueRange carried) -> FailureOr<SmallVector<Value>> {
    SmallVector<Value> coordinates(domain.reductionShape.size());
    for (auto [index, iv] : llvm::zip_equal(tiled, ivs)) {
      coordinates[index] = iv;
      domain.coordinates[firstReduction + index] = iv;
    }
    Value mask;
    for (auto [index, extent, tile, coordinate] : llvm::enumerate(
             domain.reductionShape, domain.reductionTileShape, coordinates)) {
      if (buildMask) {
        mask = updateContractionMask(builder, loc, mask, extent, tile, index,
                                     domain.reductionTileShape, coordinate);
      }
    }
    return bodyBuilder(ivs, carried, mask);
  };
  if (lowerBounds.empty()) {
    return emitBody({}, {});
  }
  LogicalResult status = success();
  scf::LoopNest nest = scf::buildLoopNest(
      builder, loc, lowerBounds, upperBounds, steps, initial,
      [&](OpBuilder &, Location, ValueRange ivs,
          ValueRange carried) -> scf::ValueVector {
        FailureOr<SmallVector<Value>> results = emitBody(ivs, carried);
        if (failed(results)) {
          status = failure();
          return scf::ValueVector(carried.begin(), carried.end());
        }
        return scf::ValueVector(results->begin(), results->end());
      });
  if (failed(status)) {
    return failure();
  }
  return SmallVector<Value>(nest.results);
}

OpFoldResult nv_tensor_ir::createTileCount(OpBuilder &builder, Location loc,
                                           OpFoldResult extent, int64_t tile) {
  if (std::optional<int64_t> staticExtent = getConstantIntValue(extent)) {
    return builder.getIndexAttr(llvm::divideCeil(*staticExtent, tile));
  }
  Value count = cast<Value>(extent);
  if (tile == 1) {
    return count;
  }
  Value divisor = arith::ConstantIndexOp::create(builder, loc, tile);
  return arith::CeilDivUIOp::create(builder, loc, count, divisor).getResult();
}

FailureOr<OpFoldResult>
nv_tensor_ir::createProduct(OpBuilder &builder, Location loc,
                            ArrayRef<OpFoldResult> factors) {
  OpFoldResult product = builder.getIndexAttr(1);
  for (OpFoldResult factor : factors) {
    std::optional<int64_t> lhs = getConstantIntValue(product);
    std::optional<int64_t> rhs = getConstantIntValue(factor);
    if (lhs && rhs) {
      int64_t value;
      if (llvm::MulOverflow(*lhs, *rhs, value)) {
        return failure();
      }
      product = builder.getIndexAttr(value);
      continue;
    }
    Value left = getValueOrCreateConstantIndexOp(builder, loc, product);
    Value right = getValueOrCreateConstantIndexOp(builder, loc, factor);
    product = arith::MulIOp::create(builder, loc, left, right).getResult();
  }
  return product;
}

TileBox nv_tensor_ir::getOperandTile(Value operand, AffineMap map,
                                     ArrayRef<Value> coordinates,
                                     ArrayRef<int64_t> shape,
                                     llvm::function_ref<Value()> getZero) {
  auto type = cast<RankedTensorType>(operand.getType());
  TileBox tile;
  for (auto [axis, expr] : llvm::enumerate(map.getResults())) {
    auto dim = dyn_cast<AffineDimExpr>(expr);
    bool unit = !dim || type.getDimSize(axis) == 1;
    tile.shape.push_back(unit ? 1 : shape[dim.getPosition()]);
    tile.coordinates.push_back(unit ? getZero()
                                    : coordinates[dim.getPosition()]);
  }
  return tile;
}

static Value reshapeTile(OpBuilder &builder, Location loc, Value value,
                         ArrayRef<int64_t> shape) {
  auto type = cast<RankedTensorType>(value.getType());
  if (type.getShape() == shape) {
    return value;
  }
  return ReshapeOp::create(
      builder, loc, RankedTensorType::get(shape, type.getElementType()), value);
}

static FailureOr<SmallVector<Value>>
materializeReduction(Operation *op, ArrayRef<int64_t> outputShape,
                     ReductionTileDomain domain, RewriterBase &builder,
                     TileMaterializationCallback materialize) {
  auto reduce = dyn_cast<ReduceOp>(op);
  auto userDefined = dyn_cast<ReduceUDOp>(op);
  Location loc = op->getLoc();
  IRMapping mapping;
  if (userDefined) {
    llvm::SetVector<Value> captures;
    getUsedValuesDefinedAbove(userDefined.getBodyRegion(), captures);
    // Captures must dominate both the loops and the final scalar combiner.
    for (Value capture : captures) {
      if (isa<ShapedType>(capture.getType())) {
        return userDefined.emitError("reduction body requires scalar captures");
      }
      FailureOr<Value> scalar = materialize(capture, {}, {}, {});
      if (failed(scalar)) {
        return failure();
      }
      mapping.map(capture, *scalar);
    }
  }
  Value zero = arith::ConstantIndexOp::create(builder, loc, 0);
  SmallVector<int64_t> tileShape =
      getOperandTile(op->getOperand(0), domain.maps.front(), domain.coordinates,
                     domain.shape, [&] { return zero; })
          .shape;
  // Reductions read their first operand through the identity map of their
  // loops, so the reduction loops are its reduced dimensions.
  SmallVector<int64_t> dimensions =
      cast<IterationDomainOpInterface>(op).getReductionDims();
  SmallVector<Attribute> identities;
  for (auto [index, operand] : llvm::enumerate(op->getOperands())) {
    Type elementType =
        cast<RankedTensorType>(operand.getType()).getElementType();
    Attribute identity =
        reduce ? getIdentity(builder, reduce.getReductionMode(), elementType)
               : userDefined.getIdentity()[index];
    if (!identity) {
      return op->emitError("unsupported reduction identity");
    }
    identities.push_back(identity);
  }
  TilePaddingAttr padding =
      reduce ? getReductionLoadPadding(builder, reduce, identities.front())
             : getReductionLoadPadding(builder, userDefined);
  SmallVector<Value> initial;
  if (hasTiledReductionLoop(domain)) {
    for (auto [operand, identity] :
         llvm::zip_equal(op->getOperands(), identities)) {
      Type elementType =
          cast<RankedTensorType>(operand.getType()).getElementType();
      Value value =
          createSplat(builder, loc,
                      RankedTensorType::get(tileShape, elementType), identity);
      initial.push_back(value);
    }
  }
  bool hasLoops = false;
  FailureOr<SmallVector<Value>> accumulated = buildReductionLoopNest(
      builder, loc, domain, initial, /*buildMask=*/!padding,
      [&](ValueRange ivs, ValueRange carried,
          Value mask) -> FailureOr<SmallVector<Value>> {
        mask = reshapeContractionMask(builder, loc, mask, tileShape, dimensions,
                                      domain.reductionTileShape);
        mask = broadcastContractionMask(builder, loc, mask, tileShape);
        SmallVector<Value> tiles;
        for (auto [index, operand] : llvm::enumerate(op->getOperands())) {
          TileBox operandTile =
              getOperandTile(operand, domain.maps[index], domain.coordinates,
                             domain.shape, [&] { return zero; });
          FailureOr<Value> tile = materialize(operand, operandTile.coordinates,
                                              operandTile.shape, padding);
          if (failed(tile)) {
            return failure();
          }
          tiles.push_back(
              applyPaddingMask(builder, loc, *tile, mask, identities[index]));
        }
        hasLoops = !ivs.empty();
        if (!hasLoops) {
          return tiles;
        }
        if (!reduce) {
          return liftReductionBody(userDefined, carried, tiles, tileShape,
                                   mapping, builder);
        }
        Value result =
            createAccumulatorStep(builder, loc, reduce.getReductionMode(),
                                  carried.front(), tiles.front());
        if (!result) {
          return op->emitError("unsupported reduction accumulation mode");
        }
        return SmallVector<Value>{result};
      });
  if (failed(accumulated)) {
    return failure();
  }
  if (reduce && hasLoops &&
      llvm::all_of(domain.reductionTileShape,
                   [](int64_t size) { return size == 1; })) {
    Value result = reshapeTile(builder, loc, accumulated->front(), outputShape);
    return SmallVector<Value>{result};
  }
  if (reduce) {
    // The partial results of the reduction loops combine in the mode of the
    // reduction.
    mapping.map(reduce.getInput(), accumulated->front());
    auto combiner = cast<ReduceOp>(builder.clone(*reduce, mapping));
    combiner.getOutput().setType(RankedTensorType::get(
        outputShape, reduce.getOutput().getType().getElementType()));
    return SmallVector<Value>{combiner.getOutput()};
  }
  Operation *clone = builder.clone(*op, mapping);
  clone->setOperands(*accumulated);
  SmallVector<Value> results;
  for (Value result : clone->getResults()) {
    Type elementType =
        cast<RankedTensorType>(result.getType()).getElementType();
    result.setType(RankedTensorType::get(outputShape, elementType));
    results.push_back(result);
  }
  return results;
}

static Value arrangeMatmulOperand(OpBuilder &builder, Location loc, Value value,
                                  ArrayRef<int64_t> order,
                                  ArrayRef<int64_t> shape) {
  if (!llvm::is_sorted(order)) {
    auto type = cast<RankedTensorType>(value.getType());
    auto transposedShape = llvm::map_to_vector(
        order, [&](int64_t axis) { return type.getDimSize(axis); });
    value = TransposeOp::create(
        builder, loc,
        RankedTensorType::get(transposedShape, type.getElementType()), value,
        order);
  }
  return reshapeTile(builder, loc, value, shape);
}

/// Returns the contraction loop bounds that skip the K tiles in which a
/// triangular operand is zero for the current output tile, or null bounds when
/// no operand is triangular or a single K tile covers the contraction.
///
/// The product dimension of a triangular operand locates the tile's rows of A
/// or columns of B. An upper A or lower B is zero below the diagonal of the
/// contraction index, which raises the first K tile; a lower A or upper B is
/// zero above it, which lowers the last.
static std::pair<Value, Value>
createTriangularBounds(OpBuilder &builder, Location loc, ContractionOp op,
                       const ReductionTileDomain &domain) {
  std::optional<Triangle> leftTriangle = op.getLeftTriangle();
  std::optional<Triangle> rightTriangle = op.getRightTriangle();
  if (!leftTriangle && !rightTriangle) {
    return {};
  }
  assert(domain.reductionShape.size() == 1 &&
         "triangular contractions have one contraction dimension");
  OpFoldResult extent = domain.reductionShape.front();
  int64_t tile = domain.reductionTileShape.front();
  if (auto staticExtent = getConstantIntValue(extent);
      staticExtent && *staticExtent <= tile) {
    return {};
  }
  Value tileK = arith::ConstantIndexOp::create(builder, loc, tile);
  Value countK = getValueOrCreateConstantIndexOp(
      builder, loc, createTileCount(builder, loc, extent, tile));
  Value lowerBound;
  Value upperBound = countK;
  auto restrictBounds = [&](AffineMap own, AffineMap other,
                            bool restrictLower) {
    Value offset = arith::ConstantIndexOp::create(builder, loc, 0);
    int64_t span = 1;
    for (AffineExpr expr : own.getResults()) {
      unsigned dimension = cast<AffineDimExpr>(expr).getPosition();
      if (other.isFunctionOfDim(dimension)) {
        continue;
      }
      span = domain.shape[dimension];
      Value size = arith::ConstantIndexOp::create(builder, loc, span);
      offset = arith::MulIOp::create(builder, loc,
                                     domain.coordinates[dimension], size);
    }
    if (restrictLower) {
      Value firstK = arith::DivUIOp::create(builder, loc, offset, tileK);
      Value begin = arith::MinUIOp::create(builder, loc, firstK, countK);
      lowerBound = lowerBound
                       ? arith::MaxUIOp::create(builder, loc, lowerBound, begin)
                       : begin;
      return;
    }
    Value spanValue = arith::ConstantIndexOp::create(builder, loc, span);
    Value end = arith::AddIOp::create(builder, loc, offset, spanValue);
    Value endK = arith::CeilDivUIOp::create(builder, loc, end, tileK);
    upperBound = arith::MinUIOp::create(builder, loc, endK, upperBound);
  };
  AffineMap lhsMap = domain.maps[0];
  AffineMap rhsMap = domain.maps[1];
  if (leftTriangle) {
    restrictBounds(lhsMap, rhsMap, *leftTriangle == Triangle::Upper);
  }
  if (rightTriangle) {
    restrictBounds(rhsMap, lhsMap, *rightTriangle == Triangle::Lower);
  }
  if (!lowerBound) {
    lowerBound = arith::ConstantIndexOp::create(builder, loc, 0);
  }
  if (leftTriangle && rightTriangle) {
    // Opposing triangular bounds can have an empty intersection. Equal bounds
    // form a zero-trip loop that preserves the zero accumulator.
    lowerBound = arith::MinUIOp::create(builder, loc, lowerBound, upperBound);
  }
  return {lowerBound, upperBound};
}

static FailureOr<SmallVector<Value>>
materializeContraction(ContractionOp op, ArrayRef<int64_t> outputShape,
                       ArrayRef<Value> coordinates, ReductionTileDomain domain,
                       RewriterBase &builder,
                       TileMaterializationCallback materialize) {
  Location loc = op.getLoc();
  unsigned batches = op.getNumBatchDims();
  unsigned left = op.getNumLhsProductDims();
  int64_t tileB = llvm::product_of(outputShape.take_front(batches));
  int64_t tileM = llvm::product_of(outputShape.slice(batches, left));
  int64_t tileN = llvm::product_of(outputShape.drop_front(batches + left));
  int64_t tileK = llvm::product_of(domain.reductionTileShape);
  SmallVector<int64_t> resultShape{tileM, tileN};
  if (tileB > 1) {
    resultShape.insert(resultShape.begin(), tileB);
  }
  auto type = RankedTensorType::get(resultShape, op.getType().getElementType());
  Value accTile;
  SmallVector<Value> initial;
  bool hasTriangular =
      op.getLeftTriangle().has_value() || op.getRightTriangle().has_value();
  if (Value acc = op.getAcc()) {
    auto tile = materialize(acc, coordinates, outputShape, {});
    if (failed(tile)) {
      return failure();
    }
    accTile = reshapeTile(builder, loc, *tile, resultShape);
    initial.push_back(accTile);
  } else if (hasTiledReductionLoop(domain, hasTriangular)) {
    Attribute identity =
        getIdentity(builder, ReductionMode::add, type.getElementType());
    initial.push_back(createSplat(builder, loc, type, identity));
  }
  SmallVector<TilePaddingAttr> padding;
  for (auto [index, operand] :
       llvm::enumerate(op->getOperands().take_front(2))) {
    TilePadding zero = TilePadding::Zero;
    padding.push_back(
        isLoadPaddingNeutral(operand, op.getContractingDims(index), zero)
            ? TilePaddingAttr::get(builder.getContext(), zero)
            : TilePaddingAttr{});
  }
  Value zero = arith::ConstantIndexOp::create(builder, loc, 0);
  auto [lowerBound, upperBound] =
      createTriangularBounds(builder, loc, op, domain);
  FailureOr<SmallVector<Value>> results = buildReductionLoopNest(
      builder, loc, domain, initial, !padding[0] || !padding[1],
      [&](ValueRange ivs, ValueRange carried,
          Value mask) -> FailureOr<SmallVector<Value>> {
        SmallVector<Value> operands;
        for (unsigned index = 0; index != 2; ++index) {
          Value operand = op->getOperand(index);
          TileBox operandTile =
              getOperandTile(operand, domain.maps[index], domain.coordinates,
                             domain.shape, [&] { return zero; });
          ArrayRef<int64_t> shape = operandTile.shape;
          auto tile = materialize(operand, operandTile.coordinates, shape,
                                  padding[index]);
          if (failed(tile)) {
            return failure();
          }
          SmallVector<int64_t> contracting = op.getContractingDims(index);
          Value value = *tile;
          if (!padding[index]) {
            Value operandMask =
                reshapeContractionMask(builder, loc, mask, shape, contracting,
                                       domain.reductionTileShape);
            operandMask =
                broadcastContractionMask(builder, loc, operandMask, shape);
            auto elementType =
                cast<RankedTensorType>(value.getType()).getElementType();
            Attribute identity =
                getIdentity(builder, ReductionMode::add, elementType);
            value =
                applyPaddingMask(builder, loc, value, operandMask, identity);
          }
          SmallVector<int64_t> order = op.getBatchDims(index);
          SmallVector<int64_t> free = op.getFreeDims(index);
          llvm::append_range(order, index == 0 ? free : contracting);
          llvm::append_range(order, index == 0 ? contracting : free);
          SmallVector<int64_t> mmaShape =
              index == 0 ? SmallVector<int64_t>{tileM, tileK}
                         : SmallVector<int64_t>{tileK, tileN};
          if (tileB > 1) {
            int64_t operandBatch = 1;
            for (int64_t axis : op.getBatchDims(index)) {
              operandBatch *= shape[axis];
            }
            mmaShape.insert(mmaShape.begin(), operandBatch);
          }
          value = arrangeMatmulOperand(builder, loc, value, order, mmaShape);
          operands.push_back(value);
        }
        Value accumulator = ivs.empty() ? accTile : carried.front();
        Value product = MatmulOp::create(
            builder, loc, type, operands[0], operands[1], accumulator,
            /*left_triangle=*/nullptr, /*right_triangle=*/nullptr,
            op.getInputPrecisionAttr());
        return SmallVector<Value>{product};
      },
      lowerBound, upperBound);
  if (failed(results)) {
    return failure();
  }
  Value result = reshapeTile(builder, loc, results->front(), outputShape);
  return SmallVector<Value>{result};
}

FailureOr<SmallVector<Value>> nv_tensor_ir::materializeReductionTiles(
    Operation *op, ArrayRef<int64_t> outputShape, ArrayRef<Value> coordinates,
    int64_t reductionTileSize, RewriterBase &builder,
    TileMaterializationCallback materialize,
    ExtentMaterializationCallback materializeExtent) {
  auto domain =
      getReductionTileDomain(op, outputShape, coordinates, reductionTileSize,
                             builder, materializeExtent);
  if (failed(domain)) {
    return failure();
  }
  if (auto contraction = dyn_cast<ContractionOp>(op)) {
    return materializeContraction(contraction, outputShape, coordinates,
                                  std::move(*domain), builder, materialize);
  }
  return materializeReduction(op, outputShape, std::move(*domain), builder,
                              materialize);
}
