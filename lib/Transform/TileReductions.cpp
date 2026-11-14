// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/// Grid formation (FormGridPass) deliberately tiles only the parallel iteration
/// space, leaving reduction and matrix-product contracting dimensions coarse.
/// This pass makes those contracting domains explicit and executable on GPU
/// hardware.
///
/// Contraction strip-mining:
///    - Evaluates the reduction/contraction shape against `reduction_tile_size`
///      (default 128 elements).
///    - When the contracting domain exceeds the tile size, creates an scf.for
///      nest whose induction variables step through contracting coordinates.
///    - Initializes accumulators using neutral reduction identities and carries
///      partial tile accumulators through scf.for `iter_args`.
///    - Clones upstream producer DAGs (LoadOps, PointwiseOps, IotaOps, Constants)
///      with smaller tile shapes, updating contracting coordinate indices to use
///      the loop induction variables.
///    - Handles out-of-bounds contraction elements using hardware-neutral load
///      padding (Zero, NegInf, PosInf) when safe, or falls back to explicit
///      tile masking (IotaOp + CmpOp + BinarySelectOp).
///    - Applies reduction prologues (abs, square, zero-filtering) and epilogues
///      (sqrt for norm2, division for avg).
///    - Lifts user-defined reduction bodies (arithmetic on scalars) to elementwise
///      operations on tiles.

#include "tensor_ir/Dialect/TensorIR.h"
#include "tensor_ir/Transform/Passes.h" // IWYU pragma: keep
#include "tensor_ir/Utils/Utils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/RegionUtils.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/MathExtras.h"

#include <cstdint>
#include <limits>

namespace mlir::nv_tensor_ir {

#define GEN_PASS_DEF_TILEREDUCTIONSPASS
#include "tensor_ir/Transform/Passes.h.inc"

} // namespace mlir::nv_tensor_ir

using namespace mlir;
using namespace mlir::nv_tensor_ir;

/// Partition a multi-dimensional contracting shape into power-of-two tile
/// extents such that their product does not exceed `reductionTileSize`.
///
/// Distributes available tile size bits evenly across contracting dimensions,
/// rounding up so earlier dimensions receive larger tile sizes when bits do
/// not divide evenly.
static SmallVector<int64_t>
calculateReductionTileShape(ArrayRef<int64_t> reductionShape,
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

/// Return the neutral identity attribute for a given reduction mode and
/// element type.
///
/// Neutral values:
/// - Additive (add, avg, norm1, norm2): 0.0 for float, 0 for integer.
/// - Multiplicative (mul, mul_no_zeros): 1.0 for float, 1 for integer.
/// - Max (max, amax): -infinity for float, signed/unsigned minimum for integer.
/// - Min (min): +infinity for float, signed/unsigned maximum for integer.
static Attribute getIdentity(OpBuilder &builder, ReductionMode mode,
                             Type elementType) {
  auto getInteger = [&](const APInt &value) {
    return builder.getIntegerAttr(elementType, value);
  };
  switch (mode) {
  case ReductionMode::add:
  case ReductionMode::amax:
  case ReductionMode::avg:
  case ReductionMode::norm1:
  case ReductionMode::norm2:
    return elementType.isFloat()
               ? Attribute(builder.getFloatAttr(elementType, 0.0))
               : Attribute(
                     getInteger(APInt(elementType.getIntOrFloatBitWidth(), 0)));
  case ReductionMode::mul:
  case ReductionMode::mul_no_zeros:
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

/// Return true when padding a source load with a neutral value remains neutral
/// through every operation up to the contraction.
///
/// If true, out-of-bounds elements can be padded directly at the memory
/// boundary via TilePaddingAttr on LoadOp, avoiding expensive explicit
/// masking. Transposes, broadcasts of parallel dimensions, and
/// floating-point conversions preserve neutrality. Broadcasting a contracting
/// dimension requires an explicit mask because the load cannot pad that axis.
static bool isLoadPaddingNeutral(Value value,
                                 ArrayRef<int64_t> contractingDimensions) {
  SmallVector<int64_t> dimensions(
      cast<RankedTensorType>(value.getType()).getRank(), -1);
  for (int64_t dimension : contractingDimensions) {
    dimensions[dimension] = dimension;
  }
  while (Operation *op = value.getDefiningOp()) {
    if (isa<LoadOp>(op)) {
      return true;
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
          return false;
        }
      }
      value = broadcast.getInput();
      continue;
    }
    auto convert = dyn_cast<ConvertOp>(op);
    if (!convert ||
        !isa<FloatType>(convert.getInput().getType().getElementType()) ||
        !isa<FloatType>(convert.getOutput().getType().getElementType())) {
      return false;
    }
    value = convert.getInput();
  }
  return false;
}

/// Determine the hardware TilePadding attribute for a built-in reduction.
///
/// Returns TilePadding::Zero for additive modes, NegInf for float max, and
/// PosInf for float min. Returns null if load padding is not neutral.
static TilePaddingAttr getReductionLoadPadding(OpBuilder &builder,
                                               ReduceOp reduce,
                                               Attribute identity) {
  SmallVector<int64_t> dimensions(reduce.getDimensions().begin(),
                                  reduce.getDimensions().end());
  if (!isLoadPaddingNeutral(reduce.getInput(), dimensions)) {
    return {};
  }
  switch (reduce.getReductionMode()) {
  case ReductionMode::add:
  case ReductionMode::amax:
  case ReductionMode::avg:
  case ReductionMode::norm1:
  case ReductionMode::norm2:
    return TilePaddingAttr::get(builder.getContext(), TilePadding::Zero);
  case ReductionMode::max:
    if (isa<FloatAttr>(identity)) {
      return TilePaddingAttr::get(builder.getContext(), TilePadding::NegInf);
    }
    return {};
  case ReductionMode::min:
    if (isa<FloatAttr>(identity)) {
      return TilePaddingAttr::get(builder.getContext(), TilePadding::PosInf);
    }
    return {};
  default:
    return {};
  }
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
  for (auto [operand, operandIdentity] :
       llvm::zip_equal(reduce.getInputs(), reduce.getIdentity())) {
    if (operandIdentity != identity ||
        !isLoadPaddingNeutral(operand, dimensions)) {
      return {};
    }
  }
  if (!reductionBodyPreservesPadding(reduce, padding)) {
    return {};
  }
  return TilePaddingAttr::get(builder.getContext(), padding);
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
                                   Value combined, int64_t extent, int64_t tile,
                                   size_t dimension,
                                   ArrayRef<int64_t> contractionTileShape,
                                   Value coordinate = {}) {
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

  Value bound = createSplat(builder, loc, indexType,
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

/// Reshape a contraction mask to match the full rank of a source operand by
/// inserting singleton dimensions (extent 1) for non-contracting axes.
static Value reshapeContractionMask(OpBuilder &builder, Location loc,
                                    Value mask, ArrayRef<int64_t> sourceShape,
                                    ArrayRef<int64_t> contractingDimensions,
                                    ArrayRef<int64_t> contractionTileShape) {
  if (!mask) {
    return {};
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

namespace {
/// Plan describing how a reduction operation's contracting dimensions will be
/// strip-mined.
struct ReductionTilingPlan {
  /// Indices of the contracting dimensions within the input tensor.
  SmallVector<int64_t> dimensions;
  /// Full original extents of the contracting dimensions.
  SmallVector<int64_t> reductionShape;
  /// Strip-mined tile extents for each contracting dimension.
  SmallVector<int64_t> contractionTileShape;
  /// Operand tile shape with contracting dimensions replaced by their tile sizes.
  SmallVector<int64_t> operandTileShape;
};
} // namespace

/// Project reduction loop ranges to the first operand and choose tile extents.
static FailureOr<ReductionTilingPlan>
createReductionTilingPlan(IterationDomainOpInterface op,
                          int64_t reductionTileSize) {
  SmallVector<int64_t> dimensions = op.getReductionDims();
  if (dimensions.empty()) {
    return op->emitError("reduction has no contracting dimensions");
  }

  auto inputType = cast<RankedTensorType>(op->getOperand(0).getType());
  AffineMap inputMap = op.getMatchingIndexingMap(&op->getOpOperand(0));
  SmallVector<int64_t> loopRanges = op.getStaticLoopRanges();
  ReductionTilingPlan plan;
  plan.operandTileShape.assign(inputType.getShape().begin(),
                               inputType.getShape().end());
  for (int64_t loop : dimensions) {
    std::optional<unsigned> dimension =
        inputMap.getResultPosition(getAffineDimExpr(loop, op.getContext()));
    if (!dimension) {
      return op->emitError("first operand must cover every reduction loop");
    }
    int64_t extent = loopRanges[loop];
    if (ShapedType::isDynamic(extent) || extent <= 0) {
      return op->emitError(
          "strip mining requires positive static contracting extents");
    }
    plan.dimensions.push_back(*dimension);
    plan.reductionShape.push_back(extent);
  }
  plan.contractionTileShape =
      calculateReductionTileShape(plan.reductionShape, reductionTileSize);
  for (auto [dimension, size] :
       llvm::zip_equal(plan.dimensions, plan.contractionTileShape)) {
    plan.operandTileShape[dimension] = size;
  }
  return plan;
}

namespace {
/// Loop nest and coordinate state generated for strip-mined contractions.
struct ContractionLoopNest {
  /// Generated scf.for loops, from outermost to innermost.
  SmallVector<scf::ForOp> loops;
  /// Loop induction variables corresponding to each contracting dimension
  /// (null for dimensions whose extent fits in a single tile).
  SmallVector<Value> coordinates;
  /// Carried accumulator values inside the innermost loop body.
  SmallVector<Value> carried;
  /// Combined boolean in-bounds mask across all contracting dimensions.
  Value mask;
};
} // namespace

/// Construct an scf.for loop nest over contracting dimensions where extent > tile.
///
/// Loops iterate from 0 to ceil(extent / tile) with step 1. Initial carried
/// values (accumulators) flow through iter_args. Optionally constructs the
/// in-bounds contraction mask inside the loop nest.
static ContractionLoopNest createContractionLoopNest(
    OpBuilder &builder, Location loc, ArrayRef<int64_t> reductionShape,
    ArrayRef<int64_t> contractionTileShape, ValueRange initialValues,
    bool buildMask, Value lowerBound = {}, Value upperBound = {}) {
  ContractionLoopNest result;
  result.coordinates.resize(reductionShape.size());
  result.carried.assign(initialValues.begin(), initialValues.end());
  Value zero = arith::ConstantIndexOp::create(builder, loc, 0);
  Value one = arith::ConstantIndexOp::create(builder, loc, 1);

  for (size_t index = 0; index < reductionShape.size(); ++index) {
    int64_t extent = reductionShape[index];
    int64_t tile = contractionTileShape[index];
    Value coordinate;
    if (extent > tile || lowerBound) {
      Value upper = upperBound;
      if (!upper) {
        upper = arith::ConstantIndexOp::create(builder, loc,
                                               llvm::divideCeil(extent, tile));
      }
      Value lower = lowerBound ? lowerBound : zero;
      auto loop =
          scf::ForOp::create(builder, loc, lower, upper, one, result.carried);
      result.loops.push_back(loop);
      coordinate = loop.getInductionVar();
      result.coordinates[index] = coordinate;
      result.carried.assign(loop.getRegionIterArgs().begin(),
                            loop.getRegionIterArgs().end());
      builder.setInsertionPointToEnd(loop.getBody());
      auto yield = scf::YieldOp::create(builder, loc, result.carried);
      builder.setInsertionPoint(yield);
    }
    if (buildMask) {
      result.mask =
          updateContractionMask(builder, loc, result.mask, extent, tile, index,
                                contractionTileShape, coordinate);
    }
  }
  return result;
}

/// Build a map from contracting dimension index to its loop induction variable.
static DenseMap<unsigned, Value>
mapContractionCoordinates(ArrayRef<int64_t> dimensions,
                          ArrayRef<Value> coordinates) {
  DenseMap<unsigned, Value> result;
  for (auto [dimension, coordinate] :
       llvm::zip_equal(dimensions, coordinates)) {
    if (coordinate) {
      result[dimension] = coordinate;
    }
  }
  return result;
}

/// Connect accumulator yield values through the nested scf.for hierarchy.
///
/// The innermost loop yields the updated partial accumulator `values`. Each
/// enclosing loop yields the results of its immediately nested child loop.
static void setContractionLoopYields(RewriterBase &rewriter,
                                     SmallVectorImpl<scf::ForOp> &loops,
                                     ValueRange values) {
  assert(!loops.empty() && "expected at least one contraction loop");
  auto setYield = [&](scf::ForOp loop, ValueRange yielded) {
    auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
    rewriter.modifyOpInPlace(
        yield, [&] { yield.getResultsMutable().assign(yielded); });
  };
  setYield(loops.back(), values);
  for (size_t index = loops.size() - 1; index > 0; --index) {
    setYield(loops[index - 1], loops[index].getResults());
  }
}

/// Emit the reduction combining operation between the carried accumulator
/// and the current tile.
static Value createAccumulatorStep(OpBuilder &builder, Location loc,
                                   ReductionMode mode, Value accumulator,
                                   Value tile) {
  switch (mode) {
  case ReductionMode::add:
  case ReductionMode::avg:
  case ReductionMode::norm1:
  case ReductionMode::norm2:
    return AddOp::create(builder, loc, accumulator, tile);
  case ReductionMode::mul:
  case ReductionMode::mul_no_zeros:
    return MulOp::create(builder, loc, accumulator, tile);
  case ReductionMode::max:
  case ReductionMode::amax:
    return MaxOp::create(builder, loc, accumulator, tile);
  case ReductionMode::min:
    return MinOp::create(builder, loc, accumulator, tile);
  default:
    return {};
  }
}

/// Apply elementwise pre-reduction transformations to a tile before accumulation.
///
/// - amax, norm1: Compute absolute value (AbsOp).
/// - norm2: Square elements (MulOp(x, x)).
/// - mul_no_zeros: Replace zero elements with 1 to avoid zeroing out products.
static Value createReductionPrologue(OpBuilder &builder, Location loc,
                                     ReductionMode mode, Value tile) {
  auto type = cast<RankedTensorType>(tile.getType());
  switch (mode) {
  case ReductionMode::amax:
  case ReductionMode::norm1:
    return AbsOp::create(builder, loc, type, tile);
  case ReductionMode::norm2:
    return MulOp::create(builder, loc, type, tile, tile);
  case ReductionMode::mul_no_zeros: {
    Type elementType = type.getElementType();
    Attribute zero = elementType.isFloat()
                         ? Attribute(builder.getFloatAttr(elementType, 0.0))
                         : Attribute(builder.getIntegerAttr(elementType, 0));
    Attribute one = elementType.isFloat()
                        ? Attribute(builder.getFloatAttr(elementType, 1.0))
                        : Attribute(builder.getIntegerAttr(elementType, 1));
    Value zeroTile = createSplat(builder, loc, type, zero);
    Value oneTile = createSplat(builder, loc, type, one);
    Comparator comparator =
        elementType.isFloat() ? Comparator::oeq : Comparator::eq;
    Value isZero = CmpOp::create(builder, loc, comparator, tile, zeroTile);
    return BinarySelectOp::create(builder, loc, type, isZero, oneTile, tile);
  }
  default:
    return tile;
  }
}

/// Apply post-reduction adjustments to the final accumulated tensor.
///
/// - norm2: SqrtOp to complete the L2 norm.
/// - avg: DivOp by the total reduction extent (handling potential integer overflow).
static Value createDegenerateReductionEpilogue(OpBuilder &builder, Location loc,
                                               ReductionMode mode,
                                               Value accumulated,
                                               int64_t reductionSize) {
  auto type = cast<RankedTensorType>(accumulated.getType());
  Type elementType = type.getElementType();
  if (mode == ReductionMode::norm2) {
    return SqrtOp::create(builder, loc, type, accumulated);
  }
  if (mode != ReductionMode::avg) {
    return accumulated;
  }

  if (auto integer = dyn_cast<IntegerType>(elementType)) {
    APInt maximum = integer.isSigned()
                        ? APInt::getSignedMaxValue(integer.getWidth()) + 1
                        : APInt::getMaxValue(integer.getWidth());
    if (uint64_t(reductionSize) > maximum.getZExtValue()) {
      return createSplat(builder, loc, type,
                         builder.getIntegerAttr(elementType, 0));
    }
  }
  Attribute divisor =
      elementType.isFloat()
          ? Attribute(builder.getFloatAttr(elementType, reductionSize))
          : Attribute(builder.getIntegerAttr(elementType, reductionSize));
  Value divisorTile = createSplat(builder, loc, type, divisor);
  return DivOp::create(builder, loc, type, accumulated, divisorTile);
}

namespace {
/// Clones the upstream producer DAG feeding a contraction, shrinking tile
/// shapes to the strip-mined size and substituting contracting coordinates
/// with loop induction variables.
///
/// Replaces LoadOps with smaller tiled loads indexed by contracting loop
/// induction variables, re-splats constants, and recursively clones
/// pointwise, iota, transpose, and broadcast operations. Cloned values are
/// memoized to preserve reconvergent DAG structure.
class ProducerCloner {
public:
  ProducerCloner(ArrayRef<int64_t> tileShape,
                 const DenseMap<unsigned, Value> &contractingCoordinates,
                 TilePaddingAttr loadPadding, RewriterBase &rewriter)
      : tileShape(tileShape), contractingCoordinates(contractingCoordinates),
        loadPadding(loadPadding), builder(rewriter) {}

  FailureOr<Value> clone(Value value) {
    SmallVector<int64_t> identity =
        llvm::to_vector(llvm::seq<int64_t>(tileShape.size()));
    return clone(value, identity);
  }

private:
  /// Clone `value`, whose dimension i is dimension `dimensions[i]` of the
  /// contraction operand, or -1 for a broadcast dimension. Layout operations
  /// map the strip-mined tile shape and contracting coordinates to producers.
  FailureOr<Value> clone(Value value, ArrayRef<int64_t> dimensions) {
    if (!isa<RankedTensorType>(value.getType())) {
      return value;
    }
    std::pair<Value, Attribute> key{value,
                                    builder.getDenseI64ArrayAttr(dimensions)};
    if (auto found = cache.find(key); found != cache.end()) {
      return found->second;
    }
    Operation *op = value.getDefiningOp();
    if (!op) {
      return emitError(value.getLoc())
             << "strip-mined producer unexpectedly captures a block argument";
    }
    auto valueType = cast<RankedTensorType>(value.getType());
    if (dimensions.size() != static_cast<size_t>(valueType.getRank())) {
      return op->emitError(
          "strip-mined producer rank does not match the contraction tile");
    }
    SmallVector<int64_t> shape =
        llvm::map_to_vector(dimensions, [&](int64_t dimension) {
          return dimension < 0 ? 1 : tileShape[dimension];
        });

    if (auto load = dyn_cast<LoadOp>(op)) {
      SmallVector<OpFoldResult> indices = load.getMixedIndices();
      for (auto [dimension, coordinate] : contractingCoordinates) {
        auto position = llvm::find(dimensions, dimension);
        if (position == dimensions.end()) {
          continue;
        }
        if (static_cast<size_t>(position - dimensions.begin()) >=
            indices.size()) {
          return load.emitError(
              "contracting dimension is outside the tile-access rank");
        }
        indices[position - dimensions.begin()] = coordinate;
      }
      auto elementType =
          cast<RankedTensorType>(load.getType()).getElementType();
      // Strip-mining the contracting dimension can expose a row stride that
      // was coalesced into the full-extent tile (e.g. 19 floats per row).
      bool allowTma = load.getAllowTma();
      auto viewType = cast<MemRefType>(load.getView().getType());
      SmallVector<int64_t> viewStrides;
      int64_t viewOffset;
      if (allowTma &&
          succeeded(viewType.getStridesAndOffset(viewStrides, viewOffset))) {
        int64_t elementBytes =
            std::max(1u, elementType.getIntOrFloatBitWidth() / 8);
        allowTma = !hasUnalignedTmaStride(viewType.getShape(), viewStrides,
                                          shape, elementBytes);
      }
      Value result = LoadOp::create(
          builder, load.getLoc(), RankedTensorType::get(shape, elementType),
          load.getView(), indices, load.getAlignmentAttr(), loadPadding,
          allowTma);
      cache[key] = result;
      return result;
    }

    if (auto splat = dyn_cast<SplatOp>(op)) {
      auto type = RankedTensorType::get(shape, valueType.getElementType());
      Value result = SplatOp::create(builder, splat.getLoc(), type,
                                     splat.getInput(), ValueRange{});
      cache[key] = result;
      return result;
    }

    if (auto broadcast = dyn_cast<BroadcastOp>(op)) {
      SmallVector<int64_t> inputDimensions(dimensions);
      auto inputShape = broadcast.getInput().getType().getShape();
      for (auto [index, extent] : llvm::enumerate(inputShape)) {
        if (extent != valueType.getDimSize(index)) {
          inputDimensions[index] = -1;
        }
      }
      FailureOr<Value> input = clone(broadcast.getInput(), inputDimensions);
      if (failed(input)) {
        return failure();
      }
      auto type = RankedTensorType::get(shape, valueType.getElementType());
      Value result = *input;
      if (input->getType() != type) {
        result = BroadcastOp::create(builder, broadcast.getLoc(), type, *input);
      }
      cache[key] = result;
      return result;
    }

    if (auto transpose = dyn_cast<TransposeOp>(op)) {
      // Result dimension i is input dimension permutation[i].
      ArrayRef<int64_t> permutation = transpose.getPermutation();
      SmallVector<int64_t> inputDimensions(dimensions.size());
      for (auto [resultDimension, inputDimension] :
           llvm::enumerate(permutation)) {
        inputDimensions[inputDimension] = dimensions[resultDimension];
      }
      FailureOr<Value> input = clone(transpose.getInput(), inputDimensions);
      if (failed(input)) {
        return failure();
      }
      auto type = RankedTensorType::get(
          shape, cast<RankedTensorType>(transpose.getType()).getElementType());
      Value result = TransposeOp::create(builder, transpose.getLoc(), type,
                                         *input, permutation);
      cache[key] = result;
      return result;
    }

    if (auto constant = dyn_cast<ConstantOp>(op)) {
      auto dense = dyn_cast<DenseElementsAttr>(constant.getValue());
      if (!dense || !dense.isSplat()) {
        return constant.emitError(
            "strip mining requires tensor constants to be splats");
      }
      auto oldType = cast<RankedTensorType>(constant.getType());
      auto newType = RankedTensorType::get(shape, oldType.getElementType());
      Attribute splat =
          oldType.getElementType().isFloat()
              ? Attribute(builder.getFloatAttr(oldType.getElementType(),
                                               dense.getSplatValue<APFloat>()))
              : Attribute(builder.getIntegerAttr(oldType.getElementType(),
                                                 dense.getSplatValue<APInt>()));
      Value result = createSplat(builder, constant.getLoc(), newType, splat);
      cache[key] = result;
      return result;
    }

    if (auto iota = dyn_cast<IotaOp>(op)) {
      Location loc = iota.getLoc();
      Type elementType = iota.getType().getElementType();
      auto type = RankedTensorType::get(shape, elementType);
      Value result =
          IotaOp::create(builder, loc, type, iota.getDimension(), ValueRange{});
      if (auto coordinate =
              contractingCoordinates.find(dimensions[iota.getDimension()]);
          coordinate != contractingCoordinates.end()) {
        // FormGrid has already added the coarse tile origin. Strip mining
        // must also advance local indices within that coarse tile: otherwise
        // loads advance while an iota-based causal mask repeats its first K
        // chunk. Any original value stride remains in the surrounding DAG.
        Value extent = arith::ConstantIndexOp::create(
            builder, loc, shape[iota.getDimension()]);
        Value offset =
            arith::MulIOp::create(builder, loc, coordinate->second, extent);
        unsigned width = elementType.isFloat()
                             ? 64
                             : cast<IntegerType>(elementType).getWidth();
        Value scalar = arith::IndexCastOp::create(
            builder, loc, builder.getIntegerType(width), offset);
        if (elementType.isFloat()) {
          scalar = arith::UIToFPOp::create(builder, loc, elementType, scalar);
        } else if (scalar.getType() != elementType) {
          // Preserve the iota's integer width and signedness.
          scalar = UnrealizedConversionCastOp::create(
                       builder, loc, TypeRange{elementType}, scalar)
                       .getResult(0);
        }
        Value offsetTile =
            SplatOp::create(builder, loc, type, scalar, ValueRange{});
        result = AddOp::create(builder, loc, result, offsetTile);
      }
      cache[key] = result;
      return result;
    }

    // FormGrid lowers floating-point iotas through a signless tensor cast
    // and arith.uitofp. The latter is elementwise; allow the cast as well.
    if ((!op->hasTrait<OpTrait::Elementwise>() &&
         !isa<UnrealizedConversionCastOp>(op)) ||
        op->getNumRegions() != 0) {
      return op->emitError(
          "strip mining cannot clone this contraction producer");
    }
    IRMapping mapping;
    for (Value operand : op->getOperands()) {
      if (!isa<RankedTensorType>(operand.getType())) {
        mapping.map(operand, operand);
        continue;
      }
      FailureOr<Value> clonedOperand = clone(operand, dimensions);
      if (failed(clonedOperand)) {
        return failure();
      }
      mapping.map(operand, *clonedOperand);
    }
    Operation *cloned = builder.clone(*op, mapping);
    builder.modifyOpInPlace(cloned, [&] {
      for (auto [original, result] :
           llvm::zip(op->getResults(), cloned->getResults())) {
        if (auto type = dyn_cast<RankedTensorType>(original.getType())) {
          result.setType(RankedTensorType::get(shape, type.getElementType()));
        }
      }
    });
    for (auto [original, result] :
         llvm::zip(op->getResults(), cloned->getResults())) {
      cache[{original, key.second}] = result;
    }
    return cache.lookup(key);
  }

  ArrayRef<int64_t> tileShape;
  const DenseMap<unsigned, Value> &contractingCoordinates;
  TilePaddingAttr loadPadding;
  RewriterBase &builder;
  DenseMap<std::pair<Value, Attribute>, Value> cache;
};
} // namespace

/// Recursively collect all producer operations upstream of a value up to LoadOps.
static void collectProducerOps(Value value, SmallVectorImpl<Operation *> &ops,
                               DenseSet<Operation *> &seen) {
  Operation *op = value.getDefiningOp();
  if (!op || !seen.insert(op).second) {
    return;
  }
  if (isa<LoadOp>(op)) {
    ops.push_back(op);
    return;
  }
  for (Value operand : op->getOperands()) {
    if (isa<RankedTensorType>(operand.getType())) {
      collectProducerOps(operand, ops, seen);
    }
  }
  ops.push_back(op);
}

/// Erase upstream producer operations that have become dead after their
/// strip-mined counterparts were cloned inside contraction loops.
static void eraseDeadProducerOps(RewriterBase &rewriter, ValueRange values) {
  DenseSet<Operation *> seen;
  SmallVector<Operation *> producerOps;
  for (Value value : values) {
    collectProducerOps(value, producerOps, seen);
  }
  for (Operation *op : llvm::reverse(producerOps)) {
    if (mlir::isOpTriviallyDead(op)) {
      rewriter.eraseOp(op);
    }
  }
}

/// Check whether an upstream operand DAG contains another reduction domain.
///
/// When nested contractions exist, the inner contraction must be strip-mined
/// first. Deferring the outer contraction avoids cloning its loop nest across
/// another contracting dimension.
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
                  ArrayRef<int64_t> tileShape, RewriterBase &builder) {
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
    builder.modifyOpInPlace(tensorConstant, [&] {
      tensorConstant->setAttr("nv_tensor_ir.strip_mined_reduction_body",
                              builder.getUnitAttr());
    });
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
    builder.modifyOpInPlace(clone, [&] {
      clone->setAttr("nv_tensor_ir.strip_mined_reduction_body",
                     builder.getUnitAttr());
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

/// Strip-mine a built-in ReduceOp:
/// 1. Validate contracting dimensions and derive strip-mined tile shape.
/// 2. If the reduction already fits in one tile or has nested contractions, skip.
/// 3. Initialize accumulator tensor with splatted reduction identity.
/// 4. Construct scf.for loop nest over contracting dimensions.
/// 5. Clone producer DAG with shrunken tile shape and loop induction variables.
/// 6. Apply prologue (abs, square, zero-filtering) and accumulation step.
/// 7. Wire yields, clean up dead producers, and apply epilogue (avg, norm2).
static LogicalResult stripMineReduction(RewriterBase &builder, ReduceOp reduce,
                                        int64_t reductionTileSize) {
  if (reduce->hasAttr("nv_tensor_ir.scan_slice_reduction")) {
    builder.modifyOpInPlace(reduce, [&] {
      reduce->removeAttr("nv_tensor_ir.scan_slice_reduction");
    });
    return success();
  }
  // 1. Plan strip-mining and check whether contraction fits in a single tile.
  FailureOr<ReductionTilingPlan> planOr =
      createReductionTilingPlan(reduce, reductionTileSize);
  if (failed(planOr)) {
    return failure();
  }
  ReductionTilingPlan plan = std::move(*planOr);
  ArrayRef<int64_t> reductionShape = plan.reductionShape;
  ArrayRef<int64_t> contractionTileShape = plan.contractionTileShape;
  if (contractionTileShape == reductionShape) {
    return success();
  }
  DenseSet<Operation *> contractionSearch;
  if (hasNestedContraction(reduce.getInput(), contractionSearch)) {
    // The inner contraction is strip-mined independently. Retaining this
    // coarse outer reduction avoids cloning its loop nest across another
    // contracting dimension.
    return success();
  }

  int64_t reductionSize = 1;
  for (int64_t extent : reductionShape) {
    if (llvm::MulOverflow(reductionSize, extent, reductionSize)) {
      return reduce.emitError("reduction extent overflows index range");
    }
  }

  // 2. Initialize the partial accumulator tile with the reduction identity.
  builder.setInsertionPoint(reduce);
  Location loc = reduce.getLoc();
  ArrayRef<int64_t> tileShape = plan.operandTileShape;
  auto inputType = cast<RankedTensorType>(reduce.getInput().getType());
  auto tileType = RankedTensorType::get(tileShape, inputType.getElementType());
  Attribute identity = getIdentity(builder, reduce.getReductionMode(),
                                   inputType.getElementType());
  if (!identity) {
    return reduce.emitError("unsupported reduction mode for strip mining");
  }
  TilePaddingAttr loadPadding =
      getReductionLoadPadding(builder, reduce, identity);
  Value initial = createSplat(builder, loc, tileType, identity);

  // 3. Build the scf.for loop nest over contracting dimensions.
  ContractionLoopNest loopNest = createContractionLoopNest(
      builder, loc, reductionShape, contractionTileShape, ValueRange{initial},
      /*buildMask=*/!loadPadding);
  DenseMap<unsigned, Value> contractingCoordinates =
      mapContractionCoordinates(plan.dimensions, loopNest.coordinates);
  Value mask = loopNest.mask;
  if (mask) {
    mask = reshapeContractionMask(builder, loc, mask, tileShape,
                                  plan.dimensions, contractionTileShape);
  }

  // 4. Clone the upstream producer DAG inside the loop with strip-mined shapes.
  ProducerCloner cloner(tileShape, contractingCoordinates, loadPadding,
                        builder);
  FailureOr<Value> tile = cloner.clone(reduce.getInput());
  if (failed(tile)) {
    return failure();
  }
  if (!loadPadding) {
    mask = broadcastContractionMask(builder, loc, mask, tileShape);
    *tile = applyPaddingMask(builder, loc, *tile, mask, identity);
  }

  Value oldInput = reduce.getInput();
  if (loopNest.loops.empty()) {
    builder.modifyOpInPlace(reduce,
                            [&] { reduce.getInputMutable().assign(*tile); });
    eraseDeadProducerOps(builder, ValueRange{oldInput});
    return success();
  }

  // 5. Apply prologue, combine with carried accumulator, and yield.
  Value reductionTile =
      createReductionPrologue(builder, loc, reduce.getReductionMode(), *tile);
  if (reductionTile != *tile) {
    builder.modifyOpInPlace(reduce, [&] {
      reduce->setAttr("nv_tensor_ir.reduction_prologue_applied",
                      builder.getUnitAttr());
    });
  }
  Value combined =
      createAccumulatorStep(builder, loc, reduce.getReductionMode(),
                            loopNest.carried.front(), reductionTile);
  if (!combined) {
    return reduce.emitError("unsupported reduction accumulation mode");
  }
  setContractionLoopYields(builder, loopNest.loops, combined);

  builder.modifyOpInPlace(reduce, [&] {
    reduce.getInputMutable().assign(loopNest.loops.front().getResult(0));
  });
  eraseDeadProducerOps(builder, ValueRange{oldInput});

  // 6. Handle degenerate local reductions or apply normalization epilogues.
  bool hasDegenerateLocalReduction = llvm::all_of(
      contractionTileShape, [](int64_t extent) { return extent == 1; });
  if (hasDegenerateLocalReduction) {
    // Every local contraction extent is one, so the loop accumulation has
    // already completed the reduction and the residual ReduceOp can be erased.
    builder.setInsertionPoint(reduce);
    Value result = createDegenerateReductionEpilogue(
        builder, loc, reduce.getReductionMode(),
        loopNest.loops.front().getResult(0), reductionSize);
    if (result.getType() != reduce.getType()) {
      result = UnrealizedConversionCastOp::create(
                   builder, loc, TypeRange{reduce.getType()}, result)
                   .getResult(0);
    }
    builder.replaceOp(reduce, result);
  } else if (reduce.getReductionMode() == ReductionMode::avg) {
    builder.modifyOpInPlace(
        reduce, [&] { reduce.setReductionMode(ReductionMode::add); });
    builder.setInsertionPointAfter(reduce);
    Value result = createDegenerateReductionEpilogue(
        builder, loc, ReductionMode::avg, reduce.getResult(), reductionSize);
    builder.replaceAllUsesExcept(reduce.getResult(), result,
                                 result.getDefiningOp());
  }
  return success();
}

/// Strip-mine a user-defined ReduceUDOp:
/// 1. Validate contracting dimensions and derive strip-mined tile shape.
/// 2. Initialize accumulators for each input using its corresponding identity.
/// 3. Construct scf.for loop nest over contracting dimensions.
/// 4. Clone producer DAGs for all inputs with shrunken tile shapes.
/// 5. Lift the user-defined reduction body from scalar arithmetic to tensor tiles.
/// 6. Wire yields, update reduce inputs, and clean up dead producers.
static LogicalResult stripMineReduction(RewriterBase &builder,
                                        ReduceUDOp reduce,
                                        int64_t reductionTileSize) {
  // 1. Plan strip-mining and check whether contraction fits in a single tile.
  if (reduce.getInputs().empty()) {
    return reduce.emitError("user-defined reduction has no inputs");
  }
  FailureOr<ReductionTilingPlan> planOr =
      createReductionTilingPlan(reduce, reductionTileSize);
  if (failed(planOr)) {
    return failure();
  }
  ReductionTilingPlan plan = std::move(*planOr);
  ArrayRef<int64_t> reductionShape = plan.reductionShape;
  ArrayRef<int64_t> contractionTileShape = plan.contractionTileShape;
  if (contractionTileShape == reductionShape) {
    return success();
  }
  for (Value input : reduce.getInputs()) {
    DenseSet<Operation *> contractionSearch;
    if (hasNestedContraction(input, contractionSearch)) {
      return success();
    }
  }

  // 2. Initialize partial accumulators for each input using its identity.
  builder.setInsertionPoint(reduce);
  Location loc = reduce.getLoc();
  ArrayRef<int64_t> tileShape = plan.operandTileShape;

  if (reduce.getIdentity().size() != reduce.getNumOperands()) {
    return reduce.emitError(
        "user-defined reduction requires one identity per input");
  }
  TilePaddingAttr loadPadding = getReductionLoadPadding(builder, reduce);
  SmallVector<Value> carried;
  carried.reserve(reduce.getNumOperands());
  for (auto [input, identity] :
       llvm::zip_equal(reduce.getInputs(), reduce.getIdentity())) {
    Type elementType = cast<RankedTensorType>(input.getType()).getElementType();
    carried.push_back(createSplat(
        builder, loc, RankedTensorType::get(tileShape, elementType), identity));
  }

  // 3. Build the scf.for loop nest over contracting dimensions.
  ContractionLoopNest loopNest = createContractionLoopNest(
      builder, loc, reductionShape, contractionTileShape, carried,
      /*buildMask=*/!loadPadding);
  DenseMap<unsigned, Value> contractingCoordinates =
      mapContractionCoordinates(plan.dimensions, loopNest.coordinates);
  Value mask = loopNest.mask;
  if (mask) {
    mask = reshapeContractionMask(builder, loc, mask, tileShape,
                                  plan.dimensions, contractionTileShape);
  }

  // 4. Clone upstream producer DAGs for all inputs with strip-mined shapes.
  ProducerCloner cloner(tileShape, contractingCoordinates, loadPadding,
                        builder);
  SmallVector<Value> tiles;
  tiles.reserve(reduce.getNumOperands());
  for (Value input : reduce.getInputs()) {
    FailureOr<Value> tile = cloner.clone(input);
    if (failed(tile)) {
      return failure();
    }
    tiles.push_back(*tile);
  }
  if (!loadPadding) {
    mask = broadcastContractionMask(builder, loc, mask, tileShape);
    for (auto [index, identity] : llvm::enumerate(reduce.getIdentity())) {
      tiles[index] =
          applyPaddingMask(builder, loc, tiles[index], mask, identity);
    }
  }

  SmallVector<Value> oldInputs(reduce.getInputs());
  if (loopNest.loops.empty()) {
    builder.modifyOpInPlace(reduce,
                            [&] { reduce.getInputsMutable().assign(tiles); });
    eraseDeadProducerOps(builder, oldInputs);
    return success();
  }

  // 5. Lift the scalar user-defined reduction body to operate on tensor tiles.
  FailureOr<SmallVector<Value>> combined =
      liftReductionBody(reduce, loopNest.carried, tiles, tileShape, builder);
  if (failed(combined)) {
    return failure();
  }
  setContractionLoopYields(builder, loopNest.loops, *combined);

  // 6. Wire yields through loop nest and clean up dead producers.
  builder.modifyOpInPlace(reduce, [&] {
    reduce.getInputsMutable().assign(loopNest.loops.front().getResults());
  });
  eraseDeadProducerOps(builder, oldInputs);
  return success();
}

static DenseI64ArrayAttr getMatmulArray(MatmulOp matmul, StringRef name) {
  return matmul->getAttrOfType<DenseI64ArrayAttr>(name);
}

/// Strip temporary formation metadata attributes attached to a MatmulOp and its
/// input reshapes during FormGridPass.
///
/// Once strip-mining has formed explicit contraction loops and shapes, these
/// temporary annotations are dead and must be removed before downstream conversion.
static void removeMatmulFormationAttrs(RewriterBase &rewriter,
                                       MatmulOp matmul) {
  rewriter.modifyOpInPlace(matmul, [&] {
    matmul->removeAttr("nv_tensor_ir.contraction_shape");
    matmul->removeAttr("nv_tensor_ir.lhs_source_shape");
    matmul->removeAttr("nv_tensor_ir.rhs_source_shape");
    matmul->removeAttr("nv_tensor_ir.lhs_contracting_dimensions");
    matmul->removeAttr("nv_tensor_ir.rhs_contracting_dimensions");
  });
  for (Value operand : {matmul.getA(), matmul.getB()}) {
    Operation *producer = operand.getDefiningOp();
    if (producer && producer->hasAttr("nv_tensor_ir.matmul_input_reshape")) {
      rewriter.modifyOpInPlace(producer, [&] {
        producer->removeAttr("nv_tensor_ir.matmul_input_reshape");
      });
    }
  }
}

/// Strip-mine a matrix multiplication (MatmulOp):
/// 1. Read formation attributes attached by FormGridPass (contraction shape,
///    source shapes, contracting dimension indices).
/// 2. Calculate strip-mined contraction tile shape for contracting dimension K.
/// 3. Unwrap formation input reshapes and determine load padding neutrality.
/// 4. Initialize result accumulator tensor with zero.
/// 5. Construct scf.for loop nest over contracting K dimensions.
/// 6. Clone LHS and RHS producer DAGs with shrunken K dimension and loop variables.
/// 7. Apply padding masks if load padding is not neutral.
/// 8. Reshape LHS/RHS to canonical MMA shapes ([..., tileK] and [..., tileK, N]).
/// 9. Emit inner MatmulOp with carried accumulator, wire yields, and replace original.
static LogicalResult stripMineMatmul(RewriterBase &builder, MatmulOp matmul,
                                     int64_t contractionTileSize) {
  // 1. Unpack and validate matmul formation metadata.
  DenseI64ArrayAttr contractionShapeAttr =
      getMatmulArray(matmul, "nv_tensor_ir.contraction_shape");
  DenseI64ArrayAttr lhsSourceShapeAttr =
      getMatmulArray(matmul, "nv_tensor_ir.lhs_source_shape");
  DenseI64ArrayAttr rhsSourceShapeAttr =
      getMatmulArray(matmul, "nv_tensor_ir.rhs_source_shape");
  DenseI64ArrayAttr lhsContractingDimsAttr =
      getMatmulArray(matmul, "nv_tensor_ir.lhs_contracting_dimensions");
  DenseI64ArrayAttr rhsContractingDimsAttr =
      getMatmulArray(matmul, "nv_tensor_ir.rhs_contracting_dimensions");
  if (!contractionShapeAttr || !lhsSourceShapeAttr || !rhsSourceShapeAttr ||
      !lhsContractingDimsAttr || !rhsContractingDimsAttr) {
    return matmul.emitError("strip mining requires matmul formation metadata");
  }

  ArrayRef<int64_t> contractionShape = contractionShapeAttr.asArrayRef();
  ArrayRef<int64_t> lhsContractingDims = lhsContractingDimsAttr.asArrayRef();
  ArrayRef<int64_t> rhsContractingDims = rhsContractingDimsAttr.asArrayRef();
  if (contractionShape.empty() ||
      contractionShape.size() != lhsContractingDims.size() ||
      contractionShape.size() != rhsContractingDims.size()) {
    return matmul.emitError("invalid matmul contraction metadata");
  }

  // 2. Calculate contraction tile shape for dimension K.
  SmallVector<int64_t> contractionTileShape =
      calculateReductionTileShape(contractionShape, contractionTileSize);
  auto lhsInfo = matmul.getA().getDefiningOp<TrmmTileInfoOp>();
  auto rhsInfo = matmul.getB().getDefiningOp<TrmmTileInfoOp>();
  Value lhsInput = lhsInfo ? lhsInfo.getInput() : matmul.getA();
  Value rhsInput = rhsInfo ? rhsInfo.getInput() : matmul.getB();
  if (contractionTileShape == contractionShape) {
    Value oldLhs = matmul.getA();
    Value oldRhs = matmul.getB();
    builder.modifyOpInPlace(matmul, [&] {
      matmul.getAMutable().assign(lhsInput);
      matmul.getBMutable().assign(rhsInput);
      matmul->removeAttr("left_triangle");
      matmul->removeAttr("right_triangle");
    });
    removeMatmulFormationAttrs(builder, matmul);
    eraseDeadProducerOps(builder, ValueRange{oldLhs, oldRhs});
    return success();
  }

  // 3. Derive LHS and RHS tile shapes with contracting dimensions shrunken.
  SmallVector<int64_t> lhsSourceShape(lhsSourceShapeAttr.asArrayRef());
  SmallVector<int64_t> rhsSourceShape(rhsSourceShapeAttr.asArrayRef());
  for (auto [dimension, tile] :
       llvm::zip_equal(lhsContractingDims, contractionTileShape)) {
    if (dimension < 0 ||
        static_cast<size_t>(dimension) >= lhsSourceShape.size()) {
      return matmul.emitError("invalid LHS contracting dimension");
    }
    lhsSourceShape[dimension] = tile;
  }
  for (auto [dimension, tile] :
       llvm::zip_equal(rhsContractingDims, contractionTileShape)) {
    if (dimension < 0 ||
        static_cast<size_t>(dimension) >= rhsSourceShape.size()) {
      return matmul.emitError("invalid RHS contracting dimension");
    }
    rhsSourceShape[dimension] = tile;
  }

  auto unwrapFormationReshape = [](Value operand) -> Value {
    if (auto reshape = operand.getDefiningOp<ReshapeOp>();
        reshape && reshape->hasAttr("nv_tensor_ir.matmul_input_reshape")) {
      return reshape.getInput();
    }
    return operand;
  };
  Value lhsSource = unwrapFormationReshape(lhsInput);
  Value rhsSource = unwrapFormationReshape(rhsInput);

  // 4. Initialize result accumulator tensor with zeros.
  builder.setInsertionPoint(matmul);
  Location loc = matmul.getLoc();
  TilePaddingAttr lhsLoadPadding;
  if (isLoadPaddingNeutral(lhsSource, lhsContractingDims)) {
    lhsLoadPadding =
        TilePaddingAttr::get(builder.getContext(), TilePadding::Zero);
  }
  TilePaddingAttr rhsLoadPadding;
  if (isLoadPaddingNeutral(rhsSource, rhsContractingDims)) {
    rhsLoadPadding =
        TilePaddingAttr::get(builder.getContext(), TilePadding::Zero);
  }
  auto resultType = cast<RankedTensorType>(matmul.getType());
  Type elementType = resultType.getElementType();
  Attribute zero = elementType.isFloat()
                       ? Attribute(builder.getFloatAttr(elementType, 0.0))
                       : Attribute(builder.getIntegerAttr(elementType, 0));
  Value carried = createSplat(builder, loc, resultType, zero);
  bool maskNeeded = !lhsLoadPadding || !rhsLoadPadding;
  for (auto [extent, tile] :
       llvm::zip_equal(contractionShape, contractionTileShape)) {
    if (extent <= 0 || tile <= 0) {
      return matmul.emitError(
          "matmul contracting extents and tiles must be positive");
    }
  }

  Value lowerBound;
  Value upperBound;
  bool hasLeftTriangle = matmul.getLeftTriangle().has_value();
  bool hasRightTriangle = matmul.getRightTriangle().has_value();
  if (hasLeftTriangle || hasRightTriangle) {
    if (contractionShape.size() != 1 || (hasLeftTriangle && !lhsInfo) ||
        (hasRightTriangle && !rhsInfo)) {
      return matmul.emitError(
          "triangular matmul requires global tile formation metadata "
          "and an unfragmented K dimension");
    }
    Value tileK = arith::ConstantIndexOp::create(builder, loc,
                                                 contractionTileShape.front());
    Value countK = arith::ConstantIndexOp::create(
        builder, loc,
        llvm::divideCeil(contractionShape.front(),
                         contractionTileShape.front()));
    lowerBound = arith::ConstantIndexOp::create(builder, loc, 0);
    upperBound = countK;
    bool hasLowerBound = false;
    auto restrictBounds = [&](TrmmTileInfoOp info, bool restrictLower) {
      if (restrictLower) {
        Value firstK =
            arith::DivUIOp::create(builder, loc, info.getOffset(), tileK);
        Value begin = arith::MinUIOp::create(builder, loc, firstK, countK);
        if (hasLowerBound) {
          lowerBound = arith::MaxUIOp::create(builder, loc, lowerBound, begin);
        } else {
          lowerBound = begin;
          hasLowerBound = true;
        }
      } else {
        Value span =
            arith::ConstantIndexOp::create(builder, loc, info.getSpan());
        Value end = arith::AddIOp::create(builder, loc, info.getOffset(), span);
        Value endK = arith::CeilDivUIOp::create(builder, loc, end, tileK);
        upperBound = arith::MinUIOp::create(builder, loc, endK, upperBound);
      }
    };
    if (hasLeftTriangle) {
      restrictBounds(lhsInfo, matmul.getLeftTriangle() == Triangle::Upper);
    }
    if (hasRightTriangle) {
      restrictBounds(rhsInfo, matmul.getRightTriangle() == Triangle::Lower);
    }
    // Opposing triangular bounds can have an empty intersection. Emit a
    // zero-trip loop with equal bounds, preserving its zero accumulator.
    if (hasLeftTriangle && hasRightTriangle) {
      lowerBound = arith::MinUIOp::create(builder, loc, lowerBound, upperBound);
    }
  }

  // 5. Build scf.for loop nest over contracting K dimensions.
  ContractionLoopNest loopNest = createContractionLoopNest(
      builder, loc, contractionShape, contractionTileShape, ValueRange{carried},
      maskNeeded, lowerBound, upperBound);
  DenseMap<unsigned, Value> lhsCoordinates =
      mapContractionCoordinates(lhsContractingDims, loopNest.coordinates);
  DenseMap<unsigned, Value> rhsCoordinates =
      mapContractionCoordinates(rhsContractingDims, loopNest.coordinates);
  Value contractionMask = loopNest.mask;
  carried = loopNest.carried.front();

  // 6. Clone LHS and RHS producer DAGs with shrunken K dimension.
  Value lhsMask;
  if (!lhsLoadPadding) {
    lhsMask =
        reshapeContractionMask(builder, loc, contractionMask, lhsSourceShape,
                               lhsContractingDims, contractionTileShape);
  }
  Value rhsMask;
  if (!rhsLoadPadding) {
    rhsMask =
        reshapeContractionMask(builder, loc, contractionMask, rhsSourceShape,
                               rhsContractingDims, contractionTileShape);
  }
  ProducerCloner lhsCloner(lhsSourceShape, lhsCoordinates, lhsLoadPadding,
                           builder);
  ProducerCloner rhsCloner(rhsSourceShape, rhsCoordinates, rhsLoadPadding,
                           builder);
  FailureOr<Value> lhs = lhsCloner.clone(lhsSource);
  FailureOr<Value> rhs = rhsCloner.clone(rhsSource);
  if (failed(lhs) || failed(rhs)) {
    return failure();
  }

  // 7. Apply masks if load padding is not neutral.
  if (maskNeeded) {
    if (lhsMask) {
      lhsMask = broadcastContractionMask(builder, loc, lhsMask, lhsSourceShape);
      Type lhsElementType =
          cast<RankedTensorType>((*lhs).getType()).getElementType();
      Attribute zero =
          lhsElementType.isFloat()
              ? Attribute(builder.getFloatAttr(lhsElementType, 0.0))
              : Attribute(builder.getIntegerAttr(lhsElementType, 0));
      *lhs = applyPaddingMask(builder, loc, *lhs, lhsMask, zero);
    }
    if (rhsMask) {
      rhsMask = broadcastContractionMask(builder, loc, rhsMask, rhsSourceShape);
      Type rhsElementType =
          cast<RankedTensorType>((*rhs).getType()).getElementType();
      Attribute zero =
          rhsElementType.isFloat()
              ? Attribute(builder.getFloatAttr(rhsElementType, 0.0))
              : Attribute(builder.getIntegerAttr(rhsElementType, 0));
      *rhs = applyPaddingMask(builder, loc, *rhs, rhsMask, zero);
    }
  }

  // 8. Reshape operands to canonical MMA layout and emit inner MatmulOp.
  int64_t tileK = llvm::product_of(contractionTileShape);
  SmallVector<int64_t> lhsMmaShape(
      cast<RankedTensorType>(matmul.getA().getType()).getShape());
  SmallVector<int64_t> rhsMmaShape(
      cast<RankedTensorType>(matmul.getB().getType()).getShape());
  lhsMmaShape.back() = tileK;
  rhsMmaShape[rhsMmaShape.size() - 2] = tileK;
  auto reshape = [&](Value value, ArrayRef<int64_t> shape) -> Value {
    auto type = cast<RankedTensorType>(value.getType());
    if (type.getShape() == shape) {
      return value;
    }
    return ReshapeOp::create(
        builder, loc, RankedTensorType::get(shape, type.getElementType()),
        value);
  };
  Value localLhs = reshape(*lhs, lhsMmaShape);
  Value localRhs = reshape(*rhs, rhsMmaShape);
  Value oldLhs = matmul.getA();
  Value oldRhs = matmul.getB();
  if (loopNest.loops.empty()) {
    builder.modifyOpInPlace(matmul, [&] {
      matmul->setOperand(0, localLhs);
      matmul->setOperand(1, localRhs);
    });
    removeMatmulFormationAttrs(builder, matmul);
    eraseDeadProducerOps(builder, ValueRange{oldLhs, oldRhs});
    return success();
  }

  Value localResult =
      MatmulOp::create(builder, loc, resultType, localLhs, localRhs, carried,
                       nullptr, nullptr, matmul.getInputPrecisionAttr());
  setContractionLoopYields(builder, loopNest.loops, localResult);

  // 9. Wire yields and replace original MatmulOp.
  Value result = loopNest.loops.front().getResult(0);
  builder.replaceOp(matmul, result);
  eraseDeadProducerOps(builder, ValueRange{oldLhs, oldRhs});
  return success();
}

namespace {
struct TileReductionsPass
    : public nv_tensor_ir::impl::TileReductionsPassBase<TileReductionsPass> {
  using Base::Base;

  void runOnOperation() override {
    // 1. Validate pass configuration options.
    if (reduction_tile_size < 1 ||
        !llvm::isPowerOf2_64(static_cast<uint64_t>(reduction_tile_size))) {
      getOperation().emitError()
          << "reduction-tile-size must be a positive power of two, got "
          << static_cast<int64_t>(reduction_tile_size);
      signalPassFailure();
      return;
    }

    // 2. Collect and strip-mine all contraction operations in the function.
    SmallVector<ReduceOp> reductions;
    SmallVector<ReduceUDOp> userDefinedReductions;
    SmallVector<MatmulOp> matmuls;
    getOperation().walk([&](ReduceOp reduce) { reductions.push_back(reduce); });
    getOperation().walk(
        [&](ReduceUDOp reduce) { userDefinedReductions.push_back(reduce); });
    getOperation().walk([&](MatmulOp matmul) { matmuls.push_back(matmul); });
    IRRewriter rewriter(&getContext());
    for (ReduceOp reduce : reductions) {
      if (failed(stripMineReduction(rewriter, reduce, reduction_tile_size))) {
        signalPassFailure();
        return;
      }
    }
    for (ReduceUDOp reduce : userDefinedReductions) {
      if (failed(stripMineReduction(rewriter, reduce, reduction_tile_size))) {
        signalPassFailure();
        return;
      }
    }
    for (MatmulOp matmul : matmuls) {
      if (failed(stripMineMatmul(rewriter, matmul, reduction_tile_size))) {
        signalPassFailure();
        return;
      }
    }
  }
};

} // namespace
