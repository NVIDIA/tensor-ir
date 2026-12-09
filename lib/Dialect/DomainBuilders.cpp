// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/// IterationDomainOpInterface::buildSegments of TensorIR operations: each
/// operation is rebuilt over the operands and loops of new iteration domains.
/// A reduction or contraction iterates at least one reduction loop, the
/// operand dimensions of its reduction loops, and produces its parallel loops
/// in an order of its own, which a transpose and a reshape move into the order
/// and unit dimensions of the result map.

#include "tensor_ir/Dialect/TensorIR.h"

#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/IRMapping.h"

#include "llvm/ADT/STLExtras.h"

using namespace mlir;
using namespace mlir::nv_tensor_ir;

/// The loop that each result of `map` enumerates.
static SmallVector<unsigned> getLoopList(AffineMap map) {
  return llvm::map_to_vector(map.getResults(), [](AffineExpr expr) {
    return cast<AffineDimExpr>(expr).getPosition();
  });
}

static SmallVector<OpFoldResult> getSizes(const DomainSegment &segment,
                                          ArrayRef<unsigned> loops) {
  return llvm::map_to_vector(
      loops, [&](unsigned loop) { return segment.loopSizes[loop]; });
}

/// The extents of the results of `segment`: the extent of the loop of each
/// result dimension, or one at a constant.
static SmallVector<OpFoldResult> getResultSizes(OpBuilder &builder,
                                                const DomainSegment &segment) {
  return llvm::map_to_vector(segment.resultMap.getResults(),
                             [&](AffineExpr expr) -> OpFoldResult {
                               if (auto dim = dyn_cast<AffineDimExpr>(expr)) {
                                 return segment.loopSizes[dim.getPosition()];
                               }
                               return builder.getIndexAttr(1);
                             });
}

static RankedTensorType getTensorType(ArrayRef<OpFoldResult> sizes,
                                      Type elementType) {
  auto shape = llvm::map_to_vector(sizes, [](OpFoldResult size) {
    return getConstantIntValue(size).value_or(ShapedType::kDynamic);
  });
  return RankedTensorType::get(shape, elementType);
}

/// The values of the dynamic extents among `sizes`, or none when one of them
/// has no value.
static SmallVector<Value> getDynamicExtents(ArrayRef<OpFoldResult> sizes) {
  SmallVector<Value> values;
  for (OpFoldResult size : sizes) {
    if (getConstantIntValue(size)) {
      continue;
    }
    if (!size) {
      return {};
    }
    values.push_back(cast<Value>(size));
  }
  return values;
}

static Type getElementType(Value value) {
  return cast<ShapedType>(value.getType()).getElementType();
}

/// Verifies that `op` is built over one segment whose loops are parallel and
/// whose operand and result maps are the identity.
static LogicalResult verifyIdentitySegment(Operation *op,
                                           ArrayRef<DomainSegment> segments) {
  auto isIdentity = [](AffineMap map) {
    return map.getNumResults() == 0 || map.isIdentity();
  };
  if (segments.size() != 1 ||
      llvm::is_contained(segments.front().iteratorTypes,
                         utils::IteratorType::reduction) ||
      !segments.front().resultMap.isIdentity() ||
      !llvm::all_of(segments.front().operandMaps, isIdentity)) {
    return op->emitOpError(
        "cannot be built over a domain whose indexing maps are not the "
        "identity");
  }
  return success();
}

FailureOr<SmallVector<Value>>
nv_tensor_ir::detail::clonePointwise(Operation *op, OpBuilder &builder,
                                     ArrayRef<DomainSegment> segments) {
  if (failed(verifyIdentitySegment(op, segments))) {
    return failure();
  }
  const DomainSegment &segment = segments.front();
  IRMapping mapping;
  for (auto [operand, value] :
       llvm::zip_equal(cast<IterationDomainOpInterface>(op).getDataOperands(),
                       segment.operands)) {
    mapping.map(operand->get(), value);
  }
  Operation *clone = builder.clone(*op, mapping);
  SmallVector<OpFoldResult> sizes = getResultSizes(builder, segment);
  for (Value result : clone->getResults()) {
    if (auto type = dyn_cast<RankedTensorType>(result.getType())) {
      result.setType(getTensorType(sizes, type.getElementType()));
    }
  }
  return llvm::to_vector_of<Value>(clone->getResults());
}

FailureOr<SmallVector<Value>>
SplatOp::buildSegments(OpBuilder &builder, ArrayRef<DomainSegment> segments,
                       AccumulatorFn getAccumulator) {
  if (failed(verifyIdentitySegment(*this, segments))) {
    return failure();
  }
  SmallVector<OpFoldResult> sizes = getResultSizes(builder, segments.front());
  return SmallVector<Value>{
      SplatOp::create(
          builder, getLoc(),
          getTensorType(sizes, getOutput().getType().getElementType()),
          segments.front().operands.front(), getDynamicExtents(sizes))
          .getResult()};
}

FailureOr<SmallVector<Value>>
FromIndexOp::buildSegments(OpBuilder &builder, ArrayRef<DomainSegment> segments,
                           AccumulatorFn getAccumulator) {
  if (failed(verifyIdentitySegment(*this, segments))) {
    return failure();
  }
  SmallVector<OpFoldResult> sizes = getResultSizes(builder, segments.front());
  Type elementType = getResult().getType().getElementType();
  Value scalar = segments.front().operands.front();
  RankedTensorType resultType = getTensorType(sizes, elementType);
  if (llvm::all_of(sizes, [](OpFoldResult size) {
        return getConstantIntValue(size) == 1;
      })) {
    Value result = FromIndexOp::create(builder, getLoc(), resultType, scalar);
    return SmallVector<Value>{result};
  }
  if (llvm::is_contained(resultType.getShape(), 0)) {
    return emitOpError("cannot materialize zero-sized tensor from index");
  }
  SmallVector<int64_t> unitShape(sizes.size(), 1);
  auto unitType = RankedTensorType::get(unitShape, elementType);
  Value unit = FromIndexOp::create(builder, getLoc(), unitType, scalar);
  Value result = BroadcastOp::create(builder, getLoc(), resultType, unit,
                                     getDynamicExtents(sizes));
  return SmallVector<Value>{result};
}

FailureOr<SmallVector<Value>>
ConstantOp::buildSegments(OpBuilder &builder, ArrayRef<DomainSegment> segments,
                          AccumulatorFn getAccumulator) {
  if (failed(verifyIdentitySegment(*this, segments))) {
    return failure();
  }
  RankedTensorType type =
      getTensorType(getResultSizes(builder, segments.front()),
                    cast<RankedTensorType>(getType()).getElementType());
  if (!type.hasStaticShape()) {
    return emitError(
        "a constant over a dynamic iteration space is not supported");
  }
  return generateTile(builder, /*operands=*/{}, type.getShape(), ValueRange{});
}

/// In the new domain, the operand of a broadcast or transpose already has the
/// coordinates of its result.
FailureOr<SmallVector<Value>>
BroadcastOp::buildSegments(OpBuilder &builder, ArrayRef<DomainSegment> segments,
                           AccumulatorFn getAccumulator) {
  if (failed(verifyIdentitySegment(*this, segments))) {
    return failure();
  }
  return SmallVector<Value>{segments.front().operands.front()};
}

FailureOr<SmallVector<Value>>
TransposeOp::buildSegments(OpBuilder &builder, ArrayRef<DomainSegment> segments,
                           AccumulatorFn getAccumulator) {
  if (failed(verifyIdentitySegment(*this, segments))) {
    return failure();
  }
  return SmallVector<Value>{segments.front().operands.front()};
}

/// The coefficient of each of the `numDims` dimensions in the linear
/// expression `expr`, followed by its constant term.
static std::optional<SmallVector<int64_t>>
getLinearCoefficients(AffineExpr expr, unsigned numDims) {
  SmallVector<int64_t> coefficients(numDims + 1, 0);
  std::function<bool(AffineExpr, int64_t)> accumulate = [&](AffineExpr term,
                                                            int64_t scale) {
    if (auto constant = dyn_cast<AffineConstantExpr>(term)) {
      coefficients.back() += scale * constant.getValue();
      return true;
    }
    if (auto dim = dyn_cast<AffineDimExpr>(term)) {
      coefficients[dim.getPosition()] += scale;
      return true;
    }
    auto binary = dyn_cast<AffineBinaryOpExpr>(term);
    if (!binary) {
      return false;
    }
    if (binary.getKind() == AffineExprKind::Add) {
      return accumulate(binary.getLHS(), scale) &&
             accumulate(binary.getRHS(), scale);
    }
    auto factor = dyn_cast<AffineConstantExpr>(binary.getRHS());
    return binary.getKind() == AffineExprKind::Mul && factor &&
           accumulate(binary.getLHS(), scale * factor.getValue());
  };
  if (!accumulate(expr, 1)) {
    return std::nullopt;
  }
  return coefficients;
}

/// An iota of the new domain holds the index of its loop, an affine function
/// `offset + sum_d stride_d * c_d` of the coordinates. A single coordinate
/// with unit stride and zero offset is an iota, valid over dynamic extents;
/// any other function sums scaled iotas and an offset of static shape.
FailureOr<SmallVector<Value>>
IotaOp::buildSegments(OpBuilder &builder, ArrayRef<DomainSegment> segments,
                      AccumulatorFn getAccumulator) {
  if (failed(verifyIdentitySegment(*this, segments))) {
    return failure();
  }
  const DomainSegment &segment = segments.front();
  Location loc = getLoc();
  Type elementType = getOutput().getType().getElementType();
  SmallVector<OpFoldResult> sizes = getResultSizes(builder, segment);
  RankedTensorType type = getTensorType(sizes, elementType);
  unsigned rank = sizes.size();
  std::optional<SmallVector<int64_t>> coefficients =
      getLinearCoefficients(segment.indices.front(), rank);
  if (!coefficients) {
    return emitOpError("indexes its loop by a non-linear expression");
  }
  int64_t offset = coefficients->back();
  SmallVector<std::pair<unsigned, int64_t>> varying;
  for (unsigned dim = 0; dim < rank; ++dim) {
    if ((*coefficients)[dim] != 0) {
      varying.emplace_back(dim, (*coefficients)[dim]);
    }
  }
  if (varying.size() == 1 && varying.front().second == 1 && offset == 0) {
    return SmallVector<Value>{IotaOp::create(builder, loc, type,
                                             varying.front().first,
                                             getDynamicExtents(sizes))
                                  .getResult()};
  }

  if (!type.hasStaticShape()) {
    return emitError("a sliced or split iota over a dynamic iteration space is "
                     "not supported");
  }
  // Floating-point coordinates accumulate in unsigned integers before the
  // conversion, which keeps them exact.
  Type indexElementType = elementType;
  if (isa<FloatType>(elementType)) {
    indexElementType =
        IntegerType::get(getContext(), 32, IntegerType::Unsigned);
  }
  auto indexType = RankedTensorType::get(type.getShape(), indexElementType);
  auto splatConstant = [&](int64_t value) {
    Attribute scalar = builder.getIntegerAttr(indexElementType, value);
    auto dense = cast<TypedAttr>(DenseElementsAttr::get(indexType, scalar));
    return ConstantOp::create(builder, loc, indexType, dense).getResult();
  };
  Value total;
  for (auto [dim, scale] : varying) {
    Value contribution =
        IotaOp::create(builder, loc, indexType, dim, ValueRange{}).getResult();
    if (scale != 1) {
      Value factor = splatConstant(scale);
      contribution = MulOp::create(builder, loc, contribution, factor);
    }
    total = total ? AddOp::create(builder, loc, total, contribution).getResult()
                  : contribution;
  }
  if (offset != 0 || !total) {
    Value base = splatConstant(offset);
    total = total ? AddOp::create(builder, loc, total, base).getResult() : base;
  }
  if (indexElementType != elementType) {
    total = ConvertOp::create(builder, loc, type, total).getResult();
  }
  return SmallVector<Value>{total};
}

/// A segment without reduction loops reduces one unit loop. Each operand
/// enumerates it after the loops that the first operand also enumerates,
/// through a reshape that inserts a unit dimension.
static DomainSegment padReduction(OpBuilder &builder, Location loc,
                                  DomainSegment segment) {
  if (llvm::is_contained(segment.iteratorTypes,
                         utils::IteratorType::reduction)) {
    return segment;
  }
  MLIRContext *context = builder.getContext();
  unsigned loop = segment.iteratorTypes.size();
  unsigned numLoops = loop + 1;
  segment.iteratorTypes.push_back(utils::IteratorType::reduction);
  segment.loopSizes.push_back(builder.getIndexAttr(1));
  SmallVector<unsigned> first = getLoopList(segment.operandMaps.front());
  for (auto [operand, map] :
       llvm::zip_equal(segment.operands, segment.operandMaps)) {
    SmallVector<unsigned> list = getLoopList(map);
    size_t position = llvm::count_if(
        list, [&](unsigned other) { return llvm::is_contained(first, other); });
    list.insert(list.begin() + position, loop);
    SmallVector<OpFoldResult> sizes = getSizes(segment, list);
    RankedTensorType type = getTensorType(sizes, getElementType(operand));
    // Interior reshapes only insert or remove unit dimensions, so a reshape
    // from the padded type is undone by reading its input.
    auto reshape = operand.getDefiningOp<ReshapeOp>();
    if (reshape && reshape.getInput().getType() == type) {
      operand = reshape.getInput();
    } else {
      operand = ReshapeOp::create(builder, loc, type, operand,
                                  getDynamicExtents(sizes));
    }
    map = AffineMap::getMultiDimMapWithTargets(numLoops, list, context);
  }
  segment.resultMap =
      AffineMap::get(numLoops, 0, segment.resultMap.getResults(), context);
  return segment;
}

/// Moves `results`, which enumerate the loops `produced` in order, into the
/// result map of `segment`: a transpose into the order of its loops and a
/// reshape that inserts its unit dimensions.
static SmallVector<Value> moveIntoResultMap(OpBuilder &builder, Location loc,
                                            const DomainSegment &segment,
                                            ArrayRef<unsigned> produced,
                                            ValueRange results) {
  SmallVector<unsigned> resultOrder;
  for (AffineExpr expr : segment.resultMap.getResults()) {
    if (auto dim = dyn_cast<AffineDimExpr>(expr)) {
      resultOrder.push_back(dim.getPosition());
    }
  }
  assert(std::is_permutation(resultOrder.begin(), resultOrder.end(),
                             produced.begin(), produced.end()) &&
         "every produced loop is a result dimension");
  SmallVector<int64_t> permutation =
      llvm::map_to_vector(resultOrder, [&](unsigned loop) -> int64_t {
        return llvm::find(produced, loop) - produced.begin();
      });
  SmallVector<OpFoldResult> sizes = getResultSizes(builder, segment);
  SmallVector<Value> moved;
  for (Value result : results) {
    Type elementType = getElementType(result);
    if (!llvm::is_sorted(permutation)) {
      result = TransposeOp::create(
          builder, loc,
          getTensorType(getSizes(segment, resultOrder), elementType), result,
          permutation);
    }
    if (cast<RankedTensorType>(result.getType()).getRank() !=
        static_cast<int64_t>(sizes.size())) {
      result =
          ReshapeOp::create(builder, loc, getTensorType(sizes, elementType),
                            result, getDynamicExtents(sizes));
    }
    moved.push_back(result);
  }
  return moved;
}

/// Builds a reduce or reduce_ud `op` over `segment`: a clone that reduces the
/// operand dimensions of the reduction loops, whose attributes
/// `setAttributes` sets. The result keeps the reduced dimensions as unit
/// dimensions when they are the unit dimensions of the result map.
static SmallVector<Value>
buildReduction(OpBuilder &builder, Operation *op, DomainSegment segment,
               function_ref<void(Operation *, DenseI32ArrayAttr)> setAttributes,
               Type overrideResultElementType = {}) {
  Location loc = op->getLoc();
  segment = padReduction(builder, loc, std::move(segment));
  auto isParallel = [&](unsigned loop) {
    return segment.iteratorTypes[loop] == utils::IteratorType::parallel;
  };
  SmallVector<int32_t> dimensions;
  SmallVector<unsigned> produced;
  SmallVector<OpFoldResult> keptSizes;
  for (auto [dim, loop] :
       llvm::enumerate(getLoopList(segment.operandMaps.front()))) {
    if (isParallel(loop)) {
      produced.push_back(loop);
      keptSizes.push_back(segment.loopSizes[loop]);
    } else {
      dimensions.push_back(dim);
      keptSizes.push_back(builder.getIndexAttr(1));
    }
  }
  SmallVector<unsigned> resultOrder;
  for (AffineExpr expr : segment.resultMap.getResults()) {
    if (auto dim = dyn_cast<AffineDimExpr>(expr)) {
      resultOrder.push_back(dim.getPosition());
    }
  }
  SmallVector<OpFoldResult> resultSizes = getResultSizes(builder, segment);
  bool keepsReduced =
      produced == resultOrder && keptSizes.size() == resultSizes.size() &&
      llvm::all_of(llvm::zip_equal(keptSizes, resultSizes), [](auto pair) {
        return isEqualConstantIntOrValue(std::get<0>(pair), std::get<1>(pair));
      });
  SmallVector<OpFoldResult> sizes =
      keepsReduced ? keptSizes : getSizes(segment, produced);

  Operation *built = builder.clone(*op);
  built->setOperands(segment.operands);
  setAttributes(built, builder.getDenseI32ArrayAttr(dimensions));
  for (Value result : built->getResults()) {
    Type elementType = overrideResultElementType ? overrideResultElementType
                                                 : getElementType(result);
    result.setType(getTensorType(sizes, elementType));
  }
  if (keepsReduced) {
    return llvm::to_vector_of<Value>(built->getResults());
  }
  return moveIntoResultMap(builder, loc, segment, produced,
                           built->getResults());
}

/// Combines `lhs` and `rhs`, the results of two segments of a reduction in
/// `mode`, or returns null for a mode without such a combination.
static Value combineSegments(OpBuilder &builder, Location loc,
                             ReductionMode mode, Value lhs, Value rhs) {
  switch (mode) {
  case ReductionMode::add:
  case ReductionMode::norm1:
    return AddOp::create(builder, loc, lhs, rhs);
  case ReductionMode::mul:
  case ReductionMode::mul_no_zeros:
    return MulOp::create(builder, loc, lhs, rhs);
  case ReductionMode::max:
  case ReductionMode::amax:
    return MaxOp::create(builder, loc, lhs, rhs);
  case ReductionMode::min:
    return MinOp::create(builder, loc, lhs, rhs);
  default:
    return Value();
  }
}

/// Each segment reduces in the mode of the reduction, and the combiner of the
/// mode combines the segments.
FailureOr<SmallVector<Value>>
ReduceOp::buildSegments(OpBuilder &builder, ArrayRef<DomainSegment> segments,
                        AccumulatorFn getAccumulator) {
  Location loc = getLoc();
  ReductionMode mode = getReductionMode();
  Type resultElementType = getType().getElementType();
  std::optional<Type> computeType = getComputeType();
  Type partialElementType =
      segments.size() > 1 && computeType ? *computeType : resultElementType;
  Value combined;
  for (const DomainSegment &segment : segments) {
    Value result = buildReduction(
                       builder, *this, segment,
                       [](Operation *built, DenseI32ArrayAttr dimensions) {
                         cast<ReduceOp>(built).setDimensionsAttr(dimensions);
                       },
                       partialElementType)
                       .front();
    if (!combined) {
      combined = result;
      continue;
    }
    combined = combineSegments(builder, loc, mode, combined, result);
    if (!combined) {
      return emitError("cannot combine the segments of the reduction");
    }
  }
  if (partialElementType != resultElementType) {
    auto resultType =
        cast<RankedTensorType>(combined.getType()).clone(resultElementType);
    combined = ConvertOp::create(builder, loc, resultType, combined);
  }
  return SmallVector<Value>{combined};
}

FailureOr<SmallVector<Value>>
ReduceUDOp::buildSegments(OpBuilder &builder, ArrayRef<DomainSegment> segments,
                          AccumulatorFn getAccumulator) {
  if (segments.size() != 1) {
    return emitError("a user-defined reduction along a concatenated dimension "
                     "is not normalizable");
  }
  return buildReduction(builder, *this, segments.front(),
                        [](Operation *built, DenseI32ArrayAttr dimensions) {
                          cast<ReduceUDOp>(built).setDimensionsAttr(dimensions);
                        });
}

/// Builds a contraction of `op`, a matmul or contraction, over `segments`.
/// The product lists the batch and lhs free loops in lhs order, then the rhs
/// free loops in rhs order, the orders in which TileReductions reads the tiles
/// of both operands; the maps number these loops first, then the reduction
/// loops in lhs order. Each segment accumulates into the product of the
/// previous one, the first into the accumulator of `op`, if any.
static FailureOr<SmallVector<Value>>
buildContraction(OpBuilder &builder, Operation *op,
                 ArrayRef<DomainSegment> segments, bool accumulates,
                 AccumulatorFn getAccumulator, TriangleAttr leftTriangle,
                 TriangleAttr rightTriangle, InputPrecision inputPrecision) {
  Location loc = op->getLoc();
  MLIRContext *context = op->getContext();
  if (segments.size() > 1 && (leftTriangle || rightTriangle)) {
    return op->emitError("a triangular operand requires an unconcatenated "
                         "contraction dimension");
  }
  Type elementType = getElementType(op->getResult(0));
  Value carried;
  SmallVector<unsigned> produced;
  DomainSegment segment;
  for (const DomainSegment &original : segments) {
    segment = padReduction(builder, loc, original);
    auto isParallel = [&](unsigned loop) {
      return segment.iteratorTypes[loop] == utils::IteratorType::parallel;
    };
    SmallVector<unsigned> lhs = getLoopList(segment.operandMaps[0]);
    SmallVector<unsigned> rhs = getLoopList(segment.operandMaps[1]);
    auto getFree = [&](ArrayRef<unsigned> list, ArrayRef<unsigned> other) {
      return llvm::filter_to_vector(list, [&](unsigned loop) {
        return isParallel(loop) && !llvm::is_contained(other, loop);
      });
    };
    SmallVector<unsigned> left = getFree(lhs, rhs);
    SmallVector<unsigned> right = getFree(rhs, lhs);
    produced = llvm::filter_to_vector(lhs, [&](unsigned loop) {
      return isParallel(loop) && llvm::is_contained(rhs, loop);
    });
    llvm::append_range(produced, left);
    llvm::append_range(produced, right);
    SmallVector<unsigned> dims = produced;
    llvm::append_range(dims, llvm::make_filter_range(lhs, [&](unsigned loop) {
                         return !isParallel(loop);
                       }));

    // Triangular promises bound the contraction loop by the row or column of
    // one output tile, which requires a single contraction loop and a single
    // free loop of the triangular operand.
    for (auto [triangle, name, free, axis] :
         {std::tuple{leftTriangle, "left_triangle", left.size(), "M"},
          std::tuple{rightTriangle, "right_triangle", right.size(), "N"}}) {
      if (!triangle) {
        continue;
      }
      if (dims.size() - produced.size() != 1) {
        return op->emitError()
               << name << " requires an unfragmented K dimension";
      }
      if (free > 1) {
        return op->emitError()
               << name << " requires an unfragmented " << axis << " dimension";
      }
    }

    auto getMap = [&](ArrayRef<unsigned> list) {
      SmallVector<unsigned> positions =
          llvm::map_to_vector(list, [&](unsigned loop) -> unsigned {
            return llvm::find(dims, loop) - dims.begin();
          });
      return AffineMap::getMultiDimMapWithTargets(dims.size(), positions,
                                                  context);
    };
    // The accumulator is read in the order of the produced loops.
    Value acc = carried;
    if (!acc && accumulates) {
      SmallVector<unsigned> resultDims =
          llvm::map_to_vector(produced, [&](unsigned loop) -> unsigned {
            return llvm::find(segment.resultMap.getResults(),
                              getAffineDimExpr(loop, context)) -
                   segment.resultMap.getResults().begin();
          });
      FailureOr<Value> accumulator = getAccumulator(0, resultDims);
      if (failed(accumulator)) {
        return failure();
      }
      acc = *accumulator;
    }
    carried = ContractionOp::create(
        builder, loc, getTensorType(getSizes(segment, produced), elementType),
        segment.operands[0], segment.operands[1], acc,
        builder.getAffineMapArrayAttr(
            {getMap(lhs), getMap(rhs), getMap(produced)}),
        leftTriangle, rightTriangle, inputPrecision);
  }
  return moveIntoResultMap(builder, loc, segment, produced, carried);
}

FailureOr<SmallVector<Value>>
MatmulOp::buildSegments(OpBuilder &builder, ArrayRef<DomainSegment> segments,
                        AccumulatorFn getAccumulator) {
  return buildContraction(builder, *this, segments, static_cast<bool>(getAcc()),
                          getAccumulator, getLeftTriangleAttr(),
                          getRightTriangleAttr(), getInputPrecision());
}

FailureOr<SmallVector<Value>>
ContractionOp::buildSegments(OpBuilder &builder,
                             ArrayRef<DomainSegment> segments,
                             AccumulatorFn getAccumulator) {
  return buildContraction(builder, *this, segments, static_cast<bool>(getAcc()),
                          getAccumulator, getLeftTriangleAttr(),
                          getRightTriangleAttr(), getInputPrecision());
}
