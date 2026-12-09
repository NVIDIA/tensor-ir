// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/TypeUtilities.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/Support/MathExtras.h"

#include "Internal.h"

using namespace mlir;
using namespace mlir::nv_tensor_ir;
using namespace mlir::nv_tensor_ir::stablehlo_to_tensor_ir;

/// Computes the permutation placing `batchDims` first (in their given order)
/// followed by all remaining dimensions in increasing order, along with a
/// mapping from original dimension index to permuted dimension index.
static SmallVector<int64_t>
computeBatchFirstPermutation(int64_t rank, ArrayRef<int64_t> batchDims,
                             SmallVectorImpl<int64_t> &oldToNew) {
  SmallVector<int64_t> permutation = llvm::to_vector(batchDims);
  for (int64_t dim : llvm::seq<int64_t>(0, rank)) {
    if (!llvm::is_contained(batchDims, dim)) {
      permutation.push_back(dim);
    }
  }
  oldToNew.assign(rank, -1);
  for (auto [newDim, oldDim] : llvm::enumerate(permutation)) {
    oldToNew[oldDim] = static_cast<int64_t>(newDim);
  }
  return permutation;
}

namespace {
struct IndexNormalizationPlan {
  bool appendTrailingOne = false;
  SmallVector<int64_t> batchingDims;
  SmallVector<int64_t> otherNonVecDims;
  SmallVector<int64_t> transposePerm;
  SmallVector<int64_t> targetShape;
  SmallVector<int64_t> batchShape;
  SmallVector<int64_t> nonBatchShape;
  SmallVector<int64_t> origNonVecToNormalized;
  int64_t windowCount = 1;
};

struct GatherOpConversion : public OpConversionPattern<stablehlo::GatherOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(stablehlo::GatherOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;
};

struct ScatterOpConversion : public OpConversionPattern<stablehlo::ScatterOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(stablehlo::ScatterOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;
};
} // namespace

static std::optional<IndexNormalizationPlan>
planIndexNormalization(RankedTensorType indicesType, int64_t indexVectorDim,
                       ArrayRef<int64_t> batchingDims) {
  IndexNormalizationPlan plan;
  plan.batchingDims = llvm::to_vector(batchingDims);
  SmallVector<int64_t> shape = llvm::to_vector(indicesType.getShape());
  if (indexVectorDim == static_cast<int64_t>(shape.size())) {
    plan.appendTrailingOne = true;
    shape.push_back(1);
  }
  int64_t rank = shape.size();

  plan.transposePerm = llvm::to_vector(batchingDims);
  for (int64_t dim : llvm::seq<int64_t>(0, rank)) {
    if (dim != indexVectorDim && !llvm::is_contained(batchingDims, dim)) {
      plan.otherNonVecDims.push_back(dim);
      plan.transposePerm.push_back(dim);
    }
  }
  plan.transposePerm.push_back(indexVectorDim);

  SmallVector<int64_t> dimToPos(rank, -1);
  for (int64_t pos = 0; pos < rank - 1; ++pos) {
    dimToPos[plan.transposePerm[pos]] = pos;
  }
  for (int64_t dim : llvm::seq<int64_t>(0, rank)) {
    if (dim != indexVectorDim) {
      plan.origNonVecToNormalized.push_back(dimToPos[dim]);
    }
  }

  for (int64_t dim : batchingDims) {
    plan.batchShape.push_back(shape[dim]);
  }
  bool hasZeroWindow = false;
  for (int64_t dim : plan.otherNonVecDims) {
    int64_t extent = shape[dim];
    plan.nonBatchShape.push_back(extent);
    if (extent == 0) {
      hasZeroWindow = true;
    }
  }
  if (hasZeroWindow) {
    plan.windowCount = 0;
  } else {
    int64_t staticWindowProduct = 1;
    bool hasDynamicWindow = false;
    for (int64_t extent : plan.nonBatchShape) {
      if (ShapedType::isDynamic(extent)) {
        hasDynamicWindow = true;
        continue;
      }
      if (llvm::MulOverflow(staticWindowProduct, extent, staticWindowProduct)) {
        return std::nullopt;
      }
    }
    plan.windowCount =
        hasDynamicWindow ? ShapedType::kDynamic : staticWindowProduct;
  }

  plan.targetShape = llvm::to_vector(plan.batchShape);
  plan.targetShape.push_back(plan.windowCount);
  plan.targetShape.push_back(shape[indexVectorDim]);
  return plan;
}

static Value applyIndexNormalization(ConversionPatternRewriter &rewriter,
                                     Location loc, Value indices,
                                     const IndexNormalizationPlan &plan) {
  Value origIndices = indices;
  if (plan.appendTrailingOne) {
    auto type = cast<RankedTensorType>(indices.getType());
    SmallVector<int64_t> expandedShape = llvm::to_vector(type.getShape());
    expandedShape.push_back(1);
    SmallVector<Value> dynDims = getDynamicDimsFromLike(rewriter, loc, indices);
    indices = maybeReshape(rewriter, loc, indices, expandedShape, dynDims);
  }
  indices = maybeTranspose(rewriter, loc, indices, plan.transposePerm);
  auto transposedType = cast<RankedTensorType>(indices.getType());
  if (transposedType.clone(plan.targetShape) == transposedType) {
    return indices;
  }
  SmallVector<Value> targetDynDims;
  for (auto [i, extent] : llvm::enumerate(plan.batchShape)) {
    if (ShapedType::isDynamic(extent)) {
      Value batchDim =
          DimOp::create(rewriter, loc, origIndices, plan.batchingDims[i]);
      targetDynDims.push_back(batchDim);
    }
  }
  if (ShapedType::isDynamic(plan.windowCount)) {
    int64_t staticFactor = 1;
    Value windowExtent;
    for (int64_t dim : plan.otherNonVecDims) {
      auto origType = cast<RankedTensorType>(origIndices.getType());
      int64_t extent = origType.getDimSize(dim);
      if (!ShapedType::isDynamic(extent)) {
        staticFactor *= extent;
        continue;
      }
      Value dimVal = DimOp::create(rewriter, loc, origIndices, dim);
      if (windowExtent) {
        windowExtent =
            arith::MulIOp::create(rewriter, loc, windowExtent, dimVal);
      } else {
        windowExtent = dimVal;
      }
    }
    if (staticFactor != 1) {
      Value factorVal =
          arith::ConstantIndexOp::create(rewriter, loc, staticFactor);
      windowExtent =
          arith::MulIOp::create(rewriter, loc, windowExtent, factorVal);
    }
    targetDynDims.push_back(windowExtent);
  }
  return maybeReshape(rewriter, loc, indices, plan.targetShape, targetDynDims);
}

/// Reconciles two compatible dimension extents, returning the static extent
/// when either is static, or std::nullopt when both are static and differ.
static std::optional<int64_t> reconcileExtent(int64_t lhs, int64_t rhs) {
  if (ShapedType::isDynamic(lhs)) {
    return rhs;
  }
  if (ShapedType::isDynamic(rhs) || lhs == rhs) {
    return lhs;
  }
  return std::nullopt;
}

/// Refines the leading `batchShape.size()` dimensions of `value` via
/// `nv_tensor_ir.shape_cast` if they differ from `batchShape`.
static Value maybeRefineBatchDims(ConversionPatternRewriter &rewriter,
                                  Location loc, Value value,
                                  ArrayRef<int64_t> batchShape) {
  auto type = cast<RankedTensorType>(value.getType());
  if (type.getShape().take_front(batchShape.size()) == batchShape) {
    return value;
  }
  SmallVector<int64_t> newShape = llvm::to_vector(type.getShape());
  llvm::copy(batchShape, newShape.begin());
  return ShapeCastOp::create(rewriter, loc, type.clone(newShape), value);
}

LogicalResult
GatherOpConversion::matchAndRewrite(stablehlo::GatherOp op, OpAdaptor adaptor,
                                    ConversionPatternRewriter &rewriter) const {
  RankedTensorType resultType =
      getResultType(*getTypeConverter(), op.getType());
  auto operandType = dyn_cast<RankedTensorType>(adaptor.getOperand().getType());
  auto indicesType =
      dyn_cast<RankedTensorType>(adaptor.getStartIndices().getType());
  if (!resultType || !operandType || !indicesType) {
    return rewriter.notifyMatchFailure(op, "unsupported type");
  }
  auto indexType = dyn_cast<IntegerType>(indicesType.getElementType());
  if (!indexType || indexType.getWidth() == 1) {
    return rewriter.notifyMatchFailure(op, "unsupported index type");
  }

  stablehlo::GatherDimensionNumbersAttr numbers = op.getDimensionNumbers();
  ArrayRef<int64_t> startIndexMap = numbers.getStartIndexMap();
  if (startIndexMap.empty()) {
    return rewriter.notifyMatchFailure(
        op, "nv_tensor_ir.gather requires at least one indexed dimension");
  }
  ArrayRef<int64_t> operandBatchingDims = numbers.getOperandBatchingDims();
  ArrayRef<int64_t> indicesBatchingDims = numbers.getStartIndicesBatchingDims();
  ArrayRef<int64_t> sliceSizes = op.getSliceSizes();
  int64_t rank = operandType.getRank();
  int64_t batchDims = operandBatchingDims.size();
  if (batchDims >= rank) {
    return rewriter.notifyMatchFailure(op, "all operand dimensions are batch");
  }

  ArrayRef<int64_t> collapsed = numbers.getCollapsedSliceDims();
  for (int64_t dim : collapsed) {
    if (sliceSizes[dim] != 1) {
      return rewriter.notifyMatchFailure(
          op, "collapsed slice dimensions must have slice size 1");
    }
  }
  for (int64_t dim : operandBatchingDims) {
    int64_t operandExtent = operandType.getDimSize(dim);
    if (sliceSizes[dim] != 1 && (sliceSizes[dim] != 0 || operandExtent != 0)) {
      return rewriter.notifyMatchFailure(
          op, "operand batching dimensions must have slice size 1");
    }
  }

  SmallVector<int64_t> operandOldToNew;
  SmallVector<int64_t> operandPerm =
      computeBatchFirstPermutation(rank, operandBatchingDims, operandOldToNew);
  SmallVector<int64_t> mappedDims;
  mappedDims.reserve(startIndexMap.size());
  for (int64_t dim : startIndexMap) {
    mappedDims.push_back(operandOldToNew[dim]);
  }

  std::optional<IndexNormalizationPlan> indexPlan = planIndexNormalization(
      indicesType, numbers.getIndexVectorDim(), indicesBatchingDims);
  if (!indexPlan) {
    return rewriter.notifyMatchFailure(op, "window count overflows int64_t");
  }
  if (ShapedType::isDynamic(indexPlan->targetShape.back())) {
    return rewriter.notifyMatchFailure(
        op, "dynamic index vector dimension is not supported");
  }

  SmallVector<int64_t> reconciledBatchShape;
  reconciledBatchShape.reserve(batchDims);
  for (int64_t i = 0; i < batchDims; ++i) {
    std::optional<int64_t> batchExt =
        reconcileExtent(operandType.getDimSize(operandBatchingDims[i]),
                        indexPlan->batchShape[i]);
    if (!batchExt) {
      return rewriter.notifyMatchFailure(op, "incompatible batch dimensions");
    }
    reconciledBatchShape.push_back(*batchExt);
  }

  SmallVector<int64_t> gatheredShape = llvm::to_vector(reconciledBatchShape);
  gatheredShape.push_back(indexPlan->windowCount);
  for (int64_t dim : llvm::seq<int64_t>(0, rank)) {
    if (!llvm::is_contained(operandBatchingDims, dim)) {
      gatheredShape.push_back(sliceSizes[dim]);
    }
  }

  SmallVector<int64_t> uncollapsedShape = llvm::to_vector(reconciledBatchShape);
  llvm::append_range(uncollapsedShape, indexPlan->nonBatchShape);
  int64_t indexResultDims = uncollapsedShape.size();
  for (int64_t dim : llvm::seq<int64_t>(0, rank)) {
    if (!llvm::is_contained(operandBatchingDims, dim) &&
        !llvm::is_contained(collapsed, dim)) {
      uncollapsedShape.push_back(sliceSizes[dim]);
    }
  }

  ArrayRef<int64_t> offsetDims = numbers.getOffsetDims();
  int64_t resultRank = uncollapsedShape.size();
  if (resultRank != resultType.getRank() ||
      static_cast<int64_t>(offsetDims.size()) != resultRank - indexResultDims) {
    return rewriter.notifyMatchFailure(op, "unexpected result rank");
  }
  SmallVector<int64_t> resultPerm;
  resultPerm.reserve(resultRank);
  SmallVector<int64_t> finalShape;
  finalShape.reserve(resultRank);
  int64_t nextIndexDim = 0;
  for (int64_t position : llvm::seq<int64_t>(0, resultRank)) {
    auto it = llvm::find(offsetDims, position);
    int64_t srcDim = it != offsetDims.end()
                         ? indexResultDims + (it - offsetDims.begin())
                         : indexPlan->origNonVecToNormalized[nextIndexDim++];
    resultPerm.push_back(srcDim);
    finalShape.push_back(uncollapsedShape[srcDim]);
  }
  if (failed(verifyCompatibleShape(finalShape, resultType.getShape()))) {
    return rewriter.notifyMatchFailure(op, "unexpected result shape");
  }

  Location loc = op.getLoc();
  Value src = maybeTranspose(rewriter, loc, adaptor.getOperand(), operandPerm);
  src = maybeRefineBatchDims(rewriter, loc, src, reconciledBatchShape);
  Value origIndices = adaptor.getStartIndices();
  Value indices =
      applyIndexNormalization(rewriter, loc, origIndices, *indexPlan);
  indices = maybeRefineBatchDims(rewriter, loc, indices, reconciledBatchShape);
  auto gatheredType =
      RankedTensorType::get(gatheredShape, operandType.getElementType());
  Value gathered = GatherOp::create(rewriter, loc, gatheredType, src, indices,
                                    mappedDims, batchDims, GatherMode::Clamp);

  SmallVector<Value> uncollapsedDynDims;
  if (gatheredType.clone(uncollapsedShape) != gatheredType) {
    for (auto [i, extent] : llvm::enumerate(reconciledBatchShape)) {
      if (ShapedType::isDynamic(extent)) {
        Value dim = DimOp::create(rewriter, loc, origIndices,
                                  indexPlan->batchingDims[i]);
        uncollapsedDynDims.push_back(dim);
      }
    }
    for (auto [i, extent] : llvm::enumerate(indexPlan->nonBatchShape)) {
      if (ShapedType::isDynamic(extent)) {
        Value dim = DimOp::create(rewriter, loc, origIndices,
                                  indexPlan->otherNonVecDims[i]);
        uncollapsedDynDims.push_back(dim);
      }
    }
  }
  Value uncollapsed = maybeReshape(rewriter, loc, gathered, uncollapsedShape,
                                   uncollapsedDynDims);
  Value result = maybeTranspose(rewriter, loc, uncollapsed, resultPerm);
  if (result.getType() != resultType) {
    result = ShapeCastOp::create(rewriter, loc, resultType, result);
  }
  rewriter.replaceOp(op, result);
  return success();
}

static std::optional<ScatterCombiner>
getBuiltinScatterCombiner(Region &body, ArrayRef<RankedTensorType> destTypes) {
  Block &block = body.front();
  size_t count = destTypes.size();
  Operation *terminator = block.getTerminator();
  if (block.getNumArguments() != 2 * count ||
      terminator->getNumOperands() != count) {
    return std::nullopt;
  }

  if (llvm::hasNItems(block.without_terminator(), 0)) {
    for (size_t i = 0; i < count; ++i) {
      if (terminator->getOperand(i) != block.getArgument(count + i)) {
        return std::nullopt;
      }
    }
    return ScatterCombiner::Replace;
  }

  if (llvm::any_of(destTypes, [](RankedTensorType type) {
        Type elem = type.getElementType();
        return elem.isInteger(1) || !isSupportedArithmeticElementType(elem);
      })) {
    return std::nullopt;
  }

  if (!llvm::hasNItems(block.without_terminator(), count)) {
    return std::nullopt;
  }

  auto classifyOp = [](Operation *op) -> std::optional<ScatterCombiner> {
    if (isa<stablehlo::AddOp>(op)) {
      return ScatterCombiner::Add;
    }
    if (isa<stablehlo::MulOp>(op)) {
      return ScatterCombiner::Mul;
    }
    if (isa<stablehlo::MinOp>(op)) {
      return ScatterCombiner::Min;
    }
    if (isa<stablehlo::MaxOp>(op)) {
      return ScatterCombiner::Max;
    }
    return std::nullopt;
  };

  std::optional<ScatterCombiner> combiner;
  for (size_t i = 0; i < count; ++i) {
    Operation *defOp = terminator->getOperand(i).getDefiningOp();
    if (!defOp || defOp->getBlock() != &block || defOp->getNumOperands() != 2 ||
        defOp->getNumResults() != 1) {
      return std::nullopt;
    }
    std::optional<ScatterCombiner> kind = classifyOp(defOp);
    if (!kind || (combiner && *combiner != *kind)) {
      return std::nullopt;
    }
    combiner = kind;
    Value oldArg = block.getArgument(i);
    Value newArg = block.getArgument(count + i);
    Value lhs = defOp->getOperand(0);
    Value rhs = defOp->getOperand(1);
    if (!((lhs == oldArg && rhs == newArg) ||
          (lhs == newArg && rhs == oldArg))) {
      return std::nullopt;
    }
  }
  return combiner;
}

LogicalResult ScatterOpConversion::matchAndRewrite(
    stablehlo::ScatterOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  size_t count = adaptor.getInputs().size();
  SmallVector<RankedTensorType> resultTypes;
  resultTypes.reserve(count);
  for (auto [input, update, result] : llvm::zip_equal(
           adaptor.getInputs(), adaptor.getUpdates(), op->getResults())) {
    RankedTensorType resultType =
        getResultType(*getTypeConverter(), result.getType());
    auto destType = dyn_cast<RankedTensorType>(input.getType());
    auto updateType = dyn_cast<RankedTensorType>(update.getType());
    if (!resultType || !destType || !updateType || destType != resultType) {
      return rewriter.notifyMatchFailure(op, "unsupported type");
    }
    resultTypes.push_back(resultType);
  }
  auto indicesType =
      dyn_cast<RankedTensorType>(adaptor.getScatterIndices().getType());
  if (!indicesType) {
    return rewriter.notifyMatchFailure(op, "unsupported indices type");
  }
  auto indexType = dyn_cast<IntegerType>(indicesType.getElementType());
  if (!indexType || indexType.getWidth() == 1) {
    return rewriter.notifyMatchFailure(op, "unsupported index type");
  }

  stablehlo::ScatterDimensionNumbersAttr numbers =
      op.getScatterDimensionNumbers();
  ArrayRef<int64_t> scatterDimsToOperand =
      numbers.getScatterDimsToOperandDims();
  if (scatterDimsToOperand.empty()) {
    return rewriter.notifyMatchFailure(
        op, "nv_tensor_ir.scatter requires at least one indexed dimension");
  }
  ArrayRef<int64_t> inputBatchingDims = numbers.getInputBatchingDims();
  ArrayRef<int64_t> indicesBatchingDims =
      numbers.getScatterIndicesBatchingDims();
  ArrayRef<int64_t> windowDims = numbers.getUpdateWindowDims();
  ArrayRef<int64_t> inserted = numbers.getInsertedWindowDims();
  RankedTensorType destType = resultTypes.front();
  int64_t destRank = destType.getRank();
  int64_t batchDims = inputBatchingDims.size();
  if (batchDims >= destRank) {
    return rewriter.notifyMatchFailure(op,
                                       "all destination dimensions are batch");
  }
  if (static_cast<int64_t>(windowDims.size() + inserted.size()) + batchDims !=
      destRank) {
    return rewriter.notifyMatchFailure(op, "unexpected window rank");
  }

  SmallVector<int64_t> destOldToNew;
  SmallVector<int64_t> destPerm =
      computeBatchFirstPermutation(destRank, inputBatchingDims, destOldToNew);
  SmallVector<int64_t> mappedDims;
  mappedDims.reserve(scatterDimsToOperand.size());
  for (int64_t dim : scatterDimsToOperand) {
    mappedDims.push_back(destOldToNew[dim]);
  }

  std::optional<IndexNormalizationPlan> indexPlan = planIndexNormalization(
      indicesType, numbers.getIndexVectorDim(), indicesBatchingDims);
  if (!indexPlan) {
    return rewriter.notifyMatchFailure(op, "window count overflows int64_t");
  }
  if (ShapedType::isDynamic(indexPlan->targetShape.back())) {
    return rewriter.notifyMatchFailure(
        op, "dynamic index vector dimension is not supported");
  }

  auto updateType =
      cast<RankedTensorType>(adaptor.getUpdates().front().getType());
  SmallVector<int64_t> nonWindowUpdateDims;
  for (int64_t pos : llvm::seq<int64_t>(0, updateType.getRank())) {
    if (!llvm::is_contained(windowDims, pos)) {
      nonWindowUpdateDims.push_back(pos);
    }
  }
  if (nonWindowUpdateDims.size() != indexPlan->origNonVecToNormalized.size()) {
    return rewriter.notifyMatchFailure(
        op, "updates and indices disagree on scatter dimensions");
  }
  SmallVector<int64_t> updatePerm(nonWindowUpdateDims.size(), -1);
  for (auto [origPos, normPos] :
       llvm::enumerate(indexPlan->origNonVecToNormalized)) {
    updatePerm[normPos] = nonWindowUpdateDims[origPos];
  }
  llvm::append_range(updatePerm, windowDims);

  SmallVector<int64_t> reconciledBatchShape;
  reconciledBatchShape.reserve(batchDims);
  for (int64_t i = 0; i < batchDims; ++i) {
    std::optional<int64_t> batchExt = indexPlan->batchShape[i];
    for (RankedTensorType resType : resultTypes) {
      batchExt =
          reconcileExtent(*batchExt, resType.getDimSize(inputBatchingDims[i]));
      if (!batchExt) {
        return rewriter.notifyMatchFailure(op, "incompatible batch dimensions");
      }
    }
    for (Value upd : adaptor.getUpdates()) {
      auto updType = cast<RankedTensorType>(upd.getType());
      batchExt = reconcileExtent(*batchExt, updType.getDimSize(updatePerm[i]));
      if (!batchExt) {
        return rewriter.notifyMatchFailure(op, "incompatible batch dimensions");
      }
    }
    reconciledBatchShape.push_back(*batchExt);
  }

  SmallVector<int64_t> updatesShape = llvm::to_vector(reconciledBatchShape);
  updatesShape.push_back(indexPlan->windowCount);
  SmallVector<int64_t> windowUpdateDimIndices;
  size_t nextWindow = 0;
  for (int64_t dim : llvm::seq<int64_t>(0, destRank)) {
    if (llvm::is_contained(inputBatchingDims, dim)) {
      continue;
    }
    if (llvm::is_contained(inserted, dim)) {
      updatesShape.push_back(1);
      windowUpdateDimIndices.push_back(-1);
    } else {
      int64_t updDim = windowDims[nextWindow++];
      updatesShape.push_back(updateType.getDimSize(updDim));
      windowUpdateDimIndices.push_back(updDim);
    }
  }

  std::optional<ScatterCombiner> builtin =
      getBuiltinScatterCombiner(op.getUpdateComputation(), resultTypes);
  ScatterCombiner combiner = builtin ? *builtin : ScatterCombiner::Custom;
  if (combiner == ScatterCombiner::Custom &&
      !canTranslateScalarBody(op.getUpdateComputation().front(), resultTypes)) {
    return rewriter.notifyMatchFailure(
        op, "the scatter update computation has no TensorIR equivalent");
  }

  Location loc = op.getLoc();
  SmallVector<Value> dests;
  SmallVector<Type> transposedDestTypes;
  SmallVector<RankedTensorType> transposedDestRankedTypes;
  dests.reserve(count);
  transposedDestTypes.reserve(count);
  transposedDestRankedTypes.reserve(count);
  for (Value dest : adaptor.getInputs()) {
    Value transposed = maybeTranspose(rewriter, loc, dest, destPerm);
    transposed =
        maybeRefineBatchDims(rewriter, loc, transposed, reconciledBatchShape);
    dests.push_back(transposed);
    auto transposedType = cast<RankedTensorType>(transposed.getType());
    transposedDestTypes.push_back(transposedType);
    transposedDestRankedTypes.push_back(transposedType);
  }

  Value indices = applyIndexNormalization(
      rewriter, loc, adaptor.getScatterIndices(), *indexPlan);
  indices = maybeRefineBatchDims(rewriter, loc, indices, reconciledBatchShape);

  SmallVector<Value> updates;
  updates.reserve(count);
  for (Value update : adaptor.getUpdates()) {
    Value transposed = maybeTranspose(rewriter, loc, update, updatePerm);
    transposed =
        maybeRefineBatchDims(rewriter, loc, transposed, reconciledBatchShape);
    auto transposedType = cast<RankedTensorType>(transposed.getType());
    SmallVector<Value> updateDynDims;
    if (transposedType.clone(updatesShape) != transposedType) {
      // Batch dims and window count match normalized `indices` dims [0..B].
      for (int64_t d = 0; d <= batchDims; ++d) {
        if (ShapedType::isDynamic(updatesShape[d])) {
          Value dim = DimOp::create(rewriter, loc, indices, d);
          updateDynDims.push_back(dim);
        }
      }
      for (auto [i, updDim] : llvm::enumerate(windowUpdateDimIndices)) {
        if (updDim >= 0 &&
            ShapedType::isDynamic(updatesShape[batchDims + 1 + i])) {
          Value dim = DimOp::create(rewriter, loc, update, updDim);
          updateDynDims.push_back(dim);
        }
      }
    }
    Value reshaped =
        maybeReshape(rewriter, loc, transposed, updatesShape, updateDynDims);
    updates.push_back(reshaped);
  }

  // `ScatterMode::Skip` skips an entire update window if any part of it lies
  // out of bounds, matching XLA's scatter semantics (`HloEvaluator`, GPU/CPU
  // scatter emitters, and `ScatterExpander`; see `Passes.td`).
  auto scatter =
      ScatterOp::create(rewriter, loc, TypeRange(transposedDestTypes), dests,
                        indices, updates, mappedDims, batchDims, combiner,
                        ScatterMode::Skip, op.getUniqueIndices());
  if (combiner == ScatterCombiner::Custom) {
    translateScalarBody(op.getUpdateComputation().front(), scatter.getBody(),
                        transposedDestRankedTypes, loc, rewriter);
    rewriter.setInsertionPointAfter(scatter);
  }

  SmallVector<Value> finalResults;
  finalResults.reserve(count);
  for (auto [res, origResultType] :
       llvm::zip_equal(scatter.getResults(), resultTypes)) {
    Value restored = maybeTranspose(rewriter, loc, res, destOldToNew);
    if (restored.getType() != origResultType) {
      restored = ShapeCastOp::create(rewriter, loc, origResultType, restored);
    }
    finalResults.push_back(restored);
  }
  rewriter.replaceOp(op, finalResults);
  return success();
}

void stablehlo_to_tensor_ir::populateGatherScatterPatterns(
    const TypeConverter &typeConverter, RewritePatternSet &patterns) {
  patterns.add<GatherOpConversion, ScatterOpConversion>(typeConverter,
                                                        patterns.getContext());
}
