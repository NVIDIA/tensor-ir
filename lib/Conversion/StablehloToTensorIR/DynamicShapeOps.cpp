// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Matchers.h"

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"

#include "Internal.h"

using namespace mlir;
using namespace mlir::nv_tensor_ir;
using namespace mlir::nv_tensor_ir::stablehlo_to_tensor_ir;

Value stablehlo_to_tensor_ir::getDimExtentAsIndex(OpBuilder &builder,
                                                  Location loc, Value tensor,
                                                  int64_t dim) {
  auto type = cast<RankedTensorType>(tensor.getType());
  if (!type.isDynamicDim(dim)) {
    return arith::ConstantIndexOp::create(builder, loc, type.getDimSize(dim));
  }
  return DimOp::create(builder, loc, tensor, dim);
}

SmallVector<Value>
stablehlo_to_tensor_ir::getDynamicDimsFromLike(OpBuilder &builder, Location loc,
                                               Value likeTensor) {
  SmallVector<Value> dims;
  auto type = cast<RankedTensorType>(likeTensor.getType());
  for (int64_t dim : llvm::seq<int64_t>(0, type.getRank())) {
    if (type.isDynamicDim(dim)) {
      Value extent = DimOp::create(builder, loc, likeTensor, dim);
      dims.push_back(extent);
    }
  }
  return dims;
}

/// Converts a scalar `index` or signless integer SSA value to a single-element
/// integer tensor of `targetType` via `nv_tensor_ir.from_index`.
static Value indexToSingleElementTensor(OpBuilder &builder, Location loc,
                                        Value scalarVal,
                                        RankedTensorType targetType) {
  Value asIndex = scalarVal;
  if (!asIndex.getType().isIndex()) {
    auto elemType = cast<IntegerType>(targetType.getElementType());
    if (elemType.isUnsigned()) {
      asIndex = arith::IndexCastUIOp::create(builder, loc,
                                             builder.getIndexType(), scalarVal);
    } else {
      asIndex = arith::IndexCastOp::create(builder, loc, builder.getIndexType(),
                                           scalarVal);
    }
  }
  return FromIndexOp::create(builder, loc, targetType, asIndex);
}

/// Converts a scalar `index` or signless integer value to `index`.
static Value scalarToIndex(OpBuilder &builder, Location loc, Value value) {
  if (value.getType().isIndex()) {
    return value;
  }
  if (auto intType = dyn_cast<IntegerType>(value.getType())) {
    if (intType.isSignless()) {
      return arith::IndexCastOp::create(builder, loc, builder.getIndexType(),
                                        value);
    }
  }
  return nullptr;
}

/// Recognizes single-element tensors produced by `nv_tensor_ir.from_index`
/// when round-tripping back to `index` is lossless: 64-bit integer element
/// types, or a 32-bit `nv_tensor_ir.dim` extent originating from
/// `stablehlo.get_dimension_size`.
static Value matchIndexFromScalarTensor(Value value) {
  auto fromIndex = value.getDefiningOp<FromIndexOp>();
  if (!fromIndex) {
    return Value();
  }
  auto elemType =
      cast<IntegerType>(fromIndex.getResult().getType().getElementType());
  if (elemType.getWidth() >= 64) {
    return fromIndex.getInput();
  }
  if (elemType.getWidth() >= 32 &&
      fromIndex.getInput().getDefiningOp<DimOp>()) {
    return fromIndex.getInput();
  }
  return Value();
}

/// Decodes a constant integer shape element as a signed 64-bit index extent,
/// using zero-extension for `i1` and unsigned integer types and rejecting
/// values that cannot be represented in `int64_t`.
static std::optional<int64_t> extractConstantIndexValue(Type elemType,
                                                        const APInt &val) {
  auto intType = dyn_cast<IntegerType>(elemType);
  if (!intType) {
    return std::nullopt;
  }
  if (intType.isUnsigned() || intType.getWidth() == 1) {
    if (val.getActiveBits() > 63) {
      return std::nullopt;
    }
    return static_cast<int64_t>(val.getZExtValue());
  }
  if (val.getSignificantBits() > 64) {
    return std::nullopt;
  }
  return val.getSExtValue();
}

/// Emits the scalar `index` `arith` op corresponding to an elementwise integer
/// tensor binary op (`AddOp`, `SubOp`, `MulOp`, `DivOp`, `MaxOp`, `MinOp`, or
/// their `stablehlo` equivalents), or returns null if unsupported.
static Value emitIndexBinaryOp(OpBuilder &builder, Location loc, Operation *op,
                               Value lhs, Value rhs, Type elemType) {
  bool isUnsigned = elemType.isUnsignedInteger();
  if (isa<AddOp, stablehlo::AddOp>(op)) {
    return arith::AddIOp::create(builder, loc, lhs, rhs);
  }
  if (isa<SubOp, stablehlo::SubtractOp>(op)) {
    return arith::SubIOp::create(builder, loc, lhs, rhs);
  }
  if (isa<MulOp, stablehlo::MulOp>(op)) {
    return arith::MulIOp::create(builder, loc, lhs, rhs);
  }
  if (isa<DivOp, stablehlo::DivOp>(op)) {
    if (isUnsigned) {
      return arith::DivUIOp::create(builder, loc, lhs, rhs);
    }
    return arith::DivSIOp::create(builder, loc, lhs, rhs);
  }
  if (isa<MaxOp, stablehlo::MaxOp>(op)) {
    if (isUnsigned) {
      return arith::MaxUIOp::create(builder, loc, lhs, rhs);
    }
    return arith::MaxSIOp::create(builder, loc, lhs, rhs);
  }
  if (isa<MinOp, stablehlo::MinOp>(op)) {
    if (isUnsigned) {
      return arith::MinUIOp::create(builder, loc, lhs, rhs);
    }
    return arith::MinSIOp::create(builder, loc, lhs, rhs);
  }
  return nullptr;
}

/// Returns true only when converting an integer element from `srcType` to
/// `dstType` is guaranteed to preserve the integer value (no truncation, no
/// collapse to i1, and no signed/unsigned reinterpretation at equal width).
static bool isValuePreservingIntConvert(Type srcType, Type dstType) {
  auto srcInt = dyn_cast<IntegerType>(srcType);
  auto dstInt = dyn_cast<IntegerType>(dstType);
  if (!srcInt || !dstInt) {
    return false;
  }
  unsigned srcWidth = srcInt.getWidth();
  unsigned dstWidth = dstInt.getWidth();
  if (dstWidth == 1) {
    return srcWidth == 1;
  }
  if (srcWidth == 1) {
    return true;
  }
  if (dstWidth < srcWidth) {
    return false;
  }
  bool srcUnsigned = srcInt.isUnsigned();
  bool dstUnsigned = dstInt.isUnsigned();
  return srcUnsigned == dstUnsigned || dstWidth > srcWidth;
}

static constexpr unsigned kMaxShapeTraceDepth = 32;
static constexpr unsigned kMaxShapeTraceSteps = 256;

namespace {
struct ShapeTraceState {
  DenseMap<std::pair<Value, int64_t>, Value> memo;
  unsigned stepsRemaining = kMaxShapeTraceSteps;
};
} // namespace

static Value traceElementToIndex(OpBuilder &builder, Location loc,
                                 Value tensorVal, int64_t dimIndex,
                                 unsigned depth, ShapeTraceState &state);

/// Traces a single-element (rank-0 or all-ones) tensor expression to an `index`
/// SSA value, or returns null if the producer cannot be traced symbolically.
static Value traceSingleElementToIndex(OpBuilder &builder, Location loc,
                                       Value tensorVal, unsigned depth,
                                       ShapeTraceState &state) {
  if (depth > kMaxShapeTraceDepth || state.stepsRemaining == 0) {
    return nullptr;
  }
  auto key = std::make_pair(tensorVal, int64_t{-1});
  if (auto it = state.memo.find(key); it != state.memo.end()) {
    return it->second;
  }
  --state.stepsRemaining;

  auto cacheAndReturn = [&](Value result) -> Value {
    state.memo[key] = result;
    return result;
  };

  if (Value idx = matchIndexFromScalarTensor(tensorVal)) {
    return cacheAndReturn(idx);
  }
  Attribute attr;
  if (matchPattern(tensorVal, m_Constant(&attr))) {
    if (auto dense = dyn_cast<DenseIntElementsAttr>(attr)) {
      if (dense.getNumElements() == 1) {
        APInt val = *dense.getValues<APInt>().begin();
        if (std::optional<int64_t> extent =
                extractConstantIndexValue(dense.getElementType(), val)) {
          Value cst = arith::ConstantIndexOp::create(builder, loc, *extent);
          return cacheAndReturn(cst);
        }
      }
    }
  }
  Operation *def = tensorVal.getDefiningOp();
  if (!def) {
    return cacheAndReturn(nullptr);
  }
  if (auto getDim = dyn_cast<stablehlo::GetDimensionSizeOp>(def)) {
    Value ext = getDimExtentAsIndex(builder, loc, getDim.getOperand(),
                                    getDim.getDimension());
    return cacheAndReturn(ext);
  }
  if (auto fromElems = dyn_cast<tensor::FromElementsOp>(def)) {
    if (fromElems.getElements().size() == 1) {
      Value idx = scalarToIndex(builder, loc, fromElems.getElements()[0]);
      return cacheAndReturn(idx);
    }
    return cacheAndReturn(nullptr);
  }
  if (auto reshape = dyn_cast<ReshapeOp>(def)) {
    return cacheAndReturn(traceSingleElementToIndex(
        builder, loc, reshape.getInput(), depth + 1, state));
  }
  if (auto reshape = dyn_cast<stablehlo::ReshapeOp>(def)) {
    return cacheAndReturn(traceSingleElementToIndex(
        builder, loc, reshape.getOperand(), depth + 1, state));
  }
  if (auto convert = dyn_cast<ConvertOp>(def)) {
    if (isValuePreservingIntConvert(
            convert.getInput().getType().getElementType(),
            convert.getOutput().getType().getElementType())) {
      return cacheAndReturn(traceSingleElementToIndex(
          builder, loc, convert.getInput(), depth + 1, state));
    }
    return cacheAndReturn(nullptr);
  }
  if (auto convert = dyn_cast<stablehlo::ConvertOp>(def)) {
    if (isValuePreservingIntConvert(
            convert.getOperand().getType().getElementType(),
            convert.getType().getElementType())) {
      return cacheAndReturn(traceSingleElementToIndex(
          builder, loc, convert.getOperand(), depth + 1, state));
    }
    return cacheAndReturn(nullptr);
  }
  if (auto slice = dyn_cast<SliceOp>(def)) {
    if (!slice.hasDynamicStarts() &&
        slice.getInput().getType().getRank() == 1) {
      return cacheAndReturn(traceElementToIndex(builder, loc, slice.getInput(),
                                                slice.getStarts()[0], depth + 1,
                                                state));
    }
    return cacheAndReturn(nullptr);
  }
  if (auto slice = dyn_cast<stablehlo::SliceOp>(def)) {
    if (slice.getOperand().getType().getRank() == 1) {
      return cacheAndReturn(
          traceElementToIndex(builder, loc, slice.getOperand(),
                              slice.getStartIndices()[0], depth + 1, state));
    }
    return cacheAndReturn(nullptr);
  }
  if (isa<AddOp, SubOp, MulOp, DivOp, MaxOp, MinOp, stablehlo::AddOp,
          stablehlo::SubtractOp, stablehlo::MulOp, stablehlo::DivOp,
          stablehlo::MaxOp, stablehlo::MinOp>(def)) {
    Value lhs = traceSingleElementToIndex(builder, loc, def->getOperand(0),
                                          depth + 1, state);
    if (!lhs) {
      return cacheAndReturn(nullptr);
    }
    Value rhs = traceSingleElementToIndex(builder, loc, def->getOperand(1),
                                          depth + 1, state);
    if (!rhs) {
      return cacheAndReturn(nullptr);
    }
    Type elemType =
        cast<RankedTensorType>(def->getOperand(0).getType()).getElementType();
    Value res = emitIndexBinaryOp(builder, loc, def, lhs, rhs, elemType);
    return cacheAndReturn(res);
  }
  return cacheAndReturn(nullptr);
}

/// Traces element `dimIndex` of a 1D static-shape tensor expression to an
/// `index` SSA value, or returns null if the producer cannot be traced.
static Value traceElementToIndex(OpBuilder &builder, Location loc,
                                 Value tensorVal, int64_t dimIndex,
                                 unsigned depth, ShapeTraceState &state) {
  if (depth > kMaxShapeTraceDepth || state.stepsRemaining == 0) {
    return nullptr;
  }
  auto type = dyn_cast<RankedTensorType>(tensorVal.getType());
  if (!type || type.getRank() != 1 || !type.hasStaticShape() || dimIndex < 0 ||
      dimIndex >= type.getDimSize(0)) {
    return nullptr;
  }
  auto key = std::make_pair(tensorVal, dimIndex);
  if (auto it = state.memo.find(key); it != state.memo.end()) {
    return it->second;
  }
  --state.stepsRemaining;

  auto cacheAndReturn = [&](Value result) -> Value {
    state.memo[key] = result;
    return result;
  };

  if (type.getDimSize(0) == 1) {
    if (Value single = traceSingleElementToIndex(builder, loc, tensorVal,
                                                 depth + 1, state)) {
      return cacheAndReturn(single);
    }
  }
  Attribute attr;
  if (matchPattern(tensorVal, m_Constant(&attr))) {
    if (auto dense = dyn_cast<DenseIntElementsAttr>(attr)) {
      APInt val = dense.getValues<APInt>()[static_cast<uint64_t>(dimIndex)];
      if (std::optional<int64_t> extent =
              extractConstantIndexValue(dense.getElementType(), val)) {
        Value cst = arith::ConstantIndexOp::create(builder, loc, *extent);
        return cacheAndReturn(cst);
      }
    }
  }
  Operation *def = tensorVal.getDefiningOp();
  if (!def) {
    return cacheAndReturn(nullptr);
  }
  if (auto fromElems = dyn_cast<tensor::FromElementsOp>(def)) {
    Value idx = scalarToIndex(builder, loc, fromElems.getElements()[dimIndex]);
    return cacheAndReturn(idx);
  }
  if (isa<ConcatenateOp, stablehlo::ConcatenateOp>(def)) {
    int64_t offset = dimIndex;
    for (Value input : def->getOperands()) {
      auto inputType = dyn_cast<RankedTensorType>(input.getType());
      if (!inputType || inputType.getRank() != 1 ||
          !inputType.hasStaticShape()) {
        return cacheAndReturn(nullptr);
      }
      int64_t len = inputType.getDimSize(0);
      if (offset < len) {
        return cacheAndReturn(
            traceElementToIndex(builder, loc, input, offset, depth + 1, state));
      }
      offset -= len;
    }
    return cacheAndReturn(nullptr);
  }
  if (auto slice = dyn_cast<SliceOp>(def)) {
    if (!slice.hasDynamicStarts() &&
        slice.getInput().getType().getRank() == 1) {
      int64_t srcIdx = slice.getStarts()[0] + dimIndex * slice.getStrides()[0];
      return cacheAndReturn(traceElementToIndex(builder, loc, slice.getInput(),
                                                srcIdx, depth + 1, state));
    }
    return cacheAndReturn(nullptr);
  }
  if (auto slice = dyn_cast<stablehlo::SliceOp>(def)) {
    if (slice.getOperand().getType().getRank() == 1) {
      int64_t srcIdx =
          slice.getStartIndices()[0] + dimIndex * slice.getStrides()[0];
      return cacheAndReturn(traceElementToIndex(
          builder, loc, slice.getOperand(), srcIdx, depth + 1, state));
    }
    return cacheAndReturn(nullptr);
  }
  if (auto bcast = dyn_cast<BroadcastOp>(def)) {
    return cacheAndReturn(traceSingleElementToIndex(
        builder, loc, bcast.getInput(), depth + 1, state));
  }
  if (auto bcast = dyn_cast<stablehlo::BroadcastInDimOp>(def)) {
    auto inType = bcast.getOperand().getType();
    if (inType.getRank() == 0 ||
        (inType.getRank() == 1 && inType.getDimSize(0) == 1)) {
      return cacheAndReturn(traceSingleElementToIndex(
          builder, loc, bcast.getOperand(), depth + 1, state));
    }
    return cacheAndReturn(nullptr);
  }
  if (auto convert = dyn_cast<ConvertOp>(def)) {
    if (isValuePreservingIntConvert(
            convert.getInput().getType().getElementType(),
            convert.getOutput().getType().getElementType())) {
      return cacheAndReturn(traceElementToIndex(
          builder, loc, convert.getInput(), dimIndex, depth + 1, state));
    }
    return cacheAndReturn(nullptr);
  }
  if (auto convert = dyn_cast<stablehlo::ConvertOp>(def)) {
    if (isValuePreservingIntConvert(
            convert.getOperand().getType().getElementType(),
            convert.getType().getElementType())) {
      return cacheAndReturn(traceElementToIndex(
          builder, loc, convert.getOperand(), dimIndex, depth + 1, state));
    }
    return cacheAndReturn(nullptr);
  }
  if (isa<AddOp, SubOp, MulOp, DivOp, MaxOp, MinOp, stablehlo::AddOp,
          stablehlo::SubtractOp, stablehlo::MulOp, stablehlo::DivOp,
          stablehlo::MaxOp, stablehlo::MinOp>(def)) {
    Value lhs = traceElementToIndex(builder, loc, def->getOperand(0), dimIndex,
                                    depth + 1, state);
    if (!lhs) {
      return cacheAndReturn(nullptr);
    }
    Value rhs = traceElementToIndex(builder, loc, def->getOperand(1), dimIndex,
                                    depth + 1, state);
    if (!rhs) {
      return cacheAndReturn(nullptr);
    }
    Type elemType =
        cast<RankedTensorType>(def->getOperand(0).getType()).getElementType();
    Value res = emitIndexBinaryOp(builder, loc, def, lhs, rhs, elemType);
    return cacheAndReturn(res);
  }
  return cacheAndReturn(nullptr);
}

Value stablehlo_to_tensor_ir::extractShapeElementAsIndex(OpBuilder &builder,
                                                         Location loc,
                                                         Value shapeTensor,
                                                         int64_t dimIndex) {
  ShapeTraceState state;
  if (Value traced = traceElementToIndex(builder, loc, shapeTensor, dimIndex,
                                         /*depth=*/0, state)) {
    return traced;
  }
  // Fallback for opaque integer shape tensors (e.g. graph arguments): slice
  // the single element and convert via nv_tensor_ir.to_index.
  auto shapeType = dyn_cast<RankedTensorType>(shapeTensor.getType());
  if (!shapeType || shapeType.getRank() != 1 || !shapeType.hasStaticShape()) {
    return nullptr;
  }
  auto intType = dyn_cast<IntegerType>(shapeType.getElementType());
  if (!intType || intType.isSignless() || intType.getWidth() == 1) {
    return nullptr;
  }
  Value elem = shapeTensor;
  if (shapeType.getDimSize(0) != 1) {
    auto sliceType = RankedTensorType::get({1}, intType);
    elem = SliceOp::create(
        builder, loc, sliceType, shapeTensor, ArrayRef<int64_t>{dimIndex},
        ArrayRef<int64_t>{dimIndex + 1}, ArrayRef<int64_t>{1});
  }
  return ToIndexOp::create(builder, loc, elem);
}

std::optional<SmallVector<Value>>
stablehlo_to_tensor_ir::extractDynamicDimsForType(OpBuilder &builder,
                                                  Location loc,
                                                  Value shapeTensor,
                                                  RankedTensorType resultType) {
  auto shapeType = dyn_cast<RankedTensorType>(shapeTensor.getType());
  if (!shapeType || shapeType.getRank() != 1 || !shapeType.hasStaticShape() ||
      shapeType.getDimSize(0) != resultType.getRank()) {
    return std::nullopt;
  }
  SmallVector<Value> dynamicDims;
  for (int64_t dim : llvm::seq<int64_t>(0, resultType.getRank())) {
    if (!resultType.isDynamicDim(dim)) {
      continue;
    }
    Value extent = extractShapeElementAsIndex(builder, loc, shapeTensor, dim);
    if (!extent) {
      return std::nullopt;
    }
    dynamicDims.push_back(extent);
  }
  return dynamicDims;
}

std::optional<SmallVector<OpFoldResult>>
stablehlo_to_tensor_ir::extractMixedSizesForType(OpBuilder &builder,
                                                 Location loc,
                                                 Value shapeTensor,
                                                 RankedTensorType resultType) {
  auto shapeType = dyn_cast<RankedTensorType>(shapeTensor.getType());
  if (!shapeType || shapeType.getRank() != 1 || !shapeType.hasStaticShape() ||
      shapeType.getDimSize(0) != resultType.getRank()) {
    return std::nullopt;
  }
  SmallVector<OpFoldResult> sizes;
  sizes.reserve(resultType.getRank());
  for (int64_t dim : llvm::seq<int64_t>(0, resultType.getRank())) {
    if (!resultType.isDynamicDim(dim)) {
      sizes.push_back(builder.getIndexAttr(resultType.getDimSize(dim)));
      continue;
    }
    Value extent = extractShapeElementAsIndex(builder, loc, shapeTensor, dim);
    if (!extent) {
      return std::nullopt;
    }
    sizes.push_back(extent);
  }
  return sizes;
}

namespace {
struct TensorDimOpConversion : public OpConversionPattern<tensor::DimOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(tensor::DimOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;
};

struct TensorFromElementsOpConversion
    : public OpConversionPattern<tensor::FromElementsOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(tensor::FromElementsOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;
};

struct TensorExtractOpConversion
    : public OpConversionPattern<tensor::ExtractOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(tensor::ExtractOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;
};

struct GetDimensionSizeOpConversion
    : public OpConversionPattern<stablehlo::GetDimensionSizeOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(stablehlo::GetDimensionSizeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;
};

struct DynamicReshapeOpConversion
    : public OpConversionPattern<stablehlo::DynamicReshapeOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(stablehlo::DynamicReshapeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;
};

struct DynamicIotaOpConversion
    : public OpConversionPattern<stablehlo::DynamicIotaOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(stablehlo::DynamicIotaOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;
};

struct DynamicBroadcastInDimOpConversion
    : public OpConversionPattern<stablehlo::DynamicBroadcastInDimOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(stablehlo::DynamicBroadcastInDimOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;
};
} // namespace

LogicalResult TensorDimOpConversion::matchAndRewrite(
    tensor::DimOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  std::optional<int64_t> dim = getConstantIntValue(op.getIndex());
  auto sourceType = dyn_cast<RankedTensorType>(adaptor.getSource().getType());
  if (!dim || !sourceType || *dim < 0 || *dim >= sourceType.getRank()) {
    return rewriter.notifyMatchFailure(op, "expected constant in-range dim");
  }
  rewriter.replaceOpWithNewOp<DimOp>(op, adaptor.getSource(), *dim);
  return success();
}

LogicalResult TensorFromElementsOpConversion::matchAndRewrite(
    tensor::FromElementsOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  RankedTensorType resultType =
      getResultType(*getTypeConverter(), op.getType());
  if (!resultType || resultType.getRank() != 1 ||
      !resultType.hasStaticShape()) {
    return rewriter.notifyMatchFailure(
        op, "only 1D static-shape tensor.from_elements is supported");
  }
  auto elemType = dyn_cast<IntegerType>(resultType.getElementType());
  if (!elemType || elemType.getWidth() == 1 || elemType.isUnsigned()) {
    return rewriter.notifyMatchFailure(
        op, "expected signed integer or index elements");
  }
  for (Value elem : adaptor.getElements()) {
    if (!elem.getType().isIndex() &&
        !(isa<IntegerType>(elem.getType()) &&
          cast<IntegerType>(elem.getType()).isSignless())) {
      return rewriter.notifyMatchFailure(op, "unsupported element type");
    }
  }

  Location loc = op.getLoc();
  SmallVector<Value> parts;
  parts.reserve(adaptor.getElements().size());
  auto oneElemType = RankedTensorType::get({1}, elemType);
  for (Value elem : adaptor.getElements()) {
    if (std::optional<int64_t> cst = getConstantIntValue(elem)) {
      auto attr = IntegerAttr::get(
          elemType, APInt(elemType.getWidth(), *cst, /*isSigned=*/true));
      Value cstOp = ConstantOp::create(
          rewriter, loc,
          cast<TypedAttr>(DenseElementsAttr::get(oneElemType, attr)));
      parts.push_back(cstOp);
      continue;
    }
    Value elemTensor =
        indexToSingleElementTensor(rewriter, loc, elem, oneElemType);
    parts.push_back(elemTensor);
  }
  if (parts.empty()) {
    Value empty = ConstantOp::create(
        rewriter, loc,
        cast<TypedAttr>(DenseElementsAttr::get(resultType, ArrayRef<APInt>{})));
    rewriter.replaceOp(op, empty);
    return success();
  }
  if (parts.size() == 1) {
    rewriter.replaceOp(op, parts.front());
    return success();
  }
  rewriter.replaceOpWithNewOp<ConcatenateOp>(op, resultType, parts,
                                             /*dimension=*/0);
  return success();
}

LogicalResult TensorExtractOpConversion::matchAndRewrite(
    tensor::ExtractOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  if (op.getIndices().size() != 1) {
    return rewriter.notifyMatchFailure(op,
                                       "only 1D tensor.extract is supported");
  }
  std::optional<int64_t> idx = getConstantIntValue(op.getIndices().front());
  if (!idx) {
    return rewriter.notifyMatchFailure(op, "expected constant extract index");
  }
  Value extracted = extractShapeElementAsIndex(rewriter, op.getLoc(),
                                               adaptor.getTensor(), *idx);
  if (!extracted) {
    return rewriter.notifyMatchFailure(op, "failed to extract shape element");
  }
  if (op.getType().isIndex()) {
    rewriter.replaceOp(op, extracted);
    return success();
  }
  auto intType = dyn_cast<IntegerType>(op.getType());
  if (!intType || !intType.isSignless()) {
    return rewriter.notifyMatchFailure(op, "unsupported extract result type");
  }
  rewriter.replaceOpWithNewOp<arith::IndexCastOp>(op, intType, extracted);
  return success();
}

LogicalResult GetDimensionSizeOpConversion::matchAndRewrite(
    stablehlo::GetDimensionSizeOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  RankedTensorType resultType =
      getResultType(*getTypeConverter(), op.getType());
  auto operandType = dyn_cast<RankedTensorType>(adaptor.getOperand().getType());
  if (!resultType || !operandType) {
    return rewriter.notifyMatchFailure(op, "unsupported type");
  }
  int64_t dim = op.getDimension();
  auto elemType = cast<IntegerType>(resultType.getElementType());
  Location loc = op.getLoc();
  if (!operandType.isDynamicDim(dim)) {
    int64_t dimSize = operandType.getDimSize(dim);
    if (!llvm::isIntN(elemType.getWidth(), dimSize)) {
      return rewriter.notifyMatchFailure(
          op, "static dimension size overflows result integer type");
    }
    auto attr = IntegerAttr::get(
        elemType, APInt(elemType.getWidth(), dimSize, /*isSigned=*/true));
    rewriter.replaceOpWithNewOp<ConstantOp>(
        op, cast<TypedAttr>(DenseElementsAttr::get(resultType, attr)));
    return success();
  }
  Value dimIndex = DimOp::create(rewriter, loc, adaptor.getOperand(), dim);
  Value scalarTensor =
      indexToSingleElementTensor(rewriter, loc, dimIndex, resultType);
  rewriter.replaceOp(op, scalarTensor);
  return success();
}

LogicalResult DynamicReshapeOpConversion::matchAndRewrite(
    stablehlo::DynamicReshapeOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  RankedTensorType resultType =
      getResultType(*getTypeConverter(), op.getType());
  if (!resultType) {
    return rewriter.notifyMatchFailure(op, "unsupported result type");
  }
  std::optional<SmallVector<Value>> dynamicDims = extractDynamicDimsForType(
      rewriter, op.getLoc(), adaptor.getOutputShape(), resultType);
  if (!dynamicDims) {
    return rewriter.notifyMatchFailure(
        op, "failed to extract dynamic extents from output_shape");
  }
  // Only elide the reshape when both types are identical and fully static:
  // two dynamic tensors of the same MLIR type (e.g. tensor<?x?xf32>) can have
  // different runtime shapes (e.g. 2x3 reshaped to 3x2).
  if (adaptor.getOperand().getType() == resultType &&
      resultType.hasStaticShape()) {
    rewriter.replaceOp(op, adaptor.getOperand());
    return success();
  }
  rewriter.replaceOpWithNewOp<ReshapeOp>(op, resultType, adaptor.getOperand(),
                                         *dynamicDims);
  return success();
}

LogicalResult DynamicIotaOpConversion::matchAndRewrite(
    stablehlo::DynamicIotaOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  RankedTensorType resultType =
      getResultType(*getTypeConverter(), op.getType());
  if (!resultType) {
    return rewriter.notifyMatchFailure(op, "unsupported result type");
  }
  std::optional<SmallVector<Value>> dynamicDims = extractDynamicDimsForType(
      rewriter, op.getLoc(), adaptor.getOutputShape(), resultType);
  if (!dynamicDims) {
    return rewriter.notifyMatchFailure(
        op, "failed to extract dynamic extents from output_shape");
  }
  rewriter.replaceOpWithNewOp<IotaOp>(op, resultType, op.getIotaDimension(),
                                      *dynamicDims);
  return success();
}

LogicalResult DynamicBroadcastInDimOpConversion::matchAndRewrite(
    stablehlo::DynamicBroadcastInDimOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  RankedTensorType resultType =
      getResultType(*getTypeConverter(), op.getType());
  auto inputType = dyn_cast<RankedTensorType>(adaptor.getOperand().getType());
  if (!resultType || !inputType) {
    return rewriter.notifyMatchFailure(op, "unsupported type");
  }
  ArrayRef<int64_t> broadcastDimensions = op.getBroadcastDimensions();
  std::optional<ArrayRef<int64_t>> knownExpanding =
      op.getKnownExpandingDimensions();
  std::optional<ArrayRef<int64_t>> knownNonExpanding =
      op.getKnownNonexpandingDimensions();

  // Validate compatibility with nv_tensor_ir.broadcast before emitting IR:
  // every broadcasted dim must expand a literal 1 to ? or >1. A dynamic input
  // dim `?` cannot expand at runtime, so it may only map to a dynamic output
  // dim when listed in `known_nonexpanding_dimensions`.
  SmallVector<int64_t> expandedShape(resultType.getRank(), 1);
  SmallVector<int64_t> expandedSourceDim(resultType.getRank(), -1);
  for (auto [inDim, outDim] : llvm::enumerate(broadcastDimensions)) {
    if (outDim < 0 || outDim >= resultType.getRank()) {
      return rewriter.notifyMatchFailure(op,
                                         "broadcast dimension out of bounds");
    }
    int64_t inSize = inputType.getDimSize(inDim);
    int64_t outSize = resultType.getDimSize(outDim);
    if (ShapedType::isDynamic(inSize)) {
      if (!ShapedType::isDynamic(outSize)) {
        return rewriter.notifyMatchFailure(
            op, "cannot broadcast a dynamic input dimension to a static "
                "dimension");
      }
      bool isKnownNonExpanding =
          knownNonExpanding &&
          llvm::is_contained(*knownNonExpanding, static_cast<int64_t>(inDim));
      bool isKnownExpanding =
          knownExpanding &&
          llvm::is_contained(*knownExpanding, static_cast<int64_t>(inDim));
      if (!isKnownNonExpanding || isKnownExpanding) {
        return rewriter.notifyMatchFailure(
            op, "dynamic-to-dynamic broadcast requires "
                "known_nonexpanding_dimensions because nv_tensor_ir.broadcast "
                "only expands literal unit dimensions");
      }
    } else if (inSize != 1 && !ShapedType::isDynamic(outSize) &&
               inSize != outSize) {
      return rewriter.notifyMatchFailure(op, "incompatible broadcast extents");
    } else if (inSize != 1 && ShapedType::isDynamic(outSize)) {
      return rewriter.notifyMatchFailure(
          op, "non-unit static input dimension cannot broadcast to dynamic "
              "output dimension");
    }
    expandedShape[outDim] = inSize;
    expandedSourceDim[outDim] = static_cast<int64_t>(inDim);
  }

  // Check whether any dimension actually changes from 1 to ?/>1.
  bool needsBroadcast = false;
  for (int64_t outDim : llvm::seq<int64_t>(0, resultType.getRank())) {
    int64_t expSize = expandedShape[outDim];
    int64_t outSize = resultType.getDimSize(outDim);
    if (expSize != outSize) {
      needsBroadcast = true;
    }
  }

  Location loc = op.getLoc();
  std::optional<SmallVector<Value>> outputDynamicDims =
      extractDynamicDimsForType(rewriter, loc, adaptor.getOutputDimensions(),
                                resultType);
  if (!outputDynamicDims) {
    return rewriter.notifyMatchFailure(
        op, "failed to extract dynamic extents from output_dimensions");
  }

  Value value = adaptor.getOperand();
  if (!llvm::is_sorted(broadcastDimensions)) {
    SmallVector<int64_t> permutation =
        llvm::to_vector(llvm::seq<int64_t>(0, inputType.getRank()));
    llvm::sort(permutation, [&](int64_t lhs, int64_t rhs) {
      return broadcastDimensions[lhs] < broadcastDimensions[rhs];
    });
    value = maybeTranspose(rewriter, loc, value, permutation);
  }

  auto expandedType =
      RankedTensorType::get(expandedShape, resultType.getElementType());
  if (expandedType != value.getType()) {
    SmallVector<Value> reshapeDynDims;
    for (int64_t outDim : llvm::seq<int64_t>(0, resultType.getRank())) {
      if (expandedType.isDynamicDim(outDim)) {
        Value extent = DimOp::create(rewriter, loc, adaptor.getOperand(),
                                     expandedSourceDim[outDim]);
        reshapeDynDims.push_back(extent);
      }
    }
    value =
        ReshapeOp::create(rewriter, loc, expandedType, value, reshapeDynDims);
  }

  if (needsBroadcast) {
    value = BroadcastOp::create(rewriter, loc, resultType, value,
                                *outputDynamicDims);
  } else if (!outputDynamicDims->empty()) {
    // Preserve the promised shape equality with output_dimensions for
    // ShapeOracle even though no BroadcastOp is emitted.
    std::optional<SmallVector<OpFoldResult>> mixedSizes =
        extractMixedSizesForType(rewriter, loc, adaptor.getOutputDimensions(),
                                 resultType);
    if (mixedSizes) {
      auto [staticSizes, dynSizes] = decomposeMixedValues(*mixedSizes);
      AssumeShapeOp::create(rewriter, loc, value, dynSizes, staticSizes);
    }
  }
  rewriter.replaceOp(op, value);
  return success();
}

void stablehlo_to_tensor_ir::populateDynamicShapePatterns(
    const TypeConverter &typeConverter, RewritePatternSet &patterns) {
  patterns.add<TensorDimOpConversion, TensorFromElementsOpConversion,
               TensorExtractOpConversion, GetDimensionSizeOpConversion,
               DynamicReshapeOpConversion, DynamicIotaOpConversion,
               DynamicBroadcastInDimOpConversion>(typeConverter,
                                                  patterns.getContext());
}
