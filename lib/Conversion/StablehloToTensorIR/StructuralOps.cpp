// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/DialectResourceBlobManager.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/TypeUtilities.h"

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"

#include "Internal.h"
#include <algorithm>

using namespace mlir;
using namespace mlir::nv_tensor_ir;
using namespace mlir::nv_tensor_ir::stablehlo_to_tensor_ir;

Value stablehlo_to_tensor_ir::broadcastToType(
    ConversionPatternRewriter &rewriter, Location loc, Value value,
    RankedTensorType target, Value shapeReference) {
  if (value.getType() == target) {
    return value;
  }
  auto type = dyn_cast<RankedTensorType>(value.getType());
  if (!type || type.getElementType() != target.getElementType()) {
    return nullptr;
  }
  if (type.getRank() == target.getRank() &&
      succeeded(verifyCompatibleShape(type.getShape(), target.getShape()))) {
    return ShapeCastOp::create(rewriter, loc, target, value);
  }
  if (type.getRank() != 0) {
    return nullptr;
  }
  if (!target.hasStaticShape() && !shapeReference) {
    return nullptr;
  }
  SmallVector<int64_t> ones(target.getRank(), 1);
  auto onesType = RankedTensorType::get(ones, target.getElementType());
  if (onesType != type) {
    value = ReshapeOp::create(rewriter, loc, onesType, value, ValueRange{});
  }
  if (onesType != target) {
    SmallVector<Value> dynamicDims;
    if (!target.hasStaticShape()) {
      dynamicDims = getDynamicDimsFromLike(rewriter, loc, shapeReference);
    }
    value = BroadcastOp::create(rewriter, loc, target, value, dynamicDims);
  }
  return value;
}

Value stablehlo_to_tensor_ir::maybeTranspose(
    ConversionPatternRewriter &rewriter, Location loc, Value value,
    ArrayRef<int64_t> permutation) {
  if (llvm::is_sorted(permutation)) {
    return value;
  }
  auto type = cast<RankedTensorType>(value.getType());
  SmallVector<int64_t> shape;
  shape.reserve(permutation.size());
  for (int64_t dimension : permutation) {
    shape.push_back(type.getDimSize(dimension));
  }
  return TransposeOp::create(rewriter, loc, type.clone(shape), value,
                             rewriter.getDenseI64ArrayAttr(permutation));
}

Value stablehlo_to_tensor_ir::maybeReshape(ConversionPatternRewriter &rewriter,
                                           Location loc, Value value,
                                           ArrayRef<int64_t> shape,
                                           ValueRange dynamicSizes) {
  auto type = cast<RankedTensorType>(value.getType());
  RankedTensorType reshapedType = type.clone(shape);
  if (reshapedType == type) {
    return value;
  }
  return ReshapeOp::create(rewriter, loc, reshapedType, value, dynamicSizes);
}

/// Returns the integer held by the constant `value`, or std::nullopt if
/// `value` is not an integer constant (scalar or rank-0 tensor).
static std::optional<int64_t> matchIntegerConstant(Value value) {
  Attribute attr;
  if (!matchPattern(value, m_Constant(&attr))) {
    return std::nullopt;
  }
  if (auto dense = dyn_cast<DenseElementsAttr>(attr)) {
    if (!dense.isSplat() || !isa<IntegerType>(dense.getElementType())) {
      return std::nullopt;
    }
    attr = dense.getSplatValue<Attribute>();
  }
  auto integer = dyn_cast<IntegerAttr>(attr);
  if (!integer) {
    return std::nullopt;
  }
  return integer.getType().isUnsignedInteger()
             ? static_cast<int64_t>(
                   integer.getValue().getLimitedValue(INT64_MAX))
             : integer.getValue().getSExtValue();
}

/// Returns the rank-0 integer tensor `start` clamped to [0, `upper`]. A bound
/// that the element type cannot violate is left out.
static Value clampStart(ConversionPatternRewriter &rewriter, Location loc,
                        Value start, int64_t upper) {
  auto type = cast<RankedTensorType>(start.getType());
  auto elementType = cast<IntegerType>(type.getElementType());
  unsigned width = elementType.getWidth();
  bool isUnsigned = elementType.isUnsigned();
  APInt maxValue =
      isUnsigned ? APInt::getMaxValue(width) : APInt::getSignedMaxValue(width);
  auto makeConstant = [&](int64_t value) -> Value {
    auto attr =
        IntegerAttr::get(elementType, APInt(width, static_cast<uint64_t>(value),
                                            /*isSigned=*/!isUnsigned));
    return ConstantOp::create(
        rewriter, loc, cast<TypedAttr>(DenseElementsAttr::get(type, attr)));
  };
  Value result = start;
  if (!isUnsigned) {
    Value zero = makeConstant(0);
    result = MaxOp::create(rewriter, loc, type, result, zero);
  }
  if (maxValue.ugt(upper)) {
    Value bound = makeConstant(upper);
    result = MinOp::create(rewriter, loc, type, result, bound);
  }
  return result;
}

/// Converts the start indices of a dynamic slice or dynamic update slice.
/// Validates all starts before emitting IR. Handles both static and dynamic
/// operand/window dimensions; when `updateTensor` is non-null its extents
/// supply dynamic window sizes for `dynamic_update_slice`.
static LogicalResult convertSliceStarts(ConversionPatternRewriter &rewriter,
                                        Operation *op, ValueRange startOperands,
                                        Value operandTensor, Value updateTensor,
                                        ArrayRef<int64_t> sizes,
                                        bool clampDynamic,
                                        SmallVectorImpl<int64_t> &starts,
                                        SmallVectorImpl<Value> &dynamicStarts) {
  auto operandType = cast<RankedTensorType>(operandTensor.getType());
  SmallVector<std::optional<int64_t>> constantStarts;
  constantStarts.reserve(startOperands.size());
  for (auto [dimension, start] : llvm::enumerate(startOperands)) {
    int64_t operandSize = operandType.getDimSize(dimension);
    int64_t windowSize = sizes[dimension];
    if (!ShapedType::isDynamic(operandSize) &&
        !ShapedType::isDynamic(windowSize) && operandSize < windowSize) {
      return rewriter.notifyMatchFailure(op, "window larger than the operand");
    }
    std::optional<int64_t> constant = matchIntegerConstant(start);
    if (!constant) {
      auto startType = dyn_cast<RankedTensorType>(start.getType());
      auto elementType = startType
                             ? dyn_cast<IntegerType>(startType.getElementType())
                             : IntegerType();
      if (!startType || startType.getRank() != 0 || !elementType ||
          elementType.getWidth() == 1) {
        return rewriter.notifyMatchFailure(
            op, "a start index must be a rank-0 integer tensor");
      }
    }
    constantStarts.push_back(constant);
  }

  Location loc = op->getLoc();
  for (auto [dimension, start] : llvm::enumerate(startOperands)) {
    int64_t operandSize = operandType.getDimSize(dimension);
    int64_t windowSize = sizes[dimension];
    bool isStaticBound = !ShapedType::isDynamic(operandSize) &&
                         !ShapedType::isDynamic(windowSize);

    if (isStaticBound) {
      int64_t upper = operandSize - windowSize;
      if (std::optional<int64_t> constant = constantStarts[dimension]) {
        starts.push_back(std::clamp<int64_t>(*constant, 0, upper));
        continue;
      }
      auto startType = cast<RankedTensorType>(start.getType());
      auto elementType = cast<IntegerType>(startType.getElementType());
      if (clampDynamic ||
          (elementType.isUnsigned() && elementType.getWidth() >= 64)) {
        start = clampStart(rewriter, loc, start, upper);
      }
      Value index = ToIndexOp::create(rewriter, loc, start);
      dynamicStarts.push_back(index);
      starts.push_back(ShapedType::kDynamic);
      continue;
    }

    auto computeDynamicUpper = [&]() -> Value {
      Value opExtent = getDimExtentAsIndex(rewriter, loc, operandTensor,
                                           static_cast<int64_t>(dimension));
      Value winExtent;
      if (updateTensor) {
        winExtent = getDimExtentAsIndex(rewriter, loc, updateTensor,
                                        static_cast<int64_t>(dimension));
      } else {
        winExtent = arith::ConstantIndexOp::create(rewriter, loc, windowSize);
      }
      return arith::SubIOp::create(rewriter, loc, opExtent, winExtent);
    };

    if (std::optional<int64_t> constant = constantStarts[dimension]) {
      if (*constant <= 0) {
        starts.push_back(0);
        continue;
      }
      Value cstIdx = arith::ConstantIndexOp::create(rewriter, loc, *constant);
      if (clampDynamic) {
        Value upper = computeDynamicUpper();
        cstIdx = arith::MinSIOp::create(rewriter, loc, cstIdx, upper);
      }
      dynamicStarts.push_back(cstIdx);
      starts.push_back(ShapedType::kDynamic);
      continue;
    }

    auto startType = cast<RankedTensorType>(start.getType());
    auto elementType = cast<IntegerType>(startType.getElementType());
    Value index = ToIndexOp::create(rewriter, loc, start);
    if (clampDynamic) {
      Value upper = computeDynamicUpper();
      if (elementType.isUnsigned()) {
        index = arith::MinUIOp::create(rewriter, loc, index, upper);
      } else {
        Value zero = arith::ConstantIndexOp::create(rewriter, loc, 0);
        Value clampedLow = arith::MaxSIOp::create(rewriter, loc, index, zero);
        index = arith::MinSIOp::create(rewriter, loc, clampedLow, upper);
      }
    } else if (elementType.isUnsigned() && elementType.getWidth() >= 64) {
      Value upper = computeDynamicUpper();
      index = arith::MinUIOp::create(rewriter, loc, index, upper);
    }
    dynamicStarts.push_back(index);
    starts.push_back(ShapedType::kDynamic);
  }
  return success();
}

namespace {
struct ReshapeOpConversion : public OpConversionPattern<stablehlo::ReshapeOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(stablehlo::ReshapeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;
};

struct TransposeOpConversion
    : public OpConversionPattern<stablehlo::TransposeOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(stablehlo::TransposeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;
};

struct SliceOpConversion : public OpConversionPattern<stablehlo::SliceOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(stablehlo::SliceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;
};

struct DynamicSliceOpConversion
    : public OpConversionPattern<stablehlo::DynamicSliceOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(stablehlo::DynamicSliceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;
};

struct DynamicUpdateSliceOpConversion
    : public OpConversionPattern<stablehlo::DynamicUpdateSliceOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(stablehlo::DynamicUpdateSliceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;
};

struct BitcastConvertOpConversion
    : public OpConversionPattern<stablehlo::BitcastConvertOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(stablehlo::BitcastConvertOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;
};

struct ConcatenateOpConversion
    : public OpConversionPattern<stablehlo::ConcatenateOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(stablehlo::ConcatenateOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;
};

struct IotaOpConversion : public OpConversionPattern<stablehlo::IotaOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(stablehlo::IotaOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;
};

struct ConstantOpConversion
    : public OpConversionPattern<stablehlo::ConstantOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(stablehlo::ConstantOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;
};

struct BroadcastInDimOpConversion
    : public OpConversionPattern<stablehlo::BroadcastInDimOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(stablehlo::BroadcastInDimOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;
};

struct ResultsOpConversion : public OpConversionPattern<ResultsOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(ResultsOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;
};
} // namespace

LogicalResult ReshapeOpConversion::matchAndRewrite(
    stablehlo::ReshapeOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  RankedTensorType resultType =
      getResultType(*getTypeConverter(), op.getType());
  if (!resultType) {
    return rewriter.notifyMatchFailure(op, "unsupported result type");
  }
  if (adaptor.getOperand().getType() == resultType) {
    rewriter.replaceOp(op, adaptor.getOperand());
    return success();
  }
  if (!resultType.hasStaticShape()) {
    return rewriter.notifyMatchFailure(
        op, "dynamic reshape results require stablehlo.dynamic_reshape");
  }
  rewriter.replaceOpWithNewOp<ReshapeOp>(op, resultType, adaptor.getOperand(),
                                         ValueRange{});
  return success();
}

LogicalResult TransposeOpConversion::matchAndRewrite(
    stablehlo::TransposeOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  RankedTensorType resultType =
      getResultType(*getTypeConverter(), op.getType());
  if (!resultType) {
    return rewriter.notifyMatchFailure(op, "unsupported result type");
  }
  rewriter.replaceOpWithNewOp<TransposeOp>(op, resultType, adaptor.getOperand(),
                                           op.getPermutationAttr());
  return success();
}

LogicalResult
SliceOpConversion::matchAndRewrite(stablehlo::SliceOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter) const {
  RankedTensorType resultType =
      getResultType(*getTypeConverter(), op.getType());
  if (!resultType) {
    return rewriter.notifyMatchFailure(op, "unsupported result type");
  }
  rewriter.replaceOpWithNewOp<SliceOp>(op, resultType, adaptor.getOperand(),
                                       op.getStartIndices(),
                                       op.getLimitIndices(), op.getStrides());
  return success();
}

LogicalResult DynamicSliceOpConversion::matchAndRewrite(
    stablehlo::DynamicSliceOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  RankedTensorType resultType =
      getResultType(*getTypeConverter(), op.getType());
  auto inputType = dyn_cast<RankedTensorType>(adaptor.getOperand().getType());
  if (!resultType || !inputType) {
    return rewriter.notifyMatchFailure(op, "unsupported type");
  }
  ArrayRef<int64_t> sizes = op.getSliceSizes();
  SmallVector<int64_t> starts;
  SmallVector<Value> dynamicStarts;
  if (failed(convertSliceStarts(rewriter, op, adaptor.getStartIndices(),
                                adaptor.getOperand(), /*updateTensor=*/Value(),
                                sizes, /*clampDynamic=*/true, starts,
                                dynamicStarts))) {
    return failure();
  }
  SmallVector<int64_t> limits;
  limits.reserve(sizes.size());
  for (auto [start, size] : llvm::zip_equal(starts, sizes)) {
    limits.push_back(ShapedType::isDynamic(start) ? size : start + size);
  }
  SmallVector<int64_t> strides(sizes.size(), 1);
  rewriter.replaceOpWithNewOp<SliceOp>(op, resultType, adaptor.getOperand(),
                                       dynamicStarts, starts, limits, strides);
  return success();
}

LogicalResult DynamicUpdateSliceOpConversion::matchAndRewrite(
    stablehlo::DynamicUpdateSliceOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  RankedTensorType resultType =
      getResultType(*getTypeConverter(), op.getType());
  auto operandType = dyn_cast<RankedTensorType>(adaptor.getOperand().getType());
  auto updateType = dyn_cast<RankedTensorType>(adaptor.getUpdate().getType());
  if (!resultType || !operandType || !updateType) {
    return rewriter.notifyMatchFailure(op, "unsupported type");
  }
  SmallVector<int64_t> starts;
  SmallVector<Value> dynamicStarts;
  if (failed(convertSliceStarts(rewriter, op, adaptor.getStartIndices(),
                                adaptor.getOperand(), adaptor.getUpdate(),
                                updateType.getShape(), /*clampDynamic=*/false,
                                starts, dynamicStarts))) {
    return failure();
  }
  rewriter.replaceOpWithNewOp<UpdateSliceOp>(
      op, resultType, adaptor.getOperand(), adaptor.getUpdate(), dynamicStarts,
      starts);
  return success();
}

LogicalResult BitcastConvertOpConversion::matchAndRewrite(
    stablehlo::BitcastConvertOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  RankedTensorType resultType =
      getResultType(*getTypeConverter(), op.getType());
  auto inputType = dyn_cast<RankedTensorType>(adaptor.getOperand().getType());
  if (!resultType || !inputType) {
    return rewriter.notifyMatchFailure(op, "unsupported type");
  }
  if (inputType.getShape() != resultType.getShape() ||
      inputType.getElementType().getIntOrFloatBitWidth() !=
          resultType.getElementType().getIntOrFloatBitWidth()) {
    return rewriter.notifyMatchFailure(
        op, "elements of different bit widths cannot be reinterpreted");
  }
  if (inputType == resultType) {
    rewriter.replaceOp(op, adaptor.getOperand());
  } else {
    rewriter.replaceOpWithNewOp<BitcastOp>(op, resultType,
                                           adaptor.getOperand());
  }
  return success();
}

LogicalResult ConcatenateOpConversion::matchAndRewrite(
    stablehlo::ConcatenateOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  RankedTensorType resultType =
      getResultType(*getTypeConverter(), op.getType());
  if (!resultType) {
    return rewriter.notifyMatchFailure(op, "unsupported result type");
  }
  rewriter.replaceOpWithNewOp<ConcatenateOp>(
      op, resultType, adaptor.getInputs(), op.getDimension());
  return success();
}

LogicalResult
IotaOpConversion::matchAndRewrite(stablehlo::IotaOp op, OpAdaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const {
  RankedTensorType resultType =
      getResultType(*getTypeConverter(), op.getType());
  if (!resultType || !resultType.hasStaticShape()) {
    return rewriter.notifyMatchFailure(
        op, "dynamic iota results require stablehlo.dynamic_iota");
  }
  rewriter.replaceOpWithNewOp<IotaOp>(op, resultType, op.getIotaDimension(),
                                      ValueRange{});
  return success();
}

LogicalResult ConstantOpConversion::matchAndRewrite(
    stablehlo::ConstantOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  RankedTensorType resultType =
      getResultType(*getTypeConverter(), op.getType());
  if (!resultType) {
    return rewriter.notifyMatchFailure(op, "unsupported result type");
  }
  if (auto resource = dyn_cast<DenseResourceElementsAttr>(op.getValue())) {
    if (resource.getType() == resultType) {
      rewriter.replaceOpWithNewOp<ConstantOp>(op, cast<TypedAttr>(resource));
      return success();
    }
    auto converted =
        DenseResourceElementsAttr::get(resultType, resource.getRawHandle());
    rewriter.replaceOpWithNewOp<ConstantOp>(op, cast<TypedAttr>(converted));
    return success();
  }
  auto value = dyn_cast<DenseElementsAttr>(op.getValue());
  if (!value) {
    return rewriter.notifyMatchFailure(
        op, "expected a dense constant of a supported type");
  }
  if (value.getType() != resultType) {
    if (!DenseElementsAttr::isValidRawBuffer(resultType, value.getRawData())) {
      return rewriter.notifyMatchFailure(
          op, "constant cannot be reinterpreted over the converted type");
    }
    value = DenseElementsAttr::getFromRawBuffer(resultType, value.getRawData());
  }
  rewriter.replaceOpWithNewOp<ConstantOp>(op, cast<TypedAttr>(value));
  return success();
}

LogicalResult BroadcastInDimOpConversion::matchAndRewrite(
    stablehlo::BroadcastInDimOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  RankedTensorType resultType =
      getResultType(*getTypeConverter(), op.getType());
  auto inputType = dyn_cast<RankedTensorType>(adaptor.getOperand().getType());
  if (!resultType || !inputType) {
    return rewriter.notifyMatchFailure(op, "unsupported type");
  }
  ArrayRef<int64_t> broadcastDimensions = op.getBroadcastDimensions();
  SmallVector<int64_t> expandedShape(resultType.getRank(), 1);
  SmallVector<int64_t> expandedSourceDim(resultType.getRank(), -1);
  for (auto [dimension, outputDimension] :
       llvm::enumerate(broadcastDimensions)) {
    if (outputDimension < 0 || outputDimension >= resultType.getRank()) {
      return rewriter.notifyMatchFailure(op,
                                         "broadcast dimension out of bounds");
    }
    int64_t inSize = inputType.getDimSize(dimension);
    int64_t outSize = resultType.getDimSize(outputDimension);
    if (ShapedType::isDynamic(inSize) && !ShapedType::isDynamic(outSize)) {
      return rewriter.notifyMatchFailure(
          op, "cannot broadcast a dynamic input dimension to a static "
              "dimension");
    }
    expandedShape[outputDimension] = inSize;
    expandedSourceDim[outputDimension] = static_cast<int64_t>(dimension);
  }
  // Static broadcast_in_dim has no output_dimensions operand to supply a new
  // dynamic extent for an inserted or unit dimension.
  for (int64_t outDim : llvm::seq<int64_t>(0, resultType.getRank())) {
    if (resultType.isDynamicDim(outDim) &&
        !ShapedType::isDynamic(expandedShape[outDim])) {
      return rewriter.notifyMatchFailure(
          op, "broadcasting to a new dynamic dimension requires "
              "stablehlo.dynamic_broadcast_in_dim");
    }
  }

  Location loc = op.getLoc();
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
  auto collectDynamicDims = [&]() {
    SmallVector<Value> dims;
    for (int64_t outDim : llvm::seq<int64_t>(0, resultType.getRank())) {
      if (expandedType.isDynamicDim(outDim)) {
        Value extent = DimOp::create(rewriter, loc, adaptor.getOperand(),
                                     expandedSourceDim[outDim]);
        dims.push_back(extent);
      }
    }
    return dims;
  };
  if (expandedType != value.getType()) {
    SmallVector<Value> reshapeDynDims = collectDynamicDims();
    value =
        ReshapeOp::create(rewriter, loc, expandedType, value, reshapeDynDims);
  }
  if (expandedType != resultType) {
    SmallVector<Value> bcastDynDims = collectDynamicDims();
    value = BroadcastOp::create(rewriter, loc, resultType, value, bcastDynDims);
  }
  rewriter.replaceOp(op, value);
  return success();
}

LogicalResult ResultsOpConversion::matchAndRewrite(
    ResultsOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  rewriter.replaceOpWithNewOp<ResultsOp>(op, adaptor.getOperands());
  return success();
}

void stablehlo_to_tensor_ir::populateStructuralPatterns(
    const TypeConverter &typeConverter, RewritePatternSet &patterns) {
  patterns.add<ReshapeOpConversion, TransposeOpConversion, SliceOpConversion,
               DynamicSliceOpConversion, DynamicUpdateSliceOpConversion,
               BitcastConvertOpConversion, ConcatenateOpConversion,
               IotaOpConversion, ConstantOpConversion,
               BroadcastInDimOpConversion, ResultsOpConversion>(
      typeConverter, patterns.getContext());
}
