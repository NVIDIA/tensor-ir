// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Matchers.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/Support/MathExtras.h"

#include "Internal.h"

using namespace mlir;
using namespace mlir::nv_tensor_ir;
using namespace mlir::nv_tensor_ir::stablehlo_to_tensor_ir;

static std::optional<ReductionMode> getReductionMode(Operation &op) {
  if (isa<stablehlo::AddOp>(op)) {
    return ReductionMode::add;
  }
  if (isa<stablehlo::MulOp>(op)) {
    return ReductionMode::mul;
  }
  if (isa<stablehlo::MaxOp>(op)) {
    return ReductionMode::max;
  }
  if (isa<stablehlo::MinOp>(op)) {
    return ReductionMode::min;
  }
  return std::nullopt;
}

static bool isReductionIdentity(TypedAttr value, ReductionMode mode) {
  if (auto floatAttr = dyn_cast<FloatAttr>(value)) {
    APFloat splat = floatAttr.getValue();
    switch (mode) {
    case ReductionMode::add:
      // Built-in `nv_tensor_ir.reduce` initializes empty slices with +0.0, so
      // -0.0 must stay on `reduce_ud` to preserve its bit pattern.
      return splat.isZero() && !splat.isNegative();
    case ReductionMode::mul:
      return splat == APFloat(splat.getSemantics(), 1);
    case ReductionMode::max:
      return splat.isInfinity() && splat.isNegative();
    case ReductionMode::min:
      return splat.isInfinity() && !splat.isNegative();
    default:
      return false;
    }
  }
  auto integerAttr = dyn_cast<IntegerAttr>(value);
  if (!integerAttr) {
    return false;
  }
  auto integerType = cast<IntegerType>(integerAttr.getType());
  const APInt &splat = integerAttr.getValue();
  unsigned width = integerType.getWidth();
  bool isUnsigned = integerType.isUnsigned() || width == 1;
  switch (mode) {
  case ReductionMode::add:
    return splat.isZero();
  case ReductionMode::mul:
    return splat == APInt(width, 1);
  case ReductionMode::max:
    return splat == (isUnsigned ? APInt::getMinValue(width)
                                : APInt::getSignedMinValue(width));
  case ReductionMode::min:
    return splat == (isUnsigned ? APInt::getMaxValue(width)
                                : APInt::getSignedMaxValue(width));
  default:
    return false;
  }
}

/// Returns the built-in mode if the body is a single combiner over the two
/// block arguments and `init` is the mode's identity. Boolean (`i1`)
/// reductions are excluded so they use `reduce_ud` with StableHLO semantics.
static std::optional<ReductionMode>
getBuiltinMode(stablehlo::ReduceOp op, TypedAttr init, Type elementType) {
  if (elementType.isInteger(1) ||
      !isSupportedArithmeticElementType(elementType)) {
    return std::nullopt;
  }
  Block &body = op.getBody().front();
  if (!llvm::hasNItems(body.without_terminator(), 1) ||
      body.getNumArguments() != 2) {
    return std::nullopt;
  }
  Operation &combiner = body.front();
  Operation *terminator = body.getTerminator();
  if (terminator->getNumOperands() != 1 || combiner.getNumResults() != 1 ||
      terminator->getOperand(0) != combiner.getResult(0) ||
      combiner.getNumOperands() != 2) {
    return std::nullopt;
  }
  Value lhs = combiner.getOperand(0);
  Value rhs = combiner.getOperand(1);
  Value arg0 = body.getArgument(0);
  Value arg1 = body.getArgument(1);
  if (!((lhs == arg0 && rhs == arg1) || (lhs == arg1 && rhs == arg0))) {
    return std::nullopt;
  }
  std::optional<ReductionMode> mode = getReductionMode(combiner);
  if (!mode || !isReductionIdentity(init, *mode)) {
    return std::nullopt;
  }
  return mode;
}

static SmallVector<int64_t> getFreeDimensions(int64_t rank,
                                              ArrayRef<int64_t> batch,
                                              ArrayRef<int64_t> contracting) {
  SmallVector<int64_t> free;
  for (int64_t dimension : llvm::seq<int64_t>(0, rank)) {
    if (!llvm::is_contained(batch, dimension) &&
        !llvm::is_contained(contracting, dimension)) {
      free.push_back(dimension);
    }
  }
  return free;
}

/// Computes the static flattened size of `dims` in `type`: returns the product
/// when all dims are static (or 0 if any is 0), `ShapedType::kDynamic` when
/// any dim is dynamic and none is 0, or std::nullopt on int64_t overflow.
static std::optional<int64_t> planFlattenedSize(RankedTensorType type,
                                                ArrayRef<int64_t> dims) {
  if (llvm::any_of(dims,
                   [&](int64_t dim) { return type.getDimSize(dim) == 0; })) {
    return int64_t{0};
  }
  int64_t staticProduct = 1;
  bool hasDynamic = false;
  for (int64_t dimension : dims) {
    int64_t extent = type.getDimSize(dimension);
    if (ShapedType::isDynamic(extent)) {
      hasDynamic = true;
      continue;
    }
    if (llvm::MulOverflow(staticProduct, extent, staticProduct)) {
      return std::nullopt;
    }
  }
  return hasDynamic ? ShapedType::kDynamic : staticProduct;
}

/// Emits the runtime `index` product of `dims` on `tensor` (called only when
/// `planFlattenedSize` returned `ShapedType::kDynamic`).
static Value emitFlattenedExtent(OpBuilder &builder, Location loc, Value tensor,
                                 ArrayRef<int64_t> dims) {
  auto type = cast<RankedTensorType>(tensor.getType());
  int64_t staticFactor = 1;
  Value product;
  for (int64_t dim : dims) {
    int64_t extent = type.getDimSize(dim);
    if (!ShapedType::isDynamic(extent)) {
      staticFactor *= extent;
      continue;
    }
    Value dimVal = DimOp::create(builder, loc, tensor, dim);
    if (product) {
      product = arith::MulIOp::create(builder, loc, product, dimVal);
    } else {
      product = dimVal;
    }
  }
  if (staticFactor != 1) {
    Value factorVal =
        arith::ConstantIndexOp::create(builder, loc, staticFactor);
    product = arith::MulIOp::create(builder, loc, product, factorVal);
  }
  return product;
}

/// Lowers a dot to a canonical rank-3 (batched) or rank-2 matmul:
/// lhs -> [B?, M, K], rhs -> [B?, K, N], matmul -> [B?, M, N], reshape back.
static LogicalResult
lowerDotToMatmul(Operation *op, Value lhsValue, Value rhsValue,
                 ArrayRef<int64_t> lhsBatch, ArrayRef<int64_t> rhsBatch,
                 ArrayRef<int64_t> lhsContract, ArrayRef<int64_t> rhsContract,
                 RankedTensorType resultType,
                 ConversionPatternRewriter &rewriter) {
  auto lhsType = dyn_cast<RankedTensorType>(lhsValue.getType());
  auto rhsType = dyn_cast<RankedTensorType>(rhsValue.getType());
  if (!lhsType || !rhsType) {
    return rewriter.notifyMatchFailure(op, "expected tensor operands");
  }
  Type lhsElem = lhsType.getElementType();
  Type rhsElem = rhsType.getElementType();
  Type resultElem = resultType.getElementType();
  if (lhsElem.isInteger(1) || rhsElem.isInteger(1) || resultElem.isInteger(1) ||
      resultElem.isUnsignedInteger()) {
    return rewriter.notifyMatchFailure(
        op, "boolean and unsigned-result dots are not supported");
  }

  SmallVector<int64_t> lhsFree =
      getFreeDimensions(lhsType.getRank(), lhsBatch, lhsContract);
  SmallVector<int64_t> rhsFree =
      getFreeDimensions(rhsType.getRank(), rhsBatch, rhsContract);
  std::optional<int64_t> batchSize = planFlattenedSize(lhsType, lhsBatch);
  std::optional<int64_t> rhsBatchSize = planFlattenedSize(rhsType, rhsBatch);
  std::optional<int64_t> contractingSize =
      planFlattenedSize(lhsType, lhsContract);
  std::optional<int64_t> rhsContractingSize =
      planFlattenedSize(rhsType, rhsContract);
  std::optional<int64_t> lhsFreeSize = planFlattenedSize(lhsType, lhsFree);
  std::optional<int64_t> rhsFreeSize = planFlattenedSize(rhsType, rhsFree);
  if (!batchSize || !rhsBatchSize || !contractingSize || !rhsContractingSize ||
      !lhsFreeSize || !rhsFreeSize) {
    return rewriter.notifyMatchFailure(
        op, "flattened dot dimension size overflows int64_t");
  }
  // If one side has a static merged batch/contracting size and the other is
  // dynamic, use the static size (equal-merge refinement).
  if (ShapedType::isDynamic(*batchSize) &&
      !ShapedType::isDynamic(*rhsBatchSize)) {
    batchSize = rhsBatchSize;
  }
  if (ShapedType::isDynamic(*contractingSize) &&
      !ShapedType::isDynamic(*rhsContractingSize)) {
    contractingSize = rhsContractingSize;
  }

  bool hasBatch = !lhsBatch.empty();
  Location loc = op->getLoc();

  SmallVector<int64_t> lhsPermutation = llvm::to_vector(lhsBatch);
  llvm::append_range(lhsPermutation, lhsFree);
  llvm::append_range(lhsPermutation, lhsContract);
  SmallVector<int64_t> lhsShape;
  if (hasBatch) {
    lhsShape.push_back(*batchSize);
  }
  lhsShape.push_back(*lhsFreeSize);
  lhsShape.push_back(*contractingSize);
  Value lhs = maybeTranspose(rewriter, loc, lhsValue, lhsPermutation);
  SmallVector<Value> lhsDynDims;
  if (lhs.getType() != lhsType.clone(lhsShape)) {
    if (hasBatch && ShapedType::isDynamic(*batchSize)) {
      lhsDynDims.push_back(
          emitFlattenedExtent(rewriter, loc, lhsValue, lhsBatch));
    }
    if (ShapedType::isDynamic(*lhsFreeSize)) {
      lhsDynDims.push_back(
          emitFlattenedExtent(rewriter, loc, lhsValue, lhsFree));
    }
    if (ShapedType::isDynamic(*contractingSize)) {
      lhsDynDims.push_back(
          emitFlattenedExtent(rewriter, loc, lhsValue, lhsContract));
    }
    lhs = maybeReshape(rewriter, loc, lhs, lhsShape, lhsDynDims);
  }

  SmallVector<int64_t> rhsPermutation = llvm::to_vector(rhsBatch);
  llvm::append_range(rhsPermutation, rhsContract);
  llvm::append_range(rhsPermutation, rhsFree);
  SmallVector<int64_t> rhsShape;
  if (hasBatch) {
    rhsShape.push_back(*batchSize);
  }
  rhsShape.push_back(*contractingSize);
  rhsShape.push_back(*rhsFreeSize);
  Value rhs = maybeTranspose(rewriter, loc, rhsValue, rhsPermutation);
  SmallVector<Value> rhsDynDims;
  if (rhs.getType() != rhsType.clone(rhsShape)) {
    if (hasBatch && ShapedType::isDynamic(*batchSize)) {
      rhsDynDims.push_back(
          emitFlattenedExtent(rewriter, loc, rhsValue, rhsBatch));
    }
    if (ShapedType::isDynamic(*contractingSize)) {
      rhsDynDims.push_back(
          emitFlattenedExtent(rewriter, loc, rhsValue, rhsContract));
    }
    if (ShapedType::isDynamic(*rhsFreeSize)) {
      rhsDynDims.push_back(
          emitFlattenedExtent(rewriter, loc, rhsValue, rhsFree));
    }
    rhs = maybeReshape(rewriter, loc, rhs, rhsShape, rhsDynDims);
  }

  SmallVector<int64_t> matmulShape;
  if (hasBatch) {
    matmulShape.push_back(*batchSize);
  }
  matmulShape.push_back(*lhsFreeSize);
  matmulShape.push_back(*rhsFreeSize);
  RankedTensorType matmulType = resultType.clone(matmulShape);
  Value matmul = MatmulOp::create(rewriter, loc, matmulType, lhs, rhs);

  SmallVector<Value> resultDynDims;
  if (matmulType != resultType) {
    // Result dimensions are ordered [batch..., lhsFree..., rhsFree...].
    int64_t outIdx = 0;
    for (int64_t dim : lhsBatch) {
      if (resultType.isDynamicDim(outIdx++)) {
        resultDynDims.push_back(
            getDimExtentAsIndex(rewriter, loc, lhsValue, dim));
      }
    }
    for (int64_t dim : lhsFree) {
      if (resultType.isDynamicDim(outIdx++)) {
        resultDynDims.push_back(
            getDimExtentAsIndex(rewriter, loc, lhsValue, dim));
      }
    }
    for (int64_t dim : rhsFree) {
      if (resultType.isDynamicDim(outIdx++)) {
        resultDynDims.push_back(
            getDimExtentAsIndex(rewriter, loc, rhsValue, dim));
      }
    }
  }
  Value result =
      maybeReshape(rewriter, loc, matmul, resultType.getShape(), resultDynDims);
  rewriter.replaceOp(op, result);
  return success();
}

namespace {
struct ReduceOpConversion : public OpConversionPattern<stablehlo::ReduceOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(stablehlo::ReduceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;
};

struct DotGeneralOpConversion
    : public OpConversionPattern<stablehlo::DotGeneralOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(stablehlo::DotGeneralOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;
};

struct DotOpConversion : public OpConversionPattern<stablehlo::DotOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(stablehlo::DotOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;
};
} // namespace

LogicalResult
ReduceOpConversion::matchAndRewrite(stablehlo::ReduceOp op, OpAdaptor adaptor,
                                    ConversionPatternRewriter &rewriter) const {
  size_t count = adaptor.getInputs().size();
  SmallVector<RankedTensorType> resultTypes;
  resultTypes.reserve(count);
  for (auto [input, result] :
       llvm::zip_equal(adaptor.getInputs(), op->getResults())) {
    RankedTensorType resultType =
        getResultType(*getTypeConverter(), result.getType());
    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    if (!resultType || !inputType ||
        inputType.getElementType() != resultType.getElementType()) {
      return rewriter.notifyMatchFailure(op, "unsupported type");
    }
    resultTypes.push_back(resultType);
  }
  SmallVector<TypedAttr> inits;
  inits.reserve(count);
  for (Value initValue : adaptor.getInitValues()) {
    Attribute initAttr;
    TypedAttr init;
    if (matchPattern(initValue, m_Constant(&initAttr))) {
      init = getScalarAttribute(initAttr);
    }
    if (!init) {
      return rewriter.notifyMatchFailure(
          op, "the init value must be a scalar constant");
    }
    inits.push_back(init);
  }
  SmallVector<int32_t> dimensions;
  dimensions.reserve(op.getDimensions().size());
  for (int64_t dimension : op.getDimensions()) {
    dimensions.push_back(static_cast<int32_t>(dimension));
  }
  if (dimensions.empty()) {
    return rewriter.notifyMatchFailure(op, "no reduction dimension");
  }

  if (count == 1) {
    if (std::optional<ReductionMode> mode =
            getBuiltinMode(op, inits[0], resultTypes[0].getElementType())) {
      rewriter.replaceOpWithNewOp<ReduceOp>(
          op, resultTypes[0], adaptor.getInputs()[0], dimensions, *mode,
          /*compute_type=*/TypeAttr());
      return success();
    }
  }

  if (!canTranslateScalarBody(op.getBody().front(), resultTypes)) {
    return rewriter.notifyMatchFailure(
        op, "the reduction body has no TensorIR equivalent");
  }

  // `nv_tensor_ir.reduce_ud` assumes a commutative and associative combiner
  // with a two-sided identity, matching XLA's reduction semantics across HLO
  // passes and GPU/Triton emitters (see `Passes.td`).
  Location loc = op.getLoc();
  SmallVector<Attribute> identities(inits.begin(), inits.end());
  SmallVector<Type> types(resultTypes.begin(), resultTypes.end());
  auto reduce =
      ReduceUDOp::create(rewriter, loc, TypeRange(types), adaptor.getInputs(),
                         rewriter.getDenseI32ArrayAttr(dimensions),
                         rewriter.getArrayAttr(identities));
  translateScalarBody(op.getBody().front(), reduce.getBody(), resultTypes, loc,
                      rewriter);
  rewriter.setInsertionPointAfter(reduce);
  rewriter.replaceOp(op, reduce.getResults());
  return success();
}

LogicalResult DotGeneralOpConversion::matchAndRewrite(
    stablehlo::DotGeneralOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  RankedTensorType resultType =
      getResultType(*getTypeConverter(), op.getType());
  if (!resultType) {
    return rewriter.notifyMatchFailure(op, "unsupported result type");
  }
  if (op.getAlgorithm()) {
    return rewriter.notifyMatchFailure(
        op, "a dot algorithm cannot be expressed by matmul");
  }
  if (op.hasExtensions()) {
    return rewriter.notifyMatchFailure(
        op, "extended dot_general (scaling/sparsity) is not supported");
  }
  stablehlo::DotDimensionNumbersAttr numbers = op.getDotDimensionNumbers();
  return lowerDotToMatmul(
      op, adaptor.getLhs(), adaptor.getRhs(),
      numbers.getLhsBatchingDimensions(), numbers.getRhsBatchingDimensions(),
      numbers.getLhsContractingDimensions(),
      numbers.getRhsContractingDimensions(), resultType, rewriter);
}

LogicalResult
DotOpConversion::matchAndRewrite(stablehlo::DotOp op, OpAdaptor adaptor,
                                 ConversionPatternRewriter &rewriter) const {
  RankedTensorType resultType =
      getResultType(*getTypeConverter(), op.getType());
  auto lhsType = dyn_cast<RankedTensorType>(adaptor.getLhs().getType());
  if (!resultType || !lhsType || lhsType.getRank() == 0) {
    return rewriter.notifyMatchFailure(op, "unsupported type");
  }
  int64_t lhsContract = lhsType.getRank() - 1;
  int64_t rhsContract = 0;
  return lowerDotToMatmul(op, adaptor.getLhs(), adaptor.getRhs(), {}, {},
                          ArrayRef<int64_t>(lhsContract),
                          ArrayRef<int64_t>(rhsContract), resultType, rewriter);
}

void stablehlo_to_tensor_ir::populateMatmulAndReducePatterns(
    const TypeConverter &typeConverter, RewritePatternSet &patterns) {
  patterns.add<ReduceOpConversion, DotGeneralOpConversion, DotOpConversion>(
      typeConverter, patterns.getContext());
}
