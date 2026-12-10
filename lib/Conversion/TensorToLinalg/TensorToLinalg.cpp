// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/// Lower the public, portable TensorIR operation subset to tensor-semantics
/// Linalg, Tensor, and SCF operations.

#include "tensor_ir/Conversion/TensorToLinalg/TensorToLinalg.h"

#include "tensor_ir/Dialect/TensorIR.h" // IWYU pragma: keep
#include "tensor_ir/Utils/Utils.h"

#include "mlir/Analysis/TopologicalSortUtils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Func/Transforms/FuncConversions.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/ReshapeOpsUtils.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Transforms/DialectConversion.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"

#include "ScalarBuilder.h"
#include "TensorToLinalgInternal.h"
#include <array>
#include <tuple>

namespace mlir::nv_tensor_ir {

#define GEN_PASS_DEF_TENSORTOLINALGCONVERSIONPASS
#include "tensor_ir/Conversion/TensorToLinalg/Passes.h.inc"
} // namespace mlir::nv_tensor_ir

using namespace mlir;
using namespace mlir::nv_tensor_ir;
using namespace mlir::nv_tensor_ir::tensor_to_linalg;

Value mlir::nv_tensor_ir::tensor_to_linalg::getDim(OpBuilder &builder,
                                                   Location loc, Value tensor,
                                                   int64_t dim) {
  return tensor::DimOp::create(builder, loc, tensor, dim);
}

static Value createEmptyTensor(OpBuilder &builder, Location loc,
                               RankedTensorType resultType,
                               ArrayRef<OpFoldResult> sizes) {
  assert(sizes.size() == static_cast<size_t>(resultType.getRank()) &&
         "expected one size entry per result dimension");
  SmallVector<Value> dynamicSizes;
  for (auto [dim, size] : llvm::enumerate(sizes)) {
    if (resultType.isDynamicDim(dim)) {
      dynamicSizes.push_back(
          getValueOrCreateConstantIndexOp(builder, loc, size));
    }
  }
  return tensor::EmptyOp::create(builder, loc, resultType, dynamicSizes);
}

static TypedAttr getSignlessConstant(TypedAttr attr) {
  if (auto integer = dyn_cast<IntegerAttr>(attr)) {
    return IntegerAttr::get(getSignlessType(integer.getType()),
                            integer.getValue());
  }
  if (auto dense = dyn_cast<DenseIntElementsAttr>(attr)) {
    Type elementType = getSignlessType(dense.getElementType());
    return dense.mapValues(elementType,
                           [](const APInt &value) { return value; });
  }
  return attr;
}

static Value castFrom(ScalarBuilder &scalar, Value input, Type outputType,
                      Type sourceType) {
  return isUnsignedInteger(sourceType) ? scalar.ucast(input, outputType)
                                       : scalar.scast(input, outputType);
}

/// Rounds an f32 scalar to tf32 precision (10 significand bits) using
/// round-to-nearest-even, returning the rounded value as f32.
static Value roundToTF32(OpBuilder &builder, Location loc, Value value) {
  Type i32Type = builder.getI32Type();
  Value isNan = arith::CmpFOp::create(builder, loc, arith::CmpFPredicate::UNE,
                                      value, value);
  Value bits = arith::BitcastOp::create(builder, loc, i32Type, value);
  Value c13 =
      arith::ConstantOp::create(builder, loc, builder.getI32IntegerAttr(13));
  Value c1 =
      arith::ConstantOp::create(builder, loc, builder.getI32IntegerAttr(1));
  Value c0FFF = arith::ConstantOp::create(builder, loc,
                                          builder.getI32IntegerAttr(0x0fff));
  Value mask = arith::ConstantOp::create(
      builder, loc,
      builder.getI32IntegerAttr(static_cast<int32_t>(0xffffe000u)));
  Value qnan = arith::ConstantOp::create(builder, loc,
                                         builder.getI32IntegerAttr(0x7fc00000));
  Value shifted = arith::ShRUIOp::create(builder, loc, bits, c13);
  Value lsb = arith::AndIOp::create(builder, loc, shifted, c1);
  Value bias = arith::AddIOp::create(builder, loc, lsb, c0FFF);
  Value biased = arith::AddIOp::create(builder, loc, bits, bias);
  Value roundedBits = arith::AndIOp::create(builder, loc, biased, mask);
  Value selected =
      arith::SelectOp::create(builder, loc, isNan, qnan, roundedBits);
  return arith::BitcastOp::create(builder, loc, builder.getF32Type(), selected);
}

/// Model MMA with widened products. Integer accumulation uses MmaIOp's default
/// signed saturation; floating-point arithmetic is a portable reference, not a
/// bit-exact reproduction of hardware MMA's intermediate precision or ordering.
static Value buildMmaScalar(OpBuilder &builder, Location loc, Value lhs,
                            Value rhs, Value accumulator, Type lhsType,
                            Type rhsType, InputPrecision inputPrecision) {
  ScalarBuilder scalar(builder, loc);
  Type resultType = accumulator.getType();
  if (isa<IntegerType>(lhsType) && isa<IntegerType>(rhsType) &&
      isa<IntegerType>(resultType)) {
    unsigned resultWidth = resultType.getIntOrFloatBitWidth();
    unsigned productWidth =
        lhsType.getIntOrFloatBitWidth() + rhsType.getIntOrFloatBitWidth();
    // Represent an unsigned product as signed, then reserve a carry bit for
    // adding the signed accumulator without overflow before clamping.
    auto wideType =
        builder.getIntegerType(std::max(productWidth + 1, resultWidth) + 1);
    Value wideLhs = castFrom(scalar, lhs, wideType, lhsType);
    Value wideRhs = castFrom(scalar, rhs, wideType, rhsType);
    Value product = scalar.mul(wideLhs, wideRhs);
    Value wideAccumulator = scalar.scast(accumulator, wideType);
    Value sum = scalar.add(wideAccumulator, product);
    auto minAttr = builder.getIntegerAttr(
        wideType,
        APInt::getSignedMinValue(resultWidth).sext(wideType.getWidth()));
    auto maxAttr = builder.getIntegerAttr(
        wideType,
        APInt::getSignedMaxValue(resultWidth).sext(wideType.getWidth()));
    Value minimum = arith::ConstantOp::create(builder, loc, minAttr);
    Value maximum = arith::ConstantOp::create(builder, loc, maxAttr);
    Value lowerClamped = scalar.smax(sum, minimum);
    Value clamped = scalar.smin(lowerClamped, maximum);
    return scalar.scast(clamped, resultType);
  }
  Value convertedLhs = castFrom(scalar, lhs, resultType, lhsType);
  Value convertedRhs = castFrom(scalar, rhs, resultType, rhsType);
  if (inputPrecision == InputPrecision::TF32) {
    convertedLhs = roundToTF32(builder, loc, convertedLhs);
    convertedRhs = roundToTF32(builder, loc, convertedRhs);
  }
  Value product = scalar.mul(convertedLhs, convertedRhs);
  return scalar.add(accumulator, product);
}

/// Scalar callback factories defer IR emission until their TypeSwitch case
/// matches.
template <typename Builder>
static auto unaryScalar(ScalarBuilder &scalar, ValueRange values,
                        Value (Builder::*method)(Value)) {
  return [&scalar, values, method](auto) -> FailureOr<Value> {
    return (scalar.*method)(values[0]);
  };
}

template <typename Builder>
static auto binaryScalar(ScalarBuilder &scalar, ValueRange values,
                         Value (Builder::*method)(Value, Value)) {
  return [&scalar, values, method](auto) -> FailureOr<Value> {
    return (scalar.*method)(values[0], values[1]);
  };
}

template <typename ScalarOp>
static auto unaryOp(OpBuilder &builder, Location loc, ValueRange values) {
  return [&builder, loc, values](auto) -> FailureOr<Value> {
    Value result = ScalarOp::create(builder, loc, values[0]);
    return result;
  };
}

template <typename ScalarOp>
static auto binaryOp(OpBuilder &builder, Location loc, ValueRange values) {
  return [&builder, loc, values](auto) -> FailureOr<Value> {
    Value result = ScalarOp::create(builder, loc, values[0], values[1]);
    return result;
  };
}

static FailureOr<Value> buildPointwiseScalar(Operation *operation,
                                             ValueRange values,
                                             OpBuilder &builder, Location loc,
                                             Type resultType) {
  Type inputType = cast<RankedTensorType>(operation->getOperand(0).getType())
                       .getElementType();
  bool isUnsigned = isUnsignedInteger(inputType);
  ScalarBuilder scalar(builder, loc);
  auto div = isUnsigned ? &ScalarBuilder::udiv : &ScalarBuilder::sdiv;
  auto rem = isUnsigned ? &ScalarBuilder::urem : &ScalarBuilder::srem;
  auto min = isUnsigned ? &ScalarBuilder::umin : &ScalarBuilder::smin;
  auto max = isUnsigned ? &ScalarBuilder::umax : &ScalarBuilder::smax;
  auto floorDiv =
      isUnsigned ? &ScalarBuilder::ufloorDiv : &ScalarBuilder::sfloorDiv;
  auto pow = isUnsigned ? &ScalarBuilder::upow : &ScalarBuilder::spow;
  auto cmp = isUnsigned ? &ScalarBuilder::ucmp : &ScalarBuilder::scmp;
  return llvm::TypeSwitch<Operation *, FailureOr<Value>>(operation)
      .Case<AddOp>(binaryScalar(scalar, values, &ScalarBuilder::add))
      .Case<SubOp>(binaryScalar(scalar, values, &ScalarBuilder::sub))
      .Case<MulOp>(binaryScalar(scalar, values, &ScalarBuilder::mul))
      .Case<MulHighOp>(binaryScalar(scalar, values, &ScalarBuilder::mulHigh))
      .Case<FmaOp>([&](FmaOp op) {
        return FailureOr<Value>(
            scalar.fma(values[0], values[1], values[2], op.getFtz()));
      })
      .Case<DivOp>(binaryScalar(scalar, values, div))
      .Case<RemOp>(binaryScalar(scalar, values, rem))
      .Case<MinOp>(binaryScalar(scalar, values, min))
      .Case<MaxOp>(binaryScalar(scalar, values, max))
      .Case<AddSquareOp>([&](auto) {
        Value square = scalar.mul(values[1], values[1]);
        return FailureOr<Value>(scalar.add(values[0], square));
      })
      .Case<ModOp>([&](auto) {
        if (isa<FloatType>(resultType)) {
          // The remainder is exact; only the sign correction rounds. For fp8,
          // rounding the correction to f32 and then to fp8 equals rounding
          // once, since f32 carries more than 2p + 2 significand bits.
          Value zero = scalar.constant(resultType, 0);
          Value remainder = scalar.srem(values[0], values[1]);
          Value nonzero = scalar.scmp(Comparator::one, remainder, zero);
          Value negative = scalar.scmp(Comparator::olt, remainder, zero);
          Value rhsNegative = scalar.scmp(Comparator::olt, values[1], zero);
          Value signsDiffer = scalar._xor(negative, rhsNegative);
          Value needsCorrection = scalar._and(nonzero, signsDiffer);
          Value corrected = scalar.add(remainder, values[1]);
          return FailureOr<Value>(
              scalar.select(needsCorrection, corrected, remainder));
        }
        Value quotient = (scalar.*floorDiv)(values[0], values[1]);
        Value product = scalar.mul(quotient, values[1]);
        return FailureOr<Value>(scalar.sub(values[0], product));
      })
      .Case<AbsOp>([&](auto) {
        return FailureOr<Value>(isUnsigned ? values[0] : scalar.abs(values[0]));
      })
      .Case<CeilOp>(unaryOp<math::CeilOp>(builder, loc, values))
      .Case<CosOp>(unaryOp<math::CosOp>(builder, loc, values))
      .Case<CoshOp>(unaryOp<math::CoshOp>(builder, loc, values))
      .Case<Exp2Op>([&](Exp2Op op) {
        return FailureOr<Value>(scalar.exp2(values[0], op.getFtz()));
      })
      .Case<ExpOp>(unaryOp<math::ExpOp>(builder, loc, values))
      .Case<FloorOp>(unaryOp<math::FloorOp>(builder, loc, values))
      .Case<LogOp>(unaryOp<math::LogOp>(builder, loc, values))
      .Case<Log2Op>(unaryOp<math::Log2Op>(builder, loc, values))
      .Case<NegIOp>([&](NegIOp op) {
        Value zero = scalar.constant(values[0].getType(), 0);
        auto overflow = op.getOverflow() == IntegerOverflow::NONE
                            ? arith::IntegerOverflowFlags::none
                            : arith::IntegerOverflowFlags::nsw;
        Value result =
            arith::SubIOp::create(builder, loc, zero, values[0], overflow);
        return FailureOr<Value>(result);
      })
      .Case<NegOp>(unaryOp<arith::NegFOp>(builder, loc, values))
      .Case<RsqrtOp>(unaryOp<math::RsqrtOp>(builder, loc, values))
      .Case<SinOp>(unaryOp<math::SinOp>(builder, loc, values))
      .Case<SinhOp>(unaryOp<math::SinhOp>(builder, loc, values))
      .Case<SqrtOp>(unaryOp<math::SqrtOp>(builder, loc, values))
      .Case<TanOp>(unaryOp<math::TanOp>(builder, loc, values))
      .Case<ErfOp>(unaryOp<math::ErfOp>(builder, loc, values))
      .Case<TanhFwdOp>(unaryOp<math::TanhOp>(builder, loc, values))
      .Case<Atan2Op>(binaryOp<math::Atan2Op>(builder, loc, values))
      .Case<ReciprocalOp>([&](auto) {
        Value one = scalar.constant(resultType, 1);
        return FailureOr<Value>((scalar.*div)(one, values[0]));
      })
      .Case<PowOp>([&](auto) {
        Type exponentType =
            cast<RankedTensorType>(operation->getOperand(1).getType())
                .getElementType();
        Value exponent = castFrom(scalar, values[1], resultType, exponentType);
        Value result = (scalar.*pow)(values[0], exponent);
        return FailureOr<Value>(result);
      })
      .Case<AndOp>(binaryScalar(scalar, values, &ScalarBuilder::_and))
      .Case<OrOp>(binaryOp<arith::OrIOp>(builder, loc, values))
      .Case<XorOp>(binaryOp<arith::XOrIOp>(builder, loc, values))
      .Case<ShiftLeftOp>([&](ShiftLeftOp op) {
        return FailureOr<Value>(
            scalar.shl(values[0], values[1], op.getOverflow()));
      })
      .Case<ShiftRightOp>(binaryScalar(scalar, values,
                                       inputType.isSignedInteger()
                                           ? &ScalarBuilder::sshr
                                           : &ScalarBuilder::ushr))
      .Case<NotOp>([&](auto) {
        const int64_t ones = getAllOnesMask(inputType.getIntOrFloatBitWidth());
        Value one = scalar.constant(resultType, static_cast<double>(ones));
        Value result = scalar._xor(values[0], one);
        return FailureOr<Value>(result);
      })
      .Case<BinarySelectOp>([&](auto) {
        Value result = scalar.select(values[0], values[1], values[2]);
        return FailureOr<Value>(result);
      })
      .Case<CmpOp>([&](CmpOp op) {
        return FailureOr<Value>(
            (scalar.*cmp)(op.getComparator(), values[0], values[1]));
      })
      .Case<ConvertOp>([&](auto) {
        return FailureOr<Value>(
            castFrom(scalar, values[0], resultType, inputType));
      })
      .Case<ReluFwdOp>([&](auto) {
        Value zero = scalar.constant(resultType, 0);
        return FailureOr<Value>((scalar.*max)(zero, values[0]));
      })
      .Default([&](Operation *) -> FailureOr<Value> { return failure(); });
}

Value mlir::nv_tensor_ir::tensor_to_linalg::createParallelGeneric(
    OpBuilder &builder, Location loc, ValueRange inputs, Value destination,
    function_ref<Value(OpBuilder &, Location, ValueRange)> scalarBuilder) {
  auto resultType = cast<RankedTensorType>(destination.getType());
  SmallVector<AffineMap> maps(
      inputs.size() + 1, builder.getMultiDimIdentityMap(resultType.getRank()));
  SmallVector<utils::IteratorType> iterators(resultType.getRank(),
                                             utils::IteratorType::parallel);
  auto generic = linalg::GenericOp::create(
      builder, loc, TypeRange{resultType}, inputs, ValueRange{destination},
      maps, iterators,
      [&](OpBuilder &bodyBuilder, Location bodyLoc, ValueRange args) {
        Value result = scalarBuilder(bodyBuilder, bodyLoc, args.drop_back());
        linalg::YieldOp::create(bodyBuilder, bodyLoc, result);
      });
  return generic.getResult(0);
}

std::pair<Value, bool>
mlir::nv_tensor_ir::tensor_to_linalg::computeMaxWindowStart(
    OpBuilder &builder, Location loc, Value container, int64_t containerDim,
    OpFoldResult windowSize) {
  auto containerType = cast<RankedTensorType>(container.getType());
  int64_t staticExtent = containerType.getDimSize(containerDim);
  std::optional<int64_t> staticWindow = getConstantIntValue(windowSize);
  if (!ShapedType::isDynamic(staticExtent) && staticWindow) {
    int64_t diff = staticExtent - *staticWindow;
    Value constant = arith::ConstantIndexOp::create(builder, loc, diff);
    return {constant, diff >= 0};
  }
  Value extentVal = getDim(builder, loc, container, containerDim);
  Value windowVal = getValueOrCreateConstantIndexOp(builder, loc, windowSize);
  Value diff = arith::SubIOp::create(builder, loc, extentVal, windowVal);
  return {diff, false};
}

Value mlir::nv_tensor_ir::tensor_to_linalg::buildScalarCombiner(
    OpBuilder &builder, Location loc, ScalarCombiner combiner, Value lhs,
    Value rhs, Type sourceType) {
  bool isUnsigned = isUnsignedInteger(sourceType);
  ScalarBuilder scalar(builder, loc);
  switch (combiner) {
  case ScalarCombiner::Add:
    return scalar.add(lhs, rhs);
  case ScalarCombiner::Mul:
    return scalar.mul(lhs, rhs);
  case ScalarCombiner::Min:
    return isUnsigned ? scalar.umin(lhs, rhs) : scalar.smin(lhs, rhs);
  case ScalarCombiner::Max:
    return isUnsigned ? scalar.umax(lhs, rhs) : scalar.smax(lhs, rhs);
  }
  llvm_unreachable("unknown scalar combiner");
}

SmallVector<Value> mlir::nv_tensor_ir::tensor_to_linalg::cloneScalarRegion(
    OpBuilder &builder, Block &source, ValueRange blockArgValues) {
  IRMapping mapping;
  mapping.map(source.getArguments(), blockArgValues);
  for (Operation &nested : source.without_terminator()) {
    builder.clone(nested, mapping);
  }
  SmallVector<Value> results;
  Operation *terminator = source.getTerminator();
  results.reserve(terminator->getNumOperands());
  for (Value yielded : terminator->getOperands()) {
    results.push_back(mapping.lookupOrDefault(yielded));
  }
  return results;
}

namespace {
class PointwiseOpConversion final : public ConversionPattern {
public:
  PointwiseOpConversion(const TypeConverter &typeConverter, StringRef rootName,
                        MLIRContext *context)
      : ConversionPattern(typeConverter, rootName, /*benefit=*/1, context) {}

  LogicalResult
  matchAndRewrite(Operation *op, ArrayRef<Value> operands,
                  ConversionPatternRewriter &rewriter) const override {
    auto resultType = cast<RankedTensorType>(
        getTypeConverter()->convertType(op->getResult(0).getType()));
    if (auto powOp = dyn_cast<PowOp>(op)) {
      Type elementType = powOp.getType().getElementType();
      if (isUnsignedInteger(elementType) &&
          elementType.getIntOrFloatBitWidth() > 32) {
        return rewriter.notifyMatchFailure(
            op, "unsigned integer pow supports input widths up to 32 bits");
      }
    }
    Type elementType = getElementTypeOrSelf(op->getOperand(0).getType());
    if (elementType != getEvaluationElementType(op)) {
      return rewriter.notifyMatchFailure(
          op, "requires tir-expand-ops to materialize the evaluation type");
    }
    auto iterOp = cast<IterationDomainOpInterface>(op);
    SmallVector<Value> inputs(operands);
    SmallVector<OpFoldResult> sizes =
        iterOp.getMixedResultSizes(rewriter, inputs, /*resultNumber=*/0);
    Value empty = createEmptyTensor(rewriter, op->getLoc(), resultType, sizes);

    // Creating the destination does not change the source op or its types.
    Type evaluationType = elementType;
    if (auto power = dyn_cast<PowOp>(op);
        power && isa<FloatType>(elementType) &&
        isa<IntegerType>(power.getRhs().getType().getElementType())) {
      // math.powf requires a floating exponent. Convert it in at least f32
      // so a large integer does not overflow or lose bits in half precision.
      evaluationType = getComputeElementType(elementType);
    }
    Type resultElementType =
        cast<RankedTensorType>(op->getResult(0).getType()).getElementType();
    Type scalarResultType =
        resultElementType == elementType ? evaluationType : resultElementType;
    Value result = createParallelGeneric(
        rewriter, op->getLoc(), inputs, empty,
        [&](OpBuilder &builder, Location loc, ValueRange args) -> Value {
          SmallVector<Value> scalarArgs;
          for (Value arg : args) {
            if (arg.getType() == elementType && evaluationType != elementType) {
              arg = arith::ExtFOp::create(builder, loc, evaluationType, arg);
            }
            scalarArgs.push_back(arg);
          }
          FailureOr<Value> scalar = buildPointwiseScalar(
              op, scalarArgs, builder, loc, scalarResultType);
          assert(succeeded(scalar) && "registered pointwise op must lower");
          if (scalarResultType == resultElementType) {
            return *scalar;
          }
          return arith::TruncFOp::create(builder, loc, resultElementType,
                                         *scalar);
        });
    rewriter.replaceOp(op, result);
    return success();
  }
};
} // namespace

static LogicalResult convertTensorOp(GraphOp op, GraphOp::Adaptor,
                                     const TypeConverter &typeConverter,
                                     ConversionPatternRewriter &rewriter) {
  if (!sortTopologically(op.getBody())) {
    return op.emitError("cannot convert a graph with cyclic dependencies");
  }

  auto function = func::FuncOp::create(
      rewriter, op.getLoc(), op.getSymName(),
      cast<FunctionType>(typeConverter.convertType(op.getFunctionType())));
  if (ArrayAttr argAttrs = op.getArgAttrsAttr()) {
    function.setArgAttrsAttr(argAttrs);
  }
  if (ArrayAttr resultAttrs = op.getResAttrsAttr()) {
    function.setResAttrsAttr(resultAttrs);
  }
  function.setSymVisibilityAttr(op.getSymVisibilityAttr());
  for (NamedAttribute attribute : op->getAttrs()) {
    StringRef name = attribute.getName().strref();
    if (name == op.getSymNameAttrName() || name == "function_type" ||
        name == "arg_attrs" || name == "res_attrs" ||
        name == op.getSymVisibilityAttrName()) {
      continue;
    }
    function->setAttr(attribute.getName(), attribute.getValue());
  }

  rewriter.inlineRegionBefore(op.getGraphBody(), function.getBody(),
                              function.getBody().end());
  if (failed(rewriter.convertRegionTypes(&function.getBody(), typeConverter))) {
    return failure();
  }
  rewriter.eraseOp(op);
  return success();
}

static LogicalResult convertTensorOp(ResultsOp op, ResultsOp::Adaptor adaptor,
                                     const TypeConverter &,
                                     ConversionPatternRewriter &rewriter) {
  rewriter.replaceOpWithNewOp<func::ReturnOp>(op, adaptor.getResults());
  return success();
}

static LogicalResult convertTensorOp(ConstantOp op, ConstantOp::Adaptor,
                                     const TypeConverter &,
                                     ConversionPatternRewriter &rewriter) {
  rewriter.replaceOpWithNewOp<arith::ConstantOp>(
      op, getSignlessConstant(op.getValue()));
  return success();
}

static LogicalResult convertTensorOp(DimOp op, DimOp::Adaptor adaptor,
                                     const TypeConverter &,
                                     ConversionPatternRewriter &rewriter) {
  rewriter.replaceOpWithNewOp<tensor::DimOp>(
      op, adaptor.getInput(), static_cast<int64_t>(op.getIndex()));
  return success();
}

static LogicalResult convertTensorOp(ToIndexOp op, ToIndexOp::Adaptor adaptor,
                                     const TypeConverter &,
                                     ConversionPatternRewriter &rewriter) {
  Location loc = op.getLoc();
  RankedTensorType srcType = op.getSrc().getType();
  SmallVector<Value> indices;
  int64_t rank = srcType.getRank();
  if (rank > 0) {
    Value zero = arith::ConstantIndexOp::create(rewriter, loc, 0);
    indices.assign(rank, zero);
  }
  Value scalar =
      tensor::ExtractOp::create(rewriter, loc, adaptor.getSrc(), indices);
  Type indexType = rewriter.getIndexType();
  if (isUnsignedInteger(srcType.getElementType())) {
    rewriter.replaceOpWithNewOp<arith::IndexCastUIOp>(op, indexType, scalar);
  } else {
    rewriter.replaceOpWithNewOp<arith::IndexCastOp>(op, indexType, scalar);
  }
  return success();
}

static LogicalResult convertTensorOp(FromIndexOp op,
                                     FromIndexOp::Adaptor adaptor,
                                     const TypeConverter &typeConverter,
                                     ConversionPatternRewriter &rewriter) {
  Location loc = op.getLoc();
  RankedTensorType srcResultType = op.getResult().getType();
  auto resultType =
      cast<RankedTensorType>(typeConverter.convertType(srcResultType));
  Type elemType = resultType.getElementType();
  Value scalar;
  if (isUnsignedInteger(srcResultType.getElementType())) {
    scalar = arith::IndexCastUIOp::create(rewriter, loc, elemType,
                                          adaptor.getInput());
  } else {
    scalar =
        arith::IndexCastOp::create(rewriter, loc, elemType, adaptor.getInput());
  }
  rewriter.replaceOpWithNewOp<tensor::FromElementsOp>(op, resultType, scalar);
  return success();
}

static LogicalResult convertTensorOp(SplatOp op, SplatOp::Adaptor adaptor,
                                     const TypeConverter &typeConverter,
                                     ConversionPatternRewriter &rewriter) {
  auto resultType =
      cast<RankedTensorType>(typeConverter.convertType(op.getType()));
  Value empty = tensor::EmptyOp::create(rewriter, op.getLoc(), resultType,
                                        adaptor.getDynamicSizes());
  auto fill =
      linalg::FillOp::create(rewriter, op.getLoc(), adaptor.getInput(), empty);
  rewriter.replaceOp(op, fill.getResults());
  return success();
}

static LogicalResult convertTensorOp(ConcatenateOp op,
                                     ConcatenateOp::Adaptor adaptor,
                                     const TypeConverter &typeConverter,
                                     ConversionPatternRewriter &rewriter) {
  auto resultType =
      cast<RankedTensorType>(typeConverter.convertType(op.getType()));
  ValueRange inputs = adaptor.getInputs();
  if (inputs.size() == 1 && inputs.front().getType() == resultType) {
    rewriter.replaceOp(op, inputs.front());
    return success();
  }
  Location loc = op.getLoc();
  int64_t dimension = op.getDimension();
  // This MLIR version bufferizes static empty concat operands into invalid
  // boundary subviews. Empty results need only their runtime shape.
  if (llvm::is_contained(resultType.getShape(), 0)) {
    SmallVector<Value> dynamicSizes;
    for (int64_t dim = 0; dim < resultType.getRank(); ++dim) {
      if (!resultType.isDynamicDim(dim)) {
        continue;
      }
      Value size = getDim(rewriter, loc, inputs.front(), dim);
      if (dim == dimension) {
        for (Value input : inputs.drop_front()) {
          Value extent = getDim(rewriter, loc, input, dim);
          size = rewriter.createOrFold<arith::AddIOp>(loc, size, extent);
        }
      }
      dynamicSizes.push_back(size);
    }
    rewriter.replaceOpWithNewOp<tensor::EmptyOp>(op, resultType, dynamicSizes);
    return success();
  }
  SmallVector<Value> nonemptyInputs;
  for (Value input : inputs) {
    auto inputType = cast<RankedTensorType>(input.getType());
    if (inputType.getDimSize(dimension) != 0) {
      nonemptyInputs.push_back(input);
    }
  }
  rewriter.replaceOpWithNewOp<tensor::ConcatOp>(op, resultType, dimension,
                                                nonemptyInputs);
  return success();
}

static LogicalResult convertTensorOp(BroadcastOp op,
                                     BroadcastOp::Adaptor adaptor,
                                     const TypeConverter &typeConverter,
                                     ConversionPatternRewriter &rewriter) {
  auto inputType = cast<RankedTensorType>(adaptor.getInput().getType());
  auto resultType =
      cast<RankedTensorType>(typeConverter.convertType(op.getType()));
  SmallVector<int64_t> broadcastDimensions;
  SmallVector<ReassociationIndices> reassociation(1);
  for (int64_t index = 0; index < inputType.getRank(); ++index) {
    int64_t inputDim = inputType.getDimSize(index);
    int64_t resultDim = resultType.getDimSize(index);
    reassociation.back().push_back(index);
    if (inputDim != resultDim) {
      broadcastDimensions.push_back(index);
      continue;
    }
    reassociation.emplace_back();
  }
  if (reassociation.size() <= 1) {
    reassociation.clear();
  } else {
    llvm::append_range(reassociation[reassociation.size() - 2],
                       reassociation.back());
    reassociation.pop_back();
  }

  Value collapsed = tensor::CollapseShapeOp::create(
      rewriter, op.getLoc(), adaptor.getInput(), reassociation);
  Value empty = tensor::EmptyOp::create(rewriter, op.getLoc(), resultType,
                                        adaptor.getDynamicSizes());
  auto broadcast = linalg::BroadcastOp::create(rewriter, op.getLoc(), collapsed,
                                               empty, broadcastDimensions);
  rewriter.replaceOp(op, broadcast.getResults());
  return success();
}

static LogicalResult convertTensorOp(ReshapeOp op, ReshapeOp::Adaptor adaptor,
                                     const TypeConverter &typeConverter,
                                     ConversionPatternRewriter &rewriter) {
  auto inputType = cast<RankedTensorType>(adaptor.getInput().getType());
  auto resultType =
      cast<RankedTensorType>(typeConverter.convertType(op.getType()));
  if (inputType == resultType && inputType.hasStaticShape()) {
    rewriter.replaceOp(op, adaptor.getInput());
    return success();
  }

  if (auto reassociation =
          getReassociationIndicesForReshape(inputType, resultType)) {
    if (inputType.getRank() > resultType.getRank()) {
      rewriter.replaceOpWithNewOp<tensor::CollapseShapeOp>(
          op, resultType, adaptor.getInput(), *reassociation);
      return success();
    }
    SmallVector<OpFoldResult> outputShape = getMixedValues(
        resultType.getShape(), adaptor.getDynamicSizes(), rewriter);
    rewriter.replaceOpWithNewOp<tensor::ExpandShapeOp>(
        op, resultType, adaptor.getInput(), *reassociation, outputShape);
    return success();
  }

  SmallVector<OpFoldResult> mixedShape = getMixedValues(
      resultType.getShape(), adaptor.getDynamicSizes(), rewriter);
  SmallVector<Value> shapeElements =
      getValueOrCreateConstantIndexOp(rewriter, op.getLoc(), mixedShape);
  Value shape =
      tensor::FromElementsOp::create(rewriter, op.getLoc(), shapeElements);
  rewriter.replaceOpWithNewOp<tensor::ReshapeOp>(op, resultType,
                                                 adaptor.getInput(), shape);
  return success();
}

static LogicalResult convertTensorOp(TransposeOp op,
                                     TransposeOp::Adaptor adaptor,
                                     const TypeConverter &typeConverter,
                                     ConversionPatternRewriter &rewriter) {
  auto resultType =
      cast<RankedTensorType>(typeConverter.convertType(op.getType()));
  SmallVector<OpFoldResult> sizes = op.getMixedResultSizes(
      rewriter, adaptor.getOperands(), /*resultNumber=*/0);
  Value empty = createEmptyTensor(rewriter, op.getLoc(), resultType, sizes);
  auto transpose =
      linalg::TransposeOp::create(rewriter, op.getLoc(), adaptor.getInput(),
                                  empty, llvm::to_vector(op.getPermutation()));
  rewriter.replaceOp(op, transpose.getResults());
  return success();
}

static LogicalResult convertTensorOp(SliceOp op, SliceOp::Adaptor adaptor,
                                     const TypeConverter &typeConverter,
                                     ConversionPatternRewriter &rewriter) {
  auto resultType =
      cast<RankedTensorType>(typeConverter.convertType(op.getType()));
  SmallVector<OpFoldResult> offsets;
  ValueRange dynamicStarts = adaptor.getDynamicStarts();
  for (int64_t start : op.getStarts()) {
    if (ShapedType::isDynamic(start)) {
      offsets.push_back(dynamicStarts.front());
      dynamicStarts = dynamicStarts.drop_front();
    } else {
      offsets.push_back(rewriter.getIndexAttr(start));
    }
  }
  SmallVector<OpFoldResult> sizes = llvm::map_to_vector(
      resultType.getShape(), [&](int64_t value) -> OpFoldResult {
        return rewriter.getIndexAttr(value);
      });
  SmallVector<OpFoldResult> strides =
      llvm::map_to_vector(op.getStrides(), [&](int64_t value) -> OpFoldResult {
        return rewriter.getIndexAttr(value);
      });
  rewriter.replaceOpWithNewOp<tensor::ExtractSliceOp>(
      op, resultType, adaptor.getInput(), offsets, sizes, strides);
  return success();
}

static LogicalResult convertTensorOp(UpdateSliceOp op,
                                     UpdateSliceOp::Adaptor adaptor,
                                     const TypeConverter &typeConverter,
                                     ConversionPatternRewriter &rewriter) {
  if (op.getDest().getType().getEncoding() ||
      op.getUpdate().getType().getEncoding()) {
    return rewriter.notifyMatchFailure(op, "encoded tensors are not supported");
  }
  auto resultType =
      cast<RankedTensorType>(typeConverter.convertType(op.getType()));
  auto updateType = cast<RankedTensorType>(adaptor.getUpdate().getType());
  if (llvm::is_contained(updateType.getShape(), 0)) {
    rewriter.replaceOp(op, adaptor.getDest());
    return success();
  }
  if (resultType.hasStaticShape() && updateType == resultType) {
    rewriter.replaceOp(op, adaptor.getUpdate());
    return success();
  }

  Location loc = op.getLoc();
  int64_t rank = resultType.getRank();
  SmallVector<OpFoldResult> offsets;
  SmallVector<OpFoldResult> sizes;
  SmallVector<OpFoldResult> strides(rank, rewriter.getIndexAttr(1));
  offsets.reserve(rank);
  sizes.reserve(rank);

  Value zero;
  auto getZero = [&]() -> Value {
    if (!zero) {
      zero = arith::ConstantIndexOp::create(rewriter, loc, 0);
    }
    return zero;
  };

  ValueRange dynamicStarts = adaptor.getDynamicStarts();
  ArrayRef<int64_t> staticStarts = op.getStarts();
  for (int64_t dim = 0; dim < rank; ++dim) {
    OpFoldResult windowSize =
        tensor::getMixedSize(rewriter, loc, adaptor.getUpdate(), dim);
    sizes.push_back(windowSize);

    int64_t rawStart = staticStarts[dim];
    int64_t destExtent = resultType.getDimSize(dim);
    int64_t updateExtent = updateType.getDimSize(dim);
    bool bothStatic = !ShapedType::isDynamic(destExtent) &&
                      !ShapedType::isDynamic(updateExtent);

    if (!ShapedType::isDynamic(rawStart)) {
      if (rawStart == 0) {
        offsets.push_back(rewriter.getIndexAttr(0));
        continue;
      }
      if (bothStatic) {
        offsets.push_back(rewriter.getIndexAttr(
            std::min<int64_t>(rawStart, destExtent - updateExtent)));
        continue;
      }
      auto [maxStart, _] = computeMaxWindowStart(
          rewriter, loc, adaptor.getDest(), dim, windowSize);
      Value startVal = arith::ConstantIndexOp::create(rewriter, loc, rawStart);
      Value clamped = arith::MinSIOp::create(rewriter, loc, startVal, maxStart);
      offsets.push_back(clamped);
      continue;
    }

    Value startVal = dynamicStarts.front();
    dynamicStarts = dynamicStarts.drop_front();
    if (bothStatic && destExtent == updateExtent) {
      offsets.push_back(rewriter.getIndexAttr(0));
      continue;
    }
    auto [maxStart, _] = computeMaxWindowStart(rewriter, loc, adaptor.getDest(),
                                               dim, windowSize);
    Value zeroVal = getZero();
    Value upperClamped =
        arith::MinSIOp::create(rewriter, loc, startVal, maxStart);
    Value clamped =
        arith::MaxSIOp::create(rewriter, loc, upperClamped, zeroVal);
    offsets.push_back(clamped);
  }

  rewriter.replaceOpWithNewOp<tensor::InsertSliceOp>(
      op, adaptor.getUpdate(), adaptor.getDest(), offsets, sizes, strides);
  return success();
}

static LogicalResult convertTensorOp(IotaOp op, IotaOp::Adaptor adaptor,
                                     const TypeConverter &typeConverter,
                                     ConversionPatternRewriter &rewriter) {
  auto resultType =
      cast<RankedTensorType>(typeConverter.convertType(op.getType()));
  Value empty = tensor::EmptyOp::create(rewriter, op.getLoc(), resultType,
                                        adaptor.getDynamicSizes());
  Value result = createParallelGeneric(
      rewriter, op.getLoc(), ValueRange(), empty,
      [&](OpBuilder &builder, Location loc, ValueRange) {
        ScalarBuilder scalar(builder, loc);
        Value index = linalg::IndexOp::create(
            builder, loc, static_cast<int64_t>(op.getDimension()));
        return scalar.scast(index, resultType.getElementType());
      });
  rewriter.replaceOp(op, result);
  return success();
}

static LogicalResult convertTensorOp(ShapeCastOp op,
                                     ShapeCastOp::Adaptor adaptor,
                                     const TypeConverter &typeConverter,
                                     ConversionPatternRewriter &rewriter) {
  auto resultType =
      cast<RankedTensorType>(typeConverter.convertType(op.getType()));
  Value input = adaptor.getInput();
  if (input.getType() == resultType) {
    rewriter.replaceOp(op, input);
    return success();
  }
  rewriter.replaceOpWithNewOp<tensor::CastOp>(op, resultType, input);
  return success();
}

static LogicalResult convertTensorOp(AssumeShapeOp op, AssumeShapeOp::Adaptor,
                                     const TypeConverter &,
                                     ConversionPatternRewriter &rewriter) {
  rewriter.eraseOp(op);
  return success();
}

static LogicalResult convertTensorOp(BitcastOp op, BitcastOp::Adaptor adaptor,
                                     const TypeConverter &typeConverter,
                                     ConversionPatternRewriter &rewriter) {
  auto resultType =
      cast<RankedTensorType>(typeConverter.convertType(op.getType()));
  Value src = adaptor.getSrc();
  if (src.getType() == resultType) {
    rewriter.replaceOp(op, src);
    return success();
  }
  Location loc = op.getLoc();
  SmallVector<OpFoldResult> sizes = tensor::getMixedSizes(rewriter, loc, src);
  Value empty = createEmptyTensor(rewriter, loc, resultType, sizes);
  Type resultElementType = resultType.getElementType();
  Value result = createParallelGeneric(
      rewriter, loc, ValueRange{src}, empty,
      [&](OpBuilder &builder, Location bodyLoc, ValueRange args) {
        return arith::BitcastOp::create(builder, bodyLoc, resultElementType,
                                        args[0]);
      });
  rewriter.replaceOp(op, result);
  return success();
}

namespace {
struct SliceSpec {
  SmallVector<OpFoldResult> offsets;
  SmallVector<OpFoldResult> sizes;
  SmallVector<OpFoldResult> strides;
};
} // namespace

static SliceSpec buildRankReducingSliceSpec(OpBuilder &builder,
                                            RankedTensorType type, int64_t dim,
                                            Value idx) {
  SliceSpec spec;
  spec.offsets.assign(type.getRank(), builder.getIndexAttr(0));
  spec.offsets[dim] = idx;
  spec.sizes =
      llvm::map_to_vector(type.getShape(), [&](int64_t extent) -> OpFoldResult {
        return builder.getIndexAttr(extent);
      });
  spec.sizes[dim] = builder.getIndexAttr(1);
  spec.strides.assign(type.getRank(), builder.getIndexAttr(1));
  return spec;
}

static LogicalResult convertTensorOp(ScanSliceOp op,
                                     ScanSliceOp::Adaptor adaptor,
                                     const TypeConverter &typeConverter,
                                     ConversionPatternRewriter &rewriter) {
  Location loc = op.getLoc();
  SmallVector<Type> resultTypes;
  if (failed(typeConverter.convertTypes(op.getResultTypes(), resultTypes))) {
    return failure();
  }

  int64_t scanExtent = op.getScanExtent();
  Value lb = arith::ConstantIndexOp::create(rewriter, loc, 0);
  Value ub = arith::ConstantIndexOp::create(rewriter, loc, scanExtent);
  Value step = arith::ConstantIndexOp::create(rewriter, loc, 1);
  Value lastIdx;
  if (op.getReverse()) {
    lastIdx = arith::ConstantIndexOp::create(rewriter, loc, scanExtent - 1);
  }

  SmallVector<Value> initArgs;
  initArgs.reserve(resultTypes.size());
  initArgs.push_back(adaptor.getInputs().front());
  for (Type resultType : ArrayRef<Type>(resultTypes).drop_front()) {
    Value empty = tensor::EmptyOp::create(
        rewriter, loc, cast<RankedTensorType>(resultType), ValueRange{});
    initArgs.push_back(empty);
  }

  auto forOp = scf::ForOp::create(rewriter, loc, lb, ub, step, initArgs);
  Block *loopBody = forOp.getBody();
  rewriter.setInsertionPointToStart(loopBody);

  Value iv = forOp.getInductionVar();
  Value scanIdx = iv;
  if (op.getReverse()) {
    scanIdx = arith::SubIOp::create(rewriter, loc, lastIdx, iv);
  }

  SmallVector<Value> bodyArgValues;
  bodyArgValues.reserve(adaptor.getInputs().size());
  bodyArgValues.push_back(forOp.getRegionIterArg(0));
  Block *srcBlock = &op.getBody().front();
  bool passthroughCarry =
      op.getBodyTerminator().getOperand(0) == srcBlock->getArgument(0);
  for (auto [index, scannedInput] :
       llvm::enumerate(adaptor.getInputs().drop_front())) {
    auto inputType = cast<RankedTensorType>(scannedInput.getType());
    int64_t scanDim = op.getScanDimensions()[index];
    auto sliceType = cast<RankedTensorType>(
        typeConverter.convertType(srcBlock->getArgument(index + 1).getType()));
    SliceSpec spec =
        buildRankReducingSliceSpec(rewriter, inputType, scanDim, scanIdx);
    Value slice =
        tensor::ExtractSliceOp::create(rewriter, loc, sliceType, scannedInput,
                                       spec.offsets, spec.sizes, spec.strides);
    bodyArgValues.push_back(slice);
  }

  if (failed(rewriter.convertRegionTypes(&op.getBody(), typeConverter))) {
    return failure();
  }
  // Re-fetch the entry block because convertRegionTypes may replace it.
  srcBlock = &op.getBody().front();
  rewriter.inlineBlockBefore(srcBlock, loopBody, loopBody->end(),
                             bodyArgValues);

  auto yieldOp = cast<YieldOp>(loopBody->getTerminator());
  Location yieldLoc = yieldOp.getLoc();
  rewriter.setInsertionPoint(yieldOp);

  auto convertYieldOperand = [&](Value value, Type expectedType) -> Value {
    if (value.getType() == expectedType) {
      return value;
    }
    return typeConverter.materializeTargetConversion(rewriter, yieldLoc,
                                                     expectedType, value);
  };

  SmallVector<Value> scfYieldOperands(resultTypes.size());
  // Emit history inserts before overwriting the carry iter_arg so side
  // outputs that read the incoming carry (such as exclusive scans) do not
  // conflict with the in-place carry copy during bufferization.
  for (auto [index, outDim] : llvm::enumerate(op.getOutputDimensions())) {
    Value rawSideOut = yieldOp.getOperand(index + 1);
    Type sideOutType = typeConverter.convertType(rawSideOut.getType());
    Value sideOut = convertYieldOperand(rawSideOut, sideOutType);
    Value history = forOp.getRegionIterArg(index + 1);
    auto histType = cast<RankedTensorType>(history.getType());
    SliceSpec spec =
        buildRankReducingSliceSpec(rewriter, histType, outDim, scanIdx);
    Value updatedHistory =
        tensor::InsertSliceOp::create(rewriter, yieldLoc, sideOut, history,
                                      spec.offsets, spec.sizes, spec.strides);
    scfYieldOperands[index + 1] = updatedHistory;
  }

  Value carryIterArg = forOp.getRegionIterArg(0);
  if (passthroughCarry) {
    scfYieldOperands[0] = carryIterArg;
  } else {
    Value nextCarry =
        convertYieldOperand(yieldOp.getOperand(0), resultTypes[0]);
    // Write the next carry into the carry iter_arg destination so
    // one-shot-bufferize sees yield operand #0 as equivalent to iter_arg #0.
    if (nextCarry != carryIterArg) {
      nextCarry =
          linalg::CopyOp::create(rewriter, yieldLoc, nextCarry, carryIterArg)
              .getResult(0);
    }
    scfYieldOperands[0] = nextCarry;
  }

  rewriter.replaceOpWithNewOp<scf::YieldOp>(yieldOp, scfYieldOperands);
  rewriter.replaceOp(op, forOp.getResults());
  return success();
}

static Value createReductionIdentity(OpBuilder &builder, Location loc,
                                     Type type, ReductionMode mode) {
  ScalarBuilder scalar(builder, loc);
  if (mode == ReductionMode::add) {
    return scalar.constant(type, 0);
  }
  if (mode == ReductionMode::mul) {
    return scalar.constant(type, 1);
  }
  if (auto floatType = dyn_cast<FloatType>(type)) {
    const llvm::fltSemantics &semantics = floatType.getFloatSemantics();
    bool negative = mode != ReductionMode::min;
    APFloat value = APFloat::semanticsHasInf(semantics)
                        ? APFloat::getInf(semantics, negative)
                        : APFloat::getLargest(semantics, negative);
    return arith::ConstantOp::create(builder, loc,
                                     builder.getFloatAttr(floatType, value));
  }
  auto integerType = cast<IntegerType>(type);
  unsigned width = integerType.getWidth();
  APInt value =
      mode == ReductionMode::min
          ? (integerType.isUnsigned() ? APInt::getMaxValue(width)
                                      : APInt::getSignedMaxValue(width))
          : (integerType.isUnsigned() ? APInt::getMinValue(width)
                                      : APInt::getSignedMinValue(width));
  return arith::ConstantOp::create(
      builder, loc,
      builder.getIntegerAttr(getSignlessType(integerType), value));
}

static ScalarCombiner toScalarCombiner(ReductionMode mode) {
  switch (mode) {
  case ReductionMode::mul:
    return ScalarCombiner::Mul;
  case ReductionMode::min:
    return ScalarCombiner::Min;
  case ReductionMode::max:
    return ScalarCombiner::Max;
  default:
    return ScalarCombiner::Add;
  }
}

namespace {
class TensorOpConversion final : public ConversionPattern {
public:
  TensorOpConversion(const TypeConverter &typeConverter, StringRef rootName,
                     MLIRContext *context)
      : ConversionPattern(typeConverter, rootName, /*benefit=*/1, context) {}

  LogicalResult
  matchAndRewrite(Operation *op, ArrayRef<Value> operands,
                  ConversionPatternRewriter &rewriter) const override {
    auto dispatch = [&](auto typedOp) -> LogicalResult {
      using OpTy = decltype(typedOp);
      return convertTensorOp(typedOp, typename OpTy::Adaptor(operands, typedOp),
                             *getTypeConverter(), rewriter);
    };
    return llvm::TypeSwitch<Operation *, LogicalResult>(op)
        .Case<GraphOp, ResultsOp, ConstantOp, DimOp, ToIndexOp, FromIndexOp,
              SplatOp, ConcatenateOp, BroadcastOp, ReshapeOp, TransposeOp,
              SliceOp, UpdateSliceOp, IotaOp, ShapeCastOp, AssumeShapeOp,
              BitcastOp, ScanSliceOp>(dispatch)
        .Default([](Operation *) { return failure(); });
  }
};

class ReductionOpConversion final : public ConversionPattern {
public:
  ReductionOpConversion(const TypeConverter &typeConverter, StringRef rootName,
                        MLIRContext *context)
      : ConversionPattern(typeConverter, rootName, /*benefit=*/1, context) {}

  LogicalResult
  matchAndRewrite(Operation *rawOp, ArrayRef<Value> operands,
                  ConversionPatternRewriter &rewriter) const override {
    auto op = cast<IterationDomainOpInterface>(rawOp);
    auto builtin = dyn_cast<ReduceOp>(rawOp);
    auto custom = dyn_cast<ReduceUDOp>(rawOp);
    assert((builtin || custom) && "expected reduce or reduce_ud op");
    ReductionMode mode =
        builtin ? builtin.getReductionMode() : ReductionMode::customize;
    if (builtin && mode == ReductionMode::customize) {
      return rewriter.notifyMatchFailure(
          rawOp, "custom reductions use nv_tensor_ir.reduce_ud");
    }
    if (builtin && !builtin.isPrimitiveReduction()) {
      return rewriter.notifyMatchFailure(
          rawOp, "requires tir-expand-ops to decompose the reduction mode");
    }
    Type sourceType =
        cast<RankedTensorType>(rawOp->getResult(0).getType()).getElementType();
    if (builtin &&
        (builtin.getInput().getType().getElementType() != sourceType ||
         getEvaluationElementType(builtin) != sourceType)) {
      return rewriter.notifyMatchFailure(
          rawOp, "requires tir-expand-ops to materialize the compute type");
    }

    // Refine compatible input shapes to the same static dimensions for Linalg.
    // Inputs index the loops in order.
    SmallVector<Value> inputs(operands);
    SmallVector<int64_t> shape = op.getStaticLoopRanges();
    for (Value &input : inputs) {
      auto type = cast<RankedTensorType>(input.getType());
      auto mergedType = type.clone(shape);
      if (type != mergedType) {
        input = tensor::CastOp::create(rewriter, rawOp->getLoc(), mergedType,
                                       input);
      }
    }
    SmallVector<Value> inits;
    SmallVector<Type> resultTypes;
    for (OpResult result : rawOp->getResults()) {
      auto resultType = cast<RankedTensorType>(
          getTypeConverter()->convertType(result.getType()));
      SmallVector<OpFoldResult> sizes =
          op.getMixedResultSizes(rewriter, operands, result.getResultNumber());
      Value empty =
          createEmptyTensor(rewriter, rawOp->getLoc(), resultType, sizes);
      Value identity;
      if (builtin) {
        identity = createReductionIdentity(rewriter, rawOp->getLoc(),
                                           sourceType, mode);
      } else {
        identity = arith::ConstantOp::create(
            rewriter, rawOp->getLoc(),
            getSignlessConstant(cast<TypedAttr>(
                custom.getIdentity()[result.getResultNumber()])));
      }
      Value init =
          linalg::FillOp::create(rewriter, rawOp->getLoc(), identity, empty)
              .getResult(0);
      inits.push_back(init);
      resultTypes.push_back(resultType);
    }
    auto reduce = linalg::GenericOp::create(
        rewriter, rawOp->getLoc(), resultTypes, inputs, inits,
        op.getIterationDomainMaps(), op.getLoopIteratorTypes(),
        [&](OpBuilder &builder, Location loc, ValueRange args) {
          SmallVector<Value> yielded;
          if (builtin) {
            Value result = buildScalarCombiner(
                builder, loc, toScalarCombiner(mode), args[1], args[0],
                builtin.getInput().getType().getElementType());
            yielded.push_back(result);
          } else {
            unsigned count = custom.getNumResults();
            SmallVector<Value> regionArgs;
            regionArgs.reserve(args.size());
            llvm::append_range(regionArgs, args.drop_front(count));
            llvm::append_range(regionArgs, args.take_front(count));
            yielded = cloneScalarRegion(builder, custom.getBody().front(),
                                        regionArgs);
          }
          linalg::YieldOp::create(builder, loc, yielded);
        });
    SmallVector<Value> results(reduce.getResults());
    rewriter.replaceOp(rawOp, results);
    return success();
  }
};

class ContractionOpConversion final : public ConversionPattern {
public:
  ContractionOpConversion(const TypeConverter &typeConverter,
                          StringRef rootName, MLIRContext *context)
      : ConversionPattern(typeConverter, rootName, /*benefit=*/1, context) {}

  LogicalResult
  matchAndRewrite(Operation *op, ArrayRef<Value> operands,
                  ConversionPatternRewriter &rewriter) const override {
    auto matmul = dyn_cast<MatmulOp>(op);
    auto contraction = dyn_cast<ContractionOp>(op);
    assert((matmul || contraction) && "expected matmul or contraction op");
    auto iterOp = cast<IterationDomainOpInterface>(op);
    auto resultType = cast<RankedTensorType>(
        getTypeConverter()->convertType(op->getResult(0).getType()));
    Value inputs[] = {operands[0], operands[1]};
    Type lhsElemType =
        cast<RankedTensorType>(op->getOperand(0).getType()).getElementType();
    Type rhsElemType =
        cast<RankedTensorType>(op->getOperand(1).getType()).getElementType();
    if (contraction && lhsElemType != rhsElemType) {
      return rewriter.notifyMatchFailure(
          op, "contraction inputs must have the same element type");
    }

    SmallVector<AffineMap> maps = iterOp.getIterationDomainMaps();
    bool hasAcc = operands.size() > 2;
    if (hasAcc) {
      maps.erase(maps.begin() + 2);
    }
    Value init = hasAcc ? operands[2] : Value{};
    if (!init) {
      SmallVector<OpFoldResult> sizes =
          iterOp.getMixedResultSizes(rewriter, operands, /*resultNumber=*/0);
      Value empty =
          createEmptyTensor(rewriter, op->getLoc(), resultType, sizes);
      ScalarBuilder scalar(rewriter, op->getLoc());
      Value zero = scalar.constant(resultType.getElementType(), 0);
      init = linalg::FillOp::create(rewriter, op->getLoc(), zero, empty)
                 .getResult(0);
    }
    InputPrecision inputPrecision =
        matmul ? matmul.getInputPrecision() : contraction.getInputPrecision();
    if (matmul && inputPrecision == InputPrecision::IEEE &&
        !isa<IntegerType>(lhsElemType) &&
        !isa<IntegerType>(resultType.getElementType()) &&
        resultType.getRank() <= 3) {
      // Named matmuls support at most one batch dimension and floating-point
      // accumulation. Integer MMA requires the scalar saturation semantics,
      // and tf32 requires rounding f32 operands before multiplication.
      if (resultType.getRank() == 2) {
        rewriter.replaceOpWithNewOp<linalg::MatmulOp>(op, ValueRange(inputs),
                                                      ValueRange{init});
      } else {
        rewriter.replaceOpWithNewOp<linalg::BatchMatmulOp>(
            op, ValueRange(inputs), ValueRange{init});
      }
      return success();
    }
    auto generic = linalg::GenericOp::create(
        rewriter, op->getLoc(), TypeRange{resultType}, ValueRange(inputs),
        ValueRange{init}, maps, iterOp.getLoopIteratorTypes(),
        [&](OpBuilder &builder, Location loc, ValueRange args) {
          Value sum = buildMmaScalar(builder, loc, args[0], args[1], args[2],
                                     lhsElemType, rhsElemType, inputPrecision);
          linalg::YieldOp::create(builder, loc, sum);
        });
    rewriter.replaceOp(op, generic.getResults());
    return success();
  }
};

using SupportedPointwiseOps =
    std::tuple<AbsOp, AddOp, AddSquareOp, Atan2Op, BinarySelectOp, CeilOp,
               CmpOp, CosOp, CoshOp, DivOp, ErfOp, ExpOp, Exp2Op, FloorOp,
               FmaOp, LogOp, Log2Op, AndOp, NotOp, OrOp, MaxOp, MinOp, ModOp,
               MulOp, MulHighOp, NegOp, NegIOp, PowOp, ReciprocalOp, ReluFwdOp,
               RemOp, RsqrtOp, SinOp, SinhOp, SqrtOp, SubOp, TanOp, TanhFwdOp,
               ConvertOp, XorOp, ShiftLeftOp, ShiftRightOp>;

using SupportedTensorOps =
    std::tuple<GraphOp, ResultsOp, ConstantOp, DimOp, ToIndexOp, FromIndexOp,
               SplatOp, ConcatenateOp, BroadcastOp, ReshapeOp, TransposeOp,
               SliceOp, UpdateSliceOp, IotaOp, ShapeCastOp, AssumeShapeOp,
               BitcastOp, ScanSliceOp>;
} // namespace

template <typename... OpTys>
static constexpr std::array<StringLiteral, sizeof...(OpTys)>
getOpNames(std::tuple<OpTys...> *) {
  return {OpTys::getOperationName()...};
}

template <typename PatternTy>
static void
addRootPatterns(RewritePatternSet &patterns, const TypeConverter &typeConverter,
                ConversionTarget &target, ArrayRef<StringLiteral> opNames) {
  MLIRContext *context = patterns.getContext();
  for (StringRef name : opNames) {
    target.addIllegalOp(OperationName(name, context));
    patterns.add<PatternTy>(typeConverter, name, context);
  }
}

namespace {
class TensorToLinalgConversionPass
    : public nv_tensor_ir::impl::TensorToLinalgConversionPassBase<
          TensorToLinalgConversionPass> {
public:
  using TensorToLinalgConversionPassBase::TensorToLinalgConversionPassBase;

  void runOnOperation() override {
    WalkResult result = getOperation()->walk([&](DynamicDimsOpInterface op) {
      return failed(nv_tensor_ir::detail::verifyDynamicDimsOpInterface(
                 op.getOperation()))
                 ? WalkResult::interrupt()
                 : WalkResult::advance();
    });
    if (result.wasInterrupted()) {
      return signalPassFailure();
    }
    MLIRContext *context = &getContext();
    TypeConverter typeConverter;
    typeConverter.addConversion(getSignlessType);
    // Preserve the boundary to operations outside this pass's conversion
    // contract, whose TensorIR integer types must remain unchanged.
    auto materialize = [](OpBuilder &builder, Type type, ValueRange inputs,
                          Location loc) -> Value {
      return UnrealizedConversionCastOp::create(builder, loc, type, inputs)
          .getResult(0);
    };
    typeConverter.addSourceMaterialization(materialize);
    typeConverter.addTargetMaterialization(materialize);

    ConversionTarget target(*context);
    target.addLegalDialect<arith::ArithDialect, func::FuncDialect,
                           linalg::LinalgDialect, math::MathDialect,
                           scf::SCFDialect, tensor::TensorDialect>();
    target.addLegalOp<ModuleOp, UnrealizedConversionCastOp>();
    target.addDynamicallyLegalOp<func::FuncOp>([&](func::FuncOp op) {
      return typeConverter.isSignatureLegal(op.getFunctionType()) &&
             typeConverter.isLegal(&op.getBody());
    });
    target.addDynamicallyLegalOp<func::CallOp, func::ReturnOp>(
        [&](Operation *op) { return typeConverter.isLegal(op); });
    // tir-expand-ops expands composite operations.
    for (StringRef name : getExpandedCompositeOpNames()) {
      target.addIllegalOp(OperationName(name, context));
    }

    RewritePatternSet patterns(context);
    constexpr auto pointwiseOpNames =
        getOpNames(static_cast<SupportedPointwiseOps *>(nullptr));
    constexpr auto tensorOpNames =
        getOpNames(static_cast<SupportedTensorOps *>(nullptr));
    constexpr StringLiteral reductionOpNames[] = {
        ReduceOp::getOperationName(), ReduceUDOp::getOperationName()};
    constexpr StringLiteral contractionOpNames[] = {
        MatmulOp::getOperationName(), ContractionOp::getOperationName()};
    addRootPatterns<PointwiseOpConversion>(patterns, typeConverter, target,
                                           pointwiseOpNames);
    addRootPatterns<TensorOpConversion>(patterns, typeConverter, target,
                                        tensorOpNames);
    addRootPatterns<ReductionOpConversion>(patterns, typeConverter, target,
                                           reductionOpNames);
    addRootPatterns<ContractionOpConversion>(patterns, typeConverter, target,
                                             contractionOpNames);
    populateGatherScatterToLinalgPatterns(patterns, typeConverter, target);
    populateFunctionOpInterfaceTypeConversionPattern<func::FuncOp>(
        patterns, typeConverter);
    populateCallOpTypeConversionPattern(patterns, typeConverter);
    populateReturnOpTypeConversionPattern(patterns, typeConverter);

    if (failed(applyPartialConversion(getOperation(), target,
                                      std::move(patterns)))) {
      signalPassFailure();
      return;
    }

    SmallVector<UnrealizedConversionCastOp> casts;
    getOperation()->walk(
        [&](UnrealizedConversionCastOp castOp) { casts.push_back(castOp); });
    reconcileUnrealizedCasts(casts);
  }
};
} // namespace
