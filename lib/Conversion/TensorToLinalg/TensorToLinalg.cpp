// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/// Lower the public, portable TensorIR operation subset to tensor-semantics
/// Linalg and Tensor operations.

#include "tensor_ir/Conversion/TensorToLinalg/TensorToLinalg.h"

#include "tensor_ir/Analysis/ShapeOracle.h"
#include "tensor_ir/Dialect/TensorIR.h" // IWYU pragma: keep
#include "tensor_ir/Utils/Utils.h"

#include "mlir/Analysis/TopologicalSortUtils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Func/Transforms/FuncConversions.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/ReshapeOpsUtils.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/Transforms/DialectConversion.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"

#include "ScalarBuilder.h"

namespace mlir::nv_tensor_ir {

#define GEN_PASS_DEF_TENSORTOLINALGCONVERSIONPASS
#include "tensor_ir/Conversion/TensorToLinalg/Passes.h.inc"
} // namespace mlir::nv_tensor_ir

using namespace mlir;
using namespace mlir::nv_tensor_ir;

static Value getDim(OpBuilder &builder, Location loc, Value tensor,
                    int64_t dim) {
  return tensor::DimOp::create(builder, loc, tensor, dim);
}

/// Creates an empty tensor of `resultType` whose dynamic dimensions take their
/// extents from `sizes`.
static Value createEmptyTensor(OpBuilder &builder, Location loc,
                               RankedTensorType resultType,
                               ArrayRef<OpFoldResult> sizes) {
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

/// Model MMA with widened products. Integer accumulation uses MmaIOp's default
/// signed saturation; floating-point arithmetic is a portable reference, not a
/// bit-exact reproduction of hardware MMA's intermediate precision or ordering.
static Value buildMmaScalar(OpBuilder &builder, Location loc, Value lhs,
                            Value rhs, Value accumulator, Type lhsType,
                            Type rhsType) {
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
  Value product = scalar.mul(convertedLhs, convertedRhs);
  return scalar.add(accumulator, product);
}

static Value buildSigmoid(ScalarBuilder &scalar, Value input) {
  Value one = scalar.constant(input.getType(), 1);
  Value neg = scalar.neg(input);
  Value exp = scalar.exp(neg);
  Value denominator = scalar.add(one, exp);
  return scalar.sdiv(one, denominator);
}

static Value buildSelectPositive(ScalarBuilder &scalar, Value input,
                                 Value positive, Value nonPositive) {
  Value zero = scalar.constant(input.getType(), 0);
  Value predicate = scalar.sgt(input, zero);
  return scalar.select(predicate, positive, nonPositive);
}

/// Scalar callback factories defer IR emission until their TypeSwitch case matches.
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
      .Case<CeilOp>(unaryScalar(scalar, values, &ScalarBuilder::ceil))
      .Case<CosOp>(unaryScalar(scalar, values, &ScalarBuilder::cos))
      .Case<CoshOp>(unaryScalar(scalar, values, &ScalarBuilder::cosh))
      .Case<Exp2Op>([&](Exp2Op op) {
        return FailureOr<Value>(scalar.exp2(values[0], op.getFtz()));
      })
      .Case<ExpOp>(unaryScalar(scalar, values, &ScalarBuilder::exp))
      .Case<FloorOp>(unaryScalar(scalar, values, &ScalarBuilder::floor))
      .Case<LogOp>(unaryScalar(scalar, values, &ScalarBuilder::log))
      .Case<Log2Op>(unaryScalar(scalar, values, &ScalarBuilder::log2))
      .Case<NegIOp>([&](NegIOp op) {
        Value zero = scalar.constant(values[0].getType(), 0);
        auto overflow = op.getOverflow() == IntegerOverflow::NONE
                            ? arith::IntegerOverflowFlags::none
                            : arith::IntegerOverflowFlags::nsw;
        Value result =
            arith::SubIOp::create(builder, loc, zero, values[0], overflow);
        return FailureOr<Value>(result);
      })
      .Case<NegOp>(unaryScalar(scalar, values, &ScalarBuilder::neg))
      .Case<RsqrtOp>(unaryScalar(scalar, values, &ScalarBuilder::rsqrt))
      .Case<SinOp>(unaryScalar(scalar, values, &ScalarBuilder::sin))
      .Case<SinhOp>(unaryScalar(scalar, values, &ScalarBuilder::sinh))
      .Case<SqrtOp>(unaryScalar(scalar, values, &ScalarBuilder::sqrt))
      .Case<TanOp>(unaryScalar(scalar, values, &ScalarBuilder::tan))
      .Case<ErfOp>(unaryScalar(scalar, values, &ScalarBuilder::erf))
      .Case<TanhFwdOp>(unaryScalar(scalar, values, &ScalarBuilder::tanh))
      .Case<Atan2Op>(binaryScalar(scalar, values, &ScalarBuilder::atan2))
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
      .Case<OrOp>(binaryScalar(scalar, values, &ScalarBuilder::_or))
      .Case<XorOp>(binaryScalar(scalar, values, &ScalarBuilder::_xor))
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
      .Case<ReluBwdOp>([&](auto) {
        Value zero = scalar.constant(resultType, 0);
        return FailureOr<Value>(
            buildSelectPositive(scalar, values[0], values[1], zero));
      })
      .Case<SigmoidBwdOp>([&](auto) {
        Value one = scalar.constant(resultType, 1);
        Value sigmoid = buildSigmoid(scalar, values[0]);
        Value oneMinusSigmoid = scalar.sub(one, sigmoid);
        Value derivative = scalar.mul(sigmoid, oneMinusSigmoid);
        return FailureOr<Value>(scalar.mul(values[1], derivative));
      })
      .Case<TanhBwdOp>([&](auto) {
        Value one = scalar.constant(resultType, 1);
        Value tanh = scalar.tanh(values[0]);
        Value tanhSquared = scalar.mul(tanh, tanh);
        Value derivative = scalar.sub(one, tanhSquared);
        return FailureOr<Value>(scalar.mul(values[1], derivative));
      })
      .Case<GeluBwdOp>([&](auto) {
        constexpr double kInverseSqrtTwo = 0.70710678118654752440;
        constexpr double kInverseSqrtTwoPi = 0.39894228040143267794;
        Value half = scalar.constant(resultType, 0.5);
        Value one = scalar.constant(resultType, 1);
        Value invSqrtTwo = scalar.constant(resultType, kInverseSqrtTwo);
        Value invSqrtTwoPi = scalar.constant(resultType, kInverseSqrtTwoPi);
        Value scaled = scalar.mul(values[0], invSqrtTwo);
        Value erf = scalar.erf(scaled);
        Value onePlusErf = scalar.add(one, erf);
        Value cdf = scalar.mul(half, onePlusErf);
        Value squared = scalar.mul(values[0], values[0]);
        Value exponent = scalar.mul(half, squared);
        exponent = scalar.neg(exponent);
        Value density = scalar.exp(exponent);
        density = scalar.mul(values[0], density);
        density = scalar.mul(density, invSqrtTwoPi);
        Value derivative = scalar.add(cdf, density);
        return FailureOr<Value>(scalar.mul(values[1], derivative));
      })
      .Case<GeluApproxTanhBwdOp>([&](auto) {
        Value half = scalar.constant(resultType, 0.5);
        Value one = scalar.constant(resultType, 1);
        Value scale = scalar.constant(resultType, 0.7978845608028654);
        Value coefficient = scalar.constant(resultType, 0.044715);
        Value threeCoefficient = scalar.constant(resultType, 0.134145);
        Value squared = scalar.mul(values[0], values[0]);
        Value cubed = scalar.mul(squared, values[0]);
        Value scaledCube = scalar.mul(coefficient, cubed);
        Value polynomial = scalar.add(values[0], scaledCube);
        Value tanhInput = scalar.mul(scale, polynomial);
        Value tanh = scalar.tanh(tanhInput);
        Value tanhSquared = scalar.mul(tanh, tanh);
        Value tanhDerivative = scalar.sub(one, tanhSquared);
        Value scaledSquared = scalar.mul(threeCoefficient, squared);
        Value polynomialDerivative = scalar.add(one, scaledSquared);
        Value tanhInputDerivative = scalar.mul(scale, polynomialDerivative);
        Value product = scalar.mul(tanhDerivative, tanhInputDerivative);
        product = scalar.mul(values[0], product);
        Value onePlusTanh = scalar.add(one, tanh);
        Value derivativeSum = scalar.add(onePlusTanh, product);
        Value derivative = scalar.mul(half, derivativeSum);
        return FailureOr<Value>(scalar.mul(values[1], derivative));
      })
      .Case<SoftplusBwdOp>([&](SoftplusBwdOp op) {
        Value beta =
            scalar.constant(resultType, op.getBeta().convertToDouble());
        Value betaInput = scalar.mul(beta, values[0]);
        Value sigmoid = buildSigmoid(scalar, betaInput);
        return FailureOr<Value>(scalar.mul(values[1], sigmoid));
      })
      .Case<SwishBwdOp>([&](SwishBwdOp op) {
        Value one = scalar.constant(resultType, 1);
        Value beta =
            scalar.constant(resultType, op.getBeta().convertToDouble());
        Value betaInput = scalar.mul(beta, values[0]);
        Value sigmoid = buildSigmoid(scalar, betaInput);
        Value oneMinusSigmoid = scalar.sub(one, sigmoid);
        Value sigmoidDerivative = scalar.mul(sigmoid, oneMinusSigmoid);
        Value derivative = scalar.mul(betaInput, sigmoidDerivative);
        derivative = scalar.add(sigmoid, derivative);
        return FailureOr<Value>(scalar.mul(values[1], derivative));
      })
      .Case<EluBwdOp>([&](EluBwdOp op) {
        Value one = scalar.constant(resultType, 1);
        Value beta =
            scalar.constant(resultType, op.getBeta().convertToDouble());
        Value exp = scalar.exp(values[0]);
        Value negativeDerivative = scalar.mul(beta, exp);
        Value derivative =
            buildSelectPositive(scalar, values[0], one, negativeDerivative);
        return FailureOr<Value>(scalar.mul(values[1], derivative));
      })
      .Default([&](Operation *) -> FailureOr<Value> { return failure(); });
}

static Value createParallelGeneric(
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

/// Supplies the extents of dynamic splats in the graph body that omit them,
/// computed from graph arguments.
static LogicalResult materializeOmittedSplatSizes(GraphOp graph) {
  SmallVector<SplatOp> splats;
  for (auto op : graph.getBody()->getOps<SplatOp>()) {
    if (!op.getType().hasStaticShape() && op.getDynamicSizes().empty()) {
      splats.push_back(op);
    }
  }
  if (splats.empty()) {
    return success();
  }

  ShapeOracle oracle(graph);
  if (failed(oracle.verify())) {
    return failure();
  }
  SmallVector<SmallVector<PolyExpr>> shapes;
  for (SplatOp op : splats) {
    FailureOr<SmallVector<PolyExpr>> shape = oracle.getShape(op.getResult());
    if (failed(shape)) {
      return op.emitOpError("cannot determine the result extents");
    }
    shapes.push_back(std::move(*shape));
  }

  // Materialization only inserts computations of graph arguments, so the
  // oracle stays valid until every splat has its sizes.
  OpBuilder builder = OpBuilder::atBlockBegin(graph.getBody());
  MaterializationCache cache;
  SmallVector<SmallVector<Value>> sizes;
  for (auto [op, shape] : llvm::zip_equal(splats, shapes)) {
    SmallVector<Value> &opSizes = sizes.emplace_back();
    for (auto [dim, extent] : llvm::enumerate(shape)) {
      if (!op.getType().isDynamicDim(dim)) {
        continue;
      }
      FailureOr<OpFoldResult> size =
          oracle.materialize(builder, op.getLoc(), extent, cache);
      if (failed(size)) {
        return op.emitOpError() << "cannot express dimension " << dim
                                << " using graph arguments";
      }
      opSizes.push_back(
          getValueOrCreateConstantIndexOp(builder, op.getLoc(), *size));
    }
  }
  for (auto [op, opSizes] : llvm::zip_equal(splats, sizes)) {
    op.getDynamicSizesMutable().assign(opSizes);
  }
  return success();
}

namespace {
template <typename OpTy>
class PointwiseOpConversion : public OpConversionPattern<OpTy> {
public:
  using OpConversionPattern<OpTy>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(OpTy op, typename OpTy::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto resultType = cast<RankedTensorType>(
        this->getTypeConverter()->convertType(op->getResult(0).getType()));
    if constexpr (std::is_same_v<OpTy, PowOp>) {
      Type elementType = op.getType().getElementType();
      if (isUnsignedInteger(elementType) &&
          elementType.getIntOrFloatBitWidth() > 32) {
        return rewriter.notifyMatchFailure(
            op, "unsigned integer pow supports input widths up to 32 bits");
      }
    }
    Type elementType = getElementTypeOrSelf(op->getOperand(0).getType());
    if (elementType != getEvaluationElementType(op.getOperation())) {
      return rewriter.notifyMatchFailure(
          op, "requires tir-expand-ops to materialize the evaluation type");
    }
    SmallVector<Value> inputs(adaptor.getOperands());
    Value empty = createEmptyTensor(
        rewriter, op.getLoc(), resultType,
        op.getMixedResultSizes(rewriter, inputs, /*resultNumber=*/0));

    // Creating the destination does not change the source op or its types.
    Type evaluationType = elementType;
    if (auto power = dyn_cast<PowOp>(op.getOperation());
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
        rewriter, op.getLoc(), inputs, empty,
        [&](OpBuilder &builder, Location loc, ValueRange args) -> Value {
          SmallVector<Value> scalarArgs;
          for (Value arg : args) {
            if (arg.getType() == elementType && evaluationType != elementType) {
              arg = arith::ExtFOp::create(builder, loc, evaluationType, arg);
            }
            scalarArgs.push_back(arg);
          }
          FailureOr<Value> scalar = buildPointwiseScalar(
              op.getOperation(), scalarArgs, builder, loc, scalarResultType);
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

class GraphOpConversion : public OpConversionPattern<GraphOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(GraphOp op, OpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!sortTopologically(op.getBody())) {
      return op.emitError("cannot convert a graph with cyclic dependencies");
    }

    auto function =
        func::FuncOp::create(rewriter, op.getLoc(), op.getSymName(),
                             cast<FunctionType>(getTypeConverter()->convertType(
                                 op.getFunctionType())));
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
    if (failed(rewriter.convertRegionTypes(&function.getBody(),
                                           *getTypeConverter()))) {
      return failure();
    }
    rewriter.eraseOp(op);
    return success();
  }
};

class ResultsOpConversion : public OpConversionPattern<ResultsOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ResultsOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<func::ReturnOp>(op, adaptor.getResults());
    return success();
  }
};

class ConstantOpConversion : public OpConversionPattern<ConstantOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ConstantOp op, OpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<arith::ConstantOp>(
        op, getSignlessConstant(op.getValue()));
    return success();
  }
};

class DimOpConversion : public OpConversionPattern<DimOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(DimOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<tensor::DimOp>(
        op, adaptor.getInput(), static_cast<int64_t>(op.getIndex()));
    return success();
  }
};

class ToIndexOpConversion : public OpConversionPattern<ToIndexOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ToIndexOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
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
};

class FromIndexOpConversion : public OpConversionPattern<FromIndexOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(FromIndexOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    RankedTensorType srcResultType = op.getResult().getType();
    auto resultType =
        cast<RankedTensorType>(getTypeConverter()->convertType(srcResultType));
    Type elemType = resultType.getElementType();
    Value scalar;
    if (isUnsignedInteger(srcResultType.getElementType())) {
      scalar = arith::IndexCastUIOp::create(rewriter, loc, elemType,
                                            adaptor.getInput());
    } else {
      scalar = arith::IndexCastOp::create(rewriter, loc, elemType,
                                          adaptor.getInput());
    }
    rewriter.replaceOpWithNewOp<tensor::FromElementsOp>(op, resultType, scalar);
    return success();
  }
};

class SplatOpConversion : public OpConversionPattern<SplatOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(SplatOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto resultType =
        cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));
    Value empty = tensor::EmptyOp::create(rewriter, op.getLoc(), resultType,
                                          adaptor.getDynamicSizes());
    auto fill = linalg::FillOp::create(rewriter, op.getLoc(),
                                       adaptor.getInput(), empty);
    rewriter.replaceOp(op, fill.getResults());
    return success();
  }
};

class ConcatenateOpConversion : public OpConversionPattern<ConcatenateOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ConcatenateOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto resultType =
        cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));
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
      rewriter.replaceOpWithNewOp<tensor::EmptyOp>(op, resultType,
                                                   dynamicSizes);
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
};

class BroadcastOpConversion : public OpConversionPattern<BroadcastOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(BroadcastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto inputType = cast<RankedTensorType>(adaptor.getInput().getType());
    auto resultType =
        cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));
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
    auto broadcast = linalg::BroadcastOp::create(
        rewriter, op.getLoc(), collapsed, empty, broadcastDimensions);
    rewriter.replaceOp(op, broadcast.getResults());
    return success();
  }
};

class ReshapeOpConversion : public OpConversionPattern<ReshapeOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ReshapeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto inputType = cast<RankedTensorType>(adaptor.getInput().getType());
    auto resultType =
        cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));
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
};

class TransposeOpConversion : public OpConversionPattern<TransposeOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(TransposeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto resultType =
        cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));
    Value empty = createEmptyTensor(
        rewriter, op.getLoc(), resultType,
        op.getMixedResultSizes(rewriter, adaptor.getOperands(),
                               /*resultNumber=*/0));
    auto transpose = linalg::TransposeOp::create(
        rewriter, op.getLoc(), adaptor.getInput(), empty,
        llvm::to_vector(op.getPermutation()));
    rewriter.replaceOp(op, transpose.getResults());
    return success();
  }
};

class SliceOpConversion : public OpConversionPattern<SliceOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(SliceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto resultType =
        cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));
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
    SmallVector<OpFoldResult> strides = llvm::map_to_vector(
        op.getStrides(), [&](int64_t value) -> OpFoldResult {
          return rewriter.getIndexAttr(value);
        });
    rewriter.replaceOpWithNewOp<tensor::ExtractSliceOp>(
        op, resultType, adaptor.getInput(), offsets, sizes, strides);
    return success();
  }
};

class UpdateSliceOpConversion : public OpConversionPattern<UpdateSliceOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(UpdateSliceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (op.getDest().getType().getEncoding() ||
        op.getUpdate().getType().getEncoding()) {
      return rewriter.notifyMatchFailure(op,
                                         "encoded tensors are not supported");
    }
    auto resultType =
        cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));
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
          int64_t clamped =
              std::min<int64_t>(rawStart, destExtent - updateExtent);
          offsets.push_back(rewriter.getIndexAttr(clamped));
          continue;
        }
        OpFoldResult destSize =
            tensor::getMixedSize(rewriter, loc, adaptor.getDest(), dim);
        Value extentVal =
            getValueOrCreateConstantIndexOp(rewriter, loc, destSize);
        Value windowVal =
            getValueOrCreateConstantIndexOp(rewriter, loc, windowSize);
        Value maxStart =
            arith::SubIOp::create(rewriter, loc, extentVal, windowVal);
        Value startVal =
            arith::ConstantIndexOp::create(rewriter, loc, rawStart);
        Value clamped =
            arith::MinSIOp::create(rewriter, loc, startVal, maxStart);
        offsets.push_back(clamped);
        continue;
      }

      Value startVal = dynamicStarts.front();
      dynamicStarts = dynamicStarts.drop_front();
      if (bothStatic && destExtent == updateExtent) {
        offsets.push_back(rewriter.getIndexAttr(0));
        continue;
      }
      Value maxStart;
      if (bothStatic) {
        maxStart = arith::ConstantIndexOp::create(rewriter, loc,
                                                  destExtent - updateExtent);
      } else {
        OpFoldResult destSize =
            tensor::getMixedSize(rewriter, loc, adaptor.getDest(), dim);
        Value extentVal =
            getValueOrCreateConstantIndexOp(rewriter, loc, destSize);
        Value windowVal =
            getValueOrCreateConstantIndexOp(rewriter, loc, windowSize);
        maxStart = arith::SubIOp::create(rewriter, loc, extentVal, windowVal);
      }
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
};

class IotaOpConversion : public OpConversionPattern<IotaOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(IotaOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto resultType =
        cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));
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
};
} // namespace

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

static Value buildReductionScalar(OpBuilder &builder, Location loc,
                                  ReductionMode mode, Value input,
                                  Value accumulator, Type sourceType) {
  bool isUnsigned = isUnsignedInteger(sourceType);
  ScalarBuilder scalar(builder, loc);
  if (mode == ReductionMode::mul) {
    return scalar.mul(accumulator, input);
  }
  if (mode == ReductionMode::min) {
    return isUnsigned ? scalar.umin(accumulator, input)
                      : scalar.smin(accumulator, input);
  }
  if (mode == ReductionMode::max) {
    return isUnsigned ? scalar.umax(accumulator, input)
                      : scalar.smax(accumulator, input);
  }
  return scalar.add(accumulator, input);
}

namespace {
class ReductionOpConversion
    : public OpInterfaceConversionPattern<IterationDomainOpInterface> {
public:
  using OpInterfaceConversionPattern::OpInterfaceConversionPattern;

  LogicalResult
  matchAndRewrite(IterationDomainOpInterface op, ArrayRef<Value> operands,
                  ConversionPatternRewriter &rewriter) const override {
    auto builtin = dyn_cast<ReduceOp>(op.getOperation());
    auto custom = dyn_cast<ReduceUDOp>(op.getOperation());
    if (!builtin && !custom) {
      return failure();
    }
    ReductionMode mode =
        builtin ? builtin.getReductionMode() : ReductionMode::customize;
    if (builtin && mode == ReductionMode::customize) {
      return rewriter.notifyMatchFailure(
          op, "custom reductions use nv_tensor_ir.reduce_ud");
    }
    if (builtin && !builtin.isPrimitiveReduction()) {
      return rewriter.notifyMatchFailure(
          op, "requires tir-expand-ops to decompose the reduction mode");
    }
    Type sourceType =
        cast<RankedTensorType>(op->getResult(0).getType()).getElementType();
    if (builtin &&
        (builtin.getInput().getType().getElementType() != sourceType ||
         getEvaluationElementType(builtin) != sourceType)) {
      return rewriter.notifyMatchFailure(
          op, "requires tir-expand-ops to materialize the compute type");
    }

    // Refine compatible input shapes to the same static dimensions for Linalg.
    // Inputs index the loops in order.
    SmallVector<Value> inputs(operands);
    SmallVector<int64_t> shape = op.getStaticLoopRanges();
    for (Value &input : inputs) {
      auto type = cast<RankedTensorType>(input.getType());
      auto mergedType = type.clone(shape);
      if (type != mergedType) {
        input =
            tensor::CastOp::create(rewriter, op.getLoc(), mergedType, input);
      }
    }
    SmallVector<Value> inits;
    SmallVector<Type> resultTypes;
    for (OpResult result : op->getResults()) {
      auto resultType = cast<RankedTensorType>(
          getTypeConverter()->convertType(result.getType()));
      Value empty = createEmptyTensor(
          rewriter, op.getLoc(), resultType,
          op.getMixedResultSizes(rewriter, operands, result.getResultNumber()));
      Value identity;
      if (builtin) {
        identity =
            createReductionIdentity(rewriter, op.getLoc(), sourceType, mode);
      } else {
        identity = arith::ConstantOp::create(
            rewriter, op.getLoc(),
            getSignlessConstant(cast<TypedAttr>(
                custom.getIdentity()[result.getResultNumber()])));
      }
      Value init =
          linalg::FillOp::create(rewriter, op.getLoc(), identity, empty)
              .getResult(0);
      inits.push_back(init);
      resultTypes.push_back(resultType);
    }
    auto reduce = linalg::GenericOp::create(
        rewriter, op.getLoc(), resultTypes, inputs, inits,
        op.getIterationDomainMaps(), op.getLoopIteratorTypes(),
        [&](OpBuilder &builder, Location loc, ValueRange args) {
          SmallVector<Value> yielded;
          if (builtin) {
            Value result = buildReductionScalar(
                builder, loc, mode, args[0], args[1],
                builtin.getInput().getType().getElementType());
            yielded.push_back(result);
          } else {
            Block &source = custom.getBody().front();
            unsigned count = custom.getNumResults();
            IRMapping mapping;
            mapping.map(source.getArguments().take_front(count),
                        args.drop_front(count));
            mapping.map(source.getArguments().drop_front(count),
                        args.take_front(count));
            for (Operation &nested : source.without_terminator()) {
              builder.clone(nested, mapping);
            }
            for (Value value : source.getTerminator()->getOperands()) {
              yielded.push_back(mapping.lookup(value));
            }
          }
          linalg::YieldOp::create(builder, loc, yielded);
        });
    SmallVector<Value> results(reduce.getResults());
    rewriter.replaceOp(op, results);
    return success();
  }
};

template <typename OpTy>
class ContractionOpConversion : public OpConversionPattern<OpTy> {
public:
  using OpConversionPattern<OpTy>::OpConversionPattern;
  using typename OpConversionPattern<OpTy>::OpAdaptor;

  LogicalResult
  matchAndRewrite(OpTy op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto resultType = cast<RankedTensorType>(
        this->getTypeConverter()->convertType(op.getType()));
    Value inputs[] = {adaptor.getA(), adaptor.getB()};
    RankedTensorType inputTypes[] = {op.getA().getType(), op.getB().getType()};
    if (std::is_same_v<OpTy, ContractionOp> &&
        inputTypes[0].getElementType() != inputTypes[1].getElementType()) {
      return rewriter.notifyMatchFailure(
          op, "contraction inputs must have the same element type");
    }

    SmallVector<AffineMap> maps = op.getIterationDomainMaps();
    if (op.getAcc()) {
      maps.erase(maps.begin() + 2);
    }
    Value init = adaptor.getAcc();
    if (!init) {
      Value empty = createEmptyTensor(
          rewriter, op.getLoc(), resultType,
          op.getMixedResultSizes(rewriter, adaptor.getOperands(),
                                 /*resultNumber=*/0));
      ScalarBuilder scalar(rewriter, op.getLoc());
      Value zero = scalar.constant(resultType.getElementType(), 0);
      init = linalg::FillOp::create(rewriter, op.getLoc(), zero, empty)
                 .getResult(0);
    }
    if constexpr (std::is_same_v<OpTy, MatmulOp>) {
      // Named matmuls support at most one batch dimension and floating-point
      // accumulation. Integer MMA requires the scalar saturation semantics.
      if (!isa<IntegerType>(inputTypes[0].getElementType()) &&
          !isa<IntegerType>(resultType.getElementType()) &&
          resultType.getRank() <= 3) {
        if (resultType.getRank() == 2) {
          rewriter.replaceOpWithNewOp<linalg::MatmulOp>(op, ValueRange(inputs),
                                                        ValueRange{init});
        } else {
          rewriter.replaceOpWithNewOp<linalg::BatchMatmulOp>(
              op, ValueRange(inputs), ValueRange{init});
        }
        return success();
      }
    }
    auto generic = linalg::GenericOp::create(
        rewriter, op.getLoc(), TypeRange{resultType}, ValueRange(inputs),
        ValueRange{init}, maps, op.getLoopIteratorTypes(),
        [&](OpBuilder &builder, Location loc, ValueRange args) {
          Value sum = buildMmaScalar(builder, loc, args[0], args[1], args[2],
                                     inputTypes[0].getElementType(),
                                     inputTypes[1].getElementType());
          linalg::YieldOp::create(builder, loc, sum);
        });
    rewriter.replaceOp(op, generic.getResults());
    return success();
  }
};

using SupportedPointwiseOps =
    std::tuple<AbsOp, AddOp, AddSquareOp, Atan2Op, BinarySelectOp, CeilOp,
               CmpOp, CosOp, CoshOp, DivOp, EluBwdOp, ErfOp, ExpOp, Exp2Op,
               FloorOp, FmaOp, GeluApproxTanhBwdOp, GeluBwdOp, LogOp, Log2Op,
               AndOp, NotOp, OrOp, MaxOp, MinOp, ModOp, MulOp, MulHighOp, NegOp,
               NegIOp, PowOp, ReciprocalOp, ReluBwdOp, ReluFwdOp, RemOp,
               RsqrtOp, SigmoidBwdOp, SinOp, SinhOp, SoftplusBwdOp, SqrtOp,
               SubOp, SwishBwdOp, TanOp, TanhBwdOp, TanhFwdOp, ConvertOp, XorOp,
               ShiftLeftOp, ShiftRightOp>;

template <typename... OpTys>
void addPointwisePatterns(RewritePatternSet &patterns,
                          const TypeConverter &typeConverter,
                          std::tuple<OpTys...> *) {
  patterns.add<PointwiseOpConversion<OpTys>...>(typeConverter,
                                                patterns.getContext());
}

template <typename... OpTys>
void markPointwiseOpsIllegal(ConversionTarget &target, std::tuple<OpTys...> *) {
  target.addIllegalOp<OpTys...>();
}

class TensorToLinalgConversionPass
    : public nv_tensor_ir::impl::TensorToLinalgConversionPassBase<
          TensorToLinalgConversionPass> {
public:
  using TensorToLinalgConversionPassBase::TensorToLinalgConversionPassBase;

  void runOnOperation() override {
    for (auto graph : getOperation().getOps<GraphOp>()) {
      if (failed(materializeOmittedSplatSizes(graph))) {
        return signalPassFailure();
      }
    }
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
                           tensor::TensorDialect>();
    target.addLegalOp<ModuleOp, UnrealizedConversionCastOp>();
    target.addDynamicallyLegalOp<func::FuncOp>([&](func::FuncOp op) {
      return typeConverter.isSignatureLegal(op.getFunctionType()) &&
             typeConverter.isLegal(&op.getBody());
    });
    target.addDynamicallyLegalOp<func::CallOp, func::ReturnOp>(
        [&](Operation *op) { return typeConverter.isLegal(op); });
    target.addIllegalOp<GraphOp, ResultsOp, ConstantOp, DimOp, ToIndexOp,
                        FromIndexOp, SplatOp, BroadcastOp, ReshapeOp,
                        TransposeOp, SliceOp, UpdateSliceOp, IotaOp, MatmulOp,
                        ContractionOp, ConcatenateOp, ReduceOp, ReduceUDOp>();
    markPointwiseOpsIllegal(target,
                            static_cast<SupportedPointwiseOps *>(nullptr));
    // tir-expand-ops expands composite operations.
    target.addIllegalOp<EluFwdOp, ExpM1Op, GeluApproxTanhFwdOp, GeluFwdOp,
                        Log1POp, SigmoidFwdOp, SoftplusFwdOp, SwishFwdOp>();

    RewritePatternSet patterns(context);
    patterns
        .add<GraphOpConversion, ResultsOpConversion, ConstantOpConversion,
             DimOpConversion, ToIndexOpConversion, FromIndexOpConversion,
             SplatOpConversion, BroadcastOpConversion, ReshapeOpConversion,
             TransposeOpConversion, SliceOpConversion, UpdateSliceOpConversion,
             IotaOpConversion, ContractionOpConversion<MatmulOp>,
             ContractionOpConversion<ContractionOp>, ConcatenateOpConversion,
             ReductionOpConversion>(typeConverter, context);
    populateFunctionOpInterfaceTypeConversionPattern<func::FuncOp>(
        patterns, typeConverter);
    populateCallOpTypeConversionPattern(patterns, typeConverter);
    populateReturnOpTypeConversionPattern(patterns, typeConverter);
    addPointwisePatterns(patterns, typeConverter,
                         static_cast<SupportedPointwiseOps *>(nullptr));

    if (failed(applyPartialConversion(getOperation(), target,
                                      std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

} // namespace
