// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Conversion/TensorToCudaTile/TensorToCudaTile.h"
#include "tensor_ir/Dialect/TensorIR.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Transforms/WalkPatternRewriteDriver.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/MathExtras.h"

#include <cmath>

#define DEBUG_TYPE "expand-ops"

#include "tensor_ir/Transform/Passes.h"

namespace mlir::nv_tensor_ir {

// Include the generated pass definitions.
#define GEN_PASS_DEF_EXPANDOPSPASS
#include "tensor_ir/Transform/Passes.h.inc"

} // namespace mlir::nv_tensor_ir

using namespace mlir;
using namespace mlir::nv_tensor_ir;

/// Returns the extents of the dynamic dimensions of `value`.
static SmallVector<Value> createDynamicExtents(OpBuilder &rewriter,
                                               Location loc, Value value) {
  auto type = cast<RankedTensorType>(value.getType());
  SmallVector<Value> extents;
  for (int64_t dimension : llvm::seq(type.getRank())) {
    if (type.isDynamicDim(dimension)) {
      Value extent = DimOp::create(rewriter, loc, value, dimension);
      extents.push_back(extent);
    }
  }
  return extents;
}

/// Create a TensorIR constant with the type of `like` whose elements all equal
/// `scalarAttr`. A dynamic splat takes its extents from `like`.
static Value createSplatConstant(OpBuilder &rewriter, Location loc, Value like,
                                 TypedAttr scalarAttr) {
  auto type = cast<RankedTensorType>(like.getType());
  if (type.hasStaticShape()) {
    return ConstantOp::create(rewriter, loc,
                              DenseElementsAttr::get(type, scalarAttr));
  }
  Value scalar = ConstantOp::create(rewriter, loc, scalarAttr);
  SmallVector<Value> extents = createDynamicExtents(rewriter, loc, like);
  return SplatOp::create(rewriter, loc, type, scalar, extents);
}

/// Create a splat floating-point TensorIR constant with the type of `like`.
static Value createConstant(OpBuilder &rewriter, Location loc, Value like,
                            APFloat value) {
  auto elementType =
      cast<FloatType>(cast<RankedTensorType>(like.getType()).getElementType());
  bool losesInfo;
  value.convert(elementType.getFloatSemantics(), APFloat::rmNearestTiesToEven,
                &losesInfo);
  return createSplatConstant(rewriter, loc, like,
                             rewriter.getFloatAttr(elementType, value));
}

/// Create a splat TensorIR constant with the type of `like` that holds the
/// integer `value`, or its floating-point equivalent.
static Value createConstant(OpBuilder &rewriter, Location loc, Value like,
                            int64_t value) {
  Type elementType = cast<RankedTensorType>(like.getType()).getElementType();
  if (isa<FloatType>(elementType)) {
    return createConstant(rewriter, loc, like, APFloat(double(value)));
  }
  return createSplatConstant(rewriter, loc, like,
                             rewriter.getIntegerAttr(elementType, value));
}

/// Replace the unary `op` with `expand(input, expMode)`, where `input` is the
/// operand converted to the compute type of its element type. The result
/// rounds once to the element type. When the compute type is wider, `expMode`
/// is `approx`, matching the CUDA exp policy for f16 and bf16; otherwise it
/// is `full`.
static LogicalResult expandInComputeType(
    Operation *op, PatternRewriter &rewriter,
    function_ref<Value(Value input, ExpRoundingMode expMode)> expand) {
  Type elementType = getElementTypeOrSelf(op->getResult(0).getType());
  Type computeType = getComputeElementType(elementType);
  bool promote = computeType != elementType;
  Value input = op->getOperand(0);
  if (promote) {
    input = ConvertOp::create(rewriter, op->getLoc(), input, computeType);
  }
  Value result =
      expand(input, promote ? ExpRoundingMode::Approx : ExpRoundingMode::Full);
  if (promote) {
    result = ConvertOp::create(rewriter, op->getLoc(), result, elementType);
  }
  rewriter.replaceOp(op, result);
  return success();
}

/// Replace the binary `op` with `expand(lhs, rhs, expMode)` evaluated in
/// `targetType`, converting operands and result when `targetType` differs from
/// the element type.
static LogicalResult expandBinaryInType(
    Operation *op, Type targetType, PatternRewriter &rewriter,
    function_ref<Value(Value lhs, Value rhs, ExpRoundingMode expMode)> expand) {
  Type elementType = getElementTypeOrSelf(op->getResult(0).getType());
  bool promote = targetType != elementType;
  Value lhs = op->getOperand(0);
  Value rhs = op->getOperand(1);
  if (promote) {
    lhs = ConvertOp::create(rewriter, op->getLoc(), lhs, targetType);
    rhs = ConvertOp::create(rewriter, op->getLoc(), rhs, targetType);
  }
  Value result = expand(
      lhs, rhs, promote ? ExpRoundingMode::Approx : ExpRoundingMode::Full);
  if (promote) {
    result = ConvertOp::create(rewriter, op->getLoc(), result, elementType);
  }
  rewriter.replaceOp(op, result);
  return success();
}

/// Returns `1 / (1 + exp(-input))`.
static Value buildSigmoid(PatternRewriter &rewriter, Location loc, Value input,
                          ExpRoundingMode expMode) {
  Value negative = NegOp::create(rewriter, loc, input);
  Value exponent = ExpOp::create(rewriter, loc, negative, expMode);
  Value one = createConstant(rewriter, loc, input, APFloat(1.0));
  Value denominator = AddOp::create(rewriter, loc, one, exponent);
  return DivOp::create(rewriter, loc, one, denominator);
}

/// Returns log(1 + input) with Kahan's method:
///   u = 1 + x; select(u == inf, u, select(u == 1, x, log(u) * (x / (u - 1))))
/// The `u == inf` case is needed since x / (u - 1) = inf / inf = NaN.
static Value buildLog1p(PatternRewriter &rewriter, Location loc, Value input) {
  auto boolType =
      cast<RankedTensorType>(input.getType()).clone(rewriter.getI1Type());
  auto oeq = ComparatorAttr::get(rewriter.getContext(), Comparator::oeq);
  Value one = createConstant(rewriter, loc, input, APFloat(1.0));
  Value u = AddOp::create(rewriter, loc, input, one);
  Value uMinusOne = SubOp::create(rewriter, loc, u, one);
  Value rhs = DivOp::create(rewriter, loc, input, uMinusOne);
  Value lhs = LogOp::create(rewriter, loc, u);
  Value log1pApprox = MulOp::create(rewriter, loc, lhs, rhs);
  Value isOne = CmpOp::create(rewriter, loc, boolType, oeq, u, one);
  Value approx =
      BinarySelectOp::create(rewriter, loc, isOne, input, log1pApprox);
  Value inf = createConstant(rewriter, loc, input,
                             APFloat::getInf(APFloat::IEEEdouble()));
  Value isInf = CmpOp::create(rewriter, loc, boolType, oeq, u, inf);
  return BinarySelectOp::create(rewriter, loc, isInf, u, approx);
}

/// Returns `select(condition > 0, positive, nonPositive)`.
static Value selectPositive(PatternRewriter &rewriter, Location loc,
                            Value condition, Value positive,
                            Value nonPositive) {
  Value zero = createConstant(rewriter, loc, condition, APFloat(0.0));
  auto predicate = ComparatorAttr::get(rewriter.getContext(), Comparator::ogt);
  auto boolType =
      cast<RankedTensorType>(condition.getType()).clone(rewriter.getI1Type());
  Value isPositive =
      CmpOp::create(rewriter, loc, boolType, predicate, condition, zero);
  return BinarySelectOp::create(rewriter, loc, isPositive, positive,
                                nonPositive);
}

namespace {
class ExpandCompositeOp final : public RewritePattern {
public:
  ExpandCompositeOp(StringRef rootName, MLIRContext *ctx)
      : RewritePattern(rootName, /*benefit=*/2, ctx) {}

  LogicalResult matchAndRewrite(Operation *op,
                                PatternRewriter &rewriter) const override {
    Location loc = op->getLoc();
    Type elemType = getElementTypeOrSelf(op->getResult(0).getType());
    Type computeType = getComputeElementType(elemType);
    return llvm::TypeSwitch<Operation *, LogicalResult>(op)
        .Case<EluFwdOp>([&](EluFwdOp elu) {
          double betaValue = elu.getBeta().convertToDouble();
          return expandInComputeType(
              elu, rewriter, [&](Value input, ExpRoundingMode) -> Value {
                // expm1(x) = 2t / (1 - t) with t = tanh(x / 2). For x <= 0,
                // 1 - t does not cancel, so the result stays accurate near 0.
                Value half = createConstant(rewriter, loc, input, APFloat(0.5));
                Value halfInput = MulOp::create(rewriter, loc, half, input);
                Value t = TanhFwdOp::create(rewriter, loc, halfInput);
                Value twiceT = AddOp::create(rewriter, loc, t, t);
                Value one = createConstant(rewriter, loc, input, APFloat(1.0));
                Value denominator = SubOp::create(rewriter, loc, one, t);
                Value negative =
                    DivOp::create(rewriter, loc, twiceT, denominator);
                if (betaValue != 1.0) {
                  Value beta =
                      createConstant(rewriter, loc, input, APFloat(betaValue));
                  negative = MulOp::create(rewriter, loc, beta, negative);
                }
                return selectPositive(rewriter, loc, input, input, negative);
              });
        })
        .Case<SigmoidFwdOp>([&](SigmoidFwdOp sig) {
          return expandInComputeType(
              sig, rewriter,
              [&](Value input, ExpRoundingMode expMode) -> Value {
                return buildSigmoid(rewriter, loc, input, expMode);
              });
        })
        .Case<SwishFwdOp>([&](SwishFwdOp swish) {
          double betaValue = swish.getBeta().convertToDouble();
          return expandInComputeType(
              swish, rewriter,
              [&](Value input, ExpRoundingMode expMode) -> Value {
                Value beta =
                    createConstant(rewriter, loc, input, APFloat(betaValue));
                Value scaled = MulOp::create(rewriter, loc, beta, input);
                Value negative = NegOp::create(rewriter, loc, scaled);
                Value exponent =
                    ExpOp::create(rewriter, loc, negative, expMode);
                Value one = createConstant(rewriter, loc, input, APFloat(1.0));
                Value denominator = AddOp::create(rewriter, loc, one, exponent);
                return DivOp::create(rewriter, loc, input, denominator);
              });
        })
        .Case<SoftplusFwdOp>([&](SoftplusFwdOp sp) {
          double betaValue = sp.getBeta().convertToDouble();
          return expandInComputeType(
              sp, rewriter, [&](Value input, ExpRoundingMode expMode) -> Value {
                // softplus(x) = (max(z, 0) + log1p(exp(-|z|))) / beta,
                // z = beta * x. The exponential argument is nonpositive.
                Value beta =
                    createConstant(rewriter, loc, input, APFloat(betaValue));
                Value scaled = MulOp::create(rewriter, loc, beta, input);
                Value magnitude = AbsOp::create(rewriter, loc, scaled);
                Value negative = NegOp::create(rewriter, loc, magnitude);
                Value exponent =
                    ExpOp::create(rewriter, loc, negative, expMode);
                Value logarithm = buildLog1p(rewriter, loc, exponent);
                Value correction =
                    DivOp::create(rewriter, loc, logarithm, beta);
                // Select x rather than max(z, 0) / beta, which overflows when z
                // does.
                Value zero = createConstant(rewriter, loc, input, APFloat(0.0));
                Value linear =
                    selectPositive(rewriter, loc, scaled, input, zero);
                return AddOp::create(rewriter, loc, linear, correction);
              });
        })
        .Case<GeluFwdOp>([&](GeluFwdOp gelu) {
          return expandInComputeType(
              gelu, rewriter, [&](Value input, ExpRoundingMode) -> Value {
                // gelu(x) = 0.5 * x * (1 + erf(x / sqrt(2)))
                Value sqrtTwo = createConstant(rewriter, loc, input,
                                               APFloat(std::sqrt(2.0)));
                Value scaled = DivOp::create(rewriter, loc, input, sqrtTwo);
                Value erf = ErfOp::create(rewriter, loc, scaled);
                Value one = createConstant(rewriter, loc, input, APFloat(1.0));
                Value factor = AddOp::create(rewriter, loc, one, erf);
                Value half = createConstant(rewriter, loc, input, APFloat(0.5));
                Value halfInput = MulOp::create(rewriter, loc, half, input);
                return MulOp::create(rewriter, loc, halfInput, factor);
              });
        })
        .Case<GeluApproxTanhFwdOp>([&](GeluApproxTanhFwdOp gelu) {
          return expandInComputeType(
              gelu, rewriter, [&](Value input, ExpRoundingMode) -> Value {
                Value scale =
                    createConstant(rewriter, loc, input,
                                   APFloat(std::sqrt(2.0 / llvm::numbers::pi)));
                Value coefficient =
                    createConstant(rewriter, loc, input, APFloat(0.044715));
                Value one = createConstant(rewriter, loc, input, APFloat(1.0));
                Value half = createConstant(rewriter, loc, input, APFloat(0.5));
                Value square = MulOp::create(rewriter, loc, input, input);
                Value cube = MulOp::create(rewriter, loc, square, input);
                Value polynomial =
                    MulOp::create(rewriter, loc, coefficient, cube);
                polynomial = AddOp::create(rewriter, loc, input, polynomial);
                polynomial = MulOp::create(rewriter, loc, scale, polynomial);
                polynomial = TanhFwdOp::create(rewriter, loc, polynomial);
                polynomial = AddOp::create(rewriter, loc, one, polynomial);
                Value scaledInput = MulOp::create(rewriter, loc, half, input);
                return MulOp::create(rewriter, loc, scaledInput, polynomial);
              });
        })
        .Case<Log1POp>([&](Log1POp log1p) {
          return expandInComputeType(
              log1p, rewriter, [&](Value input, ExpRoundingMode) -> Value {
                return buildLog1p(rewriter, loc, input);
              });
        })
        .Case<ExpM1Op>([&](ExpM1Op expm1) {
          return expandInComputeType(
              expm1, rewriter, [&](Value input, ExpRoundingMode) -> Value {
                // Kahan's method: u = exp(x);
                //   select(u == inf, u, select(u == 1, x,
                //          select(u - 1 == -1, -1, (u - 1) * (x / log(u)))))
                auto boolType = cast<RankedTensorType>(input.getType())
                                    .clone(rewriter.getI1Type());
                auto oeq =
                    ComparatorAttr::get(rewriter.getContext(), Comparator::oeq);
                Value one = createConstant(rewriter, loc, input, APFloat(1.0));
                Value minusOne =
                    createConstant(rewriter, loc, input, APFloat(-1.0));
                Value u = ExpOp::create(rewriter, loc, input);
                Value logU = LogOp::create(rewriter, loc, u);
                Value rhs = DivOp::create(rewriter, loc, input, logU);
                Value um1 = SubOp::create(rewriter, loc, u, one);
                Value approx0 = MulOp::create(rewriter, loc, um1, rhs);
                Value isMinusOne =
                    CmpOp::create(rewriter, loc, boolType, oeq, um1, minusOne);
                Value approx1 = BinarySelectOp::create(
                    rewriter, loc, isMinusOne, minusOne, approx0);
                Value isOne =
                    CmpOp::create(rewriter, loc, boolType, oeq, u, one);
                Value approx2 = BinarySelectOp::create(rewriter, loc, isOne,
                                                       input, approx1);
                Value inf =
                    createConstant(rewriter, loc, input,
                                   APFloat::getInf(APFloat::IEEEdouble()));
                Value isInf =
                    CmpOp::create(rewriter, loc, boolType, oeq, u, inf);
                return BinarySelectOp::create(rewriter, loc, isInf, u, approx2);
              });
        })
        .Case<ReluBwdOp>([&](ReluBwdOp reluBwd) {
          return expandBinaryInType(
              reluBwd, getEvaluationElementType(reluBwd), rewriter,
              [&](Value x, Value grad, ExpRoundingMode) -> Value {
                Value zero = createConstant(rewriter, loc, x, APFloat(0.0));
                return selectPositive(rewriter, loc, x, grad, zero);
              });
        })
        .Case<SigmoidBwdOp>([&](SigmoidBwdOp sigBwd) {
          return expandBinaryInType(
              sigBwd, computeType, rewriter,
              [&](Value x, Value grad, ExpRoundingMode expMode) -> Value {
                Value one = createConstant(rewriter, loc, x, APFloat(1.0));
                Value sigmoid = buildSigmoid(rewriter, loc, x, expMode);
                Value oneMinusSigmoid =
                    SubOp::create(rewriter, loc, one, sigmoid);
                Value derivative =
                    MulOp::create(rewriter, loc, sigmoid, oneMinusSigmoid);
                return MulOp::create(rewriter, loc, grad, derivative);
              });
        })
        .Case<TanhBwdOp>([&](TanhBwdOp tanhBwd) {
          return expandBinaryInType(
              tanhBwd, computeType, rewriter,
              [&](Value x, Value grad, ExpRoundingMode) -> Value {
                Value one = createConstant(rewriter, loc, x, APFloat(1.0));
                Value tanh = TanhFwdOp::create(rewriter, loc, x);
                Value tanhSquared = MulOp::create(rewriter, loc, tanh, tanh);
                Value derivative =
                    SubOp::create(rewriter, loc, one, tanhSquared);
                return MulOp::create(rewriter, loc, grad, derivative);
              });
        })
        .Case<GeluBwdOp>([&](GeluBwdOp geluBwd) {
          return expandBinaryInType(
              geluBwd, computeType, rewriter,
              [&](Value x, Value grad, ExpRoundingMode expMode) -> Value {
                constexpr double kInverseSqrtTwo = 0.70710678118654752440;
                constexpr double kInverseSqrtTwoPi = 0.39894228040143267794;
                Value half = createConstant(rewriter, loc, x, APFloat(0.5));
                Value one = createConstant(rewriter, loc, x, APFloat(1.0));
                Value invSqrtTwo =
                    createConstant(rewriter, loc, x, APFloat(kInverseSqrtTwo));
                Value invSqrtTwoPi = createConstant(rewriter, loc, x,
                                                    APFloat(kInverseSqrtTwoPi));
                Value scaled = MulOp::create(rewriter, loc, x, invSqrtTwo);
                Value erf = ErfOp::create(rewriter, loc, scaled);
                Value onePlusErf = AddOp::create(rewriter, loc, one, erf);
                Value cdf = MulOp::create(rewriter, loc, half, onePlusErf);
                Value squared = MulOp::create(rewriter, loc, x, x);
                Value exponent = MulOp::create(rewriter, loc, half, squared);
                exponent = NegOp::create(rewriter, loc, exponent);
                Value density = ExpOp::create(rewriter, loc, exponent, expMode);
                density = MulOp::create(rewriter, loc, x, density);
                density = MulOp::create(rewriter, loc, density, invSqrtTwoPi);
                Value derivative = AddOp::create(rewriter, loc, cdf, density);
                return MulOp::create(rewriter, loc, grad, derivative);
              });
        })
        .Case<GeluApproxTanhBwdOp>([&](GeluApproxTanhBwdOp geluBwd) {
          return expandBinaryInType(
              geluBwd, computeType, rewriter,
              [&](Value x, Value grad, ExpRoundingMode) -> Value {
                Value half = createConstant(rewriter, loc, x, APFloat(0.5));
                Value one = createConstant(rewriter, loc, x, APFloat(1.0));
                Value scale =
                    createConstant(rewriter, loc, x,
                                   APFloat(std::sqrt(2.0 / llvm::numbers::pi)));
                Value coefficient =
                    createConstant(rewriter, loc, x, APFloat(0.044715));
                Value threeCoefficient =
                    createConstant(rewriter, loc, x, APFloat(0.134145));
                Value squared = MulOp::create(rewriter, loc, x, x);
                Value cubed = MulOp::create(rewriter, loc, squared, x);
                Value scaledCube =
                    MulOp::create(rewriter, loc, coefficient, cubed);
                Value polynomial = AddOp::create(rewriter, loc, x, scaledCube);
                Value tanhInput =
                    MulOp::create(rewriter, loc, scale, polynomial);
                Value tanh = TanhFwdOp::create(rewriter, loc, tanhInput);
                Value tanhSquared = MulOp::create(rewriter, loc, tanh, tanh);
                Value tanhDerivative =
                    SubOp::create(rewriter, loc, one, tanhSquared);
                Value scaledSquared =
                    MulOp::create(rewriter, loc, threeCoefficient, squared);
                Value polynomialDerivative =
                    AddOp::create(rewriter, loc, one, scaledSquared);
                Value tanhInputDerivative =
                    MulOp::create(rewriter, loc, scale, polynomialDerivative);
                Value product = MulOp::create(rewriter, loc, tanhDerivative,
                                              tanhInputDerivative);
                product = MulOp::create(rewriter, loc, x, product);
                Value onePlusTanh = AddOp::create(rewriter, loc, one, tanh);
                Value derivativeSum =
                    AddOp::create(rewriter, loc, onePlusTanh, product);
                Value derivative =
                    MulOp::create(rewriter, loc, half, derivativeSum);
                return MulOp::create(rewriter, loc, grad, derivative);
              });
        })
        .Case<SoftplusBwdOp>([&](SoftplusBwdOp spBwd) {
          double betaValue = spBwd.getBeta().convertToDouble();
          return expandBinaryInType(
              spBwd, computeType, rewriter,
              [&](Value x, Value grad, ExpRoundingMode expMode) -> Value {
                Value beta =
                    createConstant(rewriter, loc, x, APFloat(betaValue));
                Value betaInput = MulOp::create(rewriter, loc, beta, x);
                Value sigmoid = buildSigmoid(rewriter, loc, betaInput, expMode);
                return MulOp::create(rewriter, loc, grad, sigmoid);
              });
        })
        .Case<SwishBwdOp>([&](SwishBwdOp swishBwd) {
          double betaValue = swishBwd.getBeta().convertToDouble();
          return expandBinaryInType(
              swishBwd, computeType, rewriter,
              [&](Value x, Value grad, ExpRoundingMode expMode) -> Value {
                Value one = createConstant(rewriter, loc, x, APFloat(1.0));
                Value beta =
                    createConstant(rewriter, loc, x, APFloat(betaValue));
                Value betaInput = MulOp::create(rewriter, loc, beta, x);
                Value sigmoid = buildSigmoid(rewriter, loc, betaInput, expMode);
                Value oneMinusSigmoid =
                    SubOp::create(rewriter, loc, one, sigmoid);
                Value sigmoidDerivative =
                    MulOp::create(rewriter, loc, sigmoid, oneMinusSigmoid);
                Value derivative =
                    MulOp::create(rewriter, loc, betaInput, sigmoidDerivative);
                derivative = AddOp::create(rewriter, loc, sigmoid, derivative);
                return MulOp::create(rewriter, loc, grad, derivative);
              });
        })
        .Case<EluBwdOp>([&](EluBwdOp eluBwd) {
          double betaValue = eluBwd.getBeta().convertToDouble();
          return expandBinaryInType(
              eluBwd, computeType, rewriter,
              [&](Value x, Value grad, ExpRoundingMode expMode) -> Value {
                Value one = createConstant(rewriter, loc, x, APFloat(1.0));
                Value beta =
                    createConstant(rewriter, loc, x, APFloat(betaValue));
                Value exp = ExpOp::create(rewriter, loc, x, expMode);
                Value negativeDerivative =
                    MulOp::create(rewriter, loc, beta, exp);
                Value derivative =
                    selectPositive(rewriter, loc, x, one, negativeDerivative);
                return MulOp::create(rewriter, loc, grad, derivative);
              });
        })
        .Default([](Operation *) { return failure(); });
  }
};

/// Promotes composite evaluation and legalizes unsupported CudaTile operand
/// types and accuracy modes. Primitive arithmetic keeps its element type
/// whenever CudaTile supports it.
class PromotePointwise : public OpTraitRewritePattern<OpTrait::Elementwise> {
public:
  using OpTraitRewritePattern::OpTraitRewritePattern;

  LogicalResult matchAndRewrite(Operation *op,
                                PatternRewriter &rewriter) const override {
    if (op->getName().getDialectNamespace() !=
            TensorIRDialect::getDialectNamespace() ||
        op->getNumOperands() == 0 ||
        isa<BinarySelectOp, ConvertOp, ShapeCastOp>(op)) {
      return rewriter.notifyMatchFailure(op, "expected TensorIR arithmetic");
    }
    Type elementType = getElementTypeOrSelf(op->getOperand(0).getType());
    Type evaluationType = getCudaTileEvaluationType(op);
    if (isa<DivOp>(op) && (elementType.isF16() || elementType.isBF16())) {
      // div.full requires f32. CUDA Tile conversion also widens divisions
      // that later passes create.
      evaluationType = rewriter.getF32Type();
    }
    if (evaluationType == elementType) {
      return rewriter.notifyMatchFailure(op, "element type is supported");
    }

    SmallVector<Type> resultTypes;
    for (Type type : op->getResultTypes()) {
      auto tensorType = cast<RankedTensorType>(type);
      resultTypes.push_back(tensorType.getElementType() == elementType
                                ? tensorType.clone(evaluationType)
                                : tensorType);
    }
    OperationState state(op->getLoc(), op->getName());
    state.addTypes(resultTypes);
    state.addAttributes(op->getDiscardableAttrDictionary().getValue());
    state.propertiesAttr = op->getPropertiesAsAttribute();
    DenseMap<Value, Value> promotedOperands;
    for (Value operand : op->getOperands()) {
      if (getElementTypeOrSelf(operand.getType()) != elementType) {
        state.addOperands(operand);
        continue;
      }
      Value &promoted = promotedOperands[operand];
      if (!promoted) {
        promoted =
            ConvertOp::create(rewriter, op->getLoc(), operand, evaluationType);
      }
      state.addOperands(promoted);
    }
    Operation *promoted = rewriter.create(state);
    SmallVector<Value> results(promoted->getResults());
    // Only new sibling ops have been created; the original result types are
    // unchanged until the replacement below.
    for (auto [result, originalType] :
         llvm::zip_equal(MutableArrayRef(results), op->getResultTypes())) {
      if (result.getType() != originalType) {
        result = ConvertOp::create(rewriter, op->getLoc(), result, elementType);
      }
    }
    rewriter.replaceOp(op, results);
    return success();
  }
};

/// Returns the add, mul, max, or min mode that combines the prologue values of
/// a `mode` reduction.
static ReductionMode getAccumulationMode(ReductionMode mode) {
  switch (mode) {
  case ReductionMode::add:
  case ReductionMode::avg:
  case ReductionMode::norm1:
  case ReductionMode::norm2:
    return ReductionMode::add;
  case ReductionMode::mul:
  case ReductionMode::mul_no_zeros:
    return ReductionMode::mul;
  case ReductionMode::max:
  case ReductionMode::amax:
    return ReductionMode::max;
  case ReductionMode::min:
  case ReductionMode::customize:
    return mode;
  }
  llvm_unreachable("unknown reduction mode");
}

/// Returns the number of input elements that `reduce` combines into one result
/// element, or std::nullopt when a reduced dimension is dynamic.
static std::optional<int64_t> getStaticElementCount(ReduceOp reduce) {
  RankedTensorType inputType = reduce.getInput().getType();
  int64_t count = 1;
  for (int32_t dimension : reduce.getDimensions()) {
    if (inputType.isDynamicDim(dimension)) {
      return std::nullopt;
    }
    count *= inputType.getDimSize(dimension);
  }
  return count;
}

/// Returns a tensor shaped like `like` whose elements hold the number of input
/// elements that `reduce` combines into one result element. A dynamic count
/// converts through f64, which holds every count below 2^53 exactly.
static Value createElementCount(PatternRewriter &rewriter, ReduceOp reduce,
                                Value like) {
  Location loc = reduce.getLoc();
  RankedTensorType inputType = reduce.getInput().getType();
  int64_t staticCount = 1;
  Value count;
  for (int32_t dimension : reduce.getDimensions()) {
    if (!inputType.isDynamicDim(dimension)) {
      staticCount *= inputType.getDimSize(dimension);
      continue;
    }
    Value extent = DimOp::create(rewriter, loc, reduce.getInput(), dimension);
    count =
        count ? arith::MulIOp::create(rewriter, loc, count, extent) : extent;
  }
  if (!count) {
    return createConstant(rewriter, loc, like, staticCount);
  }
  if (staticCount != 1) {
    Value scale = arith::ConstantIndexOp::create(rewriter, loc, staticCount);
    count = arith::MulIOp::create(rewriter, loc, count, scale);
  }
  auto likeType = cast<RankedTensorType>(like.getType());
  auto floatType = dyn_cast<FloatType>(likeType.getElementType());
  if (!floatType) {
    floatType = rewriter.getF64Type();
  }
  Value integer =
      arith::IndexCastOp::create(rewriter, loc, rewriter.getI64Type(), count);
  Value scalar = arith::SIToFPOp::create(rewriter, loc, floatType, integer);
  SmallVector<Value> extents = createDynamicExtents(rewriter, loc, like);
  Value splat = SplatOp::create(rewriter, loc, likeType.clone(floatType),
                                scalar, extents);
  if (floatType == likeType.getElementType()) {
    return splat;
  }
  return ConvertOp::create(rewriter, loc, splat, likeType.getElementType());
}

/// Returns the elementwise prologue of a `mode` reduction applied to `input`.
static Value createReductionPrologue(PatternRewriter &rewriter, Location loc,
                                     ReductionMode mode, Value input) {
  Type elementType = cast<RankedTensorType>(input.getType()).getElementType();
  switch (mode) {
  case ReductionMode::amax:
  case ReductionMode::norm1:
    if (elementType.isUnsignedInteger()) {
      return input;
    }
    return AbsOp::create(rewriter, loc, input);
  case ReductionMode::norm2:
    return MulOp::create(rewriter, loc, input, input);
  case ReductionMode::mul_no_zeros: {
    Value zero = createConstant(rewriter, loc, input, int64_t{0});
    Value one = createConstant(rewriter, loc, input, int64_t{1});
    auto comparator = ComparatorAttr::get(
        rewriter.getContext(),
        isa<FloatType>(elementType) ? Comparator::oeq : Comparator::eq);
    auto boolType =
        cast<RankedTensorType>(input.getType()).clone(rewriter.getI1Type());
    Value isZero =
        CmpOp::create(rewriter, loc, boolType, comparator, input, zero);
    return BinarySelectOp::create(rewriter, loc, isZero, one, input);
  }
  default:
    return input;
  }
}

/// Returns the elementwise epilogue of `reduce`, a `mode` reduction, applied to
/// its accumulated result.
static Value createReductionEpilogue(PatternRewriter &rewriter, ReduceOp reduce,
                                     ReductionMode mode, Value accumulated) {
  Location loc = reduce.getLoc();
  if (mode == ReductionMode::norm2) {
    return SqrtOp::create(rewriter, loc, accumulated);
  }
  if (mode != ReductionMode::avg) {
    return accumulated;
  }
  auto integer = dyn_cast<IntegerType>(
      cast<RankedTensorType>(accumulated.getType()).getElementType());
  bool holdsCount = !integer || integer.getWidth() == 64;
  if (!holdsCount) {
    std::optional<int64_t> staticCount = getStaticElementCount(reduce);
    APInt maximum = integer.isSigned()
                        ? APInt::getSignedMaxValue(integer.getWidth())
                        : APInt::getMaxValue(integer.getWidth());
    holdsCount =
        staticCount && uint64_t(*staticCount) <= maximum.getZExtValue();
  }
  if (holdsCount) {
    Value count = createElementCount(rewriter, reduce, accumulated);
    return DivOp::create(rewriter, loc, accumulated, count);
  }
  // The element count does not fit in the element type, so the division uses
  // 64 bits. The quotient is no larger in magnitude than the sum, so it fits.
  auto wideType =
      IntegerType::get(rewriter.getContext(), 64, integer.getSignedness());
  Value sum = ConvertOp::create(rewriter, loc, accumulated, wideType);
  Value count = createElementCount(rewriter, reduce, sum);
  Value quotient = DivOp::create(rewriter, loc, sum, count);
  return ConvertOp::create(rewriter, loc, quotient, integer);
}

/// Rewrites a built-in reduction into a form that CudaTile supports. The input
/// converts to the compute type, an elementwise prologue maps each element, an
/// add, mul, max, or min reduction combines the mapped elements, an
/// elementwise epilogue finishes the result, and the result converts to the
/// requested type:
///
///   mode          prologue          reduction  epilogue
///   amax          abs               max
///   avg                             add        divide by the element count
///   norm1         abs               add
///   norm2         square            add        sqrt
///   mul_no_zeros  replace 0 with 1  mul
///
/// Exact fp8 extrema widen to f16. An integer average divides in 64 bits when
/// its element type cannot hold the element count.
class ExpandReduction : public OpRewritePattern<ReduceOp> {
public:
  ExpandReduction(MLIRContext *ctx, bool &errorFlag)
      : OpRewritePattern<ReduceOp>(ctx, /*benefit=*/2), errorFlag(errorFlag) {}

  LogicalResult matchAndRewrite(ReduceOp op,
                                PatternRewriter &rewriter) const override {
    ReductionMode mode = op.getReductionMode();
    ReductionMode accumulation = getAccumulationMode(mode);
    Type inputType = op.getInput().getType().getElementType();
    Type resultType = op.getType().getElementType();
    Type computeType = getCudaTileEvaluationType(op);
    if (accumulation == mode && computeType == inputType &&
        computeType == resultType) {
      return rewriter.notifyMatchFailure(op, "already supported");
    }
    if (mode == ReductionMode::norm2 && !isa<FloatType>(computeType)) {
      op.emitOpError("norm2 requires a floating-point compute type");
      errorFlag = true;
      return failure();
    }
    Location loc = op.getLoc();
    Value input = op.getInput();
    if (inputType != computeType) {
      input = ConvertOp::create(rewriter, loc, input, computeType);
    }
    input = createReductionPrologue(rewriter, loc, mode, input);
    // New sibling operations do not change the source reduction or its types.
    rewriter.modifyOpInPlace(op, [&] {
      op.getInputMutable().assign(input);
      op.setReductionMode(accumulation);
      op.getResult().setType(op.getType().clone(computeType));
    });

    // The epilogue reads the reduction, so only the uses that precede it move
    // to the new result. Changing the reduction in place kept its users.
    llvm::SmallPtrSet<Operation *, 4> users(op->user_begin(), op->user_end());
    rewriter.setInsertionPointAfter(op);
    Value result = createReductionEpilogue(rewriter, op, mode, op.getResult());
    if (computeType != resultType) {
      result = ConvertOp::create(rewriter, loc, result, resultType);
    }
    rewriter.replaceUsesWithIf(op.getResult(), result, [&](OpOperand &use) {
      return users.contains(use.getOwner());
    });
    return success();
  }

private:
  bool &errorFlag;
};

/// Rewrites a matmul whose result type CudaTile does not support for its input
/// types. Tensor IR must follow the CudaTile rules, but we want to accept
/// more result types from the user. The pattern does the matmul in a supported
/// type and converts the result to the type that the user requested.
class RewriteMatmulOpPattern : public OpRewritePattern<MatmulOp> {
public:
  RewriteMatmulOpPattern(MLIRContext *ctx, bool &errorFlag)
      : OpRewritePattern<MatmulOp>(ctx, /*benefit=*/1), errorFlag(errorFlag) {}

  /// Does nothing if the result element type is already supported. Otherwise,
  /// it converts the accumulator to a supported type, creates a new matmul
  /// with that type, and converts the new result back to the original type.
  llvm::LogicalResult
  matchAndRewrite(MatmulOp op, mlir::PatternRewriter &rewriter) const override {
    auto aElemTy = op.getA().getType().getElementType();
    auto bElemTy = op.getB().getType().getElementType();

    auto resTy = op.getResult().getType();
    Type resElemTy = resTy.getElementType();

    auto maybeExpectedResultTypes =
        MatmulOp::deduceCudaTileStagedMatmulTypes(aElemTy, bElemTy);
    if (!maybeExpectedResultTypes) {
      op.emitError("unsupported input element types");
      errorFlag = true;
      return failure();
    }
    auto expectedResultTypes = maybeExpectedResultTypes.value();
    if (llvm::is_contained(expectedResultTypes, resElemTy)) {
      return success();
    }

    auto cvtResType = [&expectedResultTypes](Type origType) -> Type {
      Type destType = nullptr;
      for (auto type : expectedResultTypes) {
        if (type.getIntOrFloatBitWidth() >= origType.getIntOrFloatBitWidth()) {
          destType = type;
        }
      }
      if (!destType) {
        destType = expectedResultTypes.back();
      }
      return destType;
    };

    auto destType = cvtResType(resElemTy);

    llvm::SmallVector<Value, 3> operands{op.getA(), op.getB()};
    Location loc = op->getLoc();
    Value acc = op.getAcc();
    if (acc) {
      acc = ConvertOp::create(rewriter, loc, acc, destType);
      operands.push_back(acc);
    }

    auto newResTy = RankedTensorType::get(resTy.getShape(), destType);
    auto newOp =
        MatmulOp::create(rewriter, loc, newResTy, operands, op->getAttrs());
    auto newCvtOp = ConvertOp::create(rewriter, loc, newOp, resElemTy);

    rewriter.replaceAllOpUsesWith(op, newCvtOp);
    rewriter.eraseOp(op);
    return success();
  }

private:
  bool &errorFlag;
};

/// Expand Ops
///
/// Rewrites ops that Tensor IR accepts but CudaTile cannot represent directly.
/// The pass runs before the conversions to CudaTile and to Linalg. Each
/// rewrite replaces the unsupported op, or the unsupported form of an op, with
/// ops that CudaTile supports. After this pass, the graph is compatible with
/// CudaTile.
///
/// The pass applies these kinds of rewrite:
///  - Op forms with an unsupported type combination. The pattern does the
///    operation in a supported type. Then it converts the result to the type
///    that the user requested.
///  - Compound ops. The pattern replaces the op with a sequence of simpler ops
///    in the compute type of the op's element type.
///  - Primitive ops with unsupported element types or accuracy modes. Exact
///    fp8 comparisons and extrema use f16; other unsupported forms use f32.
///
/// A pattern emits a diagnostic and the pass fails if the pattern cannot
/// rewrite an op. A pattern that does not match leaves the op unchanged.
///
/// Add new rewrites for unsupported ops to this pass. Do not add them to
/// later passes.
struct ExpandOpsPass
    : public mlir::nv_tensor_ir::impl::ExpandOpsPassBase<ExpandOpsPass> {
  using ExpandOpsPassBase::ExpandOpsPassBase;

  void runOnOperation() override {
    MLIRContext *ctx = &getContext();
    bool rewriteFailureFlag = false;

    // Expand composite definitions before the generic promotion, since the
    // walk driver does not revisit newly created operations.
    RewritePatternSet patterns(ctx);
    for (StringRef name : getExpandedCompositeOpNames()) {
      patterns.add<ExpandCompositeOp>(name, ctx);
    }
    patterns.add<ExpandReduction>(ctx, rewriteFailureFlag);
    patterns.add<PromotePointwise>(ctx, /*benefit=*/1);
    patterns.add<RewriteMatmulOpPattern>(ctx, rewriteFailureFlag);
    walkAndApplyPatterns(getOperation(), std::move(patterns));

    if (rewriteFailureFlag) {
      signalPassFailure();
      return;
    }
  }
};
} // namespace
