// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/TypeUtilities.h"

#include "llvm/ADT/STLExtras.h"

#include "Internal.h"
#include "stablehlo/dialect/ChloOps.h"
#include <type_traits>

using namespace mlir;
using namespace mlir::nv_tensor_ir;
using namespace mlir::nv_tensor_ir::stablehlo_to_tensor_ir;

namespace {
template <typename SourceOp, typename TargetOp>
struct ElementwiseUnaryOpConversion : public OpConversionPattern<SourceOp> {
  using OpConversionPattern<SourceOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(SourceOp op, typename SourceOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;
};

template <typename SourceOp, typename TargetOp, typename BoolTargetOp = void>
struct ElementwiseBinaryOpConversion : public OpConversionPattern<SourceOp> {
  using OpConversionPattern<SourceOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(SourceOp op, typename SourceOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;
};

struct NegateOpConversion : public OpConversionPattern<stablehlo::NegOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(stablehlo::NegOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;
};

struct SelectOpConversion : public OpConversionPattern<stablehlo::SelectOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(stablehlo::SelectOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;
};

struct CompareOpConversion : public OpConversionPattern<stablehlo::CompareOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(stablehlo::CompareOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;
};

struct ConvertOpConversion : public OpConversionPattern<stablehlo::ConvertOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(stablehlo::ConvertOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;
};

struct ClampOpConversion : public OpConversionPattern<stablehlo::ClampOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(stablehlo::ClampOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;
};
} // namespace

template <typename SourceOp, typename TargetOp>
LogicalResult ElementwiseUnaryOpConversion<SourceOp, TargetOp>::matchAndRewrite(
    SourceOp op, typename SourceOp::Adaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  RankedTensorType resultType =
      getResultType(*this->getTypeConverter(), op->getResult(0).getType());
  if (!resultType ||
      !isSupportedArithmeticElementType(resultType.getElementType())) {
    return rewriter.notifyMatchFailure(op, "unsupported result type");
  }
  rewriter.replaceOpWithNewOp<TargetOp>(op, resultType,
                                        adaptor.getOperands()[0]);
  return success();
}

template <typename SourceOp, typename TargetOp, typename BoolTargetOp>
LogicalResult ElementwiseBinaryOpConversion<SourceOp, TargetOp, BoolTargetOp>::
    matchAndRewrite(SourceOp op, typename SourceOp::Adaptor adaptor,
                    ConversionPatternRewriter &rewriter) const {
  RankedTensorType resultType =
      getResultType(*this->getTypeConverter(), op->getResult(0).getType());
  if (!resultType ||
      !isSupportedArithmeticElementType(resultType.getElementType())) {
    return rewriter.notifyMatchFailure(op, "unsupported result type");
  }
  ValueRange operands = adaptor.getOperands();
  if constexpr (!std::is_void_v<BoolTargetOp>) {
    if (resultType.getElementType().isInteger(1)) {
      rewriter.replaceOpWithNewOp<BoolTargetOp>(op, resultType, operands[0],
                                                operands[1]);
      return success();
    }
  }
  rewriter.replaceOpWithNewOp<TargetOp>(op, resultType, operands[0],
                                        operands[1]);
  return success();
}

LogicalResult
NegateOpConversion::matchAndRewrite(stablehlo::NegOp op, OpAdaptor adaptor,
                                    ConversionPatternRewriter &rewriter) const {
  RankedTensorType resultType =
      getResultType(*getTypeConverter(), op.getType());
  if (!resultType ||
      !isSupportedArithmeticElementType(resultType.getElementType()) ||
      resultType.getElementType().isInteger(1)) {
    return rewriter.notifyMatchFailure(op, "unsupported type");
  }
  if (isa<FloatType>(resultType.getElementType())) {
    rewriter.replaceOpWithNewOp<NegOp>(op, resultType, adaptor.getOperand());
  } else {
    rewriter.replaceOpWithNewOp<NegIOp>(op, resultType, adaptor.getOperand());
  }
  return success();
}

LogicalResult
SelectOpConversion::matchAndRewrite(stablehlo::SelectOp op, OpAdaptor adaptor,
                                    ConversionPatternRewriter &rewriter) const {
  RankedTensorType resultType =
      getResultType(*getTypeConverter(), op.getType());
  if (!resultType) {
    return rewriter.notifyMatchFailure(op, "unsupported type");
  }
  auto isCompatibleValue = [&](Value v) {
    auto t = dyn_cast<RankedTensorType>(v.getType());
    return t && t.getElementType() == resultType.getElementType() &&
           t.getRank() == resultType.getRank() &&
           succeeded(
               verifyCompatibleShape(t.getShape(), resultType.getShape()));
  };
  auto isValidPred = [&](Value v) {
    auto t = dyn_cast<RankedTensorType>(v.getType());
    if (!t || !t.getElementType().isInteger(1)) {
      return false;
    }
    return t.getRank() == 0 || (t.getRank() == resultType.getRank() &&
                                succeeded(verifyCompatibleShape(
                                    t.getShape(), resultType.getShape())));
  };
  if (!isValidPred(adaptor.getPred()) ||
      !isCompatibleValue(adaptor.getOnTrue()) ||
      !isCompatibleValue(adaptor.getOnFalse())) {
    return rewriter.notifyMatchFailure(op, "unsupported operand shape");
  }
  Location loc = op.getLoc();
  Value onTrue =
      broadcastToType(rewriter, loc, adaptor.getOnTrue(), resultType);
  Value onFalse =
      broadcastToType(rewriter, loc, adaptor.getOnFalse(), resultType);
  auto predicateType = RankedTensorType::get(
      resultType.getShape(), IntegerType::get(op.getContext(), 1));
  Value predicate =
      broadcastToType(rewriter, loc, adaptor.getPred(), predicateType, onTrue);
  rewriter.replaceOpWithNewOp<BinarySelectOp>(op, resultType, predicate, onTrue,
                                              onFalse);
  return success();
}

bool stablehlo_to_tensor_ir::isCompareTypeCompatible(
    std::optional<stablehlo::ComparisonType> compareType, Type elementType,
    bool isConvertedType) {
  if (!compareType || *compareType == stablehlo::ComparisonType::NOTYPE) {
    return true;
  }
  switch (*compareType) {
  case stablehlo::ComparisonType::FLOAT:
    return isa<FloatType>(elementType);
  case stablehlo::ComparisonType::SIGNED:
    return isConvertedType
               ? elementType.isSignedInteger()
               : (elementType.isSignlessInteger() && !elementType.isInteger(1));
  case stablehlo::ComparisonType::UNSIGNED:
    return elementType.isUnsignedInteger() || elementType.isInteger(1);
  case stablehlo::ComparisonType::TOTALORDER:
  case stablehlo::ComparisonType::WEAKORDER:
    return false;
  case stablehlo::ComparisonType::NOTYPE:
    return true;
  }
  return false;
}

/// Computes the most-static common shape across `shapes`, or std::nullopt if
/// ranks differ or any static extents disagree.
static std::optional<SmallVector<int64_t>>
reconcileCompatibleShapes(ArrayRef<ArrayRef<int64_t>> shapes) {
  if (shapes.empty()) {
    return std::nullopt;
  }
  SmallVector<int64_t> common = llvm::to_vector(shapes.front());
  for (ArrayRef<int64_t> shape : shapes.drop_front()) {
    if (shape.size() != common.size()) {
      return std::nullopt;
    }
    for (auto [dst, ext] : llvm::zip(common, shape)) {
      if (ShapedType::isDynamic(ext)) {
        continue;
      }
      if (ShapedType::isDynamic(dst)) {
        dst = ext;
      } else if (dst != ext) {
        return std::nullopt;
      }
    }
  }
  return common;
}

static Value maybeShapeCast(ConversionPatternRewriter &rewriter, Location loc,
                            Value value, RankedTensorType targetType) {
  if (value.getType() == targetType) {
    return value;
  }
  return ShapeCastOp::create(rewriter, loc, targetType, value);
}

LogicalResult CompareOpConversion::matchAndRewrite(
    stablehlo::CompareOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  RankedTensorType resultType =
      getResultType(*getTypeConverter(), op.getType());
  auto lhsType = dyn_cast<RankedTensorType>(adaptor.getLhs().getType());
  auto rhsType = dyn_cast<RankedTensorType>(adaptor.getRhs().getType());
  if (!resultType || !lhsType || !rhsType ||
      lhsType.getElementType() != rhsType.getElementType()) {
    return rewriter.notifyMatchFailure(op, "unsupported type");
  }
  Type elementType = lhsType.getElementType();
  bool isFloat = isa<FloatType>(elementType);
  if ((!isFloat && !isa<IntegerType>(elementType)) ||
      !isSupportedArithmeticElementType(elementType)) {
    return rewriter.notifyMatchFailure(op, "unsupported operand type");
  }
  if (!isCompareTypeCompatible(op.getCompareType(), elementType,
                               /*isConvertedType=*/true)) {
    return rewriter.notifyMatchFailure(op, "unsupported comparison type");
  }
  std::optional<SmallVector<int64_t>> commonShape = reconcileCompatibleShapes(
      {lhsType.getShape(), rhsType.getShape(), resultType.getShape()});
  if (!commonShape) {
    return rewriter.notifyMatchFailure(op, "incompatible operand shapes");
  }

  Location loc = op.getLoc();
  RankedTensorType operandType = lhsType.clone(*commonShape);
  RankedTensorType cmpResultType = resultType.clone(*commonShape);
  Value lhs = maybeShapeCast(rewriter, loc, adaptor.getLhs(), operandType);
  Value rhs = maybeShapeCast(rewriter, loc, adaptor.getRhs(), operandType);

  auto finish = [&](Value cmpResult) -> LogicalResult {
    Value finalResult = maybeShapeCast(rewriter, loc, cmpResult, resultType);
    rewriter.replaceOp(op, finalResult);
    return success();
  };

  // StableHLO orders i1 as unsigned (false < true), whereas nv_tensor_ir.cmp
  // treats i1 as signed. Lower ordered i1 comparisons with boolean ops.
  if (elementType.isInteger(1)) {
    switch (op.getComparisonDirection()) {
    case stablehlo::ComparisonDirection::EQ: {
      Value eq =
          CmpOp::create(rewriter, loc, cmpResultType, Comparator::eq, lhs, rhs);
      return finish(eq);
    }
    case stablehlo::ComparisonDirection::NE: {
      Value ne = CmpOp::create(rewriter, loc, cmpResultType, Comparator::neq,
                               lhs, rhs);
      return finish(ne);
    }
    case stablehlo::ComparisonDirection::GT: {
      Value notRhs = NotOp::create(rewriter, loc, cmpResultType, rhs);
      Value gt = AndOp::create(rewriter, loc, cmpResultType, lhs, notRhs);
      return finish(gt);
    }
    case stablehlo::ComparisonDirection::GE: {
      Value notRhs = NotOp::create(rewriter, loc, cmpResultType, rhs);
      Value ge = OrOp::create(rewriter, loc, cmpResultType, lhs, notRhs);
      return finish(ge);
    }
    case stablehlo::ComparisonDirection::LT: {
      Value notLhs = NotOp::create(rewriter, loc, cmpResultType, lhs);
      Value lt = AndOp::create(rewriter, loc, cmpResultType, notLhs, rhs);
      return finish(lt);
    }
    case stablehlo::ComparisonDirection::LE: {
      Value notLhs = NotOp::create(rewriter, loc, cmpResultType, lhs);
      Value le = OrOp::create(rewriter, loc, cmpResultType, notLhs, rhs);
      return finish(le);
    }
    }
  }

  // Every float direction is ordered except NE, which is the unordered `une`:
  // IEEE 754 defines `NaN != x` as true, and the ordered `one` would make it
  // false.
  Comparator comparator;
  switch (op.getComparisonDirection()) {
  case stablehlo::ComparisonDirection::EQ:
    comparator = isFloat ? Comparator::oeq : Comparator::eq;
    break;
  case stablehlo::ComparisonDirection::NE:
    comparator = isFloat ? Comparator::une : Comparator::neq;
    break;
  case stablehlo::ComparisonDirection::GE:
    comparator = isFloat ? Comparator::oge : Comparator::ge;
    break;
  case stablehlo::ComparisonDirection::GT:
    comparator = isFloat ? Comparator::ogt : Comparator::gt;
    break;
  case stablehlo::ComparisonDirection::LE:
    comparator = isFloat ? Comparator::ole : Comparator::le;
    break;
  case stablehlo::ComparisonDirection::LT:
    comparator = isFloat ? Comparator::olt : Comparator::lt;
    break;
  }
  Value cmp = CmpOp::create(rewriter, loc, cmpResultType, comparator, lhs, rhs);
  return finish(cmp);
}

LogicalResult ConvertOpConversion::matchAndRewrite(
    stablehlo::ConvertOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  RankedTensorType resultType =
      getResultType(*getTypeConverter(), op.getType());
  auto inputType = dyn_cast<RankedTensorType>(adaptor.getOperand().getType());
  if (!resultType || !inputType) {
    return rewriter.notifyMatchFailure(op, "unsupported type");
  }
  std::optional<SmallVector<int64_t>> commonShape =
      reconcileCompatibleShapes({inputType.getShape(), resultType.getShape()});
  if (!commonShape) {
    return rewriter.notifyMatchFailure(op, "incompatible operand shape");
  }
  Location loc = op.getLoc();
  Value input = maybeShapeCast(rewriter, loc, adaptor.getOperand(),
                               inputType.clone(*commonShape));
  Value converted =
      ConvertOp::create(rewriter, loc, resultType.clone(*commonShape), input);
  Value finalResult = maybeShapeCast(rewriter, loc, converted, resultType);
  rewriter.replaceOp(op, finalResult);
  return success();
}

LogicalResult
ClampOpConversion::matchAndRewrite(stablehlo::ClampOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter) const {
  RankedTensorType resultType =
      getResultType(*getTypeConverter(), op.getType());
  if (!resultType ||
      !isSupportedArithmeticElementType(resultType.getElementType())) {
    return rewriter.notifyMatchFailure(op, "unsupported type");
  }
  auto isCompatibleShape = [&](Value v) {
    auto t = dyn_cast<RankedTensorType>(v.getType());
    return t && t.getElementType() == resultType.getElementType() &&
           t.getRank() == resultType.getRank() &&
           succeeded(
               verifyCompatibleShape(t.getShape(), resultType.getShape()));
  };
  auto isValidBound = [&](Value v) {
    auto t = dyn_cast<RankedTensorType>(v.getType());
    if (!t || t.getElementType() != resultType.getElementType()) {
      return false;
    }
    return t.getRank() == 0 || isCompatibleShape(v);
  };
  if (!isValidBound(adaptor.getMin()) || !isValidBound(adaptor.getMax()) ||
      !isCompatibleShape(adaptor.getOperand())) {
    return rewriter.notifyMatchFailure(op, "unsupported bound shape");
  }
  Location loc = op.getLoc();
  Value operand =
      broadcastToType(rewriter, loc, adaptor.getOperand(), resultType);
  Value lower =
      broadcastToType(rewriter, loc, adaptor.getMin(), resultType, operand);
  Value upper =
      broadcastToType(rewriter, loc, adaptor.getMax(), resultType, operand);
  if (resultType.getElementType().isInteger(1)) {
    Value lowerBounded =
        OrOp::create(rewriter, loc, resultType, lower, operand);
    rewriter.replaceOpWithNewOp<AndOp>(op, resultType, upper, lowerBounded);
    return success();
  }
  Value lowerBounded = MaxOp::create(rewriter, loc, resultType, lower, operand);
  rewriter.replaceOpWithNewOp<MinOp>(op, resultType, upper, lowerBounded);
  return success();
}

static Type toSignless(Type type) {
  if (auto integerType = dyn_cast<IntegerType>(type)) {
    if (!integerType.isSignless()) {
      return IntegerType::get(type.getContext(), integerType.getWidth());
    }
  }
  return type;
}

TypedAttr stablehlo_to_tensor_ir::getScalarAttribute(Attribute attr) {
  if (auto dense = dyn_cast<DenseElementsAttr>(attr)) {
    if (!dense.isSplat()) {
      return nullptr;
    }
    attr = dense.getSplatValue<Attribute>();
  }
  return isa<FloatAttr, IntegerAttr>(attr) ? cast<TypedAttr>(attr) : nullptr;
}

static Type getTranslatedScalarOpResultType(Operation &op) {
  if (op.getNumResults() != 1) {
    return nullptr;
  }
  if (auto constant = dyn_cast<stablehlo::ConstantOp>(op)) {
    TypedAttr scalar = getScalarAttribute(constant.getValue());
    return scalar ? toSignless(scalar.getType()) : Type();
  }
  auto operandType = dyn_cast<RankedTensorType>(
      op.getNumOperands() > 0 ? op.getOperand(0).getType()
                              : op.getResult(0).getType());
  auto resultType = dyn_cast<RankedTensorType>(op.getResult(0).getType());
  if (!operandType || !resultType) {
    return nullptr;
  }
  Type elementType = operandType.getElementType();
  if (!isSupportedArithmeticElementType(elementType)) {
    return nullptr;
  }
  if (isa<stablehlo::AddOp, stablehlo::SubtractOp, stablehlo::MulOp,
          stablehlo::MaxOp, stablehlo::MinOp, stablehlo::AndOp, stablehlo::OrOp,
          stablehlo::XorOp, stablehlo::SelectOp, stablehlo::ClampOp>(op)) {
    return toSignless(resultType.getElementType());
  }
  if (auto compare = dyn_cast<stablehlo::CompareOp>(op)) {
    if (!isCompareTypeCompatible(compare.getCompareType(), elementType,
                                 /*isConvertedType=*/false)) {
      return nullptr;
    }
    return IntegerType::get(op.getContext(), 1);
  }
  return nullptr;
}

bool stablehlo_to_tensor_ir::canTranslateScalarBody(
    Block &sourceBody, ArrayRef<RankedTensorType> resultTypes) {
  if (sourceBody.getNumArguments() != 2 * resultTypes.size()) {
    return false;
  }
  DenseMap<Value, Type> scalarTypes;
  for (size_t i = 0; i < resultTypes.size(); ++i) {
    Type scalarType = toSignless(resultTypes[i].getElementType());
    scalarTypes[sourceBody.getArgument(i)] = scalarType;
    scalarTypes[sourceBody.getArgument(resultTypes.size() + i)] = scalarType;
  }
  for (Operation &sourceOp : sourceBody.without_terminator()) {
    for (Value operand : sourceOp.getOperands()) {
      if (!scalarTypes.contains(operand)) {
        return false;
      }
    }
    Type resType = getTranslatedScalarOpResultType(sourceOp);
    if (!resType) {
      return false;
    }
    scalarTypes[sourceOp.getResult(0)] = resType;
  }
  Operation *terminator = sourceBody.getTerminator();
  if (terminator->getNumOperands() != resultTypes.size()) {
    return false;
  }
  for (auto [operand, resultType] :
       llvm::zip_equal(terminator->getOperands(), resultTypes)) {
    auto it = scalarTypes.find(operand);
    if (it == scalarTypes.end() ||
        it->second != toSignless(resultType.getElementType())) {
      return false;
    }
  }
  return true;
}

static Value convertScalarBodyOp(Operation &op, ValueRange operands,
                                 OpBuilder &builder) {
  Location loc = op.getLoc();
  if (auto constant = dyn_cast<stablehlo::ConstantOp>(op)) {
    TypedAttr scalar = getScalarAttribute(constant.getValue());
    if (auto integer = dyn_cast<IntegerAttr>(scalar)) {
      scalar =
          IntegerAttr::get(toSignless(integer.getType()), integer.getValue());
    }
    return arith::ConstantOp::create(builder, loc, scalar);
  }

  auto operandType = cast<RankedTensorType>(op.getNumOperands() > 0
                                                ? op.getOperand(0).getType()
                                                : op.getResult(0).getType());
  Type elementType = operandType.getElementType();
  bool isFloat = isa<FloatType>(elementType);
  bool isBool = elementType.isInteger(1);
  bool isUnsigned = elementType.isUnsignedInteger() || isBool;

  if (isa<stablehlo::AddOp>(op)) {
    if (isBool) {
      return arith::OrIOp::create(builder, loc, operands[0], operands[1]);
    }
    if (isFloat) {
      return arith::AddFOp::create(builder, loc, operands[0], operands[1]);
    }
    return arith::AddIOp::create(builder, loc, operands[0], operands[1]);
  }
  if (isa<stablehlo::SubtractOp>(op)) {
    if (isFloat) {
      return arith::SubFOp::create(builder, loc, operands[0], operands[1]);
    }
    return arith::SubIOp::create(builder, loc, operands[0], operands[1]);
  }
  if (isa<stablehlo::MulOp>(op)) {
    if (isBool) {
      return arith::AndIOp::create(builder, loc, operands[0], operands[1]);
    }
    if (isFloat) {
      return arith::MulFOp::create(builder, loc, operands[0], operands[1]);
    }
    return arith::MulIOp::create(builder, loc, operands[0], operands[1]);
  }
  if (isa<stablehlo::MaxOp>(op)) {
    if (isFloat) {
      return arith::MaximumFOp::create(builder, loc, operands[0], operands[1]);
    }
    if (isUnsigned) {
      return arith::MaxUIOp::create(builder, loc, operands[0], operands[1]);
    }
    return arith::MaxSIOp::create(builder, loc, operands[0], operands[1]);
  }
  if (isa<stablehlo::MinOp>(op)) {
    if (isFloat) {
      return arith::MinimumFOp::create(builder, loc, operands[0], operands[1]);
    }
    if (isUnsigned) {
      return arith::MinUIOp::create(builder, loc, operands[0], operands[1]);
    }
    return arith::MinSIOp::create(builder, loc, operands[0], operands[1]);
  }
  if (isa<stablehlo::AndOp>(op)) {
    return arith::AndIOp::create(builder, loc, operands[0], operands[1]);
  }
  if (isa<stablehlo::OrOp>(op)) {
    return arith::OrIOp::create(builder, loc, operands[0], operands[1]);
  }
  if (isa<stablehlo::XorOp>(op)) {
    return arith::XOrIOp::create(builder, loc, operands[0], operands[1]);
  }
  if (isa<stablehlo::SelectOp>(op)) {
    return arith::SelectOp::create(builder, loc, operands[0], operands[1],
                                   operands[2]);
  }
  if (isa<stablehlo::ClampOp>(op)) {
    if (isFloat) {
      Value lower =
          arith::MaximumFOp::create(builder, loc, operands[0], operands[1]);
      return arith::MinimumFOp::create(builder, loc, operands[2], lower);
    }
    if (isUnsigned) {
      Value lower =
          arith::MaxUIOp::create(builder, loc, operands[0], operands[1]);
      return arith::MinUIOp::create(builder, loc, operands[2], lower);
    }
    Value lower =
        arith::MaxSIOp::create(builder, loc, operands[0], operands[1]);
    return arith::MinSIOp::create(builder, loc, operands[2], lower);
  }
  if (auto compare = dyn_cast<stablehlo::CompareOp>(op)) {
    using FloatPredicate = arith::CmpFPredicate;
    using IntegerPredicate = arith::CmpIPredicate;
    FloatPredicate floatPredicate;
    IntegerPredicate integerPredicate;
    switch (compare.getComparisonDirection()) {
    case stablehlo::ComparisonDirection::EQ:
      floatPredicate = FloatPredicate::OEQ;
      integerPredicate = IntegerPredicate::eq;
      break;
    case stablehlo::ComparisonDirection::NE:
      floatPredicate = FloatPredicate::UNE;
      integerPredicate = IntegerPredicate::ne;
      break;
    case stablehlo::ComparisonDirection::GE:
      floatPredicate = FloatPredicate::OGE;
      integerPredicate =
          isUnsigned ? IntegerPredicate::uge : IntegerPredicate::sge;
      break;
    case stablehlo::ComparisonDirection::GT:
      floatPredicate = FloatPredicate::OGT;
      integerPredicate =
          isUnsigned ? IntegerPredicate::ugt : IntegerPredicate::sgt;
      break;
    case stablehlo::ComparisonDirection::LE:
      floatPredicate = FloatPredicate::OLE;
      integerPredicate =
          isUnsigned ? IntegerPredicate::ule : IntegerPredicate::sle;
      break;
    case stablehlo::ComparisonDirection::LT:
      floatPredicate = FloatPredicate::OLT;
      integerPredicate =
          isUnsigned ? IntegerPredicate::ult : IntegerPredicate::slt;
      break;
    }
    if (isFloat) {
      return arith::CmpFOp::create(builder, loc, floatPredicate, operands[0],
                                   operands[1]);
    }
    return arith::CmpIOp::create(builder, loc, integerPredicate, operands[0],
                                 operands[1]);
  }
  llvm_unreachable("canTranslateScalarBody must validate ops beforehand");
}

void stablehlo_to_tensor_ir::translateScalarBody(
    Block &sourceBody, Region &targetRegion,
    ArrayRef<RankedTensorType> resultTypes, Location loc,
    ConversionPatternRewriter &rewriter) {
  SmallVector<Type> argTypes;
  argTypes.reserve(2 * resultTypes.size());
  for (int copy = 0; copy < 2; ++copy) {
    for (RankedTensorType type : resultTypes) {
      argTypes.push_back(toSignless(type.getElementType()));
    }
  }
  SmallVector<Location> argLocs(argTypes.size(), loc);
  Block *body = rewriter.createBlock(&targetRegion, {}, argTypes, argLocs);

  IRMapping mapping;
  mapping.map(sourceBody.getArguments(), body->getArguments());
  for (Operation &sourceOp : sourceBody.without_terminator()) {
    SmallVector<Value> operands;
    operands.reserve(sourceOp.getNumOperands());
    for (Value operand : sourceOp.getOperands()) {
      operands.push_back(mapping.lookup(operand));
    }
    Value result = convertScalarBodyOp(sourceOp, operands, rewriter);
    mapping.map(sourceOp.getResult(0), result);
  }

  SmallVector<Value> yielded;
  Operation *terminator = sourceBody.getTerminator();
  yielded.reserve(terminator->getNumOperands());
  for (Value operand : terminator->getOperands()) {
    yielded.push_back(mapping.lookup(operand));
  }
  YieldOp::create(rewriter, loc, yielded);
}

void stablehlo_to_tensor_ir::populateElementwisePatterns(
    const TypeConverter &typeConverter, RewritePatternSet &patterns) {
  MLIRContext *context = patterns.getContext();
  patterns
      .add<ElementwiseUnaryOpConversion<stablehlo::AbsOp, AbsOp>,
           ElementwiseUnaryOpConversion<stablehlo::CeilOp, CeilOp>,
           ElementwiseUnaryOpConversion<stablehlo::FloorOp, FloorOp>,
           ElementwiseUnaryOpConversion<stablehlo::CosineOp, CosOp>,
           ElementwiseUnaryOpConversion<stablehlo::SineOp, SinOp>,
           ElementwiseUnaryOpConversion<stablehlo::TanOp, TanOp>,
           ElementwiseUnaryOpConversion<stablehlo::ExpOp, ExpOp>,
           ElementwiseUnaryOpConversion<stablehlo::Expm1Op, ExpM1Op>,
           ElementwiseUnaryOpConversion<stablehlo::LogOp, LogOp>,
           ElementwiseUnaryOpConversion<stablehlo::Log1pOp, Log1POp>,
           ElementwiseUnaryOpConversion<stablehlo::RsqrtOp, RsqrtOp>,
           ElementwiseUnaryOpConversion<stablehlo::SqrtOp, SqrtOp>,
           ElementwiseUnaryOpConversion<stablehlo::TanhOp, TanhFwdOp>,
           ElementwiseUnaryOpConversion<stablehlo::LogisticOp, SigmoidFwdOp>,
           ElementwiseUnaryOpConversion<stablehlo::NotOp, NotOp>,
           ElementwiseUnaryOpConversion<chlo::ErfOp, ErfOp>>(typeConverter,
                                                             context);
  // stablehlo.remainder follows the sign of the dividend, like TensorIR's rem
  // and unlike its mod (floored). For i1, StableHLO defines add/max as logical
  // OR and mul/min as logical AND.
  patterns.add<ElementwiseBinaryOpConversion<stablehlo::AddOp, AddOp, OrOp>,
               ElementwiseBinaryOpConversion<stablehlo::SubtractOp, SubOp>,
               ElementwiseBinaryOpConversion<stablehlo::MulOp, MulOp, AndOp>,
               ElementwiseBinaryOpConversion<stablehlo::DivOp, DivOp>,
               ElementwiseBinaryOpConversion<stablehlo::MaxOp, MaxOp, OrOp>,
               ElementwiseBinaryOpConversion<stablehlo::MinOp, MinOp, AndOp>,
               ElementwiseBinaryOpConversion<stablehlo::PowOp, PowOp>,
               ElementwiseBinaryOpConversion<stablehlo::RemOp, RemOp>,
               ElementwiseBinaryOpConversion<stablehlo::Atan2Op, Atan2Op>,
               ElementwiseBinaryOpConversion<stablehlo::AndOp, AndOp>,
               ElementwiseBinaryOpConversion<stablehlo::OrOp, OrOp>,
               ElementwiseBinaryOpConversion<stablehlo::XorOp, XorOp>>(
      typeConverter, context);
  patterns.add<NegateOpConversion, SelectOpConversion, CompareOpConversion,
               ConvertOpConversion, ClampOpConversion>(typeConverter, context);
}
