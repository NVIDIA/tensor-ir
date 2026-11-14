// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Conversion/TensorToCudaTile/TensorToCudaTile.h"
#include "tensor_ir/Dialect/TensorIR.h"

#include "mlir/Transforms/WalkPatternRewriteDriver.h"

#define DEBUG_TYPE "expand-ops"

#include "tensor_ir/Transform/Passes.h"

namespace mlir::nv_tensor_ir {

// Include the generated pass definitions.
#define GEN_PASS_DEF_EXPANDOPSPASS
#include "tensor_ir/Transform/Passes.h.inc"

} // namespace mlir::nv_tensor_ir

namespace mlir::nv_tensor_ir {
namespace {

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

/// Create a splat floating-point TensorIR constant of the given type.
Value createConstant(OpBuilder &rewriter, Location loc, RankedTensorType type,
                     const APFloat value) {
  auto scalarAttr = rewriter.getFloatAttr(type.getElementType(), value);
  auto denseAttr = DenseElementsAttr::get(type, scalarAttr);
  return ConstantOp::create(rewriter, loc, denseAttr);
}

struct FloatConstants {
  FloatConstants(FloatType type) : fltSem(type.getFloatSemantics()) {}

  const llvm::fltSemantics &fltSem;
  APFloat inf = APFloat::getInf(fltSem);
  APFloat one = APFloat::getOne(fltSem, /*negative=*/false);
  APFloat negOne = APFloat::getOne(fltSem, /*negative=*/true);
};

class Log1pOpPattern : public OpRewritePattern<Log1POp> {
public:
  Log1pOpPattern(MLIRContext *ctx, bool &errorFlag)
      : OpRewritePattern<Log1POp>(ctx, 1), errorFlag(errorFlag) {}

  llvm::LogicalResult
  matchAndRewrite(Log1POp op, mlir::PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();

    auto resultType = cast<RankedTensorType>(op.getResult().getType());
    if (!resultType.hasStaticShape()) {
      op.emitError("dynamic result shapes are not supported");
      errorFlag = true;
      return failure();
    }

    if (!resultType.getElementType().isFloat()) {
      op.emitError("non-float element types are not supported");
      errorFlag = true;
      return failure();
    }

    auto boolType = resultType.clone(rewriter.getI1Type());
    Value input = op.getOperand();
    auto cst = FloatConstants(cast<FloatType>(resultType.getElementType()));
    auto oeq = ComparatorAttr::get(getContext(), Comparator::oeq);

    // Implements Kahan's method for log(1 + x)
    // Check if rounded sum of `1 + x` is equal to 1. Use `x` if yes, otherwise
    // use the computed approximation
    // log1p(x): u = 1 + x;
    //   select(u == inf, u, select(u == 1, x, log(u) * (x / (u - 1))))
    // The `u == inf` case is needed since x / (u - 1) = inf / inf = NaN.
    Value one = createConstant(rewriter, loc, resultType, cst.one);
    Value u = AddOp::create(rewriter, loc, input, one);
    Value uMinusOne = SubOp::create(rewriter, loc, u, one);
    Value rhs = DivOp::create(rewriter, loc, input, uMinusOne);
    Value lhs = LogOp::create(rewriter, loc, u);
    Value log1pApprox = MulOp::create(rewriter, loc, lhs, rhs);
    Value isOne = CmpOp::create(rewriter, loc, boolType, oeq, u, one);
    Value approx =
        BinarySelectOp::create(rewriter, loc, isOne, input, log1pApprox);
    Value inf = createConstant(rewriter, loc, resultType, cst.inf);
    Value isInf = CmpOp::create(rewriter, loc, boolType, oeq, u, inf);
    Value result = BinarySelectOp::create(rewriter, loc, isInf, u, approx);
    rewriter.replaceOp(op, result);
    return success();
  }

private:
  bool &errorFlag;
};

class Expm1OpPattern : public OpRewritePattern<ExpM1Op> {
public:
  Expm1OpPattern(MLIRContext *ctx, bool &errorFlag)
      : OpRewritePattern<ExpM1Op>(ctx, 1), errorFlag(errorFlag) {}

  llvm::LogicalResult
  matchAndRewrite(ExpM1Op op, mlir::PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();

    auto resultType = cast<RankedTensorType>(op.getResult().getType());
    if (!resultType.hasStaticShape()) {
      op.emitError("dynamic result shapes are not supported");
      errorFlag = true;
      return failure();
    }

    if (!resultType.getElementType().isFloat()) {
      op.emitError("non-float element types are not supported");
      errorFlag = true;
      return failure();
    }

    auto boolType = resultType.clone(rewriter.getI1Type());
    Value input = op.getOperand();

    // Implements Kahan's method for exp(x) - 1
    // expm1(x): u = exp(x);
    //   select(u == inf, u, select(u == 1, x,
    //          select(u - 1 == -1, -1, (u - 1) * (x / log(u)))))
    // The `u == inf` case is needed since x / log(u) = inf / inf = NaN.

    MLIRContext *ctx = rewriter.getContext();
    auto cst = FloatConstants(cast<FloatType>(resultType.getElementType()));
    auto oeq = ComparatorAttr::get(ctx, Comparator::oeq);

    Value one = createConstant(rewriter, loc, resultType, cst.one);
    Value minusOne = createConstant(rewriter, loc, resultType, cst.negOne);
    Value u = ExpOp::create(rewriter, loc, input);
    Value logU = LogOp::create(rewriter, loc, u);
    Value rhs = DivOp::create(rewriter, loc, input, logU);
    Value um1 = SubOp::create(rewriter, loc, u, one);
    Value approx0 = MulOp::create(rewriter, loc, um1, rhs);
    Value isMinusOne =
        CmpOp::create(rewriter, loc, boolType, oeq, um1, minusOne);
    Value approx1 =
        BinarySelectOp::create(rewriter, loc, isMinusOne, minusOne, approx0);
    Value isOne = CmpOp::create(rewriter, loc, boolType, oeq, u, one);
    Value approx2 =
        BinarySelectOp::create(rewriter, loc, isOne, input, approx1);
    Value inf = createConstant(rewriter, loc, resultType, cst.inf);
    Value isInf = CmpOp::create(rewriter, loc, boolType, oeq, u, inf);
    Value result = BinarySelectOp::create(rewriter, loc, isInf, u, approx2);
    rewriter.replaceOp(op, result);
    return success();
  }

private:
  bool &errorFlag;
};

/// Expand Ops
///
/// Rewrites ops that Tensor IR accepts but CudaTile cannot represent directly.
/// The pass runs before the conversion to CudaTile. Each rewrite replaces the
/// unsupported op, or the unsupported form of an op, with ops that CudaTile
/// supports. After this pass, the graph is compatible with CudaTile.
///
/// The pass applies these kinds of rewrite:
///  - Op forms with an unsupported type combination. The pattern does the
///    operation in a supported type. Then it converts the result to the type
///    that the user requested.
///  - Compound ops. The pattern replaces the op with a sequence of simpler ops.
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

    RewritePatternSet patterns(ctx);
    patterns.add<RewriteMatmulOpPattern>(ctx, rewriteFailureFlag);
    patterns.add<Log1pOpPattern>(ctx, rewriteFailureFlag);
    patterns.add<Expm1OpPattern>(ctx, rewriteFailureFlag);
    walkAndApplyPatterns(getOperation(), std::move(patterns));

    if (rewriteFailureFlag) {
      signalPassFailure();
      return;
    }
  }
};
} // namespace
} // namespace mlir::nv_tensor_ir
