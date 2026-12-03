// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Conversion/TensorToLinalg/TensorToLinalg.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Transforms/Passes.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Transforms/DialectConversion.h"

#include "llvm/ADT/APFloat.h"

namespace mlir::nv_tensor_ir {
#define GEN_PASS_DEF_EXPANDARITHOPSPASS
#include "tensor_ir/Conversion/TensorToLinalg/Passes.h.inc"
} // namespace mlir::nv_tensor_ir

using namespace mlir;
using namespace mlir::nv_tensor_ir;

namespace {
struct NormalizeNearestEvenBF16TruncPattern
    : OpRewritePattern<arith::TruncFOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::TruncFOp op,
                                PatternRewriter &rewriter) const override;
};

struct ExpandArithOpsPass
    : nv_tensor_ir::impl::ExpandArithOpsPassBase<ExpandArithOpsPass> {
  void runOnOperation() override;
};
} // namespace

static bool hasStaticOrScalarShape(Type type) {
  if (auto shapedType = dyn_cast<ShapedType>(type)) {
    return shapedType.hasStaticShape();
  }
  return true;
}

static bool isBF16ToF32Ext(arith::ExtFOp op) {
  Type operandType = op.getIn().getType();
  if (!hasStaticOrScalarShape(operandType)) {
    return false;
  }
  return getElementTypeOrSelf(operandType).isBF16() &&
         getElementTypeOrSelf(op.getType()).isF32();
}

static bool isF32ToBF16Trunc(arith::TruncFOp op) {
  Type operandType = op.getIn().getType();
  if (!hasStaticOrScalarShape(operandType)) {
    return false;
  }
  return getElementTypeOrSelf(operandType).isF32() &&
         getElementTypeOrSelf(op.getType()).isBF16();
}

LogicalResult NormalizeNearestEvenBF16TruncPattern::matchAndRewrite(
    arith::TruncFOp op, PatternRewriter &rewriter) const {
  if (!isF32ToBF16Trunc(op) ||
      op.getRoundingmode() != arith::RoundingMode::to_nearest_even) {
    return rewriter.notifyMatchFailure(
        op, "not an f32-to-bf16 truncf with explicit to_nearest_even");
  }
  Type resultType = op.getType();
  Value input = op.getIn();
  arith::FastMathFlagsAttr fastmath = op.getFastmathAttr();
  rewriter.replaceOpWithNewOp<arith::TruncFOp>(
      op, resultType, input, arith::RoundingModeAttr{}, fastmath);
  return success();
}

void ExpandArithOpsPass::runOnOperation() {
  RewritePatternSet patterns(&getContext());
  arith::populateCeilFloorDivExpandOpsPatterns(patterns);
  arith::populateExpandScalingExtTruncPatterns(patterns);
  arith::populateExpandFlushDenormalsPatterns(patterns);
  arith::populateExpandBFloat16Patterns(patterns);
  patterns.add<NormalizeNearestEvenBF16TruncPattern>(&getContext());

  ConversionTarget target(getContext());
  target.addLegalDialect<arith::ArithDialect, vector::VectorDialect>();
  target
      .addIllegalOp<arith::CeilDivSIOp, arith::CeilDivUIOp, arith::FloorDivSIOp,
                    arith::ScalingExtFOp, arith::ScalingTruncFOp>();
  target.addDynamicallyLegalOp<arith::FlushDenormalsOp>(
      [](arith::FlushDenormalsOp op) {
        Type type = op.getType();
        if (!hasStaticOrScalarShape(type)) {
          return true;
        }
        auto floatType = dyn_cast<FloatType>(getElementTypeOrSelf(type));
        if (!floatType) {
          return true;
        }
        return !llvm::APFloatBase::isIEEELikeFP(floatType.getFloatSemantics());
      });
  target.addDynamicallyLegalOp<arith::ExtFOp>(
      [](arith::ExtFOp op) { return !isBF16ToF32Ext(op); });
  target.addDynamicallyLegalOp<arith::TruncFOp>([](arith::TruncFOp op) {
    if (!isF32ToBF16Trunc(op)) {
      return true;
    }
    std::optional<arith::RoundingMode> rounding = op.getRoundingmode();
    return rounding.has_value() &&
           *rounding != arith::RoundingMode::to_nearest_even;
  });

  if (failed(applyPartialConversion(getOperation(), target,
                                    std::move(patterns)))) {
    signalPassFailure();
  }
}
