// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Conversion/TensorToLinalg/TensorToLinalg.h"

#include "mlir/Conversion/MathToLibm/MathToLibm.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Transforms/DialectConversion.h"

namespace mlir::nv_tensor_ir {
#define GEN_PASS_DEF_CONVERTMATHTOLIBMPASS
#include "tensor_ir/Conversion/TensorToLinalg/Passes.h.inc"
} // namespace mlir::nv_tensor_ir

using namespace mlir;
using namespace mlir::nv_tensor_ir;

namespace {
struct ConvertMathToLibmPass
    : nv_tensor_ir::impl::ConvertMathToLibmPassBase<ConvertMathToLibmPass> {
  void runOnOperation() override;
};
} // namespace

void ConvertMathToLibmPass::runOnOperation() {
  RewritePatternSet patterns(&getContext());
  populateMathToLibmConversionPatterns(patterns);

  ConversionTarget target(getContext());
  target.addLegalDialect<arith::ArithDialect, BuiltinDialect, func::FuncDialect,
                         math::MathDialect, vector::VectorDialect>();
  // Lower only Math operations backed by portable ISO C99 <math.h> symbols.
  // Operations without portable libm exports (fabsf and roundeven on Windows
  // UCRT, rsqrt on POSIX and Windows, and integer math ops) remain legal for
  // ConvertToLLVM.
  target.addIllegalOp<
      math::AcosOp, math::AcoshOp, math::AsinOp, math::AsinhOp, math::AtanOp,
      math::Atan2Op, math::AtanhOp, math::CbrtOp, math::CeilOp, math::CosOp,
      math::CoshOp, math::ErfOp, math::ErfcOp, math::ExpOp, math::Exp2Op,
      math::ExpM1Op, math::FloorOp, math::FmaOp, math::LogOp, math::Log2Op,
      math::Log10Op, math::Log1pOp, math::PowFOp, math::RoundOp, math::SinOp,
      math::SinhOp, math::SqrtOp, math::TanOp, math::TanhOp, math::TruncOp>();
  if (failed(applyPartialConversion(getOperation(), target,
                                    std::move(patterns)))) {
    signalPassFailure();
  }
}
