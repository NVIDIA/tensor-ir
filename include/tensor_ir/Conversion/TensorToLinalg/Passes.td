// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef TENSOR_IR_CONVERSION_TENSORTOLINALG_PASSES
#define TENSOR_IR_CONVERSION_TENSORTOLINALG_PASSES

include "mlir/Pass/PassBase.td"

def TensorToLinalgConversionPass
    : Pass<"convert-tensor-to-linalg", "mlir::ModuleOp"> {
  let summary = "Convert public TensorIR operations to Linalg and Tensor";
  let description = [{
    Converts the supported public TensorIR operation set to tensor-semantics
    Linalg, Tensor, SCF, Arith, Math, and Func operations. TensorIR operations
    that are not in the OSS release are deliberately outside this
    pass's conversion contract and remain legal.

    The input must be in the form `tir-expand-ops` produces: composite
    operations are expanded, and arithmetic and built-in reductions operate in
    their evaluation types. Operations implementing `DynamicDimsOpInterface`
    must provide explicit `dynamic_dims` for every dynamic result dimension.
  }];
  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::func::FuncDialect",
    "mlir::linalg::LinalgDialect",
    "mlir::math::MathDialect",
    "mlir::scf::SCFDialect",
    "mlir::tensor::TensorDialect",
  ];
}

def ConvertMathToLibmPass
    : Pass<"tir-convert-math-to-libm", "mlir::ModuleOp"> {
  let summary = "Lower Math operations with portable C99 libm symbols to libm calls";
  let description = [{
    Lowers Math dialect operations backed by portable ISO C99 `<math.h>`
    library exports (`acos`..`trunc`, including `erf`, `exp`, `fma`, `log`,
    and `tanh`) to `func.func` declarations and calls using upstream
    `populateMathToLibmConversionPatterns`.

    Operations without portable library exports across POSIX `libm` and
    Windows UCRT (`math.absf`, `math.roundeven`, `math.rsqrt`, and integer
    `math` operations) remain legal so subsequent LLVM conversion lowers them
    directly to LLVM intrinsics.
  }];
  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::func::FuncDialect",
    "mlir::vector::VectorDialect",
  ];
}

def ExpandArithOpsPass : Pass<"tir-expand-arith-ops"> {
  let summary = "Expand Arith operations for portable LLVM lowering";
  let description = [{
    Expands `arith.ceildivsi`, `arith.ceildivui`, `arith.floordivsi`,
    `arith.scaling_extf`, `arith.scaling_truncf`, IEEE-like
    `arith.flush_denormals`, `arith.extf` (`bf16` to `f32`), and
    default-rounded or `to_nearest_even` `arith.truncf` (`f32` to `bf16`)
    operations on scalars and static shapes into elementary Arith integer and
    floating-point operations.

    `arith.truncf` operations with explicit directed rounding modes
    (`downward`, `upward`, `toward_zero`, `to_nearest_away`) remain legal so
    subsequent LLVM conversion lowers them through constrained floating-point
    truncation intrinsics with their requested rounding semantics.
  }];
  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::vector::VectorDialect",
  ];
}

#endif // TENSOR_IR_CONVERSION_TENSORTOLINALG_PASSES
