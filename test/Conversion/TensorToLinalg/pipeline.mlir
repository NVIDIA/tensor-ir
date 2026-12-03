// RUN: tensor_ir-opt %s --tir-linalg-pipeline='stop-after=linalg' \
// RUN:   | FileCheck %s --check-prefix=LINALG
// RUN: tensor_ir-opt %s --tir-linalg-pipeline='stop-after=linalg-opt' \
// RUN:   | FileCheck %s --check-prefix=OPT
// RUN: tensor_ir-opt %s --tir-linalg-pipeline='stop-after=llvm' \
// RUN:   | FileCheck %s --check-prefix=LLVM --implicit-check-not=linalg. --implicit-check-not=memref.
// RUN: tensor_ir-opt %s --tir-linalg-pipeline \
// RUN:   | FileCheck %s --check-prefix=LLVM --implicit-check-not=linalg. --implicit-check-not=memref. --implicit-check-not=llvm.fptrunc
// RUN: tensor_ir-opt %s --tir-linalg-pipeline='use-libm' \
// RUN:   | FileCheck %s --check-prefix=LIBM --implicit-check-not=linalg. --implicit-check-not=memref. --implicit-check-not=@fabsf --implicit-check-not=@rsqrtf --implicit-check-not=llvm.fptrunc
// RUN: tensor_ir-opt %s --tir-linalg-pipeline='stop-after=linalg' --dump-pass-pipeline -o /dev/null 2>&1 \
// RUN:   | FileCheck %s --check-prefix=EARLY-PIPELINE
// RUN: tensor_ir-opt %s --tir-linalg-pipeline --dump-pass-pipeline -o /dev/null 2>&1 \
// RUN:   | FileCheck %s --check-prefix=LLVM-PIPELINE --implicit-check-not=arith-expand --implicit-check-not=convert-arith-to-llvm --implicit-check-not=convert-func-to-llvm --implicit-check-not=convert-math-to-llvm --implicit-check-not=finalize-memref-to-llvm --implicit-check-not=convert-cf-to-llvm
// RUN: tensor_ir-opt %s --tir-linalg-pipeline='use-libm' --dump-pass-pipeline -o /dev/null 2>&1 \
// RUN:   | FileCheck %s --check-prefix=LIBM-PIPELINE --implicit-check-not=arith-expand --implicit-check-not=convert-math-to-llvm

// EARLY-PIPELINE: Pass Manager with 2 passes:
// EARLY-PIPELINE-NEXT: builtin.module(
// EARLY-PIPELINE-NEXT: tir-expand-ops,
// EARLY-PIPELINE-NEXT: convert-tensor-to-linalg
// EARLY-PIPELINE-NEXT: )
// LLVM-PIPELINE: tir-expand-arith-ops
// LLVM-PIPELINE: convert-to-llvm
// LIBM-PIPELINE: tir-convert-math-to-libm
// LIBM-PIPELINE: tir-expand-arith-ops
// LIBM-PIPELINE: convert-to-llvm
// LIBM-PIPELINE-NOT: convert-to-llvm

// LINALG-LABEL: func.func @fuse_pointwise(
// LINALG: linalg.generic
// LINALG: arith.addf
// LINALG: linalg.generic
// LINALG: arith.mulf
// LINALG: return

// OPT-LABEL: func.func @fuse_pointwise(
// OPT: linalg.generic
// OPT: arith.addf
// OPT: arith.mulf
// OPT: linalg.yield
// OPT-NOT: linalg.generic
// OPT: return

// LLVM-LABEL: llvm.func @fuse_pointwise(
// LLVM: llvm.fadd
// LLVM: llvm.fmul
// LLVM: llvm.return
nv_tensor_ir.graph @fuse_pointwise(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
  %sum = add %a, %b : tensor<4xf32>
  %product = mul %sum, %b : tensor<4xf32>
  results %product : tensor<4xf32>
}

// LLVM-LABEL: llvm.func @portable_math_and_bf16(
//  LLVM-SAME:   %[[IN_ALLOC:.*]]: !llvm.ptr, %[[IN_PTR:.*]]: !llvm.ptr, %[[IN_OFF:.*]]: i64, %[[IN_SIZE:.*]]: i64, %[[IN_STRIDE:.*]]: i64)
//       LLVM:   %[[D0:.*]] = llvm.insertvalue %[[IN_ALLOC]], %{{.*}}[0]
//       LLVM:   %[[D1:.*]] = llvm.insertvalue %[[IN_PTR]], %[[D0]][1]
//       LLVM:   %[[D2:.*]] = llvm.insertvalue %[[IN_OFF]], %[[D1]][2]
//       LLVM:   %[[D3:.*]] = llvm.insertvalue %[[IN_SIZE]], %[[D2]][3, 0]
//       LLVM:   %[[IN_DESC:.*]] = llvm.insertvalue %[[IN_STRIDE]], %[[D3]][4, 0]
//       LLVM:   %[[OUT_DESC:.*]] = llvm.insertvalue %{{.*}}, %{{.*}}[4, 0]
//       LLVM:   %[[IN_BASE:.*]] = llvm.extractvalue %[[IN_DESC]][1]
//       LLVM:   %[[IN_GEP0:.*]] = llvm.getelementptr %[[IN_BASE]][%{{.*}}]
//       LLVM:   %[[IN_ELEM:.*]] = llvm.getelementptr {{.*}} %[[IN_GEP0]][%{{.*}}]
//       LLVM:   %[[VAL:.*]] = llvm.load %[[IN_ELEM]] : !llvm.ptr -> bf16
//       LLVM:   %[[ABS:.*]] = llvm.intr.fabs(%[[VAL]]) : (bf16) -> bf16
//       LLVM:   %[[EXP:.*]] = llvm.intr.exp(%[[ABS]]) : (bf16) -> bf16
//       LLVM:   %[[ONE:.*]] = llvm.mlir.constant(1.000000e+00 : bf16) : bf16
//       LLVM:   %[[SQRT:.*]] = llvm.intr.sqrt(%[[EXP]]) : (bf16) -> bf16
//       LLVM:   %[[INV:.*]] = llvm.fdiv %[[ONE]], %[[SQRT]] : bf16
//       LLVM:   %[[OUT_BASE:.*]] = llvm.extractvalue %[[OUT_DESC]][1]
//       LLVM:   %[[OUT_ELEM:.*]] = llvm.getelementptr {{.*}} %[[OUT_BASE]][%{{.*}}]
//       LLVM:   llvm.store %[[INV]], %[[OUT_ELEM]] : bf16, !llvm.ptr
//       LLVM:   llvm.return %[[OUT_DESC]]

// LIBM-LABEL: llvm.func @portable_math_and_bf16(
//  LIBM-SAME:   %[[IN_ALLOC:.*]]: !llvm.ptr, %[[IN_PTR:.*]]: !llvm.ptr, %[[IN_OFF:.*]]: i64, %[[IN_SIZE:.*]]: i64, %[[IN_STRIDE:.*]]: i64)
//       LIBM:   %[[D0:.*]] = llvm.insertvalue %[[IN_ALLOC]], %{{.*}}[0]
//       LIBM:   %[[D1:.*]] = llvm.insertvalue %[[IN_PTR]], %[[D0]][1]
//       LIBM:   %[[D2:.*]] = llvm.insertvalue %[[IN_OFF]], %[[D1]][2]
//       LIBM:   %[[D3:.*]] = llvm.insertvalue %[[IN_SIZE]], %[[D2]][3, 0]
//       LIBM:   %[[IN_DESC:.*]] = llvm.insertvalue %[[IN_STRIDE]], %[[D3]][4, 0]
//       LIBM:   %[[OUT_DESC:.*]] = llvm.insertvalue %{{.*}}, %{{.*}}[4, 0]
//       LIBM:   %[[IN_BASE:.*]] = llvm.extractvalue %[[IN_DESC]][1]
//       LIBM:   %[[IN_GEP0:.*]] = llvm.getelementptr %[[IN_BASE]][%{{.*}}]
//       LIBM:   %[[IN_ELEM:.*]] = llvm.getelementptr {{.*}} %[[IN_GEP0]][%{{.*}}]
//       LIBM:   %[[VAL:.*]] = llvm.load %[[IN_ELEM]] : !llvm.ptr -> bf16
//       LIBM:   %[[ABS:.*]] = llvm.intr.fabs(%[[VAL]]) : (bf16) -> bf16
//       LIBM:   %[[ABS_I16:.*]] = llvm.bitcast %[[ABS]] : bf16 to i16
//       LIBM:   %[[ABS_I32:.*]] = llvm.zext %[[ABS_I16]] : i16 to i32
//       LIBM:   %[[ABS_SHL:.*]] = llvm.shl %[[ABS_I32]], %{{.*}} : i32
//       LIBM:   %[[EXP_IN:.*]] = llvm.bitcast %[[ABS_SHL]] : i32 to f32
//       LIBM:   %[[EXP_F32:.*]] = llvm.call @expf(%[[EXP_IN]]) : (f32) -> f32
//       LIBM:   %[[IS_NAN:.*]] = llvm.fcmp "une" %[[EXP_F32]], %[[EXP_F32]] : f32
//       LIBM:   %[[EXP_BITS:.*]] = llvm.bitcast %[[EXP_F32]] : f32 to i32
//       LIBM:   %[[BIASED:.*]] = llvm.add %[[EXP_BITS]], %{{.*}} : i32
//       LIBM:   %[[SHIFTED:.*]] = llvm.lshr %[[BIASED]], %{{.*}} : i32
//       LIBM:   %[[TRUNC_I16:.*]] = llvm.trunc %[[SHIFTED]] : i32 to i16
//       LIBM:   %[[ROUNDED_I16:.*]] = llvm.select %[[IS_NAN]], %{{.*}}, %[[TRUNC_I16]] : i1, i16
//       LIBM:   %[[EXP_BF16:.*]] = llvm.bitcast %[[ROUNDED_I16]] : i16 to bf16
//       LIBM:   %[[ONE:.*]] = llvm.mlir.constant(1.000000e+00 : bf16) : bf16
//       LIBM:   %[[SQRT:.*]] = llvm.intr.sqrt(%[[EXP_BF16]]) : (bf16) -> bf16
//       LIBM:   %[[INV:.*]] = llvm.fdiv %[[ONE]], %[[SQRT]] : bf16
//       LIBM:   %[[OUT_BASE:.*]] = llvm.extractvalue %[[OUT_DESC]][1]
//       LIBM:   %[[OUT_ELEM:.*]] = llvm.getelementptr {{.*}} %[[OUT_BASE]][%{{.*}}]
//       LIBM:   llvm.store %[[INV]], %[[OUT_ELEM]] : bf16, !llvm.ptr
//       LIBM:   llvm.return %[[OUT_DESC]]
nv_tensor_ir.graph @portable_math_and_bf16(%a: tensor<4xbf16>) -> tensor<4xbf16> {
  %mag = abs %a : tensor<4xbf16>
  %exponent = exp %mag : tensor<4xbf16>
  %inv = rsqrt %exponent : tensor<4xbf16>
  results %inv : tensor<4xbf16>
}

// LLVM-LABEL: llvm.func @bf16_trunc_default(
//  LLVM-SAME:   %[[X:.*]]: f32) -> bf16
//   LLVM-NOT:   constrained.fptrunc
//       LLVM:   %[[IS_NAN:.*]] = llvm.fcmp "une" %[[X]], %[[X]] : f32
//       LLVM:   %[[BITS:.*]] = llvm.bitcast %[[X]] : f32 to i32
//       LLVM:   %[[BIASED:.*]] = llvm.add %[[BITS]], %{{.*}} : i32
//       LLVM:   %[[SHIFTED:.*]] = llvm.lshr %[[BIASED]], %{{.*}} : i32
//       LLVM:   %[[TRUNC:.*]] = llvm.trunc %[[SHIFTED]] : i32 to i16
//       LLVM:   %[[SEL:.*]] = llvm.select %[[IS_NAN]], %{{.*}}, %[[TRUNC]] : i1, i16
//       LLVM:   %[[RES:.*]] = llvm.bitcast %[[SEL]] : i16 to bf16
//       LLVM:   llvm.return %[[RES]] : bf16

// LIBM-LABEL: llvm.func @bf16_trunc_default(
//  LIBM-SAME:   %[[X:.*]]: f32) -> bf16
//   LIBM-NOT:   constrained.fptrunc
//       LIBM:   %[[IS_NAN:.*]] = llvm.fcmp "une" %[[X]], %[[X]] : f32
//       LIBM:   %[[BITS:.*]] = llvm.bitcast %[[X]] : f32 to i32
//       LIBM:   %[[BIASED:.*]] = llvm.add %[[BITS]], %{{.*}} : i32
//       LIBM:   %[[SHIFTED:.*]] = llvm.lshr %[[BIASED]], %{{.*}} : i32
//       LIBM:   %[[TRUNC:.*]] = llvm.trunc %[[SHIFTED]] : i32 to i16
//       LIBM:   %[[SEL:.*]] = llvm.select %[[IS_NAN]], %{{.*}}, %[[TRUNC]] : i1, i16
//       LIBM:   %[[RES:.*]] = llvm.bitcast %[[SEL]] : i16 to bf16
//       LIBM:   llvm.return %[[RES]] : bf16
func.func @bf16_trunc_default(%x: f32) -> bf16 {
  %r = arith.truncf %x : f32 to bf16
  return %r : bf16
}

// LLVM-LABEL: llvm.func @bf16_trunc_nearest_even(
//  LLVM-SAME:   %[[X:.*]]: f32) -> bf16
//   LLVM-NOT:   constrained.fptrunc
//       LLVM:   %[[IS_NAN:.*]] = llvm.fcmp "une" %[[X]], %[[X]] : f32
//       LLVM:   %[[BITS:.*]] = llvm.bitcast %[[X]] : f32 to i32
//       LLVM:   %[[BIASED:.*]] = llvm.add %[[BITS]], %{{.*}} : i32
//       LLVM:   %[[SHIFTED:.*]] = llvm.lshr %[[BIASED]], %{{.*}} : i32
//       LLVM:   %[[TRUNC:.*]] = llvm.trunc %[[SHIFTED]] : i32 to i16
//       LLVM:   %[[SEL:.*]] = llvm.select %[[IS_NAN]], %{{.*}}, %[[TRUNC]] : i1, i16
//       LLVM:   %[[RES:.*]] = llvm.bitcast %[[SEL]] : i16 to bf16
//       LLVM:   llvm.return %[[RES]] : bf16

// LIBM-LABEL: llvm.func @bf16_trunc_nearest_even(
//  LIBM-SAME:   %[[X:.*]]: f32) -> bf16
//   LIBM-NOT:   constrained.fptrunc
//       LIBM:   %[[IS_NAN:.*]] = llvm.fcmp "une" %[[X]], %[[X]] : f32
//       LIBM:   %[[BITS:.*]] = llvm.bitcast %[[X]] : f32 to i32
//       LIBM:   %[[BIASED:.*]] = llvm.add %[[BITS]], %{{.*}} : i32
//       LIBM:   %[[SHIFTED:.*]] = llvm.lshr %[[BIASED]], %{{.*}} : i32
//       LIBM:   %[[TRUNC:.*]] = llvm.trunc %[[SHIFTED]] : i32 to i16
//       LIBM:   %[[SEL:.*]] = llvm.select %[[IS_NAN]], %{{.*}}, %[[TRUNC]] : i1, i16
//       LIBM:   %[[RES:.*]] = llvm.bitcast %[[SEL]] : i16 to bf16
//       LIBM:   llvm.return %[[RES]] : bf16
func.func @bf16_trunc_nearest_even(%x: f32) -> bf16 {
  %r = arith.truncf %x to_nearest_even : f32 to bf16
  return %r : bf16
}

// LLVM-LABEL: llvm.func @bf16_trunc_toward_zero(
//  LLVM-SAME:   %[[X:.*]]: f32) -> bf16
//       LLVM:   %[[RES:.*]] = llvm.intr.experimental.constrained.fptrunc %[[X]] towardzero ignore : f32 to bf16
//       LLVM:   llvm.return %[[RES]] : bf16

// LIBM-LABEL: llvm.func @bf16_trunc_toward_zero(
//  LIBM-SAME:   %[[X:.*]]: f32) -> bf16
//       LIBM:   %[[RES:.*]] = llvm.intr.experimental.constrained.fptrunc %[[X]] towardzero ignore : f32 to bf16
//       LIBM:   llvm.return %[[RES]] : bf16
func.func @bf16_trunc_toward_zero(%x: f32) -> bf16 {
  %r = arith.truncf %x toward_zero : f32 to bf16
  return %r : bf16
}
