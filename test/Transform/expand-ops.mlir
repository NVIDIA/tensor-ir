// RUN: tensor_ir-opt -materialize-default-strides --tir-expand-ops -split-input-file %s | FileCheck %s

// CHECK-LABEL: @matmul_bf16_bf16_bf16
nv_tensor_ir.graph @matmul_bf16_bf16_bf16(
  %a: tensor<128x64xbf16>,
  %b: tensor<64x128xbf16>) -> (
    tensor<128x128xbf16>) {
  %c = matmul(%a, %b) : (tensor<128x64xbf16>, tensor<64x128xbf16>) -> tensor<128x128xbf16>
  // CHECK: %[[res:.*]] = matmul(%{{.*}}, %{{.*}}) : (tensor<128x64xbf16>, tensor<64x128xbf16>) -> tensor<128x128xf32>
  // CHECK: %{{.*}} = convert %[[res]] : tensor<128x128xf32> -> tensor<128x128xbf16>
  results %c : tensor<128x128xbf16>
}

// -----

// CHECK-LABEL: @matmul_bf16_bf16_f16
nv_tensor_ir.graph @matmul_bf16_bf16_f16(
  %a: tensor<128x64xbf16>,
  %b: tensor<64x128xbf16>) -> (
    tensor<128x128xf16>) {
  %c = matmul(%a, %b) : (tensor<128x64xbf16>, tensor<64x128xbf16>) -> tensor<128x128xf16>
  // CHECK: %[[res:.*]] = matmul(%{{.*}}, %{{.*}}) : (tensor<128x64xbf16>, tensor<64x128xbf16>) -> tensor<128x128xf32>
  // CHECK: %{{.*}} = convert %[[res]] : tensor<128x128xf32> -> tensor<128x128xf16>
  results %c : tensor<128x128xf16>
}

// -----

// CHECK-LABEL: @matmul_f32_f32_f16
nv_tensor_ir.graph @matmul_f32_f32_f16(
  %a: tensor<128x64xf32>,
  %b: tensor<64x128xf32>) -> (
    tensor<128x128xf16>) {
  %c = matmul(%a, %b) : (tensor<128x64xf32>, tensor<64x128xf32>) -> tensor<128x128xf16>
  // CHECK: %[[res:.*]] = matmul(%{{.*}}, %{{.*}}) : (tensor<128x64xf32>, tensor<64x128xf32>) -> tensor<128x128xf32>
  // CHECK: %{{.*}} = convert %[[res]] : tensor<128x128xf32> -> tensor<128x128xf16>
  results %c : tensor<128x128xf16>
}

// -----

// CHECK-LABEL: @matmul_bf16_bf16_bf16_acc
nv_tensor_ir.graph @matmul_bf16_bf16_bf16_acc(
  %a: tensor<128x64xbf16>,
  %b: tensor<64x128xbf16>,
  %acc: tensor<128x128xbf16>) -> (
    tensor<128x128xbf16>) {
  // CHECK: %[[acc:.*]] = convert %{{.*}} : tensor<128x128xbf16> -> tensor<128x128xf32>
  %c = matmul(%a, %b) accum(%acc : tensor<128x128xbf16>) : (tensor<128x64xbf16>, tensor<64x128xbf16>) -> tensor<128x128xbf16>
  // CHECK: %[[res:.*]] = matmul(%{{.*}}, %{{.*}}) accum(%[[acc]] : tensor<128x128xf32>) : (tensor<128x64xbf16>, tensor<64x128xbf16>) -> tensor<128x128xf32>
  // CHECK: %{{.*}} = convert %[[res]] : tensor<128x128xf32> -> tensor<128x128xbf16>
  results %c : tensor<128x128xbf16>
}

// -----

// CHECK-LABEL: nv_tensor_ir.graph @tir_log1p
// CHECK-SAME:    %[[X:.+]]: tensor<32x32xf32>
// CHECK-NOT:   log1p
// CHECK:         %[[ONE:.+]] = constant dense<1.000000e+00> : tensor<32x32xf32>
// CHECK:         %[[U:.+]] = add %[[X]], %[[ONE]]
// CHECK-DAG:     %[[UM1:.+]] = sub %[[U]], %[[ONE]]
// CHECK-DAG:     %[[RATIO:.+]] = div %[[X]], %[[UM1]]
// CHECK-DAG:     %[[LOG:.+]] = log %[[U]]
// CHECK:         %[[APPROX:.+]] = mul %[[LOG]], %[[RATIO]]
// CHECK:         %[[IS_ONE:.+]] = cmp %[[U]] oeq %[[ONE]]
// CHECK:         %[[SEL_ONE:.+]] = binary_select %[[IS_ONE]], %[[X]], %[[APPROX]]
// CHECK:         %[[INF:.+]] = constant dense<0x7F800000> : tensor<32x32xf32>
// CHECK:         %[[IS_INF:.+]] = cmp %[[U]] oeq %[[INF]]
// CHECK:         %[[SEL_INF:.+]] = binary_select %[[IS_INF]], %[[U]], %[[SEL_ONE]]
// CHECK:         results %[[SEL_INF]] : tensor<32x32xf32>
nv_tensor_ir.graph @tir_log1p(
    %input: tensor<32x32xf32>) -> tensor<32x32xf32> {
  %result = log1p %input : tensor<32x32xf32>
  results %result : tensor<32x32xf32>
}

// -----

// CHECK-LABEL: nv_tensor_ir.graph @tir_expm1
// CHECK-SAME:    %[[X:.+]]: tensor<32x32xf32>
// CHECK-NOT:   expm1
// CHECK-DAG:     %[[ONE:.+]] = constant dense<1.000000e+00> : tensor<32x32xf32>
// CHECK-DAG:     %[[MINUS_ONE:.+]] = constant dense<-1.000000e+00> : tensor<32x32xf32>
// CHECK:         %[[U:.+]] = exp %[[X]]
// CHECK-DAG:     %[[LOG:.+]] = log %[[U]]
// CHECK-DAG:     %[[RATIO:.+]] = div %[[X]], %[[LOG]]
// CHECK-DAG:     %[[UM1:.+]] = sub %[[U]], %[[ONE]]
// CHECK:         %[[APPROX:.+]] = mul %[[UM1]], %[[RATIO]]
// CHECK:         %[[IS_M1:.+]] = cmp %[[UM1]] oeq %[[MINUS_ONE]]
// CHECK:         %[[SEL_M1:.+]] = binary_select %[[IS_M1]], %[[MINUS_ONE]], %[[APPROX]]
// CHECK:         %[[IS_ONE:.+]] = cmp %[[U]] oeq %[[ONE]]
// CHECK:         %[[SEL_ONE:.+]] = binary_select %[[IS_ONE]], %[[X]], %[[SEL_M1]]
// CHECK:         %[[INF:.+]] = constant dense<0x7F800000> : tensor<32x32xf32>
// CHECK:         %[[IS_INF:.+]] = cmp %[[U]] oeq %[[INF]]
// CHECK:         %[[SEL_INF:.+]] = binary_select %[[IS_INF]], %[[U]], %[[SEL_ONE]]
// CHECK:         results %[[SEL_INF]] : tensor<32x32xf32>
nv_tensor_ir.graph @tir_expm1(
    %input: tensor<32x32xf32>) -> tensor<32x32xf32> {
  %result = expm1 %input : tensor<32x32xf32>
  results %result : tensor<32x32xf32>
}

// -----

// CHECK-LABEL: nv_tensor_ir.graph @expand_elu_fwd(
//  CHECK-SAME:   %[[X:.*]]: tensor<8xbf16>
//       CHECK:   %[[X32:.*]] = convert %[[X]] : tensor<8xbf16> -> tensor<8xf32>
//       CHECK:   %[[HALF:.*]] = constant dense<5.000000e-01> : tensor<8xf32>
//       CHECK:   %[[HALF_X:.*]] = mul %[[HALF]], %[[X32]] : tensor<8xf32>
//       CHECK:   %[[T:.*]] = tanh_fwd %[[HALF_X]] : tensor<8xf32>
//       CHECK:   %[[TWICE_T:.*]] = add %[[T]], %[[T]] : tensor<8xf32>
//       CHECK:   %[[ONE:.*]] = constant dense<1.000000e+00> : tensor<8xf32>
//       CHECK:   %[[DENOM:.*]] = sub %[[ONE]], %[[T]] : tensor<8xf32>
//       CHECK:   %[[EXPM1:.*]] = div %[[TWICE_T]], %[[DENOM]] : tensor<8xf32>
//       CHECK:   %[[BETA:.*]] = constant dense<2.000000e+00> : tensor<8xf32>
//       CHECK:   %[[NEGATIVE:.*]] = mul %[[BETA]], %[[EXPM1]] : tensor<8xf32>
//       CHECK:   %[[ZERO:.*]] = constant dense<0.000000e+00> : tensor<8xf32>
//       CHECK:   %[[POSITIVE:.*]] = cmp %[[X32]] ogt %[[ZERO]] : tensor<8xf32>
//       CHECK:   %[[RESULT32:.*]] = binary_select %[[POSITIVE]], %[[X32]], %[[NEGATIVE]] : tensor<8xf32>
//       CHECK:   %[[RESULT:.*]] = convert %[[RESULT32]] : tensor<8xf32> -> tensor<8xbf16>
//       CHECK:   results %[[RESULT]] : tensor<8xbf16>
nv_tensor_ir.graph @expand_elu_fwd(%x: tensor<8xbf16>) -> tensor<8xbf16> {
  %r = elu_fwd <beta=2.0> %x : tensor<8xbf16>
  results %r : tensor<8xbf16>
}

// -----

// CHECK-LABEL: nv_tensor_ir.graph @expand_sigmoid_fwd(
//  CHECK-SAME:   %[[X:.*]]: tensor<8xbf16>
//       CHECK:   %[[X32:.*]] = convert %[[X]] : tensor<8xbf16> -> tensor<8xf32>
//       CHECK:   %[[NEG:.*]] = neg %[[X32]] : tensor<8xf32>
//       CHECK:   %[[EXP:.*]] = exp %[[NEG]] <rounding_mode = approx> : tensor<8xf32>
//       CHECK:   %[[ONE:.*]] = constant dense<1.000000e+00> : tensor<8xf32>
//       CHECK:   %[[DENOM:.*]] = add %[[ONE]], %[[EXP]] : tensor<8xf32>
//       CHECK:   %[[RESULT32:.*]] = div %[[ONE]], %[[DENOM]] : tensor<8xf32>
//       CHECK:   %[[RESULT:.*]] = convert %[[RESULT32]] : tensor<8xf32> -> tensor<8xbf16>
//       CHECK:   results %[[RESULT]] : tensor<8xbf16>
nv_tensor_ir.graph @expand_sigmoid_fwd(%x: tensor<8xbf16>) -> tensor<8xbf16> {
  %r = sigmoid_fwd %x : tensor<8xbf16>
  results %r : tensor<8xbf16>
}

// -----

// CHECK-LABEL: nv_tensor_ir.graph @expand_swish_fwd(
//  CHECK-SAME:   %[[X:.*]]: tensor<8xbf16>
//       CHECK:   %[[X32:.*]] = convert %[[X]] : tensor<8xbf16> -> tensor<8xf32>
//       CHECK:   %[[BETA:.*]] = constant dense<2.000000e+00> : tensor<8xf32>
//       CHECK:   %[[SCALED:.*]] = mul %[[BETA]], %[[X32]] : tensor<8xf32>
//       CHECK:   %[[NEG:.*]] = neg %[[SCALED]] : tensor<8xf32>
//       CHECK:   %[[EXP:.*]] = exp %[[NEG]] <rounding_mode = approx> : tensor<8xf32>
//       CHECK:   %[[ONE:.*]] = constant dense<1.000000e+00> : tensor<8xf32>
//       CHECK:   %[[DENOM:.*]] = add %[[ONE]], %[[EXP]] : tensor<8xf32>
//       CHECK:   %[[RESULT32:.*]] = div %[[X32]], %[[DENOM]] : tensor<8xf32>
//       CHECK:   %[[RESULT:.*]] = convert %[[RESULT32]] : tensor<8xf32> -> tensor<8xbf16>
//       CHECK:   results %[[RESULT]] : tensor<8xbf16>
nv_tensor_ir.graph @expand_swish_fwd(%x: tensor<8xbf16>) -> tensor<8xbf16> {
  %r = swish_fwd <beta=2.0> %x : tensor<8xbf16>
  results %r : tensor<8xbf16>
}

// -----

// CHECK-LABEL: nv_tensor_ir.graph @expand_gelu_approx_tanh_fwd(
//  CHECK-SAME:   %[[X:.*]]: tensor<8xbf16>
//       CHECK:   %[[X32:.*]] = convert %[[X]] : tensor<8xbf16> -> tensor<8xf32>
//       CHECK:   %[[SCALE:.*]] = constant dense<0.797884583> : tensor<8xf32>
//       CHECK:   %[[COEFF:.*]] = constant dense<4.471500e-02> : tensor<8xf32>
//       CHECK:   %[[ONE:.*]] = constant dense<1.000000e+00> : tensor<8xf32>
//       CHECK:   %[[HALF:.*]] = constant dense<5.000000e-01> : tensor<8xf32>
//       CHECK:   %[[SQUARE:.*]] = mul %[[X32]], %[[X32]] : tensor<8xf32>
//       CHECK:   %[[CUBE:.*]] = mul %[[SQUARE]], %[[X32]] : tensor<8xf32>
//       CHECK:   %[[CUBIC_TERM:.*]] = mul %[[COEFF]], %[[CUBE]] : tensor<8xf32>
//       CHECK:   %[[SUM:.*]] = add %[[X32]], %[[CUBIC_TERM]] : tensor<8xf32>
//       CHECK:   %[[SCALED:.*]] = mul %[[SCALE]], %[[SUM]] : tensor<8xf32>
//       CHECK:   %[[TANH:.*]] = tanh_fwd %[[SCALED]] : tensor<8xf32>
//       CHECK:   %[[FACTOR:.*]] = add %[[ONE]], %[[TANH]] : tensor<8xf32>
//       CHECK:   %[[HALF_X:.*]] = mul %[[HALF]], %[[X32]] : tensor<8xf32>
//       CHECK:   %[[RESULT32:.*]] = mul %[[HALF_X]], %[[FACTOR]] : tensor<8xf32>
//       CHECK:   %[[RESULT:.*]] = convert %[[RESULT32]] : tensor<8xf32> -> tensor<8xbf16>
//       CHECK:   results %[[RESULT]] : tensor<8xbf16>
nv_tensor_ir.graph @expand_gelu_approx_tanh_fwd(%x: tensor<8xbf16>) -> tensor<8xbf16> {
  %r = gelu_approx_tanh_fwd %x : tensor<8xbf16>
  results %r : tensor<8xbf16>
}

// -----

// CHECK-LABEL: nv_tensor_ir.graph @reduce_bf16(
//  CHECK-SAME:   %[[X:.*]]: tensor<4x4xbf16>
//       CHECK:   %[[X32:.*]] = convert %[[X]] : tensor<4x4xbf16> -> tensor<4x4xf32>
//       CHECK:   %[[SUM:.*]] = reduce(%[[X32]]) <dimensions = [1], reduction_mode = <add>> {test.keep} : tensor<4x4xf32> -> tensor<4x1xf32>
//       CHECK:   %[[RESULT:.*]] = convert %[[SUM]] : tensor<4x1xf32> -> tensor<4x1xbf16>
//       CHECK:   %[[MAX:.*]] = reduce(%[[X]]) <dimensions = [1], reduction_mode = <max>> : tensor<4x4xbf16> -> tensor<4x1xbf16>
//       CHECK:   results %[[RESULT]], %[[MAX]] : tensor<4x1xbf16>, tensor<4x1xbf16>
nv_tensor_ir.graph @reduce_bf16(%x: tensor<4x4xbf16>) -> (tensor<4x1xbf16>, tensor<4x1xbf16>) {
  %r = reduce(%x)<dimensions=[1], reduction_mode=<add>> {test.keep} : tensor<4x4xbf16> -> tensor<4x1xbf16>
  %m = reduce(%x)<dimensions=[1], reduction_mode=<max>> : tensor<4x4xbf16> -> tensor<4x1xbf16>
  results %r, %m : tensor<4x1xbf16>, tensor<4x1xbf16>
}

// -----

// Exact fp8 reductions need only f16 for CudaTile support.
// CHECK-LABEL: nv_tensor_ir.graph @reduce_fp8(
//  CHECK-SAME:   %[[X:.*]]: tensor<4x4xf8E5M2>
//       CHECK:   %[[X16:.*]] = convert %[[X]] : tensor<4x4xf8E5M2> -> tensor<4x4xf16>
//       CHECK:   %[[MAX:.*]] = reduce(%[[X16]]) <dimensions = [1], reduction_mode = <max>> : tensor<4x4xf16> -> tensor<4x1xf16>
//       CHECK:   %[[RESULT:.*]] = convert %[[MAX]] : tensor<4x1xf16> -> tensor<4x1xf8E5M2>
//       CHECK:   results %[[RESULT]]
nv_tensor_ir.graph @reduce_fp8(%x: tensor<4x4xf8E5M2>) -> tensor<4x1xf8E5M2> {
  %m = reduce(%x)<dimensions=[1], reduction_mode=<max>> : tensor<4x4xf8E5M2> -> tensor<4x1xf8E5M2>
  results %m : tensor<4x1xf8E5M2>
}

// -----

// Supported primitives retain f16 without a compute-type trait.
// CHECK-LABEL: nv_tensor_ir.graph @f16_one_rounding_ops(
//  CHECK-SAME:    %[[X:[^:]+]]: tensor<8xf16>, %[[Y:[^:]+]]: tensor<8xf16>
//   CHECK-NOT:   convert
//       CHECK:   %[[SUM:.*]] = add %[[X]], %[[Y]] : tensor<8xf16>
//       CHECK:   %[[LT:.*]] = cmp %[[X]] olt %[[Y]] : tensor<8xf16>
//       CHECK:   %[[T:.*]] = tanh_fwd %[[SUM]] : tensor<8xf16>
//       CHECK:   %[[EXP:.*]] = exp %[[T]] : tensor<8xf16>
//       CHECK:   %[[POW:.*]] = pow %[[EXP]], %[[Y]] : (tensor<8xf16>, tensor<8xf16>) -> tensor<8xf16>
//   CHECK-NOT:   convert
//       CHECK:   results %[[SUM]], %[[LT]], %[[POW]]
nv_tensor_ir.graph @f16_one_rounding_ops(%x: tensor<8xf16>, %y: tensor<8xf16>)
    -> (tensor<8xf16>, tensor<8xi1>, tensor<8xf16>) {
  %sum = add %x, %y : tensor<8xf16>
  %lt = cmp %x olt %y : tensor<8xf16>
  %t = tanh_fwd %sum : tensor<8xf16>
  %exp = exp %t : tensor<8xf16>
  %pow = pow %exp, %y : (tensor<8xf16>, tensor<8xf16>) -> tensor<8xf16>
  results %sum, %lt, %pow : tensor<8xf16>, tensor<8xi1>, tensor<8xf16>
}

// -----

// CHECK-LABEL: nv_tensor_ir.graph @f16_div(
//  CHECK-SAME:   %[[X:.*]]: tensor<8xf16>, %[[Y:.*]]: tensor<8xf16>
//       CHECK:   %[[X32:.*]] = convert %[[X]] : tensor<8xf16> -> tensor<8xf32>
//       CHECK:   %[[Y32:.*]] = convert %[[Y]] : tensor<8xf16> -> tensor<8xf32>
//       CHECK:   %[[Q32:.*]] = div %[[X32]], %[[Y32]] : tensor<8xf32>
//       CHECK:   %[[Q:.*]] = convert %[[Q32]] : tensor<8xf32> -> tensor<8xf16>
//       CHECK:   results %[[Q]]
nv_tensor_ir.graph @f16_div(%x: tensor<8xf16>, %y: tensor<8xf16>) -> tensor<8xf16> {
  %q = div %x, %y : tensor<8xf16>
  results %q : tensor<8xf16>
}

// -----

// Fp8 arithmetic is legalized without a compute-type trait. Comparisons use
// f16, addition uses f32, and select only moves values.
// CHECK-LABEL: nv_tensor_ir.graph @fp8_ops(
//  CHECK-SAME:   %[[X:.*]]: tensor<8xf8E4M3FN>
//       CHECK:   %[[X32:.*]] = convert %[[X]] : tensor<8xf8E4M3FN> -> tensor<8xf32>
//       CHECK:   %[[SUM32:.*]] = add %[[X32]], %[[X32]] : tensor<8xf32>
//       CHECK:   %[[SUM:.*]] = convert %[[SUM32]] : tensor<8xf32> -> tensor<8xf8E4M3FN>
//       CHECK:   %[[SUM_WIDE:.*]] = convert %[[SUM]] : tensor<8xf8E4M3FN> -> tensor<8xf16>
//       CHECK:   %[[X_WIDE:.*]] = convert %[[X]] : tensor<8xf8E4M3FN> -> tensor<8xf16>
//       CHECK:   %[[GT:.*]] = cmp %[[SUM_WIDE]] ogt %[[X_WIDE]] : tensor<8xf16>
//       CHECK:   %[[SEL:.*]] = binary_select %[[GT]], %[[SUM]], %[[X]] : tensor<8xf8E4M3FN>
//       CHECK:   results %[[SUM]], %[[GT]], %[[SEL]]
nv_tensor_ir.graph @fp8_ops(%x: tensor<8xf8E4M3FN>)
    -> (tensor<8xf8E4M3FN>, tensor<8xi1>, tensor<8xf8E4M3FN>) {
  %sum = add %x, %x : tensor<8xf8E4M3FN>
  %gt = cmp %sum ogt %x : tensor<8xf8E4M3FN>
  %sel = binary_select %gt, %sum, %x : tensor<8xf8E4M3FN>
  results %sum, %gt, %sel : tensor<8xf8E4M3FN>, tensor<8xi1>, tensor<8xf8E4M3FN>
}

// -----

// Kahan's log1p runs in f32 and rounds once to f16.
// CHECK-LABEL: nv_tensor_ir.graph @log1p_f16(
//  CHECK-SAME:   %[[X:.*]]: tensor<8xf16>
//       CHECK:   %[[X32:.*]] = convert %[[X]] : tensor<8xf16> -> tensor<8xf32>
//       CHECK:   %[[U:.*]] = add %[[X32]], %{{.*}} : tensor<8xf32>
//       CHECK:   log %[[U]] : tensor<8xf32>
//       CHECK:   %[[RESULT32:.*]] = binary_select %{{.*}}, %[[U]], %{{.*}} : tensor<8xf32>
//       CHECK:   %[[RESULT:.*]] = convert %[[RESULT32]] : tensor<8xf32> -> tensor<8xf16>
//       CHECK:   results %[[RESULT]]
nv_tensor_ir.graph @log1p_f16(%x: tensor<8xf16>) -> tensor<8xf16> {
  %r = log1p %x : tensor<8xf16>
  results %r : tensor<8xf16>
}

// -----

// CHECK-LABEL: nv_tensor_ir.graph @gelu_f16(
//  CHECK-SAME:   %[[X:.*]]: tensor<8xf16>
//       CHECK:   %[[X32:.*]] = convert %[[X]] : tensor<8xf16> -> tensor<8xf32>
//       CHECK:   %[[SQRT2:.*]] = constant dense<1.41421354> : tensor<8xf32>
//       CHECK:   %[[SCALED:.*]] = div %[[X32]], %[[SQRT2]] : tensor<8xf32>
//       CHECK:   %[[ERF:.*]] = erf %[[SCALED]] : tensor<8xf32>
//       CHECK:   %[[ONE:.*]] = constant dense<1.000000e+00> : tensor<8xf32>
//       CHECK:   %[[FACTOR:.*]] = add %[[ONE]], %[[ERF]] : tensor<8xf32>
//       CHECK:   %[[HALF:.*]] = constant dense<5.000000e-01> : tensor<8xf32>
//       CHECK:   %[[HALF_X:.*]] = mul %[[HALF]], %[[X32]] : tensor<8xf32>
//       CHECK:   %[[RESULT32:.*]] = mul %[[HALF_X]], %[[FACTOR]] : tensor<8xf32>
//       CHECK:   %[[RESULT:.*]] = convert %[[RESULT32]] : tensor<8xf32> -> tensor<8xf16>
//       CHECK:   results %[[RESULT]]
nv_tensor_ir.graph @gelu_f16(%x: tensor<8xf16>) -> tensor<8xf16> {
  %r = gelu_fwd %x : tensor<8xf16>
  results %r : tensor<8xf16>
}

// -----

// CHECK-LABEL: nv_tensor_ir.graph @erf_bf16(
//  CHECK-SAME:   %[[X:.*]]: tensor<8xbf16>
//       CHECK:   %[[X32:.*]] = convert %[[X]] : tensor<8xbf16> -> tensor<8xf32>
//       CHECK:   %[[ERF:.*]] = erf %[[X32]] : tensor<8xf32>
//       CHECK:   %[[RESULT:.*]] = convert %[[ERF]] : tensor<8xf32> -> tensor<8xbf16>
//       CHECK:   results %[[RESULT]]
nv_tensor_ir.graph @erf_bf16(%x: tensor<8xbf16>) -> tensor<8xbf16> {
  %r = erf %x : tensor<8xbf16>
  results %r : tensor<8xbf16>
}

// -----

// A unit beta needs no scaling.
// CHECK-LABEL: nv_tensor_ir.graph @elu_unit_beta(
//  CHECK-SAME:   %[[X:.*]]: tensor<8xf32>
//       CHECK:   %[[EXPM1:.*]] = div
//   CHECK-NOT:   mul
//       CHECK:   %[[POSITIVE:.*]] = cmp %[[X]] ogt %{{.*}} : tensor<8xf32>
//       CHECK:   %[[RESULT:.*]] = binary_select %[[POSITIVE]], %[[X]], %[[EXPM1]] : tensor<8xf32>
nv_tensor_ir.graph @elu_unit_beta(%x: tensor<8xf32>) -> tensor<8xf32> {
  %r = elu_fwd <beta=1.0> %x : tensor<8xf32>
  results %r : tensor<8xf32>
}

// -----

// CHECK-LABEL: nv_tensor_ir.graph @tir_log1p_dynamic(
//  CHECK-SAME:   %[[X:.*]]: tensor<32x?xf32>
//       CHECK:   %[[ONE_SCALAR:.*]] = constant 1.000000e+00 : f32
//       CHECK:   %[[ONE:.*]] = splat %[[ONE_SCALAR]] : tensor<32x?xf32>
//       CHECK:   %[[U:.*]] = add %[[X]], %[[ONE]] : tensor<32x?xf32>
//       CHECK:   %[[UM1:.*]] = sub %[[U]], %[[ONE]] : tensor<32x?xf32>
//       CHECK:   %[[RATIO:.*]] = div %[[X]], %[[UM1]] : tensor<32x?xf32>
//       CHECK:   %[[LOG:.*]] = log %[[U]] : tensor<32x?xf32>
//       CHECK:   %[[APPROX:.*]] = mul %[[LOG]], %[[RATIO]] : tensor<32x?xf32>
//       CHECK:   %[[IS_ONE:.*]] = cmp %[[U]] oeq %[[ONE]] : tensor<32x?xf32>
//       CHECK:   %[[SEL_ONE:.*]] = binary_select %[[IS_ONE]], %[[X]], %[[APPROX]] : tensor<32x?xf32>
//       CHECK:   %[[INF_SCALAR:.*]] = constant 0x7F800000 : f32
//       CHECK:   %[[INF:.*]] = splat %[[INF_SCALAR]] : tensor<32x?xf32>
//       CHECK:   %[[IS_INF:.*]] = cmp %[[U]] oeq %[[INF]] : tensor<32x?xf32>
//       CHECK:   %[[LOG1P:.*]] = binary_select %[[IS_INF]], %[[U]], %[[SEL_ONE]] : tensor<32x?xf32>
//       CHECK:   results %[[LOG1P]] : tensor<32x?xf32>
nv_tensor_ir.graph @tir_log1p_dynamic(
    %input: tensor<32x?xf32>) -> tensor<32x?xf32> {
  %result = log1p %input : tensor<32x?xf32>
  results %result : tensor<32x?xf32>
}

// -----

// CHECK-LABEL: nv_tensor_ir.graph @tir_expm1_dynamic(
//  CHECK-SAME:   %[[X:.*]]: tensor<32x?xf32>
//       CHECK:   %[[ONE_SCALAR:.*]] = constant 1.000000e+00 : f32
//       CHECK:   %[[ONE:.*]] = splat %[[ONE_SCALAR]] : tensor<32x?xf32>
//       CHECK:   %[[MINUS_ONE_SCALAR:.*]] = constant -1.000000e+00 : f32
//       CHECK:   %[[MINUS_ONE:.*]] = splat %[[MINUS_ONE_SCALAR]] : tensor<32x?xf32>
//       CHECK:   %[[U:.*]] = exp %[[X]] : tensor<32x?xf32>
//       CHECK:   %[[LOG:.*]] = log %[[U]] : tensor<32x?xf32>
//       CHECK:   %[[RATIO:.*]] = div %[[X]], %[[LOG]] : tensor<32x?xf32>
//       CHECK:   %[[UM1:.*]] = sub %[[U]], %[[ONE]] : tensor<32x?xf32>
//       CHECK:   %[[APPROX:.*]] = mul %[[UM1]], %[[RATIO]] : tensor<32x?xf32>
//       CHECK:   %[[IS_M1:.*]] = cmp %[[UM1]] oeq %[[MINUS_ONE]] : tensor<32x?xf32>
//       CHECK:   %[[SEL_M1:.*]] = binary_select %[[IS_M1]], %[[MINUS_ONE]], %[[APPROX]] : tensor<32x?xf32>
//       CHECK:   %[[IS_ONE:.*]] = cmp %[[U]] oeq %[[ONE]] : tensor<32x?xf32>
//       CHECK:   %[[SEL_ONE:.*]] = binary_select %[[IS_ONE]], %[[X]], %[[SEL_M1]] : tensor<32x?xf32>
//       CHECK:   %[[INF_SCALAR:.*]] = constant 0x7F800000 : f32
//       CHECK:   %[[INF:.*]] = splat %[[INF_SCALAR]] : tensor<32x?xf32>
//       CHECK:   %[[IS_INF:.*]] = cmp %[[U]] oeq %[[INF]] : tensor<32x?xf32>
//       CHECK:   %[[EXPM1:.*]] = binary_select %[[IS_INF]], %[[U]], %[[SEL_ONE]] : tensor<32x?xf32>
//       CHECK:   results %[[EXPM1]] : tensor<32x?xf32>
nv_tensor_ir.graph @tir_expm1_dynamic(
    %input: tensor<32x?xf32>) -> tensor<32x?xf32> {
  %result = expm1 %input : tensor<32x?xf32>
  results %result : tensor<32x?xf32>
}
// -----

// CHECK-LABEL: func.func @explicit_compute_f16(
//  CHECK-SAME:    %[[X:[^:]+]]: tensor<8xf32>
//       CHECK:   %[[IN:.*]] = nv_tensor_ir.convert %[[X]] : tensor<8xf32> -> tensor<8xf16>
//       CHECK:   %[[RED:.*]] = nv_tensor_ir.reduce(%[[IN]]) <dimensions = [0], reduction_mode = <avg>, compute_type = f16> : tensor<8xf16> -> tensor<1xf16>
//       CHECK:   %[[RESULT:.*]] = nv_tensor_ir.convert %[[RED]] : tensor<1xf16> -> tensor<1xf32>
//       CHECK:   return %[[RESULT]] : tensor<1xf32>
func.func @explicit_compute_f16(%x: tensor<8xf32>) -> tensor<1xf32> {
  %r = nv_tensor_ir.reduce(%x) <dimensions = [0], reduction_mode = <avg>, compute_type = f16> : tensor<8xf32> -> tensor<1xf32>
  return %r : tensor<1xf32>
}

// -----

// CHECK-LABEL: func.func @explicit_compute_f64(
//  CHECK-SAME:    %[[X:[^:]+]]: tensor<8xf32>
//       CHECK:   %[[IN:.*]] = nv_tensor_ir.convert %[[X]] : tensor<8xf32> -> tensor<8xf64>
//       CHECK:   %[[RED:.*]] = nv_tensor_ir.reduce(%[[IN]]) <dimensions = [0], reduction_mode = <norm2>, compute_type = f64> : tensor<8xf64> -> tensor<1xf64>
//       CHECK:   %[[RESULT:.*]] = nv_tensor_ir.convert %[[RED]] : tensor<1xf64> -> tensor<1xf32>
//       CHECK:   return %[[RESULT]] : tensor<1xf32>
func.func @explicit_compute_f64(%x: tensor<8xf32>) -> tensor<1xf32> {
  %r = nv_tensor_ir.reduce(%x) <dimensions = [0], reduction_mode = <norm2>, compute_type = f64> : tensor<8xf32> -> tensor<1xf32>
  return %r : tensor<1xf32>
}

// -----

// Defaults follow the input type even when the result has a different type.
// CHECK-LABEL: func.func @default_compute_mixed_result(
//  CHECK-SAME:    %[[X:[^:]+]]: tensor<8xf16>
//       CHECK:   %[[IN:.*]] = nv_tensor_ir.convert %[[X]] : tensor<8xf16> -> tensor<8xf32>
//       CHECK:   %[[RED:.*]] = nv_tensor_ir.reduce(%[[IN]]) {{.*}} : tensor<8xf32> -> tensor<1xf32>
//       CHECK:   %[[RESULT:.*]] = nv_tensor_ir.convert %[[RED]] : tensor<1xf32> -> tensor<1xf64>
//       CHECK:   return %[[RESULT]] : tensor<1xf64>
func.func @default_compute_mixed_result(%x: tensor<8xf16>) -> tensor<1xf64> {
  %r = nv_tensor_ir.reduce(%x) <dimensions = [0], reduction_mode = <add>> : tensor<8xf16> -> tensor<1xf64>
  return %r : tensor<1xf64>
}

// -----

// CHECK-LABEL: nv_tensor_ir.graph @softplus_bf16(
//  CHECK-SAME:   %[[X:.*]]: tensor<8xbf16>
//       CHECK:   %[[X32:.*]] = convert %[[X]] : tensor<8xbf16> -> tensor<8xf32>
//       CHECK:   %[[BETA:.*]] = constant dense<1.000000e+02> : tensor<8xf32>
//       CHECK:   %[[SCALED:.*]] = mul %[[BETA]], %[[X32]] : tensor<8xf32>
//       CHECK:   %[[ABS:.*]] = abs %[[SCALED]] : tensor<8xf32>
//       CHECK:   %[[NEG:.*]] = neg %[[ABS]] : tensor<8xf32>
//       CHECK:   %[[EXP:.*]] = exp %[[NEG]] <rounding_mode = approx> : tensor<8xf32>
//       CHECK:   %[[ONE:.*]] = constant dense<1.000000e+00> : tensor<8xf32>
//       CHECK:   %[[U:.*]] = add %[[EXP]], %[[ONE]] : tensor<8xf32>
//       CHECK:   %[[UM1:.*]] = sub %[[U]], %[[ONE]] : tensor<8xf32>
//       CHECK:   %[[RATIO:.*]] = div %[[EXP]], %[[UM1]] : tensor<8xf32>
//       CHECK:   %[[LOG:.*]] = log %[[U]] : tensor<8xf32>
//       CHECK:   %[[APPROX:.*]] = mul %[[LOG]], %[[RATIO]] : tensor<8xf32>
//       CHECK:   %[[IS_ONE:.*]] = cmp %[[U]] oeq %[[ONE]] : tensor<8xf32>
//       CHECK:   %[[SEL_ONE:.*]] = binary_select %[[IS_ONE]], %[[EXP]], %[[APPROX]] : tensor<8xf32>
//       CHECK:   %[[INF:.*]] = constant dense<0x7F800000> : tensor<8xf32>
//       CHECK:   %[[IS_INF:.*]] = cmp %[[U]] oeq %[[INF]] : tensor<8xf32>
//       CHECK:   %[[LOG1P:.*]] = binary_select %[[IS_INF]], %[[U]], %[[SEL_ONE]] : tensor<8xf32>
//       CHECK:   %[[CORRECTION:.*]] = div %[[LOG1P]], %[[BETA]] : tensor<8xf32>
//       CHECK:   %[[ZERO:.*]] = constant dense<0.000000e+00> : tensor<8xf32>
//       CHECK:   %[[POSITIVE:.*]] = cmp %[[SCALED]] ogt %{{.*}} : tensor<8xf32>
//       CHECK:   %[[LINEAR:.*]] = binary_select %[[POSITIVE]], %[[X32]], %[[ZERO]] : tensor<8xf32>
//       CHECK:   %[[RESULT32:.*]] = add %[[LINEAR]], %[[CORRECTION]] : tensor<8xf32>
//       CHECK:   %[[RESULT:.*]] = convert %[[RESULT32]] : tensor<8xf32> -> tensor<8xbf16>
//       CHECK:   results %[[RESULT]] : tensor<8xbf16>
nv_tensor_ir.graph @softplus_bf16(%x: tensor<8xbf16>) -> tensor<8xbf16> {
  %r = softplus_fwd <beta=100.0> %x : tensor<8xbf16>
  results %r : tensor<8xbf16>
}
