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
