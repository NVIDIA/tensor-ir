// RUN: tensor_ir-opt %s \
// RUN:   --pass-pipeline='builtin.module(nv_tensor_ir.graph(materialize-default-strides,tir-expand-ops),tir-bufferize,func.func(tir-normalize,tile-selection,tir-form-grid{reduction-tile-size=1}))' \
// RUN:   | FileCheck %s

// The degenerate epilogue already has the reduction's exact result type.
// CHECK-LABEL: func.func @exact_result_dispatch(
// CHECK: %[[LOOP:.*]] = scf.for
// CHECK-NOT: builtin.unrealized_conversion_cast
// CHECK: nv_tensor_ir.store
nv_tensor_ir.graph @exact_result() -> tensor<4x1xf32> attributes {tile_size = array<i32: 4>} {
  %input = nv_tensor_ir.constant dense<1.0> : tensor<4x8xf32>
  %result = nv_tensor_ir.reduce(%input)
      <dimensions = [1], reduction_mode = <add>>
      : tensor<4x8xf32> -> tensor<4x1xf32>
  results %result : tensor<4x1xf32>
}

// CHECK-LABEL: func.func @signed_average_boundary_dispatch(
// CHECK: %[[LOOP:.*]] = scf.for
// CHECK: %[[WIDE:.*]] = nv_tensor_ir.convert %[[LOOP]] : tensor<{{.*}}si8> -> tensor<{{.*}}si64>
// CHECK: %[[SIZE:.*]] = nv_tensor_ir.constant dense<128> : tensor<{{.*}}si64>
// CHECK: %[[QUOTIENT:.*]] = nv_tensor_ir.div %[[WIDE]], %[[SIZE]] : tensor<{{.*}}si64>
// CHECK: %[[RESULT:.*]] = nv_tensor_ir.convert %[[QUOTIENT]] : tensor<{{.*}}si64> -> tensor<{{.*}}si8>
// CHECK: nv_tensor_ir.store
nv_tensor_ir.graph @signed_average_boundary() -> tensor<1x1xsi8> attributes {tile_size = array<i32: 1>} {
  %input = nv_tensor_ir.constant dense<-1> : tensor<1x128xsi8>
  %result = nv_tensor_ir.reduce(%input)
      <dimensions = [1], reduction_mode = <avg>>
      : tensor<1x128xsi8> -> tensor<1x1xsi8>
  results %result : tensor<1x1xsi8>
}

// CHECK-LABEL: func.func @explicit_contraction_dispatch(
// CHECK: %[[INIT:.*]] = nv_tensor_ir.constant dense<0.000000e+00> : tensor<2x4xf32>
// CHECK: %[[LOOP:.*]] = scf.for {{.*}} iter_args(%[[ACC:.*]] = %[[INIT]]) -> (tensor<2x4xf32>)
// CHECK: %[[LHS:.*]] = nv_tensor_ir.constant dense<1.000000e+00> : tensor<2x1xf32>
// CHECK: %[[RHS:.*]] = nv_tensor_ir.constant dense<2.000000e+00> : tensor<1x4xf32>
// CHECK: %[[PRODUCT:.*]] = nv_tensor_ir.matmul(%[[LHS]], %[[RHS]]) accum(%[[ACC]] : tensor<2x4xf32>)
// CHECK: scf.yield %[[PRODUCT]] : tensor<2x4xf32>
// CHECK: nv_tensor_ir.store
nv_tensor_ir.graph @explicit_contraction() -> tensor<2x4xf32> attributes {tile_size = array<i32: 2, 4>} {
  %a = nv_tensor_ir.constant dense<1.0> : tensor<2x8xf32>
  %b = nv_tensor_ir.constant dense<2.0> : tensor<8x4xf32>
  %result = nv_tensor_ir.contraction(%a, %b)
      maps (m, n, k) -> (m, k), (k, n), (m, n)
      : (tensor<2x8xf32>, tensor<8x4xf32>) -> tensor<2x4xf32>
  results %result : tensor<2x4xf32>
}
