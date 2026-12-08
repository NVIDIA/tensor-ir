// RUN: tensor_ir-opt %s --split-input-file --pass-pipeline='builtin.module(func.func(tir-normalize,tile-selection,tir-form-grid{reduction-tile-size=128}))' | FileCheck %s

// CHECK-LABEL: func.func @splat_reduction(
// CHECK-SAME: %[[VALUE:[^:]+]]: f32
func.func @splat_reduction(%value: f32, %output: memref<1xf32>) attributes {
  nv_tensor_ir.bufferized_program,
  tile_size = array<i32: 1>
} {
  // CHECK: scf.for
  // CHECK:   %[[SPLAT:.*]] = nv_tensor_ir.splat %[[VALUE]] : tensor<128xf32>
  // CHECK:   nv_tensor_ir.add {{.*}}, %[[SPLAT]] : tensor<128xf32>
  // CHECK:   scf.yield
  // CHECK: nv_tensor_ir.reduce
  %splat_c1 = nv_tensor_ir.splat %value : tensor<1024xf32>
  %result_c1 = nv_tensor_ir.reduce(%splat_c1)
      <dimensions = [0], reduction_mode = <add>>
      : tensor<1024xf32> -> tensor<1xf32>
  bufferization.materialize_in_destination %result_c1 in restrict writable %output
      : (tensor<1xf32>, memref<1xf32>) -> ()
  return
}

// -----

// CHECK-LABEL: func.func @splat_matmul(
// CHECK-SAME: %[[VALUE:[^:]+]]: f32
func.func @splat_matmul(%value: f32, %input: memref<1024x16xf32>, %output: memref<16x16xf32>) attributes {
  nv_tensor_ir.bufferized_program,
  tile_size = array<i32: 16, 16>
} {
  %load = bufferization.to_tensor %input restrict : memref<1024x16xf32> to tensor<1024x16xf32>
  // CHECK: scf.for
  // CHECK:   %[[SPLAT:.*]] = nv_tensor_ir.splat %[[VALUE]] : tensor<16x128xf32>
  // CHECK:   %[[LOAD:.*]] = nv_tensor_ir.load {{.*}} to tensor<128x16xf32>
  // CHECK:   nv_tensor_ir.matmul(%[[SPLAT]], %[[LOAD]]) accum
  // CHECK:   scf.yield
  %splat_c2 = nv_tensor_ir.splat %value : tensor<16x1024xf32>
  %result_c2 = nv_tensor_ir.contraction(%splat_c2, %load) maps (m, n, k) -> (m, k), (k, n), (m, n) : (tensor<16x1024xf32>, tensor<1024x16xf32>) -> tensor<16x16xf32>
  bufferization.materialize_in_destination %result_c2 in restrict writable %output
      : (tensor<16x16xf32>, memref<16x16xf32>) -> ()
  return
}
