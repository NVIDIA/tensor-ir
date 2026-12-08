// RUN: tensor_ir-opt %s --pass-pipeline='builtin.module(func.func(tir-normalize,tile-selection,tir-form-grid))' --split-input-file | FileCheck %s

// CHECK-LABEL: func.func @index_argument_extent(
// CHECK-SAME: %[[SIZE:[^:]+]]: index,
// CHECK: scf.forall
// CHECK: %[[BOUND:.*]] = arith.ceildivui %[[SIZE]],
// CHECK: scf.for {{.*}} to %[[BOUND]]
// CHECK: nv_tensor_ir.splat
// CHECK: nv_tensor_ir.reduce
// CHECK: nv_tensor_ir.store
func.func @index_argument_extent(%size: index, %value: f32,
                                  %output: memref<1xf32>) attributes {
  nv_tensor_ir.bufferized_program, tile_size = array<i32: 1>
} {
  %input_c1 = nv_tensor_ir.splat %value dynamic_dims(%size) : tensor<?xf32>
  %sum_c1 = nv_tensor_ir.reduce(%input_c1)
      <dimensions = [0], reduction_mode = <add>>
      : tensor<?xf32> -> tensor<1xf32>
  bufferization.materialize_in_destination %sum_c1 in restrict writable %output
      : (tensor<1xf32>, memref<1xf32>) -> ()
  return
}

// -----

// CHECK-LABEL: func.func @memref_argument_extent(
// CHECK-SAME: %[[INPUT:[^:]+]]: memref<2x?xf32>
// CHECK: %[[SIZE:.*]] = memref.dim %[[INPUT]],
// CHECK: scf.forall
// CHECK: %[[BOUND:.*]] = arith.ceildivui %[[SIZE]],
// CHECK: scf.for {{.*}} to %[[BOUND]]
// CHECK: nv_tensor_ir.load
// CHECK: nv_tensor_ir.reduce
// CHECK: nv_tensor_ir.store
func.func @memref_argument_extent(%input: memref<2x?xf32>,
                                   %output: memref<2x1xf32>) attributes {
  nv_tensor_ir.bufferized_program, tile_size = array<i32: 2>
} {
  %tensor = bufferization.to_tensor %input restrict
      : memref<2x?xf32> to tensor<2x?xf32>
  %sum_c2 = nv_tensor_ir.reduce(%tensor)
      <dimensions = [1], reduction_mode = <add>>
      : tensor<2x?xf32> -> tensor<2x1xf32>
  bufferization.materialize_in_destination %sum_c2 in restrict writable %output
      : (tensor<2x1xf32>, memref<2x1xf32>) -> ()
  return
}
