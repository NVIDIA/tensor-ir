// RUN: tensor_ir-opt %s -tir-bufferize -tir-normalize -tile-analyzer \
// RUN:   -tile-selection -split-input-file -o /dev/null
// RUN: tensor_ir-opt %s -tir-bufferize -tir-normalize -split-input-file | \
// RUN:   FileCheck %s

// CHECK-LABEL: func.func @multi_output_dynamic_dispatch
// CHECK: compute({{.*}}) -> (tensor<?xf32>, tensor<?xf32>)
// CHECK: = abs
// CHECK: = exp
nv_tensor_ir.graph @multi_output_dynamic(%a: tensor<?x16xf32>) -> (tensor<?x16xf32>, tensor<?x16xf32>) {
  %x = abs %a : tensor<?x16xf32>
  %y = exp %x : tensor<?x16xf32>
  results %x, %y : tensor<?x16xf32>, tensor<?x16xf32>
}

// -----

// CHECK-LABEL: func.func @no_results_dispatch
// CHECK: compute() : () -> () {
// CHECK-NEXT: }
// CHECK-NEXT: return
nv_tensor_ir.graph @no_results() {
  results
}

// -----

// CHECK-LABEL: func.func @dynamic_multi_output_dispatch
// CHECK: compute({{.*}}) -> (tensor<?xf32>, tensor<?xf32>)
// CHECK: = abs
// CHECK: = neg
nv_tensor_ir.graph @dynamic_multi_output(
    %x: tensor<?x16xf32>
    ) -> (tensor<?x16xf32>, tensor<?x16xf32>) {
  %a = abs %x : tensor<?x16xf32>
  %b = neg %x : tensor<?x16xf32>
  results %a, %b : tensor<?x16xf32>, tensor<?x16xf32>
}

// -----

// CHECK-LABEL: func.func @reduce_runtime_extent_dispatch
// CHECK: memref.reinterpret_cast %{{.+}} to offset: [0], sizes: [16, 64, %{{.+}}], strides: [%{{.+}}, 1, 64]
// CHECK: compute({{.*}}) -> tensor<16x64xf32>
// CHECK: reduce(%{{.+}}) <dimensions = [2], reduction_mode = <add>> : tensor<16x64x?xf32> -> tensor<16x64xf32>
nv_tensor_ir.graph @reduce_runtime_extent(%a: tensor<16x?x64xf32>) -> tensor<16x1x64xf32> {
  %out = reduce(%a)<dimensions = [1], reduction_mode = <add>> : tensor<16x?x64xf32> -> tensor<16x1x64xf32>
  results %out : tensor<16x1x64xf32>
}

// -----

// CHECK-LABEL: func.func @matmul_runtime_batch_dispatch
// CHECK: compute({{.*}}) -> tensor<?x16x48xf32>
// CHECK: contraction
// CHECK-SAME: (tensor<?x16x32xf32>, tensor<?x32x48xf32>) -> tensor<?x16x48xf32>
nv_tensor_ir.graph @matmul_runtime_batch(%a: tensor<?x16x32xf32>, %b: tensor<?x32x48xf32>)
    -> tensor<?x16x48xf32> {
  %out = matmul(%a, %b) : (tensor<?x16x32xf32>, tensor<?x32x48xf32>) -> tensor<?x16x48xf32>
  results %out : tensor<?x16x48xf32>
}

// -----

// CHECK-LABEL: func.func @matmul_refined_batch_dispatch
// CHECK: compute({{.*}}) -> tensor<4x4x16xf32>
// CHECK: contraction
// CHECK-SAME: (tensor<?x4x8xf32>, tensor<4x8x16xf32>) -> tensor<4x4x16xf32>
nv_tensor_ir.graph @matmul_refined_batch(%a: tensor<?x4x8xf32>, %b: tensor<4x8x16xf32>)
    -> tensor<4x4x16xf32> {
  %out = matmul(%a, %b) : (tensor<?x4x8xf32>, tensor<4x8x16xf32>) -> tensor<4x4x16xf32>
  results %out : tensor<4x4x16xf32>
}

// -----

// The reduction keeps its reduced dimension, which the projected destination
// view of the sum keeps as a unit dimension.
// CHECK-LABEL: func.func @dynamic_projected_result_dispatch
// CHECK-SAME: %[[SUM_OUT:[^:]+]]: memref<?xf32>
// CHECK: %[[SUM_ROWS:.+]] = memref.dim %[[SUM_OUT]]
// CHECK: %[[DST:.+]] = memref.reinterpret_cast %[[SUM_OUT]] to offset: [0], sizes: [%[[SUM_ROWS]], 1], strides: [1, 1] : memref<?xf32> to memref<?x1xf32, strided<[1, 1]>>
// CHECK: %[[R:.+]]:2 = nv_tensor_ir.compute(%{{.+}}) : (tensor<?x16xf32>) -> (tensor<?x16xf32>, tensor<?x1xf32>)
// CHECK-NEXT: ^bb0(%[[ARG:.+]]: tensor<?x16xf32>):
// CHECK-NEXT: %[[ABS:.+]] = abs %[[ARG]]
// CHECK-NEXT: %[[SUM:.+]] = reduce(%[[ABS]]) <dimensions = [1], reduction_mode = <add>> : tensor<?x16xf32> -> tensor<?x1xf32>
// CHECK-NOT: broadcast
// CHECK: yield %[[ABS]], %[[SUM]]
// CHECK: materialize_in_destination %[[R]]#1 in restrict writable %[[DST]] :
nv_tensor_ir.graph @dynamic_projected_result(%a: tensor<?x16xf32>)
    -> (tensor<?x16xf32>, tensor<?xf32>) {
  %value = abs %a : tensor<?x16xf32>
  %sum = reduce(%value)<dimensions = [1], reduction_mode = <add>>
      : tensor<?x16xf32> -> tensor<?xf32>
  results %value, %sum : tensor<?x16xf32>, tensor<?xf32>
}

// -----

// CHECK-LABEL: func.func @dynamic_concatenation_dispatch
// CHECK: compute({{.*}}) : (tensor<?x8xf32>) -> tensor<?x8xf32>
// CHECK: compute({{.*}}) : (tensor<?x16xf32>) -> tensor<?x16xf32>
nv_tensor_ir.graph @dynamic_concatenation(%a: tensor<?x8xf32>, %b: tensor<?x16xf32>) -> tensor<?x24xf32> {
  %out = concatenate %a, %b dimension = 1 : (tensor<?x8xf32>, tensor<?x16xf32>) -> tensor<?x24xf32>
  results %out : tensor<?x24xf32>
}
