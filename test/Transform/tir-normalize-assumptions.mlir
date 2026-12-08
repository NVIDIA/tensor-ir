// RUN: tensor_ir-opt %s -layout-propagation-pipeline -split-input-file | FileCheck %s --check-prefix=CUDA --implicit-check-not='assume_shape' --implicit-check-not='test.shape_metadata' --implicit-check-not='cos '
// RUN: tensor_ir-opt %s -tir-bufferize -tir-normalize -split-input-file | \
// RUN:   FileCheck %s --check-prefix=NORM

// NORM-LABEL: func.func @late_boundary_assumption_dispatch
// NORM-SAME: (%[[A:[^:]+]]: memref<?xf32>{{[^,]*}}, %[[B:[^:]+]]: memref<?x4xf32>
// NORM: %[[LA:.*]] = bufferization.to_tensor %[[A]]
// NORM: %[[LB:.*]] = bufferization.to_tensor %[[B]]
// NORM-DAG: %[[ROWS:.*]] = nv_tensor_ir.dim %[[LB]] dimension = 0
// NORM-DAG: %[[FOUR:.*]] = arith.constant {{.*}}4 : index
// NORM: %[[EXTENT:.*]] = arith.muli %[[ROWS]], %[[FOUR]]
// NORM: assume_shape %[[LA]], [%[[EXTENT]]] : tensor<?xf32>
// NORM: compute(%[[LA]], %{{.*}}) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
// NORM-NOT: assume_shape
// NORM: = add
// NORM: yield
// NORM: materialize_in_destination
// NORM: return
// CUDA-LABEL: entry @late_boundary_assumption
// CUDA: load_view_tko
// CUDA: addf
// CUDA: store_view_tko

nv_tensor_ir.graph @late_boundary_assumption(%a: tensor<?xf32>, %b: tensor<?x4xf32>) -> tensor<?x4xf32>
    attributes {tile_size = array<i32: 128>} {
  %reshaped = reshape %a : tensor<?xf32> -> tensor<?x4xf32>
  %out = add %reshaped, %b : tensor<?x4xf32>
  %rows = dim %b dimension = 0 {test.shape_metadata} : tensor<?x4xf32>
  %four = "arith.constant"() {value = 4 : index, test.shape_metadata} : () -> index
  %extent = arith.muli %rows, %four {test.shape_metadata} : index
  assume_shape %a, [%extent] : tensor<?xf32>
  results %out : tensor<?x4xf32>
}

// -----

// NORM-LABEL: func.func @late_intermediate_assumption_dispatch
// NORM-SAME: (%[[A:[^:]+]]: memref<?xf32>{{[^,]*}}, %[[B:[^:]+]]: memref<?x4xf32>
// NORM: %[[LA:.*]] = bufferization.to_tensor %[[A]]
// NORM: %[[LB:.*]] = bufferization.to_tensor %[[B]]
// NORM-DAG: %[[METADATA:.*]] = nv_tensor_ir.cos %[[LA]] {test.shape_metadata} : tensor<?xf32>
// NORM-DAG: %[[ROWS:.*]] = nv_tensor_ir.dim %[[LB]] dimension = 0
// NORM-DAG: %[[FOUR:.*]] = arith.constant {{.*}}4 : index
// NORM: %[[EXTENT:.*]] = arith.muli %[[ROWS]], %[[FOUR]]
// NORM: assume_shape %[[METADATA]], [%[[EXTENT]]] : tensor<?xf32>
// NORM: compute(%[[LA]], %{{.*}}) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
// NORM-NOT: assume_shape
// NORM-NOT: cos
// NORM: = add
// NORM: yield
// NORM: materialize_in_destination
// NORM: return
// CUDA-LABEL: entry @late_intermediate_assumption
// CUDA: load_view_tko
// CUDA: addf
// CUDA: store_view_tko

nv_tensor_ir.graph @late_intermediate_assumption(%a: tensor<?xf32>, %b: tensor<?x4xf32>) -> tensor<?x4xf32>
    attributes {tile_size = array<i32: 128>} {
  %reshaped = reshape %a : tensor<?xf32> -> tensor<?x4xf32>
  %out = add %reshaped, %b : tensor<?x4xf32>
  %metadata = cos %a {test.shape_metadata} : tensor<?xf32>
  %rows = dim %b dimension = 0 {test.shape_metadata} : tensor<?x4xf32>
  %four = "arith.constant"() {value = 4 : index, test.shape_metadata} : () -> index
  %extent = arith.muli %rows, %four {test.shape_metadata} : index
  assume_shape %metadata, [%extent] : tensor<?xf32>
  results %out : tensor<?x4xf32>
}
