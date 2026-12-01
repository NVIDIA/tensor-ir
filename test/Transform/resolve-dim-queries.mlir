// RUN: tensor_ir-opt %s --split-input-file --tir-resolve-dim-queries | FileCheck %s
// RUN: tensor_ir-opt %s --split-input-file --pass-pipeline='builtin.module(nv_tensor_ir.graph(tir-resolve-dim-queries,tir-resolve-dim-queries))' | FileCheck %s

// CHECK-LABEL: nv_tensor_ir.graph @chained_queries(
// CHECK-SAME: %[[A:[^:]+]]: tensor<?xf32>, %[[B:[^:]+]]: tensor<?xf32>, %[[SCALAR:[^:]+]]: f32
// CHECK: %[[EXTENT:.*]] = dim %[[A]] dimension = 0 : tensor<?xf32>
// CHECK-NOT: dim
// CHECK: add %[[A]], %[[B]]
// CHECK: %[[FIRST:.*]] = splat %[[SCALAR]] dynamic_dims(%[[EXTENT]])
// CHECK: %[[SECOND:.*]] = splat %[[SCALAR]] dynamic_dims(%[[EXTENT]])
// CHECK: %[[RESULT:.*]] = add %[[FIRST]], %[[SECOND]]
// CHECK-NOT: dim
// CHECK: results %[[RESULT]]
nv_tensor_ir.graph @chained_queries(%a: tensor<?xf32>, %b: tensor<?xf32>, %scalar: f32)
    -> tensor<?xf32> {
  %sum = add %a, %b : tensor<?xf32>
  %size = dim %sum dimension = 0 : tensor<?xf32>
  %first = splat %scalar dynamic_dims(%size) : tensor<?xf32>
  %second_size = dim %first dimension = 0 : tensor<?xf32>
  %second = splat %scalar dynamic_dims(%second_size) : tensor<?xf32>
  %result = add %first, %second : tensor<?xf32>
  results %result : tensor<?xf32>
}

// -----

// CHECK-LABEL: nv_tensor_ir.graph @static_extent(
// CHECK-SAME: %[[A:[^:]+]]: tensor<4xf32>, %[[B:[^:]+]]: tensor<4xf32>
// CHECK: %[[FOUR:.*]] = arith.constant 4 : index
// CHECK-NOT: dim
// CHECK: add %[[A]], %[[B]]
// CHECK: %[[RESULT:.*]] = iota dimension = 0 dynamic_dims(%[[FOUR]])
// CHECK-NOT: dim
// CHECK: results %[[RESULT]]
nv_tensor_ir.graph @static_extent(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<?xsi32> {
  %sum = add %a, %b : tensor<4xf32>
  %size = dim %sum dimension = 0 : tensor<4xf32>
  %result = iota dimension = 0 dynamic_dims(%size) : tensor<?xsi32>
  results %result : tensor<?xsi32>
}

// -----

// CHECK-LABEL: nv_tensor_ir.graph @sum_of_extents(
// CHECK-SAME: %[[A:[^:]+]]: tensor<?xf32>, %[[B:[^:]+]]: tensor<?xf32>, %[[SCALAR:[^:]+]]: f32
// CHECK: %[[D0:.*]] = dim %[[A]] dimension = 0 : tensor<?xf32>
// CHECK: %[[D1:.*]] = dim %[[B]] dimension = 0 : tensor<?xf32>
// CHECK: %[[SIZE:.*]] = arith.addi %[[D0]], %[[D1]] : index
// CHECK-NOT: dim
// CHECK: concatenate %[[A]], %[[B]] dimension = 0
// CHECK: %[[RESULT:.*]] = splat %[[SCALAR]] dynamic_dims(%[[SIZE]])
// CHECK-NOT: dim
// CHECK: results %[[RESULT]]
nv_tensor_ir.graph @sum_of_extents(%a: tensor<?xf32>, %b: tensor<?xf32>, %scalar: f32)
    -> tensor<?xf32> {
  %joined = concatenate %a, %b dimension = 0 : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
  %size = dim %joined dimension = 0 : tensor<?xf32>
  %result = splat %scalar dynamic_dims(%size) : tensor<?xf32>
  results %result : tensor<?xf32>
}

// -----

// CHECK-LABEL: nv_tensor_ir.graph @index_argument(
// CHECK-SAME: %[[SCALAR:[^:]+]]: f32, %[[SIZE:[^:]+]]: index
// CHECK-NOT: dim
// CHECK: %[[FIRST:.*]] = splat %[[SCALAR]] dynamic_dims(%[[SIZE]])
// CHECK: %[[SECOND:.*]] = splat %[[SCALAR]] dynamic_dims(%[[SIZE]])
// CHECK-NOT: dim
// CHECK: results %[[SECOND]]
nv_tensor_ir.graph @index_argument(%scalar: f32, %size: index) -> tensor<?xf32> {
  %first = splat %scalar dynamic_dims(%size) : tensor<?xf32>
  %extent = dim %first dimension = 0 : tensor<?xf32>
  %second = splat %scalar dynamic_dims(%extent) : tensor<?xf32>
  results %second : tensor<?xf32>
}

// -----

// CHECK-LABEL: nv_tensor_ir.graph @input_query(
// CHECK-SAME: %[[INPUT:[^:]+]]: tensor<?xf32>, %[[SCALAR:[^:]+]]: f32
// CHECK: %[[SIZE:.*]] = dim %[[INPUT]] dimension = 0 : tensor<?xf32>
// CHECK-NOT: dim
// CHECK: %[[RESULT:.*]] = splat %[[SCALAR]] dynamic_dims(%[[SIZE]])
// CHECK: results %[[RESULT]]
nv_tensor_ir.graph @input_query(%a: tensor<?xf32>, %scalar: f32) -> tensor<?xf32> {
  %size = dim %a dimension = 0 : tensor<?xf32>
  %result = splat %scalar dynamic_dims(%size) : tensor<?xf32>
  results %result : tensor<?xf32>
}

// -----

// CHECK-LABEL: nv_tensor_ir.graph @region_query(
// CHECK-SAME: %[[INITIAL:[^:]+]]: tensor<8xf32>, %[[VALUES:[^:]+]]: tensor<2x8xf32>
// CHECK-NOT: arith.constant
// CHECK: %[[FINAL:.*]] = scan_slice(%[[INITIAL]], %[[VALUES]])
// CHECK-NEXT: ^bb0(%[[CARRY:[^:]+]]: tensor<8xf32>, %[[VALUE:[^:]+]]: tensor<8xf32>):
// CHECK-NEXT: %[[EIGHT:.*]] = arith.constant 8 : index
// CHECK-NEXT: add %[[CARRY]], %[[VALUE]]
// CHECK-NOT: dim
// CHECK: iota dimension = 0 dynamic_dims(%[[EIGHT]])
// CHECK-NOT: dim
// CHECK: results %[[FINAL]]
nv_tensor_ir.graph @region_query(%initial: tensor<8xf32>, %values: tensor<2x8xf32>)
    -> tensor<8xf32> {
  %final = scan_slice (%initial, %values)
      <scan_dimensions = [0], output_dimensions = []> : (tensor<8xf32>, tensor<2x8xf32>) {
    ^bb0(%carry: tensor<8xf32>, %value: tensor<8xf32>):
      %sum = add %carry, %value : tensor<8xf32>
      %size = dim %sum dimension = 0 : tensor<8xf32>
      %bias = iota dimension = 0 dynamic_dims(%size) : tensor<?xf32>
      %next = add %sum, %value : tensor<8xf32>
      yield %next : tensor<8xf32>
  }
  results %final : tensor<8xf32>
}

// -----

// CHECK-LABEL: nv_tensor_ir.graph @update_slice_query(
// CHECK-SAME: %[[DEST:[^:]+]]: tensor<?x4xf32>, %[[UPDATE:[^:]+]]: tensor<2x4xf32>, %[[ROW:[^:]+]]: index, %[[SCALAR:[^:]+]]: f32
// CHECK: %[[ROWS:.*]] = dim %[[DEST]] dimension = 0 : tensor<?x4xf32>
// CHECK-NOT: dim
// CHECK: %[[WRITTEN:.*]] = update_slice %[[DEST]], %[[UPDATE]] starts = [%[[ROW]], 0]
// CHECK: %[[BIAS:.*]] = splat %[[SCALAR]] dynamic_dims(%[[ROWS]]) : tensor<?x4xf32>
// CHECK: %[[OUT:.*]] = add %[[WRITTEN]], %[[BIAS]] : tensor<?x4xf32>
// CHECK: results %[[OUT]]
nv_tensor_ir.graph @update_slice_query(
    %dest: tensor<?x4xf32>, %update: tensor<2x4xf32>, %row: index,
    %scalar: f32) -> tensor<?x4xf32> {
  %written = update_slice %dest, %update starts = [%row, 0]
      : tensor<?x4xf32>, tensor<2x4xf32> -> tensor<?x4xf32>
  %rows = dim %written dimension = 0 : tensor<?x4xf32>
  %bias = splat %scalar dynamic_dims(%rows) : tensor<?x4xf32>
  %out = add %written, %bias : tensor<?x4xf32>
  results %out : tensor<?x4xf32>
}
