// RUN: tensor_ir-opt %s --split-input-file \
// RUN:   --pass-pipeline='builtin.module(tir-bufferize,func.func(tir-normalize,tile-selection,tir-form-grid))' \
// RUN:   | FileCheck %s
// RUN: tensor_ir-opt %s --split-input-file \
// RUN:   --pass-pipeline='builtin.module(tir-bufferize,func.func(tir-normalize,tile-selection,tir-form-grid))' \
// RUN:   | FileCheck %s --check-prefix=TILED --implicit-check-not='scf.for %' \
// RUN:   --implicit-check-not='nv_tensor_ir.contraction_shape' \
// RUN:   --implicit-check-not='nv_tensor_ir.matmul_input_reshape'

// Unit free dimensions are reconstructed around the tiled operand and result.
// TILED-LABEL: func.func @unit_m
//       TILED: nv_tensor_ir.matmul
//       TILED: nv_tensor_ir.store
// CHECK-LABEL: func.func @unit_m
//       CHECK: scf.forall (%[[N:.*]]) in (3)
//       CHECK: %[[LHS:.*]] = nv_tensor_ir.load {{.*}} tile_indices [0]
//  CHECK-SAME: to tensor<8xf32>
//       CHECK: %[[MMA_LHS:.*]] = nv_tensor_ir.reshape %[[LHS]]
//  CHECK-SAME: tensor<8xf32> -> tensor<1x8xf32>
//       CHECK: %[[RHS:.*]] = nv_tensor_ir.load {{.*}} tile_indices [0, %[[N]]]
//  CHECK-SAME: to tensor<8x2xf32>
//       CHECK: %[[PRODUCT:.*]] = nv_tensor_ir.matmul(%[[MMA_LHS]], %[[RHS]])
//  CHECK-SAME: -> tensor<1x2xf32>
//       CHECK: %[[TILE:.*]] = nv_tensor_ir.reshape %[[PRODUCT]] : tensor<1x2xf32> -> tensor<2xf32>
//       CHECK: nv_tensor_ir.store %[[TILE]], {{.*}} tile_indices [%[[N]]]
nv_tensor_ir.graph @unit_m(%a: tensor<1x8xf32>,
    %b: tensor<8x6xf32>)
    -> (tensor<1x6xf32>) attributes {
  tile_size = array<i32: 2>
} {
  %product = nv_tensor_ir.matmul(%a, %b)
      : (tensor<1x8xf32>, tensor<8x6xf32>) -> tensor<1x6xf32>
  nv_tensor_ir.results %product : tensor<1x6xf32>
}

// -----

// TILED-LABEL: func.func @unit_n
//       TILED: nv_tensor_ir.matmul
//       TILED: nv_tensor_ir.store
// CHECK-LABEL: func.func @unit_n
//       CHECK: scf.forall (%[[M:.*]]) in (2)
//       CHECK: %[[LHS:.*]] = nv_tensor_ir.load {{.*}} tile_indices [%[[M]], 0]
//  CHECK-SAME: to tensor<2x8xf32>
//       CHECK: %[[RHS:.*]] = nv_tensor_ir.load {{.*}} tile_indices [0]
//  CHECK-SAME: to tensor<8xf32>
//       CHECK: %[[MMA_RHS:.*]] = nv_tensor_ir.reshape %[[RHS]]
//  CHECK-SAME: tensor<8xf32> -> tensor<8x1xf32>
//       CHECK: %[[PRODUCT:.*]] = nv_tensor_ir.matmul(%[[LHS]], %[[MMA_RHS]])
//  CHECK-SAME: -> tensor<2x1xf32>
//       CHECK: %[[TILE:.*]] = nv_tensor_ir.reshape %[[PRODUCT]] : tensor<2x1xf32> -> tensor<2xf32>
//       CHECK: nv_tensor_ir.store %[[TILE]], {{.*}} tile_indices [%[[M]]]
nv_tensor_ir.graph @unit_n(%a: tensor<4x8xf32>,
    %b: tensor<8x1xf32>)
    -> (tensor<4x1xf32>) attributes {
  tile_size = array<i32: 2>
} {
  %product = nv_tensor_ir.matmul(%a, %b)
      : (tensor<4x8xf32>, tensor<8x1xf32>) -> tensor<4x1xf32>
  nv_tensor_ir.results %product : tensor<4x1xf32>
}

// -----

// Operands load without the unit contracting dimension, and a reshape inserts
// it into the canonical MMA operands.
// TILED-LABEL: func.func @unit_k
//       TILED: nv_tensor_ir.matmul
//       TILED: nv_tensor_ir.store
// CHECK-LABEL: func.func @unit_k
//       CHECK: scf.forall (%[[BLOCK:.*]]) in (6)
//       CHECK: %[[N:.*]] = arith.remui %[[BLOCK]],
//       CHECK: %[[M:.*]] = arith.divui %[[BLOCK]],
//       CHECK: %[[LHS:.*]] = nv_tensor_ir.load {{.*}} tile_indices [%[[M]]]
//  CHECK-SAME: to tensor<2xf32>
//       CHECK: %[[MMA_LHS:.*]] = nv_tensor_ir.reshape %[[LHS]] : tensor<2xf32> -> tensor<2x1xf32>
//       CHECK: %[[RHS:.*]] = nv_tensor_ir.load {{.*}} tile_indices [%[[N]]]
//  CHECK-SAME: to tensor<2xf32>
//       CHECK: %[[MMA_RHS:.*]] = nv_tensor_ir.reshape %[[RHS]] : tensor<2xf32> -> tensor<1x2xf32>
//       CHECK: %[[PRODUCT:.*]] = nv_tensor_ir.matmul(%[[MMA_LHS]], %[[MMA_RHS]])
//  CHECK-SAME: -> tensor<2x2xf32>
//       CHECK: nv_tensor_ir.store %[[PRODUCT]], {{.*}} tile_indices [%[[M]], %[[N]]]
nv_tensor_ir.graph @unit_k(%a: tensor<4x1xf32>,
    %b: tensor<1x6xf32>)
    -> (tensor<4x6xf32>) attributes {
  tile_size = array<i32: 2, 2>
} {
  %product = nv_tensor_ir.matmul(%a, %b)
      : (tensor<4x1xf32>, tensor<1x6xf32>) -> tensor<4x6xf32>
  nv_tensor_ir.results %product : tensor<4x6xf32>
}

// -----

// Unit operands load at rank zero and contract one padded unit K, which a
// reshape inserts. They are reshaped to the canonical MMA rank, and the rank-0
// product is reshaped to the one-dimensional iteration space.
// TILED-LABEL: func.func @all_unit
//       TILED: nv_tensor_ir.matmul
//       TILED: nv_tensor_ir.store
// CHECK-LABEL: func.func @all_unit
//       CHECK: scf.forall (%{{.*}}) in (1)
//       CHECK: %[[LHS:.*]] = nv_tensor_ir.load {{.*}} tile_indices []
//  CHECK-SAME: to tensor<f32>
//       CHECK: %[[LHS_K:.*]] = nv_tensor_ir.reshape %[[LHS]] : tensor<f32> -> tensor<1xf32>
//       CHECK: %[[MMA_LHS:.*]] = nv_tensor_ir.reshape %[[LHS_K]] : tensor<1xf32> -> tensor<1x1xf32>
//       CHECK: %[[RHS:.*]] = nv_tensor_ir.load {{.*}} tile_indices []
//  CHECK-SAME: to tensor<f32>
//       CHECK: %[[RHS_K:.*]] = nv_tensor_ir.reshape %[[RHS]] : tensor<f32> -> tensor<1xf32>
//       CHECK: %[[MMA_RHS:.*]] = nv_tensor_ir.reshape %[[RHS_K]] : tensor<1xf32> -> tensor<1x1xf32>
//       CHECK: %[[PRODUCT:.*]] = nv_tensor_ir.matmul(%[[MMA_LHS]], %[[MMA_RHS]])
//  CHECK-SAME: -> tensor<1x1xf32>
//       CHECK: %[[SCALAR:.*]] = nv_tensor_ir.reshape %[[PRODUCT]] : tensor<1x1xf32> -> tensor<f32>
//       CHECK: %[[TILE:.*]] = nv_tensor_ir.reshape %[[SCALAR]] : tensor<f32> -> tensor<1xf32>
//       CHECK: nv_tensor_ir.store %[[TILE]], {{.*}} tile_indices [0]
nv_tensor_ir.graph @all_unit(%a: tensor<1x1xf32>,
    %b: tensor<1x1xf32>)
    -> (tensor<1x1xf32>) attributes {
  tile_size = array<i32: 1>
} {
  %product = nv_tensor_ir.matmul(%a, %b)
      : (tensor<1x1xf32>, tensor<1x1xf32>) -> tensor<1x1xf32>
  nv_tensor_ir.results %product : tensor<1x1xf32>
}
