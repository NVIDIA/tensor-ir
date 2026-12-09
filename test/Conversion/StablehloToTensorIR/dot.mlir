// REQUIRES: stablehlo
// RUN: tensor_ir-opt %s --split-input-file --convert-stablehlo-to-tensor-ir | FileCheck %s

// A dot of the canonical form is a bare matmul.
// CHECK-LABEL: nv_tensor_ir.graph @plain
// CHECK-SAME: (%[[A:.+]]: tensor<4x8xf32>, %[[B:.+]]: tensor<8x16xf32>) -> tensor<4x16xf32>
func.func @plain(%a: tensor<4x8xf32>, %b: tensor<8x16xf32>) -> tensor<4x16xf32> {
  // CHECK-NEXT: %[[M:.+]] = matmul(%[[A]], %[[B]]) : (tensor<4x8xf32>, tensor<8x16xf32>) -> tensor<4x16xf32>
  %0 = stablehlo.dot %a, %b : (tensor<4x8xf32>, tensor<8x16xf32>) -> tensor<4x16xf32>
  // CHECK-NEXT: results %[[M]] : tensor<4x16xf32>
  return %0 : tensor<4x16xf32>
}

// -----

// A vector is reshaped to a matrix, and the result back.
// CHECK-LABEL: nv_tensor_ir.graph @matrix_vector
// CHECK-SAME: (%[[A:.+]]: tensor<4x8xf32>, %[[V:.+]]: tensor<8xf32>) -> tensor<4xf32>
func.func @matrix_vector(%a: tensor<4x8xf32>, %v: tensor<8xf32>) -> tensor<4xf32> {
  // CHECK-NEXT: %[[VR:.+]] = reshape %[[V]] : tensor<8xf32> -> tensor<8x1xf32>
  // CHECK-NEXT: %[[M:.+]] = matmul(%[[A]], %[[VR]]) : (tensor<4x8xf32>, tensor<8x1xf32>) -> tensor<4x1xf32>
  // CHECK-NEXT: %[[R:.+]] = reshape %[[M]] : tensor<4x1xf32> -> tensor<4xf32>
  %0 = stablehlo.dot %a, %v : (tensor<4x8xf32>, tensor<8xf32>) -> tensor<4xf32>
  // CHECK-NEXT: results %[[R]] : tensor<4xf32>
  return %0 : tensor<4xf32>
}

// -----

// CHECK-LABEL: nv_tensor_ir.graph @matmul_i32
// CHECK-SAME: (%[[LHS:.+]]: tensor<8x16xsi32>, %[[RHS:.+]]: tensor<16x32xsi32>) -> tensor<8x32xsi32>
// CHECK-NEXT: %[[RES:.+]] = matmul(%[[LHS]], %[[RHS]]) : (tensor<8x16xsi32>, tensor<16x32xsi32>) -> tensor<8x32xsi32>
// CHECK-NEXT: results %[[RES]] : tensor<8x32xsi32>
func.func @matmul_i32(%arg0: tensor<8x16xi32>, %arg1: tensor<16x32xi32>) -> tensor<8x32xi32> {
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] : (tensor<8x16xi32>, tensor<16x32xi32>) -> tensor<8x32xi32>
  return %0 : tensor<8x32xi32>
}

// -----

// The batch dimension leads and the contracting dimension of the rhs moves.
// CHECK-LABEL: nv_tensor_ir.graph @batched
// CHECK-SAME: (%[[A:.+]]: tensor<2x4x8xbf16>, %[[B:.+]]: tensor<2x16x8xbf16>) -> tensor<2x4x16xbf16>
func.func @batched(%a: tensor<2x4x8xbf16>, %b: tensor<2x16x8xbf16>) -> tensor<2x4x16xbf16> {
  // CHECK-NEXT: %[[BT:.+]] = transpose %[[B]] permutation = [0, 2, 1] : tensor<2x16x8xbf16> -> tensor<2x8x16xbf16>
  // CHECK-NEXT: %[[M:.+]] = matmul(%[[A]], %[[BT]]) : (tensor<2x4x8xbf16>, tensor<2x8x16xbf16>) -> tensor<2x4x16xbf16>
  %0 = stablehlo.dot_general %a, %b, batching_dims = [0] x [0], contracting_dims = [2] x [2] : (tensor<2x4x8xbf16>, tensor<2x16x8xbf16>) -> tensor<2x4x16xbf16>
  // CHECK-NEXT: results %[[M]] : tensor<2x4x16xbf16>
  return %0 : tensor<2x4x16xbf16>
}

// -----

// Multiple batch dimensions collapsed into one.
// CHECK-LABEL: nv_tensor_ir.graph @reshape_batch
// CHECK-SAME: (%[[LHS:.+]]: tensor<2x4x8x32xf32>, %[[RHS:.+]]: tensor<2x4x32x16xf32>) -> tensor<2x4x8x16xf32>
// CHECK-NEXT: %[[LHS_R:.+]] = reshape %[[LHS]] : tensor<2x4x8x32xf32> -> tensor<8x8x32xf32>
// CHECK-NEXT: %[[RHS_R:.+]] = reshape %[[RHS]] : tensor<2x4x32x16xf32> -> tensor<8x32x16xf32>
// CHECK-NEXT: %[[MATMUL:.+]] = matmul(%[[LHS_R]], %[[RHS_R]]) : (tensor<8x8x32xf32>, tensor<8x32x16xf32>) -> tensor<8x8x16xf32>
// CHECK-NEXT: %[[RES:.+]] = reshape %[[MATMUL]] : tensor<8x8x16xf32> -> tensor<2x4x8x16xf32>
// CHECK-NEXT: results %[[RES]] : tensor<2x4x8x16xf32>
func.func @reshape_batch(%arg0: tensor<2x4x8x32xf32>, %arg1: tensor<2x4x32x16xf32>) -> tensor<2x4x8x16xf32> {
  %0 = stablehlo.dot_general %arg0, %arg1, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<2x4x8x32xf32>, tensor<2x4x32x16xf32>) -> tensor<2x4x8x16xf32>
  return %0 : tensor<2x4x8x16xf32>
}

// -----

// Multiple contracting dimensions without any batch dimension: collapses to
// rank-2 matmul.
// CHECK-LABEL: nv_tensor_ir.graph @multiple_contracting_dims
// CHECK-SAME: (%[[LHS:.+]]: tensor<4x8x16xf32>, %[[RHS:.+]]: tensor<8x16x32xf32>) -> tensor<4x32xf32>
// CHECK-NEXT: %[[LHS_R:.+]] = reshape %[[LHS]] : tensor<4x8x16xf32> -> tensor<4x128xf32>
// CHECK-NEXT: %[[RHS_R:.+]] = reshape %[[RHS]] : tensor<8x16x32xf32> -> tensor<128x32xf32>
// CHECK-NEXT: %[[RES:.+]] = matmul(%[[LHS_R]], %[[RHS_R]]) : (tensor<4x128xf32>, tensor<128x32xf32>) -> tensor<4x32xf32>
// CHECK-NEXT: results %[[RES]] : tensor<4x32xf32>
func.func @multiple_contracting_dims(%arg0: tensor<4x8x16xf32>, %arg1: tensor<8x16x32xf32>) -> tensor<4x32xf32> {
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1, 2] x [0, 1] : (tensor<4x8x16xf32>, tensor<8x16x32xf32>) -> tensor<4x32xf32>
  return %0 : tensor<4x32xf32>
}

// -----

// Non-leading and reordered batch dimensions, reordered multi-dimensional
// contraction, and multiple free dimensions on both operands.
// CHECK-LABEL: nv_tensor_ir.graph @transpose_reshape_all
// CHECK-SAME: (%[[LHS:.+]]: tensor<9x8x5x4x3x2xf32>, %[[RHS:.+]]: tensor<2x6x8x3x7x9xf32>) -> tensor<2x3x5x4x6x7xf32>
// CHECK-NEXT: %[[LHS_T:.+]] = transpose %[[LHS]] permutation = [5, 4, 2, 3, 1, 0] : tensor<9x8x5x4x3x2xf32> -> tensor<2x3x5x4x8x9xf32>
// CHECK-NEXT: %[[LHS_R:.+]] = reshape %[[LHS_T]] : tensor<2x3x5x4x8x9xf32> -> tensor<6x20x72xf32>
// CHECK-NEXT: %[[RHS_T:.+]] = transpose %[[RHS]] permutation = [0, 3, 2, 5, 1, 4] : tensor<2x6x8x3x7x9xf32> -> tensor<2x3x8x9x6x7xf32>
// CHECK-NEXT: %[[RHS_R:.+]] = reshape %[[RHS_T]] : tensor<2x3x8x9x6x7xf32> -> tensor<6x72x42xf32>
// CHECK-NEXT: %[[MATMUL:.+]] = matmul(%[[LHS_R]], %[[RHS_R]]) : (tensor<6x20x72xf32>, tensor<6x72x42xf32>) -> tensor<6x20x42xf32>
// CHECK-NEXT: %[[RES:.+]] = reshape %[[MATMUL]] : tensor<6x20x42xf32> -> tensor<2x3x5x4x6x7xf32>
// CHECK-NEXT: results %[[RES]] : tensor<2x3x5x4x6x7xf32>
func.func @transpose_reshape_all(%arg0: tensor<9x8x5x4x3x2xf32>, %arg1: tensor<2x6x8x3x7x9xf32>) -> tensor<2x3x5x4x6x7xf32> {
  %0 = stablehlo.dot_general %arg0, %arg1, batching_dims = [5, 4] x [0, 3], contracting_dims = [1, 0] x [2, 5] : (tensor<9x8x5x4x3x2xf32>, tensor<2x6x8x3x7x9xf32>) -> tensor<2x3x5x4x6x7xf32>
  return %0 : tensor<2x3x5x4x6x7xf32>
}

// -----

// Precision configs are dropped since TensorIR matmul defaults to ieee.
// CHECK-LABEL: nv_tensor_ir.graph @precision_dropped
// CHECK-SAME: (%[[LHS:.+]]: tensor<8x16xf32>, %[[RHS:.+]]: tensor<16x32xf32>) -> tensor<8x32xf32>
// CHECK-NEXT: %[[RES:.+]] = matmul(%[[LHS]], %[[RHS]]) : (tensor<8x16xf32>, tensor<16x32xf32>) -> tensor<8x32xf32>
// CHECK-NEXT: results %[[RES]] : tensor<8x32xf32>
func.func @precision_dropped(%arg0: tensor<8x16xf32>, %arg1: tensor<16x32xf32>) -> tensor<8x32xf32> {
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0], precision = [HIGHEST, DEFAULT] : (tensor<8x16xf32>, tensor<16x32xf32>) -> tensor<8x32xf32>
  return %0 : tensor<8x32xf32>
}
