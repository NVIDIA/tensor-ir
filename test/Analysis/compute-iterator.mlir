// RUN: tensor_ir-opt %s --split-input-file -tir-bufferize -tir-normalize \
// RUN:   -test-compute-iterator -o /dev/null | FileCheck %s

// CHECK-LABEL: input coordinates for @matmul
// CHECK-DAG: tensor 0: [0, 2]
// CHECK-DAG: tensor 1: [2, 1]
nv_tensor_ir.graph @matmul(%in: tensor<2x5xf32>, %in_0: tensor<5x3xf32>) -> tensor<2x3xf32> {
  %v1_c1 = nv_tensor_ir.contraction(%in, %in_0) maps (d0, d1, d2) -> (d0, d2), (d2, d1), (d0, d1) : (tensor<2x5xf32>, tensor<5x3xf32>) -> tensor<2x3xf32>
  results %v1_c1 : tensor<2x3xf32>
}

// -----

// CHECK-LABEL: input coordinates for @unit_m
// CHECK-DAG: tensor 0: [1]
// CHECK-DAG: tensor 1: [1, 0]
nv_tensor_ir.graph @unit_m(%in: tensor<1x5xf32>, %in_0: tensor<5x3xf32>) -> tensor<1x3xf32> {
  %0 = reshape %in : tensor<1x5xf32> -> tensor<5xf32>
  %v3_c2 = nv_tensor_ir.contraction(%0, %in_0) maps (d0, d1) -> (d1), (d1, d0), (d0) : (tensor<5xf32>, tensor<5x3xf32>) -> tensor<3xf32>
  %2 = reshape %v3_c2 : tensor<3xf32> -> tensor<1x3xf32>
  results %2 : tensor<1x3xf32>
}

// -----

// CHECK-LABEL: input coordinates for @unit_n
// CHECK-DAG: tensor 0: [0, 1]
// CHECK-DAG: tensor 1: [1]
nv_tensor_ir.graph @unit_n(%in: tensor<2x5xf32>, %in_0: tensor<5x1xf32>) -> tensor<2x1xf32> {
  %0 = reshape %in_0 : tensor<5x1xf32> -> tensor<5xf32>
  %v3_c3 = nv_tensor_ir.contraction(%in, %0) maps (d0, d1) -> (d0, d1), (d1), (d0) : (tensor<2x5xf32>, tensor<5xf32>) -> tensor<2xf32>
  %2 = reshape %v3_c3 : tensor<2xf32> -> tensor<2x1xf32>
  results %2 : tensor<2x1xf32>
}

// -----

// CHECK-LABEL: input coordinates for @unit_k
// CHECK-DAG: tensor 0: [0]
// CHECK-DAG: tensor 1: [1]
nv_tensor_ir.graph @unit_k(%in: tensor<2x1xf32>, %in_0: tensor<1x3xf32>) -> tensor<2x3xf32> {
  %v1_c4 = nv_tensor_ir.contraction(%in, %in_0) maps (d0, d1, d2) -> (d0, d2), (d2, d1), (d0, d1) : (tensor<2x1xf32>, tensor<1x3xf32>) -> tensor<2x3xf32>
  results %v1_c4 : tensor<2x3xf32>
}

// -----

// CHECK-LABEL: input coordinates for @unit_mnk
// CHECK-DAG: tensor 0: []
// CHECK-DAG: tensor 1: []
nv_tensor_ir.graph @unit_mnk(%in: tensor<1x1xf32>, %in_0: tensor<1x1xf32>) -> tensor<1x1xf32> {
  %v2_c5 = nv_tensor_ir.contraction(%in, %in_0) maps (d0, d1) -> (d0, d1), (d0, d1), (d0) : (tensor<1x1xf32>, tensor<1x1xf32>) -> tensor<1xf32>
  %1 = reshape %v2_c5 : tensor<1xf32> -> tensor<1x1xf32>
  results %1 : tensor<1x1xf32>
}

// -----

// CHECK-LABEL: input coordinates for @transposed
// CHECK-DAG: tensor 0: [1, 2]
// CHECK-DAG: tensor 1: [2, 0]
nv_tensor_ir.graph @transposed(%in: tensor<2x5xf32>, %in_0: tensor<5x3xf32>) -> tensor<3x2xf32> {
  %v1_c6 = nv_tensor_ir.contraction(%in, %in_0) maps (d0, d1, d2) -> (d0, d2), (d2, d1), (d0, d1) : (tensor<2x5xf32>, tensor<5x3xf32>) -> tensor<2x3xf32>
  %v2_c6 = nv_tensor_ir.transpose %v1_c6 permutation = [1, 0] : tensor<2x3xf32> -> tensor<3x2xf32>
  results %v2_c6 : tensor<3x2xf32>
}
