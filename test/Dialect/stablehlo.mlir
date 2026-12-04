// REQUIRES: stablehlo
// RUN: tensor_ir-opt %s | FileCheck %s
// Verify the printed output can be parsed.
// RUN: tensor_ir-opt %s | tensor_ir-opt | FileCheck %s
// Verify the generic form can be parsed.
// RUN: tensor_ir-opt -mlir-print-op-generic %s | tensor_ir-opt | FileCheck %s

// Tests that tensor_ir-opt registers the StableHLO input dialects, so StableHLO
// and CHLO IR parses and round-trips. There is no conversion to TensorIR yet.

// CHECK-LABEL: func.func @stablehlo_ops
// CHECK-SAME: (%[[A:.+]]: tensor<4x8xf32>, %[[B:.+]]: tensor<8x16xf32>)
func.func @stablehlo_ops(%a: tensor<4x8xf32>, %b: tensor<8x16xf32>) -> tensor<4x16xf32> {
  // CHECK: %[[DOT:.+]] = stablehlo.dot_general %[[A]], %[[B]], contracting_dims = [1] x [0]
  %dot = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0]
      : (tensor<4x8xf32>, tensor<8x16xf32>) -> tensor<4x16xf32>
  // CHECK: %[[SUM:.+]] = stablehlo.add %[[DOT]], %[[DOT]] : tensor<4x16xf32>
  %sum = stablehlo.add %dot, %dot : tensor<4x16xf32>
  // CHECK: return %[[SUM]]
  return %sum : tensor<4x16xf32>
}

// CHECK-LABEL: func.func @chlo_ops
// CHECK-SAME: (%[[X:.+]]: tensor<4x8xf32>, %[[Y:.+]]: tensor<8xf32>)
func.func @chlo_ops(%x: tensor<4x8xf32>, %y: tensor<8xf32>) -> tensor<4x8xf32> {
  // CHECK: %[[BC:.+]] = chlo.broadcast_add %[[X]], %[[Y]] {broadcast_dimensions = array<i64: 1>}
  %bc = chlo.broadcast_add %x, %y {broadcast_dimensions = array<i64: 1>}
      : (tensor<4x8xf32>, tensor<8xf32>) -> tensor<4x8xf32>
  // CHECK: return %[[BC]]
  return %bc : tensor<4x8xf32>
}
