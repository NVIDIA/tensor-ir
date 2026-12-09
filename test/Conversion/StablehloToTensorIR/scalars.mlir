// REQUIRES: stablehlo
// RUN: tensor_ir-opt %s --split-input-file --convert-stablehlo-to-tensor-ir | FileCheck %s

// A rank-0 argument stays a rank-0 tensor, also when all its uses take a
// scalar.
// CHECK-LABEL: nv_tensor_ir.graph @scalar_argument
// CHECK-SAME: (%[[S:.+]]: tensor<f32>)
func.func @scalar_argument(%s: tensor<f32>) -> tensor<2x3xf32> {
  // CHECK: %[[R:.+]] = reshape %[[S]] : tensor<f32> -> tensor<1x1xf32>
  // CHECK: %[[B:.+]] = broadcast %[[R]] : tensor<1x1xf32> -> tensor<2x3xf32>
  %0 = stablehlo.broadcast_in_dim %s, dims = [] : (tensor<f32>) -> tensor<2x3xf32>
  // CHECK: results %[[B]]
  return %0 : tensor<2x3xf32>
}

// -----

// A rank-0 constant is a rank-0 tensor constant.
// CHECK-LABEL: nv_tensor_ir.graph @scalar_constant
func.func @scalar_constant() -> tensor<2x3xf32> {
  // CHECK: %[[C:.+]] = constant dense<2.500000e+00> : tensor<f32>
  %c = stablehlo.constant dense<2.5> : tensor<f32>
  // CHECK: reshape %[[C]] : tensor<f32> -> tensor<1x1xf32>
  %0 = stablehlo.broadcast_in_dim %c, dims = [] : (tensor<f32>) -> tensor<2x3xf32>
  return %0 : tensor<2x3xf32>
}

// -----

// A scalar result is a rank-0 tensor.
// CHECK-LABEL: nv_tensor_ir.graph @scalar_result
// CHECK-SAME: (%[[S:.+]]: tensor<f32>) -> (tensor<f32>, tensor<2xf32>)
func.func @scalar_result(%s: tensor<f32>) -> (tensor<f32>, tensor<2xf32>) {
  %0 = stablehlo.broadcast_in_dim %s, dims = [] : (tensor<f32>) -> tensor<2xf32>
  // CHECK: results %[[S]], %{{.+}} : tensor<f32>, tensor<2xf32>
  return %s, %0 : tensor<f32>, tensor<2xf32>
}

// -----

// A start that is not a constant is clamped to the operand and converted to an
// index, which is how TensorIR takes a dynamic start. The constant start is part
// of the static offset, and the extent of the dynamic one is its limit.
// CHECK-LABEL: nv_tensor_ir.graph @dynamic_slice_start
// CHECK-SAME: (%[[X:.+]]: tensor<8x16xf32>, %[[I:.+]]: tensor<si32>)
func.func @dynamic_slice_start(%x: tensor<8x16xf32>, %i: tensor<i32>) -> tensor<4x8xf32> {
  %c = stablehlo.constant dense<2> : tensor<i32>
  // CHECK: %[[ZERO:.+]] = constant dense<0> : tensor<si32>
  // CHECK: %[[LOW:.+]] = max %[[I]], %[[ZERO]] : tensor<si32>
  // CHECK: %[[LAST:.+]] = constant dense<8> : tensor<si32>
  // CHECK: %[[CLAMPED:.+]] = min %[[LOW]], %[[LAST]] : tensor<si32>
  // CHECK: %[[INDEX:.+]] = to_index %[[CLAMPED]] : tensor<si32>
  // CHECK: %[[S:.+]] = slice %[[X]] starts = [2, %[[INDEX]]] limits = [6, 8] strides = [1, 1]
  %0 = stablehlo.dynamic_slice %x, %c, %i, sizes = [4, 8] : (tensor<8x16xf32>, tensor<i32>, tensor<i32>) -> tensor<4x8xf32>
  // CHECK: results %[[S]]
  return %0 : tensor<4x8xf32>
}

// -----

// A computed start is converted like an argument.
// CHECK-LABEL: nv_tensor_ir.graph @dynamic_slice_computed_start
// CHECK-SAME: (%[[X:.+]]: tensor<8xf32>, %[[I:.+]]: tensor<si32>, %[[J:.+]]: tensor<si32>)
func.func @dynamic_slice_computed_start(%x: tensor<8xf32>, %i: tensor<i32>, %j: tensor<i32>) -> tensor<4xf32> {
  // CHECK: %[[K:.+]] = add %[[I]], %[[J]] : tensor<si32>
  %k = stablehlo.add %i, %j : tensor<i32>
  // CHECK: %[[ZERO:.+]] = constant dense<0> : tensor<si32>
  // CHECK: %[[LOW:.+]] = max %[[K]], %[[ZERO]] : tensor<si32>
  // CHECK: %[[BOUND:.+]] = constant dense<4> : tensor<si32>
  // CHECK: %[[CLAMPED:.+]] = min %[[LOW]], %[[BOUND]] : tensor<si32>
  // CHECK: %[[INDEX:.+]] = to_index %[[CLAMPED]] : tensor<si32>
  // CHECK: %[[S:.+]] = slice %[[X]] starts = [%[[INDEX]]] limits = [4] strides = [1]
  // CHECK: results %[[S]] : tensor<4xf32>
  %0 = stablehlo.dynamic_slice %x, %k, sizes = [4] : (tensor<8xf32>, tensor<i32>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}

// -----

// An unsigned start needs no lower bound.
// CHECK-LABEL: nv_tensor_ir.graph @dynamic_slice_unsigned_start
// CHECK-SAME: (%[[X:.+]]: tensor<8xf32>, %[[I:.+]]: tensor<ui32>)
func.func @dynamic_slice_unsigned_start(%x: tensor<8xf32>, %i: tensor<ui32>) -> tensor<4xf32> {
  // CHECK-NOT: max
  // CHECK: %[[BOUND:.+]] = constant dense<4> : tensor<ui32>
  // CHECK: %[[CLAMPED:.+]] = min %[[I]], %[[BOUND]] : tensor<ui32>
  // CHECK: %[[INDEX:.+]] = to_index %[[CLAMPED]] : tensor<ui32>
  // CHECK: slice %[[X]] starts = [%[[INDEX]]] limits = [4] strides = [1]
  %0 = stablehlo.dynamic_slice %x, %i, sizes = [4] : (tensor<8xf32>, tensor<ui32>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}

// -----

// An unsigned narrow start whose upper bound exceeds the signed max of the
// same bit width (199 > 127 for ui8) builds an unsigned clamp constant.
// CHECK-LABEL: nv_tensor_ir.graph @dynamic_slice_ui8_large_bound
// CHECK-SAME: (%[[X:.+]]: tensor<200xf32>, %[[I:.+]]: tensor<ui8>)
func.func @dynamic_slice_ui8_large_bound(%x: tensor<200xf32>, %i: tensor<ui8>) -> tensor<1xf32> {
  // CHECK-NOT: max
  // CHECK: %[[BOUND:.+]] = constant dense<199> : tensor<ui8>
  // CHECK: %[[CLAMPED:.+]] = min %[[I]], %[[BOUND]] : tensor<ui8>
  // CHECK: %[[INDEX:.+]] = to_index %[[CLAMPED]] : tensor<ui8>
  // CHECK: slice %[[X]] starts = [%[[INDEX]]] limits = [1] strides = [1]
  %0 = stablehlo.dynamic_slice %x, %i, sizes = [1] : (tensor<200xf32>, tensor<ui8>) -> tensor<1xf32>
  return %0 : tensor<1xf32>
}

// -----

// A constant start is clamped to the operand bounds, as StableHLO does.
// CHECK-LABEL: nv_tensor_ir.graph @dynamic_slice_clamped
// CHECK-SAME: (%[[X:.+]]: tensor<8x16xf32>)
func.func @dynamic_slice_clamped(%x: tensor<8x16xf32>) -> tensor<4x8xf32> {
  %hi = stablehlo.constant dense<100> : tensor<i32>
  %lo = stablehlo.constant dense<-5> : tensor<i32>
  // CHECK: %[[S:.+]] = slice %[[X]] starts = [4, 0] limits = [8, 8] strides = [1, 1]
  %0 = stablehlo.dynamic_slice %x, %hi, %lo, sizes = [4, 8] : (tensor<8x16xf32>, tensor<i32>, tensor<i32>) -> tensor<4x8xf32>
  // CHECK: results %[[S]]
  return %0 : tensor<4x8xf32>
}

// -----

// An unsigned start above the range of int64_t is clamped like any other
// start that is too large, and does not wrap around to a negative one.
// CHECK-LABEL: nv_tensor_ir.graph @dynamic_slice_unsigned_clamped
// CHECK-SAME: (%[[X:.+]]: tensor<8x16xf32>)
func.func @dynamic_slice_unsigned_clamped(%x: tensor<8x16xf32>) -> tensor<4x8xf32> {
  %hi = stablehlo.constant dense<9223372036854775808> : tensor<ui64>
  %lo = stablehlo.constant dense<0> : tensor<ui64>
  // CHECK: %[[S:.+]] = slice %[[X]] starts = [4, 0] limits = [8, 8] strides = [1, 1]
  %0 = stablehlo.dynamic_slice %x, %hi, %lo, sizes = [4, 8] : (tensor<8x16xf32>, tensor<ui64>, tensor<ui64>) -> tensor<4x8xf32>
  // CHECK: results %[[S]]
  return %0 : tensor<4x8xf32>
}

// -----

// update_slice clamps a start by itself, so a start that is not a constant is
// only converted to an index. A constant start is clamped here.
// CHECK-LABEL: nv_tensor_ir.graph @dynamic_update_slice
// CHECK-SAME: (%[[X:.+]]: tensor<8x16xf32>, %[[U:.+]]: tensor<4x8xf32>, %[[I:.+]]: tensor<si32>)
func.func @dynamic_update_slice(%x: tensor<8x16xf32>, %u: tensor<4x8xf32>, %i: tensor<i32>) -> tensor<8x16xf32> {
  %c = stablehlo.constant dense<100> : tensor<i32>
  // CHECK: %[[INDEX:.+]] = to_index %[[I]] : tensor<si32>
  // CHECK-NOT: max
  // CHECK: %[[R:.+]] = update_slice %[[X]], %[[U]] starts = [%[[INDEX]], 8] : tensor<8x16xf32>, tensor<4x8xf32> -> tensor<8x16xf32>
  %0 = stablehlo.dynamic_update_slice %x, %u, %i, %c : (tensor<8x16xf32>, tensor<4x8xf32>, tensor<i32>, tensor<i32>) -> tensor<8x16xf32>
  // CHECK: results %[[R]]
  return %0 : tensor<8x16xf32>
}

// -----

// A dynamic ui64 start for dynamic_update_slice is upper-clamped before
// to_index so values >= 2^63 do not wrap into negative signed index values.
// CHECK-LABEL: nv_tensor_ir.graph @dynamic_update_slice_ui64_start
// CHECK-SAME: (%[[X:.+]]: tensor<8xf32>, %[[U:.+]]: tensor<4xf32>, %[[I:.+]]: tensor<ui64>)
func.func @dynamic_update_slice_ui64_start(%x: tensor<8xf32>, %u: tensor<4xf32>, %i: tensor<ui64>) -> tensor<8xf32> {
  // CHECK-NOT: max
  // CHECK: %[[BOUND:.+]] = constant dense<4> : tensor<ui64>
  // CHECK: %[[CLAMPED:.+]] = min %[[I]], %[[BOUND]] : tensor<ui64>
  // CHECK: %[[INDEX:.+]] = to_index %[[CLAMPED]] : tensor<ui64>
  // CHECK: %[[R:.+]] = update_slice %[[X]], %[[U]] starts = [%[[INDEX]]] : tensor<8xf32>, tensor<4xf32> -> tensor<8xf32>
  %0 = stablehlo.dynamic_update_slice %x, %u, %i : (tensor<8xf32>, tensor<4xf32>, tensor<ui64>) -> tensor<8xf32>
  // CHECK: results %[[R]]
  return %0 : tensor<8xf32>
}
