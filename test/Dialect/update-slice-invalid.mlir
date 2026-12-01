// RUN: tensor_ir-opt %s --verify-diagnostics --split-input-file
// Tests the verifier of update_slice.

func.func @starts_length(%dest: tensor<4x6xf32>, %update: tensor<2x3xf32>) -> tensor<4x6xf32> {
  // expected-error@below {{expects starts to have length equal to tensor rank (2)}}
  %out = nv_tensor_ir.update_slice %dest, %update starts = [1] : tensor<4x6xf32>, tensor<2x3xf32> -> tensor<4x6xf32>
  return %out : tensor<4x6xf32>
}

// -----

func.func @negative_start(%dest: tensor<4x6xf32>, %update: tensor<2x3xf32>) -> tensor<4x6xf32> {
  // expected-error@below {{starts must be non-negative}}
  %out = nv_tensor_ir.update_slice %dest, %update starts = [-1, 0] : tensor<4x6xf32>, tensor<2x3xf32> -> tensor<4x6xf32>
  return %out : tensor<4x6xf32>
}

// -----

// The dynamic starts of the operation do not match the number of dynamic
// entries of starts. The generic form can express this.
func.func @dynamic_start_count(%dest: tensor<4x6xf32>, %update: tensor<2x3xf32>) -> tensor<4x6xf32> {
  // expected-error@below {{expected 1 dynamic starts values}}
  %out = "nv_tensor_ir.update_slice"(%dest, %update) <{starts = array<i64: -9223372036854775808, 0>}> : (tensor<4x6xf32>, tensor<2x3xf32>) -> tensor<4x6xf32>
  return %out : tensor<4x6xf32>
}

// -----

func.func @update_too_large(%dest: tensor<4x6xf32>, %update: tensor<5x3xf32>) -> tensor<4x6xf32> {
  // expected-error@below {{expects the update extent 5 in dimension #0 not to exceed the destination extent 4}}
  %out = nv_tensor_ir.update_slice %dest, %update starts = [0, 0] : tensor<4x6xf32>, tensor<5x3xf32> -> tensor<4x6xf32>
  return %out : tensor<4x6xf32>
}

// -----

func.func @update_rank(%dest: tensor<4x6xf32>, %update: tensor<2xf32>) -> tensor<4x6xf32> {
  // expected-error@below {{same rank}}
  %out = nv_tensor_ir.update_slice %dest, %update starts = [0, 0] : tensor<4x6xf32>, tensor<2xf32> -> tensor<4x6xf32>
  return %out : tensor<4x6xf32>
}

// -----

func.func @element_type(%dest: tensor<4x6xf32>, %update: tensor<2x3xf16>) -> tensor<4x6xf32> {
  // expected-error@below {{same element type}}
  %out = nv_tensor_ir.update_slice %dest, %update starts = [0, 0] : tensor<4x6xf32>, tensor<2x3xf16> -> tensor<4x6xf32>
  return %out : tensor<4x6xf32>
}

// -----

func.func @result_type(%dest: tensor<4x6xf32>, %update: tensor<2x3xf32>) -> tensor<4x7xf32> {
  // expected-error@below {{same type}}
  %out = nv_tensor_ir.update_slice %dest, %update starts = [0, 0] : tensor<4x6xf32>, tensor<2x3xf32> -> tensor<4x7xf32>
  return %out : tensor<4x7xf32>
}

// -----

func.func @signless_integer(%dest: tensor<4x6xi32>, %update: tensor<2x3xi32>) -> tensor<4x6xi32> {
  // expected-error@below {{must be TensorIR-compatible ranked tensor}}
  %out = nv_tensor_ir.update_slice %dest, %update starts = [0, 0] : tensor<4x6xi32>, tensor<2x3xi32> -> tensor<4x6xi32>
  return %out : tensor<4x6xi32>
}

// -----

func.func @excess_dynamic_starts(%dest: tensor<4x6xf32>, %update: tensor<2x3xf32>, %row: index) -> tensor<4x6xf32> {
  // expected-error@below {{expected 0 dynamic starts values}}
  %out = "nv_tensor_ir.update_slice"(%dest, %update, %row) <{starts = array<i64: 0, 0>}> : (tensor<4x6xf32>, tensor<2x3xf32>, index) -> tensor<4x6xf32>
  return %out : tensor<4x6xf32>
}

// -----

func.func @non_index_dynamic_start(%dest: tensor<4x6xf32>, %update: tensor<2x3xf32>, %row: i32) -> tensor<4x6xf32> {
  // expected-error@below {{operand #2 must be variadic of index}}
  %out = "nv_tensor_ir.update_slice"(%dest, %update, %row) <{starts = array<i64: -9223372036854775808, 0>}> : (tensor<4x6xf32>, tensor<2x3xf32>, i32) -> tensor<4x6xf32>
  return %out : tensor<4x6xf32>
}
