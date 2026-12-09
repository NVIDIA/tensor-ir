// RUN: tensor_ir-opt %s --verify-diagnostics --split-input-file
// Tests the result constraint of from_index.

func.func @two_elements(%in: index) -> tensor<2xsi32> {
  // expected-error@below {{must be TensorIR integer tensor with a single element}}
  %out = nv_tensor_ir.from_index %in : tensor<2xsi32>
  return %out : tensor<2xsi32>
}

// -----

func.func @one_by_two(%in: index) -> tensor<1x2xsi32> {
  // expected-error@below {{must be TensorIR integer tensor with a single element}}
  %out = nv_tensor_ir.from_index %in : tensor<1x2xsi32>
  return %out : tensor<1x2xsi32>
}

// -----

// A dynamic extent is not known to be 1.
func.func @dynamic(%in: index) -> tensor<?xsi32> {
  // expected-error@below {{must be TensorIR integer tensor with a single element}}
  %out = nv_tensor_ir.from_index %in : tensor<?xsi32>
  return %out : tensor<?xsi32>
}

// -----

func.func @float(%in: index) -> tensor<1xf32> {
  // expected-error@below {{must be TensorIR integer tensor with a single element}}
  %out = nv_tensor_ir.from_index %in : tensor<1xf32>
  return %out : tensor<1xf32>
}

// -----

func.func @boolean(%in: index) -> tensor<1xi1> {
  // expected-error@below {{must be TensorIR integer tensor with a single element}}
  %out = nv_tensor_ir.from_index %in : tensor<1xi1>
  return %out : tensor<1xi1>
}

// -----

func.func @signless(%in: index) -> tensor<1xi32> {
  // expected-error@below {{must be TensorIR integer tensor with a single element}}
  %out = nv_tensor_ir.from_index %in : tensor<1xi32>
  return %out : tensor<1xi32>
}

// -----

func.func @zero_extent(%in: index) -> tensor<0xsi32> {
  // expected-error@below {{must be TensorIR integer tensor with a single element}}
  %out = nv_tensor_ir.from_index %in : tensor<0xsi32>
  return %out : tensor<0xsi32>
}

// -----

func.func @scalar_generic(%in: index) -> si32 {
  // expected-error@below {{must be TensorIR integer tensor with a single element}}
  %out = "nv_tensor_ir.from_index"(%in) : (index) -> si32
  return %out : si32
}

// -----

func.func @non_index_input(%in: i32) -> tensor<si32> {
  // expected-error@below {{operand #0 must be index, but got 'i32'}}
  %out = "nv_tensor_ir.from_index"(%in) : (i32) -> tensor<si32>
  return %out : tensor<si32>
}
