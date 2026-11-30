// RUN: tensor_ir-opt %s --verify-diagnostics --split-input-file
// Tests the operand constraint of to_index.

func.func @two_elements(%in: tensor<2xsi32>) -> index {
  // expected-error@below {{must be TensorIR integer tensor with a single element}}
  %out = nv_tensor_ir.to_index %in : tensor<2xsi32>
  return %out : index
}

// -----

func.func @one_by_two(%in: tensor<1x2xsi32>) -> index {
  // expected-error@below {{must be TensorIR integer tensor with a single element}}
  %out = nv_tensor_ir.to_index %in : tensor<1x2xsi32>
  return %out : index
}

// -----

// A dynamic extent is not known to be 1.
func.func @dynamic(%in: tensor<?xsi32>) -> index {
  // expected-error@below {{must be TensorIR integer tensor with a single element}}
  %out = nv_tensor_ir.to_index %in : tensor<?xsi32>
  return %out : index
}

// -----

func.func @float(%in: tensor<1xf32>) -> index {
  // expected-error@below {{must be TensorIR integer tensor with a single element}}
  %out = nv_tensor_ir.to_index %in : tensor<1xf32>
  return %out : index
}

// -----

func.func @boolean(%in: tensor<1xi1>) -> index {
  // expected-error@below {{must be TensorIR integer tensor with a single element}}
  %out = nv_tensor_ir.to_index %in : tensor<1xi1>
  return %out : index
}
