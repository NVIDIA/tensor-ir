// RUN: tensor_ir-opt %s --verify-diagnostics --split-input-file
// Tests the verifier of bitcast.

func.func @negative_wider_result(%in: tensor<8xf32>) -> tensor<8xsi64> {
  // expected-error@below {{expects the source and result element types to have the same bit width, but got 32 and 64}}
  %out = nv_tensor_ir.bitcast %in : tensor<8xf32> -> tensor<8xsi64>
  return %out : tensor<8xsi64>
}

// -----

func.func @negative_narrower_result(%in: tensor<8xf32>) -> tensor<8xf16> {
  // expected-error@below {{expects the source and result element types to have the same bit width, but got 32 and 16}}
  %out = nv_tensor_ir.bitcast %in : tensor<8xf32> -> tensor<8xf16>
  return %out : tensor<8xf16>
}

// -----

// A boolean has 1 bit.
func.func @negative_boolean(%in: tensor<8xi1>) -> tensor<8xsi8> {
  // expected-error@below {{expects the source and result element types to have the same bit width, but got 1 and 8}}
  %out = nv_tensor_ir.bitcast %in : tensor<8xi1> -> tensor<8xsi8>
  return %out : tensor<8xsi8>
}

// -----

// The shape does not change, even between element types of the same width.
func.func @negative_shape_changes(%in: tensor<8xf16>) -> tensor<4xf16> {
  // expected-error@below {{same shape}}
  %out = nv_tensor_ir.bitcast %in : tensor<8xf16> -> tensor<4xf16>
  return %out : tensor<4xf16>
}

// -----

func.func @negative_rank_changes(%in: tensor<2x4xf32>) -> tensor<8xsi32> {
  // expected-error@below {{same shape}}
  %out = nv_tensor_ir.bitcast %in : tensor<2x4xf32> -> tensor<8xsi32>
  return %out : tensor<8xsi32>
}

// -----

func.func @negative_dynamic_to_static(%in: tensor<?xf32>) -> tensor<8xsi32> {
  // expected-error@below {{same shape}}
  %out = nv_tensor_ir.bitcast %in : tensor<?xf32> -> tensor<8xsi32>
  return %out : tensor<8xsi32>
}
