// RUN: tensor_ir-opt %s --verify-diagnostics --split-input-file
// Tests the verifier of gather.

func.func @gather_scalar_source(%src: tensor<f32>, %idx: tensor<2x1xsi32>) -> tensor<2xf32> {
  // expected-error@below {{expects the source to have rank at least 1}}
  %out = nv_tensor_ir.gather %src[%idx] dims = [0] : tensor<f32>, tensor<2x1xsi32> -> tensor<2xf32>
  return %out : tensor<2xf32>
}

// -----

func.func @gather_all_batch_dims(%src: tensor<4x8xf32>, %idx: tensor<4x8x2x1xsi32>) -> tensor<4x8x2xf32> {
  // expected-error@below {{expects batch_dims 2 to be less than the source rank 2}}
  %out = nv_tensor_ir.gather %src[%idx] dims = [1] batch_dims = 2 : tensor<4x8xf32>, tensor<4x8x2x1xsi32> -> tensor<4x8x2xf32>
  return %out : tensor<4x8x2xf32>
}

// -----

func.func @gather_no_dims(%src: tensor<8x4xf32>, %idx: tensor<2x0xsi32>) -> tensor<2x1x4xf32> {
  // expected-error@below {{expects dims to list at least one dimension}}
  %out = nv_tensor_ir.gather %src[%idx] dims = [] : tensor<8x4xf32>, tensor<2x0xsi32> -> tensor<2x1x4xf32>
  return %out : tensor<2x1x4xf32>
}

// -----

func.func @gather_dim_out_of_range(%src: tensor<8x4xf32>, %idx: tensor<2x1xsi32>) -> tensor<2x8x1xf32> {
  // expected-error@below {{expects dims entry #0 (2) to be a non-batch source dimension, in [0, 2)}}
  %out = nv_tensor_ir.gather %src[%idx] dims = [2] : tensor<8x4xf32>, tensor<2x1xsi32> -> tensor<2x8x1xf32>
  return %out : tensor<2x8x1xf32>
}

// -----

func.func @gather_negative_dim(%src: tensor<8x4xf32>, %idx: tensor<2x1xsi32>) -> tensor<2x1x4xf32> {
  // expected-error@below {{expects dims entry #0 (-1) to be a non-batch source dimension, in [0, 2)}}
  %out = nv_tensor_ir.gather %src[%idx] dims = [-1] : tensor<8x4xf32>, tensor<2x1xsi32> -> tensor<2x1x4xf32>
  return %out : tensor<2x1x4xf32>
}

// -----

func.func @gather_batch_dim_indexed(%src: tensor<4x8xf32>, %idx: tensor<4x2x1xsi32>) -> tensor<4x2x1xf32> {
  // expected-error@below {{expects dims entry #0 (0) to be a non-batch source dimension, in [1, 2)}}
  %out = nv_tensor_ir.gather %src[%idx] dims = [0] batch_dims = 1 : tensor<4x8xf32>, tensor<4x2x1xsi32> -> tensor<4x2x1xf32>
  return %out : tensor<4x2x1xf32>
}

// -----

func.func @gather_repeated_dim(%src: tensor<8x4xf32>, %idx: tensor<2x2xsi32>) -> tensor<2x1x4xf32> {
  // expected-error@below {{expects dims to be distinct, but 0 is listed twice}}
  %out = nv_tensor_ir.gather %src[%idx] dims = [0, 0] : tensor<8x4xf32>, tensor<2x2xsi32> -> tensor<2x1x4xf32>
  return %out : tensor<2x1x4xf32>
}

// -----

func.func @gather_indices_rank(%src: tensor<8x4xf32>, %idx: tensor<2xsi32>) -> tensor<2x1x4xf32> {
  // expected-error@below {{expects indices to have rank 2 (the batch dimensions, the windows, then the start components), but got 1}}
  %out = nv_tensor_ir.gather %src[%idx] dims = [0] : tensor<8x4xf32>, tensor<2xsi32> -> tensor<2x1x4xf32>
  return %out : tensor<2x1x4xf32>
}

// -----

func.func @gather_components(%src: tensor<8x4xf32>, %idx: tensor<2x2xsi32>) -> tensor<2x1x4xf32> {
  // expected-error@below {{expects indices to have 1 start components, one per entry of dims, but got 2}}
  %out = nv_tensor_ir.gather %src[%idx] dims = [0] : tensor<8x4xf32>, tensor<2x2xsi32> -> tensor<2x1x4xf32>
  return %out : tensor<2x1x4xf32>
}

// -----

func.func @gather_dynamic_components(%src: tensor<8x4xf32>, %idx: tensor<2x?xsi32>) -> tensor<2x1x4xf32> {
  // expected-error@below {{expects indices to have 1 start components, one per entry of dims, but got ?}}
  %out = nv_tensor_ir.gather %src[%idx] dims = [0] : tensor<8x4xf32>, tensor<2x?xsi32> -> tensor<2x1x4xf32>
  return %out : tensor<2x1x4xf32>
}

// -----

func.func @gather_float_indices(%src: tensor<8x4xf32>, %idx: tensor<2x1xf32>) -> tensor<2x1x4xf32> {
  // expected-error@below {{operand #1 must be}}
  %out = nv_tensor_ir.gather %src[%idx] dims = [0] : tensor<8x4xf32>, tensor<2x1xf32> -> tensor<2x1x4xf32>
  return %out : tensor<2x1x4xf32>
}

// -----

func.func @gather_result_rank(%src: tensor<8x4xf32>, %idx: tensor<2x1xsi32>) -> tensor<2x4xf32> {
  // expected-error@below {{expects the result to have rank 3 (the batch dimensions, the windows, then one dimension per non-batch source dimension), but got 2}}
  %out = nv_tensor_ir.gather %src[%idx] dims = [0] : tensor<8x4xf32>, tensor<2x1xsi32> -> tensor<2x4xf32>
  return %out : tensor<2x4xf32>
}

// -----

func.func @gather_element_type(%src: tensor<8x4xf32>, %idx: tensor<2x1xsi32>) -> tensor<2x1x4xf16> {
  // expected-error@below {{failed to verify that all of {src, result} have same element type}}
  %out = nv_tensor_ir.gather %src[%idx] dims = [0] : tensor<8x4xf32>, tensor<2x1xsi32> -> tensor<2x1x4xf16>
  return %out : tensor<2x1x4xf16>
}

// -----

func.func @gather_batch_extent(%src: tensor<4x8xf32>, %idx: tensor<3x2x1xsi32>) -> tensor<4x2x1xf32> {
  // expected-error@below {{expects batch dimension #0 to have the same extent in the source, the indices and the result, but got 4, 3 and 4}}
  %out = nv_tensor_ir.gather %src[%idx] dims = [1] batch_dims = 1 : tensor<4x8xf32>, tensor<3x2x1xsi32> -> tensor<4x2x1xf32>
  return %out : tensor<4x2x1xf32>
}

// -----

// A dynamic batch extent is not equal to a static one.
func.func @gather_dynamic_batch_extent(%src: tensor<?x8xf32>, %idx: tensor<?x2x1xsi32>) -> tensor<4x2x1xf32> {
  // expected-error@below {{expects batch dimension #0 to have the same extent in the source, the indices and the result, but got ?, ? and 4}}
  %out = nv_tensor_ir.gather %src[%idx] dims = [1] batch_dims = 1 : tensor<?x8xf32>, tensor<?x2x1xsi32> -> tensor<4x2x1xf32>
  return %out : tensor<4x2x1xf32>
}

// -----

func.func @gather_window_count(%src: tensor<8x4xf32>, %idx: tensor<2x1xsi32>) -> tensor<3x1x4xf32> {
  // expected-error@below {{expects result dimension #0 to have extent 2, the number of windows in the indices, but got 3}}
  %out = nv_tensor_ir.gather %src[%idx] dims = [0] : tensor<8x4xf32>, tensor<2x1xsi32> -> tensor<3x1x4xf32>
  return %out : tensor<3x1x4xf32>
}

// -----

func.func @gather_dynamic_window_count(%src: tensor<8x4xf32>, %idx: tensor<?x1xsi32>) -> tensor<2x1x4xf32> {
  // expected-error@below {{expects result dimension #0 to have extent ?, the number of windows in the indices, but got 2}}
  %out = nv_tensor_ir.gather %src[%idx] dims = [0] : tensor<8x4xf32>, tensor<?x1xsi32> -> tensor<2x1x4xf32>
  return %out : tensor<2x1x4xf32>
}

// -----

func.func @gather_window_too_large(%src: tensor<8x4xf32>, %idx: tensor<2x1xsi32>) -> tensor<2x9x4xf32> {
  // expected-error@below {{expects the window extent 9 in source dimension #0 not to exceed the source extent 8}}
  %out = nv_tensor_ir.gather %src[%idx] dims = [0] : tensor<8x4xf32>, tensor<2x1xsi32> -> tensor<2x9x4xf32>
  return %out : tensor<2x9x4xf32>
}

// -----

func.func @gather_dynamic_window_of_static_dim(%src: tensor<8x4xf32>, %idx: tensor<2x1xsi32>) -> tensor<2x1x?xf32> {
  // expected-error@below {{expects the window extent in source dimension #1 to be static, or dynamic only for a dynamic dimension that is not in dims}}
  %out = nv_tensor_ir.gather %src[%idx] dims = [0] : tensor<8x4xf32>, tensor<2x1xsi32> -> tensor<2x1x?xf32>
  return %out : tensor<2x1x?xf32>
}

// -----

func.func @gather_dynamic_window_of_indexed_dim(%src: tensor<?x4xf32>, %idx: tensor<2x1xsi32>) -> tensor<2x?x4xf32> {
  // expected-error@below {{expects the window extent in source dimension #0 to be static, or dynamic only for a dynamic dimension that is not in dims}}
  %out = nv_tensor_ir.gather %src[%idx] dims = [0] : tensor<?x4xf32>, tensor<2x1xsi32> -> tensor<2x?x4xf32>
  return %out : tensor<2x?x4xf32>
}

// -----

func.func @gather_zero_fill_f8e8m0fnu(%src: tensor<8x4xf8E8M0FNU>, %idx: tensor<2x1xsi32>) -> tensor<2x1x4xf8E8M0FNU> {
  // expected-error@below {{mode zero_fill is not supported for element type f8E8M0FNU, which cannot represent zero}}
  %out = nv_tensor_ir.gather %src[%idx] dims = [0] mode = zero_fill : tensor<8x4xf8E8M0FNU>, tensor<2x1xsi32> -> tensor<2x1x4xf8E8M0FNU>
  return %out : tensor<2x1x4xf8E8M0FNU>
}
