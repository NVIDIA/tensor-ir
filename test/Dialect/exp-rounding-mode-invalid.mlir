// RUN: tensor_ir-opt %s --split-input-file --verify-diagnostics

nv_tensor_ir.graph @approx_f64(%x: tensor<128xf64>) -> tensor<128xf64> {
  // expected-error @below {{approx rounding_mode does not support f64}}
  %y = exp %x <{rounding_mode = #nv_tensor_ir.exp_rounding_mode<approx>}> : tensor<128xf64>
  results %y : tensor<128xf64>
}

// -----

nv_tensor_ir.graph @storage_fp4(%x: tensor<128xf4E2M1FN>) -> tensor<128xf4E2M1FN> {
  // expected-error @below {{operand #0 must be TensorIR-compatible ranked tensor of f16, bf16, f32, f64, f8E4M3FN, or f8E5M2}}
  %y = exp %x <{rounding_mode = #nv_tensor_ir.exp_rounding_mode<full>}> : tensor<128xf4E2M1FN>
  results %y : tensor<128xf4E2M1FN>
}

// -----

nv_tensor_ir.graph @wrong_attribute_type(%x: tensor<128xf32>) -> tensor<128xf32> {
  // expected-error @below {{Invalid attribute `rounding_mode` in property conversion}}
  %y = exp %x <{rounding_mode = "approx"}> : tensor<128xf32>
  results %y : tensor<128xf32>
}

// -----

nv_tensor_ir.graph @unsupported_rounding(%x: tensor<128xf32>) -> tensor<128xf32> {
  // expected-error @+2 {{expected ::mlir::nv_tensor_ir::ExpRoundingMode to be one of: full, approx}}
  // expected-error @+1 {{failed to parse ExpRoundingModeAttr parameter 'value'}}
  %y = exp %x <{rounding_mode = #nv_tensor_ir.exp_rounding_mode<nearest_even>}> : tensor<128xf32>
  results %y : tensor<128xf32>
}
