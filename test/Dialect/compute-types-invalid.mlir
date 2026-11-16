// RUN: tensor_ir-opt %s -split-input-file -verify-diagnostics

// Storage formats have no compute type, so arithmetic rejects them.

nv_tensor_ir.graph @fp4_add(%x: tensor<8xf4E2M1FN>) -> tensor<8xf4E2M1FN> {
  // expected-error @below {{operand #0 must be TensorIR-compatible ranked tensor of f16, bf16, f32, f64, f8E4M3FN, or f8E5M2}}
  %r = add %x, %x : tensor<8xf4E2M1FN>
  results %r : tensor<8xf4E2M1FN>
}

// -----

nv_tensor_ir.graph @tf32_sigmoid(%x: tensor<8xtf32>) -> tensor<8xtf32> {
  // expected-error @below {{operand #0 must be TensorIR-compatible ranked tensor of f16, bf16, f32, f64, f8E4M3FN, or f8E5M2}}
  %r = sigmoid_fwd %x : tensor<8xtf32>
  results %r : tensor<8xtf32>
}

// -----

nv_tensor_ir.graph @e8m0_reduce(%x: tensor<8xf8E8M0FNU>) -> tensor<1xf8E8M0FNU> {
  // expected-error @below {{operand #0 must be TensorIR-compatible ranked tensor of f16, bf16, f32, f64, f8E4M3FN, or f8E5M2}}
  %r = reduce(%x) <dimensions = [0], reduction_mode = <max>> : tensor<8xf8E8M0FNU> -> tensor<1xf8E8M0FNU>
  results %r : tensor<1xf8E8M0FNU>
}

// -----

nv_tensor_ir.graph @fnuz_cmp(%x: tensor<8xf8E4M3FNUZ>) -> tensor<8xi1> {
  // expected-error @below {{'lhs' must be TensorIR-compatible ranked tensor of f16, bf16, f32, f64, f8E4M3FN, or f8E5M2}}
  %r = cmp %x olt %x : tensor<8xf8E4M3FNUZ>
  results %r : tensor<8xi1>
}

// -----

nv_tensor_ir.graph @fp4_elu(%x: tensor<8xf4E2M1FN>) -> tensor<8xf4E2M1FN> {
  // expected-error @below {{operand #0 must be TensorIR-compatible ranked tensor of f16, bf16, f32, f64, f8E4M3FN, or f8E5M2}}
  %r = elu_fwd <beta = 1.0 : f32> %x : tensor<8xf4E2M1FN>
  results %r : tensor<8xf4E2M1FN>
}
