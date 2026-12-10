// RUN: tensor_ir-opt %s --split-input-file --verify-diagnostics \
// RUN:   --convert-tensor-to-linalg

nv_tensor_ir.graph @mixed_contraction_types(%a: tensor<2x3xf16>, %b: tensor<3x4xf32>) -> tensor<2x4xf32> {
  // expected-error@below {{failed to legalize operation 'nv_tensor_ir.contraction'}}
  %r = contraction(%a, %b) maps (m, n, k) -> (m, k), (k, n), (m, n) : (tensor<2x3xf16>, tensor<3x4xf32>) -> tensor<2x4xf32>
  results %r : tensor<2x4xf32>
}

// -----

// Input verification rejects the cycle before the conversion can run.
nv_tensor_ir.graph @cycle(%a: tensor<2xf32>) -> tensor<2xf32> {
  // expected-error@below {{operand #1 does not dominate this use}}
  %x = add %a, %y : tensor<2xf32>
  // expected-note@below {{operand defined here}}
  %y = mul %x, %a : tensor<2xf32>
  results %x : tensor<2xf32>
}

// -----

nv_tensor_ir.graph @unsupported_unsigned_pow_width(%a: tensor<2xui64>, %b: tensor<2xui64>) -> tensor<2xui64> {
  // expected-error@below {{failed to legalize operation 'nv_tensor_ir.pow'}}
  %r = pow %a, %b : (tensor<2xui64>, tensor<2xui64>) -> tensor<2xui64>
  results %r : tensor<2xui64>
}

// -----

// The conversion lowers add, mul, max, and min reductions; tir-expand-ops
// rewrites the other built-in modes into these.
nv_tensor_ir.graph @unexpanded_avg(%a: tensor<4xf32>) -> tensor<1xf32> {
  // expected-error@below {{failed to legalize operation 'nv_tensor_ir.reduce'}}
  %r = reduce(%a)<dimensions = [0], reduction_mode = <avg>> : tensor<4xf32> -> tensor<1xf32>
  results %r : tensor<1xf32>
}

// -----

nv_tensor_ir.graph @broadcastMissingDynamicSizes(
  %input: tensor<1xf32>
) -> (tensor<?xf32>) {
  // expected-error @below {{requires one dynamic_dims operand for every dynamic result dimension, but got 0 operand(s) for 1 dynamic dimension(s)}}
  %result = broadcast %input : tensor<1xf32> -> tensor<?xf32>
  results %result : tensor<?xf32>
}


// -----

nv_tensor_ir.graph @splatMissingDynamicSizes(%input: tensor<1xf32>, %scalar: f32) -> tensor<?xf32> {
  // expected-error @below {{requires one dynamic_dims operand for every dynamic result dimension, but got 0 operand(s) for 1 dynamic dimension(s)}}
  %result = splat %scalar : tensor<?xf32>
  results %result : tensor<?xf32>
}

// -----

nv_tensor_ir.graph @reshapeMissingDynamicSizes(%input: tensor<1xf32>, %scalar: f32) -> tensor<?xf32> {
  // expected-error @below {{requires one dynamic_dims operand for every dynamic result dimension, but got 0 operand(s) for 1 dynamic dimension(s)}}
  %result = reshape %input : tensor<1xf32> -> tensor<?xf32>
  results %result : tensor<?xf32>
}

// -----

nv_tensor_ir.graph @iotaMissingDynamicSizes(%input: tensor<1xf32>, %scalar: f32) -> tensor<?xf32> {
  // expected-error @below {{requires one dynamic_dims operand for every dynamic result dimension, but got 0 operand(s) for 1 dynamic dimension(s)}}
  %result = iota dimension = 0 : tensor<?xf32>
  results %result : tensor<?xf32>
}

// -----

nv_tensor_ir.graph @unexpandedComposite(%input: tensor<2xf32>) -> tensor<2xf32> {
  // expected-error @below {{failed to legalize operation 'nv_tensor_ir.sigmoid_fwd' that was explicitly marked illegal}}
  %result = sigmoid_fwd %input : tensor<2xf32>
  results %result : tensor<2xf32>
}

// -----

nv_tensor_ir.graph @unexpandedBackwardActivation(%x: tensor<2xf32>, %g: tensor<2xf32>) -> tensor<2xf32> {
  // expected-error @below {{failed to legalize operation 'nv_tensor_ir.relu_bwd' that was explicitly marked illegal}}
  %result = relu_bwd %x, %g : tensor<2xf32>
  results %result : tensor<2xf32>
}

// -----

nv_tensor_ir.graph @unpromotedReduction(%input: tensor<4xf16>) -> tensor<1xf16> {
  // expected-error @below {{failed to legalize operation 'nv_tensor_ir.reduce' that was explicitly marked illegal}}
  %result = reduce(%input)<dimensions = [0], reduction_mode = <add>> : tensor<4xf16> -> tensor<1xf16>
  results %result : tensor<1xf16>
}

// -----

// Rollback leaves the IR intact when a scan_slice body contains an illegal op.
nv_tensor_ir.graph @unexpandedOpInScanSlice(%initial: tensor<4xf32>, %values: tensor<3x4xf32>) -> tensor<4xf32> {
  %final = scan_slice(%initial, %values) <scan_dimensions = [0], output_dimensions = []>
      : (tensor<4xf32>, tensor<3x4xf32>) {
    ^bb0(%carry: tensor<4xf32>, %value: tensor<4xf32>):
      %sum = add %carry, %value : tensor<4xf32>
      // expected-error @below {{failed to legalize operation 'nv_tensor_ir.sigmoid_fwd' that was explicitly marked illegal}}
      %next = sigmoid_fwd %sum : tensor<4xf32>
      yield %next : tensor<4xf32>
  }
  results %final : tensor<4xf32>
}
