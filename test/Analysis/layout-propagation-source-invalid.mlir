// RUN: tensor_ir-opt %s --layout-propagation-pipeline --split-input-file --verify-diagnostics -o /dev/null

// The source attribute already rejects this layout. Diagnose it before
// normalization tries to convert a dynamic extent to an integer.
// expected-error@below {{layout propagation failed}}
nv_tensor_ir.graph @dynamic_matmul(%a: tensor<?x32xf32>,
    %b: tensor<32x16xf32>) -> tensor<?x16xf32> {
  // expected-error@+2 {{cannot infer matmul layout: Matmul view must have static shape and stride}}
  // expected-error@below {{failed to compute layout}}
  %m = matmul(%a, %b) : (tensor<?x32xf32>, tensor<32x16xf32>) -> tensor<?x16xf32>
  results %m : tensor<?x16xf32>
}

// -----

// expected-error@below {{layout propagation failed}}
nv_tensor_ir.graph @dynamic_contracting_dimension(%a: tensor<8x?xf32>) -> tensor<8x1xf32> {
  // expected-error@+2 {{cannot infer reduction layout:}}
  // expected-error@below {{failed to compute layout}}
  %r = reduce(%a) <dimensions = [1], reduction_mode = <add>> : tensor<8x?xf32> -> tensor<8x1xf32>
  results %r : tensor<8x1xf32>
}

// -----

// The single-output user-defined reduction reaches the same layout inference.
// expected-error@below {{layout propagation failed}}
nv_tensor_ir.graph @dynamic_user_reduction(%a: tensor<8x?xf32>) -> tensor<8x1xf32> {
  // expected-error@+2 {{cannot infer reduction layout:}}
  // expected-error@below {{failed to compute layout}}
  %r = reduce_ud(%a) <dimensions = [1], identity = [0.0 : f32]>
      (%lhs: f32, %rhs: f32) {
    %sum = arith.addf %lhs, %rhs : f32
    nv_tensor_ir.yield %sum : f32
  } : tensor<8x?xf32> -> tensor<8x1xf32>
  results %r : tensor<8x1xf32>
}
