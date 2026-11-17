// RUN: tensor_ir-opt %s -o /dev/null
// RUN: split-file %s %t
// RUN: tensor_ir-opt %t/iota.mlir --layout-propagation-pipeline --verify-diagnostics -o /dev/null
// RUN: tensor_ir-opt %t/reshape.mlir --layout-propagation-pipeline --verify-diagnostics -o /dev/null
// RUN: tensor_ir-opt %t/concat.mlir --layout-propagation-pipeline --verify-diagnostics -o /dev/null
// RUN: tensor_ir-opt %t/composite.mlir --materialize-default-strides --test-layout-propagation --verify-diagnostics -o /dev/null
// RUN: tensor_ir-opt %t/valid-iota.mlir --layout-propagation-pipeline=tile-size=16,16 --verify-diagnostics -o /dev/null
// RUN: tensor_ir-opt %t/valid-reshape.mlir --layout-propagation-pipeline=tile-size=64 --verify-diagnostics -o /dev/null

//--- iota.mlir

// Dynamic iota along its active axis needs a mapping this source cannot supply.
// expected-error@below {{layout propagation failed}}
nv_tensor_ir.graph @dynamic_iota(%n: index) -> tensor<?xsi32> {
  // expected-error@below {{cannot infer iota layout: Layout has 1 dynamic size(s) but 0 dynamic offset(s) provided}}
  %r = iota dimension = 0 dynamic_dims(%n) : tensor<?xsi32>
  results %r : tensor<?xsi32>
}

//--- reshape.mlir

// Composition removes the unit axis's dynamic stride, making its mapping stale.
// Failed speculative reshapes remain silent; the operation reports the failure.
// expected-error@below {{layout propagation failed}}
nv_tensor_ir.graph @dynamic_reshape(%a: tensor<1x?xf32>) -> tensor<?xf32> {
  %n = dim %a dimension = 1 : tensor<1x?xf32>
  // expected-error@below {{failed to compute layout}}
  %r = reshape %a dynamic_dims(%n) : tensor<1x?xf32> -> tensor<?xf32>
  results %r : tensor<?xf32>
}

//--- concat.mlir

// expected-error@below {{layout propagation failed}}
nv_tensor_ir.graph @dynamic_concat(%a: tensor<?x8xf32>,
    %b: tensor<4x8xf32>) -> tensor<?x8xf32> {
  // expected-error@+2 {{cannot infer concat layout: Dynamic shapes for concatenation are not supported}}
  // expected-error@below {{failed to compute layout}}
  %r = concatenate %a, %b dimension = 0 : (tensor<?x8xf32>, tensor<4x8xf32>) -> tensor<?x8xf32>
  results %r : tensor<?x8xf32>
}

//--- composite.mlir

// Op shape compatibility does not imply identical source shapes. Exercise the
// producer directly, before the full pipeline rejects dynamic multiple results.
// expected-error@below {{layout propagation failed}}
nv_tensor_ir.graph @mixed_reduction(%a: tensor<?x16xf32>,
    %b: tensor<4x16xf32>) -> (tensor<4x1xf32>, tensor<4x1xf32>) {
  // expected-error@+2 {{cannot infer reduction layout: Underlying sources must have the same shape}}
  // expected-error@below {{failed to compute layout}}
  %r:2 = reduce_ud(%a, %b) <dimensions = [1], identity = [0.0 : f32, 0.0 : f32]>
      (%lhs0: f32, %lhs1: f32, %rhs0: f32, %rhs1: f32) {
    %s0 = arith.addf %lhs0, %rhs0 : f32
    %s1 = arith.addf %lhs1, %rhs1 : f32
    nv_tensor_ir.yield %s0, %s1 : f32, f32
  } : tensor<?x16xf32>, tensor<4x16xf32> -> tensor<4x1xf32>, tensor<4x1xf32>
  results %r#0, %r#1 : tensor<4x1xf32>, tensor<4x1xf32>
}

//--- valid-iota.mlir

// A dynamic broadcast axis has stride zero and needs no source mapping.
nv_tensor_ir.graph @valid_dynamic_iota(%a: tensor<?x16xf32>) -> tensor<?x16xf32> {
  %n = dim %a dimension = 0 : tensor<?x16xf32>
  %i = iota dimension = 1 dynamic_dims(%n) : tensor<?x16xf32>
  %r = add %a, %i : tensor<?x16xf32>
  results %r : tensor<?x16xf32>
}

//--- valid-reshape.mlir

// The same logical reshape is supported when its physical strides are static.
nv_tensor_ir.graph @valid_dynamic_reshape(
    %a: tensor<1x?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 1]>}) -> tensor<?xf32> {
  %n = dim %a dimension = 1 : tensor<1x?xf32>
  %r = reshape %a dynamic_dims(%n) : tensor<1x?xf32> -> tensor<?xf32>
  results %r : tensor<?xf32>
}
