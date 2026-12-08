// RUN: tensor_ir-opt %s \
// RUN:   --pass-pipeline='builtin.module(nv_tensor_ir.graph(tir-decompose-reshape,materialize-default-strides),tir-bufferize,test-layout-normalization)' \
// RUN:   --split-input-file --verify-diagnostics -o /dev/null

// Two individually valid scans are unsupported in one layout-propagated graph.
// expected-error@below {{layout propagation supports at most one top-level scan_slice}}
nv_tensor_ir.graph @two_scans(%initial: tensor<8xf32>,
    %values: tensor<5x8xf32>) -> (tensor<8xf32>, tensor<5x8xf32>) {
  %final, %history = scan_slice(%initial, %values) <scan_dimensions = [0], output_dimensions = [0]>
      : (tensor<8xf32>, tensor<5x8xf32>) {
    ^bb0(%carry: tensor<8xf32>, %value: tensor<8xf32>):
      %next = add %carry, %value : tensor<8xf32>
      yield %next, %next : tensor<8xf32>, tensor<8xf32>
  }
    %other = scan_slice(%final, %values) <scan_dimensions = [0], output_dimensions = []>
      : (tensor<8xf32>, tensor<5x8xf32>) {
    ^bb0(%carry: tensor<8xf32>, %value: tensor<8xf32>):
      yield %carry : tensor<8xf32>
  }
  results %other, %history : tensor<8xf32>, tensor<5x8xf32>
}

// -----

// Streaming results carry no normalized layout, so a program whose results are
// all streaming has nothing to print.
// expected-error@below {{every result is streamed out of a scan_slice}}
nv_tensor_ir.graph @history_only(%initial: tensor<8xf32>,
    %values: tensor<5x8xf32>) -> tensor<5x8xf32> {
  %final, %history = scan_slice(%initial, %values) <scan_dimensions = [0], output_dimensions = [0]>
      : (tensor<8xf32>, tensor<5x8xf32>) {
    ^bb0(%carry: tensor<8xf32>, %value: tensor<8xf32>):
      %next = add %carry, %value : tensor<8xf32>
      yield %next, %next : tensor<8xf32>, tensor<8xf32>
  }
  results %history : tensor<5x8xf32>
}

// -----

// A scan_slice carry keeps its shape, so a reshape that splits a parallel loop
// of a reduction over the carry cannot give each part an operand dimension.
nv_tensor_ir.graph @split_reduction_of_carry(%initial: tensor<6x4xf32>,
    %values: tensor<8x6x4xf32>) -> tensor<2x3xf32> {
  %final = scan_slice(%initial, %values) <scan_dimensions = [0], output_dimensions = []>
      : (tensor<6x4xf32>, tensor<8x6x4xf32>) {
    ^bb0(%carry: tensor<6x4xf32>, %value: tensor<6x4xf32>):
      %next = add %carry, %value : tensor<6x4xf32>
      yield %next : tensor<6x4xf32>
  }
  %sum = reduce(%final)<dimensions = [1], reduction_mode = <add>> : tensor<6x4xf32> -> tensor<6xf32>
  // expected-error@below {{reshape is not a re-indexing of the operand layout}}
  %split = reshape %sum : tensor<6xf32> -> tensor<2x3xf32>
  results %split : tensor<2x3xf32>
}
