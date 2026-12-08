// RUN: tensor_ir-opt %s \
// RUN:   --pass-pipeline='builtin.module(nv_tensor_ir.graph(materialize-default-strides),tir-bufferize,test-layout-propagation)' \
// RUN:   --split-input-file -o /dev/null \
// RUN:   | FileCheck %s --check-prefix=ANNOTATE
// RUN: tensor_ir-opt %s \
// RUN:   --pass-pipeline='builtin.module(nv_tensor_ir.graph(materialize-default-strides),tir-bufferize,test-layout-normalization)' \
// RUN:   --split-input-file -o /dev/null \
// RUN:   | FileCheck %s

// Streaming outputs take no part in normalization, so only the stored result
// prints a layout and view.
// NEXT checks show that scan_slice body operations are not analyzed.
// ANNOTATE-LABEL: layout propagation for @streaming_metadata
//   ANNOTATE-NEXT: bufferization.to_tensor: tensor_source<arg0, 0, "(2,8):(8,1)">
//   ANNOTATE-NEXT: bufferization.to_tensor: tensor_source<arg1, 0, "(5,2,8):(64,16,2)">
//   ANNOTATE-NEXT: bufferization.to_tensor: tensor_source<arg2, 0, "(2,5):(5,1)">
//   ANNOTATE-NEXT: nv_tensor_ir.neg: tensor_source<arg0, 0, "(2,8):(8,1)">
//   ANNOTATE-NEXT: nv_tensor_ir.scan_slice: scan_slice_source<carry = tensor_source<arg0, 0, "(2,8):(8,1)">>
//   ANNOTATE-NEXT: nv_tensor_ir.exp: scan_slice_source<carry = tensor_source<arg0, 0, "(2,8):(8,1)">>

//    CHECK-LABEL: layout normalization for @streaming_metadata
//     CHECK: root = [[SOURCE:scan_slice_source<carry = tensor_source<arg0, 0, "\(2,8\):\(8,1\)">>]]{{$}}
//     CHECK-NEXT: result 2 layout = [[SOURCE]]
//     CHECK-NEXT: result 2 view = tensor_source<arg5, 0, "(2,8):(8,1)">

nv_tensor_ir.graph @streaming_metadata(
    %initial: tensor<2x8xf32>,
    %values: tensor<5x2x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [64, 16, 2]>},
    %scales: tensor<2x5xf32>)
    -> (tensor<2x5x8xbf16>, tensor<5x2x1xf32>, tensor<2x8xf32>)
    attributes {tile_size = array<i32: 1, 8>} {
  %initial_carry = neg %initial : tensor<2x8xf32>
  %final, %history, %totals = scan_slice(%initial_carry, %values, %scales)
      <scan_dimensions = [0, 1], output_dimensions = [1, 0], reverse = true>
      : (tensor<2x8xf32>, tensor<5x2x8xf32>, tensor<2x5xf32>) {
    ^bb0(%carry: tensor<2x8xf32>, %value: tensor<2x8xf32>, %scale: tensor<2xf32>):
      %column = reshape %scale : tensor<2xf32> -> tensor<2x1xf32>
      %wide = broadcast %column : tensor<2x1xf32> -> tensor<2x8xf32>
      %scaled = mul %value, %wide : tensor<2x8xf32>
      %next = add %carry, %scaled : tensor<2x8xf32>
      %low = convert %next : tensor<2x8xf32> -> tensor<2x8xbf16>
      %total = reduce(%next) <dimensions = [1], reduction_mode = <add>>
          : tensor<2x8xf32> -> tensor<2x1xf32>
      yield %next, %low, %total : tensor<2x8xf32>, tensor<2x8xbf16>, tensor<2x1xf32>
  }
  %out = exp %final : tensor<2x8xf32>
  results %history, %totals, %out : tensor<2x5x8xbf16>, tensor<5x2x1xf32>, tensor<2x8xf32>
}

// -----

// A composite initial carry, no history, and a shared final carry consumer.
// ANNOTATE-LABEL: layout propagation for @composite_carry
//   ANNOTATE-NEXT: bufferization.to_tensor: tensor_source<arg0, 0, "(2,8):(8,1)">
//   ANNOTATE-NEXT: bufferization.to_tensor: tensor_source<arg1, 0, "(2,8):(8,1)">
//   ANNOTATE-NEXT: bufferization.to_tensor: tensor_source<arg2, 0, "(5,2,8):(16,8,1)">
//   ANNOTATE-NEXT: nv_tensor_ir.add: composite_source<
//   ANNOTATE-NEXT: nv_tensor_ir.scan_slice: scan_slice_source<carry = composite_source<
//   ANNOTATE-NEXT: nv_tensor_ir.add: composite_source<#0, #0> where #0 = scan_slice_source<carry =

//    CHECK-LABEL: layout normalization for @composite_carry
//     CHECK: root = composite_source<#0, #0> where #0 = scan_slice_source<carry = [[CARRY:composite_source<tensor_source<arg0, 0, "\(2,8\):\(8,1\)">, tensor_source<arg1, 0, "\(2,8\):\(8,1\)">>]]>
//     CHECK-NEXT: result 0 layout = composite_source<#0, #0> where #0 = scan_slice_source<carry = [[CARRY]]>
//     CHECK-NEXT: result 0 view = tensor_source<arg3, 0, "(2,8):(8,1)">

nv_tensor_ir.graph @composite_carry(%a: tensor<2x8xf32>,
    %b: tensor<2x8xf32>, %values: tensor<5x2x8xf32>) -> tensor<2x8xf32>
    attributes {tile_size = array<i32: 1, 8>} {
  %initial = add %a, %b : tensor<2x8xf32>
  %final = scan_slice(%initial, %values) <scan_dimensions = [0], output_dimensions = []>
      : (tensor<2x8xf32>, tensor<5x2x8xf32>) {
    ^bb0(%carry: tensor<2x8xf32>, %value: tensor<2x8xf32>):
      %next = add %carry, %value : tensor<2x8xf32>
      yield %next : tensor<2x8xf32>
  }
  %out = add %final, %final : tensor<2x8xf32>
  results %out : tensor<2x8xf32>
}

// -----

// Normalization keeps the unit axis of the carry, which the region lowers in
// its logical coordinates.
// CHECK-LABEL: layout normalization for @unit_carry_axis
//  CHECK-NEXT: iteration_space = (1, 2, 4)
//  CHECK-NEXT: root = scan_slice_source<carry = tensor_source<arg0, 0, "(1,2,4):(0,4,1)">>
nv_tensor_ir.graph @unit_carry_axis(%initial: tensor<1x2x4xf32>, %values: tensor<2x8x4xf32>)
    -> tensor<1x2x4xf32> {
  %final = scan_slice(%initial, %values) <scan_dimensions = [1], output_dimensions = []>
      : (tensor<1x2x4xf32>, tensor<2x8x4xf32>) {
    ^bb0(%carry: tensor<1x2x4xf32>, %value: tensor<2x4xf32>):
      %row = reshape %value : tensor<2x4xf32> -> tensor<1x2x4xf32>
      %next = add %carry, %row : tensor<1x2x4xf32>
      yield %next : tensor<1x2x4xf32>
  }
  results %final : tensor<1x2x4xf32>
}

// -----

// A reduction over the carry drops its unit axis: the scan_slice source takes
// the shape without it, and the result enumerates no loop.
// CHECK-LABEL: layout normalization for @reduce_unit_carry_axis
//  CHECK-NEXT: iteration_space = (1)
//  CHECK-NEXT: root = domain_source<loops = [r0 = 8], result = (1), scan_slice_source<carry = tensor_source<arg0, 0, "(1,8):(0,1)">, shape = (8)>[r0]>
nv_tensor_ir.graph @reduce_unit_carry_axis(%initial: tensor<1x8xf32>,
    %values: tensor<5x1x8xf32>) -> tensor<1xf32> {
  %final = scan_slice(%initial, %values) <scan_dimensions = [0], output_dimensions = []>
      : (tensor<1x8xf32>, tensor<5x1x8xf32>) {
    ^bb0(%carry: tensor<1x8xf32>, %value: tensor<1x8xf32>):
      %next = add %carry, %value : tensor<1x8xf32>
      yield %next : tensor<1x8xf32>
  }
  %sum = reduce(%final)<dimensions = [1], reduction_mode = <add>> : tensor<1x8xf32> -> tensor<1xf32>
  results %sum : tensor<1xf32>
}

// -----

// A concatenation of the final carry splits at its seam: the scan_slice forms
// the first piece in the logical shape of the carry, the other operand the
// second.
// CHECK-LABEL: layout normalization for @concat_unit_carry_axis
//  CHECK-NEXT: piece 0
//  CHECK-NEXT: iteration_space = (1, 2, 4)
//  CHECK-NEXT: root = segmented_source<dim = 0, scan_slice_source<carry = tensor_source<arg0, 0, "(1,2,4):(0,4,1)">>>
//       CHECK: piece 1
//  CHECK-NEXT: iteration_space = (2, 4)
//  CHECK-NEXT: root = segmented_source<dim = 0, tensor_source<arg2, 0, "(2,4):(4,1)">, [1]>
nv_tensor_ir.graph @concat_unit_carry_axis(%initial: tensor<1x2x4xf32>,
    %values: tensor<2x8x4xf32>, %other: tensor<1x2x4xf32>) -> tensor<1x2x8xf32> {
  %final = scan_slice(%initial, %values) <scan_dimensions = [1], output_dimensions = []>
      : (tensor<1x2x4xf32>, tensor<2x8x4xf32>) {
    ^bb0(%carry: tensor<1x2x4xf32>, %value: tensor<2x4xf32>):
      %row = reshape %value : tensor<2x4xf32> -> tensor<1x2x4xf32>
      %next = add %carry, %row : tensor<1x2x4xf32>
      yield %next : tensor<1x2x4xf32>
  }
  %out = concatenate %final, %other dimension = 2
      : (tensor<1x2x4xf32>, tensor<1x2x4xf32>) -> tensor<1x2x8xf32>
  results %out : tensor<1x2x8xf32>
}
