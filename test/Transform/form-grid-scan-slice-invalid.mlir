// RUN: tensor_ir-opt %s \
// RUN:   --pass-pipeline='builtin.module(nv_tensor_ir.graph(tir-decompose-reshape,materialize-default-strides),tir-bufferize,func.func(tir-normalize,tile-selection,tir-form-grid))' \
// RUN:   --split-input-file --verify-diagnostics

// Broadcast the reduction back to the carry shape so TileSelection does not
// reject a projected result first. The reduction reads full rows of the carry,
// which a partial tile does not carry.
nv_tensor_ir.graph @partial_reduction_tile(%initial: tensor<2x8xf32>, %values: tensor<5x2x8xf32>)
    -> (tensor<2x8xf32>, tensor<5x2x8xf32>)
    attributes {tile_size = array<i32: 1, 4>} {
  // expected-error@below {{body reads the carry outside the tile that the grid tile carries}}
  %final, %history = scan_slice(%initial, %values) <scan_dimensions = [0], output_dimensions = [0]>
      : (tensor<2x8xf32>, tensor<5x2x8xf32>) {
    ^bb0(%carry: tensor<2x8xf32>, %value: tensor<2x8xf32>):
      %next = add %carry, %value : tensor<2x8xf32>
      %reduced = reduce(%next) <dimensions = [1], reduction_mode = <add>> : tensor<2x8xf32> -> tensor<2x1xf32>
      %step = broadcast %reduced : tensor<2x1xf32> -> tensor<2x8xf32>
      yield %next, %step : tensor<2x8xf32>, tensor<2x8xf32>
  }
  results %final, %history : tensor<2x8xf32>, tensor<5x2x8xf32>
}

// -----

nv_tensor_ir.graph @strided_history(%initial: tensor<2x8xf32>, %values: tensor<5x2x8xf32>)
    -> (tensor<2x8xf32>, tensor<5x2x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [64, 32, 2]>})
    attributes {tile_size = array<i32: 1, 8>} {
  // expected-error@below {{scan_slice side outputs require contiguous strides}}
  %final, %history = scan_slice(%initial, %values) <scan_dimensions = [0], output_dimensions = [0]>
      : (tensor<2x8xf32>, tensor<5x2x8xf32>) {
    ^bb0(%carry: tensor<2x8xf32>, %value: tensor<2x8xf32>):
      %next = add %carry, %value : tensor<2x8xf32>
      %step = neg %next : tensor<2x8xf32>
      yield %next, %step : tensor<2x8xf32>, tensor<2x8xf32>
  }
  results %final, %history : tensor<2x8xf32>, tensor<5x2x8xf32>
}

// -----

// Equal element counts do not make a reshape compatible with the carry tile.
nv_tensor_ir.graph @nonunit_reshape(%initial: tensor<2x8xf32>, %values: tensor<5x2x8xf32>)
    -> tensor<2x8xf32> attributes {tile_size = array<i32: 1, 8>} {
  %final = scan_slice(%initial, %values) <scan_dimensions = [0], output_dimensions = []>
      : (tensor<2x8xf32>, tensor<5x2x8xf32>) {
    ^bb0(%carry: tensor<2x8xf32>, %value: tensor<2x8xf32>):
      // expected-error@below {{does not read tiles of its operands}}
      %pairs = reshape %value : tensor<2x8xf32> -> tensor<8x2xf32>
      %sums = reduce(%pairs) <dimensions = [1], reduction_mode = <add>>
          : tensor<8x2xf32> -> tensor<8x1xf32>
      %row = reshape %sums : tensor<8x1xf32> -> tensor<1x8xf32>
      %wide = broadcast %row : tensor<1x8xf32> -> tensor<2x8xf32>
      %next = add %carry, %wide : tensor<2x8xf32>
      yield %next : tensor<2x8xf32>
  }
  results %final : tensor<2x8xf32>
}

// -----

// The reduction must cover the full logical dimension after unit-axis insertion.
nv_tensor_ir.graph @partial_unit_reshape_reduce(%initial: tensor<2x8xf32>, %values: tensor<5x2x8xf32>)
    -> tensor<2x8xf32> attributes {tile_size = array<i32: 1, 4>} {
  // expected-error@below {{body reads the carry outside the tile that the grid tile carries}}
  %final = scan_slice(%initial, %values) <scan_dimensions = [0], output_dimensions = []>
      : (tensor<2x8xf32>, tensor<5x2x8xf32>) {
    ^bb0(%carry: tensor<2x8xf32>, %value: tensor<2x8xf32>):
      %expanded = reshape %carry : tensor<2x8xf32> -> tensor<2x1x8xf32>
      %sum = reduce(%expanded) <dimensions = [2], reduction_mode = <add>>
          : tensor<2x1x8xf32> -> tensor<2x1x1xf32>
      %row = reshape %sum : tensor<2x1x1xf32> -> tensor<2x1xf32>
      %next = broadcast %row : tensor<2x1xf32> -> tensor<2x8xf32>
      yield %next : tensor<2x8xf32>
  }
  results %final : tensor<2x8xf32>
}

// -----

// Equal element counts do not establish a scan_slice input/carry axis mapping.
nv_tensor_ir.graph @nonunit_input_slice(%initial: tensor<2x8xf32>, %values: tensor<5x4x4xf32>)
    -> tensor<2x8xf32> attributes {tile_size = array<i32: 1, 8>} {
  // expected-error@below {{scan_slice input non-unit dimensions must match a prefix of the non-unit carry dimensions}}
  %final = scan_slice(%initial, %values) <scan_dimensions = [0], output_dimensions = []>
      : (tensor<2x8xf32>, tensor<5x4x4xf32>) {
    ^bb0(%carry: tensor<2x8xf32>, %value: tensor<4x4xf32>):
      yield %carry : tensor<2x8xf32>
  }
  results %final : tensor<2x8xf32>
}

// -----

nv_tensor_ir.graph @non_boundary_scanned_input(
    %initial: tensor<2x8xf32>, %values: tensor<5x2x8xf32>)
    -> tensor<2x8xf32> attributes {tile_size = array<i32: 1, 8>} {
  %derived = add %values, %values : tensor<5x2x8xf32>
  // expected-error@below {{scan_slice inputs must be boundary tensors}}
  %final = scan_slice(%initial, %derived) <scan_dimensions = [0], output_dimensions = []>
      : (tensor<2x8xf32>, tensor<5x2x8xf32>) {
    ^bb0(%carry: tensor<2x8xf32>, %value: tensor<2x8xf32>):
      %next = add %carry, %value : tensor<2x8xf32>
      yield %next : tensor<2x8xf32>
  }
  results %final : tensor<2x8xf32>
}

// -----

nv_tensor_ir.graph @unused_side_result(
    %initial: tensor<2x8xf32>, %values: tensor<5x2x8xf32>)
    -> tensor<2x8xf32> attributes {tile_size = array<i32: 1, 8>} {
  // expected-error@below {{scan_slice side results must have one boundary store}}
  %final, %history = scan_slice(%initial, %values)
      <scan_dimensions = [0], output_dimensions = [0]>
      : (tensor<2x8xf32>, tensor<5x2x8xf32>) {
    ^bb0(%carry: tensor<2x8xf32>, %value: tensor<2x8xf32>):
      %next = add %carry, %value : tensor<2x8xf32>
      yield %next, %next : tensor<2x8xf32>, tensor<2x8xf32>
  }
  results %final : tensor<2x8xf32>
}
