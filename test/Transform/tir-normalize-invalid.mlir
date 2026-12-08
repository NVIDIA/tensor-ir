// RUN: tensor_ir-opt %s -tir-bufferize -tir-normalize -split-input-file \
// RUN:   -verify-diagnostics

nv_tensor_ir.graph @shape_extent_count(%a: tensor<?x4xf32>) -> tensor<?x4xf32> {
  // expected-error @below {{expected 2 extent(s), but got 1}}
  assume_shape %a, [4] : tensor<?x4xf32>
  %out = abs %a : tensor<?x4xf32>
  results %out : tensor<?x4xf32>
}

// -----

nv_tensor_ir.graph @shape_static_extent(%a: tensor<?x4xf32>) -> tensor<?x4xf32> {
  // expected-error @below {{extent #1 is 8 but the tensor type requires 4}}
  assume_shape %a, [4, 8] : tensor<?x4xf32>
  %out = abs %a : tensor<?x4xf32>
  results %out : tensor<?x4xf32>
}

// -----

nv_tensor_ir.graph @contradictory_shape_assumptions(%a: tensor<?x4xf32>) -> tensor<?x4xf32> {
  assume_shape %a, [4, 4] : tensor<?x4xf32>
  // expected-error @below {{dimension 0 contradicts the inferred extent}}
  assume_shape %a, [8, 4] : tensor<?x4xf32>
  %out = abs %a : tensor<?x4xf32>
  results %out : tensor<?x4xf32>
}

// -----

// Flattening column-major memory cannot preserve a dense result layout.
nv_tensor_ir.graph @reshape_of_column_major_argument(
    %a: tensor<2x3x1xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2, 6]>})
    -> (tensor<3x2xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [2, 1]>}) {
  %x = abs %a : tensor<2x3x1xf32>
  // expected-error @below {{reshape is not a re-indexing of the operand layout}}
  %out = reshape %x : tensor<2x3x1xf32> -> tensor<3x2xf32>
  results %out : tensor<3x2xf32>
}

// -----

nv_tensor_ir.graph @graph_5qAnzNy2GIWrf9ck(
    %in: tensor<64x23x6x35xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [4830, 210, 35, 1], alignment = 16>},
    %in_0: tensor<805x128x3xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [384, 3, 1], alignment = 16>},
    %in_1: tensor<805x128x3xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [384, 3, 1], alignment = 16>},
    %in_2: tensor<805x384x3xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1152, 1, 384], alignment = 16>})
    -> (tensor<133x140x2xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [280, 2, 1], alignment = 16>}) {
  %0 = reshape %in : tensor<64x23x6x35xf32> -> tensor<128x805x3xf32>
  %1 = transpose %0 permutation = [1, 0, 2] : tensor<128x805x3xf32> -> tensor<805x128x3xf32>

  %2 = concatenate %1, %in_0, %in_1 dimension = 1 : (tensor<805x128x3xf32>, tensor<805x128x3xf32>, tensor<805x128x3xf32>) -> tensor<805x384x3xf32>
  %3 = concatenate %2, %in_2 dimension = 2 : (tensor<805x384x3xf32>, tensor<805x384x3xf32>) -> tensor<805x384x6xf32>
  %4 = slice %3 starts = [527, 144, 4] limits = [660, 284, 6] strides = [1, 1, 1] : tensor<805x384x6xf32> -> tensor<133x140x2xf32>
  %add = add %4, %4 : tensor<133x140x2xf32>
  results %add : tensor<133x140x2xf32>
}

// -----

nv_tensor_ir.graph @graph_HWT62KeAFqvzm9Qs(
    %in: tensor<73x5xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [5, 1], alignment = 16>},
    %in_0: tensor<73x5xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 73], alignment = 16>},
    %in_1: tensor<73x5xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 73], alignment = 16>})
    -> (tensor<7x2xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [2, 1], alignment = 16>}) {

  %0 = concatenate %in, %in_0, %in_1 dimension = 1 : (tensor<73x5xf32>, tensor<73x5xf32>, tensor<73x5xf32>) -> tensor<73x15xf32>
  %1 = reshape %0 : tensor<73x15xf32> -> tensor<73x15xf32>
  %2 = transpose %1 permutation = [1, 0] : tensor<73x15xf32> -> tensor<15x73xf32>
  %3 = slice %2 starts = [12, 51] limits = [14, 58] strides = [1, 1] : tensor<15x73xf32> -> tensor<2x7xf32>
  %4 = transpose %3 permutation = [1, 0] : tensor<2x7xf32> -> tensor<7x2xf32>
  %add = add %4, %4 : tensor<7x2xf32>
  results %add : tensor<7x2xf32>
}

// -----

nv_tensor_ir.graph @graph_8KLUTIlHSbzdOYfE(
    %in: tensor<64x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 64], alignment = 16>},
    %in_0: tensor<2x6xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [6, 1], alignment = 16>})
    -> (tensor<2x12xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2], alignment = 16>}) {
  %0 = slice %in starts = [25, 5] limits = [31, 7] strides = [1, 1] : tensor<64x8xf32> -> tensor<6x2xf32>
  %1 = transpose %0 permutation = [1, 0] : tensor<6x2xf32> -> tensor<2x6xf32>

  %2 = concatenate %1, %in_0 dimension = 1 : (tensor<2x6xf32>, tensor<2x6xf32>) -> tensor<2x12xf32>
  %add = add %2, %2 : tensor<2x12xf32>
  results %add : tensor<2x12xf32>
}

// -----

// Boundary buffers never alias themselves; broadcast destinations are not
// representable.
func.func @zero_stride_destination(%input: memref<4x8xf32>,
    %output: memref<4x8xf32, strided<[0, 1]>>) attributes {
  nv_tensor_ir.bufferized_program
} {
  %value = bufferization.to_tensor %input restrict
      : memref<4x8xf32> to tensor<4x8xf32>
  // expected-error @below {{bufferized TensorIR boundary must have nonzero strides along non-unit dimensions, but got 'memref<4x8xf32, strided<[0, 1]>>'}}
  bufferization.materialize_in_destination %value in restrict writable %output
      : (tensor<4x8xf32>, memref<4x8xf32, strided<[0, 1]>>) -> ()
  return
}

// -----

// Only a non-streaming result that depends on the scan_slice places the scan
// in the computation; here every result is streaming.
nv_tensor_ir.graph @history_only(%initial: tensor<8xf32>,
    %values: tensor<5x8xf32>) -> tensor<5x8xf32> {
  // expected-error @below {{streaming scan_slice result requires a non-streaming result in its computation that depends on the scan_slice}}
  %final, %history = scan_slice(%initial, %values) <scan_dimensions = [0], output_dimensions = [0]>
      : (tensor<8xf32>, tensor<5x8xf32>) {
    ^bb0(%carry: tensor<8xf32>, %value: tensor<8xf32>):
      %next = add %carry, %value : tensor<8xf32>
      yield %next, %next : tensor<8xf32>, tensor<8xf32>
  }
  results %history : tensor<5x8xf32>
}

// -----

// The ordinary result does not depend on the scan_slice, so nothing places the
// scan in the computation of its history.
nv_tensor_ir.graph @unrelated_result(%initial: tensor<8xf32>,
    %values: tensor<5x8xf32>) -> (tensor<8xf32>, tensor<5x8xf32>) {
  // expected-error @below {{streaming scan_slice result requires a non-streaming result in its computation that depends on the scan_slice}}
  %final, %history = scan_slice(%initial, %values) <scan_dimensions = [0], output_dimensions = [0]>
      : (tensor<8xf32>, tensor<5x8xf32>) {
    ^bb0(%carry: tensor<8xf32>, %value: tensor<8xf32>):
      %next = add %carry, %value : tensor<8xf32>
      yield %next, %next : tensor<8xf32>, tensor<8xf32>
  }
  results %initial, %history : tensor<8xf32>, tensor<5x8xf32>
}

// -----

// The scan carry reads the reduction result as one dimension of 32 elements,
// which enumerates two loops because the strides of %x do not merge its
// dimensions of 8 and 4.
nv_tensor_ir.graph @carry_of_merged_reduction(
    %x: tensor<8x4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [256, 16, 1]>},
    %values: tensor<5x32xf32>) -> tensor<32xf32> {
  // expected-error @below {{cannot materialize a result dimension of several loops}}
  %r = reduce(%x)<dimensions = [2], reduction_mode = <add>> : tensor<8x4x16xf32> -> tensor<8x4xf32>
  %flat = reshape %r : tensor<8x4xf32> -> tensor<32xf32>
  %final = scan_slice(%flat, %values) <scan_dimensions = [0], output_dimensions = []>
      : (tensor<32xf32>, tensor<5x32xf32>) {
    ^bb0(%carry: tensor<32xf32>, %value: tensor<32xf32>):
      %next = add %carry, %value : tensor<32xf32>
      yield %next : tensor<32xf32>
  }
  results %final : tensor<32xf32>
}

// -----

nv_tensor_ir.graph @reduce_ud_along_concatenation(%x: tensor<8x16xf32>, %y: tensor<8x16xf32>)
    -> tensor<8xf32> {
  %j = concatenate %x, %y dimension = 1 : (tensor<8x16xf32>, tensor<8x16xf32>) -> tensor<8x32xf32>
  // expected-error @below {{a user-defined reduction along a concatenated dimension is not normalizable}}
  %m = reduce_ud(%j) <dimensions = [1], identity = [0.0 : f32]>
      (%l: f32, %r: f32) {
    %a = arith.addf %l, %r : f32
    nv_tensor_ir.yield %a : f32
  } : tensor<8x32xf32> -> tensor<8xf32>
  results %m : tensor<8xf32>
}
