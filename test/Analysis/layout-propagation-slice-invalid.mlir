// RUN: tensor_ir-opt -tir-decompose-reshape -materialize-default-strides -tir-bufferize -test-layout-propagation -split-input-file --verify-diagnostics %s -o /dev/null

// A slice of a reduction result is rejected when the sliced dimension
// enumerates more than one loop: after the reshape, the one dimension spans
// both parallel loops.
nv_tensor_ir.graph @slice_reduce_merged_dim(%in: tensor<4x8x16xf32>) -> (tensor<2x8xf32>) {
    %r = reduce(%in)<dimensions = [2], reduction_mode = <add>> : tensor<4x8x16xf32> -> tensor<4x8xf32>
    %s = reshape %r : tensor<4x8xf32> -> tensor<32xf32>
    // expected-error@below {{slice pattern is not representable as a strided view}}
    %t = slice %s starts = [0] limits = [16] strides = [1] : tensor<32xf32> -> tensor<16xf32>
    %out = reshape %t : tensor<16xf32> -> tensor<2x8xf32>
    results %out : tensor<2x8xf32>
}

// -----

// A dynamic start computed from the graph arguments that folds to a constant
// is the static window [start, start + limit), which here leaves the tensor.
nv_tensor_ir.graph @slice_computed_start_out_of_bounds(%in: tensor<8x16xf32>) -> (tensor<4x16xf32>) {
    %i = dim %in dimension = 0 : tensor<8x16xf32>
    // expected-error@below {{slice pattern is not representable as a strided view}}
    %s = slice %in starts = [%i, 0] limits = [4, 16] strides = [1, 1] : tensor<8x16xf32> -> tensor<4x16xf32>
    results %s : tensor<4x16xf32>
}

// -----

// A dynamic start cannot slice the result of a reduction: the sliced
// dimension must enumerate a loop of a constant extent.
nv_tensor_ir.graph @slice_dynamic_start_reduction(%in: tensor<4x8x16xf32>, %i: index) -> (tensor<16xf32>) {
    %r = reduce(%in)<dimensions = [2], reduction_mode = <add>> : tensor<4x8x16xf32> -> tensor<4x8xf32>
    %s = reshape %r : tensor<4x8xf32> -> tensor<32xf32>
    // expected-error@below {{slice pattern is not representable as a strided view}}
    %t = slice %s starts = [%i] limits = [16] strides = [1] : tensor<32xf32> -> tensor<16xf32>
    results %t : tensor<16xf32>
}

// -----

// A dynamic start needs an ungrouped dimension; this dimension has two leaves
// because the strided input rows are merged by the reshape.
nv_tensor_ir.graph @slice_dynamic_start_fragmented(%in: tensor<8x16xf32>, %i: index) -> (tensor<8xf32>) {
    %a = slice %in starts = [0, 0] limits = [4, 4] strides = [1, 1] : tensor<8x16xf32> -> tensor<4x4xf32>
    %r = reshape %a : tensor<4x4xf32> -> tensor<16xf32>
    // expected-error@below {{slice pattern is not representable as a strided view}}
    %t = slice %r starts = [%i] limits = [8] strides = [1] : tensor<16xf32> -> tensor<8xf32>
    results %t : tensor<8xf32>
}

// -----

// Flattening this transpose groups a static axis with a runtime-length axis.
// Even a constant slice start needs the runtime extent to recover coordinates;
// report the unsupported view instead of guessing the source offset.
nv_tensor_ir.graph @slice_grouped_dynamic_extent(%input: tensor<?x4xf32>) -> tensor<4xf32> {
  %rows = dim %input dimension = 0 : tensor<?x4xf32>
  %four = arith.constant 4 : index
  %size = arith.muli %rows, %four : index
  %transposed = transpose %input permutation = [1, 0] : tensor<?x4xf32> -> tensor<4x?xf32>
  %flattened = reshape %transposed dynamic_dims(%size) : tensor<4x?xf32> -> tensor<?xf32>
  // expected-error@below {{slice pattern is not representable as a strided view}}
  %window = slice %flattened starts = [1] limits = [5] strides = [1] : tensor<?xf32> -> tensor<4xf32>
  results %window : tensor<4xf32>
}
