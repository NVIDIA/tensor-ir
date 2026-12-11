// RUN: tensor_ir-opt -tir-decompose-reshape -materialize-default-strides -tir-bufferize -test-layout-propagation -split-input-file %s -o /dev/null | FileCheck %s

// Tests for the layout propagation annotation pass.

//===----------------------------------------------------------------------===//
// ReshapeOp
//===----------------------------------------------------------------------===//

// Join dimensions: (4,16) -> (64) = (64):(1)
// CHECK-LABEL: @reshape_join_dims
// CHECK: tensor.collapse_shape: tensor_source<arg0, 0, "(64):(1)">
nv_tensor_ir.graph @reshape_join_dims(%in: tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) -> (tensor<64xf32>) {
    %transposed = transpose %in permutation = [1, 0] : tensor<4x16xf32> -> tensor<16x4xf32>
    %out = reshape %transposed : tensor<16x4xf32> -> tensor<64xf32>
    results %out : tensor<64xf32>
}

// -----

// Split dimensions: (64) -> (8,8) = (8,8):(1,8)
// CHECK-LABEL: @reshape_split_1d_to_2d
// CHECK: nv_tensor_ir.transpose: tensor_source<arg0, 0, "(8,8):(1,8)">
nv_tensor_ir.graph @reshape_split_1d_to_2d(%in: tensor<64xf32>) -> (tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8]>}) {
    %reshaped = reshape %in : tensor<64xf32> -> tensor<8x8xf32>
    %out = transpose %reshaped permutation = [1, 0] : tensor<8x8xf32> -> tensor<8x8xf32>
    results %out : tensor<8x8xf32>
}

// -----

// Split last dimension: (4,16) -> (4,8,2) = (4,8,2):(1,4,32)
// CHECK-LABEL: @reshape_split_last_dim
// CHECK: nv_tensor_ir.transpose: tensor_source<arg0, 0, "(4,8,2):(1,4,32)">
nv_tensor_ir.graph @reshape_split_last_dim(%in: tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) -> (tensor<4x8x2xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4, 32]>}) {
    %transposed = transpose %in permutation = [1, 0] : tensor<4x16xf32> -> tensor<16x4xf32>
    %reshaped = reshape %transposed : tensor<16x4xf32> -> tensor<2x8x4xf32>
    %out = transpose %reshaped permutation = [2, 1, 0] : tensor<2x8x4xf32> -> tensor<4x8x2xf32>
    results %out : tensor<4x8x2xf32>
}

// -----

// Simple reshape: (2,3) -> (3,2) = (3,2):(1,3)
// CHECK-LABEL: @reshape_simple
// CHECK: nv_tensor_ir.transpose: tensor_source<arg0, 0, "(3,2):(1,3)">
nv_tensor_ir.graph @reshape_simple(%in: tensor<2x3xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2]>}) -> (tensor<3x2xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 3]>}) {
    %transposed = transpose %in permutation = [1, 0] : tensor<2x3xf32> -> tensor<3x2xf32>
    %reshaped = reshape %transposed : tensor<3x2xf32> -> tensor<2x3xf32>
    %out = transpose %reshaped permutation = [1, 0] : tensor<2x3xf32> -> tensor<3x2xf32>
    results %out : tensor<3x2xf32>
}

// -----

//===----------------------------------------------------------------------===//
// BroadcastOp
//===----------------------------------------------------------------------===//

// Broadcast first dimension: (1,16) -> (8,16) = (8,16):(0,1)
// CHECK-LABEL: @broadcast_first_dim
// CHECK: nv_tensor_ir.broadcast: tensor_source<arg0, 0, "(8,16):(0,1)">
nv_tensor_ir.graph @broadcast_first_dim(%in: tensor<1x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>}) -> (tensor<8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8]>}) {
    %out = broadcast %in : tensor<1x16xf32> -> tensor<8x16xf32>
    results %out : tensor<8x16xf32>
}

// -----

// Broadcast last dimension: (16,1) -> (16,8) = (16,8):(1,0)
// CHECK-LABEL: @broadcast_last_dim
// CHECK: nv_tensor_ir.broadcast: tensor_source<arg0, 0, "(16,8):(1,0)">
nv_tensor_ir.graph @broadcast_last_dim(%in: tensor<16x1xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 16]>}) -> (tensor<16x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 16]>}) {
    %out = broadcast %in : tensor<16x1xf32> -> tensor<16x8xf32>
    results %out : tensor<16x8xf32>
}

// -----

// Broadcast multiple dimensions: (1,1,16) -> (4,8,16) = (4,8,16):(0,0,1)
// CHECK-LABEL: @broadcast_multiple_dims
// CHECK: nv_tensor_ir.broadcast: tensor_source<arg0, 0, "(4,8,16):(0,0,1)">
nv_tensor_ir.graph @broadcast_multiple_dims(%in: tensor<1x1x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 16, 1]>}) -> (tensor<4x8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4, 32]>}) {
    %out = broadcast %in : tensor<1x1x16xf32> -> tensor<4x8x16xf32>
    results %out : tensor<4x8x16xf32>
}

// -----

// Broadcast middle dimension: (4,1,8) -> (4,16,8) = (4,16,8):(1,0,4)
// CHECK-LABEL: @broadcast_middle_dim
// CHECK: nv_tensor_ir.broadcast: tensor_source<arg0, 0, "(4,16,8):(1,0,4)">
nv_tensor_ir.graph @broadcast_middle_dim(%in: tensor<4x1x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 32, 4]>}) -> (tensor<4x16x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4, 64]>}) {
    %out = broadcast %in : tensor<4x1x8xf32> -> tensor<4x16x8xf32>
    results %out : tensor<4x16x8xf32>
}

// -----

// A dynamic broadcast extent is logical and does not consume a runtime value
// from the static source tensor.
// CHECK-LABEL: @broadcast_static_to_dynamic
// CHECK: nv_tensor_ir.broadcast: tensor_source<arg0, 0, "(?,32):(0,1)">
nv_tensor_ir.graph @broadcast_static_to_dynamic(
    %scale: tensor<1x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [32, 1]>},
    %rows: index
) -> tensor<?x32xf32> {
    %out = broadcast %scale dynamic_dims(%rows) : tensor<1x32xf32> -> tensor<?x32xf32>
    results %out : tensor<?x32xf32>
}

// -----

// Transpose must remap the source-backed dynamic dimension while leaving the
// logical broadcast extent unmapped.
// CHECK-LABEL: @dynamic_broadcast_then_transpose
// CHECK: nv_tensor_ir.broadcast: tensor_source<arg0, 0, "(?,?,32):(32,0,1)">
// CHECK: nv_tensor_ir.transpose: tensor_source<arg0, 0, "(?,?,32):(0,32,1)">
nv_tensor_ir.graph @dynamic_broadcast_then_transpose(
    %input: tensor<?x1x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [32, 32, 1]>},
    %columns: index
) -> tensor<?x?x32xf32> {
    %rows = dim %input dimension = 0 : tensor<?x1x32xf32>
    %broadcast = broadcast %input dynamic_dims(%rows, %columns)
        : tensor<?x1x32xf32> -> tensor<?x?x32xf32>
    %out = transpose %broadcast permutation = [1, 0, 2]
        : tensor<?x?x32xf32> -> tensor<?x?x32xf32>
    results %out : tensor<?x?x32xf32>
}

// -----

//===----------------------------------------------------------------------===//
// TransposeOp
//===----------------------------------------------------------------------===//

// 2D transpose: (4,16) -> (16,4) with permutation [1,0]
// CHECK-LABEL: @transpose_2d
// CHECK: nv_tensor_ir.transpose: tensor_source<arg0, 0, "(16,4):(4,1)">
nv_tensor_ir.graph @transpose_2d(%in: tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) -> (tensor<16x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 16]>}) {
    %out = transpose %in permutation = [1, 0] : tensor<4x16xf32> -> tensor<16x4xf32>
    results %out : tensor<16x4xf32>
}

// -----

// 3D transpose: (2,4,8) -> (8,2,4) with permutation [2,0,1]
// C++ test: TensorSource::create("(2,4,(2,8))"_lay)->transpose({2, 0, 1})
// CHECK-LABEL: @transpose_3d
// CHECK: nv_tensor_ir.transpose: tensor_source<arg0, 0, "(8,2,4):(8,1,2)">
nv_tensor_ir.graph @transpose_3d(%in: tensor<2x4x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2, 8]>}) -> (tensor<8x2x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8, 16]>}) {
    %out = transpose %in permutation = [2, 0, 1] : tensor<2x4x8xf32> -> tensor<8x2x4xf32>
    results %out : tensor<8x2x4xf32>
}

// -----

// 3D transpose reverse: (2,4,8) -> (8,4,2) with permutation [2,1,0]
// CHECK-LABEL: @transpose_3d_reverse
// CHECK: nv_tensor_ir.transpose: tensor_source<arg0, 0, "(8,4,2):(8,2,1)">
nv_tensor_ir.graph @transpose_3d_reverse(%in: tensor<2x4x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2, 8]>}) -> (tensor<8x4x2xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8, 32]>}) {
    %out = transpose %in permutation = [2, 1, 0] : tensor<2x4x8xf32> -> tensor<8x4x2xf32>
    results %out : tensor<8x4x2xf32>
}

// -----

// Identity transpose (permutation [0,1]) - layout unchanged
// CHECK-LABEL: @transpose_identity
// CHECK: nv_tensor_ir.transpose: tensor_source<arg0, 0, "(4,16):(1,4)">
nv_tensor_ir.graph @transpose_identity(%in: tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) -> (tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) {
    %out = transpose %in permutation = [0, 1] : tensor<4x16xf32> -> tensor<4x16xf32>
    results %out : tensor<4x16xf32>
}

// -----

//===----------------------------------------------------------------------===//
// SliceOp
//===----------------------------------------------------------------------===//

// Basic contiguous slice: (16) -> (4) from start
// CHECK-LABEL: @slice_contiguous
// CHECK: nv_tensor_ir.slice: tensor_source<arg0, 0, "(4):(1)">
nv_tensor_ir.graph @slice_contiguous(%in: tensor<16xf32>) -> (tensor<4xf32>) {
    %out = slice %in starts = [0] limits = [4] strides = [1] : tensor<16xf32> -> tensor<4xf32>
    results %out : tensor<4xf32>
}

// -----

// Slice with offset and stride: (16) -> (3) starting at 4, stride 2
// CHECK-LABEL: @slice_offset_and_stride
// CHECK: nv_tensor_ir.slice: tensor_source<arg0, 4, "(3):(2)">
nv_tensor_ir.graph @slice_offset_and_stride(%in: tensor<16xf32>) -> (tensor<3xf32>) {
    %out = slice %in starts = [4] limits = [10] strides = [2] : tensor<16xf32> -> tensor<3xf32>
    results %out : tensor<3xf32>
}

// -----

// Multi-dimensional slice with offset
// CHECK-LABEL: @slice_multidim_offset
// CHECK: nv_tensor_ir.slice: tensor_source<arg0, 33, "(4,5):(2,16)">
nv_tensor_ir.graph @slice_multidim_offset(%in: tensor<16x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 16]>}) -> (tensor<4x5xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) {
    %out = slice %in starts = [1, 2] limits = [9, 7] strides = [2, 1] : tensor<16x8xf32> -> tensor<4x5xf32>
    results %out : tensor<4x5xf32>
}

// -----

// Unit slice: result in single element (stride becomes 0)
// CHECK-LABEL: @slice_unit_result
// CHECK: nv_tensor_ir.slice: tensor_source<arg0, 2, "(1):(0)">
nv_tensor_ir.graph @slice_unit_result(%in: tensor<8xf32>) -> (tensor<1xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1]>}) {
    %out = slice %in starts = [2] limits = [3] strides = [1] : tensor<8xf32> -> tensor<1xf32>
    results %out : tensor<1xf32>
}

// -----

// 2D slice with strides in both dimensions
// CHECK-LABEL: @slice_2d_with_strides
// CHECK: nv_tensor_ir.slice: tensor_source<arg0, 0, "(4,4):(2,16)">
nv_tensor_ir.graph @slice_2d_with_strides(%in: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8]>}) -> (tensor<4x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) {
    %out = slice %in starts = [0, 0] limits = [8, 8] strides = [2, 2] : tensor<8x8xf32> -> tensor<4x4xf32>
    results %out : tensor<4x4xf32>
}

// -----

// CHECK-LABEL: @slice_reshape_slice
// CHECK: nv_tensor_ir.slice: tensor_source<arg0, 520, "(32,32):(1,64)">
// CHECK: nv_tensor_ir.slice: tensor_source<arg0, 584, "((16,16)):((64,2))">
nv_tensor_ir.graph @slice_reshape_slice(%arg0: tensor<64x64xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 64]>}) -> (tensor<256xf32>) {
    %slice1 = slice %arg0 starts = [8, 8] limits = [40, 40] strides = [1, 1] : tensor<64x64xf32> -> tensor<32x32xf32>
    %transposed = transpose %slice1 permutation = [1, 0] : tensor<32x32xf32> -> tensor<32x32xf32>
    %reshape = reshape %transposed : tensor<32x32xf32> -> tensor<1024xf32>
    %slice2 = slice %reshape starts = [32] limits = [544] strides = [2] : tensor<1024xf32> -> tensor<256xf32>
    results %slice2 : tensor<256xf32>
}

// -----

//===----------------------------------------------------------------------===//
// SplatOp / ConstantOp
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @splat_1d
// CHECK: nv_tensor_ir.splat: tensor_source<synthetic, 0, "(16):(0)">
nv_tensor_ir.graph @splat_1d(%val: f32) -> (tensor<16xf32>) {
    %out = splat %val : tensor<16xf32>
    results %out : tensor<16xf32>
}

// -----

// CHECK-LABEL: @splat_2d
// CHECK: nv_tensor_ir.splat: tensor_source<synthetic, 0, "(4,16):(0,0)">
nv_tensor_ir.graph @splat_2d(%val: f32) -> (tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) {
    %out = splat %val : tensor<4x16xf32>
    results %out : tensor<4x16xf32>
}

// -----

// CHECK-LABEL: @splat_dynamic
// CHECK: nv_tensor_ir.splat: tensor_source<synthetic, 0, "(?,1):(0,0)">
nv_tensor_ir.graph @splat_dynamic(%val: f32, %rows: index) -> (tensor<?x1xf32>) {
    %out = splat %val dynamic_dims(%rows) : tensor<?x1xf32>
    results %out : tensor<?x1xf32>
}

// -----

// CHECK-LABEL: @constant_op
// CHECK: nv_tensor_ir.constant: tensor_source<synthetic, 0, "(16):(0)">
nv_tensor_ir.graph @constant_op() -> (tensor<16xf32>) {
    %out = constant dense<0.0> : tensor<16xf32>
    results %out : tensor<16xf32>
}

// -----

//===----------------------------------------------------------------------===//
// Elementwise ops
//===----------------------------------------------------------------------===//

// Unary chain: layout flows through unchanged
// CHECK-LABEL: @unary_chain_preserves_layout
// CHECK: nv_tensor_ir.abs: tensor_source<arg0, 0, "(4,16):(1,4)">
// CHECK: nv_tensor_ir.neg: tensor_source<arg0, 0, "(4,16):(1,4)">
// CHECK: nv_tensor_ir.exp: tensor_source<arg0, 0, "(4,16):(1,4)">
nv_tensor_ir.graph @unary_chain_preserves_layout(%in: tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) -> (tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) {
    %0 = abs %in : tensor<4x16xf32>
    %1 = neg %0 : tensor<4x16xf32>
    %2 = exp %1 : tensor<4x16xf32>
    results %2 : tensor<4x16xf32>
}

// -----

//===----------------------------------------------------------------------===//
// Binary ops
//===----------------------------------------------------------------------===//

// Same input used twice - one child per operand
// CHECK-LABEL: @binary_same_input
// CHECK: nv_tensor_ir.add: composite_source<tensor_source<arg0, 0, "(4,16):(1,4)">, tensor_source<arg0, 0, "(4,16):(1,4)">>
nv_tensor_ir.graph @binary_same_input(%in: tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) -> (tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) {
    %out = add %in, %in : tensor<4x16xf32>
    results %out : tensor<4x16xf32>
}

// -----

// Different inputs - creates composite source
// CHECK-LABEL: @binary_different_inputs
// CHECK: nv_tensor_ir.add: composite_source<tensor_source<arg0, 0, "(4,16):(1,4)">, tensor_source<arg1, 0, "(4,16):(1,4)">>
nv_tensor_ir.graph @binary_different_inputs(%a: tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>},
                                             %b: tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) -> (tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) {
    %out = add %a, %b : tensor<4x16xf32>
    results %out : tensor<4x16xf32>
}

// -----

// Transpose + original creates composite with different strides (same tensor_id)
// CHECK-LABEL: @transpose_and_original_composite
// CHECK: nv_tensor_ir.transpose: tensor_source<arg0, 0, "(8,8):(8,1)">
// CHECK: nv_tensor_ir.add: composite_source<tensor_source<arg0, 0, "(8,8):(1,8)">, tensor_source<arg0, 0, "(8,8):(8,1)">>
nv_tensor_ir.graph @transpose_and_original_composite(%in: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8]>}) -> (tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8]>}) {
    %transposed = transpose %in permutation = [1, 0] : tensor<8x8xf32> -> tensor<8x8xf32>
    %out = add %in, %transposed : tensor<8x8xf32>
    results %out : tensor<8x8xf32>
}

// -----

// Different slices of same input - composite with different offsets
// CHECK-LABEL: @slice_creates_composite_offsets
// CHECK: nv_tensor_ir.slice: tensor_source<arg0, 0, "(8):(1)">
// CHECK: nv_tensor_ir.slice: tensor_source<arg0, 8, "(8):(1)">
// CHECK: nv_tensor_ir.add: composite_source<tensor_source<arg0, 0, "(8):(1)">, tensor_source<arg0, 8, "(8):(1)">>
nv_tensor_ir.graph @slice_creates_composite_offsets(%in: tensor<16xf32>) -> (tensor<8xf32>) {
    %first = slice %in starts = [0] limits = [8] strides = [1] : tensor<16xf32> -> tensor<8xf32>
    %second = slice %in starts = [8] limits = [16] strides = [1] : tensor<16xf32> -> tensor<8xf32>
    %out = add %first, %second : tensor<8xf32>
    results %out : tensor<8xf32>
}

// -----

// Splat combined with regular input. Each add operand takes the composite child
// at its operand position, so the sum of two splats has one child per splat.
// CHECK-LABEL: @splat_with_input
// CHECK: nv_tensor_ir.splat: tensor_source<synthetic, 0, "(4,16):(0,0)">
// CHECK: nv_tensor_ir.add: composite_source<tensor_source<synthetic, 0, "(4,16):(0,0)">, tensor_source<synthetic, 0, "(4,16):(0,0)">>
// CHECK: nv_tensor_ir.add: composite_source<tensor_source<arg0, 0, "(4,16):(1,4)">, composite_source<tensor_source<synthetic, 0, "(4,16):(0,0)">, tensor_source<synthetic, 0, "(4,16):(0,0)">>>
nv_tensor_ir.graph @splat_with_input(%in: tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}, %val: f32) -> (tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) {
    %splatted = splat %val : tensor<4x16xf32>
    %other = splat %val : tensor<4x16xf32>
    %sum = add %splatted, %other : tensor<4x16xf32>
    %out = add %in, %sum : tensor<4x16xf32>
    results %out : tensor<4x16xf32>
}

// -----

//===----------------------------------------------------------------------===//
// Composite source propagation through transformations
//===----------------------------------------------------------------------===//

// Composite through reshape - all sources reshaped
// CHECK-LABEL: @composite_through_reshape
// CHECK: nv_tensor_ir.add: composite_source<
// CHECK: tensor.collapse_shape: composite_source<tensor_source<arg0, 0, "(64):(1)">, tensor_source<arg1, 0, "(64):(1)">>
nv_tensor_ir.graph @composite_through_reshape(%a: tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>},
                                               %b: tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) -> (tensor<64xf32>) {
    %sum = add %a, %b : tensor<4x16xf32>
    %transposed = transpose %sum permutation = [1, 0] : tensor<4x16xf32> -> tensor<16x4xf32>
    %out = reshape %transposed : tensor<16x4xf32> -> tensor<64xf32>
    results %out : tensor<64xf32>
}

// -----

// Composite through transpose
// CHECK-LABEL: @composite_through_transpose
// CHECK: nv_tensor_ir.add: composite_source<
// CHECK: nv_tensor_ir.transpose: composite_source<tensor_source<arg0, 0, "(16,4):(4,1)">, tensor_source<arg1, 0, "(16,4):(4,1)">>
nv_tensor_ir.graph @composite_through_transpose(%a: tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>},
                                                 %b: tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) -> (tensor<16x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 16]>}) {
    %sum = add %a, %b : tensor<4x16xf32>
    %out = transpose %sum permutation = [1, 0] : tensor<4x16xf32> -> tensor<16x4xf32>
    results %out : tensor<16x4xf32>
}

// -----

// Composite through broadcast
// CHECK-LABEL: @composite_through_broadcast
// CHECK: nv_tensor_ir.add: composite_source<
// CHECK: nv_tensor_ir.broadcast: composite_source<tensor_source<arg0, 0, "(8,16):(0,1)">, tensor_source<arg1, 0, "(8,16):(0,1)">>
nv_tensor_ir.graph @composite_through_broadcast(%a: tensor<1x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>},
                                                 %b: tensor<1x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>}) -> (tensor<8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8]>}) {
    %sum = add %a, %b : tensor<1x16xf32>
    %out = broadcast %sum : tensor<1x16xf32> -> tensor<8x16xf32>
    results %out : tensor<8x16xf32>
}

// -----

// Composite through slice
// C++ test: TestComposite()->slice(...)
// CHECK-LABEL: @composite_through_slice
// CHECK: nv_tensor_ir.add: composite_source<
// CHECK: nv_tensor_ir.slice: composite_source<tensor_source<arg0, 4, "(3):(2)">, tensor_source<arg1, 4, "(3):(2)">>
nv_tensor_ir.graph @composite_through_slice(%a: tensor<16xf32>,
                                             %b: tensor<16xf32>) -> (tensor<3xf32>) {
    %sum = add %a, %b : tensor<16xf32>
    %out = slice %sum starts = [4] limits = [10] strides = [2] : tensor<16xf32> -> tensor<3xf32>
    results %out : tensor<3xf32>
}

// -----

//===----------------------------------------------------------------------===//
// Multi-operation transformation chains
//===----------------------------------------------------------------------===//

// Chain: reshape -> transpose -> slice
// CHECK-LABEL: @chain_reshape_transpose_slice
// CHECK: tensor.expand_shape: tensor_source<arg0, 0, "(8,8):(8,1)">
// CHECK: nv_tensor_ir.slice: tensor_source<arg0, 0, "(4,4):(16,2)">
nv_tensor_ir.graph @chain_reshape_transpose_slice(%in: tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) -> (tensor<4x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) {
    %transposed = transpose %in permutation = [1, 0] : tensor<4x16xf32> -> tensor<16x4xf32>
    %1 = reshape %transposed : tensor<16x4xf32> -> tensor<8x8xf32>
    %2 = slice %1 starts = [0, 0] limits = [8, 8] strides = [2, 2] : tensor<8x8xf32> -> tensor<4x4xf32>
    results %2 : tensor<4x4xf32>
}

// -----

// Chain: multiple reshapes
// CHECK-LABEL: @chain_multiple_reshapes
// CHECK: tensor.expand_shape: tensor_source<arg0, 0, "(8,8):(8,1)">
// CHECK: tensor.collapse_shape: tensor_source<arg0, 0, "(64):(1)">
// CHECK: nv_tensor_ir.transpose: tensor_source<arg0, 0, "(2,32):(1,2)">
nv_tensor_ir.graph @chain_multiple_reshapes(%in: tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) -> (tensor<2x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2]>}) {
    %transposed = transpose %in permutation = [1, 0] : tensor<4x16xf32> -> tensor<16x4xf32>
    %0 = reshape %transposed : tensor<16x4xf32> -> tensor<8x8xf32>
    %1 = reshape %0 : tensor<8x8xf32> -> tensor<64xf32>
    %reshape2 = reshape %1 : tensor<64xf32> -> tensor<32x2xf32>
    %2 = transpose %reshape2 permutation = [1, 0] : tensor<32x2xf32> -> tensor<2x32xf32>
    results %2 : tensor<2x32xf32>
}

// -----

// Composite through multiple transformations
// CHECK-LABEL: @composite_through_chain
// CHECK: nv_tensor_ir.add: composite_source<
// CHECK: nv_tensor_ir.transpose: composite_source<
// CHECK: tensor.expand_shape: composite_source<tensor_source<arg0, 0, "(8,8):(8,1)">, tensor_source<arg1, 0, "(8,8):(8,1)">>
nv_tensor_ir.graph @composite_through_chain(%a: tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>},
                                             %b: tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) -> (tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8]>}) {
    %sum = add %a, %b : tensor<4x16xf32>
    %transposed = transpose %sum permutation = [1, 0] : tensor<4x16xf32> -> tensor<16x4xf32>
    %out = reshape %transposed : tensor<16x4xf32> -> tensor<8x8xf32>
    results %out : tensor<8x8xf32>
}

// -----

//===----------------------------------------------------------------------===//
// Diamond patterns
//===----------------------------------------------------------------------===//

// Double transpose back to original - both operands have the input layout
// CHECK-LABEL: @diamond_double_transpose
// CHECK: nv_tensor_ir.transpose: tensor_source<arg0, 0, "(16,8):(8,1)">
// CHECK: nv_tensor_ir.transpose: tensor_source<arg0, 0, "(8,16):(1,8)">
// CHECK: nv_tensor_ir.add: composite_source<tensor_source<arg0, 0, "(8,16):(1,8)">, tensor_source<arg0, 0, "(8,16):(1,8)">>
nv_tensor_ir.graph @diamond_double_transpose(%in: tensor<8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8]>}) -> (tensor<8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8]>}) {
    %transposed = transpose %in permutation = [1, 0] : tensor<8x16xf32> -> tensor<16x8xf32>
    %back = transpose %transposed permutation = [1, 0] : tensor<16x8xf32> -> tensor<8x16xf32>
    %out = add %in, %back : tensor<8x16xf32>
    results %out : tensor<8x16xf32>
}

// -----

// Two paths with same reshape - both operands have one layout
// CHECK-LABEL: @diamond_two_reshape_paths
// CHECK: tensor.collapse_shape: tensor_source<arg0, 0, "(64):(1)">
// CHECK: tensor.collapse_shape: tensor_source<arg0, 0, "(64):(1)">
// CHECK: nv_tensor_ir.add: composite_source<tensor_source<arg0, 0, "(64):(1)">, tensor_source<arg0, 0, "(64):(1)">>
nv_tensor_ir.graph @diamond_two_reshape_paths(%in: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8]>}) -> (tensor<64xf32>) {
    %transposed = transpose %in permutation = [1, 0] : tensor<8x8xf32> -> tensor<8x8xf32>
    %path1 = reshape %transposed : tensor<8x8xf32> -> tensor<64xf32>
    %path2 = reshape %transposed : tensor<8x8xf32> -> tensor<64xf32>
    %out = add %path1, %path2 : tensor<64xf32>
    results %out : tensor<64xf32>
}

// -----

//===----------------------------------------------------------------------===//
// Multiple inputs tracking
//===----------------------------------------------------------------------===//

// Three-input chain - composites nest along the chain
// CHECK-LABEL: @three_input_chain
// CHECK: nv_tensor_ir.add: composite_source<tensor_source<arg0, 0, "(16):(1)">, tensor_source<arg1, 0, "(16):(1)">>
// CHECK: nv_tensor_ir.add: composite_source<composite_source<tensor_source<arg0, 0, "(16):(1)">, tensor_source<arg1, 0, "(16):(1)">>, tensor_source<arg2, 0, "(16):(1)">>
nv_tensor_ir.graph @three_input_chain(%a: tensor<16xf32>,
                                       %b: tensor<16xf32>,
                                       %c: tensor<16xf32>) -> (tensor<16xf32>) {
    %ab = add %a, %b : tensor<16xf32>
    %out = add %ab, %c : tensor<16xf32>
    results %out : tensor<16xf32>
}

// -----

// Four-input chain - all sources tracked
// CHECK-LABEL: @four_input_chain
// CHECK: nv_tensor_ir.add: composite_source<tensor_source<arg0, 0, "(16):(1)">, tensor_source<arg1, 0, "(16):(1)">>
// CHECK: nv_tensor_ir.add: composite_source<tensor_source<arg2, 0, "(16):(1)">, tensor_source<arg3, 0, "(16):(1)">>
// CHECK: nv_tensor_ir.add: composite_source<composite_source<tensor_source<arg0, 0, "(16):(1)">, tensor_source<arg1, 0, "(16):(1)">>, composite_source<tensor_source<arg2, 0, "(16):(1)">, tensor_source<arg3, 0, "(16):(1)">>>
nv_tensor_ir.graph @four_input_chain(%a: tensor<16xf32>,
                                      %b: tensor<16xf32>,
                                      %c: tensor<16xf32>,
                                      %d: tensor<16xf32>) -> (tensor<16xf32>) {
    %ab = add %a, %b : tensor<16xf32>
    %cd = add %c, %d : tensor<16xf32>
    %out = add %ab, %cd : tensor<16xf32>
    results %out : tensor<16xf32>
}

// -----

// Transformed inputs combined - different transformations tracked
// CHECK-LABEL: @transformed_inputs_combined
// CHECK: nv_tensor_ir.transpose: tensor_source<arg0, 0, "(8,4):(4,1)">
// CHECK: nv_tensor_ir.transpose: tensor_source<arg1, 0, "(8,4):(1,8)">
// CHECK: nv_tensor_ir.add: composite_source<tensor_source<arg0, 0, "(8,4):(4,1)">, tensor_source<arg1, 0, "(8,4):(1,8)">>
nv_tensor_ir.graph @transformed_inputs_combined(%a: tensor<4x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>},
                                                  %b: tensor<32xf32>) -> (tensor<8x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8]>}) {
    %a_t = transpose %a permutation = [1, 0] : tensor<4x8xf32> -> tensor<8x4xf32>
    %b_reshape = reshape %b : tensor<32xf32> -> tensor<4x8xf32>
    %b_r = transpose %b_reshape permutation = [1, 0] : tensor<4x8xf32> -> tensor<8x4xf32>
    %out = add %a_t, %b_r : tensor<8x4xf32>
    results %out : tensor<8x4xf32>
}

// -----

//===----------------------------------------------------------------------===//
// IotaOp
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @iota_1d
// CHECK: nv_tensor_ir.iota: tensor_source<synthetic, 0, "(128):(1)">
nv_tensor_ir.graph @iota_1d() -> tensor<128xf32> {
    %out = iota dimension = 0 : tensor<128xf32>
    results %out : tensor<128xf32>
}

// -----

// CHECK-LABEL: @iota_2d_dim0
// CHECK: nv_tensor_ir.iota: tensor_source<synthetic, 0, "(4,16):(1,0)">
nv_tensor_ir.graph @iota_2d_dim0() -> tensor<4x16xf32> {
    %out = iota dimension = 0 : tensor<4x16xf32>
    results %out : tensor<4x16xf32>
}

// -----

// CHECK-LABEL: @iota_2d_dim1
// CHECK: nv_tensor_ir.iota: tensor_source<synthetic, 0, "(4,16):(0,1)">
nv_tensor_ir.graph @iota_2d_dim1() -> tensor<4x16xf32> {
    %out = iota dimension = 1 : tensor<4x16xf32>
    results %out : tensor<4x16xf32>
}

// -----

// CHECK-LABEL: @iota_with_input
// CHECK: nv_tensor_ir.iota: tensor_source<synthetic, 0, "(4,16):(1,0)">
// CHECK: nv_tensor_ir.add: composite_source<tensor_source<arg0, 0, "(4,16):(16,1)">, tensor_source<synthetic, 0, "(4,16):(1,0)">>
nv_tensor_ir.graph @iota_with_input(%in: tensor<4x16xf32>) -> tensor<4x16xf32> {
    %idx = iota dimension = 0 : tensor<4x16xf32>
    %out = add %in, %idx : tensor<4x16xf32>
    results %out : tensor<4x16xf32>
}

// -----

// iota followed by reshape, broadcast, and transpose.
// CHECK-LABEL: @iota_layout_modifying_ops
// CHECK: nv_tensor_ir.iota: tensor_source<synthetic, 0, "(128):(1)">
// CHECK: nv_tensor_ir.transpose: tensor_source<synthetic, 0, "(16,1,8):(1,0,16)">
// CHECK: nv_tensor_ir.broadcast: tensor_source<synthetic, 0, "(16,4,8):(1,0,16)">
// CHECK: nv_tensor_ir.transpose: tensor_source<synthetic, 0, "(8,4,16):(16,0,1)">
nv_tensor_ir.graph @iota_layout_modifying_ops() -> tensor<8x4x16xf32> {
    %iota_0 = iota dimension = 0 : tensor<128xf32>
    %reshaped = reshape %iota_0 : tensor<128xf32> -> tensor<8x1x16xf32>
    %0 = transpose %reshaped permutation = [2, 1, 0] : tensor<8x1x16xf32> -> tensor<16x1x8xf32>
    %broadcast = broadcast %0 : tensor<16x1x8xf32> -> tensor<16x4x8xf32>
    %1 = transpose %broadcast permutation = [2, 1, 0] : tensor<16x4x8xf32> -> tensor<8x4x16xf32>
    results %1 : tensor<8x4x16xf32>
}

// -----

//===----------------------------------------------------------------------===//
// Dynamic shapes
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @dynamic_shape_default_stride
// CHECK: nv_tensor_ir.abs: tensor_source<arg0, 0, "(?,32):(32,1)">
nv_tensor_ir.graph @dynamic_shape_default_stride(
    %in: tensor<?x32xf32>
) -> tensor<?x32xf32> {
    %out = abs %in : tensor<?x32xf32>
    results %out : tensor<?x32xf32>
}

// -----

// CHECK-LABEL: @dynamic_shape_explicit_stride
// CHECK: nv_tensor_ir.abs: tensor_source<arg0, 0, "(32,?):(1,32)">
nv_tensor_ir.graph @dynamic_shape_explicit_stride(
    %in: tensor<32x?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 32]>}
) -> tensor<32x?xf32> {
    %out = abs %in : tensor<32x?xf32>
    results %out : tensor<32x?xf32>
}

// -----

// CHECK-LABEL: @dynamic_strides
// CHECK: nv_tensor_ir.abs: tensor_source<arg0, 0, "(16,32):(?,?)">
nv_tensor_ir.graph @dynamic_strides(
    %in: tensor<16x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, ?]>}
) -> tensor<16x32xf32> {
    %out = abs %in : tensor<16x32xf32>
    results %out : tensor<16x32xf32>
}

// -----

// CHECK-LABEL: @dynamic_shape_and_stride
// CHECK: nv_tensor_ir.abs: tensor_source<arg0, 0, "(?,32):(1,?)">
nv_tensor_ir.graph @dynamic_shape_and_stride(
    %in: tensor<?x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, ?]>}
) -> tensor<?x32xf32> {
    %out = abs %in : tensor<?x32xf32>
    results %out : tensor<?x32xf32>
}

// -----

// CHECK-LABEL: @reshape_dynamic_with_static_split
// CHECK: nv_tensor_ir.transpose: tensor_source<arg0, 0, "(8,8,?):(1,8,?)">
nv_tensor_ir.graph @reshape_dynamic_with_static_split(
    %in: tensor<64x?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, ?]>}
) -> tensor<8x8x?xf32> {
    %transposed = transpose %in permutation = [1, 0] : tensor<64x?xf32> -> tensor<?x64xf32>
    %rows = dim %in dimension = 1 : tensor<64x?xf32>
    %reshaped = reshape %transposed dynamic_dims(%rows) : tensor<?x64xf32> -> tensor<?x8x8xf32>
    %out = transpose %reshaped permutation = [2, 1, 0] : tensor<?x8x8xf32> -> tensor<8x8x?xf32>
    results %out : tensor<8x8x?xf32>
}

// -----

// CHECK-LABEL: @reshape_dynamic_with_static_join
// CHECK: nv_tensor_ir.transpose: tensor_source<arg0, 0, "(64,?):(1,?)">
nv_tensor_ir.graph @reshape_dynamic_with_static_join(
    %in: tensor<8x8x?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8, ?]>}
) -> tensor<64x?xf32> {
    %transposed = transpose %in permutation = [2, 1, 0] : tensor<8x8x?xf32> -> tensor<?x8x8xf32>
    %rows = dim %in dimension = 2 : tensor<8x8x?xf32>
    %reshaped = reshape %transposed dynamic_dims(%rows) : tensor<?x8x8xf32> -> tensor<?x64xf32>
    %out = transpose %reshaped permutation = [1, 0] : tensor<?x64xf32> -> tensor<64x?xf32>
    results %out : tensor<64x?xf32>
}

// -----

// CHECK-LABEL: @transpose_dynamic_shape_only
// CHECK: nv_tensor_ir.transpose: tensor_source<arg0, 0, "(?,?):(32,1)">
nv_tensor_ir.graph @transpose_dynamic_shape_only(
    %in: tensor<?x?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 32]>}
) -> tensor<?x?xf32> {
    %out = transpose %in permutation = [1, 0] : tensor<?x?xf32> -> tensor<?x?xf32>
    results %out : tensor<?x?xf32>
}

// -----

// CHECK-LABEL: @transpose_dynamic_stride_only
// CHECK: nv_tensor_ir.transpose: tensor_source<arg0, 0, "(64,32):(?,?)">
nv_tensor_ir.graph @transpose_dynamic_stride_only(
    %in: tensor<32x64xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, ?]>}
) -> tensor<64x32xf32> {
    %out = transpose %in permutation = [1, 0] : tensor<32x64xf32> -> tensor<64x32xf32>
    results %out : tensor<64x32xf32>
}

// -----

// CHECK-LABEL: @transpose_dynamic_shape_and_strides
// CHECK: nv_tensor_ir.transpose: tensor_source<arg0, 0, "(?,?):(?,?)">
nv_tensor_ir.graph @transpose_dynamic_shape_and_strides(
    %in: tensor<?x?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, ?]>}
) -> tensor<?x?xf32> {
    %out = transpose %in permutation = [1, 0] : tensor<?x?xf32> -> tensor<?x?xf32>
    results %out : tensor<?x?xf32>
}

// -----

// CHECK-LABEL: @transpose_dynamic_and_static_mixed
// CHECK: nv_tensor_ir.transpose: tensor_source<arg0, 0, "(?,8,?,4,?,2):(?,8,?,2,?,1)">
nv_tensor_ir.graph @transpose_dynamic_and_static_mixed(
    %in: tensor<2x?x4x?x8x?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, ?, 2, ?, 8, ?]>}
) -> tensor<?x8x?x4x?x2xf32> {
    %out = transpose %in permutation = [5, 4, 3, 2, 1, 0] : tensor<2x?x4x?x8x?xf32> -> tensor<?x8x?x4x?x2xf32>
    results %out : tensor<?x8x?x4x?x2xf32>
}

// -----

// Forward layouts preserve symbolic extents even when a dimension cannot be expressed as a product of runtime descriptor values.
// CHECK-LABEL: layout propagation for @fractional_forward_extent
// CHECK: nv_tensor_ir.reshape: tensor_source<arg0, 0, "(?,4):(4,1)">
nv_tensor_ir.graph @fractional_forward_extent(%a: tensor<?xf32>, %b: tensor<?x4xf32>) -> tensor<?x4xf32> {
  %rows = dim %b dimension = 0 : tensor<?x4xf32>
  %four = arith.constant 4 : index
  %elements = arith.muli %rows, %four : index
  assume_shape %a, [%elements] : tensor<?xf32>
  %reshaped = reshape %a : tensor<?xf32> -> tensor<?x4xf32>
  %out = add %reshaped, %b : tensor<?x4xf32>
  results %out : tensor<?x4xf32>
}

// -----

//===----------------------------------------------------------------------===//
// SliceOp on reduction and matmul results
//===----------------------------------------------------------------------===//

// The slice of the parallel loop p1 is pushed down to the reduced source:
// extent 8 -> 3, stride doubles, and the start moves the source offset by
// 1 * 16.
// CHECK-LABEL: @slice_reduce_spatial
// CHECK: nv_tensor_ir.slice: domain_source<loops = [p0 = 4, p1 = 3, r2 = 16], result = (p0, p1), tensor_source<arg0, 16, "(4,3,16):(128,32,1)">[p0, p1, r2]>
nv_tensor_ir.graph @slice_reduce_spatial(%in: tensor<4x8x16xf32>) -> (tensor<4x3xf32>) {
    %r = reduce(%in)<dimensions = [2], reduction_mode = <add>> : tensor<4x8x16xf32> -> tensor<4x8xf32>
    %out = slice %r starts = [0, 1] limits = [4, 7] strides = [1, 2] : tensor<4x8xf32> -> tensor<4x3xf32>
    results %out : tensor<4x3xf32>
}

// -----

// A reshape that splits the parallel loop gives the reduced source one
// dimension per part, so a slice of the outer part slices the source dimension
// that enumerates it and moves the source offset by 1 * 24.
// CHECK-LABEL: @slice_reduce_split_loop
// CHECK: tensor.expand_shape: domain_source<loops = [p0 = 2, p1 = 3, r2 = 8], result = (p0, p1), tensor_source<arg0, 0, "(2,3,8):(24,8,1)">[p0, p1, r2]>
// CHECK: nv_tensor_ir.slice: domain_source<loops = [p0 = 1, p1 = 3, r2 = 8], result = (p0, p1), tensor_source<arg0, 24, "(1,3,8):(0,8,1)">[p0, p1, r2]>
nv_tensor_ir.graph @slice_reduce_split_loop(%in: tensor<6x8xf32>) -> (tensor<1x3xf32>) {
    %r = reduce(%in)<dimensions = [1], reduction_mode = <add>> : tensor<6x8xf32> -> tensor<6xf32>
    %s = reshape %r : tensor<6xf32> -> tensor<2x3xf32>
    %out = slice %s starts = [1, 0] limits = [2, 3] strides = [1, 1] : tensor<2x3xf32> -> tensor<1x3xf32>
    results %out : tensor<1x3xf32>
}

// -----

// A slice of a broadcast dimension of dynamic extent shrinks its loop, which
// no source enumerates, to the static extent of the window.
// CHECK-LABEL: @slice_reduce_dynamic_broadcast
// CHECK: nv_tensor_ir.broadcast: domain_source<loops = [p0 = ?, p1 = 8, r2 = 16], result = (p0, p1), tensor_source<arg0, 0, "(8,16):(16,1)">[p1, r2]>
// CHECK: nv_tensor_ir.slice: domain_source<loops = [p0 = 4, p1 = 8, r2 = 16], result = (p0, p1), tensor_source<arg0, 0, "(8,16):(16,1)">[p1, r2]>
nv_tensor_ir.graph @slice_reduce_dynamic_broadcast(%in: tensor<8x16xf32>, %rows: index) -> (tensor<4x8xf32>) {
    %r = reduce(%in)<dimensions = [1], reduction_mode = <add>> : tensor<8x16xf32> -> tensor<8xf32>
    %e = reshape %r : tensor<8xf32> -> tensor<1x8xf32>
    %b = broadcast %e dynamic_dims(%rows) : tensor<1x8xf32> -> tensor<?x8xf32>
    %out = slice %b starts = [0, 0] limits = [4, 8] strides = [1, 1] : tensor<?x8xf32> -> tensor<4x8xf32>
    results %out : tensor<4x8xf32>
}

// -----

// Slicing the LHS non-contracting dimension M slices only the LHS source and
// shrinks M from 32 to 16.
// CHECK-LABEL: @slice_matmul_m
// CHECK: nv_tensor_ir.slice: domain_source<loops = [p0 = 2, p1 = 16, p2 = 48, r3 = 64], result = (p0, p1, p2), tensor_source<arg0, 512, "(2,16,64):(2048,64,1)">[p0, p1, r3], tensor_source<arg1, 0, "(2,64,48):(3072,48,1)">[p0, r3, p2]>
nv_tensor_ir.graph @slice_matmul_m(%a: tensor<2x32x64xbf16>, %b: tensor<2x64x48xbf16>) -> (tensor<2x16x48xf32>) {
    %m = matmul(%a, %b) : (tensor<2x32x64xbf16>, tensor<2x64x48xbf16>) -> tensor<2x32x48xf32>
    %out = slice %m starts = [0, 8, 0] limits = [2, 24, 48] strides = [1, 1, 1] : tensor<2x32x48xf32> -> tensor<2x16x48xf32>
    results %out : tensor<2x16x48xf32>
}

// -----

// Slicing the batch dimension slices both operands; slicing N slices the RHS.
// The batch dimension becomes a unit dimension, which gets zero stride.
// CHECK-LABEL: @slice_matmul_batch_n
// CHECK: nv_tensor_ir.slice: domain_source<loops = [p0 = 1, p1 = 32, p2 = 16, r3 = 64], result = (p0, p1, p2), tensor_source<arg0, 2048, "(1,32,64):(0,64,1)">[p0, p1, r3], tensor_source<arg1, 3072, "(1,64,16):(0,48,3)">[p0, r3, p2]>
nv_tensor_ir.graph @slice_matmul_batch_n(%a: tensor<2x32x64xbf16>, %b: tensor<2x64x48xbf16>) -> (tensor<1x32x16xf32>) {
    %m = matmul(%a, %b) : (tensor<2x32x64xbf16>, tensor<2x64x48xbf16>) -> tensor<2x32x48xf32>
    %out = slice %m starts = [1, 0, 0] limits = [2, 32, 48] strides = [1, 1, 3] : tensor<2x32x48xf32> -> tensor<1x32x16xf32>
    results %out : tensor<1x32x16xf32>
}

// -----

// Slicing the batch dimension down to size 1 zeroes its stride. A following
// slice of M still finds the LHS dimension that enumerates p1.
// CHECK-LABEL: @slice_matmul_m_after_unit_batch
// CHECK: nv_tensor_ir.slice: domain_source<loops = [p0 = 1, p1 = 32, p2 = 16, r3 = 64]
// CHECK: nv_tensor_ir.slice: domain_source<loops = [p0 = 1, p1 = 16, p2 = 16, r3 = 64], result = (p0, p1, p2), tensor_source<arg0, 2048, "(1,16,64):(0,128,1)">[p0, p1, r3], tensor_source<arg1, 3072, "(1,64,16):(0,48,3)">[p0, r3, p2]>
nv_tensor_ir.graph @slice_matmul_m_after_unit_batch(%a: tensor<2x32x64xbf16>, %b: tensor<2x64x48xbf16>) -> (tensor<1x16x16xf32>) {
    %m = matmul(%a, %b) : (tensor<2x32x64xbf16>, tensor<2x64x48xbf16>) -> tensor<2x32x48xf32>
    %s1 = slice %m starts = [1, 0, 0] limits = [2, 32, 48] strides = [1, 1, 3] : tensor<2x32x48xf32> -> tensor<1x32x16xf32>
    %out = slice %s1 starts = [0, 0, 0] limits = [1, 32, 16] strides = [1, 2, 1] : tensor<1x32x16xf32> -> tensor<1x16x16xf32>
    results %out : tensor<1x16x16xf32>
}

// -----

// The compact source is [0,1,2,3,4,5]. Broadcast columns alias the same
// element; slicing transposed rows 1,3,5 and columns 1,3 reads
// [[1,1],[3,3],[5,5]], so the final source offset is 1 with strides (2,0).
// CHECK-LABEL: layout propagation for @view_chain
// CHECK: tensor.expand_shape: tensor_source<arg0, 0, "(1,6):(0,1)">
// CHECK-NEXT: nv_tensor_ir.broadcast: tensor_source<arg0, 0, "(4,6):(0,1)">
// CHECK-NEXT: nv_tensor_ir.transpose: tensor_source<arg0, 0, "(6,4):(1,0)">
// CHECK-NEXT: nv_tensor_ir.slice: tensor_source<arg0, 1, "(3,2):(2,0)">
nv_tensor_ir.graph @view_chain(%input: tensor<2x3xf32>) -> tensor<3x2xf32> {
  %reshaped = reshape %input : tensor<2x3xf32> -> tensor<1x6xf32>
  %broadcast = broadcast %reshaped : tensor<1x6xf32> -> tensor<4x6xf32>
  %transposed = transpose %broadcast permutation = [1, 0] : tensor<4x6xf32> -> tensor<6x4xf32>
  %sliced = slice %transposed starts = [1, 1] limits = [6, 4] strides = [2, 2] : tensor<6x4xf32> -> tensor<3x2xf32>
  results %sliced : tensor<3x2xf32>
}

// -----

// The window of a compact 4x5 source reads [[6,7,8],[11,12,13]]. Transposing
// and flattening reads [6,11,7,12,8,13]; the odd positions read [11,12,13].
// One-element slices check those coordinates after both slice offsets have
// accumulated, without checking how the intermediate reshape groups its axes.
// CHECK-LABEL: layout propagation for @slice_transpose_reshape_coordinates
// CHECK: nv_tensor_ir.slice: tensor_source<arg0, 6, "(2,3):(5,1)">
// CHECK-NEXT: nv_tensor_ir.transpose: tensor_source<arg0, 6, "(3,2):(1,5)">
// CHECK: nv_tensor_ir.slice: tensor_source<arg0, 11, "(3):(1)">
// CHECK-NEXT: nv_tensor_ir.slice: tensor_source<arg0, 11, "(1):(0)">
// CHECK-NEXT: nv_tensor_ir.slice: tensor_source<arg0, 12, "(1):(0)">
// CHECK-NEXT: nv_tensor_ir.slice: tensor_source<arg0, 13, "(1):(0)">
nv_tensor_ir.graph @slice_transpose_reshape_coordinates(%input: tensor<4x5xf32>) -> (tensor<1xf32>, tensor<1xf32>, tensor<1xf32>) {
  %window = slice %input starts = [1, 1] limits = [3, 4] strides = [1, 1] : tensor<4x5xf32> -> tensor<2x3xf32>
  %transposed = transpose %window permutation = [1, 0] : tensor<2x3xf32> -> tensor<3x2xf32>
  %flattened = reshape %transposed : tensor<3x2xf32> -> tensor<6xf32>
  %odd = slice %flattened starts = [1] limits = [6] strides = [2] : tensor<6xf32> -> tensor<3xf32>
  %first = slice %odd starts = [0] limits = [1] strides = [1] : tensor<3xf32> -> tensor<1xf32>
  %middle = slice %odd starts = [1] limits = [2] strides = [1] : tensor<3xf32> -> tensor<1xf32>
  %last = slice %odd starts = [2] limits = [3] strides = [1] : tensor<3xf32> -> tensor<1xf32>
  results %first, %middle, %last : tensor<1xf32>, tensor<1xf32>, tensor<1xf32>
}

// -----

// With n = dim(%shape, 0), (n+1)^2 - n^2 = 2*n+1. Reshaping
// 3*(2*n+1) elements to [3, 2*n+1] requires exact polynomial division.
// After transposing, coordinate [0, 2] still reads source element
// 2*(2*n+1) = 4*n+2. s1 denotes the second input's dynamic extent.
// CHECK-LABEL: layout propagation for @polynomial_reshape_coordinates
// CHECK: tensor.expand_shape: tensor_source<arg0, 0, "(3,?):(?,1)">
// CHECK-NEXT: nv_tensor_ir.transpose: tensor_source<arg0, 0, "(?,3):(1,?)">
// CHECK-NEXT: nv_tensor_ir.slice: tensor_source<arg0, {{4\*s1 \+ 2|2 \+ 4\*s1}}, "(1,1):(0,0)">
nv_tensor_ir.graph @polynomial_reshape_coordinates(%a: tensor<?xf32>, %shape: tensor<?xf32>) -> tensor<1x1xf32> {
  %n = dim %shape dimension = 0 : tensor<?xf32>
  %one = arith.constant 1 : index
  %three = arith.constant 3 : index
  %next = arith.addi %n, %one : index
  %next_square = arith.muli %next, %next : index
  %square = arith.muli %n, %n : index
  %factor = arith.subi %next_square, %square : index
  %volume = arith.muli %three, %factor : index
  assume_shape %a, [%volume] : tensor<?xf32>
  %matrix = reshape %a dynamic_dims(%factor) : tensor<?xf32> -> tensor<3x?xf32>
  %transposed = transpose %matrix permutation = [1, 0] : tensor<3x?xf32> -> tensor<?x3xf32>
  %probe = slice %transposed starts = [0, 2] limits = [1, 3] strides = [1, 1] : tensor<?x3xf32> -> tensor<1x1xf32>
  results %probe : tensor<1x1xf32>
}

// -----

// A rank-zero view has the same sole coordinate as a unit tensor. Dropping
// and restoring that axis, then broadcasting it, must retain source offset 2.
// CHECK-LABEL: layout propagation for @scalar_view_offset_round_trip
// CHECK: nv_tensor_ir.slice: tensor_source<arg0, 2, "(1):(0)">
// CHECK-NEXT: tensor.collapse_shape: tensor_source<arg0, 2, "():()">
// CHECK-NEXT: tensor.expand_shape: tensor_source<arg0, 2, "(1):(0)">
// CHECK-NEXT: nv_tensor_ir.broadcast: tensor_source<arg0, 2, "(3):(0)">
nv_tensor_ir.graph @scalar_view_offset_round_trip(%input: tensor<8xf32>) -> tensor<3xf32> {
  %selected = slice %input starts = [2] limits = [3] strides = [1] : tensor<8xf32> -> tensor<1xf32>
  %scalar = reshape %selected : tensor<1xf32> -> tensor<f32>
  %unit = reshape %scalar : tensor<f32> -> tensor<1xf32>
  %broadcast = broadcast %unit : tensor<1xf32> -> tensor<3xf32>
  results %broadcast : tensor<3xf32>
}

// -----

// The last element's offset is 65536*65537 + 65536 = 4295098368.
// Keep this displacement exact beyond 32 bits; this is an analysis-only test
// and does not allocate or read the large source tensor.
// CHECK-LABEL: layout propagation for @slice_large_source_offset
// CHECK: nv_tensor_ir.slice: tensor_source<arg0, 4295098368, "(1,1):(0,0)">
nv_tensor_ir.graph @slice_large_source_offset(%input: tensor<65537x65537xf32>) -> tensor<1x1xf32> {
  %selected = slice %input starts = [65536, 65536] limits = [65537, 65537] strides = [1, 1] : tensor<65537x65537xf32> -> tensor<1x1xf32>
  results %selected : tensor<1x1xf32>
}
