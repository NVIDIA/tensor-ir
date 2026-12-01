// RUN: tensor_ir-opt -tir-decompose-reshape -materialize-default-strides -test-layout-propagation -split-input-file %s -o /dev/null | FileCheck %s

// Tests for the layout propagation annotation pass.

//===----------------------------------------------------------------------===//
// ReshapeOp
//===----------------------------------------------------------------------===//

// Join dimensions: (4,16) -> (64) = (64):(1)
// CHECK-LABEL: @reshape_join_dims
// CHECK: tensor.collapse_shape: #nv_tensor_ir.tensor_source<0, 0, "(64):(1)">
nv_tensor_ir.graph @reshape_join_dims(%in: tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) -> (tensor<64xf32>) {
    %transposed = transpose %in permutation = [1, 0] : tensor<4x16xf32> -> tensor<16x4xf32>
    %out = reshape %transposed : tensor<16x4xf32> -> tensor<64xf32>
    results %out : tensor<64xf32>
}

// -----

// Split dimensions: (64) -> (8,8) = (8,8):(1,8)
// CHECK-LABEL: @reshape_split_1d_to_2d
// CHECK: nv_tensor_ir.transpose: #nv_tensor_ir.tensor_source<0, 0, "(8,8):(1,8)">
nv_tensor_ir.graph @reshape_split_1d_to_2d(%in: tensor<64xf32>) -> (tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8]>}) {
    %reshaped = reshape %in : tensor<64xf32> -> tensor<8x8xf32>
    %out = transpose %reshaped permutation = [1, 0] : tensor<8x8xf32> -> tensor<8x8xf32>
    results %out : tensor<8x8xf32>
}

// -----

// Split last dimension: (4,16) -> (4,8,2) = (4,8,2):(1,4,32)
// CHECK-LABEL: @reshape_split_last_dim
// CHECK: nv_tensor_ir.transpose: #nv_tensor_ir.tensor_source<0, 0, "(4,8,2):(1,4,32)">
nv_tensor_ir.graph @reshape_split_last_dim(%in: tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) -> (tensor<4x8x2xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4, 32]>}) {
    %transposed = transpose %in permutation = [1, 0] : tensor<4x16xf32> -> tensor<16x4xf32>
    %reshaped = reshape %transposed : tensor<16x4xf32> -> tensor<2x8x4xf32>
    %out = transpose %reshaped permutation = [2, 1, 0] : tensor<2x8x4xf32> -> tensor<4x8x2xf32>
    results %out : tensor<4x8x2xf32>
}

// -----

// Simple reshape: (2,3) -> (3,2) = (3,2):(1,3)
// CHECK-LABEL: @reshape_simple
// CHECK: nv_tensor_ir.transpose: #nv_tensor_ir.tensor_source<0, 0, "(3,2):(1,3)">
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
// CHECK: nv_tensor_ir.broadcast: #nv_tensor_ir.tensor_source<0, 0, "(8,16):(0,1)">
nv_tensor_ir.graph @broadcast_first_dim(%in: tensor<1x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [0, 1]>}) -> (tensor<8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8]>}) {
    %out = broadcast %in : tensor<1x16xf32> -> tensor<8x16xf32>
    results %out : tensor<8x16xf32>
}

// -----

// Broadcast last dimension: (16,1) -> (16,8) = (16,8):(1,0)
// CHECK-LABEL: @broadcast_last_dim
// CHECK: nv_tensor_ir.broadcast: #nv_tensor_ir.tensor_source<0, 0, "(16,8):(1,0)">
nv_tensor_ir.graph @broadcast_last_dim(%in: tensor<16x1xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 0]>}) -> (tensor<16x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 16]>}) {
    %out = broadcast %in : tensor<16x1xf32> -> tensor<16x8xf32>
    results %out : tensor<16x8xf32>
}

// -----

// Broadcast multiple dimensions: (1,1,16) -> (4,8,16) = (4,8,16):(0,0,1)
// CHECK-LABEL: @broadcast_multiple_dims
// CHECK: nv_tensor_ir.broadcast: #nv_tensor_ir.tensor_source<0, 0, "(4,8,16):(0,0,1)">
nv_tensor_ir.graph @broadcast_multiple_dims(%in: tensor<1x1x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [0, 0, 1]>}) -> (tensor<4x8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4, 32]>}) {
    %out = broadcast %in : tensor<1x1x16xf32> -> tensor<4x8x16xf32>
    results %out : tensor<4x8x16xf32>
}

// -----

// Broadcast middle dimension: (4,1,8) -> (4,16,8) = (4,16,8):(1,0,4)
// CHECK-LABEL: @broadcast_middle_dim
// CHECK: nv_tensor_ir.broadcast: #nv_tensor_ir.tensor_source<0, 0, "(4,16,8):(1,0,4)">
nv_tensor_ir.graph @broadcast_middle_dim(%in: tensor<4x1x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 0, 4]>}) -> (tensor<4x16x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4, 64]>}) {
    %out = broadcast %in : tensor<4x1x8xf32> -> tensor<4x16x8xf32>
    results %out : tensor<4x16x8xf32>
}

// -----

// A dynamic broadcast extent is logical and does not consume a runtime value
// from the static source tensor.
// CHECK-LABEL: @broadcast_static_to_dynamic
// CHECK: nv_tensor_ir.broadcast: #nv_tensor_ir.tensor_source<0, 0, "(?,32):(0,1)">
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
// CHECK: nv_tensor_ir.broadcast: #nv_tensor_ir.tensor_source<0, 0, "(?,?,32):(32,0,1)", [0]>
// CHECK: nv_tensor_ir.transpose: #nv_tensor_ir.tensor_source<0, 0, "(?,?,32):(0,32,1)", [0]>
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
// CHECK: nv_tensor_ir.transpose: #nv_tensor_ir.tensor_source<0, 0, "(16,4):(4,1)">
nv_tensor_ir.graph @transpose_2d(%in: tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) -> (tensor<16x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 16]>}) {
    %out = transpose %in permutation = [1, 0] : tensor<4x16xf32> -> tensor<16x4xf32>
    results %out : tensor<16x4xf32>
}

// -----

// 3D transpose: (2,4,8) -> (8,2,4) with permutation [2,0,1]
// C++ test: TensorSource::create("(2,4,(2,8))"_lay)->transpose({2, 0, 1})
// CHECK-LABEL: @transpose_3d
// CHECK: nv_tensor_ir.transpose: #nv_tensor_ir.tensor_source<0, 0, "(8,2,4):(8,1,2)">
nv_tensor_ir.graph @transpose_3d(%in: tensor<2x4x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2, 8]>}) -> (tensor<8x2x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8, 16]>}) {
    %out = transpose %in permutation = [2, 0, 1] : tensor<2x4x8xf32> -> tensor<8x2x4xf32>
    results %out : tensor<8x2x4xf32>
}

// -----

// 3D transpose reverse: (2,4,8) -> (8,4,2) with permutation [2,1,0]
// CHECK-LABEL: @transpose_3d_reverse
// CHECK: nv_tensor_ir.transpose: #nv_tensor_ir.tensor_source<0, 0, "(8,4,2):(8,2,1)">
nv_tensor_ir.graph @transpose_3d_reverse(%in: tensor<2x4x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2, 8]>}) -> (tensor<8x4x2xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8, 32]>}) {
    %out = transpose %in permutation = [2, 1, 0] : tensor<2x4x8xf32> -> tensor<8x4x2xf32>
    results %out : tensor<8x4x2xf32>
}

// -----

// Identity transpose (permutation [0,1]) - layout unchanged
// CHECK-LABEL: @transpose_identity
// CHECK: nv_tensor_ir.transpose: #nv_tensor_ir.tensor_source<0, 0, "(4,16):(1,4)">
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
// CHECK: nv_tensor_ir.slice: #nv_tensor_ir.tensor_source<0, 0, "(4):(1)">
nv_tensor_ir.graph @slice_contiguous(%in: tensor<16xf32>) -> (tensor<4xf32>) {
    %out = slice %in starts = [0] limits = [4] strides = [1] : tensor<16xf32> -> tensor<4xf32>
    results %out : tensor<4xf32>
}

// -----

// Slice with offset and stride: (16) -> (3) starting at 4, stride 2
// CHECK-LABEL: @slice_offset_and_stride
// CHECK: nv_tensor_ir.slice: #nv_tensor_ir.tensor_source<0, 4, "(3):(2)">
nv_tensor_ir.graph @slice_offset_and_stride(%in: tensor<16xf32>) -> (tensor<3xf32>) {
    %out = slice %in starts = [4] limits = [10] strides = [2] : tensor<16xf32> -> tensor<3xf32>
    results %out : tensor<3xf32>
}

// -----

// Multi-dimensional slice with offset
// CHECK-LABEL: @slice_multidim_offset
// CHECK: nv_tensor_ir.slice: #nv_tensor_ir.tensor_source<0, 33, "(4,5):(2,16)">
nv_tensor_ir.graph @slice_multidim_offset(%in: tensor<16x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 16]>}) -> (tensor<4x5xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) {
    %out = slice %in starts = [1, 2] limits = [9, 7] strides = [2, 1] : tensor<16x8xf32> -> tensor<4x5xf32>
    results %out : tensor<4x5xf32>
}

// -----

// Unit slice: result in single element (stride becomes 0)
// CHECK-LABEL: @slice_unit_result
// CHECK: nv_tensor_ir.slice: #nv_tensor_ir.tensor_source<0, 2, "(1):(0)">
nv_tensor_ir.graph @slice_unit_result(%in: tensor<8xf32>) -> (tensor<1xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [0]>}) {
    %out = slice %in starts = [2] limits = [3] strides = [1] : tensor<8xf32> -> tensor<1xf32>
    results %out : tensor<1xf32>
}

// -----

// 2D slice with strides in both dimensions
// CHECK-LABEL: @slice_2d_with_strides
// CHECK: nv_tensor_ir.slice: #nv_tensor_ir.tensor_source<0, 0, "(4,4):(2,16)">
nv_tensor_ir.graph @slice_2d_with_strides(%in: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8]>}) -> (tensor<4x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) {
    %out = slice %in starts = [0, 0] limits = [8, 8] strides = [2, 2] : tensor<8x8xf32> -> tensor<4x4xf32>
    results %out : tensor<4x4xf32>
}

// -----

// CHECK-LABEL: @slice_reshape_slice
// CHECK: nv_tensor_ir.slice: #nv_tensor_ir.tensor_source<0, 520, "(32,32):(1,64)">
// CHECK: nv_tensor_ir.slice: #nv_tensor_ir.tensor_source<0, 584, "((16,16)):((64,2))">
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
// CHECK: nv_tensor_ir.splat: #nv_tensor_ir.tensor_source<-1, 0, "(16):(0)">
nv_tensor_ir.graph @splat_1d(%val: f32) -> (tensor<16xf32>) {
    %out = splat %val : tensor<16xf32>
    results %out : tensor<16xf32>
}

// -----

// CHECK-LABEL: @splat_2d
// CHECK: nv_tensor_ir.splat: #nv_tensor_ir.tensor_source<-1, 0, "(4,16):(0,0)">
nv_tensor_ir.graph @splat_2d(%val: f32) -> (tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) {
    %out = splat %val : tensor<4x16xf32>
    results %out : tensor<4x16xf32>
}

// -----

// CHECK-LABEL: @splat_dynamic
// CHECK: nv_tensor_ir.splat: #nv_tensor_ir.tensor_source<-1, 0, "(?,1):(0,0)">
nv_tensor_ir.graph @splat_dynamic(%val: f32, %rows: index) -> (tensor<?x1xf32>) {
    %out = splat %val dynamic_dims(%rows) : tensor<?x1xf32>
    results %out : tensor<?x1xf32>
}

// -----

// CHECK-LABEL: @constant_op
// CHECK: nv_tensor_ir.constant: #nv_tensor_ir.tensor_source<-1, 0, "(16):(0)">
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
// CHECK: nv_tensor_ir.abs: #nv_tensor_ir.tensor_source<0, 0, "(4,16):(1,4)">
// CHECK: nv_tensor_ir.neg: #nv_tensor_ir.tensor_source<0, 0, "(4,16):(1,4)">
// CHECK: nv_tensor_ir.exp: #nv_tensor_ir.tensor_source<0, 0, "(4,16):(1,4)">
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

// Same input used twice - single TensorSourceAttr (not composite)
// CHECK-LABEL: @binary_same_input
// CHECK: nv_tensor_ir.add: #nv_tensor_ir.tensor_source<0, 0, "(4,16):(1,4)">
nv_tensor_ir.graph @binary_same_input(%in: tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) -> (tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) {
    %out = add %in, %in : tensor<4x16xf32>
    results %out : tensor<4x16xf32>
}

// -----

// Different inputs - creates CompositeSourceAttr
// CHECK-LABEL: @binary_different_inputs
// CHECK: nv_tensor_ir.add: #nv_tensor_ir.composite_source<#nv_tensor_ir.tensor_source<0, 0, "(4,16):(1,4)">, #nv_tensor_ir.tensor_source<1, 0, "(4,16):(1,4)">>
nv_tensor_ir.graph @binary_different_inputs(%a: tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>},
                                             %b: tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) -> (tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) {
    %out = add %a, %b : tensor<4x16xf32>
    results %out : tensor<4x16xf32>
}

// -----

// Transpose + original creates composite with different strides (same tensor_id)
// CHECK-LABEL: @transpose_and_original_composite
// CHECK: nv_tensor_ir.transpose: #nv_tensor_ir.tensor_source<0, 0, "(8,8):(8,1)">
// CHECK: nv_tensor_ir.add: #nv_tensor_ir.composite_source<#nv_tensor_ir.tensor_source<0, 0, "(8,8):(1,8)">, #nv_tensor_ir.tensor_source<0, 0, "(8,8):(8,1)">>
nv_tensor_ir.graph @transpose_and_original_composite(%in: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8]>}) -> (tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8]>}) {
    %transposed = transpose %in permutation = [1, 0] : tensor<8x8xf32> -> tensor<8x8xf32>
    %out = add %in, %transposed : tensor<8x8xf32>
    results %out : tensor<8x8xf32>
}

// -----

// Different slices of same input - composite with different offsets
// CHECK-LABEL: @slice_creates_composite_offsets
// CHECK: nv_tensor_ir.slice: #nv_tensor_ir.tensor_source<0, 0, "(8):(1)">
// CHECK: nv_tensor_ir.slice: #nv_tensor_ir.tensor_source<0, 8, "(8):(1)">
// CHECK: nv_tensor_ir.add: #nv_tensor_ir.composite_source<#nv_tensor_ir.tensor_source<0, 0, "(8):(1)">, #nv_tensor_ir.tensor_source<0, 8, "(8):(1)">>
nv_tensor_ir.graph @slice_creates_composite_offsets(%in: tensor<16xf32>) -> (tensor<8xf32>) {
    %first = slice %in starts = [0] limits = [8] strides = [1] : tensor<16xf32> -> tensor<8xf32>
    %second = slice %in starts = [8] limits = [16] strides = [1] : tensor<16xf32> -> tensor<8xf32>
    %out = add %first, %second : tensor<8xf32>
    results %out : tensor<8xf32>
}

// -----

// Splat combined with regular input
// CHECK-LABEL: @splat_with_input
// CHECK: nv_tensor_ir.splat: #nv_tensor_ir.tensor_source<-1, 0, "(4,16):(0,0)">
// CHECK: nv_tensor_ir.add: #nv_tensor_ir.composite_source<#nv_tensor_ir.tensor_source<0, 0, "(4,16):(1,4)">, #nv_tensor_ir.tensor_source<-1, 0, "(4,16):(0,0)">>
nv_tensor_ir.graph @splat_with_input(%in: tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}, %val: f32) -> (tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) {
    %splatted = splat %val : tensor<4x16xf32>
    %out = add %in, %splatted : tensor<4x16xf32>
    results %out : tensor<4x16xf32>
}

// -----

//===----------------------------------------------------------------------===//
// Composite source propagation through transformations
//===----------------------------------------------------------------------===//

// Composite through reshape - all sources reshaped
// CHECK-LABEL: @composite_through_reshape
// CHECK: nv_tensor_ir.add: #nv_tensor_ir.composite_source<
// CHECK: tensor.collapse_shape: #nv_tensor_ir.composite_source<#nv_tensor_ir.tensor_source<0, 0, "(64):(1)">, #nv_tensor_ir.tensor_source<1, 0, "(64):(1)">>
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
// CHECK: nv_tensor_ir.add: #nv_tensor_ir.composite_source<
// CHECK: nv_tensor_ir.transpose: #nv_tensor_ir.composite_source<#nv_tensor_ir.tensor_source<0, 0, "(16,4):(4,1)">, #nv_tensor_ir.tensor_source<1, 0, "(16,4):(4,1)">>
nv_tensor_ir.graph @composite_through_transpose(%a: tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>},
                                                 %b: tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) -> (tensor<16x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 16]>}) {
    %sum = add %a, %b : tensor<4x16xf32>
    %out = transpose %sum permutation = [1, 0] : tensor<4x16xf32> -> tensor<16x4xf32>
    results %out : tensor<16x4xf32>
}

// -----

// Composite through broadcast
// CHECK-LABEL: @composite_through_broadcast
// CHECK: nv_tensor_ir.add: #nv_tensor_ir.composite_source<
// CHECK: nv_tensor_ir.broadcast: #nv_tensor_ir.composite_source<#nv_tensor_ir.tensor_source<0, 0, "(8,16):(0,1)">, #nv_tensor_ir.tensor_source<1, 0, "(8,16):(0,1)">>
nv_tensor_ir.graph @composite_through_broadcast(%a: tensor<1x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [0, 1]>},
                                                 %b: tensor<1x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [0, 1]>}) -> (tensor<8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8]>}) {
    %sum = add %a, %b : tensor<1x16xf32>
    %out = broadcast %sum : tensor<1x16xf32> -> tensor<8x16xf32>
    results %out : tensor<8x16xf32>
}

// -----

// Composite through slice
// C++ test: TestComposite()->slice(...)
// CHECK-LABEL: @composite_through_slice
// CHECK: nv_tensor_ir.add: #nv_tensor_ir.composite_source<
// CHECK: nv_tensor_ir.slice: #nv_tensor_ir.composite_source<#nv_tensor_ir.tensor_source<0, 4, "(3):(2)">, #nv_tensor_ir.tensor_source<1, 4, "(3):(2)">>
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
// CHECK: tensor.expand_shape: #nv_tensor_ir.tensor_source<0, 0, "(8,8):(8,1)">
// CHECK: nv_tensor_ir.slice: #nv_tensor_ir.tensor_source<0, 0, "(4,4):(16,2)">
nv_tensor_ir.graph @chain_reshape_transpose_slice(%in: tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) -> (tensor<4x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) {
    %transposed = transpose %in permutation = [1, 0] : tensor<4x16xf32> -> tensor<16x4xf32>
    %1 = reshape %transposed : tensor<16x4xf32> -> tensor<8x8xf32>
    %2 = slice %1 starts = [0, 0] limits = [8, 8] strides = [2, 2] : tensor<8x8xf32> -> tensor<4x4xf32>
    results %2 : tensor<4x4xf32>
}

// -----

// Chain: multiple reshapes
// CHECK-LABEL: @chain_multiple_reshapes
// CHECK: tensor.expand_shape: #nv_tensor_ir.tensor_source<0, 0, "(8,8):(8,1)">
// CHECK: tensor.collapse_shape: #nv_tensor_ir.tensor_source<0, 0, "(64):(1)">
// CHECK: nv_tensor_ir.transpose: #nv_tensor_ir.tensor_source<0, 0, "(2,32):(1,2)">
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
// CHECK: nv_tensor_ir.add: #nv_tensor_ir.composite_source<
// CHECK: nv_tensor_ir.transpose: #nv_tensor_ir.composite_source<
// CHECK: tensor.expand_shape: #nv_tensor_ir.composite_source<#nv_tensor_ir.tensor_source<0, 0, "(8,8):(8,1)">, #nv_tensor_ir.tensor_source<1, 0, "(8,8):(8,1)">>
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

// Double transpose back to original - same layout so single TensorSourceAttr
// CHECK-LABEL: @diamond_double_transpose
// CHECK: nv_tensor_ir.transpose: #nv_tensor_ir.tensor_source<0, 0, "(16,8):(8,1)">
// CHECK: nv_tensor_ir.transpose: #nv_tensor_ir.tensor_source<0, 0, "(8,16):(1,8)">
// CHECK: nv_tensor_ir.add: #nv_tensor_ir.tensor_source<0, 0, "(8,16):(1,8)">
nv_tensor_ir.graph @diamond_double_transpose(%in: tensor<8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8]>}) -> (tensor<8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8]>}) {
    %transposed = transpose %in permutation = [1, 0] : tensor<8x16xf32> -> tensor<16x8xf32>
    %back = transpose %transposed permutation = [1, 0] : tensor<16x8xf32> -> tensor<8x16xf32>
    %out = add %in, %back : tensor<8x16xf32>
    results %out : tensor<8x16xf32>
}

// -----

// Two paths with same reshape - same layout so single TensorSourceAttr
// CHECK-LABEL: @diamond_two_reshape_paths
// CHECK: tensor.collapse_shape: #nv_tensor_ir.tensor_source<0, 0, "(64):(1)">
// CHECK: tensor.collapse_shape: #nv_tensor_ir.tensor_source<0, 0, "(64):(1)">
// CHECK: nv_tensor_ir.add: #nv_tensor_ir.tensor_source<0, 0, "(64):(1)">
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

// Three-input chain - composite grows
// CHECK-LABEL: @three_input_chain
// CHECK: nv_tensor_ir.add: #nv_tensor_ir.composite_source<#nv_tensor_ir.tensor_source<0, 0, "(16):(1)">, #nv_tensor_ir.tensor_source<1, 0, "(16):(1)">>
// CHECK: nv_tensor_ir.add: #nv_tensor_ir.composite_source<#nv_tensor_ir.tensor_source<0, 0, "(16):(1)">, #nv_tensor_ir.tensor_source<1, 0, "(16):(1)">, #nv_tensor_ir.tensor_source<2, 0, "(16):(1)">>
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
// CHECK: nv_tensor_ir.add: #nv_tensor_ir.composite_source<#nv_tensor_ir.tensor_source<0, 0, "(16):(1)">, #nv_tensor_ir.tensor_source<1, 0, "(16):(1)">>
// CHECK: nv_tensor_ir.add: #nv_tensor_ir.composite_source<#nv_tensor_ir.tensor_source<2, 0, "(16):(1)">, #nv_tensor_ir.tensor_source<3, 0, "(16):(1)">>
// CHECK: nv_tensor_ir.add: #nv_tensor_ir.composite_source<#nv_tensor_ir.tensor_source<0, 0, "(16):(1)">, #nv_tensor_ir.tensor_source<1, 0, "(16):(1)">, #nv_tensor_ir.tensor_source<2, 0, "(16):(1)">, #nv_tensor_ir.tensor_source<3, 0, "(16):(1)">>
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
// CHECK: nv_tensor_ir.transpose: #nv_tensor_ir.tensor_source<0, 0, "(8,4):(4,1)">
// CHECK: nv_tensor_ir.transpose: #nv_tensor_ir.tensor_source<1, 0, "(8,4):(1,8)">
// CHECK: nv_tensor_ir.add: #nv_tensor_ir.composite_source<#nv_tensor_ir.tensor_source<0, 0, "(8,4):(4,1)">, #nv_tensor_ir.tensor_source<1, 0, "(8,4):(1,8)">>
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
// CHECK: nv_tensor_ir.iota: #nv_tensor_ir.tensor_source<-1, 0, "(128):(1)">
nv_tensor_ir.graph @iota_1d() -> tensor<128xf32> {
    %out = iota dimension = 0 : tensor<128xf32>
    results %out : tensor<128xf32>
}

// -----

// CHECK-LABEL: @iota_2d_dim0
// CHECK: nv_tensor_ir.iota: #nv_tensor_ir.tensor_source<-1, 0, "(4,16):(1,0)">
nv_tensor_ir.graph @iota_2d_dim0() -> tensor<4x16xf32> {
    %out = iota dimension = 0 : tensor<4x16xf32>
    results %out : tensor<4x16xf32>
}

// -----

// CHECK-LABEL: @iota_2d_dim1
// CHECK: nv_tensor_ir.iota: #nv_tensor_ir.tensor_source<-1, 0, "(4,16):(0,1)">
nv_tensor_ir.graph @iota_2d_dim1() -> tensor<4x16xf32> {
    %out = iota dimension = 1 : tensor<4x16xf32>
    results %out : tensor<4x16xf32>
}

// -----

// CHECK-LABEL: @iota_with_input
// CHECK: nv_tensor_ir.iota: #nv_tensor_ir.tensor_source<-1, 0, "(4,16):(1,0)">
// CHECK: nv_tensor_ir.add: #nv_tensor_ir.composite_source<#nv_tensor_ir.tensor_source<0, 0, "(4,16):(16,1)">, #nv_tensor_ir.tensor_source<-1, 0, "(4,16):(1,0)">>
nv_tensor_ir.graph @iota_with_input(%in: tensor<4x16xf32>) -> tensor<4x16xf32> {
    %idx = iota dimension = 0 : tensor<4x16xf32>
    %out = add %in, %idx : tensor<4x16xf32>
    results %out : tensor<4x16xf32>
}

// -----

// iota followed by reshape, broadcast, and transpose.
// CHECK-LABEL: @iota_layout_modifying_ops
// CHECK: nv_tensor_ir.iota: #nv_tensor_ir.tensor_source<-1, 0, "(128):(1)">
// CHECK: nv_tensor_ir.transpose: #nv_tensor_ir.tensor_source<-1, 0, "(16,1,8):(1,0,16)">
// CHECK: nv_tensor_ir.broadcast: #nv_tensor_ir.tensor_source<-1, 0, "(16,4,8):(1,0,16)">
// CHECK: nv_tensor_ir.transpose: #nv_tensor_ir.tensor_source<-1, 0, "(8,4,16):(16,0,1)">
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
// CHECK: nv_tensor_ir.abs: #nv_tensor_ir.tensor_source<0, 0, "(?,32):(32,1)", [0]>
nv_tensor_ir.graph @dynamic_shape_default_stride(
    %in: tensor<?x32xf32>
) -> tensor<?x32xf32> {
    %out = abs %in : tensor<?x32xf32>
    results %out : tensor<?x32xf32>
}

// -----

// CHECK-LABEL: @dynamic_shape_explicit_stride
// CHECK: nv_tensor_ir.abs: #nv_tensor_ir.tensor_source<0, 0, "(32,?):(1,32)", [0]>
nv_tensor_ir.graph @dynamic_shape_explicit_stride(
    %in: tensor<32x?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 32]>}
) -> tensor<32x?xf32> {
    %out = abs %in : tensor<32x?xf32>
    results %out : tensor<32x?xf32>
}

// -----

// CHECK-LABEL: @dynamic_strides
// CHECK: nv_tensor_ir.abs: #nv_tensor_ir.tensor_source<0, 0, "(16,32):(?,?)", [0, 1]>
nv_tensor_ir.graph @dynamic_strides(
    %in: tensor<16x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, ?]>}
) -> tensor<16x32xf32> {
    %out = abs %in : tensor<16x32xf32>
    results %out : tensor<16x32xf32>
}

// -----

// CHECK-LABEL: @dynamic_shape_and_stride
// CHECK: nv_tensor_ir.abs: #nv_tensor_ir.tensor_source<0, 0, "(?,32):(1,?)", [0, 1]>
nv_tensor_ir.graph @dynamic_shape_and_stride(
    %in: tensor<?x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, ?]>}
) -> tensor<?x32xf32> {
    %out = abs %in : tensor<?x32xf32>
    results %out : tensor<?x32xf32>
}

// -----

// CHECK-LABEL: @reshape_dynamic_with_static_split
// CHECK: nv_tensor_ir.transpose: #nv_tensor_ir.tensor_source<0, 0, "(8,8,?):(1,8,?)", [0, 1]>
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
// CHECK: nv_tensor_ir.transpose: #nv_tensor_ir.tensor_source<0, 0, "(64,?):(1,?)", [0, 1]>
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
// CHECK: nv_tensor_ir.transpose: #nv_tensor_ir.tensor_source<0, 0, "(?,?):(32,1)", [1, 0]>
nv_tensor_ir.graph @transpose_dynamic_shape_only(
    %in: tensor<?x?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 32]>}
) -> tensor<?x?xf32> {
    %out = transpose %in permutation = [1, 0] : tensor<?x?xf32> -> tensor<?x?xf32>
    results %out : tensor<?x?xf32>
}

// -----

// CHECK-LABEL: @transpose_dynamic_stride_only
// CHECK: nv_tensor_ir.transpose: #nv_tensor_ir.tensor_source<0, 0, "(64,32):(?,?)", [1, 0]>
nv_tensor_ir.graph @transpose_dynamic_stride_only(
    %in: tensor<32x64xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, ?]>}
) -> tensor<64x32xf32> {
    %out = transpose %in permutation = [1, 0] : tensor<32x64xf32> -> tensor<64x32xf32>
    results %out : tensor<64x32xf32>
}

// -----

// CHECK-LABEL: @transpose_dynamic_shape_and_strides
// CHECK: nv_tensor_ir.transpose: #nv_tensor_ir.tensor_source<0, 0, "(?,?):(?,?)", [1, 0, 3, 2]>
nv_tensor_ir.graph @transpose_dynamic_shape_and_strides(
    %in: tensor<?x?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, ?]>}
) -> tensor<?x?xf32> {
    %out = transpose %in permutation = [1, 0] : tensor<?x?xf32> -> tensor<?x?xf32>
    results %out : tensor<?x?xf32>
}

// -----

// CHECK-LABEL: @transpose_dynamic_and_static_mixed
// CHECK: nv_tensor_ir.transpose: #nv_tensor_ir.tensor_source<0, 0, "(?,8,?,4,?,2):(?,8,?,2,?,1)", [2, 1, 0, 5, 4, 3]>
nv_tensor_ir.graph @transpose_dynamic_and_static_mixed(
    %in: tensor<2x?x4x?x8x?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, ?, 2, ?, 8, ?]>}
) -> tensor<?x8x?x4x?x2xf32> {
    %out = transpose %in permutation = [5, 4, 3, 2, 1, 0] : tensor<2x?x4x?x8x?xf32> -> tensor<?x8x?x4x?x2xf32>
    results %out : tensor<?x8x?x4x?x2xf32>
}

// -----

//===----------------------------------------------------------------------===//
// SliceOp on reduction and matmul results
//===----------------------------------------------------------------------===//

// The slice of the surviving dimension (uniform stride, whole source dimension)
// is pushed down to the reduced source: extent 8 -> 3, stride doubles, and the
// start moves the source offset by 1 * 16.
// CHECK-LABEL: @slice_reduce_spatial
// CHECK: nv_tensor_ir.slice: #nv_tensor_ir.reduction_source<"(4,3,(16)):(48,16,(1))", #nv_tensor_ir.tensor_source<0, 16, "(4,3,16):(128,32,1)">>
nv_tensor_ir.graph @slice_reduce_spatial(%in: tensor<4x8x16xf32>) -> (tensor<4x3xf32>) {
    %r = reduce(%in)<dimensions = [2], reduction_mode = <add>> : tensor<4x8x16xf32> -> tensor<4x8xf32>
    %out = slice %r starts = [0, 1] limits = [4, 7] strides = [1, 2] : tensor<4x8xf32> -> tensor<4x3xf32>
    results %out : tensor<4x3xf32>
}

// -----

// Slicing the LHS non-contracting dimension M slices only the LHS source and
// shrinks M (and the view strides above it) from 32 to 16.
// CHECK-LABEL: @slice_matmul_m
// CHECK: nv_tensor_ir.slice: #nv_tensor_ir.matmul_source<"(2,16,48,64):(49152,3072,64,1)", 2, 16, 48, 64, #nv_tensor_ir.tensor_source<0, 512, "(2,16,64):(2048,64,1)">, #nv_tensor_ir.tensor_source<1, 0, "(2,64,48):(3072,48,1)">>
nv_tensor_ir.graph @slice_matmul_m(%a: tensor<2x32x64xbf16>, %b: tensor<2x64x48xbf16>) -> (tensor<2x16x48xf32>) {
    %m = matmul(%a, %b) : (tensor<2x32x64xbf16>, tensor<2x64x48xbf16>) -> tensor<2x32x48xf32>
    %out = slice %m starts = [0, 8, 0] limits = [2, 24, 48] strides = [1, 1, 1] : tensor<2x32x48xf32> -> tensor<2x16x48xf32>
    results %out : tensor<2x16x48xf32>
}

// -----

// Slicing the batch dimension slices both operands; slicing N slices the RHS.
// The batch dimension becomes a unit dimension, which gets zero stride.
// CHECK-LABEL: @slice_matmul_batch_n
// CHECK: nv_tensor_ir.slice: #nv_tensor_ir.matmul_source<"(1,32,16,64):(0,1024,64,1)", 1, 32, 16, 64, #nv_tensor_ir.tensor_source<0, 2048, "(1,32,64):(0,64,1)">, #nv_tensor_ir.tensor_source<1, 3072, "(1,64,16):(0,48,3)">>
nv_tensor_ir.graph @slice_matmul_batch_n(%a: tensor<2x32x64xbf16>, %b: tensor<2x64x48xbf16>) -> (tensor<1x32x16xf32>) {
    %m = matmul(%a, %b) : (tensor<2x32x64xbf16>, tensor<2x64x48xbf16>) -> tensor<2x32x48xf32>
    %out = slice %m starts = [1, 0, 0] limits = [2, 32, 48] strides = [1, 1, 3] : tensor<2x32x48xf32> -> tensor<1x32x16xf32>
    results %out : tensor<1x32x16xf32>
}

// -----

// Slicing the batch dimension down to size 1 zeroes its view stride. A
// following slice of M must still resolve the LHS/RHS dimensions, even though
// the unit batch dimension no longer has a leaf with its expected stride.
// CHECK-LABEL: @slice_matmul_m_after_unit_batch
// CHECK: nv_tensor_ir.slice: #nv_tensor_ir.matmul_source<"(1,16,16,64):(0,1024,64,1)", 1, 16, 16, 64, #nv_tensor_ir.tensor_source<{{.*}}>, #nv_tensor_ir.tensor_source<{{.*}}>>
nv_tensor_ir.graph @slice_matmul_m_after_unit_batch(%a: tensor<2x32x64xbf16>, %b: tensor<2x64x48xbf16>) -> (tensor<1x16x16xf32>) {
    %m = matmul(%a, %b) : (tensor<2x32x64xbf16>, tensor<2x64x48xbf16>) -> tensor<2x32x48xf32>
    %s1 = slice %m starts = [1, 0, 0] limits = [2, 32, 48] strides = [1, 1, 3] : tensor<2x32x48xf32> -> tensor<1x32x16xf32>
    %out = slice %s1 starts = [0, 0, 0] limits = [1, 32, 16] strides = [1, 2, 1] : tensor<1x32x16xf32> -> tensor<1x16x16xf32>
    results %out : tensor<1x16x16xf32>
}

// -----

// CHECK-LABEL: @layout_unary_elementwise
// CHECK: nv_tensor_ir.abs: #nv_tensor_ir.tensor_source<0, 0, "(4,16):(16,1)">
nv_tensor_ir.graph @layout_unary_elementwise(%arg0: tensor<4x16xf32>) -> tensor<4x16xf32> {
    %result = abs %arg0 : tensor<4x16xf32>
    results %result : tensor<4x16xf32>
}

// -----

// CHECK-LABEL: @layout_binary_elementwise
// CHECK: nv_tensor_ir.add: #nv_tensor_ir.composite_source
// CHECK-SAME: #nv_tensor_ir.tensor_source<0, 0, "(4,16):(16,1)">
// CHECK-SAME: #nv_tensor_ir.tensor_source<1, 0, "(4,16):(16,1)">
nv_tensor_ir.graph @layout_binary_elementwise(%arg0: tensor<4x16xf32>,
                                              %arg1: tensor<4x16xf32>) -> tensor<4x16xf32> {
    %result = add %arg0, %arg1 : tensor<4x16xf32>
    results %result : tensor<4x16xf32>
}

// -----

// CHECK-LABEL: @layout_reshape
// CHECK: nv_tensor_ir.transpose: #nv_tensor_ir.tensor_source<0, 0, "((4,4),4):((1,16),4)">
nv_tensor_ir.graph @layout_reshape(%arg0: tensor<4x16xf32>) -> tensor<16x4xf32> {
    %transposed = transpose %arg0 permutation = [1, 0] : tensor<4x16xf32> -> tensor<16x4xf32>
    %reshaped = reshape %transposed : tensor<16x4xf32> -> tensor<4x16xf32>
    %result = transpose %reshaped permutation = [1, 0] : tensor<4x16xf32> -> tensor<16x4xf32>
    results %result : tensor<16x4xf32>
}

// -----

// CHECK-LABEL: @layout_broadcast
// CHECK: nv_tensor_ir.broadcast: #nv_tensor_ir.tensor_source<0, 0, "(8,16):(0,1)">
nv_tensor_ir.graph @layout_broadcast(%arg0: tensor<1x16xf32>) -> tensor<8x16xf32> {
    %result = broadcast %arg0 : tensor<1x16xf32> -> tensor<8x16xf32>
    results %result : tensor<8x16xf32>
}

// -----

// CHECK-LABEL: @layout_transpose
// CHECK: nv_tensor_ir.transpose: #nv_tensor_ir.tensor_source<0, 0, "(16,4):(1,16)">
nv_tensor_ir.graph @layout_transpose(%arg0: tensor<4x16xf32>) -> tensor<16x4xf32> {
    %result = transpose %arg0 permutation = [1, 0] : tensor<4x16xf32> -> tensor<16x4xf32>
    results %result : tensor<16x4xf32>
}

// -----

// CHECK-LABEL: @layout_slice
// CHECK: nv_tensor_ir.slice: #nv_tensor_ir.tensor_source<0, 8, "(10):(4)">
nv_tensor_ir.graph @layout_slice(%arg0: tensor<64xf32>) -> tensor<10xf32> {
    %result = slice %arg0 starts = [8] limits = [48] strides = [4] : tensor<64xf32> -> tensor<10xf32>
    results %result : tensor<10xf32>
}

// -----

// CHECK-LABEL: @layout_transpose_add
// CHECK: nv_tensor_ir.add: #nv_tensor_ir.composite_source
// CHECK-SAME: #nv_tensor_ir.tensor_source<0, 0, "(8,8):(8,1)">
// CHECK-SAME: #nv_tensor_ir.tensor_source<0, 0, "(8,8):(1,8)">
nv_tensor_ir.graph @layout_transpose_add(%arg0: tensor<8x8xf32>) -> tensor<8x8xf32> {
    %arg0_trans = transpose %arg0 permutation = [1, 0] : tensor<8x8xf32> -> tensor<8x8xf32>
    %result = add %arg0, %arg0_trans : tensor<8x8xf32>
    results %result : tensor<8x8xf32>
}

// -----

// CHECK-LABEL: @layout_a_plus_transpose_b_row_major
// CHECK: nv_tensor_ir.add: #nv_tensor_ir.composite_source
// CHECK-SAME: #nv_tensor_ir.tensor_source<0, 0, "(64,32):(32,1)">
// CHECK-SAME: #nv_tensor_ir.tensor_source<1, 0, "(64,32):(1,64)">
nv_tensor_ir.graph @layout_a_plus_transpose_b_row_major(
    %arg0: tensor<64x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [32, 1]>},
    %arg1: tensor<32x64xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [64, 1]>}) ->
    (tensor<64x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [32, 1]>}) {
  %t = transpose %arg1 permutation = [1, 0] : tensor<32x64xf32> -> tensor<64x32xf32>
  %add = add %arg0, %t : tensor<64x32xf32>
  results %add : tensor<64x32xf32>
}
