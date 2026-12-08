// RUN: tensor_ir-opt %s -tir-decompose-reshape -tir-bufferize '-test-layout-normalization=symbolic' -split-input-file -o /dev/null | FileCheck %s --check-prefix=SYMBOLIC
// RUN: tensor_ir-opt -tir-decompose-reshape -tir-bufferize -test-layout-normalization -split-input-file %s -o /dev/null | FileCheck %s
// RUN: tensor_ir-opt -tir-decompose-reshape -test-layout-normalization -split-input-file %s -o /dev/null | FileCheck %s

// Tests for the normalize() utility function.

//===----------------------------------------------------------------------===//
// tensor source normalization
//===----------------------------------------------------------------------===//

// Unit dimension with zero stride: (1) -> (1):(0)
// CHECK-LABEL: layout normalization for @normalize_unit_dimension
// CHECK: root = tensor_source<arg0, 0, "(1):(0)">
nv_tensor_ir.graph @normalize_unit_dimension(%in: tensor<1xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1]>}) -> (tensor<1xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1]>}) {
    %out = abs %in : tensor<1xf32>
    results %out : tensor<1xf32>
}

// -----

// A graph result with a dynamic stride has a symbolic destination view.
// CHECK-LABEL: layout normalization for @normalize_dynamic_output_stride
// CHECK: result 0 view = tensor_source<{{result0|arg1}}, 0, "(4,8):(?,1)">
// SYMBOLIC-LABEL: layout normalization for @normalize_dynamic_output_stride
// SYMBOLIC: result 0 view = tensor_source<arg1, 0, "(4,8):(s0,1)">
nv_tensor_ir.graph @normalize_dynamic_output_stride(%in: tensor<4x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) -> (tensor<4x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, 1]>}) {
    %out = abs %in : tensor<4x8xf32>
    results %out : tensor<4x8xf32>
}

// -----

// Join contiguous dimensions: (2,4) -> (8):(1)
// CHECK-LABEL: layout normalization for @normalize_join_dims
// CHECK: root = tensor_source<arg0, 0, "(2,4):(1,2)">
nv_tensor_ir.graph @normalize_join_dims(%in: tensor<2x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2]>}) -> (tensor<2x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2]>}) {
    %out = abs %in : tensor<2x4xf32>
    results %out : tensor<2x4xf32>
}

// -----

// 3D contiguous: (2,4,8) -> (64):(1)
// CHECK-LABEL: layout normalization for @normalize_3d_contiguous
// CHECK: root = tensor_source<arg0, 0, "(2,4,8):(1,2,8)">
nv_tensor_ir.graph @normalize_3d_contiguous(%in: tensor<2x4x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2, 8]>}) -> (tensor<2x4x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2, 8]>}) {
    %out = abs %in : tensor<2x4x8xf32>
    results %out : tensor<2x4x8xf32>
}

// -----

// Contiguous dimensions stay separate when their merged extent exceeds the
// int32 range.
// CHECK-LABEL: layout normalization for @normalize_keeps_int32_extents
// CHECK: root = tensor_source<arg0, 0, "(65536,65536):(65536,1)">
nv_tensor_ir.graph @normalize_keeps_int32_extents(%in: tensor<65536x65536xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [65536, 1]>}) -> (tensor<65536x65536xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [65536, 1]>}) {
    %out = abs %in : tensor<65536x65536xf32>
    results %out : tensor<65536x65536xf32>
}

// -----

// Transpose result normalized: (8,4) transposed from (4,8) -> normalized to contiguous
// The input (4,8):(1,4) becomes (8,4):(4,1) after transpose, which is contiguous
// CHECK-LABEL: layout normalization for @normalize_after_transpose
// CHECK: root = tensor_source<arg0, 0, "(8,4):(4,1)">
nv_tensor_ir.graph @normalize_after_transpose(%in: tensor<4x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) -> (tensor<8x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8]>}) {
    %out = transpose %in permutation = [1, 0] : tensor<4x8xf32> -> tensor<8x4xf32>
    results %out : tensor<8x4xf32>
}

// -----

// Broadcast dimensions preserved with zero stride
// CHECK-LABEL: layout normalization for @normalize_after_broadcast
// CHECK: root = tensor_source<arg0, 0, "(8,16):(0,1)">
nv_tensor_ir.graph @normalize_after_broadcast(%in: tensor<1x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>}) -> (tensor<8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8]>}) {
    %out = broadcast %in : tensor<1x16xf32> -> tensor<8x16xf32>
    results %out : tensor<8x16xf32>
}

// -----

// Slice with stride: non-unit stride preserved
// CHECK-LABEL: layout normalization for @normalize_after_slice_stride
// CHECK: root = tensor_source<arg0, 0, "(8):(2)">
nv_tensor_ir.graph @normalize_after_slice_stride(%in: tensor<16xf32>) -> (tensor<8xf32>) {
    %out = slice %in starts = [0] limits = [16] strides = [2] : tensor<16xf32> -> tensor<8xf32>
    results %out : tensor<8xf32>
}

// -----

// Offset preserved through normalization
// CHECK-LABEL: layout normalization for @normalize_preserves_offset
// CHECK: root = tensor_source<arg0, 4, "(8):(1)">
nv_tensor_ir.graph @normalize_preserves_offset(%in: tensor<16xf32>) -> (tensor<8xf32>) {
    %out = slice %in starts = [4] limits = [12] strides = [1] : tensor<16xf32> -> tensor<8xf32>
    results %out : tensor<8xf32>
}

// -----

//===----------------------------------------------------------------------===//
// composite source normalization
//===----------------------------------------------------------------------===//

// Composite with same contiguous layouts: both normalized to same shape
// CHECK-LABEL: layout normalization for @normalize_composite_same_layout
// CHECK: root = composite_source<tensor_source<arg0, 0, "(4,16):(1,4)">, tensor_source<arg1, 0, "(4,16):(1,4)">>
nv_tensor_ir.graph @normalize_composite_same_layout(%a: tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>},
                                                     %b: tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) -> (tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) {
    %out = add %a, %b : tensor<4x16xf32>
    results %out : tensor<4x16xf32>
}

// -----

// Composite with different strides (from transpose): coalesced where possible
// CHECK-LABEL: layout normalization for @normalize_composite_different_strides
// CHECK: root = composite_source<tensor_source<arg0, 0, "(8,8):(1,8)">, tensor_source<arg0, 0, "(8,8):(8,1)">>
nv_tensor_ir.graph @normalize_composite_different_strides(%in: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8]>}) -> (tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8]>}) {
    %transposed = transpose %in permutation = [1, 0] : tensor<8x8xf32> -> tensor<8x8xf32>
    %out = add %in, %transposed : tensor<8x8xf32>
    results %out : tensor<8x8xf32>
}

// -----

// Composite through reshape: both sources reshaped and normalized
// CHECK-LABEL: layout normalization for @normalize_composite_through_reshape
// CHECK: root = composite_source<tensor_source<arg0, 0, "(64):(1)">, tensor_source<arg1, 0, "(64):(1)">>
nv_tensor_ir.graph @normalize_composite_through_reshape(%a: tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>},
                                                         %b: tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) -> (tensor<64xf32>) {
    %sum = add %a, %b : tensor<4x16xf32>
    %transposed = transpose %sum permutation = [1, 0] : tensor<4x16xf32> -> tensor<16x4xf32>
    %out = reshape %transposed : tensor<16x4xf32> -> tensor<64xf32>
    results %out : tensor<64xf32>
}

// -----

// Composite with broadcast: unit dimension gets coalesced in add, broadcast preserves shape
// CHECK-LABEL: layout normalization for @normalize_composite_with_broadcast
// CHECK: root = composite_source<tensor_source<arg0, 0, "(8,16):(0,1)">, tensor_source<arg1, 0, "(8,16):(0,1)">>
nv_tensor_ir.graph @normalize_composite_with_broadcast(%a: tensor<1x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>},
                                                        %b: tensor<1x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>}) -> (tensor<8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8]>}) {
    %sum = add %a, %b : tensor<1x16xf32>
    %out = broadcast %sum : tensor<1x16xf32> -> tensor<8x16xf32>
    results %out : tensor<8x16xf32>
}

// -----

// Three inputs: all normalized together
// CHECK-LABEL: layout normalization for @normalize_three_inputs
// CHECK: root = composite_source<composite_source<tensor_source<arg0, 0, "(4,16):(1,4)">, tensor_source<arg1, 0, "(4,16):(1,4)">>, tensor_source<arg2, 0, "(4,16):(1,4)">>
nv_tensor_ir.graph @normalize_three_inputs(%a: tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>},
                                            %b: tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>},
                                            %c: tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) -> (tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) {
    %ab = add %a, %b : tensor<4x16xf32>
    %out = add %ab, %c : tensor<4x16xf32>
    results %out : tensor<4x16xf32>
}

// -----

// Splat with regular input: splat stride (0) preserved, regular normalized
// CHECK-LABEL: layout normalization for @normalize_splat_and_input
// CHECK: root = composite_source<tensor_source<arg0, 0, "(4,16):(1,4)">, tensor_source<synthetic, 0, "(4,16):(0,0)">>
nv_tensor_ir.graph @normalize_splat_and_input(%in: tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}, %val: f32) -> (tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) {
    %splatted = splat %val : tensor<4x16xf32>
    %out = add %in, %splatted : tensor<4x16xf32>
    results %out : tensor<4x16xf32>
}

// -----

// Matmul with scalar splat: matmul source and zero-stride scalar source are both preserved.
// CHECK-LABEL: layout normalization for @normalize_matmul_scalar_add
// CHECK: root = composite_source<domain_source<loops = [p0 = 64, p1 = 32, p2 = 64, r3 = 64], result = (p0, p1, p2), tensor_source<arg0, 0, "(64,32,64):(2048,64,1)">[p0, p1, r3], tensor_source<arg1, 0, "(64,64,64):(4096,64,1)">[p0, r3, p2]>, tensor_source<synthetic, 0, "(64,32,64):(0,0,0)">>
nv_tensor_ir.graph @normalize_matmul_scalar_add(
    %a: tensor<64x32x64xbf16> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [2048, 64, 1]>},
    %b: tensor<64x64x64xbf16> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [4096, 64, 1]>},
    %bias: bf16
) -> (tensor<64x32x64xbf16> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [2048, 64, 1]>}) {
    %matmul = matmul(%a, %b) : (tensor<64x32x64xbf16>, tensor<64x64x64xbf16>) -> tensor<64x32x64xf32>
    %splatted = splat %bias : tensor<64x32x64xbf16>
    %bias_f32 = convert %splatted : tensor<64x32x64xbf16> -> tensor<64x32x64xf32>
    %out_f32 = add %matmul, %bias_f32 : tensor<64x32x64xf32>
    %out = convert %out_f32 : tensor<64x32x64xf32> -> tensor<64x32x64xbf16>
    results %out : tensor<64x32x64xbf16>
}

// -----

// Iota with regular input: iota dim-0 stride (1,0) is preserved; input stays row-major.
// Unlike splat, iota's broadcast stride-0 dim prevents coalescing to 1D, so the
// common iteration space stays (4,16) rather than flat (64).
// CHECK-LABEL: layout normalization for @normalize_iota_and_input
// CHECK: root = composite_source<tensor_source<arg0, 0, "(4,16):(16,1)">, tensor_source<synthetic, 0, "(4,16):(1,0)">>
nv_tensor_ir.graph @normalize_iota_and_input(%in: tensor<4x16xf32>) -> tensor<4x16xf32> {
    %idx = iota dimension = 0 : tensor<4x16xf32>
    %out = add %in, %idx : tensor<4x16xf32>
    results %out : tensor<4x16xf32>
}

// -----

// Iota-only graph: synthetic source normalized to 1D iteration space
// CHECK-LABEL: layout normalization for @normalize_iota_only
// CHECK: root = tensor_source<synthetic, 0, "(128):(1)">
nv_tensor_ir.graph @normalize_iota_only() -> tensor<128xf32> {
    %out = iota dimension = 0 : tensor<128xf32>
    results %out : tensor<128xf32>
}

// -----

//===----------------------------------------------------------------------===//
// concatenation source normalization
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @normalize_concat_prime_left_dim
// CHECK: piece 0
// CHECK: root = segmented_source<dim = 0, tensor_source<arg0, 0, "(3,4,16):(1,3,12)">>
// CHECK: piece 1
// CHECK: root = segmented_source<dim = 0, tensor_source<arg1, 0, "(5,4,16):(1,5,20)">, [1]>
nv_tensor_ir.graph @normalize_concat_prime_left_dim(
        %in0: tensor<3x4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 3, 12]>},
        %in1: tensor<5x4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 5, 20]>}) -> (tensor<8x4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8, 32]>}) {
    %out = concatenate %in0, %in1 dimension = 0
        : (tensor<3x4x16xf32>, tensor<5x4x16xf32>) -> tensor<8x4x16xf32>
    results %out : tensor<8x4x16xf32>
}

// -----

// CHECK-LABEL: @normalize_concat_prime_middle_dim
// CHECK: piece 0
// CHECK: root = segmented_source<dim = 0, tensor_source<arg0, 0, "(2,4,3,16):(1,2,8,24)">>
// CHECK: piece 1
// CHECK: root = segmented_source<dim = 0, tensor_source<arg1, 0, "(2,4,5,16):(1,2,8,40)">, [1]>
nv_tensor_ir.graph @normalize_concat_prime_middle_dim(
        %in0: tensor<2x4x3x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2, 8, 24]>},
        %in1: tensor<2x4x5x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2, 8, 40]>}) -> (tensor<2x4x8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2, 8, 64]>}) {
    %out = concatenate %in0, %in1 dimension = 2
        : (tensor<2x4x3x16xf32>, tensor<2x4x5x16xf32>) -> tensor<2x4x8x16xf32>
    results %out : tensor<2x4x8x16xf32>
}

// -----

// CHECK-LABEL: @normalize_concat_prime_right_dim
// CHECK: piece 0
// CHECK: root = segmented_source<dim = 0, tensor_source<arg0, 0, "(4,16,3):(1,4,64)">>
// CHECK: piece 1
// CHECK: root = segmented_source<dim = 0, tensor_source<arg1, 0, "(4,16,5):(1,4,64)">, [1]>
nv_tensor_ir.graph @normalize_concat_prime_right_dim(
        %in0: tensor<4x16x3xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4, 64]>},
        %in1: tensor<4x16x5xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4, 64]>}) -> (tensor<4x16x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4, 64]>}) {
    %out = concatenate %in0, %in1 dimension = 2
        : (tensor<4x16x3xf32>, tensor<4x16x5xf32>) -> tensor<4x16x8xf32>
    results %out : tensor<4x16x8xf32>
}

// -----

// CHECK-LABEL: @normalize_concat_prime_not_coalesced
// CHECK: piece 0
// CHECK: root = segmented_source<dim = 0, tensor_source<arg0, 0, "(4,8,5):(1,20,4)">>
// CHECK: piece 1
// CHECK: root = segmented_source<dim = 0, tensor_source<arg1, 0, "(8,4,7):(1,56,8)">, [1]>
nv_tensor_ir.graph @normalize_concat_prime_not_coalesced(
        %in0: tensor<4x5x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4, 20]>},
        %in1: tensor<8x7x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8, 56]>}) -> (tensor<32x12xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 32]>}) {
    %transpose0 = transpose %in0 permutation = [1, 0, 2] : tensor<4x5x8xf32> -> tensor<5x4x8xf32>
    %reshaped0 = reshape %transpose0 : tensor<5x4x8xf32> -> tensor<5x32xf32>
    %reshape0 = transpose %reshaped0 permutation = [1, 0] : tensor<5x32xf32> -> tensor<32x5xf32>
    %transpose1 = transpose %in1 permutation = [1, 0, 2] : tensor<8x7x4xf32> -> tensor<7x8x4xf32>
    %reshaped1 = reshape %transpose1 : tensor<7x8x4xf32> -> tensor<7x32xf32>
    %reshape1 = transpose %reshaped1 permutation = [1, 0] : tensor<7x32xf32> -> tensor<32x7xf32>
    %out = concatenate %reshape0, %reshape1 dimension = 1
        : (tensor<32x5xf32>, tensor<32x7xf32>) -> tensor<32x12xf32>
    results %out : tensor<32x12xf32>
}

// -----

// CHECK-LABEL: @normalize_concat_divisible_left_dim
// CHECK: piece 0
// CHECK: root = segmented_source<dim = 0, tensor_source<arg0, 0, "(4,4,16):(1,4,16)">>
// CHECK: piece 1
// CHECK: root = segmented_source<dim = 0, tensor_source<arg1, 0, "(12,4,16):(1,12,48)">, [1]>
nv_tensor_ir.graph @normalize_concat_divisible_left_dim(
        %in0: tensor<4x4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4, 16]>},
        %in1: tensor<12x4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 12, 48]>}) -> (tensor<16x4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 16, 64]>}) {
    %out = concatenate %in0, %in1 dimension = 0
        : (tensor<4x4x16xf32>, tensor<12x4x16xf32>) -> tensor<16x4x16xf32>
    results %out : tensor<16x4x16xf32>
}

// -----

// CHECK-LABEL: @normalize_concat_divisible_middle_dim
// CHECK: piece 0
// CHECK: root = segmented_source<dim = 0, tensor_source<arg0, 0, "(8,4,16):(1,8,32)">>
// CHECK: piece 1
// CHECK: root = segmented_source<dim = 0, tensor_source<arg1, 0, "(8,12,16):(1,8,96)">, [1]>
nv_tensor_ir.graph @normalize_concat_divisible_middle_dim(
        %in0: tensor<8x4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8, 32]>},
        %in1: tensor<8x12x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8, 96]>}) -> (tensor<8x16x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8, 128]>}) {
    %out = concatenate %in0, %in1 dimension = 1
        : (tensor<8x4x16xf32>, tensor<8x12x16xf32>) -> tensor<8x16x16xf32>
    results %out : tensor<8x16x16xf32>
}

// -----

// CHECK-LABEL: @normalize_concat_divisible_right_dim
// CHECK: piece 0
// CHECK: root = segmented_source<dim = 0, tensor_source<arg0, 0, "(4,16,4):(1,4,64)">>
// CHECK: piece 1
// CHECK: root = segmented_source<dim = 0, tensor_source<arg1, 0, "(4,16,12):(1,4,64)">, [1]>
nv_tensor_ir.graph @normalize_concat_divisible_right_dim(
        %in0: tensor<4x16x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4, 64]>},
        %in1: tensor<4x16x12xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4, 64]>}) -> (tensor<4x16x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4, 64]>}) {
    %out = concatenate %in0, %in1 dimension = 2
        : (tensor<4x16x4xf32>, tensor<4x16x12xf32>) -> tensor<4x16x16xf32>
    results %out : tensor<4x16x16xf32>
}

// -----

// CHECK-LABEL: @normalize_concat_divisible_fragmented_dim
// CHECK: piece 0
// CHECK: root = segmented_source<dim = 0, tensor_source<arg0, 0, "(8,2,2):(1,64,8)">>
// CHECK: piece 1
// CHECK: root = segmented_source<dim = 0, tensor_source<arg1, 0, "(8,6,2):(1,32,8)">, [1]>
nv_tensor_ir.graph @normalize_concat_divisible_fragmented_dim(
        %in0: tensor<16x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 16]>},
        %in1: tensor<16x12xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 16]>}) -> (tensor<8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8]>}) {
    %slice0 = slice %in0 starts = [0, 0] limits = [16, 8] strides = [1, 4] : tensor<16x8xf32> -> tensor<16x2xf32>
    %transposed0 = transpose %slice0 permutation = [1, 0] : tensor<16x2xf32> -> tensor<2x16xf32>
    %reshaped0 = reshape %transposed0 : tensor<2x16xf32> -> tensor<4x8xf32>
    %reshape0 = transpose %reshaped0 permutation = [1, 0] : tensor<4x8xf32> -> tensor<8x4xf32>
    %slice1 = slice %in1 starts = [0, 0] limits = [16, 12] strides = [1, 2] : tensor<16x12xf32> -> tensor<16x6xf32>
    %transposed1 = transpose %slice1 permutation = [1, 0] : tensor<16x6xf32> -> tensor<6x16xf32>
    %reshaped1 = reshape %transposed1 : tensor<6x16xf32> -> tensor<12x8xf32>
    %reshape1 = transpose %reshaped1 permutation = [1, 0] : tensor<12x8xf32> -> tensor<8x12xf32>
    %out = concatenate %reshape0, %reshape1 dimension = 1
        : (tensor<8x4xf32>, tensor<8x12xf32>) -> tensor<8x16xf32>
    results %out : tensor<8x16xf32>
}

// -----

//===----------------------------------------------------------------------===//
// reduction domain normalization
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @normalize_reduce_single_dim_first
// CHECK: root = domain_source<loops = [p0 = 8, p1 = 16, r2 = 4], result = (p0, p1), tensor_source<arg0, 0, "(8,16,4):(4,32,1)">[p0, p1, r2]>
nv_tensor_ir.graph @normalize_reduce_single_dim_first(
        %in: tensor<4x8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4, 32]>}) -> (tensor<1x8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [128, 1, 8]>}) {
    %out = reduce(%in)<dimensions = [0], reduction_mode = <add>> : tensor<4x8x16xf32> -> tensor<1x8x16xf32>
    results %out : tensor<1x8x16xf32>
}

// -----

// CHECK-LABEL: @normalize_reduce_single_dim_middle
// CHECK: root = domain_source<loops = [p0 = 4, p1 = 16, r2 = 8], result = (p0, p1), tensor_source<arg0, 0, "(4,16,8):(1,32,4)">[p0, p1, r2]>
nv_tensor_ir.graph @normalize_reduce_single_dim_middle(
        %in: tensor<4x8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4, 32]>}) -> (tensor<4x1x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 64, 4]>}) {
    %out = reduce(%in)<dimensions = [1], reduction_mode = <add>> : tensor<4x8x16xf32> -> tensor<4x1x16xf32>
    results %out : tensor<4x1x16xf32>
}

// -----

// CHECK-LABEL: @normalize_reduce_single_dim_last
// CHECK: root = domain_source<loops = [p0 = 4, p1 = 8, r2 = 16], result = (p0, p1), tensor_source<arg0, 0, "(4,8,16):(1,4,32)">[p0, p1, r2]>
nv_tensor_ir.graph @normalize_reduce_single_dim_last(
        %in: tensor<4x8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4, 32]>}) -> (tensor<4x8x1xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4, 32]>}) {
    %out = reduce(%in)<dimensions = [2], reduction_mode = <add>> : tensor<4x8x16xf32> -> tensor<4x8x1xf32>
    results %out : tensor<4x8x1xf32>
}

// -----

// CHECK-LABEL: @normalize_reduce_multiple_dims_adjacent
// CHECK: root = domain_source<loops = [p0 = 16, p1 = 32, p2 = 64, r3 = 4, r4 = 8], result = (p0, p1, p2), tensor_source<arg0, 0, "(16,32,64,4,8):(32,512,16384,1,4)">[p0, p1, p2, r3, r4]>
nv_tensor_ir.graph @normalize_reduce_multiple_dims_adjacent(
        %in: tensor<4x8x16x32x64xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4, 32, 512, 16384]>}) -> (tensor<1x1x16x32x64xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [32768, 32768, 1, 16, 512]>}) {
    %out = reduce(%in)<dimensions = [0, 1], reduction_mode = <add>> : tensor<4x8x16x32x64xf32> -> tensor<1x1x16x32x64xf32>
    results %out : tensor<1x1x16x32x64xf32>
}

// -----

// CHECK-LABEL: @normalize_reduce_multiple_dims_two
// CHECK: root = domain_source<loops = [p0 = 4, p1 = 16, p2 = 64, r3 = 8, r4 = 32], result = (p0, p1, p2), tensor_source<arg0, 0, "(4,16,64,8,32):(1,32,16384,4,512)">[p0, p1, p2, r3, r4]>
nv_tensor_ir.graph @normalize_reduce_multiple_dims_two(
        %in: tensor<4x8x16x32x64xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4, 32, 512, 16384]>}) -> (tensor<4x1x16x1x64xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4096, 4, 4096, 64]>}) {
    %out = reduce(%in)<dimensions = [1, 3], reduction_mode = <add>> : tensor<4x8x16x32x64xf32> -> tensor<4x1x16x1x64xf32>
    results %out : tensor<4x1x16x1x64xf32>
}

// -----

// CHECK-LABEL: @normalize_reduce_multiple_dims_three
// CHECK: root = domain_source<loops = [p0 = 8, p1 = 32, r2 = 4, r3 = 16, r4 = 64], result = (p0, p1), tensor_source<arg0, 0, "(8,32,4,16,64):(4,512,1,32,16384)">[p0, p1, r2, r3, r4]>
nv_tensor_ir.graph @normalize_reduce_multiple_dims_three(
        %in: tensor<4x8x16x32x64xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4, 32, 512, 16384]>}) -> (tensor<1x8x1x32x1xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [256, 1, 256, 8, 256]>}) {
    %out = reduce(%in)<dimensions = [0, 2, 4], reduction_mode = <add>> : tensor<4x8x16x32x64xf32> -> tensor<1x8x1x32x1xf32>
    results %out : tensor<1x8x1x32x1xf32>
}

// -----

// CHECK-LABEL: @normalize_reduce_broadcast_dim_first
// CHECK: root = domain_source<loops = [p0 = 64, p1 = 32, p2 = 8, p3 = 2, r4 = 4, r5 = 16], result = (p0, p1, p2, p3), tensor_source<arg0, 0, "(32,8,2,4,16):(1024,8,1,2,64)">[p1, p2, p3, r4, r5]>
nv_tensor_ir.graph @normalize_reduce_broadcast_dim_first(
        %in: tensor<2x4x8x16x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2, 8, 64, 1024]>}) -> (tensor<64x512xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 64]>}) {
    %reduce = reduce(%in)<dimensions = [1, 3], reduction_mode = <add>> : tensor<2x4x8x16x32xf32> -> tensor<2x1x8x1x32xf32>
    %transposed = transpose %reduce permutation = [4, 3, 2, 1, 0] : tensor<2x1x8x1x32xf32> -> tensor<32x1x8x1x2xf32>
    %reshaped = reshape %transposed : tensor<32x1x8x1x2xf32> -> tensor<512x1xf32>
    %reshape = transpose %reshaped permutation = [1, 0] : tensor<512x1xf32> -> tensor<1x512xf32>
    %broadcast = broadcast %reshape : tensor<1x512xf32> -> tensor<64x512xf32>
    results %broadcast : tensor<64x512xf32>
}

// -----

// CHECK-LABEL: @normalize_reduce_broadcast_dim_last
// CHECK: root = domain_source<loops = [p0 = 32, p1 = 8, p2 = 2, p3 = 64, r4 = 4, r5 = 16], result = (p0, p1, p2, p3), tensor_source<arg0, 0, "(32,8,2,4,16):(1024,8,1,2,64)">[p0, p1, p2, r4, r5]>
nv_tensor_ir.graph @normalize_reduce_broadcast_dim_last(
        %in: tensor<2x4x8x16x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2, 8, 64, 1024]>}) -> (tensor<512x64xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 512]>}) {
    %reduce = reduce(%in)<dimensions = [1, 3], reduction_mode = <add>> : tensor<2x4x8x16x32xf32> -> tensor<2x1x8x1x32xf32>
    %transposed = transpose %reduce permutation = [4, 3, 2, 1, 0] : tensor<2x1x8x1x32xf32> -> tensor<32x1x8x1x2xf32>
    %reshaped = reshape %transposed : tensor<32x1x8x1x2xf32> -> tensor<1x512xf32>
    %reshape = transpose %reshaped permutation = [1, 0] : tensor<1x512xf32> -> tensor<512x1xf32>
    %broadcast = broadcast %reshape : tensor<512x1xf32> -> tensor<512x64xf32>
    results %broadcast : tensor<512x64xf32>
}

// -----

// CHECK-LABEL: @normalize_reduce_broadcast_dim_boundary
// CHECK: root = domain_source<loops = [p0 = 2, p1 = 4, p2 = 8, p3 = 16, p4 = 32, r5 = 4, r6 = 16], result = (p0, p1, p2, p3, p4), tensor_source<arg0, 0, "(2,8,32,4,16):(1,8,1024,2,64)">[p0, p2, p4, r5, r6]>
nv_tensor_ir.graph @normalize_reduce_broadcast_dim_boundary(
        %in: tensor<2x4x8x16x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2, 8, 64, 1024]>}) -> (tensor<2x4x8x16x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2, 8, 64, 1024]>}) {
    %reduce = reduce(%in)<dimensions = [1, 3], reduction_mode = <add>> : tensor<2x4x8x16x32xf32> -> tensor<2x1x8x1x32xf32>
    %broadcast = broadcast %reduce : tensor<2x1x8x1x32xf32> -> tensor<2x4x8x16x32xf32>
    results %broadcast : tensor<2x4x8x16x32xf32>
}

// -----

// CHECK-LABEL: @normalize_reduce_broadcast_split_one
// CHECK: root = domain_source<loops = [p0 = 4, p1 = 2, p2 = 16, p3 = 32, p4 = 2, r5 = 4, r6 = 16], result = (p0, p1, p2, p3, p4), tensor_source<arg0, 0, "(4,2,32,2,4,16):(8,1,1024,32,2,64)">[p0, p1, p3, p4, r5, r6]>
nv_tensor_ir.graph @normalize_reduce_broadcast_split_one(
        %in: tensor<2x4x8x16x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2, 8, 64, 1024]>}) -> (tensor<8x16x64xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8, 128]>}) {
    %reduce = reduce(%in)<dimensions = [1, 3], reduction_mode = <add>> : tensor<2x4x8x16x32xf32> -> tensor<2x1x8x1x32xf32>
    %transposed = transpose %reduce permutation = [4, 3, 2, 1, 0] : tensor<2x1x8x1x32xf32> -> tensor<32x1x8x1x2xf32>
    %reshaped = reshape %transposed : tensor<32x1x8x1x2xf32> -> tensor<64x1x8xf32>
    %reshape = transpose %reshaped permutation = [2, 1, 0] : tensor<64x1x8xf32> -> tensor<8x1x64xf32>
    %broadcast = broadcast %reshape : tensor<8x1x64xf32> -> tensor<8x16x64xf32>
    results %broadcast : tensor<8x16x64xf32>
}

// -----

// CHECK-LABEL: @normalize_reduce_broadcast_split_many
// CHECK: root = domain_source<loops = [p0 = 3, p1 = 2, p2 = 2, p3 = 5, p4 = 4, p5 = 4, p6 = 7, p7 = 8, p8 = 9, r9 = 4, r10 = 16], result = (p0, p1, p2, p3, p4, p5, p6, p7, p8), tensor_source<arg0, 0, "(2,2,4,4,8,4,16):(8,1,1024,16,4096,2,64)">[p1, p2, p4, p5, p7, r9, r10]>
nv_tensor_ir.graph @normalize_reduce_broadcast_split_many(
        %in: tensor<2x4x8x16x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2, 8, 64, 1024]>}) -> (tensor<3x4x5x16x7x8x9xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 3, 12, 60, 960, 6720, 53760]>}) {
    %reduce = reduce(%in)<dimensions = [1, 3], reduction_mode = <add>> : tensor<2x4x8x16x32xf32> -> tensor<2x1x8x1x32xf32>
    %transposed = transpose %reduce permutation = [4, 3, 2, 1, 0] : tensor<2x1x8x1x32xf32> -> tensor<32x1x8x1x2xf32>
    %reshaped = reshape %transposed : tensor<32x1x8x1x2xf32> -> tensor<1x8x1x16x1x4x1xf32>
    %reshape = transpose %reshaped permutation = [6, 5, 4, 3, 2, 1, 0] : tensor<1x8x1x16x1x4x1xf32> -> tensor<1x4x1x16x1x8x1xf32>
    %broadcast = broadcast %reshape : tensor<1x4x1x16x1x8x1xf32> -> tensor<3x4x5x16x7x8x9xf32>
    results %broadcast : tensor<3x4x5x16x7x8x9xf32>
}

// -----

// CHECK-LABEL: @normalize_reduce_unit_full
// CHECK: root = domain_source<loops = [r0 = 64], result = (1), tensor_source<arg0, 0, "(64):(1)">[r0]>
nv_tensor_ir.graph @normalize_reduce_unit_full(
        %in: tensor<1x64xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [64, 1]>}) -> (tensor<1x1xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 1]>}) {
    %out = reduce(%in)<dimensions = [1], reduction_mode = <add>> : tensor<1x64xf32> -> tensor<1x1xf32>
    results %out : tensor<1x1xf32>
}

// -----

// CHECK-LABEL: @normalize_reduce_unit_trivial
// CHECK: root = domain_source<loops = [p0 = 32], result = (p0), tensor_source<arg0, 0, "(32):(1)">[p0]>
nv_tensor_ir.graph @normalize_reduce_unit_trivial(
        %in: tensor<32x1xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 32]>}) -> (tensor<32x1xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 32]>}) {
    %out = reduce(%in)<dimensions = [1], reduction_mode = <add>> : tensor<32x1xf32> -> tensor<32x1xf32>
    results %out : tensor<32x1xf32>
}

// -----

// The reduction loops merge because the source accesses them contiguously; the
// parallel loops stay separate because of the padded outer stride.
// CHECK-LABEL: @normalize_reduce_padded_parallel
// CHECK: root = domain_source<loops = [p0 = 2, p1 = 3, r2 = 20], result = (p0, p1), tensor_source<arg0, 0, "(2,3,20):(100,20,1)">[p0, p1, r2]>
nv_tensor_ir.graph @normalize_reduce_padded_parallel(
        %in: tensor<2x3x4x5xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [100, 20, 5, 1]>}) -> (tensor<2x3xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [3, 1]>}) {
    %out = reduce(%in)<dimensions = [2, 3], reduction_mode = <add>> : tensor<2x3x4x5xf32> -> tensor<2x3xf32>
    results %out : tensor<2x3xf32>
}

// -----

// The canonical source order puts the parallel loop first and the reduction
// loops last. The layout accesses the reduction loops contiguously in that
// order, so they merge although the parallel loop separates them in the input.
// CHECK-LABEL: @normalize_reduce_interleaved
// CHECK: root = domain_source<loops = [p0 = 3, r1 = 32], result = (p0), tensor_source<arg0, 0, "(3,32):(32,1)">[p0, r1]>
nv_tensor_ir.graph @normalize_reduce_interleaved(
        %in: tensor<4x3x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 32, 1]>}) -> (tensor<3xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1]>}) {
    %out = reduce(%in)<dimensions = [0, 2], reduction_mode = <add>> : tensor<4x3x8xf32> -> tensor<3xf32>
    results %out : tensor<3xf32>
}

// -----

// The inputs of a reduce_ud share one loop list, which every input refines:
// %x alone would merge the parallel loops, but %w keeps them apart.
// CHECK-LABEL: @normalize_reduce_ud_refines_inputs
// CHECK: root = domain_source<loops = [p0 = 4, p1 = 8, r2 = 16], result = (p0, p1), tensor_source<arg0, 0, "(4,8,16):(128,16,1)">[p0, p1, r2], tensor_source<arg1, 0, "(4,8,16):(16,64,1)">[p0, p1, r2]>
nv_tensor_ir.graph @normalize_reduce_ud_refines_inputs(
        %x: tensor<4x8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [128, 16, 1]>},
        %w: tensor<4x8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 64, 1]>}) -> (tensor<4x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}, tensor<4x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
    %sum:2 = reduce_ud(%x, %w)<
        dimensions = [2], identity = [0.0 : f32, 0.0 : f32]>
        (%lhs0: f32, %lhs1: f32, %rhs0: f32, %rhs1: f32) {
      %sum0 = arith.addf %lhs0, %rhs0 : f32
      %sum1 = arith.addf %lhs1, %rhs1 : f32
      nv_tensor_ir.yield %sum0, %sum1 : f32, f32
    } : tensor<4x8x16xf32>, tensor<4x8x16xf32> -> tensor<4x8xf32>, tensor<4x8xf32>
    results %sum#0, %sum#1 : tensor<4x8xf32>, tensor<4x8xf32>
}

// -----

//===----------------------------------------------------------------------===//
// contraction domain normalization
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @normalize_matmul_no_batch
// CHECK: root = domain_source<loops = [p0 = 4, p1 = 8, r2 = 16], result = (p0, p1), tensor_source<arg0, 0, "(4,16):(1,4)">[p0, r2], tensor_source<arg1, 0, "(16,8):(1,16)">[r2, p1]>
nv_tensor_ir.graph @normalize_matmul_no_batch(
        %in0: tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>},
        %in1: tensor<16x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 16]>}) -> (tensor<4x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) {
    %matmul = matmul(%in0, %in1) : (tensor<4x16xf32>, tensor<16x8xf32>) -> tensor<4x8xf32>
    results %matmul : tensor<4x8xf32>
}

// -----

// Adjacent loops of one role merge: the two lhs free loops and the two
// reduction loops.
// CHECK-LABEL: @normalize_contraction_merges_roles
// CHECK: root = domain_source<loops = [p0 = 6, p1 = 5, r2 = 32], result = (p0, p1), tensor_source<arg0, 0, "(6,32):(32,1)">[p0, r2], tensor_source<arg1, 0, "(32,5):(5,1)">[r2, p1]>
nv_tensor_ir.graph @normalize_contraction_merges_roles(
        %a: tensor<2x3x4x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [96, 32, 8, 1]>},
        %b: tensor<4x8x5xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [40, 5, 1]>}) -> (tensor<2x3x5xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [15, 5, 1]>}) {
    %out = contraction(%a, %b) maps (m0, m1, n, k0, k1) -> (m0, m1, k0, k1), (k0, k1, n), (m0, m1, n) : (tensor<2x3x4x8xf32>, tensor<4x8x5xf32>) -> tensor<2x3x5xf32>
    results %out : tensor<2x3x5xf32>
}

// -----

// Reduction loops follow their lhs order, in which both operands access them
// contiguously, so they merge.
// CHECK-LABEL: @normalize_contraction_lhs_reduction_order
// CHECK: root = domain_source<loops = [p0 = 4, p1 = 16, r2 = 16], result = (p0, p1), tensor_source<arg0, 0, "(4,16):(16,1)">[p0, r2], tensor_source<arg1, 0, "(16,16):(16,1)">[r2, p1]>
nv_tensor_ir.graph @normalize_contraction_lhs_reduction_order(
        %a: tensor<4x2x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 8, 1]>},
        %b: tensor<2x8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [128, 16, 1]>}) -> (tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>}) {
    %out = contraction(%a, %b) maps (m, n, k0, k1) -> (m, k1, k0), (k1, k0, n), (m, n) : (tensor<4x2x8xf32>, tensor<2x8x16xf32>) -> tensor<4x16xf32>
    results %out : tensor<4x16xf32>
}

// -----

// Matmul operands retain the normalized reduction domain, with the reduced
// dimension moved after the non-reduced dimensions.
// CHECK-LABEL: @normalize_matmul_lhs_reduction
// CHECK-NEXT: iteration_space = (8, 32)
// CHECK-NEXT: root = domain_source<loops = [p0 = 8, p1 = 32, r2 = 16], result = (p0, p1), domain_source<loops = [p0 = 8, p1 = 16, r2 = 4], result = (p0, p1), tensor_source<arg0, 0, "(8,16,4):(16,1,128)">[p0, p1, r2]>[p0, r2], tensor_source<arg1, 0, "(16,32):(32,1)">[r2, p1]>
nv_tensor_ir.graph @normalize_matmul_lhs_reduction(
        %values: tensor<4x8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [128, 16, 1]>},
        %rhs: tensor<16x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [32, 1]>}) -> (tensor<8x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [32, 1]>}) {
    %reduced = reduce(%values)<dimensions = [0], reduction_mode = <add>> : tensor<4x8x16xf32> -> tensor<1x8x16xf32>
    %lhs = reshape %reduced : tensor<1x8x16xf32> -> tensor<8x16xf32>
    %matmul = matmul(%lhs, %rhs) : (tensor<8x16xf32>, tensor<16x32xf32>) -> tensor<8x32xf32>
    results %matmul : tensor<8x32xf32>
}

// -----

// CHECK-LABEL: @normalize_matmul_rhs_reduction
// CHECK-NEXT: iteration_space = (8, 32)
// CHECK-NEXT: root = domain_source<loops = [p0 = 8, p1 = 32, r2 = 16], result = (p0, p1), tensor_source<arg0, 0, "(8,16):(16,1)">[p0, r2], domain_source<loops = [p0 = 16, p1 = 32, r2 = 4], result = (p0, p1), tensor_source<arg1, 0, "(16,32,4):(32,1,512)">[p0, p1, r2]>[r2, p1]>
nv_tensor_ir.graph @normalize_matmul_rhs_reduction(
        %lhs: tensor<8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>},
        %values: tensor<4x16x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [512, 32, 1]>}) -> (tensor<8x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [32, 1]>}) {
    %reduced = reduce(%values)<dimensions = [0], reduction_mode = <add>> : tensor<4x16x32xf32> -> tensor<1x16x32xf32>
    %rhs = reshape %reduced : tensor<1x16x32xf32> -> tensor<16x32xf32>
    %matmul = matmul(%lhs, %rhs) : (tensor<8x16xf32>, tensor<16x32xf32>) -> tensor<8x32xf32>
    results %matmul : tensor<8x32xf32>
}

// -----

// CHECK-LABEL: @normalize_matmul_batch_one
// CHECK: root = domain_source<loops = [p0 = 2, p1 = 4, p2 = 8, r3 = 16], result = (p0, p1, p2), tensor_source<arg0, 0, "(2,4,16):(1,2,8)">[p0, p1, r3], tensor_source<arg1, 0, "(2,16,8):(1,2,32)">[p0, r3, p2]>
nv_tensor_ir.graph @normalize_matmul_batch_one(
        %in0: tensor<2x4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2, 8]>},
        %in1: tensor<2x16x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2, 32]>}) -> (tensor<2x4x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2, 8]>}) {
    %matmul = matmul(%in0, %in1) : (tensor<2x4x16xf32>, tensor<2x16x8xf32>) -> tensor<2x4x8xf32>
    results %matmul : tensor<2x4x8xf32>
}

// -----

// CHECK-LABEL: @normalize_matmul_batch_two
// CHECK: root = domain_source<loops = [p0 = 2, p1 = 3, p2 = 4, p3 = 8, r4 = 16], result = (p0, p1, p2, p3), tensor_source<arg0, 0, "(2,3,4,16):(1,2,6,24)">[p0, p1, p2, r4], tensor_source<arg1, 0, "(2,3,16,8):(1,2,6,96)">[p0, p1, r4, p3]>
nv_tensor_ir.graph @normalize_matmul_batch_two(
        %in0: tensor<2x3x4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2, 6, 24]>},
        %in1: tensor<2x3x16x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2, 6, 96]>}) -> (tensor<2x3x4x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2, 6, 24]>}) {
    %matmul = matmul(%in0, %in1) : (tensor<2x3x4x16xf32>, tensor<2x3x16x8xf32>) -> tensor<2x3x4x8xf32>
    results %matmul : tensor<2x3x4x8xf32>
}

// -----

// CHECK-LABEL: @normalize_matmul_lhs_defines_with_batch
// CHECK: root = domain_source<loops = [p0 = 3, p1 = 2, p2 = 5, p3 = 4, p4 = 30, r5 = 7, r6 = 6], result = (p0, p1, p2, p3, p4), tensor_source<arg0, 0, "(3,2,5,4,7,6):(1,3,6,30,120,840)">[p0, p1, p2, p3, r5, r6], tensor_source<arg1, 0, "(3,2,7,6,30):(2,1,36,6,252)">[p0, p1, r5, r6, p4]>
nv_tensor_ir.graph @normalize_matmul_lhs_defines_with_batch(
        %in0: tensor<3x2x5x4x7x6xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 3, 6, 30, 120, 840]>},
        %in1: tensor<6x42x30xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 6, 252]>}) -> (tensor<6x20x30xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 6, 120]>}) {
    %lhs_transpose = transpose %in0 permutation = [4, 5, 2, 3, 0, 1] : tensor<3x2x5x4x7x6xf32> -> tensor<7x6x5x4x3x2xf32>
    %lhs_reshaped = reshape %lhs_transpose : tensor<7x6x5x4x3x2xf32> -> tensor<42x20x6xf32>
    %lhs_reshape = transpose %lhs_reshaped permutation = [2, 1, 0] : tensor<42x20x6xf32> -> tensor<6x20x42xf32>
    %matmul = matmul(%lhs_reshape, %in1) : (tensor<6x20x42xf32>, tensor<6x42x30xf32>) -> tensor<6x20x30xf32>
    results %matmul : tensor<6x20x30xf32>
}

// -----

// CHECK-LABEL: @normalize_matmul_lhs_defines_no_batch
// CHECK: root = domain_source<loops = [p0 = 4, p1 = 3, p2 = 2, p3 = 32, r4 = 7, r5 = 6, r6 = 5], result = (p0, p1, p2, p3), tensor_source<arg0, 0, "(4,3,2,7,6,5):(1,4,12,24,168,1008)">[p0, p1, p2, r4, r5, r6], tensor_source<arg1, 0, "(7,6,5,32):(30,5,1,210)">[r4, r5, r6, p3]>
nv_tensor_ir.graph @normalize_matmul_lhs_defines_no_batch(
        %in0: tensor<4x3x2x7x6x5xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4, 12, 24, 168, 1008]>},
        %in1: tensor<210x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 210]>}) -> (tensor<24x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 24]>}) {
    %lhs_transpose = transpose %in0 permutation = [3, 4, 5, 0, 1, 2] : tensor<4x3x2x7x6x5xf32> -> tensor<7x6x5x4x3x2xf32>
    %lhs_reshaped = reshape %lhs_transpose : tensor<7x6x5x4x3x2xf32> -> tensor<210x24xf32>
    %lhs_reshape = transpose %lhs_reshaped permutation = [1, 0] : tensor<210x24xf32> -> tensor<24x210xf32>
    %matmul = matmul(%lhs_reshape, %in1) : (tensor<24x210xf32>, tensor<210x32xf32>) -> tensor<24x32xf32>
    results %matmul : tensor<24x32xf32>
}

// -----

// CHECK-LABEL: @normalize_matmul_rhs_defines_with_batch
// CHECK: root = domain_source<loops = [p0 = 2, p1 = 3, p2 = 10, p3 = 6, p4 = 5, r5 = 4, r6 = 5], result = (p0, p1, p2, p3, p4), tensor_source<arg0, 0, "(2,3,10,4,5):(3,1,6,300,60)">[p0, p1, p2, r5, r6], tensor_source<arg1, 0, "(2,3,4,5,6,5):(1,2,6,24,120,720)">[p0, p1, r5, r6, p3, p4]>
nv_tensor_ir.graph @normalize_matmul_rhs_defines_with_batch(
        %in0: tensor<6x10x20xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 6, 60]>},
        %in1: tensor<2x3x4x5x6x5xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2, 6, 24, 120, 720]>}) -> (tensor<6x10x30xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 6, 60]>}) {
    %rhs_transpose = transpose %in1 permutation = [4, 5, 2, 3, 0, 1] : tensor<2x3x4x5x6x5xf32> -> tensor<6x5x4x5x2x3xf32>
    %rhs_reshaped = reshape %rhs_transpose : tensor<6x5x4x5x2x3xf32> -> tensor<30x20x6xf32>
    %rhs_reshape = transpose %rhs_reshaped permutation = [2, 1, 0] : tensor<30x20x6xf32> -> tensor<6x20x30xf32>
    %matmul = matmul(%in0, %rhs_reshape) : (tensor<6x10x20xf32>, tensor<6x20x30xf32>) -> tensor<6x10x30xf32>
    results %matmul : tensor<6x10x30xf32>
}

// -----

// CHECK-LABEL: @normalize_matmul_rhs_defines_no_batch
// CHECK: root = domain_source<loops = [p0 = 16, p1 = 2, p2 = 3, p3 = 4, r4 = 5, r5 = 6, r6 = 7], result = (p0, p1, p2, p3), tensor_source<arg0, 0, "(16,5,6,7):(1,672,112,16)">[p0, r4, r5, r6], tensor_source<arg1, 0, "(5,6,7,2,3,4):(24,120,720,1,2,6)">[r4, r5, r6, p1, p2, p3]>
nv_tensor_ir.graph @normalize_matmul_rhs_defines_no_batch(
        %in0: tensor<16x210xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 16]>},
        %in1: tensor<2x3x4x5x6x7xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2, 6, 24, 120, 720]>}) -> (tensor<16x24xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 16]>}) {
    %rhs_reshaped = reshape %in1 : tensor<2x3x4x5x6x7xf32> -> tensor<24x210xf32>
    %rhs_reshape = transpose %rhs_reshaped permutation = [1, 0] : tensor<24x210xf32> -> tensor<210x24xf32>
    %matmul = matmul(%in0, %rhs_reshape) : (tensor<16x210xf32>, tensor<210x24xf32>) -> tensor<16x24xf32>
    results %matmul : tensor<16x24xf32>
}

// -----

// CHECK-LABEL: @normalize_matmul_output_defines_with_batch
// CHECK: root = domain_source<loops = [p0 = 2, p1 = 10, p2 = 4, p3 = 2, p4 = 10, p5 = 8, p6 = 4, p7 = 10, p8 = 8, r9 = 32], result = (p0, p1, p2, p3, p4, p5, p6, p7, p8), tensor_source<arg0, 0, "(2,2,4,4,32):(2,1,16,4,64)">[p3, p0, p6, p2, r9], tensor_source<arg1, 0, "(2,2,32,8,8):(2,1,4,1024,128)">[p3, p0, r9, p8, p5]>
nv_tensor_ir.graph @normalize_matmul_output_defines_with_batch(
        %in0: tensor<4x16x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4, 64]>},
        %in1: tensor<4x32x64xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4, 128]>}) -> (tensor<2x10x8x10x32x10x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2, 20, 160, 1600, 51200, 512000]>}) {
    %matmul = matmul(%in0, %in1) : (tensor<4x16x32xf32>, tensor<4x32x64xf32>) -> tensor<4x16x64xf32>
    %transposed = transpose %matmul permutation = [2, 1, 0] : tensor<4x16x64xf32> -> tensor<64x16x4xf32>
    %reshaped = reshape %transposed : tensor<64x16x4xf32> -> tensor<8x1x32x1x8x1x2xf32>
    %reshape = transpose %reshaped permutation = [6, 5, 4, 3, 2, 1, 0] : tensor<8x1x32x1x8x1x2xf32> -> tensor<2x1x8x1x32x1x8xf32>
    %broadcast = broadcast %reshape : tensor<2x1x8x1x32x1x8xf32> -> tensor<2x10x8x10x32x10x8xf32>
    results %broadcast : tensor<2x10x8x10x32x10x8xf32>
}

// -----

// CHECK-LABEL: @normalize_matmul_output_defines_no_batch
// CHECK: root = domain_source<loops = [p0 = 4, p1 = 4, p2 = 8, p3 = 8, r4 = 32], result = (p0, p1, p2, p3), tensor_source<arg0, 0, "(8,8,32):(8,1,64)">[p2, p3, r4], tensor_source<arg1, 0, "(32,4,4):(1,128,32)">[r4, p0, p1]>
nv_tensor_ir.graph @normalize_matmul_output_defines_no_batch(
        %in0: tensor<64x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 64]>},
        %in1: tensor<32x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 32]>}) -> (tensor<4x32x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4, 128]>}) {
    %matmul = matmul(%in0, %in1) : (tensor<64x32xf32>, tensor<32x16xf32>) -> tensor<64x16xf32>
    %transposed = transpose %matmul permutation = [1, 0] : tensor<64x16xf32> -> tensor<16x64xf32>
    %reshape = reshape %transposed : tensor<16x64xf32> -> tensor<4x32x8xf32>
    results %reshape : tensor<4x32x8xf32>
}

// -----

// CHECK-LABEL: @normalize_matmul_unit_m
// CHECK: root = domain_source<loops = [p0 = 8, r1 = 4], result = (p0), tensor_source<arg0, 0, "(4):(1)">[r1], tensor_source<arg1, 0, "(4,8):(1,4)">[r1, p0]>
nv_tensor_ir.graph @normalize_matmul_unit_m(
        %in0: tensor<1x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [4, 1]>},
        %in1: tensor<4x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) -> (tensor<1x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
    %matmul = matmul(%in0, %in1) : (tensor<1x4xf32>, tensor<4x8xf32>) -> tensor<1x8xf32>
    results %matmul : tensor<1x8xf32>
}

// -----

// CHECK-LABEL: @normalize_matmul_unit_n
// CHECK: root = domain_source<loops = [p0 = 2, r1 = 4], result = (p0), tensor_source<arg0, 0, "(2,4):(1,2)">[p0, r1], tensor_source<arg1, 0, "(4):(1)">[r1]>
nv_tensor_ir.graph @normalize_matmul_unit_n(
        %in0: tensor<2x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2]>},
        %in1: tensor<4x1xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) -> (tensor<2x1xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2]>}) {
    %matmul = matmul(%in0, %in1) : (tensor<2x4xf32>, tensor<4x1xf32>) -> tensor<2x1xf32>
    results %matmul : tensor<2x1xf32>
}

// -----

// CHECK-LABEL: @normalize_matmul_unit_k
// CHECK: root = domain_source<loops = [p0 = 2, p1 = 8], result = (p0, p1), tensor_source<arg0, 0, "(2):(1)">[p0], tensor_source<arg1, 0, "(8):(1)">[p1]>
nv_tensor_ir.graph @normalize_matmul_unit_k(
        %in0: tensor<2x1xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2]>},
        %in1: tensor<1x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) -> (tensor<2x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2]>}) {
    %matmul = matmul(%in0, %in1) : (tensor<2x1xf32>, tensor<1x8xf32>) -> tensor<2x8xf32>
    results %matmul : tensor<2x8xf32>
}

// -----

// CHECK-LABEL: @normalize_matmul_unit_all
// CHECK: root = domain_source<loops = [], result = (1), tensor_source<arg0, 0, "():()">[], tensor_source<arg1, 0, "():()">[]>
nv_tensor_ir.graph @normalize_matmul_unit_all(
        %in0: tensor<1x1xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 1]>},
        %in1: tensor<1x1xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 1]>}) -> (tensor<1x1xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 1]>}) {
    %matmul = matmul(%in0, %in1) : (tensor<1x1xf32>, tensor<1x1xf32>) -> tensor<1x1xf32>
    results %matmul : tensor<1x1xf32>
}

// -----

//===----------------------------------------------------------------------===//
// Output normalization
//===----------------------------------------------------------------------===//

// CHECK-LABEL: layout normalization for @normalize_output_strides
// CHECK: root = tensor_source<arg0, 0, "(8,16):(1,8)">
nv_tensor_ir.graph @normalize_output_strides(
    %a: tensor<16x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>})
    -> (tensor<8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>}) {
    %t = transpose %a permutation = [1, 0] : tensor<16x8xf32> -> tensor<8x16xf32>
    results %t : tensor<8x16xf32>
}

// -----

// CHECK-LABEL: layout normalization for @normalize_output_coalesce
// CHECK: root = tensor_source<arg0, 0, "(2,4,8,16):(1,2,8,64)">
nv_tensor_ir.graph @normalize_output_coalesce(
    %a: tensor<16x8x4x2xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [64, 8, 2, 1]>})
    -> (tensor<2x4x8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [128, 256, 1, 8]>}) {
    %t = transpose %a permutation = [3, 2, 1, 0] : tensor<16x8x4x2xf32> -> tensor<2x4x8x16xf32>
    results %t : tensor<2x4x8x16xf32>
}

// -----

//===----------------------------------------------------------------------===//
// Dynamic shapes
//===----------------------------------------------------------------------===//

// CHECK-LABEL: layout normalization for @normalize_dynamic_tensor_source
// CHECK: root = tensor_source<arg0, 0, "(?):(1)">
nv_tensor_ir.graph @normalize_dynamic_tensor_source(
    %a: tensor<?x8x16xf32>)
    -> (tensor<?x8x16xf32>) {
    %out = abs %a : tensor<?x8x16xf32>
    results %out : tensor<?x8x16xf32>
}

// -----

// CHECK-LABEL: layout normalization for @normalize_dynamic_composite_source
// CHECK: root = composite_source<tensor_source<arg0, 0, "(?,8,16):(128,16,1)">, tensor_source<arg1, 0, "(?,8,16):(128,8,1)">>
nv_tensor_ir.graph @normalize_dynamic_composite_source(
    %a: tensor<?x8x16xf32>,
    %b: tensor<16x8x?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8, 128]>})
    -> (tensor<?x8x16xf32>) {
    %b_trans = transpose %b permutation = [2, 1, 0] : tensor<16x8x?xf32> -> tensor<?x8x16xf32>
    %out = add %a, %b_trans : tensor<?x8x16xf32>
    results %out : tensor<?x8x16xf32>
}

// -----

// Normalization of views and multi-source computations by the analysis shared
// by layout propagation and `tir-normalize`.
//

//===----------------------------------------------------------------------===//
// Elementary view transformations
//===----------------------------------------------------------------------===//

// Column-major storage breaks row-major contiguity, preserving both dimensions
// through normalization.
// CHECK-LABEL: layout normalization for @join_dims
// CHECK: root = tensor_source<arg0, 0, "(2,4):(1,2)">
nv_tensor_ir.graph @join_dims(%in: tensor<2x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2]>})
    -> (tensor<2x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2]>}) {
    %out = abs %in : tensor<2x4xf32>
    results %out : tensor<2x4xf32>
}

// -----

// Transposition maps directly to a permuted stride vector.
// CHECK-LABEL: layout normalization for @after_transpose
// CHECK: root = tensor_source<arg0, 0, "(8,4):(4,1)">
nv_tensor_ir.graph @after_transpose(%in: tensor<4x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>})
    -> (tensor<8x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8]>}) {
    %out = transpose %in permutation = [1, 0] : tensor<4x8xf32> -> tensor<8x4xf32>
    results %out : tensor<8x4xf32>
}

// -----

// Broadcast dimensions map to zero-valued strides.
// CHECK-LABEL: layout normalization for @after_broadcast
// CHECK: root = tensor_source<arg0, 0, "(8,16):(0,1)">
nv_tensor_ir.graph @after_broadcast(%in: tensor<1x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>})
    -> (tensor<8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8]>}) {
    %out = broadcast %in : tensor<1x16xf32> -> tensor<8x16xf32>
    results %out : tensor<8x16xf32>
}

// -----

// Strided slicing scales strides; offset slicing shifts the base index.
// CHECK-LABEL: layout normalization for @after_slice
// CHECK: root = composite_source<tensor_source<arg0, 0, "(8):(2)">, tensor_source<arg0, 4, "(8):(1)">>
nv_tensor_ir.graph @after_slice(%in: tensor<16xf32>) -> (tensor<8xf32>) {
    %strided = slice %in starts = [0] limits = [16] strides = [2] : tensor<16xf32> -> tensor<8xf32>
    %shifted = slice %in starts = [4] limits = [12] strides = [1] : tensor<16xf32> -> tensor<8xf32>
    %out = add %strided, %shifted : tensor<8xf32>
    results %out : tensor<8xf32>
}

//===----------------------------------------------------------------------===//
// Pointwise composite sources
//===----------------------------------------------------------------------===//

// -----

// Distinct views over the same tensor remain separate leaf sources.
// CHECK-LABEL: layout normalization for @composite_different_strides
// CHECK: root = composite_source<tensor_source<arg0, 0, "(8,8):(1,8)">, tensor_source<arg0, 0, "(8,8):(8,1)">>
nv_tensor_ir.graph @composite_different_strides(%in: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8]>})
    -> (tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8]>}) {
    %transposed = transpose %in permutation = [1, 0] : tensor<8x8xf32> -> tensor<8x8xf32>
    %out = add %in, %transposed : tensor<8x8xf32>
    results %out : tensor<8x8xf32>
}

// -----

// Sequential reshape and transpose operations fold into the iteration space.
// CHECK-LABEL: layout normalization for @composite_through_reshape
// CHECK: root = composite_source<tensor_source<arg0, 0, "(64):(1)">, tensor_source<arg1, 0, "(64):(1)">>
nv_tensor_ir.graph @composite_through_reshape(%a: tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>},
                                              %b: tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>})
    -> (tensor<64xf32>) {
    %sum = add %a, %b : tensor<4x16xf32>
    %transposed = transpose %sum permutation = [1, 0] : tensor<4x16xf32> -> tensor<16x4xf32>
    %out = reshape %transposed : tensor<16x4xf32> -> tensor<64xf32>
    results %out : tensor<64xf32>
}

// -----

// Splats represent synthetic sources with zero strides; iotas retain varying
// axes, preventing coordinate space collapse.
// CHECK-LABEL: layout normalization for @synthetic_sources
// CHECK: root = composite_source<tensor_source<arg0, 0, "(4,16):(16,1)">, tensor_source<synthetic, 0, "(4,16):(1,0)">>
nv_tensor_ir.graph @synthetic_sources(%in: tensor<4x16xf32>) -> tensor<4x16xf32> {
    %idx = iota dimension = 0 : tensor<4x16xf32>
    %out = add %in, %idx : tensor<4x16xf32>
    results %out : tensor<4x16xf32>
}

//===----------------------------------------------------------------------===//
// Concatenation operations
//===----------------------------------------------------------------------===//

// -----

// CHECK-LABEL: layout normalization for @concat_prime_left_dim
// CHECK: piece 0
// CHECK: root = segmented_source<dim = 0, tensor_source<arg0, 0, "(3,4,16):(1,3,12)">>
// CHECK: piece 1
// CHECK: root = segmented_source<dim = 0, tensor_source<arg1, 0, "(5,4,16):(1,5,20)">, [1]>
nv_tensor_ir.graph @concat_prime_left_dim(
        %in0: tensor<3x4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 3, 12]>},
        %in1: tensor<5x4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 5, 20]>})
    -> (tensor<8x4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8, 32]>}) {
    %out = concatenate %in0, %in1 dimension = 0
        : (tensor<3x4x16xf32>, tensor<5x4x16xf32>) -> tensor<8x4x16xf32>
    results %out : tensor<8x4x16xf32>
}

// -----

// Each operand of a concatenation normalizes in a piece of its own.
// CHECK-LABEL: layout normalization for @concat_divisible_middle_dim
// CHECK: piece 0
// CHECK: root = segmented_source<dim = 0, tensor_source<arg0, 0, "(8,4,16):(1,8,32)">>
// CHECK: piece 1
// CHECK: root = segmented_source<dim = 0, tensor_source<arg1, 0, "(8,12,16):(1,8,96)">, [1]>
nv_tensor_ir.graph @concat_divisible_middle_dim(
        %in0: tensor<8x4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8, 32]>},
        %in1: tensor<8x12x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8, 96]>})
    -> (tensor<8x16x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8, 128]>}) {
    %out = concatenate %in0, %in1 dimension = 1
        : (tensor<8x4x16xf32>, tensor<8x12x16xf32>) -> tensor<8x16x16xf32>
    results %out : tensor<8x16x16xf32>
}

//===----------------------------------------------------------------------===//
// Reduction operations
//===----------------------------------------------------------------------===//

// -----

// Contracted dimensions relocate to the trailing grouped axis in the view.
// CHECK-LABEL: layout normalization for @reduce_single_dim
// CHECK: root = domain_source<loops = [p0 = 4, p1 = 16, r2 = 8], result = (p0, p1), tensor_source<arg0, 0, "(4,16,8):(1,32,4)">[p0, p1, r2]>
nv_tensor_ir.graph @reduce_single_dim(
        %in: tensor<4x8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4, 32]>})
    -> (tensor<4x1x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 64, 4]>}) {
    %out = reduce(%in)<dimensions = [1], reduction_mode = <add>> : tensor<4x8x16xf32> -> tensor<4x1x16xf32>
    results %out : tensor<4x1x16xf32>
}

// -----

// Broadcasting the reduction output back projects into the view as a zero-stride dimension.
// CHECK-LABEL: layout normalization for @reduce_then_broadcast
// CHECK: root = domain_source<loops = [p0 = 2, p1 = 4, p2 = 8, p3 = 16, p4 = 32, r5 = 4, r6 = 16], result = (p0, p1, p2, p3, p4), tensor_source<arg0, 0, "(2,8,32,4,16):(1,8,1024,2,64)">[p0, p2, p4, r5, r6]>
nv_tensor_ir.graph @reduce_then_broadcast(
        %in: tensor<2x4x8x16x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2, 8, 64, 1024]>})
    -> (tensor<2x4x8x16x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2, 8, 64, 1024]>}) {
    %reduce = reduce(%in)<dimensions = [1, 3], reduction_mode = <add>> : tensor<2x4x8x16x32xf32> -> tensor<2x1x8x1x32xf32>
    %broadcast = broadcast %reduce : tensor<2x1x8x1x32xf32> -> tensor<2x4x8x16x32xf32>
    results %broadcast : tensor<2x4x8x16x32xf32>
}

// -----

// A reduction over unit-length dimensions has no reduction loop.
// CHECK-LABEL: layout normalization for @reduce_unit_trivial
// CHECK: root = domain_source<loops = [p0 = 32], result = (p0), tensor_source<arg0, 0, "(32):(1)">[p0]>
nv_tensor_ir.graph @reduce_unit_trivial(
        %in: tensor<32x1xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 32]>})
    -> (tensor<32x1xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 32]>}) {
    %out = reduce(%in)<dimensions = [1], reduction_mode = <add>> : tensor<32x1xf32> -> tensor<32x1xf32>
    results %out : tensor<32x1xf32>
}

//===----------------------------------------------------------------------===//
// Matrix multiplication
//===----------------------------------------------------------------------===//

// -----

// CHECK-LABEL: layout normalization for @matmul_no_batch
// CHECK: root = domain_source<loops = [p0 = 4, p1 = 8, r2 = 16], result = (p0, p1), tensor_source<arg0, 0, "(4,16):(1,4)">[p0, r2], tensor_source<arg1, 0, "(16,8):(1,16)">[r2, p1]>
nv_tensor_ir.graph @matmul_no_batch(
        %in0: tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>},
        %in1: tensor<16x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 16]>}) -> (tensor<4x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) {
    %matmul = matmul(%in0, %in1) : (tensor<4x16xf32>, tensor<16x8xf32>) -> tensor<4x8xf32>
    results %matmul : tensor<4x8xf32>
}

// -----

// Operands requiring finer factorizations subdivide the contracted axis, which
// the view bundles into groups.
// CHECK-LABEL: layout normalization for @matmul_lhs_defines_no_batch
// CHECK: root = domain_source<loops = [p0 = 4, p1 = 3, p2 = 2, p3 = 32, r4 = 7, r5 = 6, r6 = 5], result = (p0, p1, p2, p3), tensor_source<arg0, 0, "(4,3,2,7,6,5):(1,4,12,24,168,1008)">[p0, p1, p2, r4, r5, r6], tensor_source<arg1, 0, "(7,6,5,32):(30,5,1,210)">[r4, r5, r6, p3]>
nv_tensor_ir.graph @matmul_lhs_defines_no_batch(
        %in0: tensor<4x3x2x7x6x5xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4, 12, 24, 168, 1008]>},
        %in1: tensor<210x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 210]>}) -> (tensor<24x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 24]>}) {
    %lhs_transpose = transpose %in0 permutation = [3, 4, 5, 0, 1, 2] : tensor<4x3x2x7x6x5xf32> -> tensor<7x6x5x4x3x2xf32>
    %lhs_reshaped = reshape %lhs_transpose : tensor<7x6x5x4x3x2xf32> -> tensor<210x24xf32>
    %lhs_reshape = transpose %lhs_reshaped permutation = [1, 0] : tensor<210x24xf32> -> tensor<24x210xf32>
    %matmul = matmul(%lhs_reshape, %in1) : (tensor<24x210xf32>, tensor<210x32xf32>) -> tensor<24x32xf32>
    results %matmul : tensor<24x32xf32>
}

// -----

// Reshaped and broadcast matmul outputs preserve distinct stride magnitudes
// across logical bands.
// CHECK-LABEL: layout normalization for @matmul_output_defines_with_batch
// CHECK: root = domain_source<loops = [p0 = 2, p1 = 10, p2 = 4, p3 = 2, p4 = 10, p5 = 8, p6 = 4, p7 = 10, p8 = 8, r9 = 32], result = (p0, p1, p2, p3, p4, p5, p6, p7, p8), tensor_source<arg0, 0, "(2,2,4,4,32):(2,1,16,4,64)">[p3, p0, p6, p2, r9], tensor_source<arg1, 0, "(2,2,32,8,8):(2,1,4,1024,128)">[p3, p0, r9, p8, p5]>
nv_tensor_ir.graph @matmul_output_defines_with_batch(
        %in0: tensor<4x16x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4, 64]>},
        %in1: tensor<4x32x64xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4, 128]>}) -> (tensor<2x10x8x10x32x10x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2, 20, 160, 1600, 51200, 512000]>}) {
    %matmul = matmul(%in0, %in1) : (tensor<4x16x32xf32>, tensor<4x32x64xf32>) -> tensor<4x16x64xf32>
    %transposed = transpose %matmul permutation = [2, 1, 0] : tensor<4x16x64xf32> -> tensor<64x16x4xf32>
    %reshaped = reshape %transposed : tensor<64x16x4xf32> -> tensor<8x1x32x1x8x1x2xf32>
    %reshape = transpose %reshaped permutation = [6, 5, 4, 3, 2, 1, 0] : tensor<8x1x32x1x8x1x2xf32> -> tensor<2x1x8x1x32x1x8xf32>
    %broadcast = broadcast %reshape : tensor<2x1x8x1x32x1x8xf32> -> tensor<2x10x8x10x32x10x8xf32>
    results %broadcast : tensor<2x10x8x10x32x10x8xf32>
}

//===----------------------------------------------------------------------===//
// Multi-output graphs
//===----------------------------------------------------------------------===//

// -----

// Multiple outputs normalize jointly into one shared iteration space. The
// view of each result is its output buffer: an argument of the bufferized
// program, or the result of the graph.
// CHECK-LABEL: layout normalization for @two_results
// CHECK: result 0 layout = composite_source<tensor_source<arg0, 0, "(128):(1)">, tensor_source<arg1, 0, "(128):(1)">>
// CHECK-NEXT: result 0 view = tensor_source<{{arg2|result0}}, 0, "(128):(1)">
// CHECK-NEXT: result 1 layout = composite_source<composite_source<tensor_source<arg0, 0, "(128):(1)">, tensor_source<arg1, 0, "(128):(1)">>, tensor_source<arg1, 0, "(128):(1)">>
// CHECK-NEXT: result 1 view = tensor_source<{{arg3|result1}}, 0, "(128):(1)">
nv_tensor_ir.graph @two_results(%a: tensor<8x16xf32>, %b: tensor<8x16xf32>)
    -> (tensor<8x16xf32>, tensor<8x16xf32>) {
    %sum = add %a, %b : tensor<8x16xf32>
    %product = mul %sum, %b : tensor<8x16xf32>
    results %sum, %product : tensor<8x16xf32>, tensor<8x16xf32>
}

// -----

// Normalization analysis tracks the identities of dynamic extents, so dynamic
// dimensions coalesce and relate algebraically. The symbolic form shows the
// extent polynomials; layout diagnostics summarize dynamic extents with question
// marks.
//

// Contiguous row-major storage forms a single run regardless of dynamic leading
// extents.
// SYMBOLIC-LABEL: layout normalization for @row_major_dynamic_leading
// SYMBOLIC-NEXT:  iteration_space = (128*s0)
// SYMBOLIC-NEXT:  root = tensor_source<arg0, 0, "(128*s0):(1)">
// CHECK-LABEL: layout normalization for @row_major_dynamic_leading
// CHECK:  root = tensor_source<arg0, 0, "(?):(1)">
nv_tensor_ir.graph @row_major_dynamic_leading(%a: tensor<?x8x16xf32>) -> tensor<?x8x16xf32> {
  %out = abs %a : tensor<?x8x16xf32>
  results %out : tensor<?x8x16xf32>
}

// -----

// Similarly, dynamic extents in interior positions coalesce when scaled by the
// product of trailing dimensions.
// SYMBOLIC-LABEL: layout normalization for @row_major_dynamic_middle
// SYMBOLIC-NEXT:  iteration_space = (64*s0)
// SYMBOLIC-NEXT:  root = tensor_source<arg0, 0, "(64*s0):(1)">
// CHECK-LABEL: layout normalization for @row_major_dynamic_middle
// CHECK:  root = tensor_source<arg0, 0, "(?):(1)">
nv_tensor_ir.graph @row_major_dynamic_middle(%a: tensor<4x?x16xf32>) -> tensor<4x?x16xf32> {
  %out = abs %a : tensor<4x?x16xf32>
  results %out : tensor<4x?x16xf32>
}

// -----

// Shape assumptions permit factoring dynamic extents by constant multipliers. The reshaped view of %a has extent s1, a quarter of its descriptor value; normalization coalesces it into a representable boundary access.
// SYMBOLIC-LABEL: layout normalization for @declared_split
// SYMBOLIC-NEXT:  iteration_space = (4*s1)
// SYMBOLIC-NEXT:  root = composite_source<tensor_source<arg0, 0, "(4*s1):(1)">, tensor_source<arg1, 0, "(4*s1):(1)">>
// CHECK-LABEL: layout normalization for @declared_split
// CHECK:  root = composite_source<tensor_source<arg0, 0, "(?):(1)">, tensor_source<arg1, 0, "(?):(1)">>
nv_tensor_ir.graph @declared_split(%a: tensor<?xf32>, %b: tensor<?x4xf32>) -> tensor<?x4xf32> {
  %rows = dim %b dimension = 0 : tensor<?x4xf32>
  %four = arith.constant 4 : index
  %elements = arith.muli %rows, %four : index
  assume_shape %a, [%elements] : tensor<?xf32>
  %r = reshape %a : tensor<?xf32> -> tensor<?x4xf32>
  %out = add %r, %b : tensor<?x4xf32>
  results %out : tensor<?x4xf32>
}

// -----

// Reductions permit dynamic extents along non-contracted axes.
// SYMBOLIC-LABEL: layout normalization for @dynamic_reduction
// SYMBOLIC-NEXT:  iteration_space = (8*s0)
// SYMBOLIC-NEXT:  root = domain_source<loops = [p0 = 8*s0, r1 = 16], result = (p0), tensor_source<arg0, 0, "(8*s0,16):(16,1)">[p0, r1]>
// CHECK-LABEL: layout normalization for @dynamic_reduction
// CHECK:  root = domain_source<loops = [p0 = ?, r1 = 16], result = (p0), tensor_source<arg0, 0, "(?,16):(16,1)">[p0, r1]>
nv_tensor_ir.graph @dynamic_reduction(%a: tensor<?x8x16xf32>) -> tensor<?x8xf32> {
  %out = reduce(%a)<dimensions = [2], reduction_mode = <add>> : tensor<?x8x16xf32> -> tensor<?x8xf32>
  results %out : tensor<?x8xf32>
}

// -----

// Contractions retain symbolic extents along non-contracted loops.
// SYMBOLIC-LABEL: layout normalization for @dynamic_contraction
// SYMBOLIC-NEXT:  iteration_space = (s0, 16)
// SYMBOLIC-NEXT:  root = domain_source<loops = [p0 = s0, p1 = 16, r2 = 8], result = (p0, p1), tensor_source<arg0, 0, "(s0,8):(8,1)">[p0, r2], tensor_source<arg1, 0, "(8,16):(16,1)">[r2, p1]>
// CHECK-LABEL: layout normalization for @dynamic_contraction
// CHECK: root = domain_source<loops = [p0 = ?, p1 = 16, r2 = 8], result = (p0, p1), tensor_source<arg0, 0, "(?,8):(8,1)">[p0, r2], tensor_source<arg1, 0, "(8,16):(16,1)">[r2, p1]>
nv_tensor_ir.graph @dynamic_contraction(%a: tensor<?x8xf32>, %b: tensor<8x16xf32>) -> tensor<?x16xf32> {
  %out = contraction(%a, %b) maps (m, n, k) -> (m, k), (k, n), (m, n) : (tensor<?x8xf32>, tensor<8x16xf32>) -> tensor<?x16xf32>
  results %out : tensor<?x16xf32>
}

// -----

// Concatenation supports dynamic extents along non-concatenation dimensions.
// SYMBOLIC-LABEL: layout normalization for @dynamic_concatenation
// SYMBOLIC: piece 0
// SYMBOLIC-NEXT: iteration_space = (s0, 8)
// SYMBOLIC-NEXT: root = segmented_source<dim = 0, tensor_source<arg0, 0, "(s0,8):(8,1)">>
// SYMBOLIC: piece 1
// SYMBOLIC-NEXT: iteration_space = (s0, 16)
// SYMBOLIC-NEXT: root = segmented_source<dim = 0, tensor_source<arg1, 0, "(s0,16):(16,1)">, [1]>
// CHECK-LABEL: layout normalization for @dynamic_concatenation
// CHECK: piece 0
// CHECK: root = segmented_source<dim = 0, tensor_source<arg0, 0, "(?,8):(8,1)">>
// CHECK: piece 1
// CHECK: root = segmented_source<dim = 0, tensor_source<arg1, 0, "(?,16):(16,1)">, [1]>
nv_tensor_ir.graph @dynamic_concatenation(%a: tensor<?x8xf32>, %b: tensor<?x16xf32>) -> tensor<?x24xf32> {
  %out = concatenate %a, %b dimension = 1 : (tensor<?x8xf32>, tensor<?x16xf32>) -> tensor<?x24xf32>
  results %out : tensor<?x24xf32>
}
