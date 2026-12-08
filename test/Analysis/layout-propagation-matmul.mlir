// RUN: tensor_ir-opt -tir-decompose-reshape -tir-bufferize -test-layout-propagation -split-input-file %s -o /dev/null | FileCheck %s

// CHECK-LABEL: @matmul_no_batch
// CHECK: nv_tensor_ir.matmul: domain_source<loops = [p0 = 8, p1 = 16, r2 = 32], result = (p0, p1), tensor_source<arg0, 0, "(8,32):(1,8)">[p0, r2], tensor_source<arg1, 0, "(32,16):(1,32)">[r2, p1]>
nv_tensor_ir.graph @matmul_no_batch(
        %in0: tensor<8x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8]>},
        %in1: tensor<32x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 32]>}) -> (tensor<8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8]>}) {
    %matmul = matmul(%in0, %in1) : (tensor<8x32xf32>, tensor<32x16xf32>) -> tensor<8x16xf32>
    results %matmul : tensor<8x16xf32>
}

// -----

// CHECK-LABEL: @matmul_batch_one
// CHECK: nv_tensor_ir.matmul: domain_source<loops = [p0 = 4, p1 = 8, p2 = 16, r3 = 32], result = (p0, p1, p2), tensor_source<arg0, 0, "(4,8,32):(1,4,32)">[p0, p1, r3], tensor_source<arg1, 0, "(4,32,16):(1,4,128)">[p0, r3, p2]>
nv_tensor_ir.graph @matmul_batch_one(
        %in0: tensor<4x8x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4, 32]>},
        %in1: tensor<4x32x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4, 128]>}) -> (tensor<4x8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4, 32]>}) {
    %matmul = matmul(%in0, %in1) : (tensor<4x8x32xf32>, tensor<4x32x16xf32>) -> tensor<4x8x16xf32>
    results %matmul : tensor<4x8x16xf32>
}

// -----

// CHECK-LABEL: @matmul_batch_two
// CHECK: nv_tensor_ir.matmul: domain_source<loops = [p0 = 2, p1 = 4, p2 = 8, p3 = 16, r4 = 32], result = (p0, p1, p2, p3), tensor_source<arg0, 0, "(2,4,8,32):(1,2,8,64)">[p0, p1, p2, r4], tensor_source<arg1, 0, "(2,4,32,16):(1,2,8,256)">[p0, p1, r4, p3]>
nv_tensor_ir.graph @matmul_batch_two(
        %in0: tensor<2x4x8x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2, 8, 64]>},
        %in1: tensor<2x4x32x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2, 8, 256]>}) -> (tensor<2x4x8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2, 8, 64]>}) {
    %matmul = matmul(%in0, %in1) : (tensor<2x4x8x32xf32>, tensor<2x4x32x16xf32>) -> tensor<2x4x8x16xf32>
    results %matmul : tensor<2x4x8x16xf32>
}

// -----

//===----------------------------------------------------------------------===//
// ReshapeOp
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @matmul_reshape
// CHECK: tensor.collapse_shape: domain_source<loops = [p0 = 16, p1 = 8, p2 = 4, r3 = 32], result = (p0*p1*p2), tensor_source<arg0, 0, "(4,8,32):(1,4,32)">[p2, p1, r3], tensor_source<arg1, 0, "(4,32,16):(1,4,128)">[p2, r3, p0]>
nv_tensor_ir.graph @matmul_reshape(
        %in0: tensor<4x8x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4, 32]>},
        %in1: tensor<4x32x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4, 128]>}) -> (tensor<512xf32>) {
    %matmul = matmul(%in0, %in1) : (tensor<4x8x32xf32>, tensor<4x32x16xf32>) -> tensor<4x8x16xf32>
    %transposed = transpose %matmul permutation = [2, 1, 0] : tensor<4x8x16xf32> -> tensor<16x8x4xf32>
    %reshape = reshape %transposed : tensor<16x8x4xf32> -> tensor<512xf32>
    results %reshape : tensor<512xf32>
}

// -----

// Splitting the lhs free loop splits the lhs dimension that enumerates it into
// one dimension per part; a transpose then reorders the result loops but keeps
// the operand dimensions and loop roles.
// CHECK-LABEL: @matmul_split_free_loop_transpose
// CHECK: tensor.expand_shape: domain_source<loops = [p0 = 2, p1 = 2, p2 = 3, p3 = 5, r4 = 8], result = (p0, p1, p2, p3), tensor_source<arg0, 0, "(2,2,3,8):(48,24,8,1)">[p0, p1, p2, r4], tensor_source<arg1, 0, "(2,8,5):(40,5,1)">[p0, r4, p3]>
// CHECK: nv_tensor_ir.transpose: domain_source<loops = [p0 = 2, p1 = 5, p2 = 2, p3 = 3, r4 = 8], result = (p0, p1, p2, p3), tensor_source<arg0, 0, "(2,2,3,8):(48,24,8,1)">[p0, p2, p3, r4], tensor_source<arg1, 0, "(2,8,5):(40,5,1)">[p0, r4, p1]>
nv_tensor_ir.graph @matmul_split_free_loop_transpose(
        %in0: tensor<2x6x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [48, 8, 1]>},
        %in1: tensor<2x8x5xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [40, 5, 1]>}) -> (tensor<2x5x2x3xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [30, 6, 3, 1]>}) {
    %matmul = matmul(%in0, %in1) : (tensor<2x6x8xf32>, tensor<2x8x5xf32>) -> tensor<2x6x5xf32>
    %split = reshape %matmul : tensor<2x6x5xf32> -> tensor<2x2x3x5xf32>
    %out = transpose %split permutation = [0, 3, 1, 2] : tensor<2x2x3x5xf32> -> tensor<2x5x2x3xf32>
    results %out : tensor<2x5x2x3xf32>
}

// -----

//===----------------------------------------------------------------------===//
// BroadcastOp
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @matmul_broadcast
// CHECK: nv_tensor_ir.broadcast: domain_source<loops = [p0 = 4, p1 = 8, p2 = 16, p3 = 1, r4 = 32], result = (p0, p1, p2), tensor_source<arg0, 0, "(1,8,32):(256,1,8)">[p3, p1, r4], tensor_source<arg1, 0, "(1,32,16):(512,1,32)">[p3, r4, p2]>
nv_tensor_ir.graph @matmul_broadcast(
        %in0: tensor<1x8x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [256, 1, 8]>},
        %in1: tensor<1x32x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [512, 1, 32]>}) -> (tensor<4x8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4, 32]>}) {
    %matmul = matmul(%in0, %in1) : (tensor<1x8x32xf32>, tensor<1x32x16xf32>) -> tensor<1x8x16xf32>
    %broadcast = broadcast %matmul : tensor<1x8x16xf32> -> tensor<4x8x16xf32>
    results %broadcast : tensor<4x8x16xf32>
}

// -----

//===----------------------------------------------------------------------===//
// TransposeOp
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @matmul_transpose
// CHECK: nv_tensor_ir.transpose: domain_source<loops = [p0 = 16, p1 = 8, p2 = 4, r3 = 32], result = (p0, p1, p2), tensor_source<arg0, 0, "(4,8,32):(1,4,32)">[p2, p1, r3], tensor_source<arg1, 0, "(4,32,16):(1,4,128)">[p2, r3, p0]>
nv_tensor_ir.graph @matmul_transpose(
        %in0: tensor<4x8x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4, 32]>},
        %in1: tensor<4x32x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4, 128]>}) -> (tensor<16x8x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 16, 128]>}) {
    %matmul = matmul(%in0, %in1) : (tensor<4x8x32xf32>, tensor<4x32x16xf32>) -> tensor<4x8x16xf32>
    %transpose = transpose %matmul permutation = [2, 1, 0] : tensor<4x8x16xf32> -> tensor<16x8x4xf32>
    results %transpose : tensor<16x8x4xf32>
}
