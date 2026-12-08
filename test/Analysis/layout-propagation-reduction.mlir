// RUN: tensor_ir-opt -tir-decompose-reshape -tir-bufferize -test-layout-propagation -split-input-file %s -o /dev/null | FileCheck %s

// CHECK-LABEL: @reduction_single_dim
// CHECK: nv_tensor_ir.reduce: domain_source<loops = [p0 = 128, r1 = 64], result = (p0, 1), tensor_source<arg0, 0, "(128,64):(1,128)">[p0, r1]>
nv_tensor_ir.graph @reduction_single_dim(
        %in0: tensor<128x64xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 128]>}) -> (tensor<128x1xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 128]>}) {
    %reduce = reduce(%in0)<dimensions = [1], reduction_mode = <add>> : tensor<128x64xf32> -> tensor<128x1xf32>
    results %reduce : tensor<128x1xf32>
}

// -----

// CHECK-LABEL: @reduction_multiple_dims
// CHECK: nv_tensor_ir.reduce: domain_source<loops = [p0 = 128, r1 = 16, r2 = 4], result = (p0, 1, 1), tensor_source<arg0, 0, "(128,16,4):(1,128,2048)">[p0, r1, r2]>
nv_tensor_ir.graph @reduction_multiple_dims(
        %in0: tensor<128x16x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 128, 2048]>}) -> (tensor<128x1x1xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 128, 128]>}) {
    %reduce = reduce(%in0)<dimensions = [1, 2], reduction_mode = <add>> : tensor<128x16x4xf32> -> tensor<128x1x1xf32>
    results %reduce : tensor<128x1x1xf32>
}

// -----

// Rank-reduced results omit the reduced dimensions from the reduction view.

// CHECK-LABEL: @reduction_single_dim_dropped
// CHECK: nv_tensor_ir.reduce: domain_source<loops = [p0 = 128, r1 = 64], result = (p0), tensor_source<arg0, 0, "(128,64):(1,128)">[p0, r1]>
nv_tensor_ir.graph @reduction_single_dim_dropped(
        %in0: tensor<128x64xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 128]>}) -> (tensor<128xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1]>}) {
    %reduce = reduce(%in0)<dimensions = [1], reduction_mode = <add>> : tensor<128x64xf32> -> tensor<128xf32>
    results %reduce : tensor<128xf32>
}

// -----

// CHECK-LABEL: @reduction_noncontiguous_dims_dropped
// CHECK: nv_tensor_ir.reduce: domain_source<loops = [p0 = 3, r1 = 2, r2 = 4], result = (p0), tensor_source<arg0, 0, "(2,3,4):(1,2,6)">[r1, p0, r2]>
nv_tensor_ir.graph @reduction_noncontiguous_dims_dropped(
        %in0: tensor<2x3x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2, 6]>}) -> (tensor<3xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [2]>}) {
    %reduce = reduce(%in0)<dimensions = [0, 2], reduction_mode = <add>> : tensor<2x3x4xf32> -> tensor<3xf32>
    results %reduce : tensor<3xf32>
}

// -----

// The inputs of a reduce_ud are the operands of one domain and share its
// loop list.
// CHECK-LABEL: @reduction_ud_dropped
// CHECK: nv_tensor_ir.reduce_ud: domain_source<loops = [p0 = 8, p1 = 64, r2 = 32], result = (p0, p1), tensor_source<arg0, 0, "(8,32,64):(1,8,256)">[p0, r2, p1], tensor_source<arg1, 0, "(8,32,64):(1,8,256)">[p0, r2, p1]>
nv_tensor_ir.graph @reduction_ud_dropped(
        %in0: tensor<8x32x64xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8, 256]>},
        %in1: tensor<8x32x64xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8, 256]>}) -> (tensor<8x64xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 256]>}, tensor<8x64xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 256]>}) {
    %reduce:2 = reduce_ud(%in0, %in1)<
        dimensions = [1], identity = [0.0 : f32, 0.0 : f32]>
        (%lhs0: f32, %lhs1: f32, %rhs0: f32, %rhs1: f32) {
      %sum0 = arith.addf %lhs0, %rhs0 : f32
      %sum1 = arith.addf %lhs1, %rhs1 : f32
      nv_tensor_ir.yield %sum0, %sum1 : f32, f32
    } : tensor<8x32x64xf32>, tensor<8x32x64xf32> -> tensor<8x64xf32>, tensor<8x64xf32>
    results %reduce#0, %reduce#1 : tensor<8x64xf32>, tensor<8x64xf32>
}

// -----

//===----------------------------------------------------------------------===//
// ReshapeOp
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @reduction_reshape
// CHECK: nv_tensor_ir.transpose: domain_source<loops = [p0 = 2, p1 = 2, p2 = 8, p3 = 16, r4 = 4, r5 = 16], result = (p0, p1*p2, p3), tensor_source<arg0, 0, "(2,4,8,16,16,2):(1,2,8,64,2048,1024)">[p0, r4, p2, r5, p3, p1]>
nv_tensor_ir.graph @reduction_reshape(
        %in0: tensor<2x4x8x16x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2, 8, 64, 1024]>}) -> (tensor<2x16x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2, 32]>}) {
    %reduce = reduce(%in0)<dimensions = [1, 3], reduction_mode = <add>> : tensor<2x4x8x16x32xf32> -> tensor<2x1x8x1x32xf32>
    %transposed = transpose %reduce permutation = [4, 3, 2, 1, 0] : tensor<2x1x8x1x32xf32> -> tensor<32x1x8x1x2xf32>
    %reshaped = reshape %transposed : tensor<32x1x8x1x2xf32> -> tensor<16x16x2xf32>
    %reshape = transpose %reshaped permutation = [2, 1, 0] : tensor<16x16x2xf32> -> tensor<2x16x16xf32>
    results %reshape : tensor<2x16x16xf32>
}

// -----

//===----------------------------------------------------------------------===//
// BroadcastOp
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @reduction_broadcast
// CHECK: nv_tensor_ir.broadcast: domain_source<loops = [p0 = 2, p1 = 4, p2 = 8, p3 = 256, p4 = 32, r5 = 4, r6 = 16], result = (p0, p1, p2, p3, p4), tensor_source<arg0, 0, "(2,4,8,16,32):(1,2,8,64,1024)">[p0, r5, p2, r6, p4]>
nv_tensor_ir.graph @reduction_broadcast(
        %in0: tensor<2x4x8x16x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2, 8, 64, 1024]>}) -> (tensor<2x4x8x256x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2, 8, 64, 16384]>}) {
    %reduce = reduce(%in0)<dimensions = [1, 3], reduction_mode = <add>> : tensor<2x4x8x16x32xf32> -> tensor<2x1x8x1x32xf32>
    %broadcast = broadcast %reduce : tensor<2x1x8x1x32xf32> -> tensor<2x4x8x256x32xf32>
    results %broadcast : tensor<2x4x8x256x32xf32>
}

// -----

// CHECK-LABEL: @reduction_dynamic_outer_broadcast
// CHECK: nv_tensor_ir.broadcast: domain_source<loops = [p0 = ?, p1 = 32, r2 = 32], result = (p0, p1), tensor_source<arg0, 0, "(?,32):(32,1)">[p0, r2]>
nv_tensor_ir.graph @reduction_dynamic_outer_broadcast(
        %in0: tensor<?x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [32, 1]>}) -> (tensor<?x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [32, 1]>}) {
    %reduce = reduce(%in0)<dimensions = [1], reduction_mode = <add>> : tensor<?x32xf32> -> tensor<?x1xf32>
    %rows = dim %reduce dimension = 0 : tensor<?x1xf32>
    %broadcast = broadcast %reduce dynamic_dims(%rows) : tensor<?x1xf32> -> tensor<?x32xf32>
    results %broadcast : tensor<?x32xf32>
}

// -----

//===----------------------------------------------------------------------===//
// TransposeOp
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @reduction_transpose
// CHECK: nv_tensor_ir.transpose: domain_source<loops = [p0 = 32, p1 = 8, p2 = 2, r3 = 4, r4 = 16], result = (p0, 1, p1, 1, p2), tensor_source<arg0, 0, "(2,4,8,16,32):(1,2,8,64,1024)">[p2, r3, p1, r4, p0]>
nv_tensor_ir.graph @reduction_transpose(
        %in0: tensor<2x4x8x16x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2, 8, 64, 1024]>}) -> (tensor<32x1x8x1x2xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 512, 32, 512, 256]>}) {
    %reduce = reduce(%in0)<dimensions = [1, 3], reduction_mode = <add>> : tensor<2x4x8x16x32xf32> -> tensor<2x1x8x1x32xf32>
    %transpose = transpose %reduce permutation = [4, 3, 2, 1, 0] : tensor<2x1x8x1x32xf32> -> tensor<32x1x8x1x2xf32>
    results %transpose : tensor<32x1x8x1x2xf32>
}
