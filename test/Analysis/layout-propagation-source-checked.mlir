// RUN: tensor_ir-opt %s --layout-propagation-pipeline --split-input-file -o /dev/null

// Dynamic extents along an iota's active axis are supported.
nv_tensor_ir.graph @dynamic_iota(%n: index) -> tensor<?xsi32> {
  %r = iota dimension = 0 dynamic_dims(%n) : tensor<?xsi32>
  results %r : tensor<?xsi32>
}

// -----

nv_tensor_ir.graph @dynamic_iota_broadcast_axis(%a: tensor<?x16xf32>) -> tensor<?x16xf32> {
  %n = dim %a dimension = 0 : tensor<?x16xf32>
  %i = iota dimension = 1 dynamic_dims(%n) : tensor<?x16xf32>
  %r = add %a, %i : tensor<?x16xf32>
  results %r : tensor<?x16xf32>
}

// -----

// A reshape that drops a unit axis with a dynamic stride is supported.
nv_tensor_ir.graph @dynamic_reshape(%a: tensor<1x?xf32>) -> tensor<?xf32> {
  %n = dim %a dimension = 1 : tensor<1x?xf32>
  %r = reshape %a dynamic_dims(%n) : tensor<1x?xf32> -> tensor<?xf32>
  results %r : tensor<?xf32>
}

// -----

nv_tensor_ir.graph @static_stride_reshape(
    %a: tensor<1x?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 1]>}) -> tensor<?xf32> {
  %n = dim %a dimension = 1 : tensor<1x?xf32>
  %r = reshape %a dynamic_dims(%n) : tensor<1x?xf32> -> tensor<?xf32>
  results %r : tensor<?xf32>
}

// -----

nv_tensor_ir.graph @dynamic_matmul(%a: tensor<?x32xf32>,
    %b: tensor<32x16xf32>) -> tensor<?x16xf32> {
  %m = matmul(%a, %b) : (tensor<?x32xf32>, tensor<32x16xf32>) -> tensor<?x16xf32>
  results %m : tensor<?x16xf32>
}

// -----

nv_tensor_ir.graph @dynamic_reduced_dimension(%a: tensor<8x?xf32>) -> tensor<8x1xf32> {
  %r = reduce(%a) <dimensions = [1], reduction_mode = <add>> : tensor<8x?xf32> -> tensor<8x1xf32>
  results %r : tensor<8x1xf32>
}

// -----

nv_tensor_ir.graph @dynamic_user_reduction(%a: tensor<8x?xf32>) -> tensor<8x1xf32> {
  %r = reduce_ud(%a) <dimensions = [1], identity = [0.0 : f32]>
      (%lhs: f32, %rhs: f32) {
    %sum = arith.addf %lhs, %rhs : f32
    nv_tensor_ir.yield %sum : f32
  } : tensor<8x?xf32> -> tensor<8x1xf32>
  results %r : tensor<8x1xf32>
}

// -----

// The inputs of a user-defined reduction have compatible, not identical,
// shapes.
nv_tensor_ir.graph @mixed_reduction(%a: tensor<?x16xf32>,
    %b: tensor<4x16xf32>) -> (tensor<4x1xf32>, tensor<4x1xf32>) {
  %r:2 = reduce_ud(%a, %b) <dimensions = [1], identity = [0.0 : f32, 0.0 : f32]>
      (%lhs0: f32, %lhs1: f32, %rhs0: f32, %rhs1: f32) {
    %s0 = arith.addf %lhs0, %rhs0 : f32
    %s1 = arith.addf %lhs1, %rhs1 : f32
    nv_tensor_ir.yield %s0, %s1 : f32, f32
  } : tensor<?x16xf32>, tensor<4x16xf32> -> tensor<4x1xf32>, tensor<4x1xf32>
  results %r#0, %r#1 : tensor<4x1xf32>, tensor<4x1xf32>
}

// -----

// Concatenations along dynamic extents split at their seams.
nv_tensor_ir.graph @dynamic_concat(%a: tensor<?x8xf32>,
    %b: tensor<4x8xf32>) -> tensor<?x8xf32> {
  %r = concatenate %a, %b dimension = 0 : (tensor<?x8xf32>, tensor<4x8xf32>) -> tensor<?x8xf32>
  results %r : tensor<?x8xf32>
}
