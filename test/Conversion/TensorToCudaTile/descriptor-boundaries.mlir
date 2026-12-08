// RUN: tensor_ir-opt -layout-propagation-pipeline %s -split-input-file | FileCheck %s
// RUN: tensor_ir-opt %s -split-input-file -layout-propagation-pipeline="persistence-mode=static sm-count=148" | FileCheck %s --check-prefix=SMALL

// CHECK-LABEL: entry @scalar_input
// CHECK-SAME: (%[[INPUT:[^:]+]]: tile<ptr<f32>>, %{{[^:]+}}: tile<i32>, %[[OUTPUT:[^:]+]]: tile<ptr<f32>>, %{{[^:]+}}: tile<i32>)
// CHECK: make_tensor_view %[[INPUT]], shape = [
// CHECK: %[[TILE:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: %[[ABS:[^ ]+]] = absf %[[TILE]]
// CHECK: make_tensor_view %[[OUTPUT]], shape = [
// CHECK: store_view_tko weak %[[ABS]],
// An unused scalar before a dynamic tensor is not a kernel argument; the
// output pointer must follow the complete input descriptor. Each buffer is
// passed with its dynamic extent, and the flattened view extent is computed
// inside the kernel.
nv_tensor_ir.graph @scalar_input(%scale: f32, %a: tensor<?x8xf32>)
    -> tensor<?x8xf32> attributes {tile_size = array<i32: 4>} {
  %r = abs %a : tensor<?x8xf32>
  results %r : tensor<?x8xf32>
}

// -----

// With no input tensors, tile selection must use the output tensor rank.
// CHECK-LABEL: entry @constant_output
// CHECK: constant <f32: 2.000000e+00> : tile<4xf32>
// CHECK: store_view_tko
nv_tensor_ir.graph @constant_output() -> tensor<8x8xf32> attributes {tile_size = array<i32: 4>} {
  %r = nv_tensor_ir.constant dense<2.0> : tensor<8x8xf32>
  results %r : tensor<8x8xf32>
}

// -----

// Capping inferred divisibility must not truncate the actual row-major stride:
// 1073741824 * 4 = 4294967296, which needs more than 32 bits.
// CHECK-LABEL: entry @divisibility_saturation
// CHECK: strides = [4294967296, 4, 1]
// CHECK: load_view_tko
// CHECK: store_view_tko
nv_tensor_ir.graph @divisibility_saturation(
    %a: tensor<?x1073741824x4xf32>) -> tensor<?x1073741824x4xf32> attributes {tile_size = array<i32: 1, 4, 4>} {
  %r = abs %a : tensor<?x1073741824x4xf32>
  results %r : tensor<?x1073741824x4xf32>
}

// -----

// One tile fits within the requested residency: no persistence loop is needed.
// CHECK-LABEL: entry @persistent_small
// CHECK: load_view_tko
// CHECK: store_view_tko
// SMALL-LABEL: entry @persistent_small
// SMALL-NOT: for
// SMALL: return
nv_tensor_ir.graph @persistent_small(%a: tensor<2x2xf32>)
    -> tensor<2x2xf32> attributes {tile_size = array<i32: 4>} {
  %r = abs %a : tensor<2x2xf32>
  results %r : tensor<2x2xf32>
}

// -----

// A uniform scalar is a value, not a tensor descriptor. Its splat must use
// the scalar argument directly and feed the tensor computation.
// CHECK-LABEL: entry @scalar_splat
// CHECK-SAME: (%[[SCALAR:[^:]+]]: tile<f32>,
// CHECK: %[[LOADED:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: %[[RESHAPED:[^ ]+]] = reshape %[[SCALAR]] : tile<f32> -> tile<1xf32>
// CHECK: %[[SPLAT:[^ ]+]] = broadcast %[[RESHAPED]] : tile<1xf32> -> tile<4xf32>
// CHECK: %[[SUM:[^ ]+]] = addf %[[LOADED]], %[[SPLAT]]
// CHECK: store_view_tko weak %[[SUM]],
nv_tensor_ir.graph @scalar_splat(%s: f32, %a: tensor<8x8xf32>)
    -> tensor<8x8xf32> attributes {tile_size = array<i32: 4>} {
  %b = splat %s : tensor<8x8xf32>
  %r = add %a, %b : tensor<8x8xf32>
  results %r : tensor<8x8xf32>
}

// -----

// The dynamic input defines the iteration-space extents. An unused static
// peer must not replace that definition or introduce static-size clamping.
// CHECK-LABEL: entry @static_peer
// CHECK: load_view_tko
// CHECK: maxf
// CHECK: store_view_tko
nv_tensor_ir.graph @static_peer(
    %a: tensor<?x?xf32>,
    %b: tensor<8x8xf32>)
    -> tensor<?x?xf32> attributes {tile_size = array<i32: 4>} {
  %r = relu_fwd %a
    : tensor<?x?xf32>
  results %r : tensor<?x?xf32>
}

// -----

// Unused arguments are legal. With only rank-three operations but a rank-two
// unused input, mixed-rank tile selection must include the output rank and
// skip the non-tensor uniform argument.
// CHECK-LABEL: entry @output_rank
// CHECK: constant <f32: 1.000000e+00>
// CHECK: store_view_tko
nv_tensor_ir.graph @output_rank(
    %a: tensor<8x8xf32>,
    %s: f32) -> tensor<8x8x4xf32> attributes {tile_size = array<i32: 4>} {
  %r = "nv_tensor_ir.constant"() {
    value = dense<1.0> : tensor<8x8x4xf32>} : () -> tensor<8x8x4xf32>
  results %r : tensor<8x8x4xf32>
}

// -----

// A size-one peer loads one row through a view without its unit dimension
// before broadcasting across the dynamic axis.
// CHECK-LABEL: entry @dynamic_broadcast_peer
// CHECK: %[[LOADED:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: %[[PEER:[^, ]+]], %{{[^ ]+}} = load_view_tko {{.*}} -> tile<4xf32>
// CHECK: %[[ROW:[^ ]+]] = reshape %[[PEER]] : tile<4xf32> -> tile<1x4xf32>
// CHECK: %[[BROADCAST:[^ ]+]] = broadcast %[[ROW]] : tile<1x4xf32> -> tile<4x4xf32>
// CHECK: %[[SUM:[^ ]+]] = addf %[[LOADED]], %[[BROADCAST]]
// CHECK: store_view_tko weak %[[SUM]],
nv_tensor_ir.graph @dynamic_broadcast_peer(
    %a: tensor<?x8xf32>,
    %b: tensor<1x8xf32>)
    -> tensor<?x8xf32> attributes {tile_size = array<i32: 4, 4>} {
  %broadcast = broadcast %b
    : tensor<1x8xf32> -> tensor<?x8xf32>
  %r = add %a, %broadcast
    : tensor<?x8xf32>
  results %r : tensor<?x8xf32>
}

// -----

// Without a tile size, the tile analysis chooses one for a graph that only
// forwards its argument; the graph lowers to one kernel entry.
// CHECK-LABEL: entry @forward_argument
// CHECK: %[[TILE:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: store_view_tko weak %[[TILE]],
// CHECK-NOT: entry @
// CHECK-NOT: nv_tensor_ir.graph
nv_tensor_ir.graph @forward_argument(
    %arg0: tensor<128x128xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [128, 1]>})
    -> (tensor<128x128xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [128, 1]>}) {
  results %arg0 : tensor<128x128xf32>
}

// -----

// The same holds for a rank-3 graph.
// CHECK-LABEL: entry @forward_rank3_argument
// CHECK: %[[TILE:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: store_view_tko weak %[[TILE]],
nv_tensor_ir.graph @forward_rank3_argument(
    %arg0: tensor<4x32x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1024, 32, 1]>})
    -> (tensor<4x32x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1024, 32, 1]>}) {
  results %arg0 : tensor<4x32x32xf32>
}

// -----

// CHECK-LABEL: entry @fp4_broadcast
// CHECK-SAME: tile<ptr<f4E2M1FN>>
// CHECK: load_view_tko {{.*}} -> tile<{{[0-9x]+}}xf4E2M1FN>, token
// CHECK: ftof {{.*}} : tile<{{[0-9x]+}}xf4E2M1FN> -> tile<{{[0-9x]+}}xf32>
nv_tensor_ir.graph @fp4_broadcast(
    %input: tensor<16x1xf4E2M1FN> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2]>})
    -> tensor<16x8xf32> attributes {tile_size = array<i32: 16, 8>} {
  %tile = broadcast %input : tensor<16x1xf4E2M1FN> -> tensor<16x8xf4E2M1FN>
  %result = convert %tile : tensor<16x8xf4E2M1FN> -> tensor<16x8xf32>
  results %result : tensor<16x8xf32>
}
