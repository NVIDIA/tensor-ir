// RUN: tensor_ir-opt %s --split-input-file --pass-pipeline='builtin.module( \
// RUN:    nv_tensor_ir.graph(materialize-default-strides, tile-selection), \
// RUN:    tir-bufferize, func.func(tir-form-grid{reduction-tile-size=4}))' \
// RUN:   | FileCheck %s --check-prefixes=BASE,BASE4
// RUN: tensor_ir-opt %s --split-input-file --pass-pipeline='builtin.module( \
// RUN:    nv_tensor_ir.graph(materialize-default-strides, tile-selection), \
// RUN:    tir-bufferize, func.func(tir-form-grid{reduction-tile-size=1}))' \
// RUN:   | FileCheck %s --check-prefixes=BASE,BASE1
// RUN: tensor_ir-opt %s --split-input-file --pass-pipeline='builtin.module( \
// RUN:    nv_tensor_ir.graph(materialize-default-strides, tile-selection), \
// RUN:    tir-bufferize, func.func(tir-form-grid{reduction-tile-size=2}))' \
// RUN:   | FileCheck %s --check-prefixes=COMMON,TILE2
// RUN: tensor_ir-opt %s --split-input-file --pass-pipeline='builtin.module( \
// RUN:    nv_tensor_ir.graph(materialize-default-strides, tile-selection), \
// RUN:    tir-bufferize, func.func(tir-form-grid{reduction-tile-size=4}))' \
// RUN:   | FileCheck %s --check-prefixes=CHECK,COMMON,TILE4

// BASE-LABEL: func.func @splat_producer_dispatch(
// BASE-SAME: %[[SCALAR:[^:]+]]: f32
// BASE: scf.for
// BASE4: %[[SPLAT:.*]] = nv_tensor_ir.splat %[[SCALAR]] : tensor<4x4xf32>
// BASE1: %[[SPLAT:.*]] = nv_tensor_ir.splat %[[SCALAR]] : tensor<4x1xf32>
// BASE: nv_tensor_ir.add {{.*}}, %[[SPLAT]]
nv_tensor_ir.graph @splat_producer(%scalar: f32) -> tensor<4x1xf32>
    attributes {tile_size = array<i32: 4>} {
  %input = splat %scalar : tensor<4x8xf32>
  %result = reduce(%input) <dimensions = [1], reduction_mode = <add>>
      : tensor<4x8xf32> -> tensor<4x1xf32>
  results %result : tensor<4x1xf32>
}

// -----

// A broadcast source remains singleton along the contraction dimension, and
// each contraction strip reads the same source element.
// BASE-LABEL: func.func @broadcast_contraction_axis_dispatch(
// BASE: scf.for
// BASE: %[[LOAD:.*]] = nv_tensor_ir.load {{.*}} tile_indices [0]{{.*}} to tensor<4xf32>
// BASE: %[[COLUMN:.*]] = nv_tensor_ir.reshape %[[LOAD]] : tensor<4xf32> -> tensor<4x1xf32>
// BASE4: %[[BROADCAST:.*]] = nv_tensor_ir.broadcast %[[COLUMN]] : tensor<4x1xf32> -> tensor<4x4xf32>
// BASE4: nv_tensor_ir.add {{.*}}, %[[BROADCAST]]
// BASE1-NOT: nv_tensor_ir.broadcast
// BASE1: nv_tensor_ir.add {{.*}}, %[[COLUMN]]
// BASE: scf.yield
nv_tensor_ir.graph @broadcast_contraction_axis(%input: tensor<4x1xf32>)
    -> tensor<4x1xf32> attributes {tile_size = array<i32: 4>} {
  %wide = broadcast %input : tensor<4x1xf32> -> tensor<4x8xf32>
  %result = reduce(%wide) <dimensions = [1], reduction_mode = <add>>
      : tensor<4x8xf32> -> tensor<4x1xf32>
  results %result : tensor<4x1xf32>
}

// -----

// A broadcast along a parallel dimension still advances the source along the
// contraction dimension.
// BASE-LABEL: func.func @broadcast_parallel_axis_dispatch(
// BASE: scf.for %[[K:[^ ]+]] =
// BASE4: %[[LOAD:.*]] = nv_tensor_ir.load {{.*}} tile_indices [%[[K]]]{{.*}} to tensor<4xf32>
// BASE1: %[[LOAD:.*]] = nv_tensor_ir.load {{.*}} tile_indices [%[[K]]]{{.*}} to tensor<1xf32>
// BASE4: %[[ROW:.*]] = nv_tensor_ir.reshape %[[LOAD]] : tensor<4xf32> -> tensor<1x4xf32>
// BASE1: %[[ROW:.*]] = nv_tensor_ir.reshape %[[LOAD]] : tensor<1xf32> -> tensor<1x1xf32>
// BASE4: %[[BROADCAST:.*]] = nv_tensor_ir.broadcast %[[ROW]] : tensor<1x4xf32> -> tensor<4x4xf32>
// BASE1: %[[BROADCAST:.*]] = nv_tensor_ir.broadcast %[[ROW]] : tensor<1x1xf32> -> tensor<4x1xf32>
// BASE: nv_tensor_ir.add {{.*}}, %[[BROADCAST]]
nv_tensor_ir.graph @broadcast_parallel_axis(%input: tensor<1x8xf32>)
    -> tensor<4x1xf32> attributes {tile_size = array<i32: 4>} {
  %wide = broadcast %input : tensor<1x8xf32> -> tensor<4x8xf32>
  %result = reduce(%wide) <dimensions = [1], reduction_mode = <add>>
      : tensor<4x8xf32> -> tensor<4x1xf32>
  results %result : tensor<4x1xf32>
}

// -----

// Broadcasting a parallel dimension preserves neutral hardware load padding.
// CHECK-LABEL: func.func @parallel_broadcast_dispatch(
// CHECK-SAME: %[[INPUT:[^:]+]]: memref<1x14xf32, strided<[2, 1]>>
// CHECK: %[[LOOP:.*]] = scf.for %[[K:[^ ]+]] =
// CHECK:   %[[VIEW:.*]] = memref.reinterpret_cast %[[INPUT]]
// CHECK-SAME: sizes: [14], strides: [1]
// CHECK:   %[[LOAD:.*]] = nv_tensor_ir.load %[[VIEW]] tile_indices [%[[K]]], alignment 4, padding <zero>
// CHECK-SAME: to tensor<4xf32>
// CHECK:   %[[ROW:.*]] = nv_tensor_ir.reshape %[[LOAD]] : tensor<4xf32> -> tensor<1x4xf32>
// CHECK:   %[[BROADCAST:.*]] = nv_tensor_ir.broadcast %[[ROW]] : tensor<1x4xf32> -> tensor<2x4xf32>
// CHECK:   nv_tensor_ir.add {{.*}}, %[[BROADCAST]]
// CHECK-NOT: nv_tensor_ir.binary_select
// CHECK:   scf.yield
// CHECK: nv_tensor_ir.reduce(%[[LOOP]])
nv_tensor_ir.graph @parallel_broadcast(
    %input: tensor<1x14xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [2, 1]>})
    -> tensor<2x1xf32> attributes {tile_size = array<i32: 2>} {
  %broadcast = broadcast %input : tensor<1x14xf32> -> tensor<2x14xf32>
  %result = reduce(%broadcast) <dimensions = [1], reduction_mode = <add>>
      : tensor<2x14xf32> -> tensor<2x1xf32>
  results %result : tensor<2x1xf32>
}

// -----

// A broadcast contracting dimension does not advance the scalar load. The
// final partial strip needs an explicit mask, since the load is always in
// bounds.
// CHECK-LABEL: func.func @contracting_broadcast_dispatch(
// CHECK-SAME: %[[INPUT:[^:]+]]: memref<1x1xf32
// CHECK: %[[LOOP:.*]] = scf.for %[[K:[^ ]+]] =
// CHECK:   %[[VIEW:.*]] = memref.reinterpret_cast %[[INPUT]]
// CHECK-SAME: sizes: [1], strides: [1]
// CHECK:   %[[LOAD:.*]] = nv_tensor_ir.load %[[VIEW]] tile_indices [0], alignment 4 :
// CHECK-SAME: to tensor<1xf32>
// CHECK:   %[[SCALAR:.*]] = nv_tensor_ir.reshape %[[LOAD]] : tensor<1xf32> -> tensor<1x1xf32>
// CHECK:   %[[BROADCAST:.*]] = nv_tensor_ir.broadcast %[[SCALAR]] : tensor<1x1xf32> -> tensor<1x4xf32>
// CHECK:   arith.muli %[[K]],
// CHECK:   nv_tensor_ir.iota
// CHECK:   %[[MASKED:.*]] = nv_tensor_ir.binary_select {{.*}}, %[[BROADCAST]],
// CHECK:   nv_tensor_ir.add {{.*}}, %[[MASKED]]
// CHECK:   scf.yield
// CHECK: nv_tensor_ir.reduce(%[[LOOP]])
nv_tensor_ir.graph @contracting_broadcast(%input: tensor<1x1xf32>)
    -> tensor<1x1xf32> attributes {tile_size = array<i32: 1>} {
  %broadcast = broadcast %input : tensor<1x1xf32> -> tensor<1x14xf32>
  %result = reduce(%broadcast) <dimensions = [1], reduction_mode = <add>>
      : tensor<1x14xf32> -> tensor<1x1xf32>
  results %result : tensor<1x1xf32>
}

// -----

// A strip of 2x1 over a varying and a broadcast contracting axis does not
// broadcast the source, so the load is padded. A 2x2 strip broadcasts the
// source along the second axis, which requires an explicit mask.
// COMMON-LABEL: func.func @mixed_axis_broadcast_dispatch(
// TILE2: %[[LOAD:.*]] = nv_tensor_ir.load {{.*}}, padding <zero> {{.*}} to tensor<2xf32>
// TILE2: nv_tensor_ir.reshape %[[LOAD]] : tensor<2xf32> -> tensor<1x2x1xf32>
// TILE2-NOT: nv_tensor_ir.binary_select
// TILE4: %[[LOAD:.*]] = nv_tensor_ir.load {{.*}} to tensor<2xf32>
// TILE4: %[[STRIP:.*]] = nv_tensor_ir.reshape %[[LOAD]] : tensor<2xf32> -> tensor<1x2x1xf32>
// TILE4: %[[BROADCAST:.*]] = nv_tensor_ir.broadcast %[[STRIP]] : tensor<1x2x1xf32> -> tensor<1x2x2xf32>
// TILE4: %[[PRED:.*]] = nv_tensor_ir.reshape {{.*}} : tensor<2xi1> -> tensor<2x1xi1>
// TILE4: nv_tensor_ir.broadcast %[[PRED]] : tensor<2x1xi1> -> tensor<2x2xi1>
// TILE4: %[[AND:.*]] = nv_tensor_ir.and
// TILE4: %[[MASK:.*]] = nv_tensor_ir.reshape %[[AND]] : tensor<2x2xi1> -> tensor<1x2x2xi1>
// TILE4: nv_tensor_ir.binary_select %[[MASK]], %[[BROADCAST]], {{.*}} : tensor<1x2x2xf32>
nv_tensor_ir.graph @mixed_axis_broadcast(%input: tensor<1x13x1xf32>)
    -> tensor<1x1x1xf32> attributes {tile_size = array<i32: 1>} {
  %broadcast = broadcast %input : tensor<1x13x1xf32> -> tensor<1x13x5xf32>
  %result = reduce(%broadcast) <dimensions = [1, 2], reduction_mode = <add>>
      : tensor<1x13x5xf32> -> tensor<1x1x1xf32>
  results %result : tensor<1x1x1xf32>
}

// -----

// With single-element strips, the loop carries the reduction's exact result
// type and no final reduction or cast is needed.
// BASE1-LABEL: func.func @exact_result_dispatch(
// BASE1: %[[LOOP:.*]] = scf.for
// BASE1-NOT: builtin.unrealized_conversion_cast
// BASE1-NOT: nv_tensor_ir.reduce
// BASE1: nv_tensor_ir.reshape %[[LOOP]] : tensor<4x1xf32> -> tensor<4xf32>
nv_tensor_ir.graph @exact_result(%input: tensor<4x8xf32>) -> tensor<4x1xf32>
    attributes {tile_size = array<i32: 4>} {
  %result = reduce(%input) <dimensions = [1], reduction_mode = <add>>
      : tensor<4x8xf32> -> tensor<4x1xf32>
  results %result : tensor<4x1xf32>
}
