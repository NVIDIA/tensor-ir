// RUN: split-file %s %t
// RUN: tensor_ir-opt %t/discovered.mlir -split-input-file \
// RUN:   -discover-iteration-space-info \
// RUN:   -convert-tensor-to-cuda-tile="tile-size=2,2" \
// RUN:   | tensor_ir-opt -split-input-file | FileCheck %s --check-prefix=DISC
// RUN: tensor_ir-opt %t/explicit.mlir -split-input-file \
// RUN:   -convert-tensor-to-cuda-tile \
// RUN:   | tensor_ir-opt -split-input-file | FileCheck %s --check-prefix=EXPLICIT

// RUN: tensor_ir-opt %t/host-launch.mlir --split-input-file -materialize-default-strides -discover-iteration-space-info -convert-tensor-to-cuda-tile="tile-size=8,16" | FileCheck %t/host-launch.mlir
// RUN: tensor_ir-opt %t/automatic-tiles.mlir --split-input-file -materialize-default-strides -discover-iteration-space-info -convert-tensor-to-cuda-tile | FileCheck %t/automatic-tiles.mlir

//--- discovered.mlir

// A uniform scalar is a value, not a tensor descriptor. Its splat must use
// the scalar argument directly and feed the tensor computation.
// DISC-LABEL: entry @scalar_splat
// DISC-SAME: (%[[S:[^:]+]]: tile<f32>, %[[IN:[^:]+]]: tile<ptr<f32>>,
// DISC-SAME: %[[OUT:[^:]+]]: tile<ptr<f32>>)
// DISC: %[[VIEW:.+]] = make_tensor_view %[[IN]],
// DISC: %[[OUT_VIEW:.+]] = make_tensor_view %[[OUT]],
// DISC: %[[PART:.+]] = make_partition_view %[[VIEW]]
// DISC: %[[COUNTS:.+]]:2 = get_index_space_shape %[[PART]]
// DISC: %[[LOAD_PART:.+]] = make_partition_view %[[VIEW]]
// DISC: %[[LOADED:.+]], %{{.+}} = load_view_tko weak %[[LOAD_PART]]
// DISC: %[[RESHAPED:.+]] = reshape %[[S]] : tile<f32> -> tile<1x1xf32>
// DISC: %[[SPLAT:.+]] = broadcast %[[RESHAPED]]
// DISC-SAME: : tile<1x1xf32> -> tile<2x2xf32>
// DISC: %[[SUM:.+]] = addf %[[LOADED]], %[[SPLAT]]
// DISC: %[[OUT_PART:.+]] = make_partition_view %[[OUT_VIEW]]
// DISC: store_view_tko weak %[[SUM]], %[[OUT_PART]]
nv_tensor_ir.graph @scalar_splat(%s: f32, %a: tensor<8x8xf32>)
    -> tensor<8x8xf32> {
  %b = splat %s : tensor<8x8xf32>
  %r = add %a, %b : tensor<8x8xf32>
  results %r : tensor<8x8xf32>
}

//--- explicit.mlir

// The dynamic input defines the iteration-space extents. An unused static
// peer must not replace that definition or introduce static-size clamping.
// EXPLICIT-LABEL: entry @static_peer
// EXPLICIT-SAME: (%[[IN:[^:]+]]: tile<ptr<f32>>,
// EXPLICIT-SAME: %[[M:[^:]+]]: tile<i32>, %[[N:[^:]+]]: tile<i32>,
// EXPLICIT-SAME: %[[PEER:[^:]+]]: tile<ptr<f32>>, %[[OUT:[^:]+]]: tile<ptr<f32>>,
// EXPLICIT: %[[MB:.+]] = assume bounded<0, ?>, %[[M]] : tile<i32>
// EXPLICIT: %[[NB:.+]] = assume bounded<0, ?>, %[[N]] : tile<i32>
// EXPLICIT: %[[STRIDE:.+]] = assume bounded<0, ?>, %[[NB]] : tile<i32>
// EXPLICIT: %[[VIEW:.+]] = make_tensor_view %[[IN]],
// EXPLICIT-SAME: shape = [%[[MB]], %[[NB]]], strides = [%[[STRIDE]], 1]
// EXPLICIT-NOT: make_tensor_view %[[PEER]]
// EXPLICIT: %[[OUT_VIEW:.+]] = make_tensor_view %[[OUT]],
// EXPLICIT: %[[BLOCK:.+]], %{{.+}}, %{{.+}} = get_tile_block_id
// EXPLICIT: %[[GRID_PART:.+]] = make_partition_view %[[VIEW]]
// EXPLICIT: %[[GRID:.+]]:2 = get_index_space_shape %[[GRID_PART]]
// EXPLICIT: %[[IN_PART:.+]] = make_partition_view %[[VIEW]]
// EXPLICIT: %[[LOADED:.+]], %{{.+}} = load_view_tko weak %[[IN_PART]]
// EXPLICIT-NOT: load_view_tko
// EXPLICIT: %[[ZERO:.+]] = constant <f32: 0.000000e+00> : tile<2x2xf32>
// EXPLICIT: %[[RELU:.+]] = maxf %[[ZERO]], %[[LOADED]] propagate_nan
// EXPLICIT: %[[OUT_PART:.+]] = make_partition_view %[[OUT_VIEW]]
// EXPLICIT: store_view_tko weak %[[RELU]], %[[OUT_PART]]
nv_tensor_ir.graph @static_peer(
    %a: tensor<?x?xf32> {
      nv_tensor_ir.iter_space_map = affine_map<(d0, d1) -> (d0, d1)>},
    %b: tensor<8x8xf32> {
      nv_tensor_ir.iter_space_map = affine_map<(d0, d1) -> (d0, d1)>})
    -> tensor<?x?xf32> {
  %r = relu_fwd %a {
    nv_tensor_ir.iter_space_map = affine_map<(d0, d1) -> (d0, d1)>}
    : tensor<?x?xf32>
  results %r : tensor<?x?xf32>
}

// -----

// Unused arguments are legal. With only rank-three operations but a rank-two
// unused input, mixed-rank tile selection must include the output rank and
// skip the non-tensor uniform argument.
// EXPLICIT-LABEL: entry @output_rank
// EXPLICIT-SAME: (%[[IN:[^:]+]]: tile<ptr<f32>>, %{{[^:]+}}: tile<f32>,
// EXPLICIT-SAME: %[[OUT:[^:]+]]: tile<ptr<f32>>)
// EXPLICIT-NOT: make_tensor_view %[[IN]]
// EXPLICIT: %[[OUT_VIEW:.+]] = make_tensor_view %[[OUT]], shape = [8, 8, 4]
// EXPLICIT: %[[VALUE:.+]] = constant <f32: 1.000000e+00> : tile<2x2x2xf32>
// EXPLICIT: %[[OUT_PART:.+]] = make_partition_view %[[OUT_VIEW]]
// EXPLICIT-SAME: partition_view<tile=(2x2x2),
// EXPLICIT: store_view_tko weak %[[VALUE]], %[[OUT_PART]]
nv_tensor_ir.graph @output_rank(
    %a: tensor<8x8xf32> {
      nv_tensor_ir.iter_space_map = affine_map<(d0, d1, d2) -> (d0, d1)>},
    %s: f32) -> tensor<8x8x4xf32> {
  %r = "nv_tensor_ir.constant"() {
    value = dense<1.0> : tensor<8x8x4xf32>,
    nv_tensor_ir.iter_space_map = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
  } : () -> tensor<8x8x4xf32>
  results %r : tensor<8x8x4xf32>
}

// -----

// A size-one peer of a dynamic input omits its unit dimension from the view,
// so its load takes only the column coordinate and needs no clamping against
// the dynamic row extent. The loaded row is reshaped and then broadcast into
// the dynamic input's tile shape.
// EXPLICIT-LABEL: entry @dynamic_broadcast_peer
// EXPLICIT-SAME: (%[[IN:[^:]+]]: tile<ptr<f32>>, %{{[^:]+}}: tile<i32>,
// EXPLICIT-SAME: %[[PEER:[^:]+]]: tile<ptr<f32>>, %[[OUT:[^:]+]]: tile<ptr<f32>>,
// EXPLICIT: %[[VIEW:.+]] = make_tensor_view %[[IN]],
// EXPLICIT: %[[PEER_VIEW:.+]] = make_tensor_view %[[PEER]], shape = [8], strides = [1]
// EXPLICIT: %[[OUT_VIEW:.+]] = make_tensor_view %[[OUT]],
// EXPLICIT: %[[GRID_PART:.+]] = make_partition_view %[[VIEW]]
// EXPLICIT: %[[GRID:.+]]:2 = get_index_space_shape %[[GRID_PART]]
// EXPLICIT: %[[IN_PART:.+]] = make_partition_view %[[VIEW]]
// EXPLICIT: %[[LOADED:.+]], %{{.+}} = load_view_tko weak %[[IN_PART]]
// EXPLICIT: %[[PEER_PART:.+]] = make_partition_view %[[PEER_VIEW]]
// EXPLICIT: %[[COL:.+]] = remi %{{.+}}, %[[GRID]]#1 unsigned
// EXPLICIT-NOT: get_index_space_shape %[[PEER_PART]]
// EXPLICIT: %[[PEER_TILE:.+]], %{{.+}} = load_view_tko weak %[[PEER_PART]][%[[COL]]]
// EXPLICIT-SAME: -> tile<2xf32>, token
// EXPLICIT: %[[PEER_ROW:.+]] = reshape %[[PEER_TILE]] : tile<2xf32> -> tile<1x2xf32>
// EXPLICIT: %[[BROADCAST:.+]] = broadcast %[[PEER_ROW]]
// EXPLICIT-SAME: : tile<1x2xf32> -> tile<2x2xf32>
// EXPLICIT: %[[SUM:.+]] = addf %[[LOADED]], %[[BROADCAST]]
// EXPLICIT: %[[OUT_PART:.+]] = make_partition_view %[[OUT_VIEW]]
// EXPLICIT: store_view_tko weak %[[SUM]], %[[OUT_PART]]
nv_tensor_ir.graph @dynamic_broadcast_peer(
    %a: tensor<?x8xf32> {
      nv_tensor_ir.iter_space_map = affine_map<(d0, d1) -> (d0, d1)>},
    %b: tensor<1x8xf32> {
      nv_tensor_ir.iter_space_map = affine_map<(d0, d1) -> (d0, d1)>})
    -> tensor<?x8xf32> {
  %rows = dim %a dimension = 0 : tensor<?x8xf32>
  %broadcast = broadcast %b dynamic_dims(%rows) {
    nv_tensor_ir.iter_space_map = affine_map<(d0, d1) -> (d0, d1)>}
    : tensor<1x8xf32> -> tensor<?x8xf32>
  %r = add %a, %broadcast {
    nv_tensor_ir.iter_space_map = affine_map<(d0, d1) -> (d0, d1)>}
    : tensor<?x8xf32>
  results %r : tensor<?x8xf32>
}

//--- host-launch.mlir
// Reduction loops do not contribute dimensions to the runtime launch grid.
module {
  nv_tensor_ir.graph @dynamic_matmul(
      %a: tensor<?x?xf16>, %b: tensor<?x?xf16>) -> tensor<?x?xf16> {
    %c = "nv_tensor_ir.matmul"(%a, %b) : (tensor<?x?xf16>, tensor<?x?xf16>) -> tensor<?x?xf16>
    results %c : tensor<?x?xf16>
  }
}

// The grid is ceil(M / 8) * ceil(N / 16); K contributes no dimension.
// CHECK-LABEL: func.func @dynamic_matmul_dispatch(
// CHECK-SAME: %[[A:[^:]+]]: memref<?x?xf16>, %[[B:[^:]+]]: memref<?x?xf16>, %[[C:[^:]+]]: memref<?x?xf16>)
// CHECK-NOT: memref.dim
// CHECK: %[[M:.+]] = memref.dim %[[A]], %c0{{(_[0-9]+)?}} :
// CHECK: %[[M_DIV:.+]] = arith.divui %[[M]], %c8 : index
// CHECK: %[[M_CEIL:.+]] = arith.addi %[[M_DIV]], %{{.+}} : index
// CHECK: %[[M_TILES:.+]] = arith.minui %[[M_CEIL]], %{{.+}} : index
// CHECK: %[[M_PROD:.+]] = arith.muli %{{.+}}, %[[M_TILES]] : index
// CHECK: %[[M_GRID:.+]] = arith.select %{{.+}}, %{{.+}}, %[[M_PROD]] : index
// CHECK-NOT: memref.dim
// CHECK: %[[N:.+]] = memref.dim %[[B]], %c1{{(_[0-9]+)?}} :
// CHECK: %[[N_DIV:.+]] = arith.divui %[[N]], %c16 : index
// CHECK: %[[N_CEIL:.+]] = arith.addi %[[N_DIV]], %{{.+}} : index
// CHECK: %[[N_TILES:.+]] = arith.minui %[[N_CEIL]], %{{.+}} : index
// CHECK: %[[PROD:.+]] = arith.muli %[[M_GRID]], %[[N_TILES]] : index
// CHECK: %[[GRID:.+]] = arith.select %{{.+}}, %{{.+}}, %[[PROD]] : index
// CHECK-NOT: memref.dim
// CHECK: nv_tensor_ir.launch @cuda_tile_module::@dynamic_matmul blocks in(%[[GRID]], %[[ONE:[^,]+]], %[[ONE]])
// CHECK-SAME: args(%[[A]], %[[B]], %[[C]] :
// CHECK-LABEL: entry @dynamic_matmul
// CHECK: nv_tensor_ir.kernel_metadata = #nv_tensor_ir.kernel_metadata<
// CHECK-SAME: signature = (memref<?x?xf16>, memref<?x?xf16>, memref<?x?xf16>) -> ()

// -----

// CHECK-LABEL: func.func @unused_dispatch(
// CHECK-SAME: %[[INPUT:[^:]+]]: memref<?xf32>, %[[UNUSED:[^:]+]]: memref<?x?xf32>,
// CHECK: memref.dim %[[INPUT]]
// CHECK-NOT: memref.dim %[[UNUSED]]
// CHECK: nv_tensor_ir.launch
// CHECK-LABEL: entry @unused(
// CHECK-COUNT-2: make_tensor_view
// CHECK-NOT: make_tensor_view
// CHECK: return
module {
  nv_tensor_ir.graph @unused(%input: tensor<?xf32>, %unused: tensor<?x?xf32>)
      -> tensor<?xf32> {
    %result = abs %input : tensor<?xf32>
    results %result : tensor<?xf32>
  }
}

//--- automatic-tiles.mlir
// Automatic tile selection ignores unused inputs of another rank.
// CHECK-LABEL: entry @static_unused(
// CHECK: make_partition_view {{.*}} : partition_view<tile=(8), tensor_view<8xf32
module {
  nv_tensor_ir.graph @static_unused(%unused: tensor<8x8xf32>, %input: tensor<8xf32>)
      -> tensor<8xf32> {
    %result = abs %input : tensor<8xf32>
    results %result : tensor<8xf32>
  }
}

// -----

// CHECK-LABEL: entry @dynamic_unused(
// CHECK: make_partition_view {{.*}} : partition_view<tile=(2), tensor_view<?xf32
module {
  nv_tensor_ir.graph @dynamic_unused(%unused: tensor<?x?xf32>, %input: tensor<?xf32>)
      -> tensor<?xf32> {
    %result = abs %input : tensor<?xf32>
    results %result : tensor<?xf32>
  }
}
