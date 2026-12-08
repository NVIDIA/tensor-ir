// RUN: tensor_ir-opt %s \
// RUN:   --pass-pipeline='builtin.module(tir-decompose-reshape,nv_tensor_ir.graph(materialize-default-strides),tir-bufferize,func.func(tir-normalize,tile-selection,tir-form-grid))' \
// RUN:   --split-input-file | FileCheck %s --implicit-check-not='{{[^_]}}layout =' \
// RUN:   --implicit-check-not='iteration_space' \
// RUN:   --implicit-check-not='tile_size' --implicit-check-not='result_views' \
// RUN:   --implicit-check-not='result_layouts' \
// RUN:   --implicit-check-not='nv_tensor_ir.iter_space' \
// RUN:   --implicit-check-not='bufferization.' \
// RUN:   --implicit-check-not='ptr.to_ptr'

// CHECK-LABEL: func.func @pointwise_dispatch(
//  CHECK-SAME: %[[LHS:[^:]+]]: memref<32x64xf32, strided<[64, 1]>>
//  CHECK-SAME: %[[RHS:[^:]+]]: memref<32x64xf32, strided<[64, 1]>>
//  CHECK-SAME: %[[OUT:[^:]+]]: memref<32x64xf32, strided<[64, 1]>>
//       CHECK: scf.forall (%[[LINEAR:.*]]) in (32)
//       CHECK: %[[VIEW0:.*]] = memref.reinterpret_cast %[[LHS]] to offset: [0], sizes: [2048], strides: [1]
//       CHECK: %[[LTILE:.*]] = nv_tensor_ir.load %[[VIEW0]] tile_indices [%[[LINEAR]]], alignment 4
//       CHECK: %[[VIEW1:.*]] = memref.reinterpret_cast %[[RHS]] to offset: [0], sizes: [2048], strides: [1]
//       CHECK: %[[RTILE:.*]] = nv_tensor_ir.load %[[VIEW1]] tile_indices [%[[LINEAR]]], alignment 4
//       CHECK: %[[SUM:.*]] = nv_tensor_ir.add %[[LTILE]], %[[RTILE]] : tensor<64xf32>
//       CHECK: %[[VIEW2:.*]] = memref.reinterpret_cast %[[OUT]] to offset: [0], sizes: [2048], strides: [1]
//       CHECK: nv_tensor_ir.store %[[SUM]], %[[VIEW2]] tile_indices [%[[LINEAR]]], alignment 4
//       CHECK: } {mapping = [#gpu.block<x>]}
nv_tensor_ir.graph @pointwise(
    %lhs: tensor<32x64xf32>, %rhs: tensor<32x64xf32>)
    -> tensor<32x64xf32> attributes {tile_size = array<i32: 64>} {
  %sum = add %lhs, %rhs : tensor<32x64xf32>
  results %sum : tensor<32x64xf32>
}

// -----

// A statically unit outer tile count maps directly to coordinate zero. Grid
// formation must not emit remainder or division by one for that dimension.
// CHECK-LABEL: func.func @unit_outer_tile_count_dispatch(
//       CHECK: scf.forall (%[[LINEAR:.*]]) in (4) {
//       CHECK: %[[ZERO:.*]] = arith.constant 0 : index
//   CHECK-NOT: arith.remui
//   CHECK-NOT: arith.divui
//       CHECK: nv_tensor_ir.load {{.*}} tile_indices [0, %[[LINEAR]]]
//       CHECK: nv_tensor_ir.store {{.*}} tile_indices [0, %[[LINEAR]]]
nv_tensor_ir.graph @unit_outer_tile_count(
    %input: tensor<4x64xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [128, 1]>})
    -> (tensor<4x64xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [128, 1]>})
    attributes {tile_size = array<i32: 4, 16>} {
  %result = cos %input : tensor<4x64xf32>
  results %result : tensor<4x64xf32>
}

// -----

// Dynamic extents and explicit dynamic strides remain descriptor values in
// the staged memref ABI. The output extent determines the runtime grid bound.
// CHECK-LABEL: func.func @dynamic_dispatch(
//  CHECK-SAME: %[[INPUT:[^:]+]]: memref<?x32xf32, strided<[?, 1]>>
//  CHECK-SAME: %[[OUTPUT:[^:]+]]: memref<?x32xf32, strided<[?, 1]>>
//   CHECK-NOT: memref.extract_strided_metadata
//       CHECK: %[[SIZE:.*]] = memref.dim %[[OUTPUT]]
//       CHECK: arith.ceildivui %[[SIZE]]
//       CHECK: scf.forall (%[[LINEAR:.*]]) in (%{{.*}})
//       CHECK: nv_tensor_ir.load %[[INPUT]] tile_indices [%[[LINEAR]], 0], alignment 4
//       CHECK: nv_tensor_ir.cos
//       CHECK: nv_tensor_ir.store {{.*}}, %[[OUTPUT]] tile_indices [%[[LINEAR]], 0], alignment 4
//       CHECK: } {mapping = [#gpu.block<x>]}
nv_tensor_ir.graph @dynamic(
    %input: tensor<?x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, 1]>})
    -> (tensor<?x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, 1]>})
    attributes {tile_size = array<i32: 4, 32>} {
  %result = cos %input : tensor<?x32xf32>
  results %result : tensor<?x32xf32>
}

// -----

// The layout chain is represented by the logical input view. None of the
// layout-only TensorIR operations survive into the tiled computation.
// CHECK-LABEL: func.func @layout_chain_dispatch(
//  CHECK-SAME: %[[INPUT:[^:]+]]: memref<1024xf32>
//       CHECK: scf.forall
//       CHECK: %[[VIEW3:.*]] = memref.reinterpret_cast %[[INPUT]] to offset: [768], sizes: [16, 16], strides: [1, 16]
//       CHECK: nv_tensor_ir.load %[[VIEW3]] tile_indices [%{{.*}}, %{{.*}}], alignment 4
//   CHECK-NOT: nv_tensor_ir.slice
//   CHECK-NOT: nv_tensor_ir.reshape
//   CHECK-NOT: nv_tensor_ir.transpose
//       CHECK: nv_tensor_ir.store
nv_tensor_ir.graph @layout_chain(%input: tensor<1024xf32>)
    -> tensor<16x16xf32> attributes {tile_size = array<i32: 8, 8>} {
  %slice = slice %input starts = [768] limits = [1024] strides = [1]
      : tensor<1024xf32> -> tensor<256xf32>
  %reshape = reshape %slice : tensor<256xf32> -> tensor<16x16xf32>
  %transpose = transpose %reshape permutation = [1, 0]
      : tensor<16x16xf32> -> tensor<16x16xf32>
  results %transpose : tensor<16x16xf32>
}

// -----

// The slice selects input[0, 3+2*j]. With storage stride 2 its address is
// 6+4*j; broadcasting repeats that row three times. A 2x4 output tile needs
// ceil(3/2)*ceil(9/4)=6 blocks, including partial tiles on both axes.
// The flattened block index maps to column = block % 3, row = block / 3.
// CHECK-LABEL: func.func @strided_slice_broadcast_dispatch(
//  CHECK-SAME: %[[INPUT:[^:]+]]: memref<1x21xf32, strided<[0, 2]>>
//  CHECK-SAME: %[[OUTPUT:[^:]+]]: memref<3x9xf32, strided<[9, 1]>>
//       CHECK: scf.forall (%[[BLOCK:.*]]) in (6)
//       CHECK: %[[COLUMNS:.*]] = arith.constant 3 : index
//       CHECK: %[[COL:.*]] = arith.remui %[[BLOCK]], %[[COLUMNS]] : index
//       CHECK: %[[ROW:.*]] = arith.divui %[[BLOCK]], %[[COLUMNS]] : index
//       CHECK: %[[VIEW:.*]] = memref.reinterpret_cast %[[INPUT]] to offset: [6], sizes: [9], strides: [4]
//       CHECK: %[[LOAD:.*]] = nv_tensor_ir.load %[[VIEW]] tile_indices [%[[COL]]], {{.*}}to tensor<4xf32>
//       CHECK: %[[ROW_TILE:.*]] = nv_tensor_ir.reshape %[[LOAD]] : tensor<4xf32> -> tensor<1x4xf32>
//       CHECK: %[[WIDE:.*]] = nv_tensor_ir.broadcast %[[ROW_TILE]] : tensor<1x4xf32> -> tensor<2x4xf32>
//       CHECK: %[[NEG:.*]] = nv_tensor_ir.neg %[[WIDE]] : tensor<2x4xf32>
//       CHECK: nv_tensor_ir.store %[[NEG]], %[[OUTPUT]] tile_indices [%[[ROW]], %[[COL]]]
nv_tensor_ir.graph @strided_slice_broadcast(
    %input: tensor<1x21xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [0, 2]>})
    -> tensor<3x9xf32> attributes {tile_size = array<i32: 2, 4>} {
  %slice = slice %input starts = [0, 3] limits = [1, 21] strides = [1, 2]
      : tensor<1x21xf32> -> tensor<1x9xf32>
  %wide = broadcast %slice : tensor<1x9xf32> -> tensor<3x9xf32>
  %result = neg %wide : tensor<3x9xf32>
  results %result : tensor<3x9xf32>
}

// -----

// CHECK-LABEL: func.func @multi_output_dispatch(
//  CHECK-SAME: %[[INPUT:[^:]+]]: memref<64xf32>
//  CHECK-SAME: %[[SUM_OUT:[^:]+]]: memref<64xf32>
//  CHECK-SAME: %[[PROD_OUT:[^:]+]]: memref<64xf32>
//       CHECK: %[[TILE:.*]] = nv_tensor_ir.load
//       CHECK: %[[SUM:.*]] = nv_tensor_ir.add %[[TILE]], %[[TILE]]
//       CHECK: nv_tensor_ir.store %[[SUM]]
//       CHECK: %[[PROD:.*]] = nv_tensor_ir.mul %[[TILE]], %[[TILE]]
//       CHECK: nv_tensor_ir.store %[[PROD]]
nv_tensor_ir.graph @multi_output(%input: tensor<64xf32>)
    -> (tensor<64xf32>, tensor<64xf32>)
    attributes {tile_size = array<i32: 16>} {
  %sum = add %input, %input : tensor<64xf32>
  %product = mul %input, %input : tensor<64xf32>
  results %sum, %product : tensor<64xf32>, tensor<64xf32>
}

// -----

// Floating-point iotas use an unsigned integer tile until the final uitofp.
// CHECK-LABEL: func.func @float_iota_dispatch(
//  CHECK-SAME: %[[OUTPUT:[^:]+]]: memref<128xf32>
//       CHECK: scf.forall
//       CHECK: %[[IOTA:.*]] = nv_tensor_ir.iota dimension = 0 : tensor<64xui32>
//       CHECK: %[[OFFSET:.*]] = builtin.unrealized_conversion_cast %{{.*}} : i32 to ui32
//       CHECK: %[[SPLAT:.*]] = nv_tensor_ir.splat %[[OFFSET]] : tensor<64xui32>
//       CHECK: %[[INDEX:.*]] = nv_tensor_ir.add %[[IOTA]], %[[SPLAT]] : tensor<64xui32>
//       CHECK: %[[SIGNLESS:.*]] = builtin.unrealized_conversion_cast %[[INDEX]]
//  CHECK-SAME: : tensor<64xui32> to tensor<64xi32>
//       CHECK: %[[FLOAT:.*]] = arith.uitofp %[[SIGNLESS]]
//  CHECK-SAME: : tensor<64xi32> to tensor<64xf32>
//       CHECK: nv_tensor_ir.store %[[FLOAT]], %[[OUTPUT]]
nv_tensor_ir.graph @float_iota() -> tensor<128xf32>
    attributes {tile_size = array<i32: 64>} {
  %result = iota dimension = 0 : tensor<128xf32>
  results %result : tensor<128xf32>
}

// -----

// An input used by both the root tile and a reduction tile must be loaded at
// both requested shapes. The reduction reads its one operand, a pointwise
// function of the input, in that operand's own layout.
// CHECK-LABEL: func.func @reduction_tile_cache_dispatch(
//       CHECK: %[[ROOT_TILE:.*]] = nv_tensor_ir.load
//  CHECK-SAME: to tensor<4x4xf32>
//       CHECK: %[[REDUCE_TILE:.*]] = nv_tensor_ir.load
//  CHECK-SAME: to tensor<4x128xf32>
//       CHECK: %[[SQUARED:.*]] = nv_tensor_ir.mul %[[REDUCE_TILE]], %[[REDUCE_TILE]] : tensor<4x128xf32>
//       CHECK: %[[SUM:.*]] = nv_tensor_ir.reduce(%[[SQUARED]])
//  CHECK-SAME: tensor<4x128xf32> -> tensor<4x1xf32>
//       CHECK: %[[RESULT:.*]] = nv_tensor_ir.mul %[[ROOT_TILE]], {{.*}} : tensor<4x4xf32>
//       CHECK: nv_tensor_ir.store %[[RESULT]]
nv_tensor_ir.graph @reduction_tile_cache(%input: tensor<64x128xf32>)
    -> tensor<64x128xf32> attributes {tile_size = array<i32: 4, 4>} {
  %squared = mul %input, %input : tensor<64x128xf32>
  %sum = reduce(%squared)<dimensions = [1], reduction_mode = <add>>
      : tensor<64x128xf32> -> tensor<64x1xf32>
  %count = constant dense<128.0> : tensor<64x1xf32>
  %mean = div %sum, %count : tensor<64x1xf32>
  %wide = broadcast %mean : tensor<64x1xf32> -> tensor<64x128xf32>
  %result = mul %input, %wide : tensor<64x128xf32>
  results %result : tensor<64x128xf32>
}

// -----

// A matmul dimension whose static extent fits in one output tile must be read
// at coordinate zero, even when the broadcast batch leaves multiple grid tiles.
// CHECK-LABEL: func.func @matmul_full_tile_coordinate_dispatch(
//       CHECK: scf.forall (%[[BATCH:.*]]) in (2)
//       CHECK: nv_tensor_ir.load
//       CHECK: nv_tensor_ir.load {{.*}} tile_indices [0, 0]
//       CHECK: nv_tensor_ir.matmul
//       CHECK: nv_tensor_ir.store {{.*}} tile_indices [%[[BATCH]], 0, 0]
nv_tensor_ir.graph @matmul_full_tile_coordinate(
    %lhs: tensor<1x8x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [256, 32, 1]>},
    %rhs: tensor<1x32x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [512, 16, 1]>})
    -> (tensor<8x8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [128, 16, 1]>})
    attributes {tile_size = array<i32: 4, 8, 16>} {
  %product = matmul(%lhs, %rhs)
      : (tensor<1x8x32xf32>, tensor<1x32x16xf32>) -> tensor<1x8x16xf32>
  %result = broadcast %product
      : tensor<1x8x16xf32> -> tensor<8x8x16xf32>
  results %result : tensor<8x8x16xf32>
}

// -----

// Load the varying dimension once through a view without the leading and
// trailing unit dimensions, restore them, and broadcast the tile.
// CHECK-LABEL: func.func @leading_and_trailing(
//  CHECK-SAME:   %[[INPUT:[^:]+]]: memref<6xf32>
//  CHECK-SAME:   %[[OUTPUT:[^:]+]]: memref<4x6x8xf32, strided<[128, 16, 1]>>
func.func @leading_and_trailing(%input: memref<6xf32>,
    %output: memref<4x6x8xf32, strided<[128, 16, 1]>>) attributes {
  nv_tensor_ir.bufferized_program,
  tile_size = array<i32: 2, 2, 4>
} {
  %input_tensor = bufferization.to_tensor %input restrict
      : memref<6xf32> to tensor<6xf32>
  %expanded = nv_tensor_ir.reshape %input_tensor
      : tensor<6xf32> -> tensor<1x6x1xf32>
  //       CHECK:   scf.forall (%[[BID:.*]]) in (12) {
  //       CHECK:     %[[TWO:.*]] = arith.constant 2 : index
  //       CHECK:     %[[DEPTH:.*]] = arith.remui %[[BID]], %[[TWO]] : index
  //       CHECK:     %[[REST:.*]] = arith.divui %[[BID]], %[[TWO]] : index
  //       CHECK:     %[[THREE:.*]] = arith.constant 3 : index
  //       CHECK:     %[[COLUMN:.*]] = arith.remui %[[REST]], %[[THREE]] : index
  //       CHECK:     %[[ROW:.*]] = arith.divui %[[REST]], %[[THREE]] : index
  //       CHECK:     %[[VIEW:.*]] = memref.reinterpret_cast %[[INPUT]] to offset: [0], sizes: [6], strides: [1]
  //       CHECK:     %[[LOAD:.*]] = nv_tensor_ir.load %[[VIEW]] tile_indices [%[[COLUMN]]]
  //  CHECK-SAME:      : memref<6xf32, strided<[1]>> to tensor<2xf32>
  //       CHECK:     %[[TILE:.*]] = nv_tensor_ir.reshape %[[LOAD]] : tensor<2xf32> -> tensor<1x2x1xf32>
  //       CHECK:     %[[BROADCAST:.*]] = nv_tensor_ir.broadcast %[[TILE]] : tensor<1x2x1xf32> -> tensor<2x2x4xf32>
  %result = nv_tensor_ir.broadcast %expanded
      : tensor<1x6x1xf32> -> tensor<4x6x8xf32>
  //       CHECK:     nv_tensor_ir.store %[[BROADCAST]], %[[OUTPUT]] tile_indices [%[[ROW]], %[[COLUMN]], %[[DEPTH]]]
  bufferization.materialize_in_destination %result in restrict writable %output
      : (tensor<4x6x8xf32>, memref<4x6x8xf32, strided<[128, 16, 1]>>) -> ()
  return
}

// -----

// The varying dimension preserves its dynamic extent and stride; the unit
// broadcast dimension leaves the view, and the loaded tile is reshaped and
// broadcast.
// CHECK-LABEL: func.func @dynamic_broadcast(
//  CHECK-SAME:   %[[INPUT:[^:]+]]: memref<?xf32, strided<[?]>>
//  CHECK-SAME:   %[[OUTPUT:[^:]+]]: memref<4x?xf32, strided<[?, 1]>>
func.func @dynamic_broadcast(%input: memref<?xf32, strided<[?]>>,
    %output: memref<4x?xf32, strided<[?, 1]>>) attributes {
  nv_tensor_ir.bufferized_program,
  tile_size = array<i32: 2, 8>
} {
  %input_tensor = bufferization.to_tensor %input restrict
      : memref<?xf32, strided<[?]>> to tensor<?xf32>
  %size = nv_tensor_ir.dim %input_tensor dimension = 0 : tensor<?xf32>
  %expanded = nv_tensor_ir.reshape %input_tensor dynamic_dims(%size)
      : tensor<?xf32> -> tensor<1x?xf32>
  //       CHECK:   %[[SIZE:.*]] = memref.dim %[[INPUT]]
  //       CHECK:   %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %[[STRIDE:[^ ]+]] = memref.extract_strided_metadata %[[INPUT]]
  //       CHECK:   %[[COUNT:.*]] = arith.ceildivui
  //       CHECK:   scf.forall (%[[BID:.*]]) in (%{{.*}}) {
  //       CHECK:     %[[COLUMN:.*]] = arith.remui %[[BID]], %[[COUNT]] : index
  //       CHECK:     %[[ROW:.*]] = arith.divui %[[BID]], %[[COUNT]] : index
  //       CHECK:     %[[VIEW:.*]] = memref.reinterpret_cast %[[INPUT]] to offset: [0], sizes: [%[[SIZE]]], strides: [%[[STRIDE]]]
  //       CHECK:     %[[LOAD:.*]] = nv_tensor_ir.load %[[VIEW]] tile_indices [%[[COLUMN]]]
  //  CHECK-SAME:      : memref<?xf32, strided<[?]>> to tensor<8xf32>
  //       CHECK:     %[[TILE:.*]] = nv_tensor_ir.reshape %[[LOAD]] : tensor<8xf32> -> tensor<1x8xf32>
  //       CHECK:     %[[BROADCAST:.*]] = nv_tensor_ir.broadcast %[[TILE]] : tensor<1x8xf32> -> tensor<2x8xf32>
  %result = nv_tensor_ir.broadcast %expanded dynamic_dims(%size)
      : tensor<1x?xf32> -> tensor<4x?xf32>
  //       CHECK:     nv_tensor_ir.store %[[BROADCAST]], %[[OUTPUT]] tile_indices [%[[ROW]], %[[COLUMN]]]
  bufferization.materialize_in_destination %result in restrict writable %output
      : (tensor<4x?xf32>, memref<4x?xf32, strided<[?, 1]>>) -> ()
  return
}

// -----

// The operand plan selects M and N from different output dimensions. The
// result plan restores the transposed layout and broadcasts the batch tile.
// CHECK-LABEL: func.func @transposed_broadcast_matmul
//       CHECK: scf.forall (%[[LINEAR:.*]]) in (12)
//       CHECK: %[[M:.*]] = arith.remui %[[LINEAR]],
//       CHECK: %[[REST:.*]] = arith.divui %[[LINEAR]],
//       CHECK: %[[N:.*]] = arith.remui %[[REST]],
//       CHECK: %[[BATCH:.*]] = arith.divui %[[REST]],
//       CHECK: %[[LHS:.*]] = nv_tensor_ir.load {{.*}} tile_indices [%[[M]], 0]
//  CHECK-SAME: to tensor<2x8xf32>
//       CHECK: %[[RHS:.*]] = nv_tensor_ir.load {{.*}} tile_indices [0, %[[N]]]
//  CHECK-SAME: to tensor<8x2xf32>
//       CHECK: %[[PRODUCT:.*]] = nv_tensor_ir.matmul(%[[LHS]], %[[RHS]])
//       CHECK: %[[TRANSPOSED:.*]] = nv_tensor_ir.transpose %[[PRODUCT]] permutation = [1, 0]
//       CHECK: %[[RESHAPED:.*]] = nv_tensor_ir.reshape %[[TRANSPOSED]] : tensor<2x2xf32> -> tensor<1x2x2xf32>
//       CHECK: %[[BROADCAST:.*]] = nv_tensor_ir.broadcast %[[RESHAPED]] : tensor<1x2x2xf32> -> tensor<2x2x2xf32>
//       CHECK: nv_tensor_ir.store %[[BROADCAST]], {{.*}} tile_indices [%[[BATCH]], %[[N]], %[[M]]]
nv_tensor_ir.graph @transposed_broadcast_matmul(%a: tensor<1x4x8xf32>,
    %b: tensor<1x8x6xf32>)
    -> (tensor<3x6x4xf32>) attributes {
  tile_size = array<i32: 2, 2, 2>
} {
  %product = nv_tensor_ir.matmul(%a, %b)
      : (tensor<1x4x8xf32>, tensor<1x8x6xf32>) -> tensor<1x4x6xf32>
  %transposed = nv_tensor_ir.transpose %product permutation = [0, 2, 1]
      : tensor<1x4x6xf32> -> tensor<1x6x4xf32>
  %result = nv_tensor_ir.broadcast %transposed
      : tensor<1x6x4xf32> -> tensor<3x6x4xf32>
  nv_tensor_ir.results %result : tensor<3x6x4xf32>
}

// -----

// Both results of one user-defined reduction must share the tiled reduction.
// CHECK-LABEL: func.func @multi_result_reduction
//       CHECK: scf.forall (%[[BID:.*]]) in (2)
//       CHECK: %[[A:.*]] = nv_tensor_ir.load {{.*}} tile_indices [%[[BID]], 0]
//  CHECK-SAME: to tensor<2x8xf32>
//       CHECK: %[[B:.*]] = nv_tensor_ir.load {{.*}} tile_indices [%[[BID]], 0]
//  CHECK-SAME: to tensor<2x8xf16>
//       CHECK: %[[REDUCED:.*]]:2 = nv_tensor_ir.reduce_ud(%[[A]], %[[B]])
//  CHECK-SAME: dimensions = [1]
//       CHECK: nv_tensor_ir.yield
//       CHECK: } : tensor<2x8xf32>, tensor<2x8xf16> -> tensor<2xf32>, tensor<2xf16>
//   CHECK-NOT: nv_tensor_ir.reduce_ud
//       CHECK: nv_tensor_ir.store %[[REDUCED]]#0, %{{.*}} tile_indices [%[[BID]]]
//  CHECK-SAME: tensor<2xf32>, memref<4xf32, strided<[1]>>
//   CHECK-NOT: nv_tensor_ir.reduce_ud
//       CHECK: nv_tensor_ir.store %[[REDUCED]]#1, %{{.*}} tile_indices [%[[BID]]]
//  CHECK-SAME: tensor<2xf16>, memref<4xf16, strided<[1]>>
//   CHECK-NOT: nv_tensor_ir.reduce_ud
//       CHECK: return
nv_tensor_ir.graph @multi_result_reduction(%a_tile: tensor<4x8xf32>,
    %b_tile: tensor<4x8xf16>)
    -> (tensor<4x1xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}, tensor<4x1xf16> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) attributes {
  tile_size = array<i32: 2>
} {
  %r0, %r1 = nv_tensor_ir.reduce_ud(%a_tile, %b_tile)
      <dimensions = [1], identity = [0.0 : f32, 0.0 : f16]>
      (%acc0: f32, %acc1: f16, %v0: f32, %v1: f16) {
    %sum0 = arith.addf %acc0, %v0 : f32
    %sum1 = arith.addf %acc1, %v1 : f16
    nv_tensor_ir.yield %sum0, %sum1 : f32, f16
  }
      : tensor<4x8xf32>, tensor<4x8xf16> -> tensor<4x1xf32>, tensor<4x1xf16>
  nv_tensor_ir.results %r0, %r1 : tensor<4x1xf32>, tensor<4x1xf16>
}

// -----

// Packed 4-bit elements have 8-byte row pitch at stride 16, which is not a
// multiple of 16 bytes (128 bits), so non-coalesced tiles must disable TMA.
// CHECK-LABEL: func.func @fp4_row_stride_8_bytes_dispatch
//       CHECK: nv_tensor_ir.load %{{.*}} allow_tma false : memref<4x12xf4E2M1FN, strided<[16, 1]>> to tensor<4x8xf4E2M1FN>
//       CHECK: nv_tensor_ir.store %{{.*}} allow_tma false : tensor<4x8xf4E2M1FN>, memref<4x12xf4E2M1FN, strided<[16, 1]>>
nv_tensor_ir.graph @fp4_row_stride_8_bytes(
    %in: tensor<4x12xf4E2M1FN> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1], alignment = 16>}
) -> (tensor<4x12xf4E2M1FN> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1], alignment = 16>})
attributes {tile_size = array<i32: 4, 8>} {
  nv_tensor_ir.results %in : tensor<4x12xf4E2M1FN>
}
