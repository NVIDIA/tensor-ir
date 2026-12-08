// RUN: split-file %s %t
// RUN: tensor_ir-opt %t/outline.mlir --outline-tensor-ir-kernel --split-input-file | FileCheck %t/outline.mlir --implicit-check-not=scf.forall --implicit-check-not=memref.collapse_shape --implicit-check-not=memref.cast

// RUN: tensor_ir-opt %t/metadata.mlir --split-input-file --pass-pipeline='builtin.module(nv_tensor_ir.graph(materialize-default-strides),tir-bufferize,func.func(tir-normalize,tile-selection,tir-form-grid),outline-tensor-ir-kernel)' \
// RUN:   | FileCheck %t/metadata.mlir --check-prefix=OUTLINE
// RUN: tensor_ir-opt %t/metadata.mlir --split-input-file --pass-pipeline='builtin.module(nv_tensor_ir.graph(materialize-default-strides),tir-bufferize,func.func(tir-normalize,tile-selection,tir-form-grid),outline-tensor-ir-kernel,func.func(canonicalize,convert-scf-to-cf),tir-host-abi-bridge,convert-tensor-to-cuda-tile,tir-host-to-llvm)' \
// RUN:   | FileCheck %t/metadata.mlir --check-prefix=FINAL

// RUN: tensor_ir-opt %t/views.mlir --outline-tensor-ir-kernel --split-input-file | FileCheck %t/views.mlir --check-prefix=OUTLINE --implicit-check-not=memref.collapse_shape --implicit-check-not=memref.cast
// RUN: tensor_ir-opt %t/views.mlir --split-input-file --pass-pipeline='builtin.module(outline-tensor-ir-kernel,func.func(canonicalize,convert-scf-to-cf),tir-host-abi-bridge,convert-tensor-to-cuda-tile,tir-host-to-llvm,llvm.func(canonicalize,cse))' \
// RUN:   | FileCheck %t/views.mlir --check-prefix=LOWERED --implicit-check-not=memref.collapse_shape --implicit-check-not=memref.cast --implicit-check-not=gpu.launch_func

// RUN: tensor_ir-opt %t/capture-all.mlir --outline-tensor-ir-kernel=capture-all-function-arguments --split-input-file | FileCheck %t/capture-all.mlir --implicit-check-not=scf.forall

//--- outline.mlir

func.func @copy(
    %input: memref<?xf32, strided<[?]>>,
    %output: memref<?xf32, strided<[?]>>,
    %size: index, %inputStride: index, %outputStride: index,
    %inputOffset: index, %outputOffset: index, %tiles: index) {
  scf.forall (%block) in (%tiles) {
    %inGrid = arith.cmpi ult, %block, %tiles : index
    %inView = memref.reinterpret_cast %input to offset: [%inputOffset], sizes: [%size], strides: [%inputStride]
        : memref<?xf32, strided<[?]>> to memref<?xf32, strided<[?], offset: ?>>
    %tile = nv_tensor_ir.load %inView tile_indices [%block], alignment 16, padding <zero>
        : memref<?xf32, strided<[?], offset: ?>> to tensor<32xf32>
    %outView = memref.reinterpret_cast %output to offset: [%outputOffset], sizes: [%size], strides: [%outputStride]
        : memref<?xf32, strided<[?]>> to memref<?xf32, strided<[?], offset: ?>>
    nv_tensor_ir.store %tile, %outView tile_indices [%block], alignment 16
        : tensor<32xf32>, memref<?xf32, strided<[?], offset: ?>>
  } {mapping = [#gpu.block<x>]}
  return
}

// A pre-existing host symbol forces a deterministic gpu.module suffix.
func.func private @kernels()

// A pre-existing dispatch-like symbol forces a deterministic unique suffix.
func.func private @two_outputs_dispatch()

func.func @two_outputs(%input: memref<32xf32>, %output0: memref<32xf32>,
                       %output1: memref<32xf32>) {
  scf.forall (%block) in (1) {
    %value = arith.constant 0.0 : f32
    memref.store %value, %output0[%block] : memref<32xf32>
  } {mapping = [#gpu.block<x>]}
  return
}

// CHECK-LABEL: module attributes {gpu.container_module}

// CHECK-LABEL: func.func @copy_dispatch(
// CHECK-SAME: %[[INPUT:[^:]+]]: memref<?xf32, strided<[?]>>
// CHECK-SAME: %[[OUTPUT:[^:]+]]: memref<?xf32, strided<[?]>>
// CHECK-SAME: %[[SIZE:[^:]+]]: index
// CHECK-SAME: %[[ISTRIDE:[^:]+]]: index
// CHECK-SAME: %[[OSTRIDE:[^:]+]]: index
// CHECK-SAME: %[[IOFFSET:[^:]+]]: index
// CHECK-SAME: %[[OOFFSET:[^:]+]]: index
// CHECK-SAME: %[[TILES:[^:)]+]]: index)
// CHECK-NEXT: %[[ONE:.*]] = arith.constant 1 : index
// CHECK-NEXT: gpu.launch_func @kernels_0::@copy
// CHECK-SAME: blocks in (%[[TILES]], %[[ONE]], %[[ONE]])
// CHECK-SAME: threads in (%[[ONE]], %[[ONE]], %[[ONE]])
// CHECK-SAME: args(%[[INPUT]] : memref<?xf32, strided<[?]>>,
// CHECK-SAME: %[[OUTPUT]] : memref<?xf32, strided<[?]>>,
// CHECK-SAME: %[[SIZE]] : index, %[[ISTRIDE]] : index, %[[OSTRIDE]] : index,
// CHECK-SAME: %[[IOFFSET]] : index, %[[OOFFSET]] : index)
// CHECK-NEXT: return
// CHECK-NEXT: }

// CHECK-LABEL: func.func private @kernels()
// CHECK-LABEL: func.func private @two_outputs_dispatch()

// CHECK-LABEL: func.func @two_outputs_dispatch_0(
// CHECK-SAME: %[[INPUT:[^:]+]]: memref<32xf32>
// CHECK-SAME: %[[OUT0:[^:]+]]: memref<32xf32>
// CHECK-SAME: %[[OUT1:[^:]+]]: memref<32xf32>)
// CHECK-NEXT: %[[GRID_ONE:.*]] = arith.constant 1 : index
// CHECK-NEXT: %[[THREAD_ONE:.*]] = arith.constant 1 : index
// CHECK-NEXT: gpu.launch_func @kernels_0::@two_outputs
// CHECK-SAME: blocks in (%[[GRID_ONE]], %[[THREAD_ONE]], %[[THREAD_ONE]])
// CHECK-SAME: threads in (%[[THREAD_ONE]], %[[THREAD_ONE]], %[[THREAD_ONE]])
// CHECK-SAME: args(%[[OUT0]] : memref<32xf32>)
// CHECK-NEXT: return
// CHECK-NEXT: }

// CHECK-LABEL: gpu.module @kernels_0 {
// CHECK-LABEL: func.func @copy(
// CHECK-SAME: %[[INPUT:[^:]+]]: memref<?xf32, strided<[?]>>
// CHECK-SAME: %[[OUTPUT:[^:]+]]: memref<?xf32, strided<[?]>>
// CHECK-SAME: %[[SIZE:[^:]+]]: index
// CHECK-SAME: %[[ISTRIDE:[^:]+]]: index
// CHECK-SAME: %[[OSTRIDE:[^:]+]]: index
// CHECK-SAME: %[[IOFFSET:[^:]+]]: index
// CHECK-SAME: %[[OOFFSET:[^:]+]]: index) attributes {gpu.kernel, nv_tensor_ir.kernel_metadata = {{.*}}uses_pdl = false>}
// CHECK: %[[BLOCK:.*]] = gpu.block_id x
// CHECK: %[[GRID:.*]] = gpu.grid_dim x
// CHECK: arith.cmpi ult, %[[BLOCK]], %[[GRID]] : index
// CHECK: %[[IVIEW:.*]] = memref.reinterpret_cast %[[INPUT]]
// CHECK-SAME: to offset: [%[[IOFFSET]]], sizes: [%[[SIZE]]], strides: [%[[ISTRIDE]]]
// CHECK-SAME: : memref<?xf32, strided<[?]>>
// CHECK-SAME: to memref<?xf32, strided<[?], offset: ?>>
// CHECK: %[[TILE:.*]] = nv_tensor_ir.load %[[IVIEW]]
// CHECK-SAME: tile_indices [%[[BLOCK]]], alignment 16, padding <zero>
// CHECK-SAME: : memref<?xf32, strided<[?], offset: ?>> to tensor<32xf32>
// CHECK: %[[OVIEW:.*]] = memref.reinterpret_cast %[[OUTPUT]]
// CHECK-SAME: to offset: [%[[OOFFSET]]], sizes: [%[[SIZE]]], strides: [%[[OSTRIDE]]]
// CHECK-SAME: : memref<?xf32, strided<[?]>>
// CHECK-SAME: to memref<?xf32, strided<[?], offset: ?>>
// CHECK: nv_tensor_ir.store %[[TILE]], %[[OVIEW]] tile_indices [%[[BLOCK]]], alignment 16
// CHECK-SAME: : tensor<32xf32>, memref<?xf32, strided<[?], offset: ?>>
// CHECK: return

// CHECK-LABEL: func.func @two_outputs(
// CHECK-SAME: %[[OUT0:[^:]+]]: memref<32xf32>) attributes {gpu.kernel, nv_tensor_ir.kernel_metadata = {{.*}}uses_pdl = false, static_grid = [1, 1, 1]>}
// CHECK: %[[BLOCK:.*]] = gpu.block_id x
// CHECK: %[[VALUE:.*]] = arith.constant 0.000000e+00 : f32
// CHECK: memref.store %[[VALUE]], %[[OUT0]][%[[BLOCK]]] : memref<32xf32>
// CHECK: return

// -----

// Views of the same host argument keep capture order. Unused host arguments
// disappear from the kernel signature, and nested regions use the sorted args.
// CHECK-LABEL: func.func @views_dispatch(
//  CHECK-SAME:    %[[INPUT:[^:]+]]: memref<4x8xf32>, %{{[^:]+}}: i32, %[[OUTPUT:[^:]+]]: memref<32xf32>, %[[PRED:[^:]+]]: i1)
//       CHECK:   %[[FLAT:.*]] = memref.collapse_shape %[[INPUT]]
//       CHECK:   %[[CAST:.*]] = memref.cast %[[FLAT]]
//       CHECK:   gpu.launch_func @kernels::@views
//  CHECK-SAME:    args(%[[CAST]] : memref<?xf32>, %[[FLAT]] : memref<32xf32>, %[[OUTPUT]] : memref<32xf32>, %[[PRED]] : i1)
// CHECK-LABEL: func.func @views(
//  CHECK-SAME:    %[[CAST:[^:]+]]: memref<?xf32>, %[[FLAT:[^:]+]]: memref<32xf32>, %[[OUT:[^:]+]]: memref<32xf32>, %[[PRED:[^:]+]]: i1)
//  CHECK-SAME:    signature = (memref<?xf32>, memref<32xf32>, memref<32xf32>, i1) -> ()
//       CHECK:   %[[ID:.*]] = gpu.block_id x
//       CHECK:   %[[ONE:.*]] = arith.constant 1.000000e+00 : f32
//       CHECK:   scf.if %[[PRED]]
//       CHECK:   %[[A:.*]] = memref.load %[[CAST]][%[[ID]]]
//       CHECK:   %[[B:.*]] = memref.load %[[FLAT]][%[[ID]]]
//       CHECK:   %[[SUM:.*]] = arith.addf %[[A]], %[[B]]
//       CHECK:   %[[RESULT:.*]] = arith.addf %[[SUM]], %[[ONE]]
//       CHECK:   memref.store %[[RESULT]], %[[OUT]][%[[ID]]]
//       CHECK:   return
func.func @views(%input: memref<4x8xf32>, %unused: i32,
                 %output: memref<32xf32>, %pred: i1) {
  %flat = memref.collapse_shape %input [[0, 1]]
      : memref<4x8xf32> into memref<32xf32>
  %cast = memref.cast %flat : memref<32xf32> to memref<?xf32>
  %one = arith.constant 1.0 : f32
  scf.forall (%x) in (32) {
    scf.if %pred {
      %a = memref.load %cast[%x] : memref<?xf32>
      %b = memref.load %flat[%x] : memref<32xf32>
      %sum = arith.addf %a, %b : f32
      %result = arith.addf %sum, %one : f32
      memref.store %result, %output[%x] : memref<32xf32>
    }
  } {mapping = [#gpu.block<x>]}
  return
}

// -----

// Host calls and region-bearing operations remain on the host. Multiple results
// and captures without host argument dependencies retain discovery order. Scalar
// arithmetic is rematerialized. The dynamic grid bound needs no parameter.
func.func private @capture_source() -> (index, index)

// CHECK-LABEL: func.func @host_setup_dispatch(
//  CHECK-SAME:    %[[TILES:[^:]+]]: index, %[[SIZE:[^:]+]]: index, %[[PRED:[^:]+]]: i1)
//       CHECK:   %[[PAIR:.*]]:2 = call @capture_source()
//       CHECK:   %[[SUM:.*]] = arith.addi %[[SIZE]], %[[SIZE]]
//       CHECK:   %[[SELECTED:.*]] = scf.if %[[PRED]] -> (index)
//       CHECK:     scf.yield %[[PAIR]]#0 : index
//       CHECK:   } else {
//       CHECK:     scf.yield %[[PAIR]]#1 : index
//       CHECK:   gpu.launch_func @kernels::@host_setup blocks in (%[[TILES]],
//  CHECK-SAME:    args(%[[SIZE]] : index, %[[SELECTED]] : index, %[[PAIR]]#1 : index, %[[PAIR]]#0 : index)
// CHECK-LABEL: func.func @host_setup(
//  CHECK-SAME:    %[[SIZE:[^:]+]]: index, %[[SELECTED:[^:]+]]: index, %[[SECOND:[^:]+]]: index, %[[FIRST:[^:]+]]: index)
//       CHECK:   %[[ID:.*]] = gpu.block_id x
//       CHECK:   %[[GRID:.*]] = gpu.grid_dim x
//       CHECK:   %[[SUM:.*]] = arith.addi %[[SIZE]], %[[SIZE]]
//       CHECK:   arith.addi %[[SECOND]], %[[ID]]
//       CHECK:   arith.addi %[[FIRST]], %[[SELECTED]]
//       CHECK:   arith.addi %[[SUM]], %[[GRID]]
func.func @host_setup(%tiles: index, %size: index, %pred: i1) {
  %first, %second = func.call @capture_source() : () -> (index, index)
  %sum = arith.addi %size, %size : index
  %selected = scf.if %pred -> index {
    scf.yield %first : index
  } else {
    scf.yield %second : index
  }
  scf.forall (%x) in (%tiles) {
    %a = arith.addi %second, %x : index
    %b = arith.addi %first, %selected : index
    %c = arith.addi %sum, %tiles : index
  } {mapping = [#gpu.block<x>]}
  return
}

// -----

// Each launch has its own signature, including kernels with no captures.
// CHECK-LABEL: func.func @independent_dispatch(
//  CHECK-SAME:    %[[INPUT:[^:]+]]: index, %[[OUT:[^:]+]]: memref<4xindex>,
//       CHECK:   gpu.launch_func @kernels::@independent
//  CHECK-SAME:    args(%[[INPUT]] : index, %[[OUT]] : memref<4xindex>)
//       CHECK:   gpu.launch_func @kernels::@independent_1
//   CHECK-NOT:   args(
// CHECK-LABEL: func.func @independent(
//  CHECK-SAME:    %[[INPUT:[^:]+]]: index, %[[OUT:[^:]+]]: memref<4xindex>)
//       CHECK:   %[[ID:.*]] = gpu.block_id x
//       CHECK:   memref.store %[[INPUT]], %[[OUT]][%[[ID]]]
// CHECK-LABEL: func.func @independent_1()
func.func @independent(%input: index, %output: memref<4xindex>,
                       %unused: memref<*xf32>,
                       %unused_static_offset: memref<16xf32, strided<[1], offset: 3>>,
                       %unused_dynamic_offset: memref<16xf32, strided<[1], offset: ?>>) {
  scf.forall (%x) in (4) {
    memref.store %input, %output[%x] : memref<4xindex>
  } {mapping = [#gpu.block<x>]}
  scf.forall (%x) in (4) {
  } {mapping = [#gpu.block<x>]}
  return
}

// -----

// A wrapper is renamed once for all of its launches, and kernels derived from
// different wrappers receive distinct symbols.
// CHECK-LABEL: func.func @collision_dispatch_0()
//       CHECK:   gpu.launch_func @kernels::@collision blocks in
//       CHECK:   gpu.launch_func @kernels::@collision_1 blocks in
// CHECK-LABEL: func.func @collision_dispatch()
//       CHECK:   gpu.launch_func @kernels::@collision_2 blocks in
//       CHECK: gpu.module @kernels
//       CHECK:   func.func @collision()
//       CHECK:   func.func @collision_1()
//       CHECK:   func.func @collision_2()
func.func @collision() {
  scf.forall (%x) in (1) {
  } {mapping = [#gpu.block<x>]}
  scf.forall (%x) in (2) {
  } {mapping = [#gpu.block<x>]}
  return
}
func.func @collision_dispatch() {
  scf.forall (%x) in (1) {
  } {mapping = [#gpu.block<x>]}
  return
}

// -----

// Arithmetic chains use the launch bound intrinsic even when the bound's only
// use in the body is through a captured expression.
// CHECK-LABEL: func.func @launch_bound_chain_dispatch(
//  CHECK-SAME:    %[[TILES:[^:]+]]: index, %[[OUT:[^:]+]]: memref<4xindex>)
//       CHECK:   %[[GRID:.*]] = arith.addi %[[TILES]],
//       CHECK:   gpu.launch_func @kernels::@launch_bound_chain blocks in (%[[GRID]],
//  CHECK-SAME:    args(%[[OUT]] : memref<4xindex>)
// CHECK-LABEL: func.func @launch_bound_chain(
//  CHECK-SAME:    %[[OUT:[^:]+]]: memref<4xindex>)
//   CHECK-NOT:   arith.addi
//       CHECK:   %[[ID:.*]] = gpu.block_id x
//   CHECK-NOT:   arith.addi
//       CHECK:   %[[GRID:.*]] = gpu.grid_dim x
//   CHECK-NOT:   arith.addi
//       CHECK:   %[[SQUARE:.*]] = arith.muli %[[GRID]], %[[GRID]]
//   CHECK-NOT:   arith.addi
//       CHECK:   memref.store %[[SQUARE]], %[[OUT]][%[[ID]]]
//   CHECK-NOT:   arith.addi
//       CHECK:   return
func.func @launch_bound_chain(%tiles: index, %output: memref<4xindex>) {
  %one = arith.constant 1 : index
  %grid = arith.addi %tiles, %one : index
  %square = arith.muli %grid, %grid : index
  scf.forall (%x) in (%grid) {
    memref.store %square, %output[%x] : memref<4xindex>
  } {mapping = [#gpu.block<x>]}
  return
}

// -----

// Every result of a rematerialized arithmetic operation stays in the kernel.
// CHECK-LABEL: func.func @scalar_chain_dispatch(
//  CHECK-SAME:    %[[LHS:[^:]+]]: i32, %[[RHS:[^:]+]]: i32, %[[OUT:[^:]+]]: memref<4xi32>)
//       CHECK:   gpu.launch_func @kernels::@scalar_chain
//  CHECK-SAME:    args(%[[LHS]] : i32, %[[RHS]] : i32, %[[OUT]] : memref<4xi32>)
// CHECK-LABEL: func.func @scalar_chain(
//  CHECK-SAME:    %[[LHS:[^:]+]]: i32, %[[RHS:[^:]+]]: i32, %[[OUT:[^:]+]]: memref<4xi32>)
//       CHECK:   %[[ID:.*]] = gpu.block_id x
//       CHECK:   %[[SUM:.*]], %[[OVERFLOW:.*]] = arith.addui_extended %[[LHS]], %[[RHS]]
//       CHECK:   scf.if %[[OVERFLOW]]
//       CHECK:   memref.store %[[SUM]], %[[OUT]][%[[ID]]]
func.func @scalar_chain(%lhs: i32, %rhs: i32, %output: memref<4xi32>) {
  %sum, %overflow = arith.addui_extended %lhs, %rhs : i32, i1
  scf.forall (%x) in (4) {
    scf.if %overflow {
      memref.store %sum, %output[%x] : memref<4xi32>
    }
  } {mapping = [#gpu.block<x>]}
  return
}

// -----

// Capture pruning omits unused and grid-bound arguments from the kernel ABI.
// CHECK-LABEL: func.func @required_dispatch(
//  CHECK-SAME:    %[[UNUSED:[^:]+]]: i32, %[[OUT:[^:]+]]: memref<4xindex>, %[[COUNT:[^:]+]]: index, %[[INPUT:[^:]+]]: index)
//       CHECK:   gpu.launch_func @kernels::@required blocks in (%[[COUNT]],
//  CHECK-SAME:    args(%[[OUT]] : memref<4xindex>, %[[INPUT]] : index)
// CHECK-LABEL: func.func @required(
//  CHECK-SAME:    %[[OUT:[^:]+]]: memref<4xindex>, %[[INPUT:[^:]+]]: index)
//       CHECK:   %[[ID:.*]] = gpu.block_id x
//       CHECK:   %[[GRID:.*]] = gpu.grid_dim x
//       CHECK:   %[[TWICE:.*]] = arith.addi %[[INPUT]], %[[INPUT]]
//       CHECK:   arith.cmpi ult, %[[ID]], %[[GRID]]
//       CHECK:   memref.store %[[TWICE]], %[[OUT]][%[[ID]]]
func.func @required(%unused: i32, %output: memref<4xindex>,
                    %count: index, %input: index) {
  %twice = arith.addi %input, %input : index
  scf.forall (%x) in (%count) {
    %inBounds = arith.cmpi ult, %x, %count : index
    memref.store %twice, %output[%x] : memref<4xindex>
  } {mapping = [#gpu.block<x>]}
  return
}

// -----

// An empty kernel has no captures even when the host function has arguments.
// CHECK-LABEL: func.func @empty_required_dispatch(
//  CHECK-SAME:    %[[UNUSED:[^:]+]]: i32, %[[OUT:[^:]+]]: memref<4xf32>)
//       CHECK:   gpu.launch_func @kernels::@empty_required
//   CHECK-NOT:   args(
//       CHECK:   return
// CHECK-LABEL: func.func @empty_required()
func.func @empty_required(%unused: i32, %output: memref<4xf32>) {
  scf.forall (%x) in (1) {
  } {mapping = [#gpu.block<x>]}
  return
}

// -----

// A constant SSA grid bound, as static persistence leaves it, is a static grid.
// CHECK-LABEL: func.func @constant_bound(
//  CHECK-SAME:    static_grid = [6, 1, 1]
func.func @constant_bound(%output: memref<6xindex>) {
  %grid = arith.constant 6 : index
  scf.forall (%x) in (%grid) {
    memref.store %x, %output[%x] : memref<6xindex>
  } {mapping = [#gpu.block<x>]}
  return
}

//--- metadata.mlir
// Metadata follows each graph through bufferization, outlining, and conversion.
// Each graph lowers to its own device entry with kernel metadata.
module @metadata {
// OUTLINE-LABEL: func.func @first_dispatch(
//       OUTLINE:   gpu.launch_func @kernels::@first
//   FINAL-LABEL: cuda_tile.module @cuda_tile_metadata
//         FINAL:   entry @first(
//         FINAL:   nv_tensor_ir.kernel_metadata = #nv_tensor_ir.kernel_metadata<kernel_name = "first"
//    FINAL-SAME:    signature = (memref<19xf32>, memref<19xf32>) -> (), uses_pdl = false, static_grid = [3, 1, 1]>
  nv_tensor_ir.graph @first(%input: tensor<19xf32>) -> tensor<19xf32>
      attributes {tile_size = array<i32: 8>} {
    %result = abs %input : tensor<19xf32>
    results %result : tensor<19xf32>
  }
// OUTLINE-LABEL: func.func @second_dispatch(
//       OUTLINE:   gpu.launch_func @kernels::@second
//         FINAL:   entry @second(
//         FINAL:   nv_tensor_ir.kernel_metadata = #nv_tensor_ir.kernel_metadata<kernel_name = "second"
//    FINAL-SAME:    signature = (memref<35xf32>, memref<35xf32>) -> (), uses_pdl = false, static_grid = [5, 1, 1]>
  nv_tensor_ir.graph @second(%input: tensor<35xf32>) -> tensor<35xf32>
      attributes {tile_size = array<i32: 8>} {
    %result = neg %input : tensor<35xf32>
    results %result : tensor<35xf32>
  }

//      FINAL:   entry @coalesced(
//      FINAL:   nv_tensor_ir.kernel_metadata = #nv_tensor_ir.kernel_metadata<kernel_name = "coalesced"
  nv_tensor_ir.graph @coalesced(%input: tensor<8x4xf32>) -> tensor<8x4xf32>
      attributes {tile_size = array<i32: 8>} {
    results %input : tensor<8x4xf32>
  }
}

//  OUTLINE-LABEL: gpu.module @kernels
//        OUTLINE:   func.func @first(
//   OUTLINE-SAME:    nv_tensor_ir.kernel_metadata = #nv_tensor_ir.kernel_metadata<kernel_name = "first"
//        OUTLINE:   func.func @second(
//   OUTLINE-SAME:    nv_tensor_ir.kernel_metadata = #nv_tensor_ir.kernel_metadata<kernel_name = "second"

// -----

// Outlining preserves the sliced view and block-derived tile coordinates.
// OUTLINE-LABEL: func.func @strided_slice_broadcast_dispatch(
//       OUTLINE: gpu.launch_func @{{[^: ]+}}::@strided_slice_broadcast
// OUTLINE-LABEL: func.func @strided_slice_broadcast(
//  OUTLINE-SAME: %[[INPUT:[^:]+]]: memref<1x21xf32, strided<[0, 2]>>
//  OUTLINE-SAME: %[[OUTPUT:[^:]+]]: memref<3x9xf32, strided<[9, 1]>>
//       OUTLINE: %[[BLOCK:.*]] = gpu.block_id x
//       OUTLINE: %[[COLUMNS:.*]] = arith.constant 3 : index
//       OUTLINE: %[[COL:.*]] = arith.remui %[[BLOCK]], %[[COLUMNS]] : index
//       OUTLINE: %[[ROW:.*]] = arith.divui %[[BLOCK]], %[[COLUMNS]] : index
//       OUTLINE: %[[VIEW:.*]] = memref.reinterpret_cast %[[INPUT]] to offset: [6], sizes: [9], strides: [4]
//       OUTLINE: %[[LOAD:.*]] = nv_tensor_ir.load %[[VIEW]] tile_indices [%[[COL]]]
//       OUTLINE: %[[ROW_TILE:.*]] = nv_tensor_ir.reshape %[[LOAD]]
//       OUTLINE: %[[WIDE:.*]] = nv_tensor_ir.broadcast %[[ROW_TILE]]
//       OUTLINE: %[[NEG:.*]] = nv_tensor_ir.neg %[[WIDE]]
//       OUTLINE: nv_tensor_ir.store %[[NEG]], %[[OUTPUT]] tile_indices [%[[ROW]], %[[COL]]]
nv_tensor_ir.graph @strided_slice_broadcast(
    %input: tensor<1x21xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [0, 2]>})
    -> tensor<3x9xf32> attributes {tile_size = array<i32: 2, 4>} {
  %slice = slice %input starts = [0, 3] limits = [1, 21] strides = [1, 2]
      : tensor<1x21xf32> -> tensor<1x9xf32>
  %wide = broadcast %slice : tensor<1x9xf32> -> tensor<3x9xf32>
  %result = neg %wide : tensor<3x9xf32>
  results %result : tensor<3x9xf32>
}

//--- views.mlir
// OUTLINE-LABEL: func.func @reshape_dispatch(
//  OUTLINE-SAME:    %[[INPUT:[^:]+]]: memref<4x8xf32>, %[[OUTPUT:[^:]+]]: memref<32xf32>)
//       OUTLINE:   %[[FLAT:.*]] = memref.collapse_shape %[[INPUT]]
//       OUTLINE:   %[[DYNAMIC:.*]] = memref.cast %[[FLAT]]
//       OUTLINE:   gpu.launch_func @kernels::@reshape
//  OUTLINE-SAME:    args(%[[DYNAMIC]] : memref<?xf32>, %[[FLAT]] : memref<32xf32>, %[[OUTPUT]] : memref<32xf32>)
// OUTLINE-LABEL: func.func @reshape(
//  OUTLINE-SAME:    %[[DYNAMIC:[^:]+]]: memref<?xf32>, %[[FLAT:[^:]+]]: memref<32xf32>, %[[OUTPUT:[^:]+]]: memref<32xf32>)
//       OUTLINE:   nv_tensor_ir.load %[[DYNAMIC]]
//       OUTLINE:   nv_tensor_ir.load %[[FLAT]]
//       OUTLINE:   nv_tensor_ir.store {{.*}}, %[[OUTPUT]]
//       OUTLINE:   return

// Both views reuse the host input pointer; only the dynamic view passes a size.
// LOWERED-LABEL: llvm.func @reshape_dispatch(
//  LOWERED-SAME:    %{{[^:]+}}: !llvm.ptr {nv_tensor_ir.runtime_context}, %{{[^:]+}}: !llvm.ptr, %[[INPUT:[^:]+]]: !llvm.ptr,
//       LOWERED:   llvm.store %[[INPUT]],
//       LOWERED:   llvm.store %[[INPUT]],
// LOWERED-LABEL: entry @reshape(
//  LOWERED-SAME:    %[[DYNAMIC:[^:]+]]: tile<ptr<f32>>, %[[SIZE:[^:]+]]: tile<i32>, %[[FLAT:[^:]+]]: tile<ptr<f32>>, %[[OUTPUT:[^:]+]]: tile<ptr<f32>>)
//       LOWERED:   make_tensor_view %[[DYNAMIC]], shape = [%[[SIZE]]], strides = [1]
//       LOWERED:   make_tensor_view %[[FLAT]], shape = [32], strides = [1]
//       LOWERED:   make_tensor_view %[[OUTPUT]], shape = [32], strides = [1]
//       LOWERED:   signature = (memref<?xf32>, memref<32xf32>, memref<32xf32>) -> ()
func.func @reshape(%input: memref<4x8xf32>, %output: memref<32xf32>) {
  %flat = memref.collapse_shape %input [[0, 1]]
      : memref<4x8xf32> into memref<32xf32>
  %dynamic = memref.cast %flat : memref<32xf32> to memref<?xf32>
  scf.forall (%x) in (4) {
    %a = nv_tensor_ir.load %dynamic tile_indices [%x], alignment 4
        : memref<?xf32> to tensor<8xf32>
    %b = nv_tensor_ir.load %flat tile_indices [%x], alignment 4
        : memref<32xf32> to tensor<8xf32>
    %sum = nv_tensor_ir.add %a, %b : tensor<8xf32>
    nv_tensor_ir.store %sum, %output tile_indices [%x], alignment 4
        : tensor<8xf32>, memref<32xf32>
  } {mapping = [#gpu.block<x>]}
  return
}

// -----

// Dynamic host reshapes lower their metadata arithmetic before launch.
// OUTLINE-LABEL: func.func @dynamic_reshape_dispatch(
//       OUTLINE:    %[[FLAT:.*]] = memref.collapse_shape
//       OUTLINE:   gpu.launch_func @kernels::@dynamic_reshape
//  OUTLINE-SAME:    args(%[[FLAT]] : memref<?xf32>, %{{.*}} : memref<?xf32>)
// OUTLINE-LABEL: func.func @dynamic_reshape(
//  OUTLINE-SAME:    %{{[^:]+}}: memref<?xf32>, %{{[^:]+}}: memref<?xf32>)
//       OUTLINE:   nv_tensor_ir.load
//       OUTLINE:   return
// LOWERED-LABEL: llvm.func @dynamic_reshape_dispatch(
//       LOWERED:   llvm.mul
// LOWERED-LABEL: entry @dynamic_reshape(
//  LOWERED-SAME:    %[[INPUT:[^:]+]]: tile<ptr<f32>>, %[[SIZE:[^:]+]]: tile<i32>,
//       LOWERED:   make_tensor_view %[[INPUT]], shape = [%[[SIZE]]], strides = [1]
func.func @dynamic_reshape(%input: memref<?x4xf32>, %output: memref<?xf32>) {
  %flat = memref.collapse_shape %input [[0, 1]]
      : memref<?x4xf32> into memref<?xf32>
  scf.forall (%x) in (1) {
    %tile = nv_tensor_ir.load %flat tile_indices [%x], alignment 4
        : memref<?xf32> to tensor<4xf32>
    nv_tensor_ir.store %tile, %output tile_indices [%x], alignment 4
        : tensor<4xf32>, memref<?xf32>
  } {mapping = [#gpu.block<x>]}
  return
}

// -----

// LOWERED-LABEL: llvm.func @static_offset_dispatch(
//  LOWERED-SAME: %{{[^,]+}}, %{{[^,]+}}, %[[BASE:[^:]+]]: !llvm.ptr,
//       LOWERED: llvm.getelementptr %{{.*}}[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(struct<(array<3 x i32>, array<3 x i32>, i32)>, struct<(array<2 x ptr>, array<2 x i64>)>)>
//       LOWERED: llvm.store %[[BASE]],
//       LOWERED: llvm.call
// LOWERED-LABEL: entry @static_offset(
//  LOWERED-SAME: tile<ptr<f32>>,
//  LOWERED-SAME: {{.*}}tile<ptr<f32>>)
//       LOWERED: %[[OFFSET:.*]] = constant <i32: 3>
//       LOWERED: offset {{.*}}, %[[OFFSET]]
//       LOWERED: load_view_tko
//       LOWERED: store_view_tko
func.func @static_offset(%input: memref<16xf32>, %output: memref<4xf32>) {
  %view = memref.reinterpret_cast %input to offset: [3], sizes: [4], strides: [1]
      : memref<16xf32> to memref<4xf32, strided<[1], offset: 3>>
  scf.forall (%x) in (1) {
    %tile = nv_tensor_ir.load %view tile_indices [%x], alignment 4
        : memref<4xf32, strided<[1], offset: 3>> to tensor<4xf32>
    nv_tensor_ir.store %tile, %output tile_indices [%x], alignment 4
        : tensor<4xf32>, memref<4xf32>
  } {mapping = [#gpu.block<x>]}
  return
}

// -----

// LOWERED-LABEL: llvm.func @dynamic_offset_dispatch(
//  LOWERED-SAME: %{{[^,]+}}, %{{[^,]+}}, %[[BASE:[^:]+]]: !llvm.ptr,
//       LOWERED: llvm.getelementptr %{{.*}}[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(struct<(array<3 x i32>, array<3 x i32>, i32)>, struct<(array<4 x ptr>, array<4 x i64>)>)>
//       LOWERED: llvm.store %[[BASE]],
//       LOWERED: llvm.call
// LOWERED-LABEL: entry @dynamic_offset(
//  LOWERED-SAME: %{{[^:]+}}: tile<ptr<f32>>, %{{[^:]+}}: tile<ptr<f32>>,
//  LOWERED-SAME: %[[OFFSET:[^:]+]]: tile<i32>,
//  LOWERED-SAME: {{.*}}tile<ptr<f32>>)
//       LOWERED: offset {{.*}}, %[[OFFSET]]
//       LOWERED: load_view_tko
//       LOWERED: store_view_tko
func.func @dynamic_offset(%input: memref<16xf32>, %output: memref<4xf32>, %start: index) {
  %prefix = memref.reinterpret_cast %input to offset: [1], sizes: [4], strides: [1]
      : memref<16xf32> to memref<4xf32, strided<[1], offset: 1>>
  %view = memref.reinterpret_cast %input to offset: [%start], sizes: [4], strides: [1]
      : memref<16xf32> to memref<4xf32, strided<[1], offset: ?>>
  scf.forall (%x) in (1) {
    %first = nv_tensor_ir.load %prefix tile_indices [%x], alignment 4
        : memref<4xf32, strided<[1], offset: 1>> to tensor<4xf32>
    %tile = nv_tensor_ir.load %view tile_indices [%x], alignment 4
        : memref<4xf32, strided<[1], offset: ?>> to tensor<4xf32>
    %sum = nv_tensor_ir.add %first, %tile : tensor<4xf32>
    nv_tensor_ir.store %sum, %output tile_indices [%x], alignment 4
        : tensor<4xf32>, memref<4xf32>
  } {mapping = [#gpu.block<x>]}
  return
}

//--- capture-all.mlir

// Required captures preserve the host ABI, including unused and grid-bound args.
// CHECK-LABEL: func.func @required_dispatch(
//  CHECK-SAME:    %[[UNUSED:[^:]+]]: i32, %[[OUT:[^:]+]]: memref<4xindex>, %[[COUNT:[^:]+]]: index, %[[INPUT:[^:]+]]: index)
//       CHECK:   gpu.launch_func @kernels::@required blocks in (%[[COUNT]],
//  CHECK-SAME:    args(%[[UNUSED]] : i32, %[[OUT]] : memref<4xindex>, %[[COUNT]] : index, %[[INPUT]] : index)
// CHECK-LABEL: func.func @required(
//  CHECK-SAME:    %{{[^:]+}}: i32, %[[OUT:[^:]+]]: memref<4xindex>, %{{[^:]+}}: index, %[[INPUT:[^:]+]]: index)
//       CHECK:   %[[ID:.*]] = gpu.block_id x
//       CHECK:   %[[GRID:.*]] = gpu.grid_dim x
//       CHECK:   %[[TWICE:.*]] = arith.addi %[[INPUT]], %[[INPUT]]
//       CHECK:   arith.cmpi ult, %[[ID]], %[[GRID]]
//       CHECK:   memref.store %[[TWICE]], %[[OUT]][%[[ID]]]
func.func @required(%unused: i32, %output: memref<4xindex>,
                    %count: index, %input: index) {
  %twice = arith.addi %input, %input : index
  scf.forall (%x) in (%count) {
    %inBounds = arith.cmpi ult, %x, %count : index
    memref.store %twice, %output[%x] : memref<4xindex>
  } {mapping = [#gpu.block<x>]}
  return
}

// -----

// Closure also keeps required arguments when there are no captured uses at all.
// CHECK-LABEL: func.func @empty_required_dispatch(
//  CHECK-SAME:    %[[UNUSED:[^:]+]]: i32, %[[OUT:[^:]+]]: memref<4xf32>)
//       CHECK:   gpu.launch_func @kernels::@empty_required
//  CHECK-SAME:    args(%[[UNUSED]] : i32, %[[OUT]] : memref<4xf32>)
//       CHECK:   return
// CHECK-LABEL: func.func @empty_required(
//  CHECK-SAME:    %{{[^:]+}}: i32, %{{[^:]+}}: memref<4xf32>)
func.func @empty_required(%unused: i32, %output: memref<4xf32>) {
  scf.forall (%x) in (1) {
  } {mapping = [#gpu.block<x>]}
  return
}

// -----

// CHECK-LABEL: func.func @reshape_dispatch(
//  CHECK-SAME:    %[[INPUT:[^:]+]]: memref<4x8xf32>, %[[OUTPUT:[^:]+]]: memref<32xf32>)
//       CHECK:   gpu.launch_func @kernels::@reshape
//  CHECK-SAME:    args(%[[INPUT]] : memref<4x8xf32>, %[[OUTPUT]] : memref<32xf32>)
// CHECK-LABEL: func.func @reshape(
//  CHECK-SAME:    %[[INPUT:[^:]+]]: memref<4x8xf32>, %[[OUTPUT:[^:]+]]: memref<32xf32>)
//       CHECK:   %[[FLAT:.*]] = memref.collapse_shape %[[INPUT]]
//       CHECK:   %[[DYNAMIC:.*]] = memref.cast %[[FLAT]]
//       CHECK:   nv_tensor_ir.load %[[DYNAMIC]]
//       CHECK:   nv_tensor_ir.load %[[FLAT]]
//       CHECK:   nv_tensor_ir.store {{.*}}, %[[OUTPUT]]
func.func @reshape(%input: memref<4x8xf32>, %output: memref<32xf32>) {
  %flat = memref.collapse_shape %input [[0, 1]]
      : memref<4x8xf32> into memref<32xf32>
  %dynamic = memref.cast %flat : memref<32xf32> to memref<?xf32>
  scf.forall (%x) in (4) {
    %a = nv_tensor_ir.load %dynamic tile_indices [%x], alignment 4
        : memref<?xf32> to tensor<8xf32>
    %b = nv_tensor_ir.load %flat tile_indices [%x], alignment 4
        : memref<32xf32> to tensor<8xf32>
    %sum = nv_tensor_ir.add %a, %b : tensor<8xf32>
    nv_tensor_ir.store %sum, %output tile_indices [%x], alignment 4
        : tensor<8xf32>, memref<32xf32>
  } {mapping = [#gpu.block<x>]}
  return
}

// -----

// Dynamic reshapes are rematerialized in the kernel from the host argument.
// CHECK-LABEL: func.func @dynamic_reshape(
//  CHECK-SAME:    %[[INPUT:[^:]+]]: memref<?x4xf32>, %{{[^:]+}}: memref<?xf32>)
//       CHECK:   memref.collapse_shape %[[INPUT]]
func.func @dynamic_reshape(%input: memref<?x4xf32>, %output: memref<?xf32>) {
  %flat = memref.collapse_shape %input [[0, 1]]
      : memref<?x4xf32> into memref<?xf32>
  scf.forall (%x) in (1) {
    %tile = nv_tensor_ir.load %flat tile_indices [%x], alignment 4
        : memref<?xf32> to tensor<4xf32>
    nv_tensor_ir.store %tile, %output tile_indices [%x], alignment 4
        : tensor<4xf32>, memref<?xf32>
  } {mapping = [#gpu.block<x>]}
  return
}
