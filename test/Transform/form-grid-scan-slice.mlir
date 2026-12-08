// RUN: tensor_ir-opt %s \
// RUN:   --pass-pipeline='builtin.module(nv_tensor_ir.graph(tir-decompose-reshape,materialize-default-strides),tir-bufferize,func.func(tir-normalize,tile-selection,tir-form-grid))' \
// RUN:   --split-input-file | FileCheck %s --implicit-check-not="= \
// RUN:   nv_tensor_ir.scan_slice(" --implicit-check-not="{{[^_]}}layout =" \
// RUN:   --implicit-check-not="nv_tensor_ir.iter_space_id"

// Expand the recurrence into a carry loop with per-step input/output accesses.
// CHECK-LABEL: func.func @streaming_metadata_dispatch(
//  CHECK-SAME: %[[INITIAL:[^:]+]]: memref<2x8xf32,
//  CHECK-SAME: %[[VALUES:[^:]+]]: memref<5x2x8xf32,
//  CHECK-SAME: %[[SCALES:[^:]+]]: memref<2x5xf32,
//  CHECK-SAME: %[[HISTORY:[^:]+]]: memref<2x5x8xbf16,
//  CHECK-SAME: %[[TOTALS:[^:]+]]: memref<5x2x1xf32,
//  CHECK-SAME: %[[FINAL:[^:]+]]: memref<2x8xf32,
//       CHECK: scf.forall (%[[ROW:.*]]) in (2) {
//       CHECK: %[[INIT:.*]] = nv_tensor_ir.load %[[INITIAL]] tile_indices [%[[ROW]], 0]
//  CHECK-SAME: to tensor<1x8xf32>
//       CHECK: %[[NEG:.*]] = nv_tensor_ir.neg %[[INIT]]
//       CHECK: %[[ZERO:.*]] = arith.constant 0 : index
//       CHECK: %[[FIVE:.*]] = arith.constant 5 : index
//       CHECK: %[[ONE:.*]] = arith.constant 1 : index
//       CHECK: %[[LOOP:.*]] = scf.for %[[IV:.*]] = %[[ZERO]] to %[[FIVE]] step %[[ONE]] iter_args(%[[CARRY:.*]] =
//  CHECK-SAME: %[[NEG]]) -> (tensor<1x8xf32>) {
//       CHECK: %[[LAST:.*]] = arith.constant 4 : index
//       CHECK: %[[STEP:.*]] = arith.subi %[[LAST]], %[[IV]] : index
//       CHECK: %[[STRIDE:.*]] = arith.constant 64 : index
//       CHECK: %[[VOFF:.*]] = arith.muli %[[STEP]], %[[STRIDE]] : index
//       CHECK: %[[VZERO:.*]] = arith.constant 0 : index
//       CHECK: %[[VBASE:.*]] = arith.addi %[[VZERO]], %[[VOFF]] : index
//       CHECK: %[[VIEW0:.*]] = memref.reinterpret_cast %[[VALUES]] to offset: [%[[VBASE]]], sizes: [2, 8], strides: [16, 2]
//       CHECK: %[[VALUE:.*]] = nv_tensor_ir.load %[[VIEW0]] tile_indices [%[[ROW]], 0], alignment 256
//  CHECK-SAME: to tensor<1x8xf32>
//       CHECK: %[[SSTRIDE:.*]] = arith.constant 1 : index
//       CHECK: %[[SOFF:.*]] = arith.muli %[[STEP]], %[[SSTRIDE]] : index
//       CHECK: %[[SZERO:.*]] = arith.constant 0 : index
//       CHECK: %[[SBASE:.*]] = arith.addi %[[SZERO]], %[[SOFF]] : index
//       CHECK: %[[VIEW1:.*]] = memref.reinterpret_cast %[[SCALES]] to offset: [%[[SBASE]]], sizes: [2], strides: [5]
//       CHECK: %[[SCALE:.*]] = nv_tensor_ir.load %[[VIEW1]] tile_indices [%[[ROW]]], alignment 4
//  CHECK-SAME: to tensor<1xf32>
//       CHECK: %[[COLUMN:.*]] = nv_tensor_ir.reshape %[[SCALE]] : tensor<1xf32> -> tensor<1x1xf32>
//       CHECK: %[[WIDE:.*]] = nv_tensor_ir.broadcast %[[COLUMN]] : tensor<1x1xf32> -> tensor<1x8xf32>
//       CHECK: %[[SCALED:.*]] = nv_tensor_ir.mul %[[VALUE]], %[[WIDE]]
//       CHECK: %[[NEXT:.*]] = nv_tensor_ir.add %[[CARRY]], %[[SCALED]]
//       CHECK: %[[LOW:.*]] = nv_tensor_ir.convert %[[NEXT]] : tensor<1x8xf32> -> tensor<1x8xbf16>
//       CHECK: %[[TOTAL:.*]] = nv_tensor_ir.reduce(%[[NEXT]]) <dimensions = [1], reduction_mode = <add>>
//  CHECK-SAME: : tensor<1x8xf32> -> tensor<1x1xf32>
//       CHECK: %[[HSTRIDE:.*]] = arith.constant 8 : index
//       CHECK: %[[HOFF:.*]] = arith.muli %[[STEP]], %[[HSTRIDE]] : index
//       CHECK: %[[HZERO:.*]] = arith.constant 0 : index
//       CHECK: %[[HBASE:.*]] = arith.addi %[[HZERO]], %[[HOFF]] : index
//       CHECK: %[[VIEW2:.*]] = memref.reinterpret_cast %[[HISTORY]] to offset: [%[[HBASE]]], sizes: [2, 8], strides: [40, 1]
//       CHECK: nv_tensor_ir.store %[[LOW]], %[[VIEW2]] tile_indices [%[[ROW]], 0]
//       CHECK: %[[TSTRIDE:.*]] = arith.constant 2 : index
//       CHECK: %[[TOFF:.*]] = arith.muli %[[STEP]], %[[TSTRIDE]] : index
//       CHECK: %[[TZERO:.*]] = arith.constant 0 : index
//       CHECK: %[[TBASE:.*]] = arith.addi %[[TZERO]], %[[TOFF]] : index
//       CHECK: %[[TOTAL_ROW:.*]] = nv_tensor_ir.reshape %[[TOTAL]] : tensor<1x1xf32> -> tensor<1xf32>
//       CHECK: %[[VIEW3:.*]] = memref.reinterpret_cast %[[TOTALS]] to offset: [%[[TBASE]]], sizes: [2], strides: [1]
//       CHECK: nv_tensor_ir.store %[[TOTAL_ROW]], %[[VIEW3]] tile_indices [%[[ROW]]]
//  CHECK-NEXT: scf.yield %[[NEXT]] : tensor<1x8xf32>
//  CHECK-NEXT: }
//   CHECK-NOT: nv_tensor_ir.store
//       CHECK: %[[OUT:.*]] = nv_tensor_ir.exp %[[LOOP]]
//       CHECK: nv_tensor_ir.store %[[OUT]], %[[FINAL]] tile_indices [%[[ROW]], 0]
//   CHECK-NOT: nv_tensor_ir.store
//       CHECK: return

nv_tensor_ir.graph @streaming_metadata(
    %initial: tensor<2x8xf32>,
    %values: tensor<5x2x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [64, 16, 2], alignment = 256>},
    %scales: tensor<2x5xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<alignment = 128>})
    -> (tensor<2x5x8xbf16>, tensor<5x2x1xf32>, tensor<2x8xf32>)
    attributes {tile_size = array<i32: 1, 8>} {
  %initial_carry = neg %initial : tensor<2x8xf32>
  %final, %history, %totals = scan_slice(%initial_carry, %values, %scales)
      <scan_dimensions = [0, 1], output_dimensions = [1, 0], reverse = true>
      : (tensor<2x8xf32>, tensor<5x2x8xf32>, tensor<2x5xf32>) {
    ^bb0(%carry: tensor<2x8xf32>, %value: tensor<2x8xf32>, %scale: tensor<2xf32>):
      %column = reshape %scale : tensor<2xf32> -> tensor<2x1xf32>
      %wide = broadcast %column : tensor<2x1xf32> -> tensor<2x8xf32>
      %scaled = mul %value, %wide : tensor<2x8xf32>
      %next = add %carry, %scaled : tensor<2x8xf32>
      %low = convert %next : tensor<2x8xf32> -> tensor<2x8xbf16>
      %total = reduce(%next) <dimensions = [1], reduction_mode = <add>>
          : tensor<2x8xf32> -> tensor<2x1xf32>
      yield %next, %low, %total : tensor<2x8xf32>, tensor<2x8xbf16>, tensor<2x1xf32>
  }
  %out = exp %final : tensor<2x8xf32>
  results %history, %totals, %out : tensor<2x5x8xbf16>, tensor<5x2x1xf32>, tensor<2x8xf32>
}

// -----

// A composite initial carry, no history, and a shared final carry consumer.
// CHECK-LABEL: func.func @composite_carry_dispatch(
//  CHECK-SAME: %[[ABUF:[^:]+]]: memref<2x8xf32,
//  CHECK-SAME: %[[BBUF:[^:]+]]: memref<2x8xf32,
//  CHECK-SAME: %[[VALUES:[^:]+]]: memref<5x2x8xf32,
//  CHECK-SAME: %[[FINAL:[^:]+]]: memref<2x8xf32,
//       CHECK: scf.forall (%[[ROW:.*]]) in (2) {
//       CHECK: %[[A:.*]] = nv_tensor_ir.load %[[ABUF]] tile_indices [%[[ROW]], 0]
//       CHECK: %[[B:.*]] = nv_tensor_ir.load %[[BBUF]] tile_indices [%[[ROW]], 0]
//       CHECK: %[[INITIAL:.*]] = nv_tensor_ir.add %[[A]], %[[B]]
//       CHECK: %[[ZERO:.*]] = arith.constant 0 : index
//       CHECK: %[[FIVE:.*]] = arith.constant 5 : index
//       CHECK: %[[ONE:.*]] = arith.constant 1 : index
//       CHECK: %[[LOOP:.*]] = scf.for %[[IV:.*]] = %[[ZERO]] to %[[FIVE]] step %[[ONE]] iter_args(%[[CARRY:.*]] =
//  CHECK-SAME: %[[INITIAL]]) -> (tensor<1x8xf32>) {
//   CHECK-NOT: arith.subi
//       CHECK: %[[STRIDE:.*]] = arith.constant 16 : index
//       CHECK: %[[OFF:.*]] = arith.muli %[[IV]], %[[STRIDE]] : index
//       CHECK: %[[ZERO:.*]] = arith.constant 0 : index
//       CHECK: %[[BASE:.*]] = arith.addi %[[ZERO]], %[[OFF]] : index
//       CHECK: %[[VIEW4:.*]] = memref.reinterpret_cast %[[VALUES]] to offset: [%[[BASE]]], sizes: [2, 8], strides: [8, 1]
//       CHECK: %[[VALUE:.*]] = nv_tensor_ir.load %[[VIEW4]] tile_indices [%[[ROW]], 0]
//  CHECK-SAME: to tensor<1x8xf32>
//       CHECK: %[[NEXT:.*]] = nv_tensor_ir.add %[[CARRY]], %[[VALUE]]
//  CHECK-NEXT: scf.yield %[[NEXT]] : tensor<1x8xf32>
//  CHECK-NEXT: }
//   CHECK-NOT: = scf.for
//       CHECK: %[[OUT:.*]] = nv_tensor_ir.add %[[LOOP]], %[[LOOP]]
//       CHECK: nv_tensor_ir.store %[[OUT]], %[[FINAL]] tile_indices [%[[ROW]], 0]
//   CHECK-NOT: nv_tensor_ir.store
//       CHECK: return

nv_tensor_ir.graph @composite_carry(%a: tensor<2x8xf32>,
    %b: tensor<2x8xf32>, %values: tensor<5x2x8xf32>) -> tensor<2x8xf32>
    attributes {tile_size = array<i32: 1, 8>} {
  %initial = add %a, %b : tensor<2x8xf32>
  %final = scan_slice(%initial, %values) <scan_dimensions = [0], output_dimensions = []>
      : (tensor<2x8xf32>, tensor<5x2x8xf32>) {
    ^bb0(%carry: tensor<2x8xf32>, %value: tensor<2x8xf32>):
      %next = add %carry, %value : tensor<2x8xf32>
      yield %next : tensor<2x8xf32>
  }
  %out = add %final, %final : tensor<2x8xf32>
  results %out : tensor<2x8xf32>
}

// -----

// Keep logical unit axes while tiling: the first non-unit dimension has tile
// size one. Both the next carry and the history reduction reuse the same add.
// CHECK-LABEL: func.func @unit_reshape_scan_slice_dispatch(
//       CHECK: %[[LOOP:.*]] = scf.for {{.*}} iter_args(%[[CARRY:.*]] = {{.*}}) -> (tensor<1x8xf32>) {
//       CHECK: %[[EXPANDED_CARRY:.*]] = nv_tensor_ir.reshape %[[CARRY]] : tensor<1x8xf32> -> tensor<1x1x8xf32>
//       CHECK: %[[VALUE:.*]] = nv_tensor_ir.load
//  CHECK-SAME: to tensor<1x8xf32>
//       CHECK: %[[EXPANDED_VALUE:.*]] = nv_tensor_ir.reshape %[[VALUE]] : tensor<1x8xf32> -> tensor<1x1x8xf32>
//       CHECK: %[[SUM:.*]] = nv_tensor_ir.add %[[EXPANDED_CARRY]], %[[EXPANDED_VALUE]] : tensor<1x1x8xf32>
//   CHECK-NOT: nv_tensor_ir.add
//       CHECK: %[[NEXT:.*]] = nv_tensor_ir.reshape %[[SUM]] : tensor<1x1x8xf32> -> tensor<1x8xf32>
//       CHECK: %[[TOTAL:.*]] = nv_tensor_ir.reduce(%[[SUM]]) <dimensions = [2], reduction_mode = <add>>
//  CHECK-SAME: : tensor<1x1x8xf32> -> tensor<1x1x1xf32>
//       CHECK: %[[ROW:.*]] = nv_tensor_ir.reshape %[[TOTAL]] : tensor<1x1x1xf32> -> tensor<1x1xf32>
//   CHECK-NOT: nv_tensor_ir.add
//       CHECK: %[[STORED:.*]] = nv_tensor_ir.reshape %[[ROW]] : tensor<1x1xf32> -> tensor<1xf32>
//       CHECK: nv_tensor_ir.store %[[STORED]],
//       CHECK: scf.yield %[[NEXT]] : tensor<1x8xf32>
//       CHECK: nv_tensor_ir.store %[[LOOP]],
nv_tensor_ir.graph @unit_reshape_scan_slice(%initial: tensor<2x8xf32>, %values: tensor<5x2x8xf32>)
    -> (tensor<2x8xf32>, tensor<5x2x1xf32>)
    attributes {tile_size = array<i32: 1, 8>} {
  %final, %history = scan_slice(%initial, %values) <scan_dimensions = [0], output_dimensions = [0]>
      : (tensor<2x8xf32>, tensor<5x2x8xf32>) {
    ^bb0(%carry: tensor<2x8xf32>, %value: tensor<2x8xf32>):
      %expanded_carry = reshape %carry : tensor<2x8xf32> -> tensor<2x1x8xf32>
      %expanded_value = reshape %value : tensor<2x8xf32> -> tensor<2x1x8xf32>
      %sum = add %expanded_carry, %expanded_value : tensor<2x1x8xf32>
      %next = reshape %sum : tensor<2x1x8xf32> -> tensor<2x8xf32>
      %total = reduce(%sum) <dimensions = [2], reduction_mode = <add>>
          : tensor<2x1x8xf32> -> tensor<2x1x1xf32>
      %row = reshape %total : tensor<2x1x1xf32> -> tensor<2x1xf32>
      yield %next, %row : tensor<2x8xf32>, tensor<2x1xf32>
  }
  results %final, %history : tensor<2x8xf32>, tensor<5x2x1xf32>
}

// -----

// The native input slice has a different rank from carry. The load drops the
// degenerate unit axis and reshapes back to the slice rank, and the reshape in
// the body removes the axis again.
// CHECK-LABEL: func.func @native_slice_rank_dispatch(
//  CHECK-SAME: %[[INITIAL:[^:]+]]: memref<2x8xf32,
//  CHECK-SAME: %[[VALUES:[^:]+]]: memref<5x2x1x8xf32,
//       CHECK: scf.forall (%[[ROW:.*]]) in (2) {
//       CHECK: %[[LOOP:.*]] = scf.for %[[STEP:.*]] = {{.*}} iter_args(%[[CARRY:.*]] = {{.*}}) -> (tensor<1x8xf32>) {
//       CHECK: %[[STRIDE:.*]] = arith.constant 16 : index
//       CHECK: %[[DELTA:.*]] = arith.muli %[[STEP]], %[[STRIDE]] : index
//       CHECK: %[[ZERO:.*]] = arith.constant 0 : index
//       CHECK: %[[OFFSET:.*]] = arith.addi %[[ZERO]], %[[DELTA]] : index
//       CHECK: %[[VIEW5:.*]] = memref.reinterpret_cast %[[VALUES]] to offset: [%[[OFFSET]]], sizes: [2, 8], strides: [8, 1]
//       CHECK: %[[VALUE:.*]] = nv_tensor_ir.load %[[VIEW5]] tile_indices [%[[ROW]], 0]
//  CHECK-SAME: to tensor<1x8xf32>
//       CHECK: %[[EXPANDED:.*]] = nv_tensor_ir.reshape %[[VALUE]] : tensor<1x8xf32> -> tensor<1x1x8xf32>
//       CHECK: %[[FLAT:.*]] = nv_tensor_ir.reshape %[[EXPANDED]] : tensor<1x1x8xf32> -> tensor<1x8xf32>
//   CHECK-NOT: nv_tensor_ir.reshape
//       CHECK: %[[NEXT:.*]] = nv_tensor_ir.add %[[CARRY]], %[[FLAT]] : tensor<1x8xf32>
//       CHECK: scf.yield %[[NEXT]] : tensor<1x8xf32>
//       CHECK: nv_tensor_ir.store %[[LOOP]],
nv_tensor_ir.graph @native_slice_rank(%initial: tensor<2x8xf32>, %values: tensor<5x2x1x8xf32>)
    -> tensor<2x8xf32> attributes {tile_size = array<i32: 1, 8>} {
  %final = scan_slice(%initial, %values) <scan_dimensions = [0], output_dimensions = []>
      : (tensor<2x8xf32>, tensor<5x2x1x8xf32>) {
    ^bb0(%carry: tensor<2x8xf32>, %value: tensor<2x1x8xf32>):
      %flat = reshape %value : tensor<2x1x8xf32> -> tensor<2x8xf32>
      %next = add %carry, %flat : tensor<2x8xf32>
      yield %next : tensor<2x8xf32>
  }
  results %final : tensor<2x8xf32>
}

// -----

// The native input slice has a different rank from carry. The load drops the
// degenerate unit axis and reshapes back to the slice rank, and the reshape in
// the body removes the axis again.
// CHECK-LABEL: func.func @native_slice_last_axis_dispatch(
//  CHECK-SAME: %[[INITIAL:[^:]+]]: memref<2x8xf32,
//  CHECK-SAME: %[[VALUES:[^:]+]]: memref<2x1x8x5xf32,
//       CHECK: scf.forall (%[[ROW:.*]]) in (2) {
//       CHECK: %[[LOOP:.*]] = scf.for %[[STEP:.*]] = {{.*}} iter_args(%[[CARRY:.*]] = {{.*}}) -> (tensor<1x8xf32>) {
//       CHECK: %[[STRIDE:.*]] = arith.constant 1 : index
//       CHECK: %[[DELTA:.*]] = arith.muli %[[STEP]], %[[STRIDE]] : index
//       CHECK: %[[ZERO:.*]] = arith.constant 0 : index
//       CHECK: %[[OFFSET:.*]] = arith.addi %[[ZERO]], %[[DELTA]] : index
//       CHECK: %[[VIEW6:.*]] = memref.reinterpret_cast %[[VALUES]] to offset: [%[[OFFSET]]], sizes: [2, 8], strides: [40, 5]
//       CHECK: %[[VALUE:.*]] = nv_tensor_ir.load %[[VIEW6]] tile_indices [%[[ROW]], 0]
//  CHECK-SAME: to tensor<1x8xf32>
//       CHECK: %[[EXPANDED:.*]] = nv_tensor_ir.reshape %[[VALUE]] : tensor<1x8xf32> -> tensor<1x1x8xf32>
//       CHECK: %[[FLAT:.*]] = nv_tensor_ir.reshape %[[EXPANDED]] : tensor<1x1x8xf32> -> tensor<1x8xf32>
//   CHECK-NOT: nv_tensor_ir.reshape
//       CHECK: %[[NEXT:.*]] = nv_tensor_ir.add %[[CARRY]], %[[FLAT]] : tensor<1x8xf32>
//       CHECK: scf.yield %[[NEXT]] : tensor<1x8xf32>
//       CHECK: nv_tensor_ir.store %[[LOOP]],
nv_tensor_ir.graph @native_slice_last_axis(%initial: tensor<2x8xf32>, %values: tensor<2x1x8x5xf32>)
    -> tensor<2x8xf32> attributes {tile_size = array<i32: 1, 8>} {
  %final = scan_slice(%initial, %values) <scan_dimensions = [3], output_dimensions = []>
      : (tensor<2x8xf32>, tensor<2x1x8x5xf32>) {
    ^bb0(%carry: tensor<2x8xf32>, %value: tensor<2x1x8xf32>):
      %flat = reshape %value : tensor<2x1x8xf32> -> tensor<2x8xf32>
      %next = add %carry, %flat : tensor<2x8xf32>
      yield %next : tensor<2x8xf32>
  }
  results %final : tensor<2x8xf32>
}

// -----

// The body tiles backward from its results through each operation's tile
// maps. The scanned row broadcasts across the carry rows, so each grid tile
// loads the whole row at every step; any tileable operation and a reduction
// covered by the tile may appear in the body.
// CHECK-LABEL: func.func @remapped_broadcast_scan_dispatch(
//       CHECK: scf.forall (%[[BID:.*]]) in (4) {
//       CHECK: scf.for {{.*}} iter_args(%[[CARRY:.*]] = {{.*}}) -> (tensor<2x8xf32>) {
//       CHECK: %[[VALUE:.*]] = nv_tensor_ir.load {{.*}} tile_indices [0], {{.*}} to tensor<8xf32>
//       CHECK: %[[ROW:.*]] = nv_tensor_ir.reshape %[[VALUE]] : tensor<8xf32> -> tensor<1x8xf32>
//       CHECK: %[[WIDE:.*]] = nv_tensor_ir.broadcast %[[ROW]] : tensor<1x8xf32> -> tensor<2x8xf32>
//       CHECK: %[[POWER:.*]] = nv_tensor_ir.pow %[[CARRY]], %[[WIDE]]
//       CHECK: %[[NEXT:.*]] = nv_tensor_ir.add %[[POWER]], %[[WIDE]] : tensor<2x8xf32>
//       CHECK: %[[PEAK:.*]] = nv_tensor_ir.reduce(%[[NEXT]]) <dimensions = [1], reduction_mode = <max>> : tensor<2x8xf32> -> tensor<2x1xf32>
//       CHECK: %[[PEAK_TILE:.*]] = nv_tensor_ir.reshape %[[PEAK]] : tensor<2x1xf32> -> tensor<2xf32>
//       CHECK: nv_tensor_ir.store %[[PEAK_TILE]], {{.*}} tile_indices [%[[BID]]]
//       CHECK: scf.yield %[[NEXT]] : tensor<2x8xf32>
nv_tensor_ir.graph @remapped_broadcast_scan(%initial: tensor<8x8xf32>, %values: tensor<5x8xf32>)
    -> (tensor<8x8xf32>, tensor<5x8x1xf32>)
    attributes {tile_size = array<i32: 2, 8>} {
  %final, %history = scan_slice(%initial, %values) <scan_dimensions = [0], output_dimensions = [0]>
      : (tensor<8x8xf32>, tensor<5x8xf32>) {
    ^bb0(%carry: tensor<8x8xf32>, %value: tensor<8xf32>):
      %row = reshape %value : tensor<8xf32> -> tensor<1x8xf32>
      %wide = broadcast %row : tensor<1x8xf32> -> tensor<8x8xf32>
      %power = pow %carry, %wide : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
      %next = add %power, %wide : tensor<8x8xf32>
      %peak = reduce(%next) <dimensions = [1], reduction_mode = <max>>
          : tensor<8x8xf32> -> tensor<8x1xf32>
      yield %next, %peak : tensor<8x8xf32>, tensor<8x1xf32>
  }
  results %final, %history : tensor<8x8xf32>, tensor<5x8x1xf32>
}

// -----

// A reduction of a leading dimension reads the whole carry tile.
// CHECK-LABEL: func.func @outer_reduction_dispatch(
//       CHECK: scf.for {{.*}} iter_args(%[[CARRY:.*]] = {{.*}}) -> (tensor<2x8xf32>) {
//       CHECK: %[[NEXT:.*]] = nv_tensor_ir.add %[[CARRY]],
//       CHECK: %[[STEP:.*]] = nv_tensor_ir.reduce(%[[NEXT]]) <dimensions = [0], reduction_mode = <add>> : tensor<2x8xf32> -> tensor<1x8xf32>
//       CHECK: %[[STEP_TILE:.*]] = nv_tensor_ir.reshape %[[STEP]] : tensor<1x8xf32> -> tensor<8xf32>
//       CHECK: nv_tensor_ir.store %[[STEP_TILE]],
//       CHECK: scf.yield %[[NEXT]] : tensor<2x8xf32>
nv_tensor_ir.graph @outer_reduction(%initial: tensor<2x8xf32>, %values: tensor<5x2x8xf32>)
    -> (tensor<2x8xf32>, tensor<5x1x8xf32>)
    attributes {tile_size = array<i32: 2, 8>} {
  %final, %history = scan_slice(%initial, %values) <scan_dimensions = [0], output_dimensions = [0]>
      : (tensor<2x8xf32>, tensor<5x2x8xf32>) {
    ^bb0(%carry: tensor<2x8xf32>, %value: tensor<2x8xf32>):
      %next = add %carry, %value : tensor<2x8xf32>
      %step = reduce(%next) <dimensions = [0], reduction_mode = <add>> : tensor<2x8xf32> -> tensor<1x8xf32>
      yield %next, %step : tensor<2x8xf32>, tensor<1x8xf32>
  }
  results %final, %history : tensor<2x8xf32>, tensor<5x1x8xf32>
}
