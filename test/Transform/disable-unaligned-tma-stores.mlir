// RUN: tensor_ir-opt %s --tir-disable-unaligned-tma-stores --split-input-file | FileCheck %s

// Regression test for out-of-bounds writes by 1D TMA stores: `tileiras`
// <= 13.5.24 stores a 1D tile through a bulk copy that writes in 16-byte
// granules, so a result whose contiguous run is not a multiple of 16 bytes
// gets its tail (up to the next 16-byte boundary) overwritten. The pass forbids
// TMA for exactly those results.

// A 260-byte contiguous run is not a multiple of 16 bytes.
// CHECK-LABEL: nv_tensor_ir.graph @unaligned_1d
// CHECK-SAME:  -> (tensor<65xf32> {nv_tensor_ir.allow_tma = false})
nv_tensor_ir.graph @unaligned_1d(%arg0: tensor<65xf32>) -> tensor<65xf32> {
  %0 = exp %arg0 : tensor<65xf32>
  results %0 : tensor<65xf32>
}

// -----

// 256 bytes: TMA stays allowed, no attribute is added.
// CHECK-LABEL: nv_tensor_ir.graph @aligned_1d
// CHECK-SAME:  -> tensor<64xf32> {
// CHECK-NOT:   allow_tma
nv_tensor_ir.graph @aligned_1d(%arg0: tensor<64xf32>) -> tensor<64xf32> {
  %0 = exp %arg0 : tensor<64xf32>
  results %0 : tensor<64xf32>
}

// -----

// The unit-extent dimension folds into a 65-element (260-byte) run.
// CHECK-LABEL: nv_tensor_ir.graph @column_vector
// CHECK-SAME:  -> (tensor<65x1xf32> {nv_tensor_ir.allow_tma = false, nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 1]>})
nv_tensor_ir.graph @column_vector(
    %arg0: tensor<65x128xf32>) -> (tensor<65x1xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 1]>}) {
  %0 = reduce(%arg0) <dimensions = [1], reduction_mode = <add>>
      : tensor<65x128xf32> -> tensor<65x1xf32>
  results %0 : tensor<65x1xf32>
}

// -----

// Rows are 16-byte aligned (144 B): partial boundary tiles are clipped
// exactly by TMA, so TMA stays allowed.
// CHECK-LABEL: nv_tensor_ir.graph @aligned_2d
// CHECK-SAME:  -> (tensor<65x36xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [36, 1]>})
// CHECK-NOT:   allow_tma
nv_tensor_ir.graph @aligned_2d(
    %arg0: tensor<65x36xf32>) -> (tensor<65x36xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [36, 1]>}) {
  %0 = exp %arg0 : tensor<65x36xf32>
  results %0 : tensor<65x36xf32>
}

// -----

// Rows fold into one 65 * 4 elements (1040 B) run, which is aligned.
// CHECK-LABEL: nv_tensor_ir.graph @collapsing_rows_aligned
// CHECK-SAME:  -> (tensor<65x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [4, 1]>})
// CHECK-NOT:   allow_tma
nv_tensor_ir.graph @collapsing_rows_aligned(
    %arg0: tensor<65x4xf32>) -> (tensor<65x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [4, 1]>}) {
  %0 = exp %arg0 : tensor<65x4xf32>
  results %0 : tensor<65x4xf32>
}

// -----

// Padded rows: the rows do not fold (stride 8 != 5), leaving a 20-byte run.
// CHECK-LABEL: nv_tensor_ir.graph @padded_rows_unaligned_run
// CHECK-SAME:  -> (tensor<65x5xf32> {nv_tensor_ir.allow_tma = false, nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>})
nv_tensor_ir.graph @padded_rows_unaligned_run(
    %arg0: tensor<65x5xf32>) -> (tensor<65x5xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
  %0 = exp %arg0 : tensor<65x5xf32>
  results %0 : tensor<65x5xf32>
}

// -----

// 10 bytes.
// CHECK-LABEL: nv_tensor_ir.graph @unaligned_bf16
// CHECK-SAME:  -> (tensor<5xbf16> {nv_tensor_ir.allow_tma = false})
nv_tensor_ir.graph @unaligned_bf16(%arg0: tensor<5xbf16>) -> tensor<5xbf16> {
  %0 = exp %arg0 : tensor<5xbf16>
  results %0 : tensor<5xbf16>
}

// -----

// A dynamic extent cannot be proven aligned, so TMA is disabled.
// CHECK-LABEL: nv_tensor_ir.graph @dynamic_extent
// CHECK-SAME:  -> (tensor<?xf32> {nv_tensor_ir.allow_tma = false})
nv_tensor_ir.graph @dynamic_extent(%arg0: tensor<?xf32>) -> tensor<?xf32> {
  %0 = exp %arg0 : tensor<?xf32>
  results %0 : tensor<?xf32>
}

// -----

// A dynamic leading extent does not matter when the static contiguous run
// (64 * 4 = 256 B) is already aligned.
// CHECK-LABEL: nv_tensor_ir.graph @dynamic_leading_aligned_run
// CHECK-SAME:  -> tensor<?x64xf32> {
// CHECK-NOT:   allow_tma
nv_tensor_ir.graph @dynamic_leading_aligned_run(%arg0: tensor<?x64xf32>) -> tensor<?x64xf32> {
  %0 = exp %arg0 : tensor<?x64xf32>
  results %0 : tensor<?x64xf32>
}

// -----

// A dynamic row stride can only extend the run, so the aligned 32-element
// (128 B) unit-stride run keeps TMA allowed.
// CHECK-LABEL: nv_tensor_ir.graph @dynamic_row_stride_aligned_run
// CHECK-SAME:  -> (tensor<?x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, 1]>})
// CHECK-NOT:   allow_tma
nv_tensor_ir.graph @dynamic_row_stride_aligned_run(
    %arg0: tensor<?x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, 1]>})
    -> (tensor<?x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, 1]>}) {
  %0 = exp %arg0 : tensor<?x32xf32>
  results %0 : tensor<?x32xf32>
}

// -----

// An explicit `allow_tma = false` is preserved, other attributes untouched.
// CHECK-LABEL: nv_tensor_ir.graph @already_disabled
// CHECK-SAME:  -> (tensor<65xf32> {nv_tensor_ir.allow_tma = false, nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<alignment = 16>})
nv_tensor_ir.graph @already_disabled(
    %arg0: tensor<65xf32>) -> (tensor<65xf32> {nv_tensor_ir.allow_tma = false, nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<alignment = 16>}) {
  %0 = exp %arg0 : tensor<65xf32>
  results %0 : tensor<65xf32>
}

// -----

// Only the unaligned result of a multi-output graph is affected.
// CHECK-LABEL: nv_tensor_ir.graph @multi_output
// CHECK-SAME:  -> (tensor<64xf32>, tensor<65xf32> {nv_tensor_ir.allow_tma = false})
nv_tensor_ir.graph @multi_output(%arg0: tensor<64xf32>, %arg1: tensor<65xf32>)
    -> (tensor<64xf32>, tensor<65xf32>) {
  %0 = exp %arg0 : tensor<64xf32>
  %1 = exp %arg1 : tensor<65xf32>
  results %0, %1 : tensor<64xf32>, tensor<65xf32>
}
