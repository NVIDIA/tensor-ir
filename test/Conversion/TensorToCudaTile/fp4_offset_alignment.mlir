// RUN: tensor_ir-opt %s \
// RUN:   --pass-pipeline='builtin.module(nv_tensor_ir.graph(materialize-default-strides),tir-bufferize,func.func(tir-normalize,tile-selection{tile-size=2},tir-form-grid))' \
// RUN:   --split-input-file | FileCheck %s

// Two logical FP4 elements advance one byte. Starting from a 16-byte-aligned
// base, offset 2 therefore leaves only byte alignment and must not retain a
// false div_by<2> assumption.
// CHECK-LABEL: func.func @fp4_offset_two_is_one_byte_dispatch(
// CHECK-SAME: %[[INPUT:[^:]+]]:
// CHECK: %[[VIEW:.*]] = memref.reinterpret_cast %[[INPUT]] to offset: [2], sizes: [4], strides: [1]
// CHECK: nv_tensor_ir.load %[[VIEW]] tile_indices [{{.*}}], alignment 1 :
nv_tensor_ir.graph @fp4_offset_two_is_one_byte(
    %input: tensor<8xf4E2M1FN> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<alignment = 16>})
    -> tensor<4xf4E2M1FN> {
  %slice = slice %input starts = [2] limits = [6] strides = [1]
      : tensor<8xf4E2M1FN> -> tensor<4xf4E2M1FN>
  results %slice : tensor<4xf4E2M1FN>
}

// -----

// Offset 4 advances two bytes, so a div_by<2> assumption remains valid.
// CHECK-LABEL: func.func @fp4_offset_four_is_two_bytes_dispatch(
// CHECK-SAME: %[[INPUT:[^:]+]]:
// CHECK: %[[VIEW:.*]] = memref.reinterpret_cast %[[INPUT]] to offset: [4], sizes: [4], strides: [1]
// CHECK: nv_tensor_ir.load %[[VIEW]] tile_indices [{{.*}}], alignment 2 :
nv_tensor_ir.graph @fp4_offset_four_is_two_bytes(
    %input: tensor<8xf4E2M1FN> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<alignment = 16>})
    -> tensor<4xf4E2M1FN> {
  %slice = slice %input starts = [4] limits = [8] strides = [1]
      : tensor<8xf4E2M1FN> -> tensor<4xf4E2M1FN>
  results %slice : tensor<4xf4E2M1FN>
}

// -----

// An odd FP4 origin is not byte-addressable. MR-05 rejects it as part of full
// packed-memory legality; until then, byte math must conservatively emit no
// alignment assumption rather than flooring to a false byte offset.
// CHECK-LABEL: func.func @fp4_offset_one_has_no_byte_alignment_dispatch(
// CHECK-SAME: %[[INPUT:[^:]+]]:
// CHECK: %[[VIEW:.*]] = memref.reinterpret_cast %[[INPUT]] to offset: [1], sizes: [4], strides: [1]
// CHECK: nv_tensor_ir.load %[[VIEW]] tile_indices [{{.*}}], alignment 1 :
nv_tensor_ir.graph @fp4_offset_one_has_no_byte_alignment(
    %input: tensor<8xf4E2M1FN> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<alignment = 16>})
    -> tensor<4xf4E2M1FN> {
  %slice = slice %input starts = [1] limits = [5] strides = [1]
      : tensor<8xf4E2M1FN> -> tensor<4xf4E2M1FN>
  results %slice : tensor<4xf4E2M1FN>
}
