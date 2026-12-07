// RUN: tensor_ir-opt %s --split-input-file --tir-merge-contiguous-dims | FileCheck %s
// Tests that tir-merge-contiguous-dims wraps the arguments and results whose
// strides make some dimensions contiguous in tensor.collapse_shape and
// tensor.expand_shape. Without strides the tensor is row-major.

// A tensor without strides is row-major and every dimension merges. The graph
// signature does not change.
// CHECK-LABEL: nv_tensor_ir.graph @row_major
// CHECK-SAME:    (%[[ARG:.+]]: tensor<2x3x4xf32>) -> tensor<2x3x4xf32>
// CHECK:         %[[IN_MERGED:.+]] = tensor.collapse_shape %[[ARG]] {{\[\[}}0, 1, 2]] : tensor<2x3x4xf32> into tensor<24xf32>
// CHECK:         %[[IN_RESTORED:.+]] = tensor.expand_shape %[[IN_MERGED]] {{\[\[}}0, 1, 2]] output_shape [2, 3, 4] : tensor<24xf32> into tensor<2x3x4xf32>
// CHECK:         %[[NEG:.+]] = neg %[[IN_RESTORED]] : tensor<2x3x4xf32>
// CHECK:         %[[OUT_MERGED:.+]] = tensor.collapse_shape %[[NEG]] {{\[\[}}0, 1, 2]] : tensor<2x3x4xf32> into tensor<24xf32>
// CHECK:         %[[OUT_RESTORED:.+]] = tensor.expand_shape %[[OUT_MERGED]] {{\[\[}}0, 1, 2]] output_shape [2, 3, 4] : tensor<24xf32> into tensor<2x3x4xf32>
// CHECK:         results %[[OUT_RESTORED]] : tensor<2x3x4xf32>
nv_tensor_ir.graph @row_major(%arg0: tensor<2x3x4xf32>) -> tensor<2x3x4xf32> {
  %0 = neg %arg0 : tensor<2x3x4xf32>
  results %0 : tensor<2x3x4xf32>
}

// -----

// Only the inner dimensions are contiguous: the outer stride leaves a gap.
// CHECK-LABEL: nv_tensor_ir.graph @inner_dimensions
// CHECK-SAME:    (%[[ARG:.+]]: tensor<4x6x8xf32>
// CHECK:         %[[MERGED:.+]] = tensor.collapse_shape %[[ARG]] {{\[\[}}0], [1, 2]] : tensor<4x6x8xf32> into tensor<4x48xf32>
// CHECK:         %[[RESTORED:.+]] = tensor.expand_shape %[[MERGED]] {{\[\[}}0], [1, 2]] output_shape [4, 6, 8] : tensor<4x48xf32> into tensor<4x6x8xf32>
// CHECK:         %[[NEG:.+]] = neg %[[RESTORED]]
// CHECK:         %[[OUT_MERGED:.+]] = tensor.collapse_shape %[[NEG]] {{\[\[}}0], [1, 2]] : tensor<4x6x8xf32> into tensor<4x48xf32>
// CHECK:         %[[OUT_RESTORED:.+]] = tensor.expand_shape %[[OUT_MERGED]] {{\[\[}}0], [1, 2]] output_shape [4, 6, 8] : tensor<4x48xf32> into tensor<4x6x8xf32>
// CHECK:         results %[[OUT_RESTORED]]
nv_tensor_ir.graph @inner_dimensions(
    %arg0: tensor<4x6x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [64, 8, 1]>})
    -> (tensor<4x6x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [64, 8, 1]>}) {
  %0 = neg %arg0 : tensor<4x6x8xf32>
  results %0 : tensor<4x6x8xf32>
}

// -----

// Rows padded to 8 elements are not contiguous with each other.
// CHECK-LABEL: nv_tensor_ir.graph @padded_rows
// CHECK-NOT:     collapse_shape
// CHECK-NOT:     expand_shape
nv_tensor_ir.graph @padded_rows(
    %arg0: tensor<4x6xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>})
    -> (tensor<4x6xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
  %0 = neg %arg0 : tensor<4x6xf32>
  results %0 : tensor<4x6xf32>
}

// -----

// A column-major tensor has no neighboring dimensions that merge.
// CHECK-LABEL: nv_tensor_ir.graph @column_major
// CHECK-NOT:     collapse_shape
// CHECK-NOT:     expand_shape
nv_tensor_ir.graph @column_major(
    %arg0: tensor<4x6xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>})
    -> (tensor<4x6xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) {
  %0 = neg %arg0 : tensor<4x6xf32>
  results %0 : tensor<4x6xf32>
}

// -----

// A dimension of extent 1 merges with its neighbors whatever its stride.
// CHECK-LABEL: nv_tensor_ir.graph @unit_dimension
// CHECK-SAME:    (%[[ARG:.+]]: tensor<4x1x5xf32>
// CHECK:         %[[MERGED:.+]] = tensor.collapse_shape %[[ARG]] {{\[\[}}0, 1, 2]] : tensor<4x1x5xf32> into tensor<20xf32>
// CHECK:         %[[RESTORED:.+]] = tensor.expand_shape %[[MERGED]] {{\[\[}}0, 1, 2]] output_shape [4, 1, 5] : tensor<20xf32> into tensor<4x1x5xf32>
// CHECK:         neg %[[RESTORED]]
nv_tensor_ir.graph @unit_dimension(
    %arg0: tensor<4x1x5xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [5, 99, 1]>})
    -> (tensor<4x1x5xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [5, 99, 1]>}) {
  %0 = neg %arg0 : tensor<4x1x5xf32>
  results %0 : tensor<4x1x5xf32>
}

// -----

// A unit dimension does not make the other dimensions contiguous. It is in the
// run of the dimension before it, as the strides say.
// CHECK-LABEL: nv_tensor_ir.graph @unit_dimension_gap
// CHECK-SAME:    (%[[ARG:.+]]: tensor<4x1x5xf32>
// CHECK:         %[[MERGED:.+]] = tensor.collapse_shape %[[ARG]] {{\[\[}}0, 1], [2]] : tensor<4x1x5xf32> into tensor<4x5xf32>
// CHECK:         %[[RESTORED:.+]] = tensor.expand_shape %[[MERGED]] {{\[\[}}0, 1], [2]] output_shape [4, 1, 5] : tensor<4x5xf32> into tensor<4x1x5xf32>
// CHECK:         neg %[[RESTORED]]
nv_tensor_ir.graph @unit_dimension_gap(
    %arg0: tensor<4x1x5xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 99, 1]>})
    -> (tensor<4x1x5xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 99, 1]>}) {
  %0 = neg %arg0 : tensor<4x1x5xf32>
  results %0 : tensor<4x1x5xf32>
}

// -----

// A dynamic outer extent merges when the inner dimension is static and
// contiguous. The extent of the dynamic dimension is the merged extent divided
// by the static one.
// CHECK-LABEL: nv_tensor_ir.graph @dynamic_extent
// CHECK-SAME:    (%[[ARG:.+]]: tensor<?x8xf32>
// CHECK:         %[[MERGED:.+]] = tensor.collapse_shape %[[ARG]] {{\[\[}}0, 1]] : tensor<?x8xf32> into tensor<?xf32>
// CHECK:         %[[TOTAL:.+]] = dim %[[MERGED]] dimension = 0 : tensor<?xf32>
// CHECK:         %[[EIGHT:.+]] = arith.constant 8 : index
// CHECK:         %[[ROWS:.+]] = arith.divui %[[TOTAL]], %[[EIGHT]] : index
// CHECK:         %[[RESTORED:.+]] = tensor.expand_shape %[[MERGED]] {{\[\[}}0, 1]] output_shape [%[[ROWS]], 8] : tensor<?xf32> into tensor<?x8xf32>
// CHECK:         neg %[[RESTORED]]
nv_tensor_ir.graph @dynamic_extent(
    %arg0: tensor<?x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>})
    -> (tensor<?x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
  %0 = neg %arg0 : tensor<?x8xf32>
  results %0 : tensor<?x8xf32>
}

// -----

// A dynamic stride cannot be shown to be contiguous.
// CHECK-LABEL: nv_tensor_ir.graph @dynamic_stride
// CHECK-NOT:     collapse_shape
// CHECK-NOT:     expand_shape
nv_tensor_ir.graph @dynamic_stride(
    %arg0: tensor<?x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, 1]>})
    -> (tensor<?x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, 1]>}) {
  %0 = neg %arg0 : tensor<?x8xf32>
  results %0 : tensor<?x8xf32>
}

// -----

// Arguments and results are decided separately.
// CHECK-LABEL: nv_tensor_ir.graph @result_only
// CHECK-SAME:    (%[[ARG:.+]]: tensor<4x6xf32>
// CHECK-NOT:     collapse_shape
// CHECK:         %[[NEG:.+]] = neg %[[ARG]] : tensor<4x6xf32>
// CHECK:         %[[MERGED:.+]] = tensor.collapse_shape %[[NEG]] {{\[\[}}0, 1]] : tensor<4x6xf32> into tensor<24xf32>
// CHECK:         %[[RESTORED:.+]] = tensor.expand_shape %[[MERGED]] {{\[\[}}0, 1]] output_shape [4, 6] : tensor<24xf32> into tensor<4x6xf32>
// CHECK:         results %[[RESTORED]]
nv_tensor_ir.graph @result_only(
    %arg0: tensor<4x6xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>})
    -> (tensor<4x6xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [6, 1]>}) {
  %0 = neg %arg0 : tensor<4x6xf32>
  results %0 : tensor<4x6xf32>
}

// -----

// All users of an argument see the restored value.
// CHECK-LABEL: nv_tensor_ir.graph @two_users
// CHECK-SAME:    (%[[ARG:.+]]: tensor<2x3xf32>
// CHECK:         %[[MERGED:.+]] = tensor.collapse_shape %[[ARG]] {{\[\[}}0, 1]] : tensor<2x3xf32> into tensor<6xf32>
// CHECK:         %[[RESTORED:.+]] = tensor.expand_shape %[[MERGED]] {{\[\[}}0, 1]] output_shape [2, 3] : tensor<6xf32> into tensor<2x3xf32>
// CHECK:         add %[[RESTORED]], %[[RESTORED]]
nv_tensor_ir.graph @two_users(
    %arg0: tensor<2x3xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [3, 1]>})
    -> (tensor<2x3xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
  %0 = add %arg0, %arg0 : tensor<2x3xf32>
  results %0 : tensor<2x3xf32>
}

// -----

// An argument that is also a result goes through both wrappers.
// CHECK-LABEL: nv_tensor_ir.graph @passthrough
// CHECK-SAME:    (%[[ARG:.+]]: tensor<2x3xf32>
// CHECK:         %[[IN_MERGED:.+]] = tensor.collapse_shape %[[ARG]] {{\[\[}}0, 1]] : tensor<2x3xf32> into tensor<6xf32>
// CHECK:         %[[IN_RESTORED:.+]] = tensor.expand_shape %[[IN_MERGED]] {{\[\[}}0, 1]] output_shape [2, 3] : tensor<6xf32> into tensor<2x3xf32>
// CHECK:         %[[OUT_MERGED:.+]] = tensor.collapse_shape %[[IN_RESTORED]] {{\[\[}}0, 1]] : tensor<2x3xf32> into tensor<6xf32>
// CHECK:         %[[OUT_RESTORED:.+]] = tensor.expand_shape %[[OUT_MERGED]] {{\[\[}}0, 1]] output_shape [2, 3] : tensor<6xf32> into tensor<2x3xf32>
// CHECK:         results %[[OUT_RESTORED]]
nv_tensor_ir.graph @passthrough(%arg0: tensor<2x3xf32>) -> tensor<2x3xf32> {
  results %arg0 : tensor<2x3xf32>
}

// -----

// Tensors of rank 0 or 1, and scalars, have nothing to merge and need no
// strides.
// CHECK-LABEL: nv_tensor_ir.graph @low_rank
// CHECK-NOT:     collapse_shape
// CHECK-NOT:     expand_shape
nv_tensor_ir.graph @low_rank(%arg0: tensor<8xf32>, %arg1: tensor<f32>, %arg2: f32) -> tensor<8xf32> {
  %0 = neg %arg0 : tensor<8xf32>
  results %0 : tensor<8xf32>
}

// -----

// An alignment alone does not set strides, so the tensor is row-major.
// CHECK-LABEL: nv_tensor_ir.graph @alignment_only
// CHECK-SAME:    (%[[ARG:.+]]: tensor<2x3xf32>
// CHECK:         %[[MERGED:.+]] = tensor.collapse_shape %[[ARG]] {{\[\[}}0, 1]] : tensor<2x3xf32> into tensor<6xf32>
// CHECK:         %[[RESTORED:.+]] = tensor.expand_shape %[[MERGED]] {{\[\[}}0, 1]] output_shape [2, 3] : tensor<6xf32> into tensor<2x3xf32>
// CHECK:         neg %[[RESTORED]]
nv_tensor_ir.graph @alignment_only(
    %arg0: tensor<2x3xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<alignment = 16>})
    -> tensor<2x3xf32> {
  %0 = neg %arg0 : tensor<2x3xf32>
  results %0 : tensor<2x3xf32>
}

// -----

// Without strides, the static run after a dynamic dimension merges, and the
// dynamic dimension stays. Its extent is read from the merged tensor, and needs
// no division, as its group has no static dimension.
// CHECK-LABEL: nv_tensor_ir.graph @row_major_leading_dynamic
// CHECK-SAME:    (%[[ARG:.+]]: tensor<?x4x8xf32>) -> tensor<?x4x8xf32>
// CHECK:         %[[IN_MERGED:.+]] = tensor.collapse_shape %[[ARG]] {{\[\[}}0], [1, 2]] : tensor<?x4x8xf32> into tensor<?x32xf32>
// CHECK:         %[[IN_SIZE:.+]] = dim %[[IN_MERGED]] dimension = 0 : tensor<?x32xf32>
// CHECK-NEXT:    %[[IN_RESTORED:.+]] = tensor.expand_shape %[[IN_MERGED]] {{\[\[}}0], [1, 2]] output_shape [%[[IN_SIZE]], 4, 8] : tensor<?x32xf32> into tensor<?x4x8xf32>
// CHECK:         %[[NEG:.+]] = neg %[[IN_RESTORED]] : tensor<?x4x8xf32>
// CHECK:         %[[OUT_MERGED:.+]] = tensor.collapse_shape %[[NEG]] {{\[\[}}0], [1, 2]] : tensor<?x4x8xf32> into tensor<?x32xf32>
// CHECK:         %[[OUT_SIZE:.+]] = dim %[[OUT_MERGED]] dimension = 0 : tensor<?x32xf32>
// CHECK-NEXT:    %[[OUT_RESTORED:.+]] = tensor.expand_shape %[[OUT_MERGED]] {{\[\[}}0], [1, 2]] output_shape [%[[OUT_SIZE]], 4, 8] : tensor<?x32xf32> into tensor<?x4x8xf32>
// CHECK:         results %[[OUT_RESTORED]]
nv_tensor_ir.graph @row_major_leading_dynamic(%arg0: tensor<?x4x8xf32>) -> tensor<?x4x8xf32> {
  %0 = neg %arg0 : tensor<?x4x8xf32>
  results %0 : tensor<?x4x8xf32>
}

// -----

// Static runs on both sides of a dynamic dimension merge separately. The
// dynamic extent is read at the dimension of the merged tensor, which is 1,
// not at the dimension 2 of the original.
// CHECK-LABEL: nv_tensor_ir.graph @row_major_dynamic_between
// CHECK-SAME:    (%[[ARG:.+]]: tensor<2x3x?x4x5xf32>
// CHECK:         %[[MERGED:.+]] = tensor.collapse_shape %[[ARG]] {{\[\[}}0, 1], [2], [3, 4]] : tensor<2x3x?x4x5xf32> into tensor<6x?x20xf32>
// CHECK:         %[[SIZE:.+]] = dim %[[MERGED]] dimension = 1 : tensor<6x?x20xf32>
// CHECK-NEXT:    %[[RESTORED:.+]] = tensor.expand_shape %[[MERGED]] {{\[\[}}0, 1], [2], [3, 4]] output_shape [2, 3, %[[SIZE]], 4, 5] : tensor<6x?x20xf32> into tensor<2x3x?x4x5xf32>
// CHECK:         neg %[[RESTORED]]
nv_tensor_ir.graph @row_major_dynamic_between(%arg0: tensor<2x3x?x4x5xf32>) -> tensor<2x3x?x4x5xf32> {
  %0 = neg %arg0 : tensor<2x3x?x4x5xf32>
  results %0 : tensor<2x3x?x4x5xf32>
}

// -----

// A row-major tensor with only dynamic dimensions, or with static dimensions
// that are all separated by dynamic ones, has no static run to merge.
// CHECK-LABEL: nv_tensor_ir.graph @row_major_no_static_run
// CHECK-NOT:     collapse_shape
// CHECK-NOT:     expand_shape
nv_tensor_ir.graph @row_major_no_static_run(%arg0: tensor<?x?xf32>, %arg1: tensor<4x?x8xf32>) -> tensor<?x?xf32> {
  %0 = neg %arg0 : tensor<?x?xf32>
  results %0 : tensor<?x?xf32>
}

// -----

// A dimension with a dynamic stride merges only through a dimension of
// extent 1. Without strides on the result, only static runs of it merge.
// CHECK-LABEL: nv_tensor_ir.graph @dynamic_stride_unit_inner
// CHECK-SAME:    (%[[ARG:.+]]: tensor<?x1xf32>
// CHECK:         %[[MERGED:.+]] = tensor.collapse_shape %[[ARG]] {{\[\[}}0, 1]] : tensor<?x1xf32> into tensor<?xf32>
// CHECK:         %[[SIZE:.+]] = dim %[[MERGED]] dimension = 0 : tensor<?xf32>
// CHECK:         %[[RESTORED:.+]] = tensor.expand_shape %[[MERGED]] {{\[\[}}0, 1]] output_shape [%[[SIZE]], 1] : tensor<?xf32> into tensor<?x1xf32>
// CHECK:         %[[NEG:.+]] = neg %[[RESTORED]]
// CHECK-NEXT:    results %[[NEG]]
nv_tensor_ir.graph @dynamic_stride_unit_inner(
    %arg0: tensor<?x1xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, 1]>})
    -> tensor<?x1xf32> {
  %0 = neg %arg0 : tensor<?x1xf32>
  results %0 : tensor<?x1xf32>
}

// -----

// The dimension of extent 1 in front merges with the dynamic dimension and the
// static one behind it, whatever its stride is. The extent of the dynamic
// dimension is the merged extent divided by the static one.
// CHECK-LABEL: nv_tensor_ir.graph @unit_outer_dynamic
// CHECK-SAME:    (%[[ARG:.+]]: tensor<1x?x8xf32>
// CHECK:         %[[MERGED:.+]] = tensor.collapse_shape %[[ARG]] {{\[\[}}0, 1, 2]] : tensor<1x?x8xf32> into tensor<?xf32>
// CHECK:         %[[TOTAL:.+]] = dim %[[MERGED]] dimension = 0 : tensor<?xf32>
// CHECK:         %[[EIGHT:.+]] = arith.constant 8 : index
// CHECK:         %[[ROWS:.+]] = arith.divui %[[TOTAL]], %[[EIGHT]] : index
// CHECK:         tensor.expand_shape %[[MERGED]] {{\[\[}}0, 1, 2]] output_shape [1, %[[ROWS]], 8] : tensor<?xf32> into tensor<1x?x8xf32>
nv_tensor_ir.graph @unit_outer_dynamic(
    %arg0: tensor<1x?x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, 8, 1]>})
    -> tensor<1x?x8xf32> {
  %0 = neg %arg0 : tensor<1x?x8xf32>
  results %0 : tensor<1x?x8xf32>
}

// -----

// A dynamic dimension with a dynamic stride does not merge with the
// dimensions behind a dimension of extent 1.
// CHECK-LABEL: nv_tensor_ir.graph @dynamic_stride_before_unit
// CHECK-SAME:    (%[[ARG:.+]]: tensor<?x1x8xf32>
// CHECK:         %[[MERGED:.+]] = tensor.collapse_shape %[[ARG]] {{\[\[}}0, 1], [2]] : tensor<?x1x8xf32> into tensor<?x8xf32>
// CHECK:         %[[SIZE:.+]] = dim %[[MERGED]] dimension = 0 : tensor<?x8xf32>
// CHECK:         tensor.expand_shape %[[MERGED]] {{\[\[}}0, 1], [2]] output_shape [%[[SIZE]], 1, 8] : tensor<?x8xf32> into tensor<?x1x8xf32>
nv_tensor_ir.graph @dynamic_stride_before_unit(
    %arg0: tensor<?x1x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, 8, 1]>})
    -> tensor<?x1x8xf32> {
  %0 = neg %arg0 : tensor<?x1x8xf32>
  results %0 : tensor<?x1x8xf32>
}

// -----

// Every argument and result is decided on its own: the first argument and the
// second result are row-major and merge, the padded second argument and the
// first result do not, and the rank-1 argument has nothing to merge.
// CHECK-LABEL: nv_tensor_ir.graph @mixed
// CHECK-SAME:    (%[[A0:.+]]: tensor<2x3xf32>, %[[A1:.+]]: tensor<2x3xf32>{{.*}}, %[[A2:.+]]: tensor<5xf32>)
// CHECK:         %[[C0:.+]] = tensor.collapse_shape %[[A0]] {{\[\[}}0, 1]] : tensor<2x3xf32> into tensor<6xf32>
// CHECK:         %[[E0:.+]] = tensor.expand_shape %[[C0]] {{\[\[}}0, 1]] output_shape [2, 3] : tensor<6xf32> into tensor<2x3xf32>
// CHECK:         %[[N0:.+]] = neg %[[E0]]
// CHECK:         %[[N1:.+]] = neg %[[A1]]
// CHECK:         %[[C1:.+]] = tensor.collapse_shape %[[N1]] {{\[\[}}0, 1]] : tensor<2x3xf32> into tensor<6xf32>
// CHECK:         %[[E1:.+]] = tensor.expand_shape %[[C1]] {{\[\[}}0, 1]] output_shape [2, 3] : tensor<6xf32> into tensor<2x3xf32>
// CHECK:         results %[[N0]], %[[E1]]
nv_tensor_ir.graph @mixed(
    %arg0: tensor<2x3xf32>,
    %arg1: tensor<2x3xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [4, 1]>},
    %arg2: tensor<5xf32>)
    -> (tensor<2x3xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [4, 1]>}, tensor<2x3xf32>) {
  %0 = neg %arg0 : tensor<2x3xf32>
  %1 = neg %arg1 : tensor<2x3xf32>
  results %0, %1 : tensor<2x3xf32>, tensor<2x3xf32>
}

// -----

// A tensor with a static extent of 0 is left unchanged: the expansion of a
// merged group with a dynamic dimension divides by the static extents of the
// group.
// CHECK-LABEL: nv_tensor_ir.graph @zero_extent
// CHECK-NOT:     collapse_shape
// CHECK-NOT:     expand_shape
nv_tensor_ir.graph @zero_extent(%arg0: tensor<2x0x3xf32>) -> tensor<2x0x3xf32> {
  %0 = neg %arg0 : tensor<2x0x3xf32>
  results %0 : tensor<2x0x3xf32>
}

// -----

// The zero-extent guard also applies when the tensor has a dynamic dimension:
// merging 0x3 would give a group with a dynamic extent that the expansion
// computes by dividing by 0.
// CHECK-LABEL: nv_tensor_ir.graph @dynamic_zero_extent
// CHECK-NOT:     collapse_shape
// CHECK-NOT:     expand_shape
nv_tensor_ir.graph @dynamic_zero_extent(%arg0: tensor<?x0x3xf32>) -> tensor<?x0x3xf32> {
  %0 = neg %arg0 : tensor<?x0x3xf32>
  results %0 : tensor<?x0x3xf32>
}

// -----

// A result may have strides of 0, as its storage can be a broadcast
// destination. Its dimensions with equal strides still merge.
// CHECK-LABEL: nv_tensor_ir.graph @result_zero_strides
// CHECK-SAME:    (%[[ARG:.+]]: tensor<4x6xf32>
// CHECK-NOT:     collapse_shape
// CHECK:         %[[NEG:.+]] = neg %[[ARG]] : tensor<4x6xf32>
// CHECK:         %[[MERGED:.+]] = tensor.collapse_shape %[[NEG]] {{\[\[}}0, 1]] : tensor<4x6xf32> into tensor<24xf32>
// CHECK:         %[[RESTORED:.+]] = tensor.expand_shape %[[MERGED]] {{\[\[}}0, 1]] output_shape [4, 6] : tensor<24xf32> into tensor<4x6xf32>
// CHECK:         results %[[RESTORED]]
nv_tensor_ir.graph @result_zero_strides(
    %arg0: tensor<4x6xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>})
    -> (tensor<4x6xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [0, 0]>}) {
  %0 = neg %arg0 : tensor<4x6xf32>
  results %0 : tensor<4x6xf32>
}

// -----

// A value returned twice gets its own wrapper for each result.
// CHECK-LABEL: nv_tensor_ir.graph @repeated_result
// CHECK-SAME:    (%[[ARG:.+]]: tensor<2x3xf32>
// CHECK:         %[[NEG:.+]] = neg %[[ARG]] : tensor<2x3xf32>
// CHECK:         %[[MERGED0:.+]] = tensor.collapse_shape %[[NEG]] {{\[\[}}0, 1]] : tensor<2x3xf32> into tensor<6xf32>
// CHECK:         %[[RESTORED0:.+]] = tensor.expand_shape %[[MERGED0]] {{\[\[}}0, 1]] output_shape [2, 3] : tensor<6xf32> into tensor<2x3xf32>
// CHECK:         %[[MERGED1:.+]] = tensor.collapse_shape %[[NEG]] {{\[\[}}0, 1]] : tensor<2x3xf32> into tensor<6xf32>
// CHECK:         %[[RESTORED1:.+]] = tensor.expand_shape %[[MERGED1]] {{\[\[}}0, 1]] output_shape [2, 3] : tensor<6xf32> into tensor<2x3xf32>
// CHECK:         results %[[RESTORED0]], %[[RESTORED1]]
nv_tensor_ir.graph @repeated_result(
    %arg0: tensor<2x3xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [4, 1]>})
    -> (tensor<2x3xf32>, tensor<2x3xf32>) {
  %0 = neg %arg0 : tensor<2x3xf32>
  results %0, %0 : tensor<2x3xf32>, tensor<2x3xf32>
}

// -----

// The product of the extent and the stride of the next dimension overflows
// int64_t, so it is not the stride of the dimension before it: 4 * 2^62 would
// wrap around to 0, the stride of the outer dimension.
// CHECK-LABEL: nv_tensor_ir.graph @result_stride_overflow
// CHECK-SAME:    (%[[ARG:.+]]: tensor<3x4xf32>
// CHECK-NOT:     collapse_shape
// CHECK:         %[[NEG:.+]] = neg %[[ARG]] : tensor<3x4xf32>
// CHECK-NEXT:    results %[[NEG]]
nv_tensor_ir.graph @result_stride_overflow(
    %arg0: tensor<3x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>})
    -> (tensor<3x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [0, 4611686018427387904]>}) {
  %0 = neg %arg0 : tensor<3x4xf32>
  results %0 : tensor<3x4xf32>
}

// -----

// Two runs, each with a dynamic dimension, merge separately. The groups come
// from the strides, and each group computes its own dynamic extent.
// CHECK-LABEL: nv_tensor_ir.graph @two_dynamic_runs
// CHECK-SAME:    (%[[ARG:.+]]: tensor<?x8x?x8xf32>
// CHECK:         %[[MERGED:.+]] = tensor.collapse_shape %[[ARG]] {{\[\[}}0, 1], [2, 3]] : tensor<?x8x?x8xf32> into tensor<?x?xf32>
// CHECK:         %[[TOTAL0:.+]] = dim %[[MERGED]] dimension = 0 : tensor<?x?xf32>
// CHECK:         %[[EIGHT0:.+]] = arith.constant 8 : index
// CHECK:         %[[ROWS0:.+]] = arith.divui %[[TOTAL0]], %[[EIGHT0]] : index
// CHECK:         %[[TOTAL1:.+]] = dim %[[MERGED]] dimension = 1 : tensor<?x?xf32>
// CHECK:         %[[EIGHT1:.+]] = arith.constant 8 : index
// CHECK:         %[[ROWS1:.+]] = arith.divui %[[TOTAL1]], %[[EIGHT1]] : index
// CHECK:         tensor.expand_shape %[[MERGED]] {{\[\[}}0, 1], [2, 3]] output_shape [%[[ROWS0]], 8, %[[ROWS1]], 8] : tensor<?x?xf32> into tensor<?x8x?x8xf32>
nv_tensor_ir.graph @two_dynamic_runs(
    %arg0: tensor<?x8x?x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1, 8, 1]>})
    -> tensor<?x8x?x8xf32> {
  %0 = neg %arg0 : tensor<?x8x?x8xf32>
  results %0 : tensor<?x8x?x8xf32>
}
