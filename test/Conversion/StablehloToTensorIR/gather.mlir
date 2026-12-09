// REQUIRES: stablehlo
// RUN: tensor_ir-opt %s --split-input-file --convert-stablehlo-to-tensor-ir | FileCheck %s

// Rows of a table. The slice dimension is not collapsed, so the gather result
// already has the exact output shape.
// CHECK-LABEL: nv_tensor_ir.graph @rows
// CHECK-SAME: (%[[TABLE:.+]]: tensor<8x4xf32>, %[[IDX:.+]]: tensor<3x1xsi32>) -> tensor<3x1x4xf32>
func.func @rows(%table: tensor<8x4xf32>, %idx: tensor<3x1xi32>) -> tensor<3x1x4xf32> {
  // CHECK-NEXT: %[[G:.+]] = gather %[[TABLE]][%[[IDX]]] dims = [0] : tensor<8x4xf32>, tensor<3x1xsi32> -> tensor<3x1x4xf32>
  %0 = "stablehlo.gather"(%table, %idx) <{
      dimension_numbers = #stablehlo.gather<offset_dims = [1, 2], start_index_map = [0], index_vector_dim = 1>,
      indices_are_sorted = false, slice_sizes = array<i64: 1, 4>}>
      : (tensor<8x4xf32>, tensor<3x1xi32>) -> tensor<3x1x4xf32>
  // CHECK-NEXT: results %[[G]] : tensor<3x1x4xf32>
  return %0 : tensor<3x1x4xf32>
}

// -----

// A collapsed slice dimension is dropped by reshape.
// CHECK-LABEL: nv_tensor_ir.graph @collapsed
// CHECK-SAME: (%[[TABLE:.+]]: tensor<8x4xf32>, %[[IDX:.+]]: tensor<3x1xsi32>) -> tensor<3x4xf32>
func.func @collapsed(%table: tensor<8x4xf32>, %idx: tensor<3x1xi32>) -> tensor<3x4xf32> {
  // CHECK-NEXT: %[[G:.+]] = gather %[[TABLE]][%[[IDX]]] dims = [0] : tensor<8x4xf32>, tensor<3x1xsi32> -> tensor<3x1x4xf32>
  // CHECK-NEXT: %[[R:.+]] = reshape %[[G]] : tensor<3x1x4xf32> -> tensor<3x4xf32>
  // CHECK-NEXT: results %[[R]] : tensor<3x4xf32>
  %0 = "stablehlo.gather"(%table, %idx) <{
      dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>,
      indices_are_sorted = false, slice_sizes = array<i64: 1, 4>}>
      : (tensor<8x4xf32>, tensor<3x1xi32>) -> tensor<3x4xf32>
  return %0 : tensor<3x4xf32>
}

// -----

// offset_dims puts the offset dimension first: the result is transposed.
// CHECK-LABEL: nv_tensor_ir.graph @offset_first
// CHECK-SAME: (%[[TABLE:.+]]: tensor<8x4xf32>, %[[IDX:.+]]: tensor<3x1xsi32>) -> tensor<4x3xf32>
func.func @offset_first(%table: tensor<8x4xf32>, %idx: tensor<3x1xi32>) -> tensor<4x3xf32> {
  // CHECK-NEXT: %[[G:.+]] = gather %[[TABLE]][%[[IDX]]] dims = [0] : tensor<8x4xf32>, tensor<3x1xsi32> -> tensor<3x1x4xf32>
  // CHECK-NEXT: %[[R:.+]] = reshape %[[G]] : tensor<3x1x4xf32> -> tensor<3x4xf32>
  // CHECK-NEXT: %[[T:.+]] = transpose %[[R]] permutation = [1, 0] : tensor<3x4xf32> -> tensor<4x3xf32>
  // CHECK-NEXT: results %[[T]] : tensor<4x3xf32>
  %0 = "stablehlo.gather"(%table, %idx) <{
      dimension_numbers = #stablehlo.gather<offset_dims = [0], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>,
      indices_are_sorted = false, slice_sizes = array<i64: 1, 4>}>
      : (tensor<8x4xf32>, tensor<3x1xi32>) -> tensor<4x3xf32>
  return %0 : tensor<4x3xf32>
}

// -----

// Multi-dimensional start indices are flattened into windows, then unflattened.
// CHECK-LABEL: nv_tensor_ir.graph @batched_indices
// CHECK-SAME: (%[[TABLE:.+]]: tensor<8x4xf32>, %[[IDX:.+]]: tensor<2x3x1xsi32>) -> tensor<2x3x4xf32>
func.func @batched_indices(%table: tensor<8x4xf32>, %idx: tensor<2x3x1xi32>) -> tensor<2x3x4xf32> {
  // CHECK-NEXT: %[[FLAT:.+]] = reshape %[[IDX]] : tensor<2x3x1xsi32> -> tensor<6x1xsi32>
  // CHECK-NEXT: %[[G:.+]] = gather %[[TABLE]][%[[FLAT]]] dims = [0] : tensor<8x4xf32>, tensor<6x1xsi32> -> tensor<6x1x4xf32>
  // CHECK-NEXT: %[[R:.+]] = reshape %[[G]] : tensor<6x1x4xf32> -> tensor<2x3x4xf32>
  // CHECK-NEXT: results %[[R]] : tensor<2x3x4xf32>
  %0 = "stablehlo.gather"(%table, %idx) <{
      dimension_numbers = #stablehlo.gather<offset_dims = [2], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 2>,
      indices_are_sorted = false, slice_sizes = array<i64: 1, 4>}>
      : (tensor<8x4xf32>, tensor<2x3x1xi32>) -> tensor<2x3x4xf32>
  return %0 : tensor<2x3x4xf32>
}

// -----

// Windows wider than one element with multiple start index components in
// arbitrary order map directly to nv_tensor_ir.gather.
// CHECK-LABEL: nv_tensor_ir.graph @windows_multi_dim
// CHECK-SAME: (%[[T:.+]]: tensor<64x64x8xf16>, %[[IDX:.+]]: tensor<10x2xsi32>) -> tensor<10x4x16x2xf16>
func.func @windows_multi_dim(%t: tensor<64x64x8xf16>, %idx: tensor<10x2xi32>) -> tensor<10x4x16x2xf16> {
  // CHECK-NEXT: %[[G:.+]] = gather %[[T]][%[[IDX]]] dims = [1, 0] : tensor<64x64x8xf16>, tensor<10x2xsi32> -> tensor<10x4x16x2xf16>
  // CHECK-NEXT: results %[[G]] : tensor<10x4x16x2xf16>
  %0 = "stablehlo.gather"(%t, %idx) <{
      dimension_numbers = #stablehlo.gather<offset_dims = [1, 2, 3], start_index_map = [1, 0], index_vector_dim = 1>,
      indices_are_sorted = false, slice_sizes = array<i64: 4, 16, 2>}>
      : (tensor<64x64x8xf16>, tensor<10x2xi32>) -> tensor<10x4x16x2xf16>
  return %0 : tensor<10x4x16x2xf16>
}

// -----

// Implicit trailing index_vector_dim (== rank of start_indices) and non-last
// index_vector_dim.
// CHECK-LABEL: nv_tensor_ir.graph @index_vector_dim_variants
// CHECK-SAME: (%[[T:.+]]: tensor<8x4xf32>, %[[I0:.+]]: tensor<3xsi32>, %[[I1:.+]]: tensor<1x3xsi32>)
func.func @index_vector_dim_variants(%t: tensor<8x4xf32>, %i0: tensor<3xi32>, %i1: tensor<1x3xi32>) -> (tensor<3x4xf32>, tensor<3x4xf32>) {
  // CHECK-NEXT: %[[I0R:.+]] = reshape %[[I0]] : tensor<3xsi32> -> tensor<3x1xsi32>
  // CHECK-NEXT: %[[G0:.+]] = gather %[[T]][%[[I0R]]] dims = [0] : tensor<8x4xf32>, tensor<3x1xsi32> -> tensor<3x1x4xf32>
  // CHECK-NEXT: %[[R0:.+]] = reshape %[[G0]] : tensor<3x1x4xf32> -> tensor<3x4xf32>
  %0 = "stablehlo.gather"(%t, %i0) <{
      dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>,
      indices_are_sorted = false, slice_sizes = array<i64: 1, 4>}>
      : (tensor<8x4xf32>, tensor<3xi32>) -> tensor<3x4xf32>
  // CHECK-NEXT: %[[I1T:.+]] = transpose %[[I1]] permutation = [1, 0] : tensor<1x3xsi32> -> tensor<3x1xsi32>
  // CHECK-NEXT: %[[G1:.+]] = gather %[[T]][%[[I1T]]] dims = [0] : tensor<8x4xf32>, tensor<3x1xsi32> -> tensor<3x1x4xf32>
  // CHECK-NEXT: %[[R1:.+]] = reshape %[[G1]] : tensor<3x1x4xf32> -> tensor<3x4xf32>
  %1 = "stablehlo.gather"(%t, %i1) <{
      dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 0>,
      indices_are_sorted = false, slice_sizes = array<i64: 1, 4>}>
      : (tensor<8x4xf32>, tensor<1x3xi32>) -> tensor<3x4xf32>
  // CHECK-NEXT: results %[[R0]], %[[R1]]
  return %0, %1 : tensor<3x4xf32>, tensor<3x4xf32>
}

// -----

// Operand and start-indices batching dimensions map to gather batch_dims.
// CHECK-LABEL: nv_tensor_ir.graph @batching_dims
// CHECK-SAME: (%[[T:.+]]: tensor<4x100x32xf32>, %[[IDX:.+]]: tensor<8x4x1xsi32>) -> tensor<8x4x32xf32>
func.func @batching_dims(%t: tensor<4x100x32xf32>, %idx: tensor<8x4x1xi32>) -> tensor<8x4x32xf32> {
  // CHECK-NEXT: %[[IT:.+]] = transpose %[[IDX]] permutation = [1, 0, 2] : tensor<8x4x1xsi32> -> tensor<4x8x1xsi32>
  // CHECK-NEXT: %[[G:.+]] = gather %[[T]][%[[IT]]] dims = [1] batch_dims = 1 : tensor<4x100x32xf32>, tensor<4x8x1xsi32> -> tensor<4x8x1x32xf32>
  // CHECK-NEXT: %[[R:.+]] = reshape %[[G]] : tensor<4x8x1x32xf32> -> tensor<4x8x32xf32>
  // CHECK-NEXT: %[[RES:.+]] = transpose %[[R]] permutation = [1, 0, 2] : tensor<4x8x32xf32> -> tensor<8x4x32xf32>
  // CHECK-NEXT: results %[[RES]] : tensor<8x4x32xf32>
  %0 = "stablehlo.gather"(%t, %idx) <{
      dimension_numbers = #stablehlo.gather<
        offset_dims = [2],
        collapsed_slice_dims = [1],
        operand_batching_dims = [0],
        start_indices_batching_dims = [1],
        start_index_map = [1],
        index_vector_dim = 2>,
      indices_are_sorted = false, slice_sizes = array<i64: 1, 1, 32>}>
      : (tensor<4x100x32xf32>, tensor<8x4x1xi32>) -> tensor<8x4x32xf32>
  return %0 : tensor<8x4x32xf32>
}

// -----

// Non-leading operand batching dimension with interleaved offset dimensions
// transposes the operand so batch dims lead, then permutes the result back.
// CHECK-LABEL: nv_tensor_ir.graph @non_leading_batching_dim
// CHECK-SAME: (%[[T:.+]]: tensor<10x4x6x8xf32>, %[[IDX:.+]]: tensor<5x4x1xsi32>) -> tensor<6x5x8x4xf32>
func.func @non_leading_batching_dim(%t: tensor<10x4x6x8xf32>, %idx: tensor<5x4x1xi32>) -> tensor<6x5x8x4xf32> {
  // CHECK-NEXT: %[[ST:.+]] = transpose %[[T]] permutation = [1, 0, 2, 3] : tensor<10x4x6x8xf32> -> tensor<4x10x6x8xf32>
  // CHECK-NEXT: %[[IT:.+]] = transpose %[[IDX]] permutation = [1, 0, 2] : tensor<5x4x1xsi32> -> tensor<4x5x1xsi32>
  // CHECK-NEXT: %[[G:.+]] = gather %[[ST]][%[[IT]]] dims = [1] batch_dims = 1 : tensor<4x10x6x8xf32>, tensor<4x5x1xsi32> -> tensor<4x5x1x6x8xf32>
  // CHECK-NEXT: %[[R:.+]] = reshape %[[G]] : tensor<4x5x1x6x8xf32> -> tensor<4x5x6x8xf32>
  // CHECK-NEXT: %[[RES:.+]] = transpose %[[R]] permutation = [2, 1, 3, 0] : tensor<4x5x6x8xf32> -> tensor<6x5x8x4xf32>
  // CHECK-NEXT: results %[[RES]] : tensor<6x5x8x4xf32>
  %0 = "stablehlo.gather"(%t, %idx) <{
      dimension_numbers = #stablehlo.gather<
        offset_dims = [0, 2],
        collapsed_slice_dims = [0],
        operand_batching_dims = [1],
        start_indices_batching_dims = [1],
        start_index_map = [0],
        index_vector_dim = 2>,
      indices_are_sorted = false, slice_sizes = array<i64: 1, 1, 6, 8>}>
      : (tensor<10x4x6x8xf32>, tensor<5x4x1xi32>) -> tensor<6x5x8x4xf32>
  return %0 : tensor<6x5x8x4xf32>
}
