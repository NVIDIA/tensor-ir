// REQUIRES: stablehlo
// RUN: tensor_ir-opt %s --split-input-file --convert-stablehlo-to-tensor-ir | FileCheck %s

// One window per row of the indices, as in an update of a cache. Replacing the
// value is the default combiner, and unique_indices becomes `unique`.
// CHECK-LABEL: nv_tensor_ir.graph @windows
// CHECK-SAME: (%[[CACHE:.+]]: tensor<4x2x20x8xf32>, %[[IDX:.+]]: tensor<4x4xsi32>, %[[UPD:.+]]: tensor<4x1x2x16x8xf32>)
func.func @windows(%cache: tensor<4x2x20x8xf32>, %idx: tensor<4x4xi32>, %upd: tensor<4x1x2x16x8xf32>) -> tensor<4x2x20x8xf32> {
  // CHECK: %[[R:.+]] = scatter %[[CACHE]][%[[IDX]]], %[[UPD]] dims = [0, 1, 2, 3] unique : tensor<4x2x20x8xf32>, tensor<4x4xsi32>, tensor<4x1x2x16x8xf32> -> tensor<4x2x20x8xf32>
  %0 = "stablehlo.scatter"(%cache, %idx, %upd) <{
      indices_are_sorted = true, unique_indices = true,
      scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1, 2, 3, 4], scatter_dims_to_operand_dims = [0, 1, 2, 3], index_vector_dim = 1>}> ({
    ^bb0(%old: tensor<f32>, %new: tensor<f32>):
      stablehlo.return %new : tensor<f32>
  }) : (tensor<4x2x20x8xf32>, tensor<4x4xi32>, tensor<4x1x2x16x8xf32>) -> tensor<4x2x20x8xf32>
  // CHECK: results %[[R]]
  return %0 : tensor<4x2x20x8xf32>
}

// -----

// Points, with the dimensions of the operand in another order. The indices
// are not unique.
// CHECK-LABEL: nv_tensor_ir.graph @points
// CHECK-SAME: (%[[DEST:.+]]: tensor<1x8x4xf32>, %[[IDX:.+]]: tensor<6x3xsi32>, %[[UPD:.+]]: tensor<6x1x1x1xf32>)
func.func @points(%dest: tensor<1x8x4xf32>, %idx: tensor<6x3xi32>, %upd: tensor<6x1x1x1xf32>) -> tensor<1x8x4xf32> {
  // CHECK: %[[R:.+]] = scatter %[[DEST]][%[[IDX]]], %[[UPD]] dims = [2, 0, 1] : tensor<1x8x4xf32>, tensor<6x3xsi32>, tensor<6x1x1x1xf32> -> tensor<1x8x4xf32>
  %0 = "stablehlo.scatter"(%dest, %idx, %upd) <{
      indices_are_sorted = false, unique_indices = false,
      scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1, 2, 3], scatter_dims_to_operand_dims = [2, 0, 1], index_vector_dim = 1>}> ({
    ^bb0(%old: tensor<f32>, %new: tensor<f32>):
      stablehlo.return %new : tensor<f32>
  }) : (tensor<1x8x4xf32>, tensor<6x3xi32>, tensor<6x1x1x1xf32>) -> tensor<1x8x4xf32>
  // CHECK: results %[[R]]
  return %0 : tensor<1x8x4xf32>
}

// -----

// Built-in arithmetic combiners: add (with either operand order), mul, min, max.
// CHECK-LABEL: nv_tensor_ir.graph @builtin_combiners
// CHECK-SAME: (%[[TABLE:.+]]: tensor<16x4xf32>, %[[IDX:.+]]: tensor<5x1xsi32>, %[[UPD:.+]]: tensor<5x1x4xf32>)
func.func @builtin_combiners(%table: tensor<16x4xf32>, %idx: tensor<5x1xi32>, %upd: tensor<5x1x4xf32>) -> tensor<16x4xf32> {
  // CHECK: %[[A:.+]] = scatter %[[TABLE]][%[[IDX]]], %[[UPD]] dims = [0] combiner = add : tensor<16x4xf32>, tensor<5x1xsi32>, tensor<5x1x4xf32> -> tensor<16x4xf32>
  %0 = "stablehlo.scatter"(%table, %idx, %upd) <{
      indices_are_sorted = false, unique_indices = false,
      scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1, 2], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
    ^bb0(%old: tensor<f32>, %new: tensor<f32>):
      %sum = stablehlo.add %new, %old : tensor<f32>
      stablehlo.return %sum : tensor<f32>
  }) : (tensor<16x4xf32>, tensor<5x1xi32>, tensor<5x1x4xf32>) -> tensor<16x4xf32>
  // CHECK: %[[M:.+]] = scatter %[[A]][%[[IDX]]], %[[UPD]] dims = [0] combiner = mul : tensor<16x4xf32>, tensor<5x1xsi32>, tensor<5x1x4xf32> -> tensor<16x4xf32>
  %1 = "stablehlo.scatter"(%0, %idx, %upd) <{
      indices_are_sorted = false, unique_indices = false,
      scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1, 2], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
    ^bb0(%old: tensor<f32>, %new: tensor<f32>):
      %p = stablehlo.multiply %old, %new : tensor<f32>
      stablehlo.return %p : tensor<f32>
  }) : (tensor<16x4xf32>, tensor<5x1xi32>, tensor<5x1x4xf32>) -> tensor<16x4xf32>
  // CHECK: %[[MN:.+]] = scatter %[[M]][%[[IDX]]], %[[UPD]] dims = [0] combiner = min : tensor<16x4xf32>, tensor<5x1xsi32>, tensor<5x1x4xf32> -> tensor<16x4xf32>
  %2 = "stablehlo.scatter"(%1, %idx, %upd) <{
      indices_are_sorted = false, unique_indices = false,
      scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1, 2], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
    ^bb0(%old: tensor<f32>, %new: tensor<f32>):
      %mn = stablehlo.minimum %old, %new : tensor<f32>
      stablehlo.return %mn : tensor<f32>
  }) : (tensor<16x4xf32>, tensor<5x1xi32>, tensor<5x1x4xf32>) -> tensor<16x4xf32>
  // CHECK: %[[MX:.+]] = scatter %[[MN]][%[[IDX]]], %[[UPD]] dims = [0] combiner = max : tensor<16x4xf32>, tensor<5x1xsi32>, tensor<5x1x4xf32> -> tensor<16x4xf32>
  %3 = "stablehlo.scatter"(%2, %idx, %upd) <{
      indices_are_sorted = false, unique_indices = false,
      scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1, 2], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
    ^bb0(%old: tensor<f32>, %new: tensor<f32>):
      %mx = stablehlo.maximum %old, %new : tensor<f32>
      stablehlo.return %mx : tensor<f32>
  }) : (tensor<16x4xf32>, tensor<5x1xi32>, tensor<5x1x4xf32>) -> tensor<16x4xf32>
  // CHECK: results %[[MX]]
  return %3 : tensor<16x4xf32>
}

// -----

// An inserted window dimension becomes a unit dimension of the window, and the
// dimension of the updates that indexes the windows is moved first.
// CHECK-LABEL: nv_tensor_ir.graph @inserted_window_dimension
// CHECK-SAME: (%[[DEST:.+]]: tensor<8x4xf32>, %[[IDX:.+]]: tensor<3x1xsi32>, %[[UPD:.+]]: tensor<4x3xf32>)
func.func @inserted_window_dimension(%dest: tensor<8x4xf32>, %idx: tensor<3x1xi32>, %upd: tensor<4x3xf32>) -> tensor<8x4xf32> {
  // CHECK: %[[T:.+]] = transpose %[[UPD]] permutation = [1, 0] : tensor<4x3xf32> -> tensor<3x4xf32>
  // CHECK: %[[W:.+]] = reshape %[[T]] : tensor<3x4xf32> -> tensor<3x1x4xf32>
  // CHECK: %[[R:.+]] = scatter %[[DEST]][%[[IDX]]], %[[W]] dims = [0] : tensor<8x4xf32>, tensor<3x1xsi32>, tensor<3x1x4xf32> -> tensor<8x4xf32>
  %0 = "stablehlo.scatter"(%dest, %idx, %upd) <{
      indices_are_sorted = false, unique_indices = false,
      scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [0], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
    ^bb0(%old: tensor<f32>, %new: tensor<f32>):
      stablehlo.return %new : tensor<f32>
  }) : (tensor<8x4xf32>, tensor<3x1xi32>, tensor<4x3xf32>) -> tensor<8x4xf32>
  // CHECK: results %[[R]]
  return %0 : tensor<8x4xf32>
}

// -----

// Batching dimensions map to scatter batch_dims.
// CHECK-LABEL: nv_tensor_ir.graph @batching_dims
// CHECK-SAME: (%[[DEST:.+]]: tensor<4x100x32xf32>, %[[IDX:.+]]: tensor<4x8x1xsi32>, %[[UPD:.+]]: tensor<4x8x32xf32>)
func.func @batching_dims(%dest: tensor<4x100x32xf32>, %idx: tensor<4x8x1xi32>, %upd: tensor<4x8x32xf32>) -> tensor<4x100x32xf32> {
  // CHECK: %[[W:.+]] = reshape %[[UPD]] : tensor<4x8x32xf32> -> tensor<4x8x1x32xf32>
  // CHECK: %[[R:.+]] = scatter %[[DEST]][%[[IDX]]], %[[W]] dims = [1] batch_dims = 1 unique : tensor<4x100x32xf32>, tensor<4x8x1xsi32>, tensor<4x8x1x32xf32> -> tensor<4x100x32xf32>
  %0 = "stablehlo.scatter"(%dest, %idx, %upd) <{
      indices_are_sorted = false, unique_indices = true,
      scatter_dimension_numbers = #stablehlo.scatter<
        update_window_dims = [2],
        inserted_window_dims = [1],
        input_batching_dims = [0],
        scatter_indices_batching_dims = [0],
        scatter_dims_to_operand_dims = [1],
        index_vector_dim = 2>}> ({
    ^bb0(%old: tensor<f32>, %new: tensor<f32>):
      stablehlo.return %new : tensor<f32>
  }) : (tensor<4x100x32xf32>, tensor<4x8x1xi32>, tensor<4x8x32xf32>) -> tensor<4x100x32xf32>
  // CHECK: results %[[R]]
  return %0 : tensor<4x100x32xf32>
}

// -----

// Multi-operand scatter with a custom combiner (argmax) translates the body to
// signless scalar arith ops.
// CHECK-LABEL: nv_tensor_ir.graph @multi_operand_custom
// CHECK-SAME: (%[[VALS:.+]]: tensor<16xf32>, %[[IDS:.+]]: tensor<16xsi32>, %[[IDX:.+]]: tensor<4x1xsi32>, %[[NV:.+]]: tensor<4xf32>, %[[NI:.+]]: tensor<4xsi32>)
func.func @multi_operand_custom(%vals: tensor<16xf32>, %ids: tensor<16xi32>, %idx: tensor<4x1xi32>, %nv: tensor<4xf32>, %ni: tensor<4xi32>) -> (tensor<16xf32>, tensor<16xi32>) {
  // CHECK: %[[UV:.+]] = reshape %[[NV]] : tensor<4xf32> -> tensor<4x1xf32>
  // CHECK: %[[UI:.+]] = reshape %[[NI]] : tensor<4xsi32> -> tensor<4x1xsi32>
  // CHECK: %[[R:.+]]:2 = scatter (%[[VALS]], %[[IDS]])[%[[IDX]]], (%[[UV]], %[[UI]]) dims = [0] combiner = custom (%[[OV:.+]]: f32, %[[OI:.+]]: i32, %[[AV:.+]]: f32, %[[AI:.+]]: i32) {
  // CHECK-NEXT:   %[[GT:.+]] = arith.cmpf ogt, %[[AV]], %[[OV]] : f32
  // CHECK-NEXT:   %[[MV:.+]] = arith.select %[[GT]], %[[AV]], %[[OV]] : f32
  // CHECK-NEXT:   %[[MI:.+]] = arith.select %[[GT]], %[[AI]], %[[OI]] : i32
  // CHECK-NEXT:   nv_tensor_ir.yield %[[MV]], %[[MI]] : f32, i32
  // CHECK-NEXT: } : (tensor<16xf32>, tensor<16xsi32>), tensor<4x1xsi32>, (tensor<4x1xf32>, tensor<4x1xsi32>) -> (tensor<16xf32>, tensor<16xsi32>)
  %0:2 = "stablehlo.scatter"(%vals, %ids, %idx, %nv, %ni) <{
      indices_are_sorted = false, unique_indices = false,
      scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
    ^bb0(%ov: tensor<f32>, %oi: tensor<i32>, %av: tensor<f32>, %ai: tensor<i32>):
      %gt = stablehlo.compare GT, %av, %ov : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %mv = stablehlo.select %gt, %av, %ov : tensor<i1>, tensor<f32>
      %mi = stablehlo.select %gt, %ai, %oi : tensor<i1>, tensor<i32>
      stablehlo.return %mv, %mi : tensor<f32>, tensor<i32>
  }) : (tensor<16xf32>, tensor<16xi32>, tensor<4x1xi32>, tensor<4xf32>, tensor<4xi32>) -> (tensor<16xf32>, tensor<16xi32>)
  // CHECK: results %[[R]]#0, %[[R]]#1
  return %0#0, %0#1 : tensor<16xf32>, tensor<16xi32>
}

// -----

// Non-leading destination batching dimension transposes the destination before
// scatter and restores its original dimension order afterward.
// CHECK-LABEL: nv_tensor_ir.graph @non_leading_batching_dim
// CHECK-SAME: (%[[DEST:.+]]: tensor<10x4x8xf32>, %[[IDX:.+]]: tensor<3x4x1xsi32>, %[[UPD:.+]]: tensor<3x4x8xf32>)
func.func @non_leading_batching_dim(%dest: tensor<10x4x8xf32>, %idx: tensor<3x4x1xi32>, %upd: tensor<3x4x8xf32>) -> tensor<10x4x8xf32> {
  // CHECK-NEXT: %[[DT:.+]] = transpose %[[DEST]] permutation = [1, 0, 2] : tensor<10x4x8xf32> -> tensor<4x10x8xf32>
  // CHECK-NEXT: %[[IT:.+]] = transpose %[[IDX]] permutation = [1, 0, 2] : tensor<3x4x1xsi32> -> tensor<4x3x1xsi32>
  // CHECK-NEXT: %[[UT:.+]] = transpose %[[UPD]] permutation = [1, 0, 2] : tensor<3x4x8xf32> -> tensor<4x3x8xf32>
  // CHECK-NEXT: %[[UR:.+]] = reshape %[[UT]] : tensor<4x3x8xf32> -> tensor<4x3x1x8xf32>
  // CHECK-NEXT: %[[S:.+]] = scatter %[[DT]][%[[IT]]], %[[UR]] dims = [1] batch_dims = 1 : tensor<4x10x8xf32>, tensor<4x3x1xsi32>, tensor<4x3x1x8xf32> -> tensor<4x10x8xf32>
  // CHECK-NEXT: %[[RES:.+]] = transpose %[[S]] permutation = [1, 0, 2] : tensor<4x10x8xf32> -> tensor<10x4x8xf32>
  // CHECK-NEXT: results %[[RES]] : tensor<10x4x8xf32>
  %0 = "stablehlo.scatter"(%dest, %idx, %upd) <{
      indices_are_sorted = false, unique_indices = false,
      scatter_dimension_numbers = #stablehlo.scatter<
        update_window_dims = [2],
        inserted_window_dims = [0],
        input_batching_dims = [1],
        scatter_indices_batching_dims = [1],
        scatter_dims_to_operand_dims = [0],
        index_vector_dim = 2>}> ({
    ^bb0(%old: tensor<f32>, %new: tensor<f32>):
      stablehlo.return %new : tensor<f32>
  }) : (tensor<10x4x8xf32>, tensor<3x4x1xi32>, tensor<3x4x8xf32>) -> tensor<10x4x8xf32>
  return %0 : tensor<10x4x8xf32>
}

// -----

// Multi-operand scatter with a built-in combiner (add).
// CHECK-LABEL: nv_tensor_ir.graph @multi_operand_add
// CHECK-SAME: (%[[A:.+]]: tensor<8x4xf32>, %[[B:.+]]: tensor<8x4xsi32>, %[[IDX:.+]]: tensor<2x1xsi32>, %[[UA:.+]]: tensor<2x4xf32>, %[[UB:.+]]: tensor<2x4xsi32>)
func.func @multi_operand_add(%a: tensor<8x4xf32>, %b: tensor<8x4xi32>, %idx: tensor<2x1xi32>, %ua: tensor<2x4xf32>, %ub: tensor<2x4xi32>) -> (tensor<8x4xf32>, tensor<8x4xi32>) {
  // CHECK: %[[UAR:.+]] = reshape %[[UA]] : tensor<2x4xf32> -> tensor<2x1x4xf32>
  // CHECK: %[[UBR:.+]] = reshape %[[UB]] : tensor<2x4xsi32> -> tensor<2x1x4xsi32>
  // CHECK: %[[R:.+]]:2 = scatter (%[[A]], %[[B]])[%[[IDX]]], (%[[UAR]], %[[UBR]]) dims = [0] combiner = add : (tensor<8x4xf32>, tensor<8x4xsi32>), tensor<2x1xsi32>, (tensor<2x1x4xf32>, tensor<2x1x4xsi32>) -> (tensor<8x4xf32>, tensor<8x4xsi32>)
  %0:2 = "stablehlo.scatter"(%a, %b, %idx, %ua, %ub) <{
      indices_are_sorted = false, unique_indices = false,
      scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
    ^bb0(%oa: tensor<f32>, %ob: tensor<i32>, %na: tensor<f32>, %nb: tensor<i32>):
      %sa = stablehlo.add %oa, %na : tensor<f32>
      %sb = stablehlo.add %ob, %nb : tensor<i32>
      stablehlo.return %sa, %sb : tensor<f32>, tensor<i32>
  }) : (tensor<8x4xf32>, tensor<8x4xi32>, tensor<2x1xi32>, tensor<2x4xf32>, tensor<2x4xi32>) -> (tensor<8x4xf32>, tensor<8x4xi32>)
  // CHECK: results %[[R]]#0, %[[R]]#1
  return %0#0, %0#1 : tensor<8x4xf32>, tensor<8x4xi32>
}

// -----

// Boolean scatter with add combiner uses custom combiner with arith.ori
// (logical OR, not integer XOR).
// CHECK-LABEL: nv_tensor_ir.graph @boolean_scatter_add
// CHECK-SAME: (%[[DEST:.+]]: tensor<8xi1>, %[[IDX:.+]]: tensor<3x1xsi32>, %[[UPD:.+]]: tensor<3xi1>)
func.func @boolean_scatter_add(%dest: tensor<8xi1>, %idx: tensor<3x1xi32>, %upd: tensor<3xi1>) -> tensor<8xi1> {
  // CHECK: %[[UPDR:.+]] = reshape %[[UPD]] : tensor<3xi1> -> tensor<3x1xi1>
  // CHECK: %[[R:.+]] = scatter %[[DEST]][%[[IDX]]], %[[UPDR]] dims = [0] combiner = custom (%[[OLD:.+]]: i1, %[[NEW:.+]]: i1) {
  // CHECK-NEXT:   %[[OR:.+]] = arith.ori %[[OLD]], %[[NEW]] : i1
  // CHECK-NEXT:   nv_tensor_ir.yield %[[OR]] : i1
  // CHECK-NEXT: } : tensor<8xi1>, tensor<3x1xsi32>, tensor<3x1xi1> -> tensor<8xi1>
  %0 = "stablehlo.scatter"(%dest, %idx, %upd) <{
      indices_are_sorted = false, unique_indices = false,
      scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
    ^bb0(%old: tensor<i1>, %new: tensor<i1>):
      %s = stablehlo.add %old, %new : tensor<i1>
      stablehlo.return %s : tensor<i1>
  }) : (tensor<8xi1>, tensor<3x1xi32>, tensor<3xi1>) -> tensor<8xi1>
  // CHECK: results %[[R]]
  return %0 : tensor<8xi1>
}
