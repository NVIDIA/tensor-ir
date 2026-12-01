// RUN: tensor_ir-opt %s | FileCheck %s
// RUN: tensor_ir-opt %s | tensor_ir-opt | FileCheck %s
// RUN: tensor_ir-opt %s --mlir-print-op-generic | tensor_ir-opt | FileCheck %s
// RUN: tensor_ir-opt %s --emit-bytecode | tensor_ir-opt | FileCheck %s
// Tests parsing and printing of the valid forms of update_slice. Invalid forms
// are in update-slice-invalid.mlir.

// Static starts.
// CHECK-LABEL: func.func @static_starts
// CHECK-SAME:    (%[[DEST:.+]]: tensor<4x6xf32>, %[[UPDATE:.+]]: tensor<2x3xf32>)
// CHECK:         %[[OUT:.+]] = nv_tensor_ir.update_slice %[[DEST]], %[[UPDATE]] starts = [1, 2] : tensor<4x6xf32>, tensor<2x3xf32> -> tensor<4x6xf32>
// CHECK:         return %[[OUT]]
func.func @static_starts(%dest: tensor<4x6xf32>, %update: tensor<2x3xf32>) -> tensor<4x6xf32> {
  %out = nv_tensor_ir.update_slice %dest, %update starts = [1, 2] : tensor<4x6xf32>, tensor<2x3xf32> -> tensor<4x6xf32>
  return %out : tensor<4x6xf32>
}

// A dynamic start is an index operand, and static and dynamic starts mix as
// they do for slice.
// CHECK-LABEL: func.func @dynamic_starts
// CHECK-SAME:    (%[[DEST:.+]]: tensor<4x6xf32>, %[[UPDATE:.+]]: tensor<2x3xf32>, %[[ROW:.+]]: index, %[[COL:.+]]: index)
// CHECK:         nv_tensor_ir.update_slice %[[DEST]], %[[UPDATE]] starts = [%[[ROW]], 2] : tensor<4x6xf32>, tensor<2x3xf32> -> tensor<4x6xf32>
// CHECK:         nv_tensor_ir.update_slice %[[DEST]], %[[UPDATE]] starts = [%[[ROW]], %[[COL]]] : tensor<4x6xf32>, tensor<2x3xf32> -> tensor<4x6xf32>
func.func @dynamic_starts(%dest: tensor<4x6xf32>, %update: tensor<2x3xf32>, %row: index, %col: index) -> (tensor<4x6xf32>, tensor<4x6xf32>) {
  %a = nv_tensor_ir.update_slice %dest, %update starts = [%row, 2] : tensor<4x6xf32>, tensor<2x3xf32> -> tensor<4x6xf32>
  %b = nv_tensor_ir.update_slice %dest, %update starts = [%row, %col] : tensor<4x6xf32>, tensor<2x3xf32> -> tensor<4x6xf32>
  return %a, %b : tensor<4x6xf32>, tensor<4x6xf32>
}

// Dynamic extents are not checked.
// CHECK-LABEL: func.func @dynamic_extents
// CHECK-SAME:    (%[[DEST:.+]]: tensor<?x6xf32>, %[[UPDATE:.+]]: tensor<?x6xf32>, %[[ROW:.+]]: index)
// CHECK:         %[[OUT:.+]] = nv_tensor_ir.update_slice %[[DEST]], %[[UPDATE]] starts = [%[[ROW]], 0] : tensor<?x6xf32>, tensor<?x6xf32> -> tensor<?x6xf32>
// CHECK:         return %[[OUT]]
func.func @dynamic_extents(%dest: tensor<?x6xf32>, %update: tensor<?x6xf32>, %row: index) -> tensor<?x6xf32> {
  %out = nv_tensor_ir.update_slice %dest, %update starts = [%row, 0] : tensor<?x6xf32>, tensor<?x6xf32> -> tensor<?x6xf32>
  return %out : tensor<?x6xf32>
}

// Rank-0, empty updates, and static starts past dest - update (clamped at
// runtime) are valid, including in graph short form.
// CHECK-LABEL: nv_tensor_ir.graph @edge_forms
// CHECK-SAME:    (%[[SCALAR_DEST:.+]]: tensor<f32>, %[[SCALAR_UPD:.+]]: tensor<f32>, %[[DEST:.+]]: tensor<4x6xsi32>, %[[EMPTY:.+]]: tensor<0x6xsi32>, %[[WIN:.+]]: tensor<2x3xsi32>)
// CHECK:         %[[S:.+]] = update_slice %[[SCALAR_DEST]], %[[SCALAR_UPD]] starts = [] : tensor<f32>, tensor<f32> -> tensor<f32>
// CHECK:         %[[E:.+]] = update_slice %[[DEST]], %[[EMPTY]] starts = [10, 0] : tensor<4x6xsi32>, tensor<0x6xsi32> -> tensor<4x6xsi32>
// CHECK:         %[[C:.+]] = update_slice %[[E]], %[[WIN]] starts = [9, 8] : tensor<4x6xsi32>, tensor<2x3xsi32> -> tensor<4x6xsi32>
// CHECK:         results %[[S]], %[[C]] : tensor<f32>, tensor<4x6xsi32>
nv_tensor_ir.graph @edge_forms(
    %scalar_dest: tensor<f32>, %scalar_upd: tensor<f32>,
    %dest: tensor<4x6xsi32>, %empty: tensor<0x6xsi32>,
    %win: tensor<2x3xsi32>) -> (tensor<f32>, tensor<4x6xsi32>) {
  %s = update_slice %scalar_dest, %scalar_upd starts = []
      : tensor<f32>, tensor<f32> -> tensor<f32>
  %e = update_slice %dest, %empty starts = [10, 0]
      : tensor<4x6xsi32>, tensor<0x6xsi32> -> tensor<4x6xsi32>
  %c = update_slice %e, %win starts = [9, 8]
      : tensor<4x6xsi32>, tensor<2x3xsi32> -> tensor<4x6xsi32>
  results %s, %c : tensor<f32>, tensor<4x6xsi32>
}

