// RUN: tensor_ir-opt %s | FileCheck %s
// RUN: tensor_ir-opt %s | tensor_ir-opt | FileCheck %s
// RUN: tensor_ir-opt %s --mlir-print-op-generic | tensor_ir-opt | FileCheck %s
// RUN: tensor_ir-opt %s --emit-bytecode | tensor_ir-opt | FileCheck %s
// Tests parsing and printing of to_index, and that its result is accepted as a
// dynamic start of slice. Invalid forms are in to-index-invalid.mlir.

// CHECK-LABEL: func.func @scalar_tensor
// CHECK-SAME:    (%[[IN:.+]]: tensor<si32>)
// CHECK:         %[[OUT:.+]] = nv_tensor_ir.to_index %[[IN]] : tensor<si32>
// CHECK:         return %[[OUT]] : index
func.func @scalar_tensor(%in: tensor<si32>) -> index {
  %out = nv_tensor_ir.to_index %in : tensor<si32>
  return %out : index
}

// CHECK-LABEL: func.func @rank_one
// CHECK-SAME:    (%[[IN:.+]]: tensor<1xsi64>)
// CHECK:         %[[OUT:.+]] = nv_tensor_ir.to_index %[[IN]] : tensor<1xsi64>
// CHECK:         return %[[OUT]] : index
func.func @rank_one(%in: tensor<1xsi64>) -> index {
  %out = nv_tensor_ir.to_index %in : tensor<1xsi64>
  return %out : index
}

// CHECK-LABEL: func.func @high_rank_unsigned
// CHECK-SAME:    (%[[IN:.+]]: tensor<1x1x1xui32>)
// CHECK:         %[[OUT:.+]] = nv_tensor_ir.to_index %[[IN]] : tensor<1x1x1xui32>
// CHECK:         return %[[OUT]] : index
func.func @high_rank_unsigned(%in: tensor<1x1x1xui32>) -> index {
  %out = nv_tensor_ir.to_index %in : tensor<1x1x1xui32>
  return %out : index
}

// CHECK-LABEL: func.func @narrow_types
// CHECK-SAME:    (%[[A:.+]]: tensor<1xsi8>, %[[B:.+]]: tensor<1xui16>)
// CHECK:         %[[X:.+]] = nv_tensor_ir.to_index %[[A]] : tensor<1xsi8>
// CHECK:         %[[Y:.+]] = nv_tensor_ir.to_index %[[B]] : tensor<1xui16>
// CHECK:         return %[[X]], %[[Y]] : index, index
func.func @narrow_types(%a: tensor<1xsi8>, %b: tensor<1xui16>) -> (index, index) {
  %x = nv_tensor_ir.to_index %a : tensor<1xsi8>
  %y = nv_tensor_ir.to_index %b : tensor<1xui16>
  return %x, %y : index, index
}

// The result is a dynamic start of slice.
// CHECK-LABEL: func.func @slice_start
// CHECK-SAME:    (%[[TABLE:.+]]: tensor<8x128xf32>, %[[POS:.+]]: tensor<si32>)
// CHECK:         %[[ROW:.+]] = nv_tensor_ir.to_index %[[POS]] : tensor<si32>
// CHECK:         %[[ROWS:.+]] = nv_tensor_ir.slice %[[TABLE]] starts = [%[[ROW]], 0] limits = [2, 128] strides = [1, 1] : tensor<8x128xf32> -> tensor<2x128xf32>
// CHECK:         return %[[ROWS]]
func.func @slice_start(%table: tensor<8x128xf32>, %pos: tensor<si32>) -> tensor<2x128xf32> {
  %row = nv_tensor_ir.to_index %pos : tensor<si32>
  %rows = nv_tensor_ir.slice %table starts = [%row, 0] limits = [2, 128] strides = [1, 1] : tensor<8x128xf32> -> tensor<2x128xf32>
  return %rows : tensor<2x128xf32>
}
