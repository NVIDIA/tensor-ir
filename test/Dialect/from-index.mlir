// RUN: tensor_ir-opt %s | FileCheck %s
// RUN: tensor_ir-opt %s | tensor_ir-opt | FileCheck %s
// RUN: tensor_ir-opt %s --mlir-print-op-generic | tensor_ir-opt | FileCheck %s
// RUN: tensor_ir-opt %s --emit-bytecode | tensor_ir-opt | FileCheck %s
// Tests parsing and printing of from_index, and that it accepts index scalars
// such as dim results. Invalid forms are in from-index-invalid.mlir.

// CHECK-LABEL: func.func @scalar_tensor
// CHECK-SAME:    (%[[IN:.+]]: index)
// CHECK:         %[[OUT:.+]] = nv_tensor_ir.from_index %[[IN]] : tensor<si32>
// CHECK:         return %[[OUT]] : tensor<si32>
func.func @scalar_tensor(%in: index) -> tensor<si32> {
  %out = nv_tensor_ir.from_index %in : tensor<si32>
  return %out : tensor<si32>
}

// CHECK-LABEL: func.func @rank_one
// CHECK-SAME:    (%[[IN:.+]]: index)
// CHECK:         %[[OUT:.+]] = nv_tensor_ir.from_index %[[IN]] : tensor<1xsi64>
// CHECK:         return %[[OUT]] : tensor<1xsi64>
func.func @rank_one(%in: index) -> tensor<1xsi64> {
  %out = nv_tensor_ir.from_index %in : tensor<1xsi64>
  return %out : tensor<1xsi64>
}

// CHECK-LABEL: func.func @high_rank_unsigned
// CHECK-SAME:    (%[[IN:.+]]: index)
// CHECK:         %[[OUT:.+]] = nv_tensor_ir.from_index %[[IN]] : tensor<1x1x1xui64>
// CHECK:         return %[[OUT]] : tensor<1x1x1xui64>
func.func @high_rank_unsigned(%in: index) -> tensor<1x1x1xui64> {
  %out = nv_tensor_ir.from_index %in : tensor<1x1x1xui64>
  return %out : tensor<1x1x1xui64>
}

// CHECK-LABEL: func.func @narrow_types
// CHECK-SAME:    (%[[IN:.+]]: index)
// CHECK:         %[[X:.+]] = nv_tensor_ir.from_index %[[IN]] : tensor<1xsi8>
// CHECK:         %[[Y:.+]] = nv_tensor_ir.from_index %[[IN]] : tensor<1xui16>
// CHECK:         return %[[X]], %[[Y]] : tensor<1xsi8>, tensor<1xui16>
func.func @narrow_types(%in: index) -> (tensor<1xsi8>, tensor<1xui16>) {
  %x = nv_tensor_ir.from_index %in : tensor<1xsi8>
  %y = nv_tensor_ir.from_index %in : tensor<1xui16>
  return %x, %y : tensor<1xsi8>, tensor<1xui16>
}

// Accepts a dynamic extent queried via dim inside a graph.
// CHECK-LABEL: nv_tensor_ir.graph @from_dim
// CHECK-SAME:    (%[[X:.+]]: tensor<?x8xf32>) -> tensor<si32>
// CHECK:         %[[D0:.+]] = dim %[[X]] dimension = 0 : tensor<?x8xf32>
// CHECK:         %[[OUT:.+]] = from_index %[[D0]] : tensor<si32>
// CHECK:         results %[[OUT]] : tensor<si32>
nv_tensor_ir.graph @from_dim(%x: tensor<?x8xf32>) -> tensor<si32> {
  %d0 = dim %x dimension = 0 : tensor<?x8xf32>
  %out = from_index %d0 : tensor<si32>
  results %out : tensor<si32>
}
