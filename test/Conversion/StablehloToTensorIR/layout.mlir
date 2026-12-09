// REQUIRES: stablehlo
// RUN: tensor_ir-opt %s --split-input-file --convert-stablehlo-to-tensor-ir | FileCheck %s

// A non-default layout of the entry computation's parameters and results is
// recorded as the strides of the graph arguments and results; a row-major one,
// and a rank-1 one, need none.
// CHECK-LABEL: nv_tensor_ir.graph @main
// CHECK-SAME: (%[[A:.+]]: tensor<4x6xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>},
// CHECK-SAME:  %[[B:[^:]+]]: tensor<4x6xf32>,
// CHECK-SAME:  %[[C:[^:]+]]: tensor<6xf32>)
// CHECK-SAME: -> (tensor<2x3x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [12, 1, 3]>}, tensor<4x6xf32>)
module attributes {mhlo.xla_entry_computation_parameter_layouts = [dense<[0, 1]> : tensor<2xindex>, dense<[1, 0]> : tensor<2xindex>, dense<[0]> : tensor<1xindex>], mhlo.xla_entry_computation_result_layout = [dense<[1, 2, 0]> : tensor<3xindex>, dense<[1, 0]> : tensor<2xindex>]} {
  func.func @main(%a: tensor<4x6xf32>, %b: tensor<4x6xf32>, %c: tensor<6xf32>) -> (tensor<2x3x4xf32>, tensor<4x6xf32>) {
    %0 = stablehlo.reshape %a : (tensor<4x6xf32>) -> tensor<2x3x4xf32>
    %1 = stablehlo.add %a, %b : tensor<4x6xf32>
    return %0, %1 : tensor<2x3x4xf32>, tensor<4x6xf32>
  }
}

// -----

// The layouts belong to `main`, not to another public function: it is found
// before the functions are converted.
// CHECK-LABEL: nv_tensor_ir.graph @helper
// CHECK-SAME: (%[[H:[^:]+]]: tensor<4x6xf32>)
// CHECK-NOT: mem_layout
// CHECK-LABEL: nv_tensor_ir.graph @main
// CHECK-SAME: (%[[M:.+]]: tensor<4x6xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>})
module attributes {mhlo.xla_entry_computation_parameter_layouts = [dense<[0, 1]> : tensor<2xindex>], mhlo.xla_entry_computation_result_layout = [dense<[1, 0]> : tensor<2xindex>]} {
  func.func @helper(%a: tensor<4x6xf32>) -> tensor<4x6xf32> {
    return %a : tensor<4x6xf32>
  }
  func.func @main(%a: tensor<4x6xf32>) -> tensor<4x6xf32> {
    return %a : tensor<4x6xf32>
  }
}

// -----

// When there is no `main`, layouts apply to the sole public function.
// CHECK-LABEL: nv_tensor_ir.graph @entry
// CHECK-SAME: (%[[A:.+]]: tensor<4x6xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>})
// CHECK-LABEL: nv_tensor_ir.graph private @util
// CHECK-SAME: (%[[U:[^:]+]]: tensor<4x6xf32>)
// CHECK-NOT: mem_layout
module attributes {mhlo.xla_entry_computation_parameter_layouts = [dense<[0, 1]> : tensor<2xindex>]} {
  func.func @entry(%a: tensor<4x6xf32>) -> tensor<4x6xf32> {
    return %a : tensor<4x6xf32>
  }
  func.func private @util(%a: tensor<4x6xf32>) -> tensor<4x6xf32> {
    return %a : tensor<4x6xf32>
  }
}
