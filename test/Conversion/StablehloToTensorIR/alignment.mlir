// REQUIRES: stablehlo
// RUN: tensor_ir-opt %s --split-input-file --convert-stablehlo-to-tensor-ir=alignment=256 | FileCheck %s
// RUN: tensor_ir-opt %s --split-input-file --convert-stablehlo-to-tensor-ir | FileCheck %s --check-prefix=NONE
// RUN: not tensor_ir-opt %s --split-input-file --convert-stablehlo-to-tensor-ir=alignment=48 2>&1 | FileCheck %s --check-prefix=INVALID

// The alignment is recorded on every argument and result, rank-0 ones too,
// and is kept apart from other argument attributes.
// CHECK-LABEL: nv_tensor_ir.graph @args_and_results
// CHECK-SAME: (%{{.+}}: tensor<4x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<alignment = 256>, test.keep}
// CHECK-SAME: %{{.+}}: tensor<f32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<alignment = 256>})
// CHECK-SAME: -> (tensor<4x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<alignment = 256>}, tensor<f32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<alignment = 256>})
// NONE-LABEL: nv_tensor_ir.graph @args_and_results
// NONE-NOT: alignment
// NONE: results
// INVALID: error: expected 'alignment' to be 0 or a power of two, but got 48
func.func @args_and_results(%a: tensor<4x8xf32> {test.keep}, %b: tensor<f32>) -> (tensor<4x8xf32>, tensor<f32>) {
  %0 = stablehlo.add %a, %a : tensor<4x8xf32>
  %1 = stablehlo.negate %b : tensor<f32>
  return %0, %1 : tensor<4x8xf32>, tensor<f32>
}

// -----

// The alignment joins the strides of a non-default entry layout, and applies
// to the graphs other than the entry as well.
module attributes {mhlo.xla_entry_computation_parameter_layouts = [dense<[0, 1]> : tensor<2xindex>], mhlo.xla_entry_computation_result_layout = [dense<[1, 0]> : tensor<2xindex>]} {
  // CHECK-LABEL: nv_tensor_ir.graph @main
  // CHECK-SAME: (%{{.+}}: tensor<4x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4], alignment = 256>})
  // CHECK-SAME: -> (tensor<4x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<alignment = 256>})
  // NONE-LABEL: nv_tensor_ir.graph @main
  // NONE-SAME: (%{{.+}}: tensor<4x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>})
  // NONE-NOT: alignment
  // NONE: results
  func.func @main(%a: tensor<4x8xf32>) -> tensor<4x8xf32> {
    %0 = stablehlo.negate %a : tensor<4x8xf32>
    return %0 : tensor<4x8xf32>
  }
  // CHECK-LABEL: nv_tensor_ir.graph private @helper
  // CHECK-SAME: (%{{.+}}: tensor<4x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<alignment = 256>})
  // CHECK-SAME: -> (tensor<4x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<alignment = 256>})
  // NONE-LABEL: nv_tensor_ir.graph private @helper
  // NONE-NOT: alignment
  // NONE: results
  func.func private @helper(%a: tensor<4x8xf32>) -> tensor<4x8xf32> {
    %0 = stablehlo.negate %a : tensor<4x8xf32>
    return %0 : tensor<4x8xf32>
  }
}
