// RUN: tensor_ir-opt %s --pass-pipeline='builtin.module(layout-propagation-pipeline)' | FileCheck %s --implicit-check-not=nv_tensor_ir.assume_shape

// CHECK-LABEL: entry @assumed_dynamic_shape
// CHECK: load_view_tko
// CHECK: cos
// CHECK: store_view_tko
module {
  nv_tensor_ir.graph @assumed_dynamic_shape(
      %a: tensor<?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1]>},
      %b: tensor<?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1]>})
      -> (tensor<?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1]>})
      attributes {tile_size = array<i32: 32>} {
    %n = dim %b dimension = 0 : tensor<?xf32>
    assume_shape %a, [%n] : tensor<?xf32>
    %result = cos %a : tensor<?xf32>
    results %result : tensor<?xf32>
  }
}
