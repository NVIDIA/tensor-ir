// RUN: tensor_ir-opt %s --pass-pipeline='builtin.module(layout-propagation-pipeline)' | FileCheck %s

// CHECK: nv_tensor_ir.host_entrypoints = [#nv_tensor_ir.entrypoint_metadata<name = "tensor_ir_host_entry_copy_v1", signature = (memref<8xf32, strided<[1]>>) -> memref<8xf32, strided<[1]>>>, #nv_tensor_ir.entrypoint_metadata<name = "tensor_ir_check_support_copy_v1", signature = (memref<8xf32, strided<[1]>>) -> memref<8xf32, strided<[1]>>>]
// CHECK-SAME: nv_tensor_ir.host_object = dense_resource<
// CHECK-SAME: nv_tensor_ir.host_triple =
module {
  nv_tensor_ir.graph @copy(
      %arg: tensor<8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1]>}) ->
      (tensor<8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1]>})
      attributes {tile_size = array<i32: 4>} {
    results %arg : tensor<8xf32>
  }
}
