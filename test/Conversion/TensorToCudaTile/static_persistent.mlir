// RUN: tensor_ir-opt -layout-propagation-pipeline="persistence-mode=static sm-count=148 occupancy=2" %s | FileCheck %s

module {

// CHECK-LABEL: entry @add_static_persistent
// CHECK-SAME: occupancy = 2
// CHECK: %[[GRID:[^ ]+]] = constant <i32: 296>
// CHECK: %[[BLOCK:[^, ]+]], %{{[^ ]+}}, %{{[^ ]+}} = get_tile_block_id
// CHECK: for %[[IV:[^ ]+]] in (%[[BLOCK]] to {{.*}}, step %[[GRID]])
// CHECK: %[[A:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: %[[B:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: %[[SUM:[^ ]+]] = addf %[[A]], %[[B]]
// CHECK: store_view_tko weak %[[SUM]],
  nv_tensor_ir.graph @add_static_persistent(
      %arg0: tensor<3200x32x64xf32>{nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [2048, 64, 1]>},
      %arg1: tensor<3200x32x64xf32>{nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [2048, 64, 1]>}
  ) -> (tensor<3200x32x64xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [2048, 64, 1]>}) {
      %result = add %arg0, %arg1 : tensor<3200x32x64xf32>
      results %result : tensor<3200x32x64xf32>
  }
}
