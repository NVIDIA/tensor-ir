// RUN: tensor_ir-opt -layout-propagation-pipeline -split-input-file %s | FileCheck %s

module {
// CHECK-LABEL: entry @mixed_rank_getmaxrank
// CHECK-SAME: (%[[A:[^:]+]]: tile<ptr<f32>>, %[[OUT:[^:]+]]: tile<ptr<f32>>)
// CHECK: make_tensor_view %[[A]], shape = [
// CHECK: %[[RELU:[^ ]+]] = maxf {{.*}} propagate_nan
// CHECK: make_tensor_view %[[OUT]], shape = [
// CHECK: store_view_tko weak %[[RELU]],
  nv_tensor_ir.graph @mixed_rank_getmaxrank(
    %a: tensor<64x128x32xf32> {
        nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [4096, 32, 1]>},
    %b: tensor<64x128xf32> {
        nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 64]>}
  ) -> (tensor<64x128x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [4096, 32, 1]>}) {
    %relu = relu_fwd %a {} : tensor<64x128x32xf32>
    results %relu : tensor<64x128x32xf32>
  }
}

// -----

module {
// CHECK-LABEL: entry @mixed_rank_unused_2d
// CHECK-SAME: (%[[A:[^:]+]]: tile<ptr<f32>>, %[[OUT:[^:]+]]: tile<ptr<f32>>)
// CHECK: make_tensor_view %[[A]], shape = [
// CHECK: %[[RELU:[^ ]+]] = maxf {{.*}} propagate_nan
// CHECK: make_tensor_view %[[OUT]], shape = [
// CHECK: store_view_tko weak %[[RELU]],
  nv_tensor_ir.graph @mixed_rank_unused_2d(
    %a: tensor<32x64x16xf32> {
        nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1024, 16, 1]>},
    %b: tensor<32x64xf32> {
        nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 32]>}
  ) -> (tensor<32x64x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1024, 16, 1]>}) {
    %relu = relu_fwd %a {} : tensor<32x64x16xf32>
    results %relu : tensor<32x64x16xf32>
  }
}
