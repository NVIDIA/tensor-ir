// RUN: tensor_ir-opt -layout-propagation-pipeline -split-input-file %s | FileCheck %s

// Dynamic slice starts are index graph arguments (i32 kernel parameters). The
// pointer is moved by `start * stride` and the tile is loaded from the new
// origin, so the load itself keeps the static slice shape.
// CHECK-LABEL: entry @dynamic_slice_both_dims
// CHECK-SAME: (%[[IN:.+]]: tile<ptr<f32>>, %[[I:.+]]: tile<i32>, %[[J:.+]]: tile<i32>, %[[OUT:.+]]: tile<ptr<f32>>)
// CHECK: %[[STRIDE:.+]] = constant <i32: 16> : tile<i32>
// CHECK: %[[ROW:.+]] = muli %[[I]], %[[STRIDE]] : tile<i32>
// CHECK: %[[OFFSET:.+]] = addi %[[ROW]], %[[J]] : tile<i32>
// CHECK: %[[PTR:.+]] = offset %[[IN]], %[[OFFSET]] : tile<ptr<f32>>, tile<i32> -> tile<ptr<f32>>
// CHECK: %[[TVIEW:.+]] = make_tensor_view %[[PTR]], shape = [4, 8], strides = [16, 1]
// CHECK: %[[PVIEW:.+]] = make_partition_view %[[TVIEW]]
// CHECK: load_view_tko weak %[[PVIEW]]
nv_tensor_ir.graph @dynamic_slice_both_dims(%in: tensor<8x16xf32>, %i: index, %j: index) -> (tensor<4x8xf32>) {
  %s = slice %in starts = [%i, %j] limits = [4, 8] strides = [1, 1] : tensor<8x16xf32> -> tensor<4x8xf32>
  results %s : tensor<4x8xf32>
}

// -----

// A constant start is part of the static offset and does not need an operand.
// CHECK-LABEL: entry @dynamic_slice_constant_row
// CHECK-SAME: (%[[IN:.+]]: tile<ptr<f32>>, %[[J:.+]]: tile<i32>, %[[OUT:.+]]: tile<ptr<f32>>)
// CHECK: %[[BASE:.+]] = constant <i32: 32> : tile<i32>
// CHECK: %[[OFFSET:.+]] = addi %[[J]], %[[BASE]] : tile<i32>
// CHECK: %[[PTR:.+]] = offset %[[IN]], %[[OFFSET]] : tile<ptr<f32>>, tile<i32> -> tile<ptr<f32>>
// CHECK: make_tensor_view %[[PTR]]
nv_tensor_ir.graph @dynamic_slice_constant_row(%in: tensor<8x16xf32>, %j: index) -> (tensor<4x8xf32>) {
  %s = slice %in starts = [2, %j] limits = [6, 8] strides = [1, 1] : tensor<8x16xf32> -> tensor<4x8xf32>
  results %s : tensor<4x8xf32>
}
