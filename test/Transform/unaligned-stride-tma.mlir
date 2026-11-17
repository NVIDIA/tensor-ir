// RUN: tensor_ir-opt %s --layout-propagation-pipeline="tile-size=1024,4 reduction-tile-size=16" --split-input-file | FileCheck %s

// Regression test for silently wrong results: when a tile exceeds the TMA box
// limit (256), `tileiras` splits it into a 3D TMA load, misses the check of the
// inner row stride, and truncates a stride that is not a multiple of 16 bytes
// in the tensor map (96% wrong results for K = 19). TMA is forbidden for
// accesses whose coalesced strides are not 16-byte aligned; aligned strides
// keep TMA.

// The 19 * 4 = 76 byte row stride of the LHS is not a multiple of 16: no TMA.
// The RHS rows are 16 bytes: TMA stays allowed.
// CHECK-LABEL: entry @row_stride_76_bytes
// CHECK:       load_view_tko weak %{{.+}}[%{{.+}}, %{{.+}}] optimization_hints = <default = {allow_tma = false}> : partition_view<{{.*}}tensor_view<2048x19xf32, strides=[19,1]>>
// CHECK:       load_view_tko weak %{{.+}}[%{{.+}}, %{{.+}}] : partition_view<{{.*}}tensor_view<19x4xf32, strides=[4,1]>>
// CHECK-NOT:   allow_tma
nv_tensor_ir.graph @row_stride_76_bytes(
    %arg0: tensor<2048x19xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<alignment = 16>},
    %arg1: tensor<19x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<alignment = 16>})
    -> (tensor<2048x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<alignment = 16>}) {
  %0 = matmul(%arg0, %arg1) : (tensor<2048x19xf32>, tensor<19x4xf32>) -> tensor<2048x4xf32>
  results %0 : tensor<2048x4xf32>
}

// -----

// 18 * 4 = 72 bytes is also not a multiple of 16.
// CHECK-LABEL: entry @row_stride_72_bytes
// CHECK:       load_view_tko weak %{{.+}}[%{{.+}}, %{{.+}}] optimization_hints = <default = {allow_tma = false}> : partition_view<{{.*}}tensor_view<2048x18xf32, strides=[18,1]>>
nv_tensor_ir.graph @row_stride_72_bytes(
    %arg0: tensor<2048x18xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<alignment = 16>},
    %arg1: tensor<18x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<alignment = 16>})
    -> (tensor<2048x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<alignment = 16>}) {
  %0 = matmul(%arg0, %arg1) : (tensor<2048x18xf32>, tensor<18x4xf32>) -> tensor<2048x4xf32>
  results %0 : tensor<2048x4xf32>
}

// -----

// 20 * 4 = 80 bytes is a multiple of 16: the LHS keeps TMA.
// CHECK-LABEL: entry @row_stride_80_bytes
// CHECK:       load_view_tko weak %{{.+}}[%{{.+}}, %{{.+}}] : partition_view<{{.*}}tensor_view<2048x20xf32, strides=[20,1]>>
// CHECK-NOT:   allow_tma
nv_tensor_ir.graph @row_stride_80_bytes(
    %arg0: tensor<2048x20xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<alignment = 16>},
    %arg1: tensor<20x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<alignment = 16>})
    -> (tensor<2048x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<alignment = 16>}) {
  %0 = matmul(%arg0, %arg1) : (tensor<2048x20xf32>, tensor<20x4xf32>) -> tensor<2048x4xf32>
  results %0 : tensor<2048x4xf32>
}
