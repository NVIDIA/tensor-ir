// RUN: rm -rf %t-*
// RUN: tensor_ir-compiler %s --reproducer-dir=%t
// RUN: cat %t-*/tensor-to-cuda-tile.mlir | FileCheck %s
// RUN: tensor_ir-opt %t-*/tensor-to-cuda-tile.mlir --run-reproducer | FileCheck %s --check-prefix=REPLAY


module {
  // CHECK-LABEL: func
  nv_tensor_ir.graph @func(
    %a: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>},
    %b: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
  ) -> (tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
    %mul = mul %a, %b : tensor<8x8xf32>
    %size = dim %mul dimension = 0 : tensor<8x8xf32>
    // CHECK: mlir_reproducer
    // CHECK: pipeline
    // CHECK-SAME: tir-cuda-tile-to-binary
    results %mul : tensor<8x8xf32>
  }
}

// REPLAY: nv_tensor_ir.cuda_tile_compilation = #nv_tensor_ir.cuda_tile_compilation<binary = <data = dense_resource<
// REPLAY: kernels = [#nv_tensor_ir.kernel_metadata<
