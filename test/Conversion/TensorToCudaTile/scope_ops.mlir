// RUN: tensor_ir-opt -layout-propagation-pipeline -split-input-file %s | FileCheck %s

// This file tests ops that create high-level compiler scopes, like modules and graphs.

// CHECK-LABEL: module @moduloX
// CHECK: cuda_tile.module @{{.*}}
// CHECK: entry @test_module_name(
module @moduloX {
  nv_tensor_ir.graph @test_module_name() {
    results
  }
}

// -----

module {
// CHECK-LABEL: entry @test_module_no_name()
// CHECK: return
  nv_tensor_ir.graph @test_module_no_name() {
    results
  }
}

// -----

module {
// CHECK-LABEL: entry @test_static_inputs_outputs(
// CHECK: if
// CHECK: %[[FIRST:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: store_view_tko weak %[[FIRST]],
// CHECK: if
// CHECK: %[[SECOND:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: store_view_tko weak %[[SECOND]],
  nv_tensor_ir.graph @test_static_inputs_outputs(
    %a: tensor<8x16x32xf16>,
    %b: tensor<64x128xf32>) -> (
      tensor<8x16x32xf16>,
      tensor<64x128xf32>) {
      results %a, %b : tensor<8x16x32xf16>, tensor<64x128xf32>
  }
}

// -----

module {
// CHECK-LABEL: entry @test_dynamic_inputs_outputs(
// CHECK: if
// CHECK: %[[FIRST:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: store_view_tko weak %[[FIRST]],
// CHECK: if
// CHECK: %[[SECOND:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: store_view_tko weak %[[SECOND]],
  nv_tensor_ir.graph @test_dynamic_inputs_outputs(
    %a: tensor<?x?x?xf16> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, ?, 1]>},
    %b: tensor<?x?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, 1]>}) -> (
      tensor<?x?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, 1]>},
      tensor<?x?x?xf16> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, ?, 1]>}) {
      results %b, %a : tensor<?x?xf32>, tensor<?x?x?xf16>
  }
}

// With explicit stride attributes, only dynamic stride components are passed as args.
// stride (?,?,1) has 2 dynamic strides, stride (?,1) has 1 dynamic stride.
// Tensor A: ptr + 3 sizes + 2 strides = 6 args
// Tensor B: ptr + 2 sizes + 1 stride = 4 args
// Output 0: ptr + 2 sizes + 1 stride = 4 args
// Output 1: ptr + 3 sizes + 2 strides = 6 args
// Total: 20 args
