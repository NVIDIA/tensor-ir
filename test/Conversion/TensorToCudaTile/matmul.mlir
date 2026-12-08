// RUN: tensor_ir-opt -layout-propagation-pipeline -split-input-file %s | FileCheck %s


// CHECK-LABEL: @matmul_tf32_static
// CHECK: mmaf %{{.*}}, %{{.*}}, %{{.*}} : tile<{{.*}}xtf32>, tile<{{.*}}xtf32>, tile<{{.*}}xf32>
nv_tensor_ir.graph @matmul_tf32_static(
  %a: tensor<128x64xf32>,
  %b: tensor<64x128xf32>) -> (
    tensor<128x128xf32>) {
  %c = matmul(%a, %b) input_precision = <tf32> : (tensor<128x64xf32>, tensor<64x128xf32>) -> tensor<128x128xf32>
  results %c : tensor<128x128xf32>
}

// -----

// CHECK-LABEL: entry @matmul_f32_static
//  CHECK-SAME: (%[[A_PTR:.+]]: tile<ptr<f32>>, %[[B_PTR:.+]]: tile<ptr<f32>>, %[[OUT_PTR:.+]]: tile<ptr<f32>>)
// CHECK: %[[A:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: %[[B:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: %[[MMA:[^ ]+]] = mmaf %[[A]], %[[B]],
// CHECK: store_view_tko weak %[[MMA]],
//       CHECK:    return
module {
  nv_tensor_ir.graph @matmul_f32_static(
    %a: tensor<128x64xf32>,
    %b: tensor<64x128xf32>) -> (
      tensor<128x128xf32>) {
    %c = matmul(%a, %b) : (tensor<128x64xf32>, tensor<64x128xf32>) -> tensor<128x128xf32>
    results %c : tensor<128x128xf32>
  }
}

// -----

// CHECK-LABEL: entry @matmul_f16_static
//  CHECK-SAME: (%[[A_PTR:.+]]: tile<ptr<f16>>, %[[B_PTR:.+]]: tile<ptr<f16>>, %[[OUT_PTR:.+]]: tile<ptr<f16>>)
// CHECK: %[[A:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: %[[B:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: %[[MMA:[^ ]+]] = mmaf %[[A]], %[[B]],
// CHECK: store_view_tko weak %[[MMA]],
//       CHECK:    return
module {
  nv_tensor_ir.graph @matmul_f16_static(
    %a: tensor<128x64xf16>,
    %b: tensor<64x128xf16>) -> (
      tensor<128x128xf16>) {
    %c = matmul(%a, %b) : (tensor<128x64xf16>, tensor<64x128xf16>) -> tensor<128x128xf16>
    results %c : tensor<128x128xf16>
  }
}

// -----

// CHECK-LABEL: entry @matmul_f32_dynamic
//  CHECK-SAME: (%[[A_PTR:.+]]: tile<ptr<f32>>,{{.*}}%[[B_PTR:.+]]: tile<ptr<f32>>,{{.*}}%[[OUT_PTR:.+]]: tile<ptr<f32>>,{{.*}})
// CHECK: %[[LOOP:[^ ]+]] = for
// CHECK: %[[A:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: %[[B:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: %[[MMA:[^ ]+]] = mmaf %[[A]], %[[B]],
// CHECK: continue %[[MMA]]
// CHECK: store_view_tko weak %[[LOOP]],
//       CHECK:    return
module {
  nv_tensor_ir.graph @matmul_f32_dynamic(
    %a: tensor<?x?xf32>,
    %b: tensor<?x?xf32>) -> (
      tensor<?x?xf32>) {
    %c = matmul(%a, %b) : (tensor<?x?xf32>, tensor<?x?xf32>) -> tensor<?x?xf32>
    results %c : tensor<?x?xf32>
  }
}

// -----

// CHECK-LABEL: entry @matmul_f16_dynamic
//  CHECK-SAME: (%[[A_PTR:.+]]: tile<ptr<f16>>,{{.*}}%[[B_PTR:.+]]: tile<ptr<f16>>,{{.*}}%[[OUT_PTR:.+]]: tile<ptr<f16>>,{{.*}})
// CHECK: %[[LOOP:[^ ]+]] = for
// CHECK: %[[A:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: %[[B:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: %[[MMA:[^ ]+]] = mmaf %[[A]], %[[B]],
// CHECK: continue %[[MMA]]
// CHECK: store_view_tko weak %[[LOOP]],
//       CHECK:    return
module {
  nv_tensor_ir.graph @matmul_f16_dynamic(
    %a: tensor<?x?xf16>,
    %b: tensor<?x?xf16>) -> (
      tensor<?x?xf16>) {
    %c = matmul(%a, %b) : (tensor<?x?xf16>, tensor<?x?xf16>) -> tensor<?x?xf16>
    results %c : tensor<?x?xf16>
  }
}

