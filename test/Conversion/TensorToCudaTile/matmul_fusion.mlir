// RUN: tensor_ir-opt -layout-propagation-pipeline -split-input-file %s | FileCheck %s

module {
  nv_tensor_ir.graph @matmul_prologue_static(
    %a: tensor<128x64xf32>,
    %b: tensor<64x128xf32>) -> (
      tensor<128x128xf32>) {
    %neg_a = "nv_tensor_ir.neg"(%a) : (tensor<128x64xf32>) -> tensor<128x64xf32>
    %c = "nv_tensor_ir.matmul"(%neg_a, %b) : (tensor<128x64xf32>, tensor<64x128xf32>) -> tensor<128x128xf32>
    results %c : tensor<128x128xf32>
  }
}

// CHECK-LABEL: entry @matmul_prologue_static
//  CHECK-SAME: (%[[A_PTR:.+]]: tile<ptr<f32>>, %[[B_PTR:.+]]: tile<ptr<f32>>, %[[OUT_PTR:.+]]: tile<ptr<f32>>)
// CHECK: %[[A:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: %[[A_NEG:[^ ]+]] = negf %[[A]]
// CHECK: %[[B:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: %[[MMA:[^ ]+]] = mmaf %[[A_NEG]], %[[B]],
// CHECK: store_view_tko weak %[[MMA]],
//       CHECK:    return

// -----

module {
  nv_tensor_ir.graph @matmul_epilogue_static(
    %a: tensor<128x64xf32>,
    %b: tensor<64x128xf32>,
    %bias: tensor<128x128xf32>) -> (
      tensor<128x128xf32>) {
    %c = "nv_tensor_ir.matmul"(%a, %b) : (tensor<128x64xf32>, tensor<64x128xf32>) -> tensor<128x128xf32>
    %result = "nv_tensor_ir.mul"(%c, %bias) : (tensor<128x128xf32>, tensor<128x128xf32>) -> tensor<128x128xf32>
    results %result : tensor<128x128xf32>
  }
}

// CHECK-LABEL: entry @matmul_epilogue_static
//  CHECK-SAME: (%[[A_PTR:.+]]: tile<ptr<f32>>, %[[B_PTR:.+]]: tile<ptr<f32>>, %[[BIAS_PTR:.+]]: tile<ptr<f32>>, %[[OUT_PTR:.+]]: tile<ptr<f32>>)
// CHECK: %[[A:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: %[[B:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: %[[MMA:[^ ]+]] = mmaf %[[A]], %[[B]],
// CHECK: %[[BIAS:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: %[[FINAL:[^ ]+]] = mulf %[[MMA]], %[[BIAS]]
// CHECK: store_view_tko weak %[[FINAL]],
//       CHECK:    return

// -----

module {
  nv_tensor_ir.graph @matmul_prologue_epilogue_static(
    %a: tensor<128x64xf16>,
    %b: tensor<64x128xf16>,
    %bias: tensor<128x128xf16>) -> (
      tensor<128x128xf16>) {
    %a_f32 = "nv_tensor_ir.convert"(%a) : (tensor<128x64xf16>) -> tensor<128x64xf32>
    %b_f32 = "nv_tensor_ir.convert"(%b) : (tensor<64x128xf16>) -> tensor<64x128xf32>
    %c = "nv_tensor_ir.matmul"(%a_f32, %b_f32) : (tensor<128x64xf32>, tensor<64x128xf32>) -> tensor<128x128xf32>
    %c_f16 = "nv_tensor_ir.convert"(%c) : (tensor<128x128xf32>) -> tensor<128x128xf16>
    %result = "nv_tensor_ir.add"(%c_f16, %bias) : (tensor<128x128xf16>, tensor<128x128xf16>) -> tensor<128x128xf16>
    results %result : tensor<128x128xf16>
  }
}

// CHECK-LABEL: entry @matmul_prologue_epilogue_static
//  CHECK-SAME: (%[[A_PTR:.+]]: tile<ptr<f16>>, %[[B_PTR:.+]]: tile<ptr<f16>>, %[[BIAS_PTR:.+]]: tile<ptr<f16>>, %[[OUT_PTR:.+]]: tile<ptr<f16>>)
// CHECK: %[[A:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: %[[A_FLOAT:[^ ]+]] = ftof %[[A]]
// CHECK: %[[B:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: %[[B_FLOAT:[^ ]+]] = ftof %[[B]]
// CHECK: %[[MMA:[^ ]+]] = mmaf %[[A_FLOAT]], %[[B_FLOAT]],
// CHECK-DAG: %[[BIAS:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK-DAG: %[[CONVERTED:[^ ]+]] = ftof %[[MMA]]
// CHECK: %[[FINAL:[^ ]+]] = addf %[[CONVERTED]], %[[BIAS]]
// CHECK: store_view_tko weak %[[FINAL]],
//       CHECK:    return

// -----

module {
  nv_tensor_ir.graph @matmul_prologue_dynamic(
    %a: tensor<?x?xf32>,
    %b: tensor<?x?xf32>) -> (
      tensor<?x?xf32>) {
    %neg_a = "nv_tensor_ir.neg"(%a) : (tensor<?x?xf32>) -> tensor<?x?xf32>
    %c = "nv_tensor_ir.matmul"(%neg_a, %b) : (tensor<?x?xf32>, tensor<?x?xf32>) -> tensor<?x?xf32>
    results %c : tensor<?x?xf32>
  }
}

// CHECK-LABEL: entry @matmul_prologue_dynamic
//  CHECK-SAME: (%[[A_PTR:.+]]: tile<ptr<f32>>,{{.*}}%[[B_PTR:.+]]: tile<ptr<f32>>,{{.*}}%[[OUT_PTR:.+]]: tile<ptr<f32>>,{{.*}})
// CHECK: %[[LOOP:[^ ]+]] = for
// CHECK: %[[A:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: %[[A_NEG:[^ ]+]] = negf %[[A]]
// CHECK: %[[A_MASKED:[^ ]+]] = select {{.*}}, %[[A_NEG]],
// CHECK: %[[B:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: %[[MMA:[^ ]+]] = mmaf %[[A_MASKED]], %[[B]],
// CHECK: continue %[[MMA]]
// CHECK: store_view_tko weak %[[LOOP]],
//       CHECK:    return

// -----

module {
  nv_tensor_ir.graph @matmul_epilogue_dynamic(
    %a: tensor<?x?xf32>,
    %b: tensor<?x?xf32>,
    %bias: tensor<?x?xf32>) -> (
      tensor<?x?xf32>) {
    %c = "nv_tensor_ir.matmul"(%a, %b) : (tensor<?x?xf32>, tensor<?x?xf32>) -> tensor<?x?xf32>
    %result = "nv_tensor_ir.mul"(%c, %bias) : (tensor<?x?xf32>, tensor<?x?xf32>) -> tensor<?x?xf32>
    results %result : tensor<?x?xf32>
  }
}

// CHECK-LABEL: entry @matmul_epilogue_dynamic
//  CHECK-SAME: (%[[A_PTR:.+]]: tile<ptr<f32>>,{{.*}}%[[B_PTR:.+]]: tile<ptr<f32>>,{{.*}}%[[BIAS_PTR:.+]]: tile<ptr<f32>>,{{.*}}%[[OUT_PTR:.+]]: tile<ptr<f32>>,{{.*}})
// CHECK: %[[LOOP:[^ ]+]] = for
// CHECK: %[[A:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: %[[B:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: %[[MMA:[^ ]+]] = mmaf %[[A]], %[[B]],
// CHECK: continue %[[MMA]]
// CHECK: %[[BIAS:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: %[[FINAL:[^ ]+]] = mulf %[[LOOP]], %[[BIAS]]
// CHECK: store_view_tko weak %[[FINAL]],
//       CHECK:    return

// -----

module {
  nv_tensor_ir.graph @matmul_prologue_epilogue_dynamic(
    %a: tensor<?x?xf16>,
    %b: tensor<?x?xf16>,
    %bias: tensor<?x?xf16>) -> (
      tensor<?x?xf16>) {
    %a_f32 = "nv_tensor_ir.convert"(%a) : (tensor<?x?xf16>) -> tensor<?x?xf32>
    %b_f32 = "nv_tensor_ir.convert"(%b) : (tensor<?x?xf16>) -> tensor<?x?xf32>
    %c = "nv_tensor_ir.matmul"(%a_f32, %b_f32) : (tensor<?x?xf32>, tensor<?x?xf32>) -> tensor<?x?xf32>
    %c_f16 = "nv_tensor_ir.convert"(%c) : (tensor<?x?xf32>) -> tensor<?x?xf16>
    %result = "nv_tensor_ir.add"(%c_f16, %bias) : (tensor<?x?xf16>, tensor<?x?xf16>) -> tensor<?x?xf16>
    results %result : tensor<?x?xf16>
  }
}

// CHECK-LABEL: entry @matmul_prologue_epilogue_dynamic
//  CHECK-SAME: (%[[A_PTR:.+]]: tile<ptr<f16>>,{{.*}}%[[B_PTR:.+]]: tile<ptr<f16>>,{{.*}}%[[BIAS_PTR:.+]]: tile<ptr<f16>>,{{.*}}%[[OUT_PTR:.+]]: tile<ptr<f16>>,{{.*}})
// CHECK: %[[LOOP:[^ ]+]] = for
// CHECK: %[[A:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: %[[A_FLOAT:[^ ]+]] = ftof %[[A]]
// CHECK: %[[B:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: %[[B_FLOAT:[^ ]+]] = ftof %[[B]]
// CHECK: %[[MMA:[^ ]+]] = mmaf %[[A_FLOAT]], %[[B_FLOAT]],
// CHECK: continue %[[MMA]]
// CHECK-DAG: %[[BIAS:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK-DAG: %[[CONVERTED:[^ ]+]] = ftof %[[LOOP]]
// CHECK: %[[FINAL:[^ ]+]] = addf %[[CONVERTED]], %[[BIAS]]
// CHECK: store_view_tko weak %[[FINAL]],
//       CHECK:    return
