// RUN: tensor_ir-opt %s --split-input-file --mlir-print-local-scope \
// RUN:   --convert-tensor-to-linalg \
// RUN:   | FileCheck %s --implicit-check-not=nv_tensor_ir.
// RUN: tensor_ir-opt %s --split-input-file \
// RUN:   --convert-tensor-to-linalg --convert-tensor-to-linalg \
// RUN:   | tensor_ir-opt --split-input-file --mlir-print-local-scope \
// RUN:   | FileCheck %s --implicit-check-not=nv_tensor_ir.

// CHECK-LABEL: func.func @matmul(
nv_tensor_ir.graph @matmul(
    %a: tensor<2x5xf16>, %b: tensor<5x7xf16>) -> tensor<2x7xf32> {
  %result = contraction(%a, %b) maps (m, n, k) -> (m, k), (k, n), (m, n) {test.annotation = "discardable"} : (tensor<2x5xf16>, tensor<5x7xf16>) -> tensor<2x7xf32>
  results %result : tensor<2x7xf32>
}
// CHECK: linalg.generic
// CHECK-SAME: indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>]
// CHECK-SAME: iterator_types = ["parallel", "parallel", "reduction"]
// CHECK: %[[A:.*]] = arith.extf %{{.*}} : f16 to f32
// CHECK: %[[B:.*]] = arith.extf %{{.*}} : f16 to f32
// CHECK: %[[P:.*]] = arith.mulf %[[A]], %[[B]] : f32
// CHECK: %[[S:.*]] = arith.addf %[[ACC:.*]], %[[P]] : f32
// CHECK: linalg.yield %[[S]] : f32

// -----

// CHECK-LABEL: func.func @permuted_products_and_contractions(
nv_tensor_ir.graph @permuted_products_and_contractions(
    %a: tensor<5x2x7x3xf16>, %b: tensor<11x5x13x7xf16>,
    %acc: tensor<3x2x13x11xf32>) -> tensor<3x2x13x11xf32> {
  %result = contraction(%a, %b) accum(%acc : tensor<3x2x13x11xf32>) maps (d0, d1, d2, d3, d4, d5) -> (d5, d1, d4, d0), (d3, d5, d2, d4), (d0, d1, d2, d3) : (tensor<5x2x7x3xf16>, tensor<11x5x13x7xf16>) -> tensor<3x2x13x11xf32>
  results %result : tensor<3x2x13x11xf32>
}
// CHECK-SAME: %[[A:.*]]: tensor<5x2x7x3xf16>, %[[B:.*]]: tensor<11x5x13x7xf16>, %[[INIT:.*]]: tensor<3x2x13x11xf32>
// CHECK-NOT: linalg.fill
// CHECK: linalg.generic
// CHECK-SAME: indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d5, d1, d4, d0)>, affine_map<(d0, d1, d2, d3, d4, d5) -> (d3, d5, d2, d4)>, affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3)>]
// CHECK-SAME: iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction", "reduction"]
// CHECK-SAME: outs(%[[INIT]] : tensor<3x2x13x11xf32>)
// CHECK: arith.extf
// CHECK: arith.extf
// CHECK: arith.mulf
// CHECK: arith.addf
// CHECK: linalg.yield

// -----

// CHECK-LABEL: func.func @unequal_ranks(
nv_tensor_ir.graph @unequal_ranks(
    %a: tensor<2x3x5x7xf32>, %b: tensor<5x7x11xf32>) -> tensor<2x3x11xf32> {
  %result = contraction(%a, %b) maps (d0, d1, d2, d3, d4) -> (d0, d1, d3, d4), (d3, d4, d2), (d0, d1, d2) : (tensor<2x3x5x7xf32>, tensor<5x7x11xf32>) -> tensor<2x3x11xf32>
  results %result : tensor<2x3x11xf32>
}
// CHECK: linalg.generic
// CHECK-SAME: indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d3, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d3, d4, d2)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2)>]
// CHECK-SAME: iterator_types = ["parallel", "parallel", "parallel", "reduction", "reduction"]
// CHECK: arith.mulf
// CHECK: arith.addf
// CHECK: linalg.yield

// -----

// CHECK-LABEL: func.func @permuted_batches(
nv_tensor_ir.graph @permuted_batches(
    %a: tensor<3x7x5x2xf32>, %b: tensor<7x11x2x5xf32>) -> tensor<2x7x3x11xf32> {
  %result = contraction(%a, %b) maps (d0, d1, d2, d3, d4) -> (d2, d1, d4, d0), (d1, d3, d0, d4), (d0, d1, d2, d3) : (tensor<3x7x5x2xf32>, tensor<7x11x2x5xf32>) -> tensor<2x7x3x11xf32>
  results %result : tensor<2x7x3x11xf32>
}
// CHECK: linalg.generic
// CHECK-SAME: indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d2, d1, d4, d0)>, affine_map<(d0, d1, d2, d3, d4) -> (d1, d3, d0, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>]
// CHECK-SAME: iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]
// CHECK: arith.mulf
// CHECK: arith.addf
// CHECK: linalg.yield

// -----

// CHECK-LABEL: func.func @permuted_domain(
nv_tensor_ir.graph @permuted_domain(
    %a: tensor<5x2xf32>, %b: tensor<7x5xf32>) -> tensor<2x7xf32> {
  %result = contraction(%a, %b) maps (d0, d1, d2) -> (d0, d2), (d1, d0), (d2, d1) : (tensor<5x2xf32>, tensor<7x5xf32>) -> tensor<2x7xf32>
  results %result : tensor<2x7xf32>
}
// CHECK: linalg.generic
// CHECK-SAME: indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d0)>, affine_map<(d0, d1, d2) -> (d2, d1)>]
// CHECK-SAME: iterator_types = ["reduction", "parallel", "parallel"]
// CHECK: arith.mulf
// CHECK: arith.addf
// CHECK: linalg.yield

// -----

// CHECK-LABEL: func.func @dynamic(
nv_tensor_ir.graph @dynamic(
    %a: tensor<?x?x?x5x?xf32>, %b: tensor<2x?x5x7x11xf32>) -> tensor<2x?x?x11xf32> {
  %result = contraction(%a, %b) maps (d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d4, d5), (d0, d1, d4, d5, d3), (d0, d1, d2, d3) : (tensor<?x?x?x5x?xf32>, tensor<2x?x5x7x11xf32>) -> tensor<2x?x?x11xf32>
  results %result : tensor<2x?x?x11xf32>
}
// CHECK: tensor.dim
// CHECK: tensor.empty
// CHECK-NOT: tensor.generate
// CHECK-NOT: arith.select
// CHECK: linalg.generic
// CHECK-SAME: indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d4, d5)>, affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d4, d5, d3)>, affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3)>]
// CHECK-SAME: iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction", "reduction"]
// CHECK: linalg.yield

// -----

// CHECK-LABEL: func.func @dot(
nv_tensor_ir.graph @dot(
    %a: tensor<5x7xf32>, %b: tensor<7x5xf32>) -> tensor<f32> {
  %result = contraction(%a, %b) maps (d0, d1) -> (d1, d0), (d0, d1), () : (tensor<5x7xf32>, tensor<7x5xf32>) -> tensor<f32>
  results %result : tensor<f32>
}
// CHECK: linalg.generic
// CHECK-SAME: indexing_maps = [affine_map<(d0, d1) -> (d1, d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> ()>]
// CHECK-SAME: iterator_types = ["reduction", "reduction"]
// CHECK: arith.mulf
// CHECK: arith.addf
// CHECK: linalg.yield

// -----

// CHECK-LABEL: func.func @outer(
nv_tensor_ir.graph @outer(
    %a: tensor<2x3xf32>, %b: tensor<5x7xf32>) -> tensor<3x2x7x5xf32> {
  %result = contraction(%a, %b) maps (d0, d1, d2, d3) -> (d1, d0), (d3, d2), (d0, d1, d2, d3) : (tensor<2x3xf32>, tensor<5x7xf32>) -> tensor<3x2x7x5xf32>
  results %result : tensor<3x2x7x5xf32>
}
// CHECK: linalg.generic
// CHECK-SAME: indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d1, d0)>, affine_map<(d0, d1, d2, d3) -> (d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>]
// CHECK-SAME: iterator_types = ["parallel", "parallel", "parallel", "parallel"]
// CHECK: arith.mulf
// CHECK: arith.addf
// CHECK: linalg.yield

// -----

// CHECK-LABEL: func.func @zero_extent(
nv_tensor_ir.graph @zero_extent(
    %a: tensor<2x0x7xf32>, %b: tensor<0x7x3xf32>) -> tensor<2x3xf32> {
  %result = contraction(%a, %b) maps (d0, d1, d2, d3) -> (d0, d2, d3), (d2, d3, d1), (d0, d1) : (tensor<2x0x7xf32>, tensor<0x7x3xf32>) -> tensor<2x3xf32>
  results %result : tensor<2x3xf32>
}
// CHECK: linalg.generic
// CHECK-SAME: indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d2, d3, d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1)>]
// CHECK-SAME: iterator_types = ["parallel", "parallel", "reduction", "reduction"]
// CHECK: arith.mulf
// CHECK: arith.addf
// CHECK: linalg.yield

// -----

// CHECK-LABEL: func.func @scalar(
nv_tensor_ir.graph @scalar(
    %a: tensor<f32>, %b: tensor<f32>) -> tensor<f32> {
  %result = contraction(%a, %b) maps () -> (), (), () : (tensor<f32>, tensor<f32>) -> tensor<f32>
  results %result : tensor<f32>
}
// CHECK: linalg.generic
// CHECK-SAME: indexing_maps = [affine_map<() -> ()>, affine_map<() -> ()>, affine_map<() -> ()>]
// CHECK-SAME: iterator_types = []
// CHECK: arith.mulf
// CHECK: arith.addf
// CHECK: linalg.yield

// -----

// Both named matmul forms promote f16 operands before multiplying.
// CHECK-LABEL: func.func @mixed_precision_matmul(
nv_tensor_ir.graph @mixed_precision_matmul(%a: tensor<1x2xf16>, %b: tensor<2x1xf16>) -> tensor<1x1xf32> {
  %r = matmul(%a, %b) : (tensor<1x2xf16>, tensor<2x1xf16>) -> tensor<1x1xf32>
  results %r : tensor<1x1xf32>
}
// CHECK: linalg.matmul
// CHECK-SAME: ins(%{{.*}}, %{{.*}} : tensor<1x2xf16>, tensor<2x1xf16>)
// CHECK-SAME: outs(%{{.*}} : tensor<1x1xf32>)

// -----

// CHECK-LABEL: func.func @mixed_precision_batch_matmul(
nv_tensor_ir.graph @mixed_precision_batch_matmul(%a: tensor<1x1x2xf16>, %b: tensor<1x2x1xf16>) -> tensor<1x1x1xf32> {
  %r = matmul(%a, %b) : (tensor<1x1x2xf16>, tensor<1x2x1xf16>) -> tensor<1x1x1xf32>
  results %r : tensor<1x1x1xf32>
}
// CHECK: linalg.batch_matmul
// CHECK-SAME: ins(%{{.*}}, %{{.*}} : tensor<1x1x2xf16>, tensor<1x2x1xf16>)
// CHECK-SAME: outs(%{{.*}} : tensor<1x1x1xf32>)

// -----

// CHECK-LABEL: func.func @matmul_rank4(
nv_tensor_ir.graph @matmul_rank4(%a: tensor<2x3x4x5xf32>, %b: tensor<2x3x5x6xf32>) -> tensor<2x3x4x6xf32> {
  %r = matmul(%a, %b) : (tensor<2x3x4x5xf32>, tensor<2x3x5x6xf32>) -> tensor<2x3x4x6xf32>
  results %r : tensor<2x3x4x6xf32>
}
// CHECK: linalg.generic
// CHECK-SAME: indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3)>]
// CHECK-SAME: iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction"]
// CHECK: arith.mulf
// CHECK: arith.addf
// CHECK: linalg.yield

// -----

// CHECK-LABEL: func.func @matmul_rank5_dynamic(
nv_tensor_ir.graph @matmul_rank5_dynamic(%a: tensor<?x2x3x4x5xf16>, %b: tensor<?x2x3x5x6xf16>) -> tensor<?x2x3x4x6xf32> {
  %r = matmul(%a, %b) : (tensor<?x2x3x4x5xf16>, tensor<?x2x3x5x6xf16>) -> tensor<?x2x3x4x6xf32>
  results %r : tensor<?x2x3x4x6xf32>
}
// CHECK: linalg.generic
// CHECK: arith.extf
// CHECK: arith.extf
// CHECK: arith.mulf
// CHECK: arith.addf
// CHECK: linalg.yield

// -----

// CHECK-LABEL: func.func @contraction_refined_unit(
// CHECK-NOT: tensor.generate
// CHECK-NOT: arith.select
// CHECK: linalg.generic
// CHECK: return
nv_tensor_ir.graph @contraction_refined_unit(%a: tensor<?x3x5xf32>, %b: tensor<1x5x7xf32>) -> tensor<1x3x7xf32> {
  %result = contraction(%a, %b) maps (b, m, n, k) -> (b, m, k), (b, k, n), (b, m, n) : (tensor<?x3x5xf32>, tensor<1x5x7xf32>) -> tensor<1x3x7xf32>
  results %result : tensor<1x3x7xf32>
}

// -----

// CHECK-LABEL: func.func @contraction_refined_zero(
// CHECK-NOT: tensor.generate
// CHECK-NOT: arith.select
// CHECK: linalg.generic
// CHECK: return
nv_tensor_ir.graph @contraction_refined_zero(%a: tensor<0x3x5xf32>, %b: tensor<?x5x7xf32>) -> tensor<0x3x7xf32> {
  %result = contraction(%a, %b) maps (b, m, n, k) -> (b, m, k), (b, k, n), (b, m, n) : (tensor<0x3x5xf32>, tensor<?x5x7xf32>) -> tensor<0x3x7xf32>
  results %result : tensor<0x3x7xf32>
}

// -----

// CHECK-LABEL: func.func @contraction_explicit_batch_broadcast(
// CHECK: linalg.broadcast
// CHECK: linalg.generic
// CHECK: return
nv_tensor_ir.graph @contraction_explicit_batch_broadcast(%a: tensor<1x3x5xf32>, %b: tensor<4x5x7xf32>) -> tensor<4x3x7xf32> {
  %expanded = broadcast %a : tensor<1x3x5xf32> -> tensor<4x3x5xf32>
  %result = contraction(%expanded, %b) maps (b, m, n, k) -> (b, m, k), (b, k, n), (b, m, n) : (tensor<4x3x5xf32>, tensor<4x5x7xf32>) -> tensor<4x3x7xf32>
  results %result : tensor<4x3x7xf32>
}

// -----

// TF32 matmul rounds f32 operands to tf32 precision before multiplication.
// CHECK-LABEL: func.func @matmul_tf32(
// CHECK-SAME: %[[A:.*]]: tensor<2x4xf32>, %[[B:.*]]: tensor<4x3xf32>
// CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<2x3xf32>
// CHECK: %[[ZERO:.*]] = arith.constant 0.000000e+00 : f32
// CHECK: %[[INIT:.*]] = linalg.fill ins(%[[ZERO]] : f32) outs(%[[EMPTY]] : tensor<2x3xf32>) -> tensor<2x3xf32>
// CHECK-NOT: linalg.matmul
// CHECK: %[[RES:.*]] = linalg.generic
// CHECK-SAME: ins(%[[A]], %[[B]] : tensor<2x4xf32>, tensor<4x3xf32>)
// CHECK-SAME: outs(%[[INIT]] : tensor<2x3xf32>)
// CHECK: ^bb0(%[[LHS:.*]]: f32, %[[RHS:.*]]: f32, %[[ACC:.*]]: f32):
// CHECK: %[[LHS_NAN:.*]] = arith.cmpf une, %[[LHS]], %[[LHS]] : f32
// CHECK: %[[LHS_BITS:.*]] = arith.bitcast %[[LHS]] : f32 to i32
// CHECK: %[[LHS_C13:.*]] = arith.constant 13 : i32
// CHECK: %[[LHS_C1:.*]] = arith.constant 1 : i32
// CHECK: %[[LHS_BIAS_C:.*]] = arith.constant 4095 : i32
// CHECK: %[[LHS_MASK_C:.*]] = arith.constant -8192 : i32
// CHECK: %[[LHS_QNAN:.*]] = arith.constant 2143289344 : i32
// CHECK: %[[LHS_SHR:.*]] = arith.shrui %[[LHS_BITS]], %[[LHS_C13]] : i32
// CHECK: %[[LHS_LSB:.*]] = arith.andi %[[LHS_SHR]], %[[LHS_C1]] : i32
// CHECK: %[[LHS_BIAS:.*]] = arith.addi %[[LHS_LSB]], %[[LHS_BIAS_C]] : i32
// CHECK: %[[LHS_BIASED:.*]] = arith.addi %[[LHS_BITS]], %[[LHS_BIAS]] : i32
// CHECK: %[[LHS_MASKED:.*]] = arith.andi %[[LHS_BIASED]], %[[LHS_MASK_C]] : i32
// CHECK: %[[LHS_SEL:.*]] = arith.select %[[LHS_NAN]], %[[LHS_QNAN]], %[[LHS_MASKED]] : i32
// CHECK: %[[LHS_ROUNDED:.*]] = arith.bitcast %[[LHS_SEL]] : i32 to f32
// CHECK: %[[RHS_NAN:.*]] = arith.cmpf une, %[[RHS]], %[[RHS]] : f32
// CHECK: %[[RHS_BITS:.*]] = arith.bitcast %[[RHS]] : f32 to i32
// CHECK: %[[RHS_C13:.*]] = arith.constant 13 : i32
// CHECK: %[[RHS_C1:.*]] = arith.constant 1 : i32
// CHECK: %[[RHS_BIAS_C:.*]] = arith.constant 4095 : i32
// CHECK: %[[RHS_MASK_C:.*]] = arith.constant -8192 : i32
// CHECK: %[[RHS_QNAN:.*]] = arith.constant 2143289344 : i32
// CHECK: %[[RHS_SHR:.*]] = arith.shrui %[[RHS_BITS]], %[[RHS_C13]] : i32
// CHECK: %[[RHS_LSB:.*]] = arith.andi %[[RHS_SHR]], %[[RHS_C1]] : i32
// CHECK: %[[RHS_BIAS:.*]] = arith.addi %[[RHS_LSB]], %[[RHS_BIAS_C]] : i32
// CHECK: %[[RHS_BIASED:.*]] = arith.addi %[[RHS_BITS]], %[[RHS_BIAS]] : i32
// CHECK: %[[RHS_MASKED:.*]] = arith.andi %[[RHS_BIASED]], %[[RHS_MASK_C]] : i32
// CHECK: %[[RHS_SEL:.*]] = arith.select %[[RHS_NAN]], %[[RHS_QNAN]], %[[RHS_MASKED]] : i32
// CHECK: %[[RHS_ROUNDED:.*]] = arith.bitcast %[[RHS_SEL]] : i32 to f32
// CHECK: %[[PROD:.*]] = arith.mulf %[[LHS_ROUNDED]], %[[RHS_ROUNDED]] : f32
// CHECK: %[[SUM:.*]] = arith.addf %[[ACC]], %[[PROD]] : f32
// CHECK: linalg.yield %[[SUM]] : f32
// CHECK: return %[[RES]] : tensor<2x3xf32>
nv_tensor_ir.graph @matmul_tf32(%a: tensor<2x4xf32>, %b: tensor<4x3xf32>) -> tensor<2x3xf32> {
  %r = matmul(%a, %b) input_precision = <tf32> : (tensor<2x4xf32>, tensor<4x3xf32>) -> tensor<2x3xf32>
  results %r : tensor<2x3xf32>
}

// -----

// CHECK-LABEL: func.func @contraction_tf32(
// CHECK-SAME: %[[A:.*]]: tensor<2x4xf32>, %[[B:.*]]: tensor<4x3xf32>
// CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<2x3xf32>
// CHECK: %[[ZERO:.*]] = arith.constant 0.000000e+00 : f32
// CHECK: %[[INIT:.*]] = linalg.fill ins(%[[ZERO]] : f32) outs(%[[EMPTY]] : tensor<2x3xf32>) -> tensor<2x3xf32>
// CHECK: %[[RES:.*]] = linalg.generic
// CHECK-SAME: ins(%[[A]], %[[B]] : tensor<2x4xf32>, tensor<4x3xf32>)
// CHECK-SAME: outs(%[[INIT]] : tensor<2x3xf32>)
// CHECK: ^bb0(%[[LHS:.*]]: f32, %[[RHS:.*]]: f32, %[[ACC:.*]]: f32):
// CHECK: %[[LHS_NAN:.*]] = arith.cmpf une, %[[LHS]], %[[LHS]] : f32
// CHECK: %[[LHS_BITS:.*]] = arith.bitcast %[[LHS]] : f32 to i32
// CHECK: %[[LHS_C13:.*]] = arith.constant 13 : i32
// CHECK: %[[LHS_C1:.*]] = arith.constant 1 : i32
// CHECK: %[[LHS_BIAS_C:.*]] = arith.constant 4095 : i32
// CHECK: %[[LHS_MASK_C:.*]] = arith.constant -8192 : i32
// CHECK: %[[LHS_QNAN:.*]] = arith.constant 2143289344 : i32
// CHECK: %[[LHS_SHR:.*]] = arith.shrui %[[LHS_BITS]], %[[LHS_C13]] : i32
// CHECK: %[[LHS_LSB:.*]] = arith.andi %[[LHS_SHR]], %[[LHS_C1]] : i32
// CHECK: %[[LHS_BIAS:.*]] = arith.addi %[[LHS_LSB]], %[[LHS_BIAS_C]] : i32
// CHECK: %[[LHS_BIASED:.*]] = arith.addi %[[LHS_BITS]], %[[LHS_BIAS]] : i32
// CHECK: %[[LHS_MASKED:.*]] = arith.andi %[[LHS_BIASED]], %[[LHS_MASK_C]] : i32
// CHECK: %[[LHS_SEL:.*]] = arith.select %[[LHS_NAN]], %[[LHS_QNAN]], %[[LHS_MASKED]] : i32
// CHECK: %[[LHS_ROUNDED:.*]] = arith.bitcast %[[LHS_SEL]] : i32 to f32
// CHECK: %[[RHS_NAN:.*]] = arith.cmpf une, %[[RHS]], %[[RHS]] : f32
// CHECK: %[[RHS_BITS:.*]] = arith.bitcast %[[RHS]] : f32 to i32
// CHECK: %[[RHS_C13:.*]] = arith.constant 13 : i32
// CHECK: %[[RHS_C1:.*]] = arith.constant 1 : i32
// CHECK: %[[RHS_BIAS_C:.*]] = arith.constant 4095 : i32
// CHECK: %[[RHS_MASK_C:.*]] = arith.constant -8192 : i32
// CHECK: %[[RHS_QNAN:.*]] = arith.constant 2143289344 : i32
// CHECK: %[[RHS_SHR:.*]] = arith.shrui %[[RHS_BITS]], %[[RHS_C13]] : i32
// CHECK: %[[RHS_LSB:.*]] = arith.andi %[[RHS_SHR]], %[[RHS_C1]] : i32
// CHECK: %[[RHS_BIAS:.*]] = arith.addi %[[RHS_LSB]], %[[RHS_BIAS_C]] : i32
// CHECK: %[[RHS_BIASED:.*]] = arith.addi %[[RHS_BITS]], %[[RHS_BIAS]] : i32
// CHECK: %[[RHS_MASKED:.*]] = arith.andi %[[RHS_BIASED]], %[[RHS_MASK_C]] : i32
// CHECK: %[[RHS_SEL:.*]] = arith.select %[[RHS_NAN]], %[[RHS_QNAN]], %[[RHS_MASKED]] : i32
// CHECK: %[[RHS_ROUNDED:.*]] = arith.bitcast %[[RHS_SEL]] : i32 to f32
// CHECK: %[[PROD:.*]] = arith.mulf %[[LHS_ROUNDED]], %[[RHS_ROUNDED]] : f32
// CHECK: %[[SUM:.*]] = arith.addf %[[ACC]], %[[PROD]] : f32
// CHECK: linalg.yield %[[SUM]] : f32
// CHECK: return %[[RES]] : tensor<2x3xf32>
nv_tensor_ir.graph @contraction_tf32(%a: tensor<2x4xf32>, %b: tensor<4x3xf32>) -> tensor<2x3xf32> {
  %r = contraction(%a, %b) maps (m, n, k) -> (m, k), (k, n), (m, n) <input_precision = tf32> : (tensor<2x4xf32>, tensor<4x3xf32>) -> tensor<2x3xf32>
  results %r : tensor<2x3xf32>
}
