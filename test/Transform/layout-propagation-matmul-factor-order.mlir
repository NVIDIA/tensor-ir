// RUN: tensor_ir-opt %s --split-input-file --materialize-default-strides \
// RUN:   --tir-bufferize --test-layout-normalization -o /dev/null | FileCheck %s --check-prefix=NORM
// RUN: tensor_ir-opt %s --split-input-file \
// RUN:   --pass-pipeline='builtin.module(nv_tensor_ir.graph(materialize-default-strides),tir-bufferize,func.func(tir-normalize,tile-selection,tir-form-grid))' \
// RUN:   | FileCheck %s --check-prefix=GRID

// The unpermuted control keeps the physical batch factors (2,3) and both
// padded input strides. No layout change is needed for this case.
// NORM-LABEL: layout normalization for @batch_factor_order
//       NORM: root = domain_source<loops = [p0 = 2, p1 = 3, p2 = 2, p3 = 2, r4 = 4], result = (p0, p1, p2, p3), tensor_source<arg0, 0, "(2,3,2,4):(96,16,4,1)">[p0, p1, p2, r4], tensor_source<arg1, 0, "(2,3,4,2):(96,16,2,1)">[p0, p1, r4, p3]>
// GRID-LABEL: func.func @batch_factor_order_dispatch
//       GRID: scf.forall (%[[CTA:.*]]) in (6)
//       GRID: %[[B1:.*]] = arith.remui %[[CTA]],
//       GRID: %[[B0:.*]] = arith.divui %[[CTA]],
//       GRID: %[[LHS:.*]] = nv_tensor_ir.load {{.*}} tile_indices [%[[B0]], %[[B1]], 0, 0]
//  GRID-SAME: memref<2x3x2x4x{{.*}}, strided<[96, 16, 4, 1]
//       GRID: %[[A:.*]] = nv_tensor_ir.reshape %[[LHS]]
//       GRID: %[[RHS:.*]] = nv_tensor_ir.load {{.*}} tile_indices [%[[B0]], %[[B1]], 0, 0]
//  GRID-SAME: memref<2x3x4x2x{{.*}}, strided<[96, 16, 2, 1]
//       GRID: %[[B:.*]] = nv_tensor_ir.reshape %[[RHS]]
//       GRID: %[[PRODUCT:.*]] = nv_tensor_ir.matmul(%[[A]], %[[B]])
//       GRID: %[[OUT:.*]] = nv_tensor_ir.reshape %[[PRODUCT]]
//       GRID: nv_tensor_ir.store %[[OUT]], {{.*}} tile_indices [%[[B0]], %[[B1]], 0, 0]
nv_tensor_ir.graph @batch_factor_order(
    %lhs: tensor<2x3x2x4xbf16> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [96, 16, 4, 1]>},
    %rhs: tensor<2x3x4x2xbf16> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [96, 16, 2, 1]>})
    -> tensor<2x3x2x2xf32> attributes {tile_size = array<i32: 1, 1, 2, 2>} {
  %product = matmul(%lhs, %rhs) : (tensor<2x3x2x4xbf16>, tensor<2x3x4x2xbf16>) -> tensor<2x3x2x2xf32>
  results %product : tensor<2x3x2x2xf32>
}

// -----

// Reduction moves one batch factor to the end of the output view. It must
// not reshape the inputs from physical batch order (2,3) into view order
// (3,2). The non-divisible extents distinguish the two batch-factor orders.
// NORM-LABEL: layout normalization for @permuted_batch_reduction
//       NORM: root = domain_source<loops = [p0 = 3, p1 = 2, p2 = 2, r3 = 2], result = (p0, p1, p2), domain_source<loops = [p0 = 3, p1 = 2, p2 = 2, p3 = 2, r4 = 4], result = (p0, p1, p2, p3), tensor_source<arg0, 0, "(2,3,2,4):(96,16,4,1)">[p3, p0, p1, r4], tensor_source<arg1, 0, "(2,3,4,2):(96,16,2,1)">[p3, p0, r4, p2]>[p0, p1, p2, r3]>
// GRID-LABEL: func.func @permuted_batch_reduction_dispatch
//       GRID: scf.forall (%[[BATCH:.*]]) in (3)
//       GRID: %[[LHS:.*]] = nv_tensor_ir.load {{.*}} tile_indices [0, %[[BATCH]], 0, 0]
//  GRID-SAME: memref<2x3x2x4x{{.*}}, strided<[96, 16, 4, 1]
//       GRID: %[[A:.*]] = nv_tensor_ir.reshape %[[LHS]]
//       GRID: %[[RHS:.*]] = nv_tensor_ir.load {{.*}} tile_indices [0, %[[BATCH]], 0, 0]
//  GRID-SAME: memref<2x3x4x2x{{.*}}, strided<[96, 16, 2, 1]
//       GRID: %[[B:.*]] = nv_tensor_ir.reshape %[[RHS]]
//       GRID: %[[PRODUCT:.*]] = nv_tensor_ir.matmul(%[[A]], %[[B]])
//       GRID: %[[SHAPED:.*]] = nv_tensor_ir.reshape %[[PRODUCT]]
//       GRID: %[[PERMUTED:.*]] = nv_tensor_ir.transpose %[[SHAPED]] permutation = [1, 2, 3, 0]
//       GRID: %[[SUM:.*]] = nv_tensor_ir.reduce(%[[PERMUTED]]) <dimensions = [3], reduction_mode = <add>>
//       GRID: nv_tensor_ir.store %[[SUM]], {{.*}} tile_indices [%[[BATCH]], 0, 0]
nv_tensor_ir.graph @permuted_batch_reduction(
    %lhs: tensor<2x3x2x4xbf16> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [96, 16, 4, 1]>},
    %rhs: tensor<2x3x4x2xbf16> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [96, 16, 2, 1]>})
    -> tensor<3x1x2x2xf32> attributes {tile_size = array<i32: 1, 2, 2>} {
  %product = matmul(%lhs, %rhs) : (tensor<2x3x2x4xbf16>, tensor<2x3x4x2xbf16>) -> tensor<2x3x2x2xf32>
  %permuted = transpose %product permutation = [1, 0, 2, 3] : tensor<2x3x2x2xf32> -> tensor<3x2x2x2xf32>
  %sum = reduce(%permuted) <dimensions = [1], reduction_mode = <add>> : tensor<3x2x2x2xf32> -> tensor<3x1x2x2xf32>
  results %sum : tensor<3x1x2x2xf32>
}
