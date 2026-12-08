// RUN: tensor_ir-opt %s -split-input-file \
// RUN:   --pass-pipeline='builtin.module(nv_tensor_ir.graph(materialize-default-strides),tir-bufferize,func.func(tir-normalize,tir-erase-shape-assumptions,tile-selection,tir-form-grid))' \
// RUN:   | FileCheck %s --check-prefix=GRID \
// RUN:   --implicit-check-not='nv_tensor_ir.reshape' \
// RUN:   --implicit-check-not='bufferization.'
// RUN: tensor_ir-opt %s -split-input-file \
// RUN:   --pass-pipeline='builtin.module(tir-bufferize,func.func(tir-normalize,test-tiling-evaluator{tile-shape=128}))' \
// RUN:   | FileCheck %s --check-prefix=EVAL
// RUN: tensor_ir-opt %s -split-input-file -o /dev/null \
// RUN:   --pass-pipeline='builtin.module(tir-bufferize,test-layout-normalization)' \
// RUN:   | FileCheck %s --check-prefix=LAYOUT

// Native operand shapes may require division of a descriptor extent. Grid formation and tiling evaluation use symbolic provenance to route normalized accesses.
// LAYOUT-LABEL: layout normalization for @declared_split
// LAYOUT: root = composite_source<tensor_source<arg0, 0, "(?):(1)">, tensor_source<arg1, 0, "(?):(1)">>
// EVAL-LABEL: func.func @declared_split_dispatch
// EVAL: "blocks:1 storage:{{[0-9]+}} memAccess:3 memCost:48"
// GRID-LABEL: func.func @declared_split_dispatch(
// GRID: scf.forall (%[[LINEAR:.*]]) in (%{{.*}})
// GRID: %[[LHS:.*]] = nv_tensor_ir.load {{.*}} tile_indices [%[[LINEAR]]]{{.*}} to tensor<128xf32>
// GRID: %[[RHS:.*]] = nv_tensor_ir.load {{.*}} tile_indices [%[[LINEAR]]]{{.*}} to tensor<128xf32>
// GRID: %[[OUT:.*]] = nv_tensor_ir.add %[[LHS]], %[[RHS]] : tensor<128xf32>
// GRID: nv_tensor_ir.store %[[OUT]]
nv_tensor_ir.graph @declared_split(%a: tensor<?xf32>, %b: tensor<?x4xf32>) -> tensor<?x4xf32>
    attributes {tile_size = array<i32: 128>} {
  %rows = dim %b dimension = 0 : tensor<?x4xf32>
  %four = arith.constant 4 : index
  %elements = arith.muli %rows, %four : index
  assume_shape %a, [%elements] : tensor<?xf32>
  %reshaped = reshape %a : tensor<?xf32> -> tensor<?x4xf32>
  %out = add %reshaped, %b : tensor<?x4xf32>
  results %out : tensor<?x4xf32>
}

// -----

// Distinct constants of equal layouts have one layout source. Each pointwise operand takes the composite child at its operand position and materializes its own constant.
// LAYOUT-LABEL: layout normalization for @distinct_synthetic_sources
// LAYOUT: root = composite_source<composite_source<tensor_source<arg0, 0, "(256):(1)">, tensor_source<synthetic, 0, "(256):(0)">>, tensor_source<synthetic, 0, "(256):(0)">>
// EVAL-LABEL: func.func @distinct_synthetic_sources_dispatch
// EVAL: "blocks:2 storage:{{[0-9]+}} memAccess:2 memCost:32"
// GRID-LABEL: func.func @distinct_synthetic_sources_dispatch(
// GRID: %[[INPUT:.*]] = nv_tensor_ir.load {{.*}} to tensor<128xf32>
// GRID: %[[ONE:.*]] = nv_tensor_ir.constant dense<1.000000e+00> : tensor<128xf32>
// GRID: %[[SUM:.*]] = nv_tensor_ir.add %[[INPUT]], %[[ONE]] : tensor<128xf32>
// GRID: %[[TWO:.*]] = nv_tensor_ir.constant dense<2.000000e+00> : tensor<128xf32>
// GRID: %[[PRODUCT:.*]] = nv_tensor_ir.mul %[[SUM]], %[[TWO]] : tensor<128xf32>
// GRID: nv_tensor_ir.store %[[PRODUCT]]
nv_tensor_ir.graph @distinct_synthetic_sources(%a: tensor<256xf32>) -> tensor<256xf32>
    attributes {tile_size = array<i32: 128>} {
  %one = constant dense<1.0> : tensor<256xf32>
  %two = constant dense<2.0> : tensor<256xf32>
  %sum = add %a, %one : tensor<256xf32>
  %out = mul %sum, %two : tensor<256xf32>
  results %out : tensor<256xf32>
}
