// RUN: tensor_ir-opt %s --pass-pipeline='builtin.module(nv_tensor_ir.graph( \
// RUN:    materialize-default-strides, \
// RUN:    tile-selection), \
// RUN:    tir-bufferize, \
// RUN:    func.func(tir-form-grid,tir-tile-reductions{reduction-tile-size=128}))' \
// RUN:   --split-input-file | FileCheck %s

// CHECK-LABEL: func.func @large_add_dispatch
// CHECK: %[[ZERO:.*]] = nv_tensor_ir.constant dense<0.000000e+00> : tensor<32x128xf32>
// CHECK: %[[LOOP:.*]] = scf.for %[[K:[^ ]+]] = {{.*}} to {{.*}} step {{.*}} iter_args(%[[ACC:.*]] = %[[ZERO]]) -> (tensor<32x128xf32>) {
// CHECK:   %[[TILE:.*]] = nv_tensor_ir.load %{{.*}} tile_indices [{{.*}}, %[[K]]]
// CHECK:   %[[SUM:.*]] = nv_tensor_ir.add %[[ACC]], %[[TILE]]
// CHECK:   scf.yield %[[SUM]]
// CHECK: }
// CHECK: nv_tensor_ir.reduce(%[[LOOP]]) <dimensions = [1], reduction_mode = <add>>
// CHECK-NOT: nv_tensor_ir.layout
nv_tensor_ir.graph @large_add(%input: tensor<64x1024xf32>)
    -> tensor<64x1xf32> attributes {tile_size = array<i32: 32>} {
  %result = reduce(%input) <dimensions = [1], reduction_mode = <add>>
      : tensor<64x1024xf32> -> tensor<64x1xf32>
  results %result : tensor<64x1xf32>
}

// -----

// CHECK-LABEL: func.func @pointwise_prologue_dispatch
// CHECK: scf.for %[[K:[^ ]+]] =
// CHECK:   %[[TILE:.*]] = nv_tensor_ir.load {{.*}} tile_indices [{{.*}}, %[[K]]]
// CHECK:   %[[SQUARE:.*]] = nv_tensor_ir.mul %[[TILE]], %[[TILE]]
// CHECK:   %[[SUM:.*]] = nv_tensor_ir.add {{.*}}, %[[SQUARE]]
// CHECK:   scf.yield %[[SUM]]
// CHECK: nv_tensor_ir.reduce
nv_tensor_ir.graph @pointwise_prologue(%input: tensor<64x1024xf32>)
    -> tensor<64x1xf32> attributes {tile_size = array<i32: 32>} {
  %square = mul %input, %input : tensor<64x1024xf32>
  %result = reduce(%square) <dimensions = [1], reduction_mode = <add>>
      : tensor<64x1024xf32> -> tensor<64x1xf32>
  results %result : tensor<64x1xf32>
}

// -----

// The selected contraction tile covers both dimensions, so no serial loop is
// needed and the coarse load/reduce pair remains directly inspectable.

// CHECK-LABEL: func.func @small_dispatch
// CHECK: scf.forall
// CHECK-NOT: scf.for %
// CHECK: nv_tensor_ir.load {{.*}} to tensor<32x8x8xf32>
// CHECK: nv_tensor_ir.reduce
nv_tensor_ir.graph @small(%input: tensor<8x64x8xf32>)
    -> tensor<1x64x1xf32> attributes {tile_size = array<i32: 32>} {
  %result = reduce(%input) <dimensions = [0, 2], reduction_mode = <add>>
      : tensor<8x64x8xf32> -> tensor<1x64x1xf32>
  results %result : tensor<1x64x1xf32>
}

// -----

// CHECK-LABEL: func.func @two_dimensions_dispatch
// CHECK: %[[ZERO:.*]] = nv_tensor_ir.constant dense<0.000000e+00> : tensor<32x8x16xf32>
// CHECK: scf.for %[[K:[^ ]+]] = {{.*}} to {{.*}} step {{.*}} iter_args(%[[ACC:.*]] = %[[ZERO]])
// CHECK:   nv_tensor_ir.load {{.*}} tile_indices [{{.*}}, {{.*}}, %[[K]]]
// CHECK:   %[[SUM:.*]] = nv_tensor_ir.add %[[ACC]], {{.*}}
// CHECK:   scf.yield %[[SUM]]
// CHECK: nv_tensor_ir.reduce{{.*}}dimensions = [1, 2]
nv_tensor_ir.graph @two_dimensions(%input: tensor<8x64x8192xf32>)
    -> tensor<1x64x1xf32> attributes {tile_size = array<i32: 32>} {
  %result = reduce(%input) <dimensions = [0, 2], reduction_mode = <add>>
      : tensor<8x64x8192xf32> -> tensor<1x64x1xf32>
  results %result : tensor<1x64x1xf32>
}

// -----

// The nonlinear prologue is applied to each loaded chunk. The remaining
// reduction retains norm2 so conversion applies the square-root epilogue.

// CHECK-LABEL: func.func @large_norm2_dispatch
// CHECK: scf.for
// CHECK:   %[[TILE:.*]] = nv_tensor_ir.load
// CHECK:   %[[SQUARE:.*]] = nv_tensor_ir.mul %[[TILE]], %[[TILE]]
// CHECK:   nv_tensor_ir.add {{.*}}, %[[SQUARE]]
// CHECK: nv_tensor_ir.reduce{{.*}}reduction_mode = <norm2>{{.*}}nv_tensor_ir.reduction_prologue_applied
nv_tensor_ir.graph @large_norm2(%input: tensor<64x1024xf32>)
    -> tensor<64x1xf32> attributes {tile_size = array<i32: 32>} {
  %result = reduce(%input) <dimensions = [1], reduction_mode = <norm2>>
      : tensor<64x1024xf32> -> tensor<64x1xf32>
  results %result : tensor<64x1xf32>
}

// -----

// CHECK-LABEL: func.func @user_defined_dispatch
// CHECK: %[[ZERO:.*]] = nv_tensor_ir.constant dense<0.000000e+00> : tensor<32x128xf32>
// CHECK: scf.for %{{.*}} iter_args(%[[ACC:.*]] = %[[ZERO]])
// CHECK:   %[[TILE:.*]] = nv_tensor_ir.load
// CHECK:   %[[SUM:.*]] = arith.addf %[[ACC]], %[[TILE]] {{.*}} : tensor<32x128xf32>
// CHECK:   scf.yield %[[SUM]]
// CHECK: nv_tensor_ir.reduce_ud
// CHECK:   arith.addf
// CHECK:   nv_tensor_ir.yield
nv_tensor_ir.graph @user_defined(%input: tensor<64x1024xf32>)
    -> tensor<64x1xf32> attributes {tile_size = array<i32: 32>} {
  %result = reduce_ud(%input) <dimensions = [1], identity = [0.0 : f32]>
      (%accumulator: f32, %value: f32) {
    %sum = arith.addf %accumulator, %value : f32
    nv_tensor_ir.yield %sum : f32
  } : tensor<64x1024xf32> -> tensor<64x1xf32>
  results %result : tensor<64x1xf32>
}

// -----

// Strip mining computes the sum across all chunks and divides once by the
// complete reduction extent.
// CHECK-LABEL: func.func @large_avg_dispatch
// CHECK: scf.for
// CHECK: nv_tensor_ir.reduce{{.*}}reduction_mode = <add>
// CHECK: %[[DIVISOR:.*]] = nv_tensor_ir.constant dense<1.024000e+03>
// CHECK: nv_tensor_ir.div {{.*}}, %[[DIVISOR]]
nv_tensor_ir.graph @large_avg(%input: tensor<64x1024xf32>)
    -> tensor<64x1xf32> attributes {tile_size = array<i32: 32>} {
  %result = reduce(%input) <dimensions = [1], reduction_mode = <avg>>
      : tensor<64x1024xf32> -> tensor<64x1xf32>
  results %result : tensor<64x1xf32>
}

// -----

// A partial final chunk still uses the full logical extent as the divisor.
// CHECK-LABEL: func.func @tail_avg_dispatch
// CHECK: scf.for
// CHECK: nv_tensor_ir.reduce{{.*}}reduction_mode = <add>
// CHECK: %[[DIVISOR:.*]] = nv_tensor_ir.constant dense<5.000000e+02>
// CHECK: nv_tensor_ir.div {{.*}}, %[[DIVISOR]]
nv_tensor_ir.graph @tail_avg(%input: tensor<64x500xf32>)
    -> tensor<64x1xf32> attributes {tile_size = array<i32: 32>} {
  %result = reduce(%input) <dimensions = [1], reduction_mode = <avg>>
      : tensor<64x500xf32> -> tensor<64x1xf32>
  results %result : tensor<64x1xf32>
}

// -----

// Grid formation reuses %shared for the reduction through a transpose. Strip
// mining clones the transposed producers with the contracting coordinate on
// the producers' own contracting dimension.
// CHECK-LABEL: func.func @strip_mined_transposed_producer_dispatch
//       CHECK: scf.for %[[K:[^ ]+]] = {{.*}} -> (tensor<1x16x128xf32>) {
//       CHECK:   %[[DOUT:.*]] = nv_tensor_ir.load %{{.*}} tile_indices [%{{.*}}, %[[K]], 0], {{.*}} to tensor<1x128x16xf32>
//       CHECK:   %[[Z:.*]] = nv_tensor_ir.load %{{.*}} tile_indices [%{{.*}}, %[[K]], 0], {{.*}} to tensor<1x128x16xf32>
//       CHECK:   %[[EXP:.*]] = nv_tensor_ir.exp %[[Z]] : tensor<1x128x16xf32>
//       CHECK:   %[[SHARED:.*]] = nv_tensor_ir.mul %[[DOUT]], %[[EXP]] : tensor<1x128x16xf32>
//       CHECK:   %[[TRANSPOSED:.*]] = nv_tensor_ir.transpose %[[SHARED]] permutation = [0, 2, 1] : tensor<1x128x16xf32> -> tensor<1x16x128xf32>
//       CHECK:   %[[X:.*]] = nv_tensor_ir.load %{{.*}} tile_indices [%{{.*}}, 0, %[[K]]], {{.*}} to tensor<1x16x128xf32>
//       CHECK:   nv_tensor_ir.mul %[[TRANSPOSED]], %[[X]] : tensor<1x16x128xf32>
//       CHECK: nv_tensor_ir.reduce
nv_tensor_ir.graph @strip_mined_transposed_producer(
    %z: tensor<2x256x16xf32>, %dout: tensor<2x256x16xf32>,
    %x: tensor<2x256x16xf32>)
    -> (tensor<2x256x16xf32>, tensor<2x1x16xf32>)
    attributes {tile_size = array<i32: 1, 256, 16>} {
  %exp = exp %z : tensor<2x256x16xf32>
  %shared = mul %dout, %exp : tensor<2x256x16xf32>
  %dx = neg %shared : tensor<2x256x16xf32>
  %contribution = mul %shared, %x : tensor<2x256x16xf32>
  %partial = reduce(%contribution) <dimensions = [1], reduction_mode = <add>>
      : tensor<2x256x16xf32> -> tensor<2x1x16xf32>
  results %dx, %partial : tensor<2x256x16xf32>, tensor<2x1x16xf32>
}

// -----

// A contracting domain that fits in one tile stays loop-free, but grid
// formation's temporary matmul metadata is still consumed.
// CHECK-LABEL: func.func @small_matmul_dispatch
// CHECK: scf.forall
// CHECK-NOT: scf.for %
// CHECK: %[[LHS:.*]] = nv_tensor_ir.load {{.*}} to tensor<32x64xf32>
// CHECK: %[[RHS:.*]] = nv_tensor_ir.load {{.*}} to tensor<64x16xf32>
// CHECK: %[[RESULT:.*]] = nv_tensor_ir.matmul(%[[LHS]], %[[RHS]])
// CHECK-NOT: nv_tensor_ir.contraction_shape
// CHECK: nv_tensor_ir.store %[[RESULT]]
nv_tensor_ir.graph @small_matmul(
    %lhs: tensor<64x64xf32>, %rhs: tensor<64x48xf32>)
    -> tensor<64x48xf32> attributes {tile_size = array<i32: 32, 16>} {
  %result = matmul(%lhs, %rhs)
      : (tensor<64x64xf32>, tensor<64x48xf32>) -> tensor<64x48xf32>
  results %result : tensor<64x48xf32>
}

// -----

// A large K domain becomes an accumulator-carrying loop. The loop induction
// variable indexes the contracting dimension of both source views.
// CHECK-LABEL: func.func @large_matmul_dispatch
// CHECK: %[[INIT:.*]] = nv_tensor_ir.constant dense<0.000000e+00> : tensor<32x16xf32>
// CHECK: %[[LOOP:.*]] = scf.for %[[K:.*]] = %{{.*}} to %{{.*}} step %{{.*}} iter_args(%[[ACC:.*]] = %[[INIT]])
// CHECK: %[[LHS:.*]] = nv_tensor_ir.load {{.*}} tile_indices [%{{.*}}, %[[K]]], {{.*}} to tensor<32x128xf32>
// CHECK: %[[RHS:.*]] = nv_tensor_ir.load {{.*}} tile_indices [%[[K]], %{{.*}}], {{.*}} to tensor<128x16xf32>
// CHECK: %[[PARTIAL:.*]] = nv_tensor_ir.matmul(%[[LHS]], %[[RHS]]) accum(%[[ACC]] : tensor<32x16xf32>)
// CHECK: scf.yield %[[PARTIAL]] : tensor<32x16xf32>
// CHECK: nv_tensor_ir.store %[[LOOP]]
nv_tensor_ir.graph @large_matmul(
    %lhs: tensor<64x1024xf32>, %rhs: tensor<1024x48xf32>)
    -> tensor<64x48xf32> attributes {tile_size = array<i32: 32, 16>} {
  %result = matmul(%lhs, %rhs)
      : (tensor<64x1024xf32>, tensor<1024x48xf32>) -> tensor<64x48xf32>
  results %result : tensor<64x48xf32>
}

// -----

// Fragmented contracting dimensions are strip-mined independently and then
// reshaped to the conventional [M, K] and [K, N] MMA operand contract.
// CHECK-LABEL: func.func @fragmented_matmul_dispatch
// CHECK: %[[OUTER:.*]] = scf.for %[[K0:.*]] = %{{.*}} to %{{.*}} step %{{.*}} iter_args(%[[OUT_ACC:.*]] = %{{.*}})
// CHECK: %[[INNER:.*]] = scf.for %[[K1:.*]] = %{{.*}} to %{{.*}} step %{{.*}} iter_args(%[[IN_ACC:.*]] = %[[OUT_ACC]])
// CHECK: %[[LHS_TILE:.*]] = nv_tensor_ir.load {{.*}} tile_indices [%{{.*}}, %[[K0]], %[[K1]]], {{.*}} to tensor<32x16x8xf32>
// CHECK: %[[RHS_TILE:.*]] = nv_tensor_ir.load {{.*}} tile_indices [%[[K0]], %[[K1]], %{{.*}}], {{.*}} to tensor<16x8x16xf32>
// CHECK: %[[LHS:.*]] = nv_tensor_ir.reshape %[[LHS_TILE]] : tensor<32x16x8xf32> -> tensor<32x128xf32>
// CHECK: %[[RHS:.*]] = nv_tensor_ir.reshape %[[RHS_TILE]] : tensor<16x8x16xf32> -> tensor<128x16xf32>
// CHECK: %[[PARTIAL:.*]] = nv_tensor_ir.matmul(%[[LHS]], %[[RHS]]) accum(%[[IN_ACC]] : tensor<32x16xf32>)
// CHECK: scf.yield %[[PARTIAL]] : tensor<32x16xf32>
// CHECK: scf.yield %[[INNER]] : tensor<32x16xf32>
// CHECK: nv_tensor_ir.store %[[OUTER]]
nv_tensor_ir.graph @fragmented_matmul(
    %lhs: tensor<64x32x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1024, 32, 1]>},
    %rhs: tensor<1024x48xf32>)
    -> tensor<64x48xf32> attributes {tile_size = array<i32: 32, 16>} {
  %lhs_transposed = transpose %lhs permutation = [2, 1, 0]
      : tensor<64x32x32xf32> -> tensor<32x32x64xf32>
  %lhs_flat = reshape %lhs_transposed
      : tensor<32x32x64xf32> -> tensor<1024x64xf32>
  %lhs_matrix = transpose %lhs_flat permutation = [1, 0]
      : tensor<1024x64xf32> -> tensor<64x1024xf32>
  %result = matmul(%lhs_matrix, %rhs)
      : (tensor<64x1024xf32>, tensor<1024x48xf32>) -> tensor<64x48xf32>
  results %result : tensor<64x48xf32>
}

// -----

// Floating-point iotas lower to signless casts and arith.uitofp during
// grid formation. Their producer chain must be strip-mined with the mask.
// CHECK-LABEL: func.func @causal_mask_dispatch
// CHECK: %[[LOOP:.*]] = scf.for %[[K:[^ ]+]] = {{.*}} iter_args(%[[ACC:[^ ]+]] = {{.*}})
// CHECK: %[[ROWS:.*]] = arith.uitofp {{.*}} : tensor<32x128xi32> to tensor<32x128xf32>
// CHECK: %[[LOCAL:.*]] = nv_tensor_ir.iota dimension = 1 : tensor<32x128xui32>
// CHECK: %[[EXTENT:.*]] = arith.constant 128 : index
// CHECK: %[[OFFSET:.*]] = arith.muli %[[K]], %[[EXTENT]] : index
// CHECK: %[[INDEX:.*]] = arith.index_cast %[[OFFSET]] : index to i32
// CHECK: %[[UNSIGNED:.*]] = builtin.unrealized_conversion_cast %[[INDEX]] : i32 to ui32
// CHECK: %[[OFFSET_SPLAT:.*]] = nv_tensor_ir.splat %[[UNSIGNED]] : tensor<32x128xui32>
// CHECK: %[[SHIFTED:.*]] = nv_tensor_ir.add %[[LOCAL]], %[[OFFSET_SPLAT]] : tensor<32x128xui32>
// CHECK: %[[GLOBAL:.*]] = nv_tensor_ir.add %[[SHIFTED]], {{.*}} : tensor<32x128xui32>
// CHECK: %[[SIGNLESS:.*]] = builtin.unrealized_conversion_cast %[[GLOBAL]] : tensor<32x128xui32> to tensor<32x128xi32>
// CHECK: %[[COLS:.*]] = arith.uitofp %[[SIGNLESS]] : tensor<32x128xi32> to tensor<32x128xf32>
// CHECK: %[[MASK:.*]] = nv_tensor_ir.cmp %[[ROWS]] oge %[[COLS]] : tensor<32x128xf32>
// CHECK: %[[LHS:.*]] = nv_tensor_ir.load {{.*}} tile_indices [%{{.*}}, %[[K]]]
// CHECK: %[[ZERO:.*]] = nv_tensor_ir.constant dense<0.000000e+00> : tensor<32x128xf32>
// CHECK: %[[MASKED:.*]] = nv_tensor_ir.binary_select %[[MASK]], %[[LHS]], %[[ZERO]] : tensor<32x128xf32>
// CHECK: %[[RHS:.*]] = nv_tensor_ir.load {{.*}} tile_indices [%[[K]], %{{.*}}]
// CHECK: %[[PARTIAL:.*]] = nv_tensor_ir.matmul(%[[MASKED]], %[[RHS]]) accum(%[[ACC]]
// CHECK: scf.yield %[[PARTIAL]] : tensor<32x16xf32>
// CHECK: nv_tensor_ir.store %[[LOOP]],
nv_tensor_ir.graph @causal_mask(%a: tensor<512x512xf32>, %b: tensor<512x48xf32>)
    -> tensor<512x48xf32> attributes {tile_size = array<i32: 32, 16>} {
  %rows = iota dimension = 0 : tensor<512x512xf32>
  %cols = iota dimension = 1 : tensor<512x512xf32>
  %mask = cmp %rows oge %cols : tensor<512x512xf32>
  %zero = constant dense<0.0> : tensor<512x512xf32>
  %causal = binary_select %mask, %a, %zero : tensor<512x512xf32>
  %c = matmul(%causal, %b)
      : (tensor<512x512xf32>, tensor<512x48xf32>) -> tensor<512x48xf32>
  results %c : tensor<512x48xf32>
}
