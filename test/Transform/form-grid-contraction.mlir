// RUN: tensor_ir-opt %s \
// RUN:   --pass-pipeline='builtin.module(nv_tensor_ir.graph(tir-decompose-reshape,materialize-default-strides,tir-expand-ops),tir-bufferize,func.func(tir-normalize,tile-selection,tir-form-grid{reduction-tile-size=128}))' \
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

// The selected contraction tile covers both dimensions without a serial loop.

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
// reduction sums the partial results, and the square-root epilogue follows.

// CHECK-LABEL: func.func @large_norm2_dispatch
// CHECK: scf.for
// CHECK:   %[[TILE:.*]] = nv_tensor_ir.load
// CHECK:   %[[SQUARE:.*]] = nv_tensor_ir.mul %[[TILE]], %[[TILE]]
// CHECK:   nv_tensor_ir.add {{.*}}, %[[SQUARE]]
// CHECK: %[[SUM:.*]] = nv_tensor_ir.reduce{{.*}}reduction_mode = <add>
// CHECK: nv_tensor_ir.sqrt %[[SUM]]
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
// CHECK:   %[[SUM:.*]] = arith.addf %[[ACC]], %[[TILE]] : tensor<32x128xf32>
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
// CHECK: %[[LOOP:.*]] = scf.for
// CHECK: %[[SUM:.*]] = nv_tensor_ir.reduce(%[[LOOP]]) <dimensions = [1], reduction_mode = <add>>
// CHECK: %[[DIVISOR:.*]] = nv_tensor_ir.constant dense<1.024000e+03>
// CHECK: %[[AVERAGE:.*]] = nv_tensor_ir.div %[[SUM]], %[[DIVISOR]]
// CHECK: nv_tensor_ir.store %[[AVERAGE]],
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

// A 129-element contraction leaves one valid element in the second 128-element
// chunk; padding must preserve the reduction identity.
// Widening preserves -infinity. Padding max with zero would corrupt a row
// containing only negative values.
// CHECK-LABEL: func.func @max_converted_tail_dispatch(
//  CHECK-SAME: %[[INPUT:[^:]+]]: memref<5x129xf16, strided<[129, 1]>>
//  CHECK-SAME: %[[OUTPUT:[^:]+]]: memref<5x1xf32, strided<[1, 1]>>
//       CHECK: %[[INIT:.*]] = nv_tensor_ir.constant dense<0xFF800000> : tensor<4x128xf32>
//       CHECK: %[[LOOP:.*]] = scf.for %[[K:[^ ]+]] = {{.*}} iter_args(%[[ACC:.*]] = %[[INIT]])
//       CHECK: %[[LOAD:.*]] = nv_tensor_ir.load %[[INPUT]] tile_indices [%{{.*}}, %[[K]]], {{.*}}padding <neg_inf>
//  CHECK-SAME: to tensor<4x128xf16>
//       CHECK: %[[CONVERT:.*]] = nv_tensor_ir.convert %[[LOAD]] : tensor<4x128xf16> -> tensor<4x128xf32>
//       CHECK: %[[MAX:.*]] = nv_tensor_ir.max %[[ACC]], %[[CONVERT]]
//       CHECK: scf.yield %[[MAX]]
//       CHECK: %[[RESULT:.*]] = nv_tensor_ir.reduce(%[[LOOP]]) <dimensions = [1], reduction_mode = <max>>
//       CHECK: %[[OUTPUT_VIEW:.*]] = memref.reinterpret_cast %[[OUTPUT]]
//       CHECK: nv_tensor_ir.store %[[RESULT]], %[[OUTPUT_VIEW]]
nv_tensor_ir.graph @max_converted_tail(%input: tensor<5x129xf16>)
    -> tensor<5x1xf32> attributes {tile_size = array<i32: 4>} {
  %converted = convert %input : tensor<5x129xf16> -> tensor<5x129xf32>
  %result = reduce(%converted) <dimensions = [1], reduction_mode = <max>>
      : tensor<5x129xf32> -> tensor<5x1xf32>
  results %result : tensor<5x1xf32>
}

// -----

// Narrowing +infinity to f16 also preserves the min identity.
// CHECK-LABEL: func.func @min_narrowed_tail_dispatch(
//  CHECK-SAME: %[[INPUT:[^:]+]]: memref<5x129xf32, strided<[129, 1]>>
//  CHECK-SAME: %[[OUTPUT:[^:]+]]: memref<5x1xf16, strided<[1, 1]>>
//       CHECK: %[[INIT:.*]] = nv_tensor_ir.constant dense<0x7C00> : tensor<4x128xf16>
//       CHECK: %[[LOOP:.*]] = scf.for %[[K:[^ ]+]] = {{.*}} iter_args(%[[ACC:.*]] = %[[INIT]])
//       CHECK: %[[LOAD:.*]] = nv_tensor_ir.load %[[INPUT]] tile_indices [%{{.*}}, %[[K]]], {{.*}}padding <pos_inf>
//  CHECK-SAME: to tensor<4x128xf32>
//       CHECK: %[[CONVERT:.*]] = nv_tensor_ir.convert %[[LOAD]] : tensor<4x128xf32> -> tensor<4x128xf16>
//       CHECK: %[[MIN:.*]] = nv_tensor_ir.min %[[ACC]], %[[CONVERT]]
//       CHECK: scf.yield %[[MIN]]
//       CHECK: %[[RESULT:.*]] = nv_tensor_ir.reduce(%[[LOOP]]) <dimensions = [1], reduction_mode = <min>>
//       CHECK: %[[OUTPUT_VIEW:.*]] = memref.reinterpret_cast %[[OUTPUT]]
//       CHECK: nv_tensor_ir.store %[[RESULT]], %[[OUTPUT_VIEW]]
nv_tensor_ir.graph @min_narrowed_tail(%input: tensor<5x129xf32>)
    -> tensor<5x1xf16> attributes {tile_size = array<i32: 4>} {
  %converted = convert %input : tensor<5x129xf32> -> tensor<5x129xf16>
  %result = reduce(%converted) <dimensions = [1], reduction_mode = <min>>
      : tensor<5x129xf16> -> tensor<5x1xf16>
  results %result : tensor<5x1xf16>
}

// -----

// Integers cannot represent -infinity. Mask after conversion, using the
// logical coordinate 128*K + lane < 129, before accumulating a floating-point max.
// CHECK-LABEL: func.func @integer_convert_max_tail_dispatch(
//  CHECK-SAME: %[[INPUT:[^:]+]]: memref<5x129xsi32, strided<[129, 1]>>
//  CHECK-SAME: %[[OUTPUT:[^:]+]]: memref<5x1xf32, strided<[1, 1]>>
//       CHECK: %[[INIT:.*]] = nv_tensor_ir.constant dense<0xFF800000> : tensor<4x128xf32>
//       CHECK: %[[LOOP:.*]] = scf.for %[[K:[^ ]+]] = {{.*}} iter_args(%[[ACC:.*]] = %[[INIT]])
//       CHECK: %[[TILE_SIZE:.*]] = arith.constant 128 : index
//       CHECK: %[[OFFSET:.*]] = arith.muli %[[K]], %[[TILE_SIZE]] : index
//       CHECK: %[[INDEX:.*]] = arith.index_cast %[[OFFSET]] : index to i32
//       CHECK: %[[UNSIGNED:.*]] = builtin.unrealized_conversion_cast %[[INDEX]] : i32 to ui32
//       CHECK: %[[BASE:.*]] = nv_tensor_ir.splat %[[UNSIGNED]] : tensor<128xui32>
//       CHECK: %[[LANE:.*]] = nv_tensor_ir.iota dimension = 0 : tensor<128xui32>
//       CHECK: %[[COORD:.*]] = nv_tensor_ir.add %[[BASE]], %[[LANE]]
//       CHECK: %[[EXTENT:.*]] = arith.constant 129 : index
//       CHECK: %[[EXTENT_I32:.*]] = arith.index_cast %[[EXTENT]] : index to i32
//       CHECK: %[[EXTENT_U32:.*]] = builtin.unrealized_conversion_cast %[[EXTENT_I32]] : i32 to ui32
//       CHECK: %[[BOUND:.*]] = nv_tensor_ir.splat %[[EXTENT_U32]] : tensor<128xui32>
//       CHECK: %[[VALID:.*]] = nv_tensor_ir.cmp %[[COORD]] lt %[[BOUND]]
//       CHECK: %[[ROW_MASK:.*]] = nv_tensor_ir.reshape %[[VALID]] : tensor<128xi1> -> tensor<1x128xi1>
//       CHECK: %[[MASK:.*]] = nv_tensor_ir.broadcast %[[ROW_MASK]] : tensor<1x128xi1> -> tensor<4x128xi1>
//       CHECK: %[[LOAD:.*]] = nv_tensor_ir.load %[[INPUT]] tile_indices [%{{.*}}, %[[K]]], {{.*}}to tensor<4x128xsi32>
//       CHECK: %[[CONVERT:.*]] = nv_tensor_ir.convert %[[LOAD]] : tensor<4x128xsi32> -> tensor<4x128xf32>
//       CHECK: %[[NEUTRAL:.*]] = nv_tensor_ir.constant dense<0xFF800000> : tensor<4x128xf32>
//       CHECK: %[[MASKED:.*]] = nv_tensor_ir.binary_select %[[MASK]], %[[CONVERT]], %[[NEUTRAL]]
//       CHECK: %[[MAX:.*]] = nv_tensor_ir.max %[[ACC]], %[[MASKED]]
//       CHECK: scf.yield %[[MAX]]
//       CHECK: %[[RESULT:.*]] = nv_tensor_ir.reduce(%[[LOOP]]) <dimensions = [1], reduction_mode = <max>>
//       CHECK: %[[OUTPUT_VIEW:.*]] = memref.reinterpret_cast %[[OUTPUT]]
//       CHECK: nv_tensor_ir.store %[[RESULT]], %[[OUTPUT_VIEW]]
nv_tensor_ir.graph @integer_convert_max_tail(%input: tensor<5x129xsi32>)
    -> tensor<5x1xf32> attributes {tile_size = array<i32: 4>} {
  %converted = convert %input : tensor<5x129xsi32> -> tensor<5x129xf32>
  %result = reduce(%converted) <dimensions = [1], reduction_mode = <max>>
      : tensor<5x129xf32> -> tensor<5x1xf32>
  results %result : tensor<5x1xf32>
}

// -----

// Transposing a broadcast makes that broadcast axis contracting. Every
// source value is repeated exactly 129 times, not the padded extent of 256.
// The source load has no contracting dimension while the mask advances with K.
// CHECK-LABEL: func.func @transposed_broadcast_tail_dispatch(
//  CHECK-SAME: %[[INPUT:[^:]+]]: memref<1x5xf32, strided<[5, 1]>>
//  CHECK-SAME: %[[OUTPUT:[^:]+]]: memref<5x1xf32, strided<[1, 1]>>
//       CHECK: %[[LOOP:.*]] = scf.for %[[K:[^ ]+]] = {{.*}} iter_args(%[[ACC:.*]] = %{{.*}})
//       CHECK: %[[EXTENT:.*]] = arith.constant 129 : index
//       CHECK: %[[EXTENT_I32:.*]] = arith.index_cast %[[EXTENT]] : index to i32
//       CHECK: %[[EXTENT_U32:.*]] = builtin.unrealized_conversion_cast %[[EXTENT_I32]] : i32 to ui32
//       CHECK: %[[BOUND:.*]] = nv_tensor_ir.splat %[[EXTENT_U32]] : tensor<128xui32>
//       CHECK: %[[VALID:.*]] = nv_tensor_ir.cmp %{{.*}} lt %[[BOUND]]
//       CHECK: %[[ROW_MASK:.*]] = nv_tensor_ir.reshape %[[VALID]] : tensor<128xi1> -> tensor<1x128xi1>
//       CHECK: %[[MASK:.*]] = nv_tensor_ir.broadcast %[[ROW_MASK]] : tensor<1x128xi1> -> tensor<4x128xi1>
//       CHECK: %[[INPUT_VIEW:.*]] = memref.reinterpret_cast %[[INPUT]]
//       CHECK: %[[LOAD:.*]] = nv_tensor_ir.load %[[INPUT_VIEW]] tile_indices [%{{.*}}], {{.*}}to tensor<4xf32>
//       CHECK: %[[COLUMN:.*]] = nv_tensor_ir.reshape %[[LOAD]] : tensor<4xf32> -> tensor<4x1xf32>
//       CHECK: %[[WIDE:.*]] = nv_tensor_ir.broadcast %[[COLUMN]] : tensor<4x1xf32> -> tensor<4x128xf32>
//       CHECK: %[[ZERO:.*]] = nv_tensor_ir.constant dense<0.000000e+00> : tensor<4x128xf32>
//       CHECK: %[[MASKED:.*]] = nv_tensor_ir.binary_select %[[MASK]], %[[WIDE]], %[[ZERO]]
//       CHECK: %[[SUM:.*]] = nv_tensor_ir.add %[[ACC]], %[[MASKED]]
//       CHECK: scf.yield %[[SUM]]
//       CHECK: %[[RESULT:.*]] = nv_tensor_ir.reduce(%[[LOOP]]) <dimensions = [1], reduction_mode = <add>>
//       CHECK: %[[OUTPUT_VIEW:.*]] = memref.reinterpret_cast %[[OUTPUT]]
//       CHECK: nv_tensor_ir.store %[[RESULT]], %[[OUTPUT_VIEW]]
nv_tensor_ir.graph @transposed_broadcast_tail(%input: tensor<1x5xf32>)
    -> tensor<5x1xf32> attributes {tile_size = array<i32: 4>} {
  %wide = broadcast %input : tensor<1x5xf32> -> tensor<129x5xf32>
  %transposed = transpose %wide permutation = [1, 0]
      : tensor<129x5xf32> -> tensor<5x129xf32>
  %result = reduce(%transposed) <dimensions = [1], reduction_mode = <add>>
      : tensor<5x129xf32> -> tensor<5x1xf32>
  results %result : tensor<5x1xf32>
}

// -----

// Conversion preserves a zero-padded LHS. On the transposed RHS exp(0)=1,
// so zero padding must be applied after exp and before the matrix product.
// CHECK-LABEL: func.func @matmul_convert_exp_tail_dispatch(
//  CHECK-SAME: %[[LHS:[^:]+]]: memref<5x129xf16, strided<[129, 1]>>
//  CHECK-SAME: %[[RHS:[^:]+]]: memref<7x129xf16, strided<[129, 1]>>
//  CHECK-SAME: %[[OUTPUT:[^:]+]]: memref<5x7xf32, strided<[7, 1]>>
//       CHECK: %[[LOOP:.*]] = scf.for %[[K:[^ ]+]] = {{.*}} iter_args(%[[ACC:.*]] = %{{.*}})
//       CHECK: %[[EXTENT:.*]] = arith.constant 129 : index
//       CHECK: %[[EXTENT_I32:.*]] = arith.index_cast %[[EXTENT]] : index to i32
//       CHECK: %[[EXTENT_U32:.*]] = builtin.unrealized_conversion_cast %[[EXTENT_I32]] : i32 to ui32
//       CHECK: %[[BOUND:.*]] = nv_tensor_ir.splat %[[EXTENT_U32]] : tensor<128xui32>
//       CHECK: %[[VALID:.*]] = nv_tensor_ir.cmp %{{.*}} lt %[[BOUND]]
//       CHECK: %[[LLOAD:.*]] = nv_tensor_ir.load %[[LHS]] tile_indices [%{{.*}}, %[[K]]], {{.*}}padding <zero>
//  CHECK-SAME: to tensor<4x128xf16>
//       CHECK: %[[LEFT:.*]] = nv_tensor_ir.convert %[[LLOAD]] : tensor<4x128xf16> -> tensor<4x128xf32>
//       CHECK: %[[RHS_VIEW:.*]] = memref.reinterpret_cast %[[RHS]]
//       CHECK: %[[RLOAD:.*]] = nv_tensor_ir.load %[[RHS_VIEW]] tile_indices [%[[K]], %{{.*}}], {{.*}}to tensor<128x4xf16>
//       CHECK: %[[RIGHT:.*]] = nv_tensor_ir.convert %[[RLOAD]] : tensor<128x4xf16> -> tensor<128x4xf32>
//       CHECK: %[[EXP:.*]] = nv_tensor_ir.exp %[[RIGHT]]
//       CHECK: %[[COL_MASK:.*]] = nv_tensor_ir.reshape %[[VALID]] : tensor<128xi1> -> tensor<128x1xi1>
//       CHECK: %[[MASK:.*]] = nv_tensor_ir.broadcast %[[COL_MASK]] : tensor<128x1xi1> -> tensor<128x4xi1>
//       CHECK: %[[ZERO:.*]] = nv_tensor_ir.constant dense<0.000000e+00> : tensor<128x4xf32>
//       CHECK: %[[MASKED:.*]] = nv_tensor_ir.binary_select %[[MASK]], %[[EXP]], %[[ZERO]]
//       CHECK: %[[PRODUCT:.*]] = nv_tensor_ir.matmul(%[[LEFT]], %[[MASKED]]) accum(%[[ACC]] : tensor<4x4xf32>)
//       CHECK: scf.yield %[[PRODUCT]]
//       CHECK: nv_tensor_ir.store %[[LOOP]], %[[OUTPUT]]
nv_tensor_ir.graph @matmul_convert_exp_tail(
    %lhs: tensor<5x129xf16>, %rhs: tensor<7x129xf16>)
    -> tensor<5x7xf32> attributes {tile_size = array<i32: 4, 4>} {
  %left = convert %lhs : tensor<5x129xf16> -> tensor<5x129xf32>
  %right = convert %rhs : tensor<7x129xf16> -> tensor<7x129xf32>
  %exp = exp %right : tensor<7x129xf32>
  %transposed = transpose %exp permutation = [1, 0]
      : tensor<7x129xf32> -> tensor<129x7xf32>
  %result = matmul(%left, %transposed)
      : (tensor<5x129xf32>, tensor<129x7xf32>) -> tensor<5x7xf32>
  results %result : tensor<5x7xf32>
}

// -----

// The transposed producer uses contracting coordinates in its own axes while the reduction accumulates in result order.
// CHECK-LABEL: func.func @strip_mined_transposed_producer_dispatch
//       CHECK: scf.for %[[K:[^ ]+]] = {{.*}} -> (tensor<1x16x128xf32>) {
//       CHECK:   %[[DOUT:.*]] = nv_tensor_ir.load %{{.*}} tile_indices [%{{.*}}, %[[K]], 0], {{.*}} to tensor<1x128x16xf32>
//       CHECK:   %[[Z:.*]] = nv_tensor_ir.load %{{.*}} tile_indices [%{{.*}}, %[[K]], 0], {{.*}} to tensor<1x128x16xf32>
//       CHECK:   %[[EXP:.*]] = nv_tensor_ir.exp %[[Z]] : tensor<1x128x16xf32>
//       CHECK:   %[[SHARED:.*]] = nv_tensor_ir.mul %[[DOUT]], %[[EXP]] : tensor<1x128x16xf32>
//       CHECK:   %[[TRANSPOSED:.*]] = nv_tensor_ir.transpose %[[SHARED]] permutation = [0, 2, 1] : tensor<1x128x16xf32> -> tensor<1x16x128xf32>
//       CHECK:   %[[X:.*]] = nv_tensor_ir.load %{{.*}} tile_indices [%{{.*}}, 0, %[[K]]], {{.*}} to tensor<1x16x128xf32>
//       CHECK:   nv_tensor_ir.mul %[[TRANSPOSED]], %[[X]] : tensor<1x16x128xf32>
//       CHECK: %[[PARTIAL:.*]] = nv_tensor_ir.reduce
//       CHECK: nv_tensor_ir.reshape %[[PARTIAL]] : tensor<1x16xf32> -> tensor<1x1x16xf32>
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

// Reductions with different identities load the input with their own padding
// rather than reusing a load padded for the other identity.
// CHECK-LABEL: func.func @shared_max_min_dispatch
//       CHECK: %[[MAX_LOAD:.*]] = nv_tensor_ir.load {{.*}} padding <neg_inf> {{.*}} to tensor<4x4xf32>
//       CHECK: nv_tensor_ir.reduce(%[[MAX_LOAD]]) <dimensions = [1], reduction_mode = <max>>
//       CHECK: %[[MIN_LOAD:.*]] = nv_tensor_ir.load {{.*}} padding <pos_inf> {{.*}} to tensor<4x4xf32>
//       CHECK: nv_tensor_ir.reduce(%[[MIN_LOAD]]) <dimensions = [1], reduction_mode = <min>>
//   CHECK-NOT: nv_tensor_ir.load
nv_tensor_ir.graph @shared_max_min(%input: tensor<4x3xf32>)
    -> tensor<4x1xf32> attributes {tile_size = array<i32: 4>} {
  %max = reduce(%input) <dimensions = [1], reduction_mode = <max>>
      : tensor<4x3xf32> -> tensor<4x1xf32>
  %min = reduce(%input) <dimensions = [1], reduction_mode = <min>>
      : tensor<4x3xf32> -> tensor<4x1xf32>
  %range = sub %max, %min : tensor<4x1xf32>
  results %range : tensor<4x1xf32>
}

// -----

// CHECK-LABEL: func.func @shared_min_max_dispatch
//       CHECK: %[[MIN_LOAD:.*]] = nv_tensor_ir.load {{.*}} padding <pos_inf> {{.*}} to tensor<4x4xf32>
//       CHECK: nv_tensor_ir.reduce(%[[MIN_LOAD]]) <dimensions = [1], reduction_mode = <min>>
//       CHECK: %[[MAX_LOAD:.*]] = nv_tensor_ir.load {{.*}} padding <neg_inf> {{.*}} to tensor<4x4xf32>
//       CHECK: nv_tensor_ir.reduce(%[[MAX_LOAD]]) <dimensions = [1], reduction_mode = <max>>
//   CHECK-NOT: nv_tensor_ir.load
nv_tensor_ir.graph @shared_min_max(%input: tensor<4x3xf32>)
    -> tensor<4x1xf32> attributes {tile_size = array<i32: 4>} {
  %min = reduce(%input) <dimensions = [1], reduction_mode = <min>>
      : tensor<4x3xf32> -> tensor<4x1xf32>
  %max = reduce(%input) <dimensions = [1], reduction_mode = <max>>
      : tensor<4x3xf32> -> tensor<4x1xf32>
  %range = sub %min, %max : tensor<4x1xf32>
  results %range : tensor<4x1xf32>
}

// -----

// A matmul and a max reduction read %a. The matmul pads its load with zero and
// the reduction pads its own load with -infinity.
// CHECK-LABEL: func.func @shared_matmul_max_dispatch
//       CHECK: %[[LOAD:.*]] = nv_tensor_ir.load {{.*}} padding <zero> {{.*}} to tensor<4x4xf32>
//       CHECK: nv_tensor_ir.matmul(%[[LOAD]], %{{.*}})
//       CHECK: %[[MAX_LOAD:.*]] = nv_tensor_ir.load {{.*}} padding <neg_inf> {{.*}} to tensor<4x4xf32>
//       CHECK: nv_tensor_ir.reduce(%[[MAX_LOAD]]) <dimensions = [1], reduction_mode = <max>>
nv_tensor_ir.graph @shared_matmul_max(%a: tensor<4x3xf32>, %b: tensor<3x4xf32>)
    -> tensor<4x4xf32> attributes {tile_size = array<i32: 4, 4>} {
  %product = matmul(%a, %b) : (tensor<4x3xf32>, tensor<3x4xf32>) -> tensor<4x4xf32>
  %max = reduce(%a) <dimensions = [1], reduction_mode = <max>>
      : tensor<4x3xf32> -> tensor<4x1xf32>
  %row_max = broadcast %max : tensor<4x1xf32> -> tensor<4x4xf32>
  %result = add %product, %row_max : tensor<4x4xf32>
  results %result : tensor<4x4xf32>
}

// -----

// When a user-defined reduction reads the same SSA tensor in multiple operand
// slots across multiple reduction tiles, the final combiner must receive each
// slot's distinct carried accumulator rather than overwriting IRMapping.
// CHECK-LABEL: func.func @reduce_ud_duplicate_operand_dispatch
//       CHECK: %[[LOOP:.*]]:2 = scf.for {{.*}} -> (tensor<2x128xf32>, tensor<2x128xf32>)
//       CHECK: nv_tensor_ir.reduce_ud(%[[LOOP]]#0, %[[LOOP]]#1)
nv_tensor_ir.graph @reduce_ud_duplicate_operand(%x: tensor<4x256xf32>)
    -> (tensor<4x1xf32>, tensor<4x1xf32>) attributes {tile_size = array<i32: 2>} {
  %sum, %prod = nv_tensor_ir.reduce_ud(%x, %x)
      <dimensions = [1], identity = [0.0 : f32, 1.0 : f32]>
      (%acc0: f32, %acc1: f32, %v0: f32, %v1: f32) {
    %s = arith.addf %acc0, %v0 : f32
    %p = arith.mulf %acc1, %v1 : f32
    nv_tensor_ir.yield %s, %p : f32, f32
  } : tensor<4x256xf32>, tensor<4x256xf32> -> tensor<4x1xf32>, tensor<4x1xf32>
  results %sum, %prod : tensor<4x1xf32>, tensor<4x1xf32>
}

// -----

// When an operand's contracting axes appear in reverse reduction-loop order,
// reshapeContractionMask must transpose the loop-ordered K mask into the
// operand's contracting-axis order before inserting unit non-contracting axes.
// CHECK-LABEL: func.func @permuted_k_mask
//       CHECK: %[[MASK_T:.*]] = nv_tensor_ir.transpose %{{.*}} permutation = [1, 0] : tensor<16x8xi1> -> tensor<8x16xi1>
//       CHECK: %[[MASK_R:.*]] = nv_tensor_ir.reshape %[[MASK_T]] : tensor<8x16xi1> -> tensor<1x8x16xi1>
//       CHECK: %[[MASK_B:.*]] = nv_tensor_ir.broadcast %[[MASK_R]] : tensor<1x8x16xi1> -> tensor<8x8x16xi1>
//       CHECK: nv_tensor_ir.binary_select %[[MASK_B]],
func.func @permuted_k_mask(
    %a: memref<16x15x7xf32>, %b0: memref<8x7x15xf32>, %b1: memref<8x7x15xf32>,
    %out: memref<16x8xf32>) attributes {nv_tensor_ir.bufferized_program} {
  %ta = bufferization.to_tensor %a restrict : memref<16x15x7xf32> to tensor<16x15x7xf32>
  %tb0 = bufferization.to_tensor %b0 restrict : memref<8x7x15xf32> to tensor<8x7x15xf32>
  %tb1 = bufferization.to_tensor %b1 restrict : memref<8x7x15xf32> to tensor<8x7x15xf32>
  %res = nv_tensor_ir.compute(%ta, %tb0, %tb1) <tile_size = [16, 8]>
      : (tensor<16x15x7xf32>, tensor<8x7x15xf32>, tensor<8x7x15xf32>) -> tensor<16x8xf32> {
  ^bb0(%xa: tensor<16x15x7xf32>, %xb0: tensor<8x7x15xf32>, %xb1: tensor<8x7x15xf32>):
    %xb = nv_tensor_ir.add %xb0, %xb1 : tensor<8x7x15xf32>
    %c = nv_tensor_ir.contraction(%xa, %xb)
        maps (m, n, k0, k1) -> (m, k0, k1), (n, k1, k0), (m, n)
        : (tensor<16x15x7xf32>, tensor<8x7x15xf32>) -> tensor<16x8xf32>
    nv_tensor_ir.yield %c : tensor<16x8xf32>
  }
  bufferization.materialize_in_destination %res in writable %out
      : (tensor<16x8xf32>, memref<16x8xf32>) -> ()
  return
}
