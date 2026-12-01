// RUN: tensor_ir-opt %s --pass-pipeline='builtin.module(nv_tensor_ir.graph( \
// RUN:    tir-decompose-reshape, materialize-default-strides, \
// RUN:    tir-expand-ops, \
// RUN:    tile-selection), \
// RUN:    tir-bufferize, \
// RUN:    func.func(tir-form-grid{reduction-tile-size=128}))' \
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

// tir-expand-ops squares the input, so each zero-padded chunk is squared, the
// squares are summed, and the square root is applied once.

// CHECK-LABEL: func.func @large_norm2_dispatch
// CHECK: %[[LOOP:.*]] = scf.for
// CHECK:   %[[TILE:.*]] = nv_tensor_ir.load {{.*}}padding <zero>
// CHECK:   %[[SQUARE:.*]] = nv_tensor_ir.mul %[[TILE]], %[[TILE]]
// CHECK:   nv_tensor_ir.add {{.*}}, %[[SQUARE]]
// CHECK: %[[SUM:.*]] = nv_tensor_ir.reduce(%[[LOOP]]) <dimensions = [1], reduction_mode = <add>>
// CHECK: %[[ROWS:.*]] = nv_tensor_ir.reshape %[[SUM]] : tensor<32x1xf32> -> tensor<32xf32>
// CHECK: %[[ROOT:.*]] = nv_tensor_ir.sqrt %[[ROWS]]
// CHECK: nv_tensor_ir.store %[[ROOT]],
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
// CHECK: %[[ROWS:.*]] = nv_tensor_ir.reshape %[[SUM]] : tensor<32x1xf32> -> tensor<32xf32>
// CHECK: %[[DIVISOR:.*]] = nv_tensor_ir.constant dense<1.024000e+03>
// CHECK: %[[AVERAGE:.*]] = nv_tensor_ir.div %[[ROWS]], %[[DIVISOR]]
// CHECK: nv_tensor_ir.store %[[AVERAGE]],
nv_tensor_ir.graph @large_avg(%input: tensor<64x1024xf32>)
    -> tensor<64x1xf32> attributes {tile_size = array<i32: 32>} {
  %result = reduce(%input) <dimensions = [1], reduction_mode = <avg>>
      : tensor<64x1024xf32> -> tensor<64x1xf32>
  results %result : tensor<64x1xf32>
}

// -----

// A single zero-padded strip still uses the logical extent as the divisor.
// CHECK-LABEL: func.func @tail_avg_dispatch
// CHECK-NOT: scf.for %
// CHECK: %[[TILE:.*]] = nv_tensor_ir.load {{.*}} padding <zero> {{.*}} to tensor<32x128xf32>
// CHECK: %[[SUM:.*]] = nv_tensor_ir.reduce(%[[TILE]]) <dimensions = [1], reduction_mode = <add>>
// CHECK: %[[ROWS:.*]] = nv_tensor_ir.reshape %[[SUM]] : tensor<32x1xf32> -> tensor<32xf32>
// CHECK: %[[DIVISOR:.*]] = nv_tensor_ir.constant dense<1.000000e+02>
// CHECK: %[[AVERAGE:.*]] = nv_tensor_ir.div %[[ROWS]], %[[DIVISOR]]
// CHECK: nv_tensor_ir.store %[[AVERAGE]],
nv_tensor_ir.graph @tail_avg(%input: tensor<64x100xf32>)
    -> tensor<64x1xf32> attributes {tile_size = array<i32: 32>} {
  %result = reduce(%input) <dimensions = [1], reduction_mode = <avg>>
      : tensor<64x100xf32> -> tensor<64x1xf32>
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
//       CHECK: %[[FLAT:.*]] = nv_tensor_ir.reshape %[[RESULT]]
//       CHECK: %[[OUTPUT_VIEW:.*]] = memref.reinterpret_cast %[[OUTPUT]]
//       CHECK: nv_tensor_ir.store %[[FLAT]], %[[OUTPUT_VIEW]]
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
//       CHECK: %[[FLAT:.*]] = nv_tensor_ir.reshape %[[RESULT]]
//       CHECK: %[[OUTPUT_VIEW:.*]] = memref.reinterpret_cast %[[OUTPUT]]
//       CHECK: nv_tensor_ir.store %[[FLAT]], %[[OUTPUT_VIEW]]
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
//       CHECK: %[[LOAD:.*]] = nv_tensor_ir.load %[[INPUT]] tile_indices [%{{.*}}, %[[K]]], {{.*}}to tensor<4x128xsi32>
//       CHECK: %[[CONVERT:.*]] = nv_tensor_ir.convert %[[LOAD]] : tensor<4x128xsi32> -> tensor<4x128xf32>
//       CHECK: %[[TILE_SIZE:.*]] = arith.constant 128 : index
//       CHECK: %[[OFFSET:.*]] = arith.muli %[[K]], %[[TILE_SIZE]] : index
//       CHECK: %[[INDEX:.*]] = arith.index_cast %[[OFFSET]] : index to i32
//       CHECK: %[[UNSIGNED:.*]] = builtin.unrealized_conversion_cast %[[INDEX]] : i32 to ui32
//       CHECK: %[[BASE:.*]] = nv_tensor_ir.splat %[[UNSIGNED]] : tensor<128xui32>
//       CHECK: %[[LANE:.*]] = nv_tensor_ir.iota dimension = 0 : tensor<128xui32>
//       CHECK: %[[COORD:.*]] = nv_tensor_ir.add %[[BASE]], %[[LANE]]
//       CHECK: %[[BOUND:.*]] = nv_tensor_ir.constant dense<129> : tensor<128xui32>
//       CHECK: %[[VALID:.*]] = nv_tensor_ir.cmp %[[COORD]] lt %[[BOUND]]
//       CHECK: %[[ROW_MASK:.*]] = nv_tensor_ir.reshape %[[VALID]] : tensor<128xi1> -> tensor<1x128xi1>
//       CHECK: %[[MASK:.*]] = nv_tensor_ir.broadcast %[[ROW_MASK]] : tensor<1x128xi1> -> tensor<4x128xi1>
//       CHECK: %[[NEUTRAL:.*]] = nv_tensor_ir.constant dense<0xFF800000> : tensor<4x128xf32>
//       CHECK: %[[MASKED:.*]] = nv_tensor_ir.binary_select %[[MASK]], %[[CONVERT]], %[[NEUTRAL]]
//       CHECK: %[[MAX:.*]] = nv_tensor_ir.max %[[ACC]], %[[MASKED]]
//       CHECK: scf.yield %[[MAX]]
//       CHECK: %[[RESULT:.*]] = nv_tensor_ir.reduce(%[[LOOP]]) <dimensions = [1], reduction_mode = <max>>
//       CHECK: %[[FLAT:.*]] = nv_tensor_ir.reshape %[[RESULT]]
//       CHECK: %[[OUTPUT_VIEW:.*]] = memref.reinterpret_cast %[[OUTPUT]]
//       CHECK: nv_tensor_ir.store %[[FLAT]], %[[OUTPUT_VIEW]]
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
//       CHECK: %[[INPUT_VIEW:.*]] = memref.reinterpret_cast %[[INPUT]]
//       CHECK: %[[LOAD:.*]] = nv_tensor_ir.load %[[INPUT_VIEW]] tile_indices [%{{.*}}], {{.*}}to tensor<4xf32>
//       CHECK: %[[COLUMN:.*]] = nv_tensor_ir.reshape %[[LOAD]] : tensor<4xf32> -> tensor<4x1xf32>
//       CHECK: %[[WIDE:.*]] = nv_tensor_ir.broadcast %[[COLUMN]] : tensor<4x1xf32> -> tensor<4x128xf32>
//       CHECK: %[[ORIGIN:.*]] = arith.muli %[[K]], %{{.*}} : index
//       CHECK: %[[ORIGIN_I32:.*]] = arith.index_cast %[[ORIGIN]] : index to i32
//       CHECK: %[[ORIGIN_U32:.*]] = builtin.unrealized_conversion_cast %[[ORIGIN_I32]] : i32 to ui32
//       CHECK: %[[ORIGINS:.*]] = nv_tensor_ir.splat %[[ORIGIN_U32]] : tensor<128xui32>
//       CHECK: %[[LANES:.*]] = nv_tensor_ir.iota dimension = 0 : tensor<128xui32>
//       CHECK: %[[COORDS:.*]] = nv_tensor_ir.add %[[ORIGINS]], %[[LANES]] : tensor<128xui32>
//       CHECK: %[[BOUND:.*]] = nv_tensor_ir.constant dense<129> : tensor<128xui32>
//       CHECK: %[[VALID:.*]] = nv_tensor_ir.cmp %[[COORDS]] lt %[[BOUND]]
//       CHECK: %[[ROW_MASK:.*]] = nv_tensor_ir.reshape %[[VALID]] : tensor<128xi1> -> tensor<1x128xi1>
//       CHECK: %[[MASK:.*]] = nv_tensor_ir.broadcast %[[ROW_MASK]] : tensor<1x128xi1> -> tensor<4x128xi1>
//       CHECK: %[[ZERO:.*]] = nv_tensor_ir.constant dense<0.000000e+00> : tensor<4x128xf32>
//       CHECK: %[[MASKED:.*]] = nv_tensor_ir.binary_select %[[MASK]], %[[WIDE]], %[[ZERO]]
//       CHECK: %[[SUM:.*]] = nv_tensor_ir.add %[[ACC]], %[[MASKED]]
//       CHECK: scf.yield %[[SUM]]
//       CHECK: %[[RESULT:.*]] = nv_tensor_ir.reduce(%[[LOOP]]) <dimensions = [1], reduction_mode = <add>>
//       CHECK: %[[FLAT:.*]] = nv_tensor_ir.reshape %[[RESULT]]
//       CHECK: %[[OUTPUT_VIEW:.*]] = memref.reinterpret_cast %[[OUTPUT]]
//       CHECK: nv_tensor_ir.store %[[FLAT]], %[[OUTPUT_VIEW]]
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
//       CHECK: %[[LLOAD:.*]] = nv_tensor_ir.load %[[LHS]] tile_indices [%{{.*}}, %[[K]]], {{.*}}padding <zero>
//  CHECK-SAME: to tensor<4x128xf16>
//       CHECK: %[[LEFT:.*]] = nv_tensor_ir.convert %[[LLOAD]] : tensor<4x128xf16> -> tensor<4x128xf32>
//       CHECK: %[[RHS_VIEW:.*]] = memref.reinterpret_cast %[[RHS]]
//       CHECK: %[[RLOAD:.*]] = nv_tensor_ir.load %[[RHS_VIEW]] tile_indices [%[[K]], %{{.*}}], {{.*}}to tensor<128x4xf16>
//       CHECK: %[[RIGHT:.*]] = nv_tensor_ir.convert %[[RLOAD]] : tensor<128x4xf16> -> tensor<128x4xf32>
//       CHECK: %[[EXP:.*]] = nv_tensor_ir.exp %[[RIGHT]]
//       CHECK: %[[ORIGIN:.*]] = arith.muli %[[K]], %{{.*}} : index
//       CHECK: %[[ORIGIN_I32:.*]] = arith.index_cast %[[ORIGIN]] : index to i32
//       CHECK: %[[ORIGIN_U32:.*]] = builtin.unrealized_conversion_cast %[[ORIGIN_I32]] : i32 to ui32
//       CHECK: %[[ORIGINS:.*]] = nv_tensor_ir.splat %[[ORIGIN_U32]] : tensor<128xui32>
//       CHECK: %[[LANES:.*]] = nv_tensor_ir.iota dimension = 0 : tensor<128xui32>
//       CHECK: %[[COORDS:.*]] = nv_tensor_ir.add %[[ORIGINS]], %[[LANES]] : tensor<128xui32>
//       CHECK: %[[BOUND:.*]] = nv_tensor_ir.constant dense<129> : tensor<128xui32>
//       CHECK: %[[VALID:.*]] = nv_tensor_ir.cmp %[[COORDS]] lt %[[BOUND]]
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

// The reduction reads %shared, which also feeds %dx, through a transposed
// layout. Each strip computes %shared in the layout of %dx and transposes it,
// so the producer keeps one access pattern. %x feeds only the reduction and
// is loaded in the transposed layout.
// CHECK-LABEL: func.func @strip_mined_transposed_producer_dispatch
//  CHECK-SAME: (%[[Z_ARG:[^:]+]]: memref<2x256x16xf32, {{[^%]*}}, %[[DOUT_ARG:[^:]+]]: memref<2x256x16xf32, {{[^%]*}}, %[[X_ARG:[^:]+]]: memref<2x256x16xf32,
//       CHECK: scf.for %[[K:[^ ]+]] = {{.*}} -> (tensor<1x16x128xf32>) {
//       CHECK:   %[[DOUT:.*]] = nv_tensor_ir.load %[[DOUT_ARG]] tile_indices [%{{.*}}, %[[K]], 0], {{.*}} to tensor<1x128x16xf32>
//       CHECK:   %[[Z:.*]] = nv_tensor_ir.load %[[Z_ARG]] tile_indices [%{{.*}}, %[[K]], 0], {{.*}} to tensor<1x128x16xf32>
//       CHECK:   %[[EXP:.*]] = nv_tensor_ir.exp %[[Z]] : tensor<1x128x16xf32>
//       CHECK:   %[[SHARED:.*]] = nv_tensor_ir.mul %[[DOUT]], %[[EXP]] : tensor<1x128x16xf32>
//       CHECK:   %[[TRANSPOSED:.*]] = nv_tensor_ir.transpose %[[SHARED]] permutation = [0, 2, 1] : tensor<1x128x16xf32> -> tensor<1x16x128xf32>
//       CHECK:   %[[X_VIEW:.*]] = memref.reinterpret_cast %[[X_ARG]]
//  CHECK-SAME:     strides: [4096, 1, 16]
//       CHECK:   %[[X:.*]] = nv_tensor_ir.load %[[X_VIEW]] tile_indices [%{{.*}}, 0, %[[K]]], {{.*}} to tensor<1x16x128xf32>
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

// A contracting domain that fits in one tile stays loop-free.
// CHECK-LABEL: func.func @small_matmul_dispatch
// CHECK: scf.forall
// CHECK-NOT: scf.for %
// CHECK: %[[LHS:.*]] = nv_tensor_ir.load {{.*}} to tensor<32x64xf32>
// CHECK: %[[RHS:.*]] = nv_tensor_ir.load {{.*}} to tensor<64x16xf32>
// CHECK: %[[RESULT:.*]] = nv_tensor_ir.matmul(%[[LHS]], %[[RHS]])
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
// grid formation. Each strip offsets the column iota by its strip origin.
// CHECK-LABEL: func.func @causal_mask_dispatch
// CHECK: %[[LOOP:.*]] = scf.for %[[K:[^ ]+]] = {{.*}} iter_args(%[[ACC:[^ ]+]] = {{.*}})
// CHECK: %[[ROWS:.*]] = arith.uitofp {{.*}} : tensor<32x128xi32> to tensor<32x128xf32>
// CHECK: %[[LOCAL:.*]] = nv_tensor_ir.iota dimension = 1 : tensor<32x128xui32>
// CHECK: %[[EXTENT:.*]] = arith.constant 128 : index
// CHECK: %[[OFFSET:.*]] = arith.muli %[[K]], %[[EXTENT]] : index
// CHECK: %[[ORIGIN:.*]] = arith.addi %{{.*}}, %[[OFFSET]] : index
// CHECK: %[[INDEX:.*]] = arith.index_cast %[[ORIGIN]] : index to i32
// CHECK: %[[UNSIGNED:.*]] = builtin.unrealized_conversion_cast %[[INDEX]] : i32 to ui32
// CHECK: %[[OFFSET_SPLAT:.*]] = nv_tensor_ir.splat %[[UNSIGNED]] : tensor<32x128xui32>
// CHECK: %[[GLOBAL:.*]] = nv_tensor_ir.add %[[LOCAL]], %[[OFFSET_SPLAT]] : tensor<32x128xui32>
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

// -----

// A splat producer is rematerialized at strip shape inside the loop.
// CHECK-LABEL: func.func @splat_reduction_dispatch(
// CHECK-SAME: %[[VALUE:[^:]+]]: f32
// CHECK: scf.for
// CHECK:   %[[SPLAT:.*]] = nv_tensor_ir.splat %[[VALUE]] : tensor<1x128xf32>
// CHECK:   nv_tensor_ir.add {{.*}}, %[[SPLAT]] : tensor<1x128xf32>
// CHECK:   scf.yield
// CHECK: nv_tensor_ir.reduce
nv_tensor_ir.graph @splat_reduction(%value: f32) -> tensor<1xf32>
    attributes {tile_size = array<i32: 1>} {
  %splat = splat %value : tensor<1024xf32>
  %result = reduce(%splat) <dimensions = [0], reduction_mode = <add>>
      : tensor<1024xf32> -> tensor<1xf32>
  results %result : tensor<1xf32>
}

// -----

// CHECK-LABEL: func.func @splat_matmul_dispatch(
// CHECK-SAME: %[[VALUE:[^:]+]]: f32
// CHECK: scf.for
// CHECK:   %[[SPLAT:.*]] = nv_tensor_ir.splat %[[VALUE]] : tensor<16x128xf32>
// CHECK:   %[[LOAD:.*]] = nv_tensor_ir.load {{.*}} to tensor<128x16xf32>
// CHECK:   nv_tensor_ir.matmul(%[[SPLAT]], %[[LOAD]]) accum
// CHECK:   scf.yield
nv_tensor_ir.graph @splat_matmul(%value: f32, %input: tensor<1024x16xf32>)
    -> tensor<16x16xf32> attributes {tile_size = array<i32: 16, 16>} {
  %splat = splat %value : tensor<16x1024xf32>
  %result = matmul(%splat, %input)
      : (tensor<16x1024xf32>, tensor<1024x16xf32>) -> tensor<16x16xf32>
  results %result : tensor<16x16xf32>
}

// -----

// The 3-element contraction fits one padded strip, so both reductions share
// one load. The first reduction pads it with its identity; the second has a
// different identity and masks the strip instead.
// CHECK-LABEL: func.func @shared_max_min_dispatch
//       CHECK: %[[LOAD:.*]] = nv_tensor_ir.load {{.*}} padding <neg_inf> {{.*}} to tensor<4x4xf32>
//       CHECK: nv_tensor_ir.reduce(%[[LOAD]]) <dimensions = [1], reduction_mode = <max>>
//       CHECK: %[[MASK:.*]] = nv_tensor_ir.broadcast {{.*}} : tensor<1x4xi1> -> tensor<4x4xi1>
//       CHECK: %[[POS_INF:.*]] = nv_tensor_ir.constant dense<0x7F800000> : tensor<4x4xf32>
//       CHECK: %[[MASKED:.*]] = nv_tensor_ir.binary_select %[[MASK]], %[[LOAD]], %[[POS_INF]]
//       CHECK: nv_tensor_ir.reduce(%[[MASKED]]) <dimensions = [1], reduction_mode = <min>>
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
//       CHECK: %[[LOAD:.*]] = nv_tensor_ir.load {{.*}} padding <pos_inf> {{.*}} to tensor<4x4xf32>
//       CHECK: nv_tensor_ir.reduce(%[[LOAD]]) <dimensions = [1], reduction_mode = <min>>
//       CHECK: %[[MASK:.*]] = nv_tensor_ir.broadcast {{.*}} : tensor<1x4xi1> -> tensor<4x4xi1>
//       CHECK: %[[NEG_INF:.*]] = nv_tensor_ir.constant dense<0xFF800000> : tensor<4x4xf32>
//       CHECK: %[[MASKED:.*]] = nv_tensor_ir.binary_select %[[MASK]], %[[LOAD]], %[[NEG_INF]]
//       CHECK: nv_tensor_ir.reduce(%[[MASKED]]) <dimensions = [1], reduction_mode = <max>>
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

// A matmul and a max reduction share the load of %a. The matmul pads it with
// zero, so the reduction masks the strip with -infinity.
// CHECK-LABEL: func.func @shared_matmul_max_dispatch
//       CHECK: %[[LOAD:.*]] = nv_tensor_ir.load {{.*}} padding <zero> {{.*}} to tensor<4x4xf32>
//       CHECK: nv_tensor_ir.matmul(%[[LOAD]], %{{.*}})
//       CHECK: %[[MASK:.*]] = nv_tensor_ir.broadcast {{.*}} : tensor<1x4xi1> -> tensor<4x4xi1>
//       CHECK: %[[NEG_INF:.*]] = nv_tensor_ir.constant dense<0xFF800000> : tensor<4x4xf32>
//       CHECK: %[[MASKED:.*]] = nv_tensor_ir.binary_select %[[MASK]], %[[LOAD]], %[[NEG_INF]]
//       CHECK: nv_tensor_ir.reduce(%[[MASKED]]) <dimensions = [1], reduction_mode = <max>>
nv_tensor_ir.graph @shared_matmul_max(%a: tensor<4x3xf32>, %b: tensor<3x4xf32>)
    -> tensor<4x4xf32> attributes {tile_size = array<i32: 4, 4>} {
  %product = matmul(%a, %b) : (tensor<4x3xf32>, tensor<3x4xf32>) -> tensor<4x4xf32>
  %max = reduce(%a) <dimensions = [1], reduction_mode = <max>>
      : tensor<4x3xf32> -> tensor<4x1xf32>
  %row_max = broadcast %max : tensor<4x1xf32> -> tensor<4x4xf32>
  %result = add %product, %row_max : tensor<4x4xf32>
  results %result : tensor<4x4xf32>
}
