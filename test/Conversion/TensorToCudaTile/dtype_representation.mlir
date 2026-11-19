// RUN: split-file %s %t
// RUN: tensor_ir-opt %t/layout.mlir \
// RUN:   -layout-propagation-pipeline="kernel-target=sm_100f bytecode-version=13.3 tile-size=16" \
// RUN:   | FileCheck %t/layout.mlir --check-prefix=LAYOUT
// RUN: tensor_ir-opt %t/layout.mlir \
// RUN:   -layout-propagation-pipeline="kernel-target=sm_103 bytecode-version=13.3 tile-size=16" > /dev/null
// RUN: tensor_ir-opt %t/layout.mlir \
// RUN:   -layout-propagation-pipeline="kernel-target=sm_110 bytecode-version=13.3 tile-size=16" > /dev/null
// RUN: tensor_ir-opt %t/layout.mlir \
// RUN:   -layout-propagation-pipeline="kernel-target=sm_120 bytecode-version=13.3 tile-size=16" > /dev/null
// RUN: tensor_ir-opt %t/layout.mlir \
// RUN:   -layout-propagation-pipeline="kernel-target=sm_121 bytecode-version=13.3 tile-size=16" > /dev/null
// RUN: tensor_ir-opt %t/affine.mlir -materialize-default-strides \
// RUN:   -discover-iteration-space-info \
// RUN:   -convert-tensor-to-cuda-tile="tile-size=16 target-bytecode-version=13.3" \
// RUN:   | FileCheck %t/affine.mlir --check-prefix=AFFINE
// RUN: tensor_ir-opt %t/narrow-compute.mlir \
// RUN:   -layout-propagation-pipeline="kernel-target=sm_100f bytecode-version=13.3 tile-size=64" \
// RUN:   > /dev/null
// RUN: tensor_ir-opt %t/invalid.mlir \
// RUN:   -convert-tensor-to-cuda-tile="target-bytecode-version=13.4" \
// RUN:   -verify-diagnostics=only-expected -split-input-file
// RUN: tensor_ir-opt %t/invalid.mlir \
// RUN:   -layout-propagation-pipeline="kernel-target=sm_100f bytecode-version=13.4 tile-size=16" \
// RUN:   -verify-diagnostics=only-expected -split-input-file
// RUN: tensor_ir-opt %t/affine-fp4.mlir -discover-iteration-space-info \
// RUN:   -convert-tensor-to-cuda-tile="target-bytecode-version=13.3" \
// RUN:   | FileCheck %t/affine-fp4.mlir --check-prefix=AFFINE-FP4
// RUN: tensor_ir-opt %t/odd-fp4.mlir \
// RUN:   -layout-propagation-pipeline="kernel-target=sm_100f bytecode-version=13.3 tile-size=16" \
// RUN:   > /dev/null
// RUN: tensor_ir-opt %t/e4m3.mlir \
// RUN:   -layout-propagation-pipeline="kernel-target=sm_89 bytecode-version=13.1 tile-size=16"
// RUN: tensor_ir-opt %t/e4m3-sm80.mlir \
// RUN:   -layout-propagation-pipeline="kernel-target=sm_80 bytecode-version=13.1 tile-size=16" \
// RUN:   -verify-diagnostics
// RUN: tensor_ir-opt %t/e8m0.mlir \
// RUN:   -layout-propagation-pipeline="kernel-target=sm_100f bytecode-version=13.2 tile-size=16"
// RUN: tensor_ir-opt %t/e8m0-sm90.mlir \
// RUN:   -layout-propagation-pipeline="kernel-target=sm_90 bytecode-version=13.2 tile-size=16" \
// RUN:   -verify-diagnostics
// RUN: tensor_ir-opt %t/e8m0-v13-1.mlir \
// RUN:   -layout-propagation-pipeline="kernel-target=sm_100f bytecode-version=13.1 tile-size=16" \
// RUN:   -verify-diagnostics
// RUN: tensor_ir-opt %t/fp4.mlir \
// RUN:   -layout-propagation-pipeline="kernel-target=sm_100f bytecode-version=13.2 tile-size=16" \
// RUN:   -verify-diagnostics
// RUN: tensor_ir-opt %t/fp4-tile1.mlir \
// RUN:   -layout-propagation-pipeline="kernel-target=sm_100f bytecode-version=13.3 tile-size=1" \
// RUN:   -verify-diagnostics
// RUN: tensor_ir-opt %t/fp4-select.mlir \
// RUN:   -layout-propagation-pipeline="kernel-target=sm_100f bytecode-version=13.3 tile-size=16" \
// RUN:   -verify-diagnostics

//--- layout.mlir

// LAYOUT-LABEL: entry @e4m3
// LAYOUT-SAME: tile<ptr<f8E4M3FN>>
nv_tensor_ir.graph @e4m3(%input: tensor<16xf8E4M3FN>)
    -> tensor<16xf8E4M3FN> {
  results %input : tensor<16xf8E4M3FN>
}

// LAYOUT-LABEL: entry @e5m2
// LAYOUT-SAME: tile<ptr<f8E5M2>>
nv_tensor_ir.graph @e5m2(%input: tensor<16xf8E5M2>)
    -> tensor<16xf8E5M2> {
  results %input : tensor<16xf8E5M2>
}

// LAYOUT-LABEL: entry @e8m0
// LAYOUT-SAME: tile<ptr<f8E8M0FNU>>
// LAYOUT-NOT: ftof
nv_tensor_ir.graph @e8m0(%input: tensor<16xf8E8M0FNU>)
    -> tensor<16xf8E8M0FNU> {
  %identity =
      convert %input : tensor<16xf8E8M0FNU> -> tensor<16xf8E8M0FNU>
  results %identity : tensor<16xf8E8M0FNU>
}

// LAYOUT-LABEL: entry @fp4_compute
// LAYOUT: %[[FP4:.+]] = ftof %{{.*}} : tile<16xf32> -> tile<16xf4E2M1FN>
// LAYOUT: %[[WIDE:.+]] = ftof %[[FP4]] : tile<16xf4E2M1FN> -> tile<16xf32>
nv_tensor_ir.graph @fp4_compute(%input: tensor<16xf32>) -> tensor<16xf32> {
  %fp4 = convert %input : tensor<16xf32> -> tensor<16xf4E2M1FN>
  %output = convert %fp4 : tensor<16xf4E2M1FN> -> tensor<16xf32>
  results %output : tensor<16xf32>
}

//--- affine.mlir

// AFFINE-LABEL: entry @lowp
// AFFINE-SAME: tile<ptr<f8E4M3FN>>
// AFFINE-SAME: tile<ptr<f8E5M2>>
// AFFINE-SAME: tile<ptr<f8E8M0FNU>>
nv_tensor_ir.graph @lowp(
    %e4m3: tensor<16xf8E4M3FN>, %e5m2: tensor<16xf8E5M2>,
    %e8m0: tensor<16xf8E8M0FNU>)
    -> (tensor<16xf8E4M3FN>, tensor<16xf8E5M2>, tensor<16xf8E8M0FNU>) {
  results %e4m3, %e5m2, %e8m0
      : tensor<16xf8E4M3FN>, tensor<16xf8E5M2>, tensor<16xf8E8M0FNU>
}

//--- narrow-compute.mlir

// Low-precision storage dtypes are widened to their compute types by
// tir-expand-ops before CUDA Tile conversion.
nv_tensor_ir.graph @narrow_arithmetic(
    %input: tensor<64xf8E4M3FN>) -> tensor<64xf8E4M3FN> {
  %sum = add %input, %input : tensor<64xf8E4M3FN>
  results %sum : tensor<64xf8E4M3FN>
}

nv_tensor_ir.graph @narrow_expm1(
    %input: tensor<64xf8E4M3FN>) -> tensor<64xf8E4M3FN> {
  %result = expm1 %input : tensor<64xf8E4M3FN>
  results %result : tensor<64xf8E4M3FN>
}

nv_tensor_ir.graph @narrow_log1p(
    %input: tensor<64xf8E4M3FN>) -> tensor<64xf8E4M3FN> {
  %result = log1p %input : tensor<64xf8E4M3FN>
  results %result : tensor<64xf8E4M3FN>
}

nv_tensor_ir.graph @narrow_comparison(
    %input: tensor<64xf8E5M2>) -> tensor<64xi1> {
  %comparison = cmp %input oeq %input : tensor<64xf8E5M2>
  results %comparison : tensor<64xi1>
}

nv_tensor_ir.graph @narrow_reduction(
    %input: tensor<64x16xf8E4M3FN>) -> tensor<64x1xf8E4M3FN> {
  %sum = reduce(%input)<dimensions = [1], reduction_mode = <add>>
      : tensor<64x16xf8E4M3FN> -> tensor<64x1xf8E4M3FN>
  results %sum : tensor<64x1xf8E4M3FN>
}

//--- invalid.mlir

// expected-error @+1 {{CUDA Tile cannot represent element type 'f6E3M2FN' used by graph argument #0}}
nv_tensor_ir.graph @unsupported(
    %input: tensor<16xf6E3M2FN>) -> tensor<16xf6E3M2FN> {
  results %input : tensor<16xf6E3M2FN>
}

// -----

// expected-error @+1 {{CUDA Tile cannot represent rank-0 element type 'f4E2M1FN'}}
nv_tensor_ir.graph @rank_zero_fp4(
    %input: tensor<f4E2M1FN>) -> tensor<f4E2M1FN> {
  results %input : tensor<f4E2M1FN>
}

// -----

nv_tensor_ir.graph @narrow_reduction_arithmetic(
    %input: tensor<4x8xf8E4M3FN>) -> tensor<4x1xf8E4M3FN> {
  %result = reduce_ud(%input)<
      dimensions = [1], identity = [0.0 : f8E4M3FN]>
      (%acc: f8E4M3FN, %value: f8E4M3FN) {
    // expected-error @+1 {{CUDA Tile reduction arithmetic does not support element type 'f8E4M3FN'}}
    %sum = arith.addf %acc, %value : f8E4M3FN
    nv_tensor_ir.yield %sum : f8E4M3FN
  } : tensor<4x8xf8E4M3FN> -> tensor<4x1xf8E4M3FN>
  results %result : tensor<4x1xf8E4M3FN>
}

// -----

nv_tensor_ir.graph @narrow_reduction_comparison(
    %input: tensor<4x8xf8E4M3FN>) -> tensor<4x1xf8E4M3FN> {
  %result = reduce_ud(%input)<
      dimensions = [1], identity = [0.0 : f8E4M3FN]>
      (%acc: f8E4M3FN, %value: f8E4M3FN) {
    // expected-error @+1 {{CUDA Tile comparison does not support element type 'f8E4M3FN'}}
    %same = arith.cmpf oeq, %acc, %value : f8E4M3FN
    %selected = arith.select %same, %acc, %value : f8E4M3FN
    nv_tensor_ir.yield %selected : f8E4M3FN
  } : tensor<4x8xf8E4M3FN> -> tensor<4x1xf8E4M3FN>
  results %result : tensor<4x1xf8E4M3FN>
}

// -----

nv_tensor_ir.graph @reduction_cmpf_false(
    %input: tensor<4x8xf32>) -> tensor<4x1xf32> {
  %result = reduce_ud(%input)<dimensions = [1], identity = [0.0 : f32]>
      (%acc: f32, %value: f32) {
    // expected-error @+1 {{unsupported comparison predicate}}
    %condition = arith.cmpf false, %acc, %value : f32
    %selected = arith.select %condition, %acc, %value : f32
    nv_tensor_ir.yield %selected : f32
  } : tensor<4x8xf32> -> tensor<4x1xf32>
  results %result : tensor<4x1xf32>
}

// -----

nv_tensor_ir.graph @reduction_cmpf_true(
    %input: tensor<4x8xf32>) -> tensor<4x1xf32> {
  %result = reduce_ud(%input)<dimensions = [1], identity = [0.0 : f32]>
      (%acc: f32, %value: f32) {
    // expected-error @+1 {{unsupported comparison predicate}}
    %condition = arith.cmpf true, %acc, %value : f32
    %selected = arith.select %condition, %acc, %value : f32
    nv_tensor_ir.yield %selected : f32
  } : tensor<4x8xf32> -> tensor<4x1xf32>
  results %result : tensor<4x1xf32>
}

// -----

nv_tensor_ir.graph @reduction_cmpf_ord(
    %input: tensor<4x8xf32>) -> tensor<4x1xf32> {
  %result = reduce_ud(%input)<dimensions = [1], identity = [0.0 : f32]>
      (%acc: f32, %value: f32) {
    // expected-error @+1 {{unsupported comparison predicate}}
    %condition = arith.cmpf ord, %acc, %value : f32
    %selected = arith.select %condition, %acc, %value : f32
    nv_tensor_ir.yield %selected : f32
  } : tensor<4x8xf32> -> tensor<4x1xf32>
  results %result : tensor<4x1xf32>
}

// -----

nv_tensor_ir.graph @reduction_cmpf_uno(
    %input: tensor<4x8xf32>) -> tensor<4x1xf32> {
  %result = reduce_ud(%input)<dimensions = [1], identity = [0.0 : f32]>
      (%acc: f32, %value: f32) {
    // expected-error @+1 {{unsupported comparison predicate}}
    %condition = arith.cmpf uno, %acc, %value : f32
    %selected = arith.select %condition, %acc, %value : f32
    nv_tensor_ir.yield %selected : f32
  } : tensor<4x8xf32> -> tensor<4x1xf32>
  results %result : tensor<4x1xf32>
}

// -----

nv_tensor_ir.graph @narrow_to_bool(
    %input: tensor<16xf8E4M3FN>) -> tensor<16xi1> {
  // expected-error @+1 {{unsupported type conversion}}
  %bool = convert %input : tensor<16xf8E4M3FN> -> tensor<16xi1>
  results %bool : tensor<16xi1>
}

// -----

nv_tensor_ir.graph @convert_to_e8m0(
    %input: tensor<16xf32>) -> tensor<16xf8E8M0FNU> {
  // expected-error @+1 {{unsupported type conversion}}
  %e8m0 = convert %input : tensor<16xf32> -> tensor<16xf8E8M0FNU>
  results %e8m0 : tensor<16xf8E8M0FNU>
}

// -----

nv_tensor_ir.graph @iota_e8m0() -> tensor<16xf32> {
  // expected-error @+1 {{unsupported element type}}
  %iota = iota dimension = 0 : tensor<16xf8E8M0FNU>
  %output = convert %iota : tensor<16xf8E8M0FNU> -> tensor<16xf32>
  results %output : tensor<16xf32>
}

// -----

nv_tensor_ir.graph @narrow_matmul(
    %lhs: tensor<16x32xf8E4M3FN>, %rhs: tensor<32x16xf8E4M3FN>)
    -> tensor<16x16xf32> {
  // expected-error @+1 {{unsupported input element types}}
  %product = matmul(%lhs, %rhs)
      : (tensor<16x32xf8E4M3FN>, tensor<32x16xf8E4M3FN>) -> tensor<16x16xf32>
  results %product : tensor<16x16xf32>
}

// -----

nv_tensor_ir.graph @e8m0_matmul_result(
    %lhs: tensor<16x32xf16>, %rhs: tensor<32x16xf16>)
    -> tensor<16x16xf32> {
  // expected-error @+1 {{unsupported result element type}}
  %product = matmul(%lhs, %rhs)
      : (tensor<16x32xf16>, tensor<32x16xf16>) -> tensor<16x16xf8E8M0FNU>
  %output = convert %product
      : tensor<16x16xf8E8M0FNU> -> tensor<16x16xf32>
  results %output : tensor<16x16xf32>
}

// -----

nv_tensor_ir.graph @fp4_memory(
    %input: tensor<16xf4E2M1FN>) -> tensor<16xf4E2M1FN> {
  results %input : tensor<16xf4E2M1FN>
}

//--- affine-fp4.mlir

// AFFINE-FP4-LABEL: entry @fp4_intermediate
// AFFINE-FP4: %[[FP4:.+]] = ftof %{{.*}} : tile<16xf32> -> tile<16xf4E2M1FN>
// AFFINE-FP4: ftof %[[FP4]] : tile<16xf4E2M1FN> -> tile<16xf32>
nv_tensor_ir.graph @fp4_intermediate(
    %input: tensor<16xf32>) -> tensor<16xf32> {
  %fp4 = convert %input : tensor<16xf32> -> tensor<16xf4E2M1FN>
  %output = convert %fp4 : tensor<16xf4E2M1FN> -> tensor<16xf32>
  results %output : tensor<16xf32>
}

//--- odd-fp4.mlir

// Logical tensor extents may be odd when graph tiling selects an even concrete
// FP4 tile.
nv_tensor_ir.graph @odd_fp4(%input: tensor<15xf32>) -> tensor<15xf32> {
  %fp4 = convert %input : tensor<15xf32> -> tensor<15xf4E2M1FN>
  %output = convert %fp4 : tensor<15xf4E2M1FN> -> tensor<15xf32>
  results %output : tensor<15xf32>
}

//--- e4m3.mlir

nv_tensor_ir.graph @fp8(
    %e4m3: tensor<16xf8E4M3FN>) -> tensor<16xf8E4M3FN> {
  results %e4m3 : tensor<16xf8E4M3FN>
}

nv_tensor_ir.graph @e5m2(
    %input: tensor<16xf8E5M2>) -> tensor<16xf8E5M2> {
  results %input : tensor<16xf8E5M2>
}

//--- e4m3-sm80.mlir

// expected-error @+1 {{CUDA Tile target sm_80 does not support element type 'f8E4M3FN'}}
nv_tensor_ir.graph @fp8(
    %e4m3: tensor<16xf8E4M3FN>) -> tensor<16xf8E4M3FN> {
  results %e4m3 : tensor<16xf8E4M3FN>
}

//--- e8m0.mlir

nv_tensor_ir.graph @e8m0(
    %input: tensor<16xf8E8M0FNU>) -> tensor<16xf8E8M0FNU> {
  results %input : tensor<16xf8E8M0FNU>
}

//--- e8m0-sm90.mlir

// expected-error @+1 {{CUDA Tile target sm_90 does not support element type 'f8E8M0FNU'}}
nv_tensor_ir.graph @e8m0(
    %input: tensor<16xf8E8M0FNU>) -> tensor<16xf8E8M0FNU> {
  results %input : tensor<16xf8E8M0FNU>
}

//--- e8m0-v13-1.mlir

// expected-error @+1 {{element type 'f8E8M0FNU' requires CUDA Tile bytecode version 13.2}}
nv_tensor_ir.graph @e8m0(
    %input: tensor<16xf8E8M0FNU>) -> tensor<16xf8E8M0FNU> {
  results %input : tensor<16xf8E8M0FNU>
}

//--- fp4.mlir

nv_tensor_ir.graph @fp4(%input: tensor<16xf32>) -> tensor<16xf32> {
  // expected-error @+1 {{element type 'f4E2M1FN' requires CUDA Tile bytecode version 13.3}}
  %narrow = convert %input : tensor<16xf32> -> tensor<16xf4E2M1FN>
  %output = convert %narrow : tensor<16xf4E2M1FN> -> tensor<16xf32>
  results %output : tensor<16xf32>
}

//--- fp4-tile1.mlir

nv_tensor_ir.graph @fp4_tile1(%input: tensor<16xf32>) -> tensor<16xf32> {
  // expected-error @+1 {{CUDA Tile cannot represent odd-element type 'f4E2M1FN'}}
  %narrow = convert %input : tensor<16xf32> -> tensor<16xf4E2M1FN>
  %output = convert %narrow : tensor<16xf4E2M1FN> -> tensor<16xf32>
  results %output : tensor<16xf32>
}

//--- fp4-select.mlir

nv_tensor_ir.graph @fp4_select(
    %selector: tensor<16xi1>, %input: tensor<16xf32>) -> tensor<16xf32> {
  %fp4 = convert %input : tensor<16xf32> -> tensor<16xf4E2M1FN>
  // expected-error @+1 {{unsupported element type}}
  %selected = binary_select %selector, %fp4, %fp4 : tensor<16xf4E2M1FN>
  %output = convert %selected : tensor<16xf4E2M1FN> -> tensor<16xf32>
  results %output : tensor<16xf32>
}
