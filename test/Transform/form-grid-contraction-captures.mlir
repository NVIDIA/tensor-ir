// RUN: tensor_ir-opt %s --pass-pipeline='builtin.module(nv_tensor_ir.graph( \
// RUN:    materialize-default-strides, \
// RUN:    tile-selection), \
// RUN:    tir-bufferize, \
// RUN:    func.func(tir-form-grid{reduction-tile-size=4}))' \
// RUN:   --split-input-file | FileCheck %s
// RUN: tensor_ir-opt %s --pass-pipeline='builtin.module(nv_tensor_ir.graph( \
// RUN:    canonicalize, \
// RUN:    materialize-default-strides, \
// RUN:    tile-selection), \
// RUN:    tir-bufferize, \
// RUN:    func.func(tir-form-grid{reduction-tile-size=4}))' \
// RUN:   --split-input-file | FileCheck %s

// A scalar constant captured by the combiner must become a tensor constant.
// CHECK-LABEL: func.func @captured_float_dispatch
// CHECK: scf.for
// CHECK: %[[ZERO:.*]] = arith.constant {{.*}}dense<0.000000e+00> : tensor<1x4xf32>
// CHECK: %[[SUM:.*]] = arith.addf {{.*}} : tensor<1x4xf32>
// CHECK: %[[MAX:.*]] = arith.maximumf %[[SUM]], %[[ZERO]] : tensor<1x4xf32>
// CHECK: scf.yield %[[MAX]] : tensor<1x4xf32>
nv_tensor_ir.graph @captured_float(%input: tensor<8xf32>) -> tensor<1xf32>
    attributes {tile_size = array<i32: 1>} {
  %zero = arith.constant 0.0 : f32
  %result = reduce_ud(%input) <dimensions = [0], identity = [0.0 : f32]>
      (%lhs: f32, %rhs: f32) {
    %sum = arith.addf %lhs, %rhs : f32
    %max = arith.maximumf %sum, %zero : f32
    nv_tensor_ir.yield %max : f32
  } : tensor<8xf32> -> tensor<1xf32>
  results %result : tensor<1xf32>
}

// -----

// Canonicalization can hoist a body-local integer constant before tiling.
// CHECK-LABEL: func.func @hoisted_integer_dispatch
// CHECK: scf.for
// CHECK: %[[ZERO:.*]] = arith.constant {{.*}}dense<0> : tensor<1x4xi32>
// CHECK: %[[SUM:.*]] = arith.addi {{.*}} : tensor<1x4xi32>
// CHECK: %[[MAX:.*]] = arith.maxsi %[[SUM]], %[[ZERO]] : tensor<1x4xi32>
nv_tensor_ir.graph @hoisted_integer(%input: tensor<8xsi32>) -> tensor<1xsi32>
    attributes {tile_size = array<i32: 1>} {
  %result = reduce_ud(%input) <dimensions = [0], identity = [0 : si32]>
      (%lhs: i32, %rhs: i32) {
    %zero = arith.constant 0 : i32
    %sum = arith.addi %lhs, %rhs : i32
    %max = arith.maxsi %sum, %zero : i32
    nv_tensor_ir.yield %max : i32
  } : tensor<8xsi32> -> tensor<1xsi32>
  results %result : tensor<1xsi32>
}

// -----

// Captures used only by the terminator also need to be mapped.
// CHECK-LABEL: func.func @yield_capture_dispatch
// CHECK: scf.for
// CHECK: %[[ZERO:.*]] = arith.constant {{.*}}dense<0.000000e+00> : tensor<1x4xf32>
// CHECK: scf.yield %[[ZERO]] : tensor<1x4xf32>
nv_tensor_ir.graph @yield_capture(%input: tensor<8xf32>) -> tensor<1xf32>
    attributes {tile_size = array<i32: 1>} {
  %zero = arith.constant 0.0 : f32
  %result = reduce_ud(%input) <dimensions = [0], identity = [0.0 : f32]>
      (%lhs: f32, %rhs: f32) {
    nv_tensor_ir.yield %zero : f32
  } : tensor<8xf32> -> tensor<1xf32>
  results %result : tensor<1xf32>
}

// -----

// Nonconstant captures must be broadcast without cloning their producers.
// CHECK-LABEL: func.func @scalar_capture_dispatch
// CHECK-SAME: %[[SCALAR:[^:]+]]: f32
// CHECK: scf.for
// CHECK: %[[SPLAT:.*]] = nv_tensor_ir.splat %[[SCALAR]] : tensor<1x4xf32>
// CHECK: arith.maximumf {{.*}}, %[[SPLAT]] : tensor<1x4xf32>
nv_tensor_ir.graph @scalar_capture(%scalar: f32, %input: tensor<8xf32>) -> tensor<1xf32>
    attributes {tile_size = array<i32: 1>} {
  %result = reduce_ud(%input) <dimensions = [0], identity = [0.0 : f32]>
      (%lhs: f32, %rhs: f32) {
    %sum = arith.addf %lhs, %rhs : f32
    %max = arith.maximumf %sum, %scalar : f32
    nv_tensor_ir.yield %max : f32
  } : tensor<8xf32> -> tensor<1xf32>
  results %result : tensor<1xf32>
}

// -----

// Scalar arith integers are signless; TensorIR splats need signedness bridges.
// CHECK-LABEL: func.func @integer_capture_dispatch
// CHECK-SAME: %[[SCALAR:[^:]+]]: i32
// CHECK: scf.for
// CHECK: %[[SIGNED:.*]] = builtin.unrealized_conversion_cast %[[SCALAR]] : i32 to si32
// CHECK: %[[SPLAT:.*]] = nv_tensor_ir.splat %[[SIGNED]] : tensor<1x4xsi32>
// CHECK: %[[SIGNLESS:.*]] = builtin.unrealized_conversion_cast %[[SPLAT]] : tensor<1x4xsi32> to tensor<1x4xi32>
// CHECK: arith.maxsi {{.*}}, %[[SIGNLESS]] : tensor<1x4xi32>
nv_tensor_ir.graph @integer_capture(%scalar: i32, %input: tensor<8xsi32>) -> tensor<1xsi32>
    attributes {tile_size = array<i32: 1>} {
  %result = reduce_ud(%input) <dimensions = [0], identity = [0 : si32]>
      (%lhs: i32, %rhs: i32) {
    %sum = arith.addi %lhs, %rhs : i32
    %max = arith.maxsi %sum, %scalar : i32
    nv_tensor_ir.yield %max : i32
  } : tensor<8xsi32> -> tensor<1xsi32>
  results %result : tensor<1xsi32>
}
