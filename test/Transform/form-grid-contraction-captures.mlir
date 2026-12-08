// RUN: tensor_ir-opt %s --split-input-file \
// RUN:   --pass-pipeline='builtin.module(nv_tensor_ir.graph(materialize-default-strides),tir-bufferize,func.func(tir-normalize,tile-selection,tir-form-grid{reduction-tile-size=256}))' \
// RUN:   | FileCheck %s --check-prefix=WHOLE \
// RUN:   --implicit-check-not=nv_tensor_ir.dim
// RUN: tensor_ir-opt %s --split-input-file --layout-propagation-pipeline | FileCheck %s --check-prefix=LOWERED
// RUN: tensor_ir-opt %s --split-input-file \
// RUN:   --pass-pipeline='builtin.module(nv_tensor_ir.graph(materialize-default-strides),tir-bufferize,func.func(tir-normalize,tile-selection,tir-form-grid{reduction-tile-size=4}))' \
// RUN:   | FileCheck %s
// RUN: tensor_ir-opt %s --split-input-file \
// RUN:   --pass-pipeline='builtin.module(nv_tensor_ir.graph(canonicalize,materialize-default-strides),tir-bufferize,func.func(tir-normalize,tile-selection,tir-form-grid{reduction-tile-size=4}))' \
// RUN:   | FileCheck %s

// A scalar constant captured by the combiner must become a tensor constant.
// CHECK-LABEL: func.func @captured_float
nv_tensor_ir.graph @captured_float() -> tensor<1xf32> attributes {tile_size = array<i32: 1>} {
  %zero = arith.constant 0.0 : f32
  %input = nv_tensor_ir.constant dense<1.0> : tensor<8xf32>
  // CHECK: scf.for %
  // CHECK: %[[ZERO:.*]] = arith.constant {{.*}}dense<0.000000e+00> : tensor<4xf32>
  // CHECK: %[[SUM:.*]] = arith.addf {{.*}} : tensor<4xf32>
  // CHECK: %[[MAX:.*]] = arith.maximumf %[[SUM]], %[[ZERO]] : tensor<4xf32>
  // CHECK: scf.yield %[[MAX]] : tensor<4xf32>
  %result = nv_tensor_ir.reduce_ud(%input) <dimensions = [0], identity = [0.0 : f32]>
      (%lhs: f32, %rhs: f32) {
    %sum = arith.addf %lhs, %rhs : f32
    %max = arith.maximumf %sum, %zero : f32
    nv_tensor_ir.yield %max : f32
  } : tensor<8xf32> -> tensor<1xf32>
  results %result : tensor<1xf32>
}

// -----

// Canonicalization can hoist a body-local integer constant before tiling.
// CHECK-LABEL: func.func @hoisted_integer
nv_tensor_ir.graph @hoisted_integer() -> tensor<1xsi32> attributes {tile_size = array<i32: 1>} {
  %input = nv_tensor_ir.constant dense<1> : tensor<8xsi32>
  // CHECK: scf.for %
  // CHECK: %[[ZERO:.*]] = arith.constant {{.*}}dense<0> : tensor<4xi32>
  // CHECK: %[[SUM:.*]] = arith.addi {{.*}} : tensor<4xi32>
  // CHECK: %[[MAX:.*]] = arith.maxsi %[[SUM]], %[[ZERO]] : tensor<4xi32>
  %result = nv_tensor_ir.reduce_ud(%input) <dimensions = [0], identity = [0 : si32]>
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
// CHECK-LABEL: func.func @yield_capture
nv_tensor_ir.graph @yield_capture() -> tensor<1xf32> attributes {tile_size = array<i32: 1>} {
  %zero = arith.constant 0.0 : f32
  %input = nv_tensor_ir.constant dense<0.0> : tensor<8xf32>
  // CHECK: scf.for %
  // CHECK: %[[ZERO:.*]] = arith.constant {{.*}}dense<0.000000e+00> : tensor<4xf32>
  // CHECK: scf.yield %[[ZERO]] : tensor<4xf32>
  %result = nv_tensor_ir.reduce_ud(%input) <dimensions = [0], identity = [0.0 : f32]>
      (%lhs: f32, %rhs: f32) {
    nv_tensor_ir.yield %zero : f32
  } : tensor<8xf32> -> tensor<1xf32>
  results %result : tensor<1xf32>
}

// -----

// Nonconstant captures must be broadcast without cloning their producers.
// CHECK-LABEL: func.func @scalar_capture
// CHECK-SAME: %[[SCALAR:.*]]: f32
nv_tensor_ir.graph @scalar_capture(%scalar: f32) -> tensor<1xf32> attributes {tile_size = array<i32: 1>} {
  %input = nv_tensor_ir.constant dense<1.0> : tensor<8xf32>
  // CHECK: scf.for %
  // CHECK: %[[SPLAT:.*]] = nv_tensor_ir.splat %[[SCALAR]] : tensor<4xf32>
  // CHECK: arith.maximumf {{.*}}, %[[SPLAT]] : tensor<4xf32>
  %result = nv_tensor_ir.reduce_ud(%input) <dimensions = [0], identity = [0.0 : f32]>
      (%lhs: f32, %rhs: f32) {
    %sum = arith.addf %lhs, %rhs : f32
    %max = arith.maximumf %sum, %scalar : f32
    nv_tensor_ir.yield %max : f32
  } : tensor<8xf32> -> tensor<1xf32>
  results %result : tensor<1xf32>
}

// -----

// Scalar arith integers are signless; TensorIR splats need signedness bridges.
// CHECK-LABEL: func.func @integer_capture
// CHECK-SAME: %[[SCALAR:.*]]: i32
nv_tensor_ir.graph @integer_capture(%scalar: i32) -> tensor<1xsi32> attributes {tile_size = array<i32: 1>} {
  %input = nv_tensor_ir.constant dense<1> : tensor<8xsi32>
  // CHECK: scf.for %
  // CHECK: %[[SIGNED:.*]] = builtin.unrealized_conversion_cast %[[SCALAR]] : i32 to si32
  // CHECK: %[[SPLAT:.*]] = nv_tensor_ir.splat %[[SIGNED]] : tensor<4xsi32>
  // CHECK: %[[SIGNLESS:.*]] = builtin.unrealized_conversion_cast %[[SPLAT]] : tensor<4xsi32> to tensor<4xi32>
  // CHECK: arith.maxsi {{.*}}, %[[SIGNLESS]] : tensor<4xi32>
  %result = nv_tensor_ir.reduce_ud(%input) <dimensions = [0], identity = [0 : si32]>
      (%lhs: i32, %rhs: i32) {
    %sum = arith.addi %lhs, %rhs : i32
    %max = arith.maxsi %sum, %scalar : i32
    nv_tensor_ir.yield %max : i32
  } : tensor<8xsi32> -> tensor<1xsi32>
  results %result : tensor<1xsi32>
}

// -----

// One runtime scalar is shared by the producer and the scalar combiner.
// WHOLE-LABEL: func.func @shared_runtime_capture_dispatch
// WHOLE: %[[FLOAT:.*]] = arith.sitofp {{.*}} : i32 to f32
// WHOLE-NOT: scf.for{{ }}
// WHOLE: nv_tensor_ir.splat %[[FLOAT]] : tensor<8x256xf32>
// WHOLE: nv_tensor_ir.reduce_ud
// WHOLE: arith.maximumf {{.*}}, %[[FLOAT]] : f32
// LOWERED-LABEL: entry @shared_runtime_capture
// LOWERED: reduce
// CHECK-LABEL: func.func @shared_runtime_capture_dispatch
// CHECK: %[[INTEGER:.*]] = arith.index_cast {{.*}} : index to i32
// CHECK: %[[FLOAT:.*]] = arith.sitofp %[[INTEGER]] : i32 to f32
// CHECK: scf.for
// CHECK: nv_tensor_ir.splat %[[FLOAT]] : tensor<8x4xf32>
// CHECK: %[[CAPTURE:.*]] = nv_tensor_ir.splat %[[FLOAT]] : tensor<8x4xf32>
// CHECK: %[[COMBINED:.*]] = arith.maximumf {{.*}}, %[[CAPTURE]] : tensor<8x4xf32>
// CHECK: scf.yield %[[COMBINED]] : tensor<8x4xf32>
// CHECK: nv_tensor_ir.reduce_ud
// CHECK: arith.maximumf {{.*}}, %[[FLOAT]] : f32
nv_tensor_ir.graph @shared_runtime_capture(%input: tensor<?x256xf32>)
    -> tensor<?x1xf32> attributes {tile_size = array<i32: 8>} {
  %n = dim %input dimension = 0 : tensor<?x256xf32>
  %integer = arith.index_cast %n : index to i32
  %float = arith.sitofp %integer : i32 to f32
  %offset = splat %float dynamic_dims(%n) : tensor<?x256xf32>
  %shifted = add %input, %offset : tensor<?x256xf32>
  %result = reduce_ud(%shifted) <dimensions = [1], identity = [0.0 : f32]>
      (%lhs: f32, %rhs: f32) {
    %sum = arith.addf %lhs, %rhs : f32
    %bounded = arith.maximumf %sum, %float : f32
    nv_tensor_ir.yield %bounded : f32
  } : tensor<?x256xf32> -> tensor<?x1xf32>
  results %result : tensor<?x1xf32>
}
