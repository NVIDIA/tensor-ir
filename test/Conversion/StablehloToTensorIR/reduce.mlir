// REQUIRES: stablehlo
// RUN: tensor_ir-opt %s --split-input-file --convert-stablehlo-to-tensor-ir --remove-dead-values | FileCheck %s

// A single combiner with the identity as init is a built-in reduction, and the
// reduced dimensions are dropped as in StableHLO.
// CHECK-LABEL: nv_tensor_ir.graph @builtin
// CHECK-SAME: (%[[X:.+]]: tensor<4x8xf32>, %[[I:.+]]: tensor<4x8xsi32>)
// CHECK-NOT: constant
func.func @builtin(%x: tensor<4x8xf32>, %i: tensor<4x8xi32>) -> (tensor<4xf32>, tensor<8xf32>, tensor<4xf32>, tensor<4xf32>, tensor<f32>, tensor<4xi32>) {
  %zero = stablehlo.constant dense<0.0> : tensor<f32>
  %one = stablehlo.constant dense<1.0> : tensor<f32>
  %ninf = stablehlo.constant dense<0xFF800000> : tensor<f32>
  %pinf = stablehlo.constant dense<0x7F800000> : tensor<f32>
  %izero = stablehlo.constant dense<0> : tensor<i32>
  // CHECK: %[[SUM:.+]] = reduce(%[[X]]) <dimensions = [1], reduction_mode = <add>> : tensor<4x8xf32> -> tensor<4xf32>
  %0 = stablehlo.reduce(%x init: %zero) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
  // CHECK: %[[MAX:.+]] = reduce(%[[X]]) <dimensions = [0], reduction_mode = <max>> : tensor<4x8xf32> -> tensor<8xf32>
  %1 = stablehlo.reduce(%x init: %ninf) applies stablehlo.maximum across dimensions = [0] : (tensor<4x8xf32>, tensor<f32>) -> tensor<8xf32>
  // CHECK: %[[MUL:.+]] = reduce(%[[X]]) <dimensions = [1], reduction_mode = <mul>> : tensor<4x8xf32> -> tensor<4xf32>
  %2 = stablehlo.reduce(%x init: %one) applies stablehlo.multiply across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
  // CHECK: %[[MIN:.+]] = reduce(%[[X]]) <dimensions = [1], reduction_mode = <min>> : tensor<4x8xf32> -> tensor<4xf32>
  %3 = stablehlo.reduce(%x init: %pinf) applies stablehlo.minimum across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
  // CHECK: %[[ALL:.+]] = reduce(%[[X]]) <dimensions = [0, 1], reduction_mode = <add>> : tensor<4x8xf32> -> tensor<f32>
  %4 = stablehlo.reduce(%x init: %zero) applies stablehlo.add across dimensions = [0, 1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<f32>
  // CHECK: %[[ISUM:.+]] = reduce(%[[I]]) <dimensions = [1], reduction_mode = <add>> : tensor<4x8xsi32> -> tensor<4xsi32>
  %5 = stablehlo.reduce(%i init: %izero) applies stablehlo.add across dimensions = [1] : (tensor<4x8xi32>, tensor<i32>) -> tensor<4xi32>
  // The init constants only survive as the implicit identity.
  // CHECK-NOT: constant
  // CHECK: results %[[SUM]], %[[MAX]], %[[MUL]], %[[MIN]], %[[ALL]], %[[ISUM]]
  return %0, %1, %2, %3, %4, %5 : tensor<4xf32>, tensor<8xf32>, tensor<4xf32>, tensor<4xf32>, tensor<f32>, tensor<4xi32>
}

// -----

// Built-in reductions have no init operand, so another init is a user-defined
// reduction with that identity.
// CHECK-LABEL: nv_tensor_ir.graph @init_not_identity
// CHECK-SAME: (%[[X:.+]]: tensor<4x8xf32>)
func.func @init_not_identity(%x: tensor<4x8xf32>) -> tensor<4xf32> {
  %one = stablehlo.constant dense<1.0> : tensor<f32>
  // CHECK: %[[R:.+]] = reduce_ud(%[[X]]) <dimensions = [1], identity = [1.000000e+00 : f32]> (%[[L:.+]]: f32, %[[C:.+]]: f32) {
  // CHECK:   %[[S:.+]] = arith.addf %[[L]], %[[C]] : f32
  // CHECK:   nv_tensor_ir.yield %[[S]] : f32
  // CHECK: } : tensor<4x8xf32> -> tensor<4xf32>
  // CHECK: results %[[R]] : tensor<4xf32>
  %0 = stablehlo.reduce(%x init: %one) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}

// -----

// A body of several operations is translated to arith on signless scalars,
// while the identity keeps its signed/unsigned type.
// CHECK-LABEL: nv_tensor_ir.graph @multiple_operations
// CHECK-SAME: (%[[X:.+]]: tensor<4x8xsi32>, %[[U:.+]]: tensor<4x8xui32>)
func.func @multiple_operations(%x: tensor<4x8xi32>, %u: tensor<4x8xui32>) -> (tensor<4xi32>, tensor<4xui32>) {
  %zero = stablehlo.constant dense<0> : tensor<i32>
  %uzero = stablehlo.constant dense<0> : tensor<ui32>
  // CHECK: %[[R0:.+]] = reduce_ud(%[[X]]) <dimensions = [1], identity = [0 : si32]> (%[[L:.+]]: i32, %[[C:.+]]: i32) {
  // CHECK:   %[[M:.+]] = arith.maxsi %[[L]], %[[C]] : i32
  // CHECK:   %[[A:.+]] = arith.addi %[[M]], %[[C]] : i32
  // CHECK:   nv_tensor_ir.yield %[[A]] : i32
  %0 = "stablehlo.reduce"(%x, %zero) ({
    ^bb0(%a: tensor<i32>, %b: tensor<i32>):
      %m = stablehlo.maximum %a, %b : tensor<i32>
      %s = stablehlo.add %m, %b : tensor<i32>
      stablehlo.return %s : tensor<i32>
  }) {dimensions = array<i64: 1>} : (tensor<4x8xi32>, tensor<i32>) -> tensor<4xi32>
  // CHECK: %[[R1:.+]] = reduce_ud(%[[U]]) <dimensions = [1], identity = [0 : ui32]> (%[[UL:.+]]: i32, %[[UC:.+]]: i32) {
  // CHECK:   %[[OR:.+]] = arith.ori %[[UL]], %[[UC]] : i32
  // CHECK:   nv_tensor_ir.yield %[[OR]] : i32
  // CHECK: results %[[R0]], %[[R1]] : tensor<4xsi32>, tensor<4xui32>
  %1 = "stablehlo.reduce"(%u, %uzero) ({
    ^bb0(%a: tensor<ui32>, %b: tensor<ui32>):
      %o = stablehlo.or %a, %b : tensor<ui32>
      stablehlo.return %o : tensor<ui32>
  }) {dimensions = array<i64: 1>} : (tensor<4x8xui32>, tensor<ui32>) -> tensor<4xui32>
  return %0, %1 : tensor<4xi32>, tensor<4xui32>
}

// -----

// Constants and clamp inside a reduction body.
// CHECK-LABEL: nv_tensor_ir.graph @reduce_clamp
// CHECK-SAME: (%[[X:.+]]: tensor<4x8xf32>)
func.func @reduce_clamp(%x: tensor<4x8xf32>) -> tensor<4xf32> {
  %zero = stablehlo.constant dense<0.0> : tensor<f32>
  // CHECK: %[[RES:.+]] = reduce_ud(%[[X]]) <dimensions = [1], identity = [0.000000e+00 : f32]> (%[[L:.+]]: f32, %[[R:.+]]: f32) {
  // CHECK-NEXT:   %[[LO:.+]] = arith.constant -1.000000e+06 : f32
  // CHECK-NEXT:   %[[HI:.+]] = arith.constant 1.000000e+06 : f32
  // CHECK-NEXT:   %[[SUM:.+]] = arith.addf %[[L]], %[[R]] : f32
  // CHECK-NEXT:   %[[LOWER:.+]] = arith.maximumf %[[LO]], %[[SUM]] : f32
  // CHECK-NEXT:   %[[CLAMPED:.+]] = arith.minimumf %[[HI]], %[[LOWER]] : f32
  // CHECK-NEXT:   nv_tensor_ir.yield %[[CLAMPED]] : f32
  // CHECK-NEXT: } : tensor<4x8xf32> -> tensor<4xf32>
  // CHECK: results %[[RES]] : tensor<4xf32>
  %0 = stablehlo.reduce(%x init: %zero) across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
   reducer(%lhs: tensor<f32>, %rhs: tensor<f32>) {
    %lo = stablehlo.constant dense<-1.000000e+06> : tensor<f32>
    %hi = stablehlo.constant dense<1.000000e+06> : tensor<f32>
    %1 = stablehlo.add %lhs, %rhs : tensor<f32>
    %2 = stablehlo.clamp %lo, %1, %hi : tensor<f32>
    stablehlo.return %2 : tensor<f32>
  }
  return %0 : tensor<4xf32>
}

// -----

// add(%lhs, %lhs) ignores the incoming element and must not use built-in add.
// CHECK-LABEL: nv_tensor_ir.graph @repeated_argument
// CHECK-SAME: (%[[X:.+]]: tensor<4x8xf32>)
func.func @repeated_argument(%x: tensor<4x8xf32>) -> tensor<4xf32> {
  %zero = stablehlo.constant dense<0.0> : tensor<f32>
  // CHECK: %[[RES:.+]] = reduce_ud(%[[X]]) <dimensions = [1], identity = [0.000000e+00 : f32]> (%[[L:.+]]: f32, %[[R:.+]]: f32) {
  // CHECK-NEXT:   %[[S:.+]] = arith.addf %[[L]], %[[L]] : f32
  // CHECK-NEXT:   nv_tensor_ir.yield %[[S]] : f32
  // CHECK: results %[[RES]] : tensor<4xf32>
  %0 = stablehlo.reduce(%x init: %zero) across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
   reducer(%lhs: tensor<f32>, %rhs: tensor<f32>) {
    %1 = stablehlo.add %lhs, %lhs : tensor<f32>
    stablehlo.return %1 : tensor<f32>
  }
  return %0 : tensor<4xf32>
}

// -----

// A reduction of several inputs (here an argmax) is a user-defined reduction
// with one identity, region argument pair and yielded value per input.
// CHECK-LABEL: nv_tensor_ir.graph @multiple_inputs
// CHECK-SAME: (%[[X:.+]]: tensor<4x8xf32>, %[[I:.+]]: tensor<4x8xsi32>)
func.func @multiple_inputs(%x: tensor<4x8xf32>, %i: tensor<4x8xi32>) -> (tensor<4xf32>, tensor<4xi32>) {
  %ninf = stablehlo.constant dense<0xFF800000> : tensor<f32>
  %zero = stablehlo.constant dense<0> : tensor<i32>
  // CHECK: %[[R:.+]]:2 = reduce_ud(%[[X]], %[[I]]) <dimensions = [1], identity = [0xFF800000 : f32, 0 : si32]>
  // CHECK-SAME: (%[[LV:.+]]: f32, %[[LI:.+]]: i32, %[[RV:.+]]: f32, %[[RI:.+]]: i32) {
  // CHECK:   %[[GT:.+]] = arith.cmpf ogt, %[[LV]], %[[RV]] : f32
  // CHECK:   %[[V:.+]] = arith.select %[[GT]], %[[LV]], %[[RV]] : f32
  // CHECK:   %[[I2:.+]] = arith.select %[[GT]], %[[LI]], %[[RI]] : i32
  // CHECK:   nv_tensor_ir.yield %[[V]], %[[I2]] : f32, i32
  // CHECK: } : tensor<4x8xf32>, tensor<4x8xsi32> -> tensor<4xf32>, tensor<4xsi32>
  %0:2 = "stablehlo.reduce"(%x, %i, %ninf, %zero) ({
    ^bb0(%lv: tensor<f32>, %li: tensor<i32>, %rv: tensor<f32>, %ri: tensor<i32>):
      %gt = stablehlo.compare GT, %lv, %rv : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %v = stablehlo.select %gt, %lv, %rv : tensor<i1>, tensor<f32>
      %idx = stablehlo.select %gt, %li, %ri : tensor<i1>, tensor<i32>
      stablehlo.return %v, %idx : tensor<f32>, tensor<i32>
  }) {dimensions = array<i64: 1>} : (tensor<4x8xf32>, tensor<4x8xi32>, tensor<f32>, tensor<i32>) -> (tensor<4xf32>, tensor<4xi32>)
  // CHECK: results %[[R]]#0, %[[R]]#1
  return %0#0, %0#1 : tensor<4xf32>, tensor<4xi32>
}

// -----

// Integer built-in identities (INT32_MIN for signed max, UINT32_MAX for
// unsigned min) and unsigned custom combiner (maxui).
// CHECK-LABEL: nv_tensor_ir.graph @integer_identities_and_unsigned
// CHECK-SAME: (%[[S:.+]]: tensor<4x8xsi32>, %[[U:.+]]: tensor<4x8xui32>)
func.func @integer_identities_and_unsigned(%s: tensor<4x8xi32>, %u: tensor<4x8xui32>) -> (tensor<4xi32>, tensor<4xui32>, tensor<4xui32>) {
  %smin = stablehlo.constant dense<-2147483648> : tensor<i32>
  %umax = stablehlo.constant dense<4294967295> : tensor<ui32>
  %uone = stablehlo.constant dense<1> : tensor<ui32>
  // CHECK: %[[R0:.+]] = reduce(%[[S]]) <dimensions = [1], reduction_mode = <max>> : tensor<4x8xsi32> -> tensor<4xsi32>
  %0 = stablehlo.reduce(%s init: %smin) applies stablehlo.maximum across dimensions = [1] : (tensor<4x8xi32>, tensor<i32>) -> tensor<4xi32>
  // CHECK: %[[R1:.+]] = reduce(%[[U]]) <dimensions = [1], reduction_mode = <min>> : tensor<4x8xui32> -> tensor<4xui32>
  %1 = stablehlo.reduce(%u init: %umax) applies stablehlo.minimum across dimensions = [1] : (tensor<4x8xui32>, tensor<ui32>) -> tensor<4xui32>
  // CHECK: %[[R2:.+]] = reduce_ud(%[[U]]) <dimensions = [1], identity = [1 : ui32]> (%[[L:.+]]: i32, %[[R:.+]]: i32) {
  // CHECK-NEXT:   %[[MX:.+]] = arith.maxui %[[L]], %[[R]] : i32
  // CHECK-NEXT:   nv_tensor_ir.yield %[[MX]] : i32
  // CHECK-NEXT: } : tensor<4x8xui32> -> tensor<4xui32>
  %2 = stablehlo.reduce(%u init: %uone) applies stablehlo.maximum across dimensions = [1] : (tensor<4x8xui32>, tensor<ui32>) -> tensor<4xui32>
  // CHECK: results %[[R0]], %[[R1]], %[[R2]]
  return %0, %1, %2 : tensor<4xi32>, tensor<4xui32>, tensor<4xui32>
}

// -----

// Boolean reductions use reduce_ud so add maps to logical OR (arith.ori) and
// multiply maps to logical AND (arith.andi).
// CHECK-LABEL: nv_tensor_ir.graph @boolean_reduce
// CHECK-SAME: (%[[P:.+]]: tensor<4x8xi1>)
func.func @boolean_reduce(%p: tensor<4x8xi1>) -> (tensor<4xi1>, tensor<4xi1>) {
  %false = stablehlo.constant dense<false> : tensor<i1>
  %true = stablehlo.constant dense<true> : tensor<i1>
  // CHECK: %[[R0:.+]] = reduce_ud(%[[P]]) <dimensions = [1], identity = [false]> (%[[L0:.+]]: i1, %[[C0:.+]]: i1) {
  // CHECK-NEXT:   %[[O:.+]] = arith.ori %[[L0]], %[[C0]] : i1
  // CHECK-NEXT:   nv_tensor_ir.yield %[[O]] : i1
  // CHECK-NEXT: } : tensor<4x8xi1> -> tensor<4xi1>
  %0 = stablehlo.reduce(%p init: %false) applies stablehlo.add across dimensions = [1] : (tensor<4x8xi1>, tensor<i1>) -> tensor<4xi1>
  // CHECK: %[[R1:.+]] = reduce_ud(%[[P]]) <dimensions = [1], identity = [true]> (%[[L1:.+]]: i1, %[[C1:.+]]: i1) {
  // CHECK-NEXT:   %[[A:.+]] = arith.andi %[[L1]], %[[C1]] : i1
  // CHECK-NEXT:   nv_tensor_ir.yield %[[A]] : i1
  // CHECK-NEXT: } : tensor<4x8xi1> -> tensor<4xi1>
  %1 = stablehlo.reduce(%p init: %true) applies stablehlo.multiply across dimensions = [1] : (tensor<4x8xi1>, tensor<i1>) -> tensor<4xi1>
  // CHECK: results %[[R0]], %[[R1]]
  return %0, %1 : tensor<4xi1>, tensor<4xi1>
}

// -----

// -0.0 is not the built-in add identity (+0.0): empty slices must return -0.0,
// so keep the explicit initializer via reduce_ud.
// CHECK-LABEL: nv_tensor_ir.graph @negative_zero_add_init
// CHECK-SAME: (%[[X:.+]]: tensor<1x0xf32>)
func.func @negative_zero_add_init(%x: tensor<1x0xf32>) -> tensor<1xf32> {
  %nzero = stablehlo.constant dense<-0.0> : tensor<f32>
  // CHECK-NOT: reduction_mode = <add>
  // CHECK: %[[R:.+]] = reduce_ud(%[[X]]) <dimensions = [1], identity = [-0.000000e+00 : f32]> (%[[L:.+]]: f32, %[[C:.+]]: f32) {
  // CHECK-NEXT:   %[[S:.+]] = arith.addf %[[L]], %[[C]] : f32
  // CHECK-NEXT:   nv_tensor_ir.yield %[[S]] : f32
  // CHECK-NEXT: } : tensor<1x0xf32> -> tensor<1xf32>
  // CHECK: results %[[R]] : tensor<1xf32>
  %0 = stablehlo.reduce(%x init: %nzero) applies stablehlo.add across dimensions = [1] : (tensor<1x0xf32>, tensor<f32>) -> tensor<1xf32>
  return %0 : tensor<1xf32>
}
