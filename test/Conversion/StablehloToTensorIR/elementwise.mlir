// REQUIRES: stablehlo
// RUN: tensor_ir-opt %s --split-input-file --convert-stablehlo-to-tensor-ir | FileCheck %s

// Unary floating-point operations map one to one; chlo.erf has no StableHLO
// counterpart.
// CHECK-LABEL: nv_tensor_ir.graph @unary_float
// CHECK-SAME: (%[[A:.+]]: tensor<4xf32>) -> tensor<4xf32>
func.func @unary_float(%a: tensor<4xf32>) -> tensor<4xf32> {
  // CHECK-NEXT: %[[V0:.+]] = abs %[[A]] : tensor<4xf32>
  %0 = stablehlo.abs %a : tensor<4xf32>
  // CHECK-NEXT: %[[V1:.+]] = ceil %[[V0]] : tensor<4xf32>
  %1 = stablehlo.ceil %0 : tensor<4xf32>
  // CHECK-NEXT: %[[V2:.+]] = floor %[[V1]] : tensor<4xf32>
  %2 = stablehlo.floor %1 : tensor<4xf32>
  // CHECK-NEXT: %[[V3:.+]] = neg %[[V2]] : tensor<4xf32>
  %3 = stablehlo.negate %2 : tensor<4xf32>
  // CHECK-NEXT: %[[V4:.+]] = cos %[[V3]] : tensor<4xf32>
  %4 = stablehlo.cosine %3 : tensor<4xf32>
  // CHECK-NEXT: %[[V5:.+]] = sin %[[V4]] : tensor<4xf32>
  %5 = stablehlo.sine %4 : tensor<4xf32>
  // CHECK-NEXT: %[[V6:.+]] = tan %[[V5]] : tensor<4xf32>
  %6 = stablehlo.tan %5 : tensor<4xf32>
  // CHECK-NEXT: %[[V7:.+]] = exp %[[V6]] : tensor<4xf32>
  %7 = stablehlo.exponential %6 : tensor<4xf32>
  // CHECK-NEXT: %[[V8:.+]] = expm1 %[[V7]] : tensor<4xf32>
  %8 = stablehlo.exponential_minus_one %7 : tensor<4xf32>
  // CHECK-NEXT: %[[V9:.+]] = log %[[V8]] : tensor<4xf32>
  %9 = stablehlo.log %8 : tensor<4xf32>
  // CHECK-NEXT: %[[V10:.+]] = log1p %[[V9]] : tensor<4xf32>
  %10 = stablehlo.log_plus_one %9 : tensor<4xf32>
  // CHECK-NEXT: %[[V11:.+]] = rsqrt %[[V10]] : tensor<4xf32>
  %11 = stablehlo.rsqrt %10 : tensor<4xf32>
  // CHECK-NEXT: %[[V12:.+]] = sqrt %[[V11]] : tensor<4xf32>
  %12 = stablehlo.sqrt %11 : tensor<4xf32>
  // CHECK-NEXT: %[[V13:.+]] = tanh_fwd %[[V12]] : tensor<4xf32>
  %13 = stablehlo.tanh %12 : tensor<4xf32>
  // CHECK-NEXT: %[[V14:.+]] = sigmoid_fwd %[[V13]] : tensor<4xf32>
  %14 = stablehlo.logistic %13 : tensor<4xf32>
  // CHECK-NEXT: %[[V15:.+]] = erf %[[V14]] : tensor<4xf32>
  %15 = chlo.erf %14 : tensor<4xf32> -> tensor<4xf32>
  // CHECK-NEXT: results %[[V15]] : tensor<4xf32>
  return %15 : tensor<4xf32>
}

// -----

// Signless integers become signed. Integer negation maps to negi, and not maps
// to TensorIR's bitwise/logical not for both integers and booleans.
// CHECK-LABEL: nv_tensor_ir.graph @unary_int_and_bool
// CHECK-SAME: (%[[A:.+]]: tensor<4xsi32>, %[[P:.+]]: tensor<4xi1>) -> (tensor<4xsi32>, tensor<4xi1>)
func.func @unary_int_and_bool(%a: tensor<4xi32>, %p: tensor<4xi1>) -> (tensor<4xi32>, tensor<4xi1>) {
  // CHECK-NEXT: %[[N:.+]] = negi %[[A]] : tensor<4xsi32>
  %0 = stablehlo.negate %a : tensor<4xi32>
  // CHECK-NEXT: %[[BN:.+]] = not %[[N]] : tensor<4xsi32>
  %1 = stablehlo.not %0 : tensor<4xi32>
  // CHECK-NEXT: %[[LN:.+]] = not %[[P]] : tensor<4xi1>
  %2 = stablehlo.not %p : tensor<4xi1>
  // CHECK-NEXT: results %[[BN]], %[[LN]] : tensor<4xsi32>, tensor<4xi1>
  return %1, %2 : tensor<4xi32>, tensor<4xi1>
}

// -----

// CHECK-LABEL: nv_tensor_ir.graph @binary_float
// CHECK-SAME: (%[[A:.+]]: tensor<4xf32>, %[[B:.+]]: tensor<4xf32>) -> tensor<4xf32>
func.func @binary_float(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
  // CHECK-NEXT: %[[V0:.+]] = add %[[A]], %[[B]] : tensor<4xf32>
  %0 = stablehlo.add %a, %b : tensor<4xf32>
  // CHECK-NEXT: %[[V1:.+]] = sub %[[V0]], %[[B]] : tensor<4xf32>
  %1 = stablehlo.subtract %0, %b : tensor<4xf32>
  // CHECK-NEXT: %[[V2:.+]] = mul %[[V1]], %[[A]] : tensor<4xf32>
  %2 = stablehlo.multiply %1, %a : tensor<4xf32>
  // CHECK-NEXT: %[[V3:.+]] = div %[[V2]], %[[B]] : tensor<4xf32>
  %3 = stablehlo.divide %2, %b : tensor<4xf32>
  // CHECK-NEXT: %[[V4:.+]] = max %[[V3]], %[[A]] : tensor<4xf32>
  %4 = stablehlo.maximum %3, %a : tensor<4xf32>
  // CHECK-NEXT: %[[V5:.+]] = min %[[V4]], %[[B]] : tensor<4xf32>
  %5 = stablehlo.minimum %4, %b : tensor<4xf32>
  // CHECK-NEXT: %[[V6:.+]] = pow %[[V5]], %[[A]] : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  %6 = stablehlo.power %5, %a : tensor<4xf32>
  // CHECK-NEXT: %[[V7:.+]] = atan2 %[[V6]], %[[B]] : tensor<4xf32>
  %7 = stablehlo.atan2 %6, %b : tensor<4xf32>
  // CHECK-NEXT: results %[[V7]] : tensor<4xf32>
  return %7 : tensor<4xf32>
}

// -----

// CHECK-LABEL: nv_tensor_ir.graph @binary_int
// CHECK-SAME: (%[[A:.+]]: tensor<4xsi32>, %[[B:.+]]: tensor<4xsi32>) -> tensor<4xsi32>
func.func @binary_int(%a: tensor<4xi32>, %b: tensor<4xi32>) -> tensor<4xi32> {
  // CHECK-NEXT: %[[V0:.+]] = and %[[A]], %[[B]] : tensor<4xsi32>
  %0 = stablehlo.and %a, %b : tensor<4xi32>
  // CHECK-NEXT: %[[V1:.+]] = or %[[V0]], %[[B]] : tensor<4xsi32>
  %1 = stablehlo.or %0, %b : tensor<4xi32>
  // CHECK-NEXT: %[[V2:.+]] = xor %[[V1]], %[[A]] : tensor<4xsi32>
  %2 = stablehlo.xor %1, %a : tensor<4xi32>
  // CHECK-NEXT: %[[V3:.+]] = rem %[[V2]], %[[B]] : tensor<4xsi32>
  %3 = stablehlo.remainder %2, %b : tensor<4xi32>
  // CHECK-NEXT: results %[[V3]] : tensor<4xsi32>
  return %3 : tensor<4xi32>
}

// -----

// All six float comparison directions: every direction is ordered except NE,
// which is unordered `une` because IEEE 754 defines `NaN != x` as true.
// CHECK-LABEL: nv_tensor_ir.graph @compare_float
// CHECK-SAME: (%[[A:.+]]: tensor<4xf32>, %[[B:.+]]: tensor<4xf32>)
func.func @compare_float(%a: tensor<4xf32>, %b: tensor<4xf32>) -> (tensor<4xi1>, tensor<4xi1>, tensor<4xi1>, tensor<4xi1>, tensor<4xi1>, tensor<4xi1>) {
  // CHECK-NEXT: %[[EQ:.+]] = cmp %[[A]] oeq %[[B]] : tensor<4xf32>
  %0 = stablehlo.compare EQ, %a, %b, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
  // CHECK-NEXT: %[[NE:.+]] = cmp %[[A]] une %[[B]] : tensor<4xf32>
  %1 = stablehlo.compare NE, %a, %b : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
  // CHECK-NEXT: %[[GT:.+]] = cmp %[[A]] ogt %[[B]] : tensor<4xf32>
  %2 = stablehlo.compare GT, %a, %b : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
  // CHECK-NEXT: %[[GE:.+]] = cmp %[[A]] oge %[[B]] : tensor<4xf32>
  %3 = stablehlo.compare GE, %a, %b : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
  // CHECK-NEXT: %[[LT:.+]] = cmp %[[A]] olt %[[B]] : tensor<4xf32>
  %4 = stablehlo.compare LT, %a, %b : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
  // CHECK-NEXT: %[[LE:.+]] = cmp %[[A]] ole %[[B]] : tensor<4xf32>
  %5 = stablehlo.compare LE, %a, %b : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
  // CHECK-NEXT: results %[[EQ]], %[[NE]], %[[GT]], %[[GE]], %[[LT]], %[[LE]]
  return %0, %1, %2, %3, %4, %5 : tensor<4xi1>, tensor<4xi1>, tensor<4xi1>, tensor<4xi1>, tensor<4xi1>, tensor<4xi1>
}

// -----

// All six integer comparison directions (signed and unsigned).
// CHECK-LABEL: nv_tensor_ir.graph @compare_integer
// CHECK-SAME: (%[[S:.+]]: tensor<4xsi32>, %[[U:.+]]: tensor<4xui8>)
func.func @compare_integer(%s: tensor<4xi32>, %u: tensor<4xui8>) -> (tensor<4xi1>, tensor<4xi1>, tensor<4xi1>, tensor<4xi1>, tensor<4xi1>, tensor<4xi1>) {
  // CHECK-NEXT: %[[C0:.+]] = cmp %[[S]] eq %[[S]] : tensor<4xsi32>
  %0 = stablehlo.compare EQ, %s, %s, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
  // CHECK-NEXT: %[[C1:.+]] = cmp %[[S]] neq %[[S]] : tensor<4xsi32>
  %1 = stablehlo.compare NE, %s, %s : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
  // CHECK-NEXT: %[[C2:.+]] = cmp %[[S]] gt %[[S]] : tensor<4xsi32>
  %2 = stablehlo.compare GT, %s, %s : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
  // CHECK-NEXT: %[[C3:.+]] = cmp %[[U]] ge %[[U]] : tensor<4xui8>
  %3 = stablehlo.compare GE, %u, %u, UNSIGNED : (tensor<4xui8>, tensor<4xui8>) -> tensor<4xi1>
  // CHECK-NEXT: %[[C4:.+]] = cmp %[[U]] lt %[[U]] : tensor<4xui8>
  %4 = stablehlo.compare LT, %u, %u : (tensor<4xui8>, tensor<4xui8>) -> tensor<4xi1>
  // CHECK-NEXT: %[[C5:.+]] = cmp %[[U]] le %[[U]] : tensor<4xui8>
  %5 = stablehlo.compare LE, %u, %u : (tensor<4xui8>, tensor<4xui8>) -> tensor<4xi1>
  // CHECK-NEXT: results %[[C0]], %[[C1]], %[[C2]], %[[C3]], %[[C4]], %[[C5]]
  return %0, %1, %2, %3, %4, %5 : tensor<4xi1>, tensor<4xi1>, tensor<4xi1>, tensor<4xi1>, tensor<4xi1>, tensor<4xi1>
}

// -----

// CHECK-LABEL: nv_tensor_ir.graph @convert_and_select
// CHECK-SAME: (%[[X:.+]]: tensor<4xsi32>, %[[Y:.+]]: tensor<4xf32>, %[[P:.+]]: tensor<4xi1>)
func.func @convert_and_select(%x: tensor<4xi32>, %y: tensor<4xf32>, %p: tensor<4xi1>) -> tensor<4xf32> {
  // CHECK-NEXT: %[[C:.+]] = convert %[[X]] : tensor<4xsi32> -> tensor<4xf32>
  %0 = stablehlo.convert %x : (tensor<4xi32>) -> tensor<4xf32>
  // CHECK-NEXT: %[[S:.+]] = binary_select %[[P]], %[[C]], %[[Y]] : tensor<4xf32>
  %1 = stablehlo.select %p, %0, %y : (tensor<4xi1>, tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  // CHECK-NEXT: results %[[S]]
  return %1 : tensor<4xf32>
}

// -----

// clamp(lo, x, hi) is min(hi, max(lo, x)), with scalar bounds expanded.
// CHECK-LABEL: nv_tensor_ir.graph @clamp_scalar_bounds
// CHECK-SAME: (%[[X:.+]]: tensor<4x2xf32>, %[[LO:.+]]: tensor<f32>, %[[HI:.+]]: tensor<f32>)
func.func @clamp_scalar_bounds(%x: tensor<4x2xf32>, %lo: tensor<f32>, %hi: tensor<f32>) -> tensor<4x2xf32> {
  // CHECK-NEXT: %[[LOR:.+]] = reshape %[[LO]] : tensor<f32> -> tensor<1x1xf32>
  // CHECK-NEXT: %[[LOB:.+]] = broadcast %[[LOR]] : tensor<1x1xf32> -> tensor<4x2xf32>
  // CHECK-NEXT: %[[HIR:.+]] = reshape %[[HI]] : tensor<f32> -> tensor<1x1xf32>
  // CHECK-NEXT: %[[HIB:.+]] = broadcast %[[HIR]] : tensor<1x1xf32> -> tensor<4x2xf32>
  // CHECK-NEXT: %[[MAX:.+]] = max %[[LOB]], %[[X]] : tensor<4x2xf32>
  // CHECK-NEXT: %[[MIN:.+]] = min %[[HIB]], %[[MAX]] : tensor<4x2xf32>
  %0 = stablehlo.clamp %lo, %x, %hi : (tensor<f32>, tensor<4x2xf32>, tensor<f32>) -> tensor<4x2xf32>
  // CHECK-NEXT: results %[[MIN]]
  return %0 : tensor<4x2xf32>
}

// -----

// Tensor-shaped clamp bounds need no broadcast.
// CHECK-LABEL: nv_tensor_ir.graph @clamp_tensor_bounds
// CHECK-SAME: (%[[LO:.+]]: tensor<4xsi32>, %[[X:.+]]: tensor<4xsi32>, %[[HI:.+]]: tensor<4xsi32>)
func.func @clamp_tensor_bounds(%lo: tensor<4xi32>, %x: tensor<4xi32>, %hi: tensor<4xi32>) -> tensor<4xi32> {
  // CHECK-NEXT: %[[MAX:.+]] = max %[[LO]], %[[X]] : tensor<4xsi32>
  // CHECK-NEXT: %[[MIN:.+]] = min %[[HI]], %[[MAX]] : tensor<4xsi32>
  %0 = stablehlo.clamp %lo, %x, %hi : tensor<4xi32>
  // CHECK-NEXT: results %[[MIN]]
  return %0 : tensor<4xi32>
}

// -----

// A scalar predicate is expanded to the operand shape.
// CHECK-LABEL: nv_tensor_ir.graph @select_scalar_predicate
// CHECK-SAME: (%[[P:.+]]: tensor<i1>, %[[X:.+]]: tensor<4xf32>, %[[Y:.+]]: tensor<4xf32>)
func.func @select_scalar_predicate(%p: tensor<i1>, %x: tensor<4xf32>, %y: tensor<4xf32>) -> tensor<4xf32> {
  // CHECK-NEXT: %[[PR:.+]] = reshape %[[P]] : tensor<i1> -> tensor<1xi1>
  // CHECK-NEXT: %[[PB:.+]] = broadcast %[[PR]] : tensor<1xi1> -> tensor<4xi1>
  // CHECK-NEXT: %[[S:.+]] = binary_select %[[PB]], %[[X]], %[[Y]] : tensor<4xf32>
  %0 = stablehlo.select %p, %x, %y : (tensor<i1>, tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  // CHECK-NEXT: results %[[S]]
  return %0 : tensor<4xf32>
}

// -----

// Boolean (i1) arithmetic and comparisons follow StableHLO semantics:
// add/maximum map to OR, multiply/minimum map to AND, and false < true.
// CHECK-LABEL: nv_tensor_ir.graph @boolean_ops
// CHECK-SAME: (%[[A:.+]]: tensor<4xi1>, %[[B:.+]]: tensor<4xi1>)
func.func @boolean_ops(%a: tensor<4xi1>, %b: tensor<4xi1>) -> (tensor<4xi1>, tensor<4xi1>, tensor<4xi1>, tensor<4xi1>, tensor<4xi1>) {
  // CHECK-NEXT: %[[ADD:.+]] = or %[[A]], %[[B]] : tensor<4xi1>
  %0 = stablehlo.add %a, %b : tensor<4xi1>
  // CHECK-NEXT: %[[MUL:.+]] = and %[[A]], %[[B]] : tensor<4xi1>
  %1 = stablehlo.multiply %a, %b : tensor<4xi1>
  // CHECK-NEXT: %[[MAX:.+]] = or %[[A]], %[[B]] : tensor<4xi1>
  %2 = stablehlo.maximum %a, %b : tensor<4xi1>
  // CHECK-NEXT: %[[MIN:.+]] = and %[[A]], %[[B]] : tensor<4xi1>
  %3 = stablehlo.minimum %a, %b : tensor<4xi1>
  // CHECK-NEXT: %[[CL_LO:.+]] = or %[[A]], %[[B]] : tensor<4xi1>
  // CHECK-NEXT: %[[CL:.+]] = and %[[A]], %[[CL_LO]] : tensor<4xi1>
  %4 = stablehlo.clamp %a, %b, %a : tensor<4xi1>
  // CHECK-NEXT: results %[[ADD]], %[[MUL]], %[[MAX]], %[[MIN]], %[[CL]]
  return %0, %1, %2, %3, %4 : tensor<4xi1>, tensor<4xi1>, tensor<4xi1>, tensor<4xi1>, tensor<4xi1>
}

// -----

// CHECK-LABEL: nv_tensor_ir.graph @compare_boolean
// CHECK-SAME: (%[[A:.+]]: tensor<4xi1>, %[[B:.+]]: tensor<4xi1>)
func.func @compare_boolean(%a: tensor<4xi1>, %b: tensor<4xi1>) -> (tensor<4xi1>, tensor<4xi1>, tensor<4xi1>, tensor<4xi1>, tensor<4xi1>, tensor<4xi1>) {
  // CHECK-NEXT: %[[EQ:.+]] = cmp %[[A]] eq %[[B]] : tensor<4xi1>
  %0 = stablehlo.compare EQ, %a, %b : (tensor<4xi1>, tensor<4xi1>) -> tensor<4xi1>
  // CHECK-NEXT: %[[NE:.+]] = cmp %[[A]] neq %[[B]] : tensor<4xi1>
  %1 = stablehlo.compare NE, %a, %b : (tensor<4xi1>, tensor<4xi1>) -> tensor<4xi1>
  // CHECK-NEXT: %[[NB1:.+]] = not %[[B]] : tensor<4xi1>
  // CHECK-NEXT: %[[GT:.+]] = and %[[A]], %[[NB1]] : tensor<4xi1>
  %2 = stablehlo.compare GT, %a, %b : (tensor<4xi1>, tensor<4xi1>) -> tensor<4xi1>
  // CHECK-NEXT: %[[NB2:.+]] = not %[[B]] : tensor<4xi1>
  // CHECK-NEXT: %[[GE:.+]] = or %[[A]], %[[NB2]] : tensor<4xi1>
  %3 = stablehlo.compare GE, %a, %b : (tensor<4xi1>, tensor<4xi1>) -> tensor<4xi1>
  // CHECK-NEXT: %[[NA1:.+]] = not %[[A]] : tensor<4xi1>
  // CHECK-NEXT: %[[LT:.+]] = and %[[NA1]], %[[B]] : tensor<4xi1>
  %4 = stablehlo.compare LT, %a, %b : (tensor<4xi1>, tensor<4xi1>) -> tensor<4xi1>
  // CHECK-NEXT: %[[NA2:.+]] = not %[[A]] : tensor<4xi1>
  // CHECK-NEXT: %[[LE:.+]] = or %[[NA2]], %[[B]] : tensor<4xi1>
  %5 = stablehlo.compare LE, %a, %b : (tensor<4xi1>, tensor<4xi1>) -> tensor<4xi1>
  // CHECK-NEXT: results %[[EQ]], %[[NE]], %[[GT]], %[[GE]], %[[LT]], %[[LE]]
  return %0, %1, %2, %3, %4, %5 : tensor<4xi1>, tensor<4xi1>, tensor<4xi1>, tensor<4xi1>, tensor<4xi1>, tensor<4xi1>
}
