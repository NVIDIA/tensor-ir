// RUN: tensor_ir-opt -tir-expand-ops -discover-iteration-space-info -convert-tensor-to-cuda-tile="codegen-strategy=affine_map" -split-input-file %s | FileCheck %s --check-prefixes=CHECK,AFFINE
// RUN: tensor_ir-opt -layout-propagation-pipeline -split-input-file %s | FileCheck %s --check-prefixes=CHECK,LAYOUT

// Verify lowering of activation functions for a floating point type (F32).
// Other floating point types are verified in the E2E test.

// Test RELU(x) = max(0, x)
// CHECK-LABEL: entry @relu_f32(
// CHECK-DAG: %[[ARG0:.*]], %{{.*}} = load_view_tko {{.*}} -> [[TILE:tile<([0-9]+x)+f32>]]
// CHECK-DAG: %[[ZERO:.*]] = constant <f32: 0.000000e+00> : [[TILE]]
// CHECK-DAG: %[[RESULT:.*]] = maxf %[[ZERO]], %[[ARG0]] propagate_nan : [[TILE]]
// CHECK-DAG: store_view_tko weak %[[RESULT]]
nv_tensor_ir.graph @relu_f32(%arg0: tensor<32x64xf32>) -> (tensor<32x64xf32>) {
  %result = relu_fwd %arg0 : tensor<32x64xf32>
  results %result : tensor<32x64xf32>
}

// -----

// Test SIGMOID(x) = 1 / (1 + exp(-x))
// CHECK-LABEL: entry @sigmoid_f32(
// CHECK-DAG: %[[ARG0:.*]], %{{.*}} = load_view_tko {{.*}} -> [[TILE:tile<([0-9]+x)+f32>]]
// CHECK-DAG: %[[ONE:.*]] = constant <f32: 1.000000e+00> : [[TILE]]
// CHECK-DAG: %[[NEG:.*]] = negf %[[ARG0]] : [[TILE]]
// CHECK-DAG: %[[EXP:.*]] = exp %[[NEG]] : [[TILE]]
// CHECK-DAG: %[[ONEPLUS:.*]] = addf %[[EXP]], %[[ONE]] : [[TILE]]
// CHECK-DAG: %[[RESULT:.*]] = divf %[[ONE]], %[[ONEPLUS]] rounding<full> : [[TILE]]
// CHECK-DAG: store_view_tko weak %[[RESULT]]
nv_tensor_ir.graph @sigmoid_f32(%arg0: tensor<32x64xf32>) -> (tensor<32x64xf32>) {
  %result = sigmoid_fwd %arg0 : tensor<32x64xf32>
  results %result : tensor<32x64xf32>
}

// -----

// Test ERF(x) via Abramowitz-Stegun approximation (experimental=false).
// CHECK-LABEL: entry @erf_f32(
// CHECK-DAG: %[[ARG0:.*]], %{{.*}} = load_view_tko {{.*}} -> [[TILE:tile<([0-9]+x)+f32>]]
// CHECK-DAG: %[[C0:.*]] = constant <f32: 0.327591091> : [[TILE]]
// CHECK-DAG: %[[C1:.*]] = constant <f32: 0.254829586> : [[TILE]]
// CHECK-DAG: %[[C2:.*]] = constant <f32: -0.284496725> : [[TILE]]
// CHECK-DAG: %[[C3:.*]] = constant <f32: 1.42141378> : [[TILE]]
// CHECK-DAG: %[[C4:.*]] = constant <f32: -1.45315206> : [[TILE]]
// CHECK-DAG: %[[C5:.*]] = constant <f32: 1.06140542> : [[TILE]]
// CHECK-DAG: %[[ZERO:.*]] = constant <f32: 0.000000e+00> : [[TILE]]
// CHECK-DAG: %[[ONE:.*]] = constant <f32: 1.000000e+00> : [[TILE]]
// CHECK: %[[IS_NONNEG:.*]] = cmpf greater_than_or_equal ordered %[[ARG0]], %[[ZERO]]
// CHECK: %[[NEG:.*]] = negf %[[ARG0]] : [[TILE]]
// CHECK: %[[ABS:.*]] = select %[[IS_NONNEG]], %[[ARG0]], %[[NEG]] : {{.*}}, [[TILE]]
// CHECK: %[[MUL0:.*]] = mulf %[[C0]], %[[ABS]] : [[TILE]]
// CHECK: %[[ADD0:.*]] = addf {{.*}}%[[MUL0]]{{.*}} : [[TILE]]
// CHECK: %[[RECIP:.*]] = divf {{.*}}, %[[ADD0]] : [[TILE]]
// CHECK: %[[MUL1:.*]] = mulf %[[C5]], %[[RECIP]] : [[TILE]]
// CHECK: %[[ADD1:.*]] = addf %[[MUL1]], %[[C4]] : [[TILE]]
// CHECK: %[[MUL2:.*]] = mulf %[[ADD1]], %[[RECIP]] : [[TILE]]
// CHECK: %[[ADD2:.*]] = addf %[[MUL2]], %[[C3]] : [[TILE]]
// CHECK: %[[MUL3:.*]] = mulf %[[ADD2]], %[[RECIP]] : [[TILE]]
// CHECK: %[[ADD3:.*]] = addf %[[MUL3]], %[[C2]] : [[TILE]]
// CHECK: %[[MUL4:.*]] = mulf %[[ADD3]], %[[RECIP]] : [[TILE]]
// CHECK: %[[ADD4:.*]] = addf %[[MUL4]], %[[C1]] : [[TILE]]
// CHECK: %[[MUL5:.*]] = mulf %[[ADD4]], %[[RECIP]] : [[TILE]]
// CHECK: %[[SQUARE:.*]] = mulf %[[ABS]], %[[ABS]] : [[TILE]]
// CHECK: %[[NEG_SQUARE:.*]] = negf %[[SQUARE]] : [[TILE]]
// CHECK: %[[EXP:.*]] = exp %[[NEG_SQUARE]] : [[TILE]]
// CHECK: %[[SCALED:.*]] = mulf %[[MUL5]], %[[EXP]] : [[TILE]]
// CHECK: %[[POS:.*]] = subf %[[ONE]], %[[SCALED]] : [[TILE]]
// CHECK: %[[NEG_POS:.*]] = negf %[[POS]] : [[TILE]]
// CHECK: %[[RESULT:.*]] = select %[[IS_NONNEG]], %[[POS]], %[[NEG_POS]] : {{.*}}, [[TILE]]
// CHECK: store_view_tko weak %[[RESULT]]
nv_tensor_ir.graph @erf_f32(%arg0: tensor<32x64xf32>) -> (tensor<32x64xf32>) {
  %result = erf %arg0 : tensor<32x64xf32>
  results %result : tensor<32x64xf32>
}

// -----

// Test GELU(x) = 0.5 * x * (1 + erf(x / sqrt(2))) with approximated erf.
// CHECK-LABEL: entry @gelu_fwd_f32(
// CHECK-DAG: %[[ARG0:.*]], %{{.*}} = load_view_tko {{.*}} -> [[TILE:tile<([0-9]+x)+f32>]]
// CHECK-DAG: %[[SQRT2:.*]] = constant <f32: 1.414{{[0-9]+}}> : [[TILE]]
// LAYOUT-DAG: %[[HALF:.*]] = constant <f32: 5.000000e-01> : [[TILE]]
// LAYOUT-DAG: %[[XHALF:.*]] = mulf %[[ARG0]], %[[HALF]] : [[TILE]]
// CHECK-DAG: %[[C0:.*]] = constant <f32: 0.327591091> : [[TILE]]
// CHECK-DAG: %[[C1:.*]] = constant <f32: 0.254829586> : [[TILE]]
// CHECK-DAG: %[[C2:.*]] = constant <f32: -0.284496725> : [[TILE]]
// CHECK-DAG: %[[C3:.*]] = constant <f32: 1.42141378> : [[TILE]]
// CHECK-DAG: %[[C4:.*]] = constant <f32: -1.45315206> : [[TILE]]
// CHECK-DAG: %[[C5:.*]] = constant <f32: 1.06140542> : [[TILE]]
// CHECK-DAG: %[[DIV:.*]] = divf %[[ARG0]], %[[SQRT2]] rounding<full> : [[TILE]]
// CHECK: %[[IS_NONNEG:.*]] = cmpf greater_than_or_equal ordered %[[DIV]], {{.*}}
// CHECK: %[[NEG:.*]] = negf %[[DIV]] : [[TILE]]
// CHECK: %[[ABS:.*]] = select %[[IS_NONNEG]], %[[DIV]], %[[NEG]] : {{.*}}, [[TILE]]
// CHECK: %[[MUL0:.*]] = mulf %[[C0]], %[[ABS]] : [[TILE]]
// CHECK: %[[ADD0:.*]] = addf {{.*}}%[[MUL0]]{{.*}} : [[TILE]]
// CHECK: %[[RECIP:.*]] = divf {{.*}}, %[[ADD0]] : [[TILE]]
// CHECK: %[[MUL1:.*]] = mulf %[[C5]], %[[RECIP]] : [[TILE]]
// CHECK: %[[ADD1:.*]] = addf %[[MUL1]], %[[C4]] : [[TILE]]
// CHECK: %[[MUL2:.*]] = mulf %[[ADD1]], %[[RECIP]] : [[TILE]]
// CHECK: %[[ADD2:.*]] = addf %[[MUL2]], %[[C3]] : [[TILE]]
// CHECK: %[[MUL3:.*]] = mulf %[[ADD2]], %[[RECIP]] : [[TILE]]
// CHECK: %[[ADD3:.*]] = addf %[[MUL3]], %[[C2]] : [[TILE]]
// CHECK: %[[MUL4:.*]] = mulf %[[ADD3]], %[[RECIP]] : [[TILE]]
// CHECK: %[[ADD4:.*]] = addf %[[MUL4]], %[[C1]] : [[TILE]]
// CHECK: %[[MUL5:.*]] = mulf %[[ADD4]], %[[RECIP]] : [[TILE]]
// CHECK: %[[SQUARE:.*]] = mulf %[[ABS]], %[[ABS]] : [[TILE]]
// CHECK: %[[NEG_SQUARE:.*]] = negf %[[SQUARE]] : [[TILE]]
// CHECK: %[[EXP:.*]] = exp %[[NEG_SQUARE]] : [[TILE]]
// CHECK: %[[SCALED:.*]] = mulf %[[MUL5]], %[[EXP]] : [[TILE]]
// CHECK: %[[POS:.*]] = subf {{.*}}, %[[SCALED]] : [[TILE]]
// CHECK: %[[NEG_POS:.*]] = negf %[[POS]] : [[TILE]]
// CHECK: %[[ERF:.*]] = select %[[IS_NONNEG]], %[[POS]], %[[NEG_POS]] : {{.*}}, [[TILE]]
// Only the erf value's data flow is relevant for the final add.
// CHECK-DAG: %[[ADD:.*]] = addf %[[ERF]], {{.*}} : [[TILE]]
// AFFINE-DAG: %[[HALF:.*]] = constant <f32: 5.000000e-01> : [[TILE]]
// AFFINE-DAG: %[[XHALF:.*]] = mulf %[[ARG0]], %[[HALF]] : [[TILE]]
// CHECK: %[[RESULT:.*]] = mulf %[[XHALF]], %[[ADD]] : [[TILE]]
// CHECK: store_view_tko weak %[[RESULT]]
nv_tensor_ir.graph @gelu_fwd_f32(%arg0: tensor<32x64xf32>) -> (tensor<32x64xf32>) {
  %result = gelu_fwd %arg0 : tensor<32x64xf32>
  results %result : tensor<32x64xf32>
}

// -----

// Test GELU(x) ≈ 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x^3)))
// CHECK-LABEL: entry @gelu_approx_tanh_f32(
//   CHECK-DAG:   %[[ARG0:.*]], %{{.*}} = load_view_tko {{.*}} -> [[TILE:tile<([0-9]+x)+f32>]]
//   CHECK-DAG:   %[[CST1:.*]] = constant <f32: 0.797884583> : [[TILE]]
//   CHECK-DAG:   %[[CST2:.*]] = constant <f32: 4.471500e-02> : [[TILE]]
//   CHECK-DAG:   %[[ONE:.*]] = constant <f32: 1.000000e+00> : [[TILE]]
//   CHECK-DAG:   %[[HALF:.*]] = constant <f32: 5.000000e-01> : [[TILE]]
//   CHECK-DAG:   %[[XSQR:.*]] = mulf %[[ARG0]], %[[ARG0]] : [[TILE]]
//   CHECK-DAG:   %[[XCUBE:.*]] = mulf %[[XSQR]], %[[ARG0]] : [[TILE]]
//   CHECK-DAG:   %[[MUL1:.*]] = mulf %[[XCUBE]], %[[CST2]] : [[TILE]]
//  AFFINE-DAG:   %[[ADD1:.*]] = addf %[[ARG0]], %[[MUL1]] : [[TILE]]
//  LAYOUT-DAG:   %[[ADD1:.*]] = addf %[[MUL1]], %[[ARG0]] : [[TILE]]
//   CHECK-DAG:   %[[MUL2:.*]] = mulf %[[ADD1]], %[[CST1]] : [[TILE]]
//   CHECK-DAG:   %[[TANH:.*]] = tanh %[[MUL2]] : [[TILE]]
//   CHECK-DAG:   %[[ADD2:.*]] = addf %[[TANH]], %[[ONE]] : [[TILE]]
//   CHECK-DAG:   %[[XHALF:.*]] = mulf %[[ARG0]], %[[HALF]] : [[TILE]]
//   CHECK-DAG:   %[[RESULT:.*]] = mulf %[[XHALF]], %[[ADD2]] : [[TILE]]
//       CHECK:   store_view_tko weak %[[RESULT]]
nv_tensor_ir.graph @gelu_approx_tanh_f32(%arg0: tensor<32x64xf32>) -> (tensor<32x64xf32>) {
  %result = gelu_approx_tanh_fwd %arg0 : tensor<32x64xf32>
  results %result : tensor<32x64xf32>
}

// -----

// Test SOFTPLUS(x) = (max(z, 0) + log1p(exp(-|z|))) / β with z = β * x
// CHECK-LABEL: entry @softplus_f32(
//   CHECK-DAG:   %[[X:.*]], %{{.*}} = load_view_tko {{.*}} -> [[TILE:tile<([0-9]+x)+f32>]]
//   CHECK-DAG:   %[[BETA:.*]] = constant <f32: 2.000000e+00> : [[TILE]]
//   CHECK-DAG:   %[[ZERO:.*]] = constant <f32: 0.000000e+00> : [[TILE]]
//   CHECK-DAG:   %[[ONE:.*]] = constant <f32: 1.000000e+00> : [[TILE]]
//   CHECK-DAG:   %[[INF:.*]] = constant <f32: 0x7F800000> : [[TILE]]
//   CHECK-DAG:   %[[SCALED:.*]] = mulf %[[X]], %[[BETA]] : [[TILE]]
//   CHECK-DAG:   %[[POSITIVE:.*]] = cmpf greater_than ordered %[[SCALED]], %{{.*}} : [[TILE]] -> [[PRED:tile<([0-9]+x)+i1>]]
//   CHECK-DAG:   %[[LINEAR:.*]] = select %[[POSITIVE]], %[[X]], %[[ZERO]] : [[PRED]], [[TILE]]
//   CHECK-DAG:   %[[ABS:.*]] = absf %[[SCALED]] : [[TILE]]
//   CHECK-DAG:   %[[NEG:.*]] = negf %[[ABS]] : [[TILE]]
//   CHECK-DAG:   %[[EXP:.*]] = exp %[[NEG]] : [[TILE]]
//   CHECK-DAG:   %[[U:.*]] = addf %[[EXP]], %[[ONE]] : [[TILE]]
//   CHECK-DAG:   %[[IS_INF:.*]] = cmpf equal ordered %[[U]], %[[INF]] : [[TILE]] -> [[PRED]]
//   CHECK-DAG:   %[[IS_ONE:.*]] = cmpf equal ordered %[[U]], %[[ONE]] : [[TILE]] -> [[PRED]]
//   CHECK-DAG:   %[[LOG:.*]] = log %[[U]] : [[TILE]]
//   CHECK-DAG:   %[[UM1:.*]] = subf %[[U]], %[[ONE]] : [[TILE]]
//   CHECK-DAG:   %[[RATIO:.*]] = divf %[[EXP]], %[[UM1]] rounding<full> : [[TILE]]
//   CHECK-DAG:   %[[APPROX:.*]] = mulf %[[LOG]], %[[RATIO]] : [[TILE]]
//   CHECK-DAG:   %[[SEL_ONE:.*]] = select %[[IS_ONE]], %[[EXP]], %[[APPROX]] : [[PRED]], [[TILE]]
//   CHECK-DAG:   %[[LOG1P:.*]] = select %[[IS_INF]], %[[U]], %[[SEL_ONE]] : [[PRED]], [[TILE]]
//   CHECK-DAG:   %[[CORRECTION:.*]] = divf %[[LOG1P]], %[[BETA]] rounding<full> : [[TILE]]
//   CHECK-DAG:   %[[RESULT:.*]] = addf %[[LINEAR]], %[[CORRECTION]] : [[TILE]]
//       CHECK:   store_view_tko weak %[[RESULT]],
nv_tensor_ir.graph @softplus_f32(%arg0: tensor<32x64xf32>) -> (tensor<32x64xf32>) {
  %result = softplus_fwd <beta=2.0> %arg0 : tensor<32x64xf32>
  results %result : tensor<32x64xf32>
}

// -----

// Test SWISH(x) = x / (1 + exp(-β * x))
// CHECK-LABEL: entry @swish_f32(
//   CHECK-DAG:   %[[X:.*]], %{{.*}} = load_view_tko {{.*}} -> [[TILE:tile<([0-9]+x)+f32>]]
//   CHECK-DAG:   %[[BETA:.*]] = constant <f32: 2.000000e+00> : [[TILE]]
//   CHECK-DAG:   %[[ONE:.*]] = constant <f32: 1.000000e+00> : [[TILE]]
//   CHECK-DAG:   %[[SCALED:.*]] = mulf %[[X]], %[[BETA]] : [[TILE]]
//   CHECK-DAG:   %[[NEG:.*]] = negf %[[SCALED]] : [[TILE]]
//   CHECK-DAG:   %[[EXP:.*]] = exp %[[NEG]] : [[TILE]]
//   CHECK-DAG:   %[[DENOM:.*]] = addf %[[EXP]], %[[ONE]] : [[TILE]]
//   CHECK-DAG:   %[[RESULT:.*]] = divf %[[X]], %[[DENOM]] rounding<full> : [[TILE]]
//       CHECK:   store_view_tko weak %[[RESULT]],
nv_tensor_ir.graph @swish_f32(%arg0: tensor<32x64xf32>) -> (tensor<32x64xf32>) {
  %result = swish_fwd <beta=2.0> %arg0 : tensor<32x64xf32>
  results %result : tensor<32x64xf32>
}

// -----

// Test ELU(x) = {x if x > 0; β * expm1(x) if x ≤ 0}, expm1(x) = 2t / (1 - t), t = tanh(x / 2)
// CHECK-LABEL: entry @elu_f32(
//   CHECK-DAG:   %[[X:.*]], %{{.*}} = load_view_tko {{.*}} -> [[TILE:tile<([0-9]+x)+f32>]]
//   CHECK-DAG:   %[[HALF:.*]] = constant <f32: 5.000000e-01> : [[TILE]]
//   CHECK-DAG:   %[[ONE:.*]] = constant <f32: 1.000000e+00> : [[TILE]]
//   CHECK-DAG:   %[[BETA:.*]] = constant <f32: 2.000000e+00> : [[TILE]]
//   CHECK-DAG:   %[[ZERO:.*]] = constant <f32: 0.000000e+00> : [[TILE]]
//   CHECK-DAG:   %[[POSITIVE:.*]] = cmpf greater_than ordered %[[X]], %[[ZERO]] : [[TILE]] -> [[PRED:tile<([0-9]+x)+i1>]]
//   CHECK-DAG:   %[[HALF_X:.*]] = mulf %[[X]], %[[HALF]] : [[TILE]]
//   CHECK-DAG:   %[[T:.*]] = tanh %[[HALF_X]] : [[TILE]]
//   CHECK-DAG:   %[[TWICE_T:.*]] = addf %[[T]], %[[T]] : [[TILE]]
//   CHECK-DAG:   %[[DENOM:.*]] = subf %[[ONE]], %[[T]] : [[TILE]]
//   CHECK-DAG:   %[[EXPM1:.*]] = divf %[[TWICE_T]], %[[DENOM]] rounding<full> : [[TILE]]
//   CHECK-DAG:   %[[NEGATIVE:.*]] = mulf %[[EXPM1]], %[[BETA]] : [[TILE]]
//   CHECK-DAG:   %[[RESULT:.*]] = select %[[POSITIVE]], %[[X]], %[[NEGATIVE]] : [[PRED]], [[TILE]]
//       CHECK:   store_view_tko weak %[[RESULT]],
nv_tensor_ir.graph @elu_f32(%arg0: tensor<32x64xf32>) -> (tensor<32x64xf32>) {
  %result = elu_fwd <beta=2.0> %arg0 : tensor<32x64xf32>
  results %result : tensor<32x64xf32>
}
