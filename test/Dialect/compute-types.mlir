// RUN: tensor_ir-opt %s -split-input-file | tensor_ir-opt -split-input-file | FileCheck %s

// fp8 arithmetic is valid, including composite operations with a compute type.
// CHECK-LABEL: nv_tensor_ir.graph @fp8_arithmetic(
//  CHECK-SAME:    %[[A:[^:]+]]: tensor<8xf8E4M3FN>, %[[B:[^:]+]]: tensor<8xf8E5M2>
//       CHECK:   %[[SUM:.*]] = add %[[A]], %[[A]] : tensor<8xf8E4M3FN>
//       CHECK:   %[[SIG:.*]] = sigmoid_fwd %[[SUM]] : tensor<8xf8E4M3FN>
//       CHECK:   %[[ELU:.*]] = elu_fwd<beta = 1.000000e+00 : f32> %[[SIG]] : tensor<8xf8E4M3FN>
//       CHECK:   %[[EXP:.*]] = exp %[[B]] {{.*}} : tensor<8xf8E5M2>
//       CHECK:   %[[GT:.*]] = cmp %[[EXP]] ogt %[[B]] : tensor<8xf8E5M2>
//       CHECK:   %[[TOTAL:.*]] = reduce(%[[B]]) <dimensions = [0], reduction_mode = <add>> : tensor<8xf8E5M2> -> tensor<1xf8E5M2>
//       CHECK:   results %[[ELU]], %[[EXP]], %[[GT]], %[[TOTAL]]
nv_tensor_ir.graph @fp8_arithmetic(%a: tensor<8xf8E4M3FN>, %b: tensor<8xf8E5M2>)
    -> (tensor<8xf8E4M3FN>, tensor<8xf8E5M2>, tensor<8xi1>, tensor<1xf8E5M2>) {
  %sum = add %a, %a : tensor<8xf8E4M3FN>
  %sigmoid = sigmoid_fwd %sum : tensor<8xf8E4M3FN>
  %elu = elu_fwd <beta = 1.0 : f32> %sigmoid : tensor<8xf8E4M3FN>
  %exp = exp %b <{rounding_mode = #nv_tensor_ir.exp_rounding_mode<approx>}> : tensor<8xf8E5M2>
  %gt = cmp %exp ogt %b : tensor<8xf8E5M2>
  %total = reduce(%b) <dimensions = [0], reduction_mode = <add>> : tensor<8xf8E5M2> -> tensor<1xf8E5M2>
  results %elu, %exp, %gt, %total : tensor<8xf8E4M3FN>, tensor<8xf8E5M2>, tensor<8xi1>, tensor<1xf8E5M2>
}

// -----

// Storage formats pass through data movement and conversion.
// CHECK-LABEL: nv_tensor_ir.graph @fp4_storage(
//  CHECK-SAME:    %[[X:[^:]+]]: tensor<16x1xf4E2M1FN>
//       CHECK:   %[[WIDE:.*]] = broadcast %[[X]] : tensor<16x1xf4E2M1FN> -> tensor<16x8xf4E2M1FN>
//       CHECK:   %[[RESULT:.*]] = convert %[[WIDE]] : tensor<16x8xf4E2M1FN> -> tensor<16x8xf32>
//       CHECK:   results %[[RESULT]]
nv_tensor_ir.graph @fp4_storage(%x: tensor<16x1xf4E2M1FN>) -> tensor<16x8xf32> {
  %wide = broadcast %x : tensor<16x1xf4E2M1FN> -> tensor<16x8xf4E2M1FN>
  %result = convert %wide : tensor<16x8xf4E2M1FN> -> tensor<16x8xf32>
  results %result : tensor<16x8xf32>
}

// -----

// CHECK-LABEL: func.func @reduction_compute_types(
//  CHECK-SAME:    %[[X:[^:]+]]: tensor<8xf32>
//       CHECK:   %[[A:.*]] = nv_tensor_ir.reduce(%[[X]]) <dimensions = [0], reduction_mode = <add>, compute_type = f16> : tensor<8xf32> -> tensor<1xf32>
//       CHECK:   %[[B:.*]] = nv_tensor_ir.reduce(%[[X]]) <dimensions = [0], reduction_mode = <avg>, compute_type = bf16> : tensor<8xf32> -> tensor<1xf32>
//       CHECK:   %[[C:.*]] = nv_tensor_ir.reduce(%[[X]]) <dimensions = [0], reduction_mode = <min>, compute_type = f32> : tensor<8xf32> -> tensor<1xf16>
//       CHECK:   %[[D:.*]] = nv_tensor_ir.reduce(%[[X]]) <dimensions = [0], reduction_mode = <norm2>, compute_type = f64> : tensor<8xf32> -> tensor<1xf32>
//       CHECK:   return %[[A]], %[[B]], %[[C]], %[[D]]
func.func @reduction_compute_types(%x: tensor<8xf32>)
    -> (tensor<1xf32>, tensor<1xf32>, tensor<1xf16>, tensor<1xf32>) {
  %a = nv_tensor_ir.reduce(%x) <dimensions = [0], reduction_mode = <add>, compute_type = f16> : tensor<8xf32> -> tensor<1xf32>
  %b = nv_tensor_ir.reduce(%x) <dimensions = [0], reduction_mode = <avg>, compute_type = bf16> : tensor<8xf32> -> tensor<1xf32>
  %c = nv_tensor_ir.reduce(%x) <dimensions = [0], reduction_mode = <min>, compute_type = f32> : tensor<8xf32> -> tensor<1xf16>
  %d = nv_tensor_ir.reduce(%x) <dimensions = [0], reduction_mode = <norm2>, compute_type = f64> : tensor<8xf32> -> tensor<1xf32>
  return %a, %b, %c, %d : tensor<1xf32>, tensor<1xf32>, tensor<1xf16>, tensor<1xf32>
}
