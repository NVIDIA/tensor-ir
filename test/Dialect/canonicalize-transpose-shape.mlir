// RUN: tensor_ir-opt %s --split-input-file -canonicalize | FileCheck %s

// Equal input and output shapes do not make a transpose an identity: for
// [[a,b],[c,d]], exchanging axes yields [[a,c],[b,d]].
// CHECK-LABEL: nv_tensor_ir.graph @keep_square_transpose
// CHECK-SAME:  %[[INPUT:.*]]: tensor<2x2xf32>
// CHECK:       %[[RESULT:.*]] = transpose %[[INPUT]] permutation = [1, 0]
// CHECK-SAME:    : tensor<2x2xf32> -> tensor<2x2xf32>
// CHECK:       results %[[RESULT]] : tensor<2x2xf32>
nv_tensor_ir.graph @keep_square_transpose(%input: tensor<2x2xf32>)
    -> tensor<2x2xf32> {
  %result = transpose %input permutation = [1, 0]
      : tensor<2x2xf32> -> tensor<2x2xf32>
  results %result : tensor<2x2xf32>
}

// -----

// Unknown extents likewise do not imply equal coordinates or an identity map.
// CHECK-LABEL: nv_tensor_ir.graph @keep_dynamic_transpose
// CHECK-SAME:  %[[INPUT:.*]]: tensor<?x?xf32>
// CHECK:       %[[RESULT:.*]] = transpose %[[INPUT]] permutation = [1, 0]
// CHECK-SAME:    : tensor<?x?xf32> -> tensor<?x?xf32>
// CHECK:       results %[[RESULT]] : tensor<?x?xf32>
nv_tensor_ir.graph @keep_dynamic_transpose(%input: tensor<?x?xf32>)
    -> tensor<?x?xf32> {
  %result = transpose %input permutation = [1, 0]
      : tensor<?x?xf32> -> tensor<?x?xf32>
  results %result : tensor<?x?xf32>
}

// -----

// Swapping axes twice is identity regardless of runtime extents:
// [1,0] composed with [1,0] is [0,1].
// CHECK-LABEL: nv_tensor_ir.graph @fold_dynamic_inverse_transposes
// CHECK-SAME:  %[[INPUT:.*]]: tensor<?x?xf32>
// CHECK-NOT:   transpose
// CHECK:       results %[[INPUT]] : tensor<?x?xf32>
nv_tensor_ir.graph @fold_dynamic_inverse_transposes(%input: tensor<?x?xf32>)
    -> tensor<?x?xf32> {
  %first = transpose %input permutation = [1, 0]
      : tensor<?x?xf32> -> tensor<?x?xf32>
  %result = transpose %first permutation = [1, 0]
      : tensor<?x?xf32> -> tensor<?x?xf32>
  results %result : tensor<?x?xf32>
}
