// REQUIRES: stablehlo
// RUN: tensor_ir-opt %s --split-input-file --convert-stablehlo-to-tensor-ir | FileCheck %s

// CHECK-LABEL: nv_tensor_ir.graph @shape_ops
// CHECK-SAME: (%[[A:.+]]: tensor<2x3xf32>, %[[B:.+]]: tensor<2x5xf32>)
func.func @shape_ops(%a: tensor<2x3xf32>, %b: tensor<2x5xf32>) -> tensor<2x8xf32> {
  // CHECK-NEXT: %[[T:.+]] = transpose %[[A]] permutation = [1, 0] : tensor<2x3xf32> -> tensor<3x2xf32>
  %0 = stablehlo.transpose %a, dims = [1, 0] : (tensor<2x3xf32>) -> tensor<3x2xf32>
  // CHECK-NEXT: %[[R:.+]] = reshape %[[T]] : tensor<3x2xf32> -> tensor<2x3xf32>
  %1 = stablehlo.reshape %0 : (tensor<3x2xf32>) -> tensor<2x3xf32>
  // CHECK-NEXT: %[[C:.+]] = concatenate %[[R]], %[[B]] dimension = 1
  %2 = stablehlo.concatenate %1, %b, dim = 1 : (tensor<2x3xf32>, tensor<2x5xf32>) -> tensor<2x8xf32>
  // CHECK-NEXT: results %[[C]]
  return %2 : tensor<2x8xf32>
}

// -----

// CHECK-LABEL: nv_tensor_ir.graph @slice
// CHECK-SAME: (%[[A:.+]]: tensor<8x16xf32>)
func.func @slice(%a: tensor<8x16xf32>) -> tensor<2x8xf32> {
  // CHECK-NEXT: %[[S:.+]] = slice %[[A]] starts = [1, 0] limits = [5, 16] strides = [2, 2]
  %0 = stablehlo.slice %a [1:5:2, 0:16:2] : (tensor<8x16xf32>) -> tensor<2x8xf32>
  // CHECK-NEXT: results %[[S]]
  return %0 : tensor<2x8xf32>
}

// -----

// CHECK-LABEL: nv_tensor_ir.graph @iota_and_constants
func.func @iota_and_constants() -> (tensor<4x3xi32>, tensor<2xi32>, tensor<2xi64>, tensor<2xui32>, tensor<2xi1>) {
  // CHECK-NEXT: %[[IOTA:.+]] = iota dimension = 1 : tensor<4x3xsi32>
  %0 = stablehlo.iota dim = 1 : tensor<4x3xi32>
  // The raw storage is kept when the integer becomes signed.
  // CHECK-NEXT: %[[C0:.+]] = constant dense<[1, -2]> : tensor<2xsi32>
  %1 = stablehlo.constant dense<[1, -2]> : tensor<2xi32>
  // CHECK-NEXT: %[[C1:.+]] = constant dense<[-1, 9223372036854775807]> : tensor<2xsi64>
  %2 = stablehlo.constant dense<[-1, 9223372036854775807]> : tensor<2xi64>
  // CHECK-NEXT: %[[C2:.+]] = constant dense<[1, 4294967295]> : tensor<2xui32>
  %3 = stablehlo.constant dense<[1, 4294967295]> : tensor<2xui32>
  // CHECK-NEXT: %[[C3:.+]] = constant dense<[true, false]> : tensor<2xi1>
  %4 = stablehlo.constant dense<[true, false]> : tensor<2xi1>
  // CHECK-NEXT: results %[[IOTA]], %[[C0]], %[[C1]], %[[C2]], %[[C3]]
  return %0, %1, %2, %3, %4 : tensor<4x3xi32>, tensor<2xi32>, tensor<2xi64>, tensor<2xui32>, tensor<2xi1>
}

// -----

// The input dimensions are first put in output order, then reshaped to the
// output rank and broadcast along the unit dimensions. No-op broadcasts are
// elided.
// CHECK-LABEL: nv_tensor_ir.graph @broadcast_in_dim
// CHECK-SAME: (%[[V:.+]]: tensor<3xf32>, %[[M:.+]]: tensor<2x3xf32>, %[[U:.+]]: tensor<16x1x64xf32>)
func.func @broadcast_in_dim(%v: tensor<3xf32>, %m: tensor<2x3xf32>, %u: tensor<16x1x64xf32>) -> (tensor<4x3xf32>, tensor<3x2xf32>, tensor<16x32x64xf32>, tensor<3xf32>) {
  // CHECK-NEXT: %[[VR:.+]] = reshape %[[V]] : tensor<3xf32> -> tensor<1x3xf32>
  // CHECK-NEXT: %[[VB:.+]] = broadcast %[[VR]] : tensor<1x3xf32> -> tensor<4x3xf32>
  %0 = stablehlo.broadcast_in_dim %v, dims = [1] : (tensor<3xf32>) -> tensor<4x3xf32>
  // Unsorted dimensions: only a transpose is needed.
  // CHECK-NEXT: %[[MT:.+]] = transpose %[[M]] permutation = [1, 0] : tensor<2x3xf32> -> tensor<3x2xf32>
  %1 = stablehlo.broadcast_in_dim %m, dims = [1, 0] : (tensor<2x3xf32>) -> tensor<3x2xf32>
  // Same rank: only a broadcast is needed.
  // CHECK-NEXT: %[[UB:.+]] = broadcast %[[U]] : tensor<16x1x64xf32> -> tensor<16x32x64xf32>
  %2 = stablehlo.broadcast_in_dim %u, dims = [0, 1, 2] : (tensor<16x1x64xf32>) -> tensor<16x32x64xf32>
  // No-op broadcast is elided.
  %3 = stablehlo.broadcast_in_dim %v, dims = [0] : (tensor<3xf32>) -> tensor<3xf32>
  // CHECK-NEXT: results %[[VB]], %[[MT]], %[[UB]], %[[V]]
  return %0, %1, %2, %3 : tensor<4x3xf32>, tensor<3x2xf32>, tensor<16x32x64xf32>, tensor<3xf32>
}

// -----

// bitcast_convert reinterprets the bits of elements of the same width; an
// identical converted type is the identity.
// CHECK-LABEL: nv_tensor_ir.graph @bitcast_convert
// CHECK-SAME: (%[[A:.+]]: tensor<4x2xf32>, %[[B:.+]]: tensor<4x2xui32>)
func.func @bitcast_convert(%a: tensor<4x2xf32>, %b: tensor<4x2xui32>) -> (tensor<4x2xi32>, tensor<4x2xf32>, tensor<4x2xf32>) {
  // CHECK-NEXT: %[[X:.+]] = bitcast %[[A]] : tensor<4x2xf32> -> tensor<4x2xsi32>
  %0 = stablehlo.bitcast_convert %a : (tensor<4x2xf32>) -> tensor<4x2xi32>
  // CHECK-NEXT: %[[Y:.+]] = bitcast %[[B]] : tensor<4x2xui32> -> tensor<4x2xf32>
  %1 = stablehlo.bitcast_convert %b : (tensor<4x2xui32>) -> tensor<4x2xf32>
  %2 = stablehlo.bitcast_convert %a : (tensor<4x2xf32>) -> tensor<4x2xf32>
  // CHECK-NEXT: results %[[X]], %[[Y]], %[[A]]
  return %0, %1, %2 : tensor<4x2xi32>, tensor<4x2xf32>, tensor<4x2xf32>
}

// -----

// Resource-backed integer constants preserve their resource handle over the
// converted signed integer type.
// CHECK-LABEL: nv_tensor_ir.graph @dense_resource_constant
// CHECK-NEXT: %[[R:.+]] = constant dense_resource<blob> : tensor<2xsi32>
// CHECK-NEXT: results %[[R]] : tensor<2xsi32>
func.func @dense_resource_constant() -> tensor<2xi32> {
  %0 = stablehlo.constant dense_resource<blob> : tensor<2xi32>
  return %0 : tensor<2xi32>
}

{-#
  dialect_resources: {
    builtin: {
      blob: "0x040000000100000002000000"
    }
  }
#-}
