// RUN: tensor_ir-opt %s | FileCheck %s
// RUN: tensor_ir-opt %s | tensor_ir-opt | FileCheck %s
// RUN: tensor_ir-opt %s --mlir-print-op-generic | tensor_ir-opt | FileCheck %s
// RUN: tensor_ir-opt %s --emit-bytecode | tensor_ir-opt | FileCheck %s
// Tests parsing and printing of the valid forms of bitcast. Invalid forms are
// in bitcast-invalid.mlir.

// CHECK-LABEL: func.func @float_to_signed
// CHECK-SAME:    (%[[IN:.+]]: tensor<1024x16xf32>)
// CHECK:         %[[OUT:.+]] = nv_tensor_ir.bitcast %[[IN]] : tensor<1024x16xf32> -> tensor<1024x16xsi32>
// CHECK:         return %[[OUT]]
func.func @float_to_signed(%in: tensor<1024x16xf32>) -> tensor<1024x16xsi32> {
  %out = nv_tensor_ir.bitcast %in : tensor<1024x16xf32> -> tensor<1024x16xsi32>
  return %out : tensor<1024x16xsi32>
}

// CHECK-LABEL: func.func @float_to_unsigned
// CHECK-SAME:    (%[[IN:.+]]: tensor<8xf32>)
// CHECK:         %[[OUT:.+]] = nv_tensor_ir.bitcast %[[IN]] : tensor<8xf32> -> tensor<8xui32>
// CHECK:         return %[[OUT]]
func.func @float_to_unsigned(%in: tensor<8xf32>) -> tensor<8xui32> {
  %out = nv_tensor_ir.bitcast %in : tensor<8xf32> -> tensor<8xui32>
  return %out : tensor<8xui32>
}

// CHECK-LABEL: func.func @unsigned_to_float
// CHECK-SAME:    (%[[IN:.+]]: tensor<8xui32>)
// CHECK:         %[[OUT:.+]] = nv_tensor_ir.bitcast %[[IN]] : tensor<8xui32> -> tensor<8xf32>
// CHECK:         return %[[OUT]]
func.func @unsigned_to_float(%in: tensor<8xui32>) -> tensor<8xf32> {
  %out = nv_tensor_ir.bitcast %in : tensor<8xui32> -> tensor<8xf32>
  return %out : tensor<8xf32>
}

// Between integers of different signedness.
// CHECK-LABEL: func.func @signed_to_unsigned
// CHECK-SAME:    (%[[IN:.+]]: tensor<8xsi64>)
// CHECK:         %[[OUT:.+]] = nv_tensor_ir.bitcast %[[IN]] : tensor<8xsi64> -> tensor<8xui64>
// CHECK:         return %[[OUT]]
func.func @signed_to_unsigned(%in: tensor<8xsi64>) -> tensor<8xui64> {
  %out = nv_tensor_ir.bitcast %in : tensor<8xsi64> -> tensor<8xui64>
  return %out : tensor<8xui64>
}

// Between floating-point types of the same width.
// CHECK-LABEL: func.func @bf16_to_f16
// CHECK-SAME:    (%[[IN:.+]]: tensor<8xbf16>)
// CHECK:         %[[OUT:.+]] = nv_tensor_ir.bitcast %[[IN]] : tensor<8xbf16> -> tensor<8xf16>
// CHECK:         return %[[OUT]]
func.func @bf16_to_f16(%in: tensor<8xbf16>) -> tensor<8xf16> {
  %out = nv_tensor_ir.bitcast %in : tensor<8xbf16> -> tensor<8xf16>
  return %out : tensor<8xf16>
}

// CHECK-LABEL: func.func @f64_to_signed
// CHECK-SAME:    (%[[IN:.+]]: tensor<8xf64>)
// CHECK:         %[[OUT:.+]] = nv_tensor_ir.bitcast %[[IN]] : tensor<8xf64> -> tensor<8xsi64>
// CHECK:         return %[[OUT]]
func.func @f64_to_signed(%in: tensor<8xf64>) -> tensor<8xsi64> {
  %out = nv_tensor_ir.bitcast %in : tensor<8xf64> -> tensor<8xsi64>
  return %out : tensor<8xsi64>
}

// CHECK-LABEL: func.func @fp8_to_unsigned
// CHECK-SAME:    (%[[IN:.+]]: tensor<8xf8E4M3FN>)
// CHECK:         %[[OUT:.+]] = nv_tensor_ir.bitcast %[[IN]] : tensor<8xf8E4M3FN> -> tensor<8xui8>
// CHECK:         return %[[OUT]]
func.func @fp8_to_unsigned(%in: tensor<8xf8E4M3FN>) -> tensor<8xui8> {
  %out = nv_tensor_ir.bitcast %in : tensor<8xf8E4M3FN> -> tensor<8xui8>
  return %out : tensor<8xui8>
}

// Dynamic extents and rank 0.
// CHECK-LABEL: func.func @dynamic
// CHECK-SAME:    (%[[IN:.+]]: tensor<?x4xf32>)
// CHECK:         %[[OUT:.+]] = nv_tensor_ir.bitcast %[[IN]] : tensor<?x4xf32> -> tensor<?x4xsi32>
// CHECK:         return %[[OUT]]
func.func @dynamic(%in: tensor<?x4xf32>) -> tensor<?x4xsi32> {
  %out = nv_tensor_ir.bitcast %in : tensor<?x4xf32> -> tensor<?x4xsi32>
  return %out : tensor<?x4xsi32>
}

// CHECK-LABEL: func.func @scalar
// CHECK-SAME:    (%[[IN:.+]]: tensor<f32>)
// CHECK:         %[[OUT:.+]] = nv_tensor_ir.bitcast %[[IN]] : tensor<f32> -> tensor<si32>
// CHECK:         return %[[OUT]]
func.func @scalar(%in: tensor<f32>) -> tensor<si32> {
  %out = nv_tensor_ir.bitcast %in : tensor<f32> -> tensor<si32>
  return %out : tensor<si32>
}
