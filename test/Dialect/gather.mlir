// RUN: tensor_ir-opt %s | FileCheck %s
// RUN: tensor_ir-opt %s | tensor_ir-opt | FileCheck %s
// RUN: tensor_ir-opt %s --mlir-print-op-generic | tensor_ir-opt | FileCheck %s
// RUN: tensor_ir-opt %s --emit-bytecode | tensor_ir-opt | FileCheck %s
// Tests parsing and printing of the valid forms of gather. Invalid forms are in
// gather-invalid.mlir.

// The default mode, clamp, and no batch dimensions are not printed.
// CHECK-LABEL: func.func @gather_rows
// CHECK-SAME:    (%[[SRC:.+]]: tensor<8192x128xf32>, %[[IDX:.+]]: tensor<64x1xsi32>)
// CHECK:         %[[OUT:.+]] = nv_tensor_ir.gather %[[SRC]][%[[IDX]]] dims = [0] : tensor<8192x128xf32>, tensor<64x1xsi32> -> tensor<64x1x128xf32>
// CHECK:         return %[[OUT]]
func.func @gather_rows(%src: tensor<8192x128xf32>, %idx: tensor<64x1xsi32>) -> tensor<64x1x128xf32> {
  %out = nv_tensor_ir.gather %src[%idx] dims = [0] : tensor<8192x128xf32>, tensor<64x1xsi32> -> tensor<64x1x128xf32>
  return %out : tensor<64x1x128xf32>
}

// CHECK-LABEL: func.func @gather_defaults_are_not_printed
// CHECK-SAME:    (%[[SRC:.+]]: tensor<8x4xf32>, %[[IDX:.+]]: tensor<2x1xsi32>)
// CHECK:         %[[OUT:.+]] = nv_tensor_ir.gather %[[SRC]][%[[IDX]]] dims = [0] : tensor<8x4xf32>, tensor<2x1xsi32> -> tensor<2x1x4xf32>
// CHECK:         return %[[OUT]]
func.func @gather_defaults_are_not_printed(%src: tensor<8x4xf32>, %idx: tensor<2x1xsi32>) -> tensor<2x1x4xf32> {
  %out = nv_tensor_ir.gather %src[%idx] dims = [0] batch_dims = 0 mode = clamp : tensor<8x4xf32>, tensor<2x1xsi32> -> tensor<2x1x4xf32>
  return %out : tensor<2x1x4xf32>
}

// CHECK-LABEL: func.func @gather_zero_fill
// CHECK-SAME:    (%[[SRC:.+]]: tensor<8x128xf32>, %[[IDX:.+]]: tensor<16x1xsi64>)
// CHECK:         %[[OUT:.+]] = nv_tensor_ir.gather %[[SRC]][%[[IDX]]] dims = [1] mode = zero_fill : tensor<8x128xf32>, tensor<16x1xsi64> -> tensor<16x8x1xf32>
// CHECK:         return %[[OUT]]
func.func @gather_zero_fill(%src: tensor<8x128xf32>, %idx: tensor<16x1xsi64>) -> tensor<16x8x1xf32> {
  %out = nv_tensor_ir.gather %src[%idx] dims = [1] mode = zero_fill : tensor<8x128xf32>, tensor<16x1xsi64> -> tensor<16x8x1xf32>
  return %out : tensor<16x8x1xf32>
}

// CHECK-LABEL: func.func @gather_unchecked
// CHECK-SAME:    (%[[SRC:.+]]: tensor<8xbf16>, %[[IDX:.+]]: tensor<3x1xui32>)
// CHECK:         %[[OUT:.+]] = nv_tensor_ir.gather %[[SRC]][%[[IDX]]] dims = [0] mode = unchecked : tensor<8xbf16>, tensor<3x1xui32> -> tensor<3x1xbf16>
// CHECK:         return %[[OUT]]
func.func @gather_unchecked(%src: tensor<8xbf16>, %idx: tensor<3x1xui32>) -> tensor<3x1xbf16> {
  %out = nv_tensor_ir.gather %src[%idx] dims = [0] mode = unchecked : tensor<8xbf16>, tensor<3x1xui32> -> tensor<3x1xbf16>
  return %out : tensor<3x1xbf16>
}

// Windows wider than one element, at starts with several components given in
// any order, and a partial window along a dimension that is not indexed.
// CHECK-LABEL: func.func @gather_windows
// CHECK-SAME:    (%[[SRC:.+]]: tensor<64x64x8xf16>, %[[IDX:.+]]: tensor<10x2xsi32>)
// CHECK:         %[[OUT:.+]] = nv_tensor_ir.gather %[[SRC]][%[[IDX]]] dims = [1, 0] : tensor<64x64x8xf16>, tensor<10x2xsi32> -> tensor<10x4x16x2xf16>
// CHECK:         return %[[OUT]]
func.func @gather_windows(%src: tensor<64x64x8xf16>, %idx: tensor<10x2xsi32>) -> tensor<10x4x16x2xf16> {
  %out = nv_tensor_ir.gather %src[%idx] dims = [1, 0] : tensor<64x64x8xf16>, tensor<10x2xsi32> -> tensor<10x4x16x2xf16>
  return %out : tensor<10x4x16x2xf16>
}

// CHECK-LABEL: func.func @gather_batch
// CHECK-SAME:    (%[[SRC:.+]]: tensor<4x100x32xf32>, %[[IDX:.+]]: tensor<4x8x1xsi32>)
// CHECK:         %[[OUT:.+]] = nv_tensor_ir.gather %[[SRC]][%[[IDX]]] dims = [1] batch_dims = 1 : tensor<4x100x32xf32>, tensor<4x8x1xsi32> -> tensor<4x8x1x32xf32>
// CHECK:         return %[[OUT]]
func.func @gather_batch(%src: tensor<4x100x32xf32>, %idx: tensor<4x8x1xsi32>) -> tensor<4x8x1x32xf32> {
  %out = nv_tensor_ir.gather %src[%idx] dims = [1] batch_dims = 1 : tensor<4x100x32xf32>, tensor<4x8x1xsi32> -> tensor<4x8x1x32xf32>
  return %out : tensor<4x8x1x32xf32>
}

// Dynamic batch extents, number of windows, and a dynamic dimension that the
// window covers.
// CHECK-LABEL: func.func @gather_dynamic
// CHECK-SAME:    (%[[SRC:.+]]: tensor<?x?x128xf32>, %[[IDX:.+]]: tensor<?x?x1xsi32>)
// CHECK:         %[[OUT:.+]] = nv_tensor_ir.gather %[[SRC]][%[[IDX]]] dims = [2] batch_dims = 1 mode = zero_fill : tensor<?x?x128xf32>, tensor<?x?x1xsi32> -> tensor<?x?x?x4xf32>
// CHECK:         return %[[OUT]]
func.func @gather_dynamic(%src: tensor<?x?x128xf32>, %idx: tensor<?x?x1xsi32>) -> tensor<?x?x?x4xf32> {
  %out = nv_tensor_ir.gather %src[%idx] dims = [2] batch_dims = 1 mode = zero_fill : tensor<?x?x128xf32>, tensor<?x?x1xsi32> -> tensor<?x?x?x4xf32>
  return %out : tensor<?x?x?x4xf32>
}

// A static window may be read from a dynamic dimension, indexed or not.
// CHECK-LABEL: func.func @gather_dynamic_source
// CHECK-SAME:    (%[[SRC:.+]]: tensor<?x?xf32>, %[[IDX:.+]]: tensor<5x1xsi32>)
// CHECK:         %[[OUT:.+]] = nv_tensor_ir.gather %[[SRC]][%[[IDX]]] dims = [0] : tensor<?x?xf32>, tensor<5x1xsi32> -> tensor<5x2x3xf32>
// CHECK:         return %[[OUT]]
func.func @gather_dynamic_source(%src: tensor<?x?xf32>, %idx: tensor<5x1xsi32>) -> tensor<5x2x3xf32> {
  %out = nv_tensor_ir.gather %src[%idx] dims = [0] : tensor<?x?xf32>, tensor<5x1xsi32> -> tensor<5x2x3xf32>
  return %out : tensor<5x2x3xf32>
}
