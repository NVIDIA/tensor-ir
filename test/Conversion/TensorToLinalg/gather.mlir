// RUN: tensor_ir-opt %s --split-input-file --mlir-print-local-scope \
// RUN:   --convert-tensor-to-linalg \
// RUN:   | FileCheck %s --implicit-check-not=nv_tensor_ir. --implicit-check-not=unrealized_conversion_cast
// RUN: tensor_ir-opt %s --split-input-file \
// RUN:   --convert-tensor-to-linalg --convert-tensor-to-linalg \
// RUN:   | tensor_ir-opt --split-input-file --mlir-print-local-scope \
// RUN:   | FileCheck %s --implicit-check-not=nv_tensor_ir. --implicit-check-not=unrealized_conversion_cast
// RUN: tensor_ir-opt %s --split-input-file --tir-linalg-pipeline -o /dev/null

// CHECK-LABEL: func.func @gather_clamp_windows(
//  CHECK-SAME:   %[[SRC:.+]]: tensor<64x64x8xf16>, %[[IDX:.+]]: tensor<10x2xi32>
//       CHECK:   %[[EMPTY:.+]] = tensor.empty() : tensor<10x4x16x2xf16>
//       CHECK:   %[[C0:.+]] = arith.constant 0 : index
//       CHECK:   %[[HI1:.+]] = arith.constant 48 : index
//       CHECK:   %[[HI0:.+]] = arith.constant 60 : index
//       CHECK:   %[[K0:.+]] = arith.constant 0 : index
//       CHECK:   %[[K1:.+]] = arith.constant 1 : index
//       CHECK:   %[[RES:.+]] = linalg.generic
//  CHECK-SAME:       outs(%[[EMPTY]] : tensor<10x4x16x2xf16>)
//       CHECK:     %[[WIN:.+]] = linalg.index 0 : index
//       CHECK:     %[[W0:.+]] = linalg.index 1 : index
//       CHECK:     %[[W1:.+]] = linalg.index 2 : index
//       CHECK:     %[[W2:.+]] = linalg.index 3 : index
//       CHECK:     %[[RAW1:.+]] = tensor.extract %[[IDX]][%[[WIN]], %[[K0]]] : tensor<10x2xi32>
//       CHECK:     %[[CAST1:.+]] = arith.index_cast %[[RAW1]] : i32 to index
//       CHECK:     %[[MIN1:.+]] = arith.minsi %[[CAST1]], %[[HI1]] : index
//       CHECK:     %[[CLAMP1:.+]] = arith.maxsi %[[MIN1]], %[[C0]] : index
//       CHECK:     %[[RAW0:.+]] = tensor.extract %[[IDX]][%[[WIN]], %[[K1]]] : tensor<10x2xi32>
//       CHECK:     %[[CAST0:.+]] = arith.index_cast %[[RAW0]] : i32 to index
//       CHECK:     %[[MIN0:.+]] = arith.minsi %[[CAST0]], %[[HI0]] : index
//       CHECK:     %[[CLAMP0:.+]] = arith.maxsi %[[MIN0]], %[[C0]] : index
//       CHECK:     %[[COORD1:.+]] = arith.addi %[[CLAMP1]], %[[W1]] : index
//       CHECK:     %[[COORD0:.+]] = arith.addi %[[CLAMP0]], %[[W0]] : index
//       CHECK:     %[[ELEM:.+]] = tensor.extract %[[SRC]][%[[COORD0]], %[[COORD1]], %[[W2]]] : tensor<64x64x8xf16>
//       CHECK:     linalg.yield %[[ELEM]] : f16
//       CHECK:   return %[[RES]] : tensor<10x4x16x2xf16>
nv_tensor_ir.graph @gather_clamp_windows(
    %src: tensor<64x64x8xf16>, %idx: tensor<10x2xsi32>) -> tensor<10x4x16x2xf16> {
  %out = gather %src[%idx] dims = [1, 0] : tensor<64x64x8xf16>, tensor<10x2xsi32> -> tensor<10x4x16x2xf16>
  results %out : tensor<10x4x16x2xf16>
}

// -----

// CHECK-LABEL: func.func @gather_zero_fill_dynamic_batch(
//  CHECK-SAME:   %[[SRC:.+]]: tensor<?x?x128xf32>, %[[IDX:.+]]: tensor<?x?x1xi32>
//       CHECK:   %[[AXIS0:.+]] = arith.constant 0 : index
//       CHECK:   %[[D0:.+]] = tensor.dim %[[SRC]], %[[AXIS0]] : tensor<?x?x128xf32>
//       CHECK:   %[[AXIS1_IDX:.+]] = arith.constant 1 : index
//       CHECK:   %[[NW:.+]] = tensor.dim %[[IDX]], %[[AXIS1_IDX]] : tensor<?x?x1xi32>
//       CHECK:   %[[AXIS1_SRC:.+]] = arith.constant 1 : index
//       CHECK:   %[[D1:.+]] = tensor.dim %[[SRC]], %[[AXIS1_SRC]] : tensor<?x?x128xf32>
//       CHECK:   %[[EMPTY:.+]] = tensor.empty(%[[D0]], %[[NW]], %[[D1]]) : tensor<?x?x?x4xf32>
//       CHECK:   %[[C0:.+]] = arith.constant 0 : index
//       CHECK:   %[[HI:.+]] = arith.constant 124 : index
//       CHECK:   %[[K0:.+]] = arith.constant 0 : index
//       CHECK:   %[[ZERO:.+]] = arith.constant 0.000000e+00 : f32
//       CHECK:   %[[RES:.+]] = linalg.generic
//  CHECK-SAME:       outs(%[[EMPTY]] : tensor<?x?x?x4xf32>)
//       CHECK:     %[[B:.+]] = linalg.index 0 : index
//       CHECK:     %[[WIN:.+]] = linalg.index 1 : index
//       CHECK:     %[[W1:.+]] = linalg.index 2 : index
//       CHECK:     %[[W2:.+]] = linalg.index 3 : index
//       CHECK:     %[[RAW:.+]] = tensor.extract %[[IDX]][%[[B]], %[[WIN]], %[[K0]]] : tensor<?x?x1xi32>
//       CHECK:     %[[CAST:.+]] = arith.index_cast %[[RAW]] : i32 to index
//       CHECK:     %[[GE:.+]] = arith.cmpi sge, %[[CAST]], %[[C0]] : index
//       CHECK:     %[[LE:.+]] = arith.cmpi sle, %[[CAST]], %[[HI]] : index
//       CHECK:     %[[OK:.+]] = arith.andi %[[GE]], %[[LE]] : i1
//       CHECK:     %[[COORD2:.+]] = arith.addi %[[CAST]], %[[W2]] : index
//       CHECK:     %[[VAL:.+]] = scf.if %[[OK]] -> (f32)
//       CHECK:       %[[ELEM:.+]] = tensor.extract %[[SRC]][%[[B]], %[[W1]], %[[COORD2]]] : tensor<?x?x128xf32>
//       CHECK:       scf.yield %[[ELEM]] : f32
//       CHECK:     } else {
//       CHECK:       scf.yield %[[ZERO]] : f32
//       CHECK:     }
//       CHECK:     linalg.yield %[[VAL]] : f32
//       CHECK:   return %[[RES]] : tensor<?x?x?x4xf32>
nv_tensor_ir.graph @gather_zero_fill_dynamic_batch(
    %src: tensor<?x?x128xf32>, %idx: tensor<?x?x1xsi32>) -> tensor<?x?x?x4xf32> {
  %out = gather %src[%idx] dims = [2] batch_dims = 1 mode = zero_fill
      : tensor<?x?x128xf32>, tensor<?x?x1xsi32> -> tensor<?x?x?x4xf32>
  results %out : tensor<?x?x?x4xf32>
}

// -----

// Unsigned indices use unsigned index cast and unsigned bounds clamping.
// CHECK-LABEL: func.func @gather_unsigned_clamp(
//  CHECK-SAME:   %[[SRC:.+]]: tensor<8x4xbf16>, %[[IDX:.+]]: tensor<3x1xi64>
//       CHECK:   %[[EMPTY:.+]] = tensor.empty() : tensor<3x2x4xbf16>
//       CHECK:   %[[HI:.+]] = arith.constant 6 : index
//       CHECK:   %[[K0:.+]] = arith.constant 0 : index
//       CHECK:   %[[RES:.+]] = linalg.generic
//  CHECK-SAME:       outs(%[[EMPTY]] : tensor<3x2x4xbf16>)
//       CHECK:     %[[WIN:.+]] = linalg.index 0 : index
//       CHECK:     %[[W0:.+]] = linalg.index 1 : index
//       CHECK:     %[[W1:.+]] = linalg.index 2 : index
//       CHECK:     %[[RAW:.+]] = tensor.extract %[[IDX]][%[[WIN]], %[[K0]]] : tensor<3x1xi64>
//       CHECK:     %[[CAST:.+]] = arith.index_castui %[[RAW]] : i64 to index
//       CHECK:     %[[CLAMP:.+]] = arith.minui %[[CAST]], %[[HI]] : index
//   CHECK-NOT:     arith.maxsi
//       CHECK:     %[[COORD0:.+]] = arith.addi %[[CLAMP]], %[[W0]] : index
//       CHECK:     %[[ELEM:.+]] = tensor.extract %[[SRC]][%[[COORD0]], %[[W1]]] : tensor<8x4xbf16>
//       CHECK:     linalg.yield %[[ELEM]] : bf16
//       CHECK:   return %[[RES]] : tensor<3x2x4xbf16>
nv_tensor_ir.graph @gather_unsigned_clamp(
    %src: tensor<8x4xbf16>, %idx: tensor<3x1xui64>) -> tensor<3x2x4xbf16> {
  %out = gather %src[%idx] dims = [0] mode = clamp
      : tensor<8x4xbf16>, tensor<3x1xui64> -> tensor<3x2x4xbf16>
  results %out : tensor<3x2x4xbf16>
}

// -----

// Unchecked gather emits no bounds checks or clamping.
// CHECK-LABEL: func.func @gather_unchecked(
//  CHECK-SAME:   %[[SRC:.+]]: tensor<8xbf16>, %[[IDX:.+]]: tensor<3x1xi32>
//       CHECK:   %[[EMPTY:.+]] = tensor.empty() : tensor<3x1xbf16>
//       CHECK:   %[[K0:.+]] = arith.constant 0 : index
//       CHECK:   %[[RES:.+]] = linalg.generic
//  CHECK-SAME:       outs(%[[EMPTY]] : tensor<3x1xbf16>)
//       CHECK:     %[[WIN:.+]] = linalg.index 0 : index
//       CHECK:     %[[W0:.+]] = linalg.index 1 : index
//       CHECK:     %[[RAW:.+]] = tensor.extract %[[IDX]][%[[WIN]], %[[K0]]] : tensor<3x1xi32>
//   CHECK-NOT:     scf.if
//       CHECK:     %[[CAST:.+]] = arith.index_castui %[[RAW]] : i32 to index
//   CHECK-NOT:     arith.minsi
//   CHECK-NOT:     arith.minui
//   CHECK-NOT:     scf.if
//       CHECK:     %[[COORD0:.+]] = arith.addi %[[CAST]], %[[W0]] : index
//   CHECK-NOT:     arith.minsi
//   CHECK-NOT:     arith.minui
//   CHECK-NOT:     scf.if
//       CHECK:     %[[ELEM:.+]] = tensor.extract %[[SRC]][%[[COORD0]]] : tensor<8xbf16>
//       CHECK:     linalg.yield %[[ELEM]] : bf16
//       CHECK:   return %[[RES]] : tensor<3x1xbf16>
nv_tensor_ir.graph @gather_unchecked(
    %src: tensor<8xbf16>, %idx: tensor<3x1xui32>) -> tensor<3x1xbf16> {
  %out = gather %src[%idx] dims = [0] mode = unchecked
      : tensor<8xbf16>, tensor<3x1xui32> -> tensor<3x1xbf16>
  results %out : tensor<3x1xbf16>
}

// -----

// Statically empty gather results produce tensor.empty directly.
// CHECK-LABEL: func.func @gather_empty_windows(
//  CHECK-SAME:   %{{.+}}: tensor<8x4xf32>, %{{.+}}: tensor<0x1xi32>
//       CHECK:   %[[EMPTY:.+]] = tensor.empty() : tensor<0x1x4xf32>
//   CHECK-NOT:   linalg.generic
//       CHECK:   return %[[EMPTY]] : tensor<0x1x4xf32>
nv_tensor_ir.graph @gather_empty_windows(
    %src: tensor<8x4xf32>, %idx: tensor<0x1xsi32>) -> tensor<0x1x4xf32> {
  %out = gather %src[%idx] dims = [0]
      : tensor<8x4xf32>, tensor<0x1xsi32> -> tensor<0x1x4xf32>
  results %out : tensor<0x1x4xf32>
}
