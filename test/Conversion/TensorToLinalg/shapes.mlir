// RUN: tensor_ir-opt %s --split-input-file --mlir-print-local-scope \
// RUN:   --convert-tensor-to-linalg \
// RUN:   | FileCheck %s --implicit-check-not=nv_tensor_ir.
// RUN: tensor_ir-opt %s --split-input-file \
// RUN:   --convert-tensor-to-linalg --convert-tensor-to-linalg \
// RUN:   | tensor_ir-opt --split-input-file --mlir-print-local-scope \
// RUN:   | FileCheck %s --implicit-check-not=nv_tensor_ir.

nv_tensor_ir.graph @collapse(%input: tensor<2x3x4xf32>) -> tensor<6x4xf32> {
  %result = reshape %input : tensor<2x3x4xf32> -> tensor<6x4xf32>
  results %result : tensor<6x4xf32>
}

// CHECK-LABEL: func.func @collapse(
// CHECK-SAME:      %[[INPUT:.+]]: tensor<2x3x4xf32>
// CHECK:         %[[RESULT:.+]] = tensor.collapse_shape %[[INPUT]]
// CHECK-SAME:      : tensor<2x3x4xf32> into tensor<6x4xf32>
// CHECK:         return %[[RESULT]] : tensor<6x4xf32>

// -----

nv_tensor_ir.graph @expand(%input: tensor<6x4xf32>) -> tensor<2x3x4xf32> {
  %result = reshape %input : tensor<6x4xf32> -> tensor<2x3x4xf32>
  results %result : tensor<2x3x4xf32>
}

// CHECK-LABEL: func.func @expand(
// CHECK-SAME:      %[[INPUT:.+]]: tensor<6x4xf32>
// CHECK:         %[[RESULT:.+]] = tensor.expand_shape %[[INPUT]]
// CHECK-SAME:      output_shape [2, 3, 4] : tensor<6x4xf32> into tensor<2x3x4xf32>
// CHECK:         return %[[RESULT]] : tensor<2x3x4xf32>

// -----

nv_tensor_ir.graph @general_reshape(
    %input: tensor<2x3xf32>) -> tensor<3x2xf32> {
  %result = reshape %input : tensor<2x3xf32> -> tensor<3x2xf32>
  results %result : tensor<3x2xf32>
}

// CHECK-LABEL: func.func @general_reshape(
// CHECK-SAME:      %[[INPUT:.+]]: tensor<2x3xf32>
// CHECK-DAG:     %[[C3:.+]] = arith.constant 3 : index
// CHECK-DAG:     %[[C2:.+]] = arith.constant 2 : index
// CHECK:         %[[SHAPE:.+]] = tensor.from_elements %[[C3]], %[[C2]]
// CHECK:         %[[RESULT:.+]] = tensor.reshape %[[INPUT]](%[[SHAPE]])
// CHECK:         return %[[RESULT]] : tensor<3x2xf32>

// -----

// CHECK-LABEL: func.func @dynamic_expand(
// CHECK-SAME: %[[N:.*]]: index
nv_tensor_ir.graph @dynamic_expand(%n: index, %a: tensor<?xf32>) -> tensor<?x4xf32> {
  %r = reshape %a dynamic_dims(%n) : tensor<?xf32> -> tensor<?x4xf32>
  results %r : tensor<?x4xf32>
}
// CHECK: tensor.expand_shape
// CHECK-SAME: output_shape [%[[N]], 4]

// -----

// CHECK-LABEL: func.func @dynamic_general_reshape(
// CHECK-SAME: %[[N:.*]]: index
nv_tensor_ir.graph @dynamic_general_reshape(%n: index, %a: tensor<2x?xf32>) -> tensor<?x2xf32> {
  %r = reshape %a dynamic_dims(%n) : tensor<2x?xf32> -> tensor<?x2xf32>
  results %r : tensor<?x2xf32>
}
// CHECK: %[[C2:.*]] = arith.constant 2 : index
// CHECK: %[[SHAPE:.*]] = tensor.from_elements %[[N]], %[[C2]]
// CHECK: tensor.reshape %{{.*}}(%[[SHAPE]])

// -----

nv_tensor_ir.graph @broadcast_slice_transpose(
    %input: tensor<1x4xf32>, %size: index) -> tensor<4x1xf32> {
  %broadcast = broadcast %input dynamic_dims(%size)
      : tensor<1x4xf32> -> tensor<?x4xf32>
  %slice = slice %broadcast starts = [0, 0] limits = [4, 4]
      strides = [1, 1] : tensor<?x4xf32> -> tensor<4x4xf32>
  %transpose = transpose %slice permutation = [1, 0]
      : tensor<4x4xf32> -> tensor<4x4xf32>
  %result = slice %transpose starts = [0, 0] limits = [4, 1]
      strides = [1, 1] : tensor<4x4xf32> -> tensor<4x1xf32>
  results %result : tensor<4x1xf32>
}

// CHECK-LABEL: func.func @broadcast_slice_transpose(
// CHECK-SAME:      %[[INPUT:.+]]: tensor<1x4xf32>, %[[SIZE:.+]]: index
// CHECK:         %[[COLLAPSED:.+]] = tensor.collapse_shape %[[INPUT]]
// CHECK:         %[[BCAST_EMPTY:.+]] = tensor.empty(%[[SIZE]]) : tensor<?x4xf32>
// CHECK:         %[[BROADCAST:.+]] = linalg.broadcast ins(%[[COLLAPSED]]
// CHECK:         %[[SLICE:.+]] = tensor.extract_slice %[[BROADCAST]]
// CHECK:         %[[TRANSPOSE_EMPTY:.+]] = tensor.empty() : tensor<4x4xf32>
// CHECK:         %[[TRANSPOSE:.+]] = linalg.transpose ins(%[[SLICE]]
// CHECK-SAME:        outs(%[[TRANSPOSE_EMPTY]] : tensor<4x4xf32>) permutation = [1, 0]
// CHECK:         %[[RESULT:.+]] = tensor.extract_slice %[[TRANSPOSE]]
// CHECK:         return %[[RESULT]] : tensor<4x1xf32>

// -----

nv_tensor_ir.graph @to_index_dynamic_slice(
    %table: tensor<8x4xf32>, %row: tensor<si32>,
    %col: tensor<1x1xui16>) -> tensor<2x2xf32> {
  %r = to_index %row : tensor<si32>
  %c = to_index %col : tensor<1x1xui16>
  %slice = slice %table starts = [%r, %c] limits = [2, 2] strides = [1, 1]
      : tensor<8x4xf32> -> tensor<2x2xf32>
  results %slice : tensor<2x2xf32>
}

// CHECK-LABEL: func.func @to_index_dynamic_slice(
//  CHECK-SAME:    %[[TABLE:.+]]: tensor<8x4xf32>, %[[ROW:.+]]: tensor<i32>, %[[COL:.+]]: tensor<1x1xi16>
//       CHECK:   %[[ROW_VAL:.+]] = tensor.extract %[[ROW]][] : tensor<i32>
//       CHECK:   %[[R:.+]] = arith.index_cast %[[ROW_VAL]] : i32 to index
//       CHECK:   %[[C0:.+]] = arith.constant 0 : index
//       CHECK:   %[[COL_VAL:.+]] = tensor.extract %[[COL]][%[[C0]], %[[C0]]] : tensor<1x1xi16>
//       CHECK:   %[[C:.+]] = arith.index_castui %[[COL_VAL]] : i16 to index
//       CHECK:   %[[SLICE:.+]] = tensor.extract_slice %[[TABLE]][%[[R]], %[[C]]] [2, 2] [1, 1] : tensor<8x4xf32> to tensor<2x2xf32>
//       CHECK:   return %[[SLICE]] : tensor<2x2xf32>

// -----

nv_tensor_ir.graph @update_slice_static_and_dynamic(
    %dest: tensor<8x?xf32>, %update: tensor<2x?xf32>,
    %row: tensor<si32>, %col: index) -> tensor<8x?xf32> {
  %r = to_index %row : tensor<si32>
  %out = update_slice %dest, %update starts = [%r, %col]
      : tensor<8x?xf32>, tensor<2x?xf32> -> tensor<8x?xf32>
  results %out : tensor<8x?xf32>
}

// CHECK-LABEL: func.func @update_slice_static_and_dynamic(
//  CHECK-SAME:    %[[DEST:.+]]: tensor<8x?xf32>, %[[UPD:.+]]: tensor<2x?xf32>, %[[ROW:.+]]: tensor<i32>, %[[COL:.+]]: index
//       CHECK:   %[[ROW_VAL:.+]] = tensor.extract %[[ROW]][] : tensor<i32>
//       CHECK:   %[[R:.+]] = arith.index_cast %[[ROW_VAL]] : i32 to index
//       CHECK:   %[[MAX_R:.+]] = arith.constant 6 : index
//       CHECK:   %[[ZERO:.+]] = arith.constant 0 : index
//       CHECK:   %[[R_HI:.+]] = arith.minsi %[[R]], %[[MAX_R]] : index
//       CHECK:   %[[R_CLAMP:.+]] = arith.maxsi %[[R_HI]], %[[ZERO]] : index
//       CHECK:   %[[C1:.+]] = arith.constant 1 : index
//       CHECK:   %[[UPD_C:.+]] = tensor.dim %[[UPD]], %[[C1]] : tensor<2x?xf32>
//       CHECK:   %[[C1_D:.+]] = arith.constant 1 : index
//       CHECK:   %[[DEST_C:.+]] = tensor.dim %[[DEST]], %[[C1_D]] : tensor<8x?xf32>
//       CHECK:   %[[MAX_C:.+]] = arith.subi %[[DEST_C]], %[[UPD_C]] : index
//       CHECK:   %[[C_HI:.+]] = arith.minsi %[[COL]], %[[MAX_C]] : index
//       CHECK:   %[[C_CLAMP:.+]] = arith.maxsi %[[C_HI]], %[[ZERO]] : index
//       CHECK:   %[[INSERT:.+]] = tensor.insert_slice %[[UPD]] into %[[DEST]][%[[R_CLAMP]], %[[C_CLAMP]]] [2, %[[UPD_C]]] [1, 1] : tensor<2x?xf32> into tensor<8x?xf32>
//       CHECK:   return %[[INSERT]] : tensor<8x?xf32>

// -----

nv_tensor_ir.graph @from_index_signed_and_unsigned(
    %x: tensor<?x8xf32>, %n: index) -> (tensor<si32>, tensor<1x1xui64>) {
  %d0 = dim %x dimension = 0 : tensor<?x8xf32>
  %a = from_index %d0 : tensor<si32>
  %b = from_index %n : tensor<1x1xui64>
  results %a, %b : tensor<si32>, tensor<1x1xui64>
}

// CHECK-LABEL: func.func @from_index_signed_and_unsigned(
//  CHECK-SAME:    %[[X:.+]]: tensor<?x8xf32>, %[[N:.+]]: index
//       CHECK:   %[[C0:.+]] = arith.constant 0 : index
//       CHECK:   %[[D0:.+]] = tensor.dim %[[X]], %[[C0]] : tensor<?x8xf32>
//       CHECK:   %[[S32:.+]] = arith.index_cast %[[D0]] : index to i32
//       CHECK:   %[[T0:.+]] = tensor.from_elements %[[S32]] : tensor<i32>
//       CHECK:   %[[U64:.+]] = arith.index_castui %[[N]] : index to i64
//       CHECK:   %[[T1:.+]] = tensor.from_elements %[[U64]] : tensor<1x1xi64>
//       CHECK:   return %[[T0]], %[[T1]] : tensor<i32>, tensor<1x1xi64>

// -----

nv_tensor_ir.graph @shape_cast_ops(
    %static: tensor<2x4xf32>, %dynamic: tensor<?x?xui32>,
    %same: tensor<4xsi32>) -> (tensor<?x4xf32>, tensor<2x4xui32>, tensor<4xsi32>) {
  %relaxed = shape_cast %static : tensor<2x4xf32> -> tensor<?x4xf32>
  %refined = shape_cast %dynamic : tensor<?x?xui32> -> tensor<2x4xui32>
  %noop = shape_cast %same : tensor<4xsi32> -> tensor<4xsi32>
  results %relaxed, %refined, %noop : tensor<?x4xf32>, tensor<2x4xui32>, tensor<4xsi32>
}

// CHECK-LABEL: func.func @shape_cast_ops(
//  CHECK-SAME:    %[[S:.+]]: tensor<2x4xf32>, %[[D:.+]]: tensor<?x?xi32>, %[[SAME:.+]]: tensor<4xi32>
//       CHECK:   %[[R0:.+]] = tensor.cast %[[S]] : tensor<2x4xf32> to tensor<?x4xf32>
//       CHECK:   %[[R1:.+]] = tensor.cast %[[D]] : tensor<?x?xi32> to tensor<2x4xi32>
//       CHECK:   return %[[R0]], %[[R1]], %[[SAME]] : tensor<?x4xf32>, tensor<2x4xi32>, tensor<4xi32>

// -----

// assume_shape is erased during conversion.
nv_tensor_ir.graph @assume_shape_erased(
    %a: tensor<?xf32>, %b: tensor<?x4xf32>, %scalar: f32) -> tensor<?xf32> {
  %rows = dim %b dimension = 0 : tensor<?x4xf32>
  %four = arith.constant 4 : index
  %elements = arith.muli %rows, %four : index
  assume_shape %a, [%elements] : tensor<?xf32>
  %splat = splat %scalar dynamic_dims(%elements) : tensor<?xf32>
  %sum = add %a, %splat : tensor<?xf32>
  results %sum : tensor<?xf32>
}

// CHECK-LABEL: func.func @assume_shape_erased(
//  CHECK-SAME:    %[[A:.+]]: tensor<?xf32>, %[[B:.+]]: tensor<?x4xf32>, %[[SCALAR:.+]]: f32
//       CHECK:   %[[C0:.+]] = arith.constant 0 : index
//       CHECK:   %[[DIM:.+]] = tensor.dim %[[B]], %[[C0]] : tensor<?x4xf32>
//       CHECK:   %[[C4:.+]] = arith.constant 4 : index
//       CHECK:   %[[SIZE:.+]] = arith.muli %[[DIM]], %[[C4]] : index
//       CHECK:   %[[EMPTY:.+]] = tensor.empty(%[[SIZE]]) : tensor<?xf32>
//       CHECK:   %[[FILL:.+]] = linalg.fill ins(%[[SCALAR]] : f32) outs(%[[EMPTY]] : tensor<?xf32>)
//       CHECK:   %[[SUM:.+]] = linalg.generic
//  CHECK-SAME:       ins(%[[A]], %[[FILL]] : tensor<?xf32>, tensor<?xf32>)
//       CHECK:   ^bb0(%[[A_ELEM:.+]]: f32, %[[FILL_ELEM:.+]]: f32, %{{.+}}: f32):
//       CHECK:     %[[ADD:.+]] = arith.addf %[[A_ELEM]], %[[FILL_ELEM]] : f32
//       CHECK:     linalg.yield %[[ADD]] : f32
//       CHECK:   return %[[SUM]] : tensor<?xf32>
