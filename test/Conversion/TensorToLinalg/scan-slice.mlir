// RUN: tensor_ir-opt %s --split-input-file --mlir-print-local-scope \
// RUN:   --convert-tensor-to-linalg \
// RUN:   | FileCheck %s --implicit-check-not=nv_tensor_ir. --implicit-check-not=unrealized_conversion_cast
// RUN: tensor_ir-opt %s --split-input-file \
// RUN:   --convert-tensor-to-linalg --convert-tensor-to-linalg \
// RUN:   | tensor_ir-opt --split-input-file --mlir-print-local-scope \
// RUN:   | FileCheck %s --implicit-check-not=nv_tensor_ir. --implicit-check-not=unrealized_conversion_cast
// RUN: tensor_ir-opt %s --split-input-file --mlir-print-local-scope \
// RUN:   --tir-linalg-pipeline='stop-after=bufferize' \
// RUN:   | FileCheck %s --check-prefix=BUFFERIZE
// RUN: tensor_ir-opt %s --split-input-file --tir-linalg-pipeline -o /dev/null

// CHECK-LABEL: func.func @forward_multi_input_history(
//  CHECK-SAME:   %[[INIT:.+]]: tensor<2x8xf32>, %[[VALS:.+]]: tensor<5x2x8xf32>, %[[OTHER:.+]]: tensor<2x5x8xf32>
//       CHECK:   %[[C0:.+]] = arith.constant 0 : index
//       CHECK:   %[[C5:.+]] = arith.constant 5 : index
//       CHECK:   %[[C1:.+]] = arith.constant 1 : index
//       CHECK:   %[[H0_EMPTY:.+]] = tensor.empty() : tensor<5x2x8xf32>
//       CHECK:   %[[H1_EMPTY:.+]] = tensor.empty() : tensor<2x5x8xbf16>
//       CHECK:   %[[FOR:.+]]:3 = scf.for %[[IV:.+]] = %[[C0]] to %[[C5]] step %[[C1]]
//  CHECK-SAME:       iter_args(%[[CARRY:.+]] = %[[INIT]], %[[H0:.+]] = %[[H0_EMPTY]], %[[H1:.+]] = %[[H1_EMPTY]])
//       CHECK:     %[[S0:.+]] = tensor.extract_slice %[[VALS]][%[[IV]], 0, 0] [1, 2, 8] [1, 1, 1] : tensor<5x2x8xf32> to tensor<2x8xf32>
//       CHECK:     %[[S1:.+]] = tensor.extract_slice %[[OTHER]][0, %[[IV]], 0] [2, 1, 8] [1, 1, 1] : tensor<2x5x8xf32> to tensor<2x8xf32>
//       CHECK:     %[[SUM:.+]] = linalg.generic
//  CHECK-SAME:         ins(%[[CARRY]], %[[S0]] : tensor<2x8xf32>, tensor<2x8xf32>)
//       CHECK:       %[[ADD0:.+]] = arith.addf
//       CHECK:       linalg.yield %[[ADD0]] : f32
//       CHECK:     %[[NEXT:.+]] = linalg.generic
//  CHECK-SAME:         ins(%[[SUM]], %[[S1]] : tensor<2x8xf32>, tensor<2x8xf32>)
//       CHECK:       %[[ADD1:.+]] = arith.addf
//       CHECK:       linalg.yield %[[ADD1]] : f32
//       CHECK:     %[[CAST:.+]] = linalg.generic
//  CHECK-SAME:         ins(%[[NEXT]] : tensor<2x8xf32>)
//       CHECK:       %[[TRUNC:.+]] = arith.truncf
//       CHECK:       linalg.yield %[[TRUNC]] : bf16
//       CHECK:     %[[H0_NEXT:.+]] = tensor.insert_slice %[[NEXT]] into %[[H0]][%[[IV]], 0, 0] [1, 2, 8] [1, 1, 1] : tensor<2x8xf32> into tensor<5x2x8xf32>
//       CHECK:     %[[H1_NEXT:.+]] = tensor.insert_slice %[[CAST]] into %[[H1]][0, %[[IV]], 0] [2, 1, 8] [1, 1, 1] : tensor<2x8xbf16> into tensor<2x5x8xbf16>
//       CHECK:     %[[CARRY_OUT:.+]] = linalg.copy ins(%[[NEXT]] : tensor<2x8xf32>) outs(%[[CARRY]] : tensor<2x8xf32>)
//       CHECK:     scf.yield %[[CARRY_OUT]], %[[H0_NEXT]], %[[H1_NEXT]]
//       CHECK:   return %[[FOR]]#0, %[[FOR]]#1, %[[FOR]]#2 : tensor<2x8xf32>, tensor<5x2x8xf32>, tensor<2x5x8xbf16>
//
// BUFFERIZE-LABEL: func.func @forward_multi_input_history(
//  BUFFERIZE-SAME:   %[[B_INIT:.+]]: memref<2x8xf32, {{.*}}>, %[[B_VALS:.+]]: memref<5x2x8xf32, {{.*}}>, %[[B_OTHER:.+]]: memref<2x5x8xf32, {{.*}}>)
//       BUFFERIZE:   %[[B_H0:.+]] = memref.alloc() {{.*}} : memref<5x2x8xf32>
//       BUFFERIZE:   %[[B_H1:.+]] = memref.alloc() {{.*}} : memref<2x5x8xbf16>
//       BUFFERIZE:   scf.for %[[B_IV:.+]] =
//   BUFFERIZE-NOT:     memref.alloc
//   BUFFERIZE-NOT:     memref.copy
//       BUFFERIZE:     %[[B_S0:.+]] = memref.subview %[[B_VALS]][%[[B_IV]], 0, 0] [1, 2, 8] [1, 1, 1]
//   BUFFERIZE-NOT:     memref.alloc
//   BUFFERIZE-NOT:     memref.copy
//       BUFFERIZE:     %[[B_S1:.+]] = memref.subview %[[B_OTHER]][0, %[[B_IV]], 0] [2, 1, 8] [1, 1, 1]
//   BUFFERIZE-NOT:     memref.alloc
//   BUFFERIZE-NOT:     memref.copy
//       BUFFERIZE:     %[[B_H0_SUB:.+]] = memref.subview %[[B_H0]][%[[B_IV]], 0, 0] [1, 2, 8] [1, 1, 1]
//   BUFFERIZE-NOT:     memref.alloc
//   BUFFERIZE-NOT:     memref.copy
//       BUFFERIZE:     linalg.generic {{.*}} ins(%[[B_INIT]], %[[B_S0]], %[[B_S1]] : {{.*}}) outs(%[[B_H0_SUB]] : {{.*}})
//   BUFFERIZE-NOT:     memref.alloc
//   BUFFERIZE-NOT:     memref.copy
//       BUFFERIZE:     %[[B_H1_SUB:.+]] = memref.subview %[[B_H1]][0, %[[B_IV]], 0] [2, 1, 8] [1, 1, 1]
//   BUFFERIZE-NOT:     memref.alloc
//   BUFFERIZE-NOT:     memref.copy
//       BUFFERIZE:     linalg.generic {{.*}} ins(%[[B_H0_SUB]] : {{.*}}) outs(%[[B_H1_SUB]] : {{.*}})
//   BUFFERIZE-NOT:     memref.alloc
//   BUFFERIZE-NOT:     memref.copy
//       BUFFERIZE:     linalg.copy ins(%[[B_H0_SUB]] : {{.*}}) outs(%[[B_INIT]] : {{.*}})
//   BUFFERIZE-NOT:     memref.alloc
//   BUFFERIZE-NOT:     memref.copy
//       BUFFERIZE:   return %[[B_INIT]], %[[B_H0]], %[[B_H1]]
nv_tensor_ir.graph @forward_multi_input_history(
    %initial: tensor<2x8xf32>, %values: tensor<5x2x8xf32>, %other: tensor<2x5x8xf32>)
    -> (tensor<2x8xf32>, tensor<5x2x8xf32>, tensor<2x5x8xbf16>) {
  %final, %history, %low = scan_slice(%initial, %values, %other)
      <scan_dimensions = [0, 1], output_dimensions = [0, 1]>
      : (tensor<2x8xf32>, tensor<5x2x8xf32>, tensor<2x5x8xf32>) {
    ^bb0(%carry: tensor<2x8xf32>, %value: tensor<2x8xf32>, %extra: tensor<2x8xf32>):
      %sum = add %carry, %value : tensor<2x8xf32>
      %next = add %sum, %extra : tensor<2x8xf32>
      %cast = convert %next : tensor<2x8xf32> -> tensor<2x8xbf16>
      yield %next, %next, %cast : tensor<2x8xf32>, tensor<2x8xf32>, tensor<2x8xbf16>
  }
  results %final, %history, %low : tensor<2x8xf32>, tensor<5x2x8xf32>, tensor<2x5x8xbf16>
}

// -----

// Reverse scan indexes both inputs and history outputs at (extent - 1 - iv).
// CHECK-LABEL: func.func @reverse_scan(
//  CHECK-SAME:   %[[INIT:.+]]: tensor<4xf32>, %[[VALS:.+]]: tensor<3x4xf32>
//       CHECK:   %[[C0:.+]] = arith.constant 0 : index
//       CHECK:   %[[C3:.+]] = arith.constant 3 : index
//       CHECK:   %[[C1:.+]] = arith.constant 1 : index
//       CHECK:   %[[LAST:.+]] = arith.constant 2 : index
//       CHECK:   %[[EMPTY:.+]] = tensor.empty() : tensor<3x4xf32>
//       CHECK:   %[[FOR:.+]]:2 = scf.for %[[IV:.+]] = %[[C0]] to %[[C3]] step %[[C1]]
//  CHECK-SAME:       iter_args(%[[CARRY:.+]] = %[[INIT]], %[[HIST:.+]] = %[[EMPTY]])
//       CHECK:     %[[IDX:.+]] = arith.subi %[[LAST]], %[[IV]] : index
//       CHECK:     %[[SLICE:.+]] = tensor.extract_slice %[[VALS]][%[[IDX]], 0] [1, 4] [1, 1] : tensor<3x4xf32> to tensor<4xf32>
//       CHECK:     %[[NEXT:.+]] = linalg.generic
//  CHECK-SAME:         ins(%[[CARRY]], %[[SLICE]] : tensor<4xf32>, tensor<4xf32>)
//       CHECK:     %[[HIST_NEXT:.+]] = tensor.insert_slice %[[NEXT]] into %[[HIST]][%[[IDX]], 0] [1, 4] [1, 1] : tensor<4xf32> into tensor<3x4xf32>
//       CHECK:     %[[CARRY_OUT:.+]] = linalg.copy ins(%[[NEXT]] : tensor<4xf32>) outs(%[[CARRY]] : tensor<4xf32>)
//       CHECK:     scf.yield %[[CARRY_OUT]], %[[HIST_NEXT]]
//       CHECK:   return %[[FOR]]#0, %[[FOR]]#1
nv_tensor_ir.graph @reverse_scan(
    %initial: tensor<4xf32>, %values: tensor<3x4xf32>)
    -> (tensor<4xf32>, tensor<3x4xf32>) {
  %final, %history = scan_slice(%initial, %values)
      <scan_dimensions = [0], output_dimensions = [0], reverse = true>
      : (tensor<4xf32>, tensor<3x4xf32>) {
    ^bb0(%carry: tensor<4xf32>, %value: tensor<4xf32>):
      %next = add %carry, %value : tensor<4xf32>
      yield %next, %next : tensor<4xf32>, tensor<4xf32>
  }
  results %final, %history : tensor<4xf32>, tensor<3x4xf32>
}

// -----

// Signed integer scan body converts types cleanly with no leftover casts.
// CHECK-LABEL: func.func @signed_integer_scan(
//  CHECK-SAME:   %[[INIT:.+]]: tensor<8xi32>, %[[VALS:.+]]: tensor<1x8xi32>
//       CHECK:   %[[FOR:.+]] = scf.for %[[IV:.+]] = %{{[^ ]+}} to %{{[^ ]+}} step %{{[^ ]+}}
//  CHECK-SAME:       iter_args(%[[CARRY:.+]] = %[[INIT]])
//       CHECK:     %[[IDX:.+]] = arith.subi %{{.+}}, %[[IV]] : index
//       CHECK:     %[[SLICE:.+]] = tensor.extract_slice %[[VALS]][%[[IDX]], 0] [1, 8] [1, 1] : tensor<1x8xi32> to tensor<8xi32>
//       CHECK:     %[[NEXT:.+]] = linalg.generic
//  CHECK-SAME:         ins(%[[CARRY]], %[[SLICE]] : tensor<8xi32>, tensor<8xi32>)
//       CHECK:       %[[ADD:.+]] = arith.addi
//       CHECK:       linalg.yield %[[ADD]] : i32
//       CHECK:     %[[CARRY_OUT:.+]] = linalg.copy ins(%[[NEXT]] : tensor<8xi32>) outs(%[[CARRY]] : tensor<8xi32>)
//       CHECK:     scf.yield %[[CARRY_OUT]] : tensor<8xi32>
//       CHECK:   return %[[FOR]] : tensor<8xi32>
//
// BUFFERIZE-LABEL: func.func @signed_integer_scan(
//  BUFFERIZE-SAME:   %[[B_INIT:.+]]: memref<8xi32, {{.*}}>, %[[B_VALS:.+]]: memref<1x8xi32, {{.*}}>)
//   BUFFERIZE-NOT:   memref.alloc
//   BUFFERIZE-NOT:   memref.copy
//   BUFFERIZE-NOT:   linalg.copy
//       BUFFERIZE:   %[[B_SLICE:.+]] = memref.subview %[[B_VALS]][0, 0] [1, 8] [1, 1]
//   BUFFERIZE-NOT:   memref.alloc
//   BUFFERIZE-NOT:   memref.copy
//   BUFFERIZE-NOT:   linalg.copy
//       BUFFERIZE:   linalg.generic {{.*}} ins(%[[B_INIT]], %[[B_SLICE]] : {{.*}}) outs(%[[B_INIT]] : {{.*}})
//   BUFFERIZE-NOT:   memref.alloc
//   BUFFERIZE-NOT:   memref.copy
//   BUFFERIZE-NOT:   linalg.copy
//       BUFFERIZE:   return %[[B_INIT]]
nv_tensor_ir.graph @signed_integer_scan(
    %initial: tensor<8xsi32>, %values: tensor<1x8xsi32>) -> tensor<8xsi32> {
  %final = scan_slice(%initial, %values)
      <scan_dimensions = [0], output_dimensions = [], reverse = true>
      : (tensor<8xsi32>, tensor<1x8xsi32>) {
    ^bb0(%carry: tensor<8xsi32>, %value: tensor<8xsi32>):
      %next = add %carry, %value : tensor<8xsi32>
      yield %next : tensor<8xsi32>
  }
  results %final : tensor<8xsi32>
}

// -----

// Pass-through signed integer scan has no ops inside the body and preserves
// the carry iter argument without copying.
// CHECK-LABEL: func.func @passthrough_signed_scan(
//  CHECK-SAME:   %[[INIT:.+]]: tensor<4xi32>, %[[VALS:.+]]: tensor<2x4xi32>
//       CHECK:   %[[EMPTY:.+]] = tensor.empty() : tensor<2x4xi32>
//       CHECK:   %[[FOR:.+]]:2 = scf.for %[[IV:.+]] = %{{[^ ]+}} to %{{[^ ]+}} step %{{[^ ]+}}
//  CHECK-SAME:       iter_args(%[[CARRY:.+]] = %[[INIT]], %[[HIST:.+]] = %[[EMPTY]])
//       CHECK:     %[[SLICE:.+]] = tensor.extract_slice %[[VALS]][%[[IV]], 0] [1, 4] [1, 1] : tensor<2x4xi32> to tensor<4xi32>
//   CHECK-NOT:     linalg.copy
//       CHECK:     %[[HIST_NEXT:.+]] = tensor.insert_slice %[[SLICE]] into %[[HIST]][%[[IV]], 0] [1, 4] [1, 1] : tensor<4xi32> into tensor<2x4xi32>
//   CHECK-NOT:     linalg.copy
//       CHECK:     scf.yield %[[CARRY]], %[[HIST_NEXT]]
//       CHECK:   return %[[FOR]]#0, %[[FOR]]#1
nv_tensor_ir.graph @passthrough_signed_scan(
    %initial: tensor<4xsi32>, %values: tensor<2x4xsi32>)
    -> (tensor<4xsi32>, tensor<2x4xsi32>) {
  %final, %history = scan_slice(%initial, %values)
      <scan_dimensions = [0], output_dimensions = [0]>
      : (tensor<4xsi32>, tensor<2x4xsi32>) {
    ^bb0(%carry: tensor<4xsi32>, %value: tensor<4xsi32>):
      yield %carry, %value : tensor<4xsi32>, tensor<4xsi32>
  }
  results %final, %history : tensor<4xsi32>, tensor<2x4xsi32>
}

// -----

// Rank-1 scanned input extracts rank-0 slices and inserts rank-0 history outputs.
// CHECK-LABEL: func.func @rank0_slice_scan(
//  CHECK-SAME:   %[[INIT:.+]]: tensor<f32>, %[[VALS:.+]]: tensor<4xf32>
//       CHECK:   %[[EMPTY:.+]] = tensor.empty() : tensor<4xf32>
//       CHECK:   %[[FOR:.+]]:2 = scf.for %[[IV:.+]] = %{{[^ ]+}} to %{{[^ ]+}} step %{{[^ ]+}}
//  CHECK-SAME:       iter_args(%[[CARRY:.+]] = %[[INIT]], %[[HIST:.+]] = %[[EMPTY]])
//       CHECK:     %[[SLICE:.+]] = tensor.extract_slice %[[VALS]][%[[IV]]] [1] [1] : tensor<4xf32> to tensor<f32>
//       CHECK:     %[[NEXT:.+]] = linalg.generic
//  CHECK-SAME:         ins(%[[CARRY]], %[[SLICE]] : tensor<f32>, tensor<f32>)
//       CHECK:       %[[ADD:.+]] = arith.addf
//       CHECK:       linalg.yield %[[ADD]] : f32
//       CHECK:     %[[HIST_NEXT:.+]] = tensor.insert_slice %[[NEXT]] into %[[HIST]][%[[IV]]] [1] [1] : tensor<f32> into tensor<4xf32>
//       CHECK:     %[[CARRY_OUT:.+]] = linalg.copy ins(%[[NEXT]] : tensor<f32>) outs(%[[CARRY]] : tensor<f32>)
//       CHECK:     scf.yield %[[CARRY_OUT]], %[[HIST_NEXT]]
//       CHECK:   return %[[FOR]]#0, %[[FOR]]#1 : tensor<f32>, tensor<4xf32>
nv_tensor_ir.graph @rank0_slice_scan(
    %initial: tensor<f32>, %values: tensor<4xf32>)
    -> (tensor<f32>, tensor<4xf32>) {
  %final, %history = scan_slice(%initial, %values)
      <scan_dimensions = [0], output_dimensions = [0]>
      : (tensor<f32>, tensor<4xf32>) {
    ^bb0(%carry: tensor<f32>, %value: tensor<f32>):
      %next = add %carry, %value : tensor<f32>
      yield %next, %next : tensor<f32>, tensor<f32>
  }
  results %final, %history : tensor<f32>, tensor<4xf32>
}

// -----

// Exclusive scan records the incoming carry before overwriting it, preserving
// iter_arg #0 equivalence through one-shot-bufferize.
// CHECK-LABEL: func.func @exclusive_scan(
//  CHECK-SAME:   %[[INIT:.+]]: tensor<4xf32>, %[[VALS:.+]]: tensor<3x4xf32>
//       CHECK:   %[[EMPTY:.+]] = tensor.empty() : tensor<3x4xf32>
//       CHECK:   %[[FOR:.+]]:2 = scf.for %[[IV:.+]] = %{{[^ ]+}} to %{{[^ ]+}} step %{{[^ ]+}}
//  CHECK-SAME:       iter_args(%[[CARRY:.+]] = %[[INIT]], %[[HIST:.+]] = %[[EMPTY]])
//       CHECK:     %[[SLICE:.+]] = tensor.extract_slice %[[VALS]][%[[IV]], 0] [1, 4] [1, 1] : tensor<3x4xf32> to tensor<4xf32>
//       CHECK:     %[[NEXT:.+]] = linalg.generic
//  CHECK-SAME:         ins(%[[CARRY]], %[[SLICE]] : tensor<4xf32>, tensor<4xf32>)
//       CHECK:     ^bb0(%[[A:.+]]: f32, %[[B:.+]]: f32, %{{.+}}: f32):
//       CHECK:       %[[ADD:.+]] = arith.addf %[[A]], %[[B]] : f32
//       CHECK:       linalg.yield %[[ADD]] : f32
//       CHECK:     %[[HIST_NEXT:.+]] = tensor.insert_slice %[[CARRY]] into %[[HIST]][%[[IV]], 0] [1, 4] [1, 1] : tensor<4xf32> into tensor<3x4xf32>
//       CHECK:     %[[CARRY_OUT:.+]] = linalg.copy ins(%[[NEXT]] : tensor<4xf32>) outs(%[[CARRY]] : tensor<4xf32>)
//       CHECK:     scf.yield %[[CARRY_OUT]], %[[HIST_NEXT]]
//       CHECK:   return %[[FOR]]#0, %[[FOR]]#1 : tensor<4xf32>, tensor<3x4xf32>
//
// BUFFERIZE-LABEL: func.func @exclusive_scan(
//  BUFFERIZE-SAME:   %[[B_INIT:.+]]: memref<4xf32, {{.*}}>, %[[B_VALS:.+]]: memref<3x4xf32, {{.*}}>)
//       BUFFERIZE:   %[[B_HIST:.+]] = memref.alloc() {{.*}} : memref<3x4xf32>
//       BUFFERIZE:   %[[B_SCRATCH:.+]] = memref.alloca() {{.*}} : memref<4xf32>
//       BUFFERIZE:   scf.for %[[B_IV:.+]] =
//   BUFFERIZE-NOT:     memref.alloc
//       BUFFERIZE:     %[[B_SLICE:.+]] = memref.subview %[[B_VALS]][%[[B_IV]], 0] [1, 4] [1, 1]
//   BUFFERIZE-NOT:     memref.alloc
//       BUFFERIZE:     linalg.generic {{.*}} ins(%[[B_INIT]], %[[B_SLICE]] : {{.*}}) outs(%[[B_SCRATCH]] : memref<4xf32>)
//   BUFFERIZE-NOT:     memref.alloc
//       BUFFERIZE:     %[[B_HIST_SUB:.+]] = memref.subview %[[B_HIST]][%[[B_IV]], 0] [1, 4] [1, 1]
//   BUFFERIZE-NOT:     memref.alloc
//       BUFFERIZE:     memref.copy %[[B_INIT]], %[[B_HIST_SUB]]
//   BUFFERIZE-NOT:     memref.alloc
//       BUFFERIZE:     linalg.copy ins(%[[B_SCRATCH]] : memref<4xf32>) outs(%[[B_INIT]] : {{.*}})
//   BUFFERIZE-NOT:     memref.alloc
//       BUFFERIZE:   return %[[B_INIT]], %[[B_HIST]]
nv_tensor_ir.graph @exclusive_scan(
    %initial: tensor<4xf32>, %values: tensor<3x4xf32>)
    -> (tensor<4xf32>, tensor<3x4xf32>) {
  %final, %history = scan_slice(%initial, %values)
      <scan_dimensions = [0], output_dimensions = [0]>
      : (tensor<4xf32>, tensor<3x4xf32>) {
    ^bb0(%carry: tensor<4xf32>, %value: tensor<4xf32>):
      %next = add %carry, %value : tensor<4xf32>
      yield %next, %carry : tensor<4xf32>, tensor<4xf32>
  }
  results %final, %history : tensor<4xf32>, tensor<3x4xf32>
}
