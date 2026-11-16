// RUN: tensor_ir-compiler %s --reproducer-dir=%t
// RUN: cat %t-*/analyze-tensorir-graph.mlir | FileCheck %s
// RUN: cat %t-*/lower-tensorir-to-cudatile.mlir | FileCheck %s
// RUN: cat %t-*/select-tile.mlir | FileCheck %s
// RUN: cat %t-*/select-tile.mlir | FileCheck %s --check-prefix=RESOLVED


module {
  // CHECK-LABEL: func
  nv_tensor_ir.graph @func(
    %a: tensor<8x8xf32> {nv_tensor_ir.stride = "(8,1)"},
    %b: tensor<8x8xf32> {nv_tensor_ir.stride = "(8,1)"}
  ) -> (tensor<8x8xf32> {nv_tensor_ir.stride = "(8,1)"}) {
    %mul = mul %a, %b : tensor<8x8xf32>
    %size = dim %mul dimension = 0 : tensor<8x8xf32>
    // CHECK: mlir_reproducer
    // CHECK: pipeline
    results %mul : tensor<8x8xf32>
  }
}

// RESOLVED: arith.constant 8 : index
// RESOLVED-NOT: dim
// RESOLVED: results
