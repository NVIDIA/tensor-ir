// RUN: tensor_ir-opt -mlir-print-local-scope -split-input-file %s | FileCheck %s
// RUN: tensor_ir-opt -mlir-print-local-scope -split-input-file %s \
// RUN:   | tensor_ir-opt -mlir-print-local-scope -split-input-file | FileCheck %s

//===----------------------------------------------------------------------===//
// MemLayoutAttr
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @mem_layout
// CHECK-SAME: aligned = #nv_tensor_ir.mem_layout<alignment = 16>
// CHECK-SAME: both = #nv_tensor_ir.mem_layout<strides = [?<div = 8>, 1], alignment = 16>
// CHECK-SAME: defaults = #nv_tensor_ir.mem_layout<strides = [?, ?]>
// CHECK-SAME: dynamic = #nv_tensor_ir.mem_layout<strides = [?, ?<div = 8>, ?<i64>, ?<i64, div = 32>, 1]>
// CHECK-SAME: static = #nv_tensor_ir.mem_layout<strides = [8, 1, 0]>
func.func @mem_layout() attributes {
    static = #nv_tensor_ir.mem_layout<strides = [8, 1, 0]>,
    dynamic = #nv_tensor_ir.mem_layout<strides = [?, ?<div = 8>, ?<i64>, ?<div = 32, i64>, 1]>,
    defaults = #nv_tensor_ir.mem_layout<strides = [?<i32, div = 1>, ?<div = 1>]>,
    aligned = #nv_tensor_ir.mem_layout<alignment = 16>,
    both = #nv_tensor_ir.mem_layout<alignment = 16, strides = [?<div = 8>, 1]>} {
  return
}
