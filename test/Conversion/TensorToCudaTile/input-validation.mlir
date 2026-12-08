// RUN: split-file %s %t
// RUN: tensor_ir-opt %t/empty.mlir -layout-propagation-pipeline -verify-diagnostics
// RUN: tensor_ir-opt %t/uniform-index.mlir -layout-propagation-pipeline="tile-size=2" | FileCheck %s --check-prefix=INDEX
// RUN: tensor_ir-opt %t/unused-computation.mlir -layout-propagation-pipeline | FileCheck %s --check-prefix=UNUSED
// RUN: tensor_ir-opt %t/dynamic-persistence.mlir -layout-propagation-pipeline="persistence-mode=static sm-count=1 tile-size=2" | FileCheck %s --check-prefix=PERSIST

//--- empty.mlir

// expected-error @below {{expects mem_layout strides to be valid for corresponding shape 'tensor<0x8xf32>', but got #nv_tensor_ir.mem_layout<strides = [8, 1]>}}
nv_tensor_ir.graph @empty(%a: tensor<0x8xf32>) -> tensor<0x8xf32> {
  %r = abs %a : tensor<0x8xf32>
  results %r : tensor<0x8xf32>
}

//--- uniform-index.mlir

// INDEX-LABEL: entry @uniform_index(
// INDEX-SAME: tile<f32>, {{.*}}tile<ptr<f32>>, {{.*}}tile<i32>
// INDEX: broadcast
// INDEX: store_view_tko
nv_tensor_ir.graph @uniform_index(%value: f32, %n: index) -> tensor<?xf32> {
  %r = splat %value dynamic_dims(%n) : tensor<?xf32>
  results %r : tensor<?xf32>
}

//--- unused-computation.mlir

// UNUSED-LABEL: entry @unused_computation()
// UNUSED-NOT: make_tensor_view
// UNUSED: return
nv_tensor_ir.graph @unused_computation() {
  %unused = nv_tensor_ir.constant dense<1.0> : tensor<8x8xf32>
  results
}

//--- dynamic-persistence.mlir

// PERSIST-LABEL: entry @dynamic_persistence(
// PERSIST: for
// PERSIST: load_view_tko
// PERSIST: store_view_tko
nv_tensor_ir.graph @dynamic_persistence(%a: tensor<8x?xf32>) -> tensor<8x?xf32> {
  %r = abs %a : tensor<8x?xf32>
  results %r : tensor<8x?xf32>
}
