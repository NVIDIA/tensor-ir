// RUN: tensor_ir-opt %s \
// RUN:   --pass-pipeline='builtin.module(nv_tensor_ir.graph(materialize-default-strides),tir-bufferize,func.func(tir-normalize,tile-selection{tile-size=4},tir-form-grid))' \
// RUN:   | FileCheck %s

// A scan_slice step of four logical FP4 elements advances two bytes. All
// dynamic origins therefore retain gcd(16, 2) = 2 byte alignment, not four
// bytes.
// CHECK-LABEL: func.func @fp4_scan_stride_four_is_two_bytes_dispatch(
// CHECK-SAME: %[[INITIAL:[^:]+]]: memref<4xf4E2M1FN
// CHECK-SAME: %[[VALUES:[^:]+]]: memref<3x4xf4E2M1FN
// CHECK: %[[LOOP:.*]] = scf.for %[[IV:[^ ]+]] =
// CHECK: %[[FOUR:.*]] = arith.constant 4 : index
// CHECK: %[[DELTA:.*]] = arith.muli %[[IV]], %[[FOUR]] : index
// CHECK: %[[ORIGIN:.*]] = arith.addi {{.*}}, %[[DELTA]] : index
// CHECK: %[[VIEW:.*]] = memref.reinterpret_cast %[[VALUES]] to offset: [%[[ORIGIN]]], sizes: [4], strides: [1]
// CHECK: nv_tensor_ir.load %[[VIEW]] tile_indices [0], alignment 2 :
nv_tensor_ir.graph @fp4_scan_stride_four_is_two_bytes(
    %initial: tensor<4xf4E2M1FN>,
    %values: tensor<3x4xf4E2M1FN> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<alignment = 16>})
    -> tensor<4xf4E2M1FN> {
  %final = scan_slice(%initial, %values)
      <scan_dimensions = [0], output_dimensions = []>
      : (tensor<4xf4E2M1FN>, tensor<3x4xf4E2M1FN>) {
    ^bb0(%carry: tensor<4xf4E2M1FN>, %value: tensor<4xf4E2M1FN>):
      yield %value : tensor<4xf4E2M1FN>
  }
  results %final : tensor<4xf4E2M1FN>
}
