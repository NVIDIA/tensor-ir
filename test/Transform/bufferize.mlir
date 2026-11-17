// RUN: split-file %s %t
// RUN: tensor_ir-opt %t/bufferize.mlir --tir-bufferize --split-input-file | FileCheck %t/bufferize.mlir --implicit-check-not='nv_tensor_ir.load' --implicit-check-not='nv_tensor_ir.store' --implicit-check-not='ptr.to_ptr'

// RUN: tensor_ir-opt %t/signatures.mlir --split-input-file --materialize-default-strides --tir-bufferize | FileCheck %t/signatures.mlir

//--- bufferize.mlir
// CHECK-LABEL: func.func @add_dispatch(
// CHECK-SAME: %[[LHS:[^:]+]]: memref<?x32xf32, strided<[?, 1]>> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<alignment = 16>}
// CHECK-SAME: %[[RHS:[^:]+]]: memref<?x32xf32, strided<[?, 1]>> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<alignment = 16>}
// CHECK-SAME: %[[OUT:[^:]+]]: memref<?x32xf32, strided<[?, 1]>> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<alignment = 16>}
// CHECK-SAME: attributes {nv_tensor_ir.bufferized_program
// CHECK: %[[LHS_TENSOR:.*]] = bufferization.to_tensor %[[LHS]] restrict : memref<?x32xf32, strided<[?, 1]>> to tensor<?x32xf32>
// CHECK: %[[RHS_TENSOR:.*]] = bufferization.to_tensor %[[RHS]] restrict
// CHECK: %[[SUM:.*]] = nv_tensor_ir.add %[[LHS_TENSOR]], %[[RHS_TENSOR]]
// CHECK: bufferization.materialize_in_destination %[[SUM]] in restrict writable %[[OUT]]
// CHECK-NOT: scf.forall
nv_tensor_ir.graph @add(
    %lhs: tensor<?x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, 1], alignment = 16>},
    %rhs: tensor<?x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, 1], alignment = 16>})
    -> (tensor<?x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, 1], alignment = 16>}) {
  %sum = add %lhs, %rhs : tensor<?x32xf32>
  results %sum : tensor<?x32xf32>
}

// -----

// CHECK-LABEL: func.func @identity_layout_dispatch(
// CHECK-SAME: %[[INPUT:[^:]+]]: memref<8x4xf16> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<alignment = 2>}
// CHECK-SAME: %[[OUTPUT:[^:]+]]: memref<8x4xf16> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<alignment = 2>}
// CHECK: %[[TENSOR:.*]] = bufferization.to_tensor %[[INPUT]] restrict
// CHECK: %[[RESULT:.*]] = nv_tensor_ir.cos %[[TENSOR]]
// CHECK: bufferization.materialize_in_destination %[[RESULT]] in restrict writable %[[OUTPUT]]
nv_tensor_ir.graph @identity_layout(%input: tensor<8x4xf16>)
    -> tensor<8x4xf16> {
  %result = cos %input : tensor<8x4xf16>
  results %result : tensor<8x4xf16>
}


// -----

// Tests that allow_tma = false is recorded on the boundary memref argument,
// where FormGrid reads it, and that the default (true) is not materialized.

// CHECK-LABEL: func.func @allow_tma_dispatch(
// CHECK-SAME: %[[INPUT:[^:]+]]: memref<8x4xf16> {nv_tensor_ir.allow_tma = false, nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<alignment = 2>}
// CHECK-SAME: %[[OUTPUT:[^:]+]]: memref<8x4xf16> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<alignment = 2>})
// CHECK: %[[TENSOR:.*]] = bufferization.to_tensor %[[INPUT]] restrict
// CHECK: %[[RESULT:.*]] = nv_tensor_ir.cos %[[TENSOR]]
// CHECK: bufferization.materialize_in_destination %[[RESULT]] in restrict writable %[[OUTPUT]]
nv_tensor_ir.graph @allow_tma(
    %input: tensor<8x4xf16> {nv_tensor_ir.allow_tma = false})
    -> tensor<8x4xf16> {
  %result = cos %input : tensor<8x4xf16>
  results %result : tensor<8x4xf16>
}

//--- signatures.mlir
// CHECK-LABEL: module @static
// CHECK: nv_tensor_ir.entrypoint_metadata = #nv_tensor_ir.entrypoint_metadata<
// CHECK-SAME: name = "pointwise", signature = (memref<1024x64xf32, strided<[64, 1]>>) -> memref<1024x64xf32, strided<[64, 1]>>
module @static {
  nv_tensor_ir.graph @pointwise(%input: tensor<1024x64xf32>) -> tensor<1024x64xf32> {
    %output = abs %input : tensor<1024x64xf32>
    results %output : tensor<1024x64xf32>
  }
}

// -----

// CHECK-LABEL: module @scalar
// CHECK: signature = (si32, memref<8x4xf16, strided<[4, 1]>>) -> memref<8x4xf16, strided<[4, 1]>>
module @scalar {
  nv_tensor_ir.graph @mixed(%value: si32, %input: tensor<8x4xf16>) -> tensor<8x4xf16> {
    results %input : tensor<8x4xf16>
  }
}

// -----

// CHECK-LABEL: module @rank_zero
// CHECK: signature = (memref<f32>, memref<8x4xf32, strided<[4, 1]>>) -> (memref<f32>, memref<8x4xf32, strided<[4, 1]>>)
module @rank_zero {
  nv_tensor_ir.graph @mixed(%scalar: tensor<f32>, %input: tensor<8x4xf32>) -> (tensor<f32>, tensor<8x4xf32>) {
    results %scalar, %input : tensor<f32>, tensor<8x4xf32>
  }
}

// -----

// CHECK-LABEL: module @dynamic
// CHECK: signature = (memref<?x64xf32>) -> memref<?x64xf32, strided<[1, 0]>>
module @dynamic {
  nv_tensor_ir.graph @strided(%input: tensor<?x64xf32>) -> (tensor<?x64xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 0]>}) {
    results %input : tensor<?x64xf32>
  }
}

// -----

// CHECK-LABEL: module @dtypes
// CHECK: signature = ({{.*}}i1{{.*}}si8{{.*}}si16{{.*}}si32{{.*}}si64{{.*}}ui8{{.*}}ui16{{.*}}ui32{{.*}}ui64{{.*}}f16{{.*}}bf16{{.*}}f32{{.*}}f64{{.*}}f8E4M3FN{{.*}}f8E5M2
module @dtypes {
  nv_tensor_ir.graph @recognized(
      %b: i1, %s8: si8, %s16: si16, %s32: si32, %s64: si64,
      %u8: ui8, %u16: ui16, %u32: ui32, %u64: ui64,
      %f16: f16, %bf16: bf16, %f32: f32, %f64: f64,
      %f8a: f8E4M3FN, %f8b: f8E5M2, %input: tensor<8x4xf32>) -> tensor<8x4xf32> {
    results %input : tensor<8x4xf32>
  }
}

// -----

// CHECK-LABEL: module @layout_modes
// CHECK: signature = (memref<?x?xf32>, memref<?x?xf32, strided<[?, 1]>>) -> memref<?x?xf32>
module @layout_modes {
  nv_tensor_ir.graph @mixed(%implicit: tensor<?x?xf32>, %explicit: tensor<?x?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, 1]>}) -> tensor<?x?xf32> {
    results %implicit : tensor<?x?xf32>
  }
}
