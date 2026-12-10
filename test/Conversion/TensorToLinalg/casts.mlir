// RUN: tensor_ir-opt %s --split-input-file --mlir-print-local-scope \
// RUN:   --convert-tensor-to-linalg \
// RUN:   | FileCheck %s --implicit-check-not=nv_tensor_ir.
// RUN: tensor_ir-opt %s --split-input-file \
// RUN:   --convert-tensor-to-linalg --convert-tensor-to-linalg \
// RUN:   | tensor_ir-opt --split-input-file --mlir-print-local-scope \
// RUN:   | FileCheck %s --implicit-check-not=nv_tensor_ir.

// CHECK-LABEL: func.func @cast_f16_f32(
nv_tensor_ir.graph @cast_f16_f32(%a: tensor<2xf16>) -> tensor<2xf32> {
  %r = convert %a : tensor<2xf16> -> tensor<2xf32>
  results %r : tensor<2xf32>
}
// CHECK: arith.extf
// CHECK: linalg.yield

// -----

// CHECK-LABEL: func.func @cast_f64_f32(
nv_tensor_ir.graph @cast_f64_f32(%a: tensor<2xf64>) -> tensor<2xf32> {
  %r = convert %a : tensor<2xf64> -> tensor<2xf32>
  results %r : tensor<2xf32>
}
// CHECK: arith.truncf
// CHECK: linalg.yield

// -----

// CHECK-LABEL: func.func @cast_f32_i1(
nv_tensor_ir.graph @cast_f32_i1(%a: tensor<2xf32>) -> tensor<2xi1> {
  %r = convert %a : tensor<2xf32> -> tensor<2xi1>
  results %r : tensor<2xi1>
}
// CHECK: arith.cmpf une,
// CHECK: linalg.yield

// -----

// CHECK-LABEL: func.func @cast_i1_f32(
nv_tensor_ir.graph @cast_i1_f32(%a: tensor<2xi1>) -> tensor<2xf32> {
  %r = convert %a : tensor<2xi1> -> tensor<2xf32>
  results %r : tensor<2xf32>
}
// CHECK: arith.uitofp
// CHECK: linalg.yield

// -----

// CHECK-LABEL: func.func @cast_f32_f32(
nv_tensor_ir.graph @cast_f32_f32(%a: tensor<2xf32>) -> tensor<2xf32> {
  %r = convert %a : tensor<2xf32> -> tensor<2xf32>
  results %r : tensor<2xf32>
}
// CHECK-NOT: arith.
// CHECK-NOT: linalg.generic
// CHECK: return %arg0

// -----

// CHECK-LABEL: func.func @cast_f16_bf16(
nv_tensor_ir.graph @cast_f16_bf16(%a: tensor<2xf16>) -> tensor<2xbf16> {
  %r = convert %a : tensor<2xf16> -> tensor<2xbf16>
  results %r : tensor<2xbf16>
}
// CHECK: arith.convertf %{{.*}} : f16 to bf16
// CHECK: linalg.yield

// -----

// CHECK-LABEL: func.func @cast_bf16_f16(
nv_tensor_ir.graph @cast_bf16_f16(%a: tensor<2xbf16>) -> tensor<2xf16> {
  %r = convert %a : tensor<2xbf16> -> tensor<2xf16>
  results %r : tensor<2xf16>
}
// CHECK: arith.convertf %{{.*}} : bf16 to f16
// CHECK: linalg.yield

// -----

// CHECK-LABEL: func.func @cast_f8E5M2_f8E4M3FN(
nv_tensor_ir.graph @cast_f8E5M2_f8E4M3FN(%a: tensor<2xf8E5M2>) -> tensor<2xf8E4M3FN> {
  %r = convert %a : tensor<2xf8E5M2> -> tensor<2xf8E4M3FN>
  results %r : tensor<2xf8E4M3FN>
}
// CHECK: arith.convertf %{{.*}} : f8E5M2 to f8E4M3FN
// CHECK: linalg.yield

// -----

// CHECK-LABEL: func.func @bitcast_f32_to_si32(
// CHECK-SAME: %[[A:.*]]: tensor<?x4xf32>
nv_tensor_ir.graph @bitcast_f32_to_si32(%a: tensor<?x4xf32>) -> tensor<?x4xsi32> {
  %r = bitcast %a : tensor<?x4xf32> -> tensor<?x4xsi32>
  results %r : tensor<?x4xsi32>
}
// CHECK: %[[C0:.*]] = arith.constant 0 : index
// CHECK: %[[D0:.*]] = tensor.dim %[[A]], %[[C0]] : tensor<?x4xf32>
// CHECK: %[[EMPTY:.*]] = tensor.empty(%[[D0]]) : tensor<?x4xi32>
// CHECK: %[[RES:.*]] = linalg.generic
// CHECK-SAME: indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>]
// CHECK-SAME: ins(%[[A]] : tensor<?x4xf32>) outs(%[[EMPTY]] : tensor<?x4xi32>)
// CHECK: ^bb0(%[[IN:.*]]: f32, %{{.*}}: i32):
// CHECK: %[[BITS:.*]] = arith.bitcast %[[IN]] : f32 to i32
// CHECK: linalg.yield %[[BITS]] : i32
// CHECK: return %[[RES]] : tensor<?x4xi32>

// -----

// Signed-to-unsigned integer bitcast becomes a no-op once signless.
// CHECK-LABEL: func.func @bitcast_si64_to_ui64(
// CHECK-SAME: %[[A:.*]]: tensor<4xi64>
nv_tensor_ir.graph @bitcast_si64_to_ui64(%a: tensor<4xsi64>) -> tensor<4xui64> {
  %r = bitcast %a : tensor<4xsi64> -> tensor<4xui64>
  results %r : tensor<4xui64>
}
// CHECK-NOT: linalg.generic
// CHECK-NOT: arith.bitcast
// CHECK: return %[[A]] : tensor<4xi64>

// -----

// CHECK-LABEL: func.func @bitcast_bf16_to_f16(
// CHECK-SAME: %[[A:.*]]: tensor<8xbf16>
nv_tensor_ir.graph @bitcast_bf16_to_f16(%a: tensor<8xbf16>) -> tensor<8xf16> {
  %r = bitcast %a : tensor<8xbf16> -> tensor<8xf16>
  results %r : tensor<8xf16>
}
// CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<8xf16>
// CHECK: %[[RES:.*]] = linalg.generic
// CHECK-SAME: ins(%[[A]] : tensor<8xbf16>) outs(%[[EMPTY]] : tensor<8xf16>)
// CHECK: ^bb0(%[[IN:.*]]: bf16, %{{.*}}: f16):
// CHECK: %[[BITS:.*]] = arith.bitcast %[[IN]] : bf16 to f16
// CHECK: linalg.yield %[[BITS]] : f16
// CHECK: return %[[RES]] : tensor<8xf16>

// -----

// CHECK-LABEL: func.func @bitcast_fp8_to_ui8(
// CHECK-SAME: %[[A:.*]]: tensor<8xf8E4M3FN>
nv_tensor_ir.graph @bitcast_fp8_to_ui8(%a: tensor<8xf8E4M3FN>) -> tensor<8xui8> {
  %r = bitcast %a : tensor<8xf8E4M3FN> -> tensor<8xui8>
  results %r : tensor<8xui8>
}
// CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<8xi8>
// CHECK: %[[RES:.*]] = linalg.generic
// CHECK-SAME: ins(%[[A]] : tensor<8xf8E4M3FN>) outs(%[[EMPTY]] : tensor<8xi8>)
// CHECK: ^bb0(%[[IN:.*]]: f8E4M3FN, %{{.*}}: i8):
// CHECK: %[[BITS:.*]] = arith.bitcast %[[IN]] : f8E4M3FN to i8
// CHECK: linalg.yield %[[BITS]] : i8
// CHECK: return %[[RES]] : tensor<8xi8>

// -----

// CHECK-LABEL: func.func @bitcast_rank0(
// CHECK-SAME: %[[A:.*]]: tensor<i32>
nv_tensor_ir.graph @bitcast_rank0(%a: tensor<ui32>) -> tensor<f32> {
  %r = bitcast %a : tensor<ui32> -> tensor<f32>
  results %r : tensor<f32>
}
// CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<f32>
// CHECK: %[[RES:.*]] = linalg.generic
// CHECK-SAME: ins(%[[A]] : tensor<i32>) outs(%[[EMPTY]] : tensor<f32>)
// CHECK: ^bb0(%[[IN:.*]]: i32, %{{.*}}: f32):
// CHECK: %[[BITS:.*]] = arith.bitcast %[[IN]] : i32 to f32
// CHECK: linalg.yield %[[BITS]] : f32
// CHECK: return %[[RES]] : tensor<f32>
