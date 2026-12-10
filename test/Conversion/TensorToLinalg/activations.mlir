// RUN: tensor_ir-opt %s --split-input-file --mlir-print-local-scope \
// RUN:   --convert-tensor-to-linalg \
// RUN:   | FileCheck %s --implicit-check-not=nv_tensor_ir.
// RUN: tensor_ir-opt %s --split-input-file \
// RUN:   --convert-tensor-to-linalg --convert-tensor-to-linalg \
// RUN:   | tensor_ir-opt --split-input-file --mlir-print-local-scope \
// RUN:   | FileCheck %s --implicit-check-not=nv_tensor_ir.

// CHECK-LABEL: func.func @relu_fwd(
nv_tensor_ir.graph @relu_fwd(%a: tensor<2xf16>) -> tensor<2xf16> {
  %r = relu_fwd %a : tensor<2xf16>
  results %r : tensor<2xf16>
}
// CHECK: arith.constant 0.000000e+00
// CHECK-NOT: arith.extf
// CHECK: arith.maximumf {{.*}} : f16
// CHECK: linalg.yield

// -----

// CHECK-LABEL: func.func @tanh_fwd(
nv_tensor_ir.graph @tanh_fwd(%a: tensor<2xf32>) -> tensor<2xf32> {
  %r = tanh_fwd %a : tensor<2xf32>
  results %r : tensor<2xf32>
}
// CHECK: math.tanh
// CHECK: linalg.yield
