// RUN: tensor_ir-opt %s --tir-linalg-pipeline='use-libm' \
// RUN:   | mlir-runner -e main -entry-point-result=void

// exp(beta * x) overflows f32 for these inputs, but softplus stays finite:
// softplus(200) = 200 with beta = 1, and softplus(-200) = -200 with
// beta = -1.

func.func @softplus(%x: tensor<1xf32>) -> tensor<1xf32> {
  %r = nv_tensor_ir.softplus_fwd<beta = 1.0 : f64> %x : tensor<1xf32>
  return %r : tensor<1xf32>
}

func.func @softplus_negative_beta(%x: tensor<1xf32>) -> tensor<1xf32> {
  %r = nv_tensor_ir.softplus_fwd<beta = -1.0 : f64> %x : tensor<1xf32>
  return %r : tensor<1xf32>
}

func.func @main() {
  %i0 = arith.constant 0 : index

  %large = arith.constant dense<200.0> : tensor<1xf32>
  %positive = func.call @softplus(%large) : (tensor<1xf32>) -> tensor<1xf32>
  %positive_0 = tensor.extract %positive[%i0] : tensor<1xf32>
  %positive_expected = arith.constant 200.0 : f32
  %positive_ok = arith.cmpf oeq, %positive_0, %positive_expected : f32
  cf.assert %positive_ok, "softplus overflowed for large beta * x"

  %small = arith.constant dense<-200.0> : tensor<1xf32>
  %negative = func.call @softplus_negative_beta(%small)
      : (tensor<1xf32>) -> tensor<1xf32>
  %negative_0 = tensor.extract %negative[%i0] : tensor<1xf32>
  %negative_expected = arith.constant -200.0 : f32
  %negative_ok = arith.cmpf oeq, %negative_0, %negative_expected : f32
  cf.assert %negative_ok, "softplus overflowed for negative beta"
  return
}
