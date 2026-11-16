// RUN: tensor_ir-opt %s --tir-linalg-pipeline='use-libm' \
// RUN:   | mlir-runner -e main -entry-point-result=void

// Narrow composite operations and sums evaluate in f32. Evaluating in the
// element type gives ELU(-4.0007e-4) = -4.8828e-4 and a sum of 0.015625.

func.func @elu_f16(%x: tensor<1xf16>) -> tensor<1xf16> {
  %r = nv_tensor_ir.elu_fwd<beta = 1.0 : f64> %x : tensor<1xf16>
  return %r : tensor<1xf16>
}

func.func @sum_bf16(%x: tensor<4xbf16>) -> tensor<1xbf16> {
  %r = nv_tensor_ir.reduce(%x) <dimensions = [0], reduction_mode = <add>>
      : tensor<4xbf16> -> tensor<1xbf16>
  return %r : tensor<1xbf16>
}

func.func @mod_f16(%x: tensor<3xf16>, %y: tensor<3xf16>) -> tensor<3xf16> {
  %r = nv_tensor_ir.mod %x, %y : tensor<3xf16>
  return %r : tensor<3xf16>
}

func.func @avg_compute_f16(%x: tensor<2xf32>) -> tensor<1xf32> {
  %r = nv_tensor_ir.reduce(%x) <dimensions = [0], reduction_mode = <avg>, compute_type = f16> : tensor<2xf32> -> tensor<1xf32>
  return %r : tensor<1xf32>
}

func.func @norm_compute_f64(%x: tensor<2xf32>) -> tensor<1xf32> {
  %r = nv_tensor_ir.reduce(%x) <dimensions = [0], reduction_mode = <norm2>, compute_type = f64> : tensor<2xf32> -> tensor<1xf32>
  return %r : tensor<1xf32>
}

func.func @unit_compute_f16(%x: tensor<1xf32>) -> tensor<1xf32> {
  %r = nv_tensor_ir.reduce(%x) <dimensions = [0], reduction_mode = <min>, compute_type = f16> : tensor<1xf32> -> tensor<1xf32>
  return %r : tensor<1xf32>
}

func.func @main() {
  %i0 = arith.constant 0 : index
  %i1 = arith.constant 1 : index
  %i2 = arith.constant 2 : index

  %x = arith.constant dense<-4.000663757324219e-04> : tensor<1xf16>
  %elu = func.call @elu_f16(%x) : (tensor<1xf16>) -> tensor<1xf16>
  %elu_0 = tensor.extract %elu[%i0] : tensor<1xf16>
  %elu_expected = arith.constant -4.000663757324219e-04 : f16
  %elu_ok = arith.cmpf oeq, %elu_0, %elu_expected : f16
  cf.assert %elu_ok, "f16 ELU did not round once"

  %values = arith.constant dense<[256.0, 1.0, -256.0, 0.015625]> : tensor<4xbf16>
  %sum = func.call @sum_bf16(%values) : (tensor<4xbf16>) -> tensor<1xbf16>
  %sum_0 = tensor.extract %sum[%i0] : tensor<1xbf16>
  %sum_expected = arith.constant 1.015625 : bf16
  %sum_ok = arith.cmpf oeq, %sum_0, %sum_expected : bf16
  cf.assert %sum_ok, "bf16 sum did not accumulate in f32"

  %large = arith.constant dense<65504.0> : tensor<2xf32>
  %avg = func.call @avg_compute_f16(%large) : (tensor<2xf32>) -> tensor<1xf32>
  %avg0 = tensor.extract %avg[%i0] : tensor<1xf32>
  %inf = arith.constant 0x7F800000 : f32
  %avg_ok = arith.cmpf oeq, %avg0, %inf : f32
  cf.assert %avg_ok, "explicit f16 average did not retain intermediate overflow"

  %huge = arith.constant dense<1.0e20> : tensor<2xf32>
  %norm = func.call @norm_compute_f64(%huge) : (tensor<2xf32>) -> tensor<1xf32>
  %norm0 = tensor.extract %norm[%i0] : tensor<1xf32>
  %norm_ok = arith.cmpf olt, %norm0, %inf : f32
  cf.assert %norm_ok, "explicit f64 norm squared in lower precision"

  %fraction = arith.constant dense<1.0001> : tensor<1xf32>
  %unit = func.call @unit_compute_f16(%fraction) : (tensor<1xf32>) -> tensor<1xf32>
  %unit0 = tensor.extract %unit[%i0] : tensor<1xf32>
  %one_f32 = arith.constant 1.0 : f32
  %unit_ok = arith.cmpf oeq, %unit0, %one_f32 : f32
  cf.assert %unit_ok, "unit reduction lost its compute-type conversion"

  // The quotient of the first pair overflows f16, but its remainder is zero.
  %lhs = arith.constant dense<[65504.0, -2.0, 2.0]> : tensor<3xf16>
  %rhs = arith.constant dense<[0.5, 3.0, -3.0]> : tensor<3xf16>
  %mod = func.call @mod_f16(%lhs, %rhs)
      : (tensor<3xf16>, tensor<3xf16>) -> tensor<3xf16>
  %mod0 = tensor.extract %mod[%i0] : tensor<3xf16>
  %mod1 = tensor.extract %mod[%i1] : tensor<3xf16>
  %mod2 = tensor.extract %mod[%i2] : tensor<3xf16>
  %zero = arith.constant 0.0 : f16
  %one = arith.constant 1.0 : f16
  %minus_one = arith.constant -1.0 : f16
  %ok0 = arith.cmpf oeq, %mod0, %zero : f16
  %ok1 = arith.cmpf oeq, %mod1, %one : f16
  %ok2 = arith.cmpf oeq, %mod2, %minus_one : f16
  cf.assert %ok0, "f16 modulo overflowed its intermediate quotient"
  cf.assert %ok1, "f16 modulo did not correct a negative remainder"
  cf.assert %ok2, "f16 modulo did not correct a positive remainder"
  return
}
