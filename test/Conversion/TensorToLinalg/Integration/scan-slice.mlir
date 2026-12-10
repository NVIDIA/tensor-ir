// RUN: tensor_ir-opt %s --tir-linalg-pipeline \
// RUN:   | mlir-runner -e main -entry-point-result=void

func.func @check_f32(%actual: tensor<?xf32>, %expected: tensor<?xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %n = tensor.dim %actual, %c0 : tensor<?xf32>
  %en = tensor.dim %expected, %c0 : tensor<?xf32>
  %same_n = arith.cmpi eq, %n, %en : index
  cf.assert %same_n, "scan_slice extent mismatch"
  scf.for %i = %c0 to %n step %c1 {
    %a = tensor.extract %actual[%i] : tensor<?xf32>
    %e = tensor.extract %expected[%i] : tensor<?xf32>
    %ok = arith.cmpf oeq, %a, %e : f32
    cf.assert %ok, "scan_slice f32 mismatch"
  }
  return
}

func.func @main() {
  // 1. Forward prefix sum
  %init = arith.constant dense<[10.0, 20.0]> : tensor<2xf32>
  %vals = arith.constant dense<[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]> : tensor<4x2xf32>
  %f0, %h0 = nv_tensor_ir.scan_slice (%init, %vals)
      <scan_dimensions = [0], output_dimensions = [0]>
      : (tensor<2xf32>, tensor<4x2xf32>) {
    ^bb0(%carry: tensor<2xf32>, %v: tensor<2xf32>):
      %next = add %carry, %v : tensor<2xf32>
      yield %next, %next : tensor<2xf32>, tensor<2xf32>
  }
  %ef0 = arith.constant dense<[26.0, 40.0]> : tensor<2xf32>
  %eh0 = arith.constant dense<[11.0, 22.0, 14.0, 26.0, 19.0, 32.0, 26.0, 40.0]> : tensor<8xf32>
  %f0_d = tensor.cast %f0 : tensor<2xf32> to tensor<?xf32>
  %ef0_d = tensor.cast %ef0 : tensor<2xf32> to tensor<?xf32>
  func.call @check_f32(%f0_d, %ef0_d) : (tensor<?xf32>, tensor<?xf32>) -> ()
  %h0_flat = tensor.collapse_shape %h0 [[0, 1]] : tensor<4x2xf32> into tensor<8xf32>
  %h0_d = tensor.cast %h0_flat : tensor<8xf32> to tensor<?xf32>
  %eh0_d = tensor.cast %eh0 : tensor<8xf32> to tensor<?xf32>
  func.call @check_f32(%h0_d, %eh0_d) : (tensor<?xf32>, tensor<?xf32>) -> ()

  // 2. Reverse suffix sum (history stored at original scan indices)
  %z2 = arith.constant dense<[0.0, 0.0]> : tensor<2xf32>
  %rvals = arith.constant dense<[[1.0, 10.0], [2.0, 20.0], [4.0, 40.0]]> : tensor<3x2xf32>
  %rf, %rh = nv_tensor_ir.scan_slice (%z2, %rvals)
      <scan_dimensions = [0], output_dimensions = [0], reverse = true>
      : (tensor<2xf32>, tensor<3x2xf32>) {
    ^bb0(%carry: tensor<2xf32>, %v: tensor<2xf32>):
      %next = add %carry, %v : tensor<2xf32>
      yield %next, %next : tensor<2xf32>, tensor<2xf32>
  }
  %erf = arith.constant dense<[7.0, 70.0]> : tensor<2xf32>
  %erh = arith.constant dense<[7.0, 70.0, 6.0, 60.0, 4.0, 40.0]> : tensor<6xf32>
  %rf_d = tensor.cast %rf : tensor<2xf32> to tensor<?xf32>
  %erf_d = tensor.cast %erf : tensor<2xf32> to tensor<?xf32>
  func.call @check_f32(%rf_d, %erf_d) : (tensor<?xf32>, tensor<?xf32>) -> ()
  %rh_flat = tensor.collapse_shape %rh [[0, 1]] : tensor<3x2xf32> into tensor<6xf32>
  %rh_d = tensor.cast %rh_flat : tensor<6xf32> to tensor<?xf32>
  %erh_d = tensor.cast %erh : tensor<6xf32> to tensor<?xf32>
  func.call @check_f32(%rh_d, %erh_d) : (tensor<?xf32>, tensor<?xf32>) -> ()

  // 3. Multi-input signed scan with distinct scan axes and non-zero output dim
  %sinit = nv_tensor_ir.constant dense<[1, -1]> : tensor<2xsi32>
  %sa = nv_tensor_ir.constant dense<[[2, 3], [4, 5], [6, 7]]> : tensor<3x2xsi32>
  %sb = nv_tensor_ir.constant dense<[[10, 20, 30], [1, 2, 3]]> : tensor<2x3xsi32>
  %sf, %sh = nv_tensor_ir.scan_slice (%sinit, %sa, %sb)
      <scan_dimensions = [0, 1], output_dimensions = [1]>
      : (tensor<2xsi32>, tensor<3x2xsi32>, tensor<2x3xsi32>) {
    ^bb0(%carry: tensor<2xsi32>, %va: tensor<2xsi32>, %vb: tensor<2xsi32>):
      %prod = mul %va, %vb : tensor<2xsi32>
      %next = add %carry, %prod : tensor<2xsi32>
      yield %next, %next : tensor<2xsi32>, tensor<2xsi32>
  }
  %sff = nv_tensor_ir.convert %sf : tensor<2xsi32> -> tensor<2xf32>
  %shf = nv_tensor_ir.convert %sh : tensor<2x3xsi32> -> tensor<2x3xf32>
  %esf = arith.constant dense<[281.0, 33.0]> : tensor<2xf32>
  %esh = arith.constant dense<[21.0, 101.0, 281.0, 2.0, 12.0, 33.0]> : tensor<6xf32>
  %sff_d = tensor.cast %sff : tensor<2xf32> to tensor<?xf32>
  %esf_d = tensor.cast %esf : tensor<2xf32> to tensor<?xf32>
  func.call @check_f32(%sff_d, %esf_d) : (tensor<?xf32>, tensor<?xf32>) -> ()
  %shf_flat = tensor.collapse_shape %shf [[0, 1]] : tensor<2x3xf32> into tensor<6xf32>
  %shf_d = tensor.cast %shf_flat : tensor<6xf32> to tensor<?xf32>
  %esh_d = tensor.cast %esh : tensor<6xf32> to tensor<?xf32>
  func.call @check_f32(%shf_d, %esh_d) : (tensor<?xf32>, tensor<?xf32>) -> ()

  // 4. Rank-0 carry with rank-1 scanned input and history
  %r0_init = arith.constant dense<5.0> : tensor<f32>
  %r0_vals = arith.constant dense<[1.0, 2.0, 3.0, 4.0]> : tensor<4xf32>
  %r0_f, %r0_h = nv_tensor_ir.scan_slice (%r0_init, %r0_vals)
      <scan_dimensions = [0], output_dimensions = [0]>
      : (tensor<f32>, tensor<4xf32>) {
    ^bb0(%carry: tensor<f32>, %v: tensor<f32>):
      %next = add %carry, %v : tensor<f32>
      yield %next, %next : tensor<f32>, tensor<f32>
  }
  %r0_fv = tensor.extract %r0_f[] : tensor<f32>
  %e15 = arith.constant 15.0 : f32
  %r0_ok = arith.cmpf oeq, %r0_fv, %e15 : f32
  cf.assert %r0_ok, "rank-0 carry mismatch"
  %er0_h = arith.constant dense<[6.0, 8.0, 11.0, 15.0]> : tensor<4xf32>
  %r0_h_d = tensor.cast %r0_h : tensor<4xf32> to tensor<?xf32>
  %er0_h_d = tensor.cast %er0_h : tensor<4xf32> to tensor<?xf32>
  func.call @check_f32(%r0_h_d, %er0_h_d) : (tensor<?xf32>, tensor<?xf32>) -> ()

  // 5. Body with expanded avg reduction and unit-dim side output
  %z22 = arith.constant dense<0.0> : tensor<2x2xf32>
  %v222 = arith.constant dense<[[[1.0, 3.0], [5.0, 7.0]], [[3.0, 5.0], [7.0, 9.0]]]> : tensor<2x2x2xf32>
  %mf, %mh = nv_tensor_ir.scan_slice (%z22, %v222)
      <scan_dimensions = [0], output_dimensions = [0]>
      : (tensor<2x2xf32>, tensor<2x2x2xf32>) {
    ^bb0(%carry: tensor<2x2xf32>, %v: tensor<2x2xf32>):
      %next = add %carry, %v : tensor<2x2xf32>
      %avg = reduce(%next)<dimensions = [1], reduction_mode = <avg>>
          : tensor<2x2xf32> -> tensor<2x1xf32>
      yield %next, %avg : tensor<2x2xf32>, tensor<2x1xf32>
  }
  %emh = arith.constant dense<[2.0, 6.0, 6.0, 14.0]> : tensor<4xf32>
  %mh_flat = tensor.collapse_shape %mh [[0, 1, 2]] : tensor<2x2x1xf32> into tensor<4xf32>
  %mh_d = tensor.cast %mh_flat : tensor<4xf32> to tensor<?xf32>
  %emh_d = tensor.cast %emh : tensor<4xf32> to tensor<?xf32>
  func.call @check_f32(%mh_d, %emh_d) : (tensor<?xf32>, tensor<?xf32>) -> ()

  // 6. Exclusive prefix sum (history records incoming carry before update)
  %ex_vals = arith.constant dense<[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]> : tensor<3x2xf32>
  %ex_f, %ex_h = nv_tensor_ir.scan_slice (%init, %ex_vals)
      <scan_dimensions = [0], output_dimensions = [0]>
      : (tensor<2xf32>, tensor<3x2xf32>) {
    ^bb0(%carry: tensor<2xf32>, %v: tensor<2xf32>):
      %next = add %carry, %v : tensor<2xf32>
      yield %next, %carry : tensor<2xf32>, tensor<2xf32>
  }
  %eex_f = arith.constant dense<[19.0, 32.0]> : tensor<2xf32>
  %eex_h = arith.constant dense<[10.0, 20.0, 11.0, 22.0, 14.0, 26.0]> : tensor<6xf32>
  %ex_f_d = tensor.cast %ex_f : tensor<2xf32> to tensor<?xf32>
  %eex_f_d = tensor.cast %eex_f : tensor<2xf32> to tensor<?xf32>
  func.call @check_f32(%ex_f_d, %eex_f_d) : (tensor<?xf32>, tensor<?xf32>) -> ()
  %ex_h_flat = tensor.collapse_shape %ex_h [[0, 1]] : tensor<3x2xf32> into tensor<6xf32>
  %ex_h_d = tensor.cast %ex_h_flat : tensor<6xf32> to tensor<?xf32>
  %eex_h_d = tensor.cast %eex_h : tensor<6xf32> to tensor<?xf32>
  func.call @check_f32(%ex_h_d, %eex_h_d) : (tensor<?xf32>, tensor<?xf32>) -> ()
  return
}
