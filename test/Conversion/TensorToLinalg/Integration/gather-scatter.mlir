// RUN: tensor_ir-opt %s --tir-linalg-pipeline \
// RUN:   | mlir-runner -e main -entry-point-result=void

func.func @check_f32(%actual: tensor<?xf32>, %expected: tensor<?xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %n = tensor.dim %actual, %c0 : tensor<?xf32>
  %en = tensor.dim %expected, %c0 : tensor<?xf32>
  %same_n = arith.cmpi eq, %n, %en : index
  cf.assert %same_n, "f32 extent mismatch"
  scf.for %i = %c0 to %n step %c1 {
    %a = tensor.extract %actual[%i] : tensor<?xf32>
    %e = tensor.extract %expected[%i] : tensor<?xf32>
    %ok = arith.cmpf oeq, %a, %e : f32
    cf.assert %ok, "f32 value mismatch"
  }
  return
}

func.func @check_f64(%actual: tensor<?xf64>, %expected: tensor<?xf64>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %n = tensor.dim %actual, %c0 : tensor<?xf64>
  %en = tensor.dim %expected, %c0 : tensor<?xf64>
  %same_n = arith.cmpi eq, %n, %en : index
  cf.assert %same_n, "f64 extent mismatch"
  scf.for %i = %c0 to %n step %c1 {
    %a = tensor.extract %actual[%i] : tensor<?xf64>
    %e = tensor.extract %expected[%i] : tensor<?xf64>
    %ok = arith.cmpf oeq, %a, %e : f64
    cf.assert %ok, "f64 value mismatch"
  }
  return
}

func.func @main() {
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index

  // 1. shape_cast + assume_shape + dynamic splat
  %a4 = arith.constant dense<[1.0, 2.0, 3.0, 4.0]> : tensor<4xf32>
  %a_dyn = tensor.cast %a4 : tensor<4xf32> to tensor<?xf32>
  %b4 = arith.constant dense<[10.0, 20.0, 30.0, 40.0]> : tensor<4xf32>
  %s5 = arith.constant 5.0 : f32
  nv_tensor_ir.assume_shape %a_dyn, [%c4] : tensor<?xf32>
  %splat = nv_tensor_ir.splat %s5 dynamic_dims(%c4) : tensor<?xf32>
  %sum = nv_tensor_ir.add %a_dyn, %splat : tensor<?xf32>
  %refined = nv_tensor_ir.shape_cast %sum : tensor<?xf32> -> tensor<4xf32>
  %sc = nv_tensor_ir.add %refined, %b4 : tensor<4xf32>
  %esc = arith.constant dense<[16.0, 27.0, 38.0, 49.0]> : tensor<4xf32>
  %sc_d = tensor.cast %sc : tensor<4xf32> to tensor<?xf32>
  %esc_d = tensor.cast %esc : tensor<4xf32> to tensor<?xf32>
  func.call @check_f32(%sc_d, %esc_d) : (tensor<?xf32>, tensor<?xf32>) -> ()

  // 2. bitcast preserves exact IEEE-754 bit patterns including -0.0
  %fvals = arith.constant dense<[1.0, -2.5, -0.0]> : tensor<3xf32>
  %fvals_d = tensor.cast %fvals : tensor<3xf32> to tensor<?xf32>
  %bits_u = nv_tensor_ir.bitcast %fvals_d : tensor<?xf32> -> tensor<?xui32>
  %bits_s = nv_tensor_ir.bitcast %bits_u : tensor<?xui32> -> tensor<?xsi32>
  %fback = nv_tensor_ir.bitcast %bits_s : tensor<?xsi32> -> tensor<?xf32>
  %bits_f = nv_tensor_ir.convert %bits_u : tensor<?xui32> -> tensor<?xf64>
  %ebits = arith.constant dense<[1065353216.0, 3223322624.0, 2147483648.0]> : tensor<3xf64>
  %ebits_d = tensor.cast %ebits : tensor<3xf64> to tensor<?xf64>
  func.call @check_f64(%bits_f, %ebits_d) : (tensor<?xf64>, tensor<?xf64>) -> ()
  func.call @check_f32(%fback, %fvals_d) : (tensor<?xf32>, tensor<?xf32>) -> ()

  // 3. gather clamp (negative -> 0, in-bounds -> 1, past-end -> 2)
  %gsrc = arith.constant dense<[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0],
                                [7.0, 8.0, 9.0], [10.0, 11.0, 12.0]]> : tensor<4x3xf32>
  %gidx = nv_tensor_ir.constant dense<[[-5], [1], [99]]> : tensor<3x1xsi32>
  %gout = nv_tensor_ir.gather %gsrc[%gidx] dims = [0] mode = clamp
      : tensor<4x3xf32>, tensor<3x1xsi32> -> tensor<3x2x3xf32>
  %egout = arith.constant dense<[1.0, 2.0, 3.0, 4.0, 5.0, 6.0,
                                 4.0, 5.0, 6.0, 7.0, 8.0, 9.0,
                                 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]> : tensor<18xf32>
  %gout_flat = tensor.collapse_shape %gout [[0, 1, 2]] : tensor<3x2x3xf32> into tensor<18xf32>
  %gout_d = tensor.cast %gout_flat : tensor<18xf32> to tensor<?xf32>
  %egout_d = tensor.cast %egout : tensor<18xf32> to tensor<?xf32>
  func.call @check_f32(%gout_d, %egout_d) : (tensor<?xf32>, tensor<?xf32>) -> ()

  // 4. gather zero_fill with ui64 including UINT64_MAX
  %gsrc2 = arith.constant dense<[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]> : tensor<4x2xf32>
  %gidx_u64 = nv_tensor_ir.constant dense<[[1], [3], [18446744073709551615]]> : tensor<3x1xui64>
  %gz = nv_tensor_ir.gather %gsrc2[%gidx_u64] dims = [0] mode = zero_fill
      : tensor<4x2xf32>, tensor<3x1xui64> -> tensor<3x2x2xf32>
  %egz = arith.constant dense<[3.0, 4.0, 5.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]> : tensor<12xf32>
  %gz_flat = tensor.collapse_shape %gz [[0, 1, 2]] : tensor<3x2x2xf32> into tensor<12xf32>
  %gz_d = tensor.cast %gz_flat : tensor<12xf32> to tensor<?xf32>
  %egz_d = tensor.cast %egz : tensor<12xf32> to tensor<?xf32>
  func.call @check_f32(%gz_d, %egz_d) : (tensor<?xf32>, tensor<?xf32>) -> ()

  // 5. batched dynamic gather
  %bsrc = arith.constant dense<[[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]],
                                [[11.0, 12.0], [13.0, 14.0], [15.0, 16.0], [17.0, 18.0]]]> : tensor<2x4x2xf32>
  %bidx = nv_tensor_ir.constant dense<[[[2]], [[0]]]> : tensor<2x1x1xsi32>
  %bsrc_d = nv_tensor_ir.shape_cast %bsrc : tensor<2x4x2xf32> -> tensor<?x4x?xf32>
  %bidx_d = nv_tensor_ir.shape_cast %bidx : tensor<2x1x1xsi32> -> tensor<?x?x1xsi32>
  %bg = nv_tensor_ir.gather %bsrc_d[%bidx_d] dims = [1] batch_dims = 1 mode = clamp
      : tensor<?x4x?xf32>, tensor<?x?x1xsi32> -> tensor<?x?x2x?xf32>
  %ebg = arith.constant dense<[5.0, 6.0, 7.0, 8.0, 11.0, 12.0, 13.0, 14.0]> : tensor<8xf32>
  %bg_d = tensor.collapse_shape %bg [[0, 1, 2, 3]] : tensor<?x?x2x?xf32> into tensor<?xf32>
  %ebg_d = tensor.cast %ebg : tensor<8xf32> to tensor<?xf32>
  func.call @check_f32(%bg_d, %ebg_d) : (tensor<?xf32>, tensor<?xf32>) -> ()

  // 6. scatter replace + skip (starts [-1, 1, 4]: only start=1 fits in 5x2 with 2x2 window)
  %sdest = arith.constant dense<0.0> : tensor<5x2xf32>
  %sidx = nv_tensor_ir.constant dense<[[-1], [1], [4]]> : tensor<3x1xsi32>
  %supd = arith.constant dense<[[[9.0, 9.0], [9.0, 9.0]],
                                [[1.0, 2.0], [3.0, 4.0]],
                                [[8.0, 8.0], [8.0, 8.0]]]> : tensor<3x2x2xf32>
  %sr = nv_tensor_ir.scatter %sdest[%sidx], %supd dims = [0] combiner = replace mode = skip
      : tensor<5x2xf32>, tensor<3x1xsi32>, tensor<3x2x2xf32> -> tensor<5x2xf32>
  %esr = arith.constant dense<[0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0]> : tensor<10xf32>
  %sr_flat = tensor.collapse_shape %sr [[0, 1]] : tensor<5x2xf32> into tensor<10xf32>
  %sr_d = tensor.cast %sr_flat : tensor<10xf32> to tensor<?xf32>
  %esr_d = tensor.cast %esr : tensor<10xf32> to tensor<?xf32>
  func.call @check_f32(%sr_d, %esr_d) : (tensor<?xf32>, tensor<?xf32>) -> ()

  // 7. scatter add + clamp with overlapping windows and ui64 UINT64_MAX
  %adest = arith.constant dense<10.0> : tensor<4xf32>
  %aidx = nv_tensor_ir.constant dense<[[0], [1], [18446744073709551615]]> : tensor<3x1xui64>
  %aupd = arith.constant dense<[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]> : tensor<3x2xf32>
  %ar = nv_tensor_ir.scatter %adest[%aidx], %aupd dims = [0] combiner = add mode = clamp
      : tensor<4xf32>, tensor<3x1xui64>, tensor<3x2xf32> -> tensor<4xf32>
  %ear = arith.constant dense<[11.0, 15.0, 19.0, 16.0]> : tensor<4xf32>
  %ar_d = tensor.cast %ar : tensor<4xf32> to tensor<?xf32>
  %ear_d = tensor.cast %ear : tensor<4xf32> to tensor<?xf32>
  func.call @check_f32(%ar_d, %ear_d) : (tensor<?xf32>, tensor<?xf32>) -> ()

  // 8. scatter multi-destination custom argmax
  %cvals = arith.constant dense<-1.0> : tensor<4xf32>
  %cids = nv_tensor_ir.constant dense<-1> : tensor<4xsi32>
  %cidx = nv_tensor_ir.constant dense<[[1], [1], [3], [1]]> : tensor<4x1xsi32>
  %cnv = arith.constant dense<[[2.0], [7.0], [4.0], [5.0]]> : tensor<4x1xf32>
  %cni = nv_tensor_ir.constant dense<[[10], [20], [30], [40]]> : tensor<4x1xsi32>
  %mv, %mi = nv_tensor_ir.scatter (%cvals, %cids)[%cidx], (%cnv, %cni) dims = [0] combiner = custom
      (%v: f32, %i: i32, %uv: f32, %ui: i32) {
        %gt = arith.cmpf ogt, %uv, %v : f32
        %nv_ = arith.select %gt, %uv, %v : f32
        %ni_ = arith.select %gt, %ui, %i : i32
        nv_tensor_ir.yield %nv_, %ni_ : f32, i32
      } : (tensor<4xf32>, tensor<4xsi32>), tensor<4x1xsi32>,
          (tensor<4x1xf32>, tensor<4x1xsi32>) -> (tensor<4xf32>, tensor<4xsi32>)
  %mi_f = nv_tensor_ir.convert %mi : tensor<4xsi32> -> tensor<4xf64>
  %emv = arith.constant dense<[-1.0, 7.0, -1.0, 4.0]> : tensor<4xf32>
  %emi = arith.constant dense<[-1.0, 20.0, -1.0, 30.0]> : tensor<4xf64>
  %mv_d = tensor.cast %mv : tensor<4xf32> to tensor<?xf32>
  %emv_d = tensor.cast %emv : tensor<4xf32> to tensor<?xf32>
  func.call @check_f32(%mv_d, %emv_d) : (tensor<?xf32>, tensor<?xf32>) -> ()
  %mi_d = tensor.cast %mi_f : tensor<4xf64> to tensor<?xf64>
  %emi_d = tensor.cast %emi : tensor<4xf64> to tensor<?xf64>
  func.call @check_f64(%mi_d, %emi_d) : (tensor<?xf64>, tensor<?xf64>) -> ()

  // 9. scatter min/max NaN propagation
  %ndest = arith.constant dense<[1.0, 2.0]> : tensor<2xf32>
  %nidx = nv_tensor_ir.constant dense<[[0]]> : tensor<1x1xsi32>
  %nupd = arith.constant dense<[[0x7FC00000]]> : tensor<1x1xf32>
  %nlo = nv_tensor_ir.scatter %ndest[%nidx], %nupd dims = [0] combiner = min mode = unchecked
      : tensor<2xf32>, tensor<1x1xsi32>, tensor<1x1xf32> -> tensor<2xf32>
  %nhi = nv_tensor_ir.scatter %ndest[%nidx], %nupd dims = [0] combiner = max mode = unchecked
      : tensor<2xf32>, tensor<1x1xsi32>, tensor<1x1xf32> -> tensor<2xf32>
  %nlo0 = tensor.extract %nlo[%c0] : tensor<2xf32>
  %nhi0 = tensor.extract %nhi[%c0] : tensor<2xf32>
  %lo_nan = arith.cmpf uno, %nlo0, %nlo0 : f32
  %hi_nan = arith.cmpf uno, %nhi0, %nhi0 : f32
  cf.assert %lo_nan, "scatter min must propagate NaN"
  cf.assert %hi_nan, "scatter max must propagate NaN"

  // 10. matmul input_precision = tf32 (round-to-nearest-even to 10 mantissa bits)
  %tf_a = arith.constant dense<[[0x3F801000], [0x3F803000], [0x3F801001]]> : tensor<3x1xf32>
  %tf_b = arith.constant dense<[[1.0]]> : tensor<1x1xf32>
  %tf_r = nv_tensor_ir.matmul(%tf_a, %tf_b) input_precision = <tf32>
      : (tensor<3x1xf32>, tensor<1x1xf32>) -> tensor<3x1xf32>
  %ieee_r = nv_tensor_ir.matmul(%tf_a, %tf_b) input_precision = <ieee>
      : (tensor<3x1xf32>, tensor<1x1xf32>) -> tensor<3x1xf32>
  %etf = arith.constant dense<[0x3F800000, 0x3F804000, 0x3F802000]> : tensor<3xf32>
  %eieee = arith.constant dense<[0x3F801000, 0x3F803000, 0x3F801001]> : tensor<3xf32>
  %tf_flat = tensor.collapse_shape %tf_r [[0, 1]] : tensor<3x1xf32> into tensor<3xf32>
  %tf_d = tensor.cast %tf_flat : tensor<3xf32> to tensor<?xf32>
  %etf_d = tensor.cast %etf : tensor<3xf32> to tensor<?xf32>
  func.call @check_f32(%tf_d, %etf_d) : (tensor<?xf32>, tensor<?xf32>) -> ()
  %ie_flat = tensor.collapse_shape %ieee_r [[0, 1]] : tensor<3x1xf32> into tensor<3xf32>
  %ie_d = tensor.cast %ie_flat : tensor<3xf32> to tensor<?xf32>
  %eieee_d = tensor.cast %eieee : tensor<3xf32> to tensor<?xf32>
  func.call @check_f32(%ie_d, %eieee_d) : (tensor<?xf32>, tensor<?xf32>) -> ()

  // 11. gather unchecked with ui8 index 150 (> 127, verifies zero-extension)
  %iota200 = nv_tensor_ir.iota dimension = 0 : tensor<200xf32>
  %u8_idx = nv_tensor_ir.constant dense<[[150]]> : tensor<1x1xui8>
  %gu8 = nv_tensor_ir.gather %iota200[%u8_idx] dims = [0] mode = unchecked
      : tensor<200xf32>, tensor<1x1xui8> -> tensor<1x1xf32>
  %egu8 = arith.constant dense<[150.0]> : tensor<1xf32>
  %gu8_flat = tensor.collapse_shape %gu8 [[0, 1]] : tensor<1x1xf32> into tensor<1xf32>
  %gu8_d = tensor.cast %gu8_flat : tensor<1xf32> to tensor<?xf32>
  %egu8_d = tensor.cast %egu8 : tensor<1xf32> to tensor<?xf32>
  func.call @check_f32(%gu8_d, %egu8_d) : (tensor<?xf32>, tensor<?xf32>) -> ()

  // 12. batched dynamic scatter add + skip
  %bdest = arith.constant dense<[[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]]> : tensor<2x3xf32>
  %bsidx = nv_tensor_ir.constant dense<[[[1], [-1]], [[2], [2]]]> : tensor<2x2x1xsi32>
  %bsupd = arith.constant dense<[[[5.0], [99.0]], [[7.0], [8.0]]]> : tensor<2x2x1xf32>
  %bdest_d = nv_tensor_ir.shape_cast %bdest : tensor<2x3xf32> -> tensor<?x?xf32>
  %bsidx_d = nv_tensor_ir.shape_cast %bsidx : tensor<2x2x1xsi32> -> tensor<?x?x1xsi32>
  %bsupd_d = nv_tensor_ir.shape_cast %bsupd : tensor<2x2x1xf32> -> tensor<?x?x1xf32>
  %bsr = nv_tensor_ir.scatter %bdest_d[%bsidx_d], %bsupd_d dims = [1] batch_dims = 1 combiner = add mode = skip
      : tensor<?x?xf32>, tensor<?x?x1xsi32>, tensor<?x?x1xf32> -> tensor<?x?xf32>
  %ebsr = arith.constant dense<[1.0, 7.0, 3.0, 10.0, 20.0, 45.0]> : tensor<6xf32>
  %bsr_d = tensor.collapse_shape %bsr [[0, 1]] : tensor<?x?xf32> into tensor<?xf32>
  %ebsr_d = tensor.cast %ebsr : tensor<6xf32> to tensor<?xf32>
  func.call @check_f32(%bsr_d, %ebsr_d) : (tensor<?xf32>, tensor<?xf32>) -> ()
  return
}
