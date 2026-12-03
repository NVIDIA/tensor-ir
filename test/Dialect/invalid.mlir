// RUN: tensor_ir-opt %s --verify-diagnostics --split-input-file


nv_tensor_ir.graph @unsupportedTensorEncoding() {
  // expected-error@below{{must be TensorIR-compatible ranked tensor}}
  %result = iota dimension = 0 : tensor<4xf32, "unsupported">
  results
}

// -----

// expected-error@below{{expects argument #0 to be a TensorIR ranked tensor, but got 'tensor<10xi32>'}}
nv_tensor_ir.graph @someGraph(%arg0: tensor<10xi32>) {
  results
}

// -----
// expected-error@below{{expects argument #0 to be a TensorIR ranked tensor, but got 'tensor<10xsi9>'}}
nv_tensor_ir.graph @someGraph(%arg0: tensor<10xsi9>) {
  results
}

// -----
// expected-error@below{{expects argument #0 to be a TensorIR ranked tensor, but got 'tensor<10xui12>'}}
nv_tensor_ir.graph @someGraph(%arg0: tensor<10xui12>) {
  results
}

// -----
// expected-error@below{{expected non-function type}}
nv_tensor_ir.graph @someGraph(%arg0: tensor<(2,2)x4xf32>) {
  results
}

// -----
nv_tensor_ir.graph @binarySelectTestGraph(
  // expected-note@below{{prior use here}}
  %select: tensor<10xf32>,
  %lhs: tensor<10xf32>,
  %rhs: tensor<10xf32>
) -> tensor<10xf32> {

  // expected-error@below{{use of value '%select' expects different type than prior uses: 'tensor<10xi1>' vs 'tensor<10xf32>'}}
  %cmp1 = binary_select %select, %lhs, %rhs : tensor<10xf32>

  results %cmp1: tensor<10xf32>
}

// -----
nv_tensor_ir.graph @binaryOpTestGraph(
  // expected-note@below{{prior use here}}
  %lhs: tensor<10xf32>,
  %rhs: tensor<10xf32>
) -> tensor<10xf16> {
  // expected-error @below {{use of value '%lhs' expects different type than prior uses: 'tensor<10xf16>' vs 'tensor<10xf32>'}}
  %res = add %lhs, %rhs : tensor<10xf16>
  results %res: tensor<10xf16>
}

// -----
// A bare scalar argument must be splatted to a tensor before reaching a
// pointwise op; it is not implicitly broadcast.
nv_tensor_ir.graph @scalarArgNeedsSplatGraph(
  %lhs: tensor<10xf32>,
  // expected-note@below{{prior use here}}
  %rhs: f32
) -> tensor<10xf32> {
  // expected-error @below {{use of value '%rhs' expects different type than prior uses: 'tensor<10xf32>' vs 'f32'}}
  %res = add %lhs, %rhs : tensor<10xf32>
  results %res: tensor<10xf32>
}

// -----
nv_tensor_ir.graph @broadcastTestGraph1(
  // expected-note@below{{prior use here}}
  %lhs: tensor<1x?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, 1]>},
  %rhs: tensor<3x?x?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, ?, 1]>}
) -> (tensor<?x?x?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, ?, 1]>}) {
  // expected-error @below {{use of value '%lhs' expects different type than prior uses: 'tensor<?x?x?xf32>' vs 'tensor<1x?xf32>'}}
  %res = add %lhs, %rhs : tensor<?x?x?xf32>
  results %res: tensor<?x?x?xf32>
}

// -----
nv_tensor_ir.graph @broadcastTestGraph2(
  %lhs: tensor<2x?x?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, ?, 1]>},
  // expected-note@below{{prior use here}}
  %rhs: tensor<3x?x?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, ?, 1]>}
) -> (tensor<?x?x?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, ?, 1]>}) {
  // expected-error @below {{use of value '%rhs' expects different type than prior uses: 'tensor<2x?x?xf32>' vs 'tensor<3x?x?xf32>'}}
  %res = add %lhs, %rhs : tensor<2x?x?xf32>
  results %res: tensor<?x?x?xf32>
}

// -----
// expected-error @below {{'nv_tensor_ir.graph' op expects the # of ResultTypes should match the # of return value type, but got 1 and 0}}
nv_tensor_ir.graph @graphOpVerifyGraph(
  %lhs: tensor<?x?x?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, ?, 1]>},
  %rhs: tensor<?x?x?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, ?, 1]>}
) -> (tensor<?x?x?xf16> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, ?, 1]>}) {
  %res = add %lhs, %rhs : tensor<?x?x?xf32>
  results
}

// -----
// expected-error @below {{'nv_tensor_ir.graph' op expects ResultTypes[0] should match return value type, but got 'tensor<?x?x?xf16>' and 'tensor<?x?x?xf32>'}}
nv_tensor_ir.graph @graphOpVerifyGraph(
  %lhs: tensor<?x?x?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, ?, 1]>},
  %rhs: tensor<?x?x?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, ?, 1]>}
) -> (tensor<?x?x?xf16> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, ?, 1]>}) {
  %res = add %lhs, %rhs : tensor<?x?x?xf32>
  results %res: tensor<?x?x?xf32>
}

// -----
nv_tensor_ir.graph @graphOpVerifyGraph(
// expected-error @below {{duplicate key 'nv_tensor_ir.mem_layout' in dictionary attribute}}
  %lhs: tensor<?x?x?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<alignment = 1>, nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<alignment = 4>},
  %rhs: tensor<?x?x?xf32>
) -> tensor<?x?x?xf32> {
  %res = add %lhs, %rhs : (tensor<?x?x?xf32>, tensor<?x?x?xf32>) -> tensor<?x?x?xf32>
  results %res: tensor<?x?x?xf32>
}

// -----
// expected-error@below{{expects iter_space_map attribute to be applied to tensor type, but got 'f32'}}
nv_tensor_ir.graph @graphOpVerifyIterSpaceMapOnNonTensor(%arg0: f32 {nv_tensor_ir.iter_space_map = affine_map<(d0) -> (d0)>}) {
  results
}

// -----
// expected-error @below {{'nv_tensor_ir.graph' op expects iter_space_map is `AffineMapAttr`, but got "not_an_affine_map"}}
nv_tensor_ir.graph @graphOpVerifyIterSpaceMapNotAffineMap(
  %arg0: tensor<1x4xf32> {nv_tensor_ir.iter_space_map = "not_an_affine_map"}
) {
  results
}

// -----
// expected-error @below {{'nv_tensor_ir.graph' op does not support TensorIR signature attribute `nv_tensor_ir.alignment`}}
nv_tensor_ir.graph @graphOpVerifyGraph(
  %lhs: tensor<?x?x?xf32> {nv_tensor_ir.alignment = 16},
  %rhs: tensor<?x?x?xf32>
) -> tensor<?x?x?xf32> {
  %res = add %lhs, %rhs : tensor<?x?x?xf32>
  results %res: tensor<?x?x?xf32>
}

// -----
// expected-error@below{{expects alignment >= 1, but got -1}}
nv_tensor_ir.graph @graphOpVerifyGraphAlign(%arg0: tensor<1x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<alignment = -1>}) {
  results
}

// -----
// expected-error@below{{expects mem_layout attribute to be applied to tensor type, but got 'f32'}}
nv_tensor_ir.graph @graphOpVerifyGraphAlign(%arg0: f32 {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<alignment = 4>}) {
  results
}

// -----
// expected-error@below{{expects mem_layout strides to be valid for corresponding shape 'tensor<1x4xf32>', but got #nv_tensor_ir.mem_layout<strides = [0, 1, 1], alignment = 16>}}
nv_tensor_ir.graph @graphOpVerifyGraphStride(%arg0: tensor<1x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [0, 1, 1], alignment = 16>}) {
  results
}

// -----
// expected-error @below {{expects mem_layout is `#nv_tensor_ir.mem_layout`, but got "(?,?,1)"}}
nv_tensor_ir.graph @graphOpVerifyGraphStrideString(
  %lhs: tensor<?x?x?xf32> {nv_tensor_ir.mem_layout = "(?,?,1)"},
  %rhs: tensor<?x?x?xf32>
) -> tensor<?x?x?xf32> {
  %res = add %lhs, %rhs : tensor<?x?x?xf32>
  results %res: tensor<?x?x?xf32>
}

// -----
// expected-error @below {{expects mem_layout strides to be valid for corresponding shape 'tensor<?x0x?xf32>', but got #nv_tensor_ir.mem_layout<strides = [?, ?, 1]>}}
nv_tensor_ir.graph @graphOpVerifyGraphStrideZeroExtent(
  %arg0: tensor<?x0x?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, ?, 1]>}
) {
  results
}

// -----
// expected-error @below {{stride=0 is not allowed in graph input mem_layout}}
nv_tensor_ir.graph @graphOpVerifyStrideZeroRejected(
  %lhs: tensor<?x?x?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [0, ?, 1]>},
  %rhs: tensor<?x?x?xf32>
) -> tensor<?x?x?xf32> {
  %res = add %lhs, %rhs : tensor<?x?x?xf32>
  results %res: tensor<?x?x?xf32>
}

// -----
// expected-error @below {{expects mem_layout on a memref to carry no strides, but got #nv_tensor_ir.mem_layout<strides = [4, 1], alignment = 16>}}
func.func @memrefMemLayoutStrides(%arg0: memref<4x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [4, 1], alignment = 16>}) {
  return
}

// -----
// Broadcast verifier: no-op broadcast (no dim changes from 1 to non-1).
nv_tensor_ir.graph @broadcastNoOp(
  %in: tensor<?x?x?xf16>, %d0: index, %d1: index, %d2: index
) -> (tensor<?x?x?xf16>){
  // expected-error @below {{no-op broadcast is not allowed}}
  %bc = broadcast %in dynamic_dims(%d0, %d1, %d2) : tensor<?x?x?xf16> -> tensor<?x?x?xf16>
  results %bc: tensor<?x?x?xf16>
}

// -----
nv_tensor_ir.graph @ConvertOp(
  %input: tensor<16x1x64xf32>
) -> (tensor<16x2x64xf64>){
  // expected-error @below {{all of {input, output} have same shape}}
  %1 = convert %input : tensor<16x1x64xf32> -> tensor<16x2x64xf64>
  results %1 : tensor<16x2x64xf64>
}

// -----
nv_tensor_ir.graph @ConvertOp(
  %input: tensor<16x1x64xf32>
) -> (tensor<16x64xf64>){
  // expected-error @below {{all of {input, output} have same shape}}
  %1 = convert %input : tensor<16x1x64xf32> -> tensor<16x64xf64>
  results %1 : tensor<16x64xf64>
}

// -----
nv_tensor_ir.graph @ConvertOp(
  %input: tensor<?x?x?xf32>
) -> (tensor<?x?xf64>){
  // expected-error @below {{all of {input, output} have same shape}}
  %1 = convert %input : tensor<?x?x?xf32> -> tensor<?x?xf64>
  results %1 : tensor<?x?xf64>
}

// -----
nv_tensor_ir.graph @ConvertOp(
  %input: tensor<?x32xf32>
) -> (tensor<64x32xf16>){
  // expected-error @below {{'nv_tensor_ir.convert' op failed to verify that all of {input, output} have same shape}}
  %1 = convert %input : tensor<?x32xf32> -> tensor<64x32xf16>
  results %1 : tensor<64x32xf16>
}

// -----
nv_tensor_ir.graph @cmpTestGraph(
  %lhs: tensor<10xf32>,
  %rhs: tensor<10xf32>
) -> tensor<10xi1> {
  // expected-error @below {{'nv_tensor_ir.cmp' op float tensor operands require a float comparator (oeq, one, ogt, etc.)}}
  %res = cmp %lhs "neq" %rhs : tensor<10xf32>
  results %res: tensor<10xi1>
}

// -----
nv_tensor_ir.graph @cmpTestGraph(
  %lhs: tensor<10xui32>,
  %rhs: tensor<10xui32>
) -> tensor<10xi1> {
  // expected-error @below {{'nv_tensor_ir.cmp' op integer tensor operands require an integer comparator (eq, neq, gt, ge, lt, le)}}
  %res = cmp %lhs "one" %rhs : tensor<10xui32>
  results %res: tensor<10xi1>
}


// -----
nv_tensor_ir.graph @powOp(
  %lhs: tensor<?x?x?xsi32>,
  %rhs: tensor<?x?x?xf32>
) -> tensor<?x?x?xf32> {
  // expected-error @below {{'nv_tensor_ir.pow' op failed to verify that all of {lhs, output} have same type}}
  %res = pow %lhs, %rhs : (tensor<?x?x?xsi32>, tensor<?x?x?xf32>) -> tensor<?x?x?xf32>
  results %res: tensor<?x?x?xf32>
}

// -----
nv_tensor_ir.graph @powOp(
  %lhs: tensor<?x?x?xsi32>,
  %rhs: tensor<?x?x?xf32>
) -> tensor<?x?x?xsi32> {
  // expected-error @below {{'nv_tensor_ir.pow' op requires either both operands to have the same element type or base operand to have floating-point element type and exponent operand to have integer element type, but got base: 'si32', exponent: 'f32'}}
  %res = pow %lhs, %rhs : (tensor<?x?x?xsi32>, tensor<?x?x?xf32>) -> tensor<?x?x?xsi32>
  results %res: tensor<?x?x?xsi32>
}


// -----
nv_tensor_ir.graph @operandShapesMustMatch(
  %lhs: tensor<8x32xf32>,
  %rhs: tensor<8x16xsi32>
) -> (tensor<8x32xf32>) {
  // expected-error@below {{failed to verify that all of {lhs, rhs} have same shape}}
  %result = pow %lhs, %rhs
      : (tensor<8x32xf32>, tensor<8x16xsi32>) -> tensor<8x32xf32>
  results %result : tensor<8x32xf32>
}
// -----
nv_tensor_ir.graph @broadcastOpVerifySameDataTypes(
  %input: tensor<16x1x32xf32>
) -> (tensor<16x5x64xf64>){
  // expected-error @below {{requires input and output element types to match}}
  %1 = broadcast %input : tensor<16x1x32xf32> -> tensor<16x5x64xf64>
  results %1 : tensor<16x5x64xf64>
}

// -----
nv_tensor_ir.graph @broadcastOpVerifyBroadcastableShapes(
  %input: tensor<16x?x1xf32>
) -> (tensor<16x1x64xf32>){
  // expected-error @below {{broadcast dim 1 must change from a literal 1 in the input to ?/>1 in the output}}
  %1 = broadcast %input : tensor<16x?x1xf32> -> tensor<16x1x64xf32>
  results %1 : tensor<16x1x64xf32>
}

// -----
nv_tensor_ir.graph @broadcastOpVerifyRank(
  %input: tensor<1x64xf32>
) -> tensor<16x1x64xf32> {
  // expected-error @below {{requires input and output ranks to match}}
  %1 = broadcast %input : tensor<1x64xf32> -> tensor<16x1x64xf32>
  results %1 : tensor<16x1x64xf32>
}

// -----
nv_tensor_ir.graph @negOpRejectsBoolean(
  %input: tensor<4xi1>
) -> tensor<4xi1> {
  // expected-error @below {{requires a floating point type}}
  %1 = "nv_tensor_ir.neg"(%input) : (tensor<4xi1>) -> tensor<4xi1>
  results %1 : tensor<4xi1>
}

// -----
nv_tensor_ir.graph @bitwiseOpRejectsFloat(
  %lhs: tensor<4xf32>,
  %rhs: tensor<4xf32>
) -> tensor<4xf32> {
  // expected-error @below {{operand #0 must be TensorIR-compatible ranked tensor of 1-bit signless integer or integer values}}
  %result = "nv_tensor_ir.and"(%lhs, %rhs) :
      (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  results %result : tensor<4xf32>
}

// -----
nv_tensor_ir.graph @shiftOpRejectsMismatchedTypes(
  %lhs: tensor<4xsi32>,
  %rhs: tensor<4xsi64>
) -> tensor<4xsi32> {
  // expected-error @below {{requires the same type for all operands and results}}
  %result = "nv_tensor_ir.shift_left"(%lhs, %rhs) :
      (tensor<4xsi32>, tensor<4xsi64>) -> tensor<4xsi32>
  results %result : tensor<4xsi32>
}

// -----
nv_tensor_ir.graph @mulHighRejectsSignedInteger(
  %lhs: tensor<4xsi32>,
  %rhs: tensor<4xsi32>
) -> tensor<4xsi32> {
  // expected-error @below {{operand #0 must be TensorIR-compatible ranked tensor of 1-bit signless integer or unsigned integer values}}
  %result = "nv_tensor_ir.mul_high"(%lhs, %rhs) :
      (tensor<4xsi32>, tensor<4xsi32>) -> tensor<4xsi32>
  results %result : tensor<4xsi32>
}

// -----
nv_tensor_ir.graph @mulHighRejectsFloat(
  %lhs: tensor<4xf32>,
  %rhs: tensor<4xf32>
) -> tensor<4xf32> {
  // expected-error @below {{operand #0 must be TensorIR-compatible ranked tensor of 1-bit signless integer or unsigned integer values}}
  %result = "nv_tensor_ir.mul_high"(%lhs, %rhs) :
      (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  results %result : tensor<4xf32>
}

// -----
nv_tensor_ir.graph @fmaRejectsInteger(
  %lhs: tensor<4xsi32>,
  %rhs: tensor<4xsi32>,
  %acc: tensor<4xsi32>
) -> tensor<4xsi32> {
  // expected-error @below {{operand #0 must be TensorIR-compatible ranked tensor of 16-bit float or bfloat16 type or 32-bit float or 64-bit float values}}
  %result = "nv_tensor_ir.fma"(%lhs, %rhs, %acc) :
      (tensor<4xsi32>, tensor<4xsi32>, tensor<4xsi32>) -> tensor<4xsi32>
  results %result : tensor<4xsi32>
}

// -----
nv_tensor_ir.graph @fmaRejectsMismatchedTypes(
  %lhs: tensor<4xf32>,
  %rhs: tensor<4xf16>,
  %acc: tensor<4xf32>
) -> tensor<4xf32> {
  // expected-error @below {{requires the same type for all operands and results}}
  %result = "nv_tensor_ir.fma"(%lhs, %rhs, %acc) :
      (tensor<4xf32>, tensor<4xf16>, tensor<4xf32>) -> tensor<4xf32>
  results %result : tensor<4xf32>
}

// -----
nv_tensor_ir.graph @fmaRejectsFtzForF16(
  %lhs: tensor<4xf16>,
  %rhs: tensor<4xf16>,
  %acc: tensor<4xf16>
) -> tensor<4xf16> {
  // expected-error @below {{ftz is only supported for f32 tensors}}
  %result = fma %lhs, %rhs, %acc <ftz> : tensor<4xf16>
  results %result : tensor<4xf16>
}

// -----
nv_tensor_ir.graph @expTwoRejectsInteger(
  %input: tensor<4xsi32>
) -> tensor<4xsi32> {
  // expected-error @below {{operand #0 must be TensorIR-compatible ranked tensor of 16-bit float or bfloat16 type or 32-bit float or 64-bit float values}}
  %result = exp2 %input : tensor<4xsi32>
  results %result : tensor<4xsi32>
}

// -----
nv_tensor_ir.graph @expTwoRejectsFtzForF16(
  %input: tensor<4xf16>
) -> tensor<4xf16> {
  // expected-error @below {{ftz is only supported for f32 tensors}}
  %result = exp2 %input <ftz> : tensor<4xf16>
  results %result : tensor<4xf16>
}

// -----
nv_tensor_ir.graph @log2RejectsInteger(
  %input: tensor<4xsi32>
) -> tensor<4xsi32> {
  // expected-error @below {{operand #0 must be TensorIR-compatible ranked tensor of 16-bit float or bfloat16 type or 32-bit float or 64-bit float values}}
  %result = log2 %input : tensor<4xsi32>
  results %result : tensor<4xsi32>
}

// -----
nv_tensor_ir.graph @coshRejectsInteger(
  %input: tensor<4xsi32>
) -> tensor<4xsi32> {
  // expected-error @below {{operand #0 must be TensorIR-compatible ranked tensor of 16-bit float or bfloat16 type or 32-bit float or 64-bit float values}}
  %result = cosh %input : tensor<4xsi32>
  results %result : tensor<4xsi32>
}

// -----
nv_tensor_ir.graph @sinhRejectsInteger(
  %input: tensor<4xsi32>
) -> tensor<4xsi32> {
  // expected-error @below {{operand #0 must be TensorIR-compatible ranked tensor of 16-bit float or bfloat16 type or 32-bit float or 64-bit float values}}
  %result = sinh %input : tensor<4xsi32>
  results %result : tensor<4xsi32>
}

// -----

nv_tensor_ir.graph @fma_rejects_fp8(%x: tensor<4xf8E4M3FN>) -> tensor<4xf8E4M3FN> {
  // expected-error @below {{operand #0 must be TensorIR-compatible ranked tensor of}}
  %r = fma %x, %x, %x : tensor<4xf8E4M3FN>
  results %r : tensor<4xf8E4M3FN>
}

// -----

nv_tensor_ir.graph @exp2_rejects_fp8(%x: tensor<4xf8E4M3FN>) -> tensor<4xf8E4M3FN> {
  // expected-error @below {{operand #0 must be TensorIR-compatible ranked tensor of}}
  %r = exp2 %x : tensor<4xf8E4M3FN>
  results %r : tensor<4xf8E4M3FN>
}

// -----

nv_tensor_ir.graph @log2_rejects_fp8(%x: tensor<4xf8E4M3FN>) -> tensor<4xf8E4M3FN> {
  // expected-error @below {{operand #0 must be TensorIR-compatible ranked tensor of}}
  %r = log2 %x : tensor<4xf8E4M3FN>
  results %r : tensor<4xf8E4M3FN>
}

// -----

nv_tensor_ir.graph @sinh_rejects_fp8(%x: tensor<4xf8E4M3FN>) -> tensor<4xf8E4M3FN> {
  // expected-error @below {{operand #0 must be TensorIR-compatible ranked tensor of}}
  %r = sinh %x : tensor<4xf8E4M3FN>
  results %r : tensor<4xf8E4M3FN>
}

// -----

nv_tensor_ir.graph @cosh_rejects_fp8(%x: tensor<4xf8E4M3FN>) -> tensor<4xf8E4M3FN> {
  // expected-error @below {{operand #0 must be TensorIR-compatible ranked tensor of}}
  %r = cosh %x : tensor<4xf8E4M3FN>
  results %r : tensor<4xf8E4M3FN>
}

// -----

nv_tensor_ir.graph @xor_rejects_float(%x: tensor<4xf32>) -> tensor<4xf32> {
  // expected-error @below {{operand #0 must be TensorIR-compatible ranked tensor of 1-bit signless integer or integer values}}
  %r = xor %x, %x : tensor<4xf32>
  results %r : tensor<4xf32>
}

// -----

nv_tensor_ir.graph @not_rejects_float(%x: tensor<4xf32>) -> tensor<4xf32> {
  // expected-error @below {{operand #0 must be TensorIR-compatible ranked tensor of 1-bit signless integer or integer values}}
  %r = not %x : tensor<4xf32>
  results %r : tensor<4xf32>
}

// -----

nv_tensor_ir.graph @shift_left_rejects_float(%x: tensor<4xf32>) -> tensor<4xf32> {
  // expected-error @below {{operand #0 must be TensorIR-compatible ranked tensor of 1-bit signless integer or integer values}}
  %r = shift_left %x, %x : tensor<4xf32>
  results %r : tensor<4xf32>
}

// -----

nv_tensor_ir.graph @shift_right_rejects_float(%x: tensor<4xf32>) -> tensor<4xf32> {
  // expected-error @below {{operand #0 must be TensorIR-compatible ranked tensor of 1-bit signless integer or integer values}}
  %r = shift_right %x, %x : tensor<4xf32>
  results %r : tensor<4xf32>
}

// -----
nv_tensor_ir.graph @reshapeOpVerifyElementType(
  %input: tensor<2x3xf32>
) -> (tensor<6x1xf64>) {
  // expected-error @below {{failed to verify that all of {input, output} have same element type}}
  %reshaped = reshape %input : tensor<2x3xf32> -> tensor<6x1xf64>
  results %reshaped : tensor<6x1xf64>
}

// -----
nv_tensor_ir.graph @reshapeOpVerifyElementCount(
  %input: tensor<2x3xf32>
) -> (tensor<7x1xf32>) {
  // expected-error @below {{'nv_tensor_ir.reshape' op requires input and output to have the same number of elements, but got 6 elements in input and 7 elements in output}}
  %reshaped = reshape %input : tensor<2x3xf32> -> tensor<7x1xf32>
  results %reshaped : tensor<7x1xf32>
}

// -----
nv_tensor_ir.graph @reshapeOpVerifyElementCount3D(
  %input: tensor<4x3x2xf32>
) -> (tensor<1x22xf32>) {
  // expected-error @below {{'nv_tensor_ir.reshape' op requires input and output to have the same number of elements, but got 24 elements in input and 22 elements in output}}
  %reshaped = reshape %input : tensor<4x3x2xf32> -> tensor<1x22xf32>
  results %reshaped : tensor<1x22xf32>
}
// -----
nv_tensor_ir.graph @constantOp(
  %in: tensor<?x?x?xf32>
) -> tensor<?x?x?xf32> {
  // expected-error @below {{elements literal type must have static shape}}
  %c1 = nv_tensor_ir.constant dense<1.0> : tensor<?x?x?xf32>
  %c2 = nv_tensor_ir.add %c1, %in : (tensor<?x?x?xf32>, tensor<?x?x?xf32>) -> tensor<?x?x?xf32>
  results %c2: tensor<?x?x?xf32>
}


// -----
nv_tensor_ir.graph @transposeOpVerifyElementType(
  %input: tensor<2x3xf32>
) -> (tensor<3x2xf64>) {
  // expected-error @below {{'nv_tensor_ir.transpose' op requires the same element type for all operands and results}}
  %transposed = transpose %input permutation = [1, 0] : tensor<2x3xf32> -> tensor<3x2xf64>
  results %transposed : tensor<3x2xf64>
}

// -----
nv_tensor_ir.graph @transposeOpVerifyRankMismatch(
  %input: tensor<2x3xf32>
) -> (tensor<3x2x1xf32>) {
  // expected-error @below {{'nv_tensor_ir.transpose' op failed to verify that all of {input, output} have same rank}}
  %transposed = transpose %input permutation = [1, 0] : tensor<2x3xf32> -> tensor<3x2x1xf32>
  results %transposed : tensor<3x2x1xf32>
}

// -----
nv_tensor_ir.graph @transposeOpVerifyPermutationSize(
  %input: tensor<2x3x4xf32>
) -> (tensor<4x2x3xf32>) {
  // expected-error @below {{'nv_tensor_ir.transpose' op requires permutation array size to match tensor rank, but got permutation size 2 and tensor rank 3}}
  %transposed = transpose %input permutation = [2, 0] : tensor<2x3x4xf32> -> tensor<4x2x3xf32>
  results %transposed : tensor<4x2x3xf32>
}

// -----
nv_tensor_ir.graph @transposeOpVerifyInvalidIndex(
  %input: tensor<2x3xf32>
) -> (tensor<3x2xf32>) {
  // expected-error @below {{'nv_tensor_ir.transpose' op permutation contains invalid dimension index 2, expected value in range [0, 1]}}
  %transposed = transpose %input permutation = [1, 2] : tensor<2x3xf32> -> tensor<3x2xf32>
  results %transposed : tensor<3x2xf32>
}

// -----
nv_tensor_ir.graph @transposeOpVerifyNegativeIndex(
  %input: tensor<2x3xf32>
) -> (tensor<3x2xf32>) {
  // expected-error @below {{'nv_tensor_ir.transpose' op permutation contains invalid dimension index -1, expected value in range [0, 1]}}
  %transposed = transpose %input permutation = [1, -1] : tensor<2x3xf32> -> tensor<3x2xf32>
  results %transposed : tensor<3x2xf32>
}

// -----
nv_tensor_ir.graph @transposeOpVerifyDuplicateIndex(
  %input: tensor<2x3x4xf32>
) -> (tensor<3x2x3xf32>) {
  // expected-error @below {{'nv_tensor_ir.transpose' op permutation contains duplicate dimension index 1}}
  %transposed = transpose %input permutation = [1, 0, 1] : tensor<2x3x4xf32> -> tensor<3x2x3xf32>
  results %transposed : tensor<3x2x3xf32>
}

// -----
nv_tensor_ir.graph @transposeOpVerifyShapeMismatch(
  %input: tensor<2x3xf32>
) -> (tensor<2x3xf32>) {
  // expected-error @below {{'nv_tensor_ir.transpose' op output dimension 0 (size 2) does not match permuted input dimension 1 (size 3)}}
  %transposed = transpose %input permutation = [1, 0] : tensor<2x3xf32> -> tensor<2x3xf32>
  results %transposed : tensor<2x3xf32>
}

// -----
// Invalid slice: mismatched computed size vs output shape
nv_tensor_ir.graph @sliceInvalidSize(
  %input: tensor<4x6xf32>
) -> (tensor<2x4xf32>) {
  // expected-error @below {{'nv_tensor_ir.slice' op output dimension 1 (size 4) does not match computed slice size 3}}
  %s = slice %input starts = [1, 2] limits = [3, 5] strides = [1, 1]
       : tensor<4x6xf32> -> tensor<2x4xf32>
  results %s : tensor<2x4xf32>
}

// -----
// Invalid slice: out of bounds
nv_tensor_ir.graph @sliceOutOfBounds(
  %input: tensor<4x6xf32>
) -> (tensor<2x3xf32>) {
  // expected-error @below {{'nv_tensor_ir.slice' op slice out of bounds at dimension 0: start=5, limit=6, stride=1, input_dim=4}}
  %s = slice %input starts = [5, 2] limits = [6, 5] strides = [1, 1]
       : tensor<4x6xf32> -> tensor<2x3xf32>
  results %s : tensor<2x3xf32>
}

// -----
// Invalid slice: negative start
nv_tensor_ir.graph @sliceInvalidAttrs(
  %input: tensor<4x6xf32>
) -> (tensor<1x1xf32>) {
  // expected-error @below {{'nv_tensor_ir.slice' op starts must be non-negative}}
  %s = slice %input starts = [-1, 0] limits = [1, 1] strides = [1, 1]
       : tensor<4x6xf32> -> tensor<1x1xf32>
  results %s : tensor<1x1xf32>
}

// -----
// Invalid slice: a dynamic start's slice extent must fit the input extent
nv_tensor_ir.graph @sliceDynamicStartTooLarge(
  %input: tensor<4x6xf32>, %i: index
) -> (tensor<5x3xf32>) {
  // expected-error @below {{'nv_tensor_ir.slice' op slice out of bounds at dimension 0: start=dynamic, limit=5, stride=1, input_dim=4}}
  %s = slice %input starts = [%i, 2] limits = [5, 5] strides = [1, 1]
       : tensor<4x6xf32> -> tensor<5x3xf32>
  results %s : tensor<5x3xf32>
}

// -----
// Invalid slice: output extent of a dynamic-start dimension counts from zero
nv_tensor_ir.graph @sliceDynamicStartSizeMismatch(
  %input: tensor<4x6xf32>, %i: index
) -> (tensor<3x3xf32>) {
  // expected-error @below {{'nv_tensor_ir.slice' op output dimension 0 (size 3) does not match computed slice size 2}}
  %s = slice %input starts = [%i, 2] limits = [2, 5] strides = [1, 1]
       : tensor<4x6xf32> -> tensor<3x3xf32>
  results %s : tensor<3x3xf32>
}

// -----
// Invalid slice: negative limit
nv_tensor_ir.graph @sliceNegativeLimit(
  %input: tensor<4x6xf32>
) -> (tensor<1x1xf32>) {
  // expected-error @below {{attribute 'limits' failed to satisfy constraint: i64 dense array attribute whose value is non-negative}}
  %s = slice %input starts = [0, 0] limits = [-1, 1] strides = [1, 1]
       : tensor<4x6xf32> -> tensor<1x1xf32>
  results %s : tensor<1x1xf32>
}

// -----
// Invalid slice: non-positive stride
nv_tensor_ir.graph @sliceNonPositiveStride(
  %input: tensor<4x6xf32>
) -> (tensor<1x1xf32>) {
  // expected-error @below {{attribute 'strides' failed to satisfy constraint: i64 dense array attribute whose value is positive}}
  %s = slice %input starts = [0, 0] limits = [1, 1] strides = [1, 0]
       : tensor<4x6xf32> -> tensor<1x1xf32>
  results %s : tensor<1x1xf32>
}

// -----
// Invalid slice: input and output ranks differ
nv_tensor_ir.graph @sliceRankMismatch(
  %input: tensor<4x6xf32>
) -> (tensor<2x3x1xf32>) {
  // expected-error @below {{'nv_tensor_ir.slice' op failed to verify that all of {input, output} have same rank}}
  %s = slice %input starts = [1, 2] limits = [3, 5] strides = [1, 1]
       : tensor<4x6xf32> -> tensor<2x3x1xf32>
  results %s : tensor<2x3x1xf32>
}

// -----
// Invalid concatenate: no inputs - parser error
nv_tensor_ir.graph @concatenateNoInputs() -> (tensor<2x3xf32>) {
  // expected-error @below {{expected 1 or more operands, but found 0}}
  %concat = concatenate dimension = 0 : () -> tensor<2x3xf32>
  results %concat : tensor<2x3xf32>
}

// -----
// Invalid concatenate: dimension out of bounds
nv_tensor_ir.graph @concatenateInvalidDim(
  %input1: tensor<2x3xf32>,
  %input2: tensor<1x3xf32>
) -> (tensor<3x3xf32>) {
  // expected-error @below {{'nv_tensor_ir.concatenate' op concatenation dimension 2 is out of bounds for tensor rank 2}}
  %concat = concatenate %input1, %input2 dimension = 2
            : (tensor<2x3xf32>, tensor<1x3xf32>) -> tensor<3x3xf32>
  results %concat : tensor<3x3xf32>
}

// -----
// Invalid concatenate: negative dimension
nv_tensor_ir.graph @concatenateNegativeDim(
  %input1: tensor<2x3xf32>,
  %input2: tensor<1x3xf32>
) -> (tensor<3x3xf32>) {
  // expected-error @below {{'nv_tensor_ir.concatenate' op concatenation dimension -1 is out of bounds for tensor rank 2}}
  %concat = concatenate %input1, %input2 dimension = -1
            : (tensor<2x3xf32>, tensor<1x3xf32>) -> tensor<3x3xf32>
  results %concat : tensor<3x3xf32>
}

// -----
// Invalid concatenate: mismatched element types
nv_tensor_ir.graph @concatenateMismatchedElementType(
  %input1: tensor<2x3xf32>,
  %input2: tensor<1x3xf64>
) -> (tensor<3x3xf32>) {
  // expected-error @below {{requires the same element type for all operands and results}}
  %concat = concatenate %input1, %input2 dimension = 0
            : (tensor<2x3xf32>, tensor<1x3xf64>) -> tensor<3x3xf32>
  results %concat : tensor<3x3xf32>
}

// -----
// Invalid concatenate: mismatched rank
nv_tensor_ir.graph @concatenateMismatchedRank(
  %input1: tensor<2x3xf32>,
  %input2: tensor<1x3x4xf32>
) -> (tensor<3x3xf32>) {
  // expected-error @below {{'nv_tensor_ir.concatenate' op input 1 has rank 3 but expected 2}}
  %concat = concatenate %input1, %input2 dimension = 0
            : (tensor<2x3xf32>, tensor<1x3x4xf32>) -> tensor<3x3xf32>
  results %concat : tensor<3x3xf32>
}

// -----
// Invalid concatenate: result rank differs from the input rank
nv_tensor_ir.graph @concatenateResultRankMismatch(
  %input1: tensor<2x3xf32>,
  %input2: tensor<1x3xf32>
) -> (tensor<3x3x1xf32>) {
  // expected-error @below {{'nv_tensor_ir.concatenate' op output has rank 3 but expected 2}}
  %concat = concatenate %input1, %input2 dimension = 0
            : (tensor<2x3xf32>, tensor<1x3xf32>) -> tensor<3x3x1xf32>
  results %concat : tensor<3x3x1xf32>
}

// -----
// Invalid concatenate: mismatched shape in non-concat dimension
nv_tensor_ir.graph @concatenateMismatchedShape(
  %input1: tensor<2x3xf32>,
  %input2: tensor<1x2xf32>
) -> (tensor<3x3xf32>) {
  // expected-error @below {{expects non-concatenation dimensions of all inputs to match}}
  %concat = concatenate %input1, %input2 dimension = 0
            : (tensor<2x3xf32>, tensor<1x2xf32>) -> tensor<3x3xf32>
  results %concat : tensor<3x3xf32>
}

// -----
// Invalid concatenate: wrong output size in concat dimension
nv_tensor_ir.graph @concatenateWrongOutputSize(
  %input1: tensor<2x3xf32>,
  %input2: tensor<1x3xf32>
) -> (tensor<4x3xf32>) {
  // expected-error @below {{expects output concatenation dimension to equal the sum of input extents}}
  %concat = concatenate %input1, %input2 dimension = 0
            : (tensor<2x3xf32>, tensor<1x3xf32>) -> tensor<4x3xf32>
  results %concat : tensor<4x3xf32>
}

// -----
// Invalid concatenate: wrong output size in non-concat dimension
nv_tensor_ir.graph @concatenateWrongOutputNonConcatDim(
  %input1: tensor<2x3xf32>,
  %input2: tensor<1x3xf32>
) -> (tensor<3x4xf32>) {
  // expected-error @below {{expects output non-concatenation dimensions to equal the merged input shape}}
  %concat = concatenate %input1, %input2 dimension = 0
            : (tensor<2x3xf32>, tensor<1x3xf32>) -> tensor<3x4xf32>
  results %concat : tensor<3x4xf32>
}


// -----

// Shape-only verification must reject an extent sum larger than INT64_MAX.
// No tensor storage is allocated by these tests.
nv_tensor_ir.graph @concatenateStaticExtentOverflow(
  %large: tensor<9223372036854775807xf32>, %one: tensor<1xf32>
) -> tensor<?xf32> {
  // expected-error@below {{'nv_tensor_ir.concatenate' op concatenation dimension size overflows i64}}
  %result = concatenate %large, %one dimension = 0
      : (tensor<9223372036854775807xf32>, tensor<1xf32>) -> tensor<?xf32>
  results %result : tensor<?xf32>
}

// -----

// Seeing a dynamic extent must not bypass overflow checking of later static
// extents, even though the result extent is dynamic.
nv_tensor_ir.graph @concatenateOverflowAfterDynamicExtent(
  %dynamic: tensor<?xf32>, %large: tensor<9223372036854775807xf32>,
  %one: tensor<1xf32>
) -> tensor<?xf32> {
  // expected-error@below {{'nv_tensor_ir.concatenate' op concatenation dimension size overflows i64}}
  %result = concatenate %dynamic, %large, %one dimension = 0
      : (tensor<?xf32>, tensor<9223372036854775807xf32>, tensor<1xf32>) -> tensor<?xf32>
  results %result : tensor<?xf32>
}

// -----

// The largest representable sum is valid: the overflow comparison is strict.
// With --verify-diagnostics, these valid cases must emit no diagnostics.
nv_tensor_ir.graph @concatenateMaximumStaticExtent(
  %large: tensor<9223372036854775806xf32>, %one: tensor<1xf32>
) -> tensor<9223372036854775807xf32> {
  %result = concatenate %large, %one dimension = 0
      : (tensor<9223372036854775806xf32>, tensor<1xf32>) -> tensor<9223372036854775807xf32>
  results %result : tensor<9223372036854775807xf32>
}

// -----

// A dynamic extent still requires a dynamic result when the static subtotal
// reaches the largest representable value without overflowing.
nv_tensor_ir.graph @concatenateMaximumStaticSubtotalWithDynamicExtent(
  %dynamic: tensor<?xf32>, %large: tensor<9223372036854775806xf32>,
  %one: tensor<1xf32>
) -> tensor<?xf32> {
  %result = concatenate %dynamic, %large, %one dimension = 0
      : (tensor<?xf32>, tensor<9223372036854775806xf32>, tensor<1xf32>) -> tensor<?xf32>
  results %result : tensor<?xf32>
}
// -----

// expected-error @below {{Invalid layout: (4..1):(1..3)}}
#invalid_layout = #nv_tensor_ir.tensor_source<0, 0, "(4..1):(1..3)">

nv_tensor_ir.graph @TensorSourceAttrWithInvalidLayout(
      %arg0: tensor<4x4xf32> {nv_tensor_ir.layout = #nv_tensor_ir.tensor_source<0, 0, "(4,1)">},
      %arg1: tensor<4x4xf32> {nv_tensor_ir.layout = #nv_tensor_ir.tensor_source<0, 0, "(4,1)">})
      -> (tensor<4x4xf32> {nv_tensor_ir.layout = #nv_tensor_ir.tensor_source<0, 0, "(4,1)">}) {
  %add = add %arg0, %arg1 {nv_tensor_ir.layout = #invalid_layout} : tensor<4x4xf32>
  results %add : tensor<4x4xf32>
}

// -----

nv_tensor_ir.graph @dimOutOfBounds(%input: tensor<?x4xf32>)
    -> (tensor<?x4xf32>) {
  // expected-error @below {{dimension 2 is out of bounds for tensor rank 2}}
  %size = dim %input dimension = 2 : tensor<?x4xf32>
  results %input : tensor<?x4xf32>
}

// -----

nv_tensor_ir.graph @splatWrongDynamicSizeCount(
  %value: f32, %d0: index
) -> (tensor<?x?xf32>) {
  // expected-error @below {{requires one dynamic_dims operand for every dynamic result dimension, but got 1 operand(s) for 2 dynamic dimension(s)}}
  %result = splat %value dynamic_dims(%d0) : tensor<?x?xf32>
  results %result : tensor<?x?xf32>
}

// -----

nv_tensor_ir.graph @reshapeWrongDynamicSizeCount(
  %input: tensor<?xf32>, %d0: index
) -> (tensor<?x?xf32>) {
  // expected-error @below {{requires one dynamic_dims operand for every dynamic result dimension, but got 1 operand(s) for 2 dynamic dimension(s)}}
  %result = reshape %input dynamic_dims(%d0)
      : tensor<?xf32> -> tensor<?x?xf32>
  results %result : tensor<?x?xf32>
}

// -----

// Invalid iota: negative dimension
nv_tensor_ir.graph @iotaNegativeDim() -> (tensor<2x3xf32>) {
  // expected-error @below {{'nv_tensor_ir.iota' op dimension -1 is out of bounds for tensor rank 2}}
  %iota = iota dimension = -1 : tensor<2x3xf32>
  results %iota : tensor<2x3xf32>
}

// -----

// Invalid iota: dimension out of bounds
nv_tensor_ir.graph @iotaDimOutOfBounds() -> (tensor<2x3xf32>) {
  // expected-error @below {{'nv_tensor_ir.iota' op dimension 3 is out of bounds for tensor rank 2}}
  %iota = iota dimension = 3 : tensor<2x3xf32>
  results %iota : tensor<2x3xf32>
}

// -----

// Invalid iota: static extent exceeds iota element type range (signed)
nv_tensor_ir.graph @iotaExtentTooLargeSigned() -> (tensor<40000xsi16>) {
  // expected-error @below {{extent 40000 along iota dimension 0 exceeds the maximum value representable in the iota element type}}
  %iota = iota dimension = 0 : tensor<40000xsi16>
  results %iota : tensor<40000xsi16>
}

// -----

// Invalid iota: static extent exceeds iota element type range (unsigned)
nv_tensor_ir.graph @iotaExtentTooLargeUnsigned() -> (tensor<70000xui16>) {
  // expected-error @below {{extent 70000 along iota dimension 0 exceeds the maximum value representable in the iota element type}}
  %iota = iota dimension = 0 : tensor<70000xui16>
  results %iota : tensor<70000xui16>
}

// -----

nv_tensor_ir.graph @unsigned_overflow(%x: tensor<4xui32>) -> tensor<4xui32> {
  // expected-error @below {{'no_unsigned_wrap' overflow flag is not supported}}
  %r = negi %x overflow <no_unsigned_wrap> : tensor<4xui32>
  results %r : tensor<4xui32>
}

// -----

nv_tensor_ir.graph @float_input(%x: tensor<4xf32>) -> tensor<4xf32> {
  // expected-error @below {{operand #0 must be TensorIR-compatible ranked tensor of 1-bit signless integer or integer values}}
  %r = "nv_tensor_ir.negi"(%x) : (tensor<4xf32>) -> tensor<4xf32>
  results %r : tensor<4xf32>
}

// -----

nv_tensor_ir.graph @float_neg_rejects_integer(%x: tensor<4xsi32>) -> tensor<4xsi32> {
  // expected-error @below {{requires a floating point type}}
  %r = neg %x : tensor<4xsi32>
  results %r : tensor<4xsi32>
}






// -----

// expected-error @below {{CUDA Tile binary requires a nonempty rank-one i8 resource}}
module attributes {test.binary = #nv_tensor_ir.cuda_tile_binary<data = dense_resource<device> : tensor<0xi8>, format = tileir, target = "sm_100f">} {}

// -----

// expected-error @below {{CUDA Tile binary target must be nonempty}}
module attributes {test.binary = #nv_tensor_ir.cuda_tile_binary<data = dense_resource<device> : tensor<1xi8>, format = tileir, target = "">} {}

// -----

// expected-error @below {{TileIR bytecode version requires uint8 major/minor and uint16 tag components}}
module attributes {test.binary = #nv_tensor_ir.cuda_tile_binary<data = dense_resource<device> : tensor<1xi8>, format = tileir, target = "sm_100f", bytecodeVersion = [13, 4]>} {}



// -----

// expected-error @below {{TileIR bytecode version requires uint8 major/minor and uint16 tag components}}
module attributes {test.binary = #nv_tensor_ir.cuda_tile_binary<data = dense_resource<device> : tensor<1xi8>, format = cubin, target = "sm_100f", bytecodeVersion = [13, 4, 0]>} {}


// -----

// expected-error @below {{logical kernel memref offset must fit in signed i32}}
module attributes {test.metadata = #nv_tensor_ir.kernel_metadata<kernel_name = "kernel", signature = (memref<8xf32, strided<[1], offset: 2147483648>>) -> (), uses_pdl = false>} {}

// -----

// expected-error @below {{logical memref layout must be identity or strided}}
module attributes {test.metadata = #nv_tensor_ir.kernel_metadata<kernel_name = "kernel", signature = (memref<8xf32, affine_map<(d0) -> (d0 * 2)>>) -> (), uses_pdl = false>} {}

// -----

// expected-error @below {{static grid must have three dimensions of at least one}}
module attributes {test.metadata = #nv_tensor_ir.kernel_metadata<kernel_name = "kernel", signature = () -> (), uses_pdl = false, static_grid = [4, 1]>} {}

// -----

// expected-error @below {{static grid must have three dimensions of at least one}}
module attributes {test.metadata = #nv_tensor_ir.kernel_metadata<kernel_name = "kernel", signature = () -> (), uses_pdl = false, static_grid = [4, 0, 1]>} {}


// -----

// expected-error @below {{logical signature requires supported scalar or memref element types}}
module attributes {test.metadata = #nv_tensor_ir.kernel_metadata<kernel_name = "kernel", signature = (tensor<8xf32>) -> (), uses_pdl = false>} {}

// -----

#metadata = #nv_tensor_ir.kernel_metadata<kernel_name = "kernel", signature = (si32) -> (), uses_pdl = false>
// expected-error @below {{expects kernel_metadata on a device kernel}}
module attributes {nv_tensor_ir.kernel_metadata = #metadata} {}

// -----

// expected-error @below {{expects cuda_tile_compilation to be a CUDA Tile compilation attribute on a module}}
module attributes {nv_tensor_ir.cuda_tile_compilation = "invalid"} {}

// -----

#compiled = #nv_tensor_ir.cuda_tile_compilation<binary = <data = dense_resource<device> : tensor<1xi8>, format = tileir, target = "sm_100f">, kernels = []>
// expected-error @below {{expects cuda_tile_compilation to be a CUDA Tile compilation attribute on a module}}
func.func private @misplaced() attributes {nv_tensor_ir.cuda_tile_compilation = #compiled}

// -----

// expected-error @below {{CUDA Tile compilation requires an array of kernel metadata records}}
module attributes {nv_tensor_ir.cuda_tile_compilation = #nv_tensor_ir.cuda_tile_compilation<binary = <data = dense_resource<device> : tensor<1xi8>, format = tileir, target = "sm_100f">, kernels = ["kernel"]>} {}

// -----

// expected-error @below {{expected '<'}}
// expected-error @below {{failed to parse CudaTileCompilationAttr parameter 'binary'}}
module attributes {nv_tensor_ir.cuda_tile_compilation = #nv_tensor_ir.cuda_tile_compilation<binary = 0 : i32, kernels = []>} {}

// -----

// expected-error @below {{invalid kind of attribute specified}}
// expected-error @below {{failed to parse CudaTileCompilationAttr parameter 'remarks'}}
module attributes {nv_tensor_ir.cuda_tile_compilation = #nv_tensor_ir.cuda_tile_compilation<binary = <data = dense_resource<device> : tensor<1xi8>, format = tileir, target = "sm_100f">, kernels = [], remarks = 0 : i32>} {}

// -----

#metadata = #nv_tensor_ir.entrypoint_metadata<name = "entry", signature = (memref<8xf32>) -> memref<8xf32>>
// expected-error @below {{expects entrypoint_metadata on a host function}}
module attributes {nv_tensor_ir.entrypoint_metadata = #metadata} {}

// -----

// expected-error @below {{expects entrypoint_metadata on a host function}}
func.func private @wrong_metadata() attributes {nv_tensor_ir.entrypoint_metadata = "invalid"}

// -----

// expected-error @below {{logical signature requires supported scalar or memref element types}}
func.func private @tensor_signature() attributes {nv_tensor_ir.entrypoint_metadata = #nv_tensor_ir.entrypoint_metadata<name = "entry", signature = () -> tensor<8xf32>>}

// -----

// expected-error @below {{entrypoint name must be nonempty}}
func.func private @unnamed_metadata() attributes {nv_tensor_ir.entrypoint_metadata = #nv_tensor_ir.entrypoint_metadata<name = "", signature = () -> ()>}

// -----

// expected-error @below {{logical memref layout must have static zero offset}}
module attributes {test.entry = #nv_tensor_ir.entrypoint_metadata<name = "entry", signature = () -> memref<8xf32, strided<[1], offset: ?>>>} {}

// -----

nv_tensor_ir.graph @convert_shape(%arg: tensor<?x8xf32>) -> tensor<8x8xf16> {
  // expected-error@below {{all of {input, output} have same shape}}
  %r = convert %arg : tensor<?x8xf32> -> tensor<8x8xf16>
  results %r : tensor<8x8xf16>
}

// -----

nv_tensor_ir.graph @convert_shape(%arg: tensor<8x8xf32>) -> tensor<?x8xf16> {
  // expected-error@below {{all of {input, output} have same shape}}
  %r = convert %arg : tensor<8x8xf32> -> tensor<?x8xf16>
  results %r : tensor<?x8xf16>
}

// -----

nv_tensor_ir.graph @convert_shape(%arg: tensor<4x8xf32>) -> tensor<8x8xf16> {
  // expected-error@below {{all of {input, output} have same shape}}
  %r = convert %arg : tensor<4x8xf32> -> tensor<8x8xf16>
  results %r : tensor<8x8xf16>
}

// -----

nv_tensor_ir.graph @invalid_cast(%input: tensor<2x32xf32>) -> tensor<3x32xf32> {
  // expected-error @below {{'nv_tensor_ir.shape_cast' op all non-scalar operands/results must have the same shape and base type}}
  %cast = shape_cast %input : tensor<2x32xf32> -> tensor<3x32xf32>
  results %cast : tensor<3x32xf32>
}

// -----

nv_tensor_ir.graph @invalid_cast(%input: tensor<2x32xf32>) -> tensor<64xf32> {
  // expected-error @below {{'nv_tensor_ir.shape_cast' op all non-scalar operands/results must have the same shape and base type}}
  %cast = shape_cast %input : tensor<2x32xf32> -> tensor<64xf32>
  results %cast : tensor<64xf32>
}

// -----

nv_tensor_ir.graph @invalid_cast(%input: tensor<2x32xf32>) -> tensor<2x32xf16> {
  // expected-error @below {{'nv_tensor_ir.shape_cast' op requires the same element type for all operands and results}}
  %cast = shape_cast %input : tensor<2x32xf32> -> tensor<2x32xf16>
  results %cast : tensor<2x32xf16>
}

// -----

nv_tensor_ir.graph @softplus_zero_beta(%input: tensor<8xf32>) -> tensor<8xf32> {
  // expected-error @below {{'nv_tensor_ir.softplus_fwd' op requires a beta that is nonzero in the compute type}}
  %result = softplus_fwd<beta = -0.0 : f32> %input : tensor<8xf32>
  results %result : tensor<8xf32>
}

// -----

nv_tensor_ir.graph @softplus_underflowing_beta(%input: tensor<8xf16>) -> tensor<8xf16> {
  // expected-error @below {{'nv_tensor_ir.softplus_fwd' op requires a beta that is nonzero in the compute type}}
  %result = softplus_fwd<beta = 1.0e-50 : f64> %input : tensor<8xf16>
  results %result : tensor<8xf16>
}

// -----

module {
  func.func @missing() {
    %one = arith.constant 1 : index
    %zero = arith.constant 0 : i32
    // expected-error @below {{requires a TensorIR graph or CUDA Tile entry symbol}}
    nv_tensor_ir.launch @device::@missing blocks in (%one, %one, %one)
      threads in (%one, %one, %one) shared %zero
    return
  }
}

// -----

module {
  func.func @mismatch(%input: i32) {
    %one = arith.constant 1 : index
    %zero = arith.constant 0 : i32
    // expected-error @below {{arguments must match the logical device signature}}
    nv_tensor_ir.launch @device::@kernel blocks in (%one, %one, %one)
      threads in (%one, %one, %one) shared %zero args(%input : i32)
    return
  }
  cuda_tile.module @device {
    entry @kernel(%input: tile<f32>) { return }
      {nv_tensor_ir.kernel_metadata = #nv_tensor_ir.kernel_metadata<kernel_name = "kernel", signature = (f32) -> (), uses_pdl = false>}
  }
}

// -----

module {
  func.func @device_mismatch(%input: memref<?xf32>) {
    %one = arith.constant 1 : index
    %zero = arith.constant 0 : i32
    // expected-error @below {{expanded arguments must match the CUDA Tile signature}}
    nv_tensor_ir.launch @device::@kernel blocks in (%one, %one, %one)
      threads in (%one, %one, %one) shared %zero args(%input : memref<?xf32>)
    return
  }
  cuda_tile.module @device {
    entry @kernel(%input: tile<ptr<f32>>) { return }
      {nv_tensor_ir.kernel_metadata = #nv_tensor_ir.kernel_metadata<kernel_name = "kernel", signature = (memref<?xf32>) -> (), uses_pdl = false>}
  }
}

// -----

// expected-error @below {{expects host_entrypoints to contain entrypoint metadata records}}
module attributes {nv_tensor_ir.host_entrypoints = ["entry"]} {}

// -----

module {
  func.func @static_grid_mismatch() {
    %one = arith.constant 1 : index
    %zero = arith.constant 0 : i32
    // expected-error @below {{grid must match the kernel's static grid}}
    nv_tensor_ir.launch @device::@kernel blocks in (%one, %one, %one)
      threads in (%one, %one, %one) shared %zero
    return
  }
  cuda_tile.module @device {
    entry @kernel() { return }
      {nv_tensor_ir.kernel_metadata = #nv_tensor_ir.kernel_metadata<kernel_name = "kernel", signature = () -> (), uses_pdl = false, static_grid = [4, 1, 1]>}
  }
}

// -----

module {
  func.func @clustered_tile() {
    %one = arith.constant 1 : index
    %zero = arith.constant 0 : i32
    // expected-error @below {{CUDA Tile launches do not support clusters or an explicit stream}}
    nv_tensor_ir.launch @device::@kernel clusters in (%one, %one, %one)
      blocks in (%one, %one, %one) threads in (%one, %one, %one) shared %zero
    return
  }
  cuda_tile.module @device {
    entry @kernel() { return }
      {nv_tensor_ir.kernel_metadata = #nv_tensor_ir.kernel_metadata<kernel_name = "kernel", signature = () -> (), uses_pdl = false>}
  }
}

// -----

module {
  func.func @tile_stream(%stream: !llvm.ptr) {
    %one = arith.constant 1 : index
    %zero = arith.constant 0 : i32
    // expected-error @below {{CUDA Tile launches do not support clusters or an explicit stream}}
    nv_tensor_ir.launch @device::@kernel
      blocks in (%one, %one, %one) threads in (%one, %one, %one) shared %zero
      stream %stream : !llvm.ptr
    return
  }
  cuda_tile.module @device {
    entry @kernel() { return }
      {nv_tensor_ir.kernel_metadata = #nv_tensor_ir.kernel_metadata<kernel_name = "kernel", signature = () -> (), uses_pdl = false>}
  }
}

// -----

func.func @partial_cluster() {
  %one = arith.constant 1 : index
  %zero = arith.constant 0 : i32
  // expected-error @below {{requires all three cluster dimensions or none}}
  "nv_tensor_ir.launch"(%one, %one, %one, %one, %one, %one, %zero, %one)
    <{kernel = @missing, operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 0, 0>}>
    : (index, index, index, index, index, index, i32, index) -> ()
  return
}

// -----

nv_tensor_ir.graph @compute_argument_type(%a: tensor<4xf32>) -> tensor<4xf32> {
  // expected-error @below {{along control flow edge from parent to Region #0: successor operand type #0 'tensor<4xf32>' should match successor input type #0 'tensor<8xf32>'}}
  // expected-note @below {{region branch point}}
  %r = compute(%a) : (tensor<4xf32>) -> tensor<4xf32> {
  ^bb0(%x: tensor<8xf32>):
    %zero = constant dense<0.0> : tensor<4xf32>
    yield %zero : tensor<4xf32>
  }
  results %r : tensor<4xf32>
}

// -----

nv_tensor_ir.graph @compute_yield_type(%a: tensor<4xf32>) -> tensor<4xf32> {
  // expected-error @below {{along control flow edge from Operation nv_tensor_ir.yield to Operation nv_tensor_ir.compute: successor operand type #0 'tensor<8xf32>' should match successor input type #0 'tensor<4xf32>'}}
  %r = compute(%a) : (tensor<4xf32>) -> tensor<4xf32> {
  ^bb0(%x: tensor<4xf32>):
    %wide = constant dense<0.0> : tensor<8xf32>
    // expected-note @below {{region branch point}}
    yield %wide : tensor<8xf32>
  }
  results %r : tensor<4xf32>
}

// -----

nv_tensor_ir.graph @compute_result_extents() -> (tensor<1x8xf32>, tensor<4x1xf32>, tensor<4x2xf32>) {
  // expected-error @below {{expects non-streaming results to share the iteration space up to projected unit dimensions}}
  %r:3 = compute() : () -> (tensor<1x8xf32>, tensor<4x1xf32>, tensor<4x2xf32>) {
    %row = constant dense<0.0> : tensor<1x8xf32>
    %column = constant dense<0.0> : tensor<4x1xf32>
    %narrow = constant dense<0.0> : tensor<4x2xf32>
    yield %row, %column, %narrow : tensor<1x8xf32>, tensor<4x1xf32>, tensor<4x2xf32>
  }
  results %r#0, %r#1, %r#2 : tensor<1x8xf32>, tensor<4x1xf32>, tensor<4x2xf32>
}

// -----

nv_tensor_ir.graph @compute_nonpositive_tile_size(%a: tensor<4xf32>) -> tensor<4xf32> {
  // expected-error @below {{attribute 'tile_size' failed to satisfy constraint: i32 dense array attribute whose value is positive}}
  %r = compute(%a) <tile_size = [0]> : (tensor<4xf32>) -> tensor<4xf32> {
  ^bb0(%x: tensor<4xf32>):
    yield %x : tensor<4xf32>
  }
  results %r : tensor<4xf32>
}

// -----

nv_tensor_ir.graph @compute_nonpositive_tile_candidate(%a: tensor<4xf32>) -> tensor<4xf32> {
  // expected-error @below {{attribute 'tile_candidates' failed to satisfy constraint: array of positive tile shapes}}
  %r = compute(%a) <tile_candidates = [array<i32: -4>]> : (tensor<4xf32>) -> tensor<4xf32> {
  ^bb0(%x: tensor<4xf32>):
    yield %x : tensor<4xf32>
  }
  results %r : tensor<4xf32>
}

// -----

func.func @compute_invalid_input_type(%buf: memref<4xf32>) {
  // expected-error @below {{operand #0 must be variadic of TensorIR tensor or scalar, but got 'memref<4xf32>'}}
  nv_tensor_ir.compute(%buf) : (memref<4xf32>) -> () {
  ^bb0(%x: memref<4xf32>):
  }
  return
}

// -----

nv_tensor_ir.graph @compute_capture(%a: tensor<4xf32>) -> tensor<4xf32> {
  // expected-note @below {{required by region isolation constraints}}
  %r = compute() : () -> tensor<4xf32> {
    // expected-error @below {{using value defined outside the region}}
    %abs = abs %a : tensor<4xf32>
    yield %abs : tensor<4xf32>
  }
  results %r : tensor<4xf32>
}
