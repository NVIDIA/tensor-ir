// RUN: tensor_ir-compiler %s --verbose --launch --verify

module {
  nv_tensor_ir.graph @abs_i8_op_simple(
    %input: tensor<8x8xsi8> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
  ) -> (tensor<8x8xsi8> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
    %abs = abs %input : tensor<8x8xsi8>
    results %abs : tensor<8x8xsi8>
  }
}
