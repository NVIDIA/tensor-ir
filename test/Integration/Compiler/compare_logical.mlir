// RUN: tensor_ir-compiler %s --split-input-file --run --verify

module {
  nv_tensor_ir.graph @compareSelectF32Static(
    %a: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>},
    %b: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
  ) -> (tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
    %selector = cmp %a ogt %b : tensor<8x8xf32>
    %out = binary_select %selector, %a, %b : tensor<8x8xf32>
    results %out : tensor<8x8xf32>
  }
}

// -----

module {
  nv_tensor_ir.graph @binary_select_i32_static(
    %selector: tensor<8x8xi1> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>},
    %lhs: tensor<8x8xsi32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>},
    %rhs: tensor<8x8xsi32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
  ) -> (tensor<8x8xsi32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
    %out = binary_select %selector, %lhs, %rhs : tensor<8x8xsi32>
    results %out : tensor<8x8xsi32>
  }
}

// -----

module {
  nv_tensor_ir.graph @logical_i32_static(
    %lhs: tensor<8x8xsi32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>},
    %rhs: tensor<8x8xsi32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
  ) -> (tensor<8x8xi1> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
    %gt = cmp %lhs gt %rhs : tensor<8x8xsi32>
    %lt = cmp %lhs lt %rhs : tensor<8x8xsi32>
    %and = and %gt, %lt : tensor<8x8xi1>
    %or = or %gt, %lt : tensor<8x8xi1>
    %out = or %and, %or : tensor<8x8xi1>
    results %out : tensor<8x8xi1>
  }
}

// -----

module {
  nv_tensor_ir.graph @logical_i1_static(
    %lhs: tensor<8x8xi1> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>},
    %rhs: tensor<8x8xi1> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
  ) -> (tensor<8x8xi1> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
    %and = and %lhs, %rhs : tensor<8x8xi1>
    %or = or %lhs, %rhs : tensor<8x8xi1>
    %not = not %and : tensor<8x8xi1>
    %out = and %or, %not : tensor<8x8xi1>
    results %out : tensor<8x8xi1>
  }
}
