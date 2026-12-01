// RUN: tensor_ir-compiler %s --split-input-file --run --verify

// Padded row-major layout: shape 8x8 but row stride 16.
// Logical elements: 8*8 = 64; footprint: (7*16 + 7*1) + 1 = 120 elements.
// So num_elements * sizeof(f32) < buffer bytes required for the strided tensor.

module {
  nv_tensor_ir.graph @add_op_padded(
    %a: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>},
    %b: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>}
  ) -> (tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>}) {
    %add = add %a, %b : tensor<8x8xf32>
    results %add : tensor<8x8xf32>
  }
}

// -----

module {
  nv_tensor_ir.graph @add_square_op_simple(
    %a: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>},
    %b: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
  ) -> (tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
    %add_square = add_square %a, %b : tensor<8x8xf32>
    results %add_square : tensor<8x8xf32>
  }
}

// -----

module {
  nv_tensor_ir.graph @add_ui32(
    %lhs: tensor<8x8xui32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>},
    %rhs: tensor<8x8xui32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
  ) -> (tensor<8x8xui32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
    %add = add %lhs, %rhs : tensor<8x8xui32>
    %big = constant dense<4294967295> : tensor<8x8xui32>
    %two = constant dense<2> : tensor<8x8xui32>
    %half = div %big, %two : tensor<8x8xui32>
    %result = add %add, %half : tensor<8x8xui32>
    results %result : tensor<8x8xui32>
  }
}

// -----

module {
  nv_tensor_ir.graph @constant_splat_op_simple(
    %input: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
  ) -> (tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
    %constant = nv_tensor_ir.constant 2.5 : f32
    %splat = nv_tensor_ir.splat %constant : tensor<8x8xf32>
    %output = add %input, %splat : tensor<8x8xf32>
    results %output : tensor<8x8xf32>
  }
}

// -----

module {
  nv_tensor_ir.graph @div_op_simple(
    %a: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>},
    %b: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
  ) -> (tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
    %div = div %a, %b : tensor<8x8xf32>
    results %div : tensor<8x8xf32>
  }
}

// -----

module {
  nv_tensor_ir.graph @erf_atan2_op_simple(
    %a: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>},
    %b: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
  ) -> (tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
    %erf = erf %a : tensor<8x8xf32>
    %atan2 = atan2 %erf, %b : tensor<8x8xf32>
    results %atan2 : tensor<8x8xf32>
  }
}

// -----

module {
  nv_tensor_ir.graph @max_op_simple(
    %a: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>},
    %b: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
  ) -> (tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
    %max = max %a, %b : tensor<8x8xf32>
    results %max : tensor<8x8xf32>
  }
}

// -----

module {
  nv_tensor_ir.graph @min_op_simple(
    %a: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>},
    %b: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
  ) -> (tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
    %min = min %a, %b : tensor<8x8xf32>
    results %min : tensor<8x8xf32>
  }
}

// -----

module {
  nv_tensor_ir.graph @mod_op_simple(
    %a: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>},
    %b: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
  ) -> (tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
    %mod = mod %a, %b : tensor<8x8xf32>
    results %mod : tensor<8x8xf32>
  }
}

// -----

module {
  nv_tensor_ir.graph @mul_op_simple(
    %a: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>},
    %b: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
  ) -> (tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
    %mul = mul %a, %b : tensor<8x8xf32>
    results %mul : tensor<8x8xf32>
  }
}

// -----

module {
  nv_tensor_ir.graph @pow_op_simple(
    %a: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>},
    %b: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
  ) -> (tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
    %pow = pow %a, %b : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
    results %pow : tensor<8x8xf32>
  }
}

// -----

module {
  nv_tensor_ir.graph @rem_op_simple(
    %a: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>},
    %b: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
  ) -> (tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
    %rem = rem %a, %b : tensor<8x8xf32>
    results %rem : tensor<8x8xf32>
  }
}

// -----

module {
  nv_tensor_ir.graph @rem_bf16_static(
    %a: tensor<8x8xbf16> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>},
    %b: tensor<8x8xbf16> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
  ) -> (tensor<8x8xbf16> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
    %rem = rem %a, %b : tensor<8x8xbf16>
    results %rem : tensor<8x8xbf16>
  }
}

// -----

module {
  nv_tensor_ir.graph @sub_op_simple(
    %a: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>},
    %b: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
  ) -> (tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
    %sub = sub %a, %b : tensor<8x8xf32>
    results %sub : tensor<8x8xf32>
  }
}

// -----

module {
  nv_tensor_ir.graph @pointwise_bf16_static(
    %a: tensor<8x8xbf16> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>},
    %b: tensor<8x8xbf16> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
  ) -> (tensor<8x8xbf16> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
    %max = max %a, %b : tensor<8x8xbf16>
    %min = min %max, %a : tensor<8x8xbf16>
    %add = add %min, %min : tensor<8x8xbf16>
    %sub = sub %add, %min : tensor<8x8xbf16>
    %div = div %add, %add : tensor<8x8xbf16>
    %mul = mul %sub, %div : tensor<8x8xbf16>
    results %mul : tensor<8x8xbf16>
  }
}

// -----

module {
  nv_tensor_ir.graph @pointwise_i32_static(
    %a: tensor<8x8xsi32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>},
    %b: tensor<8x8xsi32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
  ) -> (tensor<8x8xsi32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
    %add = add %a, %b : tensor<8x8xsi32>
    %sub = sub %add, %a : tensor<8x8xsi32>
    %mul = mul %sub, %b : tensor<8x8xsi32>
    %max = max %mul, %a : tensor<8x8xsi32>
    %min = min %max, %add : tensor<8x8xsi32>
    %add_square = add_square %min, %sub : tensor<8x8xsi32>
    results %add_square : tensor<8x8xsi32>
  }
}

// -----

module {
  nv_tensor_ir.graph @pointwise_si64_exact(
    %a: tensor<8x8xsi64> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>},
    %b: tensor<8x8xsi64> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
  ) -> (tensor<8x8xsi64> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
    %base = constant dense<9007199254740993> : tensor<8x8xsi64>
    %sum = add %a, %b : tensor<8x8xsi64>
    %mag = abs %sum : tensor<8x8xsi64>
    %shifted = add %base, %mag : tensor<8x8xsi64>
    results %shifted : tensor<8x8xsi64>
  }
}

// -----

module {
  nv_tensor_ir.graph @pointwise_ui64_static(
    %lhs: tensor<8x8xui64> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>},
    %rhs: tensor<8x8xui64> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
  ) -> (tensor<8x8xui64> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
    %add = add %lhs, %rhs : tensor<8x8xui64>
    %big = constant dense<18446744073709551615> : tensor<8x8xui64>
    %two = constant dense<2> : tensor<8x8xui64>
    %half = div %big, %two : tensor<8x8xui64>
    %result = add %add, %half : tensor<8x8xui64>
    results %result : tensor<8x8xui64>
  }
}
