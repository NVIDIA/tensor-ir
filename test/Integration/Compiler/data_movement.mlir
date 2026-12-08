// RUN: tensor_ir-compiler %s --split-input-file --run --verify

module {
  nv_tensor_ir.graph @broadcast_op_simple(
    %input: tensor<1x3xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [3, 1]>}
  ) -> (tensor<2x3xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [3, 1]>}) {
    %broadcast = broadcast %input : tensor<1x3xf32> -> tensor<2x3xf32>
    results %broadcast : tensor<2x3xf32>
  }
}

// -----

module {
  nv_tensor_ir.graph @concatenate_op_simple(
    %a: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>},
    %b: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
  ) -> (tensor<8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>}) {
    %concat = concatenate %a, %b dimension = 1
      : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x16xf32>
    results %concat : tensor<8x16xf32>
  }
}

// -----

// A reduction along the concatenated dimension reduces each operand and
// combines the sums before dividing by the full extent.
module {
  nv_tensor_ir.graph @concatenate_reduce_avg(
    %x: tensor<8x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [4, 1]>},
    %y: tensor<8x12xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [12, 1]>}
  ) -> (tensor<8x1xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 1]>}) {
    %j = concatenate %x, %y dimension = 1
      : (tensor<8x4xf32>, tensor<8x12xf32>) -> tensor<8x16xf32>
    %s = reduce(%j)<dimensions = [1], reduction_mode = <avg>> : tensor<8x16xf32> -> tensor<8x1xf32>
    results %s : tensor<8x1xf32>
  }
}

// -----

// A matmul whose contraction dimension concatenates accumulates the second
// segment into the first.
module {
  nv_tensor_ir.graph @concatenate_matmul_k(
    %a0: tensor<8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>},
    %a1: tensor<8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>},
    %b: tensor<32x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [4, 1]>}
  ) -> (tensor<8x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [4, 1]>}) {
    %a = concatenate %a0, %a1 dimension = 1
      : (tensor<8x16xf32>, tensor<8x16xf32>) -> tensor<8x32xf32>
    %c = matmul(%a, %b) : (tensor<8x32xf32>, tensor<32x4xf32>) -> tensor<8x4xf32>
    results %c : tensor<8x4xf32>
  }
}

// -----

// A result projected along the concatenated dimension forms a computation of
// its own.
module {
  nv_tensor_ir.graph @concatenate_and_norm(
    %x: tensor<8x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [4, 1]>},
    %y: tensor<8x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [4, 1]>}
  ) -> (tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>},
        tensor<8x1xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 1]>}) {
    %joined = concatenate %x, %y dimension = 1
      : (tensor<8x4xf32>, tensor<8x4xf32>) -> tensor<8x8xf32>
    %norm = reduce(%joined)<dimensions = [1], reduction_mode = <norm2>> : tensor<8x8xf32> -> tensor<8x1xf32>
    results %joined, %norm : tensor<8x8xf32>, tensor<8x1xf32>
  }
}

// -----

module {
  nv_tensor_ir.graph @iota_op_simple()
      -> (tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
    %iota = nv_tensor_ir.iota dimension = 1 : tensor<8x8xf32>
    results %iota : tensor<8x8xf32>
  }
}

// -----

module {
  nv_tensor_ir.graph @reduce_add(
    %input: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
  ) -> (tensor<8x1xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 1]>}) {
    %sum = reduce(%input)<
      dimensions = [1], reduction_mode = <add>>
      : tensor<8x8xf32> -> tensor<8x1xf32>
    results %sum : tensor<8x1xf32>
  }
}

// -----

module {
  nv_tensor_ir.graph @reshape_op_simple(
    %input: tensor<4x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
  ) -> (tensor<8x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [4, 1]>}) {
    %reshape = reshape %input : tensor<4x8xf32> -> tensor<8x4xf32>
    results %reshape : tensor<8x4xf32>
  }
}

// -----

module {
  nv_tensor_ir.graph @slice_simple(
    %input: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
  ) -> (tensor<4x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [4, 1]>}) {
    %slice = slice %input starts = [2, 1] limits = [6, 5] strides = [1, 1] : tensor<8x8xf32> -> tensor<4x4xf32>
    results %slice : tensor<4x4xf32>
  }
}

// -----

module {
  nv_tensor_ir.graph @transpose_op_simple(
    %input: tensor<2x4x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 4, 1]>}
  ) -> (tensor<4x2x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 4, 1]>}) {
    %transpose = transpose %input permutation = [2, 0, 1] : tensor<2x4x4xf32> -> tensor<4x2x4xf32>
    results %transpose : tensor<4x2x4xf32>
  }
}

// -----

// Without --tile-size, the compiler selects the tile size.
nv_tensor_ir.graph @copy(
  %input: tensor<4x32x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1024, 32, 1]>}
) -> (tensor<4x32x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1024, 32, 1]>}) {
  results %input : tensor<4x32x32xf32>
}

// -----

// 64-bit integer tensors are generated and compared by the reference.
nv_tensor_ir.graph @transpose_si64(%a: tensor<16x8xsi64>) -> tensor<8x16xsi64> {
  %0 = transpose %a permutation = [1, 0] : tensor<16x8xsi64> -> tensor<8x16xsi64>
  results %0 : tensor<8x16xsi64>
}
