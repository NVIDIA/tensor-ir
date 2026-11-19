// RUN: tensor_ir-compiler %s --split-input-file --run --verify

module {
  nv_tensor_ir.graph @abs_ceil_cos_floor_op_simple(
    %input: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
  ) -> (tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
    %abs = abs %input : tensor<8x8xf32>
    %ceil = ceil %abs : tensor<8x8xf32>
    %cos = cos %ceil : tensor<8x8xf32>
    %floor = floor %cos : tensor<8x8xf32>
    results %floor : tensor<8x8xf32>
  }
}

// -----

module {
  nv_tensor_ir.graph @abs_i8_op_simple(
    %input: tensor<8x8xsi8> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
  ) -> (tensor<8x8xsi8> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
    %abs = abs %input : tensor<8x8xsi8>
    results %abs : tensor<8x8xsi8>
  }
}

// -----

module {
  nv_tensor_ir.graph @exp_neg_op_simple(
    %input: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
  ) -> (tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
    %neg = neg %input : tensor<8x8xf32>
    %exp = exp %neg : tensor<8x8xf32>
    results %exp : tensor<8x8xf32>
  }
}

// -----

module {
  nv_tensor_ir.graph @log_sin_tan_reciprocal_op_simple(
    %input: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
  ) -> (tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
    %abs = abs %input : tensor<8x8xf32>
    %constant = nv_tensor_ir.constant 1.25 : f32
    %splat = nv_tensor_ir.splat %constant : tensor<8x8xf32>
    %shifted = add %abs, %splat : tensor<8x8xf32>
    %log = log %shifted : tensor<8x8xf32>
    %sin = sin %log : tensor<8x8xf32>
    %tan = tan %sin : tensor<8x8xf32>
    %reciprocal = reciprocal %tan : tensor<8x8xf32>
    results %reciprocal : tensor<8x8xf32>
  }
}

// -----

module {
  nv_tensor_ir.graph @sqrt_rsqrt_op_simple(
    %input: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
  ) -> (tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
    %abs = abs %input : tensor<8x8xf32>
    %sqrt = sqrt %abs : tensor<8x8xf32>
    %rsqrt = rsqrt %sqrt : tensor<8x8xf32>
    results %rsqrt : tensor<8x8xf32>
  }
}

// -----

module {
  nv_tensor_ir.graph @elu_fwd_op_simple(
    %input: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
  ) -> (tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
    %elu = elu_fwd <beta = 2.500000e-01 : f32> %input : tensor<8x8xf32>
    results %elu : tensor<8x8xf32>
  }
}

// -----

module {
  nv_tensor_ir.graph @relu_fwd_op_simple(
    %input: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
  ) -> (tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
    %relu_fwd = relu_fwd %input : tensor<8x8xf32>
    results %relu_fwd : tensor<8x8xf32>
  }
}

// -----

module {
  nv_tensor_ir.graph @sigmoid_gelu_approx_tanh_op_simple(
    %input: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
  ) -> (tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
    %sigmoid = sigmoid_fwd %input : tensor<8x8xf32>
    %gelu = gelu_approx_tanh_fwd %sigmoid : tensor<8x8xf32>
    results %gelu : tensor<8x8xf32>
  }
}

// -----

module {
  nv_tensor_ir.graph @softplus_fwd_op_simple(
    %input: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
  ) -> (tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
    %softplus = softplus_fwd <beta = 2.000000e+00 : f32> %input : tensor<8x8xf32>
    results %softplus : tensor<8x8xf32>
  }
}

// -----

module {
  nv_tensor_ir.graph @swish_fwd_op_simple(
    %input: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
  ) -> (tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
    %swish = swish_fwd <beta = 1.500000e+00 : f32> %input : tensor<8x8xf32>
    results %swish : tensor<8x8xf32>
  }
}

// -----

module {
  nv_tensor_ir.graph @tanh_fwd_op_simple(
    %input: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
  ) -> (tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
    %tanh_fwd = tanh_fwd %input : tensor<8x8xf32>
    results %tanh_fwd : tensor<8x8xf32>
  }
}

// -----

// Keep the rank-zero input before the tensor used by the computation. Runtime
// argument packing must preserve its pointer-only ABI slot so the following
// input and output pointers remain aligned with the kernel signature.
module {
  nv_tensor_ir.graph @rank_zero_argument(
    %scalar: tensor<f32>,
    %input: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
  ) -> (tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
    %result = abs %input : tensor<8x8xf32>
    results %result : tensor<8x8xf32>
  }
}

// -----

// The graph provides tile candidates and the layouts that tile analysis
// would otherwise compute.
nv_tensor_ir.graph @abs_tile_candidates(%input: tensor<1048576xf32>) -> tensor<1048576xf32>
    attributes {tile_candidates = [array<i32: 2048>]} {
  %abs = abs %input {layout = #nv_tensor_ir.tensor_source<0, 0, "(1048576):(1)">} : tensor<1048576xf32>
  results %abs attributes {"iteration-space" = #nv_tensor_ir.tensor_source<0, 0, "(1048576):(1)">} : tensor<1048576xf32>
}

// -----

// The graph provides its tile size and the layouts that tile analysis would
// otherwise compute.
nv_tensor_ir.graph @abs_tile_size(%input: tensor<1048576xf32>) -> tensor<1048576xf32>
    attributes {tile_size = array<i32: 2048>} {
  %abs = abs %input {layout = #nv_tensor_ir.tensor_source<0, 0, "(1048576):(1)">} : tensor<1048576xf32>
  results %abs attributes {"iteration-space" = #nv_tensor_ir.tensor_source<0, 0, "(1048576):(1)">} : tensor<1048576xf32>
}
