// RUN: tensor_ir-opt %s -convert-tensor-to-cuda-tile="codegen-strategy=layout_propagation" --verify-diagnostics -split-input-file

module {
  gpu.module @kernels {
    func.func @unnormalized_compute_type(%x: tensor<8xf32>) attributes {gpu.kernel} {
      // expected-error @below {{requires tir-expand-ops before CUDA Tile conversion}}
      %r = nv_tensor_ir.reduce(%x) <dimensions = [0], reduction_mode = <add>, compute_type = f64> : tensor<8xf32> -> tensor<1xf32>
      return
    }
  }
}

// -----

module {
  gpu.module @kernels {
    func.func @unnormalized_default_compute_type(%x: tensor<8xbf16>) attributes {gpu.kernel} {
      // expected-error @below {{requires tir-expand-ops before CUDA Tile conversion}}
      %r = nv_tensor_ir.reduce(%x) <dimensions = [0], reduction_mode = <add>> : tensor<8xbf16> -> tensor<1xbf16>
      return
    }
  }
}

// -----

module {
  gpu.module @kernels {
    func.func @half_approx_exp(%x: tensor<8xf16>) attributes {gpu.kernel} {
      // expected-error @below {{requires tir-expand-ops before CUDA Tile conversion}}
      %r = nv_tensor_ir.exp %x <{rounding_mode = #nv_tensor_ir.exp_rounding_mode<approx>}> : tensor<8xf16>
      return
    }
  }
}

// -----

module {
  gpu.module @kernels {
  func.func @bad_axis() attributes {gpu.kernel} {
    // expected-error @+2 {{staged TensorIR kernels require the x grid axis}}
    // expected-error @+1 {{failed to legalize operation 'gpu.block_id'}}
    %unused = gpu.block_id y
    return
  }
  }
}

// -----

module {
  gpu.module @kernels {
    // expected-error @below {{outlined TensorIR gpu.module may contain only gpu.kernel func.func entry points}}
    func.func @helper() {
      return
    }
    func.func @entry() attributes {gpu.kernel} {
      return
    }
  }
}

// -----

module {
  gpu.module @kernels {
  func.func @dynamic_dim(%arg: memref<?xf32>, %dim: index) attributes {gpu.kernel} {
    // expected-error @+2 {{staged kernels require a constant memref.dim index}}
    // expected-error @+1 {{failed to legalize operation 'memref.dim'}}
    %unused = memref.dim %arg, %dim : memref<?xf32>
    return
  }
  }
}

// -----

module {
  gpu.module @kernels {
  func.func @unlowered(
      %arg: memref<4xf32>) attributes {gpu.kernel} {
    %zero = arith.constant 0 : index
    %tile = nv_tensor_ir.load %arg tile_indices [%zero], alignment 4
        : memref<4xf32> to tensor<4xf32>
    // expected-error @+1 {{failed to legalize operation 'nv_tensor_ir.gelu_bwd'}}
    %unused = "nv_tensor_ir.gelu_bwd"(%tile, %tile) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    return
  }
  }
}

// -----

module {
  gpu.module @kernels {
  func.func @strided_slice() attributes {gpu.kernel} {
    %input = nv_tensor_ir.constant dense<1.0> : tensor<8xf32>
    // expected-error @+2 {{staged tile slice requires unit strides}}
    // expected-error @+1 {{failed to legalize operation 'nv_tensor_ir.slice'}}
    %slice = nv_tensor_ir.slice %input starts = [0] limits = [8] strides = [2]
        : tensor<8xf32> -> tensor<4xf32>
    return
  }
  }
}

// -----

module {
  gpu.module @kernels {
  func.func @unaligned_slice() attributes {gpu.kernel} {
    %input = nv_tensor_ir.constant dense<1.0> : tensor<2x4xf32>
    // expected-error @+2 {{staged nv_tensor_ir.slice requires sizes that divide the tile and offsets that are multiples of the sizes}}
    // expected-error @+1 {{failed to legalize operation 'nv_tensor_ir.slice'}}
    %slice = nv_tensor_ir.slice %input starts = [0, 1] limits = [2, 3] strides = [1, 1]
        : tensor<2x4xf32> -> tensor<2x2xf32>
    return
  }
  }
}

// -----

module {
  gpu.module @kernels {
  // expected-error @+1 {{outlined TensorIR kernel arguments must be scalars or strided memrefs, but got 'tensor<4xf32>'}}
  func.func @tensor_argument(%arg: tensor<4xf32>) attributes {gpu.kernel} {
    return
  }
  }
}

// -----

module {
  gpu.module @kernels {
    // expected-error @below {{outlined TensorIR kernel memref arguments must have a statically zero offset}}
    func.func @static_offset(%arg: memref<16xf32, strided<[1], offset: 3>>) attributes {gpu.kernel} {
      return
    }
  }
}

// -----

module {
  gpu.module @kernels {
    // expected-error @below {{outlined TensorIR kernel memref arguments must have a statically zero offset}}
    func.func @dynamic_offset(%arg: memref<16xf32, strided<[1], offset: ?>>) attributes {gpu.kernel} {
      return
    }
  }
}

// -----

module {
  gpu.module @kernels {
  func.func @unsupported_matmul_types() attributes {gpu.kernel} {
    %lhs = nv_tensor_ir.constant dense<1.0> : tensor<16x32xf32>
    %rhs = nv_tensor_ir.constant dense<2.0> : tensor<32x8xf32>
    // expected-error @+2 {{unsupported input/output type combination}}
    // expected-error @+1 {{failed to legalize operation 'nv_tensor_ir.matmul'}}
    %unused = nv_tensor_ir.matmul(%lhs, %rhs)
        : (tensor<16x32xf32>, tensor<32x8xf32>) -> tensor<16x8xf16>
    return
  }
  }
}

// -----

// expected-error @+1 {{layout-propagation conversion requires the outlined gpu.kernel form; run tir-bufferize, tir-form-grid, tir-tile-reductions, and outline-tensor-ir-kernel first}}
module {
  nv_tensor_ir.graph @unformed(%arg: tensor<4xf32>) -> tensor<4xf32> {
    results %arg : tensor<4xf32>
  }
}

// -----

module {
  // expected-error @+1 {{layout-propagation conversion does not accept analysis attribute 'tile_size'; run TensorIR tiled-program formation first}}
  func.func @analysis_attribute() attributes {
      gpu.kernel, tile_size = array<i32: 4>} {
    return
  }
}

// -----

module {
  gpu.module @kernels {
    func.func @valid_kernel() attributes {gpu.kernel} {
      return
    }
    // expected-error @below {{outlined TensorIR gpu.module may contain only gpu.kernel func.func entry points}}
    func.func @unexpected_helper() {
      return
    }
  }
}

// -----

module {
  gpu.module @kernels {
    func.func @log1p() attributes {gpu.kernel} {
      %input = nv_tensor_ir.constant dense<1.0> : tensor<4xf32>
      // expected-error @+1 {{requires tir-expand-ops before CUDA Tile conversion}}
      nv_tensor_ir.log1p %input : tensor<4xf32>
      return
    }
  }
}

// -----

module {
  gpu.module @kernels {
    func.func @expm1() attributes {gpu.kernel} {
      %input = nv_tensor_ir.constant dense<1.0> : tensor<4xf32>
      // expected-error @+1 {{requires tir-expand-ops before CUDA Tile conversion}}
      nv_tensor_ir.expm1 %input : tensor<4xf32>
      return
    }
  }
}


// -----

module {
  gpu.module @kernels {
    // expected-error @+1 {{scalar FP4 values cannot be represented as CUDA Tile tiles}}
    func.func @fp4_scalar_argument(%value: f4E2M1FN) attributes {gpu.kernel} {
      return
    }
  }
}

// -----

module {
  gpu.module @kernels {
    func.func @fp4_single_element() attributes {gpu.kernel} {
      // expected-error @+1 {{F4E2M1FN tiles must have an even number of elements}}
      %value = nv_tensor_ir.constant dense<1.0> : tensor<1xf4E2M1FN>
      return
    }
  }
}

// -----

module {
  gpu.module @kernels {
    func.func @fp4_scalar_constant() attributes {gpu.kernel} {
      // expected-error @+1 {{scalar FP4 values cannot be represented as CUDA Tile tiles}}
      %value = nv_tensor_ir.constant 1.0 : f4E2M1FN
      %tile = nv_tensor_ir.splat %value : tensor<8xf4E2M1FN>
      return
    }
  }
}

// -----

module {
  gpu.module @kernels {
    func.func @fp4_reduction_combine() attributes {gpu.kernel} {
      %input = nv_tensor_ir.constant dense<1.0> : tensor<2x4xf4E2M1FN>
      // expected-error @+1 {{FP4 reductions require scalar combine values that CUDA Tile cannot represent}}
      %result = nv_tensor_ir.reduce_ud(%input)
          <dimensions = [1], identity = [0.0 : f4E2M1FN]>
          (%accumulator: f4E2M1FN, %value: f4E2M1FN) {
        %sum = arith.addf %accumulator, %value : f4E2M1FN
        nv_tensor_ir.yield %sum : f4E2M1FN
      } : tensor<2x4xf4E2M1FN> -> tensor<2x1xf4E2M1FN>
      return
    }
  }
}

// -----

module {
  gpu.module @kernels {
    // expected-error @+1 {{failed to verify 'elementType'}}
    func.func @unsupported_scalar_type(%value: f80) attributes {gpu.kernel} {
      return
    }
  }
}

// -----

module {
  gpu.module @kernels {
    func.func @concat_invalid_intermediate() attributes {gpu.kernel} {
      %first = nv_tensor_ir.constant dense<1.0> : tensor<2xf32>
      %second = nv_tensor_ir.constant dense<2.0> : tensor<4xf32>
      %third = nv_tensor_ir.constant dense<3.0> : tensor<2xf32>
      // The source types are valid, but every order-preserving join needs a
      // six-element tile.
      // expected-error @+2 {{staged concatenate requires inputs that join pairwise with equal extents along dimension 0}}
      // expected-error @+1 {{failed to legalize operation 'nv_tensor_ir.concatenate'}}
      %result = nv_tensor_ir.concatenate %first, %second, %third dimension = 0
          : (tensor<2xf32>, tensor<4xf32>, tensor<2xf32>) -> tensor<8xf32>
      return
    }
  }
}
