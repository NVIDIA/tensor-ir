// RUN: tensor_ir-opt %s --split-input-file --tir-resolve-dim-queries --verify-diagnostics

nv_tensor_ir.graph @unknown_extent(%scalar: f32) -> tensor<?xf32> {
  %unknown = iota dimension = 0 : tensor<?xsi32>
  // expected-error @below {{cannot express dimension 0 using graph arguments}}
  %size = dim %unknown dimension = 0 : tensor<?xsi32>
  %result = splat %scalar dynamic_dims(%size) : tensor<?xf32>
  results %result : tensor<?xf32>
}

// -----

nv_tensor_ir.graph @unknown_region_extent(%initial: tensor<8xf32>, %values: tensor<2x8xf32>)
    -> tensor<8xf32> {
  %final = scan_slice (%initial, %values)
      <scan_dimensions = [0], output_dimensions = []> : (tensor<8xf32>, tensor<2x8xf32>) {
    ^bb0(%carry: tensor<8xf32>, %value: tensor<8xf32>):
      %unknown = iota dimension = 0 : tensor<?xsi32>
      // expected-error @below {{cannot express dimension 0 as a constant in an isolated region}}
      %size = dim %unknown dimension = 0 : tensor<?xsi32>
      %bias = iota dimension = 0 dynamic_dims(%size) : tensor<?xf32>
      %next = add %carry, %value : tensor<8xf32>
      yield %next : tensor<8xf32>
  }
  results %final : tensor<8xf32>
}
