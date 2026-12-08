// RUN: tensor_ir-opt -materialize-default-strides -tir-bufferize \
// RUN:   -tir-normalize -tile-analyzer -tile-selection \
// RUN:   -verify-diagnostics=only-expected %s

// expected-error @+1 {{tile shape [2, 8] partitions result-projected iteration-space dimension 1; expected tile size of at least 16}}
nv_tensor_ir.graph @partitioned_projected_result(
    %x: tensor<64x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>}
    ) -> (tensor<64x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>},
          tensor<64x1xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 1]>})
    attributes {tile_size = array<i32: 2, 8>} {
  %sq = mul %x, %x : tensor<64x16xf32>
  %sum = reduce(%sq)<dimensions = [1], reduction_mode = <add>>
      : tensor<64x16xf32> -> tensor<64x1xf32>
  %wide = broadcast %sum : tensor<64x1xf32> -> tensor<64x16xf32>
  %y = mul %x, %wide : tensor<64x16xf32>
  results %y, %sum : tensor<64x16xf32>, tensor<64x1xf32>
}

// -----

// A tile smaller than the next power of two of a non-power-of-two projected
// extent still partitions the dimension.
// expected-error @+1 {{tile shape [2, 512] partitions result-projected iteration-space dimension 1; expected tile size of at least 1024}}
nv_tensor_ir.graph @partitioned_non_power_of_two_projected_result(
    %x: tensor<64x640xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [640, 1]>}
    ) -> (tensor<64x640xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [640, 1]>},
          tensor<64x1xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 1]>})
    attributes {tile_size = array<i32: 2, 512>} {
  %sq = mul %x, %x : tensor<64x640xf32>
  %sum = reduce(%sq)<dimensions = [1], reduction_mode = <add>>
      : tensor<64x640xf32> -> tensor<64x1xf32>
  %wide = broadcast %sum : tensor<64x1xf32> -> tensor<64x640xf32>
  %y = mul %x, %wide : tensor<64x640xf32>
  results %y, %sum : tensor<64x640xf32>, tensor<64x1xf32>
}
