// RUN: tensor_ir-opt -materialize-default-strides -tir-bufferize \
// RUN:   -tir-normalize -tile-analyzer -tile-selection %s | FileCheck %s
// RUN: tensor_ir-opt -materialize-default-strides -tir-bufferize -test-layout-normalization \
// RUN:   %s -o /dev/null | FileCheck %s --check-prefix=VIEWS

// The compact result projects the D dimension of the shared iteration space.
// Tile analysis must keep all of D in one CTA so exactly one tile owns each
// physical inv_rms value.
// CHECK-LABEL: func.func @rmsnorm_auto_tile_dispatch
// CHECK: compute({{.*}}) <tile_size = [2, 16]>
// VIEWS-LABEL: layout normalization for @rmsnorm_auto_tile
// VIEWS: result 0 view = tensor_source<arg1, 0, "(64,16):(16,1)">
// VIEWS: result 1 view = tensor_source<arg2, 0, "(64,16):(1,0)">
nv_tensor_ir.graph @rmsnorm_auto_tile(
    %x: tensor<64x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>}
    ) -> (tensor<64x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>},
          tensor<64x1xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 1]>}) {
  %sq = mul %x, %x : tensor<64x16xf32>
  %sum = reduce(%sq)<dimensions = [1], reduction_mode = <add>>
      : tensor<64x16xf32> -> tensor<64x1xf32>
  %wide = broadcast %sum : tensor<64x1xf32> -> tensor<64x16xf32>
  %y = mul %x, %wide : tensor<64x16xf32>
  results %y, %sum : tensor<64x16xf32>, tensor<64x1xf32>
}

// The fixed full-coverage constraint is not capped by the analyzer's ordinary
// fallback extent. A realistic larger D still selects one root tile over all
// of D; reduction lowering may iterate over smaller child tiles later.
// CHECK-LABEL: func.func @rmsnorm_large_auto_tile_dispatch
// CHECK: compute({{.*}}) <tile_size = [1, 512]>
nv_tensor_ir.graph @rmsnorm_large_auto_tile(
    %x: tensor<8x512xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [512, 1]>}
    ) -> (tensor<8x512xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [512, 1]>},
          tensor<8x1xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 1]>}) {
  %sq = mul %x, %x : tensor<8x512xf32>
  %sum = reduce(%sq)<dimensions = [1], reduction_mode = <add>>
      : tensor<8x512xf32> -> tensor<8x1xf32>
  %wide = broadcast %sum : tensor<8x1xf32> -> tensor<8x512xf32>
  %y = mul %x, %wide : tensor<8x512xf32>
  results %y, %sum : tensor<8x512xf32>, tensor<8x1xf32>
}

// A projected extent that is not a power of two is covered by the next power
// of two: tiles are powers of two and the padded tail of the load is zero, so
// the reduction is unaffected and the store is masked.
// CHECK-LABEL: func.func @rmsnorm_non_power_of_two_auto_tile_dispatch
// CHECK: compute({{.*}}) <tile_size = [1, 1024]>
nv_tensor_ir.graph @rmsnorm_non_power_of_two_auto_tile(
    %x: tensor<64x640xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [640, 1]>}
    ) -> (tensor<64x640xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [640, 1]>},
          tensor<64x1xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 1]>}) {
  %sq = mul %x, %x : tensor<64x640xf32>
  %sum = reduce(%sq)<dimensions = [1], reduction_mode = <add>>
      : tensor<64x640xf32> -> tensor<64x1xf32>
  %wide = broadcast %sum : tensor<64x1xf32> -> tensor<64x640xf32>
  %y = mul %x, %wide : tensor<64x640xf32>
  results %y, %sum : tensor<64x640xf32>, tensor<64x1xf32>
}
