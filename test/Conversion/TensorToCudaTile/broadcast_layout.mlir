// RUN: tensor_ir-opt --layout-propagation-pipeline -split-input-file %s | FileCheck %s

// The broadcast dimension is loaded at rank one and reshaped back.
// CHECK-LABEL: entry @broadcast_one_dimension
// CHECK: %[[TVIEW1:.*]] = make_tensor_view {{.*}}, shape = [32], strides = [1] : tensor_view<32xf32, strides=[1]>
// CHECK: %[[PVIEW1:.*]] = make_partition_view %[[TVIEW1]] : partition_view<tile=(1), tensor_view<32xf32, strides=[1]>>
// CHECK: %[[LOAD1:.*]], {{.*}} = load_view_tko weak %[[PVIEW1]][{{[^,]*}}] : {{.*}} -> tile<1xf32>
// CHECK: %[[RESHAPE1:.*]] = reshape %[[LOAD1]] : tile<1xf32> -> tile<1x1xf32>
// CHECK: %[[TILE1:.*]] = broadcast %[[RESHAPE1]] : tile<1x1xf32> -> tile<1x32xf32>
// CHECK: %[[TVIEW2:.*]] = make_tensor_view {{.*}}, shape = [32, 32], strides = [32, 1] : tensor_view<32x32xf32, strides=[32,1]>
// CHECK: %[[PVIEW2:.*]] = make_partition_view %[[TVIEW2]] : partition_view<tile=(1x32), tensor_view<32x32xf32, strides=[32,1]>>
// CHECK: %[[TILE2:.*]], {{.*}} = load_view_tko weak %[[PVIEW2]][{{.*}}, {{.*}}]
// CHECK: %[[ADD:.*]] = addf %[[TILE1]], %[[TILE2]]  : tile<1x32xf32>
// CHECK: store_view_tko weak %[[ADD]]
module {
  nv_tensor_ir.graph @broadcast_one_dimension(
      %arg0: tensor<32x1xf32>,
      %arg1: tensor<32x32xf32>)
      -> (tensor<32x32xf32>)
      attributes {tile_size = array<i32: 1, 32>} {
    %bcast = broadcast %arg0 : tensor<32x1xf32> -> tensor<32x32xf32>
    %add = add %bcast, %arg1 : tensor<32x32xf32>
    results %add : tensor<32x32xf32>
  }
}

// -----

// A view whose dimensions are all degenerate keeps its last dimension.
// CHECK-LABEL: entry @broadcast_two_dimensions
// CHECK: %[[ZERO:.*]] = constant <i32: 0> : tile<i32>
// CHECK: %[[TVIEW1:.*]] = make_tensor_view {{.*}}, shape = [1], strides = [1] : tensor_view<1xf32, strides=[1]>
// CHECK: %[[PVIEW1:.*]] = make_partition_view %[[TVIEW1]] : partition_view<tile=(1), tensor_view<1xf32, strides=[1]>>
// CHECK: %[[LOAD1:.*]], {{.*}} = load_view_tko weak %[[PVIEW1]][%[[ZERO]]]
// CHECK: %[[RESHAPE1:.*]] = reshape %[[LOAD1]] : tile<1xf32> -> tile<1x1xf32>
// CHECK: %[[TILE1:.*]] = broadcast %[[RESHAPE1]] : tile<1x1xf32> -> tile<32x1xf32>
// CHECK: %[[TVIEW2:.*]] = make_tensor_view {{.*}}, shape = [32, 32], strides = [1, 32] : tensor_view<32x32xf32, strides=[1,32]>
// CHECK: %[[PVIEW2:.*]] = make_partition_view %[[TVIEW2]] : partition_view<tile=(32x1), tensor_view<32x32xf32, strides=[1,32]>>
// CHECK: %[[TILE2:.*]], {{.*}} = load_view_tko weak %[[PVIEW2]][{{.*}}, {{.*}}]
// CHECK: %[[ADD:.*]] = addf %[[TILE1]], %[[TILE2]]  : tile<32x1xf32>
// CHECK: store_view_tko weak %[[ADD]]
module {
  nv_tensor_ir.graph @broadcast_two_dimensions(
      %arg0: tensor<1x1xf32>,
      %arg1: tensor<32x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 32]>})
      -> (tensor<32x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 32]>})
      attributes {tile_size = array<i32: 32, 1>} {
    %bcast = broadcast %arg0 : tensor<1x1xf32> -> tensor<32x32xf32>
    %add = add %bcast, %arg1 : tensor<32x32xf32>
    results %add : tensor<32x32xf32>
  }
}

// -----

// CHECK-LABEL: entry @broadcast_two_dimensions_col_major_output
// CHECK: %[[ZERO:.*]] = constant <i32: 0> : tile<i32>
// CHECK: %[[TVIEW1:.*]] = make_tensor_view {{.*}}, shape = [1], strides = [1] : tensor_view<1xf32, strides=[1]>
// CHECK: %[[PVIEW1:.*]] = make_partition_view %[[TVIEW1]] : partition_view<tile=(1), tensor_view<1xf32, strides=[1]>>
// CHECK: %[[LOAD1:.*]], {{.*}} = load_view_tko weak %[[PVIEW1]][%[[ZERO]]]
// CHECK: %[[TILE1:.*]] = broadcast %[[LOAD1]] : tile<1xf32> -> tile<32xf32>
// CHECK: %[[TVIEW2:.*]] = make_tensor_view {{.*}}, shape = [1024], strides = [1] : tensor_view<1024xf32, strides=[1]>
// CHECK: %[[PVIEW2:.*]] = make_partition_view %[[TVIEW2]] : partition_view<tile=(32), tensor_view<1024xf32, strides=[1]>>
// CHECK: %[[TILE2:.*]], {{.*}} = load_view_tko weak %[[PVIEW2]][{{.*}}]
// CHECK: %[[ADD:.*]] = addf %[[TILE1]], %[[TILE2]]  : tile<32xf32>
// CHECK: store_view_tko weak %[[ADD]]
nv_tensor_ir.graph @broadcast_two_dimensions_col_major_output(
    %arg0: tensor<1x1xf32>,
    %arg1: tensor<32x32xf32>)
    -> (tensor<32x32xf32>)
    attributes {tile_size = array<i32: 32>} {
  %bcast = broadcast %arg0 : tensor<1x1xf32> -> tensor<32x32xf32>
  %add = add %bcast, %arg1 : tensor<32x32xf32>
  results %add : tensor<32x32xf32>
}

// -----

// Both broadcasts read the same rank-one view of the input. The collapsed
// broadcast dimension never reaches a view, so the innermost dimension stays
// the only contiguous one for downstream copy-atom selection.
// CHECK-LABEL: entry @broadcast_same_input
// CHECK: %[[ZERO:.*]] = constant <i32: 0> : tile<i32>
// CHECK: %[[TVIEW1:.*]] = make_tensor_view {{.*}}, shape = [16], strides = [1] : tensor_view<16xf32, strides=[1]>
// CHECK: %[[PVIEW1:.*]] = make_partition_view %[[TVIEW1]] : partition_view<tile=(1), tensor_view<16xf32, strides=[1]>>
// CHECK: %[[LOAD1:.*]], {{.*}} = load_view_tko weak %[[PVIEW1]][{{[^,]*}}] : {{.*}} -> tile<1xf32>
// CHECK: %[[RESHAPE1:.*]] = reshape %[[LOAD1]] : tile<1xf32> -> tile<1x1xf32>
// CHECK: %[[TILE1:.*]] = broadcast %[[RESHAPE1]] : tile<1x1xf32> -> tile<1x16xf32>
// CHECK: %[[PVIEW2:.*]] = make_partition_view %[[TVIEW1]] : partition_view<tile=(16), tensor_view<16xf32, strides=[1]>>
// CHECK: %[[LOAD2:.*]], {{.*}} = load_view_tko weak %[[PVIEW2]][%[[ZERO]]]
// CHECK: %[[TILE2:.*]] = reshape %[[LOAD2]] : tile<16xf32> -> tile<1x16xf32>
// CHECK: %[[ADD:.*]] = addf %[[TILE1]], %[[TILE2]] : tile<1x16xf32>
// CHECK: store_view_tko weak %[[ADD]]
module {
  nv_tensor_ir.graph @broadcast_same_input(
      %arg0: tensor<16xf32>)
      -> (tensor<16x16xf32>)
      attributes {tile_size = array<i32: 1, 16>} {
    %r1 = reshape %arg0 : tensor<16xf32> -> tensor<16x1xf32>
    %r2 = reshape %arg0 : tensor<16xf32> -> tensor<1x16xf32>
    %b1 = broadcast %r1 : tensor<16x1xf32> -> tensor<16x16xf32>
    %b2 = broadcast %r2 : tensor<1x16xf32> -> tensor<16x16xf32>
    %add = add %b1, %b2 : tensor<16x16xf32>
    results %add : tensor<16x16xf32>
  }
}

// -----

// CHECK-LABEL: entry @broadcast_static_scale_to_dynamic_rows(
// CHECK-SAME: %[[SCALE_PTR:[^, ]+]]: tile<ptr<f32>>
// CHECK: %[[ZERO:.*]] = constant <i32: 0> : tile<i32>
// CHECK: %[[SCALE_VIEW:.*]] = make_tensor_view %[[SCALE_PTR]], shape = [32], strides = [1] : tensor_view<32xf32, strides=[1]>
// CHECK: %[[SCALE_PARTITION:.*]] = make_partition_view %[[SCALE_VIEW]] : partition_view<tile=(32), tensor_view<32xf32, strides=[1]>>
// CHECK: %[[SCALE_TILE:.*]], {{.*}} = load_view_tko weak %[[SCALE_PARTITION]][%[[ZERO]]]
// CHECK: %[[SCALE_RESHAPE:.*]] = reshape %[[SCALE_TILE]] : tile<32xf32> -> tile<1x32xf32>
// CHECK: %[[BROADCAST:.*]] = broadcast %[[SCALE_RESHAPE]] : tile<1x32xf32> -> tile<4x32xf32>
// CHECK: %[[RESULT:.*]] = mulf {{.*}}, %[[BROADCAST]] : tile<4x32xf32>
// CHECK: store_view_tko weak %[[RESULT]]
module {
  nv_tensor_ir.graph @broadcast_static_scale_to_dynamic_rows(
      %scale: tensor<1x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [32, 1]>},
      %input: tensor<?x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [32, 1]>})
      -> (tensor<?x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [32, 1]>})
      attributes {tile_size = array<i32: 4, 32>} {
    %rows = dim %input dimension = 0 : tensor<?x32xf32>
    %scale_broadcasted = broadcast %scale dynamic_dims(%rows)
        : tensor<1x32xf32> -> tensor<?x32xf32>
    %result = mul %input, %scale_broadcasted : tensor<?x32xf32>
    results %result : tensor<?x32xf32>
  }
}

// -----

// Unit dimensions of the boundary tensors never reach a view: the 5-D tensors
// use 3-D views with a unit-stride innermost dimension, and the broadcast
// operand loads its 2-D tile before reshaping in the broadcast dimension.
// CHECK-LABEL: entry @broadcast_into_trailing_unit_dims(
// CHECK-SAME: %[[BIAS_PTR:[^:]+]]: tile<ptr<bf16>>, %[[INPUT_PTR:[^:]+]]: tile<ptr<bf16>>, %[[OUTPUT_PTR:[^:]+]]: tile<ptr<bf16>>)
// CHECK: %[[INPUT_VIEW:.*]] = make_tensor_view %[[INPUT_PTR]], shape = [4, 64, 64], strides = [4096, 64, 1]
// CHECK: %[[INPUT_PARTITION:.*]] = make_partition_view %[[INPUT_VIEW]] : partition_view<tile=(4x2x32),
// CHECK: %[[INPUT:.*]], %{{.*}} = load_view_tko weak %[[INPUT_PARTITION]]{{.*}} -> tile<4x2x32xbf16>
// CHECK: %[[BIAS_VIEW:.*]] = make_tensor_view %[[BIAS_PTR]], shape = [4, 64], strides = [64, 1]
// CHECK: %[[BIAS_PARTITION:.*]] = make_partition_view %[[BIAS_VIEW]] : partition_view<tile=(4x32),
// CHECK: %[[BIAS:.*]], %{{.*}} = load_view_tko weak %[[BIAS_PARTITION]]{{.*}} -> tile<4x32xbf16>
// CHECK: %[[BIAS_ROWS:.*]] = reshape %[[BIAS]] : tile<4x32xbf16> -> tile<4x1x32xbf16>
// CHECK: %[[BROADCAST:.*]] = broadcast %[[BIAS_ROWS]] : tile<4x1x32xbf16> -> tile<4x2x32xbf16>
// CHECK: %[[RESULT:.*]] = subf %[[INPUT]], %[[BROADCAST]]
// CHECK: %[[OUTPUT_VIEW:.*]] = make_tensor_view %[[OUTPUT_PTR]], shape = [4, 64, 64], strides = [4096, 64, 1]
// CHECK: %[[OUTPUT_PARTITION:.*]] = make_partition_view %[[OUTPUT_VIEW]]
// CHECK: store_view_tko weak %[[RESULT]], %[[OUTPUT_PARTITION]]{{.*}} : tile<4x2x32xbf16>
module {
  nv_tensor_ir.graph @broadcast_into_trailing_unit_dims(
      %bias: tensor<4x64xbf16>,
      %input: tensor<1x4x64x64x1xbf16>)
      -> (tensor<1x4x64x64x1xbf16>)
      attributes {tile_size = array<i32: 4, 2, 32>} {
    %expanded = reshape %bias : tensor<4x64xbf16> -> tensor<1x4x1x64x1xbf16>
    %broadcast = broadcast %expanded : tensor<1x4x1x64x1xbf16> -> tensor<1x4x64x64x1xbf16>
    %sub = sub %input, %broadcast : tensor<1x4x64x64x1xbf16>
    results %sub : tensor<1x4x64x64x1xbf16>
  }
}
