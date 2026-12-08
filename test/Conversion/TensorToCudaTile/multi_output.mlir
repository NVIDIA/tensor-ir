// RUN: tensor_ir-opt -layout-propagation-pipeline -split-input-file %s | FileCheck %s

// RMSNorm forward training uses one full result and one projected result. The
// reduction value is broadcast for y, and the projected statistic stores the
// [T_R] reduction tile through a view without its unit dimension.
// CHECK-LABEL: entry @rmsnorm_fwd_train(
// CHECK-SAME: %{{.+}}: tile<ptr<f32>>, %{{.+}}: tile<ptr<f32>>, %[[Y_PTR:.+]]: tile<ptr<f32>>, %[[STAT_PTR:.+]]: tile<ptr<f32>>)
// CHECK-DAG: %[[ZERO:.+]] = constant <i32: 0>
// CHECK: %[[ROW:.+]], %{{.+}}, %{{.+}} = get_tile_block_id
// CHECK: %[[SUM:.+]] = reduce {{.*}} dim=1 {{.*}} : tile<32x16xf32> -> tile<32xf32>
// CHECK: %[[REDUCE:.+]] = reshape %[[SUM]] : tile<32xf32> -> tile<32x1xf32>
// CHECK: %[[BCAST:.+]] = broadcast %[[REDUCE]] : tile<32x1xf32> -> tile<32x16xf32>
// CHECK: %[[Y_RESULT:.+]] = mulf {{.*}}, %[[BCAST]] : tile<32x16xf32>
// CHECK: %[[Y_VIEW:.+]] = make_tensor_view %[[Y_PTR]], shape = [64, 16], strides = [16, 1]
// CHECK: %[[Y_PART:.+]] = make_partition_view %[[Y_VIEW]]
// CHECK: store_view_tko weak %[[Y_RESULT]], %[[Y_PART]][%[[ROW]], %[[ZERO]]] : tile<32x16xf32>
// CHECK: %[[S_VIEW:.+]] = make_tensor_view %[[STAT_PTR]], shape = [64], strides = [1]
// CHECK: %[[S_PART:.+]] = make_partition_view %[[S_VIEW]]
// CHECK: store_view_tko weak %[[SUM]], %[[S_PART]][%[[ROW]]] : tile<32xf32>
nv_tensor_ir.graph @rmsnorm_fwd_train(
    %x: tensor<64x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>},
    %scale: tensor<16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1]>}
    ) -> (tensor<64x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>},
          tensor<64x1xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 1]>})
    attributes {tile_size = array<i32: 32, 16>} {
  %sq = mul %x, %x : tensor<64x16xf32>
  %sum = reduce(%sq)<dimensions = [1], reduction_mode = <add>>
      : tensor<64x16xf32> -> tensor<64x1xf32>
  %wide = broadcast %sum : tensor<64x1xf32> -> tensor<64x16xf32>
  %scale_row = reshape %scale : tensor<16xf32> -> tensor<1x16xf32>
  %scale_wide = broadcast %scale_row
      : tensor<1x16xf32> -> tensor<64x16xf32>
  %scaled = mul %x, %scale_wide : tensor<64x16xf32>
  %y = mul %scaled, %wide : tensor<64x16xf32>
  results %y, %sum : tensor<64x16xf32>, tensor<64x1xf32>
}

// -----

// ABI result order does not change the computation. Reversing the two results
// retains the same computation tile and only reverses the two store
// destinations.
// CHECK-LABEL: entry @rmsnorm_fwd_train_reversed(
// CHECK-SAME: %{{.+}}: tile<ptr<f32>>, %{{.+}}: tile<ptr<f32>>, %[[RSTAT_PTR:.+]]: tile<ptr<f32>>, %[[RY_PTR:.+]]: tile<ptr<f32>>)
// CHECK-DAG: %[[ZERO:.+]] = constant <i32: 0>
// CHECK: %[[ROW:.+]], %{{.+}}, %{{.+}} = get_tile_block_id
// CHECK: %[[SUM:.+]] = reduce {{.*}} dim=1 {{.*}} : tile<32x16xf32> -> tile<32xf32>
// CHECK: %[[REDUCE:.+]] = reshape %[[SUM]] : tile<32xf32> -> tile<32x1xf32>
// CHECK: %[[RS_VIEW:.+]] = make_tensor_view %[[RSTAT_PTR]], shape = [64], strides = [1]
// CHECK: %[[RS_PART:.+]] = make_partition_view %[[RS_VIEW]]
// CHECK: store_view_tko weak %[[SUM]], %[[RS_PART]][%[[ROW]]] : tile<32xf32>
// CHECK: %[[BCAST:.+]] = broadcast %[[REDUCE]] : tile<32x1xf32> -> tile<32x16xf32>
// CHECK: %[[RY_RESULT:.+]] = mulf {{.*}}, %[[BCAST]] : tile<32x16xf32>
// CHECK: %[[RY_VIEW:.+]] = make_tensor_view %[[RY_PTR]], shape = [64, 16], strides = [16, 1]
// CHECK: %[[RY_PART:.+]] = make_partition_view %[[RY_VIEW]]
// CHECK: store_view_tko weak %[[RY_RESULT]], %[[RY_PART]][%[[ROW]], %[[ZERO]]] : tile<32x16xf32>
nv_tensor_ir.graph @rmsnorm_fwd_train_reversed(
    %x: tensor<64x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>},
    %scale: tensor<16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1]>}
    ) -> (tensor<64x1xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 1]>},
          tensor<64x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>})
    attributes {tile_size = array<i32: 32, 16>} {
  %sq = mul %x, %x : tensor<64x16xf32>
  %sum = reduce(%sq)<dimensions = [1], reduction_mode = <add>>
      : tensor<64x16xf32> -> tensor<64x1xf32>
  %wide = broadcast %sum : tensor<64x1xf32> -> tensor<64x16xf32>
  %scale_row = reshape %scale : tensor<16xf32> -> tensor<1x16xf32>
  %scale_wide = broadcast %scale_row
      : tensor<1x16xf32> -> tensor<64x16xf32>
  %scaled = mul %x, %scale_wide : tensor<64x16xf32>
  %y = mul %scaled, %wide : tensor<64x16xf32>
  results %sum, %y : tensor<64x1xf32>, tensor<64x16xf32>
}

// -----

// A compact reduction result can be transposed at the graph ABI. The
// destination view undoes the transpose, which only moves a unit dimension, so
// the [T_R] reduction tile stores directly into a contiguous view.
// CHECK-LABEL: entry @rmsnorm_fwd_train_transposed_statistic(
// CHECK-SAME: %{{.+}}: tile<ptr<f32>>, %{{.+}}: tile<ptr<f32>>, %[[TY_PTR:.+]]: tile<ptr<f32>>, %[[TR_PTR:.+]]: tile<ptr<f32>>)
// CHECK-DAG: %[[ZERO:.+]] = constant <i32: 0>
// CHECK: %[[ROW:.+]], %{{.+}}, %{{.+}} = get_tile_block_id
// CHECK: %[[SUM:.+]] = reduce {{.*}} dim=1 {{.*}} : tile<32x16xf32> -> tile<32xf32>
// CHECK: %[[REDUCE:.+]] = reshape %[[SUM]] : tile<32xf32> -> tile<32x1xf32>
// CHECK: %[[BCAST:.+]] = broadcast %[[REDUCE]] : tile<32x1xf32> -> tile<32x16xf32>
// CHECK: %[[TY_RESULT:.+]] = mulf {{.*}}, %[[BCAST]] : tile<32x16xf32>
// CHECK: %[[TY_VIEW:.+]] = make_tensor_view %[[TY_PTR]], shape = [64, 16], strides = [16, 1]
// CHECK: %[[TY_PART:.+]] = make_partition_view %[[TY_VIEW]]
// CHECK: store_view_tko weak %[[TY_RESULT]], %[[TY_PART]][%[[ROW]], %[[ZERO]]] : tile<32x16xf32>
// CHECK: %[[TR_VIEW:.+]] = make_tensor_view %[[TR_PTR]], shape = [64], strides = [1]
// CHECK: %[[TR_PART:.+]] = make_partition_view %[[TR_VIEW]] : partition_view<tile=(32), tensor_view<64xf32, strides=[1]>>
// CHECK: store_view_tko weak %[[SUM]], %[[TR_PART]][%[[ROW]]] : tile<32xf32>
// CHECK-NOT: = transpose
nv_tensor_ir.graph @rmsnorm_fwd_train_transposed_statistic(
    %x: tensor<64x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>},
    %scale: tensor<16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1]>}
    ) -> (tensor<64x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>},
          tensor<1x64xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 1]>})
    attributes {tile_size = array<i32: 32, 16>} {
  %sq = mul %x, %x : tensor<64x16xf32>
  %sum = reduce(%sq)<dimensions = [1], reduction_mode = <add>>
      : tensor<64x16xf32> -> tensor<64x1xf32>
  %wide = broadcast %sum : tensor<64x1xf32> -> tensor<64x16xf32>
  %scale_row = reshape %scale : tensor<16xf32> -> tensor<1x16xf32>
  %scale_wide = broadcast %scale_row
      : tensor<1x16xf32> -> tensor<64x16xf32>
  %scaled = mul %x, %scale_wide : tensor<64x16xf32>
  %y = mul %scaled, %wide : tensor<64x16xf32>
  %tr = transpose %sum permutation = [1, 0]
      : tensor<64x1xf32> -> tensor<1x64xf32>
  results %y, %tr : tensor<64x16xf32>, tensor<1x64xf32>
}

// -----

// The projected statistic store is independent of ABI result order.
// CHECK-LABEL: entry @transposed_statistic_reversed(
// CHECK-SAME: %{{.+}}: tile<ptr<f32>>, %[[REV_TR_PTR:.+]]: tile<ptr<f32>>, %[[REV_Y_PTR:.+]]: tile<ptr<f32>>)
// CHECK-DAG: %[[REV_ZERO:.+]] = constant <i32: 0>
// CHECK: %[[REV_ROW:.+]], %{{.+}}, %{{.+}} = get_tile_block_id
// CHECK: %[[REV_SUM:.+]] = reduce {{.*}} dim=1 {{.*}} : tile<32x16xf32> -> tile<32xf32>
// CHECK: %[[REV_REDUCE:.+]] = reshape %[[REV_SUM]] : tile<32xf32> -> tile<32x1xf32>
// CHECK: %[[REV_TR_VIEW:.+]] = make_tensor_view %[[REV_TR_PTR]], shape = [64], strides = [1]
// CHECK: %[[REV_TR_PART:.+]] = make_partition_view %[[REV_TR_VIEW]]
// CHECK: store_view_tko weak %[[REV_SUM]], %[[REV_TR_PART]][%[[REV_ROW]]] : tile<32xf32>
// CHECK: %[[REV_BCAST:.+]] = broadcast %[[REV_REDUCE]] : tile<32x1xf32> -> tile<32x16xf32>
// CHECK: %[[REV_Y_RESULT:.+]] = mulf {{.*}}, %[[REV_BCAST]] : tile<32x16xf32>
// CHECK: %[[REV_Y_VIEW:.+]] = make_tensor_view %[[REV_Y_PTR]], shape = [64, 16], strides = [16, 1]
// CHECK: %[[REV_Y_PART:.+]] = make_partition_view %[[REV_Y_VIEW]]
// CHECK: store_view_tko weak %[[REV_Y_RESULT]], %[[REV_Y_PART]][%[[REV_ROW]], %[[REV_ZERO]]] : tile<32x16xf32>
// CHECK-NOT: = transpose
nv_tensor_ir.graph @transposed_statistic_reversed(
    %x: tensor<64x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>}
    ) -> (tensor<1x64xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 1]>},
          tensor<64x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>})
    attributes {tile_size = array<i32: 32, 16>} {
  %sum = reduce(%x)<dimensions = [1], reduction_mode = <add>>
      : tensor<64x16xf32> -> tensor<64x1xf32>
  %wide = broadcast %sum : tensor<64x1xf32> -> tensor<64x16xf32>
  %y = mul %x, %wide : tensor<64x16xf32>
  %tr = transpose %sum permutation = [1, 0]
      : tensor<64x1xf32> -> tensor<1x64xf32>
  results %tr, %y : tensor<1x64xf32>, tensor<64x16xf32>
}

// -----

// Equal extents must not let shape-only broadcast attach the compact statistic
// to the wrong axis. The explicit transpose maps reduction row R to the
// contiguous physical output dimension.
// CHECK-LABEL: entry @transposed_statistic_equal_extents(
// CHECK-SAME: %{{.+}}: tile<ptr<f32>>, %[[EQ_Y_PTR:.+]]: tile<ptr<f32>>, %[[EQ_TR_PTR:.+]]: tile<ptr<f32>>)
// CHECK-DAG: %[[EQ_ZERO:.+]] = constant <i32: 0>
// CHECK: %[[EQ_ROW:.+]], %{{.+}}, %{{.+}} = get_tile_block_id
// CHECK: %[[EQ_SUM:.+]] = reduce {{.*}} dim=1 {{.*}} : tile<8x16xf32> -> tile<8xf32>
// CHECK: %[[EQ_REDUCE:.+]] = reshape %[[EQ_SUM]] : tile<8xf32> -> tile<8x1xf32>
// CHECK: %[[EQ_BCAST:.+]] = broadcast %[[EQ_REDUCE]] : tile<8x1xf32> -> tile<8x16xf32>
// CHECK: %[[EQ_Y_RESULT:.+]] = mulf {{.*}}, %[[EQ_BCAST]] : tile<8x16xf32>
// CHECK: %[[EQ_Y_VIEW:.+]] = make_tensor_view %[[EQ_Y_PTR]], shape = [16, 16], strides = [16, 1]
// CHECK: %[[EQ_Y_PART:.+]] = make_partition_view %[[EQ_Y_VIEW]]
// CHECK: store_view_tko weak %[[EQ_Y_RESULT]], %[[EQ_Y_PART]][%[[EQ_ROW]], %[[EQ_ZERO]]] : tile<8x16xf32>
// CHECK: %[[EQ_VIEW:.+]] = make_tensor_view %[[EQ_TR_PTR]], shape = [16], strides = [1]
// CHECK: %[[EQ_PART:.+]] = make_partition_view %[[EQ_VIEW]]
// CHECK: store_view_tko weak %[[EQ_SUM]], %[[EQ_PART]][%[[EQ_ROW]]] : tile<8xf32>
// CHECK-NOT: = transpose
nv_tensor_ir.graph @transposed_statistic_equal_extents(
    %x: tensor<16x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>}
    ) -> (tensor<16x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>},
          tensor<1x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 1]>})
    attributes {tile_size = array<i32: 8, 16>} {
  %sum = reduce(%x)<dimensions = [1], reduction_mode = <add>>
      : tensor<16x16xf32> -> tensor<16x1xf32>
  %wide = broadcast %sum : tensor<16x1xf32> -> tensor<16x16xf32>
  %y = mul %x, %wide : tensor<16x16xf32>
  %tr = transpose %sum permutation = [1, 0]
      : tensor<16x1xf32> -> tensor<1x16xf32>
  results %y, %tr : tensor<16x16xf32>, tensor<1x16xf32>
}

// -----

// A compact terminal reshape has the same equal-extent ambiguity as a
// transpose. The destination view follows the reshape back to [R,1] and drops
// its unit dimension, so the reduction tile stores directly.
// CHECK-LABEL: entry @reshaped_statistic_equal_extents(
// CHECK-SAME: %{{.+}}: tile<ptr<f32>>, %[[ER_Y_PTR:.+]]: tile<ptr<f32>>, %[[EQ_RESHAPE_PTR:.+]]: tile<ptr<f32>>)
// CHECK-DAG: %[[EQ_RESHAPE_ZERO:.+]] = constant <i32: 0>
// CHECK: %[[EQ_RESHAPE_ROW:.+]], %{{.+}}, %{{.+}} = get_tile_block_id
// CHECK: %[[EQ_RESHAPE_SUM:.+]] = reduce {{.*}} dim=1 {{.*}} : tile<8x16xf32> -> tile<8xf32>
// CHECK: %[[EQ_RESHAPE_REDUCE:.+]] = reshape %[[EQ_RESHAPE_SUM]] : tile<8xf32> -> tile<8x1xf32>
// CHECK: %[[EQ_RESHAPE_BCAST:.+]] = broadcast %[[EQ_RESHAPE_REDUCE]] : tile<8x1xf32> -> tile<8x16xf32>
// CHECK: %[[ER_Y_RESULT:.+]] = mulf {{.*}}, %[[EQ_RESHAPE_BCAST]] : tile<8x16xf32>
// CHECK: %[[ER_Y_VIEW:.+]] = make_tensor_view %[[ER_Y_PTR]], shape = [16, 16], strides = [16, 1]
// CHECK: %[[ER_Y_PART:.+]] = make_partition_view %[[ER_Y_VIEW]]
// CHECK: store_view_tko weak %[[ER_Y_RESULT]], %[[ER_Y_PART]][%[[EQ_RESHAPE_ROW]], %[[EQ_RESHAPE_ZERO]]] : tile<8x16xf32>
// CHECK: %[[EQ_RESHAPE_VIEW:.+]] = make_tensor_view %[[EQ_RESHAPE_PTR]], shape = [16], strides = [1]
// CHECK: %[[ER_PART:.+]] = make_partition_view %[[EQ_RESHAPE_VIEW]]
// CHECK: store_view_tko weak %[[EQ_RESHAPE_SUM]], %[[ER_PART]][%[[EQ_RESHAPE_ROW]]] : tile<8xf32>
nv_tensor_ir.graph @reshaped_statistic_equal_extents(
    %x: tensor<16x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>}
    ) -> (tensor<16x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>},
          tensor<1x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 1]>})
    attributes {tile_size = array<i32: 8, 16>} {
  %sum = reduce(%x)<dimensions = [1], reduction_mode = <add>>
      : tensor<16x16xf32> -> tensor<16x1xf32>
  %wide = broadcast %sum : tensor<16x1xf32> -> tensor<16x16xf32>
  %y = mul %x, %wide : tensor<16x16xf32>
  %reshaped = reshape %sum : tensor<16x1xf32> -> tensor<1x16xf32>
  results %y, %reshaped : tensor<16x16xf32>, tensor<1x16xf32>
}

// -----

// A non-self-inverse permutation verifies that the destination view applies
// the actual inverse permutation, rather than relying on the 2-D swap case.
// CHECK-LABEL: entry @transposed_statistic_3d(
// CHECK-SAME: %{{.+}}: tile<ptr<f32>>, %[[TR3_Y_PTR:.+]]: tile<ptr<f32>>, %[[TR3_PTR:.+]]: tile<ptr<f32>>)
// CHECK-DAG: %[[TR3_ZERO:.+]] = constant <i32: 0>
// CHECK-NOT: get_tile_block_id
// CHECK: %[[TR3_Y:.+]] = absf {{.*}} : tile<4x8x16xf32>
// CHECK: %[[TR3_Y_VIEW:.+]] = make_tensor_view %[[TR3_Y_PTR]], shape = [4, 8, 16], strides = [128, 16, 1]
// CHECK: %[[TR3_Y_PART:.+]] = make_partition_view %[[TR3_Y_VIEW]]
// CHECK: store_view_tko weak %[[TR3_Y]], %[[TR3_Y_PART]][%[[TR3_ZERO]], %[[TR3_ZERO]], %[[TR3_ZERO]]] : tile<4x8x16xf32>
// CHECK: %[[TR3_SUM:.+]] = reduce {{.*}} -> tile<4x16xf32>
// CHECK: %[[TR3_VIEW:.+]] = make_tensor_view %[[TR3_PTR]], shape = [4, 16], strides = [1, 4]
// CHECK: %[[TR3_S_PART:.+]] = make_partition_view %[[TR3_VIEW]]
// CHECK: store_view_tko weak %[[TR3_SUM]], %[[TR3_S_PART]][%[[TR3_ZERO]], %[[TR3_ZERO]]] : tile<4x16xf32>
// CHECK-NOT: = transpose
nv_tensor_ir.graph @transposed_statistic_3d(
    %x: tensor<4x8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [128, 16, 1]>}
    ) -> (tensor<4x8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [128, 16, 1]>},
          tensor<16x4x1xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [4, 1, 1]>})
    attributes {tile_size = array<i32: 4, 8, 16>} {
  %y = abs %x : tensor<4x8x16xf32>
  %sum = reduce(%x)<dimensions = [1], reduction_mode = <add>>
      : tensor<4x8x16xf32> -> tensor<4x1x16xf32>
  %tr = transpose %sum permutation = [2, 0, 1]
      : tensor<4x1x16xf32> -> tensor<16x4x1xf32>
  results %y, %tr : tensor<4x8x16xf32>, tensor<16x4x1xf32>
}

// -----

// The root tile covers all of D for unique inv_rms ownership, while the
// reduction child space loops over smaller T_D=128 tiles inside that CTA.
// CHECK-LABEL: entry @rmsnorm_fwd_looped_reduction(
// CHECK-SAME: %{{.+}}: tile<ptr<f32>>, %[[LOOP_Y_PTR:.+]]: tile<ptr<f32>>, %[[LOOP_STAT_PTR:.+]]: tile<ptr<f32>>)
// CHECK-DAG: %[[ZERO:.+]] = constant <i32: 0>
// CHECK: %[[ROW:.+]], %{{.+}}, %{{.+}} = get_tile_block_id
// CHECK: %[[LOOP:.+]] = for {{.*}} -> (tile<1x128xf32>)
// CHECK: %[[SUM:.+]] = reduce %[[LOOP]] dim=1 {{.*}} : tile<1x128xf32> -> tile<1xf32>
// CHECK: %[[REDUCE:.+]] = reshape %[[SUM]] : tile<1xf32> -> tile<1x1xf32>
// CHECK: %[[BCAST:.+]] = broadcast {{.*}} -> tile<1x512xf32>
// CHECK: %[[LOOP_Y_RESULT:.+]] = mulf {{.*}}, %[[BCAST]] : tile<1x512xf32>
// CHECK: %[[LOOP_Y_VIEW:.+]] = make_tensor_view %[[LOOP_Y_PTR]], shape = [8, 512], strides = [512, 1]
// CHECK: %[[LOOP_Y_PART:.+]] = make_partition_view %[[LOOP_Y_VIEW]]
// CHECK: store_view_tko weak %[[LOOP_Y_RESULT]], %[[LOOP_Y_PART]][%[[ROW]], %[[ZERO]]] : tile<1x512xf32>
// CHECK: %[[LOOP_S_VIEW:.+]] = make_tensor_view %[[LOOP_STAT_PTR]], shape = [8], strides = [1]
// CHECK: %[[LOOP_S_PART:.+]] = make_partition_view %[[LOOP_S_VIEW]]
// CHECK: store_view_tko weak %[[SUM]], %[[LOOP_S_PART]][%[[ROW]]] : tile<1xf32>
nv_tensor_ir.graph @rmsnorm_fwd_looped_reduction(
    %x: tensor<8x512xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [512, 1]>}
    ) -> (tensor<8x512xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [512, 1]>},
          tensor<8x1xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 1]>})
    attributes {tile_size = array<i32: 1, 512>} {
  %sq = mul %x, %x : tensor<8x512xf32>
  %sum = reduce(%sq)<dimensions = [1], reduction_mode = <add>>
      : tensor<8x512xf32> -> tensor<8x1xf32>
  %wide = broadcast %sum : tensor<8x1xf32> -> tensor<8x512xf32>
  %y = mul %x, %wide : tensor<8x512xf32>
  results %y, %sum : tensor<8x512xf32>, tensor<8x1xf32>
}

// -----

// RMSNorm backward kernel 1 uses explicit P and G graph dimensions. One kernel
// writes dx and stores the partial dScale reduction tile directly.
// CHECK-LABEL: entry @rmsnorm_bwd_kernel1(
// CHECK-SAME: %{{.+}}: tile<ptr<f32>>, %[[B1_DX_PTR:.+]]: tile<ptr<f32>>, %[[B1_PARTIAL_PTR:.+]]: tile<ptr<f32>>)
// CHECK-DAG: %[[ZERO:.+]] = constant <i32: 0>
// CHECK: %[[ROW:.+]], %{{.+}}, %{{.+}} = get_tile_block_id
// CHECK: %[[B1_DX_RESULT:.+]] = negf {{.*}} : tile<1x8x16xf32>
// CHECK: %[[B1_DX_VIEW:.+]] = make_tensor_view %[[B1_DX_PTR]], shape = [4, 8, 16], strides = [128, 16, 1]
// CHECK: %[[B1_DX_PART:.+]] = make_partition_view %[[B1_DX_VIEW]]
// CHECK: store_view_tko weak %[[B1_DX_RESULT]], %[[B1_DX_PART]][%[[ROW]], %[[ZERO]], %[[ZERO]]] : tile<1x8x16xf32>
// CHECK: %[[PARTIAL_SUM:.+]] = reduce {{.*}} -> tile<1x16xf32>
// CHECK: %[[B1_P_VIEW:.+]] = make_tensor_view %[[B1_PARTIAL_PTR]], shape = [4, 16], strides = [16, 1]
// CHECK: %[[B1_P_PART:.+]] = make_partition_view %[[B1_P_VIEW]]
// CHECK: store_view_tko weak %[[PARTIAL_SUM]], %[[B1_P_PART]][%[[ROW]], %[[ZERO]]] : tile<1x16xf32>
nv_tensor_ir.graph @rmsnorm_bwd_kernel1(
    %x: tensor<4x8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [128, 16, 1]>}
    ) -> (tensor<4x8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [128, 16, 1]>},
          tensor<4x1x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 16, 1]>})
    attributes {tile_size = array<i32: 1, 8, 16>} {
  %dx = neg %x : tensor<4x8x16xf32>
  %partial = reduce(%x)<dimensions = [1], reduction_mode = <add>>
      : tensor<4x8x16xf32> -> tensor<4x1x16xf32>
  results %dx, %partial : tensor<4x8x16xf32>, tensor<4x1x16xf32>
}

// -----

// RMSNorm backward kernel 2 is a separate TensorIR graph that consumes the
// explicit workspace produced by kernel 1.
// CHECK-LABEL: entry @rmsnorm_bwd_kernel2(
// CHECK-SAME: %{{.+}}: tile<ptr<f32>>, %[[DSCALE_PTR:.+]]: tile<ptr<f32>>)
// CHECK-DAG: %[[ZERO:.+]] = constant <i32: 0>
// CHECK-NOT: get_tile_block_id
// CHECK: %[[REDUCE:.+]] = reduce {{.*}} : tile<16x4xf32> -> tile<16xf32>
// CHECK: %[[DSCALE_VIEW:.+]] = make_tensor_view %[[DSCALE_PTR]], shape = [16], strides = [1]
// CHECK: %[[DSCALE_PART:.+]] = make_partition_view %[[DSCALE_VIEW]]
// CHECK: store_view_tko weak %[[REDUCE]], %[[DSCALE_PART]][%[[ZERO]]] : tile<16xf32>
nv_tensor_ir.graph @rmsnorm_bwd_kernel2(
    %partial: tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>}
    ) -> (tensor<1x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>})
    attributes {tile_size = array<i32: 16>} {
  %dscale = reduce(%partial)<dimensions = [0], reduction_mode = <add>>
      : tensor<4x16xf32> -> tensor<1x16xf32>
  results %dscale : tensor<1x16xf32>
}

// -----

// LayerNorm forward training returns y, mean, and invVar. The paired ReduceUD
// is materialized once and both of its lowered SSA results are stored.
// CHECK-LABEL: entry @layernorm_fwd_train(
// CHECK-SAME: %{{.+}}: tile<ptr<f32>>, %{{.+}}: tile<ptr<f32>>, %[[LN_Y_PTR:.+]]: tile<ptr<f32>>, %[[LN_MEAN_PTR:.+]]: tile<ptr<f32>>, %[[LN_INV_PTR:.+]]: tile<ptr<f32>>)
// CHECK-DAG: %[[ZERO:.+]] = constant <i32: 0>
// CHECK: %[[ROW:.+]], %{{.+}}, %{{.+}} = get_tile_block_id
// CHECK: %[[REDUCE:.+]]:2 = reduce {{.*}} dim=1 {{.*}} -> tile<32xf32>, tile<32xf32>
// CHECK: %[[LN_MEAN:.+]] = reshape %[[REDUCE]]#0 : tile<32xf32> -> tile<32x1xf32>
// CHECK: %[[LN_INV:.+]] = reshape %[[REDUCE]]#1 : tile<32xf32> -> tile<32x1xf32>
// CHECK: %[[LN_MEAN_BCAST:.+]] = broadcast %[[LN_MEAN]] : tile<32x1xf32> -> tile<32x16xf32>
// CHECK: %[[LN_CENTERED:.+]] = subf {{.*}}, %[[LN_MEAN_BCAST]] : tile<32x16xf32>
// CHECK: %[[LN_INV_BCAST:.+]] = broadcast %[[LN_INV]] : tile<32x1xf32> -> tile<32x16xf32>
// CHECK: %[[LN_Y_RESULT:.+]] = mulf %[[LN_CENTERED]], %[[LN_INV_BCAST]] : tile<32x16xf32>
// CHECK: %[[LN_Y_VIEW:.+]] = make_tensor_view %[[LN_Y_PTR]], shape = [64, 16], strides = [16, 1]
// CHECK: %[[LN_Y_PART:.+]] = make_partition_view %[[LN_Y_VIEW]]
// CHECK: store_view_tko weak %[[LN_Y_RESULT]], %[[LN_Y_PART]][%[[ROW]], %[[ZERO]]] : tile<32x16xf32>
// CHECK: %[[LN_MEAN_VIEW:.+]] = make_tensor_view %[[LN_MEAN_PTR]], shape = [64], strides = [1]
// CHECK: %[[LN_MEAN_PART:.+]] = make_partition_view %[[LN_MEAN_VIEW]]
// CHECK: store_view_tko weak %[[REDUCE]]#0, %[[LN_MEAN_PART]][%[[ROW]]] : tile<32xf32>
// CHECK: %[[LN_INV_VIEW:.+]] = make_tensor_view %[[LN_INV_PTR]], shape = [64], strides = [1]
// CHECK: %[[LN_INV_PART:.+]] = make_partition_view %[[LN_INV_VIEW]]
// CHECK: store_view_tko weak %[[REDUCE]]#1, %[[LN_INV_PART]][%[[ROW]]] : tile<32xf32>
nv_tensor_ir.graph @layernorm_fwd_train(
    %x: tensor<64x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>},
    %xx: tensor<64x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>}
    ) -> (tensor<64x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>},
          tensor<64x1xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 1]>},
          tensor<64x1xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 1]>})
    attributes {tile_size = array<i32: 32, 16>} {
  %sum, %sumsq = reduce_ud(%x, %xx)
      <dimensions = [1], identity = [0.0 : f32, 0.0 : f32]>
      (%acc0: f32, %acc1: f32, %val0: f32, %val1: f32) {
    %next0 = arith.addf %acc0, %val0 : f32
    %next1 = arith.addf %acc1, %val1 : f32
    nv_tensor_ir.yield %next0, %next1 : f32, f32
  } : tensor<64x16xf32>, tensor<64x16xf32>
      -> tensor<64x1xf32>, tensor<64x1xf32>
  %mean = broadcast %sum : tensor<64x1xf32> -> tensor<64x16xf32>
  %inv = broadcast %sumsq : tensor<64x1xf32> -> tensor<64x16xf32>
  %centered = sub %x, %mean : tensor<64x16xf32>
  %y = mul %centered, %inv : tensor<64x16xf32>
  results %y, %sum, %sumsq
      : tensor<64x16xf32>, tensor<64x1xf32>, tensor<64x1xf32>
}

// -----

// LayerNorm backward kernel 1 returns dx and two projected workspaces.
// CHECK-LABEL: entry @layernorm_bwd_kernel1(
// CHECK-SAME: %{{.+}}: tile<ptr<f32>>, %{{.+}}: tile<ptr<f32>>, %[[LNB_DX_PTR:.+]]: tile<ptr<f32>>, %[[LNB_PS_PTR:.+]]: tile<ptr<f32>>, %[[LNB_PB_PTR:.+]]: tile<ptr<f32>>)
// CHECK-DAG: %[[ZERO:.+]] = constant <i32: 0>
// CHECK: %[[ROW:.+]], %{{.+}}, %{{.+}} = get_tile_block_id
// CHECK: %[[LNB_DX_RESULT:.+]] = subf {{.*}} : tile<1x8x16xf32>
// CHECK: %[[LNB_DX_VIEW:.+]] = make_tensor_view %[[LNB_DX_PTR]], shape = [4, 8, 16], strides = [128, 16, 1]
// CHECK: %[[LNB_DX_PART:.+]] = make_partition_view %[[LNB_DX_VIEW]]
// CHECK: store_view_tko weak %[[LNB_DX_RESULT]], %[[LNB_DX_PART]][%[[ROW]], %[[ZERO]], %[[ZERO]]] : tile<1x8x16xf32>
// CHECK: %[[REDUCE:.+]]:2 = reduce {{.*}} dim=2 {{.*}} -> tile<1x16xf32>, tile<1x16xf32>
// CHECK: %[[LNB_PS_VIEW:.+]] = make_tensor_view %[[LNB_PS_PTR]], shape = [4, 16], strides = [16, 1]
// CHECK: %[[LNB_PS_PART:.+]] = make_partition_view %[[LNB_PS_VIEW]]
// CHECK: store_view_tko weak %[[REDUCE]]#0, %[[LNB_PS_PART]][%[[ROW]], %[[ZERO]]] : tile<1x16xf32>
// CHECK: %[[LNB_PB_VIEW:.+]] = make_tensor_view %[[LNB_PB_PTR]], shape = [4, 16], strides = [16, 1]
// CHECK: %[[LNB_PB_PART:.+]] = make_partition_view %[[LNB_PB_VIEW]]
// CHECK: store_view_tko weak %[[REDUCE]]#1, %[[LNB_PB_PART]][%[[ROW]], %[[ZERO]]] : tile<1x16xf32>
nv_tensor_ir.graph @layernorm_bwd_kernel1(
    %x: tensor<4x8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [128, 16, 1]>},
    %dy: tensor<4x8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [128, 16, 1]>}
    ) -> (tensor<4x8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [128, 16, 1]>},
          tensor<4x1x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 16, 1]>},
          tensor<4x1x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 16, 1]>})
    attributes {tile_size = array<i32: 1, 8, 16>} {
  %dx = sub %x, %dy : tensor<4x8x16xf32>
  %partial_scale, %partial_bias = reduce_ud(%x, %dy)
      <dimensions = [1], identity = [0.0 : f32, 0.0 : f32]>
      (%acc0: f32, %acc1: f32, %val0: f32, %val1: f32) {
    %next0 = arith.addf %acc0, %val0 : f32
    %next1 = arith.addf %acc1, %val1 : f32
    nv_tensor_ir.yield %next0, %next1 : f32, f32
  } : tensor<4x8x16xf32>, tensor<4x8x16xf32>
      -> tensor<4x1x16xf32>, tensor<4x1x16xf32>
  results %dx, %partial_scale, %partial_bias
      : tensor<4x8x16xf32>, tensor<4x1x16xf32>, tensor<4x1x16xf32>
}

// -----

// LayerNorm backward kernel 2 consumes both workspaces in a paired ReduceUD.
// Both results are 1x16, so the iteration space is their 16 columns, one
// 16-element tile covers it, and the four workspace rows form the reduction
// domain.
// CHECK-LABEL: entry @layernorm_bwd_kernel2(
// CHECK-SAME: %{{.+}}: tile<ptr<f32>>, %{{.+}}: tile<ptr<f32>>, %[[SCALE_PTR:.+]]: tile<ptr<f32>>, %[[BIAS_PTR:.+]]: tile<ptr<f32>>)
// CHECK-DAG: %[[ZERO:.+]] = constant <i32: 0>
// CHECK-NOT: get_tile_block_id
// CHECK: %[[REDUCE:.+]]:2 = reduce {{.*}} dim=1 {{.*}} -> tile<16xf32>, tile<16xf32>
// CHECK: %[[SCALE_VIEW:.+]] = make_tensor_view %[[SCALE_PTR]], shape = [16], strides = [1]
// CHECK: %[[SCALE_PART:.+]] = make_partition_view %[[SCALE_VIEW]]
// CHECK: store_view_tko weak %[[REDUCE]]#0, %[[SCALE_PART]][%[[ZERO]]] : tile<16xf32>
// CHECK: %[[BIAS_VIEW:.+]] = make_tensor_view %[[BIAS_PTR]], shape = [16], strides = [1]
// CHECK: %[[BIAS_PART:.+]] = make_partition_view %[[BIAS_VIEW]]
// CHECK: store_view_tko weak %[[REDUCE]]#1, %[[BIAS_PART]][%[[ZERO]]] : tile<16xf32>
nv_tensor_ir.graph @layernorm_bwd_kernel2(
    %partial_scale: tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>},
    %partial_bias: tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>}
    ) -> (tensor<1x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>},
          tensor<1x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>})
    attributes {tile_size = array<i32: 16>} {
  %dscale, %dbias = reduce_ud(%partial_scale, %partial_bias)
      <dimensions = [0], identity = [0.0 : f32, 0.0 : f32]>
      (%acc0: f32, %acc1: f32, %val0: f32, %val1: f32) {
    %next0 = arith.addf %acc0, %val0 : f32
    %next1 = arith.addf %acc1, %val1 : f32
    nv_tensor_ir.yield %next0, %next1 : f32, f32
  } : tensor<4x16xf32>, tensor<4x16xf32>
      -> tensor<1x16xf32>, tensor<1x16xf32>
  results %dscale, %dbias : tensor<1x16xf32>, tensor<1x16xf32>
}

// -----

// Undoing the result transpose keeps the computation in the coordinates of
// the input. The transpose is represented only by output 1's physical view,
// even when all extents are equal.
// CHECK-LABEL: entry @square_original_and_transpose(
// CHECK-SAME: %[[SQ_IN:.+]]: tile<ptr<f32>>, %[[SQ_Y:.+]]: tile<ptr<f32>>, %[[SQ_T:.+]]: tile<ptr<f32>>)
// CHECK-DAG: %[[SQ_ZERO:.+]] = constant <i32: 0>
// CHECK-NOT: get_tile_block_id
// CHECK: %[[SQ_IN_VIEW:.+]] = make_tensor_view %[[SQ_IN]], shape = [8, 8], strides = [8, 1]
// CHECK: %[[SQ_IN_PART:.+]] = make_partition_view %[[SQ_IN_VIEW]]
// CHECK: %[[SQ_TILE:.+]], %{{.+}} = load_view_tko weak %[[SQ_IN_PART]][%[[SQ_ZERO]], %[[SQ_ZERO]]]
// CHECK: %[[SQ_ABS:.+]] = absf %[[SQ_TILE]]
// CHECK: %[[SQ_Y_VIEW:.+]] = make_tensor_view %[[SQ_Y]], shape = [8, 8], strides = [8, 1]
// CHECK: %[[SQ_Y_PART:.+]] = make_partition_view %[[SQ_Y_VIEW]]
// CHECK: store_view_tko weak %[[SQ_ABS]], %[[SQ_Y_PART]][%[[SQ_ZERO]], %[[SQ_ZERO]]]
// CHECK: %[[SQ_T_VIEW:.+]] = make_tensor_view %[[SQ_T]], shape = [8, 8], strides = [1, 8]
// CHECK: %[[SQ_T_PART:.+]] = make_partition_view %[[SQ_T_VIEW]]
// CHECK: store_view_tko weak %[[SQ_TILE]], %[[SQ_T_PART]][%[[SQ_ZERO]], %[[SQ_ZERO]]]
// CHECK-NOT: = transpose
nv_tensor_ir.graph @square_original_and_transpose(
    %x: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
    ) -> (tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>},
          tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>})
    attributes {tile_size = array<i32: 8, 8>} {
  %y = abs %x : tensor<8x8xf32>
  %t = transpose %x permutation = [1, 0]
      : tensor<8x8xf32> -> tensor<8x8xf32>
  results %y, %t : tensor<8x8xf32>, tensor<8x8xf32>
}

// -----

// A non-square transpose also stays in the [8,16] coordinates of the input.
// Both results reuse one input tile; output 1 uses the inverse-transposed store
// view.
// CHECK-LABEL: entry @original_and_transpose(
// CHECK-SAME: %[[NS_IN:.+]]: tile<ptr<f32>>, %[[NS_Y:.+]]: tile<ptr<f32>>, %[[NS_T:.+]]: tile<ptr<f32>>)
// CHECK-DAG: %[[NS_ZERO:.+]] = constant <i32: 0>
// CHECK-NOT: get_tile_block_id
// CHECK: %[[NS_IN_VIEW:.+]] = make_tensor_view %[[NS_IN]], shape = [8, 16], strides = [16, 1]
// CHECK: %[[NS_IN_PART:.+]] = make_partition_view %[[NS_IN_VIEW]]
// CHECK: %[[NS_TILE:.+]], %{{.+}} = load_view_tko weak %[[NS_IN_PART]][%[[NS_ZERO]], %[[NS_ZERO]]]
// CHECK: %[[NS_ABS:.+]] = absf %[[NS_TILE]]
// CHECK: %[[NS_Y_VIEW:.+]] = make_tensor_view %[[NS_Y]], shape = [8, 16], strides = [16, 1]
// CHECK: %[[NS_Y_PART:.+]] = make_partition_view %[[NS_Y_VIEW]]
// CHECK: store_view_tko weak %[[NS_ABS]], %[[NS_Y_PART]][%[[NS_ZERO]], %[[NS_ZERO]]]
// CHECK: %[[NS_T_VIEW:.+]] = make_tensor_view %[[NS_T]], shape = [8, 16], strides = [1, 8]
// CHECK: %[[NS_T_PART:.+]] = make_partition_view %[[NS_T_VIEW]]
// CHECK: store_view_tko weak %[[NS_TILE]], %[[NS_T_PART]][%[[NS_ZERO]], %[[NS_ZERO]]]
// CHECK-NOT: = transpose
nv_tensor_ir.graph @original_and_transpose(
    %x: tensor<8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>}
    ) -> (tensor<8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>},
          tensor<16x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>})
    attributes {tile_size = array<i32: 8, 16>} {
  %y = abs %x : tensor<8x16xf32>
  %t = transpose %x permutation = [1, 0]
      : tensor<8x16xf32> -> tensor<16x8xf32>
  results %y, %t : tensor<8x16xf32>, tensor<16x8xf32>
}

// -----

// Non-default physical output strides do not change the iteration space, which
// stays in the coordinates of the input. Tile analysis constrains its
// dimensions using both result views.
// CHECK-LABEL: entry @original_and_transpose_non_default_output_strides(
// CHECK-SAME: %[[STRIDED_IN:.+]]: tile<ptr<f32>>, %[[STRIDED_Y:.+]]: tile<ptr<f32>>, %[[STRIDED_T:.+]]: tile<ptr<f32>>)
// CHECK-DAG: %[[ZERO:.+]] = constant <i32: 0> : tile<i32>
// CHECK: %[[ROW:.+]], %{{.+}}, %{{.+}} = get_tile_block_id : tile<i32>
// CHECK: %[[STRIDED_IN_VIEW:.+]] = make_tensor_view %[[STRIDED_IN]], shape = [8, 16], strides = [16, 1]
// CHECK: %[[STRIDED_IN_PART:.+]] = make_partition_view %[[STRIDED_IN_VIEW]]
// CHECK: %[[STRIDED_TILE:.+]], %{{.+}} = load_view_tko weak %[[STRIDED_IN_PART]][%[[ROW]], %[[ZERO]]]
// CHECK: %[[STRIDED_ABS:.+]] = absf %[[STRIDED_TILE]]
// CHECK: %[[STRIDED_Y_VIEW:.+]] = make_tensor_view %[[STRIDED_Y]], shape = [8, 16], strides = [1, 8]
// CHECK: %[[STRIDED_Y_PART:.+]] = make_partition_view %[[STRIDED_Y_VIEW]]
// CHECK: store_view_tko weak %[[STRIDED_ABS]], %[[STRIDED_Y_PART]][%[[ROW]], %[[ZERO]]] : tile<1x16xf32>
// CHECK: %[[STRIDED_T_VIEW:.+]] = make_tensor_view %[[STRIDED_T]], shape = [8, 16], strides = [16, 1]
// CHECK: %[[STRIDED_T_PART:.+]] = make_partition_view %[[STRIDED_T_VIEW]]
// CHECK: store_view_tko weak %[[STRIDED_TILE]], %[[STRIDED_T_PART]][%[[ROW]], %[[ZERO]]] : tile<1x16xf32>
// CHECK-NOT: = transpose
nv_tensor_ir.graph @original_and_transpose_non_default_output_strides(
    %x: tensor<8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>}
    ) -> (tensor<8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8]>},
          tensor<16x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 16]>}) {
  %y = abs %x : tensor<8x16xf32>
  %t = transpose %x permutation = [1, 0]
      : tensor<8x16xf32> -> tensor<16x8xf32>
  results %y, %t : tensor<8x16xf32>, tensor<16x8xf32>
}

// -----

// Independent projected results can reduce different dimensions of one input.
// CHECK-LABEL: entry @crossed_reductions(
// CHECK-SAME: %{{.+}}: tile<ptr<f32>>, %[[C_PTR:.+]]: tile<ptr<f32>>, %[[D_PTR:.+]]: tile<ptr<f32>>)
// CHECK-DAG: %[[ZERO:.+]] = constant <i32: 0>
// CHECK: %[[ROW:.+]], %{{.+}}, %{{.+}} = get_tile_block_id
// CHECK: %[[C_SUM:.+]] = reduce {{.*}} -> tile<1x16xf32>
// CHECK: %[[C_VIEW:.+]] = make_tensor_view %[[C_PTR]], shape = [64, 16], strides = [16, 1]
// CHECK: %[[C_PART:.+]] = make_partition_view %[[C_VIEW]]
// CHECK: store_view_tko weak %[[C_SUM]], %[[C_PART]][%[[ROW]], %[[ZERO]]] : tile<1x16xf32>
// CHECK: %[[D_SUM:.+]] = reduce {{.*}} -> tile<1x8xf32>
// CHECK: %[[D_VIEW:.+]] = make_tensor_view %[[D_PTR]], shape = [64, 8], strides = [8, 1]
// CHECK: %[[D_PART:.+]] = make_partition_view %[[D_VIEW]]
// CHECK: store_view_tko weak %[[D_SUM]], %[[D_PART]][%[[ROW]], %[[ZERO]]] : tile<1x8xf32>
nv_tensor_ir.graph @crossed_reductions(
    %x: tensor<64x8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [128, 16, 1]>}
    ) -> (tensor<64x1x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 16, 1]>},
          tensor<64x8x1xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1, 1]>})
    attributes {tile_size = array<i32: 1, 8, 16>} {
  %c = reduce(%x)<dimensions = [1], reduction_mode = <add>>
      : tensor<64x8x16xf32> -> tensor<64x1x16xf32>
  %d = reduce(%x)<dimensions = [2], reduction_mode = <add>>
      : tensor<64x8x16xf32> -> tensor<64x8x1xf32>
  results %c, %d : tensor<64x1x16xf32>, tensor<64x8x1xf32>
}
