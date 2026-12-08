// RUN: tensor_ir-opt -layout-propagation-pipeline -split-input-file %s | FileCheck %s

// ============================================================================
// TEST 1: Dynamic shape / static stride, rank 1
// ============================================================================
// CHECK-LABEL: entry @dynamic_shape_static_stride_rank_1
// CHECK-SAME: %[[ARG0:[^,]*]]: tile<ptr<f32>>, %[[M0:[^,]*]]: tile<i32>
// CHECK-SAME: %[[OUT:[^,]*]]: tile<ptr<f32>>, %[[MR:[^,]*]]: tile<i32>
// CHECK: %[[BLOCK:.*]], %{{.*}}, %{{.*}} = get_tile_block_id : tile<i32>
// CHECK: %[[TVIEW0:.*]] = make_tensor_view %[[ARG0]], shape = [%[[M0]]], strides = [1]
// CHECK: %[[PVIEW0:.*]] = make_partition_view %[[TVIEW0]]
// CHECK: %[[IN_TILE:.*]], %{{.*}} = load_view_tko weak %[[PVIEW0]][%[[BLOCK]]]
// CHECK: %[[COS:.*]] = cos %[[IN_TILE]]
// CHECK: %[[TVIEW_OUT:.*]] = make_tensor_view %[[OUT]], shape = [%[[MR]]], strides = [1]
// CHECK: %[[PVIEW_OUT:.*]] = make_partition_view %[[TVIEW_OUT]]
// CHECK: store_view_tko weak %[[COS]], %[[PVIEW_OUT]][%[[BLOCK]]] optimization_hints = <default = {allow_tma = false}>
module {
  nv_tensor_ir.graph @dynamic_shape_static_stride_rank_1(
      %arg0: tensor<?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1]>}) ->
      (tensor<?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1]>})
      attributes {tile_size = array<i32: 32>} {
    %res = cos %arg0 : tensor<?xf32>
    results %res : tensor<?xf32>
  }
}

// -----

// ============================================================================
// TEST 2: Dynamic shape / static stride, rank 3
// ============================================================================
// CHECK-LABEL: entry @dynamic_shape_static_stride_rank_3
// CHECK-SAME: %[[ARG0:[^,]*]]: tile<ptr<f32>>, %[[M0:[^,]*]]: tile<i32>, %[[N0:[^,]*]]: tile<i32>, %[[K0:[^,]*]]: tile<i32>
// CHECK-SAME: %[[OUT:[^,]*]]: tile<ptr<f32>>, %[[MR:[^,]*]]: tile<i32>, %[[NR:[^,]*]]: tile<i32>, %[[KR:[^,]*]]: tile<i32>
// CHECK-DAG: %[[C8:.*]] = constant <i32: 8>
// CHECK: %[[BLOCK:.*]], %{{.*}}, %{{.*}} = get_tile_block_id : tile<i32>
// CHECK-DAG: %[[COUNT2:.*]] = divi %[[KR]], %[[C8]] unsigned rounding<positive_inf>
// CHECK-DAG: %[[COUNT1:.*]] = divi %[[NR]], %[[C8]] unsigned rounding<positive_inf>
// CHECK: %[[IDX2:.*]] = remi %[[BLOCK]], %[[COUNT2]] unsigned
// CHECK: %[[TEMP:.*]] = divi %[[BLOCK]], %[[COUNT2]] unsigned
// CHECK: %[[IDX1:.*]] = remi %[[TEMP]], %[[COUNT1]] unsigned
// CHECK: %[[IDX0:.*]] = divi %[[TEMP]], %[[COUNT1]] unsigned
// CHECK: %[[TVIEW0:.*]] = make_tensor_view %[[ARG0]], shape = [%[[M0]], %[[N0]], %[[K0]]], strides = [16384, 128, 1]
// CHECK: %[[PVIEW0:.*]] = make_partition_view %[[TVIEW0]]
// CHECK: %[[IN_TILE:.*]], %{{.*}} = load_view_tko weak %[[PVIEW0]][%[[IDX0]], %[[IDX1]], %[[IDX2]]]
// CHECK: %[[COS:.*]] = cos %[[IN_TILE]]
// CHECK: %[[TVIEW_OUT:.*]] = make_tensor_view %[[OUT]], shape = [%[[MR]], %[[NR]], %[[KR]]], strides = [16384, 128, 1]
// CHECK: %[[PVIEW_OUT:.*]] = make_partition_view %[[TVIEW_OUT]]
// CHECK: store_view_tko weak %[[COS]], %[[PVIEW_OUT]][%[[IDX0]], %[[IDX1]], %[[IDX2]]] optimization_hints = <default = {allow_tma = false}>
module {
  nv_tensor_ir.graph @dynamic_shape_static_stride_rank_3(
      %arg0: tensor<?x?x?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16384, 128, 1]>}) ->
      (tensor<?x?x?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16384, 128, 1]>})
      attributes {tile_size = array<i32: 8, 8, 8>} {
    %res = cos %arg0 : tensor<?x?x?xf32>
    results %res : tensor<?x?x?xf32>
  }
}

// -----

// ============================================================================
// TEST 3: Static shape / dynamic stride, rank 1
// ============================================================================
// CHECK-LABEL: entry @static_shape_dynamic_stride_rank_1
// CHECK-SAME: %[[ARG0:[^,]*]]: tile<ptr<f32>>, %[[S0_IN:[^,]*]]: tile<i32>
// CHECK-SAME: %[[OUT:[^,]*]]: tile<ptr<f32>>, %[[SR_IN:[^,]*]]: tile<i32>
// CHECK-DAG: %[[S0:.*]] = assume bounded<0, ?>, %[[S0_IN]] : tile<i32>
// CHECK-DAG: %[[SR:.*]] = assume bounded<0, ?>, %[[SR_IN]] : tile<i32>
// CHECK: %[[BLOCK:.*]], %{{.*}}, %{{.*}} = get_tile_block_id : tile<i32>
// CHECK: %[[TVIEW0:.*]] = make_tensor_view %[[ARG0]], shape = [1024], strides = [%[[S0]]]
// CHECK: %[[PVIEW0:.*]] = make_partition_view %[[TVIEW0]]
// CHECK: %[[IN_TILE:.*]], %{{.*}} = load_view_tko weak %[[PVIEW0]][%[[BLOCK]]]
// CHECK: %[[COS:.*]] = cos %[[IN_TILE]]
// CHECK: %[[TVIEW_OUT:.*]] = make_tensor_view %[[OUT]], shape = [1024], strides = [%[[SR]]]
// CHECK: %[[PVIEW_OUT:.*]] = make_partition_view %[[TVIEW_OUT]]
// CHECK: store_view_tko weak %[[COS]], %[[PVIEW_OUT]][%[[BLOCK]]] optimization_hints = <default = {allow_tma = false}>
module {
  nv_tensor_ir.graph @static_shape_dynamic_stride_rank_1(
      %arg0: tensor<1024xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?]>}) ->
      (tensor<1024xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?]>})
      attributes {tile_size = array<i32: 32>} {
    %res = cos %arg0 : tensor<1024xf32>
    results %res : tensor<1024xf32>
  }
}

// -----

// ============================================================================
// TEST 4: Static shape / dynamic stride, rank 3
// ============================================================================
// CHECK-LABEL: entry @static_shape_dynamic_stride_rank_3
// CHECK-SAME: %[[ARG0:[^,]*]]: tile<ptr<f32>>, %[[S0_IN:[^,]*]]: tile<i32>, %[[T0_IN:[^,]*]]: tile<i32>, %[[U0_IN:[^,]*]]: tile<i32>
// CHECK-SAME: %[[OUT:[^,]*]]: tile<ptr<f32>>, %[[SR_IN:[^,]*]]: tile<i32>, %[[TR_IN:[^,]*]]: tile<i32>, %[[UR_IN:[^,]*]]: tile<i32>
// CHECK-DAG: %[[C8:.*]] = constant <i32: 8>
// CHECK-DAG: %[[C16:.*]] = constant <i32: 16>
// CHECK-DAG: %[[S0:.*]] = assume bounded<0, ?>, %[[S0_IN]] : tile<i32>
// CHECK-DAG: %[[T0:.*]] = assume bounded<0, ?>, %[[T0_IN]] : tile<i32>
// CHECK-DAG: %[[U0:.*]] = assume bounded<0, ?>, %[[U0_IN]] : tile<i32>
// CHECK-DAG: %[[SR:.*]] = assume bounded<0, ?>, %[[SR_IN]] : tile<i32>
// CHECK-DAG: %[[TR:.*]] = assume bounded<0, ?>, %[[TR_IN]] : tile<i32>
// CHECK-DAG: %[[UR:.*]] = assume bounded<0, ?>, %[[UR_IN]] : tile<i32>
// CHECK: %[[BLOCK:.*]], %{{.*}}, %{{.*}} = get_tile_block_id : tile<i32>
// CHECK: %[[IDX2:.*]] = remi %[[BLOCK]], %[[C16]] unsigned
// CHECK: %[[TEMP:.*]] = divi %[[BLOCK]], %[[C16]] unsigned
// CHECK: %[[IDX1:.*]] = remi %[[TEMP]], %[[C8]] unsigned
// CHECK: %[[IDX0:.*]] = divi %[[TEMP]], %[[C8]] unsigned
// CHECK: %[[TVIEW0:.*]] = make_tensor_view %[[ARG0]], shape = [32, 64, 128], strides = [%[[S0]], %[[T0]], %[[U0]]]
// CHECK: %[[PVIEW0:.*]] = make_partition_view %[[TVIEW0]]
// CHECK: %[[IN_TILE:.*]], %{{.*}} = load_view_tko weak %[[PVIEW0]][%[[IDX0]], %[[IDX1]], %[[IDX2]]]
// CHECK: %[[COS:.*]] = cos %[[IN_TILE]]
// CHECK: %[[TVIEW_OUT:.*]] = make_tensor_view %[[OUT]], shape = [32, 64, 128], strides = [%[[SR]], %[[TR]], %[[UR]]]
// CHECK: %[[PVIEW_OUT:.*]] = make_partition_view %[[TVIEW_OUT]]
// CHECK: store_view_tko weak %[[COS]], %[[PVIEW_OUT]][%[[IDX0]], %[[IDX1]], %[[IDX2]]] optimization_hints = <default = {allow_tma = false}>
module {
  nv_tensor_ir.graph @static_shape_dynamic_stride_rank_3(
      %arg0: tensor<32x64x128xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, ?, ?]>}) ->
      (tensor<32x64x128xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, ?, ?]>})
      attributes {tile_size = array<i32: 8, 8, 8>} {
    %res = cos %arg0 : tensor<32x64x128xf32>
    results %res : tensor<32x64x128xf32>
  }
}

// -----

// ============================================================================
// TEST 5: Dynamic shape / implicit stride, rank 1
// ============================================================================
// CHECK-LABEL: entry @dynamic_shape_implicit_stride_rank_1
// CHECK-SAME: %[[ARG0:[^,]*]]: tile<ptr<f32>>, %[[M0:[^,]*]]: tile<i32>
// CHECK-SAME: %[[OUT:[^,]*]]: tile<ptr<f32>>, %[[MR:[^,]*]]: tile<i32>
// CHECK: %[[BLOCK:.*]], %{{.*}}, %{{.*}} = get_tile_block_id : tile<i32>
// CHECK: %[[TVIEW0:.*]] = make_tensor_view %[[ARG0]], shape = [%[[M0]]], strides = [1]
// CHECK: %[[PVIEW0:.*]] = make_partition_view %[[TVIEW0]]
// CHECK: %[[IN_TILE:.*]], %{{.*}} = load_view_tko weak %[[PVIEW0]][%[[BLOCK]]]
// CHECK: %[[COS:.*]] = cos %[[IN_TILE]]
// CHECK: %[[TVIEW_OUT:.*]] = make_tensor_view %[[OUT]], shape = [%[[MR]]], strides = [1]
// CHECK: %[[PVIEW_OUT:.*]] = make_partition_view %[[TVIEW_OUT]]
// CHECK: store_view_tko weak %[[COS]], %[[PVIEW_OUT]][%[[BLOCK]]] optimization_hints = <default = {allow_tma = false}>
module {
  nv_tensor_ir.graph @dynamic_shape_implicit_stride_rank_1(
      %arg0: tensor<?xf32>) ->
      (tensor<?xf32>)
      attributes {tile_size = array<i32: 32>} {
    %res = cos %arg0 : tensor<?xf32>
    results %res : tensor<?xf32>
  }
}

// -----

// ============================================================================
// TEST 6: Dynamic shape / implicit stride, rank 3
// ============================================================================
// Contiguous dynamic dimensions coalesce into one dimension whose extent is the
// product of the runtime sizes.
// CHECK-LABEL: entry @dynamic_shape_implicit_stride_rank_3
// CHECK-SAME: %[[ARG0:[^,]*]]: tile<ptr<f32>>, %{{[^,]*}}: tile<i32>, %{{[^,]*}}: tile<i32>, %{{[^,]*}}: tile<i32>
// CHECK-SAME: %[[OUT:[^,]*]]: tile<ptr<f32>>, %{{[^,]*}}: tile<i32>, %{{[^,]*}}: tile<i32>, %{{[^,]*}}: tile<i32>
// CHECK: %[[BLOCK:.*]], %{{.*}}, %{{.*}} = get_tile_block_id : tile<i32>
// CHECK: %[[TVIEW0:.*]] = make_tensor_view %[[ARG0]], shape = [%{{.*}}], strides = [1] : tile<i32>
// CHECK: %[[PVIEW0:.*]] = make_partition_view %[[TVIEW0]] : partition_view<tile=(512)
// CHECK: %[[IN_TILE:.*]], %{{.*}} = load_view_tko weak %[[PVIEW0]][%[[BLOCK]]]
// CHECK: %[[COS:.*]] = cos %[[IN_TILE]]
// CHECK: %[[TVIEW_OUT:.*]] = make_tensor_view %[[OUT]], shape = [%{{.*}}], strides = [1] : tile<i32>
// CHECK: %[[PVIEW_OUT:.*]] = make_partition_view %[[TVIEW_OUT]]
// CHECK: store_view_tko weak %[[COS]], %[[PVIEW_OUT]][%[[BLOCK]]] optimization_hints = <default = {allow_tma = false}>
module {
  nv_tensor_ir.graph @dynamic_shape_implicit_stride_rank_3(
      %arg0: tensor<?x?x?xf32>) ->
      (tensor<?x?x?xf32>)
      attributes {tile_size = array<i32: 512>} {
    %res = cos %arg0 : tensor<?x?x?xf32>
    results %res : tensor<?x?x?xf32>
  }
}

// -----

// ============================================================================
// TEST 7: Dynamic shape and stride, rank 1
// ============================================================================
// CHECK-LABEL: entry @dynamic_shape_and_stride_rank_1
// CHECK-SAME: %[[ARG0:[^,]*]]: tile<ptr<f32>>, %[[M0:[^,]*]]: tile<i32>, %[[S0_IN:[^,]*]]: tile<i32>
// CHECK-SAME: %[[OUT:[^,]*]]: tile<ptr<f32>>, %[[MR:[^,]*]]: tile<i32>, %[[SR_IN:[^,]*]]: tile<i32>
// CHECK-DAG: %[[S0:.*]] = assume bounded<0, ?>, %[[S0_IN]] : tile<i32>
// CHECK-DAG: %[[SR:.*]] = assume bounded<0, ?>, %[[SR_IN]] : tile<i32>
// CHECK: %[[BLOCK:.*]], %{{.*}}, %{{.*}} = get_tile_block_id : tile<i32>
// CHECK: %[[TVIEW0:.*]] = make_tensor_view %[[ARG0]], shape = [%[[M0]]], strides = [%[[S0]]]
// CHECK: %[[PVIEW0:.*]] = make_partition_view %[[TVIEW0]]
// CHECK: %[[IN_TILE:.*]], %{{.*}} = load_view_tko weak %[[PVIEW0]][%[[BLOCK]]]
// CHECK: %[[COS:.*]] = cos %[[IN_TILE]]
// CHECK: %[[TVIEW_OUT:.*]] = make_tensor_view %[[OUT]], shape = [%[[MR]]], strides = [%[[SR]]]
// CHECK: %[[PVIEW_OUT:.*]] = make_partition_view %[[TVIEW_OUT]]
// CHECK: store_view_tko weak %[[COS]], %[[PVIEW_OUT]][%[[BLOCK]]] optimization_hints = <default = {allow_tma = false}>
module {
  nv_tensor_ir.graph @dynamic_shape_and_stride_rank_1(
      %arg0: tensor<?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?]>}) ->
      (tensor<?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?]>})
      attributes {tile_size = array<i32: 32>} {
    %res = cos %arg0 : tensor<?xf32>
    results %res : tensor<?xf32>
  }
}

// -----

// ============================================================================
// TEST 8: Dynamic shape and stride, rank 3
// ============================================================================
// CHECK-LABEL: entry @dynamic_shape_and_stride_rank_3
// CHECK-SAME: %[[ARG0:[^,]*]]: tile<ptr<f32>>, %[[M0:[^,]*]]: tile<i32>, %[[N0:[^,]*]]: tile<i32>, %[[K0:[^,]*]]: tile<i32>, %[[S0_IN:[^,]*]]: tile<i32>, %[[T0_IN:[^,]*]]: tile<i32>, %[[U0_IN:[^,]*]]: tile<i32>
// CHECK-SAME: %[[OUT:[^,]*]]: tile<ptr<f32>>, %[[MR:[^,]*]]: tile<i32>, %[[NR:[^,]*]]: tile<i32>, %[[KR:[^,]*]]: tile<i32>, %[[SR_IN:[^,]*]]: tile<i32>, %[[TR_IN:[^,]*]]: tile<i32>, %[[UR_IN:[^,]*]]: tile<i32>
// CHECK-DAG: %[[C8:.*]] = constant <i32: 8>
// CHECK-DAG: %[[S0:.*]] = assume bounded<0, ?>, %[[S0_IN]] : tile<i32>
// CHECK-DAG: %[[T0:.*]] = assume bounded<0, ?>, %[[T0_IN]] : tile<i32>
// CHECK-DAG: %[[U0:.*]] = assume bounded<0, ?>, %[[U0_IN]] : tile<i32>
// CHECK-DAG: %[[SR:.*]] = assume bounded<0, ?>, %[[SR_IN]] : tile<i32>
// CHECK-DAG: %[[TR:.*]] = assume bounded<0, ?>, %[[TR_IN]] : tile<i32>
// CHECK-DAG: %[[UR:.*]] = assume bounded<0, ?>, %[[UR_IN]] : tile<i32>
// CHECK: %[[BLOCK:.*]], %{{.*}}, %{{.*}} = get_tile_block_id : tile<i32>
// CHECK-DAG: %[[COUNT2:.*]] = divi %[[KR]], %[[C8]] unsigned rounding<positive_inf>
// CHECK-DAG: %[[COUNT1:.*]] = divi %[[NR]], %[[C8]] unsigned rounding<positive_inf>
// CHECK: %[[IDX2:.*]] = remi %[[BLOCK]], %[[COUNT2]] unsigned
// CHECK: %[[TEMP:.*]] = divi %[[BLOCK]], %[[COUNT2]] unsigned
// CHECK: %[[IDX1:.*]] = remi %[[TEMP]], %[[COUNT1]] unsigned
// CHECK: %[[IDX0:.*]] = divi %[[TEMP]], %[[COUNT1]] unsigned
// CHECK: %[[TVIEW0:.*]] = make_tensor_view %[[ARG0]], shape = [%[[M0]], %[[N0]], %[[K0]]], strides = [%[[S0]], %[[T0]], %[[U0]]]
// CHECK: %[[PVIEW0:.*]] = make_partition_view %[[TVIEW0]]
// CHECK: %[[IN_TILE:.*]], %{{.*}} = load_view_tko weak %[[PVIEW0]][%[[IDX0]], %[[IDX1]], %[[IDX2]]]
// CHECK: %[[COS:.*]] = cos %[[IN_TILE]]
// CHECK: %[[TVIEW_OUT:.*]] = make_tensor_view %[[OUT]], shape = [%[[MR]], %[[NR]], %[[KR]]], strides = [%[[SR]], %[[TR]], %[[UR]]]
// CHECK: %[[PVIEW_OUT:.*]] = make_partition_view %[[TVIEW_OUT]]
// CHECK: store_view_tko weak %[[COS]], %[[PVIEW_OUT]][%[[IDX0]], %[[IDX1]], %[[IDX2]]] optimization_hints = <default = {allow_tma = false}>
module {
  nv_tensor_ir.graph @dynamic_shape_and_stride_rank_3(
      %arg0: tensor<?x?x?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, ?, ?]>}) ->
      (tensor<?x?x?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, ?, ?]>})
      attributes {tile_size = array<i32: 8, 8, 8>} {
    %res = cos %arg0 : tensor<?x?x?xf32>
    results %res : tensor<?x?x?xf32>
  }
}

// -----

// ============================================================================
// TEST 9: Mixed dynamic shape and stride
// ============================================================================
// CHECK-LABEL: entry @mixed_dynamic_shape_and_stride
// CHECK-SAME: %[[ARG0:[^,]*]]: tile<ptr<f32>>, %[[M0:[^,]*]]: tile<i32>, %[[N0:[^,]*]]: tile<i32>, %[[S0_IN:[^,]*]]: tile<i32>, %[[T0_IN:[^,]*]]: tile<i32>
// CHECK-SAME: %[[OUT:[^,]*]]: tile<ptr<f32>>, %[[MR:[^,]*]]: tile<i32>, %[[NR:[^,]*]]: tile<i32>, %[[SR_IN:[^,]*]]: tile<i32>, %[[TR_IN:[^,]*]]: tile<i32>
// CHECK-DAG: %[[C4:.*]] = constant <i32: 4>
// CHECK-DAG: %[[C8:.*]] = constant <i32: 8>
// CHECK-DAG: %[[S0:.*]] = assume bounded<0, ?>, %[[S0_IN]] : tile<i32>
// CHECK-DAG: %[[T0:.*]] = assume bounded<0, ?>, %[[T0_IN]] : tile<i32>
// CHECK-DAG: %[[SR:.*]] = assume bounded<0, ?>, %[[SR_IN]] : tile<i32>
// CHECK-DAG: %[[TR:.*]] = assume bounded<0, ?>, %[[TR_IN]] : tile<i32>
// CHECK: %[[BLOCK:.*]], %{{.*}}, %{{.*}} = get_tile_block_id : tile<i32>
// CHECK-DAG: %[[COUNT1:.*]] = divi %[[NR]], %[[C8]] unsigned rounding<positive_inf>
// CHECK: %[[IDX2:.*]] = remi %[[BLOCK]], %[[C4]] unsigned
// CHECK: %[[TEMP:.*]] = divi %[[BLOCK]], %[[C4]] unsigned
// CHECK: %[[IDX1:.*]] = remi %[[TEMP]], %[[COUNT1]] unsigned
// CHECK: %[[IDX0:.*]] = divi %[[TEMP]], %[[COUNT1]] unsigned
// CHECK: %[[TVIEW0:.*]] = make_tensor_view %[[ARG0]], shape = [%[[M0]], %[[N0]], 32], strides = [%[[S0]], %[[T0]], 1]
// CHECK: %[[PVIEW0:.*]] = make_partition_view %[[TVIEW0]]
// CHECK: %[[IN_TILE:.*]], %{{.*}} = load_view_tko weak %[[PVIEW0]][%[[IDX0]], %[[IDX1]], %[[IDX2]]]
// CHECK: %[[COS:.*]] = cos %[[IN_TILE]]
// CHECK: %[[TVIEW_OUT:.*]] = make_tensor_view %[[OUT]], shape = [%[[MR]], %[[NR]], 32], strides = [%[[SR]], %[[TR]], 1]
// CHECK: %[[PVIEW_OUT:.*]] = make_partition_view %[[TVIEW_OUT]]
// CHECK: store_view_tko weak %[[COS]], %[[PVIEW_OUT]][%[[IDX0]], %[[IDX1]], %[[IDX2]]]
module {
  nv_tensor_ir.graph @mixed_dynamic_shape_and_stride(
      %arg0: tensor<?x?x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, ?, 1]>}) ->
      (tensor<?x?x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, ?, 1]>})
      attributes {tile_size = array<i32: 8, 8, 8>} {
    %res = cos %arg0 : tensor<?x?x32xf32>
    results %res : tensor<?x?x32xf32>
  }
}

// -----

// ============================================================================
// TEST 10: Binary pointwise (simple)
// ============================================================================
// CHECK-LABEL: entry @dynamic_binary_pointwise_simple
// CHECK-SAME: %[[ARG0:[^,]*]]: tile<ptr<f32>>, %{{[^,]*}}: tile<i32>, %{{[^,]*}}: tile<i32>
// CHECK-SAME: %[[ARG1:[^,]*]]: tile<ptr<f32>>, %{{[^,]*}}: tile<i32>, %{{[^,]*}}: tile<i32>
// CHECK-SAME: %[[OUT:[^,]*]]: tile<ptr<f32>>, %{{[^,]*}}: tile<i32>, %{{[^,]*}}: tile<i32>
// CHECK: %[[BLOCK:.*]], %{{.*}}, %{{.*}} = get_tile_block_id : tile<i32>
// CHECK: %[[TVIEW0:.*]] = make_tensor_view %[[ARG0]], shape = [%{{.*}}], strides = [1] : tile<i32>
// CHECK: %[[PVIEW0:.*]] = make_partition_view %[[TVIEW0]] : partition_view<tile=(64)
// CHECK: %[[TILE0:.*]], %{{.*}} = load_view_tko weak %[[PVIEW0]][%[[BLOCK]]]
// CHECK: %[[TVIEW1:.*]] = make_tensor_view %[[ARG1]], shape = [%{{.*}}], strides = [1] : tile<i32>
// CHECK: %[[PVIEW1:.*]] = make_partition_view %[[TVIEW1]]
// CHECK: %[[TILE1:.*]], %{{.*}} = load_view_tko weak %[[PVIEW1]][%[[BLOCK]]]
// CHECK: %[[SUM:.*]] = addf %[[TILE0]], %[[TILE1]]
// CHECK: %[[TVIEW_OUT:.*]] = make_tensor_view %[[OUT]], shape = [%{{.*}}], strides = [1] : tile<i32>
// CHECK: %[[PVIEW_OUT:.*]] = make_partition_view %[[TVIEW_OUT]]
// CHECK: store_view_tko weak %[[SUM]], %[[PVIEW_OUT]][%[[BLOCK]]] optimization_hints = <default = {allow_tma = false}>
module {
  nv_tensor_ir.graph @dynamic_binary_pointwise_simple(
      %arg0: tensor<?x?xf32>,
      %arg1: tensor<?x?xf32>) ->
      (tensor<?x?xf32>)
      attributes {tile_size = array<i32: 64>} {
    %res = add %arg0, %arg1 : tensor<?x?xf32>
    results %res : tensor<?x?xf32>
  }
}

// -----

// ============================================================================
// TEST 11: Binary pointwise (with reshape)
// ============================================================================
// The reshape folds into the input view, and every access coalesces into one
// contiguous dimension of 128 times the runtime extent of its buffer.
// CHECK-LABEL: entry @dynamic_binary_pointwise_reshape
// CHECK-SAME: %[[ARG0:[^,]*]]: tile<ptr<f32>>, %{{[^,]*}}: tile<i32>
// CHECK-SAME: %[[ARG1:[^,]*]]: tile<ptr<f32>>, %{{[^,]*}}: tile<i32>
// CHECK-SAME: %[[OUT:[^,]*]]: tile<ptr<f32>>, %{{[^,]*}}: tile<i32>
// CHECK: %[[BLOCK:.*]], %{{.*}}, %{{.*}} = get_tile_block_id : tile<i32>
// CHECK: %[[TVIEW0:.*]] = make_tensor_view %[[ARG0]], shape = [%{{.*}}], strides = [1] : tile<i32>
// CHECK: %[[PVIEW0:.*]] = make_partition_view %[[TVIEW0]] : partition_view<tile=(64)
// CHECK: %[[TILE0:.*]], %{{.*}} = load_view_tko weak %[[PVIEW0]][%[[BLOCK]]]
// CHECK: %[[TVIEW1:.*]] = make_tensor_view %[[ARG1]], shape = [%{{.*}}], strides = [1] : tile<i32>
// CHECK: %[[PVIEW1:.*]] = make_partition_view %[[TVIEW1]]
// CHECK: %[[TILE1:.*]], %{{.*}} = load_view_tko weak %[[PVIEW1]][%[[BLOCK]]]
// CHECK: %[[SUM:.*]] = addf %[[TILE0]], %[[TILE1]]
// CHECK: %[[TVIEW_OUT:.*]] = make_tensor_view %[[OUT]], shape = [%{{.*}}], strides = [1] : tile<i32>
// CHECK: %[[PVIEW_OUT:.*]] = make_partition_view %[[TVIEW_OUT]]
// CHECK: store_view_tko weak %[[SUM]], %[[PVIEW_OUT]][%[[BLOCK]]]
module {
  nv_tensor_ir.graph @dynamic_binary_pointwise_reshape(
      %arg0: tensor<?x32x4xf32>,
      %arg1: tensor<?x128xf32>) ->
      (tensor<?x128xf32>)
      attributes {tile_size = array<i32: 64>} {
    %rows = dim %arg0 dimension = 0 : tensor<?x32x4xf32>
    %reshaped = reshape %arg0 dynamic_dims(%rows) : tensor<?x32x4xf32> -> tensor<?x128xf32>
    %res = add %reshaped, %arg1 : tensor<?x128xf32>
    results %res : tensor<?x128xf32>
  }
}

// -----

// ============================================================================
// TEST 12: Binary pointwise (with transpose)
// ============================================================================
// CHECK-LABEL: entry @dynamic_binary_pointwise_reshape
// CHECK-SAME: %[[ARG0:[^,]*]]: tile<ptr<f32>>, %[[M0:[^,]*]]: tile<i32>, %[[N0:[^,]*]]: tile<i32>
// CHECK-SAME: %[[ARG1:[^,]*]]: tile<ptr<f32>>, %[[M1:[^,]*]]: tile<i32>, %[[N1:[^,]*]]: tile<i32>
// CHECK-SAME: %[[OUT:[^,]*]]: tile<ptr<f32>>, %[[MR:[^,]*]]: tile<i32>, %[[NR:[^,]*]]: tile<i32>
// CHECK-DAG: %[[C8:.*]] = constant <i32: 8>
// CHECK: %[[BLOCK:.*]], %{{.*}}, %{{.*}} = get_tile_block_id : tile<i32>
// CHECK: %[[COUNT1:.*]] = divi %[[NR]], %[[C8]] unsigned rounding<positive_inf>
// CHECK: %[[IDX1:.*]] = remi %[[BLOCK]], %[[COUNT1]] unsigned
// CHECK: %[[IDX0:.*]] = divi %[[BLOCK]], %[[COUNT1]] unsigned
// CHECK: %[[TVIEW0:.*]] = make_tensor_view %[[ARG0]], shape = [%[[N0]], %[[M0]]], strides = [1, %[[N0]]] : tile<i32>
// CHECK: %[[PVIEW0:.*]] = make_partition_view %[[TVIEW0]]
// CHECK: %[[TILE0:.*]], %{{.*}} = load_view_tko weak %[[PVIEW0]][%[[IDX0]], %[[IDX1]]]
// CHECK: %[[TVIEW1:.*]] = make_tensor_view %[[ARG1]], shape = [%[[M1]], %[[N1]]], strides = [%[[S1:.*]], 1]
// CHECK: %[[PVIEW1:.*]] = make_partition_view %[[TVIEW1]]
// CHECK: %[[TILE1:.*]], %{{.*}} = load_view_tko weak %[[PVIEW1]][%[[IDX0]], %[[IDX1]]]
// CHECK: %[[SUM:.*]] = addf %[[TILE0]], %[[TILE1]]
// CHECK: %[[TVIEW_OUT:.*]] = make_tensor_view %[[OUT]], shape = [%[[MR]], %[[NR]]], strides = [%[[SR:.*]], 1]
// CHECK: %[[PVIEW_OUT:.*]] = make_partition_view %[[TVIEW_OUT]]
// CHECK: store_view_tko weak %[[SUM]], %[[PVIEW_OUT]][%[[IDX0]], %[[IDX1]]] optimization_hints = <default = {allow_tma = false}>
module {
  nv_tensor_ir.graph @dynamic_binary_pointwise_reshape(
      %arg0: tensor<?x?xf32>,
      %arg1: tensor<?x?xf32>) ->
      (tensor<?x?xf32>)
      attributes {tile_size = array<i32: 8, 8>} {
    %transposed = transpose %arg0 permutation = [1, 0] : tensor<?x?xf32> -> tensor<?x?xf32>
    %res = add %transposed, %arg1 : tensor<?x?xf32>
    results %res : tensor<?x?xf32>
  }
}
