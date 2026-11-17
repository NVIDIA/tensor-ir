// RUN: tensor_ir-opt -layout-propagation-pipeline -split-input-file %s | FileCheck %s

// ============================================================================
// Load/Store emission tests for elementwise add graphs.
// With layout-based codegen + normalize, contiguous row-major layouts are
// coalesced to 1D.
// ============================================================================

// CHECK-LABEL: entry @add_self_single_input
//  CHECK-SAME: (%[[IN_PTR:.+]]: tile<ptr<f32>>, %[[OUT_PTR:.+]]: tile<ptr<f32>>)
//       CHECK:   %[[BID_X:.+]], %{{.*}}, %{{.*}} = get_tile_block_id : tile<i32>
//       CHECK:   %[[TVIEW_IN:.+]] = make_tensor_view %[[IN_PTR]], shape = [2048], strides = [1] : tensor_view<2048xf32, strides=[1]>
//       CHECK:   %[[PVIEW_SHAPE:.+]] = make_partition_view %[[TVIEW_IN]] : partition_view<tile=(32), tensor_view<2048xf32, strides=[1]>>
//       CHECK:   %[[TILE0:.+]], {{.*}} = load_view_tko weak %[[PVIEW_SHAPE]][%[[BID_X]]] :{{.*}}-> tile<32xf32>, token
//       CHECK:   %[[ADD:.+]] = addf %[[TILE0]], %[[TILE0]] : tile<32xf32>
//       CHECK:   %[[TVIEW_OUT:.+]] = make_tensor_view %[[OUT_PTR]], shape = [2048], strides = [1] : tensor_view<2048xf32, strides=[1]>
//       CHECK:   %[[PVIEW_ST:.+]] = make_partition_view %[[TVIEW_OUT]] : partition_view<tile=(32), tensor_view<2048xf32, strides=[1]>>
//       CHECK:   store_view_tko weak %[[ADD]], %[[PVIEW_ST]][%[[BID_X]]] :{{.*}}-> token
//       CHECK:   return
nv_tensor_ir.graph @add_self_single_input(
    %arg0: tensor<32x64xf32> ) ->
    (tensor<32x64xf32>)
    attributes {tile_size = array<i32: 32>} {
  %add = add %arg0, %arg0 : tensor<32x64xf32>
  results %add : tensor<32x64xf32>
}

// -----

// CHECK-LABEL: entry @add_self_single_input_col_major
//  CHECK-SAME: (%[[IN_PTR:.+]]: tile<ptr<f32>>, %[[OUT_PTR:.+]]: tile<ptr<f32>>)
//   CHECK-DAG:   %[[BID_X:.+]], %{{.*}}, %{{.*}} = get_tile_block_id : tile<i32>
//   CHECK-DAG:   %[[ZERO:.+]] = constant <i32: 0> : tile<i32>
//       CHECK:   %[[TVIEW_IN:.+]] = make_tensor_view %[[IN_PTR]], shape = [32, 64], strides = [1, 32] : tensor_view<32x64xf32, strides=[1,32]>
//       CHECK:   %[[PVIEW_SHAPE:.+]] = make_partition_view %[[TVIEW_IN]] : partition_view<tile=(32x1), tensor_view<32x64xf32, strides=[1,32]>>
//       CHECK:   %[[TILE0:.+]], {{.*}} = load_view_tko weak %[[PVIEW_SHAPE]][%[[ZERO]], %[[BID_X]]] :{{.*}}-> tile<32x1xf32>, token
//       CHECK:   %[[ADD:.+]] = addf %[[TILE0]], %[[TILE0]] : tile<32x1xf32>
//       CHECK:   %[[TVIEW_OUT:.+]] = make_tensor_view %[[OUT_PTR]], shape = [32, 64], strides = [1, 32] : tensor_view<32x64xf32, strides=[1,32]>
//       CHECK:   %[[PVIEW_ST:.+]] = make_partition_view %[[TVIEW_OUT]] : partition_view<tile=(32x1), tensor_view<32x64xf32, strides=[1,32]>>
//       CHECK:   store_view_tko weak %[[ADD]], %[[PVIEW_ST]][%[[ZERO]], %[[BID_X]]] :{{.*}}-> token
//       CHECK:   return
nv_tensor_ir.graph @add_self_single_input_col_major(
    %arg0: tensor<32x64xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 32]>}) ->
    (tensor<32x64xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 32]>})
    attributes {tile_size = array<i32: 32, 1>} {
  %add = add %arg0, %arg0 : tensor<32x64xf32>
  results %add : tensor<32x64xf32>
}

// -----

// CHECK-LABEL: entry @add_two_inputs
//  CHECK-SAME: (%[[IN0_PTR:.+]]: tile<ptr<f32>>, %[[IN1_PTR:.+]]: tile<ptr<f32>>, %[[OUT_PTR:.+]]: tile<ptr<f32>>)
//       CHECK:   %[[BID_X:.+]], %{{.*}}, %{{.*}} = get_tile_block_id : tile<i32>
//       CHECK:   %[[TVIEW_IN0:.+]] = make_tensor_view %[[IN0_PTR]], shape = [8192], strides = [1] : tensor_view<8192xf32, strides=[1]>
//       CHECK:   %[[PVIEW_IN0:.+]] = make_partition_view %[[TVIEW_IN0]] : partition_view<tile=(64), tensor_view<8192xf32, strides=[1]>>
//       CHECK:   %[[TILE0:.+]], {{.*}} = load_view_tko weak %[[PVIEW_IN0]][%[[BID_X]]] :{{.*}}-> tile<64xf32>, token
//       CHECK:   %[[TVIEW_IN1:.+]] = make_tensor_view %[[IN1_PTR]], shape = [8192], strides = [1] : tensor_view<8192xf32, strides=[1]>
//       CHECK:   %[[PVIEW_IN1:.+]] = make_partition_view %[[TVIEW_IN1]] : partition_view<tile=(64), tensor_view<8192xf32, strides=[1]>>
//       CHECK:   %[[TILE1:.+]], {{.*}} = load_view_tko weak %[[PVIEW_IN1]][%[[BID_X]]] :{{.*}}-> tile<64xf32>, token
//       CHECK:   %[[ADD:.+]] = addf %[[TILE0]], %[[TILE1]] : tile<64xf32>
//       CHECK:   %[[TVIEW_OUT:.+]] = make_tensor_view %[[OUT_PTR]], shape = [8192], strides = [1] : tensor_view<8192xf32, strides=[1]>
//       CHECK:   %[[PVIEW_OUT:.+]] = make_partition_view %[[TVIEW_OUT]] : partition_view<tile=(64), tensor_view<8192xf32, strides=[1]>>
//       CHECK:   store_view_tko weak %[[ADD]], %[[PVIEW_OUT]][%[[BID_X]]] :{{.*}}-> token
//       CHECK:   return
module {
  nv_tensor_ir.graph @add_two_inputs(
      %arg0: tensor<64x128xf32>,
      %arg1: tensor<64x128xf32>) ->
      (tensor<64x128xf32>)
      attributes {tile_size = array<i32: 64>} {
    %add = add %arg0, %arg1 : tensor<64x128xf32>
    results %add : tensor<64x128xf32>
  }
}

// -----

// CHECK-LABEL: entry @add_chain_two_inputs
//  CHECK-SAME: (%[[IN0_PTR:.+]]: tile<ptr<f32>>, %[[IN1_PTR:.+]]: tile<ptr<f32>>, %[[OUT_PTR:.+]]: tile<ptr<f32>>)
//       CHECK:   %[[BID_X:.+]], %{{.*}}, %{{.*}} = get_tile_block_id : tile<i32>
//       CHECK:   %[[VIEW0:.+]] = make_tensor_view %[[IN0_PTR]], shape = [2048], strides = [1]
//       CHECK:   %[[PVIEW0:.+]] = make_partition_view %[[VIEW0]] : partition_view<tile=(32), tensor_view<2048xf32, strides=[1]>>
//       CHECK:   %[[TILE0:.+]], {{.*}} = load_view_tko weak %[[PVIEW0]][%[[BID_X]]] :{{.*}}-> tile<32xf32>, token
//       CHECK:   %[[VIEW1:.+]] = make_tensor_view %[[IN1_PTR]], shape = [2048], strides = [1]
//       CHECK:   %[[PVIEW1:.+]] = make_partition_view %[[VIEW1]] : partition_view<tile=(32), tensor_view<2048xf32, strides=[1]>>
//       CHECK:   %[[TILE1:.+]], {{.*}} = load_view_tko weak %[[PVIEW1]][%[[BID_X]]] :{{.*}}-> tile<32xf32>, token
//       CHECK:   %[[ADD0:.+]] = addf %[[TILE0]], %[[TILE1]] : tile<32xf32>
//       CHECK:   %[[ADD1:.+]] = addf %[[ADD0]], %[[TILE0]] : tile<32xf32>
//       CHECK:   %[[VIEW_OUT:.+]] = make_tensor_view %[[OUT_PTR]], shape = [2048], strides = [1]
//       CHECK:   %[[PVIEW_OUT:.+]] = make_partition_view %[[VIEW_OUT]] : partition_view<tile=(32), tensor_view<2048xf32, strides=[1]>>
//       CHECK:   store_view_tko weak %[[ADD1]], %[[PVIEW_OUT]][%[[BID_X]]]
//       CHECK:   return
module {
  nv_tensor_ir.graph @add_chain_two_inputs(
      %arg0: tensor<32x64xf32>,
      %arg1: tensor<32x64xf32>) ->
      (tensor<32x64xf32>)
      attributes {tile_size = array<i32: 32>} {
    %add0 = add %arg0, %arg1 : tensor<32x64xf32>
    %add1 = add %add0, %arg0 : tensor<32x64xf32>
    results %add1 : tensor<32x64xf32>
  }
}

// -----

// CHECK-LABEL: entry @add_three_inputs
//       CHECK-SAME: (%[[IN0_PTR:.+]]: tile<ptr<f32>>, %[[IN1_PTR:.+]]: tile<ptr<f32>>, %[[IN2_PTR:.+]]: tile<ptr<f32>>, %[[OUT_PTR:.+]]: tile<ptr<f32>>)
//       CHECK:   %[[BID_X:.+]], %{{.*}}, %{{.*}} = get_tile_block_id : tile<i32>
//       CHECK:   %[[VIEW0:.+]] = make_tensor_view %[[IN0_PTR]], shape = [512], strides = [1]
//       CHECK:   %[[PVIEW0:.+]] = make_partition_view %[[VIEW0]] : partition_view<tile=(32), tensor_view<512xf32, strides=[1]>>
//       CHECK:   %[[T0:.+]], {{.*}} = load_view_tko weak %[[PVIEW0]][%[[BID_X]]] :{{.*}}-> tile<32xf32>, token
//       CHECK:   %[[VIEW1:.+]] = make_tensor_view %[[IN1_PTR]], shape = [512], strides = [1]
//       CHECK:   %[[PVIEW1:.+]] = make_partition_view %[[VIEW1]] : partition_view<tile=(32), tensor_view<512xf32, strides=[1]>>
//       CHECK:   %[[T1:.+]], {{.*}} = load_view_tko weak %[[PVIEW1]][%[[BID_X]]] :{{.*}}-> tile<32xf32>, token
//       CHECK:   %[[A0:.+]] = addf %[[T0]], %[[T1]] : tile<32xf32>
//       CHECK:   %[[VIEW2:.+]] = make_tensor_view %[[IN2_PTR]], shape = [512], strides = [1]
//       CHECK:   %[[PVIEW2:.+]] = make_partition_view %[[VIEW2]] : partition_view<tile=(32), tensor_view<512xf32, strides=[1]>>
//       CHECK:   %[[T2:.+]], {{.*}} = load_view_tko weak %[[PVIEW2]][%[[BID_X]]] :{{.*}}-> tile<32xf32>, token
//       CHECK:   %[[A1:.+]] = addf %[[A0]], %[[T2]] : tile<32xf32>
//       CHECK:   %[[VIEW_OUT:.+]] = make_tensor_view %[[OUT_PTR]], shape = [512], strides = [1]
//       CHECK:   %[[PVIEW_OUT:.+]] = make_partition_view %[[VIEW_OUT]] : partition_view<tile=(32), tensor_view<512xf32, strides=[1]>>
//       CHECK:   store_view_tko weak %[[A1]], %[[PVIEW_OUT]][%[[BID_X]]]
//       CHECK:   return
module {
  nv_tensor_ir.graph @add_three_inputs(
      %arg0: tensor<16x32xf32>,
      %arg1: tensor<16x32xf32>,
      %arg2: tensor<16x32xf32>) ->
      (tensor<16x32xf32>)
      attributes {tile_size = array<i32: 32>} {
    %add0 = add %arg0, %arg1 : tensor<16x32xf32>
    %add1 = add %add0, %arg2 : tensor<16x32xf32>
    results %add1 : tensor<16x32xf32>
  }
}

// -----

// CHECK-LABEL: entry @add_chain_single_input
//       CHECK-SAME: (%[[IN_PTR:.+]]: tile<ptr<f32>>, %[[OUT_PTR:.+]]: tile<ptr<f32>>)
//       CHECK:   %[[BID_X:.+]], %{{.*}}, %{{.*}} = get_tile_block_id : tile<i32>
//       CHECK:   %[[VIEW_IN:.+]] = make_tensor_view %[[IN_PTR]], shape = [4096], strides = [1]
//       CHECK:   %[[PVIEW_IN:.+]] = make_partition_view %[[VIEW_IN]] : partition_view<tile=(32), tensor_view<4096xf32, strides=[1]>>
//       CHECK:   %[[T:.+]], {{.*}} = load_view_tko weak %[[PVIEW_IN]][%[[BID_X]]] :{{.*}}-> tile<32xf32>, token
//       CHECK:   %[[A0:.+]] = addf %[[T]], %[[T]] : tile<32xf32>
//       CHECK:   %[[A1:.+]] = addf %[[A0]], %[[T]] : tile<32xf32>
//       CHECK:   %[[A2:.+]] = addf %[[A1]], %[[A0]] : tile<32xf32>
//       CHECK:   %[[VIEW_OUT:.+]] = make_tensor_view %[[OUT_PTR]], shape = [4096], strides = [1]
//       CHECK:   %[[PVIEW_OUT:.+]] = make_partition_view %[[VIEW_OUT]] : partition_view<tile=(32), tensor_view<4096xf32, strides=[1]>>
//       CHECK:   store_view_tko weak %[[A2]], %[[PVIEW_OUT]][%[[BID_X]]]
//       CHECK:   return
module {
  nv_tensor_ir.graph @add_chain_single_input(
      %arg0: tensor<64x64xf32>) ->
      (tensor<64x64xf32>)
      attributes {tile_size = array<i32: 32>} {
    %add0 = add %arg0, %arg0 : tensor<64x64xf32>
    %add1 = add %add0, %arg0 : tensor<64x64xf32>
    %add2 = add %add1, %add0 : tensor<64x64xf32>
    results %add2 : tensor<64x64xf32>
  }
}

// -----

// ============================================================================
// Per-tensor `nv_tensor_ir.allow_tma = false` is forwarded as an
// `allow_tma = false` optimization hint on the access of that tensor only.
// ============================================================================

// CHECK-LABEL: entry @allow_tma_false_input
//       CHECK:   %[[T:.+]], {{.*}} = load_view_tko weak %{{.+}}[%{{.+}}] optimization_hints = <default = {allow_tma = false}>
//       CHECK:   %[[NEG:.+]] = negf %[[T]]
//   CHECK-NOT:   optimization_hints
//       CHECK:   store_view_tko weak %[[NEG]], %{{.+}}[%{{.+}}] :
nv_tensor_ir.graph @allow_tma_false_input(
    %arg0: tensor<64xf32> {nv_tensor_ir.allow_tma = false}) ->
    (tensor<64xf32>)
    attributes {tile_size = array<i32: 32>} {
  %out = neg %arg0 : tensor<64xf32>
  results %out : tensor<64xf32>
}

// -----

// CHECK-LABEL: entry @allow_tma_false_output
//       CHECK:   %[[T:.+]], {{.*}} = load_view_tko weak %{{.+}}[%{{.+}}] :
//       CHECK:   %[[NEG:.+]] = negf %[[T]]
//       CHECK:   store_view_tko weak %[[NEG]], %{{.+}}[%{{.+}}] optimization_hints = <default = {allow_tma = false}>
nv_tensor_ir.graph @allow_tma_false_output(
    %arg0: tensor<64xf32>) ->
    (tensor<64xf32> {nv_tensor_ir.allow_tma = false})
    attributes {tile_size = array<i32: 32>} {
  %out = neg %arg0 : tensor<64xf32>
  results %out : tensor<64xf32>
}

// -----

// Tests that the hint survives strip-mining of the reduction dimension, which
// rebuilds the input load inside the reduction loop.

// CHECK-LABEL: entry @allow_tma_false_reduction_loop
//       CHECK:   %[[LOOP:.+]] = for %[[IV:.+]] in
//       CHECK:     load_view_tko weak %{{.+}}[%{{.+}}, %[[IV]]] optimization_hints = <default = {allow_tma = false}>
//       CHECK:   %[[RED:.+]] = reduce %[[LOOP]]
//       CHECK:   store_view_tko weak %[[RED]], %{{.+}}[%{{.+}}] :
nv_tensor_ir.graph @allow_tma_false_reduction_loop(
    %arg0: tensor<64x16384xf32> {nv_tensor_ir.allow_tma = false}) ->
    (tensor<64x1xf32>)
    attributes {tile_size = array<i32: 32>} {
  %out = reduce(%arg0) <dimensions = [1], reduction_mode = <add>>
    : tensor<64x16384xf32> -> tensor<64x1xf32>
  results %out : tensor<64x1xf32>
}

// -----

// CHECK-LABEL: entry @alignment_explicit
// CHECK-SAME: %[[PTR_IN:.*]]: tile<ptr<f32>>, %[[PTR_OUT:.*]]: tile<ptr<f32>>
// CHECK: %[[PTR_IN_ALIGNED:.*]] = assume div_by<128>, %[[PTR_IN]]
// CHECK: make_tensor_view %[[PTR_IN_ALIGNED]]
// CHECK: %[[PTR_OUT_ALIGNED:.*]] = assume div_by<128>, %[[PTR_OUT]]
// CHECK: make_tensor_view %[[PTR_OUT_ALIGNED]]
nv_tensor_ir.graph @alignment_explicit(
    %arg0: tensor<64xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<alignment = 128>}) ->
    (tensor<64xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<alignment = 128>})
    attributes {tile_size = array<i32: 64>} {
  %out = neg %arg0 : tensor<64xf32>
  results %out : tensor<64xf32>
}

// -----

// CHECK-LABEL: entry @alignment_implicit
// CHECK-SAME: %[[PTR_IN:.*]]: tile<ptr<f32>>, %[[PTR_OUT:.*]]: tile<ptr<f32>>
// CHECK: make_tensor_view %[[PTR_IN]]
// CHECK: make_tensor_view %[[PTR_OUT]]
nv_tensor_ir.graph @alignment_implicit(
    %arg0: tensor<64xf32>) ->
    (tensor<64xf32>)
    attributes {tile_size = array<i32: 64>} {
  %out = neg %arg0 : tensor<64xf32>
  results %out : tensor<64xf32>
}

// -----

// CHECK-LABEL: entry @alignment_smaller_than_element_size
// CHECK-SAME: %[[PTR_IN:.*]]: tile<ptr<f32>>, %[[PTR_OUT:.*]]: tile<ptr<f32>>
// CHECK: make_tensor_view %[[PTR_IN]]
// CHECK: make_tensor_view %[[PTR_OUT]]
nv_tensor_ir.graph @alignment_smaller_than_element_size(
    %arg0: tensor<64xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<alignment = 2>}) ->
    (tensor<64xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<alignment = 4>})
    attributes {tile_size = array<i32: 64>} {
  %out = neg %arg0 : tensor<64xf32>
  results %out : tensor<64xf32>
}

// -----

// CHECK-LABEL: entry @alignment_updated_by_offset
// CHECK-SAME: %[[PTR_IN:.*]]: tile<ptr<f32>>, %[[PTR_OUT:.*]]: tile<ptr<f32>>
// CHECK: %[[PTR_IN_OFFSET:.*]] = offset %[[PTR_IN]], %{{.*}}
// CHECK: %[[PTR_IN_ALIGNED:.*]] = assume div_by<16>, %[[PTR_IN_OFFSET]]
// CHECK: make_tensor_view %[[PTR_IN_ALIGNED]]
// CHECK: %[[PTR_OUT_ALIGNED:.*]] = assume div_by<128>, %[[PTR_OUT]]
// CHECK: make_tensor_view %[[PTR_OUT_ALIGNED]]
nv_tensor_ir.graph @alignment_updated_by_offset(
    %arg0: tensor<64xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<alignment = 128>}) ->
    (tensor<32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<alignment = 128>})
    attributes {tile_size = array<i32: 32>} {
  %out = slice %arg0 starts = [4] limits = [36] strides = [1] : tensor<64xf32> -> tensor<32xf32>
  results %out : tensor<32xf32>
}
