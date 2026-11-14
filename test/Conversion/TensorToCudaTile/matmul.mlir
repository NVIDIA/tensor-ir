// RUN: tensor_ir-opt -materialize-default-strides -discover-iteration-space-info -convert-tensor-to-cuda-tile="codegen-strategy=affine_map" -split-input-file %s | FileCheck %s


// CHECK-LABEL: @matmul_tf32_static
// CHECK: mmaf %{{.*}}, %{{.*}}, %{{.*}} : tile<{{.*}}xtf32>, tile<{{.*}}xtf32>, tile<{{.*}}xf32>
nv_tensor_ir.graph @matmul_tf32_static(
  %a: tensor<128x64xf32>,
  %b: tensor<64x128xf32>) -> (
    tensor<128x128xf32>) {
  %c = matmul(%a, %b) input_precision = <tf32> : (tensor<128x64xf32>, tensor<64x128xf32>) -> tensor<128x128xf32>
  results %c : tensor<128x128xf32>
}

// -----

// CHECK-LABEL: entry @matmul_f32_static
//  CHECK-SAME: (%[[A_PTR:.+]]: tile<ptr<f32>>, %[[B_PTR:.+]]: tile<ptr<f32>>, %[[OUT_PTR:.+]]: tile<ptr<f32>>)
//       CHECK:    %[[TVIEW_A:.+]] = make_tensor_view %[[A_PTR]], shape = [128, 64], strides = [64, 1] : tensor_view<128x64xf32, strides=[64,1]>
//       CHECK:    %[[PVIEW_A_PADDED:.+]] = make_partition_view %[[TVIEW_A]] : partition_view<tile=(2x2), padding_value = zero, tensor_view<128x64xf32, strides=[64,1]>>
//       CHECK:    %[[TVIEW_B:.+]] = make_tensor_view %[[B_PTR]], shape = [64, 128], strides = [128, 1] : tensor_view<64x128xf32, strides=[128,1]>
//       CHECK:    %[[PVIEW_B_PADDED:.+]] = make_partition_view %[[TVIEW_B]] : partition_view<tile=(2x2), padding_value = zero, tensor_view<64x128xf32, strides=[128,1]>>
//       CHECK:    %[[TVIEW_OUT:.+]] = make_tensor_view %[[OUT_PTR]], shape = [128, 128], strides = [128, 1] : tensor_view<128x128xf32, strides=[128,1]>
//       CHECK:    %[[BID_X:.+]], %[[BID_Y:.+]], %[[BID_Z:.+]] = get_tile_block_id : tile<i32>
//       CHECK:    %[[PVIEW_A_SHAPE:.+]] = make_partition_view %[[TVIEW_A]] : partition_view<tile=(2x2), tensor_view<128x64xf32, strides=[64,1]>>
//       CHECK:    %[[SHAPE_A:.+]]:2 = get_index_space_shape %[[PVIEW_A_SHAPE]] : partition_view<tile=(2x2), tensor_view<128x64xf32, strides=[64,1]>> -> tile<i32>
//       CHECK:    %[[PVIEW_B_SHAPE:.+]] = make_partition_view %[[TVIEW_B]] : partition_view<tile=(2x2), tensor_view<64x128xf32, strides=[128,1]>>
//       CHECK:    %[[SHAPE_B:.+]]:2 = get_index_space_shape %[[PVIEW_B_SHAPE]] : partition_view<tile=(2x2), tensor_view<64x128xf32, strides=[128,1]>> -> tile<i32>
//       CHECK:    %[[LB:.+]] = constant <i32: 0> : tile<i32>
//       CHECK:    %[[STEP:.+]] = constant <i32: 1> : tile<i32>
//       CHECK:    %[[ACC_INIT:.+]] = constant <f32: 0.000000e+00> : tile<2x2xf32>
//       CHECK:    %[[FOR:.+]] = for %[[K_IDX:.+]] in (%[[LB]] to %[[SHAPE_B]]#0, step %[[STEP]]) : tile<i32> iter_values(%[[ACC:.+]] = %[[ACC_INIT]]) -> (tile<2x2xf32>) {
//       CHECK:      %[[BID_N:.+]] = remi %[[BID_X]], %[[SHAPE_B]]#1 unsigned : tile<i32>
//       CHECK:      %[[BID_M_DIV:.+]] = divi %[[BID_X]], %[[SHAPE_B]]#1 unsigned : tile<i32>
//       CHECK:      %[[BID_M:.+]] = remi %[[BID_M_DIV]], %[[SHAPE_A]]#0 unsigned : tile<i32>
//       CHECK:      %[[TILE_A:.+]], {{.*}} = load_view_tko weak %[[PVIEW_A_PADDED]][%[[BID_M]], %[[K_IDX]]] :{{.*}}-> tile<2x2xf32>, token
//       CHECK:      %[[BID_N_B:.+]] = remi %[[BID_X]], %[[SHAPE_B]]#1 unsigned : tile<i32>
//       CHECK:      %[[BID_M_DIV_B:.+]] = divi %[[BID_X]], %[[SHAPE_B]]#1 unsigned : tile<i32>
//       CHECK:      %[[BID_M_B:.+]] = remi %[[BID_M_DIV_B]], %[[SHAPE_A]]#0 unsigned : tile<i32>
//       CHECK:      %[[TILE_B:.+]], {{.*}} = load_view_tko weak %[[PVIEW_B_PADDED]][%[[K_IDX]], %[[BID_N_B]]] :{{.*}}-> tile<2x2xf32>, token
//       CHECK:      %[[MMA:.+]] = mmaf %[[TILE_A]], %[[TILE_B]], %[[ACC]] : tile<2x2xf32>, tile<2x2xf32>, tile<2x2xf32>
//       CHECK:      continue %[[MMA]] : tile<2x2xf32>
//       CHECK:    }
//       CHECK:    %[[PVIEW_OUT:.+]] = make_partition_view %[[TVIEW_OUT]] : partition_view<tile=(2x2), tensor_view<128x128xf32, strides=[128,1]>>
//       CHECK:    %[[OUT_N:.+]] = remi %[[BID_X]], %[[SHAPE_B]]#1 unsigned : tile<i32>
//       CHECK:    %[[OUT_M_DIV:.+]] = divi %[[BID_X]], %[[SHAPE_B]]#1 unsigned : tile<i32>
//       CHECK:    %[[OUT_M:.+]] = remi %[[OUT_M_DIV]], %[[SHAPE_A]]#0 unsigned : tile<i32>
//       CHECK:    store_view_tko weak %[[FOR]], %[[PVIEW_OUT]][%[[OUT_M]], %[[OUT_N]]] :{{.*}}-> token
//       CHECK:    return
module {
  nv_tensor_ir.graph @matmul_f32_static(
    %a: tensor<128x64xf32>,
    %b: tensor<64x128xf32>) -> (
      tensor<128x128xf32>) {
    %c = matmul(%a, %b) : (tensor<128x64xf32>, tensor<64x128xf32>) -> tensor<128x128xf32>
    results %c : tensor<128x128xf32>
  }
}

// -----

// CHECK-LABEL: entry @matmul_f16_static
//  CHECK-SAME: (%[[A_PTR:.+]]: tile<ptr<f16>>, %[[B_PTR:.+]]: tile<ptr<f16>>, %[[OUT_PTR:.+]]: tile<ptr<f16>>)
//       CHECK:    %[[TVIEW_A:.+]] = make_tensor_view %[[A_PTR]], shape = [128, 64], strides = [64, 1] : tensor_view<128x64xf16, strides=[64,1]>
//       CHECK:    %[[TVIEW_B:.+]] = make_tensor_view %[[B_PTR]], shape = [64, 128], strides = [128, 1] : tensor_view<64x128xf16, strides=[128,1]>
//       CHECK:    %[[TVIEW_OUT:.+]] = make_tensor_view %[[OUT_PTR]], shape = [128, 128], strides = [128, 1] : tensor_view<128x128xf16, strides=[128,1]>
//       CHECK:    %[[BID_X:.+]], %[[BID_Y:.+]], %[[BID_Z:.+]] = get_tile_block_id : tile<i32>
//       CHECK:    %[[PVIEW_A_SHAPE:.+]] = make_partition_view %[[TVIEW_A]] : partition_view<tile=(2x2), tensor_view<128x64xf16, strides=[64,1]>>
//       CHECK:    %[[SHAPE_A:.+]]:2 = get_index_space_shape %[[PVIEW_A_SHAPE]] : partition_view<tile=(2x2), tensor_view<128x64xf16, strides=[64,1]>> -> tile<i32>
//       CHECK:    %[[PVIEW_B_SHAPE:.+]] = make_partition_view %[[TVIEW_B]] : partition_view<tile=(2x2), tensor_view<64x128xf16, strides=[128,1]>>
//       CHECK:    %[[SHAPE_B:.+]]:2 = get_index_space_shape %[[PVIEW_B_SHAPE]] : partition_view<tile=(2x2), tensor_view<64x128xf16, strides=[128,1]>> -> tile<i32>
//       CHECK:    %[[LB:.+]] = constant <i32: 0> : tile<i32>
//       CHECK:    %[[STEP:.+]] = constant <i32: 1> : tile<i32>
//       CHECK:    %[[ACC_INIT:.+]] = constant <f16: 0.000000e+00> : tile<2x2xf16>
//       CHECK:    %[[FOR:.+]] = for %[[K_IDX:.+]] in (%[[LB]] to %[[SHAPE_B]]#0, step %[[STEP]]) : tile<i32> iter_values(%[[ACC:.+]] = %[[ACC_INIT]]) -> (tile<2x2xf16>) {
//       CHECK:      %[[TILE_A:.+]], {{.*}} = load_view_tko weak %{{.+}}[%{{.+}}, %[[K_IDX]]] :{{.*}}-> tile<2x2xf16>, token
//       CHECK:      %[[TILE_B:.+]], {{.*}} = load_view_tko weak %{{.+}}[%[[K_IDX]], %{{.+}}] :{{.*}}-> tile<2x2xf16>, token
//       CHECK:      %[[MMA:.+]] = mmaf %[[TILE_A]], %[[TILE_B]], %[[ACC]] : tile<2x2xf16>, tile<2x2xf16>, tile<2x2xf16>
//       CHECK:      continue %[[MMA]] : tile<2x2xf16>
//       CHECK:    }
//       CHECK:    store_view_tko weak %[[FOR]], %{{.+}}[%{{.+}}, %{{.+}}] :{{.*}}-> token
//       CHECK:    return
module {
  nv_tensor_ir.graph @matmul_f16_static(
    %a: tensor<128x64xf16>,
    %b: tensor<64x128xf16>) -> (
      tensor<128x128xf16>) {
    %c = matmul(%a, %b) : (tensor<128x64xf16>, tensor<64x128xf16>) -> tensor<128x128xf16>
    results %c : tensor<128x128xf16>
  }
}

// -----

// CHECK-LABEL: entry @matmul_f32_dynamic
//  CHECK-SAME: (%[[A_PTR:.+]]: tile<ptr<f32>>,{{.*}}%[[B_PTR:.+]]: tile<ptr<f32>>,{{.*}}%[[OUT_PTR:.+]]: tile<ptr<f32>>,{{.*}})
//       CHECK:    %[[TVIEW_A:.+]] = make_tensor_view %[[A_PTR]],{{.*}}: tile<i32> -> tensor_view<?x?xf32, strides=[?,1]>
//       CHECK:    %[[TVIEW_B:.+]] = make_tensor_view %[[B_PTR]],{{.*}}: tile<i32> -> tensor_view<?x?xf32, strides=[?,1]>
//       CHECK:    %[[TVIEW_OUT:.+]] = make_tensor_view %[[OUT_PTR]],{{.*}}: tile<i32> -> tensor_view<?x?xf32, strides=[?,1]>
//       CHECK:    %[[BID_X:.+]], %[[BID_Y:.+]], %[[BID_Z:.+]] = get_tile_block_id : tile<i32>
//       CHECK:    %[[PVIEW_A_SHAPE:.+]] = make_partition_view %[[TVIEW_A]] : partition_view<tile=(2x2), tensor_view<?x?xf32, strides=[?,1]>>
//       CHECK:    %[[SHAPE_A:.+]]:2 = get_index_space_shape %[[PVIEW_A_SHAPE]] : partition_view<tile=(2x2), tensor_view<?x?xf32, strides=[?,1]>> -> tile<i32>
//       CHECK:    %[[PVIEW_B_SHAPE:.+]] = make_partition_view %[[TVIEW_B]] : partition_view<tile=(2x2), tensor_view<?x?xf32, strides=[?,1]>>
//       CHECK:    %[[SHAPE_B:.+]]:2 = get_index_space_shape %[[PVIEW_B_SHAPE]] : partition_view<tile=(2x2), tensor_view<?x?xf32, strides=[?,1]>> -> tile<i32>
//       CHECK:    %[[LB:.+]] = constant <i32: 0> : tile<i32>
//       CHECK:    %[[STEP:.+]] = constant <i32: 1> : tile<i32>
//       CHECK:    %[[ACC_INIT:.+]] = constant <f32: 0.000000e+00> : tile<2x2xf32>
//       CHECK:    %[[FOR:.+]] = for %[[K_IDX:.+]] in (%[[LB]] to %[[SHAPE_B]]#0, step %[[STEP]]) : tile<i32> iter_values(%[[ACC:.+]] = %[[ACC_INIT]]) -> (tile<2x2xf32>) {
//       CHECK:      %[[TILE_A:.+]], {{.*}} = load_view_tko weak %{{.+}}[%{{.+}}, %[[K_IDX]]] :{{.*}}-> tile<2x2xf32>, token
//       CHECK:      %[[TILE_B:.+]], {{.*}} = load_view_tko weak %{{.+}}[%[[K_IDX]], %{{.+}}] :{{.*}}-> tile<2x2xf32>, token
//       CHECK:      %[[MMA:.+]] = mmaf %[[TILE_A]], %[[TILE_B]], %[[ACC]] : tile<2x2xf32>, tile<2x2xf32>, tile<2x2xf32>
//       CHECK:      continue %[[MMA]] : tile<2x2xf32>
//       CHECK:    }
//       CHECK:    store_view_tko weak %[[FOR]], %{{.+}}[%{{.+}}, %{{.+}}] :{{.*}}-> token
//       CHECK:    return
module {
  nv_tensor_ir.graph @matmul_f32_dynamic(
    %a: tensor<?x?xf32>,
    %b: tensor<?x?xf32>) -> (
      tensor<?x?xf32>) {
    %c = matmul(%a, %b) : (tensor<?x?xf32>, tensor<?x?xf32>) -> tensor<?x?xf32>
    results %c : tensor<?x?xf32>
  }
}

// -----

// CHECK-LABEL: entry @matmul_f16_dynamic
//  CHECK-SAME: (%[[A_PTR:.+]]: tile<ptr<f16>>,{{.*}}%[[B_PTR:.+]]: tile<ptr<f16>>,{{.*}}%[[OUT_PTR:.+]]: tile<ptr<f16>>,{{.*}})
//       CHECK:    %[[TVIEW_A:.+]] = make_tensor_view %[[A_PTR]],{{.*}}: tile<i32> -> tensor_view<?x?xf16, strides=[?,1]>
//       CHECK:    %[[TVIEW_B:.+]] = make_tensor_view %[[B_PTR]],{{.*}}: tile<i32> -> tensor_view<?x?xf16, strides=[?,1]>
//       CHECK:    %[[TVIEW_OUT:.+]] = make_tensor_view %[[OUT_PTR]],{{.*}}: tile<i32> -> tensor_view<?x?xf16, strides=[?,1]>
//       CHECK:    %[[BID_X:.+]], %[[BID_Y:.+]], %[[BID_Z:.+]] = get_tile_block_id : tile<i32>
//       CHECK:    %[[PVIEW_A_SHAPE:.+]] = make_partition_view %[[TVIEW_A]] : partition_view<tile=(2x2), tensor_view<?x?xf16, strides=[?,1]>>
//       CHECK:    %[[SHAPE_A:.+]]:2 = get_index_space_shape %[[PVIEW_A_SHAPE]] : partition_view<tile=(2x2), tensor_view<?x?xf16, strides=[?,1]>> -> tile<i32>
//       CHECK:    %[[PVIEW_B_SHAPE:.+]] = make_partition_view %[[TVIEW_B]] : partition_view<tile=(2x2), tensor_view<?x?xf16, strides=[?,1]>>
//       CHECK:    %[[SHAPE_B:.+]]:2 = get_index_space_shape %[[PVIEW_B_SHAPE]] : partition_view<tile=(2x2), tensor_view<?x?xf16, strides=[?,1]>> -> tile<i32>
//       CHECK:    %[[LB:.+]] = constant <i32: 0> : tile<i32>
//       CHECK:    %[[STEP:.+]] = constant <i32: 1> : tile<i32>
//       CHECK:    %[[ACC_INIT:.+]] = constant <f16: 0.000000e+00> : tile<2x2xf16>
//       CHECK:    %[[FOR:.+]] = for %[[K_IDX:.+]] in (%[[LB]] to %[[SHAPE_B]]#0, step %[[STEP]]) : tile<i32> iter_values(%[[ACC:.+]] = %[[ACC_INIT]]) -> (tile<2x2xf16>) {
//       CHECK:      %[[TILE_A:.+]], {{.*}} = load_view_tko weak %{{.+}}[%{{.+}}, %[[K_IDX]]] :{{.*}}-> tile<2x2xf16>, token
//       CHECK:      %[[TILE_B:.+]], {{.*}} = load_view_tko weak %{{.+}}[%[[K_IDX]], %{{.+}}] :{{.*}}-> tile<2x2xf16>, token
//       CHECK:      %[[MMA:.+]] = mmaf %[[TILE_A]], %[[TILE_B]], %[[ACC]] : tile<2x2xf16>, tile<2x2xf16>, tile<2x2xf16>
//       CHECK:      continue %[[MMA]] : tile<2x2xf16>
//       CHECK:    }
//       CHECK:    store_view_tko weak %[[FOR]], %{{.+}}[%{{.+}}, %{{.+}}] :{{.*}}-> token
//       CHECK:    return
module {
  nv_tensor_ir.graph @matmul_f16_dynamic(
    %a: tensor<?x?xf16>,
    %b: tensor<?x?xf16>) -> (
      tensor<?x?xf16>) {
    %c = matmul(%a, %b) : (tensor<?x?xf16>, tensor<?x?xf16>) -> tensor<?x?xf16>
    results %c : tensor<?x?xf16>
  }
}

// -----

// Integer MMA must keep a zero i32 accumulator and preserve the signedness
// of both input tensors after converting their element types to signless i8.
// CHECK-LABEL: entry @signed_matmul
// CHECK: %[[ZERO:.+]] = constant <i32: 0> : tile<2x2xi32>
// CHECK: %[[LOOP:.+]] = for {{.*}} iter_values(%[[ACC:.+]] = %[[ZERO]])
// CHECK: %[[A:.+]], %{{.+}} = load_view_tko {{.*}} -> tile<2x2xi8>, token
// CHECK: %[[B:.+]], %{{.+}} = load_view_tko {{.*}} -> tile<2x2xi8>, token
// CHECK: %[[MMA:.+]] = mmai %[[A]], %[[B]], %[[ACC]] signed signed
// CHECK: continue %[[MMA]] : tile<2x2xi32>
// CHECK: store_view_tko weak %[[LOOP]],
nv_tensor_ir.graph @signed_matmul(%a: tensor<8x8xsi8>,
    %b: tensor<8x8xsi8>) -> tensor<8x8xsi32> {
  %r = matmul(%a, %b)
    : (tensor<8x8xsi8>, tensor<8x8xsi8>) -> tensor<8x8xsi32>
  results %r : tensor<8x8xsi32>
}

// -----

// CHECK-LABEL: entry @unsigned_matmul
// CHECK: %[[ZERO:.+]] = constant <i32: 0> : tile<2x2xi32>
// CHECK: %[[LOOP:.+]] = for {{.*}} iter_values(%[[ACC:.+]] = %[[ZERO]])
// CHECK: %[[A:.+]], %{{.+}} = load_view_tko {{.*}} -> tile<2x2xi8>, token
// CHECK: %[[B:.+]], %{{.+}} = load_view_tko {{.*}} -> tile<2x2xi8>, token
// CHECK: %[[MMA:.+]] = mmai %[[A]], %[[B]], %[[ACC]] unsigned unsigned
// CHECK: continue %[[MMA]] : tile<2x2xi32>
// CHECK: store_view_tko weak %[[LOOP]],
nv_tensor_ir.graph @unsigned_matmul(%a: tensor<8x8xui8>,
    %b: tensor<8x8xui8>) -> tensor<8x8xsi32> {
  %r = matmul(%a, %b)
    : (tensor<8x8xui8>, tensor<8x8xui8>) -> tensor<8x8xsi32>
  results %r : tensor<8x8xsi32>
}
