// RUN: tensor_ir-opt %s -tir-bufferize -tir-normalize -tile-analyzer -tile-selection | \
// RUN:   FileCheck %s --check-prefix=SELECT
// RUN: tensor_ir-opt %s -tir-bufferize -tir-normalize \
// RUN:   -test-tiling-evaluator="tile-shape=32,128 reduction-tile-size=128" | \
// RUN:   FileCheck %s --check-prefix=EVAL

// The reduction keeps the unit axis of its result and reads the shared
// producer directly.
// SELECT-LABEL: func.func @softmax_shared_input_dispatch
// SELECT: compute({{.*}}) <tile_size = [
// SELECT: %[[EXP:.*]] = exp
// SELECT: reduce(%[[EXP]]) <dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64x1xf32>
// EVAL-LABEL: func.func @softmax_shared_input_dispatch
// EVAL: "blocks:2 storage:{{[0-9]+}} memAccess:3 memCost:1536"
nv_tensor_ir.graph @softmax_shared_input(%in: tensor<64x128xf32>) -> tensor<64x128xf32> {
  %exp_c1 = nv_tensor_ir.exp %in : tensor<64x128xf32>
  %v1_c1 = nv_tensor_ir.reshape %exp_c1 : tensor<64x128xf32> -> tensor<64x1x128xf32>
  %v2_c1 = nv_tensor_ir.reduce(%v1_c1) <dimensions = [2], reduction_mode = <add>> : tensor<64x1x128xf32> -> tensor<64x1xf32>
  %broadcast_c1 = nv_tensor_ir.broadcast %v2_c1 : tensor<64x1xf32> -> tensor<64x128xf32>
  %div_c1 = nv_tensor_ir.div %exp_c1, %broadcast_c1 : tensor<64x128xf32>
  results %div_c1 : tensor<64x128xf32>
}

// A reduction result that is broadcast along a leading axis takes that axis
// through a unit reshape inside the computation.
// SELECT-LABEL: func.func @softmax_columns_dispatch
// SELECT: compute({{.*}}) <tile_size = [
// SELECT: %[[SUM:.*]] = reduce
// SELECT-SAME: tensor<64x128xf32> -> tensor<64xf32>
// SELECT: %[[ROW:.*]] = reshape %[[SUM]] : tensor<64xf32> -> tensor<1x64xf32>
// SELECT: broadcast %[[ROW]] : tensor<1x64xf32> -> tensor<128x64xf32>
// EVAL-LABEL: func.func @softmax_columns_dispatch
// EVAL: "blocks:4 storage:{{[0-9]+}} memAccess:3 memCost:1536"
nv_tensor_ir.graph @softmax_columns(%in: tensor<128x64xf32>) -> tensor<128x64xf32> {
  %exp = nv_tensor_ir.exp %in : tensor<128x64xf32>
  %sum = nv_tensor_ir.reduce(%exp) <dimensions = [0], reduction_mode = <add>> : tensor<128x64xf32> -> tensor<64xf32>
  %row = nv_tensor_ir.reshape %sum : tensor<64xf32> -> tensor<1x64xf32>
  %broadcast = nv_tensor_ir.broadcast %row : tensor<1x64xf32> -> tensor<128x64xf32>
  %div = nv_tensor_ir.div %exp, %broadcast : tensor<128x64xf32>
  results %div : tensor<128x64xf32>
}
