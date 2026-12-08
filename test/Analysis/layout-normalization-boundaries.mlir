// Bufferized program boundaries seed layout normalization with the strides of
// their buffers.
//
// RUN: tensor_ir-opt %s -split-input-file -o /dev/null \
// RUN:   --pass-pipeline='builtin.module(nv_tensor_ir.graph(materialize-default-strides),tir-bufferize,test-layout-normalization)' \
// RUN:   | FileCheck %s
// RUN: tensor_ir-opt %s -split-input-file -o /dev/null \
// RUN:   --pass-pipeline='builtin.module(nv_tensor_ir.graph(materialize-default-strides),tir-bufferize,test-layout-normalization{symbolic})' \
// RUN:   | FileCheck %s --check-prefix=SYMBOLIC

// CHECK-LABEL: layout normalization for @pointwise_dispatch{{$}}
// CHECK: root = composite_source<tensor_source<arg0, 0, "(4,8):(1,4)">, tensor_source<arg1, 0, "(4,8):(8,1)">>
// SYMBOLIC: iteration_space = (4, 8)
nv_tensor_ir.graph @pointwise(%a: tensor<4x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>},
    %b: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %out = add %a, %b : tensor<4x8xf32>
  results %out : tensor<4x8xf32>
}

// -----

// CHECK-LABEL: layout normalization for @reduction_dispatch{{$}}
// CHECK: root = domain_source<loops = [p0 = 4, p1 = 8, r2 = 16], result = (p0, p1), tensor_source<arg0, 0, "(4,8,16):(128,1,8)">[p0, p1, r2]>
// SYMBOLIC: iteration_space = (4, 8)
nv_tensor_ir.graph @reduction(%a: tensor<4x16x8xf32>) -> tensor<4x8xf32> {
  %out = reduce(%a)<dimensions = [1], reduction_mode = <add>> : tensor<4x16x8xf32> -> tensor<4x8xf32>
  results %out : tensor<4x8xf32>
}

// -----

// CHECK-LABEL: layout normalization for @two_results_dispatch{{$}}
// CHECK: root = composite_source<#0, composite_source<#0, tensor_source<arg1, 0, "(128):(1)">>> where #0 = composite_source<tensor_source<arg0, 0, "(128):(1)">, tensor_source<arg1, 0, "(128):(1)">>{{$}}
// CHECK-NEXT: result 0 layout =
// CHECK-NEXT: result 0 view = tensor_source<arg2, 0, "(128):(1)">
// CHECK-NEXT: result 1 layout =
// CHECK-NEXT: result 1 view = tensor_source<arg3, 0, "(128):(1)">
// SYMBOLIC: iteration_space = (128)
nv_tensor_ir.graph @two_results(%a: tensor<8x16xf32>, %b: tensor<8x16xf32>)
    -> (tensor<8x16xf32>, tensor<8x16xf32>) {
  %sum = add %a, %b : tensor<8x16xf32>
  %product = mul %sum, %b : tensor<8x16xf32>
  results %sum, %product : tensor<8x16xf32>, tensor<8x16xf32>
}

// -----

// Without declared strides, a dynamic boundary is row-major in both forms:
// bufferization keeps its identity layout, so its strides follow the extents.
// CHECK-LABEL: layout normalization for @row_major_dynamic_dispatch{{$}}
// CHECK: root = tensor_source<arg0, 0, "(?):(1)">
// SYMBOLIC: iteration_space = (128*s0)
nv_tensor_ir.graph @row_major_dynamic(%a: tensor<?x8x16xf32>) -> tensor<?x8x16xf32> {
  %out = abs %a : tensor<?x8x16xf32>
  results %out : tensor<?x8x16xf32>
}

// -----

// Dimension relations survive bufferization and allow normalized accesses to use the descriptor values directly, even when the intermediate reshape requires division.
// CHECK-LABEL: layout normalization for @declared_split_dispatch{{$}}
// CHECK: root = composite_source<tensor_source<arg0, 0, "(?):(1)">, tensor_source<arg1, 0, "(?):(1)">>
// SYMBOLIC: iteration_space = (4*s1)
nv_tensor_ir.graph @declared_split(%a: tensor<?xf32>, %b: tensor<?x4xf32>) -> tensor<?x4xf32> {
  %rows = dim %b dimension = 0 : tensor<?x4xf32>
  %four = arith.constant 4 : index
  %elements = arith.muli %rows, %four : index
  assume_shape %a, [%elements] : tensor<?xf32>
  %reshaped = reshape %a : tensor<?xf32> -> tensor<?x4xf32>
  %out = add %reshaped, %b : tensor<?x4xf32>
  results %out : tensor<?x4xf32>
}
