// RUN: tensor_ir-opt -layout-propagation-pipeline -split-input-file %s | FileCheck %s

// Each piece between the seams of a concatenation forms a computation. The
// grids of the computations merge into one kernel, and each piece stores
// its part of the result.

// CHECK-LABEL: entry @test_concat_1way
// CHECK-COUNT-1: store_view_tko
// CHECK-NOT: store_view_tko
// CHECK: return
nv_tensor_ir.graph @test_concat_1way(
    %arg0: tensor<32x16xf32>
    ) -> (tensor<32x16xf32>) {
  %out = concatenate %arg0 dimension = 0
    : (tensor<32x16xf32>) -> tensor<32x16xf32>
  results %out : tensor<32x16xf32>
}

// -----

// CHECK-LABEL: entry @test_concat_across_columns
// CHECK-COUNT-2: store_view_tko
// CHECK-NOT: store_view_tko
// CHECK: return
nv_tensor_ir.graph @test_concat_across_columns(
    %arg0: tensor<32x32xf32>,
    %arg1: tensor<48x32xf32>
    ) -> (tensor<80x32xf32>) {
  %out = concatenate %arg0, %arg1 dimension = 0
    : (tensor<32x32xf32>,
       tensor<48x32xf32>) -> tensor<80x32xf32>
  results %out : tensor<80x32xf32>
}

// -----

// CHECK-LABEL: entry @test_concat_across_rows
// CHECK-COUNT-2: store_view_tko
// CHECK-NOT: store_view_tko
// CHECK: return
nv_tensor_ir.graph @test_concat_across_rows(
    %arg0: tensor<32x32xf32>,
    %arg1: tensor<32x48xf32>
    ) -> (tensor<32x80xf32>) {
  %out = concatenate %arg0, %arg1 dimension = 1
    : (tensor<32x32xf32>,
       tensor<32x48xf32>) -> tensor<32x80xf32>
  results %out : tensor<32x80xf32>
}

// -----

// CHECK-LABEL: entry @test_concat_3way
// CHECK-COUNT-3: store_view_tko
// CHECK-NOT: store_view_tko
// CHECK: return
nv_tensor_ir.graph @test_concat_3way(
    %arg0: tensor<32x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 32]>},
    %arg1: tensor<32x48xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 32]>},
    %arg2: tensor<32x64xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 32]>}
    ) -> (tensor<32x144xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 32]>}) {
  %out = concatenate %arg0, %arg1, %arg2 dimension = 1
    : (tensor<32x32xf32>,
       tensor<32x48xf32>,
       tensor<32x64xf32>) -> tensor<32x144xf32>
  results %out : tensor<32x144xf32>
}

// -----

// CHECK-LABEL: entry @test_concat_nested
// CHECK-COUNT-4: store_view_tko
// CHECK-NOT: store_view_tko
// CHECK: return
nv_tensor_ir.graph @test_concat_nested(
    %arg0: tensor<32x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 32]>},
    %arg1: tensor<32x48xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 32]>},
    %arg2: tensor<32x64xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 32]>},
    %arg3: tensor<32x80xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 32]>}
    ) -> (tensor<32x224xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 32]>}) {
  %lhs = concatenate %arg0, %arg1 dimension = 1
    : (tensor<32x32xf32>,
       tensor<32x48xf32>) -> tensor<32x80xf32>
  %rhs = concatenate %arg2, %arg3 dimension = 1
    : (tensor<32x64xf32>,
       tensor<32x80xf32>) -> tensor<32x144xf32>
  %out = concatenate %lhs, %rhs dimension = 1
    : (tensor<32x80xf32>,
       tensor<32x144xf32>) -> tensor<32x224xf32>
  results %out : tensor<32x224xf32>
}

// -----

// CHECK-LABEL: entry @test_concat_transpose_col_major
// CHECK-COUNT-2: store_view_tko
// CHECK-NOT: store_view_tko
// CHECK: return
nv_tensor_ir.graph @test_concat_transpose_col_major(
    %arg0: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8]>},
    %arg1: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8]>}
    ) -> (tensor<8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8]>}) {
  %tr = transpose %arg0 permutation = [1, 0]
    : tensor<8x8xf32> -> tensor<8x8xf32>
  %out = concatenate %tr, %arg1 dimension = 1
    : (tensor<8x8xf32>,
       tensor<8x8xf32>) -> tensor<8x16xf32>
  results %out : tensor<8x16xf32>
}

// -----

// CHECK-LABEL: entry @fused_concatenate
// CHECK-COUNT-3: store_view_tko
// CHECK-NOT: store_view_tko
// CHECK: return
nv_tensor_ir.graph @fused_concatenate(
    %arg0: tensor<20xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1]>}
    ) -> (tensor<22xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1]>}) {
  %s0 = slice %arg0 starts = [19] limits = [20] strides = [1] : tensor<20xf32> -> tensor<1xf32>
  %c0 = nv_tensor_ir.constant dense<-0.59> : tensor<1xf32>
  %a0 = add %s0, %c0 : tensor<1xf32>
  %s1 = slice %arg0 starts = [0] limits = [1] strides = [1] : tensor<20xf32> -> tensor<1xf32>
  %c1 = nv_tensor_ir.constant dense<0.59> : tensor<1xf32>
  %a1 = add %s1, %c1 : tensor<1xf32>
  %0 = concatenate %arg0, %a0, %a1 dimension = 0
    : (tensor<20xf32>,
       tensor<1xf32>,
       tensor<1xf32>) -> tensor<22xf32>
  results %0 : tensor<22xf32>
}

// -----

// CHECK-LABEL: entry @pruned_concatenate
// CHECK-COUNT-2: store_view_tko
// CHECK-NOT: store_view_tko
// CHECK: return
nv_tensor_ir.graph @pruned_concatenate(
    %in0: tensor<8x2xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [2, 1]>},
    %in1: tensor<8x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [4, 1]>},
    %in2: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
    ) -> (tensor<8x10xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [10, 1]>}) {
  %concat = concatenate %in0, %in1, %in2 dimension = 1
    : (tensor<8x2xf32>,
       tensor<8x4xf32>,
       tensor<8x8xf32>) -> tensor<8x14xf32>
  %out = slice %concat starts = [0, 2] limits = [8, 12] strides = [1, 1] : tensor<8x14xf32> -> tensor<8x10xf32>
  results %out : tensor<8x10xf32>
}

// -----

// CHECK-LABEL: entry @self_ref_pruned_concatenate
// CHECK-COUNT-2: store_view_tko
// CHECK-NOT: store_view_tko
// CHECK: return
nv_tensor_ir.graph @self_ref_pruned_concatenate(
    %arg0: tensor<8x2xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [2, 1]>},
    %arg1: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
    ) -> (tensor<8x10xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [10, 1]>}) {
  %c = nv_tensor_ir.constant dense<0.5> : tensor<8x2xf32>
  %v = add %arg0, %c : tensor<8x2xf32>
  %concat = concatenate %v, %arg1, %v dimension = 1
    : (tensor<8x2xf32>,
       tensor<8x8xf32>,
       tensor<8x2xf32>) -> tensor<8x12xf32>
  %out = slice %concat starts = [0, 2] limits = [8, 12] strides = [1, 1] : tensor<8x12xf32> -> tensor<8x10xf32>
  results %out : tensor<8x10xf32>
}

// -----

// CHECK-LABEL: entry @fused_concatenate
// CHECK-COUNT-3: store_view_tko
// CHECK-NOT: store_view_tko
// CHECK: return
nv_tensor_ir.graph @fused_concatenate(%arg0: tensor<20xf32>) -> tensor<22xf32> {
  %s0 = slice %arg0 starts = [19] limits = [20] strides = [1] : tensor<20xf32> -> tensor<1xf32>
  %c0 = nv_tensor_ir.constant dense<-0.59> : tensor<1xf32>
  %a0 = add %s0, %c0 : tensor<1xf32>
  %s1 = slice %arg0 starts = [0] limits = [1] strides = [1] : tensor<20xf32> -> tensor<1xf32>
  %c1 = nv_tensor_ir.constant dense<0.59> : tensor<1xf32>
  %a1 = add %s1, %c1 : tensor<1xf32>
  %0 = concatenate %arg0, %a0, %a1 dimension = 0 : (tensor<20xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<22xf32>
  results %0 : tensor<22xf32>
}

// -----

// CHECK-LABEL: entry @pruned_concatenate
// CHECK-COUNT-2: store_view_tko
// CHECK-NOT: store_view_tko
// CHECK: return
nv_tensor_ir.graph @pruned_concatenate(%in0: tensor<8x2xf32>, %in1: tensor<8x4xf32>, %in2: tensor<8x8xf32>) -> tensor<8x10xf32> {
  %concat = concatenate %in0, %in1, %in2 dimension = 1 : (tensor<8x2xf32>, tensor<8x4xf32>, tensor<8x8xf32>) -> tensor<8x14xf32>
  %out = slice %concat starts = [0, 2] limits = [8, 12] strides = [1, 1] : tensor<8x14xf32> -> tensor<8x10xf32>
  results %out : tensor<8x10xf32>
}

// -----

// CHECK-LABEL: entry @self_ref_pruned_concatenate
// CHECK-COUNT-2: store_view_tko
// CHECK-NOT: store_view_tko
// CHECK: return
nv_tensor_ir.graph @self_ref_pruned_concatenate(%arg0: tensor<8x2xf32>, %arg1: tensor<8x8xf32>) -> tensor<8x10xf32> {
  %c = nv_tensor_ir.constant dense<0.5> : tensor<8x2xf32>
  %v = add %arg0, %c : tensor<8x2xf32>
  %concat = concatenate %v, %arg1, %v dimension = 1 : (tensor<8x2xf32>, tensor<8x8xf32>, tensor<8x2xf32>) -> tensor<8x12xf32>
  %out = slice %concat starts = [0, 2] limits = [8, 12] strides = [1, 1] : tensor<8x12xf32> -> tensor<8x10xf32>
  results %out : tensor<8x10xf32>
}
