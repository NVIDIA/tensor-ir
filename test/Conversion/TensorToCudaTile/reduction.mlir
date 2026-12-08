// RUN: tensor_ir-opt -tir-expand-ops -layout-propagation-pipeline -split-input-file %s | FileCheck %s

// Test ReduceOp with add mode (sum reduction)

module {
// CHECK-LABEL: entry @reduction_op_add
// CHECK: %[[INPUT:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: %[[REDUCED:[^ ]+]] = reduce %[[INPUT]] dim=2 identities=[0.000000e+00 : f32]
// CHECK: addf {{.*}}
// CHECK: store_view_tko weak %[[REDUCED]],
  nv_tensor_ir.graph @reduction_op_add(%input: tensor<16x32x64xf32>{nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [2048, 64, 1]>}) -> (tensor<16x1x64xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [64, 64, 1]>}) {
    %result = reduce(%input) <
      dimensions = [1],
      reduction_mode = <add>> : tensor<16x32x64xf32> -> tensor<16x1x64xf32>
    results %result : tensor<16x1x64xf32>
  }
}

// -----

// Test ReduceOp with a dropped reduction dimension.

module {
// CHECK-LABEL: entry @reduction_dropped_rank
// CHECK: %[[INPUT:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: %[[REDUCED:[^ ]+]] = reduce %[[INPUT]] dim=2 identities=[0.000000e+00 : f32]
// CHECK: addf {{.*}}
// CHECK: store_view_tko weak %[[REDUCED]],
  nv_tensor_ir.graph @reduction_dropped_rank(
      %input: tensor<16x32x64xf32> {
        nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [2048, 64, 1]>})
      -> (tensor<16x64xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [64, 1]>}) {
    %result = reduce(%input) <
      dimensions = [1],
      reduction_mode = <add>> : tensor<16x32x64xf32> -> tensor<16x64xf32>
    results %result : tensor<16x64xf32>
  }
}

// -----
// Test ReduceOp with mul mode

module {
// CHECK-LABEL: entry @reduction_op_mul
// CHECK: %[[INPUT:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: %[[REDUCED:[^ ]+]] = reduce %[[INPUT]] dim=2 identities=[1.000000e+00 : f32]
// CHECK: mulf {{.*}}
// CHECK: store_view_tko weak %[[REDUCED]],
  nv_tensor_ir.graph @reduction_op_mul(%input: tensor<8x32x128xf32>{nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8, 256]>}) -> (tensor<8x1x128xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 1, 8]>}) {
    %result = reduce(%input) <
      dimensions = [1],
      reduction_mode = <mul>> : tensor<8x32x128xf32> -> tensor<8x1x128xf32>
    results %result : tensor<8x1x128xf32>
  }
}

// -----
// Test ReduceOp with avg mode (average)

module {
// CHECK-LABEL: entry @reduction_op_avg
// CHECK: %[[INPUT:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: %[[REDUCED:[^ ]+]] = reduce %[[INPUT]] dim=2 identities=[0.000000e+00 : f32]
// CHECK: addf {{.*}}
// CHECK: %[[FINAL:[^ ]+]] = divf %[[REDUCED]],
// CHECK: store_view_tko weak %[[FINAL]],
  nv_tensor_ir.graph @reduction_op_avg(%input: tensor<8x32x128xf32>{nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8, 256]>}) -> (tensor<8x1x128xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 1, 8]>}) {
    %result = reduce(%input) <
      dimensions = [1],
      reduction_mode = <avg>> : tensor<8x32x128xf32> -> tensor<8x1x128xf32>
    results %result : tensor<8x1x128xf32>
  }
}

// -----
// Test ReduceOp with min mode

module {
// CHECK-LABEL: entry @reduction_op_min
// CHECK: %[[INPUT:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: %[[REDUCED:[^ ]+]] = reduce %[[INPUT]] dim=2 identities=[0x7F800000 : f32]
// CHECK: minf {{.*}} propagate_nan
// CHECK: store_view_tko weak %[[REDUCED]],
  nv_tensor_ir.graph @reduction_op_min(%input: tensor<8x32x128xf32>{nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8, 256]>}) -> (tensor<8x1x128xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 1, 8]>}) {
    %result = reduce(%input) <
      dimensions = [1],
      reduction_mode = <min>> : tensor<8x32x128xf32> -> tensor<8x1x128xf32>
    results %result : tensor<8x1x128xf32>
  }
}

// -----
// Test ReduceOp with max mode

module {
// CHECK-LABEL: entry @reduction_op_max
// CHECK: %[[INPUT:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: %[[REDUCED:[^ ]+]] = reduce %[[INPUT]] dim=2 identities=[0xFF800000 : f32]
// CHECK: maxf {{.*}} propagate_nan
// CHECK: store_view_tko weak %[[REDUCED]],
  nv_tensor_ir.graph @reduction_op_max(%input: tensor<8x32x128xf32>{nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8, 256]>}) -> (tensor<8x1x128xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 1, 8]>}) {
    %result = reduce(%input) <
      dimensions = [1],
      reduction_mode = <max>> : tensor<8x32x128xf32> -> tensor<8x1x128xf32>
    results %result : tensor<8x1x128xf32>
  }
}

// -----
// Test ReduceOp with amax mode (absolute maximum)

module {
// CHECK-LABEL: entry @reduction_op_amax
// CHECK: %[[INPUT:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: %[[PROLOGUE:[^ ]+]] = absf %[[INPUT]]
// CHECK: %[[REDUCED:[^ ]+]] = reduce %[[PROLOGUE]] dim=2 identities=[0xFF800000 : f32]
// CHECK: maxf {{.*}} propagate_nan
// CHECK: store_view_tko weak %[[REDUCED]],
  nv_tensor_ir.graph @reduction_op_amax(%input: tensor<16x32x64xf32>{nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [2048, 64, 1]>}) -> (tensor<16x1x64xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [64, 64, 1]>}) {
    %result = reduce(%input) <
      dimensions = [1],
      reduction_mode = <amax>> : tensor<16x32x64xf32> -> tensor<16x1x64xf32>
    results %result : tensor<16x1x64xf32>
  }
}

// -----
// Test ReduceOp with norm1 mode (L1 norm)

module {
// CHECK-LABEL: entry @reduction_op_norm1
// CHECK: %[[INPUT:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: %[[PROLOGUE:[^ ]+]] = absf %[[INPUT]]
// CHECK: %[[REDUCED:[^ ]+]] = reduce %[[PROLOGUE]] dim=2 identities=[0.000000e+00 : f32]
// CHECK: addf {{.*}}
// CHECK: store_view_tko weak %[[REDUCED]],
  nv_tensor_ir.graph @reduction_op_norm1(%input: tensor<8x32x128xf32>{nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8, 256]>}) -> (tensor<8x1x128xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 1, 8]>}) {
    %result = reduce(%input) <
      dimensions = [1],
      reduction_mode = <norm1>> : tensor<8x32x128xf32> -> tensor<8x1x128xf32>
    results %result : tensor<8x1x128xf32>
  }
}

// -----
// Test ReduceOp with norm2 mode (L2 norm)

module {
// CHECK-LABEL: entry @reduction_op_norm2
// CHECK: %[[INPUT:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: %[[PROLOGUE:[^ ]+]] = mulf %[[INPUT]], %[[INPUT]]
// CHECK: %[[REDUCED:[^ ]+]] = reduce %[[PROLOGUE]] dim=2 identities=[0.000000e+00 : f32]
// CHECK: addf {{.*}}
// CHECK: %[[FINAL:[^ ]+]] = sqrt %[[REDUCED]]
// CHECK: store_view_tko weak %[[FINAL]],
  nv_tensor_ir.graph @reduction_op_norm2(%input: tensor<8x32x128xf32>{nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8, 256]>}) -> (tensor<8x1x128xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 1, 8]>}) {
    %result = reduce(%input) <
      dimensions = [1],
      reduction_mode = <norm2>> : tensor<8x32x128xf32> -> tensor<8x1x128xf32>
    results %result : tensor<8x1x128xf32>
  }
}

// -----
// Test ReduceOp with mul_no_zeros mode

module {
// CHECK-LABEL: entry @reduction_op_mul_no_zeros
// CHECK: %[[INPUT:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: %[[IS_ZERO:[^ ]+]] = cmpf equal ordered %[[INPUT]],
// CHECK: %[[PROLOGUE:[^ ]+]] = select %[[IS_ZERO]], {{.*}}, %[[INPUT]]
// CHECK: %[[REDUCED:[^ ]+]] = reduce %[[PROLOGUE]] dim=2 identities=[1.000000e+00 : f32]
// CHECK: mulf {{.*}}
// CHECK: store_view_tko weak %[[REDUCED]],
  nv_tensor_ir.graph @reduction_op_mul_no_zeros(%input: tensor<8x32x128xf32>{nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8, 256]>}) -> (tensor<8x1x128xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 1, 8]>}) {
    %result = reduce(%input) <
      dimensions = [1],
      reduction_mode = <mul_no_zeros>> : tensor<8x32x128xf32> -> tensor<8x1x128xf32>
    results %result : tensor<8x1x128xf32>
  }
}
