// RUN: tensor_ir-opt -layout-propagation-pipeline -split-input-file %s | FileCheck %s

// Reductions, broadcasts, and pointwise operations retain their SSA dependencies.

// -----

module {
// CHECK-LABEL: entry @reduce_broadcast_transition
// CHECK: %[[INPUT:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: %[[REDUCED:[^ ]+]] = reduce %[[INPUT]]
// CHECK: %[[KEPT:[^ ]+]] = reshape %[[REDUCED]]
// CHECK: %[[BROADCAST:[^ ]+]] = broadcast %[[KEPT]]
// CHECK: %[[BIAS:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: %[[SUM:[^ ]+]] = addf %[[BROADCAST]], %[[BIAS]]
// CHECK: store_view_tko weak %[[SUM]],
  nv_tensor_ir.graph @reduce_broadcast_transition(
      %input: tensor<16x32x64xf32>,
      %bias: tensor<16x48x64xf32>
  ) -> tensor<16x48x64xf32> {
    %reduced = reduce(%input) <dimensions = [1], reduction_mode = <add>>
        : tensor<16x32x64xf32> -> tensor<16x1x64xf32>

    %broadcast = broadcast %reduced : tensor<16x1x64xf32> -> tensor<16x48x64xf32>

    %result = add %broadcast, %bias : tensor<16x48x64xf32>
    results %result : tensor<16x48x64xf32>
  }
}

// -----

// Broadcasted inputs feed a multiplication before reduction and result expansion.

module {
// CHECK-LABEL: entry @broadcast_reduce_broadcast
// CHECK: %[[INPUT:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: %[[ROWS:[^ ]+]] = reshape %[[INPUT]]
// CHECK: %[[EXPANDED:[^ ]+]] = broadcast %[[ROWS]]
// CHECK: %[[PEER:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: %[[PRODUCT:[^ ]+]] = mulf %[[EXPANDED]], %[[PEER]]
// CHECK: %[[REDUCED:[^ ]+]] = reduce %[[PRODUCT]]
// CHECK: %[[KEPT:[^ ]+]] = reshape %[[REDUCED]]
// CHECK: %[[BROADCAST:[^ ]+]] = broadcast %[[KEPT]]
// CHECK: %[[BIAS:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: %[[SUM:[^ ]+]] = addf %[[BROADCAST]], %[[BIAS]]
// CHECK: store_view_tko weak %[[SUM]],
  nv_tensor_ir.graph @broadcast_reduce_broadcast(
      %inputA: tensor<16x1x64xf32>,
      %inputC: tensor<16x32x64xf32>,
      %inputB: tensor<16x48x64xf32>
  ) -> (tensor<16x48x64xf32>) {
    %broadcast1 = broadcast %inputA : tensor<16x1x64xf32> -> tensor<16x32x64xf32>
    %mul_result = mul %broadcast1, %inputC : tensor<16x32x64xf32>
    %reduced = reduce(%mul_result) <dimensions = [1], reduction_mode = <add>>
        : tensor<16x32x64xf32> -> tensor<16x1x64xf32>
    %broadcast2 = broadcast %reduced : tensor<16x1x64xf32> -> tensor<16x48x64xf32>
    %result = add %broadcast2, %inputB : tensor<16x48x64xf32>
    results %result : tensor<16x48x64xf32>
  }
}

// -----

// Two reductions each feed a broadcast and an addition.

module {
// CHECK-LABEL: entry @two_transitions
// CHECK: %[[INPUT:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: %[[REDUCED1:[^ ]+]] = reduce %[[INPUT]] dim=2
// CHECK: %[[KEPT1:[^ ]+]] = reshape %[[REDUCED1]]
// CHECK: %[[BROADCAST1:[^ ]+]] = broadcast %[[KEPT1]]
// CHECK: %[[BIAS1:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: %[[SUM1:[^ ]+]] = addf %[[BROADCAST1]], %[[BIAS1]]
// CHECK: %[[REDUCED2:[^ ]+]] = reduce %[[SUM1]] dim=2
// CHECK: %[[KEPT2:[^ ]+]] = reshape %[[REDUCED2]]
// CHECK: %[[BROADCAST2:[^ ]+]] = broadcast %[[KEPT2]]
// CHECK: %[[BIAS2:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: %[[SUM2:[^ ]+]] = addf %[[BROADCAST2]], %[[BIAS2]]
// CHECK: store_view_tko weak %[[SUM2]],
  nv_tensor_ir.graph @two_transitions(
      %input: tensor<16x32x64xf32>,
      %bias16: tensor<16x16x64xf32>,
      %bias64: tensor<16x64x64xf32>
  ) -> tensor<16x64x64xf32> {
    %reduced1 = reduce(%input) <dimensions = [1], reduction_mode = <add>>
        : tensor<16x32x64xf32> -> tensor<16x1x64xf32>
    %bcast1 = broadcast %reduced1 : tensor<16x1x64xf32> -> tensor<16x16x64xf32>
    %add1 = add %bcast1, %bias16 : tensor<16x16x64xf32>
    %reduced2 = reduce(%add1) <dimensions = [1], reduction_mode = <add>>
        : tensor<16x16x64xf32> -> tensor<16x1x64xf32>
    %bcast2 = broadcast %reduced2 : tensor<16x1x64xf32> -> tensor<16x64x64xf32>
    %result = add %bcast2, %bias64 : tensor<16x64x64xf32>
    results %result : tensor<16x64x64xf32>
  }
}

// -----

// Reduction followed by expansion back to the input shape preserves the bias addition.

module {
// CHECK-LABEL: entry @same_size_transition
// CHECK: %[[INPUT:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: %[[REDUCED:[^ ]+]] = reduce %[[INPUT]]
// CHECK: %[[KEPT:[^ ]+]] = reshape %[[REDUCED]]
// CHECK: %[[BROADCAST:[^ ]+]] = broadcast %[[KEPT]]
// CHECK: %[[BIAS:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: %[[SUM:[^ ]+]] = addf %[[BROADCAST]], %[[BIAS]]
// CHECK: store_view_tko weak %[[SUM]],
  nv_tensor_ir.graph @same_size_transition(
      %input: tensor<16x32x64xf32>,
      %bias: tensor<16x32x64xf32>
  ) -> tensor<16x32x64xf32> {
    %reduced = reduce(%input) <dimensions = [1], reduction_mode = <add>>
        : tensor<16x32x64xf32> -> tensor<16x1x64xf32>
    %broadcast = broadcast %reduced : tensor<16x1x64xf32> -> tensor<16x32x64xf32>
    %result = add %broadcast, %bias : tensor<16x32x64xf32>
    results %result : tensor<16x32x64xf32>
  }
}

// -----

// The converted input feeds both the reduction and the normalized result.

module {
// CHECK-LABEL: entry @rmsnorm_input_convert
// CHECK: %[[INPUT:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: %[[FLOAT:[^ ]+]] = ftof %[[INPUT]]
// CHECK: %[[SQUARED:[^ ]+]] = mulf %[[FLOAT]], %[[FLOAT]]
// CHECK: %[[SUM:[^ ]+]] = reduce %[[SQUARED]]
// CHECK: %[[KEPT:[^ ]+]] = reshape %[[SUM]]
// CHECK: %[[BROADCAST:[^ ]+]] = broadcast %[[KEPT]]
// CHECK: %[[INV:[^ ]+]] = rsqrt %[[BROADCAST]]
// CHECK: %[[NORMALIZED:[^ ]+]] = mulf %[[FLOAT]], %[[INV]]
// CHECK: %[[SCALE:[^, ]+]], %{{[^ ]+}} = load_view_tko
// CHECK: %[[SCALE_ROW:[^ ]+]] = reshape %[[SCALE]]
// CHECK: %[[EXPANDED_SCALE:[^ ]+]] = broadcast %[[SCALE_ROW]]
// CHECK: %[[FLOAT_SCALE:[^ ]+]] = ftof %[[EXPANDED_SCALE]]
// CHECK: %[[SCALED:[^ ]+]] = mulf %[[NORMALIZED]], %[[FLOAT_SCALE]]
// CHECK: %[[RESULT:[^ ]+]] = ftof %[[SCALED]]
// CHECK: store_view_tko weak %[[RESULT]],
  nv_tensor_ir.graph @rmsnorm_input_convert(
      %input: tensor<8x16xf16>,
      %scale: tensor<1x16xf16>
  ) -> tensor<8x16xf16> {
    %input_f32 = convert %input : tensor<8x16xf16> -> tensor<8x16xf32>
    %scale_f32 = convert %scale : tensor<1x16xf16> -> tensor<1x16xf32>
    %squared = mul %input_f32, %input_f32 : tensor<8x16xf32>
    %sum = reduce(%squared) <dimensions = [1], reduction_mode = <add>>
        : tensor<8x16xf32> -> tensor<8x1xf32>
    %inv = rsqrt %sum : tensor<8x1xf32>
    %inv_b = broadcast %inv : tensor<8x1xf32> -> tensor<8x16xf32>
    %scale_b = broadcast %scale_f32 : tensor<1x16xf32> -> tensor<8x16xf32>
    %normalized = mul %input_f32, %inv_b : tensor<8x16xf32>
    %result_f32 = mul %normalized, %scale_b : tensor<8x16xf32>
    %result = convert %result_f32 : tensor<8x16xf32> -> tensor<8x16xf16>
    results %result : tensor<8x16xf16>
  }
}
