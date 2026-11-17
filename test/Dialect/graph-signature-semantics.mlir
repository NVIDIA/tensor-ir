// RUN: tensor_ir-opt %s --split-input-file --verify-diagnostics

// Graph results obey the same TensorIR element-type restrictions as arguments.
// Result-type validation runs before checking the body's return correspondence.
// expected-error@below {{expects result #0 to be a TensorIR ranked tensor, but got 'tensor<4xi32>'}}
nv_tensor_ir.graph @unsupported_result(%input: tensor<4xf32>) -> tensor<4xi32> {
  results %input : tensor<4xf32>
}

// -----

// A static non-unit input dimension cannot describe broadcast storage.
// expected-error@below {{stride=0 is not allowed in graph input mem_layout on a non-shape-1 dim}}
nv_tensor_ir.graph @nonunit_zero_stride_input(
    %input: tensor<2x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [0, 1]>}) {
  results
}

// -----

// Unit input dimensions may have zero stride: there is only one element along
// that axis, so no distinct input coordinates alias.
nv_tensor_ir.graph @unit_zero_stride_input(
    %input: tensor<1x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [0, 1]>})
    -> tensor<1x4xf32> {
  results %input : tensor<1x4xf32>
}

// -----

// Output storage may intentionally broadcast a non-unit dimension. Input
// stride restrictions must not accidentally be applied to result attributes.
nv_tensor_ir.graph @zero_stride_output(%input: tensor<2x4xf32>)
    -> (tensor<2x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [0, 1]>}) {
  results %input : tensor<2x4xf32>
}
