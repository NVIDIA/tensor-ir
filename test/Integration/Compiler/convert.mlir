// RUN: tensor_ir-compiler %s --split-input-file --run --verify

module {
  nv_tensor_ir.graph @convert_int_float(
    %input: tensor<8x8xsi32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
  ) -> (tensor<8x8xsi32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
    // This chain covers the supported ordered pairs that cross between si32
    // and the floating-point reference types. Float-to-float conversions are
    // covered by the next graph.
    %i32_to_i32 = convert %input : tensor<8x8xsi32> -> tensor<8x8xsi32>
    %i32_to_f32 = convert %i32_to_i32 : tensor<8x8xsi32> -> tensor<8x8xf32>
    %f32_to_i32 = convert %i32_to_f32 : tensor<8x8xf32> -> tensor<8x8xsi32>
    %i32_to_f16 = convert %f32_to_i32 : tensor<8x8xsi32> -> tensor<8x8xf16>
    %f16_to_i32 = convert %i32_to_f16 : tensor<8x8xf16> -> tensor<8x8xsi32>
    %i32_to_bf16 = convert %f16_to_i32 : tensor<8x8xsi32> -> tensor<8x8xbf16>
    %bf16_to_i32 = convert %i32_to_bf16 : tensor<8x8xbf16> -> tensor<8x8xsi32>
    %i32_to_f64 = convert %bf16_to_i32 : tensor<8x8xsi32> -> tensor<8x8xf64>
    %f64_to_i32 = convert %i32_to_f64 : tensor<8x8xf64> -> tensor<8x8xsi32>

    results %f64_to_i32 : tensor<8x8xsi32>
  }
}

// -----

module {
  nv_tensor_ir.graph @convert_supported_float_types(
    %input: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
  ) -> (tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
    // This chain covers every supported ordered pair over f32/f16/bf16/f64
    // exactly once while keeping layout-propagation lowering single-output.
    %f32_to_f32 = convert %input : tensor<8x8xf32> -> tensor<8x8xf32>
    %f32_to_f16 = convert %f32_to_f32 : tensor<8x8xf32> -> tensor<8x8xf16>
    %f16_to_f32 = convert %f32_to_f16 : tensor<8x8xf16> -> tensor<8x8xf32>
    %f32_to_bf16 = convert %f16_to_f32 : tensor<8x8xf32> -> tensor<8x8xbf16>
    %bf16_to_f32 = convert %f32_to_bf16 : tensor<8x8xbf16> -> tensor<8x8xf32>
    %f32_to_f64 = convert %bf16_to_f32 : tensor<8x8xf32> -> tensor<8x8xf64>
    %f64_to_f16 = convert %f32_to_f64 : tensor<8x8xf64> -> tensor<8x8xf16>
    %f16_to_f16 = convert %f64_to_f16 : tensor<8x8xf16> -> tensor<8x8xf16>
    %f16_to_bf16 = convert %f16_to_f16 : tensor<8x8xf16> -> tensor<8x8xbf16>
    %bf16_to_f16 = convert %f16_to_bf16 : tensor<8x8xbf16> -> tensor<8x8xf16>
    %f16_to_f64 = convert %bf16_to_f16 : tensor<8x8xf16> -> tensor<8x8xf64>
    %f64_to_bf16 = convert %f16_to_f64 : tensor<8x8xf64> -> tensor<8x8xbf16>
    %bf16_to_bf16 = convert %f64_to_bf16 : tensor<8x8xbf16> -> tensor<8x8xbf16>
    %bf16_to_f64 = convert %bf16_to_bf16 : tensor<8x8xbf16> -> tensor<8x8xf64>
    %f64_to_f64 = convert %bf16_to_f64 : tensor<8x8xf64> -> tensor<8x8xf64>
    %f64_to_f32 = convert %f64_to_f64 : tensor<8x8xf64> -> tensor<8x8xf32>

    results %f64_to_f32 : tensor<8x8xf32>
  }
}

// -----

module {
  nv_tensor_ir.graph @convert_integer_widths(
    %input: tensor<8x8xsi16> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
  ) -> (tensor<8x8xsi64> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
    %to_si32 = convert %input : tensor<8x8xsi16> -> tensor<8x8xsi32>
    %to_f64 = convert %to_si32 : tensor<8x8xsi32> -> tensor<8x8xf64>
    %to_si64 = convert %to_f64 : tensor<8x8xf64> -> tensor<8x8xsi64>
    results %to_si64 : tensor<8x8xsi64>
  }
}
