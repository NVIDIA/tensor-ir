// RUN: tensor_ir-opt %s -discover-iteration-space-info -convert-tensor-to-cuda-tile="target-bytecode-version=13.1" -split-input-file -verify-diagnostics
// RUN: tensor_ir-opt %s -layout-propagation-pipeline="bytecode-version=13.1" -split-input-file -verify-diagnostics
// RUN: tensor_ir-opt %s -discover-iteration-space-info -convert-tensor-to-cuda-tile="target-bytecode-version=13.3" -split-input-file | FileCheck %s --check-prefix=V13_3 --implicit-check-not=unrealized_conversion_cast
// RUN: tensor_ir-opt %s -layout-propagation-pipeline="bytecode-version=13.3" -split-input-file | FileCheck %s --check-prefix=V13_3 --implicit-check-not=unrealized_conversion_cast

// V13_3-LABEL: entry @atan2_version
// V13_3: atan2
nv_tensor_ir.graph @atan2_version(%a: tensor<128xf32>, %b: tensor<128xf32>) -> tensor<128xf32> {
  // expected-error @+2 {{atan2 requires CUDA Tile bytecode version 13.2 or newer, but target-bytecode-version is 13.1}}
  // expected-error @+1 {{failed to legalize operation 'nv_tensor_ir.atan2'}}
  %result = atan2 %a, %b : tensor<128xf32>
  results %result : tensor<128xf32>
}

// -----

// Attribute requirements matter even when the operation itself dates to 13.1.
// V13_3-LABEL: entry @approx_exp_version
// V13_3: exp {{.*}} rounding<approx>
// expected-error @+1 {{requires CUDA Tile bytecode version 13.3 or newer, but target-bytecode-version is 13.1}}
module {
  nv_tensor_ir.graph @approx_exp_version(%a: tensor<128xf32>) -> tensor<128xf32> {
    %result = exp %a <{rounding_mode = #nv_tensor_ir.exp_rounding_mode<approx>}> : tensor<128xf32>
    results %result : tensor<128xf32>
  }
}
// -----

// Nested element types also raise the required version.
// V13_3-LABEL: entry @e8m0_type_version
// V13_3: ftof
module {
  // expected-error @+1 {{requires CUDA Tile bytecode version 13.2 or newer, but target-bytecode-version is 13.1}}
  nv_tensor_ir.graph @e8m0_type_version(%a: tensor<128xf8E8M0FNU>) -> tensor<128xf32> {
    %result = convert %a : tensor<128xf8E8M0FNU> -> tensor<128xf32>
    results %result : tensor<128xf32>
  }
}

// -----

// V13_3-LABEL: entry @negi_no_signed_wrap
// V13_3: negi {{.*}} overflow<no_signed_wrap>
// expected-error @+1 {{requires CUDA Tile bytecode version 13.2 or newer, but target-bytecode-version is 13.1}}
module {
  nv_tensor_ir.graph @negi_no_signed_wrap(%a: tensor<128xsi32>) -> tensor<128xsi32> {
    %result = negi %a overflow <no_signed_wrap> : tensor<128xsi32>
    results %result : tensor<128xsi32>
  }
}

// -----

// V13_3-LABEL: entry @negi_no_wrap
// V13_3: negi {{.*}} overflow<no_wrap>
// expected-error @+1 {{requires CUDA Tile bytecode version 13.2 or newer, but target-bytecode-version is 13.1}}
module {
  nv_tensor_ir.graph @negi_no_wrap(%a: tensor<128xsi32>) -> tensor<128xsi32> {
    %result = negi %a overflow <no_wrap> : tensor<128xsi32>
    results %result : tensor<128xsi32>
  }
}

// -----

// V13_3-LABEL: entry @fp4_input_version
// V13_3-SAME: tile<ptr<f4E2M1FN>>
// V13_3: %[[FP4_INPUT:.+]] = ftof {{.*}} : tile<[[F4_INPUT_SIZE:[0-9]+]]xf4E2M1FN> -> tile<[[F4_INPUT_SIZE]]xf32>
// V13_3: store_view_tko weak %[[FP4_INPUT]], {{.*}} : tile<[[F4_INPUT_SIZE]]xf32>,
module {
  // expected-error @+1 {{requires CUDA Tile bytecode version 13.3 or newer, but target-bytecode-version is 13.1}}
  nv_tensor_ir.graph @fp4_input_version(
      %a: tensor<128xf4E2M1FN>) -> tensor<128xf32> {
    %result = convert %a : tensor<128xf4E2M1FN> -> tensor<128xf32>
    results %result : tensor<128xf32>
  }
}

// -----

// V13_3-LABEL: entry @fp4_result_version
// V13_3-SAME: tile<ptr<f4E2M1FN>>
// V13_3: %[[FP4_RESULT:.+]] = ftof {{.*}} : tile<[[F4_RESULT_SIZE:[0-9]+]]xf32> -> tile<[[F4_RESULT_SIZE]]xf4E2M1FN>
// V13_3: store_view_tko weak %[[FP4_RESULT]], {{.*}} : tile<[[F4_RESULT_SIZE]]xf4E2M1FN>,
module {
  // expected-error @+1 {{requires CUDA Tile bytecode version 13.3 or newer, but target-bytecode-version is 13.1}}
  nv_tensor_ir.graph @fp4_result_version(
      %a: tensor<128xf32>) -> tensor<128xf4E2M1FN> {
    %result = convert %a : tensor<128xf32> -> tensor<128xf4E2M1FN>
    results %result : tensor<128xf4E2M1FN>
  }
}

// -----

// Intermediate FP4 values retain their tile shape across multiple uses.
// V13_3-LABEL: entry @fp4_intermediate_version
// V13_3: %[[FP4:.*]] = ftof {{.*}} : tile<[[F4_INTERMEDIATE_SIZE:[0-9]+]]xf32> -> tile<[[F4_INTERMEDIATE_SIZE]]xf4E2M1FN>
// V13_3: ftof %[[FP4]] : tile<[[F4_INTERMEDIATE_SIZE]]xf4E2M1FN> -> tile<[[F4_INTERMEDIATE_SIZE]]xf16>
// V13_3: ftof %[[FP4]] : tile<[[F4_INTERMEDIATE_SIZE]]xf4E2M1FN> -> tile<[[F4_INTERMEDIATE_SIZE]]xf32>
module {
  nv_tensor_ir.graph @fp4_intermediate_version(%a: tensor<128xf32>)
      -> (tensor<128xf16>, tensor<128xf32>) {
    // expected-error @+1 {{requires CUDA Tile bytecode version 13.3 or newer, but target-bytecode-version is 13.1}}
    %fp4 = convert %a : tensor<128xf32> -> tensor<128xf4E2M1FN>
    %half = convert %fp4 : tensor<128xf4E2M1FN> -> tensor<128xf16>
    %full = convert %fp4 : tensor<128xf4E2M1FN> -> tensor<128xf32>
    results %half, %full : tensor<128xf16>, tensor<128xf32>
  }
}

// -----

// V13_3-LABEL: entry @fp4_constant_version
// V13_3: %[[FP4_CONSTANT:.+]] = constant {{.*}} : tile<[[F4_CONSTANT_SIZE:[0-9]+]]xf4E2M1FN>
// V13_3: store_view_tko weak %[[FP4_CONSTANT]], {{.*}} : tile<[[F4_CONSTANT_SIZE]]xf4E2M1FN>,
module {
  // expected-error @+1 {{requires CUDA Tile bytecode version 13.3 or newer, but target-bytecode-version is 13.1}}
  nv_tensor_ir.graph @fp4_constant_version() -> tensor<128xf4E2M1FN> {
    %result = constant dense<1.0> : tensor<128xf4E2M1FN>
    results %result : tensor<128xf4E2M1FN>
  }
}
