// RUN: tensor_ir-opt %s -layout-propagation-pipeline="bytecode-version=13.1" -split-input-file -verify-diagnostics
// RUN: tensor_ir-opt %s -layout-propagation-pipeline="bytecode-version=13.3" -split-input-file | FileCheck %s --check-prefix=V13_3 --implicit-check-not=unrealized_conversion_cast

// FP4 remains an intermediate because packed FP4 graph memory is not enabled.
// V13_3-LABEL: entry @fp4_result_version
// V13_3: %[[FP4_RESULT:.+]] = ftof {{.*}} : tile<[[F4_RESULT_SIZE:[0-9]+]]xf32> -> tile<[[F4_RESULT_SIZE]]xf4E2M1FN>
// V13_3: ftof %[[FP4_RESULT]] : tile<[[F4_RESULT_SIZE]]xf4E2M1FN> -> tile<[[F4_RESULT_SIZE]]xf32>
module {
  nv_tensor_ir.graph @fp4_result_version(%a: tensor<128xf32>) -> tensor<128xf32> {
    // expected-error @+1 {{requires CUDA Tile bytecode version 13.3 or newer, but target-bytecode-version is 13.1}}
    %fp4 = convert %a : tensor<128xf32> -> tensor<128xf4E2M1FN>
    %result = convert %fp4 : tensor<128xf4E2M1FN> -> tensor<128xf32>
    results %result : tensor<128xf32>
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
// V13_3: ftof %[[FP4_CONSTANT]] : tile<[[F4_CONSTANT_SIZE]]xf4E2M1FN> -> tile<[[F4_CONSTANT_SIZE]]xf32>
module {
  nv_tensor_ir.graph @fp4_constant_version() -> tensor<128xf32> {
    // expected-error @+1 {{requires CUDA Tile bytecode version 13.3 or newer, but target-bytecode-version is 13.1}}
    %fp4 = constant dense<1.0> : tensor<128xf4E2M1FN>
    %result = convert %fp4 : tensor<128xf4E2M1FN> -> tensor<128xf32>
    results %result : tensor<128xf32>
  }
}
