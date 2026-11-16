// RUN: split-file %s %t
// RUN: tensor_ir-compiler %t/metadata.mlir --dump-artifact=%t.tileir
// RUN: FileCheck %t/metadata.mlir --input-file=%t.tileir.meta
// RUN: tensor_ir-compiler %t/metadata.mlir --capture-all-function-arguments --dump-artifact=%t.strict.tileir
// RUN: FileCheck %t/metadata.mlir --input-file=%t.strict.tileir.meta

// RUN: not tensor_ir-compiler %t/tf32.mlir --codegen-strategy=affine-map --tile-size=8 2>&1 | FileCheck %s --check-prefix=TF32
// RUN: not tensor_ir-compiler %t/si1.mlir --codegen-strategy=affine-map --tile-size=8 2>&1 | FileCheck %s --check-prefix=SI1
// RUN: tensor_ir-compiler %t/narrow-formats.mlir --codegen-strategy=affine-map --tile-size=8
// RUN: tensor_ir-compiler %t/narrow-formats.mlir --tile-size=8

//--- metadata.mlir
// CHECK: format=cuda_tile_bytecode
// CHECK: module_name=
// CHECK: kernel_name=
// CHECK-NEXT: kernel_static_grid={{[1-9][0-9]*}},1,1{{\r?$}}
module {
  nv_tensor_ir.graph @metadata(%a: tensor<8xf32>) -> tensor<8xf32> {
    %result = add %a, %a : tensor<8xf32>
    results %result : tensor<8xf32>
  }
}

// TF32: kernel argument element type tf32 is not a recognized TensorIR runtime dtype
// SI1: kernel argument element type si1 is not a recognized TensorIR runtime dtype

//--- tf32.mlir
module {
  nv_tensor_ir.graph @copy(%unused: tf32, %input: tensor<8xf32>) -> tensor<8xf32> {
    results %input : tensor<8xf32>
  }
}

//--- si1.mlir
module {
  nv_tensor_ir.graph @copy(%unused: si1, %input: tensor<8xf32>) -> tensor<8xf32> {
    results %input : tensor<8xf32>
  }
}

//--- narrow-formats.mlir
module {
  nv_tensor_ir.graph @convert(%input: tensor<128xf4E2M1FN>, %scale: tensor<128xf8E8M0FNU>) -> tensor<128xf32> {
    %result = convert %input : tensor<128xf4E2M1FN> -> tensor<128xf32>
    %scale_f32 = convert %scale : tensor<128xf8E8M0FNU> -> tensor<128xf32>
    %scaled = mul %result, %scale_f32 : tensor<128xf32>
    results %scaled : tensor<128xf32>
  }
}
