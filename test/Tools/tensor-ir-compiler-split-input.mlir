// Each chunk is compiled on its own, and the emitted diagnostics match the
// expected ones with either codegen strategy.
// RUN: tensor_ir-compiler %s --split-input-file --verify-diagnostics
// RUN: tensor_ir-compiler %s --split-input-file --verify-diagnostics \
// RUN:   --codegen-strategy=affine-map --tile-size=8

// Lowering each chunk to MLIR reports the same diagnostics. The output stops
// before host and device code are emitted.
// RUN: tensor_ir-compiler %s --output-type=mlir --split-input-file \
// RUN:   --verify-diagnostics | FileCheck %s \
// RUN:   --implicit-check-not=nv_tensor_ir.host_object \
// RUN:   --implicit-check-not=nv_tensor_ir.cuda_tile_compilation
// RUN: tensor_ir-compiler %s --output-type=mlir --split-input-file \
// RUN:   --verify-diagnostics -o %t.mlir
// RUN: FileCheck %s --input-file=%t.mlir

// CHECK-LABEL: module attributes {nv_tensor_ir.host_entrypoints
// CHECK: llvm.func @add_dispatch
// CHECK: cuda_tile.module
// CHECK: entry @add
// CHECK: {{^//[ ]-----$}}
// CHECK-NEXT: module attributes {nv_tensor_ir.host_entrypoints
// CHECK: entry @sub
// CHECK: {{^//[ ]-----$}}
// CHECK-NEXT: module attributes {nv_tensor_ir.host_entrypoints
// CHECK: entry @narrow_formats
nv_tensor_ir.graph @add(%a: tensor<8xf32>) -> tensor<8xf32> {
  %r = add %a, %a : tensor<8xf32>
  results %r : tensor<8xf32>
}

// -----

nv_tensor_ir.graph @sub(%a: tensor<8xf32>) -> tensor<8xf32> {
  %r = sub %a, %a : tensor<8xf32>
  results %r : tensor<8xf32>
}

// -----

nv_tensor_ir.graph @narrow_formats(%input: tensor<128xf4E2M1FN>, %scale: tensor<128xf8E8M0FNU>) -> tensor<128xf32> {
  %result = convert %input : tensor<128xf4E2M1FN> -> tensor<128xf32>
  %scale_f32 = convert %scale : tensor<128xf8E8M0FNU> -> tensor<128xf32>
  %scaled = mul %result, %scale_f32 : tensor<128xf32>
  results %scaled : tensor<128xf32>
}

// -----

// expected-error @below {{kernel argument element type tf32 is not a recognized TensorIR runtime dtype}}
nv_tensor_ir.graph @tf32(%a: tensor<8xtf32>) -> tensor<8xtf32> {
  results %a : tensor<8xtf32>
}

// -----

// expected-error @below {{kernel argument element type si1 is not a recognized TensorIR runtime dtype}}
nv_tensor_ir.graph @si1(%unused: si1, %a: tensor<8xf32>) -> tensor<8xf32> {
  results %a : tensor<8xf32>
}

// -----

// expected-error @below {{expected an nv_tensor_ir.graph}}
module {
}

// -----

nv_tensor_ir.graph @relu_bwd(%a: tensor<8xf32>, %b: tensor<8xf32>) -> tensor<8xf32> {
  // expected-error @below {{'nv_tensor_ir.relu_bwd' op is not supported by the CUDA Tile backend}}
  %r = relu_bwd %a, %b : tensor<8xf32>
  results %r : tensor<8xf32>
}
