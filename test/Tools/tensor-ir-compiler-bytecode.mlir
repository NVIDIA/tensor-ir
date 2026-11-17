// RUN: tensor_ir-compiler %s --verbose --tile-size=4x4 --codegen-strategy=affine-map \
// RUN:   --dump-tileir-bc=%t.bc
// RUN: test -s %t.bc
// RUN: tensor_ir-compiler %s --bytecode-version=13.3.3 --tile-size=4x4 --codegen-strategy=affine-map \
// RUN:   --dump-tileir-bc=%t.explicit.bc
// RUN: test -s %t.explicit.bc

module {
  nv_tensor_ir.graph @compiler_bytecode(
    %a: tensor<?x?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, 1]>},
    %b: tensor<?x?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, 1]>}
  ) -> (tensor<?x?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, 1]>}) {
    %result = add %a, %b : tensor<?x?xf32>
    %m = dim %result dimension = 0 : tensor<?x?xf32>
    %n = dim %result dimension = 1 : tensor<?x?xf32>
    %two = constant 2.0 : f32
    %scale = splat %two dynamic_dims(%m, %n) : tensor<?x?xf32>
    %scaled = mul %result, %scale : tensor<?x?xf32>
    results %scaled : tensor<?x?xf32>
  }
}
