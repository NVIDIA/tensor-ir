// RUN: tensor_ir-compiler %s --verbose --tile-size=64 \
// RUN:   --dump-tileir-bc=%t.bc
// RUN: test -s %t.bc
// RUN: tensor_ir-compiler %s --bytecode-version=13.3.3 \
// RUN:   --dump-tileir-bc=%t.explicit.bc
// RUN: test -s %t.explicit.bc

module {
  nv_tensor_ir.graph @compiler_bytecode(
    %a: tensor<8x8xf32> {nv_tensor_ir.stride = "(8,1)"},
    %b: tensor<8x8xf32> {nv_tensor_ir.stride = "(8,1)"}
  ) -> (tensor<8x8xf32> {nv_tensor_ir.stride = "(8,1)"}) {
    %result = add %a, %b : tensor<8x8xf32>
    results %result : tensor<8x8xf32>
  }
}
