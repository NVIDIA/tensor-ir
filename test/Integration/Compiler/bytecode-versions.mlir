// REQUIRES: tensor-ir-oss
// RUN: tensor_ir-compiler %s --run --verify --bytecode-version=compatibility
// RUN: tensor_ir-compiler %s --run --verify --bytecode-version=current
// RUN: tensor_ir-compiler %s --run --verify --bytecode-version=default

nv_tensor_ir.graph @bytecode_versions(
  %a: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>},
  %b: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
) -> (tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
  %result = add %a, %b : tensor<8x8xf32>
  results %result : tensor<8x8xf32>
}
