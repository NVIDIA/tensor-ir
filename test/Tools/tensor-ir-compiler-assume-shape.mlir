// RUN: tensor_ir-compiler %s --tile-size=8x8 -o %t.tir

module {
  nv_tensor_ir.graph @assumed_dynamic_shape(
      %a: tensor<?x?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, 1]>},
      %b: tensor<?x?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, 1]>})
      -> (tensor<?x?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, 1]>}) {
    %rows = dim %b dimension = 0 : tensor<?x?xf32>
    %cols = dim %b dimension = 1 : tensor<?x?xf32>
    assume_shape %a, [%rows, %cols] : tensor<?x?xf32>
    %result = add %a, %b : tensor<?x?xf32>
    results %result : tensor<?x?xf32>
  }
}
