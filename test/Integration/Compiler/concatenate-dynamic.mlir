// RUN: tensor_ir-compiler %s --dynamic-dims=19 --run --verify

// The seam splits the input that no concatenation splits into windows of a
// runtime row extent.
module {
  nv_tensor_ir.graph @concatenate_dynamic_rows(
    %a: tensor<?x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [4, 1]>},
    %b: tensor<?x12xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [12, 1]>},
    %c: tensor<?x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>}
  ) -> (tensor<?x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>}) {
    %cat = concatenate %a, %b dimension = 1
      : (tensor<?x4xf32>, tensor<?x12xf32>) -> tensor<?x16xf32>
    %out = add %cat, %c : tensor<?x16xf32>
    results %out : tensor<?x16xf32>
  }
}
