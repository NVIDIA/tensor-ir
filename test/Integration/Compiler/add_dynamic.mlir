// RUN: tensor_ir-compiler %s --dynamic-dims=16,8 --dynamic-strides=8 \
// RUN:   --tile-size=8x8 --run --verify

// Fully dynamic shape: both dims unknown at compile time.
// Tests that the OSS compiler correctly extracts KernelArgLayout with
// dynamic sizes and strides, wires FlatArgPacker + computeGrid,
// and that the test harness resolves both dynamic dims and dynamic strides.
module {
  nv_tensor_ir.graph @add_dynamic_shape(
    %a: tensor<?x?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, 1]>},
    %b: tensor<?x?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, 1]>}
  ) -> (tensor<?x?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, 1]>}) {
    %b_rows = dim %b dimension = 0 : tensor<?x?xf32>
    %cols = dim %b dimension = 1 : tensor<?x?xf32>
    %one = arith.constant 1 : index
    %rows = arith.muli %b_rows, %one : index
    assume_shape %a, [%rows, %cols] : tensor<?x?xf32>
    %add = add %a, %b : tensor<?x?xf32>
    results %add : tensor<?x?xf32>
  }
}
