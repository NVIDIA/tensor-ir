// RUN: tensor_ir-opt %s --verify-diagnostics --split-input-file
// Tests the verifier of scatter.

func.func @scatter_scalar_dest(%dest: tensor<f32>, %idx: tensor<2x1xsi32>, %upd: tensor<2xf32>) -> tensor<f32> {
  // expected-error@below {{expects the destination to have rank at least 1}}
  %out = nv_tensor_ir.scatter %dest[%idx], %upd dims = [0] : tensor<f32>, tensor<2x1xsi32>, tensor<2xf32> -> tensor<f32>
  return %out : tensor<f32>
}

// -----

func.func @scatter_all_batch_dims(%dest: tensor<4x8xf32>, %idx: tensor<4x8x2x1xsi32>, %upd: tensor<4x8x2xf32>) -> tensor<4x8xf32> {
  // expected-error@below {{expects batch_dims 2 to be less than the destination rank 2}}
  %out = nv_tensor_ir.scatter %dest[%idx], %upd dims = [1] batch_dims = 2 : tensor<4x8xf32>, tensor<4x8x2x1xsi32>, tensor<4x8x2xf32> -> tensor<4x8xf32>
  return %out : tensor<4x8xf32>
}

// -----

func.func @scatter_empty_dims(%dest: tensor<8x4xf32>, %idx: tensor<2x0xsi32>, %upd: tensor<2x8x4xf32>) -> tensor<8x4xf32> {
  // expected-error@below {{expects dims to list at least one dimension; use update_slice to write at the origin}}
  %out = nv_tensor_ir.scatter %dest[%idx], %upd dims = [] : tensor<8x4xf32>, tensor<2x0xsi32>, tensor<2x8x4xf32> -> tensor<8x4xf32>
  return %out : tensor<8x4xf32>
}

// -----

func.func @scatter_dim_out_of_range(%dest: tensor<8x4xf32>, %idx: tensor<2x1xsi32>, %upd: tensor<2x1x4xf32>) -> tensor<8x4xf32> {
  // expected-error@below {{expects dims entry #0 (2) to be a non-batch destination dimension, in [0, 2)}}
  %out = nv_tensor_ir.scatter %dest[%idx], %upd dims = [2] : tensor<8x4xf32>, tensor<2x1xsi32>, tensor<2x1x4xf32> -> tensor<8x4xf32>
  return %out : tensor<8x4xf32>
}

// -----

func.func @scatter_negative_dim(%dest: tensor<8x4xf32>, %idx: tensor<2x1xsi32>, %upd: tensor<2x1x4xf32>) -> tensor<8x4xf32> {
  // expected-error@below {{expects dims entry #0 (-1) to be a non-batch destination dimension, in [0, 2)}}
  %out = nv_tensor_ir.scatter %dest[%idx], %upd dims = [-1] : tensor<8x4xf32>, tensor<2x1xsi32>, tensor<2x1x4xf32> -> tensor<8x4xf32>
  return %out : tensor<8x4xf32>
}

// -----

func.func @scatter_batch_dim_indexed(%dest: tensor<4x8xf32>, %idx: tensor<4x2x1xsi32>, %upd: tensor<4x2x1xf32>) -> tensor<4x8xf32> {
  // expected-error@below {{expects dims entry #0 (0) to be a non-batch destination dimension, in [1, 2)}}
  %out = nv_tensor_ir.scatter %dest[%idx], %upd dims = [0] batch_dims = 1 : tensor<4x8xf32>, tensor<4x2x1xsi32>, tensor<4x2x1xf32> -> tensor<4x8xf32>
  return %out : tensor<4x8xf32>
}

// -----

func.func @scatter_repeated_dim(%dest: tensor<8x4xf32>, %idx: tensor<2x2xsi32>, %upd: tensor<2x1x1xf32>) -> tensor<8x4xf32> {
  // expected-error@below {{expects dims to be distinct, but 0 is listed twice}}
  %out = nv_tensor_ir.scatter %dest[%idx], %upd dims = [0, 0] : tensor<8x4xf32>, tensor<2x2xsi32>, tensor<2x1x1xf32> -> tensor<8x4xf32>
  return %out : tensor<8x4xf32>
}

// -----

func.func @scatter_indices_rank(%dest: tensor<8x4xf32>, %idx: tensor<2xsi32>, %upd: tensor<2x1x4xf32>) -> tensor<8x4xf32> {
  // expected-error@below {{expects indices to have rank 2 (the batch dimensions, the windows, then the start components), but got 1}}
  %out = nv_tensor_ir.scatter %dest[%idx], %upd dims = [0] : tensor<8x4xf32>, tensor<2xsi32>, tensor<2x1x4xf32> -> tensor<8x4xf32>
  return %out : tensor<8x4xf32>
}

// -----

func.func @scatter_batch_indices_rank(%dest: tensor<4x8xf32>, %idx: tensor<2x1xsi32>, %upd: tensor<4x2x1xf32>) -> tensor<4x8xf32> {
  // expected-error@below {{expects indices to have rank 3 (the batch dimensions, the windows, then the start components), but got 2}}
  %out = nv_tensor_ir.scatter %dest[%idx], %upd dims = [1] batch_dims = 1 : tensor<4x8xf32>, tensor<2x1xsi32>, tensor<4x2x1xf32> -> tensor<4x8xf32>
  return %out : tensor<4x8xf32>
}

// -----

func.func @scatter_index_components(%dest: tensor<8x4xf32>, %idx: tensor<2x2xsi32>, %upd: tensor<2x1x4xf32>) -> tensor<8x4xf32> {
  // expected-error@below {{expects indices to have 1 start components, one per entry of dims, but got 2}}
  %out = nv_tensor_ir.scatter %dest[%idx], %upd dims = [0] : tensor<8x4xf32>, tensor<2x2xsi32>, tensor<2x1x4xf32> -> tensor<8x4xf32>
  return %out : tensor<8x4xf32>
}

// -----

func.func @scatter_dynamic_index_components(%dest: tensor<8x4xf32>, %idx: tensor<2x?xsi32>, %upd: tensor<2x1x4xf32>) -> tensor<8x4xf32> {
  // expected-error@below {{expects indices to have 1 start components, one per entry of dims, but got ?}}
  %out = nv_tensor_ir.scatter %dest[%idx], %upd dims = [0] : tensor<8x4xf32>, tensor<2x?xsi32>, tensor<2x1x4xf32> -> tensor<8x4xf32>
  return %out : tensor<8x4xf32>
}

// -----

func.func @scatter_float_indices(%dest: tensor<8x4xf32>, %idx: tensor<2x1xf32>, %upd: tensor<2x1x4xf32>) -> tensor<8x4xf32> {
  // expected-error@below {{operand #1 must be}}
  %out = nv_tensor_ir.scatter %dest[%idx], %upd dims = [0] : tensor<8x4xf32>, tensor<2x1xf32>, tensor<2x1x4xf32> -> tensor<8x4xf32>
  return %out : tensor<8x4xf32>
}

// -----

func.func @scatter_updates_rank(%dest: tensor<8x4xf32>, %idx: tensor<2x1xsi32>, %upd: tensor<2x4xf32>) -> tensor<8x4xf32> {
  // expected-error@below {{expects updates to have rank 3 (the batch dimensions, the windows, then one dimension per non-batch destination dimension), but got 2}}
  %out = nv_tensor_ir.scatter %dest[%idx], %upd dims = [0] : tensor<8x4xf32>, tensor<2x1xsi32>, tensor<2x4xf32> -> tensor<8x4xf32>
  return %out : tensor<8x4xf32>
}

// -----

func.func @scatter_batch_extent(%dest: tensor<4x8xf32>, %idx: tensor<3x2x1xsi32>, %upd: tensor<4x2x1xf32>) -> tensor<4x8xf32> {
  // expected-error@below {{expects batch dimension #0 to have the same extent in the destination, the indices and the updates, but got 4, 3 and 4}}
  %out = nv_tensor_ir.scatter %dest[%idx], %upd dims = [1] batch_dims = 1 : tensor<4x8xf32>, tensor<3x2x1xsi32>, tensor<4x2x1xf32> -> tensor<4x8xf32>
  return %out : tensor<4x8xf32>
}

// -----

// A dynamic batch extent is not equal to a static one.
func.func @scatter_dynamic_batch_extent(%dest: tensor<4x8xf32>, %idx: tensor<?x2x1xsi32>, %upd: tensor<4x2x1xf32>) -> tensor<4x8xf32> {
  // expected-error@below {{expects batch dimension #0 to have the same extent in the destination, the indices and the updates, but got 4, ? and 4}}
  %out = nv_tensor_ir.scatter %dest[%idx], %upd dims = [1] batch_dims = 1 : tensor<4x8xf32>, tensor<?x2x1xsi32>, tensor<4x2x1xf32> -> tensor<4x8xf32>
  return %out : tensor<4x8xf32>
}

// -----

func.func @scatter_window_count(%dest: tensor<8x4xf32>, %idx: tensor<3x1xsi32>, %upd: tensor<2x1x4xf32>) -> tensor<8x4xf32> {
  // expected-error@below {{expects indices and updates to have the same number of windows, but got 3 and 2}}
  %out = nv_tensor_ir.scatter %dest[%idx], %upd dims = [0] : tensor<8x4xf32>, tensor<3x1xsi32>, tensor<2x1x4xf32> -> tensor<8x4xf32>
  return %out : tensor<8x4xf32>
}

// -----

func.func @scatter_dynamic_window_count(%dest: tensor<8x4xf32>, %idx: tensor<?x1xsi32>, %upd: tensor<2x1x4xf32>) -> tensor<8x4xf32> {
  // expected-error@below {{expects indices and updates to have the same number of windows, but got ? and 2}}
  %out = nv_tensor_ir.scatter %dest[%idx], %upd dims = [0] : tensor<8x4xf32>, tensor<?x1xsi32>, tensor<2x1x4xf32> -> tensor<8x4xf32>
  return %out : tensor<8x4xf32>
}

// -----

func.func @scatter_window_too_large(%dest: tensor<8x4xf32>, %idx: tensor<2x1xsi32>, %upd: tensor<2x9x4xf32>) -> tensor<8x4xf32> {
  // expected-error@below {{expects the window extent 9 in dimension #0 not to exceed the destination extent 8}}
  %out = nv_tensor_ir.scatter %dest[%idx], %upd dims = [0] : tensor<8x4xf32>, tensor<2x1xsi32>, tensor<2x9x4xf32> -> tensor<8x4xf32>
  return %out : tensor<8x4xf32>
}

// -----

func.func @scatter_result_type(%dest: tensor<8x4xf32>, %idx: tensor<2x1xsi32>, %upd: tensor<2x1x4xf32>) -> tensor<8x5xf32> {
  // expected-error@below {{expects result #0 to have the type of destination #0, but got 'tensor<8x5xf32>' and 'tensor<8x4xf32>'}}
  %out = nv_tensor_ir.scatter %dest[%idx], %upd dims = [0] : tensor<8x4xf32>, tensor<2x1xsi32>, tensor<2x1x4xf32> -> tensor<8x5xf32>
  return %out : tensor<8x5xf32>
}

// -----

func.func @scatter_updates_element_type(%dest: tensor<8x4xf32>, %idx: tensor<2x1xsi32>, %upd: tensor<2x1x4xf16>) -> tensor<8x4xf32> {
  // expected-error@below {{expects update #0 to have the element type of destination #0, but got 'f16' and 'f32'}}
  %out = nv_tensor_ir.scatter %dest[%idx], %upd dims = [0] : tensor<8x4xf32>, tensor<2x1xsi32>, tensor<2x1x4xf16> -> tensor<8x4xf32>
  return %out : tensor<8x4xf32>
}

// -----

func.func @scatter_add_bool(%dest: tensor<8xi1>, %idx: tensor<2x1xsi32>, %upd: tensor<2x1xi1>) -> tensor<8xi1> {
  // expected-error@below {{expects the add combiner to have a floating-point or integer element type}}
  %out = nv_tensor_ir.scatter %dest[%idx], %upd dims = [0] combiner = add : tensor<8xi1>, tensor<2x1xsi32>, tensor<2x1xi1> -> tensor<8xi1>
  return %out : tensor<8xi1>
}

// -----

func.func @scatter_mul_bool(%dest: tensor<8xi1>, %idx: tensor<2x1xsi32>, %upd: tensor<2x1xi1>) -> tensor<8xi1> {
  // expected-error@below {{expects the mul combiner to have a floating-point or integer element type}}
  %out = nv_tensor_ir.scatter %dest[%idx], %upd dims = [0] combiner = mul : tensor<8xi1>, tensor<2x1xsi32>, tensor<2x1xi1> -> tensor<8xi1>
  return %out : tensor<8xi1>
}

// -----

func.func @scatter_min_bool(%dest: tensor<8xi1>, %idx: tensor<2x1xsi32>, %upd: tensor<2x1xi1>) -> tensor<8xi1> {
  // expected-error@below {{expects the min combiner to have a floating-point or integer element type}}
  %out = nv_tensor_ir.scatter %dest[%idx], %upd dims = [0] combiner = min : tensor<8xi1>, tensor<2x1xsi32>, tensor<2x1xi1> -> tensor<8xi1>
  return %out : tensor<8xi1>
}

// -----

func.func @scatter_max_bool(%dest: tensor<8xi1>, %idx: tensor<2x1xsi32>, %upd: tensor<2x1xi1>) -> tensor<8xi1> {
  // expected-error@below {{expects the max combiner to have a floating-point or integer element type}}
  %out = nv_tensor_ir.scatter %dest[%idx], %upd dims = [0] combiner = max : tensor<8xi1>, tensor<2x1xsi32>, tensor<2x1xi1> -> tensor<8xi1>
  return %out : tensor<8xi1>
}

// -----

func.func @scatter_no_dests(%idx: tensor<2x1xsi32>) {
  // expected-error@below {{expects at least one destination}}
  "nv_tensor_ir.scatter"(%idx) <{dims = array<i64: 0>, operandSegmentSizes = array<i32: 0, 1, 0>}> ({}) : (tensor<2x1xsi32>) -> ()
  return
}

// -----

func.func @scatter_count_mismatch(%a: tensor<8xf32>, %b: tensor<8xf32>, %idx: tensor<2x1xsi32>, %upd: tensor<2x1xf32>) -> (tensor<8xf32>, tensor<8xf32>) {
  // expected-error@below {{expects as many updates and results as destinations, but got 2 destinations, 1 updates and 2 results}}
  %out:2 = nv_tensor_ir.scatter (%a, %b)[%idx], %upd dims = [0] : (tensor<8xf32>, tensor<8xf32>), tensor<2x1xsi32>, tensor<2x1xf32> -> (tensor<8xf32>, tensor<8xf32>)
  return %out#0, %out#1 : tensor<8xf32>, tensor<8xf32>
}

// -----

func.func @scatter_dest_shapes(%a: tensor<8xf32>, %b: tensor<9xf32>, %idx: tensor<2x1xsi32>, %ua: tensor<2x1xf32>, %ub: tensor<2x1xf32>) -> (tensor<8xf32>, tensor<9xf32>) {
  // expected-error@below {{expects every destination to have the shape of destination #0, but destination #1 has type 'tensor<9xf32>'}}
  %out:2 = nv_tensor_ir.scatter (%a, %b)[%idx], (%ua, %ub) dims = [0] : (tensor<8xf32>, tensor<9xf32>), tensor<2x1xsi32>, (tensor<2x1xf32>, tensor<2x1xf32>) -> (tensor<8xf32>, tensor<9xf32>)
  return %out#0, %out#1 : tensor<8xf32>, tensor<9xf32>
}

// -----

func.func @scatter_update_shapes(%a: tensor<8xf32>, %b: tensor<8xf32>, %idx: tensor<2x1xsi32>, %ua: tensor<2x1xf32>, %ub: tensor<2x2xf32>) -> (tensor<8xf32>, tensor<8xf32>) {
  // expected-error@below {{expects every update to have the shape of update #0, but update #1 has type 'tensor<2x2xf32>'}}
  %out:2 = nv_tensor_ir.scatter (%a, %b)[%idx], (%ua, %ub) dims = [0] : (tensor<8xf32>, tensor<8xf32>), tensor<2x1xsi32>, (tensor<2x1xf32>, tensor<2x2xf32>) -> (tensor<8xf32>, tensor<8xf32>)
  return %out#0, %out#1 : tensor<8xf32>, tensor<8xf32>
}

// -----

func.func @scatter_second_element_type(%a: tensor<8xf32>, %b: tensor<8xsi32>, %idx: tensor<2x1xsi32>, %ua: tensor<2x1xf32>, %ub: tensor<2x1xf32>) -> (tensor<8xf32>, tensor<8xsi32>) {
  // expected-error@below {{expects update #1 to have the element type of destination #1, but got 'f32' and 'si32'}}
  %out:2 = nv_tensor_ir.scatter (%a, %b)[%idx], (%ua, %ub) dims = [0] : (tensor<8xf32>, tensor<8xsi32>), tensor<2x1xsi32>, (tensor<2x1xf32>, tensor<2x1xf32>) -> (tensor<8xf32>, tensor<8xsi32>)
  return %out#0, %out#1 : tensor<8xf32>, tensor<8xsi32>
}

// -----

func.func @scatter_custom_without_body(%dest: tensor<8xf32>, %idx: tensor<2x1xsi32>, %upd: tensor<2x1xf32>) -> tensor<8xf32> {
  // expected-error@below {{expects a body for the custom combiner}}
  %out = nv_tensor_ir.scatter %dest[%idx], %upd dims = [0] combiner = custom : tensor<8xf32>, tensor<2x1xsi32>, tensor<2x1xf32> -> tensor<8xf32>
  return %out : tensor<8xf32>
}

// -----

func.func @scatter_body_without_custom(%dest: tensor<8xf32>, %idx: tensor<2x1xsi32>, %upd: tensor<2x1xf32>) -> tensor<8xf32> {
  // expected-error@below {{expects no body for the add combiner}}
  %out = nv_tensor_ir.scatter %dest[%idx], %upd dims = [0] combiner = add
      (%cur: f32, %new: f32) {
        nv_tensor_ir.yield %new : f32
      } : tensor<8xf32>, tensor<2x1xsi32>, tensor<2x1xf32> -> tensor<8xf32>
  return %out : tensor<8xf32>
}

// -----

func.func @scatter_body_arguments(%dest: tensor<8xf32>, %idx: tensor<2x1xsi32>, %upd: tensor<2x1xf32>) -> tensor<8xf32> {
  // expected-error@below {{expects the body to have 2 arguments (the current values, then the updates), but got 1}}
  %out = nv_tensor_ir.scatter %dest[%idx], %upd dims = [0] combiner = custom
      (%new: f32) {
        nv_tensor_ir.yield %new : f32
      } : tensor<8xf32>, tensor<2x1xsi32>, tensor<2x1xf32> -> tensor<8xf32>
  return %out : tensor<8xf32>
}

// -----

func.func @scatter_body_yields(%dest: tensor<8xf32>, %idx: tensor<2x1xsi32>, %upd: tensor<2x1xf32>) -> tensor<8xf32> {
  // expected-error@below {{expects the body to yield 1 values, but got 2}}
  %out = nv_tensor_ir.scatter %dest[%idx], %upd dims = [0] combiner = custom
      (%cur: f32, %new: f32) {
        nv_tensor_ir.yield %cur, %new : f32, f32
      } : tensor<8xf32>, tensor<2x1xsi32>, tensor<2x1xf32> -> tensor<8xf32>
  return %out : tensor<8xf32>
}

// -----

func.func @scatter_body_argument_type(%dest: tensor<8xf32>, %idx: tensor<2x1xsi32>, %upd: tensor<2x1xf32>) -> tensor<8xf32> {
  // expected-error@below {{expects body argument #1 to have type 'f32', but got 'f16'}}
  %out = nv_tensor_ir.scatter %dest[%idx], %upd dims = [0] combiner = custom
      (%cur: f32, %new: f16) {
        nv_tensor_ir.yield %cur : f32
      } : tensor<8xf32>, tensor<2x1xsi32>, tensor<2x1xf32> -> tensor<8xf32>
  return %out : tensor<8xf32>
}

// -----

func.func @scatter_body_yield_type(%dest: tensor<8xf32>, %idx: tensor<2x1xsi32>, %upd: tensor<2x1xf32>) -> tensor<8xf32> {
  // expected-error@below {{expects yielded value #0 to have type 'f32', but got 'f16'}}
  %out = nv_tensor_ir.scatter %dest[%idx], %upd dims = [0] combiner = custom
      (%cur: f32, %new: f32) {
        %half = arith.truncf %new : f32 to f16
        nv_tensor_ir.yield %half : f16
      } : tensor<8xf32>, tensor<2x1xsi32>, tensor<2x1xf32> -> tensor<8xf32>
  return %out : tensor<8xf32>
}

// -----

// Integer body arguments are signless.
func.func @scatter_body_signed_argument(%dest: tensor<8xsi32>, %idx: tensor<2x1xsi32>, %upd: tensor<2x1xsi32>) -> tensor<8xsi32> {
  // expected-error@below {{expects body argument #0 to have type 'i32', but got 'si32'}}
  %out = nv_tensor_ir.scatter %dest[%idx], %upd dims = [0] combiner = custom
      (%cur: si32, %new: i32) {
        nv_tensor_ir.yield %new : i32
      } : tensor<8xsi32>, tensor<2x1xsi32>, tensor<2x1xsi32> -> tensor<8xsi32>
  return %out : tensor<8xsi32>
}

// -----

func.func @scatter_body_terminator(%dest: tensor<8xf32>, %idx: tensor<2x1xsi32>, %upd: tensor<2x1xf32>) -> tensor<8xf32> {
  // expected-error@below {{expects the body to end with nv_tensor_ir.yield}}
  %out = nv_tensor_ir.scatter %dest[%idx], %upd dims = [0] combiner = custom
      (%cur: f32, %new: f32) {
        llvm.unreachable
      } : tensor<8xf32>, tensor<2x1xsi32>, tensor<2x1xf32> -> tensor<8xf32>
  return %out : tensor<8xf32>
}

// -----

// The op is pure, so its body must be too.
func.func @scatter_body_effects(%dest: tensor<8xf32>, %idx: tensor<2x1xsi32>, %upd: tensor<2x1xf32>) -> tensor<8xf32> {
  // expected-error@below {{expects the body to have no memory effects, but llvm.store may have some}}
  %out = nv_tensor_ir.scatter %dest[%idx], %upd dims = [0] combiner = custom
      (%cur: f32, %new: f32) {
        %ptr = llvm.mlir.zero : !llvm.ptr
        llvm.store %new, %ptr : f32, !llvm.ptr
        nv_tensor_ir.yield %new : f32
      } : tensor<8xf32>, tensor<2x1xsi32>, tensor<2x1xf32> -> tensor<8xf32>
  return %out : tensor<8xf32>
}
