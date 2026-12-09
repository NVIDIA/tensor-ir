// REQUIRES: stablehlo
// RUN: tensor_ir-opt %s --split-input-file --convert-stablehlo-to-tensor-ir -verify-diagnostics

// An operation without a TensorIR counterpart fails the conversion instead of
// being left in the graph.
func.func @unsupported_operation(%a: tensor<4xf32>) -> tensor<4xf32> {
  // expected-error @below {{failed to legalize operation 'stablehlo.sign'}}
  %0 = stablehlo.sign %a : tensor<4xf32>
  return %0 : tensor<4xf32>
}

// -----

func.func @unsupported_pad(%a: tensor<4xf32>, %v: tensor<f32>) -> tensor<6xf32> {
  // expected-error @below {{failed to legalize operation 'stablehlo.pad'}}
  %0 = stablehlo.pad %a, %v, low = [1], high = [1], interior = [0] : (tensor<4xf32>, tensor<f32>) -> tensor<6xf32>
  return %0 : tensor<6xf32>
}

// -----

func.func @unsupported_totalorder(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xi1> {
  // expected-error @below {{failed to legalize operation 'stablehlo.compare'}}
  %0 = stablehlo.compare LT, %a, %b, TOTALORDER : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
  return %0 : tensor<4xi1>
}

// -----

// A compare_type that disagrees with the operand signedness is rejected.
func.func @compare_type_mismatch(%a: tensor<4xi32>, %b: tensor<4xi32>) -> tensor<4xi1> {
  // expected-error @below {{failed to legalize operation 'stablehlo.compare'}}
  %0 = stablehlo.compare LT, %a, %b, UNSIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
  return %0 : tensor<4xi1>
}

// -----

// An explicit dot algorithm cannot be expressed by nv_tensor_ir.matmul.
func.func @dot_general_algorithm(%a: tensor<8x16xf32>, %b: tensor<16x32xf32>) -> tensor<8x32xf32> {
  // expected-error @below {{failed to legalize operation 'stablehlo.dot_general'}}
  %0 = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0], algorithm = <lhs_precision_type = tf32, rhs_precision_type = tf32, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, allow_imprecise_accumulation = false> : (tensor<8x16xf32>, tensor<16x32xf32>) -> tensor<8x32xf32>
  return %0 : tensor<8x32xf32>
}

// -----

// expected-error @below {{unsupported type for argument #0}}
func.func @negative_index_tensor_arg(%a: tensor<2xindex>) -> tensor<2xindex> {
  return %a : tensor<2xindex>
}

// -----

// expected-error @below {{an external function cannot be converted}}
func.func private @negative_external(%a: tensor<4xf32>) -> tensor<4xf32>

// -----

// expected-error @below {{a multi-block function cannot be converted}}
func.func @negative_multi_block(%a: tensor<4xf32>) -> tensor<4xf32> {
  cf.br ^bb1(%a : tensor<4xf32>)
^bb1(%b: tensor<4xf32>):
  return %b : tensor<4xf32>
}

// -----

// Elements of different bit widths would change the shape.
func.func @negative_bitcast_convert_bit_width(%a: tensor<4x2xi32>) -> tensor<4x2x2xi16> {
  // expected-error @below {{failed to legalize operation 'stablehlo.bitcast_convert'}}
  %0 = stablehlo.bitcast_convert %a : (tensor<4x2xi32>) -> tensor<4x2x2xi16>
  return %0 : tensor<4x2x2xi16>
}

// -----

// A layout that is not a permutation of the dimensions is rejected.
module attributes {mhlo.xla_entry_computation_result_layout = [dense<[0, 0]> : tensor<2xindex>]} {
  // expected-error@below {{invalid layout in 'mhlo.xla_entry_computation_result_layout' for #0}}
  func.func @main(%a: tensor<4x6xf32>) -> tensor<4x6xf32> {
    return %a : tensor<4x6xf32>
  }
}

// -----

func.func @reduce_non_constant_init(%a: tensor<4x8xf32>, %init: tensor<f32>) -> tensor<4xf32> {
  // expected-error @below {{failed to legalize operation 'stablehlo.reduce'}}
  %0 = stablehlo.reduce(%a init: %init) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}

// -----

func.func @reduce_unsupported_combiner(%a: tensor<4x8xf32>) -> tensor<4xf32> {
  %init = stablehlo.constant dense<0.0> : tensor<f32>
  // expected-error @below {{failed to legalize operation 'stablehlo.reduce'}}
  %0 = stablehlo.reduce(%a init: %init) across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
   reducer(%lhs: tensor<f32>, %rhs: tensor<f32>) {
    %1 = stablehlo.sine %lhs : tensor<f32>
    stablehlo.return %1 : tensor<f32>
  }
  return %0 : tensor<4xf32>
}

// -----

// nv_tensor_ir.gather requires at least one indexed dimension.
func.func @negative_gather_empty_start_index_map(%t: tensor<8x4xf32>, %i: tensor<3x0xi32>) -> tensor<3x8x4xf32> {
  // expected-error @below {{failed to legalize operation 'stablehlo.gather'}}
  %0 = "stablehlo.gather"(%t, %i) <{
      dimension_numbers = #stablehlo.gather<offset_dims = [1, 2], start_index_map = [], index_vector_dim = 1>,
      indices_are_sorted = false, slice_sizes = array<i64: 8, 4>}>
      : (tensor<8x4xf32>, tensor<3x0xi32>) -> tensor<3x8x4xf32>
  return %0 : tensor<3x8x4xf32>
}

// -----

// A scatter custom combiner with an unsupported op is rejected.
func.func @negative_scatter_unsupported_combiner(%t: tensor<8xf32>, %i: tensor<3x1xi32>, %u: tensor<3xf32>) -> tensor<8xf32> {
  // expected-error @below {{failed to legalize operation 'stablehlo.scatter'}}
  %0 = "stablehlo.scatter"(%t, %i, %u) <{
      indices_are_sorted = false, unique_indices = false,
      scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
    ^bb0(%old: tensor<f32>, %new: tensor<f32>):
      %s = stablehlo.sine %new : tensor<f32>
      stablehlo.return %s : tensor<f32>
  }) : (tensor<8xf32>, tensor<3x1xi32>, tensor<3xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

// Unhandled ops from other dialects are rejected instead of surviving in the
// graph.
func.func @unsupported_math_dialect(%a: tensor<4xf32>) -> tensor<4xf32> {
  // expected-error @below {{failed to legalize operation 'math.absf'}}
  %0 = math.absf %a : tensor<4xf32>
  return %0 : tensor<4xf32>
}

// -----

// expected-error @below {{unsupported result type}}
func.func @negative_unsupported_result_type() -> tensor<4xi4> {
  %0 = stablehlo.constant dense<0> : tensor<4xi4>
  return %0 : tensor<4xi4>
}

// -----

// expected-error @below {{expected a func.return terminator}}
func.func @negative_non_return_terminator(%a: tensor<4xf32>) -> tensor<4xf32> {
  llvm.unreachable
}

// -----

// Layout attribute count must match the entry function's parameter count.
module attributes {mhlo.xla_entry_computation_parameter_layouts = [dense<[1, 0]> : tensor<2xindex>, dense<[1, 0]> : tensor<2xindex>]} {
  // expected-error @below {{expected 'mhlo.xla_entry_computation_parameter_layouts' to hold one layout for each of the 1 tensors}}
  func.func @main(%a: tensor<4x6xf32>) -> tensor<4x6xf32> {
    return %a : tensor<4x6xf32>
  }
}

// -----

// Non-arithmetic float formats fail cleanly during legalization rather than in
// the post-pass verifier.
func.func @negative_non_arithmetic_float(%a: tensor<4xf8E4M3FNUZ>, %b: tensor<4xf8E4M3FNUZ>) -> tensor<4xf8E4M3FNUZ> {
  // expected-error @below {{failed to legalize operation 'stablehlo.add'}}
  %0 = stablehlo.add %a, %b : tensor<4xf8E4M3FNUZ>
  return %0 : tensor<4xf8E4M3FNUZ>
}

// -----

// Tensor-typed arith ops in the graph body are rejected rather than surviving
// with converted signed operands.
func.func @negative_tensor_arith(%a: tensor<4xi32>) -> tensor<4xi32> {
  // expected-error @below {{failed to legalize operation 'arith.addi'}}
  %0 = arith.addi %a, %a : tensor<4xi32>
  return %0 : tensor<4xi32>
}

// -----

// Zero-sized collapsed gather slice dimensions cannot be dropped by reshape.
func.func @negative_gather_zero_collapsed(%t: tensor<8x4xf32>, %i: tensor<3x1xi32>) -> tensor<3x4xf32> {
  // expected-error @below {{failed to legalize operation 'stablehlo.gather'}}
  %0 = "stablehlo.gather"(%t, %i) <{
      dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>,
      indices_are_sorted = false, slice_sizes = array<i64: 0, 4>}>
      : (tensor<8x4xf32>, tensor<3x1xi32>) -> tensor<3x4xf32>
  return %0 : tensor<3x4xf32>
}

// -----

// Rank-1 layouts are still validated.
module attributes {mhlo.xla_entry_computation_result_layout = [dense<[1]> : tensor<1xindex>]} {
  // expected-error @below {{invalid layout in 'mhlo.xla_entry_computation_result_layout' for #0}}
  func.func @main(%a: tensor<6xf32>) -> tensor<6xf32> {
    return %a : tensor<6xf32>
  }
}

// -----

// Layout entries exceeding 64-bit signed range produce a diagnostic rather than
// asserting.
module attributes {mhlo.xla_entry_computation_result_layout = [dense<[18446744073709551616, 0]> : tensor<2xi128>]} {
  // expected-error @below {{invalid layout in 'mhlo.xla_entry_computation_result_layout' for #0}}
  func.func @main(%a: tensor<4x6xf32>) -> tensor<4x6xf32> {
    return %a : tensor<4x6xf32>
  }
}

// -----

// Layout strides that overflow int64_t are rejected with a diagnostic.
module attributes {mhlo.xla_entry_computation_parameter_layouts = [dense<[0, 1, 2]> : tensor<3xindex>]} {
  // expected-error @below {{layout strides overflow int64_t in 'mhlo.xla_entry_computation_parameter_layouts' for #0}}
  func.func @main(%a: tensor<4294967296x4294967296x1xf32>) -> tensor<4294967296x4294967296x1xf32> {
    return %a : tensor<4294967296x4294967296x1xf32>
  }
}

// -----

// Flattened dot dimensions that overflow int64_t are rejected.
func.func @negative_dot_dim_overflow(%a: tensor<0x4294967296x4294967296xf32>, %b: tensor<4294967296x4294967296x0xf32>) -> tensor<0x0xf32> {
  // expected-error @below {{failed to legalize operation 'stablehlo.dot_general'}}
  %0 = stablehlo.dot_general %a, %b, contracting_dims = [1, 2] x [0, 1] : (tensor<0x4294967296x4294967296xf32>, tensor<4294967296x4294967296x0xf32>) -> tensor<0x0xf32>
  return %0 : tensor<0x0xf32>
}

// -----

// Gather window counts that overflow int64_t are rejected.
func.func @negative_gather_window_overflow(%t: tensor<8x4xf32>, %i: tensor<4294967296x4294967296x1xi32>) -> tensor<4294967296x4294967296x4xf32> {
  // expected-error @below {{failed to legalize operation 'stablehlo.gather'}}
  %0 = "stablehlo.gather"(%t, %i) <{
      dimension_numbers = #stablehlo.gather<offset_dims = [2], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 2>,
      indices_are_sorted = false, slice_sizes = array<i64: 1, 4>}>
      : (tensor<8x4xf32>, tensor<4294967296x4294967296x1xi32>) -> tensor<4294967296x4294967296x4xf32>
  return %0 : tensor<4294967296x4294967296x4xf32>
}

// -----

// dynamic_broadcast_in_dim without known_nonexpanding_dimensions on a dynamic
// input dim cannot lower to nv_tensor_ir.broadcast (which only expands 1).
func.func @negative_dynamic_broadcast_unconstrained(%a: tensor<?xf32>, %shape: tensor<1xi32>) -> tensor<?xf32> {
  // expected-error @below {{failed to legalize operation 'stablehlo.dynamic_broadcast_in_dim'}}
  %0 = stablehlo.dynamic_broadcast_in_dim %a, %shape, dims = [0] : (tensor<?xf32>, tensor<1xi32>) -> tensor<?xf32>
  return %0 : tensor<?xf32>
}

// -----

// dynamic_broadcast_in_dim cannot broadcast a dynamic input dimension to a
// static output dimension.
func.func @negative_dynamic_broadcast_to_static(%a: tensor<?xf32>, %shape: tensor<1xi32>) -> tensor<4xf32> {
  // expected-error @below {{failed to legalize operation 'stablehlo.dynamic_broadcast_in_dim'}}
  %0 = stablehlo.dynamic_broadcast_in_dim %a, %shape, dims = [0] {known_nonexpanding_dimensions = array<i64: 0>} : (tensor<?xf32>, tensor<1xi32>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}

// -----

// tensor.dim requires a constant dimension index.
func.func @negative_non_constant_tensor_dim(%a: tensor<?x?xf32>, %idx: tensor<1xi32>) -> tensor<i32> {
  %c = stablehlo.constant dense<0> : tensor<i32>
  %c0 = arith.constant 0 : index
  %i = tensor.extract %idx[%c0] : tensor<1xi32>
  %ix = arith.index_cast %i : i32 to index
  // expected-error @below {{failed to legalize operation 'tensor.dim'}}
  %d = tensor.dim %a, %ix : tensor<?x?xf32>
  return %c : tensor<i32>
}

// -----

// Boolean dots have OR-of-ANDs semantics that TensorIR matmul does not match.
func.func @negative_dot_boolean(%a: tensor<1x2xi1>, %b: tensor<2x1xi1>) -> tensor<1x1xi1> {
  // expected-error @below {{failed to legalize operation 'stablehlo.dot'}}
  %0 = stablehlo.dot %a, %b : (tensor<1x2xi1>, tensor<2x1xi1>) -> tensor<1x1xi1>
  return %0 : tensor<1x1xi1>
}

// -----

// Unsigned-result integer dots are rejected because TensorIR matmul saturates
// to the signed range of the result width.
func.func @negative_dot_general_unsigned_result(%a: tensor<4x8xui8>, %b: tensor<8x4xui8>) -> tensor<4x4xui8> {
  // expected-error @below {{failed to legalize operation 'stablehlo.dot_general'}}
  %0 = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0] : (tensor<4x8xui8>, tensor<8x4xui8>) -> tensor<4x4xui8>
  return %0 : tensor<4x4xui8>
}

// -----

// Block-scaled dot_general uses extensions that nv_tensor_ir.matmul cannot express.
func.func @negative_dot_general_scaled(%lhs: tensor<2x4x4xf32>, %rhs: tensor<2x4x4xf32>, %scale: tensor<2x4x1xf32>) -> tensor<2x4x4xf32> {
  // expected-error @below {{failed to legalize operation 'stablehlo.dot_general'}}
  %0 = stablehlo.dot_general %lhs, %rhs, [%scale],
    batching_dims = [0] x [0],
    contracting_dims = [2] x [1] {
    block_scaling_config = #stablehlo.block_scaling_config<lhs = <scale_idx = 2>>
  } : (tensor<2x4x4xf32>, tensor<2x4x4xf32>, tensor<2x4x1xf32>) -> tensor<2x4x4xf32>
  return %0 : tensor<2x4x4xf32>
}

// -----

// Sparse dot_general uses extensions that nv_tensor_ir.matmul cannot express.
func.func @negative_dot_general_sparse(%lhs: tensor<2x4x2xf32>, %rhs: tensor<2x8x4xf32>, %meta: tensor<2x4x1xi16>) -> tensor<2x4x4xf32> {
  // expected-error @below {{failed to legalize operation 'stablehlo.dot_general'}}
  %0 = stablehlo.dot_general %lhs, %rhs, [%meta],
    batching_dims = [0] x [0],
    contracting_dims = [2] x [1] {
    sparsity_config = #stablehlo.sparsity_config<
      lhs = <num_non_zero = 1, block_size = 4, dimension = 2, stride = 2, idx = 2>
    >
  } : (tensor<2x4x2xf32>, tensor<2x8x4xf32>, tensor<2x4x1xi16>) -> tensor<2x4x4xf32>
  return %0 : tensor<2x4x4xf32>
}
