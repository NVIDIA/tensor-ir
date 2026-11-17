// RUN: tensor_ir-opt -verify-diagnostics -split-input-file %s

// Tests for layout propagation attribute verifiers.

//===----------------------------------------------------------------------===//
// PolyExprAttr invalid tests
//===----------------------------------------------------------------------===//

// A dangling operator is not a polynomial.
// expected-error @+1 {{invalid polynomial: s0 +}}
func.func @poly_unparsable() attributes {p = #nv_tensor_ir.poly<s0 +>} {
  return
}

// -----

// A zero exponent is not canonical, and the parser rejects it.
// expected-error @+1 {{invalid polynomial: s0^0}}
func.func @poly_zero_exponent() attributes {p = #nv_tensor_ir.poly<s0^0>} {
  return
}

// -----

// Coefficients are limited to int64.
// expected-error @+1 {{polynomial coefficient does not fit in int64: 9223372036854775808*s0}}
func.func @poly_coefficient_overflow() attributes {p = #nv_tensor_ir.poly<9223372036854775808*s0>} {
  return
}

// -----

//===----------------------------------------------------------------------===//
// TensorSourceAttr invalid tests
//===----------------------------------------------------------------------===//

// Invalid layout string format.
func.func @invalid_layout_string(%in0: tensor<16xf32>)
    // expected-error @+1 {{Invalid layout: not_a_layout}}
    attributes {layout = #nv_tensor_ir.tensor_source<0, 0, "not_a_layout">} {
  return
}

// -----

// Layout with depth > 2 is unsupported.
func.func @unsupported_layout_depth(%in0: tensor<16xf32>)
    // expected-error @+1 {{Unsupported layout}}
    attributes {layout = #nv_tensor_ir.tensor_source<0, 0, "(((2,2),2),2):(((1,2),4),8)">} {
  return
}

// -----
// Number of dynamic values should match the number of dynamic sizes.
func.func @incorrect_dynamic_offsets(%in0: tensor<?x?xf32>)
    // expected-error @+1 {{Layout has 3 dynamic size(s) but 2 dynamic offset(s) provided}}
    attributes {layout = #nv_tensor_ir.tensor_source<0, 0, "(?,?):(1,?)", [0, 1]>} {
  return
}

// -----

// Dynamic offsets must be a permutation of iota.
func.func @incorrect_dynamic_offsets(%in0: tensor<?x?xf32>)
    // expected-error @+1 {{Dynamic offsets must be in the range [0..2) and unique}}
    attributes {layout = #nv_tensor_ir.tensor_source<0, 0, "(?,64):(1,?)", [1, 2]>} {
  return
}

// -----

// Logical dynamic broadcast extents must not claim a source runtime value.
func.func @incorrect_dynamic_broadcast_offset(%in0: tensor<1x32xf32>)
    // expected-error @+1 {{Layout has 0 dynamic size(s) but 1 dynamic offset(s) provided}}
    attributes {layout = #nv_tensor_ir.tensor_source<0, 0, "(?,32):(0,1)", [0]>} {
  return
}

// -----

//===----------------------------------------------------------------------===//
// CompositeSourceAttr invalid tests
//===----------------------------------------------------------------------===//

// Sources with different shapes.
func.func @composite_different_shapes(%in0: tensor<16xf32>, %in1: tensor<8xf32>)
    // expected-error @+1 {{Underlying sources must have the same shape}}
    attributes {layout = #nv_tensor_ir.composite_source<
      #nv_tensor_ir.tensor_source<0, 0, "(16):(1)">,
      #nv_tensor_ir.tensor_source<1, 0, "(8):(1)">
    >} {
  return
}

// -----

//===----------------------------------------------------------------------===//
// ConcatSourceAttr invalid tests
//===----------------------------------------------------------------------===//

func.func @concat_dynamic_dimension(%in0: tensor<?xf32>, %in1: tensor<?xf32>)
    // expected-error @+1 {{Dynamic shapes for concatenation are not supported}}
    attributes {layout = #nv_tensor_ir.concat_source<dim = 0,
      #nv_tensor_ir.tensor_source<0, 0, "(?):(1)", [0]>,
      #nv_tensor_ir.tensor_source<1, 0, "(?):(1)", [0]>
    >} {
  return
}

// -----

func.func @concat_invalid_dimension(%in0: tensor<16xf32>, %in1: tensor<8xf32>)
    // expected-error @+1 {{Concatenation dimension is invalid}}
    attributes {layout = #nv_tensor_ir.concat_source<dim = 1,
      #nv_tensor_ir.tensor_source<0, 0, "(16):(1)">,
      #nv_tensor_ir.tensor_source<1, 0, "(8):(1)">
    >} {
  return
}

// -----

func.func @concat_different_shapes(%in0: tensor<16x2xf32>, %in1: tensor<8x2xf32>)
    // expected-error @+1 {{Concatenated sources must have the same shape, except for the concatenation dimension}}
    attributes {layout = #nv_tensor_ir.concat_source<dim = 1,
      #nv_tensor_ir.tensor_source<0, 0, "(16,2):(1,16)">,
      #nv_tensor_ir.tensor_source<1, 0, "(8,2):(1,8)">
    >} {
  return
}

// -----

//===----------------------------------------------------------------------===//
// ReductionSourceAttr invalid tests
//===----------------------------------------------------------------------===//

// Invalid layout string format.
func.func @reduction_invalid_view(%in0: tensor<16x32xf32>)
    // expected-error @+1 {{Invalid view: not_a_layout}}
    attributes {layout = #nv_tensor_ir.reduction_source<"not_a_layout",
      #nv_tensor_ir.tensor_source<0, 0, "(16,32):(1,16)">>} {
  return
}

// -----

// Dynamic reduction dimensions are not supported.
func.func @reduction_dynamic_dimension(%in0: tensor<16x?xf32>)
    // expected-error @+1 {{Dynamic reduction dimensions are not supported: (16,(?)):(32,(1))}}
    attributes {layout = #nv_tensor_ir.reduction_source<"(16,(?)):(32,(1))",
      #nv_tensor_ir.tensor_source<0, 0, "(16,?):(32,1)", [0]>>} {
  return
}

// -----

// The reduction view must contain a reduction dimension.
func.func @reduction_empty_view(%in0: tensor<1xf32>)
    // expected-error @+1 {{Reduction view must have at least one dimension: ():()}}
    attributes {layout = #nv_tensor_ir.reduction_source<"():()",
      #nv_tensor_ir.tensor_source<0, 0, "(1):(1)">>} {
  return
}

// -----

// Invalid view layout (non-contiguous).
func.func @reduction_invalid_view(%in0: tensor<16x32xf32>)
    // expected-error @+1 {{Invalid view for the source: (16,(32)):(1,(32))}}
    attributes {layout = #nv_tensor_ir.reduction_source<"(16,(32)):(1,(32))",
      #nv_tensor_ir.tensor_source<0, 0, "(16,32):(1,16)">>} {
  return
}

// -----

// Invalid view layout (different shape).
func.func @reduction_invalid_view(%in0: tensor<16x32xf32>)
    // expected-error @+1 {{Invalid view for the source: (16,(16)):(1,(16))}}
    attributes {layout = #nv_tensor_ir.reduction_source<"(16,(16)):(1,(16))",
      #nv_tensor_ir.tensor_source<0, 0, "(16,32):(1,16)">>} {
  return
}

// -----

//===----------------------------------------------------------------------===//
// MatmulSourceAttr invalid tests
//===----------------------------------------------------------------------===//

// Invalid layout string format.
func.func @matmul_invalid_view(%in0: tensor<2x8xf32>, %in1: tensor<8x4xf32>)
    // expected-error @+1 {{Invalid view: not_a_layout}}
    attributes {layout = #nv_tensor_ir.matmul_source<"not_a_layout", 1, 2, 4, 8,
      #nv_tensor_ir.tensor_source<0, 0, "(2,8):(1,2)">,
      #nv_tensor_ir.tensor_source<1, 0, "(8,4):(1,8)">>} {
  return
}

// -----

// Dynamic LHS dimensions are not supported.
func.func @matmul_dynamic_lhs(%in0: tensor<?x8xf32>, %in1: tensor<8x4xf32>)
    // expected-error @+1 {{Matmul view must have static shape and stride}}
    attributes {layout = #nv_tensor_ir.matmul_source<"(?,4,8):(0,1,4)", 1, 0, 4, 8,
      #nv_tensor_ir.tensor_source<0, 0, "(?,8):(8,1)", [0]>,
      #nv_tensor_ir.tensor_source<1, 0, "(8,4):(1,8)">>} {
  return
}

// -----

// Dynamic RHS dimensions are not supported.
func.func @matmul_dynamic_rhs(%in0: tensor<4x8xf32>, %in1: tensor<8x?xf32>)
    // expected-error @+1 {{Matmul view must have static shape and stride}}
    attributes {layout = #nv_tensor_ir.matmul_source<"(4,?,8):(0,1,4)", 1, 4, 0, 8,
      #nv_tensor_ir.tensor_source<0, 0, "(4,8):(8,1)">,
      #nv_tensor_ir.tensor_source<1, 0, "(8,?):(1,8)", [0]>>} {
  return
}

// -----

// Invalid LHS underlying source.
func.func @matmul_invalid_lhs(%in0: tensor<4x8xf32>, %in1: tensor<8x4xf32>)
    // expected-error @+1 {{Incorrect underlying LHS layout}}
    attributes {layout = #nv_tensor_ir.matmul_source<"(2,4,8):(1,2,8)", 1, 2, 4, 8,
      #nv_tensor_ir.tensor_source<0, 0, "(4,8):(1,4)">,
      #nv_tensor_ir.tensor_source<1, 0, "(8,4):(1,8)">>} {
  return
}

// -----

// Invalid RHS underlying source.
func.func @matmul_invalid_rhs(%in0: tensor<2x8xf32>, %in1: tensor<8x2xf32>)
    // expected-error @+1 {{Incorrect underlying RHS layout}}
    attributes {layout = #nv_tensor_ir.matmul_source<"(2,4,8):(1,2,8)", 1, 2, 4, 8,
      #nv_tensor_ir.tensor_source<0, 0, "(2,8):(1,2)">,
      #nv_tensor_ir.tensor_source<1, 0, "(8,2):(1,8)">>} {
  return
}

// -----

// Invalid view layout.
func.func @reduction_invalid_out(%in0: tensor<2x8xf32>, %in1: tensor<8x4xf32>)
    // expected-error @+1 {{Incorrect matmul view size}}
    attributes {layout = #nv_tensor_ir.matmul_source<"(2,4):(1,2)", 1, 2, 4, 8,
      #nv_tensor_ir.tensor_source<0, 0, "(2,8):(1,2)">,
      #nv_tensor_ir.tensor_source<1, 0, "(8,4):(1,8)">>} {
  return
}

// -----

//===----------------------------------------------------------------------===//
// MemLayoutAttr invalid tests
//===----------------------------------------------------------------------===//

// expected-error @+1 {{expects non-negative static strides, but got -1}}
func.func @mem_layout_negative_stride() attributes {s = #nv_tensor_ir.mem_layout<strides = [-1, 1]>} {
  return
}

// -----

// expected-error @+1 {{expects a dynamic stride divisor to be a positive power of two, but got 12}}
func.func @mem_layout_divisor_not_power_of_two() attributes {s = #nv_tensor_ir.mem_layout<strides = [?<div = 12>, 1]>} {
  return
}

// -----

// expected-error @+1 {{expects a dynamic stride width of 32 or 64, but got 16}}
func.func @mem_layout_width() attributes {s = #nv_tensor_ir.mem_layout<strides = [?<i16>, 1]>} {
  return
}

// -----

// expected-error @+1 {{duplicate stride divisor}}
func.func @mem_layout_duplicate_divisor() attributes {s = #nv_tensor_ir.mem_layout<strides = [?<div = 8, div = 8>, 1]>} {
  return
}

// -----

// expected-error @+1 {{expected a signless integer stride width or `div`}}
func.func @mem_layout_float_width() attributes {s = #nv_tensor_ir.mem_layout<strides = [?<f32>, 1]>} {
  return
}

// -----

// expected-error @+1 {{duplicate mem_layout alignment}}
func.func @mem_layout_duplicate_alignment() attributes {s = #nv_tensor_ir.mem_layout<alignment = 4, alignment = 8>} {
  return
}

// -----

// expected-error @+1 {{expects strides or an alignment}}
func.func @mem_layout_empty() attributes {s = #nv_tensor_ir.mem_layout<strides = []>} {
  return
}

// -----

// expected-error @+1 {{expects alignment >= 1, but got 0}}
func.func @mem_layout_zero_alignment() attributes {s = #nv_tensor_ir.mem_layout<alignment = 0>} {
  return
}

// -----

// The offset must be a valid polynomial.
func.func @offset_unparsable(%in0: tensor<16xf32>)
    // expected-error @+1 {{invalid polynomial: s0 +}}
    attributes {layout = #nv_tensor_ir.tensor_source<0, #nv_tensor_ir.poly<s0 +>, "(16):(1)">} {
  return
}
