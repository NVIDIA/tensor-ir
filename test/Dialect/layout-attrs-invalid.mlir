// RUN: tensor_ir-opt -verify-diagnostics -split-input-file %s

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
