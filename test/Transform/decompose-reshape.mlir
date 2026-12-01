// RUN: tensor_ir-opt %s --split-input-file --tir-decompose-reshape | FileCheck %s
// Tests that tir-decompose-reshape replaces reshape with tensor.collapse_shape
// and tensor.expand_shape, and leaves reshapes it cannot decompose unchanged.

// A split of one dimension is an expansion.
// CHECK-LABEL: func.func @split
// CHECK-SAME:    (%[[IN:.+]]: tensor<6x4xf32>)
// CHECK-NOT:     reshape
// CHECK:         %[[OUT:.+]] = tensor.expand_shape %[[IN]] {{\[\[}}0, 1], [2]] output_shape [2, 3, 4] : tensor<6x4xf32> into tensor<2x3x4xf32>
// CHECK:         return %[[OUT]]
func.func @split(%in: tensor<6x4xf32>) -> tensor<2x3x4xf32> {
  %out = nv_tensor_ir.reshape %in : tensor<6x4xf32> -> tensor<2x3x4xf32>
  return %out : tensor<2x3x4xf32>
}

// -----

// CHECK-LABEL: func.func @insert_unit
// CHECK-SAME:    (%[[IN:.+]]: tensor<4x5xf32>)
// CHECK-NOT:     reshape
// CHECK:         %[[OUT:.+]] = tensor.expand_shape %[[IN]] {{\[\[}}0], [1, 2]] output_shape [4, 1, 5] : tensor<4x5xf32> into tensor<4x1x5xf32>
// CHECK:         return %[[OUT]]
func.func @insert_unit(%in: tensor<4x5xf32>) -> tensor<4x1x5xf32> {
  %out = nv_tensor_ir.reshape %in : tensor<4x5xf32> -> tensor<4x1x5xf32>
  return %out : tensor<4x1x5xf32>
}

// -----

// A merge of dimensions is a collapse.
// CHECK-LABEL: func.func @merge
// CHECK-SAME:    (%[[IN:.+]]: tensor<2x3x4xf32>)
// CHECK-NOT:     reshape
// CHECK:         %[[OUT:.+]] = tensor.collapse_shape %[[IN]] {{\[\[}}0, 1], [2]] : tensor<2x3x4xf32> into tensor<6x4xf32>
// CHECK:         return %[[OUT]]
func.func @merge(%in: tensor<2x3x4xf32>) -> tensor<6x4xf32> {
  %out = nv_tensor_ir.reshape %in : tensor<2x3x4xf32> -> tensor<6x4xf32>
  return %out : tensor<6x4xf32>
}

// -----

// CHECK-LABEL: func.func @drop_unit
// CHECK-SAME:    (%[[IN:.+]]: tensor<4x1x5xf32>)
// CHECK-NOT:     reshape
// CHECK:         %[[OUT:.+]] = tensor.collapse_shape %[[IN]] {{\[\[}}0], [1, 2]] : tensor<4x1x5xf32> into tensor<4x5xf32>
// CHECK:         return %[[OUT]]
func.func @drop_unit(%in: tensor<4x1x5xf32>) -> tensor<4x5xf32> {
  %out = nv_tensor_ir.reshape %in : tensor<4x1x5xf32> -> tensor<4x5xf32>
  return %out : tensor<4x5xf32>
}

// -----

// Trailing unit dimensions join the last run.
// CHECK-LABEL: func.func @trailing_unit_drop
// CHECK-SAME:    (%[[IN:.+]]: tensor<4x1xf32>)
// CHECK-NOT:     reshape
// CHECK:         %[[OUT:.+]] = tensor.collapse_shape %[[IN]] {{\[\[}}0, 1]] : tensor<4x1xf32> into tensor<4xf32>
// CHECK:         return %[[OUT]]
func.func @trailing_unit_drop(%in: tensor<4x1xf32>) -> tensor<4xf32> {
  %out = nv_tensor_ir.reshape %in : tensor<4x1xf32> -> tensor<4xf32>
  return %out : tensor<4xf32>
}

// -----

// CHECK-LABEL: func.func @trailing_unit_add
// CHECK-SAME:    (%[[IN:.+]]: tensor<4xf32>)
// CHECK-NOT:     reshape
// CHECK:         %[[OUT:.+]] = tensor.expand_shape %[[IN]] {{\[\[}}0, 1]] output_shape [4, 1] : tensor<4xf32> into tensor<4x1xf32>
// CHECK:         return %[[OUT]]
func.func @trailing_unit_add(%in: tensor<4xf32>) -> tensor<4x1xf32> {
  %out = nv_tensor_ir.reshape %in : tensor<4xf32> -> tensor<4x1xf32>
  return %out : tensor<4x1xf32>
}

// -----

// A run that merges and splits is collapsed to one dimension and then
// expanded.
// CHECK-LABEL: func.func @merge_and_split
// CHECK-SAME:    (%[[IN:.+]]: tensor<2x3xf32>)
// CHECK-NOT:     reshape
// CHECK:         %[[MERGED:.+]] = tensor.collapse_shape %[[IN]] {{\[\[}}0, 1]] : tensor<2x3xf32> into tensor<6xf32>
// CHECK:         %[[OUT:.+]] = tensor.expand_shape %[[MERGED]] {{\[\[}}0, 1]] output_shape [3, 2] : tensor<6xf32> into tensor<3x2xf32>
// CHECK:         return %[[OUT]]
func.func @merge_and_split(%in: tensor<2x3xf32>) -> tensor<3x2xf32> {
  %out = nv_tensor_ir.reshape %in : tensor<2x3xf32> -> tensor<3x2xf32>
  return %out : tensor<3x2xf32>
}

// -----

// Runs of one dimension on each side pass through the intermediate shape.
// CHECK-LABEL: func.func @mixed_runs
// CHECK-SAME:    (%[[IN:.+]]: tensor<2x3x5x8xf32>)
// CHECK-NOT:     reshape
// CHECK:         %[[MERGED:.+]] = tensor.collapse_shape %[[IN]] {{\[\[}}0, 1], [2], [3]] : tensor<2x3x5x8xf32> into tensor<6x5x8xf32>
// CHECK:         %[[OUT:.+]] = tensor.expand_shape %[[MERGED]] {{\[\[}}0, 1], [2], [3, 4]] output_shape [3, 2, 5, 2, 4] : tensor<6x5x8xf32> into tensor<3x2x5x2x4xf32>
// CHECK:         return %[[OUT]]
func.func @mixed_runs(%in: tensor<2x3x5x8xf32>) -> tensor<3x2x5x2x4xf32> {
  %out = nv_tensor_ir.reshape %in : tensor<2x3x5x8xf32> -> tensor<3x2x5x2x4xf32>
  return %out : tensor<3x2x5x2x4xf32>
}

// -----

// CHECK-LABEL: func.func @flatten
// CHECK-SAME:    (%[[IN:.+]]: tensor<2x3x4xf32>)
// CHECK-NOT:     reshape
// CHECK:         %[[OUT:.+]] = tensor.collapse_shape %[[IN]] {{\[\[}}0, 1, 2]] : tensor<2x3x4xf32> into tensor<24xf32>
// CHECK:         return %[[OUT]]
func.func @flatten(%in: tensor<2x3x4xf32>) -> tensor<24xf32> {
  %out = nv_tensor_ir.reshape %in : tensor<2x3x4xf32> -> tensor<24xf32>
  return %out : tensor<24xf32>
}

// -----

// CHECK-LABEL: func.func @unflatten
// CHECK-SAME:    (%[[IN:.+]]: tensor<24xf32>)
// CHECK-NOT:     reshape
// CHECK:         %[[OUT:.+]] = tensor.expand_shape %[[IN]] {{\[\[}}0, 1, 2]] output_shape [2, 3, 4] : tensor<24xf32> into tensor<2x3x4xf32>
// CHECK:         return %[[OUT]]
func.func @unflatten(%in: tensor<24xf32>) -> tensor<2x3x4xf32> {
  %out = nv_tensor_ir.reshape %in : tensor<24xf32> -> tensor<2x3x4xf32>
  return %out : tensor<2x3x4xf32>
}

// -----

// A reshape that keeps the shape is replaced by its input.
// CHECK-LABEL: func.func @identity
// CHECK-SAME:    (%[[IN:.+]]: tensor<4x5xf32>)
// CHECK-NOT:     reshape
// CHECK-NOT:     expand_shape
// CHECK-NOT:     collapse_shape
// CHECK:         return %[[IN]]
func.func @identity(%in: tensor<4x5xf32>) -> tensor<4x5xf32> {
  %out = nv_tensor_ir.reshape %in : tensor<4x5xf32> -> tensor<4x5xf32>
  return %out : tensor<4x5xf32>
}

// -----

// CHECK-LABEL: func.func @scalar_to_unit
// CHECK-SAME:    (%[[IN:.+]]: tensor<f32>)
// CHECK-NOT:     reshape
// CHECK:         %[[OUT:.+]] = tensor.expand_shape %[[IN]] [] output_shape [1, 1] : tensor<f32> into tensor<1x1xf32>
// CHECK:         return %[[OUT]]
func.func @scalar_to_unit(%in: tensor<f32>) -> tensor<1x1xf32> {
  %out = nv_tensor_ir.reshape %in : tensor<f32> -> tensor<1x1xf32>
  return %out : tensor<1x1xf32>
}

// -----

// CHECK-LABEL: func.func @unit_to_scalar
// CHECK-SAME:    (%[[IN:.+]]: tensor<1x1xf32>)
// CHECK-NOT:     reshape
// CHECK:         %[[OUT:.+]] = tensor.collapse_shape %[[IN]] [] : tensor<1x1xf32> into tensor<f32>
// CHECK:         return %[[OUT]]
func.func @unit_to_scalar(%in: tensor<1x1xf32>) -> tensor<f32> {
  %out = nv_tensor_ir.reshape %in : tensor<1x1xf32> -> tensor<f32>
  return %out : tensor<f32>
}

// -----

// A dynamic dimension is matched by position, and the expansion takes its
// extent from the dynamic_dims operand.
// CHECK-LABEL: func.func @dynamic_split
// CHECK-SAME:    (%[[IN:.+]]: tensor<?x4xf32>, %[[N:.+]]: index)
// CHECK-NOT:     reshape
// CHECK:         %[[OUT:.+]] = tensor.expand_shape %[[IN]] {{\[\[}}0], [1, 2]] output_shape [%[[N]], 2, 2] : tensor<?x4xf32> into tensor<?x2x2xf32>
// CHECK:         return %[[OUT]]
func.func @dynamic_split(%in: tensor<?x4xf32>, %n: index) -> tensor<?x2x2xf32> {
  %out = nv_tensor_ir.reshape %in dynamic_dims(%n) : tensor<?x4xf32> -> tensor<?x2x2xf32>
  return %out : tensor<?x2x2xf32>
}

// -----

// CHECK-LABEL: func.func @dynamic_merge
// CHECK-SAME:    (%[[IN:.+]]: tensor<?x2x3xf32>)
// CHECK-NOT:     reshape
// CHECK:         %[[OUT:.+]] = tensor.collapse_shape %[[IN]] {{\[\[}}0], [1, 2]] : tensor<?x2x3xf32> into tensor<?x6xf32>
// CHECK:         return %[[OUT]]
func.func @dynamic_merge(%in: tensor<?x2x3xf32>) -> tensor<?x6xf32> {
  %out = nv_tensor_ir.reshape %in : tensor<?x2x3xf32> -> tensor<?x6xf32>
  return %out : tensor<?x6xf32>
}

// -----

// Flattening merges dynamic extents of any number.
// CHECK-LABEL: func.func @dynamic_flatten
// CHECK-SAME:    (%[[IN:.+]]: tensor<?x4x?xf32>)
// CHECK-NOT:     reshape
// CHECK:         %[[OUT:.+]] = tensor.collapse_shape %[[IN]] {{\[\[}}0, 1, 2]] : tensor<?x4x?xf32> into tensor<?xf32>
// CHECK:         return %[[OUT]]
func.func @dynamic_flatten(%in: tensor<?x4x?xf32>) -> tensor<?xf32> {
  %out = nv_tensor_ir.reshape %in : tensor<?x4x?xf32> -> tensor<?xf32>
  return %out : tensor<?xf32>
}

// -----

// CHECK-LABEL: func.func @dynamic_unflatten
// CHECK-SAME:    (%[[IN:.+]]: tensor<?xf32>, %[[N:.+]]: index)
// CHECK-NOT:     reshape
// CHECK:         %[[OUT:.+]] = tensor.expand_shape %[[IN]] {{\[\[}}0, 1]] output_shape [%[[N]], 8] : tensor<?xf32> into tensor<?x8xf32>
// CHECK:         return %[[OUT]]
func.func @dynamic_unflatten(%in: tensor<?xf32>, %n: index) -> tensor<?x8xf32> {
  %out = nv_tensor_ir.reshape %in dynamic_dims(%n) : tensor<?xf32> -> tensor<?x8xf32>
  return %out : tensor<?x8xf32>
}

// -----

// A dynamic dimension that is matched by position does not stop the static runs
// from being merged and split.
// CHECK-LABEL: func.func @dynamic_merge_and_split
// CHECK-SAME:    (%[[IN:.+]]: tensor<?x2x3xf32>, %[[N:.+]]: index)
// CHECK-NOT:     reshape
// CHECK:         %[[MERGED:.+]] = tensor.collapse_shape %[[IN]] {{\[\[}}0], [1, 2]] : tensor<?x2x3xf32> into tensor<?x6xf32>
// CHECK:         %[[OUT:.+]] = tensor.expand_shape %[[MERGED]] {{\[\[}}0], [1, 2]] output_shape [%[[N]], 3, 2] : tensor<?x6xf32> into tensor<?x3x2xf32>
// CHECK:         return %[[OUT]]
func.func @dynamic_merge_and_split(%in: tensor<?x2x3xf32>, %n: index) -> tensor<?x3x2xf32> {
  %out = nv_tensor_ir.reshape %in dynamic_dims(%n) : tensor<?x2x3xf32> -> tensor<?x3x2xf32>
  return %out : tensor<?x3x2xf32>
}

// -----

// An expansion needs the extents of the dynamic result dimensions, which the
// reshape does not list here.
// CHECK-LABEL: func.func @negative_omitted_dynamic_dims
// CHECK-SAME:    (%[[IN:.+]]: tensor<?xf32>)
// CHECK-NOT:     tensor.expand_shape
// CHECK:         %[[OUT:.+]] = nv_tensor_ir.reshape %[[IN]] : tensor<?xf32> -> tensor<?x8xf32>
// CHECK:         return %[[OUT]]
func.func @negative_omitted_dynamic_dims(%in: tensor<?xf32>) -> tensor<?x8xf32> {
  %out = nv_tensor_ir.reshape %in : tensor<?xf32> -> tensor<?x8xf32>
  return %out : tensor<?x8xf32>
}

// -----

// The dynamic extent of the result would need arithmetic on the dynamic input
// extent, so the reshape stays.
// CHECK-LABEL: func.func @negative_dynamic_arithmetic
// CHECK-SAME:    (%[[IN:.+]]: tensor<?x4xf32>, %[[N:.+]]: index)
// CHECK:         %[[OUT:.+]] = nv_tensor_ir.reshape %[[IN]] dynamic_dims(%[[N]]) : tensor<?x4xf32> -> tensor<?x2xf32>
// CHECK:         return %[[OUT]]
func.func @negative_dynamic_arithmetic(%in: tensor<?x4xf32>, %n: index) -> tensor<?x2xf32> {
  %out = nv_tensor_ir.reshape %in dynamic_dims(%n) : tensor<?x4xf32> -> tensor<?x2xf32>
  return %out : tensor<?x2xf32>
}

// -----

// Several dynamic extents in one group: the reshape guarantees that their
// product is the input extent, which is what the expansion requires.
// CHECK-LABEL: func.func @two_dynamic_results
// CHECK-SAME:    (%[[IN:.+]]: tensor<?xf32>, %[[A:.+]]: index, %[[B:.+]]: index)
// CHECK-NOT:     reshape
// CHECK:         %[[OUT:.+]] = tensor.expand_shape %[[IN]] {{\[\[}}0, 1]] output_shape [%[[A]], %[[B]]] : tensor<?xf32> into tensor<?x?xf32>
// CHECK:         return %[[OUT]]
func.func @two_dynamic_results(%in: tensor<?xf32>, %a: index, %b: index) -> tensor<?x?xf32> {
  %out = nv_tensor_ir.reshape %in dynamic_dims(%a, %b) : tensor<?xf32> -> tensor<?x?xf32>
  return %out : tensor<?x?xf32>
}

// -----

// The reshape only guarantees the number of elements, so two dynamic
// dimensions may exchange elements: an input of shape 2x6 becomes 3x4 here.
// Pairing the dimensions by position would keep 2x6, so the reshape stays.
// CHECK-LABEL: func.func @negative_redistributed_dynamic
// CHECK-SAME:    (%[[IN:.+]]: tensor<?x?xf32>, %[[A:.+]]: index, %[[B:.+]]: index)
// CHECK:         %[[OUT:.+]] = nv_tensor_ir.reshape %[[IN]] dynamic_dims(%[[A]], %[[B]]) : tensor<?x?xf32> -> tensor<?x?xf32>
// CHECK:         return %[[OUT]]
func.func @negative_redistributed_dynamic(%in: tensor<?x?xf32>, %a: index, %b: index) -> tensor<?x?xf32> {
  %out = nv_tensor_ir.reshape %in dynamic_dims(%a, %b) : tensor<?x?xf32> -> tensor<?x?xf32>
  return %out : tensor<?x?xf32>
}

// -----

// The requested extents are the extents of the input, so the dimensions pair
// by position and the reshape changes nothing.
// CHECK-LABEL: func.func @dynamic_extents_of_input
// CHECK-SAME:    (%[[IN:.+]]: tensor<?x?xf32>)
// CHECK-NOT:     reshape
// CHECK:         return %[[IN]]
func.func @dynamic_extents_of_input(%in: tensor<?x?xf32>) -> tensor<?x?xf32> {
  %a = nv_tensor_ir.dim %in dimension = 0 : tensor<?x?xf32>
  %b = nv_tensor_ir.dim %in dimension = 1 : tensor<?x?xf32>
  %out = nv_tensor_ir.reshape %in dynamic_dims(%a, %b) : tensor<?x?xf32> -> tensor<?x?xf32>
  return %out : tensor<?x?xf32>
}

// -----

// Two groups with dynamic extents: without proof that the first keeps its
// extent, the reshape stays.
// CHECK-LABEL: func.func @negative_two_dynamic_groups
// CHECK:         nv_tensor_ir.reshape
// CHECK-NOT:     tensor.expand_shape
func.func @negative_two_dynamic_groups(%in: tensor<?x?xf32>, %a: index, %b: index) -> tensor<?x?x2xf32> {
  %out = nv_tensor_ir.reshape %in dynamic_dims(%a, %b) : tensor<?x?xf32> -> tensor<?x?x2xf32>
  return %out : tensor<?x?x2xf32>
}

// -----

// The same reshape with the extent of the first input dimension: that group is
// proven, and the other one is then fixed by the number of elements.
// CHECK-LABEL: func.func @two_dynamic_groups_one_proven
// CHECK-SAME:    (%[[IN:.+]]: tensor<?x?xf32>, %[[B:.+]]: index)
// CHECK:         %[[A:.+]] = nv_tensor_ir.dim %[[IN]] dimension = 0
// CHECK-NOT:     reshape
// CHECK:         %[[OUT:.+]] = tensor.expand_shape %[[IN]] {{\[\[}}0], [1, 2]] output_shape [%[[A]], %[[B]], 2] : tensor<?x?xf32> into tensor<?x?x2xf32>
// CHECK:         return %[[OUT]]
func.func @two_dynamic_groups_one_proven(%in: tensor<?x?xf32>, %b: index) -> tensor<?x?x2xf32> {
  %a = nv_tensor_ir.dim %in dimension = 0 : tensor<?x?xf32>
  %out = nv_tensor_ir.reshape %in dynamic_dims(%a, %b) : tensor<?x?xf32> -> tensor<?x?x2xf32>
  return %out : tensor<?x?x2xf32>
}

// -----

// CHECK-LABEL: func.func @negative_empty_tensor
// CHECK-SAME:    (%[[IN:.+]]: tensor<0x4xf32>)
// CHECK:         %[[OUT:.+]] = nv_tensor_ir.reshape %[[IN]] : tensor<0x4xf32> -> tensor<4x0xf32>
// CHECK:         return %[[OUT]]
func.func @negative_empty_tensor(%in: tensor<0x4xf32>) -> tensor<4x0xf32> {
  %out = nv_tensor_ir.reshape %in : tensor<0x4xf32> -> tensor<4x0xf32>
  return %out : tensor<4x0xf32>
}

// -----

// Reshapes inside a graph are decomposed too, one by one.
// CHECK-LABEL: nv_tensor_ir.graph @in_graph
// CHECK-SAME:    (%[[IN:.+]]: tensor<2x3xf32>)
// CHECK-NOT:     reshape
// CHECK:         %[[FLAT:.+]] = tensor.collapse_shape %[[IN]] {{\[\[}}0, 1]] : tensor<2x3xf32> into tensor<6xf32>
// CHECK:         %[[OUT:.+]] = tensor.expand_shape %[[FLAT]] {{\[\[}}0, 1, 2]] output_shape [1, 3, 2] : tensor<6xf32> into tensor<1x3x2xf32>
// CHECK:         results %[[OUT]]
nv_tensor_ir.graph @in_graph(%in: tensor<2x3xf32>) -> tensor<1x3x2xf32> {
  %flat = reshape %in : tensor<2x3xf32> -> tensor<6xf32>
  %out = reshape %flat : tensor<6xf32> -> tensor<1x3x2xf32>
  results %out : tensor<1x3x2xf32>
}

// -----

// The reassociations are the runs themselves. Building them back from the
// shape between the collapse and the expansion is ambiguous here: both leading
// dimensions of the input fall into the first run, but a scan of the shapes
// binds the dynamic one alone.
// CHECK-LABEL: func.func @mixed_dynamic_leading
// CHECK-SAME:    (%[[IN:.+]]: tensor<?x2x2x6xf32>, %[[D:.+]]: index)
// CHECK-NOT:     reshape
// CHECK:         %[[MERGED:.+]] = tensor.collapse_shape %[[IN]] {{\[\[}}0, 1], [2], [3]] : tensor<?x2x2x6xf32> into tensor<?x2x6xf32>
// CHECK:         %[[OUT:.+]] = tensor.expand_shape %[[MERGED]] {{\[\[}}0, 1], [2], [3, 4]] output_shape [2, %[[D]], 2, 3, 2] : tensor<?x2x6xf32> into tensor<2x?x2x3x2xf32>
// CHECK:         return %[[OUT]]
func.func @mixed_dynamic_leading(%in: tensor<?x2x2x6xf32>, %d: index) -> tensor<2x?x2x3x2xf32> {
  %out = nv_tensor_ir.reshape %in dynamic_dims(%d) : tensor<?x2x2x6xf32> -> tensor<2x?x2x3x2xf32>
  return %out : tensor<2x?x2x3x2xf32>
}

// -----

// The same, with the dynamic dimension in the middle of the input.
// CHECK-LABEL: func.func @mixed_dynamic_middle
// CHECK-SAME:    (%[[IN:.+]]: tensor<2x2x?x6xf32>, %[[D:.+]]: index)
// CHECK-NOT:     reshape
// CHECK:         %[[MERGED:.+]] = tensor.collapse_shape %[[IN]] {{\[\[}}0], [1, 2], [3]] : tensor<2x2x?x6xf32> into tensor<2x?x6xf32>
// CHECK:         %[[OUT:.+]] = tensor.expand_shape %[[MERGED]] {{\[\[}}0], [1, 2], [3, 4]] output_shape [2, %[[D]], 2, 3, 2] : tensor<2x?x6xf32> into tensor<2x?x2x3x2xf32>
// CHECK:         return %[[OUT]]
func.func @mixed_dynamic_middle(%in: tensor<2x2x?x6xf32>, %d: index) -> tensor<2x?x2x3x2xf32> {
  %out = nv_tensor_ir.reshape %in dynamic_dims(%d) : tensor<2x2x?x6xf32> -> tensor<2x?x2x3x2xf32>
  return %out : tensor<2x?x2x3x2xf32>
}

// -----

// A run absorbs several dynamic dimensions of the input when static factors
// force it to grow, so the dynamic extents are paired by run, not by position.
// CHECK-LABEL: func.func @run_with_two_dynamic_inputs
// CHECK-SAME:    (%[[IN:.+]]: tensor<?x?x6xf32>, %[[D:.+]]: index)
// CHECK-NOT:     reshape
// CHECK:         %[[FLAT:.+]] = tensor.collapse_shape %[[IN]] {{\[\[}}0, 1, 2]] : tensor<?x?x6xf32> into tensor<?xf32>
// CHECK:         %[[OUT:.+]] = tensor.expand_shape %[[FLAT]] {{\[\[}}0, 1, 2]] output_shape [2, %[[D]], 3] : tensor<?xf32> into tensor<2x?x3xf32>
// CHECK:         return %[[OUT]]
func.func @run_with_two_dynamic_inputs(%in: tensor<?x?x6xf32>, %d: index) -> tensor<2x?x3xf32> {
  %out = nv_tensor_ir.reshape %in dynamic_dims(%d) : tensor<?x?x6xf32> -> tensor<2x?x3xf32>
  return %out : tensor<2x?x3xf32>
}

// -----

// CHECK-LABEL: func.func @scalar_identity
// CHECK-SAME:    (%[[IN:.+]]: tensor<f32>)
// CHECK-NOT:     reshape
// CHECK:         return %[[IN]]
func.func @scalar_identity(%in: tensor<f32>) -> tensor<f32> {
  %out = nv_tensor_ir.reshape %in : tensor<f32> -> tensor<f32>
  return %out : tensor<f32>
}

// -----

// The extent of the first group is queried on the graph argument, as
// tir-resolve-dim-queries and the DSL leave it, not on the operand of the
// reshape. ShapeOracle sees that `neg` keeps the shape, so the group is proven.
// CHECK-LABEL: nv_tensor_ir.graph @extent_through_elementwise
// CHECK-SAME:    (%[[IN:.+]]: tensor<?x?xf32>, %[[B:.+]]: index)
// CHECK:         %[[X:.+]] = neg %[[IN]]
// CHECK:         %[[A:.+]] = dim %[[IN]] dimension = 0
// CHECK-NOT:     reshape
// CHECK:         %[[OUT:.+]] = tensor.expand_shape %[[X]] {{\[\[}}0], [1, 2]] output_shape [%[[A]], %[[B]], 2] : tensor<?x?xf32> into tensor<?x?x2xf32>
// CHECK:         results %[[OUT]]
nv_tensor_ir.graph @extent_through_elementwise(%in: tensor<?x?xf32>, %b: index) -> tensor<?x?x2xf32> {
  %x = neg %in : tensor<?x?xf32>
  %a = dim %in dimension = 0 : tensor<?x?xf32>
  %out = reshape %x dynamic_dims(%a, %b) : tensor<?x?xf32> -> tensor<?x?x2xf32>
  results %out : tensor<?x?x2xf32>
}
