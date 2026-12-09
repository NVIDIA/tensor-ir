// REQUIRES: stablehlo
// RUN: tensor_ir-opt %s --split-input-file --convert-stablehlo-to-tensor-ir --remove-dead-values | FileCheck %s

// Dynamic elementwise, select with scalar predicate, and clamp with scalar
// bounds query dynamic extents from the shaped operand via nv_tensor_ir.dim.
// CHECK-LABEL: nv_tensor_ir.graph @dynamic_elementwise_and_scalar_broadcast
// CHECK-SAME: (%[[X:.+]]: tensor<?x?xf32>, %[[P:.+]]: tensor<i1>, %[[LO:.+]]: tensor<f32>, %[[HI:.+]]: tensor<f32>) -> tensor<?x?xf32>
func.func @dynamic_elementwise_and_scalar_broadcast(%x: tensor<?x?xf32>, %p: tensor<i1>, %lo: tensor<f32>, %hi: tensor<f32>) -> tensor<?x?xf32> {
  // CHECK: %[[PR:.+]] = reshape %[[P]] : tensor<i1> -> tensor<1x1xi1>
  // CHECK: %[[D0:.+]] = dim %[[X]] dimension = 0 : tensor<?x?xf32>
  // CHECK: %[[D1:.+]] = dim %[[X]] dimension = 1 : tensor<?x?xf32>
  // CHECK: %[[PB:.+]] = broadcast %[[PR]] dynamic_dims(%[[D0]], %[[D1]]) : tensor<1x1xi1> -> tensor<?x?xi1>
  // CHECK: %[[SEL:.+]] = binary_select %[[PB]], %[[X]], %[[X]] : tensor<?x?xf32>
  %0 = stablehlo.select %p, %x, %x : (tensor<i1>, tensor<?x?xf32>, tensor<?x?xf32>) -> tensor<?x?xf32>
  // CHECK: %[[LOR:.+]] = reshape %[[LO]] : tensor<f32> -> tensor<1x1xf32>
  // CHECK: %[[LD0:.+]] = dim %[[SEL]] dimension = 0 : tensor<?x?xf32>
  // CHECK: %[[LD1:.+]] = dim %[[SEL]] dimension = 1 : tensor<?x?xf32>
  // CHECK: %[[LOB:.+]] = broadcast %[[LOR]] dynamic_dims(%[[LD0]], %[[LD1]]) : tensor<1x1xf32> -> tensor<?x?xf32>
  // CHECK: %[[HIR:.+]] = reshape %[[HI]] : tensor<f32> -> tensor<1x1xf32>
  // CHECK: %[[UD0:.+]] = dim %[[SEL]] dimension = 0 : tensor<?x?xf32>
  // CHECK: %[[UD1:.+]] = dim %[[SEL]] dimension = 1 : tensor<?x?xf32>
  // CHECK: %[[HIB:.+]] = broadcast %[[HIR]] dynamic_dims(%[[UD0]], %[[UD1]]) : tensor<1x1xf32> -> tensor<?x?xf32>
  // CHECK: %[[MAX:.+]] = max %[[LOB]], %[[SEL]] : tensor<?x?xf32>
  // CHECK: %[[MIN:.+]] = min %[[HIB]], %[[MAX]] : tensor<?x?xf32>
  %1 = stablehlo.clamp %lo, %0, %hi : (tensor<f32>, tensor<?x?xf32>, tensor<f32>) -> tensor<?x?xf32>
  // CHECK: results %[[MIN]] : tensor<?x?xf32>
  return %1 : tensor<?x?xf32>
}

// -----

// get_dimension_size folds static dims to constants and lowers dynamic dims
// through nv_tensor_ir.dim + nv_tensor_ir.from_index.
// CHECK-LABEL: nv_tensor_ir.graph @get_dimension_size
// CHECK-SAME: (%[[X:.+]]: tensor<?x8xf32>) -> (tensor<si32>, tensor<si32>)
func.func @get_dimension_size(%x: tensor<?x8xf32>) -> (tensor<i32>, tensor<i32>) {
  // CHECK: %[[DIM:.+]] = dim %[[X]] dimension = 0 : tensor<?x8xf32>
  // CHECK: %[[DYN:.+]] = from_index %[[DIM]] : tensor<si32>
  %0 = stablehlo.get_dimension_size %x, dim = 0 : (tensor<?x8xf32>) -> tensor<i32>
  // CHECK: %[[CST:.+]] = constant dense<8> : tensor<si32>
  %1 = stablehlo.get_dimension_size %x, dim = 1 : (tensor<?x8xf32>) -> tensor<i32>
  // CHECK: results %[[DYN]], %[[CST]] : tensor<si32>, tensor<si32>
  return %0, %1 : tensor<i32>, tensor<i32>
}

// -----

// dynamic_reshape traces StableHLO shape arithmetic (get_dimension_size,
// multiply, concatenate) directly into nv_tensor_ir.dim + arith.muli.
// CHECK-LABEL: nv_tensor_ir.graph @dynamic_reshape_stablehlo_shape
// CHECK-SAME: (%[[X:.+]]: tensor<?x8xf32>) -> tensor<?x4xf32>
func.func @dynamic_reshape_stablehlo_shape(%x: tensor<?x8xf32>) -> tensor<?x4xf32> {
  // CHECK-NOT: to_index
  // CHECK-DAG: %[[C2:.+]] = arith.constant 2 : index
  // CHECK-DAG: %[[DIM:.+]] = dim %[[X]] dimension = 0 : tensor<?x8xf32>
  // CHECK: %[[PROD:.+]] = arith.muli %[[DIM]], %[[C2]] : index
  // CHECK: %[[RES:.+]] = reshape %[[X]] dynamic_dims(%[[PROD]]) : tensor<?x8xf32> -> tensor<?x4xf32>
  // CHECK: results %[[RES]] : tensor<?x4xf32>
  %d0 = stablehlo.get_dimension_size %x, dim = 0 : (tensor<?x8xf32>) -> tensor<i32>
  %two = stablehlo.constant dense<2> : tensor<i32>
  %twice = stablehlo.multiply %d0, %two : tensor<i32>
  %twice_1d = stablehlo.reshape %twice : (tensor<i32>) -> tensor<1xi32>
  %four = stablehlo.constant dense<[4]> : tensor<1xi32>
  %shape = stablehlo.concatenate %twice_1d, %four, dim = 0 : (tensor<1xi32>, tensor<1xi32>) -> tensor<2xi32>
  %0 = stablehlo.dynamic_reshape %x, %shape : (tensor<?x8xf32>, tensor<2xi32>) -> tensor<?x4xf32>
  return %0 : tensor<?x4xf32>
}

// -----

// dynamic_reshape traces tensor.dim + arith + tensor.from_elements directly
// into nv_tensor_ir.dim + arith index ops.
// CHECK-LABEL: nv_tensor_ir.graph @dynamic_reshape_from_elements
// CHECK-SAME: (%[[X:.+]]: tensor<?x8xf32>) -> tensor<?x4xf32>
func.func @dynamic_reshape_from_elements(%x: tensor<?x8xf32>) -> tensor<?x4xf32> {
  // CHECK-NOT: tensor.
  // CHECK-NOT: to_index
  // CHECK-DAG: %[[C2:.+]] = arith.constant 2 : index
  // CHECK-DAG: %[[DIM:.+]] = dim %[[X]] dimension = 0 : tensor<?x8xf32>
  // CHECK: %[[PROD:.+]] = arith.muli %[[DIM]], %[[C2]] : index
  // CHECK: %[[RES:.+]] = reshape %[[X]] dynamic_dims(%[[PROD]]) : tensor<?x8xf32> -> tensor<?x4xf32>
  // CHECK: results %[[RES]] : tensor<?x4xf32>
  %c0 = arith.constant 0 : index
  %c2 = arith.constant 2 : index
  %c4 = arith.constant 4 : index
  %d0 = tensor.dim %x, %c0 : tensor<?x8xf32>
  %n = arith.muli %d0, %c2 : index
  %shape = tensor.from_elements %n, %c4 : tensor<2xindex>
  %0 = stablehlo.dynamic_reshape %x, %shape : (tensor<?x8xf32>, tensor<2xindex>) -> tensor<?x4xf32>
  return %0 : tensor<?x4xf32>
}

// -----

// An opaque shape tensor argument falls back to slice + to_index.
// CHECK-LABEL: nv_tensor_ir.graph @dynamic_reshape_opaque_shape
// CHECK-SAME: (%[[X:.+]]: tensor<?xf32>, %[[S:.+]]: tensor<2xsi32>) -> tensor<?x4xf32>
func.func @dynamic_reshape_opaque_shape(%x: tensor<?xf32>, %s: tensor<2xi32>) -> tensor<?x4xf32> {
  // CHECK: %[[SL:.+]] = slice %[[S]] starts = [0] limits = [1] strides = [1] : tensor<2xsi32> -> tensor<1xsi32>
  // CHECK: %[[IDX:.+]] = to_index %[[SL]] : tensor<1xsi32>
  // CHECK: %[[RES:.+]] = reshape %[[X]] dynamic_dims(%[[IDX]]) : tensor<?xf32> -> tensor<?x4xf32>
  // CHECK: results %[[RES]] : tensor<?x4xf32>
  %0 = stablehlo.dynamic_reshape %x, %s : (tensor<?xf32>, tensor<2xi32>) -> tensor<?x4xf32>
  return %0 : tensor<?x4xf32>
}

// -----

// dynamic_iota extracts dynamic extents into nv_tensor_ir.iota dynamic_dims.
// CHECK-LABEL: nv_tensor_ir.graph @dynamic_iota
// CHECK-SAME: (%[[X:.+]]: tensor<?x?xf32>) -> tensor<?x?xsi32>
func.func @dynamic_iota(%x: tensor<?x?xf32>) -> tensor<?x?xi32> {
  // CHECK: %[[D0:.+]] = dim %[[X]] dimension = 0 : tensor<?x?xf32>
  // CHECK: %[[D1:.+]] = dim %[[X]] dimension = 1 : tensor<?x?xf32>
  // CHECK: %[[IOTA:.+]] = iota dimension = 1 dynamic_dims(%[[D0]], %[[D1]]) : tensor<?x?xsi32>
  // CHECK: results %[[IOTA]] : tensor<?x?xsi32>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %d0 = tensor.dim %x, %c0 : tensor<?x?xf32>
  %d1 = tensor.dim %x, %c1 : tensor<?x?xf32>
  %shape = tensor.from_elements %d0, %d1 : tensor<2xindex>
  %0 = stablehlo.dynamic_iota %shape, dim = 1 : (tensor<2xindex>) -> tensor<?x?xi32>
  return %0 : tensor<?x?xi32>
}

// -----

// dynamic_broadcast_in_dim expands unit dims and preserves known-nonexpanding
// dynamic dims.
// CHECK-LABEL: nv_tensor_ir.graph @dynamic_broadcast_in_dim
// CHECK-SAME: (%[[V:.+]]: tensor<?xf32>, %[[REF:.+]]: tensor<?x?xf32>) -> tensor<?x?xf32>
func.func @dynamic_broadcast_in_dim(%v: tensor<?xf32>, %ref: tensor<?x?xf32>) -> tensor<?x?xf32> {
  // CHECK-DAG: %[[R0:.+]] = dim %[[REF]] dimension = 0 : tensor<?x?xf32>
  // CHECK-DAG: %[[R1:.+]] = dim %[[REF]] dimension = 1 : tensor<?x?xf32>
  // CHECK-DAG: %[[V0:.+]] = dim %[[V]] dimension = 0 : tensor<?xf32>
  // CHECK: %[[EXP:.+]] = reshape %[[V]] dynamic_dims(%[[V0]]) : tensor<?xf32> -> tensor<1x?xf32>
  // CHECK: %[[BCAST:.+]] = broadcast %[[EXP]] dynamic_dims(%[[R0]], %[[R1]]) : tensor<1x?xf32> -> tensor<?x?xf32>
  // CHECK: results %[[BCAST]] : tensor<?x?xf32>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %r0 = tensor.dim %ref, %c0 : tensor<?x?xf32>
  %r1 = tensor.dim %ref, %c1 : tensor<?x?xf32>
  %shape = tensor.from_elements %r0, %r1 : tensor<2xindex>
  %0 = stablehlo.dynamic_broadcast_in_dim %v, %shape, dims = [1] {known_nonexpanding_dimensions = array<i64: 0>} : (tensor<?xf32>, tensor<2xindex>) -> tensor<?x?xf32>
  return %0 : tensor<?x?xf32>
}

// -----

// A no-op dynamic_broadcast_in_dim records the promised equality via
// nv_tensor_ir.assume_shape for ShapeOracle.
// CHECK-LABEL: nv_tensor_ir.graph @dynamic_broadcast_noop_assume_shape
// CHECK-SAME: (%[[X:.+]]: tensor<?x8xf32>, %[[REF:.+]]: tensor<?x8xf32>) -> tensor<?x8xf32>
func.func @dynamic_broadcast_noop_assume_shape(%x: tensor<?x8xf32>, %ref: tensor<?x8xf32>) -> tensor<?x8xf32> {
  // CHECK: %[[R0:.+]] = dim %[[REF]] dimension = 0 : tensor<?x8xf32>
  // CHECK: assume_shape %[[X]], [%[[R0]], 8] : tensor<?x8xf32>
  // CHECK: results %[[X]] : tensor<?x8xf32>
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %r0 = tensor.dim %ref, %c0 : tensor<?x8xf32>
  %shape = tensor.from_elements %r0, %c8 : tensor<2xindex>
  %0 = stablehlo.dynamic_broadcast_in_dim %x, %shape, dims = [0, 1] {known_nonexpanding_dimensions = array<i64: 0, 1>} : (tensor<?x8xf32>, tensor<2xindex>) -> tensor<?x8xf32>
  return %0 : tensor<?x8xf32>
}

// -----

// dynamic_broadcast_in_dim with static expansion alongside a dynamic dim.
// CHECK-LABEL: nv_tensor_ir.graph @dynamic_broadcast_static_expand
// CHECK-SAME: (%[[X:.+]]: tensor<?xf32>) -> tensor<?x4xf32>
func.func @dynamic_broadcast_static_expand(%x: tensor<?xf32>) -> tensor<?x4xf32> {
  // CHECK: %[[D0:.+]] = dim %[[X]] dimension = 0 : tensor<?xf32>
  // CHECK: %[[RD0:.+]] = dim %[[X]] dimension = 0 : tensor<?xf32>
  // CHECK: %[[R:.+]] = reshape %[[X]] dynamic_dims(%[[RD0]]) : tensor<?xf32> -> tensor<?x1xf32>
  // CHECK: %[[B:.+]] = broadcast %[[R]] dynamic_dims(%[[D0]]) : tensor<?x1xf32> -> tensor<?x4xf32>
  // CHECK: results %[[B]] : tensor<?x4xf32>
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  %d0 = tensor.dim %x, %c0 : tensor<?xf32>
  %shape = tensor.from_elements %d0, %c4 : tensor<2xindex>
  %0 = stablehlo.dynamic_broadcast_in_dim %x, %shape, dims = [0] {known_nonexpanding_dimensions = array<i64: 0>} : (tensor<?xf32>, tensor<2xindex>) -> tensor<?x4xf32>
  return %0 : tensor<?x4xf32>
}

// -----

// Dynamic dot_general flattens multi-dim dynamic batch/free dimensions using
// nv_tensor_ir.dim + arith.muli and restores the result shape.
// CHECK-LABEL: nv_tensor_ir.graph @dynamic_dot_general
// CHECK-SAME: (%[[A:.+]]: tensor<?x2x?x8xf32>, %[[B:.+]]: tensor<?x2x8x?xf32>) -> tensor<?x2x?x?xf32>
func.func @dynamic_dot_general(%a: tensor<?x2x?x8xf32>, %b: tensor<?x2x8x?xf32>) -> tensor<?x2x?x?xf32> {
  // CHECK-DAG: %[[C2:.+]] = arith.constant 2 : index
  // CHECK-DAG: %[[AB0:.+]] = dim %[[A]] dimension = 0 : tensor<?x2x?x8xf32>
  // CHECK: %[[AB_FLAT:.+]] = arith.muli %[[AB0]], %[[C2]] : index
  // CHECK: %[[AM:.+]] = dim %[[A]] dimension = 2 : tensor<?x2x?x8xf32>
  // CHECK: %[[AR:.+]] = reshape %[[A]] dynamic_dims(%[[AB_FLAT]], %[[AM]]) : tensor<?x2x?x8xf32> -> tensor<?x?x8xf32>
  // CHECK: %[[BR:.+]] = reshape %[[B]] dynamic_dims(%{{.+}}, %{{.+}}) : tensor<?x2x8x?xf32> -> tensor<?x8x?xf32>
  // CHECK: %[[MM:.+]] = matmul(%[[AR]], %[[BR]]) : (tensor<?x?x8xf32>, tensor<?x8x?xf32>) -> tensor<?x?x?xf32>
  // CHECK: %[[RB:.+]] = dim %[[A]] dimension = 0 : tensor<?x2x?x8xf32>
  // CHECK: %[[RM:.+]] = dim %[[A]] dimension = 2 : tensor<?x2x?x8xf32>
  // CHECK: %[[RN:.+]] = dim %[[B]] dimension = 3 : tensor<?x2x8x?xf32>
  // CHECK: %[[RES:.+]] = reshape %[[MM]] dynamic_dims(%[[RB]], %[[RM]], %[[RN]]) : tensor<?x?x?xf32> -> tensor<?x2x?x?xf32>
  // CHECK: results %[[RES]] : tensor<?x2x?x?xf32>
  %0 = stablehlo.dot_general %a, %b, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<?x2x?x8xf32>, tensor<?x2x8x?xf32>) -> tensor<?x2x?x?xf32>
  return %0 : tensor<?x2x?x?xf32>
}

// -----

// Dynamic operand for dynamic_slice clamps signed and unsigned starts in index
// space against dim(operand, d) - size[d].
// CHECK-LABEL: nv_tensor_ir.graph @dynamic_slice_on_dynamic_operand
// CHECK-SAME: (%[[X:.+]]: tensor<?xf32>, %[[I:.+]]: tensor<si32>, %[[U:.+]]: tensor<ui64>) -> (tensor<4xf32>, tensor<4xf32>)
func.func @dynamic_slice_on_dynamic_operand(%x: tensor<?xf32>, %i: tensor<i32>, %u: tensor<ui64>) -> (tensor<4xf32>, tensor<4xf32>) {
  // CHECK: %[[IIDX:.+]] = to_index %[[I]] : tensor<si32>
  // CHECK: %[[D0:.+]] = dim %[[X]] dimension = 0 : tensor<?xf32>
  // CHECK: %[[C4:.+]] = arith.constant 4 : index
  // CHECK: %[[UP0:.+]] = arith.subi %[[D0]], %[[C4]] : index
  // CHECK: %[[C0:.+]] = arith.constant 0 : index
  // CHECK: %[[ILO:.+]] = arith.maxsi %[[IIDX]], %[[C0]] : index
  // CHECK: %[[ICL:.+]] = arith.minsi %[[ILO]], %[[UP0]] : index
  // CHECK: %[[S0:.+]] = slice %[[X]] starts = [%[[ICL]]] limits = [4] strides = [1] : tensor<?xf32> -> tensor<4xf32>
  %0 = stablehlo.dynamic_slice %x, %i, sizes = [4] : (tensor<?xf32>, tensor<i32>) -> tensor<4xf32>
  // CHECK: %[[UIDX:.+]] = to_index %[[U]] : tensor<ui64>
  // CHECK: %[[D1:.+]] = dim %[[X]] dimension = 0 : tensor<?xf32>
  // CHECK: %[[C4B:.+]] = arith.constant 4 : index
  // CHECK: %[[UP1:.+]] = arith.subi %[[D1]], %[[C4B]] : index
  // CHECK: %[[UCL:.+]] = arith.minui %[[UIDX]], %[[UP1]] : index
  // CHECK: %[[S1:.+]] = slice %[[X]] starts = [%[[UCL]]] limits = [4] strides = [1] : tensor<?xf32> -> tensor<4xf32>
  %1 = stablehlo.dynamic_slice %x, %u, sizes = [4] : (tensor<?xf32>, tensor<ui64>) -> tensor<4xf32>
  // CHECK: results %[[S0]], %[[S1]] : tensor<4xf32>, tensor<4xf32>
  return %0, %1 : tensor<4xf32>, tensor<4xf32>
}

// -----

// Dynamic operand and update for dynamic_update_slice: signed start goes
// directly to to_index (update_slice clamps it), ui64 start is upper-clamped.
// CHECK-LABEL: nv_tensor_ir.graph @dynamic_update_slice_dynamic
// CHECK-SAME: (%[[X:.+]]: tensor<?xf32>, %[[U:.+]]: tensor<?xf32>, %[[I:.+]]: tensor<si32>, %[[J:.+]]: tensor<ui64>) -> (tensor<?xf32>, tensor<?xf32>)
func.func @dynamic_update_slice_dynamic(%x: tensor<?xf32>, %u: tensor<?xf32>, %i: tensor<i32>, %j: tensor<ui64>) -> (tensor<?xf32>, tensor<?xf32>) {
  // CHECK: %[[IIDX:.+]] = to_index %[[I]] : tensor<si32>
  // CHECK: %[[R0:.+]] = update_slice %[[X]], %[[U]] starts = [%[[IIDX]]] : tensor<?xf32>, tensor<?xf32> -> tensor<?xf32>
  %0 = stablehlo.dynamic_update_slice %x, %u, %i : (tensor<?xf32>, tensor<?xf32>, tensor<i32>) -> tensor<?xf32>
  // CHECK: %[[JIDX:.+]] = to_index %[[J]] : tensor<ui64>
  // CHECK: %[[XD:.+]] = dim %[[X]] dimension = 0 : tensor<?xf32>
  // CHECK: %[[UD:.+]] = dim %[[U]] dimension = 0 : tensor<?xf32>
  // CHECK: %[[UP:.+]] = arith.subi %[[XD]], %[[UD]] : index
  // CHECK: %[[JCL:.+]] = arith.minui %[[JIDX]], %[[UP]] : index
  // CHECK: %[[R1:.+]] = update_slice %[[X]], %[[U]] starts = [%[[JCL]]] : tensor<?xf32>, tensor<?xf32> -> tensor<?xf32>
  %1 = stablehlo.dynamic_update_slice %x, %u, %j : (tensor<?xf32>, tensor<?xf32>, tensor<ui64>) -> tensor<?xf32>
  // CHECK: results %[[R0]], %[[R1]] : tensor<?xf32>, tensor<?xf32>
  return %0, %1 : tensor<?xf32>, tensor<?xf32>
}

// -----

// Dynamic gather with dynamic source and multi-dim dynamic indices flattens
// window count via nv_tensor_ir.dim + arith.muli and unflattens back.
// CHECK-LABEL: nv_tensor_ir.graph @dynamic_gather
// CHECK-SAME: (%[[T:.+]]: tensor<?x4xf32>, %[[IDX:.+]]: tensor<?x3x1xsi32>) -> tensor<?x3x4xf32>
func.func @dynamic_gather(%t: tensor<?x4xf32>, %idx: tensor<?x3x1xi32>) -> tensor<?x3x4xf32> {
  // CHECK: %[[I0:.+]] = dim %[[IDX]] dimension = 0 : tensor<?x3x1xsi32>
  // CHECK: %[[C3:.+]] = arith.constant 3 : index
  // CHECK: %[[W:.+]] = arith.muli %[[I0]], %[[C3]] : index
  // CHECK: %[[FLAT:.+]] = reshape %[[IDX]] dynamic_dims(%[[W]]) : tensor<?x3x1xsi32> -> tensor<?x1xsi32>
  // CHECK: %[[G:.+]] = gather %[[T]][%[[FLAT]]] dims = [0] : tensor<?x4xf32>, tensor<?x1xsi32> -> tensor<?x1x4xf32>
  // CHECK: %[[I0B:.+]] = dim %[[IDX]] dimension = 0 : tensor<?x3x1xsi32>
  // CHECK: %[[RES:.+]] = reshape %[[G]] dynamic_dims(%[[I0B]]) : tensor<?x1x4xf32> -> tensor<?x3x4xf32>
  // CHECK: results %[[RES]] : tensor<?x3x4xf32>
  %0 = "stablehlo.gather"(%t, %idx) <{
      dimension_numbers = #stablehlo.gather<offset_dims = [2], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 2>,
      indices_are_sorted = false, slice_sizes = array<i64: 1, 4>}>
      : (tensor<?x4xf32>, tensor<?x3x1xi32>) -> tensor<?x3x4xf32>
  return %0 : tensor<?x3x4xf32>
}

// -----

// Dynamic scatter with dynamic dest, indices, and updates.
// CHECK-LABEL: nv_tensor_ir.graph @dynamic_scatter
// CHECK-SAME: (%[[DEST:.+]]: tensor<?x8xf32>, %[[IDX:.+]]: tensor<?x1xsi32>, %[[UPD:.+]]: tensor<?x8xf32>) -> tensor<?x8xf32>
func.func @dynamic_scatter(%dest: tensor<?x8xf32>, %idx: tensor<?x1xi32>, %upd: tensor<?x8xf32>) -> tensor<?x8xf32> {
  // CHECK: %[[W:.+]] = dim %[[IDX]] dimension = 0 : tensor<?x1xsi32>
  // CHECK: %[[UR:.+]] = reshape %[[UPD]] dynamic_dims(%[[W]]) : tensor<?x8xf32> -> tensor<?x1x8xf32>
  // CHECK: %[[S:.+]] = scatter %[[DEST]][%[[IDX]]], %[[UR]] dims = [0] combiner = add : tensor<?x8xf32>, tensor<?x1xsi32>, tensor<?x1x8xf32> -> tensor<?x8xf32>
  // CHECK: results %[[S]] : tensor<?x8xf32>
  %0 = "stablehlo.scatter"(%dest, %idx, %upd) <{
      indices_are_sorted = false, unique_indices = false,
      scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
    ^bb0(%old: tensor<f32>, %new: tensor<f32>):
      %sum = stablehlo.add %old, %new : tensor<f32>
      stablehlo.return %sum : tensor<f32>
  }) : (tensor<?x8xf32>, tensor<?x1xi32>, tensor<?x8xf32>) -> tensor<?x8xf32>
  return %0 : tensor<?x8xf32>
}

// -----

// Non-default entry layouts on dynamic boundary tensors emit `?` for strides
// that depend on dynamic minor dimensions, and static strides otherwise.
// CHECK-LABEL: nv_tensor_ir.graph @main
// CHECK-SAME: (%[[A:.+]]: tensor<?x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, ?]>},
// CHECK-SAME:  %[[B:.+]]: tensor<4x?x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 32, 1]>})
module attributes {mhlo.xla_entry_computation_parameter_layouts = [dense<[0, 1]> : tensor<2xindex>, dense<[2, 0, 1]> : tensor<3xindex>]} {
  func.func @main(%a: tensor<?x8xf32>, %b: tensor<4x?x8xf32>) -> tensor<?x8xf32> {
    return %a : tensor<?x8xf32>
  }
}

// -----

// Empty tensors omit mem_layout strides (TensorIR's mem_layout verifier
// requires nonempty shapes for explicit strides).
// CHECK-LABEL: nv_tensor_ir.graph @main
// CHECK-SAME: (%[[A:[^:]+]]: tensor<?x0x?x4xf32>) -> tensor<?x0x?x4xf32>
// CHECK-NOT: mem_layout
// CHECK: results %[[A]] : tensor<?x0x?x4xf32>
module attributes {mhlo.xla_entry_computation_parameter_layouts = [dense<[0, 1, 2, 3]> : tensor<4xindex>]} {
  func.func @main(%a: tensor<?x0x?x4xf32>) -> tensor<?x0x?x4xf32> {
    return %a : tensor<?x0x?x4xf32>
  }
}

// -----

// dynamic_reshape must not elide a reshape solely because input and result
// have the same dynamic MLIR type (e.g. swapping runtime extents 2x3 -> 3x2).
// CHECK-LABEL: nv_tensor_ir.graph @dynamic_reshape_same_type_swapped
// CHECK-SAME: (%[[X:.+]]: tensor<?x?xf32>) -> tensor<?x?xf32>
func.func @dynamic_reshape_same_type_swapped(%x: tensor<?x?xf32>) -> tensor<?x?xf32> {
  // CHECK-DAG: %[[D0:.+]] = dim %[[X]] dimension = 0 : tensor<?x?xf32>
  // CHECK-DAG: %[[D1:.+]] = dim %[[X]] dimension = 1 : tensor<?x?xf32>
  // CHECK: %[[R:.+]] = reshape %[[X]] dynamic_dims(%[[D1]], %[[D0]]) : tensor<?x?xf32> -> tensor<?x?xf32>
  // CHECK: results %[[R]] : tensor<?x?xf32>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %d0 = tensor.dim %x, %c0 : tensor<?x?xf32>
  %d1 = tensor.dim %x, %c1 : tensor<?x?xf32>
  %shape = tensor.from_elements %d1, %d0 : tensor<2xindex>
  %0 = stablehlo.dynamic_reshape %x, %shape : (tensor<?x?xf32>, tensor<2xindex>) -> tensor<?x?xf32>
  return %0 : tensor<?x?xf32>
}

// -----

// Value-changing conversions (i32 -> i1 -> i32) in shape tensors are preserved
// rather than skipped during shape tracing.
// CHECK-LABEL: nv_tensor_ir.graph @value_changing_shape_convert
func.func @value_changing_shape_convert() -> tensor<?xi32> {
  // CHECK: %[[C2:.+]] = constant dense<2> : tensor<1xsi32>
  // CHECK: %[[B:.+]] = convert %[[C2]] : tensor<1xsi32> -> tensor<1xi1>
  // CHECK: %[[S:.+]] = convert %[[B]] : tensor<1xi1> -> tensor<1xsi32>
  // CHECK: %[[IDX:.+]] = to_index %[[S]] : tensor<1xsi32>
  // CHECK: %[[IOTA:.+]] = iota dimension = 0 dynamic_dims(%[[IDX]]) : tensor<?xsi32>
  // CHECK: results %[[IOTA]] : tensor<?xsi32>
  %c2 = stablehlo.constant dense<[2]> : tensor<1xi32>
  %b = stablehlo.convert %c2 : (tensor<1xi32>) -> tensor<1xi1>
  %s = stablehlo.convert %b : (tensor<1xi1>) -> tensor<1xi32>
  %0 = stablehlo.dynamic_iota %s, dim = 0 : (tensor<1xi32>) -> tensor<?xi32>
  return %0 : tensor<?xi32>
}

// -----

// Compatible non-scalar select predicate and clamp bound are refined with
// shape_cast rather than rejected.
// CHECK-LABEL: nv_tensor_ir.graph @compatible_select_and_clamp
// CHECK-SAME: (%[[P:.+]]: tensor<?xi1>, %[[X:.+]]: tensor<4xf32>, %[[LO:.+]]: tensor<?xf32>, %[[HI:.+]]: tensor<f32>) -> tensor<4xf32>
func.func @compatible_select_and_clamp(%p: tensor<?xi1>, %x: tensor<4xf32>, %lo: tensor<?xf32>, %hi: tensor<f32>) -> tensor<4xf32> {
  // CHECK: %[[PC:.+]] = shape_cast %[[P]] : tensor<?xi1> -> tensor<4xi1>
  // CHECK: %[[SEL:.+]] = binary_select %[[PC]], %[[X]], %[[X]] : tensor<4xf32>
  %0 = stablehlo.select %p, %x, %x : (tensor<?xi1>, tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  // CHECK: %[[LOC:.+]] = shape_cast %[[LO]] : tensor<?xf32> -> tensor<4xf32>
  // CHECK: %[[HIR:.+]] = reshape %[[HI]] : tensor<f32> -> tensor<1xf32>
  // CHECK: %[[HIB:.+]] = broadcast %[[HIR]] : tensor<1xf32> -> tensor<4xf32>
  // CHECK: %[[MAX:.+]] = max %[[LOC]], %[[SEL]] : tensor<4xf32>
  // CHECK: %[[MIN:.+]] = min %[[HIB]], %[[MAX]] : tensor<4xf32>
  %1 = stablehlo.clamp %lo, %0, %hi : (tensor<?xf32>, tensor<4xf32>, tensor<f32>) -> tensor<4xf32>
  // CHECK: results %[[MIN]] : tensor<4xf32>
  return %1 : tensor<4xf32>
}

// -----

// Gather accepts compatible declared result shapes (via shape_cast) and empty
// batching dimensions with slice_sizes = 0.
// CHECK-LABEL: nv_tensor_ir.graph @gather_compatible_and_empty_batch
// CHECK-SAME: (%[[T:.+]]: tensor<8xf32>, %[[I:.+]]: tensor<2x1xsi32>, %[[EB:.+]]: tensor<0x4xf32>, %[[EI:.+]]: tensor<0x1xsi32>)
func.func @gather_compatible_and_empty_batch(%t: tensor<8xf32>, %i: tensor<2x1xi32>, %eb: tensor<0x4xf32>, %ei: tensor<0x1xi32>) -> (tensor<?xf32>, tensor<0xf32>) {
  // CHECK: %[[G0:.+]] = gather %[[T]][%[[I]]] dims = [0] : tensor<8xf32>, tensor<2x1xsi32> -> tensor<2x1xf32>
  // CHECK: %[[R0:.+]] = reshape %[[G0]] : tensor<2x1xf32> -> tensor<2xf32>
  // CHECK: %[[C0:.+]] = shape_cast %[[R0]] : tensor<2xf32> -> tensor<?xf32>
  %0 = "stablehlo.gather"(%t, %i) <{
      dimension_numbers = #stablehlo.gather<offset_dims = [], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>,
      indices_are_sorted = false, slice_sizes = array<i64: 1>}>
      : (tensor<8xf32>, tensor<2x1xi32>) -> tensor<?xf32>
  // CHECK: %[[EIR:.+]] = reshape %[[EI]] : tensor<0x1xsi32> -> tensor<0x1x1xsi32>
  // CHECK: %[[G1:.+]] = gather %[[EB]][%[[EIR]]] dims = [1] batch_dims = 1 : tensor<0x4xf32>, tensor<0x1x1xsi32> -> tensor<0x1x1xf32>
  // CHECK: %[[R1:.+]] = reshape %[[G1]] : tensor<0x1x1xf32> -> tensor<0xf32>
  %1 = "stablehlo.gather"(%eb, %ei) <{
      dimension_numbers = #stablehlo.gather<offset_dims = [], collapsed_slice_dims = [1], operand_batching_dims = [0], start_indices_batching_dims = [0], start_index_map = [1], index_vector_dim = 1>,
      indices_are_sorted = false, slice_sizes = array<i64: 0, 1>}>
      : (tensor<0x4xf32>, tensor<0x1xi32>) -> tensor<0xf32>
  // CHECK: results %[[C0]], %[[R1]] : tensor<?xf32>, tensor<0xf32>
  return %0, %1 : tensor<?xf32>, tensor<0xf32>
}

// -----

// Materializing a runtime i64 tensor from tensor.from_elements lowers directly
// through nv_tensor_ir.from_index without losing precision.
// CHECK-LABEL: nv_tensor_ir.graph @from_elements_i64_lossless
// CHECK-SAME: (%[[X:.+]]: tensor<?xf32>) -> tensor<1xsi64>
func.func @from_elements_i64_lossless(%x: tensor<?xf32>) -> tensor<1xi64> {
  // CHECK: %[[D0:.+]] = dim %[[X]] dimension = 0 : tensor<?xf32>
  // CHECK: %[[I64:.+]] = arith.index_cast %[[D0]] : index to i64
  // CHECK: %[[IDX:.+]] = arith.index_cast %[[I64]] : i64 to index
  // CHECK: %[[RES:.+]] = from_index %[[IDX]] : tensor<1xsi64>
  // CHECK: results %[[RES]] : tensor<1xsi64>
  %c0 = arith.constant 0 : index
  %d0 = tensor.dim %x, %c0 : tensor<?xf32>
  %i = arith.index_cast %d0 : index to i64
  %t = tensor.from_elements %i : tensor<1xi64>
  return %t : tensor<1xi64>
}

// -----

// Convert and compare reconcile compatible operand/result shapes via shape_cast
// so TensorIR's exact-shape predicates hold.
// CHECK-LABEL: nv_tensor_ir.graph @compatible_convert_and_compare
// CHECK-SAME: (%[[X:.+]]: tensor<?xf32>, %[[Y:.+]]: tensor<2xf32>, %[[B0:.+]]: tensor<?xi1>, %[[B1:.+]]: tensor<2xi1>)
func.func @compatible_convert_and_compare(%x: tensor<?xf32>, %y: tensor<2xf32>, %b0: tensor<?xi1>, %b1: tensor<2xi1>) -> (tensor<2xf64>, tensor<?xf64>, tensor<?xi1>, tensor<2xi1>) {
  // CHECK: %[[X2:.+]] = shape_cast %[[X]] : tensor<?xf32> -> tensor<2xf32>
  // CHECK: %[[C0:.+]] = convert %[[X2]] : tensor<2xf32> -> tensor<2xf64>
  %0 = stablehlo.convert %x : (tensor<?xf32>) -> tensor<2xf64>
  // CHECK: %[[C1_2:.+]] = convert %[[Y]] : tensor<2xf32> -> tensor<2xf64>
  // CHECK: %[[C1:.+]] = shape_cast %[[C1_2]] : tensor<2xf64> -> tensor<?xf64>
  %1 = stablehlo.convert %y : (tensor<2xf32>) -> tensor<?xf64>
  // CHECK: %[[XC:.+]] = shape_cast %[[X]] : tensor<?xf32> -> tensor<2xf32>
  // CHECK: %[[CMP2:.+]] = cmp %[[XC]] olt %[[Y]] : tensor<2xf32>
  // CHECK: %[[CMP:.+]] = shape_cast %[[CMP2]] : tensor<2xi1> -> tensor<?xi1>
  %2 = stablehlo.compare LT, %x, %y : (tensor<?xf32>, tensor<2xf32>) -> tensor<?xi1>
  // CHECK: %[[B0C:.+]] = shape_cast %[[B0]] : tensor<?xi1> -> tensor<2xi1>
  // CHECK: %[[NB1:.+]] = not %[[B1]] : tensor<2xi1>
  // CHECK: %[[BGT:.+]] = and %[[B0C]], %[[NB1]] : tensor<2xi1>
  %3 = stablehlo.compare GT, %b0, %b1 : (tensor<?xi1>, tensor<2xi1>) -> tensor<2xi1>
  // CHECK: results %[[C0]], %[[C1]], %[[CMP]], %[[BGT]]
  return %0, %1, %2, %3 : tensor<2xf64>, tensor<?xf64>, tensor<?xi1>, tensor<2xi1>
}

// -----

// Gather and scatter reconcile compatible batch extents (e.g. static vs dynamic)
// via shape_cast before emitting nv_tensor_ir.gather / nv_tensor_ir.scatter.
// CHECK-LABEL: nv_tensor_ir.graph @compatible_gather_and_scatter_batch
// CHECK-SAME: (%[[SRC:.+]]: tensor<4x8xf32>, %[[DYN_IDX:.+]]: tensor<?x3x1xsi32>, %[[DYN_UPD:.+]]: tensor<?x3xf32>, %[[DYN_DEST:.+]]: tensor<?x8xf32>, %[[STAT_IDX:.+]]: tensor<4x3x1xsi32>, %[[STAT_UPD:.+]]: tensor<4x3xf32>)
func.func @compatible_gather_and_scatter_batch(
    %src: tensor<4x8xf32>, %dyn_idx: tensor<?x3x1xi32>, %dyn_upd: tensor<?x3xf32>,
    %dyn_dest: tensor<?x8xf32>, %stat_idx: tensor<4x3x1xi32>, %stat_upd: tensor<4x3xf32>)
    -> (tensor<?x3xf32>, tensor<4x8xf32>, tensor<?x8xf32>) {
  // CHECK: %[[GI:.+]] = shape_cast %[[DYN_IDX]] : tensor<?x3x1xsi32> -> tensor<4x3x1xsi32>
  // CHECK: %[[G:.+]] = gather %[[SRC]][%[[GI]]] dims = [1] batch_dims = 1 : tensor<4x8xf32>, tensor<4x3x1xsi32> -> tensor<4x3x1xf32>
  // CHECK: %[[GR:.+]] = reshape %[[G]] : tensor<4x3x1xf32> -> tensor<4x3xf32>
  // CHECK: %[[GC:.+]] = shape_cast %[[GR]] : tensor<4x3xf32> -> tensor<?x3xf32>
  %0 = "stablehlo.gather"(%src, %dyn_idx) <{
      dimension_numbers = #stablehlo.gather<
        offset_dims = [], collapsed_slice_dims = [1],
        operand_batching_dims = [0], start_indices_batching_dims = [0],
        start_index_map = [1], index_vector_dim = 2>,
      indices_are_sorted = false, slice_sizes = array<i64: 1, 1>}>
      : (tensor<4x8xf32>, tensor<?x3x1xi32>) -> tensor<?x3xf32>
  // CHECK: %[[SI0:.+]] = shape_cast %[[DYN_IDX]] : tensor<?x3x1xsi32> -> tensor<4x3x1xsi32>
  // CHECK: %[[SU0C:.+]] = shape_cast %[[DYN_UPD]] : tensor<?x3xf32> -> tensor<4x3xf32>
  // CHECK: %[[SU0R:.+]] = reshape %[[SU0C]] : tensor<4x3xf32> -> tensor<4x3x1xf32>
  // CHECK: %[[S0:.+]] = scatter %[[SRC]][%[[SI0]]], %[[SU0R]] dims = [1] batch_dims = 1 : tensor<4x8xf32>, tensor<4x3x1xsi32>, tensor<4x3x1xf32> -> tensor<4x8xf32>
  %1 = "stablehlo.scatter"(%src, %dyn_idx, %dyn_upd) <{
      indices_are_sorted = false, unique_indices = false,
      scatter_dimension_numbers = #stablehlo.scatter<
        inserted_window_dims = [1],
        input_batching_dims = [0], scatter_indices_batching_dims = [0],
        scatter_dims_to_operand_dims = [1], index_vector_dim = 2>}> ({
    ^bb0(%old: tensor<f32>, %new: tensor<f32>):
      stablehlo.return %new : tensor<f32>
  }) : (tensor<4x8xf32>, tensor<?x3x1xi32>, tensor<?x3xf32>) -> tensor<4x8xf32>
  // CHECK: %[[SD1:.+]] = shape_cast %[[DYN_DEST]] : tensor<?x8xf32> -> tensor<4x8xf32>
  // CHECK: %[[SU1R:.+]] = reshape %[[STAT_UPD]] : tensor<4x3xf32> -> tensor<4x3x1xf32>
  // CHECK: %[[S1:.+]] = scatter %[[SD1]][%[[STAT_IDX]]], %[[SU1R]] dims = [1] batch_dims = 1 : tensor<4x8xf32>, tensor<4x3x1xsi32>, tensor<4x3x1xf32> -> tensor<4x8xf32>
  // CHECK: %[[S1C:.+]] = shape_cast %[[S1]] : tensor<4x8xf32> -> tensor<?x8xf32>
  %2 = "stablehlo.scatter"(%dyn_dest, %stat_idx, %stat_upd) <{
      indices_are_sorted = false, unique_indices = false,
      scatter_dimension_numbers = #stablehlo.scatter<
        inserted_window_dims = [1],
        input_batching_dims = [0], scatter_indices_batching_dims = [0],
        scatter_dims_to_operand_dims = [1], index_vector_dim = 2>}> ({
    ^bb0(%old: tensor<f32>, %new: tensor<f32>):
      stablehlo.return %new : tensor<f32>
  }) : (tensor<?x8xf32>, tensor<4x3x1xi32>, tensor<4x3xf32>) -> tensor<?x8xf32>
  // CHECK: results %[[GC]], %[[S0]], %[[S1C]]
  return %0, %1, %2 : tensor<?x3xf32>, tensor<4x8xf32>, tensor<?x8xf32>
}

// -----

// Widened i1 and unsigned shape constants zero-extend rather than sign-extend.
// CHECK-LABEL: nv_tensor_ir.graph @unsigned_and_bool_shape_constants
func.func @unsigned_and_bool_shape_constants() -> (tensor<?xi32>, tensor<?x?xi32>) {
  // CHECK: %[[C1:.+]] = arith.constant 1 : index
  // CHECK: %[[I0:.+]] = iota dimension = 0 dynamic_dims(%[[C1]]) : tensor<?xsi32>
  // CHECK: %[[C200:.+]] = arith.constant 200 : index
  // CHECK: %[[C3:.+]] = arith.constant 3 : index
  // CHECK: %[[I1:.+]] = iota dimension = 0 dynamic_dims(%[[C200]], %[[C3]]) : tensor<?x?xsi32>
  // CHECK: results %[[I0]], %[[I1]]
  %b = stablehlo.constant dense<[true]> : tensor<1xi1>
  %s0 = stablehlo.convert %b : (tensor<1xi1>) -> tensor<1xi32>
  %0 = stablehlo.dynamic_iota %s0, dim = 0 : (tensor<1xi32>) -> tensor<?xi32>
  %u = stablehlo.constant dense<[200, 3]> : tensor<2xui8>
  %s1 = stablehlo.convert %u : (tensor<2xui8>) -> tensor<2xi32>
  %1 = stablehlo.dynamic_iota %s1, dim = 0 : (tensor<2xi32>) -> tensor<?x?xi32>
  return %0, %1 : tensor<?xi32>, tensor<?x?xi32>
}

// -----

// Narrow nv_tensor_ir.from_index is not bypassed when tracing shape extents,
// preserving truncation (e.g. 257 -> ui8 -> 1).
// CHECK-LABEL: nv_tensor_ir.graph @narrow_from_index_shape_preserves_truncation
func.func @narrow_from_index_shape_preserves_truncation() -> tensor<?xi32> {
  // CHECK: %[[C257:.+]] = arith.constant 257 : index
  // CHECK: %[[FI:.+]] = from_index %[[C257]] : tensor<1xui8>
  // CHECK: %[[EXT:.+]] = to_index %[[FI]] : tensor<1xui8>
  // CHECK: %[[RES:.+]] = iota dimension = 0 dynamic_dims(%[[EXT]]) : tensor<?xsi32>
  // CHECK: results %[[RES]] : tensor<?xsi32>
  %c257 = arith.constant 257 : index
  %fi = nv_tensor_ir.from_index %c257 : tensor<1xui8>
  %0 = stablehlo.dynamic_iota %fi, dim = 0 : (tensor<1xui8>) -> tensor<?xi32>
  return %0 : tensor<?xi32>
}
