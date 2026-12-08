// RUN: tensor_ir-opt -materialize-default-strides -tir-bufferize \
// RUN:   -tir-normalize -tile-analyzer -split-input-file %s | FileCheck %s
// RUN: tensor_ir-opt %s -split-input-file \
// RUN:   --pass-pipeline='builtin.module(nv_tensor_ir.graph(materialize-default-strides),tir-bufferize,func.func(tir-normalize,tile-analyzer,tile-selection,tir-form-grid))' \
// RUN:   | FileCheck %s --check-prefix=GRID

// GRID-LABEL: func.func @no_common_ancestor
// GRID: scf.forall
// GRID: scf.if
// GRID: nv_tensor_ir.store
// GRID: scf.if
// GRID: nv_tensor_ir.store
// GRID-NOT: scf.forall
// CHECK-LABEL: func.func @no_common_ancestor_dispatch
// CHECK: compute(
// CHECK: = abs
// CHECK: compute(
// CHECK: = neg
nv_tensor_ir.graph @no_common_ancestor(
    %x: tensor<8xf32>, %y: tensor<8xf32>
    ) -> (tensor<8xf32>, tensor<8xf32>) {
  %a = abs %x : tensor<8xf32>
  %b = neg %y : tensor<8xf32>
  results %a, %b : tensor<8xf32>, tensor<8xf32>
}

// -----

// Results that share only the extent of an input, read through `dim`, read no
// common elements and are independent computations.
// GRID-LABEL: func.func @shared_extent_only
// GRID: scf.forall
// GRID: scf.if
// GRID: nv_tensor_ir.store
// GRID: scf.if
// GRID: nv_tensor_ir.store
// GRID-NOT: scf.forall
// CHECK-LABEL: func.func @shared_extent_only_dispatch
// CHECK: compute({{.*}}) -> tensor<?xf32>
// CHECK: = abs
// CHECK: compute({{.*}}) -> tensor<?xf32>
// CHECK: = iota
nv_tensor_ir.graph @shared_extent_only(%x: tensor<?xf32>)
    -> (tensor<?xf32>, tensor<?xf32>) {
  %a = abs %x : tensor<?xf32>
  %n = dim %x dimension = 0 : tensor<?xf32>
  %i = iota dimension = 0 dynamic_dims(%n) : tensor<?xf32>
  results %a, %i : tensor<?xf32>, tensor<?xf32>
}

// -----

// Results that read a common input share one computation, whatever part of
// the input each reads.
// GRID-LABEL: func.func @disjoint_partial_domains
// GRID: scf.forall
// GRID-NOT: scf.if
// GRID: nv_tensor_ir.store
// GRID: nv_tensor_ir.store
// GRID-NOT: scf.forall
// CHECK-LABEL: func.func @disjoint_partial_domains_dispatch
// CHECK: memref.reinterpret_cast %{{.+}} to offset: [0], sizes: [4], strides: [1]
// CHECK: memref.reinterpret_cast %{{.+}} to offset: [4], sizes: [4], strides: [1]
// CHECK: compute({{.*}}) -> (tensor<4xf32>, tensor<4xf32>)
// CHECK-NOT: compute(
nv_tensor_ir.graph @disjoint_partial_domains(
    %x: tensor<8xf32>
    ) -> (tensor<4xf32>, tensor<4xf32>) {
  %left = slice %x starts = [0] limits = [4] strides = [1]
      : tensor<8xf32> -> tensor<4xf32>
  %right = slice %x starts = [4] limits = [8] strides = [1]
      : tensor<8xf32> -> tensor<4xf32>
  results %left, %right : tensor<4xf32>, tensor<4xf32>
}

// -----

// A result that reads the other result in two orientations shares its
// computation, which stays in the coordinates of the input.
// GRID-LABEL: func.func @shared_value_distinct_coordinates
// GRID: scf.forall
// GRID-NOT: scf.if
// GRID: nv_tensor_ir.store
// GRID: nv_tensor_ir.store
// GRID-NOT: scf.forall
// CHECK-LABEL: func.func @shared_value_distinct_coordinates_dispatch
// CHECK: %[[X:.+]] = bufferization.to_tensor
// CHECK: compute(%[[X]]) {{.*}} -> (tensor<8x8xf32>, tensor<8x8xf32>)
// CHECK-NEXT: ^bb0(%[[ARG:.+]]: tensor<8x8xf32>):
// CHECK: %[[T:.+]] = transpose %[[ARG]] permutation = [1, 0]
// CHECK: %[[SUM:.+]] = add %[[ARG]], %[[T]]
// CHECK: yield %[[SUM]], %[[ARG]]
// CHECK-NOT: compute(
nv_tensor_ir.graph @shared_value_distinct_coordinates(%x: tensor<8x8xf32>) -> (tensor<8x8xf32>, tensor<8x8xf32>) {
  %t = transpose %x permutation = [1, 0] : tensor<8x8xf32> -> tensor<8x8xf32>
  %sum = add %x, %t : tensor<8x8xf32>
  results %sum, %x : tensor<8x8xf32>, tensor<8x8xf32>
}

// -----

// A result that reads the other result through a transpose and a reduction
// shares its computation.
// GRID-LABEL: func.func @shared_value_through_reduction
// GRID: scf.forall
// GRID-NOT: scf.if
// GRID: nv_tensor_ir.store
// GRID: nv_tensor_ir.store
// GRID-NOT: scf.forall
// CHECK-LABEL: func.func @shared_value_through_reduction_dispatch
// CHECK: compute({{.*}}) -> (tensor<8x8xf32>, tensor<8x8xf32>)
// CHECK: = reduce
// CHECK: = broadcast
// CHECK: = add
// CHECK: = transpose
// CHECK: yield
// CHECK-NOT: compute(
nv_tensor_ir.graph @shared_value_through_reduction(%x: tensor<8x8xf32>) -> (tensor<8x8xf32>, tensor<8x8xf32>) {
  %t = transpose %x permutation = [1, 0] : tensor<8x8xf32> -> tensor<8x8xf32>
  %r = reduce(%t) <dimensions = [1], reduction_mode = <add>> : tensor<8x8xf32> -> tensor<8x1xf32>
  %b = broadcast %r : tensor<8x1xf32> -> tensor<8x8xf32>
  %sum = add %b, %t : tensor<8x8xf32>
  results %sum, %x : tensor<8x8xf32>, tensor<8x8xf32>
}

// -----
// GRID-LABEL: func.func @multi_output_disjoint
// GRID: scf.forall
// GRID: scf.if
// GRID: nv_tensor_ir.store
// GRID: scf.if
// GRID: nv_tensor_ir.store
// GRID-NOT: scf.forall
// CHECK-LABEL: func.func @multi_output_disjoint_dispatch
// CHECK: compute({{.*}}) -> tensor<8xf32>
// CHECK: = abs
// CHECK: compute({{.*}}) -> tensor<8xf32>
// CHECK: = abs
nv_tensor_ir.graph @multi_output_disjoint(%a: tensor<8xf32>, %b: tensor<8xf32>)
    -> (tensor<8xf32>, tensor<8xf32>) {
  %x = abs %a : tensor<8xf32>
  %y = abs %b : tensor<8xf32>
  results %x, %y : tensor<8xf32>, tensor<8xf32>
}

// -----
// GRID-LABEL: func.func @independent_dynamic_extents
// GRID: scf.forall
// GRID: scf.if
// GRID: nv_tensor_ir.store
// GRID: scf.if
// GRID: nv_tensor_ir.store
// GRID-NOT: scf.forall
// CHECK-LABEL: func.func @independent_dynamic_extents_dispatch
// CHECK: compute({{.*}}) -> tensor<?xf32>
// CHECK: = abs
// CHECK: compute({{.*}}) -> tensor<?xf32>
// CHECK: = neg
nv_tensor_ir.graph @independent_dynamic_extents(%a: tensor<?xf32>, %b: tensor<?xf32>)
    -> (tensor<?xf32>, tensor<?xf32>) {
  %x = abs %a : tensor<?xf32>
  %y = neg %b : tensor<?xf32>
  results %x, %y : tensor<?xf32>, tensor<?xf32>
}

// -----
// Two loads of one buffer feed different result groups. The load standing for
// the buffer outlives the group that leaves it unused.
// GRID-LABEL: func.func @shared_buffer_loads
// GRID: scf.forall
// GRID: scf.if
// GRID: nv_tensor_ir.store
// GRID: scf.if
// GRID: nv_tensor_ir.store
// GRID-NOT: scf.forall
// CHECK-LABEL: func.func @shared_buffer_loads
// CHECK: %[[LOAD:.+]] = bufferization.to_tensor %arg0 restrict
// CHECK: compute({{.*}}) -> tensor<4xf32>
// CHECK: compute(%[[LOAD]]) {{.*}} -> tensor<8xf32>
// CHECK: = abs
// CHECK-NOT: bufferization.to_tensor %arg0
func.func @shared_buffer_loads(
    %arg0: memref<8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<alignment = 4>},
    %arg1: memref<4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<alignment = 4>},
    %arg2: memref<8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<alignment = 4>})
    attributes {nv_tensor_ir.bufferized_program} {
  %0 = bufferization.to_tensor %arg0 restrict : memref<8xf32> to tensor<8xf32>
  %1 = bufferization.to_tensor %arg0 restrict : memref<8xf32> to tensor<8xf32>
  %2 = nv_tensor_ir.slice %0 starts = [0] limits = [4] strides = [1]
      : tensor<8xf32> -> tensor<4xf32>
  %3 = nv_tensor_ir.abs %1 : tensor<8xf32>
  bufferization.materialize_in_destination %2 in restrict writable %arg1
      : (tensor<4xf32>, memref<4xf32>) -> ()
  bufferization.materialize_in_destination %3 in restrict writable %arg2
      : (tensor<8xf32>, memref<8xf32>) -> ()
  return
}
