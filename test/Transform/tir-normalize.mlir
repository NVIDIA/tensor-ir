// RUN: tensor_ir-opt %s -tir-bufferize -tir-normalize -split-input-file | \
// RUN:   FileCheck %s
// RUN: tensor_ir-opt %s -tir-bufferize -tir-normalize -tir-normalize \
// RUN:   -split-input-file | FileCheck %s
// RUN: tensor_ir-opt %s -tir-bufferize -tir-normalize -canonicalize \
// RUN:   -control-flow-sink -cse -tile-analyzer -tile-selection \
// RUN:   -split-input-file -o /dev/null
// The last case reports the last statistic. The pinned LLVM of the OSS build
// does not collect statistics.
// RUN: %if !tensor-ir-oss %{ tensor_ir-opt %s -tir-bufferize -tir-normalize \
// RUN:   -split-input-file -mlir-pass-statistics -o /dev/null 2>&1 | \
// RUN:   grep num-layout-sources | tail -n 1 | FileCheck %s --check-prefix=STATS %}

// The transformation is idempotent: programs that already contain a normalized
// computation are preserved, ensuring repeated pass invocations produce
// identical results. Generic cleanups keep each isolated computation intact for
// tile analysis.

//===----------------------------------------------------------------------===//
// Interior computation migrates into `compute`, while boundary view transforms
// become strided views of the program arguments, one `memref.reinterpret_cast`
// each: each input loads through a `bufferization.to_tensor` of a view, and each
// result stores into a view.
//===----------------------------------------------------------------------===//

// Input transpositions become transposed views of the input buffers and the
// result reshape becomes a two-dimensional view of the output buffer, leaving
// an interior comprised solely of elementwise arithmetic.
// CHECK-LABEL: func.func @pointwise_views_dispatch
// CHECK-SAME:  (%[[A:[^:]+]]: memref<4x16xf32>{{[^,]*}}, %[[B:[^:]+]]: memref<4x16xf32>{{[^,]*}}, %[[OUT:[^:]+]]: memref<64xf32>
// CHECK:       %[[TA:.+]] = memref.reinterpret_cast %[[A]] to offset: [0], sizes: [16, 4], strides: [1, 16]
// CHECK:       %[[LA:.+]] = bufferization.to_tensor %[[TA]] : {{.+}} to tensor<16x4xf32>
// CHECK:       %[[TB:.+]] = memref.reinterpret_cast %[[B]] to offset: [0], sizes: [16, 4], strides: [1, 16]
// CHECK:       %[[LB:.+]] = bufferization.to_tensor %[[TB]] : {{.+}} to tensor<16x4xf32>
// CHECK:       %[[DST:.+]] = memref.reinterpret_cast %[[OUT]] to offset: [0], sizes: [16, 4], strides: [4, 1] : memref<64xf32> to memref<16x4xf32, strided<[4, 1]>>
// CHECK:       %[[R:.+]] = nv_tensor_ir.compute(%[[LA]], %[[LB]]) : (tensor<16x4xf32>, tensor<16x4xf32>) -> tensor<16x4xf32>
// CHECK-NEXT:  ^bb0(%[[LHS:.+]]: tensor<16x4xf32>, %[[RHS:.+]]: tensor<16x4xf32>):
// CHECK-NEXT:    %[[ADD:.+]] = add %[[LHS]], %[[RHS]] : tensor<16x4xf32>
// CHECK-NEXT:    yield %[[ADD]]
// CHECK-NEXT:  }
// CHECK:       bufferization.materialize_in_destination %[[R]] in restrict writable %[[DST]]
nv_tensor_ir.graph @pointwise_views(%a: tensor<4x16xf32>, %b: tensor<4x16xf32>) -> tensor<64xf32> {
    %sum = add %a, %b : tensor<4x16xf32>
    %t = transpose %sum permutation = [1, 0] : tensor<4x16xf32> -> tensor<16x4xf32>
    %out = reshape %t : tensor<16x4xf32> -> tensor<64xf32>
    results %out : tensor<64xf32>
}

// -----

// Row-major operations coalesce into a single contiguous extent, executing over a
// rank-one iteration space.
// CHECK-LABEL: func.func @coalesce_to_rank_one_dispatch
// CHECK-SAME:  (%[[A:[^:]+]]: memref<8x16xf32>{{[^,]*}}, %[[OUT:[^:]+]]: memref<8x16xf32>
// CHECK:       %[[V:.+]] = memref.reinterpret_cast %[[A]] to offset: [0], sizes: [128], strides: [1] : memref<8x16xf32> to memref<128xf32, strided<[1]>>
// CHECK:       %[[IN:.+]] = bufferization.to_tensor %[[V]] : memref<128xf32, strided<[1]>> to tensor<128xf32>
// CHECK:       %[[DST:.+]] = memref.reinterpret_cast %[[OUT]] to offset: [0], sizes: [128], strides: [1] : memref<8x16xf32> to memref<128xf32, strided<[1]>>
// CHECK:       %[[R:.+]] = nv_tensor_ir.compute(%[[IN]]) : (tensor<128xf32>) -> tensor<128xf32>
// CHECK-NEXT:  ^bb0(%[[ARG:.+]]: tensor<128xf32>):
// CHECK-NEXT:    %[[E:.+]] = exp %[[ARG]] : tensor<128xf32>
// CHECK-NEXT:    yield %[[E]]
// CHECK:       bufferization.materialize_in_destination %[[R]] in restrict writable %[[DST]]
nv_tensor_ir.graph @coalesce_to_rank_one(%a: tensor<8x16xf32>) -> tensor<8x16xf32> {
    %out = exp %a : tensor<8x16xf32>
    results %out : tensor<8x16xf32>
}

// -----

// Slices operate as boundary metadata, folding into the offset and strides of
// the input view and leaving the computation slice-free.
// CHECK-LABEL: func.func @slice_is_metadata_dispatch
// CHECK-SAME:  (%[[A:[^:]+]]: memref<16x16xf32>
// CHECK:       %[[V:.+]] = memref.reinterpret_cast %[[A]] to offset: [32], sizes: [64], strides: [2] : memref<16x16xf32> to memref<64xf32, strided<[2], offset: 32>>
// CHECK:       %[[IN:.+]] = bufferization.to_tensor %[[V]]
// CHECK:       compute(%[[IN]])
// CHECK-NEXT:  ^bb0(%[[ARG:.+]]: tensor<64xf32>):
// CHECK-NOT:     slice
// CHECK:         abs %[[ARG]]
// CHECK:       }
nv_tensor_ir.graph @slice_is_metadata(%a: tensor<16x16xf32>) -> tensor<8x8xf32> {
    %s = slice %a starts = [2, 0] limits = [10, 16] strides = [1, 2] : tensor<16x16xf32> -> tensor<8x8xf32>
    %out = abs %s : tensor<8x8xf32>
    results %out : tensor<8x8xf32>
}

// -----

// A slice of a reduction result slices the reduced source, so the computation
// reads only the selected rows. The reshape splits the parallel loop, and the
// slice selects rows 5 and 7 through its parts.
// CHECK-LABEL: func.func @slice_of_reduction_dispatch
// CHECK-SAME:  (%[[A:[^:]+]]: memref<8x16xf32>
// CHECK:       %[[V:.+]] = memref.reinterpret_cast %[[A]] to offset: [80], sizes: [2, 16], strides: [32, 1]
// CHECK:       %[[IN:.+]] = bufferization.to_tensor %[[V]]
// CHECK:       compute(%[[IN]])
// CHECK-NOT:     slice
// CHECK:         reduce(%{{.+}}) <dimensions = [1], reduction_mode = <add>> : tensor<2x16xf32> -> tensor<2xf32>
nv_tensor_ir.graph @slice_of_reduction(%a: tensor<8x16xf32>) -> tensor<1x2xf32> {
    %r = reduce(%a)<dimensions = [1], reduction_mode = <add>> : tensor<8x16xf32> -> tensor<8xf32>
    %s = reshape %r : tensor<8xf32> -> tensor<2x4xf32>
    %out = slice %s starts = [1, 1] limits = [2, 4] strides = [1, 2] : tensor<2x4xf32> -> tensor<1x2xf32>
    results %out : tensor<1x2xf32>
}

// -----

// A slice of a broadcast loop of dynamic extent gives that loop the extent of
// the window, so the computation broadcasts the reduction to a static shape.
// CHECK-LABEL: func.func @slice_of_dynamic_broadcast_dispatch
// CHECK-SAME:  (%[[A:[^:]+]]: memref<8x16xf32>
// CHECK:       %[[IN:.+]] = bufferization.to_tensor %[[A]]
// CHECK:       compute(%[[IN]]) : (tensor<8x16xf32>) -> tensor<4x8xf32>
// CHECK-NEXT:  ^bb0(%[[ARG:.+]]: tensor<8x16xf32>):
// CHECK-NEXT:    %[[R:.+]] = reduce(%[[ARG]]) <dimensions = [1], reduction_mode = <add>> : tensor<8x16xf32> -> tensor<8xf32>
// CHECK-NEXT:    %[[E:.+]] = reshape %[[R]] : tensor<8xf32> -> tensor<1x8xf32>
// CHECK-NEXT:    %[[B:.+]] = broadcast %[[E]] : tensor<1x8xf32> -> tensor<4x8xf32>
// CHECK-NEXT:    yield %[[B]]
nv_tensor_ir.graph @slice_of_dynamic_broadcast(%a: tensor<8x16xf32>, %rows: index) -> tensor<4x8xf32> {
    %r = reduce(%a)<dimensions = [1], reduction_mode = <add>> : tensor<8x16xf32> -> tensor<8xf32>
    %e = reshape %r : tensor<8xf32> -> tensor<1x8xf32>
    %b = broadcast %e dynamic_dims(%rows) : tensor<1x8xf32> -> tensor<?x8xf32>
    %out = slice %b starts = [0, 0] limits = [4, 8] strides = [1, 1] : tensor<?x8xf32> -> tensor<4x8xf32>
    results %out : tensor<4x8xf32>
}

// -----

// Argument broadcasting acts as boundary metadata: the input buffer keeps its
// unit extent, and the computation broadcasts the loaded operand explicitly.
// CHECK-LABEL: func.func @broadcast_is_metadata_dispatch
// CHECK-SAME:  (%[[A:[^:]+]]: memref<1x16xf32, strided<[16, 1]>>{{[^,]*}}, %[[B:[^:]+]]: memref<8x16xf32
// CHECK:       %[[LA:.+]] = bufferization.to_tensor %[[A]] {{.+}} to tensor<1x16xf32>
// CHECK:       %[[LB:.+]] = bufferization.to_tensor %[[B]] {{.+}} to tensor<8x16xf32>
// CHECK:       compute(%[[LA]], %[[LB]]) : (tensor<1x16xf32>, tensor<8x16xf32>) -> tensor<8x16xf32>
// CHECK-NEXT:  ^bb0(%[[ARG_A:.+]]: tensor<1x16xf32>, %[[ARG_B:.+]]: tensor<8x16xf32>):
// CHECK-NEXT:    %[[BC:.+]] = broadcast %[[ARG_A]] : tensor<1x16xf32> -> tensor<8x16xf32>
// CHECK-NEXT:    add %[[BC]], %[[ARG_B]]
// CHECK:       }
nv_tensor_ir.graph @broadcast_is_metadata(%a: tensor<1x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>},
                                          %b: tensor<8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>})
    -> (tensor<8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>}) {
    %bc = broadcast %a : tensor<1x16xf32> -> tensor<8x16xf32>
    %out = add %bc, %b : tensor<8x16xf32>
    results %out : tensor<8x16xf32>
}

// -----

// Passthrough graphs still instantiate a computation, providing a uniform
// structural contract for downstream passes.
// CHECK-LABEL: func.func @passthrough_dispatch
// CHECK-SAME:  (%[[A:[^:]+]]: memref<8x16xf32>{{[^,]*}}, %[[OUT:[^:]+]]: memref<8x16xf32>
// CHECK:       %[[V:.+]] = memref.reinterpret_cast %[[A]] to offset: [0], sizes: [128], strides: [1]
// CHECK:       %[[IN:.+]] = bufferization.to_tensor %[[V]]
// CHECK:       %[[DST:.+]] = memref.reinterpret_cast %[[OUT]] to offset: [0], sizes: [128], strides: [1]
// CHECK:       %[[R:.+]] = nv_tensor_ir.compute(%[[IN]]) : (tensor<128xf32>) -> tensor<128xf32>
// CHECK-NEXT:  ^bb0(%[[ARG:.+]]: tensor<128xf32>):
// CHECK-NEXT:    yield %[[ARG]]
// CHECK:       bufferization.materialize_in_destination %[[R]] in restrict writable %[[DST]]
nv_tensor_ir.graph @passthrough(%a: tensor<8x16xf32>) -> tensor<8x16xf32> {
    results %a : tensor<8x16xf32>
}

// -----

// Transposed views share one input and express their permutation inside the
// computation.
// CHECK-LABEL: func.func @reconvergent_dispatch
// CHECK-SAME:  (%[[A:[^:]+]]: memref<8x8xf32, strided<[1, 8]>>
// CHECK:       %[[IN:.+]] = bufferization.to_tensor %[[A]]
// CHECK-NOT:   memref.reinterpret_cast
// CHECK:       compute(%[[IN]])
// CHECK-NEXT:  ^bb0(%[[ARG:.+]]: tensor<8x8xf32>):
// CHECK:         %[[T:.+]] = transpose %[[ARG]] permutation = [1, 0]
// CHECK:         add %[[ARG]], %[[T]]
nv_tensor_ir.graph @reconvergent(%a: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8]>})
    -> (tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 8]>}) {
    %t = transpose %a permutation = [1, 0] : tensor<8x8xf32> -> tensor<8x8xf32>
    %out = add %a, %t : tensor<8x8xf32>
    results %out : tensor<8x8xf32>
}

// -----

// Producer ops without tensor inputs are reconstructed over the iteration space
// directly inside the computation. The splat and the constant have one layout
// source, and each operand of the product materializes its own operation.
// CHECK-LABEL: func.func @producers_dispatch
// CHECK-SAME:  (%[[A:[^:]+]]: memref<4x16xf32>{{[^,]*}}, %[[V:[^:]+]]: f32
// CHECK:       %[[VA:.+]] = memref.reinterpret_cast %[[A]] to offset: [0], sizes: [64], strides: [1]
// CHECK:       %[[IN:.+]] = bufferization.to_tensor %[[VA]]
// CHECK:       compute(%[[V]], %[[IN]]) : (f32, tensor<64xf32>) -> tensor<64xf32>
// CHECK-NEXT:  ^bb0(%[[ARG_V:.+]]: f32, %[[ARG_IN:.+]]: tensor<64xf32>):
// CHECK-DAG:     %[[SP:.+]] = splat %[[ARG_V]] : tensor<64xf32>
// CHECK-DAG:     %[[C:.+]] = constant dense<2.000000e+00> : tensor<64xf32>
// CHECK:         %[[M:.+]] = mul %[[SP]], %[[C]]
// CHECK:         add %[[ARG_IN]], %[[M]]
nv_tensor_ir.graph @producers(%a: tensor<4x16xf32>, %v: f32) -> tensor<4x16xf32> {
    %s = splat %v : tensor<4x16xf32>
    %c = constant dense<2.0> : tensor<4x16xf32>
    %m = mul %s, %c : tensor<4x16xf32>
    %out = add %a, %m : tensor<4x16xf32>
    results %out : tensor<4x16xf32>
}

// -----

// A from_index producer over a non-unit normalized domain materializes a unit
// from_index followed by a broadcast inside the computation.
// CHECK-LABEL: func.func @from_index_producer_dispatch
// CHECK-SAME:  (%[[A:[^:]+]]: memref<4x16xsi32>{{[^,]*}}, %[[IDX:[^:]+]]: index
// CHECK:       %[[VA:.+]] = memref.reinterpret_cast %[[A]] to offset: [0], sizes: [64], strides: [1]
// CHECK:       %[[IN:.+]] = bufferization.to_tensor %[[VA]]
// CHECK:       compute(%[[IDX]], %[[IN]]) : (index, tensor<64xsi32>) -> tensor<64xsi32>
// CHECK-NEXT:  ^bb0(%[[ARG_IDX:.+]]: index, %[[ARG_IN:.+]]: tensor<64xsi32>):
// CHECK:         %[[FI:.+]] = from_index %[[ARG_IDX]] : tensor<1xsi32>
// CHECK:         %[[BC:.+]] = broadcast %[[FI]] : tensor<1xsi32> -> tensor<64xsi32>
// CHECK:         add %[[ARG_IN]], %[[BC]] : tensor<64xsi32>
nv_tensor_ir.graph @from_index_producer(%a: tensor<4x16xsi32>, %idx: index) -> tensor<4x16xsi32> {
    %u = from_index %idx : tensor<1x1xsi32>
    %b = broadcast %u : tensor<1x1xsi32> -> tensor<4x16xsi32>
    %out = add %a, %b : tensor<4x16xsi32>
    results %out : tensor<4x16xsi32>
}

// -----

// Varying axes in an iota prevent total flattening, preserving the varying dimension.
// CHECK-LABEL: func.func @iota_keeps_dimension_dispatch
// CHECK:       compute({{.*}}) -> tensor<4x16xf32>
// CHECK:         %[[I:.+]] = iota dimension = 1 : tensor<4x16xf32>
// CHECK:         add %{{.+}}, %[[I]]
nv_tensor_ir.graph @iota_keeps_dimension(%a: tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>})
    -> (tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>}) {
    %i = iota dimension = 1 : tensor<4x16xf32>
    %out = add %a, %i : tensor<4x16xf32>
    results %out : tensor<4x16xf32>
}

// -----

// Output buffer layouts constrain normalization, preserving distinct dimensions
// when writing to transposed destinations.
// CHECK-LABEL: func.func @output_layout_matters_dispatch
// CHECK-SAME:  %[[OUT:[^:]+]]: memref<16x8xf32, strided<[1, 16]>>
// CHECK:       %[[R:.+]] = nv_tensor_ir.compute({{.*}}) -> tensor<16x8xf32>
// CHECK:       bufferization.materialize_in_destination %[[R]] in restrict writable %[[OUT]]
nv_tensor_ir.graph @output_layout_matters(%a: tensor<16x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>})
    -> (tensor<16x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 16]>}) {
    %out = abs %a : tensor<16x8xf32>
    results %out : tensor<16x8xf32>
}

// -----

// Splitting an iota's varying dimension expands the coordinate into a linear
// combination of split axes. Floating-point coordinates accumulate in unsigned integers to maintain exact scaling.
// CHECK-LABEL: func.func @split_iota_dispatch
// CHECK:       memref.reinterpret_cast %{{.+}} to offset: [0], sizes: [2, 2, 16], strides: [2, 1, 4]
// CHECK:       compute({{.*}}) -> tensor<2x2x16xf32>
// CHECK:         %[[I0:.+]] = iota dimension = 0 : tensor<2x2x16xui32>
// CHECK:         %[[C2:.+]] = constant dense<2> : tensor<2x2x16xui32>
// CHECK:         %[[SCALED:.+]] = mul %[[I0]], %[[C2]]
// CHECK:         %[[I1:.+]] = iota dimension = 1 : tensor<2x2x16xui32>
// CHECK:         %[[SUM:.+]] = add %[[SCALED]], %[[I1]]
// CHECK:         %[[CVT:.+]] = convert %[[SUM]] : tensor<2x2x16xui32> -> tensor<2x2x16xf32>
// CHECK:         add %{{.+}}, %[[CVT]]
nv_tensor_ir.graph @split_iota(%a: tensor<2x2x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2, 4]>})
    -> (tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) {
  %r = reshape %a : tensor<2x2x16xf32> -> tensor<4x16xf32>
  %i = iota dimension = 0 : tensor<4x16xf32>
  %out = add %r, %i : tensor<4x16xf32>
  results %out : tensor<4x16xf32>
}

// -----

// An iota along a unit axis evaluates to constant zero after unit dimension coalescing.
// CHECK-LABEL: func.func @unit_iota_dispatch
// CHECK:       compute({{.*}}) -> tensor<16xf32>
// CHECK:         %[[Z:.+]] = constant dense<0> : tensor<16xui32>
// CHECK:         %[[F:.+]] = convert %[[Z]] : tensor<16xui32> -> tensor<16xf32>
// CHECK:         add %{{.+}}, %[[F]]
nv_tensor_ir.graph @unit_iota(%a: tensor<1x16xf32>) -> tensor<1x16xf32> {
  %i = iota dimension = 0 : tensor<1x16xf32>
  %out = add %a, %i : tensor<1x16xf32>
  results %out : tensor<1x16xf32>
}

// -----

// Slicing an iota updates its linear offset, which must be incorporated into
// generated indices to prevent element displacement.
// CHECK-LABEL: func.func @sliced_iota_dispatch
// CHECK:       compute({{.*}}) -> tensor<4xf32>
// CHECK:         %[[I:.+]] = iota dimension = 0 : tensor<4xui32>
// CHECK:         %[[C2:.+]] = constant dense<2> : tensor<4xui32>
// CHECK:         %[[SUM:.+]] = add %[[I]], %[[C2]]
// CHECK:         %[[F:.+]] = convert %[[SUM]] : tensor<4xui32> -> tensor<4xf32>
// CHECK:         yield %[[F]]
nv_tensor_ir.graph @sliced_iota() -> tensor<4xf32> {
  %i = iota dimension = 0 : tensor<8xf32>
  %out = slice %i starts = [2] limits = [6] strides = [1] : tensor<8xf32> -> tensor<4xf32>
  results %out : tensor<4xf32>
}

// -----

// Scalar setup supplying tensor operations remains outside the computation and
// becomes an explicit input; scalar constants are rematerialized inside.
// CHECK-LABEL: func.func @scalar_setup_dispatch
// CHECK-SAME:  %[[V:[^:]+]]: f32
// CHECK:       %[[C:.+]] = arith.constant 2.000000e+00 : f32
// CHECK:       %[[SCALED:.+]] = arith.mulf %[[V]], %[[C]] : f32
// CHECK:       compute(%[[SCALED]], %{{.+}}) : (f32, tensor<64xf32>) -> tensor<64xf32>
// CHECK-NEXT:  ^bb0(%[[ARG:.+]]: f32, %{{.+}}: tensor<64xf32>):
// CHECK-NEXT:    %[[INNER:.+]] = arith.constant 2.000000e+00 : f32
// CHECK:         splat %[[ARG]] : tensor<64xf32>
// CHECK:         splat %[[INNER]] : tensor<64xf32>
nv_tensor_ir.graph @scalar_setup(%a: tensor<4x16xf32>, %v: f32) -> tensor<4x16xf32> {
  %c = arith.constant 2.0 : f32
  %scaled = arith.mulf %v, %c : f32
  %s = splat %scaled : tensor<4x16xf32>
  %t = splat %c : tensor<4x16xf32>
  %sum = add %a, %s : tensor<4x16xf32>
  %out = mul %sum, %t : tensor<4x16xf32>
  results %out : tensor<4x16xf32>
}

// -----

//===----------------------------------------------------------------------===//
// A concatenation splits its iteration space at the seams between its
// operands. Each piece between seams forms its own computation, which reads one
// operand and writes the sub-view of the result at the seam offset.
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @concat_common_factor_dispatch
// CHECK-SAME:  (%[[A:[^:]+]]: memref<8xf32>{{[^,]*}}, %[[B:[^:]+]]: memref<16xf32>{{[^,]*}}, %[[OUT:[^:]+]]: memref<24xf32>
// CHECK:       %[[LA:.+]] = bufferization.to_tensor %[[A]] restrict
// CHECK:       %[[LB:.+]] = bufferization.to_tensor %[[B]] restrict
// CHECK:       %[[DA:.+]] = memref.reinterpret_cast %[[OUT]] to offset: [0], sizes: [8], strides: [1]
// CHECK:       %[[RA:.+]] = nv_tensor_ir.compute(%[[LA]]) : (tensor<8xf32>) -> tensor<8xf32>
// CHECK:       bufferization.materialize_in_destination %[[RA]] in writable %[[DA]]
// CHECK:       %[[DB:.+]] = memref.reinterpret_cast %[[OUT]] to offset: [8], sizes: [16], strides: [1]
// CHECK:       %[[RB:.+]] = nv_tensor_ir.compute(%[[LB]]) : (tensor<16xf32>) -> tensor<16xf32>
// CHECK:       bufferization.materialize_in_destination %[[RB]] in writable %[[DB]]
nv_tensor_ir.graph @concat_common_factor(%a: tensor<8xf32>, %b: tensor<16xf32>) -> tensor<24xf32> {
  %out = concatenate %a, %b dimension = 0 : (tensor<8xf32>, tensor<16xf32>) -> tensor<24xf32>
  results %out : tensor<24xf32>
}

// -----

// The dimensions after the concatenated one merge with it in each piece.
// CHECK-LABEL: func.func @concat_middle_dim_dispatch
// CHECK-SAME:  (%[[A:[^:]+]]: memref<8x4x16xf32>{{[^,]*}}, %[[B:[^:]+]]: memref<8x12x16xf32>{{[^,]*}}, %[[OUT:[^:]+]]: memref<8x16x16xf32>
// CHECK:       memref.reinterpret_cast %[[A]] to offset: [0], sizes: [8, 64], strides: [64, 1]
// CHECK:       memref.reinterpret_cast %[[OUT]] to offset: [0], sizes: [8, 64], strides: [256, 1]
// CHECK:       compute({{.*}}) : (tensor<8x64xf32>) -> tensor<8x64xf32>
// CHECK:       memref.reinterpret_cast %[[B]] to offset: [0], sizes: [8, 192], strides: [192, 1]
// CHECK:       memref.reinterpret_cast %[[OUT]] to offset: [64], sizes: [8, 192], strides: [256, 1]
// CHECK:       compute({{.*}}) : (tensor<8x192xf32>) -> tensor<8x192xf32>
nv_tensor_ir.graph @concat_middle_dim(%a: tensor<8x4x16xf32>, %b: tensor<8x12x16xf32>) -> tensor<8x16x16xf32> {
  %out = concatenate %a, %b dimension = 1 : (tensor<8x4x16xf32>, tensor<8x12x16xf32>) -> tensor<8x16x16xf32>
  results %out : tensor<8x16x16xf32>
}

// -----

// Slicing across a concatenation drops the segments outside the window, so the
// first input enters no computation.
// CHECK-LABEL: func.func @concat_sliced_part_dispatch
// CHECK-SAME:  (%[[A:[^:]+]]: memref<8x4xf32>{{[^,]*}}, %[[B:[^:]+]]: memref<8x4xf32>
// CHECK-NOT:   %[[A]]
// CHECK:       %[[VB:.+]] = memref.reinterpret_cast %[[B]] to offset: [0], sizes: [32], strides: [1]
// CHECK:       %[[LB:.+]] = bufferization.to_tensor %[[VB]]
// CHECK:       compute(%[[LB]]) : (tensor<32xf32>) -> tensor<32xf32>
// CHECK-NOT:   compute
nv_tensor_ir.graph @concat_sliced_part(%a: tensor<8x4xf32>, %b: tensor<8x4xf32>) -> tensor<8x4xf32> {
  %c = concatenate %a, %b dimension = 1 : (tensor<8x4xf32>, tensor<8x4xf32>) -> tensor<8x8xf32>
  %out = slice %c starts = [0, 4] limits = [8, 8] strides = [1, 1] : tensor<8x8xf32> -> tensor<8x4xf32>
  results %out : tensor<8x4xf32>
}

// -----

// A window that ends before the input of dynamic extent reads the static input
// alone.
// CHECK-LABEL: func.func @concat_sliced_before_dynamic_part_dispatch
// CHECK-SAME:  (%[[A:[^:]+]]: memref<8x4xf32>{{[^,]*}}, %[[B:[^:]+]]: memref<8x?xf32>
// CHECK-NOT:   %[[B]]
// CHECK:       %[[VA:.+]] = memref.reinterpret_cast %[[A]] to offset: [1], sizes: [8, 2], strides: [4, 1]
// CHECK:       %[[LA:.+]] = bufferization.to_tensor %[[VA]]
// CHECK:       compute(%[[LA]]) : (tensor<8x2xf32>) -> tensor<8x2xf32>
// CHECK-NOT:   compute
nv_tensor_ir.graph @concat_sliced_before_dynamic_part(%a: tensor<8x4xf32>, %b: tensor<8x?xf32>) -> tensor<8x2xf32> {
  %c = concatenate %a, %b dimension = 1 : (tensor<8x4xf32>, tensor<8x?xf32>) -> tensor<8x?xf32>
  %out = slice %c starts = [0, 1] limits = [8, 3] strides = [1, 1] : tensor<8x?xf32> -> tensor<8x2xf32>
  results %out : tensor<8x2xf32>
}

// -----

// A column sliced from a concatenation along a trailing unit axis selects the
// second input. Concatenated with another input along the leading axis, it
// forms the second piece.
// CHECK-LABEL: func.func @concat_sliced_column_dispatch
// CHECK-SAME:  (%[[X:[^:]+]]: memref<5x1xf32>{{[^,]*}}, %[[A:[^:]+]]: memref<3x1xf32>{{[^,]*}}, %[[B:[^:]+]]: memref<3x1xf32>{{[^,]*}}, %[[OUT:[^:]+]]: memref<8x1xf32>
// CHECK-NOT:   %[[A]]
// CHECK:       memref.reinterpret_cast %[[X]] to offset: [0], sizes: [5], strides: [1]
// CHECK:       memref.reinterpret_cast %[[OUT]] to offset: [0], sizes: [5], strides: [1]
// CHECK:       compute({{.*}}) : (tensor<5xf32>) -> tensor<5xf32>
// CHECK:       memref.reinterpret_cast %[[B]] to offset: [0], sizes: [3], strides: [1]
// CHECK:       memref.reinterpret_cast %[[OUT]] to offset: [5], sizes: [3], strides: [1]
// CHECK:       compute({{.*}}) : (tensor<3xf32>) -> tensor<3xf32>
nv_tensor_ir.graph @concat_sliced_column(%x: tensor<5x1xf32>, %a: tensor<3x1xf32>, %b: tensor<3x1xf32>) -> tensor<8x1xf32> {
  %c = concatenate %a, %b dimension = 1 : (tensor<3x1xf32>, tensor<3x1xf32>) -> tensor<3x2xf32>
  %s = slice %c starts = [0, 1] limits = [3, 2] strides = [1, 1] : tensor<3x2xf32> -> tensor<3x1xf32>
  %out = concatenate %x, %s dimension = 0 : (tensor<5x1xf32>, tensor<3x1xf32>) -> tensor<8x1xf32>
  results %out : tensor<8x1xf32>
}

// -----

// Pointwise operations consuming a concatenation run in each piece.
// CHECK-LABEL: func.func @concat_then_pointwise_dispatch
// CHECK:       compute({{.*}}) : (tensor<8xf32>) -> tensor<8xf32>
// CHECK:         exp %{{.*}} : tensor<8xf32>
// CHECK:       compute({{.*}}) : (tensor<16xf32>) -> tensor<16xf32>
// CHECK:         exp %{{.*}} : tensor<16xf32>
nv_tensor_ir.graph @concat_then_pointwise(%a: tensor<8xf32>, %b: tensor<16xf32>) -> tensor<24xf32> {
  %c = concatenate %a, %b dimension = 0 : (tensor<8xf32>, tensor<16xf32>) -> tensor<24xf32>
  %out = exp %c : tensor<24xf32>
  results %out : tensor<24xf32>
}

// -----

// A seam at a runtime position splits the input that no concatenation splits
// into views of runtime offsets and extents.
// CHECK-LABEL: func.func @concat_dynamic_seam_dispatch
// CHECK-SAME:  (%[[A:[^:]+]]: memref<?x16xf32>{{[^,]*}}, %[[B:[^:]+]]: memref<?x16xf32>{{[^,]*}}, %[[C:[^:]+]]: memref<?x16xf32>{{[^,]*}}, %[[OUT:[^:]+]]: memref<?x16xf32>
// CHECK:       memref.reinterpret_cast %[[A]] to offset: [0], sizes: [%{{.+}}], strides: [1]
// CHECK:       memref.reinterpret_cast %[[C]] to offset: [0], sizes: [%{{.+}}], strides: [1]
// CHECK:       memref.reinterpret_cast %[[OUT]] to offset: [0], sizes: [%{{.+}}], strides: [1]
// CHECK:       compute({{.*}}) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
// CHECK:       memref.reinterpret_cast %[[B]] to offset: [0], sizes: [%{{.+}}], strides: [1]
// CHECK:       memref.reinterpret_cast %[[C]] to offset: [%{{.+}}], sizes: [%{{.+}}], strides: [1]
// CHECK:       memref.reinterpret_cast %[[OUT]] to offset: [%{{.+}}], sizes: [%{{.+}}], strides: [1]
// CHECK:       compute({{.*}}) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
nv_tensor_ir.graph @concat_dynamic_seam(%a: tensor<?x16xf32>, %b: tensor<?x16xf32>, %c: tensor<?x16xf32>) -> tensor<?x16xf32> {
  %cat = concatenate %a, %b dimension = 0 : (tensor<?x16xf32>, tensor<?x16xf32>) -> tensor<?x16xf32>
  %out = add %cat, %c : tensor<?x16xf32>
  results %out : tensor<?x16xf32>
}

// -----

// A reduction along the concatenated dimension splits into one reduction per
// segment and combines their results.
// CHECK-LABEL: func.func @concat_reduce_add_dispatch
// CHECK:       compute
// CHECK-NEXT:  ^bb0(%[[X:.+]]: tensor<8x4xf32>, %[[Y:.+]]: tensor<8x12xf32>):
// CHECK-NEXT:    %[[RX:.+]] = reduce(%[[X]]) <dimensions = [1], reduction_mode = <add>>
// CHECK-NEXT:    %[[RY:.+]] = reduce(%[[Y]]) <dimensions = [1], reduction_mode = <add>>
// CHECK-NEXT:    %[[SUM:.+]] = add %[[RX]], %[[RY]] : tensor<8xf32>
// CHECK-NEXT:    yield %[[SUM]]
nv_tensor_ir.graph @concat_reduce_add(%x: tensor<8x4xf32>, %y: tensor<8x12xf32>) -> tensor<8x1xf32> {
  %j = concatenate %x, %y dimension = 1 : (tensor<8x4xf32>, tensor<8x12xf32>) -> tensor<8x16xf32>
  %s = reduce(%j)<dimensions = [1], reduction_mode = <add>> : tensor<8x16xf32> -> tensor<8x1xf32>
  results %s : tensor<8x1xf32>
}

// -----

// A contraction along the concatenated dimension accumulates each segment into
// the previous one.
// CHECK-LABEL: func.func @concat_matmul_k_dispatch
// CHECK:       compute
// CHECK-NEXT:  ^bb0(%[[A0:.+]]: tensor<8x16xf32>, %[[B0:.+]]: tensor<16x4xf32>, %[[A1:.+]]: tensor<8x16xf32>, %[[B1:.+]]: tensor<16x4xf32>):
// CHECK-NEXT:    %[[P:.+]] = contraction(%[[A0]], %[[B0]]) maps
// CHECK-NEXT:    %[[R:.+]] = contraction(%[[A1]], %[[B1]]) accum(%[[P]] : tensor<8x4xf32>) maps
// CHECK-NEXT:    yield %[[R]]
nv_tensor_ir.graph @concat_matmul_k(%a0: tensor<8x16xf32>, %a1: tensor<8x16xf32>, %b: tensor<32x4xf32>) -> tensor<8x4xf32> {
  %a = concatenate %a0, %a1 dimension = 1 : (tensor<8x16xf32>, tensor<8x16xf32>) -> tensor<8x32xf32>
  %c = matmul(%a, %b) : (tensor<8x32xf32>, tensor<32x4xf32>) -> tensor<8x4xf32>
  results %c : tensor<8x4xf32>
}

// -----

// A result projected along the concatenated dimension cannot share the pieces
// of the concatenation, so each result forms computations of its own.
// CHECK-LABEL: func.func @concat_and_projected_reduce_dispatch
// CHECK-COUNT-2: compute({{.*}}) : (tensor<8x4xf32>) -> tensor<8x4xf32>
// CHECK:       compute
// CHECK:         %[[N0:.+]] = reduce(%{{.+}}) <dimensions = [1], reduction_mode = <max>>
// CHECK:         %[[N1:.+]] = reduce(%{{.+}}) <dimensions = [1], reduction_mode = <max>>
// CHECK:         max %[[N0]], %[[N1]]
nv_tensor_ir.graph @concat_and_projected_reduce(%x: tensor<8x4xf32>, %y: tensor<8x4xf32>) -> (tensor<8x8xf32>, tensor<8x1xf32>) {
  %joined = concatenate %x, %y dimension = 1 : (tensor<8x4xf32>, tensor<8x4xf32>) -> tensor<8x8xf32>
  %reduced = reduce(%joined)<dimensions = [1], reduction_mode = <max>> : tensor<8x8xf32> -> tensor<8x1xf32>
  results %joined, %reduced : tensor<8x8xf32>, tensor<8x1xf32>
}

// -----

// Seams of dynamic extent place each piece at the sum of the extents before
// it.
// CHECK-LABEL: func.func @concat_dynamic_dispatch
// CHECK-SAME:  (%[[A:[^:]+]]: memref<?x4xf32>{{[^,]*}}, %[[B:[^:]+]]: memref<?x4xf32>{{[^,]*}}, %[[C:[^:]+]]: memref<?x4xf32>{{[^,]*}}, %[[OUT:[^:]+]]: memref<?x4xf32>
// CHECK:       memref.reinterpret_cast %[[OUT]] to offset: [0], sizes: [%{{.+}}], strides: [1]
// CHECK:       compute
// CHECK:       %[[DA:.+]] = memref.dim %[[A]]
// CHECK:       %[[OA:.+]] = arith.muli %[[DA]]
// CHECK:       memref.reinterpret_cast %[[OUT]] to offset: [%[[OA]]], sizes: [%{{.+}}], strides: [1]
// CHECK:       compute
// CHECK:       %[[DA2:.+]] = memref.dim %[[A]]
// CHECK:       %[[DB2:.+]] = memref.dim %[[B]]
// CHECK:       %[[OC:.+]] = arith.addi
// CHECK:       memref.reinterpret_cast %[[OUT]] to offset: [%[[OC]]], sizes: [%{{.+}}], strides: [1]
// CHECK:       compute
nv_tensor_ir.graph @concat_dynamic(%a: tensor<?x4xf32>, %b: tensor<?x4xf32>, %c: tensor<?x4xf32>) -> tensor<?x4xf32> {
  %out = concatenate %a, %b, %c dimension = 0 : (tensor<?x4xf32>, tensor<?x4xf32>, tensor<?x4xf32>) -> tensor<?x4xf32>
  %e = exp %out : tensor<?x4xf32>
  results %e : tensor<?x4xf32>
}

// -----

//===----------------------------------------------------------------------===//
// An accumulator adds to the result of a contraction elementwise. It is read in
// the order of the loops the contraction produces.
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @matmul_accumulator_dispatch
// CHECK-SAME:  (%[[A:[^:]+]]: memref<4x16xf32>{{[^,]*}}, %[[B:[^:]+]]: memref<16x8xf32>{{[^,]*}}, %[[C:[^:]+]]: memref<4x8xf32>
// CHECK:       %[[LC:.+]] = bufferization.to_tensor %[[C]] restrict
// CHECK:       compute({{.*}}%[[LC]])
// CHECK-NEXT:  ^bb0(%[[ARG_A:.+]]: tensor<4x16xf32>, %[[ARG_B:.+]]: tensor<16x8xf32>, %[[ARG_C:.+]]: tensor<4x8xf32>):
// CHECK-NEXT:    %[[R:.+]] = contraction(%[[ARG_A]], %[[ARG_B]]) accum(%[[ARG_C]] : tensor<4x8xf32>)
// CHECK-NEXT:    yield %[[R]]
nv_tensor_ir.graph @matmul_accumulator(%a: tensor<4x16xf32>, %b: tensor<16x8xf32>,
                                       %c: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %out = matmul(%a, %b) accum(%c : tensor<4x8xf32>) : (tensor<4x16xf32>, tensor<16x8xf32>) -> tensor<4x8xf32>
  results %out : tensor<4x8xf32>
}

// -----

// The transposes of the accumulator fold into its view.
// CHECK-LABEL: func.func @contraction_transposed_accumulator_dispatch
// CHECK-SAME:  (%{{[^:]+}}: memref<4x8xf32>{{[^,]*}}, %{{[^:]+}}: memref<8x16xf32>{{[^,]*}}, %[[ACC:[^:]+]]: memref<16x4xf32>
// CHECK:       %[[VACC:.+]] = memref.reinterpret_cast %[[ACC]] to offset: [0], sizes: [4, 16], strides: [1, 4]
// CHECK:       %[[LACC:.+]] = bufferization.to_tensor %[[VACC]]
// CHECK:       compute({{.*}}%[[LACC]])
// CHECK-NEXT:  ^bb0(%[[ARG_A:.+]]: tensor<4x8xf32>, %[[ARG_B:.+]]: tensor<8x16xf32>, %[[ARG_ACC:.+]]: tensor<4x16xf32>):
// CHECK-NEXT:    %[[R:.+]] = contraction(%[[ARG_A]], %[[ARG_B]]) accum(%[[ARG_ACC]] : tensor<4x16xf32>)
// CHECK-NEXT:    %[[T:.+]] = transpose %[[R]] permutation = [1, 0]
// CHECK-NEXT:    yield %[[T]]
nv_tensor_ir.graph @contraction_transposed_accumulator(
    %a: tensor<4x8xf32>, %b: tensor<8x16xf32>, %acc: tensor<16x4xf32>) -> tensor<16x4xf32> {
  %t = transpose %acc permutation = [1, 0] : tensor<16x4xf32> -> tensor<4x16xf32>
  %c = contraction(%a, %b) accum(%t : tensor<4x16xf32>) maps (m, n, k) -> (m, k), (k, n), (m, n) : (tensor<4x8xf32>, tensor<8x16xf32>) -> tensor<4x16xf32>
  %out = transpose %c permutation = [1, 0] : tensor<4x16xf32> -> tensor<16x4xf32>
  results %out : tensor<16x4xf32>
}

// -----

//===----------------------------------------------------------------------===//
// Dynamic dimensions preserve symbolic identity throughout normalization. Runtime extents equate when IR operations or nv_tensor_ir.assume_shape establish their equality.
//===----------------------------------------------------------------------===//

// Row-major buffers remain contiguous despite dynamic leading extents, allowing
// both buffer views to coalesce to a rank-one iteration space whose extent is
// the product of the dynamic and static sizes.
// CHECK-LABEL: func.func @coalesce_across_dynamic_dispatch
// CHECK-SAME:  (%[[A:[^:]+]]: memref<?x8x16xf32>{{[^,]*}}, %[[OUT:[^:]+]]: memref<?x8x16xf32>
// CHECK:       %[[V:.+]] = memref.reinterpret_cast %[[A]] to offset: [0], sizes: [%{{.+}}], strides: [1] : memref<?x8x16xf32> to memref<?xf32, strided<[1]>>
// CHECK:       %[[IN:.+]] = bufferization.to_tensor %[[V]] : memref<?xf32, strided<[1]>> to tensor<?xf32>
// CHECK:       %[[DST:.+]] = memref.reinterpret_cast %[[OUT]] to offset: [0], sizes: [%{{.+}}], strides: [1] : memref<?x8x16xf32> to memref<?xf32, strided<[1]>>
// CHECK:       %[[R:.+]] = nv_tensor_ir.compute(%[[IN]]) : (tensor<?xf32>) -> tensor<?xf32>
// CHECK-NEXT:  ^bb0(%[[ARG:.+]]: tensor<?xf32>):
// CHECK:         abs %[[ARG]] : tensor<?xf32>
// CHECK:       bufferization.materialize_in_destination %[[R]] in restrict writable %[[DST]]
nv_tensor_ir.graph @coalesce_across_dynamic(%a: tensor<?x8x16xf32>) -> tensor<?x8x16xf32> {
    %out = abs %a : tensor<?x8x16xf32>
    results %out : tensor<?x8x16xf32>
}

// -----

// Pointwise operations require matching operand shapes, relating dynamic extents
// directly without manual annotations, so both operands coalesce into one
// rank-one iteration space.
// CHECK-LABEL: func.func @pointwise_relates_extents_dispatch
// CHECK-SAME:  (%[[A:[^:]+]]: memref<?x16xf32>{{[^,]*}}, %[[B:[^:]+]]: memref<?x16xf32>
// CHECK:       %[[VA:.+]] = memref.reinterpret_cast %[[A]] to offset: [0], sizes: [%{{.+}}], strides: [1] : memref<?x16xf32> to memref<?xf32, strided<[1]>>
// CHECK:       %[[LA:.+]] = bufferization.to_tensor %[[VA]]
// CHECK:       %[[VB:.+]] = memref.reinterpret_cast %[[B]] to offset: [0], sizes: [%{{.+}}], strides: [1] : memref<?x16xf32> to memref<?xf32, strided<[1]>>
// CHECK:       %[[LB:.+]] = bufferization.to_tensor %[[VB]]
// CHECK:       compute(%[[LA]], %[[LB]]) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
// CHECK-NEXT:  ^bb0(%[[ARG_A:.+]]: tensor<?xf32>, %[[ARG_B:.+]]: tensor<?xf32>):
// CHECK:         add %[[ARG_A]], %[[ARG_B]] : tensor<?xf32>
nv_tensor_ir.graph @pointwise_relates_extents(%a: tensor<?x16xf32>, %b: tensor<?x16xf32>)
    -> tensor<?x16xf32> {
  %out = add %a, %b : tensor<?x16xf32>
  results %out : tensor<?x16xf32>
}

// -----

// The shape assumption equates the 1D input extent to four times the outer dimension of the 2D input, establishing the reshape as sound re-indexing.
// CHECK-LABEL: func.func @declared_relation_dispatch
// CHECK-SAME:  (%[[A:[^:]+]]: memref<?xf32>{{[^,]*}}, %[[B:[^:]+]]: memref<?x4xf32>{{[^,]*}}, %[[OUT:[^:]+]]: memref<?x4xf32>
// CHECK:       %[[LA:.+]] = bufferization.to_tensor %[[A]] restrict
// CHECK:       %[[LB:.+]] = bufferization.to_tensor %[[B]] restrict
// CHECK-DAG:   %[[D:.+]] = nv_tensor_ir.dim %[[LB]] dimension = 0
// CHECK-DAG:   %[[C4:.+]] = arith.constant 4 : index
// CHECK:       %[[N:.+]] = arith.muli %[[D]], %[[C4]]
// CHECK:       nv_tensor_ir.assume_shape %[[LA]], [%[[N]]] : tensor<?xf32>
// CHECK:       %[[VB:.+]] = memref.reinterpret_cast %[[B]] to offset: [0], sizes: [%{{.+}}], strides: [1] : memref<?x4xf32> to memref<?xf32, strided<[1]>>
// CHECK:       %[[FLAT_B:.+]] = bufferization.to_tensor %[[VB]]
// CHECK:       %[[DST:.+]] = memref.reinterpret_cast %[[OUT]] to offset: [0], sizes: [%{{.+}}], strides: [1] : memref<?x4xf32> to memref<?xf32, strided<[1]>>
// CHECK:       %[[R:.+]] = nv_tensor_ir.compute(%[[LA]], %[[FLAT_B]]) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
// CHECK-NEXT:  ^bb0(%[[ARG_A:.+]]: tensor<?xf32>, %[[ARG_B:.+]]: tensor<?xf32>):
// CHECK-NEXT:    %[[SUM:.+]] = add %[[ARG_A]], %[[ARG_B]] : tensor<?xf32>
// CHECK-NEXT:    yield %[[SUM]] : tensor<?xf32>
// CHECK:       bufferization.materialize_in_destination %[[R]] in restrict writable %[[DST]]
nv_tensor_ir.graph @declared_relation(%a: tensor<?xf32>, %b: tensor<?x4xf32>) -> tensor<?x4xf32> {
  %rows = dim %b dimension = 0 : tensor<?x4xf32>
  %four = arith.constant 4 : index
  %elements = arith.muli %rows, %four : index
  assume_shape %a, [%elements] : tensor<?xf32>
  %r = reshape %a : tensor<?xf32> -> tensor<?x4xf32>
  %out = add %r, %b : tensor<?x4xf32>
  results %out : tensor<?x4xf32>
}

// -----

// Unknown dynamic strides prevent coalescing along the scaled axis, preserving both dimensions.
// CHECK-LABEL: func.func @runtime_stride_dispatch
// CHECK:       compute({{.*}}) -> tensor<8x16xf32>
nv_tensor_ir.graph @runtime_stride(%a: tensor<8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, 1]>})
    -> (tensor<8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, 1]>}) {
  %out = abs %a : tensor<8x16xf32>
  results %out : tensor<8x16xf32>
}

// -----

// Dynamic extents for `dynamic_dims` can be computed via index expressions:
// value-bounds analysis traces through arithmetic to bind expressions back to
// input dimensions, enabling splats to share the iteration space.
// CHECK-LABEL: func.func @value_bounds_extent_dispatch
// CHECK-SAME:  (%[[A:[^:]+]]: memref<?x16xf32>{{[^,]*}}, %[[V:[^:]+]]: f32, %[[OUT:[^:]+]]: memref<?x16xf32>
// CHECK:       %[[D:.+]] = memref.dim %[[A]], %{{.+}} : memref<?x16xf32>
// CHECK:       %[[N:.+]] = arith.muli %[[D]], %{{.+}}
// CHECK:       %[[DST:.+]] = memref.reinterpret_cast %[[OUT]] to offset: [0], sizes: [%{{.+}}], strides: [1] : memref<?x16xf32> to memref<?xf32, strided<[1]>>
// CHECK:       %[[R:.+]] = nv_tensor_ir.compute(%[[V]], %[[N]]) : (f32, index) -> tensor<?xf32>
// CHECK-NEXT:  ^bb0(%[[ARG_V:.+]]: f32, %[[ARG_N:.+]]: index):
// CHECK:         splat %[[ARG_V]] dynamic_dims(%[[ARG_N]]) : tensor<?xf32>
// CHECK:       bufferization.materialize_in_destination %[[R]] in restrict writable %[[DST]]
nv_tensor_ir.graph @value_bounds_extent(%a: tensor<?x16xf32>, %v: f32) -> tensor<?x16xf32> {
  %d = dim %a dimension = 0 : tensor<?x16xf32>
  %zero = arith.constant 0 : index
  %n = arith.addi %d, %zero : index
  %out = splat %v dynamic_dims(%n) : tensor<?x16xf32>
  results %out : tensor<?x16xf32>
}

// -----

// CHECK-LABEL: func.func @descriptor_extent_coefficients_dispatch
// CHECK: compute({{.*}}) -> tensor<?x1073741824x4xf32>
// CHECK: abs %{{.+}} : tensor<?x1073741824x4xf32>
nv_tensor_ir.graph @descriptor_extent_coefficients(%a: tensor<?x1073741824x4xf32>)
    -> tensor<?x1073741824x4xf32> {
  %out = abs %a : tensor<?x1073741824x4xf32>
  results %out : tensor<?x1073741824x4xf32>
}

// -----

//===----------------------------------------------------------------------===//
// When multiple graph outputs share a single iteration space, the computation
// yields one value per output, and each value is stored into a view of its
// output buffer.
//===----------------------------------------------------------------------===//

// Both outputs occupy the same contiguous domain, so the computation spans
// their common shape.
// CHECK-LABEL: func.func @two_results_dispatch
// CHECK-SAME:  (%[[A:[^:]+]]: memref<8x16xf32>{{[^,]*}}, %[[B:[^:]+]]: memref<8x16xf32>{{[^,]*}}, %[[O0:[^:]+]]: memref<8x16xf32>{{[^,]*}}, %[[O1:[^:]+]]: memref<8x16xf32>
// CHECK:       %[[VA:.+]] = memref.reinterpret_cast %[[A]] to offset: [0], sizes: [128], strides: [1]
// CHECK:       %[[LA:.+]] = bufferization.to_tensor %[[VA]]
// CHECK:       %[[VB:.+]] = memref.reinterpret_cast %[[B]] to offset: [0], sizes: [128], strides: [1]
// CHECK:       %[[LB:.+]] = bufferization.to_tensor %[[VB]]
// CHECK:       %[[D0:.+]] = memref.reinterpret_cast %[[O0]] to offset: [0], sizes: [128], strides: [1]
// CHECK:       %[[D1:.+]] = memref.reinterpret_cast %[[O1]] to offset: [0], sizes: [128], strides: [1]
// CHECK:       %[[R:.+]]:2 = nv_tensor_ir.compute(%[[LA]], %[[LB]]) : (tensor<128xf32>, tensor<128xf32>) -> (tensor<128xf32>, tensor<128xf32>)
// CHECK-NEXT:  ^bb0(%[[ARG_A:.+]]: tensor<128xf32>, %[[ARG_B:.+]]: tensor<128xf32>):
// CHECK:         %[[S:.+]] = add %[[ARG_A]], %[[ARG_B]]
// CHECK:         %[[M:.+]] = mul %[[S]], %[[ARG_B]]
// CHECK:         yield %[[S]], %[[M]]
// CHECK:       bufferization.materialize_in_destination %[[R]]#0 in restrict writable %[[D0]]
// CHECK:       bufferization.materialize_in_destination %[[R]]#1 in restrict writable %[[D1]]
nv_tensor_ir.graph @two_results(%a: tensor<8x16xf32>, %b: tensor<8x16xf32>)
    -> (tensor<8x16xf32>, tensor<8x16xf32>) {
  %sum = add %a, %b : tensor<8x16xf32>
  %product = mul %sum, %b : tensor<8x16xf32>
  results %sum, %product : tensor<8x16xf32>, tensor<8x16xf32>
}

// -----

// CHECK-LABEL: func.func @dynamic_product_dispatch
// CHECK-SAME: (%[[A:[^:]+]]: memref<?x?xf32>{{[^,]*}}, %[[OUT:[^:]+]]: memref<?x?xf32>
// CHECK: memref.reinterpret_cast %[[A]] to offset: [0], sizes: [%{{.*}}], strides: [1] : memref<?x?xf32> to memref<?xf32, strided<[1]>>
// CHECK: %[[DST:.*]] = memref.reinterpret_cast %[[OUT]] to offset: [0], sizes: [%{{.*}}], strides: [1] : memref<?x?xf32> to memref<?xf32, strided<[1]>>
// CHECK: compute({{.*}}) -> tensor<?xf32>
// CHECK-NEXT: ^bb0(
// CHECK-NEXT: %[[ABS:.*]] = abs {{.*}} : tensor<?xf32>
// CHECK-NEXT: yield %[[ABS]]
// CHECK: materialize_in_destination {{.*}} %[[DST]] :
nv_tensor_ir.graph @dynamic_product(%a: tensor<?x?xf32>) -> tensor<?x?xf32> {
  %out = abs %a : tensor<?x?xf32>
  results %out : tensor<?x?xf32>
}

// -----

// Only the contiguous inner band coalesces across the layout gap.
// CHECK-LABEL: func.func @partial_contiguity_dispatch
// CHECK: memref.reinterpret_cast %{{.*}} to offset: [0], sizes: [%{{.*}}, 32], strides: [100, 1] : memref<?x4x8xf32, strided<[100, 8, 1]>> to memref<?x32xf32, strided<[100, 1]>>
// CHECK: compute({{.*}}) -> tensor<?x32xf32>
// CHECK-NEXT: ^bb0(
// CHECK-NEXT: %[[A:.*]] = abs {{.*}} : tensor<?x32xf32>
// CHECK-NEXT: yield %[[A]]
nv_tensor_ir.graph @partial_contiguity(%a: tensor<?x4x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [100, 8, 1]>})
    -> tensor<?x4x8xf32> {
  %out = abs %a : tensor<?x4x8xf32>
  results %out : tensor<?x4x8xf32>
}

// -----

// CHECK-LABEL: func.func @dynamic_reshape_chain_dispatch
// CHECK-SAME: %[[OUT:[^:]+]]: memref<?x4x2xf32>
// CHECK: %[[DST:.*]] = memref.reinterpret_cast %[[OUT]] to offset: [0], sizes: [%{{.*}}], strides: [1] : memref<?x4x2xf32> to memref<?xf32, strided<[1]>>
// CHECK: %[[R:.*]] = nv_tensor_ir.compute({{.*}}) -> tensor<?xf32>
// CHECK-NEXT: ^bb0(
// CHECK-NEXT: %[[S:.*]] = add {{.*}} : tensor<?xf32>
// CHECK-NEXT: %[[A:.*]] = abs %[[S]] : tensor<?xf32>
// CHECK-NEXT: yield %[[A]]
// CHECK: materialize_in_destination %[[R]] in restrict writable %[[DST]]
nv_tensor_ir.graph @dynamic_reshape_chain(%a: tensor<?x8xf32>, %b: tensor<?x8xf32>)
    -> tensor<?x4x2xf32> {
  %n = dim %a dimension = 0 : tensor<?x8xf32>
  %x = add %a, %b : tensor<?x8xf32>
  %r = reshape %x dynamic_dims(%n) : tensor<?x8xf32> -> tensor<?x4x2xf32>
  %out = abs %r : tensor<?x4x2xf32>
  results %out : tensor<?x4x2xf32>
}

// -----

// The pointwise operand shape constrains the preceding reshape and proves its input volume.
// CHECK-LABEL: func.func @pointwise_proves_reshape_dispatch
// CHECK-SAME: (%[[A:[^:]+]]: memref<?xf32>{{[^,]*}}, %[[B:[^:]+]]: memref<?x4xf32>{{[^,]*}}, %[[OUT:[^:]+]]: memref<?x4xf32>
// CHECK: %[[LA:.*]] = bufferization.to_tensor %[[A]] restrict : memref<?xf32> to tensor<?xf32>
// CHECK: %[[VB:.*]] = memref.reinterpret_cast %[[B]] to offset: [0], sizes: [%{{.*}}], strides: [1] : memref<?x4xf32> to memref<?xf32, strided<[1]>>
// CHECK: %[[FLAT_B:.*]] = bufferization.to_tensor %[[VB]] : memref<?xf32, strided<[1]>> to tensor<?xf32>
// CHECK: %[[DST:.*]] = memref.reinterpret_cast %[[OUT]] to offset: [0], sizes: [%{{.*}}], strides: [1] : memref<?x4xf32> to memref<?xf32, strided<[1]>>
// CHECK: %[[COMPUTE:.*]] = nv_tensor_ir.compute(%[[LA]], %[[FLAT_B]]) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
// CHECK-NEXT: ^bb0(%[[ARG_A:.*]]: tensor<?xf32>, %[[ARG_B:.*]]: tensor<?xf32>):
// CHECK-NEXT: %[[SUM:.*]] = add %[[ARG_A]], %[[ARG_B]] : tensor<?xf32>
// CHECK-NEXT: yield %[[SUM]] : tensor<?xf32>
// CHECK: bufferization.materialize_in_destination %[[COMPUTE]] in restrict writable %[[DST]] : (tensor<?xf32>, memref<?xf32, strided<[1]>>)
nv_tensor_ir.graph @pointwise_proves_reshape(%a: tensor<?xf32>, %b: tensor<?x4xf32>) -> tensor<?x4xf32> {
  %reshaped = reshape %a : tensor<?xf32> -> tensor<?x4xf32>
  %out = add %reshaped, %b : tensor<?x4xf32>
  results %out : tensor<?x4xf32>
}

// -----

// Reuse the producer when its consumers differ by a high-rank permutation.
// CHECK-LABEL: func.func @shared_high_rank_permutation_dispatch
// CHECK: %[[VALUE:.*]] = abs
// CHECK-NOT: abs
// CHECK: %[[PERMUTED:.*]] = transpose %[[VALUE]] permutation = [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]
// CHECK-NOT: abs
// CHECK: add %[[VALUE]], %[[PERMUTED]]
nv_tensor_ir.graph @shared_high_rank_permutation(%input: tensor<2x2x2x2x2x2x2x2x2x2xf32>)
    -> tensor<2x2x2x2x2x2x2x2x2x2xf32> {
  %value = abs %input : tensor<2x2x2x2x2x2x2x2x2x2xf32>
  %permuted = transpose %value permutation = [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]
      : tensor<2x2x2x2x2x2x2x2x2x2xf32> -> tensor<2x2x2x2x2x2x2x2x2x2xf32>
  %result = add %value, %permuted : tensor<2x2x2x2x2x2x2x2x2x2xf32>
  results %result : tensor<2x2x2x2x2x2x2x2x2x2xf32>
}

// -----

// Each sum adds a value to itself, so the layout of %v31 reaches the input
// along 2^32 paths. Its transposed reuse compares each shared layout once.
// CHECK-LABEL: func.func @shared_sums_permutation_dispatch
// CHECK: ^bb0(%[[ARG:.*]]: tensor<8x8xf32>):
// CHECK-NEXT: = add %[[ARG]], %[[ARG]]
// CHECK-COUNT-30: = add %
// CHECK-NEXT: %[[V31:.+]] = add %[[V30:[^,]+]], %[[V30]] :
// CHECK-NEXT: %[[PERMUTED:.+]] = transpose %[[V31]] permutation = [1, 0]
// CHECK-NEXT: %[[OUT:.+]] = add %[[V31]], %[[PERMUTED]] :
// CHECK-NEXT: yield %[[OUT]]
nv_tensor_ir.graph @shared_sums_permutation(%x: tensor<8x8xf32>) -> tensor<8x8xf32> {
  %v0 = add %x, %x : tensor<8x8xf32>
  %v1 = add %v0, %v0 : tensor<8x8xf32>
  %v2 = add %v1, %v1 : tensor<8x8xf32>
  %v3 = add %v2, %v2 : tensor<8x8xf32>
  %v4 = add %v3, %v3 : tensor<8x8xf32>
  %v5 = add %v4, %v4 : tensor<8x8xf32>
  %v6 = add %v5, %v5 : tensor<8x8xf32>
  %v7 = add %v6, %v6 : tensor<8x8xf32>
  %v8 = add %v7, %v7 : tensor<8x8xf32>
  %v9 = add %v8, %v8 : tensor<8x8xf32>
  %v10 = add %v9, %v9 : tensor<8x8xf32>
  %v11 = add %v10, %v10 : tensor<8x8xf32>
  %v12 = add %v11, %v11 : tensor<8x8xf32>
  %v13 = add %v12, %v12 : tensor<8x8xf32>
  %v14 = add %v13, %v13 : tensor<8x8xf32>
  %v15 = add %v14, %v14 : tensor<8x8xf32>
  %v16 = add %v15, %v15 : tensor<8x8xf32>
  %v17 = add %v16, %v16 : tensor<8x8xf32>
  %v18 = add %v17, %v17 : tensor<8x8xf32>
  %v19 = add %v18, %v18 : tensor<8x8xf32>
  %v20 = add %v19, %v19 : tensor<8x8xf32>
  %v21 = add %v20, %v20 : tensor<8x8xf32>
  %v22 = add %v21, %v21 : tensor<8x8xf32>
  %v23 = add %v22, %v22 : tensor<8x8xf32>
  %v24 = add %v23, %v23 : tensor<8x8xf32>
  %v25 = add %v24, %v24 : tensor<8x8xf32>
  %v26 = add %v25, %v25 : tensor<8x8xf32>
  %v27 = add %v26, %v26 : tensor<8x8xf32>
  %v28 = add %v27, %v27 : tensor<8x8xf32>
  %v29 = add %v28, %v28 : tensor<8x8xf32>
  %v30 = add %v29, %v29 : tensor<8x8xf32>
  %v31 = add %v30, %v30 : tensor<8x8xf32>
  %t = transpose %v31 permutation = [1, 0] : tensor<8x8xf32> -> tensor<8x8xf32>
  %out = add %v31, %t : tensor<8x8xf32>
  results %out : tensor<8x8xf32>
}

// -----

// Equal-shaped slices with different offsets must compute different elements.
// CHECK-LABEL: func.func @shared_producer_distinct_offsets_dispatch
// CHECK-SAME: (%[[INPUT:[^:]+]]: memref<8x8xf32>
// CHECK: %[[FIRST_FLAT:.*]] = memref.reinterpret_cast %[[INPUT]] to offset: [0], sizes: [32], strides: [1] : memref<8x8xf32> to memref<32xf32, strided<[1]>>
// CHECK: %[[FIRST_IN:.*]] = bufferization.to_tensor %[[FIRST_FLAT]] :
// CHECK: %[[SECOND_FLAT:.*]] = memref.reinterpret_cast %[[INPUT]] to offset: [32], sizes: [32], strides: [1] : memref<8x8xf32> to memref<32xf32, strided<[1], offset: 32>>
// CHECK: %[[SECOND_IN:.*]] = bufferization.to_tensor %[[SECOND_FLAT]] :
// CHECK: compute(%[[FIRST_IN]], %[[SECOND_IN]])
// CHECK-NEXT: ^bb0(%[[ARG_FIRST:.*]]: tensor<32xf32>, %[[ARG_SECOND:.*]]: tensor<32xf32>):
// CHECK: %[[A:.*]] = abs %[[ARG_FIRST]]
// CHECK: %[[B:.*]] = abs %[[ARG_SECOND]]
// CHECK: add %[[A]], %[[B]]
nv_tensor_ir.graph @shared_producer_distinct_offsets(%input: tensor<8x8xf32>)
    -> tensor<4x8xf32> {
  %value = abs %input : tensor<8x8xf32>
  %first = slice %value starts = [0, 0] limits = [4, 8] strides = [1, 1]
      : tensor<8x8xf32> -> tensor<4x8xf32>
  %second = slice %value starts = [4, 0] limits = [8, 8] strides = [1, 1]
      : tensor<8x8xf32> -> tensor<4x8xf32>
  %result = add %first, %second : tensor<4x8xf32>
  results %result : tensor<4x8xf32>
}

// -----

// Reductions over static contracted dimensions support dynamic leading axes;
// uncontracted dimensions coalesce as expected.
// CHECK-LABEL: func.func @dynamic_reduction_dispatch
// CHECK-SAME:  (%[[A:[^:]+]]: memref<?x8x16xf32>{{[^,]*}}, %[[OUT:[^:]+]]: memref<?x8xf32>
// CHECK:       %[[V:.+]] = memref.reinterpret_cast %[[A]] to offset: [0], sizes: [%{{.+}}, 16], strides: [16, 1] : memref<?x8x16xf32> to memref<?x16xf32, strided<[16, 1]>>
// CHECK:       %[[IN:.+]] = bufferization.to_tensor %[[V]]
// CHECK:       %[[DST:.+]] = memref.reinterpret_cast %[[OUT]] to offset: [0], sizes: [%{{.+}}], strides: [1] : memref<?x8xf32> to memref<?xf32, strided<[1]>>
// CHECK:       %[[R:.+]] = nv_tensor_ir.compute(%[[IN]]) : (tensor<?x16xf32>) -> tensor<?xf32>
// CHECK-NEXT:  ^bb0(%[[ARG:.+]]: tensor<?x16xf32>):
// CHECK:         reduce(%[[ARG]]) <dimensions = [1], reduction_mode = <add>>
// CHECK-SAME:      tensor<?x16xf32> -> tensor<?xf32>
// CHECK:       bufferization.materialize_in_destination %[[R]] in restrict writable %[[DST]]
nv_tensor_ir.graph @dynamic_reduction(%a: tensor<?x8x16xf32>) -> tensor<?x8xf32> {
  %out = reduce(%a)<dimensions = [2], reduction_mode = <add>> : tensor<?x8x16xf32> -> tensor<?x8xf32>
  results %out : tensor<?x8xf32>
}

// -----

//===----------------------------------------------------------------------===//
// Normalization converts matrix multiplications and contractions to
// `nv_tensor_ir.contraction`, which explicitly names dimension indices rather
// than relying on fixed positional slots. This preserves split bands across
// operands and results, avoiding flattening into rigid matmul shapes, so split
// bands need no reshape.
//
// Traditional `matmul` operations normalize identically: positional constraints
// represent syntactic limitations rather than fundamental mathematical differences.
//===----------------------------------------------------------------------===//

// When the iteration space matches canonical (M, N) order, no view operations
// are emitted around the contraction: operands load from and the result stores
// into the program arguments directly.
// CHECK-LABEL: func.func @matmul_canonical_dispatch
// CHECK-SAME:  (%[[A:[^:]+]]: memref<4x16xf32, strided<[1, 4]>>{{[^,]*}}, %[[B:[^:]+]]: memref<16x8xf32, strided<[1, 16]>>{{[^,]*}}, %[[OUT:[^:]+]]: memref<4x8xf32, strided<[1, 4]>>
// CHECK-NEXT:  %[[LA:.+]] = bufferization.to_tensor %[[A]] restrict
// CHECK-NEXT:  %[[LB:.+]] = bufferization.to_tensor %[[B]] restrict
// CHECK-NEXT:  %[[R:.+]] = nv_tensor_ir.compute(%[[LA]], %[[LB]]) : (tensor<4x16xf32>, tensor<16x8xf32>) -> tensor<4x8xf32>
// CHECK-NEXT:  ^bb0(%[[ARG_A:.+]]: tensor<4x16xf32>, %[[ARG_B:.+]]: tensor<16x8xf32>):
// CHECK-NEXT:    %[[C:.+]] = contraction(%[[ARG_A]], %[[ARG_B]])
// CHECK-SAME:      maps (d0, d1, d2) -> (d0, d2), (d2, d1), (d0, d1)
// CHECK-NEXT:    yield %[[C]]
// CHECK-NEXT:  }
// CHECK-NEXT:  bufferization.materialize_in_destination %[[R]] in restrict writable %[[OUT]]
nv_tensor_ir.graph @matmul_canonical(
        %in0: tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>},
        %in1: tensor<16x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 16]>})
    -> (tensor<4x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) {
    %matmul = matmul(%in0, %in1) : (tensor<4x16xf32>, tensor<16x8xf32>) -> tensor<4x8xf32>
    results %matmul : tensor<4x8xf32>
}

// -----

// The LHS physical layout dictates split factorizations (4,3,2) for M and
// (7,6,5) for K. The contraction consumes these decomposed axes directly: the
// LHS buffer loads without a view, while the RHS and result views split into
// the bands.
// CHECK-LABEL: func.func @matmul_split_operand_dispatch
// CHECK-SAME:  (%[[A:[^:]+]]: memref<4x3x2x7x6x5xf32, strided<[1, 4, 12, 24, 168, 1008]>>{{[^,]*}}, %[[B:[^:]+]]: memref<210x32xf32, strided<[1, 210]>>{{[^,]*}}, %[[OUT:[^:]+]]: memref<24x32xf32, strided<[1, 24]>>
// CHECK:       %[[LA:.+]] = bufferization.to_tensor %[[A]] restrict : {{.+}} to tensor<4x3x2x7x6x5xf32>
// CHECK:       %[[VB:.+]] = memref.reinterpret_cast %[[B]] to offset: [0], sizes: [7, 6, 5, 32], strides: [30, 5, 1, 210]
// CHECK:       %[[LB:.+]] = bufferization.to_tensor %[[VB]]
// CHECK:       %[[DST:.+]] = memref.reinterpret_cast %[[OUT]] to offset: [0], sizes: [4, 3, 2, 32], strides: [6, 2, 1, 24]
// CHECK:       %[[R:.+]] = nv_tensor_ir.compute(%[[LA]], %[[LB]]) : (tensor<4x3x2x7x6x5xf32>, tensor<7x6x5x32xf32>) -> tensor<4x3x2x32xf32>
// CHECK-NEXT:  ^bb0(%[[ARG_A:.+]]: tensor<4x3x2x7x6x5xf32>, %[[ARG_B:.+]]: tensor<7x6x5x32xf32>):
// CHECK-NEXT:    %[[C:.+]] = contraction(%[[ARG_A]], %[[ARG_B]])
// CHECK-SAME:      maps (d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2, d4, d5, d6), (d4, d5, d6, d3), (d0, d1, d2, d3)
// CHECK-SAME:      (tensor<4x3x2x7x6x5xf32>, tensor<7x6x5x32xf32>) -> tensor<4x3x2x32xf32>
// CHECK-NEXT:    yield %[[C]]
// CHECK:       bufferization.materialize_in_destination %[[R]] in restrict writable %[[DST]]
nv_tensor_ir.graph @matmul_split_operand(
        %in0: tensor<4x3x2x7x6x5xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4, 12, 24, 168, 1008]>},
        %in1: tensor<210x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 210]>}) -> (tensor<24x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 24]>}) {
    %lhs_transpose = transpose %in0 permutation = [3, 4, 5, 0, 1, 2] : tensor<4x3x2x7x6x5xf32> -> tensor<7x6x5x4x3x2xf32>
    %lhs_reshaped = reshape %lhs_transpose : tensor<7x6x5x4x3x2xf32> -> tensor<210x24xf32>
    %lhs_reshape = transpose %lhs_reshaped permutation = [1, 0] : tensor<210x24xf32> -> tensor<24x210xf32>
    %matmul = matmul(%lhs_reshape, %in1) : (tensor<24x210xf32>, tensor<210x32xf32>) -> tensor<24x32xf32>
    results %matmul : tensor<24x32xf32>
}

// -----

// Output layouts that interleave logical bands are strided views of the
// operand and result buffers. The operands load without the invariant
// dimensions; the product moves into result order and takes them as unit
// dimensions, which it broadcasts.
// CHECK-LABEL: func.func @matmul_interleaved_result_dispatch
// CHECK:       %[[VA:.+]] = memref.reinterpret_cast %{{.+}} to offset: [0], sizes: [2, 2, 4, 4, 32], strides: [2, 1, 16, 4, 64]
// CHECK:       %[[LA:.+]] = bufferization.to_tensor %[[VA]]
// CHECK:       %[[VB:.+]] = memref.reinterpret_cast %{{.+}} to offset: [0], sizes: [2, 2, 32, 8, 8], strides: [2, 1, 4, 1024, 128]
// CHECK:       %[[LB:.+]] = bufferization.to_tensor %[[VB]]
// CHECK:       %[[DST:.+]] = memref.reinterpret_cast %{{.+}} to offset: [0], sizes: [2, 10, 4, 2, 10, 8, 4, 10, 8], strides: [1, 2, 40, 20, 160, 6400, 1600, 51200, 512000]
// CHECK:       %[[R:.+]] = nv_tensor_ir.compute(%[[LA]], %[[LB]]) : (tensor<2x2x4x4x32xf32>, tensor<2x2x32x8x8xf32>) -> tensor<2x10x4x2x10x8x4x10x8xf32>
// CHECK-NEXT:  ^bb0(%[[ARG_A:.+]]: tensor<2x2x4x4x32xf32>, %[[ARG_B:.+]]: tensor<2x2x32x8x8xf32>):
// CHECK-NOT:     reshape
// CHECK:         %[[C:.+]] = contraction(%[[ARG_A]], %[[ARG_B]])
// CHECK-SAME:      maps (d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2, d3, d6), (d0, d1, d6, d4, d5), (d0, d1, d2, d3, d4, d5)
// CHECK-SAME:      -> tensor<2x2x4x4x8x8xf32>
// CHECK:         %[[T:.+]] = transpose %[[C]] permutation = [1, 3, 0, 5, 2, 4] : tensor<2x2x4x4x8x8xf32> -> tensor<2x4x2x8x4x8xf32>
// CHECK:         %[[U:.+]] = reshape %[[T]] : tensor<2x4x2x8x4x8xf32> -> tensor<2x1x4x2x1x8x4x1x8xf32>
// CHECK:         %[[BC:.+]] = broadcast %[[U]]
// CHECK:         yield %[[BC]]
// CHECK:       bufferization.materialize_in_destination %[[R]] in restrict writable %[[DST]]
nv_tensor_ir.graph @matmul_interleaved_result(
        %in0: tensor<4x16x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4, 64]>},
        %in1: tensor<4x32x64xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4, 128]>})
    -> (tensor<2x10x8x10x32x10x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 2, 20, 160, 1600, 51200, 512000]>}) {
    %matmul = matmul(%in0, %in1) : (tensor<4x16x32xf32>, tensor<4x32x64xf32>) -> tensor<4x16x64xf32>
    %transposed = transpose %matmul permutation = [2, 1, 0] : tensor<4x16x64xf32> -> tensor<64x16x4xf32>
    %reshaped = reshape %transposed : tensor<64x16x4xf32> -> tensor<8x1x32x1x8x1x2xf32>
    %reshape = transpose %reshaped permutation = [6, 5, 4, 3, 2, 1, 0] : tensor<8x1x32x1x8x1x2xf32> -> tensor<2x1x8x1x32x1x8xf32>
    %broadcast = broadcast %reshape : tensor<2x1x8x1x32x1x8xf32> -> tensor<2x10x8x10x32x10x8xf32>
    results %broadcast : tensor<2x10x8x10x32x10x8xf32>
}

// -----

// Pointwise epilogues following contractions execute adjacent to the contraction
// within the normalized computation.
// CHECK-LABEL: func.func @matmul_with_epilogue_dispatch
// CHECK:       compute({{.*}}) -> tensor<4x8xf32>
// CHECK:         %[[C:.+]] = contraction
// CHECK:         %[[SP:.+]] = splat
// CHECK:         add %[[C]], %[[SP]]
nv_tensor_ir.graph @matmul_with_epilogue(
        %in0: tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>},
        %in1: tensor<16x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 16]>},
        %bias: f32) -> (tensor<4x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) {
    %matmul = matmul(%in0, %in1) : (tensor<4x16xf32>, tensor<16x8xf32>) -> tensor<4x8xf32>
    %splatted = splat %bias : tensor<4x8xf32>
    %out = add %matmul, %splatted : tensor<4x8xf32>
    results %out : tensor<4x8xf32>
}

//===----------------------------------------------------------------------===//
// Canonical contraction inputs
//===----------------------------------------------------------------------===//

// -----

// Contractions already matching canonical form require no structural modification.
// CHECK-LABEL: func.func @contraction_canonical_dispatch
// CHECK-SAME:  (%[[A:[^:]+]]: memref<2x4x8xf32, strided<[32, 8, 1]>>{{[^,]*}}, %[[B:[^:]+]]: memref<2x8x16xf32
// CHECK-NEXT:  %[[LA:.+]] = bufferization.to_tensor %[[A]] restrict
// CHECK-NEXT:  %[[LB:.+]] = bufferization.to_tensor %[[B]] restrict
// CHECK-NEXT:  compute(%[[LA]], %[[LB]]) : (tensor<2x4x8xf32>, tensor<2x8x16xf32>) -> tensor<2x4x16xf32>
// CHECK-NEXT:  ^bb0(%[[ARG_A:.+]]: tensor<2x4x8xf32>, %[[ARG_B:.+]]: tensor<2x8x16xf32>):
// CHECK-NEXT:    contraction(%[[ARG_A]], %[[ARG_B]])
// CHECK-SAME:      maps (d0, d1, d2, d3) -> (d0, d1, d3), (d0, d3, d2), (d0, d1, d2)
nv_tensor_ir.graph @contraction_canonical(
        %a: tensor<2x4x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [32, 8, 1]>},
        %b: tensor<2x8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [128, 16, 1]>})
    -> (tensor<2x4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [64, 16, 1]>}) {
  %c = contraction(%a, %b) maps (d0, d1, d2, d3) -> (d0, d1, d3), (d0, d3, d2), (d0, d1, d2)
      : (tensor<2x4x8xf32>, tensor<2x8x16xf32>) -> tensor<2x4x16xf32>
  results %c : tensor<2x4x16xf32>
}

// -----

// Arbitrarily ordered operand axes become transposed views of the operand
// buffers, allowing the interior contraction to read inputs in canonical band
// sequence.
// CHECK-LABEL: func.func @contraction_interleaved_operands_dispatch
// CHECK-SAME:  (%[[A:[^:]+]]: memref<4x6x8xf32>{{[^,]*}}, %[[B:[^:]+]]: memref<8x16x4xf32>
// CHECK:       %[[VA:.+]] = memref.reinterpret_cast %[[A]] to offset: [0], sizes: [6, 4, 8], strides: [8, 48, 1]
// CHECK:       %[[LA:.+]] = bufferization.to_tensor %[[VA]]
// CHECK:       %[[VB:.+]] = memref.reinterpret_cast %[[B]] to offset: [0], sizes: [4, 8, 16], strides: [1, 64, 4]
// CHECK:       %[[LB:.+]] = bufferization.to_tensor %[[VB]]
// CHECK:       compute(%[[LA]], %[[LB]]) : (tensor<6x4x8xf32>, tensor<4x8x16xf32>) -> tensor<6x16xf32>
// CHECK-NEXT:  ^bb0(%[[ARG_A:.+]]: tensor<6x4x8xf32>, %[[ARG_B:.+]]: tensor<4x8x16xf32>):
// CHECK-NEXT:    contraction(%[[ARG_A]], %[[ARG_B]])
// CHECK-SAME:      maps (d0, d1, d2, d3) -> (d0, d2, d3), (d2, d3, d1), (d0, d1)
// CHECK-SAME:      (tensor<6x4x8xf32>, tensor<4x8x16xf32>) -> tensor<6x16xf32>
nv_tensor_ir.graph @contraction_interleaved_operands(%x: tensor<4x6x8xf32>, %y: tensor<8x16x4xf32>)
    -> tensor<6x16xf32> {
  %d = contraction(%x, %y) maps (d0, d1, d2, d3) -> (d2, d0, d3), (d3, d1, d2), (d0, d1)
      : (tensor<4x6x8xf32>, tensor<8x16x4xf32>) -> tensor<6x16xf32>
  results %d : tensor<6x16xf32>
}

// -----

// Batch loops follow the lhs order: the operands load directly and the
// product is transposed into the result's batch order.
// CHECK-LABEL: func.func @contraction_permuted_batch_dispatch
// CHECK-SAME:  (%[[A:[^:]+]]: memref<3x2x4x8xf32>{{[^,]*}}, %[[B:[^:]+]]: memref<3x2x8x16xf32>
// CHECK-NEXT:  %[[LA:.+]] = bufferization.to_tensor %[[A]] restrict
// CHECK-NEXT:  %[[LB:.+]] = bufferization.to_tensor %[[B]] restrict
// CHECK-NEXT:  compute(%[[LA]], %[[LB]]) : (tensor<3x2x4x8xf32>, tensor<3x2x8x16xf32>) -> tensor<2x3x4x16xf32>
// CHECK-NEXT:  ^bb0(%[[ARG_A:.+]]: tensor<3x2x4x8xf32>, %[[ARG_B:.+]]: tensor<3x2x8x16xf32>):
// CHECK-NEXT:    %[[C:.+]] = contraction(%[[ARG_A]], %[[ARG_B]])
// CHECK-SAME:      maps (d0, d1, d2, d3, d4) -> (d0, d1, d2, d4), (d0, d1, d4, d3), (d0, d1, d2, d3)
// CHECK-SAME:      (tensor<3x2x4x8xf32>, tensor<3x2x8x16xf32>) -> tensor<3x2x4x16xf32>
// CHECK-NEXT:    %[[T:.+]] = transpose %[[C]] permutation = [1, 0, 2, 3] : tensor<3x2x4x16xf32> -> tensor<2x3x4x16xf32>
// CHECK-NEXT:    yield %[[T]]
nv_tensor_ir.graph @contraction_permuted_batch(%a: tensor<3x2x4x8xf32>, %b: tensor<3x2x8x16xf32>)
    -> tensor<2x3x4x16xf32> {
  %c = contraction(%a, %b) maps (b0, b1, m, n, k) -> (b1, b0, m, k), (b1, b0, k, n), (b0, b1, m, n)
      : (tensor<3x2x4x8xf32>, tensor<3x2x8x16xf32>) -> tensor<2x3x4x16xf32>
  results %c : tensor<2x3x4x16xf32>
}

// -----

// Without free loops, the batch loops follow the result order, as the loops of
// a reduction do: the operands are transposed views and the product needs no
// transpose.
// CHECK-LABEL: func.func @contraction_batched_dot_dispatch
// CHECK-SAME:  (%[[A:[^:]+]]: memref<3x2x8xf32>{{[^,]*}}, %[[B:[^:]+]]: memref<3x2x8xf32>{{[^,]*}}, %[[OUT:[^:]+]]: memref<2x3xf32>
// CHECK:       %[[VA:.+]] = memref.reinterpret_cast %[[A]] to offset: [0], sizes: [2, 3, 8], strides: [8, 16, 1]
// CHECK:       %[[LA:.+]] = bufferization.to_tensor %[[VA]]
// CHECK:       %[[VB:.+]] = memref.reinterpret_cast %[[B]] to offset: [0], sizes: [2, 3, 8], strides: [8, 16, 1]
// CHECK:       %[[LB:.+]] = bufferization.to_tensor %[[VB]]
// CHECK:       %[[R:.+]] = nv_tensor_ir.compute(%[[LA]], %[[LB]]) : (tensor<2x3x8xf32>, tensor<2x3x8xf32>) -> tensor<2x3xf32>
// CHECK-NEXT:  ^bb0(%[[ARG_A:.+]]: tensor<2x3x8xf32>, %[[ARG_B:.+]]: tensor<2x3x8xf32>):
// CHECK-NEXT:    %[[C:.+]] = contraction(%[[ARG_A]], %[[ARG_B]])
// CHECK-SAME:      maps (d0, d1, d2) -> (d0, d1, d2), (d0, d1, d2), (d0, d1)
// CHECK-SAME:      (tensor<2x3x8xf32>, tensor<2x3x8xf32>) -> tensor<2x3xf32>
// CHECK-NEXT:    yield %[[C]]
// CHECK:       bufferization.materialize_in_destination %[[R]] in restrict writable %[[OUT]]
nv_tensor_ir.graph @contraction_batched_dot(%a: tensor<3x2x8xf32>, %b: tensor<3x2x8xf32>)
    -> tensor<2x3xf32> {
  %c = contraction(%a, %b) maps (b0, b1, k) -> (b1, b0, k), (b1, b0, k), (b0, b1)
      : (tensor<3x2x8xf32>, tensor<3x2x8xf32>) -> tensor<2x3xf32>
  results %c : tensor<2x3xf32>
}

// -----

// Unit free loops do not iterate, so the batch loops follow the result order
// as in @contraction_batched_dot.
// CHECK-LABEL: func.func @contraction_unit_free_loops_dispatch
// CHECK-SAME:  (%[[A:[^:]+]]: memref<3x2x1x8xf32>{{[^,]*}}, %[[B:[^:]+]]: memref<3x2x8x1xf32>{{[^,]*}}, %[[OUT:[^:]+]]: memref<2x3x1x1xf32>
// CHECK:       %[[VA:.+]] = memref.reinterpret_cast %[[A]] to offset: [0], sizes: [2, 3, 8], strides: [8, 16, 1]
// CHECK:       %[[LA:.+]] = bufferization.to_tensor %[[VA]]
// CHECK:       %[[VB:.+]] = memref.reinterpret_cast %[[B]] to offset: [0], sizes: [2, 3, 8], strides: [8, 16, 1]
// CHECK:       %[[LB:.+]] = bufferization.to_tensor %[[VB]]
// CHECK:       %[[DST:.+]] = memref.reinterpret_cast %[[OUT]] to offset: [0], sizes: [2, 3], strides: [3, 1]
// CHECK:       %[[R:.+]] = nv_tensor_ir.compute(%[[LA]], %[[LB]]) : (tensor<2x3x8xf32>, tensor<2x3x8xf32>) -> tensor<2x3xf32>
// CHECK-NEXT:  ^bb0(%[[ARG_A:.+]]: tensor<2x3x8xf32>, %[[ARG_B:.+]]: tensor<2x3x8xf32>):
// CHECK-NEXT:    %[[C:.+]] = contraction(%[[ARG_A]], %[[ARG_B]])
// CHECK-SAME:      maps (d0, d1, d2) -> (d0, d1, d2), (d0, d1, d2), (d0, d1)
// CHECK-NEXT:    yield %[[C]]
// CHECK:       bufferization.materialize_in_destination %[[R]] in restrict writable %[[DST]]
nv_tensor_ir.graph @contraction_unit_free_loops(%a: tensor<3x2x1x8xf32>, %b: tensor<3x2x8x1xf32>)
    -> tensor<2x3x1x1xf32> {
  %c = contraction(%a, %b) maps (b0, b1, m, n, k) -> (b1, b0, m, k), (b1, b0, k, n), (b0, b1, m, n)
      : (tensor<3x2x1x8xf32>, tensor<3x2x8x1xf32>) -> tensor<2x3x1x1xf32>
  results %c : tensor<2x3x1x1xf32>
}

// -----

// Downstream pointwise consumers fuse into the contraction's iteration space.
// CHECK-LABEL: func.func @contraction_with_epilogue_dispatch
// CHECK:       compute({{.*}}) -> tensor<4x16xf32>
// CHECK:         %[[C:.+]] = contraction
// CHECK:         exp %[[C]] : tensor<4x16xf32>
nv_tensor_ir.graph @contraction_with_epilogue(
        %a: tensor<4x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>},
        %b: tensor<8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>})
    -> (tensor<4x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [16, 1]>}) {
  %c = contraction(%a, %b) maps (d0, d1, d2) -> (d0, d2), (d2, d1), (d0, d1)
      : (tensor<4x8xf32>, tensor<8x16xf32>) -> tensor<4x16xf32>
  %out = exp %c : tensor<4x16xf32>
  results %out : tensor<4x16xf32>
}

// -----

// Only contracted extents need to be static, since tiling strip-mines them.
// CHECK-LABEL: func.func @contraction_runtime_extent_dispatch
// CHECK-SAME:  (%[[A:[^:]+]]: memref<?x8xf32>{{[^,]*}}, %[[B:[^:]+]]: memref<8x16xf32>{{[^,]*}}, %[[OUT:[^:]+]]: memref<?x16xf32>
// CHECK:       %[[LA:.+]] = bufferization.to_tensor %[[A]]
// CHECK:       %[[LB:.+]] = bufferization.to_tensor %[[B]]
// CHECK:       %[[R:.+]] = nv_tensor_ir.compute(%[[LA]], %[[LB]]) : (tensor<?x8xf32>, tensor<8x16xf32>) -> tensor<?x16xf32>
// CHECK-NEXT:  ^bb0(%[[ARG_A:.+]]: tensor<?x8xf32>, %[[ARG_B:.+]]: tensor<8x16xf32>):
// CHECK-NEXT:    %[[C:.+]] = contraction(%[[ARG_A]], %[[ARG_B]])
// CHECK-SAME:      maps (d0, d1, d2) -> (d0, d2), (d2, d1), (d0, d1)
// CHECK-NEXT:    yield %[[C]]
// CHECK:       bufferization.materialize_in_destination %[[R]] in restrict writable %[[OUT]]
nv_tensor_ir.graph @contraction_runtime_extent(%a: tensor<?x8xf32>, %b: tensor<8x16xf32>)
    -> tensor<?x16xf32> {
  %out = contraction(%a, %b) maps (d0, d1, d2) -> (d0, d2), (d2, d1), (d0, d1)
      : (tensor<?x8xf32>, tensor<8x16xf32>) -> tensor<?x16xf32>
  results %out : tensor<?x16xf32>
}

// -----

// The explicit broadcast supplies equal batch extents to the contraction: the
// unit-extent operand loads directly and broadcasts inside the computation.
// CHECK-LABEL: func.func @contraction_broadcast_batch_dispatch
// CHECK-SAME:  (%[[A:[^:]+]]: memref<1x4x8xf32>{{[^,]*}}, %[[B:[^:]+]]: memref<2x8x16xf32>{{[^,]*}}, %[[OUT:[^:]+]]: memref<2x4x16xf32>
// CHECK:       %[[LA:.+]] = bufferization.to_tensor %[[A]] {{.+}} to tensor<1x4x8xf32>
// CHECK:       %[[LB:.+]] = bufferization.to_tensor %[[B]] {{.+}} to tensor<2x8x16xf32>
// CHECK:       %[[R:.+]] = nv_tensor_ir.compute(%[[LA]], %[[LB]]) : (tensor<1x4x8xf32>, tensor<2x8x16xf32>) -> tensor<2x4x16xf32>
// CHECK-NEXT:  ^bb0(%[[ARG_A:.+]]: tensor<1x4x8xf32>, %[[ARG_B:.+]]: tensor<2x8x16xf32>):
// CHECK-NEXT:    %[[BC:.+]] = broadcast %[[ARG_A]] : tensor<1x4x8xf32> -> tensor<2x4x8xf32>
// CHECK-NEXT:    %[[C:.+]] = contraction(%[[BC]], %[[ARG_B]])
// CHECK-SAME:      maps (d0, d1, d2, d3) -> (d0, d1, d3), (d0, d3, d2), (d0, d1, d2)
// CHECK-SAME:      (tensor<2x4x8xf32>, tensor<2x8x16xf32>) -> tensor<2x4x16xf32>
// CHECK-NEXT:    yield %[[C]]
// CHECK:       bufferization.materialize_in_destination %[[R]] in restrict writable %[[OUT]]
nv_tensor_ir.graph @contraction_broadcast_batch(
    %a: tensor<1x4x8xf32>, %b: tensor<2x8x16xf32>) -> tensor<2x4x16xf32> {
  %expanded = broadcast %a : tensor<1x4x8xf32> -> tensor<2x4x8xf32>
  %c = contraction(%expanded, %b) maps (b, m, n, k) -> (b, m, k), (b, k, n), (b, m, n) : (tensor<2x4x8xf32>, tensor<2x8x16xf32>) -> tensor<2x4x16xf32>
  results %c : tensor<2x4x16xf32>
}

// -----

// A reduction output is invariant along the axes it contracts. The residual
// consumes the reduction broadcast inside the computation, while the reduction
// result is projected to unit extent along those axes and stores into a
// matching unit-extent view of its output buffer.
// CHECK-LABEL: func.func @reduction_and_residual_dispatch
// CHECK-SAME:  (%[[A:[^:]+]]: memref<8x16xf32>{{[^,]*}}, %[[O0:[^:]+]]: memref<8x16xf32>{{[^,]*}}, %[[O1:[^:]+]]: memref<8xf32>
// CHECK:       %[[LA:.+]] = bufferization.to_tensor %[[A]] restrict
// CHECK-NOT:   memref.reinterpret_cast %[[A]]
// CHECK:       %[[D1:.+]] = memref.reinterpret_cast %[[O1]] to offset: [0], sizes: [8, 1], strides: [1, 1] : memref<8xf32> to memref<8x1xf32, strided<[1, 1]>>
// CHECK:       %[[R:.+]]:2 = nv_tensor_ir.compute(%[[LA]]) : (tensor<8x16xf32>) -> (tensor<8x16xf32>, tensor<8x1xf32>)
// CHECK-NEXT:  ^bb0(%[[ARG_A:.+]]: tensor<8x16xf32>):
// CHECK:         %[[RED:.+]] = reduce(%[[ARG_A]]) <dimensions = [1], reduction_mode = <add>> : tensor<8x16xf32> -> tensor<8x1xf32>
// CHECK:         %[[BC:.+]] = broadcast %[[RED]] : tensor<8x1xf32> -> tensor<8x16xf32>
// CHECK:         %[[SUB:.+]] = sub %[[ARG_A]], %[[BC]]
// CHECK:         yield %[[SUB]], %[[RED]]
// CHECK:       bufferization.materialize_in_destination %[[R]]#0 in restrict writable %[[O0]] :
// CHECK:       bufferization.materialize_in_destination %[[R]]#1 in restrict writable %[[D1]] :
nv_tensor_ir.graph @reduction_and_residual(%a: tensor<8x16xf32>)
    -> (tensor<8x16xf32>, tensor<8xf32>) {
  %r = reduce(%a)<dimensions = [1], reduction_mode = <add>> : tensor<8x16xf32> -> tensor<8xf32>
  %expanded = reshape %r : tensor<8xf32> -> tensor<8x1xf32>
  %bc = broadcast %expanded : tensor<8x1xf32> -> tensor<8x16xf32>
  %out = sub %a, %bc : tensor<8x16xf32>
  results %out, %r : tensor<8x16xf32>, tensor<8xf32>
}

// -----

// Sibling reductions that drop different dimensions of one input share a
// computation: each result takes its reduced dimension back as a unit
// dimension, and the iteration space joins the two. The column sums take their
// leading unit dimension through a reshape, and the row sums keep their reduced
// dimension.
// CHECK-LABEL: func.func @crossed_reductions_drop_dims_dispatch
// CHECK:       %[[R:.+]]:2 = nv_tensor_ir.compute(%{{.+}}) : (tensor<16x8xf32>) -> (tensor<1x16xf32>, tensor<8x1xf32>)
// CHECK-NEXT:  ^bb0(%[[ARG:.+]]: tensor<16x8xf32>):
// CHECK-NEXT:    %[[SUMS:.+]] = reduce(%[[ARG]]) <dimensions = [1], reduction_mode = <add>> : tensor<16x8xf32> -> tensor<16xf32>
// CHECK-NEXT:    %[[COLUMNS:.+]] = reshape %[[SUMS]] : tensor<16xf32> -> tensor<1x16xf32>
// CHECK-NEXT:    %[[T:.+]] = transpose %[[ARG]] permutation = [1, 0] : tensor<16x8xf32> -> tensor<8x16xf32>
// CHECK-NEXT:    %[[ROWS:.+]] = reduce(%[[T]]) <dimensions = [1], reduction_mode = <add>> : tensor<8x16xf32> -> tensor<8x1xf32>
// CHECK-NEXT:    yield %[[COLUMNS]], %[[ROWS]]
// CHECK-NOT:   nv_tensor_ir.compute
nv_tensor_ir.graph @crossed_reductions_drop_dims(%x: tensor<8x16xf32>)
    -> (tensor<16xf32>, tensor<8xf32>) {
  %columns = reduce(%x)<dimensions = [0], reduction_mode = <add>> : tensor<8x16xf32> -> tensor<16xf32>
  %rows = reduce(%x)<dimensions = [1], reduction_mode = <add>> : tensor<8x16xf32> -> tensor<8xf32>
  results %columns, %rows : tensor<16xf32>, tensor<8xf32>
}

// -----

// A result that another result reads keeps its own coordinates: undoing the
// transpose would move it out of the coordinates the reduction reads it in.
// CHECK-LABEL: func.func @transpose_and_reduce_dispatch
// CHECK:       %[[R:.+]]:2 = nv_tensor_ir.compute(%{{.+}}) : (tensor<16x8xf32>) -> (tensor<16x8xf32>, tensor<16x1xf32>)
// CHECK:         %[[SUM:.+]] = reduce
// CHECK:         yield %{{.+}}, %[[SUM]]
// CHECK-NOT:   nv_tensor_ir.compute
nv_tensor_ir.graph @transpose_and_reduce(%x: tensor<8x16xf32>)
    -> (tensor<16x8xf32>, tensor<16x1xf32>) {
  %t = transpose %x permutation = [1, 0] : tensor<8x16xf32> -> tensor<16x8xf32>
  %r = reduce(%t)<dimensions = [1], reduction_mode = <add>> : tensor<16x8xf32> -> tensor<16x1xf32>
  results %t, %r : tensor<16x8xf32>, tensor<16x1xf32>
}

// -----

//===----------------------------------------------------------------------===//
// Reductions read their operands in normalized layout, with the contracted
// extents in trailing positions. A reduction keeps its reduced dimensions as
// unit dimensions where its result is invariant, so a subsequent broadcast
// reads the reduction result directly.
//===----------------------------------------------------------------------===//

// The contracted axis occupies the trailing position and is eliminated by the reduction.
// CHECK-LABEL: func.func @reduce_last_dispatch
// CHECK-SAME:  (%[[A:[^:]+]]: memref<4x8x16xf32>{{[^,]*}}, %[[OUT:[^:]+]]: memref<4x8x1xf32>
// CHECK:       %[[V:.+]] = memref.reinterpret_cast %[[A]] to offset: [0], sizes: [32, 16], strides: [16, 1] : memref<4x8x16xf32> to memref<32x16xf32, strided<[16, 1]>>
// CHECK:       %[[IN:.+]] = bufferization.to_tensor %[[V]]
// CHECK:       %[[DST:.+]] = memref.reinterpret_cast %[[OUT]] to offset: [0], sizes: [32], strides: [1] : memref<4x8x1xf32> to memref<32xf32, strided<[1]>>
// CHECK:       %[[R:.+]] = nv_tensor_ir.compute(%[[IN]]) : (tensor<32x16xf32>) -> tensor<32xf32>
// CHECK-NEXT:  ^bb0(%[[ARG:.+]]: tensor<32x16xf32>):
// CHECK:         %[[RED:.+]] = reduce(%[[ARG]]) <dimensions = [1], reduction_mode = <add>>
// CHECK-SAME:      tensor<32x16xf32> -> tensor<32xf32>
// CHECK:         yield %[[RED]]
// CHECK:       bufferization.materialize_in_destination %[[R]] in restrict writable %[[DST]]
nv_tensor_ir.graph @reduce_last(%a: tensor<4x8x16xf32>) -> tensor<4x8x1xf32> {
    %out = reduce(%a)<dimensions = [2], reduction_mode = <add>> : tensor<4x8x16xf32> -> tensor<4x8x1xf32>
    results %out : tensor<4x8x1xf32>
}

// -----

// The reduction keeps the reduced dimension that the subtraction broadcasts,
// so it reads the input in the layout the subtraction reads, and the input is
// loaded once.
// CHECK-LABEL: func.func @reduce_then_broadcast_dispatch
// CHECK-SAME:  (%[[A:[^:]+]]: memref<4x8x16xf32>
// CHECK:       %[[FLAT:.+]] = memref.reinterpret_cast %[[A]] to offset: [0], sizes: [32, 16], strides: [16, 1] : memref<4x8x16xf32> to memref<32x16xf32, strided<[16, 1]>>
// CHECK:       %[[LFLAT:.+]] = bufferization.to_tensor %[[FLAT]] :
// CHECK-NOT:   memref.reinterpret_cast %[[A]]
// CHECK:       compute(%[[LFLAT]]) : (tensor<32x16xf32>) -> tensor<32x16xf32>
// CHECK-NEXT:  ^bb0(%[[ARG_FLAT:.+]]: tensor<32x16xf32>):
// CHECK:         %[[RED:.+]] = reduce(%[[ARG_FLAT]]) <dimensions = [1], reduction_mode = <add>>
// CHECK-SAME:      tensor<32x16xf32> -> tensor<32x1xf32>
// CHECK:         %[[BC:.+]] = broadcast %[[RED]] : tensor<32x1xf32> -> tensor<32x16xf32>
// CHECK:         %[[SUB:.+]] = sub %[[ARG_FLAT]], %[[BC]]
// CHECK:         yield %[[SUB]]
nv_tensor_ir.graph @reduce_then_broadcast(%a: tensor<4x8x16xf32>) -> tensor<4x8x16xf32> {
    %r = reduce(%a)<dimensions = [2], reduction_mode = <add>> : tensor<4x8x16xf32> -> tensor<4x8x1xf32>
    %b = broadcast %r : tensor<4x8x1xf32> -> tensor<4x8x16xf32>
    %out = sub %a, %b : tensor<4x8x16xf32>
    results %out : tensor<4x8x16xf32>
}

// -----

// A reduction over a unit dimension reduces a unit loop that a reshape of its
// operand inserts. The operand is the product that the first result stores, so
// the product is computed once and each input is loaded once.
// CHECK-LABEL: func.func @reduce_unit_dimension_dispatch
// CHECK:       %[[LDY:.+]] = bufferization.to_tensor
// CHECK:       %[[LX:.+]] = bufferization.to_tensor
// CHECK-NOT:   bufferization.to_tensor
// CHECK:       compute(%[[LDY]], %[[LX]]) : (tensor<64xf32>, tensor<64xf32>) -> (tensor<64xf32>, tensor<64xf32>)
// CHECK-NEXT:  ^bb0(%[[ARG_DY:.+]]: tensor<64xf32>, %[[ARG_X:.+]]: tensor<64xf32>):
// CHECK-NEXT:    %[[MUL:.+]] = mul %[[ARG_DY]], %[[ARG_X]] : tensor<64xf32>
// CHECK-NEXT:    %[[ROW:.+]] = reshape %[[MUL]] : tensor<64xf32> -> tensor<64x1xf32>
// CHECK-NEXT:    %[[SUM:.+]] = reduce(%[[ROW]]) <dimensions = [1], reduction_mode = <add>> : tensor<64x1xf32> -> tensor<64xf32>
// CHECK-NEXT:    yield %[[MUL]], %[[SUM]]
nv_tensor_ir.graph @reduce_unit_dimension(%dy: tensor<1x64xf32>, %x: tensor<1x64xf32>)
    -> (tensor<1x64xf32>, tensor<64xf32>) {
  %p = mul %dy, %x : tensor<1x64xf32>
  %s = reduce(%p) <dimensions = [0], reduction_mode = <add>> : tensor<1x64xf32> -> tensor<64xf32>
  results %p, %s : tensor<1x64xf32>, tensor<64xf32>
}

// -----

// Adjacent reduction axes fuse into a single trailing segment, while unreduced
// leading dimensions coalesce concurrently.
// CHECK-LABEL: func.func @reduce_multiple_dims_dispatch
// CHECK:       %[[V:.+]] = memref.reinterpret_cast %{{.+}} to offset: [0], sizes: [32, 512], strides: [512, 1] : memref<4x8x16x32xf32> to memref<32x512xf32, strided<[512, 1]>>
// CHECK:       %[[IN:.+]] = bufferization.to_tensor %[[V]]
// CHECK:       %[[DST:.+]] = memref.reinterpret_cast %{{.+}} to offset: [0], sizes: [32], strides: [1] : memref<4x8xf32> to memref<32xf32, strided<[1]>>
// CHECK:       %[[R:.+]] = nv_tensor_ir.compute(%[[IN]]) : (tensor<32x512xf32>) -> tensor<32xf32>
// CHECK-NEXT:  ^bb0(%[[ARG:.+]]: tensor<32x512xf32>):
// CHECK:         reduce(%[[ARG]]) <dimensions = [1], reduction_mode = <add>>
// CHECK-SAME:      tensor<32x512xf32> -> tensor<32xf32>
// CHECK:       bufferization.materialize_in_destination %[[R]] in restrict writable %[[DST]]
nv_tensor_ir.graph @reduce_multiple_dims(%a: tensor<4x8x16x32xf32>) -> tensor<4x8xf32> {
    %out = reduce(%a)<dimensions = [2, 3], reduction_mode = <add>> : tensor<4x8x16x32xf32> -> tensor<4x8xf32>
    results %out : tensor<4x8xf32>
}

// -----

// Reducing the leading axis of a reduction result moves that axis behind the
// unreduced one, so the inner reduction reads its input transposed: the
// unreduced axis, then the axis the outer reduction contracts, then the axis
// the inner reduction contracts.
// CHECK-LABEL: func.func @reduce_of_transposed_reduction_dispatch
// CHECK-SAME:  (%[[A:[^:]+]]: memref<4x8x16xf32>{{[^,]*}}, %[[OUT:[^:]+]]: memref<8xf32>
// CHECK:       %[[V:.+]] = memref.reinterpret_cast %[[A]] to offset: [0], sizes: [8, 4, 16], strides: [16, 128, 1] : memref<4x8x16xf32> to memref<8x4x16xf32, strided<[16, 128, 1]>>
// CHECK:       %[[IN:.+]] = bufferization.to_tensor %[[V]]
// CHECK:       %[[R:.+]] = nv_tensor_ir.compute(%[[IN]]) : (tensor<8x4x16xf32>) -> tensor<8xf32>
// CHECK-NEXT:  ^bb0(%[[ARG:.+]]: tensor<8x4x16xf32>):
// CHECK-NEXT:    %[[ROWS:.+]] = reduce(%[[ARG]]) <dimensions = [2], reduction_mode = <add>> : tensor<8x4x16xf32> -> tensor<8x4xf32>
// CHECK-NEXT:    %[[SUM:.+]] = reduce(%[[ROWS]]) <dimensions = [1], reduction_mode = <add>> : tensor<8x4xf32> -> tensor<8xf32>
// CHECK-NEXT:    yield %[[SUM]]
// CHECK:       bufferization.materialize_in_destination %[[R]] in restrict writable %[[OUT]]
nv_tensor_ir.graph @reduce_of_transposed_reduction(%a: tensor<4x8x16xf32>) -> tensor<8xf32> {
    %rows = reduce(%a)<dimensions = [2], reduction_mode = <add>> : tensor<4x8x16xf32> -> tensor<4x8xf32>
    %sum = reduce(%rows)<dimensions = [0], reduction_mode = <add>> : tensor<4x8xf32> -> tensor<8xf32>
    results %sum : tensor<8xf32>
}

// -----

// The transposition reaches the inner reduction through a pointwise operation.
// CHECK-LABEL: func.func @reduce_of_transposed_pointwise_reduction_dispatch
// CHECK-SAME:  (%[[A:[^:]+]]: memref<4x8x16xf32>{{[^,]*}}, %[[B:[^:]+]]: memref<4x8xf32>{{[^,]*}}, %[[OUT:[^:]+]]: memref<8xf32>
// CHECK:       %[[VA:.+]] = memref.reinterpret_cast %[[A]] to offset: [0], sizes: [8, 4, 16], strides: [16, 128, 1] : memref<4x8x16xf32> to memref<8x4x16xf32, strided<[16, 128, 1]>>
// CHECK:       %[[LA:.+]] = bufferization.to_tensor %[[VA]]
// CHECK:       %[[VB:.+]] = memref.reinterpret_cast %[[B]] to offset: [0], sizes: [8, 4], strides: [1, 8] : memref<4x8xf32> to memref<8x4xf32, strided<[1, 8]>>
// CHECK:       %[[LB:.+]] = bufferization.to_tensor %[[VB]]
// CHECK:       %[[R:.+]] = nv_tensor_ir.compute(%[[LA]], %[[LB]]) : (tensor<8x4x16xf32>, tensor<8x4xf32>) -> tensor<8xf32>
// CHECK-NEXT:  ^bb0(%[[ARG_A:.+]]: tensor<8x4x16xf32>, %[[ARG_B:.+]]: tensor<8x4xf32>):
// CHECK-NEXT:    %[[ROWS:.+]] = reduce(%[[ARG_A]]) <dimensions = [2], reduction_mode = <add>> : tensor<8x4x16xf32> -> tensor<8x4xf32>
// CHECK-NEXT:    %[[ADD:.+]] = add %[[ROWS]], %[[ARG_B]] : tensor<8x4xf32>
// CHECK-NEXT:    %[[SUM:.+]] = reduce(%[[ADD]]) <dimensions = [1], reduction_mode = <add>> : tensor<8x4xf32> -> tensor<8xf32>
// CHECK-NEXT:    yield %[[SUM]]
// CHECK:       bufferization.materialize_in_destination %[[R]] in restrict writable %[[OUT]]
nv_tensor_ir.graph @reduce_of_transposed_pointwise_reduction(%a: tensor<4x8x16xf32>, %b: tensor<4x8xf32>) -> tensor<8xf32> {
    %rows = reduce(%a)<dimensions = [2], reduction_mode = <add>> : tensor<4x8x16xf32> -> tensor<4x8xf32>
    %biased = add %rows, %b : tensor<4x8xf32>
    %sum = reduce(%biased)<dimensions = [0], reduction_mode = <add>> : tensor<4x8xf32> -> tensor<8xf32>
    results %sum : tensor<8xf32>
}

// -----

// Multi-result custom reductions materialize as a single operation. Sibling
// results span their own shape, so the iteration space has no loop beside the
// reduced one and both outputs are stored in their own coordinates.
// CHECK-LABEL: func.func @reduce_ud_two_results_dispatch
// CHECK-SAME:  %[[I0:[^:]+]]: memref<8x32xf32>{{[^,]*}}, %[[I1:[^:]+]]: memref<8x32xf32>{{[^,]*}}, %[[O0:[^:]+]]: memref<8xf32>{{[^,]*}}, %[[O1:[^:]+]]: memref<8xf32>
// CHECK-NOT:   memref.reinterpret_cast
// CHECK:       %[[L0:.+]] = bufferization.to_tensor %[[I0]] restrict : memref<8x32xf32> to tensor<8x32xf32>
// CHECK:       %[[L1:.+]] = bufferization.to_tensor %[[I1]] restrict : memref<8x32xf32> to tensor<8x32xf32>
// CHECK:       %[[RES:.+]]:2 = nv_tensor_ir.compute(%[[L0]], %[[L1]]) : (tensor<8x32xf32>, tensor<8x32xf32>) -> (tensor<8xf32>, tensor<8xf32>)
// CHECK:         %[[RED:.+]]:2 = reduce_ud(%{{.+}}, %{{.+}}) <dimensions = [1]
// CHECK:          } : tensor<8x32xf32>, tensor<8x32xf32> -> tensor<8xf32>, tensor<8xf32>
// CHECK-NOT:     broadcast
// CHECK:         yield %[[RED]]#0, %[[RED]]#1
// CHECK:       bufferization.materialize_in_destination %[[RES]]#0 in restrict writable %[[O0]] :
// CHECK:       bufferization.materialize_in_destination %[[RES]]#1 in restrict writable %[[O1]] :
nv_tensor_ir.graph @reduce_ud_two_results(%x: tensor<8x32xf32>, %w: tensor<8x32xf32>)
    -> (tensor<8xf32>, tensor<8xf32>) {
  %m, %s = reduce_ud(%x, %w) <dimensions = [1], identity = [0.0 : f32, 0.0 : f32]>
      (%ml: f32, %wl: f32, %mr: f32, %wr: f32) {
    %a = arith.addf %ml, %mr : f32
    %b = arith.addf %wl, %wr : f32
    nv_tensor_ir.yield %a, %b : f32, f32
  } : tensor<8x32xf32>, tensor<8x32xf32> -> tensor<8xf32>, tensor<8xf32>
  results %m, %s : tensor<8xf32>, tensor<8xf32>
}

// -----

// Preserve both element types and the scalar reduction body when permuting
// results; the permutation is a transposed view of each output buffer.
// CHECK-LABEL: func.func @transpose_custom_dispatch
// CHECK-SAME: %[[O0:[^:]+]]: memref<4x2xf32>{{[^,]*}}, %[[O1:[^:]+]]: memref<4x2xf16>
// CHECK: memref.reinterpret_cast %{{.+}} to offset: [0], sizes: [2, 4, 8], strides: [32, 1, 4] : memref<2x8x4xf32> to memref<2x4x8xf32, strided<[32, 1, 4]>>
// CHECK: memref.reinterpret_cast %{{.+}} to offset: [0], sizes: [2, 4, 8], strides: [32, 1, 4] : memref<2x8x4xf16> to memref<2x4x8xf16, strided<[32, 1, 4]>>
// CHECK: %[[D0:.*]] = memref.reinterpret_cast %[[O0]] to offset: [0], sizes: [2, 4], strides: [1, 2] : memref<4x2xf32> to memref<2x4xf32, strided<[1, 2]>>
// CHECK: %[[D1:.*]] = memref.reinterpret_cast %[[O1]] to offset: [0], sizes: [2, 4], strides: [1, 2] : memref<4x2xf16> to memref<2x4xf16, strided<[1, 2]>>
// CHECK: %[[RES:.*]]:2 = nv_tensor_ir.compute
// CHECK: %[[R:.*]]:2 = reduce_ud
// CHECK-SAME: identity = [0.000000e+00 : f32, 0.000000e+00 : f16]
// CHECK: arith.addf {{.*}} : f32
// CHECK: arith.addf {{.*}} : f16
// CHECK: yield
// CHECK: } : tensor<2x4x8xf32>, tensor<2x4x8xf16> -> tensor<2x4xf32>, tensor<2x4xf16>
// CHECK-NOT: broadcast
// CHECK: yield %[[R]]#0, %[[R]]#1
// CHECK: materialize_in_destination %[[RES]]#0 in restrict writable %[[D0]] :
// CHECK: materialize_in_destination %[[RES]]#1 in restrict writable %[[D1]] :
nv_tensor_ir.graph @transpose_custom(%x: tensor<2x8x4xf32>, %w: tensor<2x8x4xf16>)
    -> (tensor<4x2xf32>, tensor<4x2xf16>) {
  %m, %s = reduce_ud(%x, %w) <dimensions = [1], identity = [0.0 : f32, 0.0 : f16]>
      (%ml: f32, %wl: f16, %mr: f32, %wr: f16) {
    %a = arith.addf %ml, %mr : f32
    %b = arith.addf %wl, %wr : f16
    nv_tensor_ir.yield %a, %b : f32, f16
  } : tensor<2x8x4xf32>, tensor<2x8x4xf16> -> tensor<2x4xf32>, tensor<2x4xf16>
  %mt = transpose %m permutation = [1, 0] : tensor<2x4xf32> -> tensor<4x2xf32>
  %st = transpose %s permutation = [1, 0] : tensor<2x4xf16> -> tensor<4x2xf16>
  results %mt, %st : tensor<4x2xf32>, tensor<4x2xf16>
}

// -----

// Paired contracting dimensions refine to accommodate both operands' strides.
// CHECK-LABEL: func.func @refine_both_k_dispatch
// CHECK: memref.reinterpret_cast {{.*}} to offset: [0], sizes: [4, 2, 2, 4], strides: [1, 4, 32, 8] : {{.*}} to memref<4x2x2x4xf32, strided<[1, 4, 32, 8]>>
// CHECK: memref.reinterpret_cast {{.*}} to offset: [0], sizes: [2, 2, 4, 8], strides: [2, 1, 4, 16] : {{.*}} to memref<2x2x4x8xf32, strided<[2, 1, 4, 16]>>
// CHECK: compute(
// CHECK-NOT: reshape
// CHECK: contraction
// CHECK-SAME: (tensor<4x2x2x4xf32>, tensor<2x2x4x8xf32>) -> tensor<4x8xf32>
// CHECK-NOT: reshape
// CHECK: yield
nv_tensor_ir.graph @refine_both_k(
    %a: tensor<4x2x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4, 8]>},
    %b: tensor<4x4x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4, 16]>}) -> tensor<4x8xf32> {
  %l = reshape %a : tensor<4x2x8xf32> -> tensor<4x16xf32>
  %r = reshape %b : tensor<4x4x8xf32> -> tensor<16x8xf32>
  %c = matmul(%l, %r) : (tensor<4x16xf32>, tensor<16x8xf32>) -> tensor<4x8xf32>
  results %c : tensor<4x8xf32>
}

// -----

// CHECK-LABEL: func.func @scan_slice_dispatch
// CHECK: compute({{.*}}) -> tensor<8xf32>
// CHECK: %[[CARRY:.*]] = scan_slice
// CHECK: yield %[[CARRY]] : tensor<8xf32>
nv_tensor_ir.graph @scan_slice(%initial: tensor<8xf32>, %values: tensor<5x8xf32>)
    -> tensor<8xf32> {
  %final = scan_slice(%initial, %values) <scan_dimensions = [0], output_dimensions = []>
      : (tensor<8xf32>, tensor<5x8xf32>) {
    ^bb0(%carry: tensor<8xf32>, %value: tensor<8xf32>):
      %next = add %carry, %value : tensor<8xf32>
      yield %next : tensor<8xf32>
  }
  results %final : tensor<8xf32>
}

// Streaming scan histories keep their full shape and materialize directly into
// their output argument.
// CHECK-LABEL: func.func @streaming_scan_dispatch
// CHECK-SAME: %[[HISTORY:[^:]+]]: memref<5x2x1xf32>{{[^,]*}}, %[[FINAL:[^:]+]]: memref<2x8xf32>
// CHECK: %[[R:.*]]:2 = nv_tensor_ir.compute({{.*}}) -> (tensor<5x2x1xf32>, tensor<2x8xf32>)
// CHECK: %[[SCAN:.*]]:2 = scan_slice
// CHECK: yield %[[SCAN]]#1, %[[SCAN]]#0 : tensor<5x2x1xf32>, tensor<2x8xf32>
// CHECK: materialize_in_destination %[[R]]#0 in restrict writable %[[HISTORY]] :
// CHECK: materialize_in_destination %[[R]]#1 in restrict writable %[[FINAL]] :
nv_tensor_ir.graph @streaming_scan(%initial: tensor<2x8xf32>, %values: tensor<5x2x8xf32>)
    -> (tensor<5x2x1xf32>, tensor<2x8xf32>) {
  %final, %history = scan_slice(%initial, %values)
      <scan_dimensions = [0], output_dimensions = [0]>
      : (tensor<2x8xf32>, tensor<5x2x8xf32>) {
    ^bb0(%carry: tensor<2x8xf32>, %value: tensor<2x8xf32>):
      %next = add %carry, %value : tensor<2x8xf32>
      %total = reduce(%next) <dimensions = [1], reduction_mode = <add>>
          : tensor<2x8xf32> -> tensor<2x1xf32>
      yield %next, %total : tensor<2x8xf32>, tensor<2x1xf32>
  }
  results %history, %final : tensor<5x2x1xf32>, tensor<2x8xf32>
}

// -----

// A scan_slice carry keeps its unit axis. A reduction and a matmul over a
// (1,8) carry read it through one reshape of the scan result that drops the
// unit axis; the reduction keeps its reduced dimension as the unit result.
// Over the unit axis of an (8,1) carry the reduction reduces a unit dimension
// of the scan result. When the scan result is also a result, both read one
// scan_slice.
// CHECK-LABEL: func.func @reduce_unit_carry_dispatch
// CHECK: %[[SCAN:.*]] = scan_slice
// CHECK: %[[ROW:.*]] = reshape %[[SCAN]] : tensor<1x8xf32> -> tensor<8xf32>
// CHECK: reduce(%[[ROW]]) <dimensions = [0], reduction_mode = <add>> : tensor<8xf32> -> tensor<1xf32>
// CHECK-LABEL: func.func @reduce_unit_reduction_carry_dispatch
// CHECK: %[[SCAN:.*]] = scan_slice
// CHECK: reduce(%[[SCAN]]) <dimensions = [1], reduction_mode = <add>> : tensor<8x1xf32> -> tensor<8xf32>
// CHECK-LABEL: func.func @unit_carry_and_reduction_dispatch
// CHECK: %[[SCAN:.*]] = scan_slice
// CHECK-NOT: scan_slice
// CHECK: %[[SUM:.*]] = reduce(%[[SCAN]]) <dimensions = [1], reduction_mode = <add>> : tensor<8x1xf32> -> tensor<8x1xf32>
// CHECK-NEXT: yield %[[SCAN]], %[[SUM]]
// CHECK-LABEL: func.func @matmul_unit_carry_dispatch
// CHECK: %[[SCAN:.*]] = scan_slice
// CHECK: %[[ROW:.*]] = reshape %[[SCAN]] : tensor<1x8xf32> -> tensor<8xf32>
// CHECK: contraction(%[[ROW]], %{{.*}}) maps (d0, d1) -> (d1), (d1, d0), (d0) : (tensor<8xf32>, tensor<8x4xf32>) -> tensor<4xf32>
nv_tensor_ir.graph @reduce_unit_carry(%initial: tensor<1x8xf32>,
    %values: tensor<5x1x8xf32>) -> tensor<1xf32> {
  %final = scan_slice(%initial, %values) <scan_dimensions = [0], output_dimensions = []>
      : (tensor<1x8xf32>, tensor<5x1x8xf32>) {
    ^bb0(%carry: tensor<1x8xf32>, %value: tensor<1x8xf32>):
      %next = add %carry, %value : tensor<1x8xf32>
      yield %next : tensor<1x8xf32>
  }
  %sum = reduce(%final) <dimensions = [1], reduction_mode = <add>>
      : tensor<1x8xf32> -> tensor<1xf32>
  results %sum : tensor<1xf32>
}

nv_tensor_ir.graph @reduce_unit_reduction_carry(%initial: tensor<8x1xf32>,
    %values: tensor<5x8x1xf32>) -> tensor<8xf32> {
  %final = scan_slice(%initial, %values) <scan_dimensions = [0], output_dimensions = []>
      : (tensor<8x1xf32>, tensor<5x8x1xf32>) {
    ^bb0(%carry: tensor<8x1xf32>, %value: tensor<8x1xf32>):
      %next = add %carry, %value : tensor<8x1xf32>
      yield %next : tensor<8x1xf32>
  }
  %sum = reduce(%final) <dimensions = [1], reduction_mode = <add>>
      : tensor<8x1xf32> -> tensor<8xf32>
  results %sum : tensor<8xf32>
}

nv_tensor_ir.graph @unit_carry_and_reduction(%initial: tensor<8x1xf32>,
    %values: tensor<5x8x1xf32>) -> (tensor<8x1xf32>, tensor<8xf32>) {
  %final = scan_slice(%initial, %values) <scan_dimensions = [0], output_dimensions = []>
      : (tensor<8x1xf32>, tensor<5x8x1xf32>) {
    ^bb0(%carry: tensor<8x1xf32>, %value: tensor<8x1xf32>):
      %next = add %carry, %value : tensor<8x1xf32>
      yield %next : tensor<8x1xf32>
  }
  %sum = reduce(%final) <dimensions = [1], reduction_mode = <add>>
      : tensor<8x1xf32> -> tensor<8xf32>
  results %final, %sum : tensor<8x1xf32>, tensor<8xf32>
}

nv_tensor_ir.graph @matmul_unit_carry(%initial: tensor<1x8xf32>,
    %values: tensor<5x1x8xf32>, %w: tensor<8x4xf32>) -> tensor<1x4xf32> {
  %final = scan_slice(%initial, %values) <scan_dimensions = [0], output_dimensions = []>
      : (tensor<1x8xf32>, tensor<5x1x8xf32>) {
    ^bb0(%carry: tensor<1x8xf32>, %value: tensor<1x8xf32>):
      %next = add %carry, %value : tensor<1x8xf32>
      yield %next : tensor<1x8xf32>
  }
  %product = matmul(%final, %w) : (tensor<1x8xf32>, tensor<8x4xf32>) -> tensor<1x4xf32>
  results %product : tensor<1x4xf32>
}

// -----

// Two loads of one buffer are the same boundary layout, so the buffer is
// viewed and loaded once and both uses read that load.
// CHECK-LABEL: func.func @two_loads_of_one_buffer
// CHECK-SAME:  (%[[A:[^:]+]]: memref<8x16xf32>, %[[O:[^:]+]]: memref<8x16xf32>)
// CHECK:       %[[V:.+]] = memref.reinterpret_cast %[[A]] to offset: [0], sizes: [128], strides: [1]
// CHECK-NEXT:  %[[L:.+]] = bufferization.to_tensor %[[V]]
// CHECK-NOT:   memref.reinterpret_cast %[[A]]
// CHECK:       nv_tensor_ir.compute(%[[L]]) : (tensor<128xf32>) -> tensor<128xf32>
// CHECK-NEXT:  ^bb0(%[[ARG:.+]]: tensor<128xf32>):
// CHECK-NEXT:    %[[EXP:.+]] = exp %[[ARG]]
// CHECK-NEXT:    add %[[EXP]], %[[ARG]]
func.func @two_loads_of_one_buffer(%a: memref<8x16xf32>, %out: memref<8x16xf32>)
    attributes {nv_tensor_ir.bufferized_program} {
  %first = bufferization.to_tensor %a restrict : memref<8x16xf32> to tensor<8x16xf32>
  %second = bufferization.to_tensor %a : memref<8x16xf32> to tensor<8x16xf32>
  %exp = nv_tensor_ir.exp %first : tensor<8x16xf32>
  %sum = nv_tensor_ir.add %exp, %second : tensor<8x16xf32>
  bufferization.materialize_in_destination %sum in restrict writable %out
      : (tensor<8x16xf32>, memref<8x16xf32>) -> ()
  return
}

// -----

// A segmented reduction with an explicit compute_type combines partial segment
// results in compute_type before converting back to the result element type.
// CHECK-LABEL: func.func @segmented_reduce_compute_type_dispatch(
//  CHECK-SAME: %[[A_BUF:[^:]+]]: memref<4x8xf16>{{.*}}, %[[B_BUF:[^:]+]]: memref<4x8xf16>{{.*}}, %{{[^:]+}}: memref<4x1xf16>{{.*}})
//       CHECK: %[[A:.*]] = bufferization.to_tensor %[[A_BUF]]
//       CHECK: %[[B:.*]] = bufferization.to_tensor %[[B_BUF]]
//       CHECK: compute(%[[A]], %[[B]]) : (tensor<4x8xf16>, tensor<4x8xf16>) -> tensor<4xf16> {
//       CHECK: ^{{.*}}(%[[SEG0:[^:]+]]: tensor<4x8xf16>, %[[SEG1:[^:]+]]: tensor<4x8xf16>):
//       CHECK:   %[[R0:.*]] = reduce(%[[SEG0]]) <dimensions = [1], reduction_mode = <add>, compute_type = f32> : tensor<4x8xf16> -> tensor<4xf32>
//       CHECK:   %[[R1:.*]] = reduce(%[[SEG1]]) <dimensions = [1], reduction_mode = <add>, compute_type = f32> : tensor<4x8xf16> -> tensor<4xf32>
//       CHECK:   %[[SUM:.*]] = add %[[R0]], %[[R1]] : tensor<4xf32>
//       CHECK:   %[[OUT:.*]] = convert %[[SUM]] : tensor<4xf32> -> tensor<4xf16>
//       CHECK:   yield %[[OUT]] : tensor<4xf16>
nv_tensor_ir.graph @segmented_reduce_compute_type(
    %a: tensor<4x8xf16>, %b: tensor<4x8xf16>) -> tensor<4x1xf16> {
  %cat = concatenate %a, %b dimension = 1 : (tensor<4x8xf16>, tensor<4x8xf16>) -> tensor<4x16xf16>
  %red = reduce(%cat) <dimensions = [1], reduction_mode = <add>, compute_type = f32>
      : tensor<4x16xf16> -> tensor<4x1xf16>
  results %red : tensor<4x1xf16>
}

// -----

// A chain of reconvergent reductions, x <- x - broadcast(reduce(x)), is one
// computation. Its layouts are shared across layers, so the number of layout
// sources grows linearly with the chain length. Each reduction keeps its
// reduced dimension for the broadcast, so the computation has no reshape.
// CHECK-LABEL: func.func @reduction_chain_dispatch
// CHECK: nv_tensor_ir.compute
// CHECK-NOT: reshape
// CHECK-COUNT-48: reduce({{.+}}) <dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64x1xf32>
// CHECK-NOT: reshape
// CHECK: yield
// CHECK-NOT: nv_tensor_ir.compute
// STATS: (S) 197 num-layout-sources
nv_tensor_ir.graph @reduction_chain(%x0: tensor<64x128xf32>) -> tensor<64x128xf32> {
  %r0 = reduce(%x0)<dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64xf32>
  %e0 = reshape %r0 : tensor<64xf32> -> tensor<64x1xf32>
  %b0 = broadcast %e0 : tensor<64x1xf32> -> tensor<64x128xf32>
  %x1 = sub %x0, %b0 : tensor<64x128xf32>
  %r1 = reduce(%x1)<dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64xf32>
  %e1 = reshape %r1 : tensor<64xf32> -> tensor<64x1xf32>
  %b1 = broadcast %e1 : tensor<64x1xf32> -> tensor<64x128xf32>
  %x2 = sub %x1, %b1 : tensor<64x128xf32>
  %r2 = reduce(%x2)<dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64xf32>
  %e2 = reshape %r2 : tensor<64xf32> -> tensor<64x1xf32>
  %b2 = broadcast %e2 : tensor<64x1xf32> -> tensor<64x128xf32>
  %x3 = sub %x2, %b2 : tensor<64x128xf32>
  %r3 = reduce(%x3)<dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64xf32>
  %e3 = reshape %r3 : tensor<64xf32> -> tensor<64x1xf32>
  %b3 = broadcast %e3 : tensor<64x1xf32> -> tensor<64x128xf32>
  %x4 = sub %x3, %b3 : tensor<64x128xf32>
  %r4 = reduce(%x4)<dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64xf32>
  %e4 = reshape %r4 : tensor<64xf32> -> tensor<64x1xf32>
  %b4 = broadcast %e4 : tensor<64x1xf32> -> tensor<64x128xf32>
  %x5 = sub %x4, %b4 : tensor<64x128xf32>
  %r5 = reduce(%x5)<dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64xf32>
  %e5 = reshape %r5 : tensor<64xf32> -> tensor<64x1xf32>
  %b5 = broadcast %e5 : tensor<64x1xf32> -> tensor<64x128xf32>
  %x6 = sub %x5, %b5 : tensor<64x128xf32>
  %r6 = reduce(%x6)<dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64xf32>
  %e6 = reshape %r6 : tensor<64xf32> -> tensor<64x1xf32>
  %b6 = broadcast %e6 : tensor<64x1xf32> -> tensor<64x128xf32>
  %x7 = sub %x6, %b6 : tensor<64x128xf32>
  %r7 = reduce(%x7)<dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64xf32>
  %e7 = reshape %r7 : tensor<64xf32> -> tensor<64x1xf32>
  %b7 = broadcast %e7 : tensor<64x1xf32> -> tensor<64x128xf32>
  %x8 = sub %x7, %b7 : tensor<64x128xf32>
  %r8 = reduce(%x8)<dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64xf32>
  %e8 = reshape %r8 : tensor<64xf32> -> tensor<64x1xf32>
  %b8 = broadcast %e8 : tensor<64x1xf32> -> tensor<64x128xf32>
  %x9 = sub %x8, %b8 : tensor<64x128xf32>
  %r9 = reduce(%x9)<dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64xf32>
  %e9 = reshape %r9 : tensor<64xf32> -> tensor<64x1xf32>
  %b9 = broadcast %e9 : tensor<64x1xf32> -> tensor<64x128xf32>
  %x10 = sub %x9, %b9 : tensor<64x128xf32>
  %r10 = reduce(%x10)<dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64xf32>
  %e10 = reshape %r10 : tensor<64xf32> -> tensor<64x1xf32>
  %b10 = broadcast %e10 : tensor<64x1xf32> -> tensor<64x128xf32>
  %x11 = sub %x10, %b10 : tensor<64x128xf32>
  %r11 = reduce(%x11)<dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64xf32>
  %e11 = reshape %r11 : tensor<64xf32> -> tensor<64x1xf32>
  %b11 = broadcast %e11 : tensor<64x1xf32> -> tensor<64x128xf32>
  %x12 = sub %x11, %b11 : tensor<64x128xf32>
  %r12 = reduce(%x12)<dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64xf32>
  %e12 = reshape %r12 : tensor<64xf32> -> tensor<64x1xf32>
  %b12 = broadcast %e12 : tensor<64x1xf32> -> tensor<64x128xf32>
  %x13 = sub %x12, %b12 : tensor<64x128xf32>
  %r13 = reduce(%x13)<dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64xf32>
  %e13 = reshape %r13 : tensor<64xf32> -> tensor<64x1xf32>
  %b13 = broadcast %e13 : tensor<64x1xf32> -> tensor<64x128xf32>
  %x14 = sub %x13, %b13 : tensor<64x128xf32>
  %r14 = reduce(%x14)<dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64xf32>
  %e14 = reshape %r14 : tensor<64xf32> -> tensor<64x1xf32>
  %b14 = broadcast %e14 : tensor<64x1xf32> -> tensor<64x128xf32>
  %x15 = sub %x14, %b14 : tensor<64x128xf32>
  %r15 = reduce(%x15)<dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64xf32>
  %e15 = reshape %r15 : tensor<64xf32> -> tensor<64x1xf32>
  %b15 = broadcast %e15 : tensor<64x1xf32> -> tensor<64x128xf32>
  %x16 = sub %x15, %b15 : tensor<64x128xf32>
  %r16 = reduce(%x16)<dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64xf32>
  %e16 = reshape %r16 : tensor<64xf32> -> tensor<64x1xf32>
  %b16 = broadcast %e16 : tensor<64x1xf32> -> tensor<64x128xf32>
  %x17 = sub %x16, %b16 : tensor<64x128xf32>
  %r17 = reduce(%x17)<dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64xf32>
  %e17 = reshape %r17 : tensor<64xf32> -> tensor<64x1xf32>
  %b17 = broadcast %e17 : tensor<64x1xf32> -> tensor<64x128xf32>
  %x18 = sub %x17, %b17 : tensor<64x128xf32>
  %r18 = reduce(%x18)<dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64xf32>
  %e18 = reshape %r18 : tensor<64xf32> -> tensor<64x1xf32>
  %b18 = broadcast %e18 : tensor<64x1xf32> -> tensor<64x128xf32>
  %x19 = sub %x18, %b18 : tensor<64x128xf32>
  %r19 = reduce(%x19)<dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64xf32>
  %e19 = reshape %r19 : tensor<64xf32> -> tensor<64x1xf32>
  %b19 = broadcast %e19 : tensor<64x1xf32> -> tensor<64x128xf32>
  %x20 = sub %x19, %b19 : tensor<64x128xf32>
  %r20 = reduce(%x20)<dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64xf32>
  %e20 = reshape %r20 : tensor<64xf32> -> tensor<64x1xf32>
  %b20 = broadcast %e20 : tensor<64x1xf32> -> tensor<64x128xf32>
  %x21 = sub %x20, %b20 : tensor<64x128xf32>
  %r21 = reduce(%x21)<dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64xf32>
  %e21 = reshape %r21 : tensor<64xf32> -> tensor<64x1xf32>
  %b21 = broadcast %e21 : tensor<64x1xf32> -> tensor<64x128xf32>
  %x22 = sub %x21, %b21 : tensor<64x128xf32>
  %r22 = reduce(%x22)<dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64xf32>
  %e22 = reshape %r22 : tensor<64xf32> -> tensor<64x1xf32>
  %b22 = broadcast %e22 : tensor<64x1xf32> -> tensor<64x128xf32>
  %x23 = sub %x22, %b22 : tensor<64x128xf32>
  %r23 = reduce(%x23)<dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64xf32>
  %e23 = reshape %r23 : tensor<64xf32> -> tensor<64x1xf32>
  %b23 = broadcast %e23 : tensor<64x1xf32> -> tensor<64x128xf32>
  %x24 = sub %x23, %b23 : tensor<64x128xf32>
  %r24 = reduce(%x24)<dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64xf32>
  %e24 = reshape %r24 : tensor<64xf32> -> tensor<64x1xf32>
  %b24 = broadcast %e24 : tensor<64x1xf32> -> tensor<64x128xf32>
  %x25 = sub %x24, %b24 : tensor<64x128xf32>
  %r25 = reduce(%x25)<dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64xf32>
  %e25 = reshape %r25 : tensor<64xf32> -> tensor<64x1xf32>
  %b25 = broadcast %e25 : tensor<64x1xf32> -> tensor<64x128xf32>
  %x26 = sub %x25, %b25 : tensor<64x128xf32>
  %r26 = reduce(%x26)<dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64xf32>
  %e26 = reshape %r26 : tensor<64xf32> -> tensor<64x1xf32>
  %b26 = broadcast %e26 : tensor<64x1xf32> -> tensor<64x128xf32>
  %x27 = sub %x26, %b26 : tensor<64x128xf32>
  %r27 = reduce(%x27)<dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64xf32>
  %e27 = reshape %r27 : tensor<64xf32> -> tensor<64x1xf32>
  %b27 = broadcast %e27 : tensor<64x1xf32> -> tensor<64x128xf32>
  %x28 = sub %x27, %b27 : tensor<64x128xf32>
  %r28 = reduce(%x28)<dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64xf32>
  %e28 = reshape %r28 : tensor<64xf32> -> tensor<64x1xf32>
  %b28 = broadcast %e28 : tensor<64x1xf32> -> tensor<64x128xf32>
  %x29 = sub %x28, %b28 : tensor<64x128xf32>
  %r29 = reduce(%x29)<dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64xf32>
  %e29 = reshape %r29 : tensor<64xf32> -> tensor<64x1xf32>
  %b29 = broadcast %e29 : tensor<64x1xf32> -> tensor<64x128xf32>
  %x30 = sub %x29, %b29 : tensor<64x128xf32>
  %r30 = reduce(%x30)<dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64xf32>
  %e30 = reshape %r30 : tensor<64xf32> -> tensor<64x1xf32>
  %b30 = broadcast %e30 : tensor<64x1xf32> -> tensor<64x128xf32>
  %x31 = sub %x30, %b30 : tensor<64x128xf32>
  %r31 = reduce(%x31)<dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64xf32>
  %e31 = reshape %r31 : tensor<64xf32> -> tensor<64x1xf32>
  %b31 = broadcast %e31 : tensor<64x1xf32> -> tensor<64x128xf32>
  %x32 = sub %x31, %b31 : tensor<64x128xf32>
  %r32 = reduce(%x32)<dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64xf32>
  %e32 = reshape %r32 : tensor<64xf32> -> tensor<64x1xf32>
  %b32 = broadcast %e32 : tensor<64x1xf32> -> tensor<64x128xf32>
  %x33 = sub %x32, %b32 : tensor<64x128xf32>
  %r33 = reduce(%x33)<dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64xf32>
  %e33 = reshape %r33 : tensor<64xf32> -> tensor<64x1xf32>
  %b33 = broadcast %e33 : tensor<64x1xf32> -> tensor<64x128xf32>
  %x34 = sub %x33, %b33 : tensor<64x128xf32>
  %r34 = reduce(%x34)<dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64xf32>
  %e34 = reshape %r34 : tensor<64xf32> -> tensor<64x1xf32>
  %b34 = broadcast %e34 : tensor<64x1xf32> -> tensor<64x128xf32>
  %x35 = sub %x34, %b34 : tensor<64x128xf32>
  %r35 = reduce(%x35)<dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64xf32>
  %e35 = reshape %r35 : tensor<64xf32> -> tensor<64x1xf32>
  %b35 = broadcast %e35 : tensor<64x1xf32> -> tensor<64x128xf32>
  %x36 = sub %x35, %b35 : tensor<64x128xf32>
  %r36 = reduce(%x36)<dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64xf32>
  %e36 = reshape %r36 : tensor<64xf32> -> tensor<64x1xf32>
  %b36 = broadcast %e36 : tensor<64x1xf32> -> tensor<64x128xf32>
  %x37 = sub %x36, %b36 : tensor<64x128xf32>
  %r37 = reduce(%x37)<dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64xf32>
  %e37 = reshape %r37 : tensor<64xf32> -> tensor<64x1xf32>
  %b37 = broadcast %e37 : tensor<64x1xf32> -> tensor<64x128xf32>
  %x38 = sub %x37, %b37 : tensor<64x128xf32>
  %r38 = reduce(%x38)<dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64xf32>
  %e38 = reshape %r38 : tensor<64xf32> -> tensor<64x1xf32>
  %b38 = broadcast %e38 : tensor<64x1xf32> -> tensor<64x128xf32>
  %x39 = sub %x38, %b38 : tensor<64x128xf32>
  %r39 = reduce(%x39)<dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64xf32>
  %e39 = reshape %r39 : tensor<64xf32> -> tensor<64x1xf32>
  %b39 = broadcast %e39 : tensor<64x1xf32> -> tensor<64x128xf32>
  %x40 = sub %x39, %b39 : tensor<64x128xf32>
  %r40 = reduce(%x40)<dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64xf32>
  %e40 = reshape %r40 : tensor<64xf32> -> tensor<64x1xf32>
  %b40 = broadcast %e40 : tensor<64x1xf32> -> tensor<64x128xf32>
  %x41 = sub %x40, %b40 : tensor<64x128xf32>
  %r41 = reduce(%x41)<dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64xf32>
  %e41 = reshape %r41 : tensor<64xf32> -> tensor<64x1xf32>
  %b41 = broadcast %e41 : tensor<64x1xf32> -> tensor<64x128xf32>
  %x42 = sub %x41, %b41 : tensor<64x128xf32>
  %r42 = reduce(%x42)<dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64xf32>
  %e42 = reshape %r42 : tensor<64xf32> -> tensor<64x1xf32>
  %b42 = broadcast %e42 : tensor<64x1xf32> -> tensor<64x128xf32>
  %x43 = sub %x42, %b42 : tensor<64x128xf32>
  %r43 = reduce(%x43)<dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64xf32>
  %e43 = reshape %r43 : tensor<64xf32> -> tensor<64x1xf32>
  %b43 = broadcast %e43 : tensor<64x1xf32> -> tensor<64x128xf32>
  %x44 = sub %x43, %b43 : tensor<64x128xf32>
  %r44 = reduce(%x44)<dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64xf32>
  %e44 = reshape %r44 : tensor<64xf32> -> tensor<64x1xf32>
  %b44 = broadcast %e44 : tensor<64x1xf32> -> tensor<64x128xf32>
  %x45 = sub %x44, %b44 : tensor<64x128xf32>
  %r45 = reduce(%x45)<dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64xf32>
  %e45 = reshape %r45 : tensor<64xf32> -> tensor<64x1xf32>
  %b45 = broadcast %e45 : tensor<64x1xf32> -> tensor<64x128xf32>
  %x46 = sub %x45, %b45 : tensor<64x128xf32>
  %r46 = reduce(%x46)<dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64xf32>
  %e46 = reshape %r46 : tensor<64xf32> -> tensor<64x1xf32>
  %b46 = broadcast %e46 : tensor<64x1xf32> -> tensor<64x128xf32>
  %x47 = sub %x46, %b46 : tensor<64x128xf32>
  %r47 = reduce(%x47)<dimensions = [1], reduction_mode = <add>> : tensor<64x128xf32> -> tensor<64xf32>
  %e47 = reshape %r47 : tensor<64xf32> -> tensor<64x1xf32>
  %b47 = broadcast %e47 : tensor<64x1xf32> -> tensor<64x128xf32>
  %x48 = sub %x47, %b47 : tensor<64x128xf32>
  results %x48 : tensor<64x128xf32>
}
