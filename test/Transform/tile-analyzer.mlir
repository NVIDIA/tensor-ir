// RUN: tensor_ir-opt -tir-decompose-reshape -tir-bufferize -tir-normalize \
// RUN:   "-tile-analyzer=max-candidates=8" -mlir-print-local-scope \
// RUN:   -split-input-file %s | FileCheck %s --check-prefix=CANDIDATES
// RUN: tensor_ir-opt -tir-decompose-reshape -tir-bufferize -tir-normalize -tile-analyzer \
// RUN:   -mlir-print-local-scope -split-input-file %s | FileCheck %s \
// RUN:   --check-prefix=DEFAULT

//===----------------------------------------------------------------------===//
// Single-source pointwise: contiguous 1D
//===----------------------------------------------------------------------===//

// CANDIDATES-LABEL: func.func @pw_1d_contiguous_dispatch
// CANDIDATES: compute({{.*}}) <tile_candidates = [array<i32: 2048>, array<i32: 4096>, array<i32: 8192>, array<i32: 1024>, array<i32: 512>, array<i32: 256>, array<i32: 128>, array<i32: 64>]>

// DEFAULT-LABEL: func.func @pw_1d_contiguous_dispatch
// DEFAULT-NOT: tile_candidates
// DEFAULT: compute({{.*}}) <tile_candidates = [array<i32: 2048>]>

nv_tensor_ir.graph @pw_1d_contiguous(%in: tensor<1048576xf32>) -> (tensor<1048576xf32>) {
    %out = abs %in : tensor<1048576xf32>
    results %out : tensor<1048576xf32>
}

// -----

//===----------------------------------------------------------------------===//
// Single-source pointwise: 2D row-major (gets normalized to 1D contiguous)
//===----------------------------------------------------------------------===//

// CANDIDATES-LABEL: func.func @pw_2d_row_major_dispatch
// CANDIDATES: compute({{.*}}) <tile_candidates = [array<i32: 64, 32>, array<i32: 128, 16>, array<i32: 256, 8>, array<i32: 512, 4>, array<i32: 64, 64>, array<i32: 128, 32>, array<i32: 256, 16>, array<i32: 512, 8>]>

// DEFAULT-LABEL: func.func @pw_2d_row_major_dispatch
// DEFAULT: compute({{.*}}) <tile_candidates = [array<i32: 64, 32>]>

nv_tensor_ir.graph @pw_2d_row_major(%in: tensor<512x1024xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 512]>}) -> (tensor<512x1024xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 512]>}) {
    %out = abs %in : tensor<512x1024xf32>
    results %out : tensor<512x1024xf32>
}

// -----

//===----------------------------------------------------------------------===//
// Composite source: two inputs with same layout (binary add)
//===----------------------------------------------------------------------===//

// CANDIDATES-LABEL: func.func @pw_binary_add_dispatch
// CANDIDATES: compute({{.*}}) <tile_candidates = [array<i32: 32, 64>, array<i32: 64, 32>, array<i32: 128, 16>, array<i32: 256, 8>, array<i32: 32, 32>, array<i32: 64, 16>, array<i32: 128, 8>, array<i32: 256, 4>]>

// DEFAULT-LABEL: func.func @pw_binary_add_dispatch
// DEFAULT: compute({{.*}}) <tile_candidates = [array<i32: 32, 64>]>

nv_tensor_ir.graph @pw_binary_add(%a: tensor<256x1024xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 256]>},
                                   %b: tensor<256x1024xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 256]>}) -> (tensor<256x1024xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 256]>}) {
    %out = add %a, %b : tensor<256x1024xf32>
    results %out : tensor<256x1024xf32>
}

// -----

//===----------------------------------------------------------------------===//
// Composite source: different strides (add with transpose)
// Normalization preserves 2D shape since strides differ.
//===----------------------------------------------------------------------===//

// CANDIDATES-LABEL: func.func @pw_add_with_transpose_dispatch
// CANDIDATES: compute({{.*}}) <tile_candidates = [array<i32: 128, 16>, array<i32: 64, 32>, array<i32: 256, 8>, array<i32: 32, 64>, array<i32: 32, 32>, array<i32: 32, 128>, array<i32: 64, 16>, array<i32: 512, 4>]>

// DEFAULT-LABEL: func.func @pw_add_with_transpose_dispatch
// DEFAULT: compute({{.*}}) <tile_candidates = [array<i32: 128, 16>]>

nv_tensor_ir.graph @pw_add_with_transpose(%in: tensor<512x512xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 512]>}) -> (tensor<512x512xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 512]>}) {
    %transposed = transpose %in permutation = [1, 0] : tensor<512x512xf32> -> tensor<512x512xf32>
    %out = add %in, %transposed : tensor<512x512xf32>
    results %out : tensor<512x512xf32>
}

// -----

//===----------------------------------------------------------------------===//
// Small tensor (< 100K elements)
//===----------------------------------------------------------------------===//

// CANDIDATES-LABEL: func.func @pw_small_tensor_dispatch
// CANDIDATES: compute({{.*}}) <tile_candidates = [array<i32: 32, 2>, array<i32: 64, 1>, array<i32: 32, 1>, array<i32: 16, 4>, array<i32: 32, 4>, array<i32: 64, 2>, array<i32: 8, 8>, array<i32: 16, 2>]>

// DEFAULT-LABEL: func.func @pw_small_tensor_dispatch
// DEFAULT: compute({{.*}}) <tile_candidates = [array<i32: 32, 2>]>

nv_tensor_ir.graph @pw_small_tensor(%in: tensor<64x128xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 64]>}) -> (tensor<64x128xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 64]>}) {
    %out = abs %in : tensor<64x128xf32>
    results %out : tensor<64x128xf32>
}

// -----

//===----------------------------------------------------------------------===//
// Different element type: f16 (cacheLineElems = 128/2 = 64)
//===----------------------------------------------------------------------===//

// CANDIDATES-LABEL: func.func @pw_f16_dispatch
// CANDIDATES: compute({{.*}}) <tile_candidates = [array<i32: 64, 32>, array<i32: 128, 16>, array<i32: 256, 8>, array<i32: 512, 4>, array<i32: 64, 64>, array<i32: 128, 32>, array<i32: 256, 16>, array<i32: 512, 8>]>

// DEFAULT-LABEL: func.func @pw_f16_dispatch
// DEFAULT: compute({{.*}}) <tile_candidates = [array<i32: 64, 32>]>

nv_tensor_ir.graph @pw_f16(%in: tensor<512x1024xf16> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 512]>}) -> (tensor<512x1024xf16> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 512]>}) {
    %out = abs %in : tensor<512x1024xf16>
    results %out : tensor<512x1024xf16>
}

// -----

//===----------------------------------------------------------------------===//
// Three inputs: composite with three sources
//===----------------------------------------------------------------------===//

// CANDIDATES-LABEL: func.func @pw_three_inputs_dispatch
// CANDIDATES: compute({{.*}}) <tile_candidates = [array<i32: 32, 64>, array<i32: 64, 32>, array<i32: 128, 16>, array<i32: 256, 8>, array<i32: 32, 32>, array<i32: 64, 16>, array<i32: 128, 8>, array<i32: 256, 4>]>

// DEFAULT-LABEL: func.func @pw_three_inputs_dispatch
// DEFAULT: compute({{.*}}) <tile_candidates = [array<i32: 32, 64>]>

nv_tensor_ir.graph @pw_three_inputs(%a: tensor<256x1024xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 256]>},
                                     %b: tensor<256x1024xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 256]>},
                                     %c: tensor<256x1024xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 256]>}) -> (tensor<256x1024xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 256]>}) {
    %ab = add %a, %b : tensor<256x1024xf32>
    %out = add %ab, %c : tensor<256x1024xf32>
    results %out : tensor<256x1024xf32>
}

// -----

//===----------------------------------------------------------------------===//
// Broadcast: iteration space has zero-stride dim (2D preserved)
//===----------------------------------------------------------------------===//

// CANDIDATES-LABEL: func.func @pw_broadcast_dispatch
// CANDIDATES: compute({{.*}}) <tile_candidates = [array<i32: 32, 64>, array<i32: 64, 32>, array<i32: 32, 32>, array<i32: 16, 128>, array<i32: 128, 16>, array<i32: 32, 128>, array<i32: 8, 256>, array<i32: 256, 8>]>

// DEFAULT-LABEL: func.func @pw_broadcast_dispatch
// DEFAULT: compute({{.*}}) <tile_candidates = [array<i32: 32, 64>]>

nv_tensor_ir.graph @pw_broadcast(%in: tensor<1x1024xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1024, 1]>}) -> (tensor<256x1024xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 256]>}) {
    %out = broadcast %in : tensor<1x1024xf32> -> tensor<256x1024xf32>
    results %out : tensor<256x1024xf32>
}

// -----

//===----------------------------------------------------------------------===//
// Concat: each operand forms a computation with its own tile candidates
//===----------------------------------------------------------------------===//

// CANDIDATES-LABEL: func.func @concat_direct_dispatch
// CANDIDATES-COUNT-2: compute({{.*}}) <tile_candidates = [array<i32: 32, 16>, array<i32: 64, 8>, array<i32: 128, 4>, array<i32: 256, 2>, array<i32: 32, 8>, array<i32: 64, 4>, array<i32: 128, 2>, array<i32: 256, 1>]>

// DEFAULT-LABEL: func.func @concat_direct_dispatch
// DEFAULT-COUNT-2: compute({{.*}}) <tile_candidates = [array<i32: 32, 16>]>

nv_tensor_ir.graph @concat_direct(%a: tensor<256x512xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 256]>},
                                   %b: tensor<256x512xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 256]>}) -> (tensor<256x1024xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 256]>}) {
    %out = concatenate %a, %b dimension = 1
        : (tensor<256x512xf32>, tensor<256x512xf32>) -> tensor<256x1024xf32>
    results %out : tensor<256x1024xf32>
}

// -----

//===----------------------------------------------------------------------===//
// Concat feeding a pointwise operation
//===----------------------------------------------------------------------===//

// CANDIDATES-LABEL: func.func @concat_in_composite_dispatch
// CANDIDATES-COUNT-2: compute({{.*}}) <tile_candidates = [array<i32: 32, 16>, array<i32: 64, 8>, array<i32: 128, 4>, array<i32: 256, 2>, array<i32: 32, 8>, array<i32: 64, 4>, array<i32: 128, 2>, array<i32: 256, 1>]>

// DEFAULT-LABEL: func.func @concat_in_composite_dispatch
// DEFAULT-COUNT-2: compute({{.*}}) <tile_candidates = [array<i32: 32, 16>]>

nv_tensor_ir.graph @concat_in_composite(%a: tensor<256x512xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 256]>},
                                         %b: tensor<256x512xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 256]>},
                                         %c: tensor<256x1024xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 256]>}) -> (tensor<256x1024xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 256]>}) {
    %cat = concatenate %a, %b dimension = 1
        : (tensor<256x512xf32>, tensor<256x512xf32>) -> tensor<256x1024xf32>
    %out = add %cat, %c : tensor<256x1024xf32>
    results %out : tensor<256x1024xf32>
}

// -----

//===----------------------------------------------------------------------===//
// Iteration space with non-power-of-2 dims: tile sizes may round each dim up
// to the next power of 2, so the generator tracks produce valid candidates.
//===----------------------------------------------------------------------===//

// CANDIDATES-LABEL: func.func @reshape_npow2_dispatch
// CANDIDATES: compute({{.*}}) <tile_candidates = [array<i32: 4, 1, 8>, array<i32: 2, 2, 8>, array<i32: 1, 4, 8>, array<i32: 4, 2, 4>, array<i32: 4, 4, 2>, array<i32: 4, 4, 1>]>

// DEFAULT-LABEL: func.func @reshape_npow2_dispatch
// DEFAULT: compute({{.*}}) <tile_candidates = [array<i32: 4, 1, 8>]>

nv_tensor_ir.graph @reshape_npow2(
    %in: tensor<3x4x5xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 3, 12], alignment = 16>}
) -> (tensor<6x10xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [10, 1], alignment = 16>}) {
    %0 = reshape %in : tensor<3x4x5xf32> -> tensor<6x10xf32>
    results %0 : tensor<6x10xf32>
}

// -----

//===----------------------------------------------------------------------===//
// Fallback (1D, large): verify that the conservative path still produces a
// non-empty candidate list.
//===----------------------------------------------------------------------===//

// DEFAULT-LABEL: func.func @fallback_1d_dispatch
// DEFAULT: compute({{.*}}) <tile_candidates

nv_tensor_ir.graph @fallback_1d(%in: tensor<1048576xf32>) -> (tensor<1048576xf32>) {
    %out = abs %in : tensor<1048576xf32>
    results %out : tensor<1048576xf32>
}

// -----

//===----------------------------------------------------------------------===//
// Iota (synthetic source, no memory traffic)
//===----------------------------------------------------------------------===//

// CANDIDATES-LABEL: func.func @iota_only_dispatch
// CANDIDATES: compute({{.*}}) <tile_candidates

// DEFAULT-LABEL: func.func @iota_only_dispatch
// DEFAULT: compute({{.*}}) <tile_candidates

nv_tensor_ir.graph @iota_only() -> tensor<4096xf32> {
    %out = iota dimension = 0 : tensor<4096xf32>
    results %out : tensor<4096xf32>
}

// -----

// CANDIDATES-LABEL: func.func @iota_add_input_dispatch
// CANDIDATES: compute({{.*}}) <tile_candidates

// DEFAULT-LABEL: func.func @iota_add_input_dispatch
// DEFAULT: compute({{.*}}) <tile_candidates

nv_tensor_ir.graph @iota_add_input(%in: tensor<256x1024xf32>) -> tensor<256x1024xf32> {
    %idx = iota dimension = 0 : tensor<256x1024xf32>
    %out = add %in, %idx : tensor<256x1024xf32>
    results %out : tensor<256x1024xf32>
}
