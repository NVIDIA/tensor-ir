// RUN: tensor_ir-opt %s \
// RUN:   --pass-pipeline='builtin.module(tir-bufferize,func.func(tir-normalize,tile-selection,tir-form-grid))' \
// RUN:   --split-input-file --verify-diagnostics

// expected-error @below {{No tile shape source available}}
nv_tensor_ir.graph @missing_tile(%input: tensor<16xf32>) -> tensor<16xf32> {
  %result = cos %input : tensor<16xf32>
  results %result : tensor<16xf32>
}

// -----

// expected-error @below {{tile shape [2, 1] partitions result-projected iteration-space dimension 1; expected tile size of at least 8}}
nv_tensor_ir.graph @projected_result_tile(%input: tensor<4x8xf32>)
    -> (tensor<4x8xf32>, tensor<4x1xf32>)
    attributes {tile_size = array<i32: 2, 1>} {
  %result = reduce(%input)<dimensions = [1], reduction_mode = <add>>
      : tensor<4x8xf32> -> tensor<4x1xf32>
  results %input, %result : tensor<4x8xf32>, tensor<4x1xf32>
}

// -----

func.func @duplicate_result_destination(%out0: memref<4xf32>, %out1: memref<4xf32>)
    attributes {nv_tensor_ir.bufferized_program} {
  // expected-error @below {{expects result #0 to materialize into a buffer view}}
  %res = nv_tensor_ir.compute() <tile_size = [4]> : () -> tensor<4xf32> {
    %s = nv_tensor_ir.constant dense<1.0> : tensor<4xf32>
    nv_tensor_ir.yield %s : tensor<4xf32>
  }
  bufferization.materialize_in_destination %res in writable %out0
      : (tensor<4xf32>, memref<4xf32>) -> ()
  bufferization.materialize_in_destination %res in writable %out1
      : (tensor<4xf32>, memref<4xf32>) -> ()
  return
}
