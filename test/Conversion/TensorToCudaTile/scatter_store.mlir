// RUN: tensor_ir-opt %s -convert-tensor-to-cuda-tile -split-input-file | FileCheck %s

// A scatter store advances the origin of the memref, broadcast to the tile
// shape, by the offsets and stores through the pointers with the mask. It is
// ordered after the store before it, which writes the same memory: token
// ordered operations are not ordered by their position in the program.
module @ordered_module {
  gpu.module @kernels {
  func.func @ordered(%input: memref<16xf32>, %indices: memref<4xsi64>,
                     %output: memref<16xf32>) attributes {gpu.kernel} {
    %c0 = arith.constant 0 : index
    %copy = nv_tensor_ir.load %input tile_indices [%c0], alignment 4
        : memref<16xf32> to tensor<16xf32>
    nv_tensor_ir.store %copy, %output tile_indices [%c0], alignment 4
        : tensor<16xf32>, memref<16xf32>
    %offsets = nv_tensor_ir.load %indices tile_indices [%c0], alignment 8
        : memref<4xsi64> to tensor<4xsi64>
    %values = nv_tensor_ir.constant dense<1.0> : tensor<4xf32>
    %mask = nv_tensor_ir.constant dense<true> : tensor<4xi1>
    nv_tensor_ir.scatter_store %values, %output[%offsets] mask %mask
        : tensor<4xf32>, memref<16xf32>, tensor<4xsi64>, tensor<4xi1>
    return
  }
  }
}

// CHECK-LABEL: entry @ordered(
//  CHECK-SAME: %{{[^:]+}}: tile<ptr<f32>>, %{{[^:]+}}: tile<ptr<i64>>, %[[OUTPUT:[^:]+]]: tile<ptr<f32>>)
//       CHECK: %[[COPIED:.+]] = store_view_tko weak
//       CHECK: %[[OFFSETS:[^,]+]], %{{.+}} = load_view_tko {{.*}} -> tile<4xi64>
//       CHECK: %[[VALUES:.+]] = constant <f32: 1.000000e+00> : tile<4xf32>
//       CHECK: %[[MASK:.+]] = constant <i1: true> : tile<4xi1>
//       CHECK: %[[UNIT:.+]] = reshape %[[OUTPUT]] : tile<ptr<f32>> -> tile<1xptr<f32>>
//       CHECK: %[[BASES:.+]] = broadcast %[[UNIT]] : tile<1xptr<f32>> -> tile<4xptr<f32>>
//       CHECK: %[[POINTERS:.+]] = offset %[[BASES]], %[[OFFSETS]]
//       CHECK: store_ptr_tko weak %[[POINTERS]], %[[VALUES]], %[[MASK]] token=%[[COPIED]] : tile<4xptr<f32>>, tile<4xf32>, tile<4xi1> -> token

// -----

// The tokens of several preceding stores are joined.
module @joined_module {
  gpu.module @kernels {
  func.func @joined(%input: memref<16xf32>, %indices: memref<4xsi64>,
                    %first: memref<16xf32>, %second: memref<16xf32>)
      attributes {gpu.kernel} {
    %c0 = arith.constant 0 : index
    %copy = nv_tensor_ir.load %input tile_indices [%c0], alignment 4
        : memref<16xf32> to tensor<16xf32>
    nv_tensor_ir.store %copy, %first tile_indices [%c0], alignment 4
        : tensor<16xf32>, memref<16xf32>
    nv_tensor_ir.store %copy, %second tile_indices [%c0], alignment 4
        : tensor<16xf32>, memref<16xf32>
    %offsets = nv_tensor_ir.load %indices tile_indices [%c0], alignment 8
        : memref<4xsi64> to tensor<4xsi64>
    %values = nv_tensor_ir.constant dense<1.0> : tensor<4xf32>
    nv_tensor_ir.scatter_store %values, %second[%offsets]
        : tensor<4xf32>, memref<16xf32>, tensor<4xsi64>
    return
  }
  }
}

// CHECK-LABEL: entry @joined(
//       CHECK: %[[FIRST:.+]] = store_view_tko weak
//       CHECK: %[[SECOND:.+]] = store_view_tko weak
//       CHECK: %[[JOINED:.+]] = join_tokens %[[FIRST]], %[[SECOND]] : token
//       CHECK: store_ptr_tko weak %{{.+}}, %{{.+}} token=%[[JOINED]] : tile<4xptr<f32>>, tile<4xf32> -> token

// -----

// A scatter follows the previous scatter and the stores after it, not the
// stores before the previous scatter, which its token already follows.
module @chained_module {
  gpu.module @kernels {
  func.func @chained(%input: memref<16xf32>, %indices: memref<4xsi64>,
                     %output: memref<16xf32>) attributes {gpu.kernel} {
    %c0 = arith.constant 0 : index
    %copy = nv_tensor_ir.load %input tile_indices [%c0], alignment 4
        : memref<16xf32> to tensor<16xf32>
    nv_tensor_ir.store %copy, %output tile_indices [%c0], alignment 4
        : tensor<16xf32>, memref<16xf32>
    %offsets = nv_tensor_ir.load %indices tile_indices [%c0], alignment 8
        : memref<4xsi64> to tensor<4xsi64>
    %values = nv_tensor_ir.constant dense<1.0> : tensor<4xf32>
    nv_tensor_ir.scatter_store %values, %output[%offsets]
        : tensor<4xf32>, memref<16xf32>, tensor<4xsi64>
    nv_tensor_ir.store %copy, %output tile_indices [%c0], alignment 4
        : tensor<16xf32>, memref<16xf32>
    nv_tensor_ir.scatter_store %values, %output[%offsets]
        : tensor<4xf32>, memref<16xf32>, tensor<4xsi64>
    nv_tensor_ir.scatter_store %values, %output[%offsets]
        : tensor<4xf32>, memref<16xf32>, tensor<4xsi64>
    return
  }
  }
}

// CHECK-LABEL: entry @chained(
//       CHECK: %[[STORE0:.+]] = store_view_tko weak
//       CHECK: %[[SCATTER0:.+]] = store_ptr_tko weak %{{.+}}, %{{.+}} token=%[[STORE0]] :
//       CHECK: %[[STORE1:.+]] = store_view_tko weak
//       CHECK: %[[JOINED:.+]] = join_tokens %[[SCATTER0]], %[[STORE1]] : token
//       CHECK: %[[SCATTER1:.+]] = store_ptr_tko weak %{{.+}}, %{{.+}} token=%[[JOINED]] :
//       CHECK: store_ptr_tko weak %{{.+}}, %{{.+}} token=%[[SCATTER1]] :
