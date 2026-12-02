// RUN: tensor_ir-opt %s -convert-tensor-to-cuda-tile -split-input-file | FileCheck %s

// A gather load advances the origin of the memref, broadcast to the tile
// shape, by the offsets and loads through the pointers with the mask and the
// padding value.
module @masked_module {
  gpu.module @kernels {
  func.func @masked(%table: memref<16x4xf32>, %indices: memref<2x4xsi64>,
                    %output: memref<2x4xf32>) attributes {gpu.kernel} {
    %c0 = arith.constant 0 : index
    %offsets = nv_tensor_ir.load %indices tile_indices [%c0, %c0], alignment 8
        : memref<2x4xsi64> to tensor<2x4xsi64>
    %mask = nv_tensor_ir.constant dense<true> : tensor<2x4xi1>
    %tile = nv_tensor_ir.gather_load %table[%offsets] mask %mask padding <zero>
        : memref<16x4xf32>, tensor<2x4xsi64>, tensor<2x4xi1> to tensor<2x4xf32>
    nv_tensor_ir.store %tile, %output tile_indices [%c0, %c0], alignment 4
        : tensor<2x4xf32>, memref<2x4xf32>
    return
  }
  }
}

// CHECK-LABEL: entry @masked(
//  CHECK-SAME: %[[TABLE:[^:]+]]: tile<ptr<f32>>
//       CHECK: %[[OFFSETS:[^,]+]], %{{.+}} = load_view_tko {{.*}} -> tile<2x4xi64>
//       CHECK: %[[MASK:.+]] = constant <i1: true> : tile<2x4xi1>
//       CHECK: %[[UNIT:.+]] = reshape %[[TABLE]] : tile<ptr<f32>> -> tile<1x1xptr<f32>>
//       CHECK: %[[BASES:.+]] = broadcast %[[UNIT]] : tile<1x1xptr<f32>> -> tile<2x4xptr<f32>>
//       CHECK: %[[POINTERS:.+]] = offset %[[BASES]], %[[OFFSETS]] : tile<2x4xptr<f32>>, tile<2x4xi64> -> tile<2x4xptr<f32>>
//       CHECK: %[[ZERO:.+]] = constant <f32: 0.000000e+00> : tile<2x4xf32>
//       CHECK: %[[TILE:[^,]+]], %{{.+}} = load_ptr_tko weak %[[POINTERS]], %[[MASK]], %[[ZERO]] : tile<2x4xptr<f32>>, tile<2x4xi1>, tile<2x4xf32> -> tile<2x4xf32>, token
//       CHECK: store_view_tko weak %[[TILE]]

// -----

// Without a mask and padding, every element is loaded. A memref offset
// advances the origin first.
module @unmasked_module {
  gpu.module @kernels {
  func.func @unmasked(%table: memref<8xf16, strided<[1], offset: 3>>,
                      %indices: memref<4xsi32>, %output: memref<4xf16>)
      attributes {gpu.kernel} {
    %c0 = arith.constant 0 : index
    %offsets = nv_tensor_ir.load %indices tile_indices [%c0], alignment 4
        : memref<4xsi32> to tensor<4xsi32>
    %tile = nv_tensor_ir.gather_load %table[%offsets]
        : memref<8xf16, strided<[1], offset: 3>>, tensor<4xsi32> to tensor<4xf16>
    nv_tensor_ir.store %tile, %output tile_indices [%c0], alignment 2
        : tensor<4xf16>, memref<4xf16>
    return
  }
  }
}

// CHECK-LABEL: entry @unmasked(
//  CHECK-SAME: %[[TABLE:[^:]+]]: tile<ptr<f16>>
//       CHECK: %[[OFFSETS:[^,]+]], %{{.+}} = load_view_tko {{.*}} -> tile<4xi32>
//       CHECK: %[[THREE:.+]] = constant <i32: 3>
//       CHECK: %[[ORIGIN:.+]] = offset %[[TABLE]], %[[THREE]]
//       CHECK: %[[UNIT:.+]] = reshape %[[ORIGIN]] : tile<ptr<f16>> -> tile<1xptr<f16>>
//       CHECK: %[[BASES:.+]] = broadcast %[[UNIT]] : tile<1xptr<f16>> -> tile<4xptr<f16>>
//       CHECK: %[[POINTERS:.+]] = offset %[[BASES]], %[[OFFSETS]]
//       CHECK: %[[TILE:[^,]+]], %{{.+}} = load_ptr_tko weak %[[POINTERS]] : tile<4xptr<f16>> -> tile<4xf16>, token
//       CHECK: store_view_tko weak %[[TILE]]
