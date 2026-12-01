// RUN: tensor_ir-opt %s -convert-tensor-to-cuda-tile -split-input-file | FileCheck %s

// Verify lowering of bitcast. CUDA Tile integers are signless, so a bitcast
// between a float and an integer becomes cuda_tile.bitcast, and one between
// integers of different signedness keeps the tile.

module @float_to_int_module {
  gpu.module @kernels {
  func.func @float_to_int(%input: memref<128xf32>, %output: memref<128xsi32>)
      attributes {gpu.kernel} {
    %c0 = arith.constant 0 : index
    %tile = nv_tensor_ir.load %input tile_indices [%c0], alignment 4
        : memref<128xf32> to tensor<128xf32>
    %bits = nv_tensor_ir.bitcast %tile : tensor<128xf32> -> tensor<128xsi32>
    nv_tensor_ir.store %bits, %output tile_indices [%c0], alignment 4
        : tensor<128xsi32>, memref<128xsi32>
    return
  }
  }
}

// CHECK-LABEL: entry @float_to_int(
//  CHECK-SAME: %[[IN_PTR:[^:]+]]: tile<ptr<f32>>, %[[OUT_PTR:[^:]+]]: tile<ptr<i32>>)
//       CHECK: %[[IN_VIEW:.+]] = make_tensor_view %[[IN_PTR]]
//       CHECK: %[[IN_PART:.+]] = make_partition_view %[[IN_VIEW]]
//       CHECK: %[[INPUT:[^,]+]], %{{.+}} = load_view_tko weak %[[IN_PART]]{{.*}} -> tile<128xf32>
//       CHECK: %[[RESULT:.+]] = bitcast %[[INPUT]] : tile<128xf32> -> tile<128xi32>
//       CHECK: %[[OUT_VIEW:.+]] = make_tensor_view %[[OUT_PTR]]
//       CHECK: %[[OUT_PART:.+]] = make_partition_view %[[OUT_VIEW]]
//       CHECK: store_view_tko weak %[[RESULT]], %[[OUT_PART]]

// -----

module @signed_to_unsigned_module {
  gpu.module @kernels {
  func.func @signed_to_unsigned(%input: memref<128xsi32>, %output: memref<128xui32>)
      attributes {gpu.kernel} {
    %c0 = arith.constant 0 : index
    %tile = nv_tensor_ir.load %input tile_indices [%c0], alignment 4
        : memref<128xsi32> to tensor<128xsi32>
    %bits = nv_tensor_ir.bitcast %tile : tensor<128xsi32> -> tensor<128xui32>
    nv_tensor_ir.store %bits, %output tile_indices [%c0], alignment 4
        : tensor<128xui32>, memref<128xui32>
    return
  }
  }
}

// CHECK-LABEL: entry @signed_to_unsigned(
//  CHECK-SAME: %[[IN_PTR:[^:]+]]: tile<ptr<i32>>, %[[OUT_PTR:[^:]+]]: tile<ptr<i32>>)
//   CHECK-NOT: bitcast
//       CHECK: %[[IN_VIEW:.+]] = make_tensor_view %[[IN_PTR]]
//   CHECK-NOT: bitcast
//       CHECK: %[[IN_PART:.+]] = make_partition_view %[[IN_VIEW]]
//   CHECK-NOT: bitcast
//       CHECK: %[[INPUT:[^,]+]], %{{.+}} = load_view_tko weak %[[IN_PART]]{{.*}} -> tile<128xi32>
//   CHECK-NOT: bitcast
//       CHECK: %[[OUT_VIEW:.+]] = make_tensor_view %[[OUT_PTR]]
//   CHECK-NOT: bitcast
//       CHECK: %[[OUT_PART:.+]] = make_partition_view %[[OUT_VIEW]]
//   CHECK-NOT: bitcast
//       CHECK: store_view_tko weak %[[INPUT]], %[[OUT_PART]]
//   CHECK-NOT: bitcast
//       CHECK: return
