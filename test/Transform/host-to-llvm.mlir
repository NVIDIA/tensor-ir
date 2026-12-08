// RUN: tensor_ir-opt %s --split-input-file --convert-tensor-to-cuda-tile --tir-host-to-llvm --canonicalize --cse | FileCheck %s --check-prefix=ABI
// RUN: tensor_ir-opt %s --split-input-file --convert-tensor-to-cuda-tile --tir-host-to-llvm | FileCheck %s --implicit-check-not=gpu.launch_func --implicit-check-not=builtin.unrealized_conversion_cast

// CHECK-LABEL: llvm.func @negative_index_constant()
//       CHECK: %[[VALUE:.*]] = llvm.mlir.constant(-1 : i64) : i64
//       CHECK: llvm.return %[[VALUE]] : i64
func.func @negative_index_constant() -> index {
  %value = arith.constant -1 : index
  return %value : index
}

// -----

module attributes {gpu.container_module} {
  // CHECK-LABEL: llvm.func @dispatch(
  //  CHECK-SAME: %[[RT:[^:]+]]: !llvm.ptr {nv_tensor_ir.runtime_context}, %[[GRID:[^:]+]]: i64, %[[BLOCK:[^:]+]]: i64, %[[SMEM:[^:]+]]: i32, %[[VALUE:[^:]+]]: f32) -> i32
  //       CHECK: %[[STORAGE_PTR:.*]] = llvm.getelementptr %[[RT]][0, 4] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(i32, i32, ptr, ptr, ptr)>
  //       CHECK: %[[STORAGE:.*]] = llvm.load %[[STORAGE_PTR]] : !llvm.ptr -> !llvm.ptr
  //       CHECK: %[[CONFIG_PTR:.*]] = llvm.getelementptr %[[STORAGE]][0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(struct<(array<3 x i32>, array<3 x i32>, i32)>, struct<(array<1 x ptr>, array<1 x i64>)>)>
  //       CHECK: %[[PARAMS:.*]] = llvm.getelementptr %[[STORAGE]][0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(struct<(array<3 x i32>, array<3 x i32>, i32)>, struct<(array<1 x ptr>, array<1 x i64>)>)>
  //       CHECK: %[[SUCCESS:.*]] = llvm.mlir.constant(0 : i32)
  //       CHECK: %[[GRID32:.*]] = llvm.trunc %[[GRID]] : i64 to i32
  //       CHECK: llvm.insertvalue %[[GRID32]], %{{.*}}[0, 0]
  //       CHECK: %[[BLOCK32:.*]] = llvm.trunc %[[BLOCK]] : i64 to i32
  //       CHECK: llvm.insertvalue %[[BLOCK32]], %{{.*}}[1, 0]
  //       CHECK: %[[CONFIG:.*]] = llvm.insertvalue %[[SMEM]], %{{.*}}[2]
  //       CHECK: llvm.store %[[CONFIG]], %[[CONFIG_PTR]]
  //       CHECK: %[[VALUE_PTR:.*]] = llvm.getelementptr %[[PARAMS]][0, 1, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(array<1 x ptr>, array<1 x i64>)>
  //       CHECK: llvm.store %[[VALUE]], %[[VALUE_PTR]] : f32, !llvm.ptr
  //       CHECK: %[[PARAM_PTR:.*]] = llvm.getelementptr %[[PARAMS]][0, 0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(array<1 x ptr>, array<1 x i64>)>
  //       CHECK: llvm.store %[[VALUE_PTR]], %[[PARAM_PTR]] : !llvm.ptr, !llvm.ptr
  //       CHECK: %[[RUNTIME:.*]] = llvm.load %[[RT]] : !llvm.ptr -> !llvm.struct<(i32, i32, ptr, ptr, ptr)>
  //       CHECK: %[[CALLBACK:.*]] = llvm.extractvalue %[[RUNTIME]][3]
  //       CHECK: %[[CONTEXT:.*]] = llvm.extractvalue %[[RUNTIME]][2]
  //       CHECK: %[[ORDINAL:.*]] = llvm.mlir.constant(0 : i32)
  //       CHECK: %[[STATUS:.*]] = llvm.call %[[CALLBACK]](%[[CONTEXT]], %[[ORDINAL]], %[[CONFIG_PTR]], %[[PARAMS]]) : !llvm.ptr, (!llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> i32
  //       CHECK: %[[ZERO:.*]] = llvm.mlir.constant(0 : i32)
  //       CHECK: %[[OK:.*]] = llvm.icmp "eq" %[[STATUS]], %[[ZERO]]
  //       CHECK: llvm.cond_br %[[OK]], ^[[DONE:bb[0-9]+]], ^[[ERROR:bb[0-9]+]]
  //       CHECK: ^[[DONE]]:
  //       CHECK: llvm.return %[[SUCCESS]] : i32
  //       CHECK: ^[[ERROR]]:
  //       CHECK: %[[FAILED:.*]] = llvm.mlir.constant(-3 : i32)
  //       CHECK: llvm.return %[[FAILED]] : i32
  func.func private @dispatch(
      %runtime: !llvm.ptr {nv_tensor_ir.runtime_context}, %grid: index, %block: index, %smem: i32,
      %value: f32) -> i32 {
    %one = arith.constant 1 : index
    %zero = arith.constant 0 : i32
    gpu.launch_func @kernels::@kernel blocks in (%grid, %one, %one)
        threads in (%block, %one, %one)
        dynamic_shared_memory_size %smem args(%value : f32)
    return %zero : i32
  }
  // CHECK-LABEL: cuda_tile.module @cuda_tile_module
  // CHECK: entry @kernel
  // The launch storage holds the 28-byte launch config, padding, and one
  // parameter pointer and value slot.
  // CHECK: llvm.mlir.global external constant @tensor_ir_launch_storage_size_v1(48 : i64)
  gpu.module @kernels {
    func.func @kernel(%value: f32) attributes {gpu.kernel} {
      return
    }
  }
}

// -----

// Identity-layout views pass their pointer and dynamic sizes. A cast followed
// by a collapse reuses that pointer and computes the flattened extent.
module attributes {gpu.container_module} {
  // CHECK-LABEL: llvm.func @dispatch_identity(
  //   CHECK-NOT: memref.cast
  //   CHECK-NOT: memref.collapse_shape
  //       CHECK: cuda_tile.module @cuda_tile_module
  // ABI-LABEL: llvm.func @dispatch_identity(
  //  ABI-SAME: %{{[^:]+}}: !llvm.ptr {nv_tensor_ir.runtime_context}, %{{[^:]+}}: !llvm.ptr, %[[INPUT:[^:]+]]: !llvm.ptr,
  //  ABI-SAME: %{{[^:]+}}: i64, %[[ROWS:[^:]+]]: i64,
  //       ABI: %[[FOUR:.*]] = llvm.mlir.constant(4 : i64)
  //       ABI: %[[PARAMS:.*]] = llvm.getelementptr %{{.*}}[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(struct<(array<3 x i32>, array<3 x i32>, i32)>, struct<(array<5 x ptr>, array<5 x i64>)>)>
  //       ABI: %[[EXTENT:.*]] = llvm.mul %[[ROWS]], %[[FOUR]] {{.*}}: i64
  //       ABI: %[[VIEW_PTR:.*]] = llvm.getelementptr %[[PARAMS]][0, 1, 0]
  //       ABI: llvm.store %[[INPUT]], %[[VIEW_PTR]] : !llvm.ptr, !llvm.ptr
  //       ABI: %[[FLAT_PTR:.*]] = llvm.getelementptr %[[PARAMS]][0, 1, 3]
  //       ABI: llvm.store %[[INPUT]], %[[FLAT_PTR]] : !llvm.ptr, !llvm.ptr
  //       ABI: %[[EXTENT32:.*]] = llvm.trunc %[[EXTENT]] : i64 to i32
  //       ABI: %[[SIZE_SLOT:.*]] = llvm.getelementptr %[[PARAMS]][0, 1, 4]
  //       ABI: llvm.store %[[EXTENT32]], %[[SIZE_SLOT]] : i32, !llvm.ptr
  //       ABI: %[[SIZE_PARAM:.*]] = llvm.getelementptr %[[PARAMS]][0, 0, 4]
  //       ABI: llvm.store %[[SIZE_SLOT]], %[[SIZE_PARAM]] : !llvm.ptr, !llvm.ptr
  //       ABI: llvm.call %{{.*}}(%{{.*}}, %{{.*}}, %{{.*}}, %[[PARAMS]])
  func.func private @dispatch_identity(%runtime: !llvm.ptr {nv_tensor_ir.runtime_context},
      %view: memref<?x?xf32>) -> i32 {
    %cast = memref.cast %view : memref<?x?xf32> to memref<?x4xf32>
    %flat = memref.collapse_shape %cast [[0, 1]]
        : memref<?x4xf32> into memref<?xf32>
    %one = arith.constant 1 : index
    %zero = arith.constant 0 : i32
    gpu.launch_func @kernels::@kernel blocks in (%one, %one, %one)
        threads in (%one, %one, %one)
        args(%view : memref<?x?xf32>, %flat : memref<?xf32>)
    return %zero : i32
  }
  gpu.module @kernels {
    func.func @kernel(%view: memref<?x?xf32>, %flat: memref<?xf32>)
        attributes {gpu.kernel} {
      return
    }
  }
}

// -----

// A signed-integer scalar kernel argument is converted to the signless
// integer type LLVM dialect ops require before being stored into the
// params slot.

// CHECK-LABEL: llvm.func @dispatch_scalar_int(
//  CHECK-SAME: {{.*}}%[[VALUE:[^:]+]]: i32) -> i32
//       CHECK: llvm.store %[[VALUE]], %{{.*}} : i32, !llvm.ptr
module attributes {gpu.container_module} {
  func.func private @dispatch_scalar_int(
      %runtime: !llvm.ptr {nv_tensor_ir.runtime_context}, %grid: index, %block: index, %smem: i32,
      %value: si32) -> i32 {
    %one = arith.constant 1 : index
    %zero = arith.constant 0 : i32
    gpu.launch_func @kernels::@kernel blocks in (%grid, %one, %one)
        threads in (%block, %one, %one)
        dynamic_shared_memory_size %smem args(%value : si32)
    return %zero : i32
  }
  gpu.module @kernels {
    func.func @kernel(%value: si32) attributes {gpu.kernel} {
      return
    }
  }
}

// -----

// Each dynamic descriptor field occupies one slot, starting with the offset.
// CHECK-LABEL: llvm.func @offset_params(
//  CHECK-SAME: %{{[^:]+}}: !llvm.ptr {nv_tensor_ir.runtime_context}, %{{[^:]+}}: !llvm.ptr, %[[BASE:[^:]+]]: !llvm.ptr, %[[OFFSET:[^:]+]]: i64, %[[SIZE:[^:]+]]: i64, %[[STRIDE:[^:]+]]: i64)
//       CHECK: llvm.getelementptr %{{.*}}[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(struct<(array<3 x i32>, array<3 x i32>, i32)>, struct<(array<4 x ptr>, array<4 x i64>)>)>
//   ABI-LABEL: llvm.func @offset_params(
//    ABI-SAME: %{{[^:]+}}: !llvm.ptr {nv_tensor_ir.runtime_context}, %{{[^:]+}}: !llvm.ptr, %[[BASE:[^:]+]]: !llvm.ptr, %[[OFFSET:[^:]+]]: i64, %[[SIZE:[^:]+]]: i64, %[[STRIDE:[^:]+]]: i64)
//     ABI-DAG: %[[MIN:.*]] = llvm.mlir.constant(-2147483648 : i64)
//     ABI-DAG: %[[MAX:.*]] = llvm.mlir.constant(2147483647 : i64)
//     ABI-DAG: %[[ZERO:.*]] = llvm.mlir.constant(0 : i64)
//         ABI: llvm.store %[[BASE]],
//         ABI: %[[GE:.*]] = llvm.icmp "sge" %[[OFFSET]], %[[MIN]]
//         ABI: %[[LE:.*]] = llvm.icmp "sle" %[[OFFSET]], %[[MAX]]
//         ABI: %[[IN_RANGE:.*]] = llvm.and %[[GE]], %[[LE]] : i1
//         ABI: llvm.cond_br %[[IN_RANGE]], ^[[NARROW_BB:[^,]+]], ^[[OFFSET_ERR:[^ ]*]]
//         ABI: ^[[NARROW_BB]]:
//    ABI-NEXT: %[[NARROW:.*]] = llvm.trunc %[[OFFSET]] : i64 to i32
//         ABI: %[[SLOT:.*]] = llvm.getelementptr {{.*}}[0, 1, 1]
//         ABI: llvm.store %[[NARROW]], %[[SLOT]] : i32, !llvm.ptr
//         ABI: %[[SIZE_GE0:.*]] = llvm.icmp "sge" %[[SIZE]], %[[ZERO]]
//         ABI: %[[SIZE_LE_MAX:.*]] = llvm.icmp "sle" %[[SIZE]], %[[MAX]]
//         ABI: %[[SIZE_OK:.*]] = llvm.and %[[SIZE_GE0]], %[[SIZE_LE_MAX]] : i1
//         ABI: llvm.cond_br %[[SIZE_OK]], ^[[SIZE_BB:[^,]+]], ^[[SIZE_ERR:[^ ]*]]
//         ABI: ^[[SIZE_BB]]:
//    ABI-NEXT: %[[NARROW_SIZE:.*]] = llvm.trunc %[[SIZE]] : i64 to i32
//         ABI: %[[SIZE_SLOT:.*]] = llvm.getelementptr {{.*}}[0, 1, 2]
//         ABI: llvm.store %[[NARROW_SIZE]], %[[SIZE_SLOT]] : i32, !llvm.ptr
//         ABI: %[[STRIDE_GE0:.*]] = llvm.icmp "sge" %[[STRIDE]], %[[ZERO]]
//         ABI: %[[STRIDE_LE_MAX:.*]] = llvm.icmp "sle" %[[STRIDE]], %[[MAX]]
//         ABI: %[[STRIDE_OK:.*]] = llvm.and %[[STRIDE_GE0]], %[[STRIDE_LE_MAX]] : i1
//         ABI: llvm.cond_br %[[STRIDE_OK]],
//         ABI: llvm.getelementptr {{.*}}[0, 1, 3]
//         ABI: llvm.call
//         ABI: ^[[OFFSET_ERR]]:
//    ABI-NEXT: llvm.return %{{.*}} : i32
module attributes {gpu.container_module} {
  func.func private @offset_params(%runtime: !llvm.ptr {nv_tensor_ir.runtime_context},
      %view: memref<?xf32, strided<[?], offset: ?>>) -> i32 {
    %one = arith.constant 1 : index
    %zero = arith.constant 0 : i32
    gpu.launch_func @kernels::@kernel blocks in (%one, %one, %one)
        threads in (%one, %one, %one)
        args(%view : memref<?xf32, strided<[?], offset: ?>>)
    return %zero : i32
  }
  gpu.module @kernels {
    func.func @kernel(%view: memref<?xf32, strided<[?], offset: ?>>) attributes {gpu.kernel} {
      return
    }
  }
}
