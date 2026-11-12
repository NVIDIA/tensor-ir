// RUN: tensor_ir-opt %s --split-input-file --tir-host-abi-bridge | FileCheck %s

// Each criterion of the generated check is a branch that answers with its own
// message when it fails. Checking the message address feeding the branch ties
// every criterion to its text, so a criterion dropped from the emitter breaks
// the chain.

// CHECK: nv_tensor_ir.host_entrypoints = ["tensor_ir_host_entry_add_v1", "tensor_ir_check_support_add_v1"]
// CHECK-DAG: llvm.mlir.global internal constant @[[VERSION_MSG:[a-z0-9_]+]]("kernel was compiled for a different runtime argument layout\00")
// CHECK-DAG: llvm.mlir.global internal constant @[[COUNT_MSG:[a-z0-9_]+]]("expected 2 arguments\00")
// CHECK-DAG: llvm.mlir.global internal constant @[[FORM_MSG:[a-z0-9_]+]]("operand 0: expected a tensor or a pointer\00")
// CHECK-DAG: llvm.mlir.global internal constant @[[RANK_MSG:[a-z0-9_]+]]("operand 0: rank must be 2\00")
// CHECK-DAG: llvm.mlir.global internal constant @[[SHAPE_MSG:[a-z0-9_]+]]("operand 0: shape is missing\00")
// CHECK-DAG: llvm.mlir.global internal constant @[[E0_MSG:[a-z0-9_]+]]("operand 0: dimension 0 must have extent 4\00")
// CHECK-DAG: llvm.mlir.global internal constant @[[E1_MSG:[a-z0-9_]+]]("operand 0: dimension 1 must have extent 8\00")
// CHECK-DAG: llvm.mlir.global internal constant @[[OVERFLOW_MSG:[a-z0-9_]+]]("operand 0: shape is too large to compute strides\00")
// CHECK-DAG: llvm.mlir.global internal constant @[[S0_MSG:[a-z0-9_]+]]("operand 0: dimension 0 must be contiguous\00")
// CHECK-DAG: llvm.mlir.global internal constant @[[ELT_MSG:[a-z0-9_]+]]("operand 0: element type must be f16\00")
// CHECK-DAG: llvm.mlir.global internal constant @[[ALIGN_MSG:[a-z0-9_]+]]("operand 0: data pointer must be aligned to 16 bytes\00")
// CHECK-DAG: llvm.mlir.global internal constant @[[SCALAR_MSG:[a-z0-9_]+]]("operand 1: expected a scalar\00")
// CHECK-DAG: llvm.mlir.global internal constant @[[SCALAR_ELT_MSG:[a-z0-9_]+]]("operand 1: element type must be f32\00")
module attributes {gpu.container_module} {
  // CHECK-LABEL: func.func @tensor_ir_check_support_add_v1
  // CHECK-SAME:  -> !llvm.ptr

  // CHECK:       %[[VERSION_TEXT:.+]] = llvm.mlir.addressof @[[VERSION_MSG]]
  // CHECK-NEXT:  llvm.cond_br %{{.+}}, ^{{bb[0-9]+}}, ^[[NO:bb[0-9]+]](%[[VERSION_TEXT]] : !llvm.ptr)
  // CHECK:       %[[COUNT_TEXT:.+]] = llvm.mlir.addressof @[[COUNT_MSG]]
  // CHECK-NEXT:  llvm.cond_br %{{.+}}, ^{{bb[0-9]+}}, ^[[NO]](%[[COUNT_TEXT]] : !llvm.ptr)
  // CHECK:       %[[FORM_TEXT:.+]] = llvm.mlir.addressof @[[FORM_MSG]]
  // CHECK-NEXT:  llvm.cond_br %{{.+}}, ^{{bb[0-9]+}}, ^[[NO]](%[[FORM_TEXT]] : !llvm.ptr)
  // CHECK:       %[[RANK_TEXT:.+]] = llvm.mlir.addressof @[[RANK_MSG]]
  // CHECK-NEXT:  llvm.cond_br %{{.+}}, ^{{bb[0-9]+}}, ^[[NO]](%[[RANK_TEXT]] : !llvm.ptr)
  // CHECK:       %[[SHAPE_TEXT:.+]] = llvm.mlir.addressof @[[SHAPE_MSG]]
  // CHECK-NEXT:  llvm.cond_br %{{.+}}, ^{{bb[0-9]+}}, ^[[NO]](%[[SHAPE_TEXT]] : !llvm.ptr)
  // CHECK:       %[[E0_TEXT:.+]] = llvm.mlir.addressof @[[E0_MSG]]
  // CHECK-NEXT:  llvm.cond_br %{{.+}}, ^{{bb[0-9]+}}, ^[[NO]](%[[E0_TEXT]] : !llvm.ptr)
  // CHECK:       %[[E1_TEXT:.+]] = llvm.mlir.addressof @[[E1_MSG]]
  // CHECK-NEXT:  llvm.cond_br %{{.+}}, ^{{bb[0-9]+}}, ^[[NO]](%[[E1_TEXT]] : !llvm.ptr)
  // CHECK:       %[[OVERFLOW_TEXT:.+]] = llvm.mlir.addressof @[[OVERFLOW_MSG]]
  // CHECK-NEXT:  llvm.cond_br %{{.+}}, ^{{bb[0-9]+}}, ^[[NO]](%[[OVERFLOW_TEXT]] : !llvm.ptr)
  // CHECK:       %[[ELT_TEXT:.+]] = llvm.mlir.addressof @[[ELT_MSG]]
  // CHECK-NEXT:  llvm.cond_br %{{.+}}, ^{{bb[0-9]+}}, ^[[NO]](%[[ELT_TEXT]] : !llvm.ptr)

  // Supported is a null message.
  // CHECK:       %[[SUPPORTED:.+]] = llvm.mlir.zero : !llvm.ptr
  // CHECK-NEXT:  return %[[SUPPORTED]] : !llvm.ptr
  // CHECK:     ^[[NO]](%[[REASON:.+]]: !llvm.ptr):
  // CHECK-NEXT:  return %[[REASON]] : !llvm.ptr

  // A null data pointer is not misaligned.
  // CHECK:       %[[ALIGN_TEXT:.+]] = llvm.mlir.addressof @[[ALIGN_MSG]]
  // CHECK-NEXT:  llvm.cond_br %{{.+}}, ^{{bb[0-9]+}}, ^[[NO]](%[[ALIGN_TEXT]] : !llvm.ptr)
  // CHECK:       %[[SCALAR_TEXT:.+]] = llvm.mlir.addressof @[[SCALAR_MSG]]
  // CHECK-NEXT:  llvm.cond_br %{{.+}}, ^{{bb[0-9]+}}, ^[[NO]](%[[SCALAR_TEXT]] : !llvm.ptr)
  // CHECK:       %[[SCALAR_ELT_TEXT:.+]] = llvm.mlir.addressof @[[SCALAR_ELT_MSG]]
  // CHECK-NEXT:  llvm.cond_br %{{.+}}, ^{{bb[0-9]+}}, ^[[NO]](%[[SCALAR_ELT_TEXT]] : !llvm.ptr)

  // Observable only where the run-time extent is not one.
  // CHECK:       %[[S0_TEXT:.+]] = llvm.mlir.addressof @[[S0_MSG]]
  // CHECK-NEXT:  llvm.cond_br %{{.+}}, ^{{bb[0-9]+}}, ^[[NO]](%[[S0_TEXT]] : !llvm.ptr)
  func.func @add(%a: memref<4x8xf16> {nv_tensor_ir.alignment = 16 : i64},
                 %s: f32) {
    %one = arith.constant 1 : index
    gpu.launch_func @kernels::@k blocks in (%one, %one, %one)
        threads in (%one, %one, %one)
        args(%a : memref<4x8xf16>, %s : f32)
    return
  }
  gpu.module @kernels {
    gpu.func @k(%a: memref<4x8xf16>, %s: f32) kernel { gpu.return }
  }
}

// -----

// A dynamic extent leaves a bare pointer unable to supply the operand, so the
// operand must be a tensor and no pointer branch is generated.

// CHECK-DAG: llvm.mlir.global internal constant @[[DYN_FORM_MSG:[a-z0-9_]+]]("operand 0: expected a tensor\00")
module attributes {gpu.container_module} {
  // CHECK-LABEL: func.func @tensor_ir_check_support_dynamic_v1
  // CHECK:       %[[DYN_FORM_TEXT:.+]] = llvm.mlir.addressof @[[DYN_FORM_MSG]]
  // CHECK-NEXT:  llvm.cond_br %{{.+}}, ^{{bb[0-9]+}}, ^{{bb[0-9]+}}(%[[DYN_FORM_TEXT]] : !llvm.ptr)
  // CHECK-NOT:   data pointer must be aligned
  func.func @dynamic(%a: memref<?xf32> {nv_tensor_ir.alignment = 1 : i64}) {
    %one = arith.constant 1 : index
    gpu.launch_func @kernels::@k blocks in (%one, %one, %one)
        threads in (%one, %one, %one)
        args(%a : memref<?xf32>)
    return
  }
  gpu.module @kernels {
    gpu.func @k(%a: memref<?xf32>) kernel { gpu.return }
  }
}

// -----

// A stride the signature left dynamic is not compared at all, so the only
// stride criterion is the one for the dimension that fixes it.

// CHECK-DAG: llvm.mlir.global internal constant @[[MIXED_MSG:[a-z0-9_]+]]("operand 0: dimension 1 must have stride 1\00")
module attributes {gpu.container_module} {
  // CHECK-LABEL: func.func @tensor_ir_check_support_mixed_v1
  // CHECK-NOT:   dimension 0 must
  // CHECK:       %[[MIXED_TEXT:.+]] = llvm.mlir.addressof @[[MIXED_MSG]]
  // CHECK-NEXT:  llvm.cond_br %{{.+}}, ^{{bb[0-9]+}}, ^{{bb[0-9]+}}(%[[MIXED_TEXT]] : !llvm.ptr)
  func.func @mixed(%a: memref<?x16xf16, strided<[?, 1]>>) {
    %one = arith.constant 1 : index
    gpu.launch_func @kernels::@k blocks in (%one, %one, %one)
        threads in (%one, %one, %one)
        args(%a : memref<?x16xf16, strided<[?, 1]>>)
    return
  }
  gpu.module @kernels {
    gpu.func @k(%a: memref<?x16xf16, strided<[?, 1]>>) kernel { gpu.return }
  }
}

// -----

// An element type with no runtime counterpart cannot be compared, so no check
// entry is generated.

// CHECK: nv_tensor_ir.host_entrypoints = ["tensor_ir_host_entry_unmapped_v1"]
// CHECK-NOT: func.func @tensor_ir_check_support_unmapped_v1
module attributes {gpu.container_module} {
  func.func @unmapped(%a: memref<4xi4>) {
    %one = arith.constant 1 : index
    gpu.launch_func @kernels::@k blocks in (%one, %one, %one)
        threads in (%one, %one, %one)
        args(%a : memref<4xi4>)
    return
  }
  gpu.module @kernels {
    gpu.func @k(%a: memref<4xi4>) kernel { gpu.return }
  }
}
