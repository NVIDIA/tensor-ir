// RUN: tensor_ir-opt %s --split-input-file --verify-diagnostics --tir-host-abi-bridge | FileCheck %s


module attributes {gpu.container_module} {

  // CHECK-LABEL: func.func private @dispatch(
  // CHECK-SAME: %{{[^:]+}}: !llvm.ptr {nv_tensor_ir.runtime_context}, %{{[^:]+}}: memref<4xf32>, %{{[^:]+}}: f32) -> i32
  // CHECK: %[[OK:.*]] = arith.constant 0 : i32
  // CHECK: return %[[OK]] : i32
  func.func @dispatch(%a: memref<4xf32>, %scale: f32) {
    %one = arith.constant 1 : index
    gpu.launch_func @kernels::@first blocks in (%one, %one, %one)
        threads in (%one, %one, %one)
        args(%a : memref<4xf32>, %scale : f32)
    gpu.launch_func @kernels::@second blocks in (%one, %one, %one)
        threads in (%one, %one, %one)
    gpu.launch_func @kernels::@first blocks in (%one, %one, %one)
        threads in (%one, %one, %one)
        args(%a : memref<4xf32>, %scale : f32)
    return
  }

  // CHECK-LABEL: func.func private @cycle1(
  // CHECK-SAME: %[[CTX:[^:]+]]: !llvm.ptr {nv_tensor_ir.runtime_context}, %[[A:[^:]+]]: memref<4xf32>, %[[SCALE:[^:]+]]: f32) -> i32
  // CHECK: %[[S2:.*]] = call @cycle2(%[[CTX]], %[[A]], %[[SCALE]]) : (!llvm.ptr, memref<4xf32>, f32) -> i32
  // CHECK: %[[ZERO:.*]] = arith.constant 0 : i32
  // CHECK: %[[FAILED2:.*]] = arith.cmpi ne, %[[S2]], %[[ZERO]] : i32
  // CHECK: cf.cond_br %[[FAILED2]], ^[[FAIL:bb[0-9]+]](%[[S2]] : i32), ^[[NEXT:bb[0-9]+]]
  // CHECK: ^[[NEXT]]:
  // CHECK: %[[S1:.*]] = call @cycle1(%[[CTX]], %[[A]], %[[SCALE]]) : (!llvm.ptr, memref<4xf32>, f32) -> i32
  // CHECK: %[[FAILED1:.*]] = arith.cmpi ne, %[[S1]], %{{.*}} : i32
  // CHECK: cf.cond_br %[[FAILED1]], ^[[FAIL]](%[[S1]] : i32), ^[[DONE:bb[0-9]+]]
  // CHECK: ^[[DONE]]:
  // CHECK: %[[OK:.*]] = arith.constant 0 : i32
  // CHECK: return %[[OK]] : i32
  // CHECK: ^[[FAIL]](%[[STATUS:[^:]+]]: i32):
  // CHECK-NEXT: return %[[STATUS]] : i32
  func.func @cycle1(%a: memref<4xf32>, %scale: f32) {
    %one = arith.constant 1 : index
    gpu.launch_func @kernels::@first blocks in (%one, %one, %one)
        threads in (%one, %one, %one)
        args(%a : memref<4xf32>, %scale : f32)
    call @cycle2(%a, %scale) : (memref<4xf32>, f32) -> ()
    call @cycle1(%a, %scale) : (memref<4xf32>, f32) -> ()
    return
  }

  // CHECK-LABEL: func.func private @cycle2(
  // CHECK-SAME: %{{[^:]+}}: !llvm.ptr {nv_tensor_ir.runtime_context}, %{{[^:]+}}: memref<4xf32>, %{{[^:]+}}: f32) -> i32
  func.func @cycle2(%a: memref<4xf32>, %scale: f32) {
    %one = arith.constant 1 : index
    gpu.launch_func @kernels::@second blocks in (%one, %one, %one)
        threads in (%one, %one, %one)
    return
  }

  // Helpers take the context and return a status even without launches.
  // CHECK-LABEL: func.func private @helper(
  // CHECK-SAME: %{{[^:]+}}: !llvm.ptr {nv_tensor_ir.runtime_context}, %[[X:[^:]+]]: i32) -> (i32, i32)
  // CHECK: %[[OK:.*]] = arith.constant 0 : i32
  // CHECK: return %[[OK]], %[[X]] : i32, i32
  func.func private @helper(%x: i32) -> i32 { return %x : i32 }

  // Declarations keep the external ABI.
  // CHECK: func.func private @external(i32) -> i32
  func.func private @external(i32) -> i32

  // Existing results follow the status.
  // CHECK-LABEL: func.func private @compute(
  // CHECK-SAME: %{{[^:]+}}: !llvm.ptr {nv_tensor_ir.runtime_context}, %[[X:[^:]+]]: i32) -> (i32, i32)
  // CHECK: %[[OK:.*]] = arith.constant 0 : i32
  // CHECK: return %[[OK]], %[[X]] : i32, i32
  func.func private @compute(%x: i32) -> i32 {
    %one = arith.constant 1 : index
    gpu.launch_func @kernels::@second blocks in (%one, %one, %one)
        threads in (%one, %one, %one)
    return %x : i32
  }

  // The failure block returns poison for the caller's other results.
  // CHECK-LABEL: func.func private @forward(
  // CHECK-SAME: %[[CTX:[^:]+]]: !llvm.ptr {nv_tensor_ir.runtime_context}, %[[X:[^:]+]]: i32) -> (i32, i32)
  // CHECK: %[[RES:.*]]:2 = call @compute(%[[CTX]], %[[X]]) : (!llvm.ptr, i32) -> (i32, i32)
  // CHECK: %[[FAILED:.*]] = arith.cmpi ne, %[[RES]]#0, %{{.*}} : i32
  // CHECK: cf.cond_br %[[FAILED]], ^[[FAIL:bb[0-9]+]](%[[RES]]#0 : i32), ^[[NEXT:bb[0-9]+]]
  // CHECK: ^[[NEXT]]:
  // CHECK: %[[OK:.*]] = arith.constant 0 : i32
  // CHECK: return %[[OK]], %[[RES]]#1 : i32, i32
  // CHECK: ^[[FAIL]](%[[STATUS:[^:]+]]: i32):
  // CHECK: %[[POISON:.*]] = ub.poison : i32
  // CHECK: return %[[STATUS]], %[[POISON]] : i32, i32
  func.func private @forward(%x: i32) -> i32 {
    %y = call @compute(%x) : (i32) -> i32
    return %y : i32
  }

  // A public function takes the context and returns a status even without
  // launches.
  // CHECK-LABEL: func.func private @no_launch(
  // CHECK-SAME: %[[CTX:[^:]+]]: !llvm.ptr {nv_tensor_ir.runtime_context}, %[[X:[^:]+]]: i32) -> i32
  // CHECK: %[[RES:.*]]:2 = call @forward(%[[CTX]], %[[X]]) : (!llvm.ptr, i32) -> (i32, i32)
  // CHECK: %[[FAILED:.*]] = arith.cmpi ne, %[[RES]]#0, %{{.*}} : i32
  // CHECK: cf.cond_br %[[FAILED]], ^[[FAIL:bb[0-9]+]](%[[RES]]#0 : i32), ^[[NEXT:bb[0-9]+]]
  // CHECK: ^[[NEXT]]:
  // CHECK: %[[HELPER:.*]]:2 = call @helper(%[[CTX]], %[[RES]]#1) : (!llvm.ptr, i32) -> (i32, i32)
  // CHECK: %[[HELPER_FAILED:.*]] = arith.cmpi ne, %[[HELPER]]#0, %{{.*}} : i32
  // CHECK: cf.cond_br %[[HELPER_FAILED]], ^[[FAIL]](%[[HELPER]]#0 : i32), ^[[AFTER_HELPER:bb[0-9]+]]
  // CHECK: ^[[AFTER_HELPER]]:
  // CHECK-NEXT: call @external(%[[HELPER]]#1) : (i32) -> i32
  // CHECK: %[[OK:.*]] = arith.constant 0 : i32
  // CHECK: return %[[OK]] : i32
  // CHECK: ^[[FAIL]](%[[STATUS:[^:]+]]: i32):
  // CHECK-NEXT: return %[[STATUS]] : i32
  func.func @no_launch(%x: i32) {
    %y = call @forward(%x) : (i32) -> i32
    %z = call @helper(%y) : (i32) -> i32
    %w = call @external(%z) : (i32) -> i32
    return
  }

  func.func @dynamic(%a: memref<?x?xf32>) {
    %one = arith.constant 1 : index
    gpu.launch_func @kernels::@second blocks in (%one, %one, %one)
        threads in (%one, %one, %one)
    return
  }

  // Device kernels keep their signatures.
  // CHECK-LABEL: gpu.module @kernels
  // CHECK: func.func @first(%{{[^:]+}}: memref<4xf32>, %{{[^:]+}}: f32) attributes {gpu.kernel}
  // CHECK: func.func @second() attributes {gpu.kernel}
  gpu.module @kernels {
    func.func @first(%a: memref<4xf32>, %scale: f32) attributes {gpu.kernel} { return }
    func.func @second() attributes {gpu.kernel} { return }
  }

}

// Each public function gets a C entry wrapper. The wrapper returns -2 unless
// the argument count matches, passes its runtime argument as the context, and
// decodes the TensorIRArgLayoutV1 array in argument order. A memref takes its
// data pointer, and its extents and strides where the type fixes them as
// constants; a scalar takes its value bits.

// CHECK-LABEL: func.func @tensor_ir_host_entry_dispatch_v1(
// CHECK-SAME: %[[RUNTIME:[^:]+]]: !llvm.ptr, %[[ARGS:[^:]+]]: !llvm.ptr, %[[COUNT:[^:]+]]: i32) -> i32
// CHECK: %[[WANT:.*]] = llvm.mlir.constant(2 : i32) : i32
// CHECK: %[[MATCHES:.*]] = llvm.icmp "eq" %[[COUNT]], %[[WANT]]
// CHECK: llvm.cond_br %[[MATCHES]], ^[[BODY:bb[0-9]+]], ^[[MISMATCH:bb[0-9]+]]
// CHECK: ^[[BODY]]:
// CHECK: %[[ARG0:.*]] = llvm.getelementptr %[[ARGS]][0]
// CHECK: %[[DATA_SLOT:.*]] = llvm.getelementptr %[[ARG0]][0, 1, 0]
// CHECK: %[[BASE:.*]] = llvm.load %[[DATA_SLOT]] : !llvm.ptr -> !llvm.ptr
// CHECK: llvm.insertvalue %[[BASE]], %{{.*}}[0]
// CHECK: llvm.insertvalue %[[BASE]], %{{.*}}[1]
// CHECK: %[[OFFSET:.*]] = llvm.mlir.constant(0 : {{index|i64}}) : i64
// CHECK: llvm.insertvalue %[[OFFSET]], %{{.*}}[2]
// CHECK: %[[SIZE:.*]] = llvm.mlir.constant(4 : i64) : i64
// CHECK: %[[STRIDE:.*]] = llvm.mlir.constant(1 : i64) : i64
// CHECK: %[[WITH_SIZE:.*]] = llvm.insertvalue %[[SIZE]], %{{.*}}[3, 0]
// CHECK: %[[DESC:.*]] = llvm.insertvalue %[[STRIDE]], %[[WITH_SIZE]][4, 0]
// CHECK: %[[MEMREF:.*]] = builtin.unrealized_conversion_cast %[[DESC]] : {{.*}} to memref<4xf32>
// CHECK: %[[ARG1:.*]] = llvm.getelementptr %[[ARGS]][1]
// CHECK: %[[SCALE_VALUE:.*]] = llvm.getelementptr %[[ARG1]][0, 1]
// CHECK: %[[SCALE_SLOT:.*]] = llvm.getelementptr %[[SCALE_VALUE]][8]
// CHECK: %[[SCALE_BITS:.*]] = llvm.load %[[SCALE_SLOT]] : !llvm.ptr -> i64
// CHECK: %[[SCALE_I32:.*]] = llvm.trunc %[[SCALE_BITS]] : i64 to i32
// CHECK: %[[SCALE:.*]] = llvm.bitcast %[[SCALE_I32]] : i32 to f32
// CHECK: %[[STATUS:.*]] = call @dispatch(%[[RUNTIME]], %[[MEMREF]], %[[SCALE]]) : (!llvm.ptr, memref<4xf32>, f32) -> i32
// CHECK: return %[[STATUS]] : i32
// CHECK: ^[[MISMATCH]]:
// CHECK-NEXT: %[[BAD_COUNT:.*]] = llvm.mlir.constant(-2 : i32) : i32
// CHECK-NEXT: return %[[BAD_COUNT]] : i32

// CHECK-LABEL: func.func @tensor_ir_host_entry_cycle1_v1(
// CHECK-SAME: %[[RUNTIME:[^:]+]]: !llvm.ptr
// CHECK: %[[STATUS:.*]] = call @cycle1(%[[RUNTIME]], %{{.*}}, %{{.*}}) : (!llvm.ptr, memref<4xf32>, f32) -> i32
// CHECK: return %[[STATUS]] : i32

// CHECK-LABEL: func.func @tensor_ir_host_entry_cycle2_v1(
// CHECK-SAME: %[[RUNTIME:[^:]+]]: !llvm.ptr
// CHECK: %[[STATUS:.*]] = call @cycle2(%[[RUNTIME]], %{{.*}}, %{{.*}}) : (!llvm.ptr, memref<4xf32>, f32) -> i32
// CHECK: return %[[STATUS]] : i32
// CHECK-NOT: func.func

// CHECK-LABEL: func.func @tensor_ir_host_entry_no_launch_v1(
// CHECK-SAME: %[[RUNTIME:[^:]+]]: !llvm.ptr, %[[ARGS:[^:]+]]: !llvm.ptr, %[[COUNT:[^:]+]]: i32
// CHECK: %[[X_ARG:.*]] = llvm.getelementptr %[[ARGS]][0]
// CHECK: %[[X_VALUE:.*]] = llvm.getelementptr %[[X_ARG]][0, 1]
// CHECK: %[[X_SLOT:.*]] = llvm.getelementptr %[[X_VALUE]][8]
// CHECK: %[[X_BITS:.*]] = llvm.load %[[X_SLOT]] : !llvm.ptr -> i64
// CHECK: %[[X:.*]] = llvm.trunc %[[X_BITS]] : i64 to i32
// CHECK: %[[STATUS:.*]] = call @no_launch(%[[RUNTIME]], %[[X]]) : (!llvm.ptr, i32) -> i32
// CHECK: return %[[STATUS]] : i32

// A dynamic extent is read from the shape array. A dynamic stride is read from
// the stride array when the caller supplies one, and is contiguous otherwise.

// CHECK-LABEL: func.func @tensor_ir_host_entry_dynamic_v1(
// CHECK-SAME: %{{[^:]+}}: !llvm.ptr, %[[ARGS:[^:]+]]: !llvm.ptr
// CHECK: %[[ARG:.*]] = llvm.getelementptr %[[ARGS]][0]
// CHECK: %[[SHAPE_SLOT:.*]] = llvm.getelementptr %[[ARG]][0, 1, 2]
// CHECK: %[[SHAPES:.*]] = llvm.load %[[SHAPE_SLOT]] : !llvm.ptr -> !llvm.ptr
// CHECK: %[[EXTENT0_SLOT:.*]] = llvm.getelementptr %[[SHAPES]][0]
// CHECK: %[[EXTENT0:.*]] = llvm.load %[[EXTENT0_SLOT]] : !llvm.ptr -> i64
// CHECK: %[[EXTENT1_SLOT:.*]] = llvm.getelementptr %[[SHAPES]][1]
// CHECK: %[[EXTENT1:.*]] = llvm.load %[[EXTENT1_SLOT]] : !llvm.ptr -> i64
// CHECK: %[[CONTIGUOUS0:.*]] = llvm.mul %{{.*}}, %[[EXTENT1]] : i64
// CHECK: %[[STRIDE_SLOT:.*]] = llvm.getelementptr %[[ARG]][0, 1, 3]
// CHECK: %[[GIVEN:.*]] = llvm.load %[[STRIDE_SLOT]] : !llvm.ptr -> !llvm.ptr
// CHECK: %[[HAVE:.*]] = llvm.icmp "ne" %[[GIVEN]], %{{.*}} : !llvm.ptr
// CHECK: llvm.cond_br %[[HAVE]], ^[[SUPPLIED:bb[0-9]+]], ^[[JOIN:bb[0-9]+]](%[[CONTIGUOUS0]] : i64)
// CHECK: ^[[SUPPLIED]]:
// CHECK: %[[STRIDE0_SLOT:.*]] = llvm.getelementptr %[[GIVEN]][0]
// CHECK: %[[STRIDE0:.*]] = llvm.load %[[STRIDE0_SLOT]] : !llvm.ptr -> i64
// CHECK: llvm.br ^[[JOIN]](%[[STRIDE0]] : i64)
// CHECK: ^[[JOIN]](%[[STRIDE:[^:]+]]: i64):
// CHECK: llvm.insertvalue %[[EXTENT0]], %{{.*}}[3, 0]
// CHECK: llvm.insertvalue %[[STRIDE]], %{{.*}}[4, 0]
// CHECK-NOT: func.func

// -----

// expected-error @below {{expects a public host function to return nothing}}
func.func @bad_result(%x: f32) -> f32 { return %x : f32 }

// -----

func.func @leaf() { return }

func.func @nested(%cond: i1) {
  scf.if %cond {
    // expected-error @below {{calls a function that takes the runtime context, so it must be directly in a func.func body; lower SCF to CF first}}
    func.call @leaf() : () -> ()
  }
  return
}

// -----

// expected-error @below {{public host memref arguments must have a statically zero offset}}
func.func @static_offset(%arg: memref<4xf32, strided<[1], offset: 3>>) {
  return
}

// -----

// expected-error @below {{public host memref arguments must have a statically zero offset}}
func.func @dynamic_offset(%arg: memref<4xf32, strided<[1], offset: ?>>) {
  return
}

// -----

// CHECK-LABEL: func.func private @private_offset(
// CHECK-SAME: memref<4xf32, strided<[1], offset: ?>>
func.func private @private_offset(%arg: memref<4xf32, strided<[1], offset: ?>>) {
  return
}

// -----

// expected-error @below {{logical signature requires supported scalar or memref element types}}
func.func @unexportable(%a: memref<4xi4>) { return }

// -----

// Each criterion of the generated check is a branch that answers with its own
// message when it fails. Checking the message address feeding the branch ties
// every criterion to its text, so a criterion dropped from the emitter breaks
// the chain.

// CHECK: nv_tensor_ir.host_entrypoints = [#nv_tensor_ir.entrypoint_metadata<name = "tensor_ir_host_entry_add_v1", signature = (memref<4x8xf16>, f32) -> ()>, #nv_tensor_ir.entrypoint_metadata<name = "tensor_ir_check_support_add_v1", signature = (memref<4x8xf16>, f32) -> ()>]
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
  func.func @add(%a: memref<4x8xf16> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<alignment = 16>},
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
  func.func @dynamic(%a: memref<?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<alignment = 1>}) {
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

// A dynamic stride with a `mem_layout` divisor is checked on both the
// caller-supplied and implied-contiguous stride paths, and canonicalized to 0
// in the host entry wrapper when its dimension is unobservable.

// CHECK-DAG: llvm.mlir.global internal constant @[[DIV_MSG:[a-z0-9_]+]]("operand 0: dimension 0 stride must be a multiple of 4\00")
// CHECK-LABEL: func.func @tensor_ir_check_support_divisible_v1
// CHECK: %[[DIV_TEXT1:.+]] = llvm.mlir.addressof @[[DIV_MSG]]
// CHECK-NEXT: llvm.cond_br %{{.+}}, ^{{bb[0-9]+}}, ^{{bb[0-9]+}}(%[[DIV_TEXT1]] : !llvm.ptr)
// CHECK: %[[DIV_TEXT2:.+]] = llvm.mlir.addressof @[[DIV_MSG]]
// CHECK-NEXT: llvm.cond_br %{{.+}}, ^{{bb[0-9]+}}, ^{{bb[0-9]+}}(%[[DIV_TEXT2]] : !llvm.ptr)
// CHECK-LABEL: func.func @tensor_ir_host_entry_divisible_v1(
//  CHECK-SAME: %{{[^:]+}}: !llvm.ptr, %[[ARGS:[^:]+]]: !llvm.ptr, %{{[^:]+}}: i32)
// CHECK: %[[ARG0:.*]] = llvm.getelementptr %[[ARGS]][0]
// CHECK: %[[SHAPE_SLOT:.*]] = llvm.getelementptr %[[ARG0]][0, 1, 2]
// CHECK: %[[SHAPES:.*]] = llvm.load %[[SHAPE_SLOT]] : !llvm.ptr -> !llvm.ptr
// CHECK: %[[EXT0_SLOT:.*]] = llvm.getelementptr %[[SHAPES]][0]
// CHECK: %[[EXT0:.*]] = llvm.load %[[EXT0_SLOT]] : !llvm.ptr -> i64
// CHECK: %[[EXT1_SLOT:.*]] = llvm.getelementptr %[[SHAPES]][1]
// CHECK: %[[EXT1:.*]] = llvm.load %[[EXT1_SLOT]] : !llvm.ptr -> i64
// CHECK: ^bb3(%[[RAW_STRIDE:[^:]+]]: i64):
// CHECK-NEXT: %[[ZERO:.*]] = llvm.mlir.constant(0 : i64) : i64
// CHECK-NEXT: %[[ONE:.*]] = llvm.mlir.constant(1 : i64) : i64
// CHECK-NEXT: %[[E0_ZERO:.*]] = llvm.icmp "eq" %[[EXT0]], %[[ZERO]] : i64
// CHECK-NEXT: %[[E1_ZERO:.*]] = llvm.icmp "eq" %[[EXT1]], %[[ZERO]] : i64
// CHECK-NEXT: %[[EMPTY:.*]] = llvm.or %[[E0_ZERO]], %[[E1_ZERO]] : i1
// CHECK-NEXT: %[[SINGLE:.*]] = llvm.icmp "sle" %[[EXT0]], %[[ONE]] : i64
// CHECK-NEXT: %[[UNOBS:.*]] = llvm.or %[[SINGLE]], %[[EMPTY]] : i1
// CHECK-NEXT: %[[SEL_STRIDE:.*]] = llvm.select %[[UNOBS]], %[[ZERO]], %[[RAW_STRIDE]] : i1, i64
// CHECK-NEXT: %[[WITH_EXT0:.*]] = llvm.insertvalue %[[EXT0]], %{{.+}}[3, 0]
// CHECK-NEXT: llvm.insertvalue %[[SEL_STRIDE]], %[[WITH_EXT0]][4, 0]
module attributes {gpu.container_module} {
  func.func @divisible(
      %a: memref<?x?xf16, strided<[?, 1]>> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?<div = 4>, 1]>}) {
    %one = arith.constant 1 : index
    gpu.launch_func @kernels::@k blocks in (%one, %one, %one)
        threads in (%one, %one, %one)
        args(%a : memref<?x?xf16, strided<[?, 1]>>)
    return
  }
  gpu.module @kernels {
    gpu.func @k(%a: memref<?x?xf16, strided<[?, 1]>>) kernel { gpu.return }
  }
}

// -----

// Signless integers read as their signed runtime types and `index` as si64,
// so their arguments get the same check entry as signed ones.

// CHECK: nv_tensor_ir.host_entrypoints = [#nv_tensor_ir.entrypoint_metadata<name = "tensor_ir_host_entry_signless_v1", signature = (memref<4xi32>, index) -> ()>, #nv_tensor_ir.entrypoint_metadata<name = "tensor_ir_check_support_signless_v1", signature = (memref<4xi32>, index) -> ()>]
// CHECK-DAG: llvm.mlir.global internal constant @{{.*}}("operand 0: element type must be i32\00")
// CHECK-DAG: llvm.mlir.global internal constant @{{.*}}("operand 1: element type must be index\00")
// CHECK: func.func @tensor_ir_check_support_signless_v1
module attributes {gpu.container_module} {
  func.func @signless(%a: memref<4xi32>, %count: index) {
    %one = arith.constant 1 : index
    gpu.launch_func @kernels::@k blocks in (%one, %one, %one)
        threads in (%one, %one, %one)
        args(%a : memref<4xi32>)
    return
  }
  gpu.module @kernels {
    gpu.func @k(%a: memref<4xi32>) kernel { gpu.return }
  }
}
