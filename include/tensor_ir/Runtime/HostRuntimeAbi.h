// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef TENSOR_IR_RUNTIME_HOST_RUNTIME_ABI_H_
#define TENSOR_IR_RUNTIME_HOST_RUNTIME_ABI_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// NOLINTBEGIN(modernize-use-using)

#define TENSOR_IR_HOST_ABI_VERSION_1 1

/// Bump with any change to the structs below.
#define TENSOR_IR_ARG_LAYOUT_VERSION_1 1

typedef struct TensorIRTensorViewLayoutV1 {
  void *data;
  int32_t ndim;
  int64_t *shape;
  int64_t *stride;
  int64_t elementType;
} TensorIRTensorViewLayoutV1;

typedef struct TensorIRScalarValueLayoutV1 {
  int64_t type;
  int64_t bits;
} TensorIRScalarValueLayoutV1;

typedef struct TensorIRArgLayoutV1 {
  int64_t typeIndex;
  union {
    void *pointer;
    TensorIRTensorViewLayoutV1 tensorView;
    TensorIRScalarValueLayoutV1 scalar;
  } value;
} TensorIRArgLayoutV1;

/// Checks `count` TensorIRArgLayoutV1 against the compiled signature without
/// dereferencing any operand's data pointer. Returns NULL if they match;
/// otherwise returns a NUL-terminated message describing the first mismatch,
/// valid until the code is unloaded.
typedef const char *(*TensorIRCheckEntryV1)(uint32_t argLayoutVersion,
                                            const void *args, uint32_t count);

#define TENSOR_IR_HOST_ENTRY_PREFIX "tensor_ir_host_entry_"
#define TENSOR_IR_CHECK_ENTRY_PREFIX "tensor_ir_check_support_"
#define TENSOR_IR_ENTRY_SUFFIX "_v1"

/// Names the `const uint64_t` that a native host object defines with the
/// number of bytes its entry points need in
/// TensorIRHostRuntimeV1::launchStorage.
#define TENSOR_IR_LAUNCH_STORAGE_SIZE_SYMBOL "tensor_ir_launch_storage_size_v1"

typedef enum TensorIRArgKind {
  TENSOR_IR_ARG_KIND_NONE = 0,
  TENSOR_IR_ARG_KIND_POINTER = 1,
  TENSOR_IR_ARG_KIND_TENSOR = 2,
  TENSOR_IR_ARG_KIND_SCALAR = 3,
} TensorIRArgKind;

typedef enum TensorIRArgField {
  TENSOR_IR_ARG_FIELD_TYPE_INDEX = 0,
  TENSOR_IR_ARG_FIELD_VALUE = 1,
} TensorIRArgField;

typedef enum TensorIRViewField {
  TENSOR_IR_VIEW_FIELD_DATA = 0,
  TENSOR_IR_VIEW_FIELD_NDIM = 1,
  TENSOR_IR_VIEW_FIELD_SHAPE = 2,
  TENSOR_IR_VIEW_FIELD_STRIDE = 3,
  TENSOR_IR_VIEW_FIELD_ELEMENT_TYPE = 4,
} TensorIRViewField;

/// Launch configuration passed from compiled host code to the runtime callback.
typedef struct TensorIRLaunchConfigV1 {
  uint32_t grid[3];
  uint32_t block[3];
  uint32_t dynamicSharedMemoryBytes;
} TensorIRLaunchConfigV1;

/// Callback invoked by compiled host code to launch a device kernel.
///
/// `config` and `kernelParams`, and the parameter values that `kernelParams`
/// points to, lie in TensorIRHostRuntimeV1::launchStorage and are valid only
/// during the call.
/// Returns 0 on success, or a non-zero status code on failure.
/// Callbacks must not unwind through compiled host code.
typedef int32_t (*TensorIRLaunchFnV1)(void *userData, uint32_t kernelOrdinal,
                                      const TensorIRLaunchConfigV1 *config,
                                      void *const *kernelParams);

/// Host runtime context and dispatch table passed into the native entry point.
typedef struct TensorIRHostRuntimeV1 {
  /// sizeof(TensorIRHostRuntimeV1)
  uint32_t structSize;
  /// TENSOR_IR_HOST_ABI_VERSION_1
  uint32_t abiVersion;
  /// Opaque pointer to runtime execution context
  void *userData;
  /// Runtime callback for kernel launching
  TensorIRLaunchFnV1 launch;
  /// Memory in which compiled host code builds the arguments of `launch`: at
  /// least TENSOR_IR_LAUNCH_STORAGE_SIZE_SYMBOL bytes, aligned for pointers and
  /// int64_t, and null only when that size is zero. Memory that the runtime
  /// initializes before the call lets MemorySanitizer accept what `launch`
  /// reads from it, since compiled host code is not instrumented.
  void *launchStorage;
} TensorIRHostRuntimeV1;

/// Function pointer signature of the exported host entry function.
///
/// `args` points to `argCount` TensorIRArgLayoutV1 objects in graph argument
/// order, which TensorIRCheckEntryV1 reads in the same way. The arguments must
/// satisfy the compiled signature, as that check verifies; the entry validates
/// only `argCount`, so any other mismatch is undefined.
///
/// A tensor contributes its data pointer, plus the extents and strides the
/// compiled type leaves dynamic; a NULL stride array stands for contiguous
/// strides. A bare pointer stands for a tensor whose layout the signature
/// fixes. A scalar contributes its value bits. The device launch ABI is private
/// and specialized by the generated host code; it does not change this public
/// layout.
///
/// Returns 0 on success; -1 for ABI version/size mismatch; -2 for argument
/// count mismatch or unrepresentable device size/stride; -3 for callback
/// failure; -4 for an invalid kernel ordinal; -5 for a negative or
/// unrepresentable launch configuration. Other nonzero values indicate
/// execution failure.
/// Neither the runtime context nor argument pointers may be retained after
/// returning. `runtime` and `runtime->launch` are required, and
/// `runtime->launchStorage` is required when TENSOR_IR_LAUNCH_STORAGE_SIZE_SYMBOL
/// is nonzero. `args` is required when `argCount` is nonzero.
typedef int32_t (*TensorIRHostEntryV1)(const TensorIRHostRuntimeV1 *runtime,
                                       const TensorIRArgLayoutV1 *args,
                                       uint32_t argCount);

// NOLINTEND(modernize-use-using)

#ifdef __cplusplus
}
#endif

#endif // TENSOR_IR_RUNTIME_HOST_RUNTIME_ABI_H_
