// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/// Common types for TensorIR Runtime

#ifndef TENSOR_IR_RUNTIME_TYPES_H
#define TENSOR_IR_RUNTIME_TYPES_H

#include "tensor_ir/Artifact/TensorIRArtifact.h"
#include "tensor_ir/Runtime/HostRuntimeAbi.h"
#include "tensor_ir/Support/Status.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>

// Forward declare CUDA types to avoid header dependency
using cudaStream_t = struct CUstream_st *;

namespace tensor_ir::rt {

using mlir::nv_tensor_ir::Status;
using mlir::nv_tensor_ir::StatusOr;

/// CUDA stream handle
using Stream = cudaStream_t;

/// Caller-owned host memory in which compiled host code builds the arguments
/// of each kernel launch. A launch reads and writes it only during the call,
/// so it can be reused across launches, but concurrent launches need distinct
/// storage. `ptr` must be aligned to `kAlignment` and may be null only when
/// the required size is zero.
struct LaunchStorage {
  static constexpr size_t kAlignment =
      std::max(alignof(void *), alignof(int64_t));

  void *ptr = nullptr;
  size_t size = 0;
};

/// A launch argument in the layout compiled host code reads.
using Any = TensorIRArgLayoutV1;
using TensorView = TensorIRTensorViewLayoutV1;

inline Any makePointerArg(void *pointer) {
  Any arg{TENSOR_IR_ARG_KIND_POINTER, {}};
  arg.value.pointer = pointer;
  return arg;
}

/// Returns a tensor argument whose `ndim` extents and strides are read through
/// `shape` and `stride`.
inline Any makeTensorArg(void *data, int32_t ndim, int64_t *shape,
                         int64_t *stride, ElementType type) {
  Any arg{TENSOR_IR_ARG_KIND_TENSOR, {}};
  arg.value.tensorView = {data, ndim, shape, stride,
                          static_cast<int64_t>(type)};
  return arg;
}

/// Returns a scalar argument of `type` whose value is copied from `valuePtr`,
/// left-aligned in the low-order bytes of the argument's bit pattern. Only the
/// type's native width is read, so `valuePtr` may point to a packed `int64_t`
/// bit pattern or to a value of the type (float, int32_t, ...).
inline Any makeScalarArg(ElementType type, const void *valuePtr) {
  Any arg{TENSOR_IR_ARG_KIND_SCALAR, {}};
  arg.value.scalar = {static_cast<int64_t>(type), 0};
  std::memcpy(&arg.value.scalar.bits, valuePtr,
              static_cast<size_t>(getScalarByteWidth(type)));
  return arg;
}

/// A non-owning view of a launch's arguments: a pointer and a count.
class PackedArgs {
  const Any *args_;
  int32_t num_args_;

public:
  PackedArgs(const Any *args, int32_t n) : args_(args), num_args_(n) {}

  /// Returns the number of arguments
  int32_t size() const { return num_args_; }

  const Any *data() const { return args_; }
};

} // namespace tensor_ir::rt

#endif // TENSOR_IR_RUNTIME_TYPES_H
