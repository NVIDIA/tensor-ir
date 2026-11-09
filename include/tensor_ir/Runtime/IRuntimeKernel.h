// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/// IRuntimeKernel - Pure interface for loaded GPU executables

#ifndef TENSOR_IR_RUNTIME_IRUNTIMEKERNEL_H
#define TENSOR_IR_RUNTIME_IRUNTIMEKERNEL_H

#include "tensor_ir/Runtime/Types.h"
#include "tensor_ir/Support/Status.h"

#include <memory>
#include <string>

namespace tensor_ir::rt {

/// IRuntimeKernel - Pure interface for loaded GPU executables
///
/// An IRuntimeKernel exists only in the loaded state: implementations are
/// produced by a fallible load operation that either returns a complete
/// executable or an error, and destroying the object releases its resources.
/// All methods are const and may be called concurrently.
///
/// Launch arguments follow the TVM FFI calling convention with PackedArgs.
///
/// Lifetime: launch() submits work to a CUDA stream and returns without
/// waiting for it. The owner must keep the executable alive until all work it
/// submitted has completed and until every CUDA graph that captured one of its
/// launches has been destroyed.
class IRuntimeKernel {
public:
  /// Concrete implementation kind, for LLVM-style RTTI (isa/dyn_cast/cast).
  /// RTTI (dynamic_cast) is disabled in parts of this build, so downcasting
  /// to a concrete runtime kernel type must go through this discriminator.
  enum class Kind { CudaTile };

  /// Releases loaded resources. Release failures are not reported; owners that
  /// need the release status use the implementation's explicit unload.
  virtual ~IRuntimeKernel() = default;

  /// Get the concrete kind of this runtime kernel, for LLVM-style RTTI.
  virtual Kind getKind() const = 0;

  /// Get runtime kernel name (for debugging/logging)
  virtual const std::string &name() const = 0;

  //=========================================================================
  // Validation
  //=========================================================================

  /// Check whether the runtime kernel accepts the given arguments. A success
  /// does not guarantee that launch() accepts them; implementations document
  /// which constraints they check here.
  virtual Status checkSupport(PackedArgs args) const = 0;

  //=========================================================================
  // Workspace
  //=========================================================================

  /// Query workspace size required for given arguments.
  virtual size_t queryWorkspaceSize(PackedArgs args) const = 0;

  //=========================================================================
  // Execution
  //=========================================================================

  /// Submit the runtime kernel to `stream`. Success means the launch was
  /// submitted, not that it completed.
  virtual Status launch(PackedArgs args, Workspace workspace,
                        Stream stream) const = 0;
};

//===----------------------------------------------------------------------===//
// Owning pointer types
//===----------------------------------------------------------------------===//

using IRuntimeKernelPtr = std::unique_ptr<IRuntimeKernel>;

} // namespace tensor_ir::rt

#endif // TENSOR_IR_RUNTIME_IRUNTIMEKERNEL_H
