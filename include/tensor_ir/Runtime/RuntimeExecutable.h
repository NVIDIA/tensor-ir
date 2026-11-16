// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/// RuntimeExecutable - Loaded executable for a TensorIR artifact

#ifndef TENSOR_IR_RUNTIME_RUNTIMEEXECUTABLE_H
#define TENSOR_IR_RUNTIME_RUNTIMEEXECUTABLE_H

#include "tensor_ir/Artifact/TensorIRArtifact.h"
#include "tensor_ir/Runtime/Types.h"
#include "tensor_ir/Support/Status.h"

#include "llvm/ADT/ArrayRef.h"

#include "cuda.h"
#include "cuda_tile/Bytecode/Common/Version.h"
#include <memory>
#include <optional>
#include <string>

namespace tensor_ir::rt {

class NativeHostModule;

/// A TensorIR executable containing a native host entrypoint and device kernels
/// loaded as one CUDA library.
///
/// create() loads only the native host entrypoint, which answers checkSupport
/// without a GPU or CUDA context. load() then loads the device kernels, which
/// launch requires. The CUDA library and kernel handles are
/// context-independent: CUDA loads them into each context that launches them,
/// which can defer part of the loading cost to the first launch in a context.
/// An executable is valid only on devices with the compute capability it was
/// loaded for.
///
/// Const methods may be called concurrently with each other; load() must not
/// run concurrently with any other method of the same executable. Concurrent
/// launches must use distinct launch storage.
/// Launch submits work asynchronously. The owner must keep this executable alive
/// until submitted work completes and all graphs capturing its launches are
/// destroyed. Arguments use PackedArgs; the workspace and launch storage are
/// caller-owned.
class RuntimeExecutable final {
public:
  /// Creates an executable for the entrypoint named `entrypoint` of `artifact`
  /// and loads its native host code. Makes no CUDA calls. An empty name
  /// selects the artifact's only entrypoint; an unknown name, or an empty name
  /// for an artifact with several entrypoints, is rejected with the available
  /// names.
  static StatusOr<std::unique_ptr<RuntimeExecutable>>
  create(std::shared_ptr<const TensorIRArtifact> artifact,
         llvm::StringRef entrypoint = {});

  /// Destroys `kernel` and returns the status of unloading its CUDA library.
  /// The executable is gone whatever the status; a failure reports only that
  /// CUDA did not confirm the release. A null kernel is ignored.
  static Status unload(std::unique_ptr<RuntimeExecutable> kernel);

  /// Unloads the CUDA library and discards the status.
  ~RuntimeExecutable();

  /// Loads the device kernels for the current CUDA context's device, querying
  /// its compute capability through the driver. Rejects a device that is
  /// incompatible with the artifact's target, and an executable whose device
  /// kernels are already loaded. TileIR bytecode that the driver rejects is
  /// assembled for the device by the bundled assembler; other driver failures
  /// are returned as is. On failure no device code stays loaded.
  /// The caller must make a CUDA context current.
  Status load();

  /// Returns whether load() has loaded the device kernels.
  bool isLoaded() const { return library_ != nullptr; }

  /// Checks arguments against the entrypoint's compiled signature. A mismatch
  /// is returned as ConstraintNotSatisfied with the first failing criterion.
  /// Needs no device code or CUDA context.
  Status checkSupport(PackedArgs args) const;

  /// Returns the number of bytes every launch needs in its launch storage.
  size_t launchStorageSize() const;

  /// Returns the launch storage size of `artifact`'s host code without loading
  /// it, for callers that size their buffers before creating an executable.
  static StatusOr<size_t>
  readLaunchStorageSize(const TensorIRArtifact &artifact);

  /// Submit work to the stream; success does not imply completion. Rejects
  /// launch storage that is smaller than launchStorageSize() or misaligned,
  /// then checks the arguments, and performs no host allocation on success.
  /// Returns NotInitialized unless load() has succeeded.
  Status launch(PackedArgs args, LaunchStorage launchStorage,
                Stream stream) const;

private:
  const Entrypoint &getEntrypoint() const {
    return artifact_->getEntrypoints()[entrypointIndex_];
  }

  RuntimeExecutable(std::shared_ptr<const TensorIRArtifact> artifact,
                    size_t entrypointIndex);

  RuntimeExecutable(const RuntimeExecutable &) = delete;
  RuntimeExecutable &operator=(const RuntimeExecutable &) = delete;

  /// Loads the device code for a device with `deviceComputeCapability`.
  Status loadDeviceCode(int deviceComputeCapability);

  /// Loads `code` as a CUDA library and resolves the artifact's kernel.
  Status loadLibrary(llvm::ArrayRef<char> code, bool forceCompilation = false);

  /// Releases the host entrypoint and unloads the CUDA library. Clears the
  /// handles before unloading, so the object never retains a handle whose
  /// release was attempted.
  Status releaseResources();

  std::shared_ptr<const TensorIRArtifact> artifact_;
  std::unique_ptr<NativeHostModule> hostModule_;
  CUlibrary library_ = nullptr;
  llvm::SmallVector<CUkernel> kernels_;
  size_t entrypointIndex_;
};
} // namespace tensor_ir::rt

#endif // TENSOR_IR_RUNTIME_RUNTIMEEXECUTABLE_H
