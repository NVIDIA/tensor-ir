// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef TENSOR_IR_LIB_RUNTIME_NATIVEHOSTMODULE_H
#define TENSOR_IR_LIB_RUNTIME_NATIVEHOSTMODULE_H

#include "tensor_ir/Artifact/TensorIRArtifact.h"
#include "tensor_ir/Runtime/HostRuntimeAbi.h"
#include "tensor_ir/Runtime/Types.h"

#include "llvm/ExecutionEngine/Orc/Core.h"

namespace tensor_ir::rt {

class NativeHostLoader;

/// Owns the executable mappings backing a native host entrypoint.
class NativeHostModule {
public:
  /// Loads `host` and resolves the launch and check entries of the entrypoint
  /// named `entrypoint`.
  static StatusOr<std::unique_ptr<NativeHostModule>>
  load(const HostModule &host, llvm::StringRef entrypoint);
  /// Reads TENSOR_IR_LAUNCH_STORAGE_SIZE_SYMBOL from `host` without loading
  /// it.
  static StatusOr<uint64_t> readLaunchStorageSize(const HostModule &host);
  ~NativeHostModule();
  /// Calls the launch entry, which launches kernels through `launch` with
  /// `userData` and builds their arguments in `storage`. `storage` must hold
  /// at least launchStorageSize() bytes aligned to LaunchStorage::kAlignment;
  /// it is zero-filled before the call.
  int32_t invoke(void *userData, TensorIRLaunchFnV1 launch, PackedArgs args,
                 LaunchStorage storage) const;

  /// Returns the number of bytes `invoke` needs in its launch storage.
  uint64_t launchStorageSize() const { return launchStorageSize_; }

  /// Returns null when the entry accepts `args`, otherwise the reason it does
  /// not. The entry reads `args` in place.
  const char *invokeCheck(PackedArgs args) const {
    return checkEntry_(TENSOR_IR_ARG_LAYOUT_VERSION_1, args.data(),
                       args.size());
  }

private:
  NativeHostModule(std::shared_ptr<NativeHostLoader> loader,
                   llvm::orc::JITDylib &dylib);
  std::shared_ptr<NativeHostLoader> loader_;
  llvm::orc::JITDylib &dylib_;
  llvm::orc::ResourceTrackerSP tracker_;
  TensorIRHostEntryV1 entry_ = nullptr;
  TensorIRCheckEntryV1 checkEntry_ = nullptr;
  uint64_t launchStorageSize_ = 0;
};

} // namespace tensor_ir::rt
#endif
