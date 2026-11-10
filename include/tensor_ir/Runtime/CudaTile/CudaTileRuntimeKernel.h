// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/// CudaTileRuntimeKernel - Loaded executable for the CudaTile backend

#ifndef TENSOR_IR_RUNTIME_CUDATILE_CUDATILERUNTIMEKERNEL_H
#define TENSOR_IR_RUNTIME_CUDATILE_CUDATILERUNTIMEKERNEL_H

#include "tensor_ir/Artifact/TensorIRArtifact.h"
#include "tensor_ir/Runtime/CudaTile/RuntimeOperandAccessor.h"
#include "tensor_ir/Runtime/IRuntimeKernel.h"
#include "tensor_ir/Runtime/KernelLaunchHelpers.h"
#include "tensor_ir/Support/Status.h"

#include "llvm/ADT/ArrayRef.h"

#include "cuda.h"
#include "cuda_tile/Bytecode/Common/Version.h"
#include <memory>
#include <optional>
#include <string>

namespace tensor_ir::rt {

class NativeHostModule;

StatusOr<llvm::SmallVector<int64_t>>
packNativeHostArgs(const KernelMetadata &metadata, PackedArgs args);

inline int requiredCudaDriverApiVersionForBytecode(
    ::mlir::cuda_tile::BytecodeVersion version) {
  // cuDriverGetVersion encodes CUDA x.y as (x * 1000) + (y * 10). CUDA Tile
  // bytecode major/minor versions track the CUDA Toolkit version they target.
  return static_cast<int>(version.getMajor()) * 1000 +
         static_cast<int>(version.getMinor()) * 10;
}

inline std::string formatCudaDriverApiVersion(int driverVersion) {
  int major = driverVersion / 1000;
  int minor = (driverVersion % 1000) / 10;
  return std::to_string(major) + "." + std::to_string(minor);
}

inline std::optional<std::string> getBytecodeDriverCompatibilityMessage(
    ::mlir::cuda_tile::BytecodeVersion bytecodeVersion, int driverVersion) {
  int requiredDriverVersion =
      requiredCudaDriverApiVersionForBytecode(bytecodeVersion);
  if (driverVersion >= requiredDriverVersion) {
    return std::nullopt;
  }

  return "CUDA driver API version " +
         formatCudaDriverApiVersion(driverVersion) +
         " is too old for TileIR bytecode version " +
         bytecodeVersion.toString() +
         ". Upgrade to a driver compatible with CUDA Toolkit " +
         formatCudaDriverApiVersion(requiredDriverVersion) +
         " or lower the bytecode target by setting "
         "CompileOptions.bytecode_version to BytecodeVersion.compatibility().";
}

/// Type aliases for runtime-specific template instantiations.
using RuntimeArgPacker =
    ::tensor_ir::rt::ArgumentPacker<RuntimeOperandAccessor>;
using RuntimeGridComputer =
    ::tensor_ir::rt::GridSizeComputer<RuntimeOperandAccessor>;

/// A loaded CUDA Tile executable: an optional device image loaded as a CUDA
/// library, plus its native host entrypoint when the artifact has one.
/// Artifacts without a device image load and execute without CUDA calls.
///
/// Objects exist only in the loaded state and are immutable, so every const
/// method may be called concurrently. The CUDA library and kernel handles are
/// context-independent: CUDA loads them into each context that launches them,
/// which can defer part of the loading cost to the first launch in a context.
/// An executable is valid only on devices with the compute capability it was
/// loaded for.
class CudaTileRuntimeKernel : public IRuntimeKernel {
public:
  /// Loads `artifact` for the current CUDA context's device, querying its
  /// compute capability through the driver. Rejects a device that is
  /// incompatible with the artifact's target. TileIR bytecode that the driver
  /// rejects is assembled for the device by the bundled assembler; other
  /// driver failures are returned as is. Returns a complete executable or an
  /// error; partially loaded resources are released before an error is
  /// returned.
  /// When a device image is present, the caller must make a CUDA context
  /// current.
  static StatusOr<std::unique_ptr<CudaTileRuntimeKernel>>
  load(std::shared_ptr<const TensorIRArtifact> artifact);

  /// Destroys `kernel` and returns the status of unloading its CUDA library.
  /// The executable is gone whatever the status; a failure reports only that
  /// CUDA did not confirm the release. A null kernel is ignored.
  static Status unload(std::unique_ptr<CudaTileRuntimeKernel> kernel);

  /// Unloads the CUDA library and discards the status.
  ~CudaTileRuntimeKernel() override;

  Kind getKind() const override { return Kind::CudaTile; }

  /// To implement LLVM-style polymorphism
  static bool classof(const IRuntimeKernel *kernel) {
    return kernel->getKind() == Kind::CudaTile;
  }

  /// Validates native host arguments against the entrypoint signature. Accepts
  /// any arguments for artifacts without a native host entrypoint.
  Status checkSupport(PackedArgs args) const override;

  size_t queryWorkspaceSize(PackedArgs /*args*/) const override;

  Status launch(PackedArgs args, Workspace workspace,
                Stream stream) const override;

  /// Launch device code with arguments already packed by an embedding runtime.
  Status launchDevice(GridDims grid, llvm::ArrayRef<void *> parameters,
                      Stream stream) const;

  const std::string &name() const override {
    return artifact_->getKernelName();
  }

  const TensorIRArtifact &getArtifact() const { return *artifact_; }

private:
  explicit CudaTileRuntimeKernel(
      std::shared_ptr<const TensorIRArtifact> artifact);

  CudaTileRuntimeKernel(const CudaTileRuntimeKernel &) = delete;
  CudaTileRuntimeKernel &operator=(const CudaTileRuntimeKernel &) = delete;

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
  CUkernel kernel_ = nullptr;

  /// Packs arguments according to the artifact's compiled signature.
  RuntimeArgPacker argPacker_;

  /// Strategy for computing grid dimensions at launch time.
  std::unique_ptr<RuntimeGridComputer> gridComputer_;
};
} // namespace tensor_ir::rt

#endif // TENSOR_IR_RUNTIME_CUDATILE_CUDATILERUNTIMEKERNEL_H
