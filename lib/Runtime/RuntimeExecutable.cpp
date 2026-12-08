// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Runtime/RuntimeExecutable.h"

#include "tensor_ir/Support/CudaApi.h"
#include "tensor_ir/Support/TileIRAssembly.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/raw_ostream.h"

#include "NativeHostModule.h"
#include <array>
#include <string>
#include <utility>

using namespace tensor_ir::rt;
namespace cuda = ::mlir::nv_tensor_ir::cuda;
using mlir::nv_tensor_ir::SmTarget;

static int requiredCudaDriverApiVersionForBytecode(
    ::mlir::cuda_tile::BytecodeVersion version) {
  // cuDriverGetVersion encodes CUDA x.y as (x * 1000) + (y * 10). CUDA Tile
  // bytecode major/minor versions track the CUDA Toolkit version they target.
  return static_cast<int>(version.getMajor()) * 1000 +
         static_cast<int>(version.getMinor()) * 10;
}

static std::string formatCudaDriverApiVersion(int driverVersion) {
  int major = driverVersion / 1000;
  int minor = (driverVersion % 1000) / 10;
  return std::to_string(major) + "." + std::to_string(minor);
}

static std::optional<std::string> getBytecodeDriverCompatibilityMessage(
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

RuntimeExecutable::RuntimeExecutable(
    std::shared_ptr<const TensorIRArtifact> artifact, size_t entrypointIndex)
    : artifact_(std::move(artifact)), entrypointIndex_(entrypointIndex) {}

RuntimeExecutable::~RuntimeExecutable() { (void)releaseResources(); }

StatusOr<std::unique_ptr<RuntimeExecutable>>
RuntimeExecutable::create(std::shared_ptr<const TensorIRArtifact> artifact,
                          llvm::StringRef entrypoint) {
  if (!artifact) {
    return Status::InvalidArgument("TensorIR artifact is null");
  }
  const std::vector<Entrypoint> &entrypoints = artifact->getEntrypoints();
  auto selected = llvm::find_if(entrypoints, [&](const Entrypoint &candidate) {
    return candidate.name == entrypoint;
  });
  if (entrypoint.empty() && entrypoints.size() == 1) {
    selected = entrypoints.begin();
  }
  if (selected == entrypoints.end()) {
    std::string message =
        entrypoint.empty()
            ? "TensorIR artifact has several entrypoints; select one of: "
            : "TensorIR artifact has no entrypoint '" + entrypoint.str() +
                  "'; available entrypoints: ";
    message += llvm::join(
        llvm::map_range(entrypoints,
                        [](const Entrypoint &candidate) -> llvm::StringRef {
                          return candidate.name;
                        }),
        ", ");
    return Status::InvalidArgument(message);
  }
  size_t entrypointIndex = std::distance(entrypoints.begin(), selected);
  std::unique_ptr<RuntimeExecutable> kernel(
      new RuntimeExecutable(std::move(artifact), entrypointIndex));
  TIR_ASSIGN_OR_RETURN(
      kernel->hostModule_,
      NativeHostModule::load(kernel->artifact_->getHostModule(),
                             kernel->getEntrypoint().name));
  return kernel;
}

Status RuntimeExecutable::load() {
  if (isLoaded()) {
    return Status::InvalidArgument("TensorIR device code is already loaded");
  }
  TIR_ASSIGN_OR_RETURN(int deviceComputeCapability,
                       cuda::driver::getCurrentDeviceComputeCapability());
  if (!artifact_->getArch().validateCodegenTargetCompatibility(
          deviceComputeCapability)) {
    return Status::NotSupported(
        "Kernel target " + artifact_->getArch().toString() +
        " is incompatible with a CUDA device of compute capability " +
        std::to_string(deviceComputeCapability));
  }
  return loadDeviceCode(deviceComputeCapability);
}

Status RuntimeExecutable::unload(std::unique_ptr<RuntimeExecutable> kernel) {
  if (!kernel) {
    return Status::Ok();
  }
  return kernel->releaseResources();
}

Status RuntimeExecutable::releaseResources() {
  hostModule_.reset();
  kernels_.clear();
  CUlibrary library = std::exchange(library_, nullptr);
  if (!library) {
    return Status::Ok();
  }
  return cuda::driver::unloadLibrary(library);
}

Status RuntimeExecutable::loadLibrary(llvm::ArrayRef<char> code,
                                      bool forceCompilation) {
  TIR_ASSIGN_OR_RETURN(CUlibrary library,
                       cuda::driver::loadLibrary(code.data()));
  llvm::SmallVector<CUkernel> kernels;
  for (const Kernel &record : artifact_->getKernels()) {
    StatusOr<CUkernel> kernel =
        cuda::driver::getKernel(library, record.name.c_str());
    if (!kernel.ok()) {
      (void)cuda::driver::unloadLibrary(library);
      return kernel.status();
    }
    kernels.push_back(*kernel);
  }
  if (forceCompilation) {
    for (CUkernel kernel : kernels) {
      auto function = cuda::driver::getFunction(kernel);
      if (!function.ok()) {
        (void)cuda::driver::unloadLibrary(library);
        return function.status();
      }
    }
  }
  library_ = library;
  kernels_ = std::move(kernels);
  return Status::Ok();
}

Status RuntimeExecutable::loadDeviceCode(int deviceComputeCapability) {
  const auto &image = artifact_->getDeviceImage();
  if (const auto *cubin = std::get_if<Cubin>(&image)) {
    return loadLibrary(cubin->bytes);
  }

  const auto &tileir = std::get<TileIRBytecode>(image);
  std::optional<std::string> compatibilityMessage;
  if (tileir.version) {
    TIR_ASSIGN_OR_RETURN(int driverVersion, cuda::driver::getVersion());
    compatibilityMessage =
        getBytecodeDriverCompatibilityMessage(*tileir.version, driverVersion);
  }
  Status driverStatus =
      compatibilityMessage
          ? Status::NotSupported(*compatibilityMessage)
          : loadLibrary(tileir.bytes, /*forceCompilation=*/true);
  if (driverStatus.ok() ||
      driverStatus.code() != ::mlir::nv_tensor_ir::StatusCode::kNotSupported) {
    return driverStatus;
  }

  ::mlir::FailureOr<SmTarget> deviceTarget =
      SmTarget::fromCc(deviceComputeCapability,
                       ::mlir::nv_tensor_ir::ArchPortability::arch_conditional);
  if (::mlir::failed(deviceTarget)) {
    return Status::NotSupported("unrecognized CUDA device compute capability");
  }
  const bool setSingleProcessAffinity =
      llvm::hasSingleElement(artifact_->getKernels());
  TIR_ASSIGN_OR_RETURN(
      auto cubin,
      ::mlir::nv_tensor_ir::assembleTileIRToCubin(
          tileir.bytes, *deviceTarget, tileir.version, {}, llvm::nulls(),
          ::mlir::nv_tensor_ir::TileIRAssemblerProvider::Automatic,
          setSingleProcessAffinity));
  if (!cubin) {
    return Status::NotSupported(
        driverStatus.message() +
        ". No compatible TileIR assembler is available");
  }
  return loadLibrary(*cubin);
}

Status RuntimeExecutable::checkSupport(PackedArgs args) const {
  if (const char *reason = hostModule_->invokeCheck(args)) {
    return Status::ConstraintNotSatisfied(reason);
  }
  return Status::Ok();
}

size_t RuntimeExecutable::launchStorageSize() const {
  return hostModule_->launchStorageSize();
}

StatusOr<size_t>
RuntimeExecutable::readLaunchStorageSize(const TensorIRArtifact &artifact) {
  return NativeHostModule::readLaunchStorageSize(artifact.getHostModule());
}

static Status launchCudaKernel(CUkernel kernel, Stream stream,
                               const TensorIRLaunchConfigV1 &launch,
                               void **params, bool usesPDL) {
  if (llvm::is_contained(launch.grid, 0)) {
    return Status::Ok();
  }
  CUlaunchConfig config = {};
  config.gridDimX = launch.grid[0];
  config.gridDimY = launch.grid[1];
  config.gridDimZ = launch.grid[2];
  config.blockDimX = launch.block[0];
  config.blockDimY = launch.block[1];
  config.blockDimZ = launch.block[2];
  config.sharedMemBytes = launch.dynamicSharedMemoryBytes;
  config.hStream = stream;
  std::array<CUlaunchAttribute, 2> launchAttrs{};
  unsigned numAttrs = 0;
  launchAttrs[numAttrs].id =
      CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE;
  launchAttrs[numAttrs].value.clusterSchedulingPolicyPreference =
      CU_CLUSTER_SCHEDULING_POLICY_SPREAD;
  ++numAttrs;
  // Programmatic stream serialization lets this grid start while the previous
  // grid in the stream is still finishing. It is only requested for kernels
  // that wait on the preceding grid (griddepcontrol.wait) before touching
  // global memory, which is what keeps the early start free of races.
  if (usesPDL) {
    launchAttrs[numAttrs].id =
        CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
    launchAttrs[numAttrs].value.programmaticStreamSerializationAllowed = 1;
    ++numAttrs;
  }
  config.attrs = launchAttrs.data();
  config.numAttrs = numAttrs;
  return cuda::driver::launchKernel(config, kernel, params);
}

namespace {
struct NativeLaunchContext {
  llvm::ArrayRef<CUkernel> kernels;
  const std::vector<Kernel> &records;
  Stream stream;
  Status status;
};
} // namespace

static int32_t launchNative(void *userData, uint32_t ordinal,
                            const TensorIRLaunchConfigV1 *config,
                            void *const *params) noexcept {
  auto &context = *static_cast<NativeLaunchContext *>(userData);
  if (ordinal >= context.kernels.size() || !config) {
    context.status = Status::InvalidArgument(
        "Invalid native host kernel ordinal or launch configuration");
  } else {
    context.status = launchCudaKernel(context.kernels[ordinal], context.stream,
                                      *config, const_cast<void **>(params),
                                      context.records[ordinal].usesPDL);
  }
  return context.status.ok() ? 0 : -3;
}

Status RuntimeExecutable::launch(PackedArgs args, LaunchStorage launchStorage,
                                 Stream stream) const {
  size_t requiredStorage = launchStorageSize();
  if (launchStorage.size < requiredStorage) {
    return Status::InvalidArgument(
        "TensorIR launch storage holds " + std::to_string(launchStorage.size) +
        " bytes; the entrypoint needs " + std::to_string(requiredStorage));
  }
  if (requiredStorage != 0 &&
      (!launchStorage.ptr || reinterpret_cast<uintptr_t>(launchStorage.ptr) %
                                     LaunchStorage::kAlignment !=
                                 0)) {
    return Status::InvalidArgument(
        "TensorIR launch storage must be non-null and aligned to " +
        std::to_string(LaunchStorage::kAlignment) + " bytes");
  }
  if (!isLoaded()) {
    return Status::NotInitialized("TensorIR device code is not loaded");
  }
  if (const char *reason = hostModule_->invokeCheck(args)) {
    return Status::InvalidArgument(reason);
  }
  NativeLaunchContext context{kernels_, artifact_->getKernels(), stream,
                              Status::Ok()};
  int32_t result =
      hostModule_->invoke(&context, launchNative, args, launchStorage);
  TIR_RETURN_IF_ERROR(context.status);
  if (result != 0) {
    return Status::InvalidArgument("Native host entry failed with status " +
                                   std::to_string(result));
  }
  return Status::Ok();
}
