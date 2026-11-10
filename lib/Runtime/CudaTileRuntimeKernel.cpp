// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Runtime/CudaTile/CudaTileRuntimeKernel.h"

#include "tensor_ir/Support/CudaApi.h"
#include "tensor_ir/Support/TileIRAssembly.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"

#include "NativeHostModule.h"
#include <array>
#include <limits>
#include <string>
#include <utility>

using namespace tensor_ir::rt;

StatusOr<llvm::SmallVector<int64_t>>
tensor_ir::rt::packNativeHostArgs(const KernelMetadata &metadata,
                                  PackedArgs args) {
  if (args.size() < 0 ||
      static_cast<size_t>(args.size()) != metadata.args.size()) {
    return Status::InvalidArgument("Native host argument count mismatch");
  }
  llvm::SmallVector<int64_t> packed;
  for (auto [i, argument] : llvm::enumerate(metadata.args)) {
    const Any *value = args[i];
    if (!value) {
      return Status::InvalidArgument(
          "Native host argument index out of bounds");
    }
    if (const auto *scalarDesc = std::get_if<ScalarArgDesc>(&argument)) {
      if (value->typeIndex != TypeIndex::kScalar ||
          value->scalar.type != scalarDesc->elementType) {
        return Status::InvalidArgument("Native host scalar type mismatch");
      }
      packed.push_back(value->scalar.bits);
      continue;
    }
    const auto *desc = std::get_if<TensorArgDesc>(&argument);
    if (!desc) {
      return Status::InvalidArgument("Unsupported native host argument kind");
    }
    const TensorView *view =
        value->typeIndex == TypeIndex::kTensor ? &value->tensorView : nullptr;
    if ((!view && value->typeIndex != TypeIndex::kPointer) ||
        (view &&
         (view->ndim != desc->rank() || (view->ndim && !view->shape)))) {
      return Status::InvalidArgument(
          "Native host tensor rank or type mismatch");
    }
    packed.push_back(
        reinterpret_cast<intptr_t>(view ? view->data : value->ptr));
    llvm::SmallVector<int64_t> shape, strides(desc->rank());
    for (int d = 0; d < desc->rank(); ++d) {
      int64_t size = view ? view->shape[d] : desc->shape()[d];
      if (size < 0 || (desc->shape()[d] != TensorArgDesc::kDynamic &&
                       size != desc->shape()[d])) {
        return Status::InvalidArgument("Native host tensor shape mismatch");
      }
      shape.push_back(size);
    }
    int64_t contiguousStride = 1;
    for (int d = desc->rank() - 1; d >= 0; --d) {
      int64_t stride =
          view && view->stride
              ? view->stride[d]
              : (!view && desc->hasExplicitStrides() ? desc->strides()[d]
                                                     : contiguousStride);
      // Singleton dimensions never advance the address, so their strides may
      // differ from the compiled layout (for example after a reshape).
      if (stride < 0 ||
          (shape[d] != 1 &&
           ((desc->hasExplicitStrides() &&
             desc->strides()[d] != TensorArgDesc::kDynamic &&
             stride != desc->strides()[d]) ||
            (!desc->hasExplicitStrides() && stride != contiguousStride)))) {
        return Status::InvalidArgument("Native host tensor stride mismatch");
      }
      strides[d] = stride;
      if (d > 0) {
        if (shape[d] &&
            contiguousStride > std::numeric_limits<int64_t>::max() / shape[d]) {
          return Status::InvalidArgument("Native host tensor stride overflow");
        }
        contiguousStride *= shape[d];
      }
    }
    packed.append(shape);
    packed.append(strides);
  }
  if (packed.size() > std::numeric_limits<uint32_t>::max()) {
    return Status::InvalidArgument(
        "Native host packed argument count overflow");
  }
  return packed;
}
namespace tensor_ir::rt {
namespace cuda = ::mlir::nv_tensor_ir::cuda;
using mlir::nv_tensor_ir::SmTarget;

/// Inline buffer size for SmallVectors holding kernel arguments.
static constexpr unsigned kMaxInlineKernelArgs = 128;

CudaTileRuntimeKernel::CudaTileRuntimeKernel(
    std::shared_ptr<const TensorIRArtifact> artifact)
    : artifact_(std::move(artifact)),
      argPacker_(artifact_->getLaunchMetadata()) {
  if (!artifact_->getDeviceImage()) {
    return;
  }
  using Acc = RuntimeOperandAccessor;
  if (const auto &staticGrid = artifact_->getStaticGrid()) {
    gridComputer_ = std::make_unique<StaticGridComputer<Acc>>(*staticGrid);
  } else {
    gridComputer_ = std::make_unique<TileBasedGridComputer<Acc>>(
        artifact_->getLaunchMetadata());
  }
}

CudaTileRuntimeKernel::~CudaTileRuntimeKernel() { (void)releaseResources(); }

StatusOr<std::unique_ptr<CudaTileRuntimeKernel>>
CudaTileRuntimeKernel::load(std::shared_ptr<const TensorIRArtifact> artifact) {
  if (!artifact) {
    return Status::InvalidArgument("TensorIR artifact is null");
  }

  int deviceComputeCapability = 0;
  if (artifact->getDeviceImage()) {
    TIR_ASSIGN_OR_RETURN(deviceComputeCapability,
                         cuda::driver::getCurrentDeviceComputeCapability());
    const auto target = artifact->getArch();
    if (!target.validateCodegenTargetCompatibility(deviceComputeCapability)) {
      return Status::NotSupported(
          "Kernel target " + target.toString() +
          " is incompatible with a CUDA device of compute capability " +
          std::to_string(deviceComputeCapability));
    }
  }
  std::unique_ptr<CudaTileRuntimeKernel> kernel(
      new CudaTileRuntimeKernel(std::move(artifact)));
  if (const auto &host = kernel->artifact_->getHostModule()) {
    TIR_ASSIGN_OR_RETURN(
        kernel->hostModule_,
        NativeHostModule::load(*host, kernel->artifact_->getEntrypointName()));
  }
  if (kernel->artifact_->getDeviceImage()) {
    TIR_RETURN_IF_ERROR(kernel->loadDeviceCode(deviceComputeCapability));
  }
  return kernel;
}

Status
CudaTileRuntimeKernel::unload(std::unique_ptr<CudaTileRuntimeKernel> kernel) {
  if (!kernel) {
    return Status::Ok();
  }
  return kernel->releaseResources();
}

Status CudaTileRuntimeKernel::releaseResources() {
  hostModule_.reset();
  kernel_ = nullptr;
  CUlibrary library = std::exchange(library_, nullptr);
  if (!library) {
    return Status::Ok();
  }
  return cuda::driver::unloadLibrary(library);
}

Status CudaTileRuntimeKernel::loadLibrary(llvm::ArrayRef<char> code,
                                          bool forceCompilation) {
  TIR_ASSIGN_OR_RETURN(CUlibrary library,
                       cuda::driver::loadLibrary(code.data()));
  StatusOr<CUkernel> kernel =
      cuda::driver::getKernel(library, artifact_->getFuncName().c_str());
  if (!kernel.ok()) {
    (void)cuda::driver::unloadLibrary(library);
    return kernel.status();
  }
  if (forceCompilation) {
    auto function = cuda::driver::getFunction(*kernel);
    if (!function.ok()) {
      (void)cuda::driver::unloadLibrary(library);
      return function.status();
    }
  }
  library_ = library;
  kernel_ = *kernel;
  return Status::Ok();
}

Status CudaTileRuntimeKernel::loadDeviceCode(int deviceComputeCapability) {
  const auto &image = *artifact_->getDeviceImage();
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
  TIR_ASSIGN_OR_RETURN(auto cubin, ::mlir::nv_tensor_ir::assembleTileIRToCubin(
                                       tileir.bytes, *deviceTarget,
                                       tileir.version, {}, llvm::nulls()));
  if (cubin) {
    return loadLibrary(*cubin);
  }
  return driverStatus;
}

Status CudaTileRuntimeKernel::checkSupport(PackedArgs args) const {
  if (artifact_->getHostModule()) {
    return packNativeHostArgs(artifact_->getLaunchMetadata(), args).status();
  }
  // TODO: Validate interpreter arguments match kernel signature
  return Status::Ok();
}

size_t CudaTileRuntimeKernel::queryWorkspaceSize(PackedArgs /*args*/) const {
  // TODO: Calculate workspace size from kernel metadata
  return 0;
}

namespace {
Status launchCudaKernel(CUkernel kernel, Stream stream,
                        const TensorIRLaunchConfigV1 &launch, void **params,
                        bool usesPDL) {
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

struct NativeLaunchContext {
  CUkernel kernel;
  Stream stream;
  bool usesPDL;
  Status status;
};

int32_t launchNative(void *userData, uint32_t ordinal,
                     const TensorIRLaunchConfigV1 *config,
                     void *const *params) noexcept {
  auto &context = *static_cast<NativeLaunchContext *>(userData);
  if (ordinal != 0 || !config || !context.kernel) {
    context.status = Status::InvalidArgument(
        "Invalid native host kernel ordinal or launch configuration");
  } else {
    context.status =
        launchCudaKernel(context.kernel, context.stream, *config,
                         const_cast<void **>(params), context.usesPDL);
  }
  return context.status.ok() ? 0 : -3;
}
} // namespace

Status CudaTileRuntimeKernel::launchDevice(GridDims grid,
                                           llvm::ArrayRef<void *> parameters,
                                           Stream stream) const {
  if (parameters.size() != static_cast<size_t>(argPacker_.numKernelArgs())) {
    return Status::InvalidArgument("Kernel argument count mismatch");
  }
  if (grid.x < 0 || grid.y < 0 || grid.z < 0) {
    return Status::InvalidArgument(
        "Kernel grid dimensions must not be negative");
  }
  if (!artifact_->getDeviceImage()) {
    return Status::Ok();
  }
  TensorIRLaunchConfigV1 config{{static_cast<uint32_t>(grid.x),
                                 static_cast<uint32_t>(grid.y),
                                 static_cast<uint32_t>(grid.z)},
                                {1, 1, 1},
                                0};
  return launchCudaKernel(kernel_, stream, config,
                          const_cast<void **>(parameters.data()),
                          artifact_->usesPDL());
}

Status CudaTileRuntimeKernel::launch(PackedArgs args, Workspace workspace,
                                     Stream stream) const {
  (void)workspace;
  if (hostModule_) {
    TIR_ASSIGN_OR_RETURN(
        auto packed, packNativeHostArgs(artifact_->getLaunchMetadata(), args));
    NativeLaunchContext context{kernel_, stream, artifact_->usesPDL(),
                                Status::Ok()};
    TensorIRHostRuntimeV1 runtime{sizeof(TensorIRHostRuntimeV1),
                                  TENSOR_IR_HOST_ABI_VERSION_1, &context,
                                  launchNative};
    int32_t result = hostModule_->invoke(runtime, packed);
    TIR_RETURN_IF_ERROR(context.status);
    if (result != 0) {
      return Status::InvalidArgument("Native host entry failed with status " +
                                     std::to_string(result));
    }
    return Status::Ok();
  }

  const auto &metadata = artifact_->getLaunchMetadata();
  if (args.size() < 0 ||
      static_cast<size_t>(args.size()) != metadata.args.size()) {
    return Status::InvalidArgument("Kernel argument count mismatch");
  }
  for (auto [index, desc] : llvm::enumerate(metadata.args)) {
    const auto *tensor = std::get_if<TensorArgDesc>(&desc);
    const Any *arg = args[index];
    if (!tensor || arg->typeIndex == TypeIndex::kPointer) {
      continue;
    }
    if (arg->typeIndex != TypeIndex::kTensor) {
      return Status::InvalidArgument("Kernel tensor argument type mismatch");
    }
    const TensorView &view = arg->tensorView;
    if (view.ndim != tensor->rank() || (view.ndim && !view.shape)) {
      return Status::InvalidArgument("Kernel tensor rank mismatch");
    }
    if (llvm::any_of(llvm::ArrayRef(view.shape, view.ndim),
                     [](int64_t extent) { return extent < 0; })) {
      return Status::InvalidArgument(
          "Kernel tensor extents must not be negative");
    }
  }

  if (!artifact_->getDeviceImage()) {
    return Status::Ok();
  }

  RuntimeOperandAccessor acc{args};

  // Pack arguments according to the compiled signature.
  int32_t numArgs = argPacker_.numKernelArgs();
  llvm::SmallVector<int64_t, kMaxInlineKernelArgs> argValues(numArgs);
  int32_t packed = argPacker_.packArgs(acc, argValues);
  if (packed < 0) {
    return Status::InvalidArgument("Failed to pack kernel arguments");
  }

  GridDims grid = gridComputer_->computeGrid(acc);

  // Build the pointer-to-arg array required by cuLaunchKernelEx.
  llvm::SmallVector<void *, kMaxInlineKernelArgs> kernelParams(numArgs);
  for (int32_t i = 0; i < numArgs; ++i) {
    kernelParams[i] = &argValues[i];
  }

  TensorIRLaunchConfigV1 config{{static_cast<uint32_t>(grid.x),
                                 static_cast<uint32_t>(grid.y),
                                 static_cast<uint32_t>(grid.z)},
                                {1, 1, 1},
                                0};
  return launchCudaKernel(kernel_, stream, config, kernelParams.data(),
                          artifact_->usesPDL());
}

} // namespace tensor_ir::rt
