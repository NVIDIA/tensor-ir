// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef TENSOR_IR_SUPPORT_CUDA_API_H
#define TENSOR_IR_SUPPORT_CUDA_API_H

#include "tensor_ir/Support/Status.h"

#include "cuda.h"
#include <cstddef>
#include <string>

namespace mlir::nv_tensor_ir::cuda {

namespace driver {

/// Return the CUDA driver version encoded as major * 1000 + minor * 10.
StatusOr<int> getVersion();

/// Return the current context's device compute capability as major * 10 + minor.
/// The caller must make a CUDA context current.
StatusOr<int> getCurrentDeviceComputeCapability();

/// Return the active CUDA device's compute capability as major * 10 + minor.
/// Uses the current CUDA context's device when a context is current; otherwise
/// initializes the CUDA driver and queries visible device 0.
StatusOr<int> getActiveDeviceComputeCapability();

/// Load CUDA device code through the CUDA Library API. Returns NotSupported
/// when the driver rejects the device image, for example because it cannot
/// parse or JIT compile it, NotInitialized when the CUDA driver library is
/// unavailable, and CudaError for other failures.
StatusOr<CUlibrary> loadLibrary(const void *deviceCode);

/// Resolve a kernel by name from a loaded CUDA library. Returns NotFound when
/// the library has no kernel with that name, NotSupported when the driver
/// rejects the device image while loading the kernel lazily, and CudaError for
/// other failures.
StatusOr<CUkernel> getKernel(CUlibrary library, const char *name);

/// Resolve a kernel's function in the current context, forcing compilation.
/// Returns NotSupported for device-image rejections and CudaError for other
/// failures. The caller must make the target context current.
StatusOr<CUfunction> getFunction(CUkernel kernel);

/// Unload a CUDA library.
Status unloadLibrary(CUlibrary library);

/// Launch a kernel through the extended CUDA launch API.
Status launchKernel(const CUlaunchConfig &config, CUkernel kernel,
                    void **kernelParams);

} // namespace driver

namespace runtime {

/// CUDA device properties currently consumed by TensorIR.
struct DeviceProperties {
  std::string name;
  int major = 0;
  int minor = 0;
  int multiprocessorCount = 0;
  std::size_t sharedMemoryPerMultiprocessor = 0;
  int l2CacheSize = 0;
};

/// Opaque CUDA Runtime event handle.
class Event {
public:
  Event(void *handle) : handle(handle) {}

  void *getNativeHandle() const { return handle; }

  operator bool() const { return handle != nullptr; }
  bool operator==(const Event &other) const { return handle == other.handle; }
  bool operator!=(const Event &other) const { return handle != other.handle; }

private:
  void *handle = nullptr;
};

/// Initialize the CUDA Runtime for the current process.
Status initialize();

/// Return the number of CUDA devices visible to the process.
StatusOr<int> getDeviceCount();

/// Return the current CUDA device ordinal.
StatusOr<int> getDevice();

/// Return the compute capability of a CUDA device.
StatusOr<DeviceProperties> getDeviceProperties(int device);

/// Allocate CUDA device memory.
StatusOr<void *> allocate(std::size_t sizeInBytes);

/// Release CUDA device memory.
Status free(void *ptr);

/// Fill CUDA device memory with a byte value.
Status memset(void *ptr, int value, std::size_t sizeInBytes);

/// Copy host memory to CUDA device memory.
Status copyHostToDevice(void *dst, const void *src, std::size_t sizeInBytes);

/// Copy CUDA device memory to host memory.
Status copyDeviceToHost(void *dst, const void *src, std::size_t sizeInBytes);

/// Wait for preceding work on the current CUDA device to complete.
Status synchronizeDevice();

/// Create a CUDA event.
StatusOr<Event> createEvent();

/// Destroy a CUDA event.
Status destroyEvent(Event event);

/// Record a CUDA event on the default stream.
Status recordEvent(Event event);

/// Wait for a CUDA event to complete.
Status synchronizeEvent(Event event);

/// Return elapsed milliseconds between two CUDA events.
StatusOr<float> getElapsedTime(Event start, Event end);

} // namespace runtime
} // namespace mlir::nv_tensor_ir::cuda

#endif // TENSOR_IR_SUPPORT_CUDA_API_H
