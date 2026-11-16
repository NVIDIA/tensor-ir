// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Artifact/TensorIRArtifact.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringSet.h"

#include <utility>

using mlir::nv_tensor_ir::SmTarget;
using mlir::nv_tensor_ir::Status;
using mlir::nv_tensor_ir::StatusOr;

namespace tensor_ir::rt {

TensorIRArtifact::TensorIRArtifact(std::string moduleName, DeviceImage &&binary,
                                   SmTarget arch, std::vector<Kernel> kernels,
                                   std::vector<Entrypoint> entrypoints,
                                   HostModule hostModule,
                                   std::string remarksYaml)
    : remarksYaml_(std::move(remarksYaml)), moduleName(std::move(moduleName)),
      binary(std::move(binary)), hostModule(std::move(hostModule)), arch(arch),
      kernels(std::move(kernels)), entrypoints(std::move(entrypoints)) {}

StatusOr<std::unique_ptr<TensorIRArtifact>>
TensorIRArtifact::create(std::string moduleName, DeviceImage &&binary,
                         SmTarget arch, std::vector<Kernel> kernels,
                         std::vector<Entrypoint> entrypoints,
                         HostModule hostModule, std::string remarksYaml) {
  if (std::visit([](const auto &b) { return b.bytes.empty(); }, binary)) {
    return Status::InvalidArgument("TensorIRArtifact: binary is empty");
  }
  if (moduleName.empty() || moduleName.find('\0') != std::string::npos) {
    return Status::InvalidArgument("TensorIRArtifact: invalid module name");
  }
  if (kernels.empty() || entrypoints.empty()) {
    return Status::InvalidArgument(
        "TensorIRArtifact: kernels and entrypoints must be nonempty");
  }
  llvm::StringSet<> names;
  for (const Kernel &kernel : kernels) {
    if (kernel.name.empty() || kernel.name.find('\0') != std::string::npos ||
        !names.insert(kernel.name).second) {
      return Status::InvalidArgument(
          "TensorIRArtifact: invalid or duplicate kernel name");
    }
    if (kernel.staticGrid &&
        llvm::any_of(*kernel.staticGrid, [](int32_t dim) { return dim < 1; })) {
      return Status::InvalidArgument(
          "TensorIRArtifact: static grid dimensions must be at least 1");
    }
  }
  names.clear();
  for (const Entrypoint &entrypoint : entrypoints) {
    if (entrypoint.name.empty() ||
        entrypoint.name.find('\0') != std::string::npos ||
        !names.insert(entrypoint.name).second) {
      return Status::InvalidArgument(
          "TensorIRArtifact: invalid or duplicate entrypoint name");
    }
  }
  if (hostModule.bytes.empty() || hostModule.triple.empty() ||
      hostModule.triple.find('\0') != std::string::npos) {
    return Status::InvalidArgument(
        "TensorIRArtifact: invalid host module bytes or triple");
  }
  return std::unique_ptr<TensorIRArtifact>(new TensorIRArtifact(
      std::move(moduleName), std::move(binary), arch, std::move(kernels),
      std::move(entrypoints), std::move(hostModule), std::move(remarksYaml)));
}

} // namespace tensor_ir::rt
