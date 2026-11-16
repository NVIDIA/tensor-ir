// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/// TensorIRArtifact - the persistent compile product for TensorIR's CudaTile
/// backend.

#ifndef TENSOR_IR_ARTIFACT_TENSORIRARTIFACT_H
#define TENSOR_IR_ARTIFACT_TENSORIRARTIFACT_H

#include "tensor_ir/Artifact/KernelMetadata.h"
#include "tensor_ir/Support/Status.h"
#include "tensor_ir/Utils/ComputeCapability.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include "cuda_tile/Bytecode/Common/Version.h"
#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace tensor_ir::rt {

/// A real cubin -- no bytecode version, since it's not TileIR bytecode.
struct Cubin {
  llvm::SmallVector<char, 0> bytes;

  bool operator==(const Cubin &other) const { return bytes == other.bytes; }
};

/// TileIR bytecode. `version` is absent when it's genuinely unknown to us
/// (e.g. loaded from a file outside the normal compile path) -- the
/// bytecode itself still encodes its own version internally.
struct TileIRBytecode {
  llvm::SmallVector<char, 0> bytes;
  std::optional<::mlir::cuda_tile::BytecodeVersion> version;

  bool operator==(const TileIRBytecode &other) const {
    return bytes == other.bytes && version == other.version;
  }
};

/// The kernel binary itself: either a cubin, or TileIR bytecode (whose
/// version may or may not be known).
using DeviceImage = std::variant<Cubin, TileIRBytecode>;

/// Relocatable native host code implementing HostRuntimeAbi.h.
struct HostModule {
  llvm::SmallVector<char, 0> bytes;
  std::string triple;

  bool operator==(const HostModule &other) const {
    return bytes == other.bytes && triple == other.triple;
  }
};

/// Metadata for one device kernel. Its index is the native launch ordinal.
struct Kernel {
  std::string name;
  bool usesPDL = false;
  /// Launch grid fixed at compile time. Absent when only the native host code
  /// can compute the grid.
  std::optional<std::array<int32_t, 3>> staticGrid;

  bool operator==(const Kernel &other) const {
    return name == other.name && usesPDL == other.usesPDL &&
           staticGrid == other.staticGrid;
  }
};

/// One invocable function and its logical input/output signature.
struct Entrypoint {
  /// Name runtimes select the entrypoint by, such as the source graph name. It
  /// also names the entrypoint's native host symbols.
  std::string name;
  std::vector<ArgDesc> args;

  bool operator==(const Entrypoint &other) const {
    return name == other.name && args == other.args;
  }
};

/// Validated device image, kernel records, invocable functions, and host object.
class TensorIRArtifact final {
public:
  friend class TensorIRArtifactEncoder;

  static ::mlir::nv_tensor_ir::StatusOr<std::unique_ptr<TensorIRArtifact>>
  create(std::string moduleName, DeviceImage &&binary,
         ::mlir::nv_tensor_ir::SmTarget arch, std::vector<Kernel> kernels,
         std::vector<Entrypoint> entrypoints, HostModule hostModule,
         std::string remarksYaml = {});

  TensorIRArtifact(const TensorIRArtifact &) = default;
  TensorIRArtifact &operator=(const TensorIRArtifact &) = delete;
  TensorIRArtifact(TensorIRArtifact &&) = default;
  TensorIRArtifact &operator=(TensorIRArtifact &&) = delete;
  ~TensorIRArtifact() = default;

  bool operator==(const TensorIRArtifact &other) const {
    return moduleName == other.moduleName && binary == other.binary &&
           arch == other.arch && kernels == other.kernels &&
           entrypoints == other.entrypoints && hostModule == other.hostModule &&
           remarksYaml_ == other.remarksYaml_;
  }

  const std::string &getModuleName() const { return moduleName; }
  const std::vector<Kernel> &getKernels() const { return kernels; }
  const std::vector<Entrypoint> &getEntrypoints() const { return entrypoints; }
  const HostModule &getHostModule() const { return hostModule; }
  /// LLVM remark YAML preserved by copying and serialization.
  /// Empty when disabled or no records were emitted.
  llvm::StringRef getRemarks() const { return remarksYaml_; }

  const DeviceImage &getDeviceImage() const { return binary; }
  llvm::ArrayRef<char> getDeviceImageBytes() const {
    return std::visit(
        [](const auto &code) { return llvm::ArrayRef<char>(code.bytes); },
        binary);
  }
  ::mlir::nv_tensor_ir::SmTarget getArch() const { return arch; }

private:
  TensorIRArtifact(std::string moduleName, DeviceImage &&binary,
                   ::mlir::nv_tensor_ir::SmTarget arch,
                   std::vector<Kernel> kernels,
                   std::vector<Entrypoint> entrypoints, HostModule hostModule,
                   std::string remarksYaml);

  std::string remarksYaml_;
  std::string moduleName;
  DeviceImage binary;
  HostModule hostModule;
  ::mlir::nv_tensor_ir::SmTarget arch;
  std::vector<Kernel> kernels;
  std::vector<Entrypoint> entrypoints;
};

} // namespace tensor_ir::rt

#endif // TENSOR_IR_ARTIFACT_TENSORIRARTIFACT_H
