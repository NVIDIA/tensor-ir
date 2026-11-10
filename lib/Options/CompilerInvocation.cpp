// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Options/BytecodeVersionOptions.h"
#include "tensor_ir/Options/Options.h"

#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TargetParser/Host.h"
#include "llvm/TargetParser/Triple.h"

#include <cassert>

namespace mlir::nv_tensor_ir {

FailureOr<ComputeCapability>
CompilerInvocation::getCodegenComputeCapability() const {
  FailureOr<SmTarget> kernelTarget = getKernelSmTarget();
  if (failed(kernelTarget)) {
    return failure();
  }
  if (deviceTarget.codegenTarget == 0) {
    return kernelTarget->getComputeCapability();
  }
  std::optional<ComputeCapability> codegenTarget =
      symbolizeComputeCapability(deviceTarget.codegenTarget);
  if (!codegenTarget || !kernelTarget->validateCodegenTargetCompatibility(
                            deviceTarget.codegenTarget)) {
    return failure();
  }
  return *codegenTarget;
}

std::string CompilerInvocation::toShaderNameSuffix() const {
  CompilerInvocation cacheOptions = *this;
  cacheOptions.debug = {};
  cacheOptions.optimizationRemarks = {};
  if (FailureOr<ComputeCapability> codegenTarget =
          getCodegenComputeCapability();
      succeeded(codegenTarget)) {
    cacheOptions.deviceTarget.codegenTarget = toCcInt(*codegenTarget);
  }
  std::string serialized = cacheOptions.toString();
  serialized +=
      " host-triple=" + getHostTriple(codegen.hostArch, codegen.hostOS).str();
  std::string suffix;
  llvm::raw_string_ostream os(suffix);
  os << deviceTarget.kernelTarget << "_opts_"
     << llvm::format_hex_no_prefix(
            llvm::xxh3_64bits(llvm::StringRef(serialized)), 16);
  return os.str();
}

namespace {
bool supportsNativeHostCodegen(const CompilerInvocation &options) {
  bool ossCudaTile =
      options.codegen.compilerBackend == CompilerBackend::Auto ||
      options.codegen.compilerBackend == CompilerBackend::CudaTile;
  return ossCudaTile && options.cudaTile.codegenStrategy ==
                            CudaTileCodegenStrategy::LayoutPropagation;
}
} // namespace

HostTarget CompilerInvocation::getEffectiveHostTarget() const {
  if (codegen.hostTarget != HostTarget::Auto) {
    return codegen.hostTarget;
  }
  return supportsNativeHostCodegen(*this) ? HostTarget::Native
                                          : HostTarget::Interpreter;
}

Status CompilerInvocation::validate() const {
  TIR_ASSIGN_OR_RETURN(auto remarks, resolveRemarkFilters(optimizationRemarks));
  FailureOr<SmTarget> target = getKernelSmTarget();
  if (failed(target)) {
    return Status::InvalidArgument("Invalid target SM '" +
                                   deviceTarget.kernelTarget + "'");
  }

  if (auto error = validateComponents()) {
    return Status::InvalidArgument(*error);
  }

  if (codegen.hostTarget == HostTarget::Native &&
      !supportsNativeHostCodegen(*this)) {
    return Status::InvalidArgument(
        "host-target=native requires layout propagation with the OSS "
        "CUDA Tile backend");
  }

  FailureOr<ComputeCapability> codegenTarget = getCodegenComputeCapability();
  if (failed(codegenTarget)) {
    return Status::InvalidArgument("Codegen compute capability " +
                                   std::to_string(deviceTarget.codegenTarget) +
                                   " is incompatible with kernel target '" +
                                   deviceTarget.kernelTarget + "'");
  }

  const int32_t targetCc = target->getComputeCapabilityVersion();
  if (cudaTile.autoGdcInsertion == AutoGdcInsertion::Conservative &&
      targetCc >= toCcInt(ComputeCapability::Sm90)) {
    TIR_ASSIGN_OR_RETURN(
        auto version,
        backend::cuda_tile::resolveBytecodeVersion(cudaTile.bytecodeVersion));
    auto minimumVersion = mlir::cuda_tile::BytecodeVersion::fromVersion(13, 4);
    assert(minimumVersion && "CUDA Tile bytecode 13.4 must be supported");
    if (version < *minimumVersion) {
      return Status::InvalidArgument(
          "auto-gdc-insertion=conservative requires CUDA Tile bytecode 13.4 "
          "or newer; target is " +
          version.toString());
    }
  }

  if (cudaTile.persistenceMode == PersistenceMode::Static &&
      cudaTile.smCount <= 0) {
    return Status::InvalidArgument(
        "Static persistent kernels require smCount > 0, but got " +
        std::to_string(cudaTile.smCount));
  }

  if (targetCc >= toCcInt(ComputeCapability::Sm90)) {
    if (cudaTile.artifactKind == ArtifactKind::Cubin &&
        target->getPortability() != ArchPortability::arch_conditional) {
      return Status::InvalidArgument(
          "Cubin requires an arch-conditional target");
    }
  }

  return Status::Ok();
}

std::string CompilerInvocation::getCudaToolkitPath() const {
  if (!codegen.cudaToolkitPath.empty()) {
    return codegen.cudaToolkitPath;
  }
  if (char const *cudaRoot = std::getenv("CUDA_ROOT")) {
    return cudaRoot;
  }
  return "";
}

} // namespace mlir::nv_tensor_ir

llvm::Triple mlir::nv_tensor_ir::getHostTriple(HostArch hostArch,
                                               HostOS hostOS) {
  llvm::Triple triple;
  if (hostArch == HostArch::Native) {
    triple = llvm::Triple(llvm::sys::getProcessTriple());
  } else {
    triple.setArch(hostArch == HostArch::X86_64 ? llvm::Triple::x86_64
                                                : llvm::Triple::aarch64);
    triple.setVendor(llvm::Triple::UnknownVendor);
    triple.setOS(hostOS == HostOS::Windows ? llvm::Triple::Win32
                                           : llvm::Triple::Linux);
    llvm::Triple process(llvm::sys::getProcessTriple());
    triple.setEnvironment(
        triple.getOS() == process.getOS()
            ? process.getEnvironment()
            : (triple.isOSWindows() ? llvm::Triple::MSVC : llvm::Triple::GNU));
  }
  // Match TileIR host functions: ELF avoids COFF relocation issues on Windows.
  triple.setObjectFormat(llvm::Triple::ELF);
  return triple;
}
