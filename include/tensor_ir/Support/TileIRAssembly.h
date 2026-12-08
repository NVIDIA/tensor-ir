// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef TENSOR_IR_COMPILER_CUDATILE_TILEIRASSEMBLY_H
#define TENSOR_IR_COMPILER_CUDATILE_TILEIRASSEMBLY_H

#include "tensor_ir/Options/Options.h"
#include "tensor_ir/Support/Status.h"
#include "tensor_ir/Utils/ComputeCapability.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"

#include "cuda_tile/Bytecode/Common/Version.h"
#include <optional>

namespace mlir::nv_tensor_ir {

enum class TileIRAssemblerProvider {
  /// Use the build's default assembler, selecting an executable when remarks
  /// or an explicit tileirasPath are requested.
  Automatic,
};

/// Assemble TileIR bytecode for the target, checking bytecodeVersion if given.
/// Returns std::nullopt when the assembler is unavailable or incompatible;
/// other assembly failures are errors. Automatic selection uses executable
/// assembly without fallback for remarks or an explicit tileirasPath.
/// Executable lookup uses tileirasPath, getCudaToolkitPath()/bin, then PATH.
/// Append opaque YAML to remarksStream and write it to remarksOutputFile
/// (empty for stderr, "-" for stdout). When `setSingleProcessAffinity` is true
/// on Linux, subprocess invocations pin the child to one CPU so assembly avoids
/// spawning a host-wide thread pool.
StatusOr<std::optional<llvm::SmallVector<char, 0>>> assembleTileIRToCubin(
    llvm::ArrayRef<char> bytecode, SmTarget target,
    std::optional<mlir::cuda_tile::BytecodeVersion> bytecodeVersion,
    const CompilerInvocation &options, llvm::raw_ostream &remarksStream,
    TileIRAssemblerProvider assembler = TileIRAssemblerProvider::Automatic,
    bool setSingleProcessAffinity = true);

} // namespace mlir::nv_tensor_ir

#endif // TENSOR_IR_COMPILER_CUDATILE_TILEIRASSEMBLY_H
