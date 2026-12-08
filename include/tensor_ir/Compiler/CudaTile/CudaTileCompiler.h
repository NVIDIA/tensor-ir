// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/// CudaTileCompiler - Compiler backend for CudaTile

#ifndef TENSOR_IR_COMPILER_CUDATILECOMPILER_H
#define TENSOR_IR_COMPILER_CUDATILECOMPILER_H

#include "tensor_ir/Compiler/Compiler.h"
#include "tensor_ir/Options/Options.h"
#include "tensor_ir/Support/Status.h"
#include "tensor_ir/Support/TileIRAssembly.h"

#include "mlir/IR/BuiltinOps.h"

#include <cstdint>
#include <vector>

namespace tensor_ir {

/// A complete tile configuration. `shape` concatenates the tile extents of
/// normalized computation regions in IR order. Candidates are ordered by the
/// sum of their per-region candidate ranks.
struct TileCandidate {
  std::vector<int32_t> shape;
};

} // namespace tensor_ir

namespace mlir::nv_tensor_ir::backend::cuda_tile {

/// CudaTileCompiler - Compiles TensorIR MLIR to CudaTile artifacts
class CudaTileCompiler : public ICompiler {
public:
  explicit CudaTileCompiler(
      TileIRAssemblerProvider assembler = TileIRAssemblerProvider::Automatic)
      : assembler_(assembler) {}

  StatusOr<std::unique_ptr<::tensor_ir::rt::TensorIRArtifact>>
  compile(mlir::ModuleOp module, const CompilerInvocation &options) override;

  FailureOr<OwningOpRef<ModuleOp>>
  lower(mlir::ModuleOp module, const CompilerInvocation &options) override;

  /// XLA integration contract: keep this lightweight and coordinate before
  /// changing the signature or semantics.
  bool canCompile(mlir::ModuleOp module,
                  const CompilerInvocation &options) const override;

  /// Analyze a graph and return complete tile configurations ordered
  /// best-first. Generated configurations are recorded as the graph's
  /// `tile_candidates`; the graph is otherwise unchanged. Requires exactly one
  /// graph and a positive maxTileCandidates or a tile hint. Returns no
  /// candidates when options supplies an explicit tile size.
  StatusOr<std::vector<::tensor_ir::TileCandidate>>
  analyzeModule(mlir::ModuleOp module, const CompilerInvocation &options);

private:
  TileIRAssemblerProvider assembler_;
};

} // namespace mlir::nv_tensor_ir::backend::cuda_tile

#endif // TENSOR_IR_COMPILER_CUDATILECOMPILER_H
