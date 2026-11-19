// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef TENSOR_IR_ANALYSIS_TILEANALYZER_H
#define TENSOR_IR_ANALYSIS_TILEANALYZER_H

#include "tensor_ir/Analysis/GpuArchitecture.h"
#include "tensor_ir/Dialect/TensorIR.h"
#include "tensor_ir/Utils/Utils.h"

#include <optional>
#include <string>

namespace mlir::nv_tensor_ir {

/// Determines tile sizes for pointwise operations
///
/// This class implements a straightforward algorithm to determine tile sizes
/// for tensor operations on GPUs, focusing on enabling efficient execution
/// while letting the compiler handle resource allocation.
class TileAnalyzer {
public:
  /// Construct a new TileAnalyzer object
  TileAnalyzer(const GpuArchitecture &gpu);

  /// Analyze and determine optimal tile size
  ///
  /// \returns Tile sizes for each dimension, or failure if the tiling heuristic
  /// could not produce a tile size that is valid for \p tensor_shape.
  FailureOr<llvm::SmallVector<DimSize>>
  analyzeTileSize(llvm::ArrayRef<DimSize> tensor_shape,
                  llvm::ArrayRef<DimSize> tensor_strides,
                  DimSize element_size_bytes,
                  llvm::ArrayRef<size_t> reduction_dims = {});

  /// Get explanation of tile size calculation
  ///
  /// \returns Explanation string, or std::nullopt if tile size analysis has not
  /// succeeded yet.
  std::optional<std::string> getTileExplanation() const;

  /// Check if tile size has been calculated
  bool isTileSizeCalculated() const;

  /// Check if a tile size is valid
  ///
  /// Each dimension of a valid tile size must be a power-of-two >= 1 and <=
  /// PowerOf2Ceil(tensor_dim) where tensor_dim is the corresponding dimension of
  /// the tensor.
  ///
  /// The tile size is also reported invalid (returns false) when \p tensor_shape
  /// is itself degenerate: a rank mismatch with \p tile_size or a non-positive
  /// dimension. The RankedTensorType verifier does not forbid such shapes, so they can
  /// originate from user input; this is a recoverable "invalid" answer rather
  /// than a hard error.
  bool isValidTileSize(llvm::ArrayRef<DimSize> tile_size,
                       llvm::ArrayRef<DimSize> tensor_shape,
                       DimSize element_size_bytes) const;

private:
  GpuArchitecture gpu_;
  std::optional<std::string> tileExplanation_;
  std::optional<llvm::SmallVector<DimSize>> cachedTileSize_;
};

/// Analyzes and determines the optimal tile size for a given graph
///
/// \returns The optimal tile size, or failure if the graph signature cannot be
/// analyzed (non-tensor argument, no argument/result, or a non-static shape) or
/// if no valid tile size could be determined. A diagnostic is emitted on the
/// graph for every failure case.
FailureOr<llvm::SmallVector<DimSize>>
analyzeTileSizeForGraph(TileAnalyzer &tile_analyzer,
                        mlir::nv_tensor_ir::GraphOp graph_op);

} // namespace mlir::nv_tensor_ir

#endif // TENSOR_IR_ANALYSIS_TILEANALYZER_H
