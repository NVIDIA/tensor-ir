// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef TENSOR_IR_ANALYSIS_GPUARCHITECTURE_H
#define TENSOR_IR_ANALYSIS_GPUARCHITECTURE_H

#include "tensor_ir/Utils/ComputeCapability.h"
#include "tensor_ir/Utils/Utils.h"

#include <cstdint>

namespace mlir::nv_tensor_ir {

/// GPU parameters used by tiling heuristics.
class GpuArchitecture {
public:
  /// Default warp size for NVIDIA GPUs.
  static constexpr DimSize kDefaultWarpSize = 32;
  /// Default L1 cache line size in bytes.
  static constexpr DimSize kDefaultL1CacheLineSize = 128;
  /// Default compute capability used for architecture-aware heuristics.
  static constexpr ComputeCapability kDefaultComputeCapability =
      ComputeCapability::Sm100;

  GpuArchitecture()
      : warpSize(kDefaultWarpSize), l1CacheLineSize(kDefaultL1CacheLineSize),
        computeCapability(kDefaultComputeCapability),
        numSMs(getDefaultSMCount(kDefaultComputeCapability)) {}

  /// Constructs the parameters for the given GPU. A non-positive \p numSMs
  /// selects the fallback SM count for \p computeCapability.
  GpuArchitecture(
      DimSize warpSize, DimSize l1CacheLineSize,
      ComputeCapability computeCapability = kDefaultComputeCapability,
      int64_t numSMs = 0)
      : warpSize(warpSize), l1CacheLineSize(l1CacheLineSize),
        computeCapability(computeCapability),
        numSMs(numSMs > 0 ? numSMs : getDefaultSMCount(computeCapability)) {}

  /// Size of a warp.
  DimSize warpSize;
  /// L1 cache line size in bytes.
  DimSize l1CacheLineSize;
  /// Compute capability.
  ComputeCapability computeCapability;
  /// Number of SMs on the target GPU.
  int64_t numSMs;

private:
  /// Conservative SM count fallback when runtime value is unavailable.
  /// SM count varies by SKU within an architecture; these are representative
  /// values for the flagship chip of each generation.
  static int64_t getDefaultSMCount(ComputeCapability cc) {
    const int ccVersion = toCcInt(cc);
    if (ccVersion >= 120) {
      return 148;
    }
    if (ccVersion >= 100) {
      return 132;
    }
    if (ccVersion >= 90) {
      return 132;
    }
    if (ccVersion >= 80) {
      return 108;
    }
    if (ccVersion >= 75) {
      return 80;
    }
    return 64;
  }
};

} // namespace mlir::nv_tensor_ir

#endif // TENSOR_IR_ANALYSIS_GPUARCHITECTURE_H
