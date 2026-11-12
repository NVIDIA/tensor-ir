// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/// Legacy `affine_map` codegen strategy of the TensorIR-to-CUDA-Tile
/// conversion. This strategy converts `nv_tensor_ir.graph` operations directly,
/// selecting tiles and emitting the kernel skeleton from iteration-space affine
/// maps. Nothing here is used by the default `layout_propagation` strategy.

#ifndef TENSOR_IR_CONVERSION_TENSORTOCUDATILE_LEGACYAFFINEMAP_H
#define TENSOR_IR_CONVERSION_TENSORTOCUDATILE_LEGACYAFFINEMAP_H

#include "tensor_ir/Dialect/TensorIR.h"
#include "tensor_ir/Options/Options.h"

#include "mlir/Transforms/DialectConversion.h"

#include "cuda_tile/Bytecode/Common/Version.h"
#include <memory>

namespace mlir::nv_tensor_ir::tensor_to_cuda_tile {

/// Default alignment in CUDA is 256B, but we cannot assume that the pointers
/// are aligned. The TensorIR must include the "alignment" attribute to enable
/// vectorized loads/stores in the CUDA Tile lowering.
constexpr int64_t kDefaultPointerAlignment = 1;

/// Conversion state interface that provides tile values and shapes in the
/// context of the graph and the operation being processed.
class AffineMapConversionState {
public:
  virtual ~AffineMapConversionState() = default;

  /// Prepare the conversion state for a graph conversion.
  virtual LogicalResult start(GraphOp graphOp) = 0;

  /// Prepare the conversion state for an operation conversion.
  virtual LogicalResult update(ConversionPatternRewriter &rewriter,
                               Operation *op) = 0;

  /// Resolve a source operand and its converted values to a compute tile.
  virtual FailureOr<Value> getTile(OpOperand &source, ValueRange mapped) = 0;

  /// Get the tile shape for the current iteration space.
  virtual ArrayRef<int64_t> getTileShape() = 0;

  /// Get the resolved tile size to synchronize runtime launch metadata.
  virtual ArrayRef<int64_t> getResolvedTileSize() { return {}; }
};

/// Conversion pattern base class that provides access to the conversion state.
template <typename OpTy>
class AffineMapConversionPattern : public OpConversionPattern<OpTy> {
public:
  AffineMapConversionPattern(AffineMapConversionState &state, MLIRContext *ctx,
                             PatternBenefit benefit = 1)
      : OpConversionPattern<OpTy>(ctx, benefit), state(state) {}

protected:
  AffineMapConversionState &state;
};

/// ----- Implemented in `LegacyAffineMap.cpp` ---------------------------------

/// State factory for the `affine_map` codegen strategy.
std::unique_ptr<AffineMapConversionState>
createAffineMapConversionState(MLIRContext *context,
                               const CodegenOptions &codegenOptions,
                               const CudaTileOptions &cudaTileOptions);

/// ----- Implemented in `LegacyAffineMapPointwiseOps.cpp` ---------------------

/// Populate the `affine_map` conversions for constants, splats, and pointwise
/// operations. Operation emission is shared with the `layout_propagation`
/// strategy through `lowerPointwiseOp`.
void registerAffineMapPointwisePatterns(
    RewritePatternSet &patterns, AffineMapConversionState &state,
    bool enableExperimentalCudaTileOps,
    cuda_tile::BytecodeVersion targetBytecodeVersion);

} // namespace mlir::nv_tensor_ir::tensor_to_cuda_tile

#endif // TENSOR_IR_CONVERSION_TENSORTOCUDATILE_LEGACYAFFINEMAP_H
