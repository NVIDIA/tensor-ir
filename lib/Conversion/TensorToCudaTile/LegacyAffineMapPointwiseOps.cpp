// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/// Legacy `affine_map` conversions for constants, splats, and pointwise
/// operations. Operands are adapted through `AffineMapConversionState`, and
/// operation emission is delegated to the shared `lowerPointwiseOp`.

#include "tensor_ir/Conversion/TensorToCudaTile/TensorToCudaTileInternal.h"
#include "tensor_ir/Utils/Utils.h"

#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "llvm/ADT/STLExtras.h"

#include "LegacyAffineMap.h"
#include "cuda_tile/Dialect/CudaTile/IR/Ops.h"

using namespace mlir;
using namespace mlir::nv_tensor_ir;
using namespace mlir::nv_tensor_ir::tensor_to_cuda_tile;

namespace {

//===----------------------------------------------------------------------===//
// Constants and splat
//===----------------------------------------------------------------------===//

/// Converts `ConstantOp` to `cuda_tile::ConstantOp`.
class ConstantOpConversion : public AffineMapConversionPattern<ConstantOp> {
public:
  using AffineMapConversionPattern::AffineMapConversionPattern;

  LogicalResult
  matchAndRewrite(ConstantOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    MLIR_RETURN_IF_ERROR(state.update(rewriter, op));
    // Pre-rewrite legality: reject tensor-like literals that are not splats
    // (the "unsupported constant value" case below). The scalar/splat literal
    // conversions further down depend on the converted tile type and tile
    // shape, so they stay inline in this pattern.
    MLIR_RETURN_IF_ERROR(validateConstantOpLowerable(op));

    // Handle scalar constants (e.g. "constant 0.0 : f32").
    if (!isa<RankedTensorType>(op.getType())) {
      auto tileType = getTileType({}, op.getType());
      if (!tileType) {
        return rewriter.notifyMatchFailure(op, "invalid scalar constant tile");
      }
      auto literal = dyn_cast_or_null<DenseTypedElementsAttr>(
          fromScalarLiteral(tileType, op.getValue()));
      if (!literal) {
        return op.emitError("expected scalar literal");
      }
      rewriter.replaceOpWithNewOp<cuda_tile::ConstantOp>(op, tileType, literal);
      return success();
    }

    // Handle splat constants (e.g. "constant dense<0.0> : tensor<16xf32>").
    // Use iteration space shape for the resulting tile type.
    if (auto denseAttr = dyn_cast<DenseElementsAttr>(op.getValue());
        denseAttr && denseAttr.isSplat()) {
      auto tileType =
          getTileType(state.getTileShape(), getElementTypeOrSelf(op.getType()));
      if (!tileType) {
        return rewriter.notifyMatchFailure(op, "invalid splat constant tile");
      }
      auto literal = dyn_cast_or_null<DenseTypedElementsAttr>(
          fromSplatLiteral(tileType, denseAttr));
      if (!literal) {
        return op.emitError("expected splat literal");
      }
      rewriter.replaceOpWithNewOp<cuda_tile::ConstantOp>(op, tileType, literal);
      return success();
    }

    // Tensor-like constants are not supported.
    return op.emitError("unsupported constant value");
  }

private:
  /// Create constant literal from scalar attribute.
  DenseElementsAttr fromScalarLiteral(ShapedType type, Attribute value) const {
    if (auto floatAttr = dyn_cast<FloatAttr>(value)) {
      return DenseElementsAttr::get(type, floatAttr.getValue());
    }
    if (auto intAttr = dyn_cast<IntegerAttr>(value)) {
      return DenseElementsAttr::get(type, intAttr.getValue());
    }
    return nullptr;
  }

  /// Create constant literal from dense attribute.
  DenseElementsAttr fromSplatLiteral(ShapedType type,
                                     DenseElementsAttr value) const {
    Type elementType = type.getElementType();
    if (elementType.isFloat()) {
      return DenseElementsAttr::get(type, value.getSplatValue<APFloat>());
    }
    if (elementType.isInteger()) {
      return DenseElementsAttr::get(type, value.getSplatValue<APInt>());
    }
    return nullptr;
  }
};

/// Converts `SplatOp` to `cuda_tile::ConstantOp`.
class SplatOpConversion : public AffineMapConversionPattern<SplatOp> {
public:
  using AffineMapConversionPattern::AffineMapConversionPattern;

  LogicalResult
  matchAndRewrite(SplatOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    MLIR_RETURN_IF_ERROR(state.update(rewriter, op));
    // Pre-rewrite legality: the splat input must be scalar.
    MLIR_RETURN_IF_ERROR(validateSplatOpLowerable(op));

    auto input = state.getTile(op->getOpOperand(0), adaptor.getInput());
    if (failed(input)) {
      return rewriter.notifyMatchFailure(op,
                                         "expected a converted scalar tile");
    }
    auto inputType = cast<cuda_tile::TileType>(input->getType());

    // Use iteration space shape for the resulting tile type.
    auto tileType =
        getTileType(state.getTileShape(), inputType.getElementType());
    if (!tileType) {
      return rewriter.notifyMatchFailure(op, "invalid splat result tile");
    }

    // Handle splat of a constant.
    auto constantOp =
        dyn_cast_if_present<cuda_tile::ConstantOp>(input->getDefiningOp());
    if (constantOp) {
      auto literal = cast<DenseTypedElementsAttr>(
          constantOp.getValue().resizeSplat(tileType));
      rewriter.replaceOpWithNewOp<cuda_tile::ConstantOp>(op, tileType, literal);

      // Remove the scalar constant if it is now trivially dead.
      if (mlir::isOpTriviallyDead(constantOp)) {
        rewriter.eraseOp(constantOp);
      }
      return success();
    }

    // Handle splat of an input (reshape + broadcast).
    SmallVector<int64_t> unitShape(tileType.getShape().size(), 1);
    auto unitType = getTileType(unitShape, inputType.getElementType());
    if (!unitType) {
      return rewriter.notifyMatchFailure(op, "invalid splat unit tile");
    }

    Value reshaped =
        cuda_tile::ReshapeOp::create(rewriter, op.getLoc(), unitType, *input);
    rewriter.replaceOpWithNewOp<cuda_tile::BroadcastOp>(op, tileType, reshaped);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Pointwise operations
//===----------------------------------------------------------------------===//

/// Adapts affine-map operands to the shared pointwise emitter.
class PointwiseOpConversion
    : public OpTraitConversionPattern<OpTrait::Elementwise> {
public:
  PointwiseOpConversion(AffineMapConversionState &state, MLIRContext *ctx,
                        bool enableExperimentalCudaTileOps,
                        cuda_tile::BytecodeVersion targetBytecodeVersion)
      : OpTraitConversionPattern(ctx), state(state),
        enableExperimentalCudaTileOps(enableExperimentalCudaTileOps),
        targetBytecodeVersion(targetBytecodeVersion) {}

  LogicalResult
  matchAndRewrite(Operation *op, ArrayRef<ValueRange> convertedOperands,
                  ConversionPatternRewriter &rewriter) const override {
    MLIR_RETURN_IF_ERROR(state.update(rewriter, op));
    MLIR_RETURN_IF_ERROR(validatePointwiseOpLowerable(op));

    if (convertedOperands.size() != op->getNumOperands()) {
      return rewriter.notifyMatchFailure(op, "expected converted operands");
    }
    SmallVector<Value> operands;
    operands.reserve(convertedOperands.size());
    for (auto [source, converted] :
         llvm::zip_equal(op->getOpOperands(), convertedOperands)) {
      auto value = state.getTile(source, converted);
      if (failed(value)) {
        return rewriter.notifyMatchFailure(op,
                                           "expected a converted operand tile");
      }
      operands.push_back(*value);
    }

    auto resultType = getTileType(
        state.getTileShape(), getElementTypeOrSelf(op->getResult(0).getType()));
    if (!resultType) {
      return rewriter.notifyMatchFailure(op, "invalid pointwise result tile");
    }
    return lowerPointwiseOp(op, operands, resultType, rewriter,
                            enableExperimentalCudaTileOps,
                            targetBytecodeVersion);
  }

private:
  AffineMapConversionState &state;
  bool enableExperimentalCudaTileOps;
  cuda_tile::BytecodeVersion targetBytecodeVersion;
};

} // namespace

//===----------------------------------------------------------------------===//
// Registration
//===----------------------------------------------------------------------===//

void tensor_to_cuda_tile::registerAffineMapPointwisePatterns(
    RewritePatternSet &patterns, AffineMapConversionState &state,
    bool enableExperimentalCudaTileOps,
    cuda_tile::BytecodeVersion targetBytecodeVersion) {
  MLIRContext *ctx = patterns.getContext();
  patterns.add<ConstantOpConversion, SplatOpConversion>(state, ctx);
  patterns.add<PointwiseOpConversion>(state, ctx, enableExperimentalCudaTileOps,
                                      targetBytecodeVersion);
}
