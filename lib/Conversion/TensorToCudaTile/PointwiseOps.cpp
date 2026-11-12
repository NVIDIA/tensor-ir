// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/// Pointwise legality checks and composite builders shared by the
/// `layout_propagation` and legacy `affine_map` codegen strategies.

#include "tensor_ir/Conversion/TensorToCudaTile/TensorToCudaTileInternal.h"

#include "llvm/ADT/TypeSwitch.h"

#include "cuda_tile/Dialect/CudaTile/IR/Ops.h"

namespace mlir::nv_tensor_ir {
namespace tensor_to_cuda_tile {

static bool isLowPrecisionFloat(Type type) {
  return type.isF16() || type.isBF16();
}

/// Build exp lowering. ExpOp supplies its policy; composite activations without
/// a mode retain XLA's CUDA policy:
/// - f32/f64 use the full libdevice-backed exp path.
/// - f16/bf16 are computed with f32 approximate exp and rounded back.
Value buildExp(OpBuilder &rewriter, Location loc, Value tile,
               Type resultElementType,
               std::optional<ExpRoundingMode> roundingMode) {
  ExpRoundingMode mode = roundingMode.value_or(
      isLowPrecisionFloat(resultElementType) ? ExpRoundingMode::Approx
                                             : ExpRoundingMode::Full);
  auto cudaMode = mode == ExpRoundingMode::Approx
                      ? cuda_tile::RoundingMode::APPROX
                      : cuda_tile::RoundingMode::FULL;
  auto tileType = cast<ShapedType>(tile.getType());
  if (isLowPrecisionFloat(resultElementType)) {
    auto f32TileType =
        tileType.clone(tileType.getShape(), rewriter.getF32Type());
    Value f32Tile =
        cuda_tile::FToFOp::create(rewriter, loc, f32TileType, tile,
                                  cuda_tile::RoundingMode::NEAREST_EVEN);
    Value exp = cuda_tile::ExpOp::create(rewriter, loc, f32Tile, cudaMode);
    return cuda_tile::FToFOp::create(rewriter, loc, tileType, exp,
                                     cuda_tile::RoundingMode::NEAREST_EVEN);
  }

  return cuda_tile::ExpOp::create(rewriter, loc, tile, cudaMode);
}

/// Sigmoid computation builder (common).
Value buildSigmoid(OpBuilder &rewriter, Value tile) {
  ShapedType tileType = cast<ShapedType>(tile.getType());
  Value oneTile = createConstant(rewriter, tile.getLoc(), tileType, 1.0);

  // Compute exp(-x)
  Value negX = cuda_tile::NegFOp::create(rewriter, tile.getLoc(), tile);
  Value expNegX =
      buildExp(rewriter, tile.getLoc(), negX, tileType.getElementType());

  // Compute 1 / (1 + exp(-x))
  auto roundingMode = cuda_tile::RoundingMode::NEAREST_EVEN;
  Value onePlusExp = cuda_tile::AddFOp::create(rewriter, tile.getLoc(), oneTile,
                                               expNegX, roundingMode);
  return cuda_tile::DivFOp::create(rewriter, tile.getLoc(), oneTile, onePlusExp,
                                   roundingMode);
}
//===----------------------------------------------------------------------===//
// Erf and GELU operations
//===----------------------------------------------------------------------===//

/// Abramowitz and Stegun 7.1.26 coefficients for erf(x), maximum absolute
/// error approximately 1.5e-7 for real x.
constexpr double kErfApproxP = 0.3275911;
constexpr double kErfApproxA1 = 0.254829592;
constexpr double kErfApproxA2 = -0.284496736;
constexpr double kErfApproxA3 = 1.421413741;
constexpr double kErfApproxA4 = -1.453152027;
constexpr double kErfApproxA5 = 1.061405429;

/// Approximate erf(x) with Abramowitz-Stegun 7.1.26 using CUDA Tile pointwise
/// ops:
///   erf(x) ~= sign(x) * (1 - poly(t) * exp(-abs(x)^2)),
/// where t = 1 / (1 + p * abs(x)).
Value buildErfApprox(OpBuilder &rewriter, Location loc, Value tile) {
  auto tileType = cast<ShapedType>(tile.getType());
  auto roundingMode = cuda_tile::RoundingMode::NEAREST_EVEN;

  Value zero = createConstant(rewriter, loc, tileType, 0.0);
  Value one = createConstant(rewriter, loc, tileType, 1.0);
  Value p = createConstant(rewriter, loc, tileType, kErfApproxP);
  Value a1 = createConstant(rewriter, loc, tileType, kErfApproxA1);
  Value a2 = createConstant(rewriter, loc, tileType, kErfApproxA2);
  Value a3 = createConstant(rewriter, loc, tileType, kErfApproxA3);
  Value a4 = createConstant(rewriter, loc, tileType, kErfApproxA4);
  Value a5 = createConstant(rewriter, loc, tileType, kErfApproxA5);

  Value isNonNegative = cuda_tile::CmpFOp::create(
      rewriter, loc, cuda_tile::ComparisonPredicate::GREATER_THAN_OR_EQUAL,
      cuda_tile::ComparisonOrdering::ORDERED, tile, zero);
  Value negTile = cuda_tile::NegFOp::create(rewriter, loc, tile);
  Value absX =
      cuda_tile::SelectOp::create(rewriter, loc, isNonNegative, tile, negTile);

  Value pTimesX =
      cuda_tile::MulFOp::create(rewriter, loc, p, absX, roundingMode);
  Value denominator =
      cuda_tile::AddFOp::create(rewriter, loc, one, pTimesX, roundingMode);
  Value t =
      cuda_tile::DivFOp::create(rewriter, loc, one, denominator, roundingMode);

  Value poly = a5;
  Value polyTimesT =
      cuda_tile::MulFOp::create(rewriter, loc, poly, t, roundingMode);
  poly = cuda_tile::AddFOp::create(rewriter, loc, polyTimesT, a4, roundingMode);
  polyTimesT = cuda_tile::MulFOp::create(rewriter, loc, poly, t, roundingMode);
  poly = cuda_tile::AddFOp::create(rewriter, loc, polyTimesT, a3, roundingMode);
  polyTimesT = cuda_tile::MulFOp::create(rewriter, loc, poly, t, roundingMode);
  poly = cuda_tile::AddFOp::create(rewriter, loc, polyTimesT, a2, roundingMode);
  polyTimesT = cuda_tile::MulFOp::create(rewriter, loc, poly, t, roundingMode);
  poly = cuda_tile::AddFOp::create(rewriter, loc, polyTimesT, a1, roundingMode);
  polyTimesT = cuda_tile::MulFOp::create(rewriter, loc, poly, t, roundingMode);

  Value xSquared =
      cuda_tile::MulFOp::create(rewriter, loc, absX, absX, roundingMode);
  Value negXSquared = cuda_tile::NegFOp::create(rewriter, loc, xSquared);
  Value expTerm =
      buildExp(rewriter, loc, negXSquared, tileType.getElementType());
  Value scaledExp = cuda_tile::MulFOp::create(rewriter, loc, polyTimesT,
                                              expTerm, roundingMode);
  Value positiveErf =
      cuda_tile::SubFOp::create(rewriter, loc, one, scaledExp, roundingMode);
  Value negativeErf = cuda_tile::NegFOp::create(rewriter, loc, positiveErf);
  return cuda_tile::SelectOp::create(rewriter, loc, isNonNegative, positiveErf,
                                     negativeErf);
}
namespace {

/// Whether a `ConvertOp` describes a type conversion the lowering can emit.
/// Mirrors the dispatch in `ConvertOpConversion::matchAndRewrite`: the only
/// unsupported combination is a conversion to/from a non-float, non-integer
/// element type.
bool isConvertSupported(ConvertOp op) {
  Type inputType = op.getInput().getType().getElementType();
  Type outputType = op.getType().getElementType();
  if (outputType.isInteger(1)) {
    // Conversion to boolean is supported from i1, float, or integer inputs.
    return inputType.isInteger(1) || inputType.isFloat() ||
           inputType.isInteger();
  }
  // All other conversions require both sides to be float or integer.
  return (inputType.isFloat() || inputType.isInteger()) &&
         (outputType.isFloat() || outputType.isInteger());
}

} // namespace

/// Shared per-op legality check for pointwise operations. This is the single
/// source of truth for the element-type guards that the pointwise conversion
/// patterns enforce in both codegen strategies. Ops without an element-type
/// restriction trivially succeed.
LogicalResult validatePointwiseOpLowerable(Operation *op) {
  // Common predicate: result element type is float or integer.
  auto resultIsFloatOrInt = [](Operation *op) {
    auto elementType =
        cast<ShapedType>(op->getResult(0).getType()).getElementType();
    return elementType.isFloat() || elementType.isInteger();
  };

  return llvm::TypeSwitch<Operation *, LogicalResult>(op)
      .Case<AbsOp, AddOp, DivOp, ModOp, RemOp, MulOp, SubOp, MinOp, MaxOp,
            AddSquareOp>([&](auto typedOp) -> LogicalResult {
        if (!resultIsFloatOrInt(typedOp)) {
          return typedOp.emitError("unsupported element type");
        }
        return success();
      })
      .Case<LogicalNotOp>([&](LogicalNotOp typedOp) -> LogicalResult {
        if (!typedOp.getType().getElementType().isInteger(1)) {
          return typedOp.emitError("unsupported element type");
        }
        return success();
      })
      .Case<PowOp>([&](PowOp typedOp) -> LogicalResult {
        if (!typedOp.getType().getElementType().isFloat()) {
          return typedOp.emitError("unsupported element type");
        }
        return success();
      })
      .Case<CmpOp>([&](CmpOp typedOp) -> LogicalResult {
        Type elementType = typedOp.getLhs().getType().getElementType();
        if (!elementType.isFloat() && !elementType.isInteger()) {
          return typedOp.emitError("unsupported element type");
        }
        return success();
      })
      .Case<ConvertOp>([&](ConvertOp typedOp) -> LogicalResult {
        if (!isConvertSupported(typedOp)) {
          return typedOp.emitError("unsupported type conversion");
        }
        return success();
      })
      .Case<ErfOp, GeluFwdOp>([&](auto typedOp) -> LogicalResult {
        Type elementType = typedOp.getType().getElementType();
        if (!elementType.isF32() && !elementType.isF64()) {
          return typedOp.emitError("unsupported element type");
        }
        return success();
      })
      .Case<Atan2Op>([&](Atan2Op typedOp) -> LogicalResult {
        Type lhsElemType = typedOp.getLhs().getType().getElementType();
        Type rhsElemType = typedOp.getRhs().getType().getElementType();
        if (!lhsElemType.isFloat() || !rhsElemType.isFloat()) {
          return typedOp.emitError(
              "atan2 requires floating-point element types");
        }
        return success();
      })
      .Default([](Operation *) { return success(); });
}

LogicalResult validateSplatOpLowerable(SplatOp op) {
  if (isa<ShapedType>(op.getInput().getType())) {
    return op.emitError("expected scalar input");
  }
  return success();
}

/// Shared pre-rewrite legality check for `ConstantOp`. Single source of truth
/// for the "unsupported constant value" guard: a tensor-typed constant must
/// carry a splat literal. The scalar / splat literal *conversions* depend on
/// the strategy's tile shape, so each strategy's constant pattern performs
/// them.
LogicalResult validateConstantOpLowerable(ConstantOp op) {
  if (!isa<RankedTensorType>(op.getType())) {
    return success();
  }
  // Tensor-typed constants must be splats; any other dense literal is
  // unsupported.
  auto denseAttr = dyn_cast<DenseElementsAttr>(op.getValue());
  if (!denseAttr || !denseAttr.isSplat()) {
    return op.emitError("unsupported constant value");
  }
  return success();
}

} // namespace tensor_to_cuda_tile
} // namespace mlir::nv_tensor_ir
