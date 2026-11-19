// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/// Pointwise legality checks and composite builders shared by the
/// `layout_propagation` and legacy `affine_map` codegen strategies.

#include "tensor_ir/Conversion/TensorToCudaTile/TensorToCudaTileInternal.h"

#include "mlir/Dialect/Arith/IR/Arith.h"

#include "llvm/ADT/TypeSwitch.h"

#include "cuda_tile/Dialect/CudaTile/IR/Ops.h"

namespace mlir::nv_tensor_ir {
namespace tensor_to_cuda_tile {

/// Build exp lowering with the given accuracy policy. ExpandOps widens
/// unsupported operand types, including half-precision inputs to approx.
Value buildExp(OpBuilder &rewriter, Location loc, Value tile,
               ExpRoundingMode mode) {
  auto cudaMode = mode == ExpRoundingMode::Approx
                      ? cuda_tile::RoundingMode::APPROX
                      : cuda_tile::RoundingMode::FULL;
  return cuda_tile::ExpOp::create(rewriter, loc, tile, cudaMode);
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
  Value expTerm = buildExp(rewriter, loc, negXSquared, ExpRoundingMode::Full);
  Value scaledExp = cuda_tile::MulFOp::create(rewriter, loc, polyTimesT,
                                              expTerm, roundingMode);
  Value positiveErf =
      cuda_tile::SubFOp::create(rewriter, loc, one, scaledExp, roundingMode);
  Value negativeErf = cuda_tile::NegFOp::create(rewriter, loc, positiveErf);
  return cuda_tile::SelectOp::create(rewriter, loc, isNonNegative, positiveErf,
                                     negativeErf);
}
namespace {

static bool isCudaTileArithmeticElementType(Type type) {
  return type.isInteger() || type.isF16() || type.isBF16() || type.isF32() ||
         type.isF64();
}

/// Reject element types that CUDA Tile's base-float arithmetic cannot accept.
static LogicalResult requireArithmeticElementType(Operation *op, Type type,
                                                  StringRef opKind) {
  if (isCudaTileArithmeticElementType(type)) {
    return success();
  }
  return op->emitError()
         << "CUDA Tile " << opKind << " does not support element type " << type
         << "; use the operation's compute type or insert an explicit convert "
            "to f16, bf16, f32, or f64";
}

/// Whether a `ConvertOp` describes a type conversion the lowering can emit.
/// Mirrors the dispatch in `ConvertOpConversion::matchAndRewrite` and the
/// CUDA Tile verifiers of the emitted ops: float-to-i1 lowers to `cmpf`, which
/// only accepts base floats; conversion to f8E8M0FNU lowers to `ftof` with
/// nearest-even rounding (rejected for f8E8M0FNU) or to `itof` (also rejected).
bool isConvertSupported(ConvertOp op) {
  Type inputType = op.getInput().getType().getElementType();
  Type outputType = op.getType().getElementType();
  // Identity conversions fold away without emitting a CUDA Tile conversion.
  if (inputType == outputType) {
    return true;
  }
  if (isa<Float8E8M0FNUType>(outputType)) {
    return false;
  }
  if (outputType.isInteger(1)) {
    // Conversion to boolean is supported from i1, base float, or integer
    // inputs.
    return inputType.isInteger(1) || isCudaTileArithmeticElementType(inputType);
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
  if (isa<arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::DivFOp,
          arith::RemFOp, arith::MaximumFOp, arith::MinimumFOp, arith::NegFOp>(
          op)) {
    if (failed(requireArithmeticElementType(
            op, getElementTypeOrSelf(op->getResult(0).getType()),
            "reduction arithmetic"))) {
      return failure();
    }
  }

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
        Type elementType = getElementTypeOrSelf(typedOp.getLhs().getType());
        if (!elementType.isFloat() && !elementType.isInteger()) {
          return typedOp.emitError("unsupported element type");
        }
        if (elementType.isFloat()) {
          return requireArithmeticElementType(typedOp, elementType,
                                              "comparison");
        }
        return success();
      })
      .Case<arith::CmpFOp>([&](arith::CmpFOp typedOp) -> LogicalResult {
        Type elementType = getElementTypeOrSelf(typedOp.getLhs().getType());
        if (!elementType.isFloat() && !elementType.isInteger()) {
          return typedOp.emitError("unsupported element type");
        }
        if (elementType.isFloat() && failed(requireArithmeticElementType(
                                         typedOp, elementType, "comparison"))) {
          return failure();
        }
        if (!isReductionBodyCmpFPredicateSupported(typedOp.getPredicate())) {
          return typedOp.emitError("unsupported comparison predicate");
        }
        return success();
      })
      .Case<ConvertOp>([&](ConvertOp typedOp) -> LogicalResult {
        if (!isConvertSupported(typedOp)) {
          return typedOp.emitError("unsupported type conversion");
        }
        return success();
      })
      .Case<IotaOp>([&](IotaOp typedOp) -> LogicalResult {
        // Float iota lowers through `itof`, which cannot produce f8E8M0FNU.
        if (isa<Float8E8M0FNUType>(typedOp.getType().getElementType())) {
          return typedOp.emitError("unsupported element type");
        }
        return success();
      })
      .Case<BinarySelectOp, arith::SelectOp>([&](auto typedOp)
                                                 -> LogicalResult {
        // CUDA Tile `select` cannot operate on sub-byte element types.
        if (isa<Float4E2M1FNType>(getElementTypeOrSelf(typedOp.getType()))) {
          return typedOp.emitError("unsupported element type");
        }
        return success();
      })
      .Case<MatmulOp>([&](MatmulOp typedOp) -> LogicalResult {
        // Mirrors ExpandOps, which runs for both strategies.
        if (!MatmulOp::deduceCudaTileStagedMatmulTypes(
                typedOp.getA().getType().getElementType(),
                typedOp.getB().getType().getElementType())) {
          return typedOp.emitError("unsupported input element types");
        }
        // Unsupported result types are staged through ConvertOp, which cannot
        // produce f8E8M0FNU.
        if (isa<Float8E8M0FNUType>(typedOp.getType().getElementType())) {
          return typedOp.emitError("unsupported result element type");
        }
        return success();
      })
      .Case<ErfOp>([&](ErfOp typedOp) -> LogicalResult {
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
