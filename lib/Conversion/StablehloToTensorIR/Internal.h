// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef TENSOR_IR_LIB_CONVERSION_STABLEHLOTOTENSORIR_INTERNAL_H
#define TENSOR_IR_LIB_CONVERSION_STABLEHLOTOTENSORIR_INTERNAL_H

#include "tensor_ir/Dialect/TensorIR.h"

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Transforms/DialectConversion.h"

#include "stablehlo/dialect/StablehloOps.h"
#include <optional>

namespace mlir::nv_tensor_ir::stablehlo_to_tensor_ir {

/// Returns the TensorIR element type for `type`, or null if unsupported.
Type convertElementType(Type type);

RankedTensorType getResultType(const TypeConverter &converter, Type type);

/// Returns true if `elementType` is accepted by TensorIR arithmetic ops.
bool isSupportedArithmeticElementType(Type elementType);

/// Returns the extent of `tensor` along `dim` as an `index` SSA value
/// (`arith.constant` if static, `nv_tensor_ir.dim` if dynamic).
Value getDimExtentAsIndex(OpBuilder &builder, Location loc, Value tensor,
                          int64_t dim);

/// Returns one `nv_tensor_ir.dim` value per dynamic dimension of `likeTensor`,
/// in dimension order.
SmallVector<Value> getDynamicDimsFromLike(OpBuilder &builder, Location loc,
                                          Value likeTensor);

/// Extracts element `dimIndex` of the 1D static-length integer/index tensor
/// `shapeTensor` as an `index` SSA value, tracing through shape-building ops
/// (`from_elements`, `concatenate`, `get_dimension_size`, `constant`,
/// `reshape`, `slice`, and scalar shape arithmetic) into `nv_tensor_ir.dim`
/// and `arith` `index` ops before falling back to `slice` + `to_index`.
Value extractShapeElementAsIndex(OpBuilder &builder, Location loc,
                                 Value shapeTensor, int64_t dimIndex);

/// Extracts one `index` SSA value per dynamic dimension of `resultType` from
/// `shapeTensor`. Returns std::nullopt if `shapeTensor` is not a 1D static
/// tensor of length `resultType.getRank()`.
std::optional<SmallVector<Value>>
extractDynamicDimsForType(OpBuilder &builder, Location loc, Value shapeTensor,
                          RankedTensorType resultType);

/// Extracts mixed static/dynamic extents (`OpFoldResult`) for every dimension
/// of `resultType` from `shapeTensor` (for `nv_tensor_ir.assume_shape`).
std::optional<SmallVector<OpFoldResult>>
extractMixedSizesForType(OpBuilder &builder, Location loc, Value shapeTensor,
                         RankedTensorType resultType);

/// Returns `value` as a tensor of type `target`: a rank-0 tensor is reshaped to
/// all-ones and broadcast (using `shapeReference` for any dynamic target dims).
/// Returns null if `value` has some other shape.
Value broadcastToType(ConversionPatternRewriter &rewriter, Location loc,
                      Value value, RankedTensorType target,
                      Value shapeReference = Value());

/// Returns `value` permuted by `permutation` (output[i] = input[perm[i]]), or
/// `value` itself for the identity.
Value maybeTranspose(ConversionPatternRewriter &rewriter, Location loc,
                     Value value, ArrayRef<int64_t> permutation);

/// Returns `value` reshaped to `shape` (with `dynamicSizes` for any dynamic
/// result dims), or `value` itself if it already has that type.
Value maybeReshape(ConversionPatternRewriter &rewriter, Location loc,
                   Value value, ArrayRef<int64_t> shape,
                   ValueRange dynamicSizes = {});

/// Validates `compareType` against `elementType` (converted TensorIR type when
/// `isConvertedType` is true, unconverted StableHLO type otherwise).
bool isCompareTypeCompatible(
    std::optional<stablehlo::ComparisonType> compareType, Type elementType,
    bool isConvertedType);

/// Returns the scalar attribute held by `attr` (scalar or splat), or null.
TypedAttr getScalarAttribute(Attribute attr);

/// Pure read-only check that `sourceBody` can be translated into a signless
/// scalar combiner region for `resultTypes`.
bool canTranslateScalarBody(Block &sourceBody,
                            ArrayRef<RankedTensorType> resultTypes);

/// Populates `targetRegion` with a single block translating `sourceBody` into
/// signless scalar arith ops terminated by `nv_tensor_ir.yield`.
void translateScalarBody(Block &sourceBody, Region &targetRegion,
                         ArrayRef<RankedTensorType> resultTypes, Location loc,
                         ConversionPatternRewriter &rewriter);

void populateElementwisePatterns(const TypeConverter &typeConverter,
                                 RewritePatternSet &patterns);
void populateStructuralPatterns(const TypeConverter &typeConverter,
                                RewritePatternSet &patterns);
void populateDynamicShapePatterns(const TypeConverter &typeConverter,
                                  RewritePatternSet &patterns);
void populateMatmulAndReducePatterns(const TypeConverter &typeConverter,
                                     RewritePatternSet &patterns);
void populateGatherScatterPatterns(const TypeConverter &typeConverter,
                                   RewritePatternSet &patterns);

} // namespace mlir::nv_tensor_ir::stablehlo_to_tensor_ir

#endif // TENSOR_IR_LIB_CONVERSION_STABLEHLOTOTENSORIR_INTERNAL_H
