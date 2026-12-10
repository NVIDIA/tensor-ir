// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/// Shared helpers for the TensorIR-to-Linalg conversion pass.

#ifndef TENSOR_IR_LIB_CONVERSION_TENSORTOLINALG_TENSORTOLINALGINTERNAL_H
#define TENSOR_IR_LIB_CONVERSION_TENSORTOLINALG_TENSORTOLINALGINTERNAL_H

#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Transforms/DialectConversion.h"

#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <utility>

namespace mlir::nv_tensor_ir::tensor_to_linalg {

enum class ScalarCombiner { Add, Mul, Min, Max };

/// Returns the runtime extent of `tensor` along `dim`.
Value getDim(OpBuilder &builder, Location loc, Value tensor, int64_t dim);

/// Computes `extent - window` as an `index` SSA value, returning both the value
/// and whether it is statically known to be nonnegative.
std::pair<Value, bool> computeMaxWindowStart(OpBuilder &builder, Location loc,
                                             Value container,
                                             int64_t containerDim,
                                             OpFoldResult windowSize);

/// Creates an all-parallel `linalg.generic` with identity indexing maps over
/// `inputs` and `destination`.
Value createParallelGeneric(
    OpBuilder &builder, Location loc, ValueRange inputs, Value destination,
    function_ref<Value(OpBuilder &, Location, ValueRange)> scalarBuilder);

/// Emits a binary scalar combiner (`add`, `mul`, `min`, or `max`) with
/// signedness selected from `sourceType`.
Value buildScalarCombiner(OpBuilder &builder, Location loc,
                          ScalarCombiner combiner, Value lhs, Value rhs,
                          Type sourceType);

/// Clones the non-terminator operations of `source` into `builder` with
/// `source`'s block arguments mapped to `blockArgValues`, returning the mapped
/// terminator operands.
SmallVector<Value> cloneScalarRegion(OpBuilder &builder, Block &source,
                                     ValueRange blockArgValues);

/// Populates conversion patterns and illegality for `gather` and `scatter`.
void populateGatherScatterToLinalgPatterns(RewritePatternSet &patterns,
                                           const TypeConverter &typeConverter,
                                           ConversionTarget &target);

} // namespace mlir::nv_tensor_ir::tensor_to_linalg

#endif // TENSOR_IR_LIB_CONVERSION_TENSORTOLINALG_TENSORTOLINALGINTERNAL_H
