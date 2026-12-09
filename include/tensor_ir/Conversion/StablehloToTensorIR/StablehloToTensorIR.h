// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef TENSOR_IR_CONVERSION_STABLEHLOTOTENSORIR_STABLEHLOTOTENSORIR_H
#define TENSOR_IR_CONVERSION_STABLEHLOTOTENSORIR_STABLEHLOTOTENSORIR_H

#include "tensor_ir/Dialect/TensorIR.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h" // IWYU pragma: keep

#include "stablehlo/dialect/ChloOps.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir {
class ConversionTarget;
class RewritePatternSet;
class TypeConverter;
} // namespace mlir

namespace mlir::nv_tensor_ir {

#define GEN_PASS_DECL
#define GEN_PASS_REGISTRATION
#include "tensor_ir/Conversion/StablehloToTensorIR/Passes.h.inc"

/// Populates `typeConverter` with the StableHLO-to-TensorIR type conversions:
/// signless i8/i16/i32/i64 become signed integers, i1/unsigned/float types are
/// preserved, dynamic shapes are kept, and tensor encodings are dropped.
void populateStablehloToTensorIRTypeConverter(TypeConverter &typeConverter);

/// Configures `target` for StableHLO-to-TensorIR dialect conversion. Everything
/// not explicitly marked legal is illegal; TensorIR ops, scalar `arith` ops
/// (for dynamic shape arithmetic and `reduce_ud`/`scatter` combiner regions),
/// `builtin.module`, and type-legal `nv_tensor_ir.results` are legal.
void populateStablehloToTensorIRConversionTarget(
    ConversionTarget &target, const TypeConverter &typeConverter);

/// Populates `patterns` with the StableHLO and CHLO to TensorIR conversion
/// patterns using `typeConverter`.
void populateStablehloToTensorIRConversionPatterns(
    const TypeConverter &typeConverter, RewritePatternSet &patterns);

/// Replaces `funcOp` with an `nv_tensor_ir.graph` of the same name and body,
/// converting its signature and block arguments with `typeConverter`. When
/// `applyEntryLayouts` is true, XLA entry-computation layout attributes on the
/// parent module are translated into `nv_tensor_ir.mem_layout` strides. When
/// `alignment` is nonzero (must be a power of two), it is recorded on every
/// argument and result.
LogicalResult convertStablehloFuncToTensorIRGraph(
    func::FuncOp funcOp, const TypeConverter &typeConverter,
    bool applyEntryLayouts = false, int64_t alignment = 0);

/// Converts every top-level `func.func` in `module` to an `nv_tensor_ir.graph`
/// using `typeConverter`, applying any XLA entry-computation layout attributes
/// on `module` to the entry function (`main`, or else the unique public
/// function) and recording `alignment` (when nonzero) on every argument and
/// result.
LogicalResult convertStablehloFuncsToTensorIRGraphs(
    ModuleOp module, const TypeConverter &typeConverter, int64_t alignment = 0);

} // namespace mlir::nv_tensor_ir

#endif // TENSOR_IR_CONVERSION_STABLEHLOTOTENSORIR_STABLEHLOTOTENSORIR_H
