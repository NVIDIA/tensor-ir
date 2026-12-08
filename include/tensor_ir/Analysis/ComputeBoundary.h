// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef TENSOR_IR_ANALYSIS_COMPUTEBOUNDARY_H
#define TENSOR_IR_ANALYSIS_COMPUTEBOUNDARY_H

#include "tensor_ir/Dialect/TensorIR.h"

#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/IR/BuiltinTypes.h"

#include <optional>
#include <utility>

/// Queries over the buffer boundary of a normalized computation. After
/// `tir-normalize`, each tensor input of an `nv_tensor_ir.compute` is a
/// `bufferization.to_tensor` of a buffer view, and each result is materialized
/// into a buffer view. A buffer view is a memref function argument or a
/// `memref.reinterpret_cast` of one.

namespace mlir::nv_tensor_ir {

/// The buffer view whose `bufferization.to_tensor` feeds `value`, a tensor
/// body argument or input of a computation. Null for other values.
TypedValue<MemRefType> getInputBuffer(Value value);

/// The operation storing compute result `result` into its destination view, or
/// null when the result has no destination.
bufferization::MaterializeInDestinationOp getResultDestination(OpResult result);

/// The function argument that buffer view `buffer` views, or null.
BlockArgument getBufferBase(Value buffer);

} // namespace mlir::nv_tensor_ir

#endif // TENSOR_IR_ANALYSIS_COMPUTEBOUNDARY_H
