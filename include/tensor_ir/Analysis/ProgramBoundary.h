// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef TENSOR_IR_ANALYSIS_PROGRAMBOUNDARY_H
#define TENSOR_IR_ANALYSIS_PROGRAMBOUNDARY_H

#include "tensor_ir/Analysis/ShapeOracle.h"
#include "tensor_ir/Analysis/SymbolicLayout.h"
#include "tensor_ir/Dialect/TensorIR.h"

#include "mlir/Interfaces/FunctionInterfaces.h"

#include "llvm/ADT/PointerUnion.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::nv_tensor_ir {

/// A buffer at the boundary of a computation: the entry-block argument that
/// holds it, or, for an output whose buffer is no value of the program, the
/// terminator operand that returns the output.
using BoundaryBuffer = llvm::PointerUnion<BlockArgument, OpOperand *>;

/// A tensor crossing the boundary of the computation being normalized.
struct BoundaryTensor {
  /// Tensor value inside the boundary body: an input, or a computed result.
  Value value;
  /// The boundary buffer: the function argument holding it, or the terminator
  /// operand that returns an output of a graph or tensor function, whose
  /// buffer is no value of the program.
  BoundaryBuffer buffer;
  /// The `bufferization.to_tensor` loading a bufferized input, the
  /// `bufferization.materialize_in_destination` storing a bufferized output,
  /// or the terminator returning an output of a graph or tensor function.
  Operation *bridge = nullptr;
};

/// The boundary of a program in one of two forms:
///
/// - A bufferized function, marked `nv_tensor_ir.bufferized_program`, loads
///   its inputs through `bufferization.to_tensor` and stores its outputs
///   through `bufferization.materialize_in_destination`. Its boundary buffers
///   are strided, with nonzero strides and a statically zero offset.
/// - An `nv_tensor_ir.graph` takes its inputs as tensor arguments, laid out as
///   their `nv_tensor_ir.mem_layout` describes, and returns its outputs.
///
/// Inputs seed forward propagation; output buffers constrain normalization
/// without feeding the forward computation. Results select the values to
/// normalize. The bridges are recorded in boundaryOps and excluded from layout
/// propagation.
struct ProgramBoundary {
  enum class Form { Bufferized, Graph };

  /// Operation receiving whole-computation diagnostics.
  FunctionOpInterface op;
  Form form = Form::Bufferized;
  /// Block holding the tensor computation.
  Block *body = nullptr;
  /// Boundary input tensors in argument order. They seed forward propagation.
  SmallVector<BoundaryTensor> inputs;
  /// Boundary output tensors in ABI order, valued by the computation results.
  /// Their buffers constrain normalization but do not feed forward
  /// propagation.
  SmallVector<BoundaryTensor> outputs;
  /// Operations in `body` that bridge the boundary and are not propagated.
  llvm::SmallPtrSet<Operation *, 8> boundaryOps;

  /// Computation results, in ABI order.
  SmallVector<Value> getResults() const;

  /// Whether `value` is a boundary input.
  bool isInput(Value value) const;

  /// Build the boundary of `function`, a bufferized function, a graph, or a
  /// tensor function.
  static FailureOr<ProgramBoundary> get(FunctionOpInterface function);
};

/// The physical layout of boundary buffer `buffer`: the extents and strides
/// that `oracle` models for the argument that holds it or for the output that
/// a terminator operand returns. Fails when `oracle` models no extents or
/// strides for the buffer.
FailureOr<SymbolicLayout> getBufferLayout(const ShapeOracle &oracle,
                                          BoundaryBuffer buffer);

} // namespace mlir::nv_tensor_ir

#endif // TENSOR_IR_ANALYSIS_PROGRAMBOUNDARY_H
