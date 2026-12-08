// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Analysis/ProgramBoundary.h"

#include "tensor_ir/Utils/Utils.h"

#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

#include "llvm/ADT/STLExtras.h"

#include <utility>

using namespace mlir;
using namespace mlir::nv_tensor_ir;

/// Describe the boundary tensor `tensor`, bridged from `buffer` by `bridge`.
static FailureOr<BoundaryTensor>
getBufferizedTensor(FunctionOpInterface function, Value buffer, Value tensor,
                    Operation *bridge) {
  auto argument = dyn_cast<BlockArgument>(buffer);
  auto type = dyn_cast<MemRefType>(buffer.getType());
  if (!argument || argument.getOwner() != &function.getFunctionBody().front() ||
      !type || !isa<RankedTensorType>(tensor.getType())) {
    return bridge->emitError(
        "bufferized TensorIR boundary must be a memref function argument");
  }
  SmallVector<int64_t> strides;
  int64_t offset;
  if (failed(type.getStridesAndOffset(strides, offset))) {
    return bridge->emitError()
           << "bufferized TensorIR boundary must be strided, but got " << type;
  }
  if (llvm::any_of(llvm::zip_equal(type.getShape(), strides), [](auto pair) {
        auto [size, stride] = pair;
        return stride == 0 && size != 1;
      })) {
    return bridge->emitError() << "bufferized TensorIR boundary must have "
                                  "nonzero strides along non-unit dimensions, "
                                  "but got "
                               << type;
  }
  if (offset != 0) {
    return bridge->emitError() << "bufferized TensorIR boundary must have a "
                                  "statically zero offset, but got "
                               << type;
  }
  return BoundaryTensor{tensor, argument, bridge};
}

/// The boundary of a graph or tensor function: its ranked tensor arguments
/// are the inputs, and the ranked tensor operands of `terminator` the outputs.
static ProgramBoundary getTensorBoundary(FunctionOpInterface function,
                                         Operation *terminator) {
  ProgramBoundary boundary;
  boundary.op = function;
  boundary.body = &function.getFunctionBody().front();
  for (BlockArgument argument : boundary.body->getArguments()) {
    if (isa<RankedTensorType>(argument.getType())) {
      boundary.inputs.push_back(BoundaryTensor{argument, argument, nullptr});
    }
  }
  for (OpOperand &operand : terminator->getOpOperands()) {
    if (isa<RankedTensorType>(operand.get().getType())) {
      boundary.outputs.push_back(
          BoundaryTensor{operand.get(), &operand, terminator});
    }
  }
  boundary.boundaryOps.insert(terminator);
  return boundary;
}

FailureOr<ProgramBoundary> ProgramBoundary::get(FunctionOpInterface function) {
  if (function.isExternal() || !function.getFunctionBody().hasOneBlock()) {
    return function.emitError("TensorIR program must define one entry block");
  }
  Block *body = &function.getFunctionBody().front();
  if (isa<GraphOp>(function.getOperation())) {
    ProgramBoundary boundary =
        getTensorBoundary(function, body->getTerminator());
    boundary.form = Form::Graph;
    return boundary;
  }
  if (!function->hasAttr(TensorIRDialect::getBufferizedProgramAttrName())) {
    return function.emitError(
        "expected an nv_tensor_ir.graph or bufferized TensorIR program");
  }
  ProgramBoundary boundary;
  boundary.op = function;
  boundary.form = Form::Bufferized;
  boundary.body = body;
  for (auto input : body->getOps<bufferization::ToTensorOp>()) {
    MLIR_ASSIGN_OR_RETURN(BoundaryTensor tensor,
                          getBufferizedTensor(function, input.getBuffer(),
                                              input.getResult(), input));
    boundary.inputs.push_back(std::move(tensor));
    boundary.boundaryOps.insert(input);
  }
  llvm::sort(boundary.inputs, [](const auto &lhs, const auto &rhs) {
    return cast<BlockArgument>(lhs.buffer).getArgNumber() <
           cast<BlockArgument>(rhs.buffer).getArgNumber();
  });
  for (auto output :
       body->getOps<bufferization::MaterializeInDestinationOp>()) {
    MLIR_ASSIGN_OR_RETURN(BoundaryTensor tensor,
                          getBufferizedTensor(function, output.getDest(),
                                              output.getSource(), output));
    boundary.outputs.push_back(std::move(tensor));
    boundary.boundaryOps.insert(output);
  }
  return boundary;
}

SmallVector<Value> ProgramBoundary::getResults() const {
  return llvm::map_to_vector(
      outputs, [](const BoundaryTensor &output) { return output.value; });
}

bool ProgramBoundary::isInput(Value value) const {
  return llvm::any_of(inputs, [&](const BoundaryTensor &input) {
    return input.value == value;
  });
}

FailureOr<SymbolicLayout>
nv_tensor_ir::getBufferLayout(const ShapeOracle &oracle,
                              BoundaryBuffer buffer) {
  FailureOr<SmallVector<PolyExpr>> shape = failure();
  FailureOr<SmallVector<PolyExpr>> strides = failure();
  if (auto argument = dyn_cast<BlockArgument>(buffer)) {
    shape = oracle.getShape(argument);
    strides = oracle.getStrides(argument);
  } else {
    OpOperand *output = cast<OpOperand *>(buffer);
    shape = oracle.getShape(output->get());
    strides = oracle.getOutputStrides(output->getOperandNumber());
  }
  if (failed(shape) || failed(strides)) {
    return failure();
  }
  StatusOr<SymbolicLayout> layout =
      SymbolicLayout::get(oracle.getContext(), *shape, *strides);
  if (!layout.ok()) {
    return failure();
  }
  return std::move(*layout);
}
