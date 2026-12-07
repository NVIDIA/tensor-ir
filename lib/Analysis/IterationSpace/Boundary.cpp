// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/// The boundary phase of the iteration space analysis.
///
/// tir-merge-contiguous-dims wraps every graph argument and result in a
/// tensor.collapse_shape over its dimensions that are contiguous in memory and
/// a tensor.expand_shape that restores the original type. The analysis reads
/// the arguments and results through these pairs: an argument whose only user
/// is a tensor.collapse_shape is seen in the collapsed shape, and a result
/// produced by a tensor.expand_shape that has no other use is seen as the
/// tensor.expand_shape operand, when the merged dimensions are provably
/// contiguous in memory. Each merged run of dimensions then becomes a single
/// coordinate, which lets the coalesce phase merge the symbols that iterate it.
/// The phase also computes the strides of each view, creating a param for every
/// dynamic stride. It does not change the IR.

#include "mlir/Dialect/Tensor/IR/Tensor.h"

#include "Internal.h"

using namespace mlir;
using namespace mlir::nv_tensor_ir;
using namespace mlir::nv_tensor_ir::iteration_space;

/// The strides in elements of the buffer behind `tensor`, a boundary argument
/// or result: `memoryStrides`, row-major when empty. A dynamic stride is a new
/// param.
static FailureOr<SmallVector<PolyExpr>>
getMemoryStrides(AnalysisState &state, Value tensor,
                 ArrayRef<int64_t> memoryStrides) {
  IterSymbolTable &table = state.table;
  auto type = cast<RankedTensorType>(tensor.getType());
  SmallVector<PolyExpr> strides(type.getRank());
  if (!memoryStrides.empty()) {
    if (memoryStrides.size() != strides.size()) {
      return failure();
    }
    for (auto [dim, stride] : llvm::enumerate(memoryStrides)) {
      if (!ShapedType::isDynamic(stride)) {
        strides[dim] = table.getConstant(stride);
        continue;
      }
      VariableId param =
          table.create(StrideParam{tensor, static_cast<int64_t>(dim)}, nullptr);
      strides[dim] = table.getSymbol(param);
    }
    return strides;
  }
  FailureOr<SmallVector<PolyExpr>> shape = state.oracle.getShape(tensor);
  if (failed(shape)) {
    return failure();
  }
  PolyExpr stride = table.getConstant(1);
  for (int64_t dim = type.getRank() - 1; dim >= 0; --dim) {
    strides[dim] = stride;
    stride = table.normalize(stride.multiply((*shape)[dim]));
  }
  return strides;
}

/// The strides of a view of `tensor` whose dimension `i` merges the
/// dimensions `groups[i]` of `tensor`, or failure if the merged dimensions are
/// not provably contiguous in memory. A merged dimension has the stride of
/// its fastest dimension of extent other than 1.
static FailureOr<SmallVector<PolyExpr>>
getViewStrides(AnalysisState &state, Value tensor, ArrayRef<PolyExpr> strides,
               ArrayRef<SmallVector<int64_t, 2>> groups) {
  IterSymbolTable &table = state.table;
  FailureOr<SmallVector<PolyExpr>> shape = state.oracle.getShape(tensor);
  if (failed(shape)) {
    return failure();
  }
  PolyExpr one = table.getConstant(1);
  SmallVector<PolyExpr> viewStrides;
  for (ArrayRef<int64_t> group : groups) {
    if (group.empty()) {
      return failure();
    }
    // From the fastest dimension: each dimension of extent other than 1 must
    // start where the faster one ends.
    PolyExpr viewStride = strides[group.back()];
    PolyExpr fasterStride, fasterExtent;
    for (int64_t dim : llvm::reverse(group)) {
      PolyExpr extent = (*shape)[dim];
      if (table.areEqual(extent, one)) {
        continue;
      }
      if (fasterStride &&
          !table.areEqual(strides[dim], fasterStride.multiply(fasterExtent))) {
        return failure();
      }
      if (!fasterStride) {
        viewStride = strides[dim];
      }
      fasterStride = strides[dim];
      fasterExtent = extent;
    }
    viewStrides.push_back(viewStride);
  }
  return viewStrides;
}

LogicalResult iteration_space::runBoundary(AnalysisState &state) {
  const Boundary &boundary = state.boundary;
  state.boundaryOps.insert(boundary.bridges.begin(), boundary.bridges.end());
  for (auto [index, argument] : llvm::enumerate(boundary.arguments)) {
    if (!isa<RankedTensorType>(argument.getType())) {
      // An index argument; the shape oracle models it.
      state.argumentViews.push_back(argument);
      state.argumentStrides.emplace_back();
      continue;
    }
    FailureOr<SmallVector<PolyExpr>> strides =
        getMemoryStrides(state, argument, boundary.argumentStrides[index]);
    if (failed(strides)) {
      return boundary.op->emitOpError("has an argument whose shape is unknown");
    }
    Value view = argument;
    if (argument.hasOneUse()) {
      auto collapse =
          dyn_cast<tensor::CollapseShapeOp>(*argument.getUsers().begin());
      FailureOr<SmallVector<PolyExpr>> viewStrides = failure();
      if (collapse) {
        viewStrides = getViewStrides(state, argument, *strides,
                                     collapse.getReassociationIndices());
      }
      if (succeeded(viewStrides)) {
        view = collapse.getResult();
        state.boundaryOps.insert(collapse);
        strides = std::move(viewStrides);
      }
    }
    state.argumentViews.push_back(view);
    state.argumentStrides.push_back(std::move(*strides));
  }
  llvm::SmallPtrSet<Operation *, 4> keptExpands;
  for (auto [index, result] : llvm::enumerate(boundary.results)) {
    if (!isa<RankedTensorType>(result.getType())) {
      return boundary.op->emitOpError("has a result that is not a ranked "
                                      "tensor");
    }
    FailureOr<SmallVector<PolyExpr>> strides =
        getMemoryStrides(state, result, boundary.resultStrides[index]);
    if (failed(strides)) {
      return boundary.op->emitOpError("has a result whose shape is unknown");
    }
    Value view = result;
    auto expand = result.getDefiningOp<tensor::ExpandShapeOp>();
    if (expand && result.hasOneUse()) {
      FailureOr<SmallVector<PolyExpr>> viewStrides = getViewStrides(
          state, result, *strides, expand.getReassociationIndices());
      if (succeeded(viewStrides)) {
        view = expand.getSrc();
        state.boundaryOps.insert(expand);
        strides = std::move(viewStrides);
      } else {
        keptExpands.insert(expand);
      }
    }
    state.resultViews.push_back(view);
    state.resultStrides.push_back(std::move(*strides));
  }
  // The same result may be listed twice. An entry that keeps the expand's
  // result as its view needs the expand propagated, so it is not skipped.
  for (Operation *expand : keptExpands) {
    state.boundaryOps.erase(expand);
  }
  return success();
}
