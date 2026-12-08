// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Analysis/ComputeBoundary.h"

#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;
using namespace mlir::nv_tensor_ir;

TypedValue<MemRefType> nv_tensor_ir::getInputBuffer(Value value) {
  if (auto argument = dyn_cast<BlockArgument>(value)) {
    auto compute =
        dyn_cast_or_null<ComputeOp>(argument.getOwner()->getParentOp());
    if (!compute) {
      return {};
    }
    value = compute.getInputs()[argument.getArgNumber()];
  }
  auto bridge = value.getDefiningOp<bufferization::ToTensorOp>();
  return bridge ? dyn_cast<TypedValue<MemRefType>>(bridge.getBuffer())
                : TypedValue<MemRefType>();
}

bufferization::MaterializeInDestinationOp
nv_tensor_ir::getResultDestination(OpResult result) {
  for (Operation *user : result.getUsers()) {
    if (auto destination =
            dyn_cast<bufferization::MaterializeInDestinationOp>(user);
        destination && destination.getSource() == result) {
      return destination;
    }
  }
  return {};
}

BlockArgument nv_tensor_ir::getBufferBase(Value buffer) {
  if (auto cast = buffer.getDefiningOp<memref::ReinterpretCastOp>()) {
    buffer = cast.getSource();
  }
  return dyn_cast<BlockArgument>(buffer);
}
