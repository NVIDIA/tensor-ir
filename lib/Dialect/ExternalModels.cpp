// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//===- ExternalModels.cpp - External models for upstream tensor views -----===//
//
// External models describing `tensor.collapse_shape` and `tensor.expand_shape`
// through the TensorIR view and tiling interfaces consumed by normalization and
// grid formation.
//
//===----------------------------------------------------------------------===//

#include "tensor_ir/Dialect/TensorIR.h"

#include "mlir/Dialect/Tensor/IR/Tensor.h"

using namespace mlir;
using namespace mlir::nv_tensor_ir;

namespace {
/// A collapse or expand views its whole source in the shape of its result.
template <typename OpTy>
struct ReshapeViewModel
    : public TensorViewOpInterface::ExternalModel<ReshapeViewModel<OpTy>,
                                                  OpTy> {
  Value getViewSource(Operation *op) const { return cast<OpTy>(op).getSrc(); }
};

/// On tiles (such as inside a `scan_slice` body), a collapse or expand that
/// only inserts or removes unit dimensions lowers to `nv_tensor_ir.reshape`.
template <typename OpTy>
struct UnitReshapeTileableModel
    : public TileableOpInterface::ExternalModel<UnitReshapeTileableModel<OpTy>,
                                                OpTy> {
  FailureOr<SmallVector<AffineMap>> getTileOperandMaps(Operation *op) const {
    auto typed = cast<OpTy>(op);
    return nv_tensor_ir::detail::getUnitReshapeTileOperandMaps(
        op->getContext(), typed.getSrcType().getShape(),
        typed.getResultType().getShape());
  }

  FailureOr<SmallVector<Value>> generateTile(Operation *op, OpBuilder &builder,
                                             ArrayRef<Value> operands,
                                             ArrayRef<int64_t> shape,
                                             ValueRange /*coordinates*/) const {
    auto typed = cast<OpTy>(op);
    auto type =
        RankedTensorType::get(shape, typed.getResultType().getElementType());
    Value input = operands.front();
    if (input.getType() == type) {
      return SmallVector<Value>{input};
    }
    return SmallVector<Value>{
        ReshapeOp::create(builder, op->getLoc(), type, input).getResult()};
  }
};
} // namespace

void nv_tensor_ir::registerTensorIRExternalModels(DialectRegistry &registry) {
  registry.addExtension(+[](MLIRContext *ctx, tensor::TensorDialect *) {
    tensor::CollapseShapeOp::attachInterface<
        ReshapeViewModel<tensor::CollapseShapeOp>,
        UnitReshapeTileableModel<tensor::CollapseShapeOp>>(*ctx);
    tensor::ExpandShapeOp::attachInterface<
        ReshapeViewModel<tensor::ExpandShapeOp>,
        UnitReshapeTileableModel<tensor::ExpandShapeOp>>(*ctx);
  });
}
