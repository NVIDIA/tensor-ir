// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef TENSOR_IR_DIALECT_TENSOR_IR_H_
#define TENSOR_IR_DIALECT_TENSOR_IR_H_

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Dialect/Ptr/IR/PtrTypes.h"
#include "mlir/Dialect/Utils/StructuredOpsUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/RegionKindInterface.h"
#include "mlir/IR/Value.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ValueBoundsOpInterface.h"
#include "mlir/Interfaces/ViewLikeInterface.h"

#include "llvm/ADT/SmallVector.h"

namespace mlir {
namespace nv_tensor_ir {} // namespace nv_tensor_ir
} // namespace mlir

#include "tensor_ir/Dialect/TensorDialect.h.inc"
#include "tensor_ir/Dialect/TensorIRAttrs.h"

#define GET_TYPEDEF_CLASSES
#include "tensor_ir/Dialect/TensorTypes.h.inc"

namespace mlir::nv_tensor_ir {

/// Returns whether `type` is a ranked tensor supported by TensorIR.
bool isTensorType(Type type);

/// Returns whether `type` is a scalar element type supported by TensorIR.
bool isValidElementType(Type type);

/// Map native scan_slice input dimensions to carry axes. Non-unit dimensions
/// must match a prefix of the non-unit carry dimensions, in order. Unit slice
/// dimensions map to -1. No dimensions are split or merged.
FailureOr<SmallVector<int64_t>>
getScanSliceInputAxes(ArrayRef<int64_t> carryShape,
                      ArrayRef<int64_t> sliceShape);

/// Returns true if `value` is a block argument of a TensorIR graph.
bool isGraphInput(Value value);

/// Returns true if `value` is consumed by a TensorIR graph results operation.
bool isGraphOutput(Value value);

/// Returns the common extent of two dimensions, treating a dynamic extent as
/// an unknown value that may be refined by a static extent.
FailureOr<int64_t> mergeEqualDimensions(int64_t lhs, int64_t rhs);

/// Verifies the shared A (..., M, K), B (..., K, N), C (..., M, N) shape
/// contract used by matrix multiplication operations.
LogicalResult verifyMatmulShapes(Operation *op, RankedTensorType aType,
                                 RankedTensorType bType,
                                 RankedTensorType cType);

namespace detail {
/// Verify the operand/result contract shared by DynamicDimsOpInterface ops.
LogicalResult verifyDynamicDimsOpInterface(Operation *op,
                                           bool allowOmitted = false);

/// Verify the indexing maps of an IterationDomainOpInterface operation.
LogicalResult verifyIterationDomainOpInterface(Operation *op);

/// Return the operands of `op` outside its `dynamic_sizes` segment.
SmallVector<OpOperand *> getDataOperands(Operation *op);

/// Return the static extent of each loop of the iteration domain of `op`.
SmallVector<int64_t> getStaticLoopRanges(Operation *op);

/// Return the extents of result `resultNumber` of the iteration domain
/// operation `op`, reading dimensions of `operands` in place of the operands
/// of `op`.
SmallVector<OpFoldResult> getMixedResultSizes(OpBuilder &b, Operation *op,
                                              ValueRange operands,
                                              unsigned resultNumber);
} // namespace detail

/// Converts the dimensions of `tensorType` to a flat tcutegen shape.
tcutegen::Shape getShapeRef(RankedTensorType tensorType);

/// Access typed module metadata produced during CUDA Tile compilation.
class ModuleInfo {
public:
  explicit ModuleInfo(ModuleOp module) : module(module) {}
  CudaTileCompilationAttr getCudaTileCompilation() const;
  StringAttr getNativeTriple() const;

private:
  ModuleOp module;
};

} // namespace mlir::nv_tensor_ir

// Disable clang-format to prevent the includes to be rearranged
// and break dependencies between them.
// clang-format off
#include "tensor_ir/Dialect/TensorOpInterfaces.h.inc"
// clang-format on

namespace mlir::nv_tensor_ir {
/// Iteration domain of a pointwise operation: one parallel loop per dimension
/// of the first result, with identity operand and result indexing maps.
template <typename ConcreteType>
class PointwiseIterationDomain
    : public OpTrait::TraitBase<ConcreteType, PointwiseIterationDomain> {
public:
  SmallVector<utils::IteratorType> getLoopIteratorTypes() {
    return SmallVector<utils::IteratorType>(getIdentityMap().getNumDims(),
                                            utils::IteratorType::parallel);
  }

  SmallVector<AffineMap> getOperandIndexingMaps() {
    return SmallVector<AffineMap>(this->getOperation()->getNumOperands(),
                                  getIdentityMap());
  }

  SmallVector<AffineMap> getResultIndexingMaps() {
    return SmallVector<AffineMap>(this->getOperation()->getNumResults(),
                                  getIdentityMap());
  }

private:
  AffineMap getIdentityMap() {
    Operation *op = this->getOperation();
    return AffineMap::getMultiDimIdentityMap(
        cast<RankedTensorType>(op->getResult(0).getType()).getRank(),
        op->getContext());
  }
};
} // namespace mlir::nv_tensor_ir

#define GET_OP_CLASSES
#include "tensor_ir/Dialect/TensorOps.h.inc"

#endif // TENSOR_IR_DIALECT_TENSOR_IR_H_
