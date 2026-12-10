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
#include "mlir/Interfaces/ShapedOpInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ValueBoundsOpInterface.h"
#include "mlir/Interfaces/ViewLikeInterface.h"

#include "llvm/ADT/SmallVector.h"

namespace mlir {
namespace nv_tensor_ir {} // namespace nv_tensor_ir
} // namespace mlir

#include "tensor_ir/Dialect/TensorDialect.h.inc"
#include "tensor_ir/Dialect/TensorIRAttrs.h"
#include "tensor_ir/Support/TCutegen.h"

#define GET_TYPEDEF_CLASSES
#include "tensor_ir/Dialect/TensorTypes.h.inc"

namespace mlir::nv_tensor_ir {

/// Returns whether `type` is a ranked tensor supported by TensorIR.
bool isTensorType(Type type);

/// Returns whether `type` is a scalar element type supported by TensorIR.
bool isValidElementType(Type type);

/// Returns whether TensorIR arithmetic accepts the floating-point `type`:
/// f16, bf16, f32, f64, f8E4M3FN, or f8E5M2.
bool isArithmeticFloatType(Type type);

/// Returns the type used for composite evaluation and reduction accumulation:
/// f32 for arithmetic floating-point types narrower than f32, and
/// `elementType` otherwise. See "Numerics" in the dialect description.
Type getComputeElementType(Type elementType);

/// Returns the element type in which backends evaluate the elementwise or
/// built-in reduction `op`. Operations with the `EvaluatesInComputeType` trait
/// use the compute type of their first operand, and built-in reductions use
/// their effective compute type. Targets lack fp8 arithmetic, so fp8
/// comparisons and extrema use f16, which represents both fp8 formats exactly,
/// and other fp8 arithmetic uses f32. Other operations, including conversions
/// and shape casts, use the element type of their first operand.
Type getEvaluationElementType(Operation *op);

/// Returns the operation names of composite TensorIR operations expanded by
/// `tir-expand-ops` into primitive operations.
ArrayRef<StringLiteral> getExpandedCompositeOpNames();

/// Device index arguments use the scalar 32-bit index representation.
Type getKernelArgumentType(Type type);

/// Expand a logical device argument into scalar CUDA Tile parameters. Memrefs
/// expand to an aligned pointer, a dynamic offset, dynamic sizes, and explicit
/// dynamic strides, in that order; static offsets must fit in signed i32.
LogicalResult appendKernelABIType(Type type, SmallVectorImpl<Type> &parameters);

/// Map native scan_slice input dimensions to carry axes. Non-unit dimensions
/// must match a prefix of the non-unit carry dimensions, in order. Unit slice
/// dimensions map to -1. No dimensions are split or merged.
FailureOr<SmallVector<int64_t>>
getScanSliceInputAxes(ArrayRef<int64_t> carryShape,
                      ArrayRef<int64_t> sliceShape);

/// The axis along which `value`, a streaming scan_slice result, stacks one
/// slice per scan step, or std::nullopt for other values.
std::optional<int64_t> getStreamingDimension(Value value);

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

/// One iteration domain over which
/// `IterationDomainOpInterface::buildSegments` builds an operation.
struct DomainSegment {
  /// The new value of each data operand that is no accumulator, in data
  /// operand order.
  SmallVector<Value> operands;
  /// The indexing map of each of `operands`, over the loops of the segment.
  SmallVector<AffineMap> operandMaps;
  /// The indexing map of every result, over the loops of the segment. A
  /// constant `0` marks a unit result dimension that enumerates no loop.
  AffineMap resultMap;
  SmallVector<utils::IteratorType> iteratorTypes;
  /// The extent of each loop of the segment: a constant, a value, or null for
  /// a dynamic extent without a runtime value.
  SmallVector<OpFoldResult> loopSizes;
  /// The index of each loop that the operation indexes, as an affine
  /// expression of the loops of the segment.
  SmallVector<AffineExpr> indices;
};

/// Returns the accumulator of result `result` with only its dimensions
/// `dims`, in that order. The other dimensions of the result are unit.
using AccumulatorFn =
    function_ref<FailureOr<Value>(unsigned result, ArrayRef<unsigned> dims)>;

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

/// The tile operand maps of an elementwise operation or of an
/// IterationDomainOpInterface operation.
FailureOr<SmallVector<AffineMap>> getDefaultTileOperandMaps(Operation *op);

/// The tile operand map of a reshape-like operation that only inserts or
/// removes unit dimensions.
FailureOr<SmallVector<AffineMap>>
getUnitReshapeTileOperandMaps(MLIRContext *context,
                              ArrayRef<int64_t> inputShape,
                              ArrayRef<int64_t> outputShape);

/// Clones `op` with results of tile shape `shape`. `operands` holds, per
/// operand of `op`, its tile or scalar value, or null for a dynamic result
/// extent, which the clone drops.
FailureOr<SmallVector<Value>> cloneOverTiles(Operation *op, OpBuilder &builder,
                                             ArrayRef<Value> operands,
                                             ArrayRef<int64_t> shape);

/// Clones `op` over the operands of its single segment, whose maps are the
/// identity.
FailureOr<SmallVector<Value>> clonePointwise(Operation *op, OpBuilder &builder,
                                             ArrayRef<DomainSegment> segments);
} // namespace detail

/// Converts the dimensions of `tensorType` to a flat tcutegen shape.
tcutegen::Shape getShapeRef(RankedTensorType tensorType);

/// Registers external TensorIR operation interface models on upstream dialects.
void registerTensorIRExternalModels(DialectRegistry &registry);

/// Extracts TensorIR-specific information about a ModuleOp. This is
/// an interface to access the typed information that is stored
/// using `nv_tensor_ir.*` discardable attributes.
///
/// Prefer to use this API instead of `module->getAttrOfType<...>()` accesses.
class ModuleInfo {
public:
  explicit ModuleInfo(ModuleOp module) : module(module) {}

  /// Returns the information about the native host object, if present.
  DenseI8ResourceElementsAttr getNativeHostObject() const;
  ArrayAttr getNativeEntrypoints() const;
  StringAttr getNativeTriple() const;

  /// Returns the compiled CUDA Tile binary, kernel records, and remarks.
  CudaTileCompilationAttr getCudaTileCompilation() const;

private:
  ModuleOp module;
};

} // namespace mlir::nv_tensor_ir

namespace mlir::OpTrait::nv_tensor_ir {
/// Marks operations whose floating-point instances evaluate in the compute
/// type of their element type.
template <typename ConcreteType>
class EvaluatesInComputeType
    : public TraitBase<ConcreteType, EvaluatesInComputeType> {};
} // namespace mlir::OpTrait::nv_tensor_ir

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
