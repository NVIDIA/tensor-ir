// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/// Shape relations of individual operations. Each model reads operand and
/// result extents through a ShapeRelationBuilder and records equalities
/// between them.

#include "ShapeRelationModels.h"

#include "tensor_ir/Dialect/TensorIR.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinTypes.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace mlir::nv_tensor_ir;
using nv_tensor_ir::detail::ShapeRelationBuilder;

ShapeRelationBuilder::~ShapeRelationBuilder() = default;

PolyExpr ShapeRelationBuilder::getExpr(OpFoldResult value) {
  if (auto constant = getConstantIntValue(value)) {
    return getConstant(*constant);
  }
  return getExpr(cast<Value>(value));
}

PolyExpr ShapeRelationBuilder::getConstant(int64_t value) {
  return PolyExpr::getConstant(getContext(), value);
}

SmallVector<PolyExpr> ShapeRelationBuilder::getShape(Value value) {
  auto type = cast<ShapedType>(value.getType());
  assert(type.hasRank() && "value must be ranked");
  SmallVector<PolyExpr> shape;
  for (int64_t dim = 0; dim < type.getRank(); ++dim) {
    shape.push_back(getExpr(value, dim));
  }
  return shape;
}

std::optional<std::pair<Value, int64_t>>
nv_tensor_ir::detail::matchConstantDim(Operation *op) {
  auto dim = dyn_cast<ShapedDimOpInterface>(op);
  if (!dim) {
    return std::nullopt;
  }
  std::optional<int64_t> index = getConstantIntValue(dim.getDimension());
  if (!index) {
    return std::nullopt;
  }
  return std::make_pair(dim.getShapedValue(), *index);
}

/// Equates the extents of two ranked shaped values dimension by dimension.
static void equateShapes(ShapeRelationBuilder &builder, Operation *op,
                         Value lhs, Value rhs) {
  auto lhsType = dyn_cast<ShapedType>(lhs.getType());
  auto rhsType = dyn_cast<ShapedType>(rhs.getType());
  if (!lhsType || !rhsType || !lhsType.hasRank() || !rhsType.hasRank()) {
    return;
  }
  assert(lhsType.getRank() == rhsType.getRank() &&
         "verified operations equate shapes of equal rank");
  for (int64_t dim = 0; dim < lhsType.getRank(); ++dim) {
    PolyExpr lhsExpr = builder.getExpr(lhs, dim);
    PolyExpr rhsExpr = builder.getExpr(rhs, dim);
    builder.equate(lhsExpr, rhsExpr, op, dim);
  }
}

/// Product of all extents of a ranked shaped value.
static PolyExpr getVolume(ShapeRelationBuilder &builder, Value value) {
  PolyExpr product = builder.getConstant(1);
  for (PolyExpr extent : builder.getShape(value)) {
    product = product * extent;
  }
  return product;
}

/// Equates dimension `dim` of `result` (or `result` itself) with its exact
/// value bound in terms of `dependencies`.
static LogicalResult equateValueBound(ShapeRelationBuilder &builder,
                                      Operation *op, Value result,
                                      std::optional<int64_t> dim,
                                      const ValueDimList &dependencies) {
  AffineMap map;
  ValueDimList mapOperands;
  if (failed(ValueBoundsConstraintSet::computeDependentBound(
          map, mapOperands, presburger::BoundType::EQ,
          ValueBoundsConstraintSet::Variable(result, dim), dependencies))) {
    return failure();
  }
  SmallVector<PolyExpr> operands;
  for (auto [value, operandDim] : mapOperands) {
    operands.push_back(builder.getExpr(value, operandDim));
  }
  builder.equateAffine(op, result, dim, map.getResult(0), operands,
                       map.getNumDims());
  return success();
}

/// Bounds every index result and dynamic result dimension of `op` through
/// its value-bounds model, preferring entry-block arguments over operands.
static void boundResults(ShapeRelationBuilder &builder, Operation *op) {
  ValueDimList operandDependencies;
  for (Value operand : op->getOperands()) {
    if (operand.getType().isIndex()) {
      operandDependencies.emplace_back(operand, std::nullopt);
    } else if (auto type = dyn_cast<ShapedType>(operand.getType());
               type && type.hasRank()) {
      for (int64_t dim = 0; dim < type.getRank(); ++dim) {
        operandDependencies.emplace_back(operand, dim);
      }
    }
  }
  auto bound = [&](Value result, std::optional<int64_t> dim) {
    if (succeeded(equateValueBound(builder, op, result, dim,
                                   builder.getArgumentDependencies()))) {
      return;
    }
    (void)equateValueBound(builder, op, result, dim, operandDependencies);
  };
  for (Value result : op->getResults()) {
    if (builder.hasOutOfRangeDim(result)) {
      continue;
    }
    if (result.getType().isIndex()) {
      bound(result, std::nullopt);
      continue;
    }
    auto type = dyn_cast<ShapedType>(result.getType());
    if (!type || !type.hasRank()) {
      continue;
    }
    for (int64_t dim = 0; dim < type.getRank(); ++dim) {
      if (type.isDynamicDim(dim)) {
        bound(result, dim);
      }
    }
  }
}

/// Equates an index arithmetic result with the polynomial of its operands.
static void modelIndexArithmetic(ShapeRelationBuilder &builder, Operation *op) {
  PolyExpr lhs = builder.getExpr(op->getOperand(0));
  PolyExpr rhs = builder.getExpr(op->getOperand(1));
  PolyExpr expression = isa<arith::AddIOp>(op)   ? lhs + rhs
                        : isa<arith::SubIOp>(op) ? lhs - rhs
                                                 : lhs * rhs;
  PolyExpr resultExpr = builder.getExpr(op->getResult(0));
  builder.equate(resultExpr, expression, op);
}

static void modelAffineApply(ShapeRelationBuilder &builder,
                             affine::AffineApplyOp apply) {
  SmallVector<PolyExpr> operands;
  for (Value operand : apply.getMapOperands()) {
    operands.push_back(builder.getExpr(operand));
  }
  builder.equateAffine(apply, apply.getResult(), std::nullopt,
                       apply.getMap().getResult(0), operands,
                       apply.getMap().getNumDims());
}

/// Equates the source and destination, and the destination with the result
/// when the operation has tensor semantics.
static void modelMaterializeInDestination(
    ShapeRelationBuilder &builder,
    bufferization::MaterializeInDestinationOp materialize) {
  equateShapes(builder, materialize, materialize.getSource(),
               materialize.getDest());
  if (Value result = materialize.getResult()) {
    equateShapes(builder, materialize, result, materialize.getDest());
  }
}

/// Equates each body argument with its input and each result with the value
/// the body yields.
static void modelCompute(ShapeRelationBuilder &builder, ComputeOp compute) {
  auto equate = [&](Value lhs, Value rhs) {
    if (isa<RankedTensorType>(lhs.getType())) {
      equateShapes(builder, compute, lhs, rhs);
    } else if (lhs.getType().isIndex()) {
      PolyExpr lhsExpr = builder.getExpr(lhs);
      PolyExpr rhsExpr = builder.getExpr(rhs);
      builder.equate(lhsExpr, rhsExpr, compute);
    }
  };
  Block &body = compute.getBody().front();
  for (auto [argument, input] :
       llvm::zip_equal(body.getArguments(), compute.getInputs())) {
    equate(argument, input);
  }
  for (auto [result, value] : llvm::zip_equal(
           compute.getResults(), body.getTerminator()->getOperands())) {
    equate(result, value);
  }
}

static void modelAssumeShape(ShapeRelationBuilder &builder,
                             AssumeShapeOp assume) {
  for (auto [dim, size] : llvm::enumerate(assume.getMixedSizes())) {
    PolyExpr dimensionExpr = builder.getExpr(assume.getInput(), dim);
    PolyExpr sizeExpr = builder.getExpr(size);
    builder.equate(dimensionExpr, sizeExpr, assume, dim, /*assumption=*/true);
  }
}

/// Equates dynamic result dimensions with their `dynamic_dims` operands.
static void modelDynamicDims(ShapeRelationBuilder &builder,
                             DynamicDimsOpInterface dynamic) {
  if (dynamic.getDynamicDims().empty()) {
    return;
  }
  Operation *op = dynamic.getOperation();
  for (OpResult result : op->getResults()) {
    auto type = dyn_cast<RankedTensorType>(result.getType());
    if (!type) {
      continue;
    }
    for (int64_t dim = 0; dim < type.getRank(); ++dim) {
      if (!type.isDynamicDim(dim)) {
        continue;
      }
      PolyExpr dimensionExpr = builder.getExpr(result, dim);
      PolyExpr sizeExpr = builder.getExpr(
          dynamic.getDimensionSize(result.getResultNumber(), dim));
      builder.equate(dimensionExpr, sizeExpr, op, dim);
    }
  }
}

/// Sums the extents of `inputs` along dimension `dimension` of `output`, the
/// concatenation of `inputs` that `op` computes, and equates the others.
static void modelConcatenate(ShapeRelationBuilder &builder, Operation *op,
                             Value output, ValueRange inputs,
                             int64_t dimension) {
  auto type = cast<RankedTensorType>(output.getType());
  for (int64_t dim = 0; dim < type.getRank(); ++dim) {
    PolyExpr result = builder.getExpr(output, dim);
    if (dim == dimension) {
      PolyExpr sum = builder.getConstant(0);
      for (Value input : inputs) {
        sum = sum + builder.getExpr(input, dim);
      }
      builder.equate(result, sum, op, dim);
      continue;
    }
    for (Value input : inputs) {
      PolyExpr inputExpr = builder.getExpr(input, dim);
      builder.equate(result, inputExpr, op, dim);
    }
  }
}

/// Equates the extents a gather requires to be equal: the batch extents agree
/// across the source, indices and result, the result holds as many windows
/// as the indices, and a dynamic window covers its whole source dimension.
static void modelGather(ShapeRelationBuilder &builder, GatherOp gather) {
  Value src = gather.getSrc();
  Value indices = gather.getIndices();
  Value result = gather.getResult();
  const int64_t batchDims = gather.getBatchDims();
  for (int64_t dim = 0; dim < batchDims; ++dim) {
    PolyExpr extent = builder.getExpr(src, dim);
    builder.equate(extent, builder.getExpr(indices, dim), gather, dim);
    builder.equate(extent, builder.getExpr(result, dim), gather, dim);
  }
  builder.equate(builder.getExpr(indices, batchDims),
                 builder.getExpr(result, batchDims), gather, batchDims);
  // Result dimension d + 1 is the window extent in source dimension d. The
  // verifier allows a dynamic one only where it is the whole source extent.
  auto resultType = cast<RankedTensorType>(result.getType());
  for (int64_t dim = batchDims; dim + 1 < resultType.getRank(); ++dim) {
    if (resultType.isDynamicDim(dim + 1)) {
      builder.equate(builder.getExpr(src, dim),
                     builder.getExpr(result, dim + 1), gather, dim + 1);
    }
  }
}

/// Equates the extents a scatter requires to be equal: every destination and
/// result have the shape of the first destination, every update has the shape
/// of the first update, the batch extents agree
/// across the destinations, indices and updates, and the indices and updates
/// hold as many windows.
static void modelScatter(ShapeRelationBuilder &builder, ScatterOp scatter) {
  Value dest = scatter.getDests().front();
  for (auto [other, result] :
       llvm::zip_equal(scatter.getDests(), scatter.getResults())) {
    equateShapes(builder, scatter, dest, other);
    equateShapes(builder, scatter, dest, result);
  }
  Value indices = scatter.getIndices();
  Value updates = scatter.getUpdates().front();
  for (Value other : scatter.getUpdates()) {
    equateShapes(builder, scatter, updates, other);
  }
  const int64_t batchDims = scatter.getBatchDims();
  for (int64_t dim = 0; dim < batchDims; ++dim) {
    PolyExpr extent = builder.getExpr(dest, dim);
    builder.equate(extent, builder.getExpr(indices, dim), scatter, dim);
    builder.equate(extent, builder.getExpr(updates, dim), scatter, dim);
  }
  builder.equate(builder.getExpr(indices, batchDims),
                 builder.getExpr(updates, batchDims), scatter, batchDims);
}

/// Equates the dimensions of `values` that `maps` map to the same loop of
/// `op`.
static void equateLoopExtents(ShapeRelationBuilder &builder, Operation *op,
                              ArrayRef<Value> values, ArrayRef<AffineMap> maps,
                              unsigned numLoops) {
  SmallVector<PolyExpr> extents(numLoops);
  for (auto [value, map] : llvm::zip_equal(values, maps)) {
    for (auto [dim, expr] : llvm::enumerate(map.getResults())) {
      auto axis = dyn_cast<AffineDimExpr>(expr);
      if (!axis) {
        continue;
      }
      PolyExpr next = builder.getExpr(value, dim);
      PolyExpr &extent = extents[axis.getPosition()];
      if (!extent) {
        extent = next;
        continue;
      }
      builder.equate(extent, next, op, dim);
    }
  }
}

/// Equates the data-operand and result dimensions that index the same loop.
static void modelIterationDomain(ShapeRelationBuilder &builder,
                                 IterationDomainOpInterface domain) {
  equateLoopExtents(builder, domain.getOperation(), domain.getIndexedValues(),
                    domain.getIterationDomainMaps(), domain.getNumLoops());
}

static void modelReshape(ShapeRelationBuilder &builder, ReshapeOp reshape) {
  PolyExpr inputVolume = getVolume(builder, reshape.getInput());
  PolyExpr outputVolume = getVolume(builder, reshape.getOutput());
  builder.equate(inputVolume, outputVolume, reshape);
}

/// Equates each dimension of `low` with the product of the dimensions of
/// `high` in its reassociation group, as tensor.collapse_shape and
/// tensor.expand_shape relate them. A rank-0 `low` has no groups, but still
/// holds as many elements as `high`: one.
static void modelReassociation(ShapeRelationBuilder &builder, Operation *op,
                               Value low, Value high,
                               ArrayRef<ReassociationIndices> groups) {
  if (groups.empty()) {
    builder.equate(builder.getConstant(1), getVolume(builder, high), op);
    return;
  }
  for (auto [dim, group] : llvm::enumerate(groups)) {
    PolyExpr product = builder.getConstant(1);
    for (int64_t highDim : group) {
      product = product * builder.getExpr(high, highDim);
    }
    builder.equate(builder.getExpr(low, dim), product, op,
                   static_cast<int64_t>(dim));
  }
}

/// Equates all ranked shaped operand and result shapes of operations whose
/// traits require identical shapes. Returns true if a ranked shaped operand
/// determines the result shapes.
static bool modelShapePreservingTraits(ShapeRelationBuilder &builder,
                                       Operation *op) {
  if (!op->hasTrait<OpTrait::Elementwise>() &&
      !op->hasTrait<OpTrait::SameOperandsAndResultShape>() &&
      !op->hasTrait<OpTrait::SameOperandsAndResultType>()) {
    return false;
  }
  Value reference;
  for (Value operand : op->getOperands()) {
    auto type = dyn_cast<ShapedType>(operand.getType());
    if (!type || !type.hasRank()) {
      continue;
    }
    if (!reference) {
      reference = operand;
    } else {
      equateShapes(builder, op, reference, operand);
    }
  }
  if (!reference) {
    return false;
  }
  for (Value result : op->getResults()) {
    equateShapes(builder, op, reference, result);
  }
  return true;
}

void nv_tensor_ir::detail::populateShapeRelations(
    Operation *op, ShapeRelationBuilder &builder) {
  if (auto dynamic = dyn_cast<DynamicDimsOpInterface>(op)) {
    modelDynamicDims(builder, dynamic);
  }
  if (isa<arith::AddIOp, arith::SubIOp, arith::MulIOp>(op) &&
      op->getResult(0).getType().isIndex()) {
    modelIndexArithmetic(builder, op);
    return;
  }
  bool modeled =
      TypeSwitch<Operation *, bool>(op)
          .Case([&](ComputeOp compute) {
            modelCompute(builder, compute);
            return true;
          })
          // A dimension query shares its source extent's column.
          .Case([&](ShapedDimOpInterface dim) {
            (void)builder.getExpr(dim->getResult(0));
            return true;
          })
          .Case([&](affine::AffineApplyOp apply) {
            modelAffineApply(builder, apply);
            return true;
          })
          .Case([&](bufferization::MaterializeInDestinationOp materialize) {
            modelMaterializeInDestination(builder, materialize);
            return true;
          })
          .Case([&](AssumeShapeOp assume) {
            modelAssumeShape(builder, assume);
            return true;
          })
          .Case([&](GatherOp gather) {
            modelGather(builder, gather);
            return true;
          })
          .Case([&](ScatterOp scatter) {
            modelScatter(builder, scatter);
            return true;
          })
          .Case([&](UpdateSliceOp updateSlice) {
            equateShapes(builder, updateSlice, updateSlice.getDest(),
                         updateSlice.getResult());
            return true;
          })
          .Case([&](SegmentedOpInterface segmented) {
            modelConcatenate(builder, segmented, segmented->getResult(0),
                             segmented.getSegmentOperands(),
                             segmented.getSegmentedDimension());
            return true;
          })
          .Case([&](IterationDomainOpInterface domain) {
            modelIterationDomain(builder, domain);
            return true;
          })
          .Case([&](ReshapeOp reshape) {
            modelReshape(builder, reshape);
            return true;
          })
          .Case([&](tensor::CollapseShapeOp collapse) {
            modelReassociation(builder, collapse, collapse.getResult(),
                               collapse.getSrc(),
                               collapse.getReassociationIndices());
            return true;
          })
          .Case([&](tensor::ExpandShapeOp expand) {
            modelReassociation(builder, expand, expand.getSrc(),
                               expand.getResult(),
                               expand.getReassociationIndices());
            return true;
          })
          .Default(false);
  if (modeled) {
    return;
  }
  // Value-bounds models of shape-preserving operations, such as arith, may
  // bound only index values.
  if (modelShapePreservingTraits(builder, op)) {
    return;
  }
  if (isa<ValueBoundsOpInterface>(op)) {
    boundResults(builder, op);
  }
}
