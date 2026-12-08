// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef TENSOR_IR_ANALYSIS_LAYOUTPROPAGATION_H
#define TENSOR_IR_ANALYSIS_LAYOUTPROPAGATION_H

#include "tensor_ir/Analysis/LayoutSource.h"
#include "tensor_ir/Analysis/ProgramBoundary.h"
#include "tensor_ir/Analysis/ShapeOracle.h"

#include "llvm/ADT/DenseMap.h"

#include <memory>

namespace mlir::nv_tensor_ir {

/// A group of program results normalized into one shared iteration space.
///
/// Materialization (`tir-normalize`) reads only the following from `sources`
/// and `views`, keyed by the operation that defines each value it rebuilds:
///  - Boundary inputs and destination views: a tensor leaf whose dimensions
///    coalesce into one strided dimension each, giving the buffer, offset,
///    extents and strides of a view of that buffer
///    (getBoundaryViewParams).
///  - Segmented operations: a Segmented node with exactly one segment, whose
///    segment operand is the only one the piece reads.
///  - scan_slice: a ScanSlice node and its carry.
///  - Iteration domains without reduction loops: one child per tensor input
///    and indexed loop, as the node itself when there is one child and as a
///    Composite otherwise.
///  - Iteration domains with reduction loops: Domain nodes, as a Composite
///    when there are several, followed by the accumulator layout unless every
///    accumulator starts anew. Each Domain node has one child per tensor input
///    and indexed loop and maps each result dimension to at most one loop.
///  - Indexed loops: a synthetic leaf with a constant offset and constant
///    strides whose dimensions each have one leaf.
/// Every other node is rejected or reached only through views, whose
/// transforms the expected layout already carries.
struct NormalizedResults {
  /// Positions of the results in `ProgramBoundary::outputs`, ascending.
  SmallVector<unsigned> outputs;
  /// Per result, the layout of its computation in the iteration space. Null
  /// for a streaming scan_slice result, which the scan stores step by step.
  SmallVector<normalization::LayoutSourceRef> sources;
  /// Per result, the view of its destination buffer in the iteration space.
  /// Null for a streaming scan_slice result.
  SmallVector<normalization::LayoutSourceRef> views;
};

/// Propagates the layouts of the boundary inputs forward through a program,
/// then normalizes groups of its results: each group shares one iteration
/// space in which every computation layout and destination view is strided.
///
/// Operations describe themselves through interfaces. A TensorViewOpInterface
/// operation views its source, a SegmentedOpInterface operation places its
/// operands side by side, and an IterationDomainOpInterface operation is
/// either a composite of its inputs and the iotas of the loops it indexes, in
/// the coordinates of its results, or, with reduction loops, the iteration
/// domain of its inputs and iotas, composed with its accumulator unless the
/// accumulator starts anew.
class LayoutNormalization {
public:
  /// Propagate layouts forward through the boundary body, with the shape
  /// relations that `relations`, the shape oracle of the boundary operation,
  /// models. The analysis refers to `relations`, which must outlive it.
  static FailureOr<std::unique_ptr<LayoutNormalization>>
  propagate(const ProgramBoundary &boundary, const ShapeOracle &relations);

  /// Normalize the results at positions `outputs` of the boundary outputs
  /// into one iteration space. Several results share it only when their tensor
  /// operands lead back to a common program input, iota, or scan_slice, and
  /// their shapes join per dimension once each result's trailing transposes,
  /// reshapes and elementwise operations with one tensor operand are undone and
  /// the dimensions a trailing reduction drops are restored as unit dimensions.
  ///
  /// The seams of the concatenations the results depend on split the
  /// iteration space into pieces, one per range between seams of each
  /// dimension. Each piece is normalized on its own and writes its own part of
  /// every result; a program without seams is one piece.
  FailureOr<SmallVector<NormalizedResults>>
  normalize(ArrayRef<unsigned> outputs) const;

  const ProgramBoundary &getBoundary() const { return boundary; }
  const ShapeOracle &getShapeOracle() const { return relations; }
  normalization::LayoutContext &getLayoutContext() const { return layouts; }
  normalization::LayoutSourceRef getValueSource(Value value) const {
    return valueSources.lookup(value);
  }

  /// Whether the reductions onto `accumulator` start anew: its layout is a
  /// uniform synthetic leaf, as of a splat or fill, which each reduction
  /// re-creates in its own shape instead of reading it.
  bool startsAnew(Value accumulator) const;

  /// A synthetic leaf of `shape` that is uniform along every dimension.
  normalization::LayoutSourceRef getUniformLeaf(ArrayRef<PolyExpr> shape) const;

private:
  LayoutNormalization(const ProgramBoundary &boundary,
                      const ShapeOracle &relations)
      : boundary(boundary), relations(relations), layouts(relations) {}

  LogicalResult processOperation(Operation *op);
  LogicalResult propagateIterationDomain(IterationDomainOpInterface op);
  LogicalResult propagateView(TensorViewOpInterface op);

  ProgramBoundary boundary;
  const ShapeOracle &relations;
  /// Normalization builds nodes from const queries.
  mutable normalization::LayoutContext layouts;
  llvm::DenseMap<Value, normalization::LayoutSourceRef> valueSources;
};

} // namespace mlir::nv_tensor_ir

#endif // TENSOR_IR_ANALYSIS_LAYOUTPROPAGATION_H
