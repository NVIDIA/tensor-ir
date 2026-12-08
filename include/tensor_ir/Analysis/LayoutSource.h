// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//===- LayoutSource.h - Shadow graph of TensorIR layout sources ---*-C++-*-===//
//
// LayoutSource tracks tensor provenance as strided projections over boundary
// tensors. Tensor leaves represent external or synthetic values; Composite
// is a pointwise operation whose children are the sources of its tensor
// operands, in operand order, or a group of sources sharing one coordinate
// space; Segmented places sources on consecutive ranges of one dimension;
// Domain describes the iteration domain of a reduction or contraction;
// ScanSlice wraps the carry of a scan whose inputs stream sequentially outside
// the iteration space.
//
// Domain loops have extents and iterator types. Each operand axis enumerates
// one loop and each result axis lists the loops it enumerates. The role of a
// loop follows from its iterator type and the operands that enumerate it,
// independently of strides. Reshape, broadcast, transpose, and slice transform
// these mappings; normalize reconciles the subtree into one shared iteration
// space.
//
// The seams of a tree are the positions along each dimension at which a
// segmented node in it changes source. Normalization takes a tree without
// seams: restricting a tree to a range between two seams of a dimension
// selects one segment of every segmented node along it.
//
// A tensor leaf's layout and offset map its coordinates to the memory of the
// boundary buffer it views, so a normalized leaf is directly a strided view of
// that buffer.
//
// Nodes live in a LayoutContext that hash-conses them, so structurally equal
// nodes are one object and compare equal by pointer. A tree is a DAG whose
// shared subtrees are transformed once.
//
//===----------------------------------------------------------------------===//

#ifndef TENSOR_IR_ANALYSIS_LAYOUTSOURCE_H
#define TENSOR_IR_ANALYSIS_LAYOUTSOURCE_H

#include "tensor_ir/Analysis/ProgramBoundary.h"
#include "tensor_ir/Analysis/ShapeOracle.h"
#include "tensor_ir/Analysis/SymbolicLayout.h"

#include "mlir/Dialect/Utils/StructuredOpsUtils.h"
#include "mlir/IR/Value.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/FoldingSet.h"
#include "llvm/ADT/PointerUnion.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Allocator.h"

#include <optional>

namespace mlir::nv_tensor_ir::normalization {

//===----------------------------------------------------------------------===//
// LayoutSource
//===----------------------------------------------------------------------===//

class LayoutSource;
/// A node owned by its LayoutContext. Two references are equal exactly when
/// they denote structurally equal nodes.
using LayoutSourceRef = const LayoutSource *;

class LayoutContext;

/// A loop of an iteration domain.
struct DomainLoop {
  PolyExpr extent;
  utils::IteratorType iteratorType = utils::IteratorType::parallel;
};

/// An immutable, uniqued node in the layout shadow graph. Transformation
/// methods return nodes of the same context, with a null pointer signifying an
/// invalid transformation.
///
/// Every expression a node stores, its shape included, is in normalized form,
/// so expressions of nodes compare with `==`. Factories and transforms
/// normalize the expressions they are given and return null when one does not
/// normalize.
class LayoutSource : public llvm::FoldingSetNode {
public:
  enum class Kind { Tensor, Composite, Segmented, Domain, ScanSlice };

  //===--------------------------------------------------------------------===//
  // Construction
  //===--------------------------------------------------------------------===//

  /// Constructs a leaf view of `buffer`, or, when `buffer` is null, a
  /// synthetic leaf: a constant, splat or iota, which views no buffer. A leaf
  /// is identified by its buffer, offset and layout, so synthetic leaves of
  /// equal layouts, which compute equal coordinates, are one node.
  static LayoutSourceRef getTensor(LayoutContext &context,
                                   BoundaryBuffer buffer, PolyExpr offset,
                                   SymbolicLayout layout);

  /// The remaining nodes belong to the context of their children.
  ///
  /// A composite keeps `sources` in order, repeated ones included, so child i
  /// of a pointwise operation is the source of its tensor operand i. A single
  /// source is its own composite.
  static LayoutSourceRef getComposite(llvm::ArrayRef<LayoutSourceRef> sources);

  /// Builds the node that is `sources[i]` on the i-th of consecutive ranges
  /// of `dimension`, each as long as its source along it. Segment i reads
  /// operand `operands[i]` of the segmented operation, which differs from i
  /// once a slice or restriction drops segments. The sources share every
  /// other extent. Segments of static extent zero are dropped, except the
  /// last one left. A node with one segment selects that operand; its
  /// dimension is 0. Returns null unless there is one operand per source.
  static LayoutSourceRef getSegmented(int64_t dimension,
                                      llvm::ArrayRef<LayoutSourceRef> sources,
                                      llvm::ArrayRef<unsigned> operands);

  /// Builds the iteration domain of a reduction or contraction whose operands
  /// are `sources`: the inputs of a reduction, which share one loop list, or
  /// the lhs and rhs of a contraction. `operandLoops` lists, per source, the
  /// loop each of its dimensions enumerates, whose extent is that of the
  /// dimension. `resultLoops` lists the loops each result dimension enumerates
  /// in row-major order, outermost first; an empty list denotes a unit
  /// dimension. Each source enumerates every reduction loop once. Each parallel
  /// loop with a non-unit extent appears in exactly one result dimension, and
  /// reduction loops appear in none. The node numbers the loops in order of
  /// first use, result loops first, and drops the loops that no list uses.
  static LayoutSourceRef
  getDomain(llvm::ArrayRef<DomainLoop> loops,
            llvm::ArrayRef<LayoutSourceRef> sources,
            llvm::ArrayRef<llvm::SmallVector<unsigned>> operandLoops,
            llvm::ArrayRef<llvm::SmallVector<unsigned>> resultLoops);

  /// Only `carry` joins the surrounding iteration space. The region lowers in
  /// the logical shape of the carry, unit axes included, which the node takes
  /// as its shape. A reshape may only insert or remove unit dimensions, which
  /// changes the shape of the node but not of its carry.
  static LayoutSourceRef getScanSlice(LayoutSourceRef carry);

  //===--------------------------------------------------------------------===//
  // Accessors
  //===--------------------------------------------------------------------===//

  Kind getKind() const { return kind; }
  bool isTensor() const { return kind == Kind::Tensor; }

  /// Dimensions indexing this node's coordinate space. The reduction loops of
  /// a `Domain` do not appear in it.
  llvm::ArrayRef<PolyExpr> getShape() const { return shape; }

  // Tensor.
  /// The buffer that the leaf views, or null for a synthetic leaf.
  BoundaryBuffer getBuffer() const;
  bool isSynthetic() const { return isTensor() && !buffer; }
  const PolyExpr &getOffset() const;
  const SymbolicLayout &getLayout() const;

  // Composite / Segmented / Domain / ScanSlice (the carry).
  llvm::ArrayRef<LayoutSourceRef> getSources() const { return sources; }
  size_t size() const { return sources.size(); }
  const LayoutSourceRef &getSource(size_t index) const {
    return sources[index];
  }
  // Segmented.
  int64_t getDimension() const;
  /// The operand of the segmented operation that each segment reads.
  llvm::ArrayRef<unsigned> getSegmentOperands() const;
  /// The first position of segment `index` along the dimension.
  PolyExpr getSegmentBegin(size_t index) const;
  PolyExpr getSegmentExtent(size_t index) const;

  // Domain.
  llvm::ArrayRef<DomainLoop> getLoops() const;
  /// The loop each dimension of source `index` enumerates.
  llvm::ArrayRef<unsigned> getOperandLoops(size_t index) const;
  /// The loops each result dimension enumerates, outermost first.
  llvm::ArrayRef<llvm::SmallVector<unsigned>> getResultLoops() const;

  // ScanSlice.
  const LayoutSourceRef &getCarry() const;

  //===--------------------------------------------------------------------===//
  // Transforms
  //===--------------------------------------------------------------------===//

  LayoutSourceRef reshape(llvm::ArrayRef<PolyExpr> newShape) const;
  LayoutSourceRef broadcastTo(llvm::ArrayRef<PolyExpr> newShape) const;
  LayoutSourceRef transpose(llvm::ArrayRef<int64_t> permutation) const;
  /// Restricts each dimension to the indices from its start up to its limit,
  /// exclusive, by its stride. Fails unless there is one start, limit and
  /// stride per dimension, every window is non-empty with a positive stride,
  /// and no limit exceeds a static extent. As in `nv_tensor_ir.slice`, a
  /// start of `ShapedType::kDynamic` takes the next of `dynamicStarts` and
  /// counts its limit from zero; only plain and composite tensor views slice
  /// at runtime starts.
  LayoutSourceRef slice(llvm::ArrayRef<int64_t> starts,
                        llvm::ArrayRef<int64_t> limits,
                        llvm::ArrayRef<int64_t> strides,
                        llvm::ArrayRef<PolyExpr> dynamicStarts = {}) const;

  /// Normalizes the tree so all subtrees share a unified iteration space,
  /// merging adjacent dimensions where all components are contiguous. This
  /// canonical fixed point serves as input to tiling and `tir-normalize`.
  LayoutSourceRef normalize() const;

  /// The permutation that transposes this node into `target`, if one does.
  std::optional<llvm::SmallVector<int64_t>>
  getPermutationTo(const LayoutSource &target) const;

  //===--------------------------------------------------------------------===//
  // Seams
  //===--------------------------------------------------------------------===//

  /// The seams of each dimension, ascending and without the ends of the
  /// dimension. A tree without a segmented node of several segments has none.
  /// Returns std::nullopt when the seams of two nodes cannot be ordered, or
  /// when a seam falls inside a loop that a result dimension enumerates with
  /// inner loops.
  std::optional<llvm::SmallVector<llvm::SmallVector<PolyExpr>>>
  getSeams() const;

  /// The seams that the sources of an iteration domain place on each of its
  /// loops, reduction loops included, or std::nullopt as for `getSeams`.
  std::optional<llvm::SmallVector<llvm::SmallVector<PolyExpr>>>
  getLoopSeams() const;

  /// Restricts the tree to `[begin, begin + extent)` along `dimension`, a
  /// range that no seam crosses: a tensor leaf gains the offset of the range,
  /// a segmented node along `dimension` selects the segment containing the
  /// range, and an iteration domain restricts the loop the dimension
  /// enumerates. Returns null when the range is not expressible.
  LayoutSourceRef restrict(int64_t dimension, PolyExpr begin,
                           PolyExpr extent) const;

  /// Restricts loop `loop` of an iteration domain to `[begin, begin +
  /// extent)`, and every source along the dimension that enumerates it.
  /// Returns null when the range is not expressible.
  LayoutSourceRef restrictLoop(unsigned loop, PolyExpr begin,
                               PolyExpr extent) const;

  PolyExprContext &getExprContext() const;
  LayoutContext &getLayoutContext() const { return *context; }

  /// Prints the tree. A non-leaf node that the tree references more than once
  /// prints once, as a definition `#k = ...` in a trailing `where` clause, and
  /// is referenced as `#k`; every other node prints inline.
  void print(llvm::raw_ostream &os, bool symbolic = false) const;

  /// Adds the identity of this node to `id`.
  void Profile(llvm::FoldingSetNodeID &id) const;

private:
  enum class Transform {
    Reshape,
    BroadcastTo,
    Transpose,
    Slice,
    Normalize,
    Restrict,
    RestrictLoop
  };

  explicit LayoutSource(LayoutContext &context, Kind kind)
      : context(&context), kind(kind) {}

  /// Returns the unique node equal to `node`, whose expressions are
  /// normalized. A node not yet interned computes its normalized shape here,
  /// except a scan_slice, whose shape is part of its identity; the result is
  /// null when that shape does not normalize.
  static LayoutSourceRef intern(LayoutSource &&node);

  /// Returns the memoized result of `transform` with `arguments` on this node,
  /// computing it with `compute` once.
  LayoutSourceRef memoize(Transform transform,
                          llvm::ArrayRef<uint64_t> arguments,
                          llvm::function_ref<LayoutSourceRef()> compute) const;

  LayoutSourceRef reshapeImpl(llvm::ArrayRef<PolyExpr> newShape) const;
  LayoutSourceRef broadcastToImpl(llvm::ArrayRef<PolyExpr> newShape) const;
  LayoutSourceRef transposeImpl(llvm::ArrayRef<int64_t> permutation) const;
  LayoutSourceRef sliceImpl(llvm::ArrayRef<int64_t> starts,
                            llvm::ArrayRef<int64_t> limits,
                            llvm::ArrayRef<int64_t> strides,
                            llvm::ArrayRef<PolyExpr> dynamicStarts) const;
  LayoutSourceRef normalizeImpl() const;
  LayoutSourceRef restrictImpl(int64_t dimension, PolyExpr begin,
                               PolyExpr extent) const;
  LayoutSourceRef restrictLoopImpl(unsigned loop, PolyExpr begin,
                                   PolyExpr extent) const;
  std::optional<llvm::SmallVector<llvm::SmallVector<PolyExpr>>>
  getSeamsImpl() const;

  /// Applies `transform` to the layout of a tensor leaf, accumulating any
  /// offset it adds.
  LayoutSourceRef transformTensor(
      llvm::function_ref<StatusOr<SymbolicLayout>(PolyExpr &offset)> transform)
      const;

  LayoutContext *context;
  Kind kind;
  llvm::SmallVector<PolyExpr> shape;

  // Tensor.
  BoundaryBuffer buffer;
  PolyExpr offset;
  std::optional<SymbolicLayout> layout;

  // Composite / Segmented / Domain / ScanSlice (sources[0]).
  llvm::SmallVector<LayoutSourceRef> sources;

  // Segmented.
  int64_t dimension = 0;
  llvm::SmallVector<unsigned> segmentOperands;

  // Domain.
  llvm::SmallVector<DomainLoop> loops;
  llvm::SmallVector<llvm::SmallVector<unsigned>> operandLoops;
  llvm::SmallVector<llvm::SmallVector<unsigned>> resultLoops;
};

/// Owns and uniques the LayoutSource nodes built over the expression context
/// of one shape oracle, which also models the boundary buffers and decides
/// the order of seams. A node is identified by its kind, its fields, the pointers of its children
/// and the pointers of its normalized expressions. Transforms are memoized per
/// node and arguments. Both rely on a frozen expression context, whose
/// definitions and reduction basis, and with them every normal form, stay
/// fixed while the layout context is in use.
class LayoutContext {
public:
  explicit LayoutContext(const ShapeOracle &oracle)
      : oracle(oracle), exprs(oracle.getContext()) {
    assert(exprs.isFrozen() && "layout nodes need a frozen expression context");
  }
  LayoutContext(const LayoutContext &) = delete;
  LayoutContext &operator=(const LayoutContext &) = delete;

  const ShapeOracle &getShapeOracle() const { return oracle; }
  PolyExprContext &getExprContext() const { return exprs; }

  /// The number of distinct nodes built in this context.
  size_t getNumSources() const { return sources.size(); }

private:
  friend class LayoutSource;
  const ShapeOracle &oracle;
  PolyExprContext &exprs;
  llvm::SpecificBumpPtrAllocator<LayoutSource> allocator;
  llvm::FoldingSet<LayoutSource> sources;
  /// Transform results keyed by the node, the transform and its arguments.
  llvm::DenseMap<llvm::SmallVector<uint64_t, 8>, LayoutSourceRef> transforms;
  /// The seams of each node that computed them.
  llvm::DenseMap<const LayoutSource *,
                 std::optional<llvm::SmallVector<llvm::SmallVector<PolyExpr>>>>
      seams;
};

} // namespace mlir::nv_tensor_ir::normalization

namespace mlir::nv_tensor_ir {

/// The leaf of boundary buffer `buffer` in its own physical layout, whose
/// logical view is the buffer itself: getBufferLayout at offset zero. Emits
/// an error and fails when the layout of the buffer is unknown.
FailureOr<normalization::LayoutSourceRef>
getBufferLeaf(normalization::LayoutContext &layouts, BoundaryBuffer buffer);

} // namespace mlir::nv_tensor_ir

#endif // TENSOR_IR_ANALYSIS_LAYOUTSOURCE_H
