// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/// Iteration space analysis of TensorIR graphs.
///
/// For a fused graph, the analysis computes one or more iteration groups. A
/// group is a set of results computed together, split into pieces: each
/// piece is one loop nest. Its iteration space is an unordered set of symbols
/// with extents, and it describes every load from a boundary argument and every
/// store to a boundary result as a polynomial over those symbols. Accesses are
/// unconditional: where a concatenate or an update_slice selects different
/// sources along a dimension, the space is cut into pieces (or a reduction
/// into segments) in which each access executes everywhere. Lowering emits
/// one loop nest per piece: it chooses the loop order from the access
/// strides, distributes the space symbols that are not block-local across
/// blocks, and evaluates each access at each point.
///
/// Every coordinate is a polynomial over the space symbols of its piece, the
/// symbols of reduce scopes, indirect symbols (coordinates loaded from index
/// tensors), and params (runtime values fixed for the whole kernel: dynamic
/// extents and strides, index values, clamped starts). A coordinate never
/// contains a division: when a dimension could only be decoded with one, for
/// example a reshaped dimension that does not align with its neighbours, the
/// analysis fails instead.

#ifndef TENSOR_IR_ANALYSIS_ITERATIONSPACE_H
#define TENSOR_IR_ANALYSIS_ITERATIONSPACE_H

#include "tensor_ir/Analysis/PolyExprs.h"
#include "tensor_ir/Dialect/TensorIRAttrs.h"

#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdint>
#include <memory>
#include <optional>

namespace mlir::nv_tensor_ir {
class GraphOp;
class ShapeOracle;
} // namespace mlir::nv_tensor_ir

namespace mlir::nv_tensor_ir::iteration_space {

/// A symbol of an iteration space, of a piece or of a reduce scope, with its
/// extent.
struct SpaceSymbol {
  VariableId symbol = 0;
  PolyExpr extent;
};

/// A part of the range that a scope iterates, in which every load of the
/// scope is unconditional. A scope over a concatenated dimension has one
/// segment per source; the partial results of the segments combine with the
/// scope's reduction.
struct ScopeSegment {
  SmallVector<SpaceSymbol> symbols;
  /// The coordinates, over `symbols`, of the dimensions that the scope
  /// iterates: the reduced dimensions of a reduce or reduce_ud, or the
  /// contracted dimension of a matmul (the last dimension of its left
  /// operand). One per dimension, in increasing order of the dimension.
  SmallVector<PolyExpr, 1> dims;
};

/// Symbols iterated completely inside each point of the enclosing space, by a
/// reduce, reduce_ud or matmul. Scopes form a tree through `parentScope`.
struct ReduceScope {
  Operation *op = nullptr;
  /// At least one; segments iterate disjoint symbols.
  SmallVector<ScopeSegment, 1> segments;
  /// The enclosing scope and the segment of it that this scope is nested in,
  /// or -1.
  int parentScope = -1;
  int parentSegment = -1;
  /// The coordinates of the element of the op's result that the scope
  /// computes, over the symbols of the space and of the enclosing scopes: the
  /// kept dimensions of a reduce or reduce_ud, or the batch dimensions, M and N
  /// of a matmul. For a reduce or reduce_ud only the symbols they depend on
  /// are meaningful, as the coalesce phase may merge symbols across them.
  SmallVector<PolyExpr> resultCoords;
};

/// A coordinate loaded from data: the index of a gather or a window start of a
/// scatter.
struct IndirectSymbol {
  VariableId symbol = 0;
  /// The index tensor ...
  Value indices;
  /// ... and the coordinate at which it is read, over the piece's symbols.
  SmallVector<PolyExpr> coord;
  /// The valid range is [0, extent).
  PolyExpr extent;
  /// Whether the loaded index is clamped to the valid range. Otherwise the
  /// accesses that use the symbol say what an index out of range does.
  bool clamped = false;
};

/// A load from a boundary argument, or the value of an iota, at a point of
/// the space, the scope and the segment.
struct Access {
  /// The boundary argument, or the iota result.
  Value tensor;
  /// The index of `tensor` among the boundary arguments, or -1 for an iota.
  int argument = -1;
  /// One coordinate per dimension of the boundary view of `tensor`.
  SmallVector<PolyExpr> coords;
  /// Index into `Piece::scopes` of the innermost scope whose symbols the
  /// access depends on, and the segment of that scope: the access is
  /// evaluated once per point of that segment, or once per point of the space
  /// when -1.
  int scope = -1;
  int segment = -1;
  /// Set when the coordinates use indirect symbols (a gather): what the access
  /// reads when an index is out of range, combined over the gathers of those
  /// symbols. ZeroFill when one of them fills with zero, else Clamp when one
  /// clamps (IndirectSymbol::clamped says which), else Unchecked.
  std::optional<GatherMode> indirectMode;
};

/// How a store combines with the value already in memory.
enum class StoreKind {
  /// The element is written.
  Write,
  /// A scatter window is combined with the element, with the combiner of the
  /// scatter.
  Scatter,
};

/// A store to a boundary result.
struct Store {
  unsigned resultIndex = 0;
  /// One coordinate per dimension of the boundary view of the result.
  SmallVector<PolyExpr> coords;
  /// Distributed space symbols that the store does not iterate: the store is
  /// written once for all their values, for instance where they are 0.
  SmallVector<VariableId> projected;
  StoreKind kind = StoreKind::Write;
  /// Scatter stores only: windows may overlap (the op is not `unique`).
  bool mayConflict = false;
  /// Scatter stores only: the scatter, whose combiner combines the window with
  /// the element and whose mode says what a window whose start is out of range
  /// does, and the index of the destination the store writes. A custom
  /// combiner reads the windows of every destination of the scatter at once.
  Operation *scatter = nullptr;
  unsigned scatterOperand = 0;
};

/// One loop nest: an iteration space with the loads and stores evaluated at
/// each of its points.
struct Piece {
  /// The consumer chooses the loop order. The order here is deterministic:
  /// the order in which the stores first iterate the symbols, each store its
  /// output dimensions from the slowest, the stores in result order.
  SmallVector<SpaceSymbol> space;
  /// Space symbols that must not be split across blocks.
  llvm::SmallDenseSet<VariableId, 4> blockLocal;
  SmallVector<ReduceScope> scopes;
  /// In evaluation order: an indirect symbol may depend on earlier ones.
  SmallVector<IndirectSymbol> indirect;
  SmallVector<Access> loads;
  /// Stores to the same result execute in this order, with a block barrier
  /// between them.
  SmallVector<Store> stores;
};

/// Results that share a loop nest. Its pieces write disjoint parts of the
/// results and execute independently.
struct IterationGroup {
  /// The indices of the results.
  SmallVector<unsigned> results;
  SmallVector<Piece, 0> pieces;
};

/// What a param stands for.
enum class ParamKind {
  /// An extent or index value modeled by the shape oracle.
  Oracle,
  /// The stride of dimension `dim` of boundary argument or result `value`.
  Stride,
  /// A start clamped to [0, clampHigh]: `clampedValue` clamped.
  ClampedStart,
};

/// A runtime value fixed for the whole kernel.
struct Param {
  VariableId symbol = 0;
  ParamKind kind = ParamKind::Oracle;
  /// Oracle: the value, Stride: the argument or result, ClampedStart: the
  /// dynamic start, or null for a static one.
  Value value;
  /// Stride, ClampedStart: the dimension; Oracle: the dimension of `value`
  /// whose extent the param is, if any.
  std::optional<int64_t> dim;
  /// ClampedStart: the operation whose start along `dim` is clamped.
  Operation *op = nullptr;
  PolyExpr clampedValue;
  PolyExpr clampHigh;
};

/// The memory boundary of an analyzed computation: the values it reads and
/// the tensors it writes to memory.
struct Boundary {
  /// The operation that diagnostics refer to.
  Operation *op = nullptr;
  /// The block of the computation, apart from `bridges`.
  Block *body = nullptr;
  /// The values the computation reads: ranked tensors loaded from memory, or
  /// index values.
  SmallVector<Value> arguments;
  /// The tensors the computation writes to memory. A value may appear more
  /// than once.
  SmallVector<Value> results;
  /// The strides in elements of the memory of each argument and result, with
  /// ShapedType::kDynamic for a runtime stride; empty for row-major (and for
  /// index arguments).
  SmallVector<SmallVector<int64_t>> argumentStrides;
  SmallVector<SmallVector<int64_t>> resultStrides;
  /// Operations of `body` that connect the computation to memory and are not
  /// analyzed.
  llvm::SmallPtrSet<Operation *, 8> bridges;

  /// The boundary of a graph: its block arguments and results, with the
  /// strides of their mem_layout.
  static Boundary get(GraphOp graph);
};

struct AnalysisState;

/// The iteration space analysis of one computation, usually a graph. Boundary
/// arguments and results are seen through the tensor.collapse_shape and
/// tensor.expand_shape that tir-merge-contiguous-dims creates; coordinates are
/// in these views.
///
/// The result refers to the operations and values of the computation and is
/// valid only while they are not modified and the shape oracle is alive.
class IterationSpaceAnalysis {
public:
  /// Analyzes the computation inside `boundary`, whose extents and index
  /// values `oracle` models. Emits a diagnostic and fails if the computation
  /// cannot be described.
  static FailureOr<IterationSpaceAnalysis> run(const Boundary &boundary,
                                               const ShapeOracle &oracle);
  /// Analyzes `graph` within Boundary::get(graph).
  static FailureOr<IterationSpaceAnalysis> run(GraphOp graph,
                                               const ShapeOracle &oracle);

  IterationSpaceAnalysis(IterationSpaceAnalysis &&);
  IterationSpaceAnalysis &operator=(IterationSpaceAnalysis &&);
  ~IterationSpaceAnalysis();

  ArrayRef<IterationGroup> getGroups() const { return groups; }
  /// The params of every group.
  ArrayRef<Param> getParams() const { return params; }

  /// The linear address that `load` reads, in elements from the start of
  /// the argument: the sum of its coordinates times the memory strides of the
  /// argument seen through its boundary view. A polynomial over the symbols
  /// used by the access coordinates, which are not only those of the load's
  /// piece: they include the symbols of reduction scopes and indirect symbols
  /// (a gather address). Dynamic strides are params; lowering needs their
  /// bindings to evaluate the address. Null for an iota.
  ///
  /// Although const, this normalizes in the analysis's symbol table, which
  /// caches, so it and `print` must not be called concurrently on one
  /// analysis.
  PolyExpr getAddress(const Access &load) const;
  /// The same for the address that `store` writes.
  PolyExpr getAddress(const Store &store) const;

  /// Prints the groups and params; symbols are `s<n>`.
  void print(raw_ostream &os) const;

private:
  IterationSpaceAnalysis();

  std::unique_ptr<AnalysisState> state;
  SmallVector<IterationGroup, 0> groups;
  SmallVector<Param> params;
};

} // namespace mlir::nv_tensor_ir::iteration_space

#endif // TENSOR_IR_ANALYSIS_ITERATIONSPACE_H
