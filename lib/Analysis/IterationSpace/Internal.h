// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/// Internal structures of the iteration space analysis: the symbol table, the
/// helpers on mixed-radix forms, and the state passed between the phases.
///
/// Symbols. A symbol is an integer variable with an extent, ranging over
/// [0, extent). Variables below the table's first id belong to the shape
/// oracle and stand for runtime values (params); the table creates the others.
/// A symbol is either a root or eliminated: an eliminated symbol has a
/// definition, a polynomial over other symbols. Normalization substitutes
/// definitions until only roots and params remain. The definitions live in
/// the table, not in the PolyExprContext, so that a checkpoint can undo them.
///
/// Forms. The form of a dimension is a mixed-radix polynomial: a sum of
/// distinct root symbols in which the fastest symbol has coefficient 1 and
/// each next coefficient is the previous one times the extent of the faster
/// symbol. Coefficients may contain params. A form has no constant term and
/// never multiplies two non-param symbols.
///
/// Primitives. `refine` eliminates a symbol in favor of new refined symbols
/// (v := offset + sum(coef * child)). `flatten` creates a pivot for a form,
/// whose symbols become derived: their values are decoded from the pivot with
/// division and modulo. This is the only source of division.

#ifndef TENSOR_IR_LIB_ANALYSIS_ITERATIONSPACE_INTERNAL_H
#define TENSOR_IR_LIB_ANALYSIS_ITERATIONSPACE_INTERNAL_H

#include "tensor_ir/Analysis/IterationSpace.h"
#include "tensor_ir/Analysis/PolyExprs.h"
#include "tensor_ir/Analysis/ShapeOracle.h"
#include "tensor_ir/Dialect/TensorIR.h"

#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"

#include <cassert>
#include <cstdint>
#include <memory>
#include <optional>
#include <type_traits>
#include <variant>
#include <vector>

namespace mlir::nv_tensor_ir::iteration_space {

//===----------------------------------------------------------------------===//
// Symbols
//===----------------------------------------------------------------------===//

enum class SymbolKind : uint8_t {
  /// A dimension of a graph argument, in its boundary view.
  Input,
  /// A dimension created by an operation: broadcast, generators, concatenate.
  Free,
  /// A part of another symbol, created by `refine`.
  Refined,
  /// A pivot created by `flatten`.
  Flatten,
  /// A coordinate loaded from an index tensor.
  Indirect,
  /// A runtime value created by the analysis (the oracle's params have no
  /// table entry).
  Param,
  /// Two symbols merged by the coalesce phase: `outer * extent(inner) +
  /// inner`.
  Coalesced,
  /// A part of a symbol, or a copy of it, created by the partition phase.
  Cut,
};

// The data of each kind of symbol. `kind` is the SymbolKind it stands for.

/// Input: the boundary argument view and the dimension the symbol iterates.
struct InputInfo {
  static constexpr SymbolKind kind = SymbolKind::Input;
  Value value;
  int64_t dim = -1;
};

/// Free: the value and the dimension the operation created the symbol for.
struct FreeInfo {
  static constexpr SymbolKind kind = SymbolKind::Free;
  Value value;
  int64_t dim = -1;
};

/// Refined: the symbol that was split.
struct RefinedInfo {
  static constexpr SymbolKind kind = SymbolKind::Refined;
  VariableId parent = 0;
};

/// Flatten: the decoded form.
struct FlattenInfo {
  static constexpr SymbolKind kind = SymbolKind::Flatten;
  PolyExpr form;
};

/// What an index outside the valid range of an indirect symbol does.
enum class OutOfRange {
  /// The index is clamped to the valid range.
  Clamp,
  /// The accesses that use the symbol are guarded: gather zero_fill and
  /// scatter skip.
  Guard,
  /// The behavior is undefined.
  Unchecked,
};

/// Indirect: the operation, the index tensor and the coordinate at which it
/// is read, and what an index out of range does.
struct IndirectInfo {
  static constexpr SymbolKind kind = SymbolKind::Indirect;
  Operation *op = nullptr;
  Value indices;
  SmallVector<PolyExpr, 2> indexCoord;
  OutOfRange mode = OutOfRange::Clamp;
};

/// Param: the stride of dimension `dim` of boundary argument or result
/// `tensor`.
struct StrideParam {
  static constexpr SymbolKind kind = SymbolKind::Param;
  Value tensor;
  int64_t dim = -1;
};

/// Param: the start of `op` along `dim`, `value`, clamped to [0, high]. `start`
/// is the dynamic start, or null for a static one.
struct ClampedStartParam {
  static constexpr SymbolKind kind = SymbolKind::Param;
  Operation *op = nullptr;
  Value start;
  int64_t dim = -1;
  PolyExpr value;
  PolyExpr high;
};

/// Coalesced: the outer and the inner symbol.
struct CoalescedInfo {
  static constexpr SymbolKind kind = SymbolKind::Coalesced;
  VariableId outer = 0;
  VariableId inner = 0;
};

/// Cut: the symbol `original` restricted to [offset, offset + extent), in
/// one piece or one segment of a scope. The original is not eliminated: other
/// pieces use it or their own parts of it.
struct CutInfo {
  static constexpr SymbolKind kind = SymbolKind::Cut;
  VariableId original = 0;
  PolyExpr offset;
};

using SymbolInfo =
    std::variant<InputInfo, FreeInfo, RefinedInfo, FlattenInfo, IndirectInfo,
                 StrideParam, ClampedStartParam, CoalescedInfo, CutInfo>;

/// A symbol created by the table.
struct Symbol {
  /// Invalid for params.
  PolyExpr extent;
  /// Set when the symbol is eliminated.
  PolyExpr definition;
  /// Set when the symbol is derived: its value is decoded from this pivot.
  std::optional<VariableId> owner;
  /// The data of the symbol's kind.
  SymbolInfo info;

  SymbolKind getKind() const {
    return std::visit([](const auto &data) { return data.kind; }, info);
  }
  /// Whether the symbol's data is a `T`.
  template <typename T>
  bool is() const {
    return std::holds_alternative<T>(info);
  }
  /// The symbol's data, which must be a `T`.
  template <typename T>
  T &as() {
    assert(is<T>() && "unexpected kind of symbol");
    return *std::get_if<T>(&info);
  }
  template <typename T>
  const T &as() const {
    assert(is<T>() && "unexpected kind of symbol");
    return *std::get_if<T>(&info);
  }
};

/// A term of a refinement: `coefficient * child`, where the child is a new
/// symbol of extent `extent`.
struct RefineTerm {
  PolyExpr coefficient;
  PolyExpr extent;
};

/// The symbols of one analysis, with their definitions.
class IterSymbolTable {
public:
  /// Creates symbols starting at `firstId`; smaller ids are params.
  IterSymbolTable(PolyExprContext &context, VariableId firstId);

  PolyExprContext &getContext() const { return *context; }
  VariableId getFirstId() const { return firstId; }
  /// Number of created symbols.
  size_t size() const { return symbols.size(); }

  /// Creates a root symbol of the kind of `info` and returns its id.
  VariableId create(SymbolInfo info, PolyExpr extent);
  Symbol &get(VariableId id);
  const Symbol &get(VariableId id) const;

  /// Whether the table created `id`.
  bool isOwn(VariableId id) const;
  /// Whether `id` is a param: an oracle symbol, or a Param symbol.
  bool isParam(VariableId id) const;
  /// Whether `id` is a symbol that is neither a param, nor eliminated, nor
  /// derived.
  bool isRoot(VariableId id) const;

  PolyExpr getSymbol(VariableId id) const;
  PolyExpr getConstant(int64_t value) const;

  /// Eliminates `id` in favor of `definition`. Fails, leaving the table
  /// unchanged, if `id` is not an own unparameterized symbol without a
  /// definition, if the definition refers to `id` after normalization, or if
  /// `id` is derived and the definition uses symbols derived from another
  /// pivot. When `id` is derived, the symbols of the definition become derived
  /// from the same pivot.
  LogicalResult define(VariableId id, PolyExpr definition);

  /// Substitutes definitions until only roots, derived symbols and params
  /// remain, then reduces modulo the context.
  PolyExpr normalize(PolyExpr expression);
  /// Whether `lhs` and `rhs` are equal after normalization: true only when
  /// proven.
  bool areEqual(PolyExpr lhs, PolyExpr rhs);
  /// The exact quotient `dividend / divisor` after normalization, or an
  /// invalid handle when it is not exact or not polynomial.
  PolyExpr divide(PolyExpr dividend, PolyExpr divisor);

  /// Primitive refine: `id := offset + sum(coefficient * child)`. Creates one
  /// Refined child per term whose extent is not 1 and returns them in term
  /// order (std::nullopt for extent 1).
  FailureOr<SmallVector<std::optional<VariableId>>>
  refine(VariableId id, PolyExpr offset, ArrayRef<RefineTerm> terms);
  /// Primitive flatten: creates a pivot of extent `extent` for the normalized
  /// mixed-radix `form` and marks the symbols of the form as derived from it.
  FailureOr<VariableId> flatten(PolyExpr form, PolyExpr extent);
  /// Makes two root symbols equal. Eliminates the one of lower priority
  /// (free < refined, flatten < input < indirect; `rhs` on a tie, so `lhs` is
  /// kept) and returns the one that is kept.
  FailureOr<VariableId> alias(VariableId lhs, VariableId rhs);
  /// Makes two flatten pivots equal: unifies their values and defines each
  /// symbol derived from `rhs` as the symbol at the same position of `lhs`.
  /// Fails, leaving the table unchanged, if the decoded forms do not have
  /// equal extents position by position or the values cannot be unified
  /// without a flatten.
  LogicalResult mergePivots(VariableId lhs, VariableId rhs);

  /// Sets the definition of `id` without the checks of `define`. For a
  /// definition that is already known to be valid: `mergePivots` relates
  /// symbols derived from two pivots, and a copy of symbols repeats the
  /// definitions of the originals. `define` rejects both, because it requires
  /// the symbols of a derived symbol's definition to be derived from the same
  /// pivot. The caller guarantees the definition is acyclic.
  void setDefinition(VariableId id, PolyExpr definition);

  /// Number of flatten pivots created so far.
  unsigned getNumFlattens() const { return numFlattens; }

  /// A mark of the table's state, to undo the changes made after it. The table
  /// logs what it changes in existing symbols, so a checkpoint is cheap and a
  /// rollback costs what the changes did. Checkpoints nest: roll back to a
  /// checkpoint only while no older one has been rolled back.
  struct Checkpoint {
    size_t numSymbols = 0;
    size_t logSize = 0;
    unsigned numFlattens = 0;
  };
  Checkpoint checkpoint() const;
  void rollback(Checkpoint checkpoint);

private:
  PolyExpr normalizeSymbol(VariableId id);
  /// Logs the definition and owner of `id` before they change.
  void save(VariableId id);

  /// The definition and owner that a symbol had before a change.
  struct Undo {
    VariableId id;
    PolyExpr definition;
    std::optional<VariableId> owner;
  };

  PolyExprContext *context;
  VariableId firstId;
  std::vector<Symbol> symbols;
  unsigned numFlattens = 0;
  std::vector<Undo> undoLog;
  /// Normal forms of eliminated symbols; cleared by every definition.
  llvm::DenseMap<VariableId, PolyExpr> normalCache;
};

//===----------------------------------------------------------------------===//
// Forms
//===----------------------------------------------------------------------===//

/// A symbol of a mixed-radix form with its extent.
struct RadixEntry {
  VariableId symbol;
  PolyExpr extent;
};
using Radix = SmallVector<RadixEntry, 4>;

/// The symbols of a normalized mixed-radix form, slow to fast. Fails if `form`
/// is not mixed-radix. The zero form has no symbols.
FailureOr<Radix> getRadix(IterSymbolTable &table, PolyExpr form);
/// The product of the extents of `radix`.
PolyExpr getRadixExtent(IterSymbolTable &table, ArrayRef<RadixEntry> radix);
/// The mixed-radix form of `radix`.
PolyExpr getForm(IterSymbolTable &table, ArrayRef<RadixEntry> radix);
/// The coefficient of `id` in `expression` when the expression is linear in
/// `id` (the polynomial whose product with `id` gives the terms containing
/// it), std::nullopt otherwise.
std::optional<PolyExpr> getLinearCoefficient(PolyExpr expression,
                                             VariableId id);

/// Distributes `radix` over dimensions of extents `targets`, both slow to fast,
/// from the fastest symbol: a symbol whose extent divides what remains of a
/// target is taken whole, a symbol whose extent is a multiple of it is refined
/// into two. Returns the form of each target, or failure if the radix does not
/// align with the targets. Creates symbols only when `apply` is set; without
/// it, the returned forms are unspecified.
FailureOr<SmallVector<PolyExpr>> regroup(IterSymbolTable &table,
                                         ArrayRef<RadixEntry> radix,
                                         ArrayRef<PolyExpr> targets,
                                         bool apply);

/// Restricts the dimension of form `radix` to `count` elements from `start`
/// with step `stride`, refining its symbols from the fastest, and returns the
/// form of the result. Fails if the slice does not align with the radix.
/// Creates symbols only when `apply` is set.
FailureOr<PolyExpr> peel(IterSymbolTable &table, ArrayRef<RadixEntry> radix,
                         int64_t start, int64_t stride, int64_t count,
                         bool apply);

/// Makes the forms `lhs` and `rhs` of a dimension of extent `extent` equal and
/// returns the common form. Tries, in order: equal forms; merging the pivots
/// when each form is decoded from a different pivot; aliasing two single
/// symbols; binding a single symbol to the other form; aliasing equal radices
/// pairwise; splitting both radices to their common refinement; flattening
/// both forms and aliasing the pivots.
FailureOr<PolyExpr> unify(IterSymbolTable &table, PolyExpr lhs, PolyExpr rhs,
                          PolyExpr extent);

/// Like `unify`, but fails and leaves the table unchanged when the forms
/// cannot be made equal without creating a flatten.
FailureOr<PolyExpr> unifyWithoutFlatten(IterSymbolTable &table, PolyExpr lhs,
                                        PolyExpr rhs, PolyExpr extent);

/// Makes the form `form` of extent `extent` equal to `value`: defines its
/// single symbol, or flattens it and defines the pivot.
LogicalResult bindForm(IterSymbolTable &table, PolyExpr form, PolyExpr extent,
                       PolyExpr value);

//===----------------------------------------------------------------------===//
// Values
//===----------------------------------------------------------------------===//

/// The condition `low <= expr < high`.
struct Interval {
  PolyExpr expr;
  PolyExpr low;
  PolyExpr high;
};

/// A conjunction of intervals, or its negation when `negated` is set.
struct Guard {
  bool negated = false;
  SmallVector<Interval, 2> intervals;
};

/// A guard after the simplify phase: a conjunction of `term >= 0`, or its
/// negation when `negated` is set.
struct Condition {
  bool negated = false;
  SmallVector<PolyExpr, 4> terms;

  bool operator==(const Condition &other) const {
    return negated == other.negated &&
           ArrayRef<PolyExpr>(terms) == ArrayRef<PolyExpr>(other.terms);
  }
};

/// A load from a graph argument, or the value of an iota, before the result
/// is built.
struct DraftAccess {
  /// The graph argument, or the iota result.
  Value tensor;
  SmallVector<PolyExpr> coords;
  /// All must hold.
  SmallVector<Guard, 1> guards;
  /// After the simplify phase, the guards as conditions; all must hold. After
  /// the partition phase, only conditions on indirect symbols remain, which
  /// the mode of the access stands for.
  SmallVector<Condition, 1> conditions;
};

/// A reduced dimension: the symbols of `form` are iterated inside each point
/// of the reduction result.
struct ScopeDim {
  Operation *op = nullptr;
  int64_t dim = 0;
  PolyExpr form;
  /// The reductions that enclose this one, innermost first.
  SmallVector<Operation *, 1> enclosing;
  /// The forms of the dimensions of the op's result: the kept dimensions of a
  /// reduce or reduce_ud, or the batch dimensions, M and N of a matmul.
  SmallVector<PolyExpr, 2> result;
  /// Where the reduction's operand is read: the guards of a concatenate or an
  /// update_slice piece, and after the simplify phase the conditions.
  SmallVector<Guard, 1> guards = {};
  SmallVector<Condition, 1> conditions = {};
  /// Set by the partition phase. The dimensions of one use of a reduction
  /// share an instance; a segment of the use (a part of the reduced range) is
  /// a run of its dimensions with one segment id, and the coordinate of a
  /// dimension is `offset + form` there.
  int instance = -1;
  int segment = 0;
  PolyExpr offset = nullptr;
};

struct ScatterInstance;

/// The value that stands for `value` when results are compared: the first
/// result of its operation, since the results of an operation share their
/// operands.
inline Value getCanonicalValue(Value value) {
  if (Operation *op = value.getDefiningOp()) {
    return op->getResult(0);
  }
  return value;
}

/// The forms and accesses of one use of a value.
struct ValueInstance {
  /// The form of each dimension.
  SmallVector<PolyExpr> dims;
  /// The extent of each dimension, over params.
  SmallVector<PolyExpr> shape;
  SmallVector<DraftAccess> accesses;
  SmallVector<ScopeDim> scopes;
  /// The dimensions as this value sees them of every upstream value that two
  /// or more results read, renamed along with every per-use copy. The merge
  /// phase aligns results through it, and only through such values.
  llvm::MapVector<Value, SmallVector<PolyExpr>> lineage;
  /// Set for a scatter result and the views of it: `dims` and `accesses` are
  /// those of the copy of `dest`, and the scatter writes the windows.
  std::shared_ptr<ScatterInstance> scatter;
};

/// The window writes of a scatter into one of its destinations.
struct ScatterInstance {
  ScatterOp op;
  /// The index of the destination, and of the result.
  unsigned operand = 0;
  /// The updates domain: its forms are those of the updates of the
  /// destination, its accesses read them and `indices`, and the other updates
  /// too for a custom combiner.
  ValueInstance windows;
  /// Where each window element is stored, in the current view of the result.
  SmallVector<PolyExpr> storeCoords;
  SmallVector<Guard, 1> storeGuards;
  /// Forms whose symbols must stay within one block.
  SmallVector<PolyExpr> blockLocal;
};

/// Makes the forms of two scope dimensions that compute the same element
/// equal, without a new flatten. Returns whether they are equal afterwards.
bool unifyScopeForms(IterSymbolTable &table, PolyExpr first, PolyExpr second);
/// Removes the accesses and the scopes of `instance` that repeat another one
/// under the table's definitions. The copies of a reduction read under the same
/// guards that compute the same element share their scope symbols first. A
/// value read along several paths then carries each access once, not once per
/// path.
void deduplicate(IterSymbolTable &table, ValueInstance &instance);

/// The accesses that compute an index value (to_index), which must not depend
/// on the iteration space.
struct IndexSource {
  Operation *op = nullptr;
  SmallVector<DraftAccess> accesses;
  SmallVector<ScopeDim> scopes;
};

/// A store of one result, before results are merged into groups.
struct DraftStore {
  unsigned resultIndex = 0;
  StoreKind kind = StoreKind::Write;
  bool mayConflict = false;
  /// Scatter stores only: the scatter and the index of its destination.
  Operation *scatter = nullptr;
  unsigned scatterOperand = 0;
  /// Where the element is stored, in the boundary view of the result.
  SmallVector<PolyExpr> coords;
  SmallVector<Guard, 1> guards;
  /// After the simplify phase, the guards as conditions.
  SmallVector<Condition, 1> conditions;
  /// The forms whose symbols the store iterates, with their extents.
  SmallVector<PolyExpr> domain;
  SmallVector<PolyExpr> domainShape;
  SmallVector<DraftAccess> loads;
  SmallVector<ScopeDim> scopes;
  /// Forms whose symbols must stay within one block.
  SmallVector<PolyExpr> blockLocal;
};

//===----------------------------------------------------------------------===//
// Polynomial traversal
//===----------------------------------------------------------------------===//

/// The functions below call `fn` on every polynomial of a structure, by
/// reference when the structure is not const, so one traversal serves both the
/// phases that rewrite polynomials and those that only read them. Adding a
/// polynomial to a structure means adding it here, once.

/// The polynomials of a sequence.
template <typename Polys, typename Fn>
void forEachPoly(Polys &polys, Fn &&fn) {
  for (auto &poly : polys) {
    fn(poly);
  }
}

/// The polynomials of the data of `symbol`: the decoded form of a flatten
/// pivot, the index coordinate of an indirect symbol, the bounds of a clamped
/// start. Not its extent and definition.
template <typename SymbolT, typename Fn>
void forEachSymbolPoly(SymbolT &symbol, Fn &&fn) {
  std::visit(
      [&](auto &data) {
        using Data = std::decay_t<decltype(data)>;
        if constexpr (std::is_same_v<Data, FlattenInfo>) {
          fn(data.form);
        } else if constexpr (std::is_same_v<Data, IndirectInfo>) {
          forEachPoly(data.indexCoord, fn);
        } else if constexpr (std::is_same_v<Data, ClampedStartParam>) {
          fn(data.value);
          fn(data.high);
        }
      },
      symbol.info);
}

/// The bounds and expressions of the intervals of `guards`.
template <typename Guards, typename Fn>
void forEachGuardPoly(Guards &guards, Fn &&fn) {
  for (auto &guard : guards) {
    for (auto &interval : guard.intervals) {
      fn(interval.expr);
      fn(interval.low);
      fn(interval.high);
    }
  }
}

/// The terms of `conditions`.
template <typename Conditions, typename Fn>
void forEachConditionPoly(Conditions &conditions, Fn &&fn) {
  for (auto &condition : conditions) {
    forEachPoly(condition.terms, fn);
  }
}

/// The coordinates, guards and conditions of a DraftAccess.
template <typename Access, typename Fn>
void forEachAccessPoly(Access &access, Fn &&fn) {
  forEachPoly(access.coords, fn);
  forEachGuardPoly(access.guards, fn);
  forEachConditionPoly(access.conditions, fn);
}

/// The form, guards and conditions of a ScopeDim, and its result forms when
/// `withResult` is set.
template <typename Scope, typename Fn>
void forEachScopePoly(Scope &scope, Fn &&fn, bool withResult = true) {
  fn(scope.form);
  forEachGuardPoly(scope.guards, fn);
  forEachConditionPoly(scope.conditions, fn);
  if (withResult) {
    forEachPoly(scope.result, fn);
  }
}

/// Everything a DraftStore reads: its coordinates, guards, conditions, domain,
/// block-local forms, loads and scopes. The result forms of the scopes only
/// when `withScopeResults` is set.
template <typename Store, typename Fn>
void forEachStorePoly(Store &store, Fn &&fn, bool withScopeResults = true) {
  forEachPoly(store.coords, fn);
  forEachGuardPoly(store.guards, fn);
  forEachConditionPoly(store.conditions, fn);
  forEachPoly(store.domain, fn);
  forEachPoly(store.blockLocal, fn);
  for (auto &load : store.loads) {
    forEachAccessPoly(load, fn);
  }
  for (auto &scope : store.scopes) {
    forEachScopePoly(scope, fn, withScopeResults);
  }
}

/// Everything a ValueInstance holds except its shape, including the windows of
/// a scatter.
template <typename Instance, typename Fn>
void forEachInstancePoly(Instance &instance, Fn &&fn) {
  forEachPoly(instance.dims, fn);
  for (auto &access : instance.accesses) {
    forEachAccessPoly(access, fn);
  }
  for (auto &scope : instance.scopes) {
    forEachScopePoly(scope, fn);
  }
  for (auto &entry : instance.lineage) {
    forEachPoly(entry.second, fn);
  }
  if (instance.scatter) {
    // `instance.scatter` is a pointer: dereferencing it drops the constness of
    // `instance`, so restore it.
    using Scatter = std::remove_reference_t<decltype(*instance.scatter)>;
    std::conditional_t<std::is_const_v<Instance>, const Scatter, Scatter>
        &scatter = *instance.scatter;
    forEachInstancePoly(scatter.windows, fn);
    forEachPoly(scatter.storeCoords, fn);
    forEachGuardPoly(scatter.storeGuards, fn);
    forEachPoly(scatter.blockLocal, fn);
  }
}

/// A loop nest: stores with the symbols they iterate.
struct DraftPiece {
  /// In result order.
  SmallVector<DraftStore, 0> stores;
  /// The symbols the stores iterate, in order of first appearance.
  SmallVector<VariableId> space;
  /// Space symbols that must not be split across blocks.
  llvm::SmallDenseSet<VariableId, 4> blockLocal;
  /// For each store, the distributed space symbols that it does not iterate:
  /// it is written once, where they are 0.
  SmallVector<SmallVector<VariableId>, 0> writeOnce;

  /// After the partition phase: the piece's copies of the flatten and
  /// indirect symbols it depends on, in evaluation order, with the symbols of
  /// the piece (and the merged symbols after the coalesce phase).
  struct Flatten {
    VariableId pivot;
    PolyExpr value;
    PolyExpr form;
  };
  struct Indirect {
    VariableId symbol;
    SmallVector<PolyExpr> coord;
  };
  SmallVector<Flatten> flattens;
  SmallVector<Indirect> indirects;
};

/// Results that share one loop nest, before the result is built. Until the
/// partition phase, the group is one piece whose accesses may be guarded;
/// then `pieces` holds its pieces, whose accesses are unconditional.
struct DraftGroup : DraftPiece {
  /// The indices of the results in the group.
  SmallVector<unsigned> results;
  SmallVector<DraftPiece, 0> pieces;
};

/// A run of the scope dimensions of a store, [begin, end): one segment of one
/// use of a reduction, and the run of the reduction that encloses it, or -1.
/// The dimensions of a use are consecutive and increasing; a nested use comes
/// before the one that encloses it.
struct ScopeRun {
  unsigned begin = 0;
  unsigned end = 0;
  int parent = -1;
};
SmallVector<ScopeRun> getScopeRuns(ArrayRef<ScopeDim> scopes);

/// What is known about the sign of a polynomial.
enum class Sign { NonNegative, Negative, Unknown };
/// The sign of `term` over the values of its variables: symbols and params
/// are non-negative, except an indirect symbol whose accesses are guarded.
Sign getSign(IterSymbolTable &table, PolyExpr term);

/// Computes the space, block-local symbols and write-once symbols of `group`
/// from its stores.
void computeSpace(IterSymbolTable &table, DraftPiece &piece);

/// The flatten pivots and indirect symbols that polynomials depend on,
/// directly or through other derived and indirect symbols.
struct Dependencies {
  SmallVector<VariableId> flattens;
  SmallVector<VariableId> indirects;
};
Dependencies getDependencies(IterSymbolTable &table, ArrayRef<PolyExpr> polys);
/// The symbols whose values are known once `known` are: `known`, the symbols
/// derived from a flatten pivot whose value is known, and the indirect
/// symbols whose index coordinates are known. Params are always known.
llvm::DenseSet<VariableId> getDetermined(IterSymbolTable &table,
                                         ArrayRef<VariableId> known,
                                         const Dependencies &dependencies);
/// The symbols of a store's domain, slow to fast, or failure if a domain form
/// is not mixed-radix.
FailureOr<SmallVector<VariableId>> getDomainSymbols(IterSymbolTable &table,
                                                    const DraftStore &store);
/// Normalizes every polynomial of `store`.
void normalizeStore(IterSymbolTable &table, DraftStore &store);
/// The symbols that iterate a domain form: its radix, or the radix of the
/// value of the flatten pivot whose form it is.
FailureOr<SmallVector<VariableId>> getIteratedSymbols(IterSymbolTable &table,
                                                      PolyExpr form);

//===----------------------------------------------------------------------===//
// Analysis state
//===----------------------------------------------------------------------===//

/// The phases of the analysis, in execution order.
enum class Phase {
  /// Reads arguments and results in the merged shapes prepared by
  /// tir-merge-contiguous-dims.
  Boundary,
  /// Computes the forms and accesses of every value, in topological order.
  Propagate,
  /// Builds the stores of each result and checks that every access is
  /// determined by them.
  Finalize,
  /// Merges results that can share a loop nest into groups.
  Merge,
  /// Eliminates flattens where possible and turns guards into conditions.
  Simplify,
  /// Cuts the space of each group into pieces, and the reduced range of a
  /// scope into segments, in which every access is unconditional.
  Partition,
  /// Merges space symbols that every access uses as one contiguous run.
  Coalesce,
};

/// Parses a phase name ("boundary", ...).
std::optional<Phase> parsePhase(StringRef name);

/// The state that the phases of one analysis build up.
struct AnalysisState {
  AnalysisState(const Boundary &boundary, const ShapeOracle &oracle);

  /// The index of `value` among the boundary arguments, if it is one.
  std::optional<unsigned> getArgumentIndex(Value value) const;
  /// The name of the analyzed operation, for printing.
  StringRef getName() const;

  Boundary boundary;
  const ShapeOracle &oracle;
  IterSymbolTable table;
  llvm::DenseMap<Value, unsigned> argumentIndex;

  // Boundary.
  /// For each argument, the value that stands for it: the result of its only
  /// user when that is a tensor.collapse_shape, else the argument.
  SmallVector<Value> argumentViews;
  /// For each result, the value that is analyzed: the operand of the
  /// tensor.expand_shape that produces the result when the result is its only
  /// use, else the result.
  SmallVector<Value> resultViews;
  /// The strides in elements of each argument view and result view.
  SmallVector<SmallVector<PolyExpr>> argumentStrides;
  SmallVector<SmallVector<PolyExpr>> resultStrides;
  /// The operations the analysis skips: the bridges of the boundary, and the
  /// tensor.collapse_shape and tensor.expand_shape that the views skip.
  llvm::SmallPtrSet<Operation *, 8> boundaryOps;

  // Propagate.
  /// The instance of each value as its operation produced it.
  llvm::DenseMap<Value, ValueInstance> values;
  /// The instance of each result view.
  SmallVector<ValueInstance, 0> results;
  /// The accesses behind every to_index.
  SmallVector<IndexSource, 0> indexSources;

  // Finalize.
  /// The stores of each result: one, or the copy and the window writes of a
  /// scatter.
  SmallVector<SmallVector<DraftStore, 1>, 0> stores;

  // Merge.
  SmallVector<DraftGroup, 0> groups;
};

/// Phase entry points. Each runs on the state left by the previous phases and
/// emits a diagnostic on failure.
LogicalResult runBoundary(AnalysisState &state);
LogicalResult runPropagate(AnalysisState &state);
LogicalResult runFinalize(AnalysisState &state);
LogicalResult runMerge(AnalysisState &state);
LogicalResult runSimplify(AnalysisState &state);
LogicalResult runPartition(AnalysisState &state);
LogicalResult runCoalesce(AnalysisState &state);

/// Runs the phases up to and including `last`.
LogicalResult runPhases(AnalysisState &state, Phase last);
/// Prints the state after phase `phase`.
void printPhase(AnalysisState &state, Phase phase, raw_ostream &os);

} // namespace mlir::nv_tensor_ir::iteration_space

#endif // TENSOR_IR_LIB_ANALYSIS_ITERATIONSPACE_INTERNAL_H
