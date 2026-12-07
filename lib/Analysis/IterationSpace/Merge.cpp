// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/// The merge phase of the iteration space analysis.
///
/// Every result starts as its own group. Two results are merged when they can
/// share a loop nest:
/// - Anchors. A value that both results read is an anchor. Every value carries
///   its lineage: the dimensions as it sees them of every upstream value that
///   two or more results read.
///   Aligning two results unifies the anchor's dimensions as each result sees
///   them. Anchors that compute something are preferred, the largest first;
///   a value that is only a view of an input counts as that input, and
///   constants are not anchors. The preference matters when a result reduces
///   a value that another result reads: aligning at the reduction's result
///   unifies only the kept dimensions, so the reduced dimension stays apart
///   from the dimension the other result iterates, which can be distributed
///   while the reduction runs inside its scope and its result is written
///   once. Aligning at the argument below the reduction would identify the
///   two dimensions and make it block-local.
/// - Alignment is per dimension. Dimensions with indirect symbols or pivots are
///   skipped, constant offsets are ignored (two slices of one value at
///   different offsets share a loop), and a dimension whose unification would
///   need a new flatten is rolled back. Dimensions that both results decode
///   from flatten pivots align by merging the pivots.
/// - Nesting. A merge is kept only if afterwards the iteration space of one
///   result contains that of the other; otherwise the union would be a product
///   of unrelated loops. Results whose outputs have equal shapes may also
///   align their outputs to reach that.
/// - Outputs. Results that share no anchor (they read different inputs or
///   only constants) are merged when their outputs have equal shapes, by
///   aligning the output dimensions, if at least one loop is shared.
/// Results that cannot be merged stay separate groups.
///
/// In a group, a symbol that one result reduces and another iterates is
/// block-local, and a store that does not iterate a distributed symbol is
/// written once, where that symbol is 0.

#include "mlir/Dialect/Tensor/IR/Tensor.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"

#include "Internal.h"
#include <cmath>
#include <numeric>

using namespace mlir;
using namespace mlir::nv_tensor_ir;
using namespace mlir::nv_tensor_ir::iteration_space;

FailureOr<SmallVector<VariableId>>
iteration_space::getIteratedSymbols(IterSymbolTable &table, PolyExpr form) {
  form = table.normalize(form);
  // A form equal to the decoded form of a flatten pivot iterates the pivot.
  std::optional<VariableId> owner;
  bool single = true;
  for (VariableId id : form.getVariables()) {
    if (table.isParam(id)) {
      continue;
    }
    std::optional<VariableId> symbolOwner = table.get(id).owner;
    if (!symbolOwner || (owner && *owner != *symbolOwner)) {
      single = false;
      break;
    }
    owner = symbolOwner;
  }
  if (single && owner &&
      table.areEqual(
          form, table.normalize(table.get(*owner).as<FlattenInfo>().form))) {
    form = table.normalize(table.getSymbol(*owner));
  }
  FailureOr<Radix> radix = getRadix(table, form);
  if (failed(radix)) {
    return failure();
  }
  return llvm::to_vector(llvm::map_range(
      *radix, [](const RadixEntry &entry) { return entry.symbol; }));
}

namespace {

/// A value both results read, with its dimensions as each of them sees them.
struct Anchor {
  bool isInput = false;
  ArrayRef<PolyExpr> lhs;
  ArrayRef<PolyExpr> rhs;
  ArrayRef<PolyExpr> shape;
};

/// Merges the results of one graph into groups.
class Merger {
public:
  explicit Merger(AnalysisState &state)
      : state(state), table(state.table), parents(state.results.size()),
        argumentViews(state.argumentViews.begin(), state.argumentViews.end()) {
    std::iota(parents.begin(), parents.end(), 0);
  }

  LogicalResult run();

private:
  unsigned find(unsigned index);
  bool isConstantLike(Value value);
  /// Whether `value` only rearranges graph arguments.
  bool isView(Value value);
  /// The number of elements of `value`, with params evaluated as large
  /// values.
  double getSize(Value value);
  /// Unifies the dimensions of `lhs` and `rhs` that both iterate and returns
  /// the number of aligned dimensions. Rolls back each dimension that cannot
  /// be aligned without a flatten.
  unsigned align(ArrayRef<PolyExpr> lhs, ArrayRef<PolyExpr> rhs,
                 ArrayRef<PolyExpr> shape);
  /// The symbols that the stores of the group of `root` iterate.
  llvm::DenseSet<VariableId> getSpace(unsigned root);
  bool areNested(unsigned lhs, unsigned rhs);
  /// Aligns the output dimensions of `lhs` and `rhs` when their shapes are
  /// provably equal and returns whether the results are then nested, and,
  /// with `requireAligned`, share at least one loop. The caller rolls back on
  /// failure.
  bool alignOutputs(unsigned lhs, unsigned rhs, bool requireAligned);
  bool isIterable(PolyExpr form);
  /// The number of distinct symbols that result `index` iterates: in the
  /// domains of its stores and in its scopes.
  size_t countSymbols(unsigned index);
  /// Whether every result in the groups of `lhs` and `rhs` still iterates as
  /// many distinct symbols as before merging: alignment may identify symbols
  /// of different results, never two symbols of one result, which would
  /// restrict it to a diagonal.
  bool keepsSymbolsDistinct(unsigned lhs, unsigned rhs);
  void buildGroups();

  AnalysisState &state;
  IterSymbolTable &table;
  SmallVector<unsigned> parents;
  /// The values that stand for the graph arguments.
  llvm::DenseSet<Value> argumentViews;
  llvm::DenseMap<Value, bool> constantLike;
  llvm::DenseMap<Value, bool> views;
  /// The position of each operation in the graph body.
  llvm::DenseMap<Operation *, unsigned> positions;
  /// countSymbols of each result before merging.
  SmallVector<size_t> symbolCounts;
};

} // namespace

unsigned Merger::find(unsigned index) {
  while (parents[index] != index) {
    parents[index] = parents[parents[index]];
    index = parents[index];
  }
  return index;
}

bool Merger::isConstantLike(Value value) {
  if (argumentViews.contains(value)) {
    return false;
  }
  Operation *op = value.getDefiningOp();
  if (!op) {
    return false;
  }
  auto it = constantLike.find(value);
  if (it != constantLike.end()) {
    return it->second;
  }
  bool result = llvm::all_of(op->getOperands(), [&](Value operand) {
    return !isa<RankedTensorType>(operand.getType()) || isConstantLike(operand);
  });
  constantLike[value] = result;
  return result;
}

bool Merger::isView(Value value) {
  if (argumentViews.contains(value)) {
    return true;
  }
  Operation *op = value.getDefiningOp();
  if (!op) {
    return false;
  }
  auto it = views.find(value);
  if (it != views.end()) {
    return it->second;
  }
  bool result = isa<TransposeOp, tensor::CollapseShapeOp, tensor::ExpandShapeOp,
                    BroadcastOp, SliceOp>(op) &&
                llvm::all_of(op->getOperands(), [&](Value operand) {
                  return !isa<RankedTensorType>(operand.getType()) ||
                         isView(operand) || isConstantLike(operand);
                });
  views[value] = result;
  return result;
}

double Merger::getSize(Value value) {
  // The value a param stands for. The size only ranks anchors, so it needs to
  // keep a dynamic extent above the static extents of a model, and the powers
  // of params in order; it does not need to be accurate.
  constexpr double kAssumedDynamicExtent = 1 << 20;
  double size = 1;
  for (PolyExpr extent : state.values.at(value).shape) {
    double estimate = 0;
    for (PolyExpr::Term term : table.normalize(extent)) {
      double product = static_cast<double>(int64_t(term.coefficient));
      for (Power power : term.powers) {
        product *= std::pow(kAssumedDynamicExtent, power.exponent);
      }
      estimate += product;
    }
    size *= std::max(estimate, 1.0);
  }
  return size;
}

bool Merger::isIterable(PolyExpr form) {
  return llvm::all_of(form.getVariables(), [&](VariableId id) {
    if (table.isParam(id)) {
      return false;
    }
    SymbolKind kind = table.get(id).getKind();
    return kind == SymbolKind::Input || kind == SymbolKind::Free ||
           kind == SymbolKind::Refined;
  });
}

unsigned Merger::align(ArrayRef<PolyExpr> lhs, ArrayRef<PolyExpr> rhs,
                       ArrayRef<PolyExpr> shape) {
  unsigned aligned = 0;
  for (auto [lhsForm, rhsForm, extent] : llvm::zip_equal(lhs, rhs, shape)) {
    // Constant offsets, as of slices at different starts, do not prevent
    // sharing a loop.
    auto stripConstant = [&](PolyExpr form) {
      form = table.normalize(form);
      std::optional<llvm::DynamicAPInt> constant;
      for (PolyExpr::Term term : form) {
        if (term.powers.empty()) {
          constant = term.coefficient;
        }
      }
      return constant ? table.normalize(form.subtract(PolyExpr::getConstant(
                            table.getContext(), *constant)))
                      : form;
    };
    PolyExpr left = stripConstant(lhsForm);
    PolyExpr right = stripConstant(rhsForm);
    if (table.areEqual(extent, table.getConstant(1)) || left.isConstant() ||
        right.isConstant() || !isIterable(left) || !isIterable(right)) {
      continue;
    }
    // A form that iterates a part of `extent`, as of a slice, does not share
    // a loop with one that iterates all of it: unifying them would iterate a
    // result over the extent of the other.
    auto coversExtent = [&](PolyExpr form) {
      FailureOr<Radix> radix = getRadix(table, form);
      return failed(radix) ||
             table.areEqual(getRadixExtent(table, *radix), extent);
    };
    if (!coversExtent(left) || !coversExtent(right)) {
      continue;
    }
    if (left == right) {
      ++aligned;
      continue;
    }
    if (succeeded(unifyWithoutFlatten(table, left, right, extent))) {
      ++aligned;
    }
  }
  return aligned;
}

llvm::DenseSet<VariableId> Merger::getSpace(unsigned root) {
  llvm::DenseSet<VariableId> space;
  for (auto [index, stores] : llvm::enumerate(state.stores)) {
    if (find(index) != root) {
      continue;
    }
    for (const DraftStore &store : stores) {
      for (PolyExpr form : store.domain) {
        FailureOr<SmallVector<VariableId>> symbols =
            getIteratedSymbols(table, form);
        if (succeeded(symbols)) {
          space.insert(symbols->begin(), symbols->end());
        }
      }
    }
  }
  return space;
}

bool Merger::alignOutputs(unsigned lhs, unsigned rhs, bool requireAligned) {
  const DraftStore &lhsStore = state.stores[lhs].front();
  const DraftStore &rhsStore = state.stores[rhs].front();
  if (lhsStore.domainShape.size() != rhsStore.domainShape.size() ||
      !llvm::all_of(llvm::zip_equal(lhsStore.domainShape, rhsStore.domainShape),
                    [&](auto pair) {
                      return table.areEqual(std::get<0>(pair),
                                            std::get<1>(pair));
                    })) {
    return false;
  }
  unsigned aligned =
      align(lhsStore.domain, rhsStore.domain, lhsStore.domainShape);
  return (aligned > 0 || !requireAligned) && areNested(lhs, rhs);
}

size_t Merger::countSymbols(unsigned index) {
  llvm::DenseSet<VariableId> symbols;
  auto add = [&](PolyExpr form) {
    for (VariableId id : table.normalize(form).getVariables()) {
      if (!table.isParam(id)) {
        symbols.insert(id);
      }
    }
  };
  for (const DraftStore &store : state.stores[index]) {
    llvm::for_each(store.domain, add);
    for (const ScopeDim &scope : store.scopes) {
      add(scope.form);
    }
  }
  return symbols.size();
}

bool Merger::keepsSymbolsDistinct(unsigned lhs, unsigned rhs) {
  unsigned lhsRoot = find(lhs);
  unsigned rhsRoot = find(rhs);
  for (unsigned index = 0; index < symbolCounts.size(); ++index) {
    unsigned root = find(index);
    if ((root == lhsRoot || root == rhsRoot) &&
        countSymbols(index) != symbolCounts[index]) {
      return false;
    }
  }
  return true;
}

bool Merger::areNested(unsigned lhs, unsigned rhs) {
  llvm::DenseSet<VariableId> lhsSpace = getSpace(find(lhs));
  llvm::DenseSet<VariableId> rhsSpace = getSpace(find(rhs));
  auto contains = [](const llvm::DenseSet<VariableId> &outer,
                     const llvm::DenseSet<VariableId> &inner) {
    return llvm::all_of(inner,
                        [&](VariableId id) { return outer.contains(id); });
  };
  return contains(lhsSpace, rhsSpace) || contains(rhsSpace, lhsSpace);
}

LogicalResult Merger::run() {
  unsigned numResults = state.results.size();
  for (unsigned index = 0; index < numResults; ++index) {
    symbolCounts.push_back(countSymbols(index));
  }
  for (auto [position, op] :
       llvm::enumerate(state.boundary.body->without_terminator())) {
    positions[&op] = position;
  }
  // The values each result reads: anchors that compute something, and
  // inputs (arguments and views of them).
  SmallVector<llvm::SetVector<Value>> computed(numResults);
  SmallVector<llvm::SetVector<Value>> inputs(numResults);
  for (unsigned index = 0; index < numResults; ++index) {
    SmallVector<Value> worklist{state.resultViews[index]};
    llvm::DenseSet<Value> seen;
    while (!worklist.empty()) {
      Value value = worklist.pop_back_val();
      if (!isa<RankedTensorType>(value.getType()) ||
          !seen.insert(value).second || !state.values.count(value)) {
        continue;
      }
      if (!isConstantLike(value)) {
        (isView(value) ? inputs : computed)[index].insert(
            getCanonicalValue(value));
      }
      if (argumentViews.contains(value)) {
        continue;
      }
      if (Operation *op = value.getDefiningOp()) {
        llvm::append_range(worklist, op->getOperands());
      }
    }
  }
  // The dimensions of every upstream value as each result sees them.
  SmallVector<llvm::DenseMap<Value, ArrayRef<PolyExpr>>> lineages(numResults);
  for (unsigned index = 0; index < numResults; ++index) {
    const ValueInstance &instance = state.results[index];
    for (const auto &[value, dims] : instance.lineage) {
      lineages[index].try_emplace(getCanonicalValue(value), dims);
    }
    lineages[index].try_emplace(getCanonicalValue(state.resultViews[index]),
                                instance.dims);
  }
  auto getPosition = [&](Value value) -> int64_t {
    Operation *op = value.getDefiningOp();
    return op ? static_cast<int64_t>(positions.lookup(op)) : -1;
  };
  struct Edge {
    unsigned lhs;
    unsigned rhs;
    SmallVector<Anchor> anchors;
  };
  SmallVector<Edge> edges;
  for (unsigned lhs = 0; lhs < numResults; ++lhs) {
    for (unsigned rhs = lhs + 1; rhs < numResults; ++rhs) {
      Edge edge{lhs, rhs, {}};
      auto addAnchors = [&](const llvm::SetVector<Value> &lhsValues,
                            const llvm::SetVector<Value> &rhsValues,
                            bool isInput) {
        SmallVector<Value> shared;
        for (Value value : lhsValues) {
          if (rhsValues.contains(value) && lineages[lhs].count(value) &&
              lineages[rhs].count(value)) {
            shared.push_back(value);
          }
        }
        // The largest first, then the most downstream.
        llvm::stable_sort(shared, [&](Value a, Value b) {
          double sizeA = getSize(a), sizeB = getSize(b);
          if (sizeA != sizeB) {
            return sizeA > sizeB;
          }
          return getPosition(a) > getPosition(b);
        });
        for (Value value : shared) {
          edge.anchors.push_back({isInput, lineages[lhs][value],
                                  lineages[rhs][value],
                                  state.values.at(value).shape});
        }
      };
      addAnchors(computed[lhs], computed[rhs], /*isInput=*/false);
      addAnchors(inputs[lhs], inputs[rhs], /*isInput=*/true);
      if (!edge.anchors.empty()) {
        edges.push_back(std::move(edge));
      }
    }
  }
  // Shared computations first.
  llvm::stable_sort(edges, [](const Edge &a, const Edge &b) {
    return a.anchors.front().isInput < b.anchors.front().isInput;
  });
  for (const Edge &edge : edges) {
    if (find(edge.lhs) == find(edge.rhs)) {
      continue;
    }
    for (const Anchor &anchor : edge.anchors) {
      IterSymbolTable::Checkpoint checkpoint = table.checkpoint();
      bool merged = align(anchor.lhs, anchor.rhs, anchor.shape) > 0;
      if (merged && !areNested(edge.lhs, edge.rhs)) {
        // Results with equally shaped outputs may share their loops.
        merged = alignOutputs(edge.lhs, edge.rhs, /*requireAligned=*/false);
      }
      merged = merged && keepsSymbolsDistinct(edge.lhs, edge.rhs);
      if (merged) {
        parents[find(edge.lhs)] = find(edge.rhs);
        break;
      }
      table.rollback(checkpoint);
    }
  }
  // Results that read nothing in common share their loops when their outputs
  // have equal shapes. Results without a loop to share, such as full
  // reductions, stay separate.
  llvm::DenseSet<std::pair<unsigned, unsigned>> related;
  for (const Edge &edge : edges) {
    related.insert({edge.lhs, edge.rhs});
  }
  for (unsigned lhs = 0; lhs < numResults; ++lhs) {
    for (unsigned rhs = lhs + 1; rhs < numResults; ++rhs) {
      if (related.contains({lhs, rhs}) || find(lhs) == find(rhs)) {
        continue;
      }
      IterSymbolTable::Checkpoint checkpoint = table.checkpoint();
      if (alignOutputs(lhs, rhs, /*requireAligned=*/true) &&
          keepsSymbolsDistinct(lhs, rhs)) {
        parents[find(lhs)] = find(rhs);
      } else {
        table.rollback(checkpoint);
      }
    }
  }
  buildGroups();
  // A store is written once for the projected symbols it does not iterate:
  // where they are 0. If such a loop can be empty (for example the batch of a
  // gather with dynamic indices), the store would never run, so the
  // analysis rejects the graph instead of describing it.
  for (const DraftGroup &group : state.groups) {
    for (ArrayRef<VariableId> projected : group.writeOnce) {
      for (VariableId id : projected) {
        std::optional<int64_t> extent =
            table.normalize(table.get(id).extent).getConstantInt64();
        if (!extent || *extent < 1) {
          return state.boundary.op->emitOpError(
              "cannot be described by the iteration space analysis: a result "
              "is written over a loop that may be empty");
        }
      }
    }
  }
  return success();
}

void Merger::buildGroups() {
  unsigned numResults = state.results.size();
  llvm::DenseMap<unsigned, unsigned> groupOfRoot;
  for (unsigned index = 0; index < numResults; ++index) {
    unsigned root = find(index);
    auto [it, inserted] = groupOfRoot.try_emplace(root, state.groups.size());
    if (inserted) {
      state.groups.emplace_back();
    }
    DraftGroup &group = state.groups[it->second];
    group.results.push_back(index);
    for (const DraftStore &store : state.stores[index]) {
      group.stores.push_back(store);
      normalizeStore(table, group.stores.back());
    }
  }
  for (DraftGroup &group : state.groups) {
    computeSpace(table, group);
  }
}

void iteration_space::computeSpace(IterSymbolTable &table, DraftPiece &group) {
  group.space.clear();
  group.blockLocal.clear();
  group.writeOnce.clear();
  llvm::SetVector<VariableId> space;
  SmallVector<llvm::SetVector<VariableId>> owned(group.stores.size());
  for (auto [store, own] : llvm::zip_equal(group.stores, owned)) {
    for (PolyExpr form : store.domain) {
      FailureOr<SmallVector<VariableId>> symbols =
          getIteratedSymbols(table, form);
      if (succeeded(symbols)) {
        space.insert(symbols->begin(), symbols->end());
        own.insert(symbols->begin(), symbols->end());
      }
    }
    for (const ScopeDim &scope : store.scopes) {
      for (VariableId id : table.normalize(scope.form).getVariables()) {
        own.insert(id);
      }
    }
  }
  group.space.assign(space.begin(), space.end());
  // Block-local: the scatter symbols, and the symbols that one store
  // reduces while the group iterates them.
  for (const DraftStore &store : group.stores) {
    for (PolyExpr form : store.blockLocal) {
      for (VariableId id : table.normalize(form).getVariables()) {
        if (space.contains(id)) {
          group.blockLocal.insert(id);
        }
      }
    }
    for (const ScopeDim &scope : store.scopes) {
      for (VariableId id : table.normalize(scope.form).getVariables()) {
        if (space.contains(id)) {
          group.blockLocal.insert(id);
        }
      }
    }
  }
  for (const llvm::SetVector<VariableId> &own : owned) {
    SmallVector<VariableId> writeOnce;
    for (VariableId id : group.space) {
      if (!group.blockLocal.contains(id) && !own.contains(id)) {
        writeOnce.push_back(id);
      }
    }
    group.writeOnce.push_back(std::move(writeOnce));
  }
}

LogicalResult iteration_space::runMerge(AnalysisState &state) {
  return Merger(state).run();
}
