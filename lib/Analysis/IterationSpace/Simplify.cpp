// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/// The simplify phase of the iteration space analysis.
///
/// - Flatten elimination: when the symbols derived from a flatten pivot only
///   appear in a group as the whole flatten form, every use is rewritten in
///   terms of the pivot's value, and the division disappears. A domain form
///   must stay mixed-radix; the space is recomputed afterwards.
/// - Conditions: every guard becomes a conjunction of `t >= 0` terms, or the
///   negation of one. A term that holds for all non-negative symbol values is
///   dropped; a term that never holds makes its condition false, and a load
///   under a false condition is removed.
/// - Duplicate loads of a store are removed, and so is a store whose guard
///   never holds. So are the uses of a reduction that repeat another one.

#include "llvm/ADT/STLExtras.h"

#include "Internal.h"

using namespace mlir;
using namespace mlir::nv_tensor_ir;
using namespace mlir::nv_tensor_ir::iteration_space;

/// Applies `function` to every polynomial of `group` that a store or load
/// reads.
static void mapGroup(DraftGroup &group,
                     llvm::function_ref<PolyExpr(PolyExpr)> function) {
  for (DraftStore &store : group.stores) {
    forEachStorePoly(store, [&](PolyExpr &poly) { poly = function(poly); });
  }
}

/// Collects every polynomial of `group` that a store or load reads.
static SmallVector<PolyExpr> getPolys(DraftGroup &group) {
  SmallVector<PolyExpr> polys;
  for (const DraftStore &store : group.stores) {
    forEachStorePoly(store, [&](PolyExpr poly) { polys.push_back(poly); });
  }
  return polys;
}

/// Rewrites every use of the symbols derived from `pivot` in terms of the
/// pivot's value. Fails, leaving `group` unchanged, if a use is not a multiple
/// of the flatten form, a domain would stop being mixed-radix, or no use of
/// the derived symbols is rewritten (no progress).
static LogicalResult eliminateFlatten(IterSymbolTable &table, DraftGroup &group,
                                      VariableId pivot) {
  PolyExpr form = table.normalize(table.get(pivot).as<FlattenInfo>().form);
  PolyExpr value = table.normalize(table.getSymbol(pivot));
  FailureOr<Radix> radix = getRadix(table, form);
  if (failed(radix) || radix->empty()) {
    return failure();
  }
  llvm::DenseSet<VariableId> derived;
  for (const RadixEntry &entry : *radix) {
    derived.insert(entry.symbol);
  }
  VariableId fastest = radix->back().symbol;
  auto usesDerived = [&](PolyExpr poly) {
    return llvm::any_of(poly.getVariables(),
                        [&](VariableId id) { return derived.contains(id); });
  };
  bool used = false;
  // A use is `coefficient * form + rest`, with no derived symbol in `rest`.
  auto rewrite = [&](PolyExpr poly) -> PolyExpr {
    poly = table.normalize(poly);
    if (!usesDerived(poly)) {
      return poly;
    }
    used = true;
    std::optional<PolyExpr> coefficient = getLinearCoefficient(poly, fastest);
    if (!coefficient) {
      return nullptr;
    }
    PolyExpr rest = table.normalize(poly.subtract(coefficient->multiply(form)));
    if (usesDerived(rest)) {
      return nullptr;
    }
    return table.normalize(rest.add(coefficient->multiply(value)));
  };
  for (PolyExpr poly : getPolys(group)) {
    if (!rewrite(poly)) {
      return failure();
    }
  }
  for (const DraftStore &store : group.stores) {
    for (PolyExpr domain : store.domain) {
      if (failed(getRadix(table, rewrite(domain)))) {
        return failure();
      }
    }
  }
  // A pivot reached only through other symbols' definitions changes nothing
  // here; report it as not eliminated so the caller's loop can terminate.
  if (!used) {
    return failure();
  }
  mapGroup(group, rewrite);
  return success();
}

Sign iteration_space::getSign(IterSymbolTable &table, PolyExpr term) {
  term = table.normalize(term);
  // Symbols are non-negative, except an index that may be out of range and is
  // guarded. So are params: an extent or a stride, a clamped start, and an
  // index value used as a start, which operations require to be in range
  // (an out-of-range start is undefined behavior).
  bool nonNegativeVariables =
      llvm::all_of(term.getVariables(), [&](VariableId id) {
        if (table.isParam(id)) {
          return true;
        }
        const auto *indirect = std::get_if<IndirectInfo>(&table.get(id).info);
        return !indirect || indirect->mode != OutOfRange::Guard;
      });
  if (!nonNegativeVariables) {
    return Sign::Unknown;
  }
  bool allNonNegative = true, allNonPositive = true;
  llvm::DynamicAPInt constant(0);
  for (PolyExpr::Term part : term) {
    if (part.powers.empty()) {
      constant = part.coefficient;
      continue;
    }
    allNonNegative &= part.coefficient >= 0;
    allNonPositive &= part.coefficient <= 0;
  }
  if (allNonNegative && constant >= 0) {
    return Sign::NonNegative;
  }
  if (allNonPositive && constant < 0) {
    return Sign::Negative;
  }
  return Sign::Unknown;
}

/// Converts `guards` into conditions: drops the terms that always hold.
/// Returns failure if the guards never hold.
static FailureOr<SmallVector<Condition, 1>>
convertGuards(IterSymbolTable &table, ArrayRef<Guard> guards) {
  SmallVector<Condition, 1> conditions;
  for (const Guard &guard : guards) {
    Condition condition;
    condition.negated = guard.negated;
    bool impossible = false;
    for (const Interval &interval : guard.intervals) {
      for (PolyExpr term : {interval.expr.subtract(interval.low),
                            interval.high.subtract(table.getConstant(1))
                                .subtract(interval.expr)}) {
        term = table.normalize(term);
        switch (getSign(table, term)) {
        case Sign::NonNegative:
          break;
        case Sign::Negative:
          impossible = true;
          break;
        case Sign::Unknown:
          if (!llvm::is_contained(condition.terms, term)) {
            condition.terms.push_back(term);
          }
          break;
        }
      }
    }
    if (!guard.negated) {
      if (impossible) {
        return failure();
      }
      if (!condition.terms.empty()) {
        conditions.push_back(std::move(condition));
      }
      continue;
    }
    if (impossible) {
      // The negation of a guard that never holds always holds.
      continue;
    }
    if (condition.terms.empty()) {
      return failure();
    }
    conditions.push_back(std::move(condition));
  }
  return conditions;
}

SmallVector<ScopeRun> iteration_space::getScopeRuns(ArrayRef<ScopeDim> scopes) {
  SmallVector<ScopeRun> runs;
  for (auto [index, scope] : llvm::enumerate(scopes)) {
    bool extends = false;
    if (!runs.empty()) {
      const ScopeDim &last = scopes[runs.back().end - 1];
      extends = last.op == scope.op && last.enclosing == scope.enclosing &&
                last.instance == scope.instance &&
                last.segment == scope.segment && last.dim < scope.dim;
    }
    if (extends) {
      runs.back().end = index + 1;
    } else {
      runs.push_back(
          {static_cast<unsigned>(index), static_cast<unsigned>(index + 1), -1});
    }
  }
  // The parent of a run is the first later run of the reduction that
  // encloses it.
  for (auto [index, run] : llvm::enumerate(runs)) {
    ArrayRef<Operation *> enclosing = scopes[run.begin].enclosing;
    if (enclosing.empty()) {
      continue;
    }
    for (size_t other = index + 1; other < runs.size(); ++other) {
      const ScopeDim &candidate = scopes[runs[other].begin];
      if (candidate.op == enclosing.front() &&
          ArrayRef<Operation *>(candidate.enclosing) ==
              enclosing.drop_front()) {
        run.parent = other;
        break;
      }
    }
  }
  return runs;
}

/// Removes the uses of a reduction in `scopes` that repeat an earlier use in
/// every dimension: the same reduction at the same point, read under the same
/// conditions, over the same forms.
static void removeDuplicateScopes(IterSymbolTable &table,
                                  SmallVectorImpl<ScopeDim> &scopes) {
  auto isSame = [&](const ScopeDim &lhs, const ScopeDim &rhs) {
    return lhs.op == rhs.op && lhs.dim == rhs.dim &&
           lhs.enclosing == rhs.enclosing &&
           lhs.result.size() == rhs.result.size() &&
           llvm::all_of(llvm::zip_equal(lhs.result, rhs.result),
                        [&](auto pair) {
                          return table.areEqual(std::get<0>(pair),
                                                std::get<1>(pair));
                        }) &&
           table.areEqual(lhs.form, rhs.form) &&
           lhs.conditions == rhs.conditions;
  };
  SmallVector<ScopeRun> kept;
  SmallVector<ScopeDim> result;
  for (const ScopeRun &run : getScopeRuns(scopes)) {
    bool duplicate = llvm::any_of(kept, [&](const ScopeRun &other) {
      return other.end - other.begin == run.end - run.begin &&
             llvm::all_of(llvm::seq<unsigned>(0, run.end - run.begin),
                          [&](unsigned i) {
                            return isSame(scopes[other.begin + i],
                                          scopes[run.begin + i]);
                          });
    });
    if (duplicate) {
      continue;
    }
    // The kept uses are compared with the later ones, so they are copied.
    kept.push_back(run);
    for (unsigned index = run.begin; index < run.end; ++index) {
      result.push_back(scopes[index]);
    }
  }
  scopes = std::move(result);
}

LogicalResult iteration_space::runSimplify(AnalysisState &state) {
  IterSymbolTable &table = state.table;
  for (DraftGroup &group : state.groups) {
    // Flatten elimination, until no pivot can be eliminated.
    bool changed = true;
    while (changed) {
      changed = false;
      for (VariableId pivot :
           getDependencies(table, getPolys(group)).flattens) {
        if (succeeded(eliminateFlatten(table, group, pivot))) {
          changed = true;
          break;
        }
      }
    }
    computeSpace(table, group);

    // Conditions, dead loads and duplicates.
    SmallVector<DraftStore, 0> stores;
    bool scopesRemoved = false;
    for (DraftStore &store : group.stores) {
      size_t scopeCount = store.scopes.size();
      FailureOr<SmallVector<Condition, 1>> conditions =
          convertGuards(table, store.guards);
      if (failed(conditions)) {
        // The store never executes.
        continue;
      }
      store.conditions = std::move(*conditions);
      store.guards.clear();
      SmallVector<DraftAccess> loads;
      for (DraftAccess &load : store.loads) {
        FailureOr<SmallVector<Condition, 1>> loadConditions =
            convertGuards(table, load.guards);
        if (failed(loadConditions)) {
          continue;
        }
        load.conditions = std::move(*loadConditions);
        load.guards.clear();
        bool duplicate = llvm::any_of(loads, [&](const DraftAccess &other) {
          return other.tensor == load.tensor && other.coords == load.coords &&
                 other.conditions == load.conditions;
        });
        if (!duplicate) {
          loads.push_back(std::move(load));
        }
      }
      store.loads = std::move(loads);
      // A reduction whose operand is never read is not evaluated.
      SmallVector<ScopeDim> scopes;
      for (ScopeDim &scope : store.scopes) {
        FailureOr<SmallVector<Condition, 1>> scopeConditions =
            convertGuards(table, scope.guards);
        if (failed(scopeConditions)) {
          continue;
        }
        scope.conditions = std::move(*scopeConditions);
        scope.guards.clear();
        scopes.push_back(std::move(scope));
      }
      removeDuplicateScopes(table, scopes);
      scopesRemoved |= scopes.size() != scopeCount;
      store.scopes = std::move(scopes);
      stores.push_back(std::move(store));
    }
    if (stores.size() != group.stores.size() || scopesRemoved) {
      group.stores = std::move(stores);
      computeSpace(table, group);
    } else {
      group.stores = std::move(stores);
    }
  }
  return success();
}
