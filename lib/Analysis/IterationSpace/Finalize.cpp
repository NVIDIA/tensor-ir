// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/// The finalize phase of the iteration space analysis.
///
/// Builds the stores of each result: one store over the result's dimensions,
/// or, for a result of a scatter, a store that copies its destination and a
/// store that writes the windows over the domain of its updates. The copies of
/// a reduction that a store reads twice at the same point share their scope
/// symbols. Then checks that every coordinate is determined at a point of the
/// store's domain: by the domain symbols, the symbols of the enclosing scopes,
/// params, symbols derived from a flatten pivot whose value is determined, and
/// indirect symbols whose index coordinates are determined.
/// Index values (to_index) must not depend on the iteration space at all.

#include "llvm/ADT/STLExtras.h"

#include "Internal.h"

using namespace mlir;
using namespace mlir::nv_tensor_ir;
using namespace mlir::nv_tensor_ir::iteration_space;

Dependencies iteration_space::getDependencies(IterSymbolTable &table,
                                              ArrayRef<PolyExpr> polys) {
  Dependencies dependencies;
  SmallVector<VariableId> worklist;
  auto addVariables = [&](PolyExpr poly) {
    llvm::append_range(worklist, table.normalize(poly).getVariables());
  };
  for (PolyExpr poly : polys) {
    addVariables(poly);
  }
  llvm::DenseSet<VariableId> seen;
  while (!worklist.empty()) {
    VariableId id = worklist.pop_back_val();
    if (table.isParam(id) || !seen.insert(id).second) {
      continue;
    }
    const Symbol &symbol = table.get(id);
    if (symbol.owner) {
      worklist.push_back(*symbol.owner);
    }
    if (symbol.is<FlattenInfo>()) {
      dependencies.flattens.push_back(id);
      addVariables(table.getSymbol(id));
    } else if (symbol.is<IndirectInfo>()) {
      dependencies.indirects.push_back(id);
    }
    forEachSymbolPoly(symbol, addVariables);
  }
  return dependencies;
}

llvm::DenseSet<VariableId>
iteration_space::getDetermined(IterSymbolTable &table,
                               ArrayRef<VariableId> known,
                               const Dependencies &dependencies) {
  llvm::DenseSet<VariableId> determined(known.begin(), known.end());
  auto isKnown = [&](PolyExpr poly) {
    return llvm::all_of(table.normalize(poly).getVariables(),
                        [&](VariableId id) {
                          return table.isParam(id) || determined.contains(id);
                        });
  };
  bool changed = true;
  while (changed) {
    changed = false;
    for (VariableId pivot : dependencies.flattens) {
      SmallVector<VariableId> derived;
      for (VariableId id :
           table.normalize(table.get(pivot).as<FlattenInfo>().form)
               .getVariables()) {
        if (!table.isParam(id) && !determined.contains(id)) {
          derived.push_back(id);
        }
      }
      if (!derived.empty() && isKnown(table.getSymbol(pivot))) {
        determined.insert(derived.begin(), derived.end());
        changed = true;
      }
    }
    for (VariableId indirect : dependencies.indirects) {
      if (!determined.contains(indirect) &&
          llvm::all_of(table.get(indirect).as<IndirectInfo>().indexCoord,
                       isKnown)) {
        determined.insert(indirect);
        changed = true;
      }
    }
  }
  return determined;
}

FailureOr<SmallVector<VariableId>>
iteration_space::getDomainSymbols(IterSymbolTable &table,
                                  const DraftStore &store) {
  SmallVector<VariableId> symbols;
  for (PolyExpr form : store.domain) {
    FailureOr<Radix> radix = getRadix(table, form);
    if (failed(radix)) {
      return failure();
    }
    for (const RadixEntry &entry : *radix) {
      if (llvm::is_contained(symbols, entry.symbol)) {
        return failure();
      }
      symbols.push_back(entry.symbol);
    }
  }
  return symbols;
}

/// Collects the coordinates, guard bounds and load coordinates of `store`.
static SmallVector<PolyExpr> getAccessPolys(const DraftStore &store) {
  SmallVector<PolyExpr> polys;
  auto collect = [&](PolyExpr poly) { polys.push_back(poly); };
  forEachPoly(store.coords, collect);
  forEachGuardPoly(store.guards, collect);
  for (const DraftAccess &load : store.loads) {
    forEachAccessPoly(load, collect);
  }
  return polys;
}

/// Returns the symbols of the scope forms of `scopes`.
static SmallVector<VariableId> getScopeSymbols(IterSymbolTable &table,
                                               ArrayRef<ScopeDim> scopes) {
  SmallVector<VariableId> symbols;
  for (const ScopeDim &scope : scopes) {
    llvm::append_range(symbols, table.normalize(scope.form).getVariables());
  }
  return symbols;
}

/// Whether every variable of `polys` is a param or determined by `known`.
static bool isDetermined(IterSymbolTable &table, ArrayRef<VariableId> known,
                         ArrayRef<PolyExpr> polys,
                         ArrayRef<PolyExpr> extraDependencies = {}) {
  SmallVector<PolyExpr> all(polys);
  llvm::append_range(all, extraDependencies);
  llvm::DenseSet<VariableId> determined =
      getDetermined(table, known, getDependencies(table, all));
  return llvm::all_of(polys, [&](PolyExpr poly) {
    return llvm::all_of(table.normalize(poly).getVariables(),
                        [&](VariableId id) {
                          return table.isParam(id) || determined.contains(id);
                        });
  });
}

void iteration_space::normalizeStore(IterSymbolTable &table,
                                     DraftStore &store) {
  forEachStorePoly(store,
                   [&](PolyExpr &poly) { poly = table.normalize(poly); });
}

/// Unifies the scope forms of `first` and `second` when they are copies of
/// one reduction that compute the same element. Returns whether they were
/// different and now are equal.
static bool shareScope(IterSymbolTable &table, const ScopeDim &first,
                       const ScopeDim &second) {
  if (first.op != second.op || first.dim != second.dim ||
      first.enclosing != second.enclosing ||
      first.result.size() != second.result.size() ||
      !llvm::all_of(
          llvm::zip_equal(first.result, second.result), [&](auto pair) {
            return table.areEqual(std::get<0>(pair), std::get<1>(pair));
          })) {
    return false;
  }
  if (table.areEqual(first.form, second.form)) {
    return false;
  }
  return unifyScopeForms(table, first.form, second.form);
}

/// Unifies the copies of a reduction in `store` that compute the same element:
/// the per-use copies of a value give each use its own scope symbols, but a
/// reduction whose result is read twice at one point is computed once.
/// Unifying the copies of a reduction can make the copies of the reductions
/// nested in it compute the same element, so this repeats until no copies
/// unify.
static void shareScopes(IterSymbolTable &table, DraftStore &store) {
  bool changed = true;
  while (changed) {
    changed = false;
    for (size_t lhs = 0; lhs < store.scopes.size(); ++lhs) {
      for (size_t rhs = lhs + 1; rhs < store.scopes.size(); ++rhs) {
        changed |= shareScope(table, store.scopes[lhs], store.scopes[rhs]);
      }
    }
  }
}

LogicalResult iteration_space::runFinalize(AnalysisState &state) {
  IterSymbolTable &table = state.table;
  for (const IndexSource &source : state.indexSources) {
    SmallVector<PolyExpr> polys;
    for (const DraftAccess &access : source.accesses) {
      llvm::append_range(polys, access.coords);
    }
    if (!isDetermined(table, getScopeSymbols(table, source.scopes), polys)) {
      return source.op->emitOpError(
          "computes an index from values that depend on the iteration space");
    }
  }
  for (auto [index, instance] : llvm::enumerate(state.results)) {
    SmallVector<DraftStore, 1> stores;
    DraftStore store;
    store.resultIndex = index;
    store.coords = instance.dims;
    store.domain = instance.dims;
    store.domainShape = instance.shape;
    store.loads = instance.accesses;
    store.scopes = instance.scopes;
    if (const ScatterInstance *scatter = instance.scatter.get()) {
      store.blockLocal = scatter->blockLocal;
      stores.push_back(std::move(store));
      DraftStore windows;
      windows.resultIndex = index;
      ScatterOp op = scatter->op;
      windows.kind = StoreKind::Scatter;
      windows.scatter = op;
      windows.scatterOperand = scatter->operand;
      windows.mayConflict = !op.getUnique();
      windows.coords = scatter->storeCoords;
      windows.guards = scatter->storeGuards;
      windows.domain = scatter->windows.dims;
      windows.domainShape = scatter->windows.shape;
      windows.loads = scatter->windows.accesses;
      windows.scopes = scatter->windows.scopes;
      windows.blockLocal = scatter->blockLocal;
      stores.push_back(std::move(windows));
    } else {
      stores.push_back(std::move(store));
    }
    for (DraftStore &draft : stores) {
      shareScopes(table, draft);
      normalizeStore(table, draft);
      FailureOr<SmallVector<VariableId>> domain =
          getDomainSymbols(table, draft);
      if (failed(domain)) {
        return state.boundary.op->emitOpError("result ")
               << index << " has a store that the iteration space analysis "
               << "cannot iterate";
      }
      SmallVector<VariableId> known(*domain);
      llvm::append_range(known, getScopeSymbols(table, draft.scopes));
      SmallVector<PolyExpr> scopeForms;
      for (const ScopeDim &scope : draft.scopes) {
        scopeForms.push_back(scope.form);
      }
      if (!isDetermined(table, known, getAccessPolys(draft), scopeForms)) {
        return state.boundary.op->emitOpError("result ")
               << index << " has an access that its iteration space does not "
               << "determine";
      }
    }
    state.stores.push_back(std::move(stores));
  }
  return success();
}
