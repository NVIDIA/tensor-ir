// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/// The partition phase of the iteration space analysis.
///
/// After the simplify phase, a load or a store may carry conditions: where a
/// concatenate or an update_slice selects its source, and where a gather or a
/// scatter checks an index. This phase removes them, so that every access of
/// the result is unconditional:
/// - A condition term on one symbol, `a*s + c >= 0` with params in `c`, cuts
///   `s` at a point. Cutting a space symbol splits the group into pieces, one
///   per interval between consecutive cut points; cutting a symbol that a
///   scope reduces splits the scope into segments instead, within the same
///   piece. In an interval [lo, hi), `s` becomes `lo + s'` with a new symbol
///   `s'` of extent `hi - lo`, and the conditions are evaluated again: a load
///   whose condition does not hold there is dropped. A segment also renames
///   the other symbols of the scope, so that segments iterate disjoint
///   symbols.
/// - A condition on an indirect symbol of a gather zero_fill or a scatter skip
///   stays the mode of the access, which the result reports.
/// - A store that does not iterate a cut symbol is written once: in the first
///   interval that is provably not empty, or else in a piece of its own.
/// The cut points along a symbol must be provably ordered. When they are not,
/// a group of several results is split into one group per result, each
/// partitioned on its own; a single result fails.

#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"

#include "Internal.h"

using namespace mlir;
using namespace mlir::nv_tensor_ir;
using namespace mlir::nv_tensor_ir::iteration_space;

/// Replaces the variables of `poly` that `map` names.
static PolyExpr substitute(IterSymbolTable &table, PolyExpr poly,
                           const llvm::DenseMap<VariableId, PolyExpr> &map) {
  if (!poly) {
    return poly;
  }
  poly = table.normalize(poly);
  if (llvm::none_of(poly.getVariables(),
                    [&](VariableId id) { return map.count(id); })) {
    return poly;
  }
  PolyExpr result = table.getConstant(0);
  for (PolyExpr::Term term : poly) {
    PolyExpr product =
        PolyExpr::getConstant(table.getContext(), term.coefficient);
    for (Power power : term.powers) {
      auto it = map.find(power.variable);
      PolyExpr factor =
          it == map.end() ? table.getSymbol(power.variable) : it->second;
      for (Exponent i = 0; i < power.exponent; ++i) {
        product = product.multiply(factor);
      }
    }
    result = result.add(product);
  }
  return table.normalize(result);
}

/// Copies the flatten and indirect symbols that `piece` depends on into it,
/// indirect symbols in evaluation order.
///
/// A cut renames symbols, so each piece needs its own copy of the derived
/// symbols (a flatten pivot's value, an indirect symbol's index coordinates):
/// the copy is rewritten with the piece's symbols, the table's symbol is not.
/// An indirect symbol can read the value of another one (its index coordinates
/// may mention it), so a symbol is emitted only when no other pending symbol
/// occurs in its coordinates: repeatedly pick one that is ready.
static void copyDerived(IterSymbolTable &table, DraftPiece &piece) {
  SmallVector<PolyExpr> polys;
  for (DraftStore &store : piece.stores) {
    forEachStorePoly(store, [&](PolyExpr poly) { polys.push_back(poly); });
  }
  Dependencies dependencies = getDependencies(table, polys);
  for (VariableId pivot : dependencies.flattens) {
    piece.flattens.push_back(
        {pivot, table.normalize(table.getSymbol(pivot)),
         table.normalize(table.get(pivot).as<FlattenInfo>().form)});
  }
  llvm::SetVector<VariableId> pending(dependencies.indirects.begin(),
                                      dependencies.indirects.end());
  while (!pending.empty()) {
    bool progress = false;
    for (VariableId id : pending.getArrayRef()) {
      SmallVector<PolyExpr> coord;
      for (PolyExpr poly : table.get(id).as<IndirectInfo>().indexCoord) {
        coord.push_back(table.normalize(poly));
      }
      bool ready = llvm::all_of(coord, [&](PolyExpr poly) {
        return llvm::none_of(poly.getVariables(), [&](VariableId variable) {
          return variable != id && pending.contains(variable);
        });
      });
      if (ready) {
        piece.indirects.push_back({id, std::move(coord)});
        pending.remove(id);
        progress = true;
        break;
      }
    }
    if (!progress) {
      // Unreachable for an acyclic table; keep the remaining order.
      for (VariableId id : pending) {
        piece.indirects.push_back(
            {id, llvm::to_vector(table.get(id).as<IndirectInfo>().indexCoord)});
      }
      break;
    }
  }
}

namespace {

/// What is known about a condition term in a piece.
enum class Truth { True, False, Unknown };

/// A cut of a symbol: the term `symbol - point >= 0` or its negation.
struct Cut {
  VariableId symbol;
  PolyExpr point;
};

/// Partitions groups into pieces.
class Partitioner {
public:
  explicit Partitioner(AnalysisState &state)
      : state(state), table(state.table) {}

  /// Partitions `group`. On failure, sets `error` and leaves the group's
  /// pieces unspecified.
  LogicalResult run(DraftGroup &group);

  std::string error;

private:
  LogicalResult fail(const Twine &message) {
    error = message.str();
    return failure();
  }
  std::string name(VariableId id) {
    return ("s" + Twine(id - table.getFirstId())).str();
  }

  bool isGuardedIndirect(VariableId id);
  bool isIndirectTerm(PolyExpr term);
  /// A lower or upper bound of `term` over the symbols' ranges and the clamped
  /// starts' ranges, or null when the term is not linear in its symbols.
  PolyExpr getBound(PolyExpr term, bool upper);
  Truth evaluate(PolyExpr term);
  bool isLessOrEqual(PolyExpr lhs, PolyExpr rhs) {
    return evaluate(table.normalize(rhs.subtract(lhs))) == Truth::True;
  }
  FailureOr<Cut> getCut(PolyExpr term);
  /// Evaluates `conditions` in the current piece. Returns false if they never
  /// hold.
  bool resolve(SmallVectorImpl<Condition> &conditions);
  /// Drops the stores and loads of `piece` that never execute.
  void resolve(DraftPiece &piece);
  /// The points that cut `symbol` inside (0, extent), in increasing order.
  FailureOr<SmallVector<PolyExpr>> order(VariableId symbol,
                                         ArrayRef<PolyExpr> points);
  /// Fails if a condition of `piece` still depends on one of `symbols`.
  LogicalResult checkResolved(const DraftPiece &piece,
                              ArrayRef<VariableId> symbols);

  LogicalResult partition(DraftPiece piece, SmallVectorImpl<DraftPiece> &out);
  LogicalResult cutSpace(const DraftPiece &piece, VariableId symbol,
                         ArrayRef<PolyExpr> points,
                         SmallVectorImpl<DraftPiece> &out);
  LogicalResult cutScope(DraftPiece &piece, DraftStore &store,
                         VariableId symbol, ArrayRef<PolyExpr> points);
  void finalize(DraftPiece &piece);

  AnalysisState &state;
  IterSymbolTable &table;
  int nextInstance = 0;
  int nextSegment = 1;
};

} // namespace

bool Partitioner::isGuardedIndirect(VariableId id) {
  if (table.isParam(id)) {
    return false;
  }
  const auto *indirect = std::get_if<IndirectInfo>(&table.get(id).info);
  return indirect && indirect->mode == OutOfRange::Guard;
}

bool Partitioner::isIndirectTerm(PolyExpr term) {
  return llvm::any_of(table.normalize(term).getVariables(),
                      [&](VariableId id) { return isGuardedIndirect(id); });
}

// Bounds a term by interval arithmetic over the ranges of its symbols. A
// symbol ranges over [0, extent - 1], so a term that is linear in each symbol
// is smallest (largest) where every symbol with a positive coefficient is at
// one end of its range and every symbol with a negative one at the other end.
// Two symbols in one term, or a power above 1, are not handled: the result
// would not be a bound. Params are non-negative, so they may stay as factors
// and the bound is a polynomial in params only, whose sign `getSign` decides.
PolyExpr Partitioner::getBound(PolyExpr term, bool upper) {
  // Substitutes each variable of `kind` by the end of its range that bounds
  // the term in the requested direction.
  auto substituteBounds =
      [&](PolyExpr poly, llvm::function_ref<bool(VariableId)> isBounded,
          llvm::function_ref<PolyExpr(VariableId)> high) -> PolyExpr {
    PolyExpr result = table.getConstant(0);
    for (PolyExpr::Term part : table.normalize(poly)) {
      PolyExpr product =
          PolyExpr::getConstant(table.getContext(), part.coefficient);
      bool substituted = false;
      for (Power power : part.powers) {
        if (!isBounded(power.variable)) {
          // A power of a param is not a bound either: `P^2` is not `P`.
          if (power.exponent != 1) {
            return nullptr;
          }
          product = product.multiply(
              PolyExpr::getSymbol(table.getContext(), power.variable));
          continue;
        }
        if (substituted || power.exponent != 1) {
          return nullptr;
        }
        substituted = true;
        // The other factors are params, which are non-negative.
        bool takeHigh = (part.coefficient > 0) == upper;
        product = product.multiply(takeHigh ? high(power.variable)
                                            : table.getConstant(0));
      }
      result = result.add(product);
    }
    return table.normalize(result);
  };
  // Symbols range over [0, extent), except a guarded indirect symbol.
  PolyExpr bound = substituteBounds(
      term,
      [&](VariableId id) {
        return !table.isParam(id) && !isGuardedIndirect(id);
      },
      [&](VariableId id) {
        return table.get(id).extent.subtract(table.getConstant(1));
      });
  if (!bound || llvm::any_of(bound.getVariables(), [&](VariableId id) {
        return !table.isParam(id);
      })) {
    return nullptr;
  }
  // A clamped start lies in [0, high].
  auto isClamped = [&](VariableId id) {
    return table.isOwn(id) && table.get(id).is<ClampedStartParam>();
  };
  if (getSign(table, bound) == Sign::Unknown &&
      llvm::any_of(bound.getVariables(), isClamped)) {
    if (PolyExpr clamped =
            substituteBounds(bound, isClamped, [&](VariableId id) {
              return table.get(id).as<ClampedStartParam>().high;
            })) {
      return clamped;
    }
  }
  return bound;
}

/// Decides `term >= 0` for every point of the piece: True when the lower bound
/// of `term` is non-negative, False when its upper bound is negative, and
/// Unknown when the bounds do not decide it (the term then cuts a symbol).
Truth Partitioner::evaluate(PolyExpr term) {
  if (PolyExpr low = getBound(term, /*upper=*/false)) {
    if (getSign(table, low) == Sign::NonNegative) {
      return Truth::True;
    }
  }
  if (PolyExpr high = getBound(term, /*upper=*/true)) {
    if (getSign(table, high) == Sign::Negative) {
      return Truth::False;
    }
  }
  return Truth::Unknown;
}

/// The cut that the condition `term >= 0` makes in the range of its one symbol
/// `s`: with `term = a*s + rest`, the condition holds for `s >= point` when
/// `a > 0` and for `s < point` when `a < 0`, where `point` is
/// `ceil(-rest / a)` and `floor(rest / -a) + 1`. For `a = +-1` the point may
/// depend on params; any other `a` needs a constant `rest`, so that the
/// division is exact. Fails when the term has no or several symbols, or is not
/// linear in its symbol.
FailureOr<Cut> Partitioner::getCut(PolyExpr term) {
  term = table.normalize(term);
  SmallVector<VariableId> symbols;
  for (VariableId id : term.getVariables()) {
    if (!table.isParam(id)) {
      symbols.push_back(id);
    }
  }
  if (symbols.size() != 1) {
    return failure();
  }
  VariableId symbol = symbols.front();
  std::optional<PolyExpr> coefficient = getLinearCoefficient(term, symbol);
  if (!coefficient) {
    return failure();
  }
  std::optional<llvm::DynamicAPInt> a = coefficient->getConstantValue();
  if (!a || *a == 0) {
    return failure();
  }
  PolyExpr rest = table.normalize(
      term.subtract(coefficient->multiply(table.getSymbol(symbol))));
  std::optional<llvm::DynamicAPInt> constant = rest.getConstantValue();
  // a*s + rest >= 0: s >= ceil(-rest / a) for a > 0, and
  // s < floor(rest / -a) + 1 for a < 0.
  if (*a == 1) {
    return Cut{symbol, table.normalize(table.getConstant(0).subtract(rest))};
  }
  if (*a == -1) {
    return Cut{symbol, table.normalize(rest.add(table.getConstant(1)))};
  }
  if (!constant) {
    return failure();
  }
  llvm::DynamicAPInt point = *a > 0 ? llvm::ceilDiv(-*constant, *a)
                                    : llvm::floorDiv(*constant, -*a) + 1;
  return Cut{symbol, PolyExpr::getConstant(table.getContext(), point)};
}

/// A condition is a conjunction of terms `term >= 0`, or its negation. The
/// terms that hold throughout the piece are dropped and the rest are kept.
/// Terms on indirect symbols are never decided here: they stay as the mode of
/// the access. A conjunction is false when one term is false; so a negated
/// condition is true then and is dropped, and a negated condition whose terms
/// all hold is false.
bool Partitioner::resolve(SmallVectorImpl<Condition> &conditions) {
  SmallVector<Condition, 1> kept;
  for (Condition &condition : conditions) {
    Condition result;
    result.negated = condition.negated;
    bool anyFalse = false;
    for (PolyExpr term : condition.terms) {
      term = table.normalize(term);
      if (isIndirectTerm(term)) {
        result.terms.push_back(term);
        continue;
      }
      switch (evaluate(term)) {
      case Truth::True:
        break;
      case Truth::False:
        anyFalse = true;
        break;
      case Truth::Unknown:
        result.terms.push_back(term);
        break;
      }
    }
    if (!condition.negated) {
      if (anyFalse) {
        return false;
      }
      if (!result.terms.empty()) {
        kept.push_back(std::move(result));
      }
      continue;
    }
    if (anyFalse) {
      continue;
    }
    if (result.terms.empty()) {
      return false;
    }
    kept.push_back(std::move(result));
  }
  conditions.assign(kept.begin(), kept.end());
  return true;
}

void Partitioner::resolve(DraftPiece &piece) {
  SmallVector<DraftStore, 0> stores;
  for (DraftStore &store : piece.stores) {
    if (!resolve(store.conditions)) {
      continue;
    }
    SmallVector<DraftAccess> loads;
    for (DraftAccess &load : store.loads) {
      if (!resolve(load.conditions)) {
        continue;
      }
      bool duplicate = llvm::any_of(loads, [&](const DraftAccess &other) {
        return other.tensor == load.tensor && other.coords == load.coords &&
               other.conditions == load.conditions;
      });
      if (!duplicate) {
        loads.push_back(std::move(load));
      }
    }
    store.loads = std::move(loads);
    llvm::erase_if(store.scopes,
                   [&](ScopeDim &scope) { return !resolve(scope.conditions); });
    stores.push_back(std::move(store));
  }
  piece.stores = std::move(stores);
}

// A point that is not strictly inside (0, extent) does not cut the range and
// is dropped; a point that cannot be proven to be inside or outside is an
// error, since the pieces could not be described. The remaining points are
// sorted by a selection sort that needs a provably least element at every
// step: `isLessOrEqual` is a partial order (params are unknown), so a general
// sort could produce a wrong order.
FailureOr<SmallVector<PolyExpr>> Partitioner::order(VariableId symbol,
                                                    ArrayRef<PolyExpr> points) {
  PolyExpr extent = table.normalize(table.get(symbol).extent);
  SmallVector<PolyExpr> inside;
  for (PolyExpr point : points) {
    if (isLessOrEqual(point, table.getConstant(0)) ||
        isLessOrEqual(extent, point)) {
      continue;
    }
    if (!isLessOrEqual(table.getConstant(0), point) ||
        !isLessOrEqual(point, extent)) {
      return fail("cannot bound the cut of " + name(symbol));
    }
    if (llvm::none_of(inside, [&](PolyExpr other) {
          return table.areEqual(other, point);
        })) {
      inside.push_back(point);
    }
  }
  // Selection sort by provable order.
  SmallVector<PolyExpr> sorted;
  while (!inside.empty()) {
    auto *least = llvm::find_if(inside, [&](PolyExpr candidate) {
      return llvm::all_of(inside, [&](PolyExpr other) {
        return isLessOrEqual(candidate, other);
      });
    });
    if (least == inside.end()) {
      return fail("the cut points of " + name(symbol) + " are not ordered");
    }
    sorted.push_back(*least);
    inside.erase(least);
  }
  return sorted;
}

LogicalResult Partitioner::checkResolved(const DraftPiece &piece,
                                         ArrayRef<VariableId> symbols) {
  auto check = [&](ArrayRef<Condition> conditions) -> LogicalResult {
    for (const Condition &condition : conditions) {
      for (PolyExpr term : condition.terms) {
        if (isIndirectTerm(term)) {
          continue;
        }
        for (VariableId id : table.normalize(term).getVariables()) {
          if (llvm::is_contained(symbols, id)) {
            return fail("cannot decide a condition on " + name(id));
          }
        }
      }
    }
    return success();
  };
  for (const DraftStore &store : piece.stores) {
    if (failed(check(store.conditions))) {
      return failure();
    }
    for (const DraftAccess &load : store.loads) {
      if (failed(check(load.conditions))) {
        return failure();
      }
    }
    for (const ScopeDim &scope : store.scopes) {
      if (failed(check(scope.conditions))) {
        return failure();
      }
    }
  }
  return success();
}

/// Substitutes `full` in the polynomials of `store` that are coordinates, and
/// `radix` in its forms (domain, block-local, scope forms), keeping forms
/// mixed-radix: a domain form is split into its symbols, and the scope
/// dimensions take the difference as their offset.
///
/// A cut replaces the symbol `s` by a part `p` that covers [low, low + length)
/// of it. Both maps are keyed by `s`, and differ in what they stand for:
/// `full[s] = low + p` is the value of `s`, used wherever `s` is read (a
/// coordinate, a condition); `radix[s] = p` is the new loop symbol, used where
/// the symbol is iterated (a domain or a scope form), since a loop starts at 0.
/// The scope's `offset` accumulates `full - radix`, so that the coordinate of
/// a scope dimension is still `offset + form`.
static void substituteStore(IterSymbolTable &table, DraftStore &store,
                            const llvm::DenseMap<VariableId, PolyExpr> &full,
                            const llvm::DenseMap<VariableId, PolyExpr> &radix) {
  auto coordinates = [&](PolyExpr &poly) {
    poly = substitute(table, poly, full);
  };
  forEachPoly(store.coords, coordinates);
  forEachConditionPoly(store.conditions, coordinates);
  for (DraftAccess &load : store.loads) {
    forEachAccessPoly(load, coordinates);
  }
  // A domain form in which a cut symbol is not the slowest is no longer
  // mixed-radix: the new symbol has a smaller extent than the one it replaces.
  // Only the symbols of a domain matter, so such a form becomes one form per
  // symbol, slow to fast.
  SmallVector<PolyExpr> domain;
  for (PolyExpr form : store.domain) {
    PolyExpr substituted = substitute(table, form, radix);
    FailureOr<Radix> symbols = getRadix(table, table.normalize(form));
    if (failed(symbols) || succeeded(getRadix(table, substituted))) {
      domain.push_back(substituted);
      continue;
    }
    for (const RadixEntry &entry : *symbols) {
      domain.push_back(substitute(table, table.getSymbol(entry.symbol), radix));
    }
  }
  store.domain = std::move(domain);
  for (PolyExpr &form : store.blockLocal) {
    form = substitute(table, form, radix);
  }
  for (ScopeDim &scope : store.scopes) {
    PolyExpr whole = substitute(table, scope.form, full);
    PolyExpr form = substitute(table, scope.form, radix);
    PolyExpr offset = scope.offset ? scope.offset : table.getConstant(0);
    scope.offset = table.normalize(offset.add(whole.subtract(form)));
    scope.form = form;
    forEachPoly(scope.result, coordinates);
    forEachConditionPoly(scope.conditions, coordinates);
  }
}

/// Whether a polynomial of `store` uses `symbol`.
static bool usesSymbol(IterSymbolTable &table, const DraftStore &store,
                       VariableId symbol) {
  bool uses = false;
  forEachStorePoly(store, [&](PolyExpr poly) {
    uses |= poly &&
            llvm::is_contained(table.normalize(poly).getVariables(), symbol);
  });
  return uses;
}

// Splits `piece` at the points of an iterated `symbol`: one piece per interval
// [low, high) between consecutive bounds (0, the points, the extent). In each
// piece the symbol is replaced by a new part symbol of extent `high - low`.
// The piece is partitioned again, since a condition on another symbol may be
// decided only after this one is cut. A store that does not use the symbol is
// written once: in the first piece that provably iterates, or in a piece of its
// own if there is none.
LogicalResult Partitioner::cutSpace(const DraftPiece &piece, VariableId symbol,
                                    ArrayRef<PolyExpr> points,
                                    SmallVectorImpl<DraftPiece> &out) {
  PolyExpr extent = table.normalize(table.get(symbol).extent);
  SmallVector<PolyExpr> bounds{table.getConstant(0)};
  llvm::append_range(bounds, points);
  bounds.push_back(extent);
  auto getLength = [&](unsigned index) {
    return table.normalize(bounds[index + 1].subtract(bounds[index]));
  };
  // A store that does not use the symbol is written once, in the first piece
  // that provably iterates at least once. If the length of an interval is a
  // param, it may be 0 at run time and the store would be lost there.
  std::optional<unsigned> home;
  for (unsigned index = 0; index + 1 < bounds.size() && !home; ++index) {
    if (isLessOrEqual(table.getConstant(1), getLength(index))) {
      home = index;
    }
  }
  for (unsigned index = 0; index + 1 < bounds.size(); ++index) {
    PolyExpr low = bounds[index];
    PolyExpr length = getLength(index);
    if (table.areEqual(length, table.getConstant(0))) {
      continue;
    }
    VariableId part = table.create(CutInfo{symbol, low}, length);
    llvm::DenseMap<VariableId, PolyExpr> full{
        {symbol, table.normalize(low.add(table.getSymbol(part)))}};
    llvm::DenseMap<VariableId, PolyExpr> radix{{symbol, table.getSymbol(part)}};
    DraftPiece copy;
    for (const DraftStore &store : piece.stores) {
      if (!usesSymbol(table, store, symbol)) {
        if (home == index) {
          copy.stores.push_back(store);
        }
        continue;
      }
      copy.stores.push_back(store);
      substituteStore(table, copy.stores.back(), full, radix);
    }
    for (DraftPiece::Flatten flatten : piece.flattens) {
      flatten.value = substitute(table, flatten.value, full);
      copy.flattens.push_back(flatten);
    }
    for (DraftPiece::Indirect indirect : piece.indirects) {
      for (PolyExpr &poly : indirect.coord) {
        poly = substitute(table, poly, full);
      }
      copy.indirects.push_back(std::move(indirect));
    }
    resolve(copy);
    if (failed(checkResolved(copy, {part})) ||
        failed(partition(std::move(copy), out))) {
      return failure();
    }
  }
  if (!home) {
    // No piece provably iterates: the stores that do not use the symbol get a
    // piece of their own, which runs whatever the lengths are.
    DraftPiece once;
    for (const DraftStore &store : piece.stores) {
      if (!usesSymbol(table, store, symbol)) {
        once.stores.push_back(store);
      }
    }
    once.flattens = piece.flattens;
    once.indirects = piece.indirects;
    if (!once.stores.empty() && failed(partition(std::move(once), out))) {
      return failure();
    }
  }
  return success();
}

// Cuts a reduced `symbol` in `store`. The pieces stay in one loop nest: the
// reduction is split into segments, each reducing one interval of the symbol.
//
// The cut run is the run of dimensions whose form uses the symbol. The
// subtree is that run and every run nested in it. Its symbols are the
// symbols of those forms, and each segment renames all of them (only the cut
// symbol is restricted to the interval), so segments iterate disjoint symbols.
// The loads that read these symbols, directly or through an indirect symbol
// that reads them, belong to the subtree; each segment gets a copy of them and
// of the indirect symbols. The segment of the first interval keeps the use of
// the reduction and its segment id, the others take new segment ids, and the
// nested runs take new uses (instances).
LogicalResult Partitioner::cutScope(DraftPiece &piece, DraftStore &store,
                                    VariableId symbol,
                                    ArrayRef<PolyExpr> points) {
  SmallVector<ScopeRun> runs = getScopeRuns(store.scopes);
  auto formUses = [&](const ScopeDim &scope, VariableId id) {
    return llvm::is_contained(table.normalize(scope.form).getVariables(), id);
  };
  const ScopeRun *cutRun = llvm::find_if(runs, [&](const ScopeRun &run) {
    return llvm::any_of(
        ArrayRef<ScopeDim>(store.scopes).slice(run.begin, run.end - run.begin),
        [&](const ScopeDim &scope) { return formUses(scope, symbol); });
  });
  if (cutRun == runs.end()) {
    return success();
  }
  int cutIndex = cutRun - runs.begin();
  // The run and the runs nested in it.
  SmallVector<bool> inSubtree(runs.size(), false);
  for (int index = 0, e = runs.size(); index < e; ++index) {
    for (int run = index; run >= 0; run = runs[run].parent) {
      if (run == cutIndex) {
        inSubtree[index] = true;
        break;
      }
    }
  }
  llvm::SetVector<VariableId> symbols;
  SmallVector<bool> dimInSubtree(store.scopes.size(), false);
  for (auto [index, run] : llvm::enumerate(runs)) {
    if (!inSubtree[index]) {
      continue;
    }
    for (unsigned dim = run.begin; dim < run.end; ++dim) {
      dimInSubtree[dim] = true;
      for (VariableId id :
           table.normalize(store.scopes[dim].form).getVariables()) {
        if (!table.isParam(id)) {
          symbols.insert(id);
        }
      }
    }
  }
  // A decoded (flatten-derived) symbol cannot be renamed on its own: its
  // value comes from the pivot.
  for (VariableId id : symbols) {
    if (table.get(id).owner) {
      return fail("cannot cut a reduction over the decoded symbol " + name(id));
    }
  }
  // The indirect symbols read at the symbols of the scope, closed over the
  // indirect symbols that read those (a fixed point).
  llvm::SetVector<VariableId> indirects;
  bool changed = true;
  while (changed) {
    changed = false;
    for (const DraftPiece::Indirect &indirect : piece.indirects) {
      if (indirects.contains(indirect.symbol)) {
        continue;
      }
      bool reads = llvm::any_of(indirect.coord, [&](PolyExpr poly) {
        return llvm::any_of(
            table.normalize(poly).getVariables(), [&](VariableId id) {
              return symbols.contains(id) || indirects.contains(id);
            });
      });
      if (reads) {
        indirects.insert(indirect.symbol);
        changed = true;
      }
    }
  }
  auto inScope = [&](const DraftAccess &load) {
    bool uses = false;
    forEachAccessPoly(load, [&](PolyExpr poly) {
      for (VariableId id : table.normalize(poly).getVariables()) {
        uses |= symbols.contains(id) || indirects.contains(id);
      }
    });
    return uses;
  };

  PolyExpr extent = table.normalize(table.get(symbol).extent);
  SmallVector<PolyExpr> bounds{table.getConstant(0)};
  llvm::append_range(bounds, points);
  bounds.push_back(extent);
  SmallVector<ScopeDim> dims;
  SmallVector<DraftAccess> loads;
  SmallVector<DraftPiece::Indirect> copies;
  SmallVector<VariableId> parts;
  bool first = true;
  for (unsigned index = 0; index + 1 < bounds.size(); ++index) {
    PolyExpr low = bounds[index];
    PolyExpr length = table.normalize(bounds[index + 1].subtract(low));
    if (table.areEqual(length, table.getConstant(0))) {
      continue;
    }
    llvm::DenseMap<VariableId, PolyExpr> full, radix;
    for (VariableId id : symbols) {
      bool isCut = id == symbol;
      VariableId part =
          table.create(CutInfo{id, isCut ? low : table.getConstant(0)},
                       isCut ? length : table.get(id).extent);
      parts.push_back(part);
      radix[id] = table.getSymbol(part);
      full[id] = isCut ? table.normalize(low.add(table.getSymbol(part)))
                       : table.getSymbol(part);
    }
    // Each segment reads its own copies of these indirect symbols, at the
    // renamed coordinates. `full` is extended as the copies are made, so a
    // later symbol reads the copy of an earlier one.
    for (const DraftPiece::Indirect &indirect : piece.indirects) {
      if (!indirects.contains(indirect.symbol)) {
        continue;
      }
      DraftPiece::Indirect copy{0, {}};
      for (PolyExpr poly : indirect.coord) {
        copy.coord.push_back(substitute(table, poly, full));
      }
      const Symbol &original = table.get(indirect.symbol);
      IndirectInfo info = original.as<IndirectInfo>();
      info.indexCoord.assign(copy.coord.begin(), copy.coord.end());
      copy.symbol = table.create(info, original.extent);
      full[indirect.symbol] = table.getSymbol(copy.symbol);
      copies.push_back(std::move(copy));
    }
    // The nested runs become new uses; the cut run keeps its use and takes a
    // new segment.
    llvm::DenseMap<int, int> instances;
    int segment =
        first ? store.scopes[runs[cutIndex].begin].segment : nextSegment++;
    DraftStore part;
    for (auto [dim, scope] : llvm::enumerate(store.scopes)) {
      if (!dimInSubtree[dim]) {
        continue;
      }
      ScopeDim copy = scope;
      if (dim >= runs[cutIndex].begin && dim < runs[cutIndex].end) {
        copy.segment = segment;
      } else if (!first) {
        auto [it, inserted] = instances.try_emplace(copy.instance, 0);
        if (inserted) {
          it->second = nextInstance++;
        }
        copy.instance = it->second;
      }
      part.scopes.push_back(std::move(copy));
    }
    for (const DraftAccess &load : store.loads) {
      if (inScope(load)) {
        part.loads.push_back(load);
      }
    }
    substituteStore(table, part, full, radix);
    for (DraftAccess &load : part.loads) {
      if (resolve(load.conditions)) {
        loads.push_back(std::move(load));
      }
    }
    for (ScopeDim &scope : part.scopes) {
      if (resolve(scope.conditions)) {
        dims.push_back(std::move(scope));
      }
    }
    first = false;
  }
  // The copies take the place of the cut run (after its last dimension, so
  // the order of the scopes, nested before enclosing, is kept).
  SmallVector<ScopeDim> scopes;
  for (auto [dim, scope] : llvm::enumerate(store.scopes)) {
    if (dim == runs[cutIndex].end - 1) {
      llvm::append_range(scopes, dims);
    }
    if (!dimInSubtree[dim]) {
      scopes.push_back(scope);
    }
  }
  store.scopes = std::move(scopes);
  SmallVector<DraftAccess> kept;
  for (DraftAccess &load : store.loads) {
    if (!inScope(load)) {
      kept.push_back(std::move(load));
    }
  }
  llvm::append_range(kept, loads);
  store.loads = std::move(kept);
  llvm::append_range(piece.indirects, copies);
  DraftPiece check;
  check.stores.push_back(store);
  return checkResolved(check, parts);
}

void Partitioner::finalize(DraftPiece &piece) {
  // The remaining conditions are on indirect symbols: the modes of the
  // accesses.
  for (DraftStore &store : piece.stores) {
    store.conditions.clear();
    for (DraftAccess &load : store.loads) {
      load.conditions.clear();
    }
    for (ScopeDim &scope : store.scopes) {
      scope.conditions.clear();
    }
  }
  computeSpace(table, piece);
  // Keep the copies of the derived symbols that the piece uses.
  llvm::SetVector<VariableId> reach;
  auto add = [&](PolyExpr poly) {
    if (poly) {
      for (VariableId id : table.normalize(poly).getVariables()) {
        reach.insert(id);
      }
    }
  };
  for (DraftStore &store : piece.stores) {
    forEachStorePoly(store, add);
  }
  for (size_t index = 0; index < reach.size(); ++index) {
    VariableId id = reach[index];
    if (table.isParam(id)) {
      continue;
    }
    for (const DraftPiece::Indirect &indirect : piece.indirects) {
      if (indirect.symbol == id) {
        llvm::for_each(indirect.coord, add);
      }
    }
    if (std::optional<VariableId> owner = table.get(id).owner) {
      for (const DraftPiece::Flatten &flatten : piece.flattens) {
        if (flatten.pivot == *owner) {
          add(flatten.value);
        }
      }
    }
  }
  llvm::erase_if(piece.indirects, [&](const DraftPiece::Indirect &indirect) {
    return !reach.contains(indirect.symbol);
  });
  llvm::erase_if(piece.flattens, [&](const DraftPiece::Flatten &flatten) {
    return llvm::none_of(reach, [&](VariableId id) {
      return !table.isParam(id) && table.get(id).owner == flatten.pivot;
    });
  });
}

// Removes the conditions of `piece`, by cutting one symbol at a time.
//
// The cut points of each symbol are collected from the condition terms. The
// symbols that the stores iterate are cut first (into pieces), then the
// symbols they reduce (into segments): cutting a space symbol renames the
// symbols of the stores that use it, which can decide other conditions, and
// each new piece is partitioned again. A symbol that is reduced by one store
// and iterated by another cannot be cut, since a piece and a segment would
// disagree about it. When no cut remains, the piece is final.
LogicalResult Partitioner::partition(DraftPiece piece,
                                     SmallVectorImpl<DraftPiece> &out) {
  resolve(piece);
  if (piece.stores.empty()) {
    return success();
  }
  // The cut points of each symbol.
  llvm::MapVector<VariableId, SmallVector<PolyExpr>> cuts;
  auto collect = [&](ArrayRef<Condition> conditions) -> LogicalResult {
    for (const Condition &condition : conditions) {
      for (PolyExpr term : condition.terms) {
        if (isIndirectTerm(term)) {
          if (condition.negated) {
            return fail("cannot negate a condition on an indirect symbol");
          }
          continue;
        }
        FailureOr<Cut> cut = getCut(term);
        if (failed(cut)) {
          return fail("a condition does not cut one symbol");
        }
        cuts[cut->symbol].push_back(cut->point);
      }
    }
    return success();
  };
  for (const DraftStore &store : piece.stores) {
    if (failed(collect(store.conditions))) {
      return failure();
    }
    for (const DraftAccess &load : store.loads) {
      if (failed(collect(load.conditions))) {
        return failure();
      }
    }
    for (const ScopeDim &scope : store.scopes) {
      if (failed(collect(scope.conditions))) {
        return failure();
      }
    }
  }
  if (cuts.empty()) {
    finalize(piece);
    out.push_back(std::move(piece));
    return success();
  }
  llvm::DenseSet<VariableId> iterated, reduced;
  for (const DraftStore &store : piece.stores) {
    for (PolyExpr form : store.domain) {
      FailureOr<SmallVector<VariableId>> symbols =
          getIteratedSymbols(table, form);
      if (succeeded(symbols)) {
        iterated.insert(symbols->begin(), symbols->end());
      }
    }
    for (const ScopeDim &scope : store.scopes) {
      for (VariableId id : table.normalize(scope.form).getVariables()) {
        reduced.insert(id);
      }
    }
  }
  // Space symbols first: pieces before segments.
  auto *it = llvm::find_if(
      cuts, [&](const auto &entry) { return iterated.contains(entry.first); });
  if (it == cuts.end()) {
    it = cuts.begin();
  }
  VariableId symbol = it->first;
  if (iterated.contains(symbol) && reduced.contains(symbol)) {
    return fail("cannot cut " + name(symbol) +
                ", which one result reduces and another iterates");
  }
  // A decoded symbol is iterated through its pivot, so it is checked first.
  if (table.get(symbol).owner) {
    return fail("cannot cut the decoded symbol " + name(symbol));
  }
  if (!iterated.contains(symbol) && !reduced.contains(symbol)) {
    return fail("cannot cut " + name(symbol) +
                ", which is neither iterated nor reduced");
  }
  FailureOr<SmallVector<PolyExpr>> points = order(symbol, it->second);
  if (failed(points)) {
    return failure();
  }
  if (points->empty()) {
    return fail("cannot decide a condition on " + name(symbol));
  }
  if (iterated.contains(symbol)) {
    return cutSpace(piece, symbol, *points, out);
  }
  for (DraftStore &store : piece.stores) {
    if (failed(cutScope(piece, store, symbol, *points))) {
      return failure();
    }
  }
  return partition(std::move(piece), out);
}

LogicalResult Partitioner::run(DraftGroup &group) {
  // Every use of a reduction in a store is its own instance.
  for (DraftStore &store : group.stores) {
    for (const ScopeRun &run : getScopeRuns(store.scopes)) {
      int instance = nextInstance++;
      for (unsigned dim = run.begin; dim < run.end; ++dim) {
        store.scopes[dim].instance = instance;
        store.scopes[dim].segment = 0;
      }
    }
  }
  DraftPiece piece;
  piece.stores = group.stores;
  copyDerived(table, piece);
  group.pieces.clear();
  return partition(std::move(piece), group.pieces);
}

LogicalResult iteration_space::runPartition(AnalysisState &state) {
  Partitioner partitioner(state);
  SmallVector<DraftGroup, 0> groups;
  SmallVector<DraftGroup, 0> worklist(llvm::reverse(state.groups));
  while (!worklist.empty()) {
    DraftGroup group = worklist.pop_back_val();
    if (succeeded(partitioner.run(group))) {
      groups.push_back(std::move(group));
      continue;
    }
    if (group.results.size() == 1) {
      return state.boundary.op->emitOpError("has an iteration space that "
                                            "cannot be partitioned: ")
             << partitioner.error;
    }
    // A group of several results may fail only because of how they share
    // symbols (an unordered cut point, a symbol one reduces and another
    // iterates). Each result alone has no such conflict, so it is retried as
    // its own group. A single result that fails is an error.
    for (unsigned result : llvm::reverse(group.results)) {
      DraftGroup single;
      single.results.push_back(result);
      for (const DraftStore &store : group.stores) {
        if (store.resultIndex == result) {
          single.stores.push_back(store);
        }
      }
      computeSpace(state.table, single);
      worklist.push_back(std::move(single));
    }
  }
  state.groups = std::move(groups);
  return success();
}
