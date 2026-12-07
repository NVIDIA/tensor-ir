// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/// The symbol table of the iteration space analysis and the helpers on
/// mixed-radix forms.

#include "llvm/ADT/STLExtras.h"

#include "Internal.h"
#include <algorithm>
#include <cassert>

using namespace mlir;
using namespace mlir::nv_tensor_ir;
using namespace mlir::nv_tensor_ir::iteration_space;

/// Returns the single-term polynomial `coefficient * powers`.
static PolyExpr getTerm(PolyExprContext &context,
                        const llvm::DynamicAPInt &coefficient,
                        ArrayRef<Power> powers) {
  PolyExpr::Storage storage;
  storage.coefficients.push_back(coefficient);
  storage.offsets = {0, static_cast<Offset>(powers.size())};
  storage.powers.assign(powers.begin(), powers.end());
  return PolyExpr::get(context, storage);
}

//===----------------------------------------------------------------------===//
// IterSymbolTable
//===----------------------------------------------------------------------===//

/// Creates an empty table. The ids of its symbols are consecutive and start at
/// `firstId`; any smaller id is treated as a parameter.
IterSymbolTable::IterSymbolTable(PolyExprContext &context, VariableId firstId)
    : context(&context), firstId(firstId) {}

/// Appends a new symbol of the given kind and extent (normalized on entry; may
/// be null when the extent is unknown) and returns its id. The new symbol is a
/// root: it has neither a definition nor an owner.
VariableId IterSymbolTable::create(SymbolInfo info, PolyExpr extent) {
  Symbol symbol;
  symbol.info = std::move(info);
  symbol.extent = extent ? normalize(extent) : extent;
  symbols.push_back(std::move(symbol));
  return firstId + static_cast<VariableId>(symbols.size() - 1);
}

/// Returns the symbol with the given id, which must belong to this table.
Symbol &IterSymbolTable::get(VariableId id) {
  assert(isOwn(id) && "expected a symbol of the table");
  return symbols[id - firstId];
}

/// Const overload of `get`.
const Symbol &IterSymbolTable::get(VariableId id) const {
  assert(isOwn(id) && "expected a symbol of the table");
  return symbols[id - firstId];
}

/// Whether `id` names a symbol created by this table.
bool IterSymbolTable::isOwn(VariableId id) const {
  return id >= firstId && id - firstId < symbols.size();
}

/// Whether `id` is a parameter: a variable that is not a symbol of this table
/// or one of kind `Param`. Parameters are constants for the analysis (for
/// example dynamic extents) and are never defined, aliased or refined.
bool IterSymbolTable::isParam(VariableId id) const {
  return !isOwn(id) || get(id).getKind() == SymbolKind::Param;
}

/// Whether `id` is an independent symbol: not a parameter, not eliminated by a
/// definition, and not derived from a flatten pivot.
bool IterSymbolTable::isRoot(VariableId id) const {
  if (isParam(id)) {
    return false;
  }
  const Symbol &symbol = get(id);
  return !symbol.definition && !symbol.owner;
}

/// Returns the polynomial consisting of the single variable `id`.
PolyExpr IterSymbolTable::getSymbol(VariableId id) const {
  return PolyExpr::getSymbol(*context, id);
}

/// Returns the constant polynomial `value`.
PolyExpr IterSymbolTable::getConstant(int64_t value) const {
  return PolyExpr::getConstant(*context, value);
}

/// Eliminates symbol `id` by declaring it equal to `definition`. From then on
/// `normalize` replaces `id` with the definition. Fails if `id` is a parameter
/// or already defined, if the definition is null or mentions `id` itself, or,
/// for a symbol derived from a pivot, if the definition mixes in symbols of
/// another pivot (or the pivot itself). When `id` is derived from a pivot, the
/// symbols of the definition become derived from the same pivot. The table is
/// unchanged on failure.
LogicalResult IterSymbolTable::define(VariableId id, PolyExpr definition) {
  if (isParam(id) || get(id).definition || !definition) {
    return failure();
  }
  PolyExpr normal = normalize(definition);
  if (!normal) {
    return failure();
  }
  SmallVector<VariableId> variables = normal.getVariables();
  if (llvm::is_contained(variables, id)) {
    return failure();
  }
  if (std::optional<VariableId> owner = get(id).owner) {
    // The symbols the derived symbol now equals become derived from the same
    // pivot. Check every symbol before changing any.
    for (VariableId variable : variables) {
      if (isParam(variable)) {
        continue;
      }
      std::optional<VariableId> other = get(variable).owner;
      if ((other && *other != *owner) || variable == *owner) {
        return failure();
      }
    }
    for (VariableId variable : variables) {
      if (!isParam(variable)) {
        save(variable);
        get(variable).owner = *owner;
      }
    }
  }
  save(id);
  // Store the normalized form: it is the one that passed the cycle check
  // (references that cancelled out are gone), so later normalization cannot
  // follow the definition back to `id`.
  get(id).definition = normal;
  normalCache.clear();
  return success();
}

/// Returns `id` with all definitions substituted, recursively: the symbol
/// itself when it has no definition, otherwise the normalized definition
/// (cached until the next definition changes).
PolyExpr IterSymbolTable::normalizeSymbol(VariableId id) {
  if (!isOwn(id) || !get(id).definition) {
    return getSymbol(id);
  }
  auto it = normalCache.find(id);
  if (it != normalCache.end()) {
    return it->second;
  }
  PolyExpr normal = normalize(get(id).definition);
  normalCache[id] = normal;
  return normal;
}

/// Returns the canonical form of `expression`: every defined symbol is replaced
/// by its normalized definition and the result is normalized by the context.
/// Two expressions that are equal under the table's definitions normalize to
/// the same polynomial. Returns null for a null input.
PolyExpr IterSymbolTable::normalize(PolyExpr expression) {
  if (!expression) {
    return expression;
  }
  bool hasDefinition =
      llvm::any_of(expression.getVariables(), [&](VariableId id) {
        return isOwn(id) && get(id).definition;
      });
  if (!hasDefinition) {
    return context->normalize(expression);
  }
  PolyExpr result = PolyExpr::getZero(*context);
  for (PolyExpr::Term term : expression) {
    PolyExpr product = PolyExpr::getConstant(*context, term.coefficient);
    for (Power power : term.powers) {
      PolyExpr factor = normalizeSymbol(power.variable);
      for (Exponent i = 0; i < power.exponent; ++i) {
        product = product.multiply(factor);
      }
    }
    result = result.add(product);
  }
  return context->normalize(result);
}

/// Whether two expressions are equal under the table's definitions. A false
/// answer means "not proven equal", not "different".
bool IterSymbolTable::areEqual(PolyExpr lhs, PolyExpr rhs) {
  PolyExpr normalLhs = normalize(lhs);
  PolyExpr normalRhs = normalize(rhs);
  if (!normalLhs || !normalRhs) {
    return false;
  }
  if (normalLhs == normalRhs) {
    return true;
  }
  std::optional<bool> equal = context->areEqual(normalLhs, normalRhs);
  return equal && *equal;
}

/// Returns `dividend / divisor` when the division is exact after
/// normalization, or null when it is not (or an input is null or the divisor
/// is zero).
PolyExpr IterSymbolTable::divide(PolyExpr dividend, PolyExpr divisor) {
  PolyExpr normalDividend = normalize(dividend);
  PolyExpr normalDivisor = normalize(divisor);
  if (!normalDividend || !normalDivisor || normalDivisor.isZero()) {
    return nullptr;
  }
  return normalize(normalDividend.exactDiv(normalDivisor));
}

/// Splits the root symbol `id` into new child symbols: it becomes defined as
/// `offset + sum(term.coefficient * child)`, where child i ranges over
/// `terms[i].extent`. A term of extent 1 creates no child and contributes
/// nothing. Returns the children, with nullopt for the skipped terms. With no
/// terms, this fixes `id` to the value `offset`. Fails if `id` is not a root.
///
/// Example: `refine(s, 0, {{4, 3}, {1, 4}})` for a symbol s of extent 12
/// creates children c0 (extent 3) and c1 (extent 4) and defines
/// s = 4*c0 + c1.
FailureOr<SmallVector<std::optional<VariableId>>>
IterSymbolTable::refine(VariableId id, PolyExpr offset,
                        ArrayRef<RefineTerm> terms) {
  if (!isRoot(id)) {
    return failure();
  }
  PolyExpr definition = normalize(offset);
  SmallVector<std::optional<VariableId>> children;
  for (const RefineTerm &term : terms) {
    if (areEqual(term.extent, getConstant(1))) {
      children.push_back(std::nullopt);
      continue;
    }
    VariableId child = create(RefinedInfo{id}, term.extent);
    children.push_back(child);
    definition = definition.add(getSymbol(child).multiply(term.coefficient));
  }
  if (failed(define(id, definition))) {
    return failure();
  }
  return children;
}

/// Makes a pivot symbol standing for the whole of `form`, a mixed-radix form
/// over root symbols. The pivot has extent `extent`, and the symbols of the
/// form become derived from it (their owner). This lets two forms over
/// different symbols be equated through their pivots. Fails if `form` is not a
/// valid mixed-radix form or one of its symbols is not a root.
///
/// Example: `flatten(4*a + b, 12)` with b of extent 4 creates a pivot p of
/// extent 12 and makes a and b derived from it. A form over a and b from
/// elsewhere can then be equated with a form over other symbols by aliasing
/// their pivots.
FailureOr<VariableId> IterSymbolTable::flatten(PolyExpr form, PolyExpr extent) {
  PolyExpr normal = normalize(form);
  FailureOr<Radix> radix = getRadix(*this, normal);
  if (failed(radix)) {
    return failure();
  }
  for (const RadixEntry &entry : *radix) {
    if (!isRoot(entry.symbol)) {
      return failure();
    }
  }
  VariableId pivot = create(FlattenInfo{normal}, extent);
  for (const RadixEntry &entry : *radix) {
    save(entry.symbol);
    get(entry.symbol).owner = pivot;
  }
  ++numFlattens;
  return pivot;
}

/// Which of two aliased symbols survives: the one of higher priority.
static int getAliasPriority(SymbolKind kind) {
  switch (kind) {
  case SymbolKind::Free:
    return 0;
  case SymbolKind::Refined:
  case SymbolKind::Flatten:
    return 1;
  case SymbolKind::Input:
    return 2;
  case SymbolKind::Indirect:
    return 3;
  case SymbolKind::Param:
  case SymbolKind::Coalesced:
  case SymbolKind::Cut:
    break;
  }
  return -1;
}

/// Declares the symbols `lhs` and `rhs` equal. The one with the lower alias
/// priority is eliminated (defined as the other) and the survivor is returned.
/// Fails if either is a parameter or already defined, or if the definition is
/// rejected by `define`.
FailureOr<VariableId> IterSymbolTable::alias(VariableId lhs, VariableId rhs) {
  if (lhs == rhs) {
    return lhs;
  }
  if (isParam(lhs) || isParam(rhs) || get(lhs).definition ||
      get(rhs).definition) {
    return failure();
  }
  bool keepRhs = getAliasPriority(get(lhs).getKind()) <
                 getAliasPriority(get(rhs).getKind());
  VariableId keep = keepRhs ? rhs : lhs;
  VariableId eliminate = keepRhs ? lhs : rhs;
  if (failed(define(eliminate, getSymbol(keep)))) {
    return failure();
  }
  return keep;
}

/// Declares the flatten pivots `lhs` and `rhs` equal. This requires their forms
/// to have the same shape: the same number of symbols, each derived from its
/// own pivot, with equal extents position by position. The pivots are unified
/// without creating new pivots, and each symbol of `rhs` is then defined as the
/// matching symbol of `lhs`. Fails, leaving the table unchanged, if the shapes
/// differ or the pivots cannot be unified without a new flatten.
LogicalResult IterSymbolTable::mergePivots(VariableId lhs, VariableId rhs) {
  if (lhs == rhs || !isOwn(lhs) || !isOwn(rhs) || !get(lhs).is<FlattenInfo>() ||
      !get(rhs).is<FlattenInfo>()) {
    return failure();
  }
  FailureOr<Radix> lhsRadix =
      getRadix(*this, normalize(get(lhs).as<FlattenInfo>().form));
  FailureOr<Radix> rhsRadix =
      getRadix(*this, normalize(get(rhs).as<FlattenInfo>().form));
  if (failed(lhsRadix) || failed(rhsRadix) ||
      lhsRadix->size() != rhsRadix->size()) {
    return failure();
  }
  for (auto [l, r] : llvm::zip_equal(*lhsRadix, *rhsRadix)) {
    if (get(l.symbol).owner != lhs || get(r.symbol).owner != rhs ||
        !areEqual(l.extent, r.extent)) {
      return failure();
    }
  }
  if (failed(unifyWithoutFlatten(*this, getSymbol(lhs), getSymbol(rhs),
                                 get(lhs).extent))) {
    return failure();
  }
  // Equal pivots decode to equal symbols. define() rejects a definition by
  // symbols of another pivot, so the definitions are set directly.
  for (auto [l, r] : llvm::zip_equal(*lhsRadix, *rhsRadix)) {
    setDefinition(r.symbol, getSymbol(l.symbol));
  }
  return success();
}

/// Sets the definition of `id` unconditionally, skipping the checks of
/// `define`. Only for callers that have established validity themselves.
void IterSymbolTable::setDefinition(VariableId id, PolyExpr definition) {
  save(id);
  get(id).definition = definition;
  normalCache.clear();
}

/// Records the current definition and owner of `id` in the undo log, so that
/// `rollback` can restore them. Called before every mutation of a symbol.
void IterSymbolTable::save(VariableId id) {
  const Symbol &symbol = get(id);
  undoLog.push_back({id, symbol.definition, symbol.owner});
}

/// Captures the current state of the table (symbol count, undo log length,
/// flatten count) for a later `rollback`.
IterSymbolTable::Checkpoint IterSymbolTable::checkpoint() const {
  return Checkpoint{symbols.size(), undoLog.size(), numFlattens};
}

/// Restores the table to the state captured by `checkpoint`: undoes every
/// change to older symbols and drops the symbols created since. Checkpoints
/// nest, but a checkpoint is invalid once an older one has been rolled back.
void IterSymbolTable::rollback(Checkpoint checkpoint) {
  assert(checkpoint.logSize <= undoLog.size() &&
         checkpoint.numSymbols <= symbols.size() &&
         "the checkpoint was already rolled back");
  // Undo the changes to the symbols that existed at the checkpoint, newest
  // first; the symbols created since are dropped.
  while (undoLog.size() > checkpoint.logSize) {
    Undo &undo = undoLog.back();
    if (undo.id - firstId < checkpoint.numSymbols) {
      Symbol &symbol = get(undo.id);
      symbol.definition = undo.definition;
      symbol.owner = undo.owner;
    }
    undoLog.pop_back();
  }
  symbols.erase(symbols.begin() + checkpoint.numSymbols, symbols.end());
  numFlattens = checkpoint.numFlattens;
  normalCache.clear();
}

//===----------------------------------------------------------------------===//
// Forms
//===----------------------------------------------------------------------===//

/// Decomposes `form` into mixed-radix digits. The form must be a sum of terms
/// `c * s` with distinct non-parameter symbols `s` (each appearing linearly,
/// at most one per term) and coefficients `c` that are products of the extents
/// of the faster digits: 1 for the fastest, its extent for the next, and so on.
/// Returns the symbols with their extents, slowest first, or failure if the
/// form is not of that shape.
///
/// Example: with extents a=2, b=3, c=4, the form `12*a + 4*b + c` gives
/// [(a, 2), (b, 3), (c, 4)]: c has coefficient 1, b has the extent of c, and a
/// has the extents of c and b multiplied. `a + b` fails, because no symbol has
/// coefficient 1 and then the extent of that symbol.
FailureOr<Radix> iteration_space::getRadix(IterSymbolTable &table,
                                           PolyExpr form) {
  PolyExpr normal = table.normalize(form);
  if (!normal) {
    return failure();
  }
  PolyExprContext &context = table.getContext();
  // The coefficient of each symbol, in order of first appearance.
  SmallVector<std::pair<VariableId, PolyExpr>> coefficients;
  for (PolyExpr::Term term : normal) {
    std::optional<VariableId> symbol;
    SmallVector<Power> rest;
    for (Power power : term.powers) {
      if (table.isParam(power.variable)) {
        rest.push_back(power);
        continue;
      }
      if (symbol || power.exponent != 1) {
        return failure();
      }
      symbol = power.variable;
    }
    if (!symbol) {
      return failure();
    }
    PolyExpr coefficient = getTerm(context, term.coefficient, rest);
    auto *it = llvm::find_if(
        coefficients, [&](auto &entry) { return entry.first == *symbol; });
    if (it == coefficients.end()) {
      coefficients.emplace_back(*symbol, coefficient);
    } else {
      it->second = it->second.add(coefficient);
    }
  }
  Radix radix;
  PolyExpr current = table.getConstant(1);
  while (!coefficients.empty()) {
    auto *it = llvm::find_if(coefficients, [&](auto &entry) {
      return table.areEqual(entry.second, current);
    });
    if (it == coefficients.end()) {
      return failure();
    }
    PolyExpr extent = table.get(it->first).extent;
    radix.push_back({it->first, extent});
    current = table.normalize(current.multiply(extent));
    coefficients.erase(it);
  }
  std::reverse(radix.begin(), radix.end());
  return radix;
}

/// Returns the number of values the digits of `radix` can encode: the product
/// of their extents.
PolyExpr iteration_space::getRadixExtent(IterSymbolTable &table,
                                         ArrayRef<RadixEntry> radix) {
  PolyExpr extent = table.getConstant(1);
  for (const RadixEntry &entry : radix) {
    extent = extent.multiply(entry.extent);
  }
  return table.normalize(extent);
}

/// The inverse of `getRadix`: builds the polynomial that combines the digits of
/// `radix` (slowest first), giving each the product of the extents of the
/// digits after it as its coefficient.
PolyExpr iteration_space::getForm(IterSymbolTable &table,
                                  ArrayRef<RadixEntry> radix) {
  PolyExpr form = PolyExpr::getZero(table.getContext());
  PolyExpr multiplier = table.getConstant(1);
  for (const RadixEntry &entry : llvm::reverse(radix)) {
    form = form.add(table.getSymbol(entry.symbol).multiply(multiplier));
    multiplier = multiplier.multiply(entry.extent);
  }
  return table.normalize(form);
}

/// Returns the coefficient of variable `id` in `expression`, as a polynomial in
/// the other variables, or nullopt if `id` appears with an exponent other than
/// 1. The result is zero when `id` does not appear.
std::optional<PolyExpr>
iteration_space::getLinearCoefficient(PolyExpr expression, VariableId id) {
  PolyExprContext &context = expression.getContext();
  PolyExpr result = PolyExpr::getZero(context);
  for (PolyExpr::Term term : expression) {
    SmallVector<Power> rest;
    bool found = false;
    for (Power power : term.powers) {
      if (power.variable != id) {
        rest.push_back(power);
        continue;
      }
      if (power.exponent != 1) {
        return std::nullopt;
      }
      found = true;
    }
    if (found) {
      result = result.add(getTerm(context, term.coefficient, rest));
    }
  }
  return result;
}

namespace {
/// A symbol waiting to be distributed by `regroup`. After a split, the
/// remaining part has no symbol when nothing is applied.
struct PendingSymbol {
  std::optional<VariableId> symbol;
  PolyExpr extent;
};
} // namespace

/// Redistributes the digits of `radix` into groups whose extents are `targets`
/// (slowest first): returns one form per target, each a mixed-radix form over
/// symbols of `radix`. A digit that straddles a group boundary is split in two
/// with `refine` (only when `apply` is true; otherwise the symbols are not
/// touched and the returned forms are meaningless, so the call only checks
/// that the regrouping is possible). Fails if a target is not a multiple or
/// divisor of the digit it meets, or if the targets do not consume the digits
/// exactly.
///
/// Example: for the digits [(a, 6), (b, 4)] (the form `4*a + b`) and the
/// targets [3, 8], the fastest group of extent 8 takes all of b and the fast
/// part of a, so a is split as a = 2*a_hi + a_lo with a_hi of extent 3 and
/// a_lo of extent 2. The result is [a_hi, 4*a_lo + b]: the forms of extents 3
/// and 8, and 8*a_hi + (4*a_lo + b) equals the original `4*a + b`.
FailureOr<SmallVector<PolyExpr>>
iteration_space::regroup(IterSymbolTable &table, ArrayRef<RadixEntry> radix,
                         ArrayRef<PolyExpr> targets, bool apply) {
  PolyExpr zero = PolyExpr::getZero(table.getContext());
  PolyExpr one = table.getConstant(1);
  // Fastest first.
  SmallVector<PendingSymbol> pending;
  for (const RadixEntry &entry : llvm::reverse(radix)) {
    pending.push_back({entry.symbol, entry.extent});
  }
  size_t next = 0;
  SmallVector<PolyExpr> forms;
  for (PolyExpr target : llvm::reverse(targets)) {
    PolyExpr form = zero;
    PolyExpr multiplier = one;
    PolyExpr remaining = target;
    while (!table.areEqual(remaining, one)) {
      if (next == pending.size()) {
        return failure();
      }
      PendingSymbol &symbol = pending[next];
      if (PolyExpr quotient = table.divide(remaining, symbol.extent)) {
        // The whole symbol fits.
        if (apply) {
          form = form.add(table.getSymbol(*symbol.symbol).multiply(multiplier));
        }
        multiplier = multiplier.multiply(symbol.extent);
        remaining = quotient;
        ++next;
        continue;
      }
      PolyExpr quotient = table.divide(symbol.extent, remaining);
      if (!quotient) {
        return failure();
      }
      // Split the symbol: its fast part completes the target.
      std::optional<VariableId> high;
      if (!apply && symbol.symbol && !table.isRoot(*symbol.symbol)) {
        // `refine` would reject it.
        return failure();
      }
      if (apply) {
        FailureOr<SmallVector<std::optional<VariableId>>> children =
            table.refine(
                *symbol.symbol, zero,
                {RefineTerm{remaining, quotient}, RefineTerm{one, remaining}});
        if (failed(children)) {
          return failure();
        }
        high = (*children)[0];
        form = form.add(table.getSymbol(*(*children)[1]).multiply(multiplier));
      }
      symbol = PendingSymbol{high, quotient};
      remaining = one;
    }
    forms.push_back(table.normalize(form));
  }
  // A unit digit can only be zero, so it needs no coordinate.
  while (next != pending.size() && table.areEqual(pending[next].extent, one)) {
    ++next;
  }
  if (next != pending.size()) {
    return failure();
  }
  std::reverse(forms.begin(), forms.end());
  return forms;
}

/// Expresses a slice of the value encoded by `radix` as a form over fewer
/// symbols. The slice takes `count` values starting at `start` with step
/// `stride`. Digits that the slice fixes to a single element are refined to
/// constants; digits it walks through become (possibly refined) symbols of the
/// returned form. All extents must be positive constants. Fails if the slice
/// is not aligned with the digits. With `apply` false nothing is refined and
/// the call only checks feasibility.
///
/// Example: for the digits [(a, 4), (b, 8)] (the form `8*a + b`) and the slice
/// start=8, stride=1, count=8, the slice covers values 8..15. The fastest
/// digit b is walked completely, so it stays in the form; the slowest digit a
/// is fixed to 1. The result is `b`.
FailureOr<PolyExpr> iteration_space::peel(IterSymbolTable &table,
                                          ArrayRef<RadixEntry> radix,
                                          int64_t start, int64_t stride,
                                          int64_t count, bool apply) {
  PolyExpr form = PolyExpr::getZero(table.getContext());
  PolyExpr multiplier = table.getConstant(1);
  // `refine` rejects a symbol that is not a root, which the dry run must too.
  auto fix = [&](VariableId symbol, int64_t value) -> LogicalResult {
    if (!apply) {
      return success(table.isRoot(symbol));
    }
    return table.refine(symbol, table.getConstant(value), {});
  };
  auto canRefine = [&](VariableId symbol) {
    return apply || table.isRoot(symbol);
  };
  // Fastest first; the slowest symbol takes what remains of the slice.
  for (auto [index, entry] : llvm::enumerate(llvm::reverse(radix))) {
    bool slowest = index + 1 == radix.size();
    std::optional<int64_t> extent =
        table.normalize(entry.extent).getConstantInt64();
    if (!extent || *extent <= 0) {
      // The arithmetic below divides by the extent, and an empty dimension has
      // no element to slice.
      return failure();
    }
    if (count == 1) {
      int64_t value = slowest ? start : start % *extent;
      if (failed(fix(entry.symbol, value))) {
        return failure();
      }
      start /= *extent;
      continue;
    }
    if (slowest) {
      if (start == 0 && stride == 1 &&
          table.areEqual(entry.extent, table.getConstant(count))) {
        form = form.add(table.getSymbol(entry.symbol).multiply(multiplier));
        continue;
      }
      if (!canRefine(entry.symbol)) {
        return failure();
      }
      if (apply) {
        auto children = table.refine(
            entry.symbol, table.getConstant(start),
            {RefineTerm{table.getConstant(stride), table.getConstant(count)}});
        if (failed(children)) {
          return failure();
        }
        form = form.add(table.getSymbol(*(*children)[0]).multiply(multiplier));
      }
      continue;
    }
    if (stride % *extent == 0) {
      // The slice takes one element of this symbol.
      if (failed(fix(entry.symbol, start % *extent))) {
        return failure();
      }
      start /= *extent;
      stride /= *extent;
      continue;
    }
    int64_t steps = *extent / stride;
    if (*extent % stride == 0 && start % *extent < stride &&
        count % steps == 0) {
      // The slice takes every stride-th element of this symbol.
      if (stride == 1) {
        form = form.add(table.getSymbol(entry.symbol).multiply(multiplier));
      } else if (!canRefine(entry.symbol)) {
        return failure();
      } else if (apply) {
        auto children = table.refine(
            entry.symbol, table.getConstant(start % *extent),
            {RefineTerm{table.getConstant(stride), table.getConstant(steps)}});
        if (failed(children)) {
          return failure();
        }
        form = form.add(table.getSymbol(*(*children)[0]).multiply(multiplier));
      }
      multiplier = multiplier.multiply(table.getConstant(steps));
      start /= *extent;
      stride = 1;
      count /= steps;
      continue;
    }
    return failure();
  }
  return table.normalize(form);
}

/// The suffix products of `radix`: the extent of its fastest symbol, of its
/// two fastest symbols, and so on.
static SmallVector<PolyExpr> getSuffixExtents(IterSymbolTable &table,
                                              ArrayRef<RadixEntry> radix) {
  SmallVector<PolyExpr> extents;
  PolyExpr product = table.getConstant(1);
  for (const RadixEntry &entry : llvm::reverse(radix)) {
    product = table.normalize(product.multiply(entry.extent));
    extents.push_back(product);
  }
  return extents;
}

/// Orders `bounds` so that each divides the next, dropping duplicates. Fails
/// if two bounds do not divide each other.
static FailureOr<SmallVector<PolyExpr>>
getDivisorChain(IterSymbolTable &table, ArrayRef<PolyExpr> bounds) {
  SmallVector<PolyExpr> chain;
  for (PolyExpr bound : bounds) {
    auto *position = chain.begin();
    bool duplicate = false;
    for (; position != chain.end(); ++position) {
      if (table.areEqual(bound, *position)) {
        duplicate = true;
        break;
      }
      if (table.divide(*position, bound)) {
        break;
      }
      if (!table.divide(bound, *position)) {
        return failure();
      }
    }
    if (!duplicate) {
      chain.insert(position, bound);
    }
  }
  return chain;
}

/// The pivot that every symbol of the normalized `form` is derived from, if
/// there is one.
static std::optional<VariableId> getOwner(IterSymbolTable &table,
                                          PolyExpr form) {
  std::optional<VariableId> owner;
  for (VariableId id : form.getVariables()) {
    if (table.isParam(id)) {
      continue;
    }
    std::optional<VariableId> symbolOwner = table.get(id).owner;
    if (!symbolOwner || (owner && *owner != *symbolOwner)) {
      return std::nullopt;
    }
    owner = symbolOwner;
  }
  return owner;
}

/// Aliases the single symbols of the forms `lhs` and `rhs`.
static LogicalResult aliasForms(IterSymbolTable &table, PolyExpr lhs,
                                PolyExpr rhs) {
  FailureOr<Radix> lhsRadix = getRadix(table, lhs);
  FailureOr<Radix> rhsRadix = getRadix(table, rhs);
  if (failed(lhsRadix) || failed(rhsRadix) || lhsRadix->size() != 1 ||
      rhsRadix->size() != 1) {
    return failure();
  }
  return table.alias((*lhsRadix)[0].symbol, (*rhsRadix)[0].symbol);
}

/// Makes the forms `lhs` and `rhs` equal by merging their symbols, and returns
/// the common normalized form. `extent` is the extent of the values the forms
/// range over, used if the two have to be tied through new flatten pivots.
/// The first strategy that applies is used:
///  - the forms are already equal: nothing to do;
///  - the symbols of each form are derived from different pivots: merge the
///    pivots;
///  - one form is a single symbol: define it as the other form;
///  - both have the same digit extents: alias the digits one by one;
///  - the suffix extents of both forms make a divisor chain: split both forms
///    along the chain (see `regroup`) and alias the parts;
///  - otherwise: flatten both forms into pivots and alias the pivots.
/// May leave partial changes in the table on failure; callers that need
/// atomicity should use a checkpoint.
///
/// Example of the divisor chain: `6*a + b` (a of extent 2, b of extent 6) and
/// `3*c + d` (c of extent 4, d of extent 3). The suffix extents are 6, 12 and
/// 3, 12, which form the chain 3, 6, 12. Splitting b = 3*b_hi + b_lo and
/// c = 2*c_hi + c_lo gives the digits [a(2), b_hi(2), b_lo(3)] and
/// [c_hi(2), c_lo(2), d(3)], which are aliased pairwise: a = c_hi,
/// b_hi = c_lo and b_lo = d.
FailureOr<PolyExpr> iteration_space::unify(IterSymbolTable &table, PolyExpr lhs,
                                           PolyExpr rhs, PolyExpr extent) {
  PolyExpr lhsForm = table.normalize(lhs);
  PolyExpr rhsForm = table.normalize(rhs);
  if (!lhsForm || !rhsForm) {
    return failure();
  }
  if (table.areEqual(lhsForm, rhsForm)) {
    return lhsForm;
  }
  // Forms decoded from two pivots are equal when the pivots are.
  std::optional<VariableId> lhsOwner = getOwner(table, lhsForm);
  std::optional<VariableId> rhsOwner = getOwner(table, rhsForm);
  if (lhsOwner && rhsOwner && *lhsOwner != *rhsOwner) {
    IterSymbolTable::Checkpoint checkpoint = table.checkpoint();
    if (succeeded(table.mergePivots(*lhsOwner, *rhsOwner)) &&
        table.areEqual(lhsForm, rhsForm)) {
      return table.normalize(lhsForm);
    }
    table.rollback(checkpoint);
  }
  FailureOr<Radix> lhsRadix = getRadix(table, lhsForm);
  FailureOr<Radix> rhsRadix = getRadix(table, rhsForm);
  if (failed(lhsRadix) || failed(rhsRadix) || lhsRadix->empty() ||
      rhsRadix->empty()) {
    return failure();
  }
  if (lhsRadix->size() == 1 && rhsRadix->size() == 1) {
    FailureOr<VariableId> kept =
        table.alias((*lhsRadix)[0].symbol, (*rhsRadix)[0].symbol);
    if (failed(kept)) {
      return failure();
    }
    return table.getSymbol(*kept);
  }
  if (rhsRadix->size() == 1) {
    if (failed(table.define((*rhsRadix)[0].symbol, lhsForm))) {
      return failure();
    }
    return table.normalize(lhsForm);
  }
  if (lhsRadix->size() == 1) {
    if (failed(table.define((*lhsRadix)[0].symbol, rhsForm))) {
      return failure();
    }
    return table.normalize(rhsForm);
  }
  auto sameExtents = [&] {
    if (lhsRadix->size() != rhsRadix->size()) {
      return false;
    }
    for (auto [l, r] : llvm::zip_equal(*lhsRadix, *rhsRadix)) {
      if (!table.areEqual(l.extent, r.extent)) {
        return false;
      }
    }
    return true;
  };
  if (sameExtents()) {
    for (auto [l, r] : llvm::zip_equal(*lhsRadix, *rhsRadix)) {
      // An earlier pair may have eliminated one of the symbols, so alias what
      // they stand for now.
      PolyExpr lhsDigit = table.normalize(table.getSymbol(l.symbol));
      PolyExpr rhsDigit = table.normalize(table.getSymbol(r.symbol));
      if (lhsDigit == rhsDigit) {
        continue;
      }
      if (failed(aliasForms(table, lhsDigit, rhsDigit))) {
        return failure();
      }
    }
    return table.normalize(lhsForm);
  }
  // Both radices must encode exactly `extent` values; otherwise the parts
  // below would alias digits that one of the forms cannot represent.
  if (!table.areEqual(getRadixExtent(table, *lhsRadix), extent) ||
      !table.areEqual(getRadixExtent(table, *rhsRadix), extent)) {
    return failure();
  }
  // Common refinement: when the suffix extents of both radices form a chain,
  // split both to the chain and alias the parts.
  SmallVector<PolyExpr> bounds = getSuffixExtents(table, *lhsRadix);
  llvm::append_range(bounds, getSuffixExtents(table, *rhsRadix));
  FailureOr<SmallVector<PolyExpr>> chain = getDivisorChain(table, bounds);
  if (succeeded(chain)) {
    SmallVector<PolyExpr> targets;
    targets.push_back(chain->front());
    for (size_t i = 1; i < chain->size(); ++i) {
      targets.push_back(table.divide((*chain)[i], (*chain)[i - 1]));
    }
    std::reverse(targets.begin(), targets.end());
    FailureOr<SmallVector<PolyExpr>> lhsParts =
        regroup(table, *lhsRadix, targets, /*apply=*/true);
    FailureOr<SmallVector<PolyExpr>> rhsParts =
        regroup(table, *rhsRadix, targets, /*apply=*/true);
    if (failed(lhsParts) || failed(rhsParts)) {
      return failure();
    }
    for (auto [l, r] : llvm::zip_equal(*lhsParts, *rhsParts)) {
      if (table.areEqual(l, r)) {
        continue;
      }
      if (failed(aliasForms(table, l, r))) {
        return failure();
      }
    }
    return table.normalize(lhsForm);
  }
  FailureOr<VariableId> lhsPivot = table.flatten(lhsForm, extent);
  if (failed(lhsPivot)) {
    return failure();
  }
  FailureOr<VariableId> rhsPivot = table.flatten(rhsForm, extent);
  if (failed(rhsPivot)) {
    return failure();
  }
  FailureOr<VariableId> kept = table.alias(*lhsPivot, *rhsPivot);
  if (failed(kept)) {
    return failure();
  }
  return table.getSymbol(*kept);
}

/// Like `unify`, but atomic and never creating flatten pivots: if unification
/// fails or would need a new pivot, the table is rolled back and failure is
/// returned.
FailureOr<PolyExpr> iteration_space::unifyWithoutFlatten(IterSymbolTable &table,
                                                         PolyExpr lhs,
                                                         PolyExpr rhs,
                                                         PolyExpr extent) {
  IterSymbolTable::Checkpoint checkpoint = table.checkpoint();
  FailureOr<PolyExpr> form = unify(table, lhs, rhs, extent);
  if (failed(form) || table.getNumFlattens() != checkpoint.numFlattens) {
    table.rollback(checkpoint);
    return failure();
  }
  return form;
}

/// Constrains `form` (a mixed-radix form of extent `extent`) to equal `value`
/// by defining a symbol: the form's single symbol if it has one, otherwise a
/// new flatten pivot over the form. A zero form always succeeds.
LogicalResult iteration_space::bindForm(IterSymbolTable &table, PolyExpr form,
                                        PolyExpr extent, PolyExpr value) {
  PolyExpr normal = table.normalize(form);
  if (!normal) {
    return failure();
  }
  if (normal.isZero()) {
    return success();
  }
  FailureOr<Radix> radix = getRadix(table, normal);
  if (failed(radix)) {
    return failure();
  }
  if (radix->size() == 1) {
    return table.define((*radix)[0].symbol, value);
  }
  FailureOr<VariableId> pivot = table.flatten(normal, extent);
  if (failed(pivot)) {
    return failure();
  }
  return table.define(*pivot, value);
}
