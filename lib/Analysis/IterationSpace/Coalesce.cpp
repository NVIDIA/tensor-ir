// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/// The coalesce phase of the iteration space analysis.
///
/// Merges two space symbols v1 (outer) and v2 (inner, extent e2) of a piece
/// into one symbol w of extent e1 * e2 when every polynomial of the piece (the
/// coordinates of its stores and loads, its domains and scopes, and its copies
/// of flatten values and index coordinates) contains
/// them only as e2 * v1 + v2. Then w = e2 * v1 + v2 replaces them, and no
/// division is needed. Only symbols of the same status merge: both
/// distributed or both block-local, and iterated by the same stores.
///
/// The boundary phase makes each run of dimensions that are contiguous in
/// memory a single coordinate, which is what lets this phase merge the
/// symbols that iterate it.

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallBitVector.h"

#include "Internal.h"

using namespace mlir;
using namespace mlir::nv_tensor_ir;
using namespace mlir::nv_tensor_ir::iteration_space;

/// Applies `function` to every polynomial of `piece`, except the result
/// forms of reduce scopes, to which `reduceResult` is applied when given. A
/// reduce result is only used for the symbols it depends on, so it does not
/// constrain which symbols merge.
static void
mapPiece(DraftPiece &piece, llvm::function_ref<PolyExpr(PolyExpr)> function,
         llvm::function_ref<PolyExpr(PolyExpr)> reduceResult = nullptr) {
  auto map = [&](PolyExpr &poly) { poly = function(poly); };
  for (DraftStore &store : piece.stores) {
    forEachStorePoly(store, map, /*withScopeResults=*/false);
    for (ScopeDim &scope : store.scopes) {
      if (isa<MatmulOp>(scope.op)) {
        forEachPoly(scope.result, map);
      } else if (reduceResult) {
        for (PolyExpr &poly : scope.result) {
          poly = reduceResult(poly);
        }
      }
    }
  }
  for (DraftPiece::Flatten &flatten : piece.flattens) {
    map(flatten.value);
    map(flatten.form);
  }
  for (DraftPiece::Indirect &indirect : piece.indirects) {
    forEachPoly(indirect.coord, map);
  }
}

/// The coefficients of `outer` and `inner` in `poly` when the polynomial
/// contains them only as `extent * outer + inner`, times the returned
/// coefficient of `inner`.
static std::optional<PolyExpr>
getRunCoefficient(IterSymbolTable &table, PolyExpr poly, VariableId outer,
                  VariableId inner, PolyExpr extent) {
  std::optional<PolyExpr> outerCoefficient = getLinearCoefficient(poly, outer);
  std::optional<PolyExpr> innerCoefficient = getLinearCoefficient(poly, inner);
  if (!outerCoefficient || !innerCoefficient ||
      llvm::is_contained(outerCoefficient->getVariables(), inner) ||
      llvm::is_contained(innerCoefficient->getVariables(), outer) ||
      !table.areEqual(*outerCoefficient, innerCoefficient->multiply(extent))) {
    return std::nullopt;
  }
  return innerCoefficient;
}

/// Replaces both `outer` and `inner` with `run` in `poly`. Only the symbols of
/// the result are meaningful.
static PolyExpr substitute(IterSymbolTable &table, PolyExpr poly,
                           VariableId outer, VariableId inner, PolyExpr run) {
  PolyExpr result = table.getConstant(0);
  for (PolyExpr::Term term : poly) {
    PolyExpr product =
        PolyExpr::getConstant(table.getContext(), term.coefficient);
    for (Power power : term.powers) {
      bool merged = power.variable == outer || power.variable == inner;
      PolyExpr factor = merged ? run : table.getSymbol(power.variable);
      for (Exponent i = 0; i < power.exponent; ++i) {
        product = product.multiply(factor);
      }
    }
    result = result.add(product);
  }
  return table.normalize(result);
}

/// Merges the symbols of one piece.
static void coalesce(IterSymbolTable &table, DraftPiece &piece) {
  // Which stores iterate each space symbol.
  llvm::DenseMap<VariableId, llvm::SmallBitVector> iteratedBy;
  for (VariableId id : piece.space) {
    iteratedBy[id] = llvm::SmallBitVector(piece.stores.size());
  }
  for (auto [index, store] : llvm::enumerate(piece.stores)) {
    for (PolyExpr form : store.domain) {
      FailureOr<SmallVector<VariableId>> symbols =
          getIteratedSymbols(table, form);
      if (failed(symbols)) {
        continue;
      }
      for (VariableId id : *symbols) {
        if (iteratedBy.count(id)) {
          iteratedBy[id].set(index);
        }
      }
    }
  }
  auto sameStatus = [&](VariableId lhs, VariableId rhs) {
    return piece.blockLocal.contains(lhs) == piece.blockLocal.contains(rhs) &&
           iteratedBy[lhs] == iteratedBy[rhs];
  };

  bool merged = true;
  while (merged) {
    merged = false;
    SmallVector<PolyExpr> polys;
    mapPiece(piece, [&](PolyExpr poly) {
      polys.push_back(poly);
      return poly;
    });
    for (VariableId outer : piece.space) {
      for (VariableId inner : piece.space) {
        if (outer == inner || !sameStatus(outer, inner)) {
          continue;
        }
        PolyExpr innerExtent = table.get(inner).extent;
        if (!llvm::all_of(polys, [&](PolyExpr poly) {
              return getRunCoefficient(table, poly, outer, inner, innerExtent)
                  .has_value();
            })) {
          continue;
        }
        PolyExpr extent =
            table.normalize(table.get(outer).extent.multiply(innerExtent));
        VariableId run = table.create(CoalescedInfo{outer, inner}, extent);
        PolyExpr runSymbol = table.getSymbol(run);
        // Replaces `extent * outer + inner` by the run.
        auto rewrite = [&](PolyExpr poly, PolyExpr coefficient) {
          PolyExpr scaled = coefficient.multiply(innerExtent);
          return table.normalize(
              poly.subtract(scaled.multiply(table.getSymbol(outer)))
                  .subtract(coefficient.multiply(table.getSymbol(inner)))
                  .add(coefficient.multiply(runSymbol)));
        };
        mapPiece(
            piece,
            [&](PolyExpr poly) {
              return rewrite(poly, *getRunCoefficient(table, poly, outer, inner,
                                                      innerExtent));
            },
            [&](PolyExpr poly) {
              // The coordinates of a reduce result are not among the
              // polynomials checked above: rewrite them exactly when they
              // have the form of a run, and otherwise keep the symbols only.
              std::optional<PolyExpr> coefficient =
                  getRunCoefficient(table, poly, outer, inner, innerExtent);
              return coefficient
                         ? rewrite(poly, *coefficient)
                         : substitute(table, poly, outer, inner, runSymbol);
            });
        // The run takes the place of the outer symbol.
        auto replace = [&](SmallVectorImpl<VariableId> &symbols) {
          auto *it = llvm::find(symbols, outer);
          if (it == symbols.end()) {
            return;
          }
          *it = run;
          auto *innerIt = llvm::find(symbols, inner);
          if (innerIt != symbols.end()) {
            symbols.erase(innerIt);
          }
        };
        replace(piece.space);
        for (SmallVector<VariableId> &writeOnce : piece.writeOnce) {
          replace(writeOnce);
        }
        if (piece.blockLocal.contains(outer)) {
          piece.blockLocal.erase(outer);
          piece.blockLocal.erase(inner);
          piece.blockLocal.insert(run);
        }
        iteratedBy[run] = iteratedBy[outer];
        merged = true;
        break;
      }
      if (merged) {
        break;
      }
    }
  }
}

LogicalResult iteration_space::runCoalesce(AnalysisState &state) {
  for (DraftGroup &group : state.groups) {
    for (DraftPiece &piece : group.pieces) {
      coalesce(state.table, piece);
    }
  }
  return success();
}
