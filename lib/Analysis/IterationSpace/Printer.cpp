// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/// The printer of the iteration space analysis: the state after each phase,
/// for the test pass, and the result.

#include "mlir/IR/AsmState.h"

#include "llvm/ADT/STLExtras.h"

#include "Internal.h"

using namespace mlir;
using namespace mlir::nv_tensor_ir;
using namespace mlir::nv_tensor_ir::iteration_space;

/// Prints how a store combines with memory: `store`, or `scatter` with the
/// combiner of the scatter, and the destination when it has several.
static void printStoreKind(raw_ostream &os, StoreKind kind, Operation *op,
                           unsigned operand) {
  if (kind == StoreKind::Write) {
    os << "store ";
    return;
  }
  auto scatter = cast<ScatterOp>(op);
  os << "scatter " << stringifyScatterCombiner(scatter.getCombiner()) << " ";
  if (scatter.getNumDests() > 1) {
    os << "#" << operand << " ";
  }
}

namespace {

/// Prints the state of an analysis.
class Printer {
public:
  Printer(AnalysisState &state, raw_ostream &os)
      : state(state), os(os), asmState(state.boundary.op) {}

  void printBoundary();
  void printPropagate();
  void printFinalize();
  void printMerge();
  /// Prints the groups after the simplify phase.
  void printSimplify();
  /// Prints the pieces of the groups after the partition or coalesce phase.
  void printPieces(StringRef title);
  void printResult(const IterationSpaceAnalysis &analysis);

private:
  void printValue(Value value) { value.printAsOperand(os, asmState); }
  /// Prints `arg<n>` for a boundary argument, the value name otherwise.
  void printTensor(Value value);
  void printShape(Type type);
  /// Prints a variable: `s<n>` for a symbol of the table, and the value it
  /// stands for for a param of the oracle.
  void printVariable(VariableId id);
  void printExpr(PolyExpr expression);
  void printExprs(ArrayRef<PolyExpr> expressions);
  void printGuards(ArrayRef<Guard> guards);
  void printConditions(ArrayRef<Condition> conditions);
  /// Prints the space of a group or a piece, with its block-local symbols.
  void printSpace(ArrayRef<VariableId> space,
                  const llvm::SmallDenseSet<VariableId, 4> &blockLocal);
  void printFlatten(VariableId pivot, PolyExpr value, PolyExpr form,
                    StringRef indent);
  void printIndirect(VariableId symbol, ArrayRef<PolyExpr> coord,
                     StringRef indent);
  /// Prints the stores of a group or a piece with their loads and scopes.
  void printStores(ArrayRef<DraftStore> stores,
                   ArrayRef<SmallVector<VariableId>> writeOnce,
                   StringRef indent);
  void printSymbols();
  void printInstance(const ValueInstance &instance, StringRef indent);
  void printLoads(ArrayRef<DraftAccess> loads, StringRef indent);
  void printStore(const DraftStore &store);
  void printScope(const ReduceScope &scope);
  /// Prints where an access of `piece` is evaluated: ` in S<n>`, with the
  /// segment when the scope has several.
  void printPlace(const Piece &piece, int scope, int segment);
  void printParam(const Param &param);

  AnalysisState &state;
  raw_ostream &os;
  AsmState asmState;
};

} // namespace

void Printer::printTensor(Value value) {
  if (std::optional<unsigned> index = state.getArgumentIndex(value)) {
    os << "arg" << *index;
    return;
  }
  printValue(value);
}

void Printer::printShape(Type type) {
  auto tensor = dyn_cast<RankedTensorType>(type);
  if (!tensor) {
    os << type;
    return;
  }
  if (tensor.getRank() == 0) {
    os << "scalar";
    return;
  }
  llvm::interleave(
      tensor.getShape(), os,
      [&](int64_t extent) {
        if (ShapedType::isDynamic(extent)) {
          os << "?";
        } else {
          os << extent;
        }
      },
      "x");
}

void Printer::printBoundary() {
  os << "boundary @" << state.getName() << "\n";
  for (auto [index, argument] : llvm::enumerate(state.boundary.arguments)) {
    os << "  arg " << index << ": ";
    printShape(argument.getType());
    Value view = state.argumentViews[index];
    if (view != argument) {
      os << " as ";
      printShape(view.getType());
    }
    os << " strides ";
    printExprs(state.argumentStrides[index]);
    os << "\n";
  }
  for (auto [index, result] : llvm::enumerate(state.boundary.results)) {
    os << "  result " << index << ": ";
    printShape(result.getType());
    Value view = state.resultViews[index];
    if (view != result) {
      os << " as ";
      printShape(view.getType());
    }
    os << " strides ";
    printExprs(state.resultStrides[index]);
    os << " (";
    printValue(view);
    os << ")\n";
  }
}

void Printer::printVariable(VariableId id) {
  IterSymbolTable &table = state.table;
  if (table.isOwn(id)) {
    os << "s" << id - table.getFirstId();
    return;
  }
  const ShapeOracle::Symbol &symbol = state.oracle.getSymbols()[id];
  printTensor(symbol.value);
  if (symbol.dim) {
    os << ".d" << *symbol.dim;
  }
}

void Printer::printExpr(PolyExpr expression) {
  if (!expression) {
    os << "<invalid>";
    return;
  }
  expression = state.table.normalize(expression);
  if (expression.isZero()) {
    os << "0";
    return;
  }
  bool first = true;
  for (PolyExpr::Term term : expression) {
    llvm::DynamicAPInt coefficient = term.coefficient;
    if (coefficient < 0) {
      os << (first ? "-" : " - ");
      coefficient = -coefficient;
    } else if (!first) {
      os << " + ";
    }
    first = false;
    bool unit = coefficient == 1 && !term.powers.empty();
    if (!unit) {
      os << coefficient;
    }
    for (auto [index, power] : llvm::enumerate(term.powers)) {
      if (!unit || index > 0) {
        os << "*";
      }
      printVariable(power.variable);
      if (power.exponent > 1) {
        os << "^" << power.exponent;
      }
    }
  }
}

void Printer::printExprs(ArrayRef<PolyExpr> expressions) {
  os << "[";
  llvm::interleaveComma(expressions, os,
                        [&](PolyExpr expression) { printExpr(expression); });
  os << "]";
}

void Printer::printGuards(ArrayRef<Guard> guards) {
  for (const Guard &guard : guards) {
    os << (guard.negated ? " unless " : " if ");
    llvm::interleave(
        guard.intervals, os,
        [&](const Interval &interval) {
          printExpr(interval.low);
          os << " <= ";
          printExpr(interval.expr);
          os << " < ";
          printExpr(interval.high);
        },
        " and ");
  }
}

void Printer::printConditions(ArrayRef<Condition> conditions) {
  for (const Condition &condition : conditions) {
    os << (condition.negated ? " unless " : " if ");
    llvm::interleave(
        condition.terms, os,
        [&](PolyExpr term) {
          printExpr(term);
          os << " >= 0";
        },
        " and ");
  }
}

void Printer::printSymbols() {
  IterSymbolTable &table = state.table;
  for (size_t index = 0; index < table.size(); ++index) {
    VariableId id = table.getFirstId() + index;
    const Symbol &symbol = table.get(id);
    os << "  ";
    printVariable(id);
    switch (symbol.getKind()) {
    case SymbolKind::Input: {
      const auto &input = symbol.as<InputInfo>();
      os << " input arg" << *state.getArgumentIndex(input.value) << "["
         << input.dim << "]";
      break;
    }
    case SymbolKind::Free: {
      const auto &free = symbol.as<FreeInfo>();
      os << " free ";
      printValue(free.value);
      os << "[" << free.dim << "]";
      break;
    }
    case SymbolKind::Refined:
      os << " refined of ";
      printVariable(symbol.as<RefinedInfo>().parent);
      break;
    case SymbolKind::Flatten:
      os << " flatten of ";
      printExpr(symbol.as<FlattenInfo>().form);
      break;
    case SymbolKind::Indirect: {
      const auto &indirect = symbol.as<IndirectInfo>();
      os << " indirect ";
      printTensor(indirect.indices);
      printExprs(indirect.indexCoord);
      os << (indirect.mode == OutOfRange::Clamp   ? " clamp"
             : indirect.mode == OutOfRange::Guard ? " guard"
                                                  : " unchecked");
      break;
    }
    case SymbolKind::Param: {
      if (const auto *stride = std::get_if<StrideParam>(&symbol.info)) {
        os << " param stride ";
        printTensor(stride->tensor);
        os << "[" << stride->dim << "]\n";
        continue;
      }
      const auto &clamped = symbol.as<ClampedStartParam>();
      os << " param clamp(";
      printExpr(clamped.value);
      os << ", 0, ";
      printExpr(clamped.high);
      os << ")\n";
      continue;
    }
    case SymbolKind::Coalesced: {
      const auto &coalesced = symbol.as<CoalescedInfo>();
      os << " coalesced of ";
      printVariable(coalesced.outer);
      os << ", ";
      printVariable(coalesced.inner);
      break;
    }
    case SymbolKind::Cut: {
      const auto &cut = symbol.as<CutInfo>();
      os << " cut of ";
      printVariable(cut.original);
      os << " at ";
      printExpr(cut.offset);
      break;
    }
    }
    os << " : ";
    printExpr(symbol.extent);
    if (symbol.definition) {
      os << " := ";
      printExpr(table.getSymbol(id));
    }
    if (symbol.owner) {
      os << " derived from ";
      printVariable(*symbol.owner);
    }
    os << "\n";
  }
}

void Printer::printInstance(const ValueInstance &instance, StringRef indent) {
  printExprs(instance.dims);
  os << "\n";
  for (const DraftAccess &access : instance.accesses) {
    os << indent;
    os << (state.getArgumentIndex(access.tensor) ? "load " : "iota ");
    printTensor(access.tensor);
    os << " ";
    printExprs(access.coords);
    printGuards(access.guards);
    os << "\n";
  }
  for (const ScopeDim &scope : instance.scopes) {
    os << indent << "scope ";
    printValue(scope.op->getResult(0));
    os << "[" << scope.dim << "] ";
    printExpr(scope.form);
    printGuards(scope.guards);
    os << "\n";
  }
  if (const ScatterInstance *scatter = instance.scatter.get()) {
    os << indent << "scatter ";
    printExprs(scatter->storeCoords);
    printGuards(scatter->storeGuards);
    os << " over ";
    printInstance(scatter->windows, (indent + "  ").str());
    os << indent << "  block-local ";
    printExprs(scatter->blockLocal);
    os << "\n";
  }
}

void Printer::printLoads(ArrayRef<DraftAccess> loads, StringRef indent) {
  for (const DraftAccess &access : loads) {
    os << indent << (state.getArgumentIndex(access.tensor) ? "load " : "iota ");
    printTensor(access.tensor);
    os << " ";
    printExprs(access.coords);
    printGuards(access.guards);
    os << "\n";
  }
}

void Printer::printStore(const DraftStore &store) {
  os << "  result " << store.resultIndex << " ";
  printStoreKind(os, store.kind, store.scatter, store.scatterOperand);
  printExprs(store.coords);
  printGuards(store.guards);
  if (store.mayConflict) {
    os << " may conflict";
  }
  os << " domain [";
  FailureOr<SmallVector<VariableId>> domain =
      getDomainSymbols(state.table, store);
  if (succeeded(domain)) {
    llvm::interleaveComma(*domain, os, [&](VariableId id) {
      printVariable(id);
      os << " : ";
      printExpr(state.table.get(id).extent);
    });
  }
  os << "]";
  if (!store.blockLocal.empty()) {
    os << " block-local ";
    printExprs(store.blockLocal);
  }
  os << "\n";
  printLoads(store.loads, "    ");
  for (const ScopeDim &scope : store.scopes) {
    os << "    scope ";
    printValue(scope.op->getResult(0));
    os << "[" << scope.dim << "] ";
    printExpr(scope.form);
    printGuards(scope.guards);
    os << "\n";
  }
}

void Printer::printFinalize() {
  os << "finalize @" << state.getName() << "\n";
  for (ArrayRef<DraftStore> stores : state.stores) {
    for (const DraftStore &store : stores) {
      printStore(store);
    }
  }
}

void Printer::printMerge() {
  os << "merge @" << state.getName() << "\n";
  for (auto [index, group] : llvm::enumerate(state.groups)) {
    os << "  group " << index << ": results [";
    llvm::interleaveComma(group.results, os);
    os << "] space [";
    llvm::interleaveComma(group.space, os, [&](VariableId id) {
      printVariable(id);
      os << " : ";
      printExpr(state.table.get(id).extent);
    });
    os << "]";
    if (!group.blockLocal.empty()) {
      os << " block-local [";
      llvm::interleaveComma(
          llvm::make_filter_range(
              group.space,
              [&](VariableId id) { return group.blockLocal.contains(id); }),
          os, [&](VariableId id) { printVariable(id); });
      os << "]";
    }
    os << "\n";
    for (auto [store, writeOnce] :
         llvm::zip_equal(group.stores, group.writeOnce)) {
      os << "    result " << store.resultIndex << " ";
      printExprs(store.coords);
      if (!writeOnce.empty()) {
        os << " once where ";
        llvm::interleave(
            writeOnce, os,
            [&](VariableId id) {
              printVariable(id);
              os << " = 0";
            },
            " and ");
      }
      os << "\n";
    }
  }
}

void Printer::printSpace(ArrayRef<VariableId> space,
                         const llvm::SmallDenseSet<VariableId, 4> &blockLocal) {
  os << "space [";
  llvm::interleaveComma(space, os, [&](VariableId id) {
    printVariable(id);
    os << " : ";
    printExpr(state.table.get(id).extent);
  });
  os << "]";
  if (!blockLocal.empty()) {
    os << " block-local [";
    llvm::interleaveComma(
        llvm::make_filter_range(
            space, [&](VariableId id) { return blockLocal.contains(id); }),
        os, [&](VariableId id) { printVariable(id); });
    os << "]";
  }
  os << "\n";
}

void Printer::printFlatten(VariableId pivot, PolyExpr value, PolyExpr form,
                           StringRef indent) {
  os << indent << "flatten ";
  printVariable(pivot);
  os << " decodes ";
  printExpr(form);
  os << " from ";
  printExpr(value);
  os << "\n";
}

void Printer::printIndirect(VariableId id, ArrayRef<PolyExpr> coord,
                            StringRef indent) {
  const Symbol &symbol = state.table.get(id);
  os << indent << "indirect ";
  printVariable(id);
  os << " = ";
  printTensor(symbol.as<IndirectInfo>().indices);
  printExprs(coord);
  os << " : ";
  printExpr(symbol.extent);
  os << "\n";
}

void Printer::printStores(ArrayRef<DraftStore> stores,
                          ArrayRef<SmallVector<VariableId>> writeOnceSymbols,
                          StringRef indent) {
  for (auto [store, writeOnce] : llvm::zip_equal(stores, writeOnceSymbols)) {
    os << indent << "result " << store.resultIndex << " ";
    printStoreKind(os, store.kind, store.scatter, store.scatterOperand);
    printExprs(store.coords);
    printConditions(store.conditions);
    if (store.mayConflict) {
      os << " may conflict";
    }
    if (!writeOnce.empty()) {
      os << " once where ";
      llvm::interleave(
          writeOnce, os,
          [&](VariableId id) {
            printVariable(id);
            os << " = 0";
          },
          " and ");
    }
    os << "\n";
    for (const DraftAccess &load : store.loads) {
      os << indent << "  "
         << (state.getArgumentIndex(load.tensor) ? "load " : "iota ");
      printTensor(load.tensor);
      os << " ";
      printExprs(load.coords);
      printConditions(load.conditions);
      os << "\n";
    }
    for (const ScopeDim &scope : store.scopes) {
      os << indent << "  scope ";
      printValue(scope.op->getResult(0));
      os << "[" << scope.dim << "] ";
      printExpr(scope.offset ? scope.form.add(scope.offset) : scope.form);
      if (scope.segment != 0) {
        os << " segment " << scope.segment;
      }
      printConditions(scope.conditions);
      os << "\n";
    }
  }
}

void Printer::printSimplify() {
  os << "simplify @" << state.getName() << "\n";
  IterSymbolTable &table = state.table;
  for (auto [index, group] : llvm::enumerate(state.groups)) {
    os << "  group " << index << ": results [";
    llvm::interleaveComma(group.results, os);
    os << "] ";
    printSpace(group.space, group.blockLocal);
    SmallVector<PolyExpr> polys;
    for (const DraftStore &store : group.stores) {
      forEachStorePoly(store, [&](PolyExpr poly) { polys.push_back(poly); });
    }
    Dependencies dependencies = getDependencies(table, polys);
    for (VariableId pivot : dependencies.flattens) {
      printFlatten(pivot, table.getSymbol(pivot),
                   table.get(pivot).as<FlattenInfo>().form, "    ");
    }
    for (VariableId indirect : dependencies.indirects) {
      printIndirect(indirect, table.get(indirect).as<IndirectInfo>().indexCoord,
                    "    ");
    }
    printStores(group.stores, group.writeOnce, "    ");
  }
}

void Printer::printPieces(StringRef title) {
  os << title << " @" << state.getName() << "\n";
  for (auto [index, group] : llvm::enumerate(state.groups)) {
    os << "  group " << index << ": results [";
    llvm::interleaveComma(group.results, os);
    os << "]\n";
    for (auto [pieceIndex, piece] : llvm::enumerate(group.pieces)) {
      os << "    piece " << pieceIndex << ": ";
      printSpace(piece.space, piece.blockLocal);
      for (const DraftPiece::Flatten &flatten : piece.flattens) {
        printFlatten(flatten.pivot, flatten.value, flatten.form, "      ");
      }
      for (const DraftPiece::Indirect &indirect : piece.indirects) {
        printIndirect(indirect.symbol, indirect.coord, "      ");
      }
      printStores(piece.stores, piece.writeOnce, "      ");
    }
  }
}

void Printer::printPropagate() {
  os << "propagate @" << state.getName() << "\n";
  printSymbols();
  for (auto [index, instance] : llvm::enumerate(state.results)) {
    os << "  result " << index << ": ";
    printInstance(instance, "    ");
  }
  for (const IndexSource &source : state.indexSources) {
    os << "  index ";
    printValue(source.op->getResult(0));
    os << "\n";
    for (const DraftAccess &access : source.accesses) {
      os << "    load ";
      printTensor(access.tensor);
      os << " ";
      printExprs(access.coords);
      os << "\n";
    }
  }
}

void iteration_space::printPhase(AnalysisState &state, Phase phase,
                                 raw_ostream &os) {
  Printer printer(state, os);
  switch (phase) {
  case Phase::Boundary:
    printer.printBoundary();
    return;
  case Phase::Propagate:
    printer.printPropagate();
    return;
  case Phase::Finalize:
    printer.printFinalize();
    return;
  case Phase::Merge:
    printer.printMerge();
    return;
  case Phase::Simplify:
    printer.printSimplify();
    return;
  case Phase::Partition:
    printer.printPieces("partition");
    return;
  case Phase::Coalesce:
    printer.printPieces("coalesce");
    return;
  }
}

void Printer::printParam(const Param &param) {
  os << "  param ";
  printVariable(param.symbol);
  switch (param.kind) {
  case ParamKind::Oracle:
    break;
  case ParamKind::Stride:
    os << " = stride ";
    printTensor(param.value);
    os << "[" << *param.dim << "]";
    break;
  case ParamKind::ClampedStart:
    os << " = clamp(";
    printExpr(param.clampedValue);
    os << ", 0, ";
    printExpr(param.clampHigh);
    os << ")";
    break;
  }
  os << "\n";
}

void Printer::printScope(const ReduceScope &scope) {
  os << "scope ";
  printValue(scope.op->getResult(0));
  for (auto [index, segment] : llvm::enumerate(scope.segments)) {
    os << (index == 0 ? " [" : " | [");
    llvm::interleaveComma(segment.symbols, os, [&](const SpaceSymbol &symbol) {
      printVariable(symbol.symbol);
      os << " : ";
      printExpr(symbol.extent);
    });
    os << "]";
    if (scope.segments.size() > 1) {
      os << " at [";
      llvm::interleaveComma(segment.dims, os,
                            [&](PolyExpr coord) { printExpr(coord); });
      os << "]";
    }
  }
}

void Printer::printPlace(const Piece &piece, int scope, int segment) {
  if (scope < 0) {
    return;
  }
  os << " in S" << scope;
  if (piece.scopes[scope].segments.size() > 1) {
    os << "." << segment;
  }
}

void Printer::printResult(const IterationSpaceAnalysis &analysis) {
  os << "result @" << state.getName() << "\n";
  for (const Param &param : analysis.getParams()) {
    printParam(param);
  }
  for (auto [index, group] : llvm::enumerate(analysis.getGroups())) {
    os << "  group " << index << ": results [";
    llvm::interleaveComma(group.results, os);
    os << "]\n";
    for (auto [pieceIndex, piece] : llvm::enumerate(group.pieces)) {
      os << "    piece " << pieceIndex << ": space [";
      llvm::interleaveComma(piece.space, os, [&](const SpaceSymbol &symbol) {
        printVariable(symbol.symbol);
        os << " : ";
        printExpr(symbol.extent);
      });
      os << "]";
      if (!piece.blockLocal.empty()) {
        os << " block-local [";
        llvm::interleaveComma(
            llvm::make_filter_range(piece.space,
                                    [&](const SpaceSymbol &symbol) {
                                      return piece.blockLocal.contains(
                                          symbol.symbol);
                                    }),
            os,
            [&](const SpaceSymbol &symbol) { printVariable(symbol.symbol); });
        os << "]";
      }
      os << "\n";
      for (auto [scopeIndex, scope] : llvm::enumerate(piece.scopes)) {
        os << "      S" << scopeIndex << " = ";
        printScope(scope);
        if (scope.parentScope >= 0) {
          printPlace(piece, scope.parentScope, scope.parentSegment);
        }
        os << " result ";
        printExprs(scope.resultCoords);
        os << "\n";
      }
      for (const IndirectSymbol &indirect : piece.indirect) {
        os << "      indirect ";
        printVariable(indirect.symbol);
        os << " = ";
        printTensor(indirect.indices);
        printExprs(indirect.coord);
        os << " : ";
        printExpr(indirect.extent);
        if (indirect.clamped) {
          os << " clamped";
        }
        os << "\n";
      }
      for (const Access &load : piece.loads) {
        os << "      " << (load.argument >= 0 ? "load " : "iota ");
        printTensor(load.tensor);
        os << " ";
        printExprs(load.coords);
        if (load.indirectMode) {
          os << " " << stringifyGatherMode(*load.indirectMode);
        }
        printPlace(piece, load.scope, load.segment);
        if (load.argument >= 0) {
          os << " address ";
          printExpr(analysis.getAddress(load));
        }
        os << "\n";
      }
      for (const Store &store : piece.stores) {
        os << "      result " << store.resultIndex << " ";
        printStoreKind(os, store.kind, store.scatter, store.scatterOperand);
        printExprs(store.coords);
        if (store.kind == StoreKind::Scatter) {
          os << " "
             << stringifyScatterMode(cast<ScatterOp>(store.scatter).getMode());
        }
        if (store.mayConflict) {
          os << " may conflict";
        }
        if (!store.projected.empty()) {
          os << " projected [";
          llvm::interleaveComma(store.projected, os,
                                [&](VariableId id) { printVariable(id); });
          os << "]";
        }
        os << " address ";
        printExpr(analysis.getAddress(store));
        os << "\n";
      }
    }
  }
}

void IterationSpaceAnalysis::print(raw_ostream &os) const {
  Printer(*state, os).printResult(*this);
}
