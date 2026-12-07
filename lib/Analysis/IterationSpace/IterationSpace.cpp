// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/// The driver of the iteration space analysis and the builder of its result.

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/StringSwitch.h"

#include "Internal.h"

using namespace mlir;
using namespace mlir::nv_tensor_ir;
using namespace mlir::nv_tensor_ir::iteration_space;

Boundary Boundary::get(GraphOp graph) {
  StringRef layoutName = TensorIRDialect::getMemLayoutAttrName();
  auto getStrides = [](MemLayoutAttr layout) {
    SmallVector<int64_t> strides;
    if (layout && layout.hasStrides()) {
      llvm::append_range(strides, layout.getStrides());
    }
    return strides;
  };
  Boundary boundary;
  boundary.op = graph;
  boundary.body = graph.getBody();
  for (BlockArgument argument : graph.getBody()->getArguments()) {
    boundary.arguments.push_back(argument);
    boundary.argumentStrides.push_back(
        getStrides(graph.getArgAttrOfType<MemLayoutAttr>(
            argument.getArgNumber(), layoutName)));
  }
  for (auto [index, result] : llvm::enumerate(graph.getResults())) {
    boundary.results.push_back(result);
    boundary.resultStrides.push_back(getStrides(
        graph.getResultAttrOfType<MemLayoutAttr>(index, layoutName)));
  }
  return boundary;
}

AnalysisState::AnalysisState(const Boundary &boundary,
                             const ShapeOracle &oracle)
    : boundary(boundary), oracle(oracle),
      table(oracle.getContext(),
            static_cast<VariableId>(oracle.getSymbols().size())) {
  for (auto [index, argument] : llvm::enumerate(boundary.arguments)) {
    argumentIndex.try_emplace(argument, index);
  }
}

std::optional<unsigned> AnalysisState::getArgumentIndex(Value value) const {
  auto it = argumentIndex.find(value);
  if (it == argumentIndex.end()) {
    return std::nullopt;
  }
  return it->second;
}

StringRef AnalysisState::getName() const {
  if (auto symbol = dyn_cast<SymbolOpInterface>(boundary.op)) {
    return symbol.getName();
  }
  return boundary.op->getName().getStringRef();
}

std::optional<Phase> iteration_space::parsePhase(StringRef name) {
  return llvm::StringSwitch<std::optional<Phase>>(name)
      .Case("boundary", Phase::Boundary)
      .Case("propagate", Phase::Propagate)
      .Case("finalize", Phase::Finalize)
      .Case("merge", Phase::Merge)
      .Case("simplify", Phase::Simplify)
      .Case("partition", Phase::Partition)
      .Case("coalesce", Phase::Coalesce)
      .Default(std::nullopt);
}

LogicalResult iteration_space::runPhases(AnalysisState &state, Phase last) {
  using Runner = LogicalResult (*)(AnalysisState &);
  std::pair<Phase, Runner> phases[] = {
      {Phase::Boundary, runBoundary}, {Phase::Propagate, runPropagate},
      {Phase::Finalize, runFinalize}, {Phase::Merge, runMerge},
      {Phase::Simplify, runSimplify}, {Phase::Partition, runPartition},
      {Phase::Coalesce, runCoalesce}};
  for (auto [phase, runner] : phases) {
    if (failed(runner(state))) {
      return failure();
    }
    if (phase == last) {
      break;
    }
  }
  return success();
}

//===----------------------------------------------------------------------===//
// Result
//===----------------------------------------------------------------------===//

/// Adds the variables of the normalized `poly` to `variables`.
static void addVariables(IterSymbolTable &table, PolyExpr poly,
                         llvm::SetVector<VariableId> &variables) {
  if (!poly) {
    return;
  }
  for (VariableId id : table.normalize(poly).getVariables()) {
    variables.insert(id);
  }
}

/// The variables that `polys` depend on, directly or through the piece's
/// copies of the indirect and flatten symbols.
static llvm::SetVector<VariableId> getReach(IterSymbolTable &table,
                                            const DraftPiece &piece,
                                            ArrayRef<PolyExpr> polys) {
  llvm::SetVector<VariableId> reach;
  for (PolyExpr poly : polys) {
    addVariables(table, poly, reach);
  }
  for (size_t index = 0; index < reach.size(); ++index) {
    VariableId id = reach[index];
    if (table.isParam(id)) {
      continue;
    }
    const Symbol &symbol = table.get(id);
    if (symbol.is<IndirectInfo>()) {
      for (const DraftPiece::Indirect &indirect : piece.indirects) {
        if (indirect.symbol == id) {
          for (PolyExpr poly : indirect.coord) {
            addVariables(table, poly, reach);
          }
        }
      }
    }
    if (symbol.owner) {
      for (const DraftPiece::Flatten &flatten : piece.flattens) {
        if (flatten.pivot == *symbol.owner) {
          addVariables(table, flatten.value, reach);
        }
      }
    }
  }
  return reach;
}

namespace {

/// Builds the public pieces from the draft pieces.
class ResultBuilder {
public:
  explicit ResultBuilder(AnalysisState &state)
      : state(state), table(state.table) {}

  Piece build(const DraftPiece &draft);

private:
  /// The scope and the segment of a run of scope dimensions.
  struct Place {
    int scope = -1;
    int segment = -1;
  };
  /// Adds the scopes of `store` to the piece and returns the place of each of
  /// its runs.
  SmallVector<Place> addScopes(const DraftStore &store,
                               ArrayRef<ScopeRun> runs);
  /// The innermost place among `places` whose symbols `polys` depend on.
  Place getInnermost(ArrayRef<Place> places, ArrayRef<PolyExpr> polys);
  int getDepth(int scope);
  /// The indirect symbols that the coordinates `coords` use directly.
  SmallVector<VariableId> getIndirects(ArrayRef<PolyExpr> coords);

  AnalysisState &state;
  IterSymbolTable &table;
  const DraftPiece *draft = nullptr;
  Piece piece;
};

} // namespace

SmallVector<ResultBuilder::Place>
ResultBuilder::addScopes(const DraftStore &store, ArrayRef<ScopeRun> runs) {
  // The segments of each use, in order, with the run of the use's parent.
  struct Use {
    SmallVector<unsigned> runs;
  };
  llvm::MapVector<int, Use> uses;
  for (auto [index, run] : llvm::enumerate(runs)) {
    uses[store.scopes[run.begin].instance].runs.push_back(index);
  }
  SmallVector<Place> places(runs.size());
  // Parents come later: map the uses in the order of their last run, last
  // first. Equal scopes of different stores are one scope.
  SmallVector<Use *> order;
  for (auto &entry : uses) {
    order.push_back(&entry.second);
  }
  llvm::sort(order, [](const Use *lhs, const Use *rhs) {
    return lhs->runs.back() > rhs->runs.back();
  });
  for (Use *use : order) {
    const ScopeRun &first = runs[use->runs.front()];
    const ScopeDim &head = store.scopes[first.begin];
    ReduceScope scope;
    scope.op = head.op;
    if (first.parent >= 0) {
      scope.parentScope = places[first.parent].scope;
      scope.parentSegment = places[first.parent].segment;
    }
    for (PolyExpr coord : head.result) {
      scope.resultCoords.push_back(table.normalize(coord));
    }
    for (unsigned index : use->runs) {
      const ScopeRun &run = runs[index];
      ScopeSegment segment;
      for (unsigned dim = run.begin; dim < run.end; ++dim) {
        const ScopeDim &scopeDim = store.scopes[dim];
        PolyExpr form = table.normalize(scopeDim.form);
        PolyExpr coord =
            scopeDim.offset ? table.normalize(form.add(scopeDim.offset)) : form;
        segment.dims.push_back(coord);
        FailureOr<SmallVector<VariableId>> symbols =
            getIteratedSymbols(table, form);
        SmallVector<VariableId> variables;
        if (succeeded(symbols)) {
          variables = std::move(*symbols);
        } else {
          llvm::append_range(variables, form.getVariables());
        }
        for (VariableId id : variables) {
          if (!table.isParam(id) &&
              llvm::none_of(segment.symbols, [&](const SpaceSymbol &symbol) {
                return symbol.symbol == id;
              })) {
            segment.symbols.push_back(
                {id, table.normalize(table.get(id).extent)});
          }
        }
      }
      scope.segments.push_back(std::move(segment));
    }
    auto sameSymbols = [](const ScopeSegment &lhs, const ScopeSegment &rhs) {
      return lhs.symbols.size() == rhs.symbols.size() &&
             llvm::all_of(lhs.symbols, [&](const SpaceSymbol &symbol) {
               return llvm::any_of(rhs.symbols, [&](const SpaceSymbol &other) {
                 return other.symbol == symbol.symbol;
               });
             });
    };
    auto *it = llvm::find_if(piece.scopes, [&](const ReduceScope &other) {
      return other.op == scope.op && other.parentScope == scope.parentScope &&
             other.parentSegment == scope.parentSegment &&
             other.segments.size() == scope.segments.size() &&
             llvm::all_of(llvm::zip_equal(other.segments, scope.segments),
                          [&](auto pair) {
                            return sameSymbols(std::get<0>(pair),
                                               std::get<1>(pair));
                          });
    });
    int scopeIndex = it - piece.scopes.begin();
    if (it == piece.scopes.end()) {
      piece.scopes.push_back(std::move(scope));
    }
    for (auto [segment, index] : llvm::enumerate(use->runs)) {
      places[index] = {scopeIndex, static_cast<int>(segment)};
    }
  }
  return places;
}

int ResultBuilder::getDepth(int scope) {
  int depth = 0;
  for (; scope >= 0; scope = piece.scopes[scope].parentScope) {
    ++depth;
  }
  return depth;
}

ResultBuilder::Place ResultBuilder::getInnermost(ArrayRef<Place> places,
                                                 ArrayRef<PolyExpr> polys) {
  llvm::SetVector<VariableId> reach = getReach(table, *draft, polys);
  Place innermost;
  for (Place place : places) {
    const ScopeSegment &segment =
        piece.scopes[place.scope].segments[place.segment];
    bool used = llvm::any_of(segment.symbols, [&](const SpaceSymbol &symbol) {
      return reach.contains(symbol.symbol);
    });
    if (used && (innermost.scope < 0 ||
                 getDepth(place.scope) > getDepth(innermost.scope))) {
      innermost = place;
    }
  }
  return innermost;
}

SmallVector<VariableId> ResultBuilder::getIndirects(ArrayRef<PolyExpr> coords) {
  SmallVector<VariableId> indirects;
  for (PolyExpr coord : coords) {
    for (VariableId id : table.normalize(coord).getVariables()) {
      if (!table.isParam(id) && table.get(id).is<IndirectInfo>() &&
          !llvm::is_contained(indirects, id)) {
        indirects.push_back(id);
      }
    }
  }
  return indirects;
}

Piece ResultBuilder::build(const DraftPiece &draftPiece) {
  draft = &draftPiece;
  piece = Piece();
  for (VariableId id : draftPiece.space) {
    piece.space.push_back({id, table.normalize(table.get(id).extent)});
  }
  piece.blockLocal = draftPiece.blockLocal;
  for (const DraftPiece::Indirect &indirect : draftPiece.indirects) {
    const Symbol &symbol = table.get(indirect.symbol);
    const auto &info = symbol.as<IndirectInfo>();
    piece.indirect.push_back({indirect.symbol, info.indices, indirect.coord,
                              table.normalize(symbol.extent),
                              info.mode == OutOfRange::Clamp});
  }
  auto getMode = [&](ArrayRef<VariableId> indirects) {
    bool guarded = false, clamped = false;
    for (VariableId id : indirects) {
      OutOfRange mode = table.get(id).as<IndirectInfo>().mode;
      guarded |= mode == OutOfRange::Guard;
      clamped |= mode == OutOfRange::Clamp;
    }
    return guarded   ? OutOfRange::Guard
           : clamped ? OutOfRange::Clamp
                     : OutOfRange::Unchecked;
  };

  for (auto [store, writeOnce] :
       llvm::zip_equal(draftPiece.stores, draftPiece.writeOnce)) {
    SmallVector<ScopeRun> runs = getScopeRuns(store.scopes);
    SmallVector<Place> places = addScopes(store, runs);
    for (const DraftAccess &load : store.loads) {
      std::optional<unsigned> argument = state.getArgumentIndex(load.tensor);
      Place place = getInnermost(places, load.coords);
      Access access;
      access.tensor = load.tensor;
      access.argument = argument ? static_cast<int>(*argument) : -1;
      access.coords = load.coords;
      access.scope = place.scope;
      access.segment = place.segment;
      auto same = [&](const Access &other) {
        return other.tensor == access.tensor && other.coords == access.coords &&
               other.scope == access.scope && other.segment == access.segment;
      };
      SmallVector<VariableId> indirects = getIndirects(load.coords);
      if (!indirects.empty()) {
        switch (getMode(indirects)) {
        case OutOfRange::Clamp:
          access.indirectMode = GatherMode::Clamp;
          break;
        case OutOfRange::Guard:
          access.indirectMode = GatherMode::ZeroFill;
          break;
        case OutOfRange::Unchecked:
          access.indirectMode = GatherMode::Unchecked;
          break;
        }
      }
      if (llvm::none_of(piece.loads, same)) {
        piece.loads.push_back(std::move(access));
      }
    }
    Store result;
    result.resultIndex = store.resultIndex;
    result.coords = store.coords;
    result.projected = writeOnce;
    result.kind = store.kind;
    result.mayConflict = store.mayConflict;
    result.scatter = store.scatter;
    result.scatterOperand = store.scatterOperand;
    piece.stores.push_back(std::move(result));
  }
  return std::move(piece);
}

/// The params that `groups` use, by id.
static SmallVector<Param> collectParams(AnalysisState &state,
                                        ArrayRef<IterationGroup> groups) {
  IterSymbolTable &table = state.table;
  llvm::SetVector<VariableId> variables;
  auto addAll = [&](ArrayRef<PolyExpr> polys) {
    for (PolyExpr poly : polys) {
      addVariables(table, poly, variables);
    }
  };
  for (const IterationGroup &group : groups) {
    for (const Piece &piece : group.pieces) {
      for (const SpaceSymbol &symbol : piece.space) {
        addVariables(table, symbol.extent, variables);
      }
      for (const ReduceScope &scope : piece.scopes) {
        for (const ScopeSegment &segment : scope.segments) {
          for (const SpaceSymbol &symbol : segment.symbols) {
            addVariables(table, symbol.extent, variables);
          }
          addAll(segment.dims);
        }
        addAll(scope.resultCoords);
      }
      for (const IndirectSymbol &indirect : piece.indirect) {
        addAll(indirect.coord);
        addVariables(table, indirect.extent, variables);
      }
      auto addLoad = [&](const Access &load) {
        addAll(load.coords);
        if (load.argument >= 0) {
          addAll(state.argumentStrides[load.argument]);
        }
      };
      llvm::for_each(piece.loads, addLoad);
      for (const Store &store : piece.stores) {
        addAll(store.coords);
        addAll(state.resultStrides[store.resultIndex]);
      }
    }
  }
  // The values that clamped starts depend on.
  for (size_t index = 0; index < variables.size(); ++index) {
    VariableId id = variables[index];
    if (table.isOwn(id) && table.isParam(id)) {
      forEachSymbolPoly(table.get(id), [&](PolyExpr poly) {
        addVariables(table, poly, variables);
      });
    }
  }
  SmallVector<VariableId> ids;
  for (VariableId id : variables) {
    if (table.isParam(id)) {
      ids.push_back(id);
    }
  }
  llvm::sort(ids);
  SmallVector<Param> params;
  for (VariableId id : ids) {
    Param param;
    param.symbol = id;
    if (!table.isOwn(id)) {
      const ShapeOracle::Symbol &symbol = state.oracle.getSymbols()[id];
      param.kind = ParamKind::Oracle;
      param.value = symbol.value;
      param.dim = symbol.dim;
    } else {
      const Symbol &symbol = table.get(id);
      if (const auto *stride = std::get_if<StrideParam>(&symbol.info)) {
        param.kind = ParamKind::Stride;
        param.value = stride->tensor;
        param.dim = stride->dim;
      } else {
        const auto &clamped = symbol.as<ClampedStartParam>();
        param.kind = ParamKind::ClampedStart;
        param.value = clamped.start;
        param.dim = clamped.dim;
        param.op = clamped.op;
        param.clampedValue = clamped.value;
        param.clampHigh = clamped.high;
      }
    }
    params.push_back(std::move(param));
  }
  return params;
}

IterationSpaceAnalysis::IterationSpaceAnalysis() = default;
IterationSpaceAnalysis::IterationSpaceAnalysis(IterationSpaceAnalysis &&) =
    default;
IterationSpaceAnalysis &
IterationSpaceAnalysis::operator=(IterationSpaceAnalysis &&) = default;
IterationSpaceAnalysis::~IterationSpaceAnalysis() = default;

FailureOr<IterationSpaceAnalysis>
IterationSpaceAnalysis::run(GraphOp graph, const ShapeOracle &oracle) {
  return run(Boundary::get(graph), oracle);
}

FailureOr<IterationSpaceAnalysis>
IterationSpaceAnalysis::run(const Boundary &boundary,
                            const ShapeOracle &oracle) {
  IterationSpaceAnalysis analysis;
  analysis.state = std::make_unique<AnalysisState>(boundary, oracle);
  AnalysisState &state = *analysis.state;
  if (failed(runPhases(state, Phase::Coalesce))) {
    return failure();
  }
  ResultBuilder builder(state);
  for (const DraftGroup &draft : state.groups) {
    IterationGroup group;
    group.results = draft.results;
    for (const DraftPiece &piece : draft.pieces) {
      if (!piece.flattens.empty()) {
        // Lowering cannot express the division of a decode.
        return boundary.op->emitOpError(
            "has an iteration space that needs a division to decode a "
            "reshaped dimension");
      }
      group.pieces.push_back(builder.build(piece));
    }
    analysis.groups.push_back(std::move(group));
  }
  analysis.params = collectParams(state, analysis.groups);
  return analysis;
}

/// The sum of `coords[i] * strides[i]`.
static PolyExpr getLinearAddress(IterSymbolTable &table,
                                 ArrayRef<PolyExpr> coords,
                                 ArrayRef<PolyExpr> strides) {
  PolyExpr address = table.getConstant(0);
  for (auto [coord, stride] : llvm::zip_equal(coords, strides)) {
    address = address.add(table.normalize(coord).multiply(stride));
  }
  return table.normalize(address);
}

PolyExpr IterationSpaceAnalysis::getAddress(const Access &load) const {
  if (load.argument < 0) {
    return nullptr;
  }
  return getLinearAddress(state->table, load.coords,
                          state->argumentStrides[load.argument]);
}

PolyExpr IterationSpaceAnalysis::getAddress(const Store &store) const {
  return getLinearAddress(state->table, store.coords,
                          state->resultStrides[store.resultIndex]);
}
