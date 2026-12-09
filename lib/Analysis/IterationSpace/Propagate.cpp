// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/// The propagate phase of the iteration space analysis.
///
/// Visits the operations of a graph in order and computes, for every value,
/// the form of each dimension and the accesses that compute an element of it.
/// Graph arguments start with one input symbol per dimension of their
/// boundary view. A value with more than one use is copied for each use, with
/// fresh symbols, so that a consumer that refines a symbol does not change
/// what another consumer sees.
///
/// Transfer functions:
/// - views: transpose permutes the forms; broadcast creates a free symbol per
///   grown dimension; tensor.collapse_shape combines forms; tensor.expand_shape
///   regroups them, refining symbols; slice restricts them. Unaligned cases
///   flatten.
/// - elementwise operations unify the forms of their operands.
/// - concatenate binds each piece to an offset of a new free symbol, and
///   update_slice binds the update to the window of dest; the accesses of each
///   operand get the predicate that selects it.
/// - reduce, reduce_ud and matmul put the reduced dimensions into a scope.
/// - gather reads a window of the source at a start loaded from the indices:
///   each indexed source dimension is an indirect start plus a window symbol.
///   scatter writes windows at indirect starts into each destination. Both
///   share their batch dimensions between the operands. A scatter result may
///   only reach the graph results through transpose and tensor.collapse_shape.

#include "mlir/Dialect/Tensor/IR/Tensor.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"

#include "Internal.h"
#include <algorithm>
#include <limits>

using namespace mlir;
using namespace mlir::nv_tensor_ir;
using namespace mlir::nv_tensor_ir::iteration_space;

/// Returns `expression` with every variable in `renamed` replaced.
static PolyExpr rename(PolyExpr expression,
                       const llvm::DenseMap<VariableId, VariableId> &renamed) {
  if (!expression) {
    return expression;
  }
  PolyExpr::Storage storage;
  for (PolyExpr::Term term : expression) {
    storage.coefficients.push_back(term.coefficient);
    for (Power power : term.powers) {
      auto it = renamed.find(power.variable);
      storage.powers.push_back(
          {it == renamed.end() ? power.variable : it->second, power.exponent});
    }
    storage.offsets.push_back(static_cast<Offset>(storage.powers.size()));
  }
  return PolyExpr::get(expression.getContext(), storage);
}

/// Applies `function` to every polynomial of `instance` except the shape. A
/// scatter is shared between the copies of an instance, so it is cloned first.
static void mapInstance(ValueInstance &instance,
                        llvm::function_ref<PolyExpr(PolyExpr)> function) {
  if (instance.scatter) {
    instance.scatter = std::make_shared<ScatterInstance>(*instance.scatter);
  }
  forEachInstancePoly(instance, [&](PolyExpr &poly) { poly = function(poly); });
}

/// Whether `lhs` and `rhs` are the same guards under the table's definitions.
static bool areEqualGuards(IterSymbolTable &table, ArrayRef<Guard> lhs,
                           ArrayRef<Guard> rhs) {
  return lhs.size() == rhs.size() &&
         llvm::all_of(llvm::zip_equal(lhs, rhs), [&](auto pair) {
           const Guard &first = std::get<0>(pair);
           const Guard &second = std::get<1>(pair);
           return first.negated == second.negated &&
                  first.intervals.size() == second.intervals.size() &&
                  llvm::all_of(
                      llvm::zip_equal(first.intervals, second.intervals),
                      [&](auto intervals) {
                        const Interval &a = std::get<0>(intervals);
                        const Interval &b = std::get<1>(intervals);
                        return table.areEqual(a.expr, b.expr) &&
                               table.areEqual(a.low, b.low) &&
                               table.areEqual(a.high, b.high);
                      });
         });
}

/// Whether `lhs` and `rhs` are the same list of forms.
static bool areEqualForms(IterSymbolTable &table, ArrayRef<PolyExpr> lhs,
                          ArrayRef<PolyExpr> rhs) {
  return lhs.size() == rhs.size() &&
         llvm::all_of(llvm::zip_equal(lhs, rhs), [&](auto pair) {
           return table.areEqual(std::get<0>(pair), std::get<1>(pair));
         });
}

bool iteration_space::unifyScopeForms(IterSymbolTable &table, PolyExpr first,
                                      PolyExpr second) {
  PolyExpr form = table.normalize(first);
  if (table.areEqual(form, second)) {
    return true;
  }
  FailureOr<Radix> radix = getRadix(table, form);
  if (failed(radix)) {
    return false;
  }
  return succeeded(
      unifyWithoutFlatten(table, form, second, getRadixExtent(table, *radix)));
}

/// Whether `lhs` and `rhs` are the same dimension of the same reduction at the
/// same point of its result, read under the same guards. Their forms may
/// differ.
static bool isSameReduction(IterSymbolTable &table, const ScopeDim &lhs,
                            const ScopeDim &rhs) {
  return lhs.op == rhs.op && lhs.dim == rhs.dim &&
         lhs.enclosing == rhs.enclosing &&
         areEqualForms(table, lhs.result, rhs.result) &&
         areEqualGuards(table, lhs.guards, rhs.guards);
}

void iteration_space::deduplicate(IterSymbolTable &table,
                                  ValueInstance &instance) {
  if (instance.scatter) {
    // A scatter is shared between the copies of an instance, so it is cloned
    // first.
    instance.scatter = std::make_shared<ScatterInstance>(*instance.scatter);
    deduplicate(table, instance.scatter->windows);
  }
  // A dimension that repeats an earlier one, of the same reduction at the same
  // point, is iterated once: the per-use copies of a reduction have their own
  // scope symbols, which are unified. Unifying the copies of a reduction can
  // make the copies of the reductions nested in it compute the same element,
  // so this repeats until no copy is dropped.
  size_t count;
  do {
    count = instance.scopes.size();
    SmallVector<ScopeDim> scopes;
    for (ScopeDim &scope : instance.scopes) {
      bool repeats = llvm::any_of(scopes, [&](const ScopeDim &other) {
        return isSameReduction(table, other, scope) &&
               unifyScopeForms(table, other.form, scope.form);
      });
      if (!repeats) {
        scopes.push_back(std::move(scope));
      }
    }
    instance.scopes = std::move(scopes);
  } while (instance.scopes.size() != count);
  // The accesses under the scopes compare equal once their symbols are shared.
  SmallVector<DraftAccess> accesses;
  for (DraftAccess &access : instance.accesses) {
    bool seen = llvm::any_of(accesses, [&](const DraftAccess &other) {
      return other.tensor == access.tensor &&
             areEqualForms(table, other.coords, access.coords) &&
             areEqualGuards(table, other.guards, access.guards);
    });
    if (!seen) {
      accesses.push_back(std::move(access));
    }
  }
  instance.accesses = std::move(accesses);
}

/// Whether `visit` takes the tensor operands of `op`, one use each. Other
/// operations, such as dim, only read extents that the shape oracle models;
/// they do not use the value.
static bool takesOperands(Operation *op) {
  return isa<ToIndexOp>(op) ||
         llvm::any_of(op->getResultTypes(), llvm::IsaPred<RankedTensorType>);
}

namespace {

/// Computes the instances of the values of one graph.
class Propagator {
public:
  explicit Propagator(AnalysisState &state)
      : state(state), table(state.table),
        zero(PolyExpr::getZero(table.getContext())), one(table.getConstant(1)) {
  }

  LogicalResult run();

private:
  /// Marks the values that two or more results read, by their canonical
  /// value. Only those can anchor a merge, so only their dimensions go into
  /// the lineage.
  void findSharedValues();

  // Values.
  FailureOr<SmallVector<PolyExpr>> getShape(Operation *op, Value value);
  /// The instance of `value` for one use: the value's own instance when this
  /// is its only use, else a copy with fresh symbols.
  FailureOr<ValueInstance> take(Value value, Operation *user);
  ValueInstance instantiate(const ValueInstance &source);
  PolyExpr createFree(Value value, int64_t dim, PolyExpr extent);
  bool isOne(PolyExpr extent) { return table.areEqual(extent, one); }

  // Transfer functions. Each returns the instance of every result.
  LogicalResult visit(Operation *op);
  FailureOr<SmallVector<PolyExpr>>
  collapseForms(ArrayRef<PolyExpr> dims, ArrayRef<PolyExpr> shape,
                ArrayRef<ReassociationIndices> groups);
  FailureOr<SmallVector<PolyExpr>>
  expandForms(ArrayRef<PolyExpr> dims, ArrayRef<PolyExpr> shape,
              ArrayRef<PolyExpr> resultShape,
              ArrayRef<ReassociationIndices> groups);
  FailureOr<PolyExpr> slice(PolyExpr form, PolyExpr extent, int64_t start,
                            PolyExpr dynamicStart, int64_t stride,
                            int64_t count);
  FailureOr<ValueInstance> visitView(Operation *op, ValueInstance source,
                                     ArrayRef<PolyExpr> shape);
  FailureOr<ValueInstance> visitScatterView(Operation *op, ValueInstance source,
                                            ArrayRef<PolyExpr> shape);
  FailureOr<ValueInstance> visitSlice(SliceOp op, ValueInstance source,
                                      ArrayRef<PolyExpr> shape);
  FailureOr<ValueInstance> visitElementwise(Operation *op,
                                            MutableArrayRef<ValueInstance> in,
                                            ArrayRef<PolyExpr> shape);
  FailureOr<ValueInstance> visitConcatenate(ConcatenateOp op,
                                            MutableArrayRef<ValueInstance> in,
                                            ArrayRef<PolyExpr> shape);
  FailureOr<ValueInstance>
  visitUpdateSlice(UpdateSliceOp op, ValueInstance dest, ValueInstance update);
  FailureOr<ValueInstance> visitReduce(Operation *op, ArrayRef<int32_t> reduced,
                                       MutableArrayRef<ValueInstance> in,
                                       ArrayRef<PolyExpr> shape);
  FailureOr<ValueInstance> visitMatmul(MatmulOp op,
                                       MutableArrayRef<ValueInstance> in,
                                       ArrayRef<PolyExpr> shape);
  FailureOr<SmallVector<ValueInstance, 0>>
  takeIndexComponents(Operation *op, const ValueInstance &indices,
                      ArrayRef<bool> needed, MutableArrayRef<PolyExpr> batch,
                      PolyExpr &window);
  FailureOr<ValueInstance> visitGather(GatherOp op, ValueInstance source,
                                       ValueInstance indices,
                                       ArrayRef<PolyExpr> shape);
  FailureOr<SmallVector<ValueInstance, 1>>
  visitScatter(ScatterOp op, MutableArrayRef<ValueInstance> in);

  AnalysisState &state;
  IterSymbolTable &table;
  PolyExpr zero;
  PolyExpr one;
  /// The number of uses of each value; the results of one operation count
  /// together.
  llvm::DenseMap<Value, unsigned> uses;
  /// The canonical values that two or more results read.
  llvm::DenseSet<Value> shared;
};

} // namespace

FailureOr<SmallVector<PolyExpr>> Propagator::getShape(Operation *op,
                                                      Value value) {
  FailureOr<SmallVector<PolyExpr>> shape = state.oracle.getShape(value);
  if (failed(shape)) {
    return op->emitOpError("has a result whose extents are unknown");
  }
  for (PolyExpr &extent : *shape) {
    extent = table.normalize(extent);
  }
  return shape;
}

PolyExpr Propagator::createFree(Value value, int64_t dim, PolyExpr extent) {
  if (isOne(extent)) {
    return zero;
  }
  VariableId id = table.create(FreeInfo{value, dim}, extent);
  return table.getSymbol(id);
}

ValueInstance Propagator::instantiate(const ValueInstance &source) {
  ValueInstance instance = source;
  mapInstance(instance, [&](PolyExpr p) { return table.normalize(p); });
  // Every symbol the instance depends on, through derivations and index
  // coordinates.
  SmallVector<VariableId> worklist;
  forEachInstancePoly(instance, [&](PolyExpr poly) {
    llvm::append_range(worklist, poly.getVariables());
  });
  llvm::SetVector<VariableId> closure;
  while (!worklist.empty()) {
    VariableId id = worklist.pop_back_val();
    if (table.isParam(id) || !closure.insert(id)) {
      continue;
    }
    const Symbol &symbol = table.get(id);
    if (symbol.owner) {
      worklist.push_back(*symbol.owner);
    }
    if (symbol.definition) {
      llvm::append_range(worklist,
                         table.normalize(table.getSymbol(id)).getVariables());
    }
    forEachSymbolPoly(symbol, [&](PolyExpr poly) {
      llvm::append_range(worklist, table.normalize(poly).getVariables());
    });
  }
  SmallVector<VariableId> order(closure.begin(), closure.end());
  llvm::sort(order);
  llvm::DenseMap<VariableId, VariableId> renamed;
  for (VariableId id : order) {
    Symbol copy = table.get(id);
    copy.definition = nullptr;
    copy.owner.reset();
    VariableId fresh = table.create(copy.info, copy.extent);
    table.get(fresh) = std::move(copy);
    renamed[id] = fresh;
  }
  auto renameAll = [&](PolyExpr p) { return rename(p, renamed); };
  for (VariableId id : order) {
    std::optional<VariableId> owner = table.get(id).owner;
    Symbol &copy = table.get(renamed[id]);
    if (owner) {
      copy.owner = renamed.lookup(*owner);
    }
    if (auto *refined = std::get_if<RefinedInfo>(&copy.info);
        refined && renamed.count(refined->parent)) {
      refined->parent = renamed[refined->parent];
    }
    forEachSymbolPoly(
        copy, [&](PolyExpr &poly) { poly = renameAll(table.normalize(poly)); });
  }
  for (VariableId id : order) {
    if (!table.get(id).definition) {
      continue;
    }
    // The copy has the owners of the original, so it has its definitions as
    // they are: define() would reject one that relates symbols derived from
    // different pivots, which mergePivots can produce.
    PolyExpr definition = renameAll(table.normalize(table.getSymbol(id)));
    table.setDefinition(renamed[id], definition);
  }
  mapInstance(instance, renameAll);
  return instance;
}

FailureOr<ValueInstance> Propagator::take(Value value, Operation *user) {
  auto it = state.values.find(value);
  if (it == state.values.end()) {
    return user->emitOpError("has an operand that the iteration space "
                             "analysis does not model");
  }
  if (it->second.scatter) {
    // A scatter is a sink: its result only reaches the graph results.
    if (uses.lookup(value) > 1 ||
        (user && !isa<TransposeOp, tensor::CollapseShapeOp>(user))) {
      return (user ? user : value.getDefiningOp())
          ->emitOpError("uses a scatter result inside the fusion");
    }
    return it->second;
  }
  if (uses.lookup(value) > 1) {
    return instantiate(it->second);
  }
  return it->second;
}

void Propagator::findSharedValues() {
  // The results that read a value, as a lattice: none (absent), one result
  // (its index plus one) or several (kMany). Counting the results would count
  // a result twice when it reaches a value along two paths.
  constexpr unsigned kMany = std::numeric_limits<unsigned>::max();
  auto join = [kMany](unsigned lhs, unsigned rhs) {
    if (lhs == 0) {
      return rhs;
    }
    return rhs == 0 || rhs == lhs ? lhs : kMany;
  };
  llvm::DenseMap<Value, unsigned> readers;
  for (auto [index, view] : llvm::enumerate(state.resultViews)) {
    unsigned &mark = readers[getCanonicalValue(view)];
    mark = join(mark, index + 1);
  }
  // An operand is defined before its users, so the users of a value are
  // visited before the operation that defines it.
  Block *body = state.boundary.body;
  for (Operation &op : llvm::reverse(body->without_terminator())) {
    if (state.boundaryOps.contains(&op) || op.getNumResults() == 0) {
      continue;
    }
    unsigned mark = readers.lookup(getCanonicalValue(op.getResult(0)));
    if (mark == 0) {
      continue;
    }
    for (Value operand : op.getOperands()) {
      if (isa<RankedTensorType>(operand.getType())) {
        unsigned &operandMark = readers[getCanonicalValue(operand)];
        operandMark = join(operandMark, mark);
      }
    }
  }
  for (auto [value, mark] : readers) {
    if (mark == kMany) {
      shared.insert(value);
    }
  }
}

LogicalResult Propagator::run() {
  Block *body = state.boundary.body;
  // Count the uses of every value. The analyzed results count as uses; the
  // views skip the boundary operations.
  for (Operation &op : body->without_terminator()) {
    if (state.boundaryOps.contains(&op) || !takesOperands(&op)) {
      continue;
    }
    for (Value operand : op.getOperands()) {
      ++uses[operand];
    }
  }
  for (Value view : state.resultViews) {
    ++uses[view];
  }
  if (state.resultViews.size() > 1) {
    findSharedValues();
  }
  for (Operation &op : body->without_terminator()) {
    // Each result of a scatter has its own instance, so it counts alone.
    if (op.getNumResults() < 2 || isa<ScatterOp>(op)) {
      continue;
    }
    unsigned total = 0;
    for (Value result : op.getResults()) {
      total += uses.lookup(result);
    }
    if (total > 1) {
      for (Value result : op.getResults()) {
        uses[result] = total;
      }
    }
  }

  // Arguments.
  for (auto [index, argument] : llvm::enumerate(state.boundary.arguments)) {
    Value view = state.argumentViews[index];
    if (!isa<RankedTensorType>(view.getType())) {
      continue;
    }
    FailureOr<SmallVector<PolyExpr>> shape = state.oracle.getShape(view);
    if (failed(shape)) {
      return state.boundary.op->emitOpError("has an argument whose extents are "
                                            "unknown");
    }
    ValueInstance instance;
    DraftAccess access;
    access.tensor = argument;
    for (auto [dim, extent] : llvm::enumerate(*shape)) {
      PolyExpr normal = table.normalize(extent);
      instance.shape.push_back(normal);
      PolyExpr form = zero;
      if (!isOne(normal)) {
        VariableId id = table.create(
            InputInfo{argument, static_cast<int64_t>(dim)}, normal);
        form = table.getSymbol(id);
      }
      instance.dims.push_back(form);
      access.coords.push_back(form);
    }
    instance.accesses.push_back(std::move(access));
    state.values[view] = std::move(instance);
  }

  for (Operation &op : body->without_terminator()) {
    if (state.boundaryOps.contains(&op)) {
      continue;
    }
    if (failed(visit(&op))) {
      return failure();
    }
  }

  for (Value view : state.resultViews) {
    FailureOr<ValueInstance> instance = take(view, /*user=*/nullptr);
    if (failed(instance)) {
      return failure();
    }
    state.results.push_back(std::move(*instance));
  }
  return success();
}

FailureOr<SmallVector<PolyExpr>>
Propagator::collapseForms(ArrayRef<PolyExpr> dims, ArrayRef<PolyExpr> shape,
                          ArrayRef<ReassociationIndices> groups) {
  SmallVector<PolyExpr> forms;
  for (const ReassociationIndices &group : groups) {
    PolyExpr form = zero;
    for (int64_t dim : group) {
      form = form.multiply(shape[dim]).add(dims[dim]);
    }
    forms.push_back(table.normalize(form));
  }
  return forms;
}

FailureOr<SmallVector<PolyExpr>>
Propagator::expandForms(ArrayRef<PolyExpr> dims, ArrayRef<PolyExpr> shape,
                        ArrayRef<PolyExpr> resultShape,
                        ArrayRef<ReassociationIndices> groups) {
  SmallVector<PolyExpr> forms(resultShape.size(), zero);
  for (auto [dim, group] : llvm::enumerate(groups)) {
    SmallVector<PolyExpr> targets;
    for (int64_t result : group) {
      targets.push_back(resultShape[result]);
    }
    FailureOr<Radix> radix = getRadix(table, dims[dim]);
    if (failed(radix)) {
      return failure();
    }
    if (failed(regroup(table, *radix, targets, /*apply=*/false))) {
      FailureOr<VariableId> pivot = table.flatten(dims[dim], shape[dim]);
      if (failed(pivot)) {
        return failure();
      }
      radix = Radix{{*pivot, shape[dim]}};
    }
    FailureOr<SmallVector<PolyExpr>> parts =
        regroup(table, *radix, targets, /*apply=*/true);
    if (failed(parts)) {
      return failure();
    }
    for (auto [result, part] : llvm::zip_equal(group, *parts)) {
      forms[result] = part;
    }
  }
  return forms;
}

FailureOr<PolyExpr> Propagator::slice(PolyExpr form, PolyExpr extent,
                                      int64_t start, PolyExpr dynamicStart,
                                      int64_t stride, int64_t count) {
  form = table.normalize(form);
  if (!dynamicStart && start == 0 && stride == 1 &&
      table.areEqual(extent, table.getConstant(count))) {
    return form;
  }
  if (form.isZero()) {
    return form;
  }
  FailureOr<Radix> radix = getRadix(table, form);
  if (failed(radix)) {
    return failure();
  }
  if (dynamicStart) {
    // A dynamic start restricts a single symbol.
    if (radix->size() != 1) {
      FailureOr<VariableId> pivot = table.flatten(form, extent);
      if (failed(pivot)) {
        return failure();
      }
      radix = Radix{{*pivot, extent}};
    }
    VariableId symbol = (*radix)[0].symbol;
    SmallVector<RefineTerm> terms;
    if (count != 1) {
      terms.push_back({table.getConstant(stride), table.getConstant(count)});
    }
    auto children = table.refine(symbol, dynamicStart, terms);
    if (failed(children)) {
      return failure();
    }
    if (count == 1) {
      return zero;
    }
    return table.getSymbol(*(*children)[0]);
  }
  if (failed(peel(table, *radix, start, stride, count, /*apply=*/false))) {
    FailureOr<VariableId> pivot = table.flatten(form, extent);
    if (failed(pivot)) {
      return failure();
    }
    radix = Radix{{*pivot, extent}};
  }
  return peel(table, *radix, start, stride, count, /*apply=*/true);
}

FailureOr<ValueInstance> Propagator::visitView(Operation *op,
                                               ValueInstance source,
                                               ArrayRef<PolyExpr> shape) {
  if (source.scatter) {
    return visitScatterView(op, std::move(source), shape);
  }
  ValueInstance result = source;
  result.shape.assign(shape.begin(), shape.end());
  FailureOr<SmallVector<PolyExpr>> dims = failure();
  if (auto transpose = dyn_cast<TransposeOp>(op)) {
    SmallVector<PolyExpr> permuted;
    for (int64_t dim : transpose.getPermutation()) {
      permuted.push_back(source.dims[dim]);
    }
    dims = permuted;
  } else if (auto collapse = dyn_cast<tensor::CollapseShapeOp>(op)) {
    dims = collapseForms(source.dims, source.shape,
                         collapse.getReassociationIndices());
  } else if (auto expand = dyn_cast<tensor::ExpandShapeOp>(op)) {
    dims = expandForms(source.dims, source.shape, shape,
                       expand.getReassociationIndices());
  } else if (auto broadcast = dyn_cast<BroadcastOp>(op)) {
    if (source.shape.size() == shape.size()) {
      SmallVector<PolyExpr> forms;
      for (auto [dim, extents] :
           llvm::enumerate(llvm::zip_equal(source.shape, shape))) {
        auto [from, to] = extents;
        forms.push_back(isOne(from) && !isOne(to)
                            ? createFree(op->getResult(0), dim, to)
                            : source.dims[dim]);
      }
      dims = forms;
    }
  }
  if (failed(dims)) {
    return op->emitOpError("cannot be described by the iteration space "
                           "analysis");
  }
  result.dims = std::move(*dims);
  return result;
}

/// A transpose or tensor.collapse_shape of a scatter result: the forms of the
/// copy and the store coordinates of the windows change together. `take`
/// rejects every other user of a scatter result.
FailureOr<ValueInstance>
Propagator::visitScatterView(Operation *op, ValueInstance source,
                             ArrayRef<PolyExpr> shape) {
  auto scatter = std::make_shared<ScatterInstance>(*source.scatter);
  ValueInstance result = source;
  result.shape.assign(shape.begin(), shape.end());
  if (auto transpose = dyn_cast<TransposeOp>(op)) {
    SmallVector<PolyExpr> dims, coords;
    for (int64_t dim : transpose.getPermutation()) {
      dims.push_back(source.dims[dim]);
      coords.push_back(scatter->storeCoords[dim]);
    }
    result.dims = std::move(dims);
    scatter->storeCoords = std::move(coords);
  } else {
    auto collapse = cast<tensor::CollapseShapeOp>(op);
    SmallVector<ReassociationIndices> indices =
        collapse.getReassociationIndices();
    FailureOr<SmallVector<PolyExpr>> dims =
        collapseForms(source.dims, source.shape, indices);
    FailureOr<SmallVector<PolyExpr>> coords =
        collapseForms(scatter->storeCoords, source.shape, indices);
    if (failed(dims) || failed(coords)) {
      return op->emitOpError("cannot be described by the iteration space "
                             "analysis");
    }
    result.dims = std::move(*dims);
    scatter->storeCoords = std::move(*coords);
  }
  result.scatter = std::move(scatter);
  return result;
}

FailureOr<ValueInstance> Propagator::visitSlice(SliceOp op,
                                                ValueInstance source,
                                                ArrayRef<PolyExpr> shape) {
  ValueInstance result = source;
  result.shape.assign(shape.begin(), shape.end());
  auto resultType = cast<RankedTensorType>(op.getResult().getType());
  auto dynamicStarts = op.getDynamicStarts().begin();
  for (auto [dim, start] : llvm::enumerate(op.getStarts())) {
    PolyExpr dynamicStart;
    if (ShapedType::isDynamic(start)) {
      FailureOr<PolyExpr> value = state.oracle.getIndex(*dynamicStarts++);
      if (failed(value)) {
        return op.emitOpError("has a start that is unknown");
      }
      dynamicStart = table.normalize(*value);
    }
    FailureOr<PolyExpr> form =
        slice(source.dims[dim], source.shape[dim], start, dynamicStart,
              op.getStrides()[dim], resultType.getDimSize(dim));
    if (failed(form)) {
      return op.emitOpError("cannot be described by the iteration space "
                            "analysis");
    }
    result.dims[dim] = *form;
  }
  return result;
}

FailureOr<ValueInstance>
Propagator::visitElementwise(Operation *op, MutableArrayRef<ValueInstance> in,
                             ArrayRef<PolyExpr> shape) {
  ValueInstance result;
  result.shape.assign(shape.begin(), shape.end());
  result.dims = in.front().dims;
  for (ValueInstance &operand : in) {
    if (operand.shape.size() != shape.size() ||
        !llvm::all_of(llvm::zip_equal(operand.shape, shape), [&](auto pair) {
          return table.areEqual(std::get<0>(pair), std::get<1>(pair));
        })) {
      return op->emitOpError("has operands whose shapes differ from its "
                             "result; the iteration space analysis models "
                             "it as an elementwise operation");
    }
  }
  for (ValueInstance &operand : in.drop_front()) {
    for (auto [dim, extent] : llvm::enumerate(shape)) {
      FailureOr<PolyExpr> form =
          unify(table, result.dims[dim], operand.dims[dim], extent);
      if (failed(form)) {
        return op->emitOpError("cannot be described by the iteration space "
                               "analysis");
      }
      result.dims[dim] = *form;
    }
  }
  for (ValueInstance &operand : in) {
    llvm::append_range(result.accesses, operand.accesses);
    llvm::append_range(result.scopes, operand.scopes);
  }
  return result;
}

FailureOr<ValueInstance>
Propagator::visitConcatenate(ConcatenateOp op,
                             MutableArrayRef<ValueInstance> in,
                             ArrayRef<PolyExpr> shape) {
  int64_t concatDim = op.getDimension();
  ValueInstance result;
  result.shape.assign(shape.begin(), shape.end());
  result.dims = in.front().dims;
  for (ValueInstance &operand : in.drop_front()) {
    for (auto [dim, extent] : llvm::enumerate(shape)) {
      if (static_cast<int64_t>(dim) == concatDim) {
        continue;
      }
      FailureOr<PolyExpr> form =
          unify(table, result.dims[dim], operand.dims[dim], extent);
      if (failed(form)) {
        return op.emitOpError("cannot be described by the iteration space "
                              "analysis");
      }
      result.dims[dim] = *form;
    }
  }
  // The concatenated dimension is a new symbol; each piece is an offset of it.
  PolyExpr selector = createFree(op.getResult(), concatDim, shape[concatDim]);
  result.dims[concatDim] = selector;
  PolyExpr offset = zero;
  for (ValueInstance &operand : in) {
    PolyExpr extent = operand.shape[concatDim];
    if (failed(bindForm(table, operand.dims[concatDim], extent,
                        selector.subtract(offset)))) {
      return op.emitOpError("cannot be described by the iteration space "
                            "analysis");
    }
    PolyExpr end = table.normalize(offset.add(extent));
    Guard guard;
    guard.intervals.push_back({selector, offset, end});
    for (DraftAccess access : operand.accesses) {
      access.guards.push_back(guard);
      result.accesses.push_back(std::move(access));
    }
    for (ScopeDim scope : operand.scopes) {
      scope.guards.push_back(guard);
      result.scopes.push_back(std::move(scope));
    }
    offset = end;
  }
  return result;
}

FailureOr<ValueInstance> Propagator::visitUpdateSlice(UpdateSliceOp op,
                                                      ValueInstance dest,
                                                      ValueInstance update) {
  ValueInstance result;
  result.shape = dest.shape;
  result.dims = dest.dims;
  Guard window;
  auto dynamicStarts = op.getDynamicStarts().begin();
  for (auto [dim, start] : llvm::enumerate(op.getStarts())) {
    PolyExpr extent = dest.shape[dim];
    PolyExpr size = update.shape[dim];
    PolyExpr dynamicStart;
    Value startValue;
    if (ShapedType::isDynamic(start)) {
      startValue = *dynamicStarts++;
      FailureOr<PolyExpr> value = state.oracle.getIndex(startValue);
      if (failed(value)) {
        return op.emitOpError("has a start that is unknown");
      }
      dynamicStart = table.normalize(*value);
    }
    if (table.areEqual(extent, size)) {
      // The update covers the dimension: the start is 0 after clamping.
      if (!isOne(extent)) {
        FailureOr<PolyExpr> form =
            unify(table, dest.dims[dim], update.dims[dim], extent);
        if (failed(form)) {
          return op.emitOpError("cannot be described by the iteration space "
                                "analysis");
        }
        result.dims[dim] = *form;
      }
      continue;
    }
    // The start is clamped to [0, extent - size].
    PolyExpr high = table.normalize(extent.subtract(size));
    PolyExpr clamped;
    std::optional<int64_t> constantHigh = high.getConstantInt64();
    if (!dynamicStart && constantHigh) {
      clamped = table.getConstant(std::clamp<int64_t>(start, 0, *constantHigh));
    } else {
      ClampedStartParam param;
      param.op = op;
      param.start = startValue;
      param.dim = dim;
      param.value = dynamicStart ? dynamicStart : table.getConstant(start);
      param.high = high;
      VariableId id = table.create(param, nullptr);
      clamped = table.getSymbol(id);
    }
    PolyExpr form = table.normalize(dest.dims[dim]);
    if (failed(
            bindForm(table, update.dims[dim], size, form.subtract(clamped)))) {
      return op.emitOpError("cannot be described by the iteration space "
                            "analysis");
    }
    window.intervals.push_back(
        {form, clamped, table.normalize(clamped.add(size))});
  }
  if (!window.intervals.empty()) {
    Guard outside = window;
    outside.negated = true;
    for (DraftAccess &access : dest.accesses) {
      access.guards.push_back(outside);
    }
    for (ScopeDim &scope : dest.scopes) {
      scope.guards.push_back(outside);
    }
    llvm::append_range(result.accesses, dest.accesses);
    llvm::append_range(result.scopes, dest.scopes);

    for (DraftAccess &access : update.accesses) {
      access.guards.push_back(window);
    }
    for (ScopeDim &scope : update.scopes) {
      scope.guards.push_back(window);
    }
  }
  llvm::append_range(result.accesses, update.accesses);
  llvm::append_range(result.scopes, update.scopes);
  return result;
}

FailureOr<ValueInstance>
Propagator::visitReduce(Operation *op, ArrayRef<int32_t> reduced,
                        MutableArrayRef<ValueInstance> in,
                        ArrayRef<PolyExpr> shape) {
  FailureOr<ValueInstance> operands =
      visitElementwise(op, in, in.front().shape);
  if (failed(operands)) {
    return failure();
  }
  ValueInstance result;
  result.shape.assign(shape.begin(), shape.end());
  result.accesses = std::move(operands->accesses);
  result.scopes = std::move(operands->scopes);
  for (ScopeDim &scope : result.scopes) {
    scope.enclosing.push_back(op);
  }
  // The result either keeps every reduced dimension with extent 1 or drops
  // it.
  bool keepsReduced = shape.size() == operands->dims.size();
  for (auto [dim, form] : llvm::enumerate(operands->dims)) {
    if (!llvm::is_contained(reduced, static_cast<int32_t>(dim))) {
      result.dims.push_back(form);
    } else if (keepsReduced) {
      result.dims.push_back(zero);
    }
  }
  for (auto [dim, form] : llvm::enumerate(operands->dims)) {
    if (llvm::is_contained(reduced, static_cast<int32_t>(dim))) {
      result.scopes.push_back({op,
                               static_cast<int64_t>(dim),
                               form,
                               {},
                               llvm::to_vector<2>(result.dims)});
    }
  }
  return result;
}

FailureOr<ValueInstance>
Propagator::visitMatmul(MatmulOp op, MutableArrayRef<ValueInstance> in,
                        ArrayRef<PolyExpr> shape) {
  ValueInstance &lhs = in[0];
  ValueInstance &rhs = in[1];
  size_t rank = shape.size();
  if (rank < 2 || lhs.dims.size() != rank || rhs.dims.size() != rank) {
    return op.emitOpError("has operands whose ranks the iteration space "
                          "analysis does not model");
  }
  ValueInstance result;
  result.shape.assign(shape.begin(), shape.end());
  auto fail = [&] {
    return op.emitOpError("cannot be described by the iteration space "
                          "analysis");
  };
  for (size_t dim = 0; dim + 2 < rank; ++dim) {
    FailureOr<PolyExpr> form =
        unify(table, lhs.dims[dim], rhs.dims[dim], shape[dim]);
    if (failed(form)) {
      return fail();
    }
    result.dims.push_back(*form);
  }
  PolyExpr contraction = zero;
  if (!isOne(lhs.shape[rank - 1])) {
    FailureOr<PolyExpr> form = unify(table, lhs.dims[rank - 1],
                                     rhs.dims[rank - 2], lhs.shape[rank - 1]);
    if (failed(form)) {
      return fail();
    }
    contraction = *form;
  }
  result.dims.push_back(lhs.dims[rank - 2]);
  result.dims.push_back(rhs.dims[rank - 1]);
  llvm::append_range(result.accesses, lhs.accesses);
  llvm::append_range(result.accesses, rhs.accesses);
  llvm::append_range(result.scopes, lhs.scopes);
  llvm::append_range(result.scopes, rhs.scopes);
  for (ScopeDim &scope : result.scopes) {
    scope.enclosing.push_back(op);
  }
  size_t scopeIndex = result.scopes.size();
  result.scopes.push_back(
      {op, static_cast<int64_t>(rank - 1), contraction, {}, {}});
  if (in.size() > 2) {
    // The accumulator is read once per result element, outside the scope.
    ValueInstance &acc = in[2];
    for (size_t dim = 0; dim < rank; ++dim) {
      FailureOr<PolyExpr> form =
          unify(table, result.dims[dim], acc.dims[dim], shape[dim]);
      if (failed(form)) {
        return fail();
      }
      result.dims[dim] = *form;
    }
    llvm::append_range(result.accesses, acc.accesses);
    llvm::append_range(result.scopes, acc.scopes);
  }
  result.scopes[scopeIndex].result.assign(result.dims.begin(),
                                          result.dims.end());
  return result;
}

static OutOfRange getOutOfRange(GatherMode mode) {
  switch (mode) {
  case GatherMode::Clamp:
    return OutOfRange::Clamp;
  case GatherMode::ZeroFill:
    return OutOfRange::Guard;
  case GatherMode::Unchecked:
    return OutOfRange::Unchecked;
  }
  return OutOfRange::Unchecked;
}

static OutOfRange getOutOfRange(ScatterMode mode) {
  switch (mode) {
  case ScatterMode::Clamp:
    return OutOfRange::Clamp;
  case ScatterMode::Skip:
    return OutOfRange::Guard;
  case ScatterMode::Unchecked:
    return OutOfRange::Unchecked;
  }
  return OutOfRange::Unchecked;
}

/// The copies of `indices` that read the start components: entry k reads
/// component k when `needed[k]` is set, and is empty otherwise. The first copy
/// is `indices` itself. The batch dimensions of each copy take the forms of
/// `batch`, its window dimension the form `window`, and its component
/// dimension is restricted to its component; `batch` and `window` are updated
/// to the unified forms.
FailureOr<SmallVector<ValueInstance, 0>> Propagator::takeIndexComponents(
    Operation *op, const ValueInstance &indices, ArrayRef<bool> needed,
    MutableArrayRef<PolyExpr> batch, PolyExpr &window) {
  auto fail = [&] {
    return op->emitOpError("cannot be described by the iteration space "
                           "analysis");
  };
  size_t batchDims = batch.size();
  SmallVector<ValueInstance, 0> rows(needed.size());
  // Copies are made from the indices as they are, before any is unified.
  bool first = true;
  for (auto [component, isNeeded] : llvm::enumerate(needed)) {
    if (!isNeeded) {
      continue;
    }
    rows[component] = first ? indices : instantiate(indices);
    first = false;
  }
  for (auto [component, isNeeded] : llvm::enumerate(needed)) {
    if (!isNeeded) {
      continue;
    }
    ValueInstance &row = rows[component];
    for (size_t dim = 0; dim < batchDims; ++dim) {
      FailureOr<PolyExpr> form =
          unify(table, batch[dim], row.dims[dim], row.shape[dim]);
      if (failed(form)) {
        return fail();
      }
      batch[dim] = *form;
    }
    FailureOr<PolyExpr> form =
        unify(table, window, row.dims[batchDims], row.shape[batchDims]);
    if (failed(form)) {
      return fail();
    }
    window = *form;
    if (failed(slice(row.dims[batchDims + 1], row.shape[batchDims + 1],
                     component, nullptr, 1, 1))) {
      return fail();
    }
  }
  return rows;
}

FailureOr<ValueInstance> Propagator::visitGather(GatherOp op,
                                                 ValueInstance source,
                                                 ValueInstance indices,
                                                 ArrayRef<PolyExpr> shape) {
  auto fail = [&] {
    return op.emitOpError("cannot be described by the iteration space "
                          "analysis");
  };
  int64_t batchDims = op.getBatchDims();
  ArrayRef<int64_t> dims = op.getDims();
  int64_t rank = source.shape.size();
  OutOfRange mode = getOutOfRange(op.getMode());
  // A window that covers its dimension starts at 0 whatever the index is,
  // unless an out-of-range start zeroes the window: then the start is read to
  // decide that. The window extent of source dimension d is result dimension
  // d + 1.
  auto covers = [&](int64_t dim) {
    return table.areEqual(source.shape[dim], shape[dim + 1]);
  };
  SmallVector<bool> needed;
  for (int64_t dim : dims) {
    needed.push_back(!covers(dim) || mode == OutOfRange::Guard);
  }
  SmallVector<PolyExpr> batch(source.dims.begin(),
                              source.dims.begin() + batchDims);
  PolyExpr window = indices.dims[batchDims];
  FailureOr<SmallVector<ValueInstance, 0>> rows =
      takeIndexComponents(op, indices, needed, batch, window);
  if (failed(rows)) {
    return failure();
  }

  ValueInstance result;
  result.shape.assign(shape.begin(), shape.end());
  result.dims = batch;
  result.dims.push_back(window);
  Guard inRange;
  for (int64_t dim = batchDims; dim < rank; ++dim) {
    PolyExpr extent = source.shape[dim];
    PolyExpr size = shape[dim + 1];
    const int64_t *indexed = llvm::find(dims, dim);
    if (indexed == dims.end() || covers(dim)) {
      if (indexed != dims.end() && mode == OutOfRange::Guard) {
        // The window covers the dimension; only the guard reads the start, so
        // the start is not a coordinate of the source load. The result could
        // not tell a consumer to zero the window when the start is out of
        // range, so the gather is rejected. Other modes do not read the start
        // at all.
        return fail();
      }
      if (covers(dim)) {
        result.dims.push_back(source.dims[dim]);
        continue;
      }
      // A partial window of a dimension that is not indexed starts at 0.
      std::optional<int64_t> count = size.getConstantInt64();
      if (!count) {
        return fail();
      }
      FailureOr<PolyExpr> form =
          slice(source.dims[dim], extent, 0, nullptr, 1, *count);
      if (failed(form)) {
        return fail();
      }
      result.dims.push_back(*form);
      continue;
    }
    // The window starts at component k of the indices: an indirect symbol
    // over the starts at which the window fits.
    int64_t component = indexed - dims.begin();
    std::optional<int64_t> count = size.getConstantInt64();
    if (!count) {
      return fail();
    }
    PolyExpr validStarts = table.normalize(extent.subtract(size).add(one));
    SmallVector<PolyExpr, 2> coord(batch.begin(), batch.end());
    coord.push_back(window);
    coord.push_back(table.getConstant(component));
    VariableId start = table.create(
        IndirectInfo{op, op.getIndices(), std::move(coord), mode}, validStarts);
    FailureOr<PolyExpr> form =
        slice(source.dims[dim], extent, 0, table.getSymbol(start), 1, *count);
    if (failed(form)) {
      return fail();
    }
    result.dims.push_back(*form);
    if (mode == OutOfRange::Guard) {
      inRange.intervals.push_back({table.getSymbol(start), zero, validStarts});
    }
  }
  // A start that is out of range zeroes the whole window.
  for (DraftAccess access : source.accesses) {
    if (!inRange.intervals.empty()) {
      access.guards.push_back(inRange);
    }
    result.accesses.push_back(std::move(access));
  }
  for (ScopeDim scope : source.scopes) {
    if (!inRange.intervals.empty()) {
      scope.guards.push_back(inRange);
    }
    result.scopes.push_back(std::move(scope));
  }
  for (ValueInstance &row : *rows) {
    llvm::append_range(result.accesses, row.accesses);
    llvm::append_range(result.scopes, row.scopes);
  }
  return result;
}

FailureOr<SmallVector<ValueInstance, 1>>
Propagator::visitScatter(ScatterOp op, MutableArrayRef<ValueInstance> in) {
  auto fail = [&] {
    return op.emitOpError("cannot be described by the iteration space "
                          "analysis");
  };
  unsigned count = op.getNumDests();
  MutableArrayRef<ValueInstance> dests = in.take_front(count);
  ValueInstance &indices = in[count];
  MutableArrayRef<ValueInstance> updates = in.drop_front(count + 1);
  int64_t batchDims = op.getBatchDims();
  ArrayRef<int64_t> dims = op.getDims();
  size_t rank = dests.front().shape.size();
  OutOfRange mode = getOutOfRange(op.getMode());

  // The destinations are written in one loop, so they share their forms, and
  // so do the updates.
  auto unifyAll = [&](MutableArrayRef<ValueInstance> values) -> LogicalResult {
    ValueInstance &first = values.front();
    for (ValueInstance &other : values.drop_front()) {
      for (auto [dim, extent] : llvm::enumerate(first.shape)) {
        FailureOr<PolyExpr> form =
            unify(table, first.dims[dim], other.dims[dim], extent);
        if (failed(form)) {
          return failure();
        }
        first.dims[dim] = *form;
        other.dims[dim] = *form;
      }
    }
    return success();
  };
  if (failed(unifyAll(dests)) || failed(unifyAll(updates))) {
    return fail();
  }
  ValueInstance &dest = dests.front();
  ValueInstance &update = updates.front();

  // Dimension d of the destinations is dimension d of the updates when it is
  // a batch dimension, else d + 1, after the window dimension. A window that
  // covers its dimension, like a batch dimension, is aligned: its start is 0
  // and the copy and the windows share the symbols. Otherwise the start is
  // loaded, and the block that copies the dimension must also write all
  // windows into it.
  SmallVector<PolyExpr> blockLocal;
  auto addBlockLocal = [&](PolyExpr form) {
    if (!table.normalize(form).isZero()) {
      blockLocal.push_back(form);
    }
  };
  PolyExpr window = update.dims[batchDims];
  addBlockLocal(window);
  auto updateDim = [&](size_t dim) {
    return static_cast<int64_t>(dim) < batchDims ? dim : dim + 1;
  };
  SmallVector<bool> aligned;
  for (size_t dim = 0; dim < rank; ++dim) {
    PolyExpr size = update.shape[updateDim(dim)];
    aligned.push_back(table.areEqual(dest.shape[dim], size));
    if (!aligned.back()) {
      addBlockLocal(dest.dims[dim]);
      addBlockLocal(update.dims[updateDim(dim)]);
      continue;
    }
    FailureOr<PolyExpr> form =
        unify(table, dest.dims[dim], update.dims[updateDim(dim)], size);
    if (failed(form)) {
      return fail();
    }
    dest.dims[dim] = *form;
  }

  // A window that covers its dimension starts at 0 whatever the index is,
  // unless an out-of-range start skips the window: then the start is read to
  // decide that.
  SmallVector<bool> needed;
  for (int64_t dim : dims) {
    needed.push_back(!aligned[dim] || mode == OutOfRange::Guard);
  }
  SmallVector<PolyExpr> batch(dest.dims.begin(), dest.dims.begin() + batchDims);
  FailureOr<SmallVector<ValueInstance, 0>> rows =
      takeIndexComponents(op, indices, needed, batch, window);
  if (failed(rows)) {
    return failure();
  }
  SmallVector<PolyExpr> starts(rank, zero);
  Guard inRange;
  for (auto [component, dim] : llvm::enumerate(dims)) {
    if (!needed[component]) {
      continue;
    }
    PolyExpr validStarts = table.normalize(
        dest.shape[dim].subtract(update.shape[updateDim(dim)]).add(one));
    SmallVector<PolyExpr, 2> coord(batch.begin(), batch.end());
    coord.push_back(window);
    coord.push_back(table.getConstant(component));
    VariableId start = table.create(
        IndirectInfo{op, op.getIndices(), std::move(coord), mode}, validStarts);
    if (!aligned[dim]) {
      starts[dim] = table.getSymbol(start);
    }
    if (mode == OutOfRange::Guard) {
      inRange.intervals.push_back({table.getSymbol(start), zero, validStarts});
    }
  }
  SmallVector<PolyExpr> storeCoords;
  for (size_t dim = 0; dim < rank; ++dim) {
    storeCoords.push_back(
        table.normalize(starts[dim].add(update.dims[updateDim(dim)])));
  }

  // Each result copies its destination and writes the windows of its updates.
  // A custom combiner computes every destination from all the updates.
  bool custom = op.getCombiner() == ScatterCombiner::Custom;
  SmallVector<ValueInstance, 1> results;
  for (unsigned operand = 0; operand < count; ++operand) {
    auto scatter = std::make_shared<ScatterInstance>();
    scatter->op = op;
    scatter->operand = operand;
    scatter->storeCoords = storeCoords;
    if (!inRange.intervals.empty()) {
      scatter->storeGuards.push_back(inRange);
    }
    scatter->blockLocal = blockLocal;
    ValueInstance windows = updates[operand];
    windows.dims = update.dims;
    for (unsigned other = 0; custom && other < count; ++other) {
      if (other != operand) {
        llvm::append_range(windows.accesses, updates[other].accesses);
        llvm::append_range(windows.scopes, updates[other].scopes);
      }
    }
    for (ValueInstance &row : *rows) {
      llvm::append_range(windows.accesses, row.accesses);
      llvm::append_range(windows.scopes, row.scopes);
    }
    scatter->windows = std::move(windows);
    ValueInstance result = dests[operand];
    result.dims = dest.dims;
    result.scatter = std::move(scatter);
    results.push_back(std::move(result));
  }
  return results;
}

LogicalResult Propagator::visit(Operation *op) {
  if (isa<ReshapeOp>(op)) {
    return op->emitOpError("must be decomposed by tir-decompose-reshape "
                           "before the iteration space analysis");
  }
  if (auto toIndex = dyn_cast<ToIndexOp>(op)) {
    FailureOr<ValueInstance> source = take(toIndex.getSrc(), op);
    if (failed(source)) {
      return failure();
    }
    state.indexSources.push_back(
        {op, std::move(source->accesses), std::move(source->scopes)});
    return success();
  }
  if (!takesOperands(op)) {
    // Index computations (dim, arith) are modeled by the shape oracle.
    return success();
  }
  // Take the tensor operands, one use each.
  SmallVector<Value> operands;
  SmallVector<ValueInstance, 0> in;
  for (Value operand : op->getOperands()) {
    if (!isa<RankedTensorType>(operand.getType())) {
      continue;
    }
    FailureOr<ValueInstance> instance = take(operand, op);
    if (failed(instance)) {
      return failure();
    }
    operands.push_back(operand);
    in.push_back(std::move(*instance));
  }
  FailureOr<SmallVector<PolyExpr>> shape = getShape(op, op->getResult(0));
  if (failed(shape)) {
    return failure();
  }
  // Every value carries the dimensions of the upstream values that two or more
  // results read, as it sees them: only those can anchor a merge. The operands
  // carry the entries of the values above them. Collect them before the
  // transfer function consumes the operands.
  llvm::MapVector<Value, SmallVector<PolyExpr>> lineage;
  for (auto [operand, instance] : llvm::zip_equal(operands, in)) {
    for (const auto &entry : instance.lineage) {
      lineage.insert(entry);
    }
    if (shared.contains(getCanonicalValue(operand))) {
      lineage.insert({operand, instance.dims});
    }
  }

  FailureOr<ValueInstance> result = failure();
  if (isa<TransposeOp, tensor::CollapseShapeOp, tensor::ExpandShapeOp,
          BroadcastOp>(op)) {
    result = visitView(op, std::move(in[0]), *shape);
  } else if (auto slice = dyn_cast<SliceOp>(op)) {
    result = visitSlice(slice, std::move(in[0]), *shape);
  } else if (isa<ConstantOp, SplatOp, IotaOp, FromIndexOp>(op)) {
    ValueInstance instance;
    instance.shape = *shape;
    for (auto [dim, extent] : llvm::enumerate(*shape)) {
      instance.dims.push_back(createFree(op->getResult(0), dim, extent));
    }
    if (auto iota = dyn_cast<IotaOp>(op)) {
      // The values of an iota are its coordinates along `dimension`.
      DraftAccess access;
      access.tensor = iota.getResult();
      access.coords.push_back(instance.dims[iota.getDimension()]);
      instance.accesses.push_back(std::move(access));
    }
    result = std::move(instance);
  } else if (auto concat = dyn_cast<ConcatenateOp>(op)) {
    result = visitConcatenate(concat, in, *shape);
  } else if (auto update = dyn_cast<UpdateSliceOp>(op)) {
    result = visitUpdateSlice(update, std::move(in[0]), std::move(in[1]));
  } else if (auto reduce = dyn_cast<ReduceOp>(op)) {
    result = visitReduce(op, reduce.getDimensions(), in, *shape);
  } else if (auto reduce = dyn_cast<ReduceUDOp>(op)) {
    result = visitReduce(op, reduce.getDimensions(), in, *shape);
  } else if (auto matmul = dyn_cast<MatmulOp>(op)) {
    result = visitMatmul(matmul, in, *shape);
  } else if (auto gather = dyn_cast<GatherOp>(op)) {
    result = visitGather(gather, std::move(in[0]), std::move(in[1]), *shape);
  } else if (auto scatter = dyn_cast<ScatterOp>(op)) {
    // Each result is the copy of its destination with its own windows.
    FailureOr<SmallVector<ValueInstance, 1>> results =
        visitScatter(scatter, in);
    if (failed(results)) {
      return failure();
    }
    for (auto [value, instance] : llvm::zip_equal(op->getResults(), *results)) {
      deduplicate(table, instance);
      instance.lineage = lineage;
      state.values[value] = std::move(instance);
    }
    return success();
  } else if (op->hasTrait<OpTrait::Elementwise>() || isa<BitcastOp>(op)) {
    result = visitElementwise(op, in, *shape);
  } else {
    return op->emitOpError("is not supported by the iteration space "
                           "analysis");
  }
  if (failed(result)) {
    return failure();
  }

  // Copies of a value meet only in an operation with several operands, and the
  // operand of any other is already free of repeats.
  if (operands.size() > 1) {
    deduplicate(table, *result);
  }
  result->lineage = std::move(lineage);
  for (Value value : op->getResults()) {
    state.values[value] = *result;
  }
  return success();
}

LogicalResult iteration_space::runPropagate(AnalysisState &state) {
  return Propagator(state).run();
}
