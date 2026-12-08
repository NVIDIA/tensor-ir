// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//===- LayoutPropagation.cpp - Layout propagation and normalization -------===//
//
// Propagation maps every tensor value of a bufferized program to a
// LayoutSource tree over the boundary inputs, one operation at a time.
//
// Normalization reconciles a group of results with the views of their
// destination buffers in one iteration space. Each result's layout and view
// form a pair that every transform applies to as one. A single result is
// normalized in its own coordinates. Of several results, each pair first moves
// back through the operations that end its result's def chain: it undoes
// transposes and reshapes, steps over elementwise operations with one tensor
// operand, and restores the dimensions a reduction drops as unit dimensions.
// It stops at a value that another result depends on. The iteration space
// joins the shapes of the pairs per dimension, as a computation joins the
// shapes of its results, and every pair is broadcast or reshaped into it.
//
//===----------------------------------------------------------------------===//

#include "tensor_ir/Analysis/LayoutPropagation.h"

#include "tensor_ir/Utils/Utils.h"

#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/ShapedOpInterfaces.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVectorExtras.h"

#include <functional>

using namespace mlir;
using namespace mlir::nv_tensor_ir;
using namespace mlir::nv_tensor_ir::normalization;

using ExprVector = SmallVector<PolyExpr>;

//===----------------------------------------------------------------------===//
// Joint iteration space
//===----------------------------------------------------------------------===//

/// Try to express `source` in `shape`. Besides ordinary reshape and broadcast,
/// this supports rank expansion by inserting unit dimensions before
/// broadcasting them. The latter is what lifts a compact projection such as
/// [P,D] into [P,G,D]. Ambiguous unit insertion is rejected rather than
/// matching axes by equal numeric extent.
static LayoutSourceRef liftToShape(LayoutSourceRef source,
                                   ArrayRef<PolyExpr> shape) {
  if (source->getShape() == shape) {
    return source;
  }
  if (auto broadcast = source->broadcastTo(shape)) {
    return broadcast;
  }
  if (auto reshape = source->reshape(shape)) {
    return reshape;
  }

  ArrayRef<PolyExpr> sourceShape = source->getShape();
  if (sourceShape.size() >= shape.size()) {
    return nullptr;
  }

  SmallVector<LayoutSourceRef> candidates;
  PolyExpr one = PolyExpr::getConstant(source->getExprContext(), 1);
  ExprVector expanded(shape.size(), one);
  std::function<void(size_t, size_t)> enumerate = [&](size_t sourceDim,
                                                      size_t targetDim) {
    if (sourceDim == sourceShape.size()) {
      auto reshaped = source->reshape(expanded);
      auto lifted = reshaped ? reshaped->broadcastTo(shape) : nullptr;
      if (lifted && !llvm::is_contained(candidates, lifted)) {
        candidates.push_back(lifted);
      }
      return;
    }
    if (targetDim == shape.size()) {
      return;
    }

    size_t remainingSource = sourceShape.size() - sourceDim;
    size_t remainingTarget = shape.size() - targetDim;
    if (remainingTarget < remainingSource) {
      return;
    }

    PolyExpr sourceSize = sourceShape[sourceDim];
    PolyExpr targetSize = shape[targetDim];
    if (sourceSize == targetSize || sourceSize.isOne()) {
      expanded[targetDim] = sourceSize;
      enumerate(sourceDim + 1, targetDim + 1);
      expanded[targetDim] = one;
    }

    if (remainingTarget > remainingSource) {
      expanded[targetDim] = one;
      enumerate(sourceDim, targetDim + 1);
    }
  };
  enumerate(/*sourceDim=*/0, /*targetDim=*/0);

  if (candidates.size() != 1) {
    return nullptr;
  }
  return candidates.front();
}

/// The tensor operands through which `value` depends on the elements of the
/// rest of the program. Other operands, such as the extents a `dim` reads from
/// a tensor, carry no elements. A scan_slice result depends only on the carry:
/// the scan reads its streaming inputs step by step, outside the iteration
/// space.
static SmallVector<Value> getDependencies(Value value) {
  Operation *definingOp = value.getDefiningOp();
  if (!definingOp) {
    return {};
  }
  if (auto scanSlice = dyn_cast<ScanSliceOp>(definingOp)) {
    return {scanSlice.getInputs().front()};
  }
  return llvm::filter_to_vector(definingOp->getOperands(), [](Value operand) {
    return isa<RankedTensorType>(operand.getType());
  });
}

/// Whether the results of `op` read the indices of some of its loops, as an
/// iota does.
static bool isIndexing(Operation *op) {
  auto domain = dyn_cast_if_present<IterationDomainOpInterface>(op);
  return domain && !domain.getIndexedLoops().empty();
}

/// Collect the backward SSA ancestry of a value, the value included.
static void collectAncestors(Value value, llvm::DenseSet<Value> &ancestors) {
  SmallVector<Value> worklist{value};
  while (!worklist.empty()) {
    Value current = worklist.pop_back_val();
    if (ancestors.insert(current).second) {
      llvm::append_range(worklist, getDependencies(current));
    }
  }
}

/// The loop that each dimension of `map` enumerates, or std::nullopt at a
/// constant.
static SmallVector<std::optional<unsigned>> getDimLoops(AffineMap map) {
  return llvm::map_to_vector(map.getResults(),
                             [](AffineExpr expr) -> std::optional<unsigned> {
                               if (auto dim = dyn_cast<AffineDimExpr>(expr)) {
                                 return dim.getPosition();
                               }
                               return std::nullopt;
                             });
}

/// The tensor data operands of `op` that accumulate onto no result.
static SmallVector<std::pair<OpOperand *, AffineMap>>
getInputs(IterationDomainOpInterface op) {
  SmallVector<OpOperand *> accumulators = op.getAccumulators();
  SmallVector<std::pair<OpOperand *, AffineMap>> inputs;
  for (auto [operand, map] :
       llvm::zip_equal(op.getDataOperands(), op.getOperandIndexingMaps())) {
    if (isa<RankedTensorType>(operand->get().getType()) &&
        !llvm::is_contained(accumulators, operand)) {
      inputs.emplace_back(operand, map);
    }
  }
  return inputs;
}

/// Moves `pair`, the layout and destination view of result `value`, back
/// through the operations that end the def chain of `value`: the inverse of a
/// reshape, and of an iteration domain that indexes and accumulates onto
/// nothing. Over parallel loops, the one input of such a domain has the
/// coordinates of the result up to a permutation, which the pair takes back.
/// A reduction whose inputs enumerate its loops in order takes its reduced
/// loops back as unit dimensions and ends the chain. The chain also ends at a value for which
/// `isShared` holds, whose coordinates another result already uses, at any
/// other operation, and at a transform that fails.
static LayoutSourceRef peel(Value value, LayoutSourceRef pair,
                            function_ref<bool(Value)> isShared,
                            const ShapeOracle &relations) {
  PolyExpr one = PolyExpr::getConstant(relations.getContext(), 1);
  while (!isShared(value)) {
    Operation *definingOp = value.getDefiningOp();
    if (auto view = dyn_cast_if_present<TensorViewOpInterface>(definingOp)) {
      FailureOr<ExprVector> shape = relations.getShape(view.getViewSource());
      LayoutSourceRef next = !view.getViewWindow() && succeeded(shape)
                                 ? pair->reshape(*shape)
                                 : nullptr;
      if (!next) {
        return pair;
      }
      pair = next;
      value = view.getViewSource();
      continue;
    }
    auto domain = dyn_cast_if_present<IterationDomainOpInterface>(definingOp);
    if (!domain || !domain.getIndexedLoops().empty() ||
        !domain.getAccumulators().empty()) {
      return pair;
    }
    SmallVector<std::pair<OpOperand *, AffineMap>> inputs = getInputs(domain);
    AffineMap resultMap =
        domain.getResultIndexingMaps()[cast<OpResult>(value).getResultNumber()];
    if (!domain.hasReductionLoops()) {
      if (inputs.size() != 1) {
        return pair;
      }
      auto [input, inputMap] = inputs.front();
      if (!inputMap.isPermutation() || !resultMap.isPermutation()) {
        return pair;
      }
      // Dimension `i` of the input enumerates the loop of result dimension
      // `permutation[i]`.
      SmallVector<int64_t> permutation = llvm::map_to_vector(
          inputMap.getResults(), [&](AffineExpr expr) -> int64_t {
            return *resultMap.getResultPosition(expr);
          });
      if (!llvm::is_sorted(permutation)) {
        LayoutSourceRef next = pair->transpose(permutation);
        if (!next) {
          return pair;
        }
        pair = next;
      }
      value = input->get();
      continue;
    }
    // Every input enumerates the loops in order, and the result its parallel
    // loops in order, possibly retaining reduced dimensions as unit
    // dimensions.
    SmallVector<unsigned> resultLoops;
    for (std::optional<unsigned> loop : getDimLoops(resultMap)) {
      if (loop) {
        resultLoops.push_back(*loop);
      }
    }
    if (inputs.empty() || !llvm::is_sorted(resultLoops) ||
        !llvm::all_of(inputs,
                      [](auto input) { return input.second.isIdentity(); })) {
      return pair;
    }
    FailureOr<ExprVector> shape =
        relations.getShape(inputs.front().first->get());
    if (failed(shape)) {
      return pair;
    }
    for (auto [extent, iteratorType] :
         llvm::zip_equal(*shape, domain.getLoopIteratorTypes())) {
      if (iteratorType == utils::IteratorType::reduction) {
        extent = one;
      }
    }
    if (ExprVector(pair->getShape()) == *shape) {
      return pair;
    }
    LayoutSourceRef kept = pair->reshape(*shape);
    return kept ? kept : pair;
  }
  return pair;
}

//===----------------------------------------------------------------------===//
// Propagation
//===----------------------------------------------------------------------===//

/// A synthetic leaf of `shape`, uniform along every dimension but `indexed`,
/// whose coordinate it equals, if given.
static LayoutSourceRef getSyntheticLeaf(LayoutContext &layouts,
                                        ArrayRef<PolyExpr> shape,
                                        std::optional<size_t> indexed) {
  PolyExprContext &ctx = layouts.getExprContext();
  ExprVector strides(shape.size(), PolyExpr::getConstant(ctx, 0));
  if (indexed) {
    strides[*indexed] = PolyExpr::getConstant(ctx, 1);
  }
  StatusOr<SymbolicLayout> layout = SymbolicLayout::get(ctx, shape, strides);
  if (!layout.ok()) {
    return nullptr;
  }
  return LayoutSource::getTensor(layouts, /*buffer=*/nullptr,
                                 PolyExpr::getConstant(ctx, 0), *layout);
}

LayoutSourceRef
LayoutNormalization::getUniformLeaf(ArrayRef<PolyExpr> shape) const {
  return getSyntheticLeaf(layouts, shape, std::nullopt);
}

bool LayoutNormalization::startsAnew(Value accumulator) const {
  LayoutSourceRef source = getValueSource(accumulator);
  return source && source->isSynthetic() &&
         llvm::all_of(source->getLayout().getDims(), [](const LayoutDim &dim) {
           return llvm::all_of(dim.leaves, [](const LayoutLeaf &leaf) {
             return leaf.stride.isZero();
           });
         });
}

/// Splits `domain` at the seams that concatenated operands place on its
/// reduction loops into one domain per range between seams, in loop order.
static FailureOr<SmallVector<LayoutSourceRef>>
splitReductionLoops(Operation *op, LayoutSourceRef domain) {
  std::optional<SmallVector<ExprVector>> loopSeams = domain->getLoopSeams();
  if (!loopSeams) {
    return op->emitError("cannot order the seams of the operands of the "
                         "iteration domain");
  }
  SmallVector<LayoutSourceRef> segments{domain};
  for (auto [loop, seams] : llvm::enumerate(*loopSeams)) {
    const DomainLoop &domainLoop = domain->getLoops()[loop];
    if (seams.empty() ||
        domainLoop.iteratorType != utils::IteratorType::reduction) {
      continue;
    }
    ExprVector bounds{PolyExpr::getConstant(domain->getExprContext(), 0)};
    llvm::append_range(bounds, seams);
    bounds.push_back(domainLoop.extent);
    SmallVector<LayoutSourceRef> split;
    for (LayoutSourceRef segment : segments) {
      for (size_t index = 0; index + 1 < bounds.size(); ++index) {
        LayoutSourceRef restricted = segment->restrictLoop(
            loop, bounds[index], bounds[index + 1] - bounds[index]);
        if (!restricted) {
          return op->emitError("cannot restrict the iteration domain to a "
                               "segment of a concatenation");
        }
        split.push_back(restricted);
      }
    }
    segments = std::move(split);
  }
  return segments;
}

LogicalResult
LayoutNormalization::propagateIterationDomain(IterationDomainOpInterface op) {
  auto fail = [&](const Twine &message) { return op->emitError() << message; };
  if (!llvm::all_of(op.getIterationDomainMaps(), [](AffineMap map) {
        return map.isProjectedPermutation(/*allowZeroInResults=*/true);
      })) {
    return fail("an indexing map that is no projected permutation is not "
                "normalizable");
  }
  // Each loop takes its extent from the first indexed value that enumerates
  // it; the shape relations equate the extents of the others.
  SmallVector<DomainLoop> loops;
  for (utils::IteratorType iteratorType : op.getLoopIteratorTypes()) {
    loops.push_back(DomainLoop{PolyExpr(), iteratorType});
  }
  for (auto [value, map] :
       llvm::zip_equal(op.getIndexedValues(), op.getIterationDomainMaps())) {
    if (map.getNumResults() == 0) {
      continue;
    }
    MLIR_ASSIGN_OR_RETURN(ExprVector shape, relations.getShape(value));
    for (auto [dim, loop] : llvm::enumerate(getDimLoops(map))) {
      if (loop && !loops[*loop].extent) {
        loops[*loop].extent = shape[dim];
      }
    }
  }
  if (llvm::any_of(loops,
                   [](const DomainLoop &loop) { return !loop.extent; })) {
    return fail("a loop without an extent is not normalizable");
  }
  ExprVector loopShape = llvm::map_to_vector(
      loops, [](const DomainLoop &loop) { return loop.extent; });
  SmallVector<AffineMap> resultMaps = op.getResultIndexingMaps();
  if (!llvm::all_equal(resultMaps)) {
    return fail("results with different indexing maps are not normalizable");
  }
  AffineMap resultMap = resultMaps.front();
  SmallVector<unsigned> indexed = op.getIndexedLoops();

  // Each input is one source, which drops the unit dimensions that no loop
  // enumerates; `operandLoops` lists the loop of each remaining dimension.
  SmallVector<LayoutSourceRef> sources;
  SmallVector<SmallVector<unsigned>> operandLoops;
  for (auto [operand, map] : getInputs(op)) {
    LayoutSourceRef source = getValueSource(operand->get());
    if (!source) {
      return fail("missing layout for an iteration domain operand");
    }
    MLIR_ASSIGN_OR_RETURN(ExprVector shape, relations.getShape(operand->get()));
    SmallVector<unsigned> &list = operandLoops.emplace_back();
    ExprVector enumerated;
    for (auto [dim, loop] : llvm::enumerate(getDimLoops(map))) {
      if (loop) {
        list.push_back(*loop);
        enumerated.push_back(shape[dim]);
      }
    }
    // Over parallel loops, the source keeps its unit dimensions where their
    // loops are absent from it.
    bool inPlace =
        !op.hasReductionLoops() && map.getNumResults() == loops.size() &&
        llvm::all_of(llvm::enumerate(getDimLoops(map)), [](auto pair) {
          return !pair.value() || *pair.value() == pair.index();
        });
    if (!inPlace && enumerated.size() != shape.size()) {
      source = source->reshape(enumerated);
      if (!source) {
        return fail("cannot drop the unit dimensions of an iteration domain "
                    "operand");
      }
    }
    sources.push_back(source);
  }

  LayoutSourceRef result;
  if (!op.hasReductionLoops()) {
    // Over parallel loops, the result is the composite of its inputs and of
    // the iotas of the loops it indexes, each in the coordinates of the
    // results. An input moves its dimensions into loop order, takes a unit
    // dimension for each loop it does not enumerate, broadcasts them, and
    // moves into result order.
    if (!resultMap.isPermutation()) {
      return fail("a parallel operation whose results enumerate no "
                  "permutation of its loops is not normalizable");
    }
    SmallVector<int64_t> resultLoops = llvm::map_to_vector(
        getDimLoops(resultMap),
        [](std::optional<unsigned> loop) -> int64_t { return *loop; });
    PolyExpr one = PolyExpr::getConstant(relations.getContext(), 1);
    for (auto [source, list] : llvm::zip_equal(sources, operandLoops)) {
      if (source->getShape().size() == list.size()) {
        SmallVector<int64_t> order =
            llvm::to_vector(llvm::seq<int64_t>(0, list.size()));
        llvm::sort(order, [&](int64_t lhs, int64_t rhs) {
          return list[lhs] < list[rhs];
        });
        if (!llvm::is_sorted(order)) {
          source = source->transpose(order);
        }
        ExprVector expanded(loops.size(), one);
        for (unsigned loop : list) {
          expanded[loop] = loops[loop].extent;
        }
        if (source && ExprVector(source->getShape()) != expanded) {
          source = source->reshape(expanded);
        }
      }
      if (source && ExprVector(source->getShape()) != loopShape) {
        source = source->broadcastTo(loopShape);
      }
      if (source && !llvm::is_sorted(resultLoops)) {
        source = source->transpose(resultLoops);
      }
      if (!source) {
        return fail("cannot express an operand in the coordinates of the "
                    "results");
      }
    }
    ExprVector resultShape =
        applyPermutation(ArrayRef<PolyExpr>(loopShape), resultLoops);
    for (unsigned loop : indexed) {
      sources.push_back(
          getSyntheticLeaf(layouts, resultShape,
                           llvm::find(resultLoops, static_cast<int64_t>(loop)) -
                               resultLoops.begin()));
    }
    result = sources.empty()
                 ? getSyntheticLeaf(layouts, resultShape, std::nullopt)
                 : LayoutSource::getComposite(sources);
    if (!result) {
      return fail("cannot build the layout of the parallel operation");
    }
  } else {
    // A reduction is the iteration domain of its inputs and of the iotas of
    // the loops it indexes, which enumerate every loop.
    for (unsigned loop : indexed) {
      sources.push_back(getSyntheticLeaf(layouts, loopShape, loop));
      operandLoops.push_back(
          llvm::to_vector(llvm::seq<unsigned>(0, loops.size())));
    }
    if (llvm::is_contained(sources, nullptr)) {
      return fail("cannot build the layout of an index of the reduction");
    }
    SmallVector<SmallVector<unsigned>> resultLoops;
    for (std::optional<unsigned> loop : getDimLoops(resultMap)) {
      resultLoops.emplace_back();
      if (loop) {
        resultLoops.back().push_back(*loop);
      }
    }
    result = LayoutSource::getDomain(loops, sources, operandLoops, resultLoops);
    if (!result) {
      return fail("cannot build the iteration domain source");
    }
    // A reduction loop that a concatenated operand enumerates splits at the
    // seams into one domain per segment, each of which reduces one range of
    // the loop. The layout of the result is the composite of the segments in
    // loop order, whose reductions chain into one another, and of the
    // accumulator, unless the accumulator starts anew.
    FailureOr<SmallVector<LayoutSourceRef>> segments =
        splitReductionLoops(op, result);
    if (failed(segments)) {
      return failure();
    }
    SmallVector<OpOperand *> accumulators = op.getAccumulators();
    if (!llvm::all_of(accumulators, [&](OpOperand *accumulator) {
          return startsAnew(accumulator->get());
        })) {
      if (accumulators.size() != 1) {
        return fail("a reduction with several results accumulates onto no "
                    "data operand");
      }
      LayoutSourceRef accumulator = getValueSource(accumulators.front()->get());
      if (!accumulator) {
        return fail("missing layout for the accumulator");
      }
      segments->push_back(accumulator);
    }
    if (segments->size() > 1) {
      result = LayoutSource::getComposite(*segments);
      if (!result) {
        return fail("cannot combine the segments of the iteration domain with "
                    "its accumulator");
      }
    }
  }
  for (Value output : op->getResults()) {
    valueSources[output] = result;
  }
  return success();
}

LogicalResult LayoutNormalization::propagateView(TensorViewOpInterface op) {
  auto fail = [&](const Twine &message) { return op->emitError() << message; };
  LayoutSourceRef source = getValueSource(op.getViewSource());
  if (!source) {
    return fail("missing layout for the source of a view");
  }
  Value result = op->getResult(0);
  MLIR_ASSIGN_OR_RETURN(ExprVector shape, relations.getShape(result));
  std::optional<SmallVector<Range>> window = op.getViewWindow();
  if (!window) {
    source = source->reshape(shape);
    if (!source) {
      return fail("reshape is not a re-indexing of the operand layout");
    }
    valueSources[result] = source;
    return success();
  }
  // The window takes `size` elements by `stride` from each offset. A runtime
  // offset shifts the view offset, which the boundary view computes from the
  // program arguments.
  SmallVector<int64_t> starts, limits, strides;
  ExprVector dynamicStarts;
  for (const Range &range : *window) {
    std::optional<int64_t> size = getConstantIntValue(range.size);
    std::optional<int64_t> stride = getConstantIntValue(range.stride);
    if (!size || !stride) {
      return fail("a slice of dynamic sizes or strides is not normalizable");
    }
    int64_t span = (*size - 1) * *stride + 1;
    strides.push_back(*stride);
    if (std::optional<int64_t> start = getConstantIntValue(range.offset)) {
      starts.push_back(*start);
      limits.push_back(*start + span);
      continue;
    }
    FailureOr<PolyExpr> expression =
        relations.getIndex(cast<Value>(range.offset));
    if (failed(expression) ||
        llvm::any_of(expression->normalize().getVariables(),
                     [&](VariableId variable) {
                       return variable >= relations.getNumArgumentSymbols();
                     })) {
      return fail("dynamic slice start is not computable from the program "
                  "arguments");
    }
    dynamicStarts.push_back(*expression);
    starts.push_back(ShapedType::kDynamic);
    limits.push_back(span);
  }
  source = source->slice(starts, limits, strides, dynamicStarts);
  if (!source) {
    return fail("slice pattern is not representable as a strided view");
  }
  if (ExprVector(source->getShape()) != shape) {
    source = source->reshape(shape);
    if (!source) {
      return fail("reshape is not a re-indexing of the operand layout");
    }
  }
  valueSources[result] = source;
  return success();
}

LogicalResult LayoutNormalization::processOperation(Operation *op) {
  auto fail = [&](const Twine &message) { return op->emitError() << message; };
  // An operation without tensor results, such as a scalar constant supplying
  // a splat, carries no layout. Scalar results computed from tensor operands
  // let tensor elements escape the computation, unless they are dimensions.
  if (llvm::none_of(op->getResultTypes(), llvm::IsaPred<RankedTensorType>)) {
    if (op->getNumResults() != 0 &&
        llvm::any_of(op->getOperandTypes(), llvm::IsaPred<RankedTensorType>) &&
        !isa<ShapedDimOpInterface, ValueBoundsOpInterface>(op)) {
      return fail("an operation that reads tensor elements into scalars is "
                  "not normalizable");
    }
    return success();
  }
  if (auto view = dyn_cast<TensorViewOpInterface>(op)) {
    return propagateView(view);
  }
  if (auto segmentedOp = dyn_cast<SegmentedOpInterface>(op)) {
    SmallVector<LayoutSourceRef> inputs;
    for (Value input : segmentedOp.getSegmentOperands()) {
      LayoutSourceRef source = getValueSource(input);
      if (!source) {
        return fail("missing layout for a concatenation operand");
      }
      inputs.push_back(source);
    }
    LayoutSourceRef result = LayoutSource::getSegmented(
        segmentedOp.getSegmentedDimension(), inputs,
        llvm::to_vector(llvm::seq<unsigned>(0, inputs.size())));
    if (!result) {
      return fail("cannot build the layout of the concatenation");
    }
    valueSources[op->getResult(0)] = result;
    return success();
  }

  // The scan_slice body is lowered against loop-carried tiles; only the final
  // carry joins the graph iteration space. Streaming results are stored inside
  // the scan loop.
  if (auto scanSliceOp = dyn_cast<ScanSliceOp>(op)) {
    for (Value input : scanSliceOp.getInputs().drop_front()) {
      if (!boundary.isInput(input)) {
        return fail("scan_slice inputs must be boundary tensors");
      }
    }
    for (Value result : scanSliceOp.getResults().drop_front()) {
      if (!result.hasOneUse() ||
          !boundary.boundaryOps.contains(*result.user_begin())) {
        return fail("scan_slice side results must have one boundary store");
      }
    }
    Value initialCarry = scanSliceOp.getInputs().front();
    LayoutSourceRef carry = getValueSource(initialCarry);
    if (!carry) {
      return fail("missing layout for the scan_slice carry");
    }
    std::optional<SmallVector<ExprVector>> carrySeams = carry->getSeams();
    if (!carrySeams || llvm::any_of(*carrySeams, [](const ExprVector &seams) {
          return !seams.empty();
        })) {
      return fail("the scan_slice carry is concatenated along a dimension");
    }
    MLIR_ASSIGN_OR_RETURN(ExprVector carryShape,
                          relations.getShape(initialCarry));
    if (carryShape != carry->getShape()) {
      carry = carry->reshape(carryShape);
      if (!carry) {
        return fail("cannot express the scan_slice carry in its own shape");
      }
    }

    valueSources[scanSliceOp.getResult(0)] = LayoutSource::getScanSlice(carry);
    return success();
  }

  // A constant whose elements differ has no layout of its own.
  Attribute constant;
  if (matchPattern(op, m_Constant(&constant)) &&
      !isa<SplatElementsAttr>(constant)) {
    return fail("a constant tensor that is no splat is not normalizable");
  }
  if (auto domain = dyn_cast<IterationDomainOpInterface>(op)) {
    return propagateIterationDomain(domain);
  }
  // Any other operation has no layout, so a computation that reads its
  // results does not normalize.
  return success();
}

//===----------------------------------------------------------------------===//
// Normalization
//===----------------------------------------------------------------------===//

FailureOr<SmallVector<NormalizedResults>>
LayoutNormalization::normalize(ArrayRef<unsigned> outputs) const {
  auto fail = [&](const Twine &message) {
    return boundary.op->emitError(message);
  };
  if (outputs.empty()) {
    return fail("normalization requires at least one result");
  }
  PolyExprContext &ctx = relations.getContext();

  // Streaming scan_slice results are stored inside the scan loop, so they keep
  // null entries. Every other result pairs its layout with the layout of its
  // destination buffer, and the pair is transformed as one.
  NormalizedResults result;
  result.outputs.assign(outputs.begin(), outputs.end());
  result.sources.resize(outputs.size());
  result.views.resize(outputs.size());
  SmallVector<size_t> stored;
  SmallVector<Value> storedValues;
  SmallVector<LayoutSourceRef> pairs;
  for (auto [position, output] : llvm::enumerate(outputs)) {
    const BoundaryTensor &tensor = boundary.outputs[output];
    if (isStreamingScanSliceResult(tensor.value)) {
      continue;
    }
    LayoutSourceRef layout = getValueSource(tensor.value);
    FailureOr<LayoutSourceRef> destination =
        getBufferLeaf(layouts, tensor.buffer);
    if (!layout || failed(destination)) {
      return fail("missing the layout of a program result");
    }
    stored.push_back(position);
    storedValues.push_back(tensor.value);
    pairs.push_back(LayoutSource::getComposite({layout, *destination}));
  }
  if (stored.empty()) {
    return SmallVector<NormalizedResults>{std::move(result)};
  }

  if (stored.size() > 1) {
    SmallVector<llvm::DenseSet<Value>> ancestry(storedValues.size());
    for (auto [value, ancestors] : llvm::zip_equal(storedValues, ancestry)) {
      collectAncestors(value, ancestors);
    }
    // Results that depend on no common program input, iota, or scan_slice are
    // independent computations.
    if (llvm::none_of(ancestry.front(), [&](Value value) {
          Operation *definingOp = value.getDefiningOp();
          return (boundary.isInput(value) ||
                  isa_and_present<ScanSliceOp>(definingOp) ||
                  isIndexing(definingOp)) &&
                 llvm::all_of(llvm::drop_begin(ancestry),
                              [&](const llvm::DenseSet<Value> &ancestors) {
                                return ancestors.contains(value);
                              });
        })) {
      return fail("results depend on no common program input; split the "
                  "results into multiple TensorIR graphs");
    }
    // Each result returns to the coordinates its def chain starts from, up to
    // a value that another result depends on.
    for (size_t index = 0; index < pairs.size(); ++index) {
      auto isShared = [&](Value ancestor) {
        return llvm::any_of(
            llvm::seq<size_t>(0, ancestry.size()), [&](size_t other) {
              return other != index && ancestry[other].contains(ancestor);
            });
      };
      pairs[index] =
          peel(storedValues[index], pairs[index], isShared, relations);
    }
  }

  // The iteration space joins the shapes of the highest rank per dimension,
  // as a computation joins the shapes of its results: equal extents, or a
  // unit extent that yields to the other. It starts from the first of these
  // shapes, so a single result keeps its own. Every result lifts into it.
  auto byRank = [](LayoutSourceRef lhs, LayoutSourceRef rhs) {
    return lhs->getShape().size() < rhs->getShape().size();
  };
  ExprVector space((*llvm::max_element(pairs, byRank))->getShape());
  for (LayoutSourceRef pair : pairs) {
    ArrayRef<PolyExpr> shape = pair->getShape();
    if (shape.size() != space.size()) {
      continue;
    }
    for (auto [joined, extent] : llvm::zip_equal(space, shape)) {
      if (joined == extent || extent.isOne()) {
        continue;
      }
      if (!joined.isOne()) {
        return fail("result shapes do not join into one iteration space; "
                    "split the results into multiple TensorIR graphs");
      }
      joined = extent;
    }
  }
  SmallVector<LayoutSourceRef> combined(2 * pairs.size());
  for (auto [index, pair] : llvm::enumerate(pairs)) {
    pair = liftToShape(pair, space);
    if (!pair) {
      return fail("a result does not lift into the shared iteration space; "
                  "split the results into multiple TensorIR graphs");
    }
    combined[index] = pair->getSource(0);
    combined[pairs.size() + index] = pair->getSource(1);
  }

  // Each piece between the seams of the results is normalized on its own,
  // and writes its own part of every result.
  LayoutSourceRef root = LayoutSource::getComposite(combined);
  std::optional<SmallVector<ExprVector>> seams = root->getSeams();
  if (!seams) {
    return fail("cannot order the seams of the concatenations of the results");
  }
  SmallVector<LayoutSourceRef> pieces{root};
  for (auto [dim, dimSeams] : llvm::enumerate(*seams)) {
    if (dimSeams.empty()) {
      continue;
    }
    if (stored.size() != outputs.size()) {
      return fail("a concatenation splits a group with streaming scan_slice "
                  "results");
    }
    // A destination view that is uniform along the dimension would be written
    // by every piece.
    for (LayoutSourceRef view : ArrayRef(combined).drop_front(pairs.size())) {
      if (llvm::all_of(
              view->getLayout().getDim(dim).leaves,
              [](const LayoutLeaf &leaf) { return leaf.stride.isZero(); })) {
        return fail("a result is projected along a concatenated dimension");
      }
    }
    ExprVector bounds{PolyExpr::getConstant(ctx, 0)};
    llvm::append_range(bounds, dimSeams);
    bounds.push_back(root->getShape()[dim]);
    SmallVector<LayoutSourceRef> split;
    for (LayoutSourceRef piece : pieces) {
      for (size_t index = 0; index + 1 < bounds.size(); ++index) {
        LayoutSourceRef restricted = piece->restrict(
            dim, bounds[index], bounds[index + 1] - bounds[index]);
        if (!restricted) {
          return fail("cannot restrict the results to a range between the "
                      "seams of a concatenation");
        }
        split.push_back(restricted);
      }
    }
    pieces = std::move(split);
  }

  SmallVector<NormalizedResults> normalizedPieces;
  for (LayoutSourceRef piece : pieces) {
    LayoutSourceRef normalized = piece->normalize();
    if (!normalized || normalized->getKind() != LayoutSource::Kind::Composite ||
        normalized->size() != combined.size()) {
      return fail(
          "failed to normalize the graph into a common iteration space");
    }
    NormalizedResults &pieceResult = normalizedPieces.emplace_back(
        NormalizedResults{result.outputs, result.sources, result.views});
    for (auto [index, position] : llvm::enumerate(stored)) {
      pieceResult.sources[position] = normalized->getSource(index);
      pieceResult.views[position] =
          normalized->getSource(stored.size() + index);
      // Tiling assigns each element of a projected dimension to one tile,
      // which requires a static extent.
      LayoutSourceRef view = pieceResult.views[position];
      for (auto [extent, dim] :
           llvm::zip_equal(view->getShape(), view->getLayout().getDims())) {
        if (!extent.isConstant() && dim.getStride().getConstantInt64() == 0) {
          return fail("a result is projected along a dynamic dimension of the "
                      "shared iteration space");
        }
      }
    }
  }
  return normalizedPieces;
}

FailureOr<std::unique_ptr<LayoutNormalization>>
LayoutNormalization::propagate(const ProgramBoundary &boundary,
                               const ShapeOracle &relations) {
  auto analysis = std::unique_ptr<LayoutNormalization>(
      new LayoutNormalization(boundary, relations));
  // Normalization queries shapes speculatively; contradictions are reported
  // here, once, rather than by whichever query first touches them.
  if (failed(analysis->relations.verify())) {
    return failure();
  }
  for (const BoundaryTensor &input : boundary.inputs) {
    MLIR_ASSIGN_OR_RETURN(analysis->valueSources[input.value],
                          getBufferLeaf(analysis->layouts, input.buffer));
  }
  if (llvm::range_size(boundary.body->getOps<ScanSliceOp>()) > 1) {
    return boundary.op->emitError(
        "layout propagation supports at most one top-level scan_slice");
  }
  for (Operation &op : *boundary.body) {
    if (!boundary.boundaryOps.contains(&op) &&
        failed(analysis->processOperation(&op))) {
      return failure();
    }
  }
  return analysis;
}
