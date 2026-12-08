// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/// Reconstructs computation over the shared iteration spaces established by
/// LayoutNormalization. Every normalized boundary layout is strided, so each
/// boundary view is one memref.reinterpret_cast of its function argument; an
/// isolated nv_tensor_ir.compute loads the views through
/// bufferization.to_tensor and encloses the computation with
/// projected-permutation indexing. Broadcast views are explicit broadcasts
/// inside the computation, and each result is materialized into a destination
/// view. Views fold into the layouts of their sources. Every other operation is
/// rebuilt through IterationDomainOpInterface::buildSegments over the loops of
/// its normalized layout, each operand in its own layout; a result dimension
/// that enumerates no loop is a unit dimension, which the results broadcast.

#include "tensor_ir/Analysis/LayoutPropagation.h"
#include "tensor_ir/Dialect/TensorIR.h"
#include "tensor_ir/Transform/Passes.h" // IWYU pragma: keep
#include "tensor_ir/Utils/Utils.h"

#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/RegionUtils.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/Support/Debug.h"

#include "BoundaryChains.h"

#define DEBUG_TYPE "tir-normalize"

using namespace mlir;
using namespace mlir::nv_tensor_ir;
using namespace mlir::nv_tensor_ir::normalization;

namespace mlir::nv_tensor_ir {

#define GEN_PASS_DEF_NORMALIZEPASS
#include "tensor_ir/Transform/Passes.h.inc"
} // namespace mlir::nv_tensor_ir

using ExprVector = SmallVector<PolyExpr>;

/// Computes the tensor type for a value defined over a symbolic iteration space.
static RankedTensorType makeTensorType(ArrayRef<PolyExpr> shape,
                                       Type elementType) {
  auto extents = llvm::map_to_vector(shape, [](const PolyExpr &extent) {
    return extent.normalize().getConstantInt64().value_or(ShapedType::kDynamic);
  });
  return RankedTensorType::get(extents, elementType);
}

namespace {
/// Rewrites one normalized group of results of a bufferized TensorIR program
/// into an nv_tensor_ir.compute that reads views of its boundary buffers and
/// stores into them.
class ProgramNormalizer {
public:
  /// `sharedDestinations` holds when other computations write other parts
  /// of the destinations of the results.
  ProgramNormalizer(FunctionOpInterface function,
                    const LayoutNormalization &analysis,
                    NormalizedResults normalized, bool sharedDestinations)
      : function(function), analysis(analysis),
        relations(analysis.getShapeOracle()), normalized(std::move(normalized)),
        sharedDestinations(sharedDestinations) {
    for (const BoundaryTensor &input : analysis.getBoundary().inputs) {
      boundaryInputs.insert(input.value);
      bufferLoads.try_emplace(cast<BlockArgument>(input.buffer), input.value);
    }
  }

  /// Forms the computation and stores its results into their destination views.
  LogicalResult run();

private:
  //===--------------------------------------------------------------------===//
  // Extent and buffer view construction helpers
  //===--------------------------------------------------------------------===//

  /// Generates index SSA values for dynamic extents in `shape`. Extents are
  /// instantiated once exterior to the computation and passed in as inputs.
  ///
  /// Returns an empty list if all dimensions are static or if any extent lacks
  /// a bound runtime source in the program. Operations require either a fully
  /// populated `dynamic_dims` list or none, preserving input precision when
  /// origins are missing.
  SmallVector<Value> getDynamicDims(Location loc, ArrayRef<PolyExpr> shape);

  /// The runtime value of the dynamic extent `key`, or null when it has none.
  Value getExtentValue(Location loc, const PolyExpr &key);

  /// Each extent of `shape` as a constant, as its runtime value, or null when
  /// it is dynamic without a runtime value.
  SmallVector<OpFoldResult> getSizes(Location loc, ArrayRef<PolyExpr> shape);

  /// The view of its buffer that the normalized tensor leaf `expected`
  /// describes.
  FailureOr<BoundaryViewParams>
  getBoundaryViewParams(const LayoutSourceRef &expected);

  /// Broadcasts the unit dimensions of `value` to their extents in `shape`, if
  /// any of these extents is not one.
  Value broadcast(Location loc, Value value, ArrayRef<PolyExpr> shape);

  //===--------------------------------------------------------------------===//
  // IR materialization
  //===--------------------------------------------------------------------===//

  FailureOr<Value> materialize(Value value, const LayoutSourceRef &expected);
  FailureOr<Value> materializeBoundary(Value input,
                                       const LayoutSourceRef &expected);
  FailureOr<Value> materializeSegmented(SegmentedOpInterface op,
                                        const LayoutSourceRef &expected);
  FailureOr<Value> materializeScanSlice(ScanSliceOp scanOp, Value value,
                                        const LayoutSourceRef &expected);
  /// Builds `op` over the iteration domain of its normalized layout
  /// `expected` through IterationDomainOpInterface::buildSegments.
  ///
  /// Over parallel loops, `expected` is the composite of the layouts of the
  /// inputs of `op` and of the iotas of the loops it indexes, in the
  /// coordinates of its results. Each input materializes in its layout, and
  /// `op` is built over one segment with identity maps.
  ///
  /// With reduction loops, `expected` is the domain, or the composite of the
  /// segments of a domain that a concatenation splits, followed by the layout
  /// of the accumulator unless the accumulator starts anew. Each input
  /// materializes in its own layout. A segment numbers the loops that its
  /// inputs enumerate or its iotas index; a result dimension of another loop
  /// is a unit dimension, along which the results broadcast afterwards.
  FailureOr<Value> materializeDomain(IterationDomainOpInterface op, Value value,
                                     const LayoutSourceRef &expected);
  /// The index of a loop that `op` reads, whose iota leaf is `leaf`, as an
  /// affine expression of the loops `loopList` that the dimensions of the leaf
  /// enumerate.
  FailureOr<AffineExpr> getLoopIndex(Operation *op, const LayoutSourceRef &leaf,
                                     ArrayRef<unsigned> loopList);

  /// Projects `value`, which is uniform along the broadcast dimensions of a
  /// boundary view, to the extents `shape` of the view.
  FailureOr<Value> project(Location loc, Value value, ArrayRef<PolyExpr> shape);

  Value lookupCache(Value value, const LayoutSourceRef &expected);
  void insertCache(Value value, const LayoutSourceRef &expected, Value result);

  FunctionOpInterface function;
  const LayoutNormalization &analysis;
  const ShapeOracle &relations;
  NormalizedResults normalized;
  bool sharedDestinations;
  /// The values loading the boundary inputs.
  llvm::DenseSet<Value> boundaryInputs;
  /// The first load of each input buffer. A boundary leaf names its buffer,
  /// not the value loading it, so every load of the buffer materializes
  /// through this one.
  llvm::DenseMap<BlockArgument, Value> bufferLoads;

  /// IR builder targeting metadata operations placed outside the computation.
  std::unique_ptr<OpBuilder> boundary;
  /// IR builder targeting operations within the normalized computation.
  std::unique_ptr<OpBuilder> interior;

  SmallVector<std::pair<PolyExpr, Value>> extentCache;
  MaterializationCache symbolValues;
  /// Symbols materialized for the views of each boundary buffer.
  llvm::DenseMap<Value, MaterializationCache> viewSymbolValues;
  /// The materializations of each value, one per layout. `materialize` caches
  /// the value it returns; `materializeDomain` caches the other results of
  /// its operation.
  llvm::DenseMap<Value, SmallVector<std::pair<LayoutSourceRef, Value>, 1>>
      valueCache;
  /// The clone of the program's scan_slice, which yields the streaming
  /// results.
  Operation *scanClone = nullptr;
};

} // namespace

//===----------------------------------------------------------------------===//
// Extent and buffer view construction helpers
//===----------------------------------------------------------------------===//

Value ProgramNormalizer::getExtentValue(Location loc, const PolyExpr &key) {
  auto it = llvm::find_if(
      extentCache, [&](const auto &entry) { return entry.first == key; });
  if (it != extentCache.end()) {
    return it->second;
  }
  FailureOr<OpFoldResult> value =
      relations.materialize(*boundary, loc, key, symbolValues);
  if (failed(value)) {
    LLVM_DEBUG(llvm::dbgs() << "no runtime origin for extent " << key << "\n");
    return Value();
  }
  extentCache.emplace_back(key, cast<Value>(*value));
  return cast<Value>(*value);
}

SmallVector<Value> ProgramNormalizer::getDynamicDims(Location loc,
                                                     ArrayRef<PolyExpr> shape) {
  SmallVector<Value> result;
  for (const PolyExpr &extent : shape) {
    PolyExpr key = extent.normalize();
    if (key.isConstant()) {
      continue;
    }
    Value value = getExtentValue(loc, key);
    if (!value) {
      return {};
    }
    result.push_back(value);
  }
  return result;
}

SmallVector<OpFoldResult>
ProgramNormalizer::getSizes(Location loc, ArrayRef<PolyExpr> shape) {
  return llvm::map_to_vector(
      shape, [&](const PolyExpr &extent) -> OpFoldResult {
        PolyExpr key = extent.normalize();
        if (std::optional<int64_t> constant = key.getConstantInt64()) {
          return interior->getIndexAttr(*constant);
        }
        return getExtentValue(loc, key);
      });
}

FailureOr<BoundaryViewParams>
ProgramNormalizer::getBoundaryViewParams(const LayoutSourceRef &expected) {
  FailureOr<BoundaryViewParams> params =
      nv_tensor_ir::getBoundaryViewParams(*expected);
  if (failed(params)) {
    return function.emitError()
           << "normalized view " << expected->getLayout().toDebugString()
           << " of a boundary buffer is not strided";
  }
  return params;
}

Value ProgramNormalizer::broadcast(Location loc, Value value,
                                   ArrayRef<PolyExpr> shape) {
  auto type = cast<RankedTensorType>(value.getType());
  if (llvm::none_of(llvm::seq<int64_t>(0, type.getRank()), [&](int64_t dim) {
        return type.getDimSize(dim) == 1 && !shape[dim].isOne();
      })) {
    return value;
  }
  return BroadcastOp::create(*interior, loc,
                             makeTensorType(shape, type.getElementType()),
                             value, getDynamicDims(loc, shape))
      .getResult();
}

FailureOr<Value> ProgramNormalizer::project(Location loc, Value value,
                                            ArrayRef<PolyExpr> shape) {
  auto type = cast<RankedTensorType>(value.getType());
  RankedTensorType projected = makeTensorType(shape, type.getElementType());
  if (type == projected) {
    return value;
  }
  if (auto broadcast = value.getDefiningOp<BroadcastOp>();
      broadcast && broadcast.getInput().getType() == projected) {
    return broadcast.getInput();
  }
  if (!projected.hasStaticShape()) {
    return emitError(loc) << "cannot project a normalized result onto the "
                             "dynamic destination "
                          << projected;
  }
  SmallVector<int64_t> zeros(projected.getRank(), 0);
  SmallVector<int64_t> ones(projected.getRank(), 1);
  return SliceOp::create(*interior, loc, projected, value, zeros,
                         projected.getShape(), ones)
      .getResult();
}

//===----------------------------------------------------------------------===//
// Memoization
//===----------------------------------------------------------------------===//

/// Returns the value materializing `value` in layout `expected`. A value
/// already materialized in a layout that transposes into `expected` is reused
/// through an interior transpose.
Value ProgramNormalizer::lookupCache(Value value,
                                     const LayoutSourceRef &expected) {
  auto it = valueCache.find(value);
  if (it == valueCache.end()) {
    return Value();
  }
  for (const auto &[cachedLayout, result] : it->second) {
    if (cachedLayout == expected) {
      return result;
    }
  }
  for (const auto &[cachedLayout, result] : it->second) {
    std::optional<SmallVector<int64_t>> permutation =
        cachedLayout->getPermutationTo(*expected);
    if (!permutation) {
      continue;
    }
    Type elementType =
        cast<RankedTensorType>(result.getType()).getElementType();
    Value transposed =
        TransposeOp::create(*interior, value.getLoc(),
                            makeTensorType(expected->getShape(), elementType),
                            result, *permutation);
    insertCache(value, expected, transposed);
    return transposed;
  }
  return Value();
}

void ProgramNormalizer::insertCache(Value value,
                                    const LayoutSourceRef &expected,
                                    Value result) {
  valueCache[value].emplace_back(expected, result);
}

//===----------------------------------------------------------------------===//
// Boundary view generation
//===----------------------------------------------------------------------===//

FailureOr<Value>
ProgramNormalizer::materializeBoundary(Value input,
                                       const LayoutSourceRef &expected) {
  FailureOr<BoundaryViewParams> params = getBoundaryViewParams(expected);
  if (failed(params)) {
    return failure();
  }
  auto argument = cast<BlockArgument>(params->buffer);
  FailureOr<Value> buffer =
      createBoundaryView(*boundary, input.getLoc(), *params, relations,
                         viewSymbolValues[argument]);
  if (failed(buffer)) {
    return failure();
  }
  Value loaded = input;
  if (*buffer != argument) {
    auto bufferType = cast<MemRefType>(buffer->getType());
    loaded = bufferization::ToTensorOp::create(
        *boundary, input.getLoc(),
        RankedTensorType::get(bufferType.getShape(),
                              bufferType.getElementType()),
        *buffer);
  }
  return broadcast(input.getLoc(), loaded, expected->getShape());
}

//===----------------------------------------------------------------------===//
// Internal value producers
//===----------------------------------------------------------------------===//

FailureOr<Value>
ProgramNormalizer::materializeSegmented(SegmentedOpInterface op,
                                        const LayoutSourceRef &expected) {
  // Each computation lies between the seams of the segmented operations, so
  // it reads one segment operand.
  if (expected->getKind() != LayoutSource::Kind::Segmented ||
      expected->size() != 1) {
    return op->emitOpError("is not resolved to one segment in its computation");
  }
  unsigned operand = expected->getSegmentOperands().front();
  ValueRange operands = op.getSegmentOperands();
  if (operand >= operands.size()) {
    return op->emitOpError() << "has no segment operand #" << operand;
  }
  return materialize(operands[operand], expected->getSource(0));
}

FailureOr<Value>
ProgramNormalizer::materializeScanSlice(ScanSliceOp scanOp, Value value,
                                        const LayoutSourceRef &expected) {
  if (expected->getKind() != LayoutSource::Kind::ScanSlice) {
    return scanOp.emitError("expected a scan_slice layout");
  }
  // A node that differs from its carry by unit dimensions reshapes the scan
  // result in the carry's shape, so the scan_slice is cloned once.
  ArrayRef<PolyExpr> shape = expected->getShape();
  if (shape != expected->getCarry()->getShape()) {
    FailureOr<Value> result =
        materialize(value, LayoutSource::getScanSlice(expected->getCarry()));
    if (failed(result)) {
      return failure();
    }
    Type elementType =
        cast<RankedTensorType>(result->getType()).getElementType();
    return ReshapeOp::create(*interior, scanOp.getLoc(),
                             makeTensorType(shape, elementType), *result,
                             getDynamicDims(scanOp.getLoc(), shape))
        .getResult();
  }
  Value carry = scanOp.getInputs().front();
  FailureOr<Value> normalizedCarry = materialize(carry, expected->getCarry());
  if (failed(normalizedCarry)) {
    return failure();
  }
  IRMapping mapping;
  mapping.map(carry, *normalizedCarry);
  scanClone = interior->clone(*scanOp, mapping);
  return scanClone->getResult(cast<OpResult>(value).getResultNumber());
}

FailureOr<AffineExpr>
ProgramNormalizer::getLoopIndex(Operation *op, const LayoutSourceRef &leaf,
                                ArrayRef<unsigned> loopList) {
  if (!leaf->isSynthetic()) {
    return op->emitOpError("expected the iota layout of an indexed loop");
  }
  std::optional<int64_t> offset = leaf->getOffset().getConstantInt64();
  if (!offset) {
    return op->emitOpError("indexes a loop at a dynamic offset");
  }
  MLIRContext *context = op->getContext();
  AffineExpr index = getAffineConstantExpr(*offset, context);
  for (auto [dim, loop] :
       llvm::zip_equal(leaf->getLayout().getDims(), loopList)) {
    if (dim.leaves.size() > 1) {
      return op->emitOpError("indexes a loop that normalizes into grouped "
                             "dimensions");
    }
    std::optional<int64_t> stride = dim.getStride().getConstantInt64();
    if (!stride) {
      return op->emitOpError("indexes a loop by a dynamic stride");
    }
    if (*stride != 0) {
      index = index + getAffineDimExpr(loop, context) * *stride;
    }
  }
  return index;
}

FailureOr<Value>
ProgramNormalizer::materializeDomain(IterationDomainOpInterface op, Value value,
                                     const LayoutSourceRef &expected) {
  Location loc = op->getLoc();
  MLIRContext *context = op->getContext();
  PolyExpr one = PolyExpr::getConstant(relations.getContext(), 1);
  SmallVector<OpOperand *> accumulators = op.getAccumulators();
  SmallVector<unsigned> indexed = op.getIndexedLoops();
  SmallVector<OpOperand *> inputs;
  SmallVector<AffineMap> inputMaps;
  for (auto [operand, map] :
       llvm::zip_equal(op.getDataOperands(), op.getOperandIndexingMaps())) {
    if (isa<RankedTensorType>(operand->get().getType()) &&
        !llvm::is_contained(accumulators, operand)) {
      inputs.push_back(operand);
      inputMaps.push_back(map);
    }
  }
  // Scalar data operands keep their values, with maps without results.
  auto appendOperands = [&](DomainSegment &segment, ArrayRef<Value> values,
                            ArrayRef<AffineMap> maps, unsigned numLoops) {
    auto value = values.begin();
    auto map = maps.begin();
    for (OpOperand *operand : op.getDataOperands()) {
      if (llvm::is_contained(accumulators, operand)) {
        continue;
      }
      if (llvm::is_contained(inputs, operand)) {
        segment.operands.push_back(*value++);
        segment.operandMaps.push_back(*map++);
        continue;
      }
      segment.operands.push_back(operand->get());
      segment.operandMaps.push_back(AffineMap::get(numLoops, 0, context));
    }
  };

  ArrayRef<PolyExpr> shape = expected->getShape();
  SmallVector<DomainSegment, 1> segments;
  // The result shape of the segments, with unit dimensions where no loop of
  // a segment enumerates a result dimension.
  ExprVector unitShape(shape);
  LayoutSourceRef accumulatorLayout = nullptr;
  if (!op.hasReductionLoops()) {
    size_t numChildren = inputs.size() + indexed.size();
    ArrayRef<LayoutSourceRef> children;
    if (numChildren == 1) {
      children = ArrayRef(expected);
    } else if (numChildren > 1 &&
               expected->getKind() == LayoutSource::Kind::Composite) {
      children = expected->getSources();
    }
    if (children.size() != numChildren) {
      return op->emitOpError("expected one layout per input and index");
    }
    unsigned rank = shape.size();
    AffineMap identity = AffineMap::getMultiDimIdentityMap(rank, context);
    SmallVector<Value> values;
    for (auto [input, child] : llvm::zip(inputs, children)) {
      FailureOr<Value> materialized = materialize(input->get(), child);
      if (failed(materialized)) {
        return failure();
      }
      values.push_back(*materialized);
    }
    DomainSegment &segment = segments.emplace_back();
    appendOperands(segment, values,
                   SmallVector<AffineMap>(values.size(), identity), rank);
    segment.resultMap = identity;
    segment.iteratorTypes.assign(rank, utils::IteratorType::parallel);
    segment.loopSizes = getSizes(loc, shape);
    SmallVector<unsigned> loops = llvm::to_vector(llvm::seq<unsigned>(0, rank));
    for (LayoutSourceRef leaf : children.drop_front(inputs.size())) {
      FailureOr<AffineExpr> index = getLoopIndex(op, leaf, loops);
      if (failed(index)) {
        return failure();
      }
      segment.indices.push_back(*index);
    }
  } else {
    SmallVector<LayoutSourceRef> domains{expected};
    if (expected->getKind() == LayoutSource::Kind::Composite) {
      domains.assign(expected->getSources().begin(),
                     expected->getSources().end());
    }
    if (!llvm::all_of(accumulators, [&](OpOperand *accumulator) {
          return analysis.startsAnew(accumulator->get());
        })) {
      if (domains.size() < 2) {
        return op->emitOpError("expected the layout of a domain and "
                               "accumulator");
      }
      accumulatorLayout = domains.pop_back_val();
    }
    for (LayoutSourceRef domain : domains) {
      if (domain->getKind() != LayoutSource::Kind::Domain ||
          domain->size() != inputs.size() + indexed.size()) {
        return op->emitOpError("expected an iteration domain layout");
      }
      ArrayRef<DomainLoop> loops = domain->getLoops();
      SmallVector<AffineExpr> indices;
      for (size_t index = inputs.size(); index < domain->size(); ++index) {
        FailureOr<AffineExpr> loopIndex = getLoopIndex(
            op, domain->getSource(index), domain->getOperandLoops(index));
        if (failed(loopIndex)) {
          return failure();
        }
        indices.push_back(*loopIndex);
      }
      // The segment numbers the loops that an input enumerates or an iota
      // indexes.
      DomainSegment &segment = segments.emplace_back();
      SmallVector<int64_t> numbers(loops.size(), -1);
      ExprVector extents;
      for (unsigned loop : llvm::seq<unsigned>(0, loops.size())) {
        bool emitted = llvm::any_of(llvm::seq<size_t>(0, inputs.size()),
                                    [&](size_t index) {
                                      return llvm::is_contained(
                                          domain->getOperandLoops(index), loop);
                                    }) ||
                       llvm::any_of(indices, [&](AffineExpr index) {
                         return index.isFunctionOfDim(loop);
                       });
        if (emitted) {
          numbers[loop] = segment.iteratorTypes.size();
          segment.iteratorTypes.push_back(loops[loop].iteratorType);
          extents.push_back(loops[loop].extent);
        }
      }
      unsigned numLoops = segment.iteratorTypes.size();
      SmallVector<AffineExpr> renumbered = llvm::map_to_vector(
          llvm::seq<int64_t>(0, loops.size()), [&](int64_t loop) {
            return numbers[loop] < 0 ? getAffineConstantExpr(0, context)
                                     : getAffineDimExpr(numbers[loop], context);
          });
      segment.indices = llvm::map_to_vector(indices, [&](AffineExpr index) {
        return index.replaceDims(renumbered);
      });
      segment.loopSizes = getSizes(loc, extents);
      SmallVector<Value> values;
      SmallVector<AffineMap> maps;
      for (auto [index, input] : llvm::enumerate(inputs)) {
        FailureOr<Value> materialized =
            materialize(input->get(), domain->getSource(index));
        if (failed(materialized)) {
          return failure();
        }
        values.push_back(*materialized);
        SmallVector<unsigned> list = llvm::map_to_vector(
            domain->getOperandLoops(index),
            [&](unsigned loop) -> unsigned { return numbers[loop]; });
        maps.push_back(
            AffineMap::getMultiDimMapWithTargets(numLoops, list, context));
      }
      appendOperands(segment, values, maps, numLoops);
      // A result dimension enumerates one loop, or none as a unit dimension.
      SmallVector<AffineExpr> resultExprs;
      unitShape.clear();
      for (auto [group, extent] :
           llvm::zip_equal(domain->getResultLoops(), domain->getShape())) {
        if (group.size() > 1) {
          return op->emitError(
              "cannot materialize a result dimension of several loops");
        }
        bool unit = group.empty() || numbers[group.front()] < 0;
        resultExprs.push_back(unit ? getAffineConstantExpr(0, context)
                                   : renumbered[group.front()]);
        unitShape.push_back(unit ? one : extent);
      }
      segment.resultMap = AffineMap::get(numLoops, 0, resultExprs, context);
    }
  }

  // An accumulator that starts anew takes the requested shape; any other
  // accumulator adds to each result element once, so the results broadcast no
  // dimension.
  auto getAccumulator = [&](unsigned result,
                            ArrayRef<unsigned> dims) -> FailureOr<Value> {
    Value accumulator = accumulators[result]->get();
    ExprVector requested =
        llvm::map_to_vector(dims, [&](unsigned dim) { return unitShape[dim]; });
    if (!accumulatorLayout) {
      return materialize(accumulator, analysis.getUniformLeaf(requested));
    }
    if (unitShape != ExprVector(shape)) {
      return op->emitError("cannot accumulate into a broadcast result");
    }
    SmallVector<unsigned> sorted(dims);
    llvm::sort(sorted);
    LayoutSourceRef layout = accumulatorLayout;
    ExprVector sortedShape = llvm::map_to_vector(
        sorted, [&](unsigned dim) { return unitShape[dim]; });
    if (ExprVector(layout->getShape()) != sortedShape) {
      layout = layout->reshape(sortedShape);
    }
    SmallVector<int64_t> order =
        llvm::map_to_vector(dims, [&](unsigned dim) -> int64_t {
          return llvm::find(sorted, dim) - sorted.begin();
        });
    if (layout && !llvm::is_sorted(order)) {
      layout = layout->transpose(order);
    }
    if (!layout) {
      return op->emitError("cannot read the accumulator in the requested "
                           "order");
    }
    return materialize(accumulator, layout);
  };
  FailureOr<SmallVector<Value>> results =
      op.buildSegments(*interior, segments, getAccumulator);
  if (failed(results)) {
    return failure();
  }
  Value requested;
  for (auto [original, result] : llvm::zip_equal(op->getResults(), *results)) {
    Value broadcasted = broadcast(loc, result, shape);
    if (original == value) {
      requested = broadcasted;
    } else {
      insertCache(original, expected, broadcasted);
    }
  }
  assert(requested && "requested value is not a result of its defining op");
  return requested;
}

//===----------------------------------------------------------------------===//
// Operation lowering dispatch
//===----------------------------------------------------------------------===//

FailureOr<Value>
ProgramNormalizer::materialize(Value value, const LayoutSourceRef &expected) {
  if (!expected) {
    return function->emitError() << "missing normalized layout for a value";
  }
  if (boundaryInputs.contains(value)) {
    value = bufferLoads.lookup(cast<BlockArgument>(expected->getBuffer()));
  }
  if (Value cached = lookupCache(value, expected)) {
    return cached;
  }

  Operation *op = value.getDefiningOp();
  FailureOr<Value> result = [&]() -> FailureOr<Value> {
    if (boundaryInputs.contains(value)) {
      return materializeBoundary(value, expected);
    }
    // Views are eliminated here; their geometric transforms are subsumed
    // into `expected` and materialized on external boundary views.
    if (auto view = dyn_cast<TensorViewOpInterface>(op)) {
      return materialize(view.getViewSource(), expected);
    }
    if (auto segmentedOp = dyn_cast<SegmentedOpInterface>(op)) {
      return materializeSegmented(segmentedOp, expected);
    }
    if (auto scanOp = dyn_cast<ScanSliceOp>(op)) {
      return materializeScanSlice(scanOp, value, expected);
    }
    if (auto domain = dyn_cast<IterationDomainOpInterface>(op)) {
      return materializeDomain(domain, value, expected);
    }
    return op->emitError("unsupported operation in normalized computation");
  }();

  if (succeeded(result)) {
    insertCache(value, expected, *result);
  }
  return result;
}

//===----------------------------------------------------------------------===//
// Normalization pass driver
//===----------------------------------------------------------------------===//

/// Removes operations whose results are unused. `block` is ordered by
/// dominance, so a reverse traversal removes unused producers after all their
/// dead users are erased.
static void eraseUnusedOperations(Block &block) {
  for (Operation &op : llvm::make_early_inc_range(llvm::reverse(block))) {
    if (op.getNumResults() != 0 &&
        llvm::all_of(op.getResults(),
                     [](Value value) { return value.use_empty(); })) {
      op.erase();
    }
  }
}

LogicalResult ProgramNormalizer::run() {
  const ProgramBoundary &programBoundary = analysis.getBoundary();
  Location loc = function.getLoc();
  SmallVector<const BoundaryTensor *> outputs =
      llvm::map_to_vector(normalized.outputs, [&](unsigned index) {
        return &programBoundary.outputs[index];
      });

  // Ordinary results use the shared iteration space; streaming results retain
  // their complete history shapes.
  SmallVector<Type> resultTypes;
  for (auto [output, source] : llvm::zip_equal(outputs, normalized.sources)) {
    if (!source) {
      resultTypes.push_back(output->value.getType());
      continue;
    }
    Type elementType =
        cast<RankedTensorType>(output->value.getType()).getElementType();
    resultTypes.push_back(makeTensorType(source->getShape(), elementType));
  }

  OpBuilder builder(function.getFunctionBody().front().getTerminator());
  auto compute = ComputeOp::create(builder, loc, resultTypes, ValueRange{});
  Block *body = &compute.getBody().emplaceBlock();

  boundary = std::make_unique<OpBuilder>(compute);
  interior = std::make_unique<OpBuilder>(body, body->end());

  // Ordinary results are uniform along the dimensions their destination
  // views broadcast, so they are projected to the destination extents. The
  // destination views follow the views that the results read.
  SmallVector<BoundaryViewParams> destinations(outputs.size());
  SmallVector<Value> yielded(outputs.size());
  for (auto [index, output] : llvm::enumerate(outputs)) {
    if (!normalized.sources[index]) {
      continue;
    }
    FailureOr<Value> value =
        materialize(output->value, normalized.sources[index]);
    if (failed(value)) {
      return failure();
    }
    FailureOr<BoundaryViewParams> params =
        getBoundaryViewParams(normalized.views[index]);
    if (failed(params)) {
      return failure();
    }
    FailureOr<Value> projected = project(loc, *value, params->sizes);
    if (failed(projected)) {
      return failure();
    }
    compute.getResult(index).setType(projected->getType());
    destinations[index] = std::move(*params);
    yielded[index] = *projected;
  }
  SmallVector<Value> destinationBuffers(outputs.size());
  for (auto [index, output] : llvm::enumerate(outputs)) {
    if (!normalized.sources[index]) {
      continue;
    }
    FailureOr<Value> buffer = createBoundaryView(
        *boundary, output->bridge->getLoc(), destinations[index], relations,
        viewSymbolValues[cast<BlockArgument>(destinations[index].buffer)]);
    if (failed(buffer)) {
      return failure();
    }
    destinationBuffers[index] = *buffer;
  }
  // Streaming results come from the scan_slice clone that the ordinary results
  // depending on it materialized, and are stored into their output arguments.
  for (auto [index, output] : llvm::enumerate(outputs)) {
    if (normalized.sources[index]) {
      continue;
    }
    if (!scanClone) {
      return output->value.getDefiningOp()->emitError(
          "streaming scan_slice result requires a non-streaming result in its "
          "computation that depends on the scan_slice");
    }
    destinationBuffers[index] = cast<BlockArgument>(output->buffer);
    yielded[index] =
        scanClone->getResult(cast<OpResult>(output->value).getResultNumber());
  }
  YieldOp::create(*interior, loc, yielded);
  // Projection leaves the broadcasts of projected results unused.
  eraseUnusedOperations(*body);

  // Interior construction references exterior boundary views, scalars, and
  // extents directly. Pass them in as explicit inputs and rematerialize
  // constants inside the computation.
  IRRewriter rewriter(function.getContext());
  SmallVector<Value> inputs = makeRegionIsolatedFromAbove(
      rewriter, compute.getBody(),
      [](Operation *op) { return op->hasTrait<OpTrait::ConstantLike>(); });
  compute.getInputsMutable().assign(inputs);

  // Store each result into its destination view.
  OpBuilder epilogue(function.getContext());
  epilogue.setInsertionPointAfter(compute);
  for (auto [result, buffer, output] :
       llvm::zip_equal(compute.getResults(), destinationBuffers, outputs)) {
    bufferization::MaterializeInDestinationOp::create(
        epilogue, output->bridge->getLoc(), /*result=*/Type(), result, buffer,
        /*restrict=*/!sharedDestinations, /*writable=*/true);
  }
  return success();
}

/// Whether `value` depends on a scan_slice of the program.
static bool dependsOnScanSlice(Value value, llvm::DenseMap<Value, bool> &memo) {
  if (auto it = memo.find(value); it != memo.end()) {
    return it->second;
  }
  Operation *op = value.getDefiningOp();
  bool result = op && (isa<ScanSliceOp>(op) ||
                       llvm::any_of(op->getOperands(), [&](Value operand) {
                         return dependsOnScanSlice(operand, memo);
                       }));
  memo[value] = result;
  return result;
}

/// Partitions the program results into normalized groups. All results share
/// one computation when they normalize into one iteration space. Otherwise
/// every result that does not depend on the scan_slice has a computation of its
/// own, and the results that do share one. Each group holds one normalized
/// computation per piece between the seams of its concatenations.
static FailureOr<SmallVector<SmallVector<NormalizedResults>, 1>>
normalizeResults(const LayoutNormalization &analysis) {
  const ProgramBoundary &boundary = analysis.getBoundary();
  SmallVector<unsigned> all =
      llvm::to_vector(llvm::seq<unsigned>(0, boundary.outputs.size()));
  SmallVector<SmallVector<NormalizedResults>, 1> result;
  {
    // A failed joint attempt falls back to smaller groups, so its
    // diagnostics are dropped. Passes running on other threads emit theirs
    // concurrently; the handler lets those through.
    uint64_t thread = llvm::get_threadid();
    ScopedDiagnosticHandler silence(
        boundary.op->getContext(), [thread](Diagnostic &) {
          return success(llvm::get_threadid() == thread);
        });
    if (FailureOr<SmallVector<NormalizedResults>> joint =
            analysis.normalize(all);
        succeeded(joint)) {
      result.push_back(std::move(*joint));
      return result;
    }
  }
  SmallVector<SmallVector<unsigned>> groups;
  SmallVector<unsigned> scanGroup;
  llvm::DenseMap<Value, bool> memo;
  for (unsigned output : all) {
    if (dependsOnScanSlice(boundary.outputs[output].value, memo)) {
      scanGroup.push_back(output);
    } else {
      groups.push_back({output});
    }
  }
  if (!scanGroup.empty()) {
    groups.push_back(std::move(scanGroup));
  }
  for (ArrayRef<unsigned> group : groups) {
    FailureOr<SmallVector<NormalizedResults>> normalized =
        analysis.normalize(group);
    if (failed(normalized)) {
      return failure();
    }
    result.push_back(std::move(*normalized));
  }
  return result;
}

//===----------------------------------------------------------------------===//
// Pass definition and registration
//===----------------------------------------------------------------------===//

namespace {
struct NormalizePass
    : public nv_tensor_ir::impl::NormalizePassBase<NormalizePass> {
  using Base::Base;

  void runOnOperation() override {
    Operation *op = getOperation();
    if (auto function = dyn_cast<FunctionOpInterface>(op)) {
      normalizeFunction(function);
      return;
    }
    for (Region &region : op->getRegions()) {
      for (Block &block : region) {
        for (auto function : block.getOps<FunctionOpInterface>()) {
          normalizeFunction(function);
        }
      }
    }
  }

  void normalizeFunction(FunctionOpInterface function) {
    if (function.isExternal() ||
        !function->hasAttr(TensorIRDialect::getBufferizedProgramAttrName())) {
      return;
    }
    // Programs already containing a normalized computation are skipped,
    // guaranteeing pass idempotency within optimization pipelines.
    if (!function.getFunctionBody().front().getOps<ComputeOp>().empty()) {
      return;
    }
    if (failed(normalizeProgram(function))) {
      signalPassFailure();
    }
  }

  LogicalResult normalizeProgram(FunctionOpInterface function) {
    Block &entry = function.getFunctionBody().front();
    FailureOr<ProgramBoundary> programBoundary = ProgramBoundary::get(function);
    if (failed(programBoundary)) {
      return failure();
    }
    if (programBoundary->outputs.empty()) {
      OpBuilder builder(entry.getTerminator());
      auto compute = ComputeOp::create(builder, function.getLoc(), TypeRange{},
                                       ValueRange{});
      builder.setInsertionPointToEnd(&compute.getBody().emplaceBlock());
      YieldOp::create(builder, function.getLoc(), ValueRange{});
      eraseUnusedOperations(entry);
      return success();
    }
    const ShapeOracle &relations =
        function == getOperation() ? getAnalysis<ShapeOracle>()
                                   : getChildAnalysis<ShapeOracle>(function);
    FailureOr<std::unique_ptr<LayoutNormalization>> analysis =
        LayoutNormalization::propagate(*programBoundary, relations);
    if (failed(analysis)) {
      return failure();
    }
    FailureOr<SmallVector<SmallVector<NormalizedResults>, 1>> groups =
        normalizeResults(**analysis);
    // Counts the nodes that normalization and materialization build.
    llvm::scope_exit countLayoutSources([&] {
      numLayoutSources += (*analysis)->getLayoutContext().getNumSources();
    });
    if (failed(groups)) {
      return failure();
    }
    // The analysis refers to the original program, so the operations that
    // the computations replace are erased after every group is normalized.
    for (SmallVector<NormalizedResults> &pieces : *groups) {
      bool sharedDestinations = pieces.size() > 1;
      for (NormalizedResults &piece : pieces) {
        if (failed(ProgramNormalizer(function, **analysis, std::move(piece),
                                     sharedDestinations)
                       .run())) {
          return failure();
        }
      }
    }
    for (const BoundaryTensor &output : (*analysis)->getBoundary().outputs) {
      output.bridge->erase();
    }
    eraseUnusedOperations(entry);
    return success();
  }
};

} // namespace
