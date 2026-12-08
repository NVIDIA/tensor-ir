// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Analysis/LayoutSource.h"

#include "mlir/IR/BuiltinTypeInterfaces.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/Support/Allocator.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/raw_ostream.h"

#include <cassert>
#include <limits>

#define DEBUG_TYPE "tir-normalize-source"

using namespace mlir;
using namespace mlir::nv_tensor_ir;
using namespace mlir::nv_tensor_ir::normalization;

using ExprVector = llvm::SmallVector<PolyExpr>;

/// The largest coefficient of a merged extent or absorbed stride, which keeps
/// the extents and strides of normalized layouts in the int32 range.
static constexpr int64_t kMaxCoefficient = std::numeric_limits<int32_t>::max();

static ExprVector removeUnitDimensions(llvm::ArrayRef<PolyExpr> shape) {
  ExprVector result;
  for (const PolyExpr &extent : shape) {
    if (!extent.isOne()) {
      result.push_back(extent);
    }
  }
  return result;
}

/// The loops `dims` enumerate, outermost first.
static llvm::SmallVector<unsigned>
flattenDims(llvm::ArrayRef<llvm::SmallVector<unsigned>> dims) {
  llvm::SmallVector<unsigned> loops;
  for (const llvm::SmallVector<unsigned> &dim : dims) {
    loops.append(dim.begin(), dim.end());
  }
  return loops;
}

/// Whether `loops` and the loop lists describe an iteration domain over
/// `sources`: the dimensions of a source enumerate distinct loops, each of the
/// dimension's extent, each result dimension enumerates distinct parallel
/// loops, every non-unit parallel loop appears in the result, and every source
/// enumerates every reduction loop.
static bool
isValidDomain(llvm::ArrayRef<DomainLoop> loops,
              llvm::ArrayRef<LayoutSourceRef> sources,
              llvm::ArrayRef<llvm::SmallVector<unsigned>> operandLoops,
              llvm::ArrayRef<llvm::SmallVector<unsigned>> resultLoops) {
  llvm::SmallVector<bool> inResult(loops.size(), false);
  for (const llvm::SmallVector<unsigned> &group : resultLoops) {
    for (unsigned loop : group) {
      if (loop >= loops.size() || inResult[loop] ||
          loops[loop].iteratorType == utils::IteratorType::reduction) {
        return false;
      }
      inResult[loop] = true;
    }
  }
  for (auto [source, list] : llvm::zip_equal(sources, operandLoops)) {
    if (!source || list.size() != source->getShape().size()) {
      return false;
    }
    llvm::SmallVector<bool> enumerated(loops.size(), false);
    for (auto [loop, extent] : llvm::zip_equal(list, source->getShape())) {
      if (loop >= loops.size() || enumerated[loop] ||
          loops[loop].extent != extent) {
        return false;
      }
      enumerated[loop] = true;
    }
    for (auto [loop, domainLoop] : llvm::enumerate(loops)) {
      if (domainLoop.iteratorType == utils::IteratorType::reduction &&
          !enumerated[loop]) {
        return false;
      }
    }
  }
  for (auto [loop, domainLoop] : llvm::enumerate(loops)) {
    if (domainLoop.iteratorType == utils::IteratorType::parallel &&
        !inResult[loop] && !domainLoop.extent.isOne()) {
      return false;
    }
  }
  return true;
}

/// Maps child sources, returning an empty list if any transformation fails.
static llvm::SmallVector<LayoutSourceRef> transformSources(
    llvm::ArrayRef<LayoutSourceRef> sources,
    llvm::function_ref<LayoutSourceRef(const LayoutSourceRef &)> transform) {
  llvm::SmallVector<LayoutSourceRef> updated;
  for (const LayoutSourceRef &source : sources) {
    LayoutSourceRef result = transform(source);
    if (!result) {
      return {};
    }
    updated.push_back(std::move(result));
  }
  return updated;
}

//===----------------------------------------------------------------------===//
// LayoutContext
//===----------------------------------------------------------------------===//

static void addLoopLists(llvm::FoldingSetNodeID &id,
                         llvm::ArrayRef<llvm::SmallVector<unsigned>> lists) {
  id.AddInteger(lists.size());
  for (const llvm::SmallVector<unsigned> &list : lists) {
    id.AddInteger(list.size());
    for (unsigned loop : list) {
      id.AddInteger(loop);
    }
  }
}

void LayoutSource::Profile(llvm::FoldingSetNodeID &id) const {
  id.AddInteger(static_cast<unsigned>(kind));
  switch (kind) {
  case Kind::Tensor:
    id.AddPointer(buffer.getOpaqueValue());
    id.AddPointer(offset.getAsOpaquePointer());
    id.AddInteger(layout->getRank());
    for (const LayoutDim &dim : layout->getDims()) {
      id.AddInteger(dim.leaves.size());
      for (const LayoutLeaf &leaf : dim.leaves) {
        id.AddPointer(leaf.size.getAsOpaquePointer());
        id.AddPointer(leaf.stride.getAsOpaquePointer());
      }
    }
    break;
  case Kind::Composite:
    break;
  case Kind::Segmented:
    id.AddInteger(dimension);
    id.AddInteger(segmentOperands.size());
    for (unsigned operand : segmentOperands) {
      id.AddInteger(operand);
    }
    break;
  case Kind::Domain:
    id.AddInteger(loops.size());
    for (const DomainLoop &loop : loops) {
      id.AddPointer(loop.extent.getAsOpaquePointer());
      id.AddInteger(static_cast<unsigned>(loop.iteratorType));
    }
    addLoopLists(id, operandLoops);
    addLoopLists(id, resultLoops);
    break;
  case Kind::ScanSlice:
    id.AddInteger(shape.size());
    for (const PolyExpr &extent : shape) {
      id.AddPointer(extent.getAsOpaquePointer());
    }
    break;
  }
  id.AddInteger(sources.size());
  for (LayoutSourceRef source : sources) {
    id.AddPointer(source);
  }
}

LayoutSourceRef LayoutSource::intern(LayoutSource &&node) {
  LayoutContext &context = *node.context;
  llvm::FoldingSetNodeID id;
  node.Profile(id);
  llvm::FoldingSetInsertToken token;
  if (LayoutSource *existing = context.sources.lookup(id, token)) {
    return existing;
  }
  PolyExprContext &ctx = context.getExprContext();
  switch (node.kind) {
  case Kind::Tensor:
    node.shape = node.layout->getShape();
    break;
  case Kind::Composite:
    node.shape.assign(node.sources.front()->getShape());
    break;
  case Kind::ScanSlice:
    break;
  case Kind::Segmented: {
    node.shape.assign(node.sources.front()->getShape());
    if (!node.shape.empty()) {
      PolyExpr extent = PolyExpr::getConstant(ctx, 0);
      for (LayoutSourceRef source : node.sources) {
        extent = extent + source->getShape()[node.dimension];
      }
      node.shape[node.dimension] = extent;
    }
    break;
  }
  case Kind::Domain:
    node.shape = llvm::map_to_vector(
        node.resultLoops, [&](llvm::ArrayRef<unsigned> dim) {
          return getProduct(ctx, llvm::map_to_vector(dim, [&](unsigned loop) {
                              return node.loops[loop].extent;
                            }));
        });
    break;
  }
  for (PolyExpr &extent : node.shape) {
    extent = extent.normalize();
    if (!extent) {
      return nullptr;
    }
  }
  auto *uniqued =
      new (context.allocator.Allocate()) LayoutSource(std::move(node));
  context.sources.insert(uniqued, token);
  return uniqued;
}

LayoutSourceRef
LayoutSource::memoize(Transform transform, llvm::ArrayRef<uint64_t> arguments,
                      llvm::function_ref<LayoutSourceRef()> compute) const {
  llvm::SmallVector<uint64_t, 8> key{reinterpret_cast<uintptr_t>(this),
                                     static_cast<uint64_t>(transform)};
  llvm::append_range(key, arguments);
  if (auto it = context->transforms.find(key);
      it != context->transforms.end()) {
    return it->second;
  }
  LayoutSourceRef result = compute();
  context->transforms.try_emplace(std::move(key), result);
  return result;
}

//===----------------------------------------------------------------------===//
// LayoutSource factory methods and accessors
//===----------------------------------------------------------------------===//

LayoutSourceRef LayoutSource::getTensor(LayoutContext &context,
                                        BoundaryBuffer buffer, PolyExpr offset,
                                        SymbolicLayout layout) {
  llvm::SmallVector<LayoutDim> dims;
  for (const LayoutDim &dim : layout.getDims()) {
    LayoutDim &normalizedDim = dims.emplace_back();
    for (const LayoutLeaf &leaf : dim.leaves) {
      normalizedDim.leaves.emplace_back(leaf.size.normalize(),
                                        leaf.stride.normalize());
    }
  }
  StatusOr<SymbolicLayout> normalized =
      SymbolicLayout::get(context.getExprContext(), dims);
  offset = offset.normalize();
  if (!offset || !normalized.ok()) {
    return nullptr;
  }
  LayoutSource node(context, Kind::Tensor);
  node.buffer = buffer;
  node.offset = offset;
  node.layout = std::move(*normalized);
  return intern(std::move(node));
}

LayoutSourceRef
LayoutSource::getComposite(llvm::ArrayRef<LayoutSourceRef> sources) {
  if (sources.empty() || llvm::is_contained(sources, nullptr)) {
    return nullptr;
  }
  if (sources.size() == 1) {
    return sources.front();
  }
  LayoutSource node(sources.front()->getLayoutContext(), Kind::Composite);
  node.sources.assign(sources.begin(), sources.end());
  return intern(std::move(node));
}

LayoutSourceRef
LayoutSource::getSegmented(int64_t dimension,
                           llvm::ArrayRef<LayoutSourceRef> sources,
                           llvm::ArrayRef<unsigned> operands) {
  if (sources.empty() || operands.size() != sources.size() ||
      llvm::is_contained(sources, nullptr)) {
    return nullptr;
  }
  llvm::ArrayRef<PolyExpr> shape = sources.front()->getShape();
  if (shape.empty()) {
    if (sources.size() != 1 || dimension != 0) {
      return nullptr;
    }
    LayoutSource node(sources.front()->getLayoutContext(), Kind::Segmented);
    node.dimension = 0;
    node.sources.assign(sources.begin(), sources.end());
    node.segmentOperands.assign(operands.begin(), operands.end());
    return intern(std::move(node));
  }
  if (dimension < 0 || static_cast<size_t>(dimension) >= shape.size()) {
    return nullptr;
  }
  llvm::SmallVector<LayoutSourceRef> kept;
  llvm::SmallVector<unsigned> keptOperands;
  for (auto [source, operand] : llvm::zip_equal(sources, operands)) {
    llvm::ArrayRef<PolyExpr> other = source->getShape();
    if (other.size() != shape.size()) {
      return nullptr;
    }
    for (auto [dim, extent] : llvm::enumerate(other)) {
      if (static_cast<int64_t>(dim) != dimension && extent != shape[dim]) {
        return nullptr;
      }
    }
    if (!other[dimension].isZero()) {
      kept.push_back(source);
      keptOperands.push_back(operand);
    }
  }
  if (kept.empty()) {
    kept.push_back(sources.back());
    keptOperands.push_back(operands.back());
  }
  LayoutSource node(kept.front()->getLayoutContext(), Kind::Segmented);
  node.dimension = kept.size() == 1 ? 0 : dimension;
  node.sources = std::move(kept);
  node.segmentOperands = std::move(keptOperands);
  return intern(std::move(node));
}

LayoutSourceRef LayoutSource::getDomain(
    llvm::ArrayRef<DomainLoop> loops, llvm::ArrayRef<LayoutSourceRef> sources,
    llvm::ArrayRef<llvm::SmallVector<unsigned>> operandLoops,
    llvm::ArrayRef<llvm::SmallVector<unsigned>> resultLoops) {
  llvm::SmallVector<DomainLoop> normalized(loops);
  for (DomainLoop &loop : normalized) {
    loop.extent = loop.extent.normalize();
    if (!loop.extent) {
      return nullptr;
    }
  }
  if (sources.empty() || operandLoops.size() != sources.size() ||
      !isValidDomain(normalized, sources, operandLoops, resultLoops)) {
    return nullptr;
  }
  LayoutSource node(sources.front()->getLayoutContext(), Kind::Domain);
  llvm::SmallVector<int64_t> numbers(normalized.size(), -1);
  auto renumber = [&](llvm::ArrayRef<llvm::SmallVector<unsigned>> lists) {
    return llvm::map_to_vector(
        lists, [&](const llvm::SmallVector<unsigned> &list) {
          return llvm::map_to_vector(list, [&](unsigned loop) {
            if (numbers[loop] < 0) {
              numbers[loop] = static_cast<int64_t>(node.loops.size());
              node.loops.push_back(normalized[loop]);
            }
            return static_cast<unsigned>(numbers[loop]);
          });
        });
  };
  node.resultLoops = renumber(resultLoops);
  node.operandLoops = renumber(operandLoops);
  node.sources.assign(sources.begin(), sources.end());
  return intern(std::move(node));
}

LayoutSourceRef LayoutSource::getScanSlice(LayoutSourceRef carry) {
  if (!carry) {
    return nullptr;
  }
  LayoutSource node(carry->getLayoutContext(), Kind::ScanSlice);
  node.sources.push_back(carry);
  node.shape.assign(carry->getShape().begin(), carry->getShape().end());
  return intern(std::move(node));
}

BoundaryBuffer LayoutSource::getBuffer() const {
  assert(kind == Kind::Tensor && "not a tensor source");
  return buffer;
}
const PolyExpr &LayoutSource::getOffset() const {
  assert(kind == Kind::Tensor && "not a tensor source");
  return offset;
}
const SymbolicLayout &LayoutSource::getLayout() const {
  assert(kind == Kind::Tensor && "not a tensor source");
  return *layout;
}
int64_t LayoutSource::getDimension() const {
  assert(kind == Kind::Segmented && "not a segmented source");
  return dimension;
}
llvm::ArrayRef<unsigned> LayoutSource::getSegmentOperands() const {
  assert(kind == Kind::Segmented && "not a segmented source");
  return segmentOperands;
}
PolyExpr LayoutSource::getSegmentBegin(size_t index) const {
  assert(kind == Kind::Segmented && "not a segmented source");
  PolyExpr begin = PolyExpr::getZero(getExprContext());
  for (size_t segment = 0; segment < index; ++segment) {
    begin = begin + getSegmentExtent(segment);
  }
  return begin.normalize();
}
PolyExpr LayoutSource::getSegmentExtent(size_t index) const {
  assert(kind == Kind::Segmented && "not a segmented source");
  return sources[index]->getShape()[dimension];
}
llvm::ArrayRef<DomainLoop> LayoutSource::getLoops() const {
  assert(kind == Kind::Domain && "not an iteration domain");
  return loops;
}
llvm::ArrayRef<unsigned> LayoutSource::getOperandLoops(size_t index) const {
  assert(kind == Kind::Domain && "not an iteration domain");
  return operandLoops[index];
}
llvm::ArrayRef<llvm::SmallVector<unsigned>>
LayoutSource::getResultLoops() const {
  assert(kind == Kind::Domain && "not an iteration domain");
  return resultLoops;
}
const LayoutSourceRef &LayoutSource::getCarry() const {
  assert(kind == Kind::ScanSlice && "not a scan_slice source");
  return sources[0];
}

//===----------------------------------------------------------------------===//
// Permutations
//===----------------------------------------------------------------------===//

/// Identify a loop by its extent and position in each operand's enumeration.
/// Loop numbers are local to a domain and may change under transposition.
static bool matchDomainLoops(const LayoutSource &source, unsigned sourceLoop,
                             const LayoutSource &target, unsigned targetLoop) {
  const DomainLoop &lhs = source.getLoops()[sourceLoop];
  const DomainLoop &rhs = target.getLoops()[targetLoop];
  if (source.size() != target.size() || lhs.iteratorType != rhs.iteratorType ||
      lhs.extent != rhs.extent) {
    return false;
  }
  for (size_t index = 0; index < source.size(); ++index) {
    llvm::ArrayRef<unsigned> sourceLoops = source.getOperandLoops(index);
    llvm::ArrayRef<unsigned> targetLoops = target.getOperandLoops(index);
    auto sourcePosition = llvm::find(sourceLoops, sourceLoop);
    auto targetPosition = llvm::find(targetLoops, targetLoop);
    if ((sourcePosition == sourceLoops.end()) !=
        (targetPosition == targetLoops.end())) {
      return false;
    }
    if (sourcePosition != sourceLoops.end() &&
        std::distance(sourceLoops.begin(), sourcePosition) !=
            std::distance(targetLoops.begin(), targetPosition)) {
      return false;
    }
  }
  return true;
}

/// Whether a source dimension and a target dimension match, keyed by both
/// nodes and both dimensions.
using DimensionMatches = llvm::DenseMap<
    std::tuple<LayoutSourceRef, LayoutSourceRef, unsigned, unsigned>, bool>;

/// Compare data that moves with an axis under transpose. Leaf origins, offsets,
/// loop domains and other invariant metadata are checked by the final source
/// comparison in getPermutationTo. `matches` holds the comparisons of children,
/// so a child that a tree shares is compared once.
static bool matchSourceDimensions(const LayoutSource &source,
                                  unsigned sourceDim,
                                  const LayoutSource &target,
                                  unsigned targetDim,
                                  DimensionMatches &matches) {
  if (source.getKind() != target.getKind()) {
    return false;
  }
  switch (source.getKind()) {
  case LayoutSource::Kind::Tensor:
    return source.getLayout().getDim(sourceDim) ==
           target.getLayout().getDim(targetDim);
  case LayoutSource::Kind::Segmented:
    if (source.size() > 1 && (sourceDim == source.getDimension()) !=
                                 (targetDim == target.getDimension())) {
      return false;
    }
    [[fallthrough]];
  case LayoutSource::Kind::Composite:
    if (source.size() != target.size()) {
      return false;
    }
    return llvm::all_of(
        llvm::zip_equal(source.getSources(), target.getSources()),
        [&](const auto &children) {
          auto [sourceChild, targetChild] = children;
          auto key =
              std::make_tuple(sourceChild, targetChild, sourceDim, targetDim);
          if (auto it = matches.find(key); it != matches.end()) {
            return it->second;
          }
          bool match = matchSourceDimensions(*sourceChild, sourceDim,
                                             *targetChild, targetDim, matches);
          matches[key] = match;
          return match;
        });
  case LayoutSource::Kind::Domain: {
    auto sourceLoops = source.getResultLoops()[sourceDim];
    auto targetLoops = target.getResultLoops()[targetDim];
    return sourceLoops.size() == targetLoops.size() &&
           llvm::all_of(llvm::zip_equal(sourceLoops, targetLoops),
                        [&](const auto &loops) {
                          return matchDomainLoops(source, std::get<0>(loops),
                                                  target, std::get<1>(loops));
                        });
  }
  case LayoutSource::Kind::ScanSlice:
    return sourceDim == targetDim;
  }
  llvm_unreachable("unhandled layout source kind");
}

/// Pairs each target dimension with the first unused source dimension whose
/// axis data matches, then verifies the whole transposed tree.
std::optional<llvm::SmallVector<int64_t>>
LayoutSource::getPermutationTo(const LayoutSource &target) const {
  size_t rank = shape.size();
  if (&getExprContext() != &target.getExprContext() ||
      rank != target.getShape().size()) {
    return std::nullopt;
  }
  llvm::SmallVector<int64_t> permutation;
  llvm::SmallVector<bool> used(rank);
  DimensionMatches matches;
  for (size_t targetDim = 0; targetDim < rank; ++targetDim) {
    size_t sourceDim = 0;
    for (; sourceDim < rank; ++sourceDim) {
      if (!used[sourceDim] &&
          matchSourceDimensions(*this, sourceDim, target, targetDim, matches)) {
        break;
      }
    }
    if (sourceDim == rank) {
      return std::nullopt;
    }
    used[sourceDim] = true;
    permutation.push_back(sourceDim);
  }
  LayoutSourceRef transposed = transpose(permutation);
  if (transposed != &target) {
    return std::nullopt;
  }
  return permutation;
}

//===----------------------------------------------------------------------===//
// Transforms
//===----------------------------------------------------------------------===//

LayoutSourceRef LayoutSource::transformTensor(
    llvm::function_ref<StatusOr<SymbolicLayout>(PolyExpr &offset)> transform)
    const {
  PolyExpr newOffset = offset;
  StatusOr<SymbolicLayout> transformed = transform(newOffset);
  if (!transformed.ok()) {
    LLVM_DEBUG(llvm::dbgs() << "tensor view: " << transformed.status().message()
                            << " for " << layout->toDebugString() << "\n");
    return nullptr;
  }
  return getTensor(*context, buffer, newOffset, *transformed);
}

/// Normalizes `shape` and appends it to the memoization key `arguments`.
/// Fails if an extent does not normalize.
static LogicalResult
addShapeArguments(llvm::SmallVectorImpl<uint64_t> &arguments,
                  ExprVector &shape) {
  arguments.push_back(shape.size());
  for (PolyExpr &extent : shape) {
    extent = extent.normalize();
    if (!extent) {
      return failure();
    }
    arguments.push_back(
        reinterpret_cast<uintptr_t>(extent.getAsOpaquePointer()));
  }
  return success();
}

/// Appends `values` to the memoization key `arguments`.
static void addIntegerArguments(llvm::SmallVectorImpl<uint64_t> &arguments,
                                llvm::ArrayRef<int64_t> values) {
  arguments.push_back(values.size());
  for (int64_t value : values) {
    arguments.push_back(static_cast<uint64_t>(value));
  }
}

LayoutSourceRef LayoutSource::reshape(llvm::ArrayRef<PolyExpr> newShape) const {
  ExprVector normalized(newShape);
  llvm::SmallVector<uint64_t, 8> arguments;
  if (failed(addShapeArguments(arguments, normalized))) {
    return nullptr;
  }
  return memoize(Transform::Reshape, arguments,
                 [&] { return reshapeImpl(normalized); });
}

LayoutSourceRef
LayoutSource::broadcastTo(llvm::ArrayRef<PolyExpr> newShape) const {
  ExprVector normalized(newShape);
  llvm::SmallVector<uint64_t, 8> arguments;
  if (failed(addShapeArguments(arguments, normalized))) {
    return nullptr;
  }
  return memoize(Transform::BroadcastTo, arguments,
                 [&] { return broadcastToImpl(normalized); });
}

LayoutSourceRef
LayoutSource::transpose(llvm::ArrayRef<int64_t> permutation) const {
  llvm::SmallVector<uint64_t, 8> arguments;
  addIntegerArguments(arguments, permutation);
  return memoize(Transform::Transpose, arguments,
                 [&] { return transposeImpl(permutation); });
}

LayoutSourceRef
LayoutSource::slice(llvm::ArrayRef<int64_t> starts,
                    llvm::ArrayRef<int64_t> limits,
                    llvm::ArrayRef<int64_t> strides,
                    llvm::ArrayRef<PolyExpr> dynamicStarts) const {
  if (starts.size() != shape.size() || limits.size() != shape.size() ||
      strides.size() != shape.size() ||
      static_cast<size_t>(llvm::count(starts, ShapedType::kDynamic)) !=
          dynamicStarts.size()) {
    return nullptr;
  }
  // A runtime start that normalizes to a constant is the static window
  // [start, start + limit); the others keep counting their limit from zero.
  llvm::SmallVector<int64_t> windowStarts(starts);
  llvm::SmallVector<int64_t> windowLimits(limits);
  ExprVector runtimeStarts;
  for (auto [start, limit] : llvm::zip_equal(windowStarts, windowLimits)) {
    if (!ShapedType::isDynamic(start)) {
      continue;
    }
    PolyExpr expression = dynamicStarts.front().normalize();
    dynamicStarts = dynamicStarts.drop_front();
    if (!expression) {
      return nullptr;
    }
    if (std::optional<int64_t> constant = expression.getConstantInt64()) {
      start = *constant;
      limit += *constant;
    } else {
      runtimeStarts.push_back(expression);
    }
  }
  for (auto [start, limit, step, extent] :
       llvm::zip_equal(windowStarts, windowLimits, strides, shape)) {
    int64_t first = ShapedType::isDynamic(start) ? 0 : start;
    std::optional<int64_t> size = extent.getConstantInt64();
    if (first < 0 || limit <= first || step <= 0 || (size && limit > *size)) {
      return nullptr;
    }
  }
  llvm::SmallVector<uint64_t, 16> arguments;
  addIntegerArguments(arguments, windowStarts);
  addIntegerArguments(arguments, windowLimits);
  addIntegerArguments(arguments, strides);
  if (failed(addShapeArguments(arguments, runtimeStarts))) {
    return nullptr;
  }
  return memoize(Transform::Slice, arguments, [&] {
    return sliceImpl(windowStarts, windowLimits, strides, runtimeStarts);
  });
}

LayoutSourceRef
LayoutSource::reshapeImpl(llvm::ArrayRef<PolyExpr> newShape) const {
  auto &ctx = getExprContext();
  switch (kind) {
  case Kind::Tensor:
    return transformTensor(
        [&](PolyExpr &) { return layout->compose(newShape); });
  case Kind::Composite: {
    return getComposite(
        transformSources(sources, [&](const LayoutSourceRef &source) {
          return source->reshape(newShape);
        }));
  }
  case Kind::Segmented: {
    if (sources.size() == 1) {
      return getSegmented(0, {sources.front()->reshape(newShape)},
                          segmentOperands);
    }
    // The segmented dimension may split, or merge with trailing dimensions,
    // when every segment scales with it. Merging it with a leading dimension
    // interleaves the segments.
    PolyExpr sizeLeft =
        getProduct(ctx, llvm::ArrayRef(shape).take_front(dimension));
    PolyExpr sizeConcat = shape[dimension];
    PolyExpr sizeRight =
        getProduct(ctx, llvm::ArrayRef(shape).drop_front(dimension + 1));
    std::optional<size_t> newSplit =
        findDimensionWithSuffixProduct(newShape, sizeConcat * sizeRight);
    if (!newSplit || *newSplit >= newShape.size() ||
        getProduct(ctx, newShape) != sizeLeft * sizeConcat * sizeRight) {
      // When the split offset exceeds the trailing axis, the concatenated and
      // subsequent extents are all unit-length, leaving no axis to delineate
      // individual parts.
      LLVM_DEBUG(llvm::dbgs()
                 << "reshape: segmented dimension would interleave\n");
      return nullptr;
    }

    llvm::SmallVector<LayoutSourceRef> updated;
    ExprVector partShape(newShape.begin(), newShape.end());
    for (const LayoutSourceRef &source : sources) {
      PolyExpr partExtent = source->getShape()[dimension];
      PolyExpr scaled = (newShape[*newSplit] * partExtent).exactDiv(sizeConcat);
      if (!scaled) {
        return nullptr;
      }
      partShape[*newSplit] = scaled;
      LayoutSourceRef result = source->reshape(partShape);
      if (!result) {
        return nullptr;
      }
      updated.push_back(std::move(result));
    }
    return getSegmented(*newSplit, updated, segmentOperands);
  }
  case Kind::Domain: {
    // Regroup the result loops, outermost first, into the new dimensions from
    // the innermost one, splitting a loop when a dimension ends inside it: the
    // loop keeps the outer part, and a new loop of the inner part follows it
    // in every operand that enumerates it. Each such operand takes a dimension
    // for each part.
    llvm::SmallVector<DomainLoop> newLoops(loops);
    llvm::SmallVector<llvm::SmallVector<unsigned>> newOperandLoops(
        operandLoops);
    llvm::SmallVector<unsigned> sequence = flattenDims(resultLoops);
    llvm::SmallVector<llvm::SmallVector<unsigned>> groups(newShape.size());
    size_t position = sequence.size();
    for (size_t dim = newShape.size(); dim-- > 0;) {
      PolyExpr remaining = newShape[dim];
      while (!remaining.isOne()) {
        if (position == 0) {
          return nullptr;
        }
        unsigned loop = sequence[position - 1];
        PolyExpr extent = newLoops[loop].extent;
        if (extent.isOne()) {
          groups[dim].insert(groups[dim].begin(), loop);
          --position;
          continue;
        }
        if (PolyExpr quotient = remaining / extent) {
          groups[dim].insert(groups[dim].begin(), loop);
          --position;
          remaining = quotient;
          continue;
        }
        PolyExpr outer = extent / remaining;
        if (!outer) {
          LLVM_DEBUG(llvm::dbgs() << "reshape: a dimension of (";
                     llvm::interleaveComma(newShape, llvm::dbgs());
                     llvm::dbgs() << ") does not divide a loop\n");
          return nullptr;
        }
        unsigned split = newLoops.size();
        newLoops.push_back(DomainLoop{remaining, newLoops[loop].iteratorType});
        newLoops[loop].extent = outer;
        for (llvm::SmallVector<unsigned> &list : newOperandLoops) {
          if (auto it = llvm::find(list, loop); it != list.end()) {
            list.insert(std::next(it), split);
          }
        }
        groups[dim].insert(groups[dim].begin(), split);
        remaining = PolyExpr::getConstant(ctx, 1);
      }
    }
    for (size_t index = position; index-- > 0;) {
      unsigned loop = sequence[index];
      if (!newLoops[loop].extent.isOne()) {
        return nullptr;
      }
      if (!groups.empty()) {
        groups.front().insert(groups.front().begin(), loop);
      }
    }
    llvm::SmallVector<LayoutSourceRef> operands(sources);
    for (auto [operand, list] : llvm::zip_equal(operands, newOperandLoops)) {
      ExprVector operandShape = llvm::map_to_vector(
          list, [&](unsigned loop) { return newLoops[loop].extent; });
      if (operandShape != operand->getShape()) {
        operand = operand->reshape(operandShape);
        if (!operand) {
          return nullptr;
        }
      }
    }
    return getDomain(newLoops, operands, newOperandLoops, groups);
  }
  case Kind::ScanSlice: {
    // The region lowers in logical carry coordinates, so a reshape may only
    // insert or remove unit dimensions.
    if (removeUnitDimensions(shape) != removeUnitDimensions(newShape)) {
      return nullptr;
    }
    LayoutSource node(*context, Kind::ScanSlice);
    node.sources.push_back(getCarry());
    node.shape.assign(newShape.begin(), newShape.end());
    return intern(std::move(node));
  }
  }
  llvm_unreachable("unhandled layout source kind");
}

LayoutSourceRef
LayoutSource::broadcastToImpl(llvm::ArrayRef<PolyExpr> newShape) const {
  switch (kind) {
  case Kind::Tensor:
    return transformTensor(
        [&](PolyExpr &) { return layout->broadcastTo(newShape); });
  case Kind::Composite: {
    return getComposite(
        transformSources(sources, [&](const LayoutSourceRef &source) {
          return source->broadcastTo(newShape);
        }));
  }
  case Kind::Segmented: {
    if (sources.size() == 1) {
      return getSegmented(0, {sources.front()->broadcastTo(newShape)},
                          segmentOperands);
    }
    if (newShape.size() != shape.size() ||
        shape[dimension] != newShape[dimension]) {
      return nullptr;
    }
    llvm::SmallVector<LayoutSourceRef> updated;
    ExprVector partShape(newShape.begin(), newShape.end());
    for (const LayoutSourceRef &source : sources) {
      partShape[dimension] = source->getShape()[dimension];
      LayoutSourceRef result = source->broadcastTo(partShape);
      if (!result) {
        return nullptr;
      }
      updated.push_back(std::move(result));
    }
    return getSegmented(dimension, updated, segmentOperands);
  }
  case Kind::Domain: {
    // Each expanded unit dimension enumerates, in place of its unit loops, a
    // new loop that no source enumerates.
    if (newShape.size() != shape.size()) {
      return nullptr;
    }
    llvm::SmallVector<DomainLoop> newLoops(loops);
    llvm::SmallVector<llvm::SmallVector<unsigned>> newResultLoops(resultLoops);
    for (auto [dim, extent] : llvm::enumerate(newShape)) {
      if (shape[dim] == extent) {
        continue;
      }
      if (!shape[dim].isOne()) {
        return nullptr;
      }
      newResultLoops[dim] = {static_cast<unsigned>(newLoops.size())};
      newLoops.push_back(DomainLoop{extent, utils::IteratorType::parallel});
    }
    return getDomain(newLoops, sources, operandLoops, newResultLoops);
  }
  case Kind::ScanSlice:
    // The region lowers in logical carry coordinates and broadcasts no
    // dimension.
    return llvm::equal(shape, newShape) ? this : nullptr;
  }
  llvm_unreachable("unhandled layout source kind");
}

LayoutSourceRef
LayoutSource::transposeImpl(llvm::ArrayRef<int64_t> permutation) const {
  size_t rank = shape.size();
  if (permutation.size() != rank) {
    return nullptr;
  }
  llvm::SmallVector<bool> seen(rank);
  for (int64_t dimension : permutation) {
    if (dimension < 0 || static_cast<size_t>(dimension) >= rank ||
        seen[dimension]) {
      return nullptr;
    }
    seen[dimension] = true;
  }
  switch (kind) {
  case Kind::Tensor:
    return transformTensor([&](PolyExpr &) -> StatusOr<SymbolicLayout> {
      return layout->transpose(permutation);
    });
  case Kind::Composite:
  case Kind::Segmented: {
    llvm::SmallVector<LayoutSourceRef> updated =
        transformSources(sources, [&](const LayoutSourceRef &source) {
          return source->transpose(permutation);
        });
    if (kind == Kind::Composite) {
      return getComposite(updated);
    }
    if (sources.size() == 1) {
      return getSegmented(0, updated, segmentOperands);
    }
    auto it = llvm::find(permutation, dimension);
    return getSegmented(std::distance(permutation.begin(), it), updated,
                        segmentOperands);
  }
  case Kind::Domain:
    return getDomain(loops, sources, operandLoops,
                     llvm::map_to_vector(permutation, [&](int64_t dimension) {
                       return resultLoops[dimension];
                     }));
  case Kind::ScanSlice:
    for (auto [index, dimension] : llvm::enumerate(permutation)) {
      if (dimension != static_cast<int64_t>(index)) {
        return nullptr;
      }
    }
    return this;
  }
  llvm_unreachable("unhandled layout source kind");
}

LayoutSourceRef
LayoutSource::sliceImpl(llvm::ArrayRef<int64_t> starts,
                        llvm::ArrayRef<int64_t> limits,
                        llvm::ArrayRef<int64_t> strides,
                        llvm::ArrayRef<PolyExpr> dynamicStarts) const {
  switch (kind) {
  case Kind::Tensor: {
    auto &ctx = getExprContext();
    ExprVector symbolicStarts;
    for (int64_t start : starts) {
      if (ShapedType::isDynamic(start)) {
        symbolicStarts.push_back(dynamicStarts.front());
        dynamicStarts = dynamicStarts.drop_front();
      } else {
        symbolicStarts.push_back(PolyExpr::getConstant(ctx, start));
      }
    }
    return transformTensor([&](PolyExpr &offset) {
      return layout->slice(symbolicStarts, limits, strides, offset);
    });
  }
  case Kind::Composite: {
    return getComposite(
        transformSources(sources, [&](const LayoutSourceRef &source) {
          return source->slice(starts, limits, strides, dynamicStarts);
        }));
  }
  case Kind::Segmented: {
    if (sources.size() == 1) {
      return getSegmented(
          0, {sources.front()->slice(starts, limits, strides, dynamicStarts)},
          segmentOperands);
    }
    if (!dynamicStarts.empty()) {
      LLVM_DEBUG(llvm::dbgs() << "cannot slice a segmented node at a runtime "
                                 "start\n");
      return nullptr;
    }
    size_t index = static_cast<size_t>(dimension);
    int64_t start = starts[index];
    int64_t end = limits[index];
    int64_t step = strides[index];
    llvm::SmallVector<LayoutSourceRef> updated;
    llvm::SmallVector<unsigned> keptOperands;
    llvm::SmallVector<int64_t> partStarts(starts.begin(), starts.end());
    llvm::SmallVector<int64_t> partLimits(limits.begin(), limits.end());
    llvm::SmallVector<int64_t> partStrides(strides.begin(), strides.end());

    for (auto [source, operand] : llvm::zip_equal(sources, segmentOperands)) {
      std::optional<int64_t> partExtent =
          source->getShape()[index].getConstantInt64();
      if (!partExtent) {
        return nullptr;
      }
      // Omit constituent segments positioned prior to the slice window.
      if (start >= *partExtent) {
        start -= *partExtent;
        end -= *partExtent;
        continue;
      }
      partStarts[index] = start;
      partLimits[index] = std::min(end, *partExtent);
      partStrides[index] = step;
      LayoutSourceRef result =
          source->slice(partStarts, partLimits, partStrides);
      if (!result) {
        return nullptr;
      }
      updated.push_back(std::move(result));
      keptOperands.push_back(operand);

      // Propagate index phase offsets across segment boundaries.
      int64_t tail = (*partExtent - start) % step;
      start = tail ? step - tail : 0;
      if (*partExtent + start >= end) {
        break;
      }
      end -= *partExtent;
    }
    return getSegmented(dimension, updated, keptOperands);
  }
  case Kind::Domain: {
    if (!dynamicStarts.empty()) {
      LLVM_DEBUG(llvm::dbgs()
                 << "cannot slice an iteration domain at a runtime start\n");
      return nullptr;
    }
    // A sliced result dimension must enumerate a single loop. The slice
    // shrinks that loop and applies to the dimension of every source that
    // enumerates it.
    llvm::SmallVector<DomainLoop> newLoops(loops);
    llvm::SmallVector<LayoutSourceRef> operands(sources);
    for (auto [dim, start, limit, step] :
         llvm::enumerate(starts, limits, strides)) {
      if (start == 0 && step == 1 && shape[dim].getConstantInt64() == limit) {
        continue;
      }
      if (resultLoops[dim].size() != 1) {
        LLVM_DEBUG(llvm::dbgs() << "cannot slice result dimension " << dim
                                << ": it enumerates " << resultLoops[dim].size()
                                << " loops\n");
        return nullptr;
      }
      unsigned loop = resultLoops[dim].front();
      for (auto [source, list] : llvm::zip_equal(operands, operandLoops)) {
        auto it = llvm::find(list, loop);
        if (it == list.end()) {
          continue;
        }
        llvm::SmallVector<int64_t> sourceStarts, sourceLimits, sourceSteps;
        for (const PolyExpr &sourceExtent : source->getShape()) {
          std::optional<int64_t> size = sourceExtent.getConstantInt64();
          if (!size) {
            return nullptr;
          }
          sourceStarts.push_back(0);
          sourceLimits.push_back(*size);
          sourceSteps.push_back(1);
        }
        size_t sourceDim = std::distance(list.begin(), it);
        sourceStarts[sourceDim] = start;
        sourceLimits[sourceDim] = limit;
        sourceSteps[sourceDim] = step;
        source = source->slice(sourceStarts, sourceLimits, sourceSteps);
        if (!source) {
          return nullptr;
        }
      }
      newLoops[loop].extent = PolyExpr::getConstant(
          getExprContext(), 1 + (limit - start - 1) / step);
    }
    return getDomain(newLoops, operands, operandLoops, resultLoops);
  }
  case Kind::ScanSlice:
    // The region lowers in logical carry coordinates and slices no dimension.
    for (auto [start, limit, step, extent] :
         llvm::zip_equal(starts, limits, strides, shape)) {
      if (start != 0 || step != 1 || extent.getConstantInt64() != limit) {
        return nullptr;
      }
    }
    return this;
  }
  llvm_unreachable("unhandled layout source kind");
}

//===----------------------------------------------------------------------===//
// Normalization algorithm
//===----------------------------------------------------------------------===//

/// Normalizes a leaf node by coalescing its layout.
static LayoutSourceRef normalizeTensor(const LayoutSource &source) {
  SymbolicLayout coalesced = source.getLayout().coalesce(kMaxCoefficient);
  return LayoutSource::getTensor(source.getLayoutContext(), source.getBuffer(),
                                 source.getOffset(), coalesced);
}

/// Recursively normalizes child nodes and projects them onto a unified
/// coordinate shape.
static LayoutSourceRef normalizeComposite(const LayoutSource &source) {
  auto &ctx = source.getExprContext();
  auto normalized =
      transformSources(source.getSources(), [](const LayoutSourceRef &child) {
        return child->normalize();
      });
  if (normalized.empty()) {
    return nullptr;
  }
  auto shapes =
      llvm::map_to_vector(normalized, [](const LayoutSourceRef &child) {
        return ExprVector(child->getShape());
      });

  std::optional<ExprVector> iterationSpace =
      getCommonIterationSpace(ctx, shapes);
  if (!iterationSpace) {
    LLVM_DEBUG(llvm::dbgs()
               << "normalize: no common iteration space for composite\n");
    return nullptr;
  }
  return LayoutSource::getComposite(
      transformSources(normalized, [&](const LayoutSourceRef &child) {
        return *iterationSpace == child->getShape()
                   ? child
                   : child->reshape(*iterationSpace);
      }));
}

/// The factors of each dimension of `shape` in `refined`, a refinement of
/// `shape` up to unit dimensions, outermost first. Unit factors are dropped.
static std::optional<llvm::SmallVector<ExprVector>>
getDimensionFactors(llvm::ArrayRef<PolyExpr> shape,
                    llvm::ArrayRef<PolyExpr> refined) {
  llvm::SmallVector<ExprVector> factors(shape.size());
  size_t position = refined.size();
  for (size_t dim = shape.size(); dim-- > 0;) {
    PolyExpr remaining = shape[dim];
    while (!remaining.isOne()) {
      if (position == 0) {
        return std::nullopt;
      }
      const PolyExpr &factor = refined[--position];
      PolyExpr quotient = remaining / factor;
      if (!quotient) {
        return std::nullopt;
      }
      if (!factor.isOne()) {
        factors[dim].insert(factors[dim].begin(), factor);
      }
      remaining = quotient;
    }
  }
  if (!llvm::all_of(refined.take_front(position),
                    [](const PolyExpr &factor) { return factor.isOne(); })) {
    return std::nullopt;
  }
  return factors;
}

/// Refines blocks of an iteration space against the normalized shapes of the
/// sources that enumerate them. Source `index` enumerates the blocks
/// `sourceBlocks[index]` in order, and `profiles[index]` is its normalized
/// shape. Returns the factors of each block, outermost first and without unit
/// factors: the coarsest factorization that splits the block wherever the
/// profile of a source enumerating it does. A block that no source enumerates
/// is one factor.
static std::optional<llvm::SmallVector<ExprVector>>
refineBlocks(PolyExprContext &ctx, llvm::ArrayRef<PolyExpr> blockExtents,
             llvm::ArrayRef<llvm::SmallVector<unsigned>> sourceBlocks,
             llvm::ArrayRef<ExprVector> profiles) {
  llvm::SmallVector<llvm::SmallVector<ExprVector>> required(
      blockExtents.size());
  for (auto [blocks, profile] : llvm::zip_equal(sourceBlocks, profiles)) {
    ExprVector shape = llvm::map_to_vector(
        blocks, [&](unsigned block) { return blockExtents[block]; });
    std::optional<ExprVector> refined =
        getCommonIterationSpace(ctx, shape, profile);
    std::optional<llvm::SmallVector<ExprVector>> factors =
        refined ? getDimensionFactors(shape, *refined) : std::nullopt;
    if (!factors) {
      return std::nullopt;
    }
    for (auto [block, blockFactors] : llvm::zip_equal(blocks, *factors)) {
      required[block].push_back(std::move(blockFactors));
    }
  }
  llvm::SmallVector<ExprVector> result;
  for (auto [extent, factorizations] :
       llvm::zip_equal(blockExtents, required)) {
    if (factorizations.empty()) {
      result.push_back({extent});
      continue;
    }
    std::optional<ExprVector> common =
        getCommonIterationSpace(ctx, factorizations);
    if (!common) {
      return std::nullopt;
    }
    result.push_back(removeUnitDimensions(*common));
  }
  return result;
}

/// Normalizes the source that a single segment selects. A segmented node with
/// several segments has no iteration space of its own; its tree is restricted
/// between seams first.
static LayoutSourceRef normalizeSegmented(const LayoutSource &source) {
  if (source.size() != 1) {
    LLVM_DEBUG(llvm::dbgs() << "normalize: unresolved segmented dimension\n");
    return nullptr;
  }
  return LayoutSource::getSegmented(0, {source.getSource(0)->normalize()},
                                    source.getSegmentOperands());
}

/// Normalizes an iteration domain.
///
/// Each source is transposed into the canonical order of its loops and then
/// normalized. The order depends only on the sources that enumerate each loop.
/// Unit loops do not decide which rule applies, because normalization drops
/// them. When all sources enumerate the same loops apart from unit ones, as
/// the inputs of a reduction do, each lists the result loops that all sources
/// enumerate in result order, then its other loops in the order of the first
/// source, and then the unit loops the first source does not enumerate.
/// Otherwise each source lists first the parallel loops that all sources
/// enumerate, in the order of the first source; the first source continues
/// with its other parallel loops and then the reduction loops, and every other
/// source with the reduction loops, in the order of the first source, and then
/// its other parallel loops in its own order. A contraction thus orders its
/// lhs as batch, lhs free and reduction loops, and its rhs as batch, reduction
/// and rhs free loops.
///
/// Unit loops do not iterate and are dropped. The other loops form segments:
/// maximal runs of loops of one iterator type that follow each other in the
/// result, or in the first source for reduction loops, and in every source,
/// where a source enumerates either all loops of a segment or none. A segment
/// that no source enumerates keeps its extent within the coefficient bound.
/// Each segment is refined against the normalized sources that enumerate it,
/// and each factor becomes one loop.
static LayoutSourceRef normalizeDomain(const LayoutSource &source) {
  auto &ctx = source.getExprContext();
  llvm::ArrayRef<DomainLoop> loops = source.getLoops();
  auto isParallel = [&](unsigned loop) {
    return loops[loop].iteratorType == utils::IteratorType::parallel;
  };
  auto isUnit = [&](unsigned loop) { return loops[loop].extent.isOne(); };
  auto isShared = [&](unsigned loop) {
    return llvm::all_of(llvm::seq<size_t>(0, source.size()), [&](size_t index) {
      return llvm::is_contained(source.getOperandLoops(index), loop);
    });
  };

  // Order the loops of each source canonically, transpose the source into
  // that order and normalize it. Its normalized shape is the coarsest
  // factorization of its accesses.
  llvm::ArrayRef<unsigned> first = source.getOperandLoops(0);
  bool sameLoops =
      llvm::all_of(llvm::seq<size_t>(0, source.size()), [&](size_t index) {
        return llvm::all_of(source.getOperandLoops(index), [&](unsigned loop) {
          return isUnit(loop) || isShared(loop);
        });
      });
  llvm::SmallVector<unsigned> shared = llvm::filter_to_vector(
      sameLoops ? flattenDims(source.getResultLoops())
                : llvm::SmallVector<unsigned>(first),
      [&](unsigned loop) { return isParallel(loop) && isShared(loop); });
  llvm::SmallVector<unsigned> reductions = llvm::filter_to_vector(
      first, [&](unsigned loop) { return !isParallel(loop); });
  llvm::SmallVector<llvm::SmallVector<unsigned>> orders;
  llvm::SmallVector<LayoutSourceRef> sources;
  llvm::SmallVector<ExprVector> profiles;
  for (auto [index, operand] : llvm::enumerate(source.getSources())) {
    llvm::ArrayRef<unsigned> list = source.getOperandLoops(index);
    llvm::SmallVector<unsigned> &order = orders.emplace_back(shared);
    if (sameLoops) {
      for (unsigned loop : llvm::concat<const unsigned>(first, list)) {
        if (llvm::is_contained(list, loop) &&
            !llvm::is_contained(order, loop)) {
          order.push_back(loop);
        }
      }
    } else {
      auto others = llvm::make_filter_range(list, [&](unsigned loop) {
        return isParallel(loop) && !isShared(loop);
      });
      if (index == 0) {
        llvm::append_range(order, others);
      }
      llvm::append_range(order, reductions);
      if (index > 0) {
        llvm::append_range(order, others);
      }
    }
    LayoutSourceRef normalized = operand;
    if (!llvm::equal(order, list)) {
      normalized = normalized->transpose(
          llvm::map_to_vector(order, [&](unsigned loop) -> int64_t {
            return std::distance(list.begin(), llvm::find(list, loop));
          }));
    }
    normalized = normalized ? normalized->normalize() : nullptr;
    if (!normalized) {
      return nullptr;
    }
    sources.push_back(normalized);
    profiles.emplace_back(normalized->getShape());
    llvm::erase_if(order, isUnit);
  }

  // Cut the result loops, then the reduction loops, into segments. A loop
  // extends the segment of the loop before it when both have one iterator
  // type and every source either enumerates both, the loop right after the
  // other, or neither.
  llvm::SmallVector<unsigned> sequence = flattenDims(source.getResultLoops());
  llvm::append_range(sequence, reductions);
  llvm::erase_if(sequence, isUnit);
  auto extends = [&](unsigned loop, unsigned previous) {
    return loops[loop].iteratorType == loops[previous].iteratorType &&
           llvm::all_of(orders, [&](llvm::ArrayRef<unsigned> order) {
             const unsigned *it = llvm::find(order, previous);
             if (it == order.end()) {
               return !llvm::is_contained(order, loop);
             }
             return std::next(it) != order.end() && *std::next(it) == loop;
           });
  };
  llvm::SmallVector<unsigned> segmentOf(loops.size());
  ExprVector extents;
  llvm::SmallVector<utils::IteratorType> iteratorTypes;
  for (auto [index, loop] : llvm::enumerate(sequence)) {
    PolyExpr merged;
    if (index > 0 && extends(loop, sequence[index - 1])) {
      merged = (extents.back() * loops[loop].extent).normalize();
    }
    bool enumerated = llvm::any_of(orders, [&](llvm::ArrayRef<unsigned> order) {
      return llvm::is_contained(order, loop);
    });
    if (merged && (enumerated || !SymbolicLayout::exceedsCoefficient(
                                     merged, kMaxCoefficient))) {
      extents.back() = merged;
    } else {
      extents.push_back(loops[loop].extent);
      iteratorTypes.push_back(loops[loop].iteratorType);
    }
    segmentOf[loop] = extents.size() - 1;
  }

  // Refine each segment against the sources that enumerate it.
  llvm::SmallVector<llvm::SmallVector<unsigned>> sourceBlocks;
  for (llvm::ArrayRef<unsigned> order : orders) {
    llvm::SmallVector<unsigned> &blocks = sourceBlocks.emplace_back();
    for (unsigned loop : order) {
      if (blocks.empty() || blocks.back() != segmentOf[loop]) {
        blocks.push_back(segmentOf[loop]);
      }
    }
  }
  std::optional<llvm::SmallVector<ExprVector>> factors =
      refineBlocks(ctx, extents, sourceBlocks, profiles);
  if (!factors) {
    LLVM_DEBUG(llvm::dbgs()
               << "normalize: the sources do not refine their loops\n");
    return nullptr;
  }

  // Build one loop per factor. A result that enumerates no loop is one unit
  // dimension.
  llvm::SmallVector<DomainLoop> normalizedLoops;
  llvm::SmallVector<llvm::SmallVector<unsigned>> segmentLoops;
  llvm::SmallVector<llvm::SmallVector<unsigned>> resultLoops;
  for (auto [segmentFactors, iteratorType] :
       llvm::zip_equal(*factors, iteratorTypes)) {
    llvm::SmallVector<unsigned> &list = segmentLoops.emplace_back();
    for (const PolyExpr &factor : segmentFactors) {
      list.push_back(normalizedLoops.size());
      normalizedLoops.push_back(DomainLoop{factor, iteratorType});
      if (iteratorType == utils::IteratorType::parallel) {
        resultLoops.push_back({list.back()});
      }
    }
  }
  if (resultLoops.empty()) {
    resultLoops.emplace_back();
  }
  llvm::SmallVector<llvm::SmallVector<unsigned>> operandLoops;
  for (auto [operand, blocks] : llvm::zip_equal(sources, sourceBlocks)) {
    llvm::SmallVector<unsigned> &list = operandLoops.emplace_back();
    for (unsigned block : blocks) {
      llvm::append_range(list, segmentLoops[block]);
    }
    ExprVector shape = llvm::map_to_vector(
        list, [&](unsigned loop) { return normalizedLoops[loop].extent; });
    if (shape != operand->getShape()) {
      operand = operand->reshape(shape);
      if (!operand) {
        return nullptr;
      }
    }
  }
  return LayoutSource::getDomain(normalizedLoops, sources, operandLoops,
                                 resultLoops);
}

/// Normalizes the carry in its logical shape, unit axes included, in which the
/// region lowers. The node keeps its shape.
static LayoutSourceRef normalizeScanSlice(const LayoutSource &source) {
  llvm::ArrayRef<PolyExpr> carryShape = source.getCarry()->getShape();
  LayoutSourceRef carry = source.getCarry()->normalize();
  if (carry && carry->getShape() != carryShape) {
    carry = carry->reshape(carryShape);
  }
  LayoutSourceRef normalized = LayoutSource::getScanSlice(carry);
  return normalized ? normalized->reshape(source.getShape()) : nullptr;
}

LayoutSourceRef LayoutSource::normalize() const {
  return memoize(Transform::Normalize, {}, [&] { return normalizeImpl(); });
}

LayoutSourceRef LayoutSource::normalizeImpl() const {
  switch (kind) {
  case Kind::Tensor:
    return normalizeTensor(*this);
  case Kind::Composite:
    return normalizeComposite(*this);
  case Kind::Segmented:
    return normalizeSegmented(*this);
  case Kind::Domain:
    return normalizeDomain(*this);
  case Kind::ScanSlice:
    return normalizeScanSlice(*this);
  }
  llvm_unreachable("unhandled layout source kind");
}

//===----------------------------------------------------------------------===//
// Seams
//===----------------------------------------------------------------------===//

using SeamLists = llvm::SmallVector<ExprVector>;

/// Merges the ascending list `seams` into the ascending list `into`, ordering
/// seams with `oracle`. Lists that one node orders need no comparison.
static bool mergeSeams(const ShapeOracle &oracle, ExprVector &into,
                       llvm::ArrayRef<PolyExpr> seams) {
  if (into.empty()) {
    into.assign(seams.begin(), seams.end());
    return true;
  }
  if (llvm::equal(into, seams)) {
    return true;
  }
  for (const PolyExpr &seam : seams) {
    auto *it = into.begin();
    for (; it != into.end(); ++it) {
      std::optional<int> order = oracle.compare(seam, *it);
      if (!order) {
        return false;
      }
      if (*order <= 0) {
        break;
      }
    }
    if (it == into.end() || *it != seam) {
      into.insert(it, seam);
    }
  }
  return true;
}

/// The position of the outermost non-unit loop of `group`, or std::nullopt
/// when every loop of `group` is a unit loop.
static std::optional<size_t> getOutermostLoop(llvm::ArrayRef<DomainLoop> loops,
                                              llvm::ArrayRef<unsigned> group) {
  for (auto [position, loop] : llvm::enumerate(group)) {
    if (!loops[loop].extent.isOne()) {
      return position;
    }
  }
  return std::nullopt;
}

/// The product of the extents of the loops of `group` after `position`.
static PolyExpr getInnerExtent(PolyExprContext &ctx,
                               llvm::ArrayRef<DomainLoop> loops,
                               llvm::ArrayRef<unsigned> group,
                               size_t position) {
  return getProduct(ctx, llvm::map_to_vector(group.drop_front(position + 1),
                                             [&](unsigned loop) {
                                               return loops[loop].extent;
                                             }));
}

std::optional<SeamLists> LayoutSource::getSeams() const {
  if (auto it = context->seams.find(this); it != context->seams.end()) {
    return it->second;
  }
  std::optional<SeamLists> seams = getSeamsImpl();
  context->seams[this] = seams;
  return seams;
}

std::optional<SeamLists> LayoutSource::getSeamsImpl() const {
  SeamLists seams(shape.size());
  // Merges the seams of `child`, shifted by `shift` along `shiftDim`.
  auto mergeChild = [&](LayoutSourceRef child, int64_t shiftDim,
                        PolyExpr shift) {
    std::optional<SeamLists> childSeams = child->getSeams();
    if (!childSeams || childSeams->size() != seams.size()) {
      return false;
    }
    for (auto [dim, dimSeams] : llvm::enumerate(*childSeams)) {
      ExprVector shifted(dimSeams);
      if (static_cast<int64_t>(dim) == shiftDim) {
        for (PolyExpr &seam : shifted) {
          seam = (seam + shift).normalize();
          if (!seam) {
            return false;
          }
        }
      }
      if (!mergeSeams(context->getShapeOracle(), seams[dim], shifted)) {
        return false;
      }
    }
    return true;
  };
  switch (kind) {
  case Kind::Tensor:
    return seams;
  case Kind::Composite:
    for (LayoutSourceRef child : sources) {
      if (!mergeChild(child, -1, PolyExpr())) {
        return std::nullopt;
      }
    }
    return seams;
  case Kind::Segmented: {
    if (sources.size() == 1) {
      return mergeChild(sources.front(), -1, PolyExpr())
                 ? std::optional<SeamLists>(seams)
                 : std::nullopt;
    }
    ExprVector begins;
    for (size_t index = 1; index < sources.size(); ++index) {
      begins.push_back(getSegmentBegin(index));
    }
    seams[dimension] = begins;
    for (auto [index, source] : llvm::enumerate(sources)) {
      PolyExpr begin =
          index == 0 ? PolyExpr::getZero(getExprContext()) : begins[index - 1];
      if (!mergeChild(source, dimension, begin)) {
        return std::nullopt;
      }
    }
    return seams;
  }
  case Kind::Domain: {
    std::optional<SeamLists> loopSeams = getLoopSeams();
    if (!loopSeams) {
      return std::nullopt;
    }
    // A seam of a result dimension lies on its outermost non-unit loop, at
    // the seam of the loop times the extent of the inner loops.
    for (auto [dim, group] : llvm::enumerate(resultLoops)) {
      std::optional<size_t> outer = getOutermostLoop(loops, group);
      if (!outer) {
        continue;
      }
      for (unsigned loop : llvm::ArrayRef(group).drop_front(*outer + 1)) {
        if (!(*loopSeams)[loop].empty()) {
          LLVM_DEBUG(llvm::dbgs() << "seams: a seam falls inside a result "
                                     "dimension\n");
          return std::nullopt;
        }
      }
      PolyExpr inner = getInnerExtent(getExprContext(), loops, group, *outer);
      for (const PolyExpr &seam : (*loopSeams)[group[*outer]]) {
        PolyExpr scaled = (seam * inner).normalize();
        if (!scaled) {
          return std::nullopt;
        }
        seams[dim].push_back(scaled);
      }
    }
    return seams;
  }
  case Kind::ScanSlice: {
    std::optional<SeamLists> carrySeams = getCarry()->getSeams();
    if (!carrySeams || llvm::any_of(*carrySeams, [](const ExprVector &list) {
          return !list.empty();
        })) {
      return std::nullopt;
    }
    return seams;
  }
  }
  llvm_unreachable("unhandled layout source kind");
}

std::optional<SeamLists> LayoutSource::getLoopSeams() const {
  assert(kind == Kind::Domain && "not an iteration domain");
  SeamLists loopSeams(loops.size());
  for (auto [index, source] : llvm::enumerate(sources)) {
    std::optional<SeamLists> seams = source->getSeams();
    if (!seams) {
      return std::nullopt;
    }
    for (auto [dim, dimSeams] : llvm::enumerate(*seams)) {
      if (!mergeSeams(context->getShapeOracle(),
                      loopSeams[operandLoops[index][dim]], dimSeams)) {
        return std::nullopt;
      }
    }
  }
  return loopSeams;
}

LayoutSourceRef LayoutSource::restrict(int64_t dim, PolyExpr begin,
                                       PolyExpr extent) const {
  if (dim < 0 || static_cast<size_t>(dim) >= shape.size() || !begin ||
      !extent) {
    return nullptr;
  }
  begin = begin.normalize();
  extent = extent.normalize();
  if (!begin || !extent) {
    return nullptr;
  }
  if (begin.isZero() && extent == shape[dim]) {
    return this;
  }
  llvm::SmallVector<uint64_t, 3> arguments{
      static_cast<uint64_t>(dim),
      reinterpret_cast<uintptr_t>(begin.getAsOpaquePointer()),
      reinterpret_cast<uintptr_t>(extent.getAsOpaquePointer())};
  return memoize(Transform::Restrict, arguments,
                 [&] { return restrictImpl(dim, begin, extent); });
}

LayoutSourceRef LayoutSource::restrictImpl(int64_t dim, PolyExpr begin,
                                           PolyExpr extent) const {
  auto &ctx = getExprContext();
  switch (kind) {
  case Kind::Tensor: {
    // The range covers whole steps of the outermost non-unit leaf of the
    // dimension.
    llvm::SmallVector<LayoutDim> dims(layout->getDims());
    llvm::SmallVector<LayoutLeaf, 1> leaves(dims[dim].leaves);
    auto *outer = llvm::find_if(
        leaves, [](const LayoutLeaf &leaf) { return !leaf.size.isOne(); });
    if (outer == leaves.end()) {
      return nullptr;
    }
    ExprVector innerSizes;
    for (const LayoutLeaf &leaf : llvm::make_range(outer + 1, leaves.end())) {
      innerSizes.push_back(leaf.size);
    }
    PolyExpr inner = getProduct(ctx, innerSizes);
    PolyExpr outerBegin = begin / inner;
    PolyExpr outerExtent = extent / inner;
    if (!outerBegin || !outerExtent) {
      return nullptr;
    }
    outer->size = outerExtent;
    PolyExpr newOffset = offset + outerBegin * outer->stride;
    dims[dim] = LayoutDim::getGroup(leaves);
    StatusOr<SymbolicLayout> restricted = SymbolicLayout::get(ctx, dims);
    if (!restricted.ok()) {
      return nullptr;
    }
    return getTensor(*context, buffer, newOffset, *restricted);
  }
  case Kind::Composite:
    return getComposite(
        transformSources(sources, [&](const LayoutSourceRef &source) {
          return source->restrict(dim, begin, extent);
        }));
  case Kind::Segmented: {
    if (sources.size() == 1 || dim != dimension) {
      return getSegmented(dimension,
                          transformSources(sources,
                                           [&](const LayoutSourceRef &source) {
                                             return source->restrict(dim, begin,
                                                                     extent);
                                           }),
                          segmentOperands);
    }
    for (size_t index = 0; index < sources.size(); ++index) {
      PolyExpr relative = begin - getSegmentBegin(index);
      const ShapeOracle &oracle = context->getShapeOracle();
      if (oracle.isNonNegative(relative) &&
          oracle.isNonNegative(getSegmentExtent(index) - relative - extent)) {
        return getSegmented(0,
                            {sources[index]->restrict(dim, relative, extent)},
                            {segmentOperands[index]});
      }
    }
    LLVM_DEBUG(llvm::dbgs() << "restrict: the range crosses a seam\n");
    return nullptr;
  }
  case Kind::Domain: {
    llvm::ArrayRef<unsigned> group = resultLoops[dim];
    std::optional<size_t> outer = getOutermostLoop(loops, group);
    if (!outer) {
      return nullptr;
    }
    PolyExpr inner = getInnerExtent(ctx, loops, group, *outer);
    PolyExpr loopBegin = begin / inner;
    PolyExpr loopExtent = extent / inner;
    if (!loopBegin || !loopExtent) {
      return nullptr;
    }
    return restrictLoop(group[*outer], loopBegin, loopExtent);
  }
  case Kind::ScanSlice:
    LLVM_DEBUG(llvm::dbgs() << "restrict: a scan_slice carry is not sliced\n");
    return nullptr;
  }
  llvm_unreachable("unhandled layout source kind");
}

LayoutSourceRef LayoutSource::restrictLoop(unsigned loop, PolyExpr begin,
                                           PolyExpr extent) const {
  assert(kind == Kind::Domain && "not an iteration domain");
  if (loop >= loops.size() || !begin || !extent) {
    return nullptr;
  }
  begin = begin.normalize();
  extent = extent.normalize();
  if (!begin || !extent) {
    return nullptr;
  }
  if (begin.isZero() && extent == loops[loop].extent) {
    return this;
  }
  llvm::SmallVector<uint64_t, 3> arguments{
      loop, reinterpret_cast<uintptr_t>(begin.getAsOpaquePointer()),
      reinterpret_cast<uintptr_t>(extent.getAsOpaquePointer())};
  return memoize(Transform::RestrictLoop, arguments,
                 [&] { return restrictLoopImpl(loop, begin, extent); });
}

LayoutSourceRef LayoutSource::restrictLoopImpl(unsigned loop, PolyExpr begin,
                                               PolyExpr extent) const {
  llvm::SmallVector<DomainLoop> newLoops(loops);
  llvm::SmallVector<LayoutSourceRef> operands(sources);
  for (auto [operand, list] : llvm::zip_equal(operands, operandLoops)) {
    auto it = llvm::find(list, loop);
    if (it == list.end()) {
      continue;
    }
    operand = operand->restrict(std::distance(list.begin(), it), begin, extent);
    if (!operand) {
      return nullptr;
    }
  }
  newLoops[loop].extent = extent;
  return getDomain(newLoops, operands, operandLoops, resultLoops);
}

//===----------------------------------------------------------------------===//
// Diagnostic formatting
//===----------------------------------------------------------------------===//

namespace {
/// Prints a LayoutSource DAG. Non-leaf nodes referenced more than once are
/// named `#k` in post-order and defined once after the root.
class SourcePrinter {
public:
  SourcePrinter(llvm::raw_ostream &os, bool symbolic)
      : os(os), symbolic(symbolic) {}

  void print(const LayoutSource &root);

private:
  void countUses(const LayoutSource &node);
  void nameShared(const LayoutSource &node,
                  llvm::DenseSet<const LayoutSource *> &visited);
  void printReference(const LayoutSource &node);
  void printNode(const LayoutSource &node);

  llvm::raw_ostream &os;
  bool symbolic;
  llvm::DenseMap<const LayoutSource *, unsigned> uses;
  llvm::DenseMap<const LayoutSource *, unsigned> names;
  llvm::SmallVector<const LayoutSource *> definitions;
};
} // namespace

void SourcePrinter::countUses(const LayoutSource &node) {
  for (LayoutSourceRef child : node.getSources()) {
    if (uses[child]++ == 0) {
      countUses(*child);
    }
  }
}

void SourcePrinter::nameShared(const LayoutSource &node,
                               llvm::DenseSet<const LayoutSource *> &visited) {
  if (!visited.insert(&node).second) {
    return;
  }
  for (LayoutSourceRef child : node.getSources()) {
    nameShared(*child, visited);
  }
  if (!node.isTensor() && uses.lookup(&node) > 1) {
    names[&node] = definitions.size();
    definitions.push_back(&node);
  }
}

void SourcePrinter::print(const LayoutSource &root) {
  countUses(root);
  llvm::DenseSet<const LayoutSource *> visited;
  nameShared(root, visited);
  printNode(root);
  if (definitions.empty()) {
    return;
  }
  os << " where ";
  llvm::interleave(
      definitions, os,
      [&](const LayoutSource *node) {
        os << '#' << names.lookup(node) << " = ";
        printNode(*node);
      },
      "; ");
}

void SourcePrinter::printReference(const LayoutSource &node) {
  if (auto it = names.find(&node); it != names.end()) {
    os << '#' << it->second;
    return;
  }
  printNode(node);
}

void SourcePrinter::printNode(const LayoutSource &node) {
  auto layoutString = [&](const SymbolicLayout &value) {
    return symbolic ? value.toDebugString() : value.toString();
  };
  auto printChildren = [&] {
    llvm::interleaveComma(node.getSources(), os, [&](LayoutSourceRef child) {
      printReference(*child);
    });
  };
  switch (node.getKind()) {
  case LayoutSource::Kind::Tensor: {
    os << "tensor_source<";
    if (BoundaryBuffer buffer = node.getBuffer()) {
      if (auto argument = dyn_cast<BlockArgument>(buffer)) {
        os << "arg" << argument.getArgNumber();
      } else {
        os << "result" << cast<OpOperand *>(buffer)->getOperandNumber();
      }
    } else {
      os << "synthetic";
    }
    os << ", ";
    const PolyExpr &offset = node.getOffset();
    if (std::optional<int64_t> value = offset.getConstantInt64()) {
      os << *value;
    } else {
      offset.print(os);
    }
    os << ", \"" << layoutString(node.getLayout()) << "\">";
    return;
  }
  case LayoutSource::Kind::Composite:
    os << "composite_source<";
    printChildren();
    os << ">";
    return;
  case LayoutSource::Kind::Segmented:
    os << "segmented_source<dim = " << node.getDimension() << ", ";
    printChildren();
    if (!llvm::equal(node.getSegmentOperands(),
                     llvm::seq<unsigned>(0, node.size()))) {
      os << ", [";
      llvm::interleaveComma(node.getSegmentOperands(), os);
      os << "]";
    }
    os << ">";
    return;
  case LayoutSource::Kind::Domain: {
    llvm::ArrayRef<DomainLoop> loops = node.getLoops();
    auto printLoop = [&](unsigned loop) {
      os << (loops[loop].iteratorType == utils::IteratorType::reduction ? 'r'
                                                                        : 'p')
         << loop;
    };
    os << "domain_source<loops = [";
    llvm::interleaveComma(
        llvm::seq<unsigned>(0, loops.size()), os, [&](unsigned loop) {
          printLoop(loop);
          os << " = ";
          if (symbolic) {
            loops[loop].extent.print(os);
          } else if (std::optional<int64_t> extent =
                         loops[loop].extent.getConstantInt64()) {
            os << *extent;
          } else {
            os << '?';
          }
        });
    auto printDim = [&](const llvm::SmallVector<unsigned> &dim) {
      if (dim.empty()) {
        os << '1';
      }
      llvm::interleave(dim, os, printLoop, "*");
    };
    os << "], result = (";
    llvm::interleaveComma(node.getResultLoops(), os, printDim);
    os << ')';
    for (auto [index, source] : llvm::enumerate(node.getSources())) {
      os << ", ";
      printReference(*source);
      os << '[';
      llvm::interleaveComma(node.getOperandLoops(index), os, printLoop);
      os << ']';
    }
    os << '>';
    return;
  }
  case LayoutSource::Kind::ScanSlice:
    os << "scan_slice_source<carry = ";
    printReference(*node.getCarry());
    if (node.getShape() != node.getCarry()->getShape()) {
      os << ", shape = (";
      llvm::interleaveComma(node.getShape(), os);
      os << ')';
    }
    os << ">";
    return;
  }
  llvm_unreachable("unhandled layout source kind");
}

void LayoutSource::print(llvm::raw_ostream &os, bool symbolic) const {
  SourcePrinter(os, symbolic).print(*this);
}

PolyExprContext &LayoutSource::getExprContext() const {
  return context->getExprContext();
}

FailureOr<LayoutSourceRef> nv_tensor_ir::getBufferLeaf(LayoutContext &layouts,
                                                       BoundaryBuffer buffer) {
  FailureOr<SymbolicLayout> layout =
      getBufferLayout(layouts.getShapeOracle(), buffer);
  LayoutSourceRef leaf = nullptr;
  if (succeeded(layout)) {
    leaf = LayoutSource::getTensor(
        layouts, buffer, PolyExpr::getConstant(layouts.getExprContext(), 0),
        *layout);
  }
  if (leaf) {
    return leaf;
  }
  if (auto argument = dyn_cast<BlockArgument>(buffer)) {
    return emitError(argument.getLoc())
           << "cannot build the layout of boundary buffer " << argument;
  }
  OpOperand *output = cast<OpOperand *>(buffer);
  return output->getOwner()->emitError()
         << "cannot build the layout of output #" << output->getOperandNumber();
}
