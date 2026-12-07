// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/// Merges the dimensions of graph arguments and results that are contiguous in
/// memory, by wrapping them in `tensor.collapse_shape` and
/// `tensor.expand_shape`.

#include "tensor_ir/Dialect/TensorIR.h"
#include "tensor_ir/Transform/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/ReshapeOpsUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/PatternMatch.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MathExtras.h"

#include <cassert>
#include <cstdint>
#include <optional>

namespace mlir::nv_tensor_ir {
#define GEN_PASS_DEF_MERGECONTIGUOUSDIMSPASS
#include "tensor_ir/Transform/Passes.h.inc"
} // namespace mlir::nv_tensor_ir

using namespace mlir;
using namespace mlir::nv_tensor_ir;

namespace {

/// The runs of consecutive dimensions of a tensor that are contiguous in memory.
struct Runs {
  /// The dimensions of each run.
  SmallVector<ReassociationIndices> groups;
  /// The extent of each run: the product of the extents of its dimensions, or
  /// dynamic if one of them is.
  SmallVector<int64_t> shape;
};

/// The merged view of a tensor: the type that has each run of dimensions as one
/// dimension, and the runs. The runs are the groups of the `tensor.collapse_shape`
/// and `tensor.expand_shape` between the tensor and the view, so the view never
/// merges across a gap in memory.
struct MergedView {
  RankedTensorType type;
  SmallVector<ReassociationIndices> groups;
};

/// Returns the product of two extents, which is dynamic if either one is, or
/// std::nullopt if the product of two static extents overflows int64_t.
std::optional<int64_t> multiplyExtents(int64_t lhs, int64_t rhs) {
  if (ShapedType::isDynamic(lhs) || ShapedType::isDynamic(rhs)) {
    return ShapedType::kDynamic;
  }
  int64_t product;
  if (llvm::MulOverflow(lhs, rhs, product)) {
    return std::nullopt;
  }
  return product;
}

/// Splits the dimensions of a tensor of shape `shape` and strides `strides`
/// into runs that are contiguous in memory, and returns them, or std::nullopt
/// if every run is a single dimension or the extent of a run overflows.
///
/// A run is a sequence of dimensions with an extent and a stride. The next
/// dimension (n, t) joins the run (extent, stride) when
/// * n is 1: it adds no elements, and the run keeps its stride;
/// * extent is 1: the run adds no elements, and the stride becomes t;
/// * stride == n * t, with n, stride, and t all static: the next dimension
///   continues the run without a gap, and the stride becomes t. A product that
///   overflows int64_t is not the stride, which is an int64_t.
std::optional<Runs> computeRuns(ArrayRef<int64_t> shape,
                                ArrayRef<int64_t> strides) {
  Runs runs;
  int64_t extent = shape[0];
  int64_t stride = strides[0];
  ReassociationIndices group{0};
  for (int64_t dim = 1, rank = shape.size(); dim < rank; ++dim) {
    int64_t dimExtent = shape[dim];
    int64_t dimStride = strides[dim];
    bool join = false;
    int64_t joinedStride = dimStride;
    if (dimExtent == 1) {
      join = true;
      joinedStride = stride;
    } else if (extent == 1) {
      join = true;
    } else if (!ShapedType::isDynamic(dimExtent) &&
               !ShapedType::isDynamic(stride) &&
               !ShapedType::isDynamic(dimStride)) {
      int64_t product;
      join = !llvm::MulOverflow(dimExtent, dimStride, product) &&
             stride == product;
    }

    if (join) {
      std::optional<int64_t> product = multiplyExtents(extent, dimExtent);
      if (!product) {
        return std::nullopt;
      }
      extent = *product;
      stride = joinedStride;
      group.push_back(dim);
    } else {
      runs.groups.push_back(group);
      runs.shape.push_back(extent);
      group = {dim};
      extent = dimExtent;
      stride = dimStride;
    }
  }
  runs.groups.push_back(group);
  runs.shape.push_back(extent);
  if (runs.groups.size() == shape.size()) {
    return std::nullopt;
  }
  return runs;
}

/// Splits the dimensions of a row-major tensor of shape `shape` into runs, and
/// returns them, or std::nullopt if every run is a single dimension or the
/// extent of a run overflows. Neighboring dimensions of a row-major tensor are
/// contiguous whatever the strides of the dynamic dimensions around them are,
/// but a dynamic extent is never merged: each is a run of its own, and the
/// static dimensions between them are one run each.
std::optional<Runs> computeRunsRowMajor(ArrayRef<int64_t> shape) {
  Runs runs;
  ReassociationIndices group;
  int64_t runExtent = 1;
  auto flushRun = [&] {
    if (!group.empty()) {
      runs.groups.push_back(group);
      runs.shape.push_back(runExtent);
    }
    group.clear();
    runExtent = 1;
  };
  for (int64_t dim = 0, rank = shape.size(); dim < rank; ++dim) {
    int64_t extent = shape[dim];
    if (ShapedType::isDynamic(extent)) {
      flushRun();
      runs.groups.push_back({dim});
      runs.shape.push_back(extent);
      continue;
    }
    std::optional<int64_t> product = multiplyExtents(runExtent, extent);
    if (!product) {
      return std::nullopt;
    }
    runExtent = *product;
    group.push_back(dim);
  }
  flushRun();
  if (runs.groups.size() == shape.size()) {
    return std::nullopt;
  }
  return runs;
}

/// Returns whether `groups`, which say for each dimension of `low` the
/// consecutive dimensions of `high` that it is made of, are valid for a
/// `tensor.collapse_shape` of `high` into `low` and, with `expand`, for a
/// `tensor.expand_shape` of `low` into `high`: every static `low` extent is
/// the product of its group, and every dynamic one has a dynamic extent in its
/// group. With `expand`, a group with a dynamic extent has exactly one, so that
/// its value follows from the `low` extent.
bool areValidGroups(RankedTensorType low, RankedTensorType high,
                    ArrayRef<ReassociationIndices> groups, bool expand) {
  assert(groups.size() == static_cast<size_t>(low.getRank()) &&
         "one group per dimension");
  for (auto [dim, group] : llvm::enumerate(groups)) {
    int64_t staticProduct = 1;
    int64_t numDynamic = 0;
    for (int64_t highDim : group) {
      int64_t extent = high.getDimSize(highDim);
      if (ShapedType::isDynamic(extent)) {
        ++numDynamic;
        continue;
      }
      std::optional<int64_t> product = multiplyExtents(staticProduct, extent);
      if (!product) {
        return false;
      }
      staticProduct = *product;
    }
    int64_t lowExtent = low.getDimSize(dim);
    if (numDynamic == 0) {
      if (lowExtent != staticProduct) {
        return false;
      }
    } else if (!ShapedType::isDynamic(lowExtent) ||
               (expand && numDynamic != 1)) {
      return false;
    }
  }
  return true;
}

/// Creates a `tensor.collapse_shape` of `src` into the type of `view`.
Value createCollapseShape(OpBuilder &builder, Location loc,
                          const MergedView &view, Value src) {
  return tensor::CollapseShapeOp::create(builder, loc, view.type, src,
                                         view.groups);
}

/// Creates a `tensor.expand_shape` of `src`, a collapse of a tensor of type
/// `type` into the groups `groups`, back into `type`. The dynamic extent of a
/// group is the extent of `src`, read with `nv_tensor_ir.dim`, divided by the
/// static extents of the group, which are not 0 (`getMergedView` skips such
/// tensors) and whose product `areValidGroups` has checked.
Value createExpandShape(OpBuilder &builder, Location loc, RankedTensorType type,
                        ArrayRef<ReassociationIndices> groups, Value src) {
  SmallVector<OpFoldResult> outputShape;
  for (int64_t extent : type.getShape()) {
    outputShape.push_back(builder.getIndexAttr(extent));
  }
  for (auto [dim, group] : llvm::enumerate(groups)) {
    int64_t staticProduct = 1;
    std::optional<int64_t> dynamicDim;
    for (int64_t highDim : group) {
      if (type.isDynamicDim(highDim)) {
        dynamicDim = highDim;
      } else {
        staticProduct *= type.getDimSize(highDim);
      }
    }
    if (!dynamicDim) {
      continue;
    }
    // Each operation is created on its own line so that their order in the
    // IR follows the source.
    Value extent = DimOp::create(builder, loc, src, static_cast<int64_t>(dim));
    if (staticProduct != 1) {
      Value divisor =
          arith::ConstantIndexOp::create(builder, loc, staticProduct);
      extent = arith::DivUIOp::create(builder, loc, extent, divisor);
    }
    outputShape[*dynamicDim] = extent;
  }
  return tensor::ExpandShapeOp::create(builder, loc, type, src, groups,
                                       outputShape);
}

/// Returns the merged view of `type` that the strides of the graph slot
/// `layout` allow, or std::nullopt if there is none. The tensor is row-major
/// if the slot has no strides.
std::optional<MergedView> getMergedView(RankedTensorType type,
                                        MemLayoutAttr layout) {
  // A tensor of rank 0 or 1 has nothing to merge, and an encoding may depend
  // on the shape.
  if (type.getRank() < 2 || type.getEncoding()) {
    return std::nullopt;
  }
  // A static extent of 0 would make the extent of a merged group that has a
  // dynamic dimension 0, and the expansion would divide by it.
  if (llvm::is_contained(type.getShape(), 0)) {
    return std::nullopt;
  }
  std::optional<Runs> runs;
  if (layout && layout.hasStrides()) {
    // The graph verifier checks that there is one stride per dimension.
    runs = computeRuns(type.getShape(), layout.getStrides());
  } else {
    runs = computeRunsRowMajor(type.getShape());
  }
  if (!runs) {
    return std::nullopt;
  }
  auto mergedType = RankedTensorType::get(runs->shape, type.getElementType());
  // Skip the slot if the operations would be invalid.
  if (!areValidGroups(mergedType, type, runs->groups, /*expand=*/false) ||
      !areValidGroups(mergedType, type, runs->groups, /*expand=*/true)) {
    return std::nullopt;
  }
  return MergedView{mergedType, std::move(runs->groups)};
}

struct MergeContiguousDimsPass
    : nv_tensor_ir::impl::MergeContiguousDimsPassBase<MergeContiguousDimsPass> {
  void runOnOperation() override;
};

} // namespace

void MergeContiguousDimsPass::runOnOperation() {
  GraphOp graph = getOperation();
  StringRef layoutName = TensorIRDialect::getMemLayoutAttrName();
  Block *body = graph.getBody();
  auto results = cast<ResultsOp>(body->getTerminator());

  // Decide every slot first. The plan holds only positions, types and
  // dimension groups, which the insertions below do not change; values are
  // read when they are used.
  SmallVector<std::pair<unsigned, MergedView>> argPlans;
  for (auto [index, arg] : llvm::enumerate(body->getArguments())) {
    auto type = dyn_cast<RankedTensorType>(arg.getType());
    if (!type) {
      continue;
    }
    auto layout =
        dyn_cast_or_null<MemLayoutAttr>(graph.getArgAttr(index, layoutName));
    if (std::optional<MergedView> merged = getMergedView(type, layout)) {
      argPlans.emplace_back(index, std::move(*merged));
    }
  }
  SmallVector<std::pair<unsigned, MergedView>> resultPlans;
  for (auto [index, operand] : llvm::enumerate(results.getOperands())) {
    auto type = dyn_cast<RankedTensorType>(operand.getType());
    if (!type) {
      continue;
    }
    auto layout =
        dyn_cast_or_null<MemLayoutAttr>(graph.getResultAttr(index, layoutName));
    if (std::optional<MergedView> merged = getMergedView(type, layout)) {
      resultPlans.emplace_back(index, std::move(*merged));
    }
  }
  if (argPlans.empty() && resultPlans.empty()) {
    markAllAnalysesPreserved();
    return;
  }

  IRRewriter rewriter(&getContext());
  // The graph body is a graph region, so the position of the new operations
  // does not matter; keep them next to the argument or the results.
  rewriter.setInsertionPointToStart(body);
  for (auto &[index, view] : argPlans) {
    Value arg = body->getArgument(index);
    Location loc = arg.getLoc();
    Value collapsed = createCollapseShape(rewriter, loc, view, arg);
    Value restored =
        createExpandShape(rewriter, loc, cast<RankedTensorType>(arg.getType()),
                          view.groups, collapsed);
    // Every user but the collapse itself sees the restored value.
    arg.replaceUsesWithIf(restored, [&](OpOperand &use) {
      return use.getOwner() != collapsed.getDefiningOp();
    });
  }

  rewriter.setInsertionPoint(results);
  for (auto &[index, view] : resultPlans) {
    // Read the operand now: a result that is an argument was just rewired.
    Value value = results.getOperand(index);
    Location loc = value.getLoc();
    Value collapsed = createCollapseShape(rewriter, loc, view, value);
    Value restored = createExpandShape(rewriter, loc,
                                       cast<RankedTensorType>(value.getType()),
                                       view.groups, collapsed);
    results->setOperand(index, restored);
  }
}
