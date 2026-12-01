// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/// Replaces `reshape` with `tensor.collapse_shape` and `tensor.expand_shape`.

#include "tensor_ir/Analysis/ShapeOracle.h"
#include "tensor_ir/Dialect/TensorIR.h"
#include "tensor_ir/Transform/Passes.h"

#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/ReshapeOpsUtils.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/FunctionInterfaces.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <cassert>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>

namespace mlir::nv_tensor_ir {
#define GEN_PASS_DEF_DECOMPOSERESHAPEPASS
#include "tensor_ir/Transform/Passes.h.inc"
} // namespace mlir::nv_tensor_ir

using namespace mlir;
using namespace mlir::nv_tensor_ir;

namespace {

/// The reassociations of the `tensor.collapse_shape` and the
/// `tensor.expand_shape` that replace a reshape. Both have one group per run
/// of consecutive dimensions that hold the same elements: the collapse groups
/// the input dimensions of each run, the expansion the result dimensions. A
/// side that is not changed has the identity reassociation.
using ReassociationPair = std::pair<SmallVector<ReassociationIndices>,
                                    SmallVector<ReassociationIndices>>;

SmallVector<ReassociationIndices> identityReassociation(int64_t rank) {
  return llvm::map_to_vector(llvm::seq<int64_t>(rank), [](int64_t dim) {
    return ReassociationIndices{dim};
  });
}

/// Partitions `src` and `dst` into the shortest runs of consecutive dimensions
/// that hold the same elements, for a reshape that both merges and splits
/// dimensions. A run is complete when its static products are equal and both
/// sides contain a dynamic extent or neither does. A run may contain several
/// dynamic extents on a side when static factors force it to grow, for example
/// `?x?x6 -> 2x?x3`. Trailing unit dimensions of one side join the last run.
/// Returns std::nullopt if the shapes cannot be partitioned this way.
std::optional<ReassociationPair> computeReassociations(ArrayRef<int64_t> src,
                                                       ArrayRef<int64_t> dst) {
  int64_t srcRank = src.size();
  int64_t dstRank = dst.size();

  ReassociationPair result;
  auto &[collapse, expand] = result;
  int64_t srcPos = 0;
  int64_t dstPos = 0;
  while (srcPos != srcRank && dstPos != dstRank) {
    int64_t srcBegin = srcPos;
    int64_t dstBegin = dstPos;
    int64_t srcProduct = 1;
    int64_t dstProduct = 1;
    bool srcDynamic = false;
    bool dstDynamic = false;
    auto takeSrc = [&] {
      int64_t extent = src[srcPos++];
      if (ShapedType::isDynamic(extent)) {
        srcDynamic = true;
      } else {
        srcProduct *= extent;
      }
    };
    auto takeDst = [&] {
      int64_t extent = dst[dstPos++];
      if (ShapedType::isDynamic(extent)) {
        dstDynamic = true;
      } else {
        dstProduct *= extent;
      }
    };
    takeSrc();
    takeDst();
    while (srcProduct != dstProduct || srcDynamic != dstDynamic) {
      // Grow the side with the smaller product. With equal products, the side
      // lacking a dynamic extent has to take one.
      bool growSrc;
      if (srcProduct != dstProduct) {
        growSrc = srcProduct < dstProduct;
      } else {
        growSrc = !srcDynamic;
      }
      if (growSrc ? srcPos == srcRank : dstPos == dstRank) {
        return std::nullopt;
      }
      if (growSrc) {
        takeSrc();
      } else {
        takeDst();
      }
    }
    collapse.push_back(llvm::to_vector(llvm::seq(srcBegin, srcPos)));
    expand.push_back(llvm::to_vector(llvm::seq(dstBegin, dstPos)));
  }

  // When a side is exhausted, the other side may only have unit dimensions
  // left; they join the last run.
  if (!llvm::all_of(src.drop_front(srcPos), [](int64_t e) { return e == 1; }) ||
      !llvm::all_of(dst.drop_front(dstPos), [](int64_t e) { return e == 1; })) {
    return std::nullopt;
  }
  if (!collapse.empty()) {
    for (int64_t dim = srcPos; dim < srcRank; ++dim) {
      collapse.back().push_back(dim);
    }
    for (int64_t dim = dstPos; dim < dstRank; ++dim) {
      expand.back().push_back(dim);
    }
  }
  return result;
}

/// The reassociations that replace a reshape from `srcType` to `dstType`, or
/// std::nullopt if there are none. Both have the same number of groups.
std::optional<ReassociationPair> getReassociations(RankedTensorType srcType,
                                                   RankedTensorType dstType) {
  if (srcType == dstType) {
    return ReassociationPair{identityReassociation(srcType.getRank()),
                             identityReassociation(dstType.getRank())};
  }
  if (std::optional<SmallVector<ReassociationIndices>> reassociation =
          getReassociationIndicesForReshape(srcType, dstType)) {
    if (srcType.getRank() > dstType.getRank()) {
      return ReassociationPair{std::move(*reassociation),
                               identityReassociation(dstType.getRank())};
    }
    return ReassociationPair{identityReassociation(srcType.getRank()),
                             std::move(*reassociation)};
  }
  return computeReassociations(srcType.getShape(), dstType.getShape());
}

/// Builds `ShapeOracle`s of the functions that contain reshapes, once per
/// function. The oracles describe the IR as it is when they are built, so all
/// queries have to precede the first change to the IR.
class OracleCache {
public:
  const ShapeOracle &get(Operation *op) {
    auto function = op->getParentOfType<FunctionOpInterface>();
    assert(function && "reshape outside of a function");
    std::unique_ptr<ShapeOracle> &oracle = oracles[function];
    if (!oracle) {
      oracle = std::make_unique<ShapeOracle>(function);
    }
    return *oracle;
  }

private:
  llvm::DenseMap<Operation *, std::unique_ptr<ShapeOracle>> oracles;
};

/// The number of elements in `dims` of the shaped value `tensor`, or
/// std::nullopt if the oracle does not know their extents.
std::optional<PolyExpr> getVolume(const ShapeOracle &oracle, Value tensor,
                                  ArrayRef<int64_t> dims) {
  PolyExpr volume = PolyExpr::getConstant(oracle.getContext(), 1);
  for (int64_t dim : dims) {
    FailureOr<PolyExpr> extent = oracle.getExtent(tensor, dim);
    if (failed(extent)) {
      return std::nullopt;
    }
    volume = volume * *extent;
  }
  return volume;
}

/// Whether the collapse and expansion along `reassociations` give every result
/// dimension the extent that `reshape` asks for. A reshape only guarantees that
/// its input and result hold the same number of elements, so a group with
/// dynamic extents holds as many elements on both sides only if it is the only
/// such group, or if the oracle proves that the input dimensions of the group
/// hold as many elements as the requested result dimensions of the group. For
/// example, `?x? -> ?x?` may move elements between the two dimensions unless
/// its `dynamic_dims` are the extents of its input.
bool preservesExtents(ReshapeOp reshape,
                      const ReassociationPair &reassociations,
                      OracleCache &oracles) {
  ArrayRef<int64_t> dstShape = reshape.getOutput().getType().getShape();
  ArrayRef<int64_t> srcShape = reshape.getInput().getType().getShape();
  auto isDynamic = [](ArrayRef<int64_t> shape, ArrayRef<int64_t> dims) {
    return llvm::any_of(
        dims, [&](int64_t dim) { return ShapedType::isDynamic(shape[dim]); });
  };
  SmallVector<size_t> dynamicGroups;
  for (size_t group = 0; group < reassociations.first.size(); ++group) {
    if (isDynamic(srcShape, reassociations.first[group]) ||
        isDynamic(dstShape, reassociations.second[group])) {
      dynamicGroups.push_back(group);
    }
  }
  if (dynamicGroups.size() <= 1) {
    return true;
  }

  ValueRange dynamicSizes = reshape.getDynamicSizes();
  if (dynamicSizes.size() !=
      reshape.getOutput().getType().getNumDynamicDims()) {
    return false;
  }
  const ShapeOracle &oracle = oracles.get(reshape);
  size_t unproven = 0;
  for (size_t group : dynamicGroups) {
    std::optional<PolyExpr> srcVolume =
        getVolume(oracle, reshape.getInput(), reassociations.first[group]);
    // The requested extents: the constants of the static dimensions and the
    // `dynamic_dims` operands for the others.
    std::optional<PolyExpr> dstVolume =
        PolyExpr::getConstant(oracle.getContext(), 1);
    for (int64_t dim : reassociations.second[group]) {
      if (!dstVolume) {
        break;
      }
      if (ShapedType::isDynamic(dstShape[dim])) {
        int64_t index =
            llvm::count_if(dstShape.take_front(dim), ShapedType::isDynamic);
        FailureOr<PolyExpr> extent = oracle.getIndex(dynamicSizes[index]);
        dstVolume = succeeded(extent) ? std::optional(*dstVolume * *extent)
                                      : std::nullopt;
      } else {
        dstVolume = *dstVolume *
                    PolyExpr::getConstant(oracle.getContext(), dstShape[dim]);
      }
    }
    if (!srcVolume || !dstVolume ||
        oracle.areEqual(*srcVolume, *dstVolume) != true) {
      ++unproven;
    }
  }
  return unproven <= 1;
}

/// How to replace one reshape.
struct Plan {
  ReshapeOp reshape;
  ReassociationPair reassociations;
};

/// Decides whether `reshape` can be replaced by `tensor.collapse_shape` and
/// `tensor.expand_shape`, and with which reassociations. Does not change the
/// IR. Returns std::nullopt if the reshape is not supported.
std::optional<Plan> plan(ReshapeOp reshape, OracleCache &oracles) {
  RankedTensorType srcType = reshape.getInput().getType();
  RankedTensorType dstType = reshape.getOutput().getType();
  if (srcType.getEncoding() || dstType.getEncoding()) {
    return std::nullopt;
  }
  // A reshape of an empty tensor has no meaningful group structure.
  if (llvm::is_contained(srcType.getShape(), 0) ||
      llvm::is_contained(dstType.getShape(), 0)) {
    return std::nullopt;
  }
  std::optional<ReassociationPair> reassociations =
      getReassociations(srcType, dstType);
  if (!reassociations || !preservesExtents(reshape, *reassociations, oracles)) {
    return std::nullopt;
  }
  // The expansion takes its dynamic extents from the reshape, which supplies
  // one per dynamic result dimension.
  bool needExpand =
      static_cast<int64_t>(reassociations->second.size()) != dstType.getRank();
  if (needExpand &&
      reshape.getDynamicSizes().size() != dstType.getNumDynamicDims()) {
    return std::nullopt;
  }
  return Plan{reshape, std::move(*reassociations)};
}

/// Replaces the reshape of `plan` with the collapse and the expansion, leaving
/// out the one that changes nothing. Reads only the operands of the reshape,
/// so it does not depend on the order in which plans are applied.
void apply(const Plan &plan, IRRewriter &rewriter) {
  ReshapeOp reshape = plan.reshape;
  RankedTensorType srcType = reshape.getInput().getType();
  RankedTensorType dstType = reshape.getOutput().getType();
  const auto &[collapse, expand] = plan.reassociations;
  bool needCollapse =
      static_cast<int64_t>(collapse.size()) != srcType.getRank();
  bool needExpand = static_cast<int64_t>(expand.size()) != dstType.getRank();

  rewriter.setInsertionPoint(reshape);
  Location loc = reshape.getLoc();
  Value value = reshape.getInput();
  if (needCollapse) {
    value = tensor::CollapseShapeOp::create(rewriter, loc, value, collapse);
  }
  if (needExpand) {
    SmallVector<OpFoldResult> outputShape =
        getMixedValues(dstType.getShape(), reshape.getDynamicSizes(), rewriter);
    value = tensor::ExpandShapeOp::create(rewriter, loc, dstType, value, expand,
                                          outputShape);
  }
  rewriter.replaceOp(reshape, value);
}

struct DecomposeReshapePass
    : nv_tensor_ir::impl::DecomposeReshapePassBase<DecomposeReshapePass> {
  void runOnOperation() override {
    SmallVector<ReshapeOp> reshapes;
    getOperation()->walk(
        [&](ReshapeOp reshape) { reshapes.push_back(reshape); });
    if (reshapes.empty()) {
      markAllAnalysesPreserved();
      return;
    }

    // Plan every reshape before changing the IR: the oracles describe the IR
    // as it is now. A plan holds the reshape and plain reassociations, and
    // `apply` reads only the operands of that reshape, so applying one plan
    // does not invalidate another. A reshape that is not supported stays as it
    // is.
    OracleCache oracles;
    SmallVector<Plan> plans;
    for (ReshapeOp reshape : reshapes) {
      if (std::optional<Plan> p = plan(reshape, oracles)) {
        plans.push_back(std::move(*p));
      }
    }
    IRRewriter rewriter(&getContext());
    for (const Plan &p : plans) {
      apply(p, rewriter);
    }
  }
};

} // namespace
