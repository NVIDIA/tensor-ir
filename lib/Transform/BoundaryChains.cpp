// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "BoundaryChains.h"

#include "tensor_ir/Analysis/ProgramBoundary.h"

#include "mlir/Dialect/MemRef/IR/MemRef.h"

#include "llvm/ADT/STLExtras.h"

using namespace mlir;
using namespace mlir::nv_tensor_ir;
using namespace mlir::nv_tensor_ir::normalization;

/// Merges the leaves of `dim` that step through memory contiguously, outermost
/// first, and drops its unit leaves. Returns std::nullopt unless at most one
/// leaf remains; a dimension without leaves is a unit dimension.
static std::optional<std::optional<LayoutLeaf>>
coalesceDimension(const LayoutDim &dim) {
  SmallVector<LayoutLeaf, 2> merged;
  for (const LayoutLeaf &leaf : dim.leaves) {
    if (leaf.size.isOne()) {
      continue;
    }
    if (!merged.empty()) {
      LayoutLeaf &outer = merged.back();
      PolyExpr pitch = (leaf.stride * leaf.size).normalize();
      if (pitch && outer.stride == pitch) {
        PolyExpr size = (outer.size * leaf.size).normalize();
        if (!size) {
          return std::nullopt;
        }
        outer = LayoutLeaf(size, leaf.stride);
        continue;
      }
    }
    merged.push_back(leaf);
  }
  if (merged.size() > 1) {
    return std::nullopt;
  }
  if (merged.empty()) {
    return std::optional<LayoutLeaf>();
  }
  return std::optional<LayoutLeaf>(merged.front());
}

FailureOr<BoundaryViewParams>
nv_tensor_ir::getBoundaryViewParams(const LayoutSource &leaf) {
  assert(leaf.isTensor() && "expected a tensor leaf");
  PolyExprContext &ctx = leaf.getExprContext();
  const SymbolicLayout &layout = leaf.getLayout();
  size_t rank = layout.getRank();
  PolyExpr one = PolyExpr::getConstant(ctx, 1);
  BoundaryViewParams params;
  params.buffer = leaf.getBuffer();
  params.offset = leaf.getOffset();
  params.sizes.assign(rank, one);
  params.strides.assign(rank, one);
  PolyExpr pitch = one;
  for (size_t dim = rank; dim-- > 0;) {
    std::optional<std::optional<LayoutLeaf>> coalesced =
        coalesceDimension(layout.getDim(dim));
    if (!coalesced) {
      return failure();
    }
    if (!*coalesced || (*coalesced)->stride.isZero()) {
      params.strides[dim] = pitch;
      continue;
    }
    params.sizes[dim] = (*coalesced)->size;
    params.strides[dim] = (*coalesced)->stride;
    pitch = ((*coalesced)->stride * (*coalesced)->size).normalize();
    if (!pitch) {
      return failure();
    }
  }
  return params;
}

/// Whether `params` view the whole buffer of extents `shape` and strides
/// `strides` in place.
static bool isArgumentView(const BoundaryViewParams &params,
                           ArrayRef<PolyExpr> shape,
                           ArrayRef<PolyExpr> strides) {
  return shape.size() == params.sizes.size() && params.offset.isZero() &&
         llvm::all_of(llvm::seq<size_t>(0, shape.size()), [&](size_t dim) {
           return params.sizes[dim] == shape[dim] &&
                  (params.sizes[dim].isOne() ||
                   params.strides[dim] == strides[dim]);
         });
}

/// Returns `extent`, a size, stride, or offset of a view of `buffer`.
static FailureOr<OpFoldResult> getViewExtent(OpBuilder &builder, Location loc,
                                             const PolyExpr &extent,
                                             const ShapeOracle &relations,
                                             MaterializationCache &cache) {
  PolyExpr key = extent.normalize();
  if (std::optional<int64_t> constant = key.getConstantInt64()) {
    return OpFoldResult(builder.getIndexAttr(*constant));
  }
  FailureOr<OpFoldResult> value =
      relations.materialize(builder, loc, key, cache);
  if (failed(value)) {
    std::string text;
    llvm::raw_string_ostream os(text);
    key.print(os);
    return emitError(loc) << "extent " << text << " has no runtime value";
  }
  return *value;
}

FailureOr<Value> nv_tensor_ir::createBoundaryView(
    OpBuilder &builder, Location loc, const BoundaryViewParams &params,
    const ShapeOracle &relations, MaterializationCache &cache) {
  auto buffer = cast<BlockArgument>(params.buffer);
  FailureOr<SmallVector<PolyExpr>> bufferShape = relations.getShape(buffer);
  FailureOr<SmallVector<PolyExpr>> bufferStrides = relations.getStrides(buffer);
  if (succeeded(bufferShape) && succeeded(bufferStrides) &&
      isArgumentView(params, *bufferShape, *bufferStrides)) {
    return buffer;
  }
  cache.preferred = buffer;
  FailureOr<OpFoldResult> offset =
      getViewExtent(builder, loc, params.offset, relations, cache);
  if (failed(offset)) {
    return failure();
  }
  SmallVector<OpFoldResult> sizes, strides;
  for (auto [size, stride] : llvm::zip_equal(params.sizes, params.strides)) {
    FailureOr<OpFoldResult> mixedSize =
        getViewExtent(builder, loc, size, relations, cache);
    FailureOr<OpFoldResult> mixedStride =
        getViewExtent(builder, loc, stride, relations, cache);
    if (failed(mixedSize) || failed(mixedStride)) {
      return failure();
    }
    sizes.push_back(*mixedSize);
    strides.push_back(*mixedStride);
  }
  return memref::ReinterpretCastOp::create(builder, loc, buffer, *offset, sizes,
                                           strides)
      .getResult();
}
