// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/// Conversion patterns for `nv_tensor_ir.gather` and `nv_tensor_ir.scatter`.

#include "tensor_ir/Dialect/TensorIR.h" // IWYU pragma: keep

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"

#include "llvm/ADT/STLExtras.h"

#include "ScalarBuilder.h"
#include "TensorToLinalgInternal.h"

using namespace mlir;
using namespace mlir::nv_tensor_ir;
using namespace mlir::nv_tensor_ir::tensor_to_linalg;

namespace {
enum class WindowBoundsMode { Unchecked, Clamp, CheckInBounds };

struct WindowStartBounds {
  Value zero;
  SmallVector<Value> highestStarts;
  SmallVector<bool> highestNonNeg;
  SmallVector<Value> componentIndices;
};
} // namespace

static WindowBoundsMode toWindowBoundsMode(GatherMode mode) {
  switch (mode) {
  case GatherMode::Unchecked:
    return WindowBoundsMode::Unchecked;
  case GatherMode::Clamp:
    return WindowBoundsMode::Clamp;
  case GatherMode::ZeroFill:
    return WindowBoundsMode::CheckInBounds;
  }
  llvm_unreachable("unknown gather mode");
}

static WindowBoundsMode toWindowBoundsMode(ScatterMode mode) {
  switch (mode) {
  case ScatterMode::Unchecked:
    return WindowBoundsMode::Unchecked;
  case ScatterMode::Clamp:
    return WindowBoundsMode::Clamp;
  case ScatterMode::Skip:
    return WindowBoundsMode::CheckInBounds;
  }
  llvm_unreachable("unknown scatter mode");
}

static ScalarCombiner toScalarCombiner(ScatterCombiner combiner) {
  switch (combiner) {
  case ScatterCombiner::Add:
    return ScalarCombiner::Add;
  case ScatterCombiner::Mul:
    return ScalarCombiner::Mul;
  case ScatterCombiner::Min:
    return ScalarCombiner::Min;
  case ScatterCombiner::Max:
    return ScalarCombiner::Max;
  case ScatterCombiner::Replace:
  case ScatterCombiner::Custom:
    llvm_unreachable("handled by caller");
  }
  llvm_unreachable("unknown scatter combiner");
}

/// Precomputes the per-indexed-dimension upper window starts and component
/// indices shared by `gather` and `scatter`.
static WindowStartBounds
prepareWindowStartBounds(OpBuilder &builder, Location loc, Value container,
                         ArrayRef<int64_t> dims,
                         ArrayRef<OpFoldResult> dimWindowSizes,
                         WindowBoundsMode mode, Value existingZero = {}) {
  WindowStartBounds bounds;
  bounds.zero = existingZero;
  if (mode != WindowBoundsMode::Unchecked) {
    if (!bounds.zero) {
      bounds.zero = arith::ConstantIndexOp::create(builder, loc, 0);
    }
    bounds.highestStarts.reserve(dims.size());
    bounds.highestNonNeg.reserve(dims.size());
    for (auto [dim, winSize] : llvm::zip_equal(dims, dimWindowSizes)) {
      auto [high, nonNeg] =
          computeMaxWindowStart(builder, loc, container, dim, winSize);
      bounds.highestStarts.push_back(high);
      bounds.highestNonNeg.push_back(nonNeg);
    }
  }
  bounds.componentIndices.reserve(dims.size());
  for (int64_t k = 0, e = dims.size(); k < e; ++k) {
    Value idx = arith::ConstantIndexOp::create(builder, loc, k);
    bounds.componentIndices.push_back(idx);
  }
  return bounds;
}

/// Extracts, casts, and bounds-handles the indexed window start for each
/// dimension in `dims`, returning `(starts, inBounds)` where `inBounds` is
/// populated when `mode == WindowBoundsMode::CheckInBounds`.
static std::pair<SmallVector<Value>, Value>
resolveWindowStarts(OpBuilder &builder, Location loc, Value indices,
                    Type sourceIndexType, ArrayRef<Value> batchCoords,
                    Value windowIdx, const WindowStartBounds &bounds,
                    WindowBoundsMode mode) {
  bool isUnsigned = isUnsignedInteger(sourceIndexType);
  Type indexType = builder.getIndexType();
  SmallVector<Value> indexCoords;
  indexCoords.reserve(batchCoords.size() + 2);
  llvm::append_range(indexCoords, batchCoords);
  indexCoords.push_back(windowIdx);
  indexCoords.push_back(Value{});

  SmallVector<Value> starts;
  starts.reserve(bounds.componentIndices.size());
  Value inBounds;
  for (auto [k, compIdx] : llvm::enumerate(bounds.componentIndices)) {
    indexCoords.back() = compIdx;
    Value rawStart =
        tensor::ExtractOp::create(builder, loc, indices, indexCoords);
    Value startIdx;
    if (isUnsigned) {
      startIdx =
          arith::IndexCastUIOp::create(builder, loc, indexType, rawStart);
    } else {
      startIdx = arith::IndexCastOp::create(builder, loc, indexType, rawStart);
    }
    if (mode == WindowBoundsMode::Clamp) {
      if (isUnsigned) {
        startIdx = arith::MinUIOp::create(builder, loc, startIdx,
                                          bounds.highestStarts[k]);
      } else {
        Value upper = arith::MinSIOp::create(builder, loc, startIdx,
                                             bounds.highestStarts[k]);
        startIdx = arith::MaxSIOp::create(builder, loc, upper, bounds.zero);
      }
    } else if (mode == WindowBoundsMode::CheckInBounds) {
      Value dimOk;
      if (isUnsigned) {
        Value leHigh =
            arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::ule,
                                  startIdx, bounds.highestStarts[k]);
        if (bounds.highestNonNeg[k]) {
          dimOk = leHigh;
        } else {
          Value nonNegHigh =
              arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::sge,
                                    bounds.highestStarts[k], bounds.zero);
          dimOk = arith::AndIOp::create(builder, loc, nonNegHigh, leHigh);
        }
      } else {
        Value geZero = arith::CmpIOp::create(
            builder, loc, arith::CmpIPredicate::sge, startIdx, bounds.zero);
        Value leHigh =
            arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::sle,
                                  startIdx, bounds.highestStarts[k]);
        dimOk = arith::AndIOp::create(builder, loc, geZero, leHigh);
      }
      if (inBounds) {
        inBounds = arith::AndIOp::create(builder, loc, inBounds, dimOk);
      } else {
        inBounds = dimOk;
      }
    }
    starts.push_back(startIdx);
  }
  return {std::move(starts), inBounds};
}

static LogicalResult convertGatherOp(GatherOp op, GatherOp::Adaptor adaptor,
                                     const TypeConverter &typeConverter,
                                     ConversionPatternRewriter &rewriter) {
  Location loc = op.getLoc();
  Value src = adaptor.getSrc();
  Value indices = adaptor.getIndices();
  auto resultType =
      cast<RankedTensorType>(typeConverter.convertType(op.getType()));
  int64_t batchDims = op.getBatchDims();
  int64_t resultRank = resultType.getRank();
  int64_t srcRank = resultRank - 1;

  SmallVector<Value> dynamicSizes;
  for (int64_t dim = 0; dim < resultRank; ++dim) {
    if (!resultType.isDynamicDim(dim)) {
      continue;
    }
    Value extent = dim < batchDims    ? getDim(rewriter, loc, src, dim)
                   : dim == batchDims ? getDim(rewriter, loc, indices, dim)
                                      : getDim(rewriter, loc, src, dim - 1);
    dynamicSizes.push_back(extent);
  }

  Value empty =
      tensor::EmptyOp::create(rewriter, loc, resultType, dynamicSizes);
  if (llvm::is_contained(resultType.getShape(), 0)) {
    rewriter.replaceOp(op, empty);
    return success();
  }

  WindowBoundsMode boundsMode = toWindowBoundsMode(op.getMode());
  Type sourceIndexType = op.getIndices().getType().getElementType();
  ArrayRef<int64_t> dims = op.getDims();

  SmallVector<OpFoldResult> dimWindowSizes;
  dimWindowSizes.reserve(dims.size());
  for (int64_t dim : dims) {
    dimWindowSizes.push_back(
        rewriter.getIndexAttr(resultType.getDimSize(dim + 1)));
  }
  WindowStartBounds bounds = prepareWindowStartBounds(
      rewriter, loc, src, dims, dimWindowSizes, boundsMode);

  Value zeroElem;
  if (boundsMode == WindowBoundsMode::CheckInBounds) {
    Type elementType = resultType.getElementType();
    TypedAttr zeroAttr = isa<Float8E8M0FNUType>(elementType)
                             ? TypedAttr{}
                             : rewriter.getZeroAttr(elementType);
    if (!zeroAttr) {
      return rewriter.notifyMatchFailure(
          op, "zero_fill requires an element type with a zero value");
    }
    zeroElem = arith::ConstantOp::create(rewriter, loc, zeroAttr);
  }

  Value result = createParallelGeneric(
      rewriter, loc, ValueRange{}, empty,
      [&](OpBuilder &bodyBuilder, Location bodyLoc, ValueRange) -> Value {
        SmallVector<Value> batchCoords;
        batchCoords.reserve(batchDims);
        for (int64_t b = 0; b < batchDims; ++b) {
          Value coord = linalg::IndexOp::create(bodyBuilder, bodyLoc, b);
          batchCoords.push_back(coord);
        }
        Value windowIdx =
            linalg::IndexOp::create(bodyBuilder, bodyLoc, batchDims);

        SmallVector<Value> srcCoords(srcRank);
        for (int64_t b = 0; b < batchDims; ++b) {
          srcCoords[b] = batchCoords[b];
        }
        for (int64_t dim = batchDims; dim < srcRank; ++dim) {
          Value coord = linalg::IndexOp::create(bodyBuilder, bodyLoc, dim + 1);
          srcCoords[dim] = coord;
        }

        auto [starts, inBounds] =
            resolveWindowStarts(bodyBuilder, bodyLoc, indices, sourceIndexType,
                                batchCoords, windowIdx, bounds, boundsMode);
        for (auto [k, dim] : llvm::enumerate(dims)) {
          srcCoords[dim] = arith::AddIOp::create(bodyBuilder, bodyLoc,
                                                 starts[k], srcCoords[dim]);
        }

        if (boundsMode == WindowBoundsMode::CheckInBounds) {
          auto ifOp = scf::IfOp::create(bodyBuilder, bodyLoc,
                                        TypeRange{resultType.getElementType()},
                                        inBounds, /*withElseRegion=*/true);
          OpBuilder::InsertionGuard guard(bodyBuilder);
          bodyBuilder.setInsertionPointToStart(&ifOp.getThenRegion().front());
          Value elem =
              tensor::ExtractOp::create(bodyBuilder, bodyLoc, src, srcCoords);
          scf::YieldOp::create(bodyBuilder, bodyLoc, elem);
          bodyBuilder.setInsertionPointToStart(&ifOp.getElseRegion().front());
          scf::YieldOp::create(bodyBuilder, bodyLoc, zeroElem);
          return ifOp.getResult(0);
        }

        return tensor::ExtractOp::create(bodyBuilder, bodyLoc, src, srcCoords);
      });
  rewriter.replaceOp(op, result);
  return success();
}

static LogicalResult convertScatterOp(ScatterOp op, ScatterOp::Adaptor adaptor,
                                      ConversionPatternRewriter &rewriter) {
  Location loc = op.getLoc();
  ValueRange dests = adaptor.getDests();
  Value indices = adaptor.getIndices();
  ValueRange updates = adaptor.getUpdates();
  unsigned numDests = op.getNumDests();

  auto updatesType = cast<RankedTensorType>(updates.front().getType());
  if (llvm::is_contained(updatesType.getShape(), 0)) {
    rewriter.replaceOp(op, dests);
    return success();
  }

  auto destType = cast<RankedTensorType>(dests.front().getType());
  int64_t rank = destType.getRank();
  int64_t batchDims = op.getBatchDims();
  ArrayRef<int64_t> dims = op.getDims();
  WindowBoundsMode boundsMode = toWindowBoundsMode(op.getMode());
  ScatterCombiner combiner = op.getCombiner();
  Type sourceIndexType = op.getIndices().getType().getElementType();

  SmallVector<Type> destTypes;
  SmallVector<Type> sourceDestElemTypes;
  destTypes.reserve(numDests);
  sourceDestElemTypes.reserve(numDests);
  for (unsigned i = 0; i < numDests; ++i) {
    destTypes.push_back(dests[i].getType());
    sourceDestElemTypes.push_back(
        cast<RankedTensorType>(op.getDests()[i].getType()).getElementType());
  }

  Value zero = arith::ConstantIndexOp::create(rewriter, loc, 0);
  Value one = arith::ConstantIndexOp::create(rewriter, loc, 1);

  // Outer loop bounds: leading batch dimensions followed by window count.
  SmallVector<Value> outerBounds;
  outerBounds.reserve(batchDims + 1);
  for (int64_t b = 0; b < batchDims; ++b) {
    OpFoldResult size = tensor::getMixedSize(rewriter, loc, dests.front(), b);
    Value bound = getValueOrCreateConstantIndexOp(rewriter, loc, size);
    outerBounds.push_back(bound);
  }
  OpFoldResult numWindowsSize =
      tensor::getMixedSize(rewriter, loc, indices, batchDims);
  Value numWindows =
      getValueOrCreateConstantIndexOp(rewriter, loc, numWindowsSize);
  outerBounds.push_back(numWindows);

  // Inner loop bounds: window extents for each non-batch destination dim.
  SmallVector<OpFoldResult> windowMixedSizes;
  SmallVector<Value> windowBounds;
  windowMixedSizes.reserve(rank - batchDims);
  windowBounds.reserve(rank - batchDims);
  for (int64_t dim = batchDims; dim < rank; ++dim) {
    OpFoldResult winSize =
        tensor::getMixedSize(rewriter, loc, updates.front(), dim + 1);
    windowMixedSizes.push_back(winSize);
    Value bound = getValueOrCreateConstantIndexOp(rewriter, loc, winSize);
    windowBounds.push_back(bound);
  }

  SmallVector<OpFoldResult> dimWindowSizes;
  dimWindowSizes.reserve(dims.size());
  for (int64_t dim : dims) {
    dimWindowSizes.push_back(windowMixedSizes[dim - batchDims]);
  }
  WindowStartBounds bounds = prepareWindowStartBounds(
      rewriter, loc, dests.front(), dims, dimWindowSizes, boundsMode, zero);

  SmallVector<bool> isIndexedDim(rank, false);
  for (int64_t dim : dims) {
    isIndexedDim[dim] = true;
  }

  SmallVector<Value> outerLbs(outerBounds.size(), zero);
  SmallVector<Value> outerSteps(outerBounds.size(), one);
  SmallVector<Value> windowLbs(windowBounds.size(), zero);
  SmallVector<Value> windowSteps(windowBounds.size(), one);

  scf::LoopNest outerNest = scf::buildLoopNest(
      rewriter, loc, outerLbs, outerBounds, outerSteps, dests,
      [&](OpBuilder &builder, Location bodyLoc, ValueRange outerIVs,
          ValueRange windowDests) -> scf::ValueVector {
        SmallVector<Value> batchIVs(outerIVs.take_front(batchDims));
        Value windowIV = outerIVs.back();

        auto [indexedStarts, inBounds] =
            resolveWindowStarts(builder, bodyLoc, indices, sourceIndexType,
                                batchIVs, windowIV, bounds, boundsMode);
        SmallVector<Value> starts(rank, zero);
        for (int64_t b = 0; b < batchDims; ++b) {
          starts[b] = batchIVs[b];
        }
        for (auto [k, dim] : llvm::enumerate(dims)) {
          starts[dim] = indexedStarts[k];
        }

        auto emitWindowUpdate = [&](ValueRange currentDests) {
          return scf::buildLoopNest(
                     builder, bodyLoc, windowLbs, windowBounds, windowSteps,
                     currentDests,
                     [&](OpBuilder &innerBuilder, Location innerLoc,
                         ValueRange windowIVs,
                         ValueRange innerDests) -> scf::ValueVector {
                       SmallVector<Value> destCoords;
                       destCoords.reserve(rank);
                       llvm::append_range(destCoords, batchIVs);
                       for (int64_t dim = batchDims; dim < rank; ++dim) {
                         Value offset = windowIVs[dim - batchDims];
                         Value coord = offset;
                         if (isIndexedDim[dim]) {
                           coord = arith::AddIOp::create(innerBuilder, innerLoc,
                                                         starts[dim], offset);
                         }
                         destCoords.push_back(coord);
                       }

                       SmallVector<Value> updCoords;
                       updCoords.reserve(rank + 1);
                       llvm::append_range(updCoords, batchIVs);
                       updCoords.push_back(windowIV);
                       llvm::append_range(updCoords, windowIVs);

                       SmallVector<Value> updVals;
                       updVals.reserve(numDests);
                       for (unsigned i = 0; i < numDests; ++i) {
                         Value val = tensor::ExtractOp::create(
                             innerBuilder, innerLoc, updates[i], updCoords);
                         updVals.push_back(val);
                       }

                       SmallVector<Value> newVals;
                       if (combiner == ScatterCombiner::Replace) {
                         newVals = std::move(updVals);
                       } else {
                         SmallVector<Value> curVals;
                         curVals.reserve(numDests);
                         for (unsigned i = 0; i < numDests; ++i) {
                           Value val = tensor::ExtractOp::create(
                               innerBuilder, innerLoc, innerDests[i],
                               destCoords);
                           curVals.push_back(val);
                         }
                         if (combiner == ScatterCombiner::Custom) {
                           SmallVector<Value> regionArgs;
                           regionArgs.reserve(2 * numDests);
                           llvm::append_range(regionArgs, curVals);
                           llvm::append_range(regionArgs, updVals);
                           newVals = cloneScalarRegion(
                               innerBuilder, op.getBody().front(), regionArgs);
                         } else {
                           ScalarCombiner scalarCombiner =
                               toScalarCombiner(combiner);
                           newVals.reserve(numDests);
                           for (unsigned i = 0; i < numDests; ++i) {
                             Value combined = buildScalarCombiner(
                                 innerBuilder, innerLoc, scalarCombiner,
                                 curVals[i], updVals[i],
                                 sourceDestElemTypes[i]);
                             newVals.push_back(combined);
                           }
                         }
                       }

                       scf::ValueVector nextDests;
                       nextDests.reserve(numDests);
                       for (unsigned i = 0; i < numDests; ++i) {
                         Value updated = tensor::InsertOp::create(
                             innerBuilder, innerLoc, newVals[i], innerDests[i],
                             destCoords);
                         nextDests.push_back(updated);
                       }
                       return nextDests;
                     })
              .results;
        };

        if (boundsMode == WindowBoundsMode::CheckInBounds) {
          auto ifOp = scf::IfOp::create(builder, bodyLoc, destTypes, inBounds,
                                        /*withElseRegion=*/true);
          OpBuilder::InsertionGuard guard(builder);
          builder.setInsertionPointToStart(&ifOp.getThenRegion().front());
          scf::ValueVector updated = emitWindowUpdate(windowDests);
          scf::YieldOp::create(builder, bodyLoc, updated);
          builder.setInsertionPointToStart(&ifOp.getElseRegion().front());
          scf::YieldOp::create(builder, bodyLoc, windowDests);
          return scf::ValueVector(ifOp.getResults());
        }

        return emitWindowUpdate(windowDests);
      });

  rewriter.replaceOp(op, outerNest.results);
  return success();
}

namespace {
class GatherScatterOpConversion final : public ConversionPattern {
public:
  GatherScatterOpConversion(const TypeConverter &typeConverter,
                            StringRef rootName, MLIRContext *context)
      : ConversionPattern(typeConverter, rootName, /*benefit=*/1, context) {}

  LogicalResult
  matchAndRewrite(Operation *op, ArrayRef<Value> operands,
                  ConversionPatternRewriter &rewriter) const override {
    if (auto gather = dyn_cast<GatherOp>(op)) {
      return convertGatherOp(gather, GatherOp::Adaptor(operands, gather),
                             *getTypeConverter(), rewriter);
    }
    if (auto scatter = dyn_cast<ScatterOp>(op)) {
      return convertScatterOp(scatter, ScatterOp::Adaptor(operands, scatter),
                              rewriter);
    }
    return failure();
  }
};
} // namespace

void mlir::nv_tensor_ir::tensor_to_linalg::
    populateGatherScatterToLinalgPatterns(RewritePatternSet &patterns,
                                          const TypeConverter &typeConverter,
                                          ConversionTarget &target) {
  MLIRContext *context = patterns.getContext();
  for (StringRef name :
       {GatherOp::getOperationName(), ScatterOp::getOperationName()}) {
    target.addIllegalOp(OperationName(name, context));
    patterns.add<GatherScatterOpConversion>(typeConverter, name, context);
  }
}
