// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/// Attaches `nv_tensor_ir.allow_tma = false` to every GraphOp result whose
/// contiguous memory run is not provably a multiple of 16 bytes.
///
/// Why: when the stored view collapses to a single contiguous run (e.g. a
/// `tensor<65xf32>` or `tensor<65x1xf32>` output), `tileiras` up to 13.5.24
/// selects a 1D TMA store (`cp.async.bulk.tensor.1d`). Bulk stores write
/// in 16-byte granules, so the boundary CTA overwrites the bytes between
/// the end of the output (260 B here) and the next 16-byte boundary (272 B)
/// with zeros. `tileiras` 13.5.28+ rejects the TMA store itself
/// ("contiguous tensor extent not 16-byte aligned"); this pass makes the
/// generated code independent of the `tileiras` version by forbidding TMA for
/// such outputs up front. The `allow_tma = false` result attribute is already
/// forwarded to the `store_view_tko` optimization hints by the lowering.
///
/// Scope and conservatism:
///   - The contiguous run is computed by folding dimensions in ascending
///     stride order while `stride == product of already folded extents`;
///     unit-extent dimensions are ignored.
///   - A run that cannot be proven aligned (e.g. an unknown extent that is
///     reached before the run is 16-byte aligned) disables TMA.
///   - Aligned outputs, including partial boundary tiles in 2D+, keep TMA:
///     tensor-map clipping is exact per element when the contiguous run is
///     16-byte aligned.
///   - Results that already carry `allow_tma = false` are left untouched.

#include "tensor_ir/Dialect/TensorIR.h"
#include "tensor_ir/Support/TCutegen.h"
#include "tensor_ir/Transform/Passes.h"
#include "tensor_ir/Utils/Utils.h"

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/Pass/Pass.h"

#include "llvm/ADT/STLExtras.h"

namespace mlir::nv_tensor_ir {

#define GEN_PASS_DEF_DISABLEUNALIGNEDTMASTORESPASS
#include "tensor_ir/Transform/Passes.h.inc"

namespace {

namespace tcg = mlir::nv_tensor_ir::tcutegen;

/// Granule of bulk (TMA) global writes in bytes.
constexpr int64_t kTmaGranuleBytes = 16;

/// Returns true if the longest contiguous run of the tensor is provably a
/// multiple of the TMA granule.
///
/// Dimensions with static strides are folded in ascending stride order while
/// `stride == product of already folded extents`; unit-extent dimensions are
/// ignored. The result is a lower-bound view of the real run that is sound for
/// this question:
///   - A dimension with a dynamic stride is skipped. It can only extend the
///     real run, and extending an aligned run keeps it aligned. (It cannot sit
///     at stride 1 while a static unit-stride dimension exists, as the layout
///     would alias.)
///   - A dynamic extent reached while folding is fine if the run folded so far
///     is already aligned (multiplying keeps it aligned); otherwise the run is
///     not provably aligned.
bool isContiguousRunAligned(RankedTensorType type,
                            const TensorDescriptor &desc) {
  // `MaterializeDefaultStrides` omits strides for rank <= 1 and for dynamic
  // shapes; all of those are row-major. Use the default layout for any missing
  // stride information.
  SmallVector<int64_t> strides;
  if (desc.strides.size() == static_cast<size_t>(type.getRank())) {
    for (const auto &stride : desc.strides) {
      strides.push_back(stride.staticValue);
    }
  } else {
    tcg::Stride rowMajor = tcg::Layout(getShapeRef(type)).stride();
    for (int64_t i = 0; i < type.getRank(); ++i) {
      auto dim = rowMajor[i];
      strides.push_back(tcg::is_static(dim) ? tcg::static_size(dim)
                                            : ShapedType::kDynamic);
    }
  }

  int64_t elementBits = type.getElementType().getIntOrFloatBitWidth();
  int64_t elementBytes = std::max<int64_t>(1, (elementBits + 7) / 8);

  SmallVector<std::pair<int64_t, int64_t>> dims; // (stride, size)
  for (auto [size, stride] : llvm::zip_equal(type.getShape(), strides)) {
    if (size != 1 && stride != ShapedType::kDynamic) {
      dims.emplace_back(stride, size);
    }
  }
  llvm::sort(dims);
  int64_t expectedStride = 1;
  int64_t runBytes = elementBytes;
  for (auto [stride, size] : dims) {
    if (stride != expectedStride) {
      break;
    }
    if (size == ShapedType::kDynamic) {
      return runBytes % kTmaGranuleBytes == 0;
    }
    runBytes *= size;
    expectedStride = stride * size;
  }
  return runBytes % kTmaGranuleBytes == 0;
}

} // namespace

struct DisableUnalignedTmaStoresPass
    : public impl::DisableUnalignedTmaStoresPassBase<
          DisableUnalignedTmaStoresPass> {
  using impl::DisableUnalignedTmaStoresPassBase<
      DisableUnalignedTmaStoresPass>::DisableUnalignedTmaStoresPassBase;

  void runOnOperation() override {
    GraphOp graphOp = getOperation();
    MLIRContext *ctx = graphOp.getContext();
    StringRef allowTmaName = TensorIRDialect::getAllowTMAAttrName();

    FailureOr<SmallVector<TensorDescriptor>> descriptors = getTensorDescriptors(
        graphOp.getResultTypes(), graphOp.getAllResultAttrs());
    if (failed(descriptors)) {
      graphOp.emitError("failed to read result descriptors");
      return signalPassFailure();
    }

    bool changed = false;
    SmallVector<Attribute> updated;
    for (auto [index, type] : llvm::enumerate(graphOp.getResultTypes())) {
      auto slot = dyn_cast_or_null<DictionaryAttr>(
          graphOp.getAllResultAttrs() &&
                  index < graphOp.getAllResultAttrs().size()
              ? graphOp.getAllResultAttrs()[index]
              : Attribute());
      auto tensorType = dyn_cast<RankedTensorType>(type);
      if (!tensorType || !isTensorType(type) ||
          !(*descriptors)[index].allowTma) {
        updated.push_back(slot ? Attribute(slot)
                               : DictionaryAttr::get(ctx, {}));
        continue;
      }
      if (isContiguousRunAligned(tensorType, (*descriptors)[index])) {
        updated.push_back(slot ? Attribute(slot)
                               : DictionaryAttr::get(ctx, {}));
        continue;
      }
      NamedAttrList attrs(slot);
      attrs.set(allowTmaName, BoolAttr::get(ctx, false));
      updated.push_back(attrs.getDictionary(ctx));
      changed = true;
    }
    if (changed) {
      graphOp.setAllResultAttrs(ArrayAttr::get(ctx, updated));
    }
  }
};

} // namespace mlir::nv_tensor_ir
