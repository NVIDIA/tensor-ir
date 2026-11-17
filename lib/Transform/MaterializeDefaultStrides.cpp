// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/// Attaches a row-major stride attribute to every GraphOp argument and result
/// of RankedTensorType that does not already declare one. Running this pass at the
/// front of every backend pipeline turns TensorIR's row-major default into an
/// explicit IR fact, so downstream code can read strides from the graph
/// attributes without needing to know the default-layout convention.

#include "tensor_ir/Dialect/TensorIR.h"
#include "tensor_ir/Transform/Passes.h"

#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/Pass/Pass.h"

#include "llvm/Support/ErrorHandling.h"

namespace mlir::nv_tensor_ir {

#define GEN_PASS_DEF_MATERIALIZEDEFAULTSTRIDESPASS
#include "tensor_ir/Transform/Passes.h.inc"

namespace {

/// If `existing` has no `nv_tensor_ir.mem_layout` strides, return a new
/// dictionary whose layout has row-major strides and keeps any alignment.
/// Otherwise return `existing` unchanged. Skipped cases:
///   - Rank <= 1: trivially contiguous (stride is always 1); materializing
///     just clutters IR with `strides = [1]`.
///   - Any dynamic shape dim: materializing would introduce dynamic stride
///     values that the kernel launcher does not pass (the ABI only knows
///     about dynamic strides that were already explicit in the graph), so
///     the generated kernel would expect more args than it receives.
///     Dynamic-shape graphs fall back to the codegen-time row-major default.
DictionaryAttr ensureStrideEntry(MLIRContext *ctx, DictionaryAttr existing,
                                 RankedTensorType tensorTy,
                                 StringRef layoutName) {
  auto layout =
      existing ? existing.getAs<MemLayoutAttr>(layoutName) : MemLayoutAttr();
  if (layout && layout.hasStrides()) {
    return existing;
  }
  if (tensorTy.getRank() <= 1 || !tensorTy.hasStaticShape()) {
    return existing ? existing : DictionaryAttr::get(ctx, {});
  }
  NamedAttrList attrs;
  if (existing) {
    attrs.append(existing.getValue());
  }
  attrs.set(layoutName,
            MemLayoutAttr::get(ctx, computeSuffixProduct(tensorTy.getShape()),
                               layout ? layout.getAlignment() : std::nullopt));
  return attrs.getDictionary(ctx);
}

/// Materialize stride entries on one attribute array (arg_attrs or res_attrs).
/// Returns the new ArrayAttr and sets `changed` to true if any slot was
/// updated. `types` provides the per-slot types so non-tensor slots are
/// passed through.
ArrayAttr materializeStrides(MLIRContext *ctx, ArrayAttr existing,
                             ArrayRef<Type> types, StringRef layoutName,
                             bool &changed) {
  SmallVector<Attribute> updated;
  updated.reserve(types.size());
  for (size_t i = 0; i < types.size(); ++i) {
    auto tensorTy = dyn_cast<RankedTensorType>(types[i]);
    DictionaryAttr slot;
    if (existing && i < existing.size()) {
      slot = dyn_cast_or_null<DictionaryAttr>(existing[i]);
    }
    if (!tensorTy) {
      updated.push_back(slot ? Attribute(slot) : DictionaryAttr::get(ctx, {}));
      continue;
    }
    DictionaryAttr next = ensureStrideEntry(ctx, slot, tensorTy, layoutName);
    if (next != slot) {
      changed = true;
    }
    updated.push_back(next);
  }
  return ArrayAttr::get(ctx, updated);
}

} // namespace

struct MaterializeDefaultStridesPass
    : public impl::MaterializeDefaultStridesPassBase<
          MaterializeDefaultStridesPass> {
  using impl::MaterializeDefaultStridesPassBase<
      MaterializeDefaultStridesPass>::MaterializeDefaultStridesPassBase;

  void runOnOperation() override {
    GraphOp graphOp = getOperation();
    MLIRContext *ctx = graphOp.getContext();
    StringRef layoutName = TensorIRDialect::getMemLayoutAttrName();

    bool argsChanged = false;
    ArrayAttr newArgAttrs =
        materializeStrides(ctx, graphOp.getAllArgAttrs(),
                           graphOp.getArgumentTypes(), layoutName, argsChanged);
    if (argsChanged) {
      graphOp.setAllArgAttrs(newArgAttrs);
    }

    bool resultsChanged = false;
    ArrayAttr newResAttrs = materializeStrides(ctx, graphOp.getAllResultAttrs(),
                                               graphOp.getResultTypes(),
                                               layoutName, resultsChanged);
    if (resultsChanged) {
      graphOp.setAllResultAttrs(newResAttrs);
    }
  }
};

} // namespace mlir::nv_tensor_ir
