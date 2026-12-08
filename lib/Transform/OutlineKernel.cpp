// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/// The tiled-program formation pipeline uses a mapped scf.forall as its
/// inspectable launch model. This pass separates that model into host and device
/// IR. The retained host wrapper replaces the forall with gpu.launch_func. The
/// destination-passing device entry point is nested in a gpu.module, reads its
/// launch coordinates through standard GPU operations, and contains the
/// original per-tile computation.

#include "tensor_ir/Dialect/TensorIR.h"
#include "tensor_ir/Transform/Passes.h" // IWYU pragma: keep

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/RegionUtils.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <tuple>

using namespace mlir;
using namespace mlir::nv_tensor_ir;

namespace mlir::nv_tensor_ir {

#define GEN_PASS_DEF_OUTLINEKERNELPASS
#include "tensor_ir/Transform/Passes.h.inc"

} // namespace mlir::nv_tensor_ir

static constexpr llvm::StringLiteral dispatchSuffix = "_dispatch";

/// Return a collision-free dispatch-wrapper name derived from `kernelName`.
static std::string getDispatchName(SymbolTable &symbolTable,
                                   StringRef kernelName) {
  std::string base = (kernelName + dispatchSuffix).str();
  if (!symbolTable.lookup(base)) {
    return base;
  }

  for (unsigned suffix = 0;; ++suffix) {
    std::string candidate = base + "_" + std::to_string(suffix);
    if (!symbolTable.lookup(candidate)) {
      return candidate;
    }
  }
}

/// Order a capture by its earliest dependency in the preferred argument order.
/// Captures without a matching dependency sort after the preferred arguments.
static unsigned getCaptureOrder(Value capture,
                                const DenseMap<Value, unsigned> &order) {
  unsigned position = order.size();
  SmallVector<Value> worklist{capture};
  llvm::SmallPtrSet<Operation *, 8> visited;
  while (!worklist.empty()) {
    Value value = worklist.pop_back_val();
    if (auto it = order.find(value); it != order.end()) {
      position = std::min(position, it->second);
      continue;
    }
    Operation *op = value.getDefiningOp();
    if (op && visited.insert(op).second) {
      llvm::append_range(worklist, op->getOperands());
    }
  }
  return position;
}

namespace {
/// Record every rematerialized result so captures can reuse the cloned producer,
/// including captures of another result from the same operation.
class RegionClosureRewriter : public IRRewriter {
public:
  explicit RegionClosureRewriter(const OpBuilder &builder)
      : IRRewriter(builder) {}

  void replaceUsesWithIf(Value from, Value to,
                         llvm::function_ref<bool(OpOperand &)> predicate,
                         bool *allUsesReplaced = nullptr) override {
    IRRewriter::replaceUsesWithIf(from, to, predicate, allUsesReplaced);
    if (isa<OpResult>(to)) {
      rematerialized[from] = to;
    }
  }

  Value getRematerialized(Value value) const {
    return rematerialized.lookup(value);
  }

private:
  DenseMap<Value, Value> rematerialized;
};
} // namespace

/// Close a region, rematerializing operations selected by the caller.
/// Keep existing block arguments in place and stably order the new arguments
/// by their dependencies on `preferredOrder`. Multiple views of one argument
/// retain capture order, as do values without a preferred argument dependency.
/// Required captures precede the other captures and remain even when unused.
static SmallVector<Value>
closeRegion(RewriterBase &rewriter, Region &region, ValueRange preferredOrder,
            ValueRange requiredCaptures,
            llvm::function_ref<bool(Operation *)> cloneOperationIntoRegion) {
  unsigned numOriginalArgs = region.getNumArguments();
  RegionClosureRewriter closureRewriter(rewriter);
  SmallVector<Value> captures = mlir::makeRegionIsolatedFromAbove(
      closureRewriter, region, cloneOperationIntoRegion);

  DenseMap<Value, unsigned> requiredOrder;
  for (auto [index, value] : llvm::enumerate(requiredCaptures)) {
    requiredOrder[value] = index;
    if (!llvm::is_contained(captures, value)) {
      region.addArgument(value.getType(), value.getLoc());
      captures.push_back(value);
    }
  }
  DenseMap<Value, unsigned> order;
  for (auto [index, value] : llvm::enumerate(preferredOrder)) {
    order[value] = index;
  }
  SmallVector<std::tuple<unsigned, Value, BlockArgument>> rankedCaptures;
  for (auto [capture, argument] : llvm::zip_equal(
           captures, region.getArguments().drop_front(numOriginalArgs))) {
    if (Value value = closureRewriter.getRematerialized(capture)) {
      rewriter.replaceAllUsesWith(argument, value);
    }
    auto required = requiredOrder.find(capture);
    if (!argument.use_empty() || required != requiredOrder.end()) {
      unsigned position =
          required != requiredOrder.end()
              ? required->second
              : requiredCaptures.size() + getCaptureOrder(capture, order);
      rankedCaptures.emplace_back(position, capture, argument);
    }
  }
  llvm::stable_sort(rankedCaptures, [](const auto &lhs, const auto &rhs) {
    return std::get<0>(lhs) < std::get<0>(rhs);
  });

  Block &body = region.front();
  SmallVector<Value> sortedCaptures;
  for (auto [position, capture, originalArg] : rankedCaptures) {
    BlockArgument argument =
        body.addArgument(capture.getType(), capture.getLoc());
    rewriter.replaceAllUsesWith(originalArg, argument);
    sortedCaptures.push_back(capture);
  }
  body.eraseArguments(numOriginalArgs, captures.size());
  return sortedCaptures;
}

static LogicalResult verifyForall(func::FuncOp wrapper,
                                  scf::ForallOp forallOp) {
  if (!wrapper.getResultTypes().empty()) {
    return wrapper.emitError(
        "expected a void destination-passing dispatch wrapper");
  }
  if (!wrapper.getBody().hasOneBlock()) {
    return wrapper.emitError("expected a single-block dispatch wrapper");
  }
  if (forallOp->getParentOp() != wrapper) {
    return forallOp.emitError(
        "expected the mapped forall directly in the dispatch wrapper");
  }
  if (forallOp.getRank() != 1) {
    return forallOp.emitError("expected a rank-one flattened grid");
  }
  if (!forallOp.getOutputs().empty() || !forallOp.getResults().empty() ||
      forallOp.getTerminator().getYieldingOps().begin() !=
          forallOp.getTerminator().getYieldingOps().end()) {
    return forallOp.emitError(
        "expected destination passing through memref arguments, not "
        "scf.forall shared outputs");
  }

  ArrayAttr mapping = forallOp.getMappingAttr();
  auto blockMapping = mapping && mapping.size() == 1
                          ? dyn_cast<gpu::GPUBlockMappingAttr>(mapping[0])
                          : gpu::GPUBlockMappingAttr();
  if (!blockMapping || blockMapping.getBlock() != gpu::MappingId::DimX) {
    return forallOp.emitError(
        "expected mapping = [#gpu.block<x>] on the flattened grid");
  }

  if (!forallOp.getDynamicLowerBound().empty() ||
      forallOp.getStaticLowerBound().front() != 0 ||
      !forallOp.getDynamicStep().empty() ||
      forallOp.getStaticStep().front() != 1) {
    return forallOp.emitError(
        "expected a normalized forall with lower bound 0 and step 1");
  }
  return success();
}

/// Materialize launch coordinates independently of region closure and outlining.
static void materializeLaunchCoordinates(RewriterBase &rewriter,
                                         scf::ForallOp forallOp,
                                         SmallVectorImpl<Value> &captures,
                                         ValueRange requiredCaptures) {
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointToStart(forallOp.getBody());
  unsigned numOriginalArgs =
      forallOp.getBody()->getNumArguments() - captures.size();
  for (auto [iv, upperBound, mapping] : llvm::zip_equal(
           forallOp.getInductionVars(), forallOp.getMixedUpperBound(),
           forallOp.getMappingAttr())) {
    auto dimension = static_cast<gpu::Dimension>(
        cast<gpu::GPUBlockMappingAttr>(mapping).getMappingId());
    Value blockId =
        gpu::BlockIdOp::create(rewriter, forallOp.getLoc(), dimension);
    rewriter.replaceAllUsesWith(iv, blockId);
    if (Value dynamicUpperBound = upperBound.dyn_cast<Value>()) {
      Value gridDim =
          gpu::GridDimOp::create(rewriter, forallOp.getLoc(), dimension);
      auto it = llvm::find(captures, dynamicUpperBound);
      if (it != captures.end()) {
        unsigned index = numOriginalArgs + std::distance(captures.begin(), it);
        rewriter.replaceAllUsesWith(forallOp.getBody()->getArgument(index),
                                    gridDim);
        if (!llvm::is_contained(requiredCaptures, dynamicUpperBound)) {
          forallOp.getBody()->eraseArgument(index);
          captures.erase(it);
        }
      }
    }
  }
}

/// Enforce the device ABI independently of region closure and capture ordering.
/// Captured function arguments reach the kernel unchanged, so their memref
/// offsets must be statically zero.
static LogicalResult verifyZeroOffsets(func::FuncOp kernel) {
  for (Type type : kernel.getArgumentTypes()) {
    auto memref = dyn_cast<MemRefType>(type);
    SmallVector<int64_t> strides;
    int64_t offset;
    if (memref && succeeded(memref.getStridesAndOffset(strides, offset)) &&
        offset != 0) {
      return kernel.emitError(
          "kernel memref arguments must have a statically zero offset");
    }
  }
  return success();
}

/// Outline `forallOp` from `wrapper` into the kernel `kernelName`, which must be
/// unused in `deviceSymbolTable`, and launch it from the wrapper.
static LogicalResult outlineForall(func::FuncOp wrapper, scf::ForallOp forallOp,
                                   StringRef kernelName,
                                   gpu::GPUModuleOp gpuModule,
                                   SymbolTable &deviceSymbolTable,
                                   bool captureAllFunctionArguments) {
  if (failed(verifyForall(wrapper, forallOp))) {
    return failure();
  }

  MLIRContext *context = wrapper.getContext();
  Location loc = forallOp.getLoc();
  // A constant flattened grid launches as (n, 1, 1) on every dispatch.
  DenseI32ArrayAttr staticGrid;
  if (std::optional<int64_t> gridSize =
          getConstantIntValue(forallOp.getMixedUpperBound().front());
      gridSize && *gridSize >= 1 && *gridSize <= INT32_MAX) {
    staticGrid = DenseI32ArrayAttr::get(
        context, {static_cast<int32_t>(*gridSize), 1, 1});
  }

  IRRewriter rewriter(context);
  ValueRange requiredCaptures = captureAllFunctionArguments
                                    ? ValueRange(wrapper.getArguments())
                                    : ValueRange{};
  SmallVector<Value> captures = closeRegion(
      rewriter, forallOp.getRegion(), wrapper.getArguments(), requiredCaptures,
      [&](Operation *op) {
        // Launch bounds are supplied by GPU intrinsics, including when used
        // transitively by a rematerialized arithmetic chain.
        if (llvm::any_of(op->getResults(), [&](Value value) {
              return llvm::is_contained(forallOp.getDynamicUpperBound(), value);
            })) {
          return false;
        }
        // Rematerialize constants and pure, regionless setup inside the kernel,
        // including `extract_strided_metadata` on boundary buffers from
        // `tir-form-grid`, while host-side views stay on the host by default;
        // when `captureAllFunctionArguments` is enabled, all pure view setup
        // runs inside the kernel.
        return op->hasTrait<OpTrait::ConstantLike>() ||
               (isPure(op) && op->getNumRegions() == 0 &&
                (captureAllFunctionArguments ||
                 isa<memref::ExtractStridedMetadataOp>(op) ||
                 llvm::none_of(op->getResultTypes(), [](Type type) {
                   return isa<ShapedType>(type);
                 })));
      });
  materializeLaunchCoordinates(rewriter, forallOp, captures, requiredCaptures);
  if (captureAllFunctionArguments &&
      captures.size() != requiredCaptures.size()) {
    return forallOp.emitError(
        "capturing all function arguments requires captures to derive "
        "from function arguments through pure, regionless setup");
  }
  forallOp.getBody()->eraseArguments(0, forallOp.getRank());
  FailureOr<func::FuncOp> outlined = mlir::outlineSingleBlockRegion(
      rewriter, loc, forallOp.getRegion(), kernelName);
  if (failed(outlined)) {
    return forallOp.emitError("failed to outline the closed kernel body");
  }
  func::FuncOp kernel = *outlined;
  kernel->remove();
  deviceSymbolTable.insert(kernel);
  kernel->setAttr(gpu::GPUDialect::getKernelFuncAttrName(),
                  UnitAttr::get(context));
  if (captureAllFunctionArguments && failed(verifyZeroOffsets(kernel))) {
    return failure();
  }
  for (auto [index, capture] : llvm::enumerate(captures)) {
    auto argument = dyn_cast<BlockArgument>(capture);
    auto memref = dyn_cast<MemRefType>(capture.getType());
    if (!argument || !memref || argument.getOwner()->getParentOp() != wrapper) {
      continue;
    }
    SmallVector<int64_t> strides;
    int64_t offset = 0;
    bool hasDynamicStrides =
        !memref.getLayout().isIdentity() &&
        succeeded(memref.getStridesAndOffset(strides, offset)) &&
        llvm::any_of(strides, ShapedType::isDynamic);
    if (!hasDynamicStrides) {
      continue;
    }
    auto layout = wrapper.getArgAttrOfType<MemLayoutAttr>(
        argument.getArgNumber(), TensorIRDialect::getMemLayoutAttrName());
    if (!layout && wrapper.isPublic()) {
      layout = MemLayoutAttr::get(context, {}, /*alignment=*/1);
    }
    if (layout) {
      kernel.setArgAttr(index, TensorIRDialect::getMemLayoutAttrName(), layout);
    }
  }
  auto metadata = KernelMetadataAttr::getChecked(
      [&] { return kernel.emitError(); }, context, kernelName,
      kernel.getFunctionType(), false, staticGrid);
  if (!metadata) {
    return failure();
  }
  kernel->setAttr(TensorIRDialect::getKernelMetadataAttrName(), metadata);

  OpBuilder wrapperBuilder(forallOp);
  Value gridSize;
  if (!forallOp.getDynamicUpperBound().empty()) {
    gridSize = forallOp.getDynamicUpperBound().front();
  } else {
    gridSize = arith::ConstantIndexOp::create(
        wrapperBuilder, loc, forallOp.getStaticUpperBound().front());
  }
  Value one = arith::ConstantIndexOp::create(wrapperBuilder, loc, 1);
  gpu::KernelDim3 grid{gridSize, one, one};
  // CudaTile selects its worker-warp configuration later through entry-point
  // optimization hints. The unity thread dimensions only make this staging
  // launch structurally complete.
  gpu::KernelDim3 block{one, one, one};
  SymbolRefAttr callee = SymbolRefAttr::get(
      context, gpuModule.getSymName(),
      {FlatSymbolRefAttr::get(context, kernel.getSymName())});
  gpu::LaunchFuncOp::create(wrapperBuilder, loc, callee, grid, block,
                            /*dynamicSharedMemorySize=*/Value{}, captures);
  forallOp.erase();

  return success();
}

namespace {
struct OutlineKernelPass
    : public nv_tensor_ir::impl::OutlineKernelPassBase<OutlineKernelPass> {
  using Base::Base;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    SymbolTable hostSymbolTable(module);
    SmallVector<std::pair<func::FuncOp, SmallVector<scf::ForallOp>>> candidates;

    for (func::FuncOp func : module.getOps<func::FuncOp>()) {
      if (func.isExternal() ||
          func->hasAttr(gpu::GPUDialect::getKernelFuncAttrName())) {
        continue;
      }

      SmallVector<scf::ForallOp> foralls;
      func.walk([&](scf::ForallOp forallOp) {
        if (forallOp.getMappingAttr()) {
          foralls.push_back(forallOp);
        }
      });
      if (!foralls.empty()) {
        candidates.emplace_back(func, std::move(foralls));
      }
    }

    if (candidates.empty()) {
      return;
    }

    std::string gpuModuleName = "kernels";
    if (hostSymbolTable.lookup(gpuModuleName)) {
      for (unsigned suffix = 0;; ++suffix) {
        std::string candidate = "kernels_" + std::to_string(suffix);
        if (!hostSymbolTable.lookup(candidate)) {
          gpuModuleName = std::move(candidate);
          break;
        }
      }
    }
    OpBuilder moduleBuilder(module.getContext());
    moduleBuilder.setInsertionPointToEnd(module.getBody());
    gpu::GPUModuleOp gpuModule =
        gpu::GPUModuleOp::create(moduleBuilder, module.getLoc(), gpuModuleName);
    SymbolTable deviceSymbolTable(gpuModule);
    module->setAttr(gpu::GPUDialect::getContainerModuleAttrName(),
                    UnitAttr::get(module.getContext()));

    for (auto &[wrapper, foralls] : candidates) {
      // A wrapper already named `<kernel>_dispatch` keeps its name; any other
      // wrapper is renamed to a free `<kernel>_dispatch` symbol.
      std::string baseName = wrapper.getSymName().str();
      if (StringRef(baseName).ends_with(dispatchSuffix)) {
        baseName.resize(baseName.size() - dispatchSuffix.size());
        if (baseName.empty()) {
          wrapper.emitError("cannot derive a kernel symbol from dispatch "
                            "wrapper name '_dispatch'");
          return signalPassFailure();
        }
      } else {
        std::string dispatchName = getDispatchName(hostSymbolTable, baseName);
        if (failed(hostSymbolTable.rename(wrapper, dispatchName))) {
          wrapper.emitError()
              << "failed to rename dispatch wrapper to @" << dispatchName;
          return signalPassFailure();
        }
      }
      for (scf::ForallOp forallOp : foralls) {
        std::string kernelName = baseName;
        for (unsigned suffix = 1; deviceSymbolTable.lookup(kernelName);
             ++suffix) {
          kernelName = baseName + "_" + std::to_string(suffix);
        }
        if (failed(outlineForall(wrapper, forallOp, kernelName, gpuModule,
                                 deviceSymbolTable,
                                 captureAllFunctionArguments))) {
          return signalPassFailure();
        }
      }
    }
  }
};

} // namespace
