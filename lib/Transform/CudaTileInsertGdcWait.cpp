// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/// Makes a CUDA Tile kernel safe to launch with programmatic dependent launch
/// (PDL) without any user annotation. A single `gdc_wait_tko` is inserted
/// before the first global-memory access of the entry, and its token is
/// threaded into (or joined with the existing token of) every global-memory
/// operation the wait dominates. No `gdc_launch_dependents_tko` is emitted:
/// dependents are triggered implicitly when the grid exits.
///
/// Entries that already contain an explicit `gdc_wait_tko`, or that perform no
/// global-memory access, are left unchanged. An explicit
/// `gdc_launch_dependents_tko` does not count: it releases dependent grids but
/// does not order this kernel's own memory accesses after the preceding grid.

#include "tensor_ir/Options/BytecodeVersionOptions.h"
#include "tensor_ir/Transform/Passes.h"

#include "mlir/IR/Dominance.h"
#include "mlir/Pass/Pass.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"

#include "cuda_tile/Dialect/CudaTile/IR/Ops.h"

namespace mlir::nv_tensor_ir {

#define GEN_PASS_DEF_CUDATILEINSERTGDCWAITPASS
#include "tensor_ir/Transform/Passes.h.inc"

namespace {

bool isGlobalMemoryAccess(Operation *op) {
  return isa<cuda_tile::AtomicCASTkoOp, cuda_tile::AtomicRMWTkoOp,
             cuda_tile::AtomicRedViewTkoOp, cuda_tile::LoadPtrTkoOp,
             cuda_tile::LoadViewTkoOp,
             cuda_tile::StorePtrTkoOp, cuda_tile::StoreViewTkoOp>(op);
}

Operation *findFirstGlobalMemoryAccess(Operation *op) {
  Operation *first = nullptr;
  op->walk<WalkOrder::PreOrder>([&](Operation *nested) {
    if (!isGlobalMemoryAccess(nested)) {
      return WalkResult::advance();
    }
    first = nested;
    return WalkResult::interrupt();
  });
  return first;
}

/// Make `op` depend on `waitToken`, joining it with the token `op` already
/// consumes, if any.
template <typename OpTy>
LogicalResult setOrJoinToken(OpBuilder &builder, OpTy op, Value waitToken) {
  if (Value existingToken = op.getToken()) {
    builder.setInsertionPoint(op);
    SmallVector<Value, 2> tokens{waitToken, existingToken};
    auto join = cuda_tile::JoinTokensOp::create(
        builder, op.getLoc(), cuda_tile::TokenType::get(op->getContext()),
        tokens);
    waitToken = join.getResult();
  }
  op.getTokenMutable().assign(waitToken);
  return success();
}

LogicalResult threadWaitTokenToGlobalMemoryAccess(OpBuilder &builder,
                                                  Operation *op,
                                                  Value waitToken) {
  return TypeSwitch<Operation *, LogicalResult>(op)
      .Case<cuda_tile::AtomicCASTkoOp, cuda_tile::AtomicRMWTkoOp,
            cuda_tile::AtomicRedViewTkoOp, cuda_tile::LoadPtrTkoOp,
            cuda_tile::LoadViewTkoOp,
            cuda_tile::StorePtrTkoOp, cuda_tile::StoreViewTkoOp>(
          [&](auto memoryOp) {
            return setOrJoinToken(builder, memoryOp, waitToken);
          })
      .Default([](Operation *unknownOp) {
        return unknownOp->emitOpError()
               << "is classified as a global memory access but automatic PDL "
                  "insertion does not know how to attach a wait token";
      });
}

} // namespace

/// Insert a single wait before the first global-memory access of `entryOp`
/// unless the entry already waits or performs no global-memory access. Reject
/// unsupported bytecode targets before inserting or preserving a wait.
static LogicalResult insertGdcWait(cuda_tile::EntryOp entryOp,
                                   cuda_tile::BytecodeVersion version) {
  cuda_tile::GdcWaitTkoOp explicitWait;
  bool hasGlobalMemoryAccess = false;
  entryOp.walk([&](Operation *op) {
    if (auto waitOp = dyn_cast<cuda_tile::GdcWaitTkoOp>(op)) {
      explicitWait = waitOp;
      return WalkResult::interrupt();
    }
    hasGlobalMemoryAccess |= isGlobalMemoryAccess(op);
    return WalkResult::advance();
  });
  if (!explicitWait && !hasGlobalMemoryAccess) {
    return success();
  }

  auto minimumVersion = cuda_tile::BytecodeVersion::fromVersion(13, 4);
  assert(minimumVersion && "CUDA Tile bytecode 13.4 must be supported");
  if (version < *minimumVersion) {
    Operation *diagnosticOp =
        explicitWait ? explicitWait.getOperation() : entryOp.getOperation();
    return diagnosticOp->emitError() << "gdc_wait_tko requires CUDA Tile "
                                        "bytecode 13.4 or newer; target is "
                                     << version.toString();
  }
  if (explicitWait) {
    return success();
  }

  Block &entryBlock = entryOp.getBody().front();
  Operation *waitInsertionPoint = entryBlock.getTerminator();
  for (Operation &op : entryBlock) {
    if (findFirstGlobalMemoryAccess(&op)) {
      waitInsertionPoint = &op;
      break;
    }
  }

  OpBuilder builder(entryOp.getContext());
  builder.setInsertionPoint(waitInsertionPoint);
  auto waitOp = cuda_tile::GdcWaitTkoOp::create(
      builder, waitInsertionPoint->getLoc(),
      cuda_tile::TokenType::get(builder.getContext()),
      /*token=*/Value());

  DominanceInfo dominanceInfo(entryOp);
  SmallVector<Operation *> memoryOps;
  entryOp.walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (op != waitOp && isGlobalMemoryAccess(op) &&
        dominanceInfo.dominates(waitOp.getOperation(), op)) {
      memoryOps.push_back(op);
    }
  });

  if (memoryOps.empty()) {
    waitOp.emitOpError()
        << "dominates no global memory access despite one being present";
    return failure();
  }

  for (Operation *memoryOp : memoryOps) {
    Operation *isolatedAncestor =
        memoryOp->getParentWithTrait<OpTrait::IsIsolatedFromAbove>();
    if (isolatedAncestor && isolatedAncestor != entryOp.getOperation()) {
      memoryOp->emitOpError()
          << "is nested under isolated op '" << isolatedAncestor->getName()
          << "' and cannot depend on the automatic PDL wait";
      return failure();
    }
    if (failed(threadWaitTokenToGlobalMemoryAccess(builder, memoryOp,
                                                   waitOp.getResultToken()))) {
      return failure();
    }
  }
  return success();
}

namespace {
struct CudaTileInsertGdcWaitPass
    : public impl::CudaTileInsertGdcWaitPassBase<CudaTileInsertGdcWaitPass> {
  using Base::Base;

  void runOnOperation() override {
    cuda_tile::EntryOp entryOp = getOperation();
    auto version = backend::cuda_tile::resolveBytecodeVersion(bytecodeVersion);
    if (!version.ok()) {
      entryOp.emitError() << version.status().message();
      return signalPassFailure();
    }
    if (failed(insertGdcWait(entryOp, *version))) {
      return signalPassFailure();
    }
  }
};

} // namespace
} // namespace mlir::nv_tensor_ir
