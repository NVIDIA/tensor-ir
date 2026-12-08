// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Analysis/ComputeBoundary.h"
#include "tensor_ir/Analysis/Tiling/Evaluate.h"
#include "tensor_ir/Dialect/TensorIR.h"
#include "tensor_ir/Utils/ComputeCapability.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;
using namespace mlir::nv_tensor_ir;
using namespace mlir::nv_tensor_ir::tiling_analysis;

namespace {

/// Test pass that drives TilingEvaluator so its behavior can be exercised with
/// FileCheck instead of C++ unit tests. Runs TilingEvaluator::create() plus
/// evaluate() with the tile-shape/reduction-tile-size pass options and stashes
/// the string form of the result (or the evaluation failure) as an
/// "tiling-evaluation" attribute on the program. The program must contain one
/// normalized computation.
struct TestTilingEvaluatorPass
    : public PassWrapper<TestTilingEvaluatorPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TestTilingEvaluatorPass);

  using Base =
      PassWrapper<TestTilingEvaluatorPass, OperationPass<func::FuncOp>>;

  TestTilingEvaluatorPass() : Base() {}
  TestTilingEvaluatorPass(const TestTilingEvaluatorPass &other) : Base(other) {
    tileShape = other.tileShape;
    reductionTileSize = other.reductionTileSize;
    computeCapability = other.computeCapability;
  }

  StringRef getArgument() const final { return "test-tiling-evaluator"; }
  StringRef getDescription() const final {
    return "Run TilingEvaluator and attach an \"tiling-evaluation\" string "
           "attribute with the result, for FileCheck-based testing";
  }

  void runOnOperation() override {
    func::FuncOp function = getOperation();
    SmallVector<ComputeOp> computes(
        function.getBody().front().getOps<ComputeOp>());
    if (computes.size() != 1) {
      function.emitError("expected one normalized computation");
      return signalPassFailure();
    }

    auto cc = symbolizeComputeCapability(computeCapability);
    if (!cc) {
      function.emitError("invalid compute capability: ")
          << computeCapability.getValue();
      return signalPassFailure();
    }

    FailureOr<TilingEvaluator> evaluator =
        TilingEvaluator::create(computes.front(), getArchInfo(*cc, smCount));
    if (failed(evaluator)) {
      // TilingEvaluator::create() already emits a diagnostic on failure.
      return signalPassFailure();
    }

    FailureOr<TilingConfig> config = TilingConfig::get(
        SmallVector<int32_t>(tileShape.begin(), tileShape.end()),
        reductionTileSize);
    if (failed(config)) {
      function.emitError("invalid tile shape");
      return signalPassFailure();
    }

    FailureOr<TilingEvaluation> eval = evaluator->evaluate(*config);
    if (failed(eval)) {
      function.emitError("tiling evaluation failed");
      return signalPassFailure();
    }

    std::string evalStr;
    llvm::raw_string_ostream(evalStr) << *eval;
    function->setAttr("tiling-evaluation",
                      StringAttr::get(function.getContext(), evalStr));
  }

private:
  Pass::ListOption<int32_t> tileShape{*this, "tile-shape",
                                      llvm::cl::desc("Tile shape to evaluate")};
  Pass::Option<int32_t> reductionTileSize{
      *this, "reduction-tile-size",
      llvm::cl::desc("Reduction tile size to evaluate"), llvm::cl::init(1)};
  Pass::Option<int32_t> computeCapability{
      *this, "compute-capability",
      llvm::cl::desc(
          "Target GPU compute capability as an integer (e.g., 90/100/120)"),
      llvm::cl::init(100)};
  Pass::Option<int32_t> smCount{
      *this, "sm-count",
      llvm::cl::desc("Number of Streaming Multiprocessors (SMs)"),
      llvm::cl::init(148)};
};

class CoordinateProjection : public tiling_analysis::ProgramIterator {
public:
  CoordinateProjection(ComputeOp compute, unsigned rank)
      : ProgramIterator(compute, llvm::to_vector(llvm::seq<int64_t>(0, rank))),
        rank(rank) {}

  LogicalResult processTensor(TypedValue<MemRefType> buffer) override;
  SmallVector<int64_t> getReductionDimensions(Operation *op) override;

private:
  unsigned rank;
};

struct TestComputeIteratorPass
    : public PassWrapper<TestComputeIteratorPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TestComputeIteratorPass)

  StringRef getArgument() const override { return "test-compute-iterator"; }
  StringRef getDescription() const override {
    return "Print buffer coordinates projected from normalized SSA domains";
  }
  void runOnOperation() override;
};
} // namespace

LogicalResult
CoordinateProjection::processTensor(TypedValue<MemRefType> buffer) {
  if (!buffer) {
    return success();
  }
  SmallVector<int64_t> projected;
  for (auto [extent, coordinate] :
       llvm::zip_equal(buffer.getType().getShape(), dimensions)) {
    if (extent != 1) {
      projected.push_back(coordinate);
    }
  }
  llvm::outs() << "  tensor " << getBufferBase(buffer).getArgNumber() << ": [";
  llvm::interleaveComma(projected, llvm::outs());
  llvm::outs() << "]\n";
  return success();
}

SmallVector<int64_t>
CoordinateProjection::getReductionDimensions(Operation *op) {
  SmallVector<int64_t> coordinates;
  for (unsigned axis = 0; axis < tiling_analysis::getReductionShape(op).size();
       ++axis) {
    coordinates.push_back(rank + axis);
  }
  return coordinates;
}

void TestComputeIteratorPass::runOnOperation() {
  for (func::FuncOp function : getOperation().getOps<func::FuncOp>()) {
    for (ComputeOp compute : function.getBody().front().getOps<ComputeOp>()) {
      llvm::outs() << "input coordinates for @" << function.getSymName()
                   << '\n';
      CoordinateProjection projection(compute,
                                      compute.getIterationShape().size());
      for (Value result :
           compute.getBody().front().getTerminator()->getOperands()) {
        if (failed(projection.dispatch(result))) {
          return signalPassFailure();
        }
      }
    }
  }
}

namespace mlir::test {
void registerTestTilingEvaluatorPass() {
  PassRegistration<TestTilingEvaluatorPass>();
  PassRegistration<TestComputeIteratorPass>();
}
} // namespace mlir::test
