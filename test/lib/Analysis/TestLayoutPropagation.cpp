// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Analysis/LayoutPropagation.h"
#include "tensor_ir/Dialect/TensorIR.h"

#include "mlir/Dialect/Arith/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;
using namespace mlir::nv_tensor_ir;
using namespace mlir::nv_tensor_ir::normalization;

/// Propagates layouts through each graph and bufferized program of `module`
/// and calls `callback` with the analysis. Fails if any program fails.
static LogicalResult
forEachProgram(ModuleOp module,
               function_ref<LogicalResult(FunctionOpInterface,
                                          const LayoutNormalization &)>
                   callback) {
  LogicalResult status = success();
  module.walk([&](FunctionOpInterface function) {
    if (!isa<GraphOp>(function) &&
        !function->hasAttr(TensorIRDialect::getBufferizedProgramAttrName())) {
      return;
    }
    FailureOr<ProgramBoundary> boundary = ProgramBoundary::get(function);
    if (failed(boundary)) {
      status = failure();
      return;
    }
    ShapeOracle relations(function);
    auto analysis = LayoutNormalization::propagate(*boundary, relations);
    if (failed(analysis) || failed(callback(function, **analysis))) {
      status = failure();
    }
  });
  return status;
}

namespace {
struct TestLayoutPropagationPass
    : public PassWrapper<TestLayoutPropagationPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TestLayoutPropagationPass);
  StringRef getArgument() const final { return "test-layout-propagation"; }
  StringRef getDescription() const final {
    return "Print forward layout sources";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    arith::registerValueBoundsOpInterfaceExternalModels(registry);
  }
  void runOnOperation() override {
    llvm::raw_ostream &os = llvm::outs();
    auto print = [&](FunctionOpInterface function,
                     const LayoutNormalization &analysis) {
      os << "layout propagation for @" << function.getName() << "\n";
      analysis.getBoundary().body->walk([&](Operation *op) {
        if (op->getNumResults() == 0) {
          return;
        }
        if (LayoutSourceRef source =
                analysis.getValueSource(op->getResult(0))) {
          os << "  " << op->getName() << ": ";
          source->print(os);
          os << "\n";
        }
      });
      return success();
    };
    if (failed(forEachProgram(getOperation(), print))) {
      signalPassFailure();
    }
  }
};

struct TestLayoutNormalizationPass
    : public PassWrapper<TestLayoutNormalizationPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TestLayoutNormalizationPass);
  TestLayoutNormalizationPass() = default;
  TestLayoutNormalizationPass(const TestLayoutNormalizationPass &other)
      : PassWrapper(other) {}
  StringRef getArgument() const final { return "test-layout-normalization"; }
  StringRef getDescription() const final {
    return "Print normalized layout sources";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    arith::registerValueBoundsOpInterfaceExternalModels(registry);
  }
  Option<bool> symbolic{*this, "symbolic",
                        llvm::cl::desc("Print symbolic extents"),
                        llvm::cl::init(false)};
  void runOnOperation() override {
    llvm::raw_ostream &os = llvm::outs();
    auto print = [&](FunctionOpInterface function,
                     const LayoutNormalization &analysis) -> LogicalResult {
      const ProgramBoundary &boundary = analysis.getBoundary();
      FailureOr<SmallVector<NormalizedResults>> pieces = analysis.normalize(
          llvm::to_vector(llvm::seq<unsigned>(0, boundary.outputs.size())));
      if (failed(pieces)) {
        return failure();
      }
      os << "layout normalization for @" << function.getName() << "\n";
      for (auto [pieceIndex, normalized] : llvm::enumerate(*pieces)) {
        // The root joins the distinct layouts of the results that are not
        // streamed out of a scan_slice.
        SmallVector<LayoutSourceRef> distinct;
        for (LayoutSourceRef source : normalized.sources) {
          if (source && !llvm::is_contained(distinct, source)) {
            distinct.push_back(source);
          }
        }
        LayoutSourceRef root = LayoutSource::getComposite(distinct);
        if (!root) {
          return function.emitError(
              "every result is streamed out of a scan_slice");
        }
        if (pieces->size() > 1) {
          os << "piece " << pieceIndex << "\n";
        }
        os << "iteration_space = (";
        llvm::interleaveComma(root->getShape(), os);
        os << ")\nroot = ";
        root->print(os, symbolic);
        os << "\n";
        for (auto [index, source, view] :
             llvm::enumerate(normalized.sources, normalized.views)) {
          if (!source) {
            continue;
          }
          os << "result " << index << " layout = ";
          source->print(os, symbolic);
          os << "\nresult " << index << " view = ";
          view->print(os, symbolic);
          os << "\n";
        }
      }
      return success();
    };
    if (failed(forEachProgram(getOperation(), print))) {
      signalPassFailure();
    }
  }
};
} // namespace

namespace mlir::test {
void registerTestLayoutPropagationPasses() {
  PassRegistration<TestLayoutPropagationPass>();
  PassRegistration<TestLayoutNormalizationPass>();
}
} // namespace mlir::test
