// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Analysis/ShapeOracle.h"
#include "tensor_ir/Dialect/TensorIR.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

#include "llvm/Support/raw_ostream.h"

#include "Internal.h"

using namespace mlir;
using namespace mlir::nv_tensor_ir;
using namespace mlir::nv_tensor_ir::iteration_space;

namespace {

/// Runs the iteration space analysis of every graph up to the given phase and
/// prints its state, or prints the result of the whole analysis.
struct TestIterationSpacePass
    : public PassWrapper<TestIterationSpacePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TestIterationSpacePass);

  TestIterationSpacePass() = default;
  TestIterationSpacePass(const TestIterationSpacePass &other)
      : PassWrapper(other) {}

  StringRef getArgument() const final { return "test-iteration-space"; }
  StringRef getDescription() const final {
    return "Print the iteration space analysis of TensorIR graphs after a "
           "phase, or its result";
  }

  Option<std::string> phaseName{
      *this, "phase", llvm::cl::desc("The last phase to run, or \"result\""),
      llvm::cl::init("boundary")};

  void runOnOperation() override {
    if (phaseName == "result") {
      bool analysisFailed = false;
      getOperation().walk([&](GraphOp graph) {
        if (graph.isExternal()) {
          return;
        }
        ShapeOracle oracle(graph);
        FailureOr<iteration_space::IterationSpaceAnalysis> analysis =
            iteration_space::IterationSpaceAnalysis::run(graph, oracle);
        if (failed(analysis)) {
          analysisFailed = true;
          return;
        }
        analysis->print(llvm::outs());
      });
      if (analysisFailed) {
        signalPassFailure();
      }
      return;
    }
    std::optional<Phase> phase = parsePhase(phaseName);
    if (!phase) {
      getOperation().emitError("unknown phase '") << phaseName << "'";
      return signalPassFailure();
    }
    bool analysisFailed = false;
    getOperation().walk([&](GraphOp graph) {
      if (graph.isExternal()) {
        return;
      }
      ShapeOracle oracle(graph);
      AnalysisState state(iteration_space::Boundary::get(graph), oracle);
      if (failed(runPhases(state, *phase))) {
        analysisFailed = true;
        return;
      }
      printPhase(state, *phase, llvm::outs());
    });
    if (analysisFailed) {
      signalPassFailure();
    }
  }
};

} // namespace

namespace mlir::test {
void registerTestIterationSpacePass() {
  PassRegistration<TestIterationSpacePass>();
}
} // namespace mlir::test
