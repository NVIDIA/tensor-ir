// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Compiler/CudaTile/Pipelines.h"
#include "tensor_ir/Options/Options.h"
#include "tensor_ir/Options/OptionsDetail.h"
#include "tensor_ir/Registration/Registration.h"
#include "tensor_ir/Support/TIROverrideOptions.h"

#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassOptions.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/ErrorHandling.h"

#ifdef TENSOR_IR_INCLUDE_TESTS
#include "../test/lib/Registration/RegisterPasses.h"
#endif
using namespace llvm;
using namespace mlir;

#include "tensor_ir/Options/PipelineOptions.h.inc"

template <typename Options>
static void registerCheckedPipeline(
    StringRef name, StringRef description,
    nv_tensor_ir::Status (*builder)(OpPassManager &,
                                    const nv_tensor_ir::CompilerInvocation &)) {
  registerPassPipeline(
      name, description,
      [builder](OpPassManager &pm, StringRef text,
                llvm::function_ref<LogicalResult(const Twine &)> errorHandler) {
        Options options;
        if (failed(options.parseFromString(text))) {
          return failure();
        }
        auto invocation = options.getCompilerInvocation();
        if (!invocation.ok()) {
          return errorHandler(invocation.status().message());
        }
        auto status = builder(pm, *invocation);
        if (!status.ok()) {
          return errorHandler(status.message());
        }
        return success();
      },
      [](llvm::function_ref<void(const mlir::detail::PassOptions &)> handler) {
        handler(Options());
      });
}

namespace mlir::nv_tensor_ir::test {
void registerTestLoweringPipelines() {
  // Combine layout analysis, tile selection, SSA grid formation, and
  // outlined-kernel lowering.
  registerCheckedPipeline<LayoutPropagationPipelineOptions>(
      "layout-propagation-pipeline",
      "Pipeline to convert TensorIR to CudaTile using layout propagation",
      [](OpPassManager &pm, const CompilerInvocation &options) {
        buildTensorToCudaTileConversionPipeline(pm, options);
        return Status::Ok();
      });
}
} // namespace mlir::nv_tensor_ir::test

int main(int argc, char **argv) {
  DialectRegistry registry;
  mlir::nv_tensor_ir::registerDialects(registry);
  mlir::nv_tensor_ir::registerPasses();
  nv_tensor_ir::test::registerTestLoweringPipelines();
#ifdef TENSOR_IR_INCLUDE_TESTS
  mlir::nv_tensor_ir::test::registerAllPasses();
#endif

  const std::string helpHeader =
      mlir::registerCLIOptions("Tensor IR optimizer test driver\n", registry);
  mlir::nv_tensor_ir::TIRCommandLineOverride overriddenArgv(argc, argv);
  auto [inputFilename, outputFilename] = mlir::parseCLIOptions(
      overriddenArgv.argc(), overriddenArgv.argv(), helpHeader);
  return mlir::asMainReturnCode(
      mlir::MlirOptMain(overriddenArgv.argc(), overriddenArgv.argv(),
                        inputFilename, outputFilename, registry));
}
