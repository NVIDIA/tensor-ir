// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Compiler/Compiler.h"

#include "tensor_ir/Compiler/CudaTile/CudaTileCompiler.h"
#include "tensor_ir/Registration/Registration.h"

#include "mlir/IR/AsmState.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/Parser/Parser.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/raw_ostream.h"

#include <memory>

namespace mlir::nv_tensor_ir {

namespace {

void normalizeGraphName(mlir::Operation *operation) {
  if (operation->getName().getStringRef() != "nv_tensor_ir.graph") {
    return;
  }
  operation->setAttr("sym_name",
                     mlir::StringAttr::get(operation->getContext(), "graph"));
}

} // namespace

std::string calculateCacheKey(mlir::ModuleOp module,
                              const CompilerInvocation &options) {
  mlir::OwningOpRef<mlir::ModuleOp> normalizedModule = module.clone();
  normalizedModule->walk(normalizeGraphName);

  mlir::OpPrintingFlags flags;
  // Generic form assigns numeric names to block arguments and SSA results,
  // making input and output names irrelevant to the cache key.
  flags.printGenericOpForm();

  std::string key = "module-";
  llvm::raw_string_ostream stream(key);
  normalizedModule->print(stream, flags);
  CompilerInvocation cacheOptions = options;
  cacheOptions.debug = {};
  cacheOptions.optimizationRemarks = {};
  stream << '_' << cacheOptions.toString();
  stream.flush();
  return key;
}

StatusOr<std::unique_ptr<::tensor_ir::rt::TensorIRArtifact>>
ICompiler::compile(llvm::StringRef source, const CompilerInvocation &options) {
  // Create a single-threaded MLIR context for this one-shot compilation.
  mlir::DialectRegistry registry;
  mlir::nv_tensor_ir::registerDialects(registry);
  mlir::MLIRContext mlirContext(registry,
                                mlir::MLIRContext::Threading::DISABLED);
  mlirContext.loadAllAvailableDialects();

  // Parse the source string to a ModuleOp
  mlir::ParserConfig parserConfig(&mlirContext);
  auto module = mlir::parseSourceString<mlir::ModuleOp>(source, parserConfig);
  if (!module) {
    return Status::CompilationError("Failed to parse MLIR source string");
  }

  // Delegate to the ModuleOp compile method
  return compile(*module, options);
}

std::unique_ptr<ICompiler> ICompiler::create(CompilerBackend backend) {
  if (backend == CompilerBackend::CudaTile) {
    return std::make_unique<backend::cuda_tile::CudaTileCompiler>();
  }

  if (backend == CompilerBackend::Auto) {
    return std::make_unique<backend::cuda_tile::CudaTileCompiler>();
  }

  return nullptr;
}

} // namespace mlir::nv_tensor_ir
