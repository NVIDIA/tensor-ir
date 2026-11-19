// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Artifact/TensorIRArtifactCodec.h"
#include "tensor_ir/Compiler/Compiler.h"
#include "tensor_ir/Dialect/TensorIR.h"
#include "tensor_ir/Reference/ReferenceGraph.h"
#include "tensor_ir/Reference/TensorMemory.h"
#include "tensor_ir/Registration/Registration.h"
#include "tensor_ir/Runtime/RuntimeExecutable.h"
#include "tensor_ir/Support/CudaApi.h"
#include "tensor_ir/Support/Status.h"
#include "tensor_ir/Support/TIROverrideOptions.h"

#include "mlir/IR/AsmState.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/FileUtilities.h"
#include "mlir/Support/ToolUtilities.h"

#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/ThreadPool.h"
#include "llvm/Support/ToolOutputFile.h"
#include "llvm/Support/raw_ostream.h"

#include <chrono>
#include <cstddef>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

using namespace mlir;
using namespace mlir::nv_tensor_ir;
using mlir::nv_tensor_ir::reference::DeviceRun;
using mlir::nv_tensor_ir::reference::getJSONNumber;
using mlir::nv_tensor_ir::reference::ReferenceGraph;
using mlir::nv_tensor_ir::reference::SimplifiedTensor;
using mlir::nv_tensor_ir::reference::TensorComparison;
using tensor_ir::rt::Any;
using tensor_ir::rt::ArgDesc;
using tensor_ir::rt::Cubin;
using tensor_ir::rt::LaunchStorage;
using tensor_ir::rt::PackedArgs;
using tensor_ir::rt::RuntimeExecutable;
using tensor_ir::rt::Stream;
using tensor_ir::rt::TensorArgDesc;
using tensor_ir::rt::TensorIRArtifact;

namespace {
/// Kind of output the tool writes to -o.
enum class OutputType { Artifact, MLIR };

/// Command-line options of the tool. They are constructed in main so that the
/// tool has no global constructors.
struct CompilerToolOptions {
  llvm::cl::OptionCategory category{"TensorIR Compiler Tool Options"};
  llvm::cl::OptionCategory runCategory{
      "TensorIR Compiler Tool Run Options (require --run)"};

  llvm::cl::opt<std::string> inputFilename{
      llvm::cl::Positional, llvm::cl::desc("<input.mlir>"), llvm::cl::init("-"),
      llvm::cl::cat(category)};

  llvm::cl::opt<OutputType> outputType{
      "output-type", llvm::cl::desc("Kind of output written to -o"),
      llvm::cl::values(
          clEnumValN(OutputType::Artifact, "artifact",
                     "Serialized TensorIR artifact"),
          clEnumValN(OutputType::MLIR, "mlir",
                     "MLIR after the lowering pipeline, before host and "
                     "device code are emitted")),
      llvm::cl::init(OutputType::Artifact), llvm::cl::cat(category)};

  llvm::cl::opt<std::string> outputFilename{
      "o",
      llvm::cl::desc("Write the output selected by --output-type to this file "
                     "('-' for stdout) when the tool succeeds; an artifact is "
                     "written only with -o, and MLIR goes to stdout without "
                     "-o"),
      llvm::cl::value_desc("filename"), llvm::cl::cat(category)};

  llvm::cl::opt<bool> splitInputFile{
      "split-input-file",
      llvm::cl::desc("Split the input at '// -----' markers and process each "
                     "chunk independently; with --output-type=mlir, separate "
                     "the outputs of the chunks with the same marker"),
      llvm::cl::cat(category)};

  llvm::cl::opt<SourceMgrDiagnosticVerifierHandler::Level> verifyDiagnostics{
      "verify-diagnostics",
      llvm::cl::ValueOptional,
      llvm::cl::desc("Check that emitted diagnostics match expected-* lines "
                     "on the corresponding line"),
      llvm::cl::values(
          clEnumValN(SourceMgrDiagnosticVerifierHandler::Level::All, "all",
                     "Check all diagnostics (expected, unexpected, "
                     "near-misses)"),
          // Implicit value: when passed with no arguments, e.g.
          // `--verify-diagnostics` or `--verify-diagnostics=`.
          clEnumValN(SourceMgrDiagnosticVerifierHandler::Level::All, "",
                     "Check all diagnostics (expected, unexpected, "
                     "near-misses)"),
          clEnumValN(SourceMgrDiagnosticVerifierHandler::Level::OnlyExpected,
                     "only-expected", "Check only expected diagnostics")),
      llvm::cl::init(SourceMgrDiagnosticVerifierHandler::Level::None),
      llvm::cl::cat(category)};

  llvm::cl::opt<std::string> reportFilename{
      "report",
      llvm::cl::desc("Write a JSON report of the compilation and of any run, "
                     "verification, or benchmark to this file ('-' for "
                     "stdout)"),
      llvm::cl::value_desc("filename"), llvm::cl::cat(category)};

  llvm::cl::opt<std::string> artifactPath{
      "artifact",
      llvm::cl::desc("Use this serialized TensorIR artifact instead of "
                     "compiling the input; the input still provides the graph "
                     "signature and the reference implementation, and "
                     "compiler options are rejected"),
      llvm::cl::value_desc("path"), llvm::cl::cat(category)};

  llvm::cl::opt<bool> run{
      "run",
      llvm::cl::desc("Launch the kernel once on the current CUDA device; "
                     "without --kernel-target, compile for the family target "
                     "of that device, or its portable target before SM100"),
      llvm::cl::cat(category)};

  llvm::cl::opt<bool> verify{
      "verify",
      llvm::cl::desc("Execute the host reference implementation and fail if "
                     "the device results do not match it"),
      llvm::cl::cat(runCategory)};

  llvm::cl::opt<double> tolerance{
      "tolerance",
      llvm::cl::desc("Relative and absolute floating-point tolerance used by "
                     "--verify (requires --verify)"),
      llvm::cl::init(1e-2), llvm::cl::cat(runCategory)};

  llvm::cl::opt<unsigned> seed{
      "seed",
      llvm::cl::desc("Random seed for generated input data; cannot be used "
                     "with --input-prefix"),
      llvm::cl::init(2024), llvm::cl::cat(runCategory)};

  llvm::cl::opt<std::string> inputPrefix{
      "input-prefix",
      llvm::cl::desc("Read input tensor <i> from the raw file <prefix>.<i> "
                     "instead of generating random data"),
      llvm::cl::value_desc("prefix"), llvm::cl::cat(runCategory)};

  llvm::cl::opt<std::string> outputPrefix{
      "output-prefix",
      llvm::cl::desc("Write device output tensor <i> to the raw file "
                     "<prefix>.<i>"),
      llvm::cl::value_desc("prefix"), llvm::cl::cat(runCategory)};

  llvm::cl::list<int64_t> dynamicDims{
      "dynamic-dims",
      llvm::cl::desc("Runtime extents of dynamic '?' dimensions, indexed by "
                     "dimension position; the last value is reused for "
                     "later positions"),
      llvm::cl::CommaSeparated, llvm::cl::cat(runCategory)};

  llvm::cl::list<int64_t> dynamicStrides{
      "dynamic-strides",
      llvm::cl::desc("Runtime values of dynamic '?' strides, indexed by "
                     "dimension position"),
      llvm::cl::CommaSeparated, llvm::cl::cat(runCategory)};

  llvm::cl::opt<unsigned> benchmarkIterations{
      "benchmark",
      llvm::cl::desc("After the checked launch, time this many launches and "
                     "add the timings to the report"),
      llvm::cl::value_desc("iterations"), llvm::cl::init(0),
      llvm::cl::cat(runCategory)};

  llvm::cl::opt<unsigned> warmupIterations{
      "warmup",
      llvm::cl::desc("Number of untimed launches before --benchmark timing "
                     "(requires --benchmark)"),
      llvm::cl::init(5), llvm::cl::cat(runCategory)};

  llvm::cl::opt<bool> reportTensors{
      "report-tensors",
      llvm::cl::desc("Add every element of the input, reference output, and "
                     "device output tensors to the report"),
      llvm::cl::cat(runCategory)};
};
} // namespace

using OutputResults = std::vector<std::vector<std::byte>>;

/// Fails with "<names> <reason>" when any of `options` is used.
static LogicalResult
rejectUsedOptions(llvm::ArrayRef<std::pair<llvm::StringRef, bool>> options,
                  llvm::StringRef reason) {
  llvm::SmallVector<llvm::StringRef> used;
  for (auto [name, isUsed] : options) {
    if (isUsed) {
      used.push_back(name);
    }
  }
  if (used.empty()) {
    return success();
  }
  llvm::errs() << "error: " << llvm::join(used, ", ") << " " << reason << "\n";
  return failure();
}

/// Validates the tool options that do not depend on the CUDA device.
static LogicalResult validateOptions(const CompilerToolOptions &options,
                                     const CompilerInvocation &invocation) {
  if (!options.run) {
    const llvm::cl::Option *runOptions[] = {
        std::addressof(options.verify),
        std::addressof(options.tolerance),
        std::addressof(options.seed),
        std::addressof(options.inputPrefix),
        std::addressof(options.outputPrefix),
        std::addressof(options.dynamicDims),
        std::addressof(options.dynamicStrides),
        std::addressof(options.benchmarkIterations),
        std::addressof(options.warmupIterations),
        std::addressof(options.reportTensors)};
    for (const llvm::cl::Option *option : runOptions) {
      if (option->getNumOccurrences()) {
        llvm::errs() << "error: --" << option->ArgStr << " requires --run\n";
        return failure();
      }
    }
  }
  if (options.tolerance.getNumOccurrences() && !options.verify) {
    llvm::errs() << "error: --tolerance requires --verify\n";
    return failure();
  }
  if (options.seed.getNumOccurrences() && !options.inputPrefix.empty()) {
    llvm::errs() << "error: --seed cannot be used with --input-prefix\n";
    return failure();
  }
  if (options.benchmarkIterations.getNumOccurrences() &&
      options.benchmarkIterations == 0) {
    llvm::errs() << "error: --benchmark must be greater than 0\n";
    return failure();
  }
  if (options.warmupIterations.getNumOccurrences() &&
      !options.benchmarkIterations.getNumOccurrences()) {
    llvm::errs() << "error: --warmup requires --benchmark\n";
    return failure();
  }
  if (!(options.tolerance >= 0)) {
    llvm::errs() << "error: --tolerance must be non-negative\n";
    return failure();
  }
  if (options.reportTensors && options.reportFilename.empty()) {
    llvm::errs() << "error: --report-tensors requires --report\n";
    return failure();
  }

  const OptimizationRemarkOptions &remarks = invocation.optimizationRemarks;
  if (options.outputType == OutputType::MLIR) {
    // MLIR output stops before host and device code are emitted, so there is
    // no artifact to run or describe and no device code to remark on or dump.
    std::pair<llvm::StringRef, bool> artifactOnlyOptions[] = {
        {"--run", options.run},
        {"--artifact", !options.artifactPath.empty()},
        {"--report", !options.reportFilename.empty()},
        {"--remarks", remarks.remarksFilter != RemarkCategory::None},
        {"--remarks-output-file", !remarks.remarksOutputFile.empty()},
        {"--dump-ir", !invocation.debug.dumpCudaTileIRPath.empty()},
        {"--dump-tileir-bc", !invocation.debug.dumpTileIRBCPath.empty()},
        {"--print-cuda-tile-ir", invocation.debug.printCudaTileIR}};
    if (failed(rejectUsedOptions(artifactOnlyOptions,
                                 "cannot be used with --output-type=mlir"))) {
      return failure();
    }
  } else if (options.splitInputFile) {
    // Each chunk is compiled, and run when requested, on its own, so options
    // that name a single artifact or file for the whole input do not apply.
    std::pair<llvm::StringRef, bool> singleInputOptions[] = {
        {"-o", !options.outputFilename.empty()},
        {"--report", !options.reportFilename.empty()},
        {"--artifact", !options.artifactPath.empty()},
        {"--input-prefix", !options.inputPrefix.empty()},
        {"--output-prefix", !options.outputPrefix.empty()},
        {"--remarks-output-file", !remarks.remarksOutputFile.empty()},
        {"--dump-ir", !invocation.debug.dumpCudaTileIRPath.empty()},
        {"--dump-tileir-bc", !invocation.debug.dumpTileIRBCPath.empty()}};
    if (failed(rejectUsedOptions(
            singleInputOptions, "cannot be used with --split-input-file unless "
                                "--output-type=mlir"))) {
      return failure();
    }
  }

  // A loaded artifact is not compiled, so compiler options would be ignored.
  if (!options.artifactPath.empty()) {
    llvm::ArrayRef<const llvm::cl::OptionCategory *> compilerCategories =
        getCompilerInvocationCLOptionCategories();
    llvm::SmallVector<std::string> compilerOptions;
    for (const llvm::cl::Option *option :
         llvm::make_second_range(llvm::cl::getRegisteredOptions())) {
      if (option->getNumOccurrences() &&
          llvm::any_of(option->Categories,
                       [&](const llvm::cl::OptionCategory *category) {
                         return llvm::is_contained(compilerCategories,
                                                   category);
                       })) {
        compilerOptions.push_back(("--" + option->ArgStr).str());
      }
    }
    if (!compilerOptions.empty()) {
      llvm::sort(compilerOptions);
      llvm::errs() << "error: " << llvm::join(compilerOptions, ", ")
                   << " cannot be used with --artifact\n";
      return failure();
    }
  }

  std::pair<llvm::StringRef, llvm::StringRef> outputPaths[] = {
      {"-o", options.outputFilename},
      {"--report", options.reportFilename},
      {"--remarks-output-file",
       invocation.optimizationRemarks.remarksOutputFile},
      {"--dump-ir", invocation.debug.dumpCudaTileIRPath},
      {"--dump-tileir-bc", invocation.debug.dumpTileIRBCPath}};
  llvm::SmallVector<llvm::StringRef> stdoutWriters;
  for (auto [name, path] : outputPaths) {
    if (path == "-") {
      stdoutWriters.push_back(name);
    }
  }
  if (stdoutWriters.size() > 1) {
    llvm::errs() << "error: " << llvm::join(stdoutWriters, " and ")
                 << " cannot share stdout\n";
    return failure();
  }
  return success();
}

/// Selects the family target of the current CUDA device, or its portable
/// target where family targets do not exist.
static FailureOr<SmTarget> getDeviceKernelTarget() {
  StatusOr<int> device = cuda::runtime::getDevice();
  if (!device.ok()) {
    llvm::errs() << "error: " << device.status().message() << "\n";
    return failure();
  }
  StatusOr<cuda::runtime::DeviceProperties> properties =
      cuda::runtime::getDeviceProperties(*device);
  if (!properties.ok()) {
    llvm::errs() << "error: " << properties.status().message() << "\n";
    return failure();
  }
  int32_t cc = properties->major * 10 + properties->minor;
  FailureOr<SmTarget> target =
      SmTarget::fromCc(cc, ArchPortability::family_portable);
  if (failed(target)) {
    llvm::errs() << "error: unsupported CUDA device compute capability " << cc
                 << "\n";
  }
  return target;
}

/// Rejects an artifact whose arguments are not tensors with the element types
/// of the graph inputs and outputs. The runtime checks shapes and strides, but
/// a mismatched element type would make the kernel access the tool's buffers
/// with the wrong element size.
static Status checkArtifactSignature(const TensorIRArtifact &artifact,
                                     const ReferenceGraph &graph) {
  llvm::SmallVector<std::shared_ptr<SimplifiedTensor>> tensors(
      graph.getInputTensors());
  llvm::append_range(tensors, graph.getOutputTensors());
  auto entrypoint = llvm::find_if(artifact.getEntrypoints(),
                                  [&](const tensor_ir::rt::Entrypoint &entry) {
                                    return entry.name == graph.getGraphName();
                                  });
  if (entrypoint == artifact.getEntrypoints().end()) {
    return Status::InvalidArgument("the artifact has no entrypoint named " +
                                   graph.getGraphName().str());
  }
  const std::vector<ArgDesc> &args = entrypoint->args;
  if (args.size() != tensors.size()) {
    return Status::InvalidArgument(
        "the artifact has " + std::to_string(args.size()) +
        " arguments but the graph has " + std::to_string(tensors.size()) +
        " inputs and outputs");
  }
  for (auto [index, arg, tensor] : llvm::enumerate(args, tensors)) {
    const auto *desc = std::get_if<TensorArgDesc>(&arg);
    if (!desc ||
        desc->elementType != reference::toElementType(tensor->getDataType())) {
      return Status::InvalidArgument(
          "artifact argument " + std::to_string(index) +
          " does not have the element type of graph tensor " +
          tensor->getName());
    }
  }
  return Status::Ok();
}

static Status
loadRawInputs(llvm::StringRef prefix,
              llvm::ArrayRef<std::shared_ptr<SimplifiedTensor>> inputs) {
  for (auto [index, input] : llvm::enumerate(inputs)) {
    std::string path = prefix.str() + "." + std::to_string(index);
    std::optional<size_t> expectedSize = input->getSizeInBytes();
    if (!expectedSize || !input->hostPtr()) {
      return Status::InvalidArgument("input tensor " + std::to_string(index) +
                                     " has invalid storage");
    }
    auto buffer = llvm::MemoryBuffer::getFile(path, /*IsText=*/false);
    if (!buffer) {
      return Status::NotFound("failed to read input file " + path + ": " +
                              buffer.getError().message());
    }
    llvm::StringRef data = (*buffer)->getBuffer();
    if (data.size() != *expectedSize) {
      return Status::InvalidArgument(
          "input file " + path + " has " + std::to_string(data.size()) +
          " bytes but input tensor " + std::to_string(index) + " needs " +
          std::to_string(*expectedSize));
    }
    std::memcpy(input->hostPtr(), data.data(), data.size());
  }
  return Status::Ok();
}

static Status writeRawOutputs(llvm::StringRef prefix,
                              const OutputResults &outputs) {
  for (auto [index, output] : llvm::enumerate(outputs)) {
    std::string path = prefix.str() + "." + std::to_string(index);
    std::string errorMessage;
    std::unique_ptr<llvm::ToolOutputFile> file =
        openOutputFile(path, &errorMessage);
    if (!file) {
      return Status::InvalidArgument(errorMessage);
    }
    file->os().write(reinterpret_cast<const char *>(output.data()),
                     output.size());
    file->keep();
  }
  return Status::Ok();
}

static llvm::json::Object getTensorReport(const SimplifiedTensor &tensor,
                                          const void *data) {
  return llvm::json::Object{
      {"name", tensor.getName()},
      {"dtype", reference::getEnumName(tensor.getDataType())},
      {"shape", llvm::json::Array(tensor.getDims())},
      {"strides", llvm::json::Array(tensor.getDesc().strides)},
      {"data", tensor.getDataAsJSON(data)},
  };
}

static llvm::json::Array getHostTensorsReport(
    llvm::ArrayRef<std::shared_ptr<SimplifiedTensor>> tensors) {
  llvm::json::Array report;
  for (const std::shared_ptr<SimplifiedTensor> &tensor : tensors) {
    report.push_back(getTensorReport(*tensor, tensor->hostPtr()));
  }
  return report;
}

static llvm::json::Object getComparisonReport(int64_t index,
                                              const std::string &name,
                                              const TensorComparison &result) {
  llvm::json::Array mismatches;
  for (const TensorComparison::Mismatch &mismatch : result.firstMismatches) {
    mismatches.push_back(llvm::json::Object{
        {"index", mismatch.index},
        {"expected", getJSONNumber(mismatch.expected)},
        {"actual", getJSONNumber(mismatch.actual)},
    });
  }
  return llvm::json::Object{
      {"index", index},
      {"name", name},
      {"passed", result.matches()},
      {"elements", result.numElements},
      {"mismatches", result.numMismatches},
      {"max_absolute_error", getJSONNumber(result.maxAbsoluteError)},
      {"max_relative_error", getJSONNumber(result.maxRelativeError)},
      {"first_mismatches", std::move(mismatches)},
  };
}

/// Compares every device output against the reference, records the results in
/// `report`, and fails on the first output that does not match.
static Status
verifyOutputs(llvm::ArrayRef<std::shared_ptr<SimplifiedTensor>> references,
              const OutputResults &outputs, double tolerance,
              llvm::json::Object &report) {
  llvm::json::Array outputReports;
  Status status = Status::Ok();
  for (auto [index, reference, output] : llvm::enumerate(references, outputs)) {
    TIR_ASSIGN_OR_RETURN(
        TensorComparison comparison,
        reference->compareAgainst(output.data(), tolerance, tolerance));
    outputReports.push_back(
        getComparisonReport(index, reference->getName(), comparison));
    if (status.ok() && !comparison.matches()) {
      status = Status::ConstraintNotSatisfied(llvm::formatv(
          "output {0} does not match the reference result: {1} of {2} "
          "elements differ, max absolute error {3:e}",
          index, comparison.numMismatches, comparison.numElements,
          comparison.maxAbsoluteError));
    }
  }
  report["verification"] = llvm::json::Object{
      {"tolerance", tolerance},
      {"passed", status.ok()},
      {"outputs", std::move(outputReports)},
  };
  return status;
}

/// Launches `kernel` `warmupIterations` times untimed and
/// `benchmarkIterations` times timed, and records the timings in `report`.
static Status benchmark(RuntimeExecutable &kernel, PackedArgs args,
                        LaunchStorage launchStorage, unsigned warmupIterations,
                        unsigned benchmarkIterations,
                        llvm::json::Object &report) {
  for (unsigned i = 0; i < warmupIterations; ++i) {
    TIR_RETURN_IF_ERROR(kernel.launch(args, launchStorage, Stream()));
  }
  TIR_RETURN_IF_ERROR(cuda::runtime::synchronizeDevice());

  TIR_ASSIGN_OR_RETURN(cuda::runtime::Event start,
                       cuda::runtime::createEvent());
  TIR_ASSIGN_OR_RETURN(cuda::runtime::Event stop, cuda::runtime::createEvent());
  auto destroyEvents = llvm::scope_exit([&] {
    (void)cuda::runtime::destroyEvent(start);
    (void)cuda::runtime::destroyEvent(stop);
  });

  auto wallStart = std::chrono::steady_clock::now();
  TIR_RETURN_IF_ERROR(cuda::runtime::recordEvent(start));
  for (unsigned i = 0; i < benchmarkIterations; ++i) {
    TIR_RETURN_IF_ERROR(kernel.launch(args, launchStorage, Stream()));
  }
  TIR_RETURN_IF_ERROR(cuda::runtime::recordEvent(stop));
  TIR_RETURN_IF_ERROR(cuda::runtime::synchronizeEvent(stop));
  auto wallStop = std::chrono::steady_clock::now();

  TIR_ASSIGN_OR_RETURN(float gpuMs, cuda::runtime::getElapsedTime(start, stop));
  double wallUs =
      std::chrono::duration<double, std::micro>(wallStop - wallStart).count();
  report["benchmark"] = llvm::json::Object{
      {"warmup", static_cast<int64_t>(warmupIterations)},
      {"iterations", static_cast<int64_t>(benchmarkIterations)},
      {"gpu_time_us_per_iteration", gpuMs * 1000.0 / benchmarkIterations},
      {"wall_time_us_per_iteration", wallUs / benchmarkIterations},
  };
  return Status::Ok();
}

/// Launches `artifact` once with inputs and outputs built from the graph in
/// `module`, then runs the requested verification and benchmark. Results are
/// recorded in `report` even when the run fails.
static Status run(ModuleOp module,
                  std::shared_ptr<const TensorIRArtifact> artifact,
                  const CompilerToolOptions &options,
                  llvm::json::Object &report) {
  ReferenceGraph graph;
  graph.setDynamicDims(options.dynamicDims);
  graph.setDynamicStrides(options.dynamicStrides);
  Status buildStatus = options.verify ? graph.buildFromMLIR(module)
                                      : graph.buildIOTensorsFromMLIR(module);
  if (!buildStatus.ok()) {
    return Status(buildStatus.code(),
                  "cannot build the reference graph: " + buildStatus.message());
  }
  TIR_RETURN_IF_ERROR(checkArtifactSignature(*artifact, graph));

  if (!options.inputPrefix.empty()) {
    TIR_RETURN_IF_ERROR(
        loadRawInputs(options.inputPrefix, graph.getInputTensors()));
  } else {
    TIR_RETURN_IF_ERROR(graph.fillInputTensorsRandom(-1.0, 1.0, options.seed));
  }
  llvm::json::Object tensorsReport;
  if (options.reportTensors) {
    tensorsReport["inputs"] = getHostTensorsReport(graph.getInputTensors());
  }
  auto recordTensors = llvm::scope_exit([&] {
    if (options.reportTensors) {
      report["tensors"] = std::move(tensorsReport);
    }
  });

  TIR_ASSIGN_OR_RETURN(
      DeviceRun deviceRun,
      DeviceRun::create(graph.getInputTensors(), graph.getOutputTensors()));
  llvm::ArrayRef<Any> args = deviceRun.args();
  PackedArgs packedArgs(args.data(), args.size());

  TIR_ASSIGN_OR_RETURN(
      std::unique_ptr<RuntimeExecutable> kernel,
      RuntimeExecutable::create(std::move(artifact), graph.getGraphName()));
  TIR_RETURN_IF_ERROR(kernel->load());
  std::vector<int64_t> launchStorageBuffer(
      llvm::divideCeil(kernel->launchStorageSize(), sizeof(int64_t)));
  LaunchStorage launchStorage{launchStorageBuffer.data(),
                              kernel->launchStorageSize()};
  TIR_RETURN_IF_ERROR(kernel->launch(packedArgs, launchStorage, Stream()));
  TIR_RETURN_IF_ERROR(cuda::runtime::synchronizeDevice());

  OutputResults outputs;
  TIR_RETURN_IF_ERROR(deviceRun.copyOutputsTo(outputs));
  if (options.benchmarkIterations > 0) {
    TIR_RETURN_IF_ERROR(benchmark(*kernel, packedArgs, launchStorage,
                                  options.warmupIterations,
                                  options.benchmarkIterations, report));
  }
  TIR_RETURN_IF_ERROR(RuntimeExecutable::unload(std::move(kernel)));

  llvm::ArrayRef<std::shared_ptr<SimplifiedTensor>> outputTensors =
      graph.getOutputTensors();
  if (options.reportTensors) {
    llvm::json::Array deviceOutputs;
    for (auto [tensor, output] : llvm::zip_equal(outputTensors, outputs)) {
      deviceOutputs.push_back(getTensorReport(*tensor, output.data()));
    }
    tensorsReport["device_outputs"] = std::move(deviceOutputs);
  }
  if (!options.outputPrefix.empty()) {
    TIR_RETURN_IF_ERROR(writeRawOutputs(options.outputPrefix, outputs));
  }
  if (!options.verify) {
    return Status::Ok();
  }

  TIR_RETURN_IF_ERROR(graph.execute());
  if (options.reportTensors) {
    tensorsReport["reference_outputs"] = getHostTensorsReport(outputTensors);
  }
  return verifyOutputs(outputTensors, outputs, options.tolerance, report);
}

static llvm::json::Object
getCompilationReport(const TensorIRArtifact &artifact,
                     const CompilerInvocation &invocation,
                     const CompilerToolOptions &options) {
  llvm::StringRef deviceImage =
      std::holds_alternative<Cubin>(artifact.getDeviceImage())
          ? "cubin"
          : "cuda_tile_bytecode";
  llvm::json::Array kernels;
  for (const tensor_ir::rt::Kernel &kernel : artifact.getKernels()) {
    llvm::json::Object entry{{"name", kernel.name},
                             {"uses_pdl", kernel.usesPDL}};
    if (kernel.staticGrid) {
      entry["static_grid"] = llvm::json::Array(*kernel.staticGrid);
    }
    kernels.push_back(std::move(entry));
  }
  llvm::json::Object report{
      {"kernel_target", artifact.getArch().toString()},
      {"module_name", artifact.getModuleName()},
      {"kernels", std::move(kernels)},
      {"device_image", deviceImage},
  };
  if (options.artifactPath.empty()) {
    report["invocation"] = invocation.toString();
  } else {
    report["artifact"] = options.artifactPath.getValue();
  }
  return report;
}

/// Compiles `module`, or loads the artifact at `artifactPath` when it is
/// non-empty, and reports any error at `loc`.
static FailureOr<std::unique_ptr<TensorIRArtifact>>
getArtifact(ModuleOp module, Location loc, ICompiler *compiler,
            const CompilerInvocation &invocation,
            llvm::StringRef artifactPath) {
  if (!artifactPath.empty()) {
    llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>> buffer =
        llvm::MemoryBuffer::getFile(artifactPath);
    if (!buffer) {
      return emitError(loc) << "cannot read artifact " << artifactPath << ": "
                            << buffer.getError().message();
    }
    StatusOr<std::unique_ptr<TensorIRArtifact>> artifact =
        tensor_ir::rt::deserializeArtifact((*buffer)->getMemBufferRef());
    if (!artifact.ok()) {
      return emitError(loc) << artifact.status().message();
    }
    return std::move(*artifact);
  }

  // The compiler diagnoses most errors itself; the returned status is reported
  // only for errors it did not diagnose.
  bool diagnosed = false;
  ScopedDiagnosticHandler observeErrors(
      module.getContext(), [&](Diagnostic &diagnostic) {
        diagnosed |= diagnostic.getSeverity() == DiagnosticSeverity::Error;
        return failure();
      });
  StatusOr<std::unique_ptr<TensorIRArtifact>> artifact =
      compiler->compile(module, invocation);
  if (artifact.ok()) {
    return std::move(*artifact);
  }
  if (!diagnosed) {
    emitError(loc) << artifact.status().message();
  }
  return failure();
}

/// Compiles or loads the artifact for `module`, runs it when requested, writes
/// the report to `reportOutput`, and on success writes the serialized artifact
/// to `os` when -o is given.
static LogicalResult processArtifact(raw_ostream &os, ModuleOp module,
                                     Location loc, ICompiler *compiler,
                                     const CompilerToolOptions &options,
                                     const CompilerInvocation &invocation,
                                     llvm::ToolOutputFile *reportOutput) {
  FailureOr<std::unique_ptr<TensorIRArtifact>> compiled =
      getArtifact(module, loc, compiler, invocation, options.artifactPath);
  if (failed(compiled)) {
    return failure();
  }
  std::shared_ptr<const TensorIRArtifact> artifact = std::move(*compiled);

  llvm::json::Object report{
      {"compilation", getCompilationReport(*artifact, invocation, options)}};
  Status runStatus = Status::Ok();
  if (options.run) {
    llvm::json::Object runReport;
    runStatus = run(module, artifact, options, runReport);
    if (!runStatus.ok()) {
      runReport["error"] = runStatus.message();
    }
    report["run"] = std::move(runReport);
  }
  if (reportOutput) {
    reportOutput->os() << llvm::formatv("{0:2}\n",
                                        llvm::json::Value(std::move(report)));
    reportOutput->keep();
  }
  if (!runStatus.ok()) {
    return emitError(loc) << runStatus.message();
  }
  if (options.outputFilename.empty()) {
    return success();
  }
  StatusOr<std::unique_ptr<llvm::MemoryBuffer>> bytes =
      tensor_ir::rt::serializeArtifact(*artifact);
  if (!bytes.ok()) {
    return emitError(loc) << bytes.status().message();
  }
  os << (*bytes)->getBuffer();
  return success();
}

/// Registers `verifier` in `context` and returns the registration, which keeps
/// the verifier registered until it is destroyed. MLIR revisions whose
/// registerInContext registers the verifier for the lifetime of the context
/// return no registration.
template <typename VerifierT>
static std::unique_ptr<ScopedDiagnosticHandler>
registerVerifier(VerifierT &verifier, MLIRContext &context) {
  if constexpr (std::is_void_v<decltype(verifier.registerInContext(
                    &context))>) {
    verifier.registerInContext(&context);
    return nullptr;
  } else {
    return verifier.registerInContext(&context);
  }
}

/// Parses one input chunk in its own context and writes the output selected by
/// --output-type to `os`. With `verifyHandler`, the result only reflects
/// whether the emitted diagnostics match the expected ones, which the caller
/// checks.
static LogicalResult
processBuffer(raw_ostream &os, std::unique_ptr<llvm::MemoryBuffer> ownedBuffer,
              llvm::MemoryBufferRef sourceBuffer, DialectRegistry &registry,
              llvm::ThreadPoolInterface *threadPool,
              SourceMgrDiagnosticVerifierHandler *verifyHandler,
              const CompilerToolOptions &options,
              const CompilerInvocation &invocation,
              llvm::ToolOutputFile *reportOutput) {
  // The original buffer determines the locations of a split chunk.
  llvm::SourceMgr sourceMgr;
  sourceMgr.AddNewSourceBuffer(
      llvm::MemoryBuffer::getMemBuffer(sourceBuffer,
                                       /*RequiresNullTerminator=*/false),
      SMLoc());
  sourceMgr.AddNewSourceBuffer(std::move(ownedBuffer), SMLoc());

  // Threading is disabled on creation because the shared thread pool is
  // injected separately.
  MLIRContext context(registry, MLIRContext::Threading::DISABLED);
  if (threadPool) {
    context.setThreadPool(*threadPool);
  }
  context.loadAllAvailableDialects();
  // The registration is destroyed before the context.
  std::unique_ptr<ScopedDiagnosticHandler> verifierRegistration;
  std::optional<SourceMgrDiagnosticHandler> diagnosticHandler;
  if (verifyHandler) {
    context.printOpOnDiagnostic(false);
    verifierRegistration = registerVerifier(*verifyHandler, context);
  } else {
    diagnosticHandler.emplace(sourceMgr, &context);
  }

  auto process = [&]() -> LogicalResult {
    OwningOpRef<ModuleOp> module =
        parseSourceFile<ModuleOp>(sourceMgr, ParserConfig(&context));
    if (!module) {
      return failure();
    }
    Location loc = module->getLoc();
    module->walk([&](GraphOp graph) {
      loc = graph.getLoc();
      return WalkResult::interrupt();
    });

    std::unique_ptr<ICompiler> compiler;
    if (options.artifactPath.empty()) {
      compiler = ICompiler::create(invocation.codegen.compilerBackend);
      if (!compiler) {
        return emitError(loc)
               << "--compiler-backend="
               << stringifyEnum(invocation.codegen.compilerBackend)
               << " is not supported by tensor_ir-compiler";
      }
    }
    if (options.outputType == OutputType::Artifact) {
      return processArtifact(os, *module, loc, compiler.get(), options,
                             invocation, reportOutput);
    }
    FailureOr<OwningOpRef<ModuleOp>> lowered =
        compiler->lower(*module, invocation);
    if (failed(lowered)) {
      return failure();
    }
    (*lowered)->print(os);
    os << "\n";
    return success();
  };
  if (!verifyHandler) {
    return process();
  }
  // Only the emitted diagnostics matter when verifying them.
  (void)process();
  return success();
}

/// Opens `filename` for writing when it is non-empty.
static FailureOr<std::unique_ptr<llvm::ToolOutputFile>>
openOptionalOutputFile(llvm::StringRef filename) {
  if (filename.empty()) {
    return std::unique_ptr<llvm::ToolOutputFile>();
  }
  std::string errorMessage;
  std::unique_ptr<llvm::ToolOutputFile> file =
      openOutputFile(filename, &errorMessage);
  if (!file) {
    llvm::errs() << "error: " << errorMessage << "\n";
    return failure();
  }
  return file;
}

int main(int argc, char **argv) {
  llvm::InitLLVM initLLVM(argc, argv);
  registerCompilerInvocationCLOptions();
  registerAsmPrinterCLOptions();
  CompilerToolOptions options;
  TIRCommandLineOverride overriddenArgv(argc, argv);

  llvm::SmallVector<const llvm::cl::OptionCategory *> categories(
      getCompilerInvocationCLOptionCategories());
  categories.push_back(&options.category);
  categories.push_back(&options.runCategory);
  llvm::cl::HideUnrelatedOptions(categories);
  llvm::cl::ParseCommandLineOptions(
      overriddenArgv.argc(), overriddenArgv.argv(),
      "TensorIR compiler: compiles an nv_tensor_ir.graph, read from the input "
      "file or from stdin when none is given, into a TensorIR artifact or "
      "lowered MLIR, and optionally launches the artifact on the current CUDA "
      "device and verifies the results against the host reference "
      "implementation\n");

  // When compiling for a run, an empty target distinguishes an omitted
  // --kernel-target from the library default: the CL overlay only writes
  // options that occurred on the command line, including options injected by
  // TIR_OVERRIDE_OPTIONS.
  bool compile = options.artifactPath.empty();
  CompilerInvocation invocation;
  if (compile && options.run) {
    invocation.deviceTarget.kernelTarget.clear();
  }
  applyCompilerInvocationOptionsFromCL(invocation);
  if (failed(validateOptions(options, invocation))) {
    return 1;
  }

  if (options.run) {
    if (Status status = cuda::runtime::initialize(); !status.ok()) {
      llvm::errs() << "error: " << status.message() << "\n";
      return 1;
    }
  }
  if (compile) {
    if (invocation.deviceTarget.kernelTarget.empty()) {
      FailureOr<SmTarget> target = getDeviceKernelTarget();
      if (failed(target)) {
        return 1;
      }
      invocation.setKernelSmTarget(*target);
    }
    if (failed(invocation.getKernelSmTarget())) {
      llvm::errs() << "error: invalid or unsupported --kernel-target value '"
                   << invocation.deviceTarget.kernelTarget << "'\n";
      return 1;
    }
    if (Status status = invocation.validate(); !status.ok()) {
      llvm::errs() << "error: " << status.message() << "\n";
      return 1;
    }
  }

  std::string errorMessage;
  std::unique_ptr<llvm::MemoryBuffer> input =
      openInputFile(options.inputFilename, &errorMessage);
  if (!input) {
    llvm::errs() << "error: " << errorMessage << "\n";
    return 1;
  }
  llvm::StringRef outputFilename = options.outputFilename;
  if (options.outputType == OutputType::MLIR && outputFilename.empty()) {
    outputFilename = "-";
  }
  FailureOr<std::unique_ptr<llvm::ToolOutputFile>> output =
      openOptionalOutputFile(outputFilename);
  FailureOr<std::unique_ptr<llvm::ToolOutputFile>> reportOutput =
      openOptionalOutputFile(options.reportFilename);
  if (failed(output) || failed(reportOutput)) {
    return 1;
  }

  DialectRegistry registry;
  registerDialects(registry);

  // The chunk contexts share the thread pool of this context, which also
  // owns the diagnostic verifier.
  MLIRContext threadPoolContext;
  llvm::ThreadPoolInterface *threadPool = nullptr;
  if (threadPoolContext.isMultithreadingEnabled()) {
    threadPool = &threadPoolContext.getThreadPool();
  }
  llvm::SourceMgr sourceMgr;
  sourceMgr.AddNewSourceBuffer(
      llvm::MemoryBuffer::getMemBuffer(input->getMemBufferRef(),
                                       /*RequiresNullTerminator=*/false),
      SMLoc());
  std::optional<SourceMgrDiagnosticVerifierHandler> verifyHandler;
  if (options.verifyDiagnostics !=
      SourceMgrDiagnosticVerifierHandler::Level::None) {
    verifyHandler.emplace(sourceMgr, &threadPoolContext,
                          options.verifyDiagnostics);
  }

  auto processChunk = [&](std::unique_ptr<llvm::MemoryBuffer> chunkBuffer,
                          llvm::MemoryBufferRef sourceBuffer, raw_ostream &os) {
    return processBuffer(os, std::move(chunkBuffer), sourceBuffer, registry,
                         threadPool, verifyHandler ? &*verifyHandler : nullptr,
                         options, invocation, reportOutput->get());
  };
  raw_ostream &os = *output ? (*output)->os() : llvm::nulls();
  llvm::StringRef splitMarker =
      options.splitInputFile ? kDefaultSplitMarker : "";
  LogicalResult status = splitAndProcessBuffer(
      llvm::MemoryBuffer::getMemBuffer(input->getMemBufferRef(),
                                       /*RequiresNullTerminator=*/false),
      processChunk, os, splitMarker, kDefaultSplitMarker);
  if (verifyHandler && failed(verifyHandler->verify())) {
    status = failure();
  }
  if (failed(status)) {
    return 1;
  }
  if (*output) {
    (*output)->keep();
  }
  return 0;
}
