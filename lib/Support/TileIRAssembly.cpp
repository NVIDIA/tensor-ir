// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Support/TileIRAssembly.h"

#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/FileUtilities.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#ifdef __linux__
#include <sched.h>
#include <unistd.h>
#endif

using namespace mlir::nv_tensor_ir;

namespace {

struct TemporaryFile {
  explicit TemporaryFile(llvm::StringRef path)
      : path(path.str()),
        remover(std::make_unique<llvm::FileRemover>(this->path)) {}

  std::string path;
  std::unique_ptr<llvm::FileRemover> remover;
};

struct ProcessResult {
  int exitCode;
  std::string error;
};
} // namespace

static StatusOr<TemporaryFile> createTemporaryFile(llvm::StringRef suffix) {
  llvm::SmallString<128> path;
  if (std::error_code error =
          llvm::sys::fs::createTemporaryFile("tensor-ir", suffix, path)) {
    return Status::CompilationError("failed to create temporary file: " +
                                    error.message());
  }
  return TemporaryFile(path);
}

static std::string readFile(llvm::StringRef path) {
  auto buffer = llvm::MemoryBuffer::getFile(path);
  return buffer ? (*buffer)->getBuffer().str() : std::string();
}

static Status forwardOutput(llvm::StringRef path, llvm::StringRef destination,
                            llvm::raw_ostream *capture = nullptr) {
  auto buffer = llvm::MemoryBuffer::getFile(path);
  if (!buffer) {
    return Status::CompilationError("cannot read assembler output: " +
                                    buffer.getError().message());
  }
  std::unique_ptr<llvm::raw_fd_ostream> file;
  llvm::raw_fd_ostream *stream =
      destination == "-" ? &llvm::outs() : &llvm::errs();
  if (!destination.empty() && destination != "-") {
    std::error_code error;
    file = std::make_unique<llvm::raw_fd_ostream>(destination, error);
    if (error) {
      return Status::CompilationError("cannot open remark output '" +
                                      destination.str() +
                                      "': " + error.message());
    }
    stream = file.get();
  }
  *stream << (*buffer)->getBuffer();
  stream->flush();
  if (file) {
    file->close();
  }
  if (stream->has_error()) {
    auto error = stream->error();
    stream->clear_error();
    return Status::CompilationError("cannot write remark output: " +
                                    error.message());
  }
  if (capture) {
    *capture << (*buffer)->getBuffer();
  }
  return Status::Ok();
}

static void appendError(Status &status, const Status &extra) {
  if (extra.ok()) {
    return;
  }
  status =
      status.ok()
          ? extra
          : Status::CompilationError(status.message() + "; " + extra.message());
}

#ifdef __linux__
namespace {

/// Tracks in-flight pinned subprocesses and selects one allowed CPU from the
/// calling thread's affinity mask. When only one compilation is active, picks
/// the caller's current CPU (`sched_getcpu()`) to stay on a boosted core; when
/// multiple threads spawn `tileiras` concurrently, spreads children across
/// allowed CPUs via round-robin.
class ScopedSingleCpuPin {
public:
  explicit ScopedSingleCpuPin(bool enable) {
    if (!enable) {
      return;
    }

    long configured = ::sysconf(_SC_NPROCESSORS_CONF);
    size_t numCpus =
        configured > 0 ? static_cast<size_t>(configured) : CPU_SETSIZE;
    numCpus = std::max<size_t>(numCpus, CPU_SETSIZE);

    // Grow the cpu_set_t buffer if the kernel mask exceeds `numCpus`.
    constexpr size_t kMaxCpus = 65536;
    while (numCpus <= kMaxCpus) {
      size_t size = CPU_ALLOC_SIZE(numCpus);
      cpu_set_t *mask = CPU_ALLOC(numCpus);
      if (!mask) {
        return;
      }
      CPU_ZERO_S(size, mask);
      if (::sched_getaffinity(0, size, mask) == 0) {
        oldMask_ = mask;
        maskSize_ = size;
        numCpus_ = size * CHAR_BIT;
        break;
      }
      int err = errno;
      CPU_FREE(mask);
      if (err != EINVAL) {
        return;
      }
      numCpus *= 2;
    }
    if (!oldMask_) {
      return;
    }

    int allowedCount = CPU_COUNT_S(maskSize_, oldMask_);
    if (allowedCount <= 1) {
      return;
    }

    int targetCpu = -1;
    {
      std::lock_guard<std::mutex> lock(selectionMutex_);
      int active = ++inFlight_;
      counted_ = true;
      if (active == 1) {
        int current = ::sched_getcpu();
        if (current >= 0 && static_cast<size_t>(current) < numCpus_ &&
            CPU_ISSET_S(static_cast<size_t>(current), maskSize_, oldMask_)) {
          targetCpu = current;
          uint64_t currentOrdinal = 0;
          for (size_t cpu = 0; cpu < static_cast<size_t>(current); ++cpu) {
            if (CPU_ISSET_S(cpu, maskSize_, oldMask_)) {
              ++currentOrdinal;
            }
          }
          nextSlot_ = currentOrdinal + 1;
        }
      }
      if (targetCpu < 0) {
        int slot =
            static_cast<int>(nextSlot_++ % static_cast<uint64_t>(allowedCount));
        int seen = 0;
        for (size_t cpu = 0; cpu < numCpus_; ++cpu) {
          if (CPU_ISSET_S(cpu, maskSize_, oldMask_)) {
            if (seen == slot) {
              targetCpu = static_cast<int>(cpu);
              break;
            }
            ++seen;
          }
        }
      }
    }
    if (targetCpu < 0) {
      return;
    }

    cpu_set_t *oneCpu = CPU_ALLOC(numCpus_);
    if (!oneCpu) {
      return;
    }
    CPU_ZERO_S(maskSize_, oneCpu);
    CPU_SET_S(static_cast<size_t>(targetCpu), maskSize_, oneCpu);
    pinned_ = (::sched_setaffinity(0, maskSize_, oneCpu) == 0);
    CPU_FREE(oneCpu);
  }

  /// Restore the calling thread's original affinity mask immediately after
  /// spawning the child, while keeping the in-flight counter active until the
  /// child finishes.
  void restoreParentAffinity() {
    if (pinned_ && ::sched_setaffinity(0, maskSize_, oldMask_) == 0) {
      pinned_ = false;
    }
  }

  ~ScopedSingleCpuPin() {
    restoreParentAffinity();
    if (oldMask_) {
      CPU_FREE(oldMask_);
    }
    if (counted_) {
      std::lock_guard<std::mutex> lock(selectionMutex_);
      --inFlight_;
    }
  }

  ScopedSingleCpuPin(const ScopedSingleCpuPin &) = delete;
  ScopedSingleCpuPin &operator=(const ScopedSingleCpuPin &) = delete;

private:
  static inline std::mutex selectionMutex_;
  static inline int inFlight_ = 0;
  static inline uint64_t nextSlot_ = 0;

  cpu_set_t *oldMask_ = nullptr;
  size_t maskSize_ = 0;
  size_t numCpus_ = 0;
  bool pinned_ = false;
  bool counted_ = false;
};

} // namespace
#endif

static ProcessResult runProgram(llvm::StringRef program,
                                llvm::ArrayRef<llvm::StringRef> args,
                                llvm::StringRef stdoutPath,
                                llvm::StringRef stderrPath,
                                bool setSingleProcessAffinity = true) {
  llvm::SmallVector<std::optional<llvm::StringRef>, 3> redirects{
      llvm::StringRef(""), stdoutPath, stderrPath};
  ProcessResult result{};
  bool executionFailed = false;

#ifdef __linux__
  // Pin `tileiras` subprocesses to one CPU when requested so the child inherits
  // `hardware_concurrency() == 1` instead of creating a host-wide MLIR thread
  // pool. The parent thread's mask is restored immediately after spawn.
  ScopedSingleCpuPin cpuPin(setSingleProcessAffinity);
#else
  (void)setSingleProcessAffinity;
#endif

  llvm::sys::ProcessInfo pi = llvm::sys::ExecuteNoWait(
      program, args, /*Env=*/std::nullopt, redirects, /*MemoryLimit=*/0,
      &result.error, &executionFailed);
#ifdef __linux__
  cpuPin.restoreParentAffinity();
#endif
  if (executionFailed || pi.Pid == llvm::sys::ProcessInfo::InvalidPid) {
    result.exitCode = -1;
    return result;
  }
  llvm::sys::ProcessInfo waited =
      llvm::sys::Wait(pi, /*SecondsToWait=*/std::nullopt, &result.error);
  result.exitCode = waited.ReturnCode;
  return result;
}

static Status processError(llvm::StringRef action, const ProcessResult &result,
                           llvm::StringRef stderrPath) {
  std::string message = action.str() + " failed with exit code " +
                        std::to_string(result.exitCode);
  if (!result.error.empty()) {
    message += ": " + result.error;
  }
  if (std::string output = readFile(stderrPath); !output.empty()) {
    message += "; stderr: " + output;
  }
  return Status::CompilationError(std::move(message));
}

static StatusOr<std::string> findTileiras(const CompilerInvocation &options) {
  if (!options.codegen.tileirasPath.empty()) {
    if (!llvm::sys::fs::can_execute(options.codegen.tileirasPath)) {
      return Status::NotFound("configured --tileiras-path is unavailable: " +
                              options.codegen.tileirasPath);
    }
    return options.codegen.tileirasPath;
  }
  if (std::string toolkitPath = options.getCudaToolkitPath();
      !toolkitPath.empty()) {
    llvm::SmallString<128> binPath(toolkitPath);
    llvm::sys::path::append(binPath, "bin");
    if (auto program = llvm::sys::findProgramByName("tileiras", {binPath})) {
      return *program;
    }
  }
  auto program = llvm::sys::findProgramByName("tileiras");
  if (!program) {
    return Status::NotFound(
        "tileiras was not found in the CUDA toolkit or PATH");
  }
  return *program;
}

static bool isBytecodeVersionLine(llvm::StringRef line) {
  auto [major, minor] = line.split('.');
  if (major.empty() || minor.empty()) {
    return false;
  }
  auto isDigits = [](llvm::StringRef part) {
    return llvm::all_of(part, [](char c) { return c >= '0' && c <= '9'; });
  };
  return isDigits(major) && isDigits(minor);
}

static std::optional<Status> checkUnsupportedVersionAfterFailure(
    llvm::StringRef program, mlir::cuda_tile::BytecodeVersion bytecodeVersion) {
  auto stdoutFile = createTemporaryFile("stdout");
  auto stderrFile = createTemporaryFile("stderr");
  if (!stdoutFile.ok() || !stderrFile.ok()) {
    return std::nullopt;
  }
  llvm::SmallVector<llvm::StringRef, 2> versionArgs{program, "--list-versions"};
  ProcessResult query =
      runProgram(program, versionArgs, stdoutFile->path, stderrFile->path,
                 /*setSingleProcessAffinity=*/true);
  if (query.exitCode != 0) {
    return std::nullopt;
  }
  auto stdoutBuffer = llvm::MemoryBuffer::getFile(stdoutFile->path);
  if (!stdoutBuffer) {
    return std::nullopt;
  }
  std::string requested =
      std::to_string(static_cast<unsigned>(bytecodeVersion.getMajor())) + "." +
      std::to_string(static_cast<unsigned>(bytecodeVersion.getMinor()));
  bool hasValidVersion = false;
  bool supported = false;
  for (llvm::StringRef rawLine :
       llvm::split((*stdoutBuffer)->getBuffer(), '\n')) {
    llvm::StringRef line = rawLine.trim();
    if (!isBytecodeVersionLine(line)) {
      continue;
    }
    hasValidVersion = true;
    if (line == requested) {
      supported = true;
      break;
    }
  }
  if (hasValidVersion && !supported) {
    return Status::NotSupported("tileiras does not support TileIR " +
                                requested);
  }
  return std::nullopt;
}

static StatusOr<llvm::SmallVector<char, 0>> assembleWithExecutable(
    llvm::ArrayRef<char> bytecode, SmTarget target,
    std::optional<mlir::cuda_tile::BytecodeVersion> bytecodeVersion,
    const CompilerInvocation &options, const RemarkFilters *remarkFilters,
    llvm::raw_ostream &remarksStream, bool setSingleProcessAffinity) {
  TIR_ASSIGN_OR_RETURN(auto program, findTileiras(options));

  TIR_ASSIGN_OR_RETURN(auto stdoutFile, createTemporaryFile("stdout"));
  TIR_ASSIGN_OR_RETURN(auto stderrFile, createTemporaryFile("stderr"));

  TIR_ASSIGN_OR_RETURN(auto inputFile, createTemporaryFile("tilebc"));
  TIR_ASSIGN_OR_RETURN(auto outputFile, createTemporaryFile("cubin"));
  std::error_code error;
  llvm::raw_fd_ostream input(inputFile.path, error);
  if (error) {
    return Status::CompilationError("failed to open TileIR input: " +
                                    error.message());
  }
  input.write(bytecode.data(), bytecode.size());
  input.close();
  if (input.has_error()) {
    input.clear_error();
    return Status::CompilationError("failed to write TileIR input");
  }
  std::optional<TemporaryFile> remarksFile;
  std::vector<std::string> remarkArgs;
  if (remarkFilters) {
    TIR_ASSIGN_OR_RETURN(auto temp, createTemporaryFile("remarks.yaml"));
    remarksFile.emplace(std::move(temp));
    remarkArgs = {"--lineinfo", "--remark-format=yaml",
                  "--remarks-output-file=" + remarksFile->path};
    const char *kinds[] = {"passed", "missed", "failed", "analysis"};
    for (unsigned i = 0; i < remarkFilters->categories.size(); ++i) {
      remarkArgs.push_back(
          std::string("--remarks-") + kinds[i] + "=" +
          stringifyRemarkCategory(remarkFilters->categories[i]).str());
    }
  }
  std::string gpuArg =
      "--gpu-name=sm_" + std::to_string(target.getComputeCapabilityVersion());
  std::string outputArg = "--output-file=" + outputFile.path;
  llvm::SmallVector<llvm::StringRef, 4> args{program, gpuArg, outputArg,
                                             inputFile.path};
  for (const auto &arg : remarkArgs) {
    args.push_back(arg);
  }
  ProcessResult compile = runProgram(program, args, stdoutFile.path,
                                     stderrFile.path, setSingleProcessAffinity);
  // Defer `--list-versions` to the failure path so successful compilations
  // spawn `tileiras` only once. If compilation failed because the executable
  // does not support the bytecode version, classify it as NotSupported so
  // callers without remarks or an explicit path can fall back to TileIR.
  if (compile.exitCode != 0 && bytecodeVersion) {
    if (auto unsupported =
            checkUnsupportedVersionAfterFailure(program, *bytecodeVersion)) {
      return *unsupported;
    }
  }
  Status status =
      compile.exitCode == 0
          ? Status::Ok()
          : processError("tileiras compilation", compile, stderrFile.path);
  if (remarkFilters) {
    // Assembler output is diagnostic, so it goes to stderr and leaves stdout
    // to the caller. processError includes stderr on failure, avoiding
    // duplicate diagnostics.
    appendError(status, forwardOutput(stdoutFile.path, ""));
    if (compile.exitCode == 0) {
      appendError(status, forwardOutput(stderrFile.path, ""));
    }
    appendError(status,
                forwardOutput(remarksFile->path,
                              options.optimizationRemarks.remarksOutputFile,
                              &remarksStream));
  }
  TIR_RETURN_IF_ERROR(status);

  auto cubin = llvm::MemoryBuffer::getFile(outputFile.path);
  if (!cubin || (*cubin)->getBufferSize() == 0) {
    return Status::CompilationError("tileiras produced no cubin");
  }
  llvm::StringRef buffer = (*cubin)->getBuffer();
  return llvm::SmallVector<char, 0>(buffer.begin(), buffer.end());
}

static bool isUnavailable(const Status &status) {
  return status.code() == StatusCode::kNotFound ||
         status.code() == StatusCode::kNotSupported;
}

StatusOr<std::optional<llvm::SmallVector<char, 0>>>
mlir::nv_tensor_ir::assembleTileIRToCubin(
    llvm::ArrayRef<char> bytecode, SmTarget target,
    std::optional<mlir::cuda_tile::BytecodeVersion> bytecodeVersion,
    const CompilerInvocation &options, llvm::raw_ostream &remarksStream,
    TileIRAssemblerProvider assembler, bool setSingleProcessAffinity) {
  if (assembler == TileIRAssemblerProvider::Automatic) {
    TIR_ASSIGN_OR_RETURN(auto filters,
                         resolveRemarkFilters(options.optimizationRemarks));
    if (filters.isEnabled() || !options.codegen.tileirasPath.empty()) {
      // TODO: Revisit subprocess assembly for remarks once libtileiras supports
      // remark configuration and capture.
      TIR_ASSIGN_OR_RETURN(
          auto binary,
          assembleWithExecutable(bytecode, target, bytecodeVersion, options,
                                 filters.isEnabled() ? &filters : nullptr,
                                 remarksStream, setSingleProcessAffinity));
      return std::optional<llvm::SmallVector<char, 0>>(std::move(binary));
    }
  }

  auto executable =
      assembleWithExecutable(bytecode, target, bytecodeVersion, options,
                             nullptr, remarksStream, setSingleProcessAffinity);
  if (executable.ok()) {
    return std::optional<llvm::SmallVector<char, 0>>(std::move(*executable));
  }
  if (isUnavailable(executable.status())) {
    return std::optional<llvm::SmallVector<char, 0>>();
  }
  return executable.status();
}
