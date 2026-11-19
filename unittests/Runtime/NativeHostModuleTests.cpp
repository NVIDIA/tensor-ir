// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Artifact/TensorIRArtifactCodec.h"
#include "tensor_ir/Compiler/CudaTile/CudaTileCompiler.h"
#include "tensor_ir/Compiler/CudaTile/Pipelines.h"
#include "tensor_ir/Conversion/TensorToCudaTile/TensorToCudaTile.h"
#include "tensor_ir/Dialect/TensorIR.h"
#include "tensor_ir/Registration/Registration.h"
#include "tensor_ir/Runtime/RuntimeExecutable.h"
#include "tensor_ir/Support/CudaApi.h"
#include "tensor_ir/Transform/Passes.h"

#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"

#include "llvm/Object/ObjectFile.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/TargetParser/Host.h"

#include "NativeHostModule.h"
#include "gtest/gtest.h"

using namespace tensor_ir::rt;
using namespace mlir::nv_tensor_ir;

namespace {
class NativeHostStrategyTest
    : public ::testing::TestWithParam<CudaTileCodegenStrategy> {};

/// Launch storage sized for one loaded host module.
class LaunchStorageBuffer {
public:
  explicit LaunchStorageBuffer(const NativeHostModule &module)
      : size_(module.launchStorageSize()),
        words_(llvm::divideCeil(size_, sizeof(int64_t))) {}
  LaunchStorage get() { return {words_.data(), size_}; }

private:
  size_t size_;
  std::vector<int64_t> words_;
};
} // namespace

TEST_P(NativeHostStrategyTest, ExecuteSerializedObjectWithRecordingCallback) {
  mlir::DialectRegistry registry;
  registerDialects(registry);
  mlir::MLIRContext context(registry);
  auto module = mlir::parseSourceString<mlir::ModuleOp>(R"mlir(
    module @different_module_name {
      nv_tensor_ir.graph @add(
        %a: tensor<?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1]>},
        %b: tensor<?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1]>}
      ) -> (tensor<?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1]>}) {
        %c = add %a, %b : tensor<?xf32>
        results %c : tensor<?xf32>
      }
    })mlir",
                                                        &context);
  ASSERT_TRUE(module);
  CompilerInvocation options;
  options.cudaTile.codegenStrategy = GetParam();
  options.codegen.hostArch = HostArch::Native;
  options.codegen.tileSize = {4};
  options.deviceTarget.kernelTarget = "sm_100";
  backend::cuda_tile::CudaTileCompiler compiler;
  auto artifact = compiler.compile(*module, options);
  ASSERT_TRUE(artifact.ok()) << artifact.status().message();
  auto encoded = serializeArtifact(**artifact);
  ASSERT_TRUE(encoded.ok());
  artifact = deserializeArtifact((*encoded)->getMemBufferRef());
  ASSERT_TRUE(artifact.ok());
  HostModule host = (*artifact)->getHostModule();
  std::string entrypoint = (*artifact)->getEntrypoints().front().name;
  EXPECT_EQ(entrypoint, "add");
  auto loaded = NativeHostModule::load(host, entrypoint);
  ASSERT_TRUE(loaded.ok()) << loaded.status().message();
  LaunchStorageBuffer launchStorage(**loaded);

  int64_t size = 9, stride = 1;
  int storage[3];
  Any args[] = {
      makeTensorArg(&storage[0], 1, &size, &stride, ElementType::F32),
      makeTensorArg(&storage[1], 1, &size, &stride, ElementType::F32),
      makeTensorArg(&storage[2], 1, &size, &stride, ElementType::F32)};
  struct Recording {
    int calls = 0;
    int32_t result = 0;
    int *storage;
  } recording{0, 0, storage};
  TensorIRLaunchFnV1 launch = [](void *data, uint32_t ordinal,
                                 const TensorIRLaunchConfigV1 *config,
                                 void *const *params) -> int32_t {
    auto &record = *static_cast<Recording *>(data);
    ++record.calls;
    EXPECT_EQ(ordinal, 0u);
    EXPECT_EQ(config->grid[0], 3u);
    EXPECT_EQ(config->grid[1], 1u);
    EXPECT_EQ(config->block[0], 1u);
    EXPECT_EQ(config->dynamicSharedMemoryBytes, 0u);
    for (int i = 0; i < 3; ++i) {
      EXPECT_EQ(*static_cast<void **>(params[2 * i]), &record.storage[i]);
      EXPECT_EQ(*static_cast<int32_t *>(params[2 * i + 1]), 9);
    }
    return record.result;
  };
  EXPECT_EQ(
      (*loaded)->invoke(&recording, launch, {args, 3}, launchStorage.get()), 0);
  EXPECT_EQ(recording.calls, 1);
  // Creating an executable loads only its host code: support checks need no
  // device, and launches need the device code that load() adds.
  auto executable = RuntimeExecutable::create(
      std::make_shared<const TensorIRArtifact>(**artifact));
  ASSERT_TRUE(executable.ok()) << executable.status().message();
  EXPECT_FALSE((*executable)->isLoaded());
  EXPECT_TRUE((*executable)->checkSupport({args, 3}).ok());
  EXPECT_EQ((*executable)->checkSupport({args, 2}).code(),
            StatusCode::kConstraintNotSatisfied);
  EXPECT_GT((*executable)->launchStorageSize(), 0u);
  auto launchStorageSize = RuntimeExecutable::readLaunchStorageSize(**artifact);
  ASSERT_TRUE(launchStorageSize.ok()) << launchStorageSize.status().message();
  EXPECT_EQ(*launchStorageSize, (*executable)->launchStorageSize());
  // Storage that is too small, null, or misaligned fails before the device
  // code is needed.
  LaunchStorage valid = launchStorage.get();
  for (LaunchStorage invalid :
       {LaunchStorage{}, LaunchStorage{valid.ptr, valid.size - 1},
        LaunchStorage{nullptr, valid.size},
        LaunchStorage{static_cast<char *>(valid.ptr) + 1, valid.size}}) {
    EXPECT_EQ((*executable)->launch({args, 3}, invalid, nullptr).code(),
              StatusCode::kInvalidArgument);
  }
  EXPECT_EQ(
      (*executable)->launch({args, 3}, launchStorage.get(), nullptr).code(),
      StatusCode::kNotInitialized);
  auto cc = cuda::driver::getCurrentDeviceComputeCapability();
  if (cc.ok() && *cc != 100) {
    EXPECT_EQ((*executable)->load().code(), StatusCode::kNotSupported);
    EXPECT_FALSE((*executable)->isLoaded());
  }
  recording.result = 17;
  EXPECT_EQ(
      (*loaded)->invoke(&recording, launch, {args, 3}, launchStorage.get()),
      -3);
  EXPECT_EQ(recording.calls, 2);
  // The entry validates only the argument count.
  EXPECT_EQ(
      (*loaded)->invoke(&recording, launch, {args, 2}, launchStorage.get()),
      -2);
  EXPECT_EQ(recording.calls, 2);
  // A caller that supplies no strides is read as contiguous.
  recording.result = 0;
  Any contiguous[] = {
      makeTensorArg(&storage[0], 1, &size, nullptr, ElementType::F32),
      makeTensorArg(&storage[1], 1, &size, nullptr, ElementType::F32),
      makeTensorArg(&storage[2], 1, &size, nullptr, ElementType::F32)};
  EXPECT_EQ((*loaded)->invoke(&recording, launch, {contiguous, 3},
                              launchStorage.get()),
            0);
  EXPECT_EQ(recording.calls, 3);
  recording.result = 17;
  // Identical exported names must coexist in separate dylibs. Removing one
  // module must leave the other's mappings and symbols intact.
  auto second = NativeHostModule::load(host, entrypoint);
  ASSERT_TRUE(second.ok()) << second.status().message();
  loaded.value().reset();
  LaunchStorageBuffer secondStorage(**second);
  EXPECT_EQ(
      (*second)->invoke(&recording, launch, {args, 3}, secondStorage.get()),
      -3);
  second.value().reset();
  auto incompatibleTriple = host;
  llvm::Triple otherOS(host.triple);
  otherOS.setOS(otherOS.isOSWindows() ? llvm::Triple::Linux
                                      : llvm::Triple::Win32);
  otherOS.setObjectFormat(llvm::Triple::ELF);
  incompatibleTriple.triple = otherOS.str();
  EXPECT_FALSE(NativeHostModule::load(incompatibleTriple, entrypoint).ok());
  incompatibleTriple.triple.clear();
  EXPECT_FALSE(NativeHostModule::load(incompatibleTriple, entrypoint).ok());
  EXPECT_TRUE(NativeHostModule::load(host, entrypoint).ok());
  // ELF e_machine identifies the target architecture; an unknown machine
  // must be rejected before the object can be executed.
  if (host.bytes[0] == '\x7f' && host.bytes[1] == 'E') {
    auto incompatible = host;
    ASSERT_GT(incompatible.bytes.size(), 20u);
    incompatible.bytes[18] = 0;
    incompatible.bytes[19] = 0;
    EXPECT_FALSE(NativeHostModule::load(incompatible, entrypoint).ok());
    options.codegen.hostArch = HostArch::X86_64;
    options.codegen.hostOS = HostOS::Windows;
    auto windowsArtifact = compiler.compile(*module, options);
    ASSERT_TRUE(windowsArtifact.ok()) << windowsArtifact.status().message();
    if (!llvm::Triple(llvm::sys::getProcessTriple()).isOSWindows()) {
      EXPECT_FALSE(NativeHostModule::load(
                       (*windowsArtifact)->getHostModule(),
                       (*windowsArtifact)->getEntrypoints().front().name)
                       .ok());
    }
    const auto &bytes = (*windowsArtifact)->getHostModule().bytes;
    auto object =
        llvm::object::ObjectFile::createObjectFile(llvm::MemoryBufferRef(
            llvm::StringRef(bytes.data(), bytes.size()), "windows"));
    ASSERT_TRUE(static_cast<bool>(object))
        << llvm::toString(object.takeError());
    EXPECT_TRUE((*object)->isELF());
    EXPECT_EQ((*object)->getArch(), llvm::Triple::x86_64);
    // The object exports the launch entry, the generated check entry beside
    // it, the launch storage size, and nothing else.
    std::string entrySymbol = (llvm::Twine(TENSOR_IR_HOST_ENTRY_PREFIX) +
                               entrypoint + TENSOR_IR_ENTRY_SUFFIX)
                                  .str();
    std::string checkSymbol = (llvm::Twine(TENSOR_IR_CHECK_ENTRY_PREFIX) +
                               entrypoint + TENSOR_IR_ENTRY_SUFFIX)
                                  .str();
    for (auto symbol : (*object)->symbols()) {
      auto flags = symbol.getFlags();
      ASSERT_TRUE(static_cast<bool>(flags))
          << llvm::toString(flags.takeError());
      EXPECT_FALSE(*flags & llvm::object::SymbolRef::SF_Undefined);
      if (*flags & llvm::object::SymbolRef::SF_Global) {
        auto name = symbol.getName();
        ASSERT_TRUE(static_cast<bool>(name))
            << llvm::toString(name.takeError());
        EXPECT_TRUE(*name == entrySymbol || *name == checkSymbol ||
                    *name == TENSOR_IR_LAUNCH_STORAGE_SIZE_SYMBOL)
            << name->str();
      }
    }
    for (auto section : (*object)->sections()) {
      auto name = section.getName();
      ASSERT_TRUE(static_cast<bool>(name)) << llvm::toString(name.takeError());
      EXPECT_NE(*name, ".eh_frame");
    }
  }
  entrypoint = "missing_entry";
  EXPECT_FALSE(NativeHostModule::load(host, entrypoint).ok());
  host.bytes = {'b', 'a', 'd'};
  EXPECT_FALSE(NativeHostModule::load(host, entrypoint).ok());
}

TEST(NativeHostModuleTest, OneEntrypointDispatchesTwoKernelOrdinals) {
  mlir::DialectRegistry registry;
  registerDialects(registry);
  mlir::MLIRContext context(registry);
  auto module = mlir::parseSourceString<mlir::ModuleOp>(R"mlir(
    module {
      func.func @dispatch() {
        scf.forall (%x) in (2) {} {mapping = [#gpu.block<x>]}
        scf.forall (%x) in (4) {} {mapping = [#gpu.block<x>]}
        return
      }
    })mlir",
                                                        &context);
  ASSERT_TRUE(module);
  mlir::PassManager pm(&context);
  pm.addPass(createOutlineKernelPass());
  pm.addPass(createTensorToCudaTileConversionPass());
  buildHostToLLVMPipeline(pm);
  pm.addPass(createHostToObjectPass());
  ASSERT_TRUE(succeeded(pm.run(*module)));
  ModuleInfo info(*module);
  auto bytes = info.getNativeHostObject().tryGetAsArrayRef();
  ASSERT_TRUE(bytes);
  auto entries = info.getNativeEntrypoints();
  // The launch entry precedes its generated check entry.
  ASSERT_EQ(entries.size(), 2u);
  auto entry = mlir::cast<EntrypointMetadataAttr>(entries[0]);
  HostModule host{llvm::SmallVector<char, 0>(bytes->begin(), bytes->end()),
                  info.getNativeTriple().str()};
  // Without entrypoint metadata, the outlined wrapper symbol names the
  // entrypoint.
  EXPECT_EQ(entry.getName(), "tensor_ir_host_entry_dispatch_dispatch_v1");
  auto loaded = NativeHostModule::load(host, "dispatch_dispatch");
  ASSERT_TRUE(loaded.ok()) << loaded.status().message();
  LaunchStorageBuffer launchStorage(**loaded);
  std::vector<uint32_t> ordinals;
  TensorIRLaunchFnV1 launch = [](void *data, uint32_t ordinal,
                                 const TensorIRLaunchConfigV1 *config,
                                 void *const *) -> int32_t {
    auto &calls = *static_cast<std::vector<uint32_t> *>(data);
    calls.push_back(ordinal);
    EXPECT_EQ(config->grid[0], ordinal == 0 ? 2u : 4u);
    return 0;
  };
  EXPECT_EQ(
      (*loaded)->invoke(&ordinals, launch, {nullptr, 0}, launchStorage.get()),
      0);
  EXPECT_EQ(ordinals, (std::vector<uint32_t>{0, 1}));
}

TEST(NativeHostModuleTest, ZeroLaunchStorageSizeInBss) {
  mlir::DialectRegistry registry;
  registerDialects(registry);
  mlir::MLIRContext context(registry);
  // A mutable zero-initialized size lands in .bss, which has no contents.
  auto module = mlir::parseSourceString<mlir::ModuleOp>(R"mlir(
    module attributes {nv_tensor_ir.host_entrypoints = [
      #nv_tensor_ir.entrypoint_metadata<name = "tensor_ir_host_entry_noop_v1",
                                        signature = () -> ()>,
      #nv_tensor_ir.entrypoint_metadata<name = "tensor_ir_check_support_noop_v1",
                                        signature = () -> ()>]} {
      llvm.mlir.global external @tensor_ir_launch_storage_size_v1(0 : i64) : i64
      llvm.func @tensor_ir_host_entry_noop_v1(%runtime: !llvm.ptr,
                                              %args: !llvm.ptr,
                                              %count: i32) -> i32 {
        %zero = llvm.mlir.constant(0 : i32) : i32
        llvm.return %zero : i32
      }
      llvm.func @tensor_ir_check_support_noop_v1(%version: i32,
                                                 %args: !llvm.ptr,
                                                 %count: i32) -> !llvm.ptr {
        %null = llvm.mlir.zero : !llvm.ptr
        llvm.return %null : !llvm.ptr
      }
    })mlir",
                                                        &context);
  ASSERT_TRUE(module);
  mlir::PassManager pm(&context);
  pm.addPass(createHostToObjectPass());
  ASSERT_TRUE(succeeded(pm.run(*module)));
  ModuleInfo info(*module);
  auto bytes = info.getNativeHostObject().tryGetAsArrayRef();
  ASSERT_TRUE(bytes);
  HostModule host{llvm::SmallVector<char, 0>(bytes->begin(), bytes->end()),
                  info.getNativeTriple().str()};
  auto size = NativeHostModule::readLaunchStorageSize(host);
  ASSERT_TRUE(size.ok()) << size.status().message();
  EXPECT_EQ(*size, 0u);
  auto loaded = NativeHostModule::load(host, "noop");
  ASSERT_TRUE(loaded.ok()) << loaded.status().message();
  EXPECT_EQ((*loaded)->launchStorageSize(), 0u);
  TensorIRLaunchFnV1 launch = [](void *, uint32_t,
                                 const TensorIRLaunchConfigV1 *,
                                 void *const *) -> int32_t { return 1; };
  // Null storage is valid when the host code needs none.
  EXPECT_EQ((*loaded)->invoke(nullptr, launch, {nullptr, 0}, {}), 0);
}

INSTANTIATE_TEST_SUITE_P(
    CodegenStrategies, NativeHostStrategyTest,
    ::testing::Values(CudaTileCodegenStrategy::AffineMap,
                      CudaTileCodegenStrategy::LayoutPropagation));

TEST(NativeHostModuleTest, AffineMatmulUsesIndependentDimensionsAndStrides) {
  mlir::DialectRegistry registry;
  registerDialects(registry);
  mlir::MLIRContext context(registry);
  auto module = mlir::parseSourceString<mlir::ModuleOp>(R"mlir(
    nv_tensor_ir.graph @matmul(
        %a: tensor<?x?xf16> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, 1]>},
        %b: tensor<?x?xf16> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, 1]>})
        -> (tensor<?x?xf16> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, 1]>}) {
      %result = "nv_tensor_ir.matmul"(%a, %b)
          : (tensor<?x?xf16>, tensor<?x?xf16>) -> tensor<?x?xf16>
      results %result : tensor<?x?xf16>
    })mlir",
                                                        &context);
  ASSERT_TRUE(module);
  CompilerInvocation options;
  options.deviceTarget.kernelTarget = "sm_100";
  options.cudaTile.codegenStrategy = CudaTileCodegenStrategy::AffineMap;
  options.codegen.tileSize = {8, 16, 8};
  backend::cuda_tile::CudaTileCompiler compiler;
  auto artifact = compiler.compile(*module, options);
  ASSERT_TRUE(artifact.ok()) << artifact.status().message();
  auto loaded = NativeHostModule::load((*artifact)->getHostModule(),
                                       (*artifact)->getEntrypoints()[0].name);
  ASSERT_TRUE(loaded.ok()) << loaded.status().message();
  LaunchStorageBuffer launchStorage(**loaded);
  int storage[3];
  int64_t shapes[3][2] = {{19, 13}, {13, 35}, {19, 35}};
  int64_t strides[3][2] = {{17, 1}, {43, 1}, {41, 1}};
  Any args[] = {
      makeTensorArg(storage, 2, shapes[0], strides[0], ElementType::F16),
      makeTensorArg(storage + 1, 2, shapes[1], strides[1], ElementType::F16),
      makeTensorArg(storage + 2, 2, shapes[2], strides[2], ElementType::F16)};
  struct Recording {
    int calls = 0;
    int *storage;
  } recording{0, storage};
  TensorIRLaunchFnV1 launch = [](void *data, uint32_t ordinal,
                                 const TensorIRLaunchConfigV1 *config,
                                 void *const *params) -> int32_t {
    auto &record = *static_cast<Recording *>(data);
    ++record.calls;
    EXPECT_EQ(ordinal, 0u);
    EXPECT_EQ(config->grid[0], 9u);
    const int32_t expected[][3] = {{19, 13, 17}, {13, 35, 43}, {19, 35, 41}};
    for (int tensor = 0; tensor < 3; ++tensor) {
      EXPECT_EQ(*static_cast<void **>(params[4 * tensor]),
                record.storage + tensor);
      for (int field = 0; field < 3; ++field) {
        EXPECT_EQ(*static_cast<int32_t *>(params[4 * tensor + field + 1]),
                  expected[tensor][field]);
      }
    }
    return 0;
  };
  EXPECT_EQ(
      (*loaded)->invoke(&recording, launch, {args, 3}, launchStorage.get()), 0);
  EXPECT_EQ(recording.calls, 1);
}

TEST(NativeHostModuleTest, AffineGridOverflowDoesNotInvokeCallback) {
  mlir::DialectRegistry registry;
  registerDialects(registry);
  mlir::MLIRContext context(registry);
  auto module = mlir::parseSourceString<mlir::ModuleOp>(R"mlir(
    nv_tensor_ir.graph @copy(%input: tensor<?x?x?xf32>) -> tensor<?x?x?xf32> {
      results %input : tensor<?x?x?xf32>
    })mlir",
                                                        &context);
  ASSERT_TRUE(module);
  CompilerInvocation options;
  options.deviceTarget.kernelTarget = "sm_100";
  options.cudaTile.codegenStrategy = CudaTileCodegenStrategy::AffineMap;
  options.codegen.tileSize = {1, 1, 1};
  backend::cuda_tile::CudaTileCompiler compiler;
  auto artifact = compiler.compile(*module, options);
  ASSERT_TRUE(artifact.ok()) << artifact.status().message();
  auto loaded = NativeHostModule::load((*artifact)->getHostModule(),
                                       (*artifact)->getEntrypoints()[0].name);
  ASSERT_TRUE(loaded.ok());
  LaunchStorageBuffer launchStorage(**loaded);
  int storage[2];
  int64_t shape[] = {1 << 22, 1 << 22, 1 << 22};
  Any args[] = {
      makeTensorArg(storage, 3, shape, nullptr, ElementType::F32),
      makeTensorArg(storage + 1, 3, shape, nullptr, ElementType::F32)};
  int calls = 0;
  TensorIRLaunchFnV1 launch = [](void *data, uint32_t,
                                 const TensorIRLaunchConfigV1 *,
                                 void *const *) -> int32_t {
    ++*static_cast<int *>(data);
    return 0;
  };
  EXPECT_EQ((*loaded)->invoke(&calls, launch, {args, 2}, launchStorage.get()),
            -5);
  EXPECT_EQ(calls, 0);
}

TEST(RuntimeExecutableTest, CreateRejectsNullArtifact) {
  auto kernel = RuntimeExecutable::create(nullptr);
  ASSERT_FALSE(kernel.ok());
  EXPECT_EQ(kernel.status().code(), StatusCode::kInvalidArgument);
}

TEST(RuntimeExecutableTest, NativeEntrypointsDoNotIndexKernels) {
  for (auto counts : {std::pair<size_t, size_t>{1, 2}, {2, 1}}) {
    std::vector<Kernel> kernels;
    std::vector<Entrypoint> entries;
    for (size_t i = 0; i < counts.first; ++i) {
      kernels.push_back({"kernel_" + std::to_string(i), false, std::nullopt});
    }
    for (size_t i = 0; i < counts.second; ++i) {
      entries.push_back({"entry_" + std::to_string(i), {}});
    }
    auto artifact = TensorIRArtifact::create(
        "native", Cubin{{'c', '\0'}}, SmTarget::sm100a(), std::move(kernels),
        std::move(entries), HostModule{{'o'}, "x86_64-unknown-linux-gnu"});
    ASSERT_TRUE(artifact.ok()) << artifact.status().message();
    std::shared_ptr<const TensorIRArtifact> shared = std::move(*artifact);

    auto unknown = RuntimeExecutable::create(shared, "kernel_0");
    ASSERT_FALSE(unknown.ok());
    EXPECT_EQ(unknown.status().code(), StatusCode::kInvalidArgument);
    if (counts.second > 1) {
      auto ambiguous = RuntimeExecutable::create(shared);
      ASSERT_FALSE(ambiguous.ok());
      EXPECT_EQ(ambiguous.status().code(), StatusCode::kInvalidArgument);
      EXPECT_NE(ambiguous.status().message().find("entry_0, entry_1"),
                std::string::npos);
    }
  }
}

TEST(RuntimeExecutableTest, UnloadAcceptsNull) {
  EXPECT_TRUE(RuntimeExecutable::unload(nullptr).ok());
}
