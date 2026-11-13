// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Options/BytecodeVersionOptions.h"
#include "tensor_ir/Options/Options.h" // IWYU pragma: keep
#include "tensor_ir/Options/OptionsCLDetail.h"

#include "mlir/IR/BuiltinTypeInterfaces.h"

#include "cuda_tile/Bytecode/Common/Version.h"
#include "gtest/gtest.h"
#include <string>
#include <type_traits>
#include <vector>

using namespace mlir::nv_tensor_ir;
using backend::cuda_tile::resolveBytecodeVersion;
using mlir::cuda_tile::BytecodeVersion;

static_assert(opt_detail::kDynamicExtent == mlir::ShapedType::kDynamic,
              "dynamic extent must match MLIR");

CompilerInvocation parseOptions(llvm::StringRef text) {
  CompilerInvocation options;
  EXPECT_TRUE(succeeded(options.parseFromString(text))) << text.str();
  return options;
}

void expectRoundTrip(const CompilerInvocation &expected) {
  CompilerInvocation actual = parseOptions(expected.toString());
  EXPECT_EQ(actual, expected);
}

TEST(ListOption, ParsesAndRoundTripsValues) {
  CompilerInvocation opts = parseOptions("tile-size=128x64");
  EXPECT_EQ(opts.codegen.tileSize, std::vector<int32_t>({128, 64}));
  expectRoundTrip(opts);

  opts = parseOptions("tile-size=128,64");
  EXPECT_EQ(opts.codegen.tileSize, std::vector<int32_t>({128, 64}));
  expectRoundTrip(opts);

  EXPECT_TRUE(failed(opts.parseFromString("tile-size=128x64,32")));
}

TEST(ShapeOption, CommandLineValueReplacesTheDefault) {
  std::vector<int64_t> out = {99};
  opt_detail::parseShapeOrFatal(out, "1x?x3", "problem-shape");
  EXPECT_EQ(out, std::vector<int64_t>({1, mlir::ShapedType::kDynamic, 3}));
}

TEST(BytecodeVersionOptions, ResolvesAliasesAndVersions) {
  EXPECT_EQ(CudaTileOptions{}.bytecodeVersion, "default");
  auto defaultVersion = resolveBytecodeVersion("default");
  ASSERT_TRUE(defaultVersion.ok());
  auto minimum = BytecodeVersion::fromVersion(13, 4, 0);
  ASSERT_TRUE(minimum);
  EXPECT_EQ(*defaultVersion,
            BytecodeVersion::kCurrentCompatibilityVersion < *minimum
                ? *minimum
                : BytecodeVersion::kCurrentCompatibilityVersion);

  for (const auto &[spelling, expected] :
       {std::pair{"current", BytecodeVersion::kCurrentVersion},
        std::pair{"compatibility",
                  BytecodeVersion::kCurrentCompatibilityVersion}}) {
    auto version = resolveBytecodeVersion(spelling);
    ASSERT_TRUE(version.ok()) << spelling;
    EXPECT_EQ(*version, expected) << spelling;
  }
  auto version = resolveBytecodeVersion("13.3");
  ASSERT_TRUE(version.ok());
  EXPECT_EQ(version->toString(), "13.3");
  CompilerInvocation opts;
  ASSERT_TRUE(succeeded(opts.parseFromString("bytecode-version=current")));
  version = resolveBytecodeVersion(opts.cudaTile.bytecodeVersion);
  ASSERT_TRUE(version.ok());
  EXPECT_EQ(*version, BytecodeVersion::kCurrentVersion);
}

TEST(BytecodeVersionOptions, RejectsBadVersions) {
  for (llvm::StringRef spelling :
       {"13", "13.3.1.2", "", "13.", ".3", "13..3", "13.-3", "13.0x3",
        "13.3rc1", "13.99999999999999999999"}) {
    StatusOr<BytecodeVersion> version = resolveBytecodeVersion(spelling);
    EXPECT_FALSE(version.ok()) << spelling.str();
    EXPECT_EQ(version.status().code(), StatusCode::kInvalidArgument);
  }

  CompilerInvocation opts;
  opts.cudaTile.bytecodeVersion = "not-a-version";
  Status status = backend::cuda_tile::verifyCudaTileOptions(opts.cudaTile);
  ASSERT_FALSE(status.ok());
  EXPECT_NE(status.message().find("bytecode-version"), std::string::npos);
  ASSERT_TRUE(succeeded(opts.parseFromString("bytecode-version=13.3rc1")));
  auto error = opts.cudaTile.validate();
  ASSERT_TRUE(error);
  EXPECT_NE(error->find("bytecode-version"), std::string::npos);
}

TEST(DeviceTarget, ConvertsBetweenStoredAndTypedTargets) {
  CompilerInvocation options;
  EXPECT_EQ(options.deviceTarget.kernelTarget, "sm_100f");
  auto target = options.getKernelSmTarget();
  ASSERT_TRUE(succeeded(target));
  EXPECT_EQ(target->getComputeCapabilityVersion(), 100);
  EXPECT_EQ(target->getPortability(), ArchPortability::family_portable);

  target = SmTarget::fromCc(90, ArchPortability::arch_conditional);
  ASSERT_TRUE(succeeded(target));
  options.setKernelSmTarget(*target);
  EXPECT_EQ(options.deviceTarget.kernelTarget, "sm_90a");
  auto roundTripped = options.getKernelSmTarget();
  ASSERT_TRUE(succeeded(roundTripped));
  EXPECT_EQ(roundTripped->toString(), target->toString());
  options.deviceTarget.kernelTarget = "sm_999";
  EXPECT_TRUE(failed(options.getKernelSmTarget()));
  Status status = options.validate();
  EXPECT_FALSE(status.ok());
  EXPECT_EQ(status.message(), "Invalid target SM 'sm_999'");
}

TEST(DeviceTarget, ResolvesAndValidatesCodegenComputeCapability) {
  CompilerInvocation options;

  auto codegenTarget = options.getCodegenComputeCapability();
  ASSERT_TRUE(succeeded(codegenTarget));
  EXPECT_EQ(*codegenTarget, ComputeCapability::Sm100);

  const std::string implicitTargetSuffix = options.toShaderNameSuffix();
  options.deviceTarget.codegenTarget = 100;
  EXPECT_EQ(options.toShaderNameSuffix(), implicitTargetSuffix);

  options.deviceTarget.codegenTarget = 103;
  codegenTarget = options.getCodegenComputeCapability();
  ASSERT_TRUE(succeeded(codegenTarget));
  EXPECT_EQ(*codegenTarget, ComputeCapability::Sm103);
  EXPECT_TRUE(options.validate().ok());

  options.deviceTarget.kernelTarget = "sm_100a";
  EXPECT_TRUE(failed(options.getCodegenComputeCapability()));
  EXPECT_FALSE(options.validate().ok());
}

TEST(CompilerInvocation, PrintsParsesAndValidates) {
  auto options = parseOptions(
      "cuda-toolkit-path=/toolkit tileiras-path=/custom/bin/tileiras");
  EXPECT_EQ(options.codegen.cudaToolkitPath, "/toolkit");
  EXPECT_EQ(options.codegen.tileirasPath, "/custom/bin/tileiras");
  options.deviceTarget.kernelTarget = "sm_100f";
  options.debug.printIRTreeDir = "directory with spaces and \\\"quotes\\\"";
  options.debug.reproducerDir = "reproducer directory";
  options.codegen.ctaCount = 2;
  options.codegen.compilerBackend = CompilerBackend::CudaTile;
  expectRoundTrip(options);

  options.codegen.ctaCount = 0;
  EXPECT_FALSE(options.validate().ok());
}

TEST(CompilerInvocation, ParsingIsAtomic) {
  CompilerInvocation options;
  CompilerInvocation original = options;
  EXPECT_TRUE(failed(options.parseFromString(
      "kernel-target=sm_90a print-ir-after-all=invalid")));
  EXPECT_EQ(options, original);
}

TEST(CompilerInvocation, RejectsNegativeSmCount) {
  CompilerInvocation options;
  options.cudaTile.smCount = -1;
  EXPECT_FALSE(options.validate().ok());
}

TEST(CompilerInvocation, ShaderNameSuffixIgnoresDebugAndRemarks) {
  CompilerInvocation options;
  const std::string expected = options.toShaderNameSuffix();
  EXPECT_EQ(expected, options.toShaderNameSuffix());
  EXPECT_EQ(expected.size(), std::string("sm_100f_opts_").size() + 16);
  EXPECT_EQ(
      expected.find_first_not_of(
          "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_"),
      std::string::npos);

  options.debug.enableTiming = true;
  options.debug.printIRAfterAll = true;
  EXPECT_EQ(expected, options.toShaderNameSuffix());
  options.optimizationRemarks.remarksFilter = RemarkCategory::Memory;
  options.optimizationRemarks.remarksOutputFile = "remarks.yaml";
  EXPECT_EQ(expected, options.toShaderNameSuffix());

  options.deviceTarget.kernelTarget = "sm_90a";
  EXPECT_NE(expected, options.toShaderNameSuffix());
  options = CompilerInvocation();
  options.codegen.compilerBackend = CompilerBackend::CudaTile;
  EXPECT_NE(expected, options.toShaderNameSuffix());
  options = CompilerInvocation();
  options.codegen.ctaCount++;
  EXPECT_NE(expected, options.toShaderNameSuffix());
  options = CompilerInvocation();
  options.cudaTile.occupancy++;
  EXPECT_NE(expected, options.toShaderNameSuffix());
}

TEST(HostOptions, ParseAndRoundTrip) {
  EXPECT_EQ(CodegenOptions{}.hostTarget, HostTarget::Auto);
  EXPECT_EQ(CodegenOptions{}.hostArch, HostArch::Native);
  EXPECT_EQ(CodegenOptions{}.hostOS, HostOS::Linux);
  auto options =
      parseOptions("host-target=native host-arch=aarch64 host-os=windows");
  EXPECT_EQ(options.codegen.hostTarget, HostTarget::Native);
  EXPECT_EQ(options.codegen.hostArch, HostArch::AArch64);
  EXPECT_EQ(options.codegen.hostOS, HostOS::Windows);
  expectRoundTrip(options);
  options = parseOptions("host-target=auto");
  EXPECT_EQ(options.codegen.hostTarget, HostTarget::Auto);
  expectRoundTrip(options);
  for (const char *invalid :
       {"host-target=jit", "host-arch=x86", "host-os=darwin"}) {
    EXPECT_TRUE(failed(options.parseFromString(invalid))) << invalid;
  }
}

TEST(HostOptions, ResolveAutomaticTarget) {
  CompilerInvocation options;
  EXPECT_EQ(options.getEffectiveHostTarget(), HostTarget::Native);
  options.codegen.compilerBackend = CompilerBackend::CudaTile;
  EXPECT_EQ(options.getEffectiveHostTarget(), HostTarget::Native);
  options.codegen.hostTarget = HostTarget::Interpreter;
  EXPECT_EQ(options.getEffectiveHostTarget(), HostTarget::Interpreter);
  options.codegen.hostTarget = HostTarget::Auto;
  options.cudaTile.codegenStrategy = CudaTileCodegenStrategy::AffineMap;
  EXPECT_TRUE(options.validate().ok());
  EXPECT_EQ(options.getEffectiveHostTarget(), HostTarget::Interpreter);
  // Explicit requests are preserved for validation to reject.
  options.codegen.hostTarget = HostTarget::Native;
  EXPECT_EQ(options.getEffectiveHostTarget(), HostTarget::Native);
}

TEST(HostOptions, NativeRequiresOssCudaTileLayoutPropagation) {
  CompilerInvocation options;
  options.codegen.hostTarget = HostTarget::Native;
  EXPECT_TRUE(options.validate().ok()); // Auto selects CUDA Tile.
  options.codegen.compilerBackend = CompilerBackend::CudaTile;
  EXPECT_TRUE(options.validate().ok());
  options.cudaTile.codegenStrategy = CudaTileCodegenStrategy::AffineMap;
  EXPECT_FALSE(options.validate().ok());
  options.codegen.hostTarget = HostTarget::Interpreter;
  EXPECT_TRUE(options.validate().ok());
}

TEST(HostOptions, AffectsCacheKey) {
  CompilerInvocation options;
  const std::string defaultSuffix = options.toShaderNameSuffix();
  options.codegen.hostTarget = HostTarget::Native;
  EXPECT_NE(options.toShaderNameSuffix(), defaultSuffix);
  const std::string nativeSuffix = options.toShaderNameSuffix();
  options.codegen.hostTarget = HostTarget::Interpreter;
  EXPECT_NE(options.toShaderNameSuffix(), defaultSuffix);
  EXPECT_NE(options.toShaderNameSuffix(), nativeSuffix);
  options.codegen.hostTarget = HostTarget::Native;
  for (HostArch arch : {HostArch::X86_64, HostArch::AArch64}) {
    for (HostOS os : {HostOS::Linux, HostOS::Windows}) {
      options.codegen.hostArch = arch;
      options.codegen.hostOS = os;
      auto interpreterOptions = options;
      interpreterOptions.codegen.hostTarget = HostTarget::Interpreter;
      if (arch != HostArch::X86_64 || os != HostOS::Linux) {
        EXPECT_NE(interpreterOptions.toShaderNameSuffix(), defaultSuffix);
      }
    }
  }
}

TEST(EnumOptions, ComponentValidationRejectsInvalidValues) {
  auto expectInvalid = [](auto component, auto member, const char *option) {
    using Enum = std::decay_t<decltype(component.*member)>;
    EXPECT_FALSE(component.validate());
    for (int value : {-1, 42}) {
      component.*member = static_cast<Enum>(value);
      auto error = component.validate();
      ASSERT_TRUE(error) << option;
      EXPECT_NE(error->find(option), std::string::npos);
      EXPECT_NE(error->find(std::to_string(value)), std::string::npos);
    }
  };
  expectInvalid(CodegenOptions{}, &CodegenOptions::compilerBackend,
                "compiler-backend");
  expectInvalid(CodegenOptions{}, &CodegenOptions::hostTarget, "host-target");
  expectInvalid(CodegenOptions{}, &CodegenOptions::hostArch, "host-arch");
  expectInvalid(CodegenOptions{}, &CodegenOptions::hostOS, "host-os");
  expectInvalid(CudaTileOptions{}, &CudaTileOptions::codegenStrategy,
                "codegen-strategy");
  expectInvalid(CudaTileOptions{}, &CudaTileOptions::artifactKind,
                "artifact-kind");
  expectInvalid(CudaTileOptions{}, &CudaTileOptions::persistenceMode,
                "persistence-mode");
}

TEST(RemarkOptions, ResolvesInheritanceAndExplicitNone) {
  using Category = RemarkCategory;
  for (const auto &[text, expected] : {
           std::pair{"", std::array{Category::None, Category::None,
                                    Category::None, Category::None}},
           {"remarks=all remarks-missed=none remarks-passed=inherit",
            {Category::All, Category::None, Category::All, Category::All}},
           {"remarks=all remarks-passed=none remarks-missed=none "
            "remarks-failed=none remarks-analysis=none",
            {Category::None, Category::None, Category::None, Category::None}},
       }) {
    auto options = parseOptions(text);
    auto filters = resolveRemarkFilters(options.optimizationRemarks);
    ASSERT_TRUE(filters.ok());
    EXPECT_EQ(filters->categories, expected) << text;
    expectRoundTrip(options);
  }
}

TEST(RemarkOptions, RejectsInvalidCategories) {
  auto options = parseOptions("remarks=memory");
  CompilerInvocation before = options;
  for (auto category : {"memory.*", ".*", "typo", "MEMORY", "Inherit"}) {
    EXPECT_TRUE(failed(options.parseFromString("remarks=all remarks-analysis=" +
                                               std::string(category))));
    EXPECT_EQ(options, before);
  }
  options.optimizationRemarks.remarksFilter = RemarkCategory::Inherit;
  EXPECT_FALSE(options.validate().ok());
}
