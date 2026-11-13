// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Artifact/TensorIRArtifactCodec.h"

#include "mlir-c/Support.h"

#include "llvm/ADT/StringRef.h"

#include "gtest/gtest.h"
#include "tensor_ir-c/TensorIR.h"
#include <string>

namespace {

class CompilerInvocationCAPITest : public ::testing::Test {
protected:
  void SetUp() override {
    context = mlirContextCreate();
    location = mlirLocationUnknownGet(context);
    module = mlirModuleCreateEmpty(location);
    invocation = mlirTensorIRCompilerInvocationCreate();
  }

  void TearDown() override {
    mlirTensorIRCompilerInvocationDestroy(invocation);
    mlirModuleDestroy(module);
    mlirContextDestroy(context);
  }

  static void appendString(MlirStringRef value, void *userData) {
    static_cast<std::string *>(userData)->append(value.data, value.length);
  }

  MlirLogicalResult setFromString(llvm::StringRef options) {
    return mlirTensorIRCompilerInvocationSetFromString(
        invocation, mlirStringRefCreate(options.data(), options.size()));
  }

  std::string calculateCacheKey() {
    std::string key;
    std::string error;
    EXPECT_TRUE(mlirLogicalResultIsSuccess(mlirTensorIRCalculateCacheKey(
        module, invocation, appendString, &key, appendString, &error)))
        << error;
    return key;
  }

  MlirContext context;
  MlirLocation location;
  MlirModule module;
  MlirTensorIRCompilerInvocation invocation;
};

TEST_F(CompilerInvocationCAPITest, ParsesE8M0AndFP4Spellings) {
  MlirTensorIRElementType parsed = MlirTensorIRElementTypeBool;
  std::string error;
  EXPECT_TRUE(mlirLogicalResultIsSuccess(mlirTensorIRElementTypeFromSpelling(
      mlirStringRefCreateFromCString("f8E8M0FNU"), &parsed, appendString,
      &error)))
      << error;
  EXPECT_EQ(parsed, MlirTensorIRElementTypeF8E8M0FNU);

  EXPECT_TRUE(mlirLogicalResultIsSuccess(mlirTensorIRElementTypeFromSpelling(
      mlirStringRefCreateFromCString("f4E2M1FN"), &parsed, appendString,
      &error)))
      << error;
  EXPECT_EQ(parsed, MlirTensorIRElementTypeF4E2M1FN);
}

TEST_F(CompilerInvocationCAPITest, AutomaticHostTarget) {
  EXPECT_EQ(mlirTensorIRCompilerInvocationGetHostTarget(invocation),
            MlirTensorIRCodegenHostTargetAuto);
  for (auto target : {MlirTensorIRCodegenHostTargetNative,
                      MlirTensorIRCodegenHostTargetInterpreter,
                      MlirTensorIRCodegenHostTargetAuto}) {
    mlirTensorIRCompilerInvocationSetHostTarget(invocation, target);
    EXPECT_EQ(mlirTensorIRCompilerInvocationGetHostTarget(invocation), target);
  }
  ASSERT_TRUE(mlirLogicalResultIsSuccess(setFromString("host-target=auto")));
  EXPECT_EQ(mlirTensorIRCompilerInvocationGetHostTarget(invocation),
            MlirTensorIRCodegenHostTargetAuto);
}

TEST_F(CompilerInvocationCAPITest, RejectsUnknownOptions) {
  MlirStringRef options = mlirStringRefCreate("typo=1", 6);

  EXPECT_TRUE(mlirLogicalResultIsFailure(
      mlirTensorIRCompilerInvocationSetFromString(invocation, options)));
}

/// A failed target update preserves both the chip and its portability.
TEST_F(CompilerInvocationCAPITest, InvalidKernelTargetPreservesPreviousTarget) {
  ASSERT_TRUE(
      mlirLogicalResultIsSuccess(mlirTensorIRCompilerInvocationSetKernelTarget(
          invocation, 100, MlirTensorIRArchPortabilityFamilyPortable)));

  EXPECT_TRUE(
      mlirLogicalResultIsFailure(mlirTensorIRCompilerInvocationSetKernelTarget(
          invocation, 999, MlirTensorIRArchPortabilityArchConditional)));
  EXPECT_EQ(
      mlirTensorIRCompilerInvocationGetKernelComputeCapability(invocation),
      100);
  EXPECT_EQ(mlirTensorIRCompilerInvocationGetKernelArchPortability(invocation),
            MlirTensorIRArchPortabilityFamilyPortable);
}

/// Tile sizes are copied rather than borrowing the caller's mutable array.
TEST_F(CompilerInvocationCAPITest, TileSizesOwnTheirInputStorage) {
  int32_t sizes[] = {8, 16};
  mlirTensorIRCompilerInvocationSetTileSizes(invocation, sizes, 2);
  sizes[0] = 64;

  size_t count = 0;
  const int32_t *stored =
      mlirTensorIRCompilerInvocationGetTileSizes(invocation, &count);
  ASSERT_EQ(count, 2u);
  ASSERT_NE(stored, nullptr);
  EXPECT_EQ(stored[0], 8);
  EXPECT_EQ(stored[1], 16);
}

/// Validation can report failure without an optional diagnostic callback.
TEST_F(CompilerInvocationCAPITest,
       ValidationFailureDoesNotRequireErrorCallback) {
  mlirTensorIRCompilerInvocationSetCtaCount(invocation, 0);
  EXPECT_TRUE(mlirLogicalResultIsFailure(
      mlirTensorIRCompilerInvocationValidate(invocation, nullptr, nullptr)));
}

/// A missing invocation reports an error without producing a cache key.
TEST_F(CompilerInvocationCAPITest, CacheKeyRejectsNullInvocation) {
  std::string key;
  std::string error;
  EXPECT_TRUE(mlirLogicalResultIsFailure(mlirTensorIRCalculateCacheKey(
      module, {nullptr}, appendString, &key, appendString, &error)));
  EXPECT_TRUE(key.empty());
  EXPECT_NE(error.find("invocation must not be null"), std::string::npos);
}

/// Cache-key calculation diagnoses a missing result sink.
TEST_F(CompilerInvocationCAPITest, CacheKeyRequiresResultCallback) {
  std::string error;
  EXPECT_TRUE(mlirLogicalResultIsFailure(mlirTensorIRCalculateCacheKey(
      module, invocation, nullptr, nullptr, appendString, &error)));
  EXPECT_NE(error.find("keyCallback must not be null"), std::string::npos);
}

/// Compilation rejects a missing invocation without returning an artifact.
TEST_F(CompilerInvocationCAPITest, CompileRejectsNullInvocation) {
  std::string error;
  MlirTensorIRArtifact artifact =
      mlirTensorIRArtifactCompile(module, {nullptr}, appendString, &error);
  EXPECT_EQ(artifact.ptr, nullptr);
  EXPECT_NE(error.find("compiler invocation is null"), std::string::npos);
  mlirTensorIRArtifactDestroy(artifact);
}

/// Unsupported bytecode versions produce no text; the callback is optional.
TEST_F(CompilerInvocationCAPITest,
       BytecodeFormattingIgnoresUnsupportedVersion) {
  MlirTensorIRBytecodeVersion unsupported = {255, 254, 65535};
  std::string formatted;
  mlirTensorIRFormatBytecodeVersion(unsupported, appendString, &formatted);
  EXPECT_TRUE(formatted.empty());
  // The public API also permits omitting the output callback.
  mlirTensorIRFormatBytecodeVersion(mlirTensorIRGetCurrentBytecodeVersion(),
                                    nullptr, nullptr);
}

TEST_F(CompilerInvocationCAPITest, CanCompileRejectsNullModule) {
  bool canCompile = false;
  std::string error;
  EXPECT_TRUE(mlirLogicalResultIsFailure(mlirTensorIRCanCompile(
      {nullptr}, invocation, &canCompile, appendString, &error)));
  EXPECT_NE(error.find("module must not be null"), std::string::npos);
}

TEST_F(CompilerInvocationCAPITest, CompileRejectsNullModule) {
  std::string error;
  MlirTensorIRArtifact artifact =
      mlirTensorIRArtifactCompile({nullptr}, invocation, appendString, &error);
  EXPECT_EQ(artifact.ptr, nullptr);
  EXPECT_NE(error.find("module must not be null"), std::string::npos);
  mlirTensorIRArtifactDestroy(artifact);
}

TEST_F(CompilerInvocationCAPITest, ArtifactWithoutDeviceImageReturnsNoBytes) {
  auto metadata = tensor_ir::rt::KernelMetadata::create({});
  ASSERT_TRUE(metadata.ok());
  auto source = tensor_ir::rt::TensorIRArtifact::create(
      "noop", "", std::nullopt, mlir::nv_tensor_ir::SmTarget::sm100a(),
      *metadata, std::nullopt);
  ASSERT_TRUE(source.ok()) << source.status().message();
  auto serialized = tensor_ir::rt::serializeArtifact(**source);
  ASSERT_TRUE(serialized.ok()) << serialized.status().message();
  std::string error;
  MlirTensorIRArtifact artifact = mlirTensorIRArtifactDeserialize(
      mlirStringRefCreate((*serialized)->getBufferStart(),
                          (*serialized)->getBufferSize()),
      appendString, &error);
  ASSERT_NE(artifact.ptr, nullptr) << error;

  auto countCalls = [](MlirStringRef, void *userData) {
    ++*static_cast<int *>(userData);
  };
  int byteCallbacks = 0;
  int errorCallbacks = 0;
  EXPECT_TRUE(mlirLogicalResultIsFailure(mlirTensorIRArtifactGetBytecode(
      artifact, countCalls, &byteCallbacks, countCalls, &errorCallbacks)));
  EXPECT_EQ(byteCallbacks, 0);
  EXPECT_EQ(errorCallbacks, 0);
  mlirTensorIRArtifactDestroy(artifact);
}

TEST_F(CompilerInvocationCAPITest, ClearsTileSizesWithNullEmptyInput) {
  int32_t tileSize = 128;
  mlirTensorIRCompilerInvocationSetTileSizes(invocation, &tileSize, 1);

  size_t numSizes = 0;
  ASSERT_NE(mlirTensorIRCompilerInvocationGetTileSizes(invocation, &numSizes),
            nullptr);
  ASSERT_EQ(numSizes, 1u);

  mlirTensorIRCompilerInvocationSetTileSizes(invocation, nullptr, 0);
  EXPECT_EQ(mlirTensorIRCompilerInvocationGetTileSizes(invocation, &numSizes),
            nullptr);
  EXPECT_EQ(numSizes, 0u);
}

TEST_F(CompilerInvocationCAPITest,
       RetainsUnsupportedBytecodeVersionForValidation) {
  MlirTensorIRBytecodeVersion unsupported = {255, 254, 65535};

  mlirTensorIRCompilerInvocationSetBytecodeVersion(invocation, unsupported);

  MlirTensorIRBytecodeVersion stored =
      mlirTensorIRCompilerInvocationGetBytecodeVersion(invocation);
  EXPECT_EQ(stored.major, unsupported.major);
  EXPECT_EQ(stored.minor, unsupported.minor);
  EXPECT_EQ(stored.tag, unsupported.tag);

  std::string printed;
  mlirTensorIRCompilerInvocationPrint(invocation, appendString, &printed);
  EXPECT_NE(printed.find("bytecode-version=255.254.65535"), std::string::npos);

  std::string error;
  EXPECT_TRUE(mlirLogicalResultIsFailure(mlirTensorIRCompilerInvocationValidate(
      invocation, appendString, &error)));
  EXPECT_NE(error.find("bytecode-version"), std::string::npos);
}

TEST_F(CompilerInvocationCAPITest, ReturnsZeroForMalformedBytecodeVersion) {
  ASSERT_TRUE(mlirLogicalResultIsSuccess(
      setFromString("bytecode-version=not-a-version")));

  MlirTensorIRBytecodeVersion stored =
      mlirTensorIRCompilerInvocationGetBytecodeVersion(invocation);
  EXPECT_EQ(stored.major, 0);
  EXPECT_EQ(stored.minor, 0);
  EXPECT_EQ(stored.tag, 0);
}

TEST_F(CompilerInvocationCAPITest, ValidatesBeforeCalculatingCacheKey) {
  mlirTensorIRCompilerInvocationSetCtaCount(invocation, 0);

  std::string key = "key callback was not called";
  std::string error;
  EXPECT_TRUE(mlirLogicalResultIsFailure(mlirTensorIRCalculateCacheKey(
      module, invocation, appendString, &key, appendString, &error)));
  EXPECT_EQ(key, "key callback was not called");
  EXPECT_NE(error.find("cta-count"), std::string::npos);
}

TEST_F(CompilerInvocationCAPITest, CacheKeyIgnoresDebugOptions) {
  std::string baseline = calculateCacheKey();
  ASSERT_TRUE(mlirLogicalResultIsSuccess(setFromString("timing=true")));
  EXPECT_EQ(calculateCacheKey(), baseline);
  ASSERT_TRUE(
      mlirLogicalResultIsSuccess(setFromString("print-ir-after-all=true")));
  EXPECT_EQ(calculateCacheKey(), baseline);
  ASSERT_TRUE(mlirLogicalResultIsSuccess(setFromString("dump-ir=debug.mlir")));
  EXPECT_EQ(calculateCacheKey(), baseline);

  ASSERT_TRUE(mlirLogicalResultIsSuccess(setFromString("cta-count=2")));
  EXPECT_NE(calculateCacheKey(), baseline);
}

TEST_F(CompilerInvocationCAPITest,
       ValidatesEnumValuesSetThroughTypedAccessors) {
  mlirTensorIRCompilerInvocationSetHostArch(
      invocation, static_cast<MlirTensorIRCodegenHostArch>(42));
  std::string error;
  EXPECT_TRUE(mlirLogicalResultIsFailure(mlirTensorIRCompilerInvocationValidate(
      invocation, appendString, &error)));
  EXPECT_NE(error.find("host-arch"), std::string::npos);
  EXPECT_NE(error.find("42"), std::string::npos);
  mlirTensorIRCompilerInvocationSetHostArch(invocation,
                                            MlirTensorIRCodegenHostArchAArch64);
  EXPECT_TRUE(mlirLogicalResultIsSuccess(mlirTensorIRCompilerInvocationValidate(
      invocation, appendString, &error)));

  mlirTensorIRCompilerInvocationSetRemarksFilter(
      invocation,
      static_cast<MlirTensorIROptimizationRemarkRemarkCategory>(42));
  error.clear();
  EXPECT_TRUE(mlirLogicalResultIsFailure(mlirTensorIRCompilerInvocationValidate(
      invocation, appendString, &error)));
  EXPECT_NE(error.find("remarks"), std::string::npos);
  EXPECT_NE(error.find("42"), std::string::npos);
}

} // namespace

TEST_F(CompilerInvocationCAPITest, RemarkFiltersAndCacheKey) {
  std::string key = calculateCacheKey();
  mlirTensorIRCompilerInvocationSetRemarksPassedFilter(
      invocation, MlirTensorIROptimizationRemarkRemarkCategoryMemory);
  EXPECT_EQ(mlirTensorIRCompilerInvocationGetRemarksPassedFilter(invocation),
            MlirTensorIROptimizationRemarkRemarkCategoryMemory);
  for (bool expected : {true, false}) {
    ASSERT_TRUE(mlirLogicalResultIsSuccess(setFromString(
        expected ? "remarks=all remarks-missed=none remarks-output-file=r.yaml"
                 : "remarks-passed=none remarks-failed=none "
                   "remarks-analysis=none")));
    bool enabled = !expected;
    std::string error;
    EXPECT_TRUE(
        mlirLogicalResultIsSuccess(mlirTensorIRCompilerInvocationHasRemarks(
            invocation, &enabled, appendString, &error)))
        << error;
    EXPECT_EQ(enabled, expected);
    EXPECT_EQ(key, calculateCacheKey());
  }
}
