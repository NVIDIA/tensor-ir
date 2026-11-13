// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Artifact/Schema/Artifact_generated.h"
#include "tensor_ir/Artifact/TensorIRArtifact.h"
#include "tensor_ir/Artifact/TensorIRArtifactCodec.h"

#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"

#include "flatbuffers/flatbuffers.h"
#include "gtest/gtest.h"
#include <array>
#include <cstdio>
#include <functional>
#include <string>
#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

using mlir::nv_tensor_ir::ArchPortability;
using mlir::nv_tensor_ir::SmTarget;
using tensor_ir::rt::ArgDesc;
using tensor_ir::rt::Cubin;
using tensor_ir::rt::DeviceImage;
using tensor_ir::rt::ElementType;
using tensor_ir::rt::KernelMetadata;
using tensor_ir::rt::KernelMetadataBuilder;
using tensor_ir::rt::ScalarArgDesc;
using tensor_ir::rt::TensorArgDesc;
using tensor_ir::rt::TensorIRArtifact;
using tensor_ir::rt::TileIRBytecode;

namespace {

/// Shared layout fields for constructing test layouts.
KernelMetadataBuilder makeBaseArgLayout() {
  KernelMetadataBuilder argLayout;
  argLayout.tileSizes = {4};
  argLayout.numInputs = 1;
  argLayout.gridShapeTensorIdx = 0;
  return argLayout;
}

KernelMetadata makeArgLayout() {
  ArgDesc tensorArg = TensorArgDesc::create(ElementType::F16, {4, 4}).value();

  ArgDesc scalarArg = ScalarArgDesc::create(ElementType::F32).value();

  KernelMetadataBuilder argLayout = makeBaseArgLayout();
  argLayout.args = decltype(argLayout.args){tensorArg, scalarArg};
  return KernelMetadata::create(std::move(argLayout)).value();
}

/// A dynamic-shape tensor arg plus a caller-chosen grid shape/mapping, for
/// KernelMetadata::create()'s grid-shape checks.
KernelMetadataBuilder
makeArgLayoutWithGridShape(llvm::SmallVector<int64_t> gridShape,
                           llvm::SmallVector<int32_t> gridShapeDimMapping) {
  ArgDesc tensorArg =
      TensorArgDesc::create(ElementType::F32, {TensorArgDesc::kDynamic, 4})
          .value();

  KernelMetadataBuilder argLayout = makeBaseArgLayout();
  argLayout.args = decltype(argLayout.args){tensorArg};
  argLayout.gridShape = std::move(gridShape);
  argLayout.gridShapeDimMapping = std::move(gridShapeDimMapping);
  return argLayout;
}

TensorIRArtifact makeArtifact(std::string kernelName = "my_kernel",
                              std::optional<std::array<int32_t, 3>> staticGrid =
                                  std::array<int32_t, 3>{2, 3, 4},
                              std::string remarksYaml = {}) {
  auto arch = SmTarget::fromCc(100, ArchPortability::arch_conditional);
  EXPECT_TRUE(succeeded(arch));

  llvm::SmallVector<char, 0> binary = {'c', 'u', 'b', 'i', 'n'};

  auto artifactOr = TensorIRArtifact::create(
      std::move(kernelName), "my_func", DeviceImage(Cubin{std::move(binary)}),
      *arch, makeArgLayout(), staticGrid, false, std::nullopt, {},
      std::move(remarksYaml));
  EXPECT_TRUE(artifactOr.ok()) << artifactOr.status().message();
  return std::move(**artifactOr);
}

/// Wraps `metadata` in a full buffer with a fixed cubin binary/arch. Shared
/// by the buildX helpers below.
std::unique_ptr<llvm::MemoryBuffer> finishArtifactBuffer(
    ::flatbuffers::FlatBufferBuilder &builder, uint32_t version,
    ::flatbuffers::Offset<::tensor_ir::rt::schema::KernelMetadata> metadata,
    ::tensor_ir::rt::schema::DeviceModule binaryType =
        ::tensor_ir::rt::schema::DeviceModule::Cubin,
    size_t numKernels = 1, size_t numEntrypoints = 1,
    bool withHostModule = false, int32_t entrypointNumInputs = 0,
    const char *entrypointName = "my_kernel",
    std::optional<::tensor_ir::rt::schema::SmTarget> arch =
        ::tensor_ir::rt::schema::SmTarget(
            100, ::tensor_ir::rt::schema::ArchPortability::ArchConditional),
    std::optional<::tensor_ir::rt::schema::BcVersion> bytecodeVersion =
        std::nullopt) {
  namespace schema = ::tensor_ir::rt::schema;
  std::vector<uint8_t> binaryBytes = {'c', 'u', 'b', 'i', 'n'};
  ::flatbuffers::Offset<void> binary;
  if (binaryType != schema::DeviceModule::NONE) {
    binary =
        binaryType == schema::DeviceModule::TileIRBytecode
            ? schema::CreateTileIRBytecode(
                  builder, builder.CreateVector(binaryBytes),
                  bytecodeVersion ? &*bytecodeVersion : nullptr)
                  .Union()
            : schema::CreateCubin(builder, builder.CreateVector(binaryBytes))
                  .Union();
  }
  auto entrypoint = schema::CreateEntrypoint(
      builder, builder.CreateString(entrypointName), entrypointNumInputs);
  auto kernels = builder.CreateVector(
      std::vector<decltype(metadata)>(numKernels, metadata));
  auto entrypoints = builder.CreateVector(
      std::vector<decltype(entrypoint)>(numEntrypoints, entrypoint));
  ::flatbuffers::Offset<schema::HostModule> hostModule;
  if (withHostModule) {
    hostModule = schema::CreateHostModule(
        builder, /*abi_version=*/1, builder.CreateVector(binaryBytes),
        builder.CreateString("x86_64-unknown-linux-gnu"));
  }
  auto payload = schema::CreateTensorIRArtifact(
      builder, version, builder.CreateString("my_kernel"),
      arch ? &*arch : nullptr, binaryType, binary, kernels, hostModule,
      entrypoints);

  schema::FinishTensorIRArtifactBuffer(builder, payload);

  return llvm::MemoryBuffer::getMemBufferCopy(llvm::StringRef(
      reinterpret_cast<const char *>(builder.GetBufferPointer()),
      builder.GetSize()));
}

/// A KernelMetadata with no tensor args.
::flatbuffers::Offset<::tensor_ir::rt::schema::KernelMetadata>
buildMetadataWithNoTensorArgs(::flatbuffers::FlatBufferBuilder &builder,
                              int32_t gridShapeTensorIdx,
                              ::tensor_ir::rt::schema::Persistence persistence =
                                  ::tensor_ir::rt::schema::Persistence::None) {
  namespace schema = ::tensor_ir::rt::schema;
  return schema::CreateKernelMetadata(
      builder, builder.CreateString("my_func"),
      /*args_type=*/{}, /*args=*/{}, /*tile_sizes=*/{}, /*num_inputs=*/0,
      gridShapeTensorIdx, /*grid_shape=*/{},
      /*grid_shape_dim_mapping=*/{}, persistence,
      /*sm_count=*/0, /*occupancy=*/1,
      /*static_grid=*/nullptr);
}

/// A KernelMetadata with a single (possibly malformed) ArgDesc.
::flatbuffers::Offset<::tensor_ir::rt::schema::KernelMetadata>
buildMetadataWithOneTensorArg(
    ::flatbuffers::FlatBufferBuilder &builder,
    ::flatbuffers::Offset<::tensor_ir::rt::schema::TensorArgDesc> tensorArg,
    int32_t gridShapeTensorIdx) {
  namespace schema = ::tensor_ir::rt::schema;
  std::vector<::flatbuffers::Offset<void>> args = {tensorArg.Union()};
  std::vector<schema::ArgDesc> argTypes = {schema::ArgDesc::TensorArgDesc};
  return schema::CreateKernelMetadata(
      builder, builder.CreateString("my_func"), builder.CreateVector(argTypes),
      builder.CreateVector(args),
      /*tile_sizes=*/{}, /*num_inputs=*/1, gridShapeTensorIdx,
      /*grid_shape=*/{}, /*grid_shape_dim_mapping=*/{},
      schema::Persistence::None,
      /*sm_count=*/0, /*occupancy=*/1, /*static_grid=*/nullptr);
}

/// Bypasses create()'s validation -- decode must reject this itself.
std::unique_ptr<llvm::MemoryBuffer>
buildMalformedArtifact(int32_t gridShapeTensorIdx) {
  ::flatbuffers::FlatBufferBuilder builder;
  auto metadata = buildMetadataWithNoTensorArgs(builder, gridShapeTensorIdx);
  return finishArtifactBuffer(builder, /*version=*/4, metadata);
}

/// Like buildMalformedArtifact(), but with one tensor arg (non-empty
/// args bounds check).
std::unique_ptr<llvm::MemoryBuffer>
buildArtifactWithOneTensorArg(int32_t gridShapeTensorIdx) {
  namespace schema = ::tensor_ir::rt::schema;
  ::flatbuffers::FlatBufferBuilder builder;
  std::vector<int64_t> shape = {4};
  auto tensorArg = schema::CreateTensorArgDesc(
      builder, schema::ElementType::F32, builder.CreateVector(shape));
  auto metadata =
      buildMetadataWithOneTensorArg(builder, tensorArg, gridShapeTensorIdx);
  return finishArtifactBuffer(builder, /*version=*/4, metadata);
}

/// Same as buildMalformedArtifact(), but strides length disagrees with
/// shape's.
std::unique_ptr<llvm::MemoryBuffer> buildArtifactWithMismatchedStrides() {
  namespace schema = ::tensor_ir::rt::schema;
  ::flatbuffers::FlatBufferBuilder builder;
  std::vector<int64_t> shape = {4, 4};
  std::vector<int64_t> strides = {1}; // length 1, but shape has rank 2.
  auto tensorArg = schema::CreateTensorArgDesc(
      builder, schema::ElementType::F32, builder.CreateVector(shape),
      builder.CreateVector(strides));
  auto metadata = buildMetadataWithOneTensorArg(builder, tensorArg,
                                                /*gridShapeTensorIdx=*/0);
  return finishArtifactBuffer(builder, /*version=*/4, metadata);
}

/// Like buildMalformedArtifact(), but with a negative (non-kDynamic) shape
/// entry.
std::unique_ptr<llvm::MemoryBuffer> buildArtifactWithNegativeShapeEntry() {
  namespace schema = ::tensor_ir::rt::schema;
  ::flatbuffers::FlatBufferBuilder builder;
  std::vector<int64_t> shape = {-5};
  auto tensorArg = schema::CreateTensorArgDesc(
      builder, schema::ElementType::F32, builder.CreateVector(shape));
  auto metadata = buildMetadataWithOneTensorArg(builder, tensorArg,
                                                /*gridShapeTensorIdx=*/0);
  return finishArtifactBuffer(builder, /*version=*/4, metadata);
}

/// Same as buildArtifactWithNegativeShapeEntry(), but with an out-of-range
/// element_type byte.
std::unique_ptr<llvm::MemoryBuffer> buildArtifactWithInvalidElementType() {
  namespace schema = ::tensor_ir::rt::schema;
  ::flatbuffers::FlatBufferBuilder builder;
  std::vector<int64_t> shape = {4};
  auto elementType = static_cast<schema::ElementType>(255);
  auto tensorArg = schema::CreateTensorArgDesc(builder, elementType,
                                               builder.CreateVector(shape));
  auto metadata = buildMetadataWithOneTensorArg(builder, tensorArg,
                                                /*gridShapeTensorIdx=*/0);
  return finishArtifactBuffer(builder, /*version=*/4, metadata);
}

/// A buffer with an out-of-range binary union tag -- FlatBuffers' verifier
/// accepts unknown tags for forward compat, so decodeDeviceImage() must reject
/// it itself.
std::unique_ptr<llvm::MemoryBuffer> buildArtifactWithInvalidBinaryType() {
  namespace schema = ::tensor_ir::rt::schema;
  ::flatbuffers::FlatBufferBuilder builder;
  auto metadata =
      buildMetadataWithNoTensorArgs(builder, /*gridShapeTensorIdx=*/0);
  return finishArtifactBuffer(builder, /*version=*/4, metadata,
                              static_cast<schema::DeviceModule>(99));
}

/// Hand-builds a valid buffer but with `version` set to something other
/// than kTensorIRArtifactVersion (4).
std::unique_ptr<llvm::MemoryBuffer> buildArtifactWithVersion(uint32_t version) {
  ::flatbuffers::FlatBufferBuilder builder;
  auto metadata =
      buildMetadataWithNoTensorArgs(builder, /*gridShapeTensorIdx=*/0);
  return finishArtifactBuffer(builder, version, metadata);
}

} // namespace

TEST(ArtifactCodecTest, RoundTripPreservesFields) {
  auto base = makeArtifact();
  EXPECT_TRUE(base.getRemarks().empty());
  auto original = makeArtifact("my_kernel", base.getStaticGrid(),
                               "--- !Passed\nName: Vectorized\n");
  EXPECT_FALSE(original == base);
  TensorIRArtifact copy(original);
  EXPECT_EQ(copy, original);
  EXPECT_EQ(copy.getRemarks(), original.getRemarks());

  std::string serialized;
  llvm::raw_string_ostream os(serialized);
  auto saveStatus = tensor_ir::rt::saveArtifact(original, os);
  ASSERT_TRUE(saveStatus.ok()) << saveStatus.message();
  os.flush();
  EXPECT_GT(serialized.size(), 0u);

  std::unique_ptr<llvm::MemoryBuffer> bytes =
      llvm::MemoryBuffer::getMemBufferCopy(serialized);
  auto artifactOr =
      tensor_ir::rt::deserializeArtifact(bytes->getMemBufferRef());
  ASSERT_TRUE(artifactOr.ok()) << artifactOr.status().message();

  EXPECT_TRUE(**artifactOr == original);
  EXPECT_EQ((*artifactOr)->getRemarks(), original.getRemarks());
}

TEST(ArtifactCodecTest, RoundTripPreservesPDL) {
  auto arch = SmTarget::fromCc(100, ArchPortability::arch_conditional);
  ASSERT_TRUE(succeeded(arch));

  for (bool enabled : {false, true}) {
    auto artifactOr = TensorIRArtifact::create(
        "my_kernel", "my_func",
        DeviceImage(Cubin{llvm::SmallVector<char, 0>{'c', 'u', 'b', 'i', 'n'}}),
        *arch, makeArgLayout(), std::array<int32_t, 3>{2, 3, 4}, enabled);
    ASSERT_TRUE(artifactOr.ok()) << artifactOr.status().message();
    TensorIRArtifact original = std::move(**artifactOr);
    EXPECT_EQ(original.usesPDL(), enabled);

    std::string serialized;
    llvm::raw_string_ostream os(serialized);
    ASSERT_TRUE(tensor_ir::rt::saveArtifact(original, os).ok());
    os.flush();

    std::unique_ptr<llvm::MemoryBuffer> bytes =
        llvm::MemoryBuffer::getMemBufferCopy(serialized);
    auto restoredOr =
        tensor_ir::rt::deserializeArtifact(bytes->getMemBufferRef());
    ASSERT_TRUE(restoredOr.ok()) << restoredOr.status().message();
    EXPECT_EQ((*restoredOr)->usesPDL(), enabled);
    EXPECT_TRUE(**restoredOr == original);
  }
}

TEST(ArtifactCodecTest, PDLIsPartOfEquality) {
  auto arch = SmTarget::fromCc(100, ArchPortability::arch_conditional);
  ASSERT_TRUE(succeeded(arch));
  auto make = [&](bool enabled) {
    auto artifactOr = TensorIRArtifact::create(
        "my_kernel", "my_func",
        DeviceImage(Cubin{llvm::SmallVector<char, 0>{'c', 'u', 'b', 'i', 'n'}}),
        *arch, makeArgLayout(), std::array<int32_t, 3>{2, 3, 4}, enabled);
    EXPECT_TRUE(artifactOr.ok()) << artifactOr.status().message();
    return std::move(**artifactOr);
  };
  EXPECT_TRUE(make(true) == make(true));
  EXPECT_FALSE(make(true) == make(false));
}

TEST(ArtifactCodecTest, ArtifactWrittenWithoutPDLFieldReadsAsFalse) {
  // Metadata built without the optional PDL field defaults to false.
  std::unique_ptr<llvm::MemoryBuffer> buffer =
      buildArtifactWithVersion(/*version=*/4);
  auto artifactOr =
      tensor_ir::rt::deserializeArtifact(buffer->getMemBufferRef());
  ASSERT_TRUE(artifactOr.ok()) << artifactOr.status().message();
  EXPECT_FALSE((*artifactOr)->usesPDL());
}

TEST(ArtifactCodecTest, SerializesSingleEntrypointAndKernel) {
  auto original = makeArtifact();
  auto bytes = tensor_ir::rt::serializeArtifact(original);
  ASSERT_TRUE(bytes.ok()) << bytes.status().message();
  namespace schema = ::tensor_ir::rt::schema;
  const auto *payload = schema::GetTensorIRArtifact((*bytes)->getBufferStart());
  EXPECT_EQ(payload->version(), 4u);
  EXPECT_EQ(payload->module_name()->str(), original.getKernelName());
  EXPECT_EQ(payload->device_module_type(), schema::DeviceModule::Cubin);
  EXPECT_EQ(payload->host_module(), nullptr);
  ASSERT_EQ(payload->kernels()->size(), 1u);
  ASSERT_EQ(payload->entrypoints()->size(), 1u);
  const auto *kernel = payload->kernels()->Get(0);
  const auto *entrypoint = payload->entrypoints()->Get(0);
  EXPECT_EQ(kernel->name()->str(), original.getFuncName());
  EXPECT_EQ(entrypoint->name()->str(), original.getKernelName());
  EXPECT_EQ(entrypoint->num_inputs(), original.getLaunchMetadata().numInputs);
  ASSERT_EQ(entrypoint->args()->size(),
            original.getLaunchMetadata().args.size());
  EXPECT_EQ(entrypoint->args_type()->Get(0), schema::ArgDesc::TensorArgDesc);
  EXPECT_EQ(entrypoint->args_type()->Get(1), schema::ArgDesc::ScalarArgDesc);
  const auto *tensorArg =
      static_cast<const schema::TensorArgDesc *>(entrypoint->args()->Get(0));
  EXPECT_EQ(tensorArg->element_type(), schema::ElementType::F16);
  ASSERT_EQ(tensorArg->shape()->size(), 2u);
  EXPECT_EQ(tensorArg->shape()->Get(0), 4);
  EXPECT_EQ(tensorArg->shape()->Get(1), 4);
  const auto *scalarArg =
      static_cast<const schema::ScalarArgDesc *>(entrypoint->args()->Get(1));
  EXPECT_EQ(scalarArg->element_type(), schema::ElementType::F32);
}

TEST(ArtifactCodecTest, RejectsUnsupportedModuleStructure) {
  namespace schema = ::tensor_ir::rt::schema;
  struct InvalidStructure {
    schema::DeviceModule image;
    size_t kernels;
    size_t entrypoints;
  };
  for (auto test : {InvalidStructure{schema::DeviceModule::Cubin, 0, 1},
                    {schema::DeviceModule::Cubin, 2, 1},
                    {schema::DeviceModule::Cubin, 1, 0},
                    {schema::DeviceModule::Cubin, 1, 2},
                    {schema::DeviceModule::NONE, 1, 1}}) {
    ::flatbuffers::FlatBufferBuilder builder;
    auto metadata = buildMetadataWithNoTensorArgs(builder, 0);
    auto bytes = finishArtifactBuffer(builder, 4, metadata, test.image,
                                      test.kernels, test.entrypoints);
    auto result = tensor_ir::rt::deserializeArtifact(bytes->getMemBufferRef());
    EXPECT_EQ(result.status().code(),
              mlir::nv_tensor_ir::StatusCode::kNotSupported)
        << static_cast<int>(test.image) << " image, " << test.kernels
        << " kernels, " << test.entrypoints << " entrypoints";
  }
}

TEST(ArtifactCodecTest, AcceptsNativeHostModuleWithEntrypoint) {
  namespace schema = ::tensor_ir::rt::schema;
  ::flatbuffers::FlatBufferBuilder builder;
  auto metadata = buildMetadataWithNoTensorArgs(builder, 0);
  auto bytes = finishArtifactBuffer(builder, 4, metadata,
                                    schema::DeviceModule::Cubin, 1, 1,
                                    /*withHostModule=*/true);
  auto artifact = tensor_ir::rt::deserializeArtifact(bytes->getMemBufferRef());
  ASSERT_TRUE(artifact.ok()) << artifact.status().message();
  EXPECT_EQ((*artifact)->getEntrypointName(), "my_kernel");
}

TEST(ArtifactCodecTest, RejectsEmptyEntrypointName) {
  namespace schema = ::tensor_ir::rt::schema;
  for (bool withHost : {false, true}) {
    ::flatbuffers::FlatBufferBuilder builder;
    auto metadata = buildMetadataWithNoTensorArgs(builder, 0);
    auto bytes =
        finishArtifactBuffer(builder, 4, metadata, schema::DeviceModule::Cubin,
                             1, 1, withHost, 0, "");
    EXPECT_FALSE(
        tensor_ir::rt::deserializeArtifact(bytes->getMemBufferRef()).ok());
  }
}

TEST(ArtifactCodecTest, RejectsMismatchedEntrypointSignature) {
  namespace schema = ::tensor_ir::rt::schema;
  ::flatbuffers::FlatBufferBuilder builder;
  auto metadata = buildMetadataWithNoTensorArgs(builder, 0);
  auto bytes = finishArtifactBuffer(builder, 4, metadata,
                                    schema::DeviceModule::Cubin, 1, 1,
                                    /*withHostModule=*/false,
                                    /*entrypointNumInputs=*/1);
  EXPECT_FALSE(
      tensor_ir::rt::deserializeArtifact(bytes->getMemBufferRef()).ok());
}

TEST(ArtifactCodecTest, ReportsLowPrecisionStorageWidths) {
  EXPECT_EQ(tensor_ir::rt::getElementBitWidth(ElementType::Bool), 8);
  EXPECT_EQ(tensor_ir::rt::getElementBitWidth(ElementType::F4E2M1FN), 4);
  EXPECT_EQ(tensor_ir::rt::getElementBitWidth(ElementType::F8E8M0FNU), 8);
  EXPECT_EQ(tensor_ir::rt::getScalarByteWidth(ElementType::F8E8M0FNU), 1);
}

TEST(ArtifactCodecTest, RejectsNonPackedFP4ArgumentCarriers) {
  EXPECT_FALSE(ScalarArgDesc::create(ElementType::F4E2M1FN).ok());
  EXPECT_FALSE(TensorArgDesc::create(ElementType::F4E2M1FN, {}).ok());
  EXPECT_FALSE(TensorArgDesc::create(ElementType::F4E2M1FN, {3}).ok());
  EXPECT_TRUE(TensorArgDesc::create(ElementType::F4E2M1FN, {4}).ok());
  EXPECT_TRUE(
      TensorArgDesc::create(ElementType::F4E2M1FN, {TensorArgDesc::kDynamic})
          .ok());
  EXPECT_TRUE(ScalarArgDesc::create(ElementType::F8E8M0FNU).ok());
}

TEST(ArtifactCodecTest, RoundTripPreservesFP4AndE8M0ElementTypes) {
  ArgDesc fp4Tensor = TensorArgDesc::create(ElementType::F4E2M1FN, {3, 5, 8},
                                            llvm::ArrayRef<int64_t>{40, 8, 1})
                          .value();
  ArgDesc e8m0Scalar = ScalarArgDesc::create(ElementType::F8E8M0FNU).value();

  KernelMetadataBuilder builder = makeBaseArgLayout();
  builder.args = decltype(builder.args){fp4Tensor, e8m0Scalar};
  KernelMetadata metadata = KernelMetadata::create(std::move(builder)).value();

  auto arch = SmTarget::fromCc(100, ArchPortability::arch_conditional);
  ASSERT_TRUE(succeeded(arch));
  auto artifactOr = TensorIRArtifact::create(
      "packed_kernel", "packed_func",
      DeviceImage(Cubin{llvm::SmallVector<char, 0>{'f', 'p', '4'}}), *arch,
      std::move(metadata), std::array<int32_t, 3>{1, 1, 1});
  ASSERT_TRUE(artifactOr.ok()) << artifactOr.status().message();

  auto bytesOr = tensor_ir::rt::serializeArtifact(**artifactOr);
  ASSERT_TRUE(bytesOr.ok()) << bytesOr.status().message();
  auto restoredOr =
      tensor_ir::rt::deserializeArtifact((*bytesOr)->getMemBufferRef());
  ASSERT_TRUE(restoredOr.ok()) << restoredOr.status().message();
  EXPECT_TRUE(**restoredOr == **artifactOr);
}

TEST(ArtifactCodecTest, RoundTripPreservesOptionalPresenceFields) {
  // Unlike RoundTripPreservesFields, exercises fields encoded by presence
  // rather than value (bytecodeVersion, hasExplicitStrides).
  ArgDesc tensorArg = TensorArgDesc::create(ElementType::F16, {4, 4},
                                            llvm::ArrayRef<int64_t>{4, 1})
                          .value();
  KernelMetadataBuilder argLayoutBuilder;
  argLayoutBuilder.args = decltype(argLayoutBuilder.args){tensorArg};
  argLayoutBuilder.numInputs = 1;
  KernelMetadata argLayout =
      KernelMetadata::create(std::move(argLayoutBuilder)).value();

  auto arch = SmTarget::fromCc(100, ArchPortability::arch_conditional);
  ASSERT_TRUE(succeeded(arch));
  auto artifactOr = TensorIRArtifact::create(
      "my_kernel", "my_func",
      DeviceImage(TileIRBytecode{llvm::SmallVector<char, 0>{'c', 'u', 'b'},
                                 ::mlir::cuda_tile::BytecodeVersion()}),
      *arch, argLayout, /*staticGrid=*/std::nullopt);
  ASSERT_TRUE(artifactOr.ok()) << artifactOr.status().message();
  TensorIRArtifact original = std::move(**artifactOr);

  std::string serialized;
  llvm::raw_string_ostream os(serialized);
  ASSERT_TRUE(tensor_ir::rt::saveArtifact(original, os).ok());
  os.flush();

  std::unique_ptr<llvm::MemoryBuffer> bytes =
      llvm::MemoryBuffer::getMemBufferCopy(serialized);
  auto restoredOr =
      tensor_ir::rt::deserializeArtifact(bytes->getMemBufferRef());
  ASSERT_TRUE(restoredOr.ok()) << restoredOr.status().message();
  EXPECT_TRUE(**restoredOr == original);
}

TEST(ArtifactCodecTest, LayoutCreateRejectsInternallyInconsistentFields) {
  KernelMetadataBuilder builder = makeBaseArgLayout();
  builder.numInputs = 1;
  EXPECT_FALSE(KernelMetadata::create(std::move(builder)).ok());
}

namespace {

/// RAII wrapper around a temp file path so tests clean up even on ASSERT
/// failure (early return).
class TempArtifactFile {
public:
  TempArtifactFile() {
    EXPECT_FALSE(llvm::sys::fs::createTemporaryFile("artifact-codec-test",
                                                    "bin", path_));
  }
  ~TempArtifactFile() { llvm::sys::fs::remove(path_); }

  llvm::StringRef path() const { return path_; }

private:
  llvm::SmallString<128> path_;
};

/// RAII: redirects `stream` to `path`, restoring it on destruction (for
/// testing the "-" convention).
class RedirectedStdio {
public:
  RedirectedStdio(std::FILE *stream, const char *mode, llvm::StringRef path)
      : stream_(stream), savedFd_(dup(fileno(stream))) {
    EXPECT_NE(savedFd_, -1);
    EXPECT_NE(std::freopen(path.str().c_str(), mode, stream_), nullptr);
  }

  ~RedirectedStdio() {
    std::fflush(stream_);
    dup2(savedFd_, fileno(stream_));
    close(savedFd_);
    std::clearerr(stream_);
  }

private:
  std::FILE *stream_;
  int savedFd_;
};

} // namespace

TEST(ArtifactCodecTest, SaveAndLoadRoundTrip) {
  TensorIRArtifact original = makeArtifact();
  TempArtifactFile file;

  // A second, independently-constructed but field-equal artifact to hand to
  // saveArtifact: TensorIRArtifact is move-only, so `original` can't be
  // copied into the const ref passed to saveArtifact and still be kept
  // around for the comparison below.
  TensorIRArtifact toSave = makeArtifact();
  ASSERT_TRUE(tensor_ir::rt::saveArtifact(toSave, file.path()).ok());

  uint64_t fileSize = 0;
  ASSERT_FALSE(llvm::sys::fs::file_size(file.path(), fileSize));
  EXPECT_GT(fileSize, 0u);

  auto artifactOr = tensor_ir::rt::loadArtifact(file.path());
  ASSERT_TRUE(artifactOr.ok()) << artifactOr.status().message();
  EXPECT_TRUE(**artifactOr == original);
}

TEST(ArtifactCodecTest, SaveArtifactOverwritesExistingFile) {
  TempArtifactFile file;

  TensorIRArtifact first = makeArtifact();
  ASSERT_TRUE(tensor_ir::rt::saveArtifact(first, file.path()).ok());

  TensorIRArtifact secondCopy = makeArtifact("other_kernel");
  TensorIRArtifact second = makeArtifact("other_kernel");
  ASSERT_TRUE(tensor_ir::rt::saveArtifact(second, file.path()).ok());

  auto artifactOr = tensor_ir::rt::loadArtifact(file.path());
  ASSERT_TRUE(artifactOr.ok()) << artifactOr.status().message();
  EXPECT_TRUE(**artifactOr == secondCopy);
}

TEST(ArtifactCodecTest, SaveArtifactRejectsUnwritablePath) {
  TensorIRArtifact artifact = makeArtifact();
  auto status = tensor_ir::rt::saveArtifact(
      artifact, "/nonexistent-dir-xyz/artifact.bin");
  EXPECT_FALSE(status.ok());
}

TEST(ArtifactCodecTest, SaveArtifactDashWritesStdout) {
  TensorIRArtifact artifact = makeArtifact();
  TempArtifactFile file;

  auto status = [&] {
    RedirectedStdio redirect(stdout, "w", file.path());
    return tensor_ir::rt::saveArtifact(artifact, "-");
  }();
  ASSERT_TRUE(status.ok()) << status.message();

  uint64_t fileSize = 0;
  ASSERT_FALSE(llvm::sys::fs::file_size(file.path(), fileSize));
  EXPECT_GT(fileSize, 0u);
}

TEST(ArtifactCodecTest, LoadArtifactDashReadsStdin) {
  TensorIRArtifact original = makeArtifact();
  TempArtifactFile file;
  TensorIRArtifact toSave = makeArtifact();
  ASSERT_TRUE(tensor_ir::rt::saveArtifact(toSave, file.path()).ok());

  auto artifactOr = [&] {
    RedirectedStdio redirect(stdin, "r", file.path());
    return tensor_ir::rt::loadArtifact("-");
  }();
  ASSERT_TRUE(artifactOr.ok()) << artifactOr.status().message();
  EXPECT_TRUE(**artifactOr == original);
}

TEST(ArtifactCodecTest, LoadArtifactRejectsMissingFile) {
  auto artifactOr =
      tensor_ir::rt::loadArtifact("/nonexistent/path/artifact.bin");
  EXPECT_FALSE(artifactOr.ok());
}

TEST(ArtifactCodecTest, LoadArtifactRejectsCorruptFileContent) {
  TempArtifactFile file;
  {
    std::error_code ec;
    llvm::raw_fd_ostream out(file.path(), ec);
    ASSERT_FALSE(ec);
    out << "not a flatbuffer";
  }

  auto artifactOr = tensor_ir::rt::loadArtifact(file.path());
  EXPECT_FALSE(artifactOr.ok());
}

namespace {

/// One named way to build a buffer that deserializeArtifact() must reject.
struct RejectedArtifactCase {
  std::string name;
  std::function<std::unique_ptr<llvm::MemoryBuffer>()> build;
};

class RejectedArtifactTest
    : public ::testing::TestWithParam<RejectedArtifactCase> {};

} // namespace

TEST_P(RejectedArtifactTest, IsRejected) {
  std::unique_ptr<llvm::MemoryBuffer> buffer = GetParam().build();
  auto artifactOr =
      tensor_ir::rt::deserializeArtifact(buffer->getMemBufferRef());
  EXPECT_FALSE(artifactOr.ok());
}

INSTANTIATE_TEST_SUITE_P(
    ArtifactCodecTest, RejectedArtifactTest,
    ::testing::Values(
        RejectedArtifactCase{
            "EmptyBuffer",
            [] { return llvm::MemoryBuffer::getMemBuffer("", "empty"); }},
        RejectedArtifactCase{"GarbageBytes",
                             [] {
                               return llvm::MemoryBuffer::getMemBuffer(
                                   "not a flatbuffer", "garbage");
                             }},
        RejectedArtifactCase{
            // 1-7 bytes: non-empty, but too short to safely read a file
            // identifier at offset sizeof(uoffset_t). Must be rejected
            // without UB.
            "ShortBufferWithoutOutOfBoundsRead",
            [] { return llvm::MemoryBuffer::getMemBuffer("short", "short"); }},
        RejectedArtifactCase{
            "MismatchedStridesLength",
            [] { return buildArtifactWithMismatchedStrides(); }},
        RejectedArtifactCase{
            "NegativeShapeEntry",
            [] { return buildArtifactWithNegativeShapeEntry(); }},
        RejectedArtifactCase{
            "InvalidElementType",
            [] { return buildArtifactWithInvalidElementType(); }},
        RejectedArtifactCase{
            "InvalidBinaryType",
            [] { return buildArtifactWithInvalidBinaryType(); }},
        RejectedArtifactCase{
            // Same reasoning as InvalidElementType: a negative
            // gridShapeTensorIdx must be rejected on decode, not silently
            // used as an out-of-bounds index into args.
            "NegativeGridShapeTensorIdx",
            [] { return buildMalformedArtifact(/*gridShapeTensorIdx=*/-1); }},
        RejectedArtifactCase{
            // When args is empty, any index (even a non-negative
            // one) is out of bounds; only 0 is valid. A hand-built buffer
            // with no args and gridShapeTensorIdx=1 must be rejected.
            "NonZeroGridShapeTensorIdxWithNoTensorArgs",
            [] { return buildMalformedArtifact(/*gridShapeTensorIdx=*/1); }},
        RejectedArtifactCase{
            // With one non-scalar tensor arg (args.size() == 1), the
            // only in-bounds index is 0. This exercises the bounds-check
            // branch (non-empty args) rather than the "must be 0"
            // branch the two cases above cover -- neither of those actually
            // reaches this check.
            "OutOfRangeGridShapeTensorIdxWithArgs",
            [] {
              return buildArtifactWithOneTensorArg(
                  /*gridShapeTensorIdx=*/1);
            }},
        RejectedArtifactCase{
            "UnsupportedVersion",
            [] { return buildArtifactWithVersion(/*version=*/3); }}),
    [](const ::testing::TestParamInfo<RejectedArtifactCase> &info) {
      return info.param.name;
    });

TEST(ArtifactCodecTest, CreateRejectsInvalidStaticGrid) {
  auto arch = SmTarget::fromCc(100, ArchPortability::arch_conditional);
  ASSERT_TRUE(succeeded(arch));
  auto artifactOr = TensorIRArtifact::create(
      "my_kernel", "my_func",
      DeviceImage(Cubin{llvm::SmallVector<char, 0>{'c', 'u', 'b'}}), *arch,
      makeArgLayout(), std::array<int32_t, 3>{0, 3, 4});
  EXPECT_FALSE(artifactOr.ok());
}

TEST(ArtifactCodecTest, CreateAcceptsValidDynamicGridShape) {
  // gridShape[0] is kDynamic and maps to tensor dim 0, which is itself
  // kDynamic in the grid-shape tensor's staticShape -- a valid mapping.
  auto arch = SmTarget::fromCc(100, ArchPortability::arch_conditional);
  ASSERT_TRUE(succeeded(arch));
  auto layoutOr = KernelMetadata::create(makeArgLayoutWithGridShape(
      /*gridShape=*/{TensorArgDesc::kDynamic},
      /*gridShapeDimMapping=*/{0}));
  ASSERT_TRUE(layoutOr.ok()) << layoutOr.status().message();
  auto artifactOr = TensorIRArtifact::create(
      "my_kernel", "my_func",
      DeviceImage(Cubin{llvm::SmallVector<char, 0>{'c', 'u', 'b'}}), *arch,
      std::move(*layoutOr), /*staticGrid=*/std::nullopt);
  EXPECT_TRUE(artifactOr.ok()) << artifactOr.status().message();
}

TEST(ArtifactCodecTest, LayoutRejectsGridShapeMappingToStaticDim) {
  // gridShape[0] is kDynamic but maps to tensor dim 1, which is statically
  // 4 (not kDynamic) -- the mapping must point at an actually-dynamic dim.
  EXPECT_FALSE(
      KernelMetadata::create(makeArgLayoutWithGridShape(
                                 /*gridShape=*/{TensorArgDesc::kDynamic},
                                 /*gridShapeDimMapping=*/{1}))
          .ok());
}

TEST(ArtifactCodecTest,
     LayoutRejectsStaticGridShapeEntryWithNonTrivialMapping) {
  // gridShape[0] is a static value (not kDynamic), so its mapping entry must
  // be -1; a non-(-1) mapping here must be rejected.
  EXPECT_FALSE(KernelMetadata::create(
                   makeArgLayoutWithGridShape(
                       /*gridShape=*/{4}, /*gridShapeDimMapping=*/{0}))
                   .ok());
}

TEST(ArtifactCodecTest, NativeHostRoundTripAndValidation) {
  namespace schema = ::tensor_ir::rt::schema;
  using tensor_ir::rt::HostModule;
  HostModule host{
      {'\x7f', 'E', 'L', 'F', '\0', '\xff'}, 1, "x86_64-unknown-linux-gnu"};
  auto base = makeArtifact();
  const std::string entrySymbol = "tensor_ir_host_entry_graph_dispatch_v1";
  auto create = [&](HostModule value, std::string name) {
    return TensorIRArtifact::create(
        base.getKernelName(), base.getFuncName(), base.getDeviceImage(),
        base.getArch(), base.getLaunchMetadata(), base.getStaticGrid(),
        /*usesPDL=*/false, std::move(value), std::move(name));
  };
  auto artifact = create(host, entrySymbol);
  ASSERT_TRUE(artifact.ok()) << artifact.status().message();
  EXPECT_FALSE(**artifact == base);
  auto bytes = tensor_ir::rt::serializeArtifact(**artifact);
  ASSERT_TRUE(bytes.ok());
  auto restored =
      tensor_ir::rt::deserializeArtifact((*bytes)->getMemBufferRef());
  ASSERT_TRUE(restored.ok()) << restored.status().message();
  EXPECT_EQ(**artifact, **restored);
  ASSERT_TRUE((*restored)->getHostModule());
  EXPECT_EQ(*(*restored)->getHostModule(), host);
  EXPECT_EQ((*restored)->getEntrypointName(), entrySymbol);
  EXPECT_EQ((*restored)->getKernelName(), base.getKernelName());
  const auto *payload = schema::GetTensorIRArtifact((*bytes)->getBufferStart());
  ASSERT_EQ(payload->entrypoints()->size(), 1u);
  EXPECT_EQ(payload->entrypoints()->Get(0)->name()->str(), entrySymbol);
  EXPECT_EQ(payload->module_name()->str(), base.getKernelName());
  EXPECT_EQ(payload->kernels()->Get(0)->name()->str(), base.getFuncName());
  auto invalid = host;
  invalid.bytes.clear();
  EXPECT_FALSE(create(invalid, entrySymbol).ok());
  invalid = host;
  EXPECT_FALSE(create(host, "").ok());
  EXPECT_FALSE(create(host, std::string("bad\0entry", 9)).ok());
  invalid.triple.clear();
  EXPECT_FALSE(create(invalid, entrySymbol).ok());
  invalid = host;
  invalid.abiVersion = 2;
  EXPECT_FALSE(create(invalid, entrySymbol).ok());
}

TEST(ArtifactCodecTest, RoundTripWithoutDeviceImagePreservesEntrypoint) {
  namespace schema = ::tensor_ir::rt::schema;
  for (bool withHost : {false, true}) {
    KernelMetadataBuilder builder;
    builder.args = std::vector<ArgDesc>(makeArgLayout().args);
    builder.numInputs = 1;
    auto metadata = KernelMetadata::create(std::move(builder));
    ASSERT_TRUE(metadata.ok()) << metadata.status().message();
    std::optional<tensor_ir::rt::HostModule> host;
    if (withHost) {
      host = tensor_ir::rt::HostModule{{'h'}, 1, "x86_64-unknown-linux-gnu"};
    }
    auto artifact = TensorIRArtifact::create(
        "host_only", "", std::nullopt, SmTarget::sm100a(), *metadata,
        std::nullopt, false, std::move(host), "host_entry");
    ASSERT_TRUE(artifact.ok()) << artifact.status().message();
    EXPECT_FALSE((*artifact)->getDeviceImage());
    EXPECT_TRUE((*artifact)->getDeviceImageBytes().empty());
    auto bytes = tensor_ir::rt::serializeArtifact(**artifact);
    ASSERT_TRUE(bytes.ok()) << bytes.status().message();
    const auto *payload =
        schema::GetTensorIRArtifact((*bytes)->getBufferStart());
    EXPECT_EQ(payload->device_module(), nullptr);
    EXPECT_EQ(payload->kernels()->size(), 0u);
    ASSERT_EQ(payload->entrypoints()->size(), 1u);
    EXPECT_EQ(payload->entrypoints()->Get(0)->args()->size(),
              metadata->args.size());
    EXPECT_EQ(payload->entrypoints()->Get(0)->num_inputs(),
              metadata->numInputs);
    auto restored =
        tensor_ir::rt::deserializeArtifact((*bytes)->getMemBufferRef());
    ASSERT_TRUE(restored.ok()) << restored.status().message();
    EXPECT_EQ(**artifact, **restored);
    EXPECT_TRUE((*restored)->getFuncName().empty());
  }
}

TEST(ArtifactCodecTest, RejectsInvalidEnumsAndComputeTargets) {
  namespace schema = ::tensor_ir::rt::schema;
  struct InvalidTarget {
    const char *name;
    std::optional<schema::SmTarget> arch;
    schema::Persistence persistence;
    const char *message;
  };
  const InvalidTarget cases[] = {
      {"UnknownPortability",
       schema::SmTarget(100, static_cast<schema::ArchPortability>(255)),
       schema::Persistence::None,
       "serialized TensorIRArtifact has an invalid arch portability"},
      {"UnknownPersistence",
       schema::SmTarget(100, schema::ArchPortability::ArchConditional),
       static_cast<schema::Persistence>(255),
       "serialized TensorIRArtifact has an invalid persistence mode"},
      {"MissingTarget", std::nullopt, schema::Persistence::None,
       "serialized TensorIRArtifact is missing its compute target"},
      {"UnknownComputeCapability",
       schema::SmTarget(0, schema::ArchPortability::Portable),
       schema::Persistence::None,
       "serialized TensorIRArtifact has an invalid compute target"},
  };
  for (const auto &test : cases) {
    SCOPED_TRACE(test.name);
    ::flatbuffers::FlatBufferBuilder builder;
    auto metadata = buildMetadataWithNoTensorArgs(builder, 0, test.persistence);
    auto bytes =
        finishArtifactBuffer(builder, 4, metadata, schema::DeviceModule::Cubin,
                             1, 1, false, 0, "my_kernel", test.arch);
    // These buffers must pass structural verification, or the test would
    // exercise only the verifier rather than the semantic decoder.
    ::flatbuffers::Verifier verifier(
        reinterpret_cast<const uint8_t *>(bytes->getBufferStart()),
        bytes->getBufferSize());
    ASSERT_TRUE(schema::VerifyTensorIRArtifactBuffer(verifier));
    auto result = tensor_ir::rt::deserializeArtifact(bytes->getMemBufferRef());
    EXPECT_EQ(result.status().code(),
              mlir::nv_tensor_ir::StatusCode::kInvalidArgument);
    EXPECT_EQ(result.status().message(), test.message);
  }
}

TEST(ArtifactCodecTest, RejectsUnsupportedBytecodeVersion) {
  namespace schema = ::tensor_ir::rt::schema;
  ::flatbuffers::FlatBufferBuilder builder;
  auto metadata = buildMetadataWithNoTensorArgs(builder, 0);
  auto bytes = finishArtifactBuffer(
      builder, 4, metadata, schema::DeviceModule::TileIRBytecode, 1, 1, false,
      0, "my_kernel",
      schema::SmTarget(100, schema::ArchPortability::ArchConditional),
      schema::BcVersion(255, 255, 65535));
  ::flatbuffers::Verifier verifier(
      reinterpret_cast<const uint8_t *>(bytes->getBufferStart()),
      bytes->getBufferSize());
  ASSERT_TRUE(schema::VerifyTensorIRArtifactBuffer(verifier));
  auto result = tensor_ir::rt::deserializeArtifact(bytes->getMemBufferRef());
  EXPECT_EQ(result.status().code(),
            mlir::nv_tensor_ir::StatusCode::kInvalidArgument);
  EXPECT_EQ(result.status().message(),
            "serialized TensorIRArtifact has an unsupported bytecode version");
}

TEST(ArtifactCodecTest, BytecodeWithoutVersionRemainsUnknown) {
  namespace schema = ::tensor_ir::rt::schema;
  ::flatbuffers::FlatBufferBuilder builder;
  auto metadata = buildMetadataWithNoTensorArgs(builder, 0);
  auto bytes = finishArtifactBuffer(builder, 4, metadata,
                                    schema::DeviceModule::TileIRBytecode);
  auto artifact = tensor_ir::rt::deserializeArtifact(bytes->getMemBufferRef());
  ASSERT_TRUE(artifact.ok()) << artifact.status().message();
  const auto *binary =
      std::get_if<TileIRBytecode>(&*(*artifact)->getDeviceImage());
  ASSERT_NE(binary, nullptr);
  EXPECT_FALSE(binary->version);
  EXPECT_EQ(binary->bytes,
            (llvm::SmallVector<char, 0>{'c', 'u', 'b', 'i', 'n'}));
  auto encoded = tensor_ir::rt::serializeArtifact(**artifact);
  ASSERT_TRUE(encoded.ok()) << encoded.status().message();
  auto restored =
      tensor_ir::rt::deserializeArtifact((*encoded)->getMemBufferRef());
  ASSERT_TRUE(restored.ok()) << restored.status().message();
  EXPECT_EQ(**artifact, **restored);
}

TEST(ArtifactCodecTest, EqualityDistinguishesIndependentArtifactFields) {
  auto original = makeArtifact();
  struct ArtifactFields {
    std::string kernelName;
    std::string funcName;
    DeviceImage binary;
    SmTarget arch;
    KernelMetadataBuilder metadata;
    std::optional<std::array<int32_t, 3>> grid;
    std::string entrypointName;
    std::string remarks;
  };
  struct Mutation {
    const char *name;
    std::function<void(ArtifactFields &)> apply;
  };
  const Mutation cases[] = {
      {"KernelName", [](auto &fields) { fields.kernelName = "other_kernel"; }},
      {"FunctionName", [](auto &fields) { fields.funcName = "other_func"; }},
      {"Binary",
       [](auto &fields) {
         fields.binary = Cubin{{'o', 't', 'h', 'e', 'r'}};
       }},
      {"Architecture",
       [](auto &fields) {
         auto arch = SmTarget::fromCc(100, ArchPortability::portable);
         EXPECT_TRUE(succeeded(arch));
         fields.arch = *arch;
       }},
      {"LaunchMetadata", [](auto &fields) { fields.metadata.occupancy = 2; }},
      {"StaticGrid",
       [](auto &fields) {
         fields.grid = std::array<int32_t, 3>{1, 3, 4};
       }},
      {"Entrypoint",
       [](auto &fields) { fields.entrypointName = "other_entry"; }},
      {"Remarks", [](auto &fields) { fields.remarks = "remark"; }},
  };
  for (const auto &test : cases) {
    SCOPED_TRACE(test.name);
    ArtifactFields fields{original.getKernelName(),
                          original.getFuncName(),
                          *original.getDeviceImage(),
                          original.getArch(),
                          original.getLaunchMetadata().toBuilder(),
                          original.getStaticGrid(),
                          original.getEntrypointName(),
                          original.getRemarks().str()};
    test.apply(fields);
    auto metadata = KernelMetadata::create(std::move(fields.metadata));
    ASSERT_TRUE(metadata.ok()) << metadata.status().message();
    auto changed = TensorIRArtifact::create(
        std::move(fields.kernelName), std::move(fields.funcName),
        std::move(fields.binary), fields.arch, std::move(*metadata),
        fields.grid, false, std::nullopt, std::move(fields.entrypointName),
        std::move(fields.remarks));
    ASSERT_TRUE(changed.ok()) << changed.status().message();
    EXPECT_FALSE(original == **changed);
    EXPECT_FALSE(**changed == original);
  }
}
