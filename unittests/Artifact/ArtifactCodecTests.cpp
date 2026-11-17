// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Artifact/Schema/Artifact_generated.h"
#include "tensor_ir/Artifact/TensorIRArtifact.h"
#include "tensor_ir/Artifact/TensorIRArtifactCodec.h"

#include "flatbuffers/flatbuffers.h"
#include "gtest/gtest.h"
#include <array>
#include <string>
using namespace tensor_ir::rt;
using mlir::nv_tensor_ir::SmTarget;

static HostModule makeHost() {
  return {{'E', 'L', 'F'}, "x86_64-unknown-linux-gnu"};
}

static Entrypoint makeEntry() {
  std::vector<ArgDesc> args;
  args.emplace_back(
      TensorArgDesc::create(ElementType::F32, {TensorArgDesc::kDynamic, 4})
          .value());
  args.emplace_back(ScalarArgDesc::create(ElementType::UI32).value());
  return {"dispatch", std::move(args)};
}

static TensorIRArtifact makeArtifact(std::string name = "kernel") {
  auto artifact = TensorIRArtifact::create(
      std::move(name), Cubin{{'c'}}, *SmTarget::fromString("sm_100a"),
      {{"kernel", true, std::nullopt}}, {makeEntry()}, makeHost(), "remarks");
  EXPECT_TRUE(artifact.ok());
  return **artifact;
}

TEST(ArtifactCodecTest, RoundTripPreservesFields) {
  auto original = makeArtifact();
  auto bytes = serializeArtifact(original);
  ASSERT_TRUE(bytes.ok());
  auto decoded = deserializeArtifact((*bytes)->getMemBufferRef());
  ASSERT_TRUE(decoded.ok()) << decoded.status().message();
  EXPECT_EQ(**decoded, original);
  EXPECT_TRUE((*decoded)->getKernels()[0].usesPDL);
  EXPECT_EQ((*decoded)->getRemarks(), "remarks");
}

TEST(ArtifactCodecTest, TileIRVersionAndStridesRoundTrip) {
  for (bool known : {false, true}) {
    for (bool explicitStrides : {false, true}) {
      std::optional<mlir::cuda_tile::BytecodeVersion> version;
      if (known) {
        version = mlir::cuda_tile::BytecodeVersion();
      }
      int64_t strides[] = {TensorArgDesc::kDynamic, 1};
      auto tensor = TensorArgDesc::create(
          ElementType::F16, {TensorArgDesc::kDynamic, 4},
          explicitStrides ? std::optional<llvm::ArrayRef<int64_t>>(strides)
                          : std::nullopt);
      ASSERT_TRUE(tensor.ok());
      auto original = TensorIRArtifact::create(
          "tileir", TileIRBytecode{{'b'}, version},
          *SmTarget::fromString("sm_100"), {{"kernel", false, std::nullopt}},
          {{"entry", {ArgDesc(*tensor)}}}, makeHost());
      ASSERT_TRUE(original.ok());
      auto bytes = serializeArtifact(**original);
      ASSERT_TRUE(bytes.ok());
      auto decoded = deserializeArtifact((*bytes)->getMemBufferRef());
      ASSERT_TRUE(decoded.ok());
      EXPECT_EQ(**decoded, **original);
    }
  }
}

TEST(ArtifactCodecTest, IndependentEntrypointsAndKernels) {
  auto artifact = TensorIRArtifact::create(
      "multiple", Cubin{{'c'}}, *SmTarget::fromString("sm_100a"),
      {{"first", true, std::array<int32_t, 3>{4, 2, 1}},
       {"second", false, std::nullopt}},
      {makeEntry()}, makeHost());
  ASSERT_TRUE(artifact.ok());
  auto bytes = serializeArtifact(**artifact);
  auto decoded = deserializeArtifact((*bytes)->getMemBufferRef());
  ASSERT_TRUE(decoded.ok());
  EXPECT_EQ((*decoded)->getKernels().size(), 2u);
  EXPECT_EQ((*decoded)->getKernels()[0].staticGrid,
            (std::array<int32_t, 3>{4, 2, 1}));
  EXPECT_FALSE((*decoded)->getKernels()[1].staticGrid);
  EXPECT_EQ((*decoded)->getEntrypoints().size(), 1u);
  EXPECT_EQ(**decoded, **artifact);
}

TEST(ArtifactCodecTest, RejectsInvalidArtifactContracts) {
  auto create = [](HostModule host, std::vector<Kernel> kernels,
                   std::vector<Entrypoint> entries) {
    return TensorIRArtifact::create(
        "module", Cubin{{'c'}}, *SmTarget::fromString("sm_100a"),
        std::move(kernels), std::move(entries), std::move(host));
  };
  EXPECT_FALSE(
      create({}, {{"kernel", false, std::nullopt}}, {makeEntry()}).ok());
  EXPECT_FALSE(create(makeHost(), {}, {makeEntry()}).ok());
  EXPECT_FALSE(create(makeHost(), {{"kernel", false, std::nullopt}}, {}).ok());
  EXPECT_FALSE(
      create(makeHost(),
             {{"kernel", false, std::nullopt}, {"kernel", true, std::nullopt}},
             {makeEntry()})
          .ok());
  EXPECT_FALSE(create(makeHost(),
                      {{"kernel", false, std::array<int32_t, 3>{4, 0, 1}}},
                      {makeEntry()})
                   .ok());
  EXPECT_FALSE(create(makeHost(), {{"kernel", false, std::nullopt}},
                      {makeEntry(), makeEntry()})
                   .ok());
  auto entry = makeEntry();
  entry.name.clear();
  EXPECT_FALSE(
      create(makeHost(), {{"kernel", false, std::nullopt}}, {entry}).ok());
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

  auto artifactOr = TensorIRArtifact::create(
      "packed_kernel", Cubin{{'f', 'p', '4'}}, SmTarget::sm100a(),
      {{"packed_func", false, std::nullopt}},
      {{"entry", {fp4Tensor, e8m0Scalar}}}, makeHost());
  ASSERT_TRUE(artifactOr.ok()) << artifactOr.status().message();

  auto bytesOr = tensor_ir::rt::serializeArtifact(**artifactOr);
  ASSERT_TRUE(bytesOr.ok()) << bytesOr.status().message();
  auto restoredOr =
      tensor_ir::rt::deserializeArtifact((*bytesOr)->getMemBufferRef());
  ASSERT_TRUE(restoredOr.ok()) << restoredOr.status().message();
  EXPECT_TRUE(**restoredOr == **artifactOr);
}

TEST(ArtifactCodecTest, RejectsOldVersionsAndCorruptBuffers) {
  namespace schema = tensor_ir::rt::schema;
  // Version 5 is current; its buffer is corrupt through a zero grid dimension.
  for (uint32_t version : {0u, 4u, 5u, 6u}) {
    flatbuffers::FlatBufferBuilder b;
    auto name = b.CreateString("module");
    auto code = schema::CreateCubin(b, b.CreateVector(std::vector<uint8_t>{1}));
    auto host =
        schema::CreateHostModule(b, b.CreateVector(std::vector<uint8_t>{1}),
                                 b.CreateString("x86_64-unknown-linux-gnu"));
    schema::GridDimensions zeroGrid(4, 0, 1);
    auto kernel = schema::CreateKernel(b, name, false,
                                       version == 5 ? &zeroGrid : nullptr);
    auto entry = schema::CreateEntrypoint(b, name);
    auto kernels = b.CreateVector(std::vector{kernel});
    auto entries = b.CreateVector(std::vector{entry});
    schema::SmTarget target(100, schema::ArchPortability::ArchConditional);
    auto artifact = schema::CreateTensorIRArtifact(
        b, version, name, &target, schema::DeviceModule::Cubin, code.Union(),
        kernels, host, entries);
    schema::FinishTensorIRArtifactBuffer(b, artifact);
    llvm::StringRef bytes(reinterpret_cast<const char *>(b.GetBufferPointer()),
                          b.GetSize());
    EXPECT_FALSE(deserializeArtifact(llvm::MemoryBufferRef(bytes, "old")).ok());
  }
  auto encoded = serializeArtifact(makeArtifact());
  ASSERT_TRUE(encoded.ok());
  auto bytes = (*encoded)->getBuffer();
  EXPECT_FALSE(
      deserializeArtifact(llvm::MemoryBufferRef(
                              bytes.take_front(bytes.size() / 2), "truncated"))
          .ok());
  EXPECT_FALSE(deserializeArtifact(llvm::MemoryBufferRef("bad", "bad")).ok());
}

TEST(ArtifactCodecTest, ValidatesArgumentDescriptors) {
  EXPECT_FALSE(ScalarArgDesc::create(static_cast<ElementType>(255)).ok());
  EXPECT_FALSE(TensorArgDesc::create(ElementType::F32, {-1}).ok());
  int64_t strides[] = {1};
  EXPECT_FALSE(TensorArgDesc::create(ElementType::F32, {4, 4}, strides).ok());
  EXPECT_TRUE(
      TensorArgDesc::create(ElementType::F32, {0, TensorArgDesc::kDynamic})
          .ok());
}

TEST(ArtifactCodecTest, RejectsInvalidComputeTargets) {
  namespace schema = tensor_ir::rt::schema;
  const std::optional<schema::SmTarget> targets[] = {
      std::nullopt, schema::SmTarget(0, schema::ArchPortability::Portable),
      schema::SmTarget(100, static_cast<schema::ArchPortability>(255))};
  for (const auto &target : targets) {
    flatbuffers::FlatBufferBuilder b;
    auto name = b.CreateString("module");
    auto code = schema::CreateCubin(b, b.CreateVector(std::vector<uint8_t>{1}));
    auto host =
        schema::CreateHostModule(b, b.CreateVector(std::vector<uint8_t>{1}),
                                 b.CreateString("x86_64-unknown-linux-gnu"));
    auto kernel = schema::CreateKernel(b, name, false);
    auto entry = schema::CreateEntrypoint(b, name);
    auto kernels = b.CreateVector(std::vector{kernel});
    auto entries = b.CreateVector(std::vector{entry});
    auto artifact = schema::CreateTensorIRArtifact(
        b, 5, name, target ? &*target : nullptr, schema::DeviceModule::Cubin,
        code.Union(), kernels, host, entries);
    schema::FinishTensorIRArtifactBuffer(b, artifact);
    flatbuffers::Verifier verifier(b.GetBufferPointer(), b.GetSize());
    ASSERT_TRUE(schema::VerifyTensorIRArtifactBuffer(verifier));
    llvm::StringRef bytes(reinterpret_cast<const char *>(b.GetBufferPointer()),
                          b.GetSize());
    auto result = deserializeArtifact(llvm::MemoryBufferRef(bytes, "invalid"));
    EXPECT_EQ(result.status().code(),
              mlir::nv_tensor_ir::StatusCode::kInvalidArgument);
  }
}
