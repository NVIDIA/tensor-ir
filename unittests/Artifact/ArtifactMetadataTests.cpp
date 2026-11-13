// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Exercise artifact construction contracts independently of FlatBuffers so
// rejection tests cannot pass merely because a serialized buffer is malformed.
#include "tensor_ir/Artifact/TensorIRArtifact.h"

#include "gtest/gtest.h"
#include <functional>
#include <string>

using mlir::nv_tensor_ir::PersistenceMode;
using mlir::nv_tensor_ir::SmTarget;
using mlir::nv_tensor_ir::StatusCode;
using tensor_ir::rt::ArgDesc;
using tensor_ir::rt::Cubin;
using tensor_ir::rt::DeviceImage;
using tensor_ir::rt::ElementType;
using tensor_ir::rt::HostModule;
using tensor_ir::rt::KernelMetadata;
using tensor_ir::rt::KernelMetadataBuilder;
using tensor_ir::rt::ScalarArgDesc;
using tensor_ir::rt::TensorArgDesc;
using tensor_ir::rt::TensorIRArtifact;
using tensor_ir::rt::TileIRBytecode;

namespace {

KernelMetadataBuilder makeDynamicMetadata() {
  KernelMetadataBuilder builder;
  auto tensor = TensorArgDesc::create(
      ElementType::F32, {TensorArgDesc::kDynamic, TensorArgDesc::kDynamic});
  EXPECT_TRUE(tensor.ok());
  builder.args = std::vector<ArgDesc>{*tensor, *tensor};
  builder.numInputs = 1;
  builder.tileSizes = {4};
  builder.gridShape = {TensorArgDesc::kDynamic};
  builder.gridShapeDimMapping = {0};
  return builder;
}

struct MetadataMutation {
  const char *name;
  std::function<void(KernelMetadataBuilder &)> mutate;
};

} // namespace

TEST(ArtifactMetadataTest, DescriptorFactoriesRejectInvalidTypesAndStrides) {
  auto invalidType = static_cast<ElementType>(255);
  auto scalar = ScalarArgDesc::create(invalidType);
  EXPECT_EQ(scalar.status().code(), StatusCode::kInvalidArgument);
  EXPECT_EQ(scalar.status().message(),
            "scalar argument has an invalid element type");
  auto tensor = TensorArgDesc::create(invalidType, {4});
  EXPECT_EQ(tensor.status().code(), StatusCode::kInvalidArgument);
  EXPECT_EQ(tensor.status().message(),
            "tensor argument has an invalid element type");
  auto strides =
      TensorArgDesc::create(ElementType::F32, {4}, llvm::ArrayRef<int64_t>{-1});
  EXPECT_EQ(strides.status().code(), StatusCode::kInvalidArgument);
  EXPECT_EQ(
      strides.status().message(),
      "tensor argument shape and strides must be non-negative or kDynamic");
}

TEST(ArtifactMetadataTest, RejectsInvalidSchedulingAndGridCombinations) {
  struct InvalidMetadata {
    MetadataMutation input;
    const char *message;
  };
  const InvalidMetadata cases[] = {
      {{"NegativeInputCount", [](auto &builder) { builder.numInputs = -1; }},
       "numInputs is out of bounds"},
      {{"InvalidPersistence",
        [](auto &builder) {
          builder.persistence = static_cast<PersistenceMode>(255);
        }},
       "persistence mode is invalid"},
      {{"NegativeSmCount", [](auto &builder) { builder.smCount = -1; }},
       "smCount must not be negative"},
      {{"ZeroOccupancy", [](auto &builder) { builder.occupancy = 0; }},
       "occupancy must be at least 1"},
      {{"MissingDimensionMapping",
        [](auto &builder) { builder.gridShapeDimMapping.clear(); }},
       "gridShape and gridShapeDimMapping must have the same length"},
      {{"MissingTileSizes", [](auto &builder) { builder.tileSizes.clear(); }},
       "gridShape length must match tileSizes when gridShape is present"},
      {{"GridWithoutArguments",
        [](auto &builder) {
          builder.args.clear();
          builder.numInputs = 0;
        }},
       "gridShape must be empty when there are no arguments"},
      {{"NegativeGridTensor",
        [](auto &builder) { builder.gridShapeTensorIdx = -1; }},
       "gridShapeTensorIdx is out of bounds"},
      {{"NegativeStaticGrid",
        [](auto &builder) {
          builder.gridShape = {-1};
          builder.gridShapeDimMapping = {-1};
        }},
       "static gridShape entries must have a -1 dimension mapping"},
  };
  for (const auto &test : cases) {
    SCOPED_TRACE(test.input.name);
    auto builder = makeDynamicMetadata();
    test.input.mutate(builder);
    auto result = KernelMetadata::create(std::move(builder));
    EXPECT_EQ(result.status().code(), StatusCode::kInvalidArgument);
    EXPECT_EQ(result.status().message(), test.message);
  }
}

TEST(ArtifactMetadataTest, DynamicGridRequiresAnInBoundsTensorDimension) {
  const MetadataMutation cases[] = {
      {"ScalarGridSource",
       [](auto &builder) {
         builder.args = std::vector<ArgDesc>{
             ScalarArgDesc::create(ElementType::F32).value()};
       }},
      {"NegativeDimension",
       [](auto &builder) { builder.gridShapeDimMapping = {-1}; }},
      {"DimensionPastRank",
       [](auto &builder) { builder.gridShapeDimMapping = {2}; }},
  };
  for (const auto &test : cases) {
    SCOPED_TRACE(test.name);
    auto builder = makeDynamicMetadata();
    test.mutate(builder);
    auto result = KernelMetadata::create(std::move(builder));
    EXPECT_EQ(result.status().code(), StatusCode::kInvalidArgument);
    EXPECT_EQ(result.status().message(),
              "gridShapeDimMapping entry does not refer to a dynamic "
              "dimension of the grid-shape tensor");
  }
}

TEST(ArtifactMetadataTest, EqualityDistinguishesIndependentMetadataFields) {
  auto original = KernelMetadata::create(makeDynamicMetadata());
  ASSERT_TRUE(original.ok()) << original.status().message();
  EXPECT_EQ(original->totalKernelArgs, 6);
  EXPECT_EQ(original->getArgOffset(1), 3);
  auto copy = KernelMetadata::create(original->toBuilder());
  ASSERT_TRUE(copy.ok());
  EXPECT_EQ(*original, *copy);

  const MetadataMutation cases[] = {
      {"Arguments",
       [](auto &builder) {
         auto tensor =
             TensorArgDesc::create(ElementType::F16, {TensorArgDesc::kDynamic,
                                                      TensorArgDesc::kDynamic});
         builder.args = std::vector<ArgDesc>{*tensor, *tensor};
       }},
      {"TileSizes", [](auto &builder) { builder.tileSizes = {8}; }},
      {"InputCount", [](auto &builder) { builder.numInputs = 0; }},
      {"GridTensor", [](auto &builder) { builder.gridShapeTensorIdx = 1; }},
      {"GridShape",
       [](auto &builder) {
         builder.gridShape = {8};
         builder.gridShapeDimMapping = {-1};
       }},
      {"DimensionMapping",
       [](auto &builder) { builder.gridShapeDimMapping = {1}; }},
      {"Persistence",
       [](auto &builder) { builder.persistence = PersistenceMode::Static; }},
      {"SmCount", [](auto &builder) { builder.smCount = 2; }},
      {"Occupancy", [](auto &builder) { builder.occupancy = 2; }},
  };
  for (const auto &test : cases) {
    SCOPED_TRACE(test.name);
    auto builder = original->toBuilder();
    test.mutate(builder);
    auto changed = KernelMetadata::create(std::move(builder));
    ASSERT_TRUE(changed.ok()) << changed.status().message();
    EXPECT_FALSE(*original == *changed);
    EXPECT_FALSE(*changed == *original);
  }
}

TEST(ArtifactMetadataTest, TensorEqualityDistinguishesShapeAndStridePresence) {
  auto base = TensorArgDesc::create(ElementType::F32, {2, 4});
  auto shape = TensorArgDesc::create(ElementType::F32, {4, 2});
  auto explicitStrides = TensorArgDesc::create(ElementType::F32, {2, 4},
                                               llvm::ArrayRef<int64_t>{4, 1});
  auto otherStrides = TensorArgDesc::create(ElementType::F32, {2, 4},
                                            llvm::ArrayRef<int64_t>{1, 2});
  ASSERT_TRUE(base.ok() && shape.ok() && explicitStrides.ok() &&
              otherStrides.ok());
  EXPECT_FALSE(*base == *shape);
  EXPECT_FALSE(*base == *explicitStrides);
  EXPECT_FALSE(*explicitStrides == *otherStrides);
  EXPECT_EQ(base->totalArgs(), 1);
  EXPECT_EQ(explicitStrides->numDynStrides(), 0);
}

TEST(ArtifactMetadataTest, BinaryAndHostEqualityIncludeAllValueFields) {
  TileIRBytecode unknown{{'b'}, std::nullopt};
  TileIRBytecode known{{'b'}, mlir::cuda_tile::BytecodeVersion()};
  TileIRBytecode otherBytes{{'c'}, known.version};
  EXPECT_TRUE(known == known);
  EXPECT_FALSE(unknown == known);
  EXPECT_FALSE(known == otherBytes);

  HostModule base{{'h'}, 1, "x86_64-unknown-linux-gnu"};
  EXPECT_TRUE(base == base);
  EXPECT_FALSE(base == (HostModule{{'j'}, 1, base.triple}));
  EXPECT_FALSE(base == (HostModule{base.bytes, 2, base.triple}));
  EXPECT_FALSE(base ==
               (HostModule{base.bytes, 1, "aarch64-unknown-linux-gnu"}));
}

TEST(ArtifactMetadataTest, ConstructionRejectsEmptyBinaryAndNames) {
  auto metadata = KernelMetadata::create(makeDynamicMetadata());
  ASSERT_TRUE(metadata.ok());
  auto make = [&](std::string kernel, std::string function,
                  DeviceImage binary) {
    return TensorIRArtifact::create(std::move(kernel), std::move(function),
                                    std::move(binary), SmTarget::sm100a(),
                                    *metadata, std::nullopt);
  };
  auto emptyCubin = make("kernel", "function", Cubin{});
  auto emptyBytecode = make("kernel", "function", TileIRBytecode{});
  for (const auto *result : {&emptyCubin, &emptyBytecode}) {
    EXPECT_EQ(result->status().code(), StatusCode::kInvalidArgument);
    EXPECT_EQ(result->status().message(), "TensorIRArtifact: binary is empty");
  }
  auto missingKernel = make("", "function", Cubin{{'b'}});
  auto missingFunction = make("kernel", "", Cubin{{'b'}});
  for (const auto *result : {&missingKernel, &missingFunction}) {
    EXPECT_EQ(result->status().code(), StatusCode::kInvalidArgument);
    EXPECT_EQ(result->status().message(),
              "TensorIRArtifact: kernelName/funcName must not be empty");
  }
}

TEST(ArtifactMetadataTest, ConstructionRejectsEmbeddedNullHostTriple) {
  auto metadata = KernelMetadata::create(makeDynamicMetadata());
  ASSERT_TRUE(metadata.ok());
  HostModule host{{'h'}, 1, std::string("x86_64\0-linux", 13)};
  auto result = TensorIRArtifact::create(
      "kernel", "function", DeviceImage(Cubin{{'b'}}), SmTarget::sm100a(),
      *metadata, std::nullopt, false, std::move(host), "host_entry");
  EXPECT_EQ(result.status().code(), StatusCode::kInvalidArgument);
  EXPECT_EQ(result.status().message(),
            "TensorIRArtifact: invalid host module bytes or triple");
}

TEST(ArtifactMetadataTest, ConstructionWithoutDeviceRejectsKernelMetadata) {
  auto metadata = KernelMetadata::create(KernelMetadataBuilder{});
  ASSERT_TRUE(metadata.ok());
  auto make = [&](std::string function, const KernelMetadata &layout,
                  std::optional<std::array<int32_t, 3>> grid = std::nullopt,
                  bool usesPDL = false) {
    return TensorIRArtifact::create("host", std::move(function), std::nullopt,
                                    SmTarget::sm100a(), layout, grid, usesPDL);
  };
  EXPECT_TRUE(make("", *metadata).ok());
  EXPECT_FALSE(make("device_function", *metadata).ok());
  EXPECT_FALSE(make("", *metadata, std::array<int32_t, 3>{1, 1, 1}).ok());
  EXPECT_FALSE(make("", *metadata, std::nullopt, true).ok());

  KernelMetadataBuilder builder;
  builder.tileSizes = {4};
  auto scheduling = KernelMetadata::create(std::move(builder));
  ASSERT_TRUE(scheduling.ok());
  EXPECT_EQ(make("", *scheduling).status().code(),
            StatusCode::kInvalidArgument);
}
