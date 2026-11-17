// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Exercise artifact construction contracts independently of FlatBuffers so
// rejection tests cannot pass merely because a serialized buffer is malformed.
#include "tensor_ir/Artifact/TensorIRArtifact.h"

#include "gtest/gtest.h"
#include <functional>
#include <string>

using mlir::nv_tensor_ir::SmTarget;
using mlir::nv_tensor_ir::StatusCode;
using tensor_ir::rt::ArgDesc;
using tensor_ir::rt::Cubin;
using tensor_ir::rt::DeviceImage;
using tensor_ir::rt::ElementType;
using tensor_ir::rt::HostModule;
using tensor_ir::rt::ScalarArgDesc;
using tensor_ir::rt::TensorArgDesc;
using tensor_ir::rt::TensorIRArtifact;
using tensor_ir::rt::TileIRBytecode;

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
}

TEST(ArtifactMetadataTest, BinaryAndHostEqualityIncludeAllValueFields) {
  TileIRBytecode unknown{{'b'}, std::nullopt};
  TileIRBytecode known{{'b'}, mlir::cuda_tile::BytecodeVersion()};
  TileIRBytecode otherBytes{{'c'}, known.version};
  EXPECT_TRUE(known == known);
  EXPECT_FALSE(unknown == known);
  EXPECT_FALSE(known == otherBytes);

  HostModule base{{'h'}, "x86_64-unknown-linux-gnu"};
  EXPECT_TRUE(base == base);
  EXPECT_FALSE(base == (HostModule{{'j'}, base.triple}));
  EXPECT_FALSE(base == (HostModule{base.bytes, "aarch64-unknown-linux-gnu"}));
}

TEST(ArtifactMetadataTest, ConstructionRejectsEmptyBinaryAndNames) {
  auto make = [&](std::string kernel, std::string function,
                  DeviceImage binary) {
    return TensorIRArtifact::create(
        std::move(kernel), std::move(binary), SmTarget::sm100a(),
        {{std::move(function), false, std::nullopt}}, {{"entry", {}}},
        HostModule{{'h'}, "x86_64-unknown-linux-gnu"});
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
  }
}

TEST(ArtifactMetadataTest, ConstructionRejectsEmbeddedNullHostTriple) {
  HostModule host{{'h'}, std::string("x86_64\0-linux", 13)};
  auto result = TensorIRArtifact::create("kernel", DeviceImage(Cubin{{'b'}}),
                                         SmTarget::sm100a(),
                                         {{"function", false, std::nullopt}},
                                         {{"host_entry", {}}}, std::move(host));
  EXPECT_EQ(result.status().code(), StatusCode::kInvalidArgument);
  EXPECT_EQ(result.status().message(),
            "TensorIRArtifact: invalid host module bytes or triple");
}
