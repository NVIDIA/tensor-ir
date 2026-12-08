// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Dialect/TensorIR.h"
#include "tensor_ir/Dialect/TensorIRAttrs.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"

#include <gtest/gtest.h>

class TensorIRTests : public ::testing::Test {
protected:
  void SetUp() override {
    mlir::DialectRegistry registry;
    registry
        .insert<mlir::nv_tensor_ir::TensorIRDialect, mlir::func::FuncDialect>();
    mlirContext.appendDialectRegistry(registry);
    mlirContext.getOrLoadDialect<mlir::nv_tensor_ir::TensorIRDialect>();
  }

protected:
  mlir::MLIRContext mlirContext;
};

TEST(TensorIRShapeUtilsTests, MergeEqualDimensions) {
  using mlir::ShapedType;
  using mlir::nv_tensor_ir::mergeEqualDimensions;

  EXPECT_EQ(*mergeEqualDimensions(ShapedType::kDynamic, 4), 4);
  EXPECT_EQ(*mergeEqualDimensions(4, ShapedType::kDynamic), 4);
  EXPECT_EQ(*mergeEqualDimensions(ShapedType::kDynamic, ShapedType::kDynamic),
            ShapedType::kDynamic);
  EXPECT_TRUE(mlir::failed(mergeEqualDimensions(2, 4)));
}

TEST_F(TensorIRTests, DynamicDimsOpInterfaceAccessors) {
  const std::string moduleStr = R"MLIR(
    nv_tensor_ir.graph @test_dynamic_dims(
        %value: f32, %rows: index, %cols: index) -> tensor<4x?x?xf32> {
      %splat = nv_tensor_ir.splat %value
          dynamic_dims(%rows, %cols) : tensor<4x?x?xf32>
      results %splat : tensor<4x?x?xf32>
    }
    )MLIR";
  auto module =
      mlir::parseSourceString<mlir::ModuleOp>(moduleStr, &mlirContext);
  ASSERT_TRUE(module);

  auto graphOp = module->lookupSymbol("test_dynamic_dims");
  ASSERT_NE(graphOp, nullptr);
  auto splatOp = mlir::cast<mlir::nv_tensor_ir::SplatOp>(graphOp->getRegion(0)
                                                             .front()
                                                             .getTerminator()
                                                             ->getOperand(0)
                                                             .getDefiningOp());
  auto dynamicDimsOp = mlir::cast<mlir::nv_tensor_ir::DynamicDimsOpInterface>(
      splatOp.getOperation());

  auto dynamicDims = dynamicDimsOp.getDynamicDims();
  ASSERT_EQ(dynamicDims.size(), 2u);
  EXPECT_FALSE(dynamicDimsOp.isDynamicDimOperand(splatOp->getOpOperand(0)));
  EXPECT_TRUE(dynamicDimsOp.isDynamicDimOperand(splatOp->getOpOperand(1)));
  EXPECT_TRUE(dynamicDimsOp.isDynamicDimOperand(splatOp->getOpOperand(2)));

  EXPECT_EQ(dynamicDimsOp.getDynamicDimIndex(/*resultNumber=*/0,
                                             /*dimension=*/1),
            0u);
  EXPECT_EQ(dynamicDimsOp.getDynamicDimIndex(/*resultNumber=*/0,
                                             /*dimension=*/2),
            1u);

  mlir::OpFoldResult staticDimension =
      dynamicDimsOp.getDimensionSize(/*resultNumber=*/0, /*dimension=*/0);
  ASSERT_TRUE(mlir::isa<mlir::Attribute>(staticDimension));
  EXPECT_EQ(mlir::cast<mlir::IntegerAttr>(
                mlir::cast<mlir::Attribute>(staticDimension))
                .getInt(),
            4);
  EXPECT_EQ(mlir::dyn_cast<mlir::Value>(
                dynamicDimsOp.getDimensionSize(/*resultNumber=*/0,
                                               /*dimension=*/1)),
            dynamicDims[0]);
  EXPECT_EQ(mlir::dyn_cast<mlir::Value>(
                dynamicDimsOp.getDimensionSize(/*resultNumber=*/0,
                                               /*dimension=*/2)),
            dynamicDims[1]);
}

TEST_F(TensorIRTests, ContractionDimensionAccessors) {
  const std::string moduleStr = R"MLIR(
    nv_tensor_ir.graph @permuted(
        %a: tensor<?x?x?x?x?xf32>, %b: tensor<?x?x?x?x?x?x?xf32>)
        -> tensor<?x?x?x?x?x?xf32> {
      %r = contraction(%a, %b)
          maps (k0, n0, b0, m0, k1, n1, b1, n2) ->
               (k1, b1, m0, b0, k0), (n2, b0, k0, n1, b1, k1, n0),
               (b1, b0, m0, n2, n0, n1)
          : (tensor<?x?x?x?x?xf32>, tensor<?x?x?x?x?x?x?xf32>)
            -> tensor<?x?x?x?x?x?xf32>
      results %r : tensor<?x?x?x?x?x?xf32>
    }
    nv_tensor_ir.graph @dot(%a: tensor<5x7xf32>, %b: tensor<7x5xf32>)
        -> tensor<f32> {
      %r = contraction(%a, %b) maps (k0, k1) -> (k0, k1), (k1, k0), ()
          : (tensor<5x7xf32>, tensor<7x5xf32>) -> tensor<f32>
      results %r : tensor<f32>
    }
    nv_tensor_ir.graph @outer(%a: tensor<2x3xf32>, %b: tensor<5xf32>)
        -> tensor<3x2x5xf32> {
      %r = contraction(%a, %b) maps (m0, n, m1) -> (m1, m0), (n), (m0, m1, n)
          : (tensor<2x3xf32>, tensor<5xf32>) -> tensor<3x2x5xf32>
      results %r : tensor<3x2x5xf32>
    }
    nv_tensor_ir.graph @scalar(%a: tensor<f32>, %b: tensor<f32>) -> tensor<f32> {
      %r = contraction(%a, %b) maps () -> (), (), ()
          : (tensor<f32>, tensor<f32>) -> tensor<f32>
      results %r : tensor<f32>
    }
  )MLIR";
  auto module =
      mlir::parseSourceString<mlir::ModuleOp>(moduleStr, &mlirContext);
  ASSERT_TRUE(module);

  struct ExpectedCounts {
    llvm::StringRef name;
    unsigned lhs, rhs, contracting;
  };
  for (const ExpectedCounts &expected : {ExpectedCounts{"permuted", 1, 3, 2},
                                         {"dot", 0, 0, 2},
                                         {"outer", 2, 1, 0},
                                         {"scalar", 0, 0, 0}}) {
    SCOPED_TRACE(expected.name.str());
    auto graph =
        module->lookupSymbol<mlir::nv_tensor_ir::GraphOp>(expected.name);
    ASSERT_TRUE(graph);
    auto op = mlir::cast<mlir::nv_tensor_ir::ContractionOp>(
        graph.getBody()->getOperations().front());
    EXPECT_EQ(op.getNumLhsProductDims(), expected.lhs);
    EXPECT_EQ(op.getNumRhsProductDims(), expected.rhs);
    EXPECT_EQ(op.getNumContractingDims(), expected.contracting);
    EXPECT_EQ(op.getLhsIndexingMap().getNumResults(),
              op.getA().getType().getRank());
    EXPECT_EQ(op.getRhsIndexingMap().getNumResults(),
              op.getB().getType().getRank());
    EXPECT_EQ(op.getResultIndexingMap().getNumResults(),
              op.getC().getType().getRank());
  }
}

TEST_F(TensorIRTests, MixedTiledMemoryMetadata) {
  using namespace mlir;
  using namespace mlir::nv_tensor_ir;
  auto module = parseSourceString<ModuleOp>(R"MLIR(
    func.func @mixed(%view: memref<64x?x256xf32, strided<[?, 256, 1], offset: ?>>,
                     %column: index) {
      %tile = nv_tensor_ir.load %view tile_indices [2, %column, 4],
          alignment 4, padding <zero> allow_tma false
          : memref<64x?x256xf32, strided<[?, 256, 1], offset: ?>> to tensor<8x8x8xf32>
      nv_tensor_ir.store %tile, %view tile_indices [%column, 3, %column], alignment 4
          : tensor<8x8x8xf32>, memref<64x?x256xf32, strided<[?, 256, 1], offset: ?>>
      return
    }
  )MLIR",
                                            &mlirContext);
  ASSERT_TRUE(module);
  LoadOp load;
  StoreOp store;
  module->walk([&](LoadOp op) { load = op; });
  module->walk([&](StoreOp op) { store = op; });
  OpBuilder builder(&mlirContext);
  auto index = [&](int64_t value) -> OpFoldResult {
    return builder.getI64IntegerAttr(value);
  };
  auto args = load->getBlock()->getArguments();
  EXPECT_EQ(load.getMixedIndices(),
            (SmallVector<OpFoldResult>{index(2), args[1], index(4)}));
  EXPECT_EQ(store.getMixedIndices(),
            (SmallVector<OpFoldResult>{args[1], index(3), args[1]}));

  builder.setInsertionPoint(load);
  auto rebuiltLoad =
      LoadOp::create(builder, load.getLoc(), load.getType(), load.getView(),
                     load.getMixedIndices(), load.getAlignmentAttr(),
                     load.getPaddingAttr(), load.getAllowTma());
  builder.setInsertionPoint(store);
  auto rebuiltStore = StoreOp::create(
      builder, store.getLoc(), store.getTile(), store.getView(),
      store.getMixedIndices(), store.getAlignmentAttr(), store.getAllowTma());
  auto checkMetadata = [](auto rebuilt, auto original) {
    EXPECT_EQ(rebuilt.getView(), original.getView());
    EXPECT_EQ(rebuilt.getMixedIndices(), original.getMixedIndices());
    EXPECT_EQ(rebuilt.getAlignmentAttr(), original.getAlignmentAttr());
  };
  checkMetadata(rebuiltLoad, load);
  checkMetadata(rebuiltStore, store);
  EXPECT_EQ(rebuiltLoad.getPaddingAttr(), load.getPaddingAttr());
  EXPECT_FALSE(rebuiltLoad.getAllowTma());
  EXPECT_TRUE(rebuiltStore.getAllowTma());
  EXPECT_TRUE(succeeded(verify(*module)));
  EXPECT_EQ(SmallVector<Value>(rebuiltLoad->getOperands()),
            SmallVector<Value>(load->getOperands()));
  EXPECT_EQ(SmallVector<Value>(rebuiltStore->getOperands()),
            SmallVector<Value>(store->getOperands()));
}
