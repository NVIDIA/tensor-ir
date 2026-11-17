// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Dialect/TensorIR.h"
#include "tensor_ir/Dialect/TensorIRAttrs.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"

#include "llvm/Support/raw_ostream.h"

#include <gtest/gtest.h>
#include <limits>
#include <string>

class TensorIRTests : public ::testing::Test {
protected:
  void SetUp() override {
    mlir::DialectRegistry registry;
    registry
        .insert<mlir::nv_tensor_ir::TensorIRDialect, mlir::func::FuncDialect>();
    mlirContext.appendDialectRegistry(registry);
    mlirContext.getOrLoadDialect<mlir::nv_tensor_ir::TensorIRDialect>();
  }

  mlir::OwningOpRef<mlir::ModuleOp> parseSplatModule() {
    const std::string moduleStr = R"MLIR(
      nv_tensor_ir.graph @test_splat() -> tensor<2x3x4xf32> {
        %constant = nv_tensor_ir.constant 2.5 : f32
        %splat = nv_tensor_ir.splat %constant : tensor<2x3x4xf32>
        results %splat : tensor<2x3x4xf32>
      }
      )MLIR";
    return mlir::parseSourceString<mlir::ModuleOp>(moduleStr, &mlirContext);
  }

  mlir::nv_tensor_ir::SplatOp findSplatOp(mlir::ModuleOp module) {
    auto graphOp = module.lookupSymbol("test_splat");
    if (!graphOp) {
      return {};
    }
    return mlir::dyn_cast<mlir::nv_tensor_ir::SplatOp>(graphOp->getRegion(0)
                                                           .front()
                                                           .getTerminator()
                                                           ->getOperand(0)
                                                           .getDefiningOp());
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

/// Test for MatmulOp::inferOutputFromInputIterSpaceMaps
TEST_F(TensorIRTests, MatmulInferOutputFromInputIterSpaceMaps) {
  const std::string moduleStr = R"MLIR(
    nv_tensor_ir.graph @test_matmul_infer(
        %arg0: tensor<10x15xf32> {nv_tensor_ir.iter_space_map = affine_map<(d0, d1, d2) -> (d0, d2)>},
        %arg1: tensor<15x20xf32> {nv_tensor_ir.iter_space_map = affine_map<(d0, d1, d2) -> (d2, d1)>}
      ) -> (tensor<10x20xf32>) {
      %matmul = matmul(%arg0, %arg1) : (tensor<10x15xf32>,
                                        tensor<15x20xf32>)
                                    -> tensor<10x20xf32>
      results %matmul: tensor<10x20xf32>
    }
    )MLIR";

  auto module =
      mlir::parseSourceString<mlir::ModuleOp>(moduleStr, &mlirContext);
  ASSERT_TRUE(module);

  auto graphOp = module->lookupSymbol("test_matmul_infer");
  ASSERT_NE(graphOp, nullptr);

  auto matmulOp =
      mlir::dyn_cast<mlir::nv_tensor_ir::MatmulOp>(graphOp->getRegion(0)
                                                       .front()
                                                       .getTerminator()
                                                       ->getOperand(0)
                                                       .getDefiningOp());
  ASSERT_NE(matmulOp, nullptr);

  // Infer output iteration space map from input maps: (d0, d1, d2) -> (d0, d1)
  auto outputMap = matmulOp.inferOutputFromInputIterSpaceMaps();
  ASSERT_TRUE(outputMap);
  EXPECT_EQ(outputMap.getNumInputs(), 3u);
  EXPECT_EQ(outputMap.getNumResults(), 2u);
}

TEST_F(TensorIRTests, ReductionSourceAttrSlice) {
  auto source = mlir::nv_tensor_ir::TensorSourceAttr::get(&mlirContext, 0, 0,
                                                          "(4,8):(8,1)", {});
  auto reduction = mlir::nv_tensor_ir::ReductionSourceAttr::get(
      &mlirContext, "(4,(8)):(8,(1))", source);

  // Rows 1 and 3: the slice is pushed down to the source dimension.
  auto sliced =
      mlir::dyn_cast_if_present<mlir::nv_tensor_ir::ReductionSourceAttr>(
          reduction.slice({1}, {4}, {2}));
  ASSERT_TRUE(sliced);
  EXPECT_EQ(sliced.getView(), "(2,(8)):(8,(1))");
  auto slicedSource =
      mlir::dyn_cast<mlir::nv_tensor_ir::TensorSourceAttr>(sliced.getSource());
  ASSERT_TRUE(slicedSource);
  EXPECT_EQ(slicedSource.getStaticOffset(), 8);
  EXPECT_EQ(slicedSource.getLayout(), "(2,8):(16,1)");

  // Slicing a dimension out of range is rejected.
  EXPECT_FALSE(reduction.slice({0}, {5}, {1}));
}

TEST_F(TensorIRTests, ReductionSourceAttrBroadcastsDynamicOuterDimension) {
  auto source = mlir::nv_tensor_ir::TensorSourceAttr::get(&mlirContext, 0, 0,
                                                          "(?,32):(32,1)", {0});
  auto reduction = mlir::nv_tensor_ir::ReductionSourceAttr::get(
      &mlirContext, "(?,1,(32)):(32,0,(1))", source);

  auto broadcast =
      mlir::dyn_cast_if_present<mlir::nv_tensor_ir::ReductionSourceAttr>(
          reduction.broadcast({mlir::ShapedType::kDynamic, 32}));
  ASSERT_TRUE(broadcast);
  EXPECT_EQ(broadcast.getView(), "(?,32,(32)):(32,0,(1))");
}

TEST_F(TensorIRTests, MatmulSourceAttrSlice) {
  auto lhs = mlir::nv_tensor_ir::TensorSourceAttr::get(&mlirContext, 0, 0,
                                                       "(4,8):(8,1)", {});
  auto rhs = mlir::nv_tensor_ir::TensorSourceAttr::get(&mlirContext, 1, 0,
                                                       "(8,2):(2,1)", {});
  auto matmul = mlir::nv_tensor_ir::MatmulSourceAttr::get(
      &mlirContext, "(4,2,8):(16,8,1)", 1, 4, 2, 8, lhs, rhs);

  // Rows 0 and 2 of the LHS: only the LHS source and M change.
  auto sliced = mlir::dyn_cast_if_present<mlir::nv_tensor_ir::MatmulSourceAttr>(
      matmul.slice({0, 0}, {4, 2}, {2, 1}));
  ASSERT_TRUE(sliced);
  EXPECT_EQ(sliced.getView(), "(2,2,8):(16,8,1)");
  EXPECT_EQ(sliced.getM(), 2);
  EXPECT_EQ(sliced.getN(), 2);
  auto slicedLhs =
      mlir::dyn_cast<mlir::nv_tensor_ir::TensorSourceAttr>(sliced.getLhs());
  ASSERT_TRUE(slicedLhs);
  EXPECT_EQ(slicedLhs.getLayout(), "(2,8):(16,1)");
  EXPECT_EQ(sliced.getRhs(), rhs);

  // Slicing a dimension out of range is rejected.
  EXPECT_FALSE(matmul.slice({0, 0}, {5, 2}, {1, 1}));
}

TEST_F(TensorIRTests, SplatInferInputFromOutputIterSpaceMap) {
  auto module = parseSplatModule();
  ASSERT_TRUE(module);
  auto splatOp = findSplatOp(*module);
  ASSERT_TRUE(splatOp);

  auto inputMap = splatOp.inferInputFromOutputIterSpaceMap(0);
  ASSERT_TRUE(inputMap);
  EXPECT_EQ(inputMap.getNumDims(), 3u);
  EXPECT_EQ(inputMap.getNumSymbols(), 0u);
  EXPECT_EQ(inputMap.getNumResults(), 0u);
}

TEST_F(TensorIRTests, SplatInferOutputFromInputIterSpaceMaps) {
  auto module = parseSplatModule();
  ASSERT_TRUE(module);
  auto splatOp = findSplatOp(*module);
  ASSERT_TRUE(splatOp);

  auto outputMap = splatOp.inferOutputFromInputIterSpaceMaps();
  ASSERT_TRUE(outputMap);
  EXPECT_EQ(outputMap.getNumDims(), 3u);
  EXPECT_EQ(outputMap.getNumSymbols(), 0u);
  EXPECT_EQ(outputMap.getNumResults(), 3u);
  EXPECT_TRUE(outputMap.isIdentity());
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

TEST_F(TensorIRTests, PolyExprAttrRoundTripsThroughPolyExpr) {
  using namespace mlir::nv_tensor_ir;
  PolyExprContext polyContext;
  // s0*s1^2 + 2*s1^4*s4^2 - 5
  PolyExpr s0 = PolyExpr::getSymbol(polyContext, 0);
  PolyExpr s1 = PolyExpr::getSymbol(polyContext, 1);
  PolyExpr s4 = PolyExpr::getSymbol(polyContext, 4);
  PolyExpr expr =
      s0.multiply(s1)
          .multiply(s1)
          .add(PolyExpr::getConstant(polyContext, 2)
                   .multiply(s1.multiply(s1).multiply(s1).multiply(s1))
                   .multiply(s4.multiply(s4)))
          .subtract(PolyExpr::getConstant(polyContext, 5));
  ASSERT_TRUE(expr);

  auto attr = PolyExprAttr::get(&mlirContext, expr);
  ASSERT_TRUE(attr);
  EXPECT_EQ(attr.getCoefficients(), llvm::ArrayRef<int64_t>({1, 2, -5}));
  EXPECT_EQ(attr.getOffsets(), llvm::ArrayRef<uint32_t>({0, 2, 4, 4}));
  EXPECT_EQ(attr.getVariables(), llvm::ArrayRef<uint32_t>({0, 1, 1, 4}));
  EXPECT_EQ(attr.getExponents(), llvm::ArrayRef<uint32_t>({1, 2, 4, 2}));

  // The attribute converts back, also in a different context.
  PolyExprContext otherContext;
  PolyExpr converted = attr.getExpr(otherContext);
  ASSERT_TRUE(converted);
  std::string text;
  llvm::raw_string_ostream os(text);
  converted.printStored(os);
  EXPECT_EQ(text, "s0*s1^2 + 2*s1^4*s4^2 - 5");
  EXPECT_EQ(attr.getExpr(polyContext), expr);

  // Equal polynomials are the same attribute.
  EXPECT_EQ(PolyExprAttr::get(&mlirContext, converted), attr);
  EXPECT_FALSE(attr.getConstantValue());
}

TEST_F(TensorIRTests, PolyExprAttrConstants) {
  using namespace mlir::nv_tensor_ir;
  PolyExprContext polyContext;
  auto zero = PolyExprAttr::get(&mlirContext, PolyExpr::getZero(polyContext));
  ASSERT_TRUE(zero);
  EXPECT_TRUE(zero.getCoefficients().empty());
  EXPECT_EQ(zero.getOffsets(), llvm::ArrayRef<uint32_t>({0}));
  EXPECT_EQ(zero.getConstantValue(), 0);

  auto constant =
      PolyExprAttr::get(&mlirContext, PolyExpr::getConstant(polyContext, -7));
  ASSERT_TRUE(constant);
  EXPECT_EQ(constant.getConstantValue(), -7);
}

TEST_F(TensorIRTests, PolyExprAttrRejectsUnrepresentableExpr) {
  using namespace mlir::nv_tensor_ir;
  PolyExprContext polyContext;
  EXPECT_FALSE(PolyExprAttr::get(&mlirContext, PolyExpr()));
  // 2^63 does not fit in int64_t.
  PolyExpr big = PolyExpr::getConstant(
      polyContext, llvm::DynamicAPInt(std::numeric_limits<int64_t>::max()) + 1);
  EXPECT_FALSE(PolyExprAttr::get(&mlirContext, big));
}

TEST_F(TensorIRTests, PolyExprAttrVerifiesCanonicalForm) {
  using namespace mlir::nv_tensor_ir;
  auto check = [&](llvm::ArrayRef<int64_t> coefficients,
                   llvm::ArrayRef<uint32_t> offsets,
                   llvm::ArrayRef<uint32_t> variables,
                   llvm::ArrayRef<uint32_t> exponents) {
    return mlir::succeeded(PolyExprAttr::verify(
        [&] { return mlir::emitError(mlir::UnknownLoc::get(&mlirContext)); },
        coefficients, offsets, variables, exponents));
  };
  // s0 + 2*s1 is canonical, 2*s1 + s0 is not.
  EXPECT_TRUE(check({1, 2}, {0, 1, 2}, {0, 1}, {1, 1}));
  EXPECT_FALSE(check({2, 1}, {0, 1, 2}, {1, 0}, {1, 1}));
  // Inconsistent offsets, zero coefficient, zero exponent, repeated variable.
  EXPECT_FALSE(check({1}, {0}, {}, {}));
  EXPECT_FALSE(check({0}, {0, 0}, {}, {}));
  EXPECT_FALSE(check({1}, {0, 1}, {0}, {0}));
  EXPECT_FALSE(check({1}, {0, 2}, {0, 0}, {1, 1}));
}

TEST_F(TensorIRTests, TensorSourceReshapeValidatesCompatibleShape) {
  auto source = mlir::nv_tensor_ir::TensorSourceAttr::get(&mlirContext, 3, 7,
                                                          "(2,3):(3,1)", {});

  auto reshaped = source.reshape({6});
  ASSERT_TRUE(reshaped);
  EXPECT_EQ(reshaped.getShape(), llvm::SmallVector<int64_t>({6}));
  EXPECT_FALSE(source.reshape({5}));
}

TEST_F(TensorIRTests, TensorSourceBroadcastValidatesShape) {
  auto source = mlir::nv_tensor_ir::TensorSourceAttr::get(&mlirContext, 0, 0,
                                                          "(1,4):(4,1)", {});

  auto broadcast = source.broadcast({3, 4});
  ASSERT_TRUE(broadcast);
  EXPECT_EQ(broadcast.getShape(), llvm::SmallVector<int64_t>({3, 4}));

  auto dynamicBroadcast =
      mlir::dyn_cast_if_present<mlir::nv_tensor_ir::TensorSourceAttr>(
          source.broadcast({mlir::ShapedType::kDynamic, 4}));
  ASSERT_TRUE(dynamicBroadcast);
  EXPECT_EQ(dynamicBroadcast.getShape(),
            llvm::SmallVector<int64_t>({mlir::ShapedType::kDynamic, 4}));

  EXPECT_TRUE(source.broadcast({1, 4}));
  EXPECT_FALSE(source.broadcast({1, 4, 1}));
  EXPECT_FALSE(source.broadcast({2, 5}));
}

TEST_F(TensorIRTests, TensorSourceTransposeReordersDynamicValues) {
  auto source = mlir::nv_tensor_ir::TensorSourceAttr::get(
      &mlirContext, 0, 0, "(?,?):(?,1)", {0, 1, 2});

  auto transposed =
      mlir::dyn_cast_if_present<mlir::nv_tensor_ir::TensorSourceAttr>(
          source.transpose({1, 0}));
  ASSERT_TRUE(transposed);
  EXPECT_EQ(transposed.getShape(),
            llvm::SmallVector<int64_t>(
                {mlir::ShapedType::kDynamic, mlir::ShapedType::kDynamic}));
  EXPECT_EQ(llvm::SmallVector<int32_t>(transposed.getDynamicValueMapping()),
            llvm::SmallVector<int32_t>({1, 0, 2}));
  EXPECT_FALSE(source.transpose({0}));
  EXPECT_FALSE(source.transpose({0, 0}));
  EXPECT_FALSE(source.transpose({-1, 0}));
}

TEST_F(TensorIRTests, TensorSourceSliceValidatesBounds) {
  auto source = mlir::nv_tensor_ir::TensorSourceAttr::get(&mlirContext, 2, 5,
                                                          "(8):(2)", {});

  auto sliced = mlir::dyn_cast_if_present<mlir::nv_tensor_ir::TensorSourceAttr>(
      source.slice({2}, {7}, {2}));
  ASSERT_TRUE(sliced);
  EXPECT_EQ(sliced.getStaticOffset(), 9);
  EXPECT_EQ(sliced.getShape(), llvm::SmallVector<int64_t>({3}));
  EXPECT_FALSE(source.slice({}, {}, {}));
  EXPECT_FALSE(source.slice({0}, {}, {}));
  EXPECT_FALSE(source.slice({0}, {4}, {}));
  EXPECT_FALSE(source.slice({-1}, {4}, {1}));
  EXPECT_FALSE(source.slice({3}, {3}, {1}));
  EXPECT_FALSE(source.slice({0}, {9}, {1}));
  EXPECT_FALSE(source.slice({0}, {4}, {0}));

  auto single = mlir::dyn_cast_if_present<mlir::nv_tensor_ir::TensorSourceAttr>(
      source.slice({2}, {3}, {1}));
  ASSERT_TRUE(single);
  EXPECT_EQ(single.getShape(), llvm::SmallVector<int64_t>({1}));

  auto dynamic = mlir::nv_tensor_ir::TensorSourceAttr::get(&mlirContext, 0, 0,
                                                           "(?):(1)", {0});
  EXPECT_FALSE(dynamic.slice({0}, {4}, {1}));
}

TEST_F(TensorIRTests, TensorSourceSlicesNestedLayouts) {
  auto source = mlir::nv_tensor_ir::TensorSourceAttr::get(
      &mlirContext, 0, 0, "((8,2)):((1,8))", {});

  auto withinRow = source.slice({2}, {7}, {2});
  ASSERT_TRUE(withinRow);
  EXPECT_EQ(withinRow.getShape(), llvm::SmallVector<int64_t>({3}));

  auto acrossRows = source.slice({1}, {16}, {2});
  ASSERT_TRUE(acrossRows);
  EXPECT_EQ(acrossRows.getShape(), llvm::SmallVector<int64_t>({8}));

  auto fourRows = mlir::nv_tensor_ir::TensorSourceAttr::get(
      &mlirContext, 0, 0, "((8,4)):((1,8))", {});
  auto onePerRow = fourRows.slice({0}, {17}, {16});
  ASSERT_TRUE(onePerRow);
  EXPECT_EQ(onePerRow.getShape(), llvm::SmallVector<int64_t>({2}));

  EXPECT_FALSE(fourRows.slice({2}, {18}, {3}));
}

TEST_F(TensorIRTests, TensorSourceNormalizePreservesDynamicValues) {
  auto scalar =
      mlir::nv_tensor_ir::TensorSourceAttr::get(&mlirContext, 0, 0, "1:0", {});
  auto normalizedScalar = scalar.normalize();
  ASSERT_TRUE(normalizedScalar);
  EXPECT_EQ(normalizedScalar.getShape(), llvm::SmallVector<int64_t>({1}));

  auto dynamic = mlir::nv_tensor_ir::TensorSourceAttr::get(&mlirContext, 0, 0,
                                                           "(?,4):(4,1)", {0});
  auto normalizedDynamic =
      mlir::dyn_cast_if_present<mlir::nv_tensor_ir::TensorSourceAttr>(
          dynamic.normalize());
  ASSERT_TRUE(normalizedDynamic);
  EXPECT_EQ(
      llvm::SmallVector<int32_t>(normalizedDynamic.getDynamicValueMapping()),
      llvm::SmallVector<int32_t>({0}));
}

TEST_F(TensorIRTests, CompositeSourcePropagatesTransformFailures) {
  auto first = mlir::nv_tensor_ir::TensorSourceAttr::get(&mlirContext, 0, 0,
                                                         "(2,4):(4,1)", {});
  auto second = mlir::nv_tensor_ir::TensorSourceAttr::get(&mlirContext, 1, 0,
                                                          "(2,4):(1,2)", {});
  auto composite = mlir::nv_tensor_ir::CompositeSourceAttr::get(
      &mlirContext, {first, second});

  ASSERT_TRUE(composite.reshape({8}));
  ASSERT_TRUE(composite.transpose({1, 0}));
  ASSERT_TRUE(composite.normalize());
  EXPECT_FALSE(composite.reshape({7}));
  EXPECT_FALSE(composite.broadcast({2, 5}));
  EXPECT_FALSE(composite.transpose({0, 0}));
  EXPECT_FALSE(composite.slice({}, {}, {}));
}

TEST_F(TensorIRTests, ConcatSourceTransformsAndTracksArguments) {
  auto first = mlir::nv_tensor_ir::TensorSourceAttr::get(&mlirContext, 0, 0,
                                                         "(2,4):(4,1)", {});
  auto second = mlir::nv_tensor_ir::TensorSourceAttr::get(&mlirContext, 1, 0,
                                                          "(3,4):(4,1)", {});
  auto concat = mlir::nv_tensor_ir::ConcatSourceAttr::get(&mlirContext, 0,
                                                          {first, second}, {});

  EXPECT_EQ(concat.getShape(), llvm::SmallVector<int64_t>({5, 4}));
  ASSERT_TRUE(concat.reshape({5, 2, 2}));
  EXPECT_FALSE(concat.reshape({4, 5}));
  ASSERT_TRUE(concat.broadcast({5, 4}));
  EXPECT_FALSE(concat.broadcast({6, 4}));

  auto transposed =
      mlir::dyn_cast_if_present<mlir::nv_tensor_ir::ConcatSourceAttr>(
          concat.transpose({1, 0}));
  ASSERT_TRUE(transposed);
  EXPECT_EQ(transposed.getDimension(), 1);
  EXPECT_EQ(transposed.getShape(), llvm::SmallVector<int64_t>({4, 5}));

  auto sliced = mlir::dyn_cast_if_present<mlir::nv_tensor_ir::ConcatSourceAttr>(
      concat.slice({2, 0}, {5, 4}, {1, 1}));
  ASSERT_TRUE(sliced);
  EXPECT_EQ(sliced.size(), 1u);
  EXPECT_EQ(llvm::SmallVector<int32_t>(sliced.getArgumentIndex()),
            llvm::SmallVector<int32_t>({1}));

  auto across = mlir::dyn_cast_if_present<mlir::nv_tensor_ir::ConcatSourceAttr>(
      concat.slice({1, 0}, {4, 4}, {1, 1}));
  ASSERT_TRUE(across);
  EXPECT_EQ(across.size(), 2u);

  auto complete =
      mlir::dyn_cast_if_present<mlir::nv_tensor_ir::ConcatSourceAttr>(
          concat.slice({0, 0}, {5, 4}, {1, 1}));
  ASSERT_TRUE(complete);
  EXPECT_TRUE(complete.getArgumentIndex().empty());

  ASSERT_TRUE(concat.normalize());
  EXPECT_FALSE(concat.slice({-1, 0}, {4, 4}, {1, 1}));

  auto broadcastFirst = mlir::nv_tensor_ir::TensorSourceAttr::get(
      &mlirContext, 0, 0, "(2,1):(1,0)", {});
  auto broadcastSecond = mlir::nv_tensor_ir::TensorSourceAttr::get(
      &mlirContext, 1, 0, "(3,1):(1,0)", {});
  auto broadcastConcat = mlir::nv_tensor_ir::ConcatSourceAttr::get(
      &mlirContext, 0, {broadcastFirst, broadcastSecond}, {});
  auto expanded = broadcastConcat.broadcast({5, 4});
  ASSERT_TRUE(expanded);
  EXPECT_EQ(expanded.getShape(), llvm::SmallVector<int64_t>({5, 4}));
}

TEST_F(TensorIRTests, ReductionSourceAccessorsAndTransforms) {
  auto source = mlir::nv_tensor_ir::TensorSourceAttr::get(
      &mlirContext, 0, 0, "(1,4,8):(32,8,1)", {});
  auto reduction = mlir::nv_tensor_ir::ReductionSourceAttr::get(
      &mlirContext, "(1,4,(8)):(32,8,(1))", source);

  EXPECT_EQ(reduction.getShape(), llvm::SmallVector<int64_t>({1, 4}));
  EXPECT_EQ(reduction.getReductionShape(), llvm::SmallVector<int64_t>({8}));
  EXPECT_EQ(reduction.getReductionSize(), 8);
  ASSERT_TRUE(reduction.reshape({2, 2}));
  ASSERT_TRUE(reduction.broadcast({6, 4}));
  ASSERT_TRUE(reduction.transpose({1, 0}));
  ASSERT_TRUE(reduction.normalize());
  // A slice selecting everything leaves the source unchanged.
  EXPECT_EQ(mlir::Attribute(reduction.slice({0, 0}, {1, 4}, {1, 1})),
            mlir::Attribute(reduction));
  // Out-of-range slices are rejected.
  EXPECT_FALSE(reduction.slice({0, 0}, {1, 5}, {1, 1}));
  EXPECT_FALSE(reduction.reshape({3}));
  EXPECT_FALSE(reduction.transpose({2, 0}));
}

TEST_F(TensorIRTests, MatmulSourceAccessorsAndTransforms) {
  auto lhs = mlir::nv_tensor_ir::TensorSourceAttr::get(&mlirContext, 0, 0,
                                                       "(2,8):(8,1)", {});
  auto rhs = mlir::nv_tensor_ir::TensorSourceAttr::get(&mlirContext, 1, 0,
                                                       "(8,4):(1,8)", {});
  auto matmul = mlir::nv_tensor_ir::MatmulSourceAttr::get(
      &mlirContext, "(2,4,(8)):(32,8,(1))", 1, 2, 4, 8, lhs, rhs);

  EXPECT_EQ(matmul.getShape(), llvm::SmallVector<int64_t>({2, 4}));
  EXPECT_EQ(matmul.getContractingShape(), llvm::SmallVector<int64_t>({8}));
  EXPECT_TRUE(mlir::succeeded(matmul.getLhsDimensionMap()));
  EXPECT_TRUE(mlir::succeeded(matmul.getRhsDimensionMap()));
  ASSERT_TRUE(matmul.reshape({1, 2, 4}));
  ASSERT_TRUE(matmul.broadcast({2, 4}));
  ASSERT_TRUE(matmul.transpose({1, 0}));
  ASSERT_TRUE(matmul.normalize());
  EXPECT_FALSE(matmul.reshape({3, 3}));
  EXPECT_FALSE(matmul.broadcast({3, 4}));
  EXPECT_FALSE(matmul.transpose({0, 0}));
}
