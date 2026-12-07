// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/// Unit tests for the symbol table and the mixed-radix form helpers of the
/// iteration space analysis.

#include "llvm/Support/FormatVariadic.h"

#include "Internal.h"
#include "gtest/gtest.h"

using namespace mlir;
using namespace mlir::nv_tensor_ir;
using namespace mlir::nv_tensor_ir::iteration_space;

namespace {

/// Variables below 10 are params; the table creates symbols from 10.
class IterationSpaceSymbolsTest : public testing::Test {
protected:
  PolyExprContext context;
  IterSymbolTable table{context, /*firstId=*/10};

  /// Parses `text`, in which `{0}`, `{1}`, ... stand for the given symbols.
  template <typename... Ids>
  PolyExpr expr(const char *text, Ids... ids) {
    std::string formatted = llvm::formatv(text, ("s" + std::to_string(ids))...);
    PolyExpr result = PolyExpr::parse(context, formatted);
    EXPECT_TRUE(result) << formatted;
    return result;
  }
  PolyExpr constant(int64_t value) { return table.getConstant(value); }
  PolyExpr symbol(VariableId id) { return table.getSymbol(id); }
  VariableId input(int64_t extent) {
    return table.create(InputInfo{}, constant(extent));
  }
  /// Whether `actual` normalizes to `expected`.
  bool same(PolyExpr actual, PolyExpr expected) {
    return table.normalize(actual) == table.normalize(expected);
  }
};

TEST_F(IterationSpaceSymbolsTest, NormalizeSubstitutesDefinitionsTransitively) {
  VariableId a = input(6);
  VariableId b = input(6);
  VariableId c = input(6);
  ASSERT_TRUE(succeeded(table.define(a, expr("2*{0} + 1", b))));
  ASSERT_TRUE(succeeded(table.define(b, expr("{0} + s3", c))));
  EXPECT_TRUE(same(symbol(a), expr("2*{0} + 2*s3 + 1", c)));
}

TEST_F(IterationSpaceSymbolsTest, DefineRejectsCyclesRedefinitionAndParams) {
  VariableId a = input(4);
  VariableId b = input(4);
  ASSERT_TRUE(succeeded(table.define(a, symbol(b))));
  EXPECT_TRUE(failed(table.define(b, symbol(a))));
  EXPECT_TRUE(failed(table.define(a, constant(0))));
  EXPECT_TRUE(failed(table.define(/*param=*/3, symbol(b))));
  EXPECT_TRUE(table.isRoot(b));
}

TEST_F(IterationSpaceSymbolsTest, DefineStoresTheNormalizedDefinition) {
  // `a = b - a + 1` normalizes to `1` once `b = a` is substituted. Storing the
  // original would make `normalize(a)` recurse through `b` back to `a`.
  VariableId a = input(4);
  VariableId b = input(4);
  ASSERT_TRUE(succeeded(table.define(b, symbol(a))));
  ASSERT_TRUE(succeeded(table.define(a, expr("{0} - {1} + 1", b, a))));
  EXPECT_TRUE(same(symbol(a), constant(1)));
}

TEST_F(IterationSpaceSymbolsTest, RefineCreatesChildrenExceptUnitExtents) {
  VariableId a = input(24);
  auto children = table.refine(a, constant(0),
                               {{constant(6), constant(4)},
                                {constant(1), constant(1)},
                                {constant(1), constant(6)}});
  ASSERT_TRUE(succeeded(children));
  ASSERT_EQ(children->size(), 3u);
  EXPECT_FALSE((*children)[1]);
  VariableId high = *(*children)[0];
  VariableId low = *(*children)[2];
  EXPECT_EQ(table.get(high).getKind(), SymbolKind::Refined);
  EXPECT_EQ(table.get(low).as<RefinedInfo>().parent, a);
  EXPECT_TRUE(same(symbol(a), expr("6*{0} + {1}", high, low)));
  EXPECT_TRUE(failed(table.refine(a, constant(0), {})));
}

TEST_F(IterationSpaceSymbolsTest, AliasKeepsTheSymbolOfHigherPriority) {
  VariableId free = table.create(FreeInfo{}, constant(8));
  VariableId in = input(8);
  FailureOr<VariableId> kept = table.alias(free, in);
  ASSERT_TRUE(succeeded(kept));
  EXPECT_EQ(*kept, in);
  EXPECT_TRUE(same(symbol(free), symbol(in)));

  VariableId lhs = input(8);
  VariableId rhs = input(8);
  kept = table.alias(lhs, rhs);
  ASSERT_TRUE(succeeded(kept));
  EXPECT_EQ(*kept, lhs);
}

TEST_F(IterationSpaceSymbolsTest, AliasRejectsParamsAndDefinedSymbols) {
  VariableId a = input(4);
  VariableId b = input(4);
  VariableId c = input(4);
  EXPECT_TRUE(failed(table.alias(/*param=*/3, a)));
  EXPECT_TRUE(failed(table.alias(a, /*param=*/3)));
  ASSERT_TRUE(succeeded(table.define(a, symbol(c))));
  EXPECT_TRUE(failed(table.alias(a, b)));
  EXPECT_TRUE(failed(table.alias(b, a)));
  FailureOr<VariableId> same = table.alias(b, b);
  ASSERT_TRUE(succeeded(same));
  EXPECT_EQ(*same, b);
}

TEST_F(IterationSpaceSymbolsTest, RadixOrdersSymbolsSlowToFast) {
  VariableId a = input(4);
  VariableId b = input(6);
  FailureOr<Radix> radix = getRadix(table, expr("{0} + 6*{1}", b, a));
  ASSERT_TRUE(succeeded(radix));
  ASSERT_EQ(radix->size(), 2u);
  EXPECT_EQ((*radix)[0].symbol, a);
  EXPECT_EQ((*radix)[1].symbol, b);
  EXPECT_TRUE(same(getRadixExtent(table, *radix), constant(24)));
  EXPECT_TRUE(same(getForm(table, *radix), expr("6*{0} + {1}", a, b)));
  EXPECT_TRUE(succeeded(getRadix(table, constant(0))));
}

TEST_F(IterationSpaceSymbolsTest, RadixRejectsWhatIsNotMixedRadix) {
  VariableId a = input(4);
  VariableId b = input(6);
  EXPECT_TRUE(failed(getRadix(table, expr("4*{0} + {1}", a, b))));
  EXPECT_TRUE(failed(getRadix(table, expr("6*{0} + {1} + 1", a, b))));
  EXPECT_TRUE(failed(getRadix(table, expr("{0}*{1}", a, b))));
  EXPECT_TRUE(failed(getRadix(table, expr("2*{0}", a))));
}

TEST_F(IterationSpaceSymbolsTest, RadixAllowsParamsInCoefficients) {
  // s1 is a runtime extent.
  VariableId a = table.create(InputInfo{}, expr("s1"));
  VariableId b = table.create(InputInfo{}, expr("s1"));
  FailureOr<Radix> radix = getRadix(table, expr("s1*{0} + {1}", a, b));
  ASSERT_TRUE(succeeded(radix));
  EXPECT_EQ((*radix)[0].symbol, a);
  EXPECT_TRUE(same(getRadixExtent(table, *radix), expr("s1^2")));
}

TEST_F(IterationSpaceSymbolsTest, LinearCoefficient) {
  VariableId a = input(4);
  VariableId b = input(4);
  std::optional<PolyExpr> coefficient =
      getLinearCoefficient(expr("3*s2*{0} + 5*{0} + {1}", a, b), a);
  ASSERT_TRUE(coefficient);
  EXPECT_TRUE(same(*coefficient, expr("3*s2 + 5")));
  EXPECT_FALSE(getLinearCoefficient(expr("{0}^2", a), a));
}

TEST_F(IterationSpaceSymbolsTest, RegroupSplitsAndMergesSymbols) {
  VariableId a = input(4);
  VariableId b = input(6);
  // (4, 6) as (8, 3): 3 splits the fast 6, 8 takes its high part and the 4.
  Radix radix{{a, constant(4)}, {b, constant(6)}};
  SmallVector<PolyExpr> targets{constant(8), constant(3)};
  ASSERT_TRUE(succeeded(regroup(table, radix, targets, /*apply=*/false)));
  FailureOr<SmallVector<PolyExpr>> forms =
      regroup(table, radix, targets, /*apply=*/true);
  ASSERT_TRUE(succeeded(forms));
  EXPECT_FALSE(table.isRoot(b));
  // The elements are still in the same order.
  EXPECT_TRUE(same((*forms)[0].multiply(constant(3)).add((*forms)[1]),
                   expr("6*{0} + {1}", a, b)));
}

TEST_F(IterationSpaceSymbolsTest, RegroupFailsWhenRadicesDoNotAlign) {
  VariableId a = input(4);
  VariableId b = input(6);
  Radix radix{{a, constant(4)}, {b, constant(6)}};
  EXPECT_TRUE(failed(regroup(table, radix, {constant(3), constant(8)},
                             /*apply=*/false)));
  EXPECT_TRUE(table.isRoot(b));
}

TEST_F(IterationSpaceSymbolsTest, RegroupSkipsLeftoverUnitDigits) {
  VariableId a = input(1);
  Radix radix{{a, constant(1)}};
  FailureOr<SmallVector<PolyExpr>> forms =
      regroup(table, radix, {constant(1)}, /*apply=*/true);
  ASSERT_TRUE(succeeded(forms));
  ASSERT_EQ(forms->size(), 1u);
  EXPECT_TRUE(same((*forms)[0], constant(0)));
  // A leftover digit that is not a unit is still rejected.
  VariableId b = input(2);
  Radix wide{{b, constant(2)}};
  EXPECT_TRUE(failed(regroup(table, wide, {constant(1)}, /*apply=*/false)));
}

TEST_F(IterationSpaceSymbolsTest, PeelFixesAndRestrictsSymbols) {
  VariableId a = input(4);
  VariableId b = input(8);
  // Rows 1 and 2 of a 4x8 tensor seen as 32 elements: start 8, count 16.
  Radix radix{{a, constant(4)}, {b, constant(8)}};
  FailureOr<PolyExpr> form = peel(table, radix, 8, 1, 16, /*apply=*/true);
  ASSERT_TRUE(succeeded(form));
  FailureOr<Radix> result = getRadix(table, *form);
  ASSERT_TRUE(succeeded(result));
  ASSERT_EQ(result->size(), 2u);
  EXPECT_EQ((*result)[1].symbol, b);
  // a := 1 + t, with t the new row symbol.
  EXPECT_TRUE(same(symbol(a), symbol((*result)[0].symbol).add(constant(1))));
}

TEST_F(IterationSpaceSymbolsTest, PeelFailsForUnalignedSlices) {
  VariableId a = input(4);
  VariableId b = input(8);
  Radix radix{{a, constant(4)}, {b, constant(8)}};
  // Elements 4 to 11 cross a row boundary.
  EXPECT_TRUE(failed(peel(table, radix, 4, 1, 8, /*apply=*/false)));
}

// An empty dimension has no element to slice, and peel divides by extents.
TEST_F(IterationSpaceSymbolsTest, PeelFailsForEmptyDimensions) {
  VariableId a = input(4);
  VariableId b = input(0);
  Radix radix{{a, constant(4)}, {b, constant(0)}};
  EXPECT_TRUE(failed(peel(table, radix, 0, 1, 1, /*apply=*/false)));
  EXPECT_TRUE(failed(peel(table, radix, 0, 2, 2, /*apply=*/false)));
}

TEST_F(IterationSpaceSymbolsTest, PeelFailsForNonConstantExtents) {
  // The extent of `a` is a param: the arithmetic of a slice needs its value.
  VariableId a = table.create(InputInfo{}, symbol(3));
  Radix radix{{a, symbol(3)}};
  EXPECT_TRUE(failed(peel(table, radix, 0, 1, 1, /*apply=*/false)));
  EXPECT_TRUE(failed(peel(table, radix, 0, 1, 2, /*apply=*/false)));
  EXPECT_TRUE(table.isRoot(a));
}

TEST_F(IterationSpaceSymbolsTest, UnifyAliasesSingleSymbols) {
  VariableId a = input(8);
  VariableId b = table.create(FreeInfo{}, constant(8));
  FailureOr<PolyExpr> form = unify(table, symbol(a), symbol(b), constant(8));
  ASSERT_TRUE(succeeded(form));
  EXPECT_TRUE(same(*form, symbol(a)));
  EXPECT_TRUE(same(symbol(b), symbol(a)));
}

TEST_F(IterationSpaceSymbolsTest, UnifyBindsASingleSymbolToAForm) {
  VariableId a = input(4);
  VariableId b = input(6);
  VariableId c = input(24);
  FailureOr<PolyExpr> form =
      unify(table, expr("6*{0} + {1}", a, b), symbol(c), constant(24));
  ASSERT_TRUE(succeeded(form));
  EXPECT_TRUE(same(symbol(c), expr("6*{0} + {1}", a, b)));
}

TEST_F(IterationSpaceSymbolsTest, UnifySplitsToTheCommonRefinement) {
  // (4, 6) and (2, 12): suffix extents 6, 24 and 12, 24 form the chain
  // 6 | 12 | 24, so both become (2, 2, 6).
  VariableId a = input(4);
  VariableId b = input(6);
  VariableId c = input(2);
  VariableId d = input(12);
  FailureOr<PolyExpr> form = unify(table, expr("6*{0} + {1}", a, b),
                                   expr("12*{0} + {1}", c, d), constant(24));
  ASSERT_TRUE(succeeded(form));
  EXPECT_EQ(table.getNumFlattens(), 0u);
  EXPECT_TRUE(same(expr("6*{0} + {1}", a, b), expr("12*{0} + {1}", c, d)));
  FailureOr<Radix> radix = getRadix(table, *form);
  ASSERT_TRUE(succeeded(radix));
  EXPECT_EQ(radix->size(), 3u);
}

TEST_F(IterationSpaceSymbolsTest, UnifyAliasesSymbolsThatBothSidesShare) {
  // 4*a + b = 4*c + a holds for every point only if c = a and b = a: the
  // first alias eliminates a symbol that the second pair names.
  VariableId a = table.create(FreeInfo{}, constant(4));
  VariableId b = table.create(FreeInfo{}, constant(4));
  VariableId c = input(4);
  FailureOr<PolyExpr> form = unify(table, expr("4*{0} + {1}", a, b),
                                   expr("4*{0} + {1}", c, a), constant(16));
  ASSERT_TRUE(succeeded(form));
  EXPECT_TRUE(same(symbol(a), symbol(c)));
  EXPECT_TRUE(same(symbol(b), symbol(c)));
}

TEST_F(IterationSpaceSymbolsTest, UnifyFlattensUnalignedRadices) {
  // (4, 6) and (3, 8): 6 and 8 do not divide each other.
  VariableId a = input(4);
  VariableId b = input(6);
  VariableId c = input(3);
  VariableId d = input(8);
  FailureOr<PolyExpr> form = unify(table, expr("6*{0} + {1}", a, b),
                                   expr("8*{0} + {1}", c, d), constant(24));
  ASSERT_TRUE(succeeded(form));
  EXPECT_EQ(table.getNumFlattens(), 2u);
  EXPECT_TRUE(table.get(a).owner.has_value());
  EXPECT_TRUE(table.get(d).owner.has_value());
  FailureOr<Radix> radix = getRadix(table, *form);
  ASSERT_TRUE(succeeded(radix));
  EXPECT_EQ(radix->size(), 1u);
}

TEST_F(IterationSpaceSymbolsTest, UnifyFailsForDifferentTotals) {
  // (2, 6) and (4, 6) have extents 12 and 24: the forms cannot be equal.
  VariableId a = input(2);
  VariableId b = input(6);
  VariableId c = input(4);
  VariableId d = input(6);
  IterSymbolTable::Checkpoint checkpoint = table.checkpoint();
  EXPECT_TRUE(failed(unify(table, expr("6*{0} + {1}", a, b),
                           expr("6*{0} + {1}", c, d), constant(24))));
  table.rollback(checkpoint);
  EXPECT_TRUE(table.isRoot(a));
  EXPECT_TRUE(table.isRoot(c));
  EXPECT_EQ(table.getNumFlattens(), 0u);
}

TEST_F(IterationSpaceSymbolsTest, UnifyChecksBothRadixTotalsAgainstTheExtent) {
  // (2, 6) and (3, 8) have totals 12 and 24; the suffix extents 6 and 8 do
  // not divide each other, so only the totals reject this.
  VariableId a = input(2);
  VariableId b = input(6);
  VariableId c = input(3);
  VariableId d = input(8);
  IterSymbolTable::Checkpoint checkpoint = table.checkpoint();
  EXPECT_TRUE(failed(unify(table, expr("6*{0} + {1}", a, b),
                           expr("8*{0} + {1}", c, d), constant(24))));
  table.rollback(checkpoint);
  EXPECT_TRUE(table.isRoot(a));
  EXPECT_TRUE(table.isRoot(d));
}

TEST_F(IterationSpaceSymbolsTest, UnifyWithoutFlattenSucceedsWithoutPivots) {
  VariableId a = input(4);
  VariableId b = input(6);
  VariableId c = input(2);
  VariableId d = input(12);
  FailureOr<PolyExpr> form =
      unifyWithoutFlatten(table, expr("6*{0} + {1}", a, b),
                          expr("12*{0} + {1}", c, d), constant(24));
  ASSERT_TRUE(succeeded(form));
  EXPECT_EQ(table.getNumFlattens(), 0u);
  EXPECT_TRUE(same(expr("6*{0} + {1}", a, b), expr("12*{0} + {1}", c, d)));
}

TEST_F(IterationSpaceSymbolsTest,
       UnifyWithoutFlattenRollsBackWhenItNeedsAPivot) {
  // (4, 6) and (3, 8) can only be unified through pivots.
  VariableId a = input(4);
  VariableId b = input(6);
  VariableId c = input(3);
  VariableId d = input(8);
  size_t size = table.size();
  EXPECT_TRUE(
      failed(unifyWithoutFlatten(table, expr("6*{0} + {1}", a, b),
                                 expr("8*{0} + {1}", c, d), constant(24))));
  EXPECT_EQ(table.size(), size);
  EXPECT_EQ(table.getNumFlattens(), 0u);
  EXPECT_TRUE(table.isRoot(a));
  EXPECT_TRUE(table.isRoot(d));
}

TEST_F(IterationSpaceSymbolsTest, FlattenRequiresRootSymbols) {
  VariableId a = input(4);
  VariableId b = input(6);
  VariableId c = input(4);
  // Not mixed radix.
  EXPECT_TRUE(failed(table.flatten(expr("4*{0} + {1}", a, b), constant(24))));
  // The form is normalized first: `c` is `a`, so this is a form over `a` and
  // `b`, which become derived from the pivot.
  ASSERT_TRUE(succeeded(table.define(c, symbol(a))));
  ASSERT_TRUE(
      succeeded(table.flatten(expr("6*{0} + {1}", c, b), constant(24))));
  // `a` and `b` are derived now.
  EXPECT_TRUE(failed(table.flatten(expr("6*{0} + {1}", a, b), constant(24))));
  EXPECT_EQ(table.getNumFlattens(), 1u);
}

// The dry run of regroup and peel answers what the real call would: neither
// can refine a symbol derived from a pivot.
TEST_F(IterationSpaceSymbolsTest, RegroupAndPeelRejectDerivedSymbols) {
  VariableId a = input(4);
  VariableId b = input(6);
  ASSERT_TRUE(
      succeeded(table.flatten(expr("6*{0} + {1}", a, b), constant(24))));
  ASSERT_FALSE(table.isRoot(a));
  ASSERT_FALSE(table.isRoot(b));
  Radix radix{{a, constant(4)}, {b, constant(6)}};
  // (4, 6) as (8, 3) splits b.
  SmallVector<PolyExpr> targets{constant(8), constant(3)};
  EXPECT_TRUE(failed(regroup(table, radix, targets, /*apply=*/false)));
  EXPECT_TRUE(failed(regroup(table, radix, targets, /*apply=*/true)));
  // Rows 1 and 2 fix and restrict a.
  EXPECT_TRUE(failed(peel(table, radix, 6, 1, 12, /*apply=*/false)));
  EXPECT_TRUE(failed(peel(table, radix, 6, 1, 12, /*apply=*/true)));
  // A slice that keeps both symbols whole needs no refinement.
  EXPECT_TRUE(succeeded(peel(table, radix, 0, 1, 24, /*apply=*/false)));
}

TEST_F(IterationSpaceSymbolsTest, BindFormDefinesASymbolOrAPivot) {
  VariableId a = input(8);
  ASSERT_TRUE(succeeded(bindForm(table, symbol(a), constant(8), constant(5))));
  EXPECT_TRUE(same(symbol(a), constant(5)));
  EXPECT_EQ(table.getNumFlattens(), 0u);

  VariableId b = input(4);
  VariableId c = input(6);
  ASSERT_TRUE(succeeded(
      bindForm(table, expr("6*{0} + {1}", b, c), constant(24), constant(7))));
  EXPECT_EQ(table.getNumFlattens(), 1u);
  ASSERT_TRUE(table.get(b).owner.has_value());
  EXPECT_TRUE(same(symbol(*table.get(b).owner), constant(7)));

  EXPECT_TRUE(
      succeeded(bindForm(table, constant(0), constant(1), constant(0))));
  VariableId d = input(4);
  VariableId e = input(6);
  EXPECT_TRUE(failed(
      bindForm(table, expr("{0} + {1}", d, e), constant(24), constant(1))));
}

TEST_F(IterationSpaceSymbolsTest, DefiningADerivedSymbolPassesOwnership) {
  VariableId a = input(4);
  VariableId b = input(6);
  FailureOr<VariableId> pivot =
      table.flatten(expr("6*{0} + {1}", a, b), constant(24));
  ASSERT_TRUE(succeeded(pivot));
  VariableId c = input(4);
  ASSERT_TRUE(succeeded(table.define(a, symbol(c))));
  EXPECT_EQ(table.get(c).owner, *pivot);

  // A symbol derived from another pivot cannot take over.
  VariableId d = input(4);
  VariableId e = input(6);
  ASSERT_TRUE(
      succeeded(table.flatten(expr("6*{0} + {1}", d, e), constant(24))));
  EXPECT_TRUE(failed(table.define(b, symbol(e))));
}

TEST_F(IterationSpaceSymbolsTest, UnifyMergesPivotsOfEqualRadices) {
  // Two (4, 6) forms decoded from the pivots 8*p + q and 8*r + t.
  VariableId a = input(4);
  VariableId b = input(6);
  VariableId c = input(4);
  VariableId d = input(6);
  FailureOr<VariableId> lhs =
      table.flatten(expr("6*{0} + {1}", a, b), constant(24));
  FailureOr<VariableId> rhs =
      table.flatten(expr("6*{0} + {1}", c, d), constant(24));
  ASSERT_TRUE(succeeded(lhs) && succeeded(rhs));
  VariableId p = input(3);
  VariableId q = input(8);
  VariableId r = input(3);
  VariableId t = input(8);
  ASSERT_TRUE(succeeded(table.define(*lhs, expr("8*{0} + {1}", p, q))));
  ASSERT_TRUE(succeeded(table.define(*rhs, expr("8*{0} + {1}", r, t))));

  ASSERT_TRUE(succeeded(unify(table, symbol(a), symbol(c), constant(4))));
  EXPECT_EQ(table.getNumFlattens(), 2u);
  EXPECT_TRUE(same(symbol(c), symbol(a)));
  EXPECT_TRUE(same(symbol(d), symbol(b)));
  EXPECT_TRUE(same(symbol(*rhs), symbol(*lhs)));
}

TEST_F(IterationSpaceSymbolsTest, MergePivotsRequiresEqualRadices) {
  VariableId a = input(4);
  VariableId b = input(6);
  VariableId c = input(6);
  VariableId d = input(4);
  FailureOr<VariableId> lhs =
      table.flatten(expr("6*{0} + {1}", a, b), constant(24));
  FailureOr<VariableId> rhs =
      table.flatten(expr("4*{0} + {1}", c, d), constant(24));
  ASSERT_TRUE(succeeded(lhs) && succeeded(rhs));
  EXPECT_TRUE(failed(table.mergePivots(*lhs, *rhs)));
}

TEST_F(IterationSpaceSymbolsTest, RollbackRestoresTheTable) {
  VariableId a = input(4);
  VariableId b = input(4);
  IterSymbolTable::Checkpoint checkpoint = table.checkpoint();
  ASSERT_TRUE(succeeded(table.alias(a, b)));
  VariableId c = input(2);
  ASSERT_TRUE(succeeded(table.flatten(symbol(c), constant(2))));
  table.rollback(checkpoint);
  EXPECT_EQ(table.size(), 2u);
  EXPECT_EQ(table.getNumFlattens(), 0u);
  EXPECT_TRUE(table.isRoot(b));
  EXPECT_TRUE(same(symbol(b), symbol(b)));
  EXPECT_FALSE(same(symbol(a), symbol(b)));
}

// Rolling back undoes changes to the ownership and definitions of symbols
// that existed at the checkpoint, and checkpoints nest.
TEST_F(IterationSpaceSymbolsTest, RollbackUndoesNestedChangesToOldSymbols) {
  VariableId a = input(6);
  VariableId b = input(4);
  VariableId c = input(6);
  IterSymbolTable::Checkpoint outer = table.checkpoint();
  ASSERT_TRUE(
      succeeded(table.flatten(expr("4*{0} + {1}", a, b), constant(24))));
  IterSymbolTable::Checkpoint inner = table.checkpoint();
  // Eliminating the derived `a` in favor of `c` makes `c` derived as well.
  ASSERT_TRUE(succeeded(table.alias(c, a)));
  EXPECT_FALSE(table.isRoot(c));
  table.rollback(inner);
  EXPECT_TRUE(table.isRoot(c));
  EXPECT_FALSE(table.isRoot(a));
  EXPECT_FALSE(same(symbol(a), symbol(c)));
  table.rollback(outer);
  EXPECT_TRUE(table.isRoot(a));
  EXPECT_TRUE(table.isRoot(b));
  EXPECT_EQ(table.getNumFlattens(), 0u);
}

// define() requires the symbols of a derived symbol's definition to come from
// its own pivot, so it cannot relate symbols of two pivots; setDefinition()
// can, which is what mergePivots and the copy of a symbol with its definitions
// need. Like every change, it is undone by a rollback.
TEST_F(IterationSpaceSymbolsTest, SetDefinitionRelatesSymbolsOfTwoPivots) {
  VariableId a = input(4);
  VariableId b = input(6);
  VariableId c = input(4);
  VariableId d = input(6);
  ASSERT_TRUE(
      succeeded(table.flatten(expr("6*{0} + {1}", a, b), constant(24))));
  ASSERT_TRUE(
      succeeded(table.flatten(expr("6*{0} + {1}", c, d), constant(24))));
  EXPECT_TRUE(failed(table.define(c, symbol(a))));
  IterSymbolTable::Checkpoint checkpoint = table.checkpoint();
  table.setDefinition(c, symbol(a));
  EXPECT_TRUE(same(symbol(c), symbol(a)));
  table.rollback(checkpoint);
  EXPECT_FALSE(same(symbol(c), symbol(a)));
  EXPECT_FALSE(table.isRoot(c));
}

} // namespace
