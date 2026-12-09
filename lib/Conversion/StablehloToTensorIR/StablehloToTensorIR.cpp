// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/// Convert StableHLO (and CHLO) operations to TensorIR. See Passes.td for the
/// supported subset and deliberate semantics choices.

#include "tensor_ir/Conversion/StablehloToTensorIR/StablehloToTensorIR.h"

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MathExtras.h"

#include "Internal.h"
#include <utility>

namespace mlir::nv_tensor_ir {
#define GEN_PASS_DEF_STABLEHLOTOTENSORIRCONVERSIONPASS
#include "tensor_ir/Conversion/StablehloToTensorIR/Passes.h.inc"
} // namespace mlir::nv_tensor_ir

using namespace mlir;
using namespace mlir::nv_tensor_ir;
using namespace mlir::nv_tensor_ir::stablehlo_to_tensor_ir;

Type stablehlo_to_tensor_ir::convertElementType(Type type) {
  if (isa<FloatType>(type)) {
    return type;
  }
  auto integerType = dyn_cast<IntegerType>(type);
  if (!integerType) {
    return nullptr;
  }
  unsigned width = integerType.getWidth();
  if (integerType.isSignless() && width == 1) {
    return type;
  }
  if (width != 8 && width != 16 && width != 32 && width != 64) {
    return nullptr;
  }
  if (integerType.isSignless()) {
    return IntegerType::get(type.getContext(), width, IntegerType::Signed);
  }
  return type;
}

RankedTensorType
stablehlo_to_tensor_ir::getResultType(const TypeConverter &converter,
                                      Type type) {
  return dyn_cast_or_null<RankedTensorType>(converter.convertType(type));
}

bool stablehlo_to_tensor_ir::isSupportedArithmeticElementType(
    Type elementType) {
  return !isa<FloatType>(elementType) || isArithmeticFloatType(elementType);
}

void nv_tensor_ir::populateStablehloToTensorIRTypeConverter(
    TypeConverter &typeConverter) {
  typeConverter.addConversion([](IndexType type) { return type; });
  typeConverter.addConversion(
      [](IntegerType type) { return type.isSignless() ? Type(type) : Type(); });
  // Dynamic shapes are supported; TensorIR rejects tensor encodings.
  // 1D index tensors from shape-building ops (e.g. tensor.from_elements) map
  // to si64 tensors internally; graph boundaries still reject index tensors.
  typeConverter.addConversion([](RankedTensorType type) -> std::optional<Type> {
    Type elemType = type.getElementType();
    if (isa<IndexType>(elemType)) {
      if (type.getRank() != 1 || !type.hasStaticShape()) {
        return Type();
      }
      return RankedTensorType::get(
          type.getShape(),
          IntegerType::get(type.getContext(), 64, IntegerType::Signed));
    }
    Type convertedElem = convertElementType(elemType);
    if (!convertedElem) {
      return Type();
    }
    return RankedTensorType::get(type.getShape(), convertedElem);
  });
}

void nv_tensor_ir::populateStablehloToTensorIRConversionPatterns(
    const TypeConverter &typeConverter, RewritePatternSet &patterns) {
  populateElementwisePatterns(typeConverter, patterns);
  populateStructuralPatterns(typeConverter, patterns);
  populateDynamicShapePatterns(typeConverter, patterns);
  populateMatmulAndReducePatterns(typeConverter, patterns);
  populateGatherScatterPatterns(typeConverter, patterns);
}

void nv_tensor_ir::populateStablehloToTensorIRConversionTarget(
    ConversionTarget &target, const TypeConverter &typeConverter) {
  target.markUnknownOpDynamicallyLegal([](Operation *) { return false; });
  target.addLegalDialect<TensorIRDialect>();
  // Scalar arith ops are legal inside reduce_ud/scatter combiner regions and
  // for dynamic shape index computations in graph bodies; tensor-typed arith
  // ops are rejected everywhere.
  target.addDynamicallyLegalDialect<arith::ArithDialect>([](Operation *op) {
    auto isScalar = [](Type type) { return !isa<ShapedType>(type); };
    return llvm::all_of(op->getOperandTypes(), isScalar) &&
           llvm::all_of(op->getResultTypes(), isScalar);
  });
  target.addLegalOp<ModuleOp>();
  target.addDynamicallyLegalOp<ResultsOp>([&typeConverter](ResultsOp op) {
    return llvm::all_of(op.getOperandTypes(), [&](Type type) {
      return isa<RankedTensorType>(type) && typeConverter.isLegal(type);
    });
  });
}

static bool isDefaultLayout(ArrayRef<int64_t> minorToMajor) {
  int64_t rank = minorToMajor.size();
  return llvm::all_of(llvm::seq<int64_t>(0, rank), [&](int64_t dimension) {
    return minorToMajor[dimension] == rank - 1 - dimension;
  });
}

static std::optional<SmallVector<int64_t>> getLayout(DenseIntElementsAttr attr,
                                                     int64_t rank) {
  if (!attr || attr.getNumElements() != rank) {
    return std::nullopt;
  }
  SmallVector<int64_t> layout;
  layout.reserve(rank);
  SmallVector<bool> seen(rank, false);
  for (const APInt &value : attr.getValues<APInt>()) {
    if (value.getSignificantBits() > 64) {
      return std::nullopt;
    }
    int64_t dimension = value.getSExtValue();
    if (dimension < 0 || dimension >= rank || seen[dimension]) {
      return std::nullopt;
    }
    seen[dimension] = true;
    layout.push_back(dimension);
  }
  return layout;
}

static std::optional<SmallVector<int64_t>>
getLayoutStrides(ArrayRef<int64_t> shape, ArrayRef<int64_t> minorToMajor) {
  SmallVector<int64_t> strides(shape.size(), 1);
  int64_t stride = 1;
  for (auto [index, dimension] : llvm::enumerate(minorToMajor)) {
    strides[dimension] = stride;
    if (index + 1 >= minorToMajor.size()) {
      break;
    }
    int64_t extent = shape[dimension];
    if (stride == 0 || extent == 0) {
      stride = 0;
    } else if (ShapedType::isDynamic(stride) || ShapedType::isDynamic(extent)) {
      stride = ShapedType::kDynamic;
    } else if (llvm::MulOverflow(stride, extent, stride)) {
      return std::nullopt;
    }
  }
  return strides;
}

static constexpr StringLiteral kParameterLayoutsAttr =
    "mhlo.xla_entry_computation_parameter_layouts";
static constexpr StringLiteral kResultLayoutsAttr =
    "mhlo.xla_entry_computation_result_layout";

static FailureOr<ArrayAttr> applyBoundaryLayouts(func::FuncOp funcOp,
                                                 ArrayAttr attrs,
                                                 Attribute layoutsAttr,
                                                 TypeRange types,
                                                 StringRef attrName) {
  if (!layoutsAttr) {
    return attrs;
  }
  auto layouts = dyn_cast<ArrayAttr>(layoutsAttr);
  if (!layouts || layouts.size() != types.size()) {
    return funcOp.emitOpError("expected '")
           << attrName << "' to hold one layout for each of the "
           << types.size() << " tensors";
  }
  MLIRContext *context = funcOp.getContext();
  SmallVector<Attribute> result;
  result.reserve(types.size());
  for (auto [index, type] : llvm::enumerate(types)) {
    NamedAttrList dict;
    if (attrs) {
      if (auto existing = dyn_cast<DictionaryAttr>(attrs[index])) {
        dict.append(existing.getValue());
      }
    }
    auto tensorType = cast<RankedTensorType>(type);
    std::optional<SmallVector<int64_t>> layout = getLayout(
        dyn_cast<DenseIntElementsAttr>(layouts[index]), tensorType.getRank());
    if (!layout) {
      return funcOp.emitOpError("invalid layout in '")
             << attrName << "' for #" << index << ": " << layouts[index];
    }
    if (!isDefaultLayout(*layout) &&
        !llvm::is_contained(tensorType.getShape(), 0)) {
      std::optional<SmallVector<int64_t>> strides =
          getLayoutStrides(tensorType.getShape(), *layout);
      if (!strides) {
        return funcOp.emitOpError("layout strides overflow int64_t in '")
               << attrName << "' for #" << index;
      }
      dict.set(TensorIRDialect::getMemLayoutAttrName(),
               MemLayoutAttr::get(context, *strides));
    }
    result.push_back(dict.getDictionary(context));
  }
  return ArrayAttr::get(context, result);
}

static ArrayAttr applyBoundaryAlignment(MLIRContext *context, ArrayAttr attrs,
                                        size_t count, int64_t alignment) {
  StringAttr name =
      StringAttr::get(context, TensorIRDialect::getMemLayoutAttrName());
  SmallVector<Attribute> result;
  result.reserve(count);
  for (size_t index = 0; index < count; ++index) {
    NamedAttrList dict;
    if (attrs) {
      if (auto existing = dyn_cast<DictionaryAttr>(attrs[index])) {
        dict.append(existing.getValue());
      }
    }
    MemLayoutAttr layout;
    if (auto existing = dyn_cast_or_null<MemLayoutAttr>(dict.get(name))) {
      layout = MemLayoutAttr::get(context, existing.getStrides(),
                                  existing.getDivisibility(),
                                  existing.getWidths(), alignment);
    } else {
      layout = MemLayoutAttr::get(context, ArrayRef<int64_t>{}, alignment);
    }
    dict.set(name, layout);
    result.push_back(dict.getDictionary(context));
  }
  return ArrayAttr::get(context, result);
}

static func::FuncOp findEntryFunc(ModuleOp module) {
  if (func::FuncOp main = module.lookupSymbol<func::FuncOp>("main")) {
    return main;
  }
  func::FuncOp publicFunc;
  for (auto candidate : module.getOps<func::FuncOp>()) {
    if (!candidate.isPublic()) {
      continue;
    }
    if (publicFunc) {
      return nullptr;
    }
    publicFunc = candidate;
  }
  return publicFunc;
}

static bool isValidAlignment(int64_t alignment) {
  return alignment >= 0 && (alignment == 0 || llvm::isPowerOf2_64(alignment));
}

LogicalResult nv_tensor_ir::convertStablehloFuncToTensorIRGraph(
    func::FuncOp funcOp, const TypeConverter &typeConverter,
    bool applyEntryLayouts, int64_t alignment) {
  if (!isValidAlignment(alignment)) {
    return funcOp.emitOpError(
               "expected 'alignment' to be 0 or a power of two, but got ")
           << alignment;
  }
  if (funcOp.isExternal()) {
    return funcOp.emitOpError("an external function cannot be converted");
  }
  if (!llvm::hasSingleElement(funcOp.getBody())) {
    return funcOp.emitOpError("a multi-block function cannot be converted");
  }
  Block &entry = funcOp.getBody().front();
  if (!isa<func::ReturnOp>(entry.getTerminator())) {
    return funcOp.emitOpError("expected a func.return terminator");
  }

  auto isSupportedBoundaryTensor = [](Type originalType) {
    auto tensorType = dyn_cast<RankedTensorType>(originalType);
    return tensorType && !isa<IndexType>(tensorType.getElementType());
  };
  SmallVector<Type> inputs;
  inputs.reserve(entry.getNumArguments());
  for (BlockArgument arg : entry.getArguments()) {
    Type type = isSupportedBoundaryTensor(arg.getType())
                    ? typeConverter.convertType(arg.getType())
                    : Type();
    if (!type) {
      return funcOp.emitOpError("unsupported type for argument #")
             << arg.getArgNumber() << ": " << arg.getType();
    }
    inputs.push_back(type);
  }
  SmallVector<Type> results;
  results.reserve(funcOp.getNumResults());
  for (Type resType : funcOp.getResultTypes()) {
    Type converted = isSupportedBoundaryTensor(resType)
                         ? typeConverter.convertType(resType)
                         : Type();
    if (!converted) {
      return funcOp.emitOpError("unsupported result type");
    }
    results.push_back(converted);
  }

  ArrayAttr argAttrs = funcOp.getArgAttrsAttr();
  ArrayAttr resAttrs = funcOp.getResAttrsAttr();
  if (applyEntryLayouts) {
    if (auto module = funcOp->getParentOfType<ModuleOp>()) {
      FailureOr<ArrayAttr> newArgAttrs = applyBoundaryLayouts(
          funcOp, argAttrs, module->getAttr(kParameterLayoutsAttr),
          funcOp.getArgumentTypes(), kParameterLayoutsAttr);
      FailureOr<ArrayAttr> newResAttrs = applyBoundaryLayouts(
          funcOp, resAttrs, module->getAttr(kResultLayoutsAttr),
          funcOp.getResultTypes(), kResultLayoutsAttr);
      if (failed(newArgAttrs) || failed(newResAttrs)) {
        return failure();
      }
      argAttrs = *newArgAttrs;
      resAttrs = *newResAttrs;
    }
  }
  if (alignment != 0) {
    MLIRContext *context = funcOp.getContext();
    argAttrs =
        applyBoundaryAlignment(context, argAttrs, inputs.size(), alignment);
    resAttrs =
        applyBoundaryAlignment(context, resAttrs, results.size(), alignment);
  }

  OpBuilder builder(funcOp);
  auto graph =
      GraphOp::create(builder, funcOp.getLoc(), funcOp.getName(),
                      builder.getFunctionType(inputs, results), argAttrs,
                      resAttrs, funcOp.getSymVisibilityAttr());
  graph.getGraphBody().takeBody(funcOp.getBody());

  Block &body = graph.getGraphBody().front();
  for (auto [arg, type] : llvm::zip(body.getArguments(), inputs)) {
    arg.setType(type);
  }
  auto returnOp = cast<func::ReturnOp>(body.getTerminator());
  builder.setInsertionPoint(returnOp);
  ResultsOp::create(builder, returnOp.getLoc(), returnOp.getOperands());
  returnOp.erase();
  funcOp.erase();
  return success();
}

LogicalResult nv_tensor_ir::convertStablehloFuncsToTensorIRGraphs(
    ModuleOp module, const TypeConverter &typeConverter, int64_t alignment) {
  if (!isValidAlignment(alignment)) {
    return module.emitError(
               "expected 'alignment' to be 0 or a power of two, but got ")
           << alignment;
  }

  func::FuncOp entryFunc = findEntryFunc(module);
  SmallVector<std::pair<func::FuncOp, bool>> funcEntries;
  for (func::FuncOp funcOp : module.getOps<func::FuncOp>()) {
    funcEntries.emplace_back(funcOp, funcOp == entryFunc);
  }
  for (auto [funcOp, isEntry] : funcEntries) {
    if (failed(convertStablehloFuncToTensorIRGraph(funcOp, typeConverter,
                                                   isEntry, alignment))) {
      return failure();
    }
  }
  return success();
}

namespace {
class StablehloToTensorIRConversionPass
    : public nv_tensor_ir::impl::StablehloToTensorIRConversionPassBase<
          StablehloToTensorIRConversionPass> {
public:
  using StablehloToTensorIRConversionPassBase::
      StablehloToTensorIRConversionPassBase;

  void runOnOperation() override;
};
} // namespace

void StablehloToTensorIRConversionPass::runOnOperation() {
  ModuleOp module = getOperation();
  MLIRContext *context = &getContext();

  TypeConverter typeConverter;
  populateStablehloToTensorIRTypeConverter(typeConverter);

  if (failed(convertStablehloFuncsToTensorIRGraphs(module, typeConverter,
                                                   alignment))) {
    return signalPassFailure();
  }

  ConversionTarget target(*context);
  populateStablehloToTensorIRConversionTarget(target, typeConverter);

  RewritePatternSet patterns(context);
  populateStablehloToTensorIRConversionPatterns(typeConverter, patterns);
  if (failed(applyPartialConversion(module, target, std::move(patterns)))) {
    return signalPassFailure();
  }
}
