// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Dialect/TensorIR.h"
#include "tensor_ir/Runtime/HostRuntimeAbi.h"
#include "tensor_ir/Transform/HostLoweringUtils.h"
#include "tensor_ir/Transform/Passes.h" // IWYU pragma: keep
#include "tensor_ir/Transform/TranslateToArtifact.h"

#include "mlir/Analysis/DataLayoutAnalysis.h"
#include "mlir/Conversion/LLVMCommon/MemRefBuilder.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/Iterators.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"

#include <limits>

namespace mlir::nv_tensor_ir {
#define GEN_PASS_DEF_HOSTABIBRIDGEPASS
#include "tensor_ir/Transform/Passes.h.inc"
} // namespace mlir::nv_tensor_ir

using namespace mlir;
using namespace mlir::nv_tensor_ir;

/// Insert an unrealized conversion cast to `type` if types differ.
static Value createUnrealizedCast(OpBuilder &b, Location loc, Type type,
                                  Value value) {
  if (type == value.getType()) {
    return value;
  }
  return UnrealizedConversionCastOp::create(b, loc, TypeRange{type},
                                            ValueRange{value})
      .getResult(0);
}

template <typename Successor = RegionSuccessor>
static Successor getParentSuccessor(Operation *parent) {
  if constexpr (std::is_constructible_v<Successor, Operation *>) {
    return Successor(parent);
  } else {
    return Successor::parent();
  }
}

namespace {
constexpr int64_t kStatusArgumentMismatch = -2;

/// Decodes the TensorIRArgLayoutV1 array a host entry receives into the SSA
/// arguments of the host dispatch function. Device kernel parameters are built
/// per launch by `HostToLLVM` from each launch's own operands.
///
/// The arguments satisfy the compiled signature, so a static extent or stride
/// is a constant of the type and only the dynamic ones are read. A NULL stride
/// array stands for contiguous strides.
class ArgumentUnpacker {
public:
  ArgumentUnpacker(const HostLLVMTypeConverter &converter, RewriterBase &b,
                   Location loc, const DataLayout &layout, Value args)
      : b(b), loc(loc), layout(layout), args(args), converter(converter) {}

  /// Unpack the next argument of `type` into an SSA value for the host
  /// dispatch function.
  Value unpack(Type type) {
    ArgLayoutV1Reader arg(b, loc, layout, args, nextArgument++);
    if (auto memref = dyn_cast<MemRefType>(type)) {
      return unpackMemRef(memref, arg);
    }
    return unpackScalar(type, arg);
  }

private:
  Value constantI64(int64_t value) {
    return LLVM::ConstantOp::create(b, loc, b.getI64Type(), value);
  }

  /// Unpack a MemRefDescriptor with a zero offset.
  Value unpackMemRef(MemRefType type, const ArgLayoutV1Reader &arg) {
    auto descriptor =
        MemRefDescriptor::poison(b, loc, converter.convertType(type));
    Value base = arg.loadDataPointer(b, loc);
    descriptor.setAllocatedPtr(b, loc, base);
    descriptor.setAlignedPtr(b, loc, base);
    descriptor.setConstantOffset(b, loc, 0);

    SmallVector<Value> sizes = unpackSizes(type, arg);
    SmallVector<Value> strides = unpackStrides(type, arg, sizes);
    for (int dim = 0; dim < type.getRank(); ++dim) {
      descriptor.setSize(b, loc, dim, sizes[dim]);
      descriptor.setStride(b, loc, dim, strides[dim]);
    }
    return createUnrealizedCast(b, loc, type, descriptor);
  }

  SmallVector<Value> unpackSizes(MemRefType type,
                                 const ArgLayoutV1Reader &arg) {
    Value shapes;
    SmallVector<Value> sizes;
    for (int dim = 0; dim < type.getRank(); ++dim) {
      if (!type.isDynamicDim(dim)) {
        sizes.push_back(constantI64(type.getDimSize(dim)));
        continue;
      }
      if (!shapes) {
        shapes = arg.loadShapePointer(b, loc);
      }
      sizes.push_back(ArgLayoutV1Reader::loadArrayElement(b, loc, shapes, dim));
    }
    return sizes;
  }

  SmallVector<Value> unpackStrides(MemRefType type,
                                   const ArgLayoutV1Reader &arg,
                                   ArrayRef<Value> sizes) {
    SmallVector<int64_t> compiled;
    int64_t offset = 0;
    if (failed(type.getStridesAndOffset(compiled, offset))) {
      compiled.assign(type.getRank(), ShapedType::kDynamic);
    }
    SmallVector<int> dynamicDims;
    for (int dim = 0; dim < type.getRank(); ++dim) {
      if (ShapedType::isDynamic(compiled[dim])) {
        dynamicDims.push_back(dim);
      }
    }
    SmallVector<Value> strides(type.getRank());
    for (int dim = 0; dim < type.getRank(); ++dim) {
      if (!ShapedType::isDynamic(compiled[dim])) {
        strides[dim] = constantI64(compiled[dim]);
      }
    }
    if (dynamicDims.empty()) {
      return strides;
    }

    SmallVector<Value> contiguous(type.getRank());
    Value running = constantI64(1);
    for (int dim = type.getRank() - 1; dim >= 0; --dim) {
      contiguous[dim] = running;
      running = LLVM::MulOp::create(b, loc, running, sizes[dim]);
    }

    // The caller's stride array, when it supplies one, else contiguous strides.
    Value given = arg.loadStridePointer(b, loc);
    Value none = LLVM::ZeroOp::create(b, loc, given.getType());
    Value supplied =
        LLVM::ICmpOp::create(b, loc, LLVM::ICmpPredicate::ne, given, none);
    Block *current = b.getInsertionBlock();
    Block *rest = b.splitBlock(current, b.getInsertionPoint());
    SmallVector<Value> joined, fallback;
    for (int dim : dynamicDims) {
      joined.push_back(rest->addArgument(b.getI64Type(), loc));
      fallback.push_back(contiguous[dim]);
    }
    Block *loading = b.createBlock(rest);
    b.setInsertionPointToEnd(current);
    LLVM::CondBrOp::create(b, loc, supplied, loading, ValueRange{}, rest,
                           fallback);
    b.setInsertionPointToStart(loading);
    SmallVector<Value> loaded;
    for (int dim : dynamicDims) {
      loaded.push_back(ArgLayoutV1Reader::loadArrayElement(b, loc, given, dim));
    }
    LLVM::BrOp::create(b, loc, loaded, rest);
    b.setInsertionPointToStart(rest);
    for (auto [dim, value] : llvm::zip(dynamicDims, joined)) {
      strides[dim] = value;
    }
    if (!type.getLayout().isIdentity()) {
      Value zero = constantI64(0);
      if (llvm::is_contained(type.getShape(), 0)) {
        for (int dim : dynamicDims) {
          strides[dim] = zero;
        }
        return strides;
      }
      Value one = constantI64(1);
      Value empty;
      if (type.getNumDynamicDims() > 1 ||
          llvm::any_of(dynamicDims,
                       [&](int dim) { return !type.isDynamicDim(dim); })) {
        for (int dim = 0; dim < type.getRank(); ++dim) {
          if (!type.isDynamicDim(dim)) {
            continue;
          }
          Value isZero = LLVM::ICmpOp::create(b, loc, LLVM::ICmpPredicate::eq,
                                              sizes[dim], zero);
          empty = empty ? LLVM::OrOp::create(b, loc, empty, isZero).getResult()
                        : isZero;
        }
      }
      for (int dim : dynamicDims) {
        if (!type.isDynamicDim(dim)) {
          if (type.getDimSize(dim) == 1) {
            strides[dim] = zero;
          } else if (empty) {
            strides[dim] =
                LLVM::SelectOp::create(b, loc, empty, zero, strides[dim]);
          }
          continue;
        }
        Value single = LLVM::ICmpOp::create(b, loc, LLVM::ICmpPredicate::sle,
                                            sizes[dim], one);
        Value unobservable =
            empty ? LLVM::OrOp::create(b, loc, single, empty).getResult()
                  : single;
        strides[dim] =
            LLVM::SelectOp::create(b, loc, unobservable, zero, strides[dim]);
      }
    }
    return strides;
  }

  /// Unpack a scalar value from its value bits.
  Value unpackScalar(Type type, const ArgLayoutV1Reader &arg) {
    Value raw = arg.loadScalarBits(b, loc);
    Type loweredType = converter.convertType(type);
    unsigned width = loweredType.getIntOrFloatBitWidth();
    if (width < 64) {
      raw = LLVM::TruncOp::create(b, loc, b.getIntegerType(width), raw);
    }
    if (isa<FloatType>(loweredType)) {
      raw = LLVM::BitcastOp::create(b, loc, loweredType, raw);
    }
    return createUnrealizedCast(b, loc, type, raw);
  }

  RewriterBase &b;
  Location loc;
  const DataLayout &layout;
  Value args;
  const HostLLVMTypeConverter &converter;
  int32_t nextArgument = 0;
};
} // namespace

static SmallVector<func::FuncOp> collectHostEntrypoints(ModuleOp module) {
  SmallVector<func::FuncOp> entrypoints;
  for (func::FuncOp function : module.getOps<func::FuncOp>()) {
    if (function.isPublic() && !function.isDeclaration()) {
      entrypoints.push_back(function);
    }
  }
  return entrypoints;
}

/// Returns the entrypoint name recorded before bufferization, or the function
/// symbol when none was recorded. It names the exported host symbols.
static StringRef getEntrypointName(func::FuncOp entrypoint) {
  if (auto metadata = entrypoint->getAttrOfType<EntrypointMetadataAttr>(
          TensorIRDialect::getEntrypointMetadataAttrName())) {
    return metadata.getName();
  }
  return entrypoint.getName();
}

/// Returns the descriptor-level signature recorded before bufferization, or
/// the operand types after the runtime context when none was recorded.
static FunctionType getLogicalSignature(OpBuilder &b, func::FuncOp entrypoint) {
  if (auto metadata = entrypoint->getAttrOfType<EntrypointMetadataAttr>(
          TensorIRDialect::getEntrypointMetadataAttrName())) {
    return metadata.getSignature();
  }
  return b.getFunctionType(entrypoint.getArgumentTypes().drop_front(), {});
}

/// Build `tensor_ir_host_entry_<entrypoint>_v1` for each public host
/// entrypoint.
static LogicalResult emitTensorIRDispatchCIfaceWrappers(
    RewriterBase &b, ModuleOp module, ArrayRef<func::FuncOp> entrypoints,
    const HostLLVMTypeConverter &converter, const DataLayout &layout,
    ArrayRef<Attribute> checkSymbols) {
  SmallVector<Attribute> entrySymbols;
  for (func::FuncOp entrypoint : entrypoints) {
    assert(entrypoint.getNumArguments() > 0 &&
           entrypoint.getArgAttrOfType<UnitAttr>(
               0, TensorIRDialect::getRuntimeContextAttrName()) &&
           entrypoint.getNumResults() == 1 &&
           "public host functions take the runtime context and return a "
           "status");

    // Create the dispatch wrapper entrypoint.
    b.setInsertionPointToEnd(module.getBody());
    Location loc = entrypoint->getLoc();
    auto ptr = LLVM::LLVMPointerType::get(b.getContext());
    auto i32 = b.getI32Type();
    std::string name = TENSOR_IR_HOST_ENTRY_PREFIX +
                       getEntrypointName(entrypoint).str() +
                       TENSOR_IR_ENTRY_SUFFIX;
    entrySymbols.push_back(EntrypointMetadataAttr::get(
        b.getContext(), name, getLogicalSignature(b, entrypoint)));
    auto entry = func::FuncOp::create(
        b, loc, name, b.getFunctionType({ptr, ptr, i32}, {i32}));
    Block *start = entry.addEntryBlock();

    Block *mismatch = entry.addBlock();
    b.setInsertionPointToStart(mismatch);
    func::ReturnOp::create(
        b, loc,
        LLVM::ConstantOp::create(b, loc, i32, kStatusArgumentMismatch)
            .getResult());

    b.setInsertionPointToStart(start);
    Value matches = LLVM::ICmpOp::create(
        b, loc, LLVM::ICmpPredicate::eq, start->getArgument(2),
        LLVM::ConstantOp::create(
            b, loc, i32,
            static_cast<int64_t>(entrypoint.getNumArguments() - 1)));
    Block *body = b.splitBlock(start, b.getInsertionPoint());
    b.setInsertionPointToEnd(start);
    LLVM::CondBrOp::create(b, loc, matches, body, ValueRange{}, mismatch,
                           ValueRange{});
    b.setInsertionPointToStart(body);

    ArgumentUnpacker unpacker(converter, b, loc, layout, start->getArgument(1));

    SmallVector<Value> arguments{start->getArgument(0)};
    for (Type type : entrypoint.getArgumentTypes().drop_front()) {
      Value argument = unpacker.unpack(type);
      arguments.push_back(argument);
    }
    auto call = func::CallOp::create(b, loc, entrypoint, arguments);
    func::ReturnOp::create(b, loc, call.getResult(0));

    entrypoint.setPrivate();
  }
  entrySymbols.append(checkSymbols.begin(), checkSymbols.end());
  module->setAttr(TensorIRDialect::getNativeEntrypointsAttrName(),
                  b.getArrayAttr(entrySymbols));

  return success();
}

namespace {

/// The element type of an operand that `canStateCriteria` accepted.
::tensor_ir::rt::ElementType runtimeElementType(Type type) {
  std::optional<::tensor_ir::rt::ElementType> element =
      toRuntimeElementType(type);
  assert(element && "canStateCriteria screens unmapped element types");
  return *element;
}

class CheckEntryEmitter {
public:
  CheckEntryEmitter(RewriterBase &b, Location loc, const DataLayout &layout,
                    Value args, Value count, Block *unsupported,
                    StringRef entryName)
      : b(b), loc(loc), layout(layout), args(args), count(count),
        unsupported(unsupported), entryName(entryName) {}

  void beginOperand(int64_t index) { operand = index; }

  void emitLayoutVersion(Value version) {
    Value want = constantI32(TENSOR_IR_ARG_LAYOUT_VERSION_1);
    rejectUnless(compare(LLVM::ICmpPredicate::eq, version, want),
                 "kernel was compiled for a different runtime argument layout");
  }

  void emitArgumentCount(int64_t expected) {
    Value want = constantI32(expected);
    rejectUnless(compare(LLVM::ICmpPredicate::eq, count, want),
                 "expected " + Twine(expected) + " arguments");
  }

  void emitScalarArg(const ArgLayoutV1Reader &arg, Type operand) {
    Value want = constantI64(TENSOR_IR_ARG_KIND_SCALAR);
    Value actual = arg.loadTypeIndex(b, loc);
    rejectUnless(compare(LLVM::ICmpPredicate::eq, actual, want),
                 at("expected a scalar"));
    emitElementType(arg.loadScalarElementType(b, loc),
                    runtimeElementType(operand), operand);
  }

  /// Returns where a pointer argument rejoins, or null where the signature
  /// admits no pointer.
  Block *emitOperandForm(const ArgLayoutV1Reader &arg, bool pointerAccepted) {
    Value kind = arg.loadTypeIndex(b, loc);
    Value wantTensor = constantI64(TENSOR_IR_ARG_KIND_TENSOR);
    if (!pointerAccepted) {
      rejectUnless(compare(LLVM::ICmpPredicate::eq, kind, wantTensor),
                   at("expected a tensor"));
      return nullptr;
    }
    Value wantPointer = constantI64(TENSOR_IR_ARG_KIND_POINTER);
    Value isPointer = compare(LLVM::ICmpPredicate::eq, kind, wantPointer);
    Block *current = b.getInsertionBlock();
    Block *asTensor = b.splitBlock(current, b.getInsertionPoint());
    Region *region = current->getParent();
    Block *rejoin = b.createBlock(region, region->end());
    b.setInsertionPointToEnd(current);
    LLVM::CondBrOp::create(b, loc, isPointer, rejoin, ValueRange{}, asTensor,
                           ValueRange{});
    b.setInsertionPointToStart(asTensor);
    rejectUnless(compare(LLVM::ICmpPredicate::eq, kind, wantTensor),
                 at("expected a tensor or a pointer"));
    return rejoin;
  }

  void joinPointerBranch(Block *rejoin) {
    if (!rejoin) {
      return;
    }
    LLVM::BrOp::create(b, loc, rejoin);
    b.setInsertionPointToStart(rejoin);
  }

  /// A null data pointer passes: it carries no address to misalign.
  void emitAlignment(const ArgLayoutV1Reader &arg, int64_t alignment) {
    Value data = arg.loadDataPointer(b, loc);
    Value address = LLVM::PtrToIntOp::create(b, loc, b.getI64Type(), data);
    Value remainder =
        LLVM::URemOp::create(b, loc, address, constantI64(alignment));
    Value aligned = compare(LLVM::ICmpPredicate::eq, remainder, constantI64(0));
    Value isNull =
        LLVM::ICmpOp::create(b, loc, LLVM::ICmpPredicate::eq, data,
                             LLVM::ZeroOp::create(b, loc, data.getType()));
    Value holds = LLVM::OrOp::create(b, loc, isNull, aligned);
    rejectUnless(holds, at("data pointer must be aligned to " +
                           Twine(alignment) + " bytes"));
  }

  void emitTensorArg(const ArgLayoutV1Reader &arg, MemRefType memref,
                     MemLayoutAttr memLayout) {
    if (Value shapes = emitRank(arg, memref)) {
      SmallVector<Value> extents = emitExtents(arg, memref, shapes);
      emitStrides(arg, memref, memLayout, extents);
    }
    emitElementType(arg.loadElementType(b, loc),
                    runtimeElementType(memref.getElementType()),
                    memref.getElementType());
  }

private:
  void emitElementType(Value actual, ::tensor_ir::rt::ElementType expected,
                       Type spelled) {
    Value want = constantI64(static_cast<int64_t>(expected));
    std::string type;
    llvm::raw_string_ostream(type) << spelled;
    rejectUnless(compare(LLVM::ICmpPredicate::eq, actual, want),
                 at("element type must be " + Twine(type)));
  }

  /// Returns the shape array the extent criteria read, null at rank zero.
  Value emitRank(const ArgLayoutV1Reader &arg, MemRefType memref) {
    Value want = constantI32(memref.getRank());
    Value actual = arg.loadRank(b, loc);
    rejectUnless(compare(LLVM::ICmpPredicate::eq, actual, want),
                 at("rank must be " + Twine(memref.getRank())));
    if (memref.getRank() == 0) {
      return {};
    }
    Value shapes = arg.loadShapePointer(b, loc);
    rejectUnless(isNotNull(shapes), at("shape is missing"));
    return shapes;
  }

  SmallVector<Value> emitExtents(const ArgLayoutV1Reader &arg,
                                 MemRefType memref, Value shapes) {
    SmallVector<Value> extents;
    for (int32_t dim = 0; dim < memref.getRank(); ++dim) {
      Value extent = ArgLayoutV1Reader::loadArrayElement(b, loc, shapes, dim);
      extents.push_back(extent);
      rejectUnless(compare(LLVM::ICmpPredicate::sge, extent, constantI64(0)),
                   at("dimension " + Twine(dim) + " has a negative extent"));
      int64_t expected = memref.getDimSize(dim);
      if (!ShapedType::isDynamic(expected)) {
        rejectUnless(
            compare(LLVM::ICmpPredicate::eq, extent, constantI64(expected)),
            at("dimension " + Twine(dim) + " must have extent " +
               Twine(expected)));
      }
    }
    return extents;
  }

  /// A caller that supplies no stride array is read as contiguous.
  void emitStrides(const ArgLayoutV1Reader &arg, MemRefType memref,
                   MemLayoutAttr memLayout, ArrayRef<Value> extents) {
    SmallVector<int64_t> compiled;
    int64_t offset = 0;
    bool stated = succeeded(memref.getStridesAndOffset(compiled, offset));
    assert(stated && "layout must be strided; canStateCriteria screens it");
    (void)stated;
    bool fixed = isa<StridedLayoutAttr>(memref.getLayout());

    Value zero = constantI64(0);
    Value one = constantI64(1);
    Value empty;
    for (Value extent : extents) {
      Value isZero = compare(LLVM::ICmpPredicate::eq, extent, zero);
      empty = empty ? LLVM::OrOp::create(b, loc, empty, isZero).getResult()
                    : isZero;
    }
    SmallVector<Value> unobservable;
    for (Value extent : extents) {
      Value single = compare(LLVM::ICmpPredicate::sle, extent, one);
      Value skip = empty ? LLVM::OrOp::create(b, loc, single, empty).getResult()
                         : single;
      unobservable.push_back(skip);
    }

    SmallVector<Value> contiguous = emitContiguousStrides(extents);
    Value strides = arg.loadStridePointer(b, loc);

    Block *entry = b.getInsertionBlock();
    Block *rest = b.splitBlock(entry, b.getInsertionPoint());
    Region *region = entry->getParent();
    Block *supplied = b.createBlock(region, region->end());
    Block *implied = b.createBlock(region, region->end());

    b.setInsertionPointToEnd(entry);
    Value hasStrides = isNotNull(strides);
    LLVM::CondBrOp::create(b, loc, hasStrides, supplied, ValueRange{}, implied,
                           ValueRange{});

    b.setInsertionPointToStart(supplied);
    for (int32_t dim = 0; dim < memref.getRank(); ++dim) {
      Value given = ArgLayoutV1Reader::loadArrayElement(b, loc, strides, dim);
      Value nonneg = compare(LLVM::ICmpPredicate::sge, given, zero);
      Value validSign = LLVM::OrOp::create(b, loc, nonneg, unobservable[dim]);
      rejectUnless(validSign,
                   at("dimension " + Twine(dim) + " has a negative stride"));
      int64_t divisor = memLayout && memLayout.hasStrides()
                            ? memLayout.getDivisibility()[dim]
                            : 1;
      emitStrideMatches(given, unobservable[dim], contiguous[dim], fixed,
                        compiled[dim], divisor, dim);
    }
    LLVM::BrOp::create(b, loc, rest);

    b.setInsertionPointToStart(implied);
    for (int64_t dim = 0; dim < memref.getRank(); ++dim) {
      int64_t divisor = memLayout && memLayout.hasStrides()
                            ? memLayout.getDivisibility()[dim]
                            : 1;
      emitStrideMatches(contiguous[dim], unobservable[dim], contiguous[dim],
                        fixed, compiled[dim], divisor, dim);
    }
    LLVM::BrOp::create(b, loc, rest);

    b.setInsertionPointToStart(rest);
  }

  /// `given` must satisfy the signature's stride and divisibility constraints,
  /// unless `unobservable` holds (extent <= 1 or empty tensor).
  void emitStrideMatches(Value given, Value unobservable, Value contiguous,
                         bool fixed, int64_t compiled, int64_t divisor,
                         int64_t dim) {
    if (fixed && ShapedType::isDynamic(compiled)) {
      if (divisor > 1) {
        Value mask = constantI64(divisor - 1);
        Value low = LLVM::AndOp::create(b, loc, given, mask);
        Value zero = constantI64(0);
        Value divisible = compare(LLVM::ICmpPredicate::eq, low, zero);
        Value holds = LLVM::OrOp::create(b, loc, divisible, unobservable);
        rejectUnless(holds,
                     at("dimension " + Twine(dim) +
                        " stride must be a multiple of " + Twine(divisor)));
      }
      return;
    }
    Value want;
    if (!fixed) {
      want = contiguous;
    } else {
      want = constantI64(compiled);
    }
    if (given == want) {
      return;
    }
    Value matches = compare(LLVM::ICmpPredicate::eq, given, want);
    Value holds = LLVM::OrOp::create(b, loc, matches, unobservable);
    rejectUnless(holds,
                 fixed ? at("dimension " + Twine(dim) + " must have stride " +
                            Twine(compiled))
                       : at("dimension " + Twine(dim) + " must be contiguous"));
  }

  /// Row-major strides from the run-time extents. An overflowing product
  /// is answered unsupported.
  SmallVector<Value> emitContiguousStrides(ArrayRef<Value> extents) {
    int64_t rank = static_cast<int64_t>(extents.size());
    SmallVector<Value> strides(rank);
    Value running = constantI64(1);
    for (int64_t dim = rank - 1; dim >= 0; --dim) {
      strides[dim] = running;
      if (dim == 0) {
        break;
      }
      Value extent = extents[dim];
      Value empty = compare(LLVM::ICmpPredicate::eq, extent, constantI64(0));
      Value divisor =
          LLVM::SelectOp::create(b, loc, empty, constantI64(1), extent);
      Value headroom = LLVM::SDivOp::create(
          b, loc, constantI64(std::numeric_limits<int64_t>::max()), divisor);
      Value fits = compare(LLVM::ICmpPredicate::sle, running, headroom);
      Value noOverflow = LLVM::OrOp::create(b, loc, empty, fits);
      rejectUnless(noOverflow, at("shape is too large to compute strides"));
      running = LLVM::MulOp::create(b, loc, running, extent);
    }
    return strides;
  }

  Value compare(LLVM::ICmpPredicate predicate, Value lhs, Value rhs) {
    return LLVM::ICmpOp::create(b, loc, predicate, lhs, rhs);
  }

  Value isNotNull(Value pointer) {
    Value null = LLVM::ZeroOp::create(b, loc, pointer.getType());
    return compare(LLVM::ICmpPredicate::ne, pointer, null);
  }

  /// Continue in a fresh block when `holds`, otherwise answer with `message`.
  void rejectUnless(Value holds, const Twine &message) {
    Value text = emitMessage(message.str());
    Block *current = b.getInsertionBlock();
    Block *next = b.splitBlock(current, b.getInsertionPoint());
    b.setInsertionPointToEnd(current);
    LLVM::CondBrOp::create(b, loc, holds, next, ValueRange{}, unsupported,
                           ValueRange{text});
    b.setInsertionPointToStart(next);
  }

  std::string at(const Twine &what) const {
    return ("operand " + Twine(operand) + ": " + what).str();
  }

  Value emitMessage(StringRef text) {
    auto [slot, isNew] = messageSymbols.try_emplace(text);
    if (isNew) {
      slot->second = ("tensor_ir_check_message_" + entryName + "_" +
                      Twine(messageSymbols.size() - 1))
                         .str();
      std::string bytes = text.str();
      bytes.push_back('\0');
      auto module =
          b.getInsertionBlock()->getParentOp()->getParentOfType<ModuleOp>();
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToStart(module.getBody());
      auto type = LLVM::LLVMArrayType::get(b.getI8Type(), bytes.size());
      LLVM::GlobalOp::create(b, loc, type, /*isConstant=*/true,
                             LLVM::Linkage::Internal, slot->second,
                             b.getStringAttr(bytes));
    }
    return LLVM::AddressOfOp::create(
        b, loc, LLVM::LLVMPointerType::get(b.getContext()), slot->second);
  }

  Value constantI32(int64_t value) {
    return LLVM::ConstantOp::create(b, loc, b.getI32Type(),
                                    b.getI32IntegerAttr(value));
  }
  Value constantI64(int64_t value) {
    return LLVM::ConstantOp::create(b, loc, b.getI64Type(),
                                    b.getI64IntegerAttr(value));
  }

  RewriterBase &b;
  Location loc;
  const DataLayout &layout;
  Value args;
  Value count;
  Block *unsupported;
  std::string entryName;
  int64_t operand = 0;
  llvm::StringMap<std::string> messageSymbols;
};

} // namespace

/// A bare pointer supplies nothing, so the signature must leave nothing to
/// supply.
static bool pointerCanSupply(MemRefType memref) {
  if (!memref.hasStaticShape()) {
    return false;
  }
  if (!isa<StridedLayoutAttr>(memref.getLayout())) {
    return true;
  }
  SmallVector<int64_t> strides;
  int64_t offset = 0;
  if (failed(memref.getStridesAndOffset(strides, offset))) {
    return false;
  }
  return llvm::none_of(strides, ShapedType::isDynamic);
}

static bool canStateCriteria(func::FuncOp entrypoint) {
  ArrayRef<Type> operands = entrypoint.getArgumentTypes().drop_front();
  return llvm::all_of(operands, [](Type operand) {
    auto memref = dyn_cast<MemRefType>(operand);
    if (!memref) {
      return toRuntimeElementType(operand).has_value();
    }
    SmallVector<int64_t> strides;
    int64_t offset = 0;
    return toRuntimeElementType(memref.getElementType()).has_value() &&
           succeeded(memref.getStridesAndOffset(strides, offset));
  });
}

static void emitOperandCriteria(CheckEntryEmitter &emitter,
                                const ArgLayoutV1Reader &arg, Type operand,
                                MemLayoutAttr memLayout) {
  auto memref = dyn_cast<MemRefType>(operand);
  if (!memref) {
    emitter.emitScalarArg(arg, operand);
    return;
  }
  Block *pointerRejoin = emitter.emitOperandForm(arg, pointerCanSupply(memref));
  emitter.emitTensorArg(arg, memref, memLayout);
  emitter.joinPointerBranch(pointerRejoin);
  if (int64_t alignment = memLayout ? memLayout.getAlignment().value_or(1) : 1;
      alignment > 1) {
    emitter.emitAlignment(arg, alignment);
  }
}

/// Build `tensor_ir_check_support_<entrypoint>_v1` beside each launch entry.
static FailureOr<SmallVector<Attribute>>
emitTensorIRCheckSupportEntries(RewriterBase &b, ModuleOp module,
                                ArrayRef<func::FuncOp> entrypoints,
                                const DataLayout &layout) {
  SmallVector<Attribute> checkSymbols;
  for (func::FuncOp entrypoint : entrypoints) {
    if (!canStateCriteria(entrypoint)) {
      return entrypoint.emitOpError(
          "check entry requires a runtime element type and a strided layout "
          "for every argument");
    }
    b.setInsertionPointToEnd(module.getBody());
    Location loc = entrypoint->getLoc();
    auto ptr = LLVM::LLVMPointerType::get(b.getContext());
    auto i32 = b.getI32Type();

    std::string name = TENSOR_IR_CHECK_ENTRY_PREFIX +
                       getEntrypointName(entrypoint).str() +
                       TENSOR_IR_ENTRY_SUFFIX;
    auto entry = func::FuncOp::create(
        b, loc, name, b.getFunctionType({i32, ptr, i32}, {ptr}));
    Block *start = entry.addEntryBlock();

    Block *supported = entry.addBlock();
    b.setInsertionPointToStart(supported);
    func::ReturnOp::create(b, loc,
                           LLVM::ZeroOp::create(b, loc, ptr).getResult());
    Block *unsupported = entry.addBlock();
    Value reason = unsupported->addArgument(ptr, loc);
    b.setInsertionPointToStart(unsupported);
    func::ReturnOp::create(b, loc, reason);

    b.setInsertionPointToStart(start);
    Value version = start->getArgument(0);
    Value args = start->getArgument(1);
    Value count = start->getArgument(2);

    CheckEntryEmitter emitter(b, loc, layout, args, count, unsupported, name);
    emitter.emitLayoutVersion(version);

    ArrayRef<Type> operands = entrypoint.getArgumentTypes().drop_front();
    emitter.emitArgumentCount(operands.size());
    for (auto [index, operand] : llvm::enumerate(operands)) {
      emitter.beginOperand(index);
      ArgLayoutV1Reader arg(b, loc, layout, args, static_cast<int32_t>(index));
      auto memLayout = entrypoint.getArgAttrOfType<MemLayoutAttr>(
          index + 1, TensorIRDialect::getMemLayoutAttrName());
      emitOperandCriteria(emitter, arg, operand, memLayout);
    }
    cf::BranchOp::create(b, loc, supported);
    checkSymbols.push_back(EntrypointMetadataAttr::get(
        b.getContext(), name, getLogicalSignature(b, entrypoint)));
  }
  return checkSymbols;
}

/// Every defined host function takes the runtime context and returns a status.
/// Declarations and functions inside `gpu.module` keep their signatures.
static bool takesRuntimeContext(func::FuncOp function, ModuleOp module) {
  return function->getParentOp() == module && !function.isDeclaration();
}

/// Rebuild `op` with an additional leading result of `type`, like
/// `appendOpResults` in upstream OwnershipBasedBufferDeallocation.
static Operation *prependOpResult(RewriterBase &b, Operation *op, Type type) {
  SmallVector<Type> resultTypes{type};
  llvm::append_range(resultTypes, op->getResultTypes());
  Operation *newOp = Operation::create(
      op->getLoc(), op->getName(), resultTypes, op->getOperands(),
      op->getAttrDictionary(), op->getPropertiesStorage(), op->getSuccessors(),
      op->getNumRegions());
  for (auto [oldRegion, newRegion] :
       llvm::zip(op->getRegions(), newOp->getRegions())) {
    newRegion.takeBody(oldRegion);
  }
  b.setInsertionPoint(op);
  b.insert(newOp);
  b.replaceOp(op, newOp->getResults().drop_front());
  return newOp;
}

/// Prepend an empty dictionary to an optional per-argument or per-result
/// attribute array.
static ArrayAttr prependEmptyDictionary(Builder &b, ArrayAttr attrs) {
  if (!attrs) {
    return attrs;
  }
  SmallVector<Attribute> newAttrs{b.getDictionaryAttr({})};
  llvm::append_range(newAttrs, attrs);
  return b.getArrayAttr(newAttrs);
}

namespace {
/// Threads the runtime context and status through one host function, in the
/// style of upstream OwnershipBasedBufferDeallocation: a walk over the blocks
/// of the function applies the handler of every interface an op implements,
/// and the signature is updated afterwards. Callers and callees agree through
/// `takesRuntimeContext`, so functions can be processed in any order.
class RuntimeContextThreading {
public:
  RuntimeContextThreading(RewriterBase &b, SymbolTableCollection &symbolTables,
                          ModuleOp module, func::FuncOp function)
      : b(b), symbolTables(symbolTables), module(module), function(function) {}

  LogicalResult process();

private:
  /// The base case for the recursive template below.
  template <typename... T>
  std::enable_if_t<sizeof...(T) == 0, FailureOr<Operation *>>
  handleOp(Operation *op) {
    return op;
  }

  /// Apply the handlers of all interfaces in the template list that `op`
  /// implements, in list order, to `op` or to its replacement.
  template <typename InterfaceT, typename... InterfacesU>
  FailureOr<Operation *> handleOp(Operation *op) {
    Operation *next = op;
    if (auto concreteOp = dyn_cast<InterfaceT>(op)) {
      FailureOr<Operation *> result = handleInterface(concreteOp);
      if (failed(result)) {
        return failure();
      }
      next = *result;
    }
    return handleOp<InterfacesU...>(next);
  }

  LogicalResult verifyFunctionPreconditions();
  LogicalResult insertContextArgument();
  LogicalResult process(Block *block);

  /// Forward the context to a callee that takes it and rebuild the call with a
  /// leading status result.
  FailureOr<Operation *> handleInterface(CallOpInterface call);

  /// Report success (0) from the function's returns.
  FailureOr<Operation *>
  handleInterface(RegionBranchTerminatorOpInterface terminator);

  /// Branch to the failure block when a call returns a nonzero status. Runs
  /// after the walk because it splits blocks.
  void insertStatusChecks();
  Block *createFailureBlock();
  LogicalResult updateFunctionSignature();

  RewriterBase &b;
  SymbolTableCollection &symbolTables;
  ModuleOp module;
  func::FuncOp function;
  SmallVector<Value> statuses;
};
} // namespace

LogicalResult RuntimeContextThreading::process() {
  if (failed(verifyFunctionPreconditions()) ||
      failed(insertContextArgument())) {
    return failure();
  }
  WalkResult result =
      function->walk<WalkOrder::PostOrder, ForwardDominanceIterator<>>(
          [&](Block *block) {
            if (failed(process(block))) {
              return WalkResult::interrupt();
            }
            return WalkResult::advance();
          });
  if (result.wasInterrupted()) {
    return failure();
  }
  insertStatusChecks();
  return updateFunctionSignature();
}

LogicalResult RuntimeContextThreading::verifyFunctionPreconditions() {
  if (function.isPublic()) {
    for (Type type : function.getArgumentTypes()) {
      if (auto memref = dyn_cast<MemRefType>(type)) {
        SmallVector<int64_t> strides;
        int64_t offset;
        if (failed(memref.getStridesAndOffset(strides, offset)) ||
            offset != 0) {
          return function.emitOpError("public host memref arguments must have "
                                      "a statically zero offset");
        }
      }
    }
  }
  if (function.isPublic() && function.getNumResults() != 0) {
    return function.emitOpError(
        "expects a public host function to return nothing");
  }
  return success();
}

LogicalResult RuntimeContextThreading::insertContextArgument() {
  auto ptr = LLVM::LLVMPointerType::get(b.getContext());
  DictionaryAttr argAttrs = b.getDictionaryAttr(b.getNamedAttr(
      TensorIRDialect::getRuntimeContextAttrName(), b.getUnitAttr()));
  LogicalResult inserted = failure();
  b.modifyOpInPlace(function, [&] {
    inserted = function.insertArgument(0, ptr, argAttrs, function.getLoc());
  });
  if (failed(inserted)) {
    return function.emitOpError(
        "failed to insert the runtime context argument");
  }
  return success();
}

LogicalResult RuntimeContextThreading::process(Block *block) {
  for (Operation &op : llvm::make_early_inc_range(*block)) {
    FailureOr<Operation *> result =
        handleOp<CallOpInterface, RegionBranchTerminatorOpInterface>(&op);
    if (failed(result)) {
      return failure();
    }
  }
  return success();
}

FailureOr<Operation *>
RuntimeContextThreading::handleInterface(CallOpInterface call) {
  auto callee = dyn_cast_or_null<func::FuncOp>(
      call.resolveCallableInTable(&symbolTables));
  if (!callee || !takesRuntimeContext(callee, module)) {
    return call.getOperation();
  }
  // The status check splits the block containing the call.
  if (call->getParentOp() != function) {
    return call->emitOpError(
        "calls a function that takes the runtime context, so it must be "
        "directly in a func.func body; lower SCF to CF first");
  }

  SmallVector<Value> operands{function.getArgument(0)};
  llvm::append_range(operands, call.getArgOperands());
  b.modifyOpInPlace(call,
                    [&] { call.getArgOperandsMutable().assign(operands); });
  Operation *statusCall = prependOpResult(b, call, b.getI32Type());
  if (auto attrs = dyn_cast<ArgAndResultAttrsOpInterface>(statusCall)) {
    ArrayAttr argAttrs = prependEmptyDictionary(b, attrs.getArgAttrsAttr());
    ArrayAttr resAttrs = prependEmptyDictionary(b, attrs.getResAttrsAttr());
    b.modifyOpInPlace(statusCall, [&] {
      if (argAttrs) {
        attrs.setArgAttrsAttr(argAttrs);
      }
      if (resAttrs) {
        attrs.setResAttrsAttr(resAttrs);
      }
    });
  }
  statuses.push_back(statusCall->getResult(0));
  return statusCall;
}

FailureOr<Operation *> RuntimeContextThreading::handleInterface(
    RegionBranchTerminatorOpInterface terminator) {
  if (terminator->getParentOp() != function) {
    return terminator.getOperation();
  }
  b.setInsertionPoint(terminator);
  Value zero =
      arith::ConstantOp::create(b, terminator.getLoc(), b.getI32IntegerAttr(0));
  MutableOperandRange operands = terminator.getMutableSuccessorOperands(
      getParentSuccessor(function.getOperation()));
  SmallVector<Value> newOperands{zero};
  llvm::append_range(newOperands, operands.getAsOperandRange());
  b.modifyOpInPlace(terminator, [&] { operands.assign(newOperands); });
  return terminator.getOperation();
}

void RuntimeContextThreading::insertStatusChecks() {
  Block *failureBlock = nullptr;
  for (Value status : statuses) {
    if (!failureBlock) {
      failureBlock = createFailureBlock();
    }
    Operation *call = status.getDefiningOp();
    Location loc = call->getLoc();
    Block *before = call->getBlock();
    Block *continuation = b.splitBlock(before, std::next(call->getIterator()));
    b.setInsertionPointToEnd(before);
    Value zero = arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(0));
    Value isError =
        arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ne, status, zero);
    cf::CondBranchOp::create(b, loc, isError, failureBlock, ValueRange{status},
                             continuation, ValueRange{});
  }
}

/// Create a block at the end of the function that returns its `i32` status
/// argument, with poison for the function's existing results. The status
/// result is not part of the signature yet.
Block *RuntimeContextThreading::createFailureBlock() {
  OpBuilder::InsertionGuard guard(b);
  Location loc = function.getLoc();
  Region &body = function.getBody();
  Type i32 = b.getI32Type();
  Block *block = b.createBlock(&body, body.end(), TypeRange{i32}, {loc});
  SmallVector<Value> results{block->getArgument(0)};
  for (Type type : function.getResultTypes()) {
    Value poison = ub::PoisonOp::create(b, loc, type);
    results.push_back(poison);
  }
  func::ReturnOp::create(b, loc, results);
  return block;
}

LogicalResult RuntimeContextThreading::updateFunctionSignature() {
  LogicalResult inserted = failure();
  b.modifyOpInPlace(function, [&] {
    inserted = function.insertResult(0, b.getI32Type(), DictionaryAttr());
  });
  if (failed(inserted)) {
    return function.emitOpError("failed to insert the status result");
  }
  return success();
}

/// Add a leading runtime context argument (`!llvm.ptr` with the
/// `nv_tensor_ir.runtime_context` UnitAttr) and a leading `i32` status result
/// to every defined host function. Returns report success (0). Each call to a
/// defined host function forwards the caller's context and returns a nonzero
/// callee status from the caller, with poison for the caller's other results.
///
/// Public functions must return nothing. Calls to defined host functions must
/// be directly in the caller's body: structured control flow must already be
/// lowered to CF.
static LogicalResult addRuntimeContextArguments(RewriterBase &b,
                                                ModuleOp module) {
  SymbolTableCollection symbolTables;
  for (func::FuncOp function : module.getOps<func::FuncOp>()) {
    if (!takesRuntimeContext(function, module)) {
      continue;
    }
    RuntimeContextThreading threading(b, symbolTables, module, function);
    if (failed(threading.process())) {
      return failure();
    }
  }
  return success();
}

namespace {
struct HostAbiBridgePass
    : nv_tensor_ir::impl::HostAbiBridgePassBase<HostAbiBridgePass> {
  using HostAbiBridgePassBase::HostAbiBridgePassBase;
  void runOnOperation() override {
    ModuleOp module = getOperation();
    IRRewriter b(module);

    if (failed(addRuntimeContextArguments(b, module))) {
      return signalPassFailure();
    }

    auto &dataLayoutAnalysis = getAnalysis<DataLayoutAnalysis>();
    markAnalysesPreserved<DataLayoutAnalysis>();

    HostLLVMTypeConverter converter(b.getContext(), dataLayoutAnalysis);

    SmallVector<func::FuncOp> entrypoints = collectHostEntrypoints(module);
    llvm::StringSet<> entrypointNames;
    for (func::FuncOp entrypoint : entrypoints) {
      StringRef name = getEntrypointName(entrypoint);
      if (failed(EntrypointMetadataAttr::verify(
              [&] { return entrypoint.emitOpError(); }, name,
              getLogicalSignature(b, entrypoint)))) {
        return signalPassFailure();
      }
      if (!entrypointNames.insert(name).second) {
        entrypoint.emitOpError("duplicates the host entrypoint name '")
            << name << "'";
        return signalPassFailure();
      }
    }
    FailureOr<SmallVector<Attribute>> checkSymbols =
        emitTensorIRCheckSupportEntries(
            b, module, entrypoints, dataLayoutAnalysis.getAtOrAbove(module));
    if (failed(checkSymbols)) {
      return signalPassFailure();
    }

    if (failed(emitTensorIRDispatchCIfaceWrappers(
            b, module, entrypoints, converter,
            dataLayoutAnalysis.getAtOrAbove(module), *checkSymbols))) {
      return signalPassFailure();
    }
  }
};
} // namespace
