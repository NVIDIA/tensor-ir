// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef TENSOR_IR_INCLUDE_UTILS_H_
#define TENSOR_IR_INCLUDE_UTILS_H_

#include "tensor_ir/Dialect/TensorIR.h"
#include "tensor_ir/Support/Macros.h"
#include "tensor_ir/Support/TCutegen.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Value.h"

#include "llvm/Support/raw_ostream.h"

#include <array>
#include <string>

namespace mlir::nv_tensor_ir {

/// Physical per-step view of a contiguous scan_slice output. The sequential axis is
/// removed from shape/strides and its stride is used for the loop offset.
struct ScanSliceOutputSlice {
  SmallVector<int64_t> shape;
  SmallVector<int64_t> strides;
  int64_t scanStride;
};

/// Compute the per-step view of a scan_slice output stored in contiguous row-major
/// order. `outputType` describes the full stacked output and must have a static
/// shape; `scanDimension` must be a valid axis of that type.
///
/// Returns the shape and physical strides with the scan axis removed, plus
/// `scanStride`, the offset between consecutive scan indices. All strides are
/// measured in elements. The remaining strides retain the full output layout;
/// the slice itself need not be contiguous. Step i starts at i * scanStride.
/// For example, shape [2, 5, 8] with scanDimension = 1 gives shape [2, 8],
/// strides [40, 1], and scanStride = 8.
ScanSliceOutputSlice getScanSliceOutputSlice(TensorType outputType,
                                             int64_t scanDimension);

/// Streaming results are stored by the scan_slice loop, rather than the graph.
bool isStreamingScanSliceResult(Value value);

//===----------------------------------------------------------------------===//
// Error handling macros
//===----------------------------------------------------------------------===//

// Optional-msg arity dispatch for MLIR_ASSIGN_OR_RETURN: empty __VA_ARGS__ is a
// C++20 extension and warns under -pedantic with C++17. The trailing /*end*/
// sentinel keeps `...` non-empty in the selector call.
#define TIR_GET_MACRO_3(_1, _2, _3, NAME, ...) NAME

#define MLIR_RETURN_IF_ERROR(expr)                                             \
  do {                                                                         \
    const auto &status = (expr);                                               \
    if (failed(status))                                                        \
      return failure();                                                        \
  } while (false)

#if defined(_MSVC_TRADITIONAL) && _MSVC_TRADITIONAL
// The traditional MSVC preprocessor keeps forwarded __VA_ARGS__ bundled as a
// single macro argument, so the arity selector below does not expand. Use the
// comma-elision behavior supported by that preprocessor instead.
#define MLIR_ASSIGN_OR_RETURN(lhs, expr, ...)                                  \
  MLIR_ASSIGN_OR_RETURN_MSVC_IMPL(TIR_CONCAT(_status_or_, __COUNTER__), lhs,   \
                                  expr, ##__VA_ARGS__)

#define MLIR_ASSIGN_OR_RETURN_MSVC_IMPL(status_or, lhs, expr, ...)             \
  auto status_or = (expr);                                                     \
  do {                                                                         \
    if (failed(status_or)) {                                                   \
      __VA_ARGS__;                                                             \
      return failure();                                                        \
    }                                                                          \
  } while (false);                                                             \
  lhs = std::move(*status_or)
#else
#define MLIR_ASSIGN_OR_RETURN(...)                                             \
  TIR_GET_MACRO_3(__VA_ARGS__, MLIR_ASSIGN_OR_RETURN_MSG,                      \
                  MLIR_ASSIGN_OR_RETURN_NOMSG,                                 \
                  /*end*/)                                                     \
  (__VA_ARGS__)

#define MLIR_ASSIGN_OR_RETURN_NOMSG(lhs, expr)                                 \
  MLIR_ASSIGN_OR_RETURN_NOMSG_IMPL(TIR_CONCAT(_status_or_, __COUNTER__), lhs,  \
                                   expr)

#define MLIR_ASSIGN_OR_RETURN_NOMSG_IMPL(status_or, lhs, expr)                 \
  auto status_or /* NOLINT(bugprone-macro-parentheses) */ = (expr);            \
  MLIR_RETURN_IF_ERROR(status_or);                                             \
  lhs /* NOLINT(bugprone-macro-parentheses) */ = std::move(*status_or)

#define MLIR_ASSIGN_OR_RETURN_MSG(lhs, expr, msg)                              \
  MLIR_ASSIGN_OR_RETURN_MSG_IMPL(TIR_CONCAT(_status_or_, __COUNTER__), lhs,    \
                                 expr, msg)

#define MLIR_ASSIGN_OR_RETURN_MSG_IMPL(status_or, lhs, expr, msg)              \
  auto status_or /* NOLINT(bugprone-macro-parentheses) */ = (expr);            \
  do {                                                                         \
    if (failed(status_or)) {                                                   \
      msg;                                                                     \
      return failure();                                                        \
    }                                                                          \
  } while (false);                                                             \
  lhs /* NOLINT(bugprone-macro-parentheses) */ = std::move(*status_or)
#endif

/// Get the alignment of the tensor which should be graph input or output
FailureOr<int64_t> getAlignmentFromGraph(Value tensor);

/// Get the stride of the tensor which should be graph input or output
FailureOr<tcutegen::Stride> getStrideFromGraph(Value tensor);

/// Returns true if the graph has no operations in the region other than the
/// `results` op. The graph may have inputs and outputs.
bool isEmptyRegionGraphOp(nv_tensor_ir::GraphOp graphOp);

/// Returns true if any input or output tensor in the graph has dynamic shape.
bool hasDynamicInputOrOutputTensor(nv_tensor_ir::GraphOp graphOp);

/// Derive root-carrier dimensions that every CTA tile must cover completely.
/// A dimension is fixed when at least one physical result view has zero stride
/// in that dimension; partitioning it would give the same output element more
/// than one writer CTA. The result has root rank and uses zero for unconstrained
/// dimensions. Empty `views` return an empty vector. Diagnostics are emitted on
/// `diagnosticOp`.
FailureOr<SmallVector<int64_t>>
deriveResultFixedTileSizes(ArrayRef<TensorSourceAttr> views,
                           Operation *diagnosticOp);

/// Get block argument index offsets for a dynamic layout.
/// By convention, a tensor block argument is followed by the dynamic
/// dimension size arguments and then dynamic stride arguments.
SmallVector<int32_t> getDynamicValueMapping(const tcutegen::Layout &layout);

/// Describes the layout of a tensor for codegen: per-dimension sizes and
/// strides (each dimension may be a known constant or a dynamic value),
/// together with memory alignment, an access cost hint, and whether TMA
/// may be used. This data may be obtained from a `GraphOp` signature.
struct TensorDescriptor {
  /// Per-dimension size or stride: either a compile-time constant or a dynamic
  /// size/stride carried by an SSA value.
  /// If `staticValue` is `kDynamic`, `dynamicValue` should be set.
  struct StaticOrDynamic {
    int64_t staticValue;
    Value dynamicValue;
    /// Known power-of-two divisibility for dynamic descriptor values. TensorIR
    /// currently uses this for dynamic strides parsed from `?{div=N}` in the
    /// stride layout string. A value of 1 means no useful dynamic divisibility
    /// fact is known.
    int64_t divisibility = 1;
  };

  /// Tensor pointer (when known).
  Value pointer = nullptr;
  /// Tensor dimension sizes (static or dynamic), may be empty for scalars.
  SmallVector<StaticOrDynamic> sizes;
  /// Tensor dimension strides (static or dynamic), may be empty.
  SmallVector<StaticOrDynamic> strides;
  /// Memory alignment in bytes (0 means use auto-detection).
  int64_t alignment = 0;
  /// Memory access cost/latency hint (-1 means use default).
  int32_t cost = -1;
  /// Hint whether to use TMA (true) or not (false).
  bool allowTma = true;
};

/// Returns a vector of `TensorDescriptor`s for each tensor in the graph
/// signature (inputs or outputs).
FailureOr<SmallVector<TensorDescriptor>>
getTensorDescriptors(ArrayRef<Type> types, ArrayAttr attributes);

/// Returns true if TMA cannot encode an access of `tile` elements over a view
/// with the given sizes and strides (in elements) because a global stride that
/// survives coalescing is statically known and not a multiple of 16 bytes.
///
/// TMA requires every global stride to be a multiple of 16 bytes. A dimension
/// merges into its inner neighbour when `stride == inner stride * inner size`
/// and the tile covers the whole inner extent, in which case no stride is
/// encoded for it (e.g. a dense `4x4x4` view loaded as one 64-element tile).
/// Otherwise its stride is real. `tileiras` can miss the inner stride check
/// when it splits a tile larger than the TMA box limit (e.g. M = 2048 into
/// [8, 256]) into a 3D TMA access, and then silently truncates the stride in
/// the tensor map (e.g. 76 >> 4 = 4), which makes loads read the wrong rows.
/// Forbidding TMA for such accesses costs nothing, since `tileiras` falls back
/// to non-TMA accesses when it does not split.
///
/// Dynamic sizes and strides are `ShapedType::kDynamic`. They are never proven
/// misaligned: a dynamic stride is skipped and a dynamic size prevents merging.
/// Single-element and broadcast (zero-stride) dimensions are ignored.
bool hasUnalignedTmaStride(ArrayRef<int64_t> sizes, ArrayRef<int64_t> strides,
                           ArrayRef<int64_t> tile, int64_t elementBytes);

FailureOr<llvm::hash_code> getModuleHash(ModuleOp moduleOp);

//===----------------------------------------------------------------------===//
// Shape / tcutegen helpers
//===----------------------------------------------------------------------===//

/// Type alias for dimension sizes
using DimSize = int64_t;

template <typename T>
FailureOr<llvm::SmallVector<int64_t>> toSmallVector(const T &attribute) {
  if (!tcutegen::is_static(attribute) ||
      (tcutegen::depth(attribute) != 0 && tcutegen::depth(attribute) != 1)) {
    return failure();
  }

  int64_t rank = tcutegen::rank(attribute);
  llvm::SmallVector<int64_t> result;
  result.reserve(rank);

  for (int64_t i = 0; i < rank; ++i) {
    result.push_back(attribute[i].as_int());
  }

  return result;
}

int64_t getDefaultAlignment(RankedTensorType tensorType);

/// Maps the grid size to the 3D grid size needed for kernel launches.
///
/// \param loc Location used to emit diagnostics on failure
///
/// \returns The grid size mapped to 3D, or failure (with a diagnostic emitted at
/// \p loc) if the grid is empty or its flattened size exceeds the representable
/// 32-bit limit.
FailureOr<std::array<int32_t, 3>>
mapGridSizeTo3D(llvm::ArrayRef<DimSize> grid_size, Location loc);

//===----------------------------------------------------------------------===//
// Type conversions
//===----------------------------------------------------------------------===//

FailureOr<arith::CmpIPredicate>
convertToArithIPredicate(mlir::nv_tensor_ir::Comparator comparator);

FailureOr<arith::CmpFPredicate>
convertToArithFPredicate(mlir::nv_tensor_ir::Comparator comparator);
Type toSignless(Type ty);

//===----------------------------------------------------------------------===//
// String formatting
//===----------------------------------------------------------------------===//

/// A variant of llvm::join that supports non-string element types via
/// llvm::raw_string_ostream, including LLVM/MLIR types with operator<<.
template <typename IteratorT>
inline std::string joinToStr(IteratorT begin, IteratorT end,
                             llvm::StringRef sep) {
  std::string s;
  llvm::raw_string_ostream os(s);
  if (begin == end) {
    return s;
  }
  os << *begin;
  while (++begin != end) {
    os << sep;
    os << *begin;
  }
  return os.str();
}

template <typename Range>
inline std::string joinToStr(Range &&R, llvm::StringRef sep) {
  return joinToStr(R.begin(), R.end(), sep);
}

/// Converts a vector-like container to a "[a, b, c]" string.
template <typename T>
std::string vectorToString(const T &vec) {
  return "[" + joinToStr(vec, ", ") + "]";
}

} // namespace mlir::nv_tensor_ir

#endif // TENSOR_IR_INCLUDE_UTILS_H_
