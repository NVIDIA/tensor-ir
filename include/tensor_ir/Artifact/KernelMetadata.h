// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/// Kernel argument descriptors shared by the compiler and runtime.

#ifndef TENSOR_IR_ARTIFACT_KERNEL_METADATA_H_
#define TENSOR_IR_ARTIFACT_KERNEL_METADATA_H_

#include "tensor_ir/Support/Status.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <limits>
#include <optional>
#include <variant>

namespace tensor_ir::rt {

/// Element type of a tensor or scalar kernel argument.
///
/// Append-only: ordinals are serialized in TensorIR artifacts.
enum class ElementType : int64_t {
  Bool = 0,
  F16,
  BF16,
  F32,
  F64,
  F8E4M3FN,
  F8E5M2,
  SI8,
  SI16,
  SI32,
  SI64,
  UI8,
  UI16,
  UI32,
  UI64,
  F4E2M1FN = 15,
  F8E8M0FNU = 16,
  /// The largest defined value -- the enum is dense, so [Bool,
  /// kMaxElementType] is exactly its valid range.
  kMaxElementType = F8E8M0FNU,
};

/// Logical width of one element.
int32_t getElementBitWidth(ElementType type);

/// Whether one element occupies whole bytes.
bool isByteAddressable(ElementType type);

/// Storage occupied by one byte-addressable, by-value scalar. The element's
/// logical width must be a multiple of eight.
int32_t getScalarByteWidth(ElementType type);

bool isValidElementType(ElementType type);

/// A by-value scalar kernel argument. All state is immutable, including through
/// assignment; construction rejects unknown and sub-byte element types.
struct ScalarArgDesc {
  static ::mlir::nv_tensor_ir::StatusOr<ScalarArgDesc>
  create(ElementType elementType);

  const ElementType elementType;

  bool operator==(const ScalarArgDesc &rhs) const;

private:
  explicit ScalarArgDesc(ElementType elementType);
};

/// A pointer argument with a shape and optional explicit strides. Static
/// sub-byte shapes must contain complete byte-sized element groups. Factories
/// copy input storage; callers cannot mutate a descriptor through input
/// aliases. Const storage also leaves moved-from descriptors valid and
/// unchanged.
struct TensorArgDesc {
  static constexpr int64_t kDynamic = std::numeric_limits<int64_t>::min();

  static ::mlir::nv_tensor_ir::StatusOr<TensorArgDesc>
  create(ElementType elementType, llvm::ArrayRef<int64_t> shape,
         std::optional<llvm::ArrayRef<int64_t>> strides = std::nullopt);

  const ElementType elementType;

  int32_t rank() const;
  llvm::ArrayRef<int64_t> shape() const;
  bool hasExplicitStrides() const;
  llvm::ArrayRef<int64_t> strides() const;
  bool operator==(const TensorArgDesc &other) const;

private:
  TensorArgDesc(ElementType elementType, llvm::ArrayRef<int64_t> shape,
                std::optional<llvm::ArrayRef<int64_t>> strides);

  const llvm::SmallVector<int64_t> shape_;
  const std::optional<llvm::SmallVector<int64_t>> strides_;
};

using ArgDesc = std::variant<ScalarArgDesc, TensorArgDesc>;

ElementType getElementType(const ArgDesc &arg);

} // namespace tensor_ir::rt

#endif // TENSOR_IR_ARTIFACT_KERNEL_METADATA_H_
