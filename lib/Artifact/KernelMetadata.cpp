// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Artifact/KernelMetadata.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/ErrorHandling.h"

#include <cassert>
#include <string>
#include <utility>

namespace tensor_ir::rt {

static_assert(static_cast<uint8_t>(ElementType::Bool) == 0);
static_assert(static_cast<uint8_t>(ElementType::F16) == 1);
static_assert(static_cast<uint8_t>(ElementType::BF16) == 2);
static_assert(static_cast<uint8_t>(ElementType::F32) == 3);
static_assert(static_cast<uint8_t>(ElementType::F64) == 4);
static_assert(static_cast<uint8_t>(ElementType::F8E4M3FN) == 5);
static_assert(static_cast<uint8_t>(ElementType::F8E5M2) == 6);
static_assert(static_cast<uint8_t>(ElementType::SI8) == 7);
static_assert(static_cast<uint8_t>(ElementType::SI16) == 8);
static_assert(static_cast<uint8_t>(ElementType::SI32) == 9);
static_assert(static_cast<uint8_t>(ElementType::SI64) == 10);
static_assert(static_cast<uint8_t>(ElementType::UI8) == 11);
static_assert(static_cast<uint8_t>(ElementType::UI16) == 12);
static_assert(static_cast<uint8_t>(ElementType::UI32) == 13);
static_assert(static_cast<uint8_t>(ElementType::UI64) == 14);
static_assert(static_cast<uint8_t>(ElementType::F4E2M1FN) == 15);
static_assert(static_cast<uint8_t>(ElementType::F8E8M0FNU) == 16);

int32_t getElementBitWidth(ElementType type) {
  switch (type) {
  case ElementType::F4E2M1FN:
    return 4;
  case ElementType::Bool:
  case ElementType::SI8:
  case ElementType::UI8:
  case ElementType::F8E4M3FN:
  case ElementType::F8E5M2:
  case ElementType::F8E8M0FNU:
    return 8;
  case ElementType::F16:
  case ElementType::BF16:
  case ElementType::SI16:
  case ElementType::UI16:
    return 16;
  case ElementType::F32:
  case ElementType::SI32:
  case ElementType::UI32:
    return 32;
  case ElementType::F64:
  case ElementType::SI64:
  case ElementType::UI64:
    return 64;
  }
  llvm_unreachable("unhandled ElementType");
}

bool isByteAddressable(ElementType type) {
  return getElementBitWidth(type) % 8 == 0;
}

int32_t getScalarByteWidth(ElementType type) {
  assert(isByteAddressable(type) && "sub-byte type has no scalar byte width");
  return getElementBitWidth(type) / 8;
}

bool isValidElementType(ElementType type) {
  return static_cast<int64_t>(type) >= 0 &&
         static_cast<int64_t>(type) <=
             static_cast<int64_t>(ElementType::kMaxElementType);
}

::mlir::nv_tensor_ir::StatusOr<ScalarArgDesc>
ScalarArgDesc::create(ElementType elementType) {
  if (!isValidElementType(elementType)) {
    return ::mlir::nv_tensor_ir::Status::InvalidArgument(
        "scalar argument has an invalid element type");
  }
  if (!isByteAddressable(elementType)) {
    return ::mlir::nv_tensor_ir::Status::InvalidArgument(
        "sub-byte scalar arguments are not representable; use a packed tensor");
  }
  return ScalarArgDesc(elementType);
}

bool ScalarArgDesc::operator==(const ScalarArgDesc &rhs) const {
  return elementType == rhs.elementType;
}

ScalarArgDesc::ScalarArgDesc(ElementType elementType)
    : elementType(elementType) {}

::mlir::nv_tensor_ir::StatusOr<TensorArgDesc>
TensorArgDesc::create(ElementType elementType, llvm::ArrayRef<int64_t> shape,
                      std::optional<llvm::ArrayRef<int64_t>> strides) {
  using ::mlir::nv_tensor_ir::Status;
  if (!isValidElementType(elementType)) {
    return Status::InvalidArgument(
        "tensor argument has an invalid element type");
  }
  // A pointer plus dynamic sizes and strides must fit an int32 count.
  if (shape.size() > (std::numeric_limits<int32_t>::max() - 1) / 2) {
    return Status::InvalidArgument("tensor argument rank is too large");
  }
  if (strides && strides->size() != shape.size()) {
    return Status::InvalidArgument(
        "tensor argument strides length must match its rank");
  }
  auto validDim = [](int64_t dim) { return dim >= 0 || dim == kDynamic; };
  if (!llvm::all_of(shape, validDim) ||
      (strides && !llvm::all_of(*strides, validDim))) {
    return Status::InvalidArgument(
        "tensor argument shape and strides must be non-negative or kDynamic");
  }
  int32_t bitWidth = getElementBitWidth(elementType);
  if (bitWidth < 8 && !llvm::is_contained(shape, TensorArgDesc::kDynamic)) {
    assert(8 % bitWidth == 0 && "sub-byte type must pack evenly into bytes");
    int32_t elementsPerByte = 8 / bitWidth;
    int32_t remainder = 1;
    for (int64_t dim : shape) {
      remainder = (remainder * static_cast<int32_t>(dim % elementsPerByte)) %
                  elementsPerByte;
    }
    if (remainder != 0) {
      return Status::InvalidArgument(
          "sub-byte tensor argument element count must be a multiple of " +
          std::to_string(elementsPerByte));
    }
  }
  return TensorArgDesc(elementType, shape, strides);
}

int32_t TensorArgDesc::rank() const {
  return static_cast<int32_t>(shape_.size());
}

llvm::ArrayRef<int64_t> TensorArgDesc::shape() const { return shape_; }

bool TensorArgDesc::hasExplicitStrides() const { return strides_.has_value(); }

llvm::ArrayRef<int64_t> TensorArgDesc::strides() const {
  return strides_ ? llvm::ArrayRef<int64_t>(*strides_)
                  : llvm::ArrayRef<int64_t>();
}

bool TensorArgDesc::operator==(const TensorArgDesc &other) const {
  return elementType == other.elementType && shape_ == other.shape_ &&
         strides_ == other.strides_;
}

TensorArgDesc::TensorArgDesc(ElementType elementType,
                             llvm::ArrayRef<int64_t> shape,
                             std::optional<llvm::ArrayRef<int64_t>> strides)
    : elementType(elementType), shape_(shape.begin(), shape.end()),
      strides_(strides ? std::optional<llvm::SmallVector<int64_t>>(
                             std::in_place, strides->begin(), strides->end())
                       : std::nullopt) {}

ElementType getElementType(const ArgDesc &arg) {
  return std::visit([](const auto &desc) { return desc.elementType; }, arg);
}

} // namespace tensor_ir::rt
