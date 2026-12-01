// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef TENSOR_IR_LIB_REFERENCE_CONSTANT_UTILS_H
#define TENSOR_IR_LIB_REFERENCE_CONSTANT_UTILS_H

#include "tensor_ir/Support/Status.h"

#include "llvm/ADT/APInt.h"

#include <cmath>
#include <limits>
#include <string>
#include <type_traits>

namespace mlir::nv_tensor_ir::reference::detail {

/// Convert a finite, representable constant to an integer by truncating toward
/// zero. Values outside the destination type's range are rejected before the
/// floating-point-to-integer conversion.
template <typename T>
StatusOr<T> convertFiniteConstantToInteger(double value, const char *typeName) {
  static_assert(std::is_integral_v<T>, "destination type must be integral");

  if (!std::isfinite(value)) {
    return Status::InvalidArgument(
        std::string("Constant value must be finite for ") + typeName);
  }

  // Check the truncated integer against [lowest, 2^digits), where both
  // endpoints are exact doubles for every integral width up to 64 bits.
  const double truncated = std::trunc(value);
  const double lowest = static_cast<double>(std::numeric_limits<T>::lowest());
  const double end = std::ldexp(1.0, std::numeric_limits<T>::digits);
  if (truncated < lowest || truncated >= end) {
    return Status::InvalidArgument(
        std::string("Constant value out of range for ") + typeName);
  }

  return static_cast<T>(truncated);
}

/// Converts an exact integer constant to `T`, interpreting `value` with the
/// signedness of `T`. Values outside the range of `T` are rejected.
template <typename T>
StatusOr<T> convertIntegerConstantToInteger(const llvm::APInt &value,
                                            const char *typeName) {
  static_assert(std::is_integral_v<T>, "destination type must be integral");
  constexpr unsigned bitWidth =
      std::numeric_limits<T>::digits + (std::is_signed_v<T> ? 1 : 0);
  const bool fits = std::is_signed_v<T> ? value.isSignedIntN(bitWidth)
                                        : value.isIntN(bitWidth);
  if (!fits) {
    return Status::InvalidArgument(
        std::string("Constant value out of range for ") + typeName);
  }
  if constexpr (std::is_signed_v<T>) {
    return static_cast<T>(value.getSExtValue());
  } else {
    return static_cast<T>(value.getZExtValue());
  }
}

} // namespace mlir::nv_tensor_ir::reference::detail

#endif // TENSOR_IR_LIB_REFERENCE_CONSTANT_UTILS_H
