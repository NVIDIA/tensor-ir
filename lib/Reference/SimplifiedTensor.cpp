// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Reference/SimplifiedTensor.h"

#include "tensor_ir/Reference/TensorMemory.h"

#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"

#include "ConstantUtils.h"
#include "DataTypeDispatch.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <type_traits>

namespace mlir::nv_tensor_ir::reference {

// ============ Utility Functions ============
bool isIntegerDataType(DataType dtype) {
  switch (dtype) {
  case DataType::BOOL:
  case DataType::INT32:
  case DataType::UINT32:
  case DataType::INT8:
  case DataType::UINT8:
  case DataType::INT64:
  case DataType::UINT64:
  case DataType::INT16:
  case DataType::UINT16:
    return true;
  default:
    return false;
  }
}

bool isUnsignedIntegerDataType(DataType dtype) {
  return dtype == DataType::UINT8 || dtype == DataType::UINT16 ||
         dtype == DataType::UINT32 || dtype == DataType::UINT64;
}

bool isFloatDataType(DataType dtype) {
  switch (dtype) {
  case DataType::FLOAT32:
  case DataType::FLOAT16:
  case DataType::BFLOAT16:
  case DataType::F8E4M3FN:
  case DataType::F8E5M2:
  case DataType::F4E2M1FN:
  case DataType::DOUBLE:
    return true;
  default:
    return false;
  }
}

size_t getDataTypeSize(DataType dtype) {
  size_t size = 0;
  (void)detail::dispatchDataType(dtype, [&](auto tag) {
    size = sizeof(typename decltype(tag)::Type);
    return Status::Ok();
  });
  return size;
}

::tensor_ir::rt::ElementType toElementType(DataType dtype) {
  using ::tensor_ir::rt::ElementType;
  switch (dtype) {
  case DataType::BOOL:
    return ElementType::Bool;
  case DataType::FLOAT32:
    return ElementType::F32;
  case DataType::FLOAT16:
    return ElementType::F16;
  case DataType::BFLOAT16:
    return ElementType::BF16;
  case DataType::F8E4M3FN:
    return ElementType::F8E4M3FN;
  case DataType::F8E5M2:
    return ElementType::F8E5M2;
  case DataType::F4E2M1FN:
    return ElementType::F4E2M1FN;
  case DataType::INT32:
    return ElementType::SI32;
  case DataType::UINT32:
    return ElementType::UI32;
  case DataType::INT8:
    return ElementType::SI8;
  case DataType::UINT8:
    return ElementType::UI8;
  case DataType::DOUBLE:
    return ElementType::F64;
  case DataType::INT64:
    return ElementType::SI64;
  case DataType::UINT64:
    return ElementType::UI64;
  case DataType::INT16:
    return ElementType::SI16;
  case DataType::UINT16:
    return ElementType::UI16;
  }
  llvm_unreachable("unhandled reference data type");
}

const char *getEnumName(DataType dtype) {
  switch (dtype) {
  case DataType::BOOL:
    return "BOOL";
  case DataType::FLOAT32:
    return "FLOAT32";
  case DataType::FLOAT16:
    return "FLOAT16";
  case DataType::BFLOAT16:
    return "BFLOAT16";
  case DataType::F8E4M3FN:
    return "F8E4M3FN";
  case DataType::F8E5M2:
    return "F8E5M2";
  case DataType::F4E2M1FN:
    return "F4E2M1FN";
  case DataType::INT32:
    return "INT32";
  case DataType::UINT32:
    return "UINT32";
  case DataType::INT8:
    return "INT8";
  case DataType::UINT8:
    return "UINT8";
  case DataType::DOUBLE:
    return "DOUBLE";
  case DataType::INT64:
    return "INT64";
  case DataType::UINT64:
    return "UINT64";
  case DataType::INT16:
    return "INT16";
  case DataType::UINT16:
    return "UINT16";
  default:
    return "UNKNOWN";
  }
}

// ============ TensorDesc Implementation ============
void TensorDesc::computeStrides() {
  if (dims.empty()) {
    strides.clear();
    totalElements = 1;
    return;
  }

  // TODO: we should infer the strides from the input mlir file
  strides.assign(dims.size(), 1);
  int64_t runningStride = 1;

  for (size_t reverseIdx = dims.size(); reverseIdx > 0; --reverseIdx) {
    size_t idx = reverseIdx - 1;
    strides[idx] = runningStride;
    runningStride *= dims[idx];
  }

  totalElements = std::accumulate(dims.begin(), dims.end(), 1LL,
                                  std::multiplies<int64_t>());
}

std::optional<size_t> TensorDesc::getSizeInBytes() const {
  if (dims.size() != strides.size()) {
    return std::nullopt;
  }

  auto getStorageSize = [&](size_t elementCount) -> std::optional<size_t> {
    if (dtype == DataType::F4E2M1FN) {
      return elementCount / 2 + elementCount % 2;
    }
    const size_t elementSize = getDataTypeSize(dtype);
    if (elementSize == 0 ||
        elementCount > std::numeric_limits<size_t>::max() / elementSize) {
      return std::nullopt;
    }
    return elementCount * elementSize;
  };

  if (dims.empty()) {
    if (totalElements != 1) {
      return std::nullopt;
    }
    return getStorageSize(1);
  }

  for (size_t dim = 0; dim < dims.size(); ++dim) {
    if (dims[dim] < 0 || strides[dim] < 0) {
      return std::nullopt;
    }
    if (dims[dim] == 0) {
      return size_t{0};
    }
  }

  size_t maxElementOffset = 0;
  for (size_t dim = 0; dim < dims.size(); ++dim) {
    const size_t extent = static_cast<size_t>(dims[dim] - 1);
    const size_t stride = static_cast<size_t>(strides[dim]);
    if (extent != 0 &&
        stride >
            (std::numeric_limits<size_t>::max() - maxElementOffset) / extent) {
      return std::nullopt;
    }
    maxElementOffset += extent * stride;
  }

  if (maxElementOffset == std::numeric_limits<size_t>::max()) {
    return std::nullopt;
  }
  return getStorageSize(maxElementOffset + 1);
}

Status TensorDesc::validateStridedOffsetsWithinAllocation(
    const std::string &tensorName) const {
  if (strides.size() != dims.size()) {
    return Status::InvalidArgument("Tensor " + tensorName +
                                   " stride rank does not match tensor rank");
  }

  for (size_t dim = 0; dim < dims.size(); ++dim) {
    if (dims[dim] <= 0) {
      return Status::InvalidArgument("Tensor " + tensorName +
                                     " must have positive dimensions");
    }
    if (strides[dim] < 0) {
      return Status::InvalidArgument("Tensor " + tensorName +
                                     " must have non-negative strides");
    }
  }

  if (!getSizeInBytes()) {
    return Status::InvalidArgument("Tensor " + tensorName +
                                   " strided storage size overflowed");
  }

  return Status::Ok();
}

void TensorDesc::print(llvm::raw_ostream &os) const {
  os << "TensorDesc(dims: [";
  llvm::interleaveComma(dims, os);
  os << "], strides: [";
  llvm::interleaveComma(strides, os);
  os << "], dtype: " << getEnumName(dtype)
     << ", totalElements: " << totalElements << ")";
}

// ============ SimplifiedTensor Implementation ============
SimplifiedTensor::SimplifiedTensor() : memory(nullptr) {}

SimplifiedTensor::~SimplifiedTensor() {
  // TensorMemory will be automatically cleaned up by unique_ptr
}

SimplifiedTensor::SimplifiedTensor(SimplifiedTensor &&other) noexcept
    : name(std::move(other.name)), desc(std::move(other.desc)),
      memory(std::move(other.memory)) {
  // unique_ptr move handles ownership transfer automatically
}

SimplifiedTensor &
SimplifiedTensor::operator=(SimplifiedTensor &&other) noexcept {
  if (this != &other) {
    // Move all members from other
    name = std::move(other.name);
    desc = std::move(other.desc);
    memory =
        std::move(other.memory); // unique_ptr handles cleanup automatically
  }
  return *this;
}

bool SimplifiedTensor::init(const std::string &name,
                            llvm::ArrayRef<int64_t> dims, DataType dtype) {
  this->name = name;
  desc.dims.assign(dims.begin(), dims.end());
  desc.dtype = dtype;

  desc.computeStrides();

  return true;
}

bool SimplifiedTensor::init(const std::string &name,
                            llvm::ArrayRef<int64_t> dims,
                            llvm::ArrayRef<int64_t> strides, DataType dtype) {
  if (dims.size() != strides.size()) {
    return false;
  }

  this->name = name;
  desc.dims.assign(dims.begin(), dims.end());
  desc.strides.assign(strides.begin(), strides.end());
  desc.dtype = dtype;

  desc.totalElements = std::accumulate(dims.begin(), dims.end(), 1LL,
                                       std::multiplies<int64_t>());

  return true;
}

bool SimplifiedTensor::allocate() {
  if (isAllocated()) {
    return true; // Already allocated
  }

  std::optional<size_t> sizeInBytes = desc.getSizeInBytes();
  if (!sizeInBytes) {
    return false;
  }
  memory = std::make_unique<TensorMemory>(*sizeInBytes);
  return memory->isAllocated();
}

bool SimplifiedTensor::isAllocated() const {
  return memory && memory->isAllocated();
}

Status SimplifiedTensor::validate(const std::string &role) const {
  if (!isAllocated()) {
    return Status::InvalidArgument(role + " tensor must be allocated");
  }
  if (!hostPtr()) {
    return Status::InvalidArgument(role +
                                   " tensor must have host memory allocated");
  }
  return desc.validateStridedOffsetsWithinAllocation(name);
}

// === Data Access ===
void *SimplifiedTensor::hostPtr() {
  return memory ? memory->hostPtr() : nullptr;
}

const void *SimplifiedTensor::hostPtr() const {
  return memory ? memory->hostPtr() : nullptr;
}

int64_t SimplifiedTensor::getStorageIndex(int64_t linearIndex) const {
  assert(desc.dims.size() == desc.strides.size() &&
         "tensor rank and stride rank must match");
  assert(linearIndex >= 0 && linearIndex < desc.totalElements &&
         "linear index must be within tensor bounds");

  int64_t storageIndex = 0;
  int64_t remaining = linearIndex;
  const size_t rank = desc.dims.size();
  for (size_t reverseIdx = rank; reverseIdx > 0; --reverseIdx) {
    const size_t dim = reverseIdx - 1;
    assert(desc.dims[dim] > 0 && "tensor dimensions must be positive");
    const int64_t dimIndex = remaining % desc.dims[dim];
    remaining /= desc.dims[dim];
    storageIndex += dimIndex * desc.strides[dim];
  }
  assert(remaining == 0 && "linear index must fully map into tensor rank");
  return storageIndex;
}

int64_t
SimplifiedTensor::getStorageIndex(llvm::ArrayRef<int64_t> indices) const {
  assert(indices.size() == desc.dims.size() &&
         "logical index rank must match tensor rank");
  assert(desc.dims.size() == desc.strides.size() &&
         "tensor rank and stride rank must match");

  int64_t storageIndex = 0;
  for (size_t dim = 0, rank = indices.size(); dim < rank; ++dim) {
    assert(desc.dims[dim] > 0 && "tensor dimensions must be positive");
    assert(indices[dim] >= 0 && indices[dim] < desc.dims[dim] &&
           "logical index must be within tensor bounds");
    storageIndex += indices[dim] * desc.strides[dim];
  }
  return storageIndex;
}

template <typename T>
static void fillLogicalElements(SimplifiedTensor &tensor, T value) {
  for (int64_t i = 0, e = tensor.getTotalElements(); i < e; ++i) {
    tensor.hostElement<T>(i) = value;
  }
}

template <typename T, typename Generator>
static void generateLogicalElements(SimplifiedTensor &tensor,
                                    Generator generator) {
  for (int64_t i = 0, e = tensor.getTotalElements(); i < e; ++i) {
    tensor.hostElement<T>(i) = generator();
  }
}

bool SimplifiedTensor::fillConstant(double value) {
  if (!hostPtr() || desc.dtype == DataType::UINT8) {
    return false;
  }
  Status status = detail::dispatchDataType(desc.dtype, [&](auto tag) -> Status {
    using T = typename decltype(tag)::Type;
    if constexpr (std::is_same_v<T, bool>) {
      fillLogicalElements<T>(*this, value != 0.0);
    } else if constexpr (std::is_integral_v<T>) {
      TIR_ASSIGN_OR_RETURN(auto converted,
                           detail::convertFiniteConstantToInteger<T>(
                               value, getEnumName(desc.dtype)));
      fillLogicalElements<T>(*this, converted);
    } else if constexpr (std::is_floating_point_v<T>) {
      fillLogicalElements<T>(*this, static_cast<T>(value));
    } else {
      // CUDA low-precision types round through float, including double inputs.
      fillLogicalElements<T>(*this, T(static_cast<float>(value)));
    }
    return Status::Ok();
  });
  return status.ok();
}

bool SimplifiedTensor::fillRandom(float minVal, float maxVal,
                                  std::mt19937 &gen) {
  if (!hostPtr() || desc.dtype == DataType::UINT8 || !std::isfinite(minVal) ||
      !std::isfinite(maxVal) || minVal > maxVal) {
    return false;
  }
  if (desc.dtype == DataType::F4E2M1FN) {
    constexpr std::array<float, 8> kPositiveValues = {0.0f, 0.5f, 1.0f, 1.5f,
                                                      2.0f, 3.0f, 4.0f, 6.0f};
    std::array<uint8_t, 16> candidates{};
    size_t candidateCount = 0;
    for (size_t magnitude = 0; magnitude < kPositiveValues.size();
         ++magnitude) {
      const float positive = kPositiveValues[magnitude];
      if (minVal <= positive && positive <= maxVal) {
        candidates[candidateCount++] = static_cast<uint8_t>(magnitude);
      }
      if (magnitude != 0 && minVal <= -positive && -positive <= maxVal) {
        candidates[candidateCount++] = static_cast<uint8_t>(magnitude | 0x8);
      }
    }
    std::optional<size_t> sizeInBytes = getSizeInBytes();
    if (candidateCount == 0 || !sizeInBytes) {
      return false;
    }

    std::memset(hostPtr(), 0, *sizeInBytes);
    auto *data = static_cast<uint8_t *>(hostPtr());
    std::uniform_int_distribution<size_t> fp4Dis(0, candidateCount - 1);
    for (int64_t i = 0; i < desc.totalElements; ++i) {
      const uint8_t encoded = candidates[fp4Dis(gen)];
      const int64_t storageIndex = getStorageIndex(i);
      const unsigned shift = 4 * (storageIndex % 2);
      uint8_t &storageByte = data[storageIndex / 2];
      storageByte = (storageByte & ~(0x0F << shift)) | (encoded << shift);
    }
    return true;
  }

  Status status = detail::dispatchDataType(desc.dtype, [&](auto tag) -> Status {
    using T = typename decltype(tag)::Type;
    if constexpr (std::is_same_v<T, bool>) {
      std::bernoulli_distribution boolDis(0.5);
      generateLogicalElements<T>(*this, [&]() { return boolDis(gen); });
    } else if constexpr (std::is_integral_v<T>) {
      // The integers in [minVal, maxVal] that `T` can represent. The limits
      // of T are compared as doubles: its lowest value and 2^digits, one past
      // its highest, are exact, so values outside the range clamp without a
      // double-to-integer conversion that would overflow.
      const double low = std::ceil(static_cast<double>(minVal));
      const double high = std::floor(static_cast<double>(maxVal));
      const double typeLow = static_cast<double>(std::numeric_limits<T>::min());
      const double typeEnd = std::ldexp(1.0, std::numeric_limits<T>::digits);
      if (low > high || high < typeLow || low >= typeEnd) {
        return Status::InvalidArgument();
      }
      const T lower =
          low <= typeLow ? std::numeric_limits<T>::min() : static_cast<T>(low);
      const T upper = high >= typeEnd ? std::numeric_limits<T>::max()
                                      : static_cast<T>(high);
      // uniform_int_distribution does not take character types.
      using DistT = std::conditional_t<
          (sizeof(T) < sizeof(int32_t)),
          std::conditional_t<std::is_signed_v<T>, int32_t, uint32_t>, T>;
      std::uniform_int_distribution<DistT> intDis(lower, upper);
      generateLogicalElements<T>(*this,
                                 [&]() { return static_cast<T>(intDis(gen)); });
    } else {
      if (!std::isfinite(maxVal - minVal)) {
        return Status::InvalidArgument();
      }
      std::uniform_real_distribution<float> dis(minVal, maxVal);
      generateLogicalElements<T>(*this,
                                 [&]() { return static_cast<T>(dis(gen)); });
    }
    return Status::Ok();
  });
  return status.ok();
}

void SimplifiedTensor::print(llvm::raw_ostream &os) const {
  os << "SimplifiedTensor(name: " << name << ", desc: ";
  desc.print(os);
  os << ", sizeInBytes: ";
  if (std::optional<size_t> sizeInBytes = getSizeInBytes()) {
    os << *sizeInBytes;
  } else {
    os << "overflow";
  }
  os << ", allocated: " << (isAllocated() ? "Yes" : "No") << ")\n";
}

llvm::json::Value getJSONNumber(double value) {
  if (std::isnan(value)) {
    return "nan";
  }
  if (std::isinf(value)) {
    return value > 0 ? "inf" : "-inf";
  }
  return value;
}

static llvm::json::Value getElementValue(const int8_t *mem,
                                         int64_t storageIndex, DataType type) {
  if (type == DataType::F4E2M1FN) {
    constexpr std::array<float, 8> kPositiveValues = {0.0f, 0.5f, 1.0f, 1.5f,
                                                      2.0f, 3.0f, 4.0f, 6.0f};
    const auto *data = reinterpret_cast<const uint8_t *>(mem);
    const uint8_t encoded =
        (data[storageIndex / 2] >> (4 * (storageIndex % 2))) & 0x0F;
    float value = kPositiveValues[encoded & 0x7];
    return getJSONNumber((encoded & 0x8) != 0 ? -value : value);
  }

  // A data type without a host representation reads as null; the tensor data
  // is informational and does not fail the caller.
  llvm::json::Value result = nullptr;
  (void)detail::dispatchDataType(type, [&](auto tag) {
    using T = typename decltype(tag)::Type;
    T value = reinterpret_cast<const T *>(mem)[storageIndex];
    if constexpr (std::is_integral_v<T>) {
      result = value;
    } else if constexpr (std::is_same_v<T, double>) {
      result = getJSONNumber(value);
    } else {
      result = getJSONNumber(static_cast<float>(value));
    }
    return Status::Ok();
  });
  return result;
}

llvm::json::Array SimplifiedTensor::getDataAsJSON(const void *dataPtr) const {
  llvm::json::Array values;
  const auto *data = static_cast<const int8_t *>(dataPtr);
  for (int64_t i = 0; i < desc.totalElements; ++i) {
    values.push_back(getElementValue(data, getStorageIndex(i), desc.dtype));
  }
  return values;
}

/// Helper to convert values to double for comparison (internal)
template <typename T>
static inline double toDoubleForCheck(const T &val) {
  return static_cast<double>(val);
}

static inline double toDoubleForCheck(const half &val) {
  return static_cast<double>(__half2float(val));
}

static inline double toDoubleForCheck(const nv_bfloat16 &val) {
  return static_cast<double>(static_cast<float>(val));
}

static inline double toDoubleForCheck(const __nv_fp8_e4m3 &val) {
  return static_cast<double>(static_cast<float>(val));
}

static inline double toDoubleForCheck(const __nv_fp8_e5m2 &val) {
  return static_cast<double>(static_cast<float>(val));
}

template <typename T>
static TensorComparison
compareElements(const SimplifiedTensor &tensor, const void *expectedData,
                const void *actualData, double rtol, double atol) {
  const T *expected = static_cast<const T *>(expectedData);
  const T *actual = static_cast<const T *>(actualData);
  TensorComparison comparison;
  comparison.numElements = tensor.getTotalElements();
  for (int64_t i = 0; i < comparison.numElements; ++i) {
    const int64_t storageIndex = tensor.getStorageIndex(i);
    double expectedValue = toDoubleForCheck(expected[storageIndex]);
    double actualValue = toDoubleForCheck(actual[storageIndex]);
    // Equal values, including equal infinities and two NaNs, have no error.
    // Any other pair with a non-finite value has an infinite error.
    double absoluteError = 0;
    double relativeError = 0;
    if constexpr (std::is_integral_v<T>) {
      if (expected[storageIndex] != actual[storageIndex]) {
        if constexpr (std::is_same_v<T, bool>) {
          absoluteError = 1.0;
        } else {
          const T lhs = expected[storageIndex];
          const T rhs = actual[storageIndex];
          const uint64_t diff =
              lhs > rhs
                  ? static_cast<uint64_t>(lhs) - static_cast<uint64_t>(rhs)
                  : static_cast<uint64_t>(rhs) - static_cast<uint64_t>(lhs);
          absoluteError = static_cast<double>(diff);
        }
        relativeError = absoluteError / (std::abs(expectedValue) + 1e-8);
      }
    } else if (expectedValue != actualValue &&
               !(std::isnan(expectedValue) && std::isnan(actualValue))) {
      if (std::isfinite(expectedValue) && std::isfinite(actualValue)) {
        absoluteError = std::abs(expectedValue - actualValue);
        relativeError = absoluteError / (std::abs(expectedValue) + 1e-8);
      } else {
        absoluteError = std::numeric_limits<double>::infinity();
        relativeError = std::numeric_limits<double>::infinity();
      }
    }
    comparison.maxAbsoluteError =
        std::max(comparison.maxAbsoluteError, absoluteError);
    comparison.maxRelativeError =
        std::max(comparison.maxRelativeError, relativeError);

    bool mismatch;
    if constexpr (std::is_integral_v<T>) {
      mismatch = expected[storageIndex] != actual[storageIndex];
    } else {
      mismatch = relativeError > rtol && absoluteError > atol;
    }
    if (!mismatch) {
      continue;
    }
    if (comparison.numMismatches++ < TensorComparison::kMaxRecordedMismatches) {
      comparison.firstMismatches.push_back({i, expectedValue, actualValue});
    }
  }
  return comparison;
}

StatusOr<TensorComparison> SimplifiedTensor::compareAgainst(const void *result,
                                                            double rtol,
                                                            double atol) const {
  if (!hostPtr() || !result) {
    return Status::InvalidArgument("tensor " + name +
                                   " has no reference or result data");
  }
  TensorComparison comparison;
  TIR_RETURN_IF_ERROR(detail::dispatchDataType(desc.dtype, [&](auto tag) {
    using T = typename decltype(tag)::Type;
    comparison = compareElements<T>(*this, hostPtr(), result, rtol, atol);
    return Status::Ok();
  }));
  return comparison;
}

/// Factory functions
std::shared_ptr<SimplifiedTensor> createTensor(const std::string &name,
                                               llvm::ArrayRef<int64_t> dims,
                                               DataType dtype) {
  auto tensor = std::make_shared<SimplifiedTensor>();
  if (!tensor->init(name, dims, dtype)) {
    return nullptr;
  }
  if (!tensor->allocate()) {
    return nullptr;
  }
  return tensor;
}

std::shared_ptr<SimplifiedTensor> createTensor(const std::string &name,
                                               llvm::ArrayRef<int64_t> dims,
                                               llvm::ArrayRef<int64_t> strides,
                                               DataType dtype) {
  auto tensor = std::make_shared<SimplifiedTensor>();
  if (!tensor->init(name, dims, strides, dtype)) {
    return nullptr;
  }
  if (!tensor->allocate()) {
    return nullptr;
  }
  return tensor;
}

} // namespace mlir::nv_tensor_ir::reference
