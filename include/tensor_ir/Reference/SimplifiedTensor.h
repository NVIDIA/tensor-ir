// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef TENSOR_IR_REFERENCE_SIMPLIFIEDTENSOR_H
#define TENSOR_IR_REFERENCE_SIMPLIFIEDTENSOR_H

#include "tensor_ir/Artifact/KernelMetadata.h"
#include "tensor_ir/Support/Status.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"

#include <array>
#include <cassert>
#include <cstdint>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <vector>
namespace mlir::nv_tensor_ir::reference {

class TensorMemory;

/// Supported data types (simplified version)
enum class DataType {
  BOOL,
  FLOAT32,
  FLOAT16,
  BFLOAT16,
  F8E4M3FN,
  F8E5M2,
  F4E2M1FN,
  INT32,
  UINT32,
  INT8,
  UINT8,
  DOUBLE,
  INT64,
  UINT64,
  INT16,
  UINT16
};

/// Returns whether \p dtype represents an integer or boolean value.
bool isIntegerDataType(DataType dtype);

/// Returns whether \p dtype represents an unsigned integer value.
bool isUnsignedIntegerDataType(DataType dtype);

/// Returns whether \p dtype represents a floating-point value.
bool isFloatDataType(DataType dtype);

const char *getEnumName(DataType dtype);

/// Returns the runtime element type of \p dtype.
::tensor_ir::rt::ElementType toElementType(DataType dtype);

/// Tensor descriptor
struct TensorDesc {
  /// Dimensions
  std::vector<int64_t> dims{};
  /// Strides
  std::vector<int64_t> strides{};
  DataType dtype{DataType::FLOAT32};
  /// Initialization sets this to the shape product. The empty product is one
  /// for an initialized rank-zero tensor; zero marks an uninitialized object.
  int64_t totalElements{0};

  TensorDesc() = default;

  /// Automatically compute strides
  void computeStrides();

  /// Return the byte size of the complete strided storage footprint, or
  /// std::nullopt when the descriptor is invalid or the size overflows.
  std::optional<size_t> getSizeInBytes() const;

  /// Validate that the strided storage footprint is representable.
  Status
  validateStridedOffsetsWithinAllocation(const std::string &tensorName) const;

  void print(llvm::raw_ostream &os) const;
};

/// Utility functions
size_t getDataTypeSize(DataType dtype);

/// Return \p value as a JSON number, or as the string "nan", "inf", or "-inf"
/// when it is not finite, which JSON numbers cannot represent.
llvm::json::Value getJSONNumber(double value);

/// Result of comparing a tensor's elements against expected values.
struct TensorComparison {
  struct Mismatch {
    /// Row-major logical element index.
    int64_t index;
    double expected;
    double actual;
  };

  /// Maximum number of mismatches recorded in firstMismatches.
  static constexpr int64_t kMaxRecordedMismatches = 16;

  int64_t numElements = 0;
  int64_t numMismatches = 0;
  double maxAbsoluteError = 0;
  double maxRelativeError = 0;
  llvm::SmallVector<Mismatch> firstMismatches;

  bool matches() const { return numMismatches == 0; }
};

/// SimplifiedTensor - Tensor representation with metadata and memory
/// management
///
/// This class manages tensor metadata (shape, strides, data type) and delegates
/// memory management to the TensorMemory class through a smart pointer.
///
/// Memory lifecycle:
/// 1. init() - Initialize tensor descriptor
/// 2. allocate() - Create TensorMemory and allocate actual memory
/// 3. Use memory pointers for computation
/// 4. Automatic cleanup when SimplifiedTensor is destroyed
class SimplifiedTensor {
public:
  SimplifiedTensor();
  ~SimplifiedTensor();

  /// Disable copy, enable move
  SimplifiedTensor(const SimplifiedTensor &) = delete;
  SimplifiedTensor &operator=(const SimplifiedTensor &) = delete;
  SimplifiedTensor(SimplifiedTensor &&) noexcept;
  SimplifiedTensor &operator=(SimplifiedTensor &&) noexcept;

  // === Initialization ===
  bool init(const std::string &name, llvm::ArrayRef<int64_t> dims,
            DataType dtype);

  /// Initialize with explicit strides (skips computeStrides).
  bool init(const std::string &name, llvm::ArrayRef<int64_t> dims,
            llvm::ArrayRef<int64_t> strides, DataType dtype);

  // === Memory Management ===
  /// Allocate memory for this tensor
  /// Creates TensorMemory object and allocates all required memory buffers
  bool allocate();

  /// Check if memory has been allocated
  bool isAllocated() const;

  /// Validate metadata and memory required by reference-node computations.
  Status validate(const std::string &role) const;

  // === Data Access ===
  void *hostPtr();
  const void *hostPtr() const;

  /// Convert a logical row-major linear index into this tensor's strided
  /// storage offset.
  int64_t getStorageIndex(int64_t linearIndex) const;

  /// Convert a logical multi-dimensional index into this tensor's strided
  /// storage offset.
  int64_t getStorageIndex(llvm::ArrayRef<int64_t> indices) const;

  template <typename T>
  T &hostElement(int64_t linearIndex) {
    void *ptr = hostPtr();
    assert(ptr && "host memory must be allocated");
    return static_cast<T *>(ptr)[getStorageIndex(linearIndex)];
  }

  template <typename T>
  const T &hostElement(int64_t linearIndex) const {
    const void *ptr = hostPtr();
    assert(ptr && "host memory must be allocated");
    return static_cast<const T *>(ptr)[getStorageIndex(linearIndex)];
  }

  /// Access an element by its logical multi-dimensional coordinate.
  template <typename T>
  T &hostElement(llvm::ArrayRef<int64_t> coord) {
    void *ptr = hostPtr();
    assert(ptr && "host memory must be allocated");
    return static_cast<T *>(ptr)[getStorageIndex(coord)];
  }

  template <typename T>
  const T &hostElement(llvm::ArrayRef<int64_t> coord) const {
    const void *ptr = hostPtr();
    assert(ptr && "host memory must be allocated");
    return static_cast<const T *>(ptr)[getStorageIndex(coord)];
  }

  // === Data Fill ===
  /// Fill logical host elements with \p value converted to the tensor dtype.
  /// Returns false if storage is unavailable, the dtype is unsupported, or an
  /// integer dtype cannot represent \p value.
  bool fillConstant(double value);
  /// Fill host storage with values drawn from \p gen in [minVal, maxVal].
  /// Reuses the caller's generator so multi-tensor fills stay deterministic.
  bool fillRandom(float minVal, float maxVal, std::mt19937 &gen);

  /// Return the elements of a host-accessible buffer laid out like this
  /// tensor, in row-major logical order.
  llvm::json::Array getDataAsJSON(const void *dataPtr) const;

  // === Property Access ===
  const std::string &getName() const { return name; }
  const TensorDesc &getDesc() const { return desc; }
  DataType getDataType() const { return desc.dtype; }
  llvm::ArrayRef<int64_t> getDims() const { return desc.dims; }
  int64_t getTotalElements() const { return desc.totalElements; }
  std::optional<size_t> getSizeInBytes() const { return desc.getSizeInBytes(); }

  // === Utility Methods ===
  /// Print tensor metadata.
  void print(llvm::raw_ostream &os) const;

  /// Compare the elements of \p result, laid out like this tensor, against
  /// this tensor's host data. Integer and boolean elements must be equal; a
  /// floating-point element mismatches when both its relative error exceeds
  /// \p rtol and its absolute error exceeds \p atol.
  StatusOr<TensorComparison> compareAgainst(const void *result,
                                            double rtol = 1e-5,
                                            double atol = 1e-8) const;

private:
  /// Tensor metadata
  std::string name;
  TensorDesc desc;

  /// Memory management (delegated to TensorMemory via smart pointer)
  std::unique_ptr<TensorMemory> memory;
};

// === Factory Functions ===
std::shared_ptr<SimplifiedTensor> createTensor(const std::string &name,
                                               llvm::ArrayRef<int64_t> dims,
                                               DataType dtype);

/// Factory with explicit strides.
std::shared_ptr<SimplifiedTensor> createTensor(const std::string &name,
                                               llvm::ArrayRef<int64_t> dims,
                                               llvm::ArrayRef<int64_t> strides,
                                               DataType dtype);

} // namespace mlir::nv_tensor_ir::reference

#endif // TENSOR_IR_REFERENCE_SIMPLIFIEDTENSOR_H
