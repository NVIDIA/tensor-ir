// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Reference/ReferenceGraph.h"
#include "tensor_ir/Reference/ReferenceNode.h"
#include "tensor_ir/Reference/TensorMemory.h"

#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <gtest/gtest.h>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace mlir::nv_tensor_ir::reference;
using mlir::nv_tensor_ir::Comparator;
using mlir::nv_tensor_ir::GatherMode;
using IndexRangeList = llvm::SmallVector<std::pair<int64_t, int64_t>>;
using mlir::nv_tensor_ir::ReductionMode;
using mlir::nv_tensor_ir::ScatterCombiner;
using mlir::nv_tensor_ir::ScatterMode;
using mlir::nv_tensor_ir::Status;
using mlir::nv_tensor_ir::StatusOr;

namespace {

std::shared_ptr<SimplifiedTensor>
makeTensor(const std::string &name, const std::vector<int64_t> &dims,
           DataType dtype = DataType::FLOAT32) {
  auto tensor = createTensor(name, dims, dtype);
  if (tensor) {
    EXPECT_TRUE(tensor->allocate());
  }
  return tensor;
}

std::shared_ptr<SimplifiedTensor>
makeTensor(const std::string &name, const std::vector<int64_t> &dims,
           const std::vector<int64_t> &strides,
           DataType dtype = DataType::FLOAT32) {
  auto tensor = createTensor(name, dims, strides, dtype);
  if (tensor) {
    EXPECT_TRUE(tensor->allocate());
  }
  return tensor;
}

float *hostDataFloat(const std::shared_ptr<SimplifiedTensor> &tensor) {
  void *ptr = tensor ? tensor->hostPtr() : nullptr;
  EXPECT_NE(ptr, nullptr);
  return static_cast<float *>(ptr);
}

int32_t *hostDataI32(const std::shared_ptr<SimplifiedTensor> &tensor) {
  void *ptr = tensor ? tensor->hostPtr() : nullptr;
  EXPECT_NE(ptr, nullptr);
  return static_cast<int32_t *>(ptr);
}

bool *hostDataBool(const std::shared_ptr<SimplifiedTensor> &tensor) {
  void *ptr = tensor ? tensor->hostPtr() : nullptr;
  EXPECT_NE(ptr, nullptr);
  return static_cast<bool *>(ptr);
}

void fillContiguous(const std::shared_ptr<SimplifiedTensor> &tensor,
                    float startValue) {
  for (int64_t i = 0, totalElements = tensor->getTotalElements();
       i < totalElements; ++i) {
    tensor->hostElement<float>(i) = startValue + static_cast<float>(i);
  }
}

void fillLogical2D(const std::shared_ptr<SimplifiedTensor> &tensor,
                   float startValue) {
  const auto &dims = tensor->getDims();
  for (int64_t row = 0; row < dims[0]; ++row) {
    for (int64_t col = 0; col < dims[1]; ++col) {
      const int64_t linearIndex = row * dims[1] + col;
      tensor->hostElement<float>(linearIndex) =
          startValue + static_cast<float>(row * dims[1] + col);
    }
  }
}

void expectFloatData(const std::shared_ptr<SimplifiedTensor> &tensor,
                     const std::vector<float> &expected) {
  ASSERT_EQ(tensor->getTotalElements(), static_cast<int64_t>(expected.size()));

  float *data = hostDataFloat(tensor);
  for (int64_t idx = 0; idx < tensor->getTotalElements(); ++idx) {
    EXPECT_EQ(data[idx], expected[idx]);
  }
}

void expectBoolData(const std::shared_ptr<SimplifiedTensor> &tensor,
                    const std::vector<bool> &expected) {
  ASSERT_EQ(tensor->getTotalElements(), static_cast<int64_t>(expected.size()));

  bool *data = hostDataBool(tensor);
  for (int64_t idx = 0; idx < tensor->getTotalElements(); ++idx) {
    EXPECT_EQ(data[idx], expected[idx]);
  }
}

double roundToDataType(double value, DataType dtype) {
  switch (dtype) {
  case DataType::BOOL:
    return value != 0.0 ? 1.0 : 0.0;
  case DataType::FLOAT32:
    return static_cast<double>(static_cast<float>(value));
  case DataType::FLOAT16:
    return static_cast<double>(__half2float(__double2half(value)));
  case DataType::BFLOAT16:
    return static_cast<double>(static_cast<float>(nv_bfloat16(value)));
  case DataType::F8E4M3FN:
    return static_cast<double>(static_cast<float>(__nv_fp8_e4m3(value)));
  case DataType::F8E5M2:
    return static_cast<double>(static_cast<float>(__nv_fp8_e5m2(value)));
  case DataType::F4E2M1FN:
    ADD_FAILURE() << "Packed F4 is not supported by roundToDataType";
    return 0.0;
  case DataType::DOUBLE:
    return value;
  case DataType::INT32:
    return static_cast<double>(static_cast<int32_t>(std::trunc(value)));
  case DataType::UINT32:
    return static_cast<double>(static_cast<uint32_t>(std::trunc(value)));
  case DataType::INT8:
    return static_cast<double>(static_cast<int8_t>(std::trunc(value)));
  case DataType::UINT8:
    return static_cast<double>(static_cast<uint8_t>(std::trunc(value)));
  case DataType::INT64:
    return static_cast<double>(static_cast<int64_t>(std::trunc(value)));
  case DataType::UINT64:
    return static_cast<double>(static_cast<uint64_t>(std::trunc(value)));
  case DataType::INT16:
    return static_cast<double>(static_cast<int16_t>(std::trunc(value)));
  case DataType::UINT16:
    return static_cast<double>(static_cast<uint16_t>(std::trunc(value)));
  }
  return 0.0;
}

/// Absolute tolerances when comparing double goldens against dtype-rounded
/// floating-point results (fp16/bf16 store float32 compute rounded down).
double getAbsTolerance(DataType dtype) {
  static const std::map<DataType, double> kAbsToleranceByDtype = {
      {DataType::DOUBLE, 1e-5},
      {DataType::FLOAT32, 1e-5},
      {DataType::FLOAT16, 1e-3},
      {DataType::BFLOAT16, 5e-3},
  };
  const auto it = kAbsToleranceByDtype.find(dtype);
  EXPECT_TRUE(it != kAbsToleranceByDtype.end())
      << "Missing abs tolerance for " << getEnumName(dtype);
  return it != kAbsToleranceByDtype.end() ? it->second : 0.0;
}

void writeValue(const std::shared_ptr<SimplifiedTensor> &tensor, int64_t idx,
                double value) {
  switch (tensor->getDataType()) {
  case DataType::BOOL:
    tensor->hostElement<bool>(idx) = value != 0.0;
    return;
  case DataType::FLOAT32:
    tensor->hostElement<float>(idx) = static_cast<float>(value);
    return;
  case DataType::FLOAT16:
    tensor->hostElement<half>(idx) = __double2half(value);
    return;
  case DataType::BFLOAT16:
    tensor->hostElement<nv_bfloat16>(idx) = nv_bfloat16(value);
    return;
  case DataType::F8E4M3FN:
    tensor->hostElement<__nv_fp8_e4m3>(idx) = __nv_fp8_e4m3(value);
    return;
  case DataType::F8E5M2:
    tensor->hostElement<__nv_fp8_e5m2>(idx) = __nv_fp8_e5m2(value);
    return;
  case DataType::F4E2M1FN:
    ADD_FAILURE() << "Packed F4 is not supported by writeValue";
    return;
  case DataType::DOUBLE:
    tensor->hostElement<double>(idx) = value;
    return;
  case DataType::INT32:
    tensor->hostElement<int32_t>(idx) = static_cast<int32_t>(std::trunc(value));
    return;
  case DataType::UINT32:
    tensor->hostElement<uint32_t>(idx) =
        static_cast<uint32_t>(std::trunc(value));
    return;
  case DataType::INT8:
    tensor->hostElement<int8_t>(idx) = static_cast<int8_t>(std::trunc(value));
    return;
  case DataType::UINT8:
    tensor->hostElement<uint8_t>(idx) = static_cast<uint8_t>(std::trunc(value));
    return;
  case DataType::INT64:
    tensor->hostElement<int64_t>(idx) = static_cast<int64_t>(std::trunc(value));
    return;
  case DataType::UINT64:
    tensor->hostElement<uint64_t>(idx) =
        static_cast<uint64_t>(std::trunc(value));
    return;
  case DataType::INT16:
    tensor->hostElement<int16_t>(idx) = static_cast<int16_t>(std::trunc(value));
    return;
  case DataType::UINT16:
    tensor->hostElement<uint16_t>(idx) =
        static_cast<uint16_t>(std::trunc(value));
    return;
  }
}

double readValue(const std::shared_ptr<SimplifiedTensor> &tensor, int64_t idx) {
  switch (tensor->getDataType()) {
  case DataType::BOOL:
    return tensor->hostElement<bool>(idx) ? 1.0 : 0.0;
  case DataType::FLOAT32:
    return static_cast<double>(tensor->hostElement<float>(idx));
  case DataType::FLOAT16:
    return static_cast<double>(__half2float(tensor->hostElement<half>(idx)));
  case DataType::BFLOAT16:
    return static_cast<double>(
        static_cast<float>(tensor->hostElement<nv_bfloat16>(idx)));
  case DataType::F8E4M3FN:
    return static_cast<double>(
        static_cast<float>(tensor->hostElement<__nv_fp8_e4m3>(idx)));
  case DataType::F8E5M2:
    return static_cast<double>(
        static_cast<float>(tensor->hostElement<__nv_fp8_e5m2>(idx)));
  case DataType::F4E2M1FN:
    ADD_FAILURE() << "Packed F4 is not supported by readValue";
    return 0.0;
  case DataType::DOUBLE:
    return tensor->hostElement<double>(idx);
  case DataType::INT32:
    return static_cast<double>(tensor->hostElement<int32_t>(idx));
  case DataType::UINT32:
    return static_cast<double>(tensor->hostElement<uint32_t>(idx));
  case DataType::INT8:
    return static_cast<double>(tensor->hostElement<int8_t>(idx));
  case DataType::UINT8:
    return static_cast<double>(tensor->hostElement<uint8_t>(idx));
  case DataType::INT64:
    return static_cast<double>(tensor->hostElement<int64_t>(idx));
  case DataType::UINT64:
    return static_cast<double>(tensor->hostElement<uint64_t>(idx));
  case DataType::INT16:
    return static_cast<double>(tensor->hostElement<int16_t>(idx));
  case DataType::UINT16:
    return static_cast<double>(tensor->hostElement<uint16_t>(idx));
  }
  return 0.0;
}

struct ConvertCase {
  DataType inputType;
  DataType outputType;
};

class ConvertNodeTest : public ::testing::TestWithParam<ConvertCase> {};

class BoolConvertNodeTest : public ::testing::TestWithParam<DataType> {};

struct ConstantSplatCase {
  DataType dtype;
  double value;
};

class ConstantSplatNodeTest
    : public ::testing::TestWithParam<ConstantSplatCase> {};

struct BinaryPointwiseCase {
  DataType dtype;
  BinaryPointwiseMode mode;
  std::vector<double> lhsValues;
  std::vector<double> rhsValues;
  std::vector<double> expectedValues;

  BinaryPointwiseCase(DataType dtype, BinaryPointwiseMode mode,
                      std::vector<double> expectedValues)
      : dtype(dtype), mode(mode),
        lhsValues(
            dtype == DataType::BOOL
                ? std::vector<double>{0.0, 0.0, 1.0, 1.0, 0.0, 1.0}
                : std::vector<double>{10.0, 11.0, 12.0, 13.0, 14.0, 15.0}),
        rhsValues(dtype == DataType::BOOL
                      ? std::vector<double>{0.0, 1.0, 0.0, 1.0, 1.0, 0.0}
                      : std::vector<double>{2.0, 3.0, 4.0, 5.0, 6.0, 7.0}),
        expectedValues(std::move(expectedValues)) {}

  BinaryPointwiseCase(DataType dtype, BinaryPointwiseMode mode,
                      std::vector<double> lhsValues,
                      std::vector<double> rhsValues,
                      std::vector<double> expectedValues)
      : dtype(dtype), mode(mode), lhsValues(std::move(lhsValues)),
        rhsValues(std::move(rhsValues)),
        expectedValues(std::move(expectedValues)) {}
};

struct UnaryPointwiseCase {
  DataType dtype;
  UnaryPointwiseMode mode;
};

struct ParametricUnaryPointwiseCase {
  DataType dtype;
  ParametricUnaryPointwiseMode mode;
  double beta;
};

struct ParametricBinaryPointwiseCase {
  DataType dtype;
  ParametricBinaryPointwiseMode mode;
  double beta;
  std::vector<double> expectedValues;
};

class UnaryPointwiseNodeTest
    : public ::testing::TestWithParam<UnaryPointwiseCase> {};

class ParametricUnaryPointwiseNodeTest
    : public ::testing::TestWithParam<ParametricUnaryPointwiseCase> {};

class ParametricBinaryPointwiseNodeTest
    : public ::testing::TestWithParam<ParametricBinaryPointwiseCase> {};

class BinaryPointwiseNodeTest
    : public ::testing::TestWithParam<BinaryPointwiseCase> {};

class InstrumentedNode : public Node {
public:
  InstrumentedNode(Status validationStatus, Status computationStatus)
      : Node("instrumented"), validationStatus(validationStatus),
        computationStatus(computationStatus) {}

  Status validate() const override {
    ++validationCount;
    return validationStatus;
  }

  mutable int validationCount = 0;
  int computationCount = 0;

private:
  Status computeValidated() override {
    ++computationCount;
    return computationStatus;
  }

  Status validationStatus;
  Status computationStatus;
};

double applyUnaryPointwise(UnaryPointwiseMode mode, double value,
                           DataType dtype) {
  switch (mode) {
  case UnaryPointwiseMode::ABS:
    return std::abs(value);
  case UnaryPointwiseMode::CEIL:
    if (dtype == DataType::DOUBLE) {
      return std::ceil(value);
    }
    return static_cast<double>(std::ceil(static_cast<float>(value)));
  case UnaryPointwiseMode::COS:
    if (dtype == DataType::DOUBLE) {
      return std::cos(value);
    }
    return static_cast<double>(std::cos(static_cast<float>(value)));
  case UnaryPointwiseMode::ERF:
    if (dtype == DataType::DOUBLE) {
      return std::erf(value);
    }
    return static_cast<double>(std::erf(static_cast<float>(value)));
  case UnaryPointwiseMode::EXP:
    if (dtype == DataType::DOUBLE) {
      return std::exp(value);
    }
    return static_cast<double>(std::exp(static_cast<float>(value)));
  case UnaryPointwiseMode::FLOOR:
    if (dtype == DataType::DOUBLE) {
      return std::floor(value);
    }
    return static_cast<double>(std::floor(static_cast<float>(value)));
  case UnaryPointwiseMode::GELU_FWD:
    if (dtype == DataType::DOUBLE) {
      return 0.5 * value * (1.0 + std::erf(value / std::sqrt(2.0)));
    }
    return static_cast<double>(
        0.5f * static_cast<float>(value) *
        (1.0f + std::erf(static_cast<float>(value) / std::sqrt(2.0f))));
  case UnaryPointwiseMode::LOG:
    if (dtype == DataType::DOUBLE) {
      return std::log(value);
    }
    return static_cast<double>(std::log(static_cast<float>(value)));
  case UnaryPointwiseMode::NEG:
    return -value;
  case UnaryPointwiseMode::RELU_FWD:
    return std::max(value, 0.0);
  case UnaryPointwiseMode::SIN:
    if (dtype == DataType::DOUBLE) {
      return std::sin(value);
    }
    return static_cast<double>(std::sin(static_cast<float>(value)));
  case UnaryPointwiseMode::SQRT:
    if (dtype == DataType::DOUBLE) {
      return std::sqrt(value);
    }
    return static_cast<double>(std::sqrt(static_cast<float>(value)));
  case UnaryPointwiseMode::RSQRT:
    if (dtype == DataType::DOUBLE) {
      return 1.0 / std::sqrt(value);
    }
    return static_cast<double>(1.0f / std::sqrt(static_cast<float>(value)));
  case UnaryPointwiseMode::TAN:
    if (dtype == DataType::DOUBLE) {
      return std::tan(value);
    }
    return static_cast<double>(std::tan(static_cast<float>(value)));
  case UnaryPointwiseMode::TANH_FWD:
    if (dtype == DataType::DOUBLE) {
      return std::tanh(value);
    }
    return static_cast<double>(std::tanh(static_cast<float>(value)));
  case UnaryPointwiseMode::RECIPROCAL:
    if (dtype == DataType::DOUBLE) {
      return 1.0 / value;
    }
    return static_cast<double>(1.0f / static_cast<float>(value));
  case UnaryPointwiseMode::SIGMOID:
    if (dtype == DataType::DOUBLE) {
      return 1.0 / (1.0 + std::exp(-value));
    }
    return static_cast<double>(1.0f /
                               (1.0f + std::exp(-static_cast<float>(value))));
  case UnaryPointwiseMode::GELU_APPROX_TANH: {
    constexpr double kSqrtTwoOverPi = 0.7978845608028654;
    constexpr double kGeluTanhCoeff = 0.044715;
    if (dtype == DataType::DOUBLE) {
      const double xCubed = value * value * value;
      const double tanhInput =
          kSqrtTwoOverPi * (value + kGeluTanhCoeff * xCubed);
      return 0.5 * value * (1.0 + std::tanh(tanhInput));
    }
    const float floatValue = static_cast<float>(value);
    const float xCubed = floatValue * floatValue * floatValue;
    const float tanhInput =
        static_cast<float>(kSqrtTwoOverPi) *
        (floatValue + static_cast<float>(kGeluTanhCoeff) * xCubed);
    return static_cast<double>(0.5f * floatValue *
                               (1.0f + std::tanh(tanhInput)));
  }
  case UnaryPointwiseMode::BITWISE_NOT:
    return value == 0.0 ? 1.0 : 0.0;
  }
  return 0.0;
}

template <typename T>
T applyParametricUnaryPointwiseTyped(ParametricUnaryPointwiseMode mode, T value,
                                     T beta) {
  switch (mode) {
  case ParametricUnaryPointwiseMode::SOFTPLUS_FWD: {
    const T betaValue = beta * value;
    return (std::max(betaValue, static_cast<T>(0)) +
            std::log1p(std::exp(-std::abs(betaValue)))) /
           beta;
  }
  case ParametricUnaryPointwiseMode::SWISH_FWD:
    return value / (static_cast<T>(1) + std::exp(-beta * value));
  case ParametricUnaryPointwiseMode::ELU_FWD:
    return value > static_cast<T>(0) ? value : beta * std::expm1(value);
  }
  return T{};
}

double applyParametricUnaryPointwise(ParametricUnaryPointwiseMode mode,
                                     double value, double beta,
                                     DataType dtype) {
  if (dtype == DataType::DOUBLE) {
    return applyParametricUnaryPointwiseTyped(mode, value, beta);
  }
  return static_cast<double>(applyParametricUnaryPointwiseTyped(
      mode, static_cast<float>(value), static_cast<float>(beta)));
}

std::vector<double>
getUnaryPointwiseInputValues(const UnaryPointwiseCase &testCase) {
  if (testCase.dtype == DataType::BOOL) {
    return {0.0, 1.0, 1.0, 0.0};
  }
  if (testCase.mode == UnaryPointwiseMode::SQRT ||
      testCase.mode == UnaryPointwiseMode::RSQRT ||
      testCase.mode == UnaryPointwiseMode::LOG) {
    return {0.25, 1.0, 4.0, 9.0};
  }
  if (testCase.mode == UnaryPointwiseMode::RECIPROCAL) {
    return {-4.0, -1.0, 0.25, 2.0};
  }
  if (testCase.dtype == DataType::INT32 || testCase.dtype == DataType::INT16 ||
      testCase.dtype == DataType::INT64) {
    return {-3.0, -1.0, 2.0, 4.0};
  }
  if (testCase.dtype == DataType::INT8) {
    return {-8.0, -1.0, 2.0, 7.0};
  }
  if (isUnsignedIntegerDataType(testCase.dtype)) {
    return {0.0, 1.0, 2.0, 7.0};
  }
  if (testCase.mode == UnaryPointwiseMode::RELU_FWD) {
    return {-2.25, -0.25, 0.0, 2.25};
  }
  return {-2.25, -0.25, 0.25, 2.25};
}

std::string getBinaryPointwiseCaseName(
    const ::testing::TestParamInfo<BinaryPointwiseCase> &info) {
  return std::string(getEnumName(info.param.mode));
}

std::vector<ConvertCase> makeSupportedConvertCases() {
  static constexpr DataType kTypes[] = {DataType::FLOAT32,  DataType::FLOAT16,
                                        DataType::BFLOAT16, DataType::F8E4M3FN,
                                        DataType::F8E5M2,   DataType::DOUBLE,
                                        DataType::INT16,    DataType::INT32,
                                        DataType::INT64,    DataType::BOOL};
  std::vector<ConvertCase> cases;
  for (DataType inputType : kTypes) {
    for (DataType outputType : kTypes) {
      if (inputType == DataType::BOOL) {
        continue;
      }
      cases.push_back({inputType, outputType});
    }
  }
  return cases;
}

std::string
getConvertCaseName(const ::testing::TestParamInfo<ConvertCase> &info) {
  const ConvertCase &testCase = info.param;
  return std::string(getEnumName(testCase.inputType)) + "To" +
         getEnumName(testCase.outputType);
}

std::vector<UnaryPointwiseCase> makeSupportedUnaryPointwiseCases() {
  static constexpr DataType kFloatDtypes[] = {
      DataType::FLOAT32, DataType::FLOAT16, DataType::BFLOAT16,
      DataType::DOUBLE};
  static constexpr UnaryPointwiseMode kFloatModes[] = {
      UnaryPointwiseMode::ABS,      UnaryPointwiseMode::CEIL,
      UnaryPointwiseMode::COS,      UnaryPointwiseMode::ERF,
      UnaryPointwiseMode::EXP,      UnaryPointwiseMode::FLOOR,
      UnaryPointwiseMode::GELU_FWD, UnaryPointwiseMode::LOG,
      UnaryPointwiseMode::NEG,      UnaryPointwiseMode::RELU_FWD,
      UnaryPointwiseMode::SIN,      UnaryPointwiseMode::SQRT,
      UnaryPointwiseMode::RSQRT,    UnaryPointwiseMode::TAN,
      UnaryPointwiseMode::TANH_FWD, UnaryPointwiseMode::RECIPROCAL,
      UnaryPointwiseMode::SIGMOID,  UnaryPointwiseMode::GELU_APPROX_TANH,
  };

  std::vector<UnaryPointwiseCase> cases;
  for (DataType dtype : kFloatDtypes) {
    for (UnaryPointwiseMode mode : kFloatModes) {
      cases.push_back({dtype, mode});
    }
  }
  for (DataType dtype :
       {DataType::INT8, DataType::UINT8, DataType::INT16, DataType::UINT16,
        DataType::INT32, DataType::UINT32, DataType::INT64, DataType::UINT64}) {
    cases.push_back({dtype, UnaryPointwiseMode::ABS});
  }
  cases.push_back({DataType::BOOL, UnaryPointwiseMode::BITWISE_NOT});
  return cases;
}

std::vector<BinaryPointwiseCase> makeFloatBinaryPointwiseCases() {
  static constexpr DataType kFloatDtypes[] = {
      DataType::FLOAT32, DataType::FLOAT16, DataType::BFLOAT16,
      DataType::DOUBLE};
  const std::vector<double> reluInputs = {-2.0, 0.0, 0.5, 3.0};
  const std::vector<double> activationInputs = {-2.0, -0.5, 0.0, 1.5};
  const std::vector<double> gradients = {1.0, -2.0, 0.5, 3.0};
  const std::vector<double> geluInputs = {-6.0, -1.5, 0.0, 1.5, 6.0};
  const std::vector<double> geluGradients = {2.0, -0.75, 1.25, 1.5, -2.0};
  const std::vector<double> atan2Lhs = {1.0, 1.0, -1.0, -1.0};
  const std::vector<double> atan2Rhs = {1.0, -1.0, -1.0, 1.0};

  std::vector<BinaryPointwiseCase> cases;
  for (DataType dtype : kFloatDtypes) {
    cases.emplace_back(dtype, BinaryPointwiseMode::ADD,
                       std::vector<double>{12.0, 14.0, 16.0, 18.0, 20.0, 22.0});
    cases.emplace_back(dtype, BinaryPointwiseMode::SUB,
                       std::vector<double>{8.0, 8.0, 8.0, 8.0, 8.0, 8.0});
    cases.emplace_back(
        dtype, BinaryPointwiseMode::MUL,
        std::vector<double>{20.0, 33.0, 48.0, 65.0, 84.0, 105.0});
    cases.emplace_back(dtype, BinaryPointwiseMode::DIV,
                       std::vector<double>{5.0, 11.0 / 3.0, 3.0, 13.0 / 5.0,
                                           14.0 / 6.0, 15.0 / 7.0});
    cases.emplace_back(dtype, BinaryPointwiseMode::MAX,
                       std::vector<double>{10.0, 11.0, 12.0, 13.0, 14.0, 15.0});
    cases.emplace_back(dtype, BinaryPointwiseMode::MIN,
                       std::vector<double>{2.0, 3.0, 4.0, 5.0, 6.0, 7.0});
    cases.emplace_back(
        dtype, BinaryPointwiseMode::POW,
        std::vector<double>{2.0, 3.0, 4.0, 5.0, 6.0, 7.0},
        std::vector<double>{2.0, 3.0, 4.0, 3.0, 2.0, 2.0},
        std::vector<double>{4.0, 27.0, 256.0, 125.0, 36.0, 49.0});
    cases.emplace_back(dtype, BinaryPointwiseMode::MOD,
                       std::vector<double>{0.0, 2.0, 0.0, 3.0, 2.0, 1.0});
    cases.emplace_back(dtype, BinaryPointwiseMode::REM,
                       std::vector<double>{0.0, 2.0, 0.0, 3.0, 2.0, 1.0});
    cases.emplace_back(dtype, BinaryPointwiseMode::ADD_SQUARE,
                       std::vector<double>{14.0, 20.0, 28.0, 38.0, 50.0, 64.0});
    cases.emplace_back(dtype, BinaryPointwiseMode::RELU_BWD, reluInputs,
                       std::vector<double>{1.0, 2.0, -3.0, 4.0},
                       std::vector<double>{0.0, 0.0, -3.0, 4.0});
    // Golden values for sigmoid'(x) * dy and (1 - tanh(x)^2) * dy.
    cases.emplace_back(
        dtype, BinaryPointwiseMode::SIGMOID_BWD, activationInputs, gradients,
        std::vector<double>{0.1049935854035065, -0.470007424403189, 0.125,
                            0.44743935621099856});
    cases.emplace_back(
        dtype, BinaryPointwiseMode::TANH_BWD, activationInputs, gradients,
        std::vector<double>{0.07065082485316443, -1.5728954659318548, 0.5,
                            0.5421199167709457});
    cases.emplace_back(
        dtype, BinaryPointwiseMode::GELU_BWD, geluInputs, geluGradients,
        std::vector<double>{-7.093741890805278e-08, 0.095601894172484658, 0.625,
                            1.6912037883449693, -2.0000000709374186});
    cases.emplace_back(dtype, BinaryPointwiseMode::GELU_APPROX_TANH_BWD,
                       activationInputs, gradients,
                       std::vector<double>{-0.08609925662361825,
                                           -0.2652601929307153, 0.25,
                                           3.3831323794543});
    cases.emplace_back(
        dtype, BinaryPointwiseMode::ATAN2, atan2Lhs, atan2Rhs,
        std::vector<double>{std::atan2(1.0, 1.0), std::atan2(1.0, -1.0),
                            std::atan2(-1.0, -1.0), std::atan2(-1.0, 1.0)});
  }
  return cases;
}

std::string getTypedBinaryPointwiseCaseName(
    const ::testing::TestParamInfo<BinaryPointwiseCase> &info) {
  return std::string(getEnumName(info.param.dtype)) +
         getEnumName(info.param.mode);
}

std::string getUnaryPointwiseCaseName(
    const ::testing::TestParamInfo<UnaryPointwiseCase> &info) {
  const UnaryPointwiseCase &testCase = info.param;
  return std::string(getEnumName(testCase.dtype)) + getEnumName(testCase.mode);
}

std::string getParametricUnaryPointwiseCaseName(
    const ::testing::TestParamInfo<ParametricUnaryPointwiseCase> &info) {
  const ParametricUnaryPointwiseCase &testCase = info.param;
  return std::string(getEnumName(testCase.dtype)) + getEnumName(testCase.mode);
}

std::vector<ParametricBinaryPointwiseCase>
makeSupportedParametricBinaryPointwiseCases() {
  static constexpr DataType kFloatDtypes[] = {
      DataType::FLOAT32, DataType::FLOAT16, DataType::BFLOAT16,
      DataType::DOUBLE};
  const std::vector<double> softplusExpected = {
      0.01798620996209156, -0.5378828427399902, 0.25, 2.8577223804673};
  const std::vector<double> swishExpected = {
      -0.08810410601516963, -0.314800111006493, 0.25, 3.296192730289971};
  const std::vector<double> eluExpected = {0.03383382080915317,
                                           -0.3032653298563167, 0.125, 3.0};

  std::vector<ParametricBinaryPointwiseCase> cases;
  for (DataType dtype : kFloatDtypes) {
    cases.push_back({dtype, ParametricBinaryPointwiseMode::SOFTPLUS_BWD,
                     /*beta=*/2.0, softplusExpected});
    cases.push_back({dtype, ParametricBinaryPointwiseMode::SWISH_BWD,
                     /*beta=*/1.5, swishExpected});
    cases.push_back({dtype, ParametricBinaryPointwiseMode::ELU_BWD,
                     /*beta=*/0.25, eluExpected});
  }
  return cases;
}

std::string getParametricBinaryPointwiseCaseName(
    const ::testing::TestParamInfo<ParametricBinaryPointwiseCase> &info) {
  const ParametricBinaryPointwiseCase &testCase = info.param;
  return std::string(getEnumName(testCase.dtype)) + getEnumName(testCase.mode);
}

} // namespace

TEST(TensorMemoryTest, AllocatesZeroInitializedMemoryOnConstruction) {
  constexpr size_t kSizeInBytes = 32;
  TensorMemory memory(kSizeInBytes);

  ASSERT_TRUE(memory.isAllocated());
  const TensorMemory &constMemory = memory;
  const auto *bytes = static_cast<const uint8_t *>(constMemory.hostPtr());
  ASSERT_NE(bytes, nullptr);
  EXPECT_TRUE(std::all_of(bytes, bytes + kSizeInBytes,
                          [](uint8_t value) { return value == 0; }));
}

TEST(NodeExecutionTest, ValidatesExactlyOnceBeforeComputing) {
  InstrumentedNode node(Status::Ok(), Status::Ok());

  Status status = node.execute();

  EXPECT_TRUE(status.ok()) << status.message();
  EXPECT_EQ(node.validationCount, 1);
  EXPECT_EQ(node.computationCount, 1);
}

TEST(NodeExecutionTest, SkipsComputationWhenValidationFails) {
  InstrumentedNode node(Status::InvalidArgument("invalid node"), Status::Ok());

  Status status = node.execute();

  EXPECT_FALSE(status.ok());
  EXPECT_EQ(status.message(), "invalid node");
  EXPECT_EQ(node.validationCount, 1);
  EXPECT_EQ(node.computationCount, 0);
}

TEST(MatmulNodeTest, ExecuteRejectsDimensionMismatch) {
  auto lhs = makeTensor("lhs", {2, 3});
  auto rhs = makeTensor("rhs", {4, 2});
  auto output = makeTensor("output", {2, 2});
  ASSERT_NE(lhs, nullptr);
  ASSERT_NE(rhs, nullptr);
  ASSERT_NE(output, nullptr);

  fillContiguous(output, 10.0f);

  Status status = MatmulNode(lhs, rhs, output).execute();

  EXPECT_FALSE(status.ok());
  expectFloatData(output, {10.0f, 11.0f, 12.0f, 13.0f});
}

TEST(SimplifiedTensorIndexingTest, MapsLogicalIndicesThroughExplicitStrides) {
  auto tensor = makeTensor("strided", {2, 3}, {1, 2});
  ASSERT_NE(tensor, nullptr);

  EXPECT_EQ(tensor->getStorageIndex(0), 0);
  EXPECT_EQ(tensor->getStorageIndex(1), 2);
  EXPECT_EQ(tensor->getStorageIndex(2), 4);
  EXPECT_EQ(tensor->getStorageIndex(3), 1);
  EXPECT_EQ(tensor->getStorageIndex(4), 3);
  EXPECT_EQ(tensor->getStorageIndex(5), 5);

  const int64_t indices[] = {1, 2};
  EXPECT_EQ(tensor->getStorageIndex(indices), 5);

  tensor->hostElement<float>(4) = 42.0f;
  EXPECT_EQ(hostDataFloat(tensor)[3], 42.0f);

  const SimplifiedTensor &constTensor = *tensor;
  EXPECT_EQ(constTensor.hostElement<float>(4), 42.0f);
}

TEST(SimplifiedTensorSizeTest, DerivesByteSizeFromDescriptor) {
  auto f32 = createTensor("f32", {2, 3}, DataType::FLOAT32);
  auto i8 = createTensor("i8", {2, 3}, DataType::INT8);
  auto f4Odd = createTensor("f4_odd", {3}, DataType::F4E2M1FN);
  auto f4Even = createTensor("f4_even", {4}, DataType::F4E2M1FN);
  auto f4Strided =
      createTensor("f4_strided", {2, 3}, {1, 2}, DataType::F4E2M1FN);
  auto strided = createTensor("strided", {2, 3}, {1, 2}, DataType::FLOAT32);
  auto padded = createTensor("padded", {8, 8}, {16, 1}, DataType::FLOAT32);
  ASSERT_NE(f32, nullptr);
  ASSERT_NE(i8, nullptr);
  ASSERT_NE(f4Odd, nullptr);
  ASSERT_NE(f4Even, nullptr);
  ASSERT_NE(f4Strided, nullptr);
  ASSERT_NE(strided, nullptr);
  ASSERT_NE(padded, nullptr);

  EXPECT_EQ(f32->getSizeInBytes(), f32->getDesc().getSizeInBytes());
  EXPECT_EQ(f32->getSizeInBytes(), std::optional<size_t>(24u));
  EXPECT_EQ(i8->getSizeInBytes(), i8->getDesc().getSizeInBytes());
  EXPECT_EQ(i8->getSizeInBytes(), std::optional<size_t>(6u));
  EXPECT_EQ(f4Odd->getSizeInBytes(), std::optional<size_t>(2u));
  EXPECT_EQ(f4Even->getSizeInBytes(), std::optional<size_t>(2u));
  EXPECT_EQ(f4Strided->getSizeInBytes(), std::optional<size_t>(3u));
  EXPECT_EQ(strided->getSizeInBytes(), strided->getDesc().getSizeInBytes());
  EXPECT_EQ(strided->getSizeInBytes(), std::optional<size_t>(24u));
  EXPECT_EQ(padded->getSizeInBytes(), std::optional<size_t>(480u));
  EXPECT_TRUE(padded->validate("padded").ok());

  TensorDesc zeroSized;
  zeroSized.dims = {2, 0, 3};
  zeroSized.strides = {3, 3, 1};
  EXPECT_EQ(zeroSized.getSizeInBytes(), std::optional<size_t>(0u));

  TensorDesc overflowing;
  overflowing.dims = {2};
  overflowing.strides = {std::numeric_limits<int64_t>::max()};
  EXPECT_FALSE(overflowing.getSizeInBytes().has_value());

  ASSERT_TRUE(f32->allocate());
  ASSERT_NE(f32->hostPtr(), nullptr);
}

TEST(SimplifiedTensorSizeTest, RejectsMismatchedShapeAndStrideRanks) {
  SimplifiedTensor tensor;
  EXPECT_FALSE(tensor.init("rank_mismatch", /*dims=*/{2, 3}, /*strides=*/{1},
                           DataType::FLOAT32));
}

TEST(SimplifiedTensorSizeTest, RejectsNegativeDimension) {
  SimplifiedTensor tensor;
  ASSERT_TRUE(tensor.init("negative_dimension", /*dims=*/{-2, 3},
                          /*strides=*/{3, 1}, DataType::FLOAT32));
  EXPECT_FALSE(tensor.getSizeInBytes().has_value());
  EXPECT_FALSE(tensor.getDesc()
                   .validateStridedOffsetsWithinAllocation(tensor.getName())
                   .ok());
}

TEST(SimplifiedTensorSizeTest, RejectsNegativeStride) {
  SimplifiedTensor tensor;
  ASSERT_TRUE(tensor.init("negative_stride", /*dims=*/{2, 3},
                          /*strides=*/{3, -1}, DataType::FLOAT32));
  EXPECT_FALSE(tensor.getSizeInBytes().has_value());
  EXPECT_FALSE(tensor.getDesc()
                   .validateStridedOffsetsWithinAllocation(tensor.getName())
                   .ok());
}

TEST(SimplifiedTensorSizeTest, DetectsStorageOffsetOverflowWithoutAllocating) {
  // On a size_t with N bits, maxStride is 2^(N-1)-1. All shape products
  // remain small; only the physical strides approach the storage-size limit.
  const int64_t maxStride = std::numeric_limits<size_t>::max() / 2;
  struct OverflowCase {
    const char *name;
    std::vector<int64_t> dims;
    std::vector<int64_t> strides;
  };
  const OverflowCase cases[] = {
      {"offset_multiplication", {4}, {maxStride}},
      {"offset_accumulation", {2, 2, 2}, {maxStride, maxStride, 2}},
      {"element_count", {2, 2, 2}, {maxStride, maxStride, 1}},
  };
  for (const auto &test : cases) {
    SCOPED_TRACE(test.name);
    SimplifiedTensor tensor;
    ASSERT_TRUE(
        tensor.init(test.name, test.dims, test.strides, DataType::INT8));
    EXPECT_FALSE(tensor.getSizeInBytes().has_value());
    EXPECT_FALSE(tensor.getDesc()
                     .validateStridedOffsetsWithinAllocation(tensor.getName())
                     .ok());
  }

  // The last element is at 2*maxStride = SIZE_MAX-1, so SIZE_MAX bytes
  // are representable. Query this boundary without allocating its storage.
  SimplifiedTensor representable;
  ASSERT_TRUE(representable.init("representable", /*dims=*/{3},
                                 /*strides=*/{maxStride}, DataType::INT8));
  EXPECT_EQ(representable.getSizeInBytes(),
            std::optional<size_t>(std::numeric_limits<size_t>::max()));
  EXPECT_TRUE(
      representable.getDesc()
          .validateStridedOffsetsWithinAllocation(representable.getName())
          .ok());
}

TEST(SimplifiedTensorTest, FillsAndComparesEveryDataTypeWithExplicitStrides) {
  for (DataType dtype :
       {DataType::BOOL, DataType::FLOAT32, DataType::FLOAT16,
        DataType::BFLOAT16, DataType::F8E4M3FN, DataType::F8E5M2,
        DataType::DOUBLE, DataType::INT8, DataType::UINT8, DataType::INT16,
        DataType::UINT16, DataType::INT32, DataType::UINT32, DataType::INT64,
        DataType::UINT64}) {
    SCOPED_TRACE(getEnumName(dtype));
    auto tensor = makeTensor("tensor", {2, 3}, {7, 2}, dtype);
    auto golden = makeTensor("golden", {2, 3}, {7, 2}, dtype);
    ASSERT_TRUE(tensor && golden);
    std::mt19937 actualGenerator(42), expectedGenerator(42);
    if (dtype == DataType::UINT8) {
      EXPECT_FALSE(tensor->fillConstant(1.0));
      EXPECT_FALSE(tensor->fillRandom(0.0f, 1.0f, actualGenerator));
      for (int i = 0; i < 6; ++i) {
        writeValue(tensor, i, 1.0);
      }
    } else {
      ASSERT_TRUE(tensor->fillConstant(1.0));
    }
    for (int i = 0; i < 6; ++i) {
      EXPECT_EQ(readValue(tensor, i), 1.0);
      writeValue(golden, i, 1.0);
    }
    StatusOr<TensorComparison> comparison =
        tensor->compareAgainst(golden->hostPtr(), 0, 0);
    ASSERT_TRUE(comparison.ok());
    EXPECT_TRUE(comparison->matches());
    writeValue(golden, 5, 0.0);
    comparison = tensor->compareAgainst(golden->hostPtr(), 0, 0);
    ASSERT_TRUE(comparison.ok());
    EXPECT_EQ(comparison->numElements, 6);
    EXPECT_EQ(comparison->numMismatches, 1);
    ASSERT_EQ(comparison->firstMismatches.size(), 1u);
    EXPECT_EQ(comparison->firstMismatches[0].index, 5);
    EXPECT_EQ(comparison->firstMismatches[0].expected, 1.0);
    EXPECT_EQ(comparison->firstMismatches[0].actual, 0.0);
    if (dtype != DataType::UINT8) {
      ASSERT_TRUE(tensor->fillRandom(0.0f, 1.0f, actualGenerator));
      ASSERT_TRUE(golden->fillRandom(0.0f, 1.0f, expectedGenerator));
      comparison = tensor->compareAgainst(golden->hostPtr(), 0, 0);
      ASSERT_TRUE(comparison.ok());
      EXPECT_TRUE(comparison->matches());
    }
  }
}

TEST(SimplifiedTensorRankZeroTest, AllocatesOneLogicalElement) {
  TensorDesc defaultDesc;
  EXPECT_TRUE(defaultDesc.dims.empty());
  EXPECT_EQ(defaultDesc.totalElements, 0);
  EXPECT_FALSE(defaultDesc.getSizeInBytes());

  const std::vector<int64_t> emptyShape;
  auto scalar = createTensor("scalar", emptyShape, DataType::FLOAT32);
  ASSERT_NE(scalar, nullptr);
  EXPECT_TRUE(scalar->getDims().empty());
  EXPECT_TRUE(scalar->getDesc().strides.empty());
  EXPECT_EQ(scalar->getTotalElements(), 1);
  EXPECT_EQ(scalar->getSizeInBytes(), std::optional<size_t>(sizeof(float)));
  EXPECT_EQ(scalar->getStorageIndex(llvm::ArrayRef<int64_t>{}), 0);
}

TEST(SimplifiedTensorCheckRefTest,
     RejectsOffByOneUint32DespiteFloatingPointTolerance) {
  auto reference = makeTensor("u32", {1}, DataType::UINT32);
  ASSERT_NE(reference, nullptr);

  const uint32_t maxValue = std::numeric_limits<uint32_t>::max();
  reference->hostElement<uint32_t>(0) = maxValue;
  const std::vector<uint32_t> matchingResult = {maxValue};
  StatusOr<TensorComparison> comparison = reference->compareAgainst(
      matchingResult.data(), /*rtol=*/1e-2, /*atol=*/1e-2);
  ASSERT_TRUE(comparison.ok());
  EXPECT_TRUE(comparison->matches());

  const std::vector<uint32_t> offByOneResult = {maxValue - 1};
  comparison = reference->compareAgainst(offByOneResult.data(), /*rtol=*/1e-2,
                                         /*atol=*/1e-2);
  ASSERT_TRUE(comparison.ok());
  EXPECT_EQ(comparison->numMismatches, 1);
}

TEST(SimplifiedTensorCheckRefTest,
     MatchesEqualAndRejectsUnequalNonFiniteValues) {
  auto reference = makeTensor("f32", {4}, DataType::FLOAT32);
  ASSERT_NE(reference, nullptr);

  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const std::vector<float> expected = {nan, inf, -inf, 1.0f};
  for (int64_t i = 0; i < 4; ++i) {
    reference->hostElement<float>(i) = expected[i];
  }
  StatusOr<TensorComparison> comparison =
      reference->compareAgainst(expected.data(), /*rtol=*/1e-2, /*atol=*/1e-2);
  ASSERT_TRUE(comparison.ok());
  EXPECT_TRUE(comparison->matches());
  EXPECT_EQ(comparison->maxAbsoluteError, 0.0);

  const std::vector<float> swapped = {1.0f, -inf, inf, nan};
  comparison = reference->compareAgainst(swapped.data(), /*rtol=*/1e-2,
                                         /*atol=*/1e-2);
  ASSERT_TRUE(comparison.ok());
  EXPECT_EQ(comparison->numMismatches, 4);
  EXPECT_EQ(comparison->maxAbsoluteError, inf);
  EXPECT_EQ(comparison->maxRelativeError, inf);
}

TEST(SimplifiedTensorFillConstantTest, RejectsUnrepresentableUint32Values) {
  auto tensor = makeTensor("u32", {1}, DataType::UINT32);
  ASSERT_NE(tensor, nullptr);

  EXPECT_FALSE(tensor->fillConstant(-1.0));
  EXPECT_FALSE(tensor->fillConstant(std::numeric_limits<double>::quiet_NaN()));
  EXPECT_FALSE(tensor->fillConstant(
      static_cast<double>(std::numeric_limits<uint32_t>::max()) + 1.0));
}

TEST(SimplifiedTensorFillRandomTest, SameSeedProducesIdenticalValues) {
  auto first = makeTensor("first", {4});
  auto second = makeTensor("second", {4});
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);

  std::mt19937 genA(2024);
  std::mt19937 genB(2024);
  ASSERT_TRUE(first->fillRandom(-1.0f, 1.0f, genA));
  ASSERT_TRUE(second->fillRandom(-1.0f, 1.0f, genB));

  expectFloatData(second, {hostDataFloat(first)[0], hostDataFloat(first)[1],
                           hostDataFloat(first)[2], hostDataFloat(first)[3]});
}

TEST(SimplifiedTensorFillRandomTest, DifferentSeedsProduceDifferentValues) {
  auto first = makeTensor("first", {8});
  auto second = makeTensor("second", {8});
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);

  std::mt19937 genA(2024);
  std::mt19937 genB(2025);
  ASSERT_TRUE(first->fillRandom(-1.0f, 1.0f, genA));
  ASSERT_TRUE(second->fillRandom(-1.0f, 1.0f, genB));

  bool anyDifferent = false;
  for (int64_t i = 0; i < first->getTotalElements(); ++i) {
    if (hostDataFloat(first)[i] != hostDataFloat(second)[i]) {
      anyDifferent = true;
      break;
    }
  }
  EXPECT_TRUE(anyDifferent);
}

TEST(ReferenceGraphFillInputTensorsRandomTest,
     PropagatesUnrepresentableIntegerRangeError) {
  const std::string moduleStr = R"MLIR(
    module {
      nv_tensor_ir.graph @integer_input(%arg0: tensor<4xsi8>)
          -> (tensor<4xsi8>) {
        results %arg0 : tensor<4xsi8>
      }
    }
  )MLIR";

  mlir::MLIRContext context;
  context.getOrLoadDialect<mlir::nv_tensor_ir::TensorIRDialect>();
  auto module = mlir::parseSourceString<mlir::ModuleOp>(moduleStr, &context);
  ASSERT_TRUE(module);

  ReferenceGraph graph;
  Status status = graph.buildFromMLIR(*module);
  ASSERT_TRUE(status.ok()) << status.message();
  ASSERT_EQ(graph.getInputTensors().size(), 1u);
  ASSERT_EQ(graph.getInputTensors()[0]->getDataType(), DataType::INT8);

  status = graph.fillInputTensorsRandom(/*minVal=*/128.0f,
                                        /*maxVal=*/129.0f, /*seed=*/2024);
  EXPECT_EQ(status.code(), mlir::nv_tensor_ir::StatusCode::kInvalidArgument);
  EXPECT_NE(status.message().find("INT8"), std::string::npos);
}

TEST(ReferenceGraphBuildIOTensorsTest,
     DoesNotRequireOperationReferenceImplementations) {
  const std::string moduleStr = R"MLIR(
    module {
      nv_tensor_ir.graph @unsupported_reference(
          %arg0: tensor<4xf4E2M1FN>, %arg1: tensor<4xf4E2M1FN>,
          %arg2: tensor<4xf4E2M1FN>)
          -> (tensor<4xf4E2M1FN>, tensor<4xf4E2M1FN>) {
        %0 = "test.unsupported"(%arg0, %arg1)
            : (tensor<4xf4E2M1FN>, tensor<4xf4E2M1FN>)
              -> tensor<4xf4E2M1FN>
        %1 = "test.unsupported"(%0, %arg2)
            : (tensor<4xf4E2M1FN>, tensor<4xf4E2M1FN>)
              -> tensor<4xf4E2M1FN>
        results %0, %1 : tensor<4xf4E2M1FN>, tensor<4xf4E2M1FN>
      }
    }
  )MLIR";

  mlir::MLIRContext context;
  context.allowUnregisteredDialects();
  context.getOrLoadDialect<mlir::nv_tensor_ir::TensorIRDialect>();
  auto module = mlir::parseSourceString<mlir::ModuleOp>(moduleStr, &context);
  ASSERT_TRUE(module);

  ReferenceGraph graph;
  Status status = graph.buildIOTensorsFromMLIR(*module);
  ASSERT_TRUE(status.ok()) << status.message();
  EXPECT_EQ(graph.getInputTensors().size(), 3u);
  EXPECT_EQ(graph.getOutputTensors().size(), 2u);
  for (const auto &tensor : graph.getInputTensors()) {
    EXPECT_EQ(tensor->getDataType(), DataType::F4E2M1FN);
    EXPECT_EQ(tensor->getSizeInBytes(), std::optional<size_t>(2u));
  }
  for (const auto &tensor : graph.getOutputTensors()) {
    EXPECT_EQ(tensor->getDataType(), DataType::F4E2M1FN);
    EXPECT_EQ(tensor->getSizeInBytes(), std::optional<size_t>(2u));
  }

  status = graph.buildFromMLIR(*module);
  EXPECT_EQ(status.code(), mlir::nv_tensor_ir::StatusCode::kNotSupported);
}

TEST(SimplifiedTensorFillRandomTest, ClampsUint32RangeToRepresentableValues) {
  auto tensor = makeTensor("u32", {64}, DataType::UINT32);
  ASSERT_NE(tensor, nullptr);

  std::mt19937 gen(2024);
  ASSERT_TRUE(tensor->fillRandom(-5.0f, 3.0f, gen));
  for (int64_t idx = 0; idx < tensor->getTotalElements(); ++idx) {
    EXPECT_LE(tensor->hostElement<uint32_t>(idx), 3u);
  }

  EXPECT_TRUE(tensor->fillRandom(0.0f, 1e12f, gen));
  EXPECT_FALSE(tensor->fillRandom(-5.0f, -1.0f, gen));
}

TEST(SimplifiedTensorFillRandomTest, Builds64BitBoundsWithoutOverflow) {
  std::mt19937 gen(7);
  auto i64 = makeTensor("i64", {64}, DataType::INT64);
  ASSERT_NE(i64, nullptr);
  // A range beyond 32 bits is kept for 64-bit integers.
  ASSERT_TRUE(i64->fillRandom(3e9f, 4e9f, gen));
  for (int64_t idx = 0; idx < i64->getTotalElements(); ++idx) {
    EXPECT_GE(i64->hostElement<int64_t>(idx), int64_t{3000000000});
    EXPECT_LE(i64->hostElement<int64_t>(idx), int64_t{4000000000});
  }

  // Ranges beyond the type clamp to its limits, whose doubles are rounded.
  auto u64 = makeTensor("u64", {64}, DataType::UINT64);
  ASSERT_NE(u64, nullptr);
  EXPECT_TRUE(u64->fillRandom(0.0f, 1e20f, gen));
  EXPECT_TRUE(i64->fillRandom(-1e20f, 1e20f, gen));

  // A range entirely outside the type is rejected.
  auto i32 = makeTensor("i32", {8}, DataType::INT32);
  ASSERT_NE(i32, nullptr);
  EXPECT_FALSE(i32->fillRandom(3e9f, 4e9f, gen));

  // Non-finite and inverted bounds are rejected for both float and int tensors.
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  auto f32 = makeTensor("f32", {8}, DataType::FLOAT32);
  ASSERT_NE(f32, nullptr);
  for (const auto &tensor : {i64, f32}) {
    EXPECT_FALSE(tensor->fillRandom(nan, 1.0f, gen));
    EXPECT_FALSE(tensor->fillRandom(0.0f, nan, gen));
    EXPECT_FALSE(tensor->fillRandom(-inf, 1.0f, gen));
    EXPECT_FALSE(tensor->fillRandom(0.0f, inf, gen));
    EXPECT_FALSE(tensor->fillRandom(2.0f, 1.0f, gen));
  }
}

TEST(SimplifiedTensorCheckRefTest, ReportsExact64BitIntegerMismatchError) {
  auto expected = makeTensor("i64", {2}, DataType::INT64);
  ASSERT_NE(expected, nullptr);
  expected->hostElement<int64_t>(0) = int64_t{9007199254740992};
  expected->hostElement<int64_t>(1) = int64_t{9007199254740993};

  const int64_t actual[] = {int64_t{9007199254740992},
                            int64_t{9007199254740992}};
  StatusOr<TensorComparison> comparison =
      expected->compareAgainst(actual, /*rtol=*/1e-2, /*atol=*/1e-2);
  ASSERT_TRUE(comparison.ok()) << comparison.status().message();
  EXPECT_EQ(comparison->numMismatches, 1);
  EXPECT_EQ(comparison->maxAbsoluteError, 1.0);
  EXPECT_GT(comparison->maxRelativeError, 0.0);
}

TEST(SimplifiedTensorJSONTest, PreservesFullWidth64BitIntegers) {
  auto u64 = makeTensor("u64", {2}, DataType::UINT64);
  ASSERT_NE(u64, nullptr);
  u64->hostElement<uint64_t>(0) = uint64_t{1} << 63;
  u64->hostElement<uint64_t>(1) = std::numeric_limits<uint64_t>::max();
  llvm::json::Array u64Json = u64->getDataAsJSON(u64->hostPtr());
  ASSERT_EQ(u64Json.size(), 2u);
  EXPECT_EQ(u64Json[0].getAsUINT64(),
            std::optional<uint64_t>(uint64_t{1} << 63));
  EXPECT_EQ(u64Json[1].getAsUINT64(),
            std::optional<uint64_t>(std::numeric_limits<uint64_t>::max()));

  auto i64 = makeTensor("i64", {2}, DataType::INT64);
  ASSERT_NE(i64, nullptr);
  i64->hostElement<int64_t>(0) = std::numeric_limits<int64_t>::min();
  i64->hostElement<int64_t>(1) = int64_t{9007199254740993};
  llvm::json::Array i64Json = i64->getDataAsJSON(i64->hostPtr());
  ASSERT_EQ(i64Json.size(), 2u);
  EXPECT_EQ(i64Json[0].getAsInteger(),
            std::optional<int64_t>(std::numeric_limits<int64_t>::min()));
  EXPECT_EQ(i64Json[1].getAsInteger(),
            std::optional<int64_t>(int64_t{9007199254740993}));
}

TEST(SimplifiedTensorFillRandomTest, SupportsFullF4RepresentableRange) {
  auto tensor = makeTensor("f4", {4}, DataType::F4E2M1FN);
  ASSERT_NE(tensor, nullptr);

  std::mt19937 gen(2024);
  ASSERT_TRUE(tensor->fillRandom(2.0f, 2.0f, gen));
  auto *bytes = static_cast<uint8_t *>(tensor->hostPtr());
  ASSERT_NE(bytes, nullptr);
  EXPECT_EQ(bytes[0], 0x44);
  EXPECT_EQ(bytes[1], 0x44);

  ASSERT_TRUE(tensor->fillRandom(-3.0f, -3.0f, gen));
  EXPECT_EQ(bytes[0], 0xdd);
  EXPECT_EQ(bytes[1], 0xdd);

  EXPECT_FALSE(tensor->fillRandom(2.1f, 2.9f, gen));
}

TEST(IotaNodeTest, FillsOutputWithSelectedDimensionIndex) {
  auto dimZero = makeTensor("dimZero", {2, 3});
  auto dimOne = makeTensor("dimOne", {2, 3});
  auto stridedDimOne = makeTensor("stridedDimOne", {2, 3}, {1, 2});
  ASSERT_NE(dimZero, nullptr);
  ASSERT_NE(dimOne, nullptr);
  ASSERT_NE(stridedDimOne, nullptr);

  Status status = IotaNode(dimZero, /*iotaDimension=*/0).execute();
  ASSERT_TRUE(status.ok()) << status.message();
  expectFloatData(dimZero, {0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f});

  status = IotaNode(dimOne, /*iotaDimension=*/1).execute();
  ASSERT_TRUE(status.ok()) << status.message();
  expectFloatData(dimOne, {0.0f, 1.0f, 2.0f, 0.0f, 1.0f, 2.0f});

  status = IotaNode(stridedDimOne, /*iotaDimension=*/1).execute();
  ASSERT_TRUE(status.ok()) << status.message();
  expectFloatData(stridedDimOne, {0.0f, 0.0f, 1.0f, 1.0f, 2.0f, 2.0f});
}

TEST(IotaNodeValidationTest, RejectsInvalidDimensionAndBoolOutput) {
  auto output = makeTensor("output", {2, 3});
  auto boolOutput = makeTensor("boolOutput", {2, 3}, DataType::BOOL);
  ASSERT_NE(output, nullptr);
  ASSERT_NE(boolOutput, nullptr);

  EXPECT_FALSE(IotaNode(output, /*iotaDimension=*/2).validate().ok());
  Status status = IotaNode(boolOutput, /*iotaDimension=*/1).validate();
  EXPECT_FALSE(status.ok());
  EXPECT_NE(status.message().find("BOOL"), std::string::npos);
}

TEST(IotaNodeTest, BuildsAndExecutesFromMLIRGraph) {
  const std::string moduleStr = R"MLIR(
    module {
      nv_tensor_ir.graph @iota_graph()
          -> (tensor<2x3xf32>) {
        %out = nv_tensor_ir.iota dimension = 1
            : tensor<2x3xf32>
        results %out : tensor<2x3xf32>
      }
    }
  )MLIR";

  mlir::MLIRContext context;
  context.getOrLoadDialect<mlir::nv_tensor_ir::TensorIRDialect>();
  auto module = mlir::parseSourceString<mlir::ModuleOp>(moduleStr, &context);
  ASSERT_TRUE(module);

  ReferenceGraph graph;
  Status status = graph.buildFromMLIR(*module);
  ASSERT_TRUE(status.ok()) << status.message();
  ASSERT_EQ(graph.getInputTensors().size(), 0u);
  ASSERT_EQ(graph.getOutputTensors().size(), 1u);

  status = graph.execute();
  ASSERT_TRUE(status.ok()) << status.message();
  expectFloatData(graph.getOutputTensors()[0],
                  {0.0f, 1.0f, 2.0f, 0.0f, 1.0f, 2.0f});
}

TEST(ReferenceGraphTest, RejectsUnderspecifiedDynamicStrides) {
  const char *source = R"MLIR(
    nv_tensor_ir.graph @dynamic_strides(
        %input: tensor<2x3xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, ?]>}
    ) -> (tensor<2x3xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, ?]>}) {
      results %input : tensor<2x3xf32>
    }
  )MLIR";
  mlir::MLIRContext context;
  context.getOrLoadDialect<mlir::nv_tensor_ir::TensorIRDialect>();
  auto module = mlir::parseSourceString<mlir::ModuleOp>(source, &context);
  ASSERT_TRUE(module);

  ReferenceGraph graph;
  graph.setDynamicStrides({7});
  Status status = graph.buildFromMLIR(*module);
  EXPECT_FALSE(status.ok());
  EXPECT_NE(status.message().find("Dynamic stride at position 1"),
            std::string::npos);

  graph.setDynamicStrides({7, 1});
  status = graph.buildFromMLIR(*module);
  ASSERT_TRUE(status.ok()) << status.message();
  EXPECT_EQ(graph.getInputTensors().front()->getDesc().strides,
            (std::vector<int64_t>{7, 1}));

  graph.setDynamicStrides({});
  status = graph.buildFromMLIR(*module);
  ASSERT_TRUE(status.ok()) << status.message();
  EXPECT_EQ(graph.getInputTensors().front()->getDesc().strides,
            (std::vector<int64_t>{3, 1}));
}

TEST(ReferenceGraphTest, PreservesOperandsAttributesAndStridesAcrossRebuilds) {
  const char *source = R"MLIR(
    nv_tensor_ir.graph @chain(
        %input: tensor<?x2xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, 1]>}
    ) -> (tensor<4x1xsi32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [2, 1]>}) {
      %t = transpose %input permutation = [1, 0]
          : tensor<?x2xf32> -> tensor<2x?xf32>
      %s = slice %t starts = [0, 0] limits = [2, 1] strides = [1, 1]
          : tensor<2x?xf32> -> tensor<2x1xf32>
      %b = broadcast %s : tensor<2x1xf32> -> tensor<2x2xf32>
      %c = concatenate %b, %b dimension = 1
          : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x4xf32>
      %r = reshape %c : tensor<2x4xf32> -> tensor<4x2xf32>
      %m = matmul(%r, %input)
          : (tensor<4x2xf32>, tensor<?x2xf32>) -> tensor<4x2xf32>
      %sum = reduce(%m)<dimensions = [1], reduction_mode = <add>>
          : tensor<4x2xf32> -> tensor<4x1xf32>
      %two = constant 2.0 : f32
      %twos = splat %two : tensor<4x1xf32>
      %half = div %sum, %twos : tensor<4x1xf32>
      %neg = neg %half : tensor<4x1xf32>
      %cmp = cmp %half ogt %twos : tensor<4x1xf32>
      %selected = binary_select %cmp, %neg, %half : tensor<4x1xf32>
      %out = convert %selected : tensor<4x1xf32> -> tensor<4x1xsi32>
      results %out : tensor<4x1xsi32>
    }
  )MLIR";
  mlir::MLIRContext context;
  context.getOrLoadDialect<mlir::nv_tensor_ir::TensorIRDialect>();
  auto module = mlir::parseSourceString<mlir::ModuleOp>(source, &context);
  ASSERT_TRUE(module);
  ReferenceGraph graph;
  EXPECT_FALSE(
      graph.buildFromMLIR(*module).ok()); // Missing dynamic dimensions.
  graph.setDynamicDims({2});
  graph.setDynamicStrides({3});
  std::shared_ptr<SimplifiedTensor> previousOutput;
  for (int run = 0; run < 2; ++run) {
    Status status = graph.buildFromMLIR(*module);
    ASSERT_TRUE(status.ok()) << status.message();
    ASSERT_EQ(graph.getInputTensors().size(), 1u);
    ASSERT_EQ(graph.getOutputTensors().size(), 1u);
    auto input = graph.getInputTensors().front();
    auto output = graph.getOutputTensors().front();
    EXPECT_NE(output, previousOutput);
    EXPECT_EQ(input->getDesc().strides, (std::vector<int64_t>{3, 1}));
    EXPECT_EQ(output->getDesc().strides, (std::vector<int64_t>{2, 1}));
    for (int i = 0; i < 4; ++i) {
      input->hostElement<float>(i) = i + 1 + run;
    }
    status = graph.execute();
    ASSERT_TRUE(status.ok()) << status.message();
    for (int i = 0; i < 4; ++i) {
      EXPECT_EQ(output->hostElement<int32_t>(i),
                -(i / 2 + 1 + run) * (5 + 2 * run));
    }
    previousOutput = output;
  }
}

struct Fp8PlumbingCase {
  DataType dtype;
  size_t expectedSize;
  std::string enumName;
  std::string mlirTypeName;
};

class Fp8PlumbingTest : public ::testing::TestWithParam<Fp8PlumbingCase> {};

TEST_P(Fp8PlumbingTest, SupportsTensorRuntimeConvertAndParser) {
  const Fp8PlumbingCase &testCase = GetParam();
  EXPECT_TRUE(isFloatDataType(testCase.dtype));
  EXPECT_FALSE(isIntegerDataType(testCase.dtype));
  EXPECT_EQ(getDataTypeSize(testCase.dtype), testCase.expectedSize);
  EXPECT_STREQ(getEnumName(testCase.dtype), testCase.enumName.c_str());

  auto tensor = makeTensor("f8", {4}, testCase.dtype);
  ASSERT_NE(tensor, nullptr);
  ASSERT_TRUE(tensor->fillConstant(1.25));
  for (int64_t idx = 0; idx < tensor->getTotalElements(); ++idx) {
    EXPECT_EQ(roundToDataType(1.25, testCase.dtype), readValue(tensor, idx));
  }

  auto input = makeTensor("input", {4}, DataType::FLOAT32);
  auto converted = makeTensor("converted", {4}, testCase.dtype);
  auto roundTrip = makeTensor("roundTrip", {4}, DataType::FLOAT32);
  ASSERT_NE(input, nullptr);
  ASSERT_NE(converted, nullptr);
  ASSERT_NE(roundTrip, nullptr);

  const double inputValues[] = {0.5, -1.25, 2.0, 64.0};
  for (int64_t idx = 0; idx < input->getTotalElements(); ++idx) {
    writeValue(input, idx, inputValues[idx]);
  }

  Status status = ConvertNode(input, converted).execute();
  ASSERT_TRUE(status.ok()) << status.message();
  status = ConvertNode(converted, roundTrip).execute();
  ASSERT_TRUE(status.ok()) << status.message();

  for (int64_t idx = 0; idx < roundTrip->getTotalElements(); ++idx) {
    EXPECT_EQ(roundToDataType(inputValues[idx], testCase.dtype),
              readValue(roundTrip, idx));
  }

  const std::string moduleStr = R"MLIR(
    nv_tensor_ir.graph @f8_graph(
        %arg0: tensor<4x)MLIR" + testCase.mlirTypeName +
                                R"MLIR(>
      ) -> (tensor<4x)MLIR" + testCase.mlirTypeName +
                                R"MLIR(>) {
      results %arg0 : tensor<4x)MLIR" +
                                testCase.mlirTypeName + R"MLIR(>
    }
  )MLIR";

  mlir::MLIRContext context;
  context.getOrLoadDialect<mlir::nv_tensor_ir::TensorIRDialect>();
  auto module = mlir::parseSourceString<mlir::ModuleOp>(moduleStr, &context);
  ASSERT_TRUE(module);

  ReferenceGraph graph;
  status = graph.buildFromMLIR(*module);
  ASSERT_TRUE(status.ok()) << status.message();
  ASSERT_EQ(graph.getInputTensors().size(), 1u);
  ASSERT_EQ(graph.getOutputTensors().size(), 1u);
  EXPECT_EQ(graph.getInputTensors()[0]->getDataType(), testCase.dtype);
  EXPECT_EQ(graph.getOutputTensors()[0]->getDataType(), testCase.dtype);
}

INSTANTIATE_TEST_SUITE_P(
    SupportedFp8Types, Fp8PlumbingTest,
    ::testing::Values(Fp8PlumbingCase{DataType::F8E4M3FN, sizeof(__nv_fp8_e4m3),
                                      "F8E4M3FN", "f8E4M3FN"},
                      Fp8PlumbingCase{DataType::F8E5M2, sizeof(__nv_fp8_e5m2),
                                      "F8E5M2", "f8E5M2"}),
    [](const ::testing::TestParamInfo<Fp8PlumbingCase> &info) {
      return info.param.enumName;
    });

TEST(Uint32PlumbingTest, SupportsTensorRuntime) {
  EXPECT_TRUE(isIntegerDataType(DataType::UINT32));
  EXPECT_FALSE(isFloatDataType(DataType::UINT32));
  EXPECT_EQ(getDataTypeSize(DataType::UINT32), sizeof(uint32_t));
  EXPECT_STREQ(getEnumName(DataType::UINT32), "UINT32");

  auto tensor = makeTensor("u32", {4}, DataType::UINT32);
  ASSERT_NE(tensor, nullptr);
  ASSERT_TRUE(tensor->fillConstant(4294967295.0));
  for (int64_t idx = 0; idx < tensor->getTotalElements(); ++idx) {
    EXPECT_EQ(tensor->hostElement<uint32_t>(idx),
              std::numeric_limits<uint32_t>::max());
  }
}

TEST(Int64PlumbingTest, SupportsTensorRuntime) {
  for (auto [dtype, name, isUnsigned] :
       {std::tuple{DataType::INT64, "INT64", false},
        std::tuple{DataType::UINT64, "UINT64", true}}) {
    EXPECT_TRUE(isIntegerDataType(dtype));
    EXPECT_FALSE(isFloatDataType(dtype));
    EXPECT_EQ(isUnsignedIntegerDataType(dtype), isUnsigned);
    EXPECT_EQ(getDataTypeSize(dtype), sizeof(int64_t));
    EXPECT_STREQ(getEnumName(dtype), name);
  }

  // Random values stay in the requested range, which for unsigned types is
  // clipped at zero.
  std::mt19937 gen(0);
  auto signedTensor = makeTensor("i64", {64}, DataType::INT64);
  ASSERT_NE(signedTensor, nullptr);
  ASSERT_TRUE(signedTensor->fillRandom(-3.0f, 3.0f, gen));
  for (int64_t idx = 0; idx < signedTensor->getTotalElements(); ++idx) {
    EXPECT_GE(signedTensor->hostElement<int64_t>(idx), -3);
    EXPECT_LE(signedTensor->hostElement<int64_t>(idx), 3);
  }
  auto unsignedTensor = makeTensor("u64", {64}, DataType::UINT64);
  ASSERT_NE(unsignedTensor, nullptr);
  ASSERT_TRUE(unsignedTensor->fillRandom(-3.0f, 3.0f, gen));
  for (int64_t idx = 0; idx < unsignedTensor->getTotalElements(); ++idx) {
    EXPECT_LE(unsignedTensor->hostElement<uint64_t>(idx), 3u);
  }
}

TEST(ConvertNodeRoundingTest, ConvertsFloatingPointValuesToInt32TowardZero) {
  const std::vector<double> inputValues = {0.667969, -0.667969, 1.6,
                                           -1.6,     -2.125,    123.75};

  for (DataType inputType : {DataType::FLOAT32, DataType::FLOAT16,
                             DataType::BFLOAT16, DataType::DOUBLE}) {
    auto input = makeTensor("input", {static_cast<int64_t>(inputValues.size())},
                            inputType);
    auto output = makeTensor(
        "output", {static_cast<int64_t>(inputValues.size())}, DataType::INT32);
    ASSERT_NE(input, nullptr);
    ASSERT_NE(output, nullptr);

    for (int64_t idx = 0; idx < input->getTotalElements(); ++idx) {
      writeValue(input, idx, inputValues[idx]);
    }

    Status status = ConvertNode(input, output).execute();
    ASSERT_TRUE(status.ok()) << status.message();

    int32_t *outputData = hostDataI32(output);
    for (int64_t idx = 0; idx < output->getTotalElements(); ++idx) {
      const double storedInput =
          roundToDataType(inputValues[idx], input->getDataType());
      EXPECT_EQ(static_cast<int32_t>(std::trunc(storedInput)), outputData[idx]);
    }
  }
}

/// A double or a wide integer above a narrow-float midpoint rounds to the
/// value `float` would round to that midpoint, so these conversions must round
/// once from the source type.
TEST(ConvertNodeRoundingTest, ConvertsWideSourcesToNarrowFloatsInOneRounding) {
  struct NarrowingCase {
    DataType inputType;
    DataType outputType;
    double input;
    double expected;
  };
  const NarrowingCase cases[] = {
      {DataType::DOUBLE, DataType::FLOAT16, 1.0 + 0x1p-11 + 0x1p-30,
       1.0 + 0x1p-10},
      {DataType::DOUBLE, DataType::BFLOAT16, 1.0 + 0x1p-8 + 0x1p-30,
       1.0 + 0x1p-7},
      {DataType::DOUBLE, DataType::F8E4M3FN, 1.0625 + 0x1p-30, 1.125},
      {DataType::DOUBLE, DataType::F8E5M2, 1.125 + 0x1p-30, 1.25},
      {DataType::UINT64, DataType::BFLOAT16, 0x1p32 + 0x1p24 + 1.0,
       0x1p32 + 0x1p25},
      {DataType::INT64, DataType::BFLOAT16, -(0x1p32 + 0x1p24 + 1.0),
       -(0x1p32 + 0x1p25)},
  };
  for (const NarrowingCase &testCase : cases) {
    SCOPED_TRACE(std::string(getEnumName(testCase.inputType)) + " -> " +
                 getEnumName(testCase.outputType));
    auto input = makeTensor("input", {1}, testCase.inputType);
    auto output = makeTensor("output", {1}, testCase.outputType);
    ASSERT_NE(input, nullptr);
    ASSERT_NE(output, nullptr);
    writeValue(input, 0, testCase.input);

    Status status = ConvertNode(input, output).execute();
    ASSERT_TRUE(status.ok()) << status.message();
    EXPECT_EQ(testCase.expected, readValue(output, 0));
  }
}

/// Generic ConvertNodeTest feeds non-zero floats that all collapse to `true` for
/// BOOL inputs, so bool→* coverage lives only here (both polarities).
TEST_P(BoolConvertNodeTest, ConvertsFalseToZeroAndTrueToOne) {
  const DataType outputType = GetParam();
  auto input = makeTensor("input", {4}, DataType::BOOL);
  auto output = makeTensor("output", {4}, outputType);
  ASSERT_NE(input, nullptr);
  ASSERT_NE(output, nullptr);

  const bool inputValues[] = {false, true, true, false};
  bool *inputData = hostDataBool(input);
  for (int64_t idx = 0; idx < input->getTotalElements(); ++idx) {
    inputData[idx] = inputValues[idx];
  }

  Status status = ConvertNode(input, output).execute();
  ASSERT_TRUE(status.ok()) << status.message();

  for (int64_t idx = 0; idx < output->getTotalElements(); ++idx) {
    EXPECT_EQ(inputValues[idx] ? 1.0 : 0.0, readValue(output, idx))
        << "at index " << idx;
  }
}

INSTANTIATE_TEST_SUITE_P(
    SupportedOutputTypes, BoolConvertNodeTest,
    ::testing::Values(DataType::BOOL, DataType::FLOAT32, DataType::FLOAT16,
                      DataType::BFLOAT16, DataType::F8E4M3FN, DataType::F8E5M2,
                      DataType::DOUBLE, DataType::INT8, DataType::UINT8,
                      DataType::INT16, DataType::UINT16, DataType::INT32,
                      DataType::UINT32, DataType::INT64, DataType::UINT64),
    [](const ::testing::TestParamInfo<DataType> &info) {
      return std::string(getEnumName(info.param));
    });

TEST(ConvertNodeIntegerTest, ConvertsExact64BitAndUnsignedIntegers) {
  auto i64 = makeTensor("i64", {2}, DataType::INT64);
  auto u64 = makeTensor("u64", {2}, DataType::UINT64);
  auto i16 = makeTensor("i16", {2}, DataType::INT16);
  auto u16 = makeTensor("u16", {2}, DataType::UINT16);
  auto f32 = makeTensor("f32", {2}, DataType::FLOAT32);
  ASSERT_NE(i64, nullptr);
  ASSERT_NE(u64, nullptr);
  ASSERT_NE(i16, nullptr);
  ASSERT_NE(u16, nullptr);
  ASSERT_NE(f32, nullptr);

  i16->hostElement<int16_t>(0) = -300;
  i16->hostElement<int16_t>(1) = 1024;
  ASSERT_TRUE(ConvertNode(i16, i64).execute().ok());
  EXPECT_EQ(i64->hostElement<int64_t>(0), -300);
  EXPECT_EQ(i64->hostElement<int64_t>(1), 1024);

  u16->hostElement<uint16_t>(0) = 65535;
  u16->hostElement<uint16_t>(1) = 42;
  ASSERT_TRUE(ConvertNode(u16, u64).execute().ok());
  EXPECT_EQ(u64->hostElement<uint64_t>(0), 65535u);
  EXPECT_EQ(u64->hostElement<uint64_t>(1), 42u);

  // Integer-to-integer conversion preserves exact 64-bit values beyond 2^53.
  u64->hostElement<uint64_t>(0) = uint64_t{9007199254740993};
  u64->hostElement<uint64_t>(1) = std::numeric_limits<uint64_t>::max();
  ASSERT_TRUE(ConvertNode(u64, i64).execute().ok());
  EXPECT_EQ(i64->hostElement<int64_t>(0), int64_t{9007199254740993});
  EXPECT_EQ(i64->hostElement<int64_t>(1), -1);

  // Out-of-range float-to-integer conversions fail cleanly instead of UB,
  // including when a narrow float rounds 123.75 up to 128.0 for INT8.
  auto i8 = makeTensor("i8", {2}, DataType::INT8);
  auto fp8 = makeTensor("fp8", {2}, DataType::F8E5M2);
  ASSERT_NE(i8, nullptr);
  ASSERT_NE(fp8, nullptr);
  writeValue(fp8, 0, 64.0);
  writeValue(fp8, 1, -64.0);
  ASSERT_TRUE(ConvertNode(fp8, i8).execute().ok());
  EXPECT_EQ(i8->hostElement<int8_t>(0), 64);
  EXPECT_EQ(i8->hostElement<int8_t>(1), -64);
  writeValue(fp8, 0, 123.75);
  EXPECT_FALSE(ConvertNode(fp8, i8).execute().ok());

  f32->hostElement<float>(0) = -2.0f;
  f32->hostElement<float>(1) = 1.0f;
  EXPECT_FALSE(ConvertNode(f32, u16).execute().ok());
  f32->hostElement<float>(0) = 1e25f;
  EXPECT_FALSE(ConvertNode(f32, i64).execute().ok());
}

TEST_P(ConvertNodeTest, ConvertsSupportedTypes) {
  const ConvertCase &testCase = GetParam();
  auto input = makeTensor("input", {4}, testCase.inputType);
  auto output = makeTensor("output", {4}, testCase.outputType);
  ASSERT_NE(input, nullptr);
  ASSERT_NE(output, nullptr);

  const double inputValues[] = {0.667969, 1.001, -2.125, 123.75};
  for (int64_t idx = 0; idx < input->getTotalElements(); ++idx) {
    writeValue(input, idx, inputValues[idx]);
  }

  Status status = ConvertNode(input, output).execute();
  ASSERT_TRUE(status.ok()) << status.message();

  for (int64_t idx = 0; idx < input->getTotalElements(); ++idx) {
    const double expected =
        roundToDataType(roundToDataType(inputValues[idx], testCase.inputType),
                        testCase.outputType);
    EXPECT_EQ(expected, readValue(output, idx));
  }
}

INSTANTIATE_TEST_SUITE_P(SupportedTypeCombinations, ConvertNodeTest,
                         ::testing::ValuesIn(makeSupportedConvertCases()),
                         getConvertCaseName);

TEST(ConvertNodeValidationTest, RejectsShapeMismatch) {
  auto input = makeTensor("input", {2}, DataType::FLOAT32);
  auto output = makeTensor("output", {3}, DataType::BFLOAT16);
  ASSERT_NE(input, nullptr);
  ASSERT_NE(output, nullptr);

  EXPECT_FALSE(ConvertNode(input, output).validate().ok());
}

TEST(BitcastNodeTest, ReinterpretsTheBitsOfEachElement) {
  auto input = makeTensor("input", {3}, DataType::FLOAT32);
  auto bits = makeTensor("bits", {3}, DataType::UINT32);
  auto output = makeTensor("output", {3}, DataType::FLOAT32);
  ASSERT_NE(input, nullptr);
  ASSERT_NE(bits, nullptr);
  ASSERT_NE(output, nullptr);

  // A NaN with a payload keeps its bits.
  const uint32_t inputBits[] = {0x3f800000u, 0xc0490fdbu, 0x7fc12345u};
  for (int64_t idx = 0; idx < 3; ++idx) {
    std::memcpy(&input->hostElement<float>(idx), &inputBits[idx],
                sizeof(float));
  }

  Status status = BitcastNode(input, bits).execute();
  ASSERT_TRUE(status.ok()) << status.message();
  status = BitcastNode(bits, output).execute();
  ASSERT_TRUE(status.ok()) << status.message();

  for (int64_t idx = 0; idx < 3; ++idx) {
    EXPECT_EQ(inputBits[idx], bits->hostElement<uint32_t>(idx));
    uint32_t outputBits;
    std::memcpy(&outputBits, &output->hostElement<float>(idx),
                sizeof(uint32_t));
    EXPECT_EQ(inputBits[idx], outputBits);
  }
}

TEST(BitcastNodeValidationTest, RejectsDifferentElementSizes) {
  auto input = makeTensor("input", {2}, DataType::FLOAT32);
  auto output = makeTensor("output", {2}, DataType::BFLOAT16);
  ASSERT_NE(input, nullptr);
  ASSERT_NE(output, nullptr);

  EXPECT_FALSE(BitcastNode(input, output).validate().ok());
}

TEST(BitcastNodeTest, CopiesBooleans) {
  auto input = makeTensor("input", {2}, DataType::BOOL);
  auto output = makeTensor("output", {2}, DataType::BOOL);
  ASSERT_NE(input, nullptr);
  ASSERT_NE(output, nullptr);
  input->hostElement<bool>(0) = true;
  input->hostElement<bool>(1) = false;

  Status status = BitcastNode(input, output).execute();
  ASSERT_TRUE(status.ok()) << status.message();
  EXPECT_TRUE(output->hostElement<bool>(0));
  EXPECT_FALSE(output->hostElement<bool>(1));

  // A boolean and an 8-bit integer have the same storage size, but not the
  // same bit width.
  auto bytes = makeTensor("bytes", {2}, DataType::UINT8);
  ASSERT_NE(bytes, nullptr);
  EXPECT_FALSE(BitcastNode(input, bytes).validate().ok());
}

TEST(BitcastNodeValidationTest, RejectsTypesTheReferenceCannotExecute) {
  // The reference does not interpret packed 4-bit floats.
  auto input = makeTensor("input", {2}, DataType::F4E2M1FN);
  auto output = makeTensor("output", {2}, DataType::F4E2M1FN);
  ASSERT_NE(input, nullptr);
  ASSERT_NE(output, nullptr);

  EXPECT_FALSE(BitcastNode(input, output).validate().ok());
}

TEST_P(ConstantSplatNodeTest, FillsTensorFromScalarConstant) {
  const ConstantSplatCase &testCase = GetParam();
  auto scalar = makeTensor("scalar", {1}, testCase.dtype);
  auto output = makeTensor("output", {2, 3}, testCase.dtype);
  ASSERT_NE(scalar, nullptr);
  ASSERT_NE(output, nullptr);

  Status status = ConstantNode(scalar, testCase.value).execute();
  ASSERT_TRUE(status.ok()) << status.message();

  status = SplatNode(scalar, output).execute();
  ASSERT_TRUE(status.ok()) << status.message();

  const double expected = roundToDataType(testCase.value, testCase.dtype);
  const int64_t totalElements = output->getTotalElements();
  for (int64_t idx = 0; idx < totalElements; ++idx) {
    EXPECT_EQ(expected, readValue(output, idx));
  }
}

INSTANTIATE_TEST_SUITE_P(
    SupportedTypes, ConstantSplatNodeTest,
    ::testing::Values(ConstantSplatCase{DataType::FLOAT32, 2.5},
                      ConstantSplatCase{DataType::FLOAT16, 2.5},
                      ConstantSplatCase{DataType::BFLOAT16, 2.5},
                      ConstantSplatCase{DataType::F8E4M3FN, 2.5},
                      ConstantSplatCase{DataType::F8E5M2, 2.5},
                      ConstantSplatCase{DataType::DOUBLE, 2.5},
                      ConstantSplatCase{DataType::INT32, -3.75},
                      ConstantSplatCase{DataType::UINT32, 4294967295.0}),
    [](const ::testing::TestParamInfo<ConstantSplatCase> &info) {
      return std::string(getEnumName(info.param.dtype));
    });

TEST_P(UnaryPointwiseNodeTest, HandlesOperations) {
  const UnaryPointwiseCase &testCase = GetParam();
  auto input = makeTensor("input", {4}, testCase.dtype);
  auto output = makeTensor("output", {4}, testCase.dtype);
  ASSERT_NE(input, nullptr);
  ASSERT_NE(output, nullptr);

  const std::vector<double> inputValues =
      getUnaryPointwiseInputValues(testCase);
  for (int64_t idx = 0; idx < input->getTotalElements(); ++idx) {
    writeValue(input, idx, inputValues[idx]);
  }

  UnaryPointwiseNode node(input, output, testCase.mode);
  Status status = node.execute();
  ASSERT_TRUE(status.ok()) << status.message();

  for (int64_t idx = 0; idx < output->getTotalElements(); ++idx) {
    const double storedInput =
        roundToDataType(inputValues[idx], testCase.dtype);
    const double expected = roundToDataType(
        applyUnaryPointwise(testCase.mode, storedInput, testCase.dtype),
        testCase.dtype);
    EXPECT_EQ(expected, readValue(output, idx));
  }
}

INSTANTIATE_TEST_SUITE_P(
    SupportedOperations, UnaryPointwiseNodeTest,
    ::testing::ValuesIn(makeSupportedUnaryPointwiseCases()),
    getUnaryPointwiseCaseName);

TEST_P(ParametricUnaryPointwiseNodeTest, HandlesBetaOperations) {
  const ParametricUnaryPointwiseCase &testCase = GetParam();
  auto input = makeTensor("input", {4}, testCase.dtype);
  auto output = makeTensor("output", {4}, testCase.dtype);
  ASSERT_NE(input, nullptr);
  ASSERT_NE(output, nullptr);

  const std::vector<double> inputValues = {-2.0, -0.25, 0.25, 2.0};
  for (int64_t idx = 0; idx < input->getTotalElements(); ++idx) {
    writeValue(input, idx, inputValues[idx]);
  }

  ParametricUnaryPointwiseNode node(input, output, testCase.mode,
                                    testCase.beta);
  Status status = node.execute();
  ASSERT_TRUE(status.ok()) << status.message();

  for (int64_t idx = 0; idx < output->getTotalElements(); ++idx) {
    const double storedInput =
        roundToDataType(inputValues[idx], testCase.dtype);
    const double expected = roundToDataType(
        applyParametricUnaryPointwise(testCase.mode, storedInput, testCase.beta,
                                      testCase.dtype),
        testCase.dtype);
    EXPECT_EQ(expected, readValue(output, idx));
  }
}

TEST(ParametricUnaryPointwiseNodeValidationTest, RejectsNonFiniteBeta) {
  auto input = makeTensor("input", {4});
  auto output = makeTensor("output", {4});
  ASSERT_NE(input, nullptr);
  ASSERT_NE(output, nullptr);

  const double nonFiniteBetas[] = {std::numeric_limits<double>::infinity(),
                                   -std::numeric_limits<double>::infinity(),
                                   std::numeric_limits<double>::quiet_NaN()};
  for (ParametricUnaryPointwiseMode mode :
       {ParametricUnaryPointwiseMode::SOFTPLUS_FWD,
        ParametricUnaryPointwiseMode::SWISH_FWD,
        ParametricUnaryPointwiseMode::ELU_FWD}) {
    for (double beta : nonFiniteBetas) {
      Status status =
          ParametricUnaryPointwiseNode(input, output, mode, beta).execute();
      EXPECT_FALSE(status.ok());
      EXPECT_NE(status.message().find(std::string(getEnumName(mode)) +
                                      " beta must be finite"),
                std::string::npos);
    }
  }
}

TEST(ParametricUnaryPointwiseNodeValidationTest, SoftplusRejectsZeroBeta) {
  auto input = makeTensor("input", {4});
  auto output = makeTensor("output", {4});
  ASSERT_NE(input, nullptr);
  ASSERT_NE(output, nullptr);

  Status status = ParametricUnaryPointwiseNode(
                      input, output, ParametricUnaryPointwiseMode::SOFTPLUS_FWD,
                      /*beta=*/0.0)
                      .execute();
  EXPECT_FALSE(status.ok());
  EXPECT_NE(status.message().find("SOFTPLUS_FWD beta must be non-zero"),
            std::string::npos);
}

INSTANTIATE_TEST_SUITE_P(
    SupportedOperations, ParametricUnaryPointwiseNodeTest,
    ::testing::Values(
        ParametricUnaryPointwiseCase{
            DataType::FLOAT32, ParametricUnaryPointwiseMode::SOFTPLUS_FWD, 2.0},
        ParametricUnaryPointwiseCase{
            DataType::FLOAT32, ParametricUnaryPointwiseMode::SWISH_FWD, 1.5},
        ParametricUnaryPointwiseCase{
            DataType::FLOAT32, ParametricUnaryPointwiseMode::ELU_FWD, 0.25},
        ParametricUnaryPointwiseCase{
            DataType::FLOAT16, ParametricUnaryPointwiseMode::SOFTPLUS_FWD, 2.0},
        ParametricUnaryPointwiseCase{
            DataType::FLOAT16, ParametricUnaryPointwiseMode::SWISH_FWD, 1.5},
        ParametricUnaryPointwiseCase{
            DataType::FLOAT16, ParametricUnaryPointwiseMode::ELU_FWD, 0.25},
        ParametricUnaryPointwiseCase{DataType::BFLOAT16,
                                     ParametricUnaryPointwiseMode::SOFTPLUS_FWD,
                                     2.0},
        ParametricUnaryPointwiseCase{
            DataType::BFLOAT16, ParametricUnaryPointwiseMode::SWISH_FWD, 1.5},
        ParametricUnaryPointwiseCase{
            DataType::BFLOAT16, ParametricUnaryPointwiseMode::ELU_FWD, 0.25},
        ParametricUnaryPointwiseCase{
            DataType::DOUBLE, ParametricUnaryPointwiseMode::SOFTPLUS_FWD, 2.0},
        ParametricUnaryPointwiseCase{
            DataType::DOUBLE, ParametricUnaryPointwiseMode::SWISH_FWD, 1.5},
        ParametricUnaryPointwiseCase{
            DataType::DOUBLE, ParametricUnaryPointwiseMode::ELU_FWD, 0.25}),
    getParametricUnaryPointwiseCaseName);

TEST_P(ParametricBinaryPointwiseNodeTest, HandlesBetaBackwardOperations) {
  const ParametricBinaryPointwiseCase &testCase = GetParam();
  const std::vector<double> inputValues = {-2.0, -0.5, 0.0, 1.5};
  const std::vector<double> gradientValues = {1.0, -2.0, 0.5, 3.0};
  const std::vector<int64_t> dims = {static_cast<int64_t>(inputValues.size())};
  auto input = makeTensor("input", dims, testCase.dtype);
  auto gradient = makeTensor("gradient", dims, testCase.dtype);
  auto output = makeTensor("output", dims, testCase.dtype);
  ASSERT_NE(input, nullptr);
  ASSERT_NE(gradient, nullptr);
  ASSERT_NE(output, nullptr);

  for (int64_t idx = 0; idx < input->getTotalElements(); ++idx) {
    writeValue(input, idx, inputValues[idx]);
    writeValue(gradient, idx, gradientValues[idx]);
  }

  Status status = ParametricBinaryPointwiseNode(input, gradient, output,
                                                testCase.mode, testCase.beta)
                      .execute();
  ASSERT_TRUE(status.ok()) << status.message();

  ASSERT_EQ(output->getTotalElements(),
            static_cast<int64_t>(testCase.expectedValues.size()));
  for (int64_t idx = 0; idx < output->getTotalElements(); ++idx) {
    const double expected =
        roundToDataType(testCase.expectedValues[idx], testCase.dtype);
    EXPECT_NEAR(readValue(output, idx), expected,
                getAbsTolerance(testCase.dtype));
  }
}

TEST(ParametricBinaryPointwiseNodeValidationTest,
     RejectsNonFloatingPointTensors) {
  for (DataType dtype : {DataType::INT32, DataType::BOOL}) {
    auto input = makeTensor("input", {4}, dtype);
    auto gradient = makeTensor("gradient", {4}, dtype);
    auto output = makeTensor("output", {4}, dtype);
    ASSERT_NE(input, nullptr);
    ASSERT_NE(gradient, nullptr);
    ASSERT_NE(output, nullptr);

    for (ParametricBinaryPointwiseMode mode :
         {ParametricBinaryPointwiseMode::SOFTPLUS_BWD,
          ParametricBinaryPointwiseMode::SWISH_BWD,
          ParametricBinaryPointwiseMode::ELU_BWD}) {
      Status status =
          ParametricBinaryPointwiseNode(input, gradient, output, mode,
                                        /*beta=*/1.0)
              .validate();
      EXPECT_FALSE(status.ok());
      EXPECT_NE(status.message().find(getEnumName(mode)), std::string::npos);
    }
  }
}

TEST(ParametricBinaryPointwiseNodeValidationTest, RejectsNonFiniteBeta) {
  auto input = makeTensor("input", {4});
  auto gradient = makeTensor("gradient", {4});
  auto output = makeTensor("output", {4});
  ASSERT_NE(input, nullptr);
  ASSERT_NE(gradient, nullptr);
  ASSERT_NE(output, nullptr);

  const double nonFiniteBetas[] = {std::numeric_limits<double>::infinity(),
                                   -std::numeric_limits<double>::infinity(),
                                   std::numeric_limits<double>::quiet_NaN()};
  for (ParametricBinaryPointwiseMode mode :
       {ParametricBinaryPointwiseMode::SOFTPLUS_BWD,
        ParametricBinaryPointwiseMode::ELU_BWD}) {
    for (double beta : nonFiniteBetas) {
      Status status =
          ParametricBinaryPointwiseNode(input, gradient, output, mode, beta)
              .execute();
      EXPECT_FALSE(status.ok());
      EXPECT_NE(status.message().find(std::string(getEnumName(mode)) +
                                      " beta must be finite"),
                std::string::npos);
    }
  }
}

TEST(ParametricBinaryPointwiseNodeValidationTest, RejectsShapeMismatch) {
  auto input = makeTensor("input", {4});
  auto gradient = makeTensor("gradient", {3});
  auto output = makeTensor("output", {4});
  ASSERT_NE(input, nullptr);
  ASSERT_NE(gradient, nullptr);
  ASSERT_NE(output, nullptr);

  EXPECT_FALSE(ParametricBinaryPointwiseNode(
                   input, gradient, output,
                   ParametricBinaryPointwiseMode::SOFTPLUS_BWD, /*beta=*/2.0)
                   .validate()
                   .ok());
}

TEST(ParametricBinaryPointwiseNodeTest,
     BuildsAndExecutesBothOperationsFromMLIRGraph) {
  const std::string moduleStr = R"MLIR(
    nv_tensor_ir.graph @parametric_binary_backward(
        %input: tensor<4xf32>,
        %gradient: tensor<4xf32>
      ) -> (tensor<4xf32>, tensor<4xf32>) {
      %softplus = softplus_bwd<beta = 2.0 : f32>
          %input, %gradient : tensor<4xf32>
      %elu = elu_bwd<beta = 0.25 : f32>
          %input, %gradient : tensor<4xf32>
      results %softplus, %elu : tensor<4xf32>, tensor<4xf32>
    }
  )MLIR";

  mlir::MLIRContext context;
  context.getOrLoadDialect<mlir::nv_tensor_ir::TensorIRDialect>();
  auto module = mlir::parseSourceString<mlir::ModuleOp>(moduleStr, &context);
  ASSERT_TRUE(module);

  ReferenceGraph graph;
  Status status = graph.buildFromMLIR(*module);
  ASSERT_TRUE(status.ok()) << status.message();
  ASSERT_EQ(graph.getInputTensors().size(), 2u);
  ASSERT_EQ(graph.getOutputTensors().size(), 2u);

  const double inputValues[] = {-2.0, -0.5, 0.0, 1.5};
  const double gradientValues[] = {1.0, -2.0, 0.5, 3.0};
  for (int64_t idx = 0; idx < 4; ++idx) {
    writeValue(graph.getInputTensors()[0], idx, inputValues[idx]);
    writeValue(graph.getInputTensors()[1], idx, gradientValues[idx]);
  }

  status = graph.execute();
  ASSERT_TRUE(status.ok()) << status.message();

  const std::vector<std::vector<double>> expectedValues = {
      {0.01798620996209156, -0.5378828427399902, 0.25, 2.8577223804673},
      {0.03383382080915317, -0.3032653298563167, 0.125, 3.0},
  };
  for (size_t outputIdx = 0; outputIdx < expectedValues.size(); ++outputIdx) {
    for (int64_t idx = 0; idx < 4; ++idx) {
      EXPECT_NEAR(readValue(graph.getOutputTensors()[outputIdx], idx),
                  expectedValues[outputIdx][idx],
                  getAbsTolerance(DataType::FLOAT32));
    }
  }
}

INSTANTIATE_TEST_SUITE_P(
    SupportedOperations, ParametricBinaryPointwiseNodeTest,
    ::testing::ValuesIn(makeSupportedParametricBinaryPointwiseCases()),
    getParametricBinaryPointwiseCaseName);

TEST_P(BinaryPointwiseNodeTest, HandlesOperations) {
  const BinaryPointwiseCase &testCase = GetParam();
  ASSERT_EQ(testCase.lhsValues.size(), testCase.rhsValues.size());
  ASSERT_EQ(testCase.lhsValues.size(), testCase.expectedValues.size());
  const std::vector<int64_t> dims = {
      static_cast<int64_t>(testCase.lhsValues.size())};
  auto lhs = makeTensor("lhs", dims, testCase.dtype);
  auto rhs = makeTensor("rhs", dims, testCase.dtype);
  auto output = makeTensor("output", dims, testCase.dtype);
  ASSERT_NE(lhs, nullptr);
  ASSERT_NE(rhs, nullptr);
  ASSERT_NE(output, nullptr);

  for (int64_t idx = 0; idx < lhs->getTotalElements(); ++idx) {
    writeValue(lhs, idx, testCase.lhsValues[idx]);
    writeValue(rhs, idx, testCase.rhsValues[idx]);
  }

  BinaryPointwiseNode node(lhs, rhs, output, testCase.mode);
  Status status = node.execute();
  ASSERT_TRUE(status.ok()) << status.message();

  ASSERT_EQ(output->getTotalElements(),
            static_cast<int64_t>(testCase.expectedValues.size()));
  for (int64_t idx = 0; idx < output->getTotalElements(); ++idx) {
    const double actual = readValue(output, idx);
    const double expected =
        roundToDataType(testCase.expectedValues[idx], testCase.dtype);
    if (std::isnan(expected)) {
      EXPECT_TRUE(std::isnan(actual));
    } else if (!isFloatDataType(testCase.dtype) || std::isinf(expected)) {
      EXPECT_EQ(actual, expected);
    } else {
      EXPECT_NEAR(actual, expected, getAbsTolerance(testCase.dtype));
      if (expected == 0.0) {
        EXPECT_EQ(std::signbit(actual), std::signbit(expected));
      }
    }
  }
}

TEST(ReluBwdNodeValidationTest, RejectsNonFloatingPointTensors) {
  auto input = makeTensor("input", {4}, DataType::INT32);
  auto gradient = makeTensor("gradient", {4}, DataType::INT32);
  auto output = makeTensor("output", {4}, DataType::INT32);
  ASSERT_NE(input, nullptr);
  ASSERT_NE(gradient, nullptr);
  ASSERT_NE(output, nullptr);

  Status status = BinaryPointwiseNode(input, gradient, output,
                                      BinaryPointwiseMode::RELU_BWD)
                      .validate();

  EXPECT_FALSE(status.ok());
  EXPECT_NE(status.message().find("RELU_BWD"), std::string::npos);
}

TEST(BinaryActivationBwdNodeValidationTest, RejectsNonFloatingPointTensors) {
  for (DataType dtype : {DataType::INT32, DataType::BOOL}) {
    auto input = makeTensor("input", {4}, dtype);
    auto gradient = makeTensor("gradient", {4}, dtype);
    auto output = makeTensor("output", {4}, dtype);
    ASSERT_NE(input, nullptr);
    ASSERT_NE(gradient, nullptr);
    ASSERT_NE(output, nullptr);

    for (BinaryPointwiseMode mode :
         {BinaryPointwiseMode::GELU_BWD, BinaryPointwiseMode::SIGMOID_BWD,
          BinaryPointwiseMode::TANH_BWD,
          BinaryPointwiseMode::GELU_APPROX_TANH_BWD}) {
      Status status =
          BinaryPointwiseNode(input, gradient, output, mode).validate();

      EXPECT_FALSE(status.ok());
      EXPECT_NE(status.message().find(getEnumName(mode)), std::string::npos);
    }
  }
}

TEST(BinaryPointwiseNodeValidationTest, RejectsAtan2ForIntegerType) {
  auto lhs = makeTensor("lhs", {4}, DataType::INT32);
  auto rhs = makeTensor("rhs", {4}, DataType::INT32);
  auto output = makeTensor("output", {4}, DataType::INT32);
  ASSERT_NE(lhs, nullptr);
  ASSERT_NE(rhs, nullptr);
  ASSERT_NE(output, nullptr);

  EXPECT_FALSE(BinaryPointwiseNode(lhs, rhs, output, BinaryPointwiseMode::ATAN2)
                   .validate()
                   .ok());
}

TEST(BinaryPointwiseNodeTest, ExecuteRejectsShapeMismatch) {
  auto lhs = makeTensor("lhs", {2});
  auto rhs = makeTensor("rhs", {3});
  auto output = makeTensor("output", {2});
  ASSERT_NE(lhs, nullptr);
  ASSERT_NE(rhs, nullptr);
  ASSERT_NE(output, nullptr);

  fillContiguous(output, 10.0f);

  Status status =
      BinaryPointwiseNode(lhs, rhs, output, BinaryPointwiseMode::ADD).execute();

  EXPECT_FALSE(status.ok());
  expectFloatData(output, {10.0f, 11.0f});
}

INSTANTIATE_TEST_SUITE_P(FloatOperations, BinaryPointwiseNodeTest,
                         ::testing::ValuesIn(makeFloatBinaryPointwiseCases()),
                         getTypedBinaryPointwiseCaseName);

INSTANTIATE_TEST_SUITE_P(
    FloatLargeRatioOperations, BinaryPointwiseNodeTest,
    ::testing::Values(BinaryPointwiseCase{DataType::FLOAT32,
                                          BinaryPointwiseMode::MOD,
                                          {4410100.0, -4410100.0, 7.5, -7.5},
                                          {-2.25, 2.25, 2.0, 2.0},
                                          {-1.25, 1.25, 1.5, 0.5}},
                      BinaryPointwiseCase{DataType::FLOAT32,
                                          BinaryPointwiseMode::REM,
                                          {4410100.0, -4410100.0, 7.5, -7.5},
                                          {-2.25, 2.25, 2.0, 2.0},
                                          {1.0, -1.0, 1.5, -1.5}},
                      BinaryPointwiseCase{DataType::DOUBLE,
                                          BinaryPointwiseMode::MOD,
                                          {4410100.0, -4410100.0, 7.5, -7.5},
                                          {-2.25, 2.25, 2.0, 2.0},
                                          {-1.25, 1.25, 1.5, 0.5}},
                      BinaryPointwiseCase{DataType::FLOAT16,
                                          BinaryPointwiseMode::MOD,
                                          {60000.0, -60000.0, 7.5, -7.5},
                                          {0.5, 0.5, 2.0, 2.0},
                                          {0.0, -0.0, 1.5, 0.5}}),
    getTypedBinaryPointwiseCaseName);

INSTANTIATE_TEST_SUITE_P(
    Int32MixedSignOperations, BinaryPointwiseNodeTest,
    ::testing::Values(BinaryPointwiseCase{DataType::INT32,
                                          BinaryPointwiseMode::MOD,
                                          {-7, 7, -7, 7, 6, -6},
                                          {3, -3, -3, 3, -3, 3},
                                          {2, -2, -1, 1, 0, 0}},
                      BinaryPointwiseCase{DataType::INT32,
                                          BinaryPointwiseMode::REM,
                                          {-7, 7, -7, 7, 6, -6},
                                          {3, -3, -3, 3, -3, 3},
                                          {-1, 1, -1, 1, 0, 0}}),
    getBinaryPointwiseCaseName);

static std::vector<BinaryPointwiseCase> makeFloatSpecialValueCases() {
  constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
  constexpr double kInf = std::numeric_limits<double>::infinity();
  struct Row {
    double lhs;
    double rhs;
    double expectedMod;
    double expectedRem;
  };
  const std::vector<Row> rows = {
      {5.0, kInf, 5.0, 5.0},    {-3.0, kInf, kInf, -3.0},
      {3.0, -kInf, -kInf, 3.0}, {kNaN, 2.0, kNaN, kNaN},
      {1.0, 0.0, kNaN, kNaN},   {kInf, 2.0, kNaN, kNaN},
      {-0.0, 2.0, -0.0, -0.0},  {4.0, -2.0, 0.0, 0.0},
      {-4.0, 2.0, -0.0, -0.0},
  };
  std::vector<BinaryPointwiseCase> cases;
  for (DataType dtype : {DataType::FLOAT32, DataType::FLOAT16}) {
    std::vector<double> lhs, rhs, expectedMod, expectedRem;
    for (const Row &row : rows) {
      lhs.push_back(row.lhs);
      rhs.push_back(row.rhs);
      expectedMod.push_back(row.expectedMod);
      expectedRem.push_back(row.expectedRem);
    }
    cases.emplace_back(dtype, BinaryPointwiseMode::MOD, lhs, rhs, expectedMod);
    cases.emplace_back(dtype, BinaryPointwiseMode::REM, lhs, rhs, expectedRem);
  }
  return cases;
}

INSTANTIATE_TEST_SUITE_P(FloatSpecialValues, BinaryPointwiseNodeTest,
                         ::testing::ValuesIn(makeFloatSpecialValueCases()),
                         getTypedBinaryPointwiseCaseName);

INSTANTIATE_TEST_SUITE_P(
    Int32Operations, BinaryPointwiseNodeTest,
    ::testing::Values(
        BinaryPointwiseCase{DataType::INT32,
                            BinaryPointwiseMode::ADD,
                            {12, 14, 16, 18, 20, 22}},
        BinaryPointwiseCase{
            DataType::INT32, BinaryPointwiseMode::SUB, {8, 8, 8, 8, 8, 8}},
        BinaryPointwiseCase{DataType::INT32,
                            BinaryPointwiseMode::MUL,
                            {20, 33, 48, 65, 84, 105}},
        BinaryPointwiseCase{
            DataType::INT32, BinaryPointwiseMode::DIV, {5, 3, 3, 2, 2, 2}},
        BinaryPointwiseCase{DataType::INT32,
                            BinaryPointwiseMode::MAX,
                            {10, 11, 12, 13, 14, 15}},
        BinaryPointwiseCase{
            DataType::INT32, BinaryPointwiseMode::MIN, {2, 3, 4, 5, 6, 7}},
        BinaryPointwiseCase{
            DataType::INT32, BinaryPointwiseMode::MOD, {0, 2, 0, 3, 2, 1}},
        BinaryPointwiseCase{
            DataType::INT32, BinaryPointwiseMode::REM, {0, 2, 0, 3, 2, 1}},
        BinaryPointwiseCase{DataType::INT32,
                            BinaryPointwiseMode::ADD_SQUARE,
                            {14, 20, 28, 38, 50, 64}}),
    getBinaryPointwiseCaseName);

INSTANTIATE_TEST_SUITE_P(
    Uint32Operations, BinaryPointwiseNodeTest,
    ::testing::Values(
        BinaryPointwiseCase{DataType::UINT32,
                            BinaryPointwiseMode::ADD,
                            {12, 14, 16, 18, 20, 22}},
        BinaryPointwiseCase{
            DataType::UINT32, BinaryPointwiseMode::SUB, {8, 8, 8, 8, 8, 8}},
        BinaryPointwiseCase{DataType::UINT32,
                            BinaryPointwiseMode::MUL,
                            {20, 33, 48, 65, 84, 105}},
        BinaryPointwiseCase{DataType::UINT32,
                            BinaryPointwiseMode::DIV,
                            {4294967295.0, 2147483648.0},
                            {2.0, 4.0},
                            {2147483647.0, 536870912.0}},
        BinaryPointwiseCase{DataType::UINT32,
                            BinaryPointwiseMode::MAX,
                            {2147483648.0, 4294967295.0},
                            {1.0, 2.0},
                            {2147483648.0, 4294967295.0}},
        BinaryPointwiseCase{
            DataType::UINT32, BinaryPointwiseMode::MIN, {2, 3, 4, 5, 6, 7}},
        BinaryPointwiseCase{
            DataType::UINT32, BinaryPointwiseMode::MOD, {0, 2, 0, 3, 2, 1}},
        BinaryPointwiseCase{
            DataType::UINT32, BinaryPointwiseMode::REM, {0, 2, 0, 3, 2, 1}},
        BinaryPointwiseCase{DataType::UINT32,
                            BinaryPointwiseMode::ADD_SQUARE,
                            {14, 20, 28, 38, 50, 64}}),
    getBinaryPointwiseCaseName);

INSTANTIATE_TEST_SUITE_P(
    BoolOperations, BinaryPointwiseNodeTest,
    ::testing::Values(BinaryPointwiseCase{DataType::BOOL,
                                          BinaryPointwiseMode::BITWISE_AND,
                                          {0.0, 0.0, 0.0, 1.0, 0.0, 0.0}},
                      BinaryPointwiseCase{DataType::BOOL,
                                          BinaryPointwiseMode::BITWISE_OR,
                                          {0.0, 1.0, 1.0, 1.0, 1.0, 1.0}}),
    getBinaryPointwiseCaseName);

TEST(BinaryPointwiseNodeTest, RejectsInt32DivRemZeroRhsDuringExecution) {
  auto lhs = makeTensor("lhs", {2, 3}, DataType::INT32);
  auto rhs = makeTensor("rhs", {2, 3}, DataType::INT32);
  auto output = makeTensor("output", {2, 3}, DataType::INT32);
  ASSERT_NE(lhs, nullptr);
  ASSERT_NE(rhs, nullptr);
  ASSERT_NE(output, nullptr);

  int32_t *lhsData = hostDataI32(lhs);
  int32_t *rhsData = hostDataI32(rhs);
  for (int64_t idx = 0; idx < lhs->getTotalElements(); ++idx) {
    lhsData[idx] = static_cast<int32_t>(10 + idx);
    rhsData[idx] = 1;
  }
  rhsData[4] = 0;

  for (BinaryPointwiseMode mode :
       {BinaryPointwiseMode::DIV, BinaryPointwiseMode::MOD,
        BinaryPointwiseMode::REM}) {
    BinaryPointwiseNode node(lhs, rhs, output, mode);
    Status status = node.execute();
    EXPECT_FALSE(status.ok());
    EXPECT_NE(status.message().find("zero RHS"), std::string::npos);
  }
}

TEST(BinaryPointwiseNodeTest, RejectsInt32DivRemMinValueByNegativeOne) {
  auto lhs = makeTensor("lhs", {2, 3}, DataType::INT32);
  auto rhs = makeTensor("rhs", {2, 3}, DataType::INT32);
  auto output = makeTensor("output", {2, 3}, DataType::INT32);
  ASSERT_NE(lhs, nullptr);
  ASSERT_NE(rhs, nullptr);
  ASSERT_NE(output, nullptr);

  int32_t *lhsData = hostDataI32(lhs);
  int32_t *rhsData = hostDataI32(rhs);
  for (int64_t idx = 0; idx < lhs->getTotalElements(); ++idx) {
    lhsData[idx] = static_cast<int32_t>(10 + idx);
    rhsData[idx] = 1;
  }
  lhsData[2] = std::numeric_limits<int32_t>::min();
  rhsData[2] = -1;

  for (BinaryPointwiseMode mode :
       {BinaryPointwiseMode::DIV, BinaryPointwiseMode::MOD,
        BinaryPointwiseMode::REM}) {
    BinaryPointwiseNode node(lhs, rhs, output, mode);
    Status status = node.execute();
    EXPECT_FALSE(status.ok());
    EXPECT_NE(status.message().find("INT32_MIN / -1"), std::string::npos);
  }
}

TEST(BinaryPointwiseNodeTest, ComputesExact64BitAnd16BitIntegerArithmetic) {
  auto i64A = makeTensor("i64A", {2}, DataType::INT64);
  auto i64B = makeTensor("i64B", {2}, DataType::INT64);
  auto i64Out = makeTensor("i64Out", {2}, DataType::INT64);
  ASSERT_NE(i64A, nullptr);
  ASSERT_NE(i64B, nullptr);
  ASSERT_NE(i64Out, nullptr);

  // Exact arithmetic above 2^53 and two's complement wrapping at INT64_MAX.
  i64A->hostElement<int64_t>(0) = int64_t{9007199254740992};
  i64B->hostElement<int64_t>(0) = 1;
  i64A->hostElement<int64_t>(1) = std::numeric_limits<int64_t>::max();
  i64B->hostElement<int64_t>(1) = 1;
  ASSERT_TRUE(BinaryPointwiseNode(i64A, i64B, i64Out, BinaryPointwiseMode::ADD)
                  .execute()
                  .ok());
  EXPECT_EQ(i64Out->hostElement<int64_t>(0), int64_t{9007199254740993});
  EXPECT_EQ(i64Out->hostElement<int64_t>(1),
            std::numeric_limits<int64_t>::min());

  // INT64_MIN / -1 is rejected before trapping.
  i64A->hostElement<int64_t>(0) = std::numeric_limits<int64_t>::min();
  i64B->hostElement<int64_t>(0) = -1;
  Status status =
      BinaryPointwiseNode(i64A, i64B, i64Out, BinaryPointwiseMode::DIV)
          .execute();
  EXPECT_FALSE(status.ok());
  EXPECT_NE(status.message().find("INT64_MIN / -1"), std::string::npos);

  // Unary ABS wraps INT64_MIN without signed overflow UB.
  ASSERT_TRUE(
      UnaryPointwiseNode(i64A, i64Out, UnaryPointwiseMode::ABS).execute().ok());
  EXPECT_EQ(i64Out->hostElement<int64_t>(0),
            std::numeric_limits<int64_t>::min());

  auto u16A = makeTensor("u16A", {2}, DataType::UINT16);
  auto u16B = makeTensor("u16B", {2}, DataType::UINT16);
  auto u16Out = makeTensor("u16Out", {2}, DataType::UINT16);
  ASSERT_NE(u16A, nullptr);
  ASSERT_NE(u16B, nullptr);
  ASSERT_NE(u16Out, nullptr);
  u16A->hostElement<uint16_t>(0) = 65535;
  u16B->hostElement<uint16_t>(0) = 2;
  u16A->hostElement<uint16_t>(1) = 50000;
  u16B->hostElement<uint16_t>(1) = 20000;
  ASSERT_TRUE(BinaryPointwiseNode(u16A, u16B, u16Out, BinaryPointwiseMode::DIV)
                  .execute()
                  .ok());
  EXPECT_EQ(u16Out->hostElement<uint16_t>(0), 32767u);
  EXPECT_EQ(u16Out->hostElement<uint16_t>(1), 2u);

  // Narrow unsigned products wrap without signed int promotion overflow.
  u16A->hostElement<uint16_t>(0) = 65535;
  u16B->hostElement<uint16_t>(0) = 65535;
  u16A->hostElement<uint16_t>(1) = 65535;
  u16B->hostElement<uint16_t>(1) = 2;
  ASSERT_TRUE(BinaryPointwiseNode(u16A, u16B, u16Out, BinaryPointwiseMode::MUL)
                  .execute()
                  .ok());
  EXPECT_EQ(u16Out->hostElement<uint16_t>(0), 1u);
  EXPECT_EQ(u16Out->hostElement<uint16_t>(1), 65534u);

  ASSERT_TRUE(
      BinaryPointwiseNode(u16A, u16B, u16Out, BinaryPointwiseMode::ADD_SQUARE)
          .execute()
          .ok());
  EXPECT_EQ(u16Out->hostElement<uint16_t>(0), 0u);
  EXPECT_EQ(u16Out->hostElement<uint16_t>(1), 3u);
}

TEST(CompareNodeTest, HandlesInt32Predicates) {
  auto lhs = makeTensor("lhs", {2, 3}, DataType::INT32);
  auto rhs = makeTensor("rhs", {2, 3}, DataType::INT32);
  auto output = makeTensor("output", {2, 3}, DataType::BOOL);
  ASSERT_NE(lhs, nullptr);
  ASSERT_NE(rhs, nullptr);
  ASSERT_NE(output, nullptr);

  const int32_t lhsValues[] = {1, 2, 3, 4, 5, 6};
  const int32_t rhsValues[] = {1, 3, 2, 4, 7, 0};
  for (int64_t idx = 0, totalElements = lhs->getTotalElements();
       idx < totalElements; ++idx) {
    lhs->hostElement<int32_t>(idx) = lhsValues[idx];
    rhs->hostElement<int32_t>(idx) = rhsValues[idx];
  }

  struct Case {
    Comparator comparator;
    std::vector<bool> expected;
  };
  const std::vector<Case> cases = {
      {Comparator::eq, {true, false, false, true, false, false}},
      {Comparator::neq, {false, true, true, false, true, true}},
      {Comparator::gt, {false, false, true, false, false, true}},
      {Comparator::ge, {true, false, true, true, false, true}},
      {Comparator::lt, {false, true, false, false, true, false}},
      {Comparator::le, {true, true, false, true, true, false}},
  };

  for (const Case &testCase : cases) {
    CompareNode node(lhs, rhs, output, testCase.comparator);
    Status status = node.execute();
    ASSERT_TRUE(status.ok()) << status.message();

    bool *outputData = hostDataBool(output);
    ASSERT_EQ(output->getTotalElements(),
              static_cast<int64_t>(testCase.expected.size()));
    for (int64_t idx = 0, totalElements = output->getTotalElements();
         idx < totalElements; ++idx) {
      EXPECT_EQ(outputData[idx], testCase.expected[idx])
          << "comparator " << static_cast<int32_t>(testCase.comparator)
          << " at index " << idx;
    }
  }
}

TEST(CompareNodeTest, ComparesInt64Exactly) {
  // 2^53 and 2^53 + 1 round to the same double.
  auto lhs = makeTensor("lhs", {2}, DataType::INT64);
  auto rhs = makeTensor("rhs", {2}, DataType::INT64);
  auto output = makeTensor("output", {2}, DataType::BOOL);
  ASSERT_NE(lhs, nullptr);
  ASSERT_NE(rhs, nullptr);
  ASSERT_NE(output, nullptr);
  lhs->hostElement<int64_t>(0) = int64_t{9007199254740992};
  rhs->hostElement<int64_t>(0) = int64_t{9007199254740993};
  lhs->hostElement<int64_t>(1) = std::numeric_limits<int64_t>::max();
  rhs->hostElement<int64_t>(1) = std::numeric_limits<int64_t>::max() - 1;

  Status status = CompareNode(lhs, rhs, output, Comparator::eq).execute();
  ASSERT_TRUE(status.ok()) << status.message();
  EXPECT_FALSE(hostDataBool(output)[0]);
  EXPECT_FALSE(hostDataBool(output)[1]);

  status = CompareNode(lhs, rhs, output, Comparator::lt).execute();
  ASSERT_TRUE(status.ok()) << status.message();
  EXPECT_TRUE(hostDataBool(output)[0]);
  EXPECT_FALSE(hostDataBool(output)[1]);
}

TEST(CompareNodeTest, HandlesFloatOrderedAndUnorderedPredicates) {
  auto lhs = makeTensor("lhs", {2, 3}, DataType::FLOAT32);
  auto rhs = makeTensor("rhs", {2, 3}, DataType::FLOAT32);
  auto output = makeTensor("output", {2, 3}, DataType::BOOL);
  ASSERT_NE(lhs, nullptr);
  ASSERT_NE(rhs, nullptr);
  ASSERT_NE(output, nullptr);

  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float lhsValues[] = {1.0f, nan, 3.0f, 4.0f, 5.0f, 6.0f};
  const float rhsValues[] = {1.0f, 2.0f, nan, 3.0f, 7.0f, 6.0f};
  for (int64_t idx = 0, totalElements = lhs->getTotalElements();
       idx < totalElements; ++idx) {
    lhs->hostElement<float>(idx) = lhsValues[idx];
    rhs->hostElement<float>(idx) = rhsValues[idx];
  }

  struct Case {
    Comparator comparator;
    std::vector<bool> expected;
  };
  const std::vector<Case> cases = {
      {Comparator::oeq, {true, false, false, false, false, true}},
      {Comparator::one, {false, false, false, true, true, false}},
      {Comparator::ogt, {false, false, false, true, false, false}},
      {Comparator::oge, {true, false, false, true, false, true}},
      {Comparator::olt, {false, false, false, false, true, false}},
      {Comparator::ole, {true, false, false, false, true, true}},
      {Comparator::ueq, {true, true, true, false, false, true}},
      {Comparator::une, {false, true, true, true, true, false}},
      {Comparator::ugt, {false, true, true, true, false, false}},
      {Comparator::uge, {true, true, true, true, false, true}},
      {Comparator::ult, {false, true, true, false, true, false}},
      {Comparator::ule, {true, true, true, false, true, true}},
  };

  for (const Case &testCase : cases) {
    CompareNode node(lhs, rhs, output, testCase.comparator);
    Status status = node.execute();
    ASSERT_TRUE(status.ok()) << status.message();

    bool *outputData = hostDataBool(output);
    ASSERT_EQ(output->getTotalElements(),
              static_cast<int64_t>(testCase.expected.size()));
    for (int64_t idx = 0, totalElements = output->getTotalElements();
         idx < totalElements; ++idx) {
      EXPECT_EQ(outputData[idx], testCase.expected[idx])
          << "comparator " << static_cast<int32_t>(testCase.comparator)
          << " at index " << idx;
    }
  }
}

TEST(CompareNodeValidationTest, RequiresBoolOutputAndMatchingPredicateKind) {
  auto floatLhs = makeTensor("floatLhs", {2}, DataType::FLOAT32);
  auto floatRhs = makeTensor("floatRhs", {2}, DataType::FLOAT32);
  auto floatOutput = makeTensor("floatOutput", {2}, DataType::FLOAT32);
  auto boolOutput = makeTensor("boolOutput", {2}, DataType::BOOL);
  auto intLhs = makeTensor("intLhs", {2}, DataType::INT32);
  auto intRhs = makeTensor("intRhs", {2}, DataType::INT32);
  ASSERT_NE(floatLhs, nullptr);
  ASSERT_NE(floatRhs, nullptr);
  ASSERT_NE(floatOutput, nullptr);
  ASSERT_NE(boolOutput, nullptr);
  ASSERT_NE(intLhs, nullptr);
  ASSERT_NE(intRhs, nullptr);

  EXPECT_FALSE(CompareNode(floatLhs, floatRhs, floatOutput, Comparator::oeq)
                   .validate()
                   .ok());
  EXPECT_FALSE(CompareNode(floatLhs, floatRhs, boolOutput, Comparator::eq)
                   .validate()
                   .ok());
  EXPECT_FALSE(
      CompareNode(intLhs, intRhs, boolOutput, Comparator::oeq).validate().ok());
}

TEST(LogicalPointwiseNodeTest, ChainsLogicalOperationsDirectly) {
  auto lhs = makeTensor("lhs", {2, 3}, DataType::BOOL);
  auto rhs = makeTensor("rhs", {2, 3}, DataType::BOOL);
  auto andResult = makeTensor("andResult", {2, 3}, DataType::BOOL);
  auto orResult = makeTensor("orResult", {2, 3}, DataType::BOOL);
  auto notResult = makeTensor("notResult", {2, 3}, DataType::BOOL);
  auto output = makeTensor("output", {2, 3}, DataType::BOOL);
  ASSERT_NE(lhs, nullptr);
  ASSERT_NE(rhs, nullptr);
  ASSERT_NE(andResult, nullptr);
  ASSERT_NE(orResult, nullptr);
  ASSERT_NE(notResult, nullptr);
  ASSERT_NE(output, nullptr);

  bool *lhsData = hostDataBool(lhs);
  bool *rhsData = hostDataBool(rhs);
  const bool lhsValues[] = {false, false, true, true, false, true};
  const bool rhsValues[] = {false, true, false, true, true, false};
  for (int64_t idx = 0; idx < lhs->getTotalElements(); ++idx) {
    lhsData[idx] = lhsValues[idx];
    rhsData[idx] = rhsValues[idx];
  }

  Status status =
      BinaryPointwiseNode(lhs, rhs, andResult, BinaryPointwiseMode::BITWISE_AND)
          .execute();
  ASSERT_TRUE(status.ok()) << status.message();
  status =
      BinaryPointwiseNode(lhs, rhs, orResult, BinaryPointwiseMode::BITWISE_OR)
          .execute();
  ASSERT_TRUE(status.ok()) << status.message();
  status =
      UnaryPointwiseNode(andResult, notResult, UnaryPointwiseMode::BITWISE_NOT)
          .execute();
  ASSERT_TRUE(status.ok()) << status.message();
  status = BinaryPointwiseNode(orResult, notResult, output,
                               BinaryPointwiseMode::BITWISE_AND)
               .execute();
  ASSERT_TRUE(status.ok()) << status.message();
  expectBoolData(output, {false, true, true, false, true, true});
}

TEST(BinarySelectNodeTest, SelectsValuesUsingBoolSelector) {
  auto selector = makeTensor("selector", {2, 3}, DataType::BOOL);
  auto lhs = makeTensor("lhs", {2, 3}, DataType::INT32);
  auto rhs = makeTensor("rhs", {2, 3}, DataType::INT32);
  auto output = makeTensor("output", {2, 3}, DataType::INT32);
  ASSERT_NE(selector, nullptr);
  ASSERT_NE(lhs, nullptr);
  ASSERT_NE(rhs, nullptr);
  ASSERT_NE(output, nullptr);

  bool *selectorData = hostDataBool(selector);
  const bool selectorValues[] = {true, false, true, false, false, true};
  for (int64_t idx = 0; idx < selector->getTotalElements(); ++idx) {
    selectorData[idx] = selectorValues[idx];
    writeValue(lhs, idx, 10.0 + static_cast<double>(idx));
    writeValue(rhs, idx, 20.0 + static_cast<double>(idx));
  }

  BinarySelectNode node(selector, lhs, rhs, output);
  Status status = node.execute();
  ASSERT_TRUE(status.ok()) << status.message();

  const int32_t expected[] = {10, 21, 12, 23, 24, 15};
  int32_t *outputData = hostDataI32(output);
  for (int64_t idx = 0; idx < output->getTotalElements(); ++idx) {
    EXPECT_EQ(outputData[idx], expected[idx]);
  }
}

TEST(SliceNodeTest, SlicesWithStartsLimitsAndStrides) {
  auto input = makeTensor("input", {4, 5});
  auto output = makeTensor("output", {2, 2});
  ASSERT_NE(input, nullptr);
  ASSERT_NE(output, nullptr);

  fillContiguous(input, 0.0f);

  Status status = SliceNode(input, output, /*starts=*/{1, 0}, /*limits=*/{4, 5},
                            /*sliceStrides=*/{2, 3})
                      .execute();
  ASSERT_TRUE(status.ok()) << status.message();

  const float expected[] = {5.0f, 8.0f, 15.0f, 18.0f};
  float *outputData = hostDataFloat(output);
  for (int64_t idx = 0; idx < output->getTotalElements(); ++idx) {
    EXPECT_EQ(outputData[idx], expected[idx]);
  }
}

TEST(GatherNodeTest, AppliesTheOutOfRangeModes) {
  // Rows 0..3 of a 4x2 table hold 10*row + column.
  auto table = makeTensor("table", {4, 2});
  ASSERT_NE(table, nullptr);
  for (int64_t row = 0; row < 4; ++row) {
    for (int64_t column = 0; column < 2; ++column) {
      table->hostElement<float>(row * 2 + column) =
          static_cast<float>(10 * row + column);
    }
  }
  auto indices = makeTensor("indices", {3, 1}, DataType::INT64);
  ASSERT_NE(indices, nullptr);
  indices->hostElement<int64_t>(0) = 2;
  indices->hostElement<int64_t>(1) = -1;
  indices->hostElement<int64_t>(2) = 7;

  auto clamped = makeTensor("clamped", {3, 1, 2});
  Status status = GatherNode(table, indices, clamped, /*dims=*/{0},
                             /*batchDims=*/0, GatherMode::Clamp)
                      .execute();
  ASSERT_TRUE(status.ok()) << status.message();
  EXPECT_EQ(hostDataFloat(clamped)[0], 20.0f);
  EXPECT_EQ(hostDataFloat(clamped)[2], 0.0f);
  EXPECT_EQ(hostDataFloat(clamped)[5], 31.0f);

  auto filled = makeTensor("filled", {3, 1, 2});
  status = GatherNode(table, indices, filled, /*dims=*/{0}, /*batchDims=*/0,
                      GatherMode::ZeroFill)
               .execute();
  ASSERT_TRUE(status.ok()) << status.message();
  EXPECT_EQ(hostDataFloat(filled)[1], 21.0f);
  EXPECT_EQ(hostDataFloat(filled)[3], 0.0f);
  EXPECT_EQ(hostDataFloat(filled)[4], 0.0f);

  auto unchecked = makeTensor("unchecked", {3, 1, 2});
  status = GatherNode(table, indices, unchecked, /*dims=*/{0},
                      /*batchDims=*/0, GatherMode::Unchecked)
               .execute();
  EXPECT_FALSE(status.ok());
}

TEST(GatherNodeTest, GathersAlongInnerDimension) {
  auto table = makeTensor("table", {2, 5});
  auto indices = makeTensor("indices", {3, 1}, DataType::INT32);
  auto output = makeTensor("output", {3, 2, 1});
  ASSERT_NE(output, nullptr);
  fillContiguous(table, 0.0f);
  hostDataI32(indices)[0] = 4;
  hostDataI32(indices)[1] = 0;
  hostDataI32(indices)[2] = 4;
  Status status = GatherNode(table, indices, output, /*dims=*/{1},
                             /*batchDims=*/0, GatherMode::Clamp)
                      .execute();
  ASSERT_TRUE(status.ok()) << status.message();
  // Each window is a column of the table.
  const std::vector<float> expected = {4, 9, 0, 5, 4, 9};
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_EQ(hostDataFloat(output)[i], expected[i]);
  }
}

TEST(GatherNodeTest, NarrowsRandomIndicesToItsMode) {
  auto table = makeTensor("table", {6, 2});
  auto indices = makeTensor("indices", {256, 1}, DataType::INT64);
  auto output = makeTensor("output", {256, 1, 2});
  for (auto [mode, low, high] : {std::tuple{GatherMode::Unchecked, 0, 5},
                                 std::tuple{GatherMode::Clamp, -1, 6}}) {
    GatherNode node(table, indices, output, /*dims=*/{0}, /*batchDims=*/0,
                    mode);
    Node::IndexRanges ranges;
    ASSERT_TRUE(node.narrowRandomIndexRanges({indices}, ranges).ok());
    EXPECT_EQ(ranges.lookup(indices.get()), (IndexRangeList{{low, high}}));
  }
}

TEST(GatherNodeTest, NarrowsRandomIndicesToWhatTheIndexTypeCanHold) {
  // An si8 index cannot address rows past 127 of a 300-row source.
  auto table = makeTensor("table", {300, 2});
  auto indices = makeTensor("indices", {256, 1}, DataType::INT8);
  auto output = makeTensor("output", {256, 1, 2});
  ASSERT_NE(output, nullptr);
  GatherNode node(table, indices, output, /*dims=*/{0}, /*batchDims=*/0,
                  GatherMode::Unchecked);
  Node::IndexRanges ranges;
  ASSERT_TRUE(node.narrowRandomIndexRanges({indices}, ranges).ok());
  EXPECT_EQ(ranges.lookup(indices.get()), (IndexRangeList{{0, 127}}));
}

// Windows of 2x3 at two-component starts, the first component along the
// columns. A start that fits as an element but not as a window is out of
// bounds: clamp moves it back, and zero-fill zeros the whole window.
TEST(GatherNodeTest, GathersWindowsAtMultiComponentStarts) {
  // Element [row, column] of the 4x5 table is 5 * row + column.
  auto table = makeTensor("table", {4, 5});
  auto indices = makeTensor("indices", {2, 2}, DataType::INT32);
  ASSERT_NE(table, nullptr);
  ASSERT_NE(indices, nullptr);
  fillContiguous(table, 0.0f);
  // Window 0 at column 1, row 1; window 1 at column 3, row 0.
  hostDataI32(indices)[0] = 1;
  hostDataI32(indices)[1] = 1;
  hostDataI32(indices)[2] = 3;
  hostDataI32(indices)[3] = 0;

  auto clamped = makeTensor("clamped", {2, 2, 3});
  Status status = GatherNode(table, indices, clamped, /*dims=*/{1, 0},
                             /*batchDims=*/0, GatherMode::Clamp)
                      .execute();
  ASSERT_TRUE(status.ok()) << status.message();
  expectFloatData(clamped, {6, 7, 8, 11, 12, 13, 2, 3, 4, 7, 8, 9});

  auto filled = makeTensor("filled", {2, 2, 3});
  status = GatherNode(table, indices, filled, /*dims=*/{1, 0},
                      /*batchDims=*/0, GatherMode::ZeroFill)
               .execute();
  ASSERT_TRUE(status.ok()) << status.message();
  expectFloatData(filled, {6, 7, 8, 11, 12, 13, 0, 0, 0, 0, 0, 0});
}

// A dimension that is not indexed starts at 0, and its window may be partial.
TEST(GatherNodeTest, StartsDimensionsThatAreNotIndexedAtZero) {
  auto table = makeTensor("table", {4, 5});
  auto indices = makeTensor("indices", {1, 1}, DataType::INT32);
  auto output = makeTensor("output", {1, 2, 2});
  ASSERT_NE(output, nullptr);
  fillContiguous(table, 0.0f);
  hostDataI32(indices)[0] = 2;
  Status status = GatherNode(table, indices, output, /*dims=*/{0},
                             /*batchDims=*/0, GatherMode::Clamp)
                      .execute();
  ASSERT_TRUE(status.ok()) << status.message();
  expectFloatData(output, {10, 11, 15, 16});
}

// Each batch of the indices reads its own batch of the source.
TEST(GatherNodeTest, GathersWithinEachBatch) {
  // Element [batch, row, column] of the 2x3x2 source is
  // 6 * batch + 2 * row + column.
  auto source = makeTensor("source", {2, 3, 2});
  auto indices = makeTensor("indices", {2, 1, 1}, DataType::INT32);
  auto output = makeTensor("output", {2, 1, 1, 2});
  ASSERT_NE(output, nullptr);
  fillContiguous(source, 0.0f);
  hostDataI32(indices)[0] = 2;
  hostDataI32(indices)[1] = 0;
  Status status = GatherNode(source, indices, output, /*dims=*/{1},
                             /*batchDims=*/1, GatherMode::Clamp)
                      .execute();
  ASSERT_TRUE(status.ok()) << status.message();
  expectFloatData(output, {4, 5, 6, 7});
}

TEST(GatherNodeValidationTest, RejectsMismatchedBatchesAndWindows) {
  auto source = makeTensor("source", {2, 3, 2});
  auto indices = makeTensor("indices", {3, 1, 1}, DataType::INT32);
  auto output = makeTensor("output", {2, 1, 1, 2});
  ASSERT_NE(output, nullptr);
  // The indices have three batches, the source two.
  EXPECT_FALSE(GatherNode(source, indices, output, /*dims=*/{1},
                          /*batchDims=*/1, GatherMode::Clamp)
                   .validate()
                   .ok());
  // A batch dimension cannot be indexed.
  auto batchIndices = makeTensor("batchIndices", {2, 1, 1}, DataType::INT32);
  EXPECT_FALSE(GatherNode(source, batchIndices, output, /*dims=*/{0},
                          /*batchDims=*/1, GatherMode::Clamp)
                   .validate()
                   .ok());
  // A window of 4 rows does not fit in 3.
  auto wide = makeTensor("wide", {2, 1, 4, 2});
  EXPECT_FALSE(GatherNode(source, batchIndices, wide, /*dims=*/{1},
                          /*batchDims=*/1, GatherMode::Clamp)
                   .validate()
                   .ok());
}

// The random starts of each component are drawn so that the window fits along
// its dimension.
TEST(GatherNodeTest, NarrowsRandomStartsPerComponent) {
  auto table = makeTensor("table", {6, 10});
  auto indices = makeTensor("indices", {256, 2}, DataType::INT64);
  auto output = makeTensor("output", {256, 2, 3});
  ASSERT_NE(output, nullptr);
  GatherNode node(table, indices, output, /*dims=*/{0, 1}, /*batchDims=*/0,
                  GatherMode::Unchecked);
  Node::IndexRanges ranges;
  ASSERT_TRUE(node.narrowRandomIndexRanges({indices}, ranges).ok());
  EXPECT_EQ(ranges.lookup(indices.get()), (IndexRangeList{{0, 4}, {0, 7}}));
}

/// Fills the inputs of the graph \p source with random values and checks that
/// its index input \p indexInput lies in [\p low, \p high] and that the graph
/// executes.
static void expectRandomIndicesIn(const char *source, size_t indexInput,
                                  int32_t low, int32_t high) {
  mlir::MLIRContext context;
  context.getOrLoadDialect<mlir::nv_tensor_ir::TensorIRDialect>();
  auto module = mlir::parseSourceString<mlir::ModuleOp>(source, &context);
  ASSERT_TRUE(module);
  ReferenceGraph graph;
  Status status = graph.buildFromMLIR(*module);
  ASSERT_TRUE(status.ok()) << status.message();
  status = graph.fillInputTensorsRandom(-1000.0f, 1000.0f, /*seed=*/0);
  ASSERT_TRUE(status.ok()) << status.message();
  auto indices = graph.getInputTensors()[indexInput];
  std::set<int32_t> seen;
  for (int64_t i = 0; i < indices->getTotalElements(); ++i) {
    int32_t index = indices->hostElement<int32_t>(i);
    EXPECT_GE(index, low);
    EXPECT_LE(index, high);
    seen.insert(index);
  }
  // Every accepted value is drawn, not only the ones of a single node.
  EXPECT_EQ(seen.size(), static_cast<size_t>(high - low + 1));
  status = graph.execute();
  EXPECT_TRUE(status.ok()) << status.message();
}

// Two gathers share their indices, and each accepts values the other does
// not: the clamp gather of a one-row source accepts [-1, 1], and the unchecked
// gather of a ten-row source [0, 9]. In either order, the indices are drawn
// from [0, 1], which both accept.
TEST(ReferenceGraphTest, DrawsSharedRandomIndicesEveryGatherAccepts) {
  expectRandomIndicesIn(R"MLIR(
    nv_tensor_ir.graph @shared(%one: tensor<1x4xf32>, %ten: tensor<10x4xf32>,
                               %idx: tensor<64x1xsi32>)
        -> (tensor<64x1x4xf32>, tensor<64x1x4xf32>) {
      %a = gather %ten[%idx] dims = [0] mode = unchecked
          : tensor<10x4xf32>, tensor<64x1xsi32> -> tensor<64x1x4xf32>
      %b = gather %one[%idx] dims = [0]
          : tensor<1x4xf32>, tensor<64x1xsi32> -> tensor<64x1x4xf32>
      results %a, %b : tensor<64x1x4xf32>, tensor<64x1x4xf32>
    }
  )MLIR",
                        /*indexInput=*/2, /*low=*/0, /*high=*/1);
  expectRandomIndicesIn(R"MLIR(
    nv_tensor_ir.graph @shared(%one: tensor<1x4xf32>, %ten: tensor<10x4xf32>,
                               %idx: tensor<64x1xsi32>)
        -> (tensor<64x1x4xf32>, tensor<64x1x4xf32>) {
      %a = gather %one[%idx] dims = [0]
          : tensor<1x4xf32>, tensor<64x1xsi32> -> tensor<64x1x4xf32>
      %b = gather %ten[%idx] dims = [0] mode = unchecked
          : tensor<10x4xf32>, tensor<64x1xsi32> -> tensor<64x1x4xf32>
      results %a, %b : tensor<64x1x4xf32>, tensor<64x1x4xf32>
    }
  )MLIR",
                        /*indexInput=*/2, /*low=*/0, /*high=*/1);
}

TEST(ConstantNodeTest, RejectsIntegerLiteralForNonIntegerOutput) {
  for (DataType dtype : {DataType::FLOAT32, DataType::BOOL}) {
    auto output = makeTensor("output", {2}, dtype);
    ASSERT_NE(output, nullptr);
    Status status = ConstantNode(output, llvm::APInt(32, 7)).execute();
    EXPECT_FALSE(status.ok()) << getEnumName(dtype);
  }
}

TEST(GatherNodeTest, KeepsHugeUnsignedIndicesPastTheEnd) {
  // An index above the largest int64_t stays out of bounds instead of
  // wrapping to a negative index.
  auto table = makeTensor("table", {4, 1});
  auto indices = makeTensor("indices", {1, 1}, DataType::UINT64);
  ASSERT_NE(indices, nullptr);
  fillContiguous(table, 0.0f);
  indices->hostElement<uint64_t>(0) = std::numeric_limits<uint64_t>::max();

  auto clamped = makeTensor("clamped", {1, 1, 1});
  ASSERT_TRUE(GatherNode(table, indices, clamped, /*dims=*/{0},
                         /*batchDims=*/0, GatherMode::Clamp)
                  .execute()
                  .ok());
  EXPECT_EQ(hostDataFloat(clamped)[0], 3.0f);

  auto filled = makeTensor("filled", {1, 1, 1});
  ASSERT_TRUE(GatherNode(table, indices, filled, /*dims=*/{0},
                         /*batchDims=*/0, GatherMode::ZeroFill)
                  .execute()
                  .ok());
  EXPECT_EQ(hostDataFloat(filled)[0], 0.0f);

  auto unchecked = makeTensor("unchecked", {1, 1, 1});
  EXPECT_FALSE(GatherNode(table, indices, unchecked, /*dims=*/{0},
                          /*batchDims=*/0, GatherMode::Unchecked)
                   .execute()
                   .ok());
}

TEST(SliceNodeTest, SlicesFusedFloatToBfloatConvertResult) {
  auto input = makeTensor("input", {1024, 2}, DataType::FLOAT32);
  auto converted = makeTensor("converted", {1024, 2}, DataType::BFLOAT16);
  auto output = makeTensor("output", {1, 2}, DataType::BFLOAT16);
  ASSERT_NE(input, nullptr);
  ASSERT_NE(converted, nullptr);
  ASSERT_NE(output, nullptr);

  writeValue(input, 0, -0.300781);
  writeValue(input, 1, 0.204102);
  for (int64_t idx = 2; idx < input->getTotalElements(); ++idx) {
    writeValue(input, idx, static_cast<double>(idx));
  }

  Status status = ConvertNode(input, converted).execute();
  ASSERT_TRUE(status.ok()) << status.message();
  status = SliceNode(converted, output, /*starts=*/{0, 0}, /*limits=*/{1, 2},
                     /*sliceStrides=*/{1, 1})
               .execute();
  ASSERT_TRUE(status.ok()) << status.message();

  EXPECT_EQ(roundToDataType(-0.300781, DataType::BFLOAT16),
            readValue(output, 0));
  EXPECT_EQ(roundToDataType(0.204102, DataType::BFLOAT16),
            readValue(output, 1));
}

TEST(SliceNodeValidationTest, RejectsInvalidSliceParameters) {
  auto input = makeTensor("input", {4, 5});
  auto output = makeTensor("output", {2, 2});
  ASSERT_NE(input, nullptr);
  ASSERT_NE(output, nullptr);

  EXPECT_FALSE(SliceNode(input, output, /*starts=*/{0}, /*limits=*/{2},
                         /*sliceStrides=*/{1})
                   .validate()
                   .ok());
  EXPECT_FALSE(SliceNode(input, output, /*starts=*/{0, 0}, /*limits=*/{2, 2},
                         /*sliceStrides=*/{1, 0})
                   .validate()
                   .ok());
  EXPECT_FALSE(SliceNode(input, output, /*starts=*/{0, 0}, /*limits=*/{5, 2},
                         /*sliceStrides=*/{1, 1})
                   .validate()
                   .ok());
}

TEST(SliceNodeValidationTest, RejectsInvalidBoundsBeforeWritingOutput) {
  auto input = makeTensor("input", {4, 5});
  auto output = makeTensor("output", {2, 2});
  ASSERT_NE(input, nullptr);
  ASSERT_NE(output, nullptr);

  struct BoundsCase {
    const char *name;
    std::vector<int64_t> starts;
    std::vector<int64_t> limits;
    const char *expectedError;
  };
  const BoundsCase cases[] = {
      {"negative_start", {-1, 0}, {2, 2}, "non-negative"},
      {"negative_limit", {0, 0}, {-1, 2}, "non-negative"},
      {"reversed_bounds", {2, 0}, {1, 2}, "start must not exceed limit"},
      {"wrong_output_extent", {0, 0}, {3, 2}, "output dimension"},
      {"empty_interval_with_nonempty_output",
       {1, 0},
       {1, 2},
       "output dimension"},
  };
  for (const auto &test : cases) {
    SCOPED_TRACE(test.name);
    fillContiguous(output, 10.0f);
    Status status = SliceNode(input, output, test.starts, test.limits,
                              /*sliceStrides=*/{1, 1})
                        .execute();
    EXPECT_EQ(status.code(), mlir::nv_tensor_ir::StatusCode::kInvalidArgument);
    EXPECT_NE(status.message().find(test.expectedError), std::string::npos);
    expectFloatData(output, {10.0f, 11.0f, 12.0f, 13.0f});
  }
}

TEST(ScatterNodeTest, ReplacesAndAddsWindows) {
  // Windows of 1x2 rows at rows 2 and 0 of a 4x2 destination of zeros.
  auto dest = makeTensor("dest", {4, 2});
  auto indices = makeTensor("indices", {2, 1}, DataType::INT32);
  auto updates = makeTensor("updates", {2, 1, 2});
  ASSERT_NE(updates, nullptr);
  for (int64_t i = 0; i < 8; ++i) {
    dest->hostElement<float>(i) = 1.0f;
  }
  hostDataI32(indices)[0] = 2;
  hostDataI32(indices)[1] = 0;
  fillContiguous(updates, 10.0f);

  auto replaced = makeTensor("replaced", {4, 2});
  Status status =
      ScatterNode(dest, indices, updates, replaced, /*dims=*/{0},
                  ScatterCombiner::Replace, ScatterMode::Skip, /*unique=*/true)
          .execute();
  ASSERT_TRUE(status.ok()) << status.message();
  const std::vector<float> expectedReplaced = {12, 13, 1, 1, 10, 11, 1, 1};
  for (size_t i = 0; i < expectedReplaced.size(); ++i) {
    EXPECT_EQ(hostDataFloat(replaced)[i], expectedReplaced[i]);
  }

  auto added = makeTensor("added", {4, 2});
  status = ScatterNode(dest, indices, updates, added, /*dims=*/{0},
                       ScatterCombiner::Add, ScatterMode::Skip,
                       /*unique=*/true)
               .execute();
  ASSERT_TRUE(status.ok()) << status.message();
  const std::vector<float> expectedAdded = {13, 14, 1, 1, 11, 12, 1, 1};
  for (size_t i = 0; i < expectedAdded.size(); ++i) {
    EXPECT_EQ(hostDataFloat(added)[i], expectedAdded[i]);
  }
}

TEST(ScatterNodeTest, AppliesTheOutOfRangeModesAndChecksUniqueness) {
  auto dest = makeTensor("dest", {4});
  auto indices = makeTensor("indices", {2, 1}, DataType::INT64);
  auto updates = makeTensor("updates", {2, 2});
  ASSERT_NE(updates, nullptr);
  fillContiguous(dest, 0.0f);
  fillContiguous(updates, 10.0f);
  // The second window of two elements would start past the last start, 2.
  indices->hostElement<int64_t>(0) = 0;
  indices->hostElement<int64_t>(1) = 3;

  auto skipped = makeTensor("skipped", {4});
  Status status =
      ScatterNode(dest, indices, updates, skipped, /*dims=*/{0},
                  ScatterCombiner::Replace, ScatterMode::Skip, /*unique=*/true)
          .execute();
  ASSERT_TRUE(status.ok()) << status.message();
  const std::vector<float> expectedSkipped = {10, 11, 2, 3};
  for (size_t i = 0; i < expectedSkipped.size(); ++i) {
    EXPECT_EQ(hostDataFloat(skipped)[i], expectedSkipped[i]);
  }

  auto clamped = makeTensor("clamped", {4});
  status = ScatterNode(dest, indices, updates, clamped, /*dims=*/{0},
                       ScatterCombiner::Replace, ScatterMode::Clamp,
                       /*unique=*/false)
               .execute();
  ASSERT_TRUE(status.ok()) << status.message();
  const std::vector<float> expectedClamped = {10, 11, 12, 13};
  for (size_t i = 0; i < expectedClamped.size(); ++i) {
    EXPECT_EQ(hostDataFloat(clamped)[i], expectedClamped[i]);
  }

  // Clamped to start 1, the second window overlaps the first.
  indices->hostElement<int64_t>(1) = 1;
  auto overlapping = makeTensor("overlapping", {4});
  status =
      ScatterNode(dest, indices, updates, overlapping, /*dims=*/{0},
                  ScatterCombiner::Replace, ScatterMode::Clamp, /*unique=*/true)
          .execute();
  EXPECT_FALSE(status.ok());
}

/// Places random windows for \p node alone into \p indices.
static Status
placeRandomWindowsFor(const ScatterNode &node,
                      const std::shared_ptr<SimplifiedTensor> &indices,
                      std::mt19937 &gen) {
  Node::WindowPlacements placements;
  TIR_RETURN_IF_ERROR(node.narrowRandomWindowPlacements({indices}, placements));
  return placeRandomWindows(*indices, placements.lookup(indices.get()), gen);
}

TEST(ScatterNodeTest, DrawsDisjointRandomWindows) {
  auto dest = makeTensor("dest", {16, 8});
  auto indices = makeTensor("indices", {6, 2}, DataType::INT32);
  auto updates = makeTensor("updates", {6, 2, 4});
  auto output = makeTensor("output", {16, 8});
  ASSERT_NE(output, nullptr);
  fillContiguous(dest, 0.0f);
  fillContiguous(updates, 100.0f);
  std::mt19937 gen(0);
  ScatterNode node(dest, indices, updates, output, /*dims=*/{0, 1},
                   ScatterCombiner::Add, ScatterMode::Clamp, /*unique=*/true);
  ASSERT_TRUE(placeRandomWindowsFor(node, indices, gen).ok());
  for (int64_t n = 0; n < 6; ++n) {
    EXPECT_EQ(hostDataI32(indices)[2 * n] % 2, 0);
    EXPECT_LE(hostDataI32(indices)[2 * n], 14);
    EXPECT_EQ(hostDataI32(indices)[2 * n + 1] % 4, 0);
    EXPECT_LE(hostDataI32(indices)[2 * n + 1], 4);
  }
  // The windows are disjoint, which the unique scatter checks.
  Status status = node.execute();
  EXPECT_TRUE(status.ok()) << status.message();
}

TEST(SliceNodeTest, ReadsDynamicStartsFromTensors) {
  auto input = makeTensor("input", {4, 5});
  auto start = makeTensor("start", {}, DataType::INT32);
  auto output = makeTensor("output", {2, 2});
  ASSERT_NE(input, nullptr);
  ASSERT_NE(start, nullptr);
  ASSERT_NE(output, nullptr);
  fillContiguous(input, 0.0f);
  writeValue(start, 0, 2.0);

  // The limit of the dynamic column start is counted from zero.
  Status status =
      SliceNode(input, output,
                /*starts=*/{1, mlir::ShapedType::kDynamic}, /*limits=*/{3, 2},
                /*sliceStrides=*/{1, 1}, /*dynamicStarts=*/{start})
          .execute();
  ASSERT_TRUE(status.ok()) << status.message();
  expectFloatData(output, {7.0f, 8.0f, 12.0f, 13.0f});
}

TEST(SliceNodeValidationTest, RejectsOutOfBoundsDynamicStart) {
  auto input = makeTensor("input", {4, 5});
  auto start = makeTensor("start", {1}, DataType::INT64);
  auto output = makeTensor("output", {4, 2});
  ASSERT_NE(input, nullptr);
  ASSERT_NE(start, nullptr);
  ASSERT_NE(output, nullptr);

  for (double value : {-1.0, 4.0}) {
    SCOPED_TRACE(value);
    writeValue(start, 0, value);
    Status status =
        SliceNode(input, output, /*starts=*/{0, mlir::ShapedType::kDynamic},
                  /*limits=*/{4, 2}, /*sliceStrides=*/{1, 1},
                  /*dynamicStarts=*/{start})
            .execute();
    EXPECT_EQ(status.code(), mlir::nv_tensor_ir::StatusCode::kInvalidArgument);
    EXPECT_NE(status.message().find("out of bounds"), std::string::npos);
  }
  // A dynamic start needs its tensor and an integer element type.
  EXPECT_FALSE(SliceNode(input, output,
                         /*starts=*/{0, mlir::ShapedType::kDynamic},
                         /*limits=*/{4, 2}, /*sliceStrides=*/{1, 1})
                   .validate()
                   .ok());
  for (DataType badType : {DataType::FLOAT32, DataType::BOOL}) {
    auto badStart = makeTensor("badStart", {1}, badType);
    ASSERT_NE(badStart, nullptr);
    EXPECT_FALSE(SliceNode(input, output,
                           /*starts=*/{0, mlir::ShapedType::kDynamic},
                           /*limits=*/{4, 2}, /*sliceStrides=*/{1, 1},
                           /*dynamicStarts=*/{badStart})
                     .validate()
                     .ok());
  }
}

TEST(SliceNodeValidationTest, RejectsHugeDynamicStartWithoutOverflow) {
  auto input = makeTensor("input", {5});
  auto start = makeTensor("start", {1}, DataType::INT64);
  auto output = makeTensor("output", {2});
  ASSERT_NE(input, nullptr);
  ASSERT_NE(start, nullptr);
  ASSERT_NE(output, nullptr);
  fillContiguous(input, 0.0f);

  start->hostElement<int64_t>(0) = std::numeric_limits<int64_t>::max();
  Status status =
      SliceNode(input, output, /*starts=*/{mlir::ShapedType::kDynamic},
                /*limits=*/{2}, /*sliceStrides=*/{1},
                /*dynamicStarts=*/{start})
          .execute();
  EXPECT_EQ(status.code(), mlir::nv_tensor_ir::StatusCode::kInvalidArgument);
  EXPECT_NE(status.message().find("out of bounds"), std::string::npos);

  // The last valid start reads the last two elements.
  start->hostElement<int64_t>(0) = 3;
  status = SliceNode(input, output, /*starts=*/{mlir::ShapedType::kDynamic},
                     /*limits=*/{2}, /*sliceStrides=*/{1},
                     /*dynamicStarts=*/{start})
               .execute();
  ASSERT_TRUE(status.ok()) << status.message();
  expectFloatData(output, {3.0f, 4.0f});

  // Unsigned 64-bit dynamic starts past INT64_MAX report their unsigned value.
  auto u64Start = makeTensor("u64Start", {1}, DataType::UINT64);
  ASSERT_NE(u64Start, nullptr);
  u64Start->hostElement<uint64_t>(0) = std::numeric_limits<uint64_t>::max();
  status = SliceNode(input, output, /*starts=*/{mlir::ShapedType::kDynamic},
                     /*limits=*/{2}, /*sliceStrides=*/{1},
                     /*dynamicStarts=*/{u64Start})
               .execute();
  EXPECT_EQ(status.code(), mlir::nv_tensor_ir::StatusCode::kInvalidArgument);
  EXPECT_NE(status.message().find(
                std::to_string(std::numeric_limits<uint64_t>::max())),
            std::string::npos);
}

TEST(SliceNodeValidationTest, RejectsUnallocatedDynamicStart) {
  auto input = makeTensor("input", {5});
  // A one-element start without storage.
  auto start = std::make_shared<SimplifiedTensor>();
  ASSERT_TRUE(start->init("start", {1}, DataType::INT64));
  auto output = makeTensor("output", {2});
  ASSERT_NE(input, nullptr);
  ASSERT_NE(output, nullptr);
  Status status =
      SliceNode(input, output, /*starts=*/{mlir::ShapedType::kDynamic},
                /*limits=*/{2}, /*sliceStrides=*/{1},
                /*dynamicStarts=*/{start})
          .execute();
  EXPECT_FALSE(status.ok());
}

TEST(ConstantNodeTest, RejectsDoublesPastTheLargest64BitInteger) {
  // The largest 64-bit integers round up to 2^63 and 2^64 as doubles, which
  // are out of range.
  auto output = makeTensor("output", {1}, DataType::INT64);
  auto unsignedOutput = makeTensor("unsigned", {1}, DataType::UINT64);
  ASSERT_NE(output, nullptr);
  ASSERT_NE(unsignedOutput, nullptr);
  EXPECT_FALSE(ConstantNode(output, std::ldexp(1.0, 63)).execute().ok());
  EXPECT_FALSE(
      ConstantNode(unsignedOutput, std::ldexp(1.0, 64)).execute().ok());

  // The largest doubles below them convert exactly.
  const double belowSigned = std::nextafter(std::ldexp(1.0, 63), 0.0);
  Status status = ConstantNode(output, belowSigned).execute();
  ASSERT_TRUE(status.ok()) << status.message();
  EXPECT_EQ(output->hostElement<int64_t>(0), static_cast<int64_t>(belowSigned));
  const double belowUnsigned = std::nextafter(std::ldexp(1.0, 64), 0.0);
  status = ConstantNode(unsignedOutput, belowUnsigned).execute();
  ASSERT_TRUE(status.ok()) << status.message();
  EXPECT_EQ(unsignedOutput->hostElement<uint64_t>(0),
            static_cast<uint64_t>(belowUnsigned));
}

TEST(ConstantNodeTest, KeepsInt64ConstantsExact) {
  auto output = makeTensor("output", {2}, DataType::INT64);
  ASSERT_NE(output, nullptr);
  Status status =
      ConstantNode(output, llvm::APInt(64, 9007199254740993ULL)).execute();
  ASSERT_TRUE(status.ok()) << status.message();
  EXPECT_EQ(output->hostElement<int64_t>(0), int64_t{9007199254740993});
  EXPECT_EQ(output->hostElement<int64_t>(1), int64_t{9007199254740993});

  auto unsignedOutput = makeTensor("unsigned", {1}, DataType::UINT64);
  ASSERT_NE(unsignedOutput, nullptr);
  status = ConstantNode(unsignedOutput, llvm::APInt::getMaxValue(64)).execute();
  ASSERT_TRUE(status.ok()) << status.message();
  EXPECT_EQ(unsignedOutput->hostElement<uint64_t>(0),
            std::numeric_limits<uint64_t>::max());

  // A value that does not fit the element type is rejected during validation.
  auto narrow = makeTensor("narrow", {1}, DataType::INT8);
  ASSERT_NE(narrow, nullptr);
  EXPECT_FALSE(ConstantNode(narrow, llvm::APInt(64, 300)).validate().ok());

  // Exact APInt constants are rejected for non-integer tensors without writing
  // to the output buffer.
  auto f32 = makeTensor("f32", {1}, DataType::FLOAT32);
  auto boolean = makeTensor("bool", {1}, DataType::BOOL);
  ASSERT_NE(f32, nullptr);
  ASSERT_NE(boolean, nullptr);
  f32->hostElement<float>(0) = 7.5f;
  EXPECT_FALSE(ConstantNode(f32, llvm::APInt(64, 42)).execute().ok());
  EXPECT_EQ(f32->hostElement<float>(0), 7.5f);
  EXPECT_FALSE(ConstantNode(boolean, llvm::APInt(1, 1)).validate().ok());

  // Truncation toward zero is symmetric at both ends of narrow integer types.
  ASSERT_TRUE(ConstantNode(narrow, 127.9).execute().ok());
  EXPECT_EQ(narrow->hostElement<int8_t>(0), 127);
  ASSERT_TRUE(ConstantNode(narrow, -128.9).execute().ok());
  EXPECT_EQ(narrow->hostElement<int8_t>(0), -128);
  EXPECT_FALSE(ConstantNode(narrow, 128.0).validate().ok());
  EXPECT_FALSE(ConstantNode(narrow, -129.0).validate().ok());
}

TEST(ReferenceGraphTest, KeepsInt64ConstantsExact) {
  const char *source = R"MLIR(
    nv_tensor_ir.graph @large_constant() -> tensor<2xsi64> {
      %0 = constant dense<9007199254740993> : tensor<2xsi64>
      results %0 : tensor<2xsi64>
    }
  )MLIR";
  mlir::MLIRContext context;
  context.getOrLoadDialect<mlir::nv_tensor_ir::TensorIRDialect>();
  auto module = mlir::parseSourceString<mlir::ModuleOp>(source, &context);
  ASSERT_TRUE(module);
  ReferenceGraph graph;
  Status status = graph.buildFromMLIR(*module);
  ASSERT_TRUE(status.ok()) << status.message();
  status = graph.execute();
  ASSERT_TRUE(status.ok()) << status.message();
  auto output = graph.getOutputTensors().front();
  EXPECT_EQ(output->hostElement<int64_t>(0), int64_t{9007199254740993});
  EXPECT_EQ(output->hostElement<int64_t>(1), int64_t{9007199254740993});
}

TEST(ToIndexNodeTest, ConvertsTheElementByValue) {
  struct Case {
    DataType type;
    double value;
    int64_t expected;
  };
  // Signed elements are sign-extended, unsigned ones zero-extended.
  const Case cases[] = {{DataType::INT8, -3.0, -3},
                        {DataType::UINT8, 255.0, 255},
                        {DataType::INT16, -300.0, -300},
                        {DataType::UINT16, 65535.0, 65535},
                        {DataType::UINT32, 4294967295.0, 4294967295},
                        {DataType::INT32, 17.0, 17}};
  for (const Case &test : cases) {
    SCOPED_TRACE(test.value);
    auto input = makeTensor("input", {1, 1}, test.type);
    auto output = makeTensor("output", {1}, DataType::INT64);
    ASSERT_NE(input, nullptr);
    ASSERT_NE(output, nullptr);
    writeValue(input, 0, test.value);
    Status status = ToIndexNode(input, output).execute();
    ASSERT_TRUE(status.ok()) << status.message();
    EXPECT_EQ(output->hostElement<int64_t>(0), test.expected);
  }

  // Rank-0 and 64-bit integer tensors convert by value, preserving 64-bit
  // two's complement bit patterns for UINT64.
  auto rankZero = makeTensor("rankZero", {}, DataType::INT64);
  auto u64Input = makeTensor("u64Input", {1}, DataType::UINT64);
  auto output = makeTensor("output", {1}, DataType::INT64);
  ASSERT_NE(rankZero, nullptr);
  ASSERT_NE(u64Input, nullptr);
  ASSERT_NE(output, nullptr);
  rankZero->hostElement<int64_t>(0) = int64_t{-9007199254740993};
  ASSERT_TRUE(ToIndexNode(rankZero, output).execute().ok());
  EXPECT_EQ(output->hostElement<int64_t>(0), int64_t{-9007199254740993});

  u64Input->hostElement<uint64_t>(0) = std::numeric_limits<uint64_t>::max();
  ASSERT_TRUE(ToIndexNode(u64Input, output).execute().ok());
  EXPECT_EQ(output->hostElement<int64_t>(0), -1);
}

// The reference builds to_index for every integer width the op accepts,
// including 16 bits.
TEST(ReferenceGraphTest, BuildsToIndexOf16BitIntegers) {
  const char *source = R"MLIR(
    nv_tensor_ir.graph @rows(%table: tensor<8x4xf32>, %a: tensor<1xsi16>,
                             %b: tensor<1xui16>) -> (tensor<1x4xf32>, tensor<1x4xf32>) {
      %i = to_index %a : tensor<1xsi16>
      %j = to_index %b : tensor<1xui16>
      %0 = slice %table starts = [%i, 0] limits = [1, 4] strides = [1, 1]
          : tensor<8x4xf32> -> tensor<1x4xf32>
      %1 = slice %table starts = [%j, 0] limits = [1, 4] strides = [1, 1]
          : tensor<8x4xf32> -> tensor<1x4xf32>
      results %0, %1 : tensor<1x4xf32>, tensor<1x4xf32>
    }
  )MLIR";
  mlir::MLIRContext context;
  context.getOrLoadDialect<mlir::nv_tensor_ir::TensorIRDialect>();
  auto module = mlir::parseSourceString<mlir::ModuleOp>(source, &context);
  ASSERT_TRUE(module);
  ReferenceGraph graph;
  Status status = graph.buildFromMLIR(*module);
  ASSERT_TRUE(status.ok()) << status.message();
  ASSERT_EQ(graph.getInputTensors().size(), 3u);
  fillContiguous(graph.getInputTensors()[0], 0.0f);
  graph.getInputTensors()[1]->hostElement<int16_t>(0) = 2;
  graph.getInputTensors()[2]->hostElement<uint16_t>(0) = 5;
  status = graph.execute();
  ASSERT_TRUE(status.ok()) << status.message();
  expectFloatData(graph.getOutputTensors()[0], {8.0f, 9.0f, 10.0f, 11.0f});
  expectFloatData(graph.getOutputTensors()[1], {20.0f, 21.0f, 22.0f, 23.0f});
}

TEST(ToIndexNodeTest, RejectsMultipleElementsAndNonIntegerTypes) {
  auto input = makeTensor("input", {2}, DataType::INT32);
  auto output = makeTensor("output", {1}, DataType::INT64);
  ASSERT_NE(input, nullptr);
  ASSERT_NE(output, nullptr);
  EXPECT_FALSE(ToIndexNode(input, output).validate().ok());

  for (DataType badInput : {DataType::FLOAT32, DataType::BOOL}) {
    auto nonInt = makeTensor("nonInt", {1}, badInput);
    ASSERT_NE(nonInt, nullptr);
    EXPECT_FALSE(ToIndexNode(nonInt, output).validate().ok());
  }
  auto validInput = makeTensor("validInput", {1}, DataType::INT32);
  auto badOutput = makeTensor("badOutput", {1}, DataType::INT32);
  ASSERT_NE(validInput, nullptr);
  ASSERT_NE(badOutput, nullptr);
  EXPECT_FALSE(ToIndexNode(validInput, badOutput).validate().ok());
}

TEST(FromIndexNodeTest, ConvertsInt64IndexToIntegerTensors) {
  auto input = makeTensor("input", {1}, DataType::INT64);
  auto s32Out = makeTensor("s32Out", {}, DataType::INT32);
  auto u64Out = makeTensor("u64Out", {1, 1}, DataType::UINT64);
  ASSERT_NE(input, nullptr);
  ASSERT_NE(s32Out, nullptr);
  ASSERT_NE(u64Out, nullptr);

  input->hostElement<int64_t>(0) = -7;
  ASSERT_TRUE(FromIndexNode(input, s32Out).execute().ok());
  EXPECT_EQ(s32Out->hostElement<int32_t>({}), -7);

  input->hostElement<int64_t>(0) = (int64_t{1} << 55) + 12345;
  ASSERT_TRUE(FromIndexNode(input, u64Out).execute().ok());
  EXPECT_EQ(u64Out->hostElement<uint64_t>({0, 0}),
            static_cast<uint64_t>((int64_t{1} << 55) + 12345));
}

TEST(FromIndexNodeTest, RejectsInvalidShapesAndTypes) {
  auto validInput = makeTensor("input", {1}, DataType::INT64);
  auto twoElemOut = makeTensor("twoElemOut", {2}, DataType::INT32);
  ASSERT_NE(validInput, nullptr);
  ASSERT_NE(twoElemOut, nullptr);
  EXPECT_FALSE(FromIndexNode(validInput, twoElemOut).validate().ok());

  for (DataType badOut : {DataType::FLOAT32, DataType::BOOL}) {
    auto nonInt = makeTensor("nonInt", {1}, badOut);
    ASSERT_NE(nonInt, nullptr);
    EXPECT_FALSE(FromIndexNode(validInput, nonInt).validate().ok());
  }
  auto badInput = makeTensor("badInput", {1}, DataType::INT32);
  auto validOut = makeTensor("validOut", {1}, DataType::INT32);
  ASSERT_NE(badInput, nullptr);
  ASSERT_NE(validOut, nullptr);
  EXPECT_FALSE(FromIndexNode(badInput, validOut).validate().ok());
}

TEST(ReferenceGraphTest, BuildsFromIndex) {
  const char *source = R"MLIR(
    nv_tensor_ir.graph @from_idx(%a: tensor<1xsi32>) -> (tensor<si64>, tensor<1xui16>) {
      %i = to_index %a : tensor<1xsi32>
      %s = from_index %i : tensor<si64>
      %u = from_index %i : tensor<1xui16>
      results %s, %u : tensor<si64>, tensor<1xui16>
    }
  )MLIR";
  mlir::MLIRContext context;
  context.getOrLoadDialect<mlir::nv_tensor_ir::TensorIRDialect>();
  auto module = mlir::parseSourceString<mlir::ModuleOp>(source, &context);
  ASSERT_TRUE(module);
  ReferenceGraph graph;
  Status status = graph.buildFromMLIR(*module);
  ASSERT_TRUE(status.ok()) << status.message();
  graph.getInputTensors()[0]->hostElement<int32_t>(0) = 42;
  status = graph.execute();
  ASSERT_TRUE(status.ok()) << status.message();
  EXPECT_EQ(graph.getOutputTensors()[0]->hostElement<int64_t>({}), 42);
  EXPECT_EQ(graph.getOutputTensors()[1]->hostElement<uint16_t>(0), 42u);
}

TEST(UpdateSliceNodeTest, ClampsStartsSoThatTheWindowFits) {
  struct Case {
    double start;
    int64_t clamped;
  };
  // A negative start becomes 0, and a start past the end the extent of the
  // dest minus that of the update.
  const Case cases[] = {{1.0, 1}, {-3.0, 0}, {7.0, 2}};
  for (const Case &test : cases) {
    SCOPED_TRACE(test.start);
    auto dest = makeTensor("dest", {4, 3});
    auto update = makeTensor("update", {2, 3});
    auto start = makeTensor("start", {}, DataType::INT32);
    auto output = makeTensor("output", {4, 3});
    ASSERT_NE(dest, nullptr);
    ASSERT_NE(update, nullptr);
    ASSERT_NE(start, nullptr);
    ASSERT_NE(output, nullptr);
    fillContiguous(dest, 0.0f);
    fillContiguous(update, 100.0f);
    writeValue(start, 0, test.start);

    Status status = UpdateSliceNode(dest, update, output,
                                    /*starts=*/{mlir::ShapedType::kDynamic, 0},
                                    /*dynamicStarts=*/{start})
                        .execute();
    ASSERT_TRUE(status.ok()) << status.message();
    std::vector<float> expected = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    for (int64_t row = 0; row < 2; ++row) {
      for (int64_t col = 0; col < 3; ++col) {
        expected[(test.clamped + row) * 3 + col] = 100.0f + row * 3 + col;
      }
    }
    expectFloatData(output, expected);
  }

  // Signed and unsigned 64-bit dynamic starts clamp at the extremes without
  // wrapping huge UINT64 values negative.
  auto dest = makeTensor("dest", {4, 3});
  auto update = makeTensor("update", {2, 3});
  auto i64Start = makeTensor("i64Start", {1}, DataType::INT64);
  auto u64Start = makeTensor("u64Start", {1}, DataType::UINT64);
  auto output = makeTensor("output", {4, 3});
  ASSERT_NE(dest, nullptr);
  ASSERT_NE(update, nullptr);
  ASSERT_NE(i64Start, nullptr);
  ASSERT_NE(u64Start, nullptr);
  ASSERT_NE(output, nullptr);
  fillContiguous(dest, 0.0f);
  fillContiguous(update, 100.0f);

  i64Start->hostElement<int64_t>(0) = std::numeric_limits<int64_t>::min();
  ASSERT_TRUE(UpdateSliceNode(dest, update, output,
                              /*starts=*/{mlir::ShapedType::kDynamic, 0},
                              /*dynamicStarts=*/{i64Start})
                  .execute()
                  .ok());
  expectFloatData(output, {100, 101, 102, 103, 104, 105, 6, 7, 8, 9, 10, 11});

  i64Start->hostElement<int64_t>(0) = std::numeric_limits<int64_t>::max();
  ASSERT_TRUE(UpdateSliceNode(dest, update, output,
                              /*starts=*/{mlir::ShapedType::kDynamic, 0},
                              /*dynamicStarts=*/{i64Start})
                  .execute()
                  .ok());
  expectFloatData(output, {0, 1, 2, 3, 4, 5, 100, 101, 102, 103, 104, 105});

  for (uint64_t highUnsigned :
       {uint64_t{1} << 63, std::numeric_limits<uint64_t>::max()}) {
    SCOPED_TRACE(highUnsigned);
    u64Start->hostElement<uint64_t>(0) = highUnsigned;
    ASSERT_TRUE(UpdateSliceNode(dest, update, output,
                                /*starts=*/{mlir::ShapedType::kDynamic, 0},
                                /*dynamicStarts=*/{u64Start})
                    .execute()
                    .ok());
    expectFloatData(output, {0, 1, 2, 3, 4, 5, 100, 101, 102, 103, 104, 105});
  }

  // Rank-0 and out-of-bounds static starts clamp to fit.
  auto rankZeroDest = makeTensor("rankZeroDest", {});
  auto rankZeroUpdate = makeTensor("rankZeroUpdate", {});
  auto rankZeroOut = makeTensor("rankZeroOut", {});
  ASSERT_NE(rankZeroDest, nullptr);
  ASSERT_NE(rankZeroUpdate, nullptr);
  ASSERT_NE(rankZeroOut, nullptr);
  rankZeroDest->hostElement<float>(0) = 1.0f;
  rankZeroUpdate->hostElement<float>(0) = 9.0f;
  ASSERT_TRUE(
      UpdateSliceNode(rankZeroDest, rankZeroUpdate, rankZeroOut, /*starts=*/{})
          .execute()
          .ok());
  EXPECT_EQ(rankZeroOut->hostElement<float>(0), 9.0f);

  ASSERT_TRUE(
      UpdateSliceNode(dest, update, output, /*starts=*/{10, 0}).execute().ok());
  expectFloatData(output, {0, 1, 2, 3, 4, 5, 100, 101, 102, 103, 104, 105});
}

TEST(UpdateSliceNodeValidationTest, RejectsAnUpdateLargerThanTheDest) {
  auto dest = makeTensor("dest", {2, 3});
  auto update = makeTensor("update", {3, 3});
  auto output = makeTensor("output", {2, 3});
  ASSERT_NE(dest, nullptr);
  ASSERT_NE(update, nullptr);
  ASSERT_NE(output, nullptr);
  EXPECT_FALSE(
      UpdateSliceNode(dest, update, output, /*starts=*/{0, 0}).validate().ok());
}

TEST(UpdateSliceNodeValidationTest,
     RejectsNegativeStaticStartsAndInvalidDynamicStarts) {
  auto dest = makeTensor("dest", {4, 3});
  auto update = makeTensor("update", {1, 3});
  auto output = makeTensor("output", {4, 3});
  ASSERT_NE(dest, nullptr);
  ASSERT_NE(update, nullptr);
  ASSERT_NE(output, nullptr);

  EXPECT_FALSE(UpdateSliceNode(dest, update, output, /*starts=*/{-1, 0})
                   .validate()
                   .ok());
  EXPECT_FALSE(UpdateSliceNode(dest, update, output,
                               /*starts=*/{mlir::ShapedType::kDynamic, 0})
                   .validate()
                   .ok());

  auto twoElements = makeTensor("twoElements", {2}, DataType::INT32);
  ASSERT_NE(twoElements, nullptr);
  EXPECT_FALSE(UpdateSliceNode(dest, update, output,
                               /*starts=*/{mlir::ShapedType::kDynamic, 0},
                               /*dynamicStarts=*/{twoElements})
                   .validate()
                   .ok());

  for (DataType badType : {DataType::FLOAT32, DataType::BOOL}) {
    auto badStart = makeTensor("badStart", {1}, badType);
    ASSERT_NE(badStart, nullptr);
    EXPECT_FALSE(UpdateSliceNode(dest, update, output,
                                 /*starts=*/{mlir::ShapedType::kDynamic, 0},
                                 /*dynamicStarts=*/{badStart})
                     .validate()
                     .ok());
  }
}

TEST(UpdateSliceNodeValidationTest, RejectsUnallocatedDynamicStart) {
  auto dest = makeTensor("dest", {4, 3});
  auto update = makeTensor("update", {1, 3});
  auto output = makeTensor("output", {4, 3});
  ASSERT_NE(dest, nullptr);
  ASSERT_NE(update, nullptr);
  ASSERT_NE(output, nullptr);
  // A one-element start without storage.
  auto start = std::make_shared<SimplifiedTensor>();
  ASSERT_TRUE(start->init("start", {1}, DataType::INT32));
  Status status = UpdateSliceNode(dest, update, output,
                                  /*starts=*/{mlir::ShapedType::kDynamic, 0},
                                  /*dynamicStarts=*/{start})
                      .execute();
  EXPECT_FALSE(status.ok());
}

// A dynamic start that is an index argument of the graph is an input of the
// reference graph, and the window is clamped to fit.
TEST(ReferenceGraphTest, WritesUpdateSliceAtIndexArgument) {
  const char *source = R"MLIR(
    nv_tensor_ir.graph @write_row(%dest: tensor<4x3xf32>, %update: tensor<1x3xf32>,
                                  %row: index) -> tensor<4x3xf32> {
      %0 = update_slice %dest, %update starts = [%row, 0]
          : tensor<4x3xf32>, tensor<1x3xf32> -> tensor<4x3xf32>
      results %0 : tensor<4x3xf32>
    }
  )MLIR";
  mlir::MLIRContext context;
  context.getOrLoadDialect<mlir::nv_tensor_ir::TensorIRDialect>();
  auto module = mlir::parseSourceString<mlir::ModuleOp>(source, &context);
  ASSERT_TRUE(module);
  ReferenceGraph graph;
  Status status = graph.buildFromMLIR(*module);
  ASSERT_TRUE(status.ok()) << status.message();
  ASSERT_EQ(graph.getInputTensors().size(), 3u);
  auto dest = graph.getInputTensors()[0];
  auto update = graph.getInputTensors()[1];
  auto row = graph.getInputTensors()[2];
  EXPECT_EQ(row->getDataType(), DataType::INT64);
  fillContiguous(dest, 0.0f);
  fillContiguous(update, 100.0f);

  row->hostElement<int64_t>(0) = 2;
  status = graph.execute();
  ASSERT_TRUE(status.ok()) << status.message();
  expectFloatData(graph.getOutputTensors().front(),
                  {0, 1, 2, 3, 4, 5, 100, 101, 102, 9, 10, 11});

  // A start past the end is clamped to the last row.
  row->hostElement<int64_t>(0) = 10;
  status = graph.execute();
  ASSERT_TRUE(status.ok()) << status.message();
  expectFloatData(graph.getOutputTensors().front(),
                  {0, 1, 2, 3, 4, 5, 6, 7, 8, 100, 101, 102});
}

TEST(ReferenceGraphTest, WritesUpdateSliceThroughToIndexAndStridedStorage) {
  const char *source = R"MLIR(
    nv_tensor_ir.graph @strided_update_slice(
        %dest: tensor<3x3xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [7, 2]>},
        %update: tensor<2x2xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [5, 2]>},
        %row: tensor<si32>,
        %col: tensor<1xui16>
    ) -> (tensor<3x3xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) {
      %r = to_index %row : tensor<si32>
      %c = to_index %col : tensor<1xui16>
      %out = update_slice %dest, %update starts = [%r, %c]
          : tensor<3x3xf32>, tensor<2x2xf32> -> tensor<3x3xf32>
      results %out : tensor<3x3xf32>
    }
  )MLIR";
  mlir::MLIRContext context;
  context.getOrLoadDialect<mlir::nv_tensor_ir::TensorIRDialect>();
  auto module = mlir::parseSourceString<mlir::ModuleOp>(source, &context);
  ASSERT_TRUE(module);
  ReferenceGraph graph;
  Status status = graph.buildFromMLIR(*module);
  ASSERT_TRUE(status.ok()) << status.message();
  ASSERT_EQ(graph.getInputTensors().size(), 4u);
  auto dest = graph.getInputTensors()[0];
  auto update = graph.getInputTensors()[1];
  auto row = graph.getInputTensors()[2];
  auto col = graph.getInputTensors()[3];
  auto output = graph.getOutputTensors().front();
  ASSERT_EQ(output->getSizeInBytes(),
            std::optional<size_t>(11 * sizeof(float)));
  std::fill_n(hostDataFloat(output), 11, -7.0f);

  for (int64_t r = 0; r < 3; ++r) {
    for (int64_t c = 0; c < 3; ++c) {
      dest->hostElement<float>({r, c}) = static_cast<float>(r * 10 + c);
    }
  }
  for (int64_t r = 0; r < 2; ++r) {
    for (int64_t c = 0; c < 2; ++c) {
      update->hostElement<float>({r, c}) = static_cast<float>(100 + r * 2 + c);
    }
  }
  // Negative signed row clamps to 0; large unsigned col clamps to 3 - 2 = 1.
  row->hostElement<int32_t>(0) = -4;
  col->hostElement<uint16_t>(0) = 99;
  status = graph.execute();
  ASSERT_TRUE(status.ok()) << status.message();
  const float expectedLogical[] = {0, 100, 101, 10, 102, 103, 20, 21, 22};
  for (int64_t i = 0; i < 9; ++i) {
    EXPECT_EQ(output->hostElement<float>(i), expectedLogical[i]) << "idx " << i;
  }
  // Padding slots at storage offsets 3 and 7 remain untouched.
  EXPECT_EQ(hostDataFloat(output)[3], -7.0f);
  EXPECT_EQ(hostDataFloat(output)[7], -7.0f);
}

TEST(ScatterNodeTest, DrawsDisjointRandomWindowsAlongEveryDimension) {
  // Four 2x2 windows fit a 4x4 destination only when they are placed along
  // both scattered dimensions.
  auto dest = makeTensor("dest", {4, 4});
  auto indices = makeTensor("indices", {4, 2}, DataType::INT32);
  auto updates = makeTensor("updates", {4, 2, 2});
  auto output = makeTensor("output", {4, 4});
  ASSERT_NE(output, nullptr);
  fillContiguous(dest, 0.0f);
  fillContiguous(updates, 100.0f);
  std::mt19937 gen(0);
  ScatterNode node(dest, indices, updates, output, /*dims=*/{0, 1},
                   ScatterCombiner::Replace, ScatterMode::Unchecked,
                   /*unique=*/true);
  Status status = placeRandomWindowsFor(node, indices, gen);
  ASSERT_TRUE(status.ok()) << status.message();
  status = node.execute();
  EXPECT_TRUE(status.ok()) << status.message();
}

TEST(ScatterNodeTest, DrawsOverlappingRandomWindowsToAdd) {
  // Three windows of one element fit a two-element destination only if they
  // may overlap, which a non-unique scatter that adds allows.
  auto dest = makeTensor("dest", {2});
  auto indices = makeTensor("indices", {3, 1}, DataType::INT32);
  auto updates = makeTensor("updates", {3, 1});
  auto output = makeTensor("output", {2});
  ASSERT_NE(output, nullptr);
  fillContiguous(dest, 0.0f);
  fillContiguous(updates, 1.0f);
  std::mt19937 gen(0);
  ScatterNode node(dest, indices, updates, output, /*dims=*/{0},
                   ScatterCombiner::Add, ScatterMode::Clamp,
                   /*unique=*/false);
  Status status = placeRandomWindowsFor(node, indices, gen);
  ASSERT_TRUE(status.ok()) << status.message();
  status = node.execute();
  EXPECT_TRUE(status.ok()) << status.message();

  // Replaced values of overlapping windows are unspecified, so a scatter
  // that replaces still needs disjoint windows.
  ScatterNode replace(dest, indices, updates, output, /*dims=*/{0},
                      ScatterCombiner::Replace, ScatterMode::Clamp,
                      /*unique=*/false);
  EXPECT_FALSE(placeRandomWindowsFor(replace, indices, gen).ok());
}

TEST(ScatterNodeTest, LeavesNoRoomForTheSkippedWindow) {
  // Only one window of two elements fits a two-element destination; the
  // second starts past the end and is skipped.
  auto dest = makeTensor("dest", {2});
  auto indices = makeTensor("indices", {2, 1}, DataType::INT32);
  auto updates = makeTensor("updates", {2, 2});
  auto output = makeTensor("output", {2});
  ASSERT_NE(output, nullptr);
  fillContiguous(dest, 0.0f);
  fillContiguous(updates, 10.0f);
  std::mt19937 gen(0);
  ScatterNode node(dest, indices, updates, output, /*dims=*/{0},
                   ScatterCombiner::Replace, ScatterMode::Skip,
                   /*unique=*/true);
  Status status = placeRandomWindowsFor(node, indices, gen);
  ASSERT_TRUE(status.ok()) << status.message();
  EXPECT_EQ(hostDataI32(indices)[0], 0);
  EXPECT_EQ(hostDataI32(indices)[1], 1);
  status = node.execute();
  ASSERT_TRUE(status.ok()) << status.message();
  expectFloatData(output, {10.0f, 11.0f});
}

TEST(ScatterNodeTest, ClampsHugeUnsignedStartsToTheLastStart) {
  // A start above the largest int64_t clamps to the last start instead of
  // wrapping to a negative start that clamps to 0.
  auto dest = makeTensor("dest", {4, 1});
  auto indices = makeTensor("indices", {1, 1}, DataType::UINT64);
  auto updates = makeTensor("updates", {1, 1, 1});
  auto output = makeTensor("output", {4, 1});
  ASSERT_NE(output, nullptr);
  fillContiguous(dest, 0.0f);
  hostDataFloat(updates)[0] = 100.0f;
  indices->hostElement<uint64_t>(0) = std::numeric_limits<uint64_t>::max();
  Status status = ScatterNode(dest, indices, updates, output, /*dims=*/{0},
                              ScatterCombiner::Replace, ScatterMode::Clamp,
                              /*unique=*/false)
                      .execute();
  ASSERT_TRUE(status.ok()) << status.message();
  EXPECT_EQ(hostDataFloat(output)[0], 0.0f);
  EXPECT_EQ(hostDataFloat(output)[3], 100.0f);
}

TEST(ReferenceGraphTest, SlicesPaddedStorageWithNonUnitSteps) {
  const char *source = R"MLIR(
    nv_tensor_ir.graph @strided_slice(
        %input: tensor<4x5xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [13, 2]>}
    ) -> (tensor<2x2xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 4]>}) {
      %s = slice %input starts = [1, 1] limits = [4, 5] strides = [2, 3]
          : tensor<4x5xf32> -> tensor<2x2xf32>
      results %s : tensor<2x2xf32>
    }
  )MLIR";
  mlir::MLIRContext context;
  context.getOrLoadDialect<mlir::nv_tensor_ir::TensorIRDialect>();
  auto module = mlir::parseSourceString<mlir::ModuleOp>(source, &context);
  ASSERT_TRUE(module);
  ReferenceGraph graph;
  Status status = graph.buildFromMLIR(*module);
  ASSERT_TRUE(status.ok()) << status.message();
  ASSERT_EQ(graph.getInputTensors().size(), 1u);
  ASSERT_EQ(graph.getOutputTensors().size(), 1u);
  auto input = graph.getInputTensors().front();
  auto output = graph.getOutputTensors().front();
  // Input's last offset is 3*13+4*2=47; output's is 1+4=5.
  ASSERT_EQ(input->getSizeInBytes(), std::optional<size_t>(48 * sizeof(float)));
  ASSERT_EQ(output->getSizeInBytes(), std::optional<size_t>(6 * sizeof(float)));
  float *inputData = hostDataFloat(input);
  float *outputData = hostDataFloat(output);
  std::fill_n(inputData, 48, -99.0f);
  std::fill_n(outputData, 6, -7.0f);
  for (int64_t row = 0; row < 4; ++row) {
    for (int64_t col = 0; col < 5; ++col) {
      inputData[row * 13 + col * 2] = 10 * row + col;
    }
  }

  status = graph.execute();
  ASSERT_TRUE(status.ok()) << status.message();

  // Select coordinates (1,1), (1,4), (3,1), (3,4), at input offsets
  // 15, 21, 41, 47. Output offsets 0, 4, 1, 5 preserve its padding.
  const float expectedStorage[] = {11.0f, 31.0f, -7.0f, -7.0f, 14.0f, 34.0f};
  for (int i = 0; i < 6; ++i) {
    EXPECT_EQ(outputData[i], expectedStorage[i]) << "storage offset " << i;
  }
  const int64_t expectedOffsets[] = {0, 4, 1, 5};
  const float expectedValues[] = {11.0f, 14.0f, 31.0f, 34.0f};
  for (int64_t i = 0; i < 4; ++i) {
    EXPECT_EQ(output->getStorageIndex(i), expectedOffsets[i]);
    EXPECT_EQ(output->hostElement<float>(i), expectedValues[i]);
  }
}

// Random indices that feed an unchecked gather are redrawn inside the source,
// so the reference can execute the graph.
TEST(ReferenceGraphTest, DrawsRandomGatherIndicesInRange) {
  expectRandomIndicesIn(R"MLIR(
    nv_tensor_ir.graph @gather_rows(%table: tensor<6x4xf32>, %idx: tensor<64x1xsi32>)
        -> tensor<64x1x4xf32> {
      %rows = gather %table[%idx] dims = [0] mode = unchecked
          : tensor<6x4xf32>, tensor<64x1xsi32> -> tensor<64x1x4xf32>
      results %rows : tensor<64x1x4xf32>
    }
  )MLIR",
                        /*indexInput=*/1, /*low=*/0, /*high=*/5);
}

// Each start component of an unchecked gather is drawn so that the window
// fits along its dimension, and the batches of a gather are interpreted.
TEST(ReferenceGraphTest, DrawsRandomGatherStartsPerComponent) {
  const char *source = R"MLIR(
    nv_tensor_ir.graph @windows(%table: tensor<2x6x10xf32>,
                                %idx: tensor<2x32x2xsi32>)
        -> tensor<2x32x2x3xf32> {
      %windows = gather %table[%idx] dims = [2, 1] batch_dims = 1
          mode = unchecked
          : tensor<2x6x10xf32>, tensor<2x32x2xsi32> -> tensor<2x32x2x3xf32>
      results %windows : tensor<2x32x2x3xf32>
    }
  )MLIR";
  mlir::MLIRContext context;
  context.getOrLoadDialect<mlir::nv_tensor_ir::TensorIRDialect>();
  auto module = mlir::parseSourceString<mlir::ModuleOp>(source, &context);
  ASSERT_TRUE(module);
  ReferenceGraph graph;
  Status status = graph.buildFromMLIR(*module);
  ASSERT_TRUE(status.ok()) << status.message();
  status = graph.fillInputTensorsRandom(-1000.0f, 1000.0f, /*seed=*/0);
  ASSERT_TRUE(status.ok()) << status.message();
  auto indices = graph.getInputTensors()[1];
  // Component 0 indexes the 10 columns with windows of 3, component 1 the 6
  // rows with windows of 2.
  const int32_t highs[] = {7, 4};
  for (int64_t i = 0; i < indices->getTotalElements(); ++i) {
    int32_t start = indices->hostElement<int32_t>(i);
    EXPECT_GE(start, 0);
    EXPECT_LE(start, highs[i % 2]);
  }
  status = graph.execute();
  EXPECT_TRUE(status.ok()) << status.message();
}

/// Fills the inputs of the graph \p source with random values, expects the
/// starts of its index input \p indexInput to be among \p starts, and
/// executes the graph.
static void expectRandomStartsIn(const char *source, size_t indexInput,
                                 llvm::ArrayRef<int32_t> starts) {
  mlir::MLIRContext context;
  context.getOrLoadDialect<mlir::nv_tensor_ir::TensorIRDialect>();
  auto module = mlir::parseSourceString<mlir::ModuleOp>(source, &context);
  ASSERT_TRUE(module);
  ReferenceGraph graph;
  Status status = graph.buildFromMLIR(*module);
  ASSERT_TRUE(status.ok()) << status.message();
  status = graph.fillInputTensorsRandom(-1000.0f, 1000.0f, /*seed=*/0);
  ASSERT_TRUE(status.ok()) << status.message();
  auto indices = graph.getInputTensors()[indexInput];
  for (int64_t i = 0; i < indices->getTotalElements(); ++i) {
    EXPECT_TRUE(llvm::is_contained(starts, indices->hostElement<int32_t>(i)))
        << indices->hostElement<int32_t>(i);
  }
  status = graph.execute();
  EXPECT_TRUE(status.ok()) << status.message();
}

// Random starts that feed a unique scatter are redrawn so that the windows
// fit and do not overlap, which the reference checks when it executes.
TEST(ReferenceGraphTest, DrawsDisjointRandomScatterWindows) {
  expectRandomStartsIn(R"MLIR(
    nv_tensor_ir.graph @scatter_rows(%table: tensor<16x4xf32>, %idx: tensor<4x1xsi32>,
                                     %rows: tensor<4x2x4xf32>) -> tensor<16x4xf32> {
      %0 = scatter %table[%idx], %rows dims = [0] mode = unchecked unique
          : tensor<16x4xf32>, tensor<4x1xsi32>, tensor<4x2x4xf32> -> tensor<16x4xf32>
      results %0 : tensor<16x4xf32>
    }
  )MLIR",
                       /*indexInput=*/1, {0, 2, 4, 6, 8, 10, 12, 14});
}

// Two scatters share their starts: a 4-row window fits an 8-row destination
// at starts 0 to 4, and a 1-row window at 0 to 7. In either order, the two
// starts are 0 and 4, which keep the 4-row windows inside and apart.
TEST(ReferenceGraphTest, DrawsSharedRandomStartsEveryScatterAccepts) {
  expectRandomStartsIn(R"MLIR(
    nv_tensor_ir.graph @shared(%dest: tensor<8x2xf32>, %idx: tensor<2x1xsi32>,
                               %wide: tensor<2x4x2xf32>, %narrow: tensor<2x1x2xf32>)
        -> (tensor<8x2xf32>, tensor<8x2xf32>) {
      %a = scatter %dest[%idx], %wide dims = [0] mode = unchecked unique
          : tensor<8x2xf32>, tensor<2x1xsi32>, tensor<2x4x2xf32> -> tensor<8x2xf32>
      %b = scatter %dest[%idx], %narrow dims = [0] mode = unchecked unique
          : tensor<8x2xf32>, tensor<2x1xsi32>, tensor<2x1x2xf32> -> tensor<8x2xf32>
      results %a, %b : tensor<8x2xf32>, tensor<8x2xf32>
    }
  )MLIR",
                       /*indexInput=*/1, {0, 4});
  expectRandomStartsIn(R"MLIR(
    nv_tensor_ir.graph @shared(%dest: tensor<8x2xf32>, %idx: tensor<2x1xsi32>,
                               %wide: tensor<2x4x2xf32>, %narrow: tensor<2x1x2xf32>)
        -> (tensor<8x2xf32>, tensor<8x2xf32>) {
      %a = scatter %dest[%idx], %narrow dims = [0] mode = unchecked unique
          : tensor<8x2xf32>, tensor<2x1xsi32>, tensor<2x1x2xf32> -> tensor<8x2xf32>
      %b = scatter %dest[%idx], %wide dims = [0] mode = unchecked unique
          : tensor<8x2xf32>, tensor<2x1xsi32>, tensor<2x4x2xf32> -> tensor<8x2xf32>
      results %a, %b : tensor<8x2xf32>, tensor<8x2xf32>
    }
  )MLIR",
                       /*indexInput=*/1, {0, 4});
}

TEST(ScatterNodeTest, WritesWithinEachBatch) {
  // A 1x2 window per batch of a 2x4x2 destination of zeros: row 1 of batch
  // 0 and row 3 of batch 1.
  auto dest = makeTensor("dest", {2, 4, 2});
  auto indices = makeTensor("indices", {2, 1, 1}, DataType::INT32);
  auto updates = makeTensor("updates", {2, 1, 1, 2});
  auto output = makeTensor("output", {2, 4, 2});
  ASSERT_NE(output, nullptr);
  std::fill_n(hostDataFloat(dest), 16, 0.0f);
  fillContiguous(updates, 10.0f);
  hostDataI32(indices)[0] = 1;
  hostDataI32(indices)[1] = 3;
  auto scatter = [&] {
    return ScatterNode({dest}, indices, {updates}, {output}, /*dims=*/{1},
                       /*batchDims=*/1, ScatterCombiner::Replace,
                       ScatterMode::Skip, /*unique=*/true)
        .execute();
  };
  Status status = scatter();
  ASSERT_TRUE(status.ok()) << status.message();
  std::vector<float> expected(16, 0.0f);
  expected[2] = 10;
  expected[3] = 11;
  expected[14] = 12;
  expected[15] = 13;
  for (int64_t i = 0; i < 16; ++i) {
    EXPECT_EQ(hostDataFloat(output)[i], expected[i]) << "element " << i;
  }

  // Windows at the same start of different batches do not overlap.
  hostDataI32(indices)[1] = 1;
  status = scatter();
  EXPECT_TRUE(status.ok()) << status.message();
}

TEST(ScatterNodeTest, MultipliesAndTakesExtremes) {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  auto dest = makeTensor("dest", {4});
  auto indices = makeTensor("indices", {4, 1}, DataType::INT32);
  auto updates = makeTensor("updates", {4, 1});
  ASSERT_NE(updates, nullptr);
  const float destValues[] = {2, 2, nan, 2};
  const int32_t starts[] = {0, 0, 2, 3};
  const float updateValues[] = {3, 5, 1, nan};
  for (int64_t i = 0; i < 4; ++i) {
    hostDataFloat(dest)[i] = destValues[i];
    hostDataI32(indices)[i] = starts[i];
    hostDataFloat(updates)[i] = updateValues[i];
  }
  // Element 0 combines 2 with 3 and 5; a NaN on either side propagates.
  const std::pair<ScatterCombiner, float> combiners[] = {
      {ScatterCombiner::Mul, 30.0f},
      {ScatterCombiner::Min, 2.0f},
      {ScatterCombiner::Max, 5.0f}};
  for (auto [combiner, first] : combiners) {
    SCOPED_TRACE(stringifyScatterCombiner(combiner).str());
    auto output = makeTensor("output", {4});
    ASSERT_NE(output, nullptr);
    Status status = ScatterNode(dest, indices, updates, output, /*dims=*/{0},
                                combiner, ScatterMode::Skip, /*unique=*/false)
                        .execute();
    ASSERT_TRUE(status.ok()) << status.message();
    EXPECT_EQ(hostDataFloat(output)[0], first);
    EXPECT_EQ(hostDataFloat(output)[1], 2.0f);
    EXPECT_TRUE(std::isnan(hostDataFloat(output)[2]));
    EXPECT_TRUE(std::isnan(hostDataFloat(output)[3]));
  }

  // Integers use their signed ordering.
  auto intDest = makeTensor("intDest", {2}, DataType::INT32);
  auto intIndices = makeTensor("intIndices", {3, 1}, DataType::INT32);
  auto intUpdates = makeTensor("intUpdates", {3, 1}, DataType::INT32);
  ASSERT_NE(intUpdates, nullptr);
  hostDataI32(intDest)[0] = 4;
  hostDataI32(intDest)[1] = -1;
  const int32_t intStarts[] = {0, 1, 1};
  const int32_t intUpdateValues[] = {-3, 7, -5};
  for (int64_t i = 0; i < 3; ++i) {
    hostDataI32(intIndices)[i] = intStarts[i];
    hostDataI32(intUpdates)[i] = intUpdateValues[i];
  }
  const std::tuple<ScatterCombiner, int32_t, int32_t> intCombiners[] = {
      {ScatterCombiner::Mul, -12, 35},
      {ScatterCombiner::Min, -3, -5},
      {ScatterCombiner::Max, 4, 7}};
  for (auto [combiner, first, second] : intCombiners) {
    SCOPED_TRACE(stringifyScatterCombiner(combiner).str());
    auto output = makeTensor("output", {2}, DataType::INT32);
    ASSERT_NE(output, nullptr);
    Status status =
        ScatterNode(intDest, intIndices, intUpdates, output, /*dims=*/{0},
                    combiner, ScatterMode::Skip, /*unique=*/false)
            .execute();
    ASSERT_TRUE(status.ok()) << status.message();
    EXPECT_EQ(hostDataI32(output)[0], first);
    EXPECT_EQ(hostDataI32(output)[1], second);
  }
}

TEST(ScatterNodeTest, WrapsIntegerAddAndMul) {
  // The largest int64_t plus 1 wraps to the smallest, and 65535 * 65535
  // wraps to 1 in 16 bits instead of overflowing a promoted int.
  auto wide = makeTensor("wide", {1}, DataType::INT64);
  auto wideIndices = makeTensor("wideIndices", {1, 1}, DataType::INT32);
  auto wideUpdates = makeTensor("wideUpdates", {1, 1}, DataType::INT64);
  auto wideOutput = makeTensor("wideOutput", {1}, DataType::INT64);
  ASSERT_NE(wideOutput, nullptr);
  wide->hostElement<int64_t>(0) = std::numeric_limits<int64_t>::max();
  hostDataI32(wideIndices)[0] = 0;
  wideUpdates->hostElement<int64_t>(0) = 1;
  Status status =
      ScatterNode(wide, wideIndices, wideUpdates, wideOutput, /*dims=*/{0},
                  ScatterCombiner::Add, ScatterMode::Skip, /*unique=*/false)
          .execute();
  ASSERT_TRUE(status.ok()) << status.message();
  EXPECT_EQ(wideOutput->hostElement<int64_t>(0),
            std::numeric_limits<int64_t>::min());

  auto narrow = makeTensor("narrow", {1}, DataType::UINT16);
  auto narrowIndices = makeTensor("narrowIndices", {1, 1}, DataType::INT32);
  auto narrowUpdates = makeTensor("narrowUpdates", {1, 1}, DataType::UINT16);
  auto narrowOutput = makeTensor("narrowOutput", {1}, DataType::UINT16);
  ASSERT_NE(narrowOutput, nullptr);
  narrow->hostElement<uint16_t>(0) = 65535;
  hostDataI32(narrowIndices)[0] = 0;
  narrowUpdates->hostElement<uint16_t>(0) = 65535;
  status = ScatterNode(narrow, narrowIndices, narrowUpdates, narrowOutput,
                       /*dims=*/{0}, ScatterCombiner::Mul, ScatterMode::Skip,
                       /*unique=*/false)
               .execute();
  ASSERT_TRUE(status.ok()) << status.message();
  EXPECT_EQ(narrowOutput->hostElement<uint16_t>(0), 1);
}

TEST(ScatterNodeTest, WritesSeveralDestinationsTogether) {
  // Two destinations of different types share the windows; the window at 5
  // is skipped in both.
  auto values = makeTensor("values", {4});
  auto counts = makeTensor("counts", {4}, DataType::INT32);
  auto indices = makeTensor("indices", {2, 1}, DataType::INT32);
  auto newValues = makeTensor("newValues", {2, 1});
  auto newCounts = makeTensor("newCounts", {2, 1}, DataType::INT32);
  auto valuesOut = makeTensor("valuesOut", {4});
  auto countsOut = makeTensor("countsOut", {4}, DataType::INT32);
  ASSERT_NE(countsOut, nullptr);
  std::fill_n(hostDataFloat(values), 4, 0.0f);
  std::fill_n(hostDataI32(counts), 4, 1);
  hostDataI32(indices)[0] = 1;
  hostDataI32(indices)[1] = 5;
  hostDataFloat(newValues)[0] = 1.5f;
  hostDataFloat(newValues)[1] = 2.5f;
  hostDataI32(newCounts)[0] = 7;
  hostDataI32(newCounts)[1] = 8;
  Status status = ScatterNode({values, counts}, indices, {newValues, newCounts},
                              {valuesOut, countsOut}, /*dims=*/{0},
                              /*batchDims=*/0, ScatterCombiner::Add,
                              ScatterMode::Skip, /*unique=*/false)
                      .execute();
  ASSERT_TRUE(status.ok()) << status.message();
  const float expectedValues[] = {0, 1.5f, 0, 0};
  const int32_t expectedCounts[] = {1, 8, 1, 1};
  for (int64_t i = 0; i < 4; ++i) {
    EXPECT_EQ(hostDataFloat(valuesOut)[i], expectedValues[i]);
    EXPECT_EQ(hostDataI32(countsOut)[i], expectedCounts[i]);
  }
}

TEST(ScatterNodeValidationTest, RejectsInvalidBatchesOperandsAndCombiners) {
  auto dest = makeTensor("dest", {2, 4});
  auto output = makeTensor("output", {2, 4});
  auto updates = makeTensor("updates", {2, 1, 1});
  auto batchIndices = makeTensor("batchIndices", {3, 1, 1}, DataType::INT32);
  auto indices = makeTensor("indices", {2, 1, 1}, DataType::INT32);
  ASSERT_NE(indices, nullptr);
  // The indices have 3 batches, the destination 2.
  EXPECT_FALSE(ScatterNode({dest}, batchIndices, {updates}, {output},
                           /*dims=*/{1}, /*batchDims=*/1,
                           ScatterCombiner::Replace, ScatterMode::Skip,
                           /*unique=*/false)
                   .validate()
                   .ok());
  // A batch dimension cannot be indexed.
  EXPECT_FALSE(ScatterNode({dest}, indices, {updates}, {output}, /*dims=*/{0},
                           /*batchDims=*/1, ScatterCombiner::Replace,
                           ScatterMode::Skip, /*unique=*/false)
                   .validate()
                   .ok());
  // Two destinations need two updates.
  EXPECT_FALSE(ScatterNode({dest, dest}, indices, {updates}, {output, output},
                           /*dims=*/{1}, /*batchDims=*/1,
                           ScatterCombiner::Replace, ScatterMode::Skip,
                           /*unique=*/false)
                   .validate()
                   .ok());
  // The reference does not interpret custom combiners.
  Status status = ScatterNode({dest}, indices, {updates}, {output},
                              /*dims=*/{1}, /*batchDims=*/1,
                              ScatterCombiner::Custom, ScatterMode::Skip,
                              /*unique=*/false)
                      .validate();
  EXPECT_FALSE(status.ok());
  EXPECT_NE(status.message().find("custom combiner"), std::string::npos)
      << status.message();
}

// The windows of a unique batched scatter are disjoint within each batch:
// two 2-row windows of a 4-row batch start at 0 and 2.
TEST(ReferenceGraphTest, DrawsDisjointRandomScatterWindowsPerBatch) {
  expectRandomStartsIn(R"MLIR(
    nv_tensor_ir.graph @batched(%dest: tensor<3x4x2xf32>, %idx: tensor<3x2x1xsi32>,
                                %rows: tensor<3x2x2x2xf32>) -> tensor<3x4x2xf32> {
      %0 = scatter %dest[%idx], %rows dims = [1] batch_dims = 1 mode = unchecked unique
          : tensor<3x4x2xf32>, tensor<3x2x1xsi32>, tensor<3x2x2x2xf32> -> tensor<3x4x2xf32>
      results %0 : tensor<3x4x2xf32>
    }
  )MLIR",
                       /*indexInput=*/1, {0, 2});
}

// An index input read by both an unchecked gather and a scatter is drawn once,
// with starts that keep the windows inside the gather source as well as the
// scatter destination.
TEST(ReferenceGraphTest, DrawsStartsSharedByGatherAndScatter) {
  expectRandomStartsIn(R"MLIR(
    nv_tensor_ir.graph @shared(%table: tensor<6x4xf32>, %dest: tensor<10x4xf32>,
                               %idx: tensor<3x1xsi32>)
        -> (tensor<3x1x4xf32>, tensor<10x4xf32>) {
      %rows = gather %table[%idx] dims = [0] mode = unchecked
          : tensor<6x4xf32>, tensor<3x1xsi32> -> tensor<3x1x4xf32>
      %out = scatter %dest[%idx], %rows dims = [0]
          : tensor<10x4xf32>, tensor<3x1xsi32>, tensor<3x1x4xf32> -> tensor<10x4xf32>
      results %rows, %out : tensor<3x1x4xf32>, tensor<10x4xf32>
    }
  )MLIR",
                       /*indexInput=*/2, {0, 1, 2, 3, 4, 5});
}

TEST(ReferenceGraphTest, ExecutesScatterOfSeveralDestinations) {
  const char *source = R"MLIR(
    nv_tensor_ir.graph @several(%a: tensor<4xf32>, %b: tensor<4xsi32>,
                                %idx: tensor<1x1xsi32>, %ua: tensor<1x1xf32>,
                                %ub: tensor<1x1xsi32>) -> (tensor<4xf32>, tensor<4xsi32>) {
      %0:2 = scatter (%a, %b)[%idx], (%ua, %ub) dims = [0] combiner = max
          : (tensor<4xf32>, tensor<4xsi32>), tensor<1x1xsi32>,
            (tensor<1x1xf32>, tensor<1x1xsi32>) -> (tensor<4xf32>, tensor<4xsi32>)
      results %0#0, %0#1 : tensor<4xf32>, tensor<4xsi32>
    }
  )MLIR";
  mlir::MLIRContext context;
  context.getOrLoadDialect<mlir::nv_tensor_ir::TensorIRDialect>();
  auto module = mlir::parseSourceString<mlir::ModuleOp>(source, &context);
  ASSERT_TRUE(module);
  ReferenceGraph graph;
  Status status = graph.buildFromMLIR(*module);
  ASSERT_TRUE(status.ok()) << status.message();
  status = graph.fillInputTensorsRandom(-1000.0f, 1000.0f, /*seed=*/0);
  ASSERT_TRUE(status.ok()) << status.message();
  auto inputs = graph.getInputTensors();
  ASSERT_EQ(inputs.size(), 5u);
  std::fill_n(hostDataFloat(inputs[0]), 4, 1.0f);
  std::fill_n(hostDataI32(inputs[1]), 4, 1);
  hostDataI32(inputs[2])[0] = 2;
  hostDataFloat(inputs[3])[0] = 9.0f;
  hostDataI32(inputs[4])[0] = -9;
  status = graph.execute();
  ASSERT_TRUE(status.ok()) << status.message();
  auto outputs = graph.getOutputTensors();
  ASSERT_EQ(outputs.size(), 2u);
  const float expectedA[] = {1, 1, 9, 1};
  const int32_t expectedB[] = {1, 1, 1, 1};
  for (int64_t i = 0; i < 4; ++i) {
    EXPECT_EQ(hostDataFloat(outputs[0])[i], expectedA[i]);
    EXPECT_EQ(hostDataI32(outputs[1])[i], expectedB[i]);
  }
}

TEST(ReshapeNodeTest, PreservesCanonicalLinearOrder) {
  auto input = makeTensor("input", {2, 3});
  auto output = makeTensor("output", {3, 2});
  ASSERT_NE(input, nullptr);
  ASSERT_NE(output, nullptr);

  fillContiguous(input, 0.0f);

  Status status = ReshapeNode(input, output).execute();
  ASSERT_TRUE(status.ok()) << status.message();

  expectFloatData(output, {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f});
}

TEST(ReshapeNodeTest, PreservesCanonicalOrderWithStridedOutput) {
  auto input = makeTensor("input", {2, 3, 4});
  auto output = makeTensor("output", {4, 6}, {1, 4});
  ASSERT_NE(input, nullptr);
  ASSERT_NE(output, nullptr);

  fillContiguous(input, 0.0f);

  Status status = ReshapeNode(input, output).execute();
  ASSERT_TRUE(status.ok()) << status.message();

  expectFloatData(output,
                  {0.0f, 6.0f,  12.0f, 18.0f, 1.0f, 7.0f,  13.0f, 19.0f,
                   2.0f, 8.0f,  14.0f, 20.0f, 3.0f, 9.0f,  15.0f, 21.0f,
                   4.0f, 10.0f, 16.0f, 22.0f, 5.0f, 11.0f, 17.0f, 23.0f});
}

TEST(ReshapeNodeValidationTest, RejectsElementCountMismatch) {
  auto input = makeTensor("input", {2, 3});
  auto output = makeTensor("output", {5});
  ASSERT_NE(input, nullptr);
  ASSERT_NE(output, nullptr);

  EXPECT_FALSE(ReshapeNode(input, output).validate().ok());
}

TEST(BroadcastNodeTest, BroadcastsUnitDimensions) {
  auto row = makeTensor("row", {1, 3});
  auto rowBroadcast = makeTensor("rowBroadcast", {2, 3});
  ASSERT_NE(row, nullptr);
  ASSERT_NE(rowBroadcast, nullptr);

  fillContiguous(row, 1.0f);
  Status status = BroadcastNode(row, rowBroadcast).execute();
  ASSERT_TRUE(status.ok()) << status.message();
  expectFloatData(rowBroadcast, {1.0f, 2.0f, 3.0f, 1.0f, 2.0f, 3.0f});

  auto column = makeTensor("column", {2, 1});
  auto columnBroadcast = makeTensor("columnBroadcast", {2, 3});
  ASSERT_NE(column, nullptr);
  ASSERT_NE(columnBroadcast, nullptr);

  fillContiguous(column, 10.0f);
  status = BroadcastNode(column, columnBroadcast).execute();
  ASSERT_TRUE(status.ok()) << status.message();
  expectFloatData(columnBroadcast, {10.0f, 10.0f, 10.0f, 11.0f, 11.0f, 11.0f});
}

TEST(TransposeNodeTest, TransposesMatrixAndPermutesRankThreeTensor) {
  auto matrixInput = makeTensor("matrixInput", {2, 3});
  auto matrixOutput = makeTensor("matrixOutput", {3, 2});
  ASSERT_NE(matrixInput, nullptr);
  ASSERT_NE(matrixOutput, nullptr);

  fillContiguous(matrixInput, 0.0f);

  Status status =
      TransposeNode(matrixInput, matrixOutput, /*permutation=*/{1, 0})
          .execute();
  ASSERT_TRUE(status.ok()) << status.message();

  expectFloatData(matrixOutput, {0.0f, 3.0f, 1.0f, 4.0f, 2.0f, 5.0f});

  auto rankThreeInput = makeTensor("rankThreeInput", {2, 3, 4});
  auto rankThreeOutput = makeTensor("rankThreeOutput", {4, 2, 3});
  ASSERT_NE(rankThreeInput, nullptr);
  ASSERT_NE(rankThreeOutput, nullptr);

  fillContiguous(rankThreeInput, 0.0f);

  status = TransposeNode(rankThreeInput, rankThreeOutput,
                         /*permutation=*/{2, 0, 1})
               .execute();
  ASSERT_TRUE(status.ok()) << status.message();

  expectFloatData(rankThreeOutput,
                  {0.0f,  4.0f,  8.0f,  12.0f, 16.0f, 20.0f, 1.0f,  5.0f,
                   9.0f,  13.0f, 17.0f, 21.0f, 2.0f,  6.0f,  10.0f, 14.0f,
                   18.0f, 22.0f, 3.0f,  7.0f,  11.0f, 15.0f, 19.0f, 23.0f});
}

TEST(TransposeNodeValidationTest, RejectsInvalidPermutationAndOutputShape) {
  auto input = makeTensor("input", {2, 3, 4});
  auto output = makeTensor("output", {4, 2, 3});
  ASSERT_NE(input, nullptr);
  ASSERT_NE(output, nullptr);

  EXPECT_FALSE(
      TransposeNode(input, output, /*permutation=*/{2, 0}).validate().ok());
  EXPECT_FALSE(
      TransposeNode(input, output, /*permutation=*/{2, 0, 0}).validate().ok());
  EXPECT_FALSE(
      TransposeNode(input, output, /*permutation=*/{2, 0, 3}).validate().ok());

  auto mismatchedOutput = makeTensor("mismatchedOutput", {3, 2, 4});
  ASSERT_NE(mismatchedOutput, nullptr);
  EXPECT_FALSE(TransposeNode(input, mismatchedOutput, /*permutation=*/{2, 0, 1})
                   .validate()
                   .ok());
}

TEST(ReduceNodeTest, HandlesEveryBuiltInMode) {
  auto input = makeTensor("input", {2, 3});
  auto output = makeTensor("output", {2, 1});
  ASSERT_NE(input, nullptr);
  ASSERT_NE(output, nullptr);

  const double inputValues[] = {-2.0, 0.0, 4.0, 3.0, -4.0, 5.0};
  for (int64_t idx = 0; idx < input->getTotalElements(); ++idx) {
    writeValue(input, idx, inputValues[idx]);
  }

  struct Case {
    ReductionMode mode;
    std::vector<double> expected;
  };
  const std::vector<Case> cases = {
      {ReductionMode::add, {2.0, 4.0}},
      {ReductionMode::mul, {0.0, -60.0}},
      {ReductionMode::min, {-2.0, -4.0}},
      {ReductionMode::max, {4.0, 5.0}},
      {ReductionMode::amax, {4.0, 5.0}},
      {ReductionMode::avg, {2.0 / 3.0, 4.0 / 3.0}},
      {ReductionMode::norm1, {6.0, 12.0}},
      {ReductionMode::norm2, {std::sqrt(20.0), std::sqrt(50.0)}},
      {ReductionMode::mul_no_zeros, {-8.0, -60.0}},
  };

  for (const Case &testCase : cases) {
    SCOPED_TRACE(static_cast<int32_t>(testCase.mode));
    Status status =
        ReduceNode(input, output, /*dimensions=*/{1}, testCase.mode).execute();
    ASSERT_TRUE(status.ok()) << status.message();

    for (int64_t idx = 0; idx < output->getTotalElements(); ++idx) {
      EXPECT_NEAR(readValue(output, idx), testCase.expected[idx],
                  getAbsTolerance(output->getDataType()));
    }
  }
}

TEST(ReduceNodeTest, SupportsEveryNumericReferenceDataType) {
  const DataType dataTypes[] = {
      DataType::FLOAT32,  DataType::FLOAT16, DataType::BFLOAT16,
      DataType::F8E4M3FN, DataType::F8E5M2,  DataType::DOUBLE,
      DataType::INT8,     DataType::UINT8,   DataType::INT16,
      DataType::UINT16,   DataType::INT32,   DataType::UINT32,
      DataType::INT64,    DataType::UINT64,
  };

  for (DataType dtype : dataTypes) {
    SCOPED_TRACE(getEnumName(dtype));
    auto input = makeTensor("input", {2, 3}, dtype);
    auto output = makeTensor("output", {2, 1}, dtype);
    ASSERT_NE(input, nullptr);
    ASSERT_NE(output, nullptr);

    for (int64_t idx = 0; idx < input->getTotalElements(); ++idx) {
      writeValue(input, idx, static_cast<double>(idx + 1));
    }

    Status status =
        ReduceNode(input, output, /*dimensions=*/{1}, ReductionMode::add)
            .execute();
    ASSERT_TRUE(status.ok()) << status.message();
    EXPECT_EQ(readValue(output, 0), roundToDataType(6.0, dtype));
    EXPECT_EQ(readValue(output, 1), roundToDataType(15.0, dtype));
  }
}

TEST(ReduceNodeTest, Uint8AverageUsesWideAccumulator) {
  auto input = makeTensor("input", {1, 2}, DataType::UINT8);
  auto output = makeTensor("output", {1, 1}, DataType::UINT8);
  ASSERT_NE(input, nullptr);
  ASSERT_NE(output, nullptr);

  writeValue(input, 0, 200.0);
  writeValue(input, 1, 200.0);

  Status status =
      ReduceNode(input, output, /*dimensions=*/{1}, ReductionMode::avg)
          .execute();
  ASSERT_TRUE(status.ok()) << status.message();
  EXPECT_EQ(readValue(output, 0), 200.0);
}

TEST(ReduceNodeTest, ReducesMultipleAxesWithExplicitTensorStrides) {
  auto input = makeTensor("input", {2, 3, 2}, {1, 4, 2});
  auto output = makeTensor("output", {1, 3, 1}, {0, 1, 0});
  ASSERT_NE(input, nullptr);
  ASSERT_NE(output, nullptr);

  for (int64_t idx = 0; idx < input->getTotalElements(); ++idx) {
    writeValue(input, idx, static_cast<double>(idx + 1));
  }

  Status status =
      ReduceNode(input, output, /*dimensions=*/{2, 0}, ReductionMode::add)
          .execute();
  ASSERT_TRUE(status.ok()) << status.message();
  EXPECT_EQ(readValue(output, 0), 18.0);
  EXPECT_EQ(readValue(output, 1), 26.0);
  EXPECT_EQ(readValue(output, 2), 34.0);
}

TEST(ReduceNodeTest, UsesExplicitOutputStrides) {
  auto input = makeTensor("input", {2, 3, 2});
  auto output = makeTensor("output", {2, 1, 2}, {1, 0, 2});
  ASSERT_NE(input, nullptr);
  ASSERT_NE(output, nullptr);

  for (int64_t idx = 0; idx < input->getTotalElements(); ++idx) {
    writeValue(input, idx, static_cast<double>(idx + 1));
  }

  Status status =
      ReduceNode(input, output, /*dimensions=*/{1}, ReductionMode::add)
          .execute();
  ASSERT_TRUE(status.ok()) << status.message();

  EXPECT_EQ(readValue(output, 0), 9.0);
  EXPECT_EQ(readValue(output, 1), 12.0);
  EXPECT_EQ(readValue(output, 2), 27.0);
  EXPECT_EQ(readValue(output, 3), 30.0);
  EXPECT_EQ(hostDataFloat(output)[0], 9.0f);
  EXPECT_EQ(hostDataFloat(output)[1], 27.0f);
  EXPECT_EQ(hostDataFloat(output)[2], 12.0f);
  EXPECT_EQ(hostDataFloat(output)[3], 30.0f);
}

TEST(ReduceNodeTest, IntegerAverageTruncatesTowardZero) {
  auto input = makeTensor("input", {1, 3}, DataType::INT32);
  auto output = makeTensor("output", {1, 1}, DataType::INT32);
  ASSERT_NE(input, nullptr);
  ASSERT_NE(output, nullptr);

  writeValue(input, 0, -1.0);
  writeValue(input, 1, -2.0);
  writeValue(input, 2, 2.0);

  Status status =
      ReduceNode(input, output, /*dimensions=*/{1}, ReductionMode::avg)
          .execute();
  ASSERT_TRUE(status.ok()) << status.message();
  EXPECT_EQ(readValue(output, 0), 0.0);
}

TEST(ReduceNodeValidationTest, RejectsInvalidReductionConfiguration) {
  auto input = makeTensor("input", {2, 3});
  auto output = makeTensor("output", {2, 1});
  auto wrongShape = makeTensor("wrongShape", {2, 2});
  auto wrongType = makeTensor("wrongType", {2, 1}, DataType::DOUBLE);
  ASSERT_NE(input, nullptr);
  ASSERT_NE(output, nullptr);
  ASSERT_NE(wrongShape, nullptr);
  ASSERT_NE(wrongType, nullptr);

  EXPECT_FALSE(ReduceNode(input, output, /*dimensions=*/{}, ReductionMode::add)
                   .validate()
                   .ok());
  EXPECT_FALSE(ReduceNode(input, output, /*dimensions=*/{2}, ReductionMode::add)
                   .validate()
                   .ok());
  EXPECT_FALSE(
      ReduceNode(input, output, /*dimensions=*/{1, 1}, ReductionMode::add)
          .validate()
          .ok());
  EXPECT_FALSE(
      ReduceNode(input, wrongShape, /*dimensions=*/{1}, ReductionMode::add)
          .validate()
          .ok());
  EXPECT_FALSE(
      ReduceNode(input, wrongType, /*dimensions=*/{1}, ReductionMode::add)
          .validate()
          .ok());
}

TEST(ReduceNodeValidationTest, RejectsUnsupportedModesAndBoolData) {
  auto floatInput = makeTensor("floatInput", {2, 3});
  auto floatOutput = makeTensor("floatOutput", {2, 1});
  auto intInput = makeTensor("intInput", {2, 3}, DataType::INT32);
  auto intOutput = makeTensor("intOutput", {2, 1}, DataType::INT32);
  auto boolInput = makeTensor("boolInput", {2, 3}, DataType::BOOL);
  auto boolOutput = makeTensor("boolOutput", {2, 1}, DataType::BOOL);
  ASSERT_NE(floatInput, nullptr);
  ASSERT_NE(floatOutput, nullptr);
  ASSERT_NE(intInput, nullptr);
  ASSERT_NE(intOutput, nullptr);
  ASSERT_NE(boolInput, nullptr);
  ASSERT_NE(boolOutput, nullptr);

  Status status = ReduceNode(floatInput, floatOutput, /*dimensions=*/{1},
                             ReductionMode::customize)
                      .validate();
  EXPECT_FALSE(status.ok());
  EXPECT_EQ(status.code(), mlir::nv_tensor_ir::StatusCode::kNotSupported);
  EXPECT_NE(status.message().find("customize"), std::string::npos);

  status =
      ReduceNode(intInput, intOutput, /*dimensions=*/{1}, ReductionMode::norm2)
          .validate();
  EXPECT_FALSE(status.ok());
  EXPECT_NE(status.message().find("floating-point"), std::string::npos);

  status =
      ReduceNode(boolInput, boolOutput, /*dimensions=*/{1}, ReductionMode::add)
          .validate();
  EXPECT_FALSE(status.ok());
  EXPECT_NE(status.message().find("BOOL"), std::string::npos);
}

TEST(ConcatenateNodeTest, ConcatenatesTwoMatricesAlongColumns) {
  auto lhs = makeTensor("lhs", {8, 8});
  auto rhs = makeTensor("rhs", {8, 8});
  auto output = makeTensor("output", {8, 16});
  ASSERT_NE(lhs, nullptr);
  ASSERT_NE(rhs, nullptr);
  ASSERT_NE(output, nullptr);

  fillContiguous(lhs, 0.0f);
  fillContiguous(rhs, 1000.0f);

  Status status =
      ConcatenateNode({lhs, rhs}, output, /*concatDim=*/1).execute();
  ASSERT_TRUE(status.ok()) << status.message();

  float *outputData = hostDataFloat(output);
  for (int64_t row = 0; row < 8; ++row) {
    for (int64_t col = 0; col < 16; ++col) {
      float expected = col < 8
                           ? static_cast<float>(row * 8 + col)
                           : 1000.0f + static_cast<float>(row * 8 + (col - 8));
      EXPECT_EQ(outputData[row * 16 + col], expected);
    }
  }
}

TEST(ConcatenateNodeTest, ConcatenatesUnequalRows) {
  auto top = makeTensor("top", {2, 3});
  auto bottom = makeTensor("bottom", {1, 3});
  auto output = makeTensor("output", {3, 3});
  ASSERT_NE(top, nullptr);
  ASSERT_NE(bottom, nullptr);
  ASSERT_NE(output, nullptr);

  fillContiguous(top, 10.0f);
  fillContiguous(bottom, 100.0f);

  Status status =
      ConcatenateNode({top, bottom}, output, /*concatDim=*/0).execute();
  ASSERT_TRUE(status.ok()) << status.message();

  const float expected[] = {10.0f, 11.0f,  12.0f,  13.0f, 14.0f,
                            15.0f, 100.0f, 101.0f, 102.0f};
  float *outputData = hostDataFloat(output);
  for (int64_t idx = 0; idx < output->getTotalElements(); ++idx) {
    EXPECT_EQ(outputData[idx], expected[idx]);
  }
}

TEST(ConcatenateNodeTest, ConcatenatesThreeInputs) {
  auto first = makeTensor("first", {2, 2});
  auto second = makeTensor("second", {2, 3});
  auto third = makeTensor("third", {2, 1});
  auto output = makeTensor("output", {2, 6});
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);
  ASSERT_NE(third, nullptr);
  ASSERT_NE(output, nullptr);

  fillContiguous(first, 0.0f);
  fillContiguous(second, 100.0f);
  fillContiguous(third, 200.0f);

  Status status = ConcatenateNode({first, second, third}, output,
                                  /*concatDim=*/1)
                      .execute();
  ASSERT_TRUE(status.ok()) << status.message();

  const float expected[] = {0.0f, 1.0f, 100.0f, 101.0f, 102.0f, 200.0f,
                            2.0f, 3.0f, 103.0f, 104.0f, 105.0f, 201.0f};
  float *outputData = hostDataFloat(output);
  for (int64_t idx = 0; idx < output->getTotalElements(); ++idx) {
    EXPECT_EQ(outputData[idx], expected[idx]);
  }
}

TEST(ConcatenateNodeTest, UsesExplicitSourceAndDestinationStrides) {
  auto lhs = makeTensor("lhs", {2, 2}, {1, 2});
  auto rhs = makeTensor("rhs", {2, 2}, {1, 2});
  auto output = makeTensor("output", {2, 4}, {1, 2});
  ASSERT_NE(lhs, nullptr);
  ASSERT_NE(rhs, nullptr);
  ASSERT_NE(output, nullptr);

  fillLogical2D(lhs, 0.0f);
  fillLogical2D(rhs, 100.0f);

  Status status =
      ConcatenateNode({lhs, rhs}, output, /*concatDim=*/1).execute();
  ASSERT_TRUE(status.ok()) << status.message();

  for (int64_t row = 0; row < 2; ++row) {
    for (int64_t col = 0; col < 4; ++col) {
      float expected = col < 2
                           ? static_cast<float>(row * 2 + col)
                           : 100.0f + static_cast<float>(row * 2 + (col - 2));
      EXPECT_EQ(output->hostElement<float>(row * 4 + col), expected);
    }
  }
}

TEST(ConcatenateNodeValidationTest, RejectsInvalidGraphState) {
  auto lhs = makeTensor("lhs", {2, 2});
  auto rhs = makeTensor("rhs", {2, 2});
  auto output = makeTensor("output", {2, 4});
  ASSERT_NE(lhs, nullptr);
  ASSERT_NE(rhs, nullptr);
  ASSERT_NE(output, nullptr);

  EXPECT_FALSE(ConcatenateNode({}, output, /*concatDim=*/0).validate().ok());
  EXPECT_FALSE(
      ConcatenateNode({lhs, rhs}, output, /*concatDim=*/2).validate().ok());

  auto intInput = makeTensor("intInput", {2, 2}, DataType::INT32);
  ASSERT_NE(intInput, nullptr);
  EXPECT_FALSE(ConcatenateNode({lhs, intInput}, output, /*concatDim=*/1)
                   .validate()
                   .ok());

  auto rankMismatch = makeTensor("rankMismatch", {2, 2, 1});
  ASSERT_NE(rankMismatch, nullptr);
  EXPECT_FALSE(ConcatenateNode({lhs, rankMismatch}, output, /*concatDim=*/1)
                   .validate()
                   .ok());

  auto shapeMismatch = makeTensor("shapeMismatch", {3, 2});
  ASSERT_NE(shapeMismatch, nullptr);
  EXPECT_FALSE(ConcatenateNode({lhs, shapeMismatch}, output, /*concatDim=*/1)
                   .validate()
                   .ok());
}
