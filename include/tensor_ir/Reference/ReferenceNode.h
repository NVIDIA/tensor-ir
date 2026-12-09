// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef TENSOR_IR_REFERENCE_REFERENCENODE_H
#define TENSOR_IR_REFERENCE_REFERENCENODE_H

#include "tensor_ir/Dialect/TensorIR.h"
#include "tensor_ir/Reference/SimplifiedTensor.h"
#include "tensor_ir/Support/Status.h"

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

#include <memory>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace mlir::nv_tensor_ir::reference {

// ============================================================================
// Node Base Class for Graph Construction
// ============================================================================

/// Base class for all operation nodes in the reference graph
///
/// Each Node represents a computation operation that:
/// 1. Validates input tensors
/// 2. Computes output tensors based on inputs
/// 3. Records the original MLIR operation string
/// 4. Can be connected to form a computation graph
class Node {
public:
  /// Construct a node with optional MLIR operation string
  ///
  /// \param mlirOp Original MLIR operation string (optional)
  explicit Node(const std::string &opName, const std::string &mlirOp = "")
      : opName(opName), originalOperation(mlirOp) {}

  virtual ~Node() = default;

  /// Validate input tensors for this operation
  virtual Status validate() const = 0;

  /// Validate the node and execute its computation
  ///
  /// This method writes results to output tensor's hostPtr()
  Status execute() {
    TIR_RETURN_IF_ERROR(validate());
    return computeValidated();
  }

  /// The range of values, inclusive, that each random index input may take,
  /// one range per position along its last dimension: column k of a gather
  /// index matrix holds start component k.
  using IndexRanges =
      llvm::DenseMap<const SimplifiedTensor *,
                     llvm::SmallVector<std::pair<int64_t, int64_t>>>;

  /// Narrow \p ranges to the values this node accepts for those of its index
  /// operands that are among the graph inputs \p inputs, as of indices whose
  /// out-of-range behavior is undefined and would make the reference result
  /// arbitrary. The graph intersects the ranges of every node before it
  /// draws the index inputs, so an input shared by several nodes gets values
  /// that all of them accept.
  virtual Status narrowRandomIndexRanges(
      llvm::ArrayRef<std::shared_ptr<SimplifiedTensor>> inputs,
      IndexRanges &ranges) const {
    return Status::Ok();
  }

  /// How random windows written through one index input are placed, for all
  /// the operations that read it. Row n of the input gives the start of
  /// window n, one component per scattered dimension.
  struct WindowPlacement {
    /// The largest start along each component that keeps a window inside the
    /// destination of every reader.
    llvm::SmallVector<int64_t> highs;
    /// The largest window extent along each component, so windows on a grid
    /// of this pitch are disjoint for every reader.
    llvm::SmallVector<int64_t> pitches;
    /// A first-component start past the destination of every reader, given
    /// to the last of several windows when every reader skips windows that
    /// do not fit; std::nullopt when one does not, or the index type cannot
    /// hold it.
    std::optional<int64_t> pastEnd;
    /// Whether the windows must not overlap: a reader promises unique
    /// windows, or replaces values, which leaves the value of overlapping
    /// windows unspecified.
    bool disjoint = false;
  };
  using WindowPlacements =
      llvm::DenseMap<const SimplifiedTensor *, WindowPlacement>;

  /// Narrow \p placements to the windows this node accepts for those of its
  /// index operands that are among the graph inputs \p inputs, as of starts
  /// whose out-of-range or overlapping windows would make the reference
  /// result undefined. The graph combines the placements of every node
  /// before it draws the index inputs, so an input shared by several nodes
  /// gets starts that all of them accept.
  virtual Status narrowRandomWindowPlacements(
      llvm::ArrayRef<std::shared_ptr<SimplifiedTensor>> inputs,
      WindowPlacements &placements) const {
    return Status::Ok();
  }

  /// Getters
  const std::string &getOpName() const { return opName; }
  const std::string &getOriginalOperation() const { return originalOperation; }

private:
  friend class ReferenceGraph;

  /// Execute the computation after the caller has validated this node.
  virtual Status computeValidated() = 0;

protected:
  /// Operation name/type
  std::string opName;
  /// Original MLIR operation string
  std::string originalOperation;
};

// ============================================================================
// Constant Node
// ============================================================================

/// Node for TensorIR constants.
///
/// Constants are graph-internal producers. The reference implementation stores
/// the scalar literal and fills the output tensor's host buffer.
class ConstantNode : public Node {
public:
  /// Construct a ConstantNode
  ///
  /// \param literalValue Scalar value to fill the tensor with
  /// \param mlirOp Original MLIR operation string (optional)
  ConstantNode(std::shared_ptr<SimplifiedTensor> output, double literalValue,
               const std::string &mlirOp = "")
      : Node("constant", mlirOp), outputTensor(std::move(output)),
        literal(literalValue) {}

  /// Construct a ConstantNode for an integer tensor from an exact integer,
  /// which a double cannot hold beyond 53 bits.
  ///
  /// \param literalValue Integer to fill the tensor with, interpreted with the
  ///        signedness of the tensor's element type
  /// \param mlirOp Original MLIR operation string (optional)
  ConstantNode(std::shared_ptr<SimplifiedTensor> output,
               llvm::APInt literalValue, const std::string &mlirOp = "")
      : Node("constant", mlirOp), outputTensor(std::move(output)),
        literal(std::move(literalValue)) {}

  Status validate() const override;

private:
  Status computeValidated() override;

  std::shared_ptr<SimplifiedTensor> outputTensor;
  std::variant<double, llvm::APInt> literal;
};

// ============================================================================
// Splat Node
// ============================================================================

/// Node for creating a tensor filled from one scalar element.
class SplatNode : public Node {
public:
  /// Construct a SplatNode
  ///
  /// \param input Scalar input tensor with exactly one element
  /// \param output Output tensor filled with the scalar input
  /// \param mlirOp Original MLIR operation string (optional)
  SplatNode(std::shared_ptr<SimplifiedTensor> input,
            std::shared_ptr<SimplifiedTensor> output,
            const std::string &mlirOp = "")
      : Node("splat", mlirOp), inputTensor(std::move(input)),
        outputTensor(std::move(output)) {}

  Status validate() const override;

private:
  Status computeValidated() override;

  std::shared_ptr<SimplifiedTensor> inputTensor;
  std::shared_ptr<SimplifiedTensor> outputTensor;
};

// ============================================================================
// Iota Node
// ============================================================================

/// Node for creating an iota tensor along one dimension.
///
/// Each output element is the logical coordinate of that element in
/// `iotaDimension`, converted to the output tensor element type.
class IotaNode : public Node {
public:
  /// Construct an IotaNode
  ///
  /// \param output Output tensor filled with per-dimension indices
  /// \param iotaDimension Dimension whose coordinate is materialized
  /// \param mlirOp Original MLIR operation string (optional)
  IotaNode(std::shared_ptr<SimplifiedTensor> output, int64_t iotaDimension,
           const std::string &mlirOp = "")
      : Node("iota", mlirOp), outputTensor(std::move(output)),
        iotaDimension(iotaDimension) {}

  Status validate() const override;

private:
  Status computeValidated() override;

  std::shared_ptr<SimplifiedTensor> outputTensor;
  int64_t iotaDimension;
};

// ============================================================================
// Matrix Multiplication Node
// ============================================================================

/// Node for matrix multiplication: C = A @ B
///
/// Supports:
/// - 2D tensors: (M, K) @ (K, N) -> (M, N)
/// - 3D tensors (batched): (B, M, K) @ (B, K, N) -> (B, M, N)
///
/// Supported Data Types (currently requires A, B, C to have same type):
/// - FLOAT32: Input=F32, Compute=F32, Output=F32
/// - FLOAT16: Input=F16, Compute=F16, Output=F16
/// - DOUBLE:  Input=F64, Compute=F64, Output=F64
///
/// Implementation Notes:
/// - Uses NumericConverter for flexible type conversion
/// - Kernel supports independent Input/Compute/Output types
/// - Currently: Compute type = Output type (can be extended in future)
/// - Uses hostPtr() for all tensors to compute reference results
/// - Alpha and beta parameters: currently hardcoded to 1.0 and 0.0
///
/// Future Extensions:
/// - Mixed precision: F16 input -> F32 compute -> F16 output
/// - High precision accumulation: F16 input -> F16 compute -> F32 output
/// - Different types for A, B, C
class MatmulNode : public Node {
public:
  /// Construct a MatmulNode
  ///
  /// \param mlirOp Original MLIR operation string (optional)
  MatmulNode(std::shared_ptr<SimplifiedTensor> A,
             std::shared_ptr<SimplifiedTensor> B,
             std::shared_ptr<SimplifiedTensor> C,
             const std::string &mlirOp = "")
      : Node("matmul", mlirOp), a(std::move(A)), b(std::move(B)),
        c(std::move(C)) {}

  Status validate() const override;

private:
  Status computeValidated() override;

  /// Check if a (input_type, output_type) combination is supported for matmul
  /// Returns true if this type combination has a kernel implementation
  static bool isSupportedTypeCombination(DataType input_type,
                                         DataType output_type);

  std::shared_ptr<SimplifiedTensor> a;
  std::shared_ptr<SimplifiedTensor> b;
  std::shared_ptr<SimplifiedTensor> c;
};

// ============================================================================
// Concatenate Node
// ============================================================================

/// Node for tensor concatenation along one dimension.
///
/// The reference implementation copies raw elements from input hostPtr()
/// buffers to the output hostPtr() buffer using each tensor's explicit
/// strides, so it is independent of element type and memory layout.
class ConcatenateNode : public Node {
public:
  /// Construct a ConcatenateNode
  ///
  /// \param inputs Input tensors in concatenation order
  /// \param concatDim Dimension along which inputs are concatenated
  /// \param mlirOp Original MLIR operation string (optional)
  ConcatenateNode(std::vector<std::shared_ptr<SimplifiedTensor>> inputs,
                  std::shared_ptr<SimplifiedTensor> output, int64_t concatDim,
                  const std::string &mlirOp = "")
      : Node("concatenate", mlirOp), inputs(std::move(inputs)),
        output(std::move(output)), concatDim(concatDim) {}

  Status validate() const override;

private:
  Status computeValidated() override;

  std::vector<std::shared_ptr<SimplifiedTensor>> inputs;
  std::shared_ptr<SimplifiedTensor> output;
  int64_t concatDim;
};

// ============================================================================
// Slice Node
// ============================================================================

/// Node for tensor slice extraction.
///
/// The reference implementation maps each output coordinate to
/// `starts + output_coord * strides` in the input tensor and copies raw
/// elements, so it works for all element types with explicit tensor strides.
class SliceNode : public Node {
public:
  /// Construct a SliceNode
  ///
  /// \param starts Per-dimension inclusive start indices; a dynamic start is
  ///        `ShapedType::kDynamic` and its value is the next tensor of
  ///        `dynamicStarts`, and its limit is counted from a start of zero
  /// \param limits Per-dimension exclusive limit indices
  /// \param sliceStrides Per-dimension slice strides
  /// \param dynamicStarts One-element integer tensors holding the values of
  ///        the dynamic starts, in dimension order
  /// \param mlirOp Original MLIR operation string (optional)
  SliceNode(std::shared_ptr<SimplifiedTensor> input,
            std::shared_ptr<SimplifiedTensor> output,
            std::vector<int64_t> starts, std::vector<int64_t> limits,
            std::vector<int64_t> sliceStrides,
            std::vector<std::shared_ptr<SimplifiedTensor>> dynamicStarts = {},
            const std::string &mlirOp = "")
      : Node("slice", mlirOp), input(std::move(input)),
        output(std::move(output)), starts(std::move(starts)),
        limits(std::move(limits)), sliceStrides(std::move(sliceStrides)),
        dynamicStarts(std::move(dynamicStarts)) {}

  Status validate() const override;

private:
  Status computeValidated() override;

  std::shared_ptr<SimplifiedTensor> input;
  std::shared_ptr<SimplifiedTensor> output;
  std::vector<int64_t> starts;
  std::vector<int64_t> limits;
  std::vector<int64_t> sliceStrides;
  std::vector<std::shared_ptr<SimplifiedTensor>> dynamicStarts;
};

// ============================================================================
// Gather Node
// ============================================================================

/// Node for gathering windows of a tensor at computed starts.
///
/// For `batchDims` leading batch dimensions B, the indices have shape
/// `[batch..., N, K]` and the output `[batch..., N, w...]`, with one window
/// extent per non-batch source dimension. Element `[b, n, w]` of the output is
/// element `[b, start + w]` of the source, where the start along `dims[k]` is
/// `indices[b, n, k]` and 0 along the other dimensions. A window that does not
/// fit in the source is clamped, gives zeros, or is an error, following the
/// gather mode.
class GatherNode : public Node {
public:
  GatherNode(std::shared_ptr<SimplifiedTensor> source,
             std::shared_ptr<SimplifiedTensor> indices,
             std::shared_ptr<SimplifiedTensor> output,
             std::vector<int64_t> dims, int64_t batchDims, GatherMode mode,
             const std::string &mlirOp = "")
      : Node("gather", mlirOp), source(std::move(source)),
        indices(std::move(indices)), output(std::move(output)),
        dims(std::move(dims)), batchDims(batchDims), mode(mode) {}

  Status validate() const override;

  /// Random starts of a graph input are drawn from the valid range of each
  /// component, or for the clamp and zero-fill modes from one more on each
  /// side.
  Status narrowRandomIndexRanges(
      llvm::ArrayRef<std::shared_ptr<SimplifiedTensor>> inputs,
      IndexRanges &ranges) const override;

private:
  Status computeValidated() override;

  std::shared_ptr<SimplifiedTensor> source;
  std::shared_ptr<SimplifiedTensor> indices;
  std::shared_ptr<SimplifiedTensor> output;
  std::vector<int64_t> dims;
  int64_t batchDims;
  GatherMode mode;
};

// ============================================================================
// ToIndex Node
// ============================================================================

/// Node for to_index: the only element of an integer tensor, converted by
/// value to a one-element INT64 tensor that stands for the `index` result.
class ToIndexNode : public Node {
public:
  ToIndexNode(std::shared_ptr<SimplifiedTensor> input,
              std::shared_ptr<SimplifiedTensor> output,
              const std::string &mlirOp = "")
      : Node("to_index", mlirOp), input(std::move(input)),
        output(std::move(output)) {}

  Status validate() const override;

private:
  Status computeValidated() override;

  std::shared_ptr<SimplifiedTensor> input;
  std::shared_ptr<SimplifiedTensor> output;
};

// ============================================================================
// FromIndex Node
// ============================================================================

/// Node for from_index: converts a one-element INT64 tensor standing for an
/// `index` scalar into a single-element integer tensor.
class FromIndexNode : public Node {
public:
  FromIndexNode(std::shared_ptr<SimplifiedTensor> input,
                std::shared_ptr<SimplifiedTensor> output,
                const std::string &mlirOp = "")
      : Node("from_index", mlirOp), input(std::move(input)),
        output(std::move(output)) {}

  Status validate() const override;

private:
  Status computeValidated() override;

  std::shared_ptr<SimplifiedTensor> input;
  std::shared_ptr<SimplifiedTensor> output;
};

// ============================================================================
// UpdateSlice Node
// ============================================================================

/// Node for update_slice: a copy of `dest` with the window that starts at
/// `starts` and has the shape of `update` replaced by `update`. Each start is
/// clamped so that the window fits in `dest`.
class UpdateSliceNode : public Node {
public:
  /// \param starts Per-dimension start indices; a dynamic start is
  ///        `ShapedType::kDynamic` and its value is the next tensor of
  ///        `dynamicStarts`
  /// \param dynamicStarts One-element integer tensors holding the values of
  ///        the dynamic starts, in dimension order
  UpdateSliceNode(
      std::shared_ptr<SimplifiedTensor> dest,
      std::shared_ptr<SimplifiedTensor> update,
      std::shared_ptr<SimplifiedTensor> output, std::vector<int64_t> starts,
      std::vector<std::shared_ptr<SimplifiedTensor>> dynamicStarts = {},
      const std::string &mlirOp = "")
      : Node("update_slice", mlirOp), dest(std::move(dest)),
        update(std::move(update)), output(std::move(output)),
        starts(std::move(starts)), dynamicStarts(std::move(dynamicStarts)) {}

  Status validate() const override;

private:
  Status computeValidated() override;

  std::shared_ptr<SimplifiedTensor> dest;
  std::shared_ptr<SimplifiedTensor> update;
  std::shared_ptr<SimplifiedTensor> output;
  std::vector<int64_t> starts;
  std::vector<std::shared_ptr<SimplifiedTensor>> dynamicStarts;
};

// ============================================================================
// Scatter Node
// ============================================================================

/// Node for writing windows of updates into copies of tensors.
///
/// Entry `[b, n]` of `indices` gives the start of window `n` of batch `b`
/// along `dims`; the window is combined with the destinations at that start,
/// in order of `n`. A window outside the destinations is skipped, clamped
/// into them, or is an error, following the scatter mode. A unique scatter
/// whose windows of a batch overlap is an error. The custom combiner is not
/// supported.
class ScatterNode : public Node {
public:
  /// Construct a ScatterNode of one destination without batch dimensions.
  ScatterNode(std::shared_ptr<SimplifiedTensor> dest,
              std::shared_ptr<SimplifiedTensor> indices,
              std::shared_ptr<SimplifiedTensor> updates,
              std::shared_ptr<SimplifiedTensor> output,
              std::vector<int64_t> dims, ScatterCombiner combiner,
              ScatterMode mode, bool unique, const std::string &mlirOp = "")
      : ScatterNode({std::move(dest)}, std::move(indices), {std::move(updates)},
                    {std::move(output)}, std::move(dims), /*batchDims=*/0,
                    combiner, mode, unique, mlirOp) {}

  /// Construct a ScatterNode
  ///
  /// \param dests The destinations, one per update and output
  /// \param indices The starts, of shape [batch..., windows, dims.size()]
  /// \param updates The windows, of shape [batch..., windows, window...]
  /// \param outputs The copies of the destinations with the windows written
  /// \param dims The destination dimensions the starts index
  /// \param batchDims The number of leading batch dimensions
  /// \param mlirOp Original MLIR operation string (optional)
  ScatterNode(std::vector<std::shared_ptr<SimplifiedTensor>> dests,
              std::shared_ptr<SimplifiedTensor> indices,
              std::vector<std::shared_ptr<SimplifiedTensor>> updates,
              std::vector<std::shared_ptr<SimplifiedTensor>> outputs,
              std::vector<int64_t> dims, int64_t batchDims,
              ScatterCombiner combiner, ScatterMode mode, bool unique,
              const std::string &mlirOp = "")
      : Node("scatter", mlirOp), dests(std::move(dests)),
        indices(std::move(indices)), updates(std::move(updates)),
        outputs(std::move(outputs)), dims(std::move(dims)),
        batchDims(batchDims), combiner(combiner), mode(mode), unique(unique) {}

  Status validate() const override;

  /// Random starts of a graph input place the windows of each batch inside
  /// the destination without overlap. In the skip mode, the last window of
  /// each batch starts past the destination, when there are several.
  Status narrowRandomWindowPlacements(
      llvm::ArrayRef<std::shared_ptr<SimplifiedTensor>> inputs,
      WindowPlacements &placements) const override;

private:
  Status computeValidated() override;

  std::vector<std::shared_ptr<SimplifiedTensor>> dests;
  std::shared_ptr<SimplifiedTensor> indices;
  std::vector<std::shared_ptr<SimplifiedTensor>> updates;
  std::vector<std::shared_ptr<SimplifiedTensor>> outputs;
  std::vector<int64_t> dims;
  int64_t batchDims;
  ScatterCombiner combiner;
  ScatterMode mode;
  bool unique;
};

// ============================================================================
// Reshape Node
// ============================================================================

/// Node for tensor reshape.
///
/// The reference implementation preserves the canonical flattened sequence,
/// in which the last tensor dimension varies fastest.
class ReshapeNode : public Node {
public:
  /// Construct a ReshapeNode
  ///
  /// \param mlirOp Original MLIR operation string (optional)
  ReshapeNode(std::shared_ptr<SimplifiedTensor> input,
              std::shared_ptr<SimplifiedTensor> output,
              const std::string &mlirOp = "")
      : Node("reshape", mlirOp), input(std::move(input)),
        output(std::move(output)) {}

  Status validate() const override;

private:
  Status computeValidated() override;

  std::shared_ptr<SimplifiedTensor> input;
  std::shared_ptr<SimplifiedTensor> output;
};

// ============================================================================
// Broadcast Node
// ============================================================================

/// Node for rank-preserving tensor broadcast.
///
/// The reference implementation maps each expanded output dimension back to
/// coordinate zero in the input tensor and copies raw elements, so it works for
/// all element types with explicit tensor strides.
class BroadcastNode : public Node {
public:
  /// Construct a BroadcastNode
  ///
  /// \param input Input tensor with one or more dimensions of size 1
  /// \param mlirOp Original MLIR operation string (optional)
  BroadcastNode(std::shared_ptr<SimplifiedTensor> input,
                std::shared_ptr<SimplifiedTensor> output,
                const std::string &mlirOp = "")
      : Node("broadcast", mlirOp), input(std::move(input)),
        output(std::move(output)) {}

  Status validate() const override;

private:
  Status computeValidated() override;

  std::shared_ptr<SimplifiedTensor> input;
  std::shared_ptr<SimplifiedTensor> output;
};

// ============================================================================
// Transpose Node
// ============================================================================

/// Node for tensor transpose.
///
/// The reference implementation maps each output coordinate back to an input
/// coordinate according to the TensorIR transpose permutation and copies raw
/// elements, so it works for all element types with explicit tensor strides.
class TransposeNode : public Node {
public:
  /// Construct a TransposeNode
  ///
  /// \param permutation Output-dimension to input-dimension permutation
  /// \param mlirOp Original MLIR operation string (optional)
  TransposeNode(std::shared_ptr<SimplifiedTensor> input,
                std::shared_ptr<SimplifiedTensor> output,
                std::vector<int64_t> permutation,
                const std::string &mlirOp = "")
      : Node("transpose", mlirOp), input(std::move(input)),
        output(std::move(output)), permutation(std::move(permutation)) {}

  Status validate() const override;

private:
  Status computeValidated() override;

  std::shared_ptr<SimplifiedTensor> input;
  std::shared_ptr<SimplifiedTensor> output;
  std::vector<int64_t> permutation;
};

// ============================================================================
// Reduce Node
// ============================================================================

/// Node for built-in TensorIR reductions.
///
/// Reduction dimensions remain present in the output with extent one. The
/// reference implementation traverses logical coordinates, so both input and
/// output tensors may use explicit strides.
class ReduceNode : public Node {
public:
  /// Construct a ReduceNode
  ///
  /// \param output Keep-dimension reduction result
  /// \param dimensions Input dimensions to reduce
  /// \param mode Built-in TensorIR reduction mode
  /// \param mlirOp Original MLIR operation string (optional)
  ReduceNode(std::shared_ptr<SimplifiedTensor> input,
             std::shared_ptr<SimplifiedTensor> output,
             std::vector<int64_t> dimensions, ReductionMode mode,
             const std::string &mlirOp = "")
      : Node("reduce", mlirOp), input(std::move(input)),
        output(std::move(output)), dimensions(std::move(dimensions)),
        mode(mode) {}

  Status validate() const override;

private:
  Status computeValidated() override;

  std::shared_ptr<SimplifiedTensor> input;
  std::shared_ptr<SimplifiedTensor> output;
  std::vector<int64_t> dimensions;
  ReductionMode mode;
};

// ============================================================================
// Convert Node
// ============================================================================

/// Node for element-wise tensor element-type conversion.
class ConvertNode : public Node {
public:
  /// Construct a ConvertNode
  ///
  /// \param mlirOp Original MLIR operation string (optional)
  ConvertNode(std::shared_ptr<SimplifiedTensor> input,
              std::shared_ptr<SimplifiedTensor> output,
              const std::string &mlirOp = "")
      : Node("convert", mlirOp), input(std::move(input)),
        output(std::move(output)) {}

  Status validate() const override;

private:
  Status computeValidated() override;

  static bool isSupportedTypeCombination(DataType inputType,
                                         DataType outputType);

  std::shared_ptr<SimplifiedTensor> input;
  std::shared_ptr<SimplifiedTensor> output;
};

// ============================================================================
// Bitcast Node
// ============================================================================

/// Reinterprets the bits of each element of the input as an element of the
/// output type, which has the same size in memory.
class BitcastNode : public Node {
public:
  /// Construct a BitcastNode
  ///
  /// \param mlirOp Original MLIR operation string (optional)
  BitcastNode(std::shared_ptr<SimplifiedTensor> input,
              std::shared_ptr<SimplifiedTensor> output,
              const std::string &mlirOp = "")
      : Node("bitcast", mlirOp), input(std::move(input)),
        output(std::move(output)) {}

  Status validate() const override;

private:
  Status computeValidated() override;

  std::shared_ptr<SimplifiedTensor> input;
  std::shared_ptr<SimplifiedTensor> output;
};

// ============================================================================
// Unary Pointwise Operation Node
// ============================================================================

enum class UnaryPointwiseMode {
  ABS,
  CEIL,
  COS,
  ERF,
  EXP,
  FLOOR,
  GELU_FWD,
  LOG,
  NEG,
  RELU_FWD,
  SIN,
  SQRT,
  RSQRT,
  TAN,
  TANH_FWD,
  RECIPROCAL,
  SIGMOID,
  GELU_APPROX_TANH,
  BITWISE_NOT,
};

/// Get string representation of UnaryPointwiseMode.
const char *getEnumName(UnaryPointwiseMode mode);

/// Node for unary pointwise operation: B = func(A).
///
/// Supported Data Types (currently requires A and B to have same type):
/// - FLOAT32, FLOAT16, BFLOAT16, DOUBLE for supported unary modes
/// - INT32, INT8 for ABS
/// - BOOL for BITWISE_NOT
class UnaryPointwiseNode : public Node {
public:
  /// Construct a UnaryPointwiseNode.
  ///
  /// \param mlirOp Original MLIR operation string (optional)
  UnaryPointwiseNode(std::shared_ptr<SimplifiedTensor> input,
                     std::shared_ptr<SimplifiedTensor> output,
                     UnaryPointwiseMode mode, const std::string &mlirOp = "")
      : Node("unaryPointwise", mlirOp), input(std::move(input)),
        output(std::move(output)), mode(mode) {}

  Status validate() const override;

private:
  Status computeValidated() override;

  std::shared_ptr<SimplifiedTensor> input;
  std::shared_ptr<SimplifiedTensor> output;
  UnaryPointwiseMode mode;
};

// ============================================================================
// Parametric Unary Pointwise Operation Node
// ============================================================================

enum class ParametricUnaryPointwiseMode {
  SOFTPLUS_FWD,
  SWISH_FWD,
  ELU_FWD,
};

/// Get string representation of ParametricUnaryPointwiseMode.
const char *getEnumName(ParametricUnaryPointwiseMode mode);

/// Node for unary pointwise operations with one floating-point parameter.
///
/// Supported operations correspond to TensorIR forward activations with a
/// `beta` attribute: softplus_fwd, swish_fwd, and elu_fwd.
class ParametricUnaryPointwiseNode : public Node {
public:
  /// Construct a ParametricUnaryPointwiseNode.
  ///
  /// \param beta Floating-point activation parameter
  /// \param mlirOp Original MLIR operation string (optional)
  ParametricUnaryPointwiseNode(std::shared_ptr<SimplifiedTensor> input,
                               std::shared_ptr<SimplifiedTensor> output,
                               ParametricUnaryPointwiseMode mode, double beta,
                               const std::string &mlirOp = "")
      : Node("parametricUnaryPointwise", mlirOp), input(std::move(input)),
        output(std::move(output)), mode(mode), beta(beta) {}

  Status validate() const override;

private:
  Status computeValidated() override;

  std::shared_ptr<SimplifiedTensor> input;
  std::shared_ptr<SimplifiedTensor> output;
  ParametricUnaryPointwiseMode mode;
  double beta;
};

// ============================================================================
// Compare Operation Node
// ============================================================================

/// Node for tensor compare: C = compare(A, B).
///
/// The output tensor must be BOOL and have the same shape as both inputs.
class CompareNode : public Node {
public:
  /// Construct a CompareNode
  ///
  /// \param output Boolean output tensor
  /// \param comparator TensorIR comparison predicate
  /// \param mlirOp Original MLIR operation string (optional)
  CompareNode(std::shared_ptr<SimplifiedTensor> lhs,
              std::shared_ptr<SimplifiedTensor> rhs,
              std::shared_ptr<SimplifiedTensor> output,
              mlir::nv_tensor_ir::Comparator comparator,
              const std::string &mlirOp = "")
      : Node("compare", mlirOp), lhsTensor(std::move(lhs)),
        rhsTensor(std::move(rhs)), outputTensor(std::move(output)),
        comparator(comparator) {}

  Status validate() const override;

private:
  Status computeValidated() override;

  std::shared_ptr<SimplifiedTensor> lhsTensor;
  std::shared_ptr<SimplifiedTensor> rhsTensor;
  std::shared_ptr<SimplifiedTensor> outputTensor;
  mlir::nv_tensor_ir::Comparator comparator;
};

// ============================================================================
// Binary Pointwise Operation Node
// ============================================================================

enum class BinaryPointwiseMode {
  ADD,
  SUB,
  MUL,
  DIV,
  MAX,
  MIN,
  POW,
  ATAN2,
  MOD,
  REM,
  ADD_SQUARE,
  RELU_BWD,
  GELU_BWD,
  SIGMOID_BWD,
  TANH_BWD,
  GELU_APPROX_TANH_BWD,
  BITWISE_AND,
  BITWISE_OR,
};

/// Get string representation of BinaryPointwiseMode
const char *getEnumName(BinaryPointwiseMode mode);

/// Node for binary pointwise operation: C = func(A, B)
///
/// Supports binary pointwise operations
///
/// Supported Data Types (currently requires A, B, C to have same type):
/// - FLOAT32, FLOAT16, BFLOAT16, DOUBLE for numeric operations
/// - INT32 for basic arithmetic, min/max, and remainder operations
/// - BOOL for logical operations
class BinaryPointwiseNode : public Node {
public:
  /// Construct a BinaryPointwiseNode
  ///
  /// \param mlirOp Original MLIR operation string (optional)
  BinaryPointwiseNode(std::shared_ptr<SimplifiedTensor> A,
                      std::shared_ptr<SimplifiedTensor> B,
                      std::shared_ptr<SimplifiedTensor> C,
                      BinaryPointwiseMode mode, const std::string &mlirOp = "")
      : Node("binaryPointwise", mlirOp), a(std::move(A)), b(std::move(B)),
        c(std::move(C)), mode(mode) {}

  Status validate() const override;

private:
  Status computeValidated() override;

  std::shared_ptr<SimplifiedTensor> a;
  std::shared_ptr<SimplifiedTensor> b;
  std::shared_ptr<SimplifiedTensor> c;
  BinaryPointwiseMode mode;
};

// ============================================================================
// Parametric Binary Pointwise Operation Node
// ============================================================================

enum class ParametricBinaryPointwiseMode {
  SOFTPLUS_BWD,
  SWISH_BWD,
  ELU_BWD,
};

/// Get string representation of ParametricBinaryPointwiseMode.
const char *getEnumName(ParametricBinaryPointwiseMode mode);

/// Node for binary pointwise operations with one floating-point
/// parameter.
///
/// The first input is the activation input, the second is the upstream
/// gradient, and `beta` is the corresponding forward activation parameter.
class ParametricBinaryPointwiseNode : public Node {
public:
  /// Construct a ParametricBinaryPointwiseNode.
  ///
  /// \param input Activation input tensor
  /// \param gradient Upstream gradient tensor
  /// \param output Output gradient tensor
  /// \param beta Floating-point activation parameter
  /// \param mlirOp Original MLIR operation string (optional)
  ParametricBinaryPointwiseNode(std::shared_ptr<SimplifiedTensor> input,
                                std::shared_ptr<SimplifiedTensor> gradient,
                                std::shared_ptr<SimplifiedTensor> output,
                                ParametricBinaryPointwiseMode mode, double beta,
                                const std::string &mlirOp = "")
      : Node("parametricBinaryPointwise", mlirOp), input(std::move(input)),
        gradient(std::move(gradient)), output(std::move(output)), mode(mode),
        beta(beta) {}

  Status validate() const override;

private:
  Status computeValidated() override;

  std::shared_ptr<SimplifiedTensor> input;
  std::shared_ptr<SimplifiedTensor> gradient;
  std::shared_ptr<SimplifiedTensor> output;
  ParametricBinaryPointwiseMode mode;
  double beta;
};

// ============================================================================
// Binary Select Operation Node
// ============================================================================

/// Node for binary select: C = selector ? A : B.
class BinarySelectNode : public Node {
public:
  /// Construct a BinarySelectNode.
  ///
  /// \param selector Boolean selector tensor
  /// \param A Input tensor selected when selector is true
  /// \param B Input tensor selected when selector is false
  /// \param mlir_op Original MLIR operation string (optional)
  BinarySelectNode(std::shared_ptr<SimplifiedTensor> selector,
                   std::shared_ptr<SimplifiedTensor> A,
                   std::shared_ptr<SimplifiedTensor> B,
                   std::shared_ptr<SimplifiedTensor> C,
                   const std::string &mlir_op = "")
      : Node("binary_select", mlir_op), selector_(std::move(selector)),
        A_(std::move(A)), B_(std::move(B)), C_(std::move(C)) {}

  Status validate() const override;

private:
  Status computeValidated() override;

  std::shared_ptr<SimplifiedTensor> selector_;
  std::shared_ptr<SimplifiedTensor> A_;
  std::shared_ptr<SimplifiedTensor> B_;
  std::shared_ptr<SimplifiedTensor> C_;
};

/// Fill the integer \p tensor with values drawn uniformly from \p ranges:
/// the element at position k along the last dimension from range k, or from
/// the single range for a tensor of rank 0.
Status fillRandomIndices(SimplifiedTensor &tensor,
                         llvm::ArrayRef<std::pair<int64_t, int64_t>> ranges,
                         std::mt19937 &gen);

/// Write starts placed by \p placement into the index tensor \p indices, of
/// shape [batch..., windows, components]: within each batch, the windows of
/// disjoint placements lie on distinct cells of the placement grid.
Status placeRandomWindows(SimplifiedTensor &indices,
                          const Node::WindowPlacement &placement,
                          std::mt19937 &gen);

} // namespace mlir::nv_tensor_ir::reference

#endif // TENSOR_IR_REFERENCE_REFERENCENODE_H
