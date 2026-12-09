// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef TENSOR_IR_CONVERSION_STABLEHLOTOTENSORIR_PASSES
#define TENSOR_IR_CONVERSION_STABLEHLOTOTENSORIR_PASSES

include "mlir/Pass/PassBase.td"

def StablehloToTensorIRConversionPass
    : Pass<"convert-stablehlo-to-tensor-ir", "mlir::ModuleOp"> {
  let summary = "Convert StableHLO to TensorIR";
  let description = [{
    Converts every `func.func` to an `nv_tensor_ir.graph` and legalizes the
    StableHLO and CHLO operations in its body to TensorIR operations.
    Operations without a TensorIR counterpart are reported as errors and the
    pass fails.

    Types: signless `i8`/`i16`/`i32`/`i64` become the signed integer of the
    same width; `i1`, unsigned integers, and floating-point types are kept
    (arithmetic operations require TensorIR arithmetic floating-point types).
    Both static and dynamic ranked tensor shapes are supported; tensor encodings
    are dropped. A rank-0 value is a rank-0 tensor everywhere, including the
    arguments and results of a graph.

    Dynamic shapes: dynamic dimensions are wired to `DynamicDimsOpInterface`
    operations (`reshape`, `broadcast`, `iota`) via `nv_tensor_ir.dim` and
    scalar `index` `arith` operations. `stablehlo.get_dimension_size`,
    `stablehlo.dynamic_reshape`, `stablehlo.dynamic_iota`,
    `stablehlo.dynamic_broadcast_in_dim`, `tensor.dim`, `tensor.from_elements`,
    and `tensor.extract` are lowered, tracing shape-tensor expressions
    (concatenation, reshape, constant, `get_dimension_size`, `from_elements`,
    and scalar shape arithmetic) directly into `nv_tensor_ir.dim` and `index`
    arithmetic for downstream shape analysis (`ShapeOracle` / `IterationSpace`).
    When `dynamic_broadcast_in_dim` emits no `broadcast`, `nv_tensor_ir.assume_shape`
    records the promised dynamic extents. Runtime `? -> ?` broadcasting without
    `known_nonexpanding_dimensions` and dynamic-to-static broadcasts (`? -> static`,
    even with `known_nonexpanding_dimensions`) are rejected because
    `nv_tensor_ir.broadcast` only expands literal unit dimensions; callers must
    refine dynamic-to-static inputs before conversion.

    Boolean (`i1`) operations follow StableHLO semantics (`add`/`maximum` map
    to logical OR, `multiply`/`minimum` map to logical AND, and comparisons
    order `false < true`).

    Dynamic starts: the start indices of `dynamic_slice` and
    `dynamic_update_slice` are rank-0 integer tensors, and `slice` and
    `update_slice` take `index` operands. A constant start is clamped at compile
    time when the operand dimension is static. Non-constant starts are converted
    with `to_index` and clamped as needed for `slice` and `ui64` starts.

    Gather and scatter: `gather` becomes `nv_tensor_ir.gather` with `clamp`
    out-of-bounds semantics, forwarding batch dimensions, indexed dimensions,
    and window sizes, then reshaping and transposing to match `offset_dims` and
    `collapsed_slice_dims`. `scatter` becomes `nv_tensor_ir.scatter` with
    `skip` out-of-bounds semantics, supporting single or multiple operands,
    batch dimensions, built-in combiners (`replace`, `add`, `mul`, `min`,
    `max`), and custom scalar combiner bodies.

    Deliberate choices and numerics:
    - `dot`/`dot_general` precision configs are dropped: TensorIR `matmul`
      defaults to `ieee` precision (full f32 precision rather than `tf32`). An
      explicit dot algorithm and extended `dot_general` (scaling or sparsity)
      are rejected. Integer `matmul` follows TensorIR's signed saturating
      accumulation semantics rather than StableHLO's wrap-around; boolean
      (`i1`) and unsigned-result integer dots are rejected.
    - User-defined `reduce` lowers to `nv_tensor_ir.reduce_ud`, whose contract
      requires a commutative and associative combiner with a two-sided
      identity. Although the formal StableHLO specification preserves in-order
      leaf traversal (requiring only a monoid), XLA itself assumes
      commutativity across `HloInstruction::CreateReduce`, HLO simplifications
      (`reduce(transpose)`, `reduce(reduce)`), and GPU/Triton emitters (strided
      per-thread accumulation with warp shuffles / `tt.reduce`), so this
      matches XLA's reduction semantics.
    - Integer `divide` and `remainder` by zero, as well as signed
      `INT_MIN / -1` and `INT_MIN % -1`, follow TensorIR's undefined-behavior
      semantics rather than XLA's defined-result convention.
    - Floating-point to non-boolean integer `convert` lowers directly to
      `nv_tensor_ir.convert`, which has undefined behavior for `NaN`,
      infinities, and out-of-range values.
    - `scatter` lowers to `nv_tensor_ir.scatter` with `mode = skip`, which drops
      an entire update window if it does not lie fully inside the destination.
      This matches XLA's actual scatter semantics (`HloEvaluator`, GPU/CPU
      scatter emitters, and `ScatterExpander`) and agrees with StableHLO's
      per-element specification whenever every indexed dimension has window
      extent 1, differing from the formal StableHLO specification only for
      partially out-of-bounds multi-element windows.
    - `bitcast_convert` is supported for elements of the same bit width
      (`nv_tensor_ir.bitcast`).
    - Entry-computation layouts recorded in the XLA module attributes
      (`mhlo.xla_entry_computation_parameter_layouts` and
      `mhlo.xla_entry_computation_result_layout`) become `nv_tensor_ir.mem_layout`
      strides on the entry graph's arguments and results (using `?` for strides
      that depend on dynamic minor dimensions).

    Alignment: a nonzero `alignment` is the byte alignment that the caller
    guarantees for the base pointer of every argument and result of every
    graph. It is set in their `nv_tensor_ir.mem_layout`, alongside any strides.
    It must be a power of two; 0, the default, records none.
  }];
  let options = [
    Option<"alignment", "alignment", "int64_t", /*default=*/"0",
           "Byte alignment of the base pointers of all graph arguments and "
           "results (a power of two; 0 for none)">,
  ];
  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::chlo::ChloDialect",
    "mlir::nv_tensor_ir::TensorIRDialect",
    "mlir::stablehlo::StablehloDialect",
  ];
}

#endif // TENSOR_IR_CONVERSION_STABLEHLOTOTENSORIR_PASSES
