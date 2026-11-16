// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef TENSORIR_DIALECT_TENSORDIALECT_TD
#define TENSORIR_DIALECT_TENSORDIALECT_TD

include "mlir/IR/OpBase.td"

def TensorIR_Dialect : Dialect {
  let name = "nv_tensor_ir";

  let cppNamespace = "::mlir::nv_tensor_ir";

  let summary = "Nvidia Tensor Graph IR Dialect";

  let description = [{
    The Tensor Graph IR Dialect models a graph of operations at
    a high level of abstraction operating on tensor objects. The
    design is taken from cuDNN graphs.

    Shape relationships use three named policies. An *inherited* result extent
    exactly preserves its source extent, including whether it is static or
    dynamic. An *equal merge* between operand extents accepts a dynamic extent
    as an unknown that may be refined by a static extent; two unequal static
    extents are incompatible. A *broadcast merge* additionally allows a unit
    extent to broadcast. When an operation derives a result from multiple
    operands, the declared result extent must equal the merged extent.

    Numerics. Each arithmetic floating-point element type has a *compute
    type*: f32 for f16, bf16, f8E4M3FN, and f8E5M2, and the type itself for f32
    and f64. Primitive arithmetic operates in its element type. Composite
    operations with the `EvaluatesInComputeType` trait evaluate operands,
    attributes such as `beta`, and intermediate values in the compute type,
    then round the final result to the element type. For example,
    `sigmoid_fwd` keeps its intermediate values in the compute type, whereas
    separate `exp`, `add`, and `div` operations each round to their element
    type.

    Built-in reductions may specify an explicit `compute_type` for their
    entire evaluation, independently of input and result types. By default,
    `add`, `mul`, `mul_no_zeros`, `avg`, `norm1`, and `norm2` use the compute
    type; exact `min`, `max`, and `amax` use the input element type.
    Backends may widen primitive operations to satisfy
    target type support or an operation's accuracy policy. Such legalization
    does not require the `EvaluatesInComputeType` trait.

    Other floating-point types, such as f4E2M1FN and f8E8M0FNU, are storage
    formats: data movement, `convert`, and matmul accept them, but arithmetic
    does not. `fma` and `exp2` carry rounding or flush-to-zero attributes that
    apply to their element type, and `matmul` accumulates in its result type.
  }];

  let extraClassDeclaration = [{
    void registerTypes();

    /// EntrypointMetadataAttr preserving a host function's logical signature.
    static StringRef getEntrypointMetadataAttrName() {
      return "nv_tensor_ir.entrypoint_metadata";
    }

    /// KernelMetadataAttr attached to a device kernel.
    static StringRef getKernelMetadataAttrName() {
      return "nv_tensor_ir.kernel_metadata";
    }

    /// CudaTileCompilationAttr containing device code, kernels, and remarks.
    static StringRef getCudaTileCompilationAttrName() {
      return "nv_tensor_ir.cuda_tile_compilation";
    }

    /// Nonnegative i32 ordinal assigned to each kernel entrypoint.
    /// At runtime, the oridinal is used to select the correct loaded
    /// entrypoint function if the program contains multiple kernels.
    static StringRef getKernelOrdinalAttrName() {
      return "nv_tensor_ir.kernel_ordinal";
    }

    /// UnitAttr name for argument which contains the runtime context
    /// pointer.
    static StringRef getRuntimeContextAttrName() {
      return "nv_tensor_ir.runtime_context";
    }

    /// DenseI8ResourceElementsAttr name for the native ELF binary data
    /// which may be attached to the top-level ModuleOp.
    static StringRef getNativeObjectAttrName() {
      return "nv_tensor_ir.host_object";
    }

    /// StringAttr recording the native object target and calling convention.
    static StringRef getNativeTripleAttrName() {
      return "nv_tensor_ir.host_triple";
    }

    /// ArrayAttr of exported native host entry symbol names.
    static StringRef getNativeEntrypointsAttrName() {
      return "nv_tensor_ir.host_entrypoints";
    }

    static StringRef getAlignmentAttrName() {
      return "nv_tensor_ir.alignment";
    }

    static StringRef getStrideAttrName() {
      return "nv_tensor_ir.stride";
    }

    static StringRef getCostAttrName() {
      return "nv_tensor_ir.cost";
    }

    static StringRef getAllowTMAAttrName() {
      return "nv_tensor_ir.allow_tma";
    }

    static StringRef getBufferizedProgramAttrName() {
      return "nv_tensor_ir.bufferized_program";
    }

    static StringRef getIterSpaceMapAttrName() {
      return "nv_tensor_ir.iter_space_map";
    }

    static StringRef getIterSpaceIdAttrName() {
      return "nv_tensor_ir.iter_space_id";
    }

    /// Unlike operations (which belong to exactly one iteration space),
    /// graph arguments can be referenced by ops across multiple spaces;
    /// this key carries that list, whereas `iter_space_id` is the
    /// single-valued per-op key.
    static StringRef getIterSpaceIdsAttrName() {
      return "nv_tensor_ir.iter_space_ids";
    }

    static StringRef getIterSpaceDimDomainsAttrName() {
      return "nv_tensor_ir.iter_space_dim_domains";
    }

    static StringRef getTileSizeAttrName() {
      return "tile_size";
    }

    static StringRef getTileCandidatesAttrName() {
      return "tile_candidates";
    }
  }];

  // Add this line when we define attributes in this dialect.
  let useDefaultAttributePrinterParser = 1;
  // OSS has no dialect-defined types, so TableGen emits no type parser/printer
  // bodies. Only declare the overrides when their type definitions are present.
  let hasOperationAttrVerify = 1;
  let hasRegionArgAttrVerify = 1;
  let hasRegionResultAttrVerify = 1;
  let dependentDialects = [
    "::mlir::gpu::GPUDialect",
    "::mlir::ptr::PtrDialect"
  ];
}

#endif // TENSORIR_DIALECT_TENSORDIALECT_TD
