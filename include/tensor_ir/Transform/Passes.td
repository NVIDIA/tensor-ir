// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/// TensorIR transformation passes

#ifndef TENSOR_IR_TRANSFORM_PASSES
#define TENSOR_IR_TRANSFORM_PASSES

include "mlir/Pass/PassBase.td"
include "tensor_ir/Options/Enums.td"

def EraseShapeAssumptionsPass : Pass<"tir-erase-shape-assumptions"> {
  let summary = "Erase TensorIR shape assumptions";
  let description = [{
    Erases `nv_tensor_ir.assume_shape` operations after analyses have consumed
    their promises, then removes trivially dead operations. Leaves the IR
    unchanged when no shape assumptions are present. The CUDA Tile pipeline
    runs it after normalization, the last consumer of shape promises.
  }];
}

def MaterializeDefaultStridesPass : Pass<"materialize-default-strides", "nv_tensor_ir::GraphOp"> {
  let summary = "Attach row-major stride attributes to graph args/results that lack them";
  let description = [{
    Walks the GraphOp's argument and result attribute dictionaries. For each
    tensor-typed argument or result whose `nv_tensor_ir.mem_layout` has no
    strides, computes the row-major strides of the tensor's shape and records
    them in the layout, keeping any alignment.

    Running this pass at the front of every TensorIR backend pipeline makes
    the row-major default explicit in the IR. After this pass, downstream
    code can read strides from the graph attributes without thinking about
    layout conventions, and the per-call-site row-major defaults scattered
    across the codebase become dead.
  }];
}

def DisableUnalignedTmaStoresPass : Pass<"tir-disable-unaligned-tma-stores", "nv_tensor_ir::GraphOp"> {
  let summary = "Forbid TMA for graph results whose contiguous run is not 16-byte aligned";
  let description = [{
    Sets `nv_tensor_ir.allow_tma = false` on every tensor result whose longest
    contiguous memory run is not provably a multiple of 16 bytes (dynamic
    shapes or strides are treated as not provable).

    Older `tileiras` versions (up to 13.5.24) lower a store of such a
    result to a 1D TMA store, which writes in 16-byte granules and clobbers the
    bytes between the end of the output and the next 16-byte boundary. Newer
    versions refuse the TMA store themselves. Forbidding TMA here makes the
    generated code independent of the `tileiras` version.

    Run after `materialize-default-strides` so that explicit strides are
    available. Results that already have `allow_tma = false` are unchanged.
  }];
}

def ExpandOpsPass : Pass<"tir-expand-ops"> {
  let summary = "Expand ops that CudaTile does not support into supported forms";
  let description = [{
    This pass rewrites TensorIR ops that CudaTile cannot represent directly.
    It runs before the conversions to CudaTile and to Linalg. After this pass,
    the graph is compatible with CudaTile.
    Add new rewrites for unsupported ops to this pass. Do not add them to
    later passes.

    Composite operations with the EvaluatesInComputeType trait evaluate in
    their compute type. Reductions use their explicit compute_type or the
    mode-dependent default for their entire evaluation, including partial
    reductions. Exact fp8 extrema widen to f16 for CudaTile support.

    Built-in reductions become add, mul, max, or min reductions between an
    elementwise prologue and epilogue: amax and norm1 take the absolute value
    first, norm2 squares and then takes the square root, mul_no_zeros replaces
    zeros with one, and avg divides by the element count. An integer average
    divides in 64 bits when its element type cannot hold the element count.

    Primitive operations retain supported element types and accuracy modes.
    Unsupported forms are widened independently of the compute-type trait:
    fp8 comparisons and extrema use f16, while other fp8 arithmetic and
    half-precision div.full, exp.approx, and erf use f32.
  }];
  let dependentDialects = ["arith::ArithDialect"];
}

def ResolveDimQueriesPass : Pass<"tir-resolve-dim-queries", "nv_tensor_ir::GraphOp"> {
  let summary = "Express intermediate tensor dimensions using graph arguments";
  let description = [{
    Uses ShapeOracle to rewrite `nv_tensor_ir.dim` queries on intermediate
    tensors as constants, graph-argument dimension queries and index
    arithmetic. Materializes the expressions at graph entry so they dominate
    all uses. Queries in regions isolated from the graph body, such as
    `scan_slice` bodies, resolve to constants materialized at the start of
    the region. Queries on graph arguments remain unchanged.

    Fails when an extent cannot be expressed using graph arguments, or as a
    constant in an isolated region. Run before tir-normalize.
  }];
  let dependentDialects = ["arith::ArithDialect", "nv_tensor_ir::TensorIRDialect"];
}

def NormalizePass : Pass<"tir-normalize"> {
  let summary = "Normalize TensorIR computations prior to tile selection";
  let description = [{
    Reconstructs the computations of a bufferized TensorIR program over the
    coarsest shared iteration spaces computed by LayoutNormalization. Each
    nv_tensor_ir.compute encloses one computation; other functions are left
    unchanged. The pass runs on a function-like operation, or on each
    function-like operation in the regions of the operation it runs on.

    The tensor inputs of a computation are `bufferization.to_tensor` loads of
    buffer views, and each of its results is materialized into a buffer view.
    Boundary reshapes, transposes, and slices fold into the views: each view is
    the function argument itself or one `memref.reinterpret_cast` of it, with
    the offset, extents, and strides of the normalized layout.

    Broadcast views become explicit broadcasts inside the computation; a
    result that is uniform along dimensions its destination does not
    enumerate is projected to unit extents there.

    All results share one computation when they normalize into one iteration
    space. Otherwise each result that does not depend on a `scan_slice` has a
    computation of its own, and the results that do share one.

    A concatenation splits the iteration space at the seams between its
    operands, which may lie at runtime positions. Each piece between seams
    forms a computation of its own that reads one operand of every
    concatenation and writes the sub-view of each result at the seam offset.
    Results written by several computations drop `restrict` on their
    destinations. A reduction or contraction along a concatenated dimension
    splits into one per segment: contractions accumulate each segment into
    the previous one, and primitive reductions combine the segments with their
    combiner.

    Interior indexing uses projected permutations. Reductions, matmuls, and
    contractions are emitted from
    the loop lists of their normalized domains. Each operand is read in its own
    normalized layout. A reduction reduces the positions of its reduction loops
    and keeps them as unit dimensions when they are the result dimensions that
    produce no loop; a matmul or contraction becomes an
    nv_tensor_ir.contraction whose indexing maps name its loops, and reads its
    accumulator, if any, in the order of the loops it produces. The result is
    transposed into result order, takes unit extents where it produces no loop,
    and is broadcast along them. ScanSlice retains native carry axes and native
    streaming-result shapes inside the computation.

    Dynamic extents retain distinct identities unless IR relationships prove equality. Use nv_tensor_ir.assume_shape with dimension queries and index arithmetic to declare equalities between input dimensions:

    ```mlir
    nv_tensor_ir.graph @g(%a: tensor<?x4xf32>, %b: tensor<?x4xf32>) -> tensor<?x4xf32> {
      %rows = dim %a dimension = 0 : tensor<?x4xf32>
      assume_shape %b, [%rows, 4] : tensor<?x4xf32>
      %sum = add %a, %b : tensor<?x4xf32>
      results %sum : tensor<?x4xf32>
    }
    ```

    Reductions and matmuls support runtime extents. Independent output domains
    and the pieces of a concatenation use separate nv_tensor_ir.compute
    operations, with tile extents concatenated in operation order for
    compilation options.
  }];
  let dependentDialects = [
    "::mlir::arith::ArithDialect",
    "::mlir::bufferization::BufferizationDialect",
    "::mlir::memref::MemRefDialect",
    "::mlir::nv_tensor_ir::TensorIRDialect"
  ];
  let statistics = [
    Statistic<"numLayoutSources", "num-layout-sources",
              "Number of distinct layout sources built while normalizing">
  ];
}

def TileAnalyzerPass : Pass<"tile-analyzer", "mlir::func::FuncOp"> {
  let summary = "Analyze iteration space and generate tile candidates";
  let description = [{
    For each nv_tensor_ir.compute of a normalized bufferized program, extracts
    the iteration space and the strides of its buffer views, and attaches tile
    candidates to the computation.

    Candidate generation is skipped when the program carries a "tile_size" or
    "tile_candidates" attribute (from tensor-ir). Otherwise, generates
    candidates based on max_candidates (must be >= 1). Tile selection and
    verification are handled by TileSelectionPass. A tile from compilation
    options goes to TileSelectionPass's tile_size option instead, and
    Compiler/CudaTile/Pipelines.cpp schedules this pass only when the options
    provide no tile.
  }];

  let options = [
    Option<"max_candidates", "max-candidates", "int32_t", /*default=*/"1",
           "Number of tile candidates to generate (must be >= 1)">,
    Option<"computeCapability", "compute-capability", "int32_t", /*default=*/"100",
           "Target GPU compute capability as an integer (e.g., 90/100/120). Used for architecture-aware tiling heuristics in TileAnalyzerPass.">,
    Option<"sm_count", "sm-count", "int32_t", /*default=*/"0",
           "Runtime SM count. When 0 (default), a conservative per-architecture "
           "fallback is used.">
  ];
}

def TileSelectionPass : Pass<"tile-selection", "mlir::func::FuncOp"> {
  let summary = "Select and verify final tile size for codegen";
  let description = [{
    Resolves the tile shape of each nv_tensor_ir.compute of a normalized
    bufferized program from one of these sources (in priority order):

    1. tile_size pass option (from compilation options — highest priority)
    2. "tile_size" attribute on the program (set through tensor-ir by the
       graph producer)
    3. "tile_candidates" attribute on the program (set through tensor-ir)
    4. "tile_size" or "tile_candidates" on the computation (from
       TileAnalyzerPass)
    Program-level tiles concatenate the tiles of all computations in operation
    order. If no source is available, the pass emits an error.

    Verifies the selected tile with `ComputeOp::verifyTileShape`: one positive
    extent per iteration-space dimension, covering each result-projected
    dimension. The
    tile must also be a valid candidate shape for the iteration space.

    Sets "tile_size" on each computation and removes the candidate lists and
    the program-level tile attributes. After this pass, every computation has
    a "tile_size".
  }];

  let options = [
    ListOption<"tile_size", "tile-size", "int32_t",
               "Tile size from compilation options. Overrides tile_size "
               "already present on the program.">
  ];
}

def BufferizePass : Pass<"tir-bufferize", "mlir::ModuleOp"> {
  let summary = "Create destination-passing TensorIR buffer boundaries";
  let description = [{
    Replaces each TensorIR graph with a void function whose tensor inputs and
    appended result destinations are strided memrefs carrying
    `nv_tensor_ir.mem_layout` alignments. Restrict `bufferization.to_tensor` and
    `bufferization.materialize_in_destination` operations bridge these buffers
    to the unchanged tensor computation. Boundary buffers have nonzero strides.
    The pass emits no memory accesses, preserves the graph's tile-selection
    metadata, and performs no tiling or grid construction. Records the logical
    input/result signature on the host function as
    `nv_tensor_ir.entrypoint_metadata`.
  }];
  let dependentDialects = [
    "::mlir::arith::ArithDialect",
    "::mlir::bufferization::BufferizationDialect",
    "::mlir::func::FuncDialect",
    "::mlir::memref::MemRefDialect",
    "::mlir::nv_tensor_ir::TensorIRDialect"
  ];
}

def FormGridPass : Pass<"tir-form-grid", "mlir::func::FuncOp"> {
  let summary = "Tile a normalized TensorIR function onto a GPU grid";
  let description = [{
    Consumes `tir-normalize` output with a selected tile shape on each
    computation. A rank-one `scf.forall` mapped to `#gpu.block<x>`
    delinearizes block coordinates and materializes fixed-size producer tiles
    directly from normalized SSA. Reduction and contraction loops carry
    partial accumulators; buffer views become `memref.reinterpret_cast`
    operands of explicit TensorIR loads and stores.
  }];
  let options = [
    Option<"reduction_tile_size", "reduction-tile-size", "int64_t", "128",
           "Maximum number of contracting elements in one strip; a positive "
           "power of two">
  ];
  let dependentDialects = [
    "::mlir::arith::ArithDialect",
    "::mlir::gpu::GPUDialect",
    "::mlir::memref::MemRefDialect",
    "::mlir::nv_tensor_ir::TensorIRDialect",
    "::mlir::scf::SCFDialect"
  ];
}

def StaticPersistencePass : Pass<"tir-static-persistence", "mlir::func::FuncOp"> {
  let summary = "Form static persistent TensorIR grids";
  let description = [{
    Caps each flattened, rank-one, destination-free `scf.forall` grid at
    `sm-count * occupancy` blocks and adds a grid-stride `scf.for` over the
    logical tile IDs. Runtime-shaped grids compute the cap in SSA. Grids
    must have zero lower bounds and unit steps, as produced by tir-form-grid.
    Static grids that fit within the cap remain unchanged.
  }];
  let options = [
    Option<"sm_count", "sm-count", "int64_t", "0",
           "Streaming multiprocessor count for static persistence">,
    Option<"occupancy", "occupancy", "int64_t", "1",
           "Persistent blocks per streaming multiprocessor">
  ];
  let dependentDialects = [
    "::mlir::arith::ArithDialect",
    "::mlir::scf::SCFDialect"
  ];
}

def OutlineKernelPass : Pass<"outline-tensor-ir-kernel", "mlir::ModuleOp"> {
  let summary = "Outline mapped TensorIR forall bodies as GPU device functions";
  let description = [{
    Outlines the body of each rank-one `scf.forall` mapped to
    `#gpu.block<x>` into a destination-passing `func.func` marked `gpu.kernel`
    inside a shared, collision-free `gpu.module`. The original host function is
    retained or collision-safely renamed with a `_dispatch` suffix, and its
    forall is replaced by a synchronous `gpu.launch_func` that passes the
    closed region's captures and preserves the grid's x dimension. The other
    grid dimensions and all thread dimensions are unity placeholders; CudaTile
    selects worker configuration later from entry-point optimization hints.

    The forall body is made isolated from above before outlining. Constants and
    pure, regionless scalar setup are rematerialized inside the region; other
    captured values, including host-side views, become kernel arguments.
    Kernel memrefs retain their offsets: static offsets are encoded in the
    type and dynamic offsets become signed i32 device parameters.
    Captures are stably ordered by their earliest dependency on a host function
    argument, with unmatched captures last. The forall induction variable and
    dynamic grid bound become `gpu.block_id x` and `gpu.grid_dim x`.

    Each kernel's `nv_tensor_ir.kernel_metadata` records its logical signature.
    When the forall's upper bound is a constant in [1, INT32_MAX], it also
    records `static_grid = [n, 1, 1]`, the grid of every launch of the kernel.

    `capture-all-function-arguments` makes each kernel's parameters exactly the
    host function's arguments, in order, including unused arguments, so a
    runtime that launches kernels directly can pass the entrypoint's arguments.
    These memref arguments must have statically zero offsets. Pure view setup
    is rematerialized in the kernel in this mode; captures that require other
    host computations are rejected.
  }];
  let options = [
    Option<"captureAllFunctionArguments", "capture-all-function-arguments",
           "bool", "false",
           "Pass every host function argument to each kernel, in order">
  ];
  let dependentDialects = [
    "::mlir::arith::ArithDialect",
    "::mlir::func::FuncDialect",
    "::mlir::gpu::GPUDialect",
    "::mlir::nv_tensor_ir::TensorIRDialect",
    "::mlir::scf::SCFDialect"
  ];
}

def HostAbiBridgePass : Pass<"tir-host-abi-bridge", "ModuleOp"> {
  let summary = "Build the native host ABI entry point";
  let description = [{
    Threads the host runtime context and an error status through host code.
    Every defined top-level `func.func` receives a leading `!llvm.ptr` argument
    marked `nv_tensor_ir.runtime_context` and a leading `i32` status result;
    declarations and functions inside `gpu.module` keep their signatures.
    Existing returns report success (0). Each call to a defined host function
    forwards the caller's context; a nonzero callee status branches to a block
    that returns it, with poison for the caller's other results.

    Public functions must return nothing and their memref arguments must have
    statically zero offsets. Calls to defined host functions must
    be directly in the caller's body, so SCF must be lowered to CF before this
    pass.

    The pass then exports a C entry point,
    `func.func @tensor_ir_host_entry_<name>_v1`, for each public function,
    where `<name>` is the name in the function's
    `nv_tensor_ir.entrypoint_metadata`, or its symbol without metadata. Names
    must be unique across public functions. It
    has the `TensorIRHostEntryV1` signature
    `(runtime, args, argCount) -> i32`, passes `runtime` as the context, and
    decodes the remaining arguments in order from the `TensorIRArgLayoutV1`
    array `args`: a memref takes its data pointer, its extents and strides
    (static ones come from the type; a NULL stride array stands for contiguous
    strides) and gets a zero offset; a scalar takes its value bits. The entry
    point returns -2 when `argCount` differs from the number of arguments and
    otherwise the function's status.

    Beside each launch entry it exports
    `func.func @tensor_ir_check_support_<name>_v1`, which checks the same
    arguments against the compiled signature without launching. Every
    argument must have a runtime element type (`index` reads as si64 and
    signless integers as signed) and memrefs a strided layout; otherwise the
    pass fails.
  }];
  let dependentDialects = [
    "::mlir::nv_tensor_ir::TensorIRDialect",
    "::mlir::LLVM::LLVMDialect",
    "::mlir::arith::ArithDialect",
    "::mlir::cf::ControlFlowDialect",
    "::mlir::func::FuncDialect",
    "::mlir::ub::UBDialect"
  ];
}


def HostToLLVMPass : Pass<"tir-host-to-llvm", "ModuleOp"> {
  let summary = "Lower host operations to LLVM while preserving CUDA Tile modules";
  let description = [{
    Replaces host `nv_tensor_ir.launch` operations with indirect calls to the
    `TensorIRHostRuntimeV1` launch callback and converts arith, cf, func, memref,
    ptr, and ub operations to LLVM. Host memref views are expanded into metadata
    computations before lowering. Device `cuda_tile.module` bodies remain intact
    for subsequent device compilation. Unlowered host operations or unresolved
    conversion casts cause pass failure.

    Launches build their configuration and kernel parameters in the runtime's
    `launchStorage`. The pass defines the constant
    `tensor_ir_launch_storage_size_v1` with the number of bytes that the
    module's launches need there.

    Requires SCF to be lowered to CF and the ABI bridge's marked runtime pointer
    argument and leading i32 status result. Launches must be synchronous and
    have no cluster dimensions. Kernel ordinals follow device-entry order.

    Kernel memrefs pass their aligned pointer, optional dynamic offset, dynamic
    sizes, and explicit dynamic strides in that order. Offsets are in elements;
    dynamic offsets are checked for signed i32 range before narrowing.

    Returns -3 on callback failure. Invalid launch configuration ranges return
    -5; unrepresentable dynamic device sizes or strides return -2. Range checks
    precede narrowing and callback invocation.
  }];
  let dependentDialects = [
    "::mlir::nv_tensor_ir::TensorIRDialect",
    "::mlir::LLVM::LLVMDialect",
    "::mlir::affine::AffineDialect",
    "::mlir::arith::ArithDialect",
    "::mlir::cf::ControlFlowDialect",
    "::mlir::func::FuncDialect",
    "::mlir::memref::MemRefDialect",
    "::mlir::ub::UBDialect"
  ];
}

def DecomposeReshapePass : Pass<"tir-decompose-reshape"> {
  let summary = "Replace reshape with tensor.collapse_shape and tensor.expand_shape";
  let description = [{
    Replaces each `nv_tensor_ir.reshape` by a `tensor.collapse_shape`, a
    `tensor.expand_shape`, or a `collapse_shape` followed by an `expand_shape`.

    A reshape that only merges or only splits dimensions becomes one operation,
    with the reassociation that `mlir::getReassociationIndicesForReshape` finds
    for its types. Otherwise the input and result shapes are partitioned into
    the shortest runs of consecutive dimensions with equal element counts: the
    input is collapsed to one dimension per run and then expanded, and the
    reassociations are the runs themselves. A run is complete when its static
    products are equal and both sides contain a dynamic extent or neither does.
    Dynamic extents are therefore paired by run, not strictly by position: a
    run may absorb several dynamic dimensions on a side when static factors
    force it to grow, for example `?x?x6 -> 2x?x3`. A reshape that changes
    nothing is replaced by its input.

    The expansion takes the extents of the dynamic result dimensions from the
    `dynamic_dims` operands of the reshape.

    A reshape only guarantees that its input and result hold the same number of
    elements, so runs with dynamic extents may exchange elements: `?x? -> ?x?`
    may turn a 2x6 input into a 3x4 result. The pass decomposes a reshape only
    if at most one run has dynamic extents whose requested extents are not
    proven. A run is proven when `ShapeOracle` shows that its input dimensions
    hold as many elements as its requested result dimensions, which sees
    through operations between the queried tensor and the reshape and through
    `tir-resolve-dim-queries`.

    A reshape is left unchanged when it cannot be decomposed this way:
    * the shapes cannot be partitioned into runs, for example because the
      dynamic dimensions cannot be paired between input and result;
    * more than one run has dynamic extents that are not proven;
    * a static extent is 0;
    * the input or the result tensor type has an encoding;
    * the reshape needs an expansion with dynamic result dimensions and does
      not list their extents.
  }];
  let dependentDialects = ["::mlir::nv_tensor_ir::TensorIRDialect",
                           "::mlir::tensor::TensorDialect"];
}

def MergeContiguousDimsPass : Pass<"tir-merge-contiguous-dims", "nv_tensor_ir::GraphOp"> {
  let summary = "Merge contiguous dimensions of graph arguments and results";
  let description = [{
    Finds the consecutive dimensions of each tensor argument and result of a
    graph that are contiguous in memory.

    If the `nv_tensor_ir.mem_layout` attribute of the argument or result lists
    strides, they decide. Two neighboring dimensions can be merged when the
    stride of the outer one is the stride of the inner one times its extent. A
    dimension of extent 1 merges with either neighbor whatever its stride. A
    dimension with a dynamic stride is merged only through a dimension of
    extent 1. A dimension with a dynamic extent merges with the static
    dimensions that follow it when their strides are static and contiguous:
    `?x8` with strides `[8, 1]` becomes `?`.

    Without strides the tensor is row-major, as everywhere in TensorIR, so
    neighboring dimensions are contiguous. Each run of consecutive static
    dimensions is merged into one dimension, and dynamic dimensions are left
    as they are: `?x4x8` becomes `?x32`, and `4x?x8x16` becomes `4x?x128`. The
    pass does not need `materialize-default-strides`.

    For each argument with dimensions to merge, the pass inserts a
    `tensor.collapse_shape` directly on the argument, which gives the merged
    view of the buffer, followed by a `tensor.expand_shape` that restores the
    original type for the users. For each result with dimensions to merge, the
    pass inserts a `tensor.collapse_shape` on the produced value, followed by a
    `tensor.expand_shape` that feeds the graph result. The graph signature and
    the attributes of its arguments and results do not change.

    Tensors of rank 0 or 1 have nothing to merge, and neither do tensors with a
    static extent of 0. An argument or result is left unchanged if `tensor.collapse_shape`
    or `tensor.expand_shape` would be invalid for the merged type.
  }];
  let dependentDialects = [
    "::mlir::arith::ArithDialect",
    "::mlir::nv_tensor_ir::TensorIRDialect",
    "::mlir::tensor::TensorDialect",
  ];
}

def CudaTileInsertGdcWaitPass : Pass<"tir-cuda-tile-insert-gdc-wait", "::mlir::cuda_tile::EntryOp"> {
  let summary = "Conservatively insert a grid dependency wait into a CUDA Tile entry";
  let description = [{
    Makes a CUDA Tile kernel safe to launch with programmatic dependent launch
    (PDL). A single `gdc_wait_tko` is inserted before the first top-level
    operation of the entry that contains a global-memory access. The wait's
    token is attached to every global-memory operation it dominates, including
    operations nested in `for`/`if` regions: operations without a token
    consume it directly, operations that already consume a token consume a
    `join_tokens` of the wait token and their existing token.

    No `gdc_launch_dependents_tko` is emitted; dependent grids are triggered
    implicitly when the grid exits. Entries that already contain an explicit
    `gdc_wait_tko`, and entries without any global-memory access, are left
    unchanged. An explicit `gdc_launch_dependents_tko` alone does not prevent
    the insertion, since it does not order the kernel's own memory accesses
    after the preceding grid. The pass fails if a global-memory access nested
    under another isolated-from-above operation would need the wait token.

    `gdc_wait_tko` requires CUDA Tile bytecode 13.4 or newer. The pass fails if
    the entry contains a wait, inserted or explicit, and `bytecode-version`
    resolves to an older version, so every pipeline that converts to CUDA Tile
    rejects such programs before they are serialized.
  }];
  let options = [
    Option<"bytecodeVersion", "bytecode-version", "std::string",
           /*default=*/"\"default\"",
           "CUDA Tile bytecode target: default, current, compatibility, or a "
           "dotted version">
  ];
  let dependentDialects = ["::mlir::cuda_tile::CudaTileDialect"];
}

def HostToObjectPass : Pass<"tir-host-to-object", "ModuleOp"> {
  let summary = "Translate host program to a relocatable object";
  let description = [{
    This pass translates the host program to a native relocatable object
    and embeds the ELF binary as an MLIR ASM Resource. The
    ASM resource is referenced via an attribute, 
    'nv_tensor_ir.host_object', on the top-level ModuleOp.

    By default, the pass retains the MLIR LLVMIR functions
    in the ModuleOp. Set 'drop-host-ir=true' to drop the
    functions after the host ELF image is assembled and
    embedded.
  }];
  let options = [
    Option<"hostArch", "host-arch",
              "::mlir::nv_tensor_ir::HostArch",
              [{::mlir::nv_tensor_ir::HostArch::Native}],
              "Host architecture. Default is uses host architecture.",
              HostArchEnum.clValues>,
    Option<"hostOS", "host-os",
              "::mlir::nv_tensor_ir::HostOS",
              [{::mlir::nv_tensor_ir::HostOS::Linux}],
              "Host OS. Ignored if 'host-arch=native'.",
              HostOSEnum.clValues>,
    Option<"dropHostIR", "drop-host-ir", "bool", "false",
           "Drop the host IR after translation. Default is `false`">,
  ];
}

class CudaTileRemarkOption<string name, string argument, string defaultValue,
                           string description>
    : Option<name, argument, "::mlir::nv_tensor_ir::RemarkCategory",
             "::mlir::nv_tensor_ir::RemarkCategory::" # defaultValue,
             description, RemarkCategoryEnum.clValues>;

def CudaTileToBinaryPass : Pass<"tir-cuda-tile-to-binary", "ModuleOp"> {
  let summary = "Serialize CUDA Tile device code into a module resource";
  let description = [{
    Translates the CUDA Tile module to TileIR bytecode or a cubin and attaches
    a `CudaTileCompilationAttr` as `nv_tensor_ir.cuda_tile_compilation` on the
    module. The result contains the binary resource, its format, target, and
    known bytecode version, plus kernel metadata in ordinal order and optional
    LLVM optimization remark YAML. Resolves final kernel symbols and per-entry
    dependent launch support. Run after device conversion and dependency wait
    insertion.
  }];
  let options = [
    Option<"kernelTarget", "kernel-target", "std::string", "\"sm_100f\"",
           "Kernel target architecture">,
    Option<"bytecodeVersion", "bytecode-version", "std::string", "\"default\"",
           "CUDA Tile bytecode version">,
    Option<"artifactKind", "artifact-kind",
           "::mlir::nv_tensor_ir::ArtifactKind",
           "::mlir::nv_tensor_ir::ArtifactKind::TileIR", "Device binary format",
           ArtifactKindEnum.clValues>,
    Option<"tileirasPath", "tileiras-path", "std::string", "\"\"",
           "Path to the tileiras executable">,
    Option<"cudaToolkitPath", "cuda-toolkit-path", "std::string", "\"\"",
           "CUDA toolkit path">,
    CudaTileRemarkOption<"remarksFilter", "remarks", "None",
                         "Enable optimization remarks by category">,
    CudaTileRemarkOption<"remarksPassedFilter", "remarks-passed", "Inherit",
                         "Override passed remark category">,
    CudaTileRemarkOption<"remarksMissedFilter", "remarks-missed", "Inherit",
                         "Override missed remark category">,
    CudaTileRemarkOption<"remarksFailedFilter", "remarks-failed", "Inherit",
                         "Override failed remark category">,
    CudaTileRemarkOption<"remarksAnalysisFilter", "remarks-analysis", "Inherit",
                         "Override analysis remark category">,
    Option<"remarksOutputFile", "remarks-output-file", "std::string", "\"\"",
           "Remark YAML destination; empty uses stderr, - uses stdout">,
    Option<"dumpTileIRBCPath", "dump-tile-ir-bc-path", "std::string", "\"\"",
           "Path to dump TileIR bytecode">,
    Option<"printCudaTileIR", "print-cuda-tile-ir", "bool", "false",
           "Print CUDA Tile IR before serialization">,
    Option<"dumpCudaTileIRPath", "dump-cuda-tile-ir-path", "std::string",
           "\"\"", "Path to dump CUDA Tile IR">,
  ];
  let dependentDialects = [
    "::mlir::nv_tensor_ir::TensorIRDialect",
    "::mlir::cuda_tile::CudaTileDialect"
  ];
}

#endif // TENSOR_IR_TRANSFORM_PASSES
