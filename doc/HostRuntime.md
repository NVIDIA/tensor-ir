# TensorIR Host Runtime

## Overview

A TensorIR artifact is a complete program: a native host object, a
device image, a table of host entrypoints, and an ordered table of device
kernels. The compiler lowers everything that happens on the CPU before and
between kernel launches into LLVM IR, compiles it ahead of time into a
relocatable ELF object, and embeds that object in the `TensorIRArtifact`. At
run time, `RuntimeExecutable` links the object in process with LLVM ORC and
calls the selected entrypoint. The generated host code computes launch grids,
sequences kernel launches, packs device parameters, and checks every value it
narrows. It launches each kernel through a callback that the runtime supplies.

AffineMap and LayoutPropagation both generate host code. The C++ runtime, the
C API, the Python bindings, and `tensor_ir-compiler` all execute artifacts
through the same entry points and calling convention.

### Design principles

- **One source for host and device.** Host control flow, launch grids,
  parameter packing, and argument validation come from the same MLIR module as
  the device kernels and are transformed in lockstep with them. Grid
  persistence, reduction loops, multi-kernel sequences, and host-computed views
  are ordinary host IR.
- **Invariants are verified in IR.** `nv_tensor_ir.launch` verifies each launch
  against the kernel's recorded signature and the device entry's parameters.
  Host-to-LLVM lowering checks every value before narrowing it. The object is
  audited for undefined symbols at compile time and again at load time.
- **The runtime is an execution substrate.** It loads the host object and the
  device image, checks caller arguments with a compiler-generated check entry,
  and launches kernels by ordinal when the host code asks. It does not compute
  grids or pack device parameters.
- **A stable public ABI over a private device ABI.** Callers pass
  `TensorIRArgLayoutV1` records in the entrypoint's logical order. The device
  parameter layout is specialized per kernel and visible only to the generated
  host code.

## Compilation Pipeline

Compilation runs the stages below. Device conversion and device serialization
are specific to the device backend; the host stages consume only
`nv_tensor_ir.launch` operations and the device entries they name. The builders
are in `lib/Compiler/CudaTile/Pipelines.cpp`.

| Stage | Builder | Passes |
| :--- | :--- | :--- |
| Graph analysis | `buildGraphAnalysisPipeline` | `materialize-default-strides`, `tir-disable-unaligned-tma-stores`, `tir-expand-ops`, `tir-resolve-dim-queries`, then `tile-analyzer` (LayoutPropagation) or `discover-iteration-space-info` (AffineMap) |
| Tile selection | `buildTileSelectionPipeline` | `tile-selection` (LayoutPropagation) |
| Program formation | `buildTensorIRTiledProgramFormationPipeline` | `tir-bufferize`, `tir-form-grid`, `tir-tile-reductions`, `tir-static-persistence` (static persistence only), `outline-tensor-ir-kernel` (LayoutPropagation) |
| Device conversion | `buildTensorToCudaTileConversionOnlyPipeline` | `convert-tensor-to-cuda-tile`, cleanup, `tir-cuda-tile-insert-gdc-wait` (conservative GDC insertion on SM90+) |
| Host lowering | `buildHostToLLVMPipeline` | `canonicalize`, `convert-scf-to-cf`, `tir-host-abi-bridge`, `tir-host-to-llvm`, `canonicalize`, `cse`, `tir-host-to-object` |
| Device serialization | `buildCudaTileCompilationPipeline` | `tir-cuda-tile-to-binary` |

The backend compiler (`CudaTileCompiler::compile`) runs the pipeline on a
clone of the input module and translates the result into a `TensorIRArtifact`.

### 1. Host entrypoints

Each `nv_tensor_ir.graph` becomes one host entrypoint. For LayoutPropagation,
`tir-bufferize` creates a destination-passing `func.func @<graph>_dispatch`
whose arguments are the graph inputs followed by one buffer per graph result.
It attaches `nv_tensor_ir.entrypoint_metadata`, which records the entrypoint
name (the graph name) and the logical signature, with result destinations
still listed as results. The entrypoint name determines the exported host
symbols and is the name by which runtimes select the entrypoint. Names must be
unique within a module.

### 2. Grid formation and outlining (LayoutPropagation)

`tir-form-grid` tiles the bufferized function onto a rank-one `scf.forall`
mapped to `#gpu.block<x>`. `tir-tile-reductions` materializes reduction loops,
and `tir-static-persistence` caps the grid at `sm-count * occupancy` and adds a
grid-stride loop over logical tiles. All of these computations stay in host
IR. `outline-tensor-ir-kernel` then moves each forall body into a `func.func`
marked `gpu.kernel` inside one shared `gpu.module`, and replaces the forall
with a synchronous `gpu.launch_func`:

```mlir
func.func @scale_dispatch(%a: memref<?xf32>, %scale: f32, %out: memref<?xf32>) {
  ...
  %tiles = arith.ceildivui %n, %c32 : index
  gpu.launch_func @kernels::@scale_kernel
      blocks in (%tiles, %c1, %c1) threads in (%c1, %c1, %c1)
      args(%a : memref<?xf32>, %scale : f32, %out : memref<?xf32>)
  return
}
gpu.module @kernels {
  func.func @scale_kernel(%a: memref<?xf32>, %scale: f32, %out: memref<?xf32>)
      attributes {gpu.kernel, nv_tensor_ir.kernel_metadata = ...} {
    // The forall induction variable becomes gpu.block_id x.
    return
  }
}
```

The launch preserves the grid's x dimension. The y and z grid dimensions and
all thread dimensions are unity; the device backend chooses the worker
configuration.

The outliner makes the forall body isolated from above. Constants and pure,
regionless scalar setup are rematerialized inside the kernel. Every other
captured value becomes a kernel argument, including views that the host
computes; captures are ordered stably by their earliest dependency on a host
function argument, with unmatched captures last. Kernel memrefs keep their
offsets: a static offset is part of the memref type, and a dynamic offset
becomes a device parameter. A dynamic grid bound inside the kernel becomes
`gpu.grid_dim x`.

Each kernel's `nv_tensor_ir.kernel_metadata` records its logical signature.
When the forall's upper bound is a constant in `[1, INT32_MAX]`, the metadata
also records `static_grid = [n, 1, 1]`, the grid of every launch of that
kernel.

#### Direct kernel launch

The `capture-all-function-arguments` option
(`cudaTile.captureAllFunctionArguments`) makes each kernel's parameters exactly
its host function's arguments, in order, including unused ones. Pure view
setup then runs inside the kernel, and outlining fails when a kernel needs any
other host-computed value; host memref arguments must have statically zero
offsets. When an artifact has one entrypoint and one kernel compiled this way
with a `static_grid`, a runtime can launch that kernel itself with the
entrypoint's arguments and the recorded grid, without running the native host
code. Only LayoutPropagation records static grids.

### 3. AffineMap host formation

AffineMap forms the device entry and its host function together during device
conversion. It creates `func.func @<entry>_dispatch` with
`nv_tensor_ir.entrypoint_metadata` and a single `nv_tensor_ir.launch`. The grid
is the product of the tile counts of the grid-mapped iteration-space
dimensions. Each tile count is `ceil(extent / tile)`, where the extent is read
with `memref.dim` from the argument that carries that iteration-space
dimension. Dimensions handled by device reduction loops do not contribute.
Static persistence launches a fixed grid on both host and device; AffineMap
requires those work counts to be statically known.

### 4. Device conversion and `nv_tensor_ir.launch`

Device conversion converts the outlined `gpu.module` into the backend's device
module and replaces each `gpu.launch_func` with `nv_tensor_ir.launch`. For CUDA
Tile, `convert-tensor-to-cuda-tile` produces a `cuda_tile.module` named
`@cuda_tile_<module>` (or `@cuda_tile_module` for an unnamed module):

```mlir
nv_tensor_ir.launch @cuda_tile_m::@scale_kernel
    blocks in (%tiles, %c1, %c1) threads in (%c1, %c1, %c1) shared %c0_i32
    args(%a, %scale, %out : memref<?xf32>, f32, memref<?xf32>)
```

A device launch passes logical scalar and memref arguments together with grid
and block dimensions and the dynamic shared memory size. Its verifier requires
the target to be a device entry (`cuda_tile.entry`) with
`nv_tensor_ir.kernel_metadata`, no clusters and no explicit stream, operand
types that match the metadata's logical signature, a constant grid equal to
the kernel's `static_grid` when one is recorded, and an expansion of the
operands into device parameters (see
[Device kernel parameters](#device-kernel-parameters)) equal to the device
entry's argument types. A launch invokes a synchronous host callback that
enqueues the kernel on the caller's stream and consumes the parameter table
before returning.

### 5. `tir-host-abi-bridge`

`buildHostToLLVMPipeline` first canonicalizes host functions and lowers SCF to
the `cf` dialect, because the bridge splits the block after each call between
host functions to branch on its status. The bridge
(`lib/Transform/HostAbiBridge.cpp`) then establishes the calling
convention between generated host code and the runtime:

1. **Runtime context and status.** Every defined top-level `func.func` gains a
   leading `!llvm.ptr` argument marked `nv_tensor_ir.runtime_context` and a
   leading `i32` status result; existing returns report success (`0`). Each
   call to a defined host function forwards the caller's context, and a
   nonzero status branches to a block that returns it, with `ub.poison` for
   the caller's other results.
2. **Public function contract.** Public host functions must return nothing,
   and their memref arguments must have statically zero offsets.
3. **Launch entry.** For each public function the pass exports
   `tensor_ir_host_entry_<name>_v1` with the `TensorIRHostEntryV1` signature
   `(runtime, args, argCount) -> i32`, where `<name>` is the entrypoint name
   from `nv_tensor_ir.entrypoint_metadata`, or the function symbol when the
   function has no metadata. The entry returns `-2` unless `argCount` equals
   the number of logical arguments. Otherwise it decodes the arguments, calls
   the original function, which becomes private, and returns its status.
4. **Check entry.** Beside each launch entry the pass exports
   `tensor_ir_check_support_<name>_v1` with the `TensorIRCheckEntryV1`
   signature. Every argument must have a runtime element type (`index` reads
   as `si64`, signless integers as signed) and every memref a strided layout;
   otherwise the pass fails.
5. **Export records.** The module attribute `nv_tensor_ir.host_entrypoints`
   lists an `#nv_tensor_ir.entrypoint_metadata<name, signature>` for every
   exported symbol, launch entries first, each with the logical signature.

The launch entry reads the `i`-th logical argument from the `i`-th
`TensorIRArgLayoutV1` record of `args`. For a memref, the data pointer becomes
both the allocated and the aligned pointer, and the offset is `0`. Static
extents and strides are constants of the memref type; dynamic extents come
from `shape`, and dynamic strides from `stride`, or are computed as contiguous
row-major strides when `stride` is `NULL`. For a scalar, the 64-bit `bits`
field is truncated to the type's width and bitcast for floating-point types.
The launch entry relies on the check entry having verified the arguments; a
mismatch other than the argument count is undefined behavior.

### 6. `tir-host-to-llvm`

`tir-host-to-llvm` (`lib/Transform/HostToLLVM.cpp`) replaces each
`nv_tensor_ir.launch` with an indirect call to the runtime's launch callback and
converts the host to the LLVM dialect. It requires the bridge's runtime
pointer argument and leading status result.

1. **Kernel ordinals.** A kernel's ordinal is its position among the device
   entries, counting from zero. Each launch passes the ordinal of its target
   entry.
2. **Launch storage.** Host code builds launch arguments in
   `runtime->launchStorage`, not on its own stack. Each host function views
   that memory as one `TensorIRLaunchConfigV1` followed by a parameter table,
   `struct { void *params[capacity]; int64_t values[capacity]; }`, sized for
   the function's largest launch. Because the callback consumes them
   synchronously, every launch site in every function reuses the storage. The
   pass defines the constant `tensor_ir_launch_storage_size_v1` with the size
   of the largest such view in the module.
3. **Range checks.** Grid and block dimensions and the dynamic shared memory
   size must lie in `[0, UINT32_MAX]`; otherwise the function returns `-5`.
   Device parameters are checked as described in
   [Device kernel parameters](#device-kernel-parameters); out-of-range values
   return `-2`. All checks run before narrowing and before the callback.
4. **Packing and callback.** Each device parameter value is stored in
   `values[i]` and its address in `params[i]`. The function then calls
   `runtime->launch(runtime->userData, ordinal, &config, params)`; a nonzero
   result makes it return `-3`.
5. **Dialect conversion.** `arith`, `affine`, `cf`, `func`, `memref`, `ptr`,
   and `ub` operations convert to LLVM, after host memref views are expanded
   into strided-metadata arithmetic. Device modules are recursively legal, so
   device code is untouched. Any unresolved conversion cast in host code
   fails the pass.

A lowered launch of the scale kernel, whose parameters are `a`'s data pointer
and dynamic extent, `scale`, and `out`'s data pointer and dynamic extent:

```mlir
llvm.mlir.global external constant @tensor_ir_launch_storage_size_v1(112 : i64) : i64
...
%storage = llvm.load %storage_field : !llvm.ptr -> !llvm.ptr  // runtime[4]
%params = llvm.getelementptr %storage[0, 1] : (!llvm.ptr) -> !llvm.ptr,
    !llvm.struct<(struct<(array<3 x i32>, array<3 x i32>, i32)>,
                  struct<(array<5 x ptr>, array<5 x i64>)>)>
...
llvm.store %config, %config_ptr : !llvm.struct<(...)>, !llvm.ptr
%table = llvm.load %runtime : !llvm.ptr -> !llvm.struct<(i32, i32, ptr, ptr, ptr)>
%user_data = llvm.extractvalue %table[2] : !llvm.struct<(i32, i32, ptr, ptr, ptr)>
%callback = llvm.extractvalue %table[3] : !llvm.struct<(i32, i32, ptr, ptr, ptr)>
%status = llvm.call %callback(%user_data, %ordinal, %config_ptr, %params)
    : !llvm.ptr, (!llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> i32
%ok = llvm.icmp "eq" %status, %c0_i32 : i32
llvm.cond_br %ok, ^continue, ^error  // ^error returns -3
```

### 7. `tir-host-to-object`

`tir-host-to-object` (`lib/Transform/HostToObject.cpp`) compiles the
host LLVM dialect into a relocatable object.

1. **Target.** `host-arch` (`native`, `x86_64`, `aarch64`) and `host-os`
   (`linux`, `windows`) select the triple. With `host-arch=native` the process
   triple supplies the architecture, operating system, and environment.
   Otherwise the environment is the process's when the operating systems match,
   and MSVC or GNU otherwise. The object format is always ELF, including for
   Windows, which avoids COFF relocation handling. The resolved triple is part
   of the compilation cache key.
2. **Code generation.** The LLVM dialect operations are moved (with
   `drop-host-ir=true`, as artifact compilation does) or cloned into a detached
   module without device modules or `nv_tensor_ir.*` argument attributes.
   Functions other than the exported entries get internal linkage; all are
   `nounwind` and keep frame pointers. The module is verified and emitted with
   PIC relocations, the small code model, and aggressive optimization.
3. **Closed world.** Any undefined symbol in the object fails compilation with
   `unsupported native host import: <symbol>`. Generated host code reaches
   the outside world only through the `TensorIRHostRuntimeV1` table.
4. **Packaging.** The object becomes a `DenseI8ResourceElementsAttr` under
   `nv_tensor_ir.host_object`, and the triple is recorded in
   `nv_tensor_ir.host_triple`.

### 8. Device serialization and artifact assembly

Device serialization writes the device module into a device image and collects
the kernel metadata in device-entry order, which is ordinal order. For CUDA
Tile, `tir-cuda-tile-to-binary` writes TileIR bytecode, or assembles a cubin
when `artifact-kind=cubin` and an assembler is available (falling back to
bytecode otherwise), sets each kernel's `uses_pdl` when the entry waits on a
grid dependency on SM90 or newer, and stores the result in
`nv_tensor_ir.cuda_tile_compilation`.

`translateToTensorIRArtifact` then builds the artifact from the device image and
target, one `Kernel` record per kernel in ordinal order (symbol, PDL flag,
static grid), the host object with its triple, and one `Entrypoint` record per
launch entry in `nv_tensor_ir.host_entrypoints`. Each entrypoint is named by its
symbol without `tensor_ir_host_entry_` and `_v1` and carries an argument
descriptor for every logical input and result.

## Compiler–Runtime ABI

`include/tensor_ir/Runtime/HostRuntimeAbi.h` defines the interface
between compiled host objects and the runtime. It is a C header so that any
runtime can implement it.

### Exported symbols

For an entrypoint named `<name>`, the host object exports:

| Symbol | Type | Purpose |
| :--- | :--- | :--- |
| `tensor_ir_host_entry_<name>_v1` | `TensorIRHostEntryV1` | Runs the host program and launches its kernels. |
| `tensor_ir_check_support_<name>_v1` | `TensorIRCheckEntryV1` | Checks arguments against the compiled signature without launching. |

The prefixes and suffix are available as `TENSOR_IR_HOST_ENTRY_PREFIX`,
`TENSOR_IR_CHECK_ENTRY_PREFIX`, and `TENSOR_IR_ENTRY_SUFFIX`. Every host object
also exports `tensor_ir_launch_storage_size_v1`
(`TENSOR_IR_LAUNCH_STORAGE_SIZE_SYMBOL`), a `const uint64_t` with the number of
bytes its launch entries need in `TensorIRHostRuntimeV1::launchStorage`. All
other symbols in the object are internal.

### Structures and function types

```c
#define TENSOR_IR_HOST_ABI_VERSION_1 1
#define TENSOR_IR_ARG_LAYOUT_VERSION_1 1

typedef struct TensorIRTensorViewLayoutV1 {
  void *data;
  int32_t ndim;
  int64_t *shape;      /* ndim extents */
  int64_t *stride;     /* ndim strides in elements, or NULL for contiguous */
  int64_t elementType; /* tensor_ir::rt::ElementType */
} TensorIRTensorViewLayoutV1;

typedef struct TensorIRScalarValueLayoutV1 {
  int64_t type;        /* tensor_ir::rt::ElementType */
  int64_t bits;        /* value bits in the low-order bytes */
} TensorIRScalarValueLayoutV1;

typedef struct TensorIRArgLayoutV1 {
  int64_t typeIndex;   /* TensorIRArgKind */
  union {
    void *pointer;
    TensorIRTensorViewLayoutV1 tensorView;
    TensorIRScalarValueLayoutV1 scalar;
  } value;
} TensorIRArgLayoutV1;

typedef struct TensorIRLaunchConfigV1 {
  uint32_t grid[3];
  uint32_t block[3];
  uint32_t dynamicSharedMemoryBytes;
} TensorIRLaunchConfigV1;

typedef int32_t (*TensorIRLaunchFnV1)(void *userData, uint32_t kernelOrdinal,
                                      const TensorIRLaunchConfigV1 *config,
                                      void *const *kernelParams);

typedef struct TensorIRHostRuntimeV1 {
  uint32_t structSize;       /* sizeof(TensorIRHostRuntimeV1) */
  uint32_t abiVersion;       /* TENSOR_IR_HOST_ABI_VERSION_1 */
  void *userData;            /* passed back to launch */
  TensorIRLaunchFnV1 launch; /* launches one device kernel */
  void *launchStorage;       /* where host code builds launch arguments */
} TensorIRHostRuntimeV1;

typedef int32_t (*TensorIRHostEntryV1)(const TensorIRHostRuntimeV1 *runtime,
                                       const TensorIRArgLayoutV1 *args,
                                       uint32_t argCount);

typedef const char *(*TensorIRCheckEntryV1)(uint32_t argLayoutVersion,
                                            const void *args, uint32_t count);
```

### Argument records

Both entries receive the arguments as a contiguous array in the entrypoint's
logical order: graph inputs first, then one destination per graph result.

```text
args: [ TensorIRArgLayoutV1 0 | TensorIRArgLayoutV1 1 | ... | TensorIRArgLayoutV1 N-1 ]

TensorIRArgLayoutV1:
┌───────────────────┬──────────────────────────────────────┐
│ typeIndex (int64) │ value (union, selected by typeIndex) │
└───────────────────┴──────────────────────────────────────┘

typeIndex                        value holds
TENSOR_IR_ARG_KIND_TENSOR  (2)   tensorView: data, ndim, shape, stride, elementType
TENSOR_IR_ARG_KIND_POINTER (1)   pointer: the data pointer of a tensor whose
                                 layout the compiled signature fixes completely
TENSOR_IR_ARG_KIND_SCALAR  (3)   scalar: type, bits

Tensor (typeIndex = TENSOR, rank R):
┌─────────┬──────┬───────────────┬─────────────────────┬─────────────┐
│ data    │ ndim │ shape         │ stride              │ elementType │
│ pointer │ (R)  │ (R extents)   │ (R strides, or NULL │             │
│         │      │               │  for contiguous)    │             │
└─────────┴──────┴───────────────┴─────────────────────┴─────────────┘

Scalar (typeIndex = SCALAR):
┌─────────────┬───────────────────────────────────────────────┐
│ type        │ bits: the value's bit pattern, right-justified│
│             │ in the low-order bytes                        │
└─────────────┴───────────────────────────────────────────────┘
```

A tensor record states its full shape, including static extents, because the
check entry compares them with the compiled type. Strides are in elements. A
bare pointer is accepted only for a memref with a static shape and no dynamic
strides.

The runtime's `tensor_ir::rt::Any` (`include/tensor_ir/Runtime/Types.h`) is
`TensorIRArgLayoutV1`, so the runtime passes its `PackedArgs` array to the
generated code in place. Any change to these records requires a new
`TENSOR_IR_ARG_LAYOUT_VERSION`.

### Check entry

`tensor_ir_check_support_<name>_v1(TENSOR_IR_ARG_LAYOUT_VERSION_1, args, count)`
returns `NULL` when the arguments satisfy the compiled signature. Otherwise it
returns a NUL-terminated message, prefixed with `operand <i>: ` for
per-operand criteria, describing the first criterion that fails. The message
is a constant in the host object and stays valid until the object is unloaded.
The check never dereferences a data pointer, so it can run before device
memory is allocated and without a GPU.

The criteria, in order:

1. The layout version is `TENSOR_IR_ARG_LAYOUT_VERSION_1`, and `count` equals
   the number of logical arguments.
2. A scalar operand is a `SCALAR` record with the compiled element type.
3. A memref operand is a `TENSOR` record, or a `POINTER` record where the
   signature fixes the whole layout. A tensor record has the compiled rank and,
   for a nonzero rank, a non-null `shape`. Every extent is nonnegative, and
   static extents equal the compiled ones.
4. A supplied stride array has nonnegative entries. For an identity layout
   every stride equals the contiguous row-major stride computed from the
   extents; for an explicit strided layout every static stride equals the
   compiled one. A `NULL` stride array is read as contiguous strides and
   checked the same way. Strides of dimensions with extent `1` are not
   compared. A shape whose contiguous strides overflow `int64_t` is rejected.
5. The tensor record has the compiled element type.
6. When the `alignment` of the argument's `#nv_tensor_ir.mem_layout` is
   greater than 1, the data pointer is a multiple of it. A null data pointer passes, so empty tensors
   may have null pointers.

### Device kernel parameters

The device parameter list is private to each artifact: the generated host code
builds it and the generated kernel consumes it. Each logical launch operand
expands as follows.

| Operand | Device parameters, in order |
| :--- | :--- |
| Memref | Aligned data pointer; the offset in elements if the offset is dynamic; each dynamic extent; each dynamic stride, only for an explicit non-identity layout. |
| `index` scalar | The value narrowed to `i32`. |
| Other scalar | The value at its own width, reinterpreted as signless. |

Static offsets, extents, and strides are encoded in the kernel and consume no
parameters; a static offset must fit in a signed 32-bit integer. Identity
layouts derive strides from extents in the kernel. The host passes the aligned
pointer without applying the offset; the kernel applies it. Before narrowing,
the host code checks dynamic extents against `[0, INT32_MAX]` and dynamic
offsets, dynamic strides, and `index` scalars against
`[INT32_MIN, INT32_MAX]`, returning `-2` on failure.

### Launch callback

The host code calls
`runtime->launch(runtime->userData, ordinal, &config, params)` once per kernel
launch. `ordinal` indexes the artifact's kernel table, `config` holds the grid,
block, and dynamic shared memory size, and `params` is a `void **` table in the
layout the CUDA driver expects for `kernelParams`, each entry pointing at one
parameter value. `config`, `params`, and the values `params` points to lie in
`runtime->launchStorage` and are valid only during the call. The callback must
enqueue the launch and stop reading them before returning, because the host
code reuses the storage for the next launch. It returns `0` on success and nonzero on failure, and it must
not unwind through the host code.

### Status codes

| Code | Meaning | Produced by |
| :---: | :--- | :--- |
| `0` | The host program and all of its launches succeeded. | Launch entry |
| `-1` | ABI version or `structSize` mismatch. | Reserved; the runtime resolves only `_v1` symbols. |
| `-2` | `argCount` mismatch, or a device extent, offset, stride, or `index` scalar outside its 32-bit range. | Launch entry, host code |
| `-3` | The launch callback returned nonzero. | Host code |
| `-4` | Invalid kernel ordinal. | Reserved; the runtime callback validates the ordinal and reports failure, which the host code returns as `-3`. |
| `-5` | A grid or block dimension or the dynamic shared memory size is negative or exceeds `UINT32_MAX`. | Host code |

Other nonzero values indicate execution failure.

### Execution invariants

- `runtime` and `runtime->launch` are required; `runtime->launchStorage` is
  required when `tensor_ir_launch_storage_size_v1` is nonzero; `args` is
  required when `argCount` is nonzero.
- `launchStorage` holds at least `tensor_ir_launch_storage_size_v1` bytes,
  aligned for pointers and `int64_t`. Memory that the runtime initializes lets
  MemorySanitizer accept what an instrumented callback reads from it, because
  the host object is not instrumented.
- The host code does not retain `runtime`, `userData`, `args`, or any pointer
  reachable from them after it returns.
- Neither the host code nor the callback unwinds across the ABI boundary.
- The host code performs no heap allocation and imports no symbols; its only
  side effects are callback invocations.

## Artifact Format

`lib/Artifact/Schema/Artifact.fbs` defines the serialized artifact
(file identifier `TIR2`). Readers accept only version 5.

| Field | Contents |
| :--- | :--- |
| `module_name` | Name of the compiled module. |
| `arch` | Kernel SM target and its portability (`Portable`, `FamilyPortable`, `ArchConditional`). |
| `device_module` | One device image with every kernel: a `Cubin`, or `TileIRBytecode` with its version when known. |
| `kernels` | Device kernels in ordinal order: symbol, `uses_pdl`, and optional `static_grid`. |
| `host_module` | Required native host object: ELF bytes and target triple. |
| `entrypoints` | Host entrypoints: name and logical argument descriptors (inputs then results). |
| `remarks_yaml` | LLVM optimization remarks captured during device compilation. |

`TensorIRArtifact::create` validates the contents: a nonempty device image, at
least one kernel and one entrypoint, unique nonempty kernel and entrypoint
names, static grid dimensions of at least 1, and a host object with a triple.
Host entrypoints and device kernels have independent counts and signatures; one
entrypoint may launch several kernels. The device image may be portable across
GPUs, but the host object runs only on the architecture, operating system, and
calling convention it was compiled for.

## Host Runtime

The runtime lives in `include/tensor_ir/Runtime/RuntimeExecutable.h`
and `lib/Runtime/`.

### `RuntimeExecutable` lifecycle

`RuntimeExecutable` owns one entrypoint's native host code and the artifact's
loaded device kernels, and shares ownership of the artifact.

- **`create(artifact, entrypoint)`** selects the entrypoint by name. An empty
  name selects the only entrypoint of a single-entrypoint artifact; an unknown
  name, or an empty name with several entrypoints, fails with the list of
  available names. It loads the host object and resolves both of the
  entrypoint's symbols. It makes no CUDA calls, which lets deviceless
  ahead-of-time planning call `checkSupport`.
- **`launchStorageSize()`** returns the number of bytes of launch storage
  every launch needs. The static `readLaunchStorageSize(artifact)` returns the
  same value from the artifact's host object without loading it, for callers
  that size their buffers before they create an executable.
- **`checkSupport(args)`** runs the check entry and reports a mismatch as
  `ConstraintNotSatisfied` with the check entry's message.
- **`load()`** requires a current CUDA context. It rejects a device that is
  incompatible with the artifact's target and loads the device kernels. It
  fails if the kernels are already loaded, and leaves no device code loaded on
  failure.
- **`launch(args, launchStorage, stream)`** rejects launch storage that holds
  fewer than `launchStorageSize()` bytes, or that is null or not aligned to
  `LaunchStorage::kAlignment` when that size is nonzero, as `InvalidArgument`.
  It returns `NotInitialized` before a successful `load()`. It runs the check
  entry, reporting a mismatch as `InvalidArgument`, then invokes the launch
  entry. It performs no host allocation on success, and success means the work
  was submitted, not that it completed.
- **`unload(executable)`** destroys the executable and returns the status of
  unloading its CUDA library. The destructor unloads and discards the status.

Const methods may run concurrently with each other; `load()` must not run
concurrently with any other method of the same executable. The caller owns the
launch storage and may reuse it across launches, but concurrent launches must
use distinct storage. The owner keeps the executable alive until submitted work
completes and every CUDA graph that captured its launches is destroyed. The
CUDA library and kernel handles are context-independent, so CUDA loads them
lazily into each context that launches them. An executable is valid only on
devices with the compute capability it was loaded for.

### Loading native host code

`NativeHostModule::load` validates the host object and links it into the
process with LLVM ORC:

1. The recorded triple must match the process in architecture and operating
   system, and in environment on Windows, and must name the ELF object format.
   ELF does not encode the calling convention's operating system, so this
   check relies on the recorded triple.
2. The bytes must parse as a relocatable ELF object with the process's
   architecture and endianness and must contain no undefined symbols.
3. A process-wide `NativeHostLoader` owns an `ExecutionSession` with an
   `ObjectLinkingLayer` over an in-process memory manager, with no platform
   plugins and no process-symbol search. Each module gets a fresh bare
   `JITDylib` named `tensor_ir_host_<n>`, so identical symbol names from
   different artifacts never collide.
4. The value of `tensor_ir_launch_storage_size_v1` is read from its section in
   the object before linking. `RuntimeExecutable::readLaunchStorageSize` reads
   it the same way.
5. The module resolves `tensor_ir_host_entry_<name>_v1` and
   `tensor_ir_check_support_<name>_v1`. A missing symbol, including the launch
   storage size, returns `NotFound`.

`NativeHostModule::invoke(userData, launch, args, storage)` calls the launch
entry. It zero-fills the caller's launch storage so that MemorySanitizer builds
accept the launch arguments the uninstrumented host code writes there, and
builds the `TensorIRHostRuntimeV1` table around it.

Destroying a `NativeHostModule` removes its resource tracker, which unmaps its
code, and removes its `JITDylib` from the session.

### Loading device code

`RuntimeExecutable::load` loads the artifact's device image as a single CUDA
library and resolves every kernel record by symbol; the position of a handle
matches the kernel's ordinal. A cubin is loaded directly. TileIR bytecode is
first checked against the driver version, which must support the CUDA Toolkit
version that the bytecode version targets, and is then loaded with every
kernel's compilation forced. When the driver reports the bytecode unsupported,
the bundled TileIR assembler compiles it for the device's architecture and the
resulting cubin is loaded. Other driver failures are returned unchanged.

### Launching

`RuntimeExecutable::launch` calls `NativeHostModule::invoke` with a
stack-allocated launch context (the loaded kernels, their records, the stream,
and a status) as `userData` and `launchNative` as the callback. The
callback rejects an out-of-range ordinal or a null configuration, launches the
kernel otherwise, records the resulting status in the context, and returns `-3`
on failure. After the entry returns, a failure recorded by the callback is
returned first, so a CUDA error surfaces as itself rather than as status `-3`.
Any other nonzero entry status becomes `InvalidArgument("Native host entry
failed with status <n>")`.

A launch with a zero grid dimension succeeds without calling CUDA. Otherwise
the kernel is launched with `cuLaunchKernelEx` on the caller's stream, which
every launch of the entrypoint shares, with the cluster scheduling policy
preference set to `CU_CLUSTER_SCHEDULING_POLICY_SPREAD`. When the kernel's
`uses_pdl` flag is set, the launch also sets
`CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION`; such kernels wait on
the preceding grid before touching global memory, so the launch may overlap
the previous grid in the stream.

### API surfaces

| Surface | Create (host only) | Load device code | Check | Launch |
| :--- | :--- | :--- | :--- | :--- |
| C++ | `RuntimeExecutable::create` | `load` | `checkSupport` | `launch` |
| C | `mlirTensorIRArtifactCreateRuntimeKernel` | `mlirTensorIRRuntimeKernelLoad` | `mlirTensorIRRuntimeKernelCheckSupport` | `mlirTensorIRRuntimeKernelLaunch` |
| Python | `Artifact.create_kernel` | `RuntimeKernel.load` | `RuntimeKernel.check_support` | `RuntimeKernel.launch` |

Each surface takes launch storage from its caller. The C launch takes a buffer
of at least `mlirTensorIRRuntimeKernelGetLaunchStorageSize` bytes. A Python
`RuntimeKernel` allocates one buffer when it is created and reuses it for every
launch; launches hold the GIL, so they never overlap on one kernel. A kernel
library that integrates TensorIR can report the launch storage size as a host
workspace requirement and take the storage from the host workspace it passes
to each launch.

Python's `Artifact.load(entrypoint)` combines `create_kernel` and `load`.
`tensor_ir-compiler` selects the entrypoint named after the graph it compiles.
The C check reports a constraint mismatch as success with `supported=false`
and passes the reason to an optional callback; Python returns a
`SupportResult` that is falsy on a mismatch and carries the reason.
