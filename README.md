# TensorIR Compiler

## Early Release Status

TensorIR is being released early so the community can evaluate the project,
provide feedback, and engage with the API and development direction.

This release is not yet intended as a performance benchmark or
production-performance commitment. Performance may vary across workloads,
configurations, hardware, and compiler versions as we continue to mature code
generation, heuristics, autotuning, validation, and integration.

We welcome issue reports, feedback on usability and supported workflows, and
contributions that help improve the project.

## Building TensorIR Compiler

### Prerequisites

Required:
- CMake 3.20.0 or later
- C++17 compatible compiler
- CUDA Toolkit 13.3 or later and a compatible NVIDIA driver
- Python 3.10 or later
- Ninja build system

CUDA Toolkit 13.1 can be used for kernels supported by the compatibility
bytecode format by passing `--bytecode-version=compatibility`; the default
compiler and test workflow requires CUDA Toolkit 13.3 or later.

Python bindings (enabled by default):
- Python development headers
- nanobind 2.9 or later

Pass `-DTENSOR_IR_ENABLE_BINDINGS_PYTHON=OFF` to build only the compiler
without these Python binding dependencies.

Python DSL profiling (optional):
- cuda-python
- cupti-python

Testing/examples:
- pytest and PyTorch, validated with pytest 8.3.4 and PyTorch 2.10

### Quick Start

TensorIR Compiler depends on [CUDA Tile IR](https://github.com/NVIDIA/cuda-tile)
for GPU code generation. LLVM and MLIR are located through CMake config packages
using `find_package(MLIR CONFIG)` and `find_package(LLVM CONFIG)`. When
`TENSOR_IR_DOWNLOAD_LLVM=OFF`, set `MLIR_DIR` to the directory containing
`MLIRConfig.cmake`, or override package discovery using another method supported
by CMake's
[`find_package` command](https://cmake.org/cmake/help/latest/command/find_package.html).

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --target tensor_ir-compiler tensor_ir-opt tensor_ir_python_bindings --parallel 32
```

### Build Options

| Option | Description |
|--------|-------------|
| `-DTENSOR_IR_CUDA_TILE_SOURCE_URL=<url>` | Override the pinned CUDA Tile source archive |
| `-DTENSOR_IR_DOWNLOAD_LLVM=ON/OFF` | Download the pinned LLVM source (default: `ON` for top-level builds) |
| `-DTENSOR_IR_LLVM_SOURCE_URL=<url>` | LLVM source archive URL; accepts a cached `file://` URL |
| `-DTENSOR_IR_LLVM_USE_GIT=ON/OFF` | Fetch LLVM from Git instead of the source archive (default: `OFF`) |
| `-DTENSOR_IR_LLVM_GIT_REPOSITORY=<url>` | LLVM Git repository used when `TENSOR_IR_LLVM_USE_GIT=ON` |
| `-DMLIR_DIR=<path>` | MLIR package directory used when LLVM downloading is disabled |
| `-DTENSOR_IR_ENABLE_BINDINGS_PYTHON=ON/OFF` | Build the TensorIR Python bindings (default: `ON`) |
| `-DTENSOR_IR_ENABLE_STABLEHLO=ON/OFF` | Fetch StableHLO and register the StableHLO and CHLO dialects (default: `ON`) |
| `-DTENSOR_IR_STABLEHLO_SOURCE_URL=<url>` | Override the pinned StableHLO source archive URL; accepts a cached `file://` URL |
| `-DTENSOR_IR_STABLEHLO_GIT_REPOSITORY=<url>` | Fetch the pinned StableHLO commit from this Git repository instead of a source archive |
| `-DTENSOR_IR_INCLUDE_TESTS=ON/OFF` | Build test-only passes and configure the lit suite (default: `ON`) |
| `-DTENSOR_IR_CUDART_LINKAGE=DYNAMIC/STATIC` | Dynamically load cudart or link `CUDA::cudart_static` (default: `DYNAMIC`) |
| `-DCMAKE_BUILD_TYPE=Release` | Build type (Release/Debug/RelWithDebInfo) |

To use an existing compatible LLVM installation:

```bash
cmake -S . -B build -G Ninja \
  -DTENSOR_IR_DOWNLOAD_LLVM=OFF \
  -DMLIR_DIR=/path/to/llvm/lib/cmake/mlir
```

The build produces:

- `build/bin/tensor_ir-compiler`
- `build/bin/tensor_ir-opt`
- `build/python_packages/nv_tensor_ir` (when Python bindings are enabled)

To use the Python bindings or DSL directly from the build tree, run from the
repository root with:

```bash
export PYTHONPATH="$PWD/build/python_packages:$PYTHONPATH"
```

The Python package contains both the lower-level MLIR bindings under
`nv_tensor_ir._mlir` and the DSL under `nv_tensor_ir.dsl`.

`cmake --install build` installs:

- `bin/tensor_ir-compiler`
- `bin/tensor_ir-opt`
- `python_packages/nv_tensor_ir` (when Python bindings are enabled)

Use `cmake --install build --prefix <install-prefix>` to install into a
user-writable directory. Add `<install-prefix>/python_packages` to
`PYTHONPATH` to import the installed Python package.

## Usage

`tensor_ir-compiler` compiles a graph into a serialized TensorIR artifact, or
with `--output-type=mlir` into lowered MLIR. With `--run`, it also launches the
artifact once on the current CUDA device and can verify and benchmark it, which
requires an NVIDIA GPU and a compatible driver. The tool reads the input from
stdin when no input file is given, reports errors on stderr, and exits with a
nonzero status on failure.

It writes only the outputs it is asked for:

- `-o <path>` writes the serialized TensorIR artifact when the tool succeeds.
  Without `-o`, no artifact is written.
- `--report=<path>` writes a JSON report. `compilation` describes the compiled
  or loaded artifact, and `run` records any run, verification, and benchmark.

Either path may be `-` for stdout, but only one output can use stdout,
including `--remarks-output-file`, `--dump-ir`, and `--dump-tileir-bc`.

### Print Lowered MLIR

```bash
build/bin/tensor_ir-compiler \
  test/Integration/Compiler/add_dynamic.mlir --tile-size=8x8 --output-type=mlir
```

`--output-type=mlir` runs the compiler pipeline configured by the compiler
options and writes the result to `-o`, or to stdout without `-o`. The output
holds the CUDA Tile device module and the host program in the LLVM dialect; the
pipeline stops before the host object and device binary are emitted, so no
assembler or GPU is needed. `--run`, `--artifact`, `--report`, `--remarks`,
`--remarks-output-file`, `--dump-ir`, `--dump-tileir-bc`, and
`--print-cuda-tile-ir` cannot be combined with it.

### Split Input and Diagnostic Verification

With `--split-input-file`, the tool splits the input at `// -----` lines and
processes each chunk independently. With the default `--output-type=artifact`,
each chunk is compiled, and run when `--run` is given; options that name one
artifact or file for the whole input, such as `-o`, `--report`, `--artifact`,
`--input-prefix`, and `--output-prefix`, cannot be combined with it. With
`--output-type=mlir`, the outputs of the chunks are separated with the same
marker. `--verify-diagnostics` checks the emitted diagnostics against
`expected-error`, `expected-warning`, and similar comments in the input, as in
`mlir-opt`, and works with either output type.

### Compile MLIR to a TensorIR Artifact

```bash
build/bin/tensor_ir-compiler \
  test/Integration/Compiler/add_dynamic.mlir --tile-size=8x8 \
  --print-ir-after-all -o add_dynamic.tir
```

### Run and Verify on a GPU

```bash
build/bin/tensor_ir-compiler \
  test/Integration/Compiler/add_dynamic.mlir \
  --dynamic-dims=16,8 --dynamic-strides=8 --tile-size=8x8 \
  --run --verify --report=report.json
```

A failed verification is reported as an error, and the report records the
mismatch counts, the maximum errors, and the first mismatching elements of each
output.

`--dynamic-dims` and `--dynamic-strides` provide runtime values for `?`
dimensions and strides by tensor dimension position, and the same values are
reused across tensors. When a dynamic dimension position exceeds the supplied
list, the last dimension value is reused. A non-empty dynamic-stride list must
provide a value for every dynamic stride position; if `--dynamic-strides` is
omitted, dynamic strides are inferred as packed strides. `--tile-size` controls
compiler tiling; it is not a runtime problem-size option.

### Command-Line Options

The options below cover the common workflows. For the complete option list and
defaults, run `build/bin/tensor_ir-compiler --help`.

**General:**
- `--artifact=<path>` - Launch an artifact written by `-o` instead of compiling
  the input, which still provides the graph signature and the reference
  implementation; compiler options cannot be combined with it

**Compilation:**
- `--dump-ir=<path>` - Dump lowered CUDA Tile dialect MLIR
- `--dump-tileir-bc=<path>` - Dump Tile IR bytecode after compilation
- `--bytecode-version=<version>` - Tile IR bytecode target: `default`,
  `current`, or `compatibility`. The default target is
  `max(compatibility, 13.3)`.
- `--codegen-strategy=<strategy>` - TensorIR-to-CUDA-Tile lowering path:
  `layout-propagation` (default) or `affine-map`
- `--host-arch=<native|x86_64|aarch64>` - Architecture for native host functions;
  `native` uses the current process target
- `--host-os=<linux|windows>` - Host operating system for an explicit host
  architecture. Executable artifacts always include native host code.
- `--kernel-target=<sm_XX[a|f]>` - Target GPU architecture (for example,
  `sm_100`, `sm_100a`, or `sm_100f`); defaults to the family target of the
  current device (its portable target before SM100) with `--run`, and to the
  SM100 family target `sm_100f` otherwise
- `--tile-size=<MxN>` or `<MxNxK>` - Tile sizes for kernel tiling
- `--print-ir-after-all` - Print IR after each pass; ignored when
  `--print-ir-tree-dir` is set
- `--print-ir-tree-dir=<dir>` - Dump per-pass IR snapshots to a directory;
  takes precedence over `--print-ir-after-all`
- `--reproducer-dir=<dir>` - Dump one MLIR reproducer for each compiler
  pipeline into a unique directory derived from `<dir>`
- `--timing` - Show pass timing information

For tool command lines, `TIR_OVERRIDE_OPTIONS` can add, remove, reorder, or
replace command-line options before they are parsed. For example,
`TIR_OVERRIDE_OPTIONS=+dump-tileir-bc=/tmp/out.bc` adds
`--dump-tileir-bc=/tmp/out.bc` when it is absent. This environment override is
not consulted by the compiler libraries or APIs.

**Execution:** `--run` launches the kernel once on the current CUDA device.
The options that configure the run, such as `--verify`, `--input-prefix`,
`--output-prefix`, `--benchmark`, and `--report-tensors`, require `--run`;
`--help` lists them under "TensorIR Compiler Tool Run Options".

### CUDA Tile Optimization Remarks

Enable CUDA Tile optimization remarks to inspect backend instruction selection,
missed optimization opportunities, and analysis results. TensorIR collects these
remarks from `tileiras` as LLVM remark YAML:

```bash
build/bin/tensor_ir-compiler \
  test/Integration/Compiler/add_dynamic.mlir --tile-size=8x8 \
  --remarks=all --remarks-output-file=remarks.yaml
```

Remark collection requires a `tileiras` executable that supports the remark
options and the selected bytecode version. Set `--tileiras-path=/path/to/tileiras`
to use a specific executable; an invalid explicit path fails without falling
back to another assembler. Otherwise, TensorIR checks `bin/tileiras` under the
CUDA toolkit selected by `--cuda-toolkit-path` or, when unset, `CUDA_ROOT`, then
searches `PATH`.

#### Filters and Output

`--remarks` selects a category: `none` (default), `all`, `memory`, or `tensorcore`.
Choose a category for an individual remark kind with `--remarks-passed`,
`--remarks-missed`, `--remarks-failed`, or `--remarks-analysis`. Each defaults to
`inherit`, which uses the global category; an explicit `none` disables that kind.
For example:

- `--remarks=all --remarks-passed=none` collects every kind except passed remarks.
- `--remarks-missed=memory` collects only missed memory remarks with the global
  default of `none`.

Remarks go to stderr by default. Use `--remarks-output-file=<path>` to write a
file or `--remarks-output-file=-` for stdout, unless another output already
writes to stdout. Setting a destination alone does not enable
remarks. TensorIR forwards the backend YAML unchanged, including
backend diagnostic records; backend warnings and errors remain on stderr.

Collecting remarks runs the assembler once, even for a TileIR artifact, and
preserves the requested artifact kind. Missing or incompatible assemblers,
assembly failures, and output errors fail compilation.

#### Library APIs

For a parsed MLIR `module`, configure Python compilation with `CompileOptions`:

```python
from nv_tensor_ir import runtime as rt

options = rt.CompileOptions()
options.remarks = rt.RemarkCategory.ALL
options.remarks_output_file = "remarks.yaml"
artifact = rt.compile(module, options=options)
remarks_yaml = artifact.get_remarks()
```

Keyword arguments also accept lowercase category names, for example
`rt.compile(module, remarks="memory", remarks_missed="none")`. The Python options
`tileiras_path` and `cuda_toolkit_path` select the assembler and CUDA toolkit.
In C++, set `CompilerInvocation::optimizationRemarks` using
`OptimizationRemarkOptions`.

`Artifact.get_remarks()` and the DSL's `CudaTileCompiledKernel.get_remarks()`
return the captured YAML, or an empty string when no records were captured.
Artifact copying and serialization preserve the YAML, and artifact equality
includes it.

Enabling remarks forces DSL compilation to run again, even when a matching
artifact is cached. The resulting artifact is not added to the cache.

### Example MLIR Inputs

Static-shape matmul:

```mlir
module {
  nv_tensor_ir.graph @matmul_f32_static(
    %a: tensor<8x8xf32>,
    %b: tensor<8x8xf32>) -> (
      tensor<8x8xf32>) {
    %c = "nv_tensor_ir.matmul"(%a, %b) :
      (tensor<8x8xf32>,
       tensor<8x8xf32>) ->
      tensor<8x8xf32>
    results %c : tensor<8x8xf32>
  }
}
```

Dynamic-shape pointwise add:

```mlir
module {
  nv_tensor_ir.graph @add_dynamic_shape(
    %a: tensor<?x?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, 1]>},
    %b: tensor<?x?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, 1]>}
  ) -> (tensor<?x?xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [?, 1]>}) {
    %add = add %a, %b : tensor<?x?xf32>
    results %add : tensor<?x?xf32>
  }
}
```

More runnable MLIR examples are available under
`test/Integration/Compiler/`. Most of these files hold several graphs separated
by `// -----` lines, so run them with `--split-input-file`:

```bash
build/bin/tensor_ir-compiler \
  test/Integration/Compiler/matmul.mlir --split-input-file --run --verify
```

### Python Bindings

The OSS build packages TensorIR MLIR Python bindings under
`build/python_packages/nv_tensor_ir`. These bindings can register the TensorIR
dialect, build or parse TensorIR MLIR modules, and compile an MLIR module
operation through the OSS TensorIR extension. Runtime launch accepts
DLPack-compatible tensors; the example below uses PyTorch only as one tensor
provider.

At launch, callers must provide CUDA-accessible DLPack tensors that match the
compiled argument shapes, data types, and layouts. The runtime does not validate
every mismatch before launching the kernel.

```python
import torch

from nv_tensor_ir._mlir import ir
from nv_tensor_ir._mlir.dialects import nv_tensor_ir

mlir_text = """
module {
  nv_tensor_ir.graph @add_op(
    %a: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>},
    %b: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
  ) -> (tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
    %out = add %a, %b : tensor<8x8xf32>
    results %out : tensor<8x8xf32>
  }
}
"""

with ir.Context() as ctx, ir.Location.unknown(ctx):
    nv_tensor_ir.register_dialect(ctx, load=True)
    module = ir.Module.parse(mlir_text)

    assert nv_tensor_ir.can_compile(module, tile_sizes=[8])
    with nv_tensor_ir.compile(module, tile_sizes=[8]) as artifact:
        assert artifact.get_bytecode()

        a = torch.randn((8, 8), device="cuda", dtype=torch.float32)
        b = torch.randn((8, 8), device="cuda", dtype=torch.float32)
        out = torch.empty_like(a)

        with artifact.load() as kernel:
            kernel.launch(a, b, out)
```

By default, TensorIR targets `max(compatibility, 13.4)`. To request the
compatibility bytecode target explicitly, pass a `CompileOptions` object:

```python
options = nv_tensor_ir.CompileOptions()
options.tile_sizes = [8]
options.bytecode_version = nv_tensor_ir.BytecodeVersion.compatibility()
artifact = nv_tensor_ir.compile(module, options=options)
```

Compilation and deserialization return an `Artifact`, the Python counterpart
of C++ `TensorIRArtifact`. It holds a native host object and a device image
containing either TileIR bytecode or a cubin; `artifact.get_bytecode()` returns
the device image bytes.

Compilation and deserialization do not load host or device code.
`artifact.create_kernel()` creates an independently owned `RuntimeKernel` with
only its host code loaded. It needs no GPU or CUDA context, and
`kernel.check_support(...)` works immediately. `kernel.load()` then loads the
device code that launches require; the caller must make the target device's
CUDA context current. Loading may compile device bytecode or fail if the
artifact targets an incompatible GPU. `artifact.load()` does both steps and
returns a ready-to-launch kernel. Use a context manager or `kernel.destroy()`
to unload a kernel. Destroying the artifact does not invalidate kernels already
created from it.

A compiled `artifact` can be serialized and written to disk, so a separate
runtime process can load and launch it later without depending on the
compiler at all:

```python
# Host/compile-time process: compile once, persist the result.
with open("add_op.tirartifact", "wb") as f:
    f.write(artifact.serialize())
```

```python
# Runtime process: deserialize the artifact, then explicitly load its code.
with open("add_op.tirartifact", "rb") as f:
    artifact = nv_tensor_ir.Artifact.deserialize(f.read())
a = torch.randn((8, 8), device="cuda", dtype=torch.float32)
b = torch.randn_like(a)
out = torch.empty_like(a)
with artifact.load() as kernel:
    kernel.launch(a, b, out)
```

### Python DSL

The OSS build also packages a lightweight Python DSL under `nv_tensor_ir.dsl`.
The DSL traces a Python kernel into TensorIR MLIR, compiles it through the same
OSS compiler path, and runs it with DLPack-compatible tensors. Use
`tir.TensorSpec` with `tir.DataType` to compile from metadata without
allocating framework tensors.

```python
import torch

from nv_tensor_ir import dsl as tir


USE_GELU = True


@tir.kernel
def fused_gemm_epilogue(a, b, bias, residual):
    x = a @ b + bias
    if USE_GELU:  # Static control flow, resolved while tracing.
        x = tir.gelu_approx_tanh(x)
    return x + residual


a = torch.randn((128, 64), device="cuda")
b = torch.randn((64, 128), device="cuda")
bias = torch.randn((128, 128), device="cuda")
residual = torch.randn_like(bias)
output = torch.empty_like(bias)

compiled = tir.compile(
    fused_gemm_epilogue,
    a,
    b,
    bias,
    residual,
    output=output,
    tile_sizes=(64, 64),
)
compiled.run(a, b, bias, residual, output=output)
```

To reuse compiled artifacts across equivalent DSL compilations, create a
`ArtifactCache` and pass it to `tir.compile`. The cache is explicit: omitting
`artifact_cache` disables cache lookup and insertion.

```python
artifact_cache = tir.ArtifactCache()
compiled = tir.compile(
    fused_gemm_epilogue,
    a,
    b,
    bias,
    residual,
    output=output,
    tile_sizes=(64, 64),
    artifact_cache=artifact_cache,
)
# Alternatively, use tir.calculate_cache_key(compiled.module, ...) to get the
# cache key used for this compilation when managing the cache manually.

# ... reuse artifact_cache in later tir.compile calls ...

artifact_cache.flush()
```

The Python DSL provides a simple built-in profiling utility. Run the compiled
kernel using the `run_profile` method, and it will print the kernel
execution-time statistics after the run completes.

```python
compiled.run_profile(
    a, b, bias, residual, output=output,
    warmup=2,
    iterations=50,
)
```

Will output:

```
[TENSOR_IR_PROFILE] kernel_fused_gemm_epilogue: calls=50, min=28.320 us, max=28.992 us, median=28.672 us, avg=28.667 us, outliers=0
```


## Testing

After configuring the generated OSS tree, run the compiler sample MLIR, Python
binding, and DSL smoke tests with:

```bash
cmake --build build --target check-tensor-ir
```

The target sets the test `PYTHONPATH` and points the tests at the build-tree
`tensor_ir-compiler`. The smoke tests launch kernels and require a compatible
NVIDIA GPU and driver.

## License

TensorIR-owned source files are distributed under
`Apache-2.0 WITH LLVM-exception`, as identified by the SPDX headers in each
file. CUDA Tile is fetched from its upstream repository and distributed under
its own license.
