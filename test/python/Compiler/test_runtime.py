# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

# RUN: %pytest %s

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

import pytest

from nv_tensor_ir import runtime as tensor_ir_runtime
from nv_tensor_ir._mlir import ir
from nv_tensor_ir._mlir.dialects import nv_tensor_ir


class _FakeNativeKernel:
    def __init__(self, unload_error: str | None = None) -> None:
        self.check_support_calls = []
        self.launch_calls = []
        self.load_calls = 0
        self.unload_calls = 0
        self.unload_error = unload_error

    def load(self) -> None:
        self.load_calls += 1

    def unload(self) -> None:
        self.unload_calls += 1
        if self.unload_error is not None:
            raise RuntimeError(self.unload_error)

    def check_support(self, args):
        self.check_support_calls.append(args)
        return True, None

    def launch(self, args, stream=None) -> None:
        self.launch_calls.append((args, stream))


class _FakeNativeArtifact:
    def __init__(self) -> None:
        self.create_calls = 0

    def get_bytecode(self) -> bytes:
        return b"tensor-ir-bytecode"

    def serialize(self) -> bytes:
        return b"serialized-artifact"

    def create_kernel(self, entrypoint):
        self.create_calls += 1
        return _FakeNativeKernel()


def test_launch_forwards_args_and_stream() -> None:
    native_program = _FakeNativeKernel()
    program = tensor_ir_runtime.RuntimeKernel(native_program)

    program.launch(1, stream=7)

    assert native_program.launch_calls == [((1,), 7)]


def test_runtime_all_exports_only_public_api() -> None:
    assert tensor_ir_runtime.__name__ == "nv_tensor_ir.runtime"
    assert tensor_ir_runtime.__all__ == [
        "ArchPortability",
        "AutoGdcInsertion",
        "BytecodeVersion",
        "CodegenStrategy",
        "CompileOptions",
        "Artifact",
        "RuntimeKernel",
        "SupportResult",
        "CudaTileArtifactKind",
        "RemarkCategory",
        "analyze_module",
        "HostArch",
        "HostOS",
        "can_compile",
        "compile",
        "parse_compile_options",
    ]


def test_artifact_and_runtime_lifetimes_are_independent() -> None:
    native = _FakeNativeArtifact()
    artifact = tensor_ir_runtime.Artifact(native)
    assert repr(artifact) == "Artifact(state='ready')"
    assert artifact.get_bytecode() == b"tensor-ir-bytecode"
    assert artifact.serialize() == b"serialized-artifact"
    assert native.create_calls == 0
    assert not hasattr(artifact, "launch")
    assert not hasattr(artifact, "initialize")

    first, second = artifact.load(), artifact.load()
    assert native.create_calls == 2
    assert first._native is not second._native
    assert first._native.load_calls == second._native.load_calls == 1
    artifact.destroy()
    artifact.destroy()
    assert repr(artifact) == "Artifact(state='destroyed')"
    with pytest.raises(RuntimeError, match="Artifact has been destroyed"):
        artifact.load()
    with pytest.raises(RuntimeError, match="Artifact has been destroyed"):
        artifact.serialize()
    assert first.check_support(1)
    first_native = first._native
    first.destroy()
    first.destroy()
    assert first_native.unload_calls == 1
    assert second.check_support(1)
    with pytest.raises(RuntimeError, match="RuntimeKernel has been destroyed"):
        first.launch(1)
    second_native = second._native
    with second:
        assert not second.is_destroyed
    assert second.is_destroyed
    assert second_native.unload_calls == 1


def test_runtime_kernel_destroy_reports_unload_errors() -> None:
    native = _FakeNativeKernel(unload_error="cuLibraryUnload failed")
    kernel = tensor_ir_runtime.RuntimeKernel(native)
    with pytest.raises(RuntimeError, match="cuLibraryUnload failed"):
        kernel.destroy()
    assert kernel.is_destroyed
    kernel.destroy()
    assert native.unload_calls == 1

    with pytest.raises(RuntimeError, match="cuLibraryUnload failed"):
        with tensor_ir_runtime.RuntimeKernel(
            _FakeNativeKernel(unload_error="cuLibraryUnload failed")
        ):
            pass

    with pytest.raises(ValueError, match="body failed"):
        with tensor_ir_runtime.RuntimeKernel(
            _FakeNativeKernel(unload_error="cuLibraryUnload failed")
        ):
            raise ValueError("body failed")


def test_make_compile_options_from_kwargs(monkeypatch) -> None:
    monkeypatch.setattr(tensor_ir_runtime, "_detect_compute_capability", lambda: 120)

    options = tensor_ir_runtime._make_compile_options(
        compute_capability=None,
        arch_portability=tensor_ir_runtime.ArchPortability.arch_conditional,
        codegen_strategy=tensor_ir_runtime.CodegenStrategy.LayoutPropagation,
        bytecode_version=tensor_ir_runtime.BytecodeVersion.compatibility(),
        tile_sizes=(2, 4, 8),
        print_ir_after_all=True,
        cuda_toolkit_path="/custom/toolkit",
        tileiras_path="/custom/bin/tileiras",
    )

    assert options.compute_capability == 120
    assert (
        options.arch_portability == tensor_ir_runtime.ArchPortability.arch_conditional
    )
    assert (
        options.codegen_strategy == tensor_ir_runtime.CodegenStrategy.LayoutPropagation
    )
    assert options.bytecode_version == tensor_ir_runtime.BytecodeVersion.compatibility()
    assert options.tile_sizes == [2, 4, 8]
    assert options.print_ir_after_all is True
    assert options.cuda_toolkit_path == "/custom/toolkit"
    assert options.tileiras_path == "/custom/bin/tileiras"
    parsed = tensor_ir_runtime.parse_compile_options(str(options))
    assert parsed.cuda_toolkit_path == options.cuda_toolkit_path
    assert parsed.tileiras_path == options.tileiras_path


def test_make_compile_options_accepts_int_enum_values() -> None:
    options = tensor_ir_runtime._make_compile_options(
        arch_portability=0,
        codegen_strategy=1,
        artifact_kind=1,
    )

    assert options.arch_portability == tensor_ir_runtime.ArchPortability.portable
    assert (
        options.codegen_strategy == tensor_ir_runtime.CodegenStrategy.LayoutPropagation
    )
    assert options.artifact_kind == tensor_ir_runtime.CudaTileArtifactKind.Cubin


def test_make_compile_options_rejects_unknown_int_enum_values() -> None:
    with pytest.raises(ValueError, match="Unknown TensorIR compile option"):
        tensor_ir_runtime._make_compile_options(arch_portability=99)
    with pytest.raises(ValueError, match="Unknown TensorIR compile option"):
        tensor_ir_runtime._make_compile_options(artifact_kind=99)


def test_compile_options_enum_properties() -> None:
    options = tensor_ir_runtime.CompileOptions()
    current_bytecode_version = tensor_ir_runtime.BytecodeVersion.current()
    compatibility_bytecode_version = tensor_ir_runtime.BytecodeVersion.compatibility()
    default_bytecode_version = tensor_ir_runtime.BytecodeVersion.default()

    assert options.arch_portability == tensor_ir_runtime.ArchPortability.family_portable
    assert (
        options.codegen_strategy == tensor_ir_runtime.CodegenStrategy.LayoutPropagation
    )
    assert options.bytecode_version == default_bytecode_version
    assert options.artifact_kind == tensor_ir_runtime.CudaTileArtifactKind.TileIR
    assert "." in str(compatibility_bytecode_version)
    assert compatibility_bytecode_version in {
        tensor_ir_runtime.BytecodeVersion.compatibility()
    }

    options.arch_portability = tensor_ir_runtime.ArchPortability.arch_conditional
    options.codegen_strategy = tensor_ir_runtime.CodegenStrategy.LayoutPropagation
    options.bytecode_version = tensor_ir_runtime.BytecodeVersion.current()
    assert (
        options.arch_portability == tensor_ir_runtime.ArchPortability.arch_conditional
    )
    assert (
        options.codegen_strategy == tensor_ir_runtime.CodegenStrategy.LayoutPropagation
    )
    assert options.bytecode_version == tensor_ir_runtime.BytecodeVersion.current()
    assert current_bytecode_version == tensor_ir_runtime.BytecodeVersion.current()


def test_parse_compile_options_rejects_unknown_option() -> None:
    """Unknown option names produce a Python validation error."""
    with pytest.raises(ValueError, match="Failed to parse TensorIR compile options"):
        tensor_ir_runtime.parse_compile_options("unknown-option=1")


def test_compile_options_preserve_target_on_invalid_compute_capability() -> None:
    """Rejecting an unsupported chip preserves the configured public target."""
    options = tensor_ir_runtime.CompileOptions()
    options.arch_portability = tensor_ir_runtime.ArchPortability.arch_conditional
    options.compute_capability = 90
    with pytest.raises(
        ValueError, match="Unsupported TensorIR compute capability: 999"
    ):
        options.compute_capability = 999
    assert options.compute_capability == 90
    assert (
        options.arch_portability == tensor_ir_runtime.ArchPortability.arch_conditional
    )


def test_compile_options_tile_sizes_own_storage() -> None:
    """Tile-size inputs and returned snapshots own independent storage."""
    options = tensor_ir_runtime.CompileOptions()
    sizes = [8, 16]
    options.tile_sizes = sizes
    sizes[0] = 64
    snapshot = options.tile_sizes
    options.tile_sizes = [32]
    del options
    assert snapshot == [8, 16]


@pytest.mark.parametrize(
    "api", [tensor_ir_runtime.can_compile, tensor_ir_runtime.compile]
)
def test_compile_apis_diagnose_invalid_cta_count(api) -> None:
    """Both compilation entry points diagnose invalid options before lowering."""
    options = tensor_ir_runtime.CompileOptions()
    options.cta_count = 0
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse("module {}")
        with pytest.raises(RuntimeError, match="cta-count"):
            api(module, options=options)


def test_make_compile_options_rejects_mixed_options_and_kwargs() -> None:
    options = tensor_ir_runtime.CompileOptions()

    with pytest.raises(TypeError, match="Pass either options="):
        tensor_ir_runtime._make_compile_options(options, tile_sizes=[8])


def test_remark_category_options() -> None:
    category = tensor_ir_runtime.RemarkCategory
    options = tensor_ir_runtime.CompileOptions()
    assert options.remarks == category.NONE
    for kind in ("passed", "missed", "failed", "analysis"):
        assert getattr(options, f"remarks_{kind}") == category.INHERIT

    options = tensor_ir_runtime._make_compile_options(
        remarks="memory", remarks_missed=category.NONE
    )
    assert options.remarks == category.MEMORY
    assert options.remarks_missed == category.NONE
    assert options.has_remarks()
    parsed = tensor_ir_runtime.parse_compile_options(str(options))
    assert parsed.remarks == category.MEMORY
    assert parsed.remarks_missed == category.NONE
    assert str(tensor_ir_runtime.CompileOptions.parse(str(parsed))) == str(parsed)
    for value in ("typo", "MeMoRy", "ALL"):
        with pytest.raises(ValueError, match="Unknown TensorIR compile option remarks"):
            tensor_ir_runtime._make_compile_options(remarks=value)

def test_compile_apis_accept_mlir_module_objects(monkeypatch) -> None:
    calls = []
    native_program = _FakeNativeArtifact()

    class FakeModule:
        pass

    def fake_can_compile(module, options):
        calls.append(("can_compile", module, options))
        return True

    def fake_compile(module, options):
        calls.append(("compile", module, options))
        return native_program

    monkeypatch.setattr(
        tensor_ir_runtime._tensor_ir_module, "can_compile", fake_can_compile
    )
    monkeypatch.setattr(tensor_ir_runtime._tensor_ir_module, "compile", fake_compile)

    module = FakeModule()

    assert tensor_ir_runtime.can_compile(module)
    program = tensor_ir_runtime.compile(module)
    assert isinstance(program, tensor_ir_runtime.Artifact)
    assert program._native is native_program

    assert calls[0][0] == "can_compile"
    assert calls[0][1] is module
    assert calls[1][0] == "compile"
    assert calls[1][1] is module


def test_register_dialect_requires_context() -> None:
    """Outside a context there is nothing to default to, so this must diagnose.

    Matching on the message keeps this honest: an opaque argument-conversion
    error from the native binding would also be a `TypeError`.
    """
    with pytest.raises(TypeError, match="needs an MLIR context"):
        nv_tensor_ir.register_dialect()


def test_site_initializer_registers_tensor_ir_dialect() -> None:
    with ir.Context() as context:
        descriptor = context.get_dialect_descriptor("nv_tensor_ir")

    assert descriptor.namespace == "nv_tensor_ir"


_ARTIFACT_TEST_MODULE = """
module {
  nv_tensor_ir.graph @artifact_test(
    %a: tensor<8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1]>},
    %b: tensor<8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1]>}
  ) -> (tensor<8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1]>}) {
    %result = add %a, %b : tensor<8xf32>
    results %result : tensor<8xf32>
  }
}
"""


@pytest.mark.parametrize("target", ["sm_90a", "sm_100a"])
@pytest.mark.parametrize("version", ["13.3", "13.3.3"])
def test_auto_gdc_rejects_old_bytecode_before_lowering(target, version):
    options = tensor_ir_runtime.parse_compile_options(
        f"kernel-target={target} bytecode-version={version} "
        "auto-gdc-insertion=conservative"
    )
    with ir.Context(), ir.Location.unknown():
        # Option validation must reject this before requiring a graph to lower.
        module = ir.Module.parse("module {}")
        for api in (tensor_ir_runtime.can_compile, tensor_ir_runtime.compile):
            with pytest.raises(
                RuntimeError,
                match="auto-gdc-insertion=conservative requires CUDA Tile "
                "bytecode 13.4 or newer",
            ):
                api(module, options=options)


@pytest.mark.parametrize(
    "target,mode,version",
    [
        ("sm_80", "conservative", "13.3"),
        ("sm_100a", "none", "13.3"),
        ("sm_90a", "conservative", "13.4"),
        ("sm_100a", "conservative", "13.4"),
        ("sm_100a", "conservative", "default"),
        ("sm_100a", "conservative", "current"),
    ],
)
def test_auto_gdc_accepts_compatible_options(target, mode, version):
    options = tensor_ir_runtime.parse_compile_options(
        f"kernel-target={target} bytecode-version={version} auto-gdc-insertion={mode}"
    )
    options.tile_sizes = [8]
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(_ARTIFACT_TEST_MODULE)
        assert tensor_ir_runtime.can_compile(module, options=options)


def _install_fake_tileiras(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    versions: str | None = None,
) -> Path:
    """Generate a fake `tileiras` executable and put it first on PATH."""
    argv_log = tmp_path / "tileiras-argv.txt"
    tileiras = tmp_path / "tileiras"
    tileiras.write_text(
        """#!/bin/sh
set -eu
: "${TENSOR_IR_TEST_TILEIRAS_ARGV_LOG:?}"
: "${TENSOR_IR_TEST_TILEIRAS_VERSIONS:?}"
printf '%s\\n' "$@" >> "$TENSOR_IR_TEST_TILEIRAS_ARGV_LOG"
if [ "$1" = "--list-versions" ]; then
  for version in $TENSOR_IR_TEST_TILEIRAS_VERSIONS; do
    printf '%s\\n' "$version"
  done
  exit 0
fi
output=
for arg in "$@"; do
  case "$arg" in
    --output-file=*) output=${arg#--output-file=} ;;
  esac
done
if [ -z "$output" ]; then
  printf 'missing --output-file\\n' >&2
  exit 2
fi
printf 'fake-cubin' > "$output"
"""
    )
    tileiras.chmod(0o755)
    if versions is None:
        versions = str(tensor_ir_runtime.BytecodeVersion.default())
    monkeypatch.setenv("TENSOR_IR_TEST_TILEIRAS_ARGV_LOG", str(argv_log))
    monkeypatch.setenv("TENSOR_IR_TEST_TILEIRAS_VERSIONS", versions)
    monkeypatch.setenv(
        "PATH", f"{tileiras.parent}{os.pathsep}{os.environ.get('PATH', '')}"
    )
    assert shutil.which("tileiras") == str(tileiras)
    return argv_log


def _compile_artifact_test(
    arch_portability: tensor_ir_runtime.ArchPortability,
) -> bytes:
    with ir.Context() as context, ir.Location.unknown(context):
        nv_tensor_ir.register_dialect(context, load=True)
        module = ir.Module.parse(_ARTIFACT_TEST_MODULE)
        with tensor_ir_runtime.compile(
            module,
            tile_sizes=[8],
            compute_capability=100,
            arch_portability=arch_portability,
            artifact_kind=(tensor_ir_runtime.CudaTileArtifactKind.Cubin),
        ) as program:
            return program.get_bytecode()


def test_cubin_artifact_request_assembles_when_available(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    argv_log = _install_fake_tileiras(tmp_path, monkeypatch)
    artifact = _compile_artifact_test(
        tensor_ir_runtime.ArchPortability.arch_conditional
    )

    argv = argv_log.read_text().splitlines()
    assert argv[0] == "--list-versions"
    assert "--gpu-name=sm_100" in argv
    assert artifact == b"fake-cubin"


def test_cubin_artifact_request_rejects_portable_target() -> None:
    with pytest.raises(RuntimeError, match="arch-conditional target"):
        _compile_artifact_test(tensor_ir_runtime.ArchPortability.family_portable)


def test_cubin_artifact_request_without_executable_falls_back_to_tileir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    artifact = _compile_artifact_test(
        tensor_ir_runtime.ArchPortability.arch_conditional
    )
    assert artifact.startswith(b"\x7fTileIR\0")


def test_cubin_artifact_request_handles_incompatible_executable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    argv_log = _install_fake_tileiras(tmp_path, monkeypatch, versions="0.0")
    artifact = _compile_artifact_test(
        tensor_ir_runtime.ArchPortability.arch_conditional
    )
    assert argv_log.read_text().splitlines() == ["--list-versions"]
    assert artifact.startswith(b"\x7fTileIR\0")


def test_debug_option_properties_round_trip():
    options = tensor_ir_runtime.CompileOptions()
    options.cuda_toolkit_path = "/requested/toolkit"
    options.print_cuda_tile_ir = True
    parsed = tensor_ir_runtime.CompileOptions.parse(str(options))
    assert parsed.cuda_toolkit_path == "/requested/toolkit"
    assert parsed.print_cuda_tile_ir is True
    parsed.print_cuda_tile_ir = False
    parsed.cuda_toolkit_path = ""
    assert parsed.print_cuda_tile_ir is False
    assert parsed.cuda_toolkit_path == ""


@pytest.mark.parametrize("use_options", [False, True])
def test_analyze_module_generates_candidates(use_options):
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(_ARTIFACT_TEST_MODULE)
        kwargs = dict(compute_capability=100, max_tile_candidates=3)
        if use_options:
            kwargs = dict(options=tensor_ir_runtime._make_compile_options(**kwargs))
        candidates = nv_tensor_ir.analyze_module(module, **kwargs)
        assert 0 < len(candidates) <= 3
        graph = next(iter(module.body.operations))
        stored = graph.attributes["tile_candidates"]
        assert candidates == [list(shape) for shape in stored]
        assert all(len(shape) == 1 and shape[0] > 0 for shape in candidates)


@pytest.mark.parametrize(
    "hint,expected",
    [
        ("tile_size = array<i32: 4>", [[4]]),
        ("tile_candidates = [array<i32: 8>, array<i32: 4>]", [[8], [4]]),
    ],
)
def test_analyze_module_preserves_tile_hints(hint, expected):
    with ir.Context(), ir.Location.unknown():
        source = _ARTIFACT_TEST_MODULE.replace(
            ") -> (tensor<8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1]>}) {",
            ") -> (tensor<8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1]>}) attributes {"
            + hint
            + "} {",
        )
        module = ir.Module.parse(source)
        assert (
            tensor_ir_runtime.analyze_module(
                module, compute_capability=100, max_tile_candidates=0
            )
            == expected
        )


def test_analyze_module_explicit_tile_sizes():
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(_ARTIFACT_TEST_MODULE)
        assert (
            tensor_ir_runtime.analyze_module(
                module, compute_capability=100, tile_sizes=[8]
            )
            == []
        )


def test_analyze_module_errors():
    with ir.Context(), ir.Location.unknown():
        with pytest.raises(RuntimeError, match="expected exactly one graph op"):
            tensor_ir_runtime.analyze_module(ir.Module.parse("module {}"))
        module = ir.Module.parse(_ARTIFACT_TEST_MODULE)
        with pytest.raises(RuntimeError, match="maxTileCandidates must be > 0"):
            tensor_ir_runtime.analyze_module(module, max_tile_candidates=0)
        options = tensor_ir_runtime.CompileOptions()
        options.cta_count = 0
        with pytest.raises(RuntimeError, match="cta-count"):
            tensor_ir_runtime.analyze_module(module, options=options)


def test_artifact_outlives_compilation_context():
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(_ARTIFACT_TEST_MODULE)
        artifact = tensor_ir_runtime.compile(
            module, compute_capability=100, tile_sizes=[8]
        )
    encoded = artifact.serialize()
    bytecode = artifact.get_bytecode()
    artifact.destroy()
    with tensor_ir_runtime.Artifact.deserialize(encoded) as restored:
        assert restored.serialize() == encoded
        assert restored.get_bytecode() == bytecode
    with pytest.raises(RuntimeError, match="Artifact has been destroyed"):
        restored.get_bytecode()


def test_host_compile_options():
    assert (
        tensor_ir_runtime.CompileOptions().host_arch
        == tensor_ir_runtime.HostArch.Native
    )
    options = tensor_ir_runtime.parse_compile_options(
        "host-arch=aarch64 host-os=windows"
    )
    assert options.host_arch == tensor_ir_runtime.HostArch.AArch64
    assert options.host_os == tensor_ir_runtime.HostOS.Windows


@pytest.mark.parametrize(
    "codegen_strategy",
    [
        tensor_ir_runtime.CodegenStrategy.LayoutPropagation,
        tensor_ir_runtime.CodegenStrategy.AffineMap,
    ],
)
def test_native_host_artifact_round_trip(codegen_strategy):
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(_ARTIFACT_TEST_MODULE)
        with tensor_ir_runtime.compile(
            module,
            compute_capability=100,
            tile_sizes=[4],
            codegen_strategy=codegen_strategy,
        ) as program:
            encoded = program.serialize()
            symbol = b"tensor_ir_host_entry_artifact_test_v1"
            assert (symbol in encoded) is True
            assert (b"\x7fELF" in encoded) is True
            with tensor_ir_runtime.Artifact.deserialize(encoded) as restored:
                assert restored.serialize() == encoded


_STRATEGIES = [
    tensor_ir_runtime.CodegenStrategy.AffineMap,
    tensor_ir_runtime.CodegenStrategy.LayoutPropagation,
]


def _round_trip(source, **options):
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(source)
        assert tensor_ir_runtime.can_compile(module, **options)
        with tensor_ir_runtime.compile(module, **options) as artifact:
            encoded = artifact.serialize()
            bytecode = artifact.get_bytecode()
    assert bytecode
    with tensor_ir_runtime.Artifact.deserialize(encoded) as restored:
        assert restored.serialize() == encoded
        assert restored.get_bytecode() == bytecode
        # Creating a kernel loads only host code, which needs no GPU, and
        # requires every entrypoint's check entry.
        for name in re.findall(r"nv_tensor_ir\.graph @(\w+)", source):
            with restored.create_kernel(name):
                pass
    return encoded, bytecode


@pytest.mark.parametrize("strategy", _STRATEGIES)
def test_multiple_graphs_preserve_symbols_and_device_image(strategy):
    source = """
    module @two_graphs {
      nv_tensor_ir.graph @first(%arg: tensor<16xf32>) -> tensor<16xf32> {
        %result = abs %arg : tensor<16xf32>
        results %result : tensor<16xf32>
      }
      nv_tensor_ir.graph @second(%count: i32, %arg: tensor<32xf32>)
          -> tensor<32xf32> {
        %result = neg %arg : tensor<32xf32>
        results %result : tensor<32xf32>
      }
    }
    """
    encoded, bytecode = _round_trip(
        source,
        compute_capability=100,
        tile_sizes=[8],
        codegen_strategy=strategy,
    )
    assert b"two_graphs" in encoded
    for name in [b"first", b"second"]:
        assert name in encoded
        assert name in bytecode
        host_symbol = b"tensor_ir_host_entry_" + name + b"_v1"
        assert (host_symbol in encoded) is True
    assert (b"\x7fELF" in encoded) is True


@pytest.mark.parametrize("strategy", _STRATEGIES)
@pytest.mark.parametrize("dtype", ["i1", "ui16", "si64", "bf16", "f8E5M2"])
def test_scalar_tensor_and_result_dtypes_round_trip(dtype, strategy):
    source = f"""
    module @dtypes {{
      nv_tensor_ir.graph @copy(%scalar: {dtype}, %input: tensor<8x{dtype}>)
          -> tensor<8x{dtype}> {{
        results %input : tensor<8x{dtype}>
      }}
    }}
    """
    _round_trip(
        source,
        compute_capability=100,
        tile_sizes=[8],
        codegen_strategy=strategy,
    )


@pytest.mark.parametrize("strategy", _STRATEGIES)
def test_static_persistence_round_trip(strategy):
    source = """
    module @persistent {
      nv_tensor_ir.graph @copy(%input: tensor<4096xf32>) -> tensor<4096xf32> {
        results %input : tensor<4096xf32>
      }
    }
    """
    options = tensor_ir_runtime.CompileOptions.parse(
        "kernel-target=sm_100f persistence-mode=static sm-count=4 occupancy=2"
    )
    options.compute_capability = 100
    options.tile_sizes = [32]
    options.codegen_strategy = strategy
    _round_trip(source, options=options)


@pytest.mark.parametrize("strategy", _STRATEGIES)
def test_automatic_tile_selection_round_trip(strategy):
    source = """
    module @automatic {
      nv_tensor_ir.graph @copy(%input: tensor<128x128xf32>) -> tensor<128x128xf32> {
        results %input : tensor<128x128xf32>
      }
    }
    """
    _round_trip(
        source,
        compute_capability=100,
        tile_sizes=[],
        codegen_strategy=strategy,
    )


@pytest.mark.parametrize("dtype", ["tf32", "si1", "f4E2M1FN"])
@pytest.mark.parametrize("strategy", _STRATEGIES)
def test_unsupported_runtime_argument_dtype_is_rejected(dtype, strategy):
    source = f"""
    module {{
      nv_tensor_ir.graph @copy(%unused: {dtype}, %input: tensor<8xf32>)
          -> tensor<8xf32> {{
        results %input : tensor<8xf32>
      }}
    }}
    """
    options = dict(compute_capability=100, tile_sizes=[8], codegen_strategy=strategy)
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(source)
        assert not tensor_ir_runtime.can_compile(module, **options)
        with pytest.raises(RuntimeError, match="Expected supported TensorIR graphs"):
            tensor_ir_runtime.compile(module, **options)


@pytest.mark.parametrize("strategy", ["affine-map", "layout-propagation"])
@pytest.mark.parametrize(
    "operation",
    [
        "splat %scalar : tensor<?xf32>",
        "broadcast %input : tensor<1xf32> -> tensor<?xf32>",
        "reshape %input : tensor<1xf32> -> tensor<?xf32>",
        "iota dimension = 0 : tensor<?xf32>",
    ],
)
def test_cuda_tile_requires_dynamic_dims(operation, strategy, capfd):
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(
            f"""
            nv_tensor_ir.graph @missing_extents(
                %input: tensor<1xf32>, %scalar: f32) -> tensor<?xf32> {{
              %result = {operation}
              results %result : tensor<?xf32>
            }}
            """
        )
        assert module.operation.verify()
        options = tensor_ir_runtime.CompileOptions.parse(f"codegen-strategy={strategy}")
        options.compute_capability = 100
        assert not tensor_ir_runtime.can_compile(module, options=options)
        with pytest.raises(RuntimeError, match="Expected supported TensorIR graphs"):
            tensor_ir_runtime.compile(module, options=options)
        assert "requires one dynamic_dims operand" in capfd.readouterr().err
