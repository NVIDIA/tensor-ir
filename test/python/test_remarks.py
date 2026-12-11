# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

# REQUIRES: tensor-ir-tileiras
# RUN: %pytest %s

import copy
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
from nv_tensor_ir import runtime as rt
from nv_tensor_ir._mlir import ir
from nv_tensor_ir._mlir.dialects import nv_tensor_ir
from nv_tensor_ir.dsl import cuda_tile_backend as backend
from nv_tensor_ir.dsl.dsl import ArtifactCache

SOURCE = (
    Path(__file__).parents[1] / "Tools/tensor-ir-compiler-debuginfo.mlir"
).read_text()


@pytest.fixture
def compile_artifact():
    def compile(**kwargs):
        kwargs.setdefault("tileiras_path", shutil.which("tileiras"))
        kwargs.setdefault("remarks", "all")
        opts = rt._make_compile_options(
            tile_sizes=[8],
            arch_portability=rt.ArchPortability.arch_conditional,
            **kwargs,
        )
        with ir.Context() as context, ir.Location.unknown():
            nv_tensor_ir.register_dialect(context, load=True)
            return rt.compile(ir.Module.parse(SOURCE), options=opts)

    return compile


@pytest.mark.parametrize(
    "kind", [rt.CudaTileArtifactKind.TileIR, rt.CudaTileArtifactKind.Cubin]
)
@pytest.mark.parametrize("destination", ["", "-", "file"])
def test_capture_and_artifact_lifecycle(
    compile_artifact, tmp_path, capfd, kind, destination
):
    output = str(tmp_path / "remarks.yaml") if destination == "file" else destination
    artifact = compile_artifact(
        artifact_kind=kind, remarks_output_file=output, remarks_missed="none"
    )
    yaml = artifact.get_remarks()
    assert "RemarkMemoryLoadInstructionSelected" in yaml
    assert "File: source.py" in yaml.replace("'", "")
    assert "--- !Missed" not in yaml
    out, err = capfd.readouterr()
    if destination == "file":
        assert Path(output).read_text() == yaml
    else:
        selected, other = (out, err) if destination == "-" else (err, out)
        assert yaml in selected and yaml not in other
    assert copy.copy(artifact).get_remarks() == yaml
    decoded = rt.Artifact.deserialize(artifact.serialize())
    assert decoded.get_remarks() == yaml
    assert decoded.get_bytecode() == artifact.get_bytecode()


@pytest.mark.parametrize("selected", ["explicit", "toolkit", "cuda-root", "path"])
def test_tool_lookup_order(compile_artifact, tmp_path, monkeypatch, selected, capfd):
    for marker in ("explicit", "toolkit", "cuda-root", "path"):
        path = tmp_path / marker / "bin" / "tileiras"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"#!/bin/sh\necho 'selected {marker}' >&2\nexit 99\n")
        path.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path / "path" / "bin"))
    monkeypatch.setenv("CUDA_ROOT", str(tmp_path / "cuda-root"))
    toolkit = "" if selected == "cuda-root" else str(tmp_path / "toolkit")
    if selected == "path":
        toolkit = str(tmp_path / "absent-toolkit")
    with pytest.raises(RuntimeError, match="CUDA Tile compilation pipeline failed"):
        compile_artifact(
            tileiras_path=str(tmp_path / "explicit/bin/tileiras")
            if selected == "explicit"
            else "",
            cuda_toolkit_path=toolkit,
        )
    assert f"selected {selected}" in capfd.readouterr().err


@pytest.mark.parametrize("with_toolkit", [False, True])
def test_missing_tool_in_toolkit_and_path(
    compile_artifact, tmp_path, monkeypatch, capfd, with_toolkit
):
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.delenv("CUDA_ROOT", raising=False)
    toolkit = str(tmp_path / "absent-toolkit") if with_toolkit else ""
    with pytest.raises(RuntimeError, match="CUDA Tile compilation pipeline failed"):
        compile_artifact(tileiras_path="", cuda_toolkit_path=toolkit)
    assert (
        "tileiras was not found in the CUDA toolkit or PATH" in capfd.readouterr().err
    )


@pytest.mark.parametrize(
    "option,path,match",
    [
        ("remarks_output_file", "missing/output", "cannot open remark output"),
        ("remarks_output_file", "/dev/full", "cannot write remark output"),
        ("tileiras_path", "absent", "configured --tileiras-path is unavailable"),
    ],
)
def test_invalid_paths(compile_artifact, tmp_path, option, path, match, capfd):
    if path == "/dev/full" and not Path(path).exists():
        pytest.skip("requires /dev/full")
    with pytest.raises(RuntimeError, match="CUDA Tile compilation pipeline failed"):
        compile_artifact(**{option: str(tmp_path / path)})
    assert match in capfd.readouterr().err


def test_disabled_remarks_skip_assembly(compile_artifact, tmp_path, capfd):
    output = tmp_path / "existing"
    output.write_text("untouched")
    options = dict(
        tileiras_path=str(tmp_path / "absent"),
        remarks_output_file=str(output),
        **dict.fromkeys(
            (f"remarks_{kind}" for kind in ("passed", "missed", "failed", "analysis")),
            "none",
        ),
    )
    assert compile_artifact(**options).get_remarks() == ""
    assert output.read_text() == "untouched"
    with pytest.raises(RuntimeError, match="CUDA Tile compilation pipeline failed"):
        compile_artifact(artifact_kind=rt.CudaTileArtifactKind.Cubin, **options)
    assert "configured --tileiras-path is unavailable" in capfd.readouterr().err


def test_explicit_tileiras_without_remarks(compile_artifact, tmp_path, capfd):
    script = tmp_path / "tileiras"
    default_version = str(rt.BytecodeVersion.default())

    def write_fake(body: str) -> None:
        script.write_text(f"#!/bin/sh\nset -eu\n{body}\n")
        script.chmod(0o755)

    write_fake(
        'if [ "$1" = "--list-versions" ]; then exit 99; fi\n'
        'for arg in "$@"; do case "$arg" in --output-file=*) out=${arg#--output-file=} ;; esac; done\n'
        'printf "fake-cubin" > "$out"'
    )
    artifact = compile_artifact(
        remarks="none",
        artifact_kind=rt.CudaTileArtifactKind.Cubin,
        tileiras_path=str(script),
    )
    assert artifact.get_bytecode() == b"fake-cubin"
    assert artifact.get_remarks() == ""
    capfd.readouterr()

    for body, expected, forbidden in [
        (
            'if [ "$1" = "--list-versions" ]; then printf "versions:\\n1.x\\n0.0\\n"; exit 0; fi\n'
            "exit 3",
            f"tileiras does not support TileIR {default_version}",
            None,
        ),
        (
            'if [ "$1" = "--list-versions" ]; then exit 7; fi\n'
            'echo "compile error detail" >&2\n'
            "exit 4",
            "tileiras compilation failed with exit code 4; stderr: compile error detail",
            None,
        ),
        (
            f'if [ "$1" = "--list-versions" ]; then echo "{default_version}"; exit 0; fi\n'
            "exit 9",
            "tileiras compilation failed with exit code 9",
            "stderr:",
        ),
        (
            'for arg in "$@"; do case "$arg" in --output-file=*) : > "${arg#--output-file=}" ;; esac; done',
            "tileiras produced no cubin",
            None,
        ),
    ]:
        write_fake(body)
        with pytest.raises(RuntimeError, match="CUDA Tile compilation pipeline failed"):
            compile_artifact(
                remarks="none",
                artifact_kind=rt.CudaTileArtifactKind.Cubin,
                tileiras_path=str(script),
            )
        err = capfd.readouterr().err
        assert expected in err
        if forbidden is not None:
            assert forbidden not in err


def test_remarks_compilation_failure_preserves_diagnostics(
    compile_artifact, tmp_path, capfd
):
    script = tmp_path / "tileiras"
    default_version = str(rt.BytecodeVersion.default())
    script.write_text(
        "#!/bin/sh\nset -eu\n"
        f'if [ "$1" = "--list-versions" ]; then echo "{default_version}"; exit 0; fi\n'
        'for arg in "$@"; do case "$arg" in --remarks-output-file=*) rmk=${arg#--remarks-output-file=} ;; esac; done\n'
        'printf "%s\\n" "--- !Missed {}" > "$rmk"\n'
        'printf "compile failure diagnostic\\n" >&2\n'
        "exit 5\n"
    )
    script.chmod(0o755)

    remarks_file = tmp_path / "remarks.yaml"
    with pytest.raises(RuntimeError, match="CUDA Tile compilation pipeline failed"):
        compile_artifact(
            tileiras_path=str(script), remarks_output_file=str(remarks_file)
        )
    err = capfd.readouterr().err
    assert "tileiras compilation failed with exit code 5" in err
    assert err.count("compile failure diagnostic") == 1
    assert remarks_file.read_text() == "--- !Missed {}\n"

    with pytest.raises(RuntimeError, match="CUDA Tile compilation pipeline failed"):
        compile_artifact(
            tileiras_path=str(script),
            remarks_output_file=str(tmp_path / "missing-dir" / "remarks.yaml"),
        )
    err = capfd.readouterr().err
    assert "tileiras compilation failed with exit code 5" in err
    assert "; cannot open remark output" in err


@pytest.mark.parametrize("enabled", [False, True])
def test_cache_bypass(monkeypatch, enabled):
    opts = rt._make_compile_options(
        remarks=rt.RemarkCategory.ALL if enabled else rt.RemarkCategory.NONE
    )
    cache, accesses = ArtifactCache(), []
    cached = SimpleNamespace(get_bytecode=lambda: b"cached")
    compiled = SimpleNamespace(get_bytecode=lambda: b"compiled")
    cache._artifacts["key"] = cached
    monkeypatch.setattr(cache, "_get", lambda key: accesses.append("get") or cached)
    monkeypatch.setattr(cache, "_put", lambda *args: accesses.append("put"))
    monkeypatch.setattr(backend, "_calculate_cache_key", lambda *args, **kw: "key")
    monkeypatch.setattr(backend.nv_tensor_ir, "compile", lambda *args, **kw: compiled)
    graph = SimpleNamespace(nodes=[], input_ids=[], output_ref_ids=[])
    kernel = backend.compile_cuda_tile(
        None, None, graph, options=opts, artifact_cache=cache
    )
    assert kernel.artifact is (compiled if enabled else cached)
    assert accesses == ([] if enabled else ["get"])
    assert cache._artifacts["key"] is cached
