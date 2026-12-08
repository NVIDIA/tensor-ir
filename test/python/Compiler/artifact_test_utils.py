# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Artifact compilation helpers shared by the runtime tests."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from nv_tensor_ir import runtime as tensor_ir_runtime
from nv_tensor_ir._mlir import ir
from nv_tensor_ir._mlir.dialects import nv_tensor_ir

ARTIFACT_TEST_MODULE = """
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

TILEIR_MAGIC = b"\x7fTileIR\0"


def install_fake_tileiras(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    versions: str | None = None,
    fail_compile_stderr: str | None = None,
) -> Path:
    """Generate a fake `tileiras` executable and make it the one found.

    The CUDA toolkit named by CUDA_ROOT is searched before PATH, so unset it.
    """
    argv_log = tmp_path / "tileiras-argv.txt"
    tileiras = tmp_path / "tileiras"
    tileiras.write_text(
        """#!/bin/sh
set -eu
: "${TENSOR_IR_TEST_TILEIRAS_ARGV_LOG:?}"
printf '%s\\n' "$@" >> "$TENSOR_IR_TEST_TILEIRAS_ARGV_LOG"
if [ "$1" = "--list-versions" ]; then
  for version in ${TENSOR_IR_TEST_TILEIRAS_VERSIONS:-}; do
    printf '%s\\n' "$version"
  done
  exit 0
fi
if [ -n "${TENSOR_IR_TEST_TILEIRAS_FAIL_STDERR:-}" ]; then
  printf '%s\\n' "$TENSOR_IR_TEST_TILEIRAS_FAIL_STDERR" >&2
  exit 1
fi
input=
output=
for arg in "$@"; do
  case "$arg" in
    --output-file=*) output=${arg#--output-file=} ;;
    -*) ;;
    *) input=$arg ;;
  esac
done
if [ -z "$output" ]; then
  printf 'missing --output-file\\n' >&2
  exit 2
fi
if [ -n "$input" ]; then
  set -- $(od -An -tu1 -j8 -N2 "$input")
  bc_ver="${1}.${2}"
  supported=0
  for version in ${TENSOR_IR_TEST_TILEIRAS_VERSIONS:-}; do
    if [ "$version" = "$bc_ver" ]; then
      supported=1
      break
    fi
  done
  if [ "$supported" -eq 0 ]; then
    printf 'unsupported Tile IR bytecode version: %s\\n' "$bc_ver" >&2
    exit 1
  fi
fi
printf 'fake-cubin' > "$output"
"""
    )
    tileiras.chmod(0o755)
    if versions is None:
        versions = str(tensor_ir_runtime.BytecodeVersion.default())
    monkeypatch.setenv("TENSOR_IR_TEST_TILEIRAS_ARGV_LOG", str(argv_log))
    monkeypatch.setenv("TENSOR_IR_TEST_TILEIRAS_VERSIONS", versions)
    if fail_compile_stderr is not None:
        monkeypatch.setenv("TENSOR_IR_TEST_TILEIRAS_FAIL_STDERR", fail_compile_stderr)
    else:
        monkeypatch.delenv("TENSOR_IR_TEST_TILEIRAS_FAIL_STDERR", raising=False)
    monkeypatch.delenv("CUDA_ROOT", raising=False)
    monkeypatch.setenv(
        "PATH", f"{tileiras.parent}{os.pathsep}{os.environ.get('PATH', '')}"
    )
    assert shutil.which("tileiras") == str(tileiras)
    return argv_log


def compile_cubin_artifact(
    arch_portability: tensor_ir_runtime.ArchPortability,
) -> bytes:
    """Compile ARTIFACT_TEST_MODULE for sm_100, requesting a cubin."""
    with ir.Context() as context, ir.Location.unknown(context):
        nv_tensor_ir.register_dialect(context, load=True)
        module = ir.Module.parse(ARTIFACT_TEST_MODULE)
        with tensor_ir_runtime.compile(
            module,
            tile_sizes=[8],
            compute_capability=100,
            arch_portability=arch_portability,
            artifact_kind=(tensor_ir_runtime.CudaTileArtifactKind.Cubin),
        ) as program:
            return program.get_bytecode()
