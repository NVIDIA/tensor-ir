# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

# RUN: %pytest %s

"""Cubin requests assembled by the `tileiras` executable found on PATH."""

from __future__ import annotations

from pathlib import Path

import pytest
from artifact_test_utils import (
    TILEIR_MAGIC,
    compile_cubin_artifact,
    install_fake_tileiras,
)

from nv_tensor_ir import runtime as tensor_ir_runtime


def test_cubin_artifact_request_assembles_when_available(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    argv_log = install_fake_tileiras(tmp_path, monkeypatch)
    artifact = compile_cubin_artifact(
        tensor_ir_runtime.ArchPortability.arch_conditional
    )
    argv = argv_log.read_text().splitlines()
    assert argv[0] == "--list-versions"
    assert "--gpu-name=sm_100" in argv
    assert artifact == b"fake-cubin"


def test_cubin_artifact_request_without_executable_falls_back_to_tileir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CUDA_ROOT", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    artifact = compile_cubin_artifact(
        tensor_ir_runtime.ArchPortability.arch_conditional
    )
    assert artifact.startswith(TILEIR_MAGIC)


def test_cubin_artifact_request_handles_incompatible_executable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    argv_log = install_fake_tileiras(tmp_path, monkeypatch, versions="0.0")
    artifact = compile_cubin_artifact(
        tensor_ir_runtime.ArchPortability.arch_conditional
    )
    assert argv_log.read_text().splitlines() == ["--list-versions"]
    assert artifact.startswith(TILEIR_MAGIC)
