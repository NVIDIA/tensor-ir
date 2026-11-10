# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from __future__ import annotations

import os

import pytest
import torch

from nv_tensor_ir import dsl as tir
from dsl_reference import evaluate_trace_reference
from nv_tensor_ir.dsl.dsl import KernelFunction


@tir.kernel
def add_kernel(a, b):
    return a + b


def _pytest_unique_name() -> str:
    current_test = os.environ.get("PYTEST_CURRENT_TEST")
    if current_test is None:
        raise RuntimeError(
            "PYTEST_CURRENT_TEST is required when test profiling is enabled"
        )
    node_id = current_test.removesuffix(" (call)")
    return node_id


def _require_runtime_launch() -> None:
    if os.environ.get("TENSOR_IR_SKIP_RUNTIME_LAUNCH") == "1":
        pytest.skip("runtime launch requires a PTX JIT compiler")


def _compile_run_assert(
    kernel_func: KernelFunction,
    *inputs: torch.Tensor,
    output: torch.Tensor,
    name: str,
    tile_sizes: tuple[int, ...] | None = None,
    options: tir.CompileOptions | None = None,
    rtol: float = 1e-3,
    atol: float = 1e-3,
    mlir_probes: tuple[str, ...] = (),
    profile: bool = False,
):
    if options is not None:
        compile_kwargs = {"options": options}
    elif tile_sizes is not None:
        compile_kwargs = {"tile_sizes": tile_sizes}
    else:
        compile_kwargs = {}
    compiled = tir.compile(
        kernel_func,
        *inputs,
        output=output,
        name=name,
        **compile_kwargs,
    )
    mlir = _module_text(compiled)
    for probe in mlir_probes:
        assert probe in mlir

    _run_assert_trace(
        compiled,
        *inputs,
        output=output,
        rtol=rtol,
        atol=atol,
        profile=profile,
    )
    return compiled


def _run_assert_trace(
    compiled: tir.CompiledKernel,
    *inputs: torch.Tensor,
    output: torch.Tensor | tuple[torch.Tensor, ...],
    rtol: float = 1e-3,
    atol: float = 1e-3,
    profile: bool = False,
) -> None:
    _require_runtime_launch()
    if profile:
        _run_kernel(compiled, *inputs, output=output, profile=True)
    else:
        compiled.run(*inputs, output=output)
    torch.cuda.synchronize()
    outputs = output if isinstance(output, tuple) else (output,)
    torch.testing.assert_close(
        output,
        evaluate_trace_reference(compiled.graph, *inputs, device=outputs[0].device),
        rtol=rtol,
        atol=atol,
    )


def _run_kernel(
    compiled: tir.CompiledKernel,
    *inputs: object,
    output: object | tuple[object, ...],
    profile: bool = False,
) -> tir.ProfileResult | None:
    """Run a test kernel, optionally collecting CUPTI profiling results."""
    if profile:
        result = compiled.run_profile(*inputs, output=output, print_results=False)
        unique_name = _pytest_unique_name()
        for kernel in result.kernels:
            print(f"[TENSOR_IR_PROFILE] {unique_name}: {kernel}")
        return result
    compiled.run(*inputs, output=output)
    return None


def _assert_compile_error(
    error_type: type[Exception],
    match: str,
    kernel_func: KernelFunction,
    *inputs: torch.Tensor,
    output: object,
) -> None:
    with pytest.raises(error_type, match=match):
        tir.compile(kernel_func, *inputs, output=output)


def _module_text(compiled) -> str:
    assert compiled.module is not None
    return str(compiled.module.operation)


def _layout_propagation_options(tile_sizes: tuple[int, ...]) -> tir.CompileOptions:
    options = tir.CompileOptions()
    options.tile_sizes = list(tile_sizes)
    options.codegen_strategy = tir.CodegenStrategy.LayoutPropagation
    return options


def _layout_propagation_auto_options() -> tir.CompileOptions:
    options = tir.CompileOptions()
    options.codegen_strategy = tir.CodegenStrategy.LayoutPropagation
    return options
