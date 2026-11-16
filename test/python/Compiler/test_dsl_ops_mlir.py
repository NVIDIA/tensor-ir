# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

# RUN: %pytest %s -x | FileCheck %s


import io

import pytest
from nv_tensor_ir import dsl as tir
from nv_tensor_ir._mlir import ir
from nv_tensor_ir.dsl.cuda_tile_backend import prepare_tensor_infos
from nv_tensor_ir.dsl.module_builder import build_mlir_module


@pytest.mark.parametrize("op_name", ["add", "sub", "mul", "div", "mod", "pow"])
def test_tensor_scalar_binary_ops(op_name):
    operation = {
        "add": lambda lhs, rhs: lhs + rhs,
        "sub": lambda lhs, rhs: lhs - rhs,
        "mul": lambda lhs, rhs: lhs * rhs,
        "div": lambda lhs, rhs: lhs / rhs,
        "mod": lambda lhs, rhs: lhs % rhs,
        "pow": lambda lhs, rhs: lhs**rhs,
    }.get(op_name)

    @tir.kernel
    def _tir_binary_ops(lhs, rhs):
        return operation(lhs, rhs)

    tensor = tir.TensorSpec((8, 8), dtype=tir.DataType.F16)
    output = tir.TensorSpec((8, 8), dtype=tir.DataType.F16)

    scalar = 3.14
    graph = tir.trace(_tir_binary_ops, tensor, scalar, output=output)
    module, _ = build_mlir_module(graph, "_tir_binary_ops")
    # CHECK-LABEL: @_tir_binary_ops
    # CHECK-SAME: %[[in0:.*]]: tensor<8x8xf16>
    # CHECK-SAME: %[[in1:.*]]: f32
    # CHECK: %[[splat:.*]] = splat %[[in1]] : tensor<8x8xf32>
    # CHECK: %[[convert:.*]] = convert %[[splat]] : tensor<8x8xf32> -> tensor<8x8xf16>
    # CHECK: %[[in0]], %[[convert]] : tensor<8x8xf16>
    print(module)

    graph = tir.trace(_tir_binary_ops, scalar, tensor, output=output)
    module, _ = build_mlir_module(graph, "_tir_binary_reflected_ops")
    # CHECK-LABEL: @_tir_binary_reflected_ops
    # CHECK-SAME: %[[in0:.*]]: f32
    # CHECK-SAME: %[[in1:.*]]: tensor<8x8xf16>
    # CHECK: %[[splat:.*]] = splat %[[in0]] : tensor<8x8xf32>
    # CHECK: %[[convert:.*]] = convert %[[splat]] : tensor<8x8xf32> -> tensor<8x8xf16>
    # CHECK: %[[convert]], %[[in1]] : tensor<8x8xf16>
    print(module)


@pytest.mark.parametrize("op_name", ["add", "sub", "mul", "div", "mod", "pow"])
def test_tensor_constexpr_binary_ops(op_name):
    operation = {
        "add": lambda lhs, rhs: lhs + rhs,
        "sub": lambda lhs, rhs: lhs - rhs,
        "mul": lambda lhs, rhs: lhs * rhs,
        "div": lambda lhs, rhs: lhs / rhs,
        "mod": lambda lhs, rhs: lhs % rhs,
        "pow": lambda lhs, rhs: lhs**rhs,
    }.get(op_name)

    constexpr = 3.14

    @tir.kernel
    def _tir_kernel_rhs(lhs):
        return operation(lhs, constexpr)

    tensor = tir.TensorSpec((8, 8), dtype=tir.DataType.F16)
    output = tir.TensorSpec((8, 8), dtype=tir.DataType.F16)

    graph = tir.trace(_tir_kernel_rhs, tensor, output=output)
    module, _ = build_mlir_module(graph, "_tir_kernel_rhs")
    # CHECK-LABEL: @_tir_kernel_rhs
    # CHECK-SAME: %[[in:.*]]: tensor<8x8xf16>
    # CHECK: %[[cst:.*]] = constant 3.14{{.*}} : f16
    # CHECK: %[[splat:.*]] = splat %[[cst]] : tensor<8x8xf16>
    # CHECK: %[[in]], %[[splat]] : tensor<8x8xf16>
    print(module)

    @tir.kernel
    def _tir_kernel_lhs(lhs):
        return operation(constexpr, lhs)

    graph = tir.trace(_tir_kernel_lhs, tensor, output=output)
    module, _ = build_mlir_module(graph, "_tir_kernel_lhs")
    # CHECK-LABEL: @_tir_kernel_lhs
    # CHECK-SAME: %[[in:.*]]: tensor<8x8xf16>
    # CHECK: %[[cst:.*]] = constant 3.14{{.*}} : f16
    # CHECK: %[[splat:.*]] = splat %[[cst]] : tensor<8x8xf16>
    # CHECK: %[[splat]], %[[in]] : tensor<8x8xf16>
    print(module)


def test_dynamic_splat_of_intermediate():
    @tir.kernel
    def kernel(a, b):
        return tir.full_like(tir.softplus(a + b), value=0.0)

    spec = tir.TensorSpec((8, 16), dtype=tir.DataType.F32)
    graph = tir.trace(kernel, spec, spec, output=spec)
    module, _ = build_mlir_module(
        graph,
        "dynamic_splat_of_intermediate",
        tensor_info_overrides=prepare_tensor_infos(graph, dynamic_shape=True),
    )
    # CHECK-LABEL: @dynamic_splat_of_intermediate
    # CHECK-SAME: %[[INPUT:[^:]+]]: tensor<?x?xf32>
    # CHECK: %[[M:.*]] = dim %[[INPUT]] dimension = 0 : tensor<?x?xf32>
    # CHECK: %[[N:.*]] = dim %[[INPUT]] dimension = 1 : tensor<?x?xf32>
    # CHECK: splat {{.*}} dynamic_dims(%[[M]], %[[N]]) : tensor<?x?xf32>
    print(module)


def test_dynamic_splat_of_ternary_operand():
    @tir.kernel
    def kernel(a, alpha):
        scale = tir.splat(alpha, shape=(8, 16), dtype=tir.DataType.F32)
        return tir.fma(a, scale, a)

    spec = tir.TensorSpec((8, 16), dtype=tir.DataType.F32)
    graph = tir.trace(kernel, spec, 1.25, output=spec)
    module, _ = build_mlir_module(
        graph,
        "dynamic_splat_of_ternary_operand",
        tensor_info_overrides=prepare_tensor_infos(graph, dynamic_shape=True),
    )
    # CHECK-LABEL: @dynamic_splat_of_ternary_operand
    # CHECK-SAME: %[[INPUT:[^:]+]]: tensor<?x?xf32>
    # CHECK: %[[M:.*]] = dim %[[INPUT]] dimension = 0 : tensor<?x?xf32>
    # CHECK: %[[N:.*]] = dim %[[INPUT]] dimension = 1 : tensor<?x?xf32>
    # CHECK: %[[SCALE:.*]] = splat {{.*}} dynamic_dims(%[[M]], %[[N]]) : tensor<?x?xf32>
    # CHECK: fma %[[INPUT]], %[[SCALE]], %[[INPUT]]
    print(module)


@pytest.mark.parametrize(
    "compute_type",
    [None, tir.DataType.F16, tir.DataType.BF16, tir.DataType.F32, tir.DataType.F64],
)
def test_reduce_compute_type(compute_type):
    @tir.kernel
    def reduction(x):
        return tir.reduce(x, dimensions=(0,), compute_type=compute_type)

    graph = tir.trace(
        reduction,
        tir.TensorSpec((8,), dtype=tir.DataType.F32),
        output=tir.TensorSpec((1,), dtype=tir.DataType.F32),
    )
    module, context = build_mlir_module(graph, "reduction")
    with context:
        assert module.operation.verify()
        text = str(module)
        if compute_type is None:
            assert "compute_type" not in text
        else:
            assert f"compute_type = {compute_type.value}" in text
        assert str(ir.Module.parse(text)) == text
        bytecode = io.BytesIO()
        module.operation.write_bytecode(bytecode)
        assert str(ir.Module.parse(bytecode.getvalue())) == text


@pytest.mark.parametrize(
    "compute_type", [tir.DataType.SI32, tir.DataType.F8E4M3FN, "f32"]
)
def test_reduce_invalid_compute_type(compute_type):
    @tir.kernel
    def reduction(x):
        return tir.reduce(x, dimensions=(0,), compute_type=compute_type)

    with pytest.raises(TypeError):
        tir.trace(
            reduction,
            tir.TensorSpec((8,), dtype=tir.DataType.F32),
            output=tir.TensorSpec((1,), dtype=tir.DataType.F32),
        )


def test_reduce_integer_compute_type():
    @tir.kernel
    def reduction(x):
        return tir.reduce(x, dimensions=(0,), compute_type=tir.DataType.F32)

    with pytest.raises(TypeError, match="floating-point input"):
        tir.trace(
            reduction,
            tir.TensorSpec((8,), dtype=tir.DataType.SI32),
            output=tir.TensorSpec((1,), dtype=tir.DataType.SI32),
        )
