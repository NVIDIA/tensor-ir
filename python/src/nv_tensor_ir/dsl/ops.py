# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from enum import Enum

from nv_tensor_ir._mlir.dialects.nv_tensor_ir import IntegerOverflow, RoundingMode

from .dtypes import (
    DataType,
    UNSIGNED_INTEGER_DTYPES,
    is_float_dtype,
    is_integer_dtype,
    normalize_dtype,
    supports_scalar_attr,
)
from .tracing import (
    BinaryOp,
    MovementOp,
    NodeKind,
    TensorInfo,
    TraceGraph,
    TraceOpEnum,
    TracedScalar,
    TernaryOp,
    TracedTensor,
    UnaryOp,
    _binary as _trace_binary,
    _check_binary_tensor_types,
    _check_same_graph,
    _check_same_tensor_shape,
    _check_same_tensor_type,
    _cmp as _trace_cmp,
    _contiguous_stride,
    _current_trace_graph,
    _matmul as _trace_matmul,
    _promote_and_broadcast_to,
    _trace_graph_context,
)

from .utils import get_raw_func_locations


class _DynamicExtent(Enum):
    DYNAMIC = "dynamic"


DYNAMIC = _DynamicExtent.DYNAMIC
"""A dynamic extent in an explicit shape_cast target shape."""


__all__ = [
    "DYNAMIC",
    "abs",
    "add",
    "add_square",
    "atan2",
    "broadcast",
    "ceil",
    "cmp",
    "concatenate",
    "constant",
    "convert",
    "shape_cast",
    "cos",
    "cosh",
    "div",
    "elu",
    "exp",
    "exp2",
    "expm1",
    "fma",
    "floor",
    "full_like",
    "gelu_approx_tanh",
    "iota",
    "iota_like",
    "log",
    "log2",
    "log1p",
    "logical_and",
    "logical_not",
    "logical_or",
    "matmul",
    "max",
    "min",
    "mod",
    "mul",
    "mul_high",
    "neg",
    "negi",
    "pow",
    "reduce",
    "rem",
    "relu",
    "reciprocal",
    "reshape",
    "rsqrt",
    "sigmoid",
    "sin",
    "sinh",
    "slice",
    "softplus",
    "splat",
    "sqrt",
    "scan_slice",
    "shift_left",
    "shift_right",
    "sub",
    "swish",
    "tan",
    "tanh",
    "transpose",
    "where",
    "xor",
]


def _ensure_traced(value: object, op_name: str) -> TracedTensor:
    if not isinstance(value, TracedTensor):
        raise TypeError(f"tir.{op_name} expects a traced tensor")
    return value


def _scalar_info(dtype: DataType) -> TensorInfo:
    return TensorInfo(
        name="constant",
        dtype=dtype,
        shape=(),
        stride=(),
    )


def _constant(graph, dtype: DataType, value: object) -> TracedTensor:
    return graph.add_node(
        NodeKind.CONSTANT,
        "constant",
        (),
        _scalar_info(dtype),
        kwargs={"value": value},
    )


def _shape_tuple(shape: object, op_name: str) -> tuple[int, ...]:
    if not isinstance(shape, (list, tuple)):
        raise TypeError(f"tir.{op_name} shape must be a list or tuple")
    parsed = tuple(int(dim) for dim in shape)
    if not parsed or any(dim <= 0 for dim in parsed):
        raise TypeError(f"tir.{op_name} shape dimensions must be positive")
    return parsed


def _result_shape_kwargs(
    dynamic_dimensions: tuple[bool | None, ...] | None, rank: int
) -> dict[str, object]:
    if dynamic_dimensions is None:
        return {}
    if not isinstance(dynamic_dimensions, tuple) or any(
        flag is not None and type(flag) is not bool for flag in dynamic_dimensions
    ):
        raise TypeError("dynamic_dimensions must be a tuple of bool or None")
    if len(dynamic_dimensions) != rank:
        raise ValueError("dynamic_dimensions must have one entry per result dimension")
    return {"dynamic_dimensions": dynamic_dimensions}


def _num_elements(shape: tuple[int, ...]) -> int:
    total = 1
    for dim in shape:
        total *= dim
    return total


def _permutation_tuple(permutation: object, rank: int) -> tuple[int, ...]:
    if not isinstance(permutation, (list, tuple)):
        raise TypeError("tir.transpose permutation must be a list or tuple")
    parsed = tuple(int(dim) for dim in permutation)
    if sorted(parsed) != list(range(rank)):
        raise TypeError("tir.transpose permutation must be a valid permutation")
    return parsed


def _index_tuple(values: object, op_name: str, attr_name: str) -> tuple[int, ...]:
    if not isinstance(values, (list, tuple)):
        raise TypeError(f"tir.{op_name} {attr_name} must be a list or tuple")
    return tuple(int(value) for value in values)


def _dimension(value: object, rank: int, op_name: str) -> int:
    dimension = int(value)
    if dimension < 0 or dimension >= rank:
        raise TypeError(f"tir.{op_name} dimension must be in range [0, {rank})")
    return dimension


def _dimensions(values: object, rank: int, op_name: str) -> tuple[int, ...]:
    if not isinstance(values, (list, tuple)):
        raise TypeError(f"tir.{op_name} dimensions must be a list or tuple")
    parsed = tuple(_dimension(value, rank, op_name) for value in values)
    if not parsed:
        raise TypeError(f"tir.{op_name} dimensions must not be empty")
    if len(set(parsed)) != len(parsed):
        raise TypeError(f"tir.{op_name} dimensions must be unique")
    return parsed


def _unary(op: TraceOpEnum, value: object, **kwargs: object) -> TracedTensor:
    op_name = op.value
    tensor = _ensure_traced(value, op_name)
    return tensor._graph.add_node(
        NodeKind.UNARY, op, (tensor._id,), tensor.tensor_info, kwargs=kwargs
    )


def _float_unary(op: UnaryOp, value: object) -> TracedTensor:
    tensor = _ensure_traced(value, op.value)
    if not is_float_dtype(tensor.tensor_info.dtype):
        raise TypeError(f"tir.{op.value} expects a floating-point tensor operand")
    return _unary(op, tensor)


def _unary_with_beta(op: TraceOpEnum, value: object, beta: float) -> TracedTensor:
    tensor = _ensure_traced(value, op.value)
    return _unary(op, tensor, beta=float(beta))


def _binary(op: TraceOpEnum, lhs: object, rhs: object) -> TracedTensor:
    op_name = op.value
    lhs_is_scalar = isinstance(lhs, TracedScalar)
    rhs_is_scalar = isinstance(rhs, TracedScalar)

    if lhs_is_scalar and not rhs_is_scalar:
        rhs_tensor = _ensure_traced(rhs, op_name)
        lhs_tensor = _promote_and_broadcast_to(lhs, rhs_tensor)
    elif rhs_is_scalar and not lhs_is_scalar:
        lhs_tensor = _ensure_traced(lhs, op_name)
        rhs_tensor = _promote_and_broadcast_to(rhs, lhs_tensor)
    else:
        lhs_tensor = _ensure_traced(lhs, op_name)
        rhs_tensor = _ensure_traced(rhs, op_name)
    return _trace_binary(lhs_tensor, rhs_tensor, op)


def _binary_with_beta(
    op: TraceOpEnum, lhs: object, rhs: object, beta: float
) -> TracedTensor:
    op_name = op.value
    lhs_tensor = _ensure_traced(lhs, op_name)
    rhs_tensor = _ensure_traced(rhs, op_name)
    _check_same_graph(lhs_tensor, rhs_tensor, op_name)
    _check_binary_tensor_types(lhs_tensor.tensor_info, rhs_tensor.tensor_info, op)
    return lhs_tensor._graph.add_node(
        NodeKind.BINARY,
        op,
        (lhs_tensor._id, rhs_tensor._id),
        lhs_tensor.tensor_info,
        kwargs={"beta": float(beta)},
    )


def _logical_binary(op: BinaryOp, lhs: object, rhs: object) -> TracedTensor:
    tensor = _ensure_traced(lhs, op.value)
    if tensor.tensor_info.dtype != DataType.BOOL:
        raise TypeError(f"tir.{op.value} expects boolean tensor operands")
    return _integer_binary(op, tensor, rhs)


def _integer_binary(
    op: BinaryOp,
    lhs: object,
    rhs: object,
    *,
    unsigned_only: bool = False,
    **kwargs: object,
) -> TracedTensor:
    lhs_tensor = _ensure_traced(lhs, op.value)
    rhs_tensor = _ensure_traced(rhs, op.value)
    _check_same_graph(lhs_tensor, rhs_tensor, op.value)
    _check_same_tensor_type(lhs_tensor.tensor_info, rhs_tensor.tensor_info, op.value)
    dtype = lhs_tensor.tensor_info.dtype
    valid = is_integer_dtype(dtype)
    if unsigned_only:
        valid = dtype in UNSIGNED_INTEGER_DTYPES or dtype == DataType.BOOL
    if not valid:
        qualifier = "unsigned integer or boolean" if unsigned_only else "integer"
        raise TypeError(f"tir.{op.value} expects {qualifier} tensor operands")
    return lhs_tensor._graph.add_node(
        NodeKind.BINARY,
        op,
        (lhs_tensor._id, rhs_tensor._id),
        lhs_tensor.tensor_info,
        kwargs=kwargs,
    )


def _logical_not(value: object) -> TracedTensor:
    tensor = _ensure_traced(value, "logical_not")
    if tensor.tensor_info.dtype != DataType.BOOL:
        raise TypeError("tir.logical_not expects an i1 tensor operand")
    return _unary(UnaryOp.LOGICAL_NOT, tensor)


def relu(value: object) -> TracedTensor:
    return _unary(UnaryOp.RELU_FWD, value)


def abs(value: object) -> TracedTensor:
    return _unary(UnaryOp.ABS, value)


def ceil(value: object) -> TracedTensor:
    return _unary(UnaryOp.CEIL, value)


def cos(value: object) -> TracedTensor:
    return _unary(UnaryOp.COS, value)


def cosh(value: object) -> TracedTensor:
    return _float_unary(UnaryOp.COSH, value)


def exp(value: object, *, rounding_mode: str = "full") -> TracedTensor:
    """Compute exp with ``"full"`` (default) or ``"approx"`` accuracy.

    CUDA Tile evaluates FP16/BF16 in FP32 before rounding back. Approximate
    FP64 is not supported. Approximate exp requires Tile IR 13.3 or newer.
    ``"full"`` selects CUDA Math accuracy, not correctly rounded results.
    """
    if not isinstance(rounding_mode, str):
        raise TypeError("tir.exp rounding_mode must be a string")
    if rounding_mode not in ("full", "approx"):
        raise ValueError('tir.exp rounding_mode must be "full" or "approx"')
    tensor = _ensure_traced(value, "exp")
    dtype = tensor.tensor_info.dtype
    if dtype not in (DataType.F16, DataType.BF16, DataType.F32, DataType.F64):
        raise TypeError("tir.exp rounding_mode requires floating-point input")
    if rounding_mode == "approx" and dtype == DataType.F64:
        raise ValueError("tir.exp approx rounding_mode does not support FP64")
    return _unary(UnaryOp.EXP, tensor, rounding_mode=rounding_mode)


def exp2(value: object, *, ftz: bool = False) -> TracedTensor:
    tensor = _ensure_traced(value, "exp2")
    if not is_float_dtype(tensor.tensor_info.dtype):
        raise TypeError("tir.exp2 expects a floating-point tensor operand")
    if ftz and tensor.tensor_info.dtype != DataType.F32:
        raise ValueError("tir.exp2 ftz is only supported for f32 tensors")
    return tensor._graph.add_node(
        NodeKind.UNARY,
        UnaryOp.EXP2,
        (tensor._id,),
        tensor.tensor_info,
        kwargs={"ftz": bool(ftz)},
    )


def expm1(value: object) -> TracedTensor:
    return _unary(UnaryOp.EXPM1, value)


def floor(value: object) -> TracedTensor:
    return _unary(UnaryOp.FLOOR, value)


def log(value: object) -> TracedTensor:
    return _unary(UnaryOp.LOG, value)


def log2(value: object) -> TracedTensor:
    return _float_unary(UnaryOp.LOG2, value)


def log1p(value: object) -> TracedTensor:
    return _unary(UnaryOp.LOG1P, value)


def neg(value: object) -> TracedTensor:
    """Negate a tensor; integer results wrap at the storage width."""
    tensor = _ensure_traced(value, "neg")
    if is_integer_dtype(tensor.tensor_info.dtype):
        return negi(tensor)
    return _unary(UnaryOp.NEG, tensor)


def negi(value: object, *, overflow: str = "none") -> TracedTensor:
    """Negate integer bits using the selected overflow assumptions."""
    tensor = _ensure_traced(value, "negi")
    dtype = tensor.tensor_info.dtype
    if not is_integer_dtype(dtype):
        raise TypeError("tir.negi requires an integer tensor")
    if overflow not in {
        str(mode) for mode in IntegerOverflow if mode != IntegerOverflow.NUW
    }:
        raise ValueError("tir.negi overflow must be none, no_signed_wrap, or no_wrap")
    return _unary(UnaryOp.NEG_I, tensor, overflow=overflow)


def sqrt(value: object) -> TracedTensor:
    return _unary(UnaryOp.SQRT, value)


def reciprocal(value: object) -> TracedTensor:
    return _unary(UnaryOp.RECIPROCAL, value)


def rsqrt(value: object) -> TracedTensor:
    return _unary(UnaryOp.RSQRT, value)


def sin(value: object) -> TracedTensor:
    return _unary(UnaryOp.SIN, value)


def sinh(value: object) -> TracedTensor:
    return _float_unary(UnaryOp.SINH, value)


def tan(value: object) -> TracedTensor:
    return _unary(UnaryOp.TAN, value)


def sigmoid(value: object) -> TracedTensor:
    return _unary(UnaryOp.SIGMOID_FWD, value)


def tanh(value: object) -> TracedTensor:
    return _unary(UnaryOp.TANH_FWD, value)


def gelu_approx_tanh(value: object) -> TracedTensor:
    return _unary(UnaryOp.GELU_APPROX_TANH_FWD, value)


def softplus(value: object, *, beta: float = 1.0) -> TracedTensor:
    """Apply TensorIR softplus with the given beta parameter."""
    return _unary_with_beta(UnaryOp.SOFTPLUS_FWD, value, beta)


def swish(value: object, *, beta: float = 1.0) -> TracedTensor:
    """Apply TensorIR swish: ``x * sigmoid(beta * x)``."""
    return _unary_with_beta(UnaryOp.SWISH_FWD, value, beta)


def elu(value: object, *, beta: float = 1.0) -> TracedTensor:
    """Apply TensorIR ELU; beta corresponds to PyTorch's ``alpha``."""
    return _unary_with_beta(UnaryOp.ELU_FWD, value, beta)


def convert(
    value: object,
    *,
    dtype: object,
    dynamic_dimensions: tuple[bool | None, ...] | None = None,
) -> TracedTensor:
    tensor = _ensure_traced(value, "convert")
    result_info = replace(tensor.tensor_info, dtype=normalize_dtype(dtype))
    return tensor._graph.add_node(
        NodeKind.CONVERT,
        "convert",
        (tensor._id,),
        result_info,
        kwargs=_result_shape_kwargs(dynamic_dimensions, len(result_info.shape)),
    )


def shape_cast(
    value: object,
    *,
    shape: tuple[int | _DynamicExtent, ...],
) -> TracedTensor:
    """Change static shape information while preserving runtime shape and values.

    Each target dimension is DYNAMIC or a nonnegative integer. The target rank
    must match the input rank, and static extents must equal the traced extents.
    Refining a dynamic IR extent asserts that runtime extent without a check.
    For example, shape=(DYNAMIC, 32) makes only the first dimension dynamic.
    """
    tensor = _ensure_traced(value, "shape_cast")
    if not isinstance(shape, tuple) or any(
        dim is not DYNAMIC and (type(dim) is not int or dim < 0) for dim in shape
    ):
        raise TypeError(
            "shape_cast shape must be a tuple of DYNAMIC or nonnegative integers"
        )
    if len(shape) != len(tensor.tensor_info.shape):
        raise ValueError("shape_cast must preserve rank")
    if any(
        dim is not DYNAMIC and dim != extent
        for dim, extent in zip(shape, tensor.tensor_info.shape, strict=True)
    ):
        raise ValueError("shape_cast static extents must match the traced shape")
    return tensor._graph.add_node(
        NodeKind.MOVEMENT,
        MovementOp.SHAPE_CAST,
        (tensor._id,),
        tensor.tensor_info,
        kwargs={"dynamic_dimensions": tuple(dim is DYNAMIC for dim in shape)},
    )


def reshape(
    value: object,
    *,
    shape: object,
    dynamic_dimensions: tuple[bool | None, ...] | None = None,
) -> TracedTensor:
    tensor = _ensure_traced(value, "reshape")
    result_shape = _shape_tuple(shape, "reshape")
    if _num_elements(result_shape) != _num_elements(tensor.tensor_info.shape):
        raise TypeError("reshape must preserve the number of elements")
    result_info = replace(
        tensor.tensor_info,
        shape=result_shape,
        stride=_contiguous_stride(result_shape),
    )
    return tensor._graph.add_node(
        NodeKind.MOVEMENT,
        MovementOp.RESHAPE,
        (tensor._id,),
        result_info,
        kwargs=_result_shape_kwargs(dynamic_dimensions, len(result_shape)),
    )


def transpose(value: object, *, permutation: object) -> TracedTensor:
    tensor = _ensure_traced(value, "transpose")
    permutation_tuple = _permutation_tuple(permutation, len(tensor.tensor_info.shape))
    result_info = replace(
        tensor.tensor_info,
        shape=tuple(tensor.tensor_info.shape[dim] for dim in permutation_tuple),
        stride=tuple(tensor.tensor_info.stride[dim] for dim in permutation_tuple),
    )
    return tensor._graph.add_node(
        NodeKind.MOVEMENT,
        MovementOp.TRANSPOSE,
        (tensor._id,),
        result_info,
        kwargs={"permutation": permutation_tuple},
    )


def broadcast(
    value: object,
    *,
    shape: object,
    dynamic_dimensions: tuple[bool | None, ...] | None = None,
) -> TracedTensor:
    tensor = _ensure_traced(value, "broadcast")
    result_shape = _shape_tuple(shape, "broadcast")
    if len(result_shape) != len(tensor.tensor_info.shape):
        raise TypeError("broadcast input and output must have the same rank")

    changed_dim = False
    for input_dim, output_dim in zip(tensor.tensor_info.shape, result_shape):
        if input_dim == output_dim:
            continue
        if input_dim == 1 and output_dim > 1:
            changed_dim = True
            continue
        raise TypeError("broadcast can only expand dimensions whose input size is 1")
    if not changed_dim:
        raise TypeError("broadcast must expand at least one dimension")

    result_info = replace(
        tensor.tensor_info,
        shape=result_shape,
        stride=_contiguous_stride(result_shape),
    )
    return tensor._graph.add_node(
        NodeKind.MOVEMENT,
        MovementOp.BROADCAST,
        (tensor._id,),
        result_info,
        kwargs=_result_shape_kwargs(dynamic_dimensions, len(result_shape)),
    )


def slice(
    value: object,
    *,
    starts: object,
    limits: object,
    strides: object | None = None,
) -> TracedTensor:
    tensor = _ensure_traced(value, "slice")
    rank = len(tensor.tensor_info.shape)
    start_values = _index_tuple(starts, "slice", "starts")
    limit_values = _index_tuple(limits, "slice", "limits")
    stride_values = (
        (1,) * rank if strides is None else _index_tuple(strides, "slice", "strides")
    )
    if len(start_values) != rank or len(limit_values) != rank:
        raise TypeError("slice starts and limits must match input rank")
    if len(stride_values) != rank:
        raise TypeError("slice strides must match input rank")

    result_shape: list[int] = []
    for dim, start, limit, stride in zip(
        tensor.tensor_info.shape, start_values, limit_values, stride_values
    ):
        if start < 0 or limit < 0:
            raise TypeError("slice starts and limits must be non-negative")
        if stride <= 0:
            raise TypeError("slice strides must be positive")
        if limit <= start:
            raise TypeError("slice limits must be greater than starts")
        if limit > dim:
            raise TypeError("slice limits must be within the input shape")
        result_shape.append(1 + (limit - 1 - start) // stride)

    result_info = replace(
        tensor.tensor_info,
        shape=tuple(result_shape),
        stride=_contiguous_stride(tuple(result_shape)),
    )
    return tensor._graph.add_node(
        NodeKind.MOVEMENT,
        MovementOp.SLICE,
        (tensor._id,),
        result_info,
        kwargs={
            "starts": start_values,
            "limits": limit_values,
            "strides": stride_values,
        },
    )


def concatenate(values: object, *, dimension: int) -> TracedTensor:
    if not isinstance(values, (list, tuple)):
        raise TypeError("tir.concatenate values must be a list or tuple")
    if len(values) < 2:
        raise TypeError("tir.concatenate expects at least two tensors")

    tensors = tuple(_ensure_traced(value, "concatenate") for value in values)
    first = tensors[0]
    rank = len(first.tensor_info.shape)
    concat_dim = _dimension(dimension, rank, "concatenate")

    result_shape = list(first.tensor_info.shape)
    for tensor in tensors[1:]:
        _check_same_graph(first, tensor, "concatenate")
        if tensor.tensor_info.dtype != first.tensor_info.dtype:
            raise TypeError("concatenate operands must have the same dtype")
        if len(tensor.tensor_info.shape) != rank:
            raise TypeError("concatenate operands must have the same rank")
        for dim, (expected, actual) in enumerate(
            zip(first.tensor_info.shape, tensor.tensor_info.shape, strict=True)
        ):
            if dim == concat_dim:
                continue
            if expected != actual:
                raise TypeError(
                    "concatenate operands must match outside the concat dimension"
                )
        result_shape[concat_dim] += tensor.tensor_info.shape[concat_dim]

    shape = tuple(result_shape)
    result_info = replace(
        first.tensor_info,
        shape=shape,
        stride=_contiguous_stride(shape),
    )
    return first._graph.add_node(
        NodeKind.CONCATENATE,
        "concatenate",
        tuple(tensor._id for tensor in tensors),
        result_info,
        kwargs={"dimension": concat_dim},
    )


def scan_slice(
    initial: object,
    inputs: Sequence[object],
    body: Callable[..., object],
    *,
    scan_dimensions: Sequence[int],
    output_dimensions: Sequence[int],
    reverse: bool = False,
) -> tuple[TracedTensor, ...]:
    """Trace a restricted user-defined recurrence into one Tensor IR scan_slice.

    The body receives ``(carry, *input_slices)`` and returns
    ``(next_carry, *step_outputs)``. This initial implementation supports one
    carry and statically shaped scanned inputs. The final carry retains the
    initial carry's shape and dtype. Convert it explicitly if needed; reshape
    the output outside the kernel.
    """
    carry = _ensure_traced(initial, "scan_slice")
    scanned = tuple(_ensure_traced(value, "scan_slice") for value in inputs)
    if not scanned:
        raise TypeError("tir.scan_slice expects at least one scanned input")
    for value in scanned:
        _check_same_graph(carry, value, "scan_slice")
        if value._id not in carry._graph.input_ids:
            raise ValueError("scan_slice inputs currently must be kernel arguments")
    dimensions = tuple(int(dimension) for dimension in scan_dimensions)
    if len(dimensions) != len(scanned):
        raise ValueError("scan_dimensions must contain one entry per input")

    extent = None
    element_infos = []
    carry_shape = carry.tensor_info.shape
    carry_dimensions = tuple(size for size in carry_shape if size != 1)
    for value, dimension in zip(scanned, dimensions, strict=True):
        shape = value.tensor_info.shape
        if dimension < 0 or dimension >= len(shape):
            raise ValueError("scan dimension is out of range")
        if extent is None:
            extent = shape[dimension]
        elif extent != shape[dimension]:
            raise ValueError("all scanned inputs must have the same extent")
        element_shape = shape[:dimension] + shape[dimension + 1 :]
        slice_dimensions = tuple(size for size in element_shape if size != 1)
        if carry_dimensions[: len(slice_dimensions)] != slice_dimensions:
            raise ValueError(
                "scan_slice input non-unit dimensions must match a prefix of the non-unit carry dimensions"
            )
        element_infos.append(
            replace(
                value.tensor_info,
                shape=element_shape,
                stride=_contiguous_stride(element_shape),
            )
        )
    src_file, begin_loc, end_loc = get_raw_func_locations(body)
    region = TraceGraph(src_file, begin_loc, end_loc)
    region_args = [region.add_input(replace(carry.tensor_info, name="carry"))]
    region_args.extend(
        region.add_input(replace(info, name=f"scan_slice_input_{index}"))
        for index, info in enumerate(element_infos)
    )
    with _trace_graph_context(region):
        body_result = body(*region_args)
    body_results = body_result if isinstance(body_result, tuple) else (body_result,)
    if not body_results or not all(
        isinstance(value, TracedTensor) for value in body_results
    ):
        raise TypeError("scan_slice body must return traced tensors")
    for value in body_results:
        if value._graph is not region:
            raise TypeError(
                "scan_slice body cannot return values captured from the outer graph"
            )
    _check_same_tensor_type(
        body_results[0].tensor_info, carry.tensor_info, "scan_slice carry result"
    )

    output_dims = tuple(int(dimension) for dimension in output_dimensions)
    if len(output_dims) + 1 != len(body_results):
        raise ValueError("output_dimensions must contain one entry per step output")
    result_infos = [
        replace(
            carry.tensor_info,
            stride=_contiguous_stride(carry_shape),
        )
    ]
    for value, dimension in zip(body_results[1:], output_dims, strict=True):
        info = value.tensor_info
        if len(info.shape) != len(carry_shape) or any(
            value_dim not in (1, carry_dim)
            for value_dim, carry_dim in zip(info.shape, carry_shape, strict=True)
        ):
            raise ValueError(
                "scan_slice step outputs must have carry rank and dimensions"
                " matching the carry or one"
            )
        if dimension < 0 or dimension > len(info.shape):
            raise ValueError("scan_slice output dimension is out of range")
        shape = info.shape[:dimension] + (extent,) + info.shape[dimension:]
        result_infos.append(
            replace(info, shape=shape, stride=_contiguous_stride(shape))
        )
    region.result_ids = [value._id for value in body_results]
    return carry._graph.add_multi_result_node(
        NodeKind.SCAN_SLICE,
        "scan_slice",
        (carry._id, *(value._id for value in scanned)),
        tuple(result_infos),
        kwargs={
            "scan_dimensions": dimensions,
            "output_dimensions": output_dims,
            "reverse": bool(reverse),
            "region": region,
        },
    )


def iota_like(like: object, *, dimension: int) -> TracedTensor:
    like_tensor = _ensure_traced(like, "iota_like")
    if like_tensor.tensor_info.dtype == DataType.BOOL:
        raise TypeError("iota_like does not support bool tensors")
    iota_dim = _dimension(dimension, len(like_tensor.tensor_info.shape), "iota_like")
    return like_tensor._graph.add_node(
        NodeKind.IOTA,
        "iota",
        (like_tensor._id,),
        like_tensor.tensor_info,
        kwargs={"dimension": iota_dim},
    )


def iota(*, shape: object, dtype: DataType, dimension: int) -> TracedTensor:
    """Create an iota tensor without adding a graph input."""
    iota_shape = _shape_tuple(shape, "iota")
    iota_dtype = normalize_dtype(dtype)
    if iota_dtype == DataType.BOOL:
        raise TypeError("iota does not support bool tensors")
    iota_dim = _dimension(dimension, len(iota_shape), "iota")
    return _current_trace_graph("iota").add_node(
        NodeKind.IOTA,
        "iota",
        (),
        TensorInfo(
            name="iota",
            dtype=iota_dtype,
            shape=iota_shape,
            stride=_contiguous_stride(iota_shape),
        ),
        kwargs={"dimension": iota_dim},
    )


_REDUCTION_MODES = {
    "add",
    "amax",
    "avg",
    "max",
    "min",
    "mul",
    "mul_no_zeros",
    "norm1",
    "norm2",
}


def reduce(
    value: object,
    *,
    dimensions: object,
    mode: str = "add",
    compute_type: DataType | None = None,
) -> TracedTensor:
    """Reduce a tensor over dimensions while keeping reduced dimensions.

    Supported modes are ``add`` (sum), ``avg`` (mean), ``max``, ``min``,
    ``mul`` (product), ``mul_no_zeros`` (product with zeros treated as one),
    ``amax`` (max of absolute values), ``norm1`` (sum of absolute values), and
    ``norm2`` (sqrt of summed squares).

    ``compute_type`` selects F16, BF16, F32, or F64 for all reduction arithmetic,
    including input conversion and normalization. The result keeps the input
    dtype. By default, sums, products, averages, and norms use F32 for narrow
    floats; extrema and F32/F64 reductions retain the input dtype.
    """
    tensor = _ensure_traced(value, "reduce")
    if tensor.tensor_info.dtype == DataType.BOOL:
        raise TypeError("reduce does not support bool tensors")
    if compute_type is not None:
        compute_type = normalize_dtype(compute_type)
        if compute_type not in {
            DataType.F16,
            DataType.BF16,
            DataType.F32,
            DataType.F64,
        }:
            raise TypeError("reduce compute_type must be F16, BF16, F32, or F64")
        if not is_float_dtype(tensor.tensor_info.dtype):
            raise TypeError("reduce compute_type requires floating-point input")
    if mode not in _REDUCTION_MODES:
        raise TypeError(
            f"reduce mode must be one of {sorted(_REDUCTION_MODES)}, got {mode!r}"
        )
    reduce_dims = _dimensions(dimensions, len(tensor.tensor_info.shape), "reduce")
    result_shape = list(tensor.tensor_info.shape)
    for dim in reduce_dims:
        result_shape[dim] = 1
    shape = tuple(result_shape)
    result_info = replace(
        tensor.tensor_info,
        shape=shape,
        stride=_contiguous_stride(shape),
    )
    return tensor._graph.add_node(
        NodeKind.REDUCE,
        "reduce",
        (tensor._id,),
        result_info,
        kwargs={"dimensions": reduce_dims, "mode": mode, "compute_type": compute_type},
    )


def full_like(like: object, *, value: object) -> TracedTensor:
    """Create a tensor filled with a Python scalar and shaped like ``like``.

    ``value`` must be a Python scalar. TracedTensor scalar operands are not part
    of the public DSL until scalar-consuming operations are added.
    """
    like_tensor = _ensure_traced(like, "full_like")
    if isinstance(value, TracedTensor):
        raise TypeError("full_like value must be a Python scalar")
    if not supports_scalar_attr(like_tensor.tensor_info.dtype):
        raise TypeError(
            "full_like does not support scalar constants for tensor dtype "
            f"{like_tensor.tensor_info.dtype}"
        )
    scalar = _constant(like_tensor._graph, like_tensor.tensor_info.dtype, value)
    return like_tensor._graph.add_node(
        NodeKind.SPLAT,
        "splat",
        (scalar._id,),
        like_tensor.tensor_info,
        kwargs={"like": like_tensor._id},
    )


def constant(value: object, *, shape: object, dtype: DataType) -> TracedTensor:
    """Create a statically shaped dense tensor constant."""
    if isinstance(value, TracedTensor):
        raise TypeError("constant value must be a Python scalar")
    constant_shape = _shape_tuple(shape, "constant")
    constant_dtype = normalize_dtype(dtype)
    return _current_trace_graph("constant").add_node(
        NodeKind.CONSTANT,
        "constant",
        (),
        TensorInfo(
            name="constant",
            dtype=constant_dtype,
            shape=constant_shape,
            stride=_contiguous_stride(constant_shape),
        ),
        kwargs={"value": value, "is_tensor": True},
    )


def splat(
    value: object,
    *,
    shape: object,
    dtype: DataType,
    dynamic_dimensions: tuple[bool | None, ...] | None = None,
) -> TracedTensor:
    """Splat a Python or traced scalar into a statically shaped tensor."""
    splat_shape = _shape_tuple(shape, "splat")
    splat_dtype = normalize_dtype(dtype)
    if isinstance(value, TracedScalar):
        if value.dtype != splat_dtype:
            raise TypeError("splat traced value and result must have the same dtype")
        graph = value._graph
        scalar = value
    elif isinstance(value, TracedTensor):
        raise TypeError("splat traced value must be a scalar")
    else:
        graph = _current_trace_graph("splat")
        scalar = _constant(graph, splat_dtype, value)
    return graph.add_node(
        NodeKind.SPLAT,
        "splat",
        (scalar._id,),
        TensorInfo(
            name="splat",
            dtype=splat_dtype,
            shape=splat_shape,
            stride=_contiguous_stride(splat_shape),
        ),
        kwargs=_result_shape_kwargs(dynamic_dimensions, len(splat_shape)),
    )


def cmp(lhs: object, rhs: object, *, predicate: str) -> TracedTensor:
    lhs_tensor = _ensure_traced(lhs, "cmp")
    rhs_tensor = _ensure_traced(rhs, "cmp")
    return _trace_cmp(lhs_tensor, rhs_tensor, predicate)


def add(lhs: object, rhs: object) -> TracedTensor:
    """Add two tensors elementwise."""
    return _binary(BinaryOp.ADD, lhs, rhs)


def sub(lhs: object, rhs: object) -> TracedTensor:
    """Subtract ``rhs`` from ``lhs`` elementwise."""
    return _binary(BinaryOp.SUB, lhs, rhs)


def mul(lhs: object, rhs: object) -> TracedTensor:
    """Multiply two tensors elementwise."""
    return _binary(BinaryOp.MUL, lhs, rhs)


def mul_high(lhs: object, rhs: object) -> TracedTensor:
    """Return the high half of each unsigned integer product."""
    return _integer_binary(BinaryOp.MUL_HIGH, lhs, rhs, unsigned_only=True)


def div(lhs: object, rhs: object) -> TracedTensor:
    """Divide ``lhs`` by ``rhs`` elementwise."""
    return _binary(BinaryOp.DIV, lhs, rhs)


def max(lhs: object, rhs: object) -> TracedTensor:
    return _binary(BinaryOp.MAX, lhs, rhs)


def min(lhs: object, rhs: object) -> TracedTensor:
    return _binary(BinaryOp.MIN, lhs, rhs)


def add_square(lhs: object, rhs: object) -> TracedTensor:
    return _binary(BinaryOp.ADD_SQUARE, lhs, rhs)


def atan2(lhs: object, rhs: object) -> TracedTensor:
    """Compute elementwise ``atan2(lhs, rhs)``."""
    return _binary(BinaryOp.ATAN2, lhs, rhs)


def mod(lhs: object, rhs: object) -> TracedTensor:
    """Remainder with Python ``%`` / ``torch.remainder`` sign semantics."""
    return _binary(BinaryOp.MOD, lhs, rhs)


def rem(lhs: object, rhs: object) -> TracedTensor:
    """Remainder with C ``fmod`` / ``torch.fmod`` sign semantics."""
    return _binary(BinaryOp.REM, lhs, rhs)


def pow(lhs: object, rhs: object) -> TracedTensor:
    return _binary(BinaryOp.POW, lhs, rhs)


def logical_and(lhs: object, rhs: object) -> TracedTensor:
    return _logical_binary(BinaryOp.AND, lhs, rhs)


def logical_not(value: object) -> TracedTensor:
    return _logical_not(value)


def logical_or(lhs: object, rhs: object) -> TracedTensor:
    return _logical_binary(BinaryOp.OR, lhs, rhs)


def xor(lhs: object, rhs: object) -> TracedTensor:
    return _integer_binary(BinaryOp.XOR, lhs, rhs)


def shift_left(lhs: object, rhs: object, *, overflow: str = "none") -> TracedTensor:
    """Shift left using unsigned counts and the selected overflow assumptions."""
    if overflow not in {str(mode) for mode in IntegerOverflow}:
        raise ValueError(
            "tir.shift_left overflow must be none, no_signed_wrap, "
            "no_unsigned_wrap, or no_wrap"
        )
    return _integer_binary(BinaryOp.SHIFT_LEFT, lhs, rhs, overflow=overflow)


def shift_right(lhs: object, rhs: object) -> TracedTensor:
    return _integer_binary(BinaryOp.SHIFT_RIGHT, lhs, rhs)


def fma(
    lhs: object,
    rhs: object,
    acc: object,
    *,
    rounding_mode: str = "nearest_even",
    ftz: bool = False,
) -> TracedTensor:
    """Compute a fused multiply-add with explicit arithmetic modifiers."""
    tensors = tuple(_ensure_traced(value, "fma") for value in (lhs, rhs, acc))
    _check_same_graph(tensors[0], tensors[1], "fma")
    _check_same_graph(tensors[0], tensors[2], "fma")
    _check_same_tensor_type(tensors[0].tensor_info, tensors[1].tensor_info, "fma")
    _check_same_tensor_type(tensors[0].tensor_info, tensors[2].tensor_info, "fma")
    if not is_float_dtype(tensors[0].tensor_info.dtype):
        raise TypeError("tir.fma expects floating-point tensor operands")
    rounding_modes = {str(mode) for mode in RoundingMode}
    if rounding_mode not in rounding_modes:
        raise ValueError(f"unsupported fma rounding mode: {rounding_mode}")
    if ftz and tensors[0].tensor_info.dtype != DataType.F32:
        raise ValueError("tir.fma ftz is only supported for f32 tensors")
    return tensors[0]._graph.add_node(
        NodeKind.TERNARY,
        TernaryOp.FMA,
        tuple(tensor._id for tensor in tensors),
        tensors[0].tensor_info,
        kwargs={"rounding_mode": rounding_mode, "ftz": bool(ftz)},
    )


def where(selector: object, lhs: object, rhs: object) -> TracedTensor:
    selector_tensor = _ensure_traced(selector, "where")
    lhs_tensor = _ensure_traced(lhs, "where")
    rhs_tensor = _ensure_traced(rhs, "where")
    _check_same_graph(selector_tensor, lhs_tensor, "where")
    _check_same_graph(lhs_tensor, rhs_tensor, "where")
    if selector_tensor.tensor_info.dtype != DataType.BOOL:
        raise TypeError("where selector must be an i1 tensor")
    _check_same_tensor_shape(
        selector_tensor.tensor_info, lhs_tensor.tensor_info, "where"
    )
    _check_same_tensor_type(lhs_tensor.tensor_info, rhs_tensor.tensor_info, "where")
    return lhs_tensor._graph.add_node(
        NodeKind.SELECT,
        "binary_select",
        (selector_tensor._id, lhs_tensor._id, rhs_tensor._id),
        lhs_tensor.tensor_info,
    )


def matmul(
    lhs: object,
    rhs: object,
    *,
    dtype: object | None = None,
    left_triangle: str | None = None,
    right_triangle: str | None = None,
    input_precision: str | None = None,
) -> TracedTensor:
    """Multiply tensors, optionally declaring triangular operands.

    Both triangle parameters accept ``"upper"`` or ``"lower"``. The default
    ``None`` omits the corresponding IR attribute. Inputs
    must already contain zeros outside their declared triangles, including
    within diagonal tiles. This enables skipping entirely zero K tiles.
    """
    lhs_tensor = _ensure_traced(lhs, "matmul")
    rhs_tensor = _ensure_traced(rhs, "matmul")
    return _trace_matmul(
        lhs_tensor, rhs_tensor, dtype, left_triangle, right_triangle, input_precision
    )
