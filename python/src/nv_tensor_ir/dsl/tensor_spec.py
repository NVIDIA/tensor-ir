# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from __future__ import annotations

from dataclasses import KW_ONLY, dataclass, field

from .dtypes import DataType, normalize_dtype


@dataclass(frozen=True)
class TensorSpec:
    """Framework-independent tensor metadata for tracing and compilation.

    ``TensorSpec`` lets users compile from metadata without allocating a
    framework tensor. ``shape`` and ``stride`` are element counts, not bytes.
    If ``stride`` is omitted, a contiguous row-major stride is inferred.
    ``stride_divisibility`` specifies optional per-dimension stride divisors
    in elements; ``alignment`` specifies pointer alignment in bytes. Both are
    forwarded to the concrete trace metadata without backend-specific inference.

    Example:
        ``tir.TensorSpec((8, 8), dtype=tir.DataType.F32)``
    """

    shape: tuple[int, ...]
    _: KW_ONLY
    dtype: DataType
    stride: tuple[int, ...] | None = None
    stride_divisibility: tuple[int | None, ...] | None = None
    alignment: int | None = None
    extra_attributes: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        parsed_shape = _int_tuple(self.shape, "shape")
        if any(dim <= 0 for dim in parsed_shape):
            raise TypeError("TensorSpec shape dimensions must be positive")
        parsed_stride = (
            _contiguous_stride(parsed_shape)
            if self.stride is None
            else _int_tuple(self.stride, "stride")
        )
        if len(parsed_shape) != len(parsed_stride):
            raise TypeError("TensorSpec shape and stride must have the same rank")
        object.__setattr__(self, "shape", parsed_shape)
        object.__setattr__(self, "dtype", normalize_dtype(self.dtype))
        object.__setattr__(self, "stride", parsed_stride)


def tensor_spec_from_value(value: object) -> TensorSpec:
    """Extract tensor metadata from ``TensorSpec`` or a DLPack tensor.

    DLPack inputs must expose both ``__dlpack__`` and ``__dlpack_device__``.
    Only metadata is consumed here; runtime launch requires CUDA-accessible
    tensors or python scalars.
    """
    spec, _ = _tensor_spec_and_pointer_from_value(value)
    return spec


def _tensor_spec_and_pointer_from_value(
    value: object,
) -> tuple[TensorSpec, int | None]:
    """Extract metadata and the observed pointer from a single DLPack export."""
    if isinstance(value, TensorSpec):
        return value, None

    extra_attributes = {}

    if not (hasattr(value, "__dlpack__") and hasattr(value, "__dlpack_device__")):
        raise TypeError(
            "TensorIR DSL tensor arguments must be DLPack-compatible tensors "
            "or TensorSpec"
        )
    # Avoid importing the native extension when the pure-Python DSL is imported.
    from nv_tensor_ir._mlir._mlir_libs import _tensor_ir

    shape, stride, dtype, pointer = _tensor_ir._tensor_metadata_from_dlpack(value)
    spec = TensorSpec(
        shape, dtype=DataType(dtype), stride=stride, extra_attributes=extra_attributes
    )
    return spec, pointer


def _int_tuple(values: object, field: str) -> tuple[int, ...]:
    if isinstance(values, str):
        raise TypeError(f"TensorSpec {field} must be an int sequence, not str")
    if not isinstance(values, (list, tuple)):
        try:
            values = tuple(values)
        except TypeError as exc:
            raise TypeError(f"TensorSpec {field} must be iterable") from exc
    return tuple(int(dim) for dim in values)


def _contiguous_stride(shape: tuple[int, ...]) -> tuple[int, ...]:
    stride: list[int] = []
    running = 1
    for dim in reversed(shape):
        stride.append(running)
        running *= dim
    return tuple(reversed(stride))
