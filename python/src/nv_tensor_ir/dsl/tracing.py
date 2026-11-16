# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from enum import Enum, auto
from typing import TypeAlias
import sys

from .dtypes import DataType, is_float_dtype, is_integer_dtype, normalize_dtype
from .tensor_spec import _contiguous_stride


class NodeKind(Enum):
    INPUT = auto()
    OUTPUT_REF = auto()
    CONSTANT = auto()
    SPLAT = auto()
    UNARY = auto()
    BINARY = auto()
    TERNARY = auto()
    CONVERT = auto()
    CMP = auto()
    MOVEMENT = auto()
    CONCATENATE = auto()
    SCAN_SLICE = auto()
    RESULT = auto()
    IOTA = auto()
    REDUCE = auto()
    SELECT = auto()
    MATMUL = auto()
    CUSTOM = auto()


class TraceOpEnum(Enum):
    """Common base for public and internal traced operation enums."""


class UnaryOp(TraceOpEnum):
    ABS = "abs"
    CEIL = "ceil"
    COS = "cos"
    COSH = "cosh"
    ELU_FWD = "elu_fwd"
    EXP = "exp"
    EXP2 = "exp2"
    EXPM1 = "expm1"
    FLOOR = "floor"
    GELU_APPROX_TANH_FWD = "gelu_approx_tanh_fwd"
    LOG = "log"
    LOG2 = "log2"
    LOG1P = "log1p"
    LOGICAL_NOT = "not"
    NEG = "neg"
    NEG_I = "negi"
    RECIPROCAL = "reciprocal"
    RELU_FWD = "relu_fwd"
    RSQRT = "rsqrt"
    SIGMOID_FWD = "sigmoid_fwd"
    SIN = "sin"
    SINH = "sinh"
    SOFTPLUS_FWD = "softplus_fwd"
    SQRT = "sqrt"
    SWISH_FWD = "swish_fwd"
    TAN = "tan"
    TANH_FWD = "tanh_fwd"


class BinaryOp(TraceOpEnum):
    ADD = "add"
    ADD_SQUARE = "add_square"
    ATAN2 = "atan2"
    XOR = "xor"
    DIV = "div"
    AND = "and"
    OR = "or"
    MAX = "max"
    MIN = "min"
    MOD = "mod"
    MUL = "mul"
    MUL_HIGH = "mul_high"
    POW = "pow"
    REM = "rem"
    SHIFT_LEFT = "shift_left"
    SHIFT_RIGHT = "shift_right"
    SUB = "sub"


class TernaryOp(TraceOpEnum):
    FMA = "fma"


class MovementOp(TraceOpEnum):
    BROADCAST = "broadcast"
    RESHAPE = "reshape"
    SHAPE_CAST = "shape_cast"
    SLICE = "slice"
    TRANSPOSE = "transpose"


TraceOp = TraceOpEnum | str


def trace_op_name(op: TraceOp) -> str:
    if isinstance(op, TraceOpEnum):
        return op.value
    return op


@dataclass(frozen=True)
class TensorInfo:
    """Tensor trace metadata, also used for backend-specific IR overrides.

    Tracing records concrete integer dimensions and strides. A backend override
    may replace individual entries with ``None`` to request dynamic MLIR values.
    """

    name: str
    dtype: DataType
    shape: tuple[int | None, ...]
    stride: tuple[int | None, ...]
    stride_divisibility: tuple[int | None, ...] | None = None
    alignment: int | None = None
    # Backend-provided MLIR tensor type attributes in textual form.
    extra_attributes: dict[str, str] = field(default_factory=dict)
    # Observed DLPack data + byte_offset, for backend alignment inference only.
    # None means metadata-only TensorSpec.
    # This does not retain the tensor and must never be dereferenced.
    _traced_tensor_ptr: int | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "dtype", normalize_dtype(self.dtype))


@dataclass(frozen=True)
class ScalarInfo:
    """Describes a by-value (runtime, non-constant) scalar kernel argument."""

    name: str
    dtype: DataType

    def __post_init__(self) -> None:
        object.__setattr__(self, "dtype", normalize_dtype(self.dtype))


@dataclass(frozen=True)
class Location:
    filename: str
    lineno: int


@dataclass
class TraceNode:
    kind: NodeKind
    op: TraceOp
    value_info: TensorInfo | ScalarInfo
    args: tuple[int, ...] = ()
    kwargs: dict[str, object] = field(default_factory=dict)
    loc: Location | None = None

    @property
    def op_name(self) -> str:
        return trace_op_name(self.op)


class TraceGraph:
    def __init__(self, src_file=None, begin_loc=None, end_loc=None):
        self.nodes: list[TraceNode] = []
        self.input_ids: list[int] = []
        self.output_ref_ids: list[int] = []
        self.result_ids: list[int] = []
        self.src_file: str | None = src_file
        self.begin_loc: Location | None = begin_loc
        self.end_loc: Location | None = end_loc

    def add_input(self, value_info: TensorInfo) -> TracedTensor:
        node_id = len(self.nodes)
        self.nodes.append(TraceNode(NodeKind.INPUT, "input", value_info))
        self.input_ids.append(node_id)
        return TracedTensor(self, node_id)

    def add_scalar_input(self, dtype: DataType, name: str) -> TracedScalar:
        """Adds a by-value (runtime, non-constant) scalar kernel argument."""
        node_id = len(self.nodes)
        self.nodes.append(TraceNode(NodeKind.INPUT, "input", ScalarInfo(name, dtype)))
        self.input_ids.append(node_id)
        return TracedScalar(self, node_id)

    def add_output_ref(self, value_info: TensorInfo) -> TracedTensor:
        node_id = len(self.nodes)
        self.nodes.append(TraceNode(NodeKind.OUTPUT_REF, "output_ref", value_info))
        self.output_ref_ids.append(node_id)
        return TracedTensor(self, node_id)

    def _get_location(self):
        if self.src_file is None:
            return None
        depth = 1
        frame = sys._getframe(depth)
        found = False
        while frame is not None:
            curr_filename = frame.f_code.co_filename
            if curr_filename == self.src_file:
                found = True
                break
            frame = frame.f_back
        return Location(frame.f_code.co_filename, frame.f_lineno) if found else None

    def add_node(
        self,
        kind: NodeKind,
        op: TraceOp,
        args: tuple[int, ...],
        value_info: TensorInfo,
        kwargs: dict[str, object] | None = None,
    ) -> TracedTensor:
        node_id = len(self.nodes)
        op_name = trace_op_name(op)
        value_info = replace(value_info, name=f"{op_name}_{node_id}")
        loc = self._get_location()
        self.nodes.append(
            TraceNode(
                kind,
                op,
                value_info=value_info,
                args=args,
                kwargs=kwargs or {},
                loc=loc,
            )
        )
        return TracedTensor(self, node_id)

    def add_multi_result_node(
        self,
        kind: NodeKind,
        op: TraceOp,
        args: tuple[int, ...],
        tensor_infos: tuple[TensorInfo, ...],
        kwargs: dict[str, object] | None = None,
    ) -> tuple[TracedTensor, ...]:
        """Append one traced operation with multiple SSA results.

        Placeholder nodes keep the existing one-node/one-id tracing model
        intact.  Module construction fills them from the leading operation.
        """
        if not tensor_infos:
            raise ValueError("multi-result operation requires at least one result")
        first_id = len(self.nodes)
        result_ids = tuple(range(first_id, first_id + len(tensor_infos)))
        node_kwargs = dict(kwargs or {})
        node_kwargs["result_node_ids"] = result_ids
        node_kwargs["result_tensor_infos"] = tensor_infos
        self.add_node(kind, op, args, tensor_infos[0], kwargs=node_kwargs)
        for value_info in tensor_infos[1:]:
            node_id = len(self.nodes)
            self.nodes.append(
                TraceNode(
                    NodeKind.RESULT,
                    "result",
                    value_info=replace(
                        value_info, name=f"{trace_op_name(op)}_{node_id}"
                    ),
                    args=(first_id,),
                )
            )
        return tuple(TracedTensor(self, node_id) for node_id in result_ids)

    def set_results(self, results: list[object]) -> None:
        if len(results) != len(self.output_ref_ids):
            raise TypeError(
                "Kernel must return exactly one traced tensor for each output tensor"
            )
        for result, output_ref_id in zip(results, self.output_ref_ids):
            if not isinstance(result, TracedTensor):
                raise TypeError("Kernel must return traced tensor values")
            if result._graph is not self:
                raise TypeError("Kernel returned a traced tensor from another graph")
            if result._id in self.output_ref_ids:
                raise TypeError("Kernel must return computed tensors, not output refs")
            _check_same_tensor_type(
                result.tensor_info,
                self.nodes[output_ref_id].value_info,
                "kernel result",
            )
        self.result_ids = [result._id for result in results]

    def __repr__(self) -> str:
        lines = ["TraceGraph:"]
        for node_id, node in enumerate(self.nodes):
            tag = ""
            if node_id in self.input_ids:
                tag = " [INPUT]"
            elif node_id in self.output_ref_ids:
                tag = " [OUTPUT_REF]"
            elif node_id in self.result_ids:
                tag = " [RESULT]"
            lines.append(f"  %{node_id} = {node.op_name}{node.args}{tag}")
        return "\n".join(lines)


_CURRENT_TRACE_GRAPH: ContextVar[TraceGraph | None] = ContextVar(
    "tensor_ir_current_trace_graph", default=None
)


@contextmanager
def _trace_graph_context(graph: TraceGraph) -> Iterator[None]:
    """Expose the active graph to operand-free DSL ops during kernel tracing."""
    token = _CURRENT_TRACE_GRAPH.set(graph)
    try:
        yield
    finally:
        _CURRENT_TRACE_GRAPH.reset(token)


def _current_trace_graph(op_name: str) -> TraceGraph:
    graph = _CURRENT_TRACE_GRAPH.get()
    if graph is None:
        raise RuntimeError(f"tir.{op_name} must be called from a @tir.kernel function")
    return graph


class TracedTensor:
    def __init__(self, graph: TraceGraph, node_id: int):
        self._graph = graph
        self._id = node_id

    @property
    def tensor_info(self) -> TensorInfo:
        return self._graph.nodes[self._id].value_info

    def __add__(self, other: BinaryOpOperand) -> TracedTensor:
        return _binary(self, other, BinaryOp.ADD)

    def __radd__(self, other: BinaryOpOperand) -> TracedTensor:
        return _binary(other, self, BinaryOp.ADD)

    def __sub__(self, other: BinaryOpOperand) -> TracedTensor:
        return _binary(self, other, BinaryOp.SUB)

    def __rsub__(self, other: BinaryOpOperand) -> TracedTensor:
        return _binary(other, self, BinaryOp.SUB)

    def __mul__(self, other: BinaryOpOperand) -> TracedTensor:
        return _binary(self, other, BinaryOp.MUL)

    def __rmul__(self, other: BinaryOpOperand) -> TracedTensor:
        return _binary(other, self, BinaryOp.MUL)

    def __truediv__(self, other: BinaryOpOperand) -> TracedTensor:
        return _binary(self, other, BinaryOp.DIV)

    def __rtruediv__(self, other: BinaryOpOperand) -> TracedTensor:
        return _binary(other, self, BinaryOp.DIV)

    def __mod__(self, other: BinaryOpOperand) -> TracedTensor:
        return _binary(self, other, BinaryOp.MOD)

    def __rmod__(self, other: BinaryOpOperand) -> TracedTensor:
        return _binary(other, self, BinaryOp.MOD)

    def __and__(self, other: BinaryOpIntOperand) -> TracedTensor:
        return _binary(self, other, BinaryOp.AND)

    def __or__(self, other: BinaryOpIntOperand) -> TracedTensor:
        return _binary(self, other, BinaryOp.OR)

    def __xor__(self, other: BinaryOpIntOperand) -> TracedTensor:
        return _binary(self, other, BinaryOp.XOR)

    def __lshift__(self, other: BinaryOpIntOperand) -> TracedTensor:
        return _binary(self, other, BinaryOp.SHIFT_LEFT)

    def __rshift__(self, other: BinaryOpIntOperand) -> TracedTensor:
        return _binary(self, other, BinaryOp.SHIFT_RIGHT)

    def __pow__(
        self, other: BinaryOpFloatOperand, modulo: object | None = None
    ) -> TracedTensor:
        if modulo is not None:
            raise TypeError("TensorIR DSL pow does not support a modulo argument")
        return _binary(self, other, BinaryOp.POW)

    def __rpow__(
        self, other: BinaryOpFloatOperand, modulo: object | None = None
    ) -> TracedTensor:
        if modulo is not None:
            raise TypeError("TensorIR DSL pow does not support a modulo argument")
        return _binary(other, self, BinaryOp.POW)

    def __neg__(self) -> TracedTensor:
        is_integer = is_integer_dtype(self.tensor_info.dtype)
        return self._graph.add_node(
            NodeKind.UNARY,
            UnaryOp.NEG_I if is_integer else UnaryOp.NEG,
            (self._id,),
            self.tensor_info,
            kwargs={"overflow": "none"} if is_integer else {},
        )

    def __gt__(self, other: TracedTensor) -> TracedTensor:
        return _ordered_cmp(self, other, "ogt", "gt")

    def __ge__(self, other: TracedTensor) -> TracedTensor:
        return _ordered_cmp(self, other, "oge", "ge")

    def __lt__(self, other: TracedTensor) -> TracedTensor:
        return _ordered_cmp(self, other, "olt", "lt")

    def __le__(self, other: TracedTensor) -> TracedTensor:
        return _ordered_cmp(self, other, "ole", "le")

    def __eq__(self, other: object) -> bool:
        raise TypeError(
            "TensorIR DSL does not support == on tensors; use tir.cmp(...) "
            "with predicate='oeq' for floating-point tensors or predicate='eq' "
            "for integer tensors"
        )

    def __ne__(self, other: object) -> bool:
        raise TypeError(
            "TensorIR DSL does not support != on tensors; use tir.cmp(...) "
            "with predicate='one' for floating-point tensors or predicate='neq' "
            "for integer tensors"
        )

    __hash__ = object.__hash__

    def __matmul__(self, other: TracedTensor) -> TracedTensor:
        if not isinstance(other, TracedTensor):
            return NotImplemented
        return _matmul(self, other)

    def __bool__(self) -> bool:
        raise TypeError(
            "TensorIR DSL does not support tensor-valued Python control flow; "
            "use tir.where(...) for elementwise selection"
        )

    def __repr__(self) -> str:
        return f"TracedTensor(%{self._id})"


class TracedScalar:
    """A traced by-value (runtime) scalar kernel argument.

    Distinct from TracedTensor: it has a dtype but no shape/stride, and only
    participates in binary tensor ops as the non-tensor operand (e.g. a
    pointwise scale), not in tensor-only ops (matmul, reduce, movement).
    """

    def __init__(self, graph: TraceGraph, node_id: int):
        self._graph = graph
        self._id = node_id

    @property
    def scalar_info(self) -> ScalarInfo:
        return self._graph.nodes[self._id].value_info

    @property
    def dtype(self) -> DataType:
        return self.scalar_info.dtype

    def __bool__(self) -> bool:
        raise TypeError(
            "TensorIR DSL does not support scalar-valued Python control flow"
        )

    def __repr__(self) -> str:
        return f"TracedScalar(%{self._id})"


BinaryOpOperand: TypeAlias = TracedTensor | TracedScalar | float | int
BinaryOpFloatOperand: TypeAlias = TracedTensor | TracedScalar | float
BinaryOpIntOperand: TypeAlias = TracedTensor | TracedScalar | int


def _splat_to(rhs: TracedScalar, shape: tuple, stride: tuple) -> TracedTensor:
    """Broadcast a runtime scalar into a tensor of the given shape, at the
    scalar's own dtype.

    TensorIR's pointwise ops require ranked-tensor operands (see
    TensorIR_PointWiseOpBinary in TensorOps.td); a by-value scalar can only
    reach them through nv_tensor_ir.splat, which takes a scalar SSA operand
    and produces a tensor.
    """
    return rhs._graph.add_node(
        NodeKind.SPLAT,
        "splat",
        (rhs._id,),
        TensorInfo(name="splat", dtype=rhs.dtype, shape=shape, stride=stride),
    )


def _astype(x: TracedTensor, dtype: DataType) -> TracedTensor:
    """Convert ``x`` to ``dtype``; a no-op if it is already that dtype."""
    if x.tensor_info.dtype == dtype:
        return x
    return x._graph.add_node(
        NodeKind.CONVERT, "convert", (x._id,), replace(x.tensor_info, dtype=dtype)
    )


def _promote_and_broadcast_to(
    scalar: TracedScalar, tensor: TracedTensor
) -> TracedTensor:
    """Broadcast a runtime scalar into a tensor matching ``tensor``'s shape,
    converting the scalar's own dtype to ``tensor``'s when they differ."""
    _check_same_graph(tensor, scalar, "splat")
    info = tensor.tensor_info
    return _astype(_splat_to(scalar, info.shape, info.stride), info.dtype)


def _splat_scalar_like(value: float, like_tensor: TracedTensor) -> TracedTensor:
    """Splat the Python scalar ``value`` to the shape and dtype of ``like_tensor``."""
    # `ops` imports this module at load time, so import it lazily to avoid a cycle.
    from .ops import full_like

    if not isinstance(like_tensor, TracedTensor):
        return NotImplemented

    return full_like(like_tensor, value=value)


def _binary(lhs: BinaryOpOperand, rhs: BinaryOpOperand, op: BinaryOp) -> TracedTensor:
    if isinstance(lhs, (float, int)) and not isinstance(lhs, bool):
        lhs = _splat_scalar_like(value=lhs, like_tensor=rhs)
    if isinstance(rhs, (float, int)) and not isinstance(rhs, bool):
        rhs = _splat_scalar_like(value=rhs, like_tensor=lhs)
    if isinstance(lhs, TracedScalar):
        lhs = _promote_and_broadcast_to(scalar=lhs, tensor=rhs)
    if isinstance(rhs, TracedScalar):
        rhs = _promote_and_broadcast_to(scalar=rhs, tensor=lhs)
    if not (isinstance(rhs, TracedTensor) and isinstance(lhs, TracedTensor)):
        return NotImplemented
    op_name = op.value
    _check_same_graph(lhs, rhs, op_name)
    _check_binary_tensor_types(lhs.tensor_info, rhs.tensor_info, op)
    return lhs._graph.add_node(
        NodeKind.BINARY,
        op,
        (lhs._id, rhs._id),
        lhs.tensor_info,
        kwargs={"overflow": "none"} if op == BinaryOp.SHIFT_LEFT else {},
    )


def _cmp(lhs: TracedTensor, rhs: TracedTensor, comparator: str) -> TracedTensor:
    if not isinstance(rhs, TracedTensor):
        return NotImplemented
    _check_same_graph(lhs, rhs, "cmp")
    _check_same_tensor_type(lhs.tensor_info, rhs.tensor_info, "cmp")
    _check_comparator_supported(lhs.tensor_info.dtype, comparator)
    result_info = replace(lhs.tensor_info, dtype=DataType.BOOL)
    return lhs._graph.add_node(
        NodeKind.CMP,
        "cmp",
        (lhs._id, rhs._id),
        result_info,
        kwargs={"comparator": comparator},
    )


def _ordered_cmp(
    lhs: TracedTensor, rhs: TracedTensor, float_predicate: str, int_predicate: str
) -> TracedTensor:
    if not isinstance(rhs, TracedTensor):
        return NotImplemented
    predicate = (
        float_predicate if is_float_dtype(lhs.tensor_info.dtype) else int_predicate
    )
    return _cmp(lhs, rhs, predicate)


def _matmul_result_info(
    lhs: TracedTensor, rhs: TracedTensor, result_dtype: object | None = None
) -> TensorInfo:
    _check_same_graph(lhs, rhs, "matmul")
    lhs_info = lhs.tensor_info
    rhs_info = rhs.tensor_info
    if (
        lhs_info.dtype != rhs_info.dtype
    ):
        raise TypeError("matmul operands must have the same dtype")
    if len(lhs_info.shape) < 2 or len(rhs_info.shape) < 2:
        raise TypeError("matmul operands must be at least rank-2 tensors")
    if lhs_info.shape[:-2] != rhs_info.shape[:-2]:
        raise TypeError("matmul operands must have matching batch dimensions")
    if lhs_info.shape[-1] != rhs_info.shape[-2]:
        raise TypeError("matmul K dimension mismatch")
    shape = (*lhs_info.shape[:-1], rhs_info.shape[-1])
    return TensorInfo(
        name="matmul",
        dtype=(
            lhs_info.dtype if result_dtype is None else normalize_dtype(result_dtype)
        ),
        shape=shape,
        stride=_contiguous_stride(shape),
    )


def _matmul(
    lhs: TracedTensor,
    rhs: TracedTensor,
    result_dtype: object | None = None,
    left_triangle: str | None = None,
    right_triangle: str | None = None,
    input_precision: str | None = None,
) -> TracedTensor:
    if left_triangle is not None and left_triangle not in ("upper", "lower"):
        raise ValueError("left_triangle must be 'upper', 'lower', or None")
    if right_triangle is not None and right_triangle not in ("upper", "lower"):
        raise ValueError("right_triangle must be 'upper', 'lower', or None")
    if input_precision is not None and input_precision not in ("ieee", "tf32"):
        raise ValueError("input_precision must be 'ieee', 'tf32', or None")
    return lhs._graph.add_node(
        NodeKind.MATMUL,
        "matmul",
        (lhs._id, rhs._id),
        _matmul_result_info(lhs, rhs, result_dtype),
        kwargs={
            "left_triangle": left_triangle,
            "right_triangle": right_triangle,
            "input_precision": input_precision,
        },
    )


_INTEGER_CMP_PREDICATES = {"eq", "neq", "gt", "ge", "lt", "le"}
_FLOAT_CMP_PREDICATES = {
    "ueq",
    "une",
    "ugt",
    "uge",
    "ult",
    "ule",
    "oeq",
    "one",
    "ogt",
    "oge",
    "olt",
    "ole",
}


def _check_comparator_supported(dtype: DataType, comparator: str) -> None:
    if is_float_dtype(dtype):
        if comparator not in _FLOAT_CMP_PREDICATES:
            raise TypeError(
                f"cmp predicate '{comparator}' is not valid for floating-point tensors"
            )
        return
    if is_integer_dtype(dtype):
        if comparator not in _INTEGER_CMP_PREDICATES:
            raise TypeError(
                f"cmp predicate '{comparator}' is not valid for integer tensors"
            )
        return
    raise TypeError(f"cmp does not support tensor dtype {dtype}")


def _check_same_graph(
    lhs: TracedTensor, rhs: TracedTensor | TracedScalar, op_name: str
) -> None:
    if lhs._graph is not rhs._graph:
        raise TypeError(f"{op_name} operands must belong to the same trace graph")


def _check_same_tensor_type(lhs: TensorInfo, rhs: TensorInfo, op_name: str) -> None:
    if lhs.dtype != rhs.dtype:
        raise TypeError(
            f"{op_name} operands must have the same dtype: {lhs.dtype} vs {rhs.dtype}"
        )
    _check_same_tensor_shape(lhs, rhs, op_name)


def _check_binary_tensor_types(
    lhs: TensorInfo, rhs: TensorInfo, op: TraceOpEnum
) -> None:
    if op == BinaryOp.ATAN2 and not is_float_dtype(lhs.dtype):
        raise TypeError("tir.atan2 expects floating-point tensor operands")
    if (
        op == BinaryOp.POW
        and is_float_dtype(lhs.dtype)
        and rhs.dtype in (DataType.SI32, DataType.UI32)
    ):
        _check_same_tensor_shape(lhs, rhs, op.value)
        return
    bitwise_ops = {
        BinaryOp.AND,
        BinaryOp.OR,
        BinaryOp.XOR,
        BinaryOp.SHIFT_LEFT,
        BinaryOp.SHIFT_RIGHT,
    }
    if op in bitwise_ops and not is_integer_dtype(lhs.dtype):
        raise TypeError(f"tir.{op.value} expects integer tensor operands")
    _check_same_tensor_type(lhs, rhs, op.value)


def _check_same_tensor_shape(lhs: TensorInfo, rhs: TensorInfo, op_name: str) -> None:
    if lhs.shape != rhs.shape:
        raise TypeError(
            f"{op_name} operands must have the same dtype and shape: "
            f"{lhs.dtype}{lhs.shape} vs {rhs.dtype}{rhs.shape}"
        )
