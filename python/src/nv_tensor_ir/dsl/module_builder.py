# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from __future__ import annotations
import os
from collections import defaultdict
from collections.abc import Callable, Mapping

from nv_tensor_ir._mlir import ir
from nv_tensor_ir._mlir.dialects import arith, nv_tensor_ir

from .dtypes import (
    DataType,
    FLOAT_DTYPES,
    SIGNED_INTEGER_DTYPES,
    UNSIGNED_INTEGER_DTYPES,
    normalize_dtype,
)
from .tracing import (
    BinaryOp,
    MovementOp,
    NodeKind,
    ScalarInfo,
    TensorInfo,
    TernaryOp,
    TraceGraph,
    TraceOpEnum,
    UnaryOp,
)

OperationBuilder = Callable[..., object]
TensorInfoOverrides = Mapping[int, TensorInfo]
DynamicSizes = Callable[[object], list]

_ELEMENTWISE_NODE_KINDS = {
    NodeKind.UNARY,
    NodeKind.BINARY,
    NodeKind.TERNARY,
    NodeKind.CMP,
    NodeKind.SELECT,
    NodeKind.CONVERT,
    NodeKind.IOTA,
}


class _ExtentSources:
    """The `dynamic_sizes` operands of splat, broadcast, reshape and iota.

    Trace operations that require equal extents relate pairs of (node,
    dimension): elementwise operands and results, `like` targets, transposed,
    unbroadcast, unreduced and matrix-multiplied dimensions, and graph results
    with their output references. A dynamic extent is a `dim` of the earliest
    built related value, or its static extent. Each set of related dimensions
    materializes its extent once.
    """

    def __init__(
        self,
        graph: TraceGraph,
        values: dict[int, object],
        overrides: TensorInfoOverrides,
    ):
        self._graph = graph
        self._values = values
        self._overrides = overrides
        self._parent: dict[tuple[int, int], tuple[int, int]] = {}
        self._extents: dict[tuple[int, int], object] = {}
        nodes = graph.nodes
        for node_id, node in enumerate(nodes):
            info = node.value_info
            if not isinstance(info, TensorInfo):
                continue
            rank = len(info.shape)
            tensor_args = [
                arg
                for arg in node.args
                if isinstance(nodes[arg].value_info, TensorInfo)
            ]
            if "like" in node.kwargs:
                self._relate_all(node_id, node.kwargs["like"], rank)
            if node.kind in _ELEMENTWISE_NODE_KINDS or node.kind == NodeKind.REDUCE:
                reduced = node.kwargs.get("dimensions", ())
                for arg in tensor_args:
                    if len(nodes[arg].value_info.shape) != rank:
                        continue
                    for dim in range(rank):
                        if dim not in reduced:
                            self._relate(node_id, dim, arg, dim)
            elif node.kind == NodeKind.MOVEMENT and node.op == MovementOp.TRANSPOSE:
                for dim, source in enumerate(node.kwargs["permutation"]):
                    self._relate(node_id, dim, node.args[0], source)
            elif node.kind == NodeKind.MOVEMENT and node.op == MovementOp.BROADCAST:
                input_shape = nodes[node.args[0]].value_info.shape
                for dim in range(rank):
                    if input_shape[dim] == info.shape[dim]:
                        self._relate(node_id, dim, node.args[0], dim)
            elif node.kind == NodeKind.MATMUL:
                lhs, rhs = node.args[:2]
                for arg in (lhs, rhs):
                    arg_shape = nodes[arg].value_info.shape
                    for dim in range(rank - 2):
                        if arg_shape[dim] == info.shape[dim]:
                            self._relate(node_id, dim, arg, dim)
                self._relate(node_id, rank - 2, lhs, rank - 2)
                self._relate(node_id, rank - 1, rhs, rank - 1)
        for result_id, output_id in zip(
            graph.result_ids, graph.output_ref_ids, strict=False
        ):
            info = nodes[result_id].value_info
            if isinstance(info, TensorInfo):
                self._relate_all(result_id, output_id, len(info.shape))
        # Members of each set of related dimensions, earliest built first.
        self._members: defaultdict[tuple[int, int], list[tuple[int, int]]] = (
            defaultdict(list)
        )
        for key in sorted(self._parent):
            self._members[self._find(key)].append(key)

    def _find(self, key: tuple[int, int]) -> tuple[int, int]:
        root = self._parent.setdefault(key, key)
        while self._parent[root] != root:
            root = self._parent[root]
        while key != root:
            self._parent[key], key = root, self._parent[key]
        return root

    def _relate(self, lhs: int, lhs_dim: int, rhs: int, rhs_dim: int) -> None:
        self._parent[self._find((lhs, lhs_dim))] = self._find((rhs, rhs_dim))

    def _relate_all(self, lhs: int, rhs: int, rank: int) -> None:
        if len(self._graph.nodes[rhs].value_info.shape) != rank:
            return
        for dim in range(rank):
            self._relate(lhs, dim, rhs, dim)

    def _extent(self, node_id: int, dim: int, loc):
        # Related dimensions have equal extents, and nodes are built in order,
        # so the value materialized for the first query serves later ones.
        root = self._find((node_id, dim))
        if root in self._extents:
            return self._extents[root]
        for source, source_dim in self._members[root]:
            if source == node_id or source not in self._values:
                continue
            info = self._overrides.get(source, self._graph.nodes[source].value_info)
            extent = info.shape[source_dim]
            if extent is not None:
                value = arith.ConstantOp(ir.IndexType.get(), extent, loc=loc).result
            else:
                value = nv_tensor_ir.dim(self._values[source], source_dim, loc=loc)
            self._extents[root] = value
            return value
        node = self._graph.nodes[node_id]
        raise TypeError(
            f"cannot determine dynamic dimension {dim} of {node.op_name}: no "
            "related tensor dimension; pass a `like` tensor"
        )

    def sizes(self, node_id: int, loc) -> DynamicSizes:
        """The builder of the dynamic sizes of node `node_id`, given its result
        type."""

        def get(type_) -> list:
            tensor_type = ir.RankedTensorType(type_)
            return [
                self._extent(node_id, dim, loc)
                for dim in range(tensor_type.rank)
                if tensor_type.is_dynamic_dim(dim)
            ]

        return get


def _elementwise_op(op: BinaryOp | UnaryOp | TernaryOp):
    # Tracing enum names follow the generated OpView class names.
    _OPVIEW_NAME_OVERRIDES = {
        UnaryOp.EXPM1: "ExpM1Op",
    }

    name = _OPVIEW_NAME_OVERRIDES.get(op) or op.name.title().replace("_", "") + "Op"
    return getattr(nv_tensor_ir, name)


_UNARY_WITH_BETA_OPS: dict[TraceOpEnum, OperationBuilder] = {
    op: _elementwise_op(op)
    for op in (UnaryOp.ELU_FWD, UnaryOp.SOFTPLUS_FWD, UnaryOp.SWISH_FWD)
}
_UNARY_OPS: dict[TraceOpEnum, OperationBuilder] = {
    op: _elementwise_op(op) for op in UnaryOp if op not in _UNARY_WITH_BETA_OPS
}
_BINARY_OPS: dict[TraceOpEnum, OperationBuilder] = {
    op: _elementwise_op(op) for op in BinaryOp
}
_TERNARY_OPS: dict[TraceOpEnum, OperationBuilder] = {
    op: _elementwise_op(op) for op in TernaryOp
}
_BINARY_WITH_BETA_OPS: dict[TraceOpEnum, OperationBuilder] = {}
_CUSTOM_OPS: dict[TraceOpEnum, OperationBuilder] = {}


def build_mlir_module(
    graph: TraceGraph,
    graph_name: str,
    tensor_info_overrides: TensorInfoOverrides | None = None,
):
    """Build MLIR, optionally overriding tensor metadata by trace node ID."""
    tensor_info_overrides = tensor_info_overrides or {}
    context = ir.Context()
    # CompiledKernel keeps the MLIR context alive with the generated module.
    # Disable per-context worker threads to avoid accumulating thread pools.
    context.enable_multithreading(False)
    nv_tensor_ir.register_dialect(context, load=True)
    with context, ir.Location.unknown(context):
        module = ir.Module.create()
        values: dict[int, object] = {}
        output_infos = _output_infos(graph, tensor_info_overrides)

        input_types = []
        input_attrs = []
        for node_id in graph.input_ids:
            info = _value_info(graph, node_id, tensor_info_overrides)
            input_types.append(_arg_type(info))
            input_attrs.append(_arg_attr(info))

        result_types = [_tensor_type(info) for info in output_infos]
        result_attrs = [_tensor_attr(info) for info in output_infos]

        graph_type = ir.FunctionType.get(input_types, result_types)
        with ir.InsertionPoint(module.body):
            graph_op = nv_tensor_ir.GraphOp(
                graph_name,
                ir.TypeAttr.get(graph_type),
                arg_attrs=ir.ArrayAttr.get(input_attrs),
                res_attrs=ir.ArrayAttr.get(result_attrs),
                loc=_build_mlir_loc(graph.begin_loc),
            )

        block = graph_op.regions[0].blocks.append(*input_types)
        for node_id, block_arg in zip(graph.input_ids, block.arguments):
            values[node_id] = block_arg
        extents = _ExtentSources(graph, values, tensor_info_overrides)

        with ir.InsertionPoint(block):
            for node_id, node in enumerate(graph.nodes):
                if node.kind == NodeKind.INPUT:
                    continue
                if node.kind == NodeKind.OUTPUT_REF:
                    # OUTPUT_REF nodes define graph result metadata only; they do
                    # not produce SSA values in the TensorIR graph body.
                    continue
                if node.kind == NodeKind.RESULT:
                    if node_id not in values:
                        raise RuntimeError("missing multi-result value")
                    continue
                result_info = _value_info(graph, node_id, tensor_info_overrides)
                result_type = _node_result_type(node, result_info)
                result = _build_node(
                    node,
                    result_info,
                    result_type,
                    values,
                    extents.sizes(node_id, _build_mlir_loc(node.loc)),
                    tensor_info_overrides,
                )
                values[node_id] = result

            nv_tensor_ir.ResultsOp(
                [values[result_id] for result_id in graph.result_ids],
                loc=_build_mlir_loc(graph.end_loc),
            )

        return module, context


def _build_scan_slice(node, values: dict[int, object], overrides, loc):
    """Build one isolated scan_slice region and bind all of its SSA results."""
    result_infos = [
        overrides.get(node_id, info)
        for node_id, info in zip(
            node.kwargs["result_node_ids"],
            node.kwargs["result_tensor_infos"],
            strict=True,
        )
    ]
    result_types = [_tensor_type(info) for info in result_infos]
    operation = ir.Operation.create(
        "nv_tensor_ir.scan_slice",
        results=result_types,
        operands=[values[arg] for arg in node.args],
        attributes={
            "scan_dimensions": ir.DenseI64ArrayAttr.get(node.kwargs["scan_dimensions"]),
            "output_dimensions": ir.DenseI64ArrayAttr.get(
                node.kwargs["output_dimensions"]
            ),
            "reverse": ir.BoolAttr.get(bool(node.kwargs["reverse"])),
        },
        regions=1,
        loc=loc,
    )
    region_graph = node.kwargs["region"]
    argument_types = [
        _tensor_type(region_graph.nodes[node_id].value_info)
        for node_id in region_graph.input_ids
    ]
    block = operation.regions[0].blocks.append(*argument_types)
    region_values = dict(zip(region_graph.input_ids, block.arguments, strict=True))
    region_extents = _ExtentSources(region_graph, region_values, {})
    with ir.InsertionPoint(block):
        for region_node_id, region_node in enumerate(region_graph.nodes):
            if region_node.kind == NodeKind.INPUT:
                continue
            if region_node.kind == NodeKind.RESULT:
                raise NotImplementedError(
                    "Multi-result operations (RESULT nodes) inside a scan_slice body "
                    "are not supported"
                )
            region_info = region_node.value_info
            region_type = _node_result_type(region_node, region_info)
            region_values[region_node_id] = _build_node(
                region_node,
                region_info,
                region_type,
                region_values,
                region_extents.sizes(region_node_id, _build_mlir_loc(region_node.loc)),
            )
        nv_tensor_ir.YieldOp(
            [region_values[result_id] for result_id in region_graph.result_ids]
        )
    result_node_ids = node.kwargs["result_node_ids"]
    for result_node_id, result in zip(result_node_ids, operation.results, strict=True):
        values[result_node_id] = result
    return operation.results[0]


def _build_mlir_loc(src_loc):
    if src_loc:
        filename = os.path.normpath(src_loc.filename)
        return ir.Location.file(filename, src_loc.lineno, 0)
    return ir.Location.unknown()


def _build_node(
    node,
    result_info: TensorInfo | ScalarInfo,
    result_type,
    values: dict[int, object],
    dynamic_sizes: DynamicSizes,
    tensor_info_overrides: TensorInfoOverrides | None = None,
):
    loc = _build_mlir_loc(node.loc)
    if node.kind == NodeKind.CUSTOM:
        op = _CUSTOM_OPS[node.op](node, result_type, values, loc=loc)
    elif node.kind == NodeKind.CONSTANT:
        value = _scalar_attr(node.kwargs["value"], result_info.dtype)
        if node.kwargs.get("is_tensor", False):
            value = ir.DenseElementsAttr.get_splat(result_type, value)
        op = nv_tensor_ir.ConstantOp(value, results=[result_type], loc=loc)
    elif node.kind == NodeKind.SPLAT:
        (scalar,) = node.args
        op = nv_tensor_ir.SplatOp(
            result_type, values[scalar], dynamic_sizes(result_type), loc=loc
        )
    elif node.kind == NodeKind.BINARY:
        lhs, rhs = node.args
        if node.op in _BINARY_WITH_BETA_OPS:
            beta = ir.FloatAttr.get_f64(float(node.kwargs["beta"]))
            op = _BINARY_WITH_BETA_OPS[node.op](
                values[lhs], values[rhs], beta, results=[result_type], loc=loc
            )
        elif node.op == BinaryOp.SHIFT_LEFT:
            op = nv_tensor_ir.ShiftLeftOp(
                values[lhs],
                values[rhs],
                overflow=_integer_overflow(node.kwargs["overflow"]),
                results=[result_type],
                loc=loc,
            )
        else:
            op = _BINARY_OPS[node.op](
                values[lhs], values[rhs], results=[result_type], loc=loc
            )
    elif node.kind == NodeKind.TERNARY:
        first, second, third = node.args
        op = _TERNARY_OPS[node.op](
            values[first],
            values[second],
            values[third],
            rounding_mode=_rounding_mode(node.kwargs["rounding_mode"]),
            ftz=node.kwargs["ftz"],
            results=[result_type],
            loc=loc,
        )
    elif node.kind == NodeKind.UNARY:
        (operand,) = node.args
        if node.op in _UNARY_WITH_BETA_OPS:
            beta = ir.FloatAttr.get_f64(float(node.kwargs["beta"]))
            op = _UNARY_WITH_BETA_OPS[node.op](
                values[operand], beta, results=[result_type], loc=loc
            )
        elif node.op == UnaryOp.EXP and "rounding_mode" in node.kwargs:
            mode = {
                "full": nv_tensor_ir.ExpRoundingMode.Full,
                "approx": nv_tensor_ir.ExpRoundingMode.Approx,
            }[node.kwargs["rounding_mode"]]
            op = nv_tensor_ir.ExpOp(
                values[operand], rounding_mode=mode, results=[result_type], loc=loc
            )
        elif node.op == UnaryOp.NEG_I:
            op = nv_tensor_ir.NegIOp(
                values[operand],
                overflow=_integer_overflow(node.kwargs["overflow"]),
                results=[result_type],
                loc=loc,
            )
        elif node.op == UnaryOp.EXP2:
            op = nv_tensor_ir.Exp2Op(
                values[operand],
                ftz=node.kwargs["ftz"],
                results=[result_type],
                loc=loc,
            )
        else:
            op = _UNARY_OPS[node.op](values[operand], results=[result_type], loc=loc)
    elif node.kind == NodeKind.CONVERT:
        (operand,) = node.args
        op = nv_tensor_ir.ConvertOp(result_type, values[operand], loc=loc)
    elif node.kind == NodeKind.MOVEMENT:
        (operand,) = node.args
        if node.op == MovementOp.SHAPE_CAST:
            op = nv_tensor_ir.ShapeCastOp(result_type, values[operand], loc=loc)
        elif node.op == MovementOp.RESHAPE:
            op = nv_tensor_ir.ReshapeOp(
                result_type, values[operand], dynamic_sizes(result_type), loc=loc
            )
        elif node.op == MovementOp.TRANSPOSE:
            op = nv_tensor_ir.TransposeOp(
                result_type, values[operand], node.kwargs["permutation"], loc=loc
            )
        elif node.op == MovementOp.BROADCAST:
            op = nv_tensor_ir.BroadcastOp(
                result_type, values[operand], dynamic_sizes(result_type), loc=loc
            )
        elif node.op == MovementOp.SLICE:
            op = nv_tensor_ir.SliceOp(
                result_type,
                values[operand],
                [],  # dynamic_starts: the DSL only produces constant starts.
                node.kwargs["starts"],
                node.kwargs["limits"],
                node.kwargs["strides"],
                loc=loc,
            )
        else:
            raise NotImplementedError(f"Cannot build TensorIR op {node.op_name}")
    elif node.kind == NodeKind.CONCATENATE:
        op = nv_tensor_ir.ConcatenateOp(
            result_type,
            [values[arg] for arg in node.args],
            int(node.kwargs["dimension"]),
            loc=loc,
        )
    elif node.kind == NodeKind.SCAN_SLICE:
        return _build_scan_slice(node, values, tensor_info_overrides or {}, loc=loc)
    elif node.kind == NodeKind.IOTA:
        op = nv_tensor_ir.IotaOp(
            result_type,
            int(node.kwargs["dimension"]),
            dynamic_sizes(result_type),
            loc=loc,
        )
    elif node.kind == NodeKind.REDUCE:
        (operand,) = node.args
        compute_type = node.kwargs["compute_type"]
        op = nv_tensor_ir.ReduceOp(
            result_type,
            values[operand],
            list(node.kwargs["dimensions"]),
            node.kwargs["mode"],
            compute_type=(
                ir.TypeAttr.get(_scalar_type(compute_type))
                if compute_type is not None
                else None
            ),
            loc=loc,
        )
    elif node.kind == NodeKind.CMP:
        lhs, rhs = node.args
        op = nv_tensor_ir.CmpOp(
            _comparator(node.kwargs["comparator"]),
            values[lhs],
            values[rhs],
            results=[result_type],
            loc=loc,
        )
    elif node.kind == NodeKind.SELECT:
        selector, lhs, rhs = node.args
        op = nv_tensor_ir.BinarySelectOp(
            values[selector], values[lhs], values[rhs], results=[result_type], loc=loc
        )
    elif node.kind == NodeKind.MATMUL:
        lhs, rhs = node.args
        op = nv_tensor_ir.MatmulOp(
            result_type,
            values[lhs],
            values[rhs],
            left_triangle=_triangle(node.kwargs.get("left_triangle")),
            right_triangle=_triangle(node.kwargs.get("right_triangle")),
            input_precision=_precision(node.kwargs.get("input_precision")),
            loc=loc,
        )
    else:
        raise NotImplementedError(f"Cannot build TensorIR op for node kind {node.kind}")
    return op.operation.results[0]


def _node_result_type(node, result_info: TensorInfo | ScalarInfo):
    if isinstance(result_info, ScalarInfo) or (
        node.kind == NodeKind.CONSTANT and not node.kwargs.get("is_tensor", False)
    ):
        return _scalar_type(result_info.dtype)
    return _tensor_type(result_info)


def _arg_type(info: TensorInfo | ScalarInfo):
    """MLIR type for a graph argument: a bare scalar type for by-value
    scalars, or a ranked tensor type otherwise."""
    if isinstance(info, ScalarInfo):
        return _scalar_type(info.dtype)
    return _tensor_type(info)


def _arg_attr(info: TensorInfo | ScalarInfo):
    """Argument dict attr: empty for scalars (no stride to encode)."""
    if isinstance(info, ScalarInfo):
        return ir.DictAttr.get({})
    return _tensor_attr(info)


def _tensor_type(info: TensorInfo):
    dynamic_size = ir.ShapedType.get_dynamic_size()
    shape = [
        dynamic_size if dimension is None else dimension for dimension in info.shape
    ]
    return ir.RankedTensorType.get(
        shape,
        _scalar_type(info.dtype),
        **{
            name: ir.Attribute.parse(value)
            for name, value in info.extra_attributes.items()
        },
    )


def _scalar_type(dtype: object):
    return ir.Type.parse(normalize_dtype(dtype).value)


def _scalar_attr(value: object, dtype: object):
    normalized = normalize_dtype(dtype)
    ty = _scalar_type(normalized)
    if normalized in FLOAT_DTYPES:
        return ir.FloatAttr.get(ty, float(value))
    if normalized == DataType.BOOL:
        return ir.IntegerAttr.get(ty, int(bool(value)))
    if normalized in SIGNED_INTEGER_DTYPES | UNSIGNED_INTEGER_DTYPES:
        integer_value = int(value)
        if normalized == DataType.UI64 and integer_value > (1 << 63) - 1:
            return ir.Attribute.parse(f"{integer_value} : ui64")
        return ir.IntegerAttr.get(ty, integer_value)
    raise TypeError(f"Unsupported TensorIR scalar dtype: {normalized}")


def _triangle(triangle: str | None):
    if triangle is None:
        return None
    return {"upper": nv_tensor_ir.Triangle.Upper, "lower": nv_tensor_ir.Triangle.Lower}[
        triangle
    ]


def _precision(precision: str | None):
    if precision is None:
        return None
    return {
        "ieee": nv_tensor_ir.InputPrecision.IEEE,
        "tf32": nv_tensor_ir.InputPrecision.TF32,
    }[precision]


def _comparator(comparator: object):
    if not isinstance(comparator, str):
        return comparator
    return getattr(nv_tensor_ir.Comparator, comparator)


def _rounding_mode(rounding_mode: object):
    if not isinstance(rounding_mode, str):
        return rounding_mode
    return getattr(nv_tensor_ir.RoundingMode, rounding_mode.upper())


def _integer_overflow(overflow: str):
    return {str(mode): mode for mode in nv_tensor_ir.IntegerOverflow}[overflow]


def _tensor_attr(info: TensorInfo):
    layout = _mem_layout_attr_text(
        info.stride, info.stride_divisibility, info.alignment
    )
    return ir.DictAttr.get({"nv_tensor_ir.mem_layout": ir.Attribute.parse(layout)})


def _value_info(
    graph: TraceGraph,
    node_id: int,
    overrides: TensorInfoOverrides,
) -> TensorInfo | ScalarInfo:
    return overrides.get(node_id, graph.nodes[node_id].value_info)


def _output_infos(
    graph: TraceGraph,
    overrides: TensorInfoOverrides,
) -> list[TensorInfo]:
    infos: list[TensorInfo] = []
    for node_id in graph.output_ref_ids:
        infos.append(_value_info(graph, node_id, overrides))
    return infos


def _mem_layout_attr_text(
    values: tuple[int | None, ...],
    divisibility: tuple[int | None, ...] | None = None,
    alignment: int | None = None,
) -> str:
    """Return the `#nv_tensor_ir.mem_layout` text for strides `values`, where
    None is a dynamic stride with an optional divisor, and `alignment`."""
    elements = []
    for index, value in enumerate(values):
        if value is not None:
            elements.append(str(value))
            continue
        divisor = None if divisibility is None else divisibility[index]
        elements.append("?" if divisor in (None, 1) else f"?<div = {divisor}>")
    fields = [f"strides = [{', '.join(elements)}]"]
    if alignment is not None:
        fields.append(f"alignment = {alignment}")
    return f"#nv_tensor_ir.mem_layout<{', '.join(fields)}>"


def _register_unary_op(op: TraceOpEnum, builder: OperationBuilder) -> None:
    """Register a unary operation builder."""
    _register_op(_UNARY_OPS, op, builder)


def _register_custom_op(op: TraceOpEnum, builder: OperationBuilder) -> None:
    """Register a backend operation with its own operand/attribute signature."""
    _register_op(_CUSTOM_OPS, op, builder)


def _register_binary_op(op: TraceOpEnum, builder: OperationBuilder) -> None:
    """Register a binary operation builder."""
    _register_op(_BINARY_OPS, op, builder)


def _register_binary_with_beta_op(op: TraceOpEnum, builder: OperationBuilder) -> None:
    """Register a binary operation builder with a beta attribute."""
    _register_op(_BINARY_WITH_BETA_OPS, op, builder)


def _register_op(
    registry: dict[TraceOpEnum, OperationBuilder],
    op: TraceOpEnum,
    builder: OperationBuilder,
) -> None:
    if not isinstance(op, TraceOpEnum):
        raise TypeError("Registered TensorIR operations must be TraceOpEnum values")
    if op in registry:
        raise ValueError(f"TensorIR operation {op} is already registered")
    registry[op] = builder
