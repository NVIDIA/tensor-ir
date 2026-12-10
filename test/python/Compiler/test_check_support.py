# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

# RUN: %pytest %s
# REQUIRES: cuda-gpu

# checkSupport on a natively compiled kernel, answered by the check entry in
# the artifact. Rejection is covered deliberately: a passing launch only ever
# supplies arguments that are accepted. Each rejection also states its reason,
# so a case passes only when the criterion it is about is the one that fired.

import contextlib
import ctypes

import pytest
import torch

from nv_tensor_ir import runtime
from nv_tensor_ir._mlir import ir


def _compile(source, tile_sizes=(8,), *, compute_capability=None):
    """`tile_sizes` must have the rank of the kernel's normalized iteration
    space, in which a dimension of length 1 does not appear and dimensions that
    are contiguous in every operand merge into one."""
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(source)
        return runtime.compile(
            module,
            compute_capability=compute_capability,
            tile_sizes=list(tile_sizes),
            arch_portability=runtime.ArchPortability.arch_conditional,
        )


def _add_graph(element_type, extent, alignment=None):
    """A kernel adding two 1-D tensors of the given element type; `alignment`
    is the byte alignment the first operand's data pointer must have."""
    align = f", alignment = {alignment}" if alignment else ""
    return f"""
    module @module_name {{
      nv_tensor_ir.graph @add(
        %a: tensor<{extent}x{element_type}> {{nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1]{align}>}},
        %b: tensor<{extent}x{element_type}> {{nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1]>}}
      ) -> (tensor<{extent}x{element_type}> {{nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1]>}}) {{
        %c = add %a, %b : tensor<{extent}x{element_type}>
        results %c : tensor<{extent}x{element_type}>
      }}
    }}
    """


def _add2d_graph(shape, stride=None):
    """A kernel adding two f32 matrices; no `stride` means the identity layout."""
    attr = (
        f" {{nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = {stride}>}}"
        if stride
        else ""
    )
    ty = f"tensor<{shape}xf32>"
    return f"""
    module @module_name {{
      nv_tensor_ir.graph @add2d(%a: {ty}{attr}, %b: {ty}{attr}) -> ({ty}{attr}) {{
        %c = add %a, %b : {ty}
        results %c : {ty}
      }}
    }}
    """


def _transposed_graph():
    """A kernel adding two 16x16 matrices stored column-major."""
    ty = "tensor<16x16xf32>"
    attr = " {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 16]>}"
    return f"""
    module @module_name {{
      nv_tensor_ir.graph @add2d(%a: {ty}{attr}, %b: {ty}{attr}) -> ({ty}{attr}) {{
        %c = add %a, %b : {ty}
        results %c : {ty}
      }}
    }}
    """


def _args(dtype, extent):
    return [torch.zeros(extent, dtype=dtype, device="cuda") for _ in range(3)]


@contextlib.contextmanager
def _loaded(source, tile_sizes=(8,)):
    """Compiles and loads `source`, yielding the kernel."""
    artifact = _compile(source, tile_sizes)
    with artifact, artifact.load() as kernel:
        yield kernel


def _f32(*shape):
    return torch.zeros(*shape, dtype=torch.float32, device="cuda")


def _first(tensor):
    """Three matching arguments, with the first operand replaced."""
    return [tensor, _f32(16), _f32(16)]


def _assert_rejected(kernel, args, reason):
    """Unsupported, for the stated reason, and reported rather than raised."""
    result = kernel.check_support(*args)
    assert not result
    assert reason in result.reason


@pytest.fixture(scope="module", autouse=True)
def _cuda_context():
    """Loading a kernel needs a current CUDA context."""
    torch.zeros(1, device="cuda")


@pytest.fixture(scope="module")
def add_f32():
    """A loaded f32 kernel over 16 elements, shared by the cases below."""
    with _loaded(_add_graph("f32", 16)) as kernel:
        yield kernel


def test_check_support_accepts_matching_signature(add_f32):
    result = add_f32.check_support(*_args(torch.float32, 16))
    assert result
    assert result.reason is None


def test_check_support_needs_no_device_code():
    args = _args(torch.float32, 16)
    with _compile(_add_graph("f32", 16)) as artifact:
        with artifact.create_kernel() as kernel:
            assert kernel.check_support(*args)
            with pytest.raises(RuntimeError, match="device code is not loaded"):
                kernel.launch(*args)
            kernel.load()
            kernel.launch(*args)
            torch.cuda.synchronize()


def test_load_selects_an_entrypoint_by_graph_name():
    ty = "tensor<16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1]>}"
    source = f"""
    module @module_name {{
      nv_tensor_ir.graph @negate(%a: {ty}) -> ({ty}) {{
        %c = neg %a : tensor<16xf32>
        results %c : tensor<16xf32>
      }}
      nv_tensor_ir.graph @double(%a: {ty}) -> ({ty}) {{
        %c = add %a, %a : tensor<16xf32>
        results %c : tensor<16xf32>
      }}
    }}
    """
    data = torch.arange(16, dtype=torch.float32, device="cuda")
    with _compile(source) as artifact:
        with pytest.raises(RuntimeError, match="several entrypoints.*negate.*double"):
            artifact.load()
        with pytest.raises(RuntimeError, match="no entrypoint 'missing'"):
            artifact.load("missing")
        for name, expected in [("negate", -data), ("double", data + data)]:
            out = _f32(16)
            with artifact.load(name) as kernel:
                kernel.launch(data, out)
                torch.cuda.synchronize()
            assert torch.equal(out, expected)


def test_check_support_survives_serialization():
    artifact = _compile(_add_graph("f32", 16))
    revived = runtime.Artifact.deserialize(artifact.serialize())
    with artifact, revived, revived.load() as kernel:
        assert kernel.check_support(*_args(torch.float32, 16))
        _assert_rejected(
            kernel, _args(torch.int32, 16), "operand 0: element type must be f32"
        )


# Each case states one way the arguments depart from the compiled signature.
# They share a kernel because the departure, not the kernel, is what varies.
_MISMATCHES = {
    "too few arguments": (lambda: [_f32(16), _f32(16)], "expected 3 arguments"),
    "element type": (
        lambda: _args(torch.int32, 16),
        "operand 0: element type must be f32",
    ),
    "extent": (
        lambda: _args(torch.float32, 32),
        "operand 0: dimension 0 must have extent 16",
    ),
    "rank": (lambda: _first(_f32(16, 1)), "operand 0: rank must be 1"),
    "non-contiguous stride": (
        lambda: _first(_f32(32)[::2]),
        "operand 0: dimension 0 must have stride 1",
    ),
}


@pytest.mark.parametrize("what", list(_MISMATCHES))
def test_check_support_rejects(add_f32, what):
    make_args, reason = _MISMATCHES[what]
    _assert_rejected(add_f32, make_args(), reason)


def test_check_support_checks_data_pointer_alignment():
    with _loaded(_add_graph("f32", 16, alignment=16)) as kernel:
        assert kernel.check_support(*_args(torch.float32, 16))
        # One element past an aligned base is 4 bytes past a 16-byte boundary.
        _assert_rejected(
            kernel,
            _first(_f32(17)[1:]),
            "operand 0: data pointer must be aligned to 16 bytes",
        )


# Strides other than the contiguous row-major ones are part of the signature.
def test_check_support_checks_non_default_strides():
    with _loaded(_transposed_graph(), tile_sizes=(1, 8)) as kernel:
        column_major = [_f32(16, 16).t() for _ in range(3)]
        assert kernel.check_support(*column_major)
        row_major = [_f32(16, 16), *column_major[1:]]
        _assert_rejected(kernel, row_major, "operand 0: dimension 0 must have stride 1")


# A singleton dimension never advances the address, so its stride may differ
# from the compiled layout and the kernel still applies.
def test_check_support_exempts_singleton_dim_strides():
    with _loaded(_add2d_graph("1x16", "[16, 1]")) as kernel:
        out = [_f32(1, 16) for _ in range(2)]
        # Shape (1,16) with stride (64,1); the kernel was compiled for (16,1).
        assert kernel.check_support(_f32(1, 64)[:, :16], *out)


# Being a singleton is a run-time fact: a dynamic extent arriving as 1 leaves
# its stride just as unobservable.
def test_check_support_exempts_singleton_stride_of_a_dynamic_dimension():
    with _loaded(_add2d_graph("?x16", "[16, 1]")) as kernel:
        # Extent 1: the stride (64,1) is unobservable.
        out = [_f32(1, 16) for _ in range(2)]
        assert kernel.check_support(_f32(1, 64)[:, :16], *out)
        # Extent 2, same stride: now it matters.
        out = [_f32(2, 16) for _ in range(2)]
        _assert_rejected(
            kernel,
            [_f32(2, 64)[:, :16], *out],
            "operand 0: dimension 0 must have stride 16",
        )


# With no stride attribute the layout is the identity one. With the inner
# dimension dynamic, the expected row stride is only known at run time.
def test_check_support_checks_strides_of_an_identity_layout():
    with _loaded(_add2d_graph("?x?")) as kernel:
        assert kernel.check_support(*[_f32(3, 16) for _ in range(3)])
        # Rows 64 apart, not 16.
        out = [_f32(3, 16) for _ in range(2)]
        _assert_rejected(
            kernel,
            [_f32(3, 64)[:, :16], *out],
            "operand 0: dimension 0 must be contiguous",
        )


# A DLPack bool is 8 bits wide. Deciding the element type from the width
# rather than from the DLPack type code would accept int8 here.
def test_check_support_distinguishes_bool_from_int8():
    with _loaded(_add_graph("i1", 16)) as kernel:
        assert kernel.check_support(*_args(torch.bool, 16))
        _assert_rejected(
            kernel, _args(torch.int8, 16), "operand 0: element type must be i1"
        )


def _widen_graph(element_type):
    """A kernel widening 16 elements of `element_type` to f32."""
    return f"""
    module @module_name {{
      nv_tensor_ir.graph @widen(
        %a: tensor<16x{element_type}> {{nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1]>}}
      ) -> (tensor<16xf32> {{nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1]>}}) {{
        %c = convert %a : tensor<16x{element_type}> -> tensor<16xf32>
        results %c : tensor<16xf32>
      }}
    }}
    """


def _zeros(dtype):
    return torch.zeros(16, dtype=dtype, device="cuda")


class _DLPackVersion(ctypes.Structure):
    _fields_ = [("major", ctypes.c_uint32), ("minor", ctypes.c_uint32)]


class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]


class _DLDataType(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_uint8),
        ("bits", ctypes.c_uint8),
        ("lanes", ctypes.c_uint16),
    ]


class _DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", _DLDevice),
        ("ndim", ctypes.c_int32),
        ("dtype", _DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


class _DLManagedTensorVersioned(ctypes.Structure):
    _fields_ = [
        ("version", _DLPackVersion),
        ("manager_ctx", ctypes.c_void_p),
        ("deleter", ctypes.c_void_p),
        ("flags", ctypes.c_uint64),
        ("dl_tensor", _DLTensor),
    ]


class _PackedFP4:
    """A DLPack FP4 tensor over a byte buffer, two elements to a byte. torch has
    no one-element FP4 dtype, so the DLPack object is built by hand. A host
    buffer with shape () is a 0-d scalar."""

    def __init__(self, buffer, shape, device_type=2):
        self.buffer = buffer
        self.shape = (ctypes.c_int64 * len(shape))(*shape)
        self.managed = _DLManagedTensorVersioned(
            _DLPackVersion(1, 2),
            None,
            None,
            0,
            _DLTensor(
                buffer.data_ptr(),
                _DLDevice(device_type, 0),
                len(shape),
                _DLDataType(17, 4, 1),  # kDLFloat4_e2m1fn
                self.shape,
                None,
                0,
            ),
        )

    def __dlpack_device__(self):
        device = self.managed.dl_tensor.device
        return (device.device_type, device.device_id)

    def __dlpack__(self, **kwargs):
        make_capsule = ctypes.pythonapi.PyCapsule_New
        make_capsule.restype = ctypes.py_object
        make_capsule.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
        return make_capsule(ctypes.addressof(self.managed), b"dltensor_versioned", None)


# The narrow formats share a width with another format or with an integer, so a
# wrong one reinterprets exponent and mantissa bits. Arithmetic on them goes
# through a convert, which is how real graphs are written.
_NARROW_FORMATS = {
    "f8E4M3FN": (
        lambda: _zeros(torch.float8_e4m3fn),
        lambda: _zeros(torch.float8_e5m2),
    ),
    "f8E8M0FNU": (
        lambda: _zeros(torch.float8_e8m0fnu),
        lambda: _zeros(torch.uint8),
    ),
    "f4E2M1FN": (
        lambda: _PackedFP4(torch.zeros(8, dtype=torch.uint8, device="cuda"), (16,)),
        lambda: _zeros(torch.int8),
    ),
}


@pytest.mark.parametrize("element_type", list(_NARROW_FORMATS))
def test_check_support_distinguishes_narrow_formats(element_type):
    make_matching, make_other = _NARROW_FORMATS[element_type]
    with (
        _compile(_widen_graph(element_type), compute_capability=100) as artifact,
        artifact.create_kernel() as kernel,
    ):
        assert kernel.check_support(make_matching(), _f32(16))
        _assert_rejected(
            kernel,
            [make_other(), _f32(16)],
            f"operand 0: element type must be {element_type}",
        )


_FP4_MAGNITUDES = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


# An FP4 tensor is read in place: the packed layout, the conversion and the data
# pointer all have to be right. Every code is covered once.
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
    reason="f4E2M1FN execution requires SM100 or newer",
)
def test_fp4_tensor_widens_to_f32():
    packed = torch.tensor(
        [(2 * i) | ((2 * i + 1) << 4) for i in range(8)], dtype=torch.uint8
    )
    expected = torch.tensor(
        [(-1.0 if code & 8 else 1.0) * _FP4_MAGNITUDES[code & 7] for code in range(16)],
        dtype=torch.float32,
    )
    out = _f32(16)
    with _loaded(_widen_graph("f4E2M1FN")) as kernel:
        kernel.launch(_PackedFP4(packed.cuda(), (16,)), out)
        torch.cuda.synchronize()
    assert torch.equal(out.cpu(), expected)


# One FP4 element is half a byte: it has no by-value scalar form.
def test_check_support_rejects_an_fp4_scalar():
    with _loaded(_add_graph("f32", 16)) as kernel:
        scalar = _PackedFP4(torch.zeros(1, dtype=torch.uint8), (), device_type=1)
        with pytest.raises(TypeError, match="must be byte-addressable"):
            kernel.check_support(scalar, _f32(16))


_SCALAR_SOURCE = """
module {
  nv_tensor_ir.graph @splat(%s: f32)
      -> (tensor<8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1]>}) {
    %v = splat %s : tensor<8xf32>
    results %v : tensor<8xf32>
  }
}
"""


# int32 has the same width as f32, so only the element type tells them apart.
def test_check_support_checks_scalar_element_type():
    with _loaded(_SCALAR_SOURCE) as kernel:
        out = _f32(8)
        assert kernel.check_support(torch.tensor(1.0, dtype=torch.float32), out)
        _assert_rejected(
            kernel,
            [torch.tensor(1, dtype=torch.int32), out],
            "operand 0: element type must be f32",
        )


def test_check_support_rejects_a_tensor_for_a_scalar_operand():
    with _loaded(_SCALAR_SOURCE) as kernel:
        _assert_rejected(kernel, [_f32(8), _f32(8)], "operand 0: expected a scalar")
