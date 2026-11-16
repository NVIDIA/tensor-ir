# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Public TensorIR compiler and runtime API shared by all package variants."""

from __future__ import annotations

from dataclasses import dataclass

from nv_tensor_ir._mlir._mlir_libs import _tensor_ir as _tensor_ir_module

CompileOptions = _tensor_ir_module.CompileOptions
ArchPortability = _tensor_ir_module.ArchPortability
AutoGdcInsertion = _tensor_ir_module.AutoGdcInsertion
CodegenStrategy = _tensor_ir_module.CodegenStrategy
BytecodeVersion = _tensor_ir_module.BytecodeVersion
CudaTileArtifactKind = _tensor_ir_module.CudaTileArtifactKind
RemarkCategory = _tensor_ir_module.RemarkCategory
HostArch = _tensor_ir_module.HostArch
HostOS = _tensor_ir_module.HostOS

__all__ = [
    "ArchPortability",
    "AutoGdcInsertion",
    "BytecodeVersion",
    "CodegenStrategy",
    "CompileOptions",
    "Artifact",
    "RuntimeKernel",
    "SupportResult",
    "CudaTileArtifactKind",
    "RemarkCategory",
    "analyze_module",
    "HostArch",
    "HostOS",
    "can_compile",
    "compile",
    "parse_compile_options",
]


def _detect_compute_capability() -> int:
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(torch.cuda.current_device())
            return props.major * 10 + props.minor
    except ImportError:
        pass
    return 100


class _OwnedObject:
    def __init__(self, native):
        self._native = native

    @property
    def is_destroyed(self) -> bool:
        return self._native is None

    def _require_native(self):
        if self.is_destroyed:
            raise RuntimeError(f"{type(self).__name__} has been destroyed")
        return self._native

    def __repr__(self) -> str:
        state = "destroyed" if self.is_destroyed else "ready"
        return f"{type(self).__name__}(state='{state}')"

    def __enter__(self):
        self._require_native()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.destroy()

    def destroy(self) -> None:
        """Release this object's ownership. Repeated calls are allowed."""
        self._native = None


class Artifact(_OwnedObject):
    """Immutable compiled code and metadata, with no loaded runtime state.

    Compilation and deserialization do not load host or device code. Use
    :meth:`create_kernel` or :meth:`load` to create an independently owned
    executable kernel.
    """

    def get_bytecode(self) -> bytes:
        """Return the device image's TileIR or cubin bytes."""
        return self._require_native().get_bytecode()

    def get_remarks(self) -> str:
        """Return captured LLVM remark YAML, or empty if no records were emitted."""
        return self._require_native().get_remarks()

    def serialize(self) -> bytes:
        """Serialize the device binary, launch metadata, and optimization remarks."""
        return self._require_native().serialize()

    @staticmethod
    def deserialize(data: bytes) -> "Artifact":
        """Restore an artifact without loading host or device code."""
        return Artifact(_tensor_ir_module._Artifact.deserialize(data))

    def create_kernel(self, entrypoint: str | None = None) -> "RuntimeKernel":
        """Return a kernel with only its host code loaded.

        ``entrypoint`` names the entrypoint, such as a graph name. It may be
        omitted only for an artifact with a single entrypoint; otherwise this
        fails with the available names. No CUDA device or context is needed:
        :meth:`RuntimeKernel.check_support` works immediately, and
        :meth:`RuntimeKernel.load` loads the device code that launches need.
        Each call creates an independent kernel that remains usable after this
        artifact is destroyed.
        """
        return RuntimeKernel(self._require_native().create_kernel(entrypoint))

    def load(self, entrypoint: str | None = None) -> "RuntimeKernel":
        """Return a ready-to-launch kernel: :meth:`create_kernel` followed by
        :meth:`RuntimeKernel.load`.

        The caller must make the target device's CUDA context current. Loading
        can fail for an incompatible device. Device bytecode may be compiled
        during loading.
        """
        kernel = self.create_kernel(entrypoint)
        try:
            kernel.load()
        except BaseException:
            kernel.destroy()
            raise
        return kernel


@dataclass(frozen=True)
class SupportResult:
    """Whether a kernel supports some arguments, and if not, why.

    Truthy when supported; `reason` is None then.
    """

    supported: bool
    reason: str | None = None

    def __bool__(self) -> bool:
        return self.supported


class RuntimeKernel(_OwnedObject):
    """Executable state created by :meth:`Artifact.create_kernel` or
    :meth:`Artifact.load`.

    Use as a context manager or call :meth:`destroy` to unload the kernel.
    Launches are asynchronous: keep the kernel alive until the work it
    submitted has completed and every CUDA graph that captured one of its
    launches has been destroyed.
    """

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        try:
            self.destroy()
        except RuntimeError:
            # Do not replace the exception that is already propagating.
            if exc_type is None:
                raise

    def destroy(self) -> None:
        """Unload the kernel. Repeated calls are allowed.

        The kernel is destroyed even when this raises; the error reports only
        that CUDA did not confirm the release of its resources.
        """
        native, self._native = self._native, None
        if native is not None:
            native.unload()

    def load(self) -> None:
        """Load the device code for the current CUDA context's device.

        Launches require it. Fails for an incompatible device or a kernel whose
        device code is already loaded.
        """
        self._require_native().load()

    def check_support(self, *args) -> SupportResult:
        """Check runtime arguments; tensors must support DLPack. Needs no
        device code."""
        supported, reason = self._require_native().check_support(args)
        return SupportResult(supported, reason)

    def launch(self, *args, stream=None) -> None:
        """Enqueue the kernel with inputs followed by output tensors.

        Tensors must support DLPack. Stream may be a CUDA stream object or an
        integer stream pointer.
        """
        self._require_native().launch(args, stream)


_REMARK_OPTION_NAMES = (
    "remarks",
    "remarks_passed",
    "remarks_missed",
    "remarks_failed",
    "remarks_analysis",
)

_COMPILE_OPTION_NAMES = frozenset(
    {
        "compute_capability",
        "arch_portability",
        "cta_count",
        "warp_count",
        "tile_sizes",
        "host_arch",
        "host_os",
        "codegen_strategy",
        "max_tile_candidates",
        "dump_cuda_tile_ir_path",
        "dump_tileir_bc_path",
        "print_ir_tree_dir",
        "print_ir_after_all",
        "enable_timing",
        "bytecode_version",
        "artifact_kind",
        "cuda_toolkit_path",
        "tileiras_path",
        *_REMARK_OPTION_NAMES,
        "remarks_output_file",
    }
)

_ENUM_OPTIONS_BY_NAME = {
    **dict.fromkeys(
        _REMARK_OPTION_NAMES,
        {category.name.lower(): category for category in RemarkCategory},
    ),
    "host_arch": {
        "native": HostArch.Native,
        "x86_64": HostArch.X86_64,
        "aarch64": HostArch.AArch64,
    },
    "host_os": {"windows": HostOS.Windows, "linux": HostOS.Linux},
}

_ARCH_PORTABILITY_BY_VALUE = {value.value: value for value in ArchPortability}

_CODEGEN_STRATEGY_BY_VALUE = {value.value: value for value in CodegenStrategy}

_CUDA_TILE_ARTIFACT_KIND_BY_VALUE = {
    value.value: value for value in CudaTileArtifactKind
}


def _enum_option(name, values, value):
    try:
        return values[value]
    except KeyError as exc:
        raise ValueError(f"Unknown TensorIR compile option {name}: {value}") from exc


def _make_compile_options(options=None, **kwargs) -> CompileOptions:
    unknown_options = sorted(set(kwargs) - _COMPILE_OPTION_NAMES)
    if unknown_options:
        raise TypeError(
            "Unknown TensorIR compile option(s): " + ", ".join(unknown_options)
        )
    if options is not None and kwargs:
        raise TypeError("Pass either options= or compile option keyword arguments")

    if options is None:
        options = CompileOptions()
        options.compute_capability = _detect_compute_capability()
    elif not isinstance(options, CompileOptions):
        raise TypeError("options must be a TensorIR CompileOptions object")

    for name, value in kwargs.items():
        if name == "compute_capability":
            value = value or _detect_compute_capability()
        elif name == "arch_portability" and isinstance(value, int):
            value = _enum_option(name, _ARCH_PORTABILITY_BY_VALUE, value)
        elif name == "codegen_strategy" and isinstance(value, int):
            value = _enum_option(name, _CODEGEN_STRATEGY_BY_VALUE, value)
        elif name == "artifact_kind" and isinstance(value, int):
            value = _enum_option(name, _CUDA_TILE_ARTIFACT_KIND_BY_VALUE, value)
        elif name in _ENUM_OPTIONS_BY_NAME and isinstance(value, str):
            value = _enum_option(name, _ENUM_OPTIONS_BY_NAME[name], value)
        elif name == "tile_sizes":
            value = list(value)
        setattr(options, name, value)
    return options


def parse_compile_options(text: str) -> CompileOptions:
    """Parse globally keyed compile options from a textual invocation string."""
    return CompileOptions.parse(text)


def analyze_module(module, *, options=None, **kwargs) -> list[list[int]]:
    """Analyze one graph in place and return tile shapes in best-first order.

    Requires a positive ``max_tile_candidates`` or a tile hint. Explicit
    ``tile_sizes`` yield an empty list. The module may change even on failure.
    Pass either a ``CompileOptions`` object or individual option keywords,
    as for :func:`compile`.
    """
    return _tensor_ir_module.analyze_module(
        module, _make_compile_options(options, **kwargs)
    )


def can_compile(module, *, options=None, **kwargs) -> bool:
    """Return whether a TensorIR MLIR module can be compiled.

    Args:
        module: MLIR ``ir.Module`` object.
        options: Optional ``CompileOptions`` object. If provided, keyword
            option overrides are rejected.
        **kwargs: Individual ``CompileOptions`` field overrides.
    """
    return _tensor_ir_module.can_compile(
        module, _make_compile_options(options, **kwargs)
    )


def compile(module, *, options=None, **kwargs) -> Artifact:
    """Compile a TensorIR MLIR module to an immutable :class:`Artifact`.

    Args:
        module: MLIR ``ir.Module`` object.
        options: Optional ``CompileOptions`` object. If provided, keyword
            option overrides are rejected.
        **kwargs: Individual ``CompileOptions`` field overrides.
    """
    native_artifact = _tensor_ir_module.compile(
        module, _make_compile_options(options, **kwargs)
    )
    return Artifact(native_artifact)
