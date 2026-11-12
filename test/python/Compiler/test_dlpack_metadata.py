# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

# RUN: %pytest %s

"""DLPack type validation through the DSL's metadata-only public entry point."""

import numpy as np
import pytest

from nv_tensor_ir import dsl as tir
from nv_tensor_ir.dsl.tensor_spec import tensor_spec_from_value


@pytest.mark.parametrize(
    "numpy_dtype,expected_dtype",
    [
        (np.float64, tir.DataType.F64),
        (np.int32, tir.DataType.SI32),
        (np.uint64, tir.DataType.UI64),
    ],
)
def test_dlpack_metadata_preserves_element_type(numpy_dtype, expected_dtype) -> None:
    """Metadata extraction preserves supported DLPack element types and strides."""
    tensor = np.zeros((2, 3), dtype=numpy_dtype)
    spec = tensor_spec_from_value(tensor)
    assert spec.shape == (2, 3)
    # Strides are measured in elements, independently of dtype byte width.
    assert spec.stride == (3, 1)
    assert spec.dtype is expected_dtype


def test_dlpack_metadata_rejects_complex_element_type() -> None:
    """Unsupported complex DLPack tensors report a type error."""
    tensor = np.zeros((2, 3), dtype=np.complex64)
    with pytest.raises(TypeError, match="Unsupported TensorIR tensor dtype"):
        tensor_spec_from_value(tensor)
