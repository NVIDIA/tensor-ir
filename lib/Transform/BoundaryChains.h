// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//===- BoundaryChains.h - Boundary views of normalized computations -------===//
//
// A normalized computation reads and writes strided views of the boundary
// buffers of a bufferized program.
//
//===----------------------------------------------------------------------===//

#ifndef TENSOR_IR_LIB_TRANSFORM_BOUNDARYCHAINS_H
#define TENSOR_IR_LIB_TRANSFORM_BOUNDARYCHAINS_H

#include "tensor_ir/Analysis/LayoutSource.h"
#include "tensor_ir/Analysis/ShapeOracle.h"

#include "mlir/IR/Builders.h"

namespace mlir::nv_tensor_ir {

/// A strided view of a boundary buffer: the buffer, and the offset, extents
/// and strides of the view. Unit and broadcast dimensions never step through
/// memory: they have extent one and the stride of a row-major dimension over
/// the next enumerated one.
struct BoundaryViewParams {
  BoundaryBuffer buffer;
  PolyExpr offset;
  SmallVector<PolyExpr> sizes;
  SmallVector<PolyExpr> strides;
};

/// The view of its buffer that the tensor leaf `leaf` describes. Fails unless
/// the leaves of each dimension coalesce into one.
FailureOr<BoundaryViewParams>
getBoundaryViewParams(const normalization::LayoutSource &leaf);

/// The view of a memref function argument that `params` describe: the
/// argument itself when they view all of it in place, and otherwise a
/// `memref.reinterpret_cast` of it. Extents are read from the argument where
/// it has them.
FailureOr<Value> createBoundaryView(OpBuilder &builder, Location loc,
                                    const BoundaryViewParams &params,
                                    const ShapeOracle &relations,
                                    MaterializationCache &cache);

} // namespace mlir::nv_tensor_ir

#endif // TENSOR_IR_LIB_TRANSFORM_BOUNDARYCHAINS_H
