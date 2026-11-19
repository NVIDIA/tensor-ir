// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "MinVersionInfo.h"

#include "mlir/IR/AttrTypeSubElements.h"
#include "mlir/IR/BuiltinOps.h"

#include "llvm/ADT/TypeSwitch.h"

#include "cuda_tile/Dialect/CudaTile/IR/Ops.h"
#include <algorithm>

using namespace mlir;
using namespace mlir::nv_tensor_ir;

std::optional<cuda_tile::BytecodeVersion>
mlir::nv_tensor_ir::getMinCudaTileBytecodeVersion(Type type) {
  return llvm::TypeSwitch<Type, std::optional<cuda_tile::BytecodeVersion>>(type)
      .Case<Float8E4M3FNType, Float8E5M2Type, Float8E8M0FNUType,
            Float4E2M1FNType, Float8E5M3FNUType>([](auto versionedType) {
        return getMinCudaTileBytecodeVersion<decltype(versionedType)>();
      })
      .Default(std::nullopt);
}

LogicalResult
mlir::nv_tensor_ir::validateBytecodeVersion(ModuleOp parentModule,
                                            cuda_tile::BytecodeVersion target) {
  for (auto module : parentModule.getOps<cuda_tile::ModuleOp>()) {
    auto minimum = cuda_tile::BytecodeVersion::kMinSupportedVersion;
    AttrTypeWalker typeWalker;
    typeWalker.addWalk([&](Type type) {
      if (std::optional typeMinimum = getMinCudaTileBytecodeVersion(type)) {
        minimum = std::max(minimum, *typeMinimum);
      }
    });
    module.walk([&](Operation *op) {
      if (auto exp = dyn_cast<cuda_tile::ExpOp>(op)) {
        // Note: cuda_tile::RoundingMode::FULL is the default for ExpOp,
        // matching semantics for version <13.3. BytecodeWriter will handle
        // targets <13.3 as long as attribute has the default value.
        if (exp.getRoundingMode() != cuda_tile::RoundingMode::FULL) {
          minimum = std::max(
              minimum, getMinCudaTileBytecodeVersion<ExpApproxRounding>());
        }
      }
      if (auto neg = dyn_cast<cuda_tile::NegIOp>(op)) {
        if (neg.getOverflow() != cuda_tile::IntegerOverflow::NONE) {
          minimum =
              std::max(minimum, getMinCudaTileBytecodeVersion<NegIOverflow>());
        }
      }
      for (Type type : op->getOperandTypes()) {
        typeWalker.walk(type);
      }
      for (Type type : op->getResultTypes()) {
        typeWalker.walk(type);
      }
      for (Region &region : op->getRegions()) {
        for (Block &block : region) {
          for (BlockArgument argument : block.getArguments()) {
            typeWalker.walk(argument.getType());
          }
        }
      }
    });
    if (minimum > target) {
      return module.emitError("requires CUDA Tile bytecode version ")
             << minimum.toString()
             << " or newer, but target-bytecode-version is "
             << target.toString();
    }
  }
  return success();
}
