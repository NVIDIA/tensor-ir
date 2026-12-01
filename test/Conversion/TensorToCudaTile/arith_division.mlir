// RUN: tensor_ir-opt %s -convert-tensor-to-cuda-tile -split-input-file | FileCheck %s

// Unsigned floor division is arith.divui; Arith has no floordivui operation.

module {
  gpu.module @kernels {
    func.func @divide_index(%lhs: index, %rhs: index) attributes {gpu.kernel} {
      // CHECK-LABEL: entry @divide_index(
      // CHECK-SAME: %[[LHS:[^:]+]]: tile<i32>, %[[RHS:[^:]+]]: tile<i32>
      // CHECK: divi %[[LHS]], %[[RHS]] signed rounding<positive_inf> : tile<i32>
      %ceildivsi = arith.ceildivsi %lhs, %rhs : index
      // CHECK: divi %[[LHS]], %[[RHS]] unsigned rounding<positive_inf> : tile<i32>
      %ceildivui = arith.ceildivui %lhs, %rhs : index
      // CHECK: divi %[[LHS]], %[[RHS]] signed rounding<negative_inf> : tile<i32>
      %floordivsi = arith.floordivsi %lhs, %rhs : index
      // CHECK: divi %[[LHS]], %[[RHS]] unsigned : tile<i32>
      %divui = arith.divui %lhs, %rhs : index
      // CHECK: return
      return
    }
  }
}

// -----

module {
  gpu.module @kernels {
    func.func @divide_i32(%lhs: i32, %rhs: i32) attributes {gpu.kernel} {
      // CHECK-LABEL: entry @divide_i32(
      // CHECK-SAME: %[[LHS:[^:]+]]: tile<i32>, %[[RHS:[^:]+]]: tile<i32>
      // CHECK: divi %[[LHS]], %[[RHS]] signed rounding<positive_inf> : tile<i32>
      %ceildivsi = arith.ceildivsi %lhs, %rhs : i32
      // CHECK: divi %[[LHS]], %[[RHS]] unsigned rounding<positive_inf> : tile<i32>
      %ceildivui = arith.ceildivui %lhs, %rhs : i32
      // CHECK: divi %[[LHS]], %[[RHS]] signed rounding<negative_inf> : tile<i32>
      %floordivsi = arith.floordivsi %lhs, %rhs : i32
      // CHECK: divi %[[LHS]], %[[RHS]] unsigned : tile<i32>
      %divui = arith.divui %lhs, %rhs : i32
      // CHECK: return
      return
    }
  }
}

// -----

module {
  gpu.module @kernels {
    func.func @divide_i64(%lhs: i64, %rhs: i64) attributes {gpu.kernel} {
      // CHECK-LABEL: entry @divide_i64(
      // CHECK-SAME: %[[LHS:[^:]+]]: tile<i64>, %[[RHS:[^:]+]]: tile<i64>
      // CHECK: divi %[[LHS]], %[[RHS]] signed rounding<positive_inf> : tile<i64>
      %ceildivsi = arith.ceildivsi %lhs, %rhs : i64
      // CHECK: divi %[[LHS]], %[[RHS]] unsigned rounding<positive_inf> : tile<i64>
      %ceildivui = arith.ceildivui %lhs, %rhs : i64
      // CHECK: divi %[[LHS]], %[[RHS]] signed rounding<negative_inf> : tile<i64>
      %floordivsi = arith.floordivsi %lhs, %rhs : i64
      // CHECK: divi %[[LHS]], %[[RHS]] unsigned : tile<i64>
      %divui = arith.divui %lhs, %rhs : i64
      // CHECK: return
      return
    }
  }
}

// -----

module {
  gpu.module @kernels {
    func.func @divide_tensor(%input: memref<8xsi32>) attributes {gpu.kernel} {
      // CHECK-LABEL: entry @divide_tensor(
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      // CHECK: %[[LHS:[^,]+]], %{{.*}} = load_view_tko
      %lhs_signed = nv_tensor_ir.load %input tile_indices [%c0], alignment 4, padding <zero>
          : memref<8xsi32> to tensor<4xsi32>
      // CHECK: %[[RHS:[^,]+]], %{{.*}} = load_view_tko
      %rhs_signed = nv_tensor_ir.load %input tile_indices [%c1], alignment 4, padding <zero>
          : memref<8xsi32> to tensor<4xsi32>
      %lhs = builtin.unrealized_conversion_cast %lhs_signed : tensor<4xsi32> to tensor<4xi32>
      %rhs = builtin.unrealized_conversion_cast %rhs_signed : tensor<4xsi32> to tensor<4xi32>
      // CHECK: divi %[[LHS]], %[[RHS]] signed rounding<positive_inf> : tile<4xi32>
      %ceildivsi = arith.ceildivsi %lhs, %rhs : tensor<4xi32>
      // CHECK: divi %[[LHS]], %[[RHS]] unsigned rounding<positive_inf> : tile<4xi32>
      %ceildivui = arith.ceildivui %lhs, %rhs : tensor<4xi32>
      // CHECK: divi %[[LHS]], %[[RHS]] signed rounding<negative_inf> : tile<4xi32>
      %floordivsi = arith.floordivsi %lhs, %rhs : tensor<4xi32>
      // CHECK: divi %[[LHS]], %[[RHS]] unsigned : tile<4xi32>
      %divui = arith.divui %lhs, %rhs : tensor<4xi32>
      // CHECK: return
      return
    }
  }
}

// -----

// `index` converts to i32: index_cast sign-extends to wider integers,
// truncates to narrower ones and forwards i32.
module {
  gpu.module @kernels {
    func.func @index_cast(%index: index, %wide: i64, %same: i32, %byte: i8)
        attributes {gpu.kernel} {
      // CHECK-LABEL: entry @index_cast(
      // CHECK-SAME: %[[INDEX:[^:]+]]: tile<i32>, %[[WIDE:[^:]+]]: tile<i64>, %[[SAME:[^:]+]]: tile<i32>, %[[BYTE:[^:]+]]: tile<i8>
      // CHECK: exti %[[INDEX]] signed : tile<i32> -> tile<i64>
      %extended = arith.index_cast %index : index to i64
      // CHECK: trunci %[[INDEX]] : tile<i32> -> tile<i16>
      %truncated = arith.index_cast %index : index to i16
      // CHECK: %[[FROM_WIDE:.*]] = trunci %[[WIDE]] : tile<i64> -> tile<i32>
      %from_wide = arith.index_cast %wide : i64 to index
      %from_same = arith.index_cast %same : i32 to index
      // CHECK: %[[FROM_BYTE:.*]] = exti %[[BYTE]] signed : tile<i8> -> tile<i32>
      %from_byte = arith.index_cast %byte : i8 to index
      // CHECK: %[[SUM:.*]] = addi %[[FROM_WIDE]], %[[SAME]] : tile<i32>
      %sum = arith.addi %from_wide, %from_same : index
      // CHECK: addi %[[SUM]], %[[FROM_BYTE]] : tile<i32>
      %total = arith.addi %sum, %from_byte : index
      // CHECK: return
      return
    }
  }
}

// -----

// index_castui zero-extends to wider integers, truncates to narrower ones, and
// forwards i32.
module {
  gpu.module @kernels {
    func.func @index_castui(%index: index, %wide: i64, %same: i32, %short: i16)
        attributes {gpu.kernel} {
      // CHECK-LABEL: entry @index_castui(
      // CHECK-SAME: %[[INDEX:[^:]+]]: tile<i32>, %[[WIDE:[^:]+]]: tile<i64>, %[[SAME:[^:]+]]: tile<i32>, %[[SHORT:[^:]+]]: tile<i16>
      // CHECK: exti %[[INDEX]] unsigned : tile<i32> -> tile<i64>
      %extended = arith.index_castui %index : index to i64
      // CHECK: trunci %[[INDEX]] : tile<i32> -> tile<i16>
      %truncated = arith.index_castui %index : index to i16
      // CHECK: %[[FROM_WIDE:.*]] = trunci %[[WIDE]] : tile<i64> -> tile<i32>
      %from_wide = arith.index_castui %wide : i64 to index
      %from_same = arith.index_castui %same : i32 to index
      // CHECK: %[[FROM_SHORT:.*]] = exti %[[SHORT]] unsigned : tile<i16> -> tile<i32>
      %from_short = arith.index_castui %short : i16 to index
      // CHECK: %[[SUM:.*]] = addi %[[FROM_WIDE]], %[[SAME]] : tile<i32>
      %sum = arith.addi %from_wide, %from_same : index
      // CHECK: addi %[[SUM]], %[[FROM_SHORT]] : tile<i32>
      %total = arith.addi %sum, %from_short : index
      return
    }
  }
}

// -----

// maxsi and minsi on index values, such as clamped window starts, are signed.
module {
  gpu.module @kernels {
    func.func @index_clamp(%value: index, %high: index) attributes {gpu.kernel} {
      // CHECK-LABEL: entry @index_clamp(
      // CHECK-SAME: %[[VALUE:[^:]+]]: tile<i32>, %[[HIGH:[^:]+]]: tile<i32>
      // CHECK: %[[ZERO:.*]] = constant <i32: 0> : tile<i32>
      // CHECK: %[[BELOW:.*]] = mini %[[VALUE]], %[[HIGH]] signed : tile<i32>
      // CHECK: %[[CLAMPED:.*]] = maxi %[[BELOW]], %[[ZERO]] signed : tile<i32>
      %zero = arith.constant 0 : index
      %below = arith.minsi %value, %high : index
      %clamped = arith.maxsi %below, %zero : index
      return
    }
  }
}
