// RUN: split-file %s %t
// RUN: tensor_ir-opt %t/forall.mlir --split-input-file \
// RUN:   --tir-static-persistence="sm-count=2" --verify-diagnostics
// RUN: tensor_ir-opt %t/options.mlir --tir-static-persistence --verify-diagnostics
// RUN: tensor_ir-opt %t/options.mlir --tir-static-persistence="sm-count=-1" \
// RUN:   --verify-diagnostics
// RUN: tensor_ir-opt %t/options.mlir \
// RUN:   --tir-static-persistence="sm-count=2 occupancy=0" --verify-diagnostics
// RUN: tensor_ir-opt %t/options.mlir \
// RUN:   --tir-static-persistence="sm-count=2 occupancy=-1" --verify-diagnostics
// RUN: tensor_ir-opt %t/overflow.mlir \
// RUN:   --tir-static-persistence="sm-count=2147483647 occupancy=2" \
// RUN:   --verify-diagnostics
// RUN: tensor_ir-opt %t/overflow.mlir \
// RUN:   --tir-static-persistence="sm-count=9223372036854775807 occupancy=2" \
// RUN:   --verify-diagnostics

//--- forall.mlir

func.func @rank_two() {
  // expected-error @below {{static persistence requires a rank-one destination-free forall}}
  scf.forall (%i, %j) in (4, 4) {
  }
  return
}

// -----

func.func @with_output(%init: tensor<4xf32>) -> tensor<4xf32> {
  // expected-error @below {{static persistence requires a rank-one destination-free forall}}
  %result = scf.forall (%i) in (4) shared_outs(%out = %init) -> (tensor<4xf32>) {
    scf.forall.in_parallel {
    }
  }
  return %result : tensor<4xf32>
}

//--- options.mlir

// expected-error @below {{static persistence requires sm-count >= 1 and occupancy >= 1}}
func.func @invalid_options() {
  return
}

//--- overflow.mlir

// expected-error @below {{static persistent grid size overflows 32-bit index range}}
func.func @grid_size_overflow() {
  return
}
