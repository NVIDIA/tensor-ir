// RUN: split-file %s %t
// RUN: tensor_ir-opt %t/default.mlir --outline-tensor-ir-kernel --split-input-file --verify-diagnostics
// RUN: tensor_ir-opt %t/capture-all.mlir --outline-tensor-ir-kernel=capture-all-function-arguments --split-input-file --verify-diagnostics

//--- default.mlir

// Kernel ABI restrictions apply to captured values, including host views.
func.func @captured_offset(%input: memref<16xf32>) {
  %view = memref.reinterpret_cast %input to offset: [2147483648], sizes: [4], strides: [1]
      : memref<16xf32> to memref<4xf32, strided<[1], offset: 2147483648>>
  // expected-error @below {{kernel memref offset must fit in signed i32}}
  scf.forall (%x) in (4) {
    %value = memref.load %view[%x] : memref<4xf32, strided<[1], offset: 2147483648>>
  } {mapping = [#gpu.block<x>]}
  return
}

// -----

func.func @captured_tensor(%input: tensor<4xf32>) {
  // expected-error @below {{logical signature requires supported scalar or memref element types}}
  scf.forall (%x) in (4) {
    %value = tensor.extract %input[%x] : tensor<4xf32>
  } {mapping = [#gpu.block<x>]}
  return
}

// -----

func.func @wrong_rank() {
  // expected-error @below {{expected a rank-one flattened grid}}
  scf.forall (%x, %y) in (2, 2) {
  } {mapping = [#gpu.block<x>, #gpu.block<y>]}
  return
}

// -----

func.func @wrong_mapping() {
  // expected-error @below {{expected mapping = [#gpu.block<x>] on the flattened grid}}
  scf.forall (%x) in (2) {
  } {mapping = [#gpu.block<y>]}
  return
}

// -----

func.func @nonzero_lower_bound() {
  // expected-error @below {{expected a normalized forall with lower bound 0 and step 1}}
  scf.forall (%x) = (1) to (4) step (1) {
  } {mapping = [#gpu.block<x>]}
  return
}

// -----

func.func @dynamic_lower_bound(%lower: index) {
  // expected-error @below {{expected a normalized forall with lower bound 0 and step 1}}
  scf.forall (%x) = (%lower) to (4) step (1) {
  } {mapping = [#gpu.block<x>]}
  return
}

// -----

func.func @nonunit_step() {
  // expected-error @below {{expected a normalized forall with lower bound 0 and step 1}}
  scf.forall (%x) = (0) to (4) step (2) {
  } {mapping = [#gpu.block<x>]}
  return
}

// -----

func.func @dynamic_step(%step: index) {
  // expected-error @below {{expected a normalized forall with lower bound 0 and step 1}}
  scf.forall (%x) = (0) to (4) step (%step) {
  } {mapping = [#gpu.block<x>]}
  return
}

// -----

func.func @shared_output(%init: tensor<4xf32>) {
  // expected-error @below {{expected destination passing through memref arguments, not scf.forall shared outputs}}
  %result = scf.forall (%x) in (4) shared_outs(%out = %init) -> tensor<4xf32> {
    %value = tensor.extract_slice %init[%x] [1] [1]
        : tensor<4xf32> to tensor<1xf32>
    scf.forall.in_parallel {
      tensor.parallel_insert_slice %value into %out[%x] [1] [1]
          : tensor<1xf32> into tensor<4xf32>
    }
  } {mapping = [#gpu.block<x>]}
  return
}

//--- capture-all.mlir

func.func private @capture_source() -> index

func.func @host_call(%output: memref<4xindex>) {
  %value = func.call @capture_source() : () -> index
  // expected-error @below {{capturing all function arguments requires captures to derive from function arguments through pure, regionless setup}}
  scf.forall (%x) in (4) {
    memref.store %value, %output[%x] : memref<4xindex>
  } {mapping = [#gpu.block<x>]}
  return
}

// -----

func.func @unused_offset(%input: memref<16xf32, strided<[1], offset: 3>>) {
  // expected-error @below {{kernel memref arguments must have a statically zero offset}}
  scf.forall (%x) in (1) {
  } {mapping = [#gpu.block<x>]}
  return
}

// -----

func.func @unused_dynamic_offset(%input: memref<16xf32, strided<[1], offset: ?>>) {
  // expected-error @below {{kernel memref arguments must have a statically zero offset}}
  scf.forall (%x) in (1) {
  } {mapping = [#gpu.block<x>]}
  return
}
