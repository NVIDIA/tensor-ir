// RUN: split-file %s %t
// RUN: tensor_ir-opt %t/bytecode.mlir --split-input-file \
// RUN:   --pass-pipeline='builtin.module(tir-cuda-tile-to-binary{bytecode-version=13.4})' \
// RUN:   | FileCheck %t/bytecode.mlir
// RUN: tensor_ir-opt %t/invalid.mlir --split-input-file --verify-diagnostics \
// RUN:   --pass-pipeline='builtin.module(tir-cuda-tile-to-binary)'
// RUN: tensor_ir-opt %t/kernel.mlir --mlir-print-local-scope \
// RUN:   --pass-pipeline='builtin.module(tir-cuda-tile-to-binary{bytecode-version=13.4 dump-tile-ir-bc-path=%t/kernel.tileir dump-cuda-tile-ir-path=%t/kernel.cuda.mlir})' \
// RUN:   | FileCheck %t/kernel.mlir --check-prefix=GENERATED
// RUN: test -s %t/kernel.tileir
// RUN: FileCheck %t/kernel.mlir --check-prefix=IR-DUMP < %t/kernel.cuda.mlir
// RUN: tensor_ir-opt %t/kernel.mlir \
// RUN:   --pass-pipeline='builtin.module(tir-cuda-tile-to-binary{bytecode-version=13.4})' \
// RUN:   --emit-bytecode | tensor_ir-opt --mlir-print-local-scope | FileCheck %t/kernel.mlir --check-prefix=GENERATED
// RUN: tensor_ir-opt %t/pdl.mlir --verify-diagnostics \
// RUN:   --pass-pipeline='builtin.module(tir-cuda-tile-to-binary{bytecode-version=13.3})'
// RUN: tensor_ir-opt %t/bad-target.mlir --verify-diagnostics \
// RUN:   --pass-pipeline='builtin.module(tir-cuda-tile-to-binary{kernel-target=invalid})'
// RUN: tensor_ir-opt %t/bad-version.mlir --verify-diagnostics \
// RUN:   --pass-pipeline='builtin.module(tir-cuda-tile-to-binary{bytecode-version=invalid})'
// RUN: tensor_ir-opt %t/pipeline.mlir --split-input-file \
// RUN:   --pass-pipeline='builtin.module(nv_tensor_ir.graph(materialize-default-strides,discover-iteration-space-info),convert-tensor-to-cuda-tile{tile-size=8},func.func(canonicalize,convert-scf-to-cf),tir-host-abi-bridge,tir-host-to-llvm,llvm.func(canonicalize,cse),tir-host-to-object,tir-cuda-tile-to-binary{bytecode-version=13.4})' \
// RUN:   | tensor_ir-opt --emit-bytecode | tensor_ir-opt \
// RUN:   | FileCheck %t/pipeline.mlir --implicit-check-not='nv_tensor_ir.graph'
// RUN: tensor_ir-opt %t/metadata.mlir --split-input-file --pass-pipeline='builtin.module(tir-cuda-tile-to-binary{bytecode-version=13.4})' | FileCheck %t/metadata.mlir
// RUN: tensor_ir-opt %t/metadata-native.mlir --pass-pipeline='builtin.module(tir-cuda-tile-to-binary{kernel-target=sm_80 bytecode-version=13.4})' | FileCheck %t/metadata-native.mlir
// RUN: tensor_ir-opt %t/metadata-invalid.mlir --split-input-file --verify-diagnostics --pass-pipeline='builtin.module(tir-cuda-tile-to-binary{bytecode-version=13.4})'

//--- bytecode.mlir
// CHECK-LABEL: module @empty
// CHECK-SAME: nv_tensor_ir.cuda_tile_compilation = #nv_tensor_ir.cuda_tile_compilation<binary = <data = dense_resource<cuda_tile_binary> : tensor<{{[0-9]+}}xi8>
// CHECK-SAME: format = tileir
// CHECK-SAME: target = "sm_100f"
// CHECK-SAME: bytecodeVersion = [13, 4, 0]>, kernels = []>
module @empty {
  // CHECK: cuda_tile.module @kernels
  cuda_tile.module @kernels {
    // CHECK: entry @kernel()
    entry @kernel() {
      return
    }
  }
}

// -----

// CHECK-LABEL: module @pdl
// CHECK-SAME: nv_tensor_ir.cuda_tile_compilation = #nv_tensor_ir.cuda_tile_compilation<binary = <data = dense_resource<cuda_tile_binary{{(_[0-9]+)?}}> : tensor<{{[0-9]+}}xi8>
// CHECK-SAME: format = tileir
// CHECK-SAME: bytecodeVersion = [13, 4, 0]
module @pdl {
  cuda_tile.module @kernels {
    entry @kernel(%ptr: tile<ptr<f32>>, %value: tile<f32>) {
      %wait = gdc_wait_tko -> token
      %stored = store_ptr_tko weak %ptr, %value token=%wait : tile<ptr<f32>>, tile<f32> -> token
      return
    }
  }
}

// -----

// CHECK-LABEL: module @multiple_entries
// CHECK: entry @first()
// CHECK: entry @second()
module @multiple_entries {
  cuda_tile.module @kernels {
    entry @first() { return }
    entry @second() { return }
  }
}

//--- invalid.mlir
// expected-error @below {{binary translation requires exactly one CUDA Tile module}}
module @missing {}

// -----

// expected-error @below {{binary translation requires exactly one CUDA Tile module}}
module @multiple {
  cuda_tile.module @first {
    entry @kernel() { return }
  }
  cuda_tile.module @second {
    entry @kernel() { return }
  }
}

// -----

module @missing_entry {
  // expected-error @below {{binary translation requires at least one CUDA Tile entry}}
  cuda_tile.module @kernels {}
}

//--- kernel.mlir
// GENERATED: nv_tensor_ir.cuda_tile_compilation = #nv_tensor_ir.cuda_tile_compilation<binary = <data = dense_resource<cuda_tile_binary{{(_[0-9]+)?}}> : tensor<{{[0-9]+}}xi8>
// GENERATED-SAME: format = tileir
// GENERATED-SAME: bytecodeVersion = [13, 4, 0]
// GENERATED-SAME: kernels = [#nv_tensor_ir.kernel_metadata<kernel_name = "kernel"
// GENERATED-SAME: uses_pdl = false>]>}
module @kernel attributes {
  nv_tensor_ir.cuda_tile_compilation = #nv_tensor_ir.cuda_tile_compilation<binary = <data = dense_resource<unused> : tensor<1xi8>, format = cubin, target = "sm_80">, kernels = [], remarks = "unused remarks">
} {
  // IR-DUMP: cuda_tile.module @kernels
  cuda_tile.module @kernels {
    entry @kernel() { return } {nv_tensor_ir.kernel_metadata = #nv_tensor_ir.kernel_metadata<kernel_name = "kernel", signature = (memref<1xf32, strided<[1]>>) -> (), uses_pdl = true>}
  }
}

//--- pdl.mlir
// expected-error @below {{requires CUDA Tile bytecode 13.4 or newer}}
module @pdl {
  cuda_tile.module @kernels {
    entry @kernel() {
      %wait = gdc_wait_tko -> token
      return
    }
  }
}

//--- bad-target.mlir
// expected-error @below {{invalid kernel target 'invalid'}}
module @target {}

//--- bad-version.mlir
// expected-error @below {{unsupported CUDA Tile bytecode version}}
module @version {
  cuda_tile.module @kernels {
    entry @kernel() { return }
  }
}

//--- pipeline.mlir
// The argument ABI, resolved launch grid, and serialized bytes survive an MLIR
// bytecode round trip together after one lowering pipeline.
// CHECK-LABEL: module @static_entry attributes {
//  CHECK-SAME: nv_tensor_ir.cuda_tile_compilation = #nv_tensor_ir.cuda_tile_compilation<binary = <data = dense_resource<
//  CHECK-SAME: format = tileir, target = "sm_100f", bytecodeVersion = [13, 4, 0]>
//  CHECK-SAME: kernels = [#nv_tensor_ir.kernel_metadata<kernel_name = "copy",
//  CHECK-SAME: signature = (memref<19xf32>, memref<19xf32>) -> (),
//       CHECK: entry @copy(
module @static_entry {
  nv_tensor_ir.graph @copy(%input: tensor<19xf32>) -> tensor<19xf32> {
    results %input : tensor<19xf32>
  }
}

//--- metadata.mlir
#metadata = #nv_tensor_ir.kernel_metadata<kernel_name = "graph", signature = (memref<1024x64xf32, strided<[64, 1]>>) -> memref<1024x64xf32, strided<[64, 1]>>, uses_pdl = false>
// CHECK: #nv_tensor_ir.kernel_metadata<kernel_name = "generated"
// CHECK-SAME: uses_pdl = false
module {
  cuda_tile.module @device {
    entry @generated() {
      return
    } {nv_tensor_ir.kernel_metadata = #metadata}
  }
}

// -----

#metadata = #nv_tensor_ir.kernel_metadata<kernel_name = "graph", signature = (memref<?x32xf32>) -> memref<?x32xf32>, uses_pdl = false, static_grid = [2, 1, 1]>
// CHECK: #nv_tensor_ir.kernel_metadata<kernel_name = "waits"
// CHECK-SAME: uses_pdl = true, static_grid = [2, 1, 1]>
module {
  cuda_tile.module @device {
    entry @waits() {
      %token = gdc_wait_tko -> token
      return
    } {nv_tensor_ir.kernel_metadata = #metadata}
  }
}

// -----

#metadata = #nv_tensor_ir.kernel_metadata<kernel_name = "graph", signature = (memref<0x64xf32, strided<[64, 1]>>) -> memref<0x64xf32, strided<[64, 1]>>, uses_pdl = false>
// CHECK: #nv_tensor_ir.kernel_metadata<kernel_name = "zero"
module {
  cuda_tile.module @device {
    entry @zero() {
      return
    } {nv_tensor_ir.kernel_metadata = #metadata}
  }
}

// -----

#metadata = #nv_tensor_ir.kernel_metadata<kernel_name = "graph", signature = (si32) -> (), uses_pdl = false>
// CHECK: #nv_tensor_ir.kernel_metadata<kernel_name = "native_device", signature = (si32) -> (), uses_pdl = true>
module {
  cuda_tile.module @device {
    entry @native_device() {
      %token = gdc_wait_tko -> token
      return
    } {nv_tensor_ir.kernel_metadata = #metadata}
  }
}

// -----

#metadata = #nv_tensor_ir.kernel_metadata<kernel_name = "graph", signature = (si32) -> (), uses_pdl = false>
// CHECK-LABEL: module @multiple
// CHECK-SAME: kernels = [#nv_tensor_ir.kernel_metadata<kernel_name = "first"
// CHECK-SAME: uses_pdl = true>, #nv_tensor_ir.kernel_metadata<kernel_name = "second"
// CHECK-SAME: uses_pdl = false>]
module @multiple {
  cuda_tile.module @device {
    // CHECK: kernel_name = "first"
    // CHECK-SAME: uses_pdl = true>
    entry @first() {
      %wait = gdc_wait_tko -> token
      return
    } {nv_tensor_ir.kernel_metadata = #metadata}
    // CHECK: kernel_name = "second"
    // CHECK-SAME: uses_pdl = false>
    entry @second() { return } {nv_tensor_ir.kernel_metadata = #metadata}
  }
}

// -----

#metadata = #nv_tensor_ir.kernel_metadata<kernel_name = "graph", signature = () -> memref<?xf32>, uses_pdl = false>
// CHECK: #nv_tensor_ir.kernel_metadata<kernel_name = "preset"
module {
  cuda_tile.module @device {
    entry @preset() { return } {nv_tensor_ir.kernel_metadata = #metadata}
  }
}

//--- metadata-native.mlir
#metadata = #nv_tensor_ir.kernel_metadata<kernel_name = "graph", signature = (memref<8xf32>, f32) -> memref<8xf32>, uses_pdl = true>
// CHECK: #nv_tensor_ir.kernel_metadata<kernel_name = "native", signature = (memref<8xf32>, f32) -> memref<8xf32>, uses_pdl = false>
module {
  cuda_tile.module @device {
    entry @native() {
      %token = gdc_wait_tko -> token
      return
    } {nv_tensor_ir.kernel_metadata = #metadata}
  }
}


//--- metadata-invalid.mlir
module {
  // expected-error @below {{kernel metadata must be present on every entrypoint}}
  cuda_tile.module @device {
    entry @first() { return } {nv_tensor_ir.kernel_metadata = #nv_tensor_ir.kernel_metadata<kernel_name = "first", signature = () -> (), uses_pdl = false>}
    entry @second() { return }
  }
}
