// RUN: tensor_ir-opt %s | FileCheck %s
// RUN: tensor_ir-opt %s | tensor_ir-opt | FileCheck %s
// RUN: tensor_ir-opt %s --mlir-print-op-generic | tensor_ir-opt | FileCheck %s
// RUN: tensor_ir-opt %s --emit-bytecode | tensor_ir-opt | FileCheck %s
// Tests parsing and printing of the valid forms of scatter. Invalid forms are
// in scatter-invalid.mlir.

// A window per row of indices written over a cache: the defaults are not
// printed.
// CHECK-LABEL: func.func @scatter_window
// CHECK-SAME:    (%[[DEST:.+]]: tensor<4x2x32784x128xbf16>, %[[IDX:.+]]: tensor<4x4xsi32>, %[[UPD:.+]]: tensor<4x1x2x32768x128xbf16>)
// CHECK:         %[[OUT:.+]] = nv_tensor_ir.scatter %[[DEST]][%[[IDX]]], %[[UPD]] dims = [0, 1, 2, 3] unique : tensor<4x2x32784x128xbf16>, tensor<4x4xsi32>, tensor<4x1x2x32768x128xbf16> -> tensor<4x2x32784x128xbf16>
// CHECK:         return %[[OUT]]
func.func @scatter_window(%dest: tensor<4x2x32784x128xbf16>, %idx: tensor<4x4xsi32>, %upd: tensor<4x1x2x32768x128xbf16>) -> tensor<4x2x32784x128xbf16> {
  %out = nv_tensor_ir.scatter %dest[%idx], %upd dims = [0, 1, 2, 3] combiner = replace mode = skip unique
      : tensor<4x2x32784x128xbf16>, tensor<4x4xsi32>, tensor<4x1x2x32768x128xbf16> -> tensor<4x2x32784x128xbf16>
  return %out : tensor<4x2x32784x128xbf16>
}

// Points are windows of extent 1, and dims may be in any order.
// CHECK-LABEL: func.func @scatter_points
// CHECK-SAME:    (%[[DEST:.+]]: tensor<1x64x32xbf16>, %[[IDX:.+]]: tensor<192x3xsi32>, %[[UPD:.+]]: tensor<192x1x1x1xbf16>)
// CHECK:         %[[OUT:.+]] = nv_tensor_ir.scatter %[[DEST]][%[[IDX]]], %[[UPD]] dims = [2, 0, 1] : tensor<1x64x32xbf16>, tensor<192x3xsi32>, tensor<192x1x1x1xbf16> -> tensor<1x64x32xbf16>
// CHECK:         return %[[OUT]]
func.func @scatter_points(%dest: tensor<1x64x32xbf16>, %idx: tensor<192x3xsi32>, %upd: tensor<192x1x1x1xbf16>) -> tensor<1x64x32xbf16> {
  %out = nv_tensor_ir.scatter %dest[%idx], %upd dims = [2, 0, 1] : tensor<1x64x32xbf16>, tensor<192x3xsi32>, tensor<192x1x1x1xbf16> -> tensor<1x64x32xbf16>
  return %out : tensor<1x64x32xbf16>
}

// CHECK-LABEL: func.func @scatter_add_clamp
// CHECK-SAME:    (%[[DEST:.+]]: tensor<32000x2560xf32>, %[[IDX:.+]]: tensor<32768x1xui32>, %[[UPD:.+]]: tensor<32768x1x2560xf32>)
// CHECK:         %[[OUT:.+]] = nv_tensor_ir.scatter %[[DEST]][%[[IDX]]], %[[UPD]] dims = [0] combiner = add mode = clamp : tensor<32000x2560xf32>, tensor<32768x1xui32>, tensor<32768x1x2560xf32> -> tensor<32000x2560xf32>
// CHECK:         return %[[OUT]]
func.func @scatter_add_clamp(%dest: tensor<32000x2560xf32>, %idx: tensor<32768x1xui32>, %upd: tensor<32768x1x2560xf32>) -> tensor<32000x2560xf32> {
  %out = nv_tensor_ir.scatter %dest[%idx], %upd dims = [0] combiner = add mode = clamp : tensor<32000x2560xf32>, tensor<32768x1xui32>, tensor<32768x1x2560xf32> -> tensor<32000x2560xf32>
  return %out : tensor<32000x2560xf32>
}

// CHECK-LABEL: func.func @scatter_unchecked
// CHECK-SAME:    (%[[DEST:.+]]: tensor<8x16xf32>, %[[IDX:.+]]: tensor<4x1xsi64>, %[[UPD:.+]]: tensor<4x8x1xf32>)
// CHECK:         %[[OUT:.+]] = nv_tensor_ir.scatter %[[DEST]][%[[IDX]]], %[[UPD]] dims = [1] mode = unchecked : tensor<8x16xf32>, tensor<4x1xsi64>, tensor<4x8x1xf32> -> tensor<8x16xf32>
// CHECK:         return %[[OUT]]
func.func @scatter_unchecked(%dest: tensor<8x16xf32>, %idx: tensor<4x1xsi64>, %upd: tensor<4x8x1xf32>) -> tensor<8x16xf32> {
  %out = nv_tensor_ir.scatter %dest[%idx], %upd dims = [1] mode = unchecked : tensor<8x16xf32>, tensor<4x1xsi64>, tensor<4x8x1xf32> -> tensor<8x16xf32>
  return %out : tensor<8x16xf32>
}

// A dynamic number of windows and a dynamic destination extent.
// CHECK-LABEL: func.func @scatter_dynamic
// CHECK-SAME:    (%[[DEST:.+]]: tensor<?x8xf32>, %[[IDX:.+]]: tensor<?x1xsi32>, %[[UPD:.+]]: tensor<?x1x8xf32>)
// CHECK:         %[[OUT:.+]] = nv_tensor_ir.scatter %[[DEST]][%[[IDX]]], %[[UPD]] dims = [0] : tensor<?x8xf32>, tensor<?x1xsi32>, tensor<?x1x8xf32> -> tensor<?x8xf32>
// CHECK:         return %[[OUT]]
func.func @scatter_dynamic(%dest: tensor<?x8xf32>, %idx: tensor<?x1xsi32>, %upd: tensor<?x1x8xf32>) -> tensor<?x8xf32> {
  %out = nv_tensor_ir.scatter %dest[%idx], %upd dims = [0] : tensor<?x8xf32>, tensor<?x1xsi32>, tensor<?x1x8xf32> -> tensor<?x8xf32>
  return %out : tensor<?x8xf32>
}

// CHECK-LABEL: func.func @scatter_mul_min_max
// CHECK-SAME:    (%[[DEST:.+]]: tensor<8xsi32>, %[[IDX:.+]]: tensor<4x1xsi32>, %[[UPD:.+]]: tensor<4x1xsi32>)
// CHECK:         %[[MUL:.+]] = nv_tensor_ir.scatter %[[DEST]][%[[IDX]]], %[[UPD]] dims = [0] combiner = mul : tensor<8xsi32>, tensor<4x1xsi32>, tensor<4x1xsi32> -> tensor<8xsi32>
// CHECK:         %[[MIN:.+]] = nv_tensor_ir.scatter %[[MUL]][%[[IDX]]], %[[UPD]] dims = [0] combiner = min : tensor<8xsi32>, tensor<4x1xsi32>, tensor<4x1xsi32> -> tensor<8xsi32>
// CHECK:         %[[MAX:.+]] = nv_tensor_ir.scatter %[[MIN]][%[[IDX]]], %[[UPD]] dims = [0] combiner = max : tensor<8xsi32>, tensor<4x1xsi32>, tensor<4x1xsi32> -> tensor<8xsi32>
// CHECK:         return %[[MAX]]
func.func @scatter_mul_min_max(%dest: tensor<8xsi32>, %idx: tensor<4x1xsi32>, %upd: tensor<4x1xsi32>) -> tensor<8xsi32> {
  %mul = nv_tensor_ir.scatter %dest[%idx], %upd dims = [0] combiner = mul : tensor<8xsi32>, tensor<4x1xsi32>, tensor<4x1xsi32> -> tensor<8xsi32>
  %min = nv_tensor_ir.scatter %mul[%idx], %upd dims = [0] combiner = min : tensor<8xsi32>, tensor<4x1xsi32>, tensor<4x1xsi32> -> tensor<8xsi32>
  %max = nv_tensor_ir.scatter %min[%idx], %upd dims = [0] combiner = max : tensor<8xsi32>, tensor<4x1xsi32>, tensor<4x1xsi32> -> tensor<8xsi32>
  return %max : tensor<8xsi32>
}

// The windows of batch b are written into batch b of the destination.
// CHECK-LABEL: func.func @scatter_batch
// CHECK-SAME:    (%[[DEST:.+]]: tensor<4x100x32xf32>, %[[IDX:.+]]: tensor<4x8x1xsi32>, %[[UPD:.+]]: tensor<4x8x1x32xf32>)
// CHECK:         %[[OUT:.+]] = nv_tensor_ir.scatter %[[DEST]][%[[IDX]]], %[[UPD]] dims = [1] batch_dims = 1 unique : tensor<4x100x32xf32>, tensor<4x8x1xsi32>, tensor<4x8x1x32xf32> -> tensor<4x100x32xf32>
// CHECK:         return %[[OUT]]
func.func @scatter_batch(%dest: tensor<4x100x32xf32>, %idx: tensor<4x8x1xsi32>, %upd: tensor<4x8x1x32xf32>) -> tensor<4x100x32xf32> {
  %out = nv_tensor_ir.scatter %dest[%idx], %upd dims = [1] batch_dims = 1 unique : tensor<4x100x32xf32>, tensor<4x8x1xsi32>, tensor<4x8x1x32xf32> -> tensor<4x100x32xf32>
  return %out : tensor<4x100x32xf32>
}

// CHECK-LABEL: func.func @scatter_dynamic_batch
// CHECK-SAME:    (%[[DEST:.+]]: tensor<?x?x16xf32>, %[[IDX:.+]]: tensor<?x?x1xsi64>, %[[UPD:.+]]: tensor<?x?x1x16xf32>)
// CHECK:         %[[OUT:.+]] = nv_tensor_ir.scatter %[[DEST]][%[[IDX]]], %[[UPD]] dims = [1] batch_dims = 1 combiner = add : tensor<?x?x16xf32>, tensor<?x?x1xsi64>, tensor<?x?x1x16xf32> -> tensor<?x?x16xf32>
// CHECK:         return %[[OUT]]
func.func @scatter_dynamic_batch(%dest: tensor<?x?x16xf32>, %idx: tensor<?x?x1xsi64>, %upd: tensor<?x?x1x16xf32>) -> tensor<?x?x16xf32> {
  %out = nv_tensor_ir.scatter %dest[%idx], %upd dims = [1] batch_dims = 1 combiner = add : tensor<?x?x16xf32>, tensor<?x?x1xsi64>, tensor<?x?x1x16xf32> -> tensor<?x?x16xf32>
  return %out : tensor<?x?x16xf32>
}

// Several destinations of different element types share the windows.
// CHECK-LABEL: func.func @scatter_several
// CHECK-SAME:    (%[[A:.+]]: tensor<8x4xf32>, %[[B:.+]]: tensor<8x4xsi8>, %[[IDX:.+]]: tensor<2x1xsi32>, %[[UA:.+]]: tensor<2x1x4xf32>, %[[UB:.+]]: tensor<2x1x4xsi8>)
// CHECK:         %[[OUT:.+]]:2 = nv_tensor_ir.scatter (%[[A]], %[[B]])[%[[IDX]]], (%[[UA]], %[[UB]]) dims = [0] combiner = add : (tensor<8x4xf32>, tensor<8x4xsi8>), tensor<2x1xsi32>, (tensor<2x1x4xf32>, tensor<2x1x4xsi8>) -> (tensor<8x4xf32>, tensor<8x4xsi8>)
// CHECK:         return %[[OUT]]#0, %[[OUT]]#1
func.func @scatter_several(%a: tensor<8x4xf32>, %b: tensor<8x4xsi8>, %idx: tensor<2x1xsi32>, %ua: tensor<2x1x4xf32>, %ub: tensor<2x1x4xsi8>) -> (tensor<8x4xf32>, tensor<8x4xsi8>) {
  %out:2 = nv_tensor_ir.scatter (%a, %b)[%idx], (%ua, %ub) dims = [0] combiner = add : (tensor<8x4xf32>, tensor<8x4xsi8>), tensor<2x1xsi32>, (tensor<2x1x4xf32>, tensor<2x1x4xsi8>) -> (tensor<8x4xf32>, tensor<8x4xsi8>)
  return %out#0, %out#1 : tensor<8x4xf32>, tensor<8x4xsi8>
}

// A custom combiner: the body takes the current values, then the updates.
// CHECK-LABEL: func.func @scatter_custom
// CHECK-SAME:    (%[[DEST:.+]]: tensor<8xf32>, %[[IDX:.+]]: tensor<4x1xsi32>, %[[UPD:.+]]: tensor<4x1xf32>)
// CHECK:         %[[OUT:.+]] = nv_tensor_ir.scatter %[[DEST]][%[[IDX]]], %[[UPD]] dims = [0] combiner = custom (%[[CUR:.+]]: f32, %[[NEW:.+]]: f32) {
// CHECK:           %[[SUM:.+]] = arith.addf %[[CUR]], %[[NEW]] : f32
// CHECK:           %[[HALF:.+]] = arith.mulf %[[SUM]], %{{.+}} : f32
// CHECK:           nv_tensor_ir.yield %[[HALF]] : f32
// CHECK:         } : tensor<8xf32>, tensor<4x1xsi32>, tensor<4x1xf32> -> tensor<8xf32>
// CHECK:         return %[[OUT]]
func.func @scatter_custom(%dest: tensor<8xf32>, %idx: tensor<4x1xsi32>, %upd: tensor<4x1xf32>) -> tensor<8xf32> {
  %out = nv_tensor_ir.scatter %dest[%idx], %upd dims = [0] combiner = custom
      (%cur: f32, %new: f32) {
        %half = arith.constant 0.5 : f32
        %sum = arith.addf %cur, %new : f32
        %mean = arith.mulf %sum, %half : f32
        nv_tensor_ir.yield %mean : f32
      } : tensor<8xf32>, tensor<4x1xsi32>, tensor<4x1xf32> -> tensor<8xf32>
  return %out : tensor<8xf32>
}

// A custom combiner of several destinations keeps the largest value and its
// source; integer arguments are signless.
// CHECK-LABEL: func.func @scatter_argmax
// CHECK-SAME:    (%[[VALS:.+]]: tensor<100xf32>, %[[IDS:.+]]: tensor<100xsi32>, %[[IDX:.+]]: tensor<16x1xsi32>, %[[NV:.+]]: tensor<16x1xf32>, %[[NI:.+]]: tensor<16x1xsi32>)
// CHECK:         %[[OUT:.+]]:2 = nv_tensor_ir.scatter (%[[VALS]], %[[IDS]])[%[[IDX]]], (%[[NV]], %[[NI]]) dims = [0] combiner = custom (%[[V:.+]]: f32, %[[I:.+]]: i32, %[[UV:.+]]: f32, %[[UI:.+]]: i32) {
// CHECK:           %[[GT:.+]] = arith.cmpf ogt, %[[UV]], %[[V]] : f32
// CHECK:           %[[MV:.+]] = arith.select %[[GT]], %[[UV]], %[[V]] : f32
// CHECK:           %[[MI:.+]] = arith.select %[[GT]], %[[UI]], %[[I]] : i32
// CHECK:           nv_tensor_ir.yield %[[MV]], %[[MI]] : f32, i32
// CHECK:         } : (tensor<100xf32>, tensor<100xsi32>), tensor<16x1xsi32>, (tensor<16x1xf32>, tensor<16x1xsi32>) -> (tensor<100xf32>, tensor<100xsi32>)
// CHECK:         return %[[OUT]]#0, %[[OUT]]#1
func.func @scatter_argmax(%vals: tensor<100xf32>, %ids: tensor<100xsi32>, %idx: tensor<16x1xsi32>, %nv: tensor<16x1xf32>, %ni: tensor<16x1xsi32>) -> (tensor<100xf32>, tensor<100xsi32>) {
  %out:2 = nv_tensor_ir.scatter (%vals, %ids)[%idx], (%nv, %ni) dims = [0] combiner = custom
      (%v: f32, %i: i32, %uv: f32, %ui: i32) {
        %gt = arith.cmpf ogt, %uv, %v : f32
        %mv = arith.select %gt, %uv, %v : f32
        %mi = arith.select %gt, %ui, %i : i32
        nv_tensor_ir.yield %mv, %mi : f32, i32
      } : (tensor<100xf32>, tensor<100xsi32>), tensor<16x1xsi32>, (tensor<16x1xf32>, tensor<16x1xsi32>) -> (tensor<100xf32>, tensor<100xsi32>)
  return %out#0, %out#1 : tensor<100xf32>, tensor<100xsi32>
}
