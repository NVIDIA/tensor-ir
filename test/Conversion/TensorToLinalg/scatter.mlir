// RUN: tensor_ir-opt %s --split-input-file --mlir-print-local-scope \
// RUN:   --convert-tensor-to-linalg \
// RUN:   | FileCheck %s --implicit-check-not=nv_tensor_ir. --implicit-check-not=unrealized_conversion_cast
// RUN: tensor_ir-opt %s --split-input-file \
// RUN:   --convert-tensor-to-linalg --convert-tensor-to-linalg \
// RUN:   | tensor_ir-opt --split-input-file --mlir-print-local-scope \
// RUN:   | FileCheck %s --implicit-check-not=nv_tensor_ir. --implicit-check-not=unrealized_conversion_cast
// RUN: tensor_ir-opt %s --split-input-file --tir-linalg-pipeline -o /dev/null

// CHECK-LABEL: func.func @scatter_replace_skip(
//  CHECK-SAME:   %[[DEST:.+]]: tensor<8x4xf32>, %[[IDX:.+]]: tensor<2x1xi32>, %[[UPD:.+]]: tensor<2x1x4xf32>
//       CHECK:   %[[C0:.+]] = arith.constant 0 : index
//       CHECK:   %[[C1:.+]] = arith.constant 1 : index
//       CHECK:   %[[NW:.+]] = arith.constant 2 : index
//       CHECK:   %[[W0:.+]] = arith.constant 1 : index
//       CHECK:   %[[W1:.+]] = arith.constant 4 : index
//       CHECK:   %[[HI:.+]] = arith.constant 7 : index
//       CHECK:   %[[K0:.+]] = arith.constant 0 : index
//       CHECK:   %[[OUT:.+]] = scf.for %[[W:.+]] = %[[C0]] to %[[NW]] step %[[C1]] iter_args(%[[CUR:.+]] = %[[DEST]])
//       CHECK:     %[[RAW:.+]] = tensor.extract %[[IDX]][%[[W]], %[[K0]]] : tensor<2x1xi32>
//       CHECK:     %[[START:.+]] = arith.index_cast %[[RAW]] : i32 to index
//       CHECK:     %[[GE:.+]] = arith.cmpi sge, %[[START]], %[[C0]] : index
//       CHECK:     %[[LE:.+]] = arith.cmpi sle, %[[START]], %[[HI]] : index
//       CHECK:     %[[INB:.+]] = arith.andi %[[GE]], %[[LE]] : i1
//       CHECK:     %[[IF:.+]] = scf.if %[[INB]] -> (tensor<8x4xf32>)
//       CHECK:       %[[L0:.+]] = scf.for %[[I0:.+]] = %[[C0]] to %[[W0]] step %[[C1]] iter_args(%[[D0:.+]] = %[[CUR]])
//       CHECK:         %[[L1:.+]] = scf.for %[[I1:.+]] = %[[C0]] to %[[W1]] step %[[C1]] iter_args(%[[D1:.+]] = %[[D0]])
//       CHECK:           %[[ROW:.+]] = arith.addi %[[START]], %[[I0]] : index
//       CHECK:           %[[V:.+]] = tensor.extract %[[UPD]][%[[W]], %[[I0]], %[[I1]]] : tensor<2x1x4xf32>
//       CHECK:           %[[INS:.+]] = tensor.insert %[[V]] into %[[D1]][%[[ROW]], %[[I1]]] : tensor<8x4xf32>
//       CHECK:           scf.yield %[[INS]] : tensor<8x4xf32>
//       CHECK:         scf.yield %[[L1]] : tensor<8x4xf32>
//       CHECK:       scf.yield %[[L0]] : tensor<8x4xf32>
//       CHECK:     } else {
//       CHECK:       scf.yield %[[CUR]] : tensor<8x4xf32>
//       CHECK:     }
//       CHECK:     scf.yield %[[IF]] : tensor<8x4xf32>
//       CHECK:   return %[[OUT]] : tensor<8x4xf32>
nv_tensor_ir.graph @scatter_replace_skip(
    %dest: tensor<8x4xf32>, %idx: tensor<2x1xsi32>, %upd: tensor<2x1x4xf32>) -> tensor<8x4xf32> {
  %out = scatter %dest[%idx], %upd dims = [0]
      : tensor<8x4xf32>, tensor<2x1xsi32>, tensor<2x1x4xf32> -> tensor<8x4xf32>
  results %out : tensor<8x4xf32>
}

// -----

// CHECK-LABEL: func.func @scatter_add_clamp_unsigned(
//  CHECK-SAME:   %[[DEST:.+]]: tensor<8x4xf32>, %[[IDX:.+]]: tensor<3x1xi32>, %[[UPD:.+]]: tensor<3x2x4xf32>
//       CHECK:   %[[C0:.+]] = arith.constant 0 : index
//       CHECK:   %[[C1:.+]] = arith.constant 1 : index
//       CHECK:   %[[NW:.+]] = arith.constant 3 : index
//       CHECK:   %[[W0:.+]] = arith.constant 2 : index
//       CHECK:   %[[W1:.+]] = arith.constant 4 : index
//       CHECK:   %[[HI:.+]] = arith.constant 6 : index
//       CHECK:   %[[K0:.+]] = arith.constant 0 : index
//       CHECK:   %[[OUT:.+]] = scf.for %[[W:.+]] = %[[C0]] to %[[NW]] step %[[C1]] iter_args(%[[CUR:.+]] = %[[DEST]])
//       CHECK:     %[[RAW:.+]] = tensor.extract %[[IDX]][%[[W]], %[[K0]]] : tensor<3x1xi32>
//       CHECK:     %[[CAST:.+]] = arith.index_castui %[[RAW]] : i32 to index
//       CHECK:     %[[START:.+]] = arith.minui %[[CAST]], %[[HI]] : index
//   CHECK-NOT:     scf.if
//       CHECK:     %[[L0:.+]] = scf.for %[[I0:.+]] = %[[C0]] to %[[W0]] step %[[C1]] iter_args(%[[D0:.+]] = %[[CUR]])
//       CHECK:       %[[L1:.+]] = scf.for %[[I1:.+]] = %[[C0]] to %[[W1]] step %[[C1]] iter_args(%[[D1:.+]] = %[[D0]])
//       CHECK:         %[[ROW:.+]] = arith.addi %[[START]], %[[I0]] : index
//       CHECK:         %[[UV:.+]] = tensor.extract %[[UPD]][%[[W]], %[[I0]], %[[I1]]] : tensor<3x2x4xf32>
//       CHECK:         %[[CV:.+]] = tensor.extract %[[D1]][%[[ROW]], %[[I1]]] : tensor<8x4xf32>
//       CHECK:         %[[SUM:.+]] = arith.addf %[[CV]], %[[UV]] : f32
//       CHECK:         %[[INS:.+]] = tensor.insert %[[SUM]] into %[[D1]][%[[ROW]], %[[I1]]] : tensor<8x4xf32>
//       CHECK:         scf.yield %[[INS]] : tensor<8x4xf32>
//       CHECK:       scf.yield %[[L1]] : tensor<8x4xf32>
//       CHECK:     scf.yield %[[L0]] : tensor<8x4xf32>
//       CHECK:   return %[[OUT]] : tensor<8x4xf32>
nv_tensor_ir.graph @scatter_add_clamp_unsigned(
    %dest: tensor<8x4xf32>, %idx: tensor<3x1xui32>, %upd: tensor<3x2x4xf32>) -> tensor<8x4xf32> {
  %out = scatter %dest[%idx], %upd dims = [0] combiner = add mode = clamp
      : tensor<8x4xf32>, tensor<3x1xui32>, tensor<3x2x4xf32> -> tensor<8x4xf32>
  results %out : tensor<8x4xf32>
}

// -----

// CHECK-LABEL: func.func @scatter_min_max_mul_signed_and_unsigned(
//  CHECK-SAME:   %[[DS:.+]]: tensor<8xi32>, %[[DU:.+]]: tensor<8xi32>, %[[IDX:.+]]: tensor<2x1xi32>, %[[US:.+]]: tensor<2x1xi32>, %[[UU:.+]]: tensor<2x1xi32>
//       CHECK:   %[[S0:.+]] = scf.for {{.*}} iter_args(%[[D_MUL:.+]] = %[[DS]])
//       CHECK:     %[[MUL_L:.+]] = scf.for {{.*}} iter_args(%[[D_MUL_IN:.+]] = %[[D_MUL]])
//       CHECK:       %[[MUL_POS:.+]] = arith.addi
//       CHECK:       %[[MUL_U:.+]] = tensor.extract %[[US]]
//       CHECK:       %[[MUL_C:.+]] = tensor.extract %[[D_MUL_IN]][%[[MUL_POS]]] : tensor<8xi32>
//       CHECK:       %[[MUL_R:.+]] = arith.muli %[[MUL_C]], %[[MUL_U]] : i32
//       CHECK:       %[[MUL_INS:.+]] = tensor.insert %[[MUL_R]] into %[[D_MUL_IN]][%[[MUL_POS]]] : tensor<8xi32>
//       CHECK:       scf.yield %[[MUL_INS]] : tensor<8xi32>
//       CHECK:     scf.yield %[[MUL_L]] : tensor<8xi32>
//       CHECK:   %[[S1:.+]] = scf.for {{.*}} iter_args(%[[D_MINS:.+]] = %[[S0]])
//       CHECK:     %[[MINS_L:.+]] = scf.for {{.*}} iter_args(%[[D_MINS_IN:.+]] = %[[D_MINS]])
//       CHECK:       %[[MINS_POS:.+]] = arith.addi
//       CHECK:       %[[MINS_U:.+]] = tensor.extract %[[US]]
//       CHECK:       %[[MINS_C:.+]] = tensor.extract %[[D_MINS_IN]][%[[MINS_POS]]] : tensor<8xi32>
//       CHECK:       %[[MINS_R:.+]] = arith.minsi %[[MINS_C]], %[[MINS_U]] : i32
//       CHECK:       %[[MINS_INS:.+]] = tensor.insert %[[MINS_R]] into %[[D_MINS_IN]][%[[MINS_POS]]] : tensor<8xi32>
//       CHECK:       scf.yield %[[MINS_INS]] : tensor<8xi32>
//       CHECK:     scf.yield %[[MINS_L]] : tensor<8xi32>
//       CHECK:   %[[S2:.+]] = scf.for {{.*}} iter_args(%[[D_MAXS:.+]] = %[[S1]])
//       CHECK:     %[[MAXS_L:.+]] = scf.for {{.*}} iter_args(%[[D_MAXS_IN:.+]] = %[[D_MAXS]])
//       CHECK:       %[[MAXS_POS:.+]] = arith.addi
//       CHECK:       %[[MAXS_U:.+]] = tensor.extract %[[US]]
//       CHECK:       %[[MAXS_C:.+]] = tensor.extract %[[D_MAXS_IN]][%[[MAXS_POS]]] : tensor<8xi32>
//       CHECK:       %[[MAXS_R:.+]] = arith.maxsi %[[MAXS_C]], %[[MAXS_U]] : i32
//       CHECK:       %[[MAXS_INS:.+]] = tensor.insert %[[MAXS_R]] into %[[D_MAXS_IN]][%[[MAXS_POS]]] : tensor<8xi32>
//       CHECK:       scf.yield %[[MAXS_INS]] : tensor<8xi32>
//       CHECK:     scf.yield %[[MAXS_L]] : tensor<8xi32>
//       CHECK:   %[[U0:.+]] = scf.for {{.*}} iter_args(%[[D_MINU:.+]] = %[[DU]])
//       CHECK:     %[[MINU_L:.+]] = scf.for {{.*}} iter_args(%[[D_MINU_IN:.+]] = %[[D_MINU]])
//       CHECK:       %[[MINU_POS:.+]] = arith.addi
//       CHECK:       %[[MINU_U:.+]] = tensor.extract %[[UU]]
//       CHECK:       %[[MINU_C:.+]] = tensor.extract %[[D_MINU_IN]][%[[MINU_POS]]] : tensor<8xi32>
//       CHECK:       %[[MINU_R:.+]] = arith.minui %[[MINU_C]], %[[MINU_U]] : i32
//       CHECK:       %[[MINU_INS:.+]] = tensor.insert %[[MINU_R]] into %[[D_MINU_IN]][%[[MINU_POS]]] : tensor<8xi32>
//       CHECK:       scf.yield %[[MINU_INS]] : tensor<8xi32>
//       CHECK:     scf.yield %[[MINU_L]] : tensor<8xi32>
//       CHECK:   %[[U1:.+]] = scf.for {{.*}} iter_args(%[[D_MAXU:.+]] = %[[U0]])
//       CHECK:     %[[MAXU_L:.+]] = scf.for {{.*}} iter_args(%[[D_MAXU_IN:.+]] = %[[D_MAXU]])
//       CHECK:       %[[MAXU_POS:.+]] = arith.addi
//       CHECK:       %[[MAXU_U:.+]] = tensor.extract %[[UU]]
//       CHECK:       %[[MAXU_C:.+]] = tensor.extract %[[D_MAXU_IN]][%[[MAXU_POS]]] : tensor<8xi32>
//       CHECK:       %[[MAXU_R:.+]] = arith.maxui %[[MAXU_C]], %[[MAXU_U]] : i32
//       CHECK:       %[[MAXU_INS:.+]] = tensor.insert %[[MAXU_R]] into %[[D_MAXU_IN]][%[[MAXU_POS]]] : tensor<8xi32>
//       CHECK:       scf.yield %[[MAXU_INS]] : tensor<8xi32>
//       CHECK:     scf.yield %[[MAXU_L]] : tensor<8xi32>
//       CHECK:   return %[[S2]], %[[U1]] : tensor<8xi32>, tensor<8xi32>
nv_tensor_ir.graph @scatter_min_max_mul_signed_and_unsigned(
    %ds: tensor<8xsi32>, %du: tensor<8xui32>, %idx: tensor<2x1xsi32>,
    %us: tensor<2x1xsi32>, %uu: tensor<2x1xui32>) -> (tensor<8xsi32>, tensor<8xui32>) {
  %s0 = scatter %ds[%idx], %us dims = [0] combiner = mul mode = unchecked
      : tensor<8xsi32>, tensor<2x1xsi32>, tensor<2x1xsi32> -> tensor<8xsi32>
  %s1 = scatter %s0[%idx], %us dims = [0] combiner = min mode = unchecked
      : tensor<8xsi32>, tensor<2x1xsi32>, tensor<2x1xsi32> -> tensor<8xsi32>
  %s2 = scatter %s1[%idx], %us dims = [0] combiner = max mode = unchecked
      : tensor<8xsi32>, tensor<2x1xsi32>, tensor<2x1xsi32> -> tensor<8xsi32>
  %u0 = scatter %du[%idx], %uu dims = [0] combiner = min mode = unchecked
      : tensor<8xui32>, tensor<2x1xsi32>, tensor<2x1xui32> -> tensor<8xui32>
  %u1 = scatter %u0[%idx], %uu dims = [0] combiner = max mode = unchecked
      : tensor<8xui32>, tensor<2x1xsi32>, tensor<2x1xui32> -> tensor<8xui32>
  results %s2, %u1 : tensor<8xsi32>, tensor<8xui32>
}

// -----

// Multi-destination custom combiner with dynamic batch and window counts.
// CHECK-LABEL: func.func @scatter_custom_multi_dest(
//  CHECK-SAME:   %[[VALS:.+]]: tensor<?x16xf32>, %[[IDS:.+]]: tensor<?x16xi32>, %[[IDX:.+]]: tensor<?x?x1xi64>, %[[NV:.+]]: tensor<?x?x1xf32>, %[[NI:.+]]: tensor<?x?x1xi32>
//       CHECK:   %[[C0:.+]] = arith.constant 0 : index
//       CHECK:   %[[C1:.+]] = arith.constant 1 : index
//       CHECK:   %[[AXIS0:.+]] = arith.constant 0 : index
//       CHECK:   %[[BATCH:.+]] = tensor.dim %[[VALS]], %[[AXIS0]] : tensor<?x16xf32>
//       CHECK:   %[[AXIS1:.+]] = arith.constant 1 : index
//       CHECK:   %[[NW:.+]] = tensor.dim %[[IDX]], %[[AXIS1]] : tensor<?x?x1xi64>
//       CHECK:   %[[WEXT:.+]] = arith.constant 1 : index
//       CHECK:   %[[HI:.+]] = arith.constant 15 : index
//       CHECK:   %[[K0:.+]] = arith.constant 0 : index
//       CHECK:   %[[OUT:.+]]:2 = scf.for %[[B:.+]] = %[[C0]] to %[[BATCH]] step %[[C1]] iter_args(%[[BV:.+]] = %[[VALS]], %[[BI:.+]] = %[[IDS]])
//       CHECK:     %[[WL:.+]]:2 = scf.for %[[W:.+]] = %[[C0]] to %[[NW]] step %[[C1]] iter_args(%[[WV:.+]] = %[[BV]], %[[WI:.+]] = %[[BI]])
//       CHECK:       %[[RAW:.+]] = tensor.extract %[[IDX]][%[[B]], %[[W]], %[[K0]]] : tensor<?x?x1xi64>
//       CHECK:       %[[START:.+]] = arith.index_cast %[[RAW]] : i64 to index
//       CHECK:       %[[GE:.+]] = arith.cmpi sge, %[[START]], %[[C0]] : index
//       CHECK:       %[[LE:.+]] = arith.cmpi sle, %[[START]], %[[HI]] : index
//       CHECK:       %[[INB:.+]] = arith.andi %[[GE]], %[[LE]] : i1
//       CHECK:       %[[IF:.+]]:2 = scf.if %[[INB]] -> (tensor<?x16xf32>, tensor<?x16xi32>)
//       CHECK:         %[[IL:.+]]:2 = scf.for %[[OFF:.+]] = %[[C0]] to %[[WEXT]] step %[[C1]] iter_args(%[[DV:.+]] = %[[WV]], %[[DI:.+]] = %[[WI]])
//       CHECK:           %[[COL:.+]] = arith.addi %[[START]], %[[OFF]] : index
//       CHECK:           %[[UV:.+]] = tensor.extract %[[NV]][%[[B]], %[[W]], %[[OFF]]] : tensor<?x?x1xf32>
//       CHECK:           %[[UI:.+]] = tensor.extract %[[NI]][%[[B]], %[[W]], %[[OFF]]] : tensor<?x?x1xi32>
//       CHECK:           %[[CV:.+]] = tensor.extract %[[DV]][%[[B]], %[[COL]]] : tensor<?x16xf32>
//       CHECK:           %[[CI:.+]] = tensor.extract %[[DI]][%[[B]], %[[COL]]] : tensor<?x16xi32>
//       CHECK:           %[[GT:.+]] = arith.cmpf ogt, %[[UV]], %[[CV]] : f32
//       CHECK:           %[[MV:.+]] = arith.select %[[GT]], %[[UV]], %[[CV]] : f32
//       CHECK:           %[[MI:.+]] = arith.select %[[GT]], %[[UI]], %[[CI]] : i32
//       CHECK:           %[[INSV:.+]] = tensor.insert %[[MV]] into %[[DV]][%[[B]], %[[COL]]] : tensor<?x16xf32>
//       CHECK:           %[[INSI:.+]] = tensor.insert %[[MI]] into %[[DI]][%[[B]], %[[COL]]] : tensor<?x16xi32>
//       CHECK:           scf.yield %[[INSV]], %[[INSI]] : tensor<?x16xf32>, tensor<?x16xi32>
//       CHECK:         scf.yield %[[IL]]#0, %[[IL]]#1 : tensor<?x16xf32>, tensor<?x16xi32>
//       CHECK:       } else {
//       CHECK:         scf.yield %[[WV]], %[[WI]] : tensor<?x16xf32>, tensor<?x16xi32>
//       CHECK:       }
//       CHECK:       scf.yield %[[IF]]#0, %[[IF]]#1 : tensor<?x16xf32>, tensor<?x16xi32>
//       CHECK:     scf.yield %[[WL]]#0, %[[WL]]#1 : tensor<?x16xf32>, tensor<?x16xi32>
//       CHECK:   return %[[OUT]]#0, %[[OUT]]#1 : tensor<?x16xf32>, tensor<?x16xi32>
nv_tensor_ir.graph @scatter_custom_multi_dest(
    %vals: tensor<?x16xf32>, %ids: tensor<?x16xsi32>, %idx: tensor<?x?x1xsi64>,
    %nv: tensor<?x?x1xf32>, %ni: tensor<?x?x1xsi32>)
    -> (tensor<?x16xf32>, tensor<?x16xsi32>) {
  %out:2 = scatter (%vals, %ids)[%idx], (%nv, %ni) dims = [1] batch_dims = 1 combiner = custom
      (%v: f32, %i: i32, %uv: f32, %ui: i32) {
        %gt = arith.cmpf ogt, %uv, %v : f32
        %mv = arith.select %gt, %uv, %v : f32
        %mi = arith.select %gt, %ui, %i : i32
        nv_tensor_ir.yield %mv, %mi : f32, i32
      } : (tensor<?x16xf32>, tensor<?x16xsi32>), tensor<?x?x1xsi64>,
          (tensor<?x?x1xf32>, tensor<?x?x1xsi32>)
          -> (tensor<?x16xf32>, tensor<?x16xsi32>)
  results %out#0, %out#1 : tensor<?x16xf32>, tensor<?x16xsi32>
}

// -----

// Statically empty updates return the destinations unchanged.
// CHECK-LABEL: func.func @scatter_empty_updates(
//  CHECK-SAME:   %[[DEST:.+]]: tensor<8x4xf32>, %{{.+}}: tensor<0x1xi32>, %{{.+}}: tensor<0x1x4xf32>
//   CHECK-NOT:   scf.for
//       CHECK:   return %[[DEST]] : tensor<8x4xf32>
nv_tensor_ir.graph @scatter_empty_updates(
    %dest: tensor<8x4xf32>, %idx: tensor<0x1xsi32>, %upd: tensor<0x1x4xf32>) -> tensor<8x4xf32> {
  %out = scatter %dest[%idx], %upd dims = [0]
      : tensor<8x4xf32>, tensor<0x1xsi32>, tensor<0x1x4xf32> -> tensor<8x4xf32>
  results %out : tensor<8x4xf32>
}

// -----

// Custom combiner yielding a value captured from outside its body.
// CHECK-LABEL: func.func @scatter_custom_captured_value(
//  CHECK-SAME:   %[[DEST:.+]]: tensor<8xf32>, %[[IDX:.+]]: tensor<2x1xi32>, %[[UPD:.+]]: tensor<2x1xf32>
//       CHECK:   %[[SENTINEL:.+]] = arith.constant 7.000000e+00 : f32
//       CHECK:   %[[C0:.+]] = arith.constant 0 : index
//       CHECK:   %[[C1:.+]] = arith.constant 1 : index
//       CHECK:   %[[C2:.+]] = arith.constant 2 : index
//       CHECK:   %[[WEXT:.+]] = arith.constant 1 : index
//       CHECK:   %[[K0:.+]] = arith.constant 0 : index
//       CHECK:   %[[OUT:.+]] = scf.for %[[W:.+]] = %[[C0]] to %[[C2]] step %[[C1]] iter_args(%[[CUR:.+]] = %[[DEST]])
//       CHECK:     %[[RAW:.+]] = tensor.extract %[[IDX]][%[[W]], %[[K0]]] : tensor<2x1xi32>
//       CHECK:     %[[START:.+]] = arith.index_cast %[[RAW]] : i32 to index
//       CHECK:     %[[L0:.+]] = scf.for %[[OFF:.+]] = %[[C0]] to %[[WEXT]] step %[[C1]] iter_args(%[[D0:.+]] = %[[CUR]])
//       CHECK:       %[[POS:.+]] = arith.addi %[[START]], %[[OFF]] : index
//       CHECK:       %[[INS:.+]] = tensor.insert %[[SENTINEL]] into %[[D0]][%[[POS]]] : tensor<8xf32>
//       CHECK:       scf.yield %[[INS]] : tensor<8xf32>
//       CHECK:     scf.yield %[[L0]] : tensor<8xf32>
//       CHECK:   return %[[OUT]] : tensor<8xf32>
nv_tensor_ir.graph @scatter_custom_captured_value(
    %dest: tensor<8xf32>, %idx: tensor<2x1xsi32>, %upd: tensor<2x1xf32>) -> tensor<8xf32> {
  %sentinel = arith.constant 7.0 : f32
  %out = scatter %dest[%idx], %upd dims = [0] combiner = custom mode = unchecked
      (%cur: f32, %u: f32) {
        nv_tensor_ir.yield %sentinel : f32
      } : tensor<8xf32>, tensor<2x1xsi32>, tensor<2x1xf32> -> tensor<8xf32>
  results %out : tensor<8xf32>
}
