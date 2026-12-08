// RUN: tensor_ir-opt -tir-bufferize -test-layout-normalization -verify-diagnostics %s -o /dev/null

// expected-error @below {{normalization requires at least one result}}
nv_tensor_ir.graph @zero_results(%in: tensor<16xf32>) {
  results
}
