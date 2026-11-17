// REQUIRES: tensor-ir-oss
// RUN: tensor_ir-compiler %S/compiler_cli_runtime.mlir --verify --verbose --bytecode-version=compatibility
// RUN: tensor_ir-compiler %S/compiler_cli_runtime.mlir --verify --verbose --bytecode-version=current
// RUN: tensor_ir-compiler %S/compiler_cli_runtime.mlir --verify --verbose --bytecode-version=default
