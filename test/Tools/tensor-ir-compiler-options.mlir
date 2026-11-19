// RUN: split-file %s %t

// RUN: tensor_ir-compiler --help | FileCheck %s --check-prefix=HELP \
// RUN:   --implicit-check-not=TENSOR_IR_ --implicit-check-not=--enable-gvn-hoist

// HELP-LABEL: OVERVIEW: TensorIR compiler
// HELP: TensorIR Compiler Tool Options:
// HELP: TensorIR Compiler Tool Run Options (require --run):

// Invalid option values and combinations are rejected before the input is
// compiled or a GPU is used.
// RUN: not tensor_ir-compiler %t/options.mlir --verify 2>&1 \
// RUN:   | FileCheck %s --check-prefix=RUNLESS
// RUN: not tensor_ir-compiler %t/options.mlir --run --report-tensors 2>&1 \
// RUN:   | FileCheck %s --check-prefix=NO-REPORT
// RUN: not tensor_ir-compiler %t/options.mlir --run --warmup=1 2>&1 \
// RUN:   | FileCheck %s --check-prefix=NO-BENCHMARK
// RUN: not tensor_ir-compiler %t/options.mlir --run --benchmark=0 2>&1 \
// RUN:   | FileCheck %s --check-prefix=BAD-BENCHMARK
// RUN: not tensor_ir-compiler %t/options.mlir --run --verify --tolerance=-1 2>&1 \
// RUN:   | FileCheck %s --check-prefix=BAD-TOLERANCE
// RUN: not tensor_ir-compiler %t/options.mlir --run --tolerance=0.1 2>&1 \
// RUN:   | FileCheck %s --check-prefix=NO-VERIFY
// RUN: not tensor_ir-compiler %t/options.mlir --run --input-prefix=%t --seed=1 2>&1 \
// RUN:   | FileCheck %s --check-prefix=SEED-WITH-INPUTS
// RUN: not tensor_ir-compiler %t/options.mlir --run --dynamic-dims=16,abc 2>&1 \
// RUN:   | FileCheck %s --check-prefix=BAD-DIMS
// RUN: not tensor_ir-compiler %t/options.mlir --run --dynamic-strides=8,xyz 2>&1 \
// RUN:   | FileCheck %s --check-prefix=BAD-STRIDES
// RUN: not tensor_ir-compiler %t/options.mlir --kernel-target=90 2>&1 \
// RUN:   | FileCheck %s --check-prefix=BARE-TARGET
// RUN: not tensor_ir-compiler %t/options.mlir --kernel-target=invalid 2>&1 \
// RUN:   | FileCheck %s --check-prefix=MALFORMED-TARGET
// RUN: not tensor_ir-compiler %t/options.mlir --kernel-target=sm_999 2>&1 \
// RUN:   | FileCheck %s --check-prefix=BAD-TARGET
// RUN: not tensor_ir-compiler %t/options.mlir --artifact=%t.tir --tile-size=8 \
// RUN:   --kernel-target=sm_90 2>&1 | FileCheck %s --check-prefix=ARTIFACT-OPTIONS
// RUN: not tensor_ir-compiler %t/options.mlir -o - --report=- 2>&1 \
// RUN:   | FileCheck %s --check-prefix=SHARED-STDOUT
// RUN: not tensor_ir-compiler %t/options.mlir --report=- --remarks=all \
// RUN:   --remarks-output-file=- 2>&1 | FileCheck %s --check-prefix=SHARED-REMARKS
// RUN: not tensor_ir-compiler %t/options.mlir --dump-ir=- --dump-tileir-bc=- 2>&1 \
// RUN:   | FileCheck %s --check-prefix=SHARED-DUMPS
// RUN: not tensor_ir-compiler %t/options.mlir --split-input-file -o %t.tir --report=- 2>&1 \
// RUN:   | FileCheck %s --check-prefix=SPLIT-ARTIFACT
// RUN: not tensor_ir-compiler %t/options.mlir --output-type=mlir --run --report=- \
// RUN:   --dump-ir=%t.cuda.mlir 2>&1 | FileCheck %s --check-prefix=MLIR-ARTIFACT
// RUN: not tensor_ir-compiler %t/options.mlir --output-type=mlir --remarks=all \
// RUN:   --remarks-output-file=%t.yaml 2>&1 | FileCheck %s --check-prefix=MLIR-REMARKS
// RUN: not tensor_ir-compiler %t/options.mlir --tile-size=8xy 2>&1 \
// RUN:   | FileCheck %s --check-prefix=BAD-TILE
// RUN: not tensor_ir-compiler %t/options.mlir --tile-size=8x4,2 2>&1 \
// RUN:   | FileCheck %s --check-prefix=BAD-MIXED-TILE
// RUN: not tensor_ir-compiler %t/options.mlir --auto-gdc-insertion=bogus 2>&1 \
// RUN:   | FileCheck %s --check-prefix=BAD-AUTO-GDC
// RUN: not tensor_ir-compiler %t/options.mlir --cta-count=0 2>&1 \
// RUN:   | FileCheck %s --check-prefix=LOW-CTA-COUNT
// RUN: not tensor_ir-compiler %t/options.mlir --cta-count=9 2>&1 \
// RUN:   | FileCheck %s --check-prefix=HIGH-CTA-COUNT
// RUN: not tensor_ir-compiler %t/options.mlir --warp-count=0 2>&1 \
// RUN:   | FileCheck %s --check-prefix=BAD-WARP-COUNT
// RUN: not tensor_ir-compiler %t/options.mlir --occupancy=0 2>&1 \
// RUN:   | FileCheck %s --check-prefix=BAD-OCCUPANCY

// RUNLESS: error: --verify requires --run
// NO-REPORT: error: --report-tensors requires --report
// NO-BENCHMARK: error: --warmup requires --benchmark
// BAD-BENCHMARK: error: --benchmark must be greater than 0
// BAD-TOLERANCE: error: --tolerance must be non-negative
// NO-VERIFY: error: --tolerance requires --verify
// SEED-WITH-INPUTS: error: --seed cannot be used with --input-prefix
// BAD-DIMS: for the --dynamic-dims option: 'abc' value invalid
// BAD-STRIDES: for the --dynamic-strides option: 'xyz' value invalid
// BARE-TARGET: error: invalid or unsupported --kernel-target value '90'
// MALFORMED-TARGET: error: invalid or unsupported --kernel-target value 'invalid'
// BAD-TARGET: error: invalid or unsupported --kernel-target value 'sm_999'
// ARTIFACT-OPTIONS: error: --kernel-target, --tile-size cannot be used with --artifact
// SHARED-STDOUT: error: -o and --report cannot share stdout
// SHARED-REMARKS: error: --report and --remarks-output-file cannot share stdout
// SHARED-DUMPS: error: --dump-ir and --dump-tileir-bc cannot share stdout
// SPLIT-ARTIFACT: error: -o, --report cannot be used with --split-input-file unless --output-type=mlir
// MLIR-ARTIFACT: error: --run, --report, --dump-ir cannot be used with --output-type=mlir
// MLIR-REMARKS: error: --remarks, --remarks-output-file cannot be used with --output-type=mlir
// BAD-TILE: --tile-size: cannot parse
// BAD-MIXED-TILE: use either 'x' or ',' as the separator
// BAD-AUTO-GDC: for the --auto-gdc-insertion option: Cannot find option named 'bogus'
// LOW-CTA-COUNT: error: cta-count: must be in [1, 8] (got 0)
// HIGH-CTA-COUNT: error: cta-count: must be in [1, 8] (got 9)
// BAD-WARP-COUNT: error: warp-count: must be > 0 (got 0)
// BAD-OCCUPANCY: error: occupancy: must be > 0 (got 0)

// The report records the options that configured the compilation.
// RUN: tensor_ir-compiler %t/options.mlir --auto-gdc-insertion=conservative \
// RUN:   --bytecode-version=current --report=- \
// RUN:   | FileCheck %s --check-prefix=AUTO-GDC
// RUN: tensor_ir-compiler %t/options.mlir --bytecode-version=13.3.3 \
// RUN:   --codegen-strategy=affine-map --tile-size=4,4 \
// RUN:   --dump-tileir-bc=%t.bc --report=- | FileCheck %s --check-prefix=AFFINE
// RUN: test -s %t.bc
// RUN: tensor_ir-compiler %t/static-persistence.mlir --kernel-target=sm_100a \
// RUN:   --persistence-mode=static --sm-count=148 --occupancy=2 \
// RUN:   --tile-size=1x128 --report=- \
// RUN:   | FileCheck %s --check-prefix=STATIC-PERSISTENCE
// RUN: env TIR_OVERRIDE_OPTIONS=#tile-size \
// RUN:   tensor_ir-compiler %t/options.mlir --tile-size=4x4 --report=- \
// RUN:   | FileCheck %s --check-prefix=OVERRIDE

// AUTO-GDC: "invocation": "{{.*}} auto-gdc-insertion=conservative {{.*}}"
// AUTO-GDC: "uses_pdl": true
// AFFINE: "invocation": "{{.*}} tile-size=4x4 {{.*}} bytecode-version=13.3.3 {{.*}} codegen-strategy=affine-map {{.*}}"
// STATIC-PERSISTENCE: "invocation": "{{.*}} occupancy=2 sm-count=148 {{.*}} persistence-mode=static {{.*}}"
// STATIC-PERSISTENCE: "kernel_target": "sm_100a"
// OVERRIDE: "invocation": "{{.*}} tile-size= {{.*}}"

// Affine-map lowering selects tile sizes when none are given, also for a graph
// without results.
// RUN: tensor_ir-compiler %t/options.mlir --codegen-strategy=affine-map
// RUN: tensor_ir-compiler %t/no-results.mlir --codegen-strategy=affine-map

//--- options.mlir
module {
  nv_tensor_ir.graph @compiler_options(
    %a: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>},
    %b: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
  ) -> (tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
    %result = add %a, %b : tensor<8x8xf32>
    results %result : tensor<8x8xf32>
  }
}

//--- static-persistence.mlir
nv_tensor_ir.graph @static_persistence(
    %a: tensor<?x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [32, 1]>},
    %b: tensor<?x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [32, 1]>})
    -> (tensor<?x32xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [32, 1]>}) {
  %result = add %a, %b : tensor<?x32xf32>
  results %result : tensor<?x32xf32>
}

//--- no-results.mlir
nv_tensor_ir.graph @no_results(
    %a: tensor<8x8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [128, 16, 1]>},
    %b: tensor<8x8x16xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [128, 16, 1]>}) {
  results
}
