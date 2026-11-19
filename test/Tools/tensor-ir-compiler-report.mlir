// The compiler writes only the requested outputs: the artifact to -o and the
// JSON report to --report.
// RUN: tensor_ir-compiler %s 2>&1 | FileCheck %s --allow-empty --check-prefix=SILENT
// RUN: tensor_ir-compiler %s -o %t.tir 2>&1 \
// RUN:   | FileCheck %s --allow-empty --check-prefix=SILENT
// RUN: test -s %t.tir

// The input is read from stdin when no file is given.
// RUN: tensor_ir-compiler --report=- < %s | FileCheck %s --check-prefix=REPORT
// RUN: tensor_ir-compiler %s --capture-all-function-arguments --report=- \
// RUN:   | FileCheck %s --check-prefix=REPORT
// RUN: tensor_ir-compiler %s --kernel-target=sm_90 --report=- \
// RUN:   | FileCheck %s --check-prefix=SM90
// RUN: tensor_ir-compiler %s --kernel-target=sm_100a --report=- \
// RUN:   | FileCheck %s --check-prefix=SM100A

// A loaded artifact is described by its path instead of the invocation.
// RUN: tensor_ir-compiler %s --artifact=%t.tir --report=- \
// RUN:   | FileCheck %s --check-prefix=LOADED

// Truncated and invalid artifacts are rejected.
// RUN: head -c 100 %t.tir > %t.truncated.tir
// RUN: not tensor_ir-compiler %s --artifact=%t.truncated.tir 2>&1 \
// RUN:   | FileCheck %s --check-prefix=CORRUPT
// RUN: echo "not an artifact" > %t.invalid.tir
// RUN: not tensor_ir-compiler %s --artifact=%t.invalid.tir 2>&1 \
// RUN:   | FileCheck %s --check-prefix=CORRUPT

// RUN: not tensor_ir-compiler %s.missing 2>&1 \
// RUN:   | FileCheck %s --check-prefix=MISSING
// RUN: echo "module {" | not tensor_ir-compiler -o %t.bad.tir 2>&1 \
// RUN:   | FileCheck %s --check-prefix=FAILED
// RUN: not test -e %t.bad.tir

// SILENT-NOT: {{.}}

// REPORT:      "compilation": {
// REPORT-NEXT:   "device_image": "cuda_tile_bytecode",
// REPORT-NEXT:   "invocation": "kernel-target=sm_100f {{.*}}",
// REPORT-NEXT:   "kernel_target": "sm_100f",
// REPORT-NEXT:   "kernels": [
// REPORT-NEXT:     {
// REPORT-NEXT:       "name": "report",
// REPORT-NEXT:       "static_grid": [
// REPORT-NEXT:         {{[1-9][0-9]*}},
// REPORT-NEXT:         1,
// REPORT-NEXT:         1
// REPORT-NEXT:       ],
// REPORT-NEXT:       "uses_pdl": false
// REPORT-NEXT:     }
// REPORT-NEXT:   ],
// REPORT-NEXT:   "module_name": "{{.+}}"
// REPORT-NEXT: }

// SM90: "kernel_target": "sm_90"
// SM100A: "kernel_target": "sm_100a"

// LOADED: "artifact": "{{.*}}.tir",
// LOADED-NOT: "invocation"
// LOADED: "kernel_target": "sm_100f",
// LOADED: "module_name": "{{.+}}"

// CORRUPT: tensor-ir-compiler-report.mlir:{{[0-9]+}}:3: error: serialized artifact is not a valid FlatBuffer

// MISSING: error: cannot open input file '{{.*}}tensor-ir-compiler-report.mlir.missing'
// FAILED: <stdin>:1:9: error: expected operation name in quotes

module {
  nv_tensor_ir.graph @report(%a: tensor<8xf32>) -> tensor<8xf32> {
    %result = add %a, %a : tensor<8xf32>
    results %result : tensor<8xf32>
  }
}
