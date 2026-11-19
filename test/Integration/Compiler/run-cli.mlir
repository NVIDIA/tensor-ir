// RUN: split-file %s %t

// Success is silent: runs write output only to the files they are given.
// RUN: tensor_ir-compiler %t/add.mlir --run --verify 2>&1 \
// RUN:   | FileCheck %s --allow-empty --check-prefix=SILENT

// Without --kernel-target, --run compiles for the family target of the current
// device, or its portable target before SM100. The report records the
// compilation, the verification, and the benchmark.
// RUN: tensor_ir-compiler %t/add.mlir --run --verify --benchmark=2 --warmup=1 \
// RUN:   --report=- | FileCheck %s --check-prefix=REPORT

// Raw inputs and outputs round-trip through files, and --report-tensors adds
// the tensor data to the report.
// RUN: %PYTHON -c "import struct; open(r'%t.input.0', 'wb').write(struct.pack('<64f', *([1.0] * 64))); open(r'%t.input.1', 'wb').write(struct.pack('<64f', *([2.0] * 64)))"
// RUN: tensor_ir-compiler %t/add.mlir --run --input-prefix=%t.input \
// RUN:   --output-prefix=%t.output
// RUN: %PYTHON -c "import struct; data=struct.unpack('<64f', open(r'%t.output.0', 'rb').read()); assert data == (3.0,) * 64"
// RUN: tensor_ir-compiler %t/add.mlir --run --input-prefix=%t.input --verify \
// RUN:   --report=%t.tensors.json --report-tensors
// RUN: %PYTHON -c "import json; t = json.load(open(r'%t.tensors.json'))['run']['tensors']; \
// RUN:   a = t['inputs'][0]; assert a['name'] == 'arg0' and a['dtype'] == 'FLOAT32'; \
// RUN:   assert a['shape'] == [8, 8] and a['strides'] == [8, 1] and a['data'] == [1.0] * 64; \
// RUN:   assert t['device_outputs'][0]['data'] == [3.0] * 64; \
// RUN:   assert t['reference_outputs'][0]['data'] == [3.0] * 64"
// RUN: %PYTHON -c "open(r'%t.short.0', 'wb').write(b'x')"
// RUN: not tensor_ir-compiler %t/add.mlir --run --input-prefix=%t.short \
// RUN:   --report=%t.short.json 2>&1 | FileCheck %s --check-prefix=BAD-SIZE
// RUN: FileCheck %s --check-prefix=BAD-SIZE-REPORT --input-file=%t.short.json

// A compiled artifact launches without recompiling, and --verify checks it
// against the reference implementation of the input graph. Failed
// verification is an error that writes no artifact, and the report records
// the mismatches.
// RUN: tensor_ir-compiler %t/add.mlir --run -o %t.tir
// RUN: tensor_ir-compiler %t/add.mlir --artifact=%t.tir --run --verify
// RUN: tensor_ir-compiler %t/sub.mlir --run -o %t.sub.tir
// RUN: not tensor_ir-compiler %t/add.mlir --artifact=%t.sub.tir --run --verify \
// RUN:   -o %t.mismatch.tir --report=%t.mismatch.json 2>&1 \
// RUN:   | FileCheck %s --check-prefix=MISMATCH
// RUN: not test -e %t.mismatch.tir
// RUN: FileCheck %s --check-prefix=MISMATCH-REPORT --input-file=%t.mismatch.json
// RUN: tensor_ir-compiler %t/i32.mlir --run -o %t.i32.tir
// RUN: not tensor_ir-compiler %t/add.mlir --artifact=%t.i32.tir --run 2>&1 \
// RUN:   | FileCheck %s --check-prefix=BAD-ARTIFACT

// A strided layout leaves holes between the elements of the 4x4 output, which
// span 31 floats. The device writes only the elements, so the zero-initialized
// holes stay zero.
// RUN: tensor_ir-compiler %t/strided.mlir --run --verify --output-prefix=%t.strided
// RUN: %PYTHON -c "import struct; data = struct.unpack('<31f', open(r'%t.strided.0', 'rb').read()); \
// RUN:   assert all(data[i] == 0 for i in range(1, 31, 2))"

// The reference implementation rejects graphs it cannot interpret.
// RUN: not tensor_ir-compiler %t/compute-type.mlir --run --verify 2>&1 \
// RUN:   | FileCheck %s --check-prefix=COMPUTE-TYPE

// SILENT-NOT: {{.}}

// REPORT:      "kernel_target": "sm_{{[0-9]+f?}}",
// REPORT:      "uses_pdl": false
// REPORT:      "run": {
// REPORT-NEXT:   "benchmark": {
// REPORT-NEXT:     "gpu_time_us_per_iteration": {{[0-9.e+-]*[1-9][0-9.e+-]*}},
// REPORT-NEXT:     "iterations": 2,
// REPORT-NEXT:     "wall_time_us_per_iteration": {{[0-9.e+-]*[1-9][0-9.e+-]*}},
// REPORT-NEXT:     "warmup": 1
// REPORT-NEXT:   },
// REPORT-NEXT:   "verification": {
// REPORT-NEXT:     "outputs": [
// REPORT-NEXT:       {
// REPORT-NEXT:         "elements": 64,
// REPORT-NEXT:         "first_mismatches": [],
// REPORT-NEXT:         "index": 0,
// REPORT-NEXT:         "max_absolute_error": 0,
// REPORT-NEXT:         "max_relative_error": 0,
// REPORT-NEXT:         "mismatches": 0,
// REPORT-NEXT:         "name": "{{.+}}",
// REPORT-NEXT:         "passed": true
// REPORT-NEXT:       }
// REPORT-NEXT:     ],
// REPORT-NEXT:     "passed": true,
// REPORT-NEXT:     "tolerance": 0.01
// REPORT-NEXT:   }
// REPORT-NEXT: }

// BAD-SIZE: add.mlir:{{[0-9]+}}:{{[0-9]+}}: error: input file {{.*}}short.0 has 1 bytes but input tensor 0 needs 256
// BAD-SIZE-REPORT: "error": "input file {{.*}}short.0 has 1 bytes but input tensor 0 needs 256"

// MISMATCH: add.mlir:{{[0-9]+}}:{{[0-9]+}}: error: output 0 does not match the reference result: {{[0-9]+}} of 64 elements differ, max absolute error

// MISMATCH-REPORT:      "artifact": "{{.*}}.sub.tir",
// MISMATCH-REPORT-NOT:  "invocation"
// MISMATCH-REPORT:      "run": {
// MISMATCH-REPORT-NEXT:   "error": "output 0 does not match the reference result: {{.*}}",
// MISMATCH-REPORT-NEXT:   "verification": {
// MISMATCH-REPORT-NEXT:     "outputs": [
// MISMATCH-REPORT-NEXT:       {
// MISMATCH-REPORT-NEXT:         "elements": 64,
// MISMATCH-REPORT-NEXT:         "first_mismatches": [
// MISMATCH-REPORT-NEXT:           {
// MISMATCH-REPORT-NEXT:             "actual": {{.+}},
// MISMATCH-REPORT-NEXT:             "expected": {{.+}},
// MISMATCH-REPORT-NEXT:             "index": {{[0-9]+}}
// MISMATCH-REPORT:            "mismatches": {{[1-9][0-9]*}},
// MISMATCH-REPORT-NEXT:       "name": "{{.+}}",
// MISMATCH-REPORT-NEXT:       "passed": false
// MISMATCH-REPORT:          "passed": false,

// BAD-ARTIFACT: add.mlir:{{[0-9]+}}:{{[0-9]+}}: error: artifact argument 0 does not have the element type of graph tensor arg0

// COMPUTE-TYPE: compute-type.mlir:{{[0-9]+}}:{{[0-9]+}}: error: cannot build the reference graph: failed to create reference node for nv_tensor_ir.reduce: explicit compute_type is not supported by the reference interpreter

//--- add.mlir
nv_tensor_ir.graph @run_cli(
  %a: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>},
  %b: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
) -> (tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
  %result = add %a, %b : tensor<8x8xf32>
  results %result : tensor<8x8xf32>
}

//--- sub.mlir
nv_tensor_ir.graph @run_cli(
  %a: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>},
  %b: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
) -> (tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
  %result = sub %a, %b : tensor<8x8xf32>
  results %result : tensor<8x8xf32>
}

//--- i32.mlir
nv_tensor_ir.graph @run_cli(
  %a: tensor<8x8xsi32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>},
  %b: tensor<8x8xsi32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}
) -> (tensor<8x8xsi32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>}) {
  %result = add %a, %b : tensor<8x8xsi32>
  results %result : tensor<8x8xsi32>
}

//--- strided.mlir
nv_tensor_ir.graph @strided(
  %input: tensor<4x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 2]>}
) -> (tensor<4x4xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 2]>}) {
  results %input : tensor<4x4xf32>
}

//--- compute-type.mlir
nv_tensor_ir.graph @explicit_compute_type(
    %x: tensor<8x8xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [8, 1]>})
    -> (tensor<8x1xf32> {nv_tensor_ir.mem_layout = #nv_tensor_ir.mem_layout<strides = [1, 1]>}) {
  %r = reduce(%x) <dimensions = [1], reduction_mode = <add>, compute_type = f64>
      : tensor<8x8xf32> -> tensor<8x1xf32>
  results %r : tensor<8x1xf32>
}
