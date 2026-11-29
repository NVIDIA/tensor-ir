// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/// Source of generated option structs, parsers, bindings, and documentation.
include "tensor_ir/Options/OptionsBase.td"
include "tensor_ir/Options/Enums.td"

def DeviceTargetOptions : ComponentOptions<"DeviceTarget"> {
  let clCategory = "TensorIR Compiler Device Target Options";
  let invocationMember = "deviceTarget";
  let options = [
    // The C API exposes this through the structured compute-capability and
    // portability accessors rather than a generated raw-string accessor.
    StringOption<"kernelTarget", "kernel-target",
                 "Kernel target architecture and portability contract",
                 "\"sm_100f\"", 0>,
    Option<"codegenTarget", "codegen-target", "int32_t",
           "0", "Concrete compute capability used for code generation; zero "
                "derives it from kernel-target",
           1, [RangeTrait<0, 2147483647>]>,
  ];
}

def CudaTileCodegenStrategyOpt
    : EnumOption<"codegenStrategy", "codegen-strategy",
                 CudaTileCodegenStrategyEnum, "LayoutPropagation",
                 "TensorIR-to-CUDA-Tile lowering strategy"> {
  let capiType = "MlirTensorIRCudaTileCodegenStrategy";
}

def CudaTileArtifactKindOpt
    : EnumOption<"artifactKind", "artifact-kind", ArtifactKindEnum, "TileIR",
                 "CUDA Tile device artifact">;

def PersistenceModeOpt
    : EnumOption<"persistenceMode", "persistence-mode", PersistenceModeEnum,
                 "None", "Kernel persistence mode">;

def CompilerBackendOpt : EnumOption<"compilerBackend", "compiler-backend",
                                    CompilerBackendEnum, "Auto",
                                    "Compiler backend">;

def AutoGdcInsertionOpt
    : EnumOption<"autoGdcInsertion", "auto-gdc-insertion", AutoGdcInsertionEnum,
                 "None",
                 "Wait before global memory access so the kernel can be "
                 "launched with Programmatic Dependent Launch (on SM90+, "
                 "requires CUDA Tile bytecode 13.4 or newer; ignored on older "
                 "targets)">;

def CodegenOptions : ComponentOptions<"Codegen"> {
  let clCategory = "TensorIR Codegen Options";
  let invocationMember = "codegen";
  let options = [
      CompilerBackendOpt,
      EnumOption<"hostArch", "host-arch", HostArchEnum, "Native",
                 "Host architecture">,
      EnumOption<"hostOS", "host-os", HostOSEnum, "Linux",
                 "Host operating system. Ignored if 'host-arch=native'.">,
      Option<"ctaCount", "cta-count", "int32_t", "1",
              "Number of cooperative thread arrays", 1, [RangeTrait<1, 8>]>,
      TileShapeOption<"tileSize", "tile-size", "int32_t",
                       "Per-dimension kernel tile sizes ('x' or ',' separated)">,
      StringOption<"cudaToolkitPath", "cuda-toolkit-path",
               "Path to the CUDA toolkit root (replaces the CUDA_ROOT env "
               "variable for compilation)">,
      StringOption<"tileirasPath", "tileiras-path",
               "Path to tileiras executable (overrides CUDA toolkit and PATH lookup)">
  ];
}

def CudaTileOptions : ComponentOptions<"CudaTile"> {
  let clCategory = "TensorIR CUDA Tile Options";
  let invocationMember = "cudaTile";
  let verifyFunction =
      "mlir::nv_tensor_ir::backend::cuda_tile::verifyCudaTileOptions";
  let options = [
       StringOption<
           "bytecodeVersion", "bytecode-version",
           "CUDA Tile bytecode target: default, current, compatibility, or a "
           "dotted version", "\"default\"", /*emitTypedCAPI=*/0>,
       Option<"warpCount", "warp-count", "int32_t", "4",
              "Number of worker warps per CTA", 1, [PositiveTrait<>]>,
       Option<"reductionTileSize", "reduction-tile-size", "int64_t", "128",
              "Tile size for contracting dimensions in layout-propagation "
              "lowering; must be a positive power of two",
              1, [PositiveTrait<>, PowerOfTwoTrait<>]>,
       Option<"maxTileCandidates", "max-tile-candidates", "int32_t", "1",
              "Maximum layout-propagation tile candidates",
              1, [RangeTrait<0, 2147483647>]>,
       Option<"occupancy", "occupancy", "int32_t", "1",
              "Target occupancy (CTAs per SM)", 1, [PositiveTrait<>]>,
       // 0 means "not supplied": a static persistent kernel needs the real SM
       // count of the device it will run on, which only the caller knows.
       Option<"smCount", "sm-count", "int32_t", "0",
              "SM count of the target device, for persistent kernels", 1,
              [RangeTrait<0, 2147483647>]>,
       AutoGdcInsertionOpt,
       FlagOption<"captureAllFunctionArguments",
              "capture-all-function-arguments",
              "Make each layout-propagation kernel take exactly its "
              "entrypoint's arguments, in order, so it can be launched "
              "without the native host code">,
       CudaTileCodegenStrategyOpt, CudaTileArtifactKindOpt, PersistenceModeOpt];
}

def CompilerDebugOptions : ComponentOptions<"CompilerDebug"> {
  let clCategory = "TensorIR Compiler Debug Options";
  let invocationMember = "debug";
  let options = [
    FlagOption<"printIRAfterAll", "print-ir-after-all",
               "Print IR after every pass">,
    StringOption<"printIRTreeDir", "print-ir-tree-dir",
               "Directory to print per-pass IR snapshots">,
    StringOption<"reproducerDir", "reproducer-dir",
               "Directory to write MLIR pass pipeline crash reproducers">,
    FlagOption<"enableTiming", "timing", "Enable timing of compilation">,
    StringOption<"dumpCudaTileIRPath", "dump-ir",
               "Path to dump CUDA Tile IR">,
    StringOption<"dumpTileIRBCPath", "dump-tileir-bc",
               "Path to dump Tile IR bytecode">,
    FlagOption<"printCudaTileIR", "print-cuda-tile-ir",
           "Print CUDA Tile IR">,
  ];
}

def OptimizationRemarkOptions : ComponentOptions<"OptimizationRemark"> {
  let clCategory = "TensorIR Optimization Remark Options";
  let invocationMember = "optimizationRemarks";
  let options = [
    EnumOption<"remarksFilter", "remarks", RemarkCategoryEnum, "None",
               "Enable optimization remarks by category">,
    EnumOption<"remarksPassedFilter", "remarks-passed", RemarkCategoryEnum,
               "Inherit", "Override passed remark category (including none)">,
    EnumOption<"remarksMissedFilter", "remarks-missed", RemarkCategoryEnum,
               "Inherit", "Override missed remark category (including none)">,
    EnumOption<"remarksFailedFilter", "remarks-failed", RemarkCategoryEnum,
               "Inherit", "Override failed remark category (including none)">,
    EnumOption<"remarksAnalysisFilter", "remarks-analysis", RemarkCategoryEnum,
               "Inherit", "Override analysis remark category (including none)">,
    StringOption<"remarksOutputFile", "remarks-output-file",
                 "Remark YAML destination; empty uses stderr, - uses stdout">
  ];
}

def LayoutPropagationPipelineOptions : PipelineOptions<[
    PipelineOption<DeviceTargetOptions, "kernelTarget", "\"sm_100f\"">,
    PipelineOption<CodegenOptions, "tileSize">,
    PipelineOption<CudaTileOptions, "bytecodeVersion">,
    PipelineOption<CudaTileOptions, "reductionTileSize">,
    PipelineOption<CudaTileOptions, "persistenceMode">,
    PipelineOption<CudaTileOptions, "smCount">,
    PipelineOption<CudaTileOptions, "occupancy">
]>;

/// The Python `CompileOptions` properties and the enums they take.
def : PythonEnum<CudaTileCodegenStrategyEnum, "CodegenStrategy">;
def : PythonEnum<ArtifactKindEnum, "CudaTileArtifactKind">;
def : PythonEnum<RemarkCategoryEnum, "RemarkCategory", /*upperCase=*/1>;
def : PythonEnum<AutoGdcInsertionEnum, "AutoGdcInsertion", /*upperCase=*/1>;
def : PythonEnum<HostArchEnum, "HostArch">;
def : PythonEnum<HostOSEnum, "HostOS">;
def : PythonEnum<PersistenceModeEnum, "PersistenceMode", /*upperCase=*/1>;

def : PythonOption<CodegenOptions, "ctaCount">;
def : PythonOption<CodegenOptions, "hostArch">;
def : PythonOption<CodegenOptions, "hostOS">;
def : PythonOption<CodegenOptions, "cudaToolkitPath">;
def : PythonOption<CodegenOptions, "tileirasPath">;
def : PythonOption<CudaTileOptions, "warpCount">;
def : PythonOption<CudaTileOptions, "reductionTileSize">;
def : PythonOption<CudaTileOptions, "maxTileCandidates">;
def : PythonOption<CudaTileOptions, "occupancy">;
def : PythonOption<CudaTileOptions, "smCount">;
def : PythonOption<CudaTileOptions, "autoGdcInsertion">;
def : PythonOption<CudaTileOptions, "codegenStrategy">;
def : PythonOption<CudaTileOptions, "artifactKind">;
def : PythonOption<CudaTileOptions, "persistenceMode">;
def : PythonOption<CompilerDebugOptions, "printIRAfterAll">;
def : PythonOption<CompilerDebugOptions, "printIRTreeDir">;
def : PythonOption<CompilerDebugOptions, "reproducerDir">;
def : PythonOption<CompilerDebugOptions, "enableTiming", "enable_timing">;
def : PythonOption<CompilerDebugOptions, "dumpCudaTileIRPath",
                   "dump_cuda_tile_ir_path">;
def : PythonOption<CompilerDebugOptions, "dumpTileIRBCPath",
                   "dump_tileir_bc_path">;
def : PythonOption<CompilerDebugOptions, "printCudaTileIR">;
def : PythonOption<OptimizationRemarkOptions, "remarksFilter">;
def : PythonOption<OptimizationRemarkOptions, "remarksPassedFilter">;
def : PythonOption<OptimizationRemarkOptions, "remarksMissedFilter">;
def : PythonOption<OptimizationRemarkOptions, "remarksFailedFilter">;
def : PythonOption<OptimizationRemarkOptions, "remarksAnalysisFilter">;
def : PythonOption<OptimizationRemarkOptions, "remarksOutputFile">;
