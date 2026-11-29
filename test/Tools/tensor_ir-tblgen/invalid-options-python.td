// RUN: not tensor_ir-tblgen %s --gen-component-options -DNO_CAPI \
// RUN:   -I %S/../../../include %mlir_include_dirs 2>&1 \
// RUN:   | FileCheck %s --check-prefix=NO_CAPI
// RUN: not tensor_ir-tblgen %s --gen-component-options -DNO_ENUM \
// RUN:   -I %S/../../../include %mlir_include_dirs 2>&1 \
// RUN:   | FileCheck %s --check-prefix=NO_ENUM
// RUN: not tensor_ir-tblgen %s --gen-component-options -DENUM_TYPE \
// RUN:   -I %S/../../../include %mlir_include_dirs 2>&1 \
// RUN:   | FileCheck %s --check-prefix=ENUM_TYPE
// RUN: not tensor_ir-tblgen %s --gen-component-options -DDUPLICATE \
// RUN:   -I %S/../../../include %mlir_include_dirs 2>&1 \
// RUN:   | FileCheck %s --check-prefix=DUPLICATE

include "tensor_ir/Options/OptionsBase.td"

class TestEnumCase<string sym, int val> : I32EnumCase<sym, val> {
  string help = "";
}
def ModeEnum : I32Enum<"Mode", "Mode", [TestEnumCase<"A", 0>]> {
  let cppNamespace = "::mlir::nv_tensor_ir";
  let underlyingType = "int";
}

def OtherMode : EnumOption<"otherMode", "other-mode", ModeEnum, "A",
                           "Other mode"> {
  let capiType = "MlirTensorIROtherMode";
}

def FrontendOptions : ComponentOptions<"Frontend"> {
  let invocationMember = "frontend";
  let options = [
    Option<"level", "level", "int32_t", "0", "Level">,
    ListOption<"sizes", "sizes", "int32_t", "Sizes">,
    EnumOption<"mode", "mode", ModeEnum, "A", "Mode">,
    OtherMode
  ];
}

#ifdef NO_CAPI
// NO_CAPI: error: option 'sizes' has no typed C API accessor
def : PythonOption<FrontendOptions, "sizes">;
#endif

#ifdef NO_ENUM
// NO_ENUM: error: enum of Python option 'mode' has no PythonEnum
def : PythonOption<FrontendOptions, "mode">;
#endif

#ifdef ENUM_TYPE
def : PythonEnum<ModeEnum, "Mode">;
// ENUM_TYPE: error: Python option 'other_mode' has C API enum type 'MlirTensorIROtherMode', but its PythonEnum binds 'MlirTensorIRFrontendMode'
def : PythonOption<FrontendOptions, "otherMode">;
#endif

#ifdef DUPLICATE
def : PythonOption<FrontendOptions, "level">;
// DUPLICATE: error: Python option 'level' is bound more than once
def : PythonOption<FrontendOptions, "level">;
#endif
