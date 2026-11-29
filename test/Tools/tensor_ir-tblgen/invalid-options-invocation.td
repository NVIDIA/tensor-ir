// RUN: not tensor_ir-tblgen %s --gen-component-options \
// RUN:   -I %S/../../../include %mlir_include_dirs 2>&1 \
// RUN:   | FileCheck %s

include "tensor_ir/Options/OptionsBase.td"

def FirstOptions : ComponentOptions<"First"> { let invocationMember = "first"; }
// CHECK: error: invocation member 'first' is used by both components 'First' and 'Other'
def OtherOptions : ComponentOptions<"Other"> { let invocationMember = "first"; }
