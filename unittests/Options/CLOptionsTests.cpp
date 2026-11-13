// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Options/Options.h"

#include "llvm/Support/CommandLine.h"

#include "gtest/gtest.h"

using namespace mlir::nv_tensor_ir;

TEST(DeviceTargetCLOptions, AppliesOnlyExplicitTarget) {
  registerDeviceTargetCLOptions();

  const char *defaultArgv[] = {"options-test"};
  ASSERT_TRUE(llvm::cl::ParseCommandLineOptions(/*argc=*/1, defaultArgv));
  DeviceTargetOptions target;
  target.kernelTarget.clear();
  applyDeviceTargetOptionsFromCL(target);
  EXPECT_TRUE(target.kernelTarget.empty());

  llvm::cl::ResetAllOptionOccurrences();
  const char *explicitArgv[] = {"options-test", "--kernel-target=sm_90a"};
  ASSERT_TRUE(llvm::cl::ParseCommandLineOptions(/*argc=*/2, explicitArgv));
  applyDeviceTargetOptionsFromCL(target);
  EXPECT_EQ(target.kernelTarget, "sm_90a");
  llvm::cl::ResetAllOptionOccurrences();
}
