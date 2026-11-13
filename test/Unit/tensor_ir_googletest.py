# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""GoogleTest lit format for the TensorIR unit test suite.

Lit pickles the test format into its worker processes, so the class lives in
an importable module rather than in lit.cfg.py.
"""

import os

import lit.formats


class TensorIRGoogleTest(lit.formats.GoogleTest):
    """Runs only the GoogleTest binaries that the configured build defines.

    The build tree keeps executables whose sources were removed or renamed;
    lit would otherwise discover and run them as part of this suite.
    """

    def __init__(self, known_tests, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.known_tests = set(known_tests)

    def _is_known(self, path):
        name = os.path.basename(path)
        if name.endswith(".exe"):
            name = name[: -len(".exe")]
        return name in self.known_tests

    def get_num_tests(self, path, litConfig, localConfig):
        if not self._is_known(path):
            return 0
        return super().get_num_tests(path, litConfig, localConfig)

    def getTestsInDirectory(self, testSuite, path_in_suite, litConfig, localConfig):
        for test in super().getTestsInDirectory(
            testSuite, path_in_suite, litConfig, localConfig
        ):
            if self._is_known(test.file_path):
                yield test
