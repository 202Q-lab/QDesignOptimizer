"""qdesignoptimizer's optimizer core imports without the libraries that only a simulation needs."""

import subprocess
import sys

import pytest

CORE_MODULES = [
    "qdesignoptimizer.anmod_optimizer",
    "qdesignoptimizer.design_analysis_types",
    "qdesignoptimizer.sim_scattering_parameters",
]


@pytest.mark.parametrize("module", CORE_MODULES)
def test_import_without_resonator_tools(module):
    """resonator_tools is only needed to fit a resonator, not to import the optimizer core.

    A fresh interpreter is used, since sys.modules of this one may already hold resonator_tools.
    """
    code = (
        "import sys\n"
        "sys.modules['resonator_tools'] = None  # makes any import of it raise ImportError\n"
        f"import {module}\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
