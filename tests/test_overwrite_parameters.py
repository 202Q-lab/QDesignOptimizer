"""Test that updated design variables are written to the file which they were loaded from."""

import json

import pytest

from qdesignoptimizer.design_analysis import DesignAnalysis
from qdesignoptimizer.utils.chip_generation import ChipType, create_chip_base


@pytest.mark.parametrize(
    "loaded, updated",
    [
        ("my_variables.json", "my_variables.json"),
        ("design_variables.json", "design_variables.json"),
        (None, "design_variables.json"),
    ],
)
def test_updates_the_loaded_file(tmp_path, monkeypatch, loaded, updated):
    monkeypatch.chdir(tmp_path)
    names = ["my_variables.json", "design_variables.json"]
    for name in names:
        (tmp_path / name).write_text(json.dumps({"length": "1mm"}))
    (tmp_path / "result_design_variables.json").write_text(
        json.dumps({"length": "2mm", "not_in_the_file": "3mm"})
    )
    chip_type = ChipType("silicon", "1mm", "1mm", "1mm")
    design, _ = create_chip_base(
        "chip", chip_type, open_gui=False, design_variables_file=loaded
    )
    analysis = object.__new__(DesignAnalysis)  # without connecting to Ansys
    analysis.design = design
    analysis.save_path = "result"

    analysis.overwrite_parameters()

    for name in names:
        expected = {"length": "2mm" if name == updated else "1mm"}
        assert json.loads((tmp_path / name).read_text()) == expected
