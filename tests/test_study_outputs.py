"""What a DesignAnalysis keeps of each simulation of its MiniStudy, in one
folder for each (``study_outputs``): which simulation a folder is, its
numbers beside its pictures, a note for a file not saved, and numbers
that a second DesignAnalysis of the same study does not write over."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import yaml

from qdesignoptimizer import study_outputs
from qdesignoptimizer.design_analysis import DesignAnalysis
from qdesignoptimizer.orchestrator.backends import qdo_preview, qdo_record


class _Study:
    """A chained study: settings, a callable, and a result still None."""

    def __init__(self):
        self.qiskit_component_names = ["resonator_1", "tee"]
        self.open_pins = [("resonator_1", "end")]
        self.nbr_passes = 8
        self.percent_error = 0.5
        self.render_qiskit_metal = print
        self.kappa = None
        self._private = 1
        self.thing = object()


def test_a_folder_says_which_simulation_it_is(tmp_path):
    study_outputs.write_study(
        str(tmp_path / "capacitance" / "2"), "capacitance", _Study(), 2
    )
    data = yaml.safe_load((tmp_path / "capacitance" / "2" / "study.yaml").read_text())
    assert data["simulation"] == "capacitance" and data["number"] == 2
    assert data["class"].endswith("_Study")
    assert data["runs"] is True and "why_not" not in data
    # Plain settings only: no callable, no result still None, no object.
    assert data["settings"] == {
        "nbr_passes": 8,
        "open_pins": [["resonator_1", "end"]],
        "percent_error": 0.5,
        "qiskit_component_names": ["resonator_1", "tee"],
    }


def test_a_simulation_not_run_says_why(tmp_path):
    study_outputs.write_study(
        str(tmp_path / "scattering" / "1"),
        "scattering",
        _Study(),
        1,
        why_not="no eigenmode",
    )
    data = yaml.safe_load((tmp_path / "scattering" / "1" / "study.yaml").read_text())
    assert data["runs"] is False and data["why_not"] == "no eigenmode"


def test_a_file_not_saved_is_noted(tmp_path):
    there = tmp_path / "model_2.png"
    there.write_bytes(b"png")
    study_outputs.note_missing([str(there), str(tmp_path / "passes_2.svg"), None], 2)
    assert (tmp_path / "notes.txt").read_text() == (
        "iteration 2: passes_2.svg was not saved; study.log says why\n"
    )


def test_the_numbers_of_a_capacitance_study(tmp_path):
    study = SimpleNamespace(kappa=1.2e6, t1_limit_due_to_decay_into_charge_line=None)
    assert study_outputs.capacitance_result(study) == {"kappa": 1.2e6}
    path = str(tmp_path / "result_1.json")
    assert study_outputs.write_json(path, {"kappa": 1.2e6}) == path
    assert json.loads(Path(path).read_text()) == {"kappa": 1.2e6}
    assert study_outputs.write_json(str(tmp_path / "x.json"), {}) is None
    table = pd.DataFrame({"a": [1.0]}, index=["a"])
    assert study_outputs.write_table(str(tmp_path / "m.csv"), table)
    assert study_outputs.write_table(str(tmp_path / "n.csv"), None) is None


def _analysis(folder, done=0):
    analysis = object.__new__(DesignAnalysis)
    analysis.optimization_results = [{}] * done
    analysis.output_folder = str(folder)
    return analysis


def test_a_new_analysis_numbers_its_files_past_the_ones_there(tmp_path):
    first = _analysis(tmp_path)
    assert first._output_iteration() == 1
    # Fixed for the iteration: its later files carry the same number.
    Path(first.output_path("eigenmode", "model_1.png")).write_bytes(b"png")
    assert first._output_iteration() == 1
    first.optimization_results = [{}]
    assert first._output_iteration() == 2
    Path(first.output_path("capacitance", "1", "model_2.png")).write_bytes(b"png")
    assert study_outputs.highest_number(str(tmp_path)) == 2
    # Ansys dropped: the project builds a new one, counting from 1 too.
    second = _analysis(tmp_path)
    assert second._output_iteration() == 3
    assert study_outputs.highest_number(None) == 0


def test_every_simulation_of_the_ministudy_gets_its_study_file(tmp_path):
    analysis = _analysis(tmp_path)
    analysis.mini_study = SimpleNamespace(
        modes=["qubit_1"],
        capacitance_matrix_studies=[_Study(), _Study()],
        scattering_parameters_studies=[_Study()],
    )
    analysis._describe_outputs(simulate_eigenmodes=False)
    found = sorted(
        p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("study.yaml")
    )
    assert found == [
        "capacitance/1/study.yaml",
        "capacitance/2/study.yaml",
        "eigenmode/study.yaml",
        "scattering/1/study.yaml",
    ]
    skipped = yaml.safe_load((tmp_path / "scattering" / "1" / "study.yaml").read_text())
    assert skipped["runs"] is False and "eigenmode" in skipped["why_not"]
    eigenmode = yaml.safe_load((tmp_path / "eigenmode" / "study.yaml").read_text())
    assert eigenmode["why_not"] == "run_capacitance_studies_only is set"


def test_the_eigenmode_numbers_go_beside_its_pictures(tmp_path):
    analysis = _analysis(tmp_path)
    analysis.eig_result = pd.DataFrame({"Freq. (GHz)": [4.1, 6.0]})
    analysis._identified_modes = None
    analysis._get_mode_idx_map = lambda: {"qubit_1": 0, "resonator_1": 1}
    chis = pd.DataFrame([[1.0, 2.0], [2.0, 3.0]])
    analysis.cross_kerrs = (chis, pd.DataFrame([[0.9]]))
    analysis.surface_p_ratio = {"dielectric": {0: 0.9, 1: 0.8}}
    analysis._save_eigenmode_tables()
    folder = tmp_path / "eigenmode"
    results = pd.read_csv(folder / "results_1.csv", index_col=0)
    assert list(results["mode"]) == ["qubit_1", "resonator_1"]
    for name in ("chi_1.csv", "participation_1.csv", "surface_participation_1.csv"):
        assert (folder / name).is_file()
    notes = (folder / "notes.txt").read_text().splitlines()
    assert notes[:2] == [
        "iteration 1: model_1.png was not saved; study.log says why",
        "iteration 1: passes_1.svg was not saved; study.log says why",
    ]
    assert any("field_qubit_1_1.png" in line for line in notes)


PNG = base64.b64encode(b"\x89PNG").decode()


def test_each_preview_goes_into_its_simulations_folder(tmp_path):
    written = qdo_record.save_pictures(
        tmp_path,
        [
            {
                "png": PNG,
                "title": "HFSS eigenmode",
                "caption": "c",
                "folder": "eigenmode",
            },
            {"png": PNG, "title": "Q3D", "caption": "d", "folder": "capacitance/2"},
            {"png": PNG, "title": "other", "caption": "e"},
        ],
    )
    assert [Path(p).relative_to(tmp_path).as_posix() for p in written] == [
        "eigenmode/preview.png",
        "capacitance/2/preview.png",
        "pictures/3_other.png",
    ]
    assert (tmp_path / "capacitance" / "2" / "preview.txt").read_text() == "Q3D: d\n"


def test_a_scattering_study_is_drawn_with_its_own_wire_bonds():
    scattering = SimpleNamespace(
        qiskit_component_names=["resonator_1", "tee"],
        component_of_interest="resonator_1",
        hfss_wire_bond_size=4,
        hfss_wire_bond_threshold="200um",
        hfss_wire_bond_offset="0um",
    )
    ministudy = SimpleNamespace(
        modes=["resonator_1"],
        run_capacitance_studies_only=False,
        qiskit_component_names=["resonator_1"],
        capacitance_matrix_studies=[],
        scattering_parameters_studies=[scattering],
    )
    (run,) = qdo_preview.scattering_runs(ministudy)
    assert run["folder"] == "scattering/1" and run["solver"] == "hfss"
    assert run["components"] == ["resonator_1", "tee"]
    assert qdo_preview.bond_settings(None, ministudy, "hfss", scattering)[:3] == (
        4,
        "200um",
        "0um",
    )
    assert [r["folder"] for r in qdo_preview.runs(ministudy)] == ["eigenmode"]
    ministudy.run_capacitance_studies_only = True
    assert qdo_preview.scattering_runs(ministudy) == []
