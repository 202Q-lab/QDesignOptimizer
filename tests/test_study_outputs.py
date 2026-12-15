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


class _Surface:
    """A setting that is an object of its own."""

    def __init__(self):
        self.interfaces = {"MA": {"thickness": "2nm"}}
        self.sheet_thickness = "200nm"


class _Study:
    """A chained study: settings, a callable, an object, and results."""

    def __init__(self):
        self.qiskit_component_names = ["resonator_1", "tee"]
        self.open_pins = [("resonator_1", "end")]
        self.nbr_passes = 8
        self.percent_error = 0.5
        self.render_qiskit_metal = print
        self.kappa = 1.1e6  # a result of an earlier iteration
        self.capacitance_matrix_fF = [[1.0]]
        self._private = 1
        self.surface_properties = _Surface()
        self.thing = object()


def test_a_folder_says_which_simulation_it_is(tmp_path):
    study_outputs.write_study(
        str(tmp_path / "capacitance" / "2"), "capacitance", _Study(), 2
    )
    data = yaml.safe_load((tmp_path / "capacitance" / "2" / "study.yaml").read_text())
    assert data["simulation"] == "capacitance" and data["number"] == 2
    assert data["class"].endswith("_Study")
    assert data["runs"] is True and "why_not" not in data
    # Every setting, an object as its class and settings; no function it
    # was handed and no result of a solve.
    settings = data["settings"]
    assert settings["surface_properties"] == {
        "class": f"{__name__}._Surface",
        "interfaces": {"MA": {"thickness": "2nm"}},
        "sheet_thickness": "200nm",
    }
    assert settings["thing"].startswith("<object object")
    assert {
        k: v for k, v in settings.items() if k not in ("surface_properties", "thing")
    } == {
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
    assert study_outputs.capacitance_result(study) == {"kappa_Hz": 1.2e6}
    path = str(tmp_path / "result_1.json")
    assert study_outputs.write_json(path, {"kappa": 1.2e6}) == path
    assert json.loads(Path(path).read_text()) == {"kappa": 1.2e6}
    # A study that works out nothing more says so: {}.
    assert study_outputs.write_json(str(tmp_path / "x.json"), {})
    assert json.loads((tmp_path / "x.json").read_text()) == {}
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
    # The chained studies by their folders, their settings only there.
    assert eigenmode["chained"] == {
        "capacitance": ["capacitance/1", "capacitance/2"],
        "scattering": ["scattering/1"],
    }
    assert "capacitance_matrix_studies" not in eigenmode["settings"]


def test_the_eigenmode_numbers_go_beside_its_pictures(tmp_path):
    analysis = _analysis(tmp_path)
    # Mode identification adds a "Mode" column of its own.
    analysis.eig_result = pd.DataFrame(
        {"Freq. (GHz)": [4.1, 6.0], "Mode": ["qubit_1", "resonator_1"]},
        index=pd.MultiIndex.from_tuples(
            [("0", 0), ("0", 1)], names=["variation", "mode"]
        ),
    )
    analysis._identified_modes = None
    analysis._get_mode_idx_map = lambda: {"qubit_1": 0, "resonator_1": 1}
    analysis.jj_setups_to_include_in_epr = {"jj_Q1": {}}
    # As pyEPR gives them: rows by (variation, mode), junctions by number.
    rows = pd.MultiIndex.from_tuples([("0", 0), ("0", 1)])
    chis = pd.DataFrame([[1.0, 2.0], [2.0, 3.0]], index=rows)
    analysis.cross_kerrs = (chis, pd.DataFrame([[0.9], [0.1]], index=rows))
    analysis.surface_p_ratio = {"dielectric": {0: 0.9, 1: 0.8}}
    analysis._save_eigenmode_tables()
    folder = tmp_path / "eigenmode"
    results = pd.read_csv(folder / "results_1.csv", index_col=0)
    assert list(results["mode"]) == ["qubit_1", "resonator_1"]
    assert "Mode" not in results.columns
    # One column of names, beside the eigenmode's number (pyEPR's index
    # is (variation, mode)).
    header = (folder / "results_1.csv").read_text().splitlines()[0]
    assert header == "eigenmode,mode,Freq. (GHz)"
    for name in ("chi_MHz_1.csv", "participation_1.csv", "surface_participation_1.csv"):
        assert (folder / name).is_file()
    # The modes by name, not by eigenmode number.
    chi = pd.read_csv(folder / "chi_MHz_1.csv", index_col=0)
    assert list(chi.index) == ["qubit_1", "resonator_1"]
    assert list(chi.columns) == ["qubit_1", "resonator_1"]
    participation = pd.read_csv(folder / "participation_1.csv", index_col=0)
    assert list(participation.index) == ["qubit_1", "resonator_1"]
    assert list(participation.columns) == ["jj_Q1"]
    surface = pd.read_csv(folder / "surface_participation_1.csv", index_col=0)
    assert list(surface.columns) == ["qubit_1", "resonator_1"]
    notes = (folder / "notes.txt").read_text().splitlines()
    assert notes[:2] == [
        "iteration 1: model_1.png was not saved; study.log says why",
        "iteration 1: passes_1.svg was not saved; study.log says why",
    ]
    assert any("qubit_1_field_1.png" in line for line in notes)
    assert notes[-1] == "iteration 1: done"


def test_an_eigenmode_solve_without_epr_says_so(tmp_path):
    analysis = _analysis(tmp_path)
    analysis.eig_result = pd.DataFrame({"Freq. (GHz)": [6.0]})
    analysis._get_mode_idx_map = lambda: {"resonator_1": 0}
    analysis.cross_kerrs = None
    analysis.surface_p_ratio = None
    analysis._save_eigenmode_tables()
    notes = (tmp_path / "eigenmode" / "notes.txt").read_text()
    assert "no EPR analysis" in notes and "chi_MHz_1.csv" in notes


def test_a_scattering_study_keeps_the_kappa_qdo_used(tmp_path):
    analysis = _analysis(tmp_path)
    study = SimpleNamespace(bandwidth=0.3, counts=2001)
    fit = {"fr": 6.0, "Ql": 6000.0, "Qc": 7000.0, "message": "ok"}
    analysis._save_scattering_result(1, "resonator_1", study, 6.01, fit)
    data = json.loads((tmp_path / "scattering" / "1" / "result_1.json").read_text())
    assert data["kappa_Hz"] == 1e6 and data["center_frequency_GHz"] == 6.01
    assert data["fit"] == {"fr": 6.0, "Ql": 6000.0, "Qc": 7000.0}
    analysis._save_scattering_result(2, "resonator_2", study, 6.5, None)
    data = json.loads((tmp_path / "scattering" / "2" / "result_1.json").read_text())
    assert data["kappa_Hz"] is None and "earlier simulations" in data["why_no_kappa"]
    assert (tmp_path / "scattering" / "2" / "notes.txt").read_text() == (
        "iteration 1: done\n"
    )


def test_mode_names_stay_apart_in_file_names():
    assert study_outputs.file_name("qubit-1") != study_outputs.file_name("qubit_1")
    assert study_outputs.file_name("a b:c/d") == "a_b_c_d"
    # No suffix taken from a name, nothing that breaks a report's link.
    assert study_outputs.file_name("res.1") == "res_1"
    assert study_outputs.file_name("q(1)#%[2]") == "q_1____2_"


def test_an_iteration_cut_short_before_its_first_file_is_not_numbered_again(tmp_path):
    analysis = _analysis(tmp_path)
    study_outputs.note(str(tmp_path / "eigenmode"), "iteration 1: started")
    assert study_outputs.highest_number(str(tmp_path)) == 1
    assert analysis._output_iteration() == 2


def test_study_yaml_stays_as_the_study_began(tmp_path):
    folder = str(tmp_path / "capacitance" / "1")
    study = _Study()
    study_outputs.write_study(folder, "capacitance", study, 1, iteration=1)
    study.nbr_passes = 10
    study_outputs.write_study(folder, "capacitance", study, 1, iteration=4)
    data = yaml.safe_load((tmp_path / "capacitance" / "1" / "study.yaml").read_text())
    assert data["settings"]["nbr_passes"] == 8
    assert (tmp_path / "capacitance" / "1" / "notes.txt").read_text() == (
        "iteration 4: not as study.yaml says: nbr_passes: 8 -> 10\n"
    )
    # The same settings again: nothing to note.
    study.nbr_passes = 8
    study_outputs.write_study(folder, "capacitance", study, 1, iteration=5)
    assert (
        "iteration 5" not in (tmp_path / "capacitance" / "1" / "notes.txt").read_text()
    )


def test_a_setting_that_cannot_be_written_does_not_fail_the_study(tmp_path):
    class _Broken:
        __slots__ = ()  # no settings of its own: written as its text

        def __str__(self):
            raise RuntimeError("no text")

    study = _Study()
    loop: list = []
    loop.append(loop)
    study.loop = loop
    study.broken = _Broken()
    study_outputs.write_study(str(tmp_path), "capacitance", study, 1)
    data = yaml.safe_load((tmp_path / "study.yaml").read_text())
    assert data["settings"]["broken"] == "<_Broken>"
    assert isinstance(data["settings"]["loop"], list)


def test_a_folder_that_cannot_be_made_gives_no_path(tmp_path):
    (tmp_path / "eigenmode").write_text("a file, not a folder")
    analysis = _analysis(tmp_path)
    assert analysis.output_path("eigenmode", "model_1.png") is None


def test_another_ministudy_in_the_same_folder_gets_one_of_its_own(tmp_path):
    def made(mini_study, folder=tmp_path):
        analysis = _analysis(folder)
        analysis.mini_study = mini_study
        return analysis

    first = SimpleNamespace(modes=["qubit_1"], qiskit_component_names=["Q1"])
    rebuilt = SimpleNamespace(modes=["qubit_1"], qiskit_component_names=["Q1"])
    other = SimpleNamespace(modes=["qubit_2"], qiskit_component_names=["Q2"])
    analyses = [made(first)]
    probe = made(rebuilt)
    assert probe._shared_folder(analyses, rebuilt) == str(tmp_path)
    assert probe._shared_folder(analyses, other) == str(tmp_path / "ministudy_2")
    analyses.append(made(other, tmp_path / "ministudy_2"))
    assert probe._shared_folder(analyses, other) == str(tmp_path / "ministudy_2")
    third = SimpleNamespace(modes=["resonator_1"], qiskit_component_names=["R1"])
    assert probe._shared_folder(analyses, third) == str(tmp_path / "ministudy_3")


def test_the_orchestrator_keeps_every_analysis_a_study_makes(tmp_path):
    with qdo_record.output_folder(tmp_path) as made:
        assert DesignAnalysis.made_with_output_folder is made
    assert DesignAnalysis.made_with_output_folder is None
    assert made == []


def test_the_report_shows_what_there_is_of_the_last_iteration(tmp_path):
    """Ansys's picture export failed for the last model: its convergence
    and fields are still shown, and nothing of an earlier iteration."""
    for name in (
        "eigenmode/model_1.png",
        "eigenmode/passes_1.svg",
        "eigenmode/passes_2.svg",
        "eigenmode/qubit_1_field_2.png",
        "capacitance/1/passes_2.svg",
    ):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(b"x")
    shown = [
        Path(p["path"]).relative_to(tmp_path).as_posix()
        for p in qdo_record.final_pictures(tmp_path)
    ]
    assert shown == [
        "eigenmode/passes_2.svg",
        "eigenmode/qubit_1_field_2.png",
        "capacitance/1/passes_2.svg",
    ]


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
    text = (tmp_path / "capacitance" / "2" / "preview.txt").read_text()
    assert text.startswith("Q3D: d\n") and "before the solve" in text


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
    # A project's own bridges are the eigenmode's and each capacitance
    # study's; the scattering study keeps its own, as QDO hands them to
    # its renderer.
    ministudy.capacitance_matrix_studies = [
        SimpleNamespace(qiskit_component_names=["resonator_1"], hfss_wire_bond_size=5)
    ]
    drawn = []
    original = qdo_preview.render
    qdo_preview.render = lambda *a, **k: drawn.append(k["bonds"]) or {}
    try:
        qdo_preview.pictures(
            None,
            ministudy,
            bonds=lambda solver: (9, "1um", "0um", "own"),
            scattering=True,
        )
    finally:
        qdo_preview.render = original
    own = (9, "1um", "0um", "own")
    assert drawn == [own, own, None]
    ministudy.run_capacitance_studies_only = True
    assert qdo_preview.scattering_runs(ministudy) == []


def test_a_key_an_older_study_yaml_lacks_is_no_change_when_empty(tmp_path):
    """A study.yaml written before ``rendered_with`` was kept: an empty one
    now is not noted; one that says something is."""
    import yaml as _yaml

    folder = tmp_path / "capacitance" / "1"
    study = _Study()
    study_outputs.write_study(str(folder), "capacitance", study, 1, iteration=1)
    kept = _yaml.safe_load((folder / "study.yaml").read_text())
    assert "rendered_with" not in kept
    study_outputs.write_study(
        str(folder), "capacitance", study, 1, iteration=2, rendered_with={}
    )
    assert (
        "iteration 2" not in (folder / "notes.txt").read_text()
        if (folder / "notes.txt").exists()
        else True
    )
    study_outputs.write_study(
        str(folder), "capacitance", study, 1, iteration=3, rendered_with={"a": 1}
    )
    assert (
        "iteration 3: not as study.yaml says: rendered_with: None -> {'a': 1}"
        in (folder / "notes.txt").read_text()
    )
