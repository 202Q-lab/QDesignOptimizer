"""What a completed study's folder says beside its numbers: how each solve
converged, which kappa was used, what each name means, a preview caption
that says one thing, and qiskit-metal's warnings in study.log."""

import base64
import io
import json
import logging
from types import SimpleNamespace

from qdesignoptimizer.orchestrator.backends import qdo, qdo_record
from qdesignoptimizer.pass_convergence import save_passes, verdict


def test_the_verdict_of_a_solve():
    data = {"passes": [1, 2, 3], "delta": [None, 0.5, 0.0008], "limit": 0.001}
    assert verdict(data) == {"converged": True, "final_delta": 0.0008, "after_pass": 3}
    data["delta"][-1] = 0.002
    assert verdict(data)["converged"] is False
    assert verdict({"passes": [1], "delta": [None], "limit": 0.1})["converged"] is None
    assert verdict({"passes": [1, 2], "delta": [None, 1.0]})["converged"] is None


def test_passes_json_keeps_the_verdict(tmp_path):
    path = tmp_path / "passes_1.svg"
    save_passes(
        lambda: {
            "solver": "Q3D capacitance",
            "passes": [1, 2],
            "delta": [None, 1.66],
            "limit": 0.5,
            "unit": "%",
        },
        str(path),
    )
    data = json.loads(path.with_suffix(".json").read_text())
    assert data["converged"] is False and data["final_delta"] == 1.66


def _passes(folder, n, delta, limit, unit="%", verdict_kept=True):
    folder.mkdir(parents=True, exist_ok=True)
    data = {"passes": [1, 2], "delta": [None, delta], "limit": limit, "unit": unit}
    if verdict_kept:
        data.update(verdict(data))
    (folder / f"passes_{n}.json").write_text(json.dumps(data))


def test_how_each_solve_of_the_last_iteration_converged(tmp_path):
    _passes(tmp_path / "eigenmode", 1, 0.9, 0.001)
    _passes(tmp_path / "eigenmode", 2, 0.0005, 0.001)
    # Saved before the verdict was kept: worked out from the numbers.
    _passes(tmp_path / "capacitance" / "1", 1, 1.66, 0.5, verdict_kept=False)
    _passes(tmp_path / "capacitance" / "10", 1, 0.1, 0.5)
    _passes(tmp_path / "capacitance" / "2", 1, 0.1, 0.5)
    _passes(tmp_path / "scattering" / "1", 1, 0.00247, 0.001, unit="")
    solves = qdo_record.convergence_of_solves(tmp_path)
    assert list(solves) == [
        "eigenmode",
        "capacitance/1",
        "capacitance/2",
        "capacitance/10",
        "scattering/1",
    ]
    assert solves["eigenmode"]["converged"] is True  # iteration 2's
    assert solves["capacitance/1"] == {
        "converged": False,
        "final_delta": 1.66,
        "after_pass": 2,
        "limit": 0.5,
        "unit": "%",
    }
    assert solves["scattering/1"]["converged"] is False


def test_a_capacitance_kappa_is_kept_by_its_mode(tmp_path):
    one = tmp_path / "capacitance" / "1"
    one.mkdir(parents=True)
    (one / "result_1.json").write_text(
        json.dumps({"mode": "resonator_1", "kappa_Hz": 122e3})
    )
    (one / "result_2.json").write_text(
        json.dumps({"mode": "resonator_1", "kappa_Hz": 121e3})
    )
    two = tmp_path / "capacitance" / "2"
    two.mkdir()
    (two / "result_1.json").write_text(
        json.dumps({"mode": "qubit_1", "t1_limit_due_to_decay_into_charge_line_s": 1})
    )
    assert qdo_record.capacitance_kappas(tmp_path) == {
        "resonator_1_capacitance_kappa": 121e3
    }


def test_each_frequency_and_kappa_name_is_explained():
    outputs = {
        "resonator_1_freq": 5.44e9,
        "resonator_1_eigenmode_freq": 5.45e9,
        "resonator_1_kappa": 88e3,
        "resonator_1_eigenmode_kappa": 107e3,
        "resonator_1_capacitance_kappa": 122e3,
        "qubit_1_charge_line_limited_t1": 1e-3,
    }
    fitted = {
        "cross_kerrs": [[1.0]],
        "scattering_parameters_kappa": [("resonator_1_kappa", 88e3)],
    }
    about = qdo._output_names_about(outputs, fitted)
    assert set(about) == set(outputs) - {"qubit_1_charge_line_limited_t1"}
    assert "pyEPR" in about["resonator_1_freq"]
    assert "linear" in about["resonator_1_eigenmode_freq"]
    assert "scattering study's fit" in about["resonator_1_kappa"]
    assert "beside the scattering fit" in about["resonator_1_eigenmode_kappa"]
    assert "capacitance study" in about["resonator_1_capacitance_kappa"]
    # No junction analysis, and a fit that gave nothing: said so.
    unfitted = {
        "cross_kerrs": None,
        "scattering_parameters_kappa": [("resonator_1_kappa", None)],
    }
    about = qdo._output_names_about(outputs, unfitted)
    assert "pyEPR" not in about["resonator_1_freq"]
    assert "no junction analysis" in about["resonator_1_freq"]
    assert "gave none" in about["resonator_1_kappa"]
    assert "fit gave none" in about["resonator_1_eigenmode_kappa"]
    assert "pyEPR" not in str(qdo._output_names_about(outputs, {}))


def test_a_solve_converges_only_with_min_converged_passes_in_a_row():
    data = {
        "passes": [1, 2, 3, 4],
        "delta": [None, 0.01, 0.002, 0.0005],
        "limit": 0.001,
        "min_converged": 2,
    }
    assert verdict(data)["converged"] is False  # one pass within, two asked
    data["delta"][2] = 0.0008
    assert verdict(data)["converged"] is True
    data["min_converged"] = 5
    assert verdict(data)["converged"] is False  # fewer passes than asked


def test_the_eigenmode_setup_as_numbers():
    from qdesignoptimizer.design_analysis import _setup_number

    assert _setup_number("2", "n_modes") == 2
    assert _setup_number("0.001", "delta_f") == 0.001
    assert _setup_number("1GHz", "min_freq") == 1.0
    assert _setup_number("500MHz", "min_freq") == 0.5
    assert _setup_number("-1", "basis_order") == -1
    assert _setup_number("Mixed Order", "basis_order") == "Mixed Order"


def _png() -> str:
    from PIL import Image

    out = io.BytesIO()
    Image.new("RGB", (4, 4), (255,) * 3).save(out, "PNG")
    return base64.b64encode(out.getvalue()).decode()


def test_a_saved_preview_says_what_it_was_drawn_with_once(tmp_path):
    qdo_record.save_pictures(
        tmp_path,
        [
            {
                "folder": "eigenmode",
                "title": "HFSS eigenmode",
                "png": _png(),
                "caption": "2 component(s): a, b; geometry with the design "
                "variables it would fetch now (the project's, and its own "
                "['x', 'y']), rendered with {'k': 1}",
            }
        ],
    )
    text = (tmp_path / "eigenmode" / "preview.txt").read_text()
    assert "would fetch now" not in text
    assert "the design variables the study started with" in text
    assert "design_variables.json" in text
    assert "rendered with {'k': 1}" in text
    assert text.count("started with") == 1


def test_no_convergence_picture_without_targets(tmp_path, monkeypatch):
    monkeypatch.setattr(
        qdo_record,
        "convergence",
        lambda *a: {"iterations": [1], "targets": []},
    )
    drawn = []
    monkeypatch.setattr(qdo_record, "plot_convergence", lambda *a: drawn.append(a))
    written = qdo_record.save_convergence(tmp_path, None, [], {}, None)
    assert written == [str(tmp_path / qdo_record.CONVERGENCE_JSON)] and not drawn


def test_qiskit_metal_warnings_reach_study_log(tmp_path):
    metal = logging.getLogger("metal")
    kept = metal.propagate
    metal.propagate = False
    try:
        with qdo_record.study_log(tmp_path) as path:
            metal.warning("Not able to find file: Fake_Junctions.GDS")
        assert "Fake_Junctions.GDS" in path.read_text()
        assert not any(
            isinstance(h, logging.FileHandler) and h.baseFilename == str(path)
            for h in metal.handlers
        )
    finally:
        metal.propagate = kept


def test_a_field_label_is_written_at_the_top_middle(tmp_path):
    """Clear of Ansys's colour legend (upper left) and logo (upper right)."""
    from PIL import Image

    from qdesignoptimizer.sim_capacitance_matrix import _label_picture

    path = tmp_path / "field.png"
    Image.new("RGB", (1600, 1000), (255,) * 3).save(path)
    _label_picture(str(path), "resonator_1: |E| of eigenmode 2, 5.4507 GHz")
    with Image.open(path) as image:
        dark = [
            (x, y)
            for x in range(0, 1600, 2)
            for y in range(0, 120, 2)
            if min(image.getpixel((x, y))) < 128
        ]
    assert dark, "no label"
    assert min(x for x, _ in dark) > 160 and max(x for x, _ in dark) < 1440
    assert max(y for _, y in dark) < 60


def test_a_setup_value_ansys_does_not_hold_is_named():
    from qdesignoptimizer.design_analysis import _setup_differences

    fed = {"n_modes": 2, "passes": 8, "delta_f": 0.1}
    assert _setup_differences({"n_modes": 2, "passes": 8, "delta_f": 0.1}, fed) == []
    assert _setup_differences({"n_modes": 2, "passes": 10, "delta_f": 0.1}, fed) == [
        "passes: set 8, Ansys has 10"
    ]
    # A value Ansys did not give back, or gave as text, is not as set.
    assert _setup_differences({"n_modes": 2, "delta_f": "0.1%"}, fed) == [
        "passes: set 8, Ansys has nothing",
        "delta_f: set 0.1, Ansys has '0.1%'",
    ]
    # A value QDO did not set is not checked.
    assert _setup_differences({}, {"delta_f": None}) == []


def _with_setup(tmp_path, **ansys):
    from qdesignoptimizer.design_analysis import DesignAnalysis

    analysis = object.__new__(DesignAnalysis)
    analysis.optimization_results = []
    analysis.output_folder = str(tmp_path)
    analysis._started_folders = None
    analysis.mini_study = SimpleNamespace(
        modes=["qubit_1", "resonator_1"], nbr_passes=8, delta_f=0.1
    )
    # As pyEPR reads them off Ansys: text.
    analysis.setup = SimpleNamespace(
        **{"n_modes": "2", "passes": "8", "delta_f": "0.1", **ansys}
    )
    return analysis


def test_the_setup_ansys_solves_with_is_checked_against_the_one_set(tmp_path):
    analysis = _with_setup(tmp_path)
    analysis._record_eigenmode_setup()
    saved = json.loads((tmp_path / "eigenmode" / "solver_setup_1.json").read_text())
    assert saved["passes"] == 8 and saved["n_modes"] == 2 and saved["delta_f"] == 0.1
    assert saved["set_by_qdo"] == {"n_modes": 2, "passes": 8, "delta_f": 0.1}
    assert saved["not_as_set"] == []
    assert not (tmp_path / "eigenmode" / "notes.txt").exists()


def test_a_setup_ansys_changed_is_noted_and_warned(tmp_path, caplog):
    analysis = _with_setup(tmp_path, passes="12")
    with caplog.at_level("WARNING"):
        analysis._record_eigenmode_setup()
    saved = json.loads((tmp_path / "eigenmode" / "solver_setup_1.json").read_text())
    assert saved["not_as_set"] == ["passes: set 8, Ansys has 12"]
    assert (tmp_path / "eigenmode" / "notes.txt").read_text() == (
        "iteration 1: Ansys's setup is not as set: passes: set 8, Ansys has 12\n"
    )
    assert "passes: set 8, Ansys has 12" in caplog.text
