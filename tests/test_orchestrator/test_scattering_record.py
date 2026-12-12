"""A scattering study's S curve with the resonator fitted to it, kept with
the study and shown in its report."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from qdesignoptimizer.orchestrator.backends import qdo_record
from qdesignoptimizer.orchestrator.backends.qdo import QDOBackend

FR_GHZ, QL, QC = 6.0, 6000.0, 8000.0  # kappa = fr / Ql = 1 MHz


def _notch(frequency, fr=FR_GHZ):
    """S21 of a resonator hanging off a feedline, with a cable's damping
    and delay and a little noise, as a driven-modal sweep gives it."""
    rng = np.random.default_rng(0)
    s21 = 1 - (QL / QC) / (1 + 2j * QL * (frequency / fr - 1))
    s21 *= 0.9 * np.exp(-2j * np.pi * frequency * 0.4)
    return s21 + 1e-3 * (
        rng.normal(size=frequency.size) + 1j * rng.normal(size=frequency.size)
    )


def _table(frequency, s21):
    """The S parameters as QDO keeps them: indexed by frequency in GHz."""
    flat = 0.05 * np.ones_like(s21)
    return pd.DataFrame(
        {"S11": flat, "S21": s21, "S12": s21, "S22": flat}, index=frequency
    )


def _analysis(*tables, mode="resonator_1"):
    eig = pd.DataFrame(
        {
            "Freq. (GHz)": [4.1, 5.999],
            "Kappas (Hz)": [5.0, 1.1e6],
            "Mode": ["qubit_1", mode],
        }
    )
    return SimpleNamespace(
        optimization_results=[
            {
                "scattering_parameters_Sij": [(mode, (t.index, [], t))],
                "eig_results": eig,
            }
            for t in tables
        ]
    )


def test_the_fit_finds_the_resonance_as_qdo_does():
    frequency = np.linspace(5.85, 6.15, 6001)
    fit = qdo_record.fit_scattering(_table(frequency, _notch(frequency)))
    assert fit["parameter"] == "S21"
    assert fit["fr_GHz"] == pytest.approx(FR_GHZ, abs=1e-5)
    assert fit["kappa_Hz"] == pytest.approx(1e6, rel=0.03)
    assert fit["r_squared"] > 0.99
    assert fit["model"].shape == frequency.shape


def test_the_drawn_fit_is_the_one_qdo_takes_its_kappa_from():
    """The same function, so the same numbers: QDO's scattering study and
    the orchestrator's picture cannot disagree on the kappa."""
    from qdesignoptimizer.sim_scattering_parameters import ScatteringParametersStudy

    frequency = np.linspace(5.85, 6.15, 6001)
    table = _table(frequency, _notch(frequency))
    study = ScatteringParametersStudy.__new__(ScatteringParametersStudy)
    study.Sij = [table]
    study.bandwidth = 0.3
    qdo = study.fit_resonator(["a", "b"], 6.0)
    drawn = qdo_record.fit_scattering(table)
    assert drawn["fr_GHz"] == qdo["fr"] and drawn["Ql"] == qdo["Ql"]
    assert drawn["r_squared"] == qdo["r_squared"]


def test_one_port_is_fitted_in_reflection():
    frequency = np.linspace(5.85, 6.15, 6001)
    s11 = (1 - 2 * (QL / QC) / (1 + 2j * QL * (frequency / FR_GHZ - 1))) * 0.9
    fit = qdo_record.fit_scattering(pd.DataFrame({"S11": s11}, index=frequency))
    assert fit["parameter"] == "S11"
    assert fit["fr_GHz"] == pytest.approx(FR_GHZ, abs=1e-5)


def test_a_sweep_without_a_resonance_says_so():
    frequency = np.linspace(5.85, 6.15, 501)
    flat = 0.9 * np.exp(-2j * np.pi * frequency * 0.4)
    fit = qdo_record.fit_scattering(_table(frequency, flat))
    assert "fr_GHz" not in fit and fit["error"]


def test_each_iteration_keeps_its_curve_and_the_report_shows_the_last(tmp_path):
    frequency = np.linspace(5.85, 6.15, 3001)
    analysis = _analysis(
        _table(frequency, _notch(frequency, 6.01)), _table(frequency, _notch(frequency))
    )
    written = qdo_record.save_scattering(tmp_path, analysis)
    names = sorted(Path(p).name for p in written)
    assert names == [
        "S_resonator_1_1.csv",
        "S_resonator_1_1.png",
        "S_resonator_1_1_fit.json",
        "S_resonator_1_2.csv",
        "S_resonator_1_2.png",
        "S_resonator_1_2_fit.json",
    ]
    fit = json.loads(
        (tmp_path / "scattering" / "1" / "S_resonator_1_2_fit.json").read_text("utf-8")
    )
    assert fit["mode"] == "resonator_1" and fit["fr_GHz"] == pytest.approx(6, abs=0.01)
    assert "model" not in fit
    # In the folder of the MiniStudy's first scattering study.
    assert all(Path(p).parent == tmp_path / "scattering" / "1" for p in written)
    csv = (
        (tmp_path / "scattering" / "1" / "S_resonator_1_2.csv")
        .read_text("utf-8")
        .splitlines()
    )
    assert csv[0].split(",") == [
        "freq_GHz",
        *[f"{s}_{p}" for s in ("S11", "S21", "S12", "S22") for p in ("re", "im")],
        "S21_fit_re",
        "S21_fit_im",
    ]
    assert len(csv) == 1 + frequency.size
    pictures = qdo_record.final_pictures(tmp_path)
    assert [Path(p["path"]).name for p in pictures] == ["S_resonator_1_2.png"]
    assert pictures[0]["title"] == "Scattering study 1, resonator_1 (iteration 2)"


def test_an_unfitted_curve_is_still_drawn(tmp_path):
    frequency = np.linspace(5.85, 6.15, 501)
    flat = 0.9 * np.exp(-2j * np.pi * frequency * 0.4)
    written = qdo_record.save_scattering(tmp_path, _analysis(_table(frequency, flat)))
    assert sorted(Path(p).name for p in written) == [
        "S_resonator_1_1.csv",
        "S_resonator_1_1.png",
        "S_resonator_1_1_fit.json",
    ]


def test_the_curves_carry_the_number_of_their_iterations_other_files(tmp_path):
    """A DesignAnalysis built anew for the same study (after Ansys
    dropped) numbers its files past the ones already there; its S curve
    goes with them, not over the first analysis's."""
    frequency = np.linspace(5.85, 6.15, 501)
    analysis = _analysis(_table(frequency, _notch(frequency)))
    analysis.optimization_results[0]["output_iteration"] = 4
    written = qdo_record.save_scattering(tmp_path, analysis)
    assert "S_resonator_1_4.png" in [Path(p).name for p in written]


def test_a_study_without_scattering_keeps_nothing(tmp_path):
    analysis = SimpleNamespace(optimization_results=[{"eig_results": None}])
    assert qdo_record.save_scattering(tmp_path, analysis) == []
    assert not (tmp_path / "scattering").exists()


def test_a_failing_plot_does_not_fail_the_study(tmp_path, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("no plot")

    monkeypatch.setattr(qdo_record, "save_scattering", broken)
    backend = object.__new__(QDOBackend)
    assert backend._keep_scattering(tmp_path, SimpleNamespace()) == []


def test_the_eigenmode_a_scattering_fit_replaced_is_kept_beside_it():
    """The fit's kappa takes the eigenmode's place in the results: the
    eigenmode's own frequency and kappa stay, under their own names."""
    frequency = np.linspace(5.85, 6.15, 301)
    analysis = _analysis(_table(frequency, _notch(frequency)))
    assert qdo_record.eigenmode_beside_scattering(analysis) == {
        "resonator_1_eigenmode_freq": pytest.approx(5.999e9),
        "resonator_1_eigenmode_kappa": 1.1e6,
    }
    # No scattering study, no eigenmode results, no iterations: nothing.
    assert qdo_record.eigenmode_beside_scattering(SimpleNamespace()) == {}
    plain = SimpleNamespace(optimization_results=[{"eig_results": None}])
    assert qdo_record.eigenmode_beside_scattering(plain) == {}
    analysis.optimization_results[0]["eig_results"] = None
    assert qdo_record.eigenmode_beside_scattering(analysis) == {}
