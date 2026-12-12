"""How each Ansys solve converged, pass by pass, kept as a small SVG."""

import json
from pathlib import Path

import pandas as pd

from qdesignoptimizer.orchestrator.backends import qdo_record
from qdesignoptimizer.pass_convergence import (
    FREQUENCY_REPORT,
    capacitance_passes,
    eigenmode_passes,
    passes_path,
    save_passes,
    scattering_passes,
)


class _Reporter:
    def __init__(self, frequencies=None):
        self.reports = set()
        self.frequencies = frequencies

    def GetAllReportNames(self):  # noqa: N802 -- Ansys's name
        return sorted(self.reports)

    def DeleteReports(self, names):  # noqa: N802
        self.reports -= set(names)

    def ExportToFile(self, name, path):  # noqa: N802
        assert name in self.reports
        if self.frequencies is None:
            raise RuntimeError("no report")
        self.frequencies.to_csv(path)


class _Solutions:
    def __init__(self, reporter):
        self.reporter = reporter
        self.made = []

    def create_report(self, name, xcomp, ycomp, params, pass_name):
        self.made.append((name, xcomp, ycomp, params, pass_name))
        self.reporter.reports.add(name)


class _Setup:
    """pyEPR's eigenmode setup, as far as the convergence is read."""

    n_modes = 2

    def __init__(self, frequencies=None, table=True):
        self._reporter = _Reporter(frequencies)
        self.solutions = _Solutions(self._reporter)
        self.table = table

    def get_convergence(self):
        if not self.table:
            return None, ""
        frame = pd.DataFrame(
            {
                "Solved Elements": [1200, 2400, 4100, 6900],
                "Max Delta Freq. %": ["N/A", 4.1, 0.6, 0.08],
            },
            index=pd.Index([1, 2, 3, 4], name="Pass Number"),
        )
        return frame, "text"

    def get_solutions(self):
        return self.solutions


def _frequencies():
    return pd.DataFrame(
        {
            "re(Mode(1)) [g]": [4.2, 4.5, 4.55, 4.56],
            "re(Mode(2)) [g]": [6.6, 6.9, 7.0, 7.01],
        },
        index=pd.Index([1, 2, 3, 4], name="Pass []"),
    )


def test_the_plot_goes_beside_the_solves_picture():
    assert Path(passes_path("C:/x/capacitance/2/model_3.png")) == Path(
        "C:/x/capacitance/2/passes_3.svg"
    )
    assert Path(passes_path("C:/x/q3d.png")) == Path("C:/x/q3d_passes.svg")
    assert passes_path(None) is None


def test_an_eigenmode_solve_keeps_its_passes_as_a_small_svg(tmp_path):
    setup = _Setup(_frequencies())
    path = str(tmp_path / "hfss_2_passes.svg")
    saved = save_passes(
        lambda: eigenmode_passes(setup, {"qubit_1": 0, "resonator_1": 1}, 0.1),
        path,
        "HFSS eigenmode solve, iteration 2",
    )
    assert saved == path
    svg = Path(path).read_text("utf-8")
    assert svg.lstrip().startswith("<?xml") and "<svg" in svg
    assert "adaptive pass" in svg and "qubit_1" in svg  # text kept as text
    assert Path(path).stat().st_size < 60_000
    data = json.loads(Path(path).with_suffix(".json").read_text("utf-8"))
    assert data["passes"] == [1, 2, 3, 4]
    assert data["delta_percent"] == [None, 4.1, 0.6, 0.08]
    assert data["elements"][-1] == 6900
    assert data["limit_percent"] == 0.1
    assert data["frequencies_GHz"] == {
        "qubit_1": [4.2, 4.5, 4.55, 4.56],
        "resonator_1": [6.6, 6.9, 7.0, 7.01],
    }
    # The report drawn in HFSS to read the frequencies is gone again.
    assert setup.solutions.made[0][0] == FREQUENCY_REPORT
    assert setup.solutions.made[0][4] == "AdaptivePass"
    assert not setup._reporter.reports


def test_frequencies_exported_in_hz_are_kept_in_ghz(tmp_path):
    # AEDT 2022 R2 exported the report in Hz.
    setup = _Setup(_frequencies() * 1e9)
    path = str(tmp_path / "hfss_1_passes.svg")
    save_passes(lambda: eigenmode_passes(setup, {"qubit_1": 0}), path)
    data = json.loads(Path(path).with_suffix(".json").read_text("utf-8"))
    assert data["frequencies_GHz"]["qubit_1"] == [4.2, 4.5, 4.55, 4.56]


def test_without_frequencies_per_pass_the_table_is_still_plotted(tmp_path):
    setup = _Setup(frequencies=None)  # the export fails
    path = str(tmp_path / "hfss_1_passes.svg")
    assert save_passes(lambda: eigenmode_passes(setup, {"q": 0}), path) == path
    data = json.loads(Path(path).with_suffix(".json").read_text("utf-8"))
    assert data["frequencies_GHz"] == {}
    assert not setup._reporter.reports


def test_a_capacitance_solve_keeps_its_passes(tmp_path):
    path = str(tmp_path / "q3d_1_2_passes.svg")
    assert save_passes(lambda: capacitance_passes(_Setup(), 0.5), path) == path
    data = json.loads(Path(path).with_suffix(".json").read_text("utf-8"))
    assert data["solver"] == "Q3D capacitance" and data["limit_percent"] == 0.5


def test_a_scattering_solve_keeps_its_passes_without_percent(tmp_path):
    path = str(tmp_path / "scattering_resonator_1_1_passes.svg")
    assert save_passes(lambda: scattering_passes(_Setup(), 0.001), path) == path
    data = json.loads(Path(path).with_suffix(".json").read_text("utf-8"))
    assert data["solver"] == "HFSS driven modal" and data["unit"] == ""
    svg = Path(path).read_text("utf-8")
    assert "limit, 0.001" in svg and "limit, 0.001 %" not in svg


def test_a_convergence_that_cannot_be_read_does_not_fail_the_simulation(tmp_path):
    path = str(tmp_path / "hfss_1_passes.svg")
    assert save_passes(lambda: eigenmode_passes(_Setup(table=False), {}), path) is None
    assert not list(tmp_path.iterdir())
    assert save_passes(lambda: 1 / 0, None) is None


def test_the_report_shows_each_solves_convergence_after_its_model(tmp_path):
    """A study kept with every Ansys picture in ``ansys/``; the folder of
    each simulation is in test_report_pictures."""
    ansys = tmp_path / "ansys"
    ansys.mkdir()
    for name in ("hfss_1.png", "hfss_2.png", "q3d_1_2.png", "hfss_2_E_qubit_1.png"):
        (ansys / name).write_bytes(b"png")
    for name in (
        "hfss_1_passes.svg",
        "hfss_2_passes.svg",
        "q3d_1_2_passes.svg",
        "scattering_resonator_1_2_passes.svg",
    ):
        (ansys / name).write_text("<svg/>", "utf-8")
    (tmp_path / "scattering").mkdir()
    (tmp_path / "scattering" / "resonator_1_2.png").write_bytes(b"png")
    shown = [p["path"].name for p in qdo_record.final_pictures(tmp_path)]
    assert shown == [
        "hfss_2.png",
        "hfss_2_passes.svg",
        "hfss_2_E_qubit_1.png",
        "q3d_1_2.png",
        "q3d_1_2_passes.svg",
        "resonator_1_2.png",
        "scattering_resonator_1_2_passes.svg",
    ]
