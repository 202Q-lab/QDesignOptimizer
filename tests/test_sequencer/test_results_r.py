"""Results of other studies in expressions (``r``), with units."""

from __future__ import annotations

import json
import textwrap

import pytest
import yaml

from qdesignoptimizer.sequencer.engine.expressions import Expression, ExpressionError
from qdesignoptimizer.sequencer.engine.runner import Runner
from qdesignoptimizer.sequencer.engine.sequence import SequenceError, parse_sequence

from .helpers import make_project

FITS = textwrap.dedent(
    """
    def g_fit(records, g=12.16):
        return {"outputs": {"g": {"value": g, "error": 0.36}}}

    g_fit.OUTPUTS = {"g": {"unit": "MHz", "error": True}}

    def cap(records, c=-2.999):
        return {"outputs": {"C": c}}

    cap.OUTPUTS = {"C": "fF"}
    """
)

GOAL = "=r['q3d']['C'] * p['g'] / r['sweep']['g']"


@pytest.fixture
def project(tmp_path, monkeypatch):
    (tmp_path / "mods").mkdir()
    (tmp_path / "mods" / "r_fits.py").write_text(FITS, "utf-8")
    monkeypatch.syspath_prepend(str(tmp_path / "mods"))
    made = make_project(tmp_path / "p")
    made.backend.params = {"g": 11.795, "C": -3.0}
    made.backend.specs = {
        "g": {"tolerance": 0.05, "unit": "MHz"},
        "C": {"unit": "fF"},
    }
    return made


def _task(project):
    return project.backend.catalog().tasks[0].key


def _sequence(project, goal=GOAL, sweep_args=None, q3d_store=None):
    task = _task(project)
    return parse_sequence(
        {
            "studies": [
                {
                    "task": task,
                    "name": "sweep",
                    "analysis": {"function": "r_fits:g_fit", "args": sweep_args or {}},
                },
                {
                    "task": task,
                    "name": "q3d",
                    "needs": ["sweep"],
                    "analysis": {"function": "r_fits:cap"},
                },
                {
                    "task": task,
                    "name": "correct",
                    "needs": ["sweep", "q3d"],
                    "parameter_targets": {"C": goal},
                },
            ]
        },
        "tune",
    )


def test_a_goal_relative_to_the_state(project):
    ids = project.add_sequence(_sequence(project))
    correct = project.job(ids[2])
    assert correct.needs_named == {"sweep": ids[0], "q3d": ids[1]}
    assert set(correct.needs) == {ids[0], ids[1]}
    assert project.problems(ids[2]) == []
    Runner(project).run()
    run = next(p for p in project.queue.completed() if p.name.startswith(ids[2]))
    params = yaml.safe_load((run / "parameter_targets.yaml").read_text("utf-8"))
    # C_goal = C_old * g_target / g_measured: the redo's numbers.
    assert params["C"] == pytest.approx(-2.999 * 11.795 / 12.16)
    assert params["g"] == 11.795  # the project's, untouched
    record = json.loads((run / "resolved" / "r.json").read_text("utf-8"))
    assert record["results"]["sweep"]["g"] == {
        "value": 12.16,
        "unit": "MHz",
        "error": 0.36,
    }
    assert record["runs"]["q3d"].startswith(ids[1])
    # inputs/ keeps the expression: a requeue works the goal out again.
    queued = yaml.safe_load((run / "inputs" / "parameter_targets.yaml").read_text())
    assert queued["C"] == GOAL


@pytest.mark.parametrize(
    "goal, why",
    [
        ("=r['q3d']['Cg'] * p['g'] / r['sweep']['g']", "q3d gives no 'Cg'"),
        ("=r['q3d']['C'] * p['g']", "gives fF*MHz"),
        ("=r['q3d']['C'] + p['g']", "cannot be added"),
        ("=r['nope']['C']", "'nope' is not a study it needs"),
    ],
)
def test_a_bad_reference_or_unit_is_caught_when_queued(project, goal, why):
    ids = project.add_sequence(_sequence(project, goal))
    problems = " | ".join(project.problems(ids[2]))
    assert why in problems


def test_results_of_different_chips_are_refused(project):
    ids = project.add_sequence(_sequence(project))
    # q3d runs with another design value than the sweep did.
    folder = project.queue.folder(ids[1])
    (folder / "design_variables.json").write_text(json.dumps({"A_value": 9.0}))
    project.job(ids[2])  # still queued
    path = project.queue.folder(ids[2]) / "job.yaml"
    job = yaml.safe_load(path.read_text("utf-8"))
    job["on_failure"] = "continue"
    path.write_text(yaml.safe_dump(job), "utf-8")
    Runner(project).run()
    run = next(p for p in project.queue.completed() if p.name.startswith(ids[2]))
    record = json.loads((run / "result.json").read_text("utf-8"))
    assert record["status"] == "failed"
    assert "describe different chips" in record["message"]
    assert "A_value" in record["message"]


def test_needs_by_name_and_names_are_checked():
    spec = parse_sequence(
        {"studies": [{"task": "A", "name": "a"}, {"task": "B", "needs": ["a"]}]}, "s"
    )
    assert spec.entries[1].needs == (1,)
    with pytest.raises(SequenceError, match="name 'a' is entry 1's already"):
        parse_sequence({"studies": [{"task": "A", "name": "a"}] * 2}, "s")
    with pytest.raises(SequenceError, match="by number .* or by name"):
        parse_sequence({"studies": [{"task": "A", "needs": ["later"]}]}, "s")


# -- the expression rules --------------------------------------------------------

R = {
    "sweep": {
        "Lc": {"value": 8222.82, "unit": "um", "error": 0.88},
        "slope": {"value": 0.8645, "unit": "MHz/um", "error": None},
        "RO1_RF1_g": {"value": 12.16, "unit": "MHz", "error": 0.36},
        "bracketed": {"value": True, "unit": None, "error": None},
    },
    "q3d": {"C": {"value": -2.999, "unit": "fF", "error": None}},
}
P = {"RO1_RF1_g": 11.795e6, "RO1_RF1_delta": 20e6}
P_UNITS = {"RO1_RF1_g": "Hz", "RO1_RF1_delta": "Hz"}
V = {"design_var_coupl_length_RO_RF_1": "110.3302 um"}


@pytest.mark.parametrize(
    "text, unit, expected",
    [
        (
            "r['sweep']['Lc'] + p['RO1_RF1_delta'] / r['sweep']['slope']",
            "um",
            8245.95,
        ),
        (
            "v['design_var_coupl_length_RO_RF_1'] * p['RO1_RF1_g'] "
            "/ r['sweep']['RO1_RF1_g']",
            "um",
            107.02,
        ),
        ("r['q3d']['C'] * p['RO1_RF1_g'] / r['sweep']['RO1_RF1_g']", "fF", -2.909),
        (
            "r['q3d']['C'] * (p['RO1_RF1_g'] / r['sweep']['RO1_RF1_g']) ** (1 / 1.25)",
            "fF",
            -2.927,
        ),
        ("r['sweep']['Lc'] - 55*um", "mm", 8.16782),
        ("err(r['sweep']['RO1_RF1_g'])", "Hz", 360000.0),
        ("abs(r['q3d']['C'])", "pF", 0.002999),
        ("max(r['sweep']['Lc'], 8.3*mm)", "um", 8300.0),
        ("sqrt(r['sweep']['Lc'] * 1*um)", "um", 90.68),
    ],
)
def test_the_plans_expressions(text, unit, expected):
    value = Expression(text, units=True).to_unit(unit, P, V, R, P_UNITS)
    assert value == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize(
    "text, why",
    [
        ("r['sweep']['Lc'] - 55", r"write 55\*um"),
        ("r['sweep']['Lc'] ** p['RO1_RF1_g']", "constant exponent"),
        ("log(r['sweep']['Lc'])", "log takes a number"),
        ("r['sweep']['bracketed'] * 1", "is not a number"),
        ("min(r['sweep']['Lc'], p['RO1_RF1_g'])", "min of length"),
    ],
)
def test_units_that_do_not_fit_are_refused(text, why):
    with pytest.raises(ExpressionError, match=why):
        Expression(text, units=True).to_unit("um", P, V, R, P_UNITS)


def test_r_and_units_are_refused_where_units_are_not_tracked():
    with pytest.raises(ExpressionError, match="may be indexed"):
        Expression("r['a']['b'] * 2")
    with pytest.raises(ExpressionError, match="unit names and r"):
        Expression("v['x'] + 5*um")
    # A parameter without a unit cannot be read with units.
    with pytest.raises(ExpressionError, match="no known unit"):
        Expression("p['x'] * 1", units=True).to_unit(None, {"x": 1}, {}, {}, {})
    # A bare number may be added to a dimensionless quantity.
    assert Expression("1 - p['x']", units=True).to_unit(
        None, {"x": 0.25}, {}, {}, {"x": ""}
    ) == pytest.approx(0.75)


def test_a_qdo_studys_parameter_targets_take_expressions(tmp_path):
    pytest.importorskip("qdesignoptimizer")
    from qdesignoptimizer.sequencer.backends.qdo import QDOBackend
    from qdesignoptimizer.sequencer.engine.project import Project

    from .test_qdo_backend import TinyProject

    qdo = TinyProject(tmp_path)
    project = Project(QDOBackend(qdo))
    job_id = project.add(
        "X.freq",
        parameter_targets={"resonator_x_freq": "=p['resonator_x_freq'] + 50*MHz"},
    )
    assert project.problems(job_id) == []
    bad = project.add(
        "X.freq",
        parameter_targets={"resonator_x_freq": "=p['resonator_x_freq'] + 5*um"},
    )
    assert "cannot be added" in " | ".join(project.problems(bad))
    Runner(project).run()  # runs the good one, then stops at the bad one
    run = next(p for p in project.queue.completed() if p.name.startswith(job_id))
    params = yaml.safe_load((run / "parameter_targets.yaml").read_text("utf-8"))
    assert params["resonator_x_freq"] == pytest.approx(5.05e9)
    assert qdo.solved[0][3]["resonator_x_freq"] == pytest.approx(5.05e9)
