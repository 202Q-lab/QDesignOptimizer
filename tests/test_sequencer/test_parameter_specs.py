"""Parameter specs: a parameter's tolerance and unit beside its value."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("qdesignoptimizer")

from qdesignoptimizer.sequencer.backends.qdo import (  # noqa: E402
    kind_unit,
    parameter_unit,
)
from qdesignoptimizer.sequencer.engine.runner import Runner  # noqa: E402

from .test_qdo_backend import LENGTH, _edit_targets, tiny  # noqa: E402,F401


def _no_nonlin(targets):
    targets[1]["active"] = False  # x_nonlin: QDO measures none here


def test_a_spec_judges_a_target_with_no_tolerance_of_its_own(tiny):
    qdo_project, project = tiny
    qdo_project.on_target = None
    qdo_project.parameter_specs = lambda: {
        "resonator_x_freq": {"tolerance": {"abs": 2.0e7}}  # solved 10 MHz off
    }
    job_id = project.add("X.freq", save=True, checks=["on_target"])
    _edit_targets(project, job_id, _no_nonlin)
    Runner(project).run()
    (done,) = project.queue.completed()
    rec = json.loads((done / "result.json").read_text("utf-8"))
    assert rec["status"] == "done" and rec["outputs"]["on_target"] is True
    # The report's details carry the tolerance and where it came from.
    details = project.backend.write_details(done, [LENGTH])
    (goal,) = details[LENGTH]["target"]
    assert goal["tolerance"] == {"kind": "abs", "value": 2.0e7, "from": "spec"}


def test_what_is_written_back_needs_a_tolerance(tiny):
    """Nothing says how close is on target: said by Validate, not after the
    solve. ``save: always`` and a study that writes nothing need none."""
    qdo_project, project = tiny
    qdo_project.on_target = None
    qdo_project.parameter_specs = lambda: {}

    def without(targets):
        _no_nonlin(targets)
        targets[0].pop("tolerance", None)

    for save, refused in ((True, True), ("always", False), (False, False)):
        job_id = project.add("X.freq", save=save)
        _edit_targets(project, job_id, without)
        said = " ".join(project.problems(project.queue.folder(job_id), deep=True))
        assert ("resonator_x_freq' has no tolerance" in said) is refused, said


def test_a_targets_own_tolerance_wins_over_the_spec(tiny):
    qdo_project, project = tiny
    qdo_project.on_target = None
    qdo_project.parameter_specs = lambda: {
        "resonator_x_freq": {"tolerance": {"abs": 2.0e7}}
    }

    def tight(targets):
        _no_nonlin(targets)
        targets[0]["tolerance"] = 0.001  # 5 MHz: the solve is 10 MHz off

    job_id = project.add(
        "X.freq", save=True, checks=["on_target"], on_failure="continue"
    )
    _edit_targets(project, job_id, tight)
    Runner(project).run()
    (done,) = project.queue.completed()
    rec = json.loads((done / "result.json").read_text("utf-8"))
    assert rec["status"] == "failed"
    assert "off target: resonator_x_freq" in rec["message"]


def test_a_spec_wins_over_the_projects_hook(tiny):
    qdo_project, project = tiny
    # The hook says on target; the spec, stricter, says off.
    qdo_project.parameter_specs = lambda: {
        "resonator_x_freq": {"tolerance": {"abs": 1.0e6}}
    }
    job_id = project.add(
        "X.freq", save=True, checks=["on_target"], on_failure="continue"
    )
    _edit_targets(project, job_id, _no_nonlin)
    Runner(project).run()
    (done,) = project.queue.completed()
    rec = json.loads((done / "result.json").read_text("utf-8"))
    assert "off target: resonator_x_freq" in rec["message"]


def test_bad_specs_are_problems(tiny):
    qdo_project, project = tiny
    qdo_project.parameter_specs = lambda: {
        "resonator_y_freq": {"tolerance": 0.1},  # no such target
        "resonator_x_freq": {"unit": "um"},  # a frequency is not a length
        "resonator_x_kappa": {"tolerance": "close"},
        "resonator_x_to_resonator_x_nonlin": {"unit": "Hz", "colour": "red"},
    }
    job_id = project.add("X.freq")
    problems = " | ".join(project.problems(job_id))
    assert "resonator_y_freq is not a parameter target" in problems
    assert "unit 'um': QDO keeps this parameter in Hz" in problems
    assert "resonator_x_kappa: tolerance" in problems
    assert "unknown key(s) ['colour']" in problems


def test_a_free_form_parameter_takes_its_unit_from_the_spec(tiny):
    qdo_project, project = tiny
    targets = qdo_project.parameter_targets()
    qdo_project.parameter_targets = lambda: {**targets, "RO1_RF1_g": 11.795e6}
    qdo_project.parameter_specs = lambda: {
        "RO1_RF1_g": {"tolerance": 0.05, "unit": "Hz"}
    }
    job_id = project.add("X.freq")
    assert project.problems(job_id) == []
    specs = project.backend.parameter_specs()
    assert parameter_unit("RO1_RF1_g", specs) == "Hz"
    assert parameter_unit("RO1_RF1_g", {}) is None


def test_a_spec_cannot_rescale_a_qdo_kind(tiny):
    """QDO keeps frequencies in Hz: "MHz" would put every number 1e6 off."""
    qdo_project, project = tiny
    qdo_project.parameter_specs = lambda: {"resonator_x_freq": {"unit": "MHz"}}
    job_id = project.add("X.freq")
    assert "QDO keeps this parameter in Hz" in " ".join(project.problems(job_id))
    assert (
        parameter_unit("resonator_x_freq", {"resonator_x_freq": {"unit": "MHz"}})
        == "Hz"
    )
    qdo_project.parameter_specs = lambda: {"resonator_x_freq": {"unit": "Hz"}}
    assert project.problems(job_id) == []


def test_kinds_fix_units():
    assert kind_unit("qubit_1_freq") == "Hz"
    assert kind_unit("a_to_b_capacitance") == "fF"
    assert kind_unit("qubit_1_charge_line_limited_t1") == "s"
    assert kind_unit("q_in_jj_participation_ratio") == ""
    assert kind_unit("qubit_1_to_qubit_1_nonlin") == "Hz"
    assert kind_unit("RO1_RF1_g") is None
