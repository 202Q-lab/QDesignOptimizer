"""In Ansys, on a copy of the tutorial project: a sweep study, its
analysis, and a goal another study works out from it (``r``).

Marked ``ansys``: skipped unless QDO_ANSYS=1 (about 15-20 minutes of Q3D).
Never kills Ansys; it uses whatever AEDT session QDO opens.
"""

from __future__ import annotations

import json

import pytest
import yaml

from qdesignoptimizer.orchestrator.engine import sweep as sw
from qdesignoptimizer.orchestrator.engine.job import parse_completed
from qdesignoptimizer.orchestrator.engine.runner import Runner
from qdesignoptimizer.orchestrator.engine.sequence import parse_sequence
from qdesignoptimizer.orchestrator.engine.workspace import open_workspace

from .test_tutorial_project import _copy

pytestmark = pytest.mark.ansys

LENGTHS = ["600um", "800um", "1000um"]


def test_a_q3d_sweep_and_a_goal_worked_out_from_it(tmp_path):
    root = _copy(tmp_path)
    workspace = open_workspace([root], isolate=True)
    try:
        (project,) = workspace.projects.values()
        spec = parse_sequence(
            {
                "studies": [
                    {
                        "task": "Q1.resonator_kappa",
                        "name": "sweep",
                        "checks": [],
                        "settings": {
                            "iterations": 1,
                            "sweep": {
                                "design_var_coupl_length_resonator_1_tee": LENGTHS
                            },
                        },
                        "analysis": {
                            "function": "qdesignoptimizer.orchestrator.analyses:last",
                            "args": {"parameters": {"resonator_1_kappa": "MHz"}},
                        },
                    },
                    {
                        "task": "Q1.resonator_kappa",
                        "name": "correct",
                        "needs": ["sweep"],
                        "checks": [],
                        "save": False,
                        "settings": {"iterations": 2},
                        "parameter_targets": {
                            "resonator_1_kappa": "=r['sweep']['resonator_1_kappa'] * 1.1"
                        },
                    },
                ]
            },
            "ansys_check",
            words=project.words,
        )
        sweep_id, correct_id = project.add_sequence(spec)
        assert project.problems(sweep_id) == []
        assert project.problems(correct_id) == []
        Runner(workspace).run()
        runs = {parse_completed(p.name)[0]: p for p in project.queue.completed()}
        sweep, correct = runs[sweep_id], runs[correct_id]

        record = json.loads((sweep / "result.json").read_text("utf-8"))
        assert record["status"] == "done", record["message"]
        points = json.loads((sweep / sw.POINTS_FILE).read_text("utf-8"))
        assert [p["status"] for p in points] == ["done"] * 3
        kappas = [p["parameters"]["resonator_1_kappa"] for p in points]
        assert all(k > 0 for k in kappas)
        assert points[0]["units"]["resonator_1_kappa"] == "Hz"
        assert record["values"]["resonator_1_kappa"]["value"] == pytest.approx(
            kappas[-1] / 1e6
        )

        record = json.loads((correct / "result.json").read_text("utf-8"))
        assert record["status"] == "done", record["message"]
        params = yaml.safe_load((correct / "parameter_targets.yaml").read_text("utf-8"))
        assert params["resonator_1_kappa"] == pytest.approx(kappas[-1] * 1.1)
        assert (correct / "resolved" / "r.json").exists()
        iterations = json.loads((correct / "iterations.json").read_text("utf-8"))
        assert len(iterations) == 2 and iterations[0]["capacitance_matrices"]
    finally:
        workspace.close()


def test_a_loop_tunes_a_kappa_in_q3d(tmp_path):
    """A small loop in Ansys: the tutorial's
    study_sequences/tune_Q1_kappa_loop.yaml -- Q1's readout kappa (Q3D),
    measured and stepped until within 10% of 1 MHz. Starting at 600 um
    (kappa about 0.28 MHz), one step of sqrt(target / measured) brings
    it in."""
    from qdesignoptimizer.orchestrator.engine import loop as lp

    root = _copy(tmp_path)
    workspace = open_workspace([root], isolate=True)
    try:
        (project,) = workspace.projects.values()
        var = "design_var_coupl_length_resonator_1_tee"
        project.set_values("", {var: "600 um"}, why="start the loop off target")
        # The tutorial's own loop file, as a person would queue it.
        spec = project.backend.catalog().sequence("tune_Q1_kappa_loop")
        assert spec is not None and spec.loop
        loop_id = project.add_loop(spec, why="ansys check", workspace=workspace)
        Runner(workspace).run()
        state = lp.load(project, loop_id)
        for one in state["history"]:  # shown with pytest -s
            print(
                f"round {one['round']}: {one.get('verdict')} "
                f"kappa {(one.get('until') or {}).get('value')} MHz, "
                f"step {(one.get('step') or {}).get('values')}"
            )
        assert state["status"] == lp.CONVERGED, state["message"]
        rounds = state["history"]
        assert len(rounds) >= 2 and rounds[0]["verdict"] == "not met"
        first = rounds[0]["until"]["value"]
        assert 0.15 < first < 0.4  # MHz at 600 um
        step = rounds[0]["step"]["values"][var]
        assert 950 < float(step.replace("um", "").strip()) <= 1200
        assert rounds[-1]["verdict"] == lp.CONVERGED
        assert str(project.store_values()[var]).replace(" ", "") == step.replace(
            " ", ""
        )
    finally:
        workspace.close()
