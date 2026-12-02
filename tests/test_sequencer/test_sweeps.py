"""Sweep studies: points, their records, stop, and the anticrossing fit."""

from __future__ import annotations

import json
import threading
import time

import pytest
import yaml

from qdesignoptimizer.sequencer import analyses
from qdesignoptimizer.sequencer.engine import state as st
from qdesignoptimizer.sequencer.engine import sweep as sw
from qdesignoptimizer.sequencer.engine.runner import Runner
from qdesignoptimizer.sequencer.engine.sequence import parse_sequence

from .helpers import make_project

TOY = {"var": "A_value", "Lc": 8222.8, "g": 12.16e6, "slope": 0.8645e6, "f0": 7.0e9}
FIT = {
    "function": "qdesignoptimizer.sequencer.analyses:anticrossing",
    "args": {"var": "A_value", "near": 7.0e9, "output": "RO1_RF1_g", "plot": False},
}
WINDOW = [f"{x}um" for x in (8167, 8187, 8207, 8217, 8227, 8237, 8257, 8277)]


@pytest.fixture
def project(tmp_path):
    made = make_project(tmp_path / "p")
    made.backend.store_path.write_text(
        json.dumps({"A_value": "8000um", "B_value": "1um"}), "utf-8"
    )
    made.backend.params = {"RO1_RF1_g": 11.795e6}
    made.backend.specs = {"RO1_RF1_g": {"tolerance": 0.05, "unit": "Hz"}}
    return made


def _task(project):
    return project.backend.catalog().tasks[0].key


def _set_task(project, job_id, **values):
    path = project.queue.folder(job_id) / "task.yaml"
    data = yaml.safe_load(path.read_text("utf-8"))
    data.update(values)
    path.write_text(yaml.safe_dump(data), "utf-8")


def _runs(project):
    return {
        p.name: json.loads((p / "result.json").read_text())
        for p in project.queue.completed()
    }


def _sweep(project, values, **kwargs):
    job_id = project.add(_task(project), {"sweep": values}, **kwargs)
    _set_task(project, job_id, anticrossing=TOY)
    return job_id


# -- the setting ---------------------------------------------------------------


def test_lists_are_stepped_together_and_converted_to_the_stores_units(project):
    job_id = _sweep(
        project,
        {"A_value": ["8.1mm", "8200um", "8300um"], "B_value": ["1um", "2um", "3um"]},
    )
    assert project.problems(job_id) == []
    Runner(project).run()
    (folder,) = project.queue.completed()
    points = json.loads((folder / sw.POINTS_FILE).read_text("utf-8"))
    assert [p["values"] for p in points] == [
        {"A_value": "8100 um", "B_value": "1 um"},
        {"A_value": "8200 um", "B_value": "2 um"},
        {"A_value": "8300 um", "B_value": "3 um"},
    ]
    assert all(p["status"] == "done" for p in points)
    assert (folder / "point_02" / "design_variables.json").exists()
    record = json.loads((folder / "result.json").read_text("utf-8"))
    assert record["status"] == "done" and record["outputs"]["points"] == 3
    assert "3/3 points solved" in record["message"]
    # The study's own store is not touched: points write nothing back.
    assert json.loads(project.backend.store_path.read_text())["A_value"] == "8000um"


@pytest.mark.parametrize(
    "values, why",
    [
        ({"A_value": ["1um", "2um"], "B_value": ["1um"]}, "of one length"),
        ({"A_value": [8100, 8200]}, "write 8100um"),
        ({"A_valu": ["8100um"]}, "A_valu is not a design variable"),
        ({"A_value": "=range(5)"}, "must be =linspace"),
        ({"A_value": "=linspace(1, 2, 2.5)"}, "literal integer"),
        ({"A_value": []}, "non-empty list"),
        ({"A_value": ["=v['A_value'] - 55"]}, "cannot be added"),
    ],
)
def test_a_bad_sweep_is_caught_when_queued(project, values, why):
    job_id = project.add(_task(project), {"sweep": values})
    assert why in " | ".join(project.problems(job_id))


def test_a_sweep_window_from_another_studys_result(project):
    """Row 1 of the plan's table: linspace around a needed sweep's Lc."""
    task = _task(project)
    spec = parse_sequence(
        {
            "studies": [
                {
                    "task": task,
                    "name": "first",
                    "settings": {"sweep": {"A_value": WINDOW}},
                    "analysis": FIT,
                },
                {
                    "task": task,
                    "name": "second",
                    "needs": ["first"],
                    "settings": {
                        "sweep": {
                            "A_value": "=linspace(r['first']['Lc'] - 55*um, "
                            "r['first']['Lc'] + 55*um, 6)"
                        }
                    },
                },
            ]
        },
        "two",
    )
    first, second = project.add_sequence(spec)
    for job_id in (first, second):
        _set_task(project, job_id, anticrossing=TOY)
    assert project.problems(second) == []
    Runner(project).run()
    done = next(p for p in project.queue.completed() if p.name.startswith(second))
    points = json.loads((done / sw.POINTS_FILE).read_text("utf-8"))
    xs = [float(p["values"]["A_value"].split()[0]) for p in points]
    assert xs[0] == pytest.approx(8222.8 - 55, abs=0.5)
    assert xs[-1] == pytest.approx(8222.8 + 55, abs=0.5)


# -- points that fail, stop, a killed runner -------------------------------------


def test_without_an_analysis_a_failed_point_fails_the_study(project):
    job_id = _sweep(
        project, {"A_value": ["8100um", "8200um", "8300um"]}, on_failure="continue"
    )
    _set_task(project, job_id, fail_above=["A_value", 8250])
    Runner(project).run()
    (record,) = _runs(project).values()
    assert record["status"] == "failed"
    assert "point 3 failed" in record["message"]
    (folder,) = project.queue.completed()
    points = json.loads((folder / sw.POINTS_FILE).read_text("utf-8"))
    assert [p["status"] for p in points] == ["done", "done", "failed"]


def test_stop_between_points_keeps_them_and_is_not_a_failure(project):
    job_id = _sweep(project, {"A_value": WINDOW})
    path = project.queue.folder(job_id) / "job.yaml"
    job = yaml.safe_load(path.read_text("utf-8"))
    job["settings"]["seconds"] = 0.3
    path.write_text(yaml.safe_dump(job), "utf-8")
    runner = Runner(project)
    thread = threading.Thread(target=runner.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 20
    while "point 2/" not in (runner.state.current or ""):
        assert time.monotonic() < deadline
        time.sleep(0.02)
    st.request_stop(project.backend.out_dir)
    thread.join(timeout=20)
    (folder,) = project.queue.completed()
    record = json.loads((folder / "result.json").read_text("utf-8"))
    assert record["status"] == st.STUDY_STOPPED
    assert not folder.name.endswith("_failed")
    points = json.loads((folder / sw.POINTS_FILE).read_text("utf-8"))
    assert 2 <= len(points) < len(WINDOW)
    assert "requeue to run again" in record["message"]
    assert project.need_state(job_id) == "stopped"  # not done: needs wait


def test_a_killed_runner_marks_the_study_interrupted(project):
    job_id = project.add(_task(project))
    folder = project.queue.start(project.queue.claim(job_id), job_id)
    st.write_json(folder / st.RESULT_FILE, {"id": job_id, "status": st.RUNNING})
    Runner(project).run()
    (done,) = project.queue.completed()
    record = json.loads((done / "result.json").read_text("utf-8"))
    assert record["status"] == "failed" and record["interrupted"] is True


# -- the anticrossing fit ---------------------------------------------------------


def test_the_anticrossing_of_the_toy_is_found(project):
    job_id = _sweep(project, {"A_value": WINDOW}, analysis=FIT)
    assert project.job(job_id).declared_outputs["Lc"]["unit"] == "um"
    assert project.job(job_id).declared_outputs["slope"]["unit"] == "Hz/um"
    Runner(project).run()
    (record,) = _runs(project).values()
    assert record["status"] == "done", record["message"]
    values = record["values"]
    assert values["RO1_RF1_g"]["value"] == pytest.approx(12.16e6, rel=1e-3)
    assert values["Lc"]["value"] == pytest.approx(8222.8, abs=0.1)
    assert values["slope"]["value"] == pytest.approx(0.8645e6, rel=1e-3)
    assert values["f0"]["value"] == pytest.approx(7.0e9 - 0.0, rel=1e-4)
    assert values["bracketed"]["value"] is True
    # Judged against the 5% tolerance: +3.1%.
    assert record["judged"]["RO1_RF1_g"]["deviation"] == pytest.approx(0.031, abs=1e-3)
    assert record["message"].startswith("RO1_RF1_g +3.1%")


def test_a_window_that_misses_the_crossing_says_where_to_look(project):
    far = [f"{float(x[:-2]) - 120}um" for x in WINDOW]
    _sweep(project, {"A_value": far}, analysis=FIT, on_failure="continue")
    Runner(project).run()
    (record,) = _runs(project).values()
    assert record["status"] == "failed"
    assert "not bracketed" in record["message"]
    shifted = [float(v.split()[0]) for v in record["retry_with"]["sweep"]["A_value"]]
    assert sum(shifted) / len(shifted) == pytest.approx(8222.8, abs=1.0)


def test_the_fit_alone():
    records = [
        {
            "values": {"L": f"{x} um"},
            "parameters": {
                "a_freq": 7.0e9 + 0.5e6 * (x - 100),
                "b_freq": 7.0e9 + 0.5e6 * (x - 100) + 20e6 + 0.2e6 * abs(x - 100),
                "spur_freq": 4.8e9,
            },
        }
        for x in range(80, 121, 5)
    ]
    found = analyses.anticrossing(records, "L", near=7.0e9, plot=False)
    assert "outputs" in found
    assert not analyses.anticrossing(records[:3], "L", near=7.0e9)["ok"]


def test_the_path_length_counts_the_point_folder(project):
    project.backend.path_limit = 10
    project.backend.solver_files = ("a.aedt",)
    job_id = project.add(_task(project), {"sweep": {"A_value": [1, 2]}})
    assert "point_99/a.aedt" in " ".join(project.warnings(job_id))


@pytest.mark.parametrize("differs, refused", [("A_value", False), ("B_value", True)])
def test_a_sweeps_own_variables_are_not_compared(project, differs, refused):
    """The same-values rule leaves out what a sweep swept (plan 3.4)."""
    project.backend.params = {"RO1_RF1_g": 11.795e6, "C": -3.0}
    project.backend.specs = {
        "RO1_RF1_g": {"tolerance": 0.05, "unit": "Hz"},
        "C": {"unit": "fF"},
    }
    task = _task(project)
    spec = parse_sequence(
        {
            "studies": [
                {
                    "task": task,
                    "name": "sweep",
                    "settings": {"sweep": {"A_value": WINDOW}},
                    "analysis": FIT,
                },
                {"task": task, "name": "q3d", "needs": ["sweep"]},
                {
                    "task": task,
                    "name": "correct",
                    "needs": ["sweep", "q3d"],
                    "on_failure": "continue",
                    "parameter_targets": {
                        "C": "=r['q3d']['value'] * fF * p['RO1_RF1_g'] "
                        "/ r['sweep']['RO1_RF1_g']"
                    },
                },
            ]
        },
        "tune",
    )
    sweep_id, q3d_id, correct_id = project.add_sequence(spec)
    _set_task(project, sweep_id, anticrossing=TOY)
    other = {"A_value": "9000um", "B_value": "1um"}
    other[differs] = "9000um" if differs == "A_value" else "2um"
    (project.queue.folder(q3d_id) / "design_variables.json").write_text(
        json.dumps(other), "utf-8"
    )
    assert project.problems(correct_id) == []
    Runner(project).run()
    record = next(
        r for name, r in _runs(project).items() if name.startswith(correct_id)
    )
    if refused:
        assert record["status"] == "failed"
        assert "describe different chips" in record["message"]
    else:
        assert record["status"] == "done", record["message"]


def test_a_sweep_runs_through_a_worker_as_the_command_line_runs_it(tmp_path):
    """``run`` keeps each project in a worker process: what the sweep needs
    of the backend (its values file, its methods) must cross over."""
    from qdesignoptimizer.sequencer.engine.workspace import open_workspace

    folder = tmp_path / "w"
    folder.mkdir()
    (folder / "sequencer.py").write_text(
        "from pathlib import Path\n"
        "from qdesignoptimizer.sequencer.backends.fake import FakeBackend\n"
        "def make_backend():\n"
        "    return FakeBackend(Path(__file__).parent)\n",
        "utf-8",
    )
    (folder / "store.json").write_text(json.dumps({"A_value": "8000um"}), "utf-8")
    workspace = open_workspace([folder / "sequencer.py"], isolate=True)
    try:
        (project,) = workspace.projects.values()
        assert type(project.backend).__name__ == "RemoteBackend"
        assert project.backend.values_file == "design_variables.json"
        job_id = project.add(
            _task(project), {"sweep": {"A_value": ["8100um", "8200um"]}}
        )
        _set_task(project, job_id, anticrossing=TOY)
        Runner(workspace).run()
        (done,) = project.queue.completed()
        points = json.loads((done / sw.POINTS_FILE).read_text("utf-8"))
        assert [p["status"] for p in points] == ["done", "done"], points
        assert points[1]["parameters"]["upper_freq"] > 0
    finally:
        workspace.close()


def test_each_points_expressions_see_its_own_values(project):
    """A point is built from the files as queued: its "=" values are
    filled with the point's swept value, not the study's."""
    project.backend.params = {"f": 1.0}
    project.backend.specs = {"f": {"unit": "Hz"}}
    job_id = project.add(
        _task(project),
        {"sweep": {"A_value": ["8100um", "8200um"]}},
        parameter_targets={"f": "=v['A_value'] * 1000 * Hz/um"},
    )
    assert project.problems(job_id) == []
    Runner(project).run()
    (done,) = project.queue.completed()
    got = [
        yaml.safe_load((done / f"point_0{n}" / "parameter_targets.yaml").read_text())[
            "f"
        ]
        for n in (1, 2)
    ]
    assert got == [pytest.approx(8.1e6), pytest.approx(8.2e6)]


def test_a_sweep_with_checks_is_refused(project):
    job_id = project.add(
        _task(project), {"sweep": {"A_value": ["8100um"]}}, checks=["on_target"]
    )
    assert "a sweep is not judged: set checks: []" in " ".join(project.problems(job_id))


# -- the GUI ---------------------------------------------------------------------


def test_the_gui_shows_a_sweep_its_analysis_and_reanalyses_it(project):
    from qdesignoptimizer.sequencer.app.layout import (
        _job_form,
        _result_view,
        _setting_names,
        _setting_text,
    )
    from qdesignoptimizer.sequencer.app.queue_state import Bridge

    job_id = _sweep(project, {"A_value": WINDOW}, analysis=FIT)
    bridge = Bridge(project=project)
    form = str(_job_form(bridge.details("queue", job_id)["job"]))
    assert "analysis (set it with add --analysis" in form and "Lc: um ± error" in form
    Runner(project).run()
    (folder,) = project.queue.completed()
    data = bridge.details("completed", folder.name)
    view = str(_result_view(data))
    assert "sweep points (8)" in view and "8167 um" in view
    assert "btn-reanalyse" in view
    assert bridge.reanalyse(folder.name).startswith(f"reanalysed {folder.name}: held")
    # Settings read back as written; a sweep can be added to any study.
    assert _setting_text({"A": ["8100um"]}) == "{A: [8100um]}"
    assert _setting_text("on") == "'on'"
    assert _setting_text(3) == "3"
    assert "sweep" in _setting_names({"settings": {}}, ["iterations"])


def test_a_finished_runners_last_wait_message_is_not_shown():
    from qdesignoptimizer.sequencer.app.layout import runner_banner

    stale = {"status": "finished", "alive": False, "message": "waiting for a decision"}
    assert "waiting for a decision" not in str(runner_banner({"runner": stale}))
    aborted = {"status": "aborted", "alive": False, "message": "x failed"}
    assert "x failed" in str(runner_banner({"runner": aborted}))


@pytest.mark.parametrize("backend_kind", ["fake", "qdo"])
def test_every_plain_attribute_crosses_the_worker(tmp_path, backend_kind):
    """What the engine reads of a backend with getattr reads the same
    through the worker (a missing one read as None broke real sweeps)."""
    import pickle

    from qdesignoptimizer.sequencer.backends.fake import FakeBackend
    from qdesignoptimizer.sequencer.engine.worker import _describe, _portable_value

    if backend_kind == "qdo":
        pytest.importorskip("qdesignoptimizer")
        from qdesignoptimizer.sequencer.backends.qdo import QDOBackend

        from .test_qdo_backend import TinyProject

        backend = QDOBackend(TinyProject(tmp_path))
    else:
        backend = FakeBackend(tmp_path)
    sent = _describe(backend)
    for name in dir(backend):
        if name.startswith("_") or name in sent["methods"]:
            continue
        value = getattr(backend, name)
        if callable(value):
            continue
        try:
            pickle.dumps(value)
        except Exception:  # noqa: BLE001 -- cannot cross: fine to stay
            continue
        if not _portable_value(value):
            continue  # an object of the adapter's own module stays behind
        assert name in sent["values"], name
    assert sent["values"]["values_file"] == "design_variables.json"


def test_a_requeued_sweep_solves_only_the_points_it_lacks(project):
    job_id = _sweep(project, {"A_value": WINDOW[:4]})
    path = project.queue.folder(job_id) / "job.yaml"
    job = yaml.safe_load(path.read_text("utf-8"))
    job["settings"]["seconds"] = 0.3
    path.write_text(yaml.safe_dump(job), "utf-8")
    runner = Runner(project)
    thread = threading.Thread(target=runner.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 20
    while "point 2/" not in (runner.state.current or ""):
        assert time.monotonic() < deadline
        time.sleep(0.02)
    st.request_stop(project.backend.out_dir)
    thread.join(timeout=20)
    assert not thread.is_alive()
    (stopped,) = project.queue.completed()
    first = json.loads((stopped / sw.POINTS_FILE).read_text("utf-8"))
    assert json.loads((stopped / "result.json").read_text())["outcome"] == "stopped"
    project.queue.requeue(stopped, project.words)
    before = len([c for c in project.backend.calls if c[0] == "run"])
    Runner(project).run()
    after = len([c for c in project.backend.calls if c[0] == "run"])
    done = next(p for p in project.queue.completed() if p != stopped)
    points = json.loads((done / sw.POINTS_FILE).read_text("utf-8"))
    assert [p["status"] for p in points] == ["done"] * 4
    reused = [p for p in points if p.get("reused_from")]
    assert len(reused) == len(first) and after - before == 4 - len(first)
    assert json.loads((done / "result.json").read_text())["outcome"] == "done"


def test_the_anticrossing_plot_is_saved(tmp_path):
    """A real run draws the fit: the figure the analysis returns lands in
    the study's folder."""
    from qdesignoptimizer.sequencer.engine import analysis as an

    records = []
    for x in (8167, 8187, 8207, 8217, 8227, 8237, 8257, 8277):
        d = -0.8645e6 * (x - 8222.8)
        half = (d**2 / 4 + 12.16e6**2) ** 0.5
        records.append(
            {
                "values": {"L": f"{x} um"},
                "parameters": {
                    "a_freq": 7e9 + d / 2 - half,
                    "b_freq": 7e9 + d / 2 + half,
                },
            }
        )
    spec = {
        "function": "qdesignoptimizer.sequencer.analyses:anticrossing",
        "args": {"var": "L", "near": 7e9},
    }
    declared = an.declare(spec, {"L": "um"})
    found = an.run(spec, records, declared, tmp_path)
    assert found["ok"], found["message"]
    assert (tmp_path / "anticrossing.png").stat().st_size > 1000
    assert str(tmp_path / "anticrossing.png") in found["pictures"]


def test_points_keep_the_studys_targets_and_fill_their_own(tmp_path):
    study = tmp_path / "s"
    (study / "inputs").mkdir(parents=True)
    (study / "design_variables.json").write_text(json.dumps({"A": "1um"}), "utf-8")
    (study / "parameter_targets.yaml").write_text(
        yaml.safe_dump({"g": 1.0, "f": 2.0}), "utf-8"
    )
    (study / "inputs" / "parameter_targets.yaml").write_text(
        yaml.safe_dump({"f": "=v['A'] * Hz/um"}), "utf-8"
    )
    point = sw.make_point(
        study,
        1,
        {"A": "5um"},
        ["parameter_targets.yaml", "design_variables.json"],
        "design_variables.json",
        "parameter_targets.yaml",
    )
    params = yaml.safe_load((point / "parameter_targets.yaml").read_text("utf-8"))
    assert params == {"g": 1.0, "f": "=v['A'] * Hz/um"}


def test_an_exact_requeue_of_a_sweep_is_refused(project):
    _sweep(project, {"A_value": ["8100um", "8200um"]})
    Runner(project).run()
    (done,) = project.queue.completed()
    with pytest.raises(Exception, match="requeue it fresh"):
        project.queue.requeue(done, project.words, exact=True)


def test_a_qdo_sweep_declares_only_its_analysis_outputs(tmp_path):
    pytest.importorskip("qdesignoptimizer")
    from qdesignoptimizer.sequencer.backends.qdo import QDOBackend
    from qdesignoptimizer.sequencer.engine.project import Project

    from .test_qdo_backend import LENGTH, TinyProject

    project = Project(QDOBackend(TinyProject(tmp_path)))
    plain = project.job(project.add("X.freq")).declared_outputs
    assert "resonator_x_freq" in plain
    swept = project.job(
        project.add("X.freq", {"sweep": {LENGTH: ["5000um", "5100um"]}})
    ).declared_outputs
    assert "resonator_x_freq" not in swept
