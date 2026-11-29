"""The fixes the hand-run Purcell filter tune-ups turned up (plan section 9)."""

from __future__ import annotations

import io
import json
import threading
import time

import pytest
import yaml

from qdesignoptimizer.sequencer.engine import cli
from qdesignoptimizer.sequencer.engine import state as st
from qdesignoptimizer.sequencer.engine.queue import QueueError
from qdesignoptimizer.sequencer.engine.runner import Runner

from .helpers import make_project, store

ADAPTER = (
    "from qdesignoptimizer.sequencer.backends.fake import FakeBackend\n"
    "from pathlib import Path\n"
    "def make_backend():\n"
    "    return FakeBackend(Path(__file__).parent)\n"
)


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    made = make_project(tmp_path / "p")
    (made.root / "sequencer.py").write_text(ADAPTER, "utf-8")
    return made


def _cli(project, *args):
    return cli.main([str(project.root / "sequencer.py"), *args])


def _task(project):
    return project.backend.catalog().tasks[0].key


# -- 9.2 a value worked out outside a study, with a record -------------------


def test_set_values_writes_and_records_who_and_why(project):
    project.backend.store_path.write_text(
        json.dumps({"A_value": "8134.18um", "B_value": 0.0}), "utf-8"
    )
    changed = project.set_values(
        "", {"A_value": "8245.95um"}, why="Lc + Delta/s from sweep 1", by="claude"
    )
    assert changed == {"A_value": "8245.95um"}
    assert store(project)["A_value"] == "8245.95um"
    meta = json.loads((project.root / "store.meta.json").read_text("utf-8"))
    latest = meta["A_value"]["latest"]
    assert (latest["set_by"], latest["why"]) == ("claude", "Lc + Delta/s from sweep 1")
    assert latest["previous"] == "8134.18um"
    assert project.set_values("", {"A_value": "8245.95um"}) == {}


def test_set_values_refuses_unknown_names_and_other_dimensions(project):
    project.backend.store_path.write_text(
        json.dumps({"A_value": "110um", "B_value": 0.0}), "utf-8"
    )
    with pytest.raises(QueueError, match=r"not in the project's store: \['C'\]"):
        project.set_values("", {"C": 1})
    with pytest.raises(QueueError, match="not of the dimension"):
        project.set_values("", {"A_value": "7GHz"})
    project.set_values("", {"A_value": "0.12mm"})  # another unit, same dimension
    assert store(project)["A_value"] == "0.12mm"


def test_campaign_set_from_the_command_line(project, capsys):
    assert _cli(project, "campaign", "new", "tuneup") == 0
    assert _cli(project, "campaign", "set", "tuneup", "A_value=2.5") == 2
    assert "needs --why" in capsys.readouterr().err
    assert _cli(project, "campaign", "set", "tuneup", "A_value=2.5", "--why", "w") == 0
    assert "set in campaigns/tuneup/store.json store: A_value=2.5" in (
        capsys.readouterr().out
    )
    assert project.store_values("tuneup")["A_value"] == "2.5"
    assert store(project)["A_value"] == 0.0  # the project's is untouched
    # No campaign: the project's store.
    assert _cli(project, "campaign", "set", "B_value=1", "--why", "w") == 0
    assert store(project)["B_value"] == "1"


# -- 9.3 wait says what is running -------------------------------------------


def test_wait_says_still_queued_at_its_timeout(project, capsys):
    assert _cli(project, "add", _task(project)) == 0
    added = capsys.readouterr().out.split("queued ")[1].strip()
    assert _cli(project, "wait", added, "--timeout", "0") == 3
    assert f"timed out; still queued: {added}" in capsys.readouterr().out


# -- 9.4 and 9.7 several studies in one call; simulation only ----------------


def test_add_queues_one_study_per_values_file(project, tmp_path, capsys):
    files = []
    for n, value in enumerate((1.5, 2.5, 3.5)):
        path = tmp_path / f"v{n}.json"
        path.write_text(json.dumps({"A_value": value}), "utf-8")
        files.append(str(path))
    assert _cli(project, "add", _task(project), "--values", *files) == 0
    out = capsys.readouterr().out.strip().splitlines()
    ids = out[-1].removeprefix("queued ").split(", ")
    assert len(ids) == 3 and project.queue.ids() == ids
    values = [
        json.loads(
            (project.queue.folder(i) / "design_variables.json").read_text("utf-8")
        )["A_value"]
        for i in ids
    ]
    assert values == [1.5, 2.5, 3.5]


def test_add_refuses_values_that_are_not_a_mapping(project, tmp_path, capsys):
    path = tmp_path / "bad.json"
    path.write_text("[1, 2]", "utf-8")
    assert _cli(project, "add", _task(project), "--values", str(path)) == 1
    assert "not a JSON mapping" in capsys.readouterr().err
    assert project.queue.ids() == []


def test_simulation_only_needs_a_backend_that_can(project, capsys):
    assert _cli(project, "add", _task(project), "--simulation-only") == 1
    assert "cannot make a simulation-only" in capsys.readouterr().err


# -- 9.9 run --keep ----------------------------------------------------------


def test_run_keep_waits_for_more_and_stops_on_request(project):
    runner = Runner(project, keep=True)
    thread = threading.Thread(target=runner.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while "waiting for more" not in runner.state.message:
        assert time.monotonic() < deadline, runner.state.message
        time.sleep(0.05)
    job_id = project.add(_task(project))
    while project.queue.ids():
        assert time.monotonic() < deadline
        time.sleep(0.05)
    st.request_stop(project.backend.out_dir)
    thread.join(timeout=10)
    assert not thread.is_alive()
    (done,) = project.queue.completed()
    assert done.name.startswith(job_id)
    assert runner.state.status == st.STOPPED


# -- 9.1 and 9.5 study-local parameter targets; dummy modes (QDO) ------------


def test_a_study_may_add_its_capacitances_and_a_dummy_modes_frequency(tmp_path):
    pytest.importorskip("qdesignoptimizer")
    from qdesignoptimizer.sequencer.backends.qdo import QDOBackend
    from qdesignoptimizer.sequencer.engine.project import Project

    from .test_qdo_backend import TinyProject

    qdo = TinyProject(tmp_path)
    project = Project(QDOBackend(qdo))
    job_id = project.add("X.freq")
    folder = project.queue.folder(job_id)
    study = yaml.safe_load((folder / "ministudy.yaml").read_text("utf-8"))
    study["args"]["modes"].append("spare_1")
    (folder / "ministudy.yaml").write_text(yaml.safe_dump(study), "utf-8")
    (folder / "parameter_targets.yaml").write_text(
        yaml.safe_dump(
            {
                "res_x_to_tee_capacitance": -2.9,
                "spare_1_freq": 4.9e9,  # a dummy mode, to sort by
            }
        ),
        "utf-8",
    )
    assert project.problems(job_id) == []
    (folder / "parameter_targets.yaml").write_text(
        yaml.safe_dump({"spare_2_freq": 4.9e9, "RO1_RF1_g": 1.0}), "utf-8"
    )
    problems = " | ".join(project.problems(job_id))
    assert "the project has no target ['RO1_RF1_g', 'spare_2_freq']" in problems


def test_a_simulation_only_qdo_study_keeps_its_entries_off(tmp_path):
    pytest.importorskip("qdesignoptimizer")
    from qdesignoptimizer.sequencer.backends.qdo import QDOBackend
    from qdesignoptimizer.sequencer.engine.project import Project

    from .test_qdo_backend import TinyProject

    project = Project(QDOBackend(TinyProject(tmp_path)))
    job_id = project.add("X.freq", simulation_only=True)
    text = (project.queue.folder(job_id) / "opt_targets.yaml").read_text("utf-8")
    assert text.startswith("# OptTargets for X.freq")
    entries = yaml.safe_load(text)["targets"]
    assert entries and all(e["active"] is False for e in entries)


# -- 9.8 a capacitance study reports what its target entries name -----------


def test_capacitances_named_by_target_entries_are_read_from_the_matrix():
    pytest.importorskip("qdesignoptimizer")
    import pandas as pd

    from qdesignoptimizer.sequencer.backends.qdo import _named_capacitances

    nets = ["ground", "comb_3", "inner_pad"]
    matrix = pd.DataFrame(
        [[200.0, -15.0, -14.0], [-15.0, 1217.4, -2.999], [-14.0, -2.999, 1222.7]],
        index=nets,
        columns=nets,
    )
    entry = {
        "name": "RO1_RF1_Cg",
        "active": False,  # switched off: still reported
        "target_param_type": "capacitance",
        "involved_modes": ["comb_3", "inner_pad"],
        "design_var": "design_var_coupl_length",
        "design_var_constraint": {"larger_than": "55um", "smaller_than": "220um"},
        "prop_to": "v['design_var_coupl_length']",
    }
    found = _named_capacitances([entry], [{"capacitance_matrix": [matrix]}])
    assert found == {
        "comb_3_to_inner_pad_capacitance": -2.999,
        "comb_3_to_comb_3_capacitance": 1217.4,
        "inner_pad_to_inner_pad_capacitance": 1222.7,
    }
    assert _named_capacitances([entry], [{}]) == {}
