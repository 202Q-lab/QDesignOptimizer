"""An analysis as a form, a sequence's studies' own settings, what a study
waits for, a project's design variables, and long lists of completed
studies (``app/study_fields.py`` and what it is used by)."""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import pytest
import yaml

from qdesignoptimizer.orchestrator import analyses
from qdesignoptimizer.orchestrator.app import layout, study_fields
from qdesignoptimizer.orchestrator.app.callbacks import _rows_from, _unsaved
from qdesignoptimizer.orchestrator.app.queue_state import Bridge, GuiError
from qdesignoptimizer.orchestrator.engine import loop as lp
from qdesignoptimizer.orchestrator.engine import report as rp
from qdesignoptimizer.orchestrator.engine.analysis import available
from qdesignoptimizer.orchestrator.engine.runner import Runner
from qdesignoptimizer.orchestrator.engine.workspace import open_workspace

from .helpers import make_project
from .test_loops import FIT, TOY, _repeat

SHIPPED = "qdesignoptimizer.orchestrator.analyses"
DEMO = (
    Path(__file__).resolve().parents[2]
    / "tutorials"
    / "example_simulation_orchestrator"
    / "demo"
    / "chip_qdo"
)


@pytest.fixture
def bridge(tmp_path):
    made = make_project(tmp_path / "p")
    made.backend.store_path.write_text(
        json.dumps({"A_value": "8000um", "B_value": "120um"}), "utf-8"
    )
    made.backend.params = {"RO1_RF1_g": 11.795e6, "RO1_RF1_delta": 20e6}
    made.backend.specs = {
        "RO1_RF1_g": {"tolerance": 0.05, "unit": "Hz"},
        "RO1_RF1_delta": {"unit": "Hz"},
    }
    made.backend.toy = dict(TOY)
    return Bridge(project=made)


# -- an analysis ---------------------------------------------------------------


def test_the_analyses_of_a_module_say_their_arguments():
    found = {a["name"]: a for a in available([SHIPPED, "no.such.module"])}
    assert set(found) == {"last", "anticrossing"}
    args = {a["name"]: a for a in found["anticrossing"]["args"]}
    assert args["var"]["required"] and args["var"]["kind"] == "variable"
    assert not args["near"]["required"] and args["drop_lowest"]["default"] == 1
    assert found["last"]["function"] == f"{SHIPPED}:last"
    assert "``" not in found["last"]["about"]
    # Every argument described is one the function takes.
    for fn in (analyses.last, analyses.anticrossing):
        named = {a["name"] for a in found[fn.__name__]["args"]}
        assert set(fn.ARGS) <= named


def test_an_analysis_is_composed_from_its_fields(bridge):
    (job_id,) = _queued(bridge)
    choices = bridge.details("queue", job_id)["analysis_choices"]
    assert choices["variables"] == ["A_value", "B_value"]
    assert "RO1_RF1_g" in choices["parameters"]
    function = FIT["function"]
    text, wrong = study_fields.compose(function, [], [], choices, "")
    assert wrong == "give var" and study_fields.read(text)["function"] == function
    names = ["var", "near", "output", "plot"]
    text, wrong = study_fields.compose(
        function, names, ["A_value", "7e9", "", "false"], choices, text
    )
    assert wrong == ""
    assert study_fields.read(text) == {
        "function": function,
        "args": {"var": "A_value", "near": 7.0e9, "plot": False},
    }
    # The same said again leaves the text as it is written.
    written = f"args: {{var: A_value}}, function: '{function}'"
    assert study_fields.compose(function, ["var"], ["A_value"], choices, written) == (
        written,
        "",
    )
    # A mapping is typed without its braces; none has no text.
    text, _ = study_fields.compose(
        f"{SHIPPED}:last", ["parameters"], ["a: Hz, b: fF"], choices, ""
    )
    assert study_fields.read(text)["args"] == {"parameters": {"a": "Hz", "b": "fF"}}
    _, wrong = study_fields.compose(
        f"{SHIPPED}:last", ["parameters"], ["a b"], choices, ""
    )
    assert "parameters: write name: value pairs" in wrong
    assert study_fields.compose(None, names, ["x"] * 4, choices, text) == ("", "")


def test_a_field_that_does_not_read_is_not_saved(bridge):
    (job_id,) = _queued(bridge)
    written = study_fields.flow({**FIT, "args": {"var": "A_value", "near": 7.0e9}})
    bridge.save_job(job_id, {"analysis": written})
    choices = bridge.details("queue", job_id)["analysis_choices"]
    fields = FIT["function"], ["var", "near"]
    text, wrong = study_fields.compose(*fields, ["A_value", "[7e9"], choices, written)
    assert "near: '[7e9' cannot be read" in wrong
    with pytest.raises(GuiError, match="not saved: analysis: near: .* cannot be read"):
        bridge.save_job(job_id, {"analysis": text})
    assert bridge.project.job(job_id).analysis["args"]["near"] == 7.0e9
    # Drawn again, it shows what was typed and what is wrong with it.
    form = str(study_fields.analysis_form("ajf", 0, text, choices))
    assert "value='[7e9'" in form and "cannot be read" in form
    # Typed as it was, the text is as it was.
    again = study_fields.compose(*fields, ["A_value", "7000000000.0"], choices, text)
    assert again == (written, "")


def test_another_field_leaves_a_text_a_text():
    args = {"a": "yes", "b": "1:30", "c": "x: y", "d": "#1", "n": 1}
    before = study_fields.flow({"function": "m:f", "args": args})
    shown = ["yes", "1:30", "x: y", "#1", "2"]
    text, wrong = study_fields.compose("m:f", list(args), shown, {}, before)
    assert wrong == ""
    assert study_fields.read(text)["args"] == {**args, "n": 2}


def test_an_analysis_the_fields_cannot_show_is_shown_as_text():
    assert study_fields.read("function: m:f, more: 1") is None
    form = str(study_fields.analysis_form("ajf", 0, "function: m:f, more: 1", {}))
    assert "function: m:f, more: 1" in form
    # One no module of the project has stays picked, its arguments shown.
    form = str(
        study_fields.analysis_form("ajf", 0, "function: m:f, args: {odd: 3}", {})
    )
    assert "'m:f'" in form and "'name': 'odd'" in form


def _queued(bridge, task="B.measure") -> list[str]:
    bridge.add("task", task)
    return bridge.project.queue.ids()


def test_a_study_is_given_an_analysis_in_its_settings(bridge):
    (job_id,) = _queued(bridge)
    job = bridge.details("queue", job_id)["job"]
    text = study_fields.flow(FIT)
    assert bridge.save_job(job_id, {"analysis": text}).startswith("saved")
    saved = bridge.project.job(job_id)
    assert saved.analysis == FIT
    # Its outputs are declared with it, for the studies that read them.
    assert {"RO1_RF1_g", "Lc"} <= set(saved.declared_outputs)
    data = bridge.details("queue", job_id)
    assert layout.job_fields(data["job"])["analysis"] == text
    shown = str(layout.details(data, {}, True))
    assert "gives Lc (um) ± error" in shown
    # Refused with what is wrong, nothing written.
    for bad, said in (
        (f"function: '{FIT['function']}'", "the analysis needs var"),
        ("function: 'no.module:f'", "not saved"),
        ("function: [", "not read as name: value pairs"),
    ):
        with pytest.raises(GuiError, match=said):
            bridge.save_job(job_id, {"analysis": bad})
    assert bridge.project.job(job_id).analysis == FIT
    # And taken off again.
    bridge.save_job(job_id, {"analysis": ""})
    saved = bridge.project.job(job_id)
    assert not saved.analysis
    assert saved.declared_outputs == job["declared_outputs"]


# -- what a study waits for -----------------------------------------------------


def test_a_study_waits_for_what_is_picked(bridge):
    (first,) = _queued(bridge, "A.calibrate")
    bridge.add("task", "B.measure", needs=[first])
    second = bridge.project.queue.ids()[1]
    assert bridge.project.job(second).needs == [first]
    bridge.park(first)
    waits = {
        o["value"]: o["label"] for o in bridge.details("queue", second)["waitable"]
    }
    assert waits == {first: f"{first} (on hold)"}
    # Not for one that waits for it: neither would start.
    held = bridge.hold_key_of(first)
    assert bridge.details("hold", held)["waitable"] == []
    bridge.save_job(second, {"needs": []})
    assert bridge.project.job(second).needs == []
    orig = {"job": {"needs": ["a", "b"]}}
    ids = [{"name": "needs"}]
    assert _unsaved({}, [["b", "a"]], ids, orig) == []
    assert _unsaved({}, [["a"]], ids, orig) == ["the study settings"]


def test_a_study_is_not_offered_a_loop_that_waits_for_it(bridge):
    (first,) = _queued(bridge, "B.measure")
    bridge.project.sequence_dir.mkdir(exist_ok=True)
    (bridge.project.sequence_dir / "tune_g.yaml").write_text(
        yaml.safe_dump({"version": 1, "name": "Tune g", "repeat": _repeat()}), "utf-8"
    )
    bridge.add("sequence", "tune_g", needs=[first])
    bridge.add("task", "A.calibrate", needs=["L01"])
    of_loop, last = (i for i in bridge.project.queue.ids() if i != first)

    def offered(one):
        return {o["value"] for o in bridge.details("queue", one)["waitable"]}

    assert offered(first) == set()
    assert offered(of_loop) == {first}  # not last, which waits for the loop
    assert offered(last) == {first, "L01", of_loop}


def test_a_sequence_and_a_loop_wait_for_what_is_picked(bridge):
    (first,) = _queued(bridge, "B.measure")
    bridge.add("sequence", "full_A", needs=[first])
    jobs = [bridge.project.job(i) for i in bridge.project.queue.ids()[1:]]
    assert len(jobs) == 2 and all(first in j.needs for j in jobs)
    bridge.project.sequence_dir.mkdir(exist_ok=True)
    (bridge.project.sequence_dir / "tune_g.yaml").write_text(
        yaml.safe_dump({"version": 1, "name": "Tune g", "repeat": _repeat()}), "utf-8"
    )
    bridge.add("sequence", "tune_g", needs=[first])
    snap = bridge.snapshot()
    (row,) = (r for r in snap["rows"] if r.get("loop_id"))
    assert bridge.project.job(row["id"]).needs == [first]
    # The Add bar offers the loop too, and says what a lone study does.
    offered = [o["value"] for o in layout.add_needs_options(snap, "task:B.measure")]
    assert offered[0] == "L01" and first in offered
    assert "writes nothing back" in layout.add_note("task:B.measure")
    assert layout.add_note("sequence:full_A") == layout.add_note(None) == ""


def test_the_add_bar_offers_only_its_projects_studies():
    snap = {
        "multi": True,
        "rows": [{"id": "a/x-1"}, {"id": "b/x-2"}],
        "held": [{"id": "a/@hold/x-3"}],
        "loops": [{"key": "a/L01", "label": "tune", "active": False}],
    }
    assert layout.add_needs_options(snap, None) == []
    assert layout.add_needs_options(snap, "task:a/T") == [
        {"label": "x-1 (queued)", "value": "a/x-1"},
        {"label": "x-3 (on hold)", "value": "a/x-3"},
    ]
    # A pick that started, ran or was removed meanwhile is still waited for.
    ran = {"id": "x-1", "name": "a/x-1_2026-12-03T10-00-00"}
    picked = ["a/x-1", "a/x-9", "b/x-2"]
    for rows, where in (("running", "running"), ("completed", "has run")):
        now = {"multi": True, rows: [ran]}
        said = layout.add_needs_options(now, "task:a/T", picked)
        assert said == [
            {"label": f"x-1 ({where})", "value": "a/x-1"},
            {"label": "x-9 (not in the queue)", "value": "a/x-9"},
        ]


# -- a sequence's studies -------------------------------------------------------


def test_a_parameter_targets_name_that_is_no_text_is_still_said():
    said = study_fields.own_summary({"parameter_targets": {1: 2}})
    assert said == "parameter targets: 1"


def test_what_a_study_of_a_sequence_has_of_its_own():
    extra = {
        "simulation_only": True,
        "checks": [],
        "save": "always",
        "on_failure": "continue",
        "parameter_targets": {"R1_freq": 6.1e9},
        "later": "kept",
    }
    assert study_fields.own_summary(extra) == (
        "simulation only; write back: always; checks: none; "
        "on failure: continue; parameter targets: R1_freq"
    )
    fields = {
        "simulation_only": ["on"],
        "save": layout.SAVE_ALWAYS,
        "on_failure": "continue",
        "checks_own": "own",
        "checks": [],
        "parameter_targets": "R1_freq: 6100000000.0",
    }
    assert study_fields.own_from(fields, extra) == extra  # drawn and read back
    assert study_fields.own_from(
        {**fields, "parameter_targets": "R1_freq: 6.2e9\nR1_kappa: =2 * MHz"}, extra
    )["parameter_targets"] == {"R1_freq": 6.2e9, "R1_kappa": "=2 * MHz"}
    nothing = {"simulation_only": [], "save": "", "on_failure": "", "checks_own": ""}
    assert study_fields.own_from(nothing, extra) == {"later": "kept"}
    assert study_fields.own_from(nothing, {"simulation_only": False}) == {
        "simulation_only": False
    }


def _form(view: dict, **over) -> dict:
    return {**view, **over}


def test_the_sequence_editor_keeps_what_the_file_says(bridge):
    folder = bridge.project.sequence_dir
    folder.mkdir(exist_ok=True)
    raw = {
        "version": 1,
        "name": "Mine",
        "defaults": {"save": True, "on_failure": "abort", "checks": ["on_target"]},
        "studies": [
            {"task": "A.calibrate", "name": "first"},
            {"task": "A.measure", "save": False, "checks": [], "needs": []},
            {"task": "B.measure", "needs": [1], "analysis": FIT},
        ],
    }
    (folder / "mine.yaml").write_text(yaml.safe_dump(raw, sort_keys=False), "utf-8")
    view = bridge.sequence_view("mine")
    assert [s["needs"] for s in view["studies"]] == ["", "nothing", "1"]
    page = str(layout.sequence_editor(view))
    assert "write back: no; checks: none" in page
    bridge.save_sequence("mine", _form(view), overwrite=True)
    assert yaml.safe_load((folder / "mine.yaml").read_text("utf-8")) == raw
    # Its own settings count as an edit.
    was = layout.sequence_fields(view)
    view["studies"][0]["extra"] = {"save": False}
    assert layout.sequence_fields(view) != was


def test_the_loop_editor_shows_the_file_it_saves(bridge):
    folder = bridge.project.sequence_dir
    folder.mkdir(exist_ok=True)
    repeat = _repeat()
    repeat["studies"][0].update({"simulation_only": True, "checks": []})
    raw = {"version": 1, "name": "Tune g", "defaults": {"settings": {"seconds": 1}}}
    (folder / "tune_g.yaml").write_text(
        yaml.safe_dump({**raw, "repeat": repeat}, sort_keys=False), "utf-8"
    )
    view = bridge.sequence_view("tune_g")
    layout.sequence_editor(view)
    result = bridge.loop_check({**view, "key": "tune_g"})
    assert result["problems"] == []
    assert "stops when RO1_RF1_g is within 5%" in result["notes"]
    assert result["outputs"] == [
        {"label": "RO1_RF1_g (within 5%)", "value": "RO1_RF1_g"}
    ]
    bridge.save_sequence("tune_g", view, overwrite=True)
    assert result["yaml"] == (folder / "tune_g.yaml").read_text("utf-8")
    saved = yaml.safe_load(result["yaml"])
    assert saved["defaults"]["settings"] == {"seconds": 1}
    (study,) = saved["repeat"]["studies"]
    assert study["simulation_only"] is True and study["checks"] == []


def test_the_rows_of_a_sequence_are_read_with_their_own_settings():
    ids = [
        {"type": "seqrow", "field": "task", "index": 0},
        {"type": "seqrow", "field": "extra", "index": 0},
    ]
    (row,) = _rows_from(["A.measure", None], [None, {"save": True}], ids)
    assert row["task"] == "A.measure" and row["extra"] == {"save": True}


def test_a_loop_is_judged_with_its_opt_targets_own_tolerance(tmp_path):
    """The demo's linewidth opt target says 1%, its project's specs 5%."""
    root = tmp_path / "chip_qdo"
    shutil.copytree(
        DEMO,
        root,
        ignore=shutil.ignore_patterns(
            "out", "design_variables.json", "*.meta.json", "campaigns"
        ),
    )
    workspace = open_workspace([root], isolate=True)  # as the GUI opens it
    try:
        bridge = Bridge(workspace=workspace)
        (project,) = workspace.projects.values()
        own = lp.tolerances_of(project, "R1.linewidth")["resonator_R1_kappa"]
        assert lp.tolerance_text(own) == "1%"
        view = bridge.sequence_view("tune_R1_kappa_loop")
        result = bridge.loop_check({**view, "key": "tune_R1_kappa_loop"})
        assert result["problems"] == []
        assert result["outputs"] == [
            {
                "label": "resonator_R1_kappa (within 1%)",
                "value": "resonator_R1_kappa",
            }
        ]
        names = {a["name"] for a in view["analysis_choices"]["analyses"]}
        assert {"last", "anticrossing"} <= names
        values = bridge.values_view()
        assert "design_var_length_resonator_R1" in values["values"]
    finally:
        workspace.close()


def test_a_tolerance_and_a_verdict_are_said_in_words():
    assert lp.tolerance_text(0.05) == "5%"
    assert lp.tolerance_text({"rel": 0.01}) == "1%"
    assert lp.tolerance_text({"abs": 5e6}) == "5e+06 (absolute)"
    assert lp.shown(lp.CONVERGED) == "on target"
    assert lp.shown("not met") == "not on target"
    assert lp.shown("running") == "running"


# -- design variables -----------------------------------------------------------


def test_a_projects_design_variable_is_set_with_why(bridge):
    page = str(layout.values_view(bridge.values_view()))
    assert "8000um" in page and "you (GUI)" not in page
    text = bridge.set_value("", "A_value", "8100um", "from the last chip")
    assert text == "set A_value = 8100um in the project's design variables"
    data = bridge.values_view()
    assert data["values"]["A_value"] == "8100um"
    assert data["sources"]["A_value"].startswith("you (GUI): from the last chip")
    assert "from the last chip" in str(layout.values_view(data))
    with pytest.raises(GuiError, match="say why"):
        bridge.set_value("", "A_value", "8200um", " ")
    for bad in ("8200,0um", "8OOO um", "abc"):
        with pytest.raises(GuiError, match="A_value .now 8100um.: cannot read"):
            bridge.set_value("", "A_value", bad, "a slip")
    assert bridge.values_view()["values"]["A_value"] == "8100um"


def test_the_design_variables_page_says_whose_they_are(bridge):
    data = {**bridge.values_view(), "project": "chip_b", "multi": True}
    assert "Design variables of chip_b" in str(layout.values_view(data))
    title = layout.details_title({"kind": "values", "key": "chip_b"})
    assert "design variables of chip_b" in str(title)


# -- many completed studies -----------------------------------------------------


def _copies(project, n: int) -> None:
    """``n`` completed studies, copies of the one there is."""
    (done,) = project.queue.completed()
    for k in range(n):
        name = done.name.replace("x-", f"x{k}-", 1)
        shutil.copytree(done, done.with_name(name))


def test_only_the_latest_completed_studies_are_listed(bridge):
    _queued(bridge)
    Runner(bridge.project).run()
    _copies(bridge.project, 29)
    snap = bridge.snapshot()
    assert len(snap["completed"]) == 25 and snap["completed_total"] == 30
    assert layout.section_titles(snap)[2] == "Completed (latest 25 of 30)"
    snap = bridge.snapshot(75)
    assert len(snap["completed"]) == 30
    assert layout.section_titles(snap)[2] == "Completed (30)"
    few = bridge.report_view(limit=10)
    assert len(few["runs"]) == 10 and few["total"] == 30
    assert "Show all 30" in str(layout.report_view(few))
    assert len(bridge.report_runs()["runs"]) == 30
    assert len(rp.completed_runs(bridge.workspace, 5)) == 5


def test_the_completed_folder_is_listed_again_only_when_it_changed(bridge, monkeypatch):
    (job_id,) = _queued(bridge)
    Runner(bridge.project).run()
    queue = bridge.project.queue
    (done,) = queue.completed()
    old = time.time() - 60
    os.utime(queue.completed_dir, (old, old))
    queue._listed = None  # pylint: disable=protected-access
    scans = []
    scandir = os.scandir
    monkeypatch.setattr(os, "scandir", lambda p: scans.append(p) or scandir(p))
    for _ in range(3):
        assert queue.completed() == [done]
        assert queue.runs_of(job_id) == [done]
    assert len(scans) == 1
    # One more is found at once, and so is one renamed.
    extra = done.with_name(done.name.replace("x-", "x9-", 1))
    shutil.copytree(done, extra)
    assert set(queue.completed()) == {done, extra}
    moved = done.with_name(done.name.replace("x-", "x8-", 1))
    extra.rename(moved)
    assert set(queue.completed()) == {done, moved}


def test_a_requeued_study_is_found_with_the_first(bridge):
    (job_id,) = _queued(bridge)
    Runner(bridge.project).run()
    (done,) = bridge.project.queue.completed()
    bridge.requeue(done.name)
    (again,) = bridge.project.queue.ids()
    Runner(bridge.project).run()
    queue = bridge.project.queue
    assert len(queue.runs_of(job_id)) == 2
    assert again == job_id or len(queue.runs_of(again)) == 1
    assert queue.runs_of("x") == []
    assert queue.runs_of_sequence("s001") == []
    assert {job_id, again} <= queue.taken()
