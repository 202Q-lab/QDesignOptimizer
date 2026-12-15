"""Engine, backend and GUI regressions: loops, the modes file, reports,
the command line, the anticrossing fit, the queue, files, units and the
GUI."""

from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from dash import no_update
from dash._callback_context import context_value

from qdesignoptimizer.orchestrator import analyses
from qdesignoptimizer.orchestrator.app import layout, queue_state
from qdesignoptimizer.orchestrator.app.queue_state import Bridge, GuiError
from qdesignoptimizer.orchestrator.app.server import build_app
from qdesignoptimizer.orchestrator.backends import qdo_modes, qdo_templates
from qdesignoptimizer.orchestrator.backends._store import readme_summary
from qdesignoptimizer.orchestrator.backends.qdo_templates import TemplateError
from qdesignoptimizer.orchestrator.engine import campaign as cp
from qdesignoptimizer.orchestrator.engine import cli, flow
from qdesignoptimizer.orchestrator.engine import loop as lp
from qdesignoptimizer.orchestrator.engine import report
from qdesignoptimizer.orchestrator.engine.expressions import Expression
from qdesignoptimizer.orchestrator.engine.job import dump_yaml
from qdesignoptimizer.orchestrator.engine.queue import QueueError
from qdesignoptimizer.orchestrator.engine.runner import Runner
from qdesignoptimizer.orchestrator.engine.sequence import SequenceError, load_sequence
from qdesignoptimizer.orchestrator.engine.worker import RemoteBackend, WorkerError

from .helpers import make_project
from .test_app_callbacks import NO_EDITS, _callback, _triggered
from .test_loops import _chain_spec, _cut_off, _spec, _store
from .test_loops import project as loop_project  # noqa: F401 -- a fixture
from .test_regressions_reports_and_qdo_backend import _flow_run
from .test_report import ADAPTER

# -- loops -----------------------------------------------------------------------

MINE = ["8200um", "8210um", "8220um", "8230um", "8240um"]


@pytest.mark.parametrize("files", [False, True])
def test_a_study_cut_off_then_edited_is_made_again_as_edited(
    loop_project, files  # noqa: F811
):
    project = loop_project
    loop_id = project.add_loop(_spec(max_rounds=1))
    (job_id,) = project.queue.ids()
    _cut_off(project, job_id)  # and its runner with it
    if files:
        lp.set_entry_files(project, loop_id, "sweep", {"task.yaml": "value: 2.0\n"})
    else:
        settings = {"sweep": {"A_value": MINE}}
        lp.edit(project, loop_id, {"entries": {"sweep": {"settings": settings}}})
    lp.advance(project)
    (again,) = project.queue.ids()
    if files:
        text = (project.queue.folder(again) / "task.yaml").read_text("utf-8")
        assert text == "value: 2.0\n"
    else:
        assert project.job(again).settings["sweep"]["A_value"] == MINE
    Runner(project).run()
    assert lp.load(project, loop_id)["status"] == lp.MAX_ROUNDS


@pytest.mark.parametrize("rounds", [1, 3])
def test_a_finally_value_set_by_hand_stands_and_the_loop_is_on_target(
    loop_project, monkeypatch, rounds  # noqa: F811
):
    project = loop_project
    project.set_values("", {"B_value": "97um"})  # on target at once
    loop_id = project.add_loop(_spec(max_rounds=rounds))
    real, done = type(project.backend).run, []

    def run(self, folder, job):
        result = real(self, folder, job)
        if not done:
            done.append(project.set_values("", {"A_value": "8250um"}))
        return result

    monkeypatch.setattr(type(project.backend), "run", run)
    Runner(project).run()
    assert "Resume keeps that" in lp.load(project, loop_id)["message"]
    assert "counts as the step" not in lp.act(project, loop_id, "resume")
    Runner(project).run()
    state = lp.load(project, loop_id)
    assert (state["status"], state["round"]) == (lp.CONVERGED, 1)
    assert "A_value = 8250um set by hand" in state["message"]
    assert _store(project)["A_value"] == "8250um"


@pytest.mark.parametrize("settings", ["iterations 3", ["a"], 5])
def test_settings_that_are_no_mapping_are_refused(loop_project, settings):  # noqa: F811
    loop_id = loop_project.add_loop(_spec())
    with pytest.raises(lp.LoopError, match="setting: value"):
        lp.edit(loop_project, loop_id, {"entries": {"sweep": {"settings": settings}}})


# -- the modes file --------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "# mine\nq: {kind: linc, range: [4, 6], asymmetry: 1.5}\n",
        "q: {kind: sqid",
        "q: x",
    ],
)
def test_a_modes_file_that_does_not_read_is_not_written_over(tmp_path, text):
    path = tmp_path / "modes.yaml"
    path.write_text(text, "utf-8")
    made = qdo_modes.editor(tmp_path, {"q": "transmon"})
    assert made["problem"]
    with pytest.raises(ValueError, match="modes.yaml"):
        qdo_modes.save(tmp_path, made["rows"])
    assert path.read_text("utf-8") == text
    # Nor does the page have rows to send.
    (sent,) = (
        c
        for c in layout.report_modes_editor(made)
        if getattr(c, "id", "") == "report-modes"
    )
    assert sent.data is None


# -- reports ---------------------------------------------------------------------


def test_a_campaign_without_a_row_keeps_its_picture_and_the_rows_their_design():
    def hook(runs, fabrication):
        rows = [[r["id"]] for r in runs if not r["campaign"]]
        return {
            "title": "T",
            "columns": ["Mode"],
            "rows": rows,
            "display": {"columns": ["Mode"], "rows": rows},
            "notes": [],
            "picture": {"png": "", "caption": ""},
            "picture_title": "Frequencies",
        }

    backend = SimpleNamespace(report_table=hook)
    runs = [
        {"project": "p", "campaign": c, "id": i, "folder": "x", "_backend": backend}
        for c, i in (("c", "1"), ("", "2"))
    ]
    made = report.table(runs, {})
    assert made["rows"] == made["display"]["rows"] == [["p", "2"]]
    assert [p["title"] for p in made["pictures"]] == [
        "Frequencies: p · c",
        "Frequencies: p",
    ]
    assert report.table(runs[:1], {}) is None


def test_the_flow_takes_the_own_stores_writer_first():
    runs = [
        _flow_run(1, "", {"a": "5um"}),
        _flow_run(2, "x", {"a": "5um"}, {"a": "5um"}),  # never promoted
        _flow_run(3, "", {}, {"a": "5um"}),
    ]
    edges = {(e["source"], e["target"]) for e in flow.graph(runs)["edges"]}
    assert edges == {("s1", "s2"), ("s1", "s3")}


# -- the command line ------------------------------------------------------------


def test_a_completed_studys_id_is_found_among_several_projects(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    made, refs = {}, []
    for name in "PQ":
        made[name] = make_project(tmp_path / name)
        (made[name].root / "orchestrator.py").write_text(ADAPTER, "utf-8")
        refs.append(str(made[name].root / "orchestrator.py"))
    job_id = made["P"].add("A.measure")
    Runner(made["P"]).run()
    both = [refs[0], "-p", refs[1]]
    assert cli.main([*both, "requeue", job_id]) == 0
    assert made["P"].queue.ids() == [f"{job_id}_r2"]
    assert cli.main([*both, "requeue", "nothing"]) == 1
    assert "no such completed study" in capsys.readouterr().err


# -- the anticrossing fit ----------------------------------------------------------


def test_a_retrys_window_has_the_points_that_were_left_out():
    records = []
    for n, x in enumerate(range(8300, 8460, 20)):
        half = ((0.4e6 * (x - 8222)) ** 2 + 6e6**2) ** 0.5
        params = {"qubit_freq": 4.5e9, "a_freq": 7e9 - half, "b_freq": 7e9 + half}
        if n > 4:
            del params["b_freq"]
        records.append({"values": {"L": f"{x}um"}, "parameters": params})
    made = analyses.anticrossing(records, "L", near=7e9, plot=False)
    window = [float(v.split()[0]) for v in made["retry_with"]["sweep"]["L"]]
    assert window == pytest.approx([8222 + d for d in range(-70, 90, 20)], abs=0.1)


# -- the queue, files and units ----------------------------------------------------


@pytest.mark.parametrize("key", ["", ".", "..", " "])
def test_an_empty_id_is_not_the_whole_queue(tmp_path, monkeypatch, capsys, key):
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    project = make_project(tmp_path)
    (project.root / "orchestrator.py").write_text(ADAPTER, "utf-8")
    ref = str(project.root / "orchestrator.py")
    job_id, held = project.add("A.measure"), project.add("B.measure", hold=True)
    for words in (["remove"], ["park"], ["requeue"], ["export"], ["unpark"]):
        assert cli.main([ref, *words, key]) != 0, words
    assert "is not a study's id" in capsys.readouterr().err
    for queue in (project.queue, project.hold):
        with pytest.raises(QueueError, match="is not a study's id"):
            queue.remove(key)
    assert (project.queue.ids(), project.hold.ids()) == ([job_id], [held])


def test_a_study_that_windows_does_not_let_go_is_not_removed(tmp_path, monkeypatch):
    project = make_project(tmp_path)
    job_id = project.add("A.measure")

    def held(*_args, **_more):
        raise PermissionError("in use")

    monkeypatch.setattr("qdesignoptimizer.orchestrator.engine.queue._rename", held)
    with pytest.raises(QueueError, match="could not be removed"):
        project.queue.remove(job_id)
    assert project.queue.ids() == [job_id]


def test_a_file_written_by_powershell_is_named_or_read(tmp_path):
    ansi = "# 12 \xb5m\nname: All\n".encode("cp1252")
    path = tmp_path / "all.yaml"
    path.write_bytes(ansi)
    with pytest.raises(SequenceError, match="all.yaml: cannot be read"):
        load_sequence(path)
    with pytest.raises(TemplateError, match="all.yaml"):
        qdo_templates._read(path)
    assert "all.yaml" in qdo_templates.load_inputs(path)[1][0]
    with pytest.raises(ValueError, match="modes.yaml"):
        (tmp_path / "modes.yaml").write_bytes(ansi)
        qdo_modes.load(tmp_path)
    readme = tmp_path / "README.md"
    readme.write_bytes("# My chip\n\n12 \xb5m wide\n".encode("cp1252"))
    assert cp._title(readme) == "My chip"
    assert readme_summary(readme)[0] == "My chip"


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16"])
def test_settings_are_read_as_powershell_writes_them(tmp_path, encoding):
    path = tmp_path / "s.json"
    path.write_text('{"iterations": 2}', encoding)
    assert cli._json_arg(f"@{path}") == {"iterations": 2}


def test_settings_on_the_command_line_are_a_mapping():
    with pytest.raises(QueueError, match="a mapping of settings"):
        cli._json_arg("[1]")


def test_numpy_numbers_are_written_as_plain_ones():
    data = {"a": np.sqrt(27.04) * 1e9, "b": np.int64(3), "c": np.array([1.0, 2.0])}
    read = yaml.safe_load(dump_yaml(data))
    assert read == {"a": pytest.approx(5.2e9), "b": 3, "c": [1.0, 2.0]}
    with pytest.raises(yaml.YAMLError):
        dump_yaml({"a": object()})


def test_a_design_value_is_written_in_the_stores_unit(loop_project):  # noqa: F811
    project = loop_project
    assert project.set_values("", {"A_value": "8.2mm"}) == {"A_value": "8200um"}
    assert _store(project)["A_value"] == "8200um"
    assert project.set_values("", {"A_value": "8200 um"}) == {"A_value": "8200 um"}
    assert project.set_values("", {"A_value": "8.1mm"}) == {"A_value": "8100 um"}
    with pytest.raises(QueueError, match="dimension"):
        project.set_values("", {"A_value": "7GHz"})


def test_a_sweep_of_another_dimension_is_refused(loop_project):  # noqa: F811
    project = loop_project
    job_id = project.add(
        "A.calibrate", {"sweep": {"A_value": ["8200um", "2 GHz"]}}, checks=[]
    )
    (said,) = project.problems(job_id)
    assert "2 GHz is not of the dimension of 8000um" in said


@pytest.mark.parametrize(
    "text", ["p['a'] / (p['b'] - p['c'])", "p['a'] / (p['b'] + p['c'])"]
)
def test_units_are_checked_where_like_values_divide_by_zero(text):
    of = {"a": "Hz", "b": "Hz", "c": "Hz"}
    (said,) = Expression(text, units=True).check_units("Hz", of, {}, {})
    assert "dimensionless" in said
    assert Expression(text, units=True).check_units("", of, {}, {}) == []


@pytest.mark.parametrize(
    "python, said", [("where.exe", "exit code"), ("no_such_python", "did not start")]
)
def test_a_worker_that_cannot_start_is_told_at_once(
    tmp_path, monkeypatch, python, said
):
    if sys.platform != "win32" and python == "where.exe":
        python = "false"
    monkeypatch.setenv("QDO_WORKER_PYTHON", python)
    begun = time.monotonic()
    with pytest.raises(WorkerError, match=said):
        RemoteBackend(str(tmp_path / "orchestrator.py"))
    assert time.monotonic() - begun < 30


def test_a_fabrication_file_that_does_not_read_is_not_written_over(tmp_path):
    project = make_project(tmp_path)
    path = report.fabrication_path(project)
    path.write_text("qubit_1: [8", "utf-8")
    with pytest.raises(ValueError, match="correct it first"):
        report.save_fabrication(project, {"qubit_2": "9 kOhm"})
    assert path.read_text("utf-8") == "qubit_1: [8"


# -- the GUI -----------------------------------------------------------------------


@pytest.fixture
def bridge(tmp_path):
    return Bridge(project=make_project(tmp_path / "gui"))


def _select(app, trig, current, edits=NO_EDITS):
    """``_select`` after a click on ``trig`` (a pattern id)."""
    token = _triggered(json.dumps(trig, separators=(",", ":")) + ".n_clicks")
    args = [None] * 18 + ["", *edits, current, "tab"]
    try:
        return _callback(app, "_select")(*args)
    finally:
        context_value.reset(token)


def test_what_is_open_is_drawn_again_when_clicked(bridge):
    app = build_app(project=bridge.project)
    key = bridge.project.add("A.measure")
    row = {"index": key, "type": "qrow"}
    open_now = {"kind": "queue", "key": key, "edit": True}
    again = _select(app, row, open_now)[0]
    assert again == {**open_now, "redraw": 1}
    # With something typed it asks first.
    typed = list(NO_EDITS)
    typed[14], typed[15] = ["b"], ["a"]
    out = _select(app, row, open_now, typed)
    assert out[0] is no_update and out[1]["redraw"] == 1
    assert "see it as it is now" in out[4]


def test_a_new_campaigns_text_stays_when_another_project_is_picked(bridge):
    details = _callback(build_app(project=bridge.project), "_details")
    new = {"kind": "new-campaign", "key": ""}

    def pick(drawn):
        edits = list(NO_EDITS)
        edits[13] = drawn
        token = _triggered("new-project.value")
        try:
            return details(new, "", None, {}, *edits)
        finally:
            context_value.reset(token)

    shown, drawn = pick(None)  # "Pick the project first" was shown
    assert "campaign-key" in str(shown)
    assert pick(drawn)[0] is no_update


def test_a_report_writes_only_what_was_edited_on_its_page(bridge):
    project = bridge.project
    project.add("A.measure")
    Runner(project).run()
    report.save_fabrication(project, {"q": "9.9 kOhm"})
    view = bridge.report_view()
    drawn = {"fabrication": view["fabrication"], "modes": None, "modes_text": None}
    report.save_fabrication(project, {"q": "7.7 kOhm"})  # by someone else
    bridge.make_report(view["chosen"], view["fabrication"], drawn=drawn)
    assert report.load_fabrication(project) == {"q": "7.7 kOhm"}
    with pytest.raises(GuiError, match="changed by someone else"):
        bridge.make_report(view["chosen"], "q: 8 kOhm", drawn=drawn)
    assert report.load_fabrication(project) == {"q": "7.7 kOhm"}
    drawn = bridge.report_drawn("q: 7.7 kOhm", None)
    for text in ("q: 8 kOhm", "q: 8.1 kOhm"):  # one edit after another
        bridge.make_report(view["chosen"], text, drawn=drawn)
        drawn = bridge.report_drawn(text, None)
        assert report.load_fabrication(project) == {"q": text[3:]}


def test_the_modes_are_written_only_when_edited(bridge, tmp_path):
    project = bridge.project
    project.add("A.measure")
    Runner(project).run()
    root = Path(project.root)
    project.backend.report_modes = lambda runs: qdo_modes.editor(
        root, {"q": "transmon"}
    )
    project.backend.save_report_modes = lambda rows: str(qdo_modes.save(root, rows))
    view = bridge.report_view()
    rows = view["modes"]["rows"]
    drawn = bridge.report_drawn("", rows)
    bridge.make_report(view["chosen"], "", modes=rows, drawn=drawn)
    assert not (root / "modes.yaml").exists()
    mine = [{**rows[0], "kind": "squid"}]
    bridge.make_report(view["chosen"], "", modes=mine, drawn=drawn)
    assert qdo_modes.load(root)["q"]["kind"] == "squid"
    with pytest.raises(GuiError, match="changed by someone else"):  # an old page
        bridge.make_report(view["chosen"], "", modes=[], drawn=drawn)
    assert "q" in qdo_modes.load(root)


def test_a_step_made_of_studies_is_shown_as_taken(loop_project):  # noqa: F811
    project = loop_project
    loop_id = project.add_loop(_chain_spec())
    Runner(project).run()
    view = Bridge(project=project).loop_view(loop_id)
    assert view["studies"]
    state = lp.load(project, loop_id)
    one = {**state["history"][0], "step": {}}
    assert queue_state._step_text(state, one) == "taken, by its studies"
    one["stepped"], state = False, {**state, "round": 1, "untaken": True}
    assert queue_state._step_text(state, one) == "not taken"
    state.update(untaken=False, status=lp.RUNNING)
    assert queue_state._step_text(state, one) == "under way"
    row = {"status": "running", "chain": {"studies": [{"state": "queued"}]}}
    assert layout._loop_chip(row) == "queued"
    assert layout._loop_chip({**row, "studies": view["studies"]}) == "running"


def test_a_sequence_names_a_study_there_is_not(bridge):
    drawn = layout.seq_rows([{"task": "A.gone"}], [{"label": "a", "value": "A.b"}])
    assert "A.gone (no such study)" in str(drawn)
