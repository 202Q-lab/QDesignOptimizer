"""What is typed in the GUI is saved whole or refused, and what someone
else changed meanwhile is not written over."""

from __future__ import annotations

import pytest
import yaml
from dash import no_update
from dash._callback_context import context_value

from qdesignoptimizer.orchestrator.app import forms, layout, loop_forms
from qdesignoptimizer.orchestrator.app.callbacks import (
    _edited,
    _entry_edited,
    _settings_from,
    _solve_type_parts,
    reordered,
)
from qdesignoptimizer.orchestrator.app.queue_state import Bridge, GuiError
from qdesignoptimizer.orchestrator.app.server import build_app
from qdesignoptimizer.orchestrator.engine import loop as lp
from qdesignoptimizer.orchestrator.engine import sweep
from qdesignoptimizer.orchestrator.engine.lease import LEASE_FILE
from qdesignoptimizer.orchestrator.engine.yaml_edit import rewrite

from .helpers import make_project
from .test_app_callbacks import (  # noqa: F401
    NO_EDITS,
    _callback,
    _triggered,
    loop_bridge,
)
from .test_loops import _repeat, _spec


@pytest.fixture()
def bridge(tmp_path):
    return Bridge(project=make_project(tmp_path))


@pytest.fixture()
def study(bridge):
    return bridge.project.add(bridge.project.backend.catalog().tasks[0].key)


def _save(bridge, study, tab, notes):
    with bridge.saving_from(tab):
        return bridge.save_job(study, {"notes": notes})


def _lapse(bridge, study):
    (bridge.project.queue.folder(study) / LEASE_FILE).unlink()


# -- a study edited in two places ----------------------------------------------


def test_a_tab_that_slept_does_not_write_over_another_tab(bridge, study):
    editing = {"kind": "queue", "key": study, "edit": True}
    bridge.begin_edit("queue", study, "a")
    _lapse(bridge, study)  # tab a's computer sleeps
    bridge.begin_edit("queue", study, "b")
    _save(bridge, study, "b", "typed in b")
    with pytest.raises(GuiError, match="another tab"):
        _save(bridge, study, "a", "typed in a")
    bridge.end_edit("b")
    assert bridge.keep_editing(editing, "a") == ""  # a polls again
    with pytest.raises(GuiError, match="changed outside the GUI"):
        _save(bridge, study, "a", "typed in a")
    assert bridge.project.job(study).notes == "typed in b"
    # Done editing, then Edit: it knows the files as they are now.
    bridge.end_edit("a")
    bridge.begin_edit("queue", study, "a")
    _save(bridge, study, "a", "typed in a")
    _save(bridge, study, "a", "and again")
    assert bridge.project.job(study).notes == "and again"


def test_a_lapsed_edit_is_remembered_while_other_tabs_poll(bridge, study):
    other = bridge.project.add(bridge.project.backend.catalog().tasks[0].key)
    bridge.begin_edit("queue", study, "a")
    _lapse(bridge, study)
    bridge.keep_editing({"kind": "queue", "key": other, "edit": True}, "b")
    path = bridge.project.queue.folder(study) / "job.yaml"
    path.write_text(path.read_text("utf-8") + "why: an agent's\n", "utf-8")
    with pytest.raises(GuiError, match="changed outside the GUI"):
        _save(bridge, study, "a", "typed in a")


def test_a_page_still_open_after_the_gui_restarted_finds_out_what_changed(
    bridge, study
):
    editing = {"kind": "queue", "key": study, "edit": True}
    bridge.begin_edit("queue", study, "a")
    kept = bridge.seen("a")
    assert kept["key"] == study
    _lapse(bridge, study)
    path = bridge.project.queue.folder(study) / "job.yaml"
    path.write_text(path.read_text("utf-8") + "why: an agent's\n", "utf-8")
    again = Bridge(project=bridge.project)
    assert again.keep_editing(editing, "a", kept) == ""
    with pytest.raises(GuiError, match="changed outside the GUI"):
        _save(again, study, "a", "typed in a")


def test_requeueing_another_study_leaves_unsaved_edits_open(bridge, study):
    from qdesignoptimizer.orchestrator.engine.runner import Runner

    Runner(bridge.project).run()
    (done,) = (p.name for p in bridge.project.queue.completed())
    requeue = _callback(build_app(project=bridge.project), "_requeue_row")
    typed = list(NO_EDITS)
    typed[4], typed[5] = ["typed"], [{"type": "jf", "name": "notes"}]
    typed[13] = {"job": {"notes": ""}, "forms": {}}
    token = _triggered(f'{{"index":"{done}","type":"requeue"}}.n_clicks')
    try:
        _, msg, selected = requeue([1], 0, *typed)
        assert msg["ok"] and selected is no_update
        _, msg, selected = requeue([1], 0, *NO_EDITS)
        assert msg["ok"] and selected["kind"] == "queue"
    finally:
        context_value.reset(token)


def test_validate_says_that_typed_text_is_not_saved_yet(bridge, study):
    validate = _callback(build_app(project=bridge.project), "_validate")
    typed = list(NO_EDITS)
    typed[4], typed[5] = ["typed"], [{"type": "jf", "name": "notes"}]
    typed[13] = {"job": {"notes": ""}, "forms": {}}
    selected = {"kind": "queue", "key": study}
    assert "Unsaved edits in the study settings" in str(validate(1, selected, *typed))
    assert "Valid: everything" in str(validate(1, selected, *NO_EDITS))


# -- a loop --------------------------------------------------------------------


def test_a_loop_save_changes_only_what_was_edited(loop_bridge):
    bridge, project = loop_bridge, loop_bridge.project
    project.add_loop(_spec())
    view = bridge.loop_entry_view("L01::sweep")
    values = bridge.loop_view("L01")["edit_yaml"]
    lp.edit(
        project,
        "L01",
        {
            "max_rounds": 9,
            "entries": {"sweep": {"settings": {**_settings(view), "timeout_hours": 2}}},
        },
    )
    # The settings were not touched here: the command line's stay.
    files = {k: v + "extra_key: 1\n" for k, v in view["files"].items()}
    bridge.loop_entry_save(
        "L01::sweep", view["settings"], view["analysis"], files, view
    )
    assert lp.entry_files(project, "L01", "sweep")[0] == files
    spec = lp.load(project, "L01")["spec"]
    assert spec["entries"][0]["settings"]["timeout_hours"] == 2
    # Touched: it is refused, not written over.
    with pytest.raises(GuiError, match="settings changed meanwhile"):
        bridge.loop_entry_save("L01::sweep", "iterations: 1", "", {}, view)
    # The same for the loop's values.
    typed = yaml.safe_dump({**yaml.safe_load(values), "analysis_retries": 3})
    assert "edited" in bridge.loop_edit("L01", typed, values)
    spec = lp.load(project, "L01")["spec"]
    assert (spec["max_rounds"], spec["analysis_retries"]) == (9, 3)
    typed = yaml.safe_dump({**yaml.safe_load(values), "max_rounds": 5})
    with pytest.raises(GuiError, match="max_rounds changed meanwhile"):
        bridge.loop_edit("L01", typed, values)
    assert bridge.loop_edit("L01", values, values) == "nothing changed"


def _settings(view):
    return yaml.safe_load("{" + view["settings"] + "}")


def test_a_loop_study_with_one_file_edited_still_shows_the_others(
    loop_bridge, monkeypatch
):
    project = loop_bridge.project
    project.add_loop(_spec())
    names = lp.editable_files(project)
    monkeypatch.setattr(lp, "editable_files", lambda _p: [*names, "other.yaml"])
    monkeypatch.setattr(
        "qdesignoptimizer.orchestrator.engine.project._generate",
        lambda *_a: ({**dict.fromkeys(names, "a: 1\n"), "other.yaml": "b: 1\n"}, ""),
    )
    lp.set_entry_files(project, "L01", "sweep", {"other.yaml": "b: 2\n"})
    files, source = lp.entry_files(project, "L01", "sweep")
    assert files["other.yaml"] == "b: 2\n" and set(names) <= set(files)
    assert "own copy" in source and "other.yaml" in source and "the rest" in source


def test_a_second_tab_on_a_loops_study_is_told(loop_bridge):
    bridge = loop_bridge
    bridge.project.add_loop(_spec())
    open_ = {"kind": "loopentry", "key": "L01::sweep"}
    assert bridge.keep_editing(open_, "a") == ""
    assert "another tab" in bridge.keep_editing(open_, "b")
    assert bridge.keep_editing(open_, "b") == ""  # said once


def test_unsaved_edits_of_a_loop_are_noticed():
    assert _edited(*NO_EDITS) == []
    typed = list(NO_EDITS)
    typed[14], typed[15] = ["max_rounds: 4"], ["max_rounds: 3"]
    assert _edited(*typed) == ["the loop's values"]
    drawn = {"settings": "iterations: 1", "analysis": "", "files": {"a.yaml": "x: 1\n"}}
    ids = [{"name": "settings"}, {"name": "analysis"}], [{"name": "a.yaml"}]
    field = [{"file": "a.yaml", "path": '["x"]'}]

    def edited(settings, x):
        texts = ["x: 1\n"]
        return _entry_edited(
            drawn, [settings, None], ids[0], texts, ids[1], [x], field, [], []
        )

    assert edited("iterations: 1", "1") == []
    assert edited("iterations: 2", "1") == ["settings"]
    assert edited("iterations: 1", "2") == ["a.yaml"]
    assert edited("iterations: 1", "not a number") == ["its files"]


def test_a_loops_buttons_keep_what_is_typed_in_its_view(loop_bridge):  # noqa: F811
    loop_bridge.project.add_loop(_spec())
    loop_act = _callback(build_app(project=loop_bridge.project), "_loop_act")
    typed = list(NO_EDITS)
    typed[14], typed[15] = ["max_rounds: 7"], ["max_rounds: 3"]
    open_ = {"kind": "loop", "key": "L01"}
    prop = (
        '{"action":"stop-after-round","index":"L01","type":"loopact","where":"view"}'
        ".n_clicks"
    )
    for edits, kept in ((typed, True), (NO_EDITS, False)):
        token = _triggered(prop)
        try:
            _, msg, again = loop_act([1], 0, open_, *edits)
        finally:
            context_value.reset(token)
        assert msg["ok"] and ("unsaved edits" in msg["text"]) == kept
        assert (again is no_update) == kept


def test_the_buttons_of_a_loops_row_and_view_have_their_own_ids(
    loop_bridge,  # noqa: F811
):
    loop_bridge.project.add_loop(_spec())
    (row,) = loop_bridge.snapshot()["loops"]
    ids = [
        str(b.id)
        for where in ("row", "view")
        for b in layout.loop_buttons({**row, "actions": ["resume", "more"]}, where)
    ]
    assert len(set(ids)) == 4


@pytest.mark.parametrize("entries", [["a"], {"sweep": None}, "sweep"])
def test_a_loop_study_left_empty_is_refused_with_a_reason(
    loop_bridge, entries  # noqa: F811
):
    loop_bridge.project.add_loop(_spec())
    drawn = loop_bridge.loop_view("L01")["edit_yaml"]
    text = yaml.safe_dump({**yaml.safe_load(drawn), "entries": entries})
    with pytest.raises(GuiError, match="leave out one that does not change"):
        loop_bridge.loop_edit("L01", text, drawn)


def test_a_sequence_begun_stays_when_a_campaign_or_project_is_picked(bridge):
    details = _callback(build_app(project=bridge.project), "_details")
    new = {"kind": "new-sequence", "key": ""}
    typed = list(NO_EDITS)
    typed[6], typed[7] = ["tune"], [{"type": "seq", "name": "key"}]
    typed[13] = {"seq": {"key": ""}}
    assert _edited(*typed) == ["the study sequence"]
    for edits, kept in ((typed, True), (NO_EDITS, False)):
        token = _triggered("work-campaign.value")
        try:
            out = details(new, "", "tune", {}, *edits)
        finally:
            context_value.reset(token)
        assert (out[0] is no_update) == kept


def test_a_report_without_studies_still_has_its_list():
    drawn = str(layout.report_view({"runs": []}))
    assert "id='report-runs'" in drawn and "Nothing has run yet" in drawn


def test_the_loop_form_lists_what_its_file_names(bridge):
    folder = bridge.project.sequence_dir
    folder.mkdir(exist_ok=True)
    repeat = _repeat()
    task = repeat["studies"][0]["task"]
    repeat["studies"][0].pop("name")
    made = task.rsplit(".", 1)[-1].lower()
    repeat["until"]["after"] = made
    for block in ("set", "finally", "first"):
        repeat.pop(block, None)
    (folder / "tune.yaml").write_text(yaml.safe_dump({"repeat": repeat}), "utf-8")
    view = bridge.sequence_view("tune")
    view["outputs"] = []
    drawn = layout.loop_form(view)
    boxes = {
        c.id["name"]: c
        for c in drawn._traverse()
        if isinstance(getattr(c, "id", None), dict) and "name" in c.id
    }
    assert made in boxes["loop_until_after"].options
    output = repeat["until"]["output"]
    assert [o["value"] for o in boxes["loop_until_output"].options] == [output]
    assert made in bridge.loop_check({**view, "key": "tune"})["names"]


def test_a_loops_rows_that_cannot_be_read_are_not_saved():
    twice = [
        {"var": "A", "value": "=1*um", "lo": "", "hi": ""},
        {"var": "A", "value": "=5*um", "lo": "", "hi": ""},
    ]
    text, problems = loop_forms.text("set", twice)
    assert problems == ["row 2: A has a row already"]
    from qdesignoptimizer.orchestrator.app.queue_state import _repeat_from

    with pytest.raises(ValueError, match="set: row 2: A has a row already"):
        _repeat_from({"set": text})


# -- a study sequence ----------------------------------------------------------

SEQUENCE = """\
# How these are tuned.
version: 1
name: Tune
defaults:
  settings: {iterations: 3}   # for every study
studies:
# first its frequency
- task: B.measure
# then the rest
- task: A.calibrate   # from it
  needs: [1]
- task: A.measure
"""


def _tasks(bridge):
    return {t.key for t in bridge.project.backend.catalog().tasks}


@pytest.fixture()
def sequence(bridge):
    folder = bridge.project.sequence_dir
    folder.mkdir(exist_ok=True)
    tasks = sorted(_tasks(bridge))[:3]
    text = SEQUENCE
    for name, task in zip(("B.measure", "A.calibrate", "A.measure"), tasks):
        text = text.replace(f"task: {name}", f"task: <{task}>")
    path = folder / "tune.yaml"
    path.write_text(text.replace("<", "").replace(">", ""), "utf-8")
    return path


def test_saving_a_sequence_keeps_its_comments(bridge, sequence):
    before = sequence.read_text("utf-8")
    view = bridge.sequence_view("tune")
    view["defaults"]["settings"] = "iterations: 5"
    bridge.save_sequence("tune", view, overwrite=True, before=view["file_text"])
    after = sequence.read_text("utf-8")
    assert "iterations: 5" in after
    for comment in [x for x in before.splitlines() if "#" in x]:
        assert comment[comment.index("#") :] in after


def test_a_sequence_changed_meanwhile_is_not_written_over(bridge, sequence):
    view = bridge.sequence_view("tune")
    changed = sequence.read_text("utf-8") + "  notes: an agent's\n"
    sequence.write_text(changed, "utf-8")
    with pytest.raises(GuiError, match="changed outside this page"):
        bridge.save_sequence("tune", view, overwrite=True, before=view["file_text"])
    assert sequence.read_text("utf-8") == changed


def test_a_renamed_sequence_that_cannot_be_saved_keeps_its_name(bridge, sequence):
    view = bridge.sequence_view("tune")
    view["studies"][0]["needs"] = "3"
    with pytest.raises(GuiError, match="not saved: .*earlier"):
        bridge.save_sequence("tune_all", view, overwrite=True, rename_from="tune")
    assert sequence.is_file() and not sequence.with_name("tune_all.yaml").exists()
    view["studies"][0]["needs"] = ""
    bridge.save_sequence("tune_all", view, overwrite=True, rename_from="tune")
    assert sequence.with_name("tune_all.yaml").is_file() and not sequence.exists()


def test_saving_a_sequence_waits_while_a_reader_holds_it(bridge, sequence, monkeypatch):
    from qdesignoptimizer.orchestrator.engine import state

    real, calls = state.os.replace, []

    def held_twice(src, dst):
        calls.append(1)
        if len(calls) < 3:
            raise PermissionError("held by a reader")
        real(src, dst)

    monkeypatch.setattr(state.os, "replace", held_twice)
    monkeypatch.setattr(state.time, "sleep", lambda s: None)
    view = bridge.sequence_view("tune")
    view["why_ordered"] = "saved through a held file"
    bridge.save_sequence("tune", view, overwrite=True)
    assert len(calls) == 3
    assert "saved through a held file" in sequence.read_text(encoding="utf-8")
    assert [p.name for p in sequence.parent.iterdir()] == [sequence.name]


def test_a_moved_study_waits_for_the_same_one():
    rows = [{"task": t, "needs": n} for t, n in (("a", ""), ("b", ""), ("c", "2, x"))]
    assert [(r["task"], r["needs"]) for r in reordered(rows, [1, 0, 2])] == [
        ("b", ""),
        ("a", ""),
        ("c", "1, x"),
    ]
    assert reordered(rows, [0, 2])[1]["needs"] == "x"
    rows[2]["needs"] = "2"
    assert reordered(rows, [0, 2])[1]["needs"] == "nothing"
    assert reordered(rows, [1, 2])[1]["needs"] == "1"


def test_items_in_another_order_take_their_comments_along():
    text = (
        "studies:\n# about a\n- study: a   # its line\n# about b\n- study: b\n"
        "  needs: [1]\n# the end\nname: x\n"
    )
    data = {"studies": [{"study": "b"}, {"study": "a", "n": 1}], "name": "x"}
    new = rewrite(text, data)
    assert yaml.safe_load(new) == data
    assert new == (
        "studies:\n# about b\n- study: b\n# about a\n- study: a   # its line\n"
        "  n: 1\n# the end\nname: x\n"
    )
    # The last line without its end.
    new = rewrite("- {n: 1, a: 2}\n- {n: 2}", [{"n": 2}, {"n": 1, "a": 2}])
    assert yaml.safe_load(new) == [{"n": 2}, {"n": 1, "a": 2}]


THREE = (
    "studies:\n# about a\n- study: a   # at a\n# about b\n- study: b   # at b\n"
    "  n: 1\n  # under b\n# about c\n- study: c   # at c\nname: x\n"
)
A, B, C, D = {"study": "a"}, {"study": "b", "n": 1}, {"study": "c"}, {"study": "d"}


@pytest.mark.parametrize(
    "studies, gone",
    [
        ([B, C], "a"),
        ([B, C, D], "a"),  # as many as before
        ([C, D, B], "a"),
        ([D, C, B, A], ""),
        ([A, {"study": "z", "n": 1}, C], ""),  # another in its place
    ],
)
def test_a_comment_goes_where_its_study_goes(studies, gone):
    new = rewrite(THREE, {"studies": studies, "name": "x"})
    assert yaml.safe_load(new) == {"studies": studies, "name": "x"}
    lines = new.splitlines()
    for item in studies:
        name = {"z": "b"}.get(item["study"], item["study"])
        (at,) = (n for n, x in enumerate(lines) if f"study: {item['study']}" in x)
        if name == "d":
            assert "#" not in lines[at]
            continue
        assert lines[at - 1] == f"# about {name}" and lines[at].endswith(f"# at {name}")
        if name == "b":
            assert lines[at + 2] == "  # under b"
    if gone:
        assert f"about {gone}" not in new and f"at {gone}" not in new


def test_two_studies_of_one_template_keep_their_own_comments():
    text = "# coarse\n- study: a\n  n: 1\n# fine\n- study: a\n  n: 2\n- study: b\n"
    new = rewrite(
        "x: 1\nl:\n" + text, {"x": 1, "l": [{"study": "a", "n": 2}, {"study": "b"}]}
    )
    assert new == "x: 1\nl:\n# fine\n- study: a\n  n: 2\n- study: b\n"


def test_a_merged_key_is_no_key_of_its_own():
    text = "base: &b\n  l:\n  - {n: 1}\n  - {n: 2}\nuse:\n  <<: *b\n  q: 1\n"
    data = yaml.safe_load(text)
    data["use"] = {"l": [{"n": 2}, {"n": 1}], "q": 1}
    assert yaml.safe_load(rewrite(text, data)) == data


# -- a sweep -------------------------------------------------------------------

VARS = {"A_value": "8200 um", "B_value": "110 um"}


def _range(var, start, stop, points):
    keys = ("var", "mode", "start", "stop", "points")
    return dict(zip(keys, (var, "range", start, stop, points)))


def test_a_range_typed_as_the_fields_ask_can_run():
    for start, stop in (("400um", "600um"), ("0.4 mm", "-1e-1 mm"), ("400µm", "1mm")):
        row = _range("A_value", start, stop, "5")
        value, problems, summary = layout.sweep_compose([row], VARS)
        assert problems == [] and summary == "5 points"
        assert sweep.problems(value) == []
        (again,) = layout.sweep_rows_from(value)
        assert again["mode"] == "range" and again["points"] == "5"
        assert layout.sweep_compose([again], VARS)[0] == value
    assert layout.sweep_compose([_range("A_value", "1um", "2um", "1")], VARS)[1]
    # Written another way, it is shown as it is written.
    value = {"A_value": "=linspace(400 * um, 600*um, 5)"}
    (row,) = layout.sweep_rows_from(value)
    assert row["mode"] == "list" and layout.sweep_compose([row], VARS)[0] == value


def test_a_sweep_row_not_complete_or_twice_is_not_lost():
    one = {"var": "A_value", "mode": "list", "values": "1um, 2um"}
    for other, why in (
        (_range("B_value", "1um", "", "2"), "B_value: give from, to and points"),
        ({**one, "values": "5um, 6um"}, "row 2: A_value has a row already"),
        ({**one, "var": ""}, "row 2: pick the design variable"),
    ):
        rows = [one, other]
        value, problems, _ = layout.sweep_compose(rows, VARS)
        assert problems == [why]
        text = layout.sweep_setting(rows, value, problems)
        with pytest.raises(ValueError, match="not saved: sweep: "):
            _settings_from({"setting:sweep": text})
        _, out = _solve_type_parts(
            layout.SWEEP_TYPE, [], {"setting:sweep": ""}, rows, VARS
        )
        assert out["setting:sweep"] == text
    # A row just added is not one of them.
    rows = [one, {"var": "", "mode": "list"}]
    text = layout.sweep_setting(rows, *layout.sweep_compose(rows, VARS)[:2])
    assert yaml.safe_load(text) == {"A_value": ["1um", "2um"]}


# -- the rest ------------------------------------------------------------------


def test_a_parameter_target_can_be_an_expression():
    rows = {"kappa": (True, "=r['s']['kappa'] * 2"), "freq": (True, "5e9")}
    assert forms.apply_overrides({"kappa": 1.0, "freq": 6e9}, rows) == {
        "kappa": "=r['s']['kappa'] * 2",
        "freq": 5e9,
    }


def test_a_report_is_made_for_the_project_it_was_drawn_for(bridge, monkeypatch):
    made = []
    monkeypatch.setattr(
        bridge, "make_report", lambda *a, **k: made.append(a) or {"folder": "f"}
    )
    monkeypatch.setattr(layout, "report_output", lambda *a: "")
    import qdesignoptimizer.orchestrator.app.server as server

    monkeypatch.setattr(server, "Bridge", lambda *a, **k: bridge)
    app = build_app(project=bridge.project)
    make = _callback(app, "_make_report")
    make(1, [], "qubit_1: 8 GHz", "brief", "chip_one", None, None)
    assert made[0][2] == "chip_one"
    key = next(k for k in app.callback_map if k.startswith("..report-out.children"))
    states = [s["id"] for s in app.callback_map[key]["state"]]
    assert "report-project" in states and "new-project" not in states
    drawn = str(layout.report_view({"project": "chip_one"}))
    assert "Report · chip_one" in drawn and "data='chip_one'" in drawn
