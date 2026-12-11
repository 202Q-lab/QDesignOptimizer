"""GUI callbacks added with sweeps, analyses and stop now: driven as Dash
calls them, on the fake backend."""

from __future__ import annotations

import pytest
from dash import no_update
from dash._callback_context import context_value
from dash._utils import AttributeDict

from qdesignoptimizer.orchestrator.app import layout
from qdesignoptimizer.orchestrator.app.callbacks import _EDIT_STATES, follow_selection
from qdesignoptimizer.orchestrator.app.queue_state import Bridge, GuiError
from qdesignoptimizer.orchestrator.app.server import build_app
from qdesignoptimizer.orchestrator.engine import state as st
from qdesignoptimizer.orchestrator.engine.runner import Runner

from .helpers import make_project

NO_EDITS = ((),) * 13 + (None,) + ((),) * (len(_EDIT_STATES) - 14)


@pytest.fixture
def bridge(tmp_path):
    return Bridge(project=make_project(tmp_path))


def _callback(app, name: str):
    """The plain function of the callback named ``name``."""
    found = [
        v["callback"].__wrapped__
        for v in app.callback_map.values()
        if "callback" in v and v["callback"].__wrapped__.__name__ == name
    ]
    assert len(found) == 1, (name, len(found))
    return found[0]


def _triggered(prop_id: str, value=1):
    return context_value.set(
        AttributeDict(triggered_inputs=[{"prop_id": prop_id, "value": value}])
    )


def test_a_failed_poll_leaves_the_add_bars_picks(bridge):
    app = build_app(project=bridge.project)
    poll = _callback(app, "_add_needs")
    failed = {"error": "OSError: busy", "rows": []}
    assert poll(failed, "task:B.measure", ["x-1"], [])[:2] == (no_update, no_update)


def test_the_editor_follows_a_study_that_started(bridge):
    bridge.add("task", "A.calibrate")
    (job_id,) = bridge.project.queue.ids()
    selected = {"kind": "queue", "key": job_id}
    assert follow_selection(bridge.snapshot(), selected) is None  # still queued
    Runner(bridge.project).run()
    target, text = follow_selection(bridge.snapshot(), selected)
    assert target["kind"] == "completed" and target["key"].startswith(job_id)
    assert "no longer editable" in text


def test_the_editor_follows_a_study_put_on_hold(bridge):
    bridge.add("task", "A.calibrate")
    (job_id,) = bridge.project.queue.ids()
    bridge.project.park(job_id)
    target, text = follow_selection(bridge.snapshot(), {"kind": "queue", "key": job_id})
    assert target == {"kind": "hold", "key": f"@hold/{job_id}"} and "on hold" in text


def test_the_editor_stays_when_it_cannot_tell(bridge):
    assert follow_selection({"error": "x"}, {"kind": "queue", "key": "s1"}) is None
    assert follow_selection({}, {"kind": "completed", "key": "s1"}) is None
    assert follow_selection({}, None) is None
    # Gone from everywhere (taken, not started yet): stays.
    assert follow_selection({"rows": []}, {"kind": "queue", "key": "s1"}) is None


def test_the_follow_callback_is_wired_to_the_snapshot(bridge):
    app = build_app(project=bridge.project)
    (key,) = (
        k
        for k, v in app.callback_map.items()
        if "callback" in v and v["callback"].__wrapped__.__name__ == "_follow"
    )
    assert "selected.data" in key
    assert [i["id"] for i in app.callback_map[key]["inputs"]] == ["snapshot"]


def test_a_simulation_only_study_is_marked_in_the_queue_and_after(bridge):
    bridge.add("task", "A.calibrate", why="just look", simulation_only=True)
    (row,) = bridge.snapshot()["rows"]
    assert row["simulation_only"] and row["why"] == "just look"
    assert "simulation only" in str(layout._measure_tag(row))
    assert layout._measure_tag({}) == []
    Runner(bridge.project).run()
    (done,) = bridge.snapshot()["completed"]
    assert done["simulation_only"]


def test_the_add_callback_passes_why_and_simulation_only(bridge):
    app = build_app(project=bridge.project)
    add = _callback(app, "_add")
    rev, msg, why, simonly, needs = add(
        1, "task:A.calibrate", "", " check it ", ["on"], [], 0
    )
    assert msg["ok"] and rev == 1 and why == "" and simonly == [] and needs == []
    (job_id,) = bridge.project.queue.ids()
    job = bridge.project.job(job_id)
    assert job.why == "check it" and job.simulation_only


def test_stop_now_needs_a_running_runner(bridge):
    with pytest.raises(GuiError, match="not going"):
        bridge.stop_now()
    app = build_app(project=bridge.project)
    stop_now = _callback(app, "_stop_now")
    msg, rev = stop_now(1, 3)
    assert msg["ok"] is False and rev == 4
    assert stop_now(0, 3) == (no_update, no_update)
    assert not st.stop_now_requested(bridge.workspace.state_dir)


def test_the_campaign_set_callback_writes_the_store(bridge):
    app = build_app(project=bridge.project)
    set_value = _callback(app, "_set_value")
    shown = {"kind": "values", "key": ""}
    name = sorted(bridge.project.store_values())[0]
    old = bridge.project.store_values()[name]
    token = _triggered('{"index":"::","type":"cset"}.n_clicks')
    try:
        rev, msg, _ = set_value([1], [name], [str(old)], [""], 0, shown)
        assert msg["ok"] is False and rev is no_update  # no why: refused
        rev, msg, again = set_value([1], [name], [str(old)], ["same again"], 0, shown)
    finally:
        context_value.reset(token)
    assert msg["ok"] and rev == 1, msg
    assert again != shown and again["kind"] == "values"  # its view drawn again


# -- loops ---------------------------------------------------------------------


@pytest.fixture
def loop_bridge(tmp_path):
    from .test_loops import TOY

    made = make_project(tmp_path / "p")
    made.backend.store_path.write_text(
        '{"A_value": "8000um", "B_value": "120um"}', "utf-8"
    )
    made.backend.params = {"RO1_RF1_g": 11.795e6, "RO1_RF1_delta": 20e6}
    made.backend.specs = {
        "RO1_RF1_g": {"tolerance": 0.05, "unit": "Hz"},
        "RO1_RF1_delta": {"unit": "Hz"},
    }
    made.backend.toy = dict(TOY)
    return Bridge(project=made)


def test_a_loop_shows_its_row_its_studies_and_its_buttons(loop_bridge):
    from .test_loops import _spec

    loop_bridge.project.add_loop(_spec(max_rounds=1), why="tune g")
    snap = loop_bridge.snapshot()
    (row,) = snap["loops"]
    assert row["key"] == "L01" and row["actions"] == ["stop-after-round"]
    assert snap["rows"][0]["loop"] == "L01 round 1"
    # Running: the loop is a row of the queue, above its study.
    assert layout.loop_places(snap) == {"L01": "queue"}
    queue = str(layout.queue_table(snap, None))
    assert queue.index("Loop L01") < queue.index("L01-sweep-r1a1")
    assert "Stop after this round" in queue
    Runner(loop_bridge.project).run()
    snap = loop_bridge.snapshot()
    (row,) = snap["loops"]
    assert row["status"] == "max rounds reached"
    assert row["actions"] == ["more", "apply-step"]
    assert snap["completed"][0]["loop"] == "L01 round 1"
    # Ended: one entry in Completed, its study listed under it, not apart.
    assert layout.loop_places(snap) == {"L01": "completed"}
    assert row["studies"][0]["label"] == "round 1: sweep"
    done = str(layout.completed_table(snap, None))
    assert done.count("Loop L01") == 1 and "Apply step" in done
    assert done.count("'crow'") == 1  # the study, only under its loop
    assert "Loop L01" not in str(layout.queue_table(snap, None))
    assert layout.section_titles(snap)[2] == "Completed (1)"
    view = loop_bridge.loop_view("L01")
    assert view["rounds"][0]["verdict"] == "not met"
    drawn = str(layout.loop_view(view))
    assert "One more round" in drawn and "Apply step" in drawn


def test_the_loop_buttons_and_edit_go_through_the_bridge(loop_bridge):
    from .test_loops import _spec

    loop_bridge.project.add_loop(_spec(max_rounds=1))
    Runner(loop_bridge.project).run()
    app = build_app(project=loop_bridge.project)
    loop_act = _callback(app, "_loop_act")
    token = _triggered(
        '{"action":"apply-step","index":"L01","type":"loopact","where":"row"}.n_clicks'
    )
    try:
        _, msg, again = loop_act([1], 0, {"kind": "loop", "key": "L01"}, *NO_EDITS)
    finally:
        context_value.reset(token)
    assert msg["ok"], msg
    assert again["kind"] == "loop" and again["redraw"] == 1
    loop_save = _callback(app, "_loop_save")
    token = _triggered('{"index":"L01","type":"loopsave"}.n_clicks')
    try:
        _, msg, *_ = loop_save([1], ["max_rounds: 4\n"], [""], 0)
        assert msg["ok"], msg
        _, msg, *_ = loop_save([1], ["max_rounds: [\n"], [""], 0)
        assert not msg["ok"] and "YAML" in msg["text"]
    finally:
        context_value.reset(token)
    assert loop_bridge.loop_view("L01")["max_rounds"] == 4


def test_a_loop_is_added_from_the_add_menu(loop_bridge, tmp_path):
    import yaml as _yaml

    from .test_loops import _repeat

    folder = loop_bridge.project.backend.sequence_dir
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "tune_g.yaml").write_text(
        _yaml.safe_dump({"version": 1, "name": "Tune g", "repeat": _repeat()}), "utf-8"
    )
    snap = loop_bridge.snapshot()
    options = {o["value"]: o["label"] for o in layout.add_options(snap)}
    assert options["sequence:tune_g"].startswith("loop: Tune g")
    text = loop_bridge.add("sequence", "tune_g", why="from the menu")
    assert "started loop L01" in text


def test_a_loops_chain_shows_each_study_its_state_and_settings(loop_bridge):
    from .test_loops import _chain_spec

    loop_bridge.project.add_loop(_chain_spec(max_rounds=1))
    (row,) = loop_bridge.snapshot()["loops"]
    chain = row["chain"]
    assert [s["name"] for s in chain["studies"]] == ["sweep", "measure"]
    sweep, measure = chain["studies"]
    assert sweep["state"] == "queued" and sweep["until"] and sweep["first"]
    assert "anticrossing" in sweep["settings"]["analysis"]
    assert "8167um" in sweep["settings"]["settings"]  # round 1's first: keys
    assert measure["state"] == "next" and measure["in_step"]
    assert measure["settings"]["needs"] == "sweep"
    assert chain["step"]["state"] == "next"
    assert "p['RO1_RF1_g']" in chain["step"]["set"]["B_value"]["value"]
    drawn = str(layout.loop_chain_line(chain)) + str(layout.loop_chain_table(chain))
    assert "sweep (until)" in drawn and "measure" in drawn and "step" in drawn
    Runner(loop_bridge.project).run()
    (row,) = loop_bridge.snapshot()["loops"]
    sweep, measure = row["chain"]["studies"]
    # The last round was not met: its step is left untaken.
    assert sweep["state"] == "done" and sweep["verdict"] == "not met"
    assert measure["state"] == "not taken"
    assert row["chain"]["step"]["state"] == "not taken"
    view = loop_bridge.loop_view("L01")
    assert "The chain" in str(layout.loop_view(view))


def test_a_loop_study_is_edited_for_the_next_rounds_in_the_gui(loop_bridge):
    import yaml as _yaml

    from .test_loops import _spec

    loop_bridge.project.add_loop(_spec(max_rounds=1))
    Runner(loop_bridge.project).run()
    view = loop_bridge.loop_view("L01")
    assert "Edit for next rounds" in str(layout.loop_view(view))
    entry = loop_bridge.loop_entry_view("L01::sweep")
    assert entry["source"].startswith("its latest study L01-sweep-r1a1")
    assert "anticrossing" in entry["analysis"]
    drawn = str(layout.loop_entry_view(entry))
    assert "task.yaml" in drawn and "Save for next rounds" in drawn
    # The file is a form, not its text.
    assert "'type': 'leff'" in drawn and "Textarea" not in drawn
    step = {"type": "leff", "file": "task.yaml", "path": '["step"]'}
    app = build_app(project=loop_bridge.project)
    save = _callback(app, "_loop_entry_save")
    token = _triggered('{"index":"L01::sweep","type":"lesave"}.n_clicks')
    try:
        _, msg, back = save(
            [1],
            [entry["settings"], entry["analysis"]],
            [
                {"type": "leset", "name": "settings"},
                {"type": "leset", "name": "analysis"},
            ],
            [entry["files"]["task.yaml"]],
            [{"type": "lefile", "name": "task.yaml"}],
            ["0.5"],
            [step],
            [],
            [],
            0,
            [{k: entry[k] for k in ("settings", "analysis", "files")}],
        )
    finally:
        context_value.reset(token)
    assert msg["ok"], msg
    assert "task.yaml" in msg["text"] and back == {"kind": "loop", "key": "L01"}
    (row,) = loop_bridge.snapshot()["loops"]
    assert row["chain"]["studies"][0]["edited"]
    again = loop_bridge.loop_entry_view("L01::sweep")
    assert _yaml.safe_load(again["files"]["task.yaml"])["step"] == 0.5
    assert again["files"]["task.yaml"].startswith("# fake task")  # header kept
    # Unchanged: nothing is kept.
    again = loop_bridge.loop_entry_view("L01::sweep")
    assert (
        loop_bridge.loop_entry_save(
            "L01::sweep", again["settings"], again["analysis"], again["files"]
        )
        == "nothing changed"
    )
    # Nor is a file made again with another time in its comments.
    made_again = {k: f"# made later\n{v}" for k, v in again["files"].items()}
    assert (
        loop_bridge.loop_entry_save(
            "L01::sweep", again["settings"], again["analysis"], made_again
        )
        == "nothing changed"
    )


def test_the_edit_view_holds_its_study_while_open(loop_bridge):
    from qdesignoptimizer.orchestrator.engine import loop as lp
    from qdesignoptimizer.orchestrator.engine.lease import read_lease

    from .test_loops import _spec

    loop_bridge.project.add_loop(_spec())
    folder = lp.entry_folder(loop_bridge.project, "L01", "sweep")
    loop_bridge.keep_editing({"kind": "loopentry", "key": "L01::sweep"}, "tab-a")
    assert read_lease(folder) is not None
    view = loop_bridge.loop_entry_view("L01::sweep")
    assert view["queued"] == "L01-sweep-r1a1"
    assert "holds it" in str(layout.loop_entry_view(view))
    # The queue says so, on the study and on its loop, with why on hover.
    snap = loop_bridge.snapshot()
    assert snap["rows"][0]["loop_held"].startswith("sweep|")
    assert list(snap["loops"][0]["held"]) == ["sweep"]
    queue = str(layout.queue_table(snap, None))
    assert "held: sweep is open" in queue and "paused: sweep is open" in queue
    assert layout.HOLD_HOVER in queue
    banner = layout.runner_banner(
        {
            "runner": {
                "status": "running",
                "alive": True,
                "message": "waiting for edits: L01-sweep-r1a1 (L01 sweep being "
                "edited for the next rounds by you (GUI))",
            }
        }
    )
    assert "queue behind it waits" in str(banner)
    loop_bridge.keep_editing({"kind": "loop", "key": "L01"}, "tab-a")
    assert read_lease(folder) is None
    snap = loop_bridge.snapshot()
    assert not snap["rows"][0]["loop_held"] and not snap["loops"][0]["held"]


def test_the_dependency_lines_say_what_they_mean_on_hover():
    rows = [
        {"id": "a", "needs": []},
        {"id": "b", "needs": ["a"]},
        {"id": "c", "needs": ["d"]},
        {"id": "d", "needs": []},
    ]
    _, marks = layout.dependency_lanes(rows)
    assert marks[1]["notes"] == [
        "waits for a (#1): runs only once that has run successfully"
    ]
    assert "b (#2) waits for this study" in marks[0]["notes"][0]
    assert marks[2]["notes"][0].startswith(
        "RED: waits for d (#4), which is queued BELOW"
    )
    assert "Fix: move it below #4" in marks[2]["notes"][0]
    assert marks[3]["notes"][0].startswith("RED: c (#3) waits for this study")
    cell = layout._lanes_cell(1, marks[2])  # pylint: disable=protected-access
    assert "RED: waits for d" in cell.title


def test_every_study_field_explains_itself_on_hover():
    form = str(
        layout._job_form(  # pylint: disable=protected-access
            {
                "settings": {"iterations": 4},
                "checks": ["on_target"],
                "analysis": {"function": "m:f", "args": {}},
            },
            keys=("iterations",),
        )
    )
    for name in (
        "sweep",
        "iterations",
        "checks",
        "on_failure",
        "save",
        "needs",
        "notes",
        "campaign",
        "analysis",
        "timeout_hours",
    ):
        assert layout.FIELD_HELP[name][:40] in form, name
    assert "no points yet: add a variable to sweep" in form
    assert "a setting of this project's studies" in layout._help(
        "odd"
    )  # pylint: disable=protected-access


@pytest.mark.parametrize("save", [False, True, "always"])
def test_write_back_is_kept_by_the_forms(bridge, save):
    assert layout.save_from(layout.save_choice(save)) == save
    # A sequence's too, opened and saved as it is.
    form = {
        "name": "Both",
        "why_ordered": "",
        "campaign": "",
        "defaults": {"checks": [], "save": save, "on_failure": "abort"},
        "studies": [{"task": "A.calibrate", "settings": "", "notes": "", "extra": {}}],
    }
    bridge.save_sequence("both", form, overwrite=False)
    assert bridge.sequence_view("both")["defaults"]["save"] == save


def _checks(value, names=("on_target", "mode_identity"), off=None, **more):
    """The checks' options as drawn, by value, and what is ticked."""
    drawn = layout.checks_field(
        {"type": "jf", "name": "checks"}, value, names, off, **more
    )
    box = drawn.children
    return {o["value"]: o for o in box.options}, box.value


def test_the_areas_have_dividers_and_titles():
    page = str(layout.page())
    for part in ("qs-splitter", "qs-splitter-rows", "qs-left", "qs-main"):
        assert f"id='{part}'" in page, part
    assert page.count("className='qs-area-head'") == 3
    assert "'Editor'" in page and "(templates and studies)" in page


def test_the_checks_are_ticked_and_say_what_they_ask():
    options, ticked = _checks("on_target")  # as a sequence's file may have it
    assert list(options) == ["on_target", "mode_identity"] and ticked == ["on_target"]
    assert "every target within its tolerance" in str(options["on_target"]["label"])
    assert not any(o["disabled"] for o in options.values())
    assert all(o["disabled"] for o in _checks([], disabled=True)[0].values())


def test_a_check_that_cannot_pass_can_only_be_taken_off():
    off = {"mode_identity": "this project's solve does not check the modes"}
    options, _ = _checks([], off=off)
    assert options["mode_identity"]["disabled"]
    assert "Would always fail: this project's solve" in str(
        options["mode_identity"]["label"]
    )
    options, ticked = _checks(["mode_identity", "odd"], off=off)
    assert ticked == ["mode_identity", "odd"]
    assert not options["mode_identity"]["disabled"] and not options["odd"]["disabled"]
    assert "not a check of this project" in str(options["odd"]["label"])


def test_checks_ticked_in_another_order_are_no_edit():
    from qdesignoptimizer.orchestrator.app.callbacks import _unsaved

    orig = {"job": layout.job_fields({"checks": ["a", "b"]})}
    ids = [{"type": "jf", "name": "checks"}]
    assert _unsaved({}, [["b", "a"]], ids, orig) == []
    assert _unsaved({}, [["b"]], ids, orig) == ["the study settings"]
    drawn = layout.sequence_fields({"defaults": {"checks": "a, b"}})
    live = {**drawn["fields"], "d_checks": ["b", "a"]}
    assert layout.seq_state(live, []) == drawn


def test_a_file_field_says_what_it_is_on_hover():
    from qdesignoptimizer.orchestrator.app import form_layout, forms

    known = forms.Field(path=("args", "modes"), label="modes", kind="list", value="[]")
    assert form_layout._hover(known).startswith(
        "The modes the solve"
    )  # pylint: disable=protected-access
    assert form_layout._hover(known).endswith(
        "(list)"
    )  # pylint: disable=protected-access
    odd = forms.Field(path=("x",), label="x", kind="text", value="")
    assert form_layout._hover(odd) == "text"  # pylint: disable=protected-access


# -- the sweep editor ----------------------------------------------------------

VARS = {"design_var_length_resonator_RF1": "8200 um", "design_var_coupl": "110 um"}


def test_a_sweep_reads_into_rows_and_back():
    value = {
        "design_var_length_resonator_RF1": ["8167um", "8187um", "8207um"],
        "design_var_coupl": "=linspace(100*um, 120*um, 3)",
    }
    rows = layout.sweep_rows_from(value)
    assert rows[0]["mode"] == "list" and rows[0]["values"] == "8167um, 8187um, 8207um"
    assert rows[1]["mode"] == "range"
    assert (rows[1]["start"], rows[1]["stop"], rows[1]["points"]) == (
        "100um",
        "120um",
        "3",
    )
    sweep, problems, summary = layout.sweep_compose(rows, VARS)
    assert sweep == value and problems == []
    assert summary == "3 points, 2 variables stepped together"
    # An expression too rich for from/to/points stays as written.
    rows = layout.sweep_rows_from(
        {"design_var_coupl": "=linspace(r['s']['Lc'] - 5*um, r['s']['Lc'], 4)"}
    )
    assert rows[0]["mode"] == "list" and rows[0]["values"].startswith("=linspace(r[")


def test_the_sweep_editor_checks_as_typed():
    def problems_of(rows):
        return layout.sweep_compose(rows, VARS)[1]

    assert layout.sweep_compose([], VARS)[2] == "no points yet: add a variable to sweep"
    assert any(
        "not in the unit" in p
        for p in problems_of(
            [{"var": "design_var_coupl", "mode": "list", "values": "7GHz, 8GHz"}]
        )
    )
    assert any(
        "give it a unit" in p
        for p in problems_of(
            [{"var": "design_var_coupl", "mode": "list", "values": "100, 110"}]
        )
    )
    assert any(
        "need one length" in p
        for p in problems_of(
            [
                {"var": "design_var_coupl", "mode": "list", "values": "100um, 110um"},
                {
                    "var": "design_var_length_resonator_RF1",
                    "mode": "range",
                    "start": "8100um",
                    "stop": "8300um",
                    "points": "3",
                },
            ]
        )
    )
    assert any(
        "not a design variable" in p
        for p in problems_of([{"var": "nope", "mode": "list", "values": "1um"}])
    )
    assert any(
        "pick the design variable" in p
        for p in problems_of([{"var": "", "mode": "list", "values": "1um"}])
    )


def test_the_sweep_editor_callbacks_compose_the_setting(bridge):
    app = build_app(project=bridge.project)
    compose = _callback(app, "_sweep_compose")
    ids = [
        {"type": "sw", "field": f, "index": 0}
        for f in ("var", "mode", "values", "start", "stop", "points")
    ]
    text, check = compose(
        ["design_var_coupl", "range", "", "100um", "120um", "5"], ids, VARS
    )
    assert text == "{design_var_coupl: '=linspace(100*um, 120*um, 5)'}"
    assert "5 points" in str(check)
    rows = _callback(app, "_sweep_rows")
    token = _triggered("sw-add.n_clicks")
    try:
        drawn = rows(
            1, [], [], ["design_var_coupl", "list", "100um", "", "", ""], ids, VARS
        )
    finally:
        context_value.reset(token)
    assert len(drawn) == 2  # the row there, and the new one


def test_the_editor_pane_says_what_is_open_and_how():
    def text(selected):
        children, style = layout.details_title(selected)
        return "".join(c.children for c in children) if children else "", style

    assert text({"kind": "queue", "key": "s004-x"})[0] == "Viewing study s004-x"
    assert (
        text({"kind": "queue", "key": "s004-x", "edit": True})[0]
        == "Editing study s004-x"
    )
    assert text({"kind": "hold", "key": "@hold/x-1"})[0] == "Viewing study on hold x-1"
    assert (
        text({"kind": "template", "key": "B4.ro_kappa"})[0]
        == "Viewing template B4.ro_kappa"
    )
    assert text({"kind": "loop", "key": "L01"})[0] == "Viewing loop L01"
    assert text({"kind": "loopentry", "key": "L01::sweep"})[0] == (
        "Editing sweep of loop L01, for the next rounds"
    )
    assert (
        text({"kind": "sequence", "key": "tune_B1"})[0]
        == "Editing study sequence tune_B1"
    )
    assert text(None) == ("", {"display": "none"})


ONE = "=linspace(1*um, r['s']['Lc'], 3)"


def test_a_sweep_of_expressions_stays_a_list():
    value = {"design_var_coupl": ["=r['s']['Lc'] - 5*um", "=min(r['s']['Lc'], 9*um)"]}
    rows = layout.sweep_rows_from(value)
    sweep, problems, summary = layout.sweep_compose(rows, VARS)
    assert sweep == value and summary == "2 points"
    assert layout.split_items("[1um, =min(a, b), 'x, y']") == [
        "1um",
        "=min(a, b)",
        "'x, y'",
    ]
    # One expression typed (not a list): stays one expression.
    one = [{"var": "design_var_coupl", "mode": "list", "values": ONE}]
    assert layout.sweep_compose(one, VARS)[:2] == (
        {"design_var_coupl": ONE},
        [],
    )
    # One the runner cannot read is said at once.
    one[0]["values"] = "=linspace(1um, 2um, 3)"
    assert layout.sweep_compose(one, VARS)[1]


def test_the_simulations_column_asks_the_backend_once_per_change(tmp_path):
    from qdesignoptimizer.orchestrator.app import queue_state as qs

    bridge = Bridge(project=make_project(tmp_path))
    calls = []
    bridge.project.backend.simulations_summary = lambda folder: calls.append(1) or [
        "HFSS"
    ]
    job_id = bridge.project.add("A.calibrate")
    for _ in range(3):
        assert bridge.snapshot()["rows"][0]["simulations"] == ["HFSS"]
    assert len(calls) == 1
    (bridge.project.queue.folder(job_id) / "task.yaml").write_text(
        "value: 3.0\n", "utf-8"
    )
    bridge.snapshot()
    assert len(calls) == 2
    qs._SUMMARIES_SEEN.clear()  # pylint: disable=protected-access


def test_the_queue_names_the_modes_and_design_variables_of_the_opt_targets(tmp_path):
    bridge = Bridge(project=make_project(tmp_path))
    assert "design_var → opt_target" not in str(
        layout.queue_table(_queued(bridge), None)
    )
    bridge.project.backend.targets_used = lambda folder: [
        {"name": "t", "kind": "kappa", "modes": ["res_1"], "design_var": "v_coupl"},
        {"name": "a", "kind": "nonlin", "modes": ["q", "q"], "design_var": "v_w"},
        {"name": "c", "kind": "nonlin", "modes": ["q", "res_1"], "design_var": "v_c"},
    ]
    snap = _queued(bridge)
    for page in (layout.queue_table(snap, None), layout.held_table(_held(snap), None)):
        text = str(page)
        assert "'v_coupl'" in text and "→ res_1 · kappa" in text
        assert "q · nonlin" in text and "q × q" not in text
        assert "q × res_1 · nonlin" in text
        assert "is changed to reach its target" in text
    assert "design_var → opt_target" in str(layout.queue_table(snap, None))
    # One iteration changes no design variable: the hover says so.
    snap["rows"][0]["study_type"] = layout.SINGLE_TYPE
    assert "is not changed" in str(layout.queue_table(snap, None))
    # Many targets: the first ones, the rest on hover.
    snap["rows"][0]["targets"] *= 3
    text = str(layout.queue_table(snap, None))
    assert f"+ {9 - layout.VARIABLES_SHOWN} more" in text
    # A swept design variable stands there without a target.
    snap["rows"][0].update(targets=[], swept={"v_len": "1um, 2um"})
    text = str(layout.queue_table(snap, None))
    assert "design_var → opt_target" in text and "'v_len'" in text
    # (The only arrow is the column title's.)
    assert "swept: v_len over 1um, 2um" in text and text.count("→") == 1


def _queued(bridge):
    from qdesignoptimizer.orchestrator.app import queue_state as qs

    qs._SUMMARIES_SEEN.clear()  # pylint: disable=protected-access
    if not bridge.project.queue.ids():
        bridge.project.add("A.calibrate")
    return bridge.snapshot()


def _held(snap):
    return {**snap, "held": snap["rows"]}


def test_an_untouched_entry_form_keeps_its_file_as_written():
    text = "# a header\nvalue: 1.0\nitems: [a, b]\n"
    assert Bridge.loop_entry_file("task.yaml", text, {'["value"]': "1.0"}) == text
    changed = Bridge.loop_entry_file("task.yaml", text, {'["value"]': "2"})
    assert changed.startswith("# a header") and "value: 2" in changed
    with pytest.raises(GuiError, match="not a number"):
        Bridge.loop_entry_file("task.yaml", text, {'["value"]': "x"})


def test_an_entry_files_item_is_duplicated_and_switched_off_in_place(loop_bridge):
    import yaml as _yaml

    from .test_loops import _spec

    loop_bridge.project.add_loop(_spec(max_rounds=1))
    Runner(loop_bridge.project).run()
    text = "targets:\n- {name: a, value: 1}\n- {name: b, value: 2}\n"
    app = build_app(project=loop_bridge.project)
    op = _callback(app, "_loop_entry_op")
    ids = [{"type": "lefile", "name": "t.yaml"}]
    field = {"type": "leff", "file": "t.yaml", "path": '["targets", 0, "value"]'}
    token = _triggered(
        '{"file":"t.yaml","op":"duplicate","path":"[\\"targets\\", 0]",'
        '"type":"lefop"}.n_clicks'
    )
    try:
        texts, panes, msg = op([1], [text], ids, ["5"], [field])
    finally:
        context_value.reset(token)
    assert msg["ok"], msg
    data = _yaml.safe_load(texts[0])
    # The form's edit is kept, and the item is copied with it.
    assert [t["value"] for t in data["targets"]] == [5, 5, 2]
    assert "lefop" in str(panes[0])
    token = _triggered(
        '{"file":"t.yaml","op":"toggle","path":"[\\"targets\\", 2]",'
        '"type":"lefop"}.n_clicks'
    )
    try:
        texts, _, _ = op([1], texts, ids, [], [])
    finally:
        context_value.reset(token)
    assert _yaml.safe_load(texts[0])["targets"][2]["active"] is False


def test_a_loop_block_is_typed_added_to_and_removed_from_as_rows(bridge):
    app = build_app(project=bridge.project)
    typed = _callback(app, "_loop_rows_typed")
    add = _callback(app, "_loop_rows_add")

    def row_ids(block, fields, n):
        return [
            {"type": "lrow", "block": block, "field": f, "index": i}
            for i in range(n)
            for f in fields
        ]

    ids = row_ids("set", ("var", "value", "lo", "hi"), 1)
    token = _triggered('{"block":"set","field":"value","index":0,"type":"lrow"}.value')
    try:
        out = typed(["B_value", "=v['B_value'] * 2", "50um", "200um"], ids, "", "", "")
    finally:
        context_value.reset(token)
    assert (
        out[0] == "B_value:\n  value: =v['B_value'] * 2\n  range:\n  - 50um\n  - 200um"
    )
    assert out[1] is no_update and out[2] is no_update  # other blocks untouched
    assert out[3] == ""
    token = _triggered('{"block":"first","type":"lrowadd"}.n_clicks')
    try:
        out = add([1], [], [], [], [{"label": "sweep", "value": "sweep"}], "", "", "")
    finally:
        context_value.reset(token)
    first_rows = out[1]
    assert out[0] is no_update and len(first_rows) == 1
    assert "'field': 'study'" in str(first_rows) and "sweep" in str(first_rows)
    token = _triggered('{"block":"set","index":0,"type":"lrowdel"}.n_clicks')
    try:
        out = add(
            [0],
            [1],
            ["B_value", "=1", "", ""],
            ids,
            [],
            "B_value:\n  value: '=1'",
            "",
            "",
        )
    finally:
        context_value.reset(token)
    assert out[0] == [] and out[3] == ""


def test_a_study_says_its_type(loop_bridge):
    from qdesignoptimizer.orchestrator.engine.backend import Words
    from qdesignoptimizer.orchestrator.engine.job import study_type

    from .test_loops import _spec

    assert study_type({"sweep": {"A_value": [1, 2]}}) == "Parameter sweep"
    assert study_type({"iterations": 1}) == "Single iteration"
    assert study_type({"iterations": 4}, simulation_only=True) == "Single iteration"
    assert study_type({"iterations": 4}) == "Optimization"
    qdo = Words(optimization="ANMod optimization")
    assert study_type({}, words=qdo) == "ANMod optimization"
    # The loop's sweep study says so in its chain, and in the queue.
    loop_bridge.project.add_loop(_spec())
    snap = loop_bridge.snapshot()
    (sweep,) = snap["loops"][0]["chain"]["studies"][:1]
    assert sweep["study_type"] == "Parameter sweep"
    assert "sweep · Parameter sweep (until)" in str(
        layout.loop_chain_line(snap["loops"][0]["chain"])
    )
    assert snap["rows"][0]["study_type"] == "Parameter sweep"
    assert "qs-tag-type" in str(layout.queue_table(snap, None))


def test_the_study_type_picks_what_is_shown_and_set():
    from qdesignoptimizer.orchestrator.app.callbacks import _solve_type_parts

    parts = ["iterations", "sweep"]
    fields = {"setting:iterations": "3", "setting:sweep": ""}
    rows = [{"var": "A_value", "mode": "list", "values": "1um, 2um"}]
    styles, out = _solve_type_parts(
        "Parameter sweep", parts, fields, rows, {"A_value": "1um"}
    )
    assert styles == [{"display": "none"}, {}]
    assert out == {"setting:sweep": "{A_value: [1um, 2um]}"}
    styles, out = _solve_type_parts("Single iteration", parts, fields, rows, {})
    assert styles == [{"display": "none"}, {"display": "none"}]
    assert out == {"setting:iterations": "1"}
    one = {"setting:iterations": "1", "setting:sweep": "{A_value: [1um]}"}
    styles, out = _solve_type_parts("ANMod optimization", parts, one, rows, {})
    assert styles == [{}, {"display": "none"}]
    assert out == {"setting:iterations": "", "setting:sweep": ""}


def test_the_editor_explains_its_fields(bridge):
    bridge.add("task", "A.calibrate")
    (job_id,) = bridge.project.queue.ids()
    data = bridge.details("queue", job_id)
    form = str(
        layout._job_form(  # pylint: disable=protected-access
            data["job"],
            data["settings_keys"],
            optimization=data["optimization"],
            check_names=data["check_names"],
        )
    )
    assert "solve-type" in form and "'label': ' Parameter sweep'" in form
    # The fake has no iterations setting: no Single iteration to pick.
    assert "'label': ' Single iteration'" not in form
    assert layout.study_type_options("ANMod optimization", ["iterations"]) == [
        "ANMod optimization",
        "Parameter sweep",
        "Single iteration",
    ]
    assert "abort: stop the runner here" in form
    assert "every target within its tolerance" in form
    for choice in ("no", "when on target", "always, off target too"):
        assert f"'label': '{choice}'" in form
    assert "every target must be within its tolerance" in form


def test_a_ministudys_modes_are_picked_from_the_projects():
    from qdesignoptimizer.orchestrator.app import form_layout
    from qdesignoptimizer.orchestrator.backends.qdo import mode_options

    targets = {
        "resonator_R1_freq": 5.2e9,
        "resonator_R1_kappa": 0.6e6,
        "resonator_R2_freq": 4.9e9,
        "qubit_a_to_resonator_R1_nonlin": 1e6,
    }
    assert mode_options(targets) == [
        {"value": "resonator_R2", "label": "resonator_R2 (4.9 GHz)"},
        {"value": "resonator_R1", "label": "resonator_R1 (5.2 GHz)"},
        {"value": "qubit_a", "label": "qubit_a"},
    ]
    assert form_layout.pick_into("[resonator_R1]", "resonator_R2", True) == (
        "[resonator_R1, resonator_R2]"
    )
    assert form_layout.pick_into("[resonator_R1]", "resonator_R1", True) == (
        "[resonator_R1]"
    )
    assert form_layout.pick_into("[]", "qubit_a", True) == "[qubit_a]"
    assert form_layout.pick_into("resonator_R1", "qubit_a", False) == "qubit_a"
    spec = {
        "name": "mini_study.yaml",
        "data": {"class": "a:MiniStudy", "args": {"modes": ["resonator_R1"]}},
        "choices": {
            '["args", "modes"]': {"options": mode_options(targets), "multi": True}
        },
    }
    drawn = str(form_layout.file_form(spec, True))
    assert "ffpick" in drawn and "add a mode ..." in drawn
    assert "ffpick" not in str(form_layout.file_form(spec, False))


def test_every_field_of_a_ministudy_and_its_capacitance_studies_has_a_hover():
    """A field QDO adds without a description here would show only its
    type on hover."""
    import inspect

    import qdesignoptimizer.sim_capacitance_matrix as cm
    from qdesignoptimizer.design_analysis_types import MiniStudy
    from qdesignoptimizer.orchestrator.app import form_layout

    classes = [MiniStudy] + [
        c
        for name, c in inspect.getmembers(cm, inspect.isclass)
        if c.__module__ == cm.__name__ and name.endswith("Study")
    ]
    assert len(classes) >= 4
    for cls in classes:
        fields = set(inspect.signature(cls.__init__).parameters) - {"self"}
        missing = sorted(fields - set(form_layout.FILE_FIELD_HELP))
        assert not missing, f"{cls.__name__}: no hover for {missing}"


def test_a_ministudy_value_says_on_hover_that_it_takes_a_formula():
    from qdesignoptimizer.orchestrator.app import form_layout, forms

    hover = form_layout._hover  # pylint: disable=protected-access
    number = forms.Field(("args", "delta_f"), "delta_f", "number", "0.03")
    # In a template a number takes a formula: the hover gives an example.
    assert "=p['resonator_1_freq'] / 1e9" in hover(number, "MiniStudy")
    assert hover(number, "MiniStudy").startswith("Mesh convergence")
    # In a queued study's own file it does not, and the hover does not say so.
    assert "formula" not in hover(number, "ministudy.yaml")
    written = forms.Field(("args", "mode_freq_GHz"), "mode_freq_GHz", "text", "=p['x']")
    for name in ("MiniStudy", "ministudy.yaml"):
        assert "A formula: calculated when the study starts" in hover(written, name)
    # Not for a list, an empty field, or the opt targets' form.
    names = forms.Field(("args", "modes"), "modes", "list", "[]")
    empty = forms.Field(
        ("args", "surface_properties"), "surface_properties", "none", ""
    )
    assert "formula" not in hover(names, "MiniStudy")
    assert "formula" not in hover(empty, "MiniStudy")
    assert "formula starting with =" not in hover(number, "opt_targets.yaml")
    # prop_to explains its own form, with an example.
    prop = forms.Field(("targets", 0, "prop_to"), "prop_to", "text", "v['x']")
    assert "without a leading =" in hover(prop, "opt_targets.yaml")
