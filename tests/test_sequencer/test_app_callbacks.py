"""GUI callbacks added with sweeps, analyses and stop now: driven as Dash
calls them, on the fake backend."""

from __future__ import annotations

import pytest
from dash import no_update
from dash._callback_context import context_value
from dash._utils import AttributeDict

from qdesignoptimizer.sequencer.app import layout
from qdesignoptimizer.sequencer.app.callbacks import follow_selection
from qdesignoptimizer.sequencer.app.queue_state import Bridge, GuiError
from qdesignoptimizer.sequencer.app.server import build_app
from qdesignoptimizer.sequencer.engine import state as st
from qdesignoptimizer.sequencer.engine.runner import Runner

from .helpers import make_project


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
    assert "measures only" in str(layout._measure_tag(row))
    assert layout._measure_tag({}) == []
    Runner(bridge.project).run()
    (done,) = bridge.snapshot()["completed"]
    assert done["simulation_only"]


def test_the_add_callback_passes_why_and_simulation_only(bridge):
    app = build_app(project=bridge.project)
    add = _callback(app, "_add")
    rev, msg, why, simonly = add(1, "task:A.calibrate", "", " check it ", ["on"], 0)
    assert msg["ok"] and rev == 1 and why == "" and simonly == []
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
    campaign_set = _callback(app, "_campaign_set")
    name = sorted(bridge.project.store_values())[0]
    old = bridge.project.store_values()[name]
    token = _triggered('{"index":"::","type":"cset"}.n_clicks')
    try:
        rev, msg = campaign_set([1], [name], [str(old)], [""], 0)
        assert msg["ok"] is False and rev is no_update  # no why: refused
        rev, msg = campaign_set([1], [name], [str(old)], ["same again"], 0)
    finally:
        context_value.reset(token)
    assert msg["ok"] and rev == 1, msg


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
    assert "L01" in str(layout.loops_table(snap, None))
    assert layout.loops_title(snap) == "Loops (1 running, 1 in all)"
    Runner(loop_bridge.project).run()
    snap = loop_bridge.snapshot()
    (row,) = snap["loops"]
    assert row["status"] == "max rounds reached"
    assert row["actions"] == ["more", "apply-step"]
    assert snap["completed"][0]["loop"] == "L01 round 1"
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
        '{"action":"apply-step","index":"L01","type":"loopact"}.n_clicks'
    )
    try:
        rev, msg, again = loop_act([1], 0, {"kind": "loop", "key": "L01"})
    finally:
        context_value.reset(token)
    assert msg["ok"], msg
    assert again["kind"] == "loop" and again["redraw"] == 1
    loop_save = _callback(app, "_loop_save")
    token = _triggered('{"index":"L01","type":"loopsave"}.n_clicks')
    try:
        rev, msg = loop_save([1], "max_rounds: 4\n", 0)
        assert msg["ok"], msg
        rev, msg = loop_save([1], "max_rounds: [\n", 0)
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
