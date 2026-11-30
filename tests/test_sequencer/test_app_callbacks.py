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
