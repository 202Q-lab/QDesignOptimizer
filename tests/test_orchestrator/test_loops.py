"""Loops (``engine/loop.py``) on the fake backend: a toy anticrossing
whose g follows the coupling variable ``B_value``."""

from __future__ import annotations

import json

import pytest

from qdesignoptimizer.orchestrator.engine import loop as lp
from qdesignoptimizer.orchestrator.engine import state as st
from qdesignoptimizer.orchestrator.engine.code_change import code_version
from qdesignoptimizer.orchestrator.engine.job import load_job
from qdesignoptimizer.orchestrator.engine.kept_code import changed_design
from qdesignoptimizer.orchestrator.engine.queue import QueueError, started_key
from qdesignoptimizer.orchestrator.engine.resolve import results_for
from qdesignoptimizer.orchestrator.engine.runner import Runner
from qdesignoptimizer.orchestrator.engine.sequence import SequenceError, parse_sequence
from qdesignoptimizer.orchestrator.engine.workspace import Workspace

from .helpers import make_project

# g = 12.16 MHz * B / 100um: the target 11.795 MHz needs B = 97.0um.
TOY = {
    "var": "A_value",
    "Lc": 8222.8,
    "g": 12.16e6,
    "g_var": "B_value",
    "g_ref": 100.0,
    "slope": 0.8645e6,
    "f0": 7.0e9,
}
FIT = {
    "function": "qdesignoptimizer.orchestrator.analyses:anticrossing",
    "args": {"var": "A_value", "near": 7.0e9, "output": "RO1_RF1_g", "plot": False},
}
WINDOW = [f"{x}um" for x in (8167, 8187, 8207, 8217, 8227, 8237, 8257, 8277)]


def _repeat(**over):
    repeat = {
        "studies": [
            {
                "name": "sweep",
                "task": "A.calibrate",
                "settings": {
                    "sweep": {
                        "A_value": "=linspace(r['sweep']['Lc'] - 55*um, "
                        "r['sweep']['Lc'] + 55*um, 8)"
                    }
                },
                "analysis": FIT,
            }
        ],
        "until": {"after": "sweep", "output": "RO1_RF1_g"},
        "set": {
            "B_value": {
                "value": "=v['B_value'] * p['RO1_RF1_g'] / r['sweep']['RO1_RF1_g']",
                "range": ["50um", "200um"],
            }
        },
        "max_rounds": 3,
        "first": {"sweep": {"settings": {"sweep": {"A_value": WINDOW}}}},
        "finally": {
            "set": {
                "A_value": {
                    "value": "=r['sweep']['Lc'] + p['RO1_RF1_delta'] / r['sweep']['slope']"
                }
            }
        },
    }
    repeat.update(over)
    return repeat


def _spec(**over):
    return parse_sequence(
        {"version": 1, "name": "Tune g", "repeat": _repeat(**over)}, "tune_g"
    )


@pytest.fixture
def project(tmp_path):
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
    return made


def _store(project):
    return json.loads(project.backend.store_path.read_text("utf-8"))


def _um(text: str) -> float:
    return float(str(text).replace("um", "").strip())


# -- the file ----------------------------------------------------------------


def test_a_loop_file_reads_with_named_entries_and_its_keys():
    spec = _spec()
    assert spec.loop["until"] == {"after": "sweep", "output": "RO1_RF1_g"}
    assert spec.loop["max_rounds"] == 3 and spec.loop["analysis_retries"] == 1
    assert [e.name for e in spec.entries] == ["sweep"]


def test_round_one_cannot_read_a_run_that_does_not_exist():
    with pytest.raises(SequenceError, match="give it round-1 keys"):
        _spec(first={})


def test_a_step_needs_a_range():
    with pytest.raises(SequenceError, match="needs a range"):
        _spec(set={"B_value": {"value": "100um"}})


def test_a_loop_needs_a_tolerance_on_its_output(project):
    project.backend.specs = {}
    with pytest.raises(QueueError, match="has no tolerance"):
        project.add_loop(_spec())


def test_a_plain_sequence_call_refuses_a_loop(project):
    with pytest.raises(QueueError, match="is a loop"):
        project.add_sequence(_spec())


# -- running -----------------------------------------------------------------


def test_a_loop_converges_in_two_rounds_and_places_the_filter(project):
    loop_id = project.add_loop(_spec(), why="tune g")
    assert loop_id == "L01"
    assert project.queue.ids() == ["L01-sweep-r1a1"]
    Runner(project).run()
    state = lp.load(project, loop_id)
    assert state["status"] == lp.CONVERGED, state["message"]
    assert state["round"] == 2
    rounds = state["history"]
    assert rounds[0]["verdict"] == "not met" and rounds[1]["verdict"] == lp.CONVERGED
    # The step: B scaled by g_target / g_measured (120um * 11.795 / 14.592).
    step = rounds[0]["step"]["values"]["B_value"]
    assert _um(step) == pytest.approx(97.0, rel=2e-3)
    # finally: the filter at Lc + delta / slope.
    assert _um(_store(project)["A_value"]) == pytest.approx(
        8222.8 + 20e6 / 0.8645e6, abs=0.5
    )
    names = sorted(p.name.rsplit("_", 1)[0] for p in project.queue.completed())
    assert names == ["L01-sweep-r1a1", "L01-sweep-r2a1"]
    assert "round 2/3" in lp.summary(state)


def test_code_edited_while_the_last_study_solves_is_not_its_values(
    project, monkeypatch
):
    code = project.root / "code.py"
    code.write_text("PAD = 1\n", "utf-8")
    values = {"A_value": "8000um", "B_value": "97um"}  # on target at once
    project.backend.store_path.write_text(json.dumps(values), "utf-8")
    real = project.backend.run

    def run(folder, job):
        code.write_text("PAD = 2\n", "utf-8")
        return real(folder, job)

    monkeypatch.setattr(project.backend, "run", run)
    loop_id = project.add_loop(_spec())
    Runner(project).run()
    state = lp.load(project, loop_id)
    assert state["status"] == lp.CONVERGED, state["message"]
    (done,) = project.queue.completed()
    ran_with = st.result_of(done)["code"]
    assert ran_with != code_version(project)
    assert project.backend.value_codes("")["A_value"] == ran_with
    assert changed_design(project, [ran_with]) == {ran_with: ["code.py"]}


def test_the_last_round_does_not_take_its_step_unless_asked(project):
    loop_id = project.add_loop(_spec(max_rounds=1))
    Runner(project).run()
    state = lp.load(project, loop_id)
    assert state["status"] == lp.MAX_ROUNDS and state["untaken"]
    assert _store(project)["B_value"] == "120um"  # what g was measured with
    lp.act(project, loop_id, "apply-step")
    state = lp.load(project, loop_id)
    assert state["status"] == lp.MAX_ROUNDS and state["message"] == "step applied"
    assert _um(_store(project)["B_value"]) == pytest.approx(97.0, rel=2e-3)
    # One more round measures at the new value and converges.
    lp.act(project, loop_id, "more")
    Runner(project).run()
    assert lp.load(project, loop_id)["status"] == lp.CONVERGED


def test_one_more_round_takes_an_untaken_step_first(project):
    loop_id = project.add_loop(_spec(max_rounds=1))
    Runner(project).run()
    lp.act(project, loop_id, "more")
    state = lp.load(project, loop_id)
    assert state["round"] == 2 and state["spec"]["max_rounds"] == 2
    assert _um(_store(project)["B_value"]) == pytest.approx(97.0, rel=2e-3)
    Runner(project).run()
    assert lp.load(project, loop_id)["status"] == lp.CONVERGED


def test_stop_after_this_round_leaves_the_step_untaken(project):
    loop_id = project.add_loop(_spec())
    lp.act(project, loop_id, "stop-after-round")
    Runner(project).run()
    state = lp.load(project, loop_id)
    assert state["status"] == lp.STOPPED and state["untaken"]
    assert _store(project)["B_value"] == "120um"
    lp.act(project, loop_id, "resume")
    Runner(project).run()
    assert lp.load(project, loop_id)["status"] == lp.CONVERGED


def test_an_unbracketed_sweep_is_retried_once_with_its_window_recentred(project):
    far = [f"{x}um" for x in (8300, 8320, 8340, 8360, 8380, 8400, 8420, 8440)]
    loop_id = project.add_loop(
        _spec(first={"sweep": {"settings": {"sweep": {"A_value": far}}}})
    )
    Runner(project).run()
    state = lp.load(project, loop_id)
    retries = state["history"][0].get("retries") or []
    assert len(retries) == 1 and retries[0]["entry"] == "sweep"
    assert any(p.name.startswith("L01-sweep-r1a2") for p in project.queue.completed())
    assert state["status"] == lp.CONVERGED, state["message"]


def test_a_failure_without_a_retry_fails_the_loop_not_the_runner(project):
    project.backend.toy = None  # no modes: the fit fails, no retry_with
    loop_id = project.add_loop(_spec())
    other = project.add("B.measure")
    result = Runner(project).run()
    assert lp.load(project, loop_id)["status"] == lp.FAILED
    assert result.status == st.FINISHED  # on_failure: continue
    assert other not in project.queue.ids()


def test_a_study_cut_off_with_its_runner_is_run_again(project):
    loop_id = project.add_loop(_spec(max_rounds=1))
    (job_id,) = project.queue.ids()
    # The runner died mid-study: its folder is in completed/, marked
    # interrupted by the next runner.
    folder = project.queue.start(project.queue.claim(job_id), job_id)
    st.write_json(folder / st.RESULT_FILE, {"id": job_id, "status": st.RUNNING})
    Runner(project).run()
    state = lp.load(project, loop_id)
    assert state["current"] == ""  # ended
    runs = [p.name for p in project.queue.completed()]
    assert any(n.startswith(f"{job_id}_r2_") for n in runs), runs
    assert state["status"] == lp.MAX_ROUNDS


def _cut_off(project, job_id):
    """``job_id`` as its runner left it when it died."""
    folder = project.queue.start(project.queue.claim(job_id), job_id)
    record = {"id": job_id, "status": st.FAILED, "interrupted": True}
    st.write_json(folder / st.RESULT_FILE, record)
    project.queue.finish(folder, False)


def test_a_requeued_study_is_not_left_behind_by_a_restart(project):
    loop_id = project.add_loop(_spec(max_rounds=1))
    (job_id,) = project.queue.ids()
    _cut_off(project, job_id)
    lp.advance(project)
    assert project.queue.ids() == [f"{job_id}_r2"]
    lp.restart_round(project, loop_id)
    assert project.queue.ids() == [f"{job_id}x1"]


def test_a_requeued_study_is_made_again_with_its_edited_files(project):
    loop_id = project.add_loop(_spec(max_rounds=1))
    (job_id,) = project.queue.ids()
    before, after = project.add("B.measure"), project.add("B.measure")
    _cut_off(project, job_id)
    lp.advance(project)
    project.queue.save_order([before, f"{job_id}_r2", after])
    text = "value: 2.0\n"
    lp.set_entry_files(project, loop_id, "sweep", {"task.yaml": text})
    # Not under its first id: the loop would take the run that was cut off.
    again = lp.remake_queued(project, loop_id, "sweep")
    assert project.queue.ids() == [before, again, after]
    assert (project.queue.folder(again) / "task.yaml").read_text("utf-8") == text
    assert "requeue_at" not in lp.load(project, loop_id)


def test_a_remade_study_keeps_its_place_among_several_projects(project, tmp_path):
    other = make_project(tmp_path / "other")
    both = Workspace([project, other])
    loop_id = project.add_loop(_spec(max_rounds=1), workspace=both)
    (job_id,) = project.queue.ids()
    both.added(other, [other.add("B.measure")])
    both.added(other, [other.add("B.measure")])
    first, last = other.queue.ids()
    _cut_off(project, job_id)
    lp.advance(project, both)

    def key(one, study):
        return both.key(both.name_of(one), study)

    own = key(project, f"{job_id}_r2")
    both.save_order([key(other, first), own, key(other, last)])
    again = lp.remake_queued(project, loop_id, "sweep", both)
    assert both.ids() == [key(other, first), key(project, again), key(other, last)]


def test_removing_a_requeued_study_stops_its_loop(project):
    loop_id = project.add_loop(_spec())
    (job_id,) = project.queue.ids()
    _cut_off(project, job_id)
    lp.advance(project)
    project.queue.remove(f"{job_id}_r2")
    lp.advance(project)
    assert project.queue.ids() == []
    state = lp.load(project, loop_id)
    assert state["status"] == lp.STOPPED and "removed" in state["message"]
    lp.act(project, loop_id, "resume")
    assert project.queue.ids() == [f"{job_id}x1"]


def test_a_study_removed_and_requeued_by_the_person_goes_on_in_its_loop(project):
    loop_id = project.add_loop(_spec())
    (job_id,) = project.queue.ids()
    _cut_off(project, job_id)
    lp.advance(project)
    project.queue.remove(f"{job_id}_r2")
    (cut,) = project.runs_of(job_id)
    project.queue.requeue(cut, project.words)
    Runner(project).run()
    assert lp.load(project, loop_id)["status"] == lp.CONVERGED


def test_a_loop_that_lost_its_requeued_study_can_be_resumed(project):
    loop_id = project.add_loop(_spec())
    (job_id,) = project.queue.ids()
    _cut_off(project, job_id)
    lp.advance(project)
    project.queue.remove(f"{job_id}_r2")
    lp.advance(project)
    assert "requeued_of" not in lp.load(project, loop_id)
    lp.act(project, loop_id, "resume")
    Runner(project).run()
    assert lp.load(project, loop_id)["status"] == lp.CONVERGED


@pytest.mark.parametrize("rounds, button", [(3, "resume"), (1, "more")])
def test_a_value_set_by_hand_counts_as_the_rounds_step(project, rounds, button):
    loop_id = project.add_loop(_spec(max_rounds=rounds))
    lp.act(project, loop_id, "stop-after-round")
    Runner(project).run()
    project.set_values("", {"B_value": "97um"})
    with pytest.raises(lp.LoopError, match="97um was set since round 1"):
        lp.act(project, loop_id, "apply-step")
    assert "counts as the step" in lp.act(project, loop_id, button)
    Runner(project).run()
    state = lp.load(project, loop_id)
    assert (state["status"], state["round"]) == (lp.CONVERGED, 2)
    assert [w["kind"] for r in state["history"] for w in r.get("writes", [])] == [
        "finally"
    ]


def test_a_value_set_by_hand_while_a_round_is_solved_does_not_block_resume(
    project, monkeypatch
):
    loop_id = project.add_loop(_spec())
    real, done = type(project.backend).run, []

    def run(self, folder, job):
        result = real(self, folder, job)
        if not done:
            done.append(project.set_values("", {"B_value": "97um"}))
        return result

    monkeypatch.setattr(type(project.backend), "run", run)
    Runner(project).run()
    state = lp.load(project, loop_id)
    assert (
        state["status"] == lp.STOPPED and "something else wrote it" in state["message"]
    )
    lp.act(project, loop_id, "resume")
    Runner(project).run()
    assert lp.load(project, loop_id)["status"] == lp.CONVERGED


def test_one_more_round_after_a_refused_step_does_a_round(project, monkeypatch):
    loop_id = project.add_loop(_spec(max_rounds=1))
    Runner(project).run()
    state = lp.load(project, loop_id)
    state["applying_to"] = lp.MAX_ROUNDS  # its step was cut off midway once
    lp.save(project, state)
    lp.act(project, loop_id, "more")
    assert project.queue.ids() == ["L01-sweep-r2a1"]


def test_stop_in_the_last_round_ends_like_the_last_round(project):
    loop_id = project.add_loop(_spec(max_rounds=1))
    lp.act(project, loop_id, "stop-after-round")
    Runner(project).run()
    state = lp.load(project, loop_id)
    assert state["status"] == lp.MAX_ROUNDS and state["untaken"]


def test_resume_takes_no_step_after_what_is_now_the_last_round(project):
    loop_id = project.add_loop(_spec())
    lp.act(project, loop_id, "stop-after-round")
    Runner(project).run()
    lp.edit(project, loop_id, {"max_rounds": 1})
    lp.act(project, loop_id, "resume")
    state = lp.load(project, loop_id)
    assert state["status"] == lp.MAX_ROUNDS and state["untaken"]
    assert _store(project)["B_value"] == "120um"


@pytest.mark.parametrize("changed", [True, False])
def test_an_edited_window_wins_over_a_retrys(project, changed):
    far = [f"{x}um" for x in (8300, 8320, 8340, 8360, 8380, 8400, 8420, 8440)]
    loop_id = project.add_loop(
        _spec(first={"sweep": {"settings": {"sweep": {"A_value": far}}}})
    )
    (job_id,) = project.queue.ids()
    runner = Runner(project)
    left, real = [1], runner._next
    runner._next = lambda keys: real(keys) if left and left.pop() else (None, False)
    runner.run()
    (again,) = project.queue.ids()
    retried = project.job(again).settings["sweep"]["A_value"]
    assert again != job_id and retried != far
    mine = ["8200um", "8210um", "8220um", "8230um", "8240um"] if changed else far
    settings = {"sweep": {"A_value": mine}}
    lp.edit(project, loop_id, {"entries": {"sweep": {"settings": settings}}})
    again = lp.remake_queued(project, loop_id, "sweep")
    used = project.job(again).settings["sweep"]["A_value"]
    assert used == (mine if changed else retried)


def test_a_stopped_loop_whose_step_was_applied_resumes_with_the_next_round(project):
    loop_id = project.add_loop(_spec())
    lp.act(project, loop_id, "stop-after-round")
    Runner(project).run()
    lp.act(project, loop_id, "apply-step")
    assert lp.load(project, loop_id)["status"] == lp.STOPPED
    lp.act(project, loop_id, "resume")
    assert project.queue.ids() == ["L01-sweep-r2a1"]
    Runner(project).run()
    assert lp.load(project, loop_id)["status"] == lp.CONVERGED


def test_stop_after_this_round_holds_while_the_steps_study_runs(project, monkeypatch):
    loop_id = project.add_loop(_chain_spec())
    real = type(project.backend).run

    def run(self, folder, job):
        if job.task == "B.measure":
            lp.act(project, loop_id, "stop-after-round")
        return real(self, folder, job)

    monkeypatch.setattr(type(project.backend), "run", run)
    Runner(project).run()
    state = lp.load(project, loop_id)
    assert (state["status"], state["round"]) == (lp.STOPPED, 1)
    assert "step taken" in state["message"] and not state["flags"]
    assert _um(_store(project)["B_value"]) == pytest.approx(97.0, rel=2e-3)
    lp.act(project, loop_id, "resume")
    assert project.queue.ids() == ["L01-sweep-r2a1"]


def test_resume_judges_a_retry_that_succeeded_without_solving_it_again(
    project, monkeypatch
):
    far = [f"{x}um" for x in (8300, 8320, 8340, 8360, 8380, 8400, 8420, 8440)]
    loop_id = project.add_loop(
        _spec(first={"sweep": {"settings": {"sweep": {"A_value": far}}}})
    )
    real = type(project.backend).run

    def run(self, folder, job):
        if "a2" in job.id:  # the step then refuses the store's value
            project.set_values("", {"B_value": "121um"})
        return real(self, folder, job)

    monkeypatch.setattr(type(project.backend), "run", run)
    Runner(project).run()
    assert lp.load(project, loop_id)["status"] == lp.STOPPED
    project.set_values("", {"B_value": "120um"})
    lp.act(project, loop_id, "resume")
    assert project.queue.ids() == ["L01-sweep-r2a1"]
    runs = lp.load(project, loop_id)["history"][0]["runs"]["sweep"]
    assert len(runs) == 1 and "a2" in runs[0]


def test_a_restarted_round_forgets_the_retry_that_was_under_way(project):
    loop_id = project.add_loop(_spec())
    state = lp.load(project, loop_id)
    state.update(retry={"sweep": {}}, applying_to=lp.STOPPED, requeue_at=3)
    lp.save(project, state)
    lp.restart_round(project, loop_id)
    state = lp.load(project, loop_id)
    assert not {"retry", "applying_to", "requeue_at"} & set(state)


def test_an_edit_in_round_one_counts_in_round_one(project):
    project.backend.toy = None
    loop_id = project.add_loop(_spec(analysis_retries=0))
    Runner(project).run()
    mine = ["8200um", "8210um", "8220um", "8230um"]
    changes = {"sweep": {"settings": {"sweep": {"A_value": mine}}}}
    lp.edit(project, loop_id, {"entries": changes})
    lp.act(project, loop_id, "resume")
    (job_id,) = project.queue.ids()
    assert project.job(job_id).settings["sweep"] == {"A_value": mine}


def test_an_edit_that_reads_the_loops_own_results_waits_for_round_two(project):
    loop_id = project.add_loop(_spec())
    before = lp.load(project, loop_id)["spec"]["first"]
    window = lp.load(project, loop_id)["spec"]["entries"][0]["settings"]
    said = lp.edit(project, loop_id, {"entries": {"sweep": {"settings": window}}})
    assert "sweep's settings from round 2" in said
    assert lp.load(project, loop_id)["spec"]["first"] == before


def test_a_loop_with_a_bad_time_limit_is_refused(project):
    spec = _spec()
    spec.loop["entries"][0]["settings"]["timeout_hours"] = "2h"
    with pytest.raises(QueueError, match="number of hours"):
        project.add_loop(spec)


def test_a_write_cut_off_before_its_record_is_recorded_on_resume(project):
    loop_id = project.add_loop(_spec())
    state = lp.load(project, loop_id)
    values, notes = {"B_value": "97um"}, {"B_value": {"before": "120um"}}
    state["pending"] = {"kind": "set", "values": values, "notes": notes}
    lp.save(project, state)
    project.commit(values, "")  # the runner was killed here
    lp.advance(project)
    assert (
        "loop L01" in project.backend.value_sources("design_variables.json")["B_value"]
    )


def test_a_study_past_its_time_limit_fails_its_loop(project):
    # Run again, it would only be cut off again, for ever.
    loop_id = project.add_loop(_spec())
    (job_id,) = project.queue.ids()
    folder = project.queue.start(project.queue.claim(job_id), job_id)
    record = {"id": job_id, "status": st.FAILED, "interrupted": True}
    record.update(outcome=st.TIMED_OUT, message="timed out after 2 h")
    st.write_json(folder / st.RESULT_FILE, record)
    project.queue.finish(folder, False)
    lp.advance(project)
    state = lp.load(project, loop_id)
    assert state["status"] == lp.FAILED and "timed out" in state["message"]
    assert project.queue.ids() == []


@pytest.mark.parametrize("change", ["", "a comment", "a setting"])
def test_resume_keeps_the_points_a_sweep_solved_before_its_time_limit(project, change):
    import yaml

    from qdesignoptimizer.orchestrator.engine import sweep as sw
    from qdesignoptimizer.orchestrator.engine.job import JOB_FILE

    loop_id = project.add_loop(_spec(max_rounds=1))
    Runner(project).run()
    (cut,) = project.queue.completed()
    # As if it had been cut off after three points.
    points = json.loads((cut / sw.POINTS_FILE).read_text("utf-8"))[:3]
    (cut / sw.POINTS_FILE).write_text(json.dumps(points), "utf-8")
    record = {**st.result_of(cut), "status": st.FAILED, "outcome": st.TIMED_OUT}
    st.write_json(cut / st.RESULT_FILE, {**record, "interrupted": True})
    if change == "a comment":  # QDO's files say when they were generated
        for file in (cut / "resolved").glob("*.yaml"):
            file.write_text("# generated earlier\n" + file.read_text("utf-8"), "utf-8")
    if change == "a setting":  # its points were solved otherwise
        raw = yaml.safe_load((cut / JOB_FILE).read_text("utf-8"))
        raw["settings"]["seconds"] = 0.001
        (cut / JOB_FILE).write_text(yaml.safe_dump(raw), "utf-8")
    state = lp.load(project, loop_id)
    state.update(status=lp.FAILED, untaken=False, latest={})
    lp.save(project, state)
    lp.act(project, loop_id, "resume")
    Runner(project).run()
    (again,) = (
        p for p in project.queue.completed() if p.name.startswith("L01-sweep-r1a1x1")
    )
    solved = json.loads((again / sw.POINTS_FILE).read_text("utf-8"))
    assert len(solved) == 8
    kept = 0 if change == "a setting" else 3
    reused = [bool(p.get("reused_from")) for p in solved]
    assert reused == [True] * kept + [False] * (8 - kept)


def test_a_removed_study_stops_its_loop(project):
    loop_id = project.add_loop(_spec())
    (job_id,) = project.queue.ids()
    project.queue.remove(job_id)
    lp.advance(project)
    state = lp.load(project, loop_id)
    assert state["status"] == lp.STOPPED and "removed" in state["message"]


def test_a_write_that_fails_stays_pending_until_resumed(project):
    loop_id = project.add_loop(_spec(max_rounds=2))
    project.backend.fail_commit = True
    Runner(project).run()
    state = lp.load(project, loop_id)
    assert state["status"] == lp.FAILED and state["pending"]["kind"] == "set"
    project.backend.fail_commit = False
    lp.act(project, loop_id, "resume")
    assert lp.load(project, loop_id)["pending"] is None
    Runner(project).run()
    assert lp.load(project, loop_id)["status"] == lp.CONVERGED


@pytest.mark.parametrize("max_rounds", [2, 1])
def test_a_write_that_fails_once_is_not_made_behind_the_loops_back(
    project, monkeypatch, max_rounds
):
    """It is the person's Resume that tries again, not the next pass."""
    over = {} if max_rounds == 2 else {"step_after_last_round": True}
    loop_id = project.add_loop(_spec(max_rounds=max_rounds, **over))
    write, calls = project.set_values, []

    def once(*args, **kwargs):
        calls.append(args)
        if len(calls) == 1:
            raise OSError("the file is open elsewhere")
        return write(*args, **kwargs)

    monkeypatch.setattr(project, "set_values", once)
    Runner(project).run()
    state = lp.load(project, loop_id)
    assert state["status"] == lp.FAILED and state["pending"] and len(calls) == 1
    assert _store(project)["B_value"] == "120um"
    lp.act(project, loop_id, "resume")
    assert lp.load(project, loop_id)["pending"] is None
    assert _store(project)["B_value"] != "120um"


def test_a_second_loop_queues_behind_the_first(project):
    first = project.add_loop(_spec())
    second = project.add_loop(_spec())
    assert lp.load(project, second)["status"] == lp.RUNNING
    assert project.queue.ids() == ["L01-sweep-r1a1", "L02-sweep-r1a1"]
    Runner(project).run()
    assert lp.load(project, first)["status"] == lp.CONVERGED
    assert lp.load(project, second)["status"] == lp.CONVERGED
    # The first ran its rounds before the second began.
    runs = sorted(project.queue.completed(), key=started_key)
    assert [p.name.split("-")[0] for p in runs] == ["L01", "L01", "L02"]


def test_a_loop_holds_its_place_in_the_queue(project):
    """Added after a study, its first study waits behind it; once the
    loop runs, its next study goes to the top, ahead of a study queued
    later."""
    before = project.add("B.measure")
    loop_id = project.add_loop(_spec())
    assert project.queue.ids() == [before, "L01-sweep-r1a1"]
    after = project.add("B.measure")
    Runner(project).run()
    runs = sorted(project.queue.completed(), key=started_key)
    ran = [p.name.rsplit("_", 1)[0] for p in runs]
    assert ran == [before, "L01-sweep-r1a1", "L01-sweep-r2a1", after]
    assert lp.load(project, loop_id)["status"] == lp.CONVERGED


def test_a_study_after_the_loop_waits_for_it_and_reads_its_results(project):
    loop_id = project.add_loop(_spec())
    after = project.add("B.measure", needs=[loop_id])
    assert project.need_state(loop_id) == "queued"
    Runner(project).run()
    assert project.need_state(loop_id) == "done"
    assert after not in project.queue.ids()
    run = project.runs_of(after)[-1]
    results, _ = results_for(project, load_job(run, project.words))
    assert "RO1_RF1_g" in results["L01.sweep"]


def test_edit_changes_values_only(project):
    loop_id = project.add_loop(_spec())
    lp.edit(project, loop_id, {"max_rounds": 5})
    assert lp.load(project, loop_id)["spec"]["max_rounds"] == 5
    with pytest.raises(lp.LoopError, match="only"):
        lp.edit(project, loop_id, {"studies": []})
    with pytest.raises(lp.LoopError, match="entries cannot be added"):
        lp.edit(project, loop_id, {"entries": {"other": {"settings": {}}}})
    with pytest.raises(lp.LoopError, match="max_rounds must be"):
        lp.edit(project, loop_id, {"max_rounds": 0})


def test_the_buttons_check_the_status(project):
    loop_id = project.add_loop(_spec())
    with pytest.raises(lp.LoopError, match="resume is for"):
        lp.act(project, loop_id, "resume")
    with pytest.raises(lp.LoopError, match="choose one of"):
        lp.act(project, loop_id, "jump")


def test_a_code_change_restart_starts_the_round_again(project):
    from qdesignoptimizer.orchestrator.engine.code_change import (
        decide,
        sequence_of,
        went_on,
    )

    loop_id = project.add_loop(_spec())
    (held,) = project.queue.ids()
    assert sequence_of(project.job(held)) == loop_id
    assert decide(project, loop_id, "restart") == []
    assert went_on(project, loop_id) == "L01: round 1 starts again on the new code"
    state = lp.load(project, loop_id)
    assert state["status"] == lp.RUNNING and state["restarts"] == 1
    (again,) = project.queue.ids()
    assert again != held and again.startswith(f"{loop_id}-sweep-r1a1")
    Runner(project).run()
    assert lp.load(project, loop_id)["status"] == lp.CONVERGED


def test_a_loop_check_refuses_what_its_studies_do_not_give(project):
    bad = _spec(
        set={
            "B_value": {"value": "=r['sweep']['nope'] * 1", "range": ["50um", "200um"]}
        }
    )
    with pytest.raises(QueueError, match="nope"):
        project.add_loop(bad)
    with pytest.raises(QueueError, match="not in um"):
        project.add_loop(
            _spec(set={"B_value": {"value": "7GHz", "range": ["50um", "200um"]}})
        )


def test_the_loop_command_shows_and_presses(project, capsys):
    from qdesignoptimizer.orchestrator.engine.cli import main

    project.add_loop(_spec(max_rounds=1))
    Runner(project).run()
    adapter = project.backend.root / "orchestrator.py"
    adapter.write_text(
        "from pathlib import Path\n"
        "from qdesignoptimizer.orchestrator.backends.fake import FakeBackend\n"
        "def make_backend():\n"
        "    b = FakeBackend(Path(__file__).parent)\n"
        f"    b.params = {project.backend.params!r}\n"
        f"    b.specs = {project.backend.specs!r}\n"
        f"    b.toy = {project.backend.toy!r}\n"
        "    return b\n",
        "utf-8",
    )
    assert main([str(adapter), "loop"]) == 0
    assert "L01" in capsys.readouterr().out
    assert main([str(adapter), "loop", "L01", "apply-step"]) == 0
    assert "applying the step" in capsys.readouterr().out
    assert main([str(adapter), "loop", "L01", "resume"]) == 1
    assert "resume is for" in capsys.readouterr().err


# -- loops that do not get there -------------------------------------------------


def test_a_loop_whose_step_is_clamped_ends_at_max_rounds(project):
    """The range keeps the coupling at 110um or more, where g stays +10%:
    every round is not met, each step is clamped, and the last round's
    step is left untaken."""
    loop_id = project.add_loop(
        _spec(
            set={
                "B_value": {
                    "value": "=v['B_value'] * p['RO1_RF1_g'] / r['sweep']['RO1_RF1_g']",
                    "range": ["110um", "200um"],
                }
            }
        )
    )
    Runner(project).run()
    state = lp.load(project, loop_id)
    assert state["status"] == lp.MAX_ROUNDS and state["round"] == 3
    assert [r["verdict"] for r in state["history"]] == ["not met"] * 3
    for one in state["history"][:2]:
        note = one["step"]["notes"]["B_value"]
        assert note["clamped"] and note["computed"] < 110
        assert _um(one["step"]["values"]["B_value"]) == pytest.approx(110)
    assert "step" not in state["history"][2] and state["untaken"]
    assert _um(_store(project)["B_value"]) == pytest.approx(110)
    # No finally: it did not converge.
    assert _um(_store(project)["A_value"]) == pytest.approx(8000)
    assert project.need_state(loop_id) == "failed"
    assert "max rounds reached" in lp.summary(state)


def test_a_loop_on_target_but_with_a_large_error_is_unresolved(project):
    """g within 5% but measured to worse than 5%: the loop does not call
    it converged, takes no step, and One more round measures again at
    the same design."""
    project.backend.store_path.write_text(
        json.dumps({"A_value": "8000um", "B_value": "97um"}), "utf-8"
    )
    project.backend.toy = {**TOY, "noise": 2e6}  # g +3.0% ± 6.9%
    loop_id = project.add_loop(_spec())
    Runner(project).run()
    state = lp.load(project, loop_id)
    assert state["status"] == lp.UNRESOLVED, state["message"]
    judged = state["history"][0]["until"]
    assert abs(judged["deviation"]) <= 0.05 < judged["error"]
    assert "error exceeds it" in state["message"]
    assert _store(project)["B_value"] == "97um"  # no step
    lp.act(project, loop_id, "more")
    state = lp.load(project, loop_id)
    assert state["round"] == 2 and state["status"] == lp.RUNNING
    assert _store(project)["B_value"] == "97um"


# -- regressions ------------------------------------------------------------


def test_an_output_that_was_not_judged_fails_the_loop_rather_than_stepping(project):
    loop_id = project.add_loop(_spec())
    project.backend.specs = {"RO1_RF1_delta": {"unit": "Hz"}}  # tolerance gone
    Runner(project).run()
    state = lp.load(project, loop_id)
    assert state["status"] == lp.FAILED and "was not judged" in state["message"]
    assert _store(project)["B_value"] == "120um"  # no step


def test_resume_after_a_failed_study_solves_it_again(project):
    project.backend.toy = None  # the fit fails
    loop_id = project.add_loop(_spec())
    Runner(project).run()
    assert lp.load(project, loop_id)["status"] == lp.FAILED
    project.backend.toy = dict(TOY)
    lp.act(project, loop_id, "resume")
    (again,) = project.queue.ids()
    assert again == "L01-sweep-r1a1x1"
    Runner(project).run()
    assert lp.load(project, loop_id)["status"] == lp.CONVERGED


def test_store_values_are_compared_as_quantities():
    assert lp._same_value("600 um", "600um")
    assert lp._same_value("600um", "0.6mm")
    assert not lp._same_value("600um", "601um")
    assert not lp._same_value("600um", "600Hz")


def test_a_loop_that_raises_while_driven_fails(project, monkeypatch):
    loop_id = project.add_loop(_spec())

    def broken(*_a, **_k):
        raise OSError("held open")

    monkeypatch.setattr(project, "runs_of", broken)
    monkeypatch.setattr(project, "pending_state", lambda _id: "")
    lp.advance(project)
    state = lp.load(project, loop_id)
    assert state["status"] == lp.FAILED and "held open" in state["message"]


def test_stop_after_this_round_is_forgotten_once_a_round_is_judged(project):
    project.backend.store_path.write_text(
        json.dumps({"A_value": "8000um", "B_value": "97um"}), "utf-8"
    )
    project.backend.toy = {**TOY, "noise": 2e6}  # unresolved
    loop_id = project.add_loop(_spec())
    lp.act(project, loop_id, "stop-after-round")
    Runner(project).run()
    state = lp.load(project, loop_id)
    assert state["status"] == lp.UNRESOLVED and not state["flags"]


# -- several studies a round -----------------------------------------------------


def _chain_spec(**over):
    """sweep (judged) -> measure (the step's study, reads the sweep) ->
    set: a Q3D round's shape, on the fake backend."""
    repeat = _repeat(**over)
    repeat["studies"] = [
        repeat["studies"][0],
        {
            "name": "measure",
            "task": "B.measure",
            "simulation_only": True,
            "needs": ["sweep"],
        },
    ]
    return parse_sequence(
        {"version": 1, "name": "Tune g, two studies", "repeat": repeat}, "tune_g2"
    )


def test_a_round_of_two_studies_runs_the_step_study_only_when_not_met(project):
    loop_id = project.add_loop(_chain_spec())
    Runner(project).run()
    state = lp.load(project, loop_id)
    assert state["status"] == lp.CONVERGED, state["message"]
    runs = sorted(project.queue.completed(), key=started_key)
    ran = [p.name.rsplit("_", 1)[0] for p in runs]
    # Round 1 not met: its step's study, then set:. Round 2 converged:
    # no step, so no measure.
    assert ran == ["L01-sweep-r1a1", "L01-measure-r1a1", "L01-sweep-r2a1"]
    assert state["history"][0]["runs"] == {
        "sweep": [runs[0].name],
        "measure": [runs[1].name],
    }
    assert _um(state["history"][0]["step"]["values"]["B_value"]) == pytest.approx(
        97.0, rel=2e-3
    )
    # The step's study read the round's sweep (by name).
    job = load_job(runs[1], project.words)
    assert job.needs_named["sweep"] == "L01-sweep-r1a1"


def test_a_failure_midway_through_a_round_and_resume(project, monkeypatch):
    real = type(project.backend).run
    calls = {"n": 0}

    def flaky(self, folder, job):
        if job.task == "B.measure" and calls["n"] == 0:
            calls["n"] += 1
            raise RuntimeError("mesh failed")
        return real(self, folder, job)

    monkeypatch.setattr(type(project.backend), "run", flaky)
    loop_id = project.add_loop(_chain_spec())
    Runner(project).run()
    state = lp.load(project, loop_id)
    assert state["status"] == lp.FAILED and "mesh failed" in state["message"]
    assert state["index"] == 1  # stopped at the step's study
    assert _store(project)["B_value"] == "120um"  # no step written
    lp.act(project, loop_id, "resume")
    assert project.queue.ids() == ["L01-measure-r1a1x1"]
    Runner(project).run()
    state = lp.load(project, loop_id)
    assert state["status"] == lp.CONVERGED, state["message"]
    assert state["round"] == 2


def test_a_loop_whose_study_could_not_run_is_refused_when_added(project):
    spec = _chain_spec()
    spec.loop["entries"][1]["settings"] = {"iterations": 1}
    with pytest.raises(QueueError, match="unknown setting"):
        project.add_loop(spec)


# -- a study edited for the next rounds ------------------------------------------


def test_a_study_that_has_run_is_edited_for_the_next_rounds(project):
    loop_id = project.add_loop(_spec(max_rounds=1))
    Runner(project).run()
    files, source = lp.entry_files(project, loop_id, "sweep")
    assert source.startswith("its latest study L01-sweep-r1a1")
    assert "task.yaml" in files and "design_variables.json" not in files
    import yaml

    data = yaml.safe_load(files["task.yaml"]) or {}
    data["step"] = 0.25  # finer
    edited = yaml.safe_dump(data)
    lp.set_entry_files(project, loop_id, "sweep", {"task.yaml": edited})
    assert lp.entry_files(project, loop_id, "sweep")[1].startswith("the loop's own")
    lp.act(project, loop_id, "more")
    (queued,) = project.queue.ids()
    assert "step: 0.25" in (project.queue.folder(queued) / "task.yaml").read_text(
        "utf-8"
    )
    # The project's template is untouched: a study added now has none.
    other = project.add("A.calibrate")
    assert "step: 0.25" not in (project.queue.folder(other) / "task.yaml").read_text(
        "utf-8"
    )
    with pytest.raises(lp.LoopError, match="cannot be edited here"):
        lp.set_entry_files(project, loop_id, "sweep", {"design_variables.json": "{}"})


def test_a_study_not_run_yet_is_edited_from_its_template(project):
    loop_id = project.add_loop(_chain_spec())
    files, source = lp.entry_files(project, loop_id, "measure")
    assert source.startswith("the template") and "task.yaml" in files


def test_the_runner_holds_a_loop_study_while_it_is_edited_for_next_rounds(
    project, monkeypatch
):
    import threading
    import time as _time

    from qdesignoptimizer.orchestrator.engine import runner as rn
    from qdesignoptimizer.orchestrator.engine.lease import release_lease, take_lease

    monkeypatch.setattr(rn, "WAIT_S", 0.2)
    loop_id = project.add_loop(_spec(max_rounds=1))
    (queued,) = project.queue.ids()
    folder = lp.entry_folder(project, loop_id, "sweep")
    folder.mkdir(parents=True)
    take_lease(folder, "you (GUI)", holder="tab-1")
    runner = Runner(project)
    thread = threading.Thread(target=runner.run, daemon=True)
    thread.start()
    _time.sleep(1.5)
    assert project.queue.ids() == [queued]  # held, not run
    assert "being edited for the next rounds" in runner.state.message
    # Saved: the queued study is made again with the edit, then runs.
    files, _ = lp.entry_files(project, loop_id, "sweep")
    import yaml

    data = yaml.safe_load(files["task.yaml"])
    data["step"] = 0.75
    lp.set_entry_files(project, loop_id, "sweep", {"task.yaml": yaml.safe_dump(data)})
    assert lp.remake_queued(project, loop_id, "sweep") == queued
    assert project.queue.ids() == [queued]
    text = (project.queue.folder(queued) / "task.yaml").read_text("utf-8")
    assert "step: 0.75" in text
    release_lease(folder, "tab-1")
    thread.join(30)
    assert not thread.is_alive()
    assert lp.load(project, loop_id)["status"] == lp.MAX_ROUNDS


def test_a_remade_study_keeps_its_place_in_the_queue(project):
    before = project.add("B.measure")
    loop_id = project.add_loop(_spec())
    after = project.add("B.measure")
    assert project.queue.ids() == [before, "L01-sweep-r1a1", after]
    lp.set_entry_files(project, loop_id, "sweep", {"task.yaml": "value: 2.0\n"})
    lp.remake_queued(project, loop_id, "sweep")
    assert project.queue.ids() == [before, "L01-sweep-r1a1", after]
    # ... and once the loop runs, when its next study goes to the top.
    state = lp.load(project, loop_id)
    lp.save(project, {**state, "at_top": True})
    lp.remake_queued(project, loop_id, "sweep")
    assert project.queue.ids() == [before, "L01-sweep-r1a1", after]


def test_the_report_shows_what_a_loop_set_and_where_from(project):
    from qdesignoptimizer.orchestrator.engine import report as rp
    from qdesignoptimizer.orchestrator.engine.workspace import Workspace

    project.add_loop(_spec())
    other = project.add("B.measure")
    Runner(project).run()
    workspace = Workspace([project])
    (picked,) = (r for r in rp.completed_runs(workspace) if r["study"] == other)
    runs = rp.collect(workspace, [picked["key"]])
    added = sorted(r["id"] for r in runs if r.get("writer_only"))
    # The studies the loop's step came from and was confirmed by.
    assert "L01-sweep-r1a1" in added and "L01-sweep-r2a1" in added
    full = rp.full(runs, None, flow=False)
    (row,) = (line for line in full.splitlines() if line.startswith("| B_value"))
    assert "| RO1_RF1_g | 11.795 MHz ± 5% | 11.795 MHz (-0.00 %) |" in row
    assert "step after round 1, from [L01-sweep-r1a1](#study-l01-sweep-r1a1)" in row
    assert "confirmed by [L01-sweep-r2a1](#study-l01-sweep-r2a1) (on target)" in row
    assert "[loop L01](#l01-tune-g)" in row
    (final,) = (line for line in full.splitlines() if line.startswith("| A_value"))
    assert "once on target, from [L01-sweep-r2a1]" in final


def test_a_sequence_or_loop_can_wait_for_studies_queued_before(project):
    from qdesignoptimizer.orchestrator.engine.sequence import parse_sequence as _parse

    first = project.add("B.measure")
    ids = project.add_sequence(
        _parse({"version": 1, "studies": [{"task": "A.measure"}]}, "one"),
        needs=[first],
    )
    assert project.job(ids[0]).needs == [first]
    loop_id = project.add_loop(_spec(), needs=[first])
    (queued,) = (i for i in project.queue.ids() if i.startswith(loop_id))
    assert first in project.job(queued).needs
