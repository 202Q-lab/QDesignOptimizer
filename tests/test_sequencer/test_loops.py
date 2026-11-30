"""Loops (``engine/loop.py``) on the fake backend: a toy anticrossing
whose g follows the coupling variable ``B_value``."""

from __future__ import annotations

import json

import pytest

from qdesignoptimizer.sequencer.engine import loop as lp
from qdesignoptimizer.sequencer.engine import state as st
from qdesignoptimizer.sequencer.engine.job import load_job
from qdesignoptimizer.sequencer.engine.queue import QueueError
from qdesignoptimizer.sequencer.engine.resolve import results_for
from qdesignoptimizer.sequencer.engine.runner import Runner
from qdesignoptimizer.sequencer.engine.sequence import SequenceError, parse_sequence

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
    "function": "qdesignoptimizer.sequencer.analyses:anticrossing",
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


def test_a_second_loop_waits_for_the_first(project):
    first = project.add_loop(_spec())
    second = project.add_loop(_spec())
    assert lp.load(project, second)["status"] == lp.WAITING
    assert project.queue.ids() == ["L01-sweep-r1a1"]
    Runner(project).run()
    assert lp.load(project, first)["status"] == lp.CONVERGED
    assert lp.load(project, second)["status"] == lp.CONVERGED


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
    from qdesignoptimizer.sequencer.engine.code_change import decide, sequence_of

    loop_id = project.add_loop(_spec())
    (held,) = project.queue.ids()
    assert sequence_of(project.job(held)) == loop_id
    decide(project, loop_id, "restart")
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
    from qdesignoptimizer.sequencer.engine.cli import main

    project.add_loop(_spec(max_rounds=1))
    Runner(project).run()
    adapter = project.backend.root / "sequencer.py"
    adapter.write_text(
        "from pathlib import Path\n"
        "from qdesignoptimizer.sequencer.backends.fake import FakeBackend\n"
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


# -- fixes from the review ------------------------------------------------------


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
