"""The project's code changing while studies run: the
runner reloads it before the next study; a study sequence half run on
the old code waits until someone continues or restarts it; the GUI
reloads too and says its pictures are out of date."""

from __future__ import annotations

import io
import json

import pytest

from qdesignoptimizer.orchestrator.app import layout
from qdesignoptimizer.orchestrator.app.queue_state import Bridge
from qdesignoptimizer.orchestrator.engine import cli
from qdesignoptimizer.orchestrator.engine import code_change as cc
from qdesignoptimizer.orchestrator.engine import state as st
from qdesignoptimizer.orchestrator.engine.backend import SequenceEntry, SequenceSpec
from qdesignoptimizer.orchestrator.engine.runner import Runner

from .helpers import make_project

ADAPTER = (
    "from qdesignoptimizer.orchestrator.backends.fake import FakeBackend\n"
    "from pathlib import Path\n"
    "def make_backend():\n"
    "    return FakeBackend(Path(__file__).parent)\n"
)


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr(cc, "FILES_KEPT_S", 0.0)
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    made = make_project(tmp_path / "p")
    (made.root / "code.py").write_text("VERSION = 1\n", "utf-8")
    (made.root / "orchestrator.py").write_text(ADAPTER, "utf-8")
    return made


def _change_code(project, text="VERSION = 2\n"):
    (project.root / "code.py").write_text(text, "utf-8")


def _half_run_sequence(project, n=3):
    """A sequence of n studies whose first has run on code version 1."""
    task = project.backend.catalog().tasks[0].key
    spec = SequenceSpec(
        "tune", "Tune", tuple(SequenceEntry(task, save=True) for _ in range(n))
    )
    ids = project.add_sequence(spec)
    for job_id in ids[1:]:
        project.park(job_id)
    Runner(project).run()
    for job_id in ids[1:]:
        project.unpark(job_id)
    return ids


def test_the_same_code_counted_as_another_version_holds_nothing(project):
    ids = _half_run_sequence(project)
    (folder,) = project.queue.completed()
    # As an earlier release counted it, or with a file moved.
    for path, key in (
        (folder / "result.json", "code"),
        (folder / "code/files.json", "version"),
    ):
        data = json.loads(path.read_text("utf-8"))
        data[key] = "0123456789ab"
        path.write_text(json.dumps(data), "utf-8")
    project.__dict__.pop("_code_of_studies", None)
    assert cc.hold_reason(project, project.job(ids[1])) == ""
    _change_code(project)
    assert cc.hold_reason(project, project.job(ids[1]))


def test_a_file_made_after_the_list_was_read_holds_the_sequence(project, monkeypatch):
    monkeypatch.syspath_prepend(str(project.root))
    _change_code(project, "import kc_cc_late\n")
    ids = _half_run_sequence(project)
    monkeypatch.setattr(cc, "FILES_KEPT_S", 3600.0)
    late = project.root / "kc_cc_late.py"
    real = Runner._advance_loops

    def made_meanwhile(self):  # after the runner read the list
        if not late.exists():
            late.write_text("X = 1\n", "utf-8")
        return real(self)

    monkeypatch.setattr(Runner, "_advance_loops", made_meanwhile)
    Runner(project).run()
    assert project.queue.ids() == ids[1:]
    assert len(project.queue.completed()) == 1


def test_a_run_records_the_code_it_ran_with(project):
    job_id = project.add(project.backend.catalog().tasks[0].key)
    Runner(project).run()
    (folder,) = project.queue.completed()
    assert st.result_of(folder)["code"] == cc.code_version(project) != ""
    assert job_id in folder.name


def test_the_runner_reloads_changed_code_before_the_next_study(project):
    task = project.backend.catalog().tasks[0].key
    first, second = project.add(task), project.add(task)
    run = project.backend.run

    def run_and_edit(folder, job):
        result = run(folder, job)
        if job.id == first:
            _change_code(project)  # saved while the first one solves
        return result

    project.backend.run = run_and_edit
    Runner(project).run()
    calls = [c for c in project.backend.calls if c[0] in ("run", "reload")]
    assert calls == [("run", first), ("reload", ""), ("run", second)]
    versions = {
        p.name.split("_")[0]: st.result_of(p)["code"] for p in project.queue.completed()
    }
    assert len(set(versions.values())) == 2  # each ran with its own


def test_a_half_run_sequence_waits_and_the_rest_moves_up(project):
    ids = _half_run_sequence(project)
    alone = project.add(project.backend.catalog().tasks[0].key)
    _change_code(project)
    final = Runner(project).run()
    assert final.status == st.FINISHED
    assert "waiting for a decision (the code changed): s001" in final.message
    assert project.queue.ids() == ids[1:]  # alone ran, the sequence waits
    assert any(alone in p.name for p in project.queue.completed())
    rows = {r["id"]: r for r in Bridge(project=project).snapshot()["rows"]}
    assert "the code changed since s001 began" in rows[ids[1]]["code_hold"]
    assert "code changed: continue or restart?" in str(
        layout.queue_table({"rows": list(rows.values())}, {})
    )


def test_continue_runs_the_rest_on_the_new_code(project, capsys):
    ids = _half_run_sequence(project)
    _change_code(project)
    assert cli.main([str(project.root / "orchestrator.py"), "decide"]) == 0
    assert "s001: the code changed since it began; 2 to run" in capsys.readouterr().out
    assert (
        cli.main([str(project.root / "orchestrator.py"), "decide", "s001", "continue"])
        == 0
    )
    assert Runner(project).run().status == st.FINISHED
    assert project.queue.ids() == []
    assert all(any(i in p.name for p in project.queue.completed()) for i in ids)
    # Nothing of s001 is left to hold when the code changes again.
    _change_code(project, "VERSION = 3\n")
    assert cc.waiting(project) == {}


def test_restart_queues_the_sequence_again_and_holds_the_rest(project):
    ids = _half_run_sequence(project)
    outside = project.add(project.backend.catalog().tasks[0].key, needs=[ids[2]])
    _change_code(project)
    message = Bridge(project=project).decide_code(ids[1], "restart")
    # A study outside it that needed s001's third now needs s002's.
    assert (
        project.job(outside).needs
        == [i for i in project.queue.ids() if i.startswith("s002-")][2:3]
    )
    project.queue.remove(outside)
    assert "s001 restarts as s002 (3 studies" in message
    queued = project.queue.ids()
    assert len(queued) == 3 and all(i.startswith("s002-") for i in queued)
    assert sorted(project.hold.ids()) == sorted(ids[1:])
    jobs = [project.job(i) for i in queued]
    assert [j.raw.get("restarted_from") for j in jobs] == ["s001"] * 3
    assert [j.sequence["entry"] for j in jobs] == [1, 2, 3]
    # Its needs point at the new studies, not at s001's.
    assert jobs[1].needs == [queued[0]]
    assert jobs[2].needs == [queued[0], queued[1]]
    assert Runner(project).run().status == st.FINISHED
    assert project.queue.ids() == []


def test_a_restarted_sequence_reads_its_own_results(project):
    task = project.backend.catalog().tasks[0].key
    spec = SequenceSpec(
        "tune",
        "Tune",
        (SequenceEntry(task, save=True, name="first"), SequenceEntry(task)),
    )
    ids = project.add_sequence(spec)
    # What it waits for by default it reads by name too.
    assert project.job(ids[1]).needs_named == {"first": ids[0]}
    # ... as does a study outside it, pointed at the new ones.
    outside = project.add(task, needs=[ids[0]], needs_named={"seed": ids[0]})
    made, _ = cc.restart(project, "s001")
    assert project.job(made[1]).needs_named == {"first": made[0]}
    assert project.job(outside).needs == [made[0]]
    assert project.job(outside).needs_named == {"seed": made[0]}


def test_a_sequence_without_code_files_never_waits(project):
    (project.root / "code.py").unlink()
    ids = _half_run_sequence(project, 2)
    assert Runner(project).run().status == st.FINISHED
    assert project.queue.ids() == []
    assert len(ids) == 2


def test_the_gui_reloads_changed_code_and_says_so(project):
    bridge = Bridge(project=project)
    assert bridge.snapshot()["code"]["rev"] == 0
    _change_code(project)
    snap = bridge.snapshot()
    assert snap["code"]["rev"] == 1
    assert snap["code"]["note"].startswith("code.py changed: reloaded at")
    assert ("reload", "") in project.backend.calls
    assert bridge.snapshot()["code"]["rev"] == 1  # once per change


# -- regressions ------------------------------------------------------------


def test_a_running_study_is_waited_for_and_not_failed(project, capsys):
    job_id = project.add(project.backend.catalog().tasks[0].key)
    folder = project.queue.start(project.queue.claim(job_id), job_id)
    st.write_json(folder / st.RESULT_FILE, {"id": job_id, "status": st.RUNNING})
    assert project.need_state(job_id) == "running"
    adapter = str(project.root / "orchestrator.py")
    assert (
        cli.main([adapter, "wait", job_id, "--timeout", "0.05", "--every", "0.01"]) == 3
    )
    assert f"still running: {job_id}" in capsys.readouterr().out


def test_code_that_does_not_load_makes_the_runner_wait(project):
    import threading
    import time

    task = project.backend.catalog().tasks[0].key
    first, second = project.add(task), project.add(task)
    run = project.backend.run

    def run_and_break(folder, job):
        result = run(folder, job)
        _change_code(project, "VERSION = (\n")  # a typo, saved mid-run
        return result

    def reload():
        raise SyntaxError("'(' was never closed")

    project.backend.run = run_and_break
    project.backend.reload = reload
    done = []
    thread = threading.Thread(target=lambda: done.append(Runner(project).run()))
    thread.start()
    deadline = time.monotonic() + 10
    while "does not load" not in st.RunnerState.load(project.out).message:
        assert time.monotonic() < deadline
        time.sleep(0.02)
    assert project.queue.ids() == [second]  # waits, did not end
    st.request_stop(project.out)
    thread.join(10)
    assert done[0].status == st.STOPPED
    assert first


def test_a_code_file_that_cannot_be_read_now_is_no_crash(project, monkeypatch):
    def refuse(self):
        raise PermissionError("held by a scanner")

    monkeypatch.setattr(type(project.root), "read_bytes", refuse)
    assert set(cc.code_hashes(project).values()) == {"unreadable"}


def test_restart_refuses_when_a_study_cannot_be_read(project):
    ids = _half_run_sequence(project)
    (project.queue.folder(ids[2]) / "job.yaml").write_text("id: [\n", "utf-8")
    _change_code(project)
    with pytest.raises(Exception, match="cannot be restarted"):
        cc.decide(project, "s001", "restart")
    assert project.queue.ids() == ids[1:]  # nothing moved


def test_the_gui_does_not_retry_code_that_does_not_load(project):
    bridge = Bridge(project=project)
    bridge.snapshot()
    tries = []

    def reload():
        tries.append(1)
        raise SyntaxError("bad")

    project.backend.reload = reload
    _change_code(project)
    note = bridge.snapshot()["code"]["note"]
    assert note.startswith("code.py changed but does not load (SyntaxError")
    bridge.snapshot()
    assert len(tries) == 1


# -- regressions ------------------------------------------------------------


def test_two_sequences_queued_at_once_get_their_own_ids(project):
    import threading

    task = project.backend.catalog().tasks[0].key
    spec = SequenceSpec("tune", "Tune", (SequenceEntry(task), SequenceEntry(task)))
    made, errors = [], []

    def queue():
        try:
            made.append(project.add_sequence(spec))
        except Exception as exc:  # noqa: BLE001 -- reported below
            errors.append(exc)

    threads = [threading.Thread(target=queue) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    assert errors == []
    prefixes = {ids[0].split("-")[0] for ids in made}
    assert len(prefixes) == 4  # s001..s004, none shared


def test_an_edit_begun_after_the_study_was_picked_is_waited_for(project):
    import threading
    import time

    from qdesignoptimizer.orchestrator.engine.lease import release_lease, take_lease

    task = project.backend.catalog().tasks[0].key
    first, second = project.add(task), project.add(task)
    run = project.backend.run

    def run_and_edit(folder, job):
        result = run(folder, job)
        if job.id == first:
            _change_code(project)  # so the runner reloads before the next
        return result

    def reload():  # slow reload: meanwhile the user presses Edit
        take_lease(project.queue.folder(second), "you (GUI)", seconds=60)

    project.backend.run = run_and_edit
    project.backend.reload = reload
    done = []
    thread = threading.Thread(target=lambda: done.append(Runner(project).run()))
    thread.start()
    deadline = time.monotonic() + 10
    while "waiting for edits" not in st.RunnerState.load(project.out).message:
        assert time.monotonic() < deadline
        time.sleep(0.02)
    assert project.queue.ids() == [second]  # put back, not run
    release_lease(project.queue.folder(second), "you (GUI)")
    thread.join(10)
    assert done[0].status == st.FINISHED
    assert project.queue.ids() == []


def test_one_project_with_broken_code_does_not_hold_the_others(tmp_path, monkeypatch):
    import threading
    import time

    from qdesignoptimizer.orchestrator.engine.workspace import Workspace

    monkeypatch.setattr(cc, "FILES_KEPT_S", 0.0)
    a, b = make_project(tmp_path / "a"), make_project(tmp_path / "b")
    (a.root / "code.py").write_text("V = 1\n", "utf-8")
    task = a.backend.catalog().tasks[0].key
    a1, a2 = a.add(task), a.add(task)
    b1 = b.add(task)
    run = a.backend.run

    def run_and_break(folder, job):
        result = run(folder, job)
        (a.root / "code.py").write_text("V = (\n", "utf-8")
        return result

    def reload():
        raise SyntaxError("'(' was never closed")

    a.backend.run = run_and_break
    a.backend.reload = reload
    workspace = Workspace([a, b])
    workspace.move(f"a/{a2}", to=2)  # a1, a2, then b1
    done = []
    thread = threading.Thread(target=lambda: done.append(Runner(workspace).run()))
    thread.start()
    deadline = time.monotonic() + 10
    while b.queue.ids():
        assert time.monotonic() < deadline, "b's study never ran"
        time.sleep(0.02)
    assert a.queue.ids() == [a2] and b1
    st.request_stop(workspace.state_dir)
    thread.join(10)
    assert done[0].status == st.STOPPED
    assert a1


def test_a_study_just_moved_to_completed_is_running(project):
    job_id = project.add(project.backend.catalog().tasks[0].key)
    project.queue.start(project.queue.claim(job_id), job_id)  # no result yet
    assert project.pending_state(job_id) == "running"
