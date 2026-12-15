"""What must hold when something is off: a fit without an error, a key
that is a path, state files written by hand, a worker whose project
ends the process, a request from another site."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import threading
import time

import pytest

from qdesignoptimizer.orchestrator.app.queue_state import Bridge, GuiError
from qdesignoptimizer.orchestrator.engine import analysis, lease, loop
from qdesignoptimizer.orchestrator.engine import state as st
from qdesignoptimizer.orchestrator.engine import units, worker
from qdesignoptimizer.orchestrator.engine.expressions import (
    Expression,
    ExpressionError,
)
from qdesignoptimizer.orchestrator.engine.queue import QueueError, check_id
from qdesignoptimizer.orchestrator.engine.workspace import open_workspace

from .helpers import make_project

# -- a fit that gives no error is not on target ------------------------------


def _state(output="g"):
    return {"spec": {"until": {"output": output}}}


def test_an_error_that_is_not_a_number_is_not_within_tolerance():
    values = {"g": {"value": 100.0, "unit": "Hz", "error": math.nan}}
    judged = analysis.judge(values, {"g": 100.0}, {"g": ("rel", 0.05)}, {"g": "Hz"})
    assert judged["g"]["ok"] and judged["g"]["error"] is None
    assert judged["g"]["error_unknown"] is True
    assert "± unknown" in analysis.judged_line(judged, values)
    verdict, said = loop._verdict(_state(), {"judged": judged, "values": values})
    assert verdict == loop.UNRESOLVED
    assert "± unknown" in loop._line(said)


def test_an_error_read_back_as_none_is_still_unknown():
    """``result.json`` has no NaN: the mark says the error was not known."""
    record = {
        "judged": {
            "g": {
                "deviation": 0.0,
                "error": None,
                "error_unknown": True,
                "kind": "rel",
                "tolerance": 0.05,
                "ok": True,
            }
        },
        "values": {"g": {"value": 100.0, "unit": "Hz", "error": None}},
    }
    assert loop._verdict(_state(), record)[0] == loop.UNRESOLVED


def test_an_output_without_a_declared_error_converges_as_before():
    values = {"g": {"value": 100.0, "unit": "Hz", "error": None}}
    judged = analysis.judge(values, {"g": 100.0}, {"g": ("rel", 0.05)}, {"g": "Hz"})
    assert "error_unknown" not in judged["g"]
    record = {"judged": judged, "values": values}
    assert loop._verdict(_state(), record)[0] == loop.CONVERGED


# -- expressions and quantities ----------------------------------------------


@pytest.mark.parametrize("text", ["abs()", "min()", "max()", "sqrt(4, 5)", "min(3)"])
def test_a_function_with_the_wrong_number_of_arguments_is_refused(text):
    with pytest.raises(ExpressionError, match="argument"):
        Expression(text)
    with pytest.raises(ExpressionError, match="argument"):
        Expression(text, units=True)


def test_the_micro_sign_is_a_unit_in_an_expression_too():
    value = Expression("55*\u00b5m + 1*um", units=True).to_unit("um", {}, {}, {}, {})
    assert value == pytest.approx(56.0)
    assert units.parse_quantity("55 \u00b5m")[0] == 55.0


@pytest.mark.parametrize("value", ["1e400um", math.inf, math.nan])
def test_a_quantity_is_a_finite_number(value):
    with pytest.raises(units.UnitError, match="finite"):
        units.parse_quantity(value)


def test_a_malformed_set_is_a_problem_not_a_crash():
    assert loop._normal_set({"A_value": 5, "B_value": None}) == {}
    assert loop._normal_set(["A_value"]) == {}
    assert loop._normal_set({"A_value": "=1*um"}) == {"A_value": {"value": "=1*um"}}


# -- names and state files ---------------------------------------------------


@pytest.mark.parametrize(
    "name", ["D:evil", "job.yaml:ads", "CON", "nul.txt", "a.", "a ", "..", "a/b", ""]
)
def test_an_id_is_one_folders_name_on_windows_too(name):
    with pytest.raises(QueueError):
        check_id(name)


@pytest.mark.parametrize("name", ["R1.linewidth", "s01_Q1.freq_2", "A.calibrate~2"])
def test_a_usual_id_is_taken(name):
    check_id(name)


@pytest.mark.parametrize(
    "key", ["p/../../secret", "p/C:/elsewhere/x", "p//srv/share/x"]
)
def test_a_key_does_not_lead_out_of_its_project(tmp_path, key):
    project = make_project(tmp_path / "p")
    bridge = Bridge(project=project)
    workspace = bridge.workspace
    name = next(iter(workspace.projects))
    with pytest.raises(QueueError):
        workspace.locate(key.replace("p/", f"{name}/", 1))


@pytest.mark.parametrize("text", ["{not json", "3", '{"a": 1}'])
def test_a_damaged_order_file_does_not_stop_the_queue(tmp_path, text):
    project = make_project(tmp_path)
    first = project.add("A.calibrate")
    second = project.add("A.calibrate")
    (project.queue.queue_dir / "order.json").write_text(text, "utf-8")
    assert sorted(project.queue.ids()) == sorted([first, second])
    project.add("A.calibrate")  # writes the order anew
    assert isinstance(
        json.loads((project.queue.queue_dir / "order.json").read_text("utf-8")), list
    )


def test_a_lease_written_by_hand_without_a_time_is_no_lease(tmp_path):
    (tmp_path / lease.LEASE_FILE).write_text('{"by": "me", "until": "soon"}', "utf-8")
    assert lease.read_lease(tmp_path) is None


def test_a_lease_outlasts_a_tab_in_the_background():
    """A browser runs a hidden tab's timers about once a minute."""
    assert lease.LEASE_S > 60


def test_a_released_study_keeps_its_place(tmp_path):
    project = make_project(tmp_path)
    first = project.add("A.calibrate")
    second = project.add("A.calibrate")
    queue = project.queue
    claimed = queue.claim(first)
    with st.order_guard():
        listed = queue.ids()  # without the claimed one
        done = threading.Event()

        def release():
            queue.release(claimed, first)
            done.set()

        thread = threading.Thread(target=release)
        thread.start()
        # The release waits for the order being written.
        assert not done.wait(0.3)
        queue.write_order(listed)
    thread.join(10)
    assert queue.ids() == [first, second]


# -- the GUI -----------------------------------------------------------------


def test_the_log_shows_its_last_lines_whatever_its_size(tmp_path):
    bridge = Bridge(project=make_project(tmp_path))
    path = bridge.workspace.state_dir / st.LOG_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(f"line {n} {'x' * 200}\n" for n in range(5000)), encoding="utf-8"
    )
    shown = bridge.log_tail(3).splitlines()
    assert [row.split()[1] for row in shown] == ["4997", "4998", "4999"]
    path.write_text("one\ntwo\n", encoding="utf-8")
    assert bridge.log_tail(80) == "one\ntwo\n"


def test_a_study_left_claimed_does_not_make_the_queue_empty(tmp_path, monkeypatch):
    """A runner that died after claiming the only study: Start is not
    refused for an empty queue, and the runner takes the study back."""
    folder = tmp_path / "p"
    folder.mkdir()
    (folder / "orchestrator.py").write_text(
        "from pathlib import Path\n"
        "from qdesignoptimizer.orchestrator.backends.fake import FakeBackend\n"
        "def make_backend():\n"
        "    return FakeBackend(Path(__file__).parent)\n",
        "utf-8",
    )
    bridge = Bridge(str(folder / "orchestrator.py"))
    try:
        project = next(iter(bridge.workspace.projects.values()))
        job_id = project.add("A.calibrate")
        project.queue.claim(job_id)
        assert bridge.workspace.ids() == []
        started = []

        class _Runner:
            def poll(self):
                return None

        def popen(args, **kwargs):
            started.append(args)
            return _Runner()

        monkeypatch.setattr(subprocess, "Popen", popen)
        monkeypatch.setattr(
            "qdesignoptimizer.orchestrator.app.queue_state._LAUNCH_WAIT_S", 0.0
        )
        assert bridge.start() == "runner started"
        assert started
    finally:
        bridge.close()


def test_a_runner_that_ends_at_once_is_not_reported_started(tmp_path, monkeypatch):
    folder = tmp_path / "p"
    folder.mkdir()
    (folder / "orchestrator.py").write_text(
        "from pathlib import Path\n"
        "from qdesignoptimizer.orchestrator.backends.fake import FakeBackend\n"
        "def make_backend():\n"
        "    return FakeBackend(Path(__file__).parent)\n",
        "utf-8",
    )
    bridge = Bridge(str(folder / "orchestrator.py"))
    try:
        next(iter(bridge.workspace.projects.values())).add("A.calibrate")

        class _Runner:
            def poll(self):
                return 3

        def popen(args, stdout=None, **kwargs):
            stdout.write("ModuleNotFoundError: No module named 'dash'\n")
            stdout.flush()
            return _Runner()

        monkeypatch.setattr(subprocess, "Popen", popen)
        with pytest.raises(GuiError, match="exit code 3.*No module named 'dash'"):
            bridge.start()
    finally:
        bridge.close()


def test_the_gui_answers_this_computer_only(tmp_path):
    from qdesignoptimizer.orchestrator.app.server import build_app

    app = build_app(project=make_project(tmp_path))
    client = app.server.test_client()
    assert client.get("/_dash-layout").status_code == 200
    for host in ("127.0.0.1:8051", "localhost:8051", "[::1]:8051"):
        assert client.get("/_dash-layout", headers={"Host": host}).status_code == 200
    # A page elsewhere whose name points here (DNS rebinding).
    assert (
        client.get("/_dash-layout", headers={"Host": "evil.example:8051"}).status_code
        == 403
    )
    assert (
        client.get(
            "/_dash-layout",
            headers={"Host": "127.0.0.1:8051", "Origin": "http://evil.example"},
        ).status_code
        == 403
    )
    assert (
        client.get(
            "/_dash-layout",
            headers={"Host": "127.0.0.1:8051", "Origin": "http://localhost:8051"},
        ).status_code
        == 200
    )


# -- the worker --------------------------------------------------------------

_EXITS = (
    "from pathlib import Path\n"
    "from qdesignoptimizer.orchestrator.backends.fake import FakeBackend\n"
    "class Exits(FakeBackend):\n"
    "    def catalog(self):\n"
    "        import sys\n"
    "        sys.exit(0)\n"
    "def make_backend():\n"
    "    return Exits(Path(__file__).parent)\n"
)


def test_a_project_that_calls_exit_fails_the_call_not_the_caller(tmp_path):
    (tmp_path / "orchestrator.py").write_text(_EXITS, "utf-8")
    backend = worker.RemoteBackend(str(tmp_path / "orchestrator.py"))
    try:
        with pytest.raises(RuntimeError, match="SystemExit"):
            backend.catalog()
    finally:
        backend.close()


def test_a_worker_that_ends_while_loading_is_a_worker_error(tmp_path):
    (tmp_path / "orchestrator.py").write_text("import sys\nsys.exit(3)\n", "utf-8")
    with pytest.raises(worker.WorkerError):
        worker.RemoteBackend(str(tmp_path / "orchestrator.py"))


def test_a_worker_sees_the_process_that_started_it_end():
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.5)"])
    began = time.monotonic()
    worker._wait_for(child.pid)
    assert child.wait(5) == 0 and time.monotonic() - began < 10


def test_a_worker_sees_at_once_that_a_process_gone_already_is_gone():
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait(30)
    result: list = []
    watcher = threading.Thread(
        target=lambda: result.append(worker._wait_for(child.pid))
    )
    watcher.start()
    watcher.join(10)
    assert not watcher.is_alive() and result == [None]


def test_a_parent_that_cannot_be_watched_does_not_end_the_worker(monkeypatch):
    """Not being allowed to watch the parent is not the parent being
    gone: the worker goes on (and ends between calls instead)."""

    def denied(pid):
        raise PermissionError(5, "Access is denied")

    ended: list = []
    monkeypatch.setattr(worker, "_wait_for", denied)
    monkeypatch.setattr(worker.os, "_exit", ended.append)
    monkeypatch.setenv(worker._PARENT_ENV, str(os.getpid()))
    worker._end_with_parent()
    for thread in threading.enumerate():
        if thread.name == "worker-parent-watch":
            thread.join(10)
    assert ended == []


def test_a_worker_ends_when_its_parent_is_gone(tmp_path):
    """A worker busy in a call (a solve) does not go on without the
    runner that started it."""
    (tmp_path / "orchestrator.py").write_text(
        "import time\n"
        "from pathlib import Path\n"
        "from qdesignoptimizer.orchestrator.backends.fake import FakeBackend\n"
        "class Slow(FakeBackend):\n"
        "    def catalog(self):\n"
        "        Path(__file__).with_name('began').write_text('')\n"
        "        time.sleep(60)\n"
        "def make_backend():\n"
        "    return Slow(Path(__file__).parent)\n",
        "utf-8",
    )
    script = (
        "import sys, threading\n"
        "from qdesignoptimizer.orchestrator.engine.worker import RemoteBackend\n"
        "backend = RemoteBackend(sys.argv[1])\n"
        "print(backend._proc.pid, flush=True)\n"
        "backend.catalog()\n"
    )
    parent = subprocess.Popen(
        [sys.executable, "-c", script, str(tmp_path / "orchestrator.py")],
        stdout=subprocess.PIPE,
        text=True,
        env={**os.environ},
    )
    try:
        pid = int(parent.stdout.readline())
        until = time.monotonic() + 60
        while not (tmp_path / "began").exists() and time.monotonic() < until:
            time.sleep(0.1)
        assert (tmp_path / "began").exists()
    finally:
        parent.kill()
        parent.wait(10)
    # The worker (not a child of this test) is gone soon after.
    until = time.monotonic() + 20
    while _alive(pid) and time.monotonic() < until:
        time.sleep(0.2)
    assert not _alive(pid)


def _alive(pid: int) -> bool:
    if os.name == "nt":
        out = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return True


# -- a study class of the user's, written before the output arguments ---------


def test_a_simulate_override_without_the_output_arguments_still_runs():
    from qdesignoptimizer.design_analysis import _accepted

    class Old:
        def simulate_capacitance_matrix(self, design):
            return design

    class New:
        def simulate_capacitance_matrix(self, design, picture=None):
            return picture

    class Open:
        def simulate_scattering_parameters(self, design, **kwargs):
            return kwargs

    assert _accepted(Old().simulate_capacitance_matrix, {"picture": "m.png"}) == {}
    assert _accepted(New().simulate_capacitance_matrix, {"picture": "m.png"}) == {
        "picture": "m.png"
    }
    assert _accepted(New().simulate_capacitance_matrix, {"picture": None}) == {}
    given = {"passes_plot": "p.svg", "picture": "m.png", "passes_title": "t"}
    assert _accepted(Open().simulate_scattering_parameters, given) == given


def test_the_report_table_gets_plain_data_for_a_worker(tmp_path):
    """A project's backend runs in a worker process: what the report
    table is asked with is pickled, without the project and its locks."""
    import pickle
    from types import SimpleNamespace

    from qdesignoptimizer.orchestrator.engine import report as rp

    asked = []

    def report_table(runs, fabrication):
        asked.append(pickle.loads(pickle.dumps((runs, fabrication))))
        return {"rows": [{"mode": "q"}], "columns": ["mode"]}

    run = {
        "project": "p",
        "campaign": "",
        "folder": tmp_path,
        "_backend": SimpleNamespace(report_table=report_table),
        "_project": SimpleNamespace(lock=threading.RLock()),
        "_loop_state": {"status": "done"},
    }
    rp.table([run], {"p": {}})
    ((runs, _),) = asked
    assert runs == [{"project": "p", "campaign": "", "folder": str(tmp_path)}]


def test_a_runner_that_ends_at_once_says_its_own_reason_only(tmp_path, monkeypatch):
    """launch.log keeps every launch: an earlier launch's error is not
    given as the reason a later one ended."""
    folder = tmp_path / "p"
    folder.mkdir()
    (folder / "orchestrator.py").write_text(
        "from pathlib import Path\n"
        "from qdesignoptimizer.orchestrator.backends.fake import FakeBackend\n"
        "def make_backend():\n"
        "    return FakeBackend(Path(__file__).parent)\n",
        "utf-8",
    )
    bridge = Bridge(str(folder / "orchestrator.py"))
    try:
        project = next(iter(bridge.workspace.projects.values()))
        project.add("A.calibrate")
        out = bridge.workspace.state_dir
        out.mkdir(parents=True, exist_ok=True)
        (out / "launch.log").write_text(
            "--- earlier\nModuleNotFoundError: No module named 'dash'\n", "utf-8"
        )

        class _Runner:
            def poll(self):
                return 1

        monkeypatch.setattr(subprocess, "Popen", lambda args, **kwargs: _Runner())
        with pytest.raises(GuiError) as raised:
            bridge.start()
        assert "exit code 1" in str(raised.value)
        assert "dash" not in str(raised.value)
    finally:
        bridge.close()


@pytest.mark.skipif(os.name != "nt", reason="Windows gives process ids again")
def test_a_process_with_the_parent_s_id_but_another_start_is_not_the_parent():
    mark = worker._parent_mark()
    pid, _, started = mark.partition(":")
    assert int(pid) == os.getpid() and started
    # This process, said to have started at another time: another
    # process with a reused id, so the parent it stands for is gone.
    result: list = []
    watcher = threading.Thread(
        target=lambda: result.append(worker._wait_for(os.getpid(), int(started) + 1))
    )
    watcher.start()
    watcher.join(10)
    assert not watcher.is_alive() and result == [None]


@pytest.mark.skipif(os.name != "nt", reason="Windows gives process ids again")
def test_a_worker_waits_for_its_parent_when_the_start_time_matches():
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.5)"])
    kernel32 = worker._kernel32()
    handle = kernel32.OpenProcess(worker._QUERY, False, child.pid)
    try:
        started = worker._started(kernel32, handle)
    finally:
        kernel32.CloseHandle(handle)
    worker._wait_for(child.pid, started)
    assert child.poll() is not None
