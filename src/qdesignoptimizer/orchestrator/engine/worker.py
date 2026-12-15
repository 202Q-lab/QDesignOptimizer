"""One project's backend in a process of its own.

Design folders are not packages: an adapter puts its design folder on
the import path and the project's modules import each other by bare
name (``import names as n``, ``simulations._runner``). Two
projects in one Python process would then share ``names``,
``parameter_targets`` and ``simulations`` -- the second project quietly
gets the first one's modules, with no error. So when several projects
are open, each backend lives in a worker process and is called through
``RemoteBackend``, which looks like the backend itself.

The worker is ``python -m qdesignoptimizer.orchestrator.engine.worker``; it connects
back over a local socket (``multiprocessing.connection``, an auth key in
its environment) and exits when that connection closes, so it never
outlives the GUI or the runner that started it. A closed connection is
only seen between calls, so the worker also watches the process that
started it and ends when that one is gone -- also in the middle of a
solve, which would otherwise go on beside the next runner's.
"""

from __future__ import annotations

import logging
import os
import secrets
import subprocess
import sys
import threading
import time
from multiprocessing.connection import Client, Connection, Listener
from pathlib import Path
from typing import Any

log = logging.getLogger("qdesignoptimizer.orchestrator.worker")

#: Marks the log handler a ``log`` message attached, to replace it.
_RUNNER_LOG = "_qdo_orchestrator_runner_log"

#: Methods polled every two seconds by the GUI: while the worker is busy
#: with something long (a deep check builds the design), the last answer
#: for the same arguments is returned instead of waiting.
_POLLED = {"catalog_with_problems", "check_folder"}
#: Plain attributes that read as None where a backend has none. Its other
#: plain ones are sent too, all once, when the worker starts; its methods
#: are called remotely.
_STATIC = (
    "name",
    "words",
    "out_dir",
    "sequence_dir",
    # Properties (QDOBackend's): not methods, so sent once like these.
    "path_limit",
    "solver_files",
    "path_limit_note",
    # The files of a study's own values and parameter targets.
    "values_file",
    "params_file",
)
_AUTH_ENV = "QDO_ORCHESTRATOR_WORKER_KEY"
_PARENT_ENV = "QDO_ORCHESTRATOR_WORKER_PARENT"
#: Seconds a worker may take to load its project before it is given up
#: (importing qiskit-metal and the chip's code takes a while).
_START_TIMEOUT_ENV = "QDO_WORKER_START_TIMEOUT"
_START_TIMEOUT = 900.0


class WorkerError(RuntimeError):
    """The worker died or could not be started."""


class RemoteBackend:
    """A backend running in a worker process.

    Args:
        ref: The project's adapter (``orchestrator.py`` or
            ``file.py:factory``), as ``open_project`` takes it.
    """

    def __init__(self, ref: str):
        self.ref = str(ref)
        self._lock = threading.RLock()
        self._conn: Connection | None = None
        self._proc: subprocess.Popen | None = None
        self._methods: set[str] = set()
        self._values: dict[str, Any] = {}
        self._last: dict[tuple, Any] = {}
        self._log_path: str | None = None
        self.catalog_problems: list[str] = []
        self._start()

    # -- process ---------------------------------------------------------

    def _start(self) -> None:
        key = secrets.token_bytes(16)
        listener = Listener(("127.0.0.1", 0), authkey=key)
        env = {**os.environ, _AUTH_ENV: key.hex(), _PARENT_ENV: _parent_mark()}
        port = listener.address[1]
        flags = 0
        if os.name == "nt":
            flags = subprocess.CREATE_NO_WINDOW
        # The chip's own environment, when the GUI runs in another (Dash in
        # one, qiskit-metal and the chip's packages in the other).
        python = os.environ.get("QDO_WORKER_PYTHON") or sys.executable
        command = [python, "-m", "qdesignoptimizer.orchestrator.engine.worker"]
        try:
            self._proc = subprocess.Popen(
                [*command, str(port), self.ref],
                env=env,
                stdin=subprocess.DEVNULL,
                creationflags=flags,
            )
        except OSError as exc:
            listener.close()
            raise WorkerError(
                f"the worker for {self.ref} did not start: {python}: {exc}"
            ) from exc
        # accept() has no timeout; a worker that dies before connecting
        # must not hang the GUI, so wait in a thread.
        box: dict[str, Any] = {}

        def accept():
            try:
                box["conn"] = listener.accept()
            except Exception as exc:  # noqa: BLE001 -- reported below
                box["error"] = exc

        thread = threading.Thread(target=accept, daemon=True)
        thread.start()
        until = time.monotonic() + 120
        while thread.is_alive() and time.monotonic() < until:
            ended = self._proc.poll() is not None
            thread.join(0.2)
            if ended:
                break
        code = self._proc.poll()
        listener.close()
        if "conn" not in box:
            self._kill()
            why = ""
            if code is not None:
                why = f": {python} ended at once, exit code {code}"
            elif "error" in box:
                why = f": {box['error']}"
            raise WorkerError(f"the worker for {self.ref} did not start{why}")
        conn: Connection = box["conn"]
        self._conn = conn
        # The worker loads the project before it answers: one that ends
        # or hangs meanwhile must not hang the GUI or the runner.
        try:
            limit = float(os.environ.get(_START_TIMEOUT_ENV) or _START_TIMEOUT)
        except ValueError:
            limit = _START_TIMEOUT
        until = time.monotonic() + limit
        try:
            while not conn.poll(0.5):
                code = self._proc.poll()
                if code is not None and not conn.poll(0):
                    raise EOFError(f"it ended, exit code {code}")
                if time.monotonic() > until:
                    self._proc.kill()
                    raise EOFError(
                        f"it did not load the project within {limit:g} s "
                        f"(set {_START_TIMEOUT_ENV} for longer)"
                    )
            status, value = conn.recv()
        except (EOFError, OSError) as exc:
            self._kill()
            raise WorkerError(
                f"the worker for {self.ref} did not start: {exc or type(exc).__name__}"
            ) from exc
        if status != "ok":
            self._kill()
            raise WorkerError(f"{self.ref}: {value}")
        self._methods = set(value["methods"])
        self._values = _unpack(value["values"])
        if self._log_path:
            self._send(("log", self._log_path))

    def _kill(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except OSError:
                pass
            self._conn = None
        if self._proc is not None:
            try:
                self._proc.wait(10)
            except subprocess.TimeoutExpired:
                self._proc.kill()
            self._proc = None

    def terminate(self) -> bool:
        """End the worker process now, from any thread, whatever it is
        doing: the call waiting on it raises ``WorkerError``. Only the
        worker: a solver it started (Ansys) is left alone. Whether there
        was one to end."""
        proc = self._proc
        if proc is None or proc.poll() is not None:
            return False
        # Until revive(): no call starts a new worker, so nothing of the
        # study goes on behind the stop.
        self._terminated = True
        try:
            proc.kill()
        except OSError:
            return False
        return True

    def revive(self) -> None:
        """Calls may start a worker again (after ``terminate``)."""
        self._terminated = False

    def close(self) -> None:
        """End the worker (it also ends by itself when this one ends)."""
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.send(("quit",))
                except OSError:
                    pass
            self._kill()

    def reload(self) -> None:
        """Start a fresh worker: every project module is imported anew."""
        with self._lock:
            self.close()
            self._last.clear()
            self._start()

    def log_to(self, path: Path) -> None:
        """Send the worker's log records to the runner's log too."""
        self._log_path = str(path)
        with self._lock:
            self._send(("log", self._log_path))

    # -- calls -----------------------------------------------------------

    def _send(self, message: tuple) -> Any:
        if self.__dict__.get("_terminated"):
            raise WorkerError(f"the worker for {self.ref} was ended on request")
        if self._conn is None:
            self._start()
        assert self._conn is not None  # _start connects or raises
        try:
            self._conn.send(message)
            status, value = self._conn.recv()
        except (EOFError, OSError) as exc:
            self._kill()
            raise WorkerError(
                f"the worker for {self.ref} died ({type(exc).__name__}); "
                f"the next call starts a new one"
            ) from exc
        if status == "err":
            raise value
        return value

    def _call(self, name: str, *args, **kwargs) -> Any:
        polled = name in _POLLED and not (
            # A deep check is asked for after a save: an old answer for the
            # same folder would be about the files before it.
            kwargs.get("deep")
            or (name == "check_folder" and len(args) > 2 and args[2])
        )
        key = (name, repr(args), repr(sorted(kwargs.items())))
        if polled and key in self._last:
            if not self._lock.acquire(blocking=False):
                return self._last[key]
        else:
            self._lock.acquire()
        try:
            value = self._send(("call", name, args, kwargs))
        finally:
            self._lock.release()
        if polled:
            self._last[key] = value
        return value

    def catalog(self):
        """The catalog; its problems land in ``catalog_problems``."""
        catalog, problems = self._call("catalog_with_problems")
        self.catalog_problems = problems
        return catalog

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        values = self.__dict__.get("_values", {})
        if name in values:
            return values[name]
        if name in self.__dict__.get("_methods", set()):
            return lambda *a, **k: self._call(name, *a, **k)
        raise AttributeError(f"{self.ref} has no {name!r}")


# -- the worker side ---------------------------------------------------------


#: The largest plain attribute sent across (pickled bytes); a bigger one
#: stays behind, read as missing.
_VALUE_LIMIT = 1_000_000


def _portable_value(value, depth: int = 0) -> bool:
    """Whether a value can be read on the other side: plain data, paths,
    and the orchestrator's own types -- not an object of the project's
    adapter module, which only the worker has loaded."""
    if depth > 6:
        return False
    if value is None or type(value) in (str, bytes, int, float, bool):
        return True
    if isinstance(value, Path) and type(value).__module__ == "pathlib":
        return True
    if type(value) in (list, tuple, set, frozenset):
        return all(_portable_value(v, depth + 1) for v in value)
    if type(value) is dict:
        return all(
            _portable_value(k, depth + 1) and _portable_value(v, depth + 1)
            for k, v in value.items()
        )
    return type(value).__module__.startswith("qdesignoptimizer.orchestrator")


def _pack(values: dict) -> dict:
    """Each value pickled on its own, so one the runner cannot load (a
    type only the worker has imported) is left out there, not fatal."""
    import pickle

    out = {}
    for name, value in values.items():
        try:
            out[name] = pickle.dumps(value)
        except Exception:  # noqa: BLE001 -- does not pickle: stays behind
            continue
    return out


def _unpack(values: dict) -> dict:
    """The values ``_pack`` sent; one that does not load is left out (read
    as missing), and said so in the log."""
    import pickle

    out = {}
    for name, blob in values.items():
        try:
            out[name] = pickle.loads(blob)
        except Exception as exc:  # noqa: BLE001
            log.warning("the worker's %s cannot be read here (%s); left out", name, exc)
    return out


def _describe(backend) -> dict:
    """The backend's methods (called remotely) and its plain attributes
    and properties (sent once, now). Every public plain attribute that
    pickles is sent, not only ``_STATIC``: the engine reads optional ones
    with ``getattr(backend, name, None)``, and one left behind would read
    as missing through the worker and nowhere else."""
    import pickle

    methods = []
    values = {k: getattr(backend, k, None) for k in _STATIC}
    for name in dir(backend):
        if name.startswith("_") or name in _STATIC:
            continue
        try:
            value = getattr(type(backend), name, None)
        except Exception:  # noqa: BLE001
            continue
        try:
            here = getattr(backend, name, None)
        except Exception:  # noqa: BLE001 -- a property that raises
            continue
        if callable(value) or callable(here):
            methods.append(name)
            continue
        if not _portable_value(here):
            continue  # e.g. the project's own adapter object: stays behind
        try:
            if len(pickle.dumps(here)) <= _VALUE_LIMIT:
                values[name] = here
        except Exception:  # noqa: BLE001 -- does not pickle: stays behind
            continue
    methods.append("catalog_with_problems")
    return {"methods": methods, "values": values}


def _portable(exc: BaseException) -> BaseException:
    """An exception that survives pickling, keeping type and message."""
    import pickle

    try:
        pickle.loads(pickle.dumps(exc))
        return exc
    except Exception:  # noqa: BLE001
        return RuntimeError(f"{type(exc).__name__}: {exc}")


def _kernel32():
    """Windows' kernel32, with the types of the calls used here."""
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.WaitForSingleObject.restype = wintypes.DWORD
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    filetime = ctypes.POINTER(wintypes.FILETIME)
    kernel32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [filetime] * 4
    kernel32.GetProcessTimes.restype = wintypes.BOOL
    return kernel32


def _started(kernel32, handle) -> int | None:
    """When the process of ``handle`` started (Windows' FILETIME as a
    number); None when Windows does not say."""
    import ctypes
    from ctypes import wintypes

    times = [wintypes.FILETIME() for _ in range(4)]
    if not kernel32.GetProcessTimes(handle, *(ctypes.byref(t) for t in times)):
        return None
    return (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime


def _parent_mark() -> str:
    """This process as a worker it starts is told it: its id and, on
    Windows, when it started -- Windows gives an id again once its
    process has ended, and a worker must not take the next one with that
    id for the process that started it."""
    pid = os.getpid()
    if os.name != "nt":
        return str(pid)
    try:
        kernel32 = _kernel32()
        handle = kernel32.OpenProcess(_QUERY, False, pid)
    except (OSError, AttributeError):
        return str(pid)
    if not handle:
        return str(pid)
    try:
        started = _started(kernel32, handle)
    finally:
        kernel32.CloseHandle(handle)
    return str(pid) if started is None else f"{pid}:{started}"


#: Windows' access rights to wait for a process and to read its times.
_SYNCHRONIZE, _QUERY = 0x00100000, 0x1000


def _wait_for(pid: int, started: int | None = None) -> None:
    """Return when process ``pid`` has ended (at once when there is no
    such process, or, with ``started``, when the process with that id
    started at another time: the one meant ended, and Windows gave its id
    to another). Raise OSError when it cannot be watched for another
    reason (access denied, say): the caller must not read that as gone."""
    if os.name == "nt":
        import ctypes

        kernel32 = _kernel32()
        infinite = 0xFFFFFFFF
        error_invalid_parameter, wait_object_0 = 87, 0
        access = _SYNCHRONIZE | (_QUERY if started is not None else 0)
        handle = kernel32.OpenProcess(access, False, pid)
        if not handle:
            error = ctypes.get_last_error()  # type: ignore[attr-defined]
            if error == error_invalid_parameter:
                return  # no such process: gone already
            raise ctypes.WinError(error)  # type: ignore[attr-defined]
        try:
            if started is not None:
                now = _started(kernel32, handle)
                if now is None:
                    raise OSError(f"when process {pid} started is not known")
                if now != started:
                    return  # another process, with the id of the one gone
            result = kernel32.WaitForSingleObject(handle, infinite)
            if result != wait_object_0:
                raise OSError(
                    f"waiting for process {pid} failed ({result:#x}, "
                    f"error {ctypes.get_last_error()})"  # type: ignore[attr-defined]
                )
        finally:
            kernel32.CloseHandle(handle)
        return
    while True:
        if pid == _START_PARENT and os.getppid() != pid:
            return  # the parent ended: this worker was handed to another
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        except OSError:
            pass  # there, and not ours to signal
        time.sleep(1.0)


#: The process that started this one, as it was at start-up (an id
#: given again later is another process's).
_START_PARENT = os.getppid()


def _end_with_parent() -> None:
    """End this worker when the process that started it ends, whatever
    the worker is doing. Only the worker: a solver it started (Ansys) is
    left alone, as when the runner stops a study at once."""
    pid, _, started = str(os.environ.get(_PARENT_ENV) or "").partition(":")
    try:
        parent = int(pid or 0)
        since = int(started) if started else None
    except ValueError:
        parent = 0
    if not parent:
        return

    def watch():
        try:
            _wait_for(parent, since)
        except Exception:  # noqa: BLE001 -- not watched: ends between calls
            return
        log.error("the process that started this worker (%s) is gone: ending", parent)
        logging.shutdown()
        os._exit(1)

    threading.Thread(target=watch, name="worker-parent-watch", daemon=True).start()


def serve(port: int, ref: str) -> None:
    """The worker's loop: load the backend, answer calls until closed."""
    from .packages import note_loaded
    from .project import open_project

    _end_with_parent()
    conn = Client(("127.0.0.1", port), authkey=bytes.fromhex(os.environ[_AUTH_ENV]))
    try:
        backend = open_project(ref).backend
        note_loaded()
        described = _describe(backend)
        described["values"] = _pack(described["values"])
        conn.send(("ok", described))
    except Exception as exc:  # noqa: BLE001 -- sent back
        conn.send(("err", f"{type(exc).__name__}: {exc}"))
        return
    while True:
        try:
            message = conn.recv()
        except (EOFError, OSError):
            return  # the GUI or the runner is gone
        if message[0] == "quit":
            return
        try:
            if message[0] == "log":
                # One runner log at a time: the one log_to last named. A
                # re-sent log_to, or a later runner with another log, must
                # neither double every line nor keep writing to the old.
                for old in list(logging.getLogger().handlers):
                    if getattr(old, _RUNNER_LOG, False):
                        logging.getLogger().removeHandler(old)
                        old.close()
                handler = logging.FileHandler(message[1], encoding="utf-8")
                setattr(handler, _RUNNER_LOG, True)
                handler.setFormatter(
                    logging.Formatter(
                        "%(asctime)s %(levelname)s %(name)s: %(message)s",
                        "%Y-%m-%d %H:%M:%S",
                    )
                )
                logging.getLogger().addHandler(handler)
                logging.getLogger().setLevel(logging.INFO)
                value = None
            elif message[1] == "catalog_with_problems":
                catalog = backend.catalog()
                value = (
                    catalog,
                    list(getattr(backend, "catalog_problems", []) or []),
                )
            else:
                _, name, args, kwargs = message
                value = getattr(backend, name)(*args, **kwargs)
                if name == "run":
                    note_loaded()  # the packages the run loaded first
            reply: tuple[str, Any] = ("ok", value)
        except SystemExit as exc:
            # The project's code called sys.exit(): the call failed. Sent
            # back as it is, it would end the runner instead.
            reply = (
                "err",
                RuntimeError(f"the project's code ended with SystemExit({exc})"),
            )
        except BaseException as exc:  # noqa: BLE001 -- sent back
            reply = ("err", _portable(exc))
        try:
            conn.send(reply)
        except Exception as exc:  # noqa: BLE001 -- an unpicklable result
            conn.send(("err", RuntimeError(f"cannot send the result back: {exc}")))


if __name__ == "__main__":
    serve(int(sys.argv[1]), sys.argv[2])
