"""Several projects, one queue.

Opened from folders or adapter files::

    python -m qdesignoptimizer.orchestrator.app <design A> <design B>

A folder is searched for its adapter (``simulations/orchestrator.py``, else
every ``orchestrator.py`` below it that defines ``make_backend``; ``out/``
and the like are skipped), so a parent folder opens every design in it.

Every study stays in its own project's ``out/queue/<id>/`` and moves to
that project's ``out/completed/``: a project is complete on its own and
opens alone too. What several projects share:

* **the order** -- ``<state>/order.json``, a list of ``<project>/<id>``;
  every reorder also writes each project's own ``order.json``, so a
  project opened alone keeps the relative order;
* **the runner** -- ``<state>/runner.json``, ``runner.log``, ``STOP``,
  where ``<state>`` is a folder per set of projects under the user's
  ``qdo_orchestrator`` folder (``QDO_ORCHESTRATOR_HOME`` overrides it).

One project alone keeps everything in its ``out/``.
Either way a runner also takes the machine lock (``<home>/runner.lock``),
so two runners -- two GUIs, a GUI and a shell -- never solve at once.

Keys: a study is ``<project>/<id>`` when several projects are open and
``<id>`` when one is; ``locate`` accepts either, and a bare id that only
one project has.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Iterable

from . import state as st
from .project import Project, open_project
from .queue import QueueError, check_id, keep_listed, started_key

ADAPTER = "orchestrator.py"
_ADAPTERS = (ADAPTER,)
#: In a set of projects' state folder: ``{name: its out/ folder}``, so a
#: later set sharing some of them can take over its order.
PROJECTS_FILE = "projects.json"
_SKIP = {"out", ".git", "__pycache__", ".ipynb_checkpoints", "node_modules"}


def user_home() -> Path:
    """The user's ``qdo_orchestrator`` folder (machine lock, shared state)."""
    given = os.environ.get("QDO_ORCHESTRATOR_HOME")
    if given:
        return Path(given)
    if os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "qdo_orchestrator"
    return Path.home() / ".local" / "state" / "qdo_orchestrator"


def find_adapters(path: str | Path) -> list[str]:
    """The adapter(s) a command-line argument names.

    A ``.py`` file or ``file.py:factory`` or a dotted module is itself;
    a folder is searched (see the module docstring).

    Raises:
        QueueError: If a folder holds no adapter.
    """
    text = str(path)
    candidate = Path(text)
    if not candidate.is_dir():
        return [text]
    for name in _ADAPTERS:
        direct = candidate / "simulations" / name
        if direct.is_file():
            return [str(direct.resolve())]
    found = []
    for folder, dirs, files in os.walk(candidate):
        dirs[:] = sorted(d for d in dirs if d not in _SKIP)
        for name in _ADAPTERS:
            if name not in files:
                continue
            file = Path(folder) / name
            try:
                if "make_backend" in file.read_text(encoding="utf-8"):
                    found.append(str(file.resolve()))
                    break  # one adapter a folder: the newer name first
            except OSError:
                continue
    if not found:
        raise QueueError(f"no {ADAPTER} with make_backend under {candidate}")
    return found


class Workspace:
    """The open projects, their merged queue and the runner's folder.

    Args:
        projects: The projects, in the order they were named.
        refs: The adapter of each (to start a runner); may be empty for
            injected projects.
        state_dir: Where the runner's files and the shared order live.
    """

    def __init__(
        self,
        projects: list[Project],
        refs: list[str] | None = None,
        state_dir: Path | None = None,
    ):
        if not projects:
            raise QueueError("no project to open")
        # Names are given in path order, not opening order: the shared
        # state folder is the same for the same projects in any order,
        # so the names its order.json and runner.json use must be too
        # (two projects of one folder name are "chip" and "chip-2"
        # whichever was opened first).
        names: dict[int, str] = {}
        taken: set[str] = set()
        for i in sorted(
            range(len(projects)),
            key=lambda i: str(projects[i].out.resolve()).lower(),
        ):
            # Not starting with "@": the GUI marks a study on hold so.
            base = projects[i].out.parent.name.lstrip("@") or "project"
            name, n = base, 2
            while name in taken:
                name, n = f"{base}-{n}", n + 1
            taken.add(name)
            names[i] = name
        self.projects: dict[str, Project] = {
            names[i]: project for i, project in enumerate(projects)
        }
        self.refs = list(refs or [])
        self.single = len(projects) == 1
        if state_dir is None:
            state_dir = (
                projects[0].out
                if self.single
                else workspace_dir([p.out for p in projects])
            )
        self.state_dir = Path(state_dir)
        self.order_file = self.state_dir / "order.json"
        if not self.single:
            self._remember_projects()
            self._inherit_order()

    def _remember_projects(self) -> None:
        """Note which out/ folder each name here is (``PROJECTS_FILE``)."""
        known = {name: str(p.out.resolve()) for name, p in self.projects.items()}
        path = self.state_dir / PROJECTS_FILE
        try:
            if st.read_json(path) != known:
                st.write_json(path, known)
        except OSError:
            pass  # only a later set's starting order needs it

    def _inherit_order(self) -> None:
        """A set of projects opened for the first time (one connected or
        disconnected) starts from the order of the set last reordered
        that shares projects with it: those studies keep their places,
        and the new project's come after them (``ids``)."""
        if self.order_file.exists():
            return
        mine = {str(p.out.resolve()).lower(): name for name, p in self.projects.items()}
        best: tuple[int, list, dict] | None = None
        for folder in (user_home() / "workspaces").glob("*"):
            order = folder / "order.json"
            if folder == self.state_dir or not order.is_file():
                continue
            names = st.read_json(folder / PROJECTS_FILE)
            listed = st.read_json(order)
            if not isinstance(names, dict) or not isinstance(listed, list):
                continue
            rename = {
                old: mine[str(out).lower()]
                for old, out in names.items()
                if str(out).lower() in mine
            }
            if not rename:
                continue
            stamp = order.stat().st_mtime_ns
            if best is None or stamp > best[0]:
                best = (stamp, listed, rename)
        if best is None:
            return
        _, listed, rename = best
        keys = []
        for key in listed:
            name, _, local = str(key).partition("/")
            if name in rename and local:
                keys.append(f"{rename[name]}/{local}")
        with st.order_guard():
            if not self.order_file.exists():
                st.write_json(self.order_file, keys)

    @classmethod
    def of(cls, project: Project, ref: str = "") -> Workspace:
        """One project: everything in its ``out/``."""
        return cls([project], [ref] if ref else [])

    # -- names -----------------------------------------------------------

    def key(self, name: str, local: str) -> str:
        """The key the GUI and the CLI use for a study or a folder."""
        return local if self.single else f"{name}/{local}"

    def name_of(self, project: Project) -> str:
        """The name a project goes by here."""
        return next(n for n, p in self.projects.items() if p is project)

    def locate(self, key: str) -> tuple[Project, str]:
        """The project and its own id for a key.

        Raises:
            QueueError: For an unknown project, an ambiguous bare id or
                an empty one.
        """
        key = str(key)
        check_id(key.rpartition("/")[2])
        if "/" in key:
            name, local = key.split("/", 1)
            if name not in self.projects:
                raise QueueError(f"no project {name!r} is open")
            # One folder's name, not a path out of the project
            # (``proj/../x``, ``proj/C:/x``): a completed study's folder
            # is made from it.
            check_id(local)
            return self.projects[name], local
        if self.single:
            return next(iter(self.projects.values())), key
        holders = [
            p
            for p in self.projects.values()
            if p.queue.folder(key).is_dir() or (p.queue.completed_dir / key).is_dir()
        ]
        if len(holders) == 1:
            return holders[0], key
        raise QueueError(
            f"{key!r}: name the project as <project>/{key}"
            if holders
            else f"{key!r} is in none of the open projects"
        )

    def locate_task(self, key: str) -> tuple[Project, str]:
        """The project of a study or study sequence key (``<project>/``
        prefix, or a key only one project has)."""
        if "/" in key:
            return self.locate(key)
        if self.single:
            return next(iter(self.projects.values())), key
        holders = [
            p
            for p in self.projects.values()
            if p.backend.catalog().task(key) is not None
            or p.backend.catalog().sequence(key) is not None
        ]
        if len(holders) == 1:
            return holders[0], key
        raise QueueError(
            f"{key!r}: name the project as <project>/{key}"
            if holders
            else f"no project has {key!r}"
        )

    # -- the queue -------------------------------------------------------

    def ids(self) -> list[str]:
        """Every queued study's key, in run order.

        One project: its own order. Several: the shared order, then
        anything it does not list (new, or queued elsewhere), project
        by project in each one's own order.
        """
        if self.single:
            return next(iter(self.projects.values())).queue.ids()
        present = [
            self.key(name, i)
            for name, project in self.projects.items()
            for i in project.queue.ids()
        ]
        listed = st.read_json(self.order_file) or []
        known = set(present)
        order = [k for k in listed if k in known]
        seen = set(order)
        return order + [k for k in present if k not in seen]

    def added(
        self, project: Project, ids: Iterable[str], first: bool = False
    ) -> list[str]:
        """Put studies just queued in ``project`` at the end of the
        shared order (``first``: at its top, a loop's study); returns
        their keys.

        Without this a new study would sit with its own project's
        unlisted ones rather than at the bottom where it was added.
        """
        name = self.name_of(project)
        keys = [self.key(name, i) for i in ids]
        if not self.single:
            with st.order_guard():
                listed = [k for k in self.ids() if k not in keys]
                self._write_order(keys + listed if first else listed + keys)
        return keys

    def _write_order(self, keys: list[str]) -> None:
        """Write the shared order, keeping the studies a runner holds
        claimed where they were (``FolderQueue.write_order``)."""
        claimed = {
            self.key(name, i)
            for name, project in self.projects.items()
            for i in project.queue.claimed_ids()
        }
        listed = st.read_json(self.order_file) or []
        st.write_json(self.order_file, keep_listed(list(keys), listed, claimed))

    def move(
        self,
        key: str,
        to: int | None = None,
        before: str | None = None,
        after: str | None = None,
    ) -> list[str]:
        """Move one queued study: to position ``to`` (1 = first; past the
        end = last), or just before or after another queued study. Read
        and written under ``order_guard``, so a move from the command
        line and one in the GUI never undo each other. Returns the new
        order.

        Raises:
            QueueError: If a study is not queued, or no place is given.
        """
        with st.order_guard():
            keys = self.ids()
            moving = self.queued_key(key, keys)
            rest = [k for k in keys if k != moving]
            if to is not None:
                at = min(max(int(to), 1), len(keys)) - 1
            elif before is not None or after is not None:
                other = self.queued_key(str(before or after), keys)
                if other == moving:
                    raise QueueError("a study cannot move next to itself")
                at = rest.index(other) + (0 if before is not None else 1)
            else:
                raise QueueError("say where: a position, or before/after a study")
            rest.insert(at, moving)
            self.save_order(rest)
            return rest

    def queued_key(self, key: str, keys: list[str]) -> str:
        """``key`` as ``ids`` gives it (a bare id works when one project
        has it)."""
        try:
            project, local = self.locate(key)
        except QueueError:
            project = None
        found = self.key(self.name_of(project), local) if project else str(key)
        if found not in keys:
            raise QueueError(f"{key} is not queued")
        return found

    def save_order(self, keys: Iterable[str]) -> None:
        """Set the run order (keys as ``ids`` gives them).

        Raises:
            QueueError: If ``keys`` is not exactly the queued keys.
        """
        keys = [str(k) for k in keys]
        if self.single:
            next(iter(self.projects.values())).queue.save_order(keys)
            return
        with st.order_guard():
            current = self.ids()
            if sorted(keys) != sorted(current) or len(set(keys)) != len(keys):
                raise QueueError("the queue changed meanwhile; reloaded")
            self._write_order(keys)
            for name, project in self.projects.items():
                prefix = f"{name}/"
                own = [k[len(prefix) :] for k in keys if k.startswith(prefix)]
                project.queue.save_order(own)

    def completed(self, limit: int | None = None) -> list[tuple]:
        """``(project, folder)`` of completed studies, newest first."""
        runs = [
            (project, path)
            for project in self.projects.values()
            for path in project.queue.completed(limit)
        ]
        runs.sort(key=lambda r: started_key(r[1]), reverse=True)
        return runs[:limit] if limit else runs

    def close(self) -> None:
        """End the projects' worker processes, if any."""
        _close_workers(self.projects.values())


def workspace_dir(outs: list[Path]) -> Path:
    """The state folder for a set of projects (the same set, in any
    order, gets the same folder)."""
    roots = sorted(str(Path(o).resolve()).lower() for o in outs)
    digest = hashlib.sha256("\n".join(roots).encode("utf-8")).hexdigest()
    names = "+".join(sorted(Path(o).parent.name for o in outs))[:60]
    return user_home() / "workspaces" / f"{names}-{digest[:8]}"


def _close_workers(projects) -> None:
    """End the worker process of each project that has one."""
    for project in projects:
        if _is_remote(project.backend):
            project.backend.close()


def _is_remote(backend) -> bool:
    from .worker import RemoteBackend

    return isinstance(backend, RemoteBackend)


def open_workspace(
    paths: Iterable[str | Path], isolate: bool | None = None
) -> Workspace:
    """Open every project the paths name.

    Args:
        paths: Adapter files, ``file.py:factory`` refs or folders.
        isolate: Run each backend in a worker process. Default: when
            more than one project is open (see ``worker``).

    Raises:
        QueueError: If a folder holds no adapter.
        BackendError, WorkerError: If a project cannot be loaded.
    """
    refs: list[str] = []
    for path in paths:
        for ref in find_adapters(path):
            if ref not in refs:
                refs.append(ref)
    if isolate is None:
        isolate = len(refs) > 1
    projects = []
    try:
        for ref in refs:
            if isolate:
                from .worker import RemoteBackend

                projects.append(Project(RemoteBackend(ref)))
            else:
                projects.append(open_project(ref))
    except BaseException:
        _close_workers(projects)  # the workers already started
        raise
    return Workspace(projects, refs)
