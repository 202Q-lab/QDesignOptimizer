"""Bridge between the GUI and the projects' folders. Imports no Dash.

Nothing is cached but the loaded backends: every poll re-reads the
queue folders, ``order.json``, ``runner.json`` and the completed
results, because the runner, a shell and an agent change them too.

Several projects share one queue through a ``Workspace``; a study's key
is then ``<project>/<id>`` (a plain id when one project is open).
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import re
import secrets
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any
from urllib.parse import quote

import yaml

from ..engine import campaign as cp
from ..engine import kept_code as kc
from ..engine import state as st
from ..engine.backend import outside, values_for
from ..engine.campaign import problems_of as campaign_problems
from ..engine.code_change import (
    CONTINUE,
    RESTART,
    changed_files,
    code_hashes,
    code_version,
    decide,
    hold_reason,
    not_repointed,
    sequence_of,
    went_on,
)
from ..engine.code_table import code_at
from ..engine.job import (
    JOB_FILE,
    JobError,
    check_name,
    dump_yaml,
    job_file,
    load_job,
    numbers,
    parse_completed,
    parse_job,
    study_type,
)
from ..engine.lease import (
    LEASE_FILE,
    LeaseHeld,
    check_free,
    describe,
    holder_of,
    lease_guard,
    read_lease,
    release_lease,
    take_lease,
)
from ..engine.project import Project
from ..engine.queue import QueueError, check_id
from ..engine.runner import ACTIVE_FILE
from ..engine.workspace import Workspace, find_adapters, open_workspace, user_home
from . import forms, template_inputs
from .study_fields import flow

#: Where the GUI serves a report's pictures (``Bridge.report_file``).
REPORT_URL = "/qdo-report"
#: Where the GUI serves the queue's pre-figure thumbnails
#: (``Bridge.thumbnail``).
THUMBNAIL_URL = "/qdo-prefigure"
#: A thumbnail's largest width and height (shown at half: sharp on a
#: high-resolution screen).
THUMBNAIL_PX = 360
#: The completed studies the page lists, and those a report offers, until
#: more are asked for: each one's result is read.
COMPLETED_SHOWN, REPORT_SHOWN = 25, 100
#: How many of the latest reports' pictures the GUI serves; older ones,
#: and those from before a restart, show again by making them again.
REPORTS_SERVED = 50

#: What the page says with no project connected.
NO_PROJECT = (
    "no project folder is connected: pick + Connect or disconnect project "
    "folders in the Projects area"
)


def repo_label(folder: str | Path) -> str:
    """A project folder as the GUI names it: relative to the root of the
    git repository it is in (``tutorials/.../chip_qdo``), or its own
    name outside one."""
    folder = Path(folder).resolve()
    for parent in [folder, *folder.parents]:
        if (parent / ".git").exists():
            if parent == folder:
                return folder.name
            return folder.relative_to(parent).as_posix()
    return folder.name


def read_connected(path: Path) -> list[str]:
    """The remembered project folders ([] when none or unreadable)."""
    data = st.read_json(path)
    if not isinstance(data, list):
        return []
    return [str(p) for p in data if isinstance(p, str)]


class GuiError(RuntimeError):
    """An action the GUI refuses, with the reason."""


class Bridge:
    """The open project(s), as the GUI sees them.

    Args:
        ref: A project's ``orchestrator.py`` or folder, or a list of them
            (several projects sharing one queue).
        project: Injected project (tests); else opened from ``ref``.
        workspace: Injected workspace (tests).
        remember: A file to keep the connected project folders in, for
            the next start (``connect`` / ``disconnect`` write it).
    """

    def __init__(
        self,
        ref: str | list = "",
        project: Project | None = None,
        workspace: Workspace | None = None,
        remember: Path | None = None,
    ):
        self.remember = remember
        #: The report folders the GUI may serve files from (``report_file``),
        #: by the token in their URL.
        self._report_folders: dict[str, Path] = {}
        self.refs = (
            [str(r) for r in ref]
            if isinstance(ref, list)
            else ([str(ref)] if ref else [])
        )
        if project is not None:
            workspace = Workspace.of(project)
        self._workspace = workspace
        self._injected = workspace is not None
        # Deep checks rebuild QDO objects -- too slow for every 2 s poll.
        # The last deep result per folder is kept with the files'
        # modification times and shown until a file changes.
        self._deep: dict[str, tuple[tuple, list[str]]] = {}
        # What each queued or held study's row shows (its job.yaml, its
        # problems, its warnings), kept with the files' modification
        # times: a poll re-reads only the studies whose files changed.
        # Problems that depend on files outside the study (templates, a
        # campaign, the store) are rechecked every ROW_RECHECK_S, and at
        # once after anything done here that changes them.
        self._rows: dict[str, tuple[tuple, float, Any, list[str], list[str]]] = {}
        # A study's kept pre-figures, as its row shows them (_prefigure):
        # ``{key: (its files' signature, when looked, the row's dict)}``.
        self._prefigures: dict[str, tuple[tuple, float, dict]] = {}
        # The studies open in Edit mode here: {key: browser tab}. Each tab
        # holds its own lease, so one tab never drops another's, and two
        # tabs never edit one study.
        self._editing: dict[str, str] = {}
        # {(tab, key): the study's files (``_seen_of``) when that tab
        # pressed Edit, or after its own last save}. A save finding them
        # changed was overtaken by someone else. Kept when the tab's lease
        # lapses (a computer asleep): it may still save.
        self._seen: dict[tuple[str, str], str] = {}
        # The tab whose callback is saving (``saving_from``).
        self._saving = threading.local()
        self._edit_lock = threading.RLock()
        # The code each project was last seen with; a change reloads it
        # (``_check_code``) and says so once.
        self._code_seen: dict[str, dict[str, str]] = {}
        self._code_note = ""
        self._code_rev = 0
        # {tab: the study whose lease was taken from it}: said once.
        self._lost_lease: dict[str, str] = {}
        # The campaigns, with the README files they were read from.
        self._campaigns: tuple[tuple, list[dict]] | None = None

    @property
    def workspace(self) -> Workspace:
        """The open projects (loaded on first use).

        Always in worker processes, one project too: the GUI answers in
        its server's threads, and building a qiskit-metal design (the
        name check after every save) needs a main thread, which each
        worker has. The command line runs in-process.
        """
        if self._workspace is None:
            if not self.refs:
                raise GuiError(NO_PROJECT)
            self._workspace = open_workspace(self.refs, isolate=True)
        return self._workspace

    # -- connected project folders --------------------------------------

    def connected(self) -> list[dict]:
        """The connected project folders: as given, how the GUI names
        them, and the full path (shown on hover)."""
        if self._injected:
            return [
                {
                    "path": str(p.out.parent),
                    "label": repo_label(p.out.parent),
                    "title": str(p.out.parent.resolve()),
                }
                for p in self.workspace.projects.values()
            ]
        return [
            {
                "path": ref,
                "label": repo_label(_folder_of(ref)),
                "title": str(_folder_of(ref)),
            }
            for ref in self.refs
        ]

    def _runner_going(self) -> bool:
        if self._workspace is None:
            return False
        out = self._workspace.state_dir
        return st.lock_held(out) or st.RunnerState.load(out).alive(out)

    def _reopen(self, refs: list[str]) -> None:
        """Open ``refs`` in place of what is open (the runner must be
        stopped: it runs the queue of the projects it was started with)."""
        if self._injected:
            raise GuiError("these projects were not opened from folders")
        if self._runner_going():
            raise GuiError(
                "the runner is going: stop it (Stop after this study) before "
                "connecting or disconnecting a project folder"
            )
        new = None
        if refs:
            try:
                new = open_workspace(refs, isolate=True)
            except Exception as exc:  # noqa: BLE001 -- shown to the user
                raise GuiError(f"cannot open it: {exc}") from exc
        if self._workspace is not None:
            self._workspace.close()
        self._workspace = new
        self.refs = list(refs)
        self._forget()
        if self.remember is not None:
            self.remember.parent.mkdir(parents=True, exist_ok=True)
            st.write_json(self.remember, self.refs)

    def connect(self, path: str) -> str:
        """Connect a project folder (or its ``orchestrator.py``): its queue
        joins the shared one."""
        text = str(path or "").strip().strip('"')
        if not text:
            raise GuiError("type the path of a project folder")
        target = Path(text).expanduser()
        if not target.exists():
            raise GuiError(f"{text} does not exist")
        target = target.resolve()
        try:
            find_adapters(target)
        except QueueError as exc:
            raise GuiError(str(exc)) from exc
        folder = _folder_of(str(target))
        if any(_folder_of(r) == folder for r in self.refs):
            raise GuiError(f"{repo_label(folder)} is connected already")
        self._reopen([*self.refs, str(target)])
        return f"connected {repo_label(folder)}"

    def disconnect(self, path: str) -> str:
        """Disconnect a project folder: its studies stay in its ``out/``
        and come back when it is connected again."""
        if path not in self.refs:
            raise GuiError(f"{path} is not connected")
        self._reopen([r for r in self.refs if r != path])
        return (
            f"disconnected {repo_label(_folder_of(path))}; its studies stay "
            "in its out/"
        )

    @property
    def project(self) -> Project:
        """The project, when one is open."""
        workspace = self.workspace
        if not workspace.single:
            raise GuiError("several projects are open; name one")
        return next(iter(workspace.projects.values()))

    def _study(self, key: str):
        """The project (scoped to the hold folder for a study on hold)
        and the study's own id."""
        held = _split_hold(key)
        if held is not None:
            project = self._project_named(held[0], key)
            scoped = _Scoped(project, project.hold)
            scoped.key_prefix = str(key).rsplit("/", 1)[0]
            try:
                check_id(held[1])
            except QueueError as exc:
                raise GuiError(str(exc)) from exc
            return scoped, held[1]
        return self._loc(key)

    def _project_named(self, head: str, key: str) -> Project:
        workspace = self.workspace
        if head:
            if head not in workspace.projects:
                raise GuiError(f"no project {head!r} is open")
            return workspace.projects[head]
        if workspace.single:
            return next(iter(workspace.projects.values()))
        raise GuiError(f"{key!r}: name the project")

    def _hold_key(self, project: Project, local: str) -> str:
        return self.workspace.key(
            self.workspace.name_of(project), f"{HOLD_MARK}/{local}"
        )

    def _loc(self, key: str) -> tuple[Project, str]:
        """The project and its own id (or folder name) for a key."""
        try:
            return self.workspace.locate(key)
        except QueueError as exc:
            raise GuiError(str(exc)) from exc

    def _key(self, project, local: str) -> str:
        if isinstance(project, _Scoped):
            return f"{project.key_prefix}/{local}"
        return self.workspace.key(self.workspace.name_of(project), local)

    def _signature(self, key: str) -> tuple:
        project, job_id = self._study(key)
        return _folder_signature(project.queue.folder(job_id))

    def _forget(self, key: str | None = None) -> None:
        """Drop what is kept of one study's checks, or of every study's."""
        if key is None:
            self._deep.clear()
            self._rows.clear()
            self._campaigns = None
        else:
            self._deep.pop(key, None)
            self._rows.pop(key, None)

    def _row(self, key: str, project, local: str, folder: Path, held: bool):
        """A study's parsed job (or its JobError), problems and warnings:
        from what is kept while its files are unchanged."""
        sig, leased = _folder_scan(folder)
        lease = read_lease(folder) if leased else None
        editing = describe(lease) if lease and lease.get("by") != GUI_EDITOR else ""
        now = time.monotonic()
        kept = self._rows.get(key)
        if kept and kept[0] == sig and now - kept[1] < ROW_RECHECK_S:
            return kept[2], kept[3], kept[4], editing
        try:
            job: Any = load_job(folder, project.words)
        except JobError as exc:
            job = exc
        problems = [] if isinstance(job, JobError) else self._problems(key)
        warnings = [] if held or isinstance(job, JobError) else project.warnings(local)
        self._rows[key] = (sig, now, job, problems, warnings)
        return job, problems, warnings, editing

    def _prefigure(self, key: str, project, folder: Path, job) -> dict:
        """A queued study's kept pre-figures for its row: ``{"src": the
        first one's thumbnail, "titles": one per picture, "stale": whether
        the study or its design values changed since}``; {} when none are
        kept. Looked up again when its files change, and every
        ``ROW_RECHECK_S`` for a design value written meanwhile."""
        from ..engine import prefigures as pf

        folder = Path(folder)
        try:
            stat = (folder / pf.CACHE).stat()
        except OSError:
            return {}
        sig = (_folder_scan(folder)[0], stat.st_mtime_ns, stat.st_size)
        now = time.monotonic()
        seen = self._prefigures.get(key)
        if seen and seen[0] == sig and now - seen[1] < ROW_RECHECK_S:
            return seen[2]
        found: dict[str, Any] = {}
        pictures = _kept_pictures(folder)
        if pictures:
            found = {
                # Another address for another picture: the browser keeps it.
                "src": f"{THUMBNAIL_URL}/{stat.st_mtime_ns:x}-{THUMBNAIL_PX}"
                f"/{quote(key)}",
                "titles": [str(p.get("title") or "") for p in pictures],
                "stale": pf.load(project, folder, job.campaign or None) is None,
            }
        self._prefigures[key] = (sig, now, found)
        return found

    def thumbnail(self, key: str) -> bytes | None:
        """A queued or held study's first pre-figure, small and without
        its axes' labels (PNG); None when it has none."""
        try:
            project, local = self._study(key)
        except GuiError:
            return None
        if local not in project.queue.ids():  # a study, not any folder
            return None
        pictures = _kept_pictures(project.queue.folder(local))
        if not pictures:
            return None
        try:
            return _small_png(pictures[0])
        except Exception:  # noqa: BLE001 -- no picture rather than an error
            return None

    def _problems(self, key: str) -> list[str]:
        """Deep problems while the files are unchanged, else shallow."""
        cached = self._deep.get(key)
        if cached and cached[0] == self._signature(key):
            return cached[1]
        project, job_id = self._study(key)
        return project.problems(job_id)

    def _write(self, key: str, name: str, text: str) -> None:
        """Write a study file, or say why not: the runner may have
        claimed the study since the page was drawn."""
        project, job_id = self._study(key)
        self._check_not_overtaken(key, project.queue.folder(job_id))
        try:
            project.queue.write_file(job_id, name, text)
            self._saved(key, project.queue.folder(job_id))
        except (QueueError, OSError) as exc:
            if not project.queue.folder(job_id).is_dir():
                raise GuiError(
                    f"{job_id} is no longer there (started, moved or "
                    f"removed meanwhile); nothing was saved"
                ) from exc
            # Still queued: the write itself failed (a file held open by
            # the virus scanner, a full disk). Say that, not "gone".
            raise GuiError(
                f"could not save {name}: {type(exc).__name__}: {exc}; " f"try again"
            ) from exc

    # -- who edits a study ----------------------------------------------

    @staticmethod
    def _holder(tab: str) -> str:
        """The lease holder of one browser tab of this GUI."""
        return f"gui#{os.getpid()}#{tab}"

    @contextmanager
    def saving_from(self, tab: str | None):
        """What is saved meanwhile is saved by browser tab ``tab``."""
        self._saving.tab = tab
        try:
            yield
        finally:
            self._saving.tab = None

    def _saver(self, key: str) -> str | None:
        """The tab saving ``key``: the one named, else the one editing it
        (None when none is)."""
        tab = getattr(self._saving, "tab", None)
        return self._editing.get(key) if tab is None else tab

    def begin_edit(
        self, kind: str, key: str, tab: str = "", going_on: bool = False
    ) -> None:
        """Edit pressed in browser tab ``tab`` (or it is ``going_on``, its
        lease renewed): take the study's lease for that tab, and note its
        files as they are when Edit is pressed (``_check_not_overtaken``).

        Raises:
            GuiError: If someone else (an agent at the command line, or
                another tab) is editing it.
        """
        _, folder = self._study_folder(kind, key)
        with self._edit_lock:
            for other, owner in list(self._editing.items()):
                if owner == tab and other != key:
                    self._end(other)  # one study per tab
            try:
                take_lease(folder, GUI_EDITOR, holder=self._holder(tab))
            except LeaseHeld as exc:
                raise GuiError(
                    f"{key} is being edited by {_who(exc.lease)}: Edit is "
                    f"blocked until they are done"
                ) from exc
            except st.LockHeld as exc:
                raise GuiError("busy a moment; press Edit again") from exc
            except OSError as exc:
                raise GuiError(f"{key} is no longer there") from exc
            self._editing[key] = tab
            if not going_on or (tab, key) not in self._seen:
                self._seen[(tab, key)] = _seen_of(folder)

    def seen(self, tab: str) -> dict[str, str] | None:
        """The study tab ``tab`` edits and its files as it knows them, for
        the page to keep: the GUI may be started again meanwhile."""
        with self._edit_lock:
            for (owner, key), files in self._seen.items():
                if owner == tab:
                    return {"key": key, "seen": files}
        return None

    def keep_editing(
        self, selected: dict | None, tab: str = "", kept: dict | None = None
    ) -> str:
        """Every poll of tab ``tab``: renew the lease of the study it has
        open in Edit mode, or drop its lease once it edits none. ``kept``:
        what the page keeps of ``seen``. Returns why editing cannot go on
        ("" when it can)."""
        selected = selected or {}
        why = self._keep_entry_edit(selected, tab)
        if why:
            return why
        with self._edit_lock:
            if not selected.get("edit") or selected.get("kind") not in (
                "queue",
                "hold",
            ):
                self.end_edit(tab)
                return ""
            self._prune_lapsed(tab)
            key = selected["key"]
            try:
                self._study_folder(selected["kind"], key)
            except GuiError:
                # Gone (the runner took it, or it moved): the pane says so.
                if self._editing.get(key) == tab:
                    self._editing.pop(key, None)
                return ""
            if kept and kept.get("key") == key:
                self._seen.setdefault((tab, key), kept["seen"])
            try:
                self.begin_edit(selected["kind"], key, tab, going_on=True)
            except GuiError as exc:
                # Someone took it while ours lapsed: say so once.
                if self._lost_lease.get(tab) == key:
                    return ""
                self._lost_lease[tab] = key
                return str(exc)
            self._lost_lease.pop(tab, None)
            return ""

    def _prune_lapsed(self, tab: str) -> None:
        """Forget other tabs' edits whose lease lapsed: the tab was
        closed or reloaded (a live one renews it every poll)."""
        for key, owner in list(self._editing.items()):
            if owner == tab:
                continue
            lease = None
            for kind in ("queue", "hold"):
                try:
                    lease = read_lease(self._study_folder(kind, key)[1])
                except GuiError:
                    continue
                break
            if lease is None or holder_of(lease) != self._holder(owner):
                self._editing.pop(key, None)
                self._lost_lease.pop(owner, None)

    def end_edit(self, tab: str = "") -> None:
        """Tab ``tab`` is done editing (or opened another study): drop
        its lease. Another tab's stays."""
        with self._edit_lock:
            for key, owner in list(self._editing.items()):
                if owner == tab:
                    self._end(key)
            for known in [k for k in self._seen if k[0] == tab]:
                del self._seen[known]  # another tab had taken its lease

    def _edit_gone(self, key: str) -> None:
        """A study moved or was removed: no tab edits it there."""
        self._editing.pop(key, None)
        for known in [k for k in self._seen if k[1] == key]:
            del self._seen[known]

    def _end(self, key: str) -> None:
        owner = self._editing.pop(key)
        self._seen.pop((owner, key), None)
        for kind in ("hold", "queue"):
            try:
                _, folder = self._study_folder(kind, key)
            except GuiError:
                continue
            release_lease(folder, self._holder(owner))

    def _check_not_overtaken(self, key: str, folder: Path) -> None:
        """Refuse a save over someone else's edit: their lease is live
        (an agent's, or another tab's), or the files changed since Edit
        was pressed here."""
        lease = read_lease(folder)
        tab = self._saver(key)
        mine = "" if tab is None else self._holder(tab)
        if lease and holder_of(lease) != mine:
            raise GuiError(f"{key} is being edited by {_who(lease)}; nothing saved")
        seen = None if tab is None else self._seen.get((tab, key))
        if seen and seen != _seen_of(folder):
            raise GuiError(
                f"{key} was changed outside the GUI since you pressed "
                f"Edit; nothing saved. Press Done editing, then Edit, "
                f"to see it as it is now (copy your change first)"
            )

    def _saved(self, key: str, folder: Path) -> None:
        """Our own save: the files as they are now are the ones we know."""
        with self._edit_lock:
            tab = self._saver(key)
            if tab is not None and (tab, key) in self._seen:
                self._seen[(tab, key)] = _seen_of(folder)

    def _taken(self, key: str) -> bool:
        """Whether a study just written is no longer queued: the runner
        took it after the write landed (a write after the take is
        refused by ``_write``), so it runs with the edit."""
        project, job_id = self._study(key)
        return not project.queue.folder(job_id).is_dir()

    def _deep_check(self, key: str) -> list[str]:
        project, job_id = self._study(key)
        problems = project.problems(job_id, deep=True)
        self._deep[key] = (self._signature(key), problems)
        self._rows.pop(key, None)  # the row shows this result next poll
        return problems

    def reload(self) -> None:
        """Read the catalog (the templates) again.

        A project in a worker process gets a fresh worker, which imports
        ``orchestrator.py`` and everything behind it anew; an injected one
        (tests) re-reads its templates through the backend's own
        ``reload``.
        """
        workspace = self._workspace
        if workspace is not None:
            for project in workspace.projects.values():
                hook = getattr(project.backend, "reload", None)
                if hook is not None:
                    hook()
        self._forget()

    def close(self) -> None:
        """End worker processes (the GUI is closing)."""
        if self._workspace is not None:
            self._workspace.close()

    # -- reading ---------------------------------------------------------

    def snapshot(self, latest: int = COMPLETED_SHOWN) -> dict[str, Any]:
        """Everything the page shows, as plain data; of the completed
        studies the ``latest`` (each one's result is read, every poll)."""
        if self._workspace is None and not self.refs and not self._injected:
            return {
                "empty": NO_PROJECT,
                "rows": [],
                "held": [],
                "completed": [],
                "runner": {},
                "words": {},
                "catalog": [],
                "campaigns": [],
                "projects": [],
                "connected": [],
            }
        workspace = self.workspace
        self._check_code()
        first = next(iter(workspace.projects.values()))
        words = first.words
        catalogs = {name: p.backend.catalog() for name, p in workspace.projects.items()}
        versions = {}
        for name, p in workspace.projects.items():
            try:
                versions[name] = code_version(p)
            except Exception:  # noqa: BLE001 -- no tag rather than no page
                versions[name] = ""
        held_for: dict[tuple[str, str], str] = {}

        def code_hold(name: str, project, job) -> str:
            key = (name, sequence_of(job))
            if not key[1]:
                return ""
            if key not in held_for:
                try:
                    held_for[key] = hold_reason(project, job, versions[name])
                except Exception:  # noqa: BLE001 -- a tag never breaks the page
                    held_for[key] = ""
            return held_for[key]

        rows = []
        for n, key in enumerate(workspace.ids(), 1):
            project, job_id = workspace.locate(key)
            name = workspace.name_of(project)
            catalog = catalogs[name]
            job, problems, warnings, editing = self._row(
                key, project, job_id, project.queue.folder(job_id), held=False
            )
            if isinstance(job, JobError):
                exc = job
                rows.append(
                    {
                        "id": key,
                        "project": name,
                        "n": n,
                        "label": "",
                        "subject": "",
                        "sequence": "",
                        "settings": "",
                        "notes": "",
                        "problems": exc.problems,
                        "editing": editing,
                    }
                )
                continue
            spec = catalog.task(job.task)
            rows.append(
                {
                    "id": key,
                    "project": name,
                    "n": n,
                    "label": spec.label if spec else job.task,
                    "subject": job.subject,
                    "sequence": job.sequence.get("id", ""),
                    "sequence_name": job.sequence.get("name", ""),
                    "settings": _settings_short(job.settings),
                    "iterations": job.settings.get("iterations"),
                    "simulations": _simulations(
                        project, project.queue.folder(job_id), job
                    ),
                    "targets": _targets(project, project.queue.folder(job_id), job),
                    "swept": _swept(job),
                    "pictures": self._prefigure(
                        key, project, project.queue.folder(job_id), job
                    ),
                    "notes": job.notes,
                    "added_by": job.added_by,
                    "simulation_only": job.simulation_only,
                    "study_type": study_type(
                        job.settings, job.simulation_only, project.words
                    ),
                    "loop": _loop_tag(job.loop),
                    "loop_id": str((job.loop or {}).get("id") or ""),
                    "loop_held": _loop_held(project, job),
                    "why": job.why,
                    "campaign": job.campaign,
                    "problems": problems,
                    "warnings": warnings,
                    "editing": editing,
                    # Edited here: the queue waits at it meanwhile.
                    "self_edit": key in self._editing,
                    "waits_for": _waits_for(project, job),
                    # As row ids, for the dependency lines beside the queue.
                    "needs": [workspace.key(name, need) for need in job.needs],
                    "code_hold": code_hold(name, project, job),
                    "sequence_key": (
                        workspace.key(name, sequence_of(job))
                        if sequence_of(job)
                        else ""
                    ),
                }
            )
        held = []
        for name, project in workspace.projects.items():
            catalog = catalogs[name]
            for local in project.hold.ids():
                key = self._hold_key(project, local)
                job, problems, _, editing = self._row(
                    key, project, local, project.hold.folder(local), held=True
                )
                if isinstance(job, JobError):
                    exc = job
                    held.append(
                        {
                            "id": key,
                            "project": name,
                            "label": local,
                            "problems": exc.problems,
                            "editing": editing,
                        }
                    )
                    continue
                spec = catalog.task(job.task)
                held.append(
                    {
                        "id": key,
                        "project": name,
                        "label": spec.label if spec else job.task,
                        "subject": job.subject,
                        "settings": _settings_short(job.settings),
                        "iterations": job.settings.get("iterations"),
                        "simulations": _simulations(
                            project, project.hold.folder(local), job
                        ),
                        "targets": _targets(project, project.hold.folder(local), job),
                        "swept": _swept(job),
                        "pictures": self._prefigure(
                            key, project, project.hold.folder(local), job
                        ),
                        "notes": job.notes,
                        "added_by": job.added_by,
                        "simulation_only": job.simulation_only,
                        "study_type": study_type(
                            job.settings, job.simulation_only, project.words
                        ),
                        "loop": _loop_tag(job.loop),
                        "loop_id": str((job.loop or {}).get("id") or ""),
                        "loop_held": _loop_held(project, job),
                        "why": job.why,
                        "campaign": job.campaign,
                        "problems": problems,
                        "editing": editing,
                        "waits_for": _waits_for(project, job),
                    }
                )
        # Studies no longer queued or held: nothing to keep for them.
        shown: set[Any] = {r["id"] for r in rows} | {h["id"] for h in held}
        for gone in set(self._rows) - shown:
            self._rows.pop(gone, None)  # another poll may have pruned it
            self._prefigures.pop(gone, None)
        out = workspace.state_dir
        runner = st.RunnerState.load(out)
        alive = runner.alive(out)
        elsewhere = ""
        if not alive and st.lock_held(user_home()):
            active = st.read_json(user_home() / ACTIVE_FILE) or {}
            elsewhere = (
                "another runner is going on this machine"
                + (
                    f" ({', '.join(active['projects'])})"
                    if active.get("projects")
                    else ""
                )
                + "; this queue starts when it is done"
            )
        completed: list[dict[str, Any]] = []
        for project, path in workspace.completed(latest):
            res = st.result_of(path)
            status = res.get("status", "?")
            if (
                status in (st.RUNNING, st.COMMITTING)
                and not alive
                # A runner of another set of projects may be running it.
                and not st.lock_held(user_home())
            ):
                # Cut off with its runner; the next runner records it
                # failed. Until then say so, not "running".
                status = "interrupted"
            elif status == st.FAILED and res.get("interrupted"):
                status = "interrupted"  # cut off with its runner, settled
            completed.append(
                {
                    "name": self._key(project, path.name),
                    "project": workspace.name_of(project),
                    "id": parse_completed(path.name)[0],
                    "status": status,
                    "started": res.get("started", ""),
                    "message": res.get("message", ""),
                    "campaign": res.get("campaign", ""),
                    "added_by": res.get("added_by", ""),
                    "simulation_only": bool(res.get("simulation_only")),
                    "loop": _loop_tag(res.get("loop") or {}),
                    "loop_id": str((res.get("loop") or {}).get("id") or ""),
                }
            )
        # A study's folder is in completed/ from its start: until it ends,
        # it is shown as running, not among the completed.
        running = [c for c in completed if c["status"] in (st.RUNNING, st.COMMITTING)]
        completed = [c for c in completed if c not in running]
        names = {c["name"] for c in completed} | {c["id"] for c in completed}
        if (
            alive
            and runner.current
            and not running
            and runner.current.split(" ·")[0] not in names
        ):
            # Taken from the queue, its folder not made yet (the chip is
            # being built): say so, rather than "nothing is running".
            running.append(
                {
                    "name": runner.current,
                    "project": "",
                    "id": runner.current.rsplit("/", 1)[-1],
                    "status": "starting",
                    "started": "",
                    "message": "starting",
                    "campaign": "",
                    "added_by": "",
                }
            )
        problems = []
        for name, project in workspace.projects.items():
            for problem in getattr(project.backend, "catalog_problems", []) or []:
                problems.append(problem if workspace.single else f"{name}: {problem}")
        catalog_rows = []
        for name, catalog in catalogs.items():
            prefix = "" if workspace.single else f"{name} / "
            catalog_rows += [
                {
                    "kind": "task",
                    "key": workspace.key(name, t.key),
                    "label": prefix + t.label,
                    "minutes": t.minutes,
                    "subject": t.subject,
                    "template": t.template,
                    "blanks": list(t.blanks),
                    "inputs": {k: list(v) for k, v in t.inputs.items()},
                }
                for t in catalog.tasks
            ]
        for name, catalog in catalogs.items():
            prefix = "" if workspace.single else f"{name} / "
            catalog_rows += [
                {
                    "kind": "sequence",
                    "key": workspace.key(name, c.key),
                    "label": prefix + c.label,
                    "count": len(c.entries),
                    "loop": bool(c.loop),
                    # The file, or "" for one built in the adapter's code.
                    "source": (
                        _relative(workspace.projects[name], c.source)
                        if c.source
                        else ""
                    ),
                }
                for c in catalog.sequences
            ]
        self._drawing_ahead()
        return {
            "multi": not workspace.single,
            # The project picker: the name keys use, the folder relative
            # to its repository, and the full path on hover.
            "projects": [
                {
                    "value": name,
                    "label": repo_label(p.out.parent),
                    "title": str(p.out.parent.resolve()),
                }
                for name, p in workspace.projects.items()
            ],
            "connected": self.connected(),
            "catalog_problems": problems,
            "words": {
                k: getattr(words, k)
                for k in ("task", "sequence", "subject", "store", "live")
            },
            "rows": rows,
            "held": held,
            "running": running,
            "completed": completed,
            "runner": {
                "status": (
                    runner.status
                    if alive or runner.status != st.BUSY
                    else "stopped unexpectedly"
                ),
                "alive": alive,
                "current": runner.current,
                "message": runner.message,
                "finished": runner.finished,
                "stop_requested": alive and st.stop_requested(out),
                "elsewhere": elsewhere,
            },
            "catalog": catalog_rows,
            "subjects": {
                name: [{"key": s.key, "label": s.label} for s in catalog.subjects]
                for name, catalog in catalogs.items()
            },
            "loops": self.loops(),
            # How many there are in all: the list shows the latest.
            "completed_total": sum(
                len(p.queue.completed()) for p in workspace.projects.values()
            )
            - sum(1 for r in running if r["status"] != "starting"),
            "campaigns": self.campaigns(),
            "code": {"rev": self._code_rev, "note": self._code_note},
        }

    # -- loops -----------------------------------------------------------

    def loops(self) -> list[dict[str, Any]]:
        """Every loop, running ones first, newest first, as its row shows it."""
        from ..engine import loop as lp

        rows = []
        for name, project in self.workspace.projects.items():
            for state in lp.all_loops(project):
                row = _loop_row(self.workspace.key(name, state["id"]), state)
                # Its studies that have run, newest first, to list under it.
                done = []
                for one in state.get("history") or []:
                    for entry, folders in (one.get("runs") or {}).items():
                        for folder in folders:
                            done.append(
                                {
                                    "name": self.workspace.key(name, folder),
                                    "label": f"round {one.get('round')}: {entry}",
                                    "verdict": (
                                        one.get("verdict", "")
                                        if entry
                                        == (state.get("spec") or {})
                                        .get("until", {})
                                        .get("after")
                                        else ""
                                    ),
                                }
                            )
                row["studies"] = list(reversed(done))
                row["held"] = {
                    entry["name"]: describe(lease)
                    for entry in (state.get("spec") or {}).get("entries") or []
                    if (
                        lease := lp.entry_lease(
                            project, {"id": state["id"], "entry": entry["name"]}
                        )
                    )
                }
                row["chain"] = {**_loop_chain(project, state), "key": row["key"]}
                rows.append(row)
        return sorted(rows, key=lambda r: (r["active"], r["created"]), reverse=True)

    def _loop(self, key: str):
        from ..engine import loop as lp

        project, loop_id = self.workspace.locate(key)
        try:
            return project, loop_id, lp.load(project, loop_id)
        except lp.LoopError as exc:
            raise GuiError(str(exc)) from exc

    def loop_view(self, key: str) -> dict[str, Any]:
        """A loop for the editor pane: its row, every round, and its
        values that Edit may change (as YAML)."""
        project, _, state = self._loop(key)
        editable = _loop_editable(state)
        return {
            **_loop_row(key, state),
            "chain": {**_loop_chain(project, state), "key": key},
            "studies": [
                folder
                for one in state.get("history") or []
                for folders in (one.get("runs") or {}).values()
                for folder in folders
            ],
            "rounds": _loop_rounds(state),
            "edit_yaml": yaml.safe_dump(
                editable, sort_keys=False, width=100, allow_unicode=True
            ),
            "spec_yaml": yaml.safe_dump(
                state["spec"], sort_keys=False, width=100, allow_unicode=True
            ),
        }

    def loop_entry_view(self, key: str) -> dict[str, Any]:
        """A study of a loop (``L01::sweep``) to edit for the next rounds:
        its settings, analysis and files (the loop's own copy, else what
        its latest run was queued with, else the template)."""
        from ..engine import loop as lp

        loop_key, _, name = key.rpartition("::")
        project, loop_id, state = self._loop(loop_key)
        try:
            entry = lp._entry(state, name)  # pylint: disable=protected-access
            files, source = lp.entry_files(project, loop_id, name)
        except lp.LoopError as exc:
            raise GuiError(str(exc)) from exc
        current = state.get("current") or ""
        queued = (
            current
            if current
            and state["spec"]["entries"][state.get("index", 0)]["name"] == name
            and project.pending_state(current) == "queued"
            else ""
        )
        return {
            "key": key,
            "loop_key": loop_key,
            "loop_id": loop_id,
            "name": name,
            "task": entry["task"],
            "settings": flow(entry.get("settings")),
            "analysis": flow(entry.get("analysis")),
            "analysis_choices": _analysis_choices(project, state.get("campaign") or ""),
            "files": files,
            "forms": {name: entry_data(name, text) for name, text in files.items()},
            "source": source,
            "queued": queued,
        }

    def loop_entry_save(
        self,
        key: str,
        settings: str,
        analysis: str,
        files: dict[str, str],
        drawn: dict | None = None,
    ) -> str:
        """Save a loop study's settings, analysis and files for the next
        rounds: only what differs from ``drawn`` (the three as the page
        showed them; as they are now when not given), and only when no one
        else changed the same meanwhile."""
        from ..engine import loop as lp

        now = self.loop_entry_view(key)
        before = {**now, **(drawn or {})}
        project, loop_id, _ = self._loop(now["loop_key"])
        name = now["name"]
        said = []
        changes: dict[str, Any] = {}
        try:
            if (settings or "") != before["settings"]:
                changes["settings"] = _mapping(settings, f"{name}'s settings")
            if (analysis or "") != before["analysis"]:
                changes["analysis"] = _mapping(analysis, f"{name}'s analysis")
        except ValueError as exc:
            raise GuiError(str(exc)) from exc
        # By what they hold: files made of the template are made again
        # here, with another time in their comments.
        was = before["files"] or {}
        changed = {k: v for k, v in files.items() if _entry_differs(k, v, was.get(k))}
        _refuse_overtaken(
            [k for k in changes if now[k] != before[k]]
            + [k for k in changed if _entry_differs(k, now["files"][k], was.get(k))]
        )
        try:
            if changes:
                said.append(lp.edit(project, loop_id, {"entries": {name: changes}}))
            if changed:
                said.append(lp.set_entry_files(project, loop_id, name, changed))
            if changes or changed:
                # The queued study was made before: made again with these.
                remade = lp.remake_queued(project, loop_id, name, self.workspace)
                if remade:
                    said.append(f"{remade} made again with them")
                    folder = project.queue.folder(remade)
                    if folder.is_dir() and (bad := project.problems(remade, deep=True)):
                        said.append(f"it cannot run yet: {'; '.join(bad[:2])}")
        except (lp.LoopError, QueueError) as exc:
            raise GuiError(str(exc)) from exc
        return "; ".join(said) or "nothing changed"

    @staticmethod
    def loop_entry_file(
        name: str,
        text: str,
        edits: dict | None = None,
        path: list | None = None,
        op: str = "",
    ) -> str:
        """A file of a loop's study in Edit for next rounds with its
        form's edits written in, and an item duplicated, switched or
        removed (``op`` at ``path``); its text as it was when that
        changes nothing."""
        try:
            before = _parse(name, text or "")
            data = forms.apply(before, edits or {})
            if op:
                data = forms.operate(data, tuple(path or ()), op)
        except forms.FormError as exc:
            raise GuiError(f"{name}: {exc}") from exc
        except (ValueError, yaml.YAMLError) as exc:
            raise GuiError(f"{name} does not read: {exc}") from exc
        return text if data == before else _render(name, data, text)

    def _keep_entry_edit(self, selected: dict, tab: str) -> str:
        """A loop study open in Edit for next rounds holds its lease (the
        runner holds that study meanwhile), renewed every poll; any other
        view lets it go. Returns, once, who else is editing it."""
        from ..engine import loop as lp

        edits = self.__dict__.setdefault("_entry_edits", {})
        key = selected.get("key") if selected.get("kind") == "loopentry" else ""
        held = edits.get(tab)
        if held and held[0] != key:
            release_lease(held[1], self._holder(tab))
            edits.pop(tab, None)
        if not key:
            return ""
        loop_key, _, name = key.rpartition("::")
        try:
            project, loop_id = self.workspace.locate(loop_key)
            folder = lp.entry_folder(project, loop_id, name)
            folder.mkdir(parents=True, exist_ok=True)
            take_lease(folder, GUI_EDITOR, holder=self._holder(tab))
            edits[tab] = (key, folder)
        except LeaseHeld as exc:
            # Their lease holds the study too; a save refuses what they changed.
            if self._lost_lease.get(tab) == key:
                return ""
            self._lost_lease[tab] = key
            return f"{key} is also being edited by {_who(exc.lease)}"
        except (st.LockHeld, OSError, QueueError):
            return ""  # tried again at the next poll
        self._lost_lease.pop(tab, None)
        return ""

    def loop_act(self, key: str, action: str) -> str:
        """A loop's button (``engine/loop.py`` ``act``)."""
        from ..engine import loop as lp

        project, loop_id, _ = self._loop(key)
        try:
            return lp.act(project, loop_id, action, self.workspace)
        except lp.LoopError as exc:
            raise GuiError(str(exc)) from exc

    def loop_edit(self, key: str, text: str, drawn: str = "") -> str:
        """Edit a loop's values from the YAML the editor shows: with
        ``drawn`` (the YAML it was drawn with), what differs from it, and
        only when no one else changed the same meanwhile."""
        from ..engine import loop as lp

        project, loop_id, state = self._loop(key)
        try:
            changes = yaml.safe_load(text or "") or {}
        except yaml.YAMLError as exc:
            raise GuiError(f"not valid YAML: {exc}") from exc
        if not isinstance(changes, dict):
            raise GuiError("the changes must be a mapping")
        if drawn:
            changes = _loop_changes(
                changes, yaml.safe_load(drawn), _loop_editable(state)
            )
            if not changes:
                return "nothing changed"
        try:
            return lp.edit(project, loop_id, changes)
        except lp.LoopError as exc:
            raise GuiError(str(exc)) from exc

    # -- code changes ----------------------------------------------------

    def _check_code(self) -> None:
        """Reload a project whose code changed since the last poll (the
        catalog, the design the pictures and checks use), and say so."""
        for name, project in self.workspace.projects.items():
            try:
                now = code_hashes(project)
            except OSError:
                continue
            before = self._code_seen.get(name)
            self._code_seen[name] = now
            if before is None or before == now:
                continue
            hook = getattr(project.backend, "reload", None)
            files = ", ".join(changed_files(before, now))
            try:
                if hook is not None:
                    hook()
            except Exception as exc:  # noqa: BLE001 -- shown; tried again
                # once the files change again, not every poll.
                self._code_note = (
                    f"{files} changed but does not load "
                    f"({type(exc).__name__}: {exc})"
                )
                self._code_rev += 1
                continue
            self._forget()
            self._code_rev += 1
            self._code_note = (
                f"{files} changed: reloaded at {time.strftime('%H:%M:%S')}"
                + ("" if self.workspace.single else f" ({name})")
            )

    def decide_code(self, key: str, choice: str) -> str:
        """Continue or restart the study sequence of a study held for a
        code change. Returns what happened."""
        project, local = self._study(key)
        try:
            job = load_job(project.queue.folder(local), project.words)
        except JobError as exc:
            raise GuiError("; ".join(exc.problems)) from exc
        sequence = sequence_of(job)
        if not sequence or choice not in (CONTINUE, RESTART):
            raise GuiError("nothing to decide for this study")
        try:
            made = decide(project, sequence, choice, self.workspace)
        except QueueError as exc:
            raise GuiError(str(exc)) from exc
        self._forget()
        if not made:
            return went_on(project, sequence)
        self.workspace.added(project, made)
        new = project.job(made[0]).sequence.get("id")
        left = not_repointed(project, sequence)
        return (
            f"{sequence} restarts as {new} ({len(made)} studies, at the end of "
            f"the queue); the rest of {sequence} is on hold"
            + (
                f". Still waiting for {sequence}'s studies (being edited then): "
                f"{', '.join(left)}; change what they wait for to {new}'s"
                if left
                else ""
            )
        )

    # -- campaigns -------------------------------------------------------

    def campaigns(self) -> list[dict]:
        """Every campaign of every open project, parents first. Read
        again only when a file under campaigns/ changes."""
        sig = tuple(
            (name, _campaigns_signature(project.root))
            for name, project in self.workspace.projects.items()
        )
        if self._campaigns is not None and self._campaigns[0] == sig:
            return [dict(c) for c in self._campaigns[1]]
        out = []
        for name, project in self.workspace.projects.items():
            try:
                found = project.campaigns()
            except Exception:  # noqa: BLE001 -- the card says none
                continue
            for item in found:
                out.append(
                    {
                        "project": name,
                        "key": item.key,
                        "title": item.title,
                        "depth": item.depth,
                    }
                )
        self._campaigns = (sig, out)
        return [dict(c) for c in out]

    def _project_for(self, project: str = ""):
        workspace = self.workspace
        if project:
            if project not in workspace.projects:
                raise GuiError(f"no project {project!r}")
            return workspace.projects[project]
        if not workspace.single:
            raise GuiError("pick the project")
        return next(iter(workspace.projects.values()))

    def new_campaign(
        self, key: str, question: str = "", own_store: bool = True, project: str = ""
    ) -> str:
        """Make a campaign (a sub-campaign when ``key`` has a ``/``)."""
        target = self._project_for(project)
        try:
            folder = target.new_campaign(key, question, own_store)
        except QueueError as exc:
            raise GuiError(str(exc)) from exc
        store = (
            "with its own copy of the design variables"
            if own_store
            else "sharing its parent's design variables"
        )
        return f"made campaign {key.strip()} {store}: {_relative(target, folder)}"

    def promote(self, key: str, project: str = "") -> str:
        """Write a campaign's changed values one level up."""
        target = self._project_for(project)
        try:
            changed = target.promote(key)
        except QueueError as exc:
            raise GuiError(str(exc)) from exc
        # The file it went to, not "campaign X": a campaign sharing its
        # parent's store passes the values straight through.
        where = _relative(target, target.campaign_store(key.rpartition("/")[0]))
        if not changed:
            return f"nothing to promote: {where} has the same values"
        self._forget()
        return f"promoted to {where}: " + ", ".join(sorted(changed))

    def set_value(
        self, key: str, name: str, value: str, why: str, project: str = ""
    ) -> str:
        """Write one design value into campaign ``key``'s store (the
        project's for ""), recorded with who and why (``campaign set``)."""
        target = self._project_for(project)
        if not name.strip() or not value.strip():
            raise GuiError("give the design variable and its value")
        if not why.strip():
            raise GuiError("say why: it goes in the record")
        try:
            changed = target.set_values(
                key, {name.strip(): value.strip()}, why=why.strip(), by=GUI_EDITOR
            )
        except QueueError as exc:
            raise GuiError(str(exc)) from exc
        self._forget()
        if not changed:
            return f"nothing changed: {name} is {value} already"
        value = changed.get(name.strip(), value)  # in the store's unit
        whose = "the project" if self.workspace.single else project
        return (
            f"set {name} = {value} in campaign {key}"
            if key
            else f"set {name} = {value} in {whose}'s design variables"
        )

    def convergence_png(self, kind: str, key: str) -> str | None:
        """A completed study's ``convergence.png``, base64; None when it
        is not a completed study or has no such picture (a fake-backend
        study, or one that failed before its first iteration)."""
        if kind != "completed":
            return None
        try:
            project, local = self._study(key)
        except GuiError:
            return None
        path = project.queue.completed_dir / local / "convergence.png"
        try:
            return base64.b64encode(path.read_bytes()).decode("ascii")
        except OSError:
            return None

    def _study_folder(self, kind: str, key: str) -> tuple[Any, Path]:
        """The project and the folder of a queued, held or completed study."""
        project, local = self._study(key)
        if kind in ("queue", "hold"):
            folder = project.queue.folder(local)
        else:
            folder = project.queue.completed_dir / local
        if not folder.is_dir():
            raise GuiError(f"{key} is no longer there")
        return project, folder

    def open_folder(self, kind: str, key: str) -> Path:
        """Open a study's folder in the file browser of the machine the
        GUI runs on (Explorer on Windows)."""
        _, folder = self._study_folder(kind, key)
        try:
            open_in_file_browser(folder)
        except OSError as exc:
            raise GuiError(f"could not open {folder}: {exc}") from exc
        return folder

    def details(self, kind: str, key: str) -> dict[str, Any]:
        """One study's files and record, for the details pane.

        Args:
            kind: ``queue`` or ``hold`` (a study's id) or ``completed``
                (a folder).
            key: The id or the folder name.
        """
        project, folder = self._study_folder(kind, key)
        local = self._study(key)[1]
        specs = project.backend.files()
        campaign = _campaign_of(project, folder)
        files = []
        for spec in specs:
            path = folder / spec.name
            text = path.read_text(encoding="utf-8") if path.exists() else None
            try:
                data = _parse(spec.name, text) if text is not None else None
                problem = ""
            except (ValueError, yaml.YAMLError) as exc:
                data, problem = None, f"{spec.name} does not read: {exc}"
            files.append(
                {
                    "name": spec.name,
                    "label": spec.label,
                    "about": spec.about,
                    "optional": spec.optional,
                    "text": text,
                    "data": data,
                    "problem": problem,
                    "project": (
                        _project_values(project, spec.name, campaign)
                        if spec.optional and kind in ("queue", "hold")
                        else None
                    ),
                    "sources": (
                        _value_sources(project, spec.name, campaign)
                        if spec.optional
                        else {}
                    ),
                    "addable": (
                        _addable(project, spec.name)
                        if kind in ("queue", "hold")
                        else {}
                    ),
                    "choices": (
                        _field_choices(project, spec.name, data)
                        if kind in ("queue", "hold")
                        else {}
                    ),
                    "studies": (
                        _studies(project, spec.name, data)
                        if kind in ("queue", "hold")
                        else []
                    ),
                    "target_templates": (
                        _target_templates(project)
                        if kind in ("queue", "hold")
                        and isinstance(data, dict)
                        and isinstance(data.get("targets"), list)
                        else None
                    ),
                }
            )
        job_text = (
            job_file(folder).read_text(encoding="utf-8")
            if job_file(folder).exists()
            else ""
        )
        try:
            job = (
                parse_job(yaml.safe_load(job_text) or {}, project.words)
                if job_text
                else None
            )
        except JobError:
            job = None
        raw = job.to_raw(project.words) if job else {}
        result = st.result_of(folder) if kind == "completed" else {}
        return {
            "kind": kind,
            "key": key,
            "folder": str(folder),
            "job": raw,
            "files": files,
            "result": result,
            "code": _code_of(project, folder, result),
            "points": _points_of(folder) if kind == "completed" else [],
            "settings_keys": sorted(project.backend.settings_keys()),
            "optimization": project.words.optimization,
            "check_names": sorted(project.backend.check_names()),
            "checks_off": _checks_off(project, job.settings if job else {}),
            "sweep_variables": (
                _sweep_variables(project, folder, campaign)
                if kind in ("queue", "hold")
                else {}
            ),
            "campaigns": _campaign_keys(project),
            "analysis_choices": (
                _analysis_choices(project, campaign)
                if kind in ("queue", "hold")
                else {}
            ),
            "waitable": (
                self._waitable(project, local, job)
                if job and kind in ("queue", "hold")
                else []
            ),
        }

    def _waitable(self, project, local: str, job) -> list[dict[str, str]]:
        """What a study can wait for, as options: the project's other
        studies queued or on hold and its loops that have not ended (not
        those that wait for it: neither would start), and what it waits
        for now."""
        project = getattr(project, "_project", project)
        own = str((job.loop or {}).get("id") or "")
        others: dict[str, tuple[str, list]] = {}
        loop_of: dict[str, str] = {}
        for where, queue in (("queued", project.queue), ("on hold", project.hold)):
            for one in queue.ids():
                needs: list = []
                try:
                    other = load_job(queue.folder(one), project.words)
                    needs = other.needs
                    loop_of[one] = str((other.loop or {}).get("id") or "")
                except (JobError, OSError):
                    pass
                others[one] = (where, needs)
        # A loop waits for what its study waits for.
        after, grown = {local, own} - {""}, True
        while grown:
            more = {k for k, (_, n) in others.items() if set(n) & after}
            more |= {loop_of.get(k, "") for k in more | after}
            more -= after | {""}
            after |= more
            grown = bool(more)
        said = {k: where for k, (where, _) in others.items() if k not in after}
        for row in self.loops():
            owner, loop_id = self.workspace.locate(row["key"])
            if owner is project and row["active"] and loop_id not in after:
                said[loop_id] = f"loop {row['label']}"
        for need in job.needs:
            said.setdefault(need, project.need_state(need))
        return [{"label": f"{k} ({v})", "value": k} for k, v in said.items()]

    def file_spec(self, job_id: str, name: str) -> dict[str, Any]:
        """One queued study file as the details pane draws it."""
        data = self.details("queue", job_id)
        spec = next((f for f in data["files"] if f["name"] == name), None)
        if spec is None:
            raise GuiError(f"{name} is not a file of this study")
        return spec

    def log_tail(self, lines: int = 80) -> str:
        """The last lines of the runner's log."""
        path = self.workspace.state_dir / st.LOG_FILE
        if not path.exists():
            return ""
        # The end of the file only: the page asks every two seconds, and
        # the log of a long queue is large.
        with open(path, "rb") as handle:
            size = handle.seek(0, os.SEEK_END)
            start = max(0, size - _LOG_TAIL_BYTES)
            handle.seek(start)
            text = handle.read().decode("utf-8", errors="replace")
        text = text.replace("\r\n", "\n")
        rows = text.splitlines(keepends=True)
        if start and rows:
            rows = rows[1:]  # cut somewhere inside a line
        return "".join(rows[-lines:])

    def describe(self, key: str) -> dict[str, Any]:
        """What a queued study would hand its solver. Rebuilds objects."""
        project, job_id = self._study(key)
        folder = project.queue.folder(job_id)
        return project.backend.describe(folder, project.job(job_id))

    # -- queue edits -----------------------------------------------------

    def add(
        self,
        kind: str,
        key: str,
        campaign: str = "",
        why: str = "",
        simulation_only: bool = False,
        needs: list[str] | None = None,
    ) -> str:
        """Queue one study, or every study of a study sequence (in
        ``campaign`` when given), with why it is queued; a study may be
        simulation only (every target off). ``needs``: studies and loops
        of the project that it, or all of the sequence, waits for."""
        needs = [n for n in needs or [] if n]
        try:
            project, local = self.workspace.locate_task(key)
            if "::" in campaign:  # the Add bar's picker, several projects
                owner, _, campaign = campaign.rpartition("::")
                if owner != self.workspace.name_of(project):
                    raise GuiError(
                        f"campaign {campaign!r} is in {owner}, not in "
                        f"{self.workspace.name_of(project)}"
                    )
            if kind == "task":
                job_id = project.add(
                    local,
                    campaign=campaign,
                    why=why,
                    simulation_only=simulation_only,
                    needs=needs,
                )
                keys = self.workspace.added(project, [job_id])
                self._draw_ahead(project, [job_id])
                return f"queued {keys[0]}" + _warned(project, [job_id])
            spec = project.backend.catalog().sequence(local)
            if spec is None:
                raise GuiError(f"no {project.words.sequence} {key!r}")
            if campaign:
                spec = replace(spec, campaign=campaign)
            if simulation_only:
                raise GuiError(
                    "simulation only is for one study; a sequence's entries "
                    "say it themselves (simulation_only: true)"
                )
            if spec.loop:
                loop_id = project.add_loop(
                    spec, why=why, workspace=self.workspace, needs=needs
                )
                return f"started loop {loop_id}: {spec.label}"
            ids = project.add_sequence(spec, why=why, needs=needs)
            self.workspace.added(project, ids)
            self._draw_ahead(project, ids)
            return (
                f"queued {len(ids)} from {key} ({ids[0].split('-', 1)[0]})"
                + _warned(project, ids)
            )
        except QueueError as exc:
            raise GuiError(str(exc)) from exc

    def reorder(self, order: list[str]) -> None:
        """Put the queue in ``order`` (drag and drop)."""
        try:
            self.workspace.save_order([str(i) for i in order])
        except QueueError as exc:
            raise GuiError(str(exc)) from exc

    def move(self, job_id: str, delta: int) -> None:
        """Move a queued study up (-1) or down (+1)."""
        try:
            with st.order_guard():  # read and written under one lock
                ids = self.workspace.ids()
                if job_id not in ids:
                    raise GuiError(f"{job_id} is no longer queued")
                j = ids.index(job_id) + delta
                if not 0 <= j < len(ids):
                    raise GuiError("already at the end")
                self.workspace.move(job_id, to=j + 1)
        except QueueError as exc:
            raise GuiError(str(exc)) from exc

    def remove(self, job_id: str, tab: str = "") -> str:
        """Take a study out of the queue or off hold (moved to
        out/removed/), asked from browser tab ``tab``: refused while
        anyone else -- another tab too -- edits it."""
        try:
            if _split_hold(job_id) is not None:
                project, local = self._study(job_id)
            else:
                project, local = self.workspace.locate(job_id)
            folder = project.queue.folder(local)
            with lease_guard():  # no one starts editing it meanwhile
                check_free(folder, self._holder(tab))
                project.queue.remove(local)  # kept in out/removed/
        except LeaseHeld as exc:
            raise GuiError(
                f"{job_id} is being edited by {_who(exc.lease)}: it stays "
                f"until they are done"
            ) from exc
        except (QueueError, st.LockHeld, OSError) as exc:
            raise GuiError(str(exc)) from exc
        with self._edit_lock:
            self._edit_gone(job_id)
        return f"removed {job_id}"

    def save_as_template(self, kind: str, key: str, name: str) -> str:
        """Write a queued or completed study's MiniStudy as a template
        (and its new opt targets into the project), which then appears
        in the Add menu."""
        project, local = self._study(key)
        saver = getattr(project.backend, "save_template", None)
        if saver is None:
            raise GuiError("this backend has no templates")
        folder = (
            project.queue.folder(local)
            if kind in ("queue", "hold")
            else project.queue.completed_dir / local
        )
        try:
            job = parse_job(
                yaml.safe_load(job_file(folder).read_text("utf-8")),
                project.words,
            )
            paths = saver(folder, job, (name or "").strip())
        except Exception as exc:  # noqa: BLE001 -- shown to the user
            raise GuiError(f"not saved: {exc}") from exc
        self._forget()
        root = project.out.parent
        shown = ", ".join(p.relative_to(root).as_posix() for p in paths)
        return f"saved {shown}; it is in the Add menu"

    def park(self, job_id: str, tab: str = "") -> str:
        """Put a queued study on hold: out of the run order. ``tab`` as
        for ``remove``."""
        try:
            project, local = self.workspace.locate(job_id)
            project.park(local, holder=self._holder(tab))
        except (QueueError, st.LockHeld, OSError) as exc:
            raise GuiError(_said(exc)) from exc
        with self._edit_lock:  # its lease was dropped as it moved
            self._edit_gone(job_id)
        self._forget(job_id)
        return f"{job_id} is on hold; the runner skips it until it is queued again"

    def hold_key_of(self, key: str) -> str:
        """The key a queued study (``key``) has once on hold."""
        head, _, local = str(key).rpartition("/")
        return f"{head}/{HOLD_MARK}/{local}" if head else f"{HOLD_MARK}/{local}"

    def unpark(self, key: str, tab: str = "") -> str:
        """Move a study on hold to the end of the queue. ``tab`` as for
        ``remove``."""
        if _split_hold(key) is None:
            raise GuiError(f"{key} is not on hold")
        scoped, local = self._study(key)
        project = scoped._project  # pylint: disable=protected-access
        try:
            project.unpark(local, holder=self._holder(tab))
        except (QueueError, st.LockHeld, OSError) as exc:
            raise GuiError(_said(exc)) from exc
        with self._edit_lock:
            self._edit_gone(key)
        self._forget(key)
        queued = self.workspace.added(project, [local])[0]
        return f"queued {queued}" + _warned(project, [local])

    def save_job(self, job_id: str, fields: dict[str, Any]) -> str:
        """Change ``job.yaml`` fields of a queued study."""
        project, local = self._study(job_id)
        folder = project.queue.folder(local)
        try:
            job = load_job(folder, project.words)
        except JobError as exc:
            raise GuiError("; ".join(exc.problems)) from exc
        raw = job.to_raw(project.words)
        raw.update({k: v for k, v in fields.items() if k != "analysis"})
        if "analysis" in fields:
            raw.update(self._analysis_saved(project, folder, raw, fields["analysis"]))
        if not raw.get("campaign"):
            raw.pop("campaign", None)
        elif raw["campaign"] != job.campaign:
            bad = campaign_problems(project.root, raw["campaign"])
            if bad:
                raise GuiError("not saved: " + bad[0])
        try:
            parse_job(raw, project.words, folder_id=local)
        except JobError as exc:
            raise GuiError("not saved: " + "; ".join(exc.problems)) from exc
        self._write(job_id, JOB_FILE, dump_yaml(raw))
        if self._taken(job_id):
            return "saved; " + TAKEN
        problems = project.problems(local)
        return "saved" + (f"; it cannot run yet: {problems[0]}" if problems else "")

    @staticmethod
    def _analysis_saved(project, folder: Path, raw: dict, text) -> dict[str, Any]:
        """A study's ``analysis`` as typed, with the outputs it then
        declares; {} when it is what the study has.

        Raises:
            GuiError: For one that does not read or cannot be declared.
        """
        try:
            analysis = _mapping(text, "analysis") if isinstance(text, str) else text
        except ValueError as exc:
            raise GuiError(f"not saved: {exc}") from exc
        analysis = dict(analysis or {})
        if analysis == numbers(dict(raw.get("analysis") or {})):
            return {}
        project = getattr(project, "_project", project)
        missing = [
            arg["name"]
            for one in _analysis_choices(project)["analyses"]
            if one["function"] == (analysis.get("function") or "")
            for arg in one["args"]
            if arg["required"] and arg["name"] not in (analysis.get("args") or {})
        ]
        if missing:
            raise GuiError(f"not saved: the analysis needs {', '.join(missing)}")
        files = {
            f.name: (folder / f.name).read_text("utf-8")
            for f in project.backend.files()
            if (folder / f.name).is_file()
        }
        try:
            declared = project._declared(  # pylint: disable=protected-access
                raw.get(project.words.task) or raw.get("task") or "",
                analysis or None,
                raw.get("settings") or {},
                raw.get("campaign") or "",
                files,
            )
        except QueueError as exc:
            raise GuiError(f"not saved: {exc}") from exc
        return {"analysis": analysis, "declared_outputs": declared}

    def save_file(self, job_id: str, name: str, text: str) -> str:
        """Replace one of a queued study's files.

        Text that does not parse is refused; anything that parses is
        written and then checked (objects rebuilt), the result reported.
        """
        project, _ = self._study(job_id)
        names = {spec.name for spec in project.backend.files()}
        if name not in names:
            raise GuiError(f"{name} is not a file of this study")
        try:
            if name.endswith(".json"):
                json.loads(text)
            else:
                yaml.safe_load(text)
        except (json.JSONDecodeError, yaml.YAMLError) as exc:
            raise GuiError(f"not saved, {name} does not parse: {exc}") from exc
        self._write(job_id, name, text)
        if self._taken(job_id):
            return f"saved {name}; " + TAKEN
        problems = self._deep_check(job_id)
        return f"saved {name}" + (
            f"; it cannot run yet: {'; '.join(problems[:2])}"
            if problems
            else "; it checks out"
        )

    def save_form(
        self,
        key: str,
        name: str,
        edits: dict | None = None,
        overrides: dict | None = None,
    ) -> str:
        """Write a form's edits into one of a queued study's files.

        Args:
            key: The study.
            name: The file.
            edits: ``{forms.key(path): input}`` for a structured file.
            overrides: ``{name: (set here, input)}`` for an optional
                file drawn as overrides of the project's values; none
                set deletes the file, so all of it comes from the
                project.
        """
        project, local = self._study(key)
        path = project.queue.folder(local) / name
        old = path.read_text(encoding="utf-8") if path.exists() else None
        try:
            if overrides is not None:
                data = forms.apply_overrides(
                    _project_values(
                        project,
                        name,
                        _campaign_of(project, project.queue.folder(local)),
                    )
                    or {},
                    overrides,
                )
                if not data:
                    if old is not None:
                        self.delete_optional(key, name)
                    return (
                        f"{name}: nothing set here, so every value comes "
                        f"from the project"
                    )
            else:
                data = forms.apply(_parse(name, old or ""), edits or {})
        except forms.FormError as exc:
            raise GuiError(f"not saved: {exc}") from exc
        return self.save_file(key, name, _render(name, data, old))

    def form_op(
        self,
        key: str,
        name: str,
        path: list | tuple,
        op: str,
        edits: dict | None = None,
    ) -> str:
        """Duplicate, remove or switch off one list item of a file (an
        opt target, a nested study), keeping the form's other edits."""
        project, local = self._study(key)
        file = project.queue.folder(local) / name
        if not file.exists():
            raise GuiError(f"{name} is not in this study")
        old = file.read_text(encoding="utf-8")
        try:
            data = forms.apply(_parse(name, old), edits or {})
            data = forms.operate(data, tuple(path), op)
        except forms.FormError as exc:
            raise GuiError(f"not saved: {exc}") from exc
        done = {
            "remove": "removed",
            "duplicate": "duplicated",
            "toggle": "switched",
        }[op]
        return f"{done}; " + self.save_file(key, name, _render(name, data, old))

    def form_add(
        self,
        key: str,
        name: str,
        path: list | tuple,
        choice: str,
        edits: dict | None = None,
    ) -> str:
        """Add a new, blank item (``backend.make_item``) to a list of one
        of a study's files, keeping the form's other edits."""
        project, local = self._study(key)
        maker = getattr(project.backend, "make_item", None)
        if maker is None:
            raise GuiError("this backend cannot add items")
        if not choice:
            raise GuiError("pick what to add first")
        file = project.queue.folder(local) / name
        old = file.read_text(encoding="utf-8")
        try:
            item = maker(name, choice)
            data = forms.apply(_parse(name, old), edits or {})
            data = forms.add_item(data, tuple(path), item)
        except forms.FormError as exc:
            raise GuiError(f"not added: {exc}") from exc
        except Exception as exc:  # noqa: BLE001 -- shown to the user
            raise GuiError(f"not added: {type(exc).__name__}: {exc}") from exc
        return "added; fill it in. " + self.save_file(
            key, name, _render(name, data, old)
        )

    def load_targets(
        self,
        key: str,
        name: str,
        template: str,
        edits: dict | None = None,
    ) -> str:
        """Append one of the project's opt targets, by name, to a
        study's."""
        project, local = self._study(key)
        loader = getattr(project.backend, "template_targets", None)
        if loader is None:
            raise GuiError("this project keeps no opt targets of its own")
        if not template:
            raise GuiError("pick an opt target first")
        file = project.queue.folder(local) / name
        old = file.read_text(encoding="utf-8")
        try:
            entries = loader(template)
            data = forms.apply(_parse(name, old), edits or {})
            for entry in entries:
                data = forms.add_item(data, ("targets",), entry)
        except forms.FormError as exc:
            raise GuiError(f"not added: {exc}") from exc
        except Exception as exc:  # noqa: BLE001 -- shown to the user
            raise GuiError(f"not added: {exc}") from exc
        return f"added {len(entries)} target(s) from {template}; " + (
            self.save_file(key, name, _render(name, data, old))
        )

    def save_targets_template(
        self,
        key: str,
        name: str,
        template: str,
        edits: dict | None = None,
    ) -> str:
        """Add a study's opt targets (form edits included) to the
        project's: those it does not have yet, as
        ``opt_targets/<template>.yaml``."""
        project, local = self._study(key)
        saver = getattr(project.backend, "save_targets_template", None)
        if saver is None:
            raise GuiError("this project keeps no opt targets of its own")
        if edits:
            self.save_form(key, name, edits=edits)
        try:
            path = saver(project.queue.folder(local), (template or "").strip())
        except Exception as exc:  # noqa: BLE001 -- shown to the user
            raise GuiError(f"not saved: {exc}") from exc
        root = project.out.parent
        return (
            f"saved {path.relative_to(root).as_posix()}; a new study "
            f"takes these when its modes fit, and any study can add them "
            f"from its Opt targets tab"
        )

    def delete_optional(self, job_id: str, name: str) -> None:
        """Delete an optional file, so all of it comes from the project."""
        project, local = self._study(job_id)
        spec = next(
            (s for s in project.backend.files() if s.name == name and s.optional),
            None,
        )
        if spec is None:
            raise GuiError(f"{name} is not an optional file")
        if not project.queue.folder(local).is_dir():
            raise GuiError(
                f"{job_id} is no longer in the queue (it may "
                f"have just started); nothing was deleted"
            )
        self._check_not_overtaken(job_id, project.queue.folder(local))
        try:
            project.queue.delete_file(local, name)
            self._saved(job_id, project.queue.folder(local))
        except QueueError as exc:
            raise GuiError(
                f"{job_id} is no longer in the queue (it may "
                f"have just started); nothing was deleted"
            ) from exc

    def edit_copy(self, folder_name: str) -> str:
        """A copy of a completed study, as it was queued, made on hold
        (to be edited, then queued). Returns its key."""
        project, local = self._loc(folder_name)
        try:
            new_id = project.hold.requeue(
                project.queue.completed_dir / local, project.words
            )
        except QueueError as exc:
            raise GuiError(str(exc)) from exc
        return self._hold_key(project, new_id)

    def requeue(self, folder_name: str) -> str:
        """Queue a completed study again as a fresh copy, as it was
        queued (project values pulled again)."""
        project, local = self._study(folder_name)
        try:
            new_id = project.queue.requeue(
                project.queue.completed_dir / local, project.words
            )
        except QueueError as exc:
            raise GuiError(str(exc)) from exc
        return f"queued {self.workspace.added(project, [new_id])[0]}"

    def reanalyse(self, folder_name: str) -> str:
        """Run a completed study's analysis again, without solving."""
        project, local = self._study(folder_name)
        try:
            analysed = project.reanalyse(project.queue.completed_dir / local)
        except QueueError as exc:
            raise GuiError(str(exc)) from exc
        verdict = "held" if analysed.get("ok") else "did not hold"
        return f"reanalysed {local}: {verdict}; {analysed.get('message', '')}".rstrip(
            "; "
        )

    # -- the editor: templates, study sequences, campaigns ----------------

    def template_view(self, key: str) -> dict[str, Any]:
        """A study template, for the editor: what it is and what it runs."""
        try:
            project, local = self.workspace.locate_task(key)
        except QueueError as exc:
            raise GuiError(str(exc)) from exc
        spec = project.backend.catalog().task(local)
        if spec is None:
            raise GuiError(f"no {project.words.task} {key!r}")
        return {
            "key": key,
            "name": spec.template or key,
            "label": spec.template.replace("_", " ") or spec.label,
            "subject": spec.subject,
            "family": spec.family,
            # The template itself, whichever template input's study was named.
            "summary": (
                spec.summary.removesuffix(f" ({spec.subject})")
                if spec.template
                else spec.summary
            ),
            "campaigns": _campaign_keys(project),
            "editable": hasattr(project.backend, "save_template_page"),
        }

    def template_page(self, key: str) -> dict[str, Any] | None:
        """What a study template holds, its keys kept (the backend's
        ``template_page``); None for a backend that does not say."""
        try:
            project, local = self.workspace.locate_task(key)
        except QueueError as exc:
            raise GuiError(str(exc)) from exc
        hook = getattr(project.backend, "template_page", None)
        if hook is None:
            return None
        try:
            return hook(local)
        except Exception as exc:  # noqa: BLE001 -- shown on the page
            raise GuiError(f"the template does not read: {exc}") from exc

    def template_item(self, key: str, name: str, choice: str) -> dict:
        """A new, blank item (``backend.make_item``) for a template's form."""
        if not choice:
            raise GuiError("pick what to add first")
        project, _ = self.workspace.locate_task(key)
        try:
            backend: Any = project.backend  # only some have these hooks
            return backend.make_item(name, choice)
        except Exception as exc:  # noqa: BLE001 -- shown to the user
            raise GuiError(f"not added: {exc}") from exc

    def save_template_page(self, key: str, edited: dict) -> tuple[str, str]:
        """Write what was edited on a template's page to the project's files
        (the backend's ``save_template_page``). Returns what was written
        and the key of a study the template makes now."""
        try:
            project, local = self.workspace.locate_task(key)
            backend: Any = project.backend  # only some have these hooks
            files, made = backend.save_template_page(
                local, edited, keep=_waiting(project)
            )
        except Exception as exc:  # noqa: BLE001 -- shown to the user
            raise GuiError(f"not saved: {exc}") from exc
        self._forget()
        name = self.workspace.name_of(project)
        return files, key if made == local else self.workspace.key(name, made)

    # -- template inputs: template + input = study -----------------------

    def _misfits(self, project) -> dict[str, str]:
        """``{study: why}`` where the design lacks what a template names
        (the backend's ``misfits``); building the design may take a
        moment. {} when that cannot be told."""
        hook = getattr(project.backend, "misfits", None)
        if hook is None:
            return {}
        try:
            return dict(hook())
        except Exception:  # noqa: BLE001 -- the study's own check says it
            return {}

    def _template(self, key: str):
        """``(project, catalog, spec)`` of study template ``key``; spec is
        None for one that needs no template input."""
        try:
            project, local = self.workspace.locate_task(key)
        except QueueError as exc:
            raise GuiError(str(exc)) from exc
        catalog = project.backend.catalog()
        spec = catalog.task(local)
        return project, catalog, spec if spec and spec.template else None

    def input_choices(self, key: str) -> dict[str, Any] | None:
        """The inputs of study template ``key`` (one of its studies), each
        with its ``key`` and ``options``. One that a template input's name gives
        (``n``, ``branch``; its ``name`` is "") offers the template inputs,
        those that do not fit greyed out, with why. ``write``: whether
        another value can be written; not where the template lists them.
        None for a template without inputs."""
        project, catalog, spec = self._template(key)
        if spec is None:
            return None
        misfits = self._misfits(project)
        named = _named(catalog, spec)
        options, fit = [], []
        for subject in catalog.subjects:
            values = _filled(spec, subject.key, subject.values)
            if outside(spec.inputs, subject.key, values):
                continue
            missing = template_inputs.lacks(spec.blanks, values)
            why = (
                f"no value for {', '.join(missing)}"
                if missing
                else misfits.get(f"{subject.key}.{spec.template}", "")
            )
            shown = str(values.get(named, subject.key))
            options.append(
                template_inputs.option(shown, subject.key, subject.label, why)
            )
            if not why:
                fit.append(subject)
        note = "" if fit else "this template fits none of those listed"
        if named:
            # A value the template lists and no template input has yet.
            for value in spec.inputs.get(named, ()):
                new = self._new_option(project, catalog, spec, str(value))
                if new and new["value"] not in {o["value"] for o in options}:
                    options.append(new)
            return {
                "inputs": [
                    {
                        "name": "",
                        "key": named,
                        "options": options,
                        "value": fit[0].key if len(fit) == 1 else None,
                        "write": not spec.inputs,
                    }
                ],
                "note": note,
            }
        inputs = []
        for name in spec.blanks:
            known = dict.fromkeys(_input_of(s, name) for s in fit)
            listed = list(map(str, spec.inputs.get(name) or known))
            inputs.append(
                {
                    "name": name,
                    "key": name,
                    "options": [{"value": v, "label": v} for v in listed],
                    "value": next(iter(known)) if len(fit) == 1 else None,
                    "write": name not in spec.inputs,
                }
            )
        return {"inputs": inputs, "note": note}

    def written_option(self, key: str, name: str, typed: str) -> dict[str, Any] | None:
        """The option for what was written in a field of the new-study form
        (``campaign``, or ``input:<name>`` of template ``key``); greyed out,
        with why, for a template input the template would not fit."""
        typed = (typed or "").strip()
        if not typed:
            return None
        if name != "input:":
            return {"value": typed, "label": f"{typed}  (new)"}
        project, catalog, spec = self._template(key)
        return self._new_option(project, catalog, spec, typed) if spec else None

    def _new_option(self, project, catalog, spec, typed: str) -> dict | None:
        """The option for a template input not listed yet, by its name or just
        its number; None when one listed has that number."""
        if typed.isdigit() and any(
            s.values.get("n") == int(typed) for s in catalog.subjects
        ):
            return None
        subject = template_inputs.key_of(typed, [s.key for s in catalog.subjects])
        why = self._unfit(project, catalog, spec, subject, {})
        values = _filled(spec, subject, template_inputs.values_from(subject, ""))
        shown = str(values.get(_named(catalog, spec), subject))
        return template_inputs.option(shown, subject, why=why, new=True)

    def _unfit(self, project, catalog, spec, subject: str, values: dict) -> str:
        """Why a template input that is not listed cannot be used with a
        template; "" when it can."""
        if not catalog.subjects_file:
            return "the list is in the project's code, add it there"
        if not re.fullmatch(r"[A-Za-z0-9_\-]+", subject):
            return "use letters, digits, _ and - only"
        own = {**template_inputs.values_from(subject, ""), **values}
        values = _filled(spec, subject, own)
        if not_one := outside(spec.inputs, subject, values):
            return not_one
        missing = template_inputs.lacks(spec.blanks, values)
        if missing:
            return f"no value for {', '.join(missing)}"
        hook = getattr(project.backend, "misfit", None)
        try:
            return hook(spec.key, subject, own) if hook else ""
        except Exception:  # noqa: BLE001 -- the study's own check says it
            return ""

    def study_of(self, key: str, inputs: dict) -> tuple[str, dict | None]:
        """The study to make from study template ``key`` with its inputs
        (``{"": "Q1"}``, or ``{"a": "1", "b": "2"}``), and the template input to
        add to the list for it, as a row of the editor; None when it is
        there.

        Raises:
            GuiError: When an input is missing or does not fit.
        """
        project, catalog, spec = self._template(key)
        if spec is None:
            return key, None
        named = _named(catalog, spec)
        names = [""] if named else list(spec.blanks)
        given = {n: str(inputs.get(n) or "").strip() for n in names}
        missing = [n or named for n in names if not given[n]]
        if missing:
            raise GuiError(f"the template needs a value for {', '.join(missing)}")
        values: dict[str, Any] = {}
        if "" in given:
            same = [s for s in catalog.subjects if s.key == given[""]]
            subject = given[""]
        else:
            same = [
                s
                for s in catalog.subjects
                if all(_input_of(s, n) == v for n, v in given.items())
            ]
            subject = given.get("subject") or template_inputs.key_from(given)
            values = {n: _number(v) for n, v in given.items() if n != "subject"}
            if not same and any(s.key == subject for s in catalog.subjects):
                raise GuiError(f"{subject} is listed with other values")
        if same:
            subject = same[0].key
            study = f"{subject}.{spec.template}"
            filled = _filled(spec, subject, same[0].values)
            lacking = template_inputs.lacks(spec.blanks, filled)
            why = outside(spec.inputs, subject, filled) or (
                f"no value for {', '.join(lacking)}"
                if lacking
                else self._misfits(project).get(study, "")
            )
            row = None
        else:
            study = f"{subject}.{spec.template}"
            why = self._unfit(project, catalog, spec, subject, values)
            row = {
                "name": subject,
                "label": "",
                "values": template_inputs.values_text(subject, values),
            }
        if why:
            raise GuiError(f"{spec.template} does not fit {subject}: {why}")
        return self.workspace.key(self.workspace.name_of(project), study), row

    def make_study(
        self,
        template: str = "",
        inputs: dict | None = None,
        name: str = "",
        campaign: str = "",
        project: str = "",
    ) -> tuple[str, str]:
        """``new_study`` from the form's fields. A template input or campaign
        that was written, not picked, is made first. Returns the study's key
        and what else was made ("" for nothing)."""
        study, row = self.study_of(template, inputs or {}) if template else ("", None)
        if template:
            project = (
                ""
                if self.workspace.single
                else self.workspace.name_of(self._template(template)[0])
            )
        target = self._project_for(project)
        campaign = (campaign or "").strip()
        made = []
        if row:
            view = self.inputs_view(project)
            text = self.save_inputs([*view["rows"], row], view["before"], project)
            made.append(f"added {row['name']} to {text.removeprefix('saved ')}")
        try:
            if campaign and campaign not in _campaign_keys(target):
                self.new_campaign(campaign, project=project)
                made.append(f"made campaign {campaign}")
            key = self.new_study(study, name, campaign, project)
        except GuiError:
            if row:  # not left behind without its study
                now = self.inputs_view(project)
                rows = [r for r in now["rows"] if r["name"] != row["name"]]
                self.save_inputs(rows, now["before"], project)
            raise
        return key, "; ".join(made)

    def inputs_view(self, project: str = "") -> dict[str, Any]:
        """The project's template inputs, for the editor."""
        target = self._project_for(project)
        catalog = target.backend.catalog()
        before = {
            s.key: {"label": s.label, "values": dict(s.values)}
            for s in catalog.subjects
        }
        tasks = [
            {
                "key": t.key,
                "label": t.label,
                "template": t.template,
                "blanks": t.blanks,
                "inputs": t.inputs,
            }
            for t in catalog.tasks
            if t.template
        ]
        return {
            "project": project,
            "file": catalog.subjects_file,
            "editable": bool(catalog.subjects_file),
            "rows": [
                {
                    "name": key,
                    "label": item["label"] if item["label"] != key else "",
                    "values": template_inputs.values_text(key, item["values"]),
                }
                for key, item in before.items()
            ],
            # As it was: a change made meanwhile is not written over.
            "before": before,
            "templates": [
                {
                    "template": t["template"],
                    "blanks": list(t["blanks"]),
                    "inputs": {k: list(v) for k, v in t["inputs"].items()},
                }
                for t in template_inputs.templates_of(tasks)
            ],
        }

    def input_misfits(self, project: str = "") -> dict[str, str]:
        """``_misfits`` of the project worked on."""
        return self._misfits(self._project_for(project))

    def save_inputs(self, rows: list[dict], before: dict, project: str = "") -> str:
        """Write the project's template inputs from the editor's rows. Refused
        while studies that would no longer be known wait to run."""
        target = self._project_for(project)
        found: dict[str, dict] = {}
        for row in rows:
            key = (row.get("name") or "").strip()
            label = (row.get("label") or "").strip()
            if not key:
                if label or (row.get("values") or "").strip():
                    raise GuiError("give every template input a name")
                continue  # added and left empty
            if key in found:
                raise GuiError(f"two template inputs are called {key!r}")
            try:
                values = template_inputs.values_from(key, row.get("values"))
            except ValueError as exc:
                raise GuiError(str(exc)) from exc
            found[key] = {"label": label or key, "values": values}
        hook = getattr(target.backend, "save_subjects", None)
        if hook is None:
            raise GuiError(
                "this project's template inputs are in its code: edit them there"
            )
        try:
            name = hook(found, before, _waiting(target))
        except Exception as exc:  # noqa: BLE001 -- shown to the user
            raise GuiError(str(exc)) from exc
        self._forget()
        return f"saved {name}" + _broken_sequences(target)

    def broken_sequences(self, key: str) -> str:
        """What to add to a message once study ``key``'s template was
        renamed: the project's study sequences that name a study there is
        not (with the old name, say); "" for none."""
        try:
            return _broken_sequences(self.workspace.locate_task(key)[0])
        except QueueError:
            return ""

    def new_study(
        self, task: str = "", name: str = "", campaign: str = "", project: str = ""
    ) -> str:
        """Make a study on hold, from template ``task`` (a catalog key) or,
        with no task, from scratch named ``name``. Returns its key."""
        try:
            if task:
                target, local = self.workspace.locate_task(task)
                job_id = target.add(local, campaign=campaign, hold=True)
            else:
                target = self._project_for(project)
                job_id = target.add_blank(name, hold=True, campaign=campaign)
        except QueueError as exc:
            raise GuiError(str(exc)) from exc
        return self._hold_key(target, job_id)

    def sequence_view(self, key: str = "", project: str = "") -> dict[str, Any]:
        """A study sequence template for the editor: its file's mapping,
        whether it can be saved under this name, and the choices. With
        no key: a new, empty one."""
        if key:
            try:
                target, local = _locate_sequence(self.workspace, key)
                raw = target.sequence_raw(local)
            except QueueError as exc:
                raise GuiError(str(exc)) from exc
            from_code = target.sequence_from_code(local)
        else:
            target = self._project_for(project)
            local, raw, from_code = "", {"studies": []}, False
        words = target.words
        catalog = target.backend.catalog()
        studies = []
        repeat = raw.get("repeat") if isinstance(raw.get("repeat"), dict) else None
        listed = (repeat or {}).get("studies") if repeat else raw.get("studies")
        for item in listed or []:
            if isinstance(item, str):
                item = {words.task: item}
            item = dict(item) if isinstance(item, dict) else {}
            task = str(item.pop(words.task, None) or item.pop("task", None) or "")
            needs = item.pop("needs", None)
            studies.append(
                {
                    "task": task,
                    "settings": _flow(item.pop("settings", None)),
                    "notes": str(item.pop("notes", "") or ""),
                    "name": str(item.pop("name", "") or ""),
                    "needs": _needs_text(needs),
                    "analysis": flow(item.pop("analysis", None)),
                    # Its own checks, write back, ... (``study_fields``),
                    # and what has no field: kept as written.
                    "extra": item,
                }
            )
        defaults: dict = (
            raw["defaults"] if isinstance(raw.get("defaults"), dict) else {}
        )
        checks = defaults.get("checks") or []
        if isinstance(checks, str):  # one name, as the file may write it
            checks = [checks]
        # What the editor has no field for (notes, keys of later versions):
        # written back as it was.
        shown_top = {
            "version",
            "name",
            "why_ordered",
            "campaign",
            "defaults",
            "studies",
            "repeat",
        }
        shown_defaults = {"settings", "checks", "save", "on_failure"}
        keep = {
            "top": {k: v for k, v in raw.items() if k not in shown_top},
            "defaults": {k: v for k, v in defaults.items() if k not in shown_defaults},
        }
        return {
            "key": local,
            "project": self.workspace.name_of(target),
            "new": not key,
            "from_code": from_code,
            "name": str(raw.get("name") or ""),
            "why_ordered": str(raw.get("why_ordered") or ""),
            "campaign": str(raw.get("campaign") or ""),
            "defaults": {
                "settings": _flow(defaults.get("settings")),
                "checks": ", ".join(check_name(str(c)) for c in checks),
                "save": defaults.get("save") or False,
                "on_failure": defaults.get("on_failure") or "abort",
            },
            "studies": studies,
            "loop": _loop_fields(repeat),
            "outputs": _loop_outputs(target),
            "keep": keep,
            # The file as it was read: a save finds out if it changed.
            "file_text": target.sequence_text(local) if key else "",
            "tasks": [
                {"value": t.key, "label": f"{t.label} ({t.key})"} for t in catalog.tasks
            ],
            "campaigns": _campaign_keys(target),
            "check_names": sorted(target.backend.check_names()),
            "checks_off": _checks_off(target, {}),
            "analysis_choices": _analysis_choices(
                target, str(raw.get("campaign") or "")
            ),
        }

    def save_sequence(
        self,
        key: str,
        form: dict,
        overwrite: bool,
        project: str = "",
        rename_from: str = "",
        before: str = "",
    ) -> str:
        """Write a study sequence template from the editor's ``form``
        (``sequence_view``'s shape), first renaming the file of
        ``rename_from`` to ``key`` (back again if it cannot be saved).
        ``before``: the file's text when it was opened (``file_text``);
        one changed since is not overwritten. Returns what was written."""
        target = self._project_for(project)
        try:
            raw = _sequence_raw(target.words, key, form)
        except ValueError as exc:
            raise GuiError(str(exc)) from exc
        renamed = ""
        if before and target.sequence_text(rename_from or key) != before:
            raise GuiError(
                f"{rename_from or key}.yaml was changed outside this page since "
                f"you opened it; nothing saved. Copy your change; to see it as it "
                f"is now, open something else and come back"
            )
        try:
            if rename_from and rename_from != key:
                target.rename_sequence(rename_from, key)
                renamed = f"renamed {rename_from}.yaml to {key}.yaml; "
                overwrite = True
            path = target.save_sequence(key, raw, overwrite=overwrite)
        except QueueError as exc:
            if renamed:
                target.rename_sequence(key, rename_from)
            raise GuiError(f"not saved: {exc}") from exc
        return f"{renamed}saved {_relative(target, path)}"

    def loop_check(self, form: dict, project: str = "") -> dict[str, Any]:
        """A loop being made in the editor, checked as ``check`` would:
        ``{"problems", "notes", "insert", "yaml", "outputs", "names"}`` --
        ``insert`` the results its expressions can read
        (``r['sweep']['Lc']``, with units), ``yaml`` the file it would
        save, ``outputs`` what it can stop on (``_until_outputs``),
        ``names`` its studies' (given, or made from the study)."""
        from ..engine import loop as lp
        from ..engine.sequence import (
            SequenceError,
            entry_names,
            parse_sequence,
            sequence_file,
        )

        target = self._project_for(project)
        words = target.words
        form = {**form, "loop": {**(form.get("loop") or {}), "on": True}}
        try:
            raw = _sequence_raw(words, form.get("key") or "loop", form, typing=True)
        except ValueError as exc:
            return {"problems": [str(exc)], "notes": [], "insert": [], "yaml": ""}
        text = sequence_file(raw, form.get("file_text") or "")
        listed = raw["repeat"]["studies"]
        names = [x for x in entry_names(listed, words) if isinstance(x, str) and x]
        try:
            spec = parse_sequence(raw, form.get("key") or "loop", words)
        except SequenceError as exc:
            return {
                "problems": exc.problems,
                "notes": [],
                "insert": [],
                "yaml": text,
                "names": names,
            }
        loop = spec.loop or {}  # never None: it has a repeat:
        problems, notes = lp.check(target, loop, form.get("campaign") or "")
        declared = lp.declared(target, loop, form.get("campaign") or "")
        insert = [
            {
                "label": f"r['{entry}']['{name}']" + (f" ({unit})" if unit else ""),
                "value": f"r['{entry}']['{name}']",
            }
            for entry, outs in declared.items()
            for name, unit in sorted(outs.items())
        ]
        return {
            "problems": problems,
            "notes": notes,
            "insert": insert,
            "yaml": text,
            "outputs": _until_outputs(target, loop, declared, form),
            "names": names,
        }

    # -- reports --------------------------------------------------------

    def report_view(
        self, project: str = "", limit: int | None = REPORT_SHOWN
    ) -> dict[str, Any]:
        """The report pane: the latest ``limit`` completed studies to
        choose from (None: all; the latest of each study chosen), and
        what fabrication gave."""
        from ..engine import report as rp

        runs = rp.completed_runs(self.workspace, limit)
        target = self._project_for(project)
        fabrication = rp.load_fabrication(target)
        chosen = rp.default_selection(runs)
        return {
            "runs": runs,
            "chosen": chosen,
            "total": sum(
                len(p.queue.completed()) for p in self.workspace.projects.values()
            ),
            "limit": limit,
            "fabrication": _fabrication_text(fabrication),
            "fabrication_file": str(rp.fabrication_path(target)),
            "modes": self._report_modes(target, chosen),
            "project": "" if self.workspace.single else self.workspace.name_of(target),
        }

    def report_drawn(
        self, fabrication: str, modes: list[dict] | None, project: str = ""
    ) -> dict[str, Any]:
        """What the report page shows once its report was made, to tell the
        next edit from a change on disk (``make_report``)."""
        now = self._report_modes(self._project_for(project), []) or {}
        return {
            "fabrication": fabrication,
            "modes": modes,
            "modes_text": now.get("text"),
        }

    def report_runs(self) -> dict[str, Any]:
        """Every completed study a report can be made of."""
        from ..engine import report as rp

        runs = rp.completed_runs(self.workspace)
        return {"runs": runs, "chosen": rp.default_selection(runs)}

    def _report_modes(self, target, keys: list[str]) -> dict | None:
        """The project's modes to edit (its backend's ``report_modes``,
        with the modes its runs among ``keys`` name), or None.

        Each run as far as naming its modes needs: its outputs and its
        targets, not the rest a report reads (``collect`` loads each
        study's own code, seconds for each the first time)."""
        hook = getattr(target.backend, "report_modes", None)
        if hook is None:
            return None
        targets = getattr(target.backend, "report_targets", None)
        runs = []
        for key in keys:
            try:
                project, local = self.workspace.locate(key)
            except QueueError:
                continue
            if project is not target:
                continue
            folder = project.queue.completed_dir / local
            # Plain data: the backend may be in a worker process.
            runs.append(
                {
                    "folder": str(folder),
                    "outputs": st.result_of(folder).get("outputs") or {},
                    "targets": (targets(folder) or []) if targets else [],
                }
            )
        return hook(runs)

    def make_report(
        self,
        keys: list[str],
        fabrication_text: str,
        project: str = "",
        modes: list[dict] | None = None,
        drawn: dict | None = None,
    ) -> dict[str, Any]:
        """Report on the runs ``keys``, with what fabrication gave (kept in
        the project's ``fabrication.yaml``) and, when given, the ``modes``
        as edited (the backend's ``save_report_modes``: the project's
        ``modes.yaml``): ``{"brief", "full", "table_md", "table_tsv",
        "folder", "drawn"}``. Both are written only where they are not as ``drawn``
        (``report_drawn``; as they are now when not given).

        Raises:
            GuiError: For no run chosen, a fabrication line or a mode
                that does not read, or a file that someone else changed
                meanwhile.
        """
        from ..engine import report as rp

        if not keys:
            raise GuiError("choose at least one completed study")
        target = self._project_for(project)
        try:
            fabrication = rp.parse_fabrication(fabrication_text)
            chosen = rp.collect(self.workspace, list(keys))
        except (ValueError, QueueError) as exc:
            raise GuiError(str(exc)) from exc
        there = rp.load_fabrication(target)
        before = rp.parse_fabrication(drawn["fabrication"]) if drawn else there
        meanwhile = (
            "was changed by someone else since this page was opened; nothing saved. "
            "Copy your change; to see it as it is now, open something else and "
            "come back"
        )
        if fabrication not in (before, there):
            if there != before:
                raise GuiError(f"{rp.fabrication_path(target).name} {meanwhile}")
            try:
                rp.save_fabrication(target, fabrication)
            except ValueError as exc:
                raise GuiError(str(exc)) from exc
        saver = getattr(target.backend, "save_report_modes", None)
        if modes is not None and saver is not None:
            if drawn is None:
                modes_edited = True
            else:
                modes_edited = modes != drawn["modes"]
                now = (self._report_modes(target, []) or {}).get("text")
                if modes_edited and now != drawn["modes_text"]:
                    raise GuiError(f"the modes' file {meanwhile}")
            try:
                if modes_edited:
                    saver([dict(row) for row in modes])
            except ValueError as exc:
                raise GuiError(f"modes: {exc}") from exc
        made = rp.table(
            chosen,
            {n: rp.load_fabrication(p) for n, p in self.workspace.projects.items()},
        )
        folder = rp.write(target, chosen, made)
        # The pictures are the written report's copies, loaded by the
        # browser from their URL (``report_file``) when shown: not sent
        # inline with the report, which they would make slow to arrive.
        token = secrets.token_urlsafe(12)
        self._report_folders[token] = folder
        while len(self._report_folders) > REPORTS_SERVED:  # the oldest go
            del self._report_folders[next(iter(self._report_folders))]

        def url(relative) -> str:
            return f"{REPORT_URL}/{token}/{Path(relative).as_posix()}"

        # The design's picture by its URL: a Markdown image cannot load a
        # file from disk here.
        found = rp.designs(chosen)
        images = {
            n: url(rp.design_picture_name(n))
            for n in range(len(found))
            if (folder / rp.design_picture_name(n)).is_file()
        }
        for picture in (made or {}).get("pictures") or []:
            if picture.get("src"):
                picture["src"] = url(picture["src"])
        return {
            "drawn": self.report_drawn(fabrication_text, modes, project),
            "brief": rp.brief(chosen, made, found, images),
            # The GUI shows the study pictures itself (below the text).
            # The study flow too: shown as the written report's picture.
            "full": rp.full(
                chosen, made, pictures=False, flow=False, found=found, images=images
            ),
            "flow": url(rp.FLOW_PNG) if (folder / rp.FLOW_PNG).is_file() else "",
            "pictures": [
                {
                    "run": run["id"],
                    "title": picture["title"],
                    "caption": picture.get("caption", ""),
                    "src": url(rp.copied_path(run, picture)),
                }
                for run in chosen
                for picture in run.get("pictures") or []
                if (folder / rp.copied_path(run, picture)).is_file()
            ],
            "table_md": (
                rp.markdown_table(made["columns"], made["rows"]) if made else ""
            ),
            "table_tsv": rp.tsv_table(made["columns"], made["rows"]) if made else "",
            "folder": str(folder),
            # the written PDFs, where a browser printed them
            "pdf": {
                kind: url(name)
                for kind, name in (
                    ("brief", "report_brief.pdf"),
                    ("full", "report.pdf"),
                )
                if (folder / name).is_file()
            },
        }

    def report_file(self, token: str, name: str) -> Path | None:
        """A file of a report this GUI made (``make_report``), by the
        token in its URL and its path in the report's folder; None for
        an unknown token or a path outside that folder."""
        folder = self._report_folders.get(token)
        if folder is None:
            return None
        path = (folder / name).resolve()
        if not path.is_file() or not path.is_relative_to(folder.resolve()):
            return None
        return path

    def campaign_view(self, key: str, project: str = "") -> dict[str, Any]:
        """A campaign for the editor: its README, the store its studies
        use, and how many studies of it are queued, on hold or done."""
        target = self._project_for(project)
        found = {c.key: c for c in target.campaigns()}
        if key not in found:
            raise GuiError(f"no campaign {key!r}")
        info = found[key]
        readme = info.folder / "README.md"
        counts = {"queued": 0, "on hold": 0, "completed": 0}
        for name, queue in (("queued", target.queue), ("on hold", target.hold)):
            for local in queue.ids():
                try:
                    if load_job(queue.folder(local), target.words).campaign == key:
                        counts[name] += 1
                except JobError:
                    pass
        for path in target.queue.completed():
            if self._campaign_run(path) == key:
                counts["completed"] += 1
        parent = key.rpartition("/")[0]
        return {
            "key": key,
            "project": self.workspace.name_of(target),
            "readme": readme.read_text(encoding="utf-8") if readme.is_file() else "",
            "folder": _relative(target, info.folder),
            "store": _relative(target, target.campaign_store(key)),
            "own_store": info.own_store,
            "promote_to": _relative(target, target.campaign_store(parent)),
            "counts": counts,
            "values": dict(target.store_values(key)),
            "sources": _store_sources(target, key),
        }

    def _campaign_run(self, path: Path) -> str:
        """The campaign of a completed study. Kept once it has finished:
        it does not change, and there may be thousands."""
        kept = self.__dict__.setdefault("_campaign_runs", {})
        if path not in kept:
            res = st.result_of(path) or {}
            campaign = str(res.get("campaign") or "")
            if res.get("status") in ("", None, st.RUNNING, st.COMMITTING):
                return campaign
            kept[path] = campaign
        return kept[path]

    def values_view(self, project: str = "") -> dict[str, Any]:
        """A project's design variables: each value and what last wrote
        it."""
        target = self._project_for(project)
        return {
            "project": self.workspace.name_of(target),
            "multi": not self.workspace.single,
            "store": _relative(target, target.campaign_store("")),
            "values": dict(target.store_values("")),
            "sources": _store_sources(target),
        }

    def preview(self, kind: str, key: str) -> list[dict[str, Any]]:
        """The pre-figures: what a study simulates, one picture per solver
        run (its components and the airbridges that solve adds), drawn
        with the design variables it would fetch now."""
        project, local = self._study(key)
        hook = getattr(project.backend, "preview", None)
        if hook is None:
            raise GuiError("this backend cannot draw its studies")
        folder = (
            project.queue.folder(local)
            if kind in ("queue", "hold")
            else project.queue.completed_dir / local
        )
        campaign = ""
        if kind in ("queue", "hold"):
            try:
                campaign = load_job(folder, project.words).campaign or ""
            except (JobError, OSError):
                campaign = ""
        from ..engine import prefigures as pf

        if kind in ("queue", "hold"):
            # Drawn when it was queued, from what it still is: at once.
            kept = pf.load(project, folder, campaign or None)
            if kept is not None:
                return kept
        drawn_from = (
            pf.signature(project, folder, campaign or None)
            if kind in ("queue", "hold")
            else None
        )
        try:
            pictures = hook(folder, campaign=campaign or None)
        except Exception as exc:  # noqa: BLE001 -- shown to the user
            raise GuiError(f"cannot draw it: {type(exc).__name__}: {exc}") from exc
        if drawn_from is not None:
            pf.keep(project, folder, campaign or None, list(pictures or []), drawn_from)
        return pictures

    def _draw_ahead(self, project, ids: list[str]) -> None:
        """Start drawing new studies' pre-figures in the background (a
        backend that draws none: nothing); each study once."""
        from ..engine import prefigures as pf

        asked = self.__dict__.setdefault("_drawn_ahead", set())
        ids = [i for i in ids if (id(project), i) not in asked]
        if getattr(project.backend, "preview", None) is None or not ids:
            return
        asked.update((id(project), i) for i in ids)
        pf.start_background(str(Path(project.out).parent), list(ids))

    def _drawing_ahead(self) -> None:
        """Start drawing ahead what needs it."""
        try:
            self._draw_ahead_queued()
        except Exception:  # noqa: BLE001 -- a convenience, never the page
            pass

    def _draw_ahead_queued(self) -> None:
        """Every queued or held study without kept pictures (queued by an
        agent, a loop, a requeue): drawn ahead too, once each."""
        from ..engine import prefigures as pf

        for project in self.workspace.projects.values():
            missing = [
                job_id
                for queue in (project.queue, project.hold)
                for job_id in queue.ids()
                if not (queue.folder(job_id) / pf.CACHE).is_file()
            ]
            if missing:
                self._draw_ahead(project, missing)

    def _queued_folder(self, key: str):
        """A queued or held study's project, folder and campaign."""
        project, local = self._study(key)
        folder = project.queue.folder(local)
        if not folder.is_dir():
            raise GuiError(f"{key} is no longer queued")
        try:
            campaign = load_job(folder, project.words).campaign or ""
        except (JobError, OSError):
            campaign = ""
        return project, folder, campaign or None

    def pin_inventory(self, key: str) -> list[dict[str, Any]]:
        """Every component of a study's design, with its class and pins
        (``QDOBackend.pin_inventory``), to pick from."""
        project, _ = self._study(key)
        hook = getattr(project.backend, "pin_inventory", None)
        if hook is None:
            raise GuiError("this backend cannot list its design's components")
        try:
            return hook()
        except Exception as exc:  # noqa: BLE001 -- shown to the user
            raise GuiError(
                f"cannot build the design: {type(exc).__name__}: {exc}"
            ) from exc

    def pin_pictures(
        self, key: str, run: int, components: list[str], states: dict
    ) -> list[dict[str, Any]]:
        """Pictures of a choice of components and pin ends, not saved."""
        project, folder, campaign = self._queued_folder(key)
        hook = getattr(project.backend, "pin_preview", None)
        if hook is None:
            raise GuiError("this backend cannot draw its studies")
        try:
            return hook(folder, run, components, states, campaign=campaign)
        except Exception as exc:  # noqa: BLE001 -- shown to the user
            raise GuiError(f"cannot draw it: {type(exc).__name__}: {exc}") from exc

    def validate(self, key: str) -> list[str]:
        """Everything that would stop a queued or held study, checked as
        the runner will: its files read, its objects build, the names it
        gives are in the design, its targets and values resolve. No
        solve. Returns the problems ([] when it is ready)."""
        try:
            return self._deep_check(key)
        except (QueueError, JobError, OSError) as exc:
            raise GuiError(str(exc)) from exc

    def rename_template(self, key: str, new_name: str) -> str:
        """Rename a study template (its file). Returns the new catalog key
        of the study it now makes for the same template input."""
        try:
            project, local = self.workspace.locate_task(key)
        except QueueError as exc:
            raise GuiError(str(exc)) from exc
        hook = getattr(project.backend, "rename_template", None)
        if hook is None:
            raise GuiError("this backend cannot rename its templates")
        try:
            hook(local, new_name, _waiting(project))
        except Exception as exc:  # noqa: BLE001 -- shown to the user
            raise GuiError(str(exc)) from exc
        self._forget()
        subject = local.split(".", 1)[0] if "." in local else ""
        new_local = f"{subject}.{new_name.strip()}" if subject else new_name.strip()
        return self.workspace.key(self.workspace.name_of(project), new_local)

    def check_all(self) -> dict[str, list[str]]:
        """Every queued study's problems, objects rebuilt (no solve)."""
        return {k: self._deep_check(k) for k in self.workspace.ids()}

    # -- running ---------------------------------------------------------

    def start(self) -> str:
        """Launch the runner as a detached process.

        The GUI only starts it: the run is tracked through runner.json,
        outlives the window, and looks the same as one started from a
        terminal.
        """
        workspace = self.workspace
        out = workspace.state_dir
        if st.lock_held(out) or st.RunnerState.load(out).alive(out):
            raise GuiError("the runner is already going")
        if st.lock_held(user_home()):
            raise GuiError(
                "another runner is already going on this machine; start "
                "this queue when it is done"
            )
        # A study a runner that died left claimed is not listed, and goes
        # back to the queue when a runner starts.
        claimed = any(p.queue.claimed_ids() for p in workspace.projects.values())
        if not workspace.ids() and not claimed:
            raise GuiError("the queue is empty")
        if not workspace.refs:
            raise GuiError("this project was not opened from a file")
        args = [
            sys.executable,
            "-m",
            "qdesignoptimizer.orchestrator",
            workspace.refs[0],
        ]
        for ref in workspace.refs[1:]:
            args += ["-p", ref]
        args += ["run", "--yes"]
        out.mkdir(parents=True, exist_ok=True)
        flags = 0
        if os.name == "nt":
            flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        with open(out / "launch.log", "a", encoding="utf-8") as log:
            log.write(f"--- {st.now()} {' '.join(args)}\n")
            log.flush()
            begun = log.tell()  # what this launch writes comes after

            def launch(creationflags):
                return subprocess.Popen(
                    args,
                    cwd=str(Path.cwd()),
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=log,
                    creationflags=creationflags,
                    close_fds=True,
                )

            if os.name == "nt":
                # Out of the GUI's job object, so closing the terminal
                # the GUI was started from does not kill a running
                # solve. A job that forbids breaking away refuses the
                # flag; then start inside it, as before.
                try:
                    runner = launch(flags | subprocess.CREATE_BREAKAWAY_FROM_JOB)
                except OSError:
                    runner = launch(flags)
            else:
                runner = launch(flags)
        # One that ends at once (the wrong environment, a project that
        # does not load) said why in launch.log, which nobody reads.
        code = None
        until = time.monotonic() + _LAUNCH_WAIT_S
        while callable(getattr(runner, "poll", None)) and time.monotonic() < until:
            code = runner.poll()
            if code is not None:
                break
            time.sleep(0.1)
        if code:
            said = _last_lines(out / "launch.log", 6, since=begun)
            raise GuiError(
                f"the runner ended at once (exit code {code})"
                + (f": {said}" if said else "")
            )
        return "runner started"

    def stop_now(self) -> str:
        """Ask the runner to end the study it is solving and stop."""
        out = self.workspace.state_dir
        runner = st.RunnerState.load(out)
        if not runner.alive(out):
            raise GuiError("the runner is not going")
        st.request_stop_now(out)
        return (
            f"stop now requested: {runner.current or 'the current study'} is "
            "ended and marked interrupted (Ansys is left alone)"
        )

    def stop(self) -> str:
        """Ask the runner to stop once the current study is done."""
        out = self.workspace.state_dir
        runner = st.RunnerState.load(out)
        if not runner.alive(out):
            raise GuiError("the runner is not going")
        st.request_stop(out)
        return (
            f"stop requested: {runner.current or 'the current study'} "
            f"finishes first"
        )


#: How long a queued or held study's row (its problems) is kept while its
#: own files are unchanged: what it depends on outside its folder (the
#: templates, a campaign, the store) is checked again this often.
ROW_RECHECK_S = 30.0


def _waits_for(project, job) -> str:
    """The studies ``job`` needs that have not run successfully, with
    where each stands (``r1_frequency (queued)``); "" for none. Read each
    poll: it changes as other studies run, not as this one's files do."""
    if not job.needs:
        return ""
    try:
        unmet = project.unmet_needs(job)
    except Exception:  # noqa: BLE001 -- a tag never breaks the page
        return ""
    return ", ".join(f"{n} ({w})" for n, w in unmet.items())


#: Who the GUI is in a study's lease (``engine/lease.py``).
GUI_EDITOR = "you (GUI)"


def _said(exc: Exception) -> str:
    """A refused move as the GUI says it: an edit lease held by another
    tab of this GUI is not "you" without saying where."""
    cause = exc.__cause__
    if isinstance(cause, LeaseHeld) and cause.lease:
        return str(exc).replace(describe(cause.lease), _who(cause.lease), 1)
    return str(exc)


def _who(lease: dict) -> str:
    """Who holds a lease, as the GUI says it: another tab of the GUI is
    not "you" without saying where."""
    text = describe(lease)
    if lease.get("by") == GUI_EDITOR:
        text = text.replace(GUI_EDITOR, "you (GUI) in another tab or window", 1)
    return text


def _folder_scan(folder: Path) -> tuple[tuple, bool]:
    """A study folder's files with their modification times (and sizes),
    which changes when any of them is written, added or removed; and
    whether it has a lease file. Dot-files (the lease, a half-written
    file) are not part of the signature."""
    try:
        with os.scandir(folder) as entries:
            found = [e for e in entries if e.is_file()]
    except (FileNotFoundError, NotADirectoryError):
        return (), False
    sig = tuple(
        sorted(
            (e.name, e.stat().st_mtime_ns, e.stat().st_size)
            for e in found
            if not e.name.startswith(".")
        )
    )
    return sig, any(e.name == LEASE_FILE for e in found)


def _folder_signature(folder: Path) -> tuple:
    return _folder_scan(folder)[0]


def _seen_of(folder: Path) -> str:
    """``_folder_signature`` as a short text a page can keep."""
    return hashlib.sha256(repr(_folder_signature(folder)).encode()).hexdigest()


def _campaigns_signature(project_root: Path) -> tuple:
    """Every file under a project's ``campaigns/`` with its modification
    time: changes when a campaign is made, removed, retitled or gets or
    loses its own store."""
    found = []
    for folder, _dirs, files in os.walk(cp.root_of(project_root)):
        for name in files:
            path = os.path.join(folder, name)
            try:
                found.append((path, os.stat(path).st_mtime_ns))
            except OSError:
                continue
    return tuple(sorted(found))


def open_in_file_browser(folder: Path) -> None:
    """Show ``folder`` in the system's file browser."""
    if sys.platform == "win32":
        os.startfile(folder)  # type: ignore[attr-defined]  # pylint: disable=no-member
    else:
        opener = "open" if sys.platform == "darwin" else "xdg-open"
        subprocess.Popen([opener, str(folder)])  # pylint: disable=consider-using-with


def _folder_of(ref: str) -> Path:
    """The project folder a connected path names (an ``orchestrator.py``
    sits in the folder or its ``simulations/``)."""
    text = str(ref)
    if ".py:" in text:  # file.py:factory
        text = text.split(".py:", 1)[0] + ".py"
    path = Path(text).resolve()
    if path.suffix == ".py":
        path = path.parent
        if path.name == "simulations":
            path = path.parent
    return path


def _parse(name: str, text: str):
    """A study file's data (JSON or YAML)."""
    if name.endswith(".json"):
        return json.loads(text) if text.strip() else {}
    return yaml.safe_load(text) if text.strip() else {}


def entry_data(name: str, text: str) -> Any:
    """A file of a loop's study as its form shows it, or None when it
    does not read as data a form can show (it is then shown as text)."""
    try:
        data = _parse(name, text or "")
    except (ValueError, yaml.YAMLError):
        return None
    return data if isinstance(data, dict) else None


def _render(name: str, data, old: str | None) -> str:
    """A study file's text from its data, keeping its comment header."""
    if name.endswith(".json"):
        return json.dumps(data, indent=4) + "\n"
    return dump_yaml(data, forms.header(old or "") or None)


def _locate_sequence(workspace, key: str):
    """The project and own key of a study sequence; a template file saved
    a moment ago counts even before every catalog lists it."""
    try:
        return workspace.locate_task(key)
    except QueueError:
        head, _, local = str(key).rpartition("/")
        projects = (
            [workspace.projects[head]]
            if head in workspace.projects
            else list(workspace.projects.values()) if not head else []
        )
        for project in projects:
            folder = project.sequence_dir
            if folder is not None and (folder / f"{local}.yaml").is_file():
                return project, local
        raise


def _loop_editable(state: dict) -> dict[str, Any]:
    """A loop's values that Edit may change."""
    from ..engine import loop as lp

    spec = state["spec"]
    out = {k: spec[k] for k in sorted(lp.EDITABLE - {"entries"}) if k in spec}
    out["entries"] = {
        e["name"]: {k: e[k] for k in sorted(lp.EDITABLE_ENTRY) if k in e}
        for e in spec["entries"]
    }
    return out


def _loop_changes(typed: dict, drawn: dict, now: dict) -> dict[str, Any]:
    """What was typed into a loop's values (``_loop_editable``'s shape)
    that was not ``drawn`` so.

    Raises:
        GuiError: When one of these was changed by someone else meanwhile.
    """
    overtaken: list[str] = []

    def differing(typed: dict, drawn: dict, now: dict) -> dict:
        out = {k: v for k, v in typed.items() if k not in drawn or drawn[k] != v}
        overtaken.extend(k for k in out if now.get(k) != drawn.get(k))
        return out

    def mapping(value) -> dict:
        return value if isinstance(value, dict) else {}

    entries = typed.get("entries")
    out = differing(
        *({k: v for k, v in x.items() if k != "entries"} for x in (typed, drawn, now))
    )
    if isinstance(entries, dict) and all(isinstance(v, dict) for v in entries.values()):
        was, is_now = mapping(drawn.get("entries")), mapping(now.get("entries"))
        edited = {
            name: differing(keys, mapping(was.get(name)), mapping(is_now.get(name)))
            for name, keys in entries.items()
        }
        entries = {k: v for k, v in edited.items() if v or k not in was}
    if entries:
        out["entries"] = entries
    _refuse_overtaken(overtaken)
    return out


def _entry_differs(name: str, text: str, before: str | None) -> bool:
    """Whether a file of a loop's study holds something else than before.
    Not by its text: one made of the template is made again every time,
    with another time in its comments."""
    if text == before:
        return False
    data = entry_data(name, text)
    return data is None or data != entry_data(name, before or "")


def _refuse_overtaken(what: list[str]) -> None:
    """Raises:
    GuiError: Naming ``what`` someone else changed, if anything."""
    if what:
        raise GuiError(
            f"{', '.join(dict.fromkeys(what))} changed meanwhile (in another tab, "
            f"by an agent or the loop itself); nothing saved. Copy your change; "
            f"to see it as it is now, open something else and come back"
        )


def _flow(value) -> str:
    """A mapping as one line of YAML (``iterations: 3, seconds: 4``) for a
    text field; "" for none."""
    if value and not isinstance(value, dict):
        raise GuiError(f"{value!r} is not a mapping (key: value, ...)")
    return flow(value)


def _mapping(text, what: str) -> dict:
    """A one-line YAML mapping typed into a text field (``_flow``'s
    form), as a dict.

    Raises:
        ValueError: If it does not read as a mapping.
    """
    text = (text or "").strip()
    if not text:
        return {}
    wrong = forms.unread(text).get("wrong")
    if wrong:
        raise ValueError(f"{what}: {wrong}")
    try:
        value = yaml.safe_load("{" + text + "}" if not text.startswith("{") else text)
    except yaml.YAMLError as exc:
        raise ValueError(f"{what}: not read as name: value pairs ({exc})") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{what}: write name: value pairs")
    return numbers(value)


def _relative(project, path) -> str:
    """``path`` relative to the project's folder where it can be."""
    if path is None:
        return ""
    try:
        return Path(path).resolve().relative_to(project.root.resolve()).as_posix()
    except ValueError:
        return str(path)


def _broken_sequences(project) -> str:
    catalog = project.backend.catalog()
    broken = [
        s.key
        for s in catalog.sequences
        if any(catalog.task(e.task) is None for e in s.entries)
    ]
    if not broken:
        return ""
    return f" -- study sequences naming studies there are not: {', '.join(broken)}"


def _waiting(project) -> list[str]:
    """The studies (``R1.frequency``) waiting to run: queued, on hold, or
    of a loop that has not ended."""
    from ..engine import loop as lp

    waiting = set()
    for queue in (project.queue, project.hold):
        for job_id in queue.ids():
            try:
                waiting.add(load_job(queue.folder(job_id), project.words).task)
            except (JobError, OSError):
                continue  # its own row says what is wrong with it
    for state in lp.all_loops(project):
        if state.get("status") not in lp.ENDED:
            entries = (state.get("spec") or {}).get("entries") or []
            waiting.update(e.get("task") or "" for e in entries)
    return sorted(waiting)


def _named(catalog, spec) -> str:
    """``template_inputs.named`` of a template, by the study it is listed with."""
    own: dict = next((s.values for s in catalog.subjects if s.key == spec.subject), {})
    return template_inputs.named(spec.blanks, own)


def _filled(spec, subject: str, values: dict) -> dict:
    """What a template input fills a template with (``values_for``)."""
    return values_for(spec.blanks, spec.inputs, subject, values)


def _input_of(subject, name: str) -> str:
    """What a template input fills in a template's blank with, as written."""
    return subject.key if name == "subject" else str(subject.values.get(name, ""))


def _number(text: str) -> Any:
    """A written value: a number when it is one."""
    for kind in (int, float):
        try:
            number = kind(text)
        except ValueError:
            continue
        if str(number) == text:  # "07" and "nan" as they are written
            return number if math.isfinite(number) else text
    return text


def _campaign_keys(project) -> list[str]:
    """The project's campaign keys, parents first ([] if unreadable)."""
    try:
        return [c.key for c in project.campaigns()]
    except Exception:  # noqa: BLE001 -- the picker is then empty
        return []


#: Said after a save that the runner took the study right after: the
#: edit is in, but a later one to the same study would not be.
TAKEN = (
    "the runner took the study right after, with this edit; any further "
    "edit is too late (requeue it to change more)"
)


def _campaign_of(project, folder) -> str:
    """The campaign a study's ``job.yaml`` names ("" for none, or when
    it cannot be read)."""
    try:
        return load_job(folder, project.words).campaign
    except Exception:  # noqa: BLE001 -- its problems are shown elsewhere
        return ""


def _project_values(project, name: str, campaign: str = "") -> dict | None:
    """The project's values an optional file overrides (a campaign
    study's: its campaign's store), if the backend says
    (``project_values``)."""
    hook = getattr(project.backend, "project_values", None)
    if hook is None:
        return None
    try:
        values = hook(name, campaign=campaign) if campaign else hook(name)
    except Exception:  # noqa: BLE001 -- the form says it cannot list them
        return None
    return dict(values) if values is not None else None


def _addable(project, name: str) -> dict:
    """``{forms.key(list path): choices}``: what can be added where."""
    hook = getattr(project.backend, "item_choices", None)
    if hook is None:
        return {}
    try:
        return {forms.key(p): c for p, c in (hook(name) or {}).items()}
    except Exception:  # noqa: BLE001 -- nothing can be added then
        return {}


def _checks_off(project, settings: dict) -> dict[str, str]:
    """``{check: why}`` of those no study with these settings could pass
    (``backend.checks_off``); {} for a backend that does not say."""
    hook = getattr(project.backend, "checks_off", None)
    if hook is None:
        return {}
    try:
        return hook(settings)
    except Exception:  # noqa: BLE001 -- the check itself says why
        return {}


def _field_choices(project, name: str, data) -> dict:
    """``{forms.key(field path): {"options", "multi"}}``: what a file's
    fields can be picked from (``backend.field_choices``: a MiniStudy's
    modes, say)."""
    hook = getattr(project.backend, "field_choices", None)
    if hook is None:
        return {}
    try:
        return {forms.key(p): c for p, c in (hook(name, data) or {}).items()}
    except Exception:  # noqa: BLE001 -- the fields are then typed only
        return {}


def _studies(project, name: str, data) -> list:
    """The studies a file holds, to edit one at a time
    (``QDOBackend.form_studies``); [] when the backend has no such."""
    hook = getattr(project.backend, "form_studies", None)
    if hook is None or data is None:
        return []
    try:
        return list(hook(name, data) or [])
    except Exception:  # noqa: BLE001 -- the plain form is drawn then
        return []


def _target_templates(project) -> list | None:
    hook = getattr(project.backend, "target_templates", None)
    if hook is None:
        return None
    try:
        return list(hook())
    except Exception:  # noqa: BLE001
        return []


def _value_sources(project, name: str, campaign: str = "") -> dict:
    """Which study last wrote each project value, if the backend keeps
    that record (``value_sources``)."""
    hook = getattr(project.backend, "value_sources", None)
    if hook is None:
        return {}
    try:
        found = dict((hook(name, campaign=campaign) if campaign else hook(name)) or {})
    except Exception:  # noqa: BLE001 -- the column is left out
        return {}
    ask = getattr(project.backend, "value_codes", None)
    if ask is None or name != getattr(project.backend, "values_file", ""):
        return found
    try:
        codes = dict(ask(campaign or ""))
        real = getattr(project, "_project", project)
        changed = kc.changed_design(real, codes.values())
    except Exception:  # noqa: BLE001 -- the mark is left out
        return found
    return {
        k: f"{text}; {kc.mark(changed[codes[k]])}" if codes.get(k) in changed else text
        for k, text in found.items()
    }


def _code_of(project, folder, result: dict) -> dict[str, Any]:
    """The code a completed study ran with and what changed in it since
    (``kept_code``); {} for a study that did not record it."""
    version = str(result.get("code") or "")
    if not version:
        return {}
    try:
        found = kc.changes(project, version)
    except Exception:  # noqa: BLE001 -- the study is shown without
        return {}
    return {
        "version": version,
        "summary": kc.summary(found),
        "design": any(c.design and not c.text_only for c in found or []),
        "changes": [c._asdict() for c in found or []],
        "before": code_at(version, (result.get("versions") or {}).get("project") or {}),
        "table": str(kc.table_of(project) or ""),
        "versions": kc.versions_text(result.get("versions") or {}),
        "folder": str(kc.of_study(folder) or ""),
    }


def _store_sources(target, campaign: str = "") -> dict:
    """What last wrote each design variable of the project (or of a
    campaign)."""
    name = getattr(target.backend, "values_file", "")
    return _value_sources(target, name, campaign) if name else {}


def _analysis_choices(project, campaign: str = "") -> dict[str, list]:
    """What an analysis form offers: the analyses a study of the project
    can be given, its design variables and its parameter targets
    (``study_fields``)."""
    project = getattr(project, "_project", project)
    found: dict[str, list] = {}
    for name, ask in (
        ("analyses", lambda: project.backend.analyses()),
        ("variables", lambda: sorted(project.store_values(campaign or ""))),
        ("parameters", lambda: sorted(project.backend.parameter_specs() or {})),
    ):
        try:
            found[name] = list(ask())
        except Exception:  # noqa: BLE001 -- a backend that does not say
            found[name] = []
    return found


#: How much of the runner's log is read for its last lines.
_LOG_TAIL_BYTES = 256 * 1024
#: Seconds Start watches the runner it launched for an early end.
_LAUNCH_WAIT_S = 1.5


def _last_lines(path: Path, count: int, since: int = 0) -> str:
    """The last non-empty lines of a text file on one line, of what is
    after byte ``since`` only (what one launch wrote: the file keeps
    every launch's); "" when it does not read."""
    try:
        with open(path, "rb") as handle:
            handle.seek(since)
            text = handle.read().decode("utf-8", errors="replace")
    except OSError:
        return ""
    rows = [row.strip() for row in text.splitlines() if row.strip()]
    return " | ".join(row for row in rows[-count:] if not row.startswith("--- "))


#: Marks a study on hold in a key: ``@hold/<id>``, or
#: ``<project>/@hold/<id>`` with several projects open.
HOLD_MARK = "@hold"


def _split_hold(key) -> tuple[str, str] | None:
    """``(project, id)`` of a key of a study on hold, None for any other
    key. ``project`` is "" when the key names none."""
    key = str(key)
    if key.startswith(HOLD_MARK + "/"):
        return "", key[len(HOLD_MARK) + 1 :]
    marker = f"/{HOLD_MARK}/"
    if marker in key:
        head, local = key.split(marker, 1)
        if "/" not in head:
            return head, local
    return None


class _Scoped:
    """A project seen through its hold folder: its ``queue`` is
    ``out/hold/``, so every editing method works on a study on hold
    unchanged."""

    def __init__(self, project: Project, queue):
        self._project = project
        self.queue = queue
        self.backend = project.backend
        self.words = project.words
        self.out = project.out
        self.key_prefix = ""

    def job(self, job_id: str):
        return load_job(self.queue.folder(job_id), self.words)

    @property
    def root(self) -> Path:
        return self._project.root

    def campaigns(self):
        return self._project.campaigns()

    def store_values(self, campaign: str = "") -> dict:
        return self._project.store_values(campaign)

    def problems(self, job_id: str, deep: bool = False):
        return self._project.problems(
            job_id, deep=deep, folder=self.queue.folder(job_id)
        )


def _warned(project, ids) -> str:
    """`` -- warning: ...`` for the first of ``ids`` that has one."""
    for job_id in ids:
        found = project.warnings(job_id)
        if found:
            more = sum(1 for i in ids if project.warnings(i)) - 1
            extra = f" (and {more} more)" if more > 0 else ""
            return f" -- warning, {job_id}{extra}: {found[0]}"
    return ""


def _points_of(folder: Path) -> list[dict]:
    """A completed sweep's point records (``points.json``), [] for
    another study."""
    from ..engine.sweep import POINTS_FILE

    path = Path(folder) / POINTS_FILE
    if not path.is_file():
        return []
    data = st.read_json(path)
    return data if isinstance(data, list) else []


def _settings_text(value) -> str:
    """A setting as the queue row shows it: YAML in flow style."""
    if isinstance(value, (dict, list)):
        return yaml.safe_dump(
            value, default_flow_style=True, width=10**6, allow_unicode=True
        ).strip()
    return str(value)


def _loop_tag(loop: dict) -> str:
    """``L03 round 2`` for a loop's study, "" for any other."""
    if not loop:
        return ""
    return f"{loop.get('id', '')} round {loop.get('round', '?')}"


def _loop_actions(state: dict) -> list[str]:
    """The buttons a loop's row offers in its status."""
    from ..engine import loop as lp

    status = state.get("status")
    out = []
    if status in lp.ACTIVE and not (state.get("flags") or {}).get("stop_after_round"):
        out.append("stop-after-round")
    if status in (lp.STOPPED, lp.FAILED):
        out.append("resume")
    if status in (lp.MAX_ROUNDS, lp.UNRESOLVED):
        out.append("more")
    if state.get("untaken") and status in lp.ENDED:
        out.append("apply-step")
    return out


def _loop_row(key: str, state: dict) -> dict[str, Any]:
    from ..engine import loop as lp

    return {
        "key": key,
        "id": state["id"],
        "label": state.get("label", ""),
        "status": state.get("status", ""),
        "message": state.get("message", ""),
        "round": state.get("round", 1),
        "max_rounds": (state.get("spec") or {}).get("max_rounds", 1),
        "pending": state.get("pending"),
        "why": state.get("why", ""),
        "created": state.get("created", ""),
        "active": state.get("status") in lp.ACTIVE,
        "stop_after_round": bool((state.get("flags") or {}).get("stop_after_round")),
        "actions": _loop_actions(state),
        "until": (state.get("spec") or {}).get("until", {}),
    }


def _fabrication_text(values: dict[str, str]) -> str:
    return "\n".join(f"{k}: {v}" for k, v in values.items())


def _step_text(state: dict, one: dict) -> str:
    """What became of a round's step that has no values of its own
    (``set:``)."""
    from ..engine import loop as lp

    if one.get("verdict") != "not met":
        return ""
    if one.get("by_hand"):
        return f"{one['by_hand']}, set by hand"
    if one.get("stepped"):
        return "taken, by its studies"
    if one.get("round") == state.get("round") and not state.get("untaken"):
        return "under way" if state.get("status") in lp.ACTIVE else "not finished"
    return "not taken"


def _loop_rounds(state: dict) -> list[dict[str, Any]]:
    """Per round: the until quantity, the verdict, the step and its runs."""
    from ..engine import loop as lp

    rows = []
    for one in state.get("history") or []:
        judged = one.get("until") or {}
        step = one.get("step") or {}
        notes = step.get("notes") or {}
        rows.append(
            {
                "round": one.get("round"),
                "verdict": one.get("verdict", ""),
                "until": (
                    lp._line(judged) if judged.get("deviation") is not None else ""
                ),
                "deviation": judged.get("deviation"),
                "error": judged.get("error"),
                "tolerance": judged.get("tolerance"),
                "kind": judged.get("kind"),
                "step": {
                    name: {
                        "value": value,
                        "before": (notes.get(name) or {}).get("before"),
                        "clamped": bool((notes.get(name) or {}).get("clamped")),
                    }
                    for name, value in (step.get("values") or {}).items()
                },
                "step_text": _step_text(state, one),
                "runs": one.get("runs") or {},
                "retries": one.get("retries") or [],
            }
        )
    return rows


#: What a study of a sequence waits for when it waits for nothing
#: (``needs: []``; with no ``needs`` it waits for the ones that write back).
NOTHING = "nothing"


def _needs_text(needs) -> str:
    """What a sequence's study waits for, as its field has it."""
    if not isinstance(needs, list):
        return ""
    return ", ".join(str(n) for n in needs) or NOTHING


def _sequence_raw(words, key: str, form: dict, typing: bool = False) -> dict[str, Any]:
    """The study sequence file the editor's ``form`` (``sequence_view``'s
    shape) is. Being typed (``typing``), studies not picked yet are left
    out.

    Raises:
        ValueError: For a field that does not read, or no studies.
    """
    given = form.get("defaults") or {}
    defaults: dict[str, Any] = {}
    settings = _mapping(given.get("settings"), "default settings")
    if settings:
        defaults["settings"] = settings
    checks = [c.strip() for c in (given.get("checks") or "").split(",") if c.strip()]
    if checks:
        defaults["checks"] = checks
    defaults["save"] = given.get("save") or False
    defaults["on_failure"] = given.get("on_failure") or "abort"
    loop = form.get("loop") or {}
    studies = []
    for n, row in enumerate(form.get("studies") or [], 1):
        if not row.get("task"):
            if typing:
                continue
            raise ValueError(f"study {n}: pick which {words.task} it is")
        item: dict[str, Any] = {words.task: row["task"]}
        own = _mapping(row.get("settings"), f"study {n}'s settings")
        if own:
            item["settings"] = own
        item.update(row.get("extra") or {})
        if row.get("name"):
            item["name"] = row["name"].strip()
        needs = [x.strip() for x in (row.get("needs") or "").split(",") if x.strip()]
        if needs == [NOTHING]:
            item["needs"] = []
        elif needs:
            # A loop's by name (or a study's id); a plain sequence's numbers
            # are numbers.
            item["needs"] = [
                int(x) if x.isdigit() and not loop.get("on") else x for x in needs
            ]
        analysis = _mapping(row.get("analysis"), f"study {n}'s analysis")
        if analysis:
            item["analysis"] = analysis
        if row.get("notes"):
            item["notes"] = row["notes"]
        studies.append(item)
    if not studies and not typing:
        raise ValueError(f"add at least one {words.task} first")
    keep = form.get("keep") or {}
    raw: dict[str, Any] = {"version": 1, "name": form.get("name") or key}
    if form.get("why_ordered"):
        raw["why_ordered"] = form["why_ordered"]
    if form.get("campaign"):
        raw["campaign"] = form["campaign"]
    raw.update(keep.get("top") or {})
    raw["defaults"] = {**defaults, **(keep.get("defaults") or {})}
    if loop.get("on"):
        raw["repeat"] = {"studies": studies, **_repeat_from(loop)}
    else:
        raw["studies"] = studies
    return raw


def _loop_fields(repeat: dict | None) -> dict[str, Any]:
    """A loop's keys as the sequence editor's fields."""
    repeat = repeat or {}
    until = repeat.get("until") or {}

    def text(value) -> str:
        return (
            yaml.safe_dump(
                value, sort_keys=False, width=100, allow_unicode=True
            ).strip()
            if value
            else ""
        )

    return {
        "on": bool(repeat),
        "until_after": str(until.get("after") or ""),
        "until_output": str(until.get("output") or ""),
        "set": text(repeat.get("set")),
        "max_rounds": repeat.get("max_rounds", 3),
        "step_after_last_round": bool(repeat.get("step_after_last_round")),
        "analysis_retries": repeat.get("analysis_retries", 1),
        "first": text(repeat.get("first")),
        "finally": text((repeat.get("finally") or {}).get("set")),
    }


def _repeat_from(loop: dict) -> dict[str, Any]:
    """The editor's loop fields as a ``repeat:`` block (its studies apart).

    Raises:
        ValueError: For a field that is not a YAML mapping, or a number
            that is not one.
    """

    def block(name: str) -> dict:
        text = loop.get(name) or ""
        if not str(text).strip():
            return {}
        wrong = forms.unread(str(text)).get("wrong")
        if wrong:
            raise ValueError(f"{name}: {wrong}")
        try:
            value = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise ValueError(f"{name}: not valid YAML: {exc}") from exc
        if not isinstance(value, dict):
            raise ValueError(f"{name}: write a mapping (name: ...)")
        return value

    def number(name: str, default: int) -> int:
        value = loop.get(name)
        if value is None or value == "":
            return default
        try:
            return int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{name.replace('_', ' ')} must be a whole number"
            ) from exc

    out: dict[str, Any] = {
        "until": {
            k: v
            for k, v in (
                ("after", loop.get("until_after") or ""),
                ("output", loop.get("until_output") or ""),
            )
            if v
        },
        "max_rounds": number("max_rounds", 3),
        "analysis_retries": number("analysis_retries", 1),
    }
    if loop.get("step_after_last_round"):
        out["step_after_last_round"] = True
    for name in ("set", "first"):
        value = block(name)
        if value:
            out[name] = value
    final = block("finally")
    if final:
        out["finally"] = {"set": final}
    return out


def _until_outputs(target, loop: dict, declared: dict, form: dict) -> list[dict]:
    """What a loop can stop on, as options: the outputs its judged study
    gives that have a tolerance, each with the one it is judged with (its
    own opt target's, else the project's); [] when it gives none yet."""
    from ..engine import loop as lp

    after = (loop.get("until") or {}).get("after", "")
    task = next(
        (e["task"] for e in loop.get("entries") or [] if e["name"] == after), ""
    )
    tolerances = lp.tolerances_of(target, task, form.get("campaign") or "")
    return [
        {
            "label": f"{name} (within {lp.tolerance_text(tolerances[name])})",
            "value": name,
        }
        for name in sorted(declared.get(after) or {})
        if name in tolerances
    ]


def _loop_outputs(target) -> list[dict[str, str]]:
    """The parameter targets a loop can stop on (they have a tolerance),
    each with the project's tolerance: until a study is picked
    (``_until_outputs``)."""
    from ..engine import loop as lp

    hook = getattr(target.backend, "parameter_specs", None)
    specs = dict(hook() or {}) if hook else {}
    out = []
    for name, spec in sorted(specs.items()):
        tol = (spec or {}).get("tolerance")
        if tol is None:
            continue
        out.append(
            {"label": f"{name} (within {lp.tolerance_text(tol)})", "value": name}
        )
    return out


def _entry_settings(entry: dict) -> dict[str, str]:
    """A loop study's settings as the chain shows them, one line each."""
    out = {}
    if entry.get("settings"):
        out["settings"] = _settings_text(entry["settings"])
    analysis = entry.get("analysis") or {}
    if analysis:
        name = str(analysis.get("function", "")).rsplit(":", 1)[-1]
        args = analysis.get("args") or {}
        out["analysis"] = f"{name} {_settings_text(args)}" if args else name
    if entry.get("simulation_only"):
        out["simulation only"] = "every opt target off"
    if entry.get("needs"):
        out["needs"] = ", ".join(str(n) for n in entry["needs"])
    if entry.get("parameter_targets"):
        out["parameter targets"] = _settings_text(entry["parameter_targets"])
    if entry.get("checks"):
        out["checks"] = ", ".join(entry["checks"])
    return out


def _loop_chain(project, state: dict) -> dict[str, Any]:
    """The loop's chain in its current round: each study with where it
    stands (done, running, queued, next, skipped, failed) and its
    settings (round 1's ``first`` keys applied), the step (``set:``) and
    what is set once converged.

    ``{"round", "studies": [...], "step": {...}, "finally": {...}}``."""
    from ..engine import loop as lp

    spec = state.get("spec") or {}
    entries = spec.get("entries") or []
    until = (spec.get("until") or {}).get("after", "")
    names = [e["name"] for e in entries]
    at = names.index(until) if until in names else len(names) - 1
    rnd = int(state.get("round", 1))
    history = state.get("history") or []
    this = history[rnd - 1] if 0 < rnd <= len(history) else {}
    verdict = this.get("verdict", "")
    index = int(state.get("index", 0))
    current = state.get("current") or ""
    status = state.get("status", "")
    first = spec.get("first") or {}
    studies = []
    for k, entry in enumerate(entries):
        shown = dict(entry)
        if rnd == 1 and entry["name"] in first:
            shown.update(first[entry["name"]])
        ran = (this.get("runs") or {}).get(entry["name"]) or []
        if k == index and current and project.pending_state(current):
            where = project.pending_state(current)
            where = {"queued": "queued", "running": "running", "hold": "on hold"}.get(
                where, where
            )
        elif ran and (k < index or k == index and not current):
            where = "done"
        elif k == index and status == lp.FAILED:
            where = "failed"
        elif k > at and verdict in (lp.CONVERGED, lp.UNRESOLVED):
            where = "skipped"
        elif k > at and verdict == "not met" and state.get("untaken"):
            where = "not taken"
        elif ran:
            where = "done"
        else:
            where = "next"
        studies.append(
            {
                "name": entry["name"],
                "task": entry["task"],
                "study_type": study_type(
                    shown.get("settings"),
                    bool(shown.get("simulation_only")),
                    project.words,
                ),
                "until": entry["name"] == until,
                "in_step": k > at,
                "state": where,
                "verdict": verdict if entry["name"] == until and ran else "",
                "settings": _entry_settings(shown),
                "first": rnd == 1 and entry["name"] in first,
                "edited": entry["name"] in (state.get("edited") or {}),
            }
        )
    step = spec.get("set") or {}
    if (this.get("step") or {}).get("values"):
        step_state = "done"
    elif state.get("pending") and state["pending"].get("kind") == "set":
        step_state = "writing"
    elif verdict in (lp.CONVERGED, lp.UNRESOLVED):
        step_state = "skipped"
    elif state.get("untaken"):
        step_state = "not taken"
    else:
        step_state = "next"
    written = (this.get("step") or {}).get("values") or {}
    return {
        "round": rnd,
        "until": spec.get("until") or {},
        "studies": studies,
        "step": {
            "state": step_state if step else "",
            "set": {
                name: {
                    "value": str(item.get("value", "")).lstrip("="),
                    "range": item.get("range"),
                    "written": written.get(name, ""),
                }
                for name, item in step.items()
            },
        },
        "finally": {
            name: str(item.get("value", "")).lstrip("=")
            for name, item in ((spec.get("finally") or {}).get("set") or {}).items()
        },
    }


def _loop_held(project, job) -> str:
    """Who has a loop study's kind open in Edit for next rounds (the
    runner holds it meanwhile), "" for no one or not a loop study."""
    if not getattr(job, "loop", None):
        return ""
    from ..engine import loop as lp

    lease = lp.entry_lease(project, job.loop)
    if lease is None:
        return ""
    return f"{job.loop.get('entry')}|{describe(lease)}"


def _settings_short(settings: dict) -> str:
    """A study's settings besides the iterations and the sweep, which the
    queue shows on their own (its study type; what it simulates and
    sweeps): a time limit, the project's own; "" for none."""
    return ", ".join(
        f"{name} {_settings_text(value)}"
        for name, value in settings.items()
        if name not in ("iterations", "sweep")
    )


def _kept_pictures(folder: Path) -> list[dict]:
    """The pre-figures kept in a study's folder, up to date or not."""
    from ..engine import prefigures as pf

    try:
        data = st.read_json(Path(folder) / pf.CACHE)
    except (OSError, ValueError):
        return []  # being written, or cut off
    pictures = data.get("pictures") if isinstance(data, dict) else None
    if not isinstance(pictures, list):
        return []
    return [p for p in pictures if isinstance(p, dict) and p.get("png")]


def _small_png(picture: dict) -> bytes:
    """A pre-figure cropped to its plot area (``box``; one kept without it
    whole) and made small."""
    import io

    from PIL import Image, ImageFilter  # matplotlib's, which drew it

    image = Image.open(io.BytesIO(base64.b64decode(picture["png"]))).convert("RGB")
    box = picture.get("box")
    if box:
        width, height = image.size
        left, top, right, bottom = box
        image = image.crop(
            (
                round(left * width),
                round(top * height),
                round(right * width),
                round(bottom * height),
            )
        )
    # A line a few pixels wide fades to nothing made this small: widened
    # first by what the shrinking takes (the darkest of its neighbours).
    shrink = round(max(image.size) / THUMBNAIL_PX)
    if shrink > 1:
        image = image.filter(ImageFilter.MinFilter(2 * shrink + 1))
    image.thumbnail((THUMBNAIL_PX, THUMBNAIL_PX))
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


#: ``{(hook, folder): (its files' signature, what the hook said)}``: the
#: queue's columns ask the backend (a worker round trip) only when a
#: study's files change.
_SUMMARIES_SEEN: dict[tuple[str, str], tuple] = {}


def _summary(project, folder, name: str) -> list:
    """What the backend's ``name`` hook says of a queued study, [] when it
    has none. Kept per folder until its files change: every refresh of
    the queue asks, and the worker may be busy for long."""
    hook = getattr(project.backend, name, None)
    if hook is None:
        return []
    sig = _folder_scan(Path(folder))[0]
    seen = _SUMMARIES_SEEN.get((name, str(folder)))
    if seen is not None and seen[0] == sig:
        return list(seen[1])
    try:
        found = list(hook(folder) or [])
    except Exception:  # noqa: BLE001 -- a column, not a check
        return []
    _SUMMARIES_SEEN[(name, str(folder))] = (sig, list(found))
    return found


def _swept(job) -> dict[str, str]:
    """The design variables a queued study sweeps, with their values as
    text ({} for any other study)."""
    sweep = (job.settings or {}).get("sweep")
    if not isinstance(sweep, dict):
        return {}
    return {
        str(name): (
            ", ".join(str(v) for v in values)
            if isinstance(values, list)
            else str(values)
        )
        for name, values in sweep.items()
    }


def _targets(project, folder, job) -> list[dict]:
    """The opt targets a queued study uses (its backend's
    ``targets_used``): none for a sweep, whose points are solved as
    they are, whatever its file has switched on."""
    if (job.settings or {}).get("sweep"):
        return []
    return _summary(project, folder, "targets_used")


def _simulations(project, folder, job) -> list[str]:
    """What a queued study simulates (its backend's
    ``simulations_summary``), a sweep's points counted; [] when the
    backend does not say."""
    found = _summary(project, folder, "simulations_summary")
    sweep = (job.settings or {}).get("sweep")
    if found and isinstance(sweep, dict):
        sizes = {len(v) for v in sweep.values() if isinstance(v, list)}
        found.append(f"× {sizes.pop()} points" if len(sizes) == 1 else "× each point")
    return found


def _sweep_variables(project, folder: Path, campaign) -> dict[str, Any]:
    """The design variables a study could sweep, with the values it
    would run with now: its store's, its own file's on top."""
    try:
        values = dict(project.store_values(campaign or ""))
    except Exception:  # noqa: BLE001 -- the editor offers none
        return {}
    own = getattr(project.backend, "values_file", None)
    if own and (Path(folder) / own).is_file():
        try:
            values.update(json.loads((Path(folder) / own).read_text("utf-8")))
        except (OSError, ValueError):
            pass
    return values
