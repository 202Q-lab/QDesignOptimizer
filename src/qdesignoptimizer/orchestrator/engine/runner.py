"""Run the queue: the first study, then the next, until it is empty.

Per study:

1. **Check** its files (``Project.problems``, deep: the objects are
   rebuilt). A study that cannot run stops the runner and stays in the
   queue, to be fixed there.
2. **Start**: its folder moves to ``completed/<id>_<start>``,
   with ``inputs/`` keeping the files as queued.
3. **Fill in** what the folder leaves to the project
   (``resolve_inputs``): missing parameter targets and design
   variables are pulled now, after everything above it has run.
4. **Run** it, then its named **checks**.
5. **Commit** the tuned values to the project's store -- only when
   every check passed and ``save`` is on; ``save: true`` asks the
   ``on_target`` check of them too, ``save: always`` does not. A commit
   that fails fails the study.
6. **Record** ``result.json``; a failed study's folder gets ``_failed``.
   ``on_failure: abort`` (the default) stops the runner there -- also
   when the study was cut off by a crash and a new runner closes it.

Outputs never reach a later study by themselves: a value reaches the
next study only through the store, and only once it was committed.

The queue is re-read before every study, so an edit, a reorder or a new
study made in the GUI while the runner works takes effect for every
study not yet started. ``STOP`` ends it between studies.

The queue runs in order. At a study someone is editing (a live lease,
``lease.py``: open in the GUI's editor, or being written from the
command line; or a loop's study open in Edit for next rounds) the queue
pauses: neither it nor the studies after it start until the edit is
done, so a study is never overtaken while it is being changed.

The others move up past one that may not start yet:

* one whose ``needs`` (studies it uses the results of) have not all run
  successfully -- it runs once they have.

* one of a study sequence that ran in part on older code of its project
  -- it runs once someone says to continue it on the new code or restart
  it (``code_change.py``).

Before each study the runner reloads the project's code if it changed
(``code_files()``), and records the version it ran with.

Paused at an edit (or with nothing else that may start but something
being edited), the runner waits for the edit. With nothing that may start and nothing being
edited -- every study left needs one that is on hold, failed or gone --
it finishes and says which wait for what.

A runner runs a workspace: one project, or several sharing one order
(``workspace``). It holds the machine lock (one runner per user at a
time: two never solve at once), the lock of its state folder and the
lock of every project it runs.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

from . import kept_code as kc
from . import state as st
from .backend import StepResult
from .code_change import (
    changed_files,
    code_hashes,
    hold_reason,
    sequence_of,
    version_of,
)
from .job import ON_TARGET, JobError, load_job, parse_completed
from .lease import describe, read_lease
from .packages import note_loaded
from .project import Project
from .queue import INPUTS, QueueError, load_job_from
from .resolve import results_for, write_record
from .sweep import SETTING as SWEEP
from .sweep import TIMEOUT
from .workspace import Workspace, user_home

log = logging.getLogger("qdesignoptimizer.orchestrator.run")

#: Seconds between looks while nothing can start: the next study is being
#: edited, the code does not load, or the queue is empty (``run --keep``).
WAIT_S = 2.0


class RunRefused(RuntimeError):
    """A run cannot start (another runner holds the lock)."""


class Runner:
    """Runs a queue until it is empty, stopped or aborted.

    Args:
        target: A project, or a workspace of several.
        keep: When the queue is empty (or nothing in it may start), wait
            for more instead of finishing (``run --keep``); a stop
            request still ends it.
    """

    def __init__(
        self, target: Project | Workspace, keep: bool = False, notify: bool = False
    ):
        self.keep = keep
        #: A desktop notification for each failed study and at the end.
        self.notify = notify
        self._watcher: _StopNow | None = None
        self.workspace = (
            target if isinstance(target, Workspace) else Workspace.of(target)
        )
        self.state = st.RunnerState()
        self._locks: list[st.RunnerLock] = []
        self._handler: logging.Handler | None = None
        self._passed: set[tuple[str, str]] = set()  # reasons said once
        self._waiting = ""  # what it waits for, as last said
        self._code: dict[str, dict[str, str]] = {}  # code loaded, per project
        # Its files and commit, per project.
        self._copies: dict[str, tuple[kc.Copy | None, dict]] = {}
        self._broken: dict[str, dict[str, str]] = {}  # code that did not load
        # The study being handled (set per study by _loop).
        self.project = next(iter(self.workspace.projects.values()))

    @property
    def backend(self):
        return self.project.backend

    @property
    def queue(self):
        return self.project.queue

    def _take_locks(self) -> None:
        """Machine lock, then the state folder's, then each project's."""
        out = self.workspace.state_dir
        try:
            self._locks.append(st.acquire_lock(user_home()))
        except st.LockHeld as exc:
            active = st.read_json(user_home() / ACTIVE_FILE) or {}
            where = active.get("state_dir", "")
            raise RunRefused(
                f"a runner is already going on this machine ({exc}"
                + (f", {where}" if where else "")
                + ")"
            ) from exc
        dirs = [out] + [
            p.out
            for p in self.workspace.projects.values()
            if Path(p.out).resolve() != Path(out).resolve()
        ]
        for folder in dirs:
            try:
                self._locks.append(st.acquire_lock(folder))
            except st.LockHeld as exc:
                self._release_locks()
                raise RunRefused(
                    f"a runner is already going ({exc}) in {folder}"
                ) from exc

    def _release_locks(self) -> None:
        while self._locks:
            st.release_lock(self._locks.pop())

    def run(self) -> st.RunnerState:
        """Run every queued study in order; return the final state.

        Raises:
            RunRefused: If another runner is going.
        """
        out = self.workspace.state_dir
        self._take_locks()
        try:
            st.clear_stop(out)
            self.state = st.RunnerState(
                status=st.BUSY,
                pid=os.getpid(),
                started=st.now(),
            )
            self.state.save(out)
            st.write_json(
                user_home() / ACTIVE_FILE,
                {
                    "state_dir": str(out),
                    "pid": os.getpid(),
                    "started": self.state.started,
                    "projects": list(self.workspace.projects),
                },
            )
            self._open_log()
            log.info("runner started in %s", out)
            # The commits of the packages loaded with the projects.
            note_loaded()
            _keep_awake(True)  # a multi-hour queue must not let Windows sleep
            aborted: list[str] = []
            for project in self.workspace.projects.values():
                self.project = project
                # A runner killed between claim and start (power cut,
                # task manager) leaves .claimed-<id>; this one holds the
                # lock, so no claim can be anyone else's.
                for job_id in self.queue.recover_claimed():
                    log.warning(
                        "%s was left claimed by a runner that died; "
                        "it is back in the queue",
                        job_id,
                    )
                aborted += self._settle_cut_off()
            if aborted:
                # A study cut off by a crash failed as surely as one
                # that raised: under ``on_failure: abort`` the studies
                # below it do not run until the queue is started again.
                self.state.status = st.ABORTED
                self.state.message = (
                    ", ".join(aborted) + " was cut off by a crash "
                    "(on_failure: abort); start the runner again to "
                    "continue the queue"
                )
                log.warning(self.state.message)
            else:
                self._loop()
        except BaseException as exc:  # noqa: BLE001 -- recorded, re-raised
            # BaseException, so Ctrl+C mid-solve is recorded as what it
            # is rather than falling through to "finished".
            log.exception("runner stopped by %s", type(exc).__name__)
            self.state.status = st.ERROR
            self.state.message = (
                f"{type(exc).__name__}: {exc}"
                if str(exc)
                else f"stopped by {type(exc).__name__}"
            )
            raise
        finally:
            if self.state.status == st.BUSY:
                self.state.status = st.FINISHED
            self.state.current = ""
            self.state.finished = st.now()
            try:
                self.state.save(out)
            except OSError:
                # Still close the log and let go of the locks.
                log.exception("could not write the runner's final state")
            log.info("runner %s %s", self.state.status, self.state.message)
            _keep_awake(False)
            if self.notify:
                from .notify import notify

                notify(
                    f"Simulation queue {self.state.status}",
                    f"{len(self.state.done)} run, {len(self.state.failed)} failed"
                    + (f": {self.state.message}" if self.state.message else ""),
                )
            self._close_log()
            st.clear_stop(out)
            self._release_locks()
        return self.state

    def _landed(self, job, updates: dict, before: dict) -> bool:
        """Whether a write-back is in the study's store: every value is
        there and one was not before (values already there say nothing
        about whether this one wrote)."""
        try:
            store = self.project.store_values(job.campaign)
        except Exception:  # noqa: BLE001 -- unknown: not written
            return False
        return (
            bool(updates)
            and all(store.get(k) == v for k, v in updates.items())
            and any(before.get(k) != v for k, v in updates.items())
        )

    def _settle_cut_off(self) -> list[str]:
        """Close every study a dead runner left unfinished.

        Called holding the lock, so none of them is really running. A
        study that died while writing back (``committing``) is checked
        against the store: if every proposed value is there, the write
        completed and the study is recorded done; otherwise nothing was
        written (the write is one atomic file replace) and it failed.
        Everything else is recorded failed and renamed ``_failed``.

        Returns the failed ones whose ``on_failure`` is ``abort`` (a
        study whose job file cannot be read counts as ``abort``, the
        default): the runner then stops before the next study, as it
        would have had the study failed without a crash.
        """
        aborted: list[str] = []
        for path in self.queue.cut_off():
            record = st.result_of(path) or {"id": parse_completed(path.name)[0]}
            updates = record.get("updates") or {}
            unknown = False  # cut off mid write-back, the store unreadable
            if record.get("status") == st.COMMITTING and updates:
                try:
                    campaign = load_job_from(path, self.backend.words).campaign
                except Exception:  # noqa: BLE001 -- the project's store
                    campaign = ""
                # The store the study wrote: its campaign's.
                try:
                    store = self.project.store_values(campaign)
                except Exception:  # noqa: BLE001 -- cannot tell: not recovered
                    log.warning("%s: the store cannot be read", path.name)
                    store = None
                    unknown = True
                if store is not None and all(
                    store.get(k) == v for k, v in updates.items()
                ):
                    record["status"] = st.DONE
                    record["committed"] = dict(updates)
                    self._note_recovered(record, path)
                    record["message"] = (
                        "recovered: the write-back had completed before "
                        "the runner stopped"
                    )
                    record["finished"] = record.get("finished") or st.now()
                    st.write_json(path / st.RESULT_FILE, record, 30.0)
                    log.warning("%s: %s", path.name, record["message"])
                    continue
            record["status"] = st.FAILED
            # A crash, not a failure of the study: a loop tells them apart.
            record["interrupted"] = True
            record["outcome"] = "interrupted"
            record["message"] = (
                "interrupted while writing back, and the store could not be read: "
                "whether its values were written is not known; check the store"
                if unknown
                else "interrupted: the runner stopped while this study ran; nothing "
                "was written back"
            )
            record["finished"] = record.get("finished") or st.now()
            st.write_json(path / st.RESULT_FILE, record, 30.0)
            try:
                on_failure = load_job_from(path, self.backend.words).on_failure
            except Exception:  # noqa: BLE001 -- unreadable: the default
                on_failure = "abort"
            key = self.workspace.key(
                self.workspace.name_of(self.project),
                record.get("id") or path.name,
            )
            self.state.failed.append(key)
            if on_failure == "abort":
                aborted.append(key)
            self.queue.finish(path, ok=False)
            log.warning(
                "%s was cut off with its runner; marked failed "
                "(requeue it to run again)",
                path.name,
            )
        return aborted

    def _source(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        job_id: str,
        task,
        sequence: dict,
        folder,
        settings=None,
        campaign="",
        code="",
    ) -> dict:
        root = Path(self.backend.out_dir).parent
        try:
            where = Path(folder).relative_to(root).as_posix()
        except ValueError:
            where = str(folder)
        return {
            "study": job_id,
            "task": task,
            "sequence": (sequence or {}).get("id", ""),
            "sequence_name": (sequence or {}).get("name", ""),
            "folder": where,
            "settings": dict(settings or {}),
            **({"campaign": campaign} if campaign else {}),
            **({"code": code} if code else {}),
            "written": st.now(),
        }

    def _must_be_on_target(self, job, result) -> bool:
        """Whether what the study would write back must be on target
        although its checks do not ask it: ``save: true``, where the
        backend can tell."""
        return (
            job.save is True
            and bool(result.updates)
            and ON_TARGET not in job.checks
            and ON_TARGET in self.backend.check_names()
        )

    def _note_commit(self, updates, before, job, folder, shown) -> None:
        """Record which study wrote the values back (where the backend
        keeps such a record). Never fails the study: the values are
        written already."""
        hook = getattr(self.backend, "note_commit", None)
        if hook is None or not updates:
            return
        previous = {k: before.get(k) for k in updates}
        try:
            hook(
                updates,
                previous,
                self._source(
                    job.id,
                    job.task,
                    job.sequence,
                    folder,
                    job.settings,
                    job.campaign,
                    st.result_of(Path(folder)).get("code") or "",
                ),
            )
        except Exception:  # noqa: BLE001 -- logged; the write stands
            log.exception("%s: could not record the write-back", shown)

    def _note_held(self, result, job, folder, shown) -> None:
        """Record the study for the values it found to be what the store
        has, where that was worked out with other code than today's: they
        hold with the code the study ran with."""
        ask = getattr(self.backend, "value_codes", None)
        found = {**result.held, **result.updates}
        if ask is None or not found:
            return
        try:
            store = self.project.store_values(job.campaign)
            codes = dict(ask(job.campaign))
            mine = str(st.result_of(Path(folder)).get("code") or "")
            outdated = kc.changed_design(self.project, [*codes.values(), mine])
        except Exception:  # noqa: BLE001 -- logged; the study is fine
            log.exception("%s: could not record the values that hold", shown)
            return
        if not mine or mine in outdated or kc.find(self.project, mine) is None:
            return  # without a copy it could never be marked again
        held = {
            k: v
            for k, v in found.items()
            if store.get(k) == v and codes.get(k) in outdated
        }
        self._note_commit(held, store, job, folder, shown)

    def _note_recovered(self, record: dict, path: Path) -> None:
        hook = getattr(self.backend, "note_commit", None)
        if hook is None:
            return
        task = record.get(self.backend.words.task, "")
        try:
            ran = load_job_from(path / INPUTS, self.backend.words)
            sequence, settings, campaign = ran.sequence, ran.settings, ran.campaign
        except Exception:  # noqa: BLE001 -- the record goes without it
            sequence, settings, campaign = {}, {}, ""
        source = {
            **self._source(
                record.get("id", path.name),
                task,
                sequence,
                path,
                settings,
                campaign,
                record.get("code") or "",
            ),
            "recovered": True,
        }
        if "before" not in record:
            # No snapshot of the store before it: whether this study
            # changed anything cannot be told, so nothing is credited to
            # it (rather than overwriting the real writer).
            return
        before = record["before"]
        changed = {
            k: v
            for k, v in (record.get("committed") or {}).items()
            if before.get(k) != v
        }
        if not changed:
            return
        try:
            hook(changed, before, source)
        except Exception:  # noqa: BLE001
            log.exception("%s: could not record the write-back", path.name)

    # -- loop ------------------------------------------------------------

    def _next(self, keys: list[str]) -> tuple[str | None, bool]:
        """The first queued study that may start now (None if none), and
        whether to wait for one (something is being edited); with None,
        ``self.state.message`` says what holds them back. The queue
        pauses at a study being edited: nothing after it is looked at."""
        edited, waiting, undecided, broken = [], [], {}, []
        codes: dict[str, dict[str, str]] = {}  # as it is now, per project
        # Why each sequence waits: worked out once per look at the queue.
        seen: dict[str, str] = {}
        for key in keys:
            project, job_id = self.workspace.locate(key)
            name = self.workspace.name_of(project)
            if name not in codes:
                # Asked again of a project whose code did not load: a file
                # it lacked may be there now.
                codes[name] = code_hashes(project, fresh=name in self._broken)
            if name in self._broken and codes[name] == self._broken[name]:
                # Its code does not load; the other projects go on.
                if name not in broken:
                    broken.append(name)
                continue
            folder = project.queue.folder(job_id)
            lease = read_lease(folder)
            if lease is not None:
                edited.append(f"{key} (being edited by {describe(lease)})")
                self._say_once(
                    key,
                    f"{key} is being edited by {describe(lease)}: the queue "
                    "waits here until the edit is done",
                )
                break
            try:
                job = load_job(folder, project.words)
            except JobError:
                return key, False  # its own check stops it
            if job.loop:
                from .loop import entry_lease

                lease = entry_lease(project, job.loop)
                if lease is not None:
                    # Its study is open in "Edit for next rounds": it
                    # runs with those edits, once they are saved.
                    what = f"{job.loop.get('id')} {job.loop.get('entry')}"
                    edited.append(
                        f"{key} ({what} being edited for the next rounds by "
                        f"{describe(lease)})"
                    )
                    self._say_once(
                        key,
                        f"{key} waits: {what} is being edited for the next "
                        "rounds; the queue waits here until it is done",
                    )
                    break
            unmet = project.unmet_needs(job)
            if unmet:
                why = ", ".join(f"{n} ({w})" for n, w in unmet.items())
                waiting.append(f"{key} needs {why}")
                self._say_once(
                    key, f"{key} waits for {why}: running the next study first"
                )
                continue
            sequence = self.workspace.key(name, sequence_of(job))
            if sequence not in seen:
                seen[sequence] = hold_reason(project, job, version_of(codes[name]))
            held = seen[sequence]
            if held:
                undecided[sequence] = held
                self._say_once(
                    key, f"{key} waits: {held}: running the next study first"
                )
                continue
            return key, False
        self.state.message = "; ".join(
            (["waiting for code that loads: " + ", ".join(broken)] if broken else [])
            + (["waiting for edits: " + ", ".join(edited)] if edited else [])
            + (["waiting for what they need: " + "; ".join(waiting)] if waiting else [])
            + (
                [
                    "waiting for a decision (the code changed): "
                    + ", ".join(undecided)
                    + " -- continue or restart each"
                ]
                if undecided
                else []
            )
        )
        return None, bool(edited or broken)

    def _reload_if_changed(self, project) -> bool:
        """Reload a project's code before its next study if it changed
        since it was loaded, and read a copy of it for the study. False
        if it does not load: nothing of that project may run until it does
        (``self.state.message`` says why); it is tried again once the files
        change again."""
        for _ in range(5):
            if not self._reload(project):
                return False
            name = self.workspace.name_of(project)
            self._copies[name] = None, {}
            try:
                self._copies[name] = kc.take_now(project, self._code[name])
            except Exception as exc:  # noqa: BLE001 -- studies run without
                log.warning("no copy of the code is kept: %s", exc)
                break
            if self._copies[name][0] is not None:
                break
            # Saved between the load and the copy: load that instead.
        if self._copies[name][0] is None:
            # Without a copy, the commit still says what it is.
            self._copies[name] = None, kc.commit_now(project, self._code[name])
        return True

    def _held_now(self, job_id: str) -> bool:
        """Whether a study ``_next`` picked waits for a decision on its
        sequence after all, with the code as it is just before it starts
        (``_next`` looked with a list of the files kept up to 30 s)."""
        try:
            job = load_job(self.project.queue.folder(job_id), self.project.words)
        except Exception:  # noqa: BLE001 -- its own check reports it
            return False
        name = self.workspace.name_of(self.project)
        return bool(hold_reason(self.project, job, version_of(self._code[name])))

    def _reload(self, project) -> bool:
        name = self.workspace.name_of(project)
        now = code_hashes(project, fresh=True)
        before = self._code.setdefault(name, now)
        if now == before:
            return True
        if self._broken.get(name) == now:
            return False
        hook = getattr(project.backend, "reload", None)
        try:
            if hook is not None:
                hook()
        except Exception as exc:  # noqa: BLE001 -- a typo must not end the runner
            self._broken[name] = now
            self.state.message = (
                f"{name}: the changed code does not load "
                f"({type(exc).__name__}: {exc}); waiting until it is fixed"
            )
            log.error(self.state.message)
            return False
        self._broken.pop(name, None)
        self._code[name] = now
        log.info(
            "%s: the code changed (%s); reloaded",
            name,
            ", ".join(changed_files(before, now)),
        )
        return True

    def _say_once(self, key: str, text: str) -> None:
        """Log why a study does not start, once per reason."""
        if (key, text) not in self._passed:
            self._passed.add((key, text))
            log.info("%s", text)

    def _idle(self, message: str) -> None:
        """Wait a moment for more to run (``keep``), saying why once."""
        if self.state.message != message:
            self.state.message = message
            self._waiting = message
            log.info(message)
            self.state.save(self.workspace.state_dir)
        time.sleep(WAIT_S)

    def _loop(self) -> None:
        out = self.workspace.state_dir
        self._passed = set()
        self._waiting = ""
        # The code each project was loaded with: a change reloads it.
        self._code = {
            name: code_hashes(project, fresh=True)
            for name, project in self.workspace.projects.items()
        }
        while True:
            if st.stop_requested(out):
                self.state.status = st.STOPPED
                self.state.message = "stopped on request between studies"
                return
            # Loops queue their next study (or judge, or step) between
            # studies: at the start, after each, before finishing.
            self._advance_loops()
            keys = self.workspace.ids()
            if not keys:
                if self.keep:
                    self._idle("the queue is empty: waiting for more (run --keep)")
                    continue
                return
            key, wait = self._next(keys)
            if key is None and not wait and self.keep:
                self._idle(self.state.message + " (run --keep: waiting)")
                continue
            if key is None and not wait:
                # Every study left needs one that will not run here (on
                # hold, failed, gone): done, saying which wait for what.
                log.info(self.state.message)
                return
            if key is None:
                # Said once per wait, in runner.json, the log and the GUI.
                if self.state.message != self._waiting:
                    self._waiting = self.state.message
                    log.info(self.state.message)
                    self.state.save(out)
                time.sleep(WAIT_S)
                continue
            if self._waiting:
                self._waiting = ""
                self.state.message = ""
            self.project, job_id = self.workspace.locate(key)
            if not self._reload_if_changed(self.project):
                if self.state.message != self._waiting:
                    self._waiting = self.state.message
                    self.state.save(out)
                time.sleep(WAIT_S)
                continue
            if self._held_now(job_id):
                continue  # the list of files asked again shows other code
            shown = key
            # Claim first, check second: from here on the GUI cannot
            # edit the folder, so the study that runs is the one checked.
            try:
                claimed = self.queue.claim(job_id)
            except QueueError:
                continue  # removed or moved meanwhile; read the queue again
            except PermissionError as exc:
                # Windows refused the rename for ~5 s: a file of the study
                # (or a shell inside its folder) is held open. The study
                # stays queued and nothing below it runs, as for a failed
                # check -- the runner stops with a message that says why.
                self.state.status = st.ERROR
                self.state.message = (
                    f"{shown} could not be taken from the queue: a file or "
                    f"window has its folder open ({exc}); close it and "
                    "start again"
                )
                log.error(self.state.message)
                return
            if read_lease(claimed) is not None or _entry_edited(self.project, claimed):
                # Edit was pressed (or an agent began writing) after it was
                # picked: it goes back, and runs once the edit is done.
                self.queue.release(claimed, job_id)
                continue
            # Taken: say so while it is checked and its chip built, before
            # its folder (and its "running" record) exists.
            self.state.current = shown
            self.state.save(out)
            try:
                problems = self.project.problems(job_id, deep=True, folder=claimed)
                if problems:
                    # Back in the queue, where it can be fixed; nothing
                    # below it runs either, since order is all the
                    # dependency the queue has.
                    self.queue.release(claimed, job_id)
                    self.state.status = st.ERROR
                    self.state.message = f"{shown} cannot run: " + ("; ".join(problems))
                    log.error(self.state.message)
                    return
                job = load_job(claimed, self.project.words)
                if st.stop_requested(out):
                    # Asked to stop while this one was being checked: it
                    # stays queued, not started and cut off.
                    self.queue.release(claimed, job_id)
                    self.state.status = st.STOPPED
                    self.state.message = "stopped on request between studies"
                    return
                try:
                    folder = self.queue.start(claimed, job_id)
                except PermissionError as exc:
                    self.queue.release(claimed, job_id)
                    self.state.status = st.ERROR
                    self.state.message = (
                        f"{shown} could not be started: a file of it is held "
                        f"open ({exc}); close it and start again"
                    )
                    log.error(self.state.message)
                    return
            except BaseException:
                # Whatever went wrong between claim and start -- even a
                # Ctrl+C -- the study goes back to the queue rather than
                # staying hidden as .claimed-<id>.
                if claimed.exists():
                    self.queue.release(claimed, job_id)
                raise
            status, folder = self._run_one(job_id, job, folder)
            self.state.current = ""  # done with it: nothing is starting
            name = self.workspace.name_of(self.project)
            if status == st.FAILED and self.notify:
                from .notify import notify

                notify(
                    "A study failed",
                    f"{shown}: {st.result_of(folder).get('message', '')}",
                )
            self.state.done.append(self.workspace.key(name, folder.name))
            if status == st.FAILED:
                self.state.failed.append(self.workspace.key(name, job_id))
            self.state.save(out)
            if (
                status == st.FAILED
                and job.on_failure == "abort"
                # Ended on request (stop --now): not a failure; it stops.
                and not st.stop_now_requested(out)
            ):
                self.state.status = st.ABORTED
                self.state.message = f"{shown} failed (on_failure: abort)"
                return

    def _advance_loops(self) -> None:
        from . import loop as lp

        for name, project in self.workspace.projects.items():
            try:
                if lp.advance(project, self.workspace):
                    for state in lp.all_loops(project):
                        if state.get("status") not in lp.ACTIVE:
                            continue
                        log.info("loop %s", lp.summary(state))
            except Exception:  # noqa: BLE001 -- a loop's fault, not the runner's
                log.exception("%s: advancing its loops failed", name)

    def _reusable_points(self, folder: Path, job, version: str) -> dict:
        """Points an earlier run of this study already solved, with the
        same files as queued and resolved, the same settings and code:
        ``{values: record}``. Files are compared by what they hold: a
        study made again has another date in its files' comments.
        A requeued sweep (a stopped one, one cut off with its runner), or
        a loop's that Resume made again, then solves only the points it
        lacks."""
        import re

        import yaml

        from . import sweep as sw
        from .loop import runs_cut_off

        requeued = bool(job.raw.get("requeued_from"))
        runs = self.project.queue.runs_of(
            re.sub(r"_r\d+$", "", job.id) if requeued else job.id
        )
        if job.loop:
            runs += [r for r in runs_cut_off(self.project, job.id) if r not in runs]
        names = [f.name for f in self.backend.files()]
        # As queued too: an "=" value of a swept variable is worked out
        # point by point, and may read the same at the store's value.
        parts = [(d, n) for d in ("resolved", "inputs") for n in names]

        def held(path: Path) -> Any:
            text = path.read_text("utf-8") if path.is_file() else None
            if text is not None and path.suffix in (".yaml", ".yml", ".json"):
                try:
                    return yaml.safe_load(text)
                except yaml.YAMLError:
                    pass  # compared as text
            return text

        def settings(one) -> dict:
            apart = (SWEEP, TIMEOUT)  # which points, and for how long
            return {k: v for k, v in one.settings.items() if k not in apart}

        mine = {(d, n): held(Path(folder) / d / n) for d, n in parts}
        found: dict[str, dict] = {}
        for run in runs:  # newest first
            if run == Path(folder) or not (run / sw.POINTS_FILE).is_file():
                continue
            ran = str(st.result_of(run).get("code") or "")
            if ran != (version or "") and not kc.same_code(self.project, ran, version):
                continue
            if any(held(run / d / n) != mine[d, n] for d, n in parts):
                continue
            try:
                if settings(load_job(run, self.project.words)) != settings(job):
                    continue
                earlier = json.loads((run / sw.POINTS_FILE).read_text("utf-8"))
            except (OSError, ValueError, JobError):
                continue
            for record in earlier:
                if record.get("status") != st.DONE:
                    continue
                key = json.dumps(record.get("values") or {}, sort_keys=True)
                if key not in found:
                    found[key] = {
                        **record,
                        # Where it was solved: a point reused before keeps
                        # its first folder.
                        "reused_from": record.get("reused_from")
                        or f"{run.name}/{sw.point_dir(record['point'])}",
                    }
        return found

    def _run_sweep(
        self, folder: Path, job, shown: str, version: str = ""
    ) -> tuple[StepResult, bool]:
        """Solve a sweep study's points one after another, each in its
        ``point_NN/``; ``points.json`` after every point. Returns the
        study's result and whether a stop request ended it between
        points."""
        from dataclasses import replace

        from . import sweep as sw

        out = self.workspace.state_dir
        values = self.backend.sweep_points(folder, job)
        settings = {k: v for k, v in job.settings.items() if k != sw.SETTING}
        if "iterations" in settings or "iterations" in self.backend.settings_keys():
            settings["iterations"] = 1
        point_job = replace(job, settings=settings, save=False)
        log.info(
            "%s: a sweep of %d points, one iteration each, nothing written back",
            shown,
            len(values),
        )
        records: list[dict] = []
        failed: list[str] = []
        stopped = False
        current = self.state.current
        reusable = self._reusable_points(folder, job, version)
        for n, point_values in enumerate(values, 1):
            again = reusable.get(json.dumps(dict(point_values), sort_keys=True))
            if again is not None:
                # Solved already, with the same files and code: kept.
                records.append({**again, "point": n})
                sw.write_points(folder, records)
                _sweep_log(
                    folder,
                    f"point {n}/{len(values)} reused from {again['reused_from']}",
                )
                continue
            if n > 1 and st.stop_requested(out):
                stopped = True
                log.info("%s: stopped after point %d/%d", shown, n - 1, len(values))
                break
            left = len(values) - n + 1
            took = [r["seconds"] for r in records if r.get("seconds")]
            eta = (
                f" · about {_duration(sum(took) / len(took) * left)} left"
                if took
                else ""
            )
            self.state.current = f"{current} · point {n}/{len(values)}{eta}"
            self.state.save(out)
            record: dict = {"point": n, "values": dict(point_values)}
            began = time.time()
            record["started"] = st.now()
            try:
                place = sw.make_point(
                    folder,
                    n,
                    point_values,
                    [f.name for f in self.backend.files()],
                    getattr(self.backend, "values_file", "") or "",
                    getattr(self.backend, "params_file", "") or "",
                )
                self.backend.resolve_inputs(place, point_job)
                self.backend.before_step(point_job)
                step = self.backend.run(place, point_job)
                note_loaded()  # the packages the run loaded first
                record.update(status=st.DONE, message=step.message)
                record.update(_last_iteration(place))
                record["outputs"] = dict(step.outputs)
            except (
                Exception,
                SystemExit,
            ) as exc:  # noqa: BLE001 -- the point fails, the rest run
                if self._watcher is not None and self._watcher.ended:
                    record.update(status="interrupted", message="cut off")
                else:
                    log.exception("%s: point %d raised", shown, n)
                    record.update(
                        status=st.FAILED, message=f"{type(exc).__name__}: {exc}"
                    )
                    failed.append(f"point {n} failed: {record['message']}")
            record["finished"] = st.now()
            record["seconds"] = round(time.time() - began, 1)
            records.append(record)
            sw.write_points(folder, records)
            _sweep_log(
                folder,
                f"point {n}/{len(values)} {record['status']}: {point_values}"
                + (f" -- {record['message']}" if record["status"] != st.DONE else ""),
            )
            if self._watcher is not None and self._watcher.ended:
                break  # cut off: no further point, no analysis
        self.state.current = current
        done = sum(1 for r in records if r.get("status") == st.DONE)
        message = f"{done}/{len(values)} points solved"
        if stopped:
            message += f"; stopped after point {len(records)} (requeue to run again)"
        result = StepResult(
            outputs={
                "points": len(values),
                "points_done": done,
                "_failed_points": failed,
            },
            message=message,
        )
        return result, stopped

    def _take_analysis(self, record: dict, result: StepResult, analysed: dict) -> list:
        """Put an analysis' outputs into the study's record and result;
        the failures it adds (none when it held)."""
        from .analysis import numbers

        values = dict(analysed.get("values") or {})
        record["values"] = values
        record["analysis_ok"] = bool(analysed.get("ok", False))
        record["judged"] = dict(analysed.get("judged") or {})
        if analysed.get("retry_with"):
            record["retry_with"] = dict(analysed["retry_with"])
        result.outputs.update(numbers(values, self.backend))
        result.files.extend(str(p) for p in analysed.get("pictures") or [])
        message = str(analysed.get("message") or "")
        if not analysed.get("ok", False):
            return [f"analysis: {message or 'failed'}"]
        if message:
            result.message = "; ".join(x for x in (message, result.message) if x)
        return []

    def _run_one(self, job_id: str, job, folder: Path) -> tuple[str, Path]:
        out = self.workspace.state_dir
        # The study's key (<project>/<id> when several are open), so the
        # shared log says which project each line is about.
        shown = self.workspace.key(self.workspace.name_of(self.project), job_id)
        self.state.current = self.workspace.key(
            self.workspace.name_of(self.project), folder.name
        )
        self.state.save(out)
        name = self.workspace.name_of(self.project)
        version = version_of(self._code.get(name, {}))
        copy, commit = self._copies.get(name, (None, {}))
        if version and copy is not None and copy.version == version:
            try:
                kc.write(copy, folder / kc.CODE_DIR)
            except Exception as exc:  # noqa: BLE001 -- the study runs without
                log.warning("%s: no copy of the code is kept: %s", shown, exc)
        try:
            ran_with = kc.keep_versions(self.project, folder)
        except Exception as exc:  # noqa: BLE001 -- the study runs without
            log.warning("%s: the package versions are not recorded: %s", shown, exc)
            ran_with = {}
        if version:
            kc.note_used(self.project, version, commit, f"study {job_id}")
            ran_with.update({"project": dict(commit)} if commit else {})
        record = {
            "id": job_id,
            self.backend.words.task: job.task,
            "subject": job.subject,
            **({"campaign": job.campaign} if job.campaign else {}),
            **({"added_by": job.added_by} if job.added_by else {}),
            **({"simulation_only": True} if job.simulation_only else {}),
            **({"loop": dict(job.loop)} if job.loop else {}),
            **({"code": version} if version else {}),
            **({"versions": ran_with} if ran_with else {}),
            "status": st.RUNNING,
            "started": st.now(),
            # The same instant without the local-time ambiguity of the
            # hour daylight saving time repeats (sorting runs).
            "started_at": time.time(),
            "finished": "",
            "pid": os.getpid(),
            "outputs": {},
            "updates": {},
            "committed": {},
            "checks": {},
            "message": "",
            "files": [],
        }
        st.write_json(folder / st.RESULT_FILE, record, 30.0)
        log.info("%s: %s %s", shown, self.backend.words.task, job.task)

        result: StepResult | None = None
        failures: list[str] = []
        stopped = False  # a sweep stopped between its points
        hours = job.settings.get(TIMEOUT)
        watcher = _StopNow(
            self.workspace.state_dir,
            self.project.backend,
            shown,
            timeout_s=float(hours) * 3600 if hours else None,
        )
        self._watcher = watcher
        watcher.start()
        try:
            # What it reads of the studies it needs (r), for the backend
            # to fill its "=" values with; kept in resolved/r.json.
            # Declared anew: its targets or analysis may have been edited
            # since it was queued, and readers check against this.
            if getattr(self.backend, "declared_outputs", None) is not None:
                job = self.project.redeclare(folder, job)
            if job.analysis:
                record["analysis"] = dict(job.analysis)
            job.results, job.result_sources = results_for(self.project, job)
            self.backend.resolve_inputs(folder, job)
            self.queue.snapshot_resolved(folder)
            write_record(folder, job.results, job.result_sources)
            if job.settings.get(SWEEP):
                result, stopped = self._run_sweep(folder, job, shown, version)
                if not job.analysis and not stopped:
                    failures.extend(result.outputs.pop("_failed_points", []))
                result.outputs.pop("_failed_points", None)
            else:
                self.backend.before_step(job)
                result = self.backend.run(folder, job)
                note_loaded()  # the packages the run loaded first
            if job.analysis and not stopped:
                # After the run, before the checks and the write-back: a
                # failing analysis writes nothing back.
                analyse = getattr(self.backend, "analyse", None)
                if analyse is None:
                    raise RuntimeError("this backend runs no analyses")
                analysed = analyse(folder, job)
                assert result is not None
                failures.extend(self._take_analysis(record, result, analysed))
        except (Exception, SystemExit) as exc:  # noqa: BLE001 -- the study fails, not
            if not watcher.ended:  # cut off on request: said below, no trace
                log.exception("%s raised", shown)  # the runner
            failures.append(f"{type(exc).__name__}: {exc}")

        # Disarmed before the checks and the write-back: a stop now (or a
        # timeout) never cuts a write-back in two, nor fails a study whose
        # values are already written.
        watcher.done()
        if watcher.ended:
            result = None  # cut off: nothing it gave is trusted or written
            failures = [watcher.why()]
            record["interrupted"] = True
            revive = getattr(self.project.backend, "revive", None)
            if revive is not None:
                revive()

        if result is not None:
            record["outputs"] = dict(result.outputs)
            record["updates"] = dict(result.updates)
            record["files"] = list(result.files)
            checks = list(job.checks)
            if self._must_be_on_target(job, result):
                checks.append(ON_TARGET)
            for name in [] if stopped else checks:
                try:
                    verdict = self.backend.check(name, job, result)
                except Exception as exc:  # noqa: BLE001
                    failures.append(f"{name}: {type(exc).__name__}: {exc}")
                    continue
                record["checks"][name] = {
                    "ok": verdict.ok,
                    "message": verdict.message,
                }
                if not verdict.ok:
                    why = f"{name}: {verdict.message or 'failed'}"
                    if name not in job.checks:
                        why += " -- nothing written back (save: always would)"
                    failures.append(why)
            if not failures and not stopped and job.save and result.updates:
                # Say "committing" first: if the runner dies between the
                # write-back and the final record, the next runner checks
                # the store and records what really happened.
                try:
                    # For the record only: a store that cannot be read
                    # this instant must not fail the write-back itself.
                    before = self.project.store_values(job.campaign)
                except Exception:  # noqa: BLE001
                    before = None
                record["status"] = st.COMMITTING
                if before is not None:
                    # Kept with the status, so a runner settling a cut-off
                    # write-back can tell what it really changed.
                    record["before"] = {k: before.get(k) for k in result.updates}
                before = before or {}
                st.write_json(folder / st.RESULT_FILE, record, 30.0)
                try:
                    # A campaign's study writes its campaign's store.
                    changed = self.project.commit(dict(result.updates), job.campaign)
                    record["committed"] = dict(result.updates)
                    log.info("%s: wrote back %s", shown, sorted(result.updates))
                    # What the write actually changed (a backend that
                    # does not say: everything it was given).
                    self._note_commit(
                        dict(result.updates if changed is None else changed),
                        before,
                        job,
                        folder,
                        shown,
                    )
                except Exception as exc:  # noqa: BLE001
                    if self._landed(job, result.updates, before):
                        # Written, then the call failed (the worker died
                        # after the file was replaced): as when a runner
                        # stopped there, the store says what happened.
                        record["committed"] = dict(result.updates)
                        log.warning(
                            "%s: the write-back raised (%s: %s) after the "
                            "values were written; recorded as written",
                            shown,
                            type(exc).__name__,
                            exc,
                        )
                        self._note_commit(
                            dict(result.updates), before, job, folder, shown
                        )
                    else:
                        log.exception("%s: write-back failed", shown)
                        failures.append(
                            f"write-back failed: {type(exc).__name__}: {exc}"
                        )
            if not failures and not stopped and job.save:
                self._note_held(result, job, folder, shown)

        self._watcher = None
        ok = not failures
        record["status"] = st.DONE if ok else st.FAILED
        record["message"] = (
            "; ".join(failures) if failures else (result.message if result else "")
        )
        if stopped and ok:
            record["status"] = st.STUDY_STOPPED
        # One word for every reader: done, failed or stopped (and
        # "interrupted", written when a cut-off study is settled).
        record["outcome"] = watcher.outcome() if watcher.ended else record["status"]
        record["finished"] = st.now()
        # Up to 30 s: a scanner holding result.json must not turn a
        # written-back study into a crashed runner.
        st.write_json(folder / st.RESULT_FILE, st.finite(record), 30.0)
        final = self.queue.finish(folder, ok)
        log.log(
            logging.INFO if ok else logging.WARNING,
            "%s: %s%s",
            shown,
            record["status"],
            f" -- {record['message']}" if record["message"] else "",
        )
        return record["status"], final

    # -- log -------------------------------------------------------------

    def _open_log(self) -> None:
        # A file handler, not print: pyEPR replaces sys.stdout when the
        # first analysis starts, and every line printed after that is
        # lost (the TsTv2 study sequence of 2026-10-09 lost its stage headers).
        path = self.workspace.state_dir / st.LOG_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(path, encoding="utf-8")
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s %(levelname)s %(name)s: %(message)s",
                "%Y-%m-%d %H:%M:%S",
            )
        )
        root = logging.getLogger("qdesignoptimizer.orchestrator")
        root.addHandler(handler)
        root.setLevel(logging.INFO)
        self._handler = handler
        for project in self.workspace.projects.values():
            # A backend in a worker process logs there; send it here too.
            hook = getattr(project.backend, "log_to", None)
            if callable(hook):
                hook(path)

    def _close_log(self) -> None:
        if self._handler is not None:
            logging.getLogger("qdesignoptimizer.orchestrator").removeHandler(
                self._handler
            )
            self._handler.close()
            self._handler = None


ACTIVE_FILE = "active.json"


def check_queue(target: Project | Workspace) -> dict[str, list[str]]:
    """Every queued study's problems, objects rebuilt (no solve)."""
    workspace = target if isinstance(target, Workspace) else Workspace.of(target)
    found = {}
    for key in workspace.ids():
        project, job_id = workspace.locate(key)
        found[key] = project.problems(job_id, deep=True)
    return found


def configure_console_logging() -> None:
    """Mirror the runner's log to the real stderr (CLI use)."""
    stream = sys.__stderr__
    if stream is None:  # pythonw: no console at all
        return
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
    root = logging.getLogger("qdesignoptimizer.orchestrator")
    root.addHandler(handler)
    root.setLevel(logging.INFO)


def _sweep_log(folder: Path, line: str) -> None:
    """One line of a sweep's own ``study.log`` (each point has its own in
    ``point_NN/``); never fails the sweep."""
    try:
        with open(Path(folder) / "study.log", "a", encoding="utf-8") as handle:
            handle.write(f"{st.now()} {line}\n")
    except OSError:
        pass


def _last_iteration(folder: Path) -> dict:
    """A point's last iteration record (``iterations.json``): its
    parameters, capacitance matrices and design variables."""
    from .analysis import ITERATIONS_FILE

    path = Path(folder) / ITERATIONS_FILE
    if not path.exists():
        return {}
    try:
        records = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError):
        return {}
    if not records:
        return {}
    last = records[-1]
    return {
        k: last[k]
        for k in ("parameters", "units", "capacitance_matrices", "design_variables")
        if k in last
    }


def _duration(seconds: float) -> str:
    """``1h 10m``, ``25m``: a time left, roughly."""
    if seconds < 60:
        return "under a minute"
    minutes = int(round(seconds / 60))
    if minutes < 60:
        return f"{minutes}m"
    return f"{minutes // 60}h {minutes % 60:02d}m"


class _StopNow:
    """While one study runs: end its worker if ``stop --now`` is asked for
    or its ``timeout_hours`` pass. Disarmed (``done``) before the checks
    and the write-back. A backend that runs in this process cannot be
    ended: a stop then waits for the study, as a plain ``stop`` does."""

    def __init__(self, out: Path, backend, shown: str, timeout_s: float | None = None):
        import threading

        self.out, self.backend, self.shown = Path(out), backend, shown
        self.deadline = time.monotonic() + timeout_s if timeout_s else None
        self.timeout_s = timeout_s
        self.ended = False
        self.reason = ""
        self._quit = threading.Event()
        self._thread = threading.Thread(target=self._watch, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def done(self) -> None:
        self._quit.set()
        self._thread.join(5)

    def outcome(self) -> str:
        return st.TIMED_OUT if self.reason == "timeout" else "interrupted"

    def why(self) -> str:
        if self.reason == "timeout":
            return (
                f"timed out after {(self.timeout_s or 0) / 3600:g} h (timeout_hours): the "
                "study was cut off (Ansys was left alone and may still finish its "
                "solve, unused); requeue it to run it again"
            )
        return (
            "stopped now on request: the study was cut off (Ansys was left alone "
            "and may still finish its solve, unused); requeue it to run it again"
        )

    def _watch(self) -> None:
        said = False
        while not self._quit.wait(1.0):
            if st.stop_now_requested(self.out):
                reason = "stop"
            elif self.deadline is not None and time.monotonic() > self.deadline:
                reason = "timeout"
            else:
                continue
            end = getattr(self.backend, "terminate", None)
            if end is None:
                if not said:
                    log.warning(
                        "%s: %s, but the backend runs in the runner's process: "
                        "it cannot be cut off",
                        self.shown,
                        "stop now asked" if reason == "stop" else "its timeout passed",
                    )
                    said = True
                continue
            if end():
                self.ended, self.reason = True, reason
                log.warning(
                    "%s: %s",
                    self.shown,
                    "stopped now on request" if reason == "stop" else "timed out",
                )
                return
            # No worker this instant (between calls): try again.


def _keep_awake(on: bool) -> None:
    """Keep Windows from sleeping while the runner runs (a no-op
    elsewhere, or when it cannot be asked)."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        continuous, system = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(  # type: ignore[attr-defined]
            continuous | (system if on else 0)
        )
    except Exception:  # noqa: BLE001 -- staying awake is a courtesy
        pass


def _entry_edited(project, folder) -> bool:
    """Whether a claimed loop study's kind is being edited for the next
    rounds (it goes back, and runs once the edit is saved)."""
    from .loop import entry_lease

    try:
        job = load_job(folder, project.words)
    except Exception:  # noqa: BLE001 -- its own check reports it
        return False
    return bool(job.loop) and entry_lease(project, job.loop) is not None
