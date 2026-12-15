"""When a project's code changes while a study sequence is half run.

A project names its code (``code_files()`` on the backend: for QDO the
chip's ``design.py``, ``names.py``, its ``orchestrator.py`` ... and the files
these import). Every run records the version of that code it ran with
(``code`` in result.json, a hash of the files' contents; the files
themselves are in its ``code/``, see ``kept_code.py``).

* A study on its own just runs on the code there is when it starts: the
  runner reloads the project's code before the next study whenever it
  changed.
* A study sequence half run on older code is held back -- the studies
  after it move up -- until someone decides, for that sequence:

  - **continue**: the rest runs on the new code;
  - **restart**: the rest goes on hold, and the whole sequence is queued
    again as a new one (``s008`` for ``s007``; same name, same files, each
    study noting ``restarted_from: s007``), to run on the new code from
    its start. The runs of ``s007`` stay, as the record of the old code.

The decisions are kept in ``out/code_decisions.json``: ``{s007: {choice,
code, at}}``. A "continue" holds for the code it was given for: another
change asks again.
"""

from __future__ import annotations

import hashlib
import os
import re
import time
from pathlib import Path
from typing import Any

from . import state as st
from .job import JOB_FILE, Job, dump_yaml, load_job
from .lease import LeaseHeld, release_lease, take_lease
from .queue import INPUTS, QueueError, load_job_from, started_key

DECISIONS_FILE = "code_decisions.json"
CONTINUE, RESTART = "continue", "restart"


#: How long the list of a project's code files is kept: asking a backend
#: in a worker process is a round trip, and the list hardly changes. It is
#: asked again before a study starts and before a copy is kept
#: (``code_hashes(fresh=True)``).
FILES_KEPT_S = 30.0
#: In a copy of the code (``kept_code.py``): the list of its files, and the
#: files from outside the project.
LIST_FILE = "files.json"
IMPORTED = "imported"


def code_names(project) -> dict[str, str]:
    """The files of a project's code (none when its backend names none),
    each with its name in a copy of the code, in the order of those names:
    the project's own as they lie in it (``simulations/orchestrator.py``), the
    others as they are imported (``imported/coupler/pads.py``). A project
    that is moved has the same names in the same order."""
    kept = project.__dict__.get("_code_files")
    if kept is not None and time.monotonic() - kept[0] < FILES_KEPT_S:
        return dict(kept[1])
    try:
        hook = getattr(project.backend, "code_files", None)
        files = {str(Path(p)) for p in (hook() if hook is not None else None) or []}
        hook = getattr(project.backend, "code_names", None)
        known = dict((hook() if hook is not None else None) or {})
    except Exception:  # noqa: BLE001 -- asked again next time
        # Not known this instant (a worker restarting): the last list
        # there was (kept apart: the one above is dropped when the code
        # changes), rather than "no code", which would let a held
        # sequence run on. Asked again only as the list would be: a
        # worker that is asked starts again, which takes seconds.
        known = dict(project.__dict__.get("_code_files_known") or {})
        project.__dict__["_code_files"] = (time.monotonic(), known)
        return dict(known)
    root = Path(project.root).resolve()
    out: dict[str, str] = {}
    taken = {LIST_FILE}
    for text in sorted(files, key=lambda t: (root not in Path(t).parents, t)):
        path = Path(text)
        own = root in path.parents
        base = path.relative_to(root).as_posix() if own else known.get(text, path.name)
        name, n = base if own else f"{IMPORTED}/{base}", 2
        while name.lower() in taken:
            # Two of one name, from two folders.
            name, n = f"{n}/{base}" if own else f"{IMPORTED}_{n}/{base}", n + 1
        taken.add(name.lower())
        out[text] = name
    out = dict(sorted(out.items(), key=lambda item: item[1]))
    project.__dict__["_code_files"] = (time.monotonic(), out)
    project.__dict__["_code_files_known"] = out
    return dict(out)


def code_hashes(project, fresh: bool = False) -> dict[str, str]:
    """``{file: short hash of its contents}`` of a project's code, in the
    order of ``code_names``. A file is read again only when its size or
    time changed, or it changed in the last 2 s. ``fresh``: the list of the
    files is asked again too, for what is to be recorded: a file made after
    the one that imports it is in none kept from before."""
    if fresh:
        project.__dict__.pop("_code_files", None)
    out = _hashes(project)
    if out != project.__dict__.get("_code_last"):
        # An edited file may import others now: the list is asked again,
        # or the code would seem to change a second time later on.
        project.__dict__.pop("_code_files", None)
        out = project.__dict__["_code_last"] = _hashes(project)
    return dict(out)


def _hashes(project) -> dict[str, str]:
    cache: dict[str, tuple] = project.__dict__.setdefault("_code_cache", {})
    out = {}
    for path in map(Path, code_names(project)):
        try:
            stat = path.stat()
        except OSError:
            out[str(path)] = "missing"
            continue
        stamp = (stat.st_mtime_ns, stat.st_size)
        known = cache.get(str(path))
        # A file's time moves in steps (~16 ms on Windows): one written
        # just now may change again under the same time and size.
        recent = time.time() - stat.st_mtime < 2.0
        if known is None or known[0] != stamp or recent:
            try:
                digest = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
            except OSError:  # being saved, or held by a scanner: next time
                out[str(path)] = "unreadable"
                continue
            known = cache[str(path)] = (stamp, digest)
        out[str(path)] = known[1]
    return out


def code_version(project, fresh: bool = False) -> str:
    """One short hash of all of a project's code ("" when it names none)."""
    return version_of(code_hashes(project, fresh))


def version_of(hashes: dict[str, str]) -> str:
    """The short hash of a ``code_hashes`` result ("" for none), in its
    order: two files of one name that swap contents are other code. The
    same files under other names (moved) give another version, which
    ``kept_code.same_code`` finds to be the same code."""
    if not hashes:
        return ""
    text = "\n".join(f"{Path(k).name} {v}" for k, v in hashes.items())
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def changed_files(before: dict[str, str], after: dict[str, str]) -> list[str]:
    """The names of the files that differ between two ``code_hashes``."""
    return sorted(
        Path(k).name for k in set(before) | set(after) if before.get(k) != after.get(k)
    )


def sequence_of(job: Job) -> str:
    """The study sequence a study belongs to (``s007``), or its loop
    (``L03``), "" for none."""
    if job.loop:
        return str(job.loop.get("id") or "")
    return str((job.sequence or {}).get("id") or "")


def _runs(project, sequence: str) -> list[Path]:
    """The completed folders of a sequence's studies, oldest first."""
    return sorted(project.queue.runs_of_sequence(sequence), key=started_key)


def ran_with(project, sequence: str) -> set[str]:
    """The code versions a sequence's studies have run with so far."""
    return {
        str(st.result_of(p).get("code"))
        for p in _runs(project, sequence)
        if st.result_of(p).get("code")
    }


def decisions(project) -> dict[str, dict]:
    """``{sequence: {choice, code, at}}``."""
    found = st.read_json(project.out / DECISIONS_FILE)
    return found if isinstance(found, dict) else {}


def hold_reason(project, job: Job, current: str | None = None) -> str:
    """Why a study waits for a decision on its sequence ("" if it may
    run): its sequence ran in part on other code than there is now."""
    sequence = sequence_of(job)
    if not sequence:
        return ""
    current = code_version(project) if current is None else current
    if not current:
        return ""
    from .kept_code import same_code

    def same(version: str) -> bool:
        # Compared through the copies when the versions differ: a file
        # only moved is the same code.
        return version == current or (
            current == code_version(project) and same_code(project, version)
        )

    before = ran_with(project, sequence)
    if not before or all(same(v) for v in before):
        return ""
    decided = decisions(project).get(sequence) or {}
    if decided.get("choice") == CONTINUE and same(str(decided.get("code") or "")):
        return ""
    return (
        f"the code changed since {sequence} began: continue it on the new "
        f"code or restart it"
    )


def waiting(project) -> dict[str, list[str]]:
    """``{sequence: [queued ids]}`` of the sequences held for a decision."""
    current = code_version(project)
    out: dict[str, list[str]] = {}
    seen: dict[str, str] = {}
    for job_id in project.queue.ids():
        try:
            job = load_job(project.queue.folder(job_id), project.words)
        except Exception:  # noqa: BLE001 -- its own check reports it
            continue
        sequence = sequence_of(job)
        if not sequence:
            continue
        if sequence not in seen:
            seen[sequence] = hold_reason(project, job, current)
        if seen[sequence]:
            out.setdefault(sequence, []).append(job_id)
    return out


def went_on(project, sequence: str) -> str:
    """What a decision that queued no new sequence did, for people."""
    again = (decisions(project).get(sequence) or {}).get("restarted_round")
    if again:
        return f"{sequence}: round {again} starts again on the new code"
    return f"{sequence} continues on the new code"


def decide(project, sequence: str, choice: str, workspace=None) -> list[str]:
    """Continue or restart a sequence held for a code change. Returns the
    ids of the new sequence's studies for ``restart`` ([] for continue,
    and for a loop, which starts its round again: ``went_on``).

    Raises:
        QueueError: For an unknown choice, or a sequence that has
            nothing left to run.
    """
    if choice not in (CONTINUE, RESTART):
        raise QueueError(f"choose {CONTINUE} or {RESTART}, not {choice!r}")
    from .kept_code import keep_now

    # Kept, so the decision still holds once a file is only moved.
    current = keep_now(project, f"{sequence}: {choice}") or code_version(
        project, fresh=True
    )
    record: dict[str, Any] = {"choice": choice, "code": current, "at": st.now()}
    made: list[str] = []
    from .loop import is_loop_id, restart_round

    if choice == RESTART and is_loop_id(sequence):
        # A loop restarts its round, not the whole loop: the hold is
        # released as "continue", noting the restart.
        state_round = restart_round(project, sequence, workspace)
        record = {**record, "choice": CONTINUE, "restarted_round": state_round}
        choice = CONTINUE
    if choice == RESTART:
        made, skipped = restart(project, sequence)
        record["as"] = sequence_of(project.job(made[0])) if made else ""
        if skipped:
            record["not_repointed"] = skipped
    with st.order_guard():
        found = decisions(project)
        found[sequence] = record
        st.write_json(project.out / DECISIONS_FILE, found)
    return made


def _files(folder: Path) -> dict[str, str]:
    return {
        p.name: p.read_text(encoding="utf-8")
        for p in folder.iterdir()
        if p.is_file() and p.name != JOB_FILE and not p.name.startswith(".")
    }


def _members(project, sequence: str) -> tuple[dict[int, tuple], list[str], dict]:
    """A sequence's studies by entry: ``{n: (job, files)}`` -- the last
    run for those that ran, else the queued or held one -- the ids still
    queued, and ``{any id it went by: n}``."""
    prefix = f"{sequence}-"
    entries: dict[int, tuple] = {}
    queued: list[str] = []
    known: dict[str, int] = {}
    unreadable: list[str] = []

    def take(job: Job, files: dict[str, str]) -> None:
        n = int((job.sequence or {}).get("entry") or 0)
        if n:
            entries[n] = (job, files)
            known[job.id] = n
            known[re.sub(r"_r\d+$", "", job.id)] = n

    for path in _runs(project, sequence):
        try:
            take(load_job_from(path / INPUTS, project.words), _files(path / INPUTS))
        except Exception:  # noqa: BLE001 -- refused below, by name
            unreadable.append(path.name)
    for source, still in ((project.hold, False), (project.queue, True)):
        for job_id in source.ids():
            if not job_id.startswith(prefix):
                continue
            folder = source.folder(job_id)
            try:
                take(load_job(folder, project.words), _files(folder))
            except Exception:  # noqa: BLE001 -- refused below, by name
                unreadable.append(job_id)
                continue
            if still:
                queued.append(job_id)
    if unreadable:
        raise QueueError(
            f"{sequence} cannot be restarted: "
            + ", ".join(unreadable)
            + " cannot be read (a job.yaml with problems, or a file that is "
            "not text); fix or remove it first"
        )
    return entries, queued, known


def not_repointed(project, sequence: str) -> list[str]:
    """The studies outside a restarted sequence still needing its old
    studies: they were being edited when it restarted."""
    return list((decisions(project).get(sequence) or {}).get("not_repointed") or [])


def restart(project, sequence: str) -> tuple[list[str], list[str]]:
    """Queue a sequence again from its start as a new sequence, and put
    what is left of the old one on hold. Returns the new ids, and the
    studies outside it whose needs could not be pointed at them (being
    edited meanwhile).

    Raises:
        QueueError: If the sequence has no studies, or one cannot be
            queued (then nothing is).
    """
    entries, queued, known = _members(project, sequence)
    if not entries:
        raise QueueError(f"{sequence} has no studies to restart")
    with st.order_guard():  # no other sequence gets the same sNN meanwhile
        new_sequence = project.queue.next_sequence_id()
        taken = project.queue.taken()
        ids: dict[int, str] = {}
        for n, (job, _) in sorted(entries.items()):
            base = project.queue.new_id(
                job.task, new_sequence, (job.sequence or {}).get("name", "")
            )
            new, k = base, 2
            while new in taken or new in ids.values():
                new, k = f"{base}_{k}", k + 1
            ids[n] = new
        made: list[str] = []
        try:
            for n, (job, files) in sorted(entries.items()):
                job.id = ids[n]
                job.sequence = {**(job.sequence or {}), "id": new_sequence}
                job.needs = [ids.get(known.get(i, 0), i) for i in job.needs]
                job.needs_named = {
                    k: ids.get(known.get(i, 0), i) for k, i in job.needs_named.items()
                }
                job.created = st.now()
                job.raw.pop("requeued_from", None)
                job.raw["restarted_from"] = sequence
                project.queue.add(job, files, project.words)
                made.append(job.id)
        except BaseException:
            for job_id in made:
                try:
                    project.queue.remove(job_id)
                except QueueError:
                    pass
            raise
    for job_id in queued:
        try:
            project.park(job_id)
        except QueueError:
            pass  # taken by a runner meanwhile: it runs
    skipped = _retarget_needs(
        project, sequence, {old: ids[n] for old, n in known.items()}
    )
    return made, skipped


def _retarget_needs(project, sequence: str, renamed: dict[str, str]) -> list[str]:
    """Point studies outside a restarted sequence that need one of its
    studies at the new copy: the old one is on hold now and would keep
    them waiting. Each is written under a lease, so an editor's save
    never puts the old id back; those being edited are left as they are
    and returned."""
    skipped: list[str] = []
    holder = f"restart#{os.getpid()}"
    prefix = (f"{sequence}-", *(f"{new.split('-', 1)[0]}-" for new in renamed.values()))
    for source in (project.queue, project.hold):
        for job_id in source.ids():
            if job_id.startswith(prefix):
                continue
            try:
                job = load_job(source.folder(job_id), project.words)
            except Exception:  # noqa: BLE001 -- its own check reports it
                continue
            if not renamed.keys() & {*job.needs, *job.needs_named.values()}:
                continue
            folder = source.folder(job_id)
            try:
                take_lease(folder, f"the restart of {sequence}", 30.0, holder)
            except (LeaseHeld, st.LockHeld):  # being edited, or busy
                skipped.append(job_id)
                continue
            except OSError:
                continue  # taken by a runner meanwhile
            try:
                job = load_job(folder, project.words)  # as it is now
                job.needs = [renamed.get(n, n) for n in job.needs]
                job.needs_named = {
                    k: renamed.get(n, n) for k, n in job.needs_named.items()
                }
                source.write_file(
                    job_id, JOB_FILE, dump_yaml(job.to_raw(project.words))
                )
            except Exception:  # noqa: BLE001 -- taken meanwhile, or held open
                if folder.is_dir():
                    skipped.append(job_id)
            finally:
                release_lease(folder, holder)
    return skipped
