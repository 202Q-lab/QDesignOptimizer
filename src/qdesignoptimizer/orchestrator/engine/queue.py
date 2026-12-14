"""The folder queue: ``<out>/queue/`` and ``<out>/completed/``.

::

    <out>/queue/order.json                 run order (ids)
    <out>/queue/<id>/job.yaml              one study: its queue entry, plus
                                           its backend files
    <out>/completed/<id>_<start>[_failed]/
        the same files as resolved at start, inputs/ (as queued),
        resolved/ (as filled in from the project, before the solve),
        result.json, and whatever the solve wrote

An id is ``s007-tune_ATS1-ats1_eigenmode`` (study sequence s007, called
tune_ATS1; the study) or ``x-a7f3-ats1_eigenmode`` (queued on its
own). A completed folder is the id, then its start time, so sorting
``completed/`` by name in Explorer groups each study sequence's studies, with
the ones run on their own after them. A study folder moves to
``completed/`` when it starts, so the solver writes its outputs straight
into the folder they stay in; a failed one is renamed ``..._failed``.

Every change to the queue is a folder operation plus one rewrite of
``order.json``, which is the only file the GUI and the runner both
write; it is written atomically.
"""

from __future__ import annotations

import os
import re
import secrets
import shutil
import time
from pathlib import Path

import yaml

from . import state as st
from .job import (
    FAILED,
    JOB_FILE,
    Job,
    completed_name,
    dump_yaml,
    is_completed_name,
    job_file,
    parse_completed,
    parse_job,
)

ORDER_FILE = "order.json"
INPUTS = "inputs"
RESOLVED = "resolved"
#: The folder of studies on hold, next to ``queue/``.
HOLD = "hold"
CLAIMED = ".claimed-"
_SEQUENCE = re.compile(r"^s(\d+)-")
_REQUEUED = re.compile(r"_r\d+$")
#: The completed studies a starting runner looks through for ones cut
#: off: one runs at a time and each start settles what it finds, so
#: only the last few started can be.
LAST_STARTED = 100


# Defined in state (its order lock raises one when busy); kept here too.
QueueError = st.QueueError


def _rename(source: Path, dest: Path, tries: int = 50) -> None:
    """Rename a folder, retrying while Windows refuses.

    A folder whose files were just written is often held open for a
    moment by the virus scanner or the indexer, and the rename then
    fails with "Access is denied" (seen on the first test of this
    queue). Up to ~5 s of retries; the last refusal is raised.
    """
    for attempt in range(tries):
        try:
            source.rename(dest)
            return
        except PermissionError:
            if attempt == tries - 1:
                raise
            time.sleep(0.1)


#: Names Windows keeps for devices, with any extension.
_DEVICES = re.compile(r"^(con|prn|aux|nul|com\d|lpt\d)(\..*)?$", re.IGNORECASE)


def is_name(name: str) -> bool:
    """Whether ``name`` is one folder's or file's name, on Windows too:
    no path (``a/b``, ``..``), no drive or stream (``D:x``, ``x:y``), no
    device (``CON``) and nothing Windows would rename (a trailing dot or
    space)."""
    text = str(name)
    return not (
        text.strip() in ("", ".", "..")
        or re.search(r'[/\\:*?"<>|\x00-\x1f]', text)
        or text != text.strip()
        or text.endswith(".")
        or _DEVICES.match(text)
    )


def check_id(job_id: str) -> None:
    """Refuse an id that is not one folder's name.

    Raises:
        QueueError: For an empty one, ``.``, ``..`` or a path.
    """
    if not is_name(job_id):
        raise QueueError(f"{str(job_id)!r} is not a study's id")


def slug(text: str) -> str:
    """A folder-name-safe, lower-case form of ``text``."""
    return re.sub(r"[^0-9a-zA-Z]+", "_", text).strip("_").lower()


def sequence_tag(name: str, length: int = 32) -> str:
    """A study sequence's name as it goes into its studies' ids: folder-safe,
    case kept, at most ``length`` characters."""
    tag = re.sub(r"[^0-9a-zA-Z]+", "_", str(name or "")).strip("_")
    return tag[:length].rstrip("_")


class FolderQueue:
    """The queue and completed folders of one project.

    Args:
        out_dir: The project's ``out`` folder.
    """

    def __init__(self, out_dir: Path):
        self.out = Path(out_dir)
        self.queue_dir = self.out / "queue"
        #: Studies on hold: kept out of the run order until moved back.
        self.hold_dir = self.out / HOLD
        self.completed_dir = self.out / "completed"
        #: ``completed/`` as last listed, and when it had changed then.
        self._listed: tuple[int, tuple] | None = None
        self.removed_dir = self.out / "removed"

    # -- reading ---------------------------------------------------------

    def ids(self) -> list[str]:
        """Queued ids in run order.

        ``order.json`` sets the order. A folder it does not list (made
        by hand) goes at the end, by name; a listed id whose folder is
        gone is dropped.
        """
        if not self.queue_dir.is_dir():
            return []
        # scandir: the GUI lists the queue every 2 s, and on Windows an
        # entry's is_dir() costs no extra call to the disk.
        with os.scandir(self.queue_dir) as entries:
            folders = sorted(
                e.name
                for e in entries
                if not e.name.startswith(".")
                and e.is_dir()
                and os.path.isfile(os.path.join(e.path, JOB_FILE))
            )
        listed = self._order_ids()
        order = [i for i in listed if i in folders]
        return order + [f for f in folders if f not in order]

    def _order_ids(self) -> list:
        """``order.json``'s ids; none when it does not read (damaged, or
        not a list): the studies are then in the order of their names,
        and the next write of the order mends the file."""
        try:
            listed = st.read_json(self.queue_dir / ORDER_FILE)
        except (OSError, ValueError):
            return []
        if not isinstance(listed, list):
            return []
        return [i for i in listed if isinstance(i, str)]

    def folder(self, job_id: str) -> Path:
        """The queued folder of an id.

        Raises:
            QueueError: For one that names no folder in it: an empty id
                would be the whole queue.
        """
        check_id(job_id)
        return self.queue_dir / job_id

    def claimed_ids(self) -> set[str]:
        """The ids a runner holds claimed (checking them before a start)."""
        if not self.queue_dir.is_dir():
            return set()
        return {
            p.name[len(CLAIMED) :]
            for p in self.queue_dir.iterdir()
            if p.name.startswith(CLAIMED)
        }

    def write_order(self, order: list[str]) -> None:
        """Write ``order.json`` as ``order``, keeping every claimed id
        where it was listed: a claimed study is out of ``ids()`` only
        while the runner checks it, and goes back to the queue, at its
        place, if it may not start (a failed check, a hold). Call holding
        ``order_guard()``."""
        listed = self._order_ids()
        st.write_json(
            self.queue_dir / ORDER_FILE,
            keep_listed(list(order), listed, self.claimed_ids()),
        )

    def completed(self, limit: int | None = None) -> list[Path]:
        """Completed study folders, newest first (by start time, not by
        name: the name sorts by study sequence)."""
        runs = self._listing()[0]
        return list(runs[:limit] if limit else runs)

    def runs_of(self, job_id: str) -> list[Path]:
        """The completed folders of a study and of its requeued copies
        (``<id>_rN``), newest first."""
        return list(self._listing()[1].get(job_id, ()))

    def runs_of_sequence(self, sequence: str) -> list[Path]:
        """The completed folders of a study sequence's (``s007``) or a
        loop's (``L03``) studies, newest first."""
        return list(self._listing()[2].get(sequence, ()))

    def _listing(self) -> tuple[list[Path], dict, dict]:
        """``completed/`` as it is: every study's folder, newest first;
        the folders by study id; by sequence id. Kept until the folder
        changes: the GUI and the runner ask every few seconds, for every
        queued study, and the folder only grows."""
        try:
            changed = os.stat(self.completed_dir).st_mtime_ns
        except OSError:
            return [], {}, {}
        kept = self._listed
        if kept is not None and kept[0] == changed:
            return kept[1]
        with os.scandir(self.completed_dir) as entries:
            names = [
                e.name for e in entries if is_completed_name(e.name) and e.is_dir()
            ]
        names.sort(key=lambda n: (parse_completed(n)[1], n), reverse=True)
        runs = []
        by_id: dict[str, list[Path]] = {}
        by_sequence: dict[str, list[Path]] = {}
        for name in names:
            path = self.completed_dir / name
            runs.append(path)
            job_id = parse_completed(name)[0]
            for one in {job_id, _REQUEUED.sub("", job_id)}:
                by_id.setdefault(one, []).append(path)
            by_sequence.setdefault(job_id.partition("-")[0], []).append(path)
        found = (runs, by_id, by_sequence)
        # Two changes within a tick of the clock leave the same time: one
        # that has just changed is listed again next time.
        if abs(time.time_ns() - changed) > 2_000_000_000:
            self._listed = (changed, found)
        return found

    def taken(self) -> set[str]:
        """Every id ever used here: queued, being started, completed or
        removed. Ids are never reused, so a study sequence queued again after
        its studies were removed gets a new number."""
        ids = set(self.ids()) | self.claimed_ids()
        # Queued and on hold alike, whichever folder this queue reads: a
        # study moves between the two under its id.
        for folder in (self.out / "queue", self.hold_dir):
            if folder.is_dir():
                for p in folder.iterdir():
                    if p.name.startswith(CLAIMED):
                        ids.add(p.name[len(CLAIMED) :])
                    elif p.is_dir() and not p.name.startswith("."):
                        ids.add(p.name)
        # By name alone: its result need not be read, of thousands.
        ids.update(parse_completed(p.name)[0] for p in self.completed())
        if self.removed_dir.is_dir():
            for path in self.removed_dir.iterdir():
                parts = path.name.split("_", 1)
                if len(parts) == 2:
                    ids.add(parts[1])
        return ids

    def next_sequence_id(self) -> str:
        """``s<NNN>``, one past the highest ever used (``taken``).

        Three digits so that ids sort as text up to s999 (``ls``, ``dir``);
        past that the number is read as a number."""
        highest = 0
        for job_id in self.taken():
            match = _SEQUENCE.match(job_id)
            if match:
                highest = max(highest, int(match.group(1)))
        return f"s{highest + 1:03d}"

    def new_id(
        self,
        task: str,
        sequence: str = "",
        sequence_name: str = "",
    ) -> str:
        """A fresh id for a study of ``task``: in a study sequence
        ``s<NNN>-<sequence>-<study>``, else ``x-<hex>-<study>``. The
        same study twice in one study sequence gets ``_2``."""
        taken = self.taken()
        # Never ending like a requeued copy's (``_r2``): a study of
        # resonator 2 would be read as a copy of another.
        name = re.sub(r"_(r\d+)$", r"-\1", slug(task))
        if sequence:
            tag = sequence_tag(sequence_name)
            base = f"{sequence}-{tag}-{name}" if tag else f"{sequence}-{name}"
            job_id, n = base, 2
            while job_id in taken:
                job_id, n = f"{base}_{n}", n + 1
            return job_id
        while True:
            job_id = f"x-{secrets.token_hex(2)}-{name}"
            if job_id not in taken:
                return job_id

    # -- editing ---------------------------------------------------------

    def save_order(self, order: list[str]) -> None:
        """Write the run order.

        Raises:
            QueueError: If ``order`` is not exactly the queued ids.
        """
        with st.order_guard():
            current = self.ids()
            if sorted(order) != sorted(current) or len(set(order)) != len(order):
                raise QueueError("the queue changed meanwhile; reloaded")
            self.write_order(list(order))

    def add(
        self,
        job: Job,
        files: dict[str, str],
        words,
        position: int | None = None,
    ) -> Path:
        """Create a queued study folder and put it in the order.

        Built under a dot-name and renamed into place, so the runner
        never sees half a folder.
        """
        target = self.folder(job.id)
        if target.exists():
            raise QueueError(f"{job.id} is already queued")
        self.queue_dir.mkdir(parents=True, exist_ok=True)
        building = self.queue_dir / f".new-{job.id}"
        if building.exists():
            shutil.rmtree(building)
        building.mkdir()
        (building / JOB_FILE).write_text(dump_yaml(job.to_raw(words)), encoding="utf-8")
        for name, text in files.items():
            (building / name).write_text(text, encoding="utf-8")
        with st.order_guard():
            _rename(building, target)
            order = [i for i in self.ids() if i != job.id]
            order.insert(len(order) if position is None else position, job.id)
            self.write_order(order)
        return target

    def remove(self, job_id: str) -> Path:
        """Take a study out of the queue. Its folder is moved to
        ``<out>/removed/`` rather than deleted, so an edit is never lost
        by a misclick."""
        source = self.folder(job_id)
        if not source.is_dir():
            raise QueueError(f"{job_id} is not queued")
        self.removed_dir.mkdir(parents=True, exist_ok=True)
        stamp = st.stamp()
        dest, n = self.removed_dir / f"{stamp}_{job_id}", 2
        while dest.exists():  # a loop's study made again twice in a second
            dest, n = self.removed_dir / f"{stamp}-{n}_{job_id}", n + 1
        with st.order_guard():
            try:
                _rename(source, dest)
            except FileNotFoundError as exc:
                # Claimed by a runner between the check and the rename.
                raise QueueError(
                    f"{job_id} was just taken by the runner; nothing was removed"
                ) from exc
            except OSError as exc:  # a file held open for the whole retry
                raise QueueError(
                    f"{job_id} could not be removed ({type(exc).__name__}: {exc})"
                ) from exc
            self.write_order([i for i in self.ids() if i != job_id])
        return dest

    def write_file(self, job_id: str, name: str, text: str) -> None:
        """Replace one file of a queued study (the GUI's editor)."""
        folder = self.folder(job_id)
        if not folder.is_dir():
            raise QueueError(f"{job_id} is not queued")
        if not is_name(name) or name.startswith("."):
            raise QueueError(f"{name!r} is not a file name")
        path = folder / name
        try:
            st.write_text(path, text, 3.0, new_folder=False)
        except FileNotFoundError as exc:
            # Claimed, put on hold or queued meanwhile: the folder moved.
            raise QueueError(f"{job_id} moved meanwhile; nothing saved") from exc

    def delete_file(self, job_id: str, name: str) -> None:
        """Delete an optional file, so it is pulled from the project.

        Raises:
            QueueError: If the study is no longer queued (claimed by a
                runner meanwhile): the deletion would not count, so it
                must not be reported as done.
        """
        folder = self.folder(job_id)
        if not folder.is_dir():
            raise QueueError(f"{job_id} is not queued")
        if not is_name(name) or name.startswith("."):
            raise QueueError(f"{name!r} is not a file name")
        try:
            (folder / name).unlink()
        except FileNotFoundError:
            pass
        if not folder.is_dir():
            # Claimed between the check above and the unlink: whether
            # the runner took the folder before or after the file went
            # cannot be told, so say so rather than "nothing was deleted".
            raise QueueError(
                f"{job_id} was just taken by the runner; it may run with or "
                f"without {name} (see its inputs/ once it starts)"
            )

    # -- running ---------------------------------------------------------

    def claim(self, job_id: str) -> Path:
        """Take the study out of the GUI's reach before checking it.

        The folder is renamed to ``.claimed-<id>``: ``ids()`` no longer
        lists it and every edit of it is refused, so what the runner
        checks is what it runs. ``release`` puts it back, at its place:
        ``order.json`` is not written here (``write_order``).
        """
        source = self.folder(job_id)
        if not source.is_dir():
            raise QueueError(f"{job_id} is not queued")
        claimed = self.queue_dir / f"{CLAIMED}{job_id}"
        try:
            _rename(source, claimed)
        except FileNotFoundError as exc:
            # Removed in the GUI between the check above and the rename.
            raise QueueError(f"{job_id} is no longer queued") from exc
        return claimed

    def release(self, claimed: Path, job_id: str) -> None:
        """Return a claimed study to the queue, where it was."""
        self.clear_stray(job_id)
        # Under the order's lock: an add, move or removal that listed the
        # queue while this one was claimed writes its order first, with
        # this one kept at its place, and not after, without it.
        try:
            with st.order_guard():
                _rename(Path(claimed), self.folder(job_id))
                return
        except st.QueueBusy:
            pass  # better back at the end of the queue than left claimed
        _rename(Path(claimed), self.folder(job_id))

    def cut_off(self) -> list[Path]:
        """Completed studies a runner left unfinished: ``result.json``
        says running or committing, or was never written although the
        study had started (``inputs/`` exists). Among the last started
        (``LAST_STARTED``)."""
        found = []
        for path in self.completed(LAST_STARTED):
            if path.name.endswith(FAILED):
                continue
            record = st.result_of(path)
            status = record.get("status")
            if status in (st.RUNNING, st.COMMITTING) or (
                not record and (path / INPUTS).is_dir()
            ):
                found.append(path)
        return found

    def clear_stray(self, job_id: str) -> None:
        """Move a folder that has the study's name but no ``job.yaml``
        (something wrote a file there after the study had moved) to
        ``<out>/removed/``: the study could not come back to its place."""
        folder = self.folder(job_id)
        if not folder.is_dir() or job_file(folder).exists():
            return
        self.removed_dir.mkdir(parents=True, exist_ok=True)
        stamp, n = st.stamp(), 1
        dest = self.removed_dir / f"{stamp}_{job_id}"
        while dest.exists():
            n += 1
            dest = self.removed_dir / f"{stamp}-{n}_{job_id}"
        _rename(folder, dest)

    def recover_claimed(self) -> list[str]:
        """Release every claimed study (call only while holding the
        runner lock: then no claim belongs to a live runner)."""
        if not self.queue_dir.is_dir():
            return []
        recovered = []
        for path in sorted(self.queue_dir.iterdir()):
            if path.is_dir() and path.name.startswith(CLAIMED):
                job_id = path.name[len(CLAIMED) :]
                if not job_file(self.folder(job_id)).exists():
                    self.release(path, job_id)
                    recovered.append(job_id)
        return recovered

    def start(self, claimed: Path, job_id: str) -> Path:
        """Move a claimed study to ``completed/`` under its start time.

        A copy of the files exactly as queued goes to ``inputs/`` first,
        so ``requeue`` can restore them however the run fills them in.
        If the move fails, that copy is removed again, so a later start
        does not carry files deleted meanwhile.
        """
        source = Path(claimed)
        inputs = source / INPUTS
        if inputs.exists():
            shutil.rmtree(inputs)
        inputs.mkdir()
        for path in source.iterdir():
            if path.is_file() and not path.name.startswith("."):
                shutil.copy2(path, inputs / path.name)
        self.completed_dir.mkdir(parents=True, exist_ok=True)
        stamp = st.stamp()
        dest = self.completed_dir / completed_name(job_id, stamp)
        n = 2
        while dest.exists():
            dest = self.completed_dir / completed_name(job_id, f"{stamp}-{n}")
            n += 1
        try:
            _rename(source, dest)
        except OSError:
            shutil.rmtree(inputs, ignore_errors=True)
            raise
        return dest

    def finish(self, folder: Path, ok: bool) -> Path:
        """Rename a failed study ``..._failed``; returns where it is.

        If Windows refuses the rename (a file still held open), the
        name stays and ``result.json`` says ``failed`` all the same.
        """
        folder = Path(folder)
        if ok or folder.name.endswith(FAILED):
            return folder
        dest = folder.with_name(folder.name + FAILED)
        try:
            _rename(folder, dest, tries=30)
            return dest
        except OSError:
            return folder

    def snapshot_resolved(self, folder: Path) -> None:
        """Copy a started study's files, as filled in from the project,
        to ``resolved/``: what it ran with. Taken before the solve,
        which may write into the same files."""
        folder = Path(folder)
        resolved = folder / RESOLVED
        if resolved.exists():
            shutil.rmtree(resolved)
        resolved.mkdir()
        for path in folder.iterdir():
            if (
                path.is_file()
                and not path.name.startswith(".")
                and path.name != st.RESULT_FILE
            ):
                shutil.copy2(path, resolved / path.name)

    def requeue(
        self,
        completed: Path,
        words,
        position: int | None = None,
    ) -> str:
        """Put a completed study back in the queue: a fresh copy of its
        files as it was queued, so whatever it left to the project (design
        variables, parameter targets) is pulled again when it starts.
        Returns the new id.

        Args:
            completed: The completed study's folder.
            words: The backend's words.
            position: Where in the queue; None: at its end.
        """
        completed = Path(completed)
        inputs = completed / INPUTS
        if not job_file(inputs).exists():
            raise QueueError(f"{completed.name} has no inputs/ to requeue")
        try:
            old = load_job_from(inputs, words)
        except (ValueError, OSError, yaml.YAMLError) as exc:
            raise QueueError(
                f"{completed.name}/inputs cannot be requeued: {exc}"
            ) from exc
        # Strip an "_rN" only from an id that came from a requeue: a task
        # slug can end in "_r2" of its own.
        base = re.sub(r"_r\d+$", "", old.id) if old.raw.get("requeued_from") else old.id
        taken = self.taken()
        n = 2
        new_id = f"{base}_r{n}"
        while new_id in taken:
            n += 1
            new_id = f"{base}_r{n}"
        old.id = new_id
        old.raw["requeued_from"] = completed.name
        files = {
            p.name: p.read_text(encoding="utf-8")
            for p in inputs.iterdir()
            if p.is_file() and p.name != JOB_FILE
        }
        self.add(old, files, words, position=position)
        return new_id


def started_key(folder: Path) -> tuple:
    """Sort key of a completed folder: its start time (from its name, as
    an instant), then when its result was last written -- two studies (of
    different projects, or a study and its requeued copy) can start in
    the same second."""
    try:
        written = (folder / st.RESULT_FILE).stat().st_mtime_ns
    except OSError:
        written = 0
    stamp = parse_completed(folder.name)[1]
    return _start_instant(folder, stamp), stamp, written


def _start_instant(folder: Path, stamp: str) -> float:
    """The epoch time of a folder's start stamp (local time). In the hour
    that daylight saving time repeats a stamp is two instants: the run's
    own ``started_at`` then says which."""
    try:
        when = time.strptime(stamp[:19], "%Y-%m-%dT%H-%M-%S")
    except ValueError:
        return 0.0
    winter = time.mktime((*when[:8], 0))
    summer = time.mktime((*when[:8], 1))
    if (
        winter != summer
        and time.localtime(winter)[:6] == when[:6] == time.localtime(summer)[:6]
    ):
        at = st.result_of(folder).get("started_at")
        if isinstance(at, (int, float)):
            return float(at)
    return time.mktime((*when[:8], -1))


def load_job_from(folder: Path, words) -> Job:
    """``load_job`` without the folder-name check (for inputs/)."""
    raw = yaml.safe_load(job_file(folder).read_text("utf-8"))
    return parse_job(raw, words)


def keep_listed(order: list, listed: list, keep: set) -> list:
    """``order``, with each id of ``keep`` that ``listed`` (the order as
    it was) has and ``order`` lacks put back at the place it had there.
    (A claimed study is the head of the queue, so it stays first however
    the others were dragged or added meanwhile.)"""
    out = list(order)
    for n, item in enumerate(listed):
        if item in keep and item not in out:
            out.insert(min(n, len(out)), item)
    return out
