"""The code each study ran with, kept in its own folder: ``<study>/code/``.

``result.json`` has only the version of the project's code (``code``, a
hash, see ``code_change.py``). The files it stands for lie beside it, all
of them, so a study folder that is moved or archived needs no other:

* the project's own files as they lie in the project (``design.py``,
  ``simulations/orchestrator.py``);
* in ``imported/`` those from elsewhere that they import (``imports.py``),
  as they are imported (``from coupler.pads import ...``:
  ``imported/coupler/pads.py``);
* in ``packages/`` the changes not committed of a package used from a git
  folder;
* ``files.json``: where each file was.

In the project's ``out/code/`` are

* ``<version>/``: the same for the code a design variable was set by hand
  with, which is in no study's folder;
* ``large/``: the files over ``LARGE_BYTES``, kept once for all studies;
* ``changes.md``: the table of every change of the code
  (``code_table.py``), and ``versions.json``, the versions in the order
  they were used.

With the copies a study can say what changed in the code since it ran, and
a value whether the chip it was worked out on is still drawn by the same
code. Only the files a design is built from count for that (the backend's
``design_code``); an edit of comments alone does not.
"""

from __future__ import annotations

import ast
import hashlib
import logging
import os
import shutil
import uuid
from pathlib import Path
from typing import Any, Iterable, NamedTuple

from . import state as st
from .code_change import LIST_FILE, code_hashes, code_names, version_of
from .code_table import (
    HEAD,
    TOO_LARGE,
    Row,
    code_at,
    commits_text,
    compare,
    section,
)
from .packages import code_commits
from .queue import _rename

log = logging.getLogger("qdesignoptimizer.orchestrator.code")

CODE_DIR = "code"
PACKAGES_DIR = "packages"
USED_FILE = "versions.json"
TABLE_FILE = "changes.md"
#: A larger file (a layout the design reads) is kept once, in
#: ``out/code/large/<hash>/``: a copy per study would fill the disk.
LARGE_DIR = "large"
LARGE_BYTES = 5_000_000


class _File(NamedTuple):
    name: str  # in the copy: design.py, imported/coupler/pads.py
    path: Path  # where its contents are
    digest: str
    design: bool
    large: bool = False


class Copy(NamedTuple):
    """The contents of one version of the code, read and not yet written."""

    version: str
    #: The files: their contents by name, but not the large ones'.
    contents: dict[str, bytes]
    listed: dict[str, dict[str, Any]]


class Change(NamedTuple):
    """One file that is not what it was."""

    file: str
    #: ``changed``, ``added`` or ``removed``.
    what: str
    #: Whether the design is built from it.
    design: bool
    #: Only its comments, docstrings or layout changed.
    text_only: bool
    #: The lines that changed, as a unified diff.
    diff: str
    #: The same as a table.
    rows: list[Row]


def of_study(folder: Path) -> Path | None:
    """Where a study's copy of the code is; None without one."""
    path = Path(folder) / CODE_DIR
    return path if (path / LIST_FILE).is_file() else None


def table_of(project) -> Path | None:
    """The table of every change of the code; None before the first."""
    path = Path(project.out) / CODE_DIR / TABLE_FILE
    return path if path.is_file() else None


def find(project, version: str) -> Path | None:
    """A copy of a version's code: the one kept for a value set by hand or
    that of a study which ran with it; None without one."""
    if not version:
        return None
    path = Path(project.out) / CODE_DIR / version
    if _version_in(path) == version:
        return path
    # {study folder: version}, read once: there may be thousands.
    known: dict[Path, str] = project.__dict__.setdefault("_code_of_studies", {})
    archive = Path(project.out) / "archive"
    folders = project.queue.completed()
    folders += sorted(archive.iterdir()) if archive.is_dir() else []
    for folder in folders:
        if folder not in known:
            copy = of_study(folder)
            if copy is None and not (folder / st.RESULT_FILE).is_file():
                continue  # only just started: it may come
            known[folder] = _version_in(copy) if copy else ""
        if known[folder] == version:
            copy = of_study(folder)
            if copy is not None:
                return copy
    return None


def take(project, hashes: dict[str, str]) -> Copy | None:
    """Read the code ``hashes`` (``code_hashes``) is of. None when a file
    is no longer what was hashed: the code changed meanwhile."""
    contents = {}
    listed: dict[str, dict[str, Any]] = {}
    try:
        files = _now(project, hashes)
    except _Saved:
        return None
    for name, one in files.items():
        content = one.path.read_bytes()
        if _digest(content) != one.digest:
            return None
        listed[name] = {
            "file": one.name,
            "hash": one.digest,
            "design": one.design,
            "from": str(one.path),
        }
        if one.large:
            large = f"{LARGE_DIR}/{one.digest}/{one.path.name}"
            listed[name]["large"] = f"{CODE_DIR}/{large}"
            _write(Path(project.out) / CODE_DIR / large, content)
        else:
            contents[one.name] = content
    return Copy(version_of(hashes), contents, listed)


def write(copy: Copy, folder: Path) -> None:
    """Write a copy of the code to ``folder``, whole or not at all."""
    folder = Path(folder)
    if _version_in(folder) == copy.version:
        return
    part = folder.with_name(f".{folder.name}-{uuid.uuid4().hex[:8]}")
    old = folder.with_name(f".{folder.name}-old-{uuid.uuid4().hex[:8]}")
    moved = False
    try:
        for name, content in copy.contents.items():
            _write(part / name, content)
        st.write_json(part / LIST_FILE, {"version": copy.version, "files": copy.listed})
        if (folder / LIST_FILE).is_file() and not _version_in(folder):
            # Kept by an earlier release, without its version: ``find``
            # would never take it. (One with it is another process's.)
            _rename(folder, old)
            moved = True
        try:
            _rename(part, folder)
        except OSError:
            if moved and not folder.exists():
                try:
                    _rename(old, folder)  # put back: better than none
                    moved = False
                except OSError:
                    pass
            if _version_in(folder) != copy.version:  # else another process did
                raise
    finally:
        shutil.rmtree(part, ignore_errors=True)
        if moved:
            shutil.rmtree(old, ignore_errors=True)


def take_now(project, hashes: dict[str, str]) -> tuple[Copy | None, dict[str, Any]]:
    """``take``, with the project's git commit while the code was that:
    ``{"commit"}``, with ``"others"`` (``{folder: commit}``) for the other
    repositories its code is in, and ``"changes"``, the folder that has
    them, if some of the code is in no commit; {} without git."""
    copy = take(project, hashes)
    if copy is None:
        return None, {}
    commit = commit_now(project, hashes)
    if code_hashes(project) != hashes:
        return None, {}  # saved meanwhile
    return copy, commit


def commit_now(project, hashes: dict[str, str]) -> dict[str, Any]:
    """The project's git commit, for the code ``hashes`` is of (as in
    ``take_now``); {} when it cannot be told."""
    try:
        commit, edited = code_commits(Path(project.root), hashes)
    except Exception as exc:  # noqa: BLE001 -- recorded without
        log.warning("the commit of the code is not known: %s", exc)
        return {}
    if edited:
        commit["changes"] = CODE_DIR
    return commit


def keep_now(project, what: str = "a design variable was set") -> str:
    """Keep the project's code as it is, for a value set by hand (or
    ``what`` else it is kept for, in the table of changes); its version
    ("" when there is none, or no copy could be made)."""
    try:
        for _ in range(3):
            copy, commit = take_now(project, code_hashes(project, fresh=True))
            if copy is not None:
                break
        if copy is None or not copy.version:
            return ""
        write(copy, Path(project.out) / CODE_DIR / copy.version)
    except Exception as exc:  # noqa: BLE001 -- the value is set without
        log.warning("no copy of the code is kept: %s", exc)
        return ""
    note_used(project, copy.version, commit, what)
    return copy.version


def note_used(project, version: str, commit: dict[str, Any], what: str) -> None:
    """Note that a version of the code (its ``commit``: ``take_now``) is
    used now, for ``what``, and if it is another than the last one add what
    changed to the table ``changes.md``."""
    try:
        if find(project, version) is not None:
            _note(project, version, commit, what)
    except Exception as exc:  # noqa: BLE001 -- a study must not fail on it
        log.warning("the table of code changes is not written: %s", exc)


def _note(project, version: str, commit: dict[str, Any], what: str) -> None:
    folder = Path(project.out) / CODE_DIR
    used = {"version": version, "used": st.now(), **commit}
    with st.file_lock(folder / ".versions.lock", wait=10.0):
        seen = st.read_json(folder / USED_FILE) or []
        last = seen[-1] if seen else None
        if last and last["version"] == version:
            # Committed since: from now on it is the code of that commit.
            used["used"] = last["used"]
            if used != last:
                seen[-1] = used
                st.write_json(folder / USED_FILE, seen)
            return
        if last:
            table = folder / TABLE_FILE
            old = table.read_text("utf-8") if table.is_file() else HEAD
            new = section(
                f"{used['used']}, {what}: {last['version']} → {version}",
                code_at(last["version"], last),
                code_at(version, commit),
                changes(project, last["version"], version),
            )
            # The newest first, below the few lines that explain the table.
            at = old.find("\n## ")
            at = len(old) if at < 0 else at
            st.write_text(table, old[:at] + new + old[at:])
        st.write_json(folder / USED_FILE, [*seen, used])


class _Saved(Exception):
    """A file was saved while it was compared."""


def changes(project, version: str, other: str | None = None) -> list[Change] | None:
    """What differs in a project's code between ``version`` and now (or
    the version ``other``): [] for nothing, None when a copy is not
    there to compare."""
    for _ in range(3):
        try:
            return _changes(project, version, other)
        except _Saved:
            continue
    return None


def _changes(project, version: str, other: str | None) -> list[Change] | None:
    hashes = code_hashes(project)
    to = version_of(hashes) if other is None else other
    if not version or not to:
        return None
    if version == to:
        return []
    known = project.__dict__.setdefault("_code_changes", {})
    if (version, to) in known:
        return list(known[version, to])
    before = _kept(project, version)
    if before is None:
        return None
    after = _now(project, hashes) if other is None else _kept(project, other)
    if after is None:
        return None
    _drop_moved(before, after)
    found = []
    for key in sorted({*before, *after}, key=lambda k: (k.count("/"), k)):
        old, new = before.get(key), after.get(key)
        if old and new and old.digest == new.digest:
            continue
        there = new or old
        assert there is not None
        what = "changed" if old and new else "added" if new else "removed"
        design = bool((old and old.design) or (new and new.design))
        if (old and old.large) or (new and new.large):
            row = Row("", TOO_LARGE if old else None, TOO_LARGE if new else None)
            found.append(Change(there.name, what, design, False, TOO_LARGE, [row]))
            continue
        a = _read(old.path) if old else None
        b = _read(new.path) if new else None
        if new and other is None and (b is None or _digest(b) != new.digest):
            raise _Saved
        if (old and a is None) or (new and b is None):
            return None  # deleted from the copy
        rows, diff = compare(a, b)
        found.append(
            Change(
                there.name,
                what,
                design,
                _same_code(there.name, a, b),
                diff,
                rows,
            )
        )
    if len(known) > 500:
        known.clear()
    known[version, to] = list(found)
    return found


def _drop_moved(before: dict[str, _File], after: dict[str, _File]) -> None:
    """Leave out the files that only have another name in the copy: they
    are imported from another folder, or were moved."""
    gone = {
        (one.digest, one.path.name): name
        for name, one in before.items()
        if name not in after
    }
    for name in [n for n in after if n not in before]:
        old = gone.pop((after[name].digest, after[name].path.name), None)
        if old is not None:
            del before[old], after[name]


def same_code(project, version: str, other: str | None = None) -> bool:
    """Whether ``version`` of the code is the same as ``other`` (today's
    for None): the same version, or copies of the two in which no file is
    otherwise (a file only moved, or a version counted otherwise before).
    An edit of comments alone counts as a change here."""
    if not version:
        return False
    hashes = code_hashes(project)
    today = version_of(hashes)
    if version == (today if other is None else other):
        return True
    if other in (None, today) and version == _counted_before(hashes):
        return True  # a study that ran before copies were kept
    try:
        return changes(project, version, other) == []
    except Exception:  # noqa: BLE001 -- not known to be the same
        _log_once(project, version)
        return False


def _counted_before(hashes: dict[str, str]) -> str:
    """The version of ``hashes`` as it was counted before copies of the
    code were kept: in the order of the files' full paths."""
    return version_of(dict(sorted(hashes.items())))


def _log_once(project, version: str) -> None:
    """Say that a version cannot be compared, once (it is asked again at
    each look at the queue)."""
    logged: set = project.__dict__.setdefault("_code_logged", set())
    if version not in logged:
        logged.add(version)
        log.exception("%s: its code cannot be compared", version)


def changed_design(project, versions: Iterable[str]) -> dict[str, list[str]]:
    """Of ``versions``, those whose design code is not today's:
    ``{version: [the files that changed]}``. One without a copy is left
    out: nothing can be said about it."""
    out = {}
    for version in {v for v in versions if v}:
        try:
            found = changes(project, version) or []
        except Exception:  # noqa: BLE001 -- a mark is left out, nothing else
            _log_once(project, version)
            continue
        files = [c.file for c in found if c.design and not c.text_only]
        if files:
            out[version] = files
    return out


def summary(found: list[Change] | None) -> str:
    """What ``changes`` found, in a line."""
    if found is None:
        return "no copy of the code it ran with: it cannot be compared"
    if not found:
        return "the project's code is as it was"
    real = [c for c in found if not c.text_only]
    return "; ".join(
        f"{what}: {', '.join(c.file for c in some)}"
        for what, some in (
            ("the design's code changed since", [c for c in real if c.design]),
            ("other code changed since", [c for c in real if not c.design]),
            ("comments or layout only", [c for c in found if c.text_only]),
        )
        if some
    )


def versions_text(versions: dict[str, dict]) -> str:
    """A study's ``versions``, in a line."""
    out = []
    for name, one in versions.items():
        text = " ".join(
            x
            for x in (
                name,
                str(one.get("version") or ""),
                f"(commit {commits_text(one)}" if one.get("commit") else "",
            )
            if x
        )
        if one.get("commit"):
            text += " and changes not committed)" if one.get("changes") else ")"
        out.append(text)
    return ", ".join(out)


def mark(files: list[str]) -> str:
    """What is said of a value or study that ``changed_design`` names."""
    return f"design code changed since: {', '.join(files)}" if files else ""


def keep_versions(project, folder: Path) -> dict[str, dict[str, str]]:
    """The packages the study in ``folder``, starting now, runs with, for
    its ``result.json``: ``{package: {"version"}}``, for one under git also
    its ``"commit"`` and, changed since that, ``"changes"``: the file in
    the study's folder that has them."""
    hook = getattr(project.backend, "code_packages", None)
    out: dict[str, dict[str, str]] = {}
    for name, one in (hook() if hook is not None else {}).items():
        one = dict(one)
        text = one.pop("diff", "")
        if text:
            one["changes"] = f"{CODE_DIR}/{PACKAGES_DIR}/{name}.diff"
            st.write_text(Path(folder) / one["changes"], text)
        out[name] = one
    return out


def _digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()[:12]


def _now(project, hashes: dict[str, str]) -> dict[str, _File]:
    """The project's code files as they are, by their names in the copy.
    One that is named but is not there is left out."""
    hook = getattr(project.backend, "design_code", None)
    design = None if hook is None else {str(p) for p in hook()}
    names = code_names(project)
    out: dict[str, _File] = {}
    for text, digest in hashes.items():
        if digest == "missing":
            continue
        if text not in names:
            raise _Saved  # the list was asked again meanwhile
        path = Path(text)
        try:
            large = path.stat().st_size > LARGE_BYTES
        except OSError:
            large = False
        out[names[text]] = _File(
            names[text], path, digest, design is None or text in design, large
        )
    return out


def _kept(project, version: str) -> dict[str, _File] | None:
    folder = find(project, version)
    listed = None if folder is None else st.read_json(folder / LIST_FILE)
    if folder is None or not isinstance(listed, dict):
        return None
    try:
        return {
            one["file"]: _File(
                one["file"],
                folder / one["file"],
                one["hash"],
                bool(one.get("design")),
                "large" in one,
            )
            for one in listed["files"].values()
        }
    except (KeyError, TypeError, AttributeError):
        return None  # a damaged list: not compared


def _version_in(copy: Path) -> str:
    try:
        listed = st.read_json(copy / LIST_FILE)
    except (OSError, ValueError):
        return ""
    return str(listed.get("version") or "") if isinstance(listed, dict) else ""


def _write(path: Path, content: bytes) -> None:
    """Write a file unless it is there (the large ones: whole or not)."""
    if path.is_file() and path.stat().st_size == len(content):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f".{uuid.uuid4().hex[:8]}")
    part.write_bytes(content)
    os.replace(part, path)


def _read(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except OSError:
        return None


def _same_code(name: str, old: bytes | None, new: bytes | None) -> bool:
    """Whether two versions of a Python file do the same: they differ in
    comments, docstrings or layout only."""
    if old is None or new is None or not name.endswith(".py"):
        return False
    try:
        return _meaning(old) == _meaning(new)
    except (SyntaxError, ValueError, RecursionError):
        return False


def _meaning(text: bytes) -> str:
    tree = ast.parse(text)
    for node in ast.walk(tree):
        body: Any = getattr(node, "body", None)
        if (
            isinstance(
                node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
            )
            and body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            body[:1] = [] if len(body) > 1 else [ast.Pass()]
    return ast.dump(tree)
