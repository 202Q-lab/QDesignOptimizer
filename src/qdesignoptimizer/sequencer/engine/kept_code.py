"""The code each study ran with, kept: ``out/code/<version>/``.

``result.json`` has only the version of the project's code (``code``, a
hash, see ``code_change.py``). Here are the files it stands for, one copy
per version however many studies ran with it: those the project names and
every file of the user's own they import (``imports.py``). They lie as
they are imported (``design.py``, ``lab/pads.py``), with ``files.json``
saying where each was.

With them a study can say what changed in the code since it ran, and a
value whether the chip it was worked out on is still drawn by the same
code. Only the files a design is built from count for that (the backend's
``design_code``); an edit of comments alone does not.
"""

from __future__ import annotations

import ast
import difflib
import hashlib
import logging
import os
import shutil
import uuid
from pathlib import Path
from typing import Any, Iterable, NamedTuple

from . import state as st
from .code_change import code_hashes, version_of
from .packages import commit_of
from .queue import _rename

log = logging.getLogger("qdesignoptimizer.sequencer.code")

CODE_DIR = "code"
LIST_FILE = "files.json"


class _File(NamedTuple):
    name: str  # as imported: lab/pads.py
    path: Path  # where its contents are
    digest: str
    design: bool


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


def folder_of(project, version: str) -> Path:
    """Where the code of a version is kept (it may not be there)."""
    return Path(project.out) / CODE_DIR / (version or "none")


def is_kept(project, version: str) -> bool:
    """Whether a copy of a version's code is there."""
    return bool(version) and (folder_of(project, version) / LIST_FILE).is_file()


def keep(project, hashes: dict[str, str]) -> bool:
    """Keep a copy of the code ``hashes`` (``code_hashes``) is of, unless
    there is one. False when a file is no longer what was hashed: then the
    code changed meanwhile and nothing is kept."""
    version = version_of(hashes)
    if not version or is_kept(project, version):
        return True
    folder = folder_of(project, version)
    part = folder.with_name(f".{version}-{uuid.uuid4().hex[:8]}")
    listed = {}
    try:
        for key, one in _now(project, hashes).items():
            if one.digest == "missing":
                continue
            content = one.path.read_bytes()
            if _digest(content) != one.digest:
                return False
            place = part / one.name
            place.parent.mkdir(parents=True, exist_ok=True)
            place.write_bytes(content)
            listed[key] = {
                "file": one.name,
                "hash": one.digest,
                "design": one.design,
                "from": str(one.path),
            }
        part.mkdir(parents=True, exist_ok=True)
        st.write_json(part / LIST_FILE, listed)
        try:
            _rename(part, folder)
        except OSError:
            if not is_kept(project, version):  # else another process did
                raise
        return True
    finally:
        shutil.rmtree(part, ignore_errors=True)


def keep_now(project) -> str:
    """Keep the project's code as it is; its version ("" when there is none,
    or no copy could be made)."""
    try:
        hashes = code_hashes(project)
        return version_of(hashes) if keep(project, hashes) else ""
    except Exception as exc:  # noqa: BLE001 -- the value is set without
        log.warning("no copy of the code is kept: %s", exc)
        return ""


def changes(project, version: str, other: str | None = None) -> list[Change] | None:
    """What differs in a project's code between ``version`` and now (or
    the version ``other``): [] for nothing, None when a copy is not
    there to compare."""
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
    after = _now(project, hashes) if other is None else _kept(project, other)
    if before is None or after is None:
        return None
    found = []
    for key in sorted({*before, *after}, key=lambda k: (k.count("/"), k)):
        old, new = before.get(key), after.get(key)
        if old and new and old.digest == new.digest:
            continue
        there = new or old
        assert there is not None
        a, b = _content(old), _content(new)
        found.append(
            Change(
                there.name,
                "changed" if old and new else "added" if new else "removed",
                bool((old and old.design) or (new and new.design)),
                bool(old and new) and _same_code(there.name, a, b),
                _diff(a, b),
            )
        )
    if len(known) > 500:
        known.clear()
    known[version, to] = list(found)
    return found


def changed_design(project, versions: Iterable[str]) -> dict[str, list[str]]:
    """Of ``versions``, those whose design code is not today's:
    ``{version: [the files that changed]}``. One without a copy is left
    out: nothing can be said about it."""
    out = {}
    for version in {v for v in versions if v}:
        try:
            found = changes(project, version) or []
        except Exception:  # noqa: BLE001 -- a mark is left out, nothing else
            log.exception("%s: its code cannot be compared", version)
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
                f"(commit {one['commit'][:8]}" if one.get("commit") else "",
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


def keep_versions(project) -> dict[str, dict[str, str]]:
    """What a study starting now runs with, for its ``result.json``:
    ``{package: {"version"}}``, for one under git also its ``"commit"`` and,
    changed since that, ``"changes"``: the file they are kept in. The
    project's own commit is ``"project"``."""
    hook = getattr(project.backend, "code_packages", None)
    out: dict[str, dict[str, str]] = {}
    for name, one in (hook() if hook is not None else {}).items():
        one = dict(one)
        text = one.pop("diff", "")
        if text:
            file = f"{name}-{_digest(text.encode('utf-8'))}.diff"
            path = Path(project.out) / CODE_DIR / file
            if not path.is_file():
                st.write_text(path, text)
            one["changes"] = f"{CODE_DIR}/{file}"
        out[name] = one
    own = commit_of(Path(project.root))
    if own:
        out["project"] = own
    return out


def _digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()[:12]


def _now(project, hashes: dict[str, str]) -> dict[str, _File]:
    """The project's code files as they are, by where they are from the
    project's folder (so a project that moved compares with itself)."""
    hook = getattr(project.backend, "design_code", None)
    design = None if hook is None else {str(p) for p in hook()}
    hook = getattr(project.backend, "code_names", None)
    known = {} if hook is None else dict(hook())
    out: dict[str, _File] = {}
    names: set[str] = set()
    for text, digest in sorted(hashes.items()):
        path = Path(text)
        base = known.get(text, path.name)
        name, n = base, 2
        while name.lower() in names or name == LIST_FILE:
            name, n = f"{n}/{base}", n + 1
        names.add(name.lower())
        try:
            key = Path(os.path.relpath(path, project.root)).as_posix()
        except ValueError:  # on another drive
            key = path.as_posix()
        out[key] = _File(name, path, digest, design is None or text in design)
    return out


def _kept(project, version: str) -> dict[str, _File] | None:
    folder = folder_of(project, version)
    listed = st.read_json(folder / LIST_FILE)
    if not isinstance(listed, dict):
        return None
    return {
        key: _File(
            one["file"], folder / one["file"], one["hash"], bool(one.get("design"))
        )
        for key, one in listed.items()
    }


def _content(one: _File | None) -> bytes:
    if one is None:
        return b""
    try:
        return one.path.read_bytes()
    except OSError:
        return b""


def _diff(old: bytes, new: bytes) -> str:
    if b"\0" in old or b"\0" in new:
        return "(not text)"
    a, b = (x.decode("utf-8", "replace").splitlines() for x in (old, new))
    # Without its two header lines: the file is named beside it.
    return "\n".join(list(difflib.unified_diff(a, b, lineterm=""))[2:])


def _same_code(name: str, old: bytes, new: bytes) -> bool:
    """Whether two versions of a Python file do the same: they differ in
    comments, docstrings or layout only."""
    if not name.endswith(".py"):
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
