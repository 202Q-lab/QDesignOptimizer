"""Which versions of the installed packages a study ran with."""

from __future__ import annotations

import difflib
import importlib.metadata
import importlib.util
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

from .imports import PACKAGES, _in_library

#: ``{package: commit_of it}`` of the ones loaded, as they were then: a
#: package updated on disk later on is not what this process runs.
_loaded: dict[str, dict[str, str]] = {}


def note_loaded() -> None:
    """Read the git commits of the packages loaded so far, for
    ``versions``: called where studies run, once the projects are loaded
    and after each run (a package is often first imported by a study),
    and at each ``versions``. Not when a project is opened: a command
    that runs no study would wait for git."""
    for name in PACKAGES:
        if name in sys.modules and name not in _loaded:
            try:
                folder = _folder(name)
                if folder is not None and not _in_library(folder):
                    _loaded[name] = commit_of(folder, diff=True)
            except Exception:  # noqa: BLE001 -- read at the next versions()
                continue


def versions(names: Iterable[str] = ()) -> dict[str, dict[str, Any]]:
    """``{package: {"version"}}`` of Python, the packages in ``names`` and
    those a design is always built and solved with. One used from a
    folder under git also has its ``"commit"``, and ``"diff"``: the
    changes to its Python files not committed ("" for none), both as when
    it was loaded."""
    note_loaded()
    out: dict[str, dict[str, Any]] = {
        "python": {"version": ".".join(str(n) for n in sys.version_info[:3])}
    }
    for name in sorted({*names, *PACKAGES}):
        folder = _folder(name)
        if folder is None:
            continue
        out[name] = {"version": _version(name)}
        if name in _loaded:
            out[name].update(_loaded[name])
        elif not _in_library(folder):
            out[name].update(commit_of(folder, diff=True))
    return out


def commit_of(folder: Path, diff: bool = False) -> dict[str, str]:
    """The git commit of a folder, ``{"commit"}``; with ``diff`` also the
    changes in it that are not committed. {} when it is not under git."""
    folder = Path(folder).resolve()
    top = _repository(folder / "any")
    if top is None:
        return {}
    commit = _git(folder, "rev-parse", "HEAD")
    if not commit:
        return {}
    found = {"commit": commit.strip()}
    if diff:
        # Each file by its path in the repository, for ``git apply``.
        plain = ("--no-ext-diff", "--no-color", "--src-prefix=a/", "--dst-prefix=b/")
        text = _git(folder, "diff", *plain, "HEAD", "--", "*.py") or ""
        asked = ("--others", "--exclude-standard", "--full-name", "--", "*.py")
        for name in (_git(folder, "ls-files", *asked) or "").splitlines():
            try:
                lines = (top / name).read_text("utf-8", "replace").splitlines()
            except OSError:
                continue
            new = difflib.unified_diff([], lines, "/dev/null", f"b/{name}", lineterm="")
            text += "".join(f"{line}\n" for line in new)
        found["diff"] = text
    return found


def code_commits(
    folder: Path, files: Iterable[str | Path]
) -> tuple[dict[str, Any], bool]:
    """The git commits ``files`` are in: that of ``folder``, ``{"commit"}``,
    with ``"others"``, ``{repository: commit}``, of those in other ones; and
    whether a file is in none of them as it is. ``({}, False)`` when
    ``folder`` is not under git."""
    found: dict[str, Any] = dict(commit_of(folder))
    if not found:
        return {}, False
    inside: dict[Path | None, list[Path]] = {}
    for path in (Path(f).resolve() for f in files):
        inside.setdefault(_repository(path), []).append(path)
    edited = bool(inside.pop(None, []))
    home = _repository(Path(folder).resolve() / "any")
    others = {}
    for top, some in sorted((t, s) for t, s in inside.items() if t is not None):
        if top != home:
            commit = commit_of(top).get("commit")
            if commit is None:
                edited = True
                continue
            others[str(top)] = commit
        edited = edited or _is_edited(top, some)
    if others:
        found["others"] = others
    return found, edited


def _repository(path: Path) -> Path | None:
    """The top folder of the git repository a file is in."""
    return next((p for p in path.parents if (p / ".git").exists()), None)


def _is_edited(top: Path, files: list[Path]) -> bool:
    """Whether one of ``files``, all in the repository ``top``, is not as
    in its commit."""
    names = [p.relative_to(top).as_posix() for p in files]
    asked = ("status", "--porcelain", "--ignored", "--untracked-files=all", "--")
    return bool((_git(top, "--literal-pathspecs", *asked, *names) or "").strip())


def _git(folder: Path, *args: str) -> str | None:
    """What git says in ``folder``; None without git or a repository."""
    try:
        done = subprocess.run(
            ["git", "-c", "core.quotepath=off", "--no-optional-locks", *args],
            cwd=folder,
            capture_output=True,
            timeout=20,
            stdin=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.decode("utf-8", "replace") if done.returncode == 0 else None


def _folder(name: str) -> Path | None:
    try:
        spec = importlib.util.find_spec(name)
    except Exception:  # noqa: BLE001 -- not there
        return None
    if spec is None:
        return None
    if spec.has_location and spec.origin:
        return Path(spec.origin).resolve().parent
    inside = list(spec.submodule_search_locations or [])
    return Path(inside[0]).resolve() if inside else None


@lru_cache(maxsize=None)
def _version(name: str) -> str:
    """A package's version ("?" when nothing says)."""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        pass
    said = getattr(sys.modules.get(name), "__version__", "")
    if said:
        return str(said)
    # Installed under another name (qiskit_metal: quantum-metal). Looked for
    # in the file lists as text: packages_distributions() takes 10 s.
    for dist in importlib.metadata.distributions():
        try:
            listed = "\n" + (dist.read_text("RECORD") or "")
            if f"\n{name}/__init__.py," in listed:
                return dist.version
        except Exception:  # noqa: BLE001 -- a damaged install
            continue
    return "?"
