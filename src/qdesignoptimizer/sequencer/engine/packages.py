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


def versions(names: Iterable[str] = ()) -> dict[str, dict[str, Any]]:
    """``{package: {"version"}}`` of Python, the packages in ``names`` and
    those a design is always built and solved with. One used from a
    folder under git also has its ``"commit"``, and ``"diff"``: the
    changes to its Python files not committed ("" for none)."""
    out: dict[str, dict[str, Any]] = {
        "python": {"version": ".".join(str(n) for n in sys.version_info[:3])}
    }
    for name in sorted({*names, *PACKAGES}):
        folder = _folder(name)
        if folder is None:
            continue
        out[name] = {"version": _version(name)}
        if not _in_library(folder):
            out[name].update(commit_of(folder, diff=True))
    return out


def commit_of(folder: Path, diff: bool = False) -> dict[str, str]:
    """The git commit of a folder, ``{"commit"}``; with ``diff`` also the
    changes in it that are not committed. {} when it is not under git."""
    folder = Path(folder).resolve()
    if not any((p / ".git").exists() for p in (folder, *folder.parents)):
        return {}
    commit = _git(folder, "rev-parse", "HEAD")
    if not commit:
        return {}
    found = {"commit": commit.strip()}
    if diff:
        text = _git(folder, "diff", "HEAD", "--", "*.py") or ""
        new = _git(folder, "ls-files", "--others", "--exclude-standard", "--", "*.py")
        for name in (new or "").splitlines():
            try:
                lines = (folder / name).read_text("utf-8", "replace").splitlines()
            except OSError:
                continue
            text += "\n".join(
                difflib.unified_diff([], lines, "/dev/null", name, lineterm="")
            )
            text += "\n"
        found["diff"] = text
    return found


def is_edited(folder: Path, files: Iterable[str | Path]) -> bool:
    """Whether one of ``files`` is not as in the commit of the git folder
    ``folder`` is in (those outside of it are not looked at)."""
    top = _git(Path(folder), "rev-parse", "--show-toplevel")
    if not top:
        return False
    root = Path(top.strip()).resolve()
    inside = [p for p in (Path(f).resolve() for f in files) if root in p.parents]
    if not inside:
        return False
    names = [p.relative_to(root).as_posix() for p in inside]
    asked = ("status", "--porcelain", "--ignored", "--untracked-files=all", "--")
    return bool((_git(root, "--literal-pathspecs", *asked, *names) or "").strip())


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
