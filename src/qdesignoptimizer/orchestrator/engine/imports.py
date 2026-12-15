"""The files a Python file imports, and those they import.

Read from the ``import`` lines, nothing is run: an import inside a
function counts before the function was ever called, and the answer is
the same in the GUI, the runner and the command line. An import whose
name is worked out while the code runs is not found.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import os
import sys
import sysconfig
import time
from functools import lru_cache
from importlib.machinery import FrozenImporter, PathFinder
from pathlib import Path
from typing import Iterable, NamedTuple

from .search_folders import Added, added

#: Recorded as packages (``packages.py``) and not followed, also when they
#: are not installed but on the path: a project's own code is what it adds.
PACKAGES = ("qdesignoptimizer", "qiskit_metal", "pyEPR")
#: Modules of Python's own library that every process here has loaded
#: before a project's code: Python itself, and the orchestrator on its way
#: to it. A file of the project's of one of these names is never read.
_LOADED_FIRST = frozenset(
    "abc ast base64 bisect calendar codecs collections contextlib copyreg "
    "datetime dis encodings enum fnmatch functools genericpath importlib "
    "inspect io keyword linecache locale ntpath opcode operator os pathlib "
    "posixpath re reprlib select selectors shutil site stat string struct "
    "sysconfig tempfile textwrap threading token tokenize types typing "
    "warnings weakref zipimport".split()
)


class _Read(NamedTuple):
    """What a file says."""

    stamp: tuple[int, int]  # its time and size
    #: ``(level, module, names)``
    imports: list[tuple[int, str, tuple[str, ...]]]
    adds: Added


_NOTHING = _Read((0, 0), [], Added([], []))
_read: dict[Path, _Read] = {}


class Imported(NamedTuple):
    """What some files import."""

    #: The files themselves and the ones they import, of no package, each
    #: with the name it is imported by: ``design.py``, ``coupler/pads.py``.
    files: dict[Path, str]
    #: The installed packages they import (``numpy``, ``qiskit_metal``).
    packages: set[str]


def imported(starts: Iterable[str | Path]) -> Imported:
    """The files ``starts`` import, directly or through another, with the
    ``starts``. The standard library and installed packages are not
    followed. Folders these files add to where Python looks are looked in,
    also before the files have run."""
    importlib.invalidate_caches()
    starts = list(starts)
    folders = Added([], [])
    while True:
        found, more = _follow(starts, folders)
        if more == folders:
            return found
        # A file further on adds a folder: the ones before may import from it.
        folders = more


def _follow(starts: Iterable[str | Path], folders: Added) -> tuple[Imported, Added]:
    """``imported`` with ``folders`` looked in too, and the folders all the
    files found add."""
    more = Added(list(folders.front), list(folders.back))
    #: Each file, with the folder it is imported from (None: not known).
    files: dict[Path, Path | None] = {}
    #: Files where one imports the other relative to itself: they are only
    #: found again in the same folders.
    together: list[tuple[Path, Path]] = []
    packages: set[str] = set()
    tops: dict[str, tuple[list[Path], Path | None] | None] = {}
    todo: list[tuple[Path, Path | None]] = [(Path(p).resolve(), None) for p in starts]
    while todo:
        path, root = todo.pop()
        if path in files:
            files[path] = files[path] or root
            continue
        files[path] = root
        said = _said(path)
        for mine, all_of_them in zip(said.adds, more):
            all_of_them += [f for f in mine if f not in all_of_them]
        for level, module, names in said.imports:
            if level:
                parts = module.split(".") if module else []
                around = list(path.parents)[level - 1 : level]
                for p in _modules(around, None, parts, names):
                    together.append((path, p))
                    todo.append((p, None))
                continue
            top, *parts = module.split(".")
            if _taken(top):
                continue  # no file of the project's can take its place
            if top not in tops:
                tops[top] = None if top in PACKAGES else _own(top, folders)
            found = tops[top]
            if found is None:
                standard = top in sys.stdlib_module_names
                if not standard and (top in PACKAGES or _installed(top, folders)):
                    packages.add(top)
                continue
            inside, own = found
            above = inside[0].parent if inside else own.parent if own else None
            todo += [
                (p, above.resolve() if above else None)
                for p in _modules(inside, own, parts, names)
            ]
    return Imported(_names(files, together), packages), more


def _names(
    files: dict[Path, Path | None], together: list[tuple[Path, Path]]
) -> dict[Path, str]:
    """Each file's path below the folder it is imported from. For a file no
    import names (the design, a data file) that is the nearest such folder
    it is in, else its own, or the one above all it imports relatively."""
    group = {path: {path} for path in files}
    for one, other in together:
        # (A linked folder may be on another drive.)
        if group[one] is not group[other] and one.anchor == other.anchor:
            group[one] |= group[other]
            for path in group[other]:
                group[path] = group[one]
    top = {
        path: Path(os.path.commonpath([p.parent for p in members]))
        for path, members in group.items()
    }
    roots = {root for root in files.values() if root is not None}
    out: dict[Path, str] = {}
    # The highest first: a file further down is in its folder.
    for path in sorted(files, key=lambda p: (len(top[p].parts), p)):
        known = files[path]
        if known is not None and known in path.parents:
            root = known
        else:
            around = {top[path], *top[path].parents}
            # First that of a file it is imported relatively with.
            theirs = {r for r in map(files.get, group[path]) if r is not None}
            above = around & theirs or around & roots
            root = max(above, key=lambda r: len(r.parts), default=top[path])
            roots.add(root)
        out[path] = path.relative_to(root).as_posix()
    return out


def _said(path: Path) -> _Read:
    """What a file imports and adds; nothing for one that is not Python or
    does not read."""
    if path.suffix != ".py":
        return _NOTHING
    try:
        stat = path.stat()
        stamp = (stat.st_mtime_ns, stat.st_size)
        known = _read.get(path)
        # A file written just now may change again under the same time.
        recent = time.time() - stat.st_mtime < 2.0
        if known is not None and known.stamp == stamp and not recent:
            return known
        tree = ast.parse(path.read_bytes())
    except (OSError, SyntaxError, ValueError):
        return _NOTHING
    found: list[tuple[int, str, tuple[str, ...]]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found += [(0, a.name, ()) for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = tuple(a.name for a in node.names)
            found.append((node.level, node.module or "", names))
        elif isinstance(node, ast.Call):
            # import_module("name") and __import__("name")
            what = node.func
            name = getattr(what, "attr", "") or getattr(what, "id", "")
            first = node.args[0] if node.args else None
            if (
                name in ("import_module", "__import__")
                and isinstance(first, ast.Constant)
                and isinstance(first.value, str)
                and first.value
                and not first.value.startswith(".")
            ):
                found.append((0, first.value, ()))
    try:
        adds = added(tree, path)
    except Exception:  # noqa: BLE001 -- what it imports still counts
        adds = Added([], [])
    _read[path] = _Read(stamp, found, adds)
    return _read[path]


def _modules(
    folders: list[Path], own: Path | None, parts: list[str], names: tuple[str, ...]
) -> list[Path]:
    """The files that importing ``<package>.<parts>`` and ``names`` from it
    reads, the package being in ``folders`` with its ``own`` file."""
    out = [own] if own else [folder / "__init__.py" for folder in folders]
    for part in parts:
        module, folders = _in(folders, part)
        out += module
    for name in names:
        out += _in(folders, name)[0]
    return [p.resolve() for p in out if p.is_file()]


def _in(folders: list[Path], name: str) -> tuple[list[Path], list[Path]]:
    """The file of a module ``name`` in ``folders`` (none for a package
    without ``__init__.py``), and the folders its own modules are in."""
    inside = []
    for folder in folders:
        package = folder / name / "__init__.py"
        if package.is_file():
            return [package], [folder / name]
        if (folder / f"{name}.py").is_file():
            return [folder / f"{name}.py"], []
        if (folder / name).is_dir():
            inside.append(folder / name)
    return [], inside


def _taken(top: str) -> bool:
    """Whether Python would never read a file of this name: a module built
    into it or frozen into it (``os``), or one of its own library that is
    loaded before a project's code (``types``, ``re``). A file ``trace.py``
    of the project's is read. Not what this process has loaded: that
    differs between the GUI, the runner and a worker."""
    if top in sys.builtin_module_names:
        return True
    if top not in sys.stdlib_module_names:
        return False
    return top in _LOADED_FIRST or FrozenImporter.find_spec(top) is not None


def _spec(top: str, folders: Added):
    """Where a top-level module is, as if nothing were imported yet."""
    package = None
    for where in (folders.front, None, folders.back):  # None: as Python does
        try:
            spec = PathFinder.find_spec(top, where)
        except Exception:  # noqa: BLE001 -- not importable: not found
            continue
        if spec is not None and spec.has_location:
            return spec
        # A folder without __init__.py: only where nothing else is.
        package = package or spec
    try:
        return package or importlib.util.find_spec(top)
    except Exception:  # noqa: BLE001
        return None


@lru_cache(maxsize=1)
def _libraries() -> list[Path]:
    found = {sysconfig.get_paths().get(k) for k in ("stdlib", "purelib", "platlib")}
    try:
        import site

        found |= {site.getusersitepackages(), *site.getsitepackages()}
    except Exception:  # noqa: BLE001 -- some environments have none
        pass
    # The environment's own folder is no library: a project may be in it.
    return [
        Path(p).resolve()
        for p in found
        if p and Path(p).resolve() != Path(sys.prefix).resolve()
    ]


def _in_library(path: Path) -> bool:
    path = path.resolve()
    return any(library in path.parents for library in _libraries())


def _places(spec) -> list[Path]:
    """The file and folders of a top-level module."""
    origin = spec.origin if spec.has_location else None
    inside = [Path(p) for p in spec.submodule_search_locations or []]
    return ([Path(origin)] if origin else []) + inside


def _installed(top: str, folders: Added) -> bool:
    spec = _spec(top, folders)
    return spec is not None and any(_in_library(p) for p in _places(spec))


def _own(top: str, folders: Added) -> tuple[list[Path], Path | None] | None:
    """The folders and the file of a top-level module of the user's own;
    None for an installed, built-in or missing one."""
    spec = _spec(top, folders)
    if spec is None:
        return None
    places = _places(spec)
    if not places or any(_in_library(p) for p in places):
        return None
    origin = Path(spec.origin) if spec.has_location and spec.origin else None
    if origin is not None and origin.suffix != ".py":
        return None
    return [Path(p) for p in spec.submodule_search_locations or []], origin
