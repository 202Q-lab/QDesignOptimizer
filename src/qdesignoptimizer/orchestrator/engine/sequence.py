"""Study sequence files: a named sequence of studies, enqueued in one go.

A study sequence does not run. Enqueueing it writes one study folder per
entry, its id ``s<NNN>-<sequence>-<study>``; from then on each folder is an ordinary
queued study. Study sequences come from a project's adapter (``orchestrator.py``) or
from a YAML file like this::

    version: 1
    name: Revalidate every parameter
    campaign: tuneup_chip       # optional: queue its studies in a campaign
    why_ordered: >-
      Linewidths first: 2-4 min capacitance studies surface a broken
      model before an eigenmode iteration commits 40 min.
    defaults:
      settings: {iterations: 2}
      checks: [mode_identity]
      save: true
      on_failure: continue
    studies:
    - study: snail_chain.kappa
    - {study: ATS1.eigenmode, settings: {iterations: 3}}

Entries take the backend's word (``study:``) or ``task:``; anything an
entry sets wins over ``defaults``, ``settings`` key by key.
"""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path

import yaml

from . import state, yaml_edit
from .backend import SequenceEntry, SequenceSpec, Words
from .job import ON_FAILURE, check_name, dump_yaml, numbers, save_problem

_TOP = {
    "version",
    "name",
    "why_ordered",
    "defaults",
    "studies",
    "notes",  # for the reader of the file
    "campaign",
    "repeat",
}
_ENTRY = {
    "settings",
    "checks",
    "save",
    "on_failure",
    "notes",
    "needs",
    "analysis",
    "simulation_only",
    "parameter_targets",
}
#: An entry's own keys, which ``defaults`` cannot set.
_OWN = {"name", "needs"}


class SequenceError(ValueError):
    """A study sequence file cannot be used. Carries every problem found."""

    def __init__(self, problems: list[str]):
        self.problems = list(problems)
        super().__init__("; ".join(self.problems))


def load_sequence(path: Path, words: Words = Words()) -> SequenceSpec:
    """Read a study sequence file.

    Raises:
        SequenceError: Listing every problem.
    """
    path = Path(path)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise SequenceError([f"{path.name}: not valid YAML: {exc}"]) from exc
    except UnicodeDecodeError as exc:
        raise SequenceError([f"{path.name}: cannot be read: {exc}"]) from exc
    return parse_sequence(raw, path.stem, words, source=str(path))


def parse_sequence(
    raw, key: str, words: Words = Words(), source: str = ""
) -> SequenceSpec:
    """A study sequence from its file's mapping, named ``key``.

    Raises:
        SequenceError: Listing every problem.
    """
    path = Path(source or f"{key}.yaml")
    problems: list[str] = []
    if not isinstance(raw, dict):
        raise SequenceError([f"{path.name} must hold a mapping"])
    extra = sorted(set(raw) - _TOP)
    if extra:
        problems.append(f"unknown top-level key(s) {extra}")
    defaults = raw.get("defaults") or {}
    if not isinstance(defaults, dict):
        problems.append("defaults must be a mapping")
        defaults = {}
    elif not isinstance(defaults.get("settings") or {}, dict):
        problems.append("defaults: settings must be a mapping")
        defaults = {k: v for k, v in defaults.items() if k != "settings"}
    bad = sorted(set(defaults) - _ENTRY | set(defaults) & _OWN)
    names: dict[str, int] = {}  # an entry's name: its number
    if bad:
        problems.append(f"defaults cannot set {bad}")
    campaign = raw.get("campaign") or ""
    if not isinstance(campaign, str):
        problems.append("campaign must be a campaign's name")
        campaign = ""
    repeat = raw.get("repeat")
    if repeat is not None:
        # A loop: the round's studies are in repeat:, with the loop's keys.
        if not isinstance(repeat, dict):
            raise SequenceError([f"{path.name}: repeat must be a mapping"])
        if raw.get("studies"):
            problems.append("a loop lists its studies under repeat:, not studies:")
        studies = repeat.get("studies") or []
    else:
        studies = raw.get("studies") or []
    if not isinstance(studies, list):
        problems.append("studies must be a list")
        studies = []
    entries = []
    loop_entry_needs: dict[str, list[str]] = {}
    for n, item in enumerate(studies, 1):
        if isinstance(item, str):
            item = {words.task: item}
        if not isinstance(item, dict):
            problems.append(f"entry {n} is not a mapping")
            continue
        if not isinstance(item.get("settings") or {}, dict):
            problems.append(f"entry {n}: settings must be a mapping")
            continue
        keys = [k for k in ("task", words.task) if k in item]
        unknown = sorted(set(item) - _ENTRY - _OWN - {"task", words.task})
        if unknown:
            problems.append(f"entry {n}: unknown key(s) {unknown}")
        if len(set(keys)) != 1:
            problems.append(f"entry {n}: name exactly one {words.task!r}")
            continue
        merged = {**defaults, **item}
        settings = numbers(
            {
                **(defaults.get("settings") or {}),
                **(item.get("settings") or {}),
            }
        )
        on_failure = merged.get("on_failure")
        if on_failure is not None and on_failure not in ON_FAILURE:
            problems.append(f"entry {n}: on_failure {on_failure!r}")
        save = merged.get("save")
        if save is not None and (why := save_problem(save)):
            problems.append(f"entry {n}: {why}")
        name = item.get("name") or ""
        if repeat is not None and not name:
            # A loop's entries are read by name: one from the study.
            name = _made_name(str(item[keys[0]]), n, names)
        if name:
            if not isinstance(name, str) or not name.isidentifier():
                problems.append(
                    f"entry {n}: name {name!r} must be a plain word "
                    "(letters, digits, _)"
                )
            elif name in names:
                problems.append(
                    f"entry {n}: name {name!r} is entry {names[name]}'s already"
                )
            else:
                names[name] = n
        needs = item.get("needs")  # per entry: the numbers differ by entry
        loop_needs = None
        if repeat is not None:
            # A loop's entries need others by name (any entry of the loop,
            # read from the latest round that ran it) or a study by id.
            if needs is not None and not (
                isinstance(needs, list) and all(isinstance(k, str) for k in needs)
            ):
                problems.append(f"entry {n}: needs must list names or study ids")
            loop_needs = tuple(needs or ())
            needs = None
        if isinstance(needs, list):
            # An earlier entry by its name is that entry's number.
            needs = [names.get(k, k) if isinstance(k, str) else k for k in needs]
        if needs is not None and (
            not isinstance(needs, list)
            or not all(isinstance(k, int) and 1 <= k < n for k in needs)
        ):
            problems.append(
                f"entry {n}: needs must list earlier entries by number "
                f"(1 to {n - 1}) or by name, or be [] for none"
            )
            needs = None
        simulation_only = merged.get("simulation_only", False)
        if not isinstance(simulation_only, bool):
            problems.append(f"entry {n}: simulation_only must be true or false")
            simulation_only = False
        own_params = merged.get("parameter_targets") or {}
        if not isinstance(own_params, dict):
            problems.append(f"entry {n}: parameter_targets must be a mapping")
            own_params = {}
        checks = merged.get("checks")
        if isinstance(checks, str):
            # One name, not its letters: tuple("mode_identity") would
            # give every study the checks 'm', 'o', 'd', ...
            checks = [checks]
        if checks is not None and (
            not isinstance(checks, list) or not all(isinstance(c, str) for c in checks)
        ):
            problems.append(f"entry {n}: checks must be a list of names")
            continue
        analysis = merged.get("analysis")
        if analysis:
            from .analysis import spec_problems

            bad = spec_problems(analysis)
            if bad:
                problems.extend(f"entry {n}: {x}" for x in bad)
                continue
        entries.append(
            SequenceEntry(
                task=str(item[keys[0]]),
                settings=settings,
                checks=(
                    tuple(check_name(c) for c in checks) if checks is not None else None
                ),
                save=save,
                on_failure=on_failure,
                notes=str(merged.get("notes") or ""),
                needs=tuple(needs) if needs is not None else None,
                analysis=dict(analysis) if analysis else None,
                name=str(name or ""),
                simulation_only=simulation_only,
                parameter_targets=dict(own_params) or None,
            )
        )
        if loop_needs is not None:
            loop_entry_needs[entries[-1].name] = list(loop_needs)
    if not entries:
        problems.append(f"{path.name} lists no studies")
    loop = None
    if repeat is not None and entries:
        from .loop import parse_repeat

        loop, bad = parse_repeat(repeat, entries, loop_entry_needs)
        problems.extend(bad)
    if problems:
        raise SequenceError([f"{path.name}: {p}" for p in problems])
    return SequenceSpec(
        key=key,
        label=str(raw.get("name") or key),
        entries=tuple(entries),
        why_ordered=str(raw.get("why_ordered") or ""),
        source=source,
        campaign=campaign.replace("\\", "/").strip("/"),
        loop=loop,
    )


def _made_name(task: str, n: int, taken) -> str:
    """The name of a loop's ``n``-th study that gives none."""
    name = re.sub(r"\W+", "_", task.rsplit(".", 1)[-1]).strip("_").lower()
    name = name or f"entry{n}"
    while name in taken:
        name += "_2"
    return name


def entry_names(studies: list, words: Words = Words()) -> list[str]:
    """The names of a loop's ``studies`` (as its file lists them): given,
    or made from the study, as ``parse_sequence`` names them."""
    names: list[str] = []
    for n, item in enumerate(studies, 1):
        item = item if isinstance(item, dict) else {words.task: item}
        task = str(item.get(words.task) or item.get("task") or "")
        names.append(item.get("name") or _made_name(task, n, names))
    return names


def load_sequence_dir(
    folder: Path, words: Words = Words()
) -> tuple[list[SequenceSpec], list[str]]:
    """Every ``*.yaml`` study sequence in a folder, and the problems of those
    that could not be read (so one bad file does not hide the rest)."""
    specs: list[SequenceSpec] = []
    problems: list[str] = []
    folder = Path(folder)
    if not folder.is_dir():
        return specs, problems
    for path in sorted(folder.glob("*.yaml")):
        try:
            specs.append(load_sequence(path, words))
        except SequenceError as exc:
            problems.extend(exc.problems)
        except Exception as exc:  # noqa: BLE001 -- one file, not the catalog
            problems.append(f"{path.name}: cannot be read: {exc}")
    return specs, problems


_KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")


def check_sequence_key(key: str) -> None:
    """Refuse a file name that is not letters, digits, ``_`` and ``-``.

    Raises:
        SequenceError: Saying so.
    """
    if not _KEY.fullmatch(str(key)):
        raise SequenceError(
            [f"{key!r}: a study sequence name is letters, digits, _ and -"]
        )


def sequence_file(raw: dict, old: str | bytes = "") -> str:
    """A study sequence's file: ``old`` changed to read as ``raw``, its
    comments and layout kept; written anew when there is none to keep."""
    try:
        text = old.decode("utf-8") if isinstance(old, bytes) else old
        if text.strip():
            return yaml_edit.rewrite(text.replace("\r\n", "\n"), raw)
    except (ValueError, yaml.YAMLError):
        pass  # it does not read
    return dump_yaml(raw)


def save_sequence(
    folder: Path,
    key: str,
    raw: dict,
    words: Words = Words(),
    overwrite: bool = False,
) -> Path:
    """Write study sequence ``key`` as ``<folder>/<key>.yaml``, after
    checking it by the same rules a file is read by.

    Args:
        raw: The file's mapping (``name``, ``why_ordered``,
            ``campaign``, ``defaults``, ``studies``, ...).
        overwrite: Replace an existing file (editing it); otherwise one
            with this name is refused.

    Raises:
        SequenceError: For a bad name, an existing file, or content that
            would not read back.
    """
    check_sequence_key(key)
    folder = Path(folder)
    path = folder / f"{key}.yaml"
    if path.exists() and not overwrite:
        raise SequenceError([f"{path.name} exists already; pick another name"])
    raw = {"version": 1, **{k: v for k, v in raw.items() if k != "version"}}
    parse_sequence(raw, key, words, source=str(path))  # raises what is wrong
    folder.mkdir(parents=True, exist_ok=True)
    text = sequence_file(raw, path.read_bytes() if path.exists() else b"")
    # A temp file of its own, so two saves at once never share one.
    fd, name = tempfile.mkstemp(prefix=f".{key}.", suffix=".tmp", dir=folder)
    tmp = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        if overwrite:
            state.replace(tmp, path)
        else:
            try:
                # Fails if a save of the same name won the race.
                os.link(tmp, path)
            except FileExistsError as exc:
                raise SequenceError(
                    [f"{path.name} exists already; pick another name"]
                ) from exc
    finally:
        tmp.unlink(missing_ok=True)
    return path
