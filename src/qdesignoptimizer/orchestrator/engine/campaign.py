"""Campaigns: lab-log folders that each answer one question.

A campaign is a folder under ``<project>/campaigns/`` with a
``README.md`` saying the question, what was tried and what was
concluded (*tune up the whole chip*, *a Purcell filter*, *mesh
sensitivity*). A campaign inside another is a sub-campaign; it is just
a campaign, nested::

    <project>/campaigns/
      tuneup_chip/
        README.md
        design_variables.json      the campaign's own copy of the store
        q1_readout/                a sub-campaign
          README.md                (no store: it uses tuneup_chip's)

A campaign's key is its path below ``campaigns/``
(``tuneup_chip/q1_readout``): lower-case words joined by ``_``, no
dates (the README and the studies carry those).

A study queued in a campaign says so in its ``job.yaml``
(``campaign: tuneup_chip/q1_readout``); its id and folder stay as
they are, so solver paths stay short. Such a study reads and writes the
campaign's store: the nearest ``design_variables.json`` from its
campaign up, the project's own when no campaign on the way has one. A
new campaign starts with its own copy of the store it would otherwise
use, so a campaign changes nothing outside itself until its values are
promoted (``promote``) one level up.

A campaign may also set parameter targets of its own
(``parameter_targets.yaml``: only the ones it changes). Its studies run
against the project's targets with the campaign's on top, a
sub-campaign's on top of its parent's. They are never promoted: the
project's targets are its code.

The backend says which file that is (``store_for``) and reads and
writes it; the engine never reads a store itself.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import yaml

CAMPAIGN_DIR = "campaigns"
README = "README.md"
#: A campaign's own parameter targets: only those it sets, on top of the
#: project's (and its parent campaigns'). The record of who set them.
TARGETS_FILE = "parameter_targets.yaml"
TARGETS_META = "parameter_targets.meta.json"
#: In a campaign with its own store: the values it started from, then as
#: last promoted. ``promote`` writes up only what differs from them --
#: what the campaign itself changed -- so a value the parent changed
#: meanwhile is never overwritten by the campaign's stale copy.
BASE_FILE = ".promoted.json"

_PART = re.compile(r"^[a-z0-9][a-z0-9_]*$")


class CampaignError(ValueError):
    """A campaign key or folder cannot be used."""


@dataclass(frozen=True)
class CampaignInfo:
    """One campaign, as the folder has it.

    Attributes:
        key: Its path below ``campaigns/`` (``tuneup_chip/q1_readout``).
        title: The README's first heading, or the key.
        folder: The campaign's folder.
        own_store: Whether it holds its own copy of the store.
    """

    key: str
    title: str
    folder: Path
    own_store: bool

    @property
    def depth(self) -> int:
        """0 for a top-level campaign, 1 for its sub-campaigns, ..."""
        return self.key.count("/")


def check_key(key: str) -> str:
    """The key, normalised (``\\`` to ``/``, no outer slashes).

    Raises:
        CampaignError: If a part is not lower-case words joined by ``_``.
    """
    key = str(key).replace("\\", "/").strip("/")
    parts = key.split("/") if key else []
    if not parts:
        raise CampaignError("a campaign needs a name")
    for part in parts:
        if not _PART.match(part):
            raise CampaignError(
                f"campaign name {part!r} must be lower-case letters, digits "
                "and _ (for example tuneup_chip or mesh_sensitivity)"
            )
    return key


def root_of(project_root: Path) -> Path:
    """``<project>/campaigns``."""
    return Path(project_root) / CAMPAIGN_DIR


def folder_of(project_root: Path, key: str) -> Path:
    """The folder of campaign ``key`` (it need not exist)."""
    return root_of(project_root).joinpath(*check_key(key).split("/"))


def exists(project_root: Path, key: str) -> bool:
    """Whether campaign ``key`` is there (a folder with a README)."""
    try:
        return (folder_of(project_root, key) / README).is_file()
    except CampaignError:
        return False


def problems_of(project_root: Path, key: str) -> list[str]:
    """What is wrong with a study's ``campaign:``; [] when it can run."""
    try:
        check_key(key)
    except CampaignError as exc:
        return [str(exc)]
    if not exists(project_root, key):
        return [
            f"campaign {key!r} does not exist (no " f"{CAMPAIGN_DIR}/{key}/{README})"
        ]
    return []


def campaigns(project_root: Path) -> list[CampaignInfo]:
    """Every campaign of a project, parents before their sub-campaigns,
    by key. ``own_store`` is left False: the project knows its store's
    name and fills it in (``Project.campaigns``)."""
    top = root_of(project_root)
    if not top.is_dir():
        return []
    found = []
    for readme in sorted(top.rglob(README)):
        folder = readme.parent
        if folder == top:
            continue
        key = folder.relative_to(top).as_posix()
        try:
            check_key(key)
        except CampaignError:
            continue  # a stray folder (Results, .git); not a campaign
        found.append(
            CampaignInfo(
                key=key,
                title=_title(readme) or key,
                folder=folder,
                own_store=False,
            )
        )
    return sorted(found, key=lambda c: c.key.split("/"))


def store_file(project_root: Path, key: str, store_name: str, default: Path) -> Path:
    """The store a study in campaign ``key`` reads and writes: the
    nearest ``store_name`` from the campaign up to ``campaigns/``,
    ``default`` (the project's) when none has one. ``key`` "" is the
    project itself."""
    if not key:
        return Path(default)
    top = root_of(project_root).resolve()
    folder = folder_of(project_root, key).resolve()
    while folder != top and top in folder.parents:
        candidate = folder / store_name
        if candidate.is_file():
            return candidate
        folder = folder.parent
    return Path(default)


def create(
    project_root: Path,
    key: str,
    question: str = "",
    copy_of: Path | None = None,
) -> Path:
    """Make campaign ``key``: its folder and a README to fill in.

    A sub-campaign's parent must exist already. ``copy_of`` is the store
    it would otherwise use (its parent's, or the project's): given, the
    campaign gets its own copy of it, with that store's write record.

    Raises:
        CampaignError: For a bad key, a missing parent, or one that
            exists.
    """
    key = check_key(key)
    parent = key.rpartition("/")[0]
    if parent and not exists(project_root, parent):
        raise CampaignError(
            f"make campaign {parent!r} first: {key!r} is a sub-campaign of it"
        )
    folder = folder_of(project_root, key)
    if (folder / README).exists():
        raise CampaignError(f"campaign {key!r} exists already")
    folder.mkdir(parents=True, exist_ok=True)
    if copy_of is not None and Path(copy_of).is_file():
        copy_of = Path(copy_of)
        shutil.copyfile(copy_of, folder / copy_of.name)
        # From the copy, not the parent's store again: a commit to the
        # parent in between must not make the two differ.
        shutil.copyfile(folder / copy_of.name, folder / BASE_FILE)
        meta = _meta_of(copy_of)
        if meta.is_file():
            shutil.copyfile(meta, _meta_of(folder / copy_of.name))
    # Last: with it the folder is a campaign. One without its own store
    # yet would write to its parent's.
    title = key.rpartition("/")[2].replace("_", " ")
    (folder / README).write_text(
        f"# {title[:1].upper() + title[1:]}\n\n"
        f"**Question.** {question or '(what this campaign answers)'}\n\n"
        "## Log\n\n"
        "- (date: what was run, under which study ids, and what it showed)\n\n"
        "## Conclusion\n\n"
        "(the answer, and whether its values were promoted)\n",
        encoding="utf-8",
    )
    return folder


def target_layers(project_root: Path, key: str) -> list[tuple[str, dict[str, float]]]:
    """``[(campaign key, its own parameter targets)]`` from the top-level
    campaign down to ``key``, for those that set any
    (``parameter_targets.yaml`` in the campaign's folder). ``key`` "" is
    the project itself: none.

    Raises:
        CampaignError: For a file that is not a mapping of names to
            numbers.
    """
    if not key:
        return []
    parts = check_key(key).split("/")
    found = []
    for n in range(1, len(parts) + 1):
        part_key = "/".join(parts[:n])
        path = folder_of(project_root, part_key) / TARGETS_FILE
        if not path.is_file():
            continue
        try:
            data = yaml.safe_load(path.read_text("utf-8")) or {}
        except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
            raise CampaignError(f"{path}: cannot be read: {exc}") from exc
        if not isinstance(data, dict):
            raise CampaignError(f"{path}: must be a mapping of targets to numbers")
        if data:
            found.append(
                (part_key, {str(k): _target(path, k, v) for k, v in data.items()})
            )
    return found


def _target(path: Path, name, value) -> float:
    """A target's value from its file: a number, also one YAML reads as
    text (``6.5e9``: YAML wants ``6.5e+9``). Not NaN or infinite.

    Raises:
        CampaignError: For anything else.
    """
    number = None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
    elif isinstance(value, str):
        try:
            number = float(value.replace("_", ""))
        except ValueError:
            number = None
    if number is None or not math.isfinite(number):
        raise CampaignError(f"{path}: {name} is not a number ({value!r})")
    return value if isinstance(value, int) else number


def check_targets(project_root: Path, key: str, known) -> None:
    """Refuse a campaign target the project has no target for (a
    misspelt name would be ignored, and the study judged against the
    project's value).

    Raises:
        CampaignError: Naming the campaign, the names and what to do.
    """
    known = set(known)
    for part_key, own in target_layers(project_root, key):
        unknown = sorted(set(own) - known)
        if unknown:
            raise CampaignError(
                f"campaign {part_key} sets parameter target(s) {unknown}, which "
                f"the project does not have: correct "
                f"{folder_of(project_root, part_key) / TARGETS_FILE}, or take "
                f"them out with: campaign target {part_key} "
                + " ".join(f"{name}=" for name in unknown)
                + ' --why "..."'
            )


def targets_of(project_root: Path, key: str) -> dict[str, float]:
    """The parameter targets campaign ``key`` sets on top of the
    project's: its own and its parent campaigns', the nearest winning."""
    merged: dict[str, float] = {}
    for _, own in target_layers(project_root, key):
        merged.update(own)
    return merged


def target_sources(project_root: Path, key: str) -> dict[str, str]:
    """``{target: the campaign that sets it}`` for ``targets_of``."""
    sources: dict[str, str] = {}
    for part_key, own in target_layers(project_root, key):
        sources.update(dict.fromkeys(own, part_key))
    return sources


def set_targets(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    project_root: Path,
    key: str,
    values: dict[str, float | None],
    why: str = "",
    by: str = "",
    written: str = "",
) -> dict[str, float | None]:
    """Write campaign ``key``'s own parameter targets: ``values`` on top
    of what its file has, a None taking the target out (back to the
    parent's, or the project's). Each change is recorded (value, the
    one before, who, why, when) in ``parameter_targets.meta.json``.
    Returns what changed.

    Raises:
        CampaignError: When the campaign is not there.
    """
    problems = problems_of(project_root, key)
    if problems:
        raise CampaignError(problems[0])
    key = check_key(key)
    folder = folder_of(project_root, key)
    own = dict(next((o for k, o in target_layers(project_root, key) if k == key), {}))
    changed: dict[str, float | None] = {}
    for name, value in values.items():
        if value is None:
            if name in own:
                changed[name] = None
        elif own.get(name) != value or name not in own:
            changed[name] = value
    if not changed:
        return {}
    meta_path = folder / TARGETS_META
    meta = {}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text("utf-8"))
        except (OSError, ValueError) as exc:
            raise CampaignError(
                f"{meta_path}: cannot be read ({exc}): correct or remove it first; "
                "it is the record of who set each target"
            ) from exc
        if not isinstance(meta, dict):
            raise CampaignError(
                f"{meta_path}: must be a mapping of targets to their records: "
                "correct or remove it first"
            )
    for name, value in changed.items():
        record = {
            "value": value,
            "before": own.get(name),
            "by": by,
            "why": why,
            "written": written,
        }
        if not isinstance(meta.get(name), list):
            meta[name] = []
        meta[name].append(record)
        if value is None:
            own.pop(name, None)
        else:
            own[name] = value
    path = folder / TARGETS_FILE
    # The targets first: the record never says more than was written.
    if own:
        _replace(
            path,
            f"# Parameter targets of campaign {key}, on top of the project's\n"
            "# (and its parent campaigns'). Its studies run against them.\n"
            '# Set with: campaign target <key> NAME=VALUE --why "..."\n'
            + yaml.safe_dump(own, sort_keys=True, allow_unicode=True),
        )
    elif path.exists():
        try:
            path.unlink()
        except OSError as exc:
            raise CampaignError(f"{path}: cannot be removed: {exc}") from exc
    _replace(meta_path, json.dumps(meta, indent=2) + "\n")
    return changed


def _replace(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` whole or not at all."""
    part = path.with_name(path.name + ".part")
    try:
        part.write_text(text, encoding="utf-8")
        os.replace(part, path)
    except OSError as exc:  # open in another program, say
        part.unlink(missing_ok=True)
        raise CampaignError(f"{path}: cannot be written: {exc}") from exc


def _meta_of(store: Path) -> Path:
    return store.with_name(store.stem + ".meta.json")


def _title(readme: Path) -> str:
    try:
        # Whatever wrote it: PowerShell's Add-Content adds no UTF-8.
        for line in readme.read_text("utf-8", errors="replace").splitlines():
            if line.startswith("# "):
                return line[2:].strip()
    except OSError:
        pass
    return ""
