"""``job.yaml``: the queue entry of one study, and how it runs.

A study is its whole folder (for QDO: a MiniStudy, opt targets, the
values it ran with). This file is the part the engine reads: which
study it is, where it belongs and how the queue treats it. Example::

    version: 1
    id: s007-revalidate-ats1_eigenmode
    study: ATS1.eigenmode            # the study key (or ``task:``)
    input: ATS1                      # the template's (or ``subject:``)
    sequence: {id: s007, name: revalidate, entry: 3}
    campaign: tuneup_chip/q1_readout # reads and writes that campaign's store
    settings: {iterations: 2}
    checks: [mode_identity]
    save: true                       # write tuned values back when on target
                                     # (always: off target too)
    on_failure: continue             # abort (default) or continue
    notes: ""
    added_by: claude                 # who queued it ("" for the GUI)
    why: "kappa off by 20 %: refit the coupler first"
    created: "2026-11-11 10:00:00"
    generated_by: ministudies/ATS1_eigenmode.yaml

Everything the backend needs besides these lives in the backend's own
files next to it (``ministudy.yaml``, ``opt_targets.yaml``, ...).
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .backend import Words

#: libyaml's loader when PyYAML was built with it (several times faster:
#: the GUI reads every study's job.yaml), else the pure-Python one.
_SafeLoader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)

JOB_FILE = "job.yaml"
VERSION = 1
ON_FAILURE = ("abort", "continue")
#: The check that every target is within its tolerance. ``save: true``
#: asks it of what would be written, ticked or not.
ON_TARGET = "on_target"
#: ``save``: what was tuned is written back off target too, for a study
#: a later one goes on from.
SAVE_ALWAYS = "always"
#: What a check was called before, in files written then.
_CHECK_BEFORE = {"converged": ON_TARGET}
#: The keys a study's subject has, besides the backend's own word for it
#: (``subsystem``: the simulation backend's before).
_SUBJECT_KEYS = ("subject", "subsystem")
_KEYS = {
    "version",
    "id",
    "settings",
    "checks",
    "save",
    "on_failure",
    "needs",
    "notes",
    "added_by",
    "why",
    "created",
    "generated_by",
    "sequence",
    "campaign",
    "requeued_from",
    "requeued_as",  # in files written before; not used
    "restarted_from",
    "analysis",
    "declared_outputs",
    "needs_named",
    "simulation_only",
    "loop",
}


def check_name(name: str) -> str:
    """A check by its name now (``converged`` is ``on_target``)."""
    return _CHECK_BEFORE.get(name, name)


def save_problem(save: Any) -> str:
    """Why ``save`` is not one of its values; "" when it is."""
    if isinstance(save, bool) or save == SAVE_ALWAYS:
        return ""
    return f"save must be true, false or {SAVE_ALWAYS}, not {save!r}"


class JobError(ValueError):
    """``job.yaml`` cannot be used. Carries every problem found."""

    def __init__(self, problems: list[str]):
        self.problems = list(problems)
        super().__init__("; ".join(self.problems))


@dataclass
class Job:
    """One parsed ``job.yaml``. ``raw`` is the mapping as in the file."""

    id: str
    task: str
    subject: str = ""
    settings: dict = field(default_factory=dict)
    checks: list[str] = field(default_factory=list)
    #: Write what it tuned back to the store: True when on target,
    #: ``SAVE_ALWAYS`` in any case.
    save: bool | str = False
    on_failure: str = "abort"
    #: Ids of studies (same project) that must have run successfully
    #: before this one starts -- it uses what they write back. Until
    #: then the runner passes it over and runs the ones after it.
    needs: list[str] = field(default_factory=list)
    notes: str = ""
    #: Who queued it from outside the GUI (``--by``: an agent's name,
    #: "the command line"); "" for a study made in the GUI.
    added_by: str = ""
    #: Why it was queued: the reasoning behind it, for the person who
    #: reviews the queue.
    why: str = ""
    sequence: dict = field(default_factory=dict)
    #: The campaign it belongs to (``tuneup_chip/q1_readout``), "" for none.
    campaign: str = ""
    created: str = ""
    generated_by: str = ""
    #: Its analysis, ``{"function": "module:name", "args": {...}}``; {}
    #: for none (``engine/analysis.py``).
    analysis: dict = field(default_factory=dict)
    #: The outputs it gives, with units, fixed when it was queued:
    #: ``{name: {"unit": ..., "error": bool}}``.
    declared_outputs: dict = field(default_factory=dict)
    #: The names it reads needed studies by (``r['<name>']``):
    #: ``{name: id}``, beside ``needs``.
    needs_named: dict = field(default_factory=dict)
    #: Every target off when queued: it measures, nothing is judged or
    #: written back.
    simulation_only: bool = False
    #: A loop's study: ``{id, round, entry, attempt}`` (``engine/loop.py``).
    loop: dict = field(default_factory=dict)
    raw: dict = field(default_factory=dict, repr=False)
    #: Set by the runner when the study starts, never written: what it
    #: reads of the studies it needs (``engine/resolve.py``).
    results: dict = field(default_factory=dict, repr=False)
    result_sources: dict = field(default_factory=dict, repr=False)

    def to_raw(self, words: Words = Words()) -> dict:
        """The mapping to write, in a fixed, readable order."""
        out: dict[str, Any] = {
            "version": VERSION,
            "id": self.id,
            words.task: self.task,
        }
        if self.subject:
            out[words.subject] = self.subject
        if self.sequence:
            out["sequence"] = dict(self.sequence)
        if self.campaign:
            out["campaign"] = self.campaign
        out["settings"] = dict(self.settings)
        out["checks"] = list(self.checks)
        out["save"] = self.save
        out["on_failure"] = self.on_failure
        if self.needs:
            out["needs"] = list(self.needs)
        out["notes"] = self.notes
        if self.added_by:
            out["added_by"] = self.added_by
        if self.why:
            out["why"] = self.why
        if self.created:
            out["created"] = self.created
        if self.generated_by:
            out["generated_by"] = self.generated_by
        if self.analysis:
            out["analysis"] = dict(self.analysis)
        if self.declared_outputs:
            out["declared_outputs"] = {
                k: dict(v) for k, v in self.declared_outputs.items()
            }
        if self.needs_named:
            out["needs_named"] = dict(self.needs_named)
        if self.simulation_only:
            out["simulation_only"] = True
        if self.loop:
            out["loop"] = dict(self.loop)
        for key in ("requeued_from", "restarted_from"):
            if self.raw.get(key):
                out[key] = self.raw[key]
        return out


#: A study's type besides the backend's optimization (``study_type``).
PARAMETER_SWEEP = "Parameter sweep"
SINGLE_ITERATION = "Single iteration"


def study_type(
    settings: dict | None, simulation_only: bool = False, words: Words = Words()
) -> str:
    """What a study does: a parameter sweep (it has a ``sweep`` setting:
    one solve per value, nothing written back), a single iteration
    (``iterations: 1``, or simulation only: nothing is stepped), else
    the backend's optimization (``words.optimization``: steps its design
    variables towards the targets, the project's iterations when none
    are given)."""
    settings = settings or {}
    if settings.get("sweep"):
        return PARAMETER_SWEEP
    iterations = settings.get("iterations")
    if simulation_only or str(iterations).strip() == "1":
        return SINGLE_ITERATION
    return words.optimization


def parse_job(raw: Any, words: Words = Words(), folder_id: str = "") -> Job:
    """Parse a ``job.yaml`` mapping.

    Raises:
        JobError: Listing every problem -- and only JobError, whatever
            the file holds, so one malformed study cannot take a caller
            (the GUI's queue view) down with it.
    """
    try:
        return _parse_job(raw, words, folder_id)
    except JobError:
        raise
    except Exception as exc:  # noqa: BLE001 -- any malformed content
        raise JobError(
            [f"{JOB_FILE} cannot be read: {type(exc).__name__}: {exc}"]
        ) from exc


def _parse_job(raw: Any, words: Words, folder_id: str) -> Job:
    if not isinstance(raw, dict):
        raise JobError([f"{JOB_FILE} must hold a mapping"])
    problems: list[str] = []
    task_keys = [k for k in ("task", words.task) if k in raw]
    subject_keys = [k for k in (*_SUBJECT_KEYS, words.subject) if k in raw]
    known = _KEYS | {"task", words.task, *_SUBJECT_KEYS, words.subject}
    extra = sorted(set(raw) - known)
    if extra:
        problems.append(f"unknown key(s) {extra}")
    if raw.get("version", VERSION) != VERSION:
        problems.append(
            f"version {raw.get('version')!r}: this engine " f"reads version {VERSION}"
        )
    if len(set(task_keys)) != 1:
        problems.append(f"name exactly one {words.task!r}")
    task = str(raw[task_keys[0]]) if task_keys else ""
    job_id = str(raw.get("id") or folder_id)
    if folder_id and job_id != folder_id:
        problems.append(f"id {job_id!r} does not match its folder " f"{folder_id!r}")
    settings = raw.get("settings") or {}
    if not isinstance(settings, dict):
        problems.append("settings must be a mapping")
        settings = {}
    settings = numbers(settings)
    checks = raw.get("checks") or []
    if isinstance(checks, str):
        checks = [checks]
    if not isinstance(checks, list) or not all(isinstance(c, str) for c in checks):
        problems.append(f"checks must be a list of names, not {checks!r}")
        checks = []
    for key in ("notes", "created", "generated_by", "added_by", "why"):
        if raw.get(key) is not None and not isinstance(raw.get(key), str):
            problems.append(f"{key} must be text")
    save = raw.get("save", False)
    if why := save_problem(save):
        problems.append(why)
        save = False
    needs = raw.get("needs") or []
    if isinstance(needs, str):
        needs = [needs]
    if not isinstance(needs, list) or not all(isinstance(n, str) for n in needs):
        problems.append(f"needs must be a list of study ids, not {needs!r}")
        needs = []
    if job_id in needs:
        problems.append("a study cannot need itself")
    on_failure = raw.get("on_failure", "abort")
    if on_failure not in ON_FAILURE:
        problems.append(
            f"on_failure {on_failure!r} is not one of " f"{list(ON_FAILURE)}"
        )
    sequence = raw.get("sequence") or {}
    if not isinstance(sequence, dict):
        problems.append("study sequence must be a mapping")
        sequence = {}
    campaign = raw.get("campaign") or ""
    if not isinstance(campaign, str):
        problems.append(f"campaign must be a campaign's name, not {campaign!r}")
        campaign = ""
    analysis = raw.get("analysis") or {}
    if analysis:
        from .analysis import spec_problems

        problems.extend(spec_problems(analysis))
    declared = raw.get("declared_outputs") or {}
    if not isinstance(declared, dict) or not all(
        isinstance(v, dict) for v in declared.values()
    ):
        problems.append("declared_outputs must map each output to its unit and error")
        declared = {}
    needs_named = raw.get("needs_named") or {}
    if not isinstance(needs_named, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in needs_named.items()
    ):
        problems.append("needs_named must map names to study ids")
        needs_named = {}
    if problems:
        raise JobError(problems)
    return Job(
        id=job_id,
        task=task,
        subject=str(raw[subject_keys[0]]) if subject_keys else "",
        settings=dict(settings),
        checks=[check_name(c) for c in checks],
        save=save,
        on_failure=on_failure,
        needs=[str(n) for n in needs],
        notes=str(raw.get("notes") or ""),
        added_by=str(raw.get("added_by") or ""),
        why=str(raw.get("why") or ""),
        sequence=dict(sequence),
        campaign=campaign.replace("\\", "/").strip("/"),
        created=str(raw.get("created") or ""),
        generated_by=str(raw.get("generated_by") or ""),
        analysis=dict(analysis),
        declared_outputs={str(k): dict(v) for k, v in declared.items()},
        needs_named=dict(needs_named),
        simulation_only=raw.get("simulation_only") is True,
        loop=dict(raw.get("loop") or {}) if isinstance(raw.get("loop"), dict) else {},
        raw=dict(raw),
    )


_NUMBER = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")


#: The task of a study made from scratch (no template): ``custom.<name>``.
CUSTOM = "custom"


def slug_name(text: str) -> str:
    """A name safe in a task key and a file name: letters, digits, _."""
    return re.sub(r"[^0-9A-Za-z_]+", "_", str(text or "")).strip("_")


def is_custom(task: str) -> bool:
    """Whether a task names a study made from scratch."""
    return str(task).startswith(CUSTOM + ".")


def numbers(value: Any) -> Any:
    """Read number-looking strings as numbers, all the way down.

    PyYAML follows YAML 1.1, where ``1e-3`` and ``4.9e9`` (no dot or no
    sign in the exponent) are strings. A setting written that way would
    reach the solver as text, so settings are passed through this.
    """
    if isinstance(value, dict):
        return {k: numbers(v) for k, v in value.items()}
    if isinstance(value, list):
        return [numbers(v) for v in value]
    if isinstance(value, str) and _NUMBER.match(value.strip()):
        text = value.strip()
        if re.fullmatch(r"[+-]?\d+", text):
            return int(text)
        return float(text)
    return value


_EXPONENT = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)[eE][+-]?\d+$")


def exponent_floats(value: Any) -> Any:
    """Read exponent-form strings (``1e-3``, ``4.9e9``) as floats, all
    the way down, and nothing else.

    Those are what PyYAML (YAML 1.1) leaves as text although they were
    written as numbers. Unlike ``numbers`` this keeps ``"15"`` or
    ``"2025"`` text: in an object's arguments a string of digits can be a
    name (a component, a pin, a design name) and must stay one.
    """
    if isinstance(value, dict):
        return {k: exponent_floats(v) for k, v in value.items()}
    if isinstance(value, list):
        return [exponent_floats(v) for v in value]
    if isinstance(value, str) and _EXPONENT.match(value.strip()):
        return float(value.strip())
    return value


def job_file(folder: Path) -> Path:
    """A study folder's queue-entry file, ``job.yaml``."""
    return Path(folder) / JOB_FILE


def load_job(folder: Path, words: Words = Words()) -> Job:
    """Read ``<folder>/job.yaml``.

    Raises:
        JobError: If it is missing or not valid.
    """
    path = job_file(folder)
    try:
        for attempt in range(5):
            try:
                text = path.read_text(encoding="utf-8")
                break
            except PermissionError:  # being replaced, or scanned
                if attempt == 4:
                    raise
                time.sleep(0.05)
        raw = yaml.load(text, Loader=_SafeLoader)
    except FileNotFoundError as exc:
        raise JobError([f"{path.parent.name} has no {JOB_FILE}"]) from exc
    except OSError as exc:
        raise JobError([f"{JOB_FILE} cannot be read: {exc}"]) from exc
    except UnicodeDecodeError as exc:
        raise JobError([f"{JOB_FILE} is not UTF-8 text: save it as UTF-8"]) from exc
    except yaml.YAMLError as exc:
        raise JobError([f"{JOB_FILE} is not valid YAML: {exc}"]) from exc
    return parse_job(raw, words, folder_id=_folder_id(Path(folder)))


def _folder_id(folder: Path) -> str:
    """A queued folder is named by its id; a completed one carries it
    before its start time (``parse_completed``)."""
    name = folder.name
    if name.startswith(".claimed-"):
        return name[len(".claimed-") :]
    return parse_completed(name)[0]


#: What a failed study's completed folder ends with.
FAILED = "_failed"
#: A start time as folder names carry it (``state.stamp``), with the
#: ``-2``, ``-3`` that keeps two starts in one second apart.
_STAMP = r"\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}(?:-\d+)?"
_COMPLETED = re.compile(rf"^(?P<id>.+)_(?P<stamp>{_STAMP})$")


def completed_name(job_id: str, stamp: str) -> str:
    """``<id>_<start>``, e.g. ``s001-tune_ATS1-ats1_kappa_2026-11-11T
    14-02-33``: a name sort groups each study sequence's studies."""
    return f"{job_id}_{stamp}"


def parse_completed(name: str) -> tuple[str, str]:
    """``(id, start)`` of a completed folder's name (``_failed`` or not).

    The start time has a fixed shape, so it is found from the right
    although ids hold underscores; a name without one is all id.
    """
    base = name[: -len(FAILED)] if name.endswith(FAILED) else name
    new = _COMPLETED.match(base)
    if new:
        return new.group("id"), new.group("stamp")
    return base, ""


def is_completed_name(name: str) -> bool:
    """Whether a folder in ``completed/`` is a study's."""
    return bool(parse_completed(name)[1])


class _Dumper(yaml.SafeDumper):
    """The safe one, which numpy's numbers and arrays are plain for too."""


def _plain(dumper, data):
    if not hasattr(data, "tolist"):
        return dumper.represent_undefined(data)
    return dumper.represent_data(data.tolist())


_Dumper.add_multi_representer(object, _plain)


def dump_yaml(data: Any, header: str | None = None) -> str:
    """YAML text, block style, keys in the given order, with a comment
    header (each line prefixed ``# ``)."""
    text = yaml.dump(
        data,
        Dumper=_Dumper,
        sort_keys=False,
        allow_unicode=True,  # å, µ, → as themselves; files are UTF-8
        width=79,
        default_flow_style=False,
    )
    if header:
        lines = "".join(
            f"# {line}\n" if line else "#\n" for line in header.splitlines()
        )
        text = lines + text
    return text
