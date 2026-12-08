"""What a backend must provide, and the plain records it trades in.

A backend turns a study key (``ATS1.eigenmode``) into the files of
a queued study, checks those files, and runs a study from them. The
engine owns the folders, the order, the locks and the rule that a
store is written only after every check passed; it never touches
Ansys, an instrument or a store itself.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class Words:
    """The names a repo's users know the engine's concepts by.

    The engine says task / sequence / subject / store. The simulation
    backend says study / study sequence / input / design variables; a
    measurement backend would say experiment / measurement plan / element /
    calibration database. ``job.yaml`` accepts the backend's word as
    a key (``study: ATS1.kappa``) as well as ``task:``, and the GUI
    prints the backend's word in every header.
    """

    task: str = "task"
    sequence: str = "study sequence"
    subject: str = "subject"
    store: str = "store"
    live: str = "live"
    #: What a study that steps its values towards targets is called
    #: (``engine/job.py`` ``study_type``).
    optimization: str = "Optimization"


@dataclass(frozen=True)
class TaskSpec:
    """One study the backend can queue (for QDO: one template, filled
    in for one subject).

    Attributes:
        key: Stable id (``ATS1.kappa``).
        subject: The subject key it belongs to.
        label: Human name.
        family: Free word for grouping (``eigenmode``, ``capacitance``).
        summary: One line on what it answers / which code generates it.
        minutes: Rough wall time per iteration, None when unmeasured.
        template: The template it is, when that one is filled in for a
            subject (``kappa``): the GUI lists the template once and asks
            for the subject. "" for a task that needs none picked.
        blanks: What the template needs a subject to set (``n``).
        inputs: The values some of them are limited to
            (``{"n": (1, 2)}``); any, for one not in it.
    """

    key: str
    subject: str
    label: str
    family: str = ""
    summary: str = ""
    minutes: float | None = None
    template: str = ""
    blanks: tuple[str, ...] = ()
    inputs: dict = field(default_factory=dict)


@dataclass(frozen=True)
class SequenceEntry:
    """One study of a study sequence, with what it changes from the defaults."""

    task: str
    settings: dict = field(default_factory=dict)
    checks: tuple[str, ...] | None = None
    #: As ``Job.save``: True (when on target), False or ``always``.
    save: bool | str | None = None
    on_failure: str | None = None
    notes: str = ""
    #: The earlier entries (1-based) whose results it needs. None: every
    #: earlier entry that writes back (``save``).
    needs: tuple[int, ...] | None = None
    #: Its analysis (``engine/analysis.py``), None for none.
    analysis: dict | None = None
    #: Its name in the sequence (``r['<name>']`` reads it), "" for none.
    name: str = ""
    #: Every target switched off, the entries kept (the backend's
    #: ``simulation_only``).
    simulation_only: bool = False
    #: Its own parameter-target values (``=`` expressions allowed),
    #: written into its parameter targets file when queued.
    parameter_targets: dict | None = None


@dataclass(frozen=True)
class SequenceSpec:
    """A named sequence of studies. Enqueueing it writes one study
    folder per entry, tagged with the study sequence's id.

    Attributes:
        key: Stable id (``tune_ATS1``, or a study sequence file's stem).
        label: Human name.
        entries: The studies, in order.
        why_ordered: Why that order; shown in the GUI.
        source: The file it came from, or "" for one defined in code.
        campaign: The campaign its studies belong to (``campaign:`` in
            the file), "" for none.
    """

    key: str
    label: str
    entries: tuple[SequenceEntry, ...]
    why_ordered: str = ""
    source: str = ""
    #: The campaign its studies are queued in, "" for none.
    campaign: str = ""
    #: A loop (``repeat:`` in the file): its ``until``, ``set``,
    #: ``max_rounds`` ... (``engine/loop.py``); None for a plain sequence.
    #: Its entries are the round's studies, each with a name.
    loop: dict | None = None


def number_in(key: str) -> int | None:
    """The number of a subject, from its name: 1 for ``Q1``; None when the
    name has none, or several (``coupler_1to2``)."""
    found = re.findall(r"\d+", str(key))
    return int(found[0]) if len(found) == 1 else None


def numbered(number: str, keys, start: str = "n") -> str:
    """The name of a subject known by just its number: with the letters the
    others start with (``R3``) when they all start with the same, else with
    ``start`` (``branch3``)."""
    starts = {re.sub(r"\d+$", "", k) for k in keys if number_in(k) is not None}
    return f"{(starts.pop() if len(starts) == 1 else '') or start}{number}"


def values_for(blanks, inputs: dict, key: str, values: dict) -> dict:
    """What a subject fills a template with: its own values and, for a
    template whose one blank is none of them, its name or its number,
    whichever the template's ``inputs`` list (``{"branch": ("R1", "R2")}``
    or ``{"branch": (1, 2)}``)."""
    out = dict(values)
    if len(blanks) == 1 and blanks[0] not in {"subject", *out}:
        for value in inputs.get(blanks[0], ()):
            if str(value) in (key, str(values.get("n", key))):
                out[blanks[0]] = value
    return out


def outside(inputs: dict, key: str, values: dict) -> str:
    """Why a subject is not one of those a template is limited to (its
    ``inputs``, ``{"n": (1, 2)}``); "" when it is."""
    for name, allowed in inputs.items():
        value = key if name == "subject" else values.get(name, "")
        if str(value) not in map(str, allowed):
            return f"{name} is {' or '.join(map(str, allowed))} in this template"
    return ""


@dataclass(frozen=True)
class SubjectSpec:
    """A thing tuned or characterised on its own (one ATS, one qubit).

    Attributes:
        key: Its name in task keys (``Q1`` of ``Q1.kappa``).
        label: Human name.
        values: What it fills a template's blanks in with (``n: 1``).
    """

    key: str
    label: str
    values: dict = field(default_factory=dict)


@dataclass(frozen=True)
class FileSpec:
    """One editable file of a queued study.

    Attributes:
        name: File name inside the study folder.
        label: Tab title in the GUI.
        optional: True when a missing file is filled in from the
            project when the study starts.
        about: One line shown above the editor.
    """

    name: str
    label: str
    optional: bool = False
    about: str = ""


@dataclass
class Catalog:
    """Everything a backend can enqueue; the GUI's Add menu."""

    tasks: list[TaskSpec] = field(default_factory=list)
    sequences: list[SequenceSpec] = field(default_factory=list)
    subjects: list[SubjectSpec] = field(default_factory=list)
    #: The file the subjects are in, relative to the project, when the GUI
    #: may edit it (the backend's ``save_subjects``); "" when they are in
    #: the project's code.
    subjects_file: str = ""

    def task(self, key: str) -> TaskSpec | None:
        """The task with this key, or None."""
        return next((t for t in self.tasks if t.key == key), None)

    def sequence(self, key: str) -> SequenceSpec | None:
        """The study sequence with this key, or None."""
        return next((c for c in self.sequences if c.key == key), None)


@dataclass
class StepResult:
    """What one study produced.

    ``outputs`` and ``updates`` are deliberately apart. Outputs are what
    was simulated or measured and never reach the store; updates are the
    store values the study proposes, and the engine commits them only
    after every check passed. ``held`` are store values the study tuned and
    found right as they are: nothing is written, but the record says that
    they hold with today's code.
    """

    outputs: dict[str, Any] = field(default_factory=dict)
    updates: dict[str, Any] = field(default_factory=dict)
    files: list[str] = field(default_factory=list)
    message: str = ""
    held: dict[str, Any] = field(default_factory=dict)


@dataclass
class CheckResult:
    """The verdict of one named check."""

    ok: bool
    message: str = ""


@runtime_checkable
class Backend(Protocol):
    """The one object a repo implements to be driven by the engine."""

    name: str
    words: Words

    @property
    def out_dir(self) -> Path:
        """Where ``queue/`` and ``completed/`` live."""

    def catalog(self) -> Catalog:
        """Every study and study sequence. Must be cheap (no Ansys)."""

    def files(self) -> list[FileSpec]:
        """The backend's files in a study folder, in display order."""

    def settings_keys(self) -> set[str]:
        """What ``job.yaml``'s ``settings`` may hold."""

    def check_names(self) -> set[str]:
        """The named checks ``job.yaml``'s ``checks`` may list."""

    def default_settings(self, task: str) -> dict[str, Any]:
        """The settings a new study of this task starts with."""

    def generate(self, task: str, campaign: str = "") -> tuple[dict[str, str], str]:
        """Make a study's files: ``({file name: text}, generated_by)``.
        May import QDO; must not start Ansys. ``campaign``: the campaign
        the study is for (its store's values); only passed when there is
        one, so a backend without campaigns may leave it out."""

    def check_folder(self, folder: Path, job, deep: bool) -> list[str]:
        """Problems with a study's files. ``deep`` rebuilds the objects
        (imports QDO); shallow only parses. Empty means runnable."""

    def resolve_inputs(self, folder: Path, job) -> None:
        """At start: fill in optional files from the project, so the
        folder records exactly what ran."""

    def before_step(self, job) -> None:
        """Put the resource in a known state (close and wait for Ansys)."""

    def run(self, folder: Path, job) -> StepResult:
        """Run the study from its folder."""

    def check(self, name: str, job, result: StepResult) -> CheckResult:
        """A named check (``on_target``, ``mode_identity``)."""

    def commit(
        self, updates: dict[str, Any], campaign: str | None = None
    ) -> dict[str, Any] | None:
        """Write accepted updates to the project's store (``campaign``:
        that campaign's store; the engine passes it only for a study in a
        campaign, so a backend without campaign stores may leave it out)."""

    def store_values(self, campaign: str | None = None) -> dict[str, Any]:
        """The project's store as it stands (``campaign``: as ``commit``)."""

    def describe(self, folder: Path, job) -> dict[str, Any]:
        """What the study would hand its solver, as plain data."""
