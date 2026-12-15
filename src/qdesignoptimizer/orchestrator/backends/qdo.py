"""The QDO backend: a queued study is a folder of files QDO runs from.

::

    job.yaml                 engine: the queue entry (which study, its
                             study sequence, run settings, checks, save)
    ministudy.yaml           the MiniStudy, as its constructor call
    opt_targets.yaml         the OptTargets (QDO helper calls or explicit)
    parameter_targets.yaml   optional: only the targets you set here
    design_variables.json    optional: only the variables you set here

A study exists only as such a folder. It is made from the project's
templates (see ``qdo_templates``): one MiniStudy template
(``<design>/ministudies/<name>.yaml``, one MiniStudy), filled in,
and every opt target of the project (``<design>/opt_targets/*.yaml``)
whose modes are all modes of that MiniStudy -- for a ``capacitance``
target, whose Ansys conductors belong to the components of one of its
chained capacitance studies (``measures_capacitance``). The files are what runs,
so an edit there is the study. The two optional files hold only what
you set; when the study starts, everything else is pulled from the
project -- after every study above it has written back -- and the
completed folder records the full set that ran.

**Which targets start switched on.** Every fitting target is written
into the study; one the study cannot produce is written with
``active: false`` (kept, so it is one flag to switch on in a copy of the
study, and left out when the OptTargets are built). A target is tuned in
one kind of simulation -- its ``simulation:`` field, else by its
parameter: ``kappa``, ``charge_line_limited_t1`` and ``capacitance`` in
a capacitance study, everything else in an eigenmode solve -- and starts
on when the MiniStudy measures its parameter in that kind
(``study_parameters``): the eigenmode solve gives each mode's frequency
and linewidth and the nonlinearities, each chained decay study the one
parameter of its type for its mode (and wins over the eigenmode value,
as in QDO). Of two targets that tune one design variable or chase one
parameter, only the first starts on, and the study check refuses two
switched on. A target the project itself marks ``active: false`` stays
off.

**On target** is judged per target against the last iteration, by its
``tolerance:`` (relative, or ``{abs: ...}``), else the one its parameter
has in the project's ``parameter_specs``; a project's ``on_target`` hook,
when it has one, judges the targets without either.

**Simulation only**: a study whose ``opt_targets.yaml`` switches no
target on (``targets: []``) runs its MiniStudy and records what it
measured; it tunes nothing, writes nothing back and is not judged (a
``on_target`` check on it fails, rather than vouch for nothing).

Solver settings (passes, ``delta_f``, mesh) are written in the
MiniStudy, and the orchestrator has no setting of its own that overrides
them. What a project's ``solve`` does with them is the project's.

What a step writes back: the design variables its OptTargets tune and
the optimizer moved, compared with the values the study started from
(and only those the project's file has). A variable you set in the
folder that no target tunes is used for this study only and never
written back.

Nothing here imports QDO or qiskit-metal at module scope; the project
hooks and ``qdo_files`` do, when a study is generated, checked or run.
"""

from __future__ import annotations

import difflib
import importlib
import importlib.util
import inspect
import json
import logging
import math
import os
import re
import threading
from collections.abc import Iterable
from dataclasses import replace
from numbers import Real
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Protocol

import yaml

from ..engine import state as st
from ..engine.backend import (
    Catalog,
    CheckResult,
    FileSpec,
    StepResult,
    SubjectSpec,
    TaskSpec,
    Words,
    values_for,
)
from ..engine.expressions import Expression
from ..engine.imports import imported
from ..engine.job import ON_TARGET, dump_yaml, is_custom, numbers
from ..engine.packages import versions
from ..engine.queue import INPUTS
from ..engine.sequence import load_sequence_dir
from . import qdo_conductors, qdo_record
from ._store import (
    SwitchableStore,
    read_json,
    record_writes,
    sources_text,
    update_json,
    uses_job_store,
)
from .qdo_study_check import value_problems
from .qdo_templates import (
    INPUTS_FILE,
    LOCAL,
    MINISTUDY_DIR,
    TARGETS_DIR,
    Template,
    TemplateError,
    component_names,
    discover_templates,
    dump_inputs,
    evaluate,
    filled_names,
    has_expressions,
    listed_inputs,
    load_inputs,
    load_targets,
    local_targets,
    put_back,
    read_inputs,
    render,
    study_values,
    template_files,
    write_ministudy,
    write_targets,
)

log = logging.getLogger(__name__)

WORDS = Words(
    task="study",
    sequence="study sequence",
    subject="input",
    store="design variables",
    live="solve",
    optimization="ANMod optimization",
)

SEQUENCE_DIR = "study_sequences"
MINISTUDY, TARGETS = "ministudy.yaml", "opt_targets.yaml"
PARAMS, VARIABLES = "parameter_targets.yaml", "design_variables.json"

_MINISTUDY_HEADER = """\
MiniStudy for {task}, made {when} from
  {by}
The study runs from this file, not from the template: edit freely.
The solver settings (nbr_passes, delta_f, mesh) are set here; the
queue entry (job.yaml) has none.
The template's "=..." values (a capacitance study's mode_freq_GHz, for
one) are filled in when the study starts, from the parameter targets and
design variables it runs with; type a number to fix one."""

#: A line of a generated opt_targets.yaml's header saying why a target is
#: kept but switched off, or not in the file. (Both were "not here" once.)
_TARGET_NOTE = re.compile(r"#\s*(?:off|not here): (.*)")

_TARGETS_HEADER = """\
OptTargets for {task}, generated {when}:
every opt target of the project whose modes are all modes of this
study's MiniStudy. One with
"active: false" is kept here and not used; switch it on to use it.
Per target, optional: tolerance (relative, or {{abs: ...}}) -- how close
the last iteration must come to be on target (for the "on_target" check,
and to write back with save: true).
Two forms:
  helper: + args:  calls that QDO helper; the formula stays QDO's
  explicit fields  prop_to is an expression of p['<param>'] and
                   v['<design variable>'] (+ - * / **, abs, sqrt, exp,
                   log, log10, min, max, pi, e)"""


class QDOProject(Protocol):
    """How a design project plugs in: its adapter (``orchestrator.py``).

    The adapter says HOW the project solves. WHAT can be queued is not
    listed here: it is the project's templates, in ``<root>/ministudies``
    and ``<root>/opt_targets`` (or the folders ``ministudy_dir`` and
    ``opt_targets_dir`` name), filled in for its template inputs
    (``<root>/template_inputs.yaml``), and its study sequences, in
    ``<root>/study_sequences`` (or ``sequence_dir``).
    """

    #: The design folder; ``out/`` lives under it.
    root: Path
    #: The design variables file: the store.
    design_variables_file: Path

    def settings_keys(self) -> set[str]:
        """What ``job.yaml``'s ``settings`` may hold: how the study is
        run (iterations, retries), not what the solver is told -- that
        is the MiniStudy's."""

    def default_settings(self, task: TaskSpec) -> dict:
        """The settings a new study of this template starts with."""

    def parameter_targets(self) -> dict[str, float]:
        """The project's PARAM_TARGETS."""

    def before_step(self) -> None:
        """Put Ansys in a known state before a solve."""

    def solve(
        self,
        study,
        targets,
        folder: Path,
        settings: dict,
        design_variables: dict,
        parameter_targets: dict,
    ):
        """Build the chip with ``design_variables``, run the optimization
        against ``parameter_targets`` with its outputs in ``folder``, and
        return the ``DesignAnalysis``. Raises when a check that has to run
        every iteration fails (mode identity)."""

    # Optional:
    # ``parameter_specs() -> {param: {"tolerance": ..., "unit": ...}}``:
    #   the specification beside the values: a parameter's tolerance
    #   (relative, or {abs: ...} in its unit) for targets that set none
    #   of their own, and its unit where its kind does not fix it (a
    #   free-form key such as ``RO1_RF1_g``);
    # ``on_target(analysis) -> {param: (deviation, within tolerance)}``:
    #   the project's own verdict for targets that set no ``tolerance``
    #   (a frequency's deviation in Hz, any other's as a fraction);
    # ``subjects``: the template inputs in code, for a project that has no
    #   ``template_inputs.yaml`` (which the GUI can edit) and does not just
    #   list them in its templates: ``{key: {"label": ..., "values":
    #   {...}}}`` -- ``values`` are the ``{placeholders}`` a template is
    #   filled in with for it -- or just ``{key: label}``;
    # ``sequence_dir``: where study sequence files are, if not
    #   ``<root>/study_sequences``;
    # ``study_sequences(tasks) -> [SequenceSpec]``: study sequences built in code;
    # ``resolve(task: TaskSpec, settings) -> list[str]``: the project's
    #   own refusals (a MiniStudy with too few passes, say);
    # ``modes_checked(settings) -> bool``: whether ``solve`` checks, on
    #   every iteration, that each mode is the intended one (False when
    #   these settings switch that off). Without this hook a study's
    #   ``mode_identity`` check fails: nothing vouches for it;
    # ``reload()``: re-import project modules (the GUI's "Reload templates");
    # ``code_modules``: extra top-level modules a study file may name;
    # ``code_files() -> [path]``: the chip's code, whose change reloads it
    #   and holds a half run study sequence (else the ``.py`` files among
    #   ``design_files()`` and the adapter's own). The files these import
    #   are found; a data file the design reads (a layout, a table) is not:
    #   name it here. A copy is kept for every version studies ran with;
    # ``design(variables)``: the qiskit-metal design built with them (the
    #   store's when None), to check names and draw studies. Taking
    #   ``**render_kwargs`` too, it is built for a run's picture with the
    #   render arguments the solve renders that run with (``_render_kwargs``;
    #   they may turn the airbridges off, say);
    # ``design_files() -> [path]``: what ``design`` is built from: a change
    #   builds it again;
    # ``template_values() -> {name: value}``: values every template can be
    #   filled in with;
    # ``ministudy_dir``, ``opt_targets_dir``: where the templates are, if
    #   not ``<root>/ministudies`` and ``<root>/opt_targets``.
    # ``path_limit``, ``solver_files``, ``path_limit_note``: what the
    # solver writes into a study's folder and the longest path it takes
    # (Ansys: 259 characters) -- a study past it is warned about.
    # ``bridge_settings(solver)``: ``(size, threshold, offset, label)``
    # of the wire bonds the project's solve really puts in, for
    # ``"hfss"`` or ``"q3d"`` (None: the study's own) -- for the picture
    # of a study, when the solve overrides the study's settings.


#: The module of the analyses that ship with QDesignOptimizer.
SHIPPED_ANALYSES = "qdesignoptimizer.orchestrator.analyses"


class QDOBackend(SwitchableStore):
    """Drives a :class:`QDOProject` through the engine's interface."""

    name = "qdo"
    words = WORDS

    def __init__(self, project: QDOProject):
        # QDO's logger module, on first import, removes the first
        # StreamHandler on the root logger -- a FileHandler is one. Import
        # it now, before a worker's log file or a study's study.log is
        # attached, or the first solve (importing DesignAnalysis) would
        # silently take that handler away.
        import qdesignoptimizer.logger  # noqa: F401  pylint: disable=unused-import

        self.project = project
        self._templates: dict[str, Template] = {}
        self._targets: list[dict] = []
        self._template_stamp: tuple = ()
        #: ``_inputs``' file as last read, with its stamp.
        self._inputs_kept: tuple[tuple, dict, list[str]] | None = None
        self._design_lock = threading.RLock()
        self._discovery_problems: list[str] = []
        self.catalog_problems: list[str] = []
        extra = getattr(project, "code_modules", ())
        if extra:
            from . import qdo_files as qf

            qf.allow_modules(*extra)

    @property
    def path_limit(self) -> int | None:
        return getattr(self.project, "path_limit", None)

    @property
    def solver_files(self) -> tuple:
        return tuple(getattr(self.project, "solver_files", ()) or ())

    @property
    def path_limit_note(self) -> str:
        return getattr(self.project, "path_limit_note", "")

    @property
    def out_dir(self) -> Path:
        return Path(self.project.root) / "out"

    # -- catalog ---------------------------------------------------------

    @property
    def ministudy_dir(self) -> Path:
        """Ministudy templates: ``<design>/ministudies/`` by default."""
        return Path(
            getattr(self.project, "ministudy_dir", None)
            or Path(self.project.root) / MINISTUDY_DIR
        )

    @property
    def opt_targets_dir(self) -> Path:
        """Opt-target files: ``<design>/opt_targets/`` by default."""
        return Path(
            getattr(self.project, "opt_targets_dir", None)
            or Path(self.project.root) / TARGETS_DIR
        )

    @property
    def sequence_dir(self) -> Path:
        """Study sequence files: ``<design>/study_sequences/`` by default."""
        return Path(
            getattr(self.project, "sequence_dir", None)
            or Path(self.project.root) / SEQUENCE_DIR
        )

    @property
    def inputs_file(self) -> Path:
        """Where the template inputs are, unless the adapter has them in code."""
        return Path(self.project.root) / INPUTS_FILE

    def _subjects_in_code(self) -> bool:
        """Whether the template inputs are the adapter's ``subjects``."""
        return bool(
            getattr(self.project, "subjects", None) and not self.inputs_file.is_file()
        )

    def _inputs(self) -> tuple[dict[str, dict], list[str]]:
        """``template_inputs.yaml`` as read, kept until the file changes."""
        path = self.inputs_file
        try:
            stat = path.stat()
        except OSError:
            return {}, []
        stamp = (str(path), stat.st_mtime_ns, stat.st_size)
        kept = self._inputs_kept
        if kept is None or kept[0] != stamp:
            found, problems = load_inputs(path)
            if getattr(self.project, "subjects", None):
                problems = [
                    *problems,
                    f"{path.name} has the template inputs: the adapter's subjects are "
                    "not used, remove them",
                ]
            kept = self._inputs_kept = (stamp, found, problems)
        return dict(kept[1]), list(kept[2])

    def subjects(self, ministudy_dir: Path | None = None) -> dict[str, dict]:
        """The project's template inputs, ``{key: {label, values}}``: those of
        ``template_inputs.yaml`` and those the templates list themselves; or
        the adapter's ``subjects`` (a mapping or a label each).
        ``ministudy_dir``: were the templates those there.
        """
        if not self._subjects_in_code():
            return self._with_listed(self._inputs()[0], ministudy_dir)
        out = {}
        for key, value in self.project.subjects.items():  # type: ignore[attr-defined]
            if isinstance(value, dict):
                item = dict(value)
            else:
                item = {"label": value}
            out[str(key)] = {
                "label": item.get("label") or str(key),
                "values": dict(item.get("values") or {}),
            }
        return out

    def _with_listed(
        self, known: dict[str, dict], ministudy_dir: Path | None = None
    ) -> dict[str, dict]:
        """``known`` and the inputs the templates list besides, read again
        when a template changed."""
        folder = ministudy_dir or self.ministudy_dir
        stamp = (repr(known), _stamp(folder.glob("*.yaml")))
        kept = getattr(self, "_listed_kept", None)
        if kept is None or kept[0] != stamp:
            found = listed_inputs(folder, known, self.template_values())
            kept = self._listed_kept = (stamp, found)
        return {**known, **kept[1]}

    def save_subjects(self, subjects: dict, before: dict, keep: list[str]) -> str:
        """Write ``template_inputs.yaml``. Returns what was written.

        Args:
            subjects: ``{key: {"label", "values"}}``, in order.
            before: The same, as it was when the edit began: a change made
                meanwhile is not written over.
            keep: Studies (``Q1.resonator_kappa``) that must still exist:
                the ones waiting to run.

        Raises:
            TemplateError: When it cannot be saved; nothing is written.
        """
        if self._subjects_in_code():
            raise TemplateError(
                "the template inputs are the adapter's subjects "
                "(orchestrator.py): edit them there"
            )
        path = self.inputs_file
        # The file as it is, not as last read: its time moves in steps.
        now, problems = load_inputs(path) if path.is_file() else ({}, [])
        if problems:
            raise TemplateError(f"mend the file first: {'; '.join(problems)}")
        if self._with_listed(now) != before:
            raise TemplateError(
                f"{path.name} or a template was changed meanwhile: open "
                "Template inputs again"
            )
        found, problems = read_inputs(subjects)
        if problems:
            raise TemplateError("; ".join(problems))
        made = discover_templates(
            self.ministudy_dir,
            {k: v["values"] for k, v in self._with_listed(found).items()},
            self.template_values(),
        )[0]
        gone = sorted((set(keep) & set(self.templates())) - {t.key for t in made})
        if gone:
            raise TemplateError(
                f"studies of {', '.join(gone)} are waiting to run and would no "
                "longer be known: run or remove them first"
            )
        st.write_text(path, dump_inputs(found))
        self._inputs_kept = None
        self._template_stamp = ()
        return path.name

    def misfits(self) -> dict[str, str]:
        """``{study: why}`` for each template filled in for a template input
        whose Qiskit components the design does not have (``{}`` without a
        ``design()`` hook, or when it does not build). Builds the design,
        kept until it changes."""
        have = self.design_component_names()
        if have is None:
            return {}
        found = {
            key: self.lacking(template, have)
            for key, template in self.templates().items()
            if template.blanks
        }
        return {key: why for key, why in found.items() if why}

    def misfit(self, study: str, subject: str, values: dict) -> str:
        """Why the template of ``study`` would not fit a template input that is
        not listed yet (``misfits``); "" when it fits or cannot be told."""
        have = self.design_component_names()
        template = self.templates().get(study)
        if have is None or template is None:
            return ""
        return self.lacking(
            replace(
                template,
                subject=subject,
                values=values_for(template.blanks, template.inputs, subject, values),
            ),
            have,
        )

    def lacking(self, template: Template, have: set) -> str:
        """Why a template does not fit a design with the components
        ``have``; "" when it does."""
        try:
            missing = sorted(component_names(template, self.template_values()) - have)
        except TemplateError as exc:
            return str(exc)
        return f"the design has no {', '.join(missing)}" if missing else ""

    def template_page(self, key: str) -> dict[str, Any] | None:
        """What the template of study ``key`` holds, its keys kept
        (``qdo_template_page``). Builds the design, as ``misfits``."""
        from .qdo_template_page import template_page

        names = self.design_component_names()
        design = self._design_cache[1] if names is not None else None
        return template_page(self, key, names, design)

    def save_template_page(
        self, key: str, edited: dict[str, dict], *, keep: list[str]
    ) -> tuple[str, str]:
        """Write what was edited on a template's page (``template_page``'s
        ``edit``) to the project's files, all of it or nothing: its
        arguments and errors are ``qdo_template_edit.save``'s.

        Returns:
            What was written ("" for no change), and the key of a study
            the template makes now.
        """
        from .qdo_template_edit import save

        template = self.templates().get(key)
        if template is None:
            raise TemplateError(f"no study template {key!r}")
        files, made = save(self, template, edited, keep)
        return ", ".join(files), made

    def forget_templates(self) -> None:
        """Read the templates anew: a file was written just now."""
        self._template_stamp = ()

    def project_targets(self) -> list[dict]:
        """The project's opt-target entries (named, unique), as its
        files hold them."""
        self.templates()
        return list(self._targets)

    def templates(self) -> dict[str, Template]:
        """Every queueable study by key, from the project's templates.
        Re-read whenever a template file changed."""
        files = template_files(self.ministudy_dir, self.opt_targets_dir)
        subjects = {k: v["values"] for k, v in self.subjects().items()}
        stamp = (_stamp(files), repr(subjects))
        if stamp != self._template_stamp:
            found, problems = discover_templates(
                self.ministudy_dir, subjects, self.template_values()
            )
            self._targets, more = load_targets(self.opt_targets_dir)
            problems.extend(more)
            templates: dict[str, Template] = {}
            for template in found:
                if template.key in templates:
                    problems.append(
                        f"{template.source}: {template.key} is also "
                        f"defined at {templates[template.key].source}"
                    )
                    continue
                templates[template.key] = template
            self._templates = templates
            self._discovery_problems = problems
            self._template_stamp = stamp
        return self._templates

    def catalog(self) -> Catalog:
        templates = self.templates()
        known_subjects = self.subjects()

        def subject_label(key):
            return known_subjects.get(key, {}).get("label") or key

        tasks = []
        for gen in templates.values():
            name = gen.name.replace("_", " ")
            tasks.append(
                TaskSpec(
                    key=gen.key,
                    subject=gen.subject,
                    label=(
                        f"{subject_label(gen.subject)} {name}" if gen.subject else name
                    ),
                    family=gen.family,
                    summary=gen.call_text(),
                    template=gen.ministudy_file.stem if gen.blanks else "",
                    blanks=gen.blanks,
                    inputs=gen.inputs,
                )
            )
        subjects = [
            SubjectSpec(key, item["label"], item["values"])
            for key, item in known_subjects.items()
        ]
        hook = getattr(self.project, "study_sequences", None)
        sequences = list(hook(tasks)) if hook is not None else []
        problems = list(self._discovery_problems)
        in_code = self._subjects_in_code()
        if not in_code:
            problems.extend(self._inputs()[1])
        specs, more = load_sequence_dir(self.sequence_dir, self.words)
        known = {c.key for c in sequences}
        sequences.extend(s for s in specs if s.key not in known)
        problems.extend(more)
        self.catalog_problems = problems
        return Catalog(
            tasks=tasks,
            sequences=sequences,
            subjects=subjects,
            subjects_file="" if in_code else self.inputs_file.name,
        )

    def files(self) -> list[FileSpec]:
        return [
            FileSpec(
                MINISTUDY,
                "MiniStudy",
                about="What is simulated (components, ports, modes, "
                "junctions) and how finely (passes, mesh). This study's own "
                "copy, made with it: a later change to the template does not "
                "reach it. Its = values are filled in when the study starts.",
            ),
            FileSpec(
                TARGETS,
                "Opt targets",
                about="Which design variable is changed to bring which "
                "parameter to its target, and how close counts as on target. "
                "This study's own copy, made with it: a later change to the "
                "project's opt targets does not reach it.",
            ),
            FileSpec(
                PARAMS,
                "Parameter targets",
                optional=True,
                about="The values to reach: frequencies, linewidths. Read from "
                "the project when the study starts, so a change there still "
                "reaches it. One set here is for this study only, and wins.",
            ),
            FileSpec(
                VARIABLES,
                "Design variables",
                optional=True,
                about="The geometry it starts from. Read when the study starts, "
                "from its campaign or else the project, with what the studies "
                "before it wrote back. One set here is for this study only, "
                "and wins.",
            ),
        ]

    def settings_keys(self) -> set[str]:
        return set(self.project.settings_keys())

    def check_names(self) -> set[str]:
        return {ON_TARGET, "mode_identity"}

    def checks_off(self, settings: dict) -> dict[str, str]:
        """``{check: why}`` of those no study with these settings could
        pass, whatever it solves. None: ``mode_identity`` is also read off
        the study's own results (``qdo_record.mode_identity``), so an
        eigenmode study can pass it without the project's
        ``modes_checked`` hook."""
        return {}

    def code_files(self) -> list[str]:
        """The project's code, whose change reloads it and holds a half
        run study sequence for a decision (``engine/code_change.py``):
        the project's ``code_files()`` if it has one, else the Python
        files among its ``design_files()`` and the file of its adapter
        class (``orchestrator.py``); and every file of the user's own that
        these import."""
        return sorted(str(p) for p in imported(self._named_code()).files)

    def design_code(self) -> list[str]:
        """Of ``code_files``, those the chip is built from: the Python
        files among ``design_files()`` with what they import, and the files
        named that are no Python (a layout the design reads). All of them
        for a project without ``design_files()``."""
        named = self._named_code()
        design = [
            p
            for p in getattr(self.project, "design_files", lambda: [])()
            if str(p).endswith(".py")
        ]
        if not design:
            return self.code_files()
        data = [p for p in named if not str(p).endswith(".py")]
        return sorted(str(p) for p in imported([*design, *data]).files)

    def code_names(self) -> dict[str, str]:
        """``{file: the name it is imported by}`` of ``code_files``."""
        return {str(p): n for p, n in imported(self._named_code()).files.items()}

    def code_packages(self) -> dict[str, dict]:
        """The versions of the packages the project's code is run with
        (``packages.versions``)."""
        return versions(imported(self._named_code()).packages)

    def _named_code(self) -> list[str]:
        """The code files the project names, without what they import."""
        hook = getattr(self.project, "code_files", None)
        if hook is not None:
            files = list(hook())
        else:
            files = [
                p
                for p in getattr(self.project, "design_files", lambda: [])()
                if str(p).endswith(".py")
            ]
            try:
                files.append(inspect.getfile(type(self.project)))
            except TypeError:
                pass
        # The project's own modules a study may name -- its analyses among
        # them: an edit there is a code change too.
        for name in getattr(self.project, "code_modules", ()) or ():
            try:
                spec = importlib.util.find_spec(str(name))
            except Exception:  # noqa: BLE001
                continue
            if spec is not None and spec.origin and spec.origin.endswith(".py"):
                files.append(spec.origin)
        return sorted({str(Path(p).resolve()) for p in files})

    def reload(self) -> None:
        """Read every template again and call the project's own
        ``reload`` hook, for the GUI's "Reload templates"."""
        self._template_stamp = ()
        hook = getattr(self.project, "reload", None)
        if hook is not None:
            hook()

    def default_settings(self, task: str) -> dict:
        spec = self.catalog().task(task)
        # an unknown task reaches the project's hook as None
        return dict(self.project.default_settings(spec))  # type: ignore[arg-type]

    # -- generating ------------------------------------------------------

    def generate(self, task: str, campaign: str = "") -> tuple[dict[str, str], str]:
        """A study's files from its template; ``=v[...]`` read the
        store of ``campaign`` ("" for the project's)."""
        template = self.templates().get(task)
        if template is None:
            raise KeyError(f"no template {task!r}")
        with self.store_of(campaign):
            return self.files_of(task, template, self.project_targets())

    def files_of(
        self, task: str, template: Template, project_targets: list[dict]
    ) -> tuple[dict[str, str], str]:
        """Fill a ministudy template for one template input and give it the
        project's opt targets that fit; the MiniStudy is rebuilt (and
        written as rebuilt) and every target built, so a template that
        does not make a study is refused when it is queued."""
        from . import qdo_files as qf

        p, v = self.targets(), self.store_values()
        ministudy, candidates = render(
            template,
            project_targets,
            p,
            v,
            self.template_values(),
            keep_expressions=True,
        )
        # Built with the values of now, to refuse a template that does
        # not make a study; written with its "=" expressions, filled in
        # when the study starts (resolve_inputs).
        built = qf.load_object(evaluate(ministudy, p, v, "ministudy"))
        study = put_back(qf.to_file_data(built), ministudy)
        reasons: dict[str, str] = {}
        entries = study_targets(
            built,
            candidates,
            self.targets(),
            self.design_component_names(),
            task=task,
            reasons=reasons,
        )
        values = study_values(template, self.template_values())
        project = filled_names(project_targets, values)
        taken = {e.get("name") for e in entries}
        named = {e.get("name"): e for e in candidates}
        for name in filled_names(local_targets(template), values):
            why = [reasons.get(name, "")]
            if name not in taken:
                why = [f"left out: {why_left_out(named[name], reasons)}"]
            if name in project:
                why.append("the project's: its template has one of its own for it")
            if any(why):
                reasons[name] = "; ".join(filter(None, why))
        # A helper's target written out (its formula as an expression):
        # the queued file is what runs, every field in view and editable,
        # and a later change of the helper never changes a queued study.
        entries = [qf.flatten(e) or e for e in entries]
        by = template.call_text()
        when = st.now()
        return {
            MINISTUDY: dump_yaml(
                study, _MINISTUDY_HEADER.format(task=task, when=when, by=by)
            ),
            TARGETS: dump_yaml(
                {"targets": entries},
                _TARGETS_HEADER.format(task=task, when=when)
                + "".join(
                    f"\n{'off' if name in taken else 'not here'}: {name} -- {why}"
                    for name, why in sorted(reasons.items())
                ),
            ),
        }, by

    def targets_summary(self, folder: Path) -> list[str]:
        """A queued study's opt targets as ``check-templates`` lists
        them: those on, and each one switched off or left out with why."""
        path = Path(folder) / TARGETS
        if not path.is_file():
            return []
        text = path.read_text("utf-8")
        entries = (yaml.safe_load(text) or {}).get("targets") or []
        on = [str(e.get("name")) for e in entries if e.get("active", True)]
        lines = [f"targets on: {', '.join(on) if on else 'none'}"]
        lines += [
            note[1].strip()
            for line in text.splitlines()
            if (note := _TARGET_NOTE.match(line))
        ]
        return lines

    #: The file of a study's own design values (``add --values``).
    values_file = VARIABLES
    #: The file of a study's own parameter targets.
    params_file = PARAMS

    def simulation_only(self, files: dict[str, str]) -> dict[str, str]:
        """A new study's files with every opt target switched off
        (``active: false``), the entries kept: a study that only
        measures (``add --simulation-only``)."""
        text = files.get(TARGETS)
        if text is None:
            return dict(files)
        lines = text.splitlines(keepends=True)
        header = "".join(
            line
            for line in lines[
                : next(
                    (i for i, line in enumerate(lines) if not line.startswith("#")),
                    len(lines),
                )
            ]
        )
        data = yaml.safe_load(text) or {}
        for entry in _targets_of(data) or []:
            if isinstance(entry, dict):
                entry["active"] = False
        return {**files, TARGETS: header + dump_yaml(data)}

    @uses_job_store
    def save_template(self, folder: Path, job, name: str) -> list[Path]:
        """Write a study's MiniStudy as ``ministudies/<name>.yaml`` ("Save
        as template"), with those of its opt targets that are not just the
        project's as the template's own: the project's are shared, so they
        are not touched.

        The file is ``<input>_<name>.yaml`` when the study has a
        template input of the project, so the template stays with it
        (``<input>.<name>``). The template is for one template input, names
        as they are; to make it a family, put ``{placeholders}`` where the
        names differ.
        """
        folder = Path(folder)
        if job.subject and job.subject in self.subjects():
            name = f"{job.subject}_{name}" if name else name
        # A study that started has its "=" values filled in; as it was
        # queued, with them, it is in inputs/.
        queued = folder / INPUTS / MINISTUDY
        source = queued if queued.is_file() else folder / MINISTUDY
        ministudy = yaml.safe_load(source.read_text(encoding="utf-8"))
        entries = (
            yaml.safe_load((folder / TARGETS).read_text(encoding="utf-8")) or {}
        ).get("targets") or []
        own = self._own_targets(entries, name, job)
        if own:
            ministudy = {**ministudy, LOCAL: own}
        return [write_ministudy(self.ministudy_dir, name, ministudy)]

    def rename_template(
        self, key: str, new_name: str, keep: Iterable[str] = ()
    ) -> Path:
        """Rename the ministudy template behind study ``key``: its file,
        so every study it makes is named anew. A template of one
        template input (``Q1_freq.yaml``) keeps its ``Q1_``.

        Args:
            keep: The studies waiting to run: each is looked up by its name
                when it starts.

        Raises:
            TemplateError: For a bad name, one in use, no such study, or
                one in ``keep``.
        """
        from .qdo_templates import check_name

        template = self.templates().get(key)
        if template is None:
            raise TemplateError(f"no study template {key!r}")
        path = template.ministudy_file
        new_name = (new_name or "").strip()
        stem = new_name
        if template.subject and path.stem.startswith(f"{template.subject}_"):
            stem = f"{template.subject}_{new_name}"
        check_name(stem)
        if stem == path.stem:
            raise TemplateError(f"it is called {new_name!r} already")
        target = path.with_name(f"{stem}.yaml")
        if target.exists():
            raise TemplateError(
                f"ministudies/{target.name} already exists; pick another name"
            )
        made = {k for k, t in self.templates().items() if t.ministudy_file == path}
        waiting = sorted(made & set(keep))
        if waiting:
            raise TemplateError(
                f"studies of {', '.join(waiting)} are waiting to run and would no "
                "longer be known: run or remove them first"
            )
        os.rename(path, target)  # refuses one made meanwhile
        self._template_stamp = ()
        return target

    def _new_targets(self, entries: list, name: str) -> list[dict]:
        """A study's opt targets the project does not have yet: by name,
        or, for one without a name, by content. A nameless one is named
        ``<name>`` (``<name>_<n>`` when there are several).

        The project "has" a target as its file holds it and as it is
        filled in for any template input: a study's ``R1_freq`` is the
        project's ``{subject}_freq``, not a new target (saved again it
        would tune the same design variable twice).
        """
        project = self._target_forms()
        taken = {e["name"] for e in project}

        def body(entry):
            return {k: v for k, v in entry.items() if k not in ("name", "active")}

        known = [body(e) for e in project]
        new = [
            dict(e)
            for e in entries
            if isinstance(e, dict)
            and e.get("name") not in taken
            and (e.get("name") or body(e) not in known)
        ]
        several = sum(1 for e in new if not e.get("name")) > 1
        out, n = [], 0
        for entry in new:
            if not entry.get("name"):
                n += 1
                given = f"{name}_{n}" if several else name
                entry = {"name": given, **entry}
            out.append(entry)
        return out

    def _own_targets(self, entries: list, name: str, job) -> list[dict]:
        """A study's opt targets that its template must have itself: those
        the project does not have (``_new_targets``) or has otherwise, and
        those that were its template's own."""
        from . import qdo_files as qf

        def body(entry):
            plain = yaml.safe_load(dump_yaml(qf.flatten(entry) or entry))
            return {k: v for k, v in plain.items() if k != qf.ACTIVE}

        template = self.templates().get(job.task)
        kept: set = set()
        if template is not None:
            values = study_values(template, self.template_values())
            kept = set(filled_names(local_targets(template), values))
        forms = self._target_forms()
        shared = {e["name"] for e in forms}
        out = self._new_targets(entries, name)
        for entry in entries:
            if not isinstance(entry, dict) or entry.get("name") not in shared:
                continue
            same = [e for e in forms if e["name"] == entry["name"]]
            if entry["name"] in kept or body(entry) not in map(body, same):
                out.append(dict(entry))
        return out

    def _target_forms(self) -> list[dict]:
        """Every project opt target as its file holds it, and as filled
        in for each template input that sets its placeholders, by the names its
        templates have for it too (``{branch}``)."""
        from .qdo_templates import fill

        base = self.template_values()
        p, v = self.targets(), self.store_values()
        value_sets = [dict(base)] + [
            {**base, **subject["values"], "subject": key}
            for key, subject in self.subjects().items()
        ]
        for template in self.templates().values():
            values = study_values(template, base)
            if values not in value_sets:
                value_sets.append(values)
        out = []
        for entry in self.project_targets():
            out.append(entry)
            for values in value_sets:
                try:
                    out.append(fill(entry, values, p, v))
                except TemplateError:
                    continue  # not for this template input
        return out

    # -- checking --------------------------------------------------------

    @uses_job_store
    def check_folder(self, folder: Path, job, deep: bool) -> list[str]:
        folder = Path(folder)
        problems: list[str] = []
        texts = {}
        for name in (MINISTUDY, TARGETS):
            try:
                texts[name] = yaml.safe_load(
                    (folder / name).read_text(encoding="utf-8")
                )
            except FileNotFoundError:
                problems.append(f"{name} is missing")
            except (UnicodeDecodeError, yaml.YAMLError) as exc:
                problems.append(f"{name} is not valid YAML: {exc}")
        if TARGETS in texts:
            # Plain YAML, so checked on every pass rather than only in the
            # deep check. No target switched on is a simulation-only
            # study, not a problem; a file with no targets: list is.
            if not isinstance(_targets_of(texts.get(TARGETS)), list):
                problems.append(_NO_TARGETS_LIST)
        store = self.store_values()
        variables = self._partial(folder / VARIABLES, problems, json_file=True)
        unknown = sorted(set(variables) - set(store))
        if unknown:
            problems.append(f"{VARIABLES}: the project has no {unknown}")
        problems.extend(_unit_problems(variables, store))
        params = self._partial(folder / PARAMS, problems, json_file=False)
        known_values: dict = {}
        try:
            known_values = dict(self.targets())
            known_params = set(known_values)
        except Exception as exc:  # noqa: BLE001
            known_params = set(params)
            problems.append(f"cannot read the project's targets: {exc}")
        try:
            problems.extend(spec_problems(self.parameter_specs(), known_params))
        except Exception as exc:  # noqa: BLE001
            problems.append(f"cannot read the project's parameter specs: {exc}")
        unknown = sorted(
            k
            for k in set(params) - known_params
            if not study_local_param(k, texts.get(MINISTUDY))
        )
        if unknown:
            problems.append(
                f"{PARAMS}: the project has no target {unknown} (a study may "
                "add its own capacitances, and the frequency of a mode its "
                "MiniStudy lists)"
            )
        for key, value in params.items():
            if isinstance(value, str) and value.startswith("="):
                try:
                    Expression(value[1:], units=True)
                except Exception as exc:  # noqa: BLE001
                    problems.append(f"{PARAMS}: {key}: {exc}")
                continue
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                problems.append(f"{PARAMS}: {key} is not a number")
        problems.extend(_mode_problems(texts.get(MINISTUDY), params, known_params))
        refuse = getattr(self.project, "resolve", None)
        if refuse is not None:
            spec = self.catalog().task(job.task) or self._custom_spec(
                job, texts.get(MINISTUDY)
            )
            if spec is not None:
                problems.extend(refuse(spec, dict(job.settings)) or [])
        if problems or not deep:
            return problems
        return problems + self._deep_problems(
            texts,
            {**store, **variables},
            {**known_values, **params},
            judged=job.save is True or ON_TARGET in job.checks,
            tunes=self._tunes(job),
        )

    def _tunes(self, job) -> bool:
        """Whether the study takes a step: from its second iteration on
        (a sweep solves each point once)."""
        if job.settings.get("sweep"):
            return False
        if "iterations" not in self.settings_keys():
            return True
        settings = {**self.default_settings(job.task), **job.settings}
        try:
            return int(settings.get("iterations") or 1) > 1
        except (TypeError, ValueError):
            return False  # its own check says so

    def _design_stamp(self) -> tuple:
        """The design files as they are now (path, mtime, size): the
        built design is kept while this stays the same."""
        files: list[Any] = getattr(self.project, "design_files", lambda: [])()
        return tuple(
            (str(p), Path(p).stat().st_mtime_ns, Path(p).stat().st_size)
            for p in files
            if Path(p).exists()
        )

    def design_names(self) -> dict[str, set[str]] | None:
        """``{component: {pin, ...}}`` of the built design, or None when
        the project has no ``design()`` hook.

        Building takes seconds (no Ansys), so the result is kept until a
        file in the project's ``design_files()`` changes.

        Raises:
            Exception: Whatever building the design raised.
        """
        build = getattr(self.project, "design", None)
        if build is None:
            return None
        with self._design_lock:  # one build, whoever asks meanwhile
            stamp = self._design_stamp()
            cached = getattr(self, "_design_cache", None)
            if cached is not None and cached[0] == stamp:
                return cached[2]
            design = build()
            names = {
                str(name): set(getattr(component, "pins", {}) or {})
                for name, component in design.components.items()
            }
            self._design_cache = (stamp, design, names)
            return names

    def design_component_names(self) -> set[str] | None:
        """Every component name of the built design, or None when the
        project has no ``design()`` or it does not build."""
        try:
            names = self.design_names()
        except Exception:  # noqa: BLE001 -- the deep check reports it
            return None
        return set(names) if names is not None else None

    def built_design(self):
        """The built design (kept as ``design_names`` keeps it), or None
        when the project has no ``design()`` hook."""
        if self.design_names() is None:
            return None
        return self._design_cache[1]

    def preview(
        self, folder: Path, campaign: str | None = None, scattering: bool = False
    ) -> list[dict[str, Any]]:
        """The pre-figures: pictures of what a study simulates, one per
        solver run (the HFSS eigenmode model, then each chained
        capacitance study), each of only that run's components with the
        airbridges its solver puts in -- see ``qdo_preview``.

        The chip is built with the design variables the study would
        fetch now: its store's (``campaign``'s, or the project's), with
        what its own ``design_variables.json`` sets on top -- when the
        project's ``design()`` takes them; else as the design stands.

        ``scattering``: also one of each scattering study, for the
        study's record (the GUI shows the solver runs it edits).

        Raises:
            ValueError: If the project cannot build its design, or the
                study's design variables do not read.
        """
        from . import qdo_preview

        design, where = self._design_for(folder, campaign)
        study = self._study_in(Path(folder))
        hook = getattr(self.project, "bridge_settings", None)
        built: dict[str, tuple] = {}
        drawn: dict[str, tuple] = {}

        def design_of(run):
            kwargs = _render_kwargs(study, run)
            if not kwargs:
                drawn[run["folder"]] = (design, where)
            else:
                key = repr(sorted(dict(kwargs).items()))
                if key not in built:
                    built[key] = self._design_for(folder, campaign, dict(kwargs))
                drawn[run["folder"]] = built[key]
            return drawn[run["folder"]][0]

        out = []
        for picture in qdo_preview.pictures(
            design, study, bonds=hook, scattering=scattering, design_of=design_of
        ):
            used, said = drawn.get(picture.get("folder") or "", (design, where))
            note = qdo_preview.unbridged_note(used, picture["components"])
            picture["caption"] = "; ".join(
                n
                for n in (
                    picture["caption"],
                    note,
                    said,
                )
                if n
            )
            out.append(picture)
        return out

    def form_studies(self, name: str, data: Any) -> list[dict[str, Any]]:
        """The studies a study file holds, edited one at a time in the
        GUI: the MiniStudy (its HFSS eigenmode model), then each chained
        capacitance study (``qdo_pins.runs``).

        Each is ``title``, ``path`` (the study's object in the file),
        ``solver``, ``note`` and ``fields``: where its components, open
        pins and ports are in the file (``{"components" | "open" |
        "ports": path}``, only those it has as plain lists), which the
        GUI sets by clicking rather than typing.
        """
        from . import qdo_pins

        if name != MINISTUDY or not isinstance(data, dict):
            return []
        extra = data.get("extra")
        deliberate = sorted(
            qdo_pins.pin_key(*pin)
            for pin in qdo_pins.pairs(
                extra.get(qdo_pins.DELIBERATE) if isinstance(extra, dict) else None
            )
        )
        out = []
        for run in qdo_pins.runs(data):
            args: Any = data
            for step in run["path"]:
                args = args[step]
            fields = {}
            for role, key in (
                ("components", "qiskit_component_names"),
                ("open", "open_pins"),
                ("ports", "port_list"),
            ):
                if key in args and run["editable"]:
                    fields[role] = [*run["path"], key]
            out.append(
                {
                    "title": run["title"],
                    "path": run["path"][:-1],
                    "solver": run["solver"],
                    "note": run["note"],
                    "fields": fields,
                    # the MiniStudy's own open cuts meant open (HFSS only)
                    "deliberate": deliberate if run["solver"] == "hfss" else [],
                }
            )
        return out

    def pin_inventory(self) -> list[dict[str, Any]]:
        """Every component of the design, its class and its pins, each
        with what it is joined to (``qdo_pins.inventory``). The design as
        the project builds it now (kept between calls): what joins what
        does not depend on the design variables.

        Raises:
            ValueError: If the project has no ``design()``.
        """
        from . import qdo_pins

        design = self.built_design()
        if design is None:
            raise ValueError(
                "this project has no design() hook, so there are no "
                "components to pick from"
            )
        return qdo_pins.inventory(design)

    def pin_preview(
        self,
        folder: Path,
        run: int,
        components: list[str],
        states: dict[str, list],
        campaign: str | None = None,
    ) -> list[dict[str, Any]]:
        """Pictures of a choice not saved yet: run ``run`` of the study
        with ``components`` and pin ends ``states`` -- the components
        with the rest of the chip in grey and their pins marked, then
        the whole chip, every component named.

        Raises:
            ValueError: As ``preview``, or for a run not in the study.
        """
        from . import qdo_pins, qdo_preview

        data = yaml.safe_load((Path(folder) / MINISTUDY).read_text("utf-8")) or {}
        runs = qdo_pins.runs(data)
        if not 0 <= run < len(runs):
            raise ValueError("that simulation is no longer in the MiniStudy")
        solver = runs[run]["solver"]
        study = self._study_in(Path(folder))
        # The run as QDO solves it (``qdo_preview.runs``), by its folder: the
        # pin editor lists the MiniStudy's own run even when it solves no
        # eigenmodes, and switched-off studies too.
        simulated = {
            r["folder"]: r
            for r in qdo_preview.runs(study)
            + [{"folder": "eigenmode"}]  # its render arguments, solved or not
        }
        solved = simulated.get(_pin_run_folder(data, runs[run]))
        if solved is None:  # switched off: as its file sets it
            raw = _chained_args(data, runs[run])
            solved = {
                "folder": "capacitance/off",
                "study": SimpleNamespace(**raw) if raw else None,
            }
        design, where = self._design_for(
            folder, campaign, _render_kwargs(study, solved)
        )
        hook = getattr(self.project, "bridge_settings", None)
        pins = qdo_pins.markers(design, components, states)
        common = {
            "names": components,
            "solver": solver,
            "bonds": hook(solver) if hook else None,
            "chained": solved.get("study"),
            "context": True,
            "pins": pins,
        }
        close = qdo_preview.render(
            design, study, title=f"{runs[run]['title']}: as chosen", **common
        )
        whole = qdo_preview.render(
            design,
            study,
            title="the whole chip: included in blue",
            whole=True,
            labels=True,
            **common,
        )
        close["title"], whole["title"] = "Included, pins marked", "Whole chip"
        for picture in (close, whole):
            picture["caption"] = f"{picture['caption']}; {where} (not saved yet)"
        return [close, whole]

    def _design_for(
        self, folder: Path, campaign: str | None = None, render_kwargs=None
    ):
        """The chip a study would build now, and a line saying so.

        ``render_kwargs``: the render arguments of one of its runs
        (``_render_kwargs``), to build it with when the project's
        ``design()`` takes them.

        Raises:
            ValueError: If the project cannot build its design, or the
                study's design variables do not read.
        """
        build = getattr(self.project, "design", None)
        if build is None:
            raise ValueError(
                "this project has no design() hook, so there is no design to draw"
            )
        parameters = inspect.signature(build).parameters
        takes_kwargs = any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()
        )
        if render_kwargs and not takes_kwargs:
            design, where = self._design_for(folder, campaign)
            return design, (
                f"{where}; drawn without its render arguments "
                f"{render_kwargs}: the project's design() does not take them"
            )
        if parameters:
            problems: list[str] = []
            own = self._partial(Path(folder) / VARIABLES, problems, True)
            if problems:
                raise ValueError("; ".join(problems))
            variables = {**self.store_values(campaign or None), **own}
            design = build(variables, **(render_kwargs or {}))
            where = (
                "geometry with the design variables it would fetch now ("
                + (f"campaign {campaign}'s" if campaign else "the project's")
                + (f", and its own {sorted(own)}" if own else "")
                + ")"
                + (f", rendered with {render_kwargs}" if render_kwargs else "")
            )
        else:
            design = self.built_design()
            where = (
                "geometry as the project's design stands now (its design() "
                "takes no values, so this study's are not applied)"
            )
        if design is None:
            raise ValueError("the project's design() built nothing")
        return design, where

    def _name_problems(self, study) -> list[str]:
        """Components and pins a study names that the design lacks.

        Without this a misspelt component reaches Ansys, which fails on
        it -- or, for a pin, silently renders a different circuit.
        """
        from . import qdo_pins

        try:
            names = self.design_names()
        except Exception as exc:  # noqa: BLE001 -- reported, not raised
            return [
                f"cannot build the design to check names: {type(exc).__name__}: {exc}"
            ]
        if names is None:
            return []
        problems: list[str] = []

        def component(name, where):
            if name not in names:
                near = difflib.get_close_matches(str(name), names, n=2)
                hint = f" (did you mean {', '.join(near)}?)" if near else ""
                problems.append(
                    f"{MINISTUDY}: {where}: no component {name!r} in the "
                    f"design{hint}"
                )
                return False
            return True

        def pins(entries, where):
            for entry in entries or []:
                if not isinstance(entry, (list, tuple)) or len(entry) < 2:
                    continue
                comp, pin = entry[0], entry[1]
                if component(comp, where) and pin not in names[comp]:
                    near = difflib.get_close_matches(str(pin), names[comp], n=2)
                    hint = f" (did you mean {', '.join(near)}?)" if near else ""
                    problems.append(
                        f"{MINISTUDY}: {where}: {comp} has no pin " f"{pin!r}{hint}"
                    )

        for name in getattr(study, "qiskit_component_names", []) or []:
            component(name, "qiskit_component_names")
        pins(getattr(study, "port_list", None), "port_list")
        pins(getattr(study, "open_pins", None), "open_pins")
        pins(getattr(study, "grounded_pins", None), "grounded_pins")
        pins(getattr(study, qdo_pins.DELIBERATE, None), f"extra: {qdo_pins.DELIBERATE}")
        for n, cap in enumerate(
            getattr(study, "capacitance_matrix_studies", None) or [], 1
        ):
            where = f"capacitance study {n}"
            for name in getattr(cap, "qiskit_component_names", []) or []:
                component(name, where)
            pins(getattr(cap, "open_pins", None), where)
        for n, sweep in enumerate(
            getattr(study, "scattering_parameters_studies", None) or [], 1
        ):
            where = f"scattering study {n}"
            for name in getattr(sweep, "qiskit_component_names", []) or []:
                component(name, where)
            pins(getattr(sweep, "open_pins", None), f"{where}: open_pins")
            pins(getattr(sweep, "port_list", None), f"{where}: port_list")
        return problems

    def _scattering_problems(self, study) -> list[str]:
        """Scattering studies whose model differs from the eigenmode
        model: the sweep starts from the eigenmode's mesh, which HFSS
        accepts only for the same geometry -- the same components, open
        pins, ports, buffer widths and wire bonds."""
        return _scattering_mismatches(study)

    def _surface_bridge_problems(self, study, variables: dict) -> list[str]:
        """Components a surface-participation study renders with wire
        bonds: QDO's eigenmode solve refuses them (``hfss_wire_bonds``
        must be False for ``surface_properties``). Read off the design as
        the eigenmode solve renders it (its
        ``render_qiskit_metal_eigenmode_kw_args``)."""
        if not getattr(study, "surface_properties", None):
            return []
        if not getattr(study, "modes", None) or getattr(
            study, "run_capacitance_studies_only", False
        ):
            return []
        kwargs = dict(
            getattr(study, "render_qiskit_metal_eigenmode_kw_args", None) or {}
        )
        build = getattr(self.project, "design", None)
        try:
            if kwargs:
                if build is None or not any(
                    p.kind is inspect.Parameter.VAR_KEYWORD
                    for p in inspect.signature(build).parameters.values()
                ):
                    # Not known: the render arguments may turn them off.
                    return []
                design = build({**self.store_values(), **variables}, **kwargs)
            else:
                design = self.built_design()
        except Exception:  # noqa: BLE001 -- the name check reports it
            return []
        if design is None:
            return []
        bridged = [
            name
            for name in getattr(study, "qiskit_component_names", None) or []
            if name in design.components
            and _truthy(design.components[name].options.get("hfss_wire_bonds"))
        ]
        if not bridged:
            return []
        return [
            f"{MINISTUDY}: surface_properties: {', '.join(bridged)} "
            f"render{'s' if len(bridged) == 1 else ''} wire bonds "
            "(hfss_wire_bonds), which QDO refuses for a surface participation "
            "study: turn them off in the design, or through "
            "render_qiskit_metal_eigenmode_kw_args"
        ]

    def conductors(self, components) -> list[list[str]] | None:
        """The conductors of a capacitance model of these components, read
        off the built design (``qdo_conductors``); None when not known."""
        return qdo_conductors.conductors(self._design_cache[1], components)

    @staticmethod
    def _no_such_conductors(study, target, conductors) -> list[str]:
        """The conductors of a capacitance target that no capacitance study
        has; none said when the design is not known (QDO warns at solve)."""
        chained = getattr(study, "capacitance_matrix_studies", None) or []
        every: list = []
        for one in chained:
            nets = conductors(one.qiskit_component_names) if conductors else None
            if nets is None:
                return []
            every += nets
        if not chained:
            return []
        return [
            why
            for name in getattr(target, "involved_modes", None) or []
            if (why := qdo_conductors.unknown(str(name), every))
        ]

    def _design_built(self) -> bool:
        """Whether the design is built and kept (``design_names``): a
        design that failed is not cached, so this is not asked of it
        twice in one check -- the caller asks after the name check."""
        cached = getattr(self, "_design_cache", None)
        return cached is not None and self._design_stamp() == cached[0]

    def _cut_problems(self, study) -> list[str]:
        """Cuts the HFSS model leaves open (``qdo_pins.open_cuts``): a
        line the chip continues into a component the study leaves out
        must end grounded or in a port, not open, or the modes move.
        Ends the chip has are as the study sets them.

        HFSS only: a capacitance (Q3D) study opens a cut on purpose --
        grounded, the conductor would join ground and have no
        capacitance of its own. A pin the study lists under ``extra:
        deliberate_open_cuts`` is open on purpose too.
        """
        from . import qdo_pins

        if not getattr(study, "modes", None) or getattr(
            study, "run_capacitance_studies_only", False
        ):
            return []  # no HFSS model is solved
        try:
            design = self.built_design()
        except Exception:  # noqa: BLE001 -- the name check reports it
            return []
        if design is None:
            return []
        return [
            f"{MINISTUDY}: open_pins: {comp}/{pin} is a cut left open -- "
            f"the chip joins it to {', '.join(missing)}, which this study "
            f"leaves out. Ground it (take it out of open_pins) or make it "
            f"a 50 Ohm port; only ends the chip has may be open in HFSS. "
            f"If it is meant, list it under extra: "
            f"{qdo_pins.DELIBERATE}: [[{comp}, {pin}]]"
            for comp, pin, missing in qdo_pins.open_cuts(
                design,
                getattr(study, "qiskit_component_names", None) or [],
                getattr(study, "open_pins", None),
                getattr(study, "port_list", None),
                getattr(study, qdo_pins.DELIBERATE, None),
            )
        ]

    def _shorted_problems(self, study) -> list[str]:
        """Conductors a capacitance study names that its model grounds
        (``qdo_conductors.shorted``): a pin on one that is not in the
        study's ``open_pins`` runs the trace into the ground plane, and
        the conductor is then not in the capacitance matrix -- the study
        solves and reads the wrong entry, or none."""
        try:
            design = self.built_design()
        except Exception:  # noqa: BLE001 -- the name check reports it
            return []
        if design is None:
            return []
        out = []
        for n, cap in enumerate(
            getattr(study, "capacitance_matrix_studies", None) or [], 1
        ):
            for name, comp, pin in qdo_conductors.shorted(
                design,
                getattr(cap, "qiskit_component_names", None) or [],
                getattr(cap, "open_pins", None),
                [name for _, name in qdo_conductors.named(cap)],
            ):
                out.append(
                    f"{MINISTUDY}: capacitance study {n}: conductor {name!r} "
                    f"is grounded -- {comp}/{pin} sits on it and is not in "
                    f"this study's open_pins, so its trace runs into the "
                    f"ground plane and the conductor is not in the "
                    f"capacitance matrix. Add [{comp}, {pin}] to its open_pins"
                )
        return out

    def deep_problems(self, folder: Path) -> list[str]:
        """What ``check_folder`` adds with ``deep``, for a study without
        values of its own."""
        texts = {
            name: yaml.safe_load((Path(folder) / name).read_text("utf-8"))
            for name in (MINISTUDY, TARGETS)
        }
        return self._deep_problems(texts, self.store_values(), dict(self.targets()))

    def _deep_problems(
        self,
        texts: dict,
        variables: dict,
        params: dict,
        judged: bool = False,
        tunes: bool = False,
    ) -> list[str]:
        """What building the study shows; ``judged``: whether its targets
        must be on target, so need a tolerance; ``tunes``: whether it
        takes a step, so needs what QDO works the step out from."""
        from . import qdo_files as qf

        problems = []
        study = conductors = None
        try:
            study = self._load_study(
                texts[MINISTUDY],
                {**self.targets(), **_plain(params)},
                {**self.store_values(), **variables},
            )
            if not hasattr(study, "qiskit_component_names"):
                problems.append(f"{MINISTUDY} does not build a MiniStudy")
                study = None
            else:
                problems.extend(self._name_problems(study))
                problems.extend(self._scattering_problems(study))
                if self._design_built():
                    problems.extend(self._cut_problems(study))
                    problems.extend(self._shorted_problems(study))
                    problems.extend(self._surface_bridge_problems(study, variables))
                    conductors = self.conductors
                problems.extend(
                    f"{MINISTUDY}: {x}" for x in value_problems(study, conductors)
                )
        except Exception as exc:  # noqa: BLE001
            problems.append(f"{MINISTUDY}: {type(exc).__name__}: {exc}")
        produced = study_parameters(study) if study is not None else None
        switched_on: list = []
        entries = _targets_of(texts.get(TARGETS))
        if not isinstance(entries, list):
            return problems + [_NO_TARGETS_LIST]
        if not qf.active_targets(entries):
            return problems  # simulation only: nothing to tune or judge
        for n, entry in enumerate(entries, 1):
            if not qf.is_active(entry):
                continue  # kept in the file, not used
            try:
                built = qf.entry_targets(entry)
            except Exception as exc:  # noqa: BLE001
                problems.append(f"{TARGETS} target {n}: {exc}")
                continue
            switched_on.extend((n, t) for t in built)
            if judged and not self._judge():
                problems.extend(
                    f"{TARGETS} target {n}: {par!r} has no tolerance, so the "
                    "study cannot be on target: give it one, or write back "
                    "always"
                    for par in self._no_tolerance(entry, built)
                )
            for target in built:
                par = _target_parameter(target)
                if par and par not in params:
                    problems.append(
                        f"{TARGETS} target {n}: {par!r} has no target value "
                        f"(parameter_targets.py or {PARAMS})"
                    )
            if produced is not None:
                for target in built:
                    par = _target_parameter(target)
                    if _is_capacitance_target(target):
                        problems.extend(
                            f"{TARGETS} target {n}: {x}"
                            for x in self._no_such_conductors(study, target, conductors)
                        )
                    elif par not in produced:
                        problems.append(
                            f"{TARGETS} target {n}: this study does not "
                            f"measure {par!r}; switch the target off or "
                            f"change the MiniStudy"
                        )
            for target in built:
                var = getattr(target, "design_var", None)
                if var and var not in variables:
                    problems.append(
                        f"{TARGETS} target {n}: no design variable " f"{var!r}"
                    )
                prop = getattr(target, "prop_to", None)
                for key in getattr(getattr(prop, "expression", None), "keys", {}).get(
                    "v", ()
                ):
                    if key not in variables:
                        problems.append(
                            f"{TARGETS} target {n}: prop_to reads "
                            f"v[{key!r}], which does not exist"
                        )
        if tunes:
            problems.extend(
                f"{TARGETS} target {n}: {x}"
                for n, target in switched_on
                for x in _bound_problems(target, variables)
            )
            known = {_target_parameter(t) for _, t in switched_on} | set(produced or ())
            problems.extend(
                f"{TARGETS} target {n}: {x}"
                for n, target in switched_on
                for x in _step_problems(target, known if produced is not None else None)
            )
        problems.extend(f"{TARGETS}: {p}" for p in active_target_clashes(switched_on))
        return problems

    def _judge(self):
        """The project's hook that judges the targets without a tolerance;
        None without one."""
        return getattr(self.project, "on_target", None)

    def _no_tolerance(self, entry: dict, built: list) -> list[str]:
        """The parameters of an opt target that nothing says how close to
        come to."""
        from . import qdo_files as qf

        if qf.tolerance_of(entry) is not None:
            return []
        specs = self.parameter_specs()
        chased = {p for t in built if (p := _target_parameter(t)) is not None}
        return sorted(p for p in chased if spec_tolerance(specs, p) is None)

    @staticmethod
    def _partial(path: Path, problems: list, json_file: bool) -> dict:
        if not path.exists():
            return {}
        try:
            text = path.read_text(encoding="utf-8")
            data = json.loads(text) if json_file else yaml.safe_load(text)
        except (UnicodeDecodeError, json.JSONDecodeError, yaml.YAMLError) as exc:
            problems.append(f"{path.name} cannot be read: {exc}")
            return {}
        if data is None:
            return {}
        if not isinstance(data, dict):
            problems.append(f"{path.name} must hold a mapping")
            return {}
        if not json_file:
            # PyYAML follows YAML 1.1, where 4.9e9 (no sign after the e)
            # is a string; a target typed that way must still be 4.9 GHz.
            data = numbers(data)
        return data

    # -- store -----------------------------------------------------------

    @property
    def default_store(self) -> Path:
        """The project's ``design_variables.json``."""
        return Path(self.project.design_variables_file)

    @property
    def project_root(self) -> Path:
        return Path(self.project.root)

    def store_values(self, campaign: str | None = None) -> dict[str, Any]:
        with self.store_of(campaign):
            return read_json(self.store_file)

    def commit(
        self, updates: dict[str, Any], campaign: str | None = None
    ) -> dict[str, Any]:
        """Write the values; return those that changed."""
        with self.store_of(campaign):
            return update_json(self.store_file, updates)

    def note_commit(self, updates, previous, source) -> None:
        """Record which study wrote each design variable, next to the
        file: ``design_variables.meta.json``, with the simulation that
        produced it and the target it chased (``write_details``)."""
        try:
            folder = Path(source.get("folder", ""))
            if not folder.is_absolute():
                folder = Path(self.project.root) / folder
            details = self.write_details(folder, list(updates))
        except Exception:  # noqa: BLE001 -- the study and its writer
            details = {}  # are recorded regardless
        with self.store_of(source.get("campaign") or ""):
            record_writes(
                self.store_file,
                updates,
                previous,
                source,
                details,
            )

    def write_details(self, folder: Path, names: list[str]) -> dict:
        """What to keep with each written design variable, read from the
        study's folder as it ran.

        Per variable: ``simulation`` -- ``kind`` (eigenmode when an HFSS
        eigenmode solve ran, else capacitance), the solver ``runs`` in
        order, and the adaptive ``passes`` (``MiniStudy.nbr_passes``)
        -- and ``target``: the
        parameter it chased (``parameter``, ``type``, ``modes``), the
        ``target`` value, the ``achieved`` value of the last iteration and
        whether that is ``within_tolerance``.
        """
        from . import qdo_files as qf
        from . import qdo_preview

        folder = Path(folder)
        study = self._study_in(folder)
        runs = qdo_preview.runs(study)
        simulation = {
            "kind": (
                "eigenmode"
                if any(r["solver"] == "hfss" for r in runs)
                else "capacitance"
            ),
            "runs": [r["title"] for r in runs],
            "passes": _passes(study),
        }
        entries = qf.active_targets(
            (yaml.safe_load((folder / TARGETS).read_text("utf-8")) or {}).get("targets")
            or []
        )
        params_path = folder / PARAMS
        params = (
            yaml.safe_load(params_path.read_text("utf-8")) or {}
            if params_path.exists()
            else {}
        )
        result_path = folder / "result.json"
        outputs = (
            (json.loads(result_path.read_text("utf-8")).get("outputs") or {})
            if result_path.exists()
            else {}
        )
        off = set(outputs.get("off_target") or [])
        unjudged = set(outputs.get("unjudged") or [])
        try:
            specs = self.parameter_specs()
        except Exception:  # noqa: BLE001 -- a detail, not the write
            specs = {}
        entry_of: dict[str, dict] = {}  # a parameter's entry, for its tolerance
        for entry in entries:
            try:
                for target in qf.entry_targets(entry):
                    entry_of.setdefault(str(_target_parameter(target)), entry)
            except Exception:  # noqa: BLE001
                continue
        out = {}
        for name in names:
            item: dict[str, Any] = {"simulation": simulation}
            for target in _targets_by_variable(qf, entries).get(name, []):
                parameter = _target_parameter(target)
                item.setdefault("target", []).append(
                    {
                        "parameter": parameter,
                        "type": getattr(target, "target_param_type", None),
                        "modes": [
                            str(m) for m in getattr(target, "involved_modes", [])
                        ],
                        "target": params.get(parameter),
                        "achieved": outputs.get(parameter),
                        "tolerance": _shown_tolerance(
                            entry_of.get(str(parameter)), specs, parameter
                        ),
                        "within_tolerance": (
                            None
                            if "off_target" not in outputs or parameter in unjudged
                            else parameter not in off
                        ),
                    }
                )
            out[name] = item
        return out

    def value_sources(self, name: str, campaign: str | None = None) -> dict:
        """Which study last wrote each design variable; which campaign
        sets each parameter target that is not the project's."""
        if name == PARAMS:
            return {
                k: f"set by campaign {key}"
                for k, key in self.campaign_target_sources(campaign or "").items()
            }
        if name != VARIABLES:
            return {}
        with self.store_of(campaign):
            return sources_text(self.store_file)

    # -- studies made from scratch, and what can be added to a file ------

    #: What a blank study is.
    STUDY_CLASS = "qdesignoptimizer.design_analysis_types:MiniStudy"
    #: The base class of the studies a MiniStudy chains.
    CAPACITANCE_MODULE = "qdesignoptimizer.sim_capacitance_matrix"
    #: Where QDO's opt-target helpers live.
    HELPER_MODULE = "qdesignoptimizer.utils.optimization_targets"

    def _custom_spec(self, job, ministudy) -> TaskSpec | None:
        """A made-from-scratch study's family, read off its MiniStudy
        (capacitance only, or an eigenmode solve), so the project's own
        rules (``resolve``) still apply to it."""
        if not is_custom(job.task):
            return None
        args = (ministudy or {}).get("args") or {}
        family = (
            "capacitance" if args.get("run_capacitance_studies_only") else "eigenmode"
        )
        return TaskSpec(job.task, job.subject, job.task, family=family)

    def template_values(self) -> dict:
        """Named values the project supplies to every template (its
        optional ``template_values()`` hook), {} when it has none."""
        hook = getattr(self.project, "template_values", None)
        return dict(hook() or {}) if hook is not None else {}

    def blank_files(self) -> dict[str, str]:
        """A study from scratch: a MiniStudy with every argument present
        (the required ones blank) and no opt targets yet."""
        from . import qdo_files as qf

        return {
            MINISTUDY: dump_yaml(
                qf.blank_object(self.STUDY_CLASS),
                "MiniStudy made from scratch: fill in the components, "
                "ports, pins and modes,\nthen add capacitance studies "
                "if it chains any.",
            ),
            TARGETS: dump_yaml(
                {"targets": []},
                "Opt targets: add them from QDO's helpers, as explicit "
                "targets, or from the\nproject's own (opt_targets/).",
            ),
        }

    def item_choices(self, name: str) -> dict[tuple, list[dict]]:
        """What can be added where in a study file:
        ``{list path: [{"value", "label"}]}``."""
        if name == MINISTUDY:
            module = importlib.import_module(self.CAPACITANCE_MODULE)
            base = getattr(module, "CapacitanceMatrixStudy", None)
            classes = [
                c
                for _, c in inspect.getmembers(module, inspect.isclass)
                if c.__module__ == module.__name__
                and (base is None or issubclass(c, base))
                and not inspect.isabstract(c)  # cannot be built
            ]
            return {
                ("args", "capacitance_matrix_studies"): [
                    {
                        "value": f"class:{c.__module__}:{c.__qualname__}",
                        "label": c.__name__,
                    }
                    for c in classes
                ]
            }
        if name == TARGETS:
            module = importlib.import_module(self.HELPER_MODULE)
            helpers = [
                {
                    "value": f"helper:{module.__name__}:{n}",
                    "label": n,
                }
                for n, f in inspect.getmembers(module, inspect.isfunction)
                if n.startswith("get_opt_target")
                and f.__module__ == module.__name__
                and _returns_one_target(f)
            ]
            return {
                ("targets",): helpers
                + [
                    {
                        "value": "explicit",
                        "label": "explicit OptTarget (prop_to as an " "expression)",
                    }
                ]
            }
        return {}

    def field_choices(self, name: str, data: Any) -> dict[tuple, dict]:
        """What a study file's fields can be picked from:
        ``{field path: {"options": [{"value", "label"}], "multi": bool}}``.
        The MiniStudy's ``modes`` and each chained study's ``mode``: the
        project's modes, read off its parameter targets as the mode check
        reads them (``_param_modes``), lowest target frequency first. And
        the conductors a chained study names, once the design is built."""
        if name != MINISTUDY or not isinstance(data, dict):
            return {}
        out = self.conductor_choices(data, [lambda x: x])
        try:
            targets = dict(self.targets())
        except Exception:  # noqa: BLE001 -- nothing to pick from then
            return out
        options = mode_options(targets)
        if not options:
            return out
        args = data.get("args") or {}
        if "modes" in args:
            out[("args", "modes")] = {"options": options, "multi": True}
        for n, chained in enumerate(args.get("capacitance_matrix_studies") or []):
            if isinstance(chained, dict) and "mode" in (chained.get("args") or {}):
                out[("args", "capacitance_matrix_studies", n, "args", "mode")] = {
                    "options": options,
                    "multi": False,
                }
        return out

    def conductor_choices(self, data: dict, fills: list) -> dict[tuple, dict]:
        """``field_choices`` of the conductors that the chained studies of a
        MiniStudy's data name; {} while the design is not built.

        Args:
            fills: Functions that fill in a component's name: one for each
                study made of the data.
        """
        if not self._design_built():
            return {}
        out: dict[tuple, dict] = {}
        chained = (data.get("args") or {}).get("capacitance_matrix_studies")
        for n, one in enumerate(chained or []):
            args = (one.get("args") if isinstance(one, dict) else None) or {}
            names = args.get("qiskit_component_names") or []
            options: dict[str, dict] = {}
            for fill_in in fills if isinstance(names, list) else []:
                filled = [fill_in(str(x)) for x in names]
                if any("{" in x for x in filled):
                    continue  # a key with no value: no component to look up
                for net in self.conductors(filled) or []:
                    options.update(
                        {o["value"]: o for o in qdo_conductors.choices([net])}
                    )
            for argument in qdo_conductors.ARGUMENTS if options else ():
                if argument in args:
                    ground = {
                        "value": qdo_conductors.GROUND,
                        "label": qdo_conductors.GROUND,
                    }
                    out[("args", "capacitance_matrix_studies", n, "args", argument)] = {
                        "options": (
                            [ground]
                            if argument == "ground_plane_capacitance_name"
                            else list(options.values())
                        ),
                        "multi": isinstance(args[argument], list),
                        "what": "conductor",
                    }
        return out

    def make_item(self, name: str, choice: str) -> dict:
        """A new, blank list item for ``item_choices``' ``choice``."""
        from . import qdo_files as qf

        if choice == "explicit":
            return qf.blank_target()
        kind, _, ref = choice.partition(":")
        if kind == "class":
            return qf.blank_object(ref)
        if kind == "helper":
            return qf.blank_helper(ref)
        raise ValueError(f"cannot add {choice!r}")

    def target_templates(self) -> list[str]:
        """The names of the project's opt targets (for "Add targets")."""
        return [e["name"] for e in self.project_targets()]

    def template_targets(self, name: str) -> list[dict]:
        """One of the project's opt targets, by name, ``=`` expressions
        filled from the project. One written for a family of template inputs
        (``{n}`` placeholders) is refused here: it needs the values a
        template input gives it.

        Raises:
            TemplateError: For an unknown name or a placeholder.
        """
        from .qdo_templates import fill

        entry = next((e for e in self.project_targets() if e["name"] == name), None)
        if entry is None:
            raise TemplateError(f"the project has no opt target {name!r}")
        return [
            fill(
                entry,
                self.template_values(),
                self.targets(),
                self.store_values(),
                name,
            )
        ]

    def save_targets_template(self, folder: Path, name: str) -> Path:
        """Add a study's opt targets to the project, as
        ``opt_targets/<name>.yaml``: those it does not have by name yet
        (switched-off ones included, as they are; one without a name
        gets ``<name>_<n>``).

        Raises:
            TemplateError: For a bad name, a file that exists, or when
                the project already has every one of them.
        """
        entries = (
            yaml.safe_load((Path(folder) / TARGETS).read_text("utf-8")) or {}
        ).get("targets") or []
        new = self._new_targets(entries, name)
        if not new:
            raise TemplateError(
                "the project already has every opt target of this study " "(by name)"
            )
        return write_targets(self.opt_targets_dir, name, new)

    def project_values(self, name: str, campaign: str | None = None):
        """The project's values a study's optional file overrides: the
        design variables (a campaign study's: its campaign's) or the
        parameter targets (a campaign study's: with its campaign's on
        top), as they stand."""
        if name == VARIABLES:
            return self.store_values(campaign)
        if name == PARAMS:
            return dict(self.targets(campaign))
        return None

    def declared_outputs(
        self, task: str, entry: dict, campaign: str = "", files=None
    ) -> dict[str, dict]:
        """The outputs a study gives, with units, known before it runs:
        the parameters its target entries name (on or off), in the units
        their kinds or specs give, the capacitances its capacitance
        entries name (mutual and each net's own, fF), and its analysis'
        declared outputs (``engine/analysis.py``)."""
        from ..engine import analysis as an

        del task
        specs = self.parameter_specs()
        out: dict[str, dict] = {}
        text = (files or {}).get(TARGETS)
        # A sweep gives its analysis' outputs only: its targets' parameters
        # have a value per point (points.json), none for the study.
        if text and not (entry.get("settings") or {}).get("sweep"):
            names = _entry_parameters(_targets_of(yaml.safe_load(text)) or [])
            for name in names:
                out[name] = {"unit": parameter_unit(name, specs), "error": False}
            if any(n.endswith("_kappa") for n in names) and files.get(MINISTUDY):
                try:
                    study = self._load_study(
                        yaml.safe_load(files[MINISTUDY]),
                        _plain(self.targets(campaign or None)),
                        self.store_values(campaign or None),
                    )
                    for name in _unmeasured_kappas(study, names):
                        del out[name]
                except Exception:  # noqa: BLE001 -- the study's own check says why
                    pass
        if entry.get("analysis"):
            units = an.store_units(self.store_values(campaign or None))
            out.update(an.declare(entry["analysis"], units))
        return out

    def analyses(self) -> list[dict]:
        """The analyses a study can be given, for a form
        (``engine/analysis.py``'s ``available``): those that ship with
        QDesignOptimizer and those in the project's ``code_modules``."""
        from ..engine.analysis import available

        return available(
            [SHIPPED_ANALYSES, *(getattr(self.project, "code_modules", ()) or ())]
        )

    def output_tolerances(self, task: str, campaign: str = "") -> dict[str, tuple]:
        """``{parameter: (kind, value)}`` a study of ``task`` would be judged
        with: its opt targets' own tolerances, else the project's specs."""
        files, _ = self.generate(task, campaign)
        specs = self.parameter_specs()
        out = {
            name: found
            for name in specs
            if (found := spec_tolerance(specs, name)) is not None
        }
        return {**out, **_own_tolerances(files.get(TARGETS) or "")}

    @uses_job_store
    def analyse(self, folder: Path, job) -> dict[str, Any]:
        """Run the study's analysis on its records (``iterations.json``),
        and judge its outputs against the parameter targets the study ran
        with, by their specs' tolerances."""
        from ..engine import analysis as an

        folder = Path(folder)
        records = an.read_records(folder)
        params = yaml.safe_load((folder / PARAMS).read_text("utf-8")) or {}
        specs = self.parameter_specs()
        tolerances = {
            name: found
            for name in params
            if (found := spec_tolerance(specs, name)) is not None
        }
        # A target entry's own tolerance wins, as when a study is judged.
        tolerances.update(_own_tolerances((folder / TARGETS).read_text("utf-8")))
        return an.analyse_folder(
            folder,
            job.analysis,
            job.declared_outputs,
            records,
            params,
            tolerances,
            {name: parameter_unit(name, specs) for name in params},
        )

    @uses_job_store
    def unit_expressions(self, folder: Path, job) -> dict[str, Any]:
        """The study's expressions with units, for the engine to check
        before it runs: its parameter targets' ``=`` values, each with the
        unit of the parameter it sets, and the units of what they read."""
        from ..engine.analysis import store_units

        folder = Path(folder)
        path = folder / PARAMS
        params = (
            (yaml.safe_load(path.read_text("utf-8")) or {}) if path.exists() else {}
        )
        found = [
            (f"{PARAMS}: {k}", x[1:])
            for k, x in params.items()
            if isinstance(x, str) and x.startswith("=")
        ]
        if not found and not job.settings.get("sweep"):
            return {}  # nothing to check: the store is not read
        specs = self.parameter_specs()
        base = {**self.targets(), **params}
        variables = {
            **self.store_values(job.campaign or None),
            **self._partial(folder / VARIABLES, [], True),
        }
        return {
            "expressions": [
                (where, text, parameter_unit(where.split(": ", 1)[1], specs))
                for where, text in found
            ],
            "p_units": {k: parameter_unit(k, specs) for k in base},
            "v_units": store_units(variables),
        }

    def sweep_points(self, folder: Path, job) -> list[dict[str, str]]:
        """A started sweep study's points, from its resolved files: each
        value in its variable's unit in the store (``engine/sweep.py``)."""
        from ..engine import sweep as sw

        folder = Path(folder)
        specs = self.parameter_specs()
        params = yaml.safe_load((folder / PARAMS).read_text("utf-8")) or {}
        variables = json.loads((folder / VARIABLES).read_text("utf-8"))
        return sw.points(
            job.settings[sw.SETTING],
            params,
            variables,
            getattr(job, "results", {}) or {},
            {k: parameter_unit(k, specs) for k in params},
            getattr(job, "result_sources", {}) or {},
        )

    def targets(self, campaign: str | None = None) -> dict[str, Any]:
        """The parameter targets a study runs against before its own: the
        project's, with those of ``campaign`` on top (None: the campaign
        of the call under way; "": the project's alone)."""
        return self.with_campaign_targets(self.project.parameter_targets(), campaign)

    def parameter_targets(self, campaign: str | None = None) -> dict[str, Any]:
        """The parameter targets (``p`` in a loop's ``set:``): the
        project's, with those of ``campaign`` on top."""
        return dict(self.targets(campaign))

    def parameter_units(self, names=()) -> dict[str, str | None]:
        """The unit (its spec's, else its kind's) of each parameter target,
        and of ``names``."""
        specs = self.parameter_specs()
        wanted = {**self.targets(), **dict.fromkeys(names)}
        return {k: parameter_unit(k, specs) for k in wanted}

    def parameter_specs(self) -> dict[str, dict]:
        """The project's parameter specs (its optional
        ``parameter_specs`` hook): ``{param: {"tolerance": ..., "unit":
        ...}}``; {} without the hook."""
        hook = getattr(self.project, "parameter_specs", None)
        if hook is None:
            return {}
        return {str(k): dict(v or {}) for k, v in dict(hook() or {}).items()}

    @uses_job_store
    def resolve_inputs(self, folder: Path, job) -> None:
        folder = Path(folder)
        problems: list[str] = []
        variables = self._partial(folder / VARIABLES, problems, True)
        params = self._partial(folder / PARAMS, problems, False)
        if problems:
            raise ValueError("; ".join(problems))
        full_vars = {**self.store_values(), **variables}
        (folder / VARIABLES).write_text(
            json.dumps(full_vars, indent=4) + "\n", encoding="utf-8"
        )
        project_params = self.targets()
        plain = {
            k: x
            for k, x in params.items()
            if not (isinstance(x, str) and x.startswith("="))
        }
        if len(plain) < len(params):
            # "=" values, with units and the results of the studies it
            # needs (r): a goal set relative to the state.
            from ..engine.resolve import fill

            specs = self.parameter_specs()
            base = {**project_params, **plain}
            params = fill(
                params,
                base,
                full_vars,
                getattr(job, "results", {}) or {},
                getattr(job, "result_sources", {}) or {},
                {k: parameter_unit(k, specs) for k in base},
                lambda name: parameter_unit(name, specs),
                PARAMS,
            )
        full_params = {**project_params, **params}
        (folder / PARAMS).write_text(
            dump_yaml(
                full_params,
                "Parameter targets this study ran "
                "against (the project's"
                + _campaign_note(self.campaign_target_sources())
                + ", plus what the queued "
                f"folder set: {sorted(params) or 'nothing'}; its \"=\" values "
                "filled in).",
            ),
            encoding="utf-8",
        )
        # The MiniStudy's "=" values, from what it runs with: a target
        # changed while it waited is the one used (inputs/ keeps them).
        study = yaml.safe_load((folder / MINISTUDY).read_text("utf-8"))
        if has_expressions(study):
            (folder / MINISTUDY).write_text(
                dump_yaml(
                    evaluate(study, full_params, full_vars, "ministudy"),
                    'MiniStudy as it ran: its "=" values filled in at start '
                    "(inputs/ has them as queued).",
                ),
                encoding="utf-8",
            )

    def before_step(self, job) -> None:
        self.project.before_step()

    @staticmethod
    def _load_study(data: dict, p: dict, v: dict):
        """A MiniStudy from its file data, ``=`` values filled in from
        ``p`` (parameter targets) and ``v`` (design variables)."""
        from . import qdo_files as qf

        if has_expressions(data):
            data = evaluate(data, p, v, "ministudy")
        return qf.load_object(data)

    def _study_in(self, folder: Path):
        """The MiniStudy of a study folder, ``=`` values filled in as it
        would run now: with its own overrides of the targets and design
        variables (in a completed folder, the values it ran with), on
        top of its campaign's targets and store."""
        campaign = self.campaign_now or _campaign_in(folder)
        with self.store_of(campaign or None):
            try:
                return self._study_in_now(folder)
            except cp_errors():
                # A campaign's targets file broken since: a study that
                # has run holds every value of its own, and is still
                # shown. One that waits is refused, as it will be.
                if not campaign or not (Path(folder) / "result.json").exists():
                    raise
        with self.store_of(""):
            return self._study_in_now(folder)

    def _study_in_now(self, folder: Path):
        ignored: list[str] = []
        return self._load_study(
            yaml.safe_load((folder / MINISTUDY).read_text("utf-8")),
            {
                **self.targets(),
                # A "=" target not yet filled in (a queued study's) stands
                # at the project's value until the study starts.
                **_plain(self._partial(folder / PARAMS, ignored, json_file=False)),
            },
            {
                **self.store_values(),
                **self._partial(folder / VARIABLES, ignored, json_file=True),
            },
        )

    @uses_job_store
    def run(self, folder: Path, job) -> StepResult:
        from . import qdo_files as qf

        folder = Path(folder)
        study = self._study_in(folder)  # filled in at start: plain values
        entries = yaml.safe_load((folder / TARGETS).read_text("utf-8"))["targets"]
        targets = qf.build_targets(entries)
        variables = json.loads((folder / VARIABLES).read_text("utf-8"))
        params = yaml.safe_load((folder / PARAMS).read_text("utf-8")) or {}
        settings = dict(job.settings)
        iterations_note = ""
        if not targets and "iterations" in self.settings_keys():
            asked = settings.get("iterations")
            settings["iterations"] = 1  # nothing tunes: the next would be the same
            if asked != 1:
                iterations_note = (
                    "1 iteration"
                    + (f", not the {asked} asked for" if asked is not None else "")
                    + ": nothing is tuned (no opt target is on), so a second "
                    "would solve the same model again"
                )
        with qdo_record.study_log(folder):
            if iterations_note:
                log.info("%s: %s", folder.name, iterations_note)
            # qiskit-metal logs its default Ansys setup (max_passes: 10)
            # when it makes one; say what this study really solves with.
            log.info(
                "%s: solving with %s adaptive passes (the MiniStudy's; a "
                "default setup logged below is replaced before the solve)",
                folder.name,
                _passes(study),
            )
            kept = self._keep_pictures(folder)
            with qdo_record.output_folder(folder) as made:
                analysis = self.project.solve(
                    study, targets, folder, settings, variables, params
                )
            # Every DesignAnalysis the study made, the one it returned last:
            # a project may build a new one after Ansys dropped.
            analyses = [a for a in made if a is not analysis] + [analysis]
            # The iterations of those of the returned one's MiniStudy (in
            # the study's folder), in order; another MiniStudy's are in
            # its own ministudy_<k>/.
            same = [
                a
                for a in analyses
                if getattr(a, "output_folder", None)
                in (None, getattr(analysis, "output_folder", None))
            ]
            # Once each: a project may hand the earlier results on.
            once: dict[int, Any] = {}
            for a in same:
                for r in getattr(a, "optimization_results", None) or []:
                    once.setdefault(id(r), r)
            iterations = SimpleNamespace(optimization_results=list(once.values()))
            kept += self._keep_convergence(folder, iterations, targets, params)
            kept += self._keep_layout(folder, getattr(analysis, "design", None))
            for each in analyses:
                kept += self._keep_scattering(
                    Path(getattr(each, "output_folder", None) or folder), each
                )
            # Everything in the simulations' folders (study_outputs).
            kept += [
                str(p)
                for root in [folder, *sorted(folder.glob("ministudy_*"))]
                for sub in (
                    qdo_record.EIGENMODE,
                    qdo_record.CAPACITANCE,
                    qdo_record.SCATTERING,
                )
                for p in sorted((root / sub).rglob("*"))
                if p.is_file() and str(p) not in kept
            ]
        results = iterations.optimization_results
        # The returned analysis's own folder: ``ministudy_<k>/`` when it is
        # not of the study's first MiniStudy; its outputs are reported.
        own = Path(getattr(analysis, "output_folder", None) or folder)
        prefix = "" if own == folder else own.relative_to(folder).as_posix() + "/"
        _write_iterations(folder, results, entries, prefix)
        # The number the returned analysis's last finished iteration's files
        # carry: an abandoned iteration after it numbered its files higher.
        last_files = _last_output_iteration(analysis)
        solves = {
            prefix + where: verdict
            for where, verdict in _bookkeeping(
                qdo_record.convergence_of_solves, own, last_files
            ).items()
        }
        measured = results[-1].get("system_optimized_params") or {} if results else {}
        outputs = {k: v for k, v in measured.items() if v is not None}
        for name in _unmeasured_kappas(study, outputs):
            del outputs[name]
        # The capacitances the study's capacitance target entries name,
        # switched on or off, read from the matrix QDO keeps for every
        # iteration: QDO's parameters hold only the switched-on ones, so a
        # simulation-only Q3D study would say it measured nothing.
        for name, value in _named_capacitances(entries, results).items():
            outputs.setdefault(name, value)
        # The eigenmode's frequency and kappa of a mode whose kappa a
        # scattering study replaced, to read beside the fit's.
        try:
            beside = qdo_record.eigenmode_beside_scattering(analysis)
        except Exception:  # noqa: BLE001 -- the study has its results
            beside = {}
        for name, value in beside.items():
            outputs.setdefault(name, value)
        # A capacitance study's kappa, kept when another (the scattering
        # fit's) is the iteration's, to compare.
        for name, value in _bookkeeping(
            qdo_record.capacitance_kappas, own, last_files
        ).items():
            if outputs.get(name.replace("_capacitance_kappa", "_kappa")) != value:
                outputs.setdefault(name, value)
        # Whether the solved modes are the ones they are named, for the
        # ``mode_identity`` check; only of a study that solved eigenmodes.
        mixed = ""
        identity = _mode_identity(analysis, study)
        if identity is not None:
            outputs["modes_checked"], outputs["modes_swapped"] = identity
            if identity[1]:
                mixed = "; modes probably mixed up: " + "; ".join(identity[1])
        # What a reader needs beside the numbers: each one's unit, which
        # solve converged, and how many iterations ran when not as asked.
        specs = self.parameter_specs()
        outputs["units"] = {
            name: unit
            for name in sorted(outputs)
            if isinstance(outputs[name], (int, float))
            and not isinstance(outputs[name], bool)
            and (unit := parameter_unit(name, specs)) is not None
        }
        outputs["solves"] = solves
        outputs["about"] = _output_names_about(outputs, results[-1] if results else {})
        unconverged = [
            f"{where}: {s['final_delta']:.3g}{s.get('unit') or ''} after pass "
            f"{s['after_pass']}, limit {s['limit']:g}{s.get('unit') or ''}"
            for where, s in solves.items()
            if s.get("converged") is False
        ]
        outputs["unconverged"] = unconverged
        if iterations_note:
            outputs["iterations_note"] = iterations_note
        caveats = (
            "; not converged: " + "; ".join(unconverged) if unconverged else ""
        ) + (f"; {iterations_note}" if iterations_note else "")
        # A scattering study whose fit gave no kappa in the last iteration:
        # QDO keeps the earlier simulations' (the eigenmode's), which is
        # the number the study was to replace.
        unfitted = sorted(
            name
            for name, kappa in (results[-1] if results else {}).get(
                "scattering_parameters_kappa"
            )
            or []
            if kappa is None
        )
        if unfitted:
            outputs["scattering_unfitted"] = unfitted
            caveats += (
                "; no resonance fitted for "
                + ", ".join(unfitted)
                + ": not the scattering study's kappa, and not judged"
            )
        if not targets:
            # Simulation only: what it measured, nothing tuned, judged or
            # written back.
            outputs.update(
                simulation_only=True,
                unjudged=[],
                iterations_in_final_analysis=len(results),
                on_target=None,
                off_target=[],
            )
            return StepResult(
                outputs=outputs,
                updates={},
                files=kept,
                message=_measured_line(
                    {k: v for k, v in measured.items() if k in outputs}
                )
                + mixed
                + caveats,
            )
        # A target's own tolerance decides; the project's hook, when it
        # has one, speaks for the targets that set none.
        hook = self._judge()
        off = dict(hook(analysis) or {}) if hook is not None else {}
        absolute: set[str] = set()
        off.update(
            judge_targets(entries, outputs, params, absolute, self.parameter_specs())
        )
        for name in unfitted:
            # Not known to be on target: the study is not, and nothing of
            # it is written back.
            off.pop(name, None)
        chased = {_target_parameter(t) for t in targets} - {None}
        outputs["unjudged"] = sorted(chased - set(off))
        # Iterations in the DesignAnalysis that finished. After an Ansys
        # drop the project may rebuild the analysis mid-run, and the
        # earlier iterations are not in it -- hence the name.
        outputs["iterations_in_final_analysis"] = len(results)
        # On target means every switched-on target was judged and hit:
        # one with no tolerance (and no verdict from the project's hook)
        # is not known to be on target.
        outputs["on_target"] = (
            bool(off) and not outputs["unjudged"] and all(ok for _, ok in off.values())
        )
        outputs["off_target"] = sorted(k for k, (_, ok) in off.items() if not ok)
        tuned = {t.design_var for t in targets if getattr(t, "design_var", None)}
        updates, files = self._moved_variables(analysis, tuned, variables)
        store = self.store_values() if outputs["on_target"] else {}
        return StepResult(
            outputs=outputs,
            updates=updates,
            files=files + kept,
            message=_deviation_line(off, absolute) + mixed + caveats,
            # On target with the value the store has: it is right as it is.
            held={
                k: store[k]
                for k in tuned - set(updates)
                if k in store and _same_value(variables.get(k), store[k])
            },
        )

    def _keep_pictures(self, folder: Path) -> list[str]:
        """The study's pictures (``preview``), each into its simulation's
        folder as ``preview.png``, before the solve; never fails the study."""
        try:
            if self.built_design() is None:
                return []
            return qdo_record.save_pictures(
                folder, self.preview(folder, scattering=True)
            )
        except Exception:  # noqa: BLE001 -- a picture is not the study
            log.warning("no study pictures for %s", folder.name, exc_info=True)
            return []

    def _keep_layout(self, folder: Path, design) -> list[str]:
        """``layout/final.gds`` of the design as it ran last, and a
        close-up of each junction from it; never fails the study."""
        if design is None:
            return []
        try:
            return qdo_record.save_layout(folder, design)
        except Exception:  # noqa: BLE001 -- a layout is not the study
            log.warning("no final layout for %s", folder.name, exc_info=True)
            return []

    def _keep_scattering(self, folder: Path, analysis) -> list[str]:
        """``scattering/<study>/``: each scattering study's S curve with
        the resonator fitted to it; never fails the study."""
        try:
            return qdo_record.save_scattering(folder, analysis)
        except Exception:  # noqa: BLE001 -- a plot is not the study
            log.warning("no scattering plots for %s", folder.name, exc_info=True)
            return []

    def _keep_convergence(self, folder, analysis, targets, params):
        """``convergence.json`` and ``convergence.png`` from the
        analysis; never fails the study."""
        try:
            return qdo_record.save_convergence(
                folder,
                analysis,
                targets,
                params,
                _target_parameter,
                title=folder.name,
            )
        except Exception:  # noqa: BLE001 -- a plot is not the study
            log.warning("no convergence plot for %s", folder.name, exc_info=True)
            return []

    def _moved_variables(
        self, analysis, tuned: set[str], started: dict
    ) -> tuple[dict, list[str]]:
        """Design variables the optimizer moved during this study.

        Two limits. Only the study's own ``design_var``s: QDO's
        ``_design_variables.json`` can hold more than they (the whole
        ``design.variables`` after a first iteration), so a plain diff
        would sweep in every value merely set for this study.
        And only a change against what the study STARTED from: a value
        you set in the folder that the optimizer left alone is yours for
        this study, not a result to write back.
        """
        save_path = getattr(analysis, "save_path", None)
        if not save_path:
            return {}, []
        path = Path(str(save_path) + "_design_variables.json")
        if not path.exists():
            return {}, [str(save_path)]
        proposed = json.loads(path.read_text(encoding="utf-8"))
        current = self.store_values()
        moved = {
            k: v
            for k, v in proposed.items()
            if k in tuned and k in current and not _same_value(started.get(k), v)
        }
        return moved, [str(path)]

    def check(self, name: str, job, result: StepResult) -> CheckResult:
        if name == ON_TARGET:
            if result.outputs.get("on_target"):
                return CheckResult(True)
            if result.outputs.get("simulation_only"):
                # Passing would vouch for a judgement nobody made.
                return CheckResult(
                    False, f"{SIMULATION_ONLY}: the study has no target to judge"
                )
            off = result.outputs.get("off_target") or []
            unjudged = result.outputs.get("unjudged") or []
            parts = []
            if off:
                parts.append(f"off target: {', '.join(off)}")
            if unjudged:
                parts.append(
                    f"not judged (the target sets no tolerance): "
                    f"{', '.join(unjudged)}"
                )
            return CheckResult(False, "; ".join(parts) or "no target could be judged")
        if name == "mode_identity":
            # What the study itself shows (``qdo_record.mode_identity``):
            # a junction that participates more in another mode than its
            # own fails it, whatever the project says.
            swapped = result.outputs.get("modes_swapped") or []
            if swapped:
                return CheckResult(False, "modes mixed up: " + "; ".join(swapped))
            # A project whose solve checks the modes on every iteration
            # (a mismatch raises there and the study has already failed)
            # vouches for them -- unless it was told not to check.
            asked = getattr(self.project, "modes_checked", None)
            if asked is not None and asked(dict(job.settings)):
                return CheckResult(True, "checked every iteration")
            if result.outputs.get("modes_checked"):
                return CheckResult(
                    True,
                    "each junction participates most in its own mode, or "
                    "the modes were told apart by their fields",
                )
            if asked is not None:
                return CheckResult(
                    False, "mode identity was switched off " "for this study"
                )
            # Nothing to check them with: passing would vouch for a
            # check nobody made.
            return CheckResult(
                False,
                "modes not checked: the study has no junction of a solved "
                "mode to tell them by, QDO did not identify them by their "
                "fields, and the project has no modes_checked hook",
            )
        return CheckResult(False, f"no check named {name!r}")

    # -- reports (engine.report) -------------------------------------------

    def report_targets(self, folder: Path) -> list[dict]:
        """A completed study's targets per iteration."""
        from . import qdo_report

        return qdo_report.targets(folder)

    def report_pictures(self, folder: Path) -> list[dict]:
        """The model as Ansys drew it in the last iteration, and the
        junctions in the final GDS. A study whose layout could not be kept
        when it ran gets it now, built from its last iteration's design
        variables."""
        folder = Path(folder)
        build = getattr(self.project, "design", None)
        layout = folder / qdo_record.LAYOUT
        if (
            build is not None
            and not (layout / qdo_record.FINAL_GDS).exists()
            # Tried before and failed: building it again would fail again,
            # and slow every report down (delete the file to try again).
            and not (layout / qdo_record.NO_LAYOUT).exists()
        ):
            variables = qdo_record.final_variables(folder)
            if variables is not None:
                try:
                    qdo_record.save_layout(folder, build(variables))
                except Exception as error:  # noqa: BLE001 -- the report goes on
                    log.warning("no layout for %s", folder.name, exc_info=True)
                    try:
                        layout.mkdir(exist_ok=True)
                        (layout / qdo_record.NO_LAYOUT).write_text(
                            f"Building the final layout failed: {error!r}\n"
                            "Delete this file for the next report to try again.\n",
                            encoding="utf-8",
                        )
                    except OSError:  # read-only: tried again next report
                        log.warning("cannot write %s", layout, exc_info=True)
        return qdo_record.final_pictures(folder)

    def report_simulation(self, folder: Path) -> dict:
        """The simulations a completed study ran, in order, and their
        adaptive passes (from its MiniStudy as it ran); ``"layout"``,
        why the report has no final layout, when building it failed."""
        from . import qdo_preview

        out: dict[str, Any] = {}
        marker = Path(folder) / qdo_record.LAYOUT / qdo_record.NO_LAYOUT
        if marker.is_file():
            first = marker.read_text("utf-8").splitlines()[:1]
            out["layout"] = (
                f"{first[0] if first else 'building it failed'} "
                f"(delete {qdo_record.LAYOUT}/{qdo_record.NO_LAYOUT} "
                "for the next report to try again)"
            )
        study = self._study_in(Path(folder))
        return {
            **out,
            "runs": [r["title"] for r in qdo_preview.runs(study)]
            + [
                f"{r['title']} · {getattr(r['study'], 'passes', '?')} passes"
                for r in qdo_preview.scattering_runs(study)
            ],
            "passes": _passes(study),
        }

    def simulations_summary(self, folder: Path) -> list[str]:
        """The simulations a queued study runs, as the queue lists them
        (``HFSS eigenmode · 15 passes``, ``Q3D: decay into feedline``),
        read from its MiniStudy file alone (no objects built: every
        refresh of the queue asks)."""
        path = Path(folder) / MINISTUDY
        try:
            data = yaml.safe_load(path.read_text("utf-8")) or {}
        except (OSError, UnicodeDecodeError, yaml.YAMLError):
            return []
        args = data.get("args") or {}
        out = []
        from . import qdo_files as qf

        eigenmode = args.get("modes") and not args.get("run_capacitance_studies_only")
        if eigenmode:
            passes = args.get("nbr_passes")
            out.append("HFSS eigenmode" + (f" · {passes} passes" if passes else ""))
        for study in args.get("capacitance_matrix_studies") or []:
            if not qf.is_active(study):
                continue
            name = str((study or {}).get("class", "")).rsplit(":", 1)[-1]
            out.append("Q3D: " + _Q3D_KINDS.get(name, name or "capacitance"))
        # Scattering studies run only beside an eigenmode solve.
        for study in (
            (args.get("scattering_parameters_studies") or []) if eigenmode else []
        ):
            if not qf.is_active(study):
                continue
            study_args = (study or {}).get("args") if isinstance(study, dict) else None
            study_args = study_args if isinstance(study_args, dict) else {}
            mode = study_args.get("component_of_interest")
            passes = study_args.get("passes", 10)  # ScatteringParametersStudy's
            out.append(
                "HFSS driven-modal"
                + (f": {mode}" if mode else "")
                + (f" · {passes} passes" if passes else "")
            )
        return out

    def targets_used(self, folder: Path) -> list[dict]:
        """The opt targets a queued study has switched on, as the queue
        lists them: ``{"name", "kind", "modes", "design_var"}`` each, in
        file order. Read from the file; a helper entry is built for what
        it names, and one that does not build is left out (the study's
        check says why)."""
        from . import qdo_files as qf

        try:
            data = yaml.safe_load((Path(folder) / TARGETS).read_text("utf-8"))
        except (OSError, UnicodeDecodeError, yaml.YAMLError):
            return []
        out = []
        for entry in qf.active_targets(_targets_of(data)):
            try:
                built = qf.entry_targets(entry)
            except Exception:  # noqa: BLE001 -- a column, not a check
                continue
            out += [
                {
                    "name": str(entry.get("name") or ""),
                    "kind": str(getattr(t, "target_param_type", "") or ""),
                    "modes": [str(m) for m in getattr(t, "involved_modes", []) or []],
                    "design_var": str(getattr(t, "design_var", "") or ""),
                }
                for t in built
            ]
        return out

    def report_inputs(self, folder: Path) -> dict:
        """The design variables a completed study started from."""
        from . import qdo_report

        return qdo_report.ran_with(Path(folder))

    def report_design_picture(
        self, campaign: str = "", title: str = ""
    ) -> dict[str, Any] | None:
        """The whole chip, built with the store's design variables
        (``campaign``'s, or the project's): ``{"png": <base64>,
        "caption"}``, titled ``title``; None when the project has no
        ``design()`` hook.

        Raises:
            Exception: Whatever building or drawing the design raised.
        """
        from . import qdo_preview

        build = getattr(self.project, "design", None)
        if build is None:
            return None
        values = self.store_values(campaign or None)
        # Kept until the store or a design file changes: a report after
        # another draws the same chip.
        key = (
            campaign,
            title,
            json.dumps(values, sort_keys=True, default=str),
            self._design_stamp(),
        )
        kept = self.__dict__.get("_design_picture")
        if kept is not None and kept[0] == key:
            return dict(kept[1])
        if inspect.signature(build).parameters:
            design = build(values)
        else:
            design = build()
        picture = qdo_preview.render_metal(design, title or "the whole chip")
        picture["caption"] = (
            "The final device as qiskit-metal renders it, built with the "
            "design variables as they stand"
            + (f" in campaign {campaign}" if campaign else "")
            + "."
        )
        self._design_picture = (key, picture)
        return dict(picture)

    def report_value(self, parameter: str, value: Any) -> str:
        """A parameter's value with its unit."""
        from . import qdo_report

        return qdo_report.value(parameter, value)

    def report_table(self, runs: list[dict], fabrication: dict) -> dict:
        """A row per qubit and coupler: simulated, and as fabricated, with
        each mode's kind and tuning range from the project's
        ``modes.yaml`` (``qdo_modes``)."""
        from . import qdo_modes, qdo_report

        try:
            modes = qdo_modes.load(self.project_root)
        except (ValueError, OSError) as exc:
            made = qdo_report.table(runs, fabrication)
            made["notes"] = [f"Not read: {exc}"] + list(made.get("notes") or [])
            return made
        return qdo_report.table(runs, fabrication, modes)

    def report_modes(self, runs: list[dict]) -> dict:
        """The project's ``modes.yaml`` to edit, with every mode these
        runs simulated or target (``qdo_modes.editor``)."""
        from . import qdo_modes, qdo_report

        return qdo_modes.editor(self.project_root, qdo_report.modes_in(runs))

    def save_report_modes(self, rows: list[dict]) -> str:
        """Write the project's ``modes.yaml`` from the edited rows.

        Raises:
            ValueError: For a row that does not read (``qdo_modes.save``).
        """
        from . import qdo_modes

        return str(qdo_modes.save(self.project_root, rows))

    def describe(self, folder: Path, job) -> dict[str, Any]:
        from . import qdo_files as qf

        folder = Path(folder)
        study = self._study_in(folder)
        targets = qf.build_targets(
            yaml.safe_load((folder / TARGETS).read_text("utf-8"))["targets"]
        )
        return {
            "components": list(getattr(study, "qiskit_component_names", [])),
            "modes": list(getattr(study, "modes", []) or []),
            "grounded pins": [
                list(p) for p in getattr(study, "grounded_pins", None) or []
            ],
            "capacitance studies": len(
                getattr(study, "capacitance_matrix_studies", None) or []
            ),
            "targets": [
                {
                    "param": getattr(t, "target_param_type", ""),
                    "modes": list(getattr(t, "involved_modes", []) or []),
                    "design variable": getattr(t, "design_var", ""),
                    "prop_to": repr(getattr(t, "prop_to", None)),
                }
                for t in targets
            ],
            "settings": dict(job.settings),
        }


#: Parameter types a capacitance study gives (QDO's names); every other
#: type needs the eigenmode solve.
_CAPACITANCE_TYPES = ("kappa", "charge_line_limited_t1", "capacitance")


def _stamp(files) -> tuple:
    """What changes when any of the files does."""
    return tuple(
        (str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in sorted(files)
    )


def study_modes(study) -> set[str]:
    """The modes a MiniStudy is about: its ``modes`` and the ``mode`` of
    every capacitance study it chains."""
    modes = {str(m) for m in getattr(study, "modes", None) or []}
    for chained in getattr(study, "capacitance_matrix_studies", None) or []:
        mode = getattr(chained, "mode", None)
        if mode:
            modes.add(str(mode))
    return modes


def study_parameters(study) -> dict[str, str]:
    """``{parameter: kind}``: what a MiniStudy's solves measure, as QDO
    names them, and the kind of simulation each comes from.

    The eigenmode solve gives every mode's ``freq``, its ``kappa`` when
    the MiniStudy has ports, and the ``nonlin`` of every pair when it has
    a non-linear junction (EPR), with each mode's ``participation_ratio``
    in each junction. A chained decay study gives
    ``param(mode, <its decay type>)`` -- and QDO lets it overwrite the
    eigenmode value, so its kind wins. Capacitance-matrix entries are not
    listed: which ones exist depends on the Ansys conductor names (see
    ``measures_capacitance``).
    """
    from qdesignoptimizer.utils.names_parameters import (
        FREQ,
        KAPPA,
        param,
        param_nonlin,
        param_participation_ratio,
    )

    out: dict[str, str] = {}
    if not getattr(study, "run_capacitance_studies_only", False):
        modes = [str(m) for m in getattr(study, "modes", None) or []]
        # QDO's kappa is f/Q: only ports give a mode a coupling loss to
        # measure; without them it reads ~0.
        ports = bool(getattr(study, "port_list", None))
        for mode in modes:
            out[param(mode, FREQ)] = "eigenmode"
            if ports:
                out[param(mode, KAPPA)] = "eigenmode"
        # Nonlinearities come from EPR, which QDO runs only for a
        # non-linear junction (``design_analysis`` skips
        # ``junction_type: linear``).
        junctions = _nonlinear_junctions(study)
        for a in modes if junctions else ():
            for b in modes:
                out[param_nonlin(a, b)] = "eigenmode"
            for junction in junctions:
                if "_in_" in f"{a} {junction}".lower():
                    continue  # QDO has no name for that one
                out[param_participation_ratio(a, junction)] = "eigenmode"
    for chained in getattr(study, "capacitance_matrix_studies", None) or []:
        decay_type = getattr(chained, "get_decay_parameter_type", None)
        decaying = getattr(chained, "mode", None)
        if decay_type is not None and decaying:
            out[param(str(decaying), decay_type())] = "capacitance"
    return out


def _nonlinear_junctions(study) -> list[str]:
    """The junctions QDO will run EPR for in this MiniStudy: its
    ``jj_setup`` entries that are not ``junction_type: linear``."""
    setup = getattr(study, "jj_setup", None) or {}
    return [
        str(name)
        for name, jj in setup.items()
        if not (isinstance(jj, dict) and jj.get("junction_type") == "linear")
    ]


def measures_capacitance(study, conductors, design_components=None) -> bool:
    """Whether a chained capacitance study of ``study`` has these Ansys
    conductors in its matrix.

    Conductor names are not known before Ansys draws the model, so this
    goes by qiskit-metal's naming: a component ``name_tee_1_`` is drawn
    as ``<part>_name_tee_1_`` (``prime_cpw_name_tee_1_``), and
    ``ground_main_plane`` is always there. Every conductor must belong to
    a component of the same chained study.

    A conductor belongs to the LONGEST component name it ends with, among
    ``design_components`` (every component of the built design) when
    given: ``pad_ext_res_1`` is ``ext_res_1``'s, not ``res_1``'s. Without
    them only the study's own components are known, and a component whose
    name ends another's can still be mistaken for it.
    """

    def owner(conductor: str, names) -> str | None:
        found = [k for k in names if conductor == k or conductor.endswith("_" + k)]
        return max(found, key=len) if found else None

    for chained in getattr(study, "capacitance_matrix_studies", None) or []:
        components = {
            str(c) for c in getattr(chained, "qiskit_component_names", None) or []
        }
        names = components | {str(c) for c in design_components or ()}
        if all(
            str(c) == "ground_main_plane" or owner(str(c), names) in components
            for c in conductors
        ):
            return True
    return False


def _is_capacitance_target(target) -> bool:
    return str(getattr(target, "target_param_type", "")) == "capacitance"


def target_produced(
    study, entry: dict, built: list, produced: dict, design_components=None
) -> bool:
    """Whether ``study`` measures every parameter an entry's targets
    chase, in the kind of simulation the entry is tuned in
    (``target_simulation``)."""
    kind = target_simulation(entry, built)
    for target in built:
        if _is_capacitance_target(target):
            modes = list(getattr(target, "involved_modes", None) or [])
            if kind != "capacitance" or not measures_capacitance(
                study, modes, design_components
            ):
                return False
            continue
        if produced.get(_target_parameter(target) or "") != kind:
            return False
    return True


def active_target_clashes(numbered) -> list[str]:
    """Two switched-on targets that tune one design variable, or chase
    one parameter: QDO refuses the first ("Design variables must be
    unique") and the second can never satisfy both.

    Args:
        numbered: ``(entry number, OptTarget)`` pairs.
    """
    problems = []
    seen_vars: dict[str, int] = {}
    seen_params: dict[str, int] = {}
    for n, target in numbered:
        var = getattr(target, "design_var", None)
        if var:
            if var in seen_vars:
                problems.append(
                    f"switched-on targets {seen_vars[var]} and {n} both tune "
                    f"{var!r}; switch one off"
                )
            seen_vars.setdefault(var, n)
        par = _target_parameter(target)
        if par:
            if par in seen_params:
                problems.append(
                    f"switched-on targets {seen_params[par]} and {n} both "
                    f"chase {par!r}; switch one off"
                )
            seen_params.setdefault(par, n)
    return problems


def target_simulation(entry: dict, built: list) -> str:
    """The kind of simulation an opt target is tuned in: its
    ``simulation:`` field, else by its parameter type."""
    stated = entry.get("simulation")
    if stated:
        return str(stated)
    kinds = {str(getattr(t, "target_param_type", "")) for t in built}
    return "capacitance" if kinds and kinds <= set(_CAPACITANCE_TYPES) else "eigenmode"


def study_targets(
    study,
    candidates: list[dict],
    params: dict | None = None,
    design_components=None,
    task: str = "",
    reasons: dict[str, str] | None = None,
) -> list[dict]:
    """The opt-target entries a study takes from the project's: every
    one whose modes are all modes of its MiniStudy. One the study's
    simulations cannot produce is taken with ``active: false``.

    Args:
        study: The built MiniStudy.
        candidates: The project's entries, filled in for the study.
        params: The project's parameter targets. A target whose
            parameter has no value there starts switched off: QDO would
            fail on it after the first solve.
        design_components: Every component of the built design, when
            known, for ``measures_capacitance``.
        task: The study's key, for an entry's ``only_in`` / ``not_in``.
        reasons: Filled with ``{name: why}`` of each entry left out by
            ``only_in`` / ``not_in`` or switched off here.

    Raises:
        TemplateError: If an entry does not build an OptTarget.
    """
    from . import qdo_files as qf

    reasons = {} if reasons is None else reasons
    modes, produced = study_modes(study), study_parameters(study)
    out, names = [], set()
    on_vars: set[str] = set()
    on_params: set[str] = set()
    for entry in candidates:
        try:
            built = qf.entry_targets(entry)
        except Exception as exc:
            raise TemplateError(f"opt target {entry.get('name')!r}: {exc}") from exc
        if all(_is_capacitance_target(t) for t in built):
            # Its "modes" are Ansys conductors: taken by a study whose
            # chained capacitance study draws them.
            if not all(
                measures_capacitance(
                    study, getattr(t, "involved_modes", None) or [], design_components
                )
                for t in built
            ):
                continue
        else:
            involved = {
                str(m)
                for target in built
                for m in getattr(target, "involved_modes", None) or []
            }
            if not involved or not involved <= modes:
                continue
        if task and not qf.for_study(entry, task):
            reasons[str(entry.get("name"))] = (
                "left out: only_in/not_in keeps it from this study"
            )
            continue
        if entry.get("name") in names:
            # Unique as written, the same once filled in ("{r}_freq" and
            # "x_freq"): the study would chase one parameter twice.
            raise TemplateError(
                f"two opt targets are called {entry.get('name')!r} once "
                f"filled in for this study; names are unique in the project"
            )
        names.add(entry.get("name"))
        entry = dict(entry)
        variables = {str(v) for t in built if (v := getattr(t, "design_var", None))}
        parameters = {p for t in built if (p := _target_parameter(t))}
        why = ""
        if qf.is_active(entry):
            if not target_produced(study, entry, built, produced, design_components):
                why = "switched off: this study's simulations do not give its parameter"
            elif params is not None and not parameters <= set(params):
                why = (
                    "switched off: its parameter has no value in the parameter "
                    f"targets ({', '.join(sorted(parameters - set(params)))})"
                )
            # The first target that tunes a variable (or chases a
            # parameter) has it; a second would make QDO refuse the study.
            elif variables & on_vars:
                why = "switched off: another target already tunes " + ", ".join(
                    sorted(variables & on_vars)
                )
            elif parameters & on_params:
                why = "switched off: another target already chases " + ", ".join(
                    sorted(parameters & on_params)
                )
        if why:
            entry[qf.ACTIVE] = False
            reasons[str(entry.get("name"))] = why
        if qf.is_active(entry):
            on_vars |= variables
            on_params |= parameters
        out.append(entry)
    return out


def why_left_out(entry: dict, reasons: dict[str, str]) -> str:
    """Why ``study_targets`` (which filled ``reasons``) did not take an
    entry."""
    from . import qdo_files as qf

    if why := reasons.get(str(entry.get("name"))):
        return why.removeprefix("left out: ")
    if all(_is_capacitance_target(t) for t in qf.entry_targets(entry)):
        return "no capacitance study of the MiniStudy draws its conductors"
    return "its modes are not all modes of the MiniStudy"


#: A parameter kind's unit, by the name's ending (QDO's
#: ``names_parameters``); a free-form name has none.
_KIND_UNITS = (
    ("_charge_line_limited_t1", "s"),
    ("_participation_ratio", ""),
    ("_capacitance", "fF"),
    ("_nonlin", "Hz"),
    ("_kappa", "Hz"),
    ("_freq", "Hz"),
)


def kind_unit(parameter: str) -> str | None:
    """The unit a QDO parameter's kind fixes (``qubit_1_freq``: Hz), or
    None for a name of no known kind."""
    for ending, unit in _KIND_UNITS:
        if str(parameter).endswith(ending):
            return unit
    return None


def parameter_unit(parameter: str, specs: dict | None) -> str | None:
    """A parameter's unit: its kind's when QDO fixes one (QDO keeps every
    frequency in Hz, every capacitance in fF: a spec cannot change the
    unit the numbers are in), else its spec's, else None."""
    implied = kind_unit(parameter)
    if implied is not None:
        return implied
    spec = (specs or {}).get(parameter) or {}
    return str(spec["unit"]) if spec.get("unit") is not None else None


def _own_tolerances(text: str) -> dict[str, tuple[str, float]]:
    """``{parameter: (kind, value)}`` of the opt targets (a file's text)
    that set a tolerance of their own, switched on or off."""
    from . import qdo_files as qf

    out: dict[str, tuple[str, float]] = {}
    for entry in (yaml.safe_load(text) or {}).get("targets") or []:
        try:
            own = qf.tolerance_of(entry)
            built = qf.entry_targets({**entry, "active": True}) if own else []
        except Exception:  # noqa: BLE001
            continue
        for target in built:
            name = _target_parameter(target)
            if name and own:
                out[name] = own
    return out


def spec_tolerance(specs: dict | None, parameter: str):
    """A parameter's tolerance from the specs, as ``(kind, value)``, or
    None."""
    from . import qdo_files as qf

    spec = (specs or {}).get(parameter) or {}
    if spec.get("tolerance") is None:
        return None
    try:
        return qf.tolerance_of({"tolerance": spec["tolerance"]})
    except Exception:  # noqa: BLE001 -- spec_problems says so when queued
        return None


def _shown_tolerance(entry, specs, parameter) -> dict | None:
    """The tolerance a target is judged with, for the report:
    ``{"kind", "value", "from"}`` (``target`` or ``spec``)."""
    from . import qdo_files as qf

    try:
        own = qf.tolerance_of(entry) if entry else None
    except Exception:  # noqa: BLE001
        own = None
    found, source = own, "target"
    if found is None:
        found, source = spec_tolerance(specs, parameter), "spec"
    if found is None:
        return None
    return {"kind": found[0], "value": found[1], "from": source}


_SPEC_KEYS = {"tolerance", "unit"}


def spec_problems(specs: dict, known_params) -> list[str]:
    """What is wrong with the project's parameter specs: a name that is
    no parameter target, an unknown key, a bad tolerance, a unit that
    cannot be read or that disagrees with the parameter's kind."""
    from ..engine import units
    from . import qdo_files as qf

    problems = []
    known = set(known_params)
    for name, spec in sorted((specs or {}).items()):
        where = f"parameter specs: {name}"
        if name not in known:
            problems.append(f"{where} is not a parameter target of the project")
        if not isinstance(spec, dict):
            problems.append(f"{where} must be a mapping of tolerance and unit")
            continue
        extra = sorted(set(spec) - _SPEC_KEYS)
        if extra:
            problems.append(
                f"{where}: unknown key(s) {extra}; allowed: tolerance, unit"
            )
        if spec.get("tolerance") is not None:
            try:
                qf.tolerance_of({"tolerance": spec["tolerance"]})
            except Exception as exc:  # noqa: BLE001
                problems.append(f"{where}: {exc}")
        if spec.get("unit") is not None:
            bad = units.check_unit(spec["unit"])
            if bad:
                problems.append(f"{where}: {bad}")
                continue
            implied = kind_unit(name)
            given = units.parse_unit(spec["unit"])
            expected = units.parse_unit(implied) if implied is not None else None
            if expected is not None and not (
                given.same_dimension(expected)
                and abs(given.scale / expected.scale - 1) < 1e-12
            ):
                # QDO keeps the numbers in the kind's unit: another unit,
                # even of the same dimension (MHz for Hz), would scale them.
                problems.append(
                    f"{where}: unit {spec['unit']!r}: QDO keeps this parameter "
                    f"in {implied or 'no unit'}; give that or leave unit out"
                )
    return problems


def judge_targets(
    entries: list,
    measured: dict,
    params: dict,
    absolute: set | None = None,
    specs: dict | None = None,
) -> dict[str, tuple[float, bool]]:
    """``{param: (deviation, within tolerance)}`` for every switched-on
    entry with a tolerance -- its own ``tolerance``, else its
    parameter's in the project's ``specs`` (``parameter_specs``): a
    frequency's deviation in Hz, and
    so is any parameter judged by ``{abs: ...}`` (its name goes into
    ``absolute``), any other's as a fraction. A parameter that was not
    measured, or a relative tolerance on a target of 0, is off with a
    NaN deviation."""
    from . import qdo_files as qf

    out = {}
    for entry in qf.active_targets(entries):
        try:
            own = qf.tolerance_of(entry)
            targets = qf.entry_targets(entry)
        except Exception:  # noqa: BLE001 -- it did not run either
            continue
        for target in targets:
            parameter = _target_parameter(target)
            if parameter is None:
                continue
            tolerance = own or spec_tolerance(specs, parameter)
            if tolerance is None:
                continue
            kind, limit = tolerance
            wanted, got = params.get(parameter), measured.get(parameter)
            # numpy floats count: QDO's results come out of pandas.
            numbers = all(
                isinstance(x, Real) and not isinstance(x, bool) for x in (wanted, got)
            )
            if not numbers or (not wanted and kind == "rel"):
                out[parameter] = (float("nan"), False)
                continue
            assert got is not None and wanted is not None  # both are numbers
            difference = float(got) - float(wanted)
            relative = float(got) / float(wanted) - 1.0 if wanted else float("nan")
            ok = abs(difference if kind == "abs" else relative) <= limit
            shown_absolute = kind == "abs" or parameter.endswith("_freq")
            if shown_absolute and absolute is not None:
                absolute.add(parameter)
            out[parameter] = (
                difference if shown_absolute else relative,
                bool(ok),
            )
    return out


def _truthy(value) -> bool:
    """A component option as QDO's eigenmode solve reads it
    (``assert not options["hfss_wire_bonds"]``): any text but empty is on,
    ``"False"`` too."""
    return bool(value)


#: What a scattering study must share with its MiniStudy for HFSS to
#: take the eigenmode's mesh: each field, and how two values compare.
_SAME_MODEL = (
    ("qiskit_component_names", lambda v: sorted(map(str, v or []))),
    ("open_pins", lambda v: sorted(tuple(map(str, p[:2])) for p in v or [])),
    # The ports' places; their impedance is no part of the geometry.
    ("port_list", lambda v: sorted(tuple(map(str, p[:2])) for p in v or [])),
    ("x_buffer_width_mm", float),
    ("y_buffer_width_mm", float),
    ("hfss_wire_bond_size", float),
    ("hfss_wire_bond_threshold", str),
    ("hfss_wire_bond_offset", str),
)


def _scattering_mismatches(study) -> list[str]:
    """``_scattering_problems``: one line per field a scattering study
    sets otherwise than its MiniStudy (only when the eigenmode is solved,
    as the sweep runs only then)."""
    if not getattr(study, "modes", None) or getattr(
        study, "run_capacitance_studies_only", False
    ):
        return []
    out = []
    for n, sweep in enumerate(
        getattr(study, "scattering_parameters_studies", None) or [], 1
    ):
        for field, key in _SAME_MODEL:
            if not hasattr(sweep, field) or not hasattr(study, field):
                continue
            try:
                own, eigen = key(getattr(sweep, field)), key(getattr(study, field))
            except (TypeError, ValueError):
                continue
            if own != eigen:
                out.append(
                    f"{MINISTUDY}: scattering study {n}: {field} "
                    f"{getattr(sweep, field)!r} is not the MiniStudy's "
                    f"{getattr(study, field)!r}: the sweep starts from the "
                    "eigenmode's mesh, which HFSS accepts only for the same model"
                )
    return out


def _pin_run_folder(data: dict, run: dict) -> str | None:
    """The folder (``qdo_preview.runs``'s) of a pin editor's run
    (``qdo_pins.runs``'s): ``eigenmode`` for the MiniStudy's own,
    ``capacitance/<k>`` for the k-th capacitance study switched on, None
    for one switched off."""
    from . import qdo_files as qf

    path = run.get("path") or []
    if len(path) < 3:
        return "eigenmode"
    chained = ((data or {}).get("args") or {}).get("capacitance_matrix_studies") or []
    index = path[2]
    if not qf.is_active(chained[index]):
        return None
    return f"capacitance/{sum(qf.is_active(c) for c in chained[: index + 1])}"


def _chained_args(data: dict, run: dict) -> dict:
    """A switched-off capacitance study's ``args`` as its file has them."""
    path = run.get("path") or []
    try:
        args = data["args"]["capacitance_matrix_studies"][path[2]]["args"]
    except (KeyError, IndexError, TypeError):
        return {}
    return dict(args) if isinstance(args, dict) else {}


def _passes(study) -> int | None:
    """The passes a study's solves ran with: the MiniStudy's own for an
    eigenmode solve, the chained capacitance studies' (the most of
    them) for a capacitance-only study, whose ``nbr_passes`` is unused."""
    if not getattr(study, "run_capacitance_studies_only", False):
        return getattr(study, "nbr_passes", None)
    passes = [
        getattr(c, "nbr_passes", None)
        for c in getattr(study, "capacitance_matrix_studies", None) or []
    ]
    passes = [p for p in passes if isinstance(p, int)]
    return max(passes) if passes else getattr(study, "nbr_passes", None)


def _deviation_line(
    off: dict[str, tuple[float, bool]], absolute: set | None = None
) -> str:
    """One line of every judged parameter's deviation: a frequency in
    MHz, another parameter judged absolutely as a plain number, the rest
    in percent."""
    parts = []
    for name, (dev, ok) in sorted(off.items()):
        if isinstance(dev, float) and math.isnan(dev):
            text = (
                f"{name} not judged (not measured, or a relative "
                f"tolerance on a target of 0: give {{abs: ...}})"
            )
        elif name.endswith("_freq"):
            text = f"{name} {dev / 1e6:+.1f} MHz"
        elif absolute and name in absolute:
            text = f"{name} {dev:+.4g}"
        else:
            text = f"{name} {dev * 100:+.1f}%"
        parts.append(text + ("" if ok else " (off)"))
    return ", ".join(parts)


def _mode_identity(analysis, study) -> tuple[bool, list[str]] | None:
    """``qdo_record.mode_identity``; never fails the study (None then:
    the ``mode_identity`` check has nothing to pass on)."""
    try:
        return qdo_record.mode_identity(analysis, study)
    except Exception:  # noqa: BLE001 -- a check is not the study
        log.warning("the modes could not be checked", exc_info=True)
        return None


def _last_output_iteration(analysis) -> int | None:
    """The number the files of ``analysis``'s last finished iteration
    carry (its ``output_iteration``); None when it does not say."""
    results = getattr(analysis, "optimization_results", None) or []
    last = results[-1] if results else None
    number = last.get("output_iteration") if isinstance(last, dict) else None
    return number if isinstance(number, int) and not isinstance(number, bool) else None


def _bookkeeping(read, folder: Path, iteration: int | None) -> dict:
    """``read(folder, iteration)``, a reader of the solves' own files after
    the solve; never fails the study ({} then, logged): hours of solving
    are not lost to a file it did not expect."""
    try:
        return dict(read(folder, iteration))
    except Exception:  # noqa: BLE001 -- the study has its results
        log.warning("%s of %s failed", read.__name__, folder, exc_info=True)
        return {}


def _output_names_about(outputs: dict, last: dict) -> dict[str, str]:
    """What each of a study's frequency and kappa outputs is, as its last
    iteration (``last``, an ``optimization_results`` entry) made it:
    whether pyEPR's junction analysis ran, and which modes a scattering
    study fitted."""
    from qdesignoptimizer.utils.names_parameters import KAPPA, param

    try:  # a table (or tables) of pyEPR's chi: none without junctions
        epr = last.get("cross_kerrs") is not None and len(last["cross_kerrs"]) > 0
    except TypeError:
        epr = False
    fitted = {
        name
        for name, kappa in last.get("scattering_parameters_kappa") or []
        if kappa is not None
    }
    tried = {name for name, _ in last.get("scattering_parameters_kappa") or []}
    about = {}
    for name in outputs:
        if name.endswith("_eigenmode_freq"):
            about[name] = "the HFSS eigenmode solve's linear frequency of the mode (Hz)"
        elif name.endswith("_eigenmode_kappa"):
            mode = name[: -len("_eigenmode_kappa")]
            about[name] = (
                "the eigenmode solve's kappa (Hz), from the mode's quality factor "
                "with the ports' loads"
                + (
                    ", kept beside the scattering fit's"
                    if param(mode, KAPPA) in fitted
                    else ", kept for the scattering study, whose fit gave none"
                )
            )
        elif name.endswith("_capacitance_kappa"):
            about[name] = (
                "a capacitance study's kappa (Hz), from its matrix at the "
                "study's mode_freq_GHz (capacitance/<k>/result_<n>.json), "
                "kept beside the one the iteration used"
            )
        elif name.endswith("_freq"):
            about[name] = (
                "the mode's frequency (Hz) from pyEPR's energy-participation "
                "analysis: the linear eigenfrequency shifted by the junctions' "
                "nonlinearity (Lamb shift)"
                if epr
                else "the HFSS eigenmode solve's linear frequency of the mode "
                "(Hz): no junction analysis ran"
            )
        elif name.endswith("_kappa"):
            mode = name[: -len("_kappa")]
            if name in fitted:
                about[name] = "the mode's kappa (Hz): the scattering study's fit"
            else:
                about[name] = (
                    "the mode's kappa (Hz) the iteration used: a capacitance "
                    "study's when one worked it out, else the eigenmode solve's"
                    + (
                        " (the scattering study's fit gave none)"
                        if param(mode, KAPPA) in tried
                        else ""
                    )
                )
    return about


def _measured_line(measured: dict) -> str:
    """A simulation-only study's line: ``simulation only:`` and what it
    measured, frequencies in GHz, the rest as numbers."""
    parts = []
    for name, value in sorted(measured.items()):
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            continue
        if name.endswith("_freq"):
            parts.append(f"{name} {value / 1e9:.4f} GHz")
        else:
            parts.append(f"{name} {value:.4g}")
    return f"{SIMULATION_ONLY}: " + (", ".join(parts) or "nothing measured")


def _targets_by_variable(qf, entries) -> dict[str, list]:
    """The built OptTargets of a study's file, by their design variable;
    an entry that does not build is left out (it did not run either)."""
    out: dict[str, list] = {}
    for entry in entries:
        try:
            targets = qf.entry_targets(entry)
        except Exception:  # noqa: BLE001
            continue
        for target in targets:
            var = getattr(target, "design_var", None)
            if var:
                out.setdefault(var, []).append(target)
    return out


def _same_value(a: Any, b: Any) -> bool:
    """``"-5um"`` and ``"-5.0 um"`` are one value: the optimizer writes
    numbers back in its own format, which is no move."""
    from .qdo_templates import split_unit

    if a == b:
        return True
    x, y = split_unit(a), split_unit(b)
    return x is not None and y is not None and x == y


def _unit_problems(variables: dict, store: dict) -> list[str]:
    """A study's design variable set in another form than the project's:
    no unit where the project has one (qiskit-metal reads a bare number
    as mm), or another unit (QDO refuses to compare them once it tunes
    the variable, after an iteration has run)."""
    from .qdo_templates import split_unit

    problems = []
    for key in sorted(set(variables) & set(store)):
        mine, theirs = split_unit(variables[key]), split_unit(store[key])
        if theirs is None:
            continue  # not a number the project keeps: nothing to compare
        if mine is None:
            problems.append(
                f"{VARIABLES}: {key} = {variables[key]!r} is not a number "
                f"with a unit (the project has {store[key]!r})"
            )
        elif mine[1] != theirs[1]:
            problems.append(
                f"{VARIABLES}: {key} = {variables[key]!r} has unit "
                f"{mine[1] or 'none'!r}, the project's {store[key]!r} has "
                f"{theirs[1] or 'none'!r}"
            )
    return problems


def _bound_problems(target, variables: dict) -> list[str]:
    """What is wrong with the bounds of a target's design variable: QDO
    finds out only at the step, after the first solve."""
    from qdesignoptimizer.utils.utils import get_value_and_unit

    var = getattr(target, "design_var", None)
    given = getattr(target, "design_var_constraint", None) or {}
    if not var or var not in variables:
        return []
    out, ends = [], []
    for key in ("larger_than", "smaller_than"):
        if given.get(key) in (None, ""):
            out.append(f"design_var_constraint has no {key}")
            continue
        try:
            unit = get_value_and_unit(variables[var])[1]
        except Exception:  # noqa: BLE001 -- an expression, worked out later
            return out
        try:
            value, has = get_value_and_unit(given[key])
        except Exception:  # noqa: BLE001
            if not str(given[key]).startswith("="):
                out.append(f"{key}: {given[key]!r} is not a value with a unit")
            continue
        if has != unit:
            out.append(
                f"{key} {given[key]!r} must be in {unit or 'no unit'}, like "
                f"{var} ({variables[var]})"
            )
        else:
            ends.append(value)
    if len(ends) == 2 and ends[0] > ends[1]:  # equal: held at that value
        out.append(
            f"larger_than {given['larger_than']!r} is above "
            f"smaller_than {given['smaller_than']!r}"
        )
    return out


def _step_problems(target, measured: set | None) -> list[str]:
    """What QDO lacks to work out a target's step: its ``prop_to``, and a
    value of every parameter that reads (``measured``: those the study
    gives; None when that is not known)."""
    from qdesignoptimizer.utils.names_parameters import CAPACITANCE

    if not getattr(target, "design_var", None):
        return []
    prop = getattr(target, "prop_to", None)
    if prop is None:
        return [
            "no prop_to: it says how the parameter follows the design "
            "variable, for the step"
        ]
    if measured is None:
        return []
    keys = getattr(getattr(prop, "expression", None), "keys", {}).get("p", ())
    return [
        f"prop_to reads p[{key!r}], which this study does not measure"
        for key in sorted(keys)
        if key not in measured and not key.endswith(CAPACITANCE)
    ]


def _unmeasured_kappas(study, names) -> set[str]:
    """Those of ``names`` that are a kappa this study does not measure:
    QDO gives every mode one, of about 0 without ports to lose into."""
    known = study_parameters(study)
    return {n for n in names if n.endswith("_kappa") and n not in known}


def _entry_parameters(entries) -> list[str]:
    """The parameters a study's target entries name, switched on or off;
    for a capacitance entry also each net's own capacitance."""
    from qdesignoptimizer.utils.names_parameters import (
        CAPACITANCE,
        param_capacitance,
    )

    from . import qdo_files as qf

    out: list[str] = []
    for entry in entries or []:
        if not isinstance(entry, dict):
            continue
        try:
            built = qf.entry_targets({**entry, "active": True})
        except Exception:  # noqa: BLE001 -- not a target that builds
            continue
        for target in built:
            name = _target_parameter(target)
            if name and name not in out:
                out.append(name)
            if getattr(target, "target_param_type", None) == CAPACITANCE:
                for net in [str(m) for m in getattr(target, "involved_modes", [])]:
                    own = param_capacitance(net, net)
                    if own not in out:
                        out.append(own)
    return out


def _jsonable(value):
    """A value of QDO's results as JSON has it (numpy numbers, frames)."""
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def _write_iterations(folder: Path, results: list, entries, prefix: str = "") -> None:
    """``iterations.json``: one record per iteration -- its design
    variables, the parameters it measured (and the capacitances the
    target entries name), its capacitance matrices -- for analyses and
    ``reanalyse``. Never fails the study."""
    from ..engine.analysis import ITERATIONS_FILE

    records = []
    for n, item in enumerate(results or [], 1):
        try:
            parameters = {
                k: v
                for k, v in (item.get("system_optimized_params") or {}).items()
                if v is not None
            }
            for name, value in _named_capacitances(entries, [item]).items():
                parameters.setdefault(name, value)
            records.append(
                {
                    "iteration": n,
                    # The <n> of this iteration's files in eigenmode/,
                    # capacitance/<k>/ and scattering/<k>/: n, unless an
                    # earlier DesignAnalysis of the study wrote files there.
                    "output_iteration": item.get("output_iteration", n),
                    "design_variables": dict(item.get("design_variables") or {}),
                    "parameters": parameters,
                    # The units the numbers are in: QDO's, by kind.
                    "units": {
                        k: kind_unit(k) for k in parameters if kind_unit(k) is not None
                    },
                    "capacitance_matrices": [
                        m.to_dict() if hasattr(m, "to_dict") else m
                        for m in item.get("capacitance_matrix") or []
                    ],
                    # Which study each matrix is of, in order, and its unit.
                    "capacitance_matrices_of": [
                        f"{prefix}capacitance/{k}"
                        for k in range(1, len(item.get("capacitance_matrix") or []) + 1)
                    ],
                    "capacitance_matrices_unit": "fF",
                }
            )
        except Exception:  # noqa: BLE001 -- a record, not the study
            log.warning("iteration %s: no record", n, exc_info=True)
    try:
        (Path(folder) / ITERATIONS_FILE).write_text(
            json.dumps(
                st.finite(json.loads(json.dumps(records, default=_jsonable))),
                indent=2,
            ),
            encoding="utf-8",
        )
    except Exception:  # noqa: BLE001
        log.warning("%s: no %s", Path(folder).name, ITERATIONS_FILE, exc_info=True)


def _named_capacitances(entries, results) -> dict[str, float]:
    """``{param_capacitance(a, b): fF}`` -- the mutual entry between the
    two nets of every capacitance target entry (on or off) and each
    net's own -- from the last iteration's capacitance matrices; {} when
    there are none."""
    from qdesignoptimizer.utils.names_parameters import (
        CAPACITANCE,
        param_capacitance,
    )

    from . import qdo_files as qf

    matrices = (results[-1].get("capacitance_matrix") if results else None) or []
    if not matrices:
        return {}
    pairs = []
    for entry in entries or []:
        try:
            built = qf.entry_targets({**entry, "active": True})
        except Exception:  # noqa: BLE001 -- not a target that builds
            continue
        for target in built:
            if getattr(target, "target_param_type", None) != CAPACITANCE:
                continue
            nets = [str(m) for m in getattr(target, "involved_modes", []) or []]
            if len(nets) == 2:
                pairs += [tuple(nets), (nets[0], nets[0]), (nets[1], nets[1])]
    out: dict[str, float] = {}
    for a, b in pairs:
        # The last capacitance study that has the pair, as QDO takes it.
        for matrix in reversed(matrices):
            try:
                value = float(matrix.loc[a, b])
            except Exception:  # noqa: BLE001 -- not in this matrix
                continue
            out[param_capacitance(a, b)] = value
            break
    return out


def _target_parameter(target) -> str | None:
    """The parameter name an OptTarget chases, as QDO names it (as in
    ``design_analysis`` when it merges results)."""
    from qdesignoptimizer.utils.names_parameters import (
        CAPACITANCE,
        NONLIN,
        param,
        param_capacitance,
        param_nonlin,
    )

    kind = getattr(target, "target_param_type", None)
    modes = list(getattr(target, "involved_modes", []) or [])
    try:
        if kind == NONLIN:
            return param_nonlin(*modes)
        if kind == CAPACITANCE:
            return param_capacitance(*modes)
        if kind is None:  # param() refuses it; the except below said None
            return None
        return param(modes[0], kind)
    except Exception:  # noqa: BLE001
        return None


_NO_TARGETS_LIST = (
    f"{TARGETS} lists no targets: it is not a mapping with a targets: list "
    f"(targets: [] for a study that only simulates)"
)

#: A study with no target switched on only simulates: it tunes nothing,
#: writes nothing back and is not judged.
SIMULATION_ONLY = "simulation only"


def _campaign_note(sources: dict[str, str]) -> str:
    """``, plus campaign rf1's: [...]`` for a resolved file's header."""
    by_campaign: dict[str, list[str]] = {}
    for name, key in sorted(sources.items()):
        by_campaign.setdefault(key, []).append(name)
    return "".join(
        f", plus campaign {key}'s: {names}" for key, names in by_campaign.items()
    )


def _targets_of(data) -> list | None:
    """The ``targets:`` list of an opt_targets file's data (None when the
    file is not a mapping that holds one: then it "lists no targets")."""
    if isinstance(data, dict) and isinstance(data.get("targets"), list):
        return data["targets"]
    return None


def _returns_one_target(fn) -> bool:
    """Whether a helper is annotated to return one OptTarget (not a list
    of them: one Add makes one target)."""
    annotation = inspect.signature(fn).return_annotation
    text = (
        annotation
        if isinstance(annotation, str)
        else getattr(annotation, "__name__", str(annotation))
    )
    return str(text).split(".")[-1] == "OptTarget"


def cp_errors() -> tuple:
    """What a campaign's own files raise when they cannot be used."""
    from ..engine import campaign as cp

    return (cp.CampaignError,)


def _campaign_in(folder: Path) -> str:
    """The campaign of the study in ``folder`` (its ``job.yaml``'s), ""
    for the project's own or a folder that does not say."""
    try:
        data = yaml.safe_load((Path(folder) / "job.yaml").read_text("utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return ""
    campaign = data.get("campaign") if isinstance(data, dict) else ""
    return campaign if isinstance(campaign, str) else ""


def _plain(params: dict) -> dict:
    """Parameter targets without the ``=`` expressions still to be filled
    in when the study starts."""
    return {
        k: v
        for k, v in params.items()
        if not (isinstance(v, str) and v.startswith("="))
    }


def study_local_param(name: str, ministudy) -> bool:
    """Whether a study may set ``name`` in its own parameter targets
    although the project has no such target: a capacitance (between two
    Ansys nets, which only a study knows), or the frequency of a mode
    its MiniStudy lists -- a dummy mode's frequency to sort by, so the
    solve can take a slot for an extra mode (QDO names the solved modes
    by sorting their target frequencies)."""
    name = str(name)
    if name.endswith("_capacitance"):
        return True
    if not name.endswith("_freq") or not isinstance(ministudy, dict):
        return False
    modes = (ministudy.get("args") or {}).get("modes") or []
    return name[: -len("_freq")] in {str(m) for m in modes}


def _mode_problems(ministudy, params, known_params):
    """Modes a study names that no parameter target names.

    The project's modes are read exactly off its parameter targets, as
    QDO names them (``param``, ``param_nonlin``,
    ``param_participation_ratio``: ``resonator_ATS1_freq``,
    ``qubit_a_to_qubit_b_nonlin``, ...), and a mode of an eigenmode
    solve must have a ``<mode>_freq`` target. A mode that is not among them is
    almost always a typo or a name cut short (``resonator_ATS`` for
    ``resonator_ATS1``), which nothing else would catch before the solve.
    Checked for the MiniStudy's ``modes`` and every chained study's
    ``mode``.
    """
    if not isinstance(ministudy, dict):
        return []
    args = ministudy.get("args") or {}
    named = [("modes", m) for m in args.get("modes") or [] if m]
    for n, chained in enumerate(args.get("capacitance_matrix_studies") or [], 1):
        if isinstance(chained, dict) and chained.get("active") is not False:
            mode = (chained.get("args") or {}).get("mode")
            if mode:
                named.append((f"capacitance study {n} mode", mode))
    every = set(known_params) | set(params)
    known = _param_modes(every)
    eigenmode = not args.get("run_capacitance_studies_only")
    problems = []
    for where, mode in named:
        mode = str(mode)
        if mode not in known:
            near = difflib.get_close_matches(mode, sorted(known), n=2)
            hint = f" (did you mean {', '.join(near)}?)" if near else ""
            problems.append(
                f"{MINISTUDY}: {where}: {mode!r} is the mode of no "
                f"parameter target of the project{hint}"
            )
        elif eigenmode and where == "modes" and f"{mode}_freq" not in every:
            # QDO sorts the solved modes by their target frequency, so an
            # eigenmode solve fails for a mode without one -- after it ran.
            problems.append(
                f"{MINISTUDY}: modes: {mode!r} has no target frequency "
                f"{mode + '_freq'!r}, which the eigenmode solve needs"
            )
    return problems


#: Parameter-name endings QDO puts after a mode (``param``).
_MODE_SUFFIXES = ("_freq", "_kappa", "_charge_line_limited_t1")


def _param_modes(names) -> set:
    """The modes in QDO parameter names."""
    out = set()
    for name in map(str, names):
        if name.endswith("_nonlin") and "_to_" in name:
            out.update(name[: -len("_nonlin")].split("_to_", 1))
        elif name.endswith("_participation_ratio") and "_in_" in name:
            out.add(name.split("_in_", 1)[0])
        else:
            for suffix in _MODE_SUFFIXES:
                if name.endswith(suffix):
                    out.add(name[: -len(suffix)])
                    break
    return out


def mode_options(targets: dict) -> list[dict]:
    """The modes of a project's parameter targets as picker options,
    lowest target frequency first (``resonator_R2 (4.9 GHz)``); a mode
    with no frequency target last, by name."""

    def freq(mode: str):
        value = targets.get(f"{mode}_freq")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        return None

    def order(mode: str):
        f = freq(mode)
        return (f is None, f or 0.0, mode)

    out = []
    for mode in sorted(_param_modes(targets), key=order):
        f = freq(mode)
        label = f"{mode} ({f / 1e9:.4g} GHz)" if f is not None else mode
        out.append({"value": mode, "label": label})
    return out


#: A capacitance study's class as the queue names it.
_Q3D_KINDS = {
    "CapacitanceMatrixStudy": "capacitance matrix",
    "ResonatorDecayIntoWaveguideStudy": "decay into feedline (kappa)",
    "ModeDecayIntoChargeLineStudy": "charge line T1",
    "ModeDecayStudy": "decay (kappa)",
}


def _render_kwargs(ministudy, run: dict) -> dict:
    """The arguments QDO renders one run of a MiniStudy with
    (``qdo_preview.runs``): the eigenmode model with the MiniStudy's
    ``render_qiskit_metal_eigenmode_kw_args``, a scattering study with
    those and its own ``render_qiskit_metal_kwargs`` over them, a
    capacitance study with its own alone."""
    eigenmode = dict(
        getattr(ministudy, "render_qiskit_metal_eigenmode_kw_args", None) or {}
    )
    own = dict(getattr(run.get("study"), "render_qiskit_metal_kwargs", None) or {})
    folder = str(run.get("folder", ""))
    if folder == "eigenmode":
        return eigenmode
    if folder.startswith("scattering/"):
        return {**eigenmode, **own}
    return own
