"""A project's templates: MiniStudies and opt targets, as YAML.

A design project holds::

    <design>/ministudies/<name>.yaml     one MiniStudy
    <design>/opt_targets/*.yaml          the project's opt targets
    (or one file, <design>/opt_targets.yaml)
    <design>/template_inputs.yaml        what the inputs are, in words
                                         (optional)

**A ministudy template is one MiniStudy**, as a queued
``ministudy.yaml`` holds it (``class``, ``args``, ``extra``), with the
values of its ``inputs:`` and, if any, its own ``opt_targets:``::

    class: qdesignoptimizer.design_analysis_types:MiniStudy
    args:
      qiskit_component_names: ["name_resonator_ATS{n}_"]  # quote {..}
      modes: ["resonator_ATS{n}"]
      nbr_passes: 15
      ...

Everything the solver is told -- passes, ``delta_f``, mesh -- is there
and nowhere else. A study is not a template: it exists only as a folder
under ``out/``, made by pairing one of these with the opt targets that
fit it.

**Which studies a template makes.** template + input = study. A
template names its blank after what it is on the chip and lists the
values it takes, like a ``Literal``::

    inputs:
      branch: [R1, R2]          # or numbers: [1, 2]

``{branch}`` in the template, and in the opt targets of its studies, is
then each in turn: the studies ``R1.<file stem>`` and ``R2.<file stem>``.
Nothing else is needed.

``template_inputs.yaml`` says what the inputs are, for people, and names
those the templates list by number::

    Q1: Qubit 1 and its resonator       # what [1, 2] calls 1
    Q2: Qubit 2 and its resonator

and holds the values of an input that one name or number does not
describe, for a template with several blanks::

    C12:
      label: The coupler between qubits 1 and 2
      values: {a: 1, b: 2}

(The adapter's ``subjects`` is the same, for a project that keeps them in
code.) A template that lists no values fits every input known that sets
its blanks: ``{n}`` is the number in its name, ``{subject}`` the name.

A template without blanks is one study: ``<input>.<rest>`` when the file
is named ``<input>_<rest>.yaml`` (it then takes that input's values too,
for its opt targets), else just its stem.

**Opt targets** are the project's, not a study's. Every entry has a
``name``, unique in the project however the entries are spread over
files (so a file can be split or merged without touching anything that
names a target)::

    targets:
    - name: "{subject}_freq"
      helper: qdesignoptimizer.utils.optimization_targets:get_opt_target_res_freq_via_length
      args: {resonator: "resonator_{subject}"}
      tolerance: 0.002          # relative; or {abs: 5.0e6}
    - name: "{subject}_kappa"
      ...
      simulation: capacitance   # the kind of study it is tuned in
      active: false             # carried into a study switched off

When a study is made it takes every target whose modes are all modes of
its MiniStudy (``QDOBackend``); see there for which start switched on.

**A template's own (local) opt targets** are entries of the same kind in
its file, for its studies alone::

    opt_targets:
    - name: "{subject}_freq"
      ...

One with the name of a project's target is used in its place (with
``active: false``, neither is); of two for the same parameter or design
variable, the template's own is the one switched on.

Names a design defines once -- a component, a mode, a pin -- can come
from the project rather than be typed into every template: an adapter
with a ``template_values()`` hook supplies ``{name: value}`` to every
template (an input's own values win), e.g. ``{tee_ATS1}``.

Two kinds of filling:

* ``{name}`` in any string value, when the study is queued: the
  template input's values, plus ``{subject}`` (its name). In a ministudy an
  unknown name is refused; an opt target that needs a name the study
  does not set is not for that study.
* a string starting with ``=``: an expression (the ``prop_to``
  evaluator) of ``p`` -- the parameter targets -- and ``v`` -- the design
  variables, e.g. ``mode_freq_GHz: "=p['resonator_ATS{n}_freq'] / 1e9"``.
  In an opt target it is filled in when the study is queued. In a
  ministudy it stays in the queued file and is filled in when the study
  starts, from the values it runs with (the project's, its campaign's
  store, and its own overrides): a target changed while it waits is the
  one it uses. The completed folder holds the value used; ``inputs/``
  the expression.
"""

from __future__ import annotations

import re
import string
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

from ..engine.backend import number_in, numbered, outside, values_for
from ..engine.expressions import Expression, ExpressionError
from ..engine.job import dump_yaml
from .qdo_files import is_active

MINISTUDY_DIR, TARGETS_DIR = "ministudies", "opt_targets"
INPUTS_FILE = "template_inputs.yaml"
#: What a ministudy template may hold at its top level: a MiniStudy.
_MINISTUDY_KEYS = {"class", "args", "extra"}
#: ... and beside it, the values each of its placeholders takes.
INPUTS = "inputs"
#: ... and the opt targets that are only for its studies.
LOCAL = "opt_targets"

_MINISTUDY_HEADER = """\
MiniStudy template. Queueing it fills in
  {name}  in any string -- the template's input; list the values it takes:
          inputs: {<name>: [1, 2]}  makes one study for each
  "=..."  an expression of p['<parameter target>'] and
          v['<design variable>'], worked out when the study starts
and gives the study every opt target (../opt_targets/) whose modes are
all modes of this MiniStudy; an  opt_targets:  list here is for its
studies alone, used in place of the project's of the same name."""

_TARGETS_HEADER = """\
Opt targets of the project. Each has a name, unique in the project; a
study takes those whose modes are all modes of its MiniStudy.
Optional per target: tolerance (relative, or {abs: ...}), simulation
(eigenmode / capacitance: the kind of study it is tuned in), active."""


_INPUTS_HEADER = """\
What the MiniStudy templates in ministudies/ are filled in with: the
parts of the chip a template can be made a study for.
  <name>: <what it is, for people>
A template with a blank, e.g. ministudies/resonator_kappa.yaml with
  inputs: {branch: [1, 2]}
makes one study per value, named <input>.<template file>: its {branch}
is 1 for the input here with the number 1 in its name (Q1) and 2 for
Q2, so the studies are Q1.resonator_kappa and Q2.resonator_kappa. A template
file named <input>_<rest>.yaml, without blanks, is the one study
<input>.<rest>. An input that fills in several blanks by name:
  <name>: {label: <what it is>, values: {a: 1, b: 2}}
The GUI (Template inputs) writes this file anew: comments are not kept."""


class TemplateError(ValueError):
    """A template cannot be read or filled in."""


class MissingValue(TemplateError):
    """A ``{placeholder}`` nothing sets."""


@dataclass(frozen=True)
class Template:
    """One queueable study: a ministudy template, for one template input.

    Attributes:
        key: ``<subject>.<name>``, or ``<name>`` without a subject.
        subject: The template input ("" for none).
        name: The study name.
        ministudy_file: The template file.
        values: The template input's placeholder values.
        family: ``capacitance`` when the MiniStudy only runs capacitance
            studies, else ``eigenmode``.
        source: The template, for messages.
        blanks: The placeholders its template input fills in (() for none).
        inputs: The values some of them are limited to (``{"n": (1, 2)}``).
    """

    key: str
    subject: str
    name: str
    ministudy_file: Path
    values: dict = field(default_factory=dict)
    family: str = ""
    source: str = ""
    blanks: tuple[str, ...] = ()
    inputs: dict = field(default_factory=dict)

    def call_text(self) -> str:
        """What generated it, for ``generated_by``."""
        text = f"{self.ministudy_file.parent.name}/{self.ministudy_file.name}"
        return f"{text} ({self.subject})" if self.subject else text


def target_files(targets_dir: Path) -> list[Path]:
    """The project's opt-target files: every ``*.yaml`` in the folder,
    and ``<folder>.yaml`` next to it (a small project's single file)."""
    targets_dir = Path(targets_dir)
    files = sorted(targets_dir.glob("*.yaml"))
    single = targets_dir.with_suffix(".yaml")
    if single.is_file():
        files.append(single)
    return files


def template_files(ministudy_dir: Path, targets_dir: Path) -> list[Path]:
    """Every template file, for change detection."""
    return sorted(Path(ministudy_dir).glob("*.yaml")) + target_files(targets_dir)


def placeholders_in(value: Any) -> set[str]:
    """Every ``{name}`` in the strings of ``value``, all the way down.

    Raises:
        TemplateError: For a string that is not a valid format string.
    """
    if isinstance(value, dict):
        return set().union(*(placeholders_in(v) for v in value.values()))
    if isinstance(value, list):
        return set().union(*(placeholders_in(v) for v in value))
    if not isinstance(value, str):
        return set()
    try:
        return {f for _, f, _, _ in string.Formatter().parse(value) if f}
    except ValueError as exc:
        raise TemplateError(f"{value!r}: {exc}") from exc


def discover_templates(
    ministudy_dir: Path,
    subjects: dict[str, dict] | None = None,
    project_values: dict | None = None,
) -> tuple[list[Template], list[str]]:
    """Every study the ministudy templates make, and one line per
    problem.

    Args:
        subjects: ``{template input: its placeholder values}``.
        project_values: Names the project supplies to every template.
    """
    subjects = subjects or {}
    project_values = project_values or {}
    found, problems = [], []
    for path in sorted(Path(ministudy_dir).glob("*.yaml")):
        where = f"{path.parent.name}/{path.name}"
        try:
            data = _read(path)
            literals = data.pop(INPUTS, None)
            _check_local(data.pop(LOCAL, None))
            extra = sorted(set(data) - _MINISTUDY_KEYS)
            if extra:
                raise TemplateError(
                    f"{extra}: a ministudy template is the MiniStudy "
                    f"(class, args, extra), its inputs and its own opt_targets"
                )
            if "class" not in data:
                raise TemplateError("needs class: (the MiniStudy)")
            args = data.get("args") or {}
            family = (
                "capacitance"
                if isinstance(args, dict) and args.get("run_capacitance_studies_only")
                else "eigenmode"
            )
            needed = placeholders_in(data) - set(project_values)
            inputs = _literals(literals, needed)
            if not needed:
                subject, name = _split_stem(path.stem, subjects)
                found.append(
                    Template(
                        key=f"{subject}.{name}" if subject else name,
                        subject=subject,
                        name=name,
                        ministudy_file=path,
                        # Its template input's values still apply: the opt
                        # targets written for that template input are its.
                        values=dict(subjects.get(subject) or {}),
                        family=family,
                        source=str(path),
                    )
                )
                continue
            made = 0
            for subject, values in subjects.items():
                values = values_for(
                    tuple(needed), inputs, str(subject), dict(values or {})
                )
                if needed <= set(values) | {"subject"} and not outside(
                    inputs, str(subject), values
                ):
                    made += 1
                    found.append(
                        Template(
                            key=f"{subject}.{path.stem}",
                            subject=str(subject),
                            name=path.stem,
                            ministudy_file=path,
                            values=values,
                            family=family,
                            source=str(path),
                            blanks=tuple(sorted(needed)),
                            inputs=inputs,
                        )
                    )
            if not made:
                only = "".join(
                    f" to {' or '.join(map(str, v))}" for v in inputs.values()
                )
                raise TemplateError(
                    f"uses {sorted(needed)}, which no template input sets{only} "
                    f"(template inputs: {sorted(subjects) or 'none'})"
                )
        except TemplateError as exc:
            text = str(exc)
            problems.append(text if text.startswith(where) else f"{where}: {text}")
    return _with_names(found, subjects), problems


def _with_names(templates: list[Template], subjects: dict) -> list[Template]:
    """The templates written out in full, given what the others call their
    template input (``{branch}``): the opt targets are shared. A name the
    others do not agree on is left out."""
    names: dict[str, dict[str, set]] = {}
    for template in templates:
        own = subjects.get(template.subject) or {}
        for name in set(template.blanks) & set(template.values) - set(own):
            given = names.setdefault(template.subject, {}).setdefault(name, set())
            given.add(template.values[name])
    return [
        (
            template
            if template.blanks
            else replace(
                template,
                values={
                    **{
                        name: next(iter(given))
                        for name, given in names.get(template.subject, {}).items()
                        if len(given) == 1
                    },
                    **template.values,
                },
            )
        )
        for template in templates
    ]


def _literals(data: Any, needed: set[str]) -> dict[str, tuple]:
    """The ``inputs:`` of a template: ``{placeholder: the values it takes}``.

    Raises:
        TemplateError: If it is not that, or names one the template has not.
    """
    if data is None:
        return {}
    if not isinstance(data, dict) or not all(
        isinstance(v, list) and v and all(isinstance(x, (str, int, float)) for x in v)
        for v in data.values()
    ):
        raise TemplateError("inputs: lists the values of each, such as n: [1, 2]")
    unknown = sorted(set(map(str, data)) - needed)
    if unknown:
        raise TemplateError(
            f"inputs: {unknown} is not in the template (it has "
            f"{sorted(needed) or 'no {placeholders}'})"
        )
    return {str(k): tuple(v) for k, v in data.items()}


def _check_local(data: Any) -> None:
    """Refuse an ``opt_targets:`` of a template that is not a list of named
    targets.

    Raises:
        TemplateError: If it is not.
    """
    if data is None:
        return
    if not isinstance(data, list) or not all(isinstance(e, dict) for e in data):
        raise TemplateError("opt_targets: a list of opt targets, as in opt_targets/")
    names = [e.get("name") for e in data]
    if not all(isinstance(n, str) and n.strip() for n in names):
        raise TemplateError("every opt target needs a name")
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        raise TemplateError(f"two opt targets of it are called {', '.join(twice)}")


def listed_inputs(
    ministudy_dir: Path, known: dict[str, dict], project_values: dict | None = None
) -> dict[str, dict]:
    """``{key: {"label", "values"}}`` of the inputs the templates list
    themselves (``inputs: {branch: [R1, R2]}``, of a template with one
    blank) that are not among those ``known``. A number none has is called
    as the others are (``R3``), else after its blank (``branch3``)."""
    listed: dict[str, str] = {}
    for path in sorted(Path(ministudy_dir).glob("*.yaml")):
        try:
            data = _read(path)
            literals = data.pop(INPUTS, None)
            data.pop(LOCAL, None)
            needed = placeholders_in(data) - set(project_values or {})
            inputs = _literals(literals, needed)
        except TemplateError:
            continue  # ``discover_templates`` says it
        if len(needed) == 1:
            (name,) = needed
            for value in inputs.get(name, ()):
                listed.setdefault(str(value), name)
    found: dict[str, dict] = {}
    # The names first: a number may be one of theirs.
    for value, blank in sorted(listed.items(), key=lambda item: item[0].isdigit()):
        if value.isdigit():
            numbers = [
                (item.get("values") or {}).get("n")
                for item in (*known.values(), *found.values())
            ]
            if int(value) in numbers:
                continue
            key = numbered(value, [*known, *found], blank)
        else:
            key = value
        if key not in known and key not in found and _SAFE.match(key):
            number = number_in(key)
            values = {} if number is None else {"n": number}
            found[key] = {"label": key, "values": values}
    return found


def local_targets(template: Template) -> list[dict]:
    """The template's own opt targets, as its file holds them."""
    return list(_read(template.ministudy_file).get(LOCAL) or [])


def filled_names(entries: list[dict], values: dict) -> dict[str, int]:
    """``{name: index}`` of the targets that can be filled in with
    ``values``, by the name they then have."""
    out: dict[str, int] = {}
    for i, entry in enumerate(entries):
        try:
            name = fill(entry.get("name"), values, {}, {}, expressions=False)
        except TemplateError:
            continue  # written for other template inputs
        out.setdefault(str(name), i)
    return out


def study_values(template: Template, project_values: dict | None = None) -> dict:
    """What a study's ``{placeholders}`` are filled in with."""
    values = {**(project_values or {}), **template.values}
    if template.subject:
        values["subject"] = template.subject
    return values


def _split_stem(stem: str, subjects: dict) -> tuple[str, str]:
    """``(subject, name)`` of a template without placeholders: the
    longest template input the file name starts with (``squid_kappa`` ->
    ``squid``, ``kappa``), else no subject."""
    for key in sorted(map(str, subjects), key=len, reverse=True):
        if stem.startswith(key + "_") and len(stem) > len(key) + 1:
            return key, stem[len(key) + 1 :]
    return "", stem


def read_inputs(data: Any) -> tuple[dict[str, dict], list[str]]:
    """``{key: {"label", "values"}}`` of a ``template_inputs.yaml``'s data, and
    one line per problem (what has one is left out). ``n`` is the number
    in the name unless the values set it."""
    if data is None:
        return {}, []
    if not isinstance(data, dict):
        return {}, ["must hold <name>: {label, values} entries"]
    found: dict[str, dict] = {}
    problems = []
    for key, item in data.items():
        key = str(key).strip()
        item = {} if item is None else item
        if isinstance(item, str):
            item = {"label": item}
        if not _SAFE.match(key):
            problems.append(f"{key!r}: use letters, digits, _ and - only")
            continue
        if not isinstance(item, dict) or set(item) - {"label", "values"}:
            problems.append(f"{key}: holds label and values, nothing else")
            continue
        values = item.get("values") or {}
        if not isinstance(values, dict):
            problems.append(f"{key}: values must be <name>: <value> pairs")
            continue
        number = number_in(key)
        if number is not None:
            values = {"n": number, **values}
        bad = [
            f"{name}"
            for name, value in values.items()
            if not str(name).isidentifier()
            or name == "subject"
            or isinstance(value, bool)
            or not isinstance(value, (str, int, float))
        ]
        if bad:
            problems.append(
                f"{key}: {', '.join(bad)}: a value is a name (letters, digits, _; "
                "not 'subject', which is its own name) and a text or number"
            )
            continue
        label = str(item.get("label") or "").strip()
        found[key] = {"label": label or key, "values": dict(values)}
    return found, problems


def load_inputs(path: Path) -> tuple[dict[str, dict], list[str]]:
    """``read_inputs`` of a file; its name is in each problem."""
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        return {}, [f"{path.name}: {exc}"]
    found, problems = read_inputs(data)
    return found, [f"{path.name}: {p}" for p in problems]


def dump_inputs(subjects: dict[str, dict]) -> str:
    """The text of a ``template_inputs.yaml``: just what it is, for one whose
    only value is the number in its name."""
    data: dict[str, Any] = {}
    for key, item in subjects.items():
        label = item.get("label") or key
        values = dict(item.get("values") or {})
        if "n" in values and values["n"] == number_in(key):
            del values["n"]
        data[key] = {"label": label, "values": values} if values else label
    return dump_yaml(data, _INPUTS_HEADER) if data else _commented()


def _commented() -> str:
    return "".join(f"# {line}\n" for line in _INPUTS_HEADER.splitlines())


def component_names(template: Template, project_values: dict | None = None) -> set:
    """Every Qiskit component a template names, filled in for its
    template input (its capacitance studies' too); nothing is built."""
    values = {**(project_values or {}), **template.values, "subject": template.subject}
    names: set[str] = set()

    def look(value):
        if isinstance(value, dict):
            for key, inner in value.items():
                if key == "qiskit_component_names" and isinstance(inner, list):
                    names.update(str(x) for x in inner)
                else:
                    look(inner)
        elif isinstance(value, list):
            for inner in value:
                look(inner)

    data = _read(template.ministudy_file)
    data.pop(LOCAL, None)
    look(fill(data, values, {}, {}, expressions=False))
    return names


def load_targets(targets_dir: Path) -> tuple[list[dict], list[str]]:
    """The project's opt-target entries, in file order, and one line per
    problem: a file that cannot be read, an entry without a ``name``, a
    name used twice in the project.

    An entry with a problem is left out, so the rest stay usable.
    """
    entries, problems = [], []
    seen: dict[str, str] = {}
    for path in target_files(targets_dir):
        where = (
            path.name
            if path.parent != Path(targets_dir)
            else f"{path.parent.name}/{path.name}"
        )
        try:
            data = _read(path)
        except TemplateError as exc:
            problems.append(str(exc))
            continue
        listed = data.get("targets")
        if not isinstance(listed, list):
            problems.append(f"{where}: needs a targets: list")
            continue
        for n, entry in enumerate(listed, 1):
            if not isinstance(entry, dict):
                problems.append(f"{where}: target {n} is not a mapping")
                continue
            name = entry.get("name")
            if not isinstance(name, str) or not name.strip():
                problems.append(f"{where}: target {n} needs a name:")
                continue
            if name in seen:
                problems.append(
                    f"{where}: target name {name!r} is also used in "
                    f"{seen[name]}; names are unique in the project"
                )
                continue
            seen[name] = where
            entries.append(entry)
    return entries, problems


def fill(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    value: Any,
    values: dict,
    p: dict,
    v: dict,
    where: str = "",
    expressions: bool = True,
) -> Any:
    """Fill placeholders and (``expressions``) expressions, all the way
    down. Without, an ``=`` string keeps its expression, placeholders
    filled.

    Raises:
        MissingValue: For a placeholder ``values`` does not set.
        TemplateError: For a bad expression.
    """
    if isinstance(value, dict):
        return {
            k: fill(x, values, p, v, f"{where}.{k}", expressions)
            for k, x in value.items()
        }
    if isinstance(value, list):
        return [
            fill(x, values, p, v, f"{where}[{i}]", expressions)
            for i, x in enumerate(value)
        ]
    if not isinstance(value, str):
        return value
    text = _placeholders(value, values, where)
    if text.startswith("=") and expressions:
        return _evaluate(text, p, v, where)
    return text


def evaluate(value: Any, p: dict, v: dict, where: str = "") -> Any:
    """Fill in the ``=`` expressions of a study's data, all the way down
    (nothing else changes).

    Raises:
        TemplateError: For a bad expression.
    """
    if isinstance(value, dict):
        return {k: evaluate(x, p, v, f"{where}.{k}") for k, x in value.items()}
    if isinstance(value, list):
        return [evaluate(x, p, v, f"{where}[{i}]") for i, x in enumerate(value)]
    if isinstance(value, str) and value.startswith("="):
        return _evaluate(value, p, v, where)
    return value


def has_expressions(value: Any) -> bool:
    """Whether a study's data holds an ``=`` expression anywhere."""
    if isinstance(value, dict):
        return any(has_expressions(x) for x in value.values())
    if isinstance(value, list):
        return any(has_expressions(x) for x in value)
    return isinstance(value, str) and value.startswith("=")


def put_back(data: Any, template: Any, keys: bool = False) -> Any:
    """``data`` (a study as written from its rebuilt object) with the
    template's ``=`` expressions where the template had them: the queued
    file keeps them, to be filled in at start. With ``keys`` its
    ``{placeholders}`` too."""
    if isinstance(template, str) and (
        template.startswith("=") or (keys and placeholders_in(template))
    ):
        return template
    if isinstance(data, dict) and isinstance(template, dict):
        return {
            k: put_back(x, template[k], keys) if k in template else x
            for k, x in data.items()
        }
    if isinstance(data, list) and isinstance(template, list):
        # An item switched off (``active: false``) is not in the rebuilt
        # object: it stays where the template has it, as it is, and the
        # others pair up in order.
        if sum(1 for t in template if is_active(t)) != len(data):
            return data
        rebuilt = iter(data)
        return [
            put_back(next(rebuilt), t, keys) if is_active(t) else t for t in template
        ]
    return data


def _evaluate(text: str, p: dict, v: dict, where: str) -> Any:
    try:
        return Expression(text[1:])(p, value_numbers(v))
    except (ExpressionError, ArithmeticError, ValueError) as exc:
        raise TemplateError(f"{where}: {text!r}: {exc}") from exc


_WITH_UNIT = re.compile(
    r"^\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*([A-Za-z]*)\s*$"
)


def split_unit(value: Any) -> tuple[float, str] | None:
    """``"400um"`` -> ``(400.0, "um")``, ``5`` -> ``(5.0, "")``; None for
    what is not a number with an optional unit."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value), ""
    match = _WITH_UNIT.match(str(value))
    if not match:
        return None
    return float(match.group(1)), match.group(2)


def value_numbers(v: dict) -> dict:
    """Design variables as numbers, their units dropped, as QDO hands
    them to ``prop_to``: ``"400um"`` is ``400.0``. A value that is not a
    number with a unit stays as it is (and an expression reading it is
    refused).

    Units are dropped, not converted: ``v['a'] + v['b']`` with ``a`` in
    um and ``b`` in mm adds the bare numbers, exactly as a ``prop_to``
    in QDO would. Keep the variables an expression combines in one unit.
    """
    out = {}
    for key, value in (v or {}).items():
        split = split_unit(value)
        out[key] = split[0] if split else value
    return out


def _placeholders(text: str, values: dict, where: str) -> str:
    try:
        names = [f for _, f, _, _ in string.Formatter().parse(text) if f]
    except ValueError as exc:
        raise TemplateError(f"{where}: {text!r}: {exc}") from exc
    if not names:
        return text
    missing = sorted(set(names) - set(values))
    if missing:
        raise MissingValue(
            f"{where}: {text!r} uses {missing}, which is not set (set: "
            f"{sorted(values)})"
        )
    return text.format(**values)


def render(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    template: Template,
    targets: list[dict],
    p: dict,
    v: dict,
    project_values=None,
    keep_expressions: bool = False,
) -> tuple[dict, list]:
    """The ministudy data for one template input, and every opt target that
    can be filled in with its values (which of them fit the study's modes
    is the backend's to say): the template's own, then the project's that
    none of those has the name of.

    Args:
        targets: The project's entries (``load_targets``).
        project_values: Named values the project supplies to every
            template (``QDOProject.template_values``); a template input's own
            values, then ``{subject}``, take precedence.
        keep_expressions: Leave the ministudy's ``=`` expressions in
            (filled in at start); the targets' are filled in.

    Raises:
        TemplateError: If the ministudy cannot be read or filled, or a
            target's expression fails.
    """
    values = study_values(template, project_values)
    data = _read(template.ministudy_file)
    data.pop(INPUTS, None)
    # Its own come first: the first target that chases a parameter or
    # tunes a variable has it (``study_targets``).
    filled = [
        fill(entry, values, p, v, f"its own target {entry.get('name')}")
        for entry in data.pop(LOCAL, None) or []
    ]
    own = {entry["name"] for entry in filled}
    ministudy = fill(
        data,
        values,
        p,
        v,
        "ministudy",
        expressions=not keep_expressions,
    )
    for entry in targets:
        try:
            entry = fill(entry, values, p, v, f"target {entry.get('name')}")
        except MissingValue:
            continue  # written for other template inputs
        if entry.get("name") not in own:
            filled.append(entry)
    return ministudy, filled


def _read(path: Path) -> dict:
    """A template file's mapping; the error names the file."""
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise TemplateError(
            f"{path.parent.name}/{path.name}: {exc} (a {{placeholder}} "
            f"inside [...] or {{...}} needs quotes)"
        ) from exc
    if not isinstance(data, dict):
        raise TemplateError(f"{path.parent.name}/{path.name}: not a mapping")
    return data


_SAFE = re.compile(r"^[A-Za-z0-9_\-]+$")


def check_name(name: str) -> None:
    """Refuse a template name that is not a plain file stem.

    Raises:
        TemplateError: For anything but letters, digits, ``_`` and ``-``.
    """
    if not _SAFE.match(name or ""):
        raise TemplateError(f"{name!r}: use letters, digits, _ and - only")


def write_ministudy(
    ministudy_dir: Path, name: str, ministudy: dict, overwrite: bool = False
) -> Path:
    """Write a study's MiniStudy as ``ministudies/<name>.yaml``.

    The template is for one template input, names as they are; turn it into a
    family by putting ``{placeholders}`` where the names differ.

    Args:
        overwrite: Replace an existing file (a script that writes a
            project's templates again); else one is refused.

    Raises:
        TemplateError: For a bad name, or a file that already exists.
    """
    check_name(name)
    path = Path(ministudy_dir) / f"{name}.yaml"
    if path.exists() and not overwrite:
        raise TemplateError(f"{path.name} already exists; pick another name")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dump_yaml(ministudy, _MINISTUDY_HEADER), encoding="utf-8")
    return path


def write_targets(targets_dir: Path, name: str, entries: list) -> Path:
    """Write named opt targets as ``opt_targets/<name>.yaml``.

    Raises:
        TemplateError: For a bad name, a file that exists, an entry
            without a name, or a name the project already uses.
    """
    check_name(name)
    path = Path(targets_dir) / f"{name}.yaml"
    if path.exists():
        raise TemplateError(f"{path.name} already exists; pick another name")
    taken = {e["name"] for e in load_targets(targets_dir)[0]}
    names = [e.get("name") for e in entries if isinstance(e, dict)]
    if len(names) != len(entries) or not all(isinstance(n, str) and n for n in names):
        raise TemplateError("every opt target needs a name")
    twice = sorted(
        {n for n in names if isinstance(n, str) and (names.count(n) > 1 or n in taken)}
    )
    if twice:
        raise TemplateError(
            f"opt target name(s) {twice} are already used in the project; "
            f"names are unique"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dump_yaml({"targets": entries}, _TARGETS_HEADER), encoding="utf-8")
    return path
