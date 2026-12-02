"""What a study template holds, for its page in the GUI, the keys kept.

The same parts a study has, before anything is filled in: the MiniStudy
(``res_{branch}``), the opt targets its studies take, and the parameter
targets and design variables those use, with the value of each for every
subsystem the template fits. Nothing is written.
"""

from __future__ import annotations

import re
from typing import Any

from . import qdo_files as qf
from .qdo_template_edit import edit_data
from .qdo_templates import (
    INPUTS,
    Template,
    TemplateError,
    _read,
    evaluate,
    fill,
    placeholders_in,
    put_back,
    render,
)

_USED = re.compile(r"""\b([pv])\[\s*(['"])(.+?)\2\s*\]""")
_NAME = re.compile(r"[A-Za-z_]\w*")


def template_page(
    backend, key: str, names: set | None = None, design=None
) -> dict[str, Any] | None:
    """The content of the template that makes study ``key``; None when
    there is no such template.

    Args:
        names: The components of the built design, None when not known.
        design: The built design, for the design variables its components
            use.

    Returns:
        ``ministudy`` and ``targets`` (the data of the two files, keys
        kept), ``problem`` (why a study cannot be made of it now), ``notes``
        (``[(target, why it is off)]``), ``studies`` (one column each:
        ``{"study", "inputs"}``), and ``parameters`` and ``variables``
        (``[{"name", "use", "names", "values"}]``, the last two one per
        study; a value of None is not set). ``edit``: what its forms edit
        (``qdo_template_edit.edit_data``) and ``choices``, what some of
        their fields can be picked from.
    """
    templates = backend.templates()
    template = templates.get(key)
    if template is None:
        return None
    misfits = backend.misfits()
    same = [
        t
        for t in templates.values()
        if t.blanks and t.ministudy_file == template.ministudy_file
    ] or [template]
    same = [t for t in same if t.key not in misfits] or same
    return _Page(backend, template, same, names, design).content()


class _Page:
    """One template, filled in for each of its studies."""

    def __init__(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self, backend, template: Template, studies: list[Template], names, design
    ):
        self.backend = backend
        self.names, self.design = names, design
        self.template = template
        self.studies = studies
        self.base = backend.template_values()
        self.p = dict(backend.project.parameter_targets())
        self.v = backend.store_values()
        self.raw = _read(template.ministudy_file)
        self.raw.pop(INPUTS, None)
        self.problem = ""
        #: The project's entry (its index) -> the studies that have it on.
        self.on: dict[int, set[str]] = {}
        #: Why a target is off or left out -> the studies it is so in.
        self.notes: dict[tuple[str, str], list[str]] = {}

    def values(self, study: Template) -> dict:
        out = {**self.base, **study.values}
        if study.subject:
            out["subject"] = study.subject
        return out

    def content(self) -> dict[str, Any]:
        from .qdo import MINISTUDY, TARGETS

        ministudy = self._ministudy()
        entries = self._targets()
        rows = _Rows()
        self._of_targets(rows, [e for e in entries if qf.is_active(e)])
        self._of_text(rows, ministudy, "in", "the MiniStudy")
        self._of_components(rows)
        return {
            "ministudy": ministudy,
            "targets": {"targets": entries},
            "problem": self.problem,
            "notes": [
                (
                    name,
                    (
                        why
                        if len(where) == len(self.studies)
                        else f"{why} (in {', '.join(where)})"
                    ),
                )
                for (name, why), where in sorted(self.notes.items())
            ],
            "studies": [
                {
                    "study": s.key,
                    "inputs": {b: self.values(s).get(b, "") for b in s.blanks},
                }
                for s in self.studies
            ],
            "edit": {
                **edit_data(
                    self.backend,
                    self.template,
                    ministudy,
                    [self.backend.project_targets()[i] for i in sorted(self.on)],
                ),
                "choices": {"ministudy": self._choices(ministudy), "targets": {}},
                "files": {"ministudy": MINISTUDY, "targets": TARGETS},
                "addable": {
                    "ministudy": self.backend.item_choices(MINISTUDY),
                    "targets": self.backend.item_choices(TARGETS),
                },
            },
            "parameters": rows.of("p", self.p),
            "variables": rows.of("v", self.v),
        }

    # -- the two files ---------------------------------------------------

    def _ministudy(self) -> dict:
        """The template's MiniStudy with every argument in it, as a study's
        file has it (those it leaves out at QDO's defaults), and the
        studies' targets noted. As the file has it when it does not make a
        study now."""
        full = None
        entries = self.backend.project_targets()
        for study in self.studies:
            try:
                data, candidates = render(
                    study, entries, self.p, self.v, self.base, keep_expressions=True
                )
                built = qf.load_object(evaluate(data, self.p, self.v, "ministudy"))
                if full is None:
                    full = put_back(qf.to_file_data(built), self.raw, keys=True)
                self._note(study, entries, built, candidates)
            except Exception as exc:  # noqa: BLE001 -- shown on the page
                self.problem = self.problem or f"{study.key}: {exc}"
        return full if full is not None else self.raw

    def _note(self, study, entries, built, candidates) -> None:
        from .qdo import study_targets

        reasons: dict[str, str] = {}
        taken = study_targets(
            built, candidates, self.p, self.names, task=study.key, reasons=reasons
        )
        values = self.values(study)
        index: dict[str, int] = {}
        for i, entry in enumerate(entries):
            try:
                index[str(fill(entry.get("name"), values, {}, {}))] = i
            except TemplateError:
                continue  # written for other subsystems
        for entry in taken:
            on = self.on.setdefault(index[str(entry.get("name"))], set())
            if qf.is_active(entry):
                on.add(study.key)
        for name, why in reasons.items():
            if name in index:
                shown = self._plain(entries[index[name]].get("name"))
                self.notes.setdefault((str(shown), why), []).append(study.key)

    def _plain(self, value: Any) -> Any:
        """As the project wrote it; filled in for a template without
        keys, which is of one subsystem."""
        if self.template.blanks:
            return value
        return fill(value, self.values(self.template), {}, {}, expressions=False)

    def _targets(self) -> list[dict]:
        """The project's entries the studies take, a helper's written out
        as the target it makes; off when it is in every study."""
        out = []
        entries = self.backend.project_targets()
        for i in sorted(self.on):
            entry = dict(self._plain(entries[i]))
            if not self.on[i]:
                entry[qf.ACTIVE] = False
            out.append(qf.flatten(entry) or entry)
        return out

    # -- the values they use ---------------------------------------------

    def _of_targets(self, rows: _Rows, entries: list[dict]) -> None:
        from .qdo import _target_parameter

        for entry in entries:
            name = str(entry.get("name") or "")
            try:
                built = qf.entry_targets(entry)
            except Exception:  # noqa: BLE001 -- the study's own check says why
                built = []
            for target in built:
                if parameter := _target_parameter(target):
                    self._row(rows, "p", parameter, "chased by", name)
                if variable := getattr(target, "design_var", None):
                    self._row(rows, "v", str(variable), "tuned by", name)
            self._of_text(rows, entry, "in the formula of", name)

    def _of_text(self, rows: _Rows, data: Any, use: str, whose: str) -> None:
        """The values named in a file: ``p[...]`` and ``v[...]``, and a
        design variable by its name alone (a junction's ``Lj_variable``)."""
        for text in _strings(data):
            for kind, _, name in _USED.findall(text):
                self._row(rows, kind, name, use, whose)
            if any(n in self.v for n in self._filled(text)):
                self._row(rows, "v", text, use, whose)

    def _row(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self, rows: _Rows, kind: str, name: str, use: str, whose: str
    ) -> None:
        rows.add(kind, name, self._filled(name), use, whose)

    def _filled(self, text: str) -> list[str]:
        out = []
        for study in self.studies:
            try:
                out.append(fill(text, self.values(study), {}, {}, expressions=False))
            except TemplateError:
                out.append("")
        return out

    def _of_components(self, rows: _Rows) -> None:
        """The design variables in the options of the components it draws."""
        components = getattr(self.design, "components", None)
        if components is None:
            return
        for component in dict.fromkeys(_components(self.raw)):
            found: dict[tuple, list[str]] = {}
            for i, name in enumerate(self._filled(component)):
                try:
                    options = getattr(components[name], "options", None) or {}
                except Exception:  # noqa: BLE001 -- not in this design
                    continue
                for path, text in _leaves(options):
                    for j, word in enumerate(_NAME.findall(text)):
                        if word in self.v:
                            names = found.setdefault(
                                path + (j,), [""] * len(self.studies)
                            )
                            names[i] = word
            for names in found.values():
                rows.add("v", self._key_name(names), names, "shapes", component)

    def _key_name(self, names: list[str]) -> str:
        """The studies' names for one thing as one name, keys kept:
        ``width_{branch}`` for ``width_1`` and ``width_2``."""
        known = [(n, self.values(s)) for n, s in zip(names, self.studies) if n]
        first, values = known[0]
        if len(known) > 1 and all(n == first for n, _ in known):
            return first
        text = self._with_keys(first, values)
        if placeholders_in(text) and all(text.format(**v) == n for n, v in known):
            return text
        return " / ".join(dict.fromkeys(n for n, _ in known))

    def _with_keys(self, text: str, values: dict) -> str:
        """A name with each key in place of the value it has in it."""
        for blank in sorted(
            self.template.blanks, key=lambda b: -len(str(values.get(b, "")))
        ):
            value = str(values.get(blank, ""))
            if value:
                digits = (r"(?<!\d)", r"(?!\d)") if value.isdigit() else ("", "")
                text = re.sub(
                    digits[0] + re.escape(value) + digits[1] + r"(?![^{]*\})",
                    lambda _, b=blank: "{" + b + "}",
                    text,
                )
        return text

    # -- what the fields can be picked from ----------------------------

    def _choices(self, ministudy: dict) -> dict[tuple, dict]:
        """The project's modes and the design's components, those every
        study has one of by key first (``resonator_{branch}``), by the
        path of each field that takes them."""
        from .qdo import MINISTUDY

        out = {
            path: {**choice, "options": self._keyed(choice["options"])}
            for path, choice in self.backend.field_choices(MINISTUDY, ministudy).items()
        }
        if self.names:
            components = {
                "options": self._keyed(
                    [{"value": n, "label": n} for n in sorted(self.names)]
                ),
                "multi": True,
                "what": "component",
            }
            args = ministudy.get("args") or {}
            chained = args.get("capacitance_matrix_studies") or []
            paths = [("args",)] + [
                ("args", "capacitance_matrix_studies", i, "args")
                for i in range(len(chained))
            ]
            for path in paths:
                out[(*path, "qiskit_component_names")] = components
        return out

    def _keyed(self, options: list[dict]) -> list[dict]:
        known = {o["value"] for o in options}
        keyed = []
        values = self.values(self.studies[0])
        for option in options:
            text = self._with_keys(option["value"], values)
            if text != option["value"] and set(self._filled(text)) <= known:
                keyed.append({"value": text, "label": text})
        return keyed + options


class _Rows:
    """The parameters and design variables used, each once, with every
    use of it."""

    def __init__(self):
        self.rows: dict[tuple, dict] = {}

    def add(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self, kind: str, name: str, names: list[str], use: str, whose: str
    ) -> None:
        row = self.rows.setdefault((kind, *names), {"name": name, "use": {}})
        if whose in row["use"].get("tuned by", []):
            return  # a target's formula has the variable it tunes
        of = row["use"].setdefault(use, [])
        if whose not in of:
            of.append(whose)

    def of(self, kind: str, values: dict) -> list[dict]:
        return [
            {
                "name": row["name"],
                "use": "; ".join(
                    f"{use} {', '.join(of)}" for use, of in row["use"].items()
                ),
                "names": list(names),
                "values": [values.get(n) for n in names],
            }
            for (k, *names), row in self.rows.items()
            if k == kind
        ]


def _strings(value: Any) -> list[str]:
    return [text for _, text in _leaves(value)]


def _leaves(value: Any, path: tuple = ()) -> list[tuple[tuple, str]]:
    """Every string in ``value``, all the way down, with where it is."""
    if isinstance(value, dict):
        items = list(value.items())
    elif isinstance(value, (list, tuple)):
        items = list(enumerate(value))
    else:
        return [(path, value)] if isinstance(value, str) else []
    return [leaf for k, x in items for leaf in _leaves(x, path + (k,))]


def _components(value: Any) -> list[str]:
    """The Qiskit components a MiniStudy names, its chained studies' too."""
    if isinstance(value, dict):
        out = []
        for key, inner in value.items():
            if key == "qiskit_component_names" and isinstance(inner, list):
                out += [str(x) for x in inner]
            else:
                out += _components(inner)
        return out
    if isinstance(value, list):
        return [name for inner in value for name in _components(inner)]
    return []
