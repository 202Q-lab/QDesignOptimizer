"""Whether the studies a template makes would run, as a study's Validate
says it: what Save template checks before it writes anything.

An edit is refused for what it breaks, not for what was wrong before it: a
template with two mistakes can be mended one at a time.
"""

from __future__ import annotations

import re
import tempfile
from pathlib import Path
from typing import Any

import yaml

from ..engine.job import Job
from . import qdo_files as qf
from .qdo_templates import (
    Template,
    TemplateError,
    evaluate,
    filled_names,
    local_targets,
    placeholders_in,
    render,
    study_values,
)

#: The templates, by study, and the project's opt targets.
Side = tuple[dict[str, Template], list[dict]]
_SHOWN = 3


def study_problems(backend, task: str, files: dict[str, str]) -> list[str]:
    """Everything that would stop a study made now with these files, as
    ``check_folder`` says it. Its deep check is made also when the first has
    found something, so that mending the one brings up nothing new."""
    from .qdo import MINISTUDY, TARGETS

    with tempfile.TemporaryDirectory() as tmp:
        for name, text in files.items():
            (Path(tmp) / name).write_text(text, "utf-8")
        job = Job(
            id=task,
            task=task,
            subject=task.split(".", 1)[0] if "." in task else "",
            settings=backend.default_settings(task),
        )
        found = backend.check_folder(Path(tmp), job, False)
        found = found + backend.deep_problems(Path(tmp))
    names = _target_names(files[TARGETS])

    def plain(text: str) -> str:
        text = re.sub(
            rf"^{re.escape(TARGETS)} target (\d+)",
            lambda m: f"opt target {names[int(m[1]) - 1]}",
            text,
        )
        return text.removeprefix(f"{MINISTUDY}: ")

    return list(dict.fromkeys(plain(x) for x in found))


def _target_names(text: str) -> list[str]:
    return [str(e.get("name")) for e in yaml.safe_load(text)["targets"] or []]


def listed(problems: list[str]) -> str:
    """The first few of them."""
    more = len(problems) - _SHOWN
    return "; ".join(problems[:_SHOWN]) + (f"; and {more} more" if more > 0 else "")


def refuse_not_ready(backend, edited: Path, before: Side, after: Side) -> None:
    """Refuse an edit that gives a study something to stop it, or after
    which no study would take an opt target of the project's.

    Args:
        edited: The file of the template whose page it is.
        before: As it is now.
        after: As it would be.

    Raises:
        TemplateError: Naming the study and why.
    """
    was, now = _Studies(backend, *before), _Studies(backend, *after)
    shared = before[1] != after[1]
    own = [k for k, t in after[0].items() if t.ministudy_file.name == edited.name]
    had = [k for k, t in before[0].items() if t.ministudy_file.name == edited.name]
    fitting = any(now.fits(k) for k in own)
    for key in after[0] if shared else own:
        if now.made(key) is None or now.data(key) == was.data(key):
            continue
        there = key in before[0]
        # One for a template input the design does not have is not offered; it
        # only counts when there is no other, or it was there before.
        if not now.fits(key) and not (there and was.fits(key)):
            if fitting or key not in own:
                continue
        found = now.problems(key)
        if found and there:
            if was.made(key) is None:
                continue  # it could not even be made
            found = [x for x in found if x not in was.problems(key)]
        elif found and any(was.made(k) is None or was.problems(k) for k in had):
            continue
        if found:
            raise TemplateError(f"{key} would not run: {listed(found)}")
    if own and not fitting and any(was.fits(k) for k in had):
        raise TemplateError(f"no study of it would be left: {now.lacks(own[0])}")
    if shared:
        _refuse_untaken(now, own, before[1], after[1])


def _refuse_untaken(
    studies: _Studies, own: list[str], before: list[dict], after: list[dict]
) -> None:
    """Refuse a new or changed target of the project's that no study there
    is would take: with its resonator misspelt, nothing is tuned by it."""
    changed = [i for i, e in enumerate(after) if e not in before]
    if not changed or not any(studies.made(k) for k in own):
        return
    taken = {i for key in studies.templates for i in studies.takes(key)}
    for i in changed:
        if i not in taken:
            raise TemplateError(
                f"no study of the project would take the opt target "
                f"{after[i].get('name')}: {studies.why_not(own, i)}"
            )


class _Studies:
    """The studies that templates and the project's targets make, each made
    and checked once, when it is asked about."""

    def __init__(self, backend, templates: dict[str, Template], entries: list[dict]):
        self.backend = backend
        self.templates, self.entries = templates, entries
        self._components = backend.design_component_names()
        self._made: dict[str, dict[str, str] | None] = {}
        self._problems: dict[str, list[str]] = {}

    def made(self, key: str) -> dict[str, str] | None:
        """Its files; None when it is not there or cannot be made."""
        if key not in self._made:
            self._made[key] = None
            if key in self.templates:
                try:
                    self._made[key], _ = self.backend.files_of(
                        key, self.templates[key], self.entries
                    )
                except Exception:  # noqa: BLE001 -- told by _refuse_broken
                    pass
        return self._made[key]

    def data(self, key: str) -> Any:
        """What its files hold: not their comments, which say when."""
        files = self.made(key)
        return files and {name: yaml.safe_load(x) for name, x in files.items()}

    def fits(self, key: str) -> bool:
        """Whether the design has its components, as far as is known."""
        return not self.lacks(key)

    def lacks(self, key: str) -> str:
        """The components of it that the design does not have."""
        if self._components is None:
            return ""
        return self.backend.lacking(self.templates[key], self._components)

    def problems(self, key: str) -> list[str]:
        """What would stop it, of one that can be made."""
        if key not in self._problems:
            self._problems[key] = study_problems(
                self.backend, key, self.made(key) or {}
            )
        return self._problems[key]

    def _names(self, key: str) -> dict[str, int]:
        """The project's targets that can be filled in for it, but for
        those its template has one of its own in place of."""
        template = self.templates[key]
        values = study_values(template, self.backend.template_values())
        own = filled_names(local_targets(template), values)
        found = filled_names(self.entries, values)
        return {name: i for name, i in found.items() if name not in own}

    def takes(self, key: str) -> set[int]:
        """The project's targets it takes, on or off."""
        from .qdo import TARGETS

        files = self.made(key)
        if files is None:
            return set()
        names = self._names(key)
        return {names[n] for n in _target_names(files[TARGETS]) if n in names}

    def why_not(self, own: list[str], i: int) -> str:
        """Why the template's studies do not take a target of the
        project's."""
        from .qdo import study_targets, why_left_out

        p, v = self.backend.project.parameter_targets(), self.backend.store_values()
        base = self.backend.template_values()
        for key in own:
            if self.made(key) is None:
                continue
            data, candidates = render(
                self.templates[key], self.entries, p, v, base, keep_expressions=True
            )
            names = self._names(key)
            for entry in candidates:
                if names.get(str(entry.get("name"))) == i:
                    reasons: dict[str, str] = {}
                    study_targets(
                        qf.load_object(evaluate(data, p, v, "ministudy")),
                        candidates,
                        p,
                        self._components,
                        task=key,
                        reasons=reasons,
                    )
                    return why_left_out(entry, reasons)
        keys = placeholders_in(self.entries[i])
        for key in own:
            keys = keys - set(study_values(self.templates[key], base)) or keys
        return f"they have no value for {', '.join(f'{{{k}}}' for k in sorted(keys))}"
