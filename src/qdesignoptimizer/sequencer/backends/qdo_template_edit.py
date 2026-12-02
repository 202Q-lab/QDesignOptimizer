"""Save what is edited on a study template's page, the keys kept.

The MiniStudy goes to the template's file (``ministudies/``), with the
values each of its keys takes; an opt target to the file of the project's
opt targets that has it (``opt_targets/``), so for every template that
takes it. Only what was changed is written (``engine/yaml_edit.py``), and
nothing when the file was changed meanwhile or a study that could be made
before could not be made any more.
"""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path
from typing import Any

from ..engine import state as st
from ..engine.job import numbers
from ..engine.yaml_edit import rewrite, same
from . import qdo_files as qf
from .qdo_templates import (
    INPUTS,
    Template,
    TemplateError,
    _read,
    check_name,
    discover_templates,
    evaluate,
    placeholders_in,
    render,
    target_files,
    write_targets,
)


def version(paths: list[Path]) -> str:
    """What the files hold, to tell whether they were changed meanwhile."""
    digest = hashlib.sha1(usedforsecurity=False)
    for path in paths:
        digest.update(str(path.name).encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def edit_data(backend, template: Template, ministudy: dict, taken: list[dict]) -> dict:
    """What the page's forms edit: the MiniStudy with every argument in it
    and the values of its keys as text; the opt targets its studies take,
    as the project's files have them."""
    raw = _read(template.ministudy_file)
    inputs = raw.pop(INPUTS, None) or {}
    blanks = sorted(placeholders_in(raw) - set(backend.template_values()))
    return {
        "ministudy": {
            INPUTS: {b: ", ".join(map(str, inputs.get(b) or ())) for b in blanks},
            **ministudy,
        },
        "targets": {"targets": taken},
        "names": [str(e.get("name")) for e in taken],
        "versions": {
            "ministudy": version([template.ministudy_file]),
            "targets": version(target_files(backend.opt_targets_dir)),
        },
    }


# -- the MiniStudy ---------------------------------------------------------


def save_ministudy(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    backend, template: Template, new: dict, was: dict, seen: str, keep: list[str]
) -> tuple[str, str]:
    """Write an edited MiniStudy into its template file.

    Args:
        new: ``edit_data``'s ``ministudy``, edited.
        was: The same as it was shown: what is still so is left as the
            file has it (an argument at its default is not written).
        seen: Its ``versions`` entry.
        keep: Studies that must still exist: the ones waiting to run.

    Returns:
        The file's name ("" when nothing changed) and the key of a study
        the template makes now.

    Raises:
        TemplateError: When it cannot be saved; nothing is written.
    """
    path = template.ministudy_file
    text = path.read_bytes().decode("utf-8")
    if version([path]) != seen:
        raise TemplateError(_MEANWHILE.format(path.name))
    raw = _read(path)
    given, had = dict(new), dict(was)
    typed, typed_before = given.pop(INPUTS, None) or {}, had.pop(INPUTS, None) or {}
    inputs = raw.pop(INPUTS, None)
    study = slim(given, had, raw)
    needed = placeholders_in(study) - set(backend.template_values())
    if typed != typed_before or set(typed) != needed:
        inputs = _inputs(typed, needed, inputs or {})
    data = {INPUTS: inputs, **study} if inputs else study
    out = rewrite(text, data)
    if out == text:
        return "", template.key
    subjects = {k: v["values"] for k, v in backend.subjects().items()}
    before = backend.templates()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / path.parent.name
        folder.mkdir()
        for other in path.parent.glob("*.yaml"):
            (folder / other.name).write_bytes(other.read_bytes())
        (folder / path.name).write_bytes(out.encode("utf-8"))
        found, problems = discover_templates(
            folder, subjects, backend.template_values()
        )
        where = f"{path.parent.name}/{path.name}: "
        for problem in problems:
            if problem.startswith(where):
                raise TemplateError(problem.removeprefix(where))
        gone = sorted((set(keep) & set(before)) - {t.key for t in found})
        if gone:
            raise TemplateError(
                f"studies of {', '.join(gone)} are waiting to run and would no "
                "longer be known: run or remove them first"
            )
        made = {t.key: t for t in found if t.ministudy_file.name == path.name}
        _refuse_broken(
            backend,
            (
                {k: t for k, t in before.items() if t.ministudy_file == path},
                backend.project_targets(),
            ),
            (made, backend.project_targets()),
        )
    st.write_text(path, out)
    backend.forget_templates()
    return path.name, template.key if template.key in made else next(iter(made))


def slim(new: Any, was: Any, raw: Any) -> Any:
    """An edited MiniStudy as its file should have it: ``raw`` where it is
    as it ``was`` shown, and no argument the file left out unless it was
    changed."""
    if same(new, was):
        return raw
    if isinstance(new, dict) and isinstance(was, dict) and isinstance(raw, dict):
        return {
            key: (
                slim(new[key], was[key], raw[key])
                if key in raw and key in was
                else new[key]
            )
            for key in [
                *(k for k in raw if k in new),
                *(k for k in new if k not in raw),
            ]
            if key in raw or key not in was or not same(new[key], was[key])
        }
    if (
        isinstance(new, list)
        and isinstance(was, list)
        and isinstance(raw, list)
        and len(was) == len(raw)
        and any(isinstance(x, dict) for x in raw)
    ):
        return [_item(x, i, was, raw, len(new)) for i, x in enumerate(new)]
    return new


def _item(new: Any, index: int, was: list, raw: list, count: int) -> Any:
    """A chained study: the one it is (or is a copy of), else the one at
    its place."""
    for shown, kept in zip(was, raw):
        if same(new, shown):
            return kept
    if count == len(was):
        return slim(new, was[index], raw[index])
    return new


def _inputs(typed: dict, needed: set[str], had: dict) -> dict:
    """The ``inputs`` as typed (``R1, R2``; empty for any value). A key
    that was renamed in the MiniStudy keeps its values."""
    typed = dict(typed)
    gone, new = sorted(set(typed) - needed), sorted(needed - set(typed))
    if len(gone) == len(new) == 1:
        typed[new[0]] = typed.pop(gone[0])
    out = {}
    for key in [*(k for k in had if k in typed), *(k for k in typed if k not in had)]:
        text = str(typed[key] or "").strip().removeprefix("[").removesuffix("]")
        values = [v.strip().strip("'\"") for v in text.split(",")]
        if key in needed and any(values):
            out[key] = [numbers(v) for v in values if v]
    return out


# -- the opt targets -------------------------------------------------------


def save_targets(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    backend,
    template: Template,
    new: list[dict],
    ids: list[str],
    names: list[str],
    seen: str,
) -> list[str]:
    """Write edited opt targets into the project's files.

    Args:
        new: The targets as edited.
        ids: The name each had ("" for one that is new).
        names: The names of those shown: one not in ``ids`` is removed.
        seen: Their ``versions`` entry.

    Returns:
        The files written.

    Raises:
        TemplateError: When they cannot be saved; nothing is written.
    """
    folder = backend.opt_targets_dir
    files = target_files(folder)
    if version(files) != seen:
        raise TemplateError(_MEANWHILE.format(f"{folder.name}/"))
    edited = dict(zip(ids, new))
    held = {path: _read(path) for path in files}
    texts = {}
    for path, data in held.items():
        entries = data.get("targets") or []
        here = [str(e.get("name")) if isinstance(e, dict) else "" for e in entries]
        out = []
        for name, entry in zip(here, entries):
            if name not in names:
                out.append(entry)
            elif name in edited:
                out.append(edited[name])
            # A new one goes after the one it was put after.
            if name and name in ids:
                for other, more in zip(
                    new[ids.index(name) + 1 :], ids[ids.index(name) + 1 :]
                ):
                    if more:
                        break
                    out.append(other)
        texts[path] = {**data, "targets": out}
    # New ones before the first: with it; with none at all, a file's own.
    first = next((i for i, n in enumerate(ids) if n), len(ids))
    extra = new[:first]
    home = next((p for p in files if ids[first:] and _has(held[p], ids[first])), None)
    if extra and home:
        listed = texts[home]["targets"]
        at = next(i for i, e in enumerate(listed) if e is new[first])
        listed[at:at] = extra
        extra = []
    entries = [e for data in texts.values() for e in data["targets"]] + extra
    _check_names(entries)
    _refuse_broken(
        backend,
        (backend.templates(), backend.project_targets()),
        (backend.templates(), entries),
    )
    written = []
    if extra:
        stem = template.ministudy_file.stem
        check_name(stem)
        path = folder / f"{stem}.yaml"
        if path in texts:
            texts[path]["targets"] = [*texts[path]["targets"], *extra]
        else:
            written.append(write_targets(folder, stem, extra).name)
    for path, data in texts.items():
        text = path.read_bytes().decode("utf-8")
        out = rewrite(text, data)
        if out != text:
            st.write_text(path, out)
            written.append(path.name)
    backend.forget_templates()
    return written


def _has(data: dict, name: str) -> bool:
    return any(
        isinstance(e, dict) and e.get("name") == name for e in data.get("targets") or []
    )


def _check_names(entries: list) -> None:
    names = [e.get("name") for e in entries if isinstance(e, dict)]
    if not all(isinstance(n, str) and n.strip() for n in names):
        raise TemplateError("every opt target needs a name")
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        raise TemplateError(
            f"two opt targets are called {', '.join(twice)}: names are unique in "
            "the project"
        )


# -- what would stop a study -----------------------------------------------


_MEANWHILE = (
    "{} was changed meanwhile: press Done editing, then Edit, to see it as it is "
    "now (copy your change first)"
)


def _refuse_broken(backend, before: tuple, after: tuple) -> None:
    """Refuse an edit after which a study could not be made that could be
    before. Each side: ``(templates, the project's opt targets)``."""
    broken = _broken(backend, *after)
    if broken:
        already = _broken(backend, *before)
        for key, why in broken.items():
            # Of a template that made none, mending one thing at a time is
            # not refused.
            if key not in already and not (already and key not in before[0]):
                raise TemplateError(f"{key} could not be made: {why}")


def _broken(backend, templates: dict[str, Template], entries: list) -> dict[str, str]:
    """``{study: why}`` for each that cannot be made of its template."""
    from .qdo import study_targets

    p, v = dict(backend.project.parameter_targets()), backend.store_values()
    base, out = backend.template_values(), {}
    for key, template in templates.items():
        try:
            data, candidates = render(
                template, entries, p, v, base, keep_expressions=True
            )
            built = qf.load_object(evaluate(data, p, v, "ministudy"))
            qf.to_file_data(built)
            study_targets(built, candidates, p, None, task=key)
        except Exception as exc:  # noqa: BLE001 -- why it cannot
            out[key] = str(exc)
    return out
