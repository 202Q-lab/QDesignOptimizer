"""Save what is edited on a study template's page, the keys kept.

The MiniStudy goes to the template's file (``ministudies/``), with the
values each of its keys takes and the opt targets that are its own
(local); an opt target of the project to the file that has it
(``opt_targets/``), so for every template that takes it, or, when that is
not wanted, as a local copy to the template's. All of it is saved together:
only what was changed is written (``engine/yaml_edit.py``), and nothing at
all when a file was changed meanwhile, or a study that could be made before
could not be made any more or would not run (``qdo_template_check``).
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
from .qdo_template_check import refuse_not_ready
from .qdo_templates import (
    INPUTS,
    LOCAL,
    Template,
    TemplateError,
    _check_local,
    _read,
    check_name,
    discover_templates,
    evaluate,
    filled_names,
    local_targets,
    placeholders_in,
    render,
    study_values,
    target_files,
    write_targets,
)


def version(paths: list[Path]) -> str:
    """What the files hold, to tell whether they were changed meanwhile."""
    digest = hashlib.sha1(usedforsecurity=False)
    for path in paths:
        digest.update(str(path.name).encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def edit_data(
    backend, template: Template, ministudy: dict, taken: list[dict], local: int
) -> dict:
    """What the page's forms edit: the MiniStudy with every argument in it
    and the values of its keys as text; the opt targets its studies take,
    as the files have them, the first ``local`` of them the template's
    own."""
    raw = _read(template.ministudy_file)
    inputs = raw.pop(INPUTS, None) or {}
    raw.pop(LOCAL, None)
    blanks = sorted(placeholders_in(raw) - set(backend.template_values()))
    return {
        "ministudy": {
            INPUTS: {b: ", ".join(map(str, inputs.get(b) or ())) for b in blanks},
            **ministudy,
        },
        "targets": {"targets": taken},
        "names": [str(e.get("name")) for e in taken],
        "local": [str(e.get("name")) for e in taken[:local]],
        "versions": {
            "ministudy": version([template.ministudy_file]),
            "targets": version(target_files(backend.opt_targets_dir)),
        },
    }


def save(
    backend, template: Template, edited: dict[str, dict], keep: list[str]
) -> tuple[list[str], str]:
    """Write what was edited on a template's page: all of it or nothing.

    Args:
        edited: The parts that were (``ministudy``, ``targets``), each with
            its data as ``new``, as it ``was`` shown and its ``version``.
            The targets also with the name each had (``ids``; "" for a new
            one, None for a new one of the template's own), the ``names`` of
            those shown, which of them are the template's own (``local``), the
            ``template``'s version, and ``where`` what was done to the
            project's goes: ``project``, or ``local`` for copies in the
            template.
        keep: Studies that must still exist: the ones waiting to run.

    Returns:
        The files written and the key of a study the template makes now.

    Raises:
        TemplateError: When it cannot be saved; nothing is written.
    """
    path = template.ministudy_file
    before = backend.templates()
    templates, entries = before, backend.project_targets()
    texts: dict[Path, str] = {}
    extra: list[dict] = []
    key = template.key
    with tempfile.TemporaryDirectory() as tmp:
        local, shared = _sides(edited.get("targets"))
        if "ministudy" in edited or local is not None:
            text = _template_text(backend, path, edited, local)
            if text != _text(path):
                texts[path] = text
                made = _made_of(backend, path, text, Path(tmp), keep)
                key = key if key in made else next(iter(made))
                templates = {
                    k: t for k, t in before.items() if t.ministudy_file != path
                } | made
        if shared is not None:
            changed, extra, entries = _targets_texts(backend, template, shared)
            texts.update(changed)
        if texts or extra:
            own = {k for k, t in before.items() if t.ministudy_file == path}
            sides = (before, backend.project_targets()), (templates, entries)
            _refuse_broken(backend, own, *sides)
            refuse_not_ready(backend, path, *sides)
        if path in texts:
            _refuse_unused(
                backend,
                [t for t in before.values() if t.ministudy_file == path],
                list(made.values()),
                entries,
            )
    written = _write(texts, backend.opt_targets_dir, path.stem, extra)
    backend.forget_templates()
    return written, key


def _write(texts: dict[Path, str], folder: Path, stem: str, extra: list) -> list[str]:
    """Write the files' texts, and ``extra`` targets as a file of their own:
    all of them, or on an error (one is open elsewhere) none. Returns their
    names."""
    before = {file: _text(file) for file in texts}
    more = folder / f"{stem}.yaml"
    if extra and more.exists():
        raise TemplateError(_MEANWHILE.format(f"{folder.name}/"))
    done: list[Path] = []
    try:
        for file, text in texts.items():
            st.write_text(file, text)
            done.append(file)
        if extra:
            write_targets(folder, stem, extra)
    except (OSError, TemplateError) as exc:
        stuck = []
        for file in done:
            try:
                st.write_text(file, before[file])
            except OSError:
                stuck.append(file.name)
        if extra:
            more.unlink(missing_ok=True)
        raise TemplateError(
            f"{exc}; "
            + (
                f"{', '.join(stuck)} could not be put back: look at it"
                if stuck
                else "no file was changed"
            )
        ) from exc
    return [file.name for file in texts] + ([more.name] if extra else [])


def _text(path: Path) -> str:
    return path.read_bytes().decode("utf-8")


# -- the MiniStudy ---------------------------------------------------------


def _template_text(backend, path: Path, edited: dict, local: list[dict] | None) -> str:
    """The template's file with its MiniStudy as edited, and its own opt
    targets (``local``, None for as they are). What is still as it was shown
    is left as the file has it (an argument at its default is not
    written)."""
    study = edited.get("ministudy")
    if (
        version([path])
        != (study or edited["targets"])["version" if study else "template"]
    ):
        raise TemplateError(_MEANWHILE.format(path.name))
    raw = _read(path)
    inputs, own = raw.pop(INPUTS, None), raw.pop(LOCAL, None)
    if study:
        given, had = dict(study["new"]), dict(study["was"])
        typed, before = given.pop(INPUTS, None) or {}, had.pop(INPUTS, None) or {}
        raw = slim(given, had, raw)
        needed = placeholders_in(raw) - set(backend.template_values())
        if typed != before or set(typed) != needed:
            inputs = _inputs(typed, needed, inputs or {})
    if local is not None:
        own = local
        _check_local(own)
    data = {**({INPUTS: inputs} if inputs else {}), **raw}
    return rewrite(_text(path), {**data, LOCAL: own} if own else data)


def _made_of(
    backend, path: Path, text: str, folder: Path, keep: list[str]
) -> dict[str, Template]:
    """The studies the template makes with ``text`` in its file, tried out
    in ``folder``; refused when it makes none, or no more one to ``keep``."""
    folder = folder / path.parent.name
    folder.mkdir()
    for other in path.parent.glob("*.yaml"):
        (folder / other.name).write_bytes(other.read_bytes())
    (folder / path.name).write_bytes(text.encode("utf-8"))
    subjects = {k: v["values"] for k, v in backend.subjects(folder).items()}
    found, problems = discover_templates(folder, subjects, backend.template_values())
    where = f"{path.parent.name}/{path.name}: "
    for problem in problems:
        if problem.startswith(where):
            raise TemplateError(problem.removeprefix(where))
    gone = sorted((set(keep) & set(backend.templates())) - {t.key for t in found})
    if gone:
        raise TemplateError(
            f"studies of {', '.join(gone)} are waiting to run and would no "
            "longer be known: run or remove them first"
        )
    return {t.key: t for t in found if t.ministudy_file.name == path.name}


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


def _sides(edited: dict | None) -> tuple[list[dict] | None, dict | None]:
    """Edited opt targets as the template's own and the project's, each
    None where nothing changes. Kept local: one of the project's that was
    changed is a copy in the template; one removed, or whose copy has
    another name, is also there under its own, switched off."""
    if edited is None:
        return None, None
    names, own = edited["names"], set(edited["local"])
    was = dict(zip(names, edited["was"]["targets"]))
    here, shared, ids = [], [], []
    unnamed = {n for n in names if n not in edited["ids"]}
    keep = edited.get("where") == "local"
    for name, entry in zip(edited["ids"], edited["new"]["targets"]):
        if name is None or name in own:
            here.append(entry)
        elif keep and not (name and same(entry, was[name])):
            here.append(entry)
            if name and entry.get("name") != name:
                unnamed.add(name)
        else:
            shared.append(entry)
            ids.append(name)
    others = [n for n in names if n not in own]
    if keep:
        unnamed -= {e.get("name") for e in here}
        here += [{**was[n], qf.ACTIVE: False} for n in others if n in unnamed]
    local = None if same(here, [was[n] for n in names if n in own]) else here
    if keep or (ids == others and same(shared, [was[n] for n in others])):
        return local, None
    if edited.get("where") != "project":
        raise TemplateError(
            "say whether the project's opt targets change, or copies in the template"
        )
    return local, {
        "new": {"targets": shared},
        "ids": ids,
        "names": others,
        "version": edited["version"],
    }


def _targets_texts(
    backend, template: Template, edited: dict
) -> tuple[dict[Path, str], list[dict], list[dict]]:
    """The project's files of opt targets that change, with their text; the
    targets that need a file of their own (``<template>.yaml``); and all of
    the project's targets as they are then."""
    new, ids, names = edited["new"]["targets"], edited["ids"], edited["names"]
    folder = backend.opt_targets_dir
    files = target_files(folder)
    if version(files) != edited["version"]:
        raise TemplateError(_MEANWHILE.format(f"{folder.name}/"))
    now = dict(zip(ids, new))
    held = {path: _read(path) for path in files}
    texts: dict[Path, dict] = {}
    for path, data in held.items():
        entries = data.get("targets") or []
        here = [str(e.get("name")) if isinstance(e, dict) else "" for e in entries]
        out = []
        for name, entry in zip(here, entries):
            if name not in names:
                out.append(entry)
            elif name in now:
                out.append(now[name])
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
    if extra:
        stem = template.ministudy_file.stem
        check_name(stem)
        path = folder / f"{stem}.yaml"
        if path in texts:
            texts[path]["targets"] = [*texts[path]["targets"], *extra]
            extra = []
    changed: dict[Path, str] = {}
    for path, data in texts.items():
        before = _text(path)
        after = rewrite(before, data)
        if after != before:
            changed[path] = after
    return changed, extra, entries


def _has(data: dict, name: str) -> bool:
    return any(
        isinstance(e, dict) and e.get("name") == name for e in data.get("targets") or []
    )


def _check_names(entries: list) -> None:
    names: list[Any] = [e.get("name") for e in entries if isinstance(e, dict)]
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


def _refuse_broken(backend, own: set[str], before: tuple, after: tuple) -> None:
    """Refuse an edit after which a study could not be made that could be
    before. Each side: ``(templates, the project's opt targets)``; ``own``:
    the edited template's studies before."""
    broken = _broken(backend, *after)
    if broken:
        already = _broken(backend, *before)
        # Of a template that made none, mending one thing at a time is not
        # refused.
        mending = bool(own & set(already))
        for key, why in broken.items():
            if key not in already and not (mending and key not in before[0]):
                raise TemplateError(f"{key} could not be made: {why}")


def _broken(backend, templates: dict[str, Template], entries: list) -> dict[str, str]:
    """``{study: why}`` for each that cannot be made of its template."""
    out = {}
    for key, template in templates.items():
        try:
            _made(backend, template, entries, None, {})
        except Exception as exc:  # noqa: BLE001 -- why it cannot
            out[key] = str(exc)
    return out


def _made(
    backend, template: Template, entries: list, names: set | None, reasons: dict
) -> tuple[dict[str, dict], set[str]]:
    """A study of the template, made but for its files: the opt targets
    that can be filled in for it by name, and the names of those it
    takes."""
    from .qdo import study_targets

    p, v = dict(backend.project.parameter_targets()), backend.store_values()
    data, candidates = render(
        template, entries, p, v, backend.template_values(), keep_expressions=True
    )
    built = qf.load_object(evaluate(data, p, v, "ministudy"))
    qf.to_file_data(built)
    taken = study_targets(
        built, candidates, p, names, task=template.key, reasons=reasons
    )
    return {str(e.get("name")): e for e in candidates}, {
        str(e.get("name")) for e in taken
    }


def _refuse_unused(
    backend, before: list[Template], after: list[Template], entries: list
) -> None:
    """Refuse an edit after which an opt target of the template's own is in
    none of its studies: the project's of its name is not either, so they
    would tune nothing."""
    unused = _unused(backend, after, entries)
    if unused:
        already = _unused(backend, before, backend.project_targets())
        for name, why in unused.items():
            if name not in already:
                raise TemplateError(
                    f"no study of the template would take its own opt target {name}: "
                    f"{why}"
                )


def _unused(backend, studies: list[Template], entries: list) -> dict[str, str]:
    """``{name: why}`` of the template's own opt targets that none of its
    studies takes; {} when a study cannot be made, so it is not known."""
    from .qdo import why_left_out

    names = backend.design_component_names()
    used: set[str] = set()
    out: dict[str, str] = {}
    for study in studies:
        local = local_targets(study)
        reasons: dict[str, str] = {}
        try:
            candidates, taken = _made(backend, study, entries, names, reasons)
        except Exception:  # noqa: BLE001 -- _refuse_broken's to say
            return {}
        values = study_values(study, backend.template_values())
        for name, i in filled_names(local, values).items():
            shown = str(local[i].get("name"))
            if name in taken:
                used.add(shown)
            else:
                out.setdefault(shown, why_left_out(candidates[name], reasons))
    return {name: why for name, why in out.items() if name not in used}
