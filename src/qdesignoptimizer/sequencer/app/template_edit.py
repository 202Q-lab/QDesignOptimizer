"""A study template's page in Edit mode: its MiniStudy and its opt targets
as forms with the keys in them (``res_{branch}``).

Unlike a study's, nothing here is written before Save template, which saves
both: the files are used by every study made from them, so a target added
and not filled in yet stays on the page (a draft, in ``details-orig``'s
``tpl``) until it is a target. Field and button ids are a study's file's
(``form_layout``), so the unsaved-edits check and the pickers are the same.
"""

from __future__ import annotations

import json

from dash import html

from ..engine.yaml_edit import same
from . import forms
from .form_layout import _input_value, _section, mark_origins, used_by
from .queue_state import Bridge, GuiError

#: The panes edited, by the part of the template they are.
PARTS = {"ministudy": "MiniStudy", "targets": "Opt targets"}
INPUTS = "inputs"
#: Whose a copy of a local target is (``ids`` has None for it).
NEW_LOCAL = {"local": True, "flag": ""}


def drafts(page: dict) -> dict[str, dict]:
    """What Edit starts from, by pane: the data as it is (``was``) and as
    edited (``draft``), as JSON, and what Save needs to place it."""
    edit = page["edit"]
    out = {}
    for part, label in PARTS.items():
        text = json.dumps(edit[part])
        out[label] = {
            "part": part,
            "was": text,
            "draft": text,
            "version": edit["versions"][part],
            "file": edit["files"][part],
            "addable": {forms.key(p): c for p, c in edit["addable"][part].items()},
            "choices": {forms.key(p): c for p, c in edit["choices"][part].items()},
        }
    names = list(edit["names"])
    out[PARTS["targets"]].update(
        names=names,
        ids=names,
        local=list(edit["local"]),
        origins=dict(zip(names, page["origins"])),
        template=edit["versions"]["ministudy"],
    )
    return out


def _sections(label: str, draft: dict) -> list[forms.Section]:
    data = json.loads(draft["draft"])
    inputs = data.pop(INPUTS, None)
    lists = [forms.unkey(k) for k in draft["addable"]]
    out = [forms.build(data, label, lists=lists)]
    if draft["part"] == "targets":
        mark_origins(
            out[0],
            [NEW_LOCAL if n is None else draft["origins"].get(n) for n in draft["ids"]],
        )
    if inputs:
        keys = forms.Section((INPUTS,), "Template input")
        keys.note = (
            "the values each key takes, as in R1, R2 (or 1, 2): only those make a "
            "study. Empty: any"
        )
        keys.fields = [
            forms.Field((INPUTS, name), name, "text", text)
            for name, text in inputs.items()
        ]
        out.insert(0, keys)
    return out


def form(label: str, draft: dict) -> list:
    """A pane's forms."""
    return [
        _section(part, label, True, addable=draft["addable"], picks=draft["choices"])
        for part in _sections(label, draft)
    ]


def values(label: str, draft: dict) -> dict:
    """Every input's value as ``form`` draws it (``form_layout.form_values``)."""
    return {
        f"{label}|ff|{forms.key(item.path)}": _input_value(item)
        for part in _sections(label, draft)
        for item in forms.fields_of(part)
    }


def all_values(kept: dict[str, dict]) -> dict:
    """``values`` of every pane."""
    return {
        k: v for label, draft in kept.items() for k, v in values(label, draft).items()
    }


def unsaved(orig: dict | None) -> list[str]:
    """The panes with an item added, removed or switched and not saved."""
    kept = (orig or {}).get("tpl") or {}
    return [label for label, draft in kept.items() if draft["draft"] != draft["was"]]


def change(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    bridge: Bridge, key: str, draft: dict, trig: dict, choice: str, edits: dict
) -> dict:
    """The draft with the form's edits in it and an item added, or
    duplicated, switched or removed."""
    ids = list(draft.get("ids") or [])
    try:
        data = forms.apply(json.loads(draft["draft"]), edits, keyed=True)
        path = list(forms.unkey(trig["path"]))
        targets = draft["part"] == "targets"
        if trig["type"] == "fadd":
            item = bridge.template_item(key, draft["file"], choice)
            if targets:
                item = {"name": "", **item}
                ids.append("")
            else:
                parent = forms.get(data, path[:-1])
                parent.setdefault(path[-1], [])
            data = forms.add_item(data, path, item)
        else:
            data = forms.operate(data, tuple(path), trig["op"])
            own = targets and len(path) == 2
            if own and trig["op"] == "duplicate":
                copy_of = ids[path[1]]
                here = copy_of is None or copy_of in draft["local"]
                ids.insert(path[1] + 1, None if here else "")
                copied = data["targets"][path[1] + 1]
                copied["name"] = f"{copied.get('name') or ''}_copy"
            elif own and trig["op"] == "remove":
                del ids[path[1]]
    except (forms.FormError, KeyError, IndexError, TypeError) as exc:
        raise GuiError(f"not changed: {exc}") from exc
    out = {**draft, "draft": json.dumps(data)}
    return {**out, "ids": ids} if targets else out


def _edited(kept: dict[str, dict], typed: dict[str, dict]) -> dict[str, dict]:
    """The parts that were edited (``typed``: each form's edits, by pane),
    as the backend saves them."""
    edited = {}
    for label, draft in kept.items():
        was = json.loads(draft["was"])
        try:
            data = forms.apply(
                json.loads(draft["draft"]), typed.get(label) or {}, keyed=True
            )
        except forms.FormError as exc:
            raise GuiError(f"not saved: {label}: {exc}") from exc
        if not same(data, was) or draft.get("ids") != draft.get("names"):
            edited[draft["part"]] = {
                "new": data,
                "was": was,
                **{
                    k: draft[k]
                    for k in ("version", "ids", "names", "local", "template")
                    if k in draft
                },
            }
    return edited


def shared_changes(kept: dict[str, dict], typed: dict[str, dict]) -> list[str]:
    """What was done to the project's opt targets, a line for each: what
    Save asks about first."""
    targets = _edited(kept, typed).get("targets")
    if targets is None:
        return []
    names, local = targets["names"], targets["local"]
    origins = kept[PARTS["targets"]]["origins"]
    was = dict(zip(names, targets["was"]["targets"]))
    out = []
    for name, entry in zip(targets["ids"], targets["new"]["targets"]):
        if name is None:
            continue  # a copy of a local one
        if not name:
            out.append(f"{entry.get('name') or 'one without a name'}: new")
        elif name not in local and not same(entry, was[name]):
            out.append(f"{name}: changed. {used_by(origins[name])}.")
    out += [
        f"{name}: removed. {used_by(origins[name])}."
        for name in names
        if name not in local and name not in targets["ids"]
    ]
    return out


def question(lines: list[str], again: bool = False) -> list:
    """Asked before an opt target of the project is saved (``lines``,
    ``shared_changes``): change that, or keep it in this template.
    ``again``: there were more edits since it was last asked."""
    new = [x for x in lines if x.endswith(": new")]
    only_new = len(new) == len(lines)

    def button(name, text, title, look=""):
        return html.Button(
            text,
            id={"type": "file-save", "name": name},
            className=f"qs-btn {look}".strip(),
            title=title,
            n_clicks=0,
        )

    return [
        html.Div(
            className="qs-warning",
            children=[
                html.B(
                    "Nothing is saved yet: "
                    + (
                        "you edited more opt targets since you were asked"
                        if again
                        else (
                            "are these opt targets for the whole project?"
                            if only_new
                            else "this would change opt targets of the project"
                        )
                    )
                ),
                html.Ul([html.Li(x) for x in lines], style={"margin": "4px 0"}),
                html.Div(
                    "In the project's, every template with their modes takes them; "
                    "or keep them local to this template."
                    if only_new
                    else "Change them for the whole project, or only here? A local "
                    "copy is kept in this template and used in place of the "
                    "project's; the other templates stay as they are."
                ),
                html.Div(
                    className="qs-bar",
                    children=[
                        button(
                            "local",
                            (
                                "Keep local to this template"
                                if only_new
                                else "Make local copies in this template"
                            ),
                            "save the template, these targets in its own file",
                            "qs-btn-primary",
                        ),
                        button(
                            "project",
                            (
                                "Add to the project's opt targets"
                                if only_new
                                else "Change the project's opt targets"
                            ),
                            "save the template, and these targets in opt_targets/, "
                            "for every template that takes them",
                            "qs-btn-danger",
                        ),
                        button("back", "Go on editing", "save nothing yet"),
                    ],
                ),
            ],
        )
    ]


def save(
    bridge: Bridge,
    key: str,
    kept: dict[str, dict],
    typed: dict[str, dict],
    where: str = "",
) -> tuple[str, str]:
    """Write every pane's draft, its form's edits (``typed``, by pane) in
    it, to the project's files: all of them or none. ``where``: whether what
    was done to the project's opt targets is for the ``project`` or
    ``local``, copies in the template. Returns what was written and the
    template's key now."""
    edited = _edited(kept, typed)
    if "targets" in edited:
        edited["targets"]["where"] = where
    return bridge.save_template_page(key, edited) if edited else ("", key)
