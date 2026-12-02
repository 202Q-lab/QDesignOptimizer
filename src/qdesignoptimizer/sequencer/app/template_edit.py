"""A study template's page in Edit mode: its MiniStudy and its opt targets
as forms with the keys in them (``res_{branch}``).

Unlike a study's, nothing here is written before Save: the files are used
by every study made from them, so a target added and not filled in yet
stays on the page (a draft, in ``details-orig``'s ``tpl``) until it is a
target. Field and button ids are a study's file's (``form_layout``), so
the unsaved-edits check and the pickers are the same.
"""

from __future__ import annotations

import json

from dash import html

from . import forms
from .form_layout import _input_value, _section
from .queue_state import Bridge, GuiError

#: The panes edited, by the part of the template they are.
PARTS = {"ministudy": "MiniStudy", "targets": "Opt targets"}
INPUTS = "inputs"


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
    out[PARTS["targets"]].update(names=names, ids=names)
    return out


def _sections(label: str, draft: dict) -> list[forms.Section]:
    data = json.loads(draft["draft"])
    inputs = data.pop(INPUTS, None)
    lists = [forms.unkey(k) for k in draft["addable"]]
    out = [forms.build(data, label, lists=lists)]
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
    """A pane's forms and its Save button."""
    return [
        *(
            _section(
                part, label, True, addable=draft["addable"], picks=draft["choices"]
            )
            for part in _sections(label, draft)
        ),
        html.Div(
            className="qs-bar",
            children=html.Button(
                f"Save {label}",
                id={"type": "file-save", "name": label},
                className="qs-btn qs-btn-primary",
                n_clicks=0,
            ),
        ),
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
                ids.insert(path[1] + 1, "")
                copied = data["targets"][path[1] + 1]
                copied["name"] = f"{copied.get('name') or ''}_copy"
            elif own and trig["op"] == "remove":
                del ids[path[1]]
    except (forms.FormError, KeyError, IndexError, TypeError) as exc:
        raise GuiError(f"not changed: {exc}") from exc
    out = {**draft, "draft": json.dumps(data)}
    return {**out, "ids": ids} if targets else out


def save(bridge: Bridge, key: str, draft: dict, edits: dict) -> tuple[str, str]:
    """Write a pane's draft, the form's edits in it, to the project's
    files. Returns what was written and the template's key now."""
    try:
        data = forms.apply(json.loads(draft["draft"]), edits, keyed=True)
    except forms.FormError as exc:
        raise GuiError(f"not saved: {exc}") from exc
    return bridge.save_template_page(
        key,
        draft["part"],
        {
            "new": data,
            "was": json.loads(draft["was"]),
            **{k: draft[k] for k in ("version", "ids", "names") if k in draft},
        },
    )
