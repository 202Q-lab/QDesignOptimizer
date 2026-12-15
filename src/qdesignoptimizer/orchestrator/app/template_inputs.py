"""Template inputs: template + input = study.

The project's list of them in the editor pane, which templates each
fits, and the choice of one when a study is made from a template.
"""

from __future__ import annotations

import re
from typing import Any

import yaml
from dash import dcc, html

from ..engine.backend import number_in, numbered, outside, values_for

HIDDEN = {"display": "none"}


def values_text(key: str, values: dict) -> str:
    """A template input's values as typed (``a: 1, b: 2``), without the ``n``
    its name already gives."""
    shown = {k: v for k, v in values.items() if (k, v) != ("n", number_in(key))}
    if not shown:
        return ""
    text = yaml.safe_dump(
        shown,
        default_flow_style=True,
        sort_keys=False,
        width=10**6,
        allow_unicode=True,
    )
    return text.strip()[1:-1]


def values_from(key: str, text: str | None) -> dict:
    """The values a template input has: the number in its name, and those typed.

    Raises:
        ValueError: If the text is not ``name: value`` pairs.
    """
    try:
        typed = yaml.safe_load("{" + (text or "").strip() + "}") or {}
    except yaml.YAMLError:
        typed = None
    if not isinstance(typed, dict) or None in typed.values():
        raise ValueError(f"{key or 'a new one'}: write the values as a: 1, b: 2")
    number = number_in(key)
    return {**({} if number is None else {"n": number}), **typed}


def lacks(blanks, values: dict) -> list[str]:
    """What a template needs that a template input's values do not set."""
    return [b for b in blanks if b != "subject" and b not in values]


def templates_of(tasks: list[dict]) -> list[dict]:
    """The study templates behind the catalog's studies: one that is
    filled in for a template input once (``key``: its first study's), with its
    ``studies``; any other as it is."""
    out: dict[str, dict] = {}
    for task in tasks:
        name = task.get("template") or ""
        item = out.setdefault(
            f"template {name}" if name else task["key"],
            {
                "key": task["key"],
                "template": name,
                "label": name.replace("_", " ") if name else task["label"],
                "blanks": task.get("blanks") or [],
                "inputs": task.get("inputs") or {},
                "studies": [],
            },
        )
        item["studies"].append(task)
    return list(out.values())


def template_name(snap: dict, key: str) -> str:
    """What the template with study ``key`` is called: ``resonator_kappa``
    for one filled in for a template input, else the study's key."""
    for item in (snap or {}).get("catalog") or []:
        if item["kind"] == "task" and item["key"] == key:
            return item.get("template") or key
    return key


def named(blanks, own: dict) -> str:
    """The one input of a template that a template input's name gives: ``n``,
    ``subject`` or one of the template's own (``branch``); "" for a template
    that asks for several, or for one its template input sets (``own``)."""
    if set(blanks) <= {"n", "subject"}:
        return "subject" if "subject" in blanks else "n"
    return blanks[0] if len(blanks) == 1 and blanks[0] not in own else ""


def key_of(typed: str, keys: list[str]) -> str:
    """The name of a template input written as just its number: with the letters
    the others start with (``R3``), when they all start with the same."""
    return numbered(typed, keys) if typed.isdigit() else typed


def key_from(inputs: dict[str, str]) -> str:
    """A name for the template input with these inputs: ``a1_b2``."""
    text = "_".join(f"{name}{value}" for name, value in inputs.items())
    return re.sub(r"[^A-Za-z0-9_\-]", "_", text)


def form_row(label: str, children: Any, **more) -> Any:
    """One row of the new-study form: what it is, then its field."""
    return html.Div(
        [html.Label(label), html.Div(children)], className="qs-nrow", **more
    )


def pick(
    name: str,
    options: list,
    value=None,
    placeholder: str = "None",
    write: bool = True,
) -> Any:
    """A field to pick from a list or, with ``write``, put something new in
    (``_write_pick`` offers what is typed as one more option)."""
    return html.Div(
        [
            dcc.Dropdown(
                id={"type": "newpick", "name": name},
                options=options,
                value=value,
                placeholder=placeholder,
            ),
            dcc.Store(
                id={"type": "newpick-known", "name": name},
                data={"options": options, "write": write},
            ),
        ],
        className="qs-pick",
    )


def option(shown: str, subject: str, label: str = "", why: str = "", new=False) -> dict:
    """The option for a template input, as the value ``shown`` it gives the
    input: ``1  (R1: Resonator 1)``; greyed out, with why, when it does not
    fit."""
    about = [label] if label and label != subject else []
    if shown != subject:
        about = [": ".join([subject, *about])]
    if new:
        about = [f"new: {about[0]}" if about else "new"]
    text = f"{shown}  ({about[0]})" if about else shown
    return {
        "value": subject,
        "label": f"{text} -- does not fit: {why}" if why else text,
        "disabled": bool(why),
    }


def input_fields(choices: dict | None, pick_first: bool = False) -> Any:
    """A field for each of the template's inputs, with its key; greyed out
    for a template that has none."""
    if choices is None:
        return dcc.Dropdown(
            disabled=True,
            placeholder="pick a template first" if pick_first else "None",
        )
    fields = [
        html.Div(
            [
                html.Span(["Key ", html.Code(item["key"])]),
                pick(
                    f"input:{item['name']}",
                    item["options"],
                    item["value"],
                    "select or write" if item["write"] else "select",
                    item["write"],
                ),
            ],
            className="qs-named",
            title=(
                f"fills in {{{item['key']}}} of the template"
                + ("" if item["write"] else "; the template lists its values (inputs)")
            ),
        )
        for item in choices["inputs"]
    ]
    return [*fields, html.Div(choices["note"], className="qs-small")]


def fits_cell(
    row: dict, templates: list[dict], misfits: dict | None, saved: dict, editable: bool
) -> Any:
    """The templates a template input fits (a row of the editor, saved or not):
    struck through where the design lacks the components."""
    key = (row.get("name") or "").strip()
    try:
        values = (
            values_from(key, row.get("values"))
            if editable
            # Kept in code: with just the values given there.
            else (saved.get(key) or {}).get("values") or {}
        )
    except ValueError as exc:
        return html.Span(str(exc), style={"color": "#b71c1c"})
    if not key:
        return ""
    # What the design lacks is known of the template inputs as saved.
    same = (saved.get(key) or {}).get("values") == values
    out: list[Any] = []
    for template in templates:
        inputs = template.get("inputs") or {}
        filled = values_for(template["blanks"], inputs, key, values)
        missing = lacks(template["blanks"], filled) or outside(inputs, key, filled)
        why = (misfits or {}).get(f"{key}.{template['template']}") if same else ""
        if missing:
            continue
        out.append(
            html.Span(
                template["template"],
                className="qs-tag qs-tag-type",
                title=why or "fits",
                style=(
                    {"textDecoration": "line-through", "opacity": 0.6} if why else {}
                ),
            )
        )
        out.append(" ")
    return out or html.Span("none", className="qs-muted")


def rows_table(rows: list[dict], editable: bool) -> Any:
    """The template inputs as rows of fields."""

    def field(n, name, value, placeholder, width):
        return html.Td(
            dcc.Input(
                id={"type": "subj", "field": name, "index": n},
                value=value,
                placeholder=placeholder,
                className="qs-input",
                disabled=not editable,
                debounce=True,
            ),
            style={"width": width},
        )

    body = []
    for n, row in enumerate(rows):
        number = number_in(row.get("name") or "")
        body.append(
            html.Tr(
                [
                    field(n, "name", row.get("name", ""), "Q3", "16%"),
                    field(
                        n,
                        "label",
                        row.get("label", ""),
                        "what it is, in words",
                        "32%",
                    ),
                    field(
                        n,
                        "values",
                        row.get("values", ""),
                        "a: 1, b: 2" if number is None else f"n: {number}",
                        "18%",
                    ),
                    html.Td(id={"type": "subjfits", "index": n}),
                    html.Td(
                        html.Button(
                            "✕",
                            id={"type": "subjdel", "index": n},
                            className="qs-icon",
                            title="take it out of the list (nothing of the chip "
                            "or of finished studies is removed; one that a "
                            "template lists stays)",
                            n_clicks=0,
                        )
                        if editable
                        else None
                    ),
                ]
            )
        )
    head = html.Tr(
        [
            html.Th("Name", title="the studies' names start with it: Q1.resonator"),
            html.Th("What it is"),
            html.Th(
                "Values",
                title="for a template with several {blanks}, such as the coupler "
                "between qubits 1 and 2: a: 1, b: 2. Empty for most: the name, or "
                "the number in it, is what is filled in",
            ),
            html.Th(
                "Templates it fits",
                title="each makes a study of it. Struck through: the design has "
                "no such components (hover)",
            ),
            html.Th(""),
        ]
    )
    return html.Table(
        className="qs-table", children=[html.Thead(head), html.Tbody(body)]
    )


def view(data: dict) -> Any:
    """The project's template inputs, all in one list, in the editor pane."""
    editable = data["editable"]
    return html.Div(
        [
            html.H3("Template inputs", className="qs-h"),
            html.Div(
                "Template + input = study (R1.frequency). An input fills in the "
                "{blank} of a template, which lists the ones it takes.",
                className="qs-small",
            ),
            html.Div(
                (
                    "Those the templates list are here by themselves. What each "
                    f"is, and any other, is kept in {data['file']}."
                    if editable
                    else "These are in the project's code (subjects in its "
                    "orchestrator.py): edit them there. To edit them here, move them "
                    "to a template_inputs.yaml in the project folder."
                ),
                className="qs-small qs-muted",
            ),
            html.Div(
                id="subj-rows",
                children=rows_table(data["rows"], editable),
                style={"margin": "8px 0"},
            ),
            html.Div(
                className="qs-bar",
                style={} if editable else HIDDEN,
                children=[
                    html.Button("+ Add", id="btn-subj-add", className="qs-btn"),
                    html.Button(
                        "Save",
                        id="btn-subj-save",
                        className="qs-btn qs-btn-primary",
                        title="studies already queued keep the values they were "
                        "made with",
                    ),
                ],
            ),
            dcc.Store(id="subj-meta", data=data),
            # What the design lacks, once it is built (``_misfits``).
            dcc.Loading(dcc.Store(id="subj-misfits"), type="dot"),
        ]
    )


def rows_from(values, ids) -> list[dict]:
    """The rows of the editor, from its fields."""
    rows: dict[int, dict] = {}
    for value, i in zip(values or [], ids or []):
        rows.setdefault(i["index"], {})[i["field"]] = value or ""
    return [rows[n] for n in sorted(rows)]
