"""Fields of a study used in several forms: its analysis (a study's
settings, a study sequence's studies, a loop's next rounds), and what a
study of a sequence has of its own instead of what the sequence says for
every study.

Both are kept as the text or data their form saves: the fields write
into it, and what they cannot show is shown as that text.
"""

from __future__ import annotations

from typing import Any

import yaml
from dash import ALL, MATCH, Dash, Input, Output, State, dcc, html
from dash.exceptions import PreventUpdate

from ..engine.job import numbers
from .forms import unread, unreadable

#: The choice that leaves a setting to what the sequence says.
AS_ALL = ""
#: Where an analysis form is: its ids' prefix, and the box it writes into.
ANALYSIS_FORMS: dict[str, dict[str, Any]] = {
    "ajf": {"type": "jf", "name": "analysis"},
    "ale": {"type": "leset", "name": "analysis"},
    "asr": {"type": "seqrow", "field": "analysis", "index": MATCH},
}
HIDDEN = {"display": "none"}


# -- an analysis -----------------------------------------------------------------


def flow(value) -> str:
    """A mapping as one line (``function: ..., args: {...}``), "" for none."""
    if not value:
        return ""
    return yaml.safe_dump(
        value,
        default_flow_style=True,
        width=10**6,
        sort_keys=False,
        allow_unicode=True,
    ).strip()[1:-1]


def read(text: str) -> dict | None:
    """An analysis' text as ``{"function", "args"}``; None when the form
    cannot show it."""
    text = (text or "").strip()
    if not text:
        return {}
    try:
        value = yaml.safe_load(text if text.startswith("{") else "{" + text + "}")
    except yaml.YAMLError:
        return None
    if (
        not isinstance(value, dict)
        or set(value) - {"function", "args"}
        or not isinstance(value.get("function"), str)
        or not isinstance(value.get("args") or {}, dict)
    ):
        return None
    return {"function": value["function"], "args": dict(value.get("args") or {})}


def _arg_text(value, kind: str) -> str:
    if value is None:
        return ""
    if kind == "mapping" and isinstance(value, dict):
        return flow(value)
    if isinstance(value, str):
        return value
    return (
        yaml.safe_dump(
            value,
            default_flow_style=True,
            width=10**6,
            sort_keys=False,
            allow_unicode=True,
        )
        .split("\n...")[0]
        .strip()
    )


def _arg_value(text: str, kind: str):
    """An argument as typed, as its value.

    Raises:
        ValueError: When it does not read.
    """
    text = typed = text.strip()
    if kind in ("variable", "parameter"):
        return text
    if kind == "mapping" and not text.startswith("{"):
        text = "{" + text + "}"
    try:
        value = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ValueError(f"{typed!r} cannot be read") from exc
    if kind == "mapping" and (
        not isinstance(value, dict) or any(v is None for v in value.values())
    ):
        raise ValueError("write name: value pairs")
    return numbers({"v": value})["v"]


def _spec_of(function: str, choices: dict, args: dict) -> dict:
    """The analysis ``function``, with a field for each argument it is
    given although it does not say it takes it."""
    offered: list[dict[str, Any]] = choices.get("analyses") or []
    found: dict[str, Any] = next(
        (a for a in offered if a["function"] == function),
        {"function": function, "name": function, "about": "", "args": []},
    )
    known = {a["name"] for a in found["args"]}
    more = [{"name": n, "required": False} for n in args if n not in known]
    return {**found, "args": [*found["args"], *more]}


def args_view(
    prefix: str, index: int, spec: dict, args: dict, choices: dict, disabled=False
) -> list:
    """An analysis' arguments, a field each."""
    if not spec.get("function"):
        return []
    out: list[Any] = []
    if spec.get("about"):
        out.append(html.Div(spec["about"], className="qs-small qs-muted"))
    for arg in spec["args"]:
        name, kind = arg["name"], arg.get("kind") or ""
        offered = choices.get(
            {"variable": "variables", "parameter": "parameters"}.get(kind, "")
        )
        listed = f"{prefix}-{index}-{name}-list"
        hint = arg.get("example") or ""
        if not hint and not arg.get("required") and arg.get("default") is not None:
            hint = f"{_arg_text(arg['default'], kind)} (if left empty)"
        out.append(
            html.Div(
                className="qs-frow",
                title=arg.get("about") or None,
                children=[
                    html.Label(name + (" *" if arg.get("required") else "")),
                    html.Div(
                        [
                            dcc.Input(
                                id={
                                    "type": f"{prefix}arg",
                                    "index": index,
                                    "name": name,
                                },
                                value=_arg_text(args.get(name), kind),
                                className="qs-input",
                                placeholder=hint,
                                style={"width": "100%"},
                                disabled=disabled,
                                list=listed if offered else None,
                            ),
                            *(
                                [
                                    html.Datalist(
                                        id=listed,
                                        children=[
                                            html.Option(value=v) for v in offered
                                        ],
                                    )
                                ]
                                if offered
                                else []
                            ),
                            *(
                                [html.Div(arg["about"], className="qs-small qs-muted")]
                                if arg.get("about")
                                else []
                            ),
                        ],
                        style={"width": "100%"},
                    ),
                ],
            )
        )
    return out


def analysis_form(
    prefix: str, index: int, text: str, choices: dict, disabled: bool = False
) -> Any:
    """Which analysis, and its arguments. Its text, what the form saves,
    is in a box of its own, shown when the fields cannot show it. The page
    needs ``choices_store`` once."""
    ident = dict(ANALYSIS_FORMS[prefix])
    if "index" in ident:
        ident["index"] = index
    typed = unread(text)
    value = typed or read(text)
    fallback = value is None
    value = value or {}
    function = value.get("function", "")
    args = value.get("args") or {}
    options = [
        {"label": a["name"], "value": a["function"], "title": a["about"]}
        for a in choices.get("analyses") or []
    ]
    if function and function not in [o["value"] for o in options]:
        options.append({"label": function, "value": function})
    return html.Div(
        [
            html.Div(
                className="qs-frow",
                title=HELP,
                style=HIDDEN if fallback else {},
                children=[
                    html.Label("analysis", style={"cursor": "help"}),
                    html.Div(
                        dcc.Dropdown(
                            id={"type": f"{prefix}fn", "index": index},
                            options=options,
                            value=function or None,
                            placeholder="none: the study gives what it simulates",
                            disabled=disabled,
                        ),
                        style={"width": "100%"},
                    ),
                ],
            ),
            html.Div(
                id={"type": f"{prefix}args", "index": index},
                style={"marginLeft": "14px"},
                children=(
                    args_view(
                        prefix,
                        index,
                        _spec_of(function, choices, args) if function else {},
                        args,
                        choices,
                        disabled,
                    )
                ),
            ),
            dcc.Input(
                id=ident,
                value=text or "",
                className="qs-input",
                placeholder="analysis: function: module:name, args: {...}",
                style={"width": "100%"} if fallback else HIDDEN,
                disabled=disabled,
                debounce=True,
            ),
            html.Div(
                typed.get("wrong", ""),
                id={"type": f"{prefix}note", "index": index},
                className="qs-problems",
            ),
        ]
    )


HELP = (
    "A function run on the study's results once it has solved (a fit, say). "
    "Its outputs, with units, are judged against the parameter targets of the "
    "same name, and later studies can read them as r['<study>']['<output>']. "
    "The project's own are in its code_modules."
)


def choices_store(choices: dict) -> Any:
    """What the forms of a page offer."""
    return dcc.Store(id="analysis-choices", data=choices)


def compose(
    function: str | None, names, values, choices: dict, before: str
) -> tuple[str, str]:
    """``(text, what is wrong)`` of an analysis from its fields; its text
    as it was when the fields say the same. With a field that does not
    read the text is one no form saves (``forms.UNREAD``)."""
    if not function:
        return "", ""
    before = unread(before).get("before", before)
    old = read(before) or {}
    had = _args_of(before, function)
    typed = {n: v for n, v in zip(names, values) if str(v or "").strip()}
    spec = _spec_of(function, choices, {})
    kinds = {a["name"]: a.get("kind") or "" for a in spec["args"]}
    args, wrong = {}, []
    for name, text in typed.items():
        kind = kinds.get(name, "")
        if name in had and str(text).strip() == _arg_text(had[name], kind).strip():
            args[name] = had[name]  # untouched: "yes" stays a text
            continue
        try:
            args[name] = _arg_value(str(text), kind)
        except ValueError as exc:
            wrong.append(f"{name}: {exc}")
    if wrong:
        said = "; ".join(wrong)
        return unreadable(said, function=function, args=typed, before=before), said
    missing = [
        a["name"] for a in spec["args"] if a.get("required") and a["name"] not in typed
    ]
    if missing:
        wrong.append(f"give {', '.join(missing)}")
    new = {"function": function, **({"args": args} if args else {})}
    same = old.get("function") == function and numbers(had) == numbers(args)
    return (before if same else flow(new)), "; ".join(wrong)


def _args_of(text: str, function: str) -> dict:
    value = unread(text) or read(text) or {}
    return value.get("args") or {} if value.get("function") == function else {}


# -- a sequence's study: its own settings ---------------------------------------


def _params_text(value) -> str:
    """Parameter targets as typed: one ``name: value`` a line."""
    if not value:
        return ""
    if not isinstance(value, dict):
        return str(value)
    return yaml.safe_dump(
        value, sort_keys=False, width=10**6, allow_unicode=True
    ).strip()


def own_summary(extra: dict) -> str:
    """What a study of a sequence has of its own, in a line."""
    said = []
    if extra.get("simulation_only"):
        said.append("simulation only")
    if "save" in extra:
        save = extra["save"]
        said.append(
            "write back: "
            + ("always" if save == "always" else "when on target" if save else "no")
        )
    if "checks" in extra:
        checks = extra["checks"]
        checks = [checks] if isinstance(checks, str) else checks or []
        said.append(
            "checks: " + (", ".join(map(str, checks)).replace("_", " ") or "none")
        )
    if "on_failure" in extra:
        said.append(f"on failure: {extra['on_failure']}")
    if extra.get("parameter_targets"):
        own = extra["parameter_targets"]
        said.append(
            "parameter targets: "
            + (", ".join(map(str, own)) if isinstance(own, dict) else str(own))
        )
    return "; ".join(said)


def own_settings(n: int, extra: dict, choices: dict) -> Any:
    """What this study of a sequence has of its own, else as for every
    study. Kept in the row's ``extra`` with what has no field."""
    from . import layout

    def ident(name):
        return {"type": "rowown", "name": name, "index": n}

    def pick(label, name, options, value, hover):
        return html.Div(
            className="qs-frow",
            title=hover,
            children=[
                html.Label(label, style={"cursor": "help"}),
                html.Div(
                    dcc.Dropdown(
                        id=ident(name),
                        options=[
                            {"label": "as for every study", "value": AS_ALL},
                            *options,
                        ],
                        value=value,
                        clearable=False,
                        searchable=False,
                    ),
                    style={"width": "100%"},
                ),
            ],
        )

    own_checks = "checks" in extra
    said = own_summary(extra)
    return html.Details(
        [
            html.Summary(
                [
                    "This study's own: ",
                    html.Span(
                        said or "nothing, all as for every study",
                        id={"type": "rowsaid", "index": n},
                        className="qs-muted" if not said else None,
                    ),
                ],
                className="qs-small",
            ),
            dcc.Checklist(
                id=ident("simulation_only"),
                options=[{"label": " simulation only", "value": "on"}],
                value=["on"] if extra.get("simulation_only") else [],
            ),
            pick(
                "write back",
                "save",
                layout.SAVE_OPTIONS,
                layout.save_choice(extra["save"]) if "save" in extra else AS_ALL,
                layout.FIELD_HELP["save"],
            ),
            pick(
                "on failure",
                "on_failure",
                layout.ON_FAILURE_OPTIONS,
                extra.get("on_failure") or AS_ALL,
                layout.FIELD_HELP["on_failure"],
            ),
            html.Div(
                className="qs-frow",
                title=layout.FIELD_HELP["checks"],
                children=[
                    html.Label("checks", style={"cursor": "help"}),
                    html.Div(
                        [
                            dcc.RadioItems(
                                id=ident("checks_own"),
                                options=[
                                    {"label": " as for every study", "value": AS_ALL},
                                    {"label": " its own", "value": "own"},
                                ],
                                value="own" if own_checks else AS_ALL,
                                inline=True,
                            ),
                            html.Div(
                                layout.checks_field(
                                    ident("checks"),
                                    extra.get("checks") or [],
                                    choices.get("check_names"),
                                    choices.get("checks_off"),
                                ),
                                id={"type": "rowchecks", "index": n},
                                style={} if own_checks else HIDDEN,
                            ),
                        ]
                    ),
                ],
            ),
            html.Div(
                className="qs-frow",
                title="values to reach for this study only, one a line; an "
                "= expression may read an earlier study's results",
                children=[
                    html.Label("parameter targets", style={"cursor": "help"}),
                    dcc.Textarea(
                        id=ident("parameter_targets"),
                        value=_params_text(extra.get("parameter_targets")),
                        placeholder="the project's; or resonator_R1_freq: 6.1e9",
                        className="qs-input",
                        style={"width": "100%", "height": "44px"},
                    ),
                ],
            ),
        ]
    )


def own_from(fields: dict, extra: dict) -> dict:
    """``extra`` with the fields of ``own_settings`` written into it."""
    from . import layout

    out = dict(extra or {})

    def put(name, there, value):
        if there:
            out[name] = value
        else:
            out.pop(name, None)

    # simulation_only: false, where the file says so, stays as it is.
    if bool(out.get("simulation_only")) != bool(fields.get("simulation_only")):
        put("simulation_only", bool(fields.get("simulation_only")), True)
    save = fields.get("save") or AS_ALL
    put("save", save != AS_ALL, layout.save_from(save))
    failure = fields.get("on_failure") or AS_ALL
    put("on_failure", failure != AS_ALL, failure)
    put(
        "checks",
        fields.get("checks_own") == "own",
        layout.checks_list(fields.get("checks")),
    )
    text = (fields.get("parameter_targets") or "").strip()
    if text != _params_text(out.get("parameter_targets")):
        try:
            value = yaml.safe_load(text) if text else None
        except yaml.YAMLError:
            value = text  # refused when saved, with what it must be
        put(
            "parameter_targets",
            bool(text),
            numbers(value) if isinstance(value, dict) else value,
        )
    return out


# -- the fields write into what is saved -------------------------------------------


def register(app: Dash) -> None:
    """Wire the fields to the text or data their form saves."""
    for prefix, box in ANALYSIS_FORMS.items():
        _register_analysis(app, prefix, box)

    @app.callback(
        Output({"type": "seqrow", "field": "extra", "index": MATCH}, "data"),
        Output({"type": "rowsaid", "index": MATCH}, "children"),
        Output({"type": "rowchecks", "index": MATCH}, "style"),
        Input({"type": "rowown", "name": ALL, "index": MATCH}, "value"),
        State({"type": "rowown", "name": ALL, "index": MATCH}, "id"),
        State({"type": "seqrow", "field": "extra", "index": MATCH}, "data"),
        prevent_initial_call=True,
    )
    def _own(values, ids, extra):
        """A sequence's study's own settings, as picked."""
        fields = {i["name"]: v for i, v in zip(ids, values)}
        out = own_from(fields, extra or {})
        return (
            out,
            own_summary(out) or "nothing, all as for every study",
            {} if fields.get("checks_own") == "own" else HIDDEN,
        )


def _register_analysis(app: Dash, prefix: str, box: dict) -> None:
    here: dict[str, Any] = {"index": MATCH if "index" in box else 0}

    @app.callback(
        Output({"type": f"{prefix}args", **here}, "children"),
        Input({"type": f"{prefix}fn", **here}, "value"),
        State({"type": f"{prefix}fn", **here}, "id"),
        State("analysis-choices", "data"),
        State(box, "value"),
        prevent_initial_call=True,
    )
    def _picked(function, ident, choices, text):
        """Another analysis picked: its arguments."""
        choices = choices or {}
        args = _args_of(text, function or "")
        spec = _spec_of(function, choices, args) if function else {}
        return args_view(prefix, ident["index"], spec, args, choices)

    @app.callback(
        Output(box, "value", allow_duplicate=True),
        Output({"type": f"{prefix}note", **here}, "children"),
        Input({"type": f"{prefix}fn", **here}, "value"),
        Input({"type": f"{prefix}arg", "name": ALL, **here}, "value"),
        State({"type": f"{prefix}arg", "name": ALL, **here}, "id"),
        State("analysis-choices", "data"),
        State(box, "value"),
        prevent_initial_call=True,
    )
    def _typed(function, values, ids, choices, before):
        """The analysis' text, from its fields."""
        now = unread(before) or read(before)
        if now is None:
            raise PreventUpdate  # shown as text: the fields are not
        if function != now.get("function"):
            values = []  # the fields are still those of the one before
        return compose(
            function, [i["name"] for i in ids], values, choices or {}, before or ""
        )
