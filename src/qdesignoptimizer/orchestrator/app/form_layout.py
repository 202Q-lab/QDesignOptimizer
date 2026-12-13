"""Draw a study file's form (``forms``) as Dash components.

Ids, for the callbacks:

* ``{"type": "ff", "file": <name>, "path": <forms.key>}`` -- a field;
* ``{"type": "fop", "file": <name>, "path": <forms.key>, "op": ...}`` --
  duplicate / toggle / remove one list item;
* ``{"type": "fo", "file": <name>, "key": <value name>, "part":
  "set"|"value"}`` -- an override row of an optional file;
* ``{"type": "leff", ...}`` / ``{"type": "lefop", ...}`` -- the same
  for a file of a loop's study in Edit for next rounds (``entry_form``);
* ``{"type": "ffpick", "file": <name>, "path": <forms.key>}`` -- a
  field's picker of the values the project knows (a MiniStudy's modes);
* ``{"type": "file-save", "name": <name>}`` -- the file's Save button;
* ``{"type": "fadd", "file": <name>, "path": <forms.key>}`` and its
  ``{"type": "fadd-choice", ...}`` -- add a new item (a capacitance
  study, an opt target) to a list;
* ``{"type": "tload", "file": <name>}`` / ``tload-choice`` -- append one
  of the project's opt targets; ``{"type": "tsave", ...}`` / ``tsave-name``
  -- add the study's opt targets to the project's.
"""

from __future__ import annotations

from typing import Any

from dash import dcc, html

from . import forms

_ON = "on"
#: The id types of a study file's fields and of its list items' buttons.
_IDS = ("ff", "fop")
#: The same in Edit for next rounds (its own callbacks).
ENTRY_IDS = ("leff", "lefop")


def pick_into(text: str, picked: str, multi: bool) -> str:
    """A field's text with a picked value added to its list (once) or,
    for a single value, put in its place."""
    if not multi:
        return picked
    import yaml  # pylint: disable=import-outside-toplevel

    try:
        current = yaml.safe_load(text) if (text or "").strip() else []
    except yaml.YAMLError:
        current = None
    if not isinstance(current, list):
        current = [current] if current not in (None, "") else []
    if picked not in [str(c) for c in current]:
        current.append(picked)
    return forms.show(current)


def file_form(spec: dict, editable: bool) -> list:
    """One file's pane: what it is, its form, its Save button."""
    name = spec["name"]
    out = [
        html.Div(
            spec.get("about", ""),
            className="qs-muted",
            style={"margin": "6px 0"},
        )
    ]
    if spec.get("problem"):
        out.append(html.Div(spec["problem"], className="qs-problems"))
        return out
    project = spec.get("project")
    if spec.get("optional") and editable and project is not None:
        out.append(
            _overrides(name, spec.get("data"), project, spec.get("sources") or {})
        )
    elif spec.get("data") is None:
        out.append(
            html.Div(
                (
                    "Not in the folder: the project's values are used, "
                    "read when the study starts."
                    if spec.get("optional")
                    else "Missing."
                ),
                className="qs-muted",
            )
        )
        return out
    else:
        addable = spec.get("addable") if editable else {}
        root = forms.build(
            spec["data"],
            spec.get("label", ""),
            lists=[forms.unkey(k) for k in (addable or {})],
        )
        choices = spec.get("choices") if editable else {}
        if editable and spec.get("studies"):
            out += _studies(
                root,
                spec["studies"],
                name,
                addable or {},
                spec.get("picked") or 0,
                choices=choices or {},
            )
        else:
            out.append(
                _section(
                    root, name, editable, addable=addable or {}, picks=choices or {}
                )
            )
        if editable and spec.get("target_templates") is not None:
            out.append(_target_templates(name, spec["target_templates"]))
    if editable:
        out.append(
            html.Div(
                className="qs-bar",
                children=[
                    html.Button(
                        f"Save {spec.get('label') or name}",
                        id={"type": "file-save", "name": name},
                        className="qs-btn qs-btn-primary",
                        n_clicks=0,
                    )
                ],
            )
        )
    return out


def entry_form(name: str, data: Any) -> Any:
    """A file of a loop's study in Edit for next rounds: its form, items
    duplicated, switched off or removed in place (ids ``ENTRY_IDS``)."""
    return _section(forms.build(data, name), name, True, ids=ENTRY_IDS)


def template_form(label: str, data: Any, origins=()) -> Any:
    """A template's data, its keys in it, to read (ids of its own: nothing
    here is a study's field). ``origins``: whose each opt target is
    (``mark_origins``)."""
    section = forms.build(data, label)
    mark_origins(section, origins)
    return _section(section, label, False, ids=("tplf", "tplop"))


def mark_origins(section: forms.Section, origins) -> None:
    """Say of each opt target whose it is: the template's own (``local``)
    or the project's, and who else uses that."""
    for child, origin in zip(section.children, origins):
        if origin is None:
            child.tag = "new"
        elif origin["local"]:
            child.tag = "local to this template"
            child.flag = origin["flag"]
        else:
            child.tag = "the project's"
            child.note = f"{used_by(origin)}. {child.note}"


def used_by(origin: dict) -> str:
    """The other templates that take one of the project's targets."""
    on, off, unknown = origin["use"], origin["off"], origin["unknown"]
    parts = []
    if on:
        parts.append(f"used by {', '.join(on)}")
    if off:
        parts.append(f"taken, switched off, by {', '.join(off)}")
    text = f"Also {' and '.join(parts)}" if parts else "No other template takes it"
    if unknown:
        text += (
            f", but that is not known of {', '.join(unknown)}: no study can be made "
            "of it now"
        )
    return text


def form_values(spec: dict, editable: bool = True) -> dict:
    """Every input's value exactly as ``file_form`` draws it, keyed
    ``<file>|<id part>`` (what "unsaved" is measured against)."""
    name = spec["name"]
    out: dict[str, Any] = {}
    if spec.get("problem"):
        return out
    project = spec.get("project")
    if spec.get("optional") and editable and project is not None:
        for row in forms.overrides(spec.get("data"), project):
            out[f"{name}|fo|{row.name}|set"] = [_ON] if row.own else []
            out[f"{name}|fo|{row.name}|value"] = row.value
        return out
    if spec.get("data") is None:
        return out
    addable = spec.get("addable") if editable else {}
    lists = [forms.unkey(k) for k in (addable or {})]
    for item in forms.fields_of(forms.build(spec["data"], lists=lists)):
        out[f"{name}|ff|{forms.key(item.path)}"] = _input_value(item)
    return out


def current_values(ff_values, ff_ids, fo_values, fo_ids) -> dict:
    """The inputs on the page, keyed as ``form_values`` keys them."""
    out = {}
    for i, v in zip(ff_ids or [], ff_values or []):
        out[f"{i['file']}|ff|{i['path']}"] = v
    for i, v in zip(fo_ids or [], fo_values or []):
        out[f"{i['file']}|fo|{i['key']}|{i['part']}"] = v
    return out


def _input_value(item: forms.Field) -> Any:
    if item.kind == "bool":
        return [_ON] if item.value else []
    return item.value


def _find(section: forms.Section, path: tuple) -> forms.Section | None:
    """The section at ``path`` in a form, or None."""
    if section.path == path:
        return section
    for child in section.children:
        found = _find(child, path)
        if found is not None:
            return found
    return None


def _studies(
    root: forms.Section,
    studies: list,
    name: str,
    addable: dict,
    picked_index=0,
    choices=None,
) -> list:
    """A file of several studies (a MiniStudy and its capacitance
    studies), one at a time: which one at the top, then that study's own
    settings. Its components and pins are picked by clicking
    (``{"type": "study-picker", ...}``, filled by a callback), which
    writes the fields they are in; those fields are kept, as text,
    under it.

    Every study's fields stay on the page (the others hidden), so the
    file's Save button and its unsaved check see all of them.
    ``picked_index``: the study shown (the first if it is gone).
    """
    if not 0 <= picked_index < len(studies):
        picked_index = 0
    own = {tuple(s["path"]) for s in studies}
    picked = {forms.key(p) for s in studies for p in (s.get("fields") or {}).values()}
    boxes = []
    for index, study in enumerate(studies):
        here = tuple(study["path"])
        section = root if not here else _find(root, here)
        if section is None:
            continue
        # A study's box holds its own settings, not the other studies.
        body = _section(
            section,
            name,
            True,
            addable=addable,
            skip=own - {here},
            picked=picked,
            picks=choices,
        )
        boxes.append(
            html.Div(
                id={"type": "study-box", "file": name, "index": index},
                style={} if index == picked_index else {"display": "none"},
                children=[
                    html.Div(
                        "Reading the design's components ...",
                        id={"type": "study-picker", "file": name, "index": index},
                        className="qs-muted",
                    ),
                    body,
                ],
            )
        )
    return [
        html.Div(
            className="qs-bar",
            children=[
                html.B("Study: "),
                dcc.RadioItems(
                    id={"type": "study-pick", "file": name},
                    options=[
                        {"label": f" {s['title']}", "value": i}
                        for i, s in enumerate(studies)
                    ],
                    value=picked_index,
                    inline=True,
                    inputStyle={"marginLeft": "12px"},
                ),
            ],
        ),
        *boxes,
    ]


#: What the common fields of a study's files mean (MiniStudy, opt
#: targets, a capacitance study), shown on hover beside their type.
FILE_FIELD_HELP = {
    # MiniStudy
    "qiskit_component_names": "The qiskit-metal components drawn into this "
    "study's model; everything else on the chip is left out.",
    "port_list": "Ports (component, pin, impedance): where energy can leave "
    "the model, for a decay (kappa) from an eigenmode solve.",
    "open_pins": "Pins left open (not grounded) where the model is cut.",
    "modes": "The modes the solve should find, lowest frequency first, by "
    "name (resonator_1, qubit_1). Their target frequencies order them; a "
    "spare mode takes a slot for a spurious one.",
    "jj_setup": "The junctions: their rectangles and lines in the model and "
    "the design variables of their inductance and capacitance.",
    "design_name": "The name of the design in Ansys.",
    "adjustment_rate": "How far each iteration moves a design variable "
    "towards QDO's proposal (1: all the way).",
    "nbr_passes": "Adaptive mesh passes of each solve: more is finer and " "slower.",
    "delta_f": "Mesh convergence: the relative frequency change between "
    "passes that is good enough.",
    "run_capacitance_studies_only": "Only the capacitance (Q3D) studies run; "
    "no eigenmode solve.",
    "capacitance_matrix_studies": "Q3D studies chained after the eigenmode "
    "solve (a decay into a feedline, a charge line's T1, a capacitance).",
    "render_qiskit_metal_kwargs": "Options for drawing the model into Ansys "
    "(wire bonds, a surface ratio).",
    "hfss_wire_bond_threshold": "The shortest ground segment that gets a "
    "wire bond: a large value places none (and may leave spurious modes).",
    "mode_freq_GHz": "The frequency the capacitance study is evaluated at "
    "(a mode's target frequency).",
    "mode": "The mode this capacitance study belongs to.",
    "impedance_ohm": "The line's impedance.",
    "project_name": "Kept for older MiniStudies; QDO does not use it (the "
    "Ansys project is the one the renderer opens).",
    "x_buffer_width_mm": "The empty margin (mm) around the drawn components "
    "in x: the simulated box ends there.",
    "y_buffer_width_mm": "The empty margin (mm) around the drawn components "
    "in y: the simulated box ends there.",
    "max_mesh_length_port": "The largest mesh element at a port, with its "
    "unit (3um). Smaller is finer and slower.",
    "max_mesh_length_lines_to_ports": "The largest mesh element on the lines "
    "leading to ports, with its unit (5um): finer gives a more accurate "
    "decay (kappa).",
    "hfss_wire_bond_size": "How wide a wire bond is drawn, in units of the "
    "line's width with both gaps (2: the smallest that still lands on the "
    "ground plane; larger needs more room beside the line).",
    "hfss_wire_bond_offset": "The offset the wire bonds are placed with, "
    "with its unit (0um).",
    "build_fine_mesh": "On: the fine mesh at ports and their lines "
    "(max_mesh_length_...) is built. Off: the default mesh, whose decay "
    "estimates from an eigenmode solve are unreliable.",
    "cos_trunc": "EPR analysis: the order the junction's cosine is expanded "
    "to (8). Lower it when simulating many modes.",
    "fock_trunc": "EPR analysis: the number of levels kept per mode (7). "
    "Lower it when simulating many modes.",
    "render_qiskit_metal_eigenmode_kw_args": "More options for drawing the "
    "model into Ansys for the eigenmode solve.",
    "scattering_parameters_studies": "Driven (S-parameter) studies run after "
    "the eigenmode solve, e.g. a resonator's linewidth from S21. Not "
    "together with surface_properties.",
    "surface_properties": "The surfaces' interfaces, sheet material and "
    "thickness, for loss estimates. With it, no fine mesh and no wire bonds.",
    "percent_error": "The capacitance solve stops refining once its error "
    "is below this (percent; 0.5).",
    "render_qiskit_metal": "The function that draws the model for this "
    "capacitance study (the project's, unless given).",
    "resonator_name": "The resonator's conductor, by its name in the Ansys "
    "capacitance matrix (second_cpw_name_tee_1_).",
    "waveguide_name": "The feedline's conductor, by its name in the Ansys "
    "capacitance matrix (prime_cpw_name_tee_1_).",
    "resonator_type": "lambda_4: a quarter-wave resonator (one end shorted); "
    "lambda_2: a half-wave one (both ends open).",
    "mode_capacitance_name": "The mode's island, by its name in the Ansys "
    "capacitance matrix; a list of two for a floating qubit.",
    "charge_line_capacitance_name": "The charge line's conductor, by its "
    "name in the Ansys capacitance matrix.",
    "charge_line_impedance_Ohm": "The charge line's impedance in ohms, e.g. 50.",
    "ground_plane_capacitance_name": "The ground plane's name in the Ansys "
    "capacitance matrix: needed for a floating qubit.",
    # Opt targets
    "name": "The target's name, unique in the project.",
    "why": "Why this target is here (shown with it).",
    "target_param_type": "What it tunes: freq, kappa, nonlinearity, "
    "charge_line_limited_t1 or capacitance.",
    "involved_modes": "The mode (or two modes, for a nonlinearity or a "
    "capacitance's nets) the target is about.",
    "design_var": "The design variable this target moves.",
    "design_var_constraint": "Bounds the design variable stays within "
    "(larger_than, smaller_than).",
    "prop_to": "How the parameter scales with the design variables: QDO "
    "steps the variable so this ratio matches target / measured. A formula "
    "of p['<parameter target>'] and v['<design variable>'], written as "
    "text without a leading =, e.g. v['design_var_length_resonator_1'] ** -1 "
    "(in a notebook: lambda p, v: ...).",
    "tolerance": "How close is close enough to be on target "
    "(a fraction, or {abs: ...} in the parameter's unit).",
    "only_in": "Only these studies take this target (keys or patterns: " "*.ro_bare).",
    "not_in": "Every study but these takes this target.",
}


#: Added to the hover of a number in a MiniStudy template, where a
#: formula can be typed in its place.
_FORMULA_HINT = (
    " In place of the number, a formula starting with = is calculated "
    "when the study starts, from the parameter targets p and the design "
    "variables v: =p['resonator_1_freq'] / 1e9"
)
#: Added to the hover of a field that holds a formula.
_IS_FORMULA = (
    " A formula: calculated when the study starts, from the parameter "
    "targets p and the design variables v."
)
#: The name a MiniStudy template's form is drawn under (the template
#: editor's, ``template_edit.PARTS``): there a number takes a formula; in
#: a study's own ministudy.yaml it does not.
_TEMPLATE_MINISTUDY = "MiniStudy"


def _hover(item: forms.Field, name: str = "") -> str:
    """A field's hover: what it is (when known), and its type; in a
    MiniStudy, that a formula is held or (a template's number) taken."""
    known = FILE_FIELD_HELP.get(str(item.label))
    text = f"{known} ({item.kind})" if known else item.kind
    if "ministudy" not in name.lower():
        return text
    if item.kind == "text" and str(item.value).startswith("="):
        return text + "." + _IS_FORMULA
    if item.kind == "number" and name == _TEMPLATE_MINISTUDY:
        return text + "." + _FORMULA_HINT
    return text


def _picker(name: str, path: str, choice: dict) -> Any:
    """Beside a field whose values the project knows (a MiniStudy's
    modes): pick one to add to its list, or to set it; the field stays
    typed, for a name the project does not list."""
    multi = bool(choice.get("multi"))
    what = choice.get("what")
    if what in ("component", "conductor"):
        verb = "add" if multi else "pick"
        return html.Div(
            dcc.Dropdown(
                id={"type": "ffpick", "file": name, "path": path},
                options=choice.get("options") or [],
                value=None,
                placeholder=f"{verb} a {what} ...",
                clearable=False,
                optionHeight=35 if what == "component" else "auto",
            ),
            title=(
                "the design's components"
                if what == "component"
                else "the conductors of this study's model, read off the design: "
                "metal that touches is one, under one name"
            )
            + (
                ": picked, one is added to the list" if multi else ": picked, it is set"
            ),
            style={"width": "180px", "flex": "none"},
        )
    return html.Div(
        dcc.Dropdown(
            id={"type": "ffpick", "file": name, "path": path},
            options=choice.get("options") or [],
            value=None,
            placeholder="add a mode ..." if multi else "pick a mode ...",
            clearable=False,
        ),
        title=(
            "the project's modes, read off its parameter targets, lowest "
            "target frequency first: "
            + ("picked, one is added to the list" if multi else "picked, it is set")
            + "; a mode the project does not list (a spare) can be typed"
        ),
        style={"width": "180px", "flex": "none"},
    )


def _field(item: forms.Field, name: str, editable: bool, ids=_IDS, choice=None) -> Any:
    ident = {"type": ids[0], "file": name, "path": forms.key(item.path)}
    if item.kind == "bool":
        control: Any = dcc.Checklist(
            id=ident,
            options=[{"label": "", "value": _ON, "disabled": not editable}],
            value=_input_value(item),
            inline=True,
        )
    else:
        control = dcc.Input(
            id=ident,
            value=item.value,
            type="text",
            disabled=not editable,
            placeholder="none" if item.kind == "none" else "",
            className="qs-input" + (" qs-mono" if item.kind == "list" else ""),
        )
    if choice and editable and item.kind != "bool":
        control = html.Div(
            [
                html.Div(control, style={"flex": "1"}),
                _picker(name, forms.key(item.path), choice),
            ],
            style={"display": "flex", "gap": "6px", "alignItems": "center"},
        )
    return html.Div(
        className="qs-frow",
        title=_hover(item, name),
        children=[html.Label(item.label, title=_hover(item, name)), control],
    )


def _section(
    section: forms.Section,
    name: str,
    editable: bool,
    depth=0,
    addable=None,
    skip=frozenset(),
    picked=frozenset(),
    ids=_IDS,
    picks=None,
):
    """A form's section, drawn. ``skip``: paths of sections not drawn
    (another study's); ``picked``: keys of fields set by clicking, put
    in a closed "as text" fold; ``ids``: the id types of its fields and
    its items' buttons."""
    addable = addable or {}
    picks = picks or {}
    body: list[Any] = []
    if section.item and editable:
        path = forms.key(section.path)

        def op(action, text, title):
            return html.Button(
                text,
                id={"type": ids[1], "file": name, "path": path, "op": action},
                className="qs-btn qs-btn-small",
                title=title,
                n_clicks=0,
            )

        body.append(
            html.Div(
                className="qs-bar",
                children=[
                    op("duplicate", "Duplicate", "add a copy below, to edit"),
                    op(
                        "toggle",
                        "Switch on" if not section.active else "Switch off",
                        "a switched-off entry stays in the file but is "
                        "not used when the study runs",
                    ),
                    op("remove", "Remove", "delete it from the file"),
                ],
            )
        )
    if section.flag:
        body.append(html.Div(section.flag, className="qs-flag qs-small"))
    if section.note:
        body.append(html.Div(section.note, className="qs-muted qs-small"))
    clicked = [f for f in section.fields if forms.key(f.path) in picked]
    if clicked:
        body.append(
            html.Details(
                className="qs-sec",
                children=[
                    html.Summary(
                        "components and pins as text (the picker above sets them)"
                    ),
                    html.Div(
                        className="qs-sec-body",
                        children=[
                            _field(f, name, editable, ids, picks.get(forms.key(f.path)))
                            for f in clicked
                        ],
                    ),
                ],
            )
        )
    body += [
        _field(f, name, editable, ids, picks.get(forms.key(f.path)))
        for f in section.fields
        if f not in clicked
    ]
    body += [
        _section(c, name, editable, depth + 1, addable, skip, picked, ids, picks)
        for c in section.children
        if c.path not in skip
    ]
    choices = addable.get(forms.key(section.path))
    if editable and choices:
        path = forms.key(section.path)
        body.append(
            html.Div(
                className="qs-bar",
                children=[
                    dcc.Dropdown(
                        id={"type": "fadd-choice", "file": name, "path": path},
                        options=choices,
                        placeholder=f"add to {section.title} ...",
                        style={"minWidth": "300px"},
                    ),
                    html.Button(
                        "Add",
                        id={"type": "fadd", "file": name, "path": path},
                        className="qs-btn qs-btn-small",
                        n_clicks=0,
                    ),
                ],
            )
        )
    title: list[Any] = [html.B(section.title or name)]
    if section.tag:
        title.append(
            html.Span(section.tag, className="qs-tag", style={"marginLeft": "8px"})
        )
    if not section.active:
        title.append(html.Span("  switched off", className="qs-off-tag"))
    if depth == 0 and not section.item:
        return html.Div(className="qs-form", children=[*title, *body])
    return html.Details(
        open=section.active and depth < 3,
        className="qs-sec" + ("" if section.active else " qs-off"),
        children=[
            html.Summary(title),
            html.Div(className="qs-sec-body", children=body),
        ],
    )


def _target_templates(name: str, templates: list[str]) -> Any:
    return html.Div(
        className="qs-form",
        children=[
            html.B("The project's opt targets"),
            html.Div(
                className="qs-bar",
                children=[
                    dcc.Dropdown(
                        id={"type": "tload-choice", "file": name},
                        options=templates,
                        placeholder="add one of the project's opt targets ...",
                        style={"minWidth": "260px"},
                    ),
                    html.Button(
                        "Add targets",
                        id={"type": "tload", "file": name},
                        className="qs-btn qs-btn-small",
                        n_clicks=0,
                    ),
                ],
            ),
            html.Div(
                className="qs-bar",
                children=[
                    dcc.Input(
                        id={"type": "tsave-name", "file": name},
                        placeholder="file name",
                        className="qs-input",
                        style={"width": "200px"},
                    ),
                    html.Button(
                        "Add these targets to the project's",
                        id={"type": "tsave", "file": name},
                        className="qs-btn qs-btn-small",
                        title="writes those the project does not have yet "
                        "to opt_targets/<file name>.yaml",
                        n_clicks=0,
                    ),
                ],
            ),
        ],
    )


def _overrides(name: str, own, project: dict, sources: dict) -> Any:
    rows = forms.overrides(own, project, sources)
    head = html.Tr(
        [html.Th("set here"), html.Th("name"), html.Th("value")]
        + [html.Th("project")]
        + ([html.Th("last written by")] if sources else [])
    )
    body = []
    for row in rows:
        body.append(
            html.Tr(
                [
                    html.Td(
                        dcc.Checklist(
                            id={
                                "type": "fo",
                                "file": name,
                                "key": row.name,
                                "part": "set",
                            },
                            options=[{"label": "", "value": _ON}],
                            value=[_ON] if row.own else [],
                        )
                    ),
                    html.Td(row.name, className="qs-small"),
                    html.Td(
                        dcc.Input(
                            id={
                                "type": "fo",
                                "file": name,
                                "key": row.name,
                                "part": "value",
                            },
                            value=row.value,
                            type="text",
                            className="qs-input",
                        )
                    ),
                    html.Td(row.project, className="qs-muted qs-small"),
                ]
                + (
                    [html.Td(row.source or "-", className="qs-small")]
                    if sources
                    else []
                )
            )
        )
    return html.Div(
        [
            html.Div(
                "Switch on what this study sets for itself; everything "
                "else is the project's value when the study starts.",
                className="qs-muted qs-small",
            ),
            html.Div(
                className="qs-scroll",
                children=html.Table(
                    className="qs-table",
                    children=[html.Thead(head), html.Tbody(body)],
                ),
            ),
        ]
    )
