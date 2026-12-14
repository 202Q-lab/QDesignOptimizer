"""The page and its parts, as pure functions of plain data."""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

import yaml
from dash import dash_table, dcc, html

from ..engine.backend import Words
from ..engine.job import ON_TARGET, SAVE_ALWAYS, study_type
from ..engine.loop import shown
from ..engine.report import FLOW_TEXT
from . import (
    form_layout,
    forms,
    loop_forms,
    study_fields,
    template_edit,
    template_inputs,
    theme,
)

#: The project picker's last entry: opens the connected folders.
CONNECT = "__connect__"

POLL_MS = 2000


#: What simulation only means: one name for it, wherever it is said.
SIMULATION_ONLY_HELP = (
    "simulation only: every opt target is switched off. It solves once and "
    "says what came out; nothing is judged or written back"
)


def page() -> html.Div:
    """The static skeleton; callbacks fill every part.

    Three areas, each scrolling on its own. Left, top: the shared queue
    (runner, queue, on hold, completed, log) of every connected project.
    Left, bottom: the project worked on (connected folders, the project
    picker, its templates and campaigns, each with + New). Right, the
    full height: the editor, where whatever is picked is inspected (read
    only) or edited. The dividers between them drag
    (assets/splitter.js).
    """
    return html.Div(
        className="qs-page",
        children=[
            # This browser tab (new on every page load): its edit lease
            # is its own, so another tab never drops or overrides it.
            dcc.Store(id="tab-id", data=uuid.uuid4().hex[:12]),
            dcc.Store(id="snapshot"),
            # How many of the completed studies are listed (Show older).
            dcc.Store(id="completed-shown"),
            # What the editor shows: {"kind", "key", "edit"}. kind: a study's
            # "queue"|"hold"|"completed", or a page's (details_title names
            # them); edit: a queued or held study opened for editing (else it
            # is inspected).
            dcc.Store(id="selected"),
            dcc.Store(id="rev", data=0),
            # What the editor's fields held when last drawn or saved: a
            # selection change while they differ asks first, as moving to
            # another study redraws the editor and drops edits.
            dcc.Store(id="details-orig"),
            # The study edited in this tab, its files as the tab knows them.
            dcc.Store(id="edit-seen"),
            # Where a click wanted to go while the editor had unsaved
            # edits: the warning asks to stay or discard them.
            dcc.Store(id="pending-select"),
            dcc.Store(id="message"),
            dcc.Store(id="code-seen"),
            # The project picked last (the picker's connect entry puts it
            # back).
            dcc.Store(id="project-last"),
            # Clears a note (not an error) a few seconds after it shows.
            dcc.Interval(
                id="message-timer", interval=4000, max_intervals=1, disabled=True
            ),
            # Written by assets/queue_drag.js: the order after a drop, and
            # whether a drag is under way (the refresh pauses then).
            dcc.Store(id="drag-order"),
            dcc.Store(id="dragging", data=False),
            dcc.Interval(id="poll", interval=POLL_MS),
            dcc.ConfirmDialog(id="confirm-start"),
            html.Div(
                className="qs-header",
                children=[
                    html.Span(
                        "The QDesignOptimizer orchestrator by", className="qs-title"
                    ),
                    html.Img(
                        src="/assets/202Q_lab_logo.png",
                        alt="202Q-LAB",
                        className="qs-logo",
                    ),
                    html.Div(id="message-view", className="qs-message", n_clicks=0),
                ],
            ),
            html.Div(
                id="qs-main",
                className="qs-main",
                children=[
                    html.Div(
                        id="qs-left",
                        className="qs-left",
                        children=[
                            _queue_area(),
                            html.Div(
                                id="qs-splitter-rows",
                                className="qs-splitter qs-splitter-rows",
                                title="drag to give the queue or the projects "
                                "more room",
                            ),
                            _project_area(),
                        ],
                    ),
                    html.Div(
                        id="qs-splitter",
                        className="qs-splitter",
                        title="drag to give the editor more or less room",
                    ),
                    _editor_area(),
                ],
            ),
            _picture_box(),
        ],
    )


def _area_head(title: str, tip: str, what: str = "", child: Any = None) -> Any:
    """An area's coloured first row, in view however far it is scrolled;
    ``what``: said after the title; ``child``: at the row's right."""
    return html.Div(
        [
            html.H2(
                (
                    [title, html.Span(f" {what}", className="qs-area-what")]
                    if what
                    else title
                ),
                className="qs-area-title",
            ),
            child,
        ],
        title=tip,
        className="qs-area-head",
    )


def _queue_area() -> Any:
    """The shared queue: every connected project's studies, one runner."""
    return html.Div(
        className="qs-area",
        children=[
            _area_head(
                "Shared queue",
                "the studies of every connected project, run one at a time",
            ),
            html.Div(
                id="runner-banner",
                # One line: the buttons below stay where they are as it changes.
                style={
                    "whiteSpace": "nowrap",
                    "overflow": "hidden",
                    "textOverflow": "ellipsis",
                },
            ),
            html.Div(
                className="qs-bar",
                children=[
                    html.Button(
                        "Start", id="btn-start", className="qs-btn qs-btn-primary"
                    ),
                    html.Button(
                        "Stop after this study",
                        id="btn-stop",
                        className="qs-btn qs-btn-danger",
                    ),
                    html.Button(
                        "Stop now",
                        id="btn-stop-now",
                        className="qs-btn qs-btn-danger",
                        title="end the study being solved (its worker; Ansys is "
                        "left alone) and stop; the study is marked interrupted",
                    ),
                    dcc.ConfirmDialog(
                        id="confirm-stop-now",
                        message="End the study being solved now? Its result is "
                        "lost (it is marked interrupted, to requeue); Ansys is "
                        "left alone and may finish its solve unused.",
                    ),
                    html.Button(
                        "Check queue",
                        id="btn-check",
                        className="qs-btn",
                        title="build every queued study from its files, as "
                        "the runner will, and list what would stop one; no "
                        "solve",
                    ),
                ],
            ),
            html.Div(id="queue-jump", className="qs-jump"),
            html.H3("Running", id="title-running", className="qs-h qs-part"),
            html.Div(id="running-table"),
            html.H3("Queue", id="title-queue", className="qs-h qs-part"),
            html.Div(id="queue-table"),
            html.Div(
                className="qs-bar",
                children=[
                    html.Div(
                        dcc.Dropdown(
                            id="add-choice",
                            placeholder="Add a study or a study sequence ...",
                        ),
                        style={"flex": "2", "minWidth": "220px"},
                    ),
                    html.Div(
                        dcc.Dropdown(id="add-campaign", placeholder="no campaign"),
                        style={"flex": "1", "minWidth": "140px"},
                        title="the campaign it is queued in",
                    ),
                    html.Div(
                        dcc.Dropdown(
                            id="add-needs", multi=True, placeholder="waits for nothing"
                        ),
                        style={"flex": "1", "minWidth": "170px"},
                        title="studies and loops it waits for; of a study "
                        "sequence, every study waits. Until they have run "
                        "successfully the runner goes on with the ones after it",
                    ),
                    dcc.Input(
                        id="add-why",
                        placeholder="why (shown with the study)",
                        className="qs-input",
                        style={"flex": "2", "minWidth": "160px"},
                    ),
                    html.Div(
                        dcc.Checklist(
                            id="add-simonly",
                            options=[{"label": " simulation only", "value": "on"}],
                            value=[],
                        ),
                        title=SIMULATION_ONLY_HELP,
                    ),
                    html.Button("Add to queue", id="btn-add", className="qs-btn"),
                ],
            ),
            html.Div(id="add-note", className="qs-small"),
            html.Details(
                open=True,
                className="qs-section qs-part",
                children=[
                    html.Summary(
                        html.H3("On hold", id="title-hold", className="qs-h"),
                    ),
                    html.Div(
                        "Not in the queue: the runner skips these until "
                        "you queue them (▶).",
                        className="qs-small",
                    ),
                    html.Div(id="held-table"),
                ],
            ),
            html.Details(
                open=True,
                className="qs-section qs-part",
                children=[
                    html.Summary(
                        html.H3("Completed", id="title-completed", className="qs-h"),
                    ),
                    html.Div(
                        className="qs-bar",
                        children=[
                            html.Button(
                                "Report ...",
                                id="btn-open-report",
                                className="qs-btn qs-btn-small",
                                title="a brief and a full report of chosen "
                                "studies, and a table to paste into Notion",
                            ),
                        ],
                    ),
                    html.Div(id="completed-table"),
                    html.Button(
                        "Show older",
                        id="btn-older",
                        className="qs-btn qs-btn-small",
                        title="list 50 more",
                        style={"display": "none"},
                    ),
                ],
            ),
            html.H4("Runner log", style={"margin": "14px 0 4px"}),
            html.Pre(id="log", className="qs-pre"),
        ],
    )


def _project_area() -> Any:
    """The project worked on: its templates and campaigns."""
    return html.Div(
        className="qs-area",
        children=[
            _area_head(
                "Projects",
                "one project at a time: its templates and campaigns",
                child=html.Button(
                    "Reload templates",
                    id="btn-reload",
                    className="qs-btn qs-btn-small",
                    title="read the templates, study sequences and adapter "
                    "(orchestrator.py and what it imports) of every project "
                    "again: after editing them outside the GUI",
                ),
            ),
            html.Div(
                id="connect-panel",
                className="qs-inset",
                style={"display": "none"},
                children=[
                    html.Div(
                        className="qs-navhead",
                        style={"margin": "0 0 4px"},
                        children=[
                            html.B("Connected project folders"),
                            html.Button(
                                "\u2715",
                                id="btn-connect-close",
                                className="qs-icon",
                                title="close",
                            ),
                        ],
                    ),
                    html.Div(id="connected-list"),
                    html.Div(
                        className="qs-bar",
                        children=[
                            dcc.Input(
                                id="connect-path",
                                className="qs-input",
                                placeholder="a project folder, or its orchestrator.py",
                                style={"flex": "1"},
                            ),
                            html.Button(
                                "Connect",
                                id="btn-connect",
                                className="qs-btn qs-btn-primary",
                            ),
                        ],
                    ),
                    html.Div(
                        "Each project is worked on on its own (pick it "
                        "below); the queue above is shared by all of them.",
                        className="qs-small",
                    ),
                ],
            ),
            # The project worked on: everything below is that project's.
            html.Div(
                dcc.Dropdown(
                    id="new-project",
                    clearable=False,
                    placeholder="connect a project folder first",
                ),
                id="new-project-box",
                className="qs-project",
            ),
            _nav_head(
                "title-sequences",
                "btn-open-new-sequence",
                "a template: an ordered list of studies, saved in " "study_sequences/",
            ),
            html.Div(id="browser-sequences"),
            _nav_head(
                "title-templates",
                "btn-open-new-template",
                "start one from a template or from scratch, then Save as " "template",
            ),
            html.Div(id="browser-templates"),
            _nav_head(
                "title-subjects",
                "btn-open-subjects",
                "what fills in the templates' {blanks} (template + input = "
                "study): see, add and edit them",
                "Edit",
            ),
            html.Div(id="browser-subjects"),
            _nav_head(
                "title-values",
                "btn-open-values",
                "the project's design variables: each value, what last wrote "
                "it, and setting one by hand",
                "Open",
                "Design variables",
            ),
            _nav_head(
                "title-campaigns",
                "btn-open-new-campaign",
                "a folder for one question, with its README as the lab log",
            ),
            html.Div(
                className="qs-bar",
                children=[
                    html.Div(
                        dcc.Dropdown(
                            id="work-campaign",
                            placeholder="no campaign: the project's own values",
                        ),
                        style={"flex": "1", "minWidth": "200px"},
                        title="the campaign worked in: + New study makes its "
                        "studies in it",
                    ),
                    html.Button(
                        "+ New study",
                        id="btn-open-new-study",
                        className="qs-btn qs-btn-primary",
                        title="from a template or from scratch; on hold or "
                        "straight into the queue",
                    ),
                ],
            ),
        ],
    )


def _editor_area() -> Any:
    """The editor: what is picked, inspected or edited."""
    return html.Div(
        className="qs-area qs-editor-area",
        children=[
            _area_head(
                "Editor",
                "a study or template is inspected (read only) until you press Edit",
                "(templates and studies)",
            ),
            html.Div(
                "Pick a study in the queue, on hold or completed to inspect "
                "it, or make a new one in the project and campaign picked on "
                "the left.",
                className="qs-muted",
            ),
            html.Div(
                className="qs-new-buttons",
                children=[
                    html.Button(
                        "+ New blank study",
                        id="btn-open-new-blank",
                        className="qs-btn qs-btn-large",
                        title="a MiniStudy from scratch, in the project "
                        "and campaign picked on the left",
                    ),
                    html.Button(
                        "+ New study from template",
                        id="btn-open-new-fromtpl",
                        className="qs-btn qs-btn-large qs-btn-primary",
                        title="a copy of one of the project's study "
                        "templates, in the campaign picked on the left",
                    ),
                ],
            ),
            html.Div(
                id="unsaved-warning",
                className="qs-warning",
                style={"display": "none"},
                children=[
                    html.Span(id="unsaved-text"),
                    html.Div(
                        className="qs-bar",
                        children=[
                            html.Button(
                                "Stay",
                                id="btn-unsaved-stay",
                                className="qs-btn qs-btn-primary",
                            ),
                            html.Button(
                                "Discard them",
                                id="btn-unsaved-discard",
                                className="qs-btn qs-btn-danger",
                            ),
                        ],
                    ),
                ],
            ),
            # The lower part: what is open, under a divider and a title
            # saying what it is and whether it is viewed or edited.
            html.Div(
                id="details-title",
                style={"display": "none"},
            ),
            html.Div(id="details-problems"),
            # Only redrawn when something is picked: the first study after
            # a start takes seconds (the worker imports the backend), and
            # the old one must not look like the new one. Not while a
            # callback inside the pane works (a report has its own wheel).
            dcc.Loading(
                html.Div(id="details"),
                type="dot",
                delay_show=300,
                target_components={"details": "children"},  # type: ignore[arg-type]
            ),
            dcc.Loading(html.Div(id="validate-view"), type="dot"),
            dcc.Loading(html.Div(id="preview-view"), type="dot"),
            html.Pre(id="inspect", className="qs-pre", style={"display": "none"}),
        ],
    )


def chip(status: str) -> html.Span:
    """A status chip in the status's own colours."""
    fg, bg = theme.STATUS_COLORS.get(status, ("#37474f", "#eceff1"))
    return html.Span(
        shown(status), className="qs-chip", style={"color": fg, "background": bg}
    )


def _title(words: dict, key: str, fallback: str) -> str:
    word = words.get(key, fallback)
    return word[:1].upper() + word[1:]


def runner_banner(snap: dict) -> Any:
    """One line on the runner."""
    runner = snap.get("runner") or {}
    status = runner.get("status", "idle")
    colour = theme.RUN_COLORS.get(status, theme.MUTED)
    parts: list[Any] = [html.B(f"Runner {status}", style={"color": colour})]
    if runner.get("alive") and runner.get("current"):
        parts.append(f"  -- now on {runner['current']}")
    if runner.get("stop_requested"):
        parts.append("  -- stop requested")
    if runner.get("message") and (
        runner.get("alive") or status in ("error", "aborted")
    ):
        # A finished runner's last "waiting for ..." is history, not news.
        message = runner["message"]
        parts.append(
            html.Span(
                f"  ({message})",
                title=(
                    "A study open in an editor is not started, and the queue "
                    "behind it waits, until the edit is saved or closed (Done "
                    "editing, or leaving Edit for next rounds)."
                    if "edit" in message
                    else ""
                ),
                style=(
                    {"textDecoration": "underline dotted"} if "edit" in message else {}
                ),
            )
        )
    if not runner.get("alive") and runner.get("finished"):
        parts.append(html.Span(f"  ended {runner['finished']}", className="qs-muted"))
    if runner.get("elsewhere"):
        parts.append(
            html.Span(
                f"  -- {runner['elsewhere']}",
                style={"color": theme.RUN_COLORS.get("running", theme.MUTED)},
            )
        )
    problems = snap.get("catalog_problems") or []
    if problems:
        # A template or study sequence that cannot be read is missing from
        # the Add menu; say why rather than let it vanish.
        return html.Div(
            [
                html.Div(parts),
                html.Div(
                    className="qs-problems",
                    children=[
                        html.B("Not in the Add menu: "),
                        html.Ul([html.Li(p) for p in problems[:8]]),
                    ],
                ),
            ]
        )
    return html.Div(parts)


#: The dependency column beside the queue: pixels per lane, and how far
#: down a row its dot sits (level with the study's name).
LANE_PX = 12
LANE_NODE_Y = 16


def dependency_lanes(rows: list[dict]) -> tuple[int, list[dict]]:
    """The lines beside the queue from each study to the queued studies
    that wait for it (``needs``): how many lanes, and per row the
    ``segments`` ``(lane, "top" | "bottom", colour)`` and the ``nodes``
    ``(lane, "needed" | "waits", colour)`` drawn in it.

    A need implied by another (a sequence's study needs every one before
    it) gets no line of its own: the chain shows it. Each line takes the
    innermost lane free over its rows, the shorter lines first; lines
    that only meet at a study share one, so a chain is one line.
    ``colour``: one per chain -- studies linked by needs, directly or
    through others -- in the order they first appear
    (``theme.DEPENDENCY_COLORS``, round again past the last), and red
    for a line from a study queued after the one waiting for it.
    """
    index = {row["id"]: i for i, row in enumerate(rows)}
    direct = [
        [index[n] for n in row.get("needs") or [] if n in index and index[n] != j]
        for j, row in enumerate(rows)
    ]
    reach: dict[int, set[int]] = {}

    def ancestors(j: int, seen: frozenset = frozenset()) -> set[int]:
        if j not in reach:
            found: set[int] = set()
            for i in direct[j]:
                if i not in seen:  # a cycle is a problem the row shows
                    found |= {i} | ancestors(i, seen | {j})
            reach[j] = found
        return reach[j]

    edges = [
        (i, j)
        for j, needed in enumerate(direct)
        for i in needed
        if not any(i in ancestors(k) for k in needed if k != i)
    ]
    # The chains: the studies linked by needs, numbered from the top.
    group = list(range(len(rows)))

    def root(r: int) -> int:
        while group[r] != r:
            group[r] = group[group[r]]
            r = group[r]
        return r

    for i, j in edges:
        group[root(max(i, j))] = root(min(i, j))
    chains: dict[int, int] = {}
    for i, j in sorted(edges, key=min):
        chains.setdefault(root(i), len(chains))
    palette = theme.DEPENDENCY_COLORS
    taken: list[list[tuple[int, int]]] = []
    out: list[dict] = [{"segments": [], "nodes": [], "notes": []} for _ in rows]
    for i, j in sorted(edges, key=lambda e: (abs(e[1] - e[0]), min(e), e)):
        a, b = min(i, j), max(i, j)
        for lane, used in enumerate(taken):
            if all(b <= c or d <= a for c, d in used):
                used.append((a, b))
                break
        else:
            taken.append([(a, b)])
            lane = len(taken) - 1
        colour = (
            theme.STATUS_COLORS["failed"][0]
            if i > j
            else palette[chains[root(i)] % len(palette)]
        )
        out[a]["segments"].append((lane, "bottom", colour))
        out[b]["segments"].append((lane, "top", colour))
        for r in range(a + 1, b):
            out[r]["segments"] += [(lane, "top", colour), (lane, "bottom", colour)]
        out[i]["nodes"].append((lane, "needed", colour))
        out[j]["nodes"].append((lane, "waits", colour))
        # What the line means, on hover over this row's part of it.
        needed, waiting = rows[i]["id"], rows[j]["id"]
        if i > j:
            out[j]["notes"].append(
                f"RED: waits for {needed} (#{i + 1}), which is queued BELOW it. "
                f"It cannot run until {needed} has run, so the runner passes it "
                f"over until then (the studies after it still run). Fix: move it "
                f"below #{i + 1}, or {needed} above it."
            )
            out[i]["notes"].append(
                f"RED: {waiting} (#{j + 1}) waits for this study but is queued "
                f"above it; it runs only after this one. Move this one above "
                f"#{j + 1} to keep the order."
            )
        else:
            out[j]["notes"].append(
                f"waits for {needed} (#{i + 1}): runs only once that has run "
                "successfully"
            )
            out[i]["notes"].append(
                f"{waiting} (#{j + 1}) waits for this study (it uses what this "
                "one writes back, or its results)"
            )
    return len(taken), out


def _lanes_cell(lanes: int, marks: dict) -> Any:
    """A row's part of the dependency lines: a vertical line per lane,
    a dot where it meets a study, an arrowhead into the study waiting."""
    children = []
    for lane, part, colour in sorted(set(marks["segments"])):
        children.append(
            html.Div(
                className="qs-lane",
                style={
                    "left": f"{lane * LANE_PX + LANE_PX // 2 - 1}px",
                    **(
                        {"top": "0", "height": f"{LANE_NODE_Y}px"}
                        if part == "top"
                        else {"top": f"{LANE_NODE_Y}px", "bottom": "0"}
                    ),
                    "background": colour,
                },
            )
        )
    for lane, kind, colour in sorted(set(marks["nodes"])):
        left = lane * LANE_PX + LANE_PX // 2
        if kind == "waits":
            children.append(
                html.Div(
                    className="qs-lane-arrow",
                    style={"left": f"{left - 4}px", "borderTopColor": colour},
                )
            )
        children.append(
            html.Div(
                className="qs-lane-node",
                style={"left": f"{left - 4}px", "background": colour},
            )
        )
    notes = marks.get("notes") or []
    return html.Td(
        children,
        className="qs-lanes",
        title="\n".join(notes)
        or "a line from each study to the queued studies that wait for it",
        style={
            "width": f"{lanes * LANE_PX}px",
            "minWidth": f"{lanes * LANE_PX}px",
            **({"cursor": "help"} if notes else {}),
        },
    )


def queue_table(snap: dict, selected: dict | None) -> Any:
    """One row per queued study, in run order; rows can be dragged.
    Beside them, a line from each study to the ones that wait for it."""
    words = snap.get("words") or {}
    rows = snap.get("rows") or []
    multi = bool(snap.get("multi"))
    lanes, marks = dependency_lanes(rows)
    variables = _has_variables(rows)
    pictures = any(r.get("pictures") for r in rows)
    head = html.Tr(
        [
            *(
                [
                    html.Th(
                        "",
                        className="qs-lanes",
                        title="a line from each study to the queued studies "
                        "that wait for it (arrowhead); red: queued before "
                        "the study it waits for",
                    )
                ]
                if lanes
                else []
            ),
            html.Th("#", className="qs-num"),
            *([html.Th("Project")] if multi else []),
            html.Th(_title(words, "sequence", "study sequence")),
            html.Th(
                # Short: the column is as narrow as its "R1", "Q2".
                _title(words, "subject", "subject"),
                title="the template's input: what the study's template was "
                "filled in with (listed under Projects)",
            ),
            html.Th(_title(words, "task", "task")),
            html.Th(
                "Simulations",
                title="what the study solves: HFSS eigenmode (frequencies, "
                "nonlinearities, decay through ports), Q3D (capacitances, a "
                "decay into a line, a charge line's T1)",
            ),
            *(
                [
                    html.Th(
                        "design_var → opt_target",
                        title="the design variables the study changes: one it "
                        "tunes with its opt target under it (the mode(s) and "
                        "what is tuned of them), one it sweeps alone; empty: "
                        "simulation only",
                    )
                ]
                if variables
                else []
            ),
            *(
                [
                    html.Th(
                        "Pre-render",
                        title="what the study simulates, drawn when it was "
                        "queued: click one to see it large",
                    )
                ]
                if pictures
                else []
            ),
            html.Th(""),
        ]
    )
    body = []
    picked = (
        (selected or {}).get("key") if (selected or {}).get("kind") == "queue" else None
    )
    places = loop_places(snap)
    loops = {r["key"]: r for r in snap.get("loops") or []}
    width = 6 + sum(map(bool, (multi, lanes, variables, pictures)))
    headed: set[str] = set()
    # A running loop between its studies (none queued or running) heads
    # the queue: it is where the runner is.
    for key, place in places.items():
        if place == "queue" and not any(
            _row_loop_key(r["id"], r.get("loop_id")) == key for r in rows
        ):
            body.append(_loop_header(loops[key], width, selected))
            headed.add(key)
    for row, mark in zip(rows, marks):
        key = _row_loop_key(row["id"], row.get("loop_id"))
        if key and key in loops and key not in headed:
            body.append(_loop_header(loops[key], width, selected))
            headed.add(key)
        body.append(
            html.Tr(
                className="qs-row",
                style=(
                    {"background": theme.SELECTED_BG} if row["id"] == picked else {}
                ),
                draggable="true",
                **{"data-step": row["id"]},
                children=[
                    *([_lanes_cell(lanes, mark)] if lanes else []),
                    html.Td(str(row["n"]), className="qs-muted qs-num"),
                    *(
                        [html.Td(row.get("project", ""), className="qs-small")]
                        if multi
                        else []
                    ),
                    html.Td(
                        row.get("sequence", ""),
                        title=row.get("sequence_name", ""),
                    ),
                    html.Td(row.get("subject", "")),
                    # Selecting is on this cell, not the row: a click on a
                    # row's own buttons must not also select it -- two
                    # callbacks writing ``selected`` at once make Dash drop
                    # the older response whole, message and all.
                    html.Td(
                        _study_cell(
                            row,
                            _campaign_tag(row.get("campaign")),
                            _by_tag(row),
                            _type_tag(row),
                            _measure_tag(row),
                            _loop_study_tag(row),
                            _editing_tag(row),
                            _waits_tag(row),
                            _code_tag(row),
                        ),
                        id={"type": "qrow", "index": row["id"]},
                        className="qs-pick",
                        n_clicks=0,
                    ),
                    html.Td(_simulations_cell(row), className="qs-small"),
                    *(
                        [html.Td(_variables_cell(row), className="qs-small")]
                        if variables
                        else []
                    ),
                    *([html.Td(_picture_cell(row))] if pictures else []),
                    html.Td(_actions(row, row["n"] == 1, row["n"] == len(rows))),
                ],
            )
        )
    if not body:
        body = [
            html.Tr(
                html.Td(
                    "The queue is empty. Add a study or a " "study sequence below.",
                    colSpan=width,
                    className="qs-muted",
                )
            )
        ]
    return html.Table(
        className="qs-table", children=[html.Thead(head), html.Tbody(body)]
    )


def _actions(row: dict, first: bool, last: bool) -> Any:
    def icon(action, text, title, disabled=False):
        return html.Button(
            text,
            id={"type": "act", "action": action, "index": row["id"]},
            className="qs-icon",
            title=title,
            n_clicks=0,
            disabled=disabled,
        )

    return html.Span(
        [
            icon("up", "↑", "move up", first),
            icon("down", "↓", "move down", last),
            icon("park", "⏸", "put on hold: out of the queue until queued again"),
            icon(
                "remove",
                "✕",
                "take out of the queue (kept in " "out/removed/)",
            ),
        ]
    )


def held_table(snap: dict, selected: dict | None) -> Any:
    """The studies on hold: not run until moved to the queue."""
    rows = snap.get("held") or []
    multi = bool(snap.get("multi"))
    picked = (
        (selected or {}).get("key") if (selected or {}).get("kind") == "hold" else None
    )
    if not rows:
        return html.Div(
            "Nothing on hold.", className="qs-muted", style={"margin": "4px 0"}
        )
    body = []
    variables = _has_variables(rows)
    pictures = any(r.get("pictures") for r in rows)
    for row in rows:

        def icon(action, text, title, row=row):
            return html.Button(
                text,
                id={"type": "act", "action": action, "index": row["id"]},
                className="qs-icon",
                title=title,
                n_clicks=0,
            )

        body.append(
            html.Tr(
                className="qs-row",
                style=(
                    {"background": theme.SELECTED_BG} if row["id"] == picked else {}
                ),
                children=[
                    *(
                        [html.Td(row.get("project", ""), className="qs-small")]
                        if multi
                        else []
                    ),
                    html.Td(row.get("subject", "")),
                    html.Td(
                        _study_cell(
                            row,
                            _campaign_tag(row.get("campaign")),
                            _by_tag(row),
                            _type_tag(row),
                            _measure_tag(row),
                            _loop_study_tag(row),
                            _editing_tag(row),
                            _waits_tag(row),
                        ),
                        id={"type": "hrow", "index": row["id"]},
                        className="qs-pick",
                        n_clicks=0,
                    ),
                    html.Td(_simulations_cell(row), className="qs-small"),
                    *(
                        [html.Td(_variables_cell(row), className="qs-small")]
                        if variables
                        else []
                    ),
                    *([html.Td(_picture_cell(row))] if pictures else []),
                    html.Td(
                        html.Span(
                            [
                                icon(
                                    "unpark",
                                    "▶",
                                    "queue it: move it to the end of the queue",
                                ),
                                icon("remove", "✕", "remove (kept in out/removed/)"),
                            ]
                        )
                    ),
                ],
            )
        )
    return html.Table(className="qs-table", children=[html.Tbody(body)])


def running_title(snap: dict) -> str:
    """The Running section's title, with its count."""
    return f"Running ({len(snap.get('running') or [])})"


def completed_table(snap: dict, selected: dict | None, running: bool = False) -> Any:
    """The latest completed studies, newest first; with ``running``, the
    studies still running (no Requeue: they have not ended)."""
    rows = snap.get("running" if running else "completed") or []
    multi = bool(snap.get("multi"))
    picked = (
        (selected or {}).get("key")
        if (selected or {}).get("kind") == "completed"
        else None
    )
    body = []
    places = loop_places(snap)
    loops = {r["key"]: r for r in snap.get("loops") or []}
    width = 5 if multi else 4
    headed: set[str] = set()
    for row in rows:
        key = _row_loop_key(row["name"], row.get("loop_id"))
        if key and key in loops:
            if running:
                if key not in headed:
                    body.append(_loop_header(loops[key], width, selected))
                    headed.add(key)
            else:
                # A loop's studies are listed under its row, not here;
                # an ended loop is one entry, where its newest study was.
                if places.get(key) == "completed" and key not in headed:
                    body.append(_loop_header(loops[key], width, selected))
                    headed.add(key)
                continue
        body.append(
            html.Tr(
                className="qs-row",
                style=(
                    {"background": theme.SELECTED_BG} if row["name"] == picked else {}
                ),
                children=[
                    html.Td(row.get("started", ""), className="qs-small"),
                    *(
                        [html.Td(row.get("project", ""), className="qs-small")]
                        if multi
                        else []
                    ),
                    html.Td(chip(row.get("status", "?"))),
                    html.Td(
                        [
                            row.get("id", ""),
                            html.Br(),
                            html.Span(
                                row.get("message", "")[:120],
                                className="qs-small",
                            ),
                            *_campaign_tag(row.get("campaign")),
                            *_by_tag(row),
                            *_measure_tag(row),
                            *_loop_study_tag(row),
                        ],
                        id={"type": "crow", "index": row["name"]},
                        className="qs-pick",
                        n_clicks=0,
                    ),
                    html.Td(
                        []
                        if running
                        else html.Button(
                            "Requeue",
                            id={"type": "requeue", "index": row["name"]},
                            className="qs-btn qs-btn-small",
                            n_clicks=0,
                        )
                    ),
                ],
            )
        )
    if not running:
        # Ended loops whose studies are older than the list shows.
        for key, place in places.items():
            if place == "completed" and key not in headed:
                body.append(_loop_header(loops[key], width, selected))
    if not body:
        body = [
            html.Tr(
                html.Td(
                    "Nothing is running." if running else "Nothing has run yet.",
                    colSpan=5 if multi else 4,
                    className="qs-muted",
                )
            )
        ]
    head = html.Tr(
        [
            html.Th("Started"),
            *([html.Th("Project")] if multi else []),
            html.Th("Status"),
            html.Th("Study"),
            html.Th(""),
        ]
    )
    return html.Table(
        className="qs-table", children=[html.Thead(head), html.Tbody(body)]
    )


def section_titles(snap: dict) -> tuple:
    """The Queue, On hold and Completed titles with their counts, and
    the line of links to them at the top of the shared queue."""
    places = loop_places(snap)
    listed = len(snap.get("completed") or [])
    total = snap.get("completed_total") or listed
    counts = (
        len(snap.get("rows") or []),
        len(snap.get("held") or []),
        sum(1 for r in snap.get("completed") or [] if not r.get("loop_id"))
        + sum(1 for p in places.values() if p == "completed"),
    )
    titles = (
        f"Queue ({counts[0]})",
        f"On hold ({counts[1]})",
        (
            f"Completed (latest {listed} of {total})"
            if total > listed
            else f"Completed ({counts[2]})"
        ),
    )
    jump: list[Any] = []
    if snap.get("running"):
        jump.append(html.A(running_title(snap), href="#title-running"))
    for title, target in zip(titles, ("title-queue", "title-hold", "title-completed")):
        if jump:
            jump.append(" \u00b7 ")
        jump.append(html.A(title, href=f"#{target}"))
    return (*titles, jump)


#: What each study type means, on hover of its tag.
STUDY_TYPE_HOVER = {
    "Parameter sweep": "one solve per value of its sweep setting, one "
    "iteration each; nothing is written back (an analysis may fit the points)",
    "Single iteration": "one solve, nothing is stepped: it says how far each "
    "target is (iterations: 1). Simulation only has no target at all",
}


def _type_tag(row: dict) -> list:
    """A study's type: the project's optimization with its iterations, a
    parameter sweep or a single iteration (``engine/job.py``
    ``study_type``); then its other settings (a time limit, say)."""
    kind = row.get("study_type")
    if not kind:
        return []
    steps = row.get("iterations")
    tuned = kind not in (SWEEP_TYPE, SINGLE_TYPE)
    return [
        html.Span(
            kind + (f" · {steps} iterations" if tuned and steps else ""),
            className="qs-tag qs-tag-type",
            title=STUDY_TYPE_HOVER.get(
                kind,
                "steps its design variables towards the targets, an iteration "
                "a solve (its iterations, else the project's)",
            ),
        ),
        *(
            [
                html.Span(
                    row["settings"],
                    className="qs-tag qs-tag-type",
                    title="the study's other settings",
                )
            ]
            if row.get("settings")
            else []
        ),
    ]


def _measure_tag(row: dict) -> list:
    """A study queued simulation only: nothing is judged or written back."""
    if not row.get("simulation_only"):
        return []
    return [
        html.Span(
            "simulation only",
            className="qs-tag qs-tag-by",
            title=SIMULATION_ONLY_HELP,
        )
    ]


def _by_tag(row: dict) -> list:
    """Who queued it from outside the GUI, with why on hover; a study
    added here shows its why alone."""
    if not row.get("added_by"):
        if row.get("why"):
            return [
                html.Br(),
                html.Span(
                    f"why: {row['why']}",
                    className="qs-tag qs-tag-by",
                    title=row["why"],
                ),
            ]
        return []
    return [
        html.Br(),
        html.Span(
            f"by {row['added_by']}",
            className="qs-tag qs-tag-by",
            title=row.get("why") or "no reason given",
        ),
    ]


def _code_tag(row: dict) -> list:
    """A study of a sequence held because the code changed under it."""
    if not row.get("code_hold"):
        return []
    return [
        html.Br(),
        html.Span(
            "code changed: continue or restart?",
            className="qs-tag qs-tag-code",
            title=row["code_hold"],
        ),
    ]


def _waits_tag(row: dict) -> list:
    """The studies it needs that have not run successfully yet."""
    if not row.get("waits_for"):
        return []
    return [
        html.Br(),
        html.Span(
            f"waits for {row['waits_for']}",
            className="qs-tag qs-tag-waits",
            title="it runs once these have run successfully; the studies "
            "after it move up meanwhile",
        ),
    ]


#: Hover of a study being edited: the queue pauses at it.
EDIT_HOVER = (
    "The runner does not start this study while it is being edited, and the "
    "studies after it in the queue wait too; the studies before it run as usual."
)

#: Hover of a loop study held while it is edited for the next rounds.
HOLD_HOVER = "The runner does not start this study while it is open in Edit for next rounds, and the studies after it in the queue wait too. Save there (it is then remade with the edits and runs) or leave that view (it runs as it is)."


def _editing_tag(row: dict) -> list:
    """Who is editing a study, as a tag ([] for no one): the queue waits
    at it (it and the studies after it), which it says; so for a loop
    study open in Edit for next rounds."""
    if row.get("loop_held"):
        return [
            html.Br(),
            html.Span(
                "\u23f8 held: {} is open in Edit for next rounds ({}); the "
                "queue waits".format(*(row["loop_held"].split("|", 1) + [""])[:2]),
                className="qs-tag qs-tag-editing",
                title=HOLD_HOVER,
            ),
        ]
    if row.get("self_edit"):
        return [
            html.Br(),
            html.Span(
                "\u270e you are editing it: the queue waits here until Done editing",
                className="qs-tag qs-tag-editing",
                title=EDIT_HOVER,
            ),
        ]
    if not row.get("editing"):
        return []
    return [
        html.Br(),
        html.Span(
            f"\u270e being edited by {row['editing']}: the queue waits here",
            className="qs-tag qs-tag-editing",
            title="Edit is blocked here until they are done. " + EDIT_HOVER,
        ),
    ]


def _campaign_tag(campaign: str | None) -> list:
    """A study's campaign as a small tag on its own line ([] for none)."""
    if not campaign:
        return []
    return [html.Br(), html.Span(f"campaign {campaign}", className="qs-tag")]


def campaign_options(snap: dict) -> list[dict]:
    """The campaigns a study can be made in, by key."""
    multi = bool(snap.get("multi"))
    return [
        {
            "label": (f"{c['project']} / " if multi else "") + c["key"],
            # Two projects may both have a campaign of this name.
            "value": f"{c['project']}::{c['key']}" if multi else c["key"],
        }
        for c in snap.get("campaigns") or []
    ]


def duration(minutes: float) -> str:
    """``5 s``, ``3 min``, ``1.5 h``: a time per iteration, readable."""
    if minutes < 1:
        return f"{minutes * 60:.0f} s"
    if minutes < 90:
        return f"{minutes:g} min"
    return f"{minutes / 60:.1f} h"


def plural(word: str, n: int | None = None) -> str:
    """``study`` -> ``studies``, ``experiment`` -> ``experiments``."""
    if n == 1:
        return word
    if word.endswith("y") and word[-2:-1] not in tuple("aeiou"):
        return word[:-1] + "ies"
    return word + "s"


def add_options(snap: dict) -> list[dict]:
    """The Add menu: every study, then every study sequence."""
    words = snap.get("words") or {}
    task_word = _title(words, "task", "task")
    sequence_word = _title(words, "sequence", "study sequence")
    options = []
    for item in snap.get("catalog") or []:
        if item["kind"] == "task":
            minutes = item.get("minutes")
            eta = f", ~{duration(minutes)}/iteration" if minutes else ""
            label = f"{task_word}: {item['label']} ({item['key']}{eta})"
        else:
            label = (
                f"{sequence_word}: {item['label']} "
                f"({item['count']} {plural(words.get('task', 'task'), item['count'])})"
            )
            if item.get("loop"):
                label = (
                    f"loop: {item['label']} ({item['count']} "
                    f"{plural(words.get('task', 'task'), item['count'])} a round)"
                )
        options.append({"label": label, "value": f"{item['kind']}:{item['key']}"})
    return options


def add_needs_options(snap: dict, choice: str | None, picked=()) -> list[dict]:
    """What the Add bar's pick can wait for: the studies running, queued or
    on hold and the loops that have not ended, of its project. One of
    ``picked`` that has run or gone meanwhile stays: the pick would
    otherwise be added without waiting for it."""
    multi = bool(snap.get("multi"))
    key = (choice or "").partition(":")[2]
    project = key.partition("/")[0] if multi else ""
    if multi and not project:
        return []

    def mine(full: str) -> bool:
        return not multi or full.startswith(f"{project}/")

    def ran(row: dict) -> str:  # a/x-1_2026-...: a/x-1
        id_ = row["id"].partition(" ")[0]
        return f"{row['name'].partition('/')[0]}/{id_}" if multi else id_

    offered: dict[str, str] = {}
    for full, where in (
        *(
            (r["key"], f"loop {r.get('label', '')}".strip())
            for r in snap.get("loops") or []
            if r.get("active")
        ),
        *((ran(r), "running") for r in snap.get("running") or []),
        *((r["id"].replace("@hold/", ""), "queued") for r in snap.get("rows") or []),
        *((r["id"].replace("@hold/", ""), "on hold") for r in snap.get("held") or []),
    ):
        offered.setdefault(full, where)
    done = {ran(r) for r in snap.get("completed") or []}
    for full in picked or ():
        offered.setdefault(full, "has run" if full in done else "not in the queue")
    return [
        {"label": f"{full.rpartition('/')[2]} ({where})", "value": full}
        for full, where in offered.items()
        if mine(full)
    ]


def add_note(choice: str | None) -> str:
    """What the Add bar's pick does unless it is changed: a study made of
    a template has no write back and no checks."""
    if (choice or "").partition(":")[0] != "task":
        return ""
    return (
        "A study added on its own writes nothing back, has no checks, and stops "
        "the runner if it fails: change that in its study settings."
    )


def details(data: dict | None, words: dict, editing: bool = False) -> Any:
    """The selected study: its job.yaml fields and its files, inspected
    (read only) or, for a study not run yet, ``editing``."""
    if not data:
        return html.Div()  # the hint and the New buttons are above
    can_edit = data["kind"] in ("queue", "hold")
    editable = can_edit and editing
    job = data.get("job") or {}
    task_word = words.get("task", "task")
    head = [
        html.Div(
            className="qs-bar",
            style={"margin": "0 0 2px", "flexWrap": "nowrap"},
            children=[
                html.H3(
                    (
                        f"{data['key'].rsplit('/', 1)[-1]} (on hold)"
                        if data["kind"] == "hold"
                        else data["key"]
                    ),
                    style={"margin": "0", "wordBreak": "break-all"},
                    title=data.get("folder", ""),
                ),
                html.Button(
                    "📂 Open folder",
                    id="btn-open-folder",
                    className="qs-btn qs-btn-small",
                    style={"whiteSpace": "nowrap"},
                    title="open the study's folder in Explorer: "
                    + data.get("folder", ""),
                ),
            ],
        ),
        html.Div(
            f"{task_word} {job.get(task_word, job.get('task', ''))}"
            f"  --  {job.get('generated_by', '')}",
            className="qs-muted",
        ),
        *(
            [
                html.Div(
                    [
                        html.B(f"Added by {job['added_by']}"),
                        f": {job['why']}" if job.get("why") else " (no reason given)",
                    ],
                    className="qs-by",
                )
            ]
            if job.get("added_by")
            else []
        ),
    ]
    parts = [_mode_bar(data, editable), *head]
    if can_edit:
        parts.append(
            _job_form(
                job,
                data.get("settings_keys") or (),
                data.get("campaigns"),
                disabled=not editable,
                variables=data.get("sweep_variables") or {},
                optimization=data.get("optimization") or "Optimization",
                check_names=data.get("check_names") or (),
                checks_off=data.get("checks_off"),
                files=[f.get("name") for f in data.get("files") or []],
                choices=data.get("analysis_choices"),
                waitable=data.get("waitable"),
            )
        )
    else:
        parts.append(_result_view(data))
    tabs = []
    for spec in data.get("files") or []:
        tabs.append(
            dcc.Tab(
                label=spec["label"],
                value=spec["name"],
                # One pane per file, so creating or deleting this file
                # redraws this pane alone, not the editors of the others.
                children=[
                    html.Div(
                        id={"type": "file-pane", "name": spec["name"]},
                        children=form_layout.file_form(spec, editable),
                    )
                ],
            )
        )
    if data["kind"] == "completed":
        tabs.append(
            dcc.Tab(
                label="result.json",
                value="result.json",
                children=[
                    html.Pre(
                        json.dumps(data.get("result") or {}, indent=1, default=str),
                        className="qs-pre qs-file",
                    )
                ],
            )
        )
    parts.append(
        dcc.Tabs(
            id="file-tabs",
            value=(data.get("files") or [{"name": "result.json"}])[0]["name"],
            children=tabs,
            className="qs-tabs",
        )
    )
    buttons: list[Any] = []
    if can_edit:
        buttons.append(
            html.Button(
                "As JSON",
                id="btn-inspect",
                className="qs-btn",
                title="the study as the runner will read it",
            )
        )
    if can_edit:
        buttons.append(
            html.Button(
                "Validate",
                id="btn-validate",
                className="qs-btn qs-btn-primary",
                title="check, as the runner will, that everything resolves: "
                "its files read, its objects build, the names it gives are "
                "in the design, its targets and values are there (no solve; "
                "a few seconds)",
            )
        )
    buttons.append(
        html.Button(
            "Pre-render",
            id="btn-preview",
            className="qs-btn",
            title="draw what each simulation of this study holds (its "
            "components, with the airbridges the solve adds), the chip "
            "built with the design variables it would fetch now (a few "
            "seconds)",
        )
    )
    task = str(job.get(words.get("task", "task"), job.get("task", "")))
    suggestion = "_".join(reversed(task.split(".", 1))).lower()
    # One control: Save on its left, the new template's name in its right
    # part (an input cannot sit inside a real button: a click into it
    # would press it).
    edge = "1px solid #90a4ae"
    buttons.append(
        html.Span(
            [
                html.Button(
                    "Save as template",
                    id="btn-save-template",
                    className="qs-btn",
                    style={
                        "borderRadius": "6px 0 0 6px",
                        "border": edge,
                        "margin": "0",
                    },
                ),
                dcc.Input(
                    id="tpl-name",
                    value=f"{suggestion}_tpl" if suggestion else "",
                    placeholder="new template's name",
                    style={
                        "width": "170px",
                        "border": edge,
                        "borderLeft": "none",
                        "borderRadius": "0 6px 6px 0",
                        "padding": "4px 8px",
                        "margin": "0",
                    },
                ),
            ],
            title="Save as template: this study, with your edits, is kept as a "
            "new template ministudies/<name>.yaml, to queue again from the Add "
            "menu. Its opt targets that differ from the project's are kept in "
            "it, local; the project's are not changed. The "
            "name is suggested from the study's kind and input; change it "
            "freely.",
            style={"display": "inline-flex", "alignItems": "stretch"},
        )
    )
    parts.append(html.Div(className="qs-bar", children=buttons))
    return html.Div(parts)


def _setting_names(job: dict, keys) -> list[str]:
    # "sweep" and "timeout_hours" are the engine's own settings: any
    # study can be made a sweep or given a time limit.
    keys = list(keys or [])
    keys += [k for k in ("sweep", "timeout_hours") if k not in keys]
    return list(keys) + sorted(k for k in (job.get("settings") or {}) if k not in keys)


def _setting_text(value) -> str:
    """A setting as YAML that reads back the same (a list or mapping in
    flow style; text such as "on" quoted, not read back as true)."""
    if value is None:
        return ""
    text = yaml.safe_dump(
        value, default_flow_style=True, width=10**6, allow_unicode=True
    ).strip()
    return text[: -len("...")].strip() if text.endswith("...") else text


def _mode_bar(data: dict, editing: bool) -> Any:
    """Whether the study is inspected or edited, and the button that
    changes it: Edit (not run yet), Done editing, or Edit copy (run)."""
    key = data["key"]
    if data["kind"] == "completed":
        return html.Div(
            className="qs-mode qs-mode-inspect",
            children=[
                html.Span([html.B("Inspecting"), " -- it has run, so it is read only"]),
                html.Button(
                    "Edit copy",
                    id="btn-edit-copy",
                    className="qs-btn qs-btn-primary",
                    title="make a new study, a copy of this one as it was "
                    "queued, on hold: edit it there, then add it to the queue",
                ),
            ],
        )
    if not editing:
        return html.Div(
            className="qs-mode qs-mode-inspect",
            children=[
                html.Span([html.B("Inspecting"), " -- read only"]),
                html.Button(
                    "Edit",
                    id={"type": "editmode", "index": "edit"},
                    className="qs-btn qs-btn-primary",
                    n_clicks=0,
                    title=(
                        "change its MiniStudy and its opt targets"
                        if data["kind"] == "template"
                        else "change its settings and files (it has not run yet)"
                    ),
                ),
            ],
        )
    buttons = [
        html.Button(
            "Done editing",
            id={"type": "editmode", "index": "done"},
            className="qs-btn",
            n_clicks=0,
            title="back to read only (asks first if something is not saved)",
        )
    ]
    if data["kind"] == "hold":
        buttons.append(
            html.Button(
                "Add to queue ▶",
                # Not "unpark": the study's row has that id, and two
                # components with one id leave the row's ▶ dead.
                id={"type": "act", "action": "unpark-bar", "index": key},
                className="qs-btn qs-btn-primary",
                n_clicks=0,
                title="move it to the end of the queue (save your edits first)",
            )
        )
    if data["kind"] == "template":
        buttons.insert(
            0,
            html.Button(
                "Save template",
                id={"type": "file-save", "name": "template"},
                className="qs-btn qs-btn-primary",
                n_clicks=0,
                title="check its studies as Validate would, then write its "
                "MiniStudy and its opt targets; asks first when "
                "an opt target of the project would change. Studies already "
                "made keep their own copy",
            ),
        )
    return html.Div(
        className="qs-mode qs-mode-edit",
        children=[
            html.Span(
                [
                    html.B("Editing"),
                    (
                        " -- nothing is written before Save template"
                        if data["kind"] == "template"
                        else " -- save each part before you leave"
                    ),
                ]
            ),
            html.Div(className="qs-bar", style={"margin": "0"}, children=buttons),
        ],
    )


#: What each field of a study's job.yaml means, shown on hover.
FIELD_HELP = {
    "iterations": (
        "How many times the study simulates and steps its design variables "
        "towards the targets. Each iteration is one solve; more iterations get "
        "closer to the targets but take longer. Empty: the project's default."
    ),
    "sweep": (
        "A parameter sweep: the study is solved once per point instead of "
        "being tuned. Pick a design variable and give its values (or from / "
        "to / points); several variables are stepped together, point i taking "
        "entry i of each, so their lists need one length. A value may be an "
        "=expression or =linspace(...). Each point is one iteration and "
        "nothing is written back; an analysis can fit the points (the Purcell "
        "filter's g from the anticrossing)."
    ),
    "study_type": (
        "What the study does. Optimization: it simulates, then steps its "
        "design variables towards the targets, an iteration a solve, for its "
        "iterations. Parameter sweep: one solve per value of the swept design "
        "variables, nothing stepped or written back. Single iteration: one "
        "solve, nothing stepped, its targets still judged (iterations: 1). "
        "To only simulate, with no target judged, switch its opt targets off."
    ),
    "timeout_hours": (
        "The most hours this study may take. Past it the study is cut off "
        '(Ansys is left alone) and has failed: "timed out after ... h". '
        "Empty: no limit."
    ),
    "seconds": "How long the demo's study takes (the demo backend only).",
    "nbr_passes": (
        "Adaptive mesh passes of each solve: more passes, a finer mesh, a "
        "more accurate result, a longer solve. Empty: the MiniStudy's own."
    ),
    "delta_f": (
        "Convergence of each solve's adaptive mesh (relative change in "
        "frequency between passes). Empty: the MiniStudy's own."
    ),
    "checks": (
        "What the study must pass to count as done: tick any, or none. A "
        "study that fails one counts as failed and writes nothing back (then "
        "on failure decides what the runner does). None ticked: done as soon "
        "as it has solved."
    ),
    "on_failure": (
        "What the runner does when this study fails (an error, a failed "
        "check, a time limit). abort: the runner stops right there -- this "
        "study is marked failed and nothing after it starts; the rest stays "
        "queued until you press Start again. continue: this study is marked "
        "failed and the runner goes on with the next one (a study that waits "
        "for this one keeps waiting until it is queued again and succeeds)."
    ),
    "save": (
        "Whether the design variables the study tuned are written into the "
        "design -- the project's design variables, or its campaign's -- so "
        "the studies after it start from them.\n"
        "no: it only reports what it found.\n"
        "when on target: every target must be within its tolerance (the "
        "on target check, ticked or not) and the ticked checks must pass; "
        "else the study counts as failed and writes nothing.\n"
        "always, off target too: for a coarse study that a later one goes on "
        "from. The ticked checks must still pass.\n"
        "A sweep never writes back."
    ),
    "needs": (
        "Studies that must have run successfully, and loops that must have "
        "ended on target, before this one may start (it uses what they wrote "
        "back, or their results). Until then the runner passes it over and "
        "runs the ones after it."
    ),
    "notes": "Your notes on this study: shown in the queue and in the report.",
    "campaign": (
        "The campaign this study belongs to: it reads and writes that "
        "campaign's own design variables, so trial values never reach the "
        "project's until the campaign is promoted. Empty: the project's own."
    ),
}


FIELD_HELP["analysis"] = study_fields.HELP

#: What each named check means (a project names its own:
#: ``backend.check_names()``).
CHECK_HELP = {
    "on_target": "every target within its tolerance at the end",
    "mode_identity": "each solved mode is the one intended (no swapped or "
    "spurious mode), checked on every iteration",
}

#: Write back's choices: ``save`` of ``job.yaml`` as the form has it.
SAVE_NO, SAVE_ON_TARGET = "no", "on target"
SAVE_OPTIONS = [
    {"label": "no", "value": SAVE_NO},
    {"label": "when on target", "value": SAVE_ON_TARGET},
    {"label": "always, off target too", "value": SAVE_ALWAYS},
]


def save_choice(save) -> str:
    """``save`` as the form has it."""
    if save == SAVE_ALWAYS:
        return SAVE_ALWAYS
    return SAVE_ON_TARGET if save else SAVE_NO


def save_from(choice: str | None) -> bool | str:
    """The form's choice as ``save``."""
    return SAVE_ALWAYS if choice == SAVE_ALWAYS else choice == SAVE_ON_TARGET


def save_field(ident: dict, save, disabled: bool = False) -> list:
    """Write back: its label and its choice."""
    return [
        html.Label("write back", title=_help("save"), style={"cursor": "help"}),
        html.Div(
            dcc.Dropdown(
                id=ident,
                options=SAVE_OPTIONS,
                value=save_choice(save),
                clearable=False,
                searchable=False,
                disabled=disabled,
            ),
            title=_help("save"),
            style={"minWidth": "200px"},
        ),
    ]


#: on failure's choices, said in the dropdown itself.
ON_FAILURE_OPTIONS = [
    {"label": "abort: stop the runner here", "value": "abort"},
    {"label": "continue: go on with the next study", "value": "continue"},
]


def checks_list(value) -> list[str]:
    """Checks as the form has them (a list), or as a file's text."""
    if isinstance(value, str):
        value = value.split(",")
    return [str(c).strip() for c in value or [] if str(c).strip()]


def checks_field(ident: dict, value, names, off=None, disabled=False) -> Any:
    """The checks to pick, one a line, each with what it asks. One that
    cannot pass here (``off``: ``{name: why}``) can only be taken off; one
    the project does not have is listed only where it is set."""
    picked, off = checks_list(value), off or {}
    options = []
    known = sorted(names or [], key=lambda n: (n != ON_TARGET, n))
    for name in [*known, *(c for c in picked if c not in known)]:
        if name not in known:
            about = "not a check of this project: take it off"
        else:
            about = CHECK_HELP.get(name, "")
            if name in off:
                about += f"{'. ' if about else ''}Would always fail: {off[name]}"
        options.append(
            {
                "label": html.Span(
                    [
                        html.B(f" {name.replace('_', ' ')}"),
                        html.Span(
                            f" -- {about}" if about else "", className="qs-muted"
                        ),
                    ]
                ),
                "value": name,
                "disabled": disabled or (name in off and name not in picked),
            }
        )
    if not options:
        return html.Span("this project has none", className="qs-muted qs-small")
    return html.Div(
        dcc.Checklist(id=ident, options=options, value=picked, className="qs-checks"),
        title=_help("checks"),
    )


def _help(name: str) -> str:
    return FIELD_HELP.get(
        name,
        f"{name}: a setting of this project's studies (its adapter's "
        "settings_keys); empty: the project's default",
    )


#: The study types besides the project's optimization (``study_type``).
SWEEP_TYPE, SINGLE_TYPE = "Parameter sweep", "Single iteration"


def study_type_options(optimization: str, keys) -> list[str]:
    """The study types the editor offers: Single iteration only where
    the project has an ``iterations`` setting."""
    out = [optimization, SWEEP_TYPE]
    if "iterations" in (keys or ()):
        out.append(SINGLE_TYPE)
    return out


def _job_form(
    job: dict,
    keys=(),
    campaigns=None,
    disabled: bool = False,
    variables=None,
    optimization: str = "Optimization",
    check_names=(),
    checks_off=None,
    files=(),
    choices=None,
    waitable=(),
) -> Any:
    def field(label, child, name=""):
        return html.Div(
            className="qs-field",
            title=_help(name) if name else None,
            children=[html.Label(label), child],
        )

    settings = job.get("settings") or {}
    kinds = study_type_options(optimization, keys)
    kind = study_type(
        settings, bool(job.get("simulation_only")), Words(optimization=optimization)
    )
    if kind not in kinds:
        kind = optimization
    picker = html.Div(
        className="qs-frow",
        title=_help("study_type"),
        children=[
            html.Label("study type", style={"cursor": "help"}),
            dcc.RadioItems(
                id="solve-type",
                options=[
                    {"label": f" {k}", "value": k, "disabled": disabled} for k in kinds
                ],
                value=kind,
                inline=True,
                inputStyle={"marginLeft": "10px"},
            ),
        ],
    )
    hidden = {"display": "none"}
    rows = [
        (
            html.Div(
                sweep_editor(settings.get("sweep"), variables or {}, disabled),
                id={"type": "solve-part", "name": "sweep"},
                style={} if kind == SWEEP_TYPE else hidden,
            )
            if name == "sweep"
            else html.Div(
                id={
                    "type": "solve-part" if name == "iterations" else "setting-row",
                    "name": name,
                },
                style=(hidden if name == "iterations" and kind != optimization else {}),
                className="qs-frow",
                title=_help(name),
                children=[
                    html.Label(name, style={"cursor": "help"}),
                    dcc.Input(
                        id={"type": "jf", "name": f"setting:{name}"},
                        value=_setting_text(settings.get(name)),
                        placeholder=(
                            "no limit" if name == "timeout_hours" else "project default"
                        ),
                        className="qs-input",
                        disabled=disabled,
                    ),
                ],
            )
        )
        for name in _setting_names(job, keys)
    ]
    declared = {
        name: spec
        for name, spec in (job.get("declared_outputs") or {}).items()
        if spec.get("analysis")
    }
    analysis = html.Div(
        className="qs-form",
        children=[
            study_fields.choices_store(choices or {}),
            study_fields.analysis_form(
                "ajf",
                0,
                study_fields.flow(job.get("analysis")),
                choices or {},
                disabled,
            ),
            (
                html.Div(
                    "gives "
                    + ", ".join(
                        name
                        + (f" ({spec['unit']})" if spec.get("unit") else "")
                        + (" \u00b1 error" if spec.get("error") else "")
                        for name, spec in sorted(declared.items())
                    ),
                    className="qs-small",
                )
                if declared
                else None
            ),
        ],
    )
    return html.Div(
        [
            html.H3("Study settings", className="qs-h"),
            html.Div(
                "Iterations, checks, write back, and how the queue treats the "
                "study."
                + (
                    " What is simulated, and how finely, is in the MiniStudy tab."
                    if "ministudy.yaml" in files
                    else ""
                ),
                className="qs-small",
            ),
            html.Div([html.B("How it is solved"), picker, *rows], className="qs-form"),
            analysis,
            html.Div(
                className="qs-field",
                children=[
                    html.Label(
                        "checks: tick what must hold for the study to count as done "
                        "(none: done once it has solved)",
                        title=_help("checks"),
                        style={"cursor": "help"},
                    ),
                    checks_field(
                        {"type": "jf", "name": "checks"},
                        job.get("checks"),
                        check_names,
                        checks_off,
                        disabled,
                    ),
                ],
            ),
            html.Div(
                className="qs-bar",
                children=[
                    html.Label(
                        "on failure",
                        title=_help("on_failure"),
                        style={"cursor": "help"},
                    ),
                    html.Div(
                        dcc.Dropdown(
                            id={"type": "jf", "name": "on_failure"},
                            options=ON_FAILURE_OPTIONS,
                            value=job.get("on_failure", "abort"),
                            clearable=False,
                            searchable=False,
                            disabled=disabled,
                        ),
                        title=_help("on_failure"),
                        style={"minWidth": "270px"},
                    ),
                    *save_field(
                        {"type": "jf", "name": "save"}, job.get("save"), disabled
                    ),
                ],
            ),
            field(
                "waits for",
                name="needs",
                child=dcc.Dropdown(
                    id={"type": "jf", "name": "needs"},
                    options=waitable or [],
                    value=list(job.get("needs") or []),
                    multi=True,
                    placeholder="nothing: it can run whenever its turn comes",
                    disabled=disabled,
                ),
            ),
            field(
                "notes",
                name="notes",
                child=dcc.Input(
                    id={"type": "jf", "name": "notes"},
                    value=job.get("notes", ""),
                    style={"width": "100%"},
                    disabled=disabled,
                ),
            ),
            html.Div(
                className="qs-bar",
                title=_help("campaign"),
                children=[
                    html.Label("campaign", style={"cursor": "help"}),
                    dcc.Dropdown(
                        id={"type": "jf", "name": "campaign"},
                        options=sorted(
                            set(campaigns or [])
                            | ({job["campaign"]} if job.get("campaign") else set())
                        ),
                        value=job.get("campaign") or None,
                        placeholder="none: the project's design variables",
                        style={"minWidth": "260px"},
                        disabled=disabled,
                    ),
                ],
            ),
            html.Button(
                "Save study settings",
                id="btn-save-job",
                className="qs-btn qs-btn-primary",
                style={"display": "none"} if disabled else {},
            ),
        ]
    )


def _points_table(points: list) -> Any:
    """A sweep's points: the swept values, the status, the modes measured."""
    swept = list((points[0].get("values") or {}).keys())
    rows = []
    for pt in points:
        params = pt.get("parameters") or {}
        kept = pt.get("units") or {}
        shown = []
        for k, v in sorted(params.items()):
            if not isinstance(v, (int, float)) or isinstance(v, bool):
                continue
            if str(k).endswith("_freq"):
                shown.append(f"{k} {v / 1e9:.5f} GHz")
            else:
                shown.append(f"{k} {v:.4g} {kept.get(k, '')}".rstrip())
        measured = (
            "; ".join(shown)
            if shown and pt.get("status") == "done"
            else str(pt.get("message") or pt.get("status") or "")
        )
        rows.append(
            html.Tr(
                [
                    html.Td(str(pt.get("point", ""))),
                    *[html.Td(str((pt.get("values") or {}).get(k, ""))) for k in swept],
                    html.Td(pt.get("status", "")),
                    html.Td(measured),
                ]
            )
        )
    return html.Div(
        className="qs-field",
        children=[
            html.Label(f"sweep points ({len(points)})"),
            html.Table(
                [
                    html.Tr(
                        [
                            html.Th("point"),
                            *[html.Th(k) for k in swept],
                            html.Th("status"),
                            html.Th("measured"),
                        ]
                    ),
                    *rows,
                ],
                className="qs-table",
            ),
        ],
    )


#: Rows of a file's changes shown; the command ``code`` prints them all.
CODE_LINES = 400


def _code_view(code: dict) -> Any:
    """What changed in the project's code since a study ran: a line, and
    when opened the table of the changed lines and where its copy is."""

    def cell(text: str | None, colour: str) -> Any:
        # Red or green behind a line that was, or is; nothing where none is.
        style = {"whiteSpace": "pre-wrap", "fontFamily": "monospace"}
        if text is not None:
            style["background"] = colour
        return html.Td(text or "", style=style)

    parts: list[Any] = []
    if code.get("versions"):
        parts.append(html.Div(f"Ran with {code['versions']}", className="qs-small"))
    if code.get("folder"):
        parts.append(
            html.Div(f"The code it ran with: {code['folder']}", className="qs-small")
        )
    if code.get("table"):
        parts.append(
            html.Div(f"Every change of the code: {code['table']}", className="qs-small")
        )
    rows = []
    for change in code.get("changes") or []:
        note = " (comments or layout only)" if change["text_only"] else ""
        for row, before, after in change["rows"][:CODE_LINES]:
            rows.append(
                html.Tr(
                    [
                        html.Td(change["file"] + note),
                        html.Td(row),
                        cell(before, "#fbdcdc"),
                        cell(after, "#d6f2dc"),
                    ]
                )
            )
        more = len(change["rows"]) - CODE_LINES
        if more > 0:
            rows.append(html.Tr([html.Td(change["file"]), html.Td(f"{more} more")]))
    if rows:
        head = ("file", "row", f"before ({code['before']})", "now")
        parts.append(
            html.Div(
                html.Table(
                    [html.Tr([html.Th(h) for h in head]), *rows], className="qs-table"
                ),
                style={"maxHeight": "420px", "overflow": "auto", "marginTop": "6px"},
            )
        )
    summary = f"Code: {code['summary']}"
    return html.Details(
        [html.Summary(html.B(summary) if code.get("design") else summary), *parts],
        className="qs-small",
        style={"margin": "6px 0"},
    )


def _result_view(data: dict) -> Any:
    res = data.get("result") or {}
    lines = [
        html.Div(
            [
                chip(
                    res["outcome"]
                    if res.get("outcome") in ("interrupted", "timed_out", "stopped")
                    else res.get("status", "?")
                ),
                f"  {res.get('message', '')}",
            ],
            style={"margin": "8px 0"},
        ),
        html.Div(
            f"started {res.get('started', '')}  finished " f"{res.get('finished', '')}",
            className="qs-muted",
        ),
    ]
    if data.get("code"):
        lines.append(_code_view(data["code"]))
    if data.get("points"):
        lines.append(_points_table(data["points"]))
    analysis = (data.get("job") or {}).get("analysis") or {}
    if analysis:
        lines.append(
            html.Div(
                className="qs-bar",
                children=[
                    html.Span(
                        f"analysis {analysis.get('function', '')} "
                        f"{_setting_text(analysis.get('args') or {})}",
                        className="qs-muted",
                    ),
                    html.Button(
                        "Reanalyse",
                        id="btn-reanalyse",
                        className="qs-btn qs-btn-small",
                        title="run its analysis again on its records, without "
                        "solving (the old outputs are kept in result.json)",
                    ),
                ],
            )
        )
    if res.get("values"):
        judged = res.get("judged") or {}
        rows = []
        for name, item in sorted(res["values"].items()):
            item = item if isinstance(item, dict) else {"value": item}
            text = f"{name} = {item.get('value')}"
            if isinstance(item.get("error"), (int, float)):
                text += f" ± {item['error']:.3g}"
            if item.get("unit"):
                text += f" {item['unit']}"
            j = judged.get(name)
            if isinstance(j, dict):
                if j.get("kind") == "rel":
                    text += (
                        f"   {j['deviation'] * 100:+.1f}% "
                        f"(tol {j['tolerance'] * 100:g}%)"
                    )
                else:
                    text += f"   {j['deviation']:+.4g} (tol {j['tolerance']:.3g})"
                text += "" if j.get("ok") else " off"
            rows.append(text)
        lines.append(
            html.Div(
                className="qs-field",
                children=[
                    html.Label("analysis"),
                    html.Pre("\n".join(rows), className="qs-pre"),
                ],
            )
        )
    for key in ("committed", "updates", "outputs"):
        if res.get(key):
            lines.append(
                html.Div(
                    className="qs-field",
                    children=[
                        html.Label(key),
                        html.Pre(
                            json.dumps(res[key], indent=1, default=str),
                            className="qs-pre",
                            style={"maxHeight": "120px"},
                        ),
                    ],
                )
            )
    return html.Div(lines)


def details_problems(snap: dict, selected: dict | None) -> Any:
    """Why the selected queued (or held) study cannot run, from the
    latest poll.

    Kept out of ``details`` so it can refresh every poll without
    redrawing the editors under it.
    """
    kind = (selected or {}).get("kind")
    if kind not in ("queue", "hold"):
        return None
    rows = snap.get("rows" if kind == "queue" else "held") or []
    row = next((r for r in rows if r["id"] == (selected or {}).get("key")), None)
    if row is None:
        return html.Div(
            (
                "No longer in the queue: it started, or was put on hold " "or removed."
                if kind == "queue"
                else "No longer on hold (queued or removed)."
            ),
            className="qs-problems",
        )
    parts = []
    if row.get("editing"):
        parts.append(
            html.Div(
                [
                    html.B("Being edited by "),
                    row["editing"],
                    ": Edit is blocked until they are done, and the queue "
                    "waits at this study meanwhile. What you see is as it was "
                    "when you opened it: open the study again to see their "
                    "changes.",
                ],
                className="qs-warning",
            )
        )
    if row.get("code_hold"):
        sequence = row.get("sequence_key") or "the sequence"
        parts.append(
            html.Div(
                [
                    html.B("The code changed "),
                    f"since {sequence} began, so the rest of it waits "
                    "(the studies after it move up meanwhile). ",
                    html.Button(
                        f"Continue {sequence} on the new code",
                        id="btn-code-continue",
                        className="qs-btn qs-btn-small",
                        title="the rest of it runs on the code there is now",
                    ),
                    " ",
                    html.Button(
                        f"Restart {sequence}",
                        id="btn-code-restart",
                        className="qs-btn qs-btn-small",
                        title="queue the whole sequence again as a new one, "
                        "to run on the new code from its start; the rest of "
                        "this one goes on hold, its results stay",
                    ),
                ],
                className="qs-warning",
            )
        )
    if row.get("waits_for") and not row.get("problems"):
        parts.append(
            html.Div(
                [
                    html.B("Waits for "),
                    row["waits_for"],
                    ": it runs once they have run successfully; the studies "
                    "after it move up meanwhile.",
                ],
                className="qs-warning",
            )
        )
    if row.get("problems"):
        parts.append(
            html.Div(
                [html.B("Cannot run yet: "), "; ".join(row["problems"])],
                className="qs-problems",
            )
        )
    if row.get("warnings"):
        parts.append(
            html.Div(
                [html.B("Warning: "), "; ".join(row["warnings"])],
                className="qs-problems",
            )
        )
    return html.Div(parts) if parts else None


def job_fields(job: dict, keys=()) -> dict:
    """The study form's field values exactly as ``_job_form`` draws them
    (what "unsaved" is measured against)."""
    settings = job.get("settings") or {}
    return {
        **{
            f"setting:{n}": _setting_text(settings.get(n))
            for n in _setting_names(job, keys)
        },
        "checks": checks_list(job.get("checks")),
        "on_failure": job.get("on_failure", "abort"),
        "save": save_choice(job.get("save")),
        "needs": list(job.get("needs") or []),
        "notes": job.get("notes", ""),
        "analysis": study_fields.flow(job.get("analysis")),
        "campaign": job.get("campaign") or None,
    }


# -- the left side: browser and editor views -----------------------------------


def _pick(kind: str, key: str, text, picked: dict | None, small: str = ""):
    """One clickable line of the browser."""
    chosen = (picked or {}).get("kind") == kind and (picked or {}).get("key") == key
    return html.Div(
        [
            html.Span(text),
            html.Span(f"  {small}", className="qs-small") if small else None,
        ],
        id={"type": "brow", "kind": kind, "index": key},
        className="qs-pick qs-brow",
        style={"background": theme.SELECTED_BG} if chosen else {},
        n_clicks=0,
    )


def _nav_head(
    title_id: str, button_id: str, tip: str, text: str = "+ New", title: str = ""
) -> Any:
    """A heading of the left side with its + New (or other) button."""
    return html.Div(
        className="qs-navhead",
        children=[
            html.B(title, id=title_id),
            html.Button(text, id=button_id, className="qs-btn qs-btn-small", title=tip),
        ],
    )


def _of_project(snap: dict, project: str) -> tuple[list, list, list]:
    """The study sequence templates, study templates and campaigns of
    ``project`` (the one worked on)."""
    multi = bool(snap.get("multi"))

    def mine(key: str) -> bool:
        return not multi or key.startswith(f"{project}/")

    catalog = snap.get("catalog") or []
    sequences = [c for c in catalog if c["kind"] == "sequence" and mine(c["key"])]
    tasks = [c for c in catalog if c["kind"] == "task" and mine(c["key"])]
    campaigns = [
        c for c in snap.get("campaigns") or [] if not multi or c["project"] == project
    ]
    return sequences, tasks, campaigns


def _bare(label: str, project: str, multi: bool) -> str:
    """A catalog label without the ``<project> / `` the shared queue
    shows: here only one project is shown."""
    prefix = f"{project} / "
    return label[len(prefix) :] if multi and label.startswith(prefix) else label


def browser_parts(snap: dict, selected: dict | None, project: str = "") -> dict:
    """The left side for ``project``: its study sequence templates and
    study templates (a click opens one in the editor), the headings with
    their counts, and the campaign picker's options."""
    words = snap.get("words") or {}
    multi = bool(snap.get("multi"))
    sequences, tasks, campaigns = _of_project(snap, project)
    templates = template_inputs.templates_of(tasks)
    of_projects = snap.get("subjects") or {}
    subjects = of_projects.get(project) or (
        [] if multi else next(iter(of_projects.values()), [])
    )

    def open_one(item):
        """``selected``, on the template's line for any of its studies."""
        chosen = selected or {}
        if chosen.get("kind") == "template" and chosen.get("key") in [
            t["key"] for t in item["studies"]
        ]:
            return {"kind": "template", "key": item["key"]}
        return chosen

    def items(rows, empty):
        return rows or html.Div(empty, className="qs-muted qs-small")

    return {
        "sequences": items(
            [
                _pick(
                    "sequence",
                    c["key"],
                    _bare(c["label"], project, multi),
                    selected,
                    # The name it is saved and queued under: two
                    # templates may share a display name.
                    f"{c['key'].rpartition('/')[2]} · "
                    + ("loop · " if c.get("loop") else "")
                    + f"{c.get('count', 0)} "
                    + ("study" if c.get("count") == 1 else "studies")
                    + (" a round" if c.get("loop") else "")
                    + ("" if c.get("source") else ", in the adapter's code"),
                )
                for c in sequences
            ],
            "none yet",
        ),
        "templates": items(
            [
                _pick(
                    "template",
                    c["key"],
                    _bare(c["label"], project, multi),
                    open_one(c),
                    # One with an input: those it fits.
                    (
                        "+ " + " / ".join(t.get("subject", "") for t in c["studies"])
                        if c["template"]
                        else c["key"].rpartition("/")[2] if multi else c["key"]
                    ),
                )
                for c in templates
            ],
            "none yet",
        ),
        "subjects": items(
            [
                _pick(
                    "template-inputs",
                    s["key"],
                    s["key"],
                    None,
                    s["label"] if s["label"] != s["key"] else "",
                )
                for s in subjects
            ],
            "none: no template has {blanks}",
        ),
        "title_subjects": f"Template inputs ({len(subjects)})",
        "title_sequences": f"{_title(words, 'sequence', 'study sequence')} templates "
        f"({len(sequences)})",
        "title_templates": f"{_title(words, 'task', 'study')} templates "
        f"({len(templates)})",
        "title_campaigns": f"Campaigns ({len(campaigns)})",
        "campaigns": [
            {
                "label": "\u2003" * c["depth"]
                + c["key"].rpartition("/")[2]
                + (f"  ({c['title']})" if c.get("title") else ""),
                "value": c["key"],
            }
            for c in campaigns
        ],
    }


def connected_list(snap: dict) -> Any:
    """The connected project folders, each with ✕ to disconnect."""
    rows = snap.get("connected") or []
    if not rows:
        return html.Div(
            "None yet: type a project folder below and Connect.",
            className="qs-muted qs-small",
        )
    return html.Div(
        [
            html.Div(
                className="qs-bar",
                children=[
                    html.Span(r["label"], title=r["title"], style={"flex": "1"}),
                    html.Button(
                        "\u2715",
                        id={"type": "disconnect", "index": r["path"]},
                        className="qs-icon",
                        title="disconnect (its studies stay in its out/)",
                        n_clicks=0,
                    ),
                ],
            )
            for r in rows
        ]
    )


def editor_message(text: str) -> Any:
    return html.Div(text, className="qs-muted")


def template_view(data: dict, page: dict | None = None, drafts=None) -> Any:
    """A study template: what it is, the form that makes a study from
    it, and what it holds (``template_page``); being edited (``drafts``,
    ``template_edit.drafts``), what it holds as forms, and its name."""
    if drafts:
        return html.Div(
            [
                html.Div(
                    className="qs-sticky",
                    children=[
                        _mode_bar({"kind": "template", "key": data["key"]}, True),
                        _template_pane("ask", {"ask": []}),
                    ],
                ),
                *_template_head(data),
                _rename_bar(data["key"]),
                template_page(page, drafts),
            ]
        )
    return html.Div(
        [
            *(
                [_mode_bar({"kind": "template", "key": data["key"]}, False)]
                if data.get("editable")
                else []
            ),
            *_template_head(data),
            *_study_rows(
                [{"label": data.get("name") or data["key"], "value": data["key"]}],
                data["key"],
                campaigns=data.get("campaigns") or [],
                mode="template",
            ),
            *([] if data.get("editable") else [_rename_bar(data["key"])]),
            # Filled once the page is drawn: it may build the design.
            dcc.Store(id="tpl-key", data=data["key"]),
            dcc.Loading(html.Div(id="tpl-page"), type="dot"),
        ]
    )


def _template_head(data: dict) -> list:
    about = (data.get("family") or "study template", data.get("summary"))
    return [
        html.H3(data["label"], className="qs-h"),
        html.Div("  --  ".join(x for x in about if x), className="qs-muted"),
    ]


def _rename_bar(key: str) -> Any:
    return html.Div(
        className="qs-bar",
        children=[
            html.Label("rename to"),
            dcc.Input(
                id="tpl-rename-name",
                value=key.rpartition(".")[2].rpartition("/")[2],
                className="qs-input",
                style={"width": "200px"},
            ),
            html.Button(
                "Rename",
                id="btn-tpl-rename",
                className="qs-btn",
                title="rename its file in ministudies/; studies "
                "already made from it keep their own copy",
            ),
        ],
    )


def template_page(page: dict | None, drafts: dict | None = None) -> Any:
    """What a template holds, as a study's tabs, the keys in it: its
    MiniStudy, its opt targets and the values they use. ``drafts``: the
    first two as forms (``template_edit``)."""
    if not page:
        return html.Div()
    panes = template_panes(page, drafts)
    return html.Div(
        [
            _template_pane("problem", panes),
            dcc.Tabs(
                id="file-tabs",
                value="MiniStudy",
                className="qs-tabs",
                children=[
                    dcc.Tab(
                        label=label,
                        value=label,
                        children=[
                            _template_pane(f"{label} about", panes),
                            _template_pane(label, panes),
                        ],
                    )
                    for label in panes
                    if label not in ("ask", "problem") and not label.endswith(" about")
                ],
            ),
        ]
    )


def _template_pane(name: str, panes: dict) -> Any:
    """One pane, redrawn on its own when another's part is saved."""
    return html.Div(id={"type": "file-pane", "name": name}, children=panes[name])


def template_panes(page: dict, drafts: dict | None = None) -> dict[str, list]:
    """What each pane of ``template_page`` shows, by its name."""
    targets = page["targets"]["targets"]
    off = [
        html.Div([html.B(name), f": {why}"], className="qs-muted qs-small")
        for name, why in page.get("notes") or []
    ]
    values = (
        ""
        if not drafts
        else " To read: a template has no values of its own, only "
        "names, and those are in the MiniStudy and the opt targets."
    )
    return {
        "ask": [],
        "problem": [
            html.Div(f"{what}: {page[key]}", className="qs-problems")
            for key, what in (
                ("problem", "No study can be made of it now"),
                ("stopped", "Made now, a study of it would not run"),
            )
            if page.get(key)
        ],
        "MiniStudy about": [
            _about(
                "What is simulated, and how finely. Each {key} is filled in when a study is "
                "made; what the template's file leaves out is at its default."
            )
        ],
        "MiniStudy": (
            template_edit.form("MiniStudy", drafts["MiniStudy"])
            if drafts
            else [form_layout.template_form("MiniStudy", page["ministudy"])]
        ),
        "Opt targets about": [
            _about(
                (
                    "Which design variable is changed to bring which parameter "
                    "to its target. Its studies take: the project's "
                    "(opt_targets/) of the MiniStudy's modes, shared by every "
                    "template with those, and the ones local to this template."
                    if targets
                    else "Its studies take none of the project's opt targets, and it "
                    "has none of its own."
                )
                + (
                    " Change one of the project's, and Save template asks whether "
                    "that is for the project or a local copy here."
                    if drafts
                    else ""
                )
            ),
            *off,
        ],
        "Opt targets": (
            template_edit.form("Opt targets", drafts["Opt targets"])
            if drafts
            else (
                [
                    form_layout.template_form(
                        "Opt targets", page["targets"], page.get("origins") or ()
                    )
                ]
                if targets
                else []
            )
        ),
        "Parameter targets about": [],
        "Parameter targets": _values_table(
            page["parameters"],
            page["studies"],
            "The values to reach that its studies use, with the project's "
            f"values now; a study reads them when it starts.{values}",
        ),
        "Design variables about": [],
        "Design variables": _values_table(
            page["variables"],
            page["studies"],
            "The design variables its studies tune and its components are "
            "drawn with, with the project's values now; a study reads them "
            f"(a campaign's study that campaign's) when it starts.{values}",
        ),
    }


def _about(text: str) -> Any:
    return html.Div(text, className="qs-muted", style={"margin": "6px 0"})


def _values_table(rows: list[dict], studies: list[dict], about: str) -> list:
    """Values by the name a template has for them, one column for each of
    its studies."""
    if not rows:
        return [_about("None.")]

    def column(study):
        given = ", ".join(f"{k} = {v}" for k, v in study["inputs"].items())
        return html.Th(given or "value", title=study["study"])

    def value(name, held):
        return html.Td(
            "not set" if held is None else str(forms.show(held)),
            title=name,
            className="qs-muted" if held is None else None,
            style={"whiteSpace": "nowrap"},
        )

    return [
        _about(about),
        html.Div(
            className="qs-scroll",
            children=html.Table(
                className="qs-table qs-small",
                children=[
                    html.Thead(
                        html.Tr(
                            [
                                html.Th("name"),
                                *map(column, studies),
                                html.Th("used for"),
                            ]
                        )
                    ),
                    html.Tbody(
                        [
                            html.Tr(
                                [
                                    html.Td(
                                        row["name"],
                                        style={"overflowWrap": "anywhere"},
                                    ),
                                    *map(value, row["names"], row["values"]),
                                    html.Td(row["use"], className="qs-muted"),
                                ]
                            )
                            for row in rows
                        ]
                    ),
                ],
            ),
        ),
    ]


def _study_rows(
    options: list,
    value: str | None = None,
    *,
    campaigns: list,
    campaign: str = "",
    template: bool = False,
    mode: str = "",
) -> list:
    """The form a study is made with, one row per choice and the button
    last: from a template (``options``; ``value``: this one), or blank.
    ``template`` and ``mode``: see ``new_study_view``."""
    hidden = {"display": "none"}
    row = template_inputs.form_row
    return [
        row(
            "Template",
            dcc.Dropdown(
                id="new-study-template",
                options=options,
                value=value,
                disabled=value is not None,
                clearable=value is None,
                placeholder=(
                    "pick a template"
                    if mode == "template"
                    else "None: a blank MiniStudy"
                ),
            ),
            style=hidden if mode == "blank" else {},
        ),
        # Filled in by ``_template_inputs``, and shown for a template only.
        row(
            "Template input",
            # The first look at a design builds it, which takes seconds.
            dcc.Loading(html.Div(id="new-study-inputs"), type="dot"),
            style=hidden if mode == "blank" else {},
            title="what fills in the template's {blanks}. A template can list the "
            "values each takes (inputs: in its file); else another can be written "
            "here, and is added to the project's",
        ),
        row(
            "Name",
            dcc.Input(
                id="new-study-name", className="qs-input", placeholder="purcell_filter"
            ),
            id="new-study-name-row",
            style=hidden if mode == "template" else {},
            title="the blank study's name",
        ),
        row(
            "Campaign",
            template_inputs.pick(
                "campaign",
                [{"label": c, "value": c} for c in campaigns],
                campaign if campaign in campaigns else None,
            ),
            title="None, one of the project's, or write a new one: it is made with "
            "the study, with its own copy of the design variables",
        ),
        row(
            "Scheduling",
            dcc.RadioItems(
                id="new-study-where",
                options=[
                    {"label": "On hold", "value": "hold"},
                    {"label": "Add to queue", "value": "queue"},
                ],
                value="hold",
                className="qs-toggle",
            ),
            # A study template is written on hold.
            style=hidden if template else {},
            title="On hold: edit it first, then queue it (▶ in the On hold list).\n"
            "Add to queue: it runs as it is.",
        ),
        html.Button(
            "Start the template (on hold)" if template else "Make the study",
            id="btn-make-study",
            className="qs-btn qs-btn-primary",
            style={"margin": "12px 0"},
        ),
        # "template": one must be picked (+ New study from template).
        dcc.Store(id="new-study-mode", data=mode),
    ]


def new_study_view(
    snap: dict,
    project: str = "",
    campaign: str = "",
    template: bool = False,
    mode: str = "",
) -> Any:
    """+ New study: pick a template, or name a blank one (in ``project``
    when several are open), in ``campaign`` unless changed here, on hold
    or straight into the queue. ``template``: + New study template, which
    starts as a study on hold, saved as a template once edited. ``mode``
    ``blank`` or ``template`` shows only that way of making it (the
    Editor's two New buttons); "" offers both."""
    multi = bool(snap.get("multi"))
    tasks = [
        c
        for c in snap.get("catalog") or []
        if c["kind"] == "task" and (not multi or c["key"].startswith(f"{project}/"))
    ]
    campaigns = [
        c["key"]
        for c in snap.get("campaigns") or []
        if not multi or c["project"] == project
    ]
    return html.Div(
        [
            html.H3(
                (
                    "New study template"
                    if template
                    else {
                        "blank": "New blank study",
                        "template": "New study from template",
                    }.get(mode, "New study")
                ),
                className="qs-h",
            ),
            html.Div(
                (
                    "A study template starts as a study, on hold: copy a "
                    "template or start from scratch, edit it, then Save as "
                    "template at the bottom of its page."
                    if template
                    else ""
                ),
                className="qs-small",
            ),
            *_study_rows(
                [
                    {
                        "label": t["template"] or f"{t['label']} ({t['key']})",
                        "value": t["key"],
                    }
                    for t in template_inputs.templates_of(tasks)
                ],
                campaigns=campaigns,
                campaign=campaign,
                template=template,
                mode=mode,
            ),
        ]
    )


def report_options(runs: list[dict]) -> list[dict]:
    """The completed studies a report can be made of, to tick."""
    many = len({x["project"] for x in runs}) > 1
    return [
        {
            "label": f" {r['id']} · {r['status']} · {r['started'][:16]}"
            + (f" · {r['project']}" if many else ""),
            "value": r["key"],
        }
        for r in runs
    ]


def report_view(data: dict) -> Any:
    """Report: choose the completed studies, say what fabrication gave,
    and make a brief or full report with a table for Notion."""
    runs = data.get("runs") or []
    options = report_options(runs)
    total, limit = data.get("total") or 0, data.get("limit") or 0
    older = 0 < limit < total
    modes = data.get("modes") or {}
    return html.Div(
        [
            html.H3(
                " \u00b7 ".join(x for x in ("Report", data.get("project")) if x),
                className="qs-h",
            ),
            # Whose fabrication values these are, whatever is picked since.
            dcc.Store(id="report-project", data=data.get("project") or ""),
            # What is drawn: an edit here is told from a change on disk.
            dcc.Store(
                id="report-drawn",
                data={
                    "fabrication": data.get("fabrication") or "",
                    "modes": modes.get("rows"),
                    "modes_text": modes.get("text"),
                },
            ),
            html.Div(
                "The latest of each study is chosen (not a failed one "
                "that was solved since); tick others to compare. Each report is also written to out/reports/.",
                className="qs-small",
            ),
            html.Div(
                className="qs-bar",
                children=[
                    html.Button(
                        "Latest of each",
                        id={"type": "report-pick", "index": "latest"},
                        className="qs-btn qs-btn-small",
                    ),
                    html.Button(
                        "All",
                        id={"type": "report-pick", "index": "all"},
                        className="qs-btn qs-btn-small",
                    ),
                    html.Button(
                        "None",
                        id={"type": "report-pick", "index": "none"},
                        className="qs-btn qs-btn-small",
                    ),
                ],
            ),
            dcc.Store(id="report-latest", data=data.get("chosen") or []),
            dcc.Checklist(
                id="report-runs",
                options=options,
                value=data.get("chosen") or [],
                labelStyle={"display": "block"},
            ),
            None if options else html.Div("Nothing has run yet.", className="qs-muted"),
            html.Button(
                f"Show all {total}",
                id="btn-report-older",
                className="qs-btn qs-btn-small",
                title=f"the latest {limit} completed studies are listed; "
                "thousands take a while to read",
                style={} if older else {"display": "none"},
            ),
            html.H4("Fabrication", style={"margin": "12px 0 4px"}),
            html.Div(
                "One line per qubit: its junction as made -- Ej (GHz), the "
                "normal resistance Rn (kOhm) or Lj (nH); the unit says which. "
                "The table then estimates each qubit's frequency with it. "
                f"Kept in {data.get('fabrication_file', 'fabrication.yaml')}.",
                className="qs-small",
            ),
            dcc.Textarea(
                id="report-fab",
                value=data.get("fabrication") or "",
                placeholder="qubit_1: 8.1 kOhm\nqubit_2: 12.5 GHz",
                className="qs-input",
                style={"width": "100%", "height": "70px", "fontFamily": "monospace"},
            ),
            *report_modes_editor(data.get("modes")),
            html.Div(
                className="qs-bar",
                children=[
                    dcc.RadioItems(
                        id="report-kind",
                        options=[
                            {"label": " brief", "value": "brief"},
                            {"label": " full", "value": "full"},
                        ],
                        value="brief",
                        inline=True,
                    ),
                    html.Button(
                        "Make report",
                        id="btn-make-report",
                        className="qs-btn qs-btn-primary",
                    ),
                ],
            ),
            # A report takes up to a minute (the device is built for its
            # picture): a wheel turns meanwhile.
            dcc.Loading(
                html.Div(id="report-out"),
                custom_spinner=html.Div(
                    [
                        html.Div(className="qs-spinner"),
                        html.Span(
                            "Making the report: building the device for its "
                            "picture takes up to a minute."
                        ),
                    ],
                    className="qs-busy",
                ),
                overlay_style={"visibility": "visible"},
            ),
        ]
    )


def report_modes_editor(modes: dict | None) -> list:
    """The project's modes to edit: each one's kind, a SQUID's asymmetry
    and the range it can be tuned over (GHz), saved to its modes file
    when a report is made. Nothing to see for a backend without modes."""
    # what the report's callbacks read, empty
    nothing: list = [
        dcc.Store(id="report-modes", data=None),
        html.Button(id="btn-report-add-mode", style={"display": "none"}),
    ]
    if modes is None:
        return nothing
    if modes.get("problem"):
        return [
            html.H4("Modes", style={"margin": "12px 0 4px"}),
            html.Div(modes["problem"], className="qs-problems"),
            html.Div(
                f"Correct it in {modes.get('file', 'modes.yaml')} to edit the modes "
                "here; a report is made without them until then.",
                className="qs-small",
            ),
            *nothing,
        ]
    kinds = modes.get("kinds") or {}
    number = {"type": "numeric"}
    return [
        html.H4("Modes", style={"margin": "12px 0 4px"}),
        html.Div(
            "What each mode is and the range it can be tuned over, drawn as a "
            "band in the frequency picture. A SQUID's range follows from its "
            "asymmetry |Ej1 − Ej2| / (Ej1 + Ej2) (0: down to 0 Hz); an ATS's "
            "or a LINC's, give low and high. A range given wins. Kept in "
            f"{modes.get('file', 'modes.yaml')}.",
            className="qs-small",
        ),
        dash_table.DataTable(  # type: ignore[attr-defined]
            id="report-modes",
            data=modes.get("rows") or [],
            columns=[
                {"name": "Mode", "id": "mode"},
                {"name": "Kind", "id": "kind", "presentation": "dropdown"},
                {"name": "Asymmetry", "id": "asymmetry", **number},
                {"name": "Low (GHz)", "id": "low", **number},
                {"name": "High (GHz)", "id": "high", **number},
            ],
            editable=True,
            row_deletable=True,
            dropdown={
                "kind": {
                    "options": [{"label": kind, "value": kind} for kind in kinds],
                    "clearable": False,
                }
            },
            tooltip_header={
                "asymmetry": "a SQUID's |Ej1 − Ej2| / (Ej1 + Ej2)",
                "low": "the band as given, any kind",
            },
            css=[
                {"selector": ".Select-menu-outer", "rule": "display: block !important"}
            ],
            # no scroll box of its own: it would clip the kind's menu
            style_cell={
                "fontSize": "13px",
                "padding": "2px 6px",
                "textAlign": "left",
                "fontFamily": "inherit",
                "minWidth": "70px",
            },
            style_cell_conditional=[
                {"if": {"column_id": "kind"}, "width": "110px"},
            ],
            style_header={"fontWeight": "bold", "background": "#eceff1"},
        ),
        html.Div(
            html.Button(
                "Add mode",
                id="btn-report-add-mode",
                className="qs-btn qs-btn-small",
            ),
            className="qs-bar",
        ),
    ]


def _split_at_studies(text: str) -> tuple[str, str]:
    """A full report cut after its "Studies" heading and the line under
    it: (the design, its results and that heading; each study)."""
    found = re.search(r"^#{1,3} Studies\n\n[^\n]*\n", text, re.M)
    if found is None:
        return text, ""
    return text[: found.end()], text[found.end() :]


def _pdf_link(href: str | None) -> list[Any]:
    """The written report's PDF, opened in a new tab ([] without one)."""
    if not href:
        return []
    return [
        " · ",
        html.A("PDF", href=href, target="_blank", title="the report as PDF"),
    ]


def report_output(made: dict, kind: str) -> Any:
    """A made report: the table to copy, then the report itself."""
    parts: list[Any] = [
        html.Div(f"Written to {made.get('folder', '')}", className="qs-small")
    ]
    if made.get("table_md"):
        parts += [
            html.Div(
                className="qs-bar",
                children=[
                    html.B("Table for Notion"),
                    html.Span(
                        [
                            dcc.Clipboard(
                                content=made["table_md"],
                                title="copy as Markdown: Notion makes a table of it",
                                style={"display": "inline-block", "cursor": "pointer"},
                            ),
                            " Markdown",
                        ],
                        className="qs-small",
                    ),
                    html.Span(
                        [
                            dcc.Clipboard(
                                content=made["table_tsv"],
                                title="copy tab-separated: for a spreadsheet "
                                "or a Notion database",
                                style={"display": "inline-block", "cursor": "pointer"},
                            ),
                            " tab-separated",
                        ],
                        className="qs-small",
                    ),
                ],
            ),
            html.Pre(
                made["table_md"],
                className="qs-pre",
                style={"overflowX": "auto", "whiteSpace": "pre"},
            ),
        ]
    text = made.get("full" if kind == "full" else "brief", "")
    parts += [
        html.Div(
            className="qs-bar",
            children=[
                html.B("Full report" if kind == "full" else "Brief report"),
                html.Span(
                    [
                        dcc.Clipboard(
                            content=text,
                            title="copy the report as Markdown",
                            style={"display": "inline-block", "cursor": "pointer"},
                        ),
                        " Markdown",
                        *_pdf_link(
                            (made.get("pdf") or {}).get(
                                "full" if kind == "full" else "brief"
                            )
                        ),
                    ],
                    className="qs-small",
                ),
            ],
        ),
        dcc.Markdown(text, className="qs-report"),
    ]
    if kind == "full" and made.get("flow"):
        # After the design and its results, at the head of the studies,
        # as in the written report.
        head, studies = _split_at_studies(text)
        parts[-1:] = [
            dcc.Markdown(head, className="qs-report"),
            html.H4("Study flow", style={"margin": "12px 0 4px"}),
            html.Div(FLOW_TEXT, className="qs-small"),
            html.Img(
                src=made["flow"],
                style={"maxWidth": "100%", "border": "1px solid #ddd"},
            ),
            dcc.Markdown(studies, className="qs-report"),
        ]
    if kind == "full" and made.get("pictures"):
        parts.append(html.H4("Pictures", style={"margin": "12px 0 4px"}))
        for picture in made["pictures"]:
            parts += [
                html.Div(
                    html.B(f"{picture['run']}: {picture['title']}"),
                    style={"marginTop": "10px"},
                ),
                html.Img(
                    src=picture["src"],
                    style={"maxWidth": "100%", "border": "1px solid #ddd"},
                ),
                html.Div(picture.get("caption", ""), className="qs-small"),
            ]
    return html.Div(parts)


def new_campaign_view() -> Any:
    """+ New campaign: its name (parent/name for a sub-campaign), its
    question, and whether it keeps its own design variables."""
    return html.Div(
        [
            html.H3("New campaign", className="qs-h"),
            html.Div(
                "A campaign answers one question; its README.md is the lab "
                "log. A study in it reads and writes the campaign's design "
                "variables; Promote copies them one level up.",
                className="qs-small",
            ),
            html.Div(
                className="qs-frow",
                children=[
                    html.Label("name"),
                    dcc.Input(
                        id="campaign-key",
                        className="qs-input",
                        placeholder="tuneup_chip or tuneup_chip/q1_readout",
                    ),
                ],
            ),
            html.Div(
                className="qs-frow",
                children=[
                    html.Label("question"),
                    dcc.Input(
                        id="campaign-question",
                        className="qs-input",
                        placeholder="Can every mode reach its target?",
                    ),
                ],
            ),
            dcc.Checklist(
                id="campaign-own-store",
                options=[
                    {"label": " its own copy of the design variables", "value": "own"}
                ],
                value=["own"],
            ),
            html.Button(
                "Make campaign",
                id="btn-new-campaign",
                className="qs-btn qs-btn-primary",
            ),
        ]
    )


def values_editor(index: str, data: dict, hint: str) -> list:
    """The design variables of a project or a campaign (``index``:
    ``<project>::<campaign>``): one to set, with why, and all of them with
    what last wrote each."""
    values, sources = data.get("values") or {}, data.get("sources") or {}
    return [
        html.Div(hint, className="qs-small"),
        html.Div(
            className="qs-bar",
            children=[
                html.Div(
                    dcc.Dropdown(
                        id={"type": "cset-name", "index": index},
                        options=sorted(values),
                        placeholder="design variable",
                    ),
                    style={"flex": "2", "minWidth": "220px"},
                ),
                dcc.Input(
                    id={"type": "cset-value", "index": index},
                    placeholder="new value, with its unit",
                    className="qs-input",
                    style={"flex": "1", "minWidth": "130px"},
                ),
                dcc.Input(
                    id={"type": "cset-why", "index": index},
                    placeholder="why (kept in the record)",
                    className="qs-input",
                    style={"flex": "2", "minWidth": "160px"},
                ),
                html.Button(
                    "Set",
                    id={"type": "cset", "index": index},
                    className="qs-btn qs-btn-primary",
                    n_clicks=0,
                    title="write the new value, recorded with who, when and why",
                ),
            ],
        ),
        html.Table(
            className="qs-table",
            children=[
                html.Thead(
                    html.Tr(
                        [html.Th("name"), html.Th("value"), html.Th("last written by")]
                    )
                ),
                html.Tbody(
                    [
                        html.Tr(
                            [
                                html.Td(name),
                                html.Td(forms.show(value), className="qs-mono"),
                                html.Td(sources.get(name) or "", className="qs-small"),
                            ]
                        )
                        for name, value in sorted(values.items())
                    ]
                ),
            ],
        ),
    ]


def values_view(data: dict) -> Any:
    """A project's design variables."""
    return html.Div(
        [
            html.H3(
                "Design variables"
                + (f" of {data['project']}" if data.get("multi") else ""),
                className="qs-h",
            ),
            html.Div(data.get("store") or "", className="qs-muted"),
            *values_editor(
                f"{data['project']}::",
                data,
                "The project's own. A study that has not started reads them when it "
                "starts (unless it sets its own, or its campaign has its own), so "
                "a value set here counts for every one still in the queue.",
            ),
        ]
    )


def campaign_view(data: dict) -> Any:
    """A campaign: its README, where its design variables are, how many
    studies it has, and Promote."""
    counts = data.get("counts") or {}
    index = f"{data['project']}::{data['key']}"
    return html.Div(
        [
            html.H3(f"Campaign {data['key']}", className="qs-h"),
            html.Div(data["folder"], className="qs-muted"),
            html.Div(
                className="qs-frow",
                children=[
                    html.Label("kept in"),
                    html.Span(data["store"], className="qs-mono"),
                ],
            ),
            html.Div(
                className="qs-frow",
                children=[
                    html.Label("studies"),
                    html.Span(", ".join(f"{n} {k}" for k, n in counts.items())),
                ],
            ),
            html.Div(
                className="qs-bar",
                children=[
                    html.Button(
                        "Promote",
                        id={"type": "promote", "index": index},
                        className="qs-btn",
                        n_clicks=0,
                        disabled=not data.get("own_store"),
                        title=(
                            f"copy its changed values into {data.get('promote_to')}"
                            if data.get("own_store")
                            else "it uses its parent's design variables: nothing to promote"
                        ),
                    ),
                    html.Span(
                        (
                            f"to {data.get('promote_to')}"
                            if data.get("own_store")
                            else "shares its parent's design variables"
                        ),
                        className="qs-small",
                    ),
                ],
            ),
            html.H4("Design variables", style={"margin": "12px 0 4px"}),
            *values_editor(
                index,
                data,
                (
                    "This campaign's own: its studies that have not started read them "
                    "when they start."
                    if data.get("own_store")
                    else "Shared with what it is in: a value set here is set there."
                ),
            ),
            html.H4("README.md", style={"margin": "12px 0 4px"}),
            dcc.Markdown(data.get("readme") or "(empty)", className="qs-readme"),
        ]
    )


def sequence_editor(view: dict) -> Any:
    """A study sequence template: its name and file, defaults for every
    study, and the studies in order. Saved as study_sequences/<file>.yaml."""
    d = view.get("defaults") or {}

    def row(label, child, hint=""):
        return html.Div(
            className="qs-frow",
            title=hint or None,
            children=[
                html.Label(label, style={"cursor": "help"} if hint else None),
                child,
            ],
        )

    title = "New study sequence" if view.get("new") else f"Study sequence {view['key']}"
    if view.get("new") and view.get("project"):
        title += f" \u00b7 {view['project']}"
    return html.Div(
        [
            dcc.Store(
                id="seq-meta",
                data={
                    k: view.get(k)
                    for k in (
                        "key",
                        "new",
                        "from_code",
                        "project",
                        "keep",
                        "file_text",
                    )
                },
            ),
            dcc.Store(id="seq-tasks", data=view.get("tasks") or []),
            study_fields.choices_store(sequence_choices(view)),
            html.H3(title, className="qs-h"),
            (
                html.Div(
                    "Built in the adapter's code: save it under a new file "
                    "name to change it.",
                    className="qs-small",
                )
                if view.get("from_code")
                else None
            ),
            row(
                (
                    "file name"
                    if view.get("new") or view.get("from_code")
                    else "file name (change it and save to rename)"
                ),
                dcc.Input(
                    id={"type": "seq", "name": "key"},
                    value="" if view.get("from_code") else view.get("key", ""),
                    className="qs-input",
                    placeholder="tune_Q2 (saved as study_sequences/tune_Q2.yaml)",
                ),
            ),
            row(
                "name",
                dcc.Input(
                    id={"type": "seq", "name": "name"},
                    value=view.get("name", ""),
                    className="qs-input",
                ),
            ),
            row(
                "why this order",
                dcc.Textarea(
                    id={"type": "seq", "name": "why_ordered"},
                    value=view.get("why_ordered", ""),
                    className="qs-input",
                    style={"height": "48px"},
                ),
            ),
            row(
                "campaign",
                dcc.Dropdown(
                    id={"type": "seq", "name": "campaign"},
                    options=sorted(
                        set(view.get("campaigns") or [])
                        | ({view["campaign"]} if view.get("campaign") else set())
                    ),
                    value=view.get("campaign") or None,
                    placeholder="none (or pick one when queueing it)",
                ),
            ),
            html.B("For every study", style={"display": "block", "marginTop": "8px"}),
            row(
                "settings",
                dcc.Input(
                    id={"type": "seq", "name": "d_settings"},
                    value=d.get("settings", ""),
                    className="qs-input",
                    placeholder="iterations: 3",
                ),
                "settings every study of the sequence starts with, as name: "
                "value pairs, e.g. iterations: 3, timeout_hours: 2; a study's "
                "own settings win",
            ),
            row(
                "checks that must hold",
                checks_field(
                    {"type": "seq", "name": "d_checks"},
                    d.get("checks"),
                    view.get("check_names"),
                    view.get("checks_off"),
                ),
                _help("checks"),
            ),
            html.Div(
                className="qs-bar",
                children=[
                    *save_field({"type": "seq", "name": "d_save"}, d.get("save")),
                    html.Label(
                        "on failure",
                        title=_help("on_failure"),
                        style={"cursor": "help"},
                    ),
                    html.Div(
                        dcc.Dropdown(
                            id={"type": "seq", "name": "d_on_failure"},
                            options=ON_FAILURE_OPTIONS,
                            value=d.get("on_failure", "abort"),
                            clearable=False,
                            searchable=False,
                        ),
                        title=_help("on_failure"),
                        style={"minWidth": "270px"},
                    ),
                ],
            ),
            html.B("Studies, in order", style={"display": "block", "marginTop": "8px"}),
            html.Div(
                id="seq-rows-view",
                children=seq_rows(
                    view.get("studies") or [],
                    view.get("tasks") or [],
                    sequence_choices(view),
                ),
            ),
            loop_form(view),
            html.Div(
                className="qs-bar",
                children=[
                    html.Button(
                        "Save template",
                        id="btn-seq-save",
                        className="qs-btn qs-btn-primary",
                    ),
                    html.Button(
                        "Add to queue",
                        id="btn-seq-queue",
                        className="qs-btn",
                        title="queue every study of the saved template (in its campaign)",
                        disabled=bool(view.get("new")),
                        n_clicks=0,
                    ),
                ],
            ),
        ]
    )


def sequence_choices(view: dict) -> dict:
    """What the studies of a sequence being edited can be given."""
    return {
        **(view.get("analysis_choices") or {}),
        "check_names": view.get("check_names") or [],
        "checks_off": view.get("checks_off") or {},
    }


def seq_rows(rows: list[dict], tasks: list[dict], choices: dict | None = None) -> Any:
    """The studies of a study sequence being edited, each with its own
    settings and notes; reorder, remove, add."""
    choices = choices or {}
    body = []
    known = {t["value"] for t in tasks}
    for n, r in enumerate(rows):
        own = r.get("task") or None
        gone = own is not None and own not in known

        def icon(action, text, title, disabled=False, n=n):
            return html.Button(
                text,
                id={"type": "seqact", "action": action, "index": n},
                className="qs-icon",
                title=title,
                n_clicks=0,
                disabled=disabled,
            )

        body.append(
            html.Div(
                className="qs-seqrow",
                children=[
                    html.Div(
                        className="qs-bar",
                        style={"flexWrap": "nowrap"},
                        children=[
                            html.Span(str(n + 1), className="qs-muted"),
                            html.Div(
                                dcc.Dropdown(
                                    id={"type": "seqrow", "field": "task", "index": n},
                                    options=(
                                        [
                                            # else the field would be emptied
                                            {
                                                "label": f"{own} (no such study)",
                                                "value": own,
                                            },
                                            *tasks,
                                        ]
                                        if gone
                                        else tasks
                                    ),
                                    value=own,
                                    clearable=False,
                                ),
                                style={"flex": "1", "minWidth": "0"},
                            ),
                            icon("up", "↑", "move up", n == 0),
                            icon("down", "↓", "move down", n == len(rows) - 1),
                            icon("remove", "✕", "take out"),
                        ],
                    ),
                    html.Div(
                        className="qs-bar",
                        children=[
                            html.Label("settings", className="qs-small"),
                            dcc.Input(
                                id={"type": "seqrow", "field": "settings", "index": n},
                                value=r.get("settings", ""),
                                className="qs-input",
                                placeholder="as for every study",
                                style={"flex": "1", "minWidth": "140px"},
                            ),
                            html.Label("notes", className="qs-small"),
                            dcc.Input(
                                id={"type": "seqrow", "field": "notes", "index": n},
                                value=r.get("notes", ""),
                                className="qs-input",
                                style={"flex": "1", "minWidth": "140px"},
                            ),
                        ],
                    ),
                    html.Div(
                        className="qs-bar",
                        children=[
                            html.Label("name", className="qs-small"),
                            dcc.Input(
                                id={"type": "seqrow", "field": "name", "index": n},
                                value=r.get("name", ""),
                                className="qs-input",
                                placeholder="r['name'] reads its results",
                                style={"flex": "1", "minWidth": "120px"},
                                debounce=True,
                            ),
                            html.Label("waits for", className="qs-small"),
                            html.Div(
                                dcc.Input(
                                    id={"type": "seqrow", "field": "needs", "index": n},
                                    value=r.get("needs", ""),
                                    className="qs-input",
                                    placeholder="the ones above that write back",
                                    style={"width": "100%"},
                                    debounce=True,
                                ),
                                title="names or numbers of studies above it, "
                                "comma-separated. Empty: every one above that "
                                "writes back. nothing: it waits for none",
                                style={"flex": "2", "minWidth": "220px"},
                            ),
                        ],
                    ),
                    study_fields.analysis_form(
                        "asr", n, r.get("analysis", ""), choices
                    ),
                    # Its own checks, write back, ... (``study_fields``), and
                    # what has no field, as written in the file.
                    dcc.Store(
                        id={"type": "seqrow", "field": "extra", "index": n},
                        data=r.get("extra") or {},
                    ),
                    study_fields.own_settings(n, r.get("extra") or {}, choices),
                ],
            )
        )
    return html.Div(
        [
            html.Div(
                body
                or html.Div(
                    "No studies yet: add the first below.", className="qs-muted"
                )
            ),
            html.Div(
                className="qs-bar",
                children=[
                    html.Div(
                        dcc.Dropdown(
                            id="seq-add-task",
                            options=tasks,
                            placeholder="add a study ...",
                        ),
                        style={"minWidth": "260px"},
                    ),
                    html.Button("Add", id="btn-seq-add", className="qs-btn"),
                ],
            ),
        ]
    )


def sequence_fields(view: dict) -> dict:
    """The sequence editor's fields exactly as ``sequence_editor`` draws
    them (what "unsaved" is measured against)."""
    d = view.get("defaults") or {}
    return seq_state(
        {
            "key": "" if view.get("from_code") else view.get("key", ""),
            "name": view.get("name", ""),
            "why_ordered": view.get("why_ordered", ""),
            "campaign": view.get("campaign") or None,
            "d_settings": d.get("settings", ""),
            "d_checks": checks_list(d.get("checks")),
            "d_save": save_choice(d.get("save")),
            "d_on_failure": d.get("on_failure", "abort"),
            **loop_field_values(view.get("loop") or {}),
        },
        view.get("studies") or [],
    )


def seq_state(fields: dict, rows: list[dict]) -> dict:
    """The sequence editor's fields and study rows, normalised so drawn
    and live values compare equal (None and "" alike)."""
    return {
        "fields": {
            # The checks in any order: they are listed as they were ticked.
            k: (sorted(checks_list(v)) if k == "d_checks" else "" if v is None else v)
            for k, v in fields.items()
        },
        "rows": [
            [
                *(
                    r.get(k) or ""
                    for k in ("task", "settings", "notes", "name", "needs", "analysis")
                ),
                r.get("extra") or {},
            ]
            for r in rows
        ],
    }


# -- a study's components and pins, picked by clicking ----------------------
#
# A study file of several studies (``form_layout._studies``) shows one at
# a time; the picker of that one is drawn here. It reads the study's
# component and pin fields as they are on the page, and writes them back
# as one clicks, so the file's own Save saves it.

PIN_CHOICES = [
    {"label": " short", "value": "short"},
    {"label": " open", "value": "open"},
    {"label": " port", "value": "port"},
]

#: Narrows the component checklist in the browser, as one types: no
#: round trip to the server. The checklist's value keeps every included
#: component, shown or not, so filtering never drops one.
PINS_FILTER_JS = """
function(text, data) {
    const words = (text || "").trim().toLowerCase();
    return ((data || {}).components || [])
        .filter(c => !words
            || c.name.toLowerCase().includes(words)
            || c["class"].toLowerCase().includes(words))
        .map(c => ({
            label: " " + c.name + "  · " + c["class"] + " · "
                + c.pins.length + " pin(s)",
            value: c.name,
        }));
}
"""


def _flow(text: Any) -> list:
    """A list field's text (``[a, b]``) as a list; [] for none."""
    try:
        value = yaml.safe_load(str(text or "")) if text not in (None, "") else []
    except yaml.YAMLError:
        return []
    return value if isinstance(value, list) else []


def pins_from_fields(texts: dict) -> dict:
    """The choice a study's fields hold: ``{"components", "states"}``
    from the texts of its ``components``, ``open`` and ``ports`` fields."""
    states: dict[str, list] = {}
    for entry in _flow(texts.get("open")):
        if isinstance(entry, list) and len(entry) >= 2:
            states[f"{entry[0]}/{entry[1]}"] = ["open", 50]
    for entry in _flow(texts.get("ports")):
        if isinstance(entry, list) and len(entry) >= 2:
            ohm = entry[2] if len(entry) > 2 else 50
            states[f"{entry[0]}/{entry[1]}"] = ["port", ohm]
    return {
        "components": [str(c) for c in _flow(texts.get("components"))],
        "states": states,
    }


def _partners(pin: dict) -> list[str]:
    """Every component a pin meets (a net may join more than two)."""
    return pin.get("partners") or ([pin["joined"]] if pin.get("joined") else [])


def pins_live(components: list[dict], sel: dict) -> dict:
    """The pin ends that count: of included components, and not joined
    to another included one (that pin is inside the model). The others
    are kept in the choice, so ticking a component back restores them."""
    included = set(sel.get("components") or [])
    partners = {
        f"{c['name']}/{p['name']}": _partners(p) for c in components for p in c["pins"]
    }
    return {
        k: v
        for k, v in (sel.get("states") or {}).items()
        if k.split("/")[0] in included
        and not included.intersection(partners.get(k, []))
    }


def _ohm(value: Any) -> float | int:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 50
    if number <= 0:
        return 50
    return int(number) if number.is_integer() else number


def pins_to_fields(components: list[dict], sel: dict) -> dict:
    """The texts of a study's ``components``, ``open`` and ``ports``
    fields for a choice (as the form shows a list: ``[a, b]``)."""
    live = pins_live(components, sel)
    chosen = list(sel.get("components") or [])
    order = {name: i for i, name in enumerate(chosen)}

    def ordered(entries):
        return sorted(entries, key=lambda e: (order.get(e[0], 0), str(e[1])))

    opened, ports = [], []
    for key, (state, *rest) in live.items():
        component, _, pin = key.partition("/")
        if state == "open":
            opened.append([component, pin])
        elif state == "port":
            ports.append([component, pin, _ohm(rest[0] if rest else 50)])
    return {
        "components": forms.show(chosen),
        "open": forms.show(ordered(opened)),
        "ports": forms.show(ordered(ports)),
    }


def pins_options(components: list[dict]) -> list[dict]:
    """The component checklist: every component of the design (the
    browser narrows it as one types, ``PINS_FILTER_JS``)."""
    return [
        {
            "label": f" {c['name']}  · {c['class']} · {len(c['pins'])} pin(s)",
            "value": c["name"],
        }
        for c in components
    ]


def _pin_row(key: str, name: str, joined: str, state: str, ohm: Any, ports: bool):
    choices = [
        {**c, "disabled": c["value"] == "port" and not ports} for c in PIN_CHOICES
    ]
    return html.Tr(
        [
            html.Td(name, style={"paddingLeft": "18px"}),
            html.Td(
                (
                    f"joined to {joined} (not included: it ends here)"
                    if joined
                    else "loose"
                ),
                className="qs-small",
            ),
            html.Td(
                dcc.RadioItems(
                    id={"type": "pin-state", "pin": key},
                    options=choices,
                    value=state,
                    inline=True,
                    inputStyle={"marginLeft": "8px"},
                )
            ),
            html.Td(
                [
                    dcc.Input(
                        id={"type": "pin-ohm", "pin": key},
                        type="number",
                        value=ohm,
                        min=0,
                        debounce=True,
                        disabled=state != "port",
                        style={"width": "64px"},
                    ),
                    html.Span(" Ohm", className="qs-small"),
                ]
            ),
        ]
    )


def pins_table(components: list[dict], sel: dict, ports: bool) -> Any:
    """Every pin of every included component, each with how it ends."""
    by_name = {c["name"]: c for c in components}
    chosen = list(sel.get("components") or [])
    included = set(chosen)
    states = sel.get("states") or {}
    rows: list[Any] = []
    for name in chosen:
        component = by_name.get(name)
        if component is None:
            rows.append(
                html.Tr(
                    html.Td(
                        f"{name}: not in the design (the study would fail on it)",
                        colSpan=4,
                        className="qs-problems",
                    )
                )
            )
            continue
        rows.append(
            html.Tr(
                html.Td(
                    [
                        html.B(name),
                        html.Span(f"  {component['class']}", className="qs-small"),
                    ],
                    colSpan=4,
                    style={"paddingTop": "10px"},
                )
            )
        )
        if not component["pins"]:
            rows.append(html.Tr(html.Td("no pins", colSpan=4, className="qs-small")))
        for pin in component["pins"]:
            key = f"{name}/{pin['name']}"
            joined = _partners(pin)
            inside = [p for p in joined if p in included]
            if inside:
                rows.append(
                    html.Tr(
                        [
                            html.Td(pin["name"], style={"paddingLeft": "18px"}),
                            html.Td(
                                f"joined to {', '.join(inside)}", className="qs-small"
                            ),
                            html.Td(
                                "a connection inside the model",
                                className="qs-small",
                                colSpan=2,
                            ),
                        ]
                    )
                )
                continue
            given = list(states.get(key) or [])
            state = given[0] if given else "short"
            ohm = given[1] if len(given) > 1 else 50
            rows.append(
                _pin_row(key, pin["name"], ", ".join(joined), state, ohm, ports)
            )
    if not rows:
        return html.Div(
            "Tick components above to set their pins.", className="qs-muted"
        )
    return html.Table(html.Tbody(rows), className="qs-table")


def pins_summary(components: list[dict], sel: dict, study: dict) -> Any:
    """What the study includes, in two lines, and its notes."""
    chosen = sel.get("components") or []
    states = pins_live(components, sel)
    opened = sorted(k for k, v in states.items() if v[0] == "open")
    ports = sorted(
        f"{k} ({v[1] if len(v) > 1 else 50} Ohm)"
        for k, v in states.items()
        if v[0] == "port"
    )
    parts: list[Any] = [
        html.Div(
            f"{len(chosen)} included: {', '.join(chosen) or 'none'}",
            className="qs-small",
        ),
        html.Div(
            f"open: {', '.join(opened) or 'none'} · ports: "
            f"{', '.join(ports) or 'none'} · every other loose pin is "
            "shorted to ground",
            className="qs-small",
        ),
    ]
    partners = {
        f"{c['name']}/{p['name']}": _partners(p) for c in components for p in c["pins"]
    }
    included = set(chosen)
    deliberate = set(study.get("deliberate") or [])
    cuts = sorted(
        k
        for k, v in (sel.get("states") or {}).items()
        if v
        and v[0] == "open"
        and k.split("/")[0] in included
        and k not in deliberate
        and any(o not in included for o in partners.get(k, []))
    )
    if cuts and study.get("solver") == "hfss":
        parts.append(
            html.Div(
                f"open cut(s): {', '.join(cuts)} -- the chip goes on there. "
                "In HFSS a cut ends grounded or in a port; the study check "
                "refuses an open one unless the file lists it under extra: "
                "deliberate_open_cuts",
                className="qs-problems",
            )
        )
    if study.get("note"):
        parts.append(html.Div(study["note"], className="qs-problems"))
    fields = study.get("fields") or {}
    if "ports" not in fields:
        parts.append(
            html.Div(
                (
                    "A capacitance study takes no ports."
                    if study.get("solver") == "q3d"
                    else "This study has no port_list, so no ports here."
                ),
                className="qs-small",
            )
        )
    if "open" not in fields:
        parts.append(
            html.Div(
                "This study has no open_pins: every loose pin is shorted.",
                className="qs-small",
            )
        )
    return html.Div(parts)


def study_picker(components: list[dict], study: dict, sel: dict, index: int) -> Any:
    """One study's components (a filtered checklist) and how each loose
    pin of them ends, Draw for its picture. ``study``: its entry of the
    file's studies (``QDOBackend.form_studies``)."""
    fields = study.get("fields") or {}
    if "components" not in fields:
        return html.Div(
            study.get("note") or "This study has no components to pick.",
            className="qs-muted",
        )
    ports = "ports" in fields
    return html.Div(
        className="qs-form",
        children=[
            html.B("Components and pins"),
            html.Div(
                f"{len(components)} components in the design. Tick what this "
                "study simulates and how each loose pin ends; Save below saves "
                "it with the rest.",
                className="qs-small",
            ),
            dcc.Store(id="pins-data", data={"components": components}),
            dcc.Store(id="pins-sel", data=sel),
            dcc.Store(id="pins-study", data={**study, "index": index}),
            html.Div(id="pins-summary", children=pins_summary(components, sel, study)),
            dcc.Input(
                id="pins-filter",
                placeholder="filter components by name or class",
                className="qs-input",
                style={"width": "100%", "margin": "6px 0"},
            ),
            dcc.Checklist(
                id="pins-components",
                options=pins_options(components),
                value=list(sel["components"]),
                labelStyle={"display": "block"},
                style={
                    "maxHeight": "260px",
                    "overflowY": "auto",
                    "border": "1px solid #eceff1",
                    "padding": "4px",
                },
            ),
            html.Div("Pins", style={"margin": "12px 0 4px", "fontWeight": "500"}),
            html.Div(id="pins-table", children=pins_table(components, sel, ports)),
            html.Div(
                className="qs-bar",
                children=[
                    html.Button(
                        "Draw this study",
                        id="btn-pins-draw",
                        className="qs-btn",
                        title="its components over the rest of the chip, pins "
                        "marked, as now on the page (saved or not)",
                    )
                ],
            ),
            dcc.Loading(html.Div(id="pins-pictures"), type="dot"),
        ],
    )


# -- loops (engine/loop.py) ------------------------------------------------

#: A loop's buttons: action -> (text, hover).
LOOP_BUTTONS = {
    "stop-after-round": (
        "Stop after this round",
        "when this round is not on target, stop before its step (the step is kept, "
        "untaken); after it, when the step's studies already run",
    ),
    "resume": (
        "Resume",
        "go on where it stopped; a pending write is made first, and a value you set "
        "by hand since counts as the step",
    ),
    "more": (
        "One more round",
        "allow one more round (an untaken step is taken first, unless you set its "
        "value by hand since)",
    ),
    "apply-step": (
        "Apply step",
        "take the step the last round worked out but did not take: its studies "
        "and its writes",
    ),
}


def _loop_study_tag(row: dict) -> list:
    """``L03 round 2`` on a loop's study."""
    if not row.get("loop"):
        return []
    return [
        html.Span(
            row["loop"],
            className="qs-tag qs-tag-by",
            title="a study of this loop and round",
        )
    ]


def _row_loop_key(row_key: str, loop_id: str | None) -> str:
    """The key of the loop a study row belongs to ("" for none): its
    project's prefix (several projects open) and the loop's id."""
    if not loop_id:
        return ""
    parts = [s for s in str(row_key).split("/")[:-1] if s != "@hold"]
    return "/".join([*parts[:1], loop_id])


def loop_places(snap: dict) -> dict[str, str]:
    """Where each loop's row goes: ``running`` (its study is solving),
    ``queue`` (it runs: its next study waits, or is being queued) or
    ``completed`` (it has ended)."""
    running = {
        _row_loop_key(r["name"], r.get("loop_id"))
        for r in snap.get("running") or []
        if r.get("loop_id")
    }
    out = {}
    for loop in snap.get("loops") or []:
        if loop["key"] in running:
            out[loop["key"]] = "running"
        elif loop.get("active"):
            out[loop["key"]] = "queue"
        else:
            out[loop["key"]] = "completed"
    return out


def loop_buttons(row: dict, where: str) -> list:
    """A loop's buttons; ``where`` (``row``, ``view``) keeps those of its
    row and of its view, both on the page, apart."""
    return [
        html.Button(
            LOOP_BUTTONS[action][0],
            id={
                "type": "loopact",
                "action": action,
                "index": row["key"],
                "where": where,
            },
            className="qs-btn qs-btn-small",
            title=LOOP_BUTTONS[action][1],
            n_clicks=0,
        )
        for action in row.get("actions") or []
        if action in LOOP_BUTTONS
    ]


def _loop_chip(row: dict) -> str:
    """``queued`` for a running loop none of whose studies has started."""
    studies = (row.get("chain") or {}).get("studies") or []
    started = row.get("studies") or any(
        s.get("state") not in ("next", "queued") for s in studies
    )
    if row.get("status") == "running" and not started:
        return "queued"
    return row.get("status", "")


def _loop_header(row: dict, width: int, selected: dict | None) -> Any:
    """A loop's row in Queue, Running or Completed: what it is at, its
    buttons, and the studies it has run so far."""
    picked = (selected or {}).get("kind") == "loop" and (selected or {}).get(
        "key"
    ) == row["key"]
    line = [
        html.Span(
            [
                chip(_loop_chip(row)),
                " ",
                html.B(f"Loop {row['id']}"),
                f"  {row['label']}",
                html.Span(
                    f"  round {row['round']}/{row['max_rounds']}",
                    className="qs-muted",
                ),
            ],
            id={"type": "lrow", "index": row["key"]},
            className="qs-pick",
            n_clicks=0,
            title="open its rounds, plot and Edit",
        )
    ]
    detail = []
    message = row.get("message") or ""
    if message and not (row.get("chain") and message.startswith("round ")):
        # "round 2: q3d" says what the chain line shows: left out.
        detail.append(html.Span(message, className="qs-small"))
    for name, who in (row.get("held") or {}).items():
        detail.append(
            html.Span(
                f"\u23f8 paused: {name} is open in Edit for next rounds ({who}); "
                "the queue waits until it is saved or closed",
                className="qs-tag qs-tag-editing",
                title=HOLD_HOVER,
            )
        )
    if row.get("stop_after_round"):
        detail.append(html.Span("  -- stops after this round", className="qs-small"))
    if row.get("pending"):
        detail.append(
            html.Span("  -- a write is pending (Resume makes it)", className="qs-small")
        )
    studies: list[dict[str, Any]] = row.get("studies") or []
    done = (
        [
            html.Details(
                [
                    html.Summary(
                        f"{len(studies)} stud{'y' if len(studies) == 1 else 'ies'} run",
                        className="qs-small",
                    ),
                    html.Ul(
                        [
                            html.Li(
                                html.Span(
                                    [
                                        s["label"],
                                        " " if s.get("verdict") else None,
                                        (
                                            chip(s["verdict"])
                                            if s.get("verdict")
                                            else None
                                        ),
                                        html.Span(
                                            f"  {s['name'].rsplit('/', 1)[-1]}",
                                            className="qs-small qs-muted",
                                        ),
                                    ],
                                    id={"type": "crow", "index": s["name"]},
                                    className="qs-pick",
                                    n_clicks=0,
                                ),
                            )
                            for s in studies
                        ],
                        className="qs-small",
                    ),
                ]
            )
        ]
        if studies
        else []
    )
    chain = row.get("chain") or {}
    return html.Tr(
        className="qs-row",
        style={
            "background": theme.SELECTED_BG if picked else "#f3f6fb",
            "borderLeft": "4px solid #5c6bc0",
        },
        children=[
            html.Td(
                colSpan=width,
                children=[
                    html.Div(line),
                    *([loop_chain_line(chain)] if chain else []),
                    html.Div(detail),
                    *(
                        [
                            html.Details(
                                [
                                    html.Summary(
                                        "the chain and its settings",
                                        className="qs-small",
                                    ),
                                    loop_chain_table(chain),
                                ]
                            )
                        ]
                        if chain
                        else []
                    ),
                    *done,
                    html.Div(loop_buttons(row, "row"), className="qs-bar"),
                ],
            )
        ],
    )


def _loop_figure(rounds: list[dict]) -> dict:
    """The until quantity against round, with its error and the tolerance
    band: a plain plotly figure (no import)."""
    shown = [r for r in rounds if r.get("deviation") is not None]
    if not shown:
        return {}
    rel = shown[0].get("kind") == "rel"
    scale = 100.0 if rel else 1.0
    x = [r["round"] for r in shown]
    y = [r["deviation"] * scale for r in shown]
    err = [(r.get("error") or 0) * scale for r in shown]
    tol = (shown[-1].get("tolerance") or 0) * scale
    return {
        "data": [
            {
                "x": x,
                "y": y,
                "error_y": {"type": "data", "array": err, "visible": True},
                "mode": "lines+markers",
                "name": "deviation",
            },
        ],
        "layout": {
            "height": 220,
            "margin": {"l": 50, "r": 10, "t": 10, "b": 40},
            "xaxis": {"title": "round", "dtick": 1},
            "yaxis": {
                "title": "deviation (%)" if rel else "deviation",
                "zeroline": True,
            },
            "shapes": [
                {
                    "type": "rect",
                    "xref": "paper",
                    "x0": 0,
                    "x1": 1,
                    "y0": -tol,
                    "y1": tol,
                    "fillcolor": "#c8e6c9",
                    "opacity": 0.4,
                    "line": {"width": 0},
                }
            ],
            "showlegend": False,
        },
    }


def loop_view(data: dict) -> Any:
    """A loop in the editor pane: its rounds, a plot of the until
    quantity, its buttons, and Edit (its values, as YAML)."""
    until = data.get("until") or {}
    table_rows = []
    for one in data.get("rounds") or []:
        step = "; ".join(
            f"{name}: {item.get('before', '?')} -> {item['value']}"
            + (" (clamped)" if item.get("clamped") else "")
            for name, item in (one.get("step") or {}).items()
        )
        runs = "; ".join(
            f"{entry}: {', '.join(names)}"
            for entry, names in (one.get("runs") or {}).items()
        )
        retries = len(one.get("retries") or [])
        table_rows.append(
            html.Tr(
                [
                    html.Td(str(one.get("round", ""))),
                    html.Td(chip(one.get("verdict") or "running")),
                    html.Td(one.get("until", "")),
                    html.Td(step or one.get("step_text", "")),
                    html.Td(
                        runs + (f" ({retries} retry)" if retries else ""),
                        className="qs-small",
                    ),
                ]
            )
        )
    figure = _loop_figure(data.get("rounds") or [])
    return html.Div(
        [
            html.H3(
                [chip(_loop_chip(data)), " ", data["id"], " ", data.get("label", "")],
                className="qs-h",
            ),
            html.Div(
                f"stops when {until.get('output', '')} of "
                f"{until.get('after', '')} is on target; "
                f"round {data['round']} of {data['max_rounds']}",
                className="qs-muted",
            ),
            html.Div(data.get("message", ""), className="qs-small"),
            *(
                [html.Div(f"why: {data['why']}", className="qs-small qs-muted")]
                if data.get("why")
                else []
            ),
            html.Div(loop_buttons(data, "view"), className="qs-bar"),
            *(
                [
                    html.B("The chain", style={"display": "block", "marginTop": "6px"}),
                    loop_chain_line(data["chain"]),
                    loop_chain_table(
                        data["chain"], editable=data.get("status") != "converged"
                    ),
                    html.B("Rounds", style={"display": "block", "marginTop": "6px"}),
                ]
                if data.get("chain")
                else []
            ),
            html.Table(
                className="qs-table",
                children=[
                    html.Thead(
                        html.Tr(
                            [
                                html.Th("round"),
                                html.Th("verdict"),
                                html.Th(until.get("output", "until")),
                                html.Th("step"),
                                html.Th("studies"),
                            ]
                        )
                    ),
                    html.Tbody(table_rows),
                ],
            ),
            *(
                [dcc.Graph(figure=figure, config={"displayModeBar": False})]
                if figure
                else []
            ),
            html.Details(
                [
                    html.Summary("Edit its values"),
                    html.Div(
                        "until, set (each with value and range), max_rounds, "
                        "step_after_last_round, analysis_retries, and each entry's "
                        "settings and analysis; applies from the next study it "
                        "queues. Entries cannot be added or removed.",
                        className="qs-small qs-muted",
                    ),
                    dcc.Textarea(
                        id={"type": "loopedit", "index": data["key"]},
                        value=data.get("edit_yaml", ""),
                        style={
                            "width": "100%",
                            "height": "260px",
                            "fontFamily": "monospace",
                        },
                        disabled=data["status"] == "converged",
                    ),
                    dcc.Store(
                        id={"type": "loopdrawn", "index": data["key"]},
                        data=data.get("edit_yaml", ""),
                    ),
                    html.Button(
                        "Save changes",
                        id={"type": "loopsave", "index": data["key"]},
                        className="qs-btn",
                        n_clicks=0,
                        disabled=data["status"] == "converged",
                    ),
                ]
            ),
            html.Details(
                [
                    html.Summary("The whole loop as it runs"),
                    html.Pre(data.get("spec_yaml", ""), className="qs-small"),
                ]
            ),
        ]
    )


# -- the loop form of the sequence editor (engine/loop.py) ---------------------


def loop_field_values(loop: dict) -> dict[str, Any]:
    """The loop form's fields as drawn (``seq`` ids ``loop_*``)."""
    return {
        "loop_on": ["on"] if loop.get("on") else [],
        "loop_until_after": loop.get("until_after") or None,
        "loop_until_output": loop.get("until_output") or None,
        "loop_set": loop.get("set", ""),
        "loop_max_rounds": loop.get("max_rounds", 3),
        "loop_step_after": ["on"] if loop.get("step_after_last_round") else [],
        "loop_retries": loop.get("analysis_retries", 1),
        "loop_first": loop.get("first", ""),
        "loop_finally": loop.get("finally", ""),
    }


def loop_from_form(form: dict) -> dict[str, Any]:
    """The loop form's fields as ``save_sequence`` and ``loop_check``
    take them."""
    return {
        "on": bool(form.get("loop_on")),
        "until_after": form.get("loop_until_after") or "",
        "until_output": form.get("loop_until_output") or "",
        "set": form.get("loop_set") or "",
        "max_rounds": form.get("loop_max_rounds"),
        "step_after_last_round": bool(form.get("loop_step_after")),
        "analysis_retries": form.get("loop_retries"),
        "first": form.get("loop_first") or "",
        "finally": form.get("loop_finally") or "",
    }


#: Hover of the loop form's Insert result.
INSERT_HOVER = (
    "what the studies declare, with units: put in at the cursor of the "
    "expression box last clicked (step, first round or once on target); "
    "with none, at the end of the step's last value"
)

#: A loop row's fields: (placeholder, width; "" stretches).
_LOOP_FIELDS = {
    "var": ("design variable", "150px"),
    "value": ("", ""),
    "lo": ("low", "80px"),
    "hi": ("high", "80px"),
    "study": ("study", "130px"),
    "key": ("key (settings)", "120px"),
}
_LOOP_VALUE_HINT = {
    "set": "=v['B_value'] * p['g'] / r['sweep']['g']",
    "finally": "=r['sweep']['Lc'] + p['delta'] / r['sweep']['slope']",
    "first": "{sweep: {A_value: [8167um, 8187um]}}",
}


def loop_rows(block: str, rows: list[dict], names: list[str]) -> list:
    """A loop block's rows: one design variable (for ``first``, one
    study's key) a row, each with its Remove."""
    out = []
    for n, item in enumerate(rows):
        cells: list[Any] = []
        for name in loop_forms.FIELDS[block]:
            ident = {"type": "lrow", "block": block, "field": name, "index": n}
            value = item.get(name, "")
            hint, width = _LOOP_FIELDS[name]
            style = {"width": width} if width else {"flex": "1", "minWidth": "200px"}
            if name == "study":
                cells.append(
                    html.Div(
                        dcc.Dropdown(
                            id=ident,
                            options=sorted({*names, *([value] if value else [])}),
                            value=value or None,
                            placeholder=hint,
                            clearable=False,
                        ),
                        style=style,
                    )
                )
                continue
            expr = name == "value"
            cells.append(
                dcc.Input(
                    id=ident,
                    value=value,
                    type="text",
                    placeholder=_LOOP_VALUE_HINT[block] if expr else hint,
                    className="qs-input" + (" qs-mono qs-expr" if expr else ""),
                    style=style,
                )
            )
        cells.append(
            html.Button(
                "\u2715",
                id={"type": "lrowdel", "block": block, "index": n},
                className="qs-btn qs-btn-small",
                title="remove this row",
                n_clicks=0,
            )
        )
        out.append(html.Div(cells, className="qs-bar", style={"flexWrap": "nowrap"}))
    return out


def loop_block(block: str, text: str, names: list[str]) -> Any:
    """A loop block (``set``, ``first``, ``finally``) as rows of fields.
    Its YAML is kept in a hidden box (``seq`` id ``loop_<block>``, what
    the editor saves), shown instead when the rows cannot hold it."""
    rows = loop_forms.rows(block, text or "")
    fallback = rows is None
    return html.Div(
        [
            html.Div(
                id={"type": "lrows", "block": block},
                children=loop_rows(block, rows or [], names),
            ),
            html.Div(
                className="qs-bar",
                style={"display": "none"} if fallback else {},
                children=[
                    html.Button(
                        "+ key" if block == "first" else "+ design variable",
                        id={"type": "lrowadd", "block": block},
                        className="qs-btn qs-btn-small",
                        n_clicks=0,
                    ),
                ],
            ),
            html.Div(
                (
                    "Written in a form the fields cannot show: edit it as YAML."
                    if fallback
                    else ""
                ),
                id={"type": "lrowsnote", "block": block},
                className="qs-small qs-muted",
            ),
            dcc.Textarea(
                id={"type": "seq", "name": f"loop_{block}"},
                value=text or "",
                className="qs-input qs-expr",
                style={
                    "height": "70px",
                    "fontFamily": "monospace",
                    "width": "100%",
                    **({} if fallback else {"display": "none"}),
                },
            ),
        ]
    )


def loop_form(view: dict) -> Any:
    """Repeat as a loop: until which output, the step, how many rounds,
    round 1's values and what is set once on target; checked as typed."""
    values = loop_field_values(view.get("loop") or {})
    names = [r.get("name") for r in view.get("studies") or [] if r.get("name")]
    # What the file names stays listed: a dropdown drops a value that is not.
    after, output = values["loop_until_after"], values["loop_until_output"]
    afters = names + [after] * bool(after and after not in names)
    outputs = list(view.get("outputs") or [])
    if output and output not in [o["value"] for o in outputs]:
        outputs.append({"label": output, "value": output})

    def row(label, child, hint=""):
        return html.Div(
            className="qs-frow",
            title=hint,
            children=[html.Label(label), child],
        )

    return html.Details(
        open=bool(values["loop_on"]),
        style={"marginTop": "8px"},
        children=[
            html.Summary(html.B("Repeat as a loop")),
            dcc.Checklist(
                id={"type": "seq", "name": "loop_on"},
                options=[
                    {
                        "label": " repeat these studies until an output is on target "
                        "(each needs a name)",
                        "value": "on",
                    }
                ],
                value=values["loop_on"],
            ),
            row(
                "stop when on target: study",
                dcc.Dropdown(
                    id={"type": "seq", "name": "loop_until_after"},
                    options=afters,
                    value=values["loop_until_after"],
                    placeholder="whose output decides (default: the last)",
                ),
            ),
            row(
                "its output",
                dcc.Dropdown(
                    id={"type": "seq", "name": "loop_until_output"},
                    options=outputs,
                    value=values["loop_until_output"],
                    placeholder="a parameter target with a tolerance",
                ),
                "judged with the tolerance of the study's own opt target, else "
                "the project's parameter specs (PARAM_SPECS)",
            ),
            row(
                "step between rounds",
                loop_block("set", values["loop_set"], names),
                "when a round is not on target: design variables set from its "
                "results before the next, each kept within low and high",
            ),
            html.Div(
                className="qs-bar",
                children=[
                    html.Div(
                        dcc.Dropdown(
                            id="loop-insert",
                            options=[],
                            placeholder="Insert result at the cursor ...",
                        ),
                        style={"minWidth": "280px"},
                        title=INSERT_HOVER,
                    ),
                ],
            ),
            html.Div(
                className="qs-bar",
                children=[
                    html.Label("max rounds"),
                    dcc.Input(
                        id={"type": "seq", "name": "loop_max_rounds"},
                        value=values["loop_max_rounds"],
                        type="number",
                        min=1,
                        className="qs-input",
                        style={"width": "70px"},
                    ),
                    html.Label("retries if the analysis fails"),
                    dcc.Input(
                        id={"type": "seq", "name": "loop_retries"},
                        value=values["loop_retries"],
                        type="number",
                        min=0,
                        className="qs-input",
                        style={"width": "70px"},
                    ),
                    dcc.Checklist(
                        id={"type": "seq", "name": "loop_step_after"},
                        options=[
                            {
                                "label": " step after the last round too",
                                "value": "on",
                            }
                        ],
                        value=values["loop_step_after"],
                        inline=True,
                    ),
                ],
            ),
            row(
                "first round only",
                loop_block("first", values["loop_first"], names),
                "what a study uses in round 1 instead, where its expressions read "
                "a study that has not run yet",
            ),
            row(
                "once on target",
                loop_block("finally", values["loop_finally"], names),
                "design variables set once, when the loop is on target",
            ),
            html.Div(id="loop-check", className="qs-small"),
        ],
    )


def loop_check_view(result: dict) -> Any:
    """What the live check of a loop says, and the YAML it saves."""
    problems = result.get("problems") or []
    notes = result.get("notes") or []
    parts: list[Any] = []
    if problems:
        parts.append(
            html.Div(
                [html.B("Cannot run yet:"), html.Ul([html.Li(x) for x in problems])],
                style={"color": "#b71c1c"},
            )
        )
    else:
        parts.append(html.Div("The loop can run.", style={"color": "#1b5e20"}))
    if notes:
        parts.append(html.Ul([html.Li(x) for x in notes], className="qs-muted"))
    if result.get("yaml"):
        parts.append(
            html.Details([html.Summary("The file it saves"), html.Pre(result["yaml"])])
        )
    return parts


#: How a study of a loop's chain stands: (text colour, background).
CHAIN_COLORS = {
    "done": ("#1b5e20", "#c8e6c9"),
    "running": ("#0d47a1", "#bbdefb"),
    "writing": ("#0d47a1", "#bbdefb"),
    "queued": ("#37474f", "#eceff1"),
    "on hold": ("#37474f", "#eceff1"),
    "next": ("#607d8b", "#ffffff"),
    "skipped": ("#90a4ae", "#ffffff"),
    "not taken": ("#e65100", "#ffe0b2"),
    "failed": ("#b71c1c", "#ffcdd2"),
}
_MARK = {"done": "\u2713 ", "running": "\u25cf ", "failed": "\u2717 "}


def _chain_box(text: str, where: str, hover: str) -> Any:
    fg, bg = CHAIN_COLORS.get(where, ("#37474f", "#eceff1"))
    return html.Span(
        _MARK.get(where, "") + text,
        title=hover,
        style={
            "color": fg,
            "background": bg,
            "border": f"1px solid {fg}",
            "borderRadius": "10px",
            "padding": "0 7px",
            "fontSize": "12px",
            "whiteSpace": "nowrap",
            **({"fontStyle": "italic"} if where == "skipped" else {}),
        },
    )


def loop_chain_line(chain: dict) -> Any:
    """``round 2: sweep \u2713 \u2192 q3d \u25cf \u2192 correct \u2192 step``: the round's
    studies in order, each with where it stands; hover for its settings."""
    parts: list[Any] = [
        html.Span(f"round {chain.get('round', 1)}: ", className="qs-small qs-muted")
    ]
    studies = chain.get("studies") or []
    for n, s in enumerate(studies):
        if n:
            parts.append(html.Span(" \u2192 ", className="qs-muted"))
        hover = "\n".join(f"{k}: {v}" for k, v in (s.get("settings") or {}).items())
        label = (
            s["name"]
            + (f" · {s['study_type']}" if s.get("study_type") else "")
            + (" (until)" if s.get("until") else "")
            + (" *" if s.get("edited") else "")
        )
        if s.get("verdict"):
            label += f": {shown(s['verdict'])}"
        parts.append(_chain_box(label, s["state"], f"{s['task']}\n{hover}".strip()))
    step = chain.get("step") or {}
    if step.get("state"):
        parts.append(html.Span(" \u2192 ", className="qs-muted"))
        hover = "\n".join(
            f"{k} = {v['value']}" + (f" in {v['range']}" if v.get("range") else "")
            for k, v in (step.get("set") or {}).items()
        )
        parts.append(_chain_box("step", step["state"], hover))
    return html.Div(parts, style={"margin": "3px 0", "lineHeight": "22px"})


def loop_chain_table(chain: dict, editable: bool = False) -> Any:
    """Each study of the chain with its settings, then the step and what
    is set once on target; with ``editable``, each study's Edit for next
    rounds."""
    rows = []
    for s in chain.get("studies") or []:
        settings = s.get("settings") or {}
        rows.append(
            html.Tr(
                [
                    html.Td(
                        [
                            html.B(s["name"]),
                            html.Br(),
                            html.Span(
                                s.get("study_type", ""),
                                className="qs-small",
                                title=STUDY_TYPE_HOVER.get(s.get("study_type"), ""),
                            ),
                            html.Br(),
                            html.Span(s["task"], className="qs-small qs-muted"),
                        ]
                    ),
                    html.Td(
                        _chain_box(s["state"], s["state"], ""),
                    ),
                    html.Td(
                        (
                            "decides: judged against its target"
                            if s.get("until")
                            else (
                                "part of the step: runs only when not on target"
                                if s.get("in_step")
                                else "every round, before the one that decides"
                            )
                        ),
                        className="qs-small",
                    ),
                    html.Td(
                        html.Ul(
                            [
                                html.Li([html.Span(f"{k}: ", className="qs-muted"), v])
                                for k, v in settings.items()
                            ]
                            + (
                                [
                                    html.Li(
                                        "round 1 uses what is set for it",
                                        className="qs-muted",
                                    )
                                ]
                                if s.get("first")
                                else []
                            )
                            + (
                                [
                                    html.Li(
                                        "edited for the next rounds",
                                        style={"color": "#e65100"},
                                    )
                                ]
                                if s.get("edited")
                                else []
                            ),
                            style={"margin": 0, "paddingLeft": "16px"},
                        ),
                        className="qs-small",
                        style={"fontFamily": "monospace"},
                    ),
                    *(
                        [
                            html.Td(
                                html.Button(
                                    "Edit for next rounds",
                                    id={
                                        "type": "loopentry",
                                        "index": f"{chain.get('key', '')}::{s['name']}",
                                    },
                                    className="qs-btn qs-btn-small",
                                    n_clicks=0,
                                    title="its settings, analysis and files for "
                                    "every later study of it in this loop",
                                )
                            )
                        ]
                        if editable
                        else []
                    ),
                ]
            )
        )
    step = chain.get("step") or {}
    if step.get("set"):
        rows.append(
            html.Tr(
                [
                    html.Td(html.B("step")),
                    html.Td(_chain_box(step["state"], step["state"], "")),
                    html.Td(
                        "when not on target: sets these, then the next round",
                        className="qs-small",
                    ),
                    html.Td(
                        html.Ul(
                            [
                                html.Li(
                                    [
                                        html.Span(f"{k} = ", className="qs-muted"),
                                        v["value"],
                                        *(
                                            [
                                                html.Span(
                                                    f"  in {v['range']}",
                                                    className="qs-muted",
                                                )
                                            ]
                                            if v.get("range")
                                            else []
                                        ),
                                        *(
                                            [html.B(f"  -> {v['written']}")]
                                            if v.get("written")
                                            else []
                                        ),
                                    ]
                                )
                                for k, v in step["set"].items()
                            ],
                            style={"margin": 0, "paddingLeft": "16px"},
                        ),
                        className="qs-small",
                        style={"fontFamily": "monospace"},
                    ),
                ]
            )
        )
    if chain.get("finally"):
        rows.append(
            html.Tr(
                [
                    html.Td(html.B("once on target")),
                    html.Td(""),
                    html.Td("once, when the loop is on target", className="qs-small"),
                    html.Td(
                        html.Ul(
                            [
                                html.Li([html.Span(f"{k} = ", className="qs-muted"), v])
                                for k, v in chain["finally"].items()
                            ],
                            style={"margin": 0, "paddingLeft": "16px"},
                        ),
                        className="qs-small",
                        style={"fontFamily": "monospace"},
                    ),
                ]
            )
        )
    until = chain.get("until") or {}
    return html.Div(
        [
            html.Table(
                className="qs-table",
                children=[
                    html.Thead(
                        html.Tr(
                            [
                                html.Th("study"),
                                html.Th("now"),
                                html.Th("in each round"),
                                html.Th("settings"),
                            ]
                        )
                    ),
                    html.Tbody(rows),
                ],
            ),
            html.Div(
                f"stops when {until.get('output', '')} of "
                f"{until.get('after', '')} is on target: within its tolerance, "
                "its error counted",
                className="qs-small qs-muted",
            ),
        ]
    )


def loop_entry_pane(name: str, form_data: Any, text: str) -> Any:
    """One file in Edit for next rounds: its form, or, for one that does
    not read as data, its text."""
    if form_data is not None:
        return form_layout.entry_form(name, form_data)
    return html.Div(
        [
            html.B(name),
            html.Div(
                "Not read as data a form can show: edit it as text.",
                className="qs-small qs-muted",
            ),
            dcc.Textarea(
                id={"type": "leraw", "name": name},
                value=text,
                style={"width": "100%", "height": "220px", "fontFamily": "monospace"},
            ),
        ]
    )


def loop_entry_view(data: dict) -> Any:
    """A loop's study, edited for the next rounds: its settings, analysis
    and files, filled in from where they come from now."""
    notes = [
        html.Div(
            f"Filled in from {data['source']}. Saved, every later study of "
            f"{data['name']} in {data['loop_id']} is queued with these; the "
            "project's templates are not changed. The design variables are not "
            "here: the loop's steps set them.",
            className="qs-small qs-muted",
        )
    ]
    if data.get("queued"):
        notes.append(
            html.Div(
                f"{data['queued']} is queued: while this is open the runner "
                "holds it (and the studies after it wait); saved, it is made "
                "again with these.",
                className="qs-small",
                style={"color": "#e65100"},
            )
        )

    def field(name, label, value, placeholder):
        return html.Div(
            className="qs-frow",
            children=[
                html.Label(label),
                dcc.Input(
                    id={"type": "leset", "name": name},
                    value=value,
                    className="qs-input",
                    placeholder=placeholder,
                    style={"width": "100%"},
                ),
            ],
        )

    forms_of = data.get("forms") or {}
    files = [
        html.Div(
            style={"marginTop": "6px"},
            children=[
                # The file's text as last drawn; its form's edits are
                # written into it when saved (or when an item is changed).
                dcc.Store(id={"type": "lefile", "name": name}, data=text),
                html.Div(
                    id={"type": "lefpane", "name": name},
                    children=loop_entry_pane(name, forms_of.get(name), text),
                ),
            ],
        )
        for name, text in sorted((data.get("files") or {}).items())
    ]
    return html.Div(
        [
            html.H3(
                f"{data['loop_id']} \u00b7 {data['name']} ({data['task']}): for the "
                "next rounds",
                className="qs-h",
            ),
            *notes,
            dcc.Store(
                id={"type": "ledrawn", "index": data["key"]},
                data={k: data.get(k) for k in ("settings", "analysis", "files")},
            ),
            field("settings", "settings", data.get("settings", ""), "iterations: 1"),
            study_fields.choices_store(data.get("analysis_choices") or {}),
            study_fields.analysis_form(
                "ale",
                0,
                data.get("analysis", ""),
                data.get("analysis_choices") or {},
            ),
            *files,
            html.Div(
                className="qs-bar",
                children=[
                    html.Button(
                        "Save for next rounds",
                        id={"type": "lesave", "index": data["key"]},
                        className="qs-btn qs-btn-primary",
                        n_clicks=0,
                    ),
                    html.Button(
                        "Back to the loop",
                        id={"type": "lback", "index": data["loop_key"]},
                        className="qs-btn",
                        n_clicks=0,
                    ),
                ],
            ),
        ]
    )


def _study_cell(row: dict, *tags: list) -> list:
    """A queued study: ``Name: <id>`` (what it is on hover: the columns
    beside it say it too), why it cannot run, then its tags on one row (a
    tag's own line breaks dropped), its note the last."""
    flat = [tag for group in tags for tag in group if not isinstance(tag, html.Br)]
    if row.get("notes"):
        flat.append(
            html.Span("note", className="qs-tag qs-tag-type", title=row["notes"])
        )
    problems = row.get("problems") or []
    return [
        html.Div(
            [
                html.Span("Name: ", className="qs-muted"),
                html.B(row["id"].replace("@hold/", "")),
            ],
            title=row.get("label", ""),
        ),
        *(
            [
                html.Div(
                    f"cannot run: {problems[0]}",
                    className="qs-small",
                    title="\n".join(problems),
                    style={"color": theme.STATUS_COLORS["failed"][0]},
                )
            ]
            if problems
            else []
        ),
        *(
            [
                html.Div(
                    flat,
                    style={
                        "display": "flex",
                        "flexWrap": "wrap",
                        "gap": "3px",
                        "marginTop": "2px",
                    },
                )
            ]
            if flat
            else []
        ),
    ]


def _simulations_cell(row: dict) -> list:
    """What a study solves, one line each (``HFSS eigenmode · 15 passes``,
    ``Q3D: capacitance matrix``)."""
    return [html.Div(line) for line in row.get("simulations") or []]


def _picture_cell(row: dict) -> Any:
    """A study's pre-render, small; a click shows it large (``picture-box``),
    drawn again first when the study changed since. One not drawn yet
    can be drawn."""
    if "pictures" not in row:  # a study that does not read
        return []
    kept = row["pictures"]
    ident = {"type": "thumb", "index": row["id"]}
    if not kept:
        return html.Button(
            "draw",
            id=ident,
            className="qs-btn qs-btn-small",
            title="no pre-render yet: draw what the study simulates (a few seconds)",
            n_clicks=0,
        )
    titles = kept["titles"]
    more = len(titles) - 1
    return html.Button(
        [
            html.Img(src=kept["src"], alt=titles[0], draggable="false"),
            *([html.Div(f"+ {more} more", className="qs-small")] if more else []),
        ],
        id=ident,
        className="qs-thumb" + (" qs-thumb-stale" if kept["stale"] else ""),
        title="click to see it large: "
        + ", ".join(titles)
        + (
            "\nfaded: the study or its design values changed since it was "
            "drawn; a click draws it again (a few seconds)"
            if kept["stale"]
            else ""
        ),
        n_clicks=0,
    )


def _picture_box() -> Any:
    """A study's pre-renders large, over the page (hidden until a
    thumbnail is clicked); Esc closes it too (assets/picture_box.js)."""
    return html.Div(
        id="picture-box",
        className="qs-lightbox",
        style={"display": "none"},
        children=[
            html.Div(id="picture-back", className="qs-lightbox-back", n_clicks=0),
            html.Div(
                className="qs-lightbox-card",
                children=[
                    html.Div(
                        [
                            html.B(id="picture-title"),
                            html.Button(
                                "✕",
                                id="picture-close",
                                className="qs-icon",
                                title="close (Esc)",
                                n_clicks=0,
                            ),
                        ],
                        className="qs-lightbox-head",
                    ),
                    dcc.Loading(
                        html.Div(id="picture-view", style={"minHeight": "120px"}),
                        type="dot",
                    ),
                ],
            ),
        ],
    )


#: How many design variables the queue lists per study; the rest on hover.
VARIABLES_SHOWN = 4


def _has_variables(rows: list[dict]) -> bool:
    """Whether any of these studies tunes or sweeps a design variable."""
    return any(r.get("targets") or r.get("swept") for r in rows)


def _variables_cell(row: dict) -> Any:
    """The design variables a study changes: a swept one alone, a tuned
    one with its opt target under it -- its mode(s) and what is tuned of
    them (``design_var_coupl_length_resonator_1_tee``, ``→ resonator_1 ·
    kappa``)."""
    lines = [
        (variable, "", f"swept: {variable} over {values}")
        for variable, values in (row.get("swept") or {}).items()
    ]
    for t in row.get("targets") or []:
        # A mode with itself (an anharmonicity) is named once.
        about = " × ".join(dict.fromkeys(t["modes"])) + f" · {t['kind']}"
        name = f" (target {t['name']})" if t.get("name") else ""
        lines.append((t["design_var"], about, f"{t['design_var']} → {about}{name}"))
    if not lines:
        return []
    hover = [line[2] for line in lines]
    if row.get("targets"):
        hover.insert(
            0,
            (
                "one iteration: compared with its target, the design variable "
                "is not changed"
                if row.get("study_type") == SINGLE_TYPE
                else "the design variable is changed to reach its target (→):"
            ),
        )
    shown = [
        html.Div(
            [
                html.Div(variable, style={"color": "#37474f"}),
                *([html.Div(f"→ {about}")] if about else []),
            ],
            # A name is not broken in two, nor the arrow left alone.
            style={"whiteSpace": "nowrap"},
        )
        for variable, about, _ in lines[:VARIABLES_SHOWN]
    ]
    if len(lines) > VARIABLES_SHOWN:
        shown.append(html.Div(f"+ {len(lines) - VARIABLES_SHOWN} more"))
    return html.Div(shown, title="\n".join(hover))


# -- the sweep editor ----------------------------------------------------------


def sweep_rows_from(value: Any) -> list[dict]:
    """A sweep setting as the editor's rows: ``{var, mode, values,
    start, stop, points}`` -- ``range`` for ``=linspace(a, b, n)``, else
    ``list`` (its values, or one expression, as written)."""
    rows = []
    for var, given in (value or {}).items() if isinstance(value, dict) else []:
        row = {
            "var": var,
            "mode": "list",
            "values": "",
            "start": "",
            "stop": "",
            "points": "",
        }
        if isinstance(given, str):
            found = re.fullmatch(r"=linspace\((.*), (.*), (\d+)\)", given)
            # 400*um in an expression is 400um in the field.
            ends = [found[k].replace("*", "", 1) if found else "" for k in (1, 2)]
            if (
                found
                and all(map(_plain_quantity, ends))
                and _linspace(ends[0], ends[1], found[3]) == given
            ):
                row.update(mode="range", start=ends[0], stop=ends[1], points=found[3])
            else:
                row["values"] = given
        elif isinstance(given, list):
            row["values"] = ", ".join(str(x) for x in given)
            row["is_list"] = True
        else:
            row["values"] = str(given)
        rows.append(row)
    return rows


def split_items(text: str) -> list[str]:
    """A typed list's items: split at commas outside brackets and quotes,
    so ``=min(a, b)`` or ``=r['s']['Lc'] - 5*um`` stays one item; a list
    in brackets is unwrapped first."""
    text = text.strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    items, depth, quote, current = [], 0, "", ""
    for char in text:
        if quote:
            quote = "" if char == quote else quote
        elif char in "'\"":
            quote = char
        elif char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        elif char == "," and depth == 0:
            items.append(current.strip())
            current = ""
            continue
        current += char
    items.append(current.strip())
    return [x for x in items if x]


def _linspace(start: str, stop: str, points: str) -> str:
    """from, to and points as the expression a sweep takes: there a
    quantity is a product (``400*um``)."""

    def end(text: str) -> str:
        found = re.fullmatch(r"([-+.\d]+(?:[eE][-+]?\d+)?)\s*(.*)", text)
        if not found or not _plain_quantity(text):
            return text.removeprefix("=").strip()
        number, unit = found.groups()
        return f"{number}*{unit}".replace("\u00b5", "u") if unit else number

    return f"=linspace({end(start)}, {end(stop)}, {int(points)})"


def sweep_setting(rows: list[dict], sweep: dict, problems: list[str]) -> str:
    """The sweep setting's text; with a row that is not in ``sweep`` (not
    complete, or a variable twice), a text no form saves
    (``forms.UNREAD``), so that the row is not lost."""
    if len([r for r in rows if _sweep_row_filled(r)]) > len(sweep):
        return forms.unreadable("; ".join(problems))
    return _setting_text(sweep) if sweep else ""


def _sweep_row_filled(row: dict) -> bool:
    keys = ("var", "values", "start", "stop", "points")
    return any((row.get(k) or "").strip() for k in keys)


def _plain_quantity(text: str) -> bool:
    """``8167um``, ``0.5``: a quantity, not an expression."""
    from ..engine import units

    try:
        units.parse_quantity(text)
    except units.UnitError:
        return False
    return True


def sweep_compose(rows: list[dict], variables: dict) -> tuple[dict, list[str], str]:
    """The editor's rows as a sweep setting: ``(sweep, problems,
    summary)`` -- each value checked against its variable's unit, the
    lists' lengths against each other."""
    from ..engine import sweep as sw
    from ..engine import units

    sweep: dict = {}
    problems: list[str] = []
    counts: dict[str, int | None] = {}
    for n, row in enumerate(rows, 1):
        var = (row.get("var") or "").strip()
        if not var:
            if _sweep_row_filled(row):
                problems.append(f"row {n}: pick the design variable")
            continue
        if var in sweep:
            problems.append(f"row {n}: {var} has a row already")
            continue
        if variables and var not in variables:
            problems.append(f"{var} is not a design variable of this study")
        unit = None
        try:
            unit = (
                units.parse_quantity(variables.get(var))[1]
                if var in variables
                else None
            )
        except units.UnitError:
            unit = None

        def check(text: str, what: str) -> None:
            text = text.strip()
            if not text or text.startswith("=") or unit is None:
                return
            try:
                _, given = units.parse_quantity(text)
            except units.UnitError as exc:
                problems.append(f"{var}: {what} {text!r}: {exc}")
                return
            if not given.same_dimension(unit):
                problems.append(
                    f"{var}: {what} {text!r} is not in the unit of {variables[var]!r}"
                    + (" (give it a unit)" if given.dimensionless else "")
                )

        if row.get("mode") == "range":
            start, stop, points = (
                (row.get(k) or "").strip() for k in ("start", "stop", "points")
            )
            check(start, "from")
            check(stop, "to")
            if not (start and stop and points):
                problems.append(f"{var}: give from, to and points")
                continue
            if not points.isdigit() or int(points) < 2:
                problems.append(f"{var}: points must be a whole number, at least 2")
                continue
            sweep[var] = _linspace(start, stop, points)
            counts[var] = int(points)
        else:
            text = (row.get("values") or "").strip()
            if not text:
                problems.append(f"{var}: give its values")
                continue
            items = split_items(text)
            if len(items) == 1 and items[0].startswith("=") and not row.get("is_list"):
                sweep[var] = items[0]  # one expression: its points when it runs
                counts[var] = None
                continue
            for item in items:
                check(item, "value")
            sweep[var] = items
            counts[var] = len(items)
    for var, given in sweep.items():
        if isinstance(given, str):  # an expression: as the runner reads it
            problems += sw.problems({var: given})
    known = {c for c in counts.values() if c is not None}
    if len(known) > 1:
        problems.append(
            "the lists are stepped together, so they need one length: "
            + ", ".join(f"{k} {c}" for k, c in counts.items() if c is not None)
        )
    if not sweep:
        summary = (
            "no points yet: pick a design variable and give its values"
            if rows
            else "no points yet: add a variable to sweep"
        )
    elif known:
        summary = f"{known.pop()} points" + (
            f", {len(sweep)} variables stepped together" if len(sweep) > 1 else ""
        )
    else:
        summary = "points worked out when it runs"
    return sweep, problems, summary


def _sweep_row(n: int, row: dict, options: list, disabled: bool) -> Any:
    def box(field, value, placeholder, width):
        return dcc.Input(
            id={"type": "sw", "field": field, "index": n},
            value=value,
            placeholder=placeholder,
            disabled=disabled,
            debounce=True,
            className="qs-input",
            style={"width": width},
        )

    ranged = row.get("mode") == "range"
    return html.Div(
        className="qs-bar",
        style={"flexWrap": "wrap", "gap": "4px"},
        children=[
            html.Div(
                dcc.Dropdown(
                    id={"type": "sw", "field": "var", "index": n},
                    options=options,
                    value=row.get("var") or None,
                    placeholder="design variable to sweep",
                    disabled=disabled,
                ),
                style={"minWidth": "300px", "flex": "2"},
            ),
            dcc.RadioItems(
                id={"type": "sw", "field": "mode", "index": n},
                options=[
                    {"label": " values", "value": "list", "disabled": disabled},
                    {
                        "label": " from / to / points",
                        "value": "range",
                        "disabled": disabled,
                    },
                ],
                value="range" if ranged else "list",
                inline=True,
                inputStyle={"marginLeft": "8px"},
            ),
            html.Div(
                box(
                    "values",
                    row.get("values", ""),
                    "8167um, 8187um, 8207um (or =linspace(...))",
                    "100%",
                ),
                style={
                    "flex": "3",
                    "minWidth": "220px",
                    "display": "none" if ranged else "block",
                },
            ),
            html.Div(
                [
                    box("start", row.get("start", ""), "from: 8167um", "110px"),
                    box("stop", row.get("stop", ""), "to: 8277um", "110px"),
                    box("points", row.get("points", ""), "points: 8", "80px"),
                ],
                style={"display": "flex" if ranged else "none", "gap": "4px"},
            ),
            dcc.Input(
                id={"type": "sw", "field": "is_list", "index": n},
                value="1" if row.get("is_list") else "",
                style={"display": "none"},
            ),
            *(
                []
                if disabled
                else [
                    html.Button(
                        "\u2715",
                        id={"type": "swdel", "index": n},
                        className="qs-icon",
                        title="take this variable out of the sweep",
                        n_clicks=0,
                    )
                ]
            ),
        ],
    )


def sweep_rows(rows: list[dict], variables: dict, disabled: bool) -> list:
    options = [
        {"label": f"{k}  (now {v})", "value": k}
        for k, v in sorted((variables or {}).items())
    ]
    return [_sweep_row(n, row, options, disabled) for n, row in enumerate(rows)]


def sweep_editor(value: Any, variables: dict, disabled: bool) -> Any:
    """The sweep setting as an editor: a row per swept design variable
    (picked from the study's own, its current value shown), its values or
    from/to/points; checked as typed. What it writes is the ``sweep``
    setting (kept in the hidden field the form saves)."""
    rows = sweep_rows_from(value)
    _, problems, summary = sweep_compose(rows, variables)
    return html.Div(
        className="qs-field",
        title=_help("sweep"),
        children=[
            html.Label("sweep", title=_help("sweep"), style={"cursor": "help"}),
            dcc.Store(id="sw-vars", data=variables or {}),
            html.Div(id="sw-rows", children=sweep_rows(rows, variables, disabled)),
            *(
                []
                if disabled
                else [
                    html.Button(
                        "+ variable to sweep",
                        id="sw-add",
                        className="qs-btn qs-btn-small",
                        n_clicks=0,
                        title="sweep a design variable; several are stepped "
                        "together (point i takes entry i of each)",
                    )
                ]
            ),
            html.Div(id="sw-check", children=sweep_check_view(problems, summary)),
            dcc.Input(
                id={"type": "jf", "name": "setting:sweep"},
                value=_setting_text(value),
                style={"display": "none"},
            ),
        ],
    )


def sweep_check_view(problems: list[str], summary: str) -> Any:
    if problems:
        return html.Ul(
            [html.Li(x) for x in problems],
            className="qs-small",
            style={"color": "#b71c1c", "margin": "2px 0"},
        )
    return html.Div(summary, className="qs-small qs-muted")


def details_title(selected: dict | None, snap: dict | None = None) -> tuple[Any, dict]:
    """The editor pane's lower title: what is open (a study, a template,
    a loop, a study sequence, a campaign, a report, a new study) and
    whether it is viewed or edited -- and its style (hidden for nothing)."""
    selected = selected or {}
    kind, key = selected.get("kind") or "", str(selected.get("key") or "")
    short = key.replace("@hold/", "")
    if kind == "loopentry":
        loop, _, name = key.rpartition("::")
        text, mode = f"{name} of loop {loop}, for the next rounds", "Editing"
    else:
        what = {
            "queue": ("study", short),
            "hold": ("study on hold", short),
            "completed": ("completed study", short),
            "template": ("template", template_inputs.template_name(snap or {}, short)),
            "template-inputs": ("template inputs", ""),
            "loop": ("loop", short),
            "sequence": ("study sequence", short),
            "new-sequence": ("new study sequence", ""),
            "campaign": ("campaign", short.rpartition("::")[2]),
            "values": ("design variables", f"of {short}" if short else ""),
            "new-campaign": ("new campaign", ""),
            "report": ("report", ""),
            "new-study": ("new study", ""),
            "new-blank": ("new blank study", ""),
            "new-from-template": ("new study from a template", ""),
            "new-template": ("new template", ""),
        }.get(kind)
        if what is None:
            return "", {"display": "none"}
        text = f"{what[0]} {what[1]}".strip()
        editing = bool(selected.get("edit")) or kind in (
            "sequence",
            "template-inputs",
            "new-sequence",
            "new-campaign",
            "new-study",
            "new-blank",
            "new-from-template",
            "new-template",
        )
        mode = "Editing" if editing else "Viewing"
    colour = "#e65100" if mode == "Editing" else "#0d47a1"
    return (
        [
            html.Span(f"{mode} ", style={"color": colour, "fontWeight": 700}),
            html.Span(text, style={"fontWeight": 600}),
        ],
        {
            "borderTop": "3px solid #cfd8dc",
            "marginTop": "14px",
            "paddingTop": "10px",
            "marginBottom": "6px",
            "fontSize": "15px",
            "textTransform": "none",
        },
    )
