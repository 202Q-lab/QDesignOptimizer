"""Every callback. Each one reads or edits the folders through ``Bridge``."""

from __future__ import annotations

import json
from typing import Any

import yaml
from dash import ALL, MATCH, Dash, Input, Output, State, ctx, dcc, html, no_update
from dash.exceptions import PreventUpdate

from ..engine.job import numbers
from . import form_layout, forms, layout, loop_forms, template_edit, template_inputs
from .queue_state import (
    COMPLETED_SHOWN,
    HOLD_MARK,
    NOTHING,
    Bridge,
    GuiError,
    entry_data,
)

#: The loop blocks drawn as rows (``loop_forms``), in the editor's order.
LOOP_BLOCKS = ("set", "first", "finally")


def _loop_rows_from(values, ids) -> dict[str, list[dict]]:
    """Each loop block's rows from its fields on the page."""
    rows: dict[str, dict[int, dict]] = {b: {} for b in LOOP_BLOCKS}
    for i, v in zip(ids or [], values or []):
        rows[i["block"]].setdefault(i["index"], {})[i["field"]] = v or ""
    return {b: [r[n] for n in sorted(r)] for b, r in rows.items()}


def _loop_blocks(rows: dict, texts, only: str) -> tuple:
    """Block ``only``'s YAML (no_update when it is as it was) and its
    note; no_update for the other blocks (one shown as YAML is left
    alone)."""
    out: list[Any] = []
    notes: list[Any] = []
    for block, before in zip(LOOP_BLOCKS, texts):
        if block != only:
            out.append(no_update)
            notes.append(no_update)
            continue
        text, problems = loop_forms.text(block, rows[block])
        out.append(no_update if text == (before or "") else text)
        notes.append("; ".join(problems))
    return (*out, *notes)


def _entry_texts(texts, text_ids, ff, ff_ids, raws, raw_ids) -> dict[str, str]:
    """Edit for next rounds: each file's text with its form's edits
    written in (or as typed, for one shown as text).

    Raises:
        GuiError: For an edit that cannot go into its file.
    """
    edits: dict[str, dict] = {}
    for i, v in zip(ff_ids or [], ff or []):
        edits.setdefault(i["file"], {})[i["path"]] = v
    raw = {i["name"]: v or "" for i, v in zip(raw_ids or [], raws or [])}
    out = {}
    for i, text in zip(text_ids or [], texts or []):
        name = i["name"]
        out[name] = (
            raw[name]
            if name in raw
            else Bridge.loop_entry_file(name, text or "", edits.get(name))
        )
    return out


def _solve_type_parts(
    kind: str, parts: list[str], fields: dict, rows: list[dict], variables: dict
) -> tuple[list[dict], dict]:
    """For a study type picked in the editor: the style of each of its
    parts (``iterations``, ``sweep``), and the fields to change
    (``{"setting:sweep": ..., "setting:iterations": ...}``)."""
    hidden = {"display": "none"}
    out: dict[str, str] = {}
    iterations = "setting:iterations"
    if kind == layout.SWEEP_TYPE:
        sweep, problems, _ = layout.sweep_compose(rows, variables)
        out["setting:sweep"] = layout.sweep_setting(rows, sweep, problems)
        shown = {"sweep"}
    elif kind == layout.SINGLE_TYPE:
        out["setting:sweep"] = ""
        out[iterations] = "1"
        shown = set()
    else:  # the project's optimization
        out["setting:sweep"] = ""
        if str(fields.get(iterations) or "").strip() == "1":
            out[iterations] = ""  # the project's default
        shown = {"iterations"}
    out = {k: v for k, v in out.items() if k in fields and fields[k] != v}
    return [{} if p in shown else hidden for p in parts], out


def trig_type(trig) -> str:
    """The ``type`` of a pattern-matching trigger ("" for a plain id)."""
    return trig.get("type", "") if isinstance(trig, dict) else ""


def _queued_key(text: str) -> str:
    """The key in a ``queued <key>[ -- warning, ...]`` message (a key may
    hold spaces: a project is named after its folder)."""
    return text.removeprefix("queued ").split(" -- warning", 1)[0]


def _msg(text: str, ok: bool = True) -> dict:
    return {"text": text, "ok": ok}


def _clicked() -> bool:
    """Whether the trigger was a real click (not a re-render's 0)."""
    return bool(ctx.triggered_id) and bool(
        ctx.triggered and ctx.triggered[0].get("value")
    )


def register_callbacks(app: Dash, bridge: Bridge) -> None:
    """Wire the page to ``bridge``."""

    @app.callback(
        Output("snapshot", "data"),
        Input("poll", "n_intervals"),
        Input("rev", "data"),
        Input("completed-shown", "data"),
        State("snapshot", "data"),
        State("dragging", "data"),
    )
    def _poll(_n, _rev, completed, old, dragging):
        # A redraw mid-drag would pull the row out from under the
        # pointer; the drop itself bumps ``rev`` and refreshes.
        if dragging and ctx.triggered_id == "poll":
            return no_update
        try:
            snap = bridge.snapshot(completed or COMPLETED_SHOWN)
        except Exception as exc:  # noqa: BLE001 -- shown, not raised
            snap = {
                "error": f"{type(exc).__name__}: {exc}",
                "rows": [],
                "completed": [],
                "runner": {},
                "words": {},
                "catalog": [],
            }
        return no_update if snap == old else snap

    @app.callback(
        Output("selected", "data", allow_duplicate=True),
        Output("message", "data", allow_duplicate=True),
        Input("snapshot", "data"),
        State("selected", "data"),
        prevent_initial_call=True,
    )
    def _follow(snap, selected):
        """A queued or held study open in the editor that has left its
        section (started, parked, removed) is followed there; a started
        one opens as it runs, locked like the completed ones."""
        moved = follow_selection(snap or {}, selected)
        if moved is None:
            raise PreventUpdate
        target, text = moved
        return target, _msg(text)

    @app.callback(
        Output("rev", "data", allow_duplicate=True),
        Output("message", "data", allow_duplicate=True),
        Output("selected", "data", allow_duplicate=True),
        Input(
            {"type": "loopact", "action": ALL, "index": ALL, "where": ALL}, "n_clicks"
        ),
        State("rev", "data"),
        State("selected", "data"),
        *_EDIT_STATES,
        prevent_initial_call=True,
    )
    def _loop_act(_clicks, rev, selected, *edits):
        """A loop's button: Stop after this round, Resume, One more round,
        Apply step."""
        if not _clicked():
            raise PreventUpdate
        trig = ctx.triggered_id
        try:
            text = bridge.loop_act(trig["index"], trig["action"])
        except GuiError as exc:
            return (rev or 0) + 1, _msg(str(exc), False), no_update
        # An open loop view is drawn again with what changed, unless that
        # would wipe what was typed there.
        again = no_update
        if ((selected or {}).get("kind"), (selected or {}).get("key")) == (
            "loop",
            trig["index"],
        ):
            if _edited(*edits):
                text += "; the view below is from before (it has unsaved edits)"
            else:
                again = {**selected, "redraw": (selected.get("redraw") or 0) + 1}
        return (rev or 0) + 1, _msg(text), again

    @app.callback(
        Output("rev", "data", allow_duplicate=True),
        Output("message", "data", allow_duplicate=True),
        Output("selected", "data", allow_duplicate=True),
        Input({"type": "lesave", "index": ALL}, "n_clicks"),
        State({"type": "leset", "name": ALL}, "value"),
        State({"type": "leset", "name": ALL}, "id"),
        State({"type": "lefile", "name": ALL}, "data"),
        State({"type": "lefile", "name": ALL}, "id"),
        State({"type": "leff", "file": ALL, "path": ALL}, "value"),
        State({"type": "leff", "file": ALL, "path": ALL}, "id"),
        State({"type": "leraw", "name": ALL}, "value"),
        State({"type": "leraw", "name": ALL}, "id"),
        State("rev", "data"),
        State({"type": "ledrawn", "index": ALL}, "data"),
        prevent_initial_call=True,
    )
    def _loop_entry_save(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        _clicks, sets, set_ids, texts, text_ids, ff, ff_ids, raws, raw_ids, rev, drawn
    ):
        """Edit for next rounds: a loop study's settings, analysis and
        files (their forms' edits written in) kept for every later study
        of it; back to the loop."""
        if not _clicked():
            raise PreventUpdate
        key = ctx.triggered_id["index"]
        fields = {i["name"]: v for i, v in zip(set_ids or [], sets or [])}
        try:
            files = _entry_texts(texts, text_ids, ff, ff_ids, raws, raw_ids)
            text = bridge.loop_entry_save(
                key,
                fields.get("settings") or "",
                fields.get("analysis") or "",
                files,
                drawn[0],
            )
        except GuiError as exc:
            return no_update, _msg(str(exc), False), no_update
        return (
            (rev or 0) + 1,
            _msg(text),
            {"kind": "loop", "key": key.rpartition("::")[0]},
        )

    @app.callback(
        Output({"type": "lefile", "name": ALL}, "data"),
        Output({"type": "lefpane", "name": ALL}, "children"),
        Output("message", "data", allow_duplicate=True),
        Input({"type": "lefop", "file": ALL, "path": ALL, "op": ALL}, "n_clicks"),
        State({"type": "lefile", "name": ALL}, "data"),
        State({"type": "lefile", "name": ALL}, "id"),
        State({"type": "leff", "file": ALL, "path": ALL}, "value"),
        State({"type": "leff", "file": ALL, "path": ALL}, "id"),
        prevent_initial_call=True,
    )
    def _loop_entry_op(_clicks, texts, text_ids, ff, ff_ids):
        """Edit for next rounds: an item of a file (an opt target, a
        capacitance study) duplicated, switched on or off, or removed;
        the file's other edits kept. Saved with Save for next rounds."""
        if not _clicked():
            raise PreventUpdate
        trig = ctx.triggered_id
        name = trig["file"]
        names = [i["name"] for i in text_ids or []]
        edits = {
            i["path"]: v for i, v in zip(ff_ids or [], ff or []) if i["file"] == name
        }
        try:
            text = bridge.loop_entry_file(
                name,
                dict(zip(names, texts or []))[name],
                edits,
                forms.unkey(trig["path"]),
                trig["op"],
            )
        except GuiError as exc:
            keep = [no_update] * len(names)
            return keep, keep, _msg(str(exc), False)
        data = entry_data(name, text)
        return (
            [text if n == name else no_update for n in names],
            [
                layout.loop_entry_pane(n, data, text) if n == name else no_update
                for n in names
            ],
            _msg(f"{name}: changed here; Save for next rounds keeps it"),
        )

    @app.callback(
        Output("rev", "data", allow_duplicate=True),
        Output("message", "data", allow_duplicate=True),
        Output({"type": "loopedit", "index": ALL}, "value"),
        Output({"type": "loopdrawn", "index": ALL}, "data"),
        Input({"type": "loopsave", "index": ALL}, "n_clicks"),
        State({"type": "loopedit", "index": ALL}, "value"),
        State({"type": "loopdrawn", "index": ALL}, "data"),
        State("rev", "data"),
        prevent_initial_call=True,
    )
    def _loop_save(_clicks, texts, drawn, rev):
        """Edit: the loop's values from the YAML in its view, which then
        shows them as they are."""
        if not _clicked():
            raise PreventUpdate
        key = ctx.triggered_id["index"]
        try:
            msg = bridge.loop_edit(key, texts[0] or "", drawn[0] or "")
            now = bridge.loop_view(key)["edit_yaml"]
        except GuiError as exc:
            return no_update, _msg(str(exc), False), [no_update], [no_update]
        return (rev or 0) + 1, _msg(msg), [now], [now]

    @app.callback(
        Output("title-queue", "children"),
        Output("title-hold", "children"),
        Output("title-completed", "children"),
        Output("queue-jump", "children"),
        Input("snapshot", "data"),
    )
    def _section_titles(snap):
        return layout.section_titles(snap or {})

    @app.callback(
        Output("completed-shown", "data"),
        Input("btn-older", "n_clicks"),
        State("completed-shown", "data"),
        prevent_initial_call=True,
    )
    def _show_older(n, shown):
        """50 more of the completed studies."""
        if not n:
            raise PreventUpdate
        return (shown or COMPLETED_SHOWN) + 50

    @app.callback(
        Output("btn-older", "style"),
        Input("snapshot", "data"),
    )
    def _older(snap):
        snap = snap or {}
        more = (snap.get("completed_total") or 0) > len(snap.get("completed") or [])
        return {} if more else {"display": "none"}

    @app.callback(
        Output("add-needs", "options"),
        Output("add-needs", "value"),
        Output("add-note", "children"),
        Input("snapshot", "data"),
        Input("add-choice", "value"),
        State("add-needs", "value"),
        State("add-needs", "options"),
    )
    def _add_needs(snap, choice, picked, before):
        """What the Add bar's pick can wait for, and what it does."""
        if (snap or {}).get("error"):  # nothing was read: nothing has changed
            return no_update, no_update, layout.add_note(choice)
        options = layout.add_needs_options(snap or {}, choice, picked)
        there = {o["value"] for o in options}
        kept = [n for n in picked or [] if n in there]
        return (
            no_update if options == before else options,
            no_update if kept == (picked or []) else kept,
            layout.add_note(choice),
        )

    @app.callback(
        Output("title-running", "children"),
        Output("running-table", "children"),
        Input("snapshot", "data"),
        Input("selected", "data"),
    )
    def _running(snap, selected):
        snap = snap or {}
        return (
            layout.running_title(snap),
            layout.completed_table(snap, selected, running=True),
        )

    @app.callback(
        Output("queue-table", "children"),
        Output("held-table", "children"),
        Output("completed-table", "children"),
        Output("runner-banner", "children"),
        Output("add-choice", "options"),
        Output("btn-start", "disabled"),
        Output("btn-stop", "disabled"),
        Output("btn-stop-now", "disabled"),
        Output("btn-start", "children"),
        Output("add-campaign", "options"),
        Output("browser-sequences", "children"),
        Output("browser-templates", "children"),
        Output("browser-subjects", "children"),
        Output("title-sequences", "children"),
        Output("title-templates", "children"),
        Output("title-subjects", "children"),
        Output("title-campaigns", "children"),
        Output("work-campaign", "options"),
        Output("new-project", "options"),
        Output("new-project-box", "title"),
        Output("connected-list", "children"),
        Input("snapshot", "data"),
        Input("selected", "data"),
        Input("new-project", "value"),
    )
    def _render(snap, selected, project):
        if project == layout.CONNECT:
            raise PreventUpdate  # put back at once by _project_picked
        snap = snap or {}
        runner = snap.get("runner") or {}
        alive = bool(runner.get("alive"))
        live = (snap.get("words") or {}).get("live", "live")
        banner = layout.runner_banner(snap)
        if snap.get("empty"):
            banner = snap["empty"]
        elif snap.get("error"):
            banner = f"Cannot read the project: {snap['error']}"
        parts = layout.browser_parts(snap, selected, project or "")
        projects = snap.get("projects") or []
        shown = next((p for p in projects if p["value"] == project), None)
        return (
            layout.queue_table(snap, selected),
            layout.held_table(snap, selected),
            layout.completed_table(snap, selected),
            banner,
            layout.add_options(snap),
            alive or not snap.get("rows"),
            not alive or bool(runner.get("stop_requested")),
            not alive,
            f"Start ({live} the queue)",
            layout.campaign_options(snap),
            parts["sequences"],
            parts["templates"],
            parts["subjects"],
            parts["title_sequences"],
            parts["title_templates"],
            parts["title_subjects"],
            parts["title_campaigns"],
            parts["campaigns"],
            [
                *projects,
                {
                    "label": "+ Connect or disconnect project folders ...",
                    "value": layout.CONNECT,
                    "title": "connect a project folder, or disconnect one; "
                    "remembered for the next start",
                },
            ],
            shown["title"] if shown else "",
            layout.connected_list(snap),
        )

    @app.callback(
        Output("new-project", "value"),
        Output("project-last", "data"),
        Output("connect-panel", "style"),
        Input("snapshot", "data"),
        Input("new-project", "value"),
        Input("btn-connect-close", "n_clicks"),
        State("project-last", "data"),
    )
    def _project_picked(snap, project, _close, last):
        """The project picker: the first project until one is picked (and
        again when the picked one is disconnected); its last entry opens
        the connected folders and leaves the project as it was."""
        names = [p["value"] for p in (snap or {}).get("projects") or []]
        shown, hidden = {"display": "block"}, {"display": "none"}
        if (snap or {}).get("error") and ctx.triggered_id == "snapshot":
            # A poll that could not read the projects says nothing about
            # which are connected: the one picked stays picked.
            return no_update, no_update, no_update
        if ctx.triggered_id == "btn-connect-close":
            return no_update, no_update, hidden
        if project == layout.CONNECT:
            back = last if last in names else (names[0] if names else None)
            return back, back, shown
        if project in names:
            return no_update, project, no_update
        if not names:
            # None connected (not merely before the first poll): the
            # folders are what there is to do.
            return None, None, shown if (snap or {}).get("empty") else no_update
        return names[0], names[0], no_update

    @app.callback(
        Output("work-campaign", "value"),
        Input("new-project", "value"),
        State("project-last", "data"),
        prevent_initial_call=True,
    )
    def _new_project(project, last):
        """Another project: its own campaigns, none picked yet."""
        if project == layout.CONNECT or project == last:
            return no_update
        return None

    @app.callback(
        Output("rev", "data", allow_duplicate=True),
        Output("message", "data", allow_duplicate=True),
        Output("selected", "data", allow_duplicate=True),
        Output("connect-path", "value"),
        Input("btn-connect", "n_clicks"),
        Input("connect-path", "n_submit"),
        Input({"type": "disconnect", "index": ALL}, "n_clicks"),
        State("connect-path", "value"),
        State("rev", "data"),
        *_EDIT_STATES,
        prevent_initial_call=True,
    )
    def _connect(_n, _submit, _x, path, rev, *edits):
        if not _clicked():
            return no_update, no_update, no_update, no_update
        dirty = _edited(*edits)
        if dirty:  # the editor is emptied below
            text = f"unsaved edits in {', '.join(dirty)}: save or discard them first"
            return no_update, _msg(text, False), no_update, no_update
        try:
            if isinstance(ctx.triggered_id, dict):
                text = bridge.disconnect(ctx.triggered_id["index"])
            else:
                text = bridge.connect(path or "")
        except GuiError as exc:
            return no_update, _msg(str(exc), False), no_update, no_update
        # Keys change with the projects open: what was selected is gone.
        return (rev or 0) + 1, _msg(text), None, ""

    @app.callback(
        Output("selected", "data"),
        Output("pending-select", "data"),
        Output("message", "data", allow_duplicate=True),
        Output("unsaved-warning", "style"),
        Output("unsaved-text", "children"),
        Input({"type": "qrow", "index": ALL}, "n_clicks"),
        Input({"type": "crow", "index": ALL}, "n_clicks"),
        Input({"type": "hrow", "index": ALL}, "n_clicks"),
        Input({"type": "brow", "kind": ALL, "index": ALL}, "n_clicks"),
        Input("btn-open-new-campaign", "n_clicks"),
        Input("btn-open-new-sequence", "n_clicks"),
        Input("btn-open-new-study", "n_clicks"),
        Input("btn-open-new-template", "n_clicks"),
        Input("work-campaign", "value"),
        Input({"type": "editmode", "index": ALL}, "n_clicks"),
        Input("btn-open-new-blank", "n_clicks"),
        Input("btn-open-new-fromtpl", "n_clicks"),
        Input("btn-open-report", "n_clicks"),
        Input({"type": "lrow", "index": ALL}, "n_clicks"),
        Input({"type": "loopentry", "index": ALL}, "n_clicks"),
        Input("btn-open-subjects", "n_clicks"),
        Input("btn-open-values", "n_clicks"),
        Input({"type": "lback", "index": ALL}, "n_clicks"),
        State("new-project", "value"),
        *_EDIT_STATES,
        State("selected", "data"),
        State("tab-id", "data"),
        prevent_initial_call=True,
    )
    def _select(*args):
        project, *edits, current, tab = args[18:]
        if not _clicked():
            return no_update, no_update, no_update, no_update, no_update
        trig = ctx.triggered_id
        if isinstance(trig, str):  # one of the New buttons
            kind = {
                "btn-open-new-campaign": "new-campaign",
                "btn-open-new-sequence": "new-sequence",
                "btn-open-new-study": "new-study",
                "btn-open-new-template": "new-template",
                "btn-open-new-blank": "new-blank",
                "btn-open-new-fromtpl": "new-from-template",
                "btn-open-report": "report",
                "btn-open-subjects": "template-inputs",
                "btn-open-values": "values",
            }.get(trig, "campaign")
            # The campaign picker: that campaign of the project worked on.
            key = f"{project or ''}::{args[8]}" if kind == "campaign" else ""
            if kind in ("template-inputs", "values"):
                key = project or ""
            target = {"kind": kind, "key": key}
        elif trig["type"] == "editmode":
            # Edit (nothing to lose) or Done editing (asks below if
            # something is not saved).
            if not current:
                return no_update, no_update, no_update, no_update, no_update
            target = {**current, "edit": trig["index"] == "edit"}
            if target["edit"] and current["kind"] == "template":
                return target, None, no_update, {"display": "none"}, ""
            if target["edit"]:
                try:  # the lease: refused while someone else edits it
                    bridge.begin_edit(current["kind"], current["key"], tab or "")
                except GuiError as exc:
                    return no_update, None, _msg(str(exc), False), no_update, ""
                return target, None, no_update, {"display": "none"}, ""
        elif trig["type"] == "brow":
            # Any one template input opens the project's list of them.
            key = (
                (project or "") if trig["kind"] == "template-inputs" else trig["index"]
            )
            target = {"kind": trig["kind"], "key": key}
        else:
            kind = {
                "qrow": "queue",
                "crow": "completed",
                "hrow": "hold",
                "lrow": "loop",
                "loopentry": "loopentry",
                "lback": "loop",  # from its study edited for the next rounds
            }[trig["type"]]
            target = {"kind": kind, "key": trig["index"]}
        hidden = {"display": "none"}
        same = (target.get("kind"), target.get("key")) == (
            (current or {}).get("kind"),
            (current or {}).get("key"),
        )
        again = same and trig_type(trig) != "editmode"
        if again:
            if target["kind"] == "report" or target["kind"].startswith("new-"):
                # What was typed or made there is not stored yet.
                return no_update, None, no_update, hidden, ""
            # Drawn again, as it is now (editing or not).
            target = {**current, "redraw": (current.get("redraw") or 0) + 1}
        if target == current:
            return no_update, None, no_update, hidden, ""
        dirty = _edited(*edits)
        if dirty:
            # Moving away redraws the editor and drops these edits: ask.
            where = target["key"] or target["kind"].replace("-", " ")
            if target["kind"] in ("values", "template-inputs"):  # a project's
                where = layout.details_title(target)[0][1].children
            then = "stop editing" if same else f"open {where}"
            if again:
                then = "see it as it is now"
            return (
                no_update,
                target,
                no_update,
                {"display": "block"},
                f"Unsaved edits in {', '.join(dirty)}. Stay to save them, or "
                f"discard them and {then}.",
            )
        return target, None, no_update, hidden, ""

    @app.callback(
        Output("selected", "data", allow_duplicate=True),
        Output("pending-select", "data", allow_duplicate=True),
        Output("unsaved-warning", "style", allow_duplicate=True),
        Input("btn-unsaved-stay", "n_clicks"),
        Input("btn-unsaved-discard", "n_clicks"),
        State("pending-select", "data"),
        prevent_initial_call=True,
    )
    def _unsaved_choice(_stay, _discard, pending):
        """The warning's answer: stay (keep editing) or discard the edits
        and open what was clicked."""
        if not _clicked():
            return no_update, no_update, no_update
        hidden = {"display": "none"}
        if ctx.triggered_id == "btn-unsaved-discard" and pending:
            return pending, None, hidden
        return no_update, None, hidden

    @app.callback(
        Output("pending-select", "data", allow_duplicate=True),
        Output("unsaved-warning", "style", allow_duplicate=True),
        Input("selected", "data"),
        prevent_initial_call=True,
    )
    def _clear_warning(_selected):
        """Whatever moved the selection (a ▶, a requeue, a New made), the
        warning about the pane it left is moot."""
        return None, {"display": "none"}

    @app.callback(
        Output("message", "data", allow_duplicate=True),
        Output("edit-seen", "data"),
        Input("poll", "n_intervals"),
        Input("selected", "data"),
        State("tab-id", "data"),
        State("edit-seen", "data"),
        prevent_initial_call=True,
    )
    def _keep_editing(_n, selected, tab, kept):
        """Renew this tab's lease of the study in Edit mode (so an agent
        or another tab leaves it alone), or drop it once it is no longer
        edited in this tab."""
        why = bridge.keep_editing(selected, tab or "", kept)
        seen = bridge.seen(tab or "")
        return (
            _msg(why, False) if why else no_update,
            no_update if seen == kept else seen,
        )

    @app.callback(
        Output("report-runs", "value"),
        Input({"type": "report-pick", "index": ALL}, "n_clicks"),
        State("report-runs", "options"),
        State("report-latest", "data"),
        prevent_initial_call=True,
    )
    def _report_pick(_clicks, options, latest):
        """Latest of each, All or None: the report's choice of studies."""
        if not _clicked():
            raise PreventUpdate
        which = ctx.triggered_id["index"]
        if which == "all":
            return [o["value"] for o in options or []]
        if which == "none":
            return []
        return list(latest or [])

    @app.callback(
        Output("report-runs", "options"),
        Output("report-latest", "data"),
        Output("btn-report-older", "style"),
        Input("btn-report-older", "n_clicks"),
        prevent_initial_call=True,
    )
    def _report_older(n):
        """Every completed study to choose from, what is ticked kept."""
        if not n:
            raise PreventUpdate
        found = bridge.report_runs()
        return (
            layout.report_options(found["runs"]),
            found["chosen"],
            {"display": "none"},
        )

    @app.callback(
        Output("report-modes", "data"),
        Input("btn-report-add-mode", "n_clicks"),
        State("report-modes", "data"),
        prevent_initial_call=True,
    )
    def _add_report_mode(n, rows):
        if not n or rows is None:
            raise PreventUpdate
        return list(rows) + [
            {"mode": "", "kind": "transmon", "asymmetry": "", "low": "", "high": ""}
        ]

    @app.callback(
        Output("report-out", "children"),
        Output("message", "data", allow_duplicate=True),
        Output("report-drawn", "data"),
        Input("btn-make-report", "n_clicks"),
        State("report-runs", "value"),
        State("report-fab", "value"),
        State("report-kind", "value"),
        State("report-project", "data"),
        State("report-modes", "data"),
        State("report-drawn", "data"),
        prevent_initial_call=True,
    )
    def _make_report(n, keys, fabrication, kind, project, modes, drawn):
        if not n:
            raise PreventUpdate
        try:
            made = bridge.make_report(
                list(keys or []),
                fabrication or "",
                project or "",
                modes=None if modes is None else list(modes),
                drawn=drawn,
            )
        except GuiError as exc:
            return no_update, _msg(str(exc), False), no_update
        return (
            layout.report_output(made, kind or "brief"),
            _msg(f"report written to {made['folder']}"),
            made.get("drawn", no_update),
        )

    @app.callback(
        Output("details-problems", "children"),
        Input("snapshot", "data"),
        Input("selected", "data"),
    )
    def _details_problems(snap, selected):
        return layout.details_problems(snap or {}, selected)

    @app.callback(
        Output("details", "children"),
        Output("details-orig", "data"),
        Input("selected", "data"),
        Input("new-project", "value"),
        Input("work-campaign", "value"),
        State("snapshot", "data"),
        *_EDIT_STATES,
    )
    def _details(selected, new_project, work_campaign, snap, *edits):
        if new_project == layout.CONNECT:
            raise PreventUpdate
        # Redrawn on selection only -- never on a poll, a save or a
        # create/delete (those update their own pane), any of which
        # would wipe a half-typed edit in another tab. The one exception:
        # picking the project redraws a New view, which is made for it
        # (a sequence begun stays, and is saved in the project it names).
        if not selected:
            return layout.details(None, {}), None
        kind, key = selected.get("kind"), selected.get("key") or ""
        # A pick of the project or campaign redraws only a New view; the
        # campaign picker also selects, and then both come at once.
        picked_only = "selected.data" not in ctx.triggered_prop_ids
        if picked_only and not str(kind).startswith("new-"):
            return no_update, no_update
        if picked_only and kind == "new-sequence" and _edited(*edits):
            return no_update, no_update
        drawn = ((edits[_ORIG] if edits else None) or {}).get("form")
        if picked_only and kind == "new-campaign" and drawn == kind:
            return no_update, no_update  # the same form for every project
        snap = snap or {}
        try:
            multi = not bridge.workspace.single
            project = (new_project or "") if multi else ""
            if multi and kind.startswith("new-") and not project:
                return (
                    layout.editor_message("Pick the project first."),
                    None,
                )
            if kind in ("new-study", "new-template", "new-blank", "new-from-template"):
                return (
                    layout.new_study_view(
                        snap,
                        project,
                        work_campaign or "",
                        template=kind == "new-template",
                        mode={
                            "new-blank": "blank",
                            "new-from-template": "template",
                        }.get(kind, ""),
                    ),
                    None,
                )
            if kind == "new-campaign":
                return layout.new_campaign_view(), {"form": kind}
            if kind == "report":
                return layout.report_view(bridge.report_view(project)), None
            if kind in ("sequence", "new-sequence"):
                view = bridge.sequence_view(key, project)
                return layout.sequence_editor(view), {
                    "seq": layout.sequence_fields(view)
                }
            if kind == "template":
                view = bridge.template_view(key)
                page = bridge.template_page(key) if selected.get("edit") else None
                if not page:
                    return layout.template_view(view), None
                kept = template_edit.drafts(page)
                return layout.template_view(view, page, kept), {
                    "tpl": kept,
                    "forms": template_edit.all_values(kept),
                }
            if kind == "template-inputs":
                data = bridge.inputs_view(key if multi else "")
                return template_inputs.view(data), {"subj": data["rows"]}
            if kind == "values":
                return (
                    layout.values_view(bridge.values_view(key if multi else "")),
                    None,
                )
            if kind == "loop":
                return layout.loop_view(bridge.loop_view(key)), None
            if kind == "loopentry":
                return layout.loop_entry_view(bridge.loop_entry_view(key)), None
            if kind == "campaign":
                project, _, local = key.rpartition("::")
                return (
                    layout.campaign_view(
                        bridge.campaign_view(local, project if multi else "")
                    ),
                    None,
                )
            data = bridge.details(kind, key)
        except GuiError as exc:
            return layout.editor_message(str(exc)), None
        editing = kind in ("queue", "hold") and bool(selected.get("edit"))

        forms_now = {}
        for spec in data.get("files") or []:
            forms_now.update(form_layout.form_values(spec, editing))
        orig = {
            "forms": forms_now,
            "job": layout.job_fields(
                data.get("job") or {}, data.get("settings_keys") or ()
            ),
        }
        return layout.details(data, (snap or {}).get("words") or {}, editing), orig

    @app.callback(
        Output("rev", "data", allow_duplicate=True),
        Output("message", "data", allow_duplicate=True),
        Output("selected", "data", allow_duplicate=True),
        Input({"type": "act", "action": ALL, "index": ALL}, "n_clicks"),
        State("rev", "data"),
        State("selected", "data"),
        State("tab-id", "data"),
        *_EDIT_STATES,
        prevent_initial_call=True,
    )
    def _act(_clicks, rev, selected, tab, *edits):
        if not _clicked():
            return no_update, no_update, no_update
        job_id, action = ctx.triggered_id["index"], ctx.triggered_id["action"]
        if action == "unpark-bar":  # the edit bar's ▶: the row's has "unpark"
            action = "unpark"
        shown = (selected or {}).get("key") == job_id
        follow = no_update
        if shown and action in ("park", "unpark", "remove"):
            dirty = _edited(*edits)
            if dirty:
                # Moving the study redraws the editor: its edits would go.
                verb = {
                    "park": "putting it on hold",
                    "unpark": "queueing it",
                    "remove": "removing it",
                }[action]
                return (
                    no_update,
                    _msg(
                        f"{job_id} has unsaved edits in {', '.join(dirty)}: "
                        f"save them before {verb}",
                        False,
                    ),
                    no_update,
                )
        try:
            if action == "remove":
                text = bridge.remove(job_id, tab or "")
                follow = None if shown else no_update
            elif action == "park":
                text = bridge.park(job_id, tab or "")
                if shown:
                    follow = {"kind": "hold", "key": bridge.hold_key_of(job_id)}
            elif action == "unpark":
                text = bridge.unpark(job_id, tab or "")
                if shown:
                    follow = {"kind": "queue", "key": _queued_key(text)}
            else:
                bridge.move(job_id, -1 if action == "up" else 1)
                text = f"moved {job_id}"
            return (rev or 0) + 1, _msg(text), follow
        except GuiError as exc:
            return (rev or 0) + 1, _msg(str(exc), False), no_update

    @app.callback(
        Output("rev", "data", allow_duplicate=True),
        Output("message", "data", allow_duplicate=True),
        Output("selected", "data", allow_duplicate=True),
        Input("btn-new-campaign", "n_clicks"),
        State("campaign-key", "value"),
        State("campaign-question", "value"),
        State("campaign-own-store", "value"),
        State("new-project", "value"),
        State("rev", "data"),
        prevent_initial_call=True,
    )
    def _new_campaign(n, key, question, own, project, rev):
        if not n:
            return no_update, no_update, no_update
        if not (key or "").strip():
            return no_update, _msg("name the campaign first", False), no_update
        key = key.strip().replace("\\", "/").strip("/")
        multi = not bridge.workspace.single
        try:
            text = bridge.new_campaign(
                key,
                question or "",
                "own" in (own or []),
                (project or "") if multi else "",
            )
        except GuiError as exc:
            return no_update, _msg(str(exc), False), no_update
        shown = f"{project}::{key}" if multi else key
        return (rev or 0) + 1, _msg(text), {"kind": "campaign", "key": shown}

    @app.callback(
        Output("rev", "data", allow_duplicate=True),
        Output("message", "data", allow_duplicate=True),
        Input({"type": "promote", "index": ALL}, "n_clicks"),
        State("rev", "data"),
        prevent_initial_call=True,
    )
    def _promote(_clicks, rev):
        if not _clicked():
            return no_update, no_update
        project, _, key = ctx.triggered_id["index"].partition("::")
        try:
            text = bridge.promote(key, "" if bridge.workspace.single else project)
        except GuiError as exc:
            return no_update, _msg(str(exc), False)
        return (rev or 0) + 1, _msg(text)

    @app.callback(
        Output("rev", "data", allow_duplicate=True),
        Output("message", "data", allow_duplicate=True),
        Output("selected", "data", allow_duplicate=True),
        Input({"type": "cset", "index": ALL}, "n_clicks"),
        State({"type": "cset-name", "index": ALL}, "value"),
        State({"type": "cset-value", "index": ALL}, "value"),
        State({"type": "cset-why", "index": ALL}, "value"),
        State("rev", "data"),
        State("selected", "data"),
        prevent_initial_call=True,
    )
    def _set_value(_clicks, names, values, whys, rev, selected):
        """A design variable of a project or a campaign set, with a
        record; its view drawn again with it."""
        if not _clicked() or not names:
            return no_update, no_update, no_update
        name, value, why = names[0], values[0], whys[0]
        project, _, key = ctx.triggered_id["index"].partition("::")
        try:
            text = bridge.set_value(
                key,
                name or "",
                value or "",
                why or "",
                "" if bridge.workspace.single else project,
            )
        except GuiError as exc:
            return no_update, _msg(str(exc), False), no_update
        again = {**(selected or {}), "redraw": (rev or 0) + 1}
        return (rev or 0) + 1, _msg(text), again

    @app.callback(
        Output("rev", "data", allow_duplicate=True),
        Output("message", "data", allow_duplicate=True),
        Input("drag-order", "data"),
        State("rev", "data"),
        prevent_initial_call=True,
    )
    def _drop(dropped, rev):
        order = (dropped or {}).get("order")
        if not order:
            return no_update, no_update
        try:
            bridge.reorder(order)
        except GuiError as exc:
            return (rev or 0) + 1, _msg(str(exc), False)
        return (rev or 0) + 1, _msg("queue reordered")

    @app.callback(
        Output("rev", "data", allow_duplicate=True),
        Output("message", "data", allow_duplicate=True),
        Output("add-why", "value"),
        Output("add-simonly", "value"),
        Output("add-needs", "value", allow_duplicate=True),
        Input("btn-add", "n_clicks"),
        State("add-choice", "value"),
        State("add-campaign", "value"),
        State("add-why", "value"),
        State("add-simonly", "value"),
        State("add-needs", "value"),
        State("rev", "data"),
        prevent_initial_call=True,
    )
    def _add(_n, choice, campaign, why, simonly, needs, rev):
        """A study, or every study of a study sequence template, into the
        queue (in the picked campaign), with why. Edit a template in the
        editor."""
        if not choice:
            return (
                no_update,
                _msg("pick something to add first", False),
                no_update,
                no_update,
                no_update,
            )
        kind, key = choice.split(":", 1)
        try:
            text = bridge.add(
                kind,
                key,
                campaign or "",
                why=(why or "").strip(),
                simulation_only="on" in (simonly or []),
                needs=[n.rpartition("/")[2] for n in needs or []],
            )
            return (rev or 0) + 1, _msg(text), "", [], []
        except GuiError as exc:
            return (rev or 0) + 1, _msg(str(exc), False), *[no_update] * 3

    @app.callback(
        Output("rev", "data", allow_duplicate=True),
        Output("message", "data", allow_duplicate=True),
        Output("details-orig", "data", allow_duplicate=True),
        Output("selected", "data", allow_duplicate=True),
        Input("btn-save-job", "n_clicks"),
        State("selected", "data"),
        State({"type": "jf", "name": ALL}, "value"),
        State({"type": "jf", "name": ALL}, "id"),
        State("details-orig", "data"),
        State("rev", "data"),
        State({"type": "ff", "file": ALL, "path": ALL}, "value"),
        State({"type": "ff", "file": ALL, "path": ALL}, "id"),
        State({"type": "fo", "file": ALL, "key": ALL, "part": ALL}, "value"),
        State({"type": "fo", "file": ALL, "key": ALL, "part": ALL}, "id"),
        State("tab-id", "data"),
        prevent_initial_call=True,
    )
    def _save_job(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        n, selected, values, ids, orig, rev, ff, ff_ids, fo, fo_ids, tab=None
    ):
        if not n or not selected or selected.get("kind") not in ("queue", "hold"):
            return no_update, no_update, no_update, no_update
        form = {i["name"]: v for i, v in zip(ids, values)}
        try:
            fields = {
                "settings": _settings_from(form),
                "checks": layout.checks_list(form.get("checks")),
                "on_failure": form.get("on_failure") or "abort",
                "save": layout.save_from(form.get("save")),
                "needs": list(form.get("needs") or []),
                "analysis": form.get("analysis") or "",
                "notes": form.get("notes") or "",
                "campaign": form.get("campaign") or "",
            }
            with bridge.saving_from(tab):
                text = bridge.save_job(selected["key"], fields)
        except (GuiError, ValueError) as exc:
            return no_update, _msg(str(exc), False), no_update, no_update
        was = (orig or {}).get("job") or {}
        moved = fields["campaign"] != (was.get("campaign") or "")
        if moved or fields["analysis"] != (was.get("analysis") or ""):
            # Another campaign, other design variables; another analysis,
            # other outputs: the study is drawn again with them -- unless
            # another tab has edits, which the redraw would drop.
            dirty = _unsaved(
                form_layout.current_values(ff, ff_ids, fo, fo_ids), [], [], orig
            )
            if not dirty:
                return (rev or 0) + 1, _msg(text), no_update, dict(selected)
            if moved:
                text += (
                    f"; {', '.join(dirty)} still show the old campaign's values: "
                    f"save them, then open the study again to see the new ones"
                )
        orig = dict(orig or {})
        orig["job"] = form
        return (rev or 0) + 1, _msg(text), orig, no_update

    @app.callback(
        Output("rev", "data", allow_duplicate=True),
        Output("message", "data", allow_duplicate=True),
        Output("details-orig", "data", allow_duplicate=True),
        Output({"type": "file-pane", "name": ALL}, "children"),
        Output("selected", "data", allow_duplicate=True),
        Input({"type": "file-save", "name": ALL}, "n_clicks"),
        Input({"type": "fop", "file": ALL, "path": ALL, "op": ALL}, "n_clicks"),
        Input({"type": "fadd", "file": ALL, "path": ALL}, "n_clicks"),
        Input({"type": "tload", "file": ALL}, "n_clicks"),
        Input({"type": "tsave", "file": ALL}, "n_clicks"),
        State({"type": "ff", "file": ALL, "path": ALL}, "value"),
        State({"type": "ff", "file": ALL, "path": ALL}, "id"),
        State({"type": "fo", "file": ALL, "key": ALL, "part": ALL}, "value"),
        State({"type": "fo", "file": ALL, "key": ALL, "part": ALL}, "id"),
        State({"type": "fadd-choice", "file": ALL, "path": ALL}, "value"),
        State({"type": "fadd-choice", "file": ALL, "path": ALL}, "id"),
        State({"type": "tload-choice", "file": ALL}, "value"),
        State({"type": "tload-choice", "file": ALL}, "id"),
        State({"type": "tsave-name", "file": ALL}, "value"),
        State({"type": "tsave-name", "file": ALL}, "id"),
        State({"type": "study-pick", "file": ALL}, "value"),
        State({"type": "study-pick", "file": ALL}, "id"),
        State("selected", "data"),
        State("details-orig", "data"),
        State("rev", "data"),
        State("tab-id", "data"),
        prevent_initial_call=True,
    )
    def _file(
        _s,
        _o,
        _a,
        _l,
        _t,
        ff,
        ff_ids,
        fo,
        fo_ids,
        add_choice,
        add_ids,
        load_choice,
        load_ids,
        tpl_name,
        tpl_ids,
        picks,
        pick_ids,
        selected,
        orig,
        rev,
        tab=None,
    ):
        """Save a file's form, or duplicate / switch off / remove one of
        its items (the form's other edits are saved with it). Only that
        file's pane is redrawn, so edits in the other tabs survive."""
        panes = [no_update] * len(ctx.outputs_list[3])
        if (
            not _clicked()
            or not selected
            or selected.get("kind") not in ("queue", "hold", "template")
        ):
            return no_update, no_update, no_update, panes, no_update
        trig = ctx.triggered_id
        name = trig.get("name") or trig.get("file")
        key = selected["key"]
        edits = {
            i["path"]: v for i, v in zip(ff_ids or [], ff or []) if i["file"] == name
        }
        if selected["kind"] == "template":
            typed: dict = {}
            for i, v in zip(ff_ids or [], ff or []):
                typed.setdefault(i["file"], {})[i["path"]] = v
            return _template_file(
                trig,
                name,
                typed,
                next(
                    (
                        v
                        for i, v in zip(add_ids or [], add_choice or [])
                        if (i["file"], i["path"]) == (name, trig.get("path"))
                    ),
                    "",
                ),
                selected,
                orig or {},
                rev,
            )
        rows: dict = {}
        for i, v in zip(fo_ids or [], fo or []):
            if i["file"] == name:
                own, text = rows.get(i["key"], (False, ""))
                if i["part"] == "set":
                    own = bool(v)
                else:
                    text = v
                rows[i["key"]] = (own, text)

        def picked(values, ids, **match):
            return next(
                (
                    v
                    for i, v in zip(ids or [], values or [])
                    if all(i.get(k) == m for k, m in match.items())
                ),
                None,
            )

        def save() -> str:
            if trig["type"] == "fop":
                path = forms.unkey(trig["path"])
                return bridge.form_op(key, name, path, trig["op"], edits)
            if trig["type"] == "fadd":
                return bridge.form_add(
                    key,
                    name,
                    forms.unkey(trig["path"]),
                    picked(add_choice, add_ids, file=name, path=trig["path"]) or "",
                    edits,
                )
            if trig["type"] == "tload":
                choice = picked(load_choice, load_ids, file=name) or ""
                return bridge.load_targets(key, name, choice, edits)
            if trig["type"] == "tsave":
                template = picked(tpl_name, tpl_ids, file=name) or ""
                return bridge.save_targets_template(key, name, template, edits)
            return bridge.save_form(
                key,
                name,
                edits=edits if not rows else None,
                overrides=rows if rows else None,
            )

        try:
            with bridge.saving_from(tab):
                text = save()
            spec = bridge.file_spec(key, name)
        except GuiError as exc:
            return no_update, _msg(str(exc), False), no_update, panes, no_update
        panes = [
            (
                # the study picked stays picked
                form_layout.file_form(
                    {**spec, "picked": picked(picks, pick_ids, file=name) or 0}, True
                )
                if out["id"]["name"] == name
                else no_update
            )
            for out in ctx.outputs_list[3]
        ]
        orig = dict(orig or {})
        kept = {
            k: v
            for k, v in (orig.get("forms") or {}).items()
            if not k.startswith(f"{name}|")
        }
        kept.update(form_layout.form_values(spec, True))
        orig["forms"] = kept
        return (
            (rev or 0) + 1,
            _msg(text, "cannot run" not in text),
            orig,
            panes,
            no_update,
        )

    def _template_file(trig, name, typed, choice, selected, orig, rev):
        """``_file`` on a template's page: an item added, removed or
        switched stays on the page (``typed``: each pane's fields); Save
        template writes all of it and draws the page again."""
        names = [out["id"]["name"] for out in ctx.outputs_list[3]]
        panes = [no_update] * len(names)
        key, kept = selected["key"], dict(orig.get("tpl") or {})
        try:
            if trig["type"] != "file-save":
                kept[name] = template_edit.change(
                    bridge, key, kept[name], trig, choice or "", typed.get(name) or {}
                )
                orig = {
                    **orig,
                    "tpl": kept,
                    "forms": {
                        **(orig.get("forms") or {}),
                        **template_edit.values(name, kept[name]),
                    },
                }
                redrawn = {name: template_edit.form(name, kept[name]), "ask": []}
                panes = [redrawn.get(n, no_update) for n in names]
                return no_update, _msg("not saved yet"), orig, panes, no_update
            if name == "back":
                panes = [[] if n == "ask" else no_update for n in names]
                return no_update, no_update, no_update, panes, no_update
            # What was asked about is what may be saved: with more edits
            # since, it is asked again.
            lines = template_edit.shared_changes(kept, typed)
            more = name != "template" and lines != orig.get("asked")
            if lines and (name == "template" or more):
                asked = template_edit.question(lines, more)
                panes = [asked if n == "ask" else no_update for n in names]
                orig = {**orig, "asked": lines}
                return no_update, no_update, orig, panes, no_update
            files, made = template_edit.save(bridge, key, kept, typed, name)
            page = bridge.template_page(made)
        except GuiError as exc:
            # Also by the button: the page's message may be out of view.
            why = html.Div(str(exc), className="qs-problems")
            panes = [[why] if n == "ask" else no_update for n in names]
            return no_update, _msg(str(exc), False), no_update, panes, no_update
        fresh = template_edit.drafts(page)
        drawn = layout.template_panes(page, fresh)
        return (
            (rev or 0) + 1,
            _msg(f"saved {files}" if files else "nothing to save"),
            {"tpl": fresh, "forms": template_edit.all_values(fresh)},
            [drawn[n] for n in names],
            {**selected, "key": made} if made != key else no_update,
        )

    def _requeue_one(name, rev, edits=()):
        try:
            text = bridge.requeue(name)
        except GuiError as exc:
            return (rev or 0) + 1, _msg(str(exc), False), no_update
        if edits and _edited(*edits):  # opening the copy would drop them
            return (rev or 0) + 1, _msg(text), no_update
        return (rev or 0) + 1, _msg(text), {"kind": "queue", "key": _queued_key(text)}

    @app.callback(
        Output("rev", "data", allow_duplicate=True),
        Output("message", "data", allow_duplicate=True),
        Output("selected", "data", allow_duplicate=True),
        Input({"type": "requeue", "index": ALL}, "n_clicks"),
        State("rev", "data"),
        *_EDIT_STATES,
        prevent_initial_call=True,
    )
    def _requeue_row(_rows, rev, *edits):
        if not _clicked():
            return no_update, no_update, no_update
        return _requeue_one(ctx.triggered_id["index"], rev, edits)

    @app.callback(
        Output("rev", "data", allow_duplicate=True),
        Output("message", "data", allow_duplicate=True),
        Output("selected", "data", allow_duplicate=True),
        Input("btn-reanalyse", "n_clicks"),
        State("selected", "data"),
        State("rev", "data"),
        prevent_initial_call=True,
    )
    def _reanalyse(n, selected, rev):
        """A completed study's analysis again, on its records; the open
        study is drawn again with its new outputs."""
        if not n or not selected or selected.get("kind") != "completed":
            return no_update, no_update, no_update
        try:
            text = bridge.reanalyse(selected["key"])
        except GuiError as exc:
            return no_update, _msg(str(exc), False), no_update
        return (
            (rev or 0) + 1,
            _msg(text, "did not hold" not in text),
            {**selected, "redraw": (selected.get("redraw") or 0) + 1},
        )

    # Its own callback: the button exists only while a completed study
    # is selected, and a callback whose static input is absent from the
    # page never fires, which would silence the row buttons above too.
    @app.callback(
        Output("rev", "data", allow_duplicate=True),
        Output("message", "data", allow_duplicate=True),
        Output("selected", "data", allow_duplicate=True),
        Input("btn-edit-copy", "n_clicks"),
        State("selected", "data"),
        State("rev", "data"),
        prevent_initial_call=True,
    )
    def _edit_copy(n, selected, rev):
        """A run study is read only: Edit copy makes a new study from it,
        on hold, and opens that for editing."""
        if not n or not selected or selected.get("kind") != "completed":
            return no_update, no_update, no_update
        try:
            key = bridge.edit_copy(selected["key"])
        except GuiError as exc:
            return no_update, _msg(str(exc), False), no_update
        return (
            (rev or 0) + 1,
            _msg(
                f"made {key.rsplit('/', 1)[-1]} on hold, a copy of "
                f"{selected['key'].rsplit('/', 1)[-1]}: edit it, then add it "
                "to the queue"
            ),
            {"kind": "hold", "key": key, "edit": True},
        )

    @app.callback(
        Output("message", "data", allow_duplicate=True),
        Output("rev", "data", allow_duplicate=True),
        Input("btn-check", "n_clicks"),
        Input("btn-stop", "n_clicks"),
        Input("btn-reload", "n_clicks"),
        State("rev", "data"),
        prevent_initial_call=True,
    )
    def _control(_check, _stop, _reload, rev):
        trig = ctx.triggered_id
        try:
            if trig == "btn-check":
                bad = {k: v for k, v in bridge.check_all().items() if v}
                if not bad:
                    return (
                        _msg("every queued study rebuilds from its " "files"),
                        (rev or 0) + 1,
                    )
                first = next(iter(bad.items()))
                return (
                    _msg(
                        f"{len(bad)} cannot run; {first[0]}: " f"{first[1][0]}",
                        False,
                    ),
                    (rev or 0) + 1,
                )
            if trig == "btn-stop":
                return _msg(bridge.stop()), (rev or 0) + 1
            bridge.reload()
            return _msg("templates reloaded"), (rev or 0) + 1
        except GuiError as exc:
            return _msg(str(exc), False), (rev or 0) + 1

    @app.callback(
        Output("confirm-stop-now", "displayed"),
        Input("btn-stop-now", "n_clicks"),
        prevent_initial_call=True,
    )
    def _ask_stop_now(n):
        return bool(n)

    @app.callback(
        Output("message", "data", allow_duplicate=True),
        Output("rev", "data", allow_duplicate=True),
        Input("confirm-stop-now", "submit_n_clicks"),
        State("rev", "data"),
        prevent_initial_call=True,
    )
    def _stop_now(n, rev):
        if not n:
            return no_update, no_update
        try:
            return _msg(bridge.stop_now()), (rev or 0) + 1
        except GuiError as exc:
            return _msg(str(exc), False), (rev or 0) + 1

    @app.callback(
        Output("confirm-start", "displayed"),
        Output("confirm-start", "message"),
        Input("btn-start", "n_clicks"),
        State("snapshot", "data"),
        prevent_initial_call=True,
    )
    def _ask_start(_n, snap):
        words = (snap or {}).get("words") or {}
        count = len((snap or {}).get("rows") or [])
        return True, (
            f"{words.get('live', 'Run').capitalize()} the {count} queued "
            f"{layout.plural(words.get('task', 'task'), count)}, in order? This "
            f"uses the real solver, and those set to write back (when on target, "
            f"or always) write the {words.get('store', 'store')}."
        )

    @app.callback(
        Output("message", "data", allow_duplicate=True),
        Output("rev", "data", allow_duplicate=True),
        Input("confirm-start", "submit_n_clicks"),
        State("rev", "data"),
        prevent_initial_call=True,
    )
    def _start(_n, rev):
        try:
            return _msg(bridge.start()), (rev or 0) + 1
        except GuiError as exc:
            return _msg(str(exc), False), (rev or 0) + 1

    @app.callback(
        Output("inspect", "children", allow_duplicate=True),
        Output("inspect", "style", allow_duplicate=True),
        Input("selected", "data"),
        prevent_initial_call=True,
    )
    def _hide_inspect(_selected):
        """Another study or template picked: its As JSON is closed."""
        return "", {"display": "none"}

    @app.callback(
        Output("inspect", "children"),
        Output("inspect", "style"),
        Input("btn-inspect", "n_clicks"),
        State("selected", "data"),
        prevent_initial_call=True,
    )
    def _inspect(_n, selected):
        # Only on a real click: the button is drawn anew with each study,
        # and that alone must not open the box.
        if (
            not _clicked()
            or not selected
            or selected.get("kind") not in ("queue", "hold")
        ):
            return no_update, no_update
        try:
            text = json.dumps(bridge.describe(selected["key"]), indent=1, default=str)
        except Exception as exc:  # noqa: BLE001 -- shown, not raised
            text = f"cannot inspect {selected['key']}: {exc}"
        return text, {"display": "block"}

    @app.callback(
        Output("log", "children"),
        Input("poll", "n_intervals"),
        Input("rev", "data"),
    )
    def _log(_n, _rev):
        try:
            return bridge.log_tail() or "no runner log yet"
        except Exception as exc:  # noqa: BLE001
            return str(exc)

    @app.callback(
        Output("message-view", "children"),
        Output("message-view", "style"),
        Output("message-view", "title"),
        Output("message-timer", "disabled"),
        Output("message-timer", "n_intervals"),
        Input("message", "data"),
    )
    def _show(message):
        """A note goes by on its own; an error stays until clicked."""
        if not message:
            return "", {}, "", True, 0
        ok = bool(message.get("ok"))
        colour = "#1b5e20" if ok else "#b71c1c"
        return (
            message.get("text", ""),
            {"color": colour, "cursor": "pointer"},
            "click to dismiss",
            not ok,
            0,
        )

    @app.callback(
        Output("message", "data", allow_duplicate=True),
        Input("message-timer", "n_intervals"),
        Input("message-view", "n_clicks"),
        prevent_initial_call=True,
    )
    def _dismiss(ticks, clicks):
        if not (ticks or clicks):
            return no_update
        return None


def _settings_from(form: dict) -> dict:
    """The study's settings from its per-setting fields; an empty field
    is left out (the project's default applies)."""
    out = {}
    for name, text in form.items():
        if not name.startswith("setting:"):
            continue
        text = (text or "").strip()
        if not text:
            continue
        wrong = forms.unread(text).get("wrong")
        if wrong:
            raise ValueError(f"not saved: {name[len('setting:') :]}: {wrong}")
        try:
            out[name[len("setting:") :]] = numbers(yaml.safe_load(text))
        except yaml.YAMLError as exc:
            raise ValueError(f"{name[8:]}: {text!r} does not read") from exc
    return out


#: Every input of the editor, then what it was drawn with: what
#: ``_edited`` compares to tell unsaved edits.
_EDIT_STATES = (
    State({"type": "ff", "file": ALL, "path": ALL}, "value"),
    State({"type": "ff", "file": ALL, "path": ALL}, "id"),
    State({"type": "fo", "file": ALL, "key": ALL, "part": ALL}, "value"),
    State({"type": "fo", "file": ALL, "key": ALL, "part": ALL}, "id"),
    State({"type": "jf", "name": ALL}, "value"),
    State({"type": "jf", "name": ALL}, "id"),
    State({"type": "seq", "name": ALL}, "value"),
    State({"type": "seq", "name": ALL}, "id"),
    State({"type": "seqrow", "field": ALL, "index": ALL}, "value"),
    State({"type": "seqrow", "field": ALL, "index": ALL}, "data"),
    State({"type": "seqrow", "field": ALL, "index": ALL}, "id"),
    State({"type": "subj", "field": ALL, "index": ALL}, "value"),
    State({"type": "subj", "field": ALL, "index": ALL}, "id"),
    State("details-orig", "data"),
    # A loop's values, and its study open in Edit for next rounds.
    State({"type": "loopedit", "index": ALL}, "value"),
    State({"type": "loopdrawn", "index": ALL}, "data"),
    State({"type": "ledrawn", "index": ALL}, "data"),
    State({"type": "leset", "name": ALL}, "value"),
    State({"type": "leset", "name": ALL}, "id"),
    State({"type": "lefile", "name": ALL}, "data"),
    State({"type": "lefile", "name": ALL}, "id"),
    State({"type": "leff", "file": ALL, "path": ALL}, "value"),
    State({"type": "leff", "file": ALL, "path": ALL}, "id"),
    State({"type": "leraw", "name": ALL}, "value"),
    State({"type": "leraw", "name": ALL}, "id"),
)


#: Where in them what was last drawn is.
_ORIG = [s.component_id for s in _EDIT_STATES].index("details-orig")


def _edited(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    ff,
    ff_ids,
    fo,
    fo_ids,
    fields,
    field_ids,
    seq,
    seq_ids,
    rvalues,
    rdatas,
    rids,
    svalues,
    sids,
    orig,
    loop_texts=(),
    loop_drawn=(),
    entry_drawn=(),
    *entry,
) -> list[str]:
    """What in the editor has edits not saved yet ([] for none), from
    the values of ``_EDIT_STATES``."""
    dirty = _unsaved(
        form_layout.current_values(ff, ff_ids, fo, fo_ids), fields, field_ids, orig
    )
    if seq_ids and (orig or {}).get("seq") is not None:
        now = layout.seq_state(
            {i["name"]: v for i, v in zip(seq_ids, seq)},
            _rows_from(rvalues, rdatas, rids),
        )
        if now != orig["seq"]:
            dirty.append("the study sequence")
    subj = (orig or {}).get("subj")
    if subj is not None and template_inputs.rows_from(svalues, sids) != subj:
        dirty.append("the template inputs")
    if any((a or "") != (b or "") for a, b in zip(loop_texts, loop_drawn)):
        dirty.append("the loop's values")
    if entry_drawn:
        dirty += _entry_edited(entry_drawn[0], *entry)
    dirty += [x for x in template_edit.unsaved(orig) if x not in dirty]
    return dirty


def _entry_edited(drawn: dict, sets, set_ids, texts, text_ids, *fields) -> list[str]:
    """What of a loop's study, open in Edit for next rounds, is not as it
    was drawn."""
    now = {i["name"]: v or "" for i, v in zip(set_ids, sets)}
    out = [k for k in ("settings", "analysis") if now.get(k, "") != (drawn[k] or "")]
    try:
        files = _entry_texts(texts, text_ids, *fields)
    except GuiError:
        return [*out, "its files"]  # something typed cannot be read
    return out + [k for k, v in files.items() if v != (drawn["files"] or {}).get(k)]


def _unsaved(now: dict, fields, field_ids, orig) -> list[str]:
    """Names of the files (and the study settings) whose inputs differ from what
    was last drawn or saved."""
    orig = orig or {}
    before = orig.get("forms") or {}
    job = orig.get("job") or {}
    dirty = sorted({k.split("|", 1)[0] for k, v in now.items() if before.get(k) != v})

    def differs(name, value) -> bool:
        if name in ("checks", "needs"):  # in the order they were picked
            return sorted(value or []) != sorted(job.get(name) or [])
        return value != job.get(name)

    if any(differs(i["name"], v) for i, v in zip(field_ids or [], fields or [])):
        dirty.append("the study settings")
    return dirty


def register_template_callbacks(app, bridge) -> None:
    """ "Save as template" in the details pane."""

    @app.callback(
        Output("message", "data", allow_duplicate=True),
        Output("rev", "data", allow_duplicate=True),
        Input("btn-save-template", "n_clicks"),
        State("tpl-name", "value"),
        State("selected", "data"),
        State("rev", "data"),
        *_EDIT_STATES,
        prevent_initial_call=True,
    )
    def _save_template(n, name, selected, rev, *edits):
        if not n or not selected:
            return no_update, no_update
        dirty = _edited(*edits)
        if dirty:  # the template is made from the study's files
            text = f"unsaved edits in {', '.join(dirty)}: save them first"
            return _msg(text, False), no_update
        try:
            text = bridge.save_as_template(
                selected["kind"], selected["key"], name or ""
            )
        except GuiError as exc:
            return _msg(str(exc), False), no_update
        return _msg(text), (rev or 0) + 1


def register_preview_callbacks(app, bridge) -> None:
    """The pictures of what a study simulates, its folder, Validate, a
    template's Rename, and the decision on a code change."""

    @app.callback(
        Output("preview-view", "children", allow_duplicate=True),
        Input("btn-preview", "n_clicks"),
        State("selected", "data"),
        prevent_initial_call=True,
    )
    def _preview(n, selected):
        if not n or not selected:
            return no_update
        try:
            pictures = bridge.preview(selected["kind"], selected["key"])
        except GuiError as exc:
            return html.Div(str(exc), className="qs-problems")
        if not pictures:
            return html.Div("this study runs no simulation", className="qs-small")

        # One tab per solver run: the HFSS eigenmode model, then each
        # chained capacitance study, each drawn as that solver sees it.
        return _pictures(pictures)

    # The queue's thumbnails. Two callbacks: the box opens at once, its
    # pictures follow (seconds, when they are drawn again).
    @app.callback(
        Output("picture-box", "style"),
        Output("picture-title", "children"),
        Input({"type": "thumb", "index": ALL}, "n_clicks"),
        prevent_initial_call=True,
    )
    def _picture_open(_clicks):
        if not _clicked():
            raise PreventUpdate
        return {}, ctx.triggered_id["index"]

    @app.callback(
        Output("picture-view", "children"),
        Input({"type": "thumb", "index": ALL}, "n_clicks"),
        prevent_initial_call=True,
    )
    def _picture_show(_clicks):
        if not _clicked():
            raise PreventUpdate
        try:
            pictures = bridge.preview("queue", ctx.triggered_id["index"])
        except GuiError as exc:
            return html.Div(str(exc), className="qs-problems")
        if not pictures:
            return html.Div("this study runs no simulation", className="qs-small")
        return _pictures(pictures)

    @app.callback(
        Output("picture-box", "style", allow_duplicate=True),
        Output("picture-view", "children", allow_duplicate=True),
        Input("picture-back", "n_clicks"),
        Input("picture-close", "n_clicks"),
        prevent_initial_call=True,
    )
    def _picture_close(_back, _close):
        return {"display": "none"}, None

    @app.callback(
        Output("message", "data", allow_duplicate=True),
        Input("btn-code-continue", "n_clicks"),
        Input("btn-code-restart", "n_clicks"),
        State("selected", "data"),
        prevent_initial_call=True,
    )
    def _decide_code(go_on, restart, selected):
        """Continue or restart the selected study's sequence."""
        if not (go_on or restart) or not selected:
            return no_update
        choice = "restart" if ctx.triggered_id == "btn-code-restart" else "continue"
        try:
            return _msg(bridge.decide_code(selected["key"], choice))
        except GuiError as exc:
            return _msg(str(exc), False)

    @app.callback(
        Output("code-seen", "data"),
        Output("preview-view", "children", allow_duplicate=True),
        Input("snapshot", "data"),
        State("code-seen", "data"),
        prevent_initial_call=True,
    )
    def _code_changed(snap, seen):
        """A reload makes the pictures on show out of date: say so."""
        code = (snap or {}).get("code") or {}
        rev = code.get("rev", 0)
        if rev == seen:
            raise PreventUpdate
        if seen is None:
            return rev, no_update
        return rev, html.Div(
            f"{code.get('note', 'The code changed')}. The pictures drawn "
            "before are gone; press Pre-render to draw them again.",
            className="qs-warning",
        )

    @app.callback(
        Output("message", "data", allow_duplicate=True),
        Input("btn-open-folder", "n_clicks"),
        State("selected", "data"),
        prevent_initial_call=True,
    )
    def _open_folder(n, selected):
        """Open the study's folder in Explorer (on the GUI's machine)."""
        if not n or not selected:
            return no_update
        kind = selected.get("kind")
        if kind not in ("queue", "hold", "completed"):
            return no_update
        try:
            folder = bridge.open_folder(kind, selected["key"])
        except GuiError as exc:
            return _msg(str(exc), False)
        return _msg(f"opened {folder}")

    @app.callback(
        Output("validate-view", "children"),
        Input("btn-validate", "n_clicks"),
        State("selected", "data"),
        *_EDIT_STATES,
        prevent_initial_call=True,
    )
    def _validate(n, selected, *edits):
        """Validate: whether everything the study needs resolves."""
        if not n or not selected or selected.get("kind") not in ("queue", "hold"):
            return no_update
        dirty = _edited(*edits)
        if dirty:  # it checks the study's files
            return html.Div(
                f"Unsaved edits in {', '.join(dirty)}: save them, then Validate.",
                className="qs-problems",
            )
        try:
            problems = bridge.validate(selected["key"])
        except GuiError as exc:
            return html.Div(str(exc), className="qs-problems")
        if not problems:
            return html.Div(
                "Valid: everything it needs resolves; it is ready to run.",
                className="qs-valid",
            )
        return html.Div(
            [html.B("Not valid yet:"), html.Ul([html.Li(p) for p in problems])],
            className="qs-problems",
        )

    @app.callback(
        Output("validate-view", "children", allow_duplicate=True),
        Input("selected", "data"),
        prevent_initial_call=True,
    )
    def _clear_validate(_selected):
        return None

    @app.callback(
        Output("rev", "data", allow_duplicate=True),
        Output("message", "data", allow_duplicate=True),
        Output("selected", "data", allow_duplicate=True),
        Input("btn-tpl-rename", "n_clicks"),
        State("tpl-rename-name", "value"),
        State("selected", "data"),
        State("rev", "data"),
        *_EDIT_STATES,
        prevent_initial_call=True,
    )
    def _rename_template(n, name, selected, rev, *edits):
        if not n or not selected or selected.get("kind") != "template":
            return no_update, no_update, no_update
        dirty = _edited(*edits)
        if dirty:  # the page is drawn anew under its new name
            text = f"unsaved edits in {', '.join(dirty)}: save them before renaming"
            return no_update, _msg(text, False), no_update
        try:
            key = bridge.rename_template(selected["key"], name or "")
        except GuiError as exc:
            return no_update, _msg(str(exc), False), no_update
        return (
            (rev or 0) + 1,
            _msg(f"renamed {selected['key']} to {key}" + bridge.broken_sequences(key)),
            {**selected, "key": key},
        )

    @app.callback(
        Output("preview-view", "children"),
        Input("selected", "data"),
    )
    def _clear_preview(selected):
        # A completed study opens on its convergence plot (the preview
        # button replaces it with the pictures of what it simulated).
        if not selected:
            return None
        png = bridge.convergence_png(selected.get("kind", ""), selected.get("key", ""))
        if not png:
            return None
        return html.Div(
            [
                html.Img(
                    src="data:image/png;base64," + png,
                    style={"width": "100%", "marginTop": "8px"},
                ),
                html.Div(
                    "convergence: each target parameter per iteration",
                    className="qs-small",
                ),
            ]
        )


def _pictures(pictures: list[dict]) -> Any:
    """Pictures as tabs, each with its caption."""
    return dcc.Tabs(
        [
            dcc.Tab(
                label=data.get("title", "picture"),
                children=html.Div(
                    [
                        html.Img(
                            src="data:image/png;base64," + data["png"],
                            style={"width": "100%", "marginTop": "8px"},
                        ),
                        html.Div(data.get("caption", ""), className="qs-small"),
                    ]
                ),
            )
            for data in pictures
        ]
    )


def register_pins_callbacks(app, bridge) -> None:
    """A study file of several studies, one at a time: the picked one's
    box is shown, its components and pins are picked by clicking (which
    writes its fields on the page), and Draw shows just that study."""

    @app.callback(
        Output({"type": "study-box", "file": ALL, "index": ALL}, "style"),
        Output({"type": "study-picker", "file": ALL, "index": ALL}, "children"),
        Input({"type": "study-pick", "file": ALL}, "value"),
        State({"type": "ff", "file": ALL, "path": ALL}, "value"),
        State({"type": "ff", "file": ALL, "path": ALL}, "id"),
        State("selected", "data"),
    )
    def _study_pick(picks, ff, ff_ids, selected):
        boxes, pickers = ctx.outputs_list
        chosen = {
            out["id"]["file"]: value
            for out, value in zip(ctx.inputs_list[0], picks or [])
        }
        styles = [
            (
                {}
                if chosen.get(b["id"]["file"], 0) == b["id"]["index"]
                else {"display": "none"}
            )
            for b in boxes
        ]
        # Only the shown study's picker is drawn; it reads the fields as
        # they are on the page, so hidden ones lose nothing.
        children: list[Any] = [[] for _ in pickers]
        if not selected or selected.get("kind") not in ("queue", "hold"):
            return styles, children
        texts = {(i["file"], i["path"]): v for i, v in zip(ff_ids or [], ff or [])}
        for n, out in enumerate(pickers):
            name, index = out["id"]["file"], out["id"]["index"]
            if chosen.get(name, 0) != index:
                continue
            try:
                spec = bridge.file_spec(selected["key"], name)
                study = spec["studies"][index]
                components = bridge.pin_inventory(selected["key"])
            except (GuiError, IndexError, KeyError) as exc:
                children[n] = html.Div(str(exc), className="qs-problems")
                continue
            fields = study.get("fields") or {}
            sel = layout.pins_from_fields(
                {
                    role: texts.get((name, forms.key(path)))
                    for role, path in fields.items()
                }
            )
            children[n] = layout.study_picker(
                components, {**study, "file": name}, sel, index
            )
        return styles, children

    app.clientside_callback(
        layout.PINS_FILTER_JS,
        Output("pins-components", "options"),
        Input("pins-filter", "value"),
        State("pins-data", "data"),
        prevent_initial_call=True,
    )

    @app.callback(
        Output("pins-sel", "data"),
        Output("pins-table", "children"),
        Output("pins-summary", "children"),
        Output({"type": "ff", "file": ALL, "path": ALL}, "value", allow_duplicate=True),
        Input("pins-components", "value"),
        Input({"type": "pin-state", "pin": ALL}, "value"),
        Input({"type": "pin-ohm", "pin": ALL}, "value"),
        State({"type": "pin-state", "pin": ALL}, "id"),
        State({"type": "pin-ohm", "pin": ALL}, "id"),
        State("pins-data", "data"),
        State("pins-sel", "data"),
        State("pins-study", "data"),
        prevent_initial_call=True,
    )
    def _pins_edit(ticked, states, ohms, state_ids, ohm_ids, data, sel, study):
        fields_out = [no_update] * len(ctx.outputs_list[3])
        if not data or sel is None or not study:
            raise PreventUpdate
        components = data.get("components") or []
        trig = ctx.triggered_id
        sel = dict(sel)
        table = no_update
        ports = "ports" in (study.get("fields") or {})
        if trig == "pins-components":
            # The checklist holds every included component, shown by the
            # filter or not: keep their order, add new ones at the end.
            ticked = list(ticked or [])
            kept = [c for c in sel["components"] if c in ticked]
            sel["components"] = kept + [c for c in ticked if c not in kept]
            table = layout.pins_table(components, sel, ports)
        elif isinstance(trig, dict):
            new = dict(sel.get("states") or {})
            ohm_of = {i["pin"]: v for i, v in zip(ohm_ids or [], ohms or [])}
            for i, state in zip(state_ids or [], states or []):
                pin = i["pin"]
                if state in (None, "short"):
                    new.pop(pin, None)
                else:
                    ohm = ohm_of.get(pin)
                    new[pin] = [state, ohm if ohm not in (None, "") else 50]
            sel["states"] = new
            # Redrawn only when a pin's state changed (the impedance box
            # is switched on or off); a typed impedance keeps its box.
            if trig.get("type") == "pin-state":
                table = layout.pins_table(components, sel, ports)
        else:
            raise PreventUpdate
        # Into the study's own fields on the page: Save saves them.
        texts = layout.pins_to_fields(components, sel)
        where = {
            forms.key(path): role for role, path in (study.get("fields") or {}).items()
        }
        for n, out in enumerate(ctx.outputs_list[3]):
            ident = out["id"]
            if ident["file"] == study.get("file") and ident["path"] in where:
                fields_out[n] = texts[where[ident["path"]]]
        return sel, table, layout.pins_summary(components, sel, study), fields_out

    @app.callback(
        Output("pins-pictures", "children"),
        Input("btn-pins-draw", "n_clicks"),
        State("pins-sel", "data"),
        State("pins-data", "data"),
        State("pins-study", "data"),
        State("selected", "data"),
        prevent_initial_call=True,
    )
    def _pins_draw(n, sel, data, study, selected):
        if not n or not sel or not selected or not study:
            return no_update
        components = (data or {}).get("components") or []
        try:
            pictures = bridge.pin_pictures(
                selected["key"],
                int(study.get("index", 0)),
                sel["components"],
                layout.pins_live(components, sel),
            )
        except GuiError as exc:
            return html.Div(str(exc), className="qs-problems")
        return _pictures(pictures)


def register_editor_callbacks(app, bridge) -> None:
    """+ New study, the template inputs, a study's type and sweep, loops
    and the study sequence template editor."""

    @app.callback(
        Output("rev", "data", allow_duplicate=True),
        Output("message", "data", allow_duplicate=True),
        Output("selected", "data", allow_duplicate=True),
        Input("btn-make-study", "n_clicks"),
        State("new-study-template", "value"),
        State({"type": "newpick", "name": ALL}, "value"),
        State({"type": "newpick", "name": ALL}, "id"),
        State("new-study-name", "value"),
        State("new-study-where", "value"),
        State("new-study-mode", "data"),
        State("new-project", "value"),
        State("rev", "data"),
        prevent_initial_call=True,
    )
    def _make_study(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        n, template, picked, ids, name, where, mode, project, rev
    ):
        if not n:
            return no_update, no_update, no_update
        if mode == "template" and not template:
            return no_update, _msg("pick a study template first", False), no_update
        fields = {i["name"]: value or "" for i, value in zip(ids, picked)}
        try:
            key, made = bridge.make_study(
                "" if mode == "blank" else template or "",
                {
                    k.removeprefix("input:"): v
                    for k, v in fields.items()
                    if k.startswith("input:")
                },
                name or "",
                fields.get("campaign", ""),
                (project or "") if not bridge.workspace.single else "",
            )
        except GuiError as exc:
            return no_update, _msg(str(exc), False), no_update
        made = f" ({made})" if made else ""
        if where == "queue":
            try:
                text = bridge.unpark(key)
            except GuiError as exc:
                return (
                    (rev or 0) + 1,
                    _msg(str(exc), False),
                    {"kind": "hold", "key": key},
                )
            return (
                (rev or 0) + 1,
                _msg(text + made),
                {"kind": "queue", "key": _queued_key(text)},
            )
        return (
            (rev or 0) + 1,
            _msg(
                f"made {key.rsplit('/', 1)[-1]} on hold: edit it, then queue it (▶)"
                + made
            ),
            {"kind": "hold", "key": key, "edit": True},
        )

    @app.callback(
        Output("new-study-inputs", "children"),
        Output("new-study-name-row", "style"),
        Input("new-study-template", "value"),
        State("new-study-mode", "data"),
    )
    def _template_inputs(template, mode):
        """What fills in the template picked (or open); a blank study's
        name when there is none."""
        name = {"display": "none"} if template or mode == "template" else {}
        if not template or mode == "blank":
            return template_inputs.input_fields(None, mode == "template"), name
        try:
            choices = bridge.input_choices(template)
        except GuiError as exc:
            return str(exc), name
        return template_inputs.input_fields(choices), name

    @app.callback(Output("tpl-page", "children"), Input("tpl-key", "data"))
    def _template_page(key):
        """What the open template holds: after its page is drawn, since
        building the design takes a moment."""
        if not key:
            raise PreventUpdate
        try:
            return layout.template_page(bridge.template_page(key))
        except GuiError as exc:
            return layout.editor_message(str(exc))

    @app.callback(
        Output({"type": "newpick", "name": MATCH}, "options"),
        Input({"type": "newpick", "name": MATCH}, "search_value"),
        State({"type": "newpick", "name": MATCH}, "value"),
        State({"type": "newpick-known", "name": MATCH}, "data"),
        State({"type": "newpick", "name": MATCH}, "id"),
        State("new-study-template", "value"),
        prevent_initial_call=True,
    )
    def _write_pick(typed, value, known, pick, template):
        """What is written becomes one more option, and stays one while it
        is the field's value."""
        if not known or not known["write"]:
            raise PreventUpdate
        options = list(known["options"])
        for text in (value, typed):
            try:
                option = bridge.written_option(template or "", pick["name"], text)
            except GuiError:
                continue
            if option and option["value"] not in {o["value"] for o in options}:
                options.append(option)
        return options

    @app.callback(
        Output("subj-misfits", "data"),
        Input("subj-meta", "data"),
    )
    def _misfits(meta):
        """What the design lacks for a template and template input: after the
        list is drawn, since building the design takes a moment."""
        if not meta:
            raise PreventUpdate
        try:
            return bridge.input_misfits(meta.get("project") or "")
        except GuiError:
            return {}

    @app.callback(
        Output({"type": "subjfits", "index": ALL}, "children"),
        Input({"type": "subj", "field": ALL, "index": ALL}, "value"),
        Input("subj-misfits", "data"),
        State({"type": "subj", "field": ALL, "index": ALL}, "id"),
        State("subj-meta", "data"),
    )
    def _input_fits(values, misfits, ids, meta):
        """The templates each template input fits, as it is typed."""
        meta = meta or {}
        return [
            template_inputs.fits_cell(
                row,
                meta.get("templates") or [],
                misfits,
                meta.get("before") or {},
                bool(meta.get("editable")),
            )
            for row in template_inputs.rows_from(values, ids)
        ]

    @app.callback(
        Output("subj-rows", "children"),
        Input("btn-subj-add", "n_clicks"),
        Input({"type": "subjdel", "index": ALL}, "n_clicks"),
        State({"type": "subj", "field": ALL, "index": ALL}, "value"),
        State({"type": "subj", "field": ALL, "index": ALL}, "id"),
        prevent_initial_call=True,
    )
    def _input_rows(_add, _dels, values, ids):
        """A template input added to the list, or taken out."""
        if not _clicked():
            raise PreventUpdate
        rows = template_inputs.rows_from(values, ids)
        if ctx.triggered_id == "btn-subj-add":
            rows.append({"name": "", "label": "", "values": ""})
        else:
            rows.pop(ctx.triggered_id["index"])
        return template_inputs.rows_table(rows, editable=True)

    @app.callback(
        Output("rev", "data", allow_duplicate=True),
        Output("message", "data", allow_duplicate=True),
        Output("subj-rows", "children", allow_duplicate=True),
        Output("subj-meta", "data"),
        Output("details-orig", "data", allow_duplicate=True),
        Input("btn-subj-save", "n_clicks"),
        State({"type": "subj", "field": ALL, "index": ALL}, "value"),
        State({"type": "subj", "field": ALL, "index": ALL}, "id"),
        State("subj-meta", "data"),
        State("rev", "data"),
        prevent_initial_call=True,
    )
    def _save_inputs(n, values, ids, meta, rev):
        if not n:
            raise PreventUpdate
        project = (meta or {}).get("project") or ""
        try:
            text = bridge.save_inputs(
                template_inputs.rows_from(values, ids),
                (meta or {}).get("before") or {},
                project,
            )
            data = bridge.inputs_view(project)
        except GuiError as exc:
            return no_update, _msg(str(exc), False), no_update, no_update, no_update
        # Drawn again as saved: what it is compared with next time.
        return (
            (rev or 0) + 1,
            _msg(text),
            template_inputs.rows_table(data["rows"], editable=True),
            data,
            {"subj": data["rows"]},
        )

    @app.callback(
        Output("details-title", "children"),
        Output("details-title", "style"),
        Input("selected", "data"),
        State("snapshot", "data"),
    )
    def _details_title(selected, snap):
        """What the editor pane's lower part shows, and viewed or edited."""
        return layout.details_title(selected, snap)

    @app.callback(
        Output("sw-rows", "children"),
        Input("sw-add", "n_clicks"),
        Input({"type": "swdel", "index": ALL}, "n_clicks"),
        Input({"type": "sw", "field": "mode", "index": ALL}, "value"),
        State({"type": "sw", "field": ALL, "index": ALL}, "value"),
        State({"type": "sw", "field": ALL, "index": ALL}, "id"),
        State("sw-vars", "data"),
        prevent_initial_call=True,
    )
    def _sweep_rows(_add, _dels, _modes, values, ids, variables):
        """A variable added to the sweep or taken out, or a row switched
        between values and from/to/points: the rows drawn again."""
        trig = ctx.triggered_id
        if trig is None:
            raise PreventUpdate
        rows = _sweep_rows_from(values, ids)
        if trig == "sw-add":
            if not _clicked():
                raise PreventUpdate
            rows.append({"var": "", "mode": "list"})
        elif isinstance(trig, dict) and trig.get("type") == "swdel":
            if not _clicked():
                raise PreventUpdate
            rows.pop(trig["index"])
        return layout.sweep_rows(rows, variables or {}, False)

    @app.callback(
        Output({"type": "jf", "name": "setting:sweep"}, "value"),
        Output("sw-check", "children"),
        Input({"type": "sw", "field": ALL, "index": ALL}, "value"),
        State({"type": "sw", "field": ALL, "index": ALL}, "id"),
        State("sw-vars", "data"),
        prevent_initial_call=True,
    )
    def _sweep_compose(values, ids, variables):
        """The sweep setting from the editor's rows, checked as typed."""
        rows = _sweep_rows_from(values, ids)
        sweep, problems, summary = layout.sweep_compose(rows, variables or {})
        return (
            layout.sweep_setting(rows, sweep, problems),
            layout.sweep_check_view(problems, summary),
        )

    @app.callback(
        Output(
            {"type": "ff", "file": MATCH, "path": MATCH}, "value", allow_duplicate=True
        ),
        Output({"type": "ffpick", "file": MATCH, "path": MATCH}, "value"),
        Input({"type": "ffpick", "file": MATCH, "path": MATCH}, "value"),
        State({"type": "ff", "file": MATCH, "path": MATCH}, "value"),
        prevent_initial_call=True,
    )
    def _field_pick(picked, text):
        """A value picked beside a field (a mode): added to the field's
        list, or put in its place; the picker cleared."""
        if not picked:
            raise PreventUpdate
        multi = str(text or "").strip().startswith("[")
        return form_layout.pick_into(text or "", picked, multi), None

    @app.callback(
        Output({"type": "solve-part", "name": ALL}, "style"),
        Output({"type": "jf", "name": ALL}, "value", allow_duplicate=True),
        Input("solve-type", "value"),
        State({"type": "solve-part", "name": ALL}, "id"),
        State({"type": "jf", "name": ALL}, "value"),
        State({"type": "jf", "name": ALL}, "id"),
        State({"type": "sw", "field": ALL, "index": ALL}, "value"),
        State({"type": "sw", "field": ALL, "index": ALL}, "id"),
        State("sw-vars", "data"),
        prevent_initial_call=True,
    )
    def _solve_type(kind, part_ids, values, ids, sw_values, sw_ids, variables):
        """The study type picked: what it shows (iterations for an
        optimization, the sweep's rows for a sweep) and the settings it
        sets (a sweep's points from its rows, or none; iterations 1 for a
        single iteration, the project's default for an optimization that
        had 1)."""
        styles, out = _solve_type_parts(
            kind,
            [i["name"] for i in part_ids or []],
            {i["name"]: v for i, v in zip(ids or [], values or [])},
            _sweep_rows_from(sw_values, sw_ids),
            variables or {},
        )
        return styles, [out.get(i["name"], no_update) for i in ids or []]

    @app.callback(
        Output("loop-check", "children"),
        Output("loop-insert", "options"),
        Output({"type": "seq", "name": "loop_until_after"}, "options"),
        Output({"type": "seq", "name": "loop_until_output"}, "options"),
        Input({"type": "seq", "name": ALL}, "value"),
        Input({"type": "seqrow", "field": ALL, "index": ALL}, "value"),
        Input({"type": "seqrow", "field": ALL, "index": ALL}, "data"),
        State({"type": "seq", "name": ALL}, "id"),
        State({"type": "seqrow", "field": ALL, "index": ALL}, "id"),
        State("seq-meta", "data"),
    )
    def _loop_check(values, rvalues, rdatas, ids, rids, meta):
        """A loop being made, checked as it is typed: what stops it, what
        each value gives, what its expressions can read."""
        form = {i["name"]: v for i, v in zip(ids or [], values or [])}
        rows = _rows_from(rvalues, rdatas, rids)
        after = form.get("loop_until_after")
        # The study picked stays listed (a dropdown drops what is not).
        names = [r["name"] for r in rows if r.get("name")]
        if not form.get("loop_on"):
            return "", [], _with(names, after), no_update
        multi = not bridge.workspace.single
        try:
            result = bridge.loop_check(
                {"key": form.get("key") or "", **_sequence_form(form, meta, rows)},
                (meta or {}).get("project") or "" if multi else "",
            )
        except GuiError as exc:
            result = {"problems": [str(exc)]}
        # A loop that does not parse (an expression being typed) lists no
        # results: Insert result keeps what it listed.
        insert = result.get("insert") or (no_update if result.get("problems") else [])
        # What it can stop on, with the tolerance it is judged with; the one
        # picked stays listed.
        outputs = result.get("outputs") or []
        picked = form.get("loop_until_output")
        if outputs and picked and picked not in [o["value"] for o in outputs]:
            outputs = [*outputs, {"label": picked, "value": picked}]
        return (
            layout.loop_check_view(result),
            insert,
            _with(result.get("names") or names, after),
            outputs or no_update,
        )

    # Insert result: at the cursor of the expression box last clicked
    # (assets/insert_at_cursor.js), then the picker is cleared.
    app.clientside_callback(
        "function (picked) { return window.qsInsertAtCursor(picked); }",
        Output("loop-insert", "value"),
        Input("loop-insert", "value"),
        prevent_initial_call=True,
    )

    @app.callback(
        Output({"type": "seq", "name": "loop_set"}, "value"),
        Output({"type": "seq", "name": "loop_first"}, "value"),
        Output({"type": "seq", "name": "loop_finally"}, "value"),
        Output({"type": "lrowsnote", "block": "set"}, "children"),
        Output({"type": "lrowsnote", "block": "first"}, "children"),
        Output({"type": "lrowsnote", "block": "finally"}, "children"),
        Input({"type": "lrow", "block": ALL, "field": ALL, "index": ALL}, "value"),
        State({"type": "lrow", "block": ALL, "field": ALL, "index": ALL}, "id"),
        State({"type": "seq", "name": "loop_set"}, "value"),
        State({"type": "seq", "name": "loop_first"}, "value"),
        State({"type": "seq", "name": "loop_finally"}, "value"),
        prevent_initial_call=True,
    )
    def _loop_rows_typed(values, ids, *texts):
        """A loop's step, first round or once-on-target rows, typed: the
        YAML the editor saves, and what in them cannot be read."""
        trig = ctx.triggered_id
        if not isinstance(trig, dict):
            raise PreventUpdate
        return _loop_blocks(_loop_rows_from(values, ids), texts, trig["block"])

    @app.callback(
        Output({"type": "lrows", "block": "set"}, "children"),
        Output({"type": "lrows", "block": "first"}, "children"),
        Output({"type": "lrows", "block": "finally"}, "children"),
        Output({"type": "seq", "name": "loop_set"}, "value", allow_duplicate=True),
        Output({"type": "seq", "name": "loop_first"}, "value", allow_duplicate=True),
        Output({"type": "seq", "name": "loop_finally"}, "value", allow_duplicate=True),
        Output({"type": "lrowsnote", "block": "set"}, "children", allow_duplicate=True),
        Output(
            {"type": "lrowsnote", "block": "first"}, "children", allow_duplicate=True
        ),
        Output(
            {"type": "lrowsnote", "block": "finally"},
            "children",
            allow_duplicate=True,
        ),
        Input({"type": "lrowadd", "block": ALL}, "n_clicks"),
        Input({"type": "lrowdel", "block": ALL, "index": ALL}, "n_clicks"),
        State({"type": "lrow", "block": ALL, "field": ALL, "index": ALL}, "value"),
        State({"type": "lrow", "block": ALL, "field": ALL, "index": ALL}, "id"),
        State({"type": "seq", "name": "loop_until_after"}, "options"),
        State({"type": "seq", "name": "loop_set"}, "value"),
        State({"type": "seq", "name": "loop_first"}, "value"),
        State({"type": "seq", "name": "loop_finally"}, "value"),
        prevent_initial_call=True,
    )
    def _loop_rows_add(_adds, _dels, values, ids, names, *texts):
        """Add a row to a loop block, or remove one."""
        if not _clicked():
            raise PreventUpdate
        trig = ctx.triggered_id
        rows = _loop_rows_from(values, ids)
        block = trig["block"]
        if trig["type"] == "lrowadd":
            rows[block].append({f: "" for f in loop_forms.FIELDS[block]})
        else:
            rows[block].pop(trig["index"])
        names = [o if isinstance(o, str) else o.get("value") for o in names or []]
        drawn = [
            (
                layout.loop_rows(b, rows[b], [n for n in names if n])
                if b == block
                else no_update
            )
            for b in LOOP_BLOCKS
        ]
        return (*drawn, *_loop_blocks(rows, texts, block))

    @app.callback(
        Output("seq-rows-view", "children"),
        Input({"type": "seqact", "action": ALL, "index": ALL}, "n_clicks"),
        Input("btn-seq-add", "n_clicks"),
        State({"type": "seqrow", "field": ALL, "index": ALL}, "value"),
        State({"type": "seqrow", "field": ALL, "index": ALL}, "data"),
        State({"type": "seqrow", "field": ALL, "index": ALL}, "id"),
        State("seq-add-task", "value"),
        State("seq-tasks", "data"),
        State("analysis-choices", "data"),
        prevent_initial_call=True,
    )
    def _seq_rows(_acts, _add, values, datas, ids, add_task, tasks, choices):
        trig = ctx.triggered_id
        if trig is None or (trig != "btn-seq-add" and not _clicked()):
            return no_update
        rows = _rows_from(values, datas, ids)
        if trig == "btn-seq-add":
            if not add_task:
                return no_update
            rows.append(
                {
                    "task": add_task,
                    "settings": "",
                    "notes": "",
                    "name": "",
                    "needs": "",
                    "analysis": "",
                    "extra": {},
                }
            )
        else:
            n, action = trig["index"], trig["action"]
            order = list(range(len(rows)))
            if action == "remove":
                order.pop(n)
            else:
                m = n - 1 if action == "up" else n + 1
                if 0 <= m < len(rows):
                    order[n], order[m] = order[m], order[n]
            rows = reordered(rows, order)
        return layout.seq_rows(rows, tasks or [], choices)

    @app.callback(
        Output("rev", "data", allow_duplicate=True),
        Output("message", "data", allow_duplicate=True),
        Output("selected", "data", allow_duplicate=True),
        Input("btn-seq-save", "n_clicks"),
        Input("btn-seq-queue", "n_clicks"),
        State("seq-meta", "data"),
        State({"type": "seq", "name": ALL}, "value"),
        State({"type": "seq", "name": ALL}, "id"),
        State({"type": "seqrow", "field": ALL, "index": ALL}, "value"),
        State({"type": "seqrow", "field": ALL, "index": ALL}, "data"),
        State({"type": "seqrow", "field": ALL, "index": ALL}, "id"),
        State("rev", "data"),
        prevent_initial_call=True,
    )
    def _seq_save(_s, _q, meta, values, ids, rvalues, rdatas, rids, rev):
        trig = ctx.triggered_id
        if trig is None or not _clicked():
            return no_update, no_update, no_update
        meta = meta or {}
        form = {i["name"]: v for i, v in zip(ids, values)}
        multi = not bridge.workspace.single
        project = meta.get("project") or ""
        if trig == "btn-seq-queue":
            # The template as saved: its own name, not what the file
            # name field holds (empty, or a name not saved yet).
            saved = meta.get("key") or ""
            try:
                text = bridge.add(
                    "sequence",
                    f"{project}/{saved}" if multi else saved,
                    form.get("campaign") or "",
                )
            except GuiError as exc:
                return no_update, _msg(str(exc), False), no_update
            return (rev or 0) + 1, _msg(text), no_update
        key = (form.get("key") or "").strip()
        if not key:
            return (
                no_update,
                _msg("give the template a file name first", False),
                no_update,
            )
        catalog_key = f"{project}/{key}" if multi else key
        data = _sequence_form(form, meta, _rows_from(rvalues, rdatas, rids))
        overwrite = not meta.get("new") and not meta.get("from_code")
        # A file template whose file name was changed: renamed, then saved.
        rename_from = (meta.get("key") or "") if overwrite else ""
        try:
            text = bridge.save_sequence(
                key,
                data,
                overwrite=overwrite,
                project=project if multi else "",
                rename_from=rename_from if rename_from != key else "",
                before=(meta.get("file_text") or "") if overwrite else "",
            )
        except GuiError as exc:
            return no_update, _msg(str(exc), False), no_update
        return (rev or 0) + 1, _msg(text), {"kind": "sequence", "key": catalog_key}


def _sequence_form(form: dict, meta: dict | None, rows: list[dict]) -> dict:
    """The sequence editor's fields as ``Bridge.save_sequence`` and
    ``loop_check`` take them."""
    return {
        "keep": (meta or {}).get("keep") or {},
        "file_text": (meta or {}).get("file_text") or "",
        "name": form.get("name") or "",
        "why_ordered": form.get("why_ordered") or "",
        "campaign": form.get("campaign") or "",
        "defaults": {
            "settings": form.get("d_settings") or "",
            "checks": ", ".join(layout.checks_list(form.get("d_checks"))),
            "save": layout.save_from(form.get("d_save")),
            "on_failure": form.get("d_on_failure") or "abort",
        },
        "studies": rows,
        "loop": layout.loop_from_form(form),
    }


def _with(listed: list, picked) -> list:
    """Dropdown options with the one picked among them."""
    return [*listed, picked] if picked and picked not in listed else list(listed)


def reordered(rows: list[dict], order: list[int]) -> list[dict]:
    """The sequence editor's rows in another order (their indices now; one
    left out is removed): a study that waits for another by its number
    waits for the same one."""
    number = {str(old + 1): str(new + 1) for new, old in enumerate(order)}
    out = []
    for old in order:
        needs = [x.strip() for x in rows[old].get("needs", "").split(",") if x.strip()]
        kept = [number.get(x, "") if x in _numbers(rows) else x for x in needs]
        text = ", ".join(x for x in kept if x)
        if needs and not text:
            text = NOTHING  # the ones it waited for are gone
        same = kept == needs
        out.append(rows[old] if same else {**rows[old], "needs": text})
    return out


def _numbers(rows: list) -> set[str]:
    return {str(n) for n in range(1, len(rows) + 1)}


def _rows_from(values, datas, ids) -> list[dict]:
    """The study rows of the sequence editor, from its fields."""
    rows: dict[int, dict] = {}
    for value, data, i in zip(values or [], datas or [], ids or []):
        row = rows.setdefault(
            i["index"],
            {
                "task": "",
                "settings": "",
                "notes": "",
                "name": "",
                "needs": "",
                "analysis": "",
                "extra": {},
            },
        )
        row[i["field"]] = data if i["field"] == "extra" else (value or "")
    return [rows[n] for n in sorted(rows)]


def follow_selection(snap: dict, selected: dict | None):
    """Where the editor should go when the queued or held study it shows
    has left its section: ``(selected, message)``, or None to stay."""
    if not selected or selected.get("kind") not in ("queue", "hold"):
        return None
    if snap.get("error"):
        return None  # a failed look says nothing about where it went
    key = selected.get("key") or ""
    # Keys: "<id>" or "<project>/<id>"; on hold "@hold/<id>" or
    # "<project>/@hold/<id>".
    parts = [s for s in key.split("/") if s != HOLD_MARK]
    local = parts[-1]
    project = parts[0] if len(parts) > 1 else ""
    queued = f"{project}/{local}" if project else local
    held = f"{project}/{HOLD_MARK}/{local}" if project else f"{HOLD_MARK}/{local}"
    ids = {
        "queue": {r.get("id") for r in snap.get("rows") or []},
        "hold": {r.get("id") for r in snap.get("held") or []},
    }
    if key in ids[selected["kind"]]:
        return None
    if queued in ids["queue"]:
        return {"kind": "queue", "key": queued}, f"{queued} is now in the queue"
    if held in ids["hold"]:
        return {"kind": "hold", "key": held}, f"{local} is now on hold"
    for entry in [*(snap.get("running") or []), *(snap.get("completed") or [])]:
        if entry.get("status") == "starting":
            continue  # no folder yet: the next look finds it
        if entry.get("id") == local and (
            not project or entry.get("project") == project
        ):
            return (
                {"kind": "completed", "key": entry["name"]},
                f"{queued} started: shown as it runs (no longer editable)",
            )
    # Not found: taken but not started yet, or removed. Stay; the next
    # look that finds it moves the editor.
    return None


def _sweep_rows_from(values, ids) -> list[dict]:
    """The sweep editor's rows from its fields."""
    rows: dict[int, dict] = {}
    for value, i in zip(values or [], ids or []):
        rows.setdefault(i["index"], {})[i["field"]] = value or ""
    return [rows[n] for n in sorted(rows)]
