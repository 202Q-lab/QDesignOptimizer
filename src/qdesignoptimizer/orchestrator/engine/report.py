"""A report of completed studies: a brief one, a full one, and a table
to paste into Notion (or a spreadsheet).

Which studies: any completed ones, picked by their keys; by default the
latest run of every study (a requeued copy ``<id>_rN`` counts as the
same study). A study still running is left out.

What a backend adds, when it has these (the QDO backend does):

* ``report_targets(folder)``: each target of the study with its values
  per iteration (``{"parameter", "target", "values", "design_var",
  "unit", "design_values"}``);
* ``report_value(parameter, value)``: a value as it is read, with unit;
* ``report_table(runs, fabrication)``: ``{"title", "columns", "rows",
  "notes"}``, a row per qubit, say, with columns for what fabrication
  gave and what follows from it;
* ``report_pictures(folder)``: ``[{"title", "path", "caption"}]``, the
  pictures the full report shows of a study (QDO: the model as Ansys drew
  it in the last iteration, and the junctions in the final GDS). The
  written report copies them into its ``pictures/`` folder;
* ``report_simulation(folder)``: ``{"runs": [...], "passes"}``, the
  simulations a study ran (``HFSS eigenmode``, ``Q3D capacitance: ...``),
  and ``"layout"``: why it has no final layout, when it has none;
* ``report_inputs(folder)``: the design variables a study started from.

The last two, with the targets and what each study wrote back, make the
full report's study flow (``flow``): which study ran which simulation to
tune what, and which study started from the values another wrote.

A report is about the design first: what a backend gives with these
hooks (QDO and the fake backends do, from the store):

* ``report_design(campaign)``: ``{"name", "purpose", "variables"}``,
  the design's name and purpose (its project's README) and every
  design variable as it stands, with the write-back that set it;
* ``report_design_picture(campaign, title)``: ``{"png": <base64>,
  "caption"}``, the whole design drawn.

Then the backend's table, then the studies that got there.

The written report is also printed to PDF (``report.pdf``,
``report_brief.pdf``) where a Chromium browser is found: see ``pdf``.

What fabrication gave is kept in the project's ``fabrication.yaml``
(``{name: value}``, e.g. ``qubit_1: 8.1 kOhm``), so every report after
uses it.
"""

from __future__ import annotations

import base64
import json
import re
import shutil
import time
from pathlib import Path
from typing import Any

import yaml

from . import flow as fl
from . import kept_code as kc
from . import pdf
from . import state as st
from .analysis import numbers
from .job import parse_completed

FABRICATION_FILE = "fabrication.yaml"
REPORTS = "reports"
FLOW_PNG = "study_flow.png"
DESIGN_PNG = "design.png"
#: The backend's table's picture (its ``picture``): where the modes sit.
TABLE_PNG = "frequencies.png"
FLOW_TEXT = (
    "Each card is a study, in the order they ran. Its header's colour is "
    "the kind of simulation, with its passes and iterations; the "
    "picture is the model as Ansys drew it in the last iteration; the "
    "table has each design variable it tuned, first -> final value "
    "(\u2713: written back to the store), and the parameter it was tuned "
    "for, with how far that ended from its target. An arrow carries the "
    "design variables a study started from as an earlier study wrote them "
    "back."
)

#: The design variables table's column of who decided each value.
SET_BY = "Set by loop/study"

_REQUEUED = re.compile(r"_r\d+$")


def study_of(run_id: str) -> str:
    """The study a run is of: a requeued copy ``<id>_rN`` is ``<id>``'s."""
    return _REQUEUED.sub("", run_id)


def completed_runs(workspace, limit: int | None = None) -> list[dict]:
    """Every completed study that has finished, newest first:
    ``{"key", "id", "study", "status", "started", "project"}``; with
    ``limit``, of the newest ones only (each one's result is read)."""
    out = []
    for project, path in workspace.completed(limit):
        result = st.result_of(path)
        status = result.get("status", "")
        if status in ("", st.RUNNING, st.COMMITTING):
            continue
        run_id = parse_completed(path.name)[0]
        name = workspace.name_of(project)
        out.append(
            {
                "key": workspace.key(name, path.name),
                "id": run_id,
                "study": study_of(run_id),
                "task": result.get(project.words.task, ""),
                "status": status,
                "started": result.get("started", ""),
                "project": name,
            }
        )
    return out


def default_selection(runs: list[dict]) -> list[str]:
    """The keys of the latest run of every study (``runs`` newest first).

    A study that did not end done is left out once the same template's
    study has ended done since, queued anew under another id: the attempt
    that was cut off or failed is not what the design stands on. (``--all``
    and naming it bring it back.)"""
    seen: set[tuple[str, str]] = set()
    done: set[tuple[str, str]] = set()
    keys = []
    for run in runs:
        study = (run["project"], run["study"])
        task = (run["project"], run.get("task") or "")
        if study not in seen:
            seen.add(study)
            if run["status"] == st.DONE or not task[1] or task not in done:
                keys.append(run["key"])
        if run["status"] == st.DONE:
            done.add(task)
    return keys


def resolve(workspace, wanted: list[str]) -> list[str]:
    """Keys of completed runs from what a person typed: a completed
    folder's key, or a study id (its latest run).

    Raises:
        ValueError: For one that names no completed run.
    """
    runs = completed_runs(workspace)
    by_key = {r["key"]: r for r in runs}
    keys = []
    for item in wanted:
        if item in by_key:
            keys.append(item)
            continue
        latest = [
            r
            for r in runs
            if item in (r["id"], r["study"])
            or item in (f"{r['project']}/{r['id']}", f"{r['project']}/{r['study']}")
        ]
        if not latest:
            raise ValueError(f"no completed study {item!r}")
        keys.append(latest[0]["key"])
    return list(dict.fromkeys(keys))


def collect(workspace, keys: list[str]) -> list[dict]:
    """What the report says of each run, in the order of ``keys``; then
    the run that wrote each design value the report shows, when it is not
    among them (so every value links to the study that decided it, its
    settings and pictures in the report)."""
    out = _collect(workspace, keys)
    have = {run["key"] for run in out}
    more = []
    for key in _writer_keys(workspace, out):
        if key not in have and key not in more:
            more.append(key)
    if more:
        extra = _collect(workspace, more)
        for run in extra:
            run["writer_only"] = True  # not picked: here as a value's writer
        out += extra
    return out


def _writer_keys(workspace, runs: list[dict]) -> list[str]:
    """The completed runs that wrote the values of the runs' designs."""
    keys = []
    for design in designs(runs):
        try:
            project = workspace.projects[design["project"]]
        except KeyError:
            continue
        for variable in design.get("variables") or []:
            latest = variable.get("written_by") or {}
            names = [Path(str(latest.get("folder") or "")).name]
            made = loop_write(project.backend, latest, variable.get("name", ""))
            if made:
                names += [made["from"], made["confirmed"]]
            for name in names:
                if name and (project.queue.completed_dir / name).is_dir():
                    keys.append(workspace.key(design["project"], name))
    return keys


def _collect(workspace, keys: list[str]) -> list[dict]:
    out = []
    for key in keys:
        project, local = workspace.locate(key)
        folder = project.queue.completed_dir / local
        if not folder.is_dir():
            raise ValueError(f"{key} is not a completed study")
        result = st.result_of(folder)
        try:
            job = yaml.safe_load((folder / "job.yaml").read_text("utf-8")) or {}
        except (OSError, UnicodeDecodeError, yaml.YAMLError):
            job = {}
        backend = project.backend
        targets = _hook(backend, "report_targets", folder)
        pictures = _hook(backend, "report_pictures", folder)
        # An analysis' pictures, after the backend's own.
        for path in result.get("files") or []:
            if not Path(path).exists():  # the folder was renamed _failed since
                path = str(folder / Path(path).name)
            if (
                str(path).lower().endswith((".png", ".jpg", ".svg"))
                and Path(path).exists()
                and result.get("values")
                and str(path) not in [str(p.get("path")) for p in pictures or []]
            ):
                # Shaped like the backend's: a title, the path, a caption.
                pictures = list(pictures or []) + [
                    {
                        "title": f"Analysis: {Path(path).stem.replace('_', ' ')}",
                        "path": str(path),
                        "caption": "",
                        "analysis": True,
                    }
                ]
        simulation = _hook_dict(backend, "report_simulation", folder)
        ran_with = _hook_dict(backend, "report_inputs", folder)
        loop = job.get("loop") if isinstance(job.get("loop"), dict) else {}
        loop_state = _loop_state(project, loop.get("id", "")) if loop else None
        out.append(
            {
                "key": key,
                "project": workspace.name_of(project),
                "folder": folder,
                "id": parse_completed(folder.name)[0],
                "task": result.get(project.words.task, ""),
                "subject": result.get("subject", ""),
                "status": result.get("status", "?"),
                "message": result.get("message", ""),
                "started": result.get("started", ""),
                "started_at": result.get("started_at"),
                "finished": result.get("finished", ""),
                "campaign": result.get("campaign", "") or job.get("campaign", ""),
                "sequence": (job.get("sequence") or {}),
                "requeued_from": job.get("requeued_from") or "",
                "settings": job.get("settings") or {},
                "notes": job.get("notes") or "",
                "why": job.get("why") or "",
                "added_by": result.get("added_by", "") or job.get("added_by", ""),
                # An analysis' values count in their parameter's own unit.
                "outputs": {
                    **(result.get("outputs") or {}),
                    **numbers(result.get("values") or {}, backend),
                },
                "values": result.get("values") or {},
                "points": _points(folder),
                "judged": result.get("judged") or {},
                "analysis": (job.get("analysis") or {}).get("function", ""),
                "updates": result.get("updates") or {},
                "committed": result.get("committed") or {},
                "checks": result.get("checks") or {},
                "targets": targets,
                "pictures": pictures,
                "simulation": simulation,
                "ran_with": ran_with,
                "loop": loop,
                "code": result.get("code") or "",
                "versions": result.get("versions") or {},
                "_loop_state": loop_state,
                "_backend": backend,
                "_project": project,
            }
        )
    for project in {id(r["_project"]): r["_project"] for r in out}.values():
        mine = [r for r in out if r["_project"] is project]
        changed = kc.changed_design(project, [r["code"] for r in mine])
        for run in mine:
            run["code_changed"] = changed.get(run["code"]) or []
    return out


def _loop_state(project, loop_id: str) -> dict | None:
    from . import loop as lp

    try:
        return lp.load(project, loop_id)
    except lp.LoopError:
        return None


def loops_of(runs: list[dict]) -> list[dict]:
    """The loops the runs belong to, in the order their first run comes:
    each ``{"state", "runs": {run id: run}}``."""
    found: dict[tuple[str, str], dict] = {}
    for run in runs:
        state = run.get("_loop_state")
        if not state:
            continue
        key = (run["project"], state["id"])
        entry = found.setdefault(
            key, {"state": state, "runs": {}, "project": run["project"]}
        )
        entry["runs"][run["folder"].name] = run
    return list(found.values())


def _readable(value: Any, unit: Any, error: Any = None) -> str:
    """``14.592 ± 0.012 MHz``: a frequency in MHz (GHz above 1 GHz), any
    other value with 5 significant digits and its unit."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return str(value)
    scale, shown = 1.0, str(unit or "")
    if shown == "Hz":
        scale, shown = (1e9, "GHz") if abs(value) >= 1e9 else (1e6, "MHz")
    if shown == "Hz/um":
        scale, shown = 1e6, "MHz/um"
    text = f"{value / scale:.5g}"
    if isinstance(error, (int, float)) and not isinstance(error, bool):
        text += f" ± {abs(error) / scale:.2g}"
    return f"{text} {shown}".strip()


def _loop_headline(state: dict) -> str:
    rounds = state.get("round", 1)
    status = state.get("status", "")
    if status == "converged":
        return f"on target after {rounds} round{'s' if rounds != 1 else ''}"
    return f"{status} after {rounds} round{'s' if rounds != 1 else ''}"


def _loop_brief(found: list[dict], level: str) -> list[str]:
    """One line per loop: where it ended and what it wrote."""
    from . import loop as lp

    if not found:
        return []
    rows = []
    for item in found:
        state = item["state"]
        last = next(
            (
                r.get("until")
                for r in reversed(state.get("history") or [])
                if (r.get("until") or {}).get("deviation") is not None
            ),
            None,
        )
        written: dict[str, Any] = {}
        for one in state.get("history") or []:
            for write in one.get("writes") or []:
                written.update(write.get("values") or {})
        rows.append(
            [
                state["id"],
                state.get("label", ""),
                _loop_headline(state),
                lp._line(last) if last else "",
                ", ".join(f"{k} = {v}" for k, v in sorted(written.items())),
            ]
        )
    return [
        "",
        f"{level} Tune-ups (loops)",
        "",
        markdown_table(["Loop", "What", "Ended", "Last measured", "Written"], rows),
    ]


def _loop_full(found: list[dict], level: str, pictures: bool) -> list[str]:
    """Per loop: each round's measurement (its analysis, points and
    plot), its verdict and its step, then the result and every write."""
    from . import loop as lp

    lines: list[str] = []
    if not found:
        return lines
    sub = level + "#"
    lines += ["", f"{level} Tune-ups (loops)", ""]
    lines.append(
        "Each loop measures, judges against the target's tolerance, and steps "
        "the design until the measurement is on target."
    )
    for item in found:
        state = item["state"]
        spec = state.get("spec") or {}
        until = spec.get("until") or {}
        lines += ["", f"{sub} {state['id']} {state.get('label', '')}", ""]
        facts = [
            (
                "Ended",
                _loop_headline(state)
                + (
                    f" ({state['message']})"
                    if state.get("message") and state.get("status") != "converged"
                    else ""
                ),
            ),
            (
                "Until",
                f"{until.get('output', '')} after {until.get('after', '')}, "
                "within its tolerance and its error",
            ),
            (
                "Step",
                ", ".join(
                    f"{k} <- {str(v.get('value')).lstrip('=')}"
                    + (f" in {v['range']}" if v.get("range") else "")
                    for k, v in (spec.get("set") or {}).items()
                ),
            ),
            (
                "Once on target",
                ", ".join(
                    f"{k} <- {str(v.get('value')).lstrip('=')}"
                    for k, v in ((spec.get("finally") or {}).get("set") or {}).items()
                ),
            ),
            ("Rounds allowed", str(spec.get("max_rounds", ""))),
            ("Campaign", state.get("campaign", "")),
            ("Why", state.get("why", "")),
            (
                "Step left untaken",
                "yes: Apply step takes it" if state.get("untaken") else "",
            ),
        ]
        lines += [f"- **{name}:** {_one_line(v)}" for name, v in facts if v]
        for one in state.get("history") or []:
            lines += ["", f"{sub}# Round {one.get('round')}", ""]
            judged = one.get("until") or {}
            if judged.get("deviation") is not None:
                measured = _readable(
                    judged.get("value"), judged.get("unit"), judged.get("error_value")
                )
                lines.append(
                    f"- **{until.get('output', '')}:** {measured} -- "
                    f"{lp._line(judged)}: **{lp.shown(one.get('verdict', ''))}**"
                )
            elif one.get("verdict"):
                lines.append(f"- **Verdict:** {lp.shown(one['verdict'])}")
            for entry, names in (one.get("runs") or {}).items():
                for name in names:
                    run = item["runs"].get(name)
                    line = f"- **{entry}:** {name}"
                    if run is not None:
                        extras = []
                        if run.get("points"):
                            extras.append(f"{len(run['points'])} points")
                        for out_name, value in sorted(
                            (run.get("values") or {}).items()
                        ):
                            if out_name != until.get("output") and isinstance(
                                value, dict
                            ):
                                extras.append(
                                    f"{out_name} "
                                    + _readable(
                                        value.get("value"),
                                        value.get("unit"),
                                        value.get("error"),
                                    )
                                )
                        if extras:
                            line += " (" + "; ".join(extras) + ")"
                    lines.append(line)
                    if pictures and run is not None:
                        for picture in run.get("pictures") or []:
                            if picture.get("analysis"):  # the fit's plot
                                lines += [
                                    "",
                                    f"![{entry}, round {one.get('round')}]({_link(picture['path'])})",
                                    "",
                                ]
                                break
            for retry in one.get("retries") or []:
                lines.append(
                    f"- **Retried:** {retry['entry']} ({retry['run']} not bracketed) "
                    f"with {retry['with']}"
                )
            step = one.get("step") or {}
            for name, value in (step.get("values") or {}).items():
                note = (step.get("notes") or {}).get(name) or {}
                text = f"- **Step:** {name} {note.get('before', '?')} -> {value}"
                if note.get("clamped"):
                    text += f" (clamped from {_num(note.get('computed'))})"
                lines.append(text)
            for write in one.get("writes") or []:
                if write.get("kind") == "finally":
                    lines.append(
                        "- **Once on target, written:** "
                        + ", ".join(
                            f"{k} = {v}" for k, v in sorted(write["values"].items())
                        )
                    )
            if one.get("restarted"):
                lines.append(f"- Restarted {one['restarted']} time(s) on new code")
    return lines


# -- fabrication -----------------------------------------------------------


def fabrication_path(project) -> Path:
    """Where a project keeps what fabrication gave."""
    return Path(project.out).parent / FABRICATION_FILE


def load_fabrication(project) -> dict[str, str]:
    """``{name: value}`` from the project's fabrication file ({} if none)."""
    try:
        data = yaml.safe_load(fabrication_path(project).read_text("utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(k): str(v) for k, v in data.items() if v not in (None, "")}


def save_fabrication(project, values: dict[str, str]) -> Path:
    """Write the project's fabrication file (empty values dropped).

    Raises:
        ValueError: When the one there does not read: what is in it would
            be lost.
    """
    kept = {k: str(v).strip() for k, v in values.items() if str(v or "").strip()}
    path = fabrication_path(project)
    try:
        there = yaml.safe_load(path.read_text("utf-8")) if path.exists() else None
    except (UnicodeDecodeError, yaml.YAMLError) as exc:
        raise ValueError(f"{path.name} does not read: correct it first: {exc}") from exc
    if not isinstance(there, (dict, type(None))):
        raise ValueError(f"{path.name} is not 'name: value' lines: correct it first")
    path.write_text(
        "# What fabrication gave, per junction's qubit: Ej (GHz), the\n"
        "# normal resistance Rn (kOhm) or Lj (nH) -- the unit says which.\n"
        "# Optional, for Rn: gap_ueV, the film's superconducting gap (206\n"
        "# unless given) and resistance_ratio, the junction's resistance cold\n"
        "# over the one measured at room temperature (1.27 unless given).\n"
        + (yaml.safe_dump(kept, sort_keys=True, allow_unicode=True) if kept else ""),
        encoding="utf-8",
    )
    return path


def parse_fabrication(text: str) -> dict[str, str]:
    """``name: value`` lines (as the GUI's box holds them) to a dict.

    Raises:
        ValueError: For a line that is not ``name: value``.
    """
    out = {}
    for n, line in enumerate(str(text or "").splitlines(), 1):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        name, sep, value = line.partition(":")
        if not sep or not name.strip():
            raise ValueError(f"line {n}: {line!r} is not 'name: value'")
        out[name.strip()] = value.strip()
    return out


# -- writing ---------------------------------------------------------------


def table(runs: list[dict], fabrications: dict[str, dict[str, str]]) -> dict | None:
    """The backends' table for these runs, or None: one per design (a
    project's, or a campaign's), as one table with the design named when
    there are several. ``fabrications``: what fabrication gave, by
    project."""
    groups: dict[tuple[str, str], list[dict]] = {}
    for run in runs:
        key = (run["project"], run.get("campaign") or "")
        groups.setdefault(key, []).append(run)
    made = {}
    for key, chosen in groups.items():
        hook = getattr(chosen[0]["_backend"], "report_table", None)
        if hook is None:
            continue
        # Plain data: the backend may be in a worker process. The keys
        # starting with "_" are this process's own (the backend, the
        # project and its locks) and do not travel.
        own = [
            {
                **{k: v for k, v in r.items() if not str(k).startswith("_")},
                "folder": str(r["folder"]),
            }
            for r in chosen
        ]
        one = hook(own, dict(fabrications.get(key[0]) or {}))
        if one:
            made[" · ".join(x for x in key if x)] = one
    if not any(one.get("rows") for one in made.values()):
        return None
    for one in made.values():
        picture = one.pop("picture", None)
        title = one.pop("picture_title", None) or "Picture"
        one["pictures"] = [{**picture, "title": title}] if picture else []
    if len(groups) < 2:
        return next(iter(made.values()))
    return _one_table(made)


def _one_table(made: dict[str, dict]) -> dict:
    """Several designs' tables as one, with a column for the design; one
    without rows has its pictures there all the same."""

    def joined(tables: dict[str, dict]) -> dict:
        columns = list(dict.fromkeys(c for t in tables.values() for c in t["columns"]))
        rows = []
        for design, one in tables.items():
            for row in one["rows"]:
                cells = dict(zip(one["columns"], row))
                # A row that goes on from the one above has no first cell.
                rows.append(
                    [design if row[0] else "", *(cells.get(c, "") for c in columns)]
                )
        aside = [a for t in tables.values() for a in t.get("aside") or []]
        return {
            "columns": ["Design", *columns],
            "rows": rows,
            "aside": list(dict.fromkeys(aside)),
        }

    first = next(iter(made.values()))
    return {
        **first,
        **joined(made),
        "display": joined({k: t.get("display") or t for k, t in made.items()}),
        "notes": list(
            dict.fromkeys(n for t in made.values() for n in t.get("notes") or [])
        ),
        "pictures": [
            {**p, "title": f"{p['title']}: {design}"}
            for design, one in made.items()
            for p in one["pictures"]
        ],
    }


def markdown_table(columns: list[str], rows: list[list[Any]]) -> str:
    """A Markdown table: Notion makes a table of it when pasted."""

    def cell(value: Any) -> str:
        return (
            str("" if value is None else value).replace("|", "\\|").replace("\n", " ")
        )

    lines = [
        "| " + " | ".join(cell(c) for c in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


def tsv_table(columns: list[str], rows: list[list[Any]]) -> str:
    """Tab-separated: a spreadsheet (or a Notion database) takes it as cells."""

    def cell(value: Any) -> str:
        return str("" if value is None else value).replace("\t", " ").replace("\n", " ")

    return "\n".join("\t".join(cell(v) for v in line) for line in [columns, *rows])


def designs(runs: list[dict]) -> list[dict]:
    """The designs the runs tuned, one per store (a project's, or a
    campaign's), in the order of the runs: the backend's
    ``report_design`` (``{"name", "purpose", "variables"}``) with
    ``"project"`` and ``"campaign"``. A backend without the hook, or
    whose hook fails, has none."""
    out: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for run in runs:
        key = (run["project"], run.get("campaign") or "")
        if key in seen:
            continue
        seen.add(key)
        hook = getattr(run["_backend"], "report_design", None)
        if hook is None:
            continue
        try:
            made = dict(hook(key[1]) or {})
        except Exception:  # noqa: BLE001 -- the report goes on without
            continue
        _mark_variables(run.get("_project"), made.get("variables") or [])
        out.append(
            {
                **made,
                "project": key[0],
                "campaign": key[1],
                "_backend": run["_backend"],
            }
        )
    return out


def _mark_variables(project, variables: list[dict]) -> None:
    """Note on each design value that was set with other design code than
    today's which files changed (``code_changed``)."""
    if project is None:
        return
    codes = {
        v["name"]: str((v.get("written_by") or {}).get("code") or "")
        for v in variables
        if not v.get("edited")
    }
    changed = kc.changed_design(project, codes.values())
    for variable in variables:
        files = changed.get(codes.get(variable["name"], ""))
        if files:
            variable["code_changed"] = files


def _code_lines(runs: list[dict]) -> list[str]:
    """Which studies ran with other design code than today's."""
    old = [r for r in runs if r.get("code_changed")]
    if not old:
        return []
    files = sorted({f for r in old for f in r["code_changed"]})
    who = "All of them" if len(old) == len(runs) else ", ".join(r["id"] for r in old)
    return [
        "",
        f"**The design's code changed since:** {who} ran with another version of "
        f"{', '.join(files)} than today's.",
    ]


def table_picture_name(n: int) -> str:
    """The file of the ``n``-th picture (from 0) of the backend's table
    in a written report's folder."""
    return TABLE_PNG if n == 0 else f"frequencies_{n + 1}.png"


def design_picture_name(n: int) -> str:
    """The file of the ``n``-th design's picture (from 0) in a written
    report's folder."""
    return DESIGN_PNG if n == 0 else f"design_{n + 1}.png"


def design_title(design: dict) -> str:
    """A design's name: its README heading, else its project's; with its
    campaign, so the designs of one project's campaigns tell apart."""
    name = design.get("name") or design["project"]
    return name + (
        f" · campaign {design['campaign']}" if design.get("campaign") else ""
    )


def anchor(text: str) -> str:
    """A heading's id as GitHub makes it (lower case, spaces to ``-``,
    other punctuation dropped): the report's links between its own
    sections work in a Markdown viewer and in the PDF alike."""
    text = re.sub(r"[^\w\- ]", "", str(text).strip().lower())
    return text.replace(" ", "-")


def loop_write(backend, latest: dict, name: str) -> dict | None:
    """What a loop's write of the design variable ``name`` came from
    (``latest``: the store's record of the write): ``{"loop", "label", "round", "kind",
    "output", "from", "confirmed", "judged"}`` -- ``from`` the completed
    folder whose result the value was worked out from, ``confirmed`` the
    one that then ran with it (the next round's judged study; for a value
    set once converged, the same), ``judged`` how that one came out
    against the target. None for a write that is not a loop's, or a loop
    whose record is gone."""
    from . import loop as lp

    set_by = str(latest.get("set_by") or "")
    if not set_by.startswith("loop "):
        return None
    loop_id = set_by.split(" ", 1)[1]
    try:
        state = st.read_json(
            Path(backend.out_dir) / lp.LOOPS_DIR / loop_id / lp.LOOP_FILE
        )
    except Exception:  # noqa: BLE001 -- no record: the line says less
        return None
    if not isinstance(state, dict):
        return None
    rounds = state.get("history") or []
    value = latest.get("value")
    found = None
    for one in rounds:
        for write in one.get("writes") or []:
            if name in (written := write.get("values") or {}) and (
                written[name] == value
            ):
                found = (one, write.get("kind", "set"))
    if found is None:
        return None
    one, kind = found
    n = int(one.get("round") or 0)
    source = (one.get("until") or {}).get("run", "")
    if kind == "finally":
        confirm = one
    else:
        confirm = rounds[n] if n < len(rounds) else {}
    return {
        "loop": loop_id,
        "label": state.get("label", ""),
        "round": n,
        "kind": kind,
        "output": (state.get("spec") or {}).get("until", {}).get("output", ""),
        "from": source,
        "confirmed": (confirm.get("until") or {}).get("run", ""),
        "judged": dict(confirm.get("until") or {}),
    }


def study_title(study_id: str) -> str:
    """A study's heading in the full report: ``Study: <id>``."""
    return f"Study: {study_id}"


def report_links(runs: list[dict]) -> dict[str, str]:
    """``{completed folder name or loop id: anchor}`` of what the report
    has a section for."""
    links = {run["folder"].name: anchor(study_title(run["id"])) for run in runs}
    for item in loops_of(runs):
        state = item["state"]
        links[state["id"]] = anchor(f"{state['id']} {state.get('label', '')}")
    return links


def last_check(variable: dict, runs: list[dict]) -> dict | None:
    """The latest study that measured again what a design value was
    tuned for, with the value as it stands, and wrote nothing over it:
    ``{"run", "goals": [(goal, measured, ok)]}`` -- ``ok`` by the
    tolerance the value was written under (None without one). None when
    no study of ``runs`` has, since the write.

    Such a study may have tuned on from the value and not written back:
    what it reports is its last iteration, a small step from the value
    that stands."""
    latest = variable.get("written_by") or {}
    goals = [g for g in latest.get("target") or [] if isinstance(g, dict)]
    written = str(latest.get("written") or "")
    if not goals or not written:
        return None
    name = variable.get("name", "")
    for run in sorted(runs, key=lambda r: str(r.get("started") or ""), reverse=True):
        if str(run.get("started") or "") <= written:
            break
        if run.get("status") != st.DONE or name in (run.get("committed") or {}):
            continue
        if not fl._same((run.get("ran_with") or {}).get(name), variable.get("value")):
            continue
        found = []
        for goal in goals:
            measured = _measured_value(run, str(goal.get("parameter", "")))
            if measured is None:
                break
            found.append((goal, measured, _in_spec(goal, measured)))
        else:
            return {"run": run, "goals": found}
    return None


def _measured_value(run: dict, parameter: str) -> float | None:
    """What a study ended with for ``parameter``: its target's last
    value, else its output of that name."""
    for target in run.get("targets") or []:
        if target.get("parameter") == parameter:
            value = _last(target.get("values") or [])
            break
    else:
        value = (run.get("outputs") or {}).get(parameter)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _in_spec(goal: dict, measured: float) -> bool | None:
    """Whether ``measured`` is within the goal's tolerance of its target."""
    tolerance, target = goal.get("tolerance") or {}, goal.get("target")
    if tolerance.get("value") is None or not isinstance(target, (int, float)):
        return None
    if tolerance.get("kind") == "abs":
        return abs(measured - target) <= tolerance["value"]
    return bool(target) and abs(measured / target - 1) <= tolerance["value"]


def _check_text(check: dict | None, backend, links: dict[str, str]) -> str:
    """``last checked by <study>: kappa 0.98 MHz (-1.6 %), in spec, 12-08
    19:56``: what ``last_check`` found, for the Set by column."""
    if not check:
        return ""
    run = check["run"]
    folder = run["folder"].name if run.get("folder") is not None else ""
    who = f"[{run['id']}](#{links[folder]})" if folder in links else run["id"]
    parts = []
    for goal, measured, ok in check["goals"]:
        name = str(goal.get("parameter", ""))
        off = _off(measured, goal.get("target"))
        parts.append(
            f"{name} {_backend_value(backend, name, measured)}"
            + (f" ({off})" if off else "")
            + {True: ", in spec", False: ", out of spec ✗", None: ""}[ok]
        )
    return f"last checked by {who}: {'; '.join(parts)}, {run['started'][5:16]}"


def variables_table(
    design: dict,
    links: dict[str, str] | None = None,
    runs: list[dict] | None = None,
) -> tuple[list[str], list[list[str]]]:
    """The design's variables: each value as it stands, what a study
    tuned it for and how close that came, and (in italics, a side note)
    which study wrote it -- the latest write only -- and the latest
    study of ``runs`` that checked it since (``last_check``). Tuned ones
    first, by what they tune."""
    columns = [
        "Design variable",
        "Value",
        "Tuned for",
        "Target",
        "Reached when set",
        SET_BY,
    ]
    backend = design.get("_backend")
    tuned: list[tuple] = []
    fixed: list[tuple] = []
    for variable in design.get("variables") or []:
        latest = variable.get("written_by") or {}
        goals = [g for g in latest.get("target") or [] if isinstance(g, dict)]
        by_loop = (
            loop_write(backend, latest, variable["name"])
            if backend is not None
            else None
        )
        if by_loop and not goals:
            row = _loop_row(variable, by_loop, backend, links or {})
            tuned.append((row[2], row[0], row))
            continue
        row = [
            _short_name(variable["name"]),
            _quantity(variable.get("value")),
            ", ".join(str(g.get("parameter", "")) for g in goals),
            ", ".join(
                _backend_value(backend, g.get("parameter", ""), g.get("target"))
                + _tolerance_text(backend, g.get("parameter", ""), g.get("tolerance"))
                for g in goals
            ),
            ", ".join(
                _backend_value(backend, g.get("parameter", ""), g.get("achieved"))
                + (
                    f" ({_off(g.get('achieved'), g.get('target'))})"
                    if _off(g.get("achieved"), g.get("target"))
                    else ""
                )
                + (" ✗" if g.get("within_tolerance") is False else "")
                for g in goals
            ),
            _set_by(
                variable,
                links or {},
                _check_text(last_check(variable, runs or []), backend, links or {}),
            ),
        ]
        (tuned if latest else fixed).append((row[2], row[0], row))
    rows = [r for *_, r in sorted(tuned)] + [r for *_, r in sorted(fixed)]
    return columns, rows


def _design_lines(
    design: dict,
    runs: list[dict],
    top: str,
    image: str | None = None,
    after_purpose: list[str] | None = None,
    links: bool = True,
) -> list[str]:
    """A design's head: its name (heading ``top``), when and of which
    studies, its picture, its purpose, ``after_purpose`` (the picture of
    where the modes sit), and its variables."""
    sub = top + "#"
    lines = [f"{top} {design_title(design)}", ""]
    own = [
        r
        for r in runs
        if (r["project"], r.get("campaign") or "")
        == (design["project"], design.get("campaign") or "")
    ]
    lines.append(
        f"Simulation report · {time.strftime('%Y-%m-%d %H:%M')} · "
        f"{len(own)} {'study' if len(own) == 1 else 'studies'} · "
        + design["project"]
        + (f" · campaign {design['campaign']}" if design.get("campaign") else "")
    )
    if image:
        lines += ["", f"![{design_title(design)}]({_link(image)})"]
        if design.get("caption"):
            lines += ["", f"*{design['caption']}*"]
    if design.get("purpose"):
        lines += ["", design["purpose"]]
    lines += after_purpose or []
    columns, rows = variables_table(design, report_links(runs) if links else {}, runs)
    if rows:
        lines += [
            "",
            f"{sub} Design variables",
            "",
            "Each value as it stands in "
            + (
                f"campaign {design['campaign']}'s"
                if design.get("campaign")
                else "the project's"
            )
            + " design variables file, the target the study that wrote it "
            "tuned it for, and what that study reached in its last "
            "simulation (✗: outside the target's tolerance; a later study "
            "of another part may have moved it since). Only the latest "
            "write of a value is named, and after it the latest study "
            "that measured the same target again with the value as it "
            "stands (*last checked by*), in or out of its tolerance."
            + (
                f" *{SET_BY}* links to the study that decided the value, further "
                "down: its settings, targets, iterations and pictures."
                if links
                else ""
            ),
            "",
            markdown_table(columns, rows),
        ]
    lines += _campaign_target_lines(design, sub)
    return lines


def _campaign_target_lines(design: dict, sub: str) -> list[str]:
    """The parameter targets a campaign sets in place of the project's
    (``report_design``'s ``targets``); nothing for a design without any."""
    targets = design.get("targets") or []
    if not targets:
        return []
    rows = [
        [
            _short_name(t["name"]),
            _plain_number(t["value"]),
            "" if t.get("project") is None else _plain_number(t["project"]),
            f"campaign {t['campaign']}",
        ]
        for t in targets
    ]
    return [
        "",
        f"{sub} Parameter targets of the campaign",
        "",
        f"Studies of campaign {design.get('campaign')} run against these "
        "in place of the project's (a study that set its own ran against "
        "that; one completed before a target was set, against the one "
        "then).",
        "",
        markdown_table(["Target", "Campaign's", "Project's", "Set in"], rows),
    ]


def _plain_number(value) -> str:
    """``6.5e+09`` for a number, the text of anything else."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{value:g}"
    return str(value)


def _head(
    runs, found, made, top_images: dict[int, str] | None, links: bool = True
) -> tuple[list, str]:
    """The report's head (each design, then the backend's table) and
    the heading level of the sections after it; ``links``: each design
    value to the study section that decided it (the full report)."""
    images = top_images or {}
    picture = _table_picture_lines(made, "##")
    if len(found) == 1:
        lines = _design_lines(found[0], runs, "#", images.get(0), picture, links)
        level = "##"
    elif found:
        lines = [_header(runs)] + picture
        for n, design in enumerate(found):
            lines += [""] + _design_lines(
                design, runs, "##", images.get(n), links=links
            )
        level = "##"
    else:
        lines, level = [_header(runs)] + picture, "##"
    if made:
        lines += ["", f"{level} {made.get('title') or 'Table'}", "", _table_md(made)]
    return lines, level


def _table_picture_lines(made: dict | None, level: str) -> list[str]:
    """The backend table's pictures (where the modes sit), a section each."""
    lines = []
    for picture in (made or {}).get("pictures") or []:
        if not picture.get("src"):
            continue
        title = picture["title"]
        lines += ["", f"{level} {title}", "", f"![{title}]({_link(picture['src'])})"]
        if picture.get("caption"):
            lines += ["", f"*{picture['caption']}*"]
    return lines


def brief(
    runs: list[dict],
    made: dict | None = None,
    found: list[dict] | None = None,
    images: dict[int, str] | None = None,
) -> str:
    """The design and its results (``designs``, or ``found``; the
    picture of the ``n``-th at ``images[n]``), the backend's table, a
    line per loop, then a line per study that wrote nothing back: the
    design variables table has the study or loop that set each value.
    Without that table, one line per study."""
    found = designs(runs) if found is None else found
    lines, level = _head(runs, found, made, images, links=False)
    lines += _loop_brief(loops_of(runs), level)
    if any(d.get("variables") for d in found):
        # The design variables table says which study or loop set each
        # value; what is left is what wrote nothing, a line each. A
        # loop's rounds are its loop's, in the table above.
        rest = [r for r in runs if not r["committed"] and not r.get("loop")]
        if rest:
            lines += [
                "",
                f"{level} Studies that wrote nothing back",
                "",
                "Measured only, or not on target; each in full in the full report.",
                "",
            ]
            lines += [
                f"- **{run['id']}** ({run['status']}, {run['started'][:16]}): "
                f"{_worst_line(run) or _outputs_line(run)}"
                for run in sorted(rest, key=fl.order_key)
            ]
    else:
        lines += ["", f"{level} Studies", ""]
        rows = []
        for run in runs:
            rows.append(
                [
                    run["id"]
                    + (
                        f" ({run['loop'].get('id')} round {run['loop'].get('round')})"
                        if run.get("loop")
                        else ""
                    ),
                    run["started"][:16],
                    run["status"],
                    _worst_line(run) or _outputs_line(run),
                    "yes" if run["committed"] else "no",
                ]
            )
        lines.append(
            markdown_table(["Study", "Started", "Status", "Result", "Written"], rows)
        )
    lines += _code_lines(runs)
    return "\n".join(lines) + "\n"


def full(
    runs: list[dict],
    made: dict | None = None,
    pictures: bool = True,
    flow: bool = True,
    flow_image: str | None = None,
    found: list[dict] | None = None,
    images: dict[int, str] | None = None,
) -> str:
    """The design and its results first (as ``brief``), then the
    studies that got there: with ``flow``, the study flow
    (``flow.graph``, as a Mermaid diagram after the picture
    ``flow_image`` links to when given), then every study in full: what
    it was, every target per iteration, the design variables it ran
    with and suggests, its checks, and its pictures (``pictures``; their
    paths as the runs have them)."""
    found = designs(runs) if found is None else found
    lines, level = _head(runs, found, made, images)
    runs = sorted(runs, key=fl.order_key)
    sub = level + "#"
    lines += _loop_full(loops_of(runs), level, pictures)
    if runs:
        lines += ["", f"{level} Studies", ""]
        lines.append("How the design got here: the studies, in the order they ran.")
        lines += _code_lines(runs)
    if flow and runs:
        lines += ["", f"{sub} Study flow", "", FLOW_TEXT]
        if flow_image:
            lines += ["", f"![Study flow]({_link(flow_image)})"]
        graph = fl.graph(runs)
        lines += ["", "```mermaid", fl.mermaid(graph), "```"]
        if graph["left_out"]:
            lines += ["", f"*{fl.left_out_text(graph)}*"]
    for run in runs:
        lines += ["", f"{sub} {study_title(run['id'])}", ""]
        facts = [
            ("Study", run["task"]),
            ("Template input", run["subject"]),
            ("Project", run["project"]),
            ("Campaign", run["campaign"]),
            (
                "Sequence",
                (run["sequence"].get("id") or "")
                + (
                    f" ({run['sequence'].get('name')})"
                    if run["sequence"].get("name")
                    else ""
                ),
            ),
            (
                "Status",
                (
                    f"{run['status']}: {run['message']}"
                    if run["message"]
                    else run["status"]
                ),
            ),
            ("Ran", f"{run['started']} to {run['finished']}"),
            (
                "Settings",
                ", ".join(f"{k}={v}" for k, v in run["settings"].items())
                + (
                    f" ({run['outputs']['iterations_note']})"
                    if (run.get("outputs") or {}).get("iterations_note")
                    else ""
                ),
            ),
            (
                "Loop",
                (
                    f"{run['loop'].get('id')} round {run['loop'].get('round')}, "
                    f"{run['loop'].get('entry')}"
                    + (
                        f" (attempt {run['loop'].get('attempt')})"
                        if (run["loop"].get("attempt") or 1) > 1
                        else ""
                    )
                    if run.get("loop")
                    else ""
                ),
            ),
            (
                "In this report because",
                (
                    "it decided a design value shown above (it was not picked)"
                    if run.get("writer_only")
                    else ""
                ),
            ),
            ("Queued by", run["added_by"]),
            ("Why", run["why"]),
            ("Notes", run["notes"]),
            ("Folder", str(run["folder"])),
            ("Software", kc.versions_text(run.get("versions") or {})),
            ("Code", kc.mark(run.get("code_changed") or [])),
            ("No final layout", (run.get("simulation") or {}).get("layout", "")),
        ]
        lines += [f"- **{name}:** {_one_line(v)}" for name, v in facts if v]
        if run["targets"]:
            lines += ["", f"{sub}# Targets", ""]
            rows = []
            for t in run["targets"]:
                values = [v for v in t.get("values") or []]
                rows.append(
                    [
                        t.get("parameter", ""),
                        _value(run, t.get("parameter", ""), t.get("target")),
                        _value(run, t.get("parameter", ""), _last(values)),
                        _off(_last(values), t.get("target")),
                        " → ".join(
                            _value(run, t.get("parameter", ""), v) for v in values
                        ),
                    ]
                )
            lines.append(
                markdown_table(
                    ["Parameter", "Target", "Reached", "Off", "Per iteration"], rows
                )
            )
            lines += ["", f"{sub}# Design variables", ""]
            rows = []
            for t in run["targets"]:
                design = [v for v in t.get("design_values") or [] if v is not None]
                var = t.get("design_var", "")
                unit = t.get("unit", "")
                rows.append(
                    [
                        var,
                        f"{_num(design[0])} {unit}" if design else "",
                        f"{_num(design[-1])} {unit}" if design else "",
                        "yes" if var in run["committed"] else "no",
                    ]
                )
            lines.append(
                markdown_table(["Design variable", "First", "Final", "Written"], rows)
            )
        elif run["outputs"]:
            lines += ["", f"{sub}# Results", ""]
            lines.append(
                markdown_table(
                    ["Parameter", "Value"],
                    [[k, _value(run, k, v)] for k, v in _measured_outputs(run)],
                )
            )
        if run.get("points"):
            swept = list((run["points"][0].get("values") or {}).keys())
            lines += ["", f"{sub}# Sweep points", ""]
            lines.append(
                markdown_table(
                    ["Point", *swept, "Status", "Measured"],
                    [
                        [
                            str(pt.get("point", "")),
                            *[str((pt.get("values") or {}).get(k, "")) for k in swept],
                            pt.get("status", ""),
                            _measured(pt),
                        ]
                        for pt in run["points"]
                    ],
                )
            )
        if run.get("values"):
            lines += ["", f"{sub}# Analysis", ""]
            if run.get("analysis"):
                lines += [f"`{run['analysis']}`", ""]
            lines.append(
                markdown_table(
                    ["Output", "Value", "Against its target"],
                    [
                        [k, _with_error(v), _judged_text(run["judged"].get(k))]
                        for k, v in sorted(run["values"].items())
                    ],
                )
            )
        if run["checks"]:
            lines += ["", f"{sub}# Checks", ""]
            lines += [
                f"- {name}: {'ok' if (c or {}).get('ok') else 'failed'}"
                + (
                    f" -- {(c or {}).get('message')}"
                    if (c or {}).get("message")
                    else ""
                )
                for name, c in run["checks"].items()
            ]
        if pictures and run.get("pictures"):
            lines += ["", f"{sub}# Pictures"]
            for picture in run["pictures"]:
                lines += [
                    "",
                    f"**{picture['title']}**",
                    "",
                    f"![{picture['title']}]({_link(picture['path'])})",
                ]
                if picture.get("caption"):
                    lines += ["", f"*{picture['caption']}*"]
    return "\n".join(lines) + "\n"


def write(project, runs: list[dict], made: dict | None) -> Path:
    """Write the brief and full reports (Markdown, and PDF where a browser
    prints them), the picture of each design (``design.png``, see
    ``design_picture_name``), the study flow's picture
    (``study_flow.png``) and the table into ``out/reports/<now>/``; the
    folder."""
    stamp = time.strftime("%Y-%m-%dT%H-%M-%S")
    folder = Path(project.out) / REPORTS / stamp
    folder.parent.mkdir(parents=True, exist_ok=True)
    again = 1
    while True:  # a second report within the second gets its own folder
        try:
            folder.mkdir()
            break
        except FileExistsError:
            again += 1
            folder = folder.with_name(f"{stamp}_{again}")
    found = designs(runs)
    for n, picture in enumerate((made or {}).get("pictures") or []):
        if save_table_picture(picture, folder / table_picture_name(n)):
            picture["src"] = table_picture_name(n)
    images = {}
    for n, design in enumerate(found):
        caption = _save_design_picture(design, folder / design_picture_name(n))
        if caption is not None:
            images[n] = design_picture_name(n)
            design["caption"] = caption
    (folder / "report_brief.md").write_text(
        brief(runs, made, found, images), encoding="utf-8"
    )
    image = None
    if runs:
        try:
            image = fl.draw(fl.graph(runs), folder / FLOW_PNG).name
        except Exception:  # noqa: BLE001 -- the Mermaid diagram stays
            image = None
    (folder / "report.md").write_text(
        full(
            _copy_pictures(runs, folder),
            made,
            flow_image=image,
            found=found,
            images=images,
        ),
        encoding="utf-8",
    )
    if made:
        (folder / "table.md").write_text(
            _table_md(made, flat=True) + "\n", encoding="utf-8"
        )
        (folder / "table.tsv").write_text(
            tsv_table(made["columns"], made["rows"]) + "\n", encoding="utf-8"
        )
    try:
        pdf.write([folder / "report_brief.md", folder / "report.md"])
    except Exception:  # noqa: BLE001 -- the Markdown report stands
        pass
    return folder


# -- helpers ---------------------------------------------------------------


def _hook(backend, name: str, folder: Path) -> list:
    """A backend's optional report hook for a run folder ([] without it,
    or when it fails: the report goes on without)."""
    hook = getattr(backend, name, None)
    if hook is None:
        return []
    try:
        return list(hook(folder) or [])
    except Exception:  # noqa: BLE001 -- the report goes on without
        return []


def _hook_dict(backend, name: str, folder: Path) -> dict:
    """A backend's optional report hook that gives a dict ({} without
    it, or when it fails)."""
    hook = getattr(backend, name, None)
    if hook is None:
        return {}
    try:
        return dict(hook(folder) or {})
    except Exception:  # noqa: BLE001 -- the report goes on without
        return {}


def _copy_pictures(runs: list[dict], folder: Path) -> list[dict]:
    """The runs with their pictures copied to ``<folder>/pictures/<run>/``
    and linked from there, so the report folder stands on its own."""
    out = []
    for run in runs:
        copied = []
        for picture in run.get("pictures") or []:
            source = Path(picture["path"])
            if not source.is_file():
                continue
            target = folder / copied_path(run, picture)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            copied.append({**picture, "path": target.relative_to(folder)})
        out.append({**run, "pictures": copied})
    return out


def copied_path(run: dict, picture: dict) -> Path:
    """Where ``write`` puts a copy of a run's picture, relative to the
    report's folder: ``pictures/<run folder>/<file>``. When another of
    the run's pictures has the same file name (``eigenmode/model_1.png``
    and ``capacitance/1/model_1.png``), the file is named by its path in
    the run's folder (``capacitance_1_model_1.png``), or failing that
    ``<n>_<file>`` (``n``: its place in the run's pictures)."""
    source = Path(picture["path"])
    name = source.name
    pictures = run.get("pictures") or []
    if sum(Path(p["path"]).name == name for p in pictures) > 1:
        try:
            name = "_".join(source.relative_to(run["folder"]).parts)
        except (KeyError, TypeError, ValueError):
            name = f"{pictures.index(picture) + 1}_{name}"
    return Path("pictures") / Path(run["folder"]).name / name


def save_table_picture(picture: dict, path: Path) -> bool:
    """Save a picture of the backend's table (its ``png``, a base64
    PNG) to ``path``; whether there was one."""
    if not picture.get("png"):
        return False
    try:
        path.write_bytes(base64.b64decode(picture["png"]))
    except (OSError, ValueError):
        return False
    return True


def _save_design_picture(design: dict, path: Path) -> str | None:
    """The backend's picture of the whole design (``report_design_picture``)
    saved to ``path``; its caption, or None without one."""
    hook = getattr(design["_backend"], "report_design_picture", None)
    if hook is None:
        return None
    try:
        picture = hook(design.get("campaign") or "", design_title(design))
        if not picture:
            return None
        path.write_bytes(base64.b64decode(picture["png"]))
    except Exception:  # noqa: BLE001 -- the report goes on without
        return None
    return str(picture.get("caption") or "")


_QUANTITY = re.compile(r"^\s*([-+]?[0-9.]+(?:[eE][-+]?\d+)?)\s*([A-Za-zµΩ]*)\s*$")


def _quantity(value: Any) -> str:
    """A stored value, read: ``"17.293636761726173 nH"`` -> ``17.294 nH``."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{value:.5g}"
    found = _QUANTITY.match(str(value))
    if not found:
        return str(value)
    number, unit = found.groups()
    # a no-break space: the unit stays with its number in a narrow column
    return f"{float(number):.5g}" + (f"\u00a0{unit}" if unit else "")


def _short_name(name: str) -> str:
    """A design variable as the report names it: QDO's ``design_var_``
    left off."""
    return name[len("design_var_") :] if name.startswith("design_var_") else name


def _loop_row(variable: dict, made: dict, backend, links: dict[str, str]) -> list:
    """A design value a loop wrote: what it was tuned for (the loop's
    ``until`` output, its target and tolerance), what the study that then
    ran with it reached, and who: the loop, the study its value was worked
    out from and the one that confirmed it, each a link when the report
    has it."""
    judged = made.get("judged") or {}
    output = made["output"]
    tolerance = ""
    if judged.get("tolerance") is not None:
        if judged.get("kind") == "rel":
            tolerance = f" ± {judged['tolerance'] * 100:g}%"
        else:
            tolerance = (
                f" ± {judged['tolerance']:.3g} {judged.get('unit') or ''}".rstrip()
            )
    wanted = _loop_target(backend, output, judged, made.get("campaign") or "")
    reached = ""
    if judged.get("value") is not None:
        reached = _readable(judged["value"], judged.get("unit"))
        if judged.get("deviation") is not None and judged.get("kind") == "rel":
            reached += f" ({judged['deviation'] * 100:+.2f} %)"
        if judged.get("ok") is False:
            reached += " ✗"

    from . import loop as lp

    def study(folder: str) -> str:
        name = folder.rsplit("_", 1)[0] if folder else ""
        if not folder:
            return ""
        return f"[{name}](#{links[folder]})" if folder in links else name

    loop = (
        f"[loop {made['loop']}](#{links[made['loop']]})"
        if made["loop"] in links
        else f"loop {made['loop']}"
    )
    if made["kind"] == "finally":
        how = f"{loop} once on target, from {study(made['from'])}"
    else:
        how = f"{loop} step after round {made['round']}, from {study(made['from'])}"
        if made.get("confirmed"):
            verdict = lp.shown(judged.get("verdict") or "")
            how += f"; confirmed by {study(made['confirmed'])}" + (
                f" ({verdict})" if verdict else ""
            )
        else:
            how += "; not run with it yet"
    when = str((variable.get("written_by") or {}).get("written") or "")[5:16]
    note = f"{how}, {when}" if when else how
    if variable.get("edited"):
        note = f"edited since; {note}"
    if variable.get("code_changed"):
        note += f"; {kc.mark(variable['code_changed'])}"
    return [
        _short_name(variable["name"]),
        _quantity(variable.get("value")),
        output,
        wanted + tolerance if wanted else "",
        reached,
        f"*{note}*",
    ]


def _loop_target(backend, output: str, judged: dict, campaign: str = "") -> str:
    """The target a loop's study was judged against, from how far it was
    from it; the target as it is now for one not judged yet."""
    value, off = judged.get("value"), judged.get("deviation")
    if value is not None and off is not None:
        if judged.get("kind") == "rel" and off != -1:
            return _readable(value / (1 + off), judged.get("unit"))
        if judged.get("kind") == "abs":
            return _readable(value - off, judged.get("unit"))
    targets = getattr(backend, "parameter_targets", None)
    try:
        if targets is None:
            found = {}
        elif campaign:
            found = targets(campaign=campaign)
        else:
            found = targets()  # also a backend whose hook takes no campaign
        wanted = dict(found or {}).get(output)
    except Exception:  # noqa: BLE001
        wanted = None
    return "" if wanted is None else _target_text(backend, output, wanted)


def _target_text(backend, output: str, wanted) -> str:
    """A loop's target as the backend writes values (``report_value``),
    else in its parameter's unit (``11.795 MHz``)."""
    if getattr(backend, "report_value", None) is not None:
        return _backend_value(backend, output, wanted)
    hook = getattr(backend, "parameter_units", None)
    unit = (dict(hook() or {}).get(output) if hook else None) or ""
    return _readable(wanted, unit)


def _set_by(
    variable: dict, links: dict[str, str] | None = None, checked: str = ""
) -> str:
    """Which study wrote a value, and when, as a side note (italics): a
    link to that study's section in the report (its settings, targets and
    pictures), or to the loop's that set it."""
    latest = variable.get("written_by") or {}
    if not latest:
        return "*fixed: no study tunes it*"
    links = links or {}
    who = latest.get("task") or latest.get("study") or ""
    if latest.get("sequence"):
        who += f" · {latest['sequence']}"
    folder = Path(str(latest.get("folder") or "")).name
    set_by = str(latest.get("set_by") or "")
    if folder and folder in links:
        who = f"[{latest.get('study') or who}]({'#' + links[folder]})" + (
            f" · {latest['sequence']}" if latest.get("sequence") else ""
        )
    elif set_by.startswith("loop ") and set_by.split(" ", 1)[1] in links:
        loop_id = set_by.split(" ", 1)[1]
        who = f"[loop {loop_id}]({'#' + links[loop_id]})"
    elif set_by and not who:
        who = f"set by {set_by}"
    if not who and latest.get("promoted_from"):
        who = f"promoted from campaign {latest['promoted_from']}"
    when = str(latest.get("written") or "")[5:16]
    note = ", ".join(p for p in (who, when) if p)
    if variable.get("edited"):
        note = f"edited since; {note}"
    if note and variable.get("code_changed"):
        note += f"; {kc.mark(variable['code_changed'])}"
    if note and checked:
        note += f"; {checked}"
    return f"*{note}*" if note else ""


def _tolerance_text(backend, parameter: str, tolerance: Any) -> str:
    """` ± 5%` or ` ± 10 MHz`: the tolerance a target was judged with
    (its own, or its parameter spec's); empty when it had none."""
    if not isinstance(tolerance, dict) or tolerance.get("value") is None:
        return ""
    value = tolerance["value"]
    if tolerance.get("kind") == "abs":
        return " ± " + _backend_value(backend, parameter, value)
    return f" ± {value * 100:g}%"


def _backend_value(backend, parameter: str, value: Any) -> str:
    if value is None:
        return ""
    return _value({"_backend": backend}, parameter, value)


def _one_line(value: Any) -> str:
    """A text of several lines as one: in a Markdown list its second
    line could start a heading or a list of its own."""
    return " / ".join(x.strip() for x in str(value).splitlines() if x.strip())


def _link(path: Any) -> str:
    """A Markdown link target: forward slashes, spaces escaped."""
    return Path(path).as_posix().replace(" ", "%20")


def _header(runs: list[dict]) -> str:
    projects = sorted({r["project"] for r in runs})
    return (
        f"# Simulation report\n\n{time.strftime('%Y-%m-%d %H:%M')} · "
        f"{len(runs)} {'study' if len(runs) == 1 else 'studies'} · "
        + ", ".join(projects)
    )


def _table_md(made: dict, flat: bool = False) -> str:
    """The backend's table in Markdown, its ``aside`` columns in italics
    (a side note: the PDF prints them small): its ``display`` form where
    it has one (grouped for reading), unless ``flat`` (a row per item,
    for pasting)."""
    notes = made.get("notes") or []
    if made.get("display") and not flat:
        made = made["display"]
    aside = {
        made["columns"].index(c)
        for c in made.get("aside") or []
        if c in made["columns"]
    }
    rows = [
        [
            f"*{v}*" if n in aside and v not in (None, "") else v
            for n, v in enumerate(row)
        ]
        for row in made["rows"]
    ]
    out = markdown_table(made["columns"], rows)
    return out + ("\n\n" + "\n".join(f"- {n}" for n in notes) if notes else "")


def _worst_line(run: dict) -> str:
    """``5 targets, worst resonator_1_freq -2.50 %``: the brief's result."""
    offs = []
    for t in run["targets"]:
        reached, goal = _last(t.get("values") or []), t.get("target")
        try:
            offs.append((abs(float(reached) / float(goal) - 1), t))
        except (TypeError, ValueError, ZeroDivisionError):
            continue
    if not offs:
        return ""
    _, worst = max(offs, key=lambda o: o[0])
    count = len(run["targets"])
    return (
        f"{count} target{'s' if count != 1 else ''}, worst "
        f"{worst.get('parameter', '')} "
        f"{_off(_last(worst.get('values') or []), worst.get('target'))}"
    )


#: Outputs that say how a study went, not what it measured: its status,
#: checks and sweep points say the same, so a table of results skips them.
_BOOKKEEPING = {
    "about",
    "iterations_in_final_analysis",
    "iterations_note",
    "modes_checked",
    "modes_swapped",
    "off_target",
    "on_target",
    "points",
    "points_done",
    "simulation_only",
    "solves",
    "started_from",
    "unconverged",
    "unjudged",
    "units",
}


def _measured_outputs(run: dict) -> list[tuple[str, Any]]:
    """What the study measured, by name: its outputs without the
    bookkeeping (all of them, when it has nothing else)."""
    found = sorted(run["outputs"].items())
    return [(k, v) for k, v in found if k not in _BOOKKEEPING] or found


def _outputs_line(run: dict) -> str:
    """The brief's result of a study without targets of its own: each
    output its analysis judged, against its target; else what it
    measured, each value with its unit -- of that, what the project has
    a parameter target for, when it has for any, and how many more."""
    judged = {
        k: j for k, j in sorted((run.get("judged") or {}).items()) if _judged_text(j)
    }
    if judged:
        values = run.get("values") or {}
        return "; ".join(
            f"{k} {_output_text(values.get(k))}, {_judged_text(j)}"
            for k, j in judged.items()
        )
    measured = _measured_outputs(run)
    wanted = _target_names(run)
    shown = [(k, v) for k, v in measured if k in wanted] or measured
    more = len(measured) - len(shown)
    return (
        "; ".join(f"{k} {_value(run, k, v)}" for k, v in shown)[:400]
        + (f" (and {more} more in the full report)" if more else "")
        or run["message"]
    )


def _target_names(run: dict) -> set[str]:
    """The names the project has parameter targets for: of what a study
    measured, what the design asks for."""
    hook = getattr(run.get("_backend"), "parameter_targets", None)
    try:
        return set(hook()) if hook is not None else set()
    except Exception:  # noqa: BLE001 -- every output is shown instead
        return set()


def _output_text(item: Any) -> str:
    """``12.164 ± 0.008 MHz``: an analysis output for a line of text."""
    if not isinstance(item, dict):
        return _num(item)
    return _readable(item.get("value"), item.get("unit"), item.get("error"))


def _points(folder: Path) -> list[dict]:
    """A sweep study's point records (``points.json``), [] for another."""
    from .sweep import POINTS_FILE

    path = Path(folder) / POINTS_FILE
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError):
        return []
    return data if isinstance(data, list) else []


def _measured(point: dict) -> str:
    """A point's mode frequencies in GHz, or its message when it failed."""
    if point.get("status") != "done":
        return str(point.get("message", ""))
    params = point.get("parameters") or {}
    freqs = sorted(
        v
        for k, v in params.items()
        if str(k).endswith("_freq") and isinstance(v, (int, float))
    )
    return ", ".join(f"{f / 1e9:.5f}" for f in freqs) + (" GHz" if freqs else "")


def _with_error(item: Any) -> str:
    """``12.16 ± 0.36 MHz``: an analysis output as it was declared."""
    if not isinstance(item, dict):
        return _num(item)
    text = _num(item.get("value"))
    error = item.get("error")
    if isinstance(error, (int, float)) and not isinstance(error, bool):
        text += f" ± {error:.3g}"
    if item.get("unit"):
        text += f" {item['unit']}"
    return text


def _judged_text(judged: Any) -> str:
    """``+3.1% ± 3.1% (tol 5%)``, ✗ when off; empty when not judged."""
    if not isinstance(judged, dict):
        return ""
    if judged.get("kind") == "rel":
        text = f"{judged['deviation'] * 100:+.1f}%"
        if judged.get("error") is not None:
            text += f" ± {judged['error'] * 100:.1f}%"
        text += f" (tol {judged['tolerance'] * 100:g}%)"
    else:
        text = f"{judged['deviation']:+.4g}"
        if judged.get("error") is not None:
            text += f" ± {judged['error']:.3g}"
        text += f" (tol {judged['tolerance']:.3g})"
    return text + ("" if judged.get("ok") else " ✗")


def _value(run: dict, parameter: str, value: Any) -> str:
    if value is None:
        return ""
    hook = getattr(run["_backend"], "report_value", None)
    if hook is not None:
        try:
            return str(hook(parameter, value))
        except Exception:  # noqa: BLE001 -- shown plain instead
            pass
    return _num(value)


def _num(value: Any) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{value:.6g}"
    return str(value)


def _last(values: list) -> Any:
    found = [v for v in values if v is not None]
    return found[-1] if found else None


def _off(value: Any, target: Any) -> str:
    try:
        if value is None or not target:
            return ""
        return f"{(float(value) / float(target) - 1) * 100:+.2f} %"
    except (TypeError, ValueError):
        return ""
