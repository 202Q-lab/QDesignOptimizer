"""Results of other studies (``r``) when a study starts.

The runner reads, for every study a starting one needs, its latest
successful run's declared outputs (``results_for``) and puts them on the
job (``job.results``, ``job.result_sources``); the backend fills in the
study's ``=`` values with them (``fill``). What was read, and from which
run, goes to ``resolved/r.json``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from . import state as st
from .expressions import Expression, ExpressionError
from .job import load_job

#: What a starting study read of other studies, in its ``resolved/``.
R_FILE = "r.json"


def results_for(project, job) -> tuple[dict, dict]:
    """``(results, sources)`` for a starting study: ``results`` is
    ``{name: {output: {"value", "unit", "error"}}}`` of the latest
    successful run of every study it needs (by its name in
    ``needs_named``, and by its id); ``sources`` is ``{name: {"run":
    folder name, "design_variables": {...}, "swept": [...]}}`` (what
    it swept, if it did)."""
    names = _names(project, job)
    values_file = getattr(project.backend, "values_file", None)
    results: dict[str, dict] = {}
    sources: dict[str, dict] = {}
    for name, need in names.items():
        runs = [
            p for p in project.runs_of(need) if st.result_of(p).get("status") == st.DONE
        ]
        if not runs:
            continue
        run = runs[-1]
        results[name] = outputs_of(run, project.words)
        variables = {}
        if values_file:
            for place in (run / "resolved" / values_file, run / values_file):
                if place.exists():
                    try:
                        variables = json.loads(place.read_text("utf-8"))
                    except (OSError, ValueError):
                        variables = {}
                    break
        try:
            swept = sorted(load_job(run, project.words).settings.get("sweep") or {})
        except Exception:  # noqa: BLE001
            swept = []
        sources[name] = {
            "run": run.name,
            "design_variables": variables,
            "swept": swept,
        }
    return results, sources


def _names(project, job) -> dict[str, str]:
    """``{name: study id}`` a study reads: its needs by id and by name;
    a needed loop (``L03``) gives its latest run of each entry as
    ``L03.<entry>``."""
    from .loop import is_loop_id, results

    names = {}
    for need in job.needs:
        if is_loop_id(need):
            names.update(results(project, need))
        else:
            names[need] = need
    names.update(job.needs_named or {})
    return names


def outputs_of(run: Path, words) -> dict[str, dict]:
    """A completed run's declared outputs with their values: an
    analysis' from ``values``, the solve's from ``outputs`` in the unit
    its declaration gives."""
    record = st.result_of(run)
    try:
        declared = load_job(run, words).declared_outputs
    except Exception:  # noqa: BLE001 -- a job.yaml that cannot be read
        declared = {}
    # An analysis that did not hold (a reanalysis, say) is not a result.
    values = dict(record.get("values") or {}) if record.get("analysis_ok", True) else {}
    outputs = record.get("outputs") or {}
    held = record.get("analysis_ok", True)
    for name, spec in declared.items():
        if name in values or name not in outputs:
            continue
        if spec.get("analysis") and not held:
            continue  # the analysis' own outputs, from a run that did not hold
        values[name] = {
            "value": outputs[name],
            "unit": spec.get("unit", ""),
            "error": None,
        }
    return values


def declared_units(project, job) -> dict[str, dict[str, Any]]:
    """``{name: {output: unit}}`` of every study ``job`` needs, from
    their declarations -- queued, on hold or run -- for checking ``r``
    before anything runs."""
    names = _names(project, job)
    out = {}
    for name, need in names.items():
        declared = None
        for queue in (project.queue, project.hold):
            folder = queue.folder(need)
            if folder.is_dir():
                try:
                    declared = load_job(folder, project.words).declared_outputs
                except Exception:  # noqa: BLE001
                    declared = None
                break
        if declared is None:
            runs = project.runs_of(need)
            if runs:
                try:
                    declared = load_job(runs[-1], project.words).declared_outputs
                except Exception:  # noqa: BLE001
                    declared = None
        if declared is not None:
            out[name] = {k: v.get("unit", "") for k, v in declared.items()}
    return out


def same_values(expression: Expression, sources: dict, swept=()) -> None:
    """Refuse an expression that reads ``r`` from two or more studies
    whose runs differ in a design value they share (apart from
    ``swept`` ones): their results must describe the same chip.

    Raises:
        ExpressionError: Naming the variables that differ.
    """
    entries = sorted({entry for entry, _ in expression.results})
    if len(entries) < 2:
        return
    first, *rest = entries
    base = (sources.get(first) or {}).get("design_variables") or {}
    for other in rest:
        values = (sources.get(other) or {}).get("design_variables") or {}
        # A sweep's own variables differ by point: not compared.
        skip = (
            set(swept)
            | set((sources.get(first) or {}).get("swept") or [])
            | set((sources.get(other) or {}).get("swept") or [])
        )
        differ = sorted(
            k
            for k in set(base) & set(values)
            if k not in skip and str(base[k]) != str(values[k])
        )
        if differ:
            shown = ", ".join(f"{k}: {base[k]} / {values[k]}" for k in differ[:5])
            raise ExpressionError(
                f"{expression.text!r} reads {first} and {other}, which ran with "
                f"different design values ({shown}): they describe different "
                "chips"
            )


def fill(
    values: dict[str, Any],
    p: dict[str, Any],
    v: dict[str, Any],
    results: dict,
    sources: dict,
    p_units: dict[str, str | None],
    unit_of: Callable[[str], str | None],
    where: str,
) -> dict[str, Any]:
    """``values`` with each ``=`` expression filled in, with units, in
    the unit of what it sets (``unit_of(name)``).

    Raises:
        ExpressionError: For a bad expression, a missing result, units
            that do not fit, or results from different chips.
    """
    out = dict(values)
    for name, value in values.items():
        if not (isinstance(value, str) and value.startswith("=")):
            continue
        expression = Expression(value[1:], units=True)
        same_values(expression, sources)
        try:
            out[name] = expression.to_unit(unit_of(name), p, v, results, p_units)
        except ExpressionError as exc:
            raise ExpressionError(f"{where}: {name}: {exc}") from exc
    return out


def write_record(folder: Path, results: dict, sources: dict) -> None:
    """``resolved/r.json``: what a study read of other studies, and from
    which runs (after ``snapshot_resolved``, which starts ``resolved/``
    afresh)."""
    if not results:
        return
    st.write_json(
        Path(folder) / "resolved" / R_FILE,
        {
            "results": results,
            "runs": {k: v.get("run", "") for k, v in sources.items()},
        },
    )
