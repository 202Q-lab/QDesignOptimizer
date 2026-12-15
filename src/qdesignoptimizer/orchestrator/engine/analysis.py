"""Analyses: a study's results turned into named outputs with units.

A study names a function in its ``job.yaml``::

    analysis:
      function: qdesignoptimizer.orchestrator.analyses:anticrossing
      args: {var: design_var_length_resonator_RF1, near: 7.0e9, output: RO1_RF1_g}

``fn(records, **args)`` gets the study's records (one per iteration, or
per sweep point) and returns
``{"outputs": {...}, "pictures": [...], "ok": bool, "message": str,
"retry_with": {...}}``. An output is a number or
``{"value": ..., "error": ..., "unit": ...}``.

Its outputs are **declared** before it runs, beside the function: a
function ``<name>_outputs(args, units) -> {name: {"unit": ..., "error":
bool}}`` in the same module, or a dict ``fn.OUTPUTS``. ``units`` are the
design variables' units in the store the study is queued against. The
declaration is fixed in ``job.yaml`` when the study is queued; a run's
outputs are converted to it, and an output that is not declared (or a
declared one missing) fails the study, so a declaration cannot drift
from the code. A unit of ``None`` marks an output that is not a number
(a flag); ``""`` is dimensionless.

The backend runs analyses (``analyse``), where a project's own modules
are importable; this module is what every backend calls.
"""

from __future__ import annotations

import importlib
import inspect
import json
import math
import sys
from numbers import Real
from pathlib import Path
from typing import Any, TypeGuard

from . import units as u

#: The file of a study's records, one per iteration (written by the
#: backend's ``run``).
ITERATIONS_FILE = "iterations.json"


class AnalysisError(ValueError):
    """An analysis that cannot be named, loaded, declared or run."""


def read_records(folder: Path) -> list:
    """A study's records for its analysis: a sweep's points
    (``points.json``), else its iterations (``iterations.json``)."""
    from .sweep import POINTS_FILE

    folder = Path(folder)
    for name in (POINTS_FILE, ITERATIONS_FILE):
        if (folder / name).exists():
            return json.loads((folder / name).read_text("utf-8"))
    raise AnalysisError(f"{folder.name} has no {ITERATIONS_FILE} to analyse")


def spec_problems(analysis: Any) -> list[str]:
    """What is wrong with a study's ``analysis:`` mapping, without
    importing anything."""
    if not isinstance(analysis, dict):
        return ["analysis must be a mapping of function and args"]
    problems = []
    extra = sorted(set(analysis) - {"function", "args"})
    if extra:
        problems.append(f"analysis: unknown key(s) {extra}; allowed: function, args")
    function = analysis.get("function")
    if not isinstance(function, str) or function.count(":") != 1:
        problems.append(
            f"analysis: function {function!r} must be 'module:function' "
            "(qdesignoptimizer.orchestrator.analyses:anticrossing)"
        )
    if not isinstance(analysis.get("args") or {}, dict):
        problems.append("analysis: args must be a mapping")
    return problems


def load(function: str):
    """The function ``module:name`` names.

    Raises:
        AnalysisError: When the module or the function is not there.
    """
    module_name, _, name = str(function).partition(":")
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:  # noqa: BLE001 -- any import failure
        raise AnalysisError(
            f"analysis {function}: cannot import {module_name}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    fn = getattr(module, name, None)
    if not callable(fn):
        raise AnalysisError(f"analysis {function}: {module_name} has no {name}")
    return fn


def available(modules) -> list[dict[str, Any]]:
    """The analyses in ``modules``, for a form to pick from: ``{"function",
    "name", "about", "args": [{"name", "required", "default", "about",
    "kind", "example"}]}``. An analysis is a function that declares its
    outputs. What an argument is may be said beside it, in ``fn.ARGS``:
    ``{name: {"about", "kind", "example"}}`` -- kind ``variable`` (a design
    variable), ``parameter`` (a parameter target) or ``mapping``. A module
    that cannot be imported has none."""
    out = []
    for module_name in dict.fromkeys(modules):
        try:
            module = importlib.import_module(module_name)
        except Exception:  # noqa: BLE001 -- said when a study names it
            continue
        for name, fn in sorted(vars(module).items()):
            if (
                name.startswith("_")
                or not inspect.isfunction(fn)
                or fn.__module__ != module_name
                or not (
                    callable(getattr(module, f"{name}_outputs", None))
                    or isinstance(getattr(fn, "OUTPUTS", None), dict)
                )
            ):
                continue
            said = getattr(fn, "ARGS", None) or {}
            args = []
            for arg in list(inspect.signature(fn).parameters.values())[1:]:
                if arg.kind in (arg.VAR_POSITIONAL, arg.VAR_KEYWORD):
                    continue
                required = arg.default is arg.empty
                args.append(
                    {
                        "name": arg.name,
                        "required": required,
                        "default": None if required else _plain(arg.default),
                        "about": "",
                        "kind": "",
                        "example": "",
                        **dict(said.get(arg.name) or {}),
                    }
                )
            about = " ".join((inspect.getdoc(fn) or "").split("\n\n")[0].split())
            about = about.replace("``", "")
            out.append(
                {
                    "function": f"{module_name}:{name}",
                    "name": name,
                    "about": about,
                    "args": args,
                }
            )
    return out


def _plain(value):
    """A default as plain data (a backend may be in another process)."""
    return value if isinstance(value, (str, int, float, bool, list, dict)) else None


def declare(analysis: dict, store_units: dict[str, str]) -> dict[str, dict]:
    """The outputs an analysis gives, ``{name: {"unit": ..., "error":
    bool, "analysis": True}}``, from its ``<name>_outputs(args, units)``
    or its ``OUTPUTS``.

    Raises:
        AnalysisError: When it declares nothing, or a unit cannot be read.
    """
    problems = spec_problems(analysis)
    if problems:
        raise AnalysisError("; ".join(problems))
    fn = load(analysis["function"])
    args = dict(analysis.get("args") or {})
    module = sys.modules.get(fn.__module__)
    declarer = getattr(module, f"{fn.__name__}_outputs", None)
    if callable(declarer):
        try:
            raw = declarer(args, dict(store_units))
        except Exception as exc:  # noqa: BLE001 -- the user's code
            raise AnalysisError(
                f"analysis {analysis['function']}: declaring its outputs "
                f"raised {type(exc).__name__}: {exc}"
            ) from exc
    else:
        raw = getattr(fn, "OUTPUTS", None)
    if not isinstance(raw, dict) or not raw:
        raise AnalysisError(
            f"analysis {analysis['function']} declares no outputs: give it a "
            f"{fn.__name__}_outputs(args, units) or an OUTPUTS dict"
        )
    out = {}
    for name, item in raw.items():
        item = item if isinstance(item, dict) else {"unit": item}
        unit = item.get("unit", "")
        bad = u.check_unit(unit)
        if bad:
            raise AnalysisError(f"analysis {analysis['function']}: {name}: {bad}")
        out[str(name)] = {
            "unit": unit,
            "error": bool(item.get("error", False)),
            "analysis": True,  # given by the analysis, not the solve
        }
    return out


def store_units(values: dict[str, Any]) -> dict[str, str]:
    """``{design variable: unit}`` of a store's values (``"110.33 um"``:
    ``um``; a plain number: ``""``); a value that is not a quantity is
    left out."""
    out = {}
    for name, value in values.items():
        try:
            out[name] = u.parse_quantity(value)[1].name
        except u.UnitError:
            continue
    return out


def parse_tolerance(raw) -> tuple[str, float] | None:
    """A tolerance as ``(kind, value)``: a bare number is relative,
    ``{abs: ...}`` or ``{rel: ...}`` says which; None for none.

    Raises:
        AnalysisError: For anything else.
    """
    if raw is None:
        return None
    if isinstance(raw, dict) and len(raw) == 1:
        kind, value = next(iter(raw.items()))
    else:
        kind, value = "rel", raw
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            pass
    if kind not in ("rel", "abs") or not _number(value) or value <= 0:
        raise AnalysisError(
            f"tolerance {raw!r}: give a positive number (relative) or "
            "{abs: <number>} / {rel: <number>}"
        )
    return kind, float(value)


def _number(x) -> TypeGuard[float]:
    return isinstance(x, Real) and not isinstance(x, bool)


def run(
    analysis: dict, records: list, declared: dict[str, dict], folder: Path
) -> dict[str, Any]:
    """Run an analysis on a study's records.

    Returns:
        ``{"values": {name: {"value", "unit", "error"}}, "pictures":
        [...], "ok": bool, "message": str, "retry_with": {...} | None}``.
        ``ok`` is False, with the reason, for a run that failed, gave an
        undeclared output, missed a declared one, or gave one in a unit
        of another dimension.
    """
    fn = load(analysis["function"])
    try:
        raw = fn(records, **dict(analysis.get("args") or {}))
    except Exception as exc:  # noqa: BLE001 -- the user's code
        return _failed(f"raised {type(exc).__name__}: {exc}")
    if not isinstance(raw, dict):
        return _failed(f"returned {type(raw).__name__}, not a mapping")
    outputs = raw.get("outputs") or {}
    # A study's declaration also holds what its solve measures; the
    # analysis answers for its own outputs only.
    declared = {k: v for k, v in declared.items() if v.get("analysis")}
    problems = []
    extra = sorted(set(outputs) - set(declared))
    if extra:
        problems.append(f"gave outputs it does not declare: {extra}")
    values: dict[str, dict] = {}
    for name, spec in declared.items():
        if name not in outputs:
            if raw.get("ok", True):
                problems.append(f"gave no {name}")
            continue
        item = outputs[name]
        item = dict(item) if isinstance(item, dict) else {"value": item}
        unit = spec.get("unit", "")
        value, error = item.get("value"), item.get("error")
        if unit is not None:
            given = item.get("unit", unit)
            try:
                if _number(value):
                    value = u.convert(float(value), given, unit)
                if _number(error):
                    error = abs(u.convert(float(error), given, unit))
            except u.UnitError as exc:
                problems.append(f"{name}: {exc}")
                continue
            if value is not None and not _number(value):
                problems.append(f"{name} is not a number: {value!r}")
                continue
        known = _number(error) and math.isfinite(error)
        values[name] = {
            "value": value,
            "unit": unit,
            "error": error if known else None,
        }
        if spec.get("error") and not known:
            # Declared with an error and given none (a fit whose
            # covariance is not finite, say): never taken as resolved.
            values[name]["error_unknown"] = True
    folder = Path(folder)
    pictures: list[str] = []
    notes: list[str] = []
    # Figures the analysis made (matplotlib), saved into the study's folder.
    for name, figure in (raw.get("figures") or {}).items():
        try:
            figure.savefig(folder / name, dpi=120)
            pictures.append(str(folder / name))
        except Exception as exc:  # noqa: BLE001 -- a picture is not the result
            notes.append(f"no picture {name}: {exc}")
        finally:
            try:
                import matplotlib.pyplot as plt

                plt.close(figure)
            except Exception:  # noqa: BLE001
                pass
    for picture in raw.get("pictures") or []:
        path = Path(picture)
        pictures.append(str(path if path.is_absolute() else folder / path))
    ok = bool(raw.get("ok", True)) and not problems
    message = "; ".join([str(raw.get("message") or ""), *notes]).strip("; ")
    if problems:
        message = "; ".join([*problems, *([message] if message else [])])
    retry = raw.get("retry_with")
    return {
        "values": values,
        "pictures": pictures,
        "ok": ok,
        "message": message,
        "retry_with": dict(retry) if isinstance(retry, dict) and not ok else None,
    }


def _failed(why: str) -> dict[str, Any]:
    return {
        "values": {},
        "pictures": [],
        "ok": False,
        "message": why,
        "retry_with": None,
    }


def judge(
    values: dict[str, dict],
    params: dict[str, Any],
    tolerances: dict[str, tuple[str, float]],
    param_units: dict[str, str | None],
) -> dict[str, dict]:
    """Every output named like a parameter target, against it:
    ``{name: {"deviation", "error", "kind", "tolerance", "ok"}}`` --
    relative (fractions) or absolute (in the output's unit). An output
    whose target has no tolerance is left out."""
    out = {}
    for name, item in values.items():
        if name not in params or name not in tolerances:
            continue
        value, error = item.get("value"), item.get("error")
        unknown = bool(item.get("error_unknown")) or (
            _number(error) and not math.isfinite(error)
        )
        if unknown:
            error = None
        wanted = params[name]
        if not (_number(value) and _number(wanted)):
            continue
        unit, target_unit = item.get("unit"), param_units.get(name)
        if unit is not None and target_unit is not None:
            try:
                wanted = u.convert(float(wanted), target_unit, unit)
            except u.UnitError:
                continue
        kind, limit = tolerances[name]
        if kind == "abs" and unit is not None and target_unit is not None:
            limit = u.convert(limit, target_unit, unit)
        if kind == "rel":
            if not wanted:
                continue
            deviation = float(value) / float(wanted) - 1.0
            spread = abs(float(error) / float(wanted)) if _number(error) else None
        else:
            deviation = float(value) - float(wanted)
            spread = abs(float(error)) if _number(error) else None
        out[name] = {
            "deviation": deviation,
            "error": spread,
            "kind": kind,
            "tolerance": limit,
            "ok": abs(deviation) <= limit,
        }
        if unknown:
            out[name]["error_unknown"] = True
    return out


def judged_line(judged: dict[str, dict], values: dict[str, dict]) -> str:
    """``RO1_RF1_g -4.1% ± 3.0% (tol 5%)``, one per judged output."""
    parts = []
    for name, j in sorted(judged.items()):
        if j["kind"] == "rel":
            text = f"{name} {j['deviation'] * 100:+.1f}%"
            if j["error"] is not None:
                text += f" ± {j['error'] * 100:.1f}%"
            elif j.get("error_unknown"):
                text += " ± unknown"
            text += f" (tol {j['tolerance'] * 100:g}%)"
        else:
            unit = (values.get(name) or {}).get("unit") or ""
            text = f"{name} {j['deviation']:+.4g} {unit}".rstrip()
            if j["error"] is not None:
                text += f" ± {j['error']:.3g}"
            elif j.get("error_unknown"):
                text += " ± unknown"
            text += f" (tol {j['tolerance']:.3g} {unit})".replace(" )", ")")
        parts.append(text + ("" if j["ok"] else " (off)"))
    return ", ".join(parts)


def analyse_folder(
    folder: Path,
    analysis: dict,
    declared: dict[str, dict],
    records: list,
    params: dict[str, Any] | None = None,
    tolerances: dict[str, tuple[str, float]] | None = None,
    param_units: dict[str, str | None] | None = None,
) -> dict[str, Any]:
    """Run ``analysis`` on ``records`` and judge its outputs: what a
    backend's ``analyse`` returns. Adds ``judged`` and puts the judged
    line in front of the message."""
    result = run(analysis, records, declared, folder)
    judged = judge(result["values"], params or {}, tolerances or {}, param_units or {})
    result["judged"] = judged
    line = judged_line(judged, result["values"])
    if line:
        result["message"] = "; ".join(x for x in (line, result["message"]) if x)
    if result["retry_with"]:
        result["message"] += f" (retry with {result['retry_with']})"
    return result


def numbers(values: dict[str, dict], backend=None) -> dict[str, float]:
    """The plain numbers of declared outputs, for ``outputs`` in
    ``result.json``: one named like a parameter in that parameter's own
    unit (the backend's ``parameter_units``), as the solve gives it --
    an analysis may have given it in MHz."""
    hook = getattr(backend, "parameter_units", None)
    try:
        own = dict(hook(list(values)) or {}) if hook and values else {}
    except Exception:  # noqa: BLE001 -- the numbers as they are
        own = {}
    out = {}
    for name, item in values.items():
        if not _number(item.get("value")):
            continue
        value, unit = float(item["value"]), item.get("unit")
        if unit is not None and own.get(name) is not None:
            try:
                value = u.convert(value, unit, own[name])
            except u.UnitError:
                pass
        if math.isfinite(value):
            out[name] = value
    return out
