"""Sweep studies: one study solved at a list of values.

A sweep is a run setting of an ordinary study, in its ``job.yaml``::

    settings:
      sweep:
        design_var_length_resonator_RF1: [8177um, 8197um, 8217um]
        design_var_length_resonator_RO1: [3026um, 3026um, 3027um]

Lists are stepped together (point i takes entry i of every list). An
entry may be an ``=`` expression with units (``expressions.py``), or a
whole list one ``"=linspace(a, b, n)"`` with ``n`` a literal integer.
The points are fixed when the study starts and each value is converted
to the unit of its variable in the store; a bare number for a
variable with a unit is refused. The runner solves one point after another (``runner.py``), each in
``point_NN/`` of the study's folder, and keeps every point's record in
``points.json`` -- the records an analysis of the sweep reads.
"""

from __future__ import annotations

import ast
import json
import shutil
from pathlib import Path
from typing import Any

from . import units as u
from .expressions import Expression, ExpressionError

#: A sweep study's per-point records, in its folder.
POINTS_FILE = "points.json"
#: The setting.
SETTING = "sweep"
#: A study's time limit in hours, the engine's other own setting: its
#: worker is ended when it passes (runner.py).
TIMEOUT = "timeout_hours"


def timeout_problems(settings: dict) -> list[str]:
    """What is wrong with the time limit in a study's settings: it is a
    number of hours (none or 0: no limit)."""
    hours = settings.get(TIMEOUT)
    try:
        if hours is None or 0 <= float(hours) < float("inf"):
            return []
    except (TypeError, ValueError):
        pass
    return [f"{TIMEOUT} must be a number of hours (such as 2.5), not {hours!r}"]


def point_dir(n: int) -> str:
    return f"point_{n:02d}"


def _linspace(text: str):
    """``(a, b, n)`` texts of a ``linspace(a, b, n)``, or None."""
    try:
        node = ast.parse(text, mode="eval").body
    except SyntaxError:
        return None
    if not (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "linspace"
    ):
        return None
    if len(node.args) != 3 or node.keywords:
        raise ExpressionError(f"linspace takes (a, b, n), in {text!r}")
    n = node.args[2]
    if not (
        isinstance(n, ast.Constant)
        and isinstance(n.value, int)
        and not isinstance(n.value, bool)
        and n.value >= 2
    ):
        raise ExpressionError(
            f"linspace's n must be a literal integer >= 2, in {text!r}"
        )
    return ast.unparse(node.args[0]), ast.unparse(node.args[1]), n.value


def _items(entry) -> tuple[list, tuple | None]:
    """A list's entries, or ``([], (a, b, n))`` for a ``linspace``."""
    if isinstance(entry, str) and entry.startswith("="):
        found = _linspace(entry[1:])
        if found is None:
            raise ExpressionError(
                f"a whole sweep list as one expression must be "
                f"=linspace(a, b, n), not {entry!r}"
            )
        return [], found
    if not isinstance(entry, list) or not entry:
        raise ExpressionError(f"a sweep list must be a non-empty list, not {entry!r}")
    return list(entry), None


def problems(sweep: Any) -> list[str]:
    """What is wrong with a ``sweep`` setting, without values: its form,
    every expression's syntax, lists of one length."""
    if not isinstance(sweep, dict) or not sweep:
        return ["sweep must map design variables to lists of values"]
    out: list[str] = []
    lengths = {}
    for var, entry in sweep.items():
        try:
            items, space = _items(entry)
            if space:
                for text in space[:2]:
                    Expression(text, units=True)
                lengths[var] = space[2]
                continue
            for item in items:
                if isinstance(item, str) and item.startswith("="):
                    Expression(item[1:], units=True)
                else:
                    u.parse_quantity(item)
            lengths[var] = len(items)
        except (ExpressionError, u.UnitError) as exc:
            out.append(f"sweep: {var}: {exc}")
    if len(set(lengths.values())) > 1:
        out.append(
            "sweep: the lists are stepped together and must be of one length: "
            + ", ".join(f"{k} {n}" for k, n in lengths.items())
        )
    return out


def count(sweep: dict) -> int:
    """How many points (the setting must check out)."""
    entry = next(iter(sweep.values()))
    items, space = _items(entry)
    return space[2] if space else len(items)


def expressions(sweep: dict, units_of: dict[str, str]) -> list[tuple]:
    """``(where, text, unit)`` of every expression, for the check before
    the study runs."""
    out = []
    for var, entry in sweep.items():
        try:
            items, space = _items(entry)
        except ExpressionError:
            continue
        unit = units_of.get(var, "")
        if space:
            out += [
                (f"sweep: {var}", space[0], unit),
                (f"sweep: {var}", space[1], unit),
            ]
            continue
        for i, item in enumerate(items, 1):
            if isinstance(item, str) and item.startswith("="):
                out.append((f"sweep: {var}[{i}]", item[1:], unit))
    return out


def points(
    sweep: dict,
    p: dict,
    v: dict,
    r: dict,
    p_units: dict,
    sources: dict | None = None,
) -> list[dict[str, str]]:
    """Every point's values, ``[{var: "8222.8 um", ...}, ...]``, each in
    the unit of its variable in ``v`` (the store as the study runs).

    Raises:
        ExpressionError: For a bad expression, units that do not fit,
            lists of different lengths, or results from different chips.
    """
    from .resolve import same_values

    bad = problems(sweep)
    if bad:
        raise ExpressionError("; ".join(bad))
    columns: dict[str, list[str]] = {}
    for var, entry in sweep.items():
        try:
            _, unit = u.parse_quantity(v.get(var, 0))
        except u.UnitError:
            unit = u.DIMENSIONLESS
        target = unit.name

        def value_of(text_or_item, where=var, target=target):
            if isinstance(text_or_item, str) and text_or_item.startswith("="):
                expression = Expression(text_or_item[1:], units=True)
                same_values(expression, sources or {}, swept=tuple(sweep))
                try:
                    return expression.to_unit(target, p, v, r, p_units)
                except ExpressionError as exc:
                    raise ExpressionError(f"sweep: {where}: {exc}") from exc
            try:
                number, given = u.parse_quantity(text_or_item)
                if given.dimensionless:
                    return number  # a bare number takes the store's unit
                return u.convert(number, given, target)
            except u.UnitError as exc:
                raise ExpressionError(f"sweep: {where}: {exc}") from exc

        items, space = _items(entry)
        if space:
            a, b = value_of("=" + space[0]), value_of("=" + space[1])
            n = space[2]
            numbers = [a + (b - a) * i / (n - 1) for i in range(n)]
        else:
            numbers = [value_of(item) for item in items]
        columns[var] = [f"{x:.12g} {target}".strip() for x in numbers]
    n = count(sweep)
    return [{var: column[i] for var, column in columns.items()} for i in range(n)]


def make_point(
    study: Path,
    n: int,
    values: dict[str, str],
    files: list[str],
    values_file: str,
    params_file: str = "",
) -> Path:
    """``point_NN/`` of a started study: its files **as queued**
    (``inputs/``), so the point's own ``=`` values are filled in with the
    point's values when it is resolved, and its values file: the study's
    values as resolved, with the point's on top."""
    if not values_file:
        raise ValueError("the backend names no file of a study's own values")
    study = Path(study)
    queued = study / "inputs"
    source = queued if queued.is_dir() else study
    folder = study / point_dir(n)
    if folder.exists():
        _remove_tree(folder)
    folder.mkdir()
    for name in files:
        if name != values_file and (source / name).is_file():
            shutil.copy2(source / name, folder / name)
    resolved = study / values_file
    current = json.loads(resolved.read_text("utf-8")) if resolved.exists() else {}
    path = folder / values_file
    path.write_text(json.dumps({**current, **values}, indent=4), encoding="utf-8")
    if params_file and (study / params_file).is_file():
        # The study's parameter targets as it resolved them (an edit of the
        # project's mid-sweep must not reach later points), with its own
        # "=" values as queued, to fill in with the point's values.
        import yaml

        ran = yaml.safe_load((study / params_file).read_text("utf-8")) or {}
        as_queued = source / params_file
        given = (
            yaml.safe_load(as_queued.read_text("utf-8")) or {}
            if as_queued.is_file()
            else {}
        )
        own = {
            k: v for k, v in given.items() if isinstance(v, str) and v.startswith("=")
        }
        (folder / params_file).write_text(
            yaml.safe_dump({**ran, **own}, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
    return folder


def _remove_tree(folder: Path, tries: int = 30) -> None:
    """Remove a folder, waiting out Windows holding one of its files."""
    import time

    for attempt in range(tries):
        try:
            shutil.rmtree(folder)
            return
        except PermissionError:
            if attempt == tries - 1:
                raise
            time.sleep(0.2)


def write_points(study: Path, records: list[dict]) -> None:
    """``points.json``, rewritten after every point (a stopped or
    killed sweep keeps the points it finished)."""
    from . import state as st

    st.write_json(Path(study) / POINTS_FILE, st.finite(records), 30.0)
