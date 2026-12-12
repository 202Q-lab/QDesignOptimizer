"""What a DesignAnalysis keeps of each simulation of its MiniStudy besides
its results, given an output folder (``DesignAnalysis(output_folder=...)``).

One folder for each simulation, the capacitance and scattering studies
numbered as the MiniStudy lists them (from 1); ``<n>`` is the iteration:

* ``eigenmode/`` -- ``model_<n>.png``, ``field_<mode>_<n>.png``,
  ``passes_<n>.svg`` (and ``.json``), ``results_<n>.csv`` (each mode's
  frequency, quality factor and kappa), and with junctions ``chi_<n>.csv``
  and ``participation_<n>.csv`` (EPR), with surface properties
  ``surface_participation_<n>.csv``;
* ``capacitance/<k>/`` -- ``model_<n>.png``, ``passes_<n>.svg``,
  ``matrix_<n>.csv`` (the capacitance matrix, fF) and ``result_<n>.json``
  (what the study worked out from it: a kappa, a T1 limit);
* ``scattering/<k>/`` -- ``model_<n>.png`` and ``passes_<n>.svg`` (the S
  curve with its fit is kept by the orchestrator, ``S_<mode>_<n>.png``).

Each folder also has

* ``study.yaml`` -- which simulation it is: its kind, its place in the
  MiniStudy, its class and its settings, and ``runs: false`` with
  ``why_not`` for one the MiniStudy lists but does not run;
* ``notes.txt`` -- a line for each file of an iteration that was not
  saved (Ansys's picture export fails now and then), so a missing file is
  not mistaken for one never meant to be there; ``study.log`` says why.

Nothing here raises: a file not kept must not fail the simulation.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Iterable

from qdesignoptimizer.logger import log

EIGENMODE_FOLDER = "eigenmode"
CAPACITANCE_FOLDER = "capacitance"
SCATTERING_FOLDER = "scattering"
STUDY_FILE = "study.yaml"
NOTES_FILE = "notes.txt"

#: What a capacitance study works out from its matrix, kept beside it.
CAPACITANCE_RESULTS = ("kappa", "t1_limit_due_to_decay_into_charge_line")

_NUMBERED = re.compile(r"_(\d+)$")


def _plain(value: Any) -> Any:
    """``value`` as YAML can write it, or ``_SKIP``: numbers, text, and
    lists and dicts of them (tuples as lists)."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if type(value).__module__ == "numpy" and hasattr(value, "item"):
        return value.item()
    if isinstance(value, (list, tuple)):
        items = [_plain(v) for v in value]
        return _SKIP if any(v is _SKIP for v in items) else items
    if isinstance(value, dict):
        items = {str(k): _plain(v) for k, v in value.items()}
        return _SKIP if any(v is _SKIP for v in items.values()) else items
    return _SKIP


_SKIP = object()


def settings(obj: Any) -> dict:
    """An object's settings: its public attributes that are plain values
    (``_plain``), set ones only; what it computes later starts as None and
    is left out."""
    out = {}
    for name, value in sorted(vars(obj).items()):
        if name.startswith("_") or value is None or callable(value):
            continue
        plain = _plain(value)
        if plain is not _SKIP:
            out[name] = plain
    return out


def write_study(
    folder: str,
    simulation: str,
    obj: Any,
    number: int | None = None,
    why_not: str = "",
) -> None:
    """``study.yaml`` in ``folder``: which simulation it is (see the
    module's doc)."""
    import yaml

    data: dict[str, Any] = {"simulation": simulation}
    if number is not None:
        data["number"] = number
    data["class"] = f"{type(obj).__module__}.{type(obj).__qualname__}"
    data["runs"] = not why_not
    if why_not:
        data["why_not"] = why_not
    data["settings"] = settings(obj)
    try:
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, STUDY_FILE), "w", encoding="utf-8") as out:
            yaml.safe_dump(data, out, sort_keys=False, allow_unicode=True)
    except Exception as error:  # noqa: BLE001 -- not the simulation
        log.warning("No %s written to %s: %s", STUDY_FILE, folder, error)


def write_table(path: str | None, table: Any) -> str | None:
    """A pandas table as CSV at ``path``; the path, or None (no path, no
    table, or writing failed)."""
    if not path or table is None:
        return None
    try:
        table.to_csv(path)
    except Exception as error:  # noqa: BLE001 -- not the simulation
        log.warning("No table written to %s: %s", path, error)
        return None
    return path


def write_json(path: str | None, data: dict) -> str | None:
    """``data`` as JSON at ``path``; the path, or None."""
    if not path or not data:
        return None
    try:
        with open(path, "w", encoding="utf-8") as out:
            json.dump(data, out, indent=2, default=float)
            out.write("\n")
    except Exception as error:  # noqa: BLE001 -- not the simulation
        log.warning("Nothing written to %s: %s", path, error)
        return None
    return path


def capacitance_result(study: Any) -> dict:
    """What a capacitance study worked out from its matrix
    (``CAPACITANCE_RESULTS``), the ones it has."""
    out = {}
    for name in CAPACITANCE_RESULTS:
        value = getattr(study, name, None)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            out[name] = float(value)
    return out


def note_missing(paths: Iterable[str | None], iteration: int) -> None:
    """A line in the ``notes.txt`` beside each of ``paths`` that does not
    exist: that file of iteration ``iteration`` was not saved."""
    for path in paths:
        if not path or os.path.exists(path):
            continue
        try:
            with open(
                os.path.join(os.path.dirname(path), NOTES_FILE), "a", encoding="utf-8"
            ) as out:
                out.write(
                    f"iteration {iteration}: {os.path.basename(path)} was not "
                    "saved; study.log says why\n"
                )
        except OSError as error:
            log.warning("No note of the missing %s: %s", path, error)


def highest_number(folder: str | None) -> int:
    """The highest iteration a file under ``folder``'s simulation folders
    is numbered with (``model_3.png`` -> 3); 0 for none."""
    if not folder:
        return 0
    highest = 0
    for sub in (EIGENMODE_FOLDER, CAPACITANCE_FOLDER, SCATTERING_FOLDER):
        root = Path(folder, sub)
        if not root.is_dir():
            continue
        for path in root.rglob("*"):
            match = _NUMBERED.search(path.stem)
            if match and path.is_file():
                highest = max(highest, int(match.group(1)))
    return highest
