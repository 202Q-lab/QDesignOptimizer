"""What a DesignAnalysis keeps of each simulation of its MiniStudy besides
its results, given an output folder (``DesignAnalysis(output_folder=...)``).

One folder for each simulation, the capacitance and scattering studies
numbered as the MiniStudy lists them (from 1); ``<n>`` is the iteration:

* ``eigenmode/`` -- ``model_<n>.png``, ``<mode>_field_<n>.png``,
  ``passes_<n>.svg`` (and ``.json``), ``results_<n>.csv`` (each mode's
  frequency, quality factor and kappa), and with junctions
  ``chi_MHz_<n>.csv`` and ``participation_<n>.csv`` (EPR), with surface
  properties ``surface_participation_<n>.csv``, the modes by name;
* ``capacitance/<k>/`` -- ``model_<n>.png``, ``passes_<n>.svg``,
  ``matrix_fF_<n>.csv`` (the capacitance matrix) and ``result_<n>.json``
  (what the study worked out from it, its unit in its name: ``kappa_Hz``,
  ``t1_limit_due_to_decay_into_charge_line_s``; ``{}`` for a study that
  works out nothing more);
* ``scattering/<k>/`` -- ``model_<n>.png``, ``passes_<n>.svg`` and
  ``result_<n>.json`` (the sweep, and QDO's fit: the kappa it used); the
  orchestrator adds the S curve with a fit drawn over it,
  ``S_<mode>_<n>.png``.

``<n>`` is the iteration: the number of the DesignAnalysis's iteration,
or past every file already there when another DesignAnalysis wrote into
the folder before (see ``DesignAnalysis._output_iteration``); the
iteration's results carry it as ``output_iteration``.

Each folder also has

* ``study.yaml`` -- which simulation it is: its kind, its place in the
  MiniStudy, its class and its settings as the study began (an object
  among them as its class and its own settings), and ``runs: false`` with
  ``why_not`` for one the MiniStudy lists but does not run;
* ``notes.txt`` -- ``iteration <n>: started`` and ``... done`` for each
  iteration, ``... abandoned, not in the results (<error>)`` where an
  iteration failed after it started (one started with neither was cut
  off), and a line for each
  file of an iteration that was not saved (Ansys's picture export fails
  now and then) or is not made, and why; ``study.log`` says more.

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
#: What a study holds after a solve: results, not settings.
RESULTS = CAPACITANCE_RESULTS + (
    "capacitance_matrix_fF",
    "mode_capacitances_matrix_fF",
    "Sij",
)

_NUMBERED = re.compile(r"_(\d+)$")


#: How deep ``_plain`` follows lists, dicts and objects; deeper (or a
#: container that holds itself) is written as text.
MAX_DEPTH = 8


def _text(value: Any) -> str:
    """``str(value)``, or its type's name if that raises."""
    try:
        return str(value)
    except Exception:  # noqa: BLE001 -- a broken __str__
        return f"<{type(value).__name__}>"


def _plain(value: Any, depth: int = 0) -> Any:
    """``value`` as YAML writes it: numbers, text, lists and dicts of them
    (tuples as lists); an enum as its value; an object as its class and
    its own settings; anything else, or deeper than ``MAX_DEPTH``, as its
    text."""
    import enum

    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if depth > MAX_DEPTH:
        return _text(value)
    if isinstance(value, enum.Enum):
        return _plain(value.value, depth)
    if type(value).__module__ == "numpy" and hasattr(value, "item"):
        try:
            return value.item()
        except ValueError:  # an array
            return [_plain(v, depth + 1) for v in value.tolist()]
    if isinstance(value, (list, tuple, set)):
        return [_plain(v, depth + 1) for v in value]
    if isinstance(value, dict):
        return {str(k): _plain(v, depth + 1) for k, v in value.items()}
    if hasattr(value, "__dict__") and depth < 4:
        return {
            "class": f"{type(value).__module__}.{type(value).__qualname__}",
            **settings(value, depth + 1),
        }
    return _text(value)


def settings(obj: Any, depth: int = 0, skip: Iterable[str] = ()) -> dict:
    """An object's settings: its public attributes (``_plain``), not the
    functions it was handed (a render function), not what a solve fills in
    (``RESULTS``), not those still unset (None) and not ``skip``."""
    out = {}
    skip = set(skip)
    for name, value in sorted(vars(obj).items()):
        if (
            name.startswith("_")
            or name in RESULTS
            or name in skip
            or value is None
            or callable(value)
        ):
            continue
        out[name] = _plain(value, depth)
    return out


def file_name(name: Any) -> str:
    """``name`` as a part of a file name: letters, digits, ``-`` and ``_``
    kept, anything else made ``_`` -- a ``.`` would be taken for a
    suffix, and ``( ) # %`` break a report's links; ``qubit-1`` and
    ``qubit_1`` stay apart."""
    return re.sub(r"[^0-9A-Za-z_-]", "_", str(name)) or "_"


def note(folder: str | None, line: str) -> None:
    """``line`` added to ``notes.txt`` in ``folder``."""
    if not folder:
        return
    try:
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, NOTES_FILE), "a", encoding="utf-8") as out:
            out.write(line.rstrip("\n") + "\n")
    except OSError as error:
        log.warning("No note written to %s: %s", folder, error)


def write_study(
    folder: str,
    simulation: str,
    obj: Any,
    number: int | None = None,
    why_not: str = "",
    iteration: int | None = None,
    skip: Iterable[str] = (),
    chained: dict | None = None,
    rendered_with: dict | None = None,
    also: dict | None = None,
) -> None:
    """``study.yaml`` in ``folder``: which simulation it is (see the
    module's doc), as the study began: one already there is kept. When
    the simulation from ``iteration`` on is not the one it describes (a
    later DesignAnalysis in the same folder), ``notes.txt`` says what
    differs. ``skip``: settings kept elsewhere; ``chained``: the folders
    of the studies chained to it (the eigenmode solve's capacitance and
    scattering studies, each with a ``study.yaml`` of its own);
    ``rendered_with``: the arguments the design is rendered with for it
    (a scattering study's own over the eigenmode's); ``also``: more of what
    the simulation is, not a setting of the object (the fine mesh a
    ``MeshingMap`` gives)."""
    import yaml

    try:
        data: dict[str, Any] = {"simulation": simulation}
        if number is not None:
            data["number"] = number
        data["class"] = f"{type(obj).__module__}.{type(obj).__qualname__}"
        data["runs"] = not why_not
        if why_not:
            data["why_not"] = why_not
        data["settings"] = settings(obj, skip=skip)
        if chained:
            data["chained"] = chained
        if rendered_with is not None:
            data["rendered_with"] = _plain(dict(rendered_with))
        for key, value in (also or {}).items():
            data[key] = _plain(value)
        path = os.path.join(folder, STUDY_FILE)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as kept:
                before = yaml.safe_load(kept) or {}
            changed = _differences(before, data)
            if changed:
                note(
                    folder,
                    f"iteration {iteration}: not as study.yaml says: "
                    + "; ".join(changed),
                )
            return
        os.makedirs(folder, exist_ok=True)
        with open(path, "w", encoding="utf-8") as out:
            yaml.safe_dump(data, out, sort_keys=False, allow_unicode=True)
    except Exception as error:  # noqa: BLE001 -- not the simulation
        log.warning("No %s written to %s: %s", STUDY_FILE, folder, error)


def _differences(before: dict, now: dict) -> list[str]:
    """What ``now`` (a ``study.yaml``'s data) sets otherwise than
    ``before``: ``name: old -> new``, settings by their own name."""
    old = {
        **before.get("settings", {}),
        **{k: v for k, v in before.items() if k != "settings"},
    }
    new = {
        **now.get("settings", {}),
        **{k: v for k, v in now.items() if k != "settings"},
    }
    # Through YAML, as the kept file was: tuples as lists, and so on.
    import yaml

    new = yaml.safe_load(yaml.safe_dump(new))
    return [
        f"{name}: {old.get(name)!r} -> {new.get(name)!r}"
        for name in sorted(set(old) | set(new))
        if old.get(name) != new.get(name)
        # Kept by an older version without it, and empty: nothing changed.
        and not (name not in old and new.get(name) in (None, {}, [], ""))
        and not _both_nan(old.get(name), new.get(name))
    ]


def _both_nan(a: Any, b: Any) -> bool:
    return isinstance(a, float) and isinstance(b, float) and a != a and b != b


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
    """``data`` as JSON at ``path`` (``{}`` too); the path, or None."""
    if not path or data is None:
        return None
    try:
        with open(path, "w", encoding="utf-8") as out:
            json.dump(data, out, indent=2, default=float)
            out.write("\n")
    except Exception as error:  # noqa: BLE001 -- not the simulation
        log.warning("Nothing written to %s: %s", path, error)
        return None
    return path


#: The unit of each of ``CAPACITANCE_RESULTS``, the end of its name in
#: ``result_<n>.json``.
CAPACITANCE_UNITS = {"kappa": "Hz", "t1_limit_due_to_decay_into_charge_line": "s"}


def capacitance_result(study: Any) -> dict:
    """What a capacitance study worked out from its matrix
    (``CAPACITANCE_RESULTS``), the ones it has, each named with its unit
    (``kappa_Hz``, ``t1_limit_due_to_decay_into_charge_line_s``)."""
    out = {}
    for name in CAPACITANCE_RESULTS:
        value = getattr(study, name, None)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            out[f"{name}_{CAPACITANCE_UNITS[name]}"] = float(value)
    return out


def same_file(a: str | None, b: str | None) -> bool:
    """Whether files ``a`` and ``b`` both exist and hold the same bytes."""
    if not a or not b:
        return False
    try:
        return Path(a).read_bytes() == Path(b).read_bytes()
    except OSError:
        return False


def note_missing(paths: Iterable[str | None], iteration: int) -> None:
    """A line in the ``notes.txt`` beside each of ``paths`` that does not
    exist: that file of iteration ``iteration`` was not saved."""
    for path in paths:
        if path and not os.path.exists(path):
            note(
                os.path.dirname(path),
                f"iteration {iteration}: {os.path.basename(path)} was not "
                "saved; study.log says why",
            )


def highest_number(folder: str | None) -> int:
    """The highest iteration a file under ``folder``'s simulation folders
    is numbered with (``model_3.png`` -> 3), or a ``notes.txt`` names
    (``iteration 3: started``, an iteration cut short before its first
    file); 0 for none."""
    if not folder:
        return 0
    highest = 0
    for sub in (EIGENMODE_FOLDER, CAPACITANCE_FOLDER, SCATTERING_FOLDER):
        root = Path(folder, sub)
        if not root.is_dir():
            continue
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            if path.name == NOTES_FILE:
                try:
                    text = path.read_text("utf-8")
                except OSError:
                    continue
                for found in re.findall(r"^iteration (\d+):", text, re.MULTILINE):
                    highest = max(highest, int(found))
                continue
            match = _NUMBERED.search(path.stem)
            if match:
                highest = max(highest, int(match.group(1)))
    return highest
