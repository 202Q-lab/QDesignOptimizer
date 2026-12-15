"""What a QDO study keeps of its own run, besides QDO's files.

* ``convergence.json`` / ``convergence.png`` -- every target parameter
  and its design variable, iteration by iteration, read from the
  analysis's ``optimization_results`` (``system_optimized_params`` and
  ``design_variables`` per iteration);
* ``preview.png`` in each simulation's folder (below) -- the
  simulation as the solve was about to draw it, once, before its first
  iteration, with the design variables the study started with
  (``qdo_preview``); its title and caption in ``preview.txt``;
* ``study.log`` -- every log line written while the study ran;
* one folder for each simulation of the MiniStudy, the capacitance and
  scattering studies numbered as its lists number them (from 1); ``<n>``
  is the iteration, and how each solve converged, pass by pass, is
  ``passes_<n>.svg`` (the numbers in ``passes_<n>.json``); each also has
  ``study.yaml`` (which simulation it is), ``notes.txt`` (each
  iteration started and done, files not saved or not made) and its
  numbers beside its pictures -- what QDO writes, see
  ``qdesignoptimizer.study_outputs``:

  * ``eigenmode/`` -- the model as Ansys drew it (``model_<n>.png``),
    each mode's electric field after the solve
    (``<mode>_field_<n>.png``), ``passes_<n>.svg``, ``results_<n>.csv``,
    ``chi_MHz_<n>.csv``, ``participation_<n>.csv``,
    ``surface_participation_<n>.csv``;
  * ``capacitance/<study>/`` -- ``model_<n>.png``, ``passes_<n>.svg``,
    ``matrix_fF_<n>.csv``, ``result_<n>.json``;
  * ``scattering/<study>/`` -- ``model_<n>.png``, ``passes_<n>.svg``,
    ``result_<n>.json`` (QDO's fit, the kappa used) and, written here,
    the S curve with a fit drawn over it (``S_<mode>_<n>.png``, the
    numbers in ``S_<mode>_<n>.csv``, the drawn fit's in
    ``S_<mode>_<n>_fit.json``);

* ``layout/`` -- the design as it ran last, as it would be made
  (``final.gds``), and a close-up of each Josephson junction drawn from
  that file (``jj_<component>.png``).

Imports matplotlib only inside functions (the backends import nothing
heavy at module scope).
"""

from __future__ import annotations

import base64
import contextlib
import json
import logging
import re
from pathlib import Path
from typing import Any, Iterator

CONVERGENCE_JSON = "convergence.json"
CONVERGENCE_PNG = "convergence.png"
PICTURES = "pictures"
#: A simulation's picture as drawn before the solve, in its folder.
PREVIEW_PNG = "preview.png"
PREVIEW_TXT = "preview.txt"
STUDY_LOG = "study.log"
EIGENMODE = "eigenmode"
CAPACITANCE = "capacitance"
SCATTERING = "scattering"
LAYOUT = "layout"
FINAL_GDS = "final.gds"
#: In ``layout/`` when building the final layout for a report failed:
#: reports do not try again until it is deleted.
NO_LAYOUT = "no_layout.txt"


def _number(value: Any) -> float | None:
    """A design variable's number (``"7020.5 um"`` -> 7020.5)."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    match = re.match(r"\s*([-+0-9.eE]+)", str(value))
    try:
        return float(match.group(1)) if match else None
    except ValueError:
        return None


def _unit(value: Any) -> str:
    match = re.match(r"\s*[-+0-9.eE]+\s*([A-Za-z]*)", str(value))
    return match.group(1) if match else ""


def convergence(analysis, targets: list, params: dict, parameter) -> dict:
    """Each target's parameter and design variable per iteration.

    Args:
        analysis: What the project's ``solve`` returned.
        targets: The study's OptTargets.
        params: The parameter targets the study ran against.
        parameter: ``parameter(target)`` -> the parameter name it chases.

    Returns:
        ``{"iterations": n, "targets": [{"parameter", "target",
        "values", "design_var", "unit", "design_values"}]}``; a value an
        iteration did not record is None.
    """
    results = list(getattr(analysis, "optimization_results", None) or [])
    out = []
    for target in targets:
        name = parameter(target)
        var = getattr(target, "design_var", None)
        values, design = [], []
        unit = ""
        for result in results:
            measured = (result or {}).get("system_optimized_params") or {}
            value = measured.get(name)
            values.append(float(value) if value is not None else None)
            raw = ((result or {}).get("design_variables") or {}).get(var)
            design.append(_number(raw) if raw is not None else None)
            unit = unit or (_unit(raw) if raw is not None else "")
        out.append(
            {
                "parameter": name,
                "target": params.get(name),
                "values": values,
                "design_var": var,
                "unit": unit,
                "design_values": design,
            }
        )
    return {
        "iterations": len(results),
        # The <n> each iteration's files in the simulations' folders carry.
        "output_iterations": [
            r.get("output_iteration", i) if isinstance(r, dict) else i
            for i, r in enumerate(results, 1)
        ],
        "targets": out,
    }


def plot_convergence(data: dict, path: Path, title: str = "") -> Path:
    """One row per target: the parameter against its target (left), and
    the design variable that chased it (right), per iteration."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = data["targets"] or [{}]
    fig, axes = plt.subplots(
        len(rows),
        2,
        figsize=(10, 2.6 * len(rows) + 0.6),
        dpi=110,
        squeeze=False,
    )
    for row, item in zip(axes, rows):
        left, right = row
        values = item.get("values") or []
        steps = list(range(1, len(values) + 1))
        scale, unit = _scale(item.get("parameter") or "")
        shown = [v / scale if v is not None else None for v in values]
        left.plot(steps, shown, "o-", color="#2a78d6", label="simulated")
        if item.get("target") is not None:
            left.axhline(
                item["target"] / scale,
                color="#eb6834",
                linestyle="--",
                label="target",
            )
        left.set_title(f"{item.get('parameter', '')} ({unit})", fontsize=9)
        left.set_xlabel("iteration")
        left.legend(fontsize=7)
        design = item.get("design_values") or []
        right.plot(list(range(1, len(design) + 1)), design, "s-", color="#3c9e4a")
        right.set_title(
            f"{item.get('design_var', '')} ({item.get('unit', '')})",
            fontsize=9,
        )
        right.set_xlabel("iteration")
        for axis in row:
            axis.grid(color="#eeeeee")
            axis.xaxis.get_major_locator().set_params(integer=True)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def _scale(parameter: str) -> tuple[float, str]:
    """Plot units for a QDO parameter name."""
    if parameter.endswith("_freq"):
        return 1e9, "GHz"
    if parameter.endswith("_kappa") or parameter.endswith("_nonlin"):
        return 1e6, "MHz"
    if parameter.endswith("_charge_line_limited_t1"):
        return 1e-6, "us"
    return 1.0, ""


def save_convergence(
    folder: Path, analysis, targets, params, parameter, title=""
) -> list[str]:
    """Write ``convergence.json`` and ``convergence.png``; the paths."""
    folder = Path(folder)
    data = convergence(analysis, targets, params, parameter)
    (folder / CONVERGENCE_JSON).write_text(
        json.dumps(data, indent=4) + "\n", encoding="utf-8"
    )
    written = [str(folder / CONVERGENCE_JSON)]
    # Without targets (simulation only) there is nothing to draw against.
    if data["iterations"] and data.get("targets"):
        plot_convergence(data, folder / CONVERGENCE_PNG, title)
        written.append(str(folder / CONVERGENCE_PNG))
    return written


def save_pictures(folder: Path, pictures: list[dict]) -> list[str]:
    """Write each picture into its simulation's folder (its ``folder``:
    ``eigenmode``, ``capacitance/<n>``, ``scattering/<n>``) as
    ``preview.png``, with its title and caption in ``preview.txt``; one
    without a folder as ``pictures/<n>_<title>.png``, captioned in
    ``pictures/captions.txt``. The paths."""
    written, captions = [], []
    for n, picture in enumerate(pictures, 1):
        if picture.get("folder"):
            target = Path(folder, *str(picture["folder"]).split("/"))
            target.mkdir(parents=True, exist_ok=True)
            path = target / PREVIEW_PNG
            path.write_bytes(base64.b64decode(picture["png"]))
            # The caption says what the queue's preview would fetch; saved,
            # it is drawn with what the study started with.
            caption = re.sub(
                r"geometry with the design variables it would fetch now \([^()]*\)",
                "geometry with the design variables the study started with "
                "(their values in the study's design_variables.json)",
                str(picture.get("caption", "")),
            )
            (target / PREVIEW_TXT).write_text(
                f"{picture.get('title', '')}: {caption}\n" "Drawn before the solve.\n",
                encoding="utf-8",
            )
            written.append(str(path))
            continue
        target = Path(folder) / PICTURES
        target.mkdir(exist_ok=True)
        slug = re.sub(r"[^0-9A-Za-z]+", "_", picture.get("title", "")).strip("_")
        path = target / f"{n}_{slug or 'study'}.png"
        path.write_bytes(base64.b64decode(picture["png"]))
        written.append(str(path))
        captions.append(f"{path.name}: {picture.get('caption', '')}")
    if captions:
        (Path(folder) / PICTURES / "captions.txt").write_text(
            "\n".join(captions) + "\n", encoding="utf-8"
        )
    return written


@contextlib.contextmanager
def study_log(folder: Path) -> Iterator[Path]:
    """Every log line written while inside, also into ``study.log``."""
    path = Path(folder) / STUDY_LOG
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s %(levelname)s %(name)s: %(message)s",
            "%Y-%m-%d %H:%M:%S",
        )
    )
    handler.setLevel(logging.INFO)
    root = logging.getLogger()
    level = root.level
    root.addHandler(handler)
    # qiskit-metal's own logger does not pass its lines on (its GDS
    # export's warnings among them): it gets the handler too.
    apart = [logger for logger in (logging.getLogger("metal"),) if not logger.propagate]
    for logger in apart:
        logger.addHandler(handler)
    if root.level > logging.INFO or root.level == logging.NOTSET:
        root.setLevel(logging.INFO)
    try:
        yield path
    finally:
        for logger in apart:
            logger.removeHandler(handler)
        root.removeHandler(handler)
        root.setLevel(level)
        handler.close()


# -- the study as rendered in Ansys, and as it would be made -----------------


@contextlib.contextmanager
def output_folder(folder: Path) -> Iterator[list]:
    """While inside, every DesignAnalysis not given an output folder of
    its own keeps what each solve leaves besides its results in
    ``folder``: ``eigenmode/``, ``capacitance/<study>/``,
    ``scattering/<study>/`` (see the module's doc). Yields the list of
    the DesignAnalyses made inside, in order: a project may build a new
    one after Ansys dropped, and each one's iterations are kept."""
    from qdesignoptimizer.design_analysis import DesignAnalysis

    folder = Path(folder)
    before = DesignAnalysis.output_folder_default
    made_before = DesignAnalysis.made_with_output_folder
    made: list = []
    DesignAnalysis.output_folder_default = str(folder)
    DesignAnalysis.made_with_output_folder = made
    try:
        yield made
    finally:
        DesignAnalysis.output_folder_default = before
        DesignAnalysis.made_with_output_folder = made_before


def save_layout(folder: Path, design) -> list[str]:
    """The design as it ran last, as it would be made: ``layout/final.gds``
    (qiskit-metal's GDS renderer, with the design's own GDS options), and
    a close-up of each Josephson junction drawn from that file,
    ``layout/jj_<component>.png``; the paths."""
    target = Path(folder) / LAYOUT
    target.mkdir(exist_ok=True)
    gds = target / FINAL_GDS
    renderer = _gds_renderer(design)
    if not renderer.export_to_gds(str(gds)) or not gds.exists():
        raise RuntimeError("qiskit-metal wrote no GDS file")
    # The cheesing layers mark where holes go (or may not): not metal.
    helpers = set()
    for option in ("cheese", "no_cheese"):
        try:
            helpers.add(int(renderer.options[option]["datatype"]))
        except (KeyError, TypeError, ValueError):
            pass
    written = [str(gds)]
    captions = []
    for junction in junctions(design):
        slug = re.sub(r"[^0-9A-Za-z]+", "_", junction["component"]).strip("_")
        path = target / f"jj_{slug or 'junction'}.png"
        found = plot_junction(gds, junction, path, skip=helpers)
        written.append(str(path))
        where = (
            "drawn from final.gds"
            if found
            else "final.gds has no junction cell here (see the GDS "
            "renderer's path_filename option); the dashed line is where the "
            "design puts it"
        )
        captions.append(
            f"{path.name}: {junction['component']}, junction line "
            f"{junction['length_um']:.1f} um long, {junction['width_um']:.2f} um "
            f"wide in the design; {where}"
        )
    if captions:
        (target / "captions.txt").write_text(
            "\n".join(captions) + "\n", encoding="utf-8"
        )
    return written


def _gds_renderer(design):
    try:
        renderer = design.renderers.gds
    except (AttributeError, KeyError):
        renderer = None
    if renderer is None:
        from qiskit_metal.renderers.renderer_gds.gds_renderer import QGDSRenderer

        renderer = QGDSRenderer(design)
    return renderer


def junctions(design) -> list[dict]:
    """Each junction of the design: ``{"component", "x", "y", "ends",
    "length_um", "width_um"}`` -- its line's middle and ends, its length
    and width, all in um."""
    import math

    table = design.qgeometry.tables.get("junction")
    if table is None:
        return []
    names = {c.id: name for name, c in design.components.items()}
    unit = _um_per_unit(design)
    out = []
    for _, row in table.iterrows():
        coords = list(row["geometry"].coords)
        if len(coords) < 2:
            continue
        (x0, y0), (x1, y1) = coords[0], coords[-1]
        out.append(
            {
                "component": str(names.get(row["component"], row["component"])),
                "x": (x0 + x1) / 2 * unit,
                "y": (y0 + y1) / 2 * unit,
                "ends": [(x0 * unit, y0 * unit), (x1 * unit, y1 * unit)],
                "length_um": math.hypot(x1 - x0, y1 - y0) * unit,
                "width_um": float(row.get("width", 0) or 0) * unit,
            }
        )
    return out


def _um_per_unit(design) -> float:
    units = str(getattr(design.template_options, "units", "mm") or "mm")
    return {"mm": 1e3, "um": 1.0, "nm": 1e-3, "m": 1e6}.get(units, 1e3)


def plot_junction(
    gds: Path, junction: dict, path: Path, skip: set[int] | None = None
) -> bool:
    """A close-up of the GDS file around a junction, a window a little
    larger than the junction's line, in um from the junction's middle;
    whether the file has metal in the middle of that line (the junction
    cell is drawn in). Polygons of a datatype in ``skip`` (the cheesing
    helper layers) are left out."""
    import gdstk
    import matplotlib
    import numpy as np

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as Patch

    library = gdstk.read_gds(str(gds))
    scale = library.unit / 1e-6  # um per file unit
    polygons = [
        p
        for cell in library.top_level()
        if isinstance(cell, gdstk.Cell)
        for p in cell.get_polygons()
        if p.datatype not in (skip or set())
    ]
    cx, cy = junction["x"], junction["y"]
    half = max(junction["length_um"] * 0.9, 15.0)
    palette = ["#2a78d6", "#eb6834", "#3c9e4a", "#8e5ac8", "#c2a01f", "#d94c8a"]
    kinds: dict[tuple[int, int], str] = {}
    fig, ax = plt.subplots(figsize=(5.2, 5.2), dpi=120)
    for polygon in polygons:
        points = np.asarray(polygon.points) * scale
        if (
            points[:, 0].max() < cx - half
            or points[:, 0].min() > cx + half
            or points[:, 1].max() < cy - half
            or points[:, 1].min() > cy + half
        ):
            continue
        kind = (polygon.layer, polygon.datatype)
        color = kinds.setdefault(kind, palette[len(kinds) % len(palette)])
        ax.add_patch(
            Patch(
                points - (cx, cy),
                closed=True,
                fc=color,
                ec="#333333",
                lw=0.4,
                alpha=0.75,
            )
        )
    (x0, y0), (x1, y1) = junction["ends"]
    found = _metal_at(polygons, scale, (cx, cy))
    ax.plot(
        [x0 - cx, x1 - cx],
        [y0 - cy, y1 - cy],
        color="#d62728",
        lw=1.2,
        ls="-" if found else "--",
        label="junction line (design)",
    )
    for (layer, datatype), color in kinds.items():
        ax.plot([], [], "s", color=color, label=f"layer {layer}/{datatype}")
    ax.set_xlim(-half, half)
    ax.set_ylim(-half, half)
    ax.set_aspect("equal")
    ax.set_xlabel(f"x (um) from the junction's middle, x = {cx:.1f} um")
    ax.set_ylabel(f"y (um) from y = {cy:.1f} um")
    ax.grid(color="#eeeeee", lw=0.5)
    ax.set_title(
        f"{junction['component']}: junction in final.gds"
        + ("" if found else " (no junction cell)"),
        fontsize=9,
    )
    ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return found


def _metal_at(polygons, scale, point) -> bool:
    """Whether a polygon covers ``point`` (um)."""
    import numpy as np
    from matplotlib.path import Path as Shape

    return any(
        Shape(np.asarray(p.points) * scale).contains_point(point) for p in polygons
    )


def _latest(
    folder: Path, pattern: str, suffix: str = ".png"
) -> dict[str, tuple[int, Path]]:
    """The last iteration's ``suffix`` file of each name in ``folder``
    whose stem matches ``pattern`` (groups: the name, the iteration):
    ``{name: (iteration, path)}``."""
    latest: dict[str, tuple[int, Path]] = {}
    for path in folder.glob(f"*{suffix}") if folder.is_dir() else []:
        match = re.fullmatch(pattern, path.stem)
        if match and path.is_file():
            name, iteration = match.group(1), int(match.group(2))
            if name not in latest or iteration > latest[name][0]:
                latest[name] = (iteration, path)
    return latest


def _numbered(folder: Path) -> list[tuple[int, Path]]:
    """The numbered subfolders of ``folder`` (``capacitance/1``, ...), in
    the order of their numbers."""
    if not folder.is_dir():
        return []
    return sorted(
        (int(sub.name), sub)
        for sub in folder.iterdir()
        if sub.is_dir() and sub.name.isdigit()
    )


def _relative(folder: Path, path: Path) -> str:
    """``path`` as the study folder has it, for a caption."""
    try:
        return path.relative_to(folder).as_posix()
    except ValueError:
        return path.name


def _passes_picture(folder: Path, path: Path, title: str, caption: str) -> list:
    """The convergence plot ``path`` as a report picture, if it exists."""
    if not path.is_file():
        return []
    return [
        {
            "title": title,
            "path": path,
            "caption": f"{caption}, pass by pass, {_relative(folder, path)}",
        }
    ]


def _last_iteration(folder: Path) -> int | None:
    """The last iteration a simulation's folder has a picture of: the
    highest ``<n>`` of its ``*_<n>.png`` and ``*_<n>.svg``; None for none.
    Each picture shown of it is that iteration's, so a model, its
    convergence and its fields never mix iterations."""
    numbers = [
        int(match.group(1))
        for suffix in ("*.png", "*.svg")
        for path in (folder.glob(suffix) if folder.is_dir() else [])
        if (match := re.search(r"_(\d+)$", path.stem))
    ]
    return max(numbers) if numbers else None


def _model_picture(folder: Path, path: Path, title: str) -> list[dict]:
    """The model as Ansys drew it, ``path``, as a report picture, if it
    exists."""
    if not path.is_file():
        return []
    return [
        {
            "title": title,
            "path": path,
            "caption": "as rendered in Ansys in the last iteration, "
            + _relative(folder, path),
        }
    ]


def final_pictures(folder: Path) -> list[dict]:
    """The pictures a report shows of a completed study, the last
    iteration's of each simulation, in the MiniStudy's order: the
    eigenmode solve (the model as Ansys drew it, how the solve converged,
    each mode's field), each capacitance study (model, convergence), each
    scattering study (model, the S curve with its fit, convergence), then
    the junction close-ups from ``layout/final.gds``. ``[{"title", "path",
    "caption"}]``, only files that exist: one picture not saved hides no
    other."""
    folder = Path(folder)
    out: list[dict] = []
    eigenmode = folder / EIGENMODE
    n = _last_iteration(eigenmode)
    if n is not None:
        out += _model_picture(
            folder,
            eigenmode / f"model_{n}.png",
            f"HFSS eigenmode model (iteration {n})",
        )
        out += _passes_picture(
            folder,
            eigenmode / f"passes_{n}.svg",
            f"Convergence of the HFSS eigenmode solve (iteration {n})",
            "the change between adaptive passes against the setup's limit, "
            "the mesh size, each mode's frequency",
        )
        for path in sorted(eigenmode.glob(f"*_field_{n}.png")):
            mode = path.stem[: -len(f"_field_{n}")]
            out.append(
                {
                    "title": f"Electric field of {mode} (iteration {n})",
                    "path": path,
                    "caption": "the size of the electric field, |E|, on the "
                    "chip's surface, as Ansys solved it in the last "
                    f"iteration, {_relative(folder, path)}",
                }
            )
    for number, study in _numbered(folder / CAPACITANCE):
        n = _last_iteration(study)
        if n is None:
            continue
        what = f"Q3D capacitance study {number}"
        out += _model_picture(
            folder, study / f"model_{n}.png", f"{what} (iteration {n})"
        )
        out += _passes_picture(
            folder,
            study / f"passes_{n}.svg",
            f"Convergence of the {what} (iteration {n})",
            "the change between adaptive passes against the setup's limit, "
            "the mesh size",
        )
    for number, study in _numbered(folder / SCATTERING):
        n = _last_iteration(study)
        if n is None:
            continue
        out += _model_picture(
            folder,
            study / f"model_{n}.png",
            f"HFSS driven-modal model of scattering study {number} (iteration {n})",
        )
        for path in sorted(study.glob(f"S_*_{n}.png")):
            mode = path.stem[len("S_") : -len(f"_{n}")]
            out.append(
                {
                    "title": f"Scattering study {number}, {mode} (iteration {n})",
                    "path": path,
                    "caption": "the simulated S curve and the resonator fitted "
                    f"to it, last iteration, {_relative(folder, path)} (numbers "
                    f"in {path.stem}.csv; the kappa used in result_{n}.json)",
                }
            )
        out += _passes_picture(
            folder,
            study / f"passes_{n}.svg",
            f"Convergence of scattering study {number} (iteration {n})",
            "the change of the S parameters between adaptive passes of "
            "the driven-modal solve and the mesh size",
        )
    return out + _junction_pictures(folder)


def _junction_pictures(folder: Path) -> list[dict]:
    """The junction close-ups drawn from ``layout/final.gds``."""
    out: list[dict] = []
    layout = folder / LAYOUT
    captions: dict[str, str] = {}
    if (layout / "captions.txt").exists():
        for line in (layout / "captions.txt").read_text("utf-8").splitlines():
            name, _, text = line.partition(": ")
            captions[name] = text
    for path in sorted(layout.glob("jj_*.png")):
        out.append(
            {
                "title": f"Junction, {path.stem[3:]}",
                "path": path,
                "caption": captions.get(path.name, f"from {LAYOUT}/{FINAL_GDS}"),
            }
        )
    return out


def final_variables(folder: Path) -> dict | None:
    """The design variables a completed study ran its last iteration with:
    its ``design_variables.json``, updated with the last iteration's in
    QDO's results file (``<chip>_<time>.npy``). None without either."""
    import numpy as np

    folder = Path(folder)
    try:
        values = json.loads((folder / "design_variables.json").read_text("utf-8"))
    except (OSError, ValueError):
        return None
    saved = sorted(folder.glob("*.npy"), key=lambda p: p.stat().st_mtime)
    if not saved:
        return None
    try:
        data = np.load(saved[-1], allow_pickle=True)
        results = data[0]["optimization_results"]
        last = dict(results[-1]["design_variables"])
    except Exception:  # noqa: BLE001 -- not a QDO results file
        return None
    return {**values, **{k: str(v) for k, v in last.items()}}


# -- whether each solved mode is the one it is named ---------------------------


def mode_identity(analysis, study) -> tuple[bool, list[str]] | None:
    """Whether the eigenmodes of a study are the ones they are named:
    ``(checked, swapped)``; None for a study that solved no eigenmodes.

    QDO names the solved modes by their fields, or failing that in the
    order of their target frequencies, and works every frequency,
    linewidth and nonlinearity out under those names. Two things say
    whether the names hold:

    * a junction participates most in its own mode (the mode whose
      ``design_var_lj_<mode>`` its ``Lj_variable`` is), in every
      iteration -- what QDO warns about in the log. One that
      participates more in another mode is listed in ``swapped``;
    * the modes of the last iteration were told apart by their fields.

    ``checked`` is False when neither could be asked: no junction of a
    solved mode with its participations, and no identification by fields.
    """
    results = [
        r
        for r in getattr(analysis, "optimization_results", None) or []
        if isinstance(r, dict) and r.get("eig_results") is not None
    ]
    if not results:
        return None
    from qdesignoptimizer.utils.names_design_variables import design_var_lj
    from qdesignoptimizer.utils.names_parameters import param_participation_ratio

    modes = [str(m) for m in getattr(study, "modes", None) or []]
    own = {
        str(junction): mode
        for junction, setup in (getattr(study, "jj_setup", None) or {}).items()
        for mode in modes
        if isinstance(setup, dict) and setup.get("Lj_variable") == design_var_lj(mode)
    }
    judged = 0
    swapped: list[str] = []
    for n, result in enumerate(results, 1):
        measured = result.get("system_optimized_params") or {}
        for junction, mode in own.items():
            shares = {
                m: _number(measured.get(param_participation_ratio(m, junction)))
                for m in modes
            }
            if any(share is None for share in shares.values()):
                continue  # no EPR analysis in this iteration
            judged += 1
            strongest = max(shares, key=lambda m: abs(shares[m] or 0.0))
            if strongest != mode:
                swapped.append(
                    f"iteration {n}: the junction of {mode} participates "
                    f"more in the mode named {strongest} "
                    f"({shares[strongest]:.2f}) than in {mode} "
                    f"({shares[mode]:.2f})"
                )
    by_fields = getattr(analysis, "_identified_modes", None) is not None
    return bool(judged) or by_fields, swapped


# -- the scattering studies' S curves -----------------------------------------


def save_scattering(folder: Path, analysis) -> list[str]:
    """``scattering/<study>/S_<mode>_<n>.png`` and ``.csv`` for each
    scattering study of each iteration (``<study>``: its place in the
    MiniStudy's scattering studies, from 1): the simulated S curve with
    the resonator fitted to it, as QDO fits it (``fit_scattering``), and
    the fit's numbers in ``S_<mode>_<n>_fit.json``; the paths. ``<n>`` is
    the number the iteration's other files carry (``output_iteration``)."""
    from qdesignoptimizer.study_outputs import file_name, note

    written: list[str] = []
    results = getattr(analysis, "optimization_results", None) or []
    for count, item in enumerate(results, 1):
        n = item.get("output_iteration") or count
        # One entry for each scattering study, in the MiniStudy's order.
        for number, (mode, sij) in enumerate(
            item.get("scattering_parameters_Sij") or [], 1
        ):
            # QDO keeps (frequencies, curves, table); the table is the S
            # parameters indexed by frequency in GHz.
            table = sij[-1] if isinstance(sij, (tuple, list)) else sij
            if table is None or not len(table):
                note(
                    str(Path(folder) / SCATTERING / str(number)),
                    f"iteration {n}: no S parameters to draw, so no "
                    f"S_{file_name(mode)}_{n}.png",
                )
                continue
            target = Path(folder) / SCATTERING / str(number)
            target.mkdir(parents=True, exist_ok=True)
            stem = target / f"S_{file_name(mode)}_{n}"
            fit = fit_scattering(table)
            _write_scattering_csv(stem.with_name(stem.name + ".csv"), table, fit)
            plot_scattering(
                stem.with_name(stem.name + ".png"),
                table,
                fit,
                _eigenmode_of(item.get("eig_results"), mode),
                title=f"Scattering study of {mode}, iteration {n}",
            )
            numbers = {k: v for k, v in fit.items() if k != "model"}
            # One (parameter, kappa) per scattering study, in its order.
            pairs = item.get("scattering_parameters_kappa") or []
            used = pairs[number - 1][1] if len(pairs) >= number else None
            fit_json = stem.with_name(f"{stem.name}_fit.json")
            fit_json.write_text(
                json.dumps(
                    {
                        "mode": str(mode),
                        "about": "the fit drawn over the S curve: QDO's own "
                        "fit, made again to draw it; kappa_used_Hz is the "
                        f"kappa the iteration used (result_{n}.json)",
                        **numbers,
                        "kappa_used_Hz": used,
                    },
                    indent=2,
                    default=float,
                )
                + "\n",
                encoding="utf-8",
            )
            written += [
                str(stem.with_name(stem.name + ".png")),
                str(stem.with_name(stem.name + ".csv")),
                str(fit_json),
            ]
    return written


def _last_json(place: Path, stem: str, iteration: int | None) -> dict | None:
    """The mapping in ``place``'s ``<stem>_<n>.json`` of the last finished
    iteration: ``n`` at most ``iteration`` (its ``output_iteration``; a
    higher number is an abandoned one's), the highest ``n`` when that is
    not known. None for none, or one that is not a JSON mapping (logged:
    bookkeeping, which never fails a solved study)."""
    numbered = []
    for path in place.glob(f"{stem}_*.json"):
        try:
            number = int(path.stem.split("_")[-1])
        except ValueError:
            continue
        if iteration is None or number <= iteration:
            numbered.append((number, path))
    if not numbered:
        return None
    path = max(numbered)[1]
    try:
        data = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError) as exc:
        logging.getLogger(__name__).warning("%s not read: %s", path, exc)
        return None
    if not isinstance(data, dict):
        logging.getLogger(__name__).warning("%s is not a mapping; left out", path)
        return None
    return data


def convergence_of_solves(folder, iteration: int | None = None) -> dict[str, dict]:
    """How each simulation's solve of the last iteration converged, by its
    folder (``eigenmode``, ``capacitance/1``, ...): ``passes_<n>.json``'s
    ``converged``, ``final_delta``, ``after_pass``, ``limit`` and ``unit``.
    Read from the files (``iteration``: the last finished iteration's
    ``output_iteration``, see ``_last_json``); a simulation that saved
    none, or one not understood (logged), is left out."""

    folder = Path(folder)
    out: dict[str, dict] = {}
    for sub in (EIGENMODE, CAPACITANCE, SCATTERING):
        root = folder / sub
        places = (
            [root]
            if sub == EIGENMODE
            else sorted(
                (p for p in root.glob("*") if p.is_dir()),
                key=lambda p: (len(p.name), p.name),
            )
        )
        for place in places:
            data = _last_json(place, "passes", iteration)
            if data is None:
                continue
            if "converged" not in data:  # saved before the verdict was kept
                from qdesignoptimizer.pass_convergence import verdict

                try:
                    data.update(verdict(data))
                except Exception:  # noqa: BLE001 -- the study has its results
                    logging.getLogger(__name__).warning(
                        "no convergence verdict from %s", place, exc_info=True
                    )
                    continue
            if data.get("converged") is False and not all(
                isinstance(data.get(k), (int, float)) for k in ("final_delta", "limit")
            ):
                logging.getLogger(__name__).warning(
                    "%s: not converged, but without its numbers; left out", place
                )
                continue
            out[place.relative_to(folder).as_posix()] = {
                key: data.get(key)
                for key in ("converged", "final_delta", "after_pass", "limit", "unit")
            }
    return out


def capacitance_kappas(folder, iteration: int | None = None) -> dict[str, float]:
    """``{<mode>_capacitance_kappa: Hz}`` of the capacitance studies'
    last ``result_<n>.json`` that name their mode and a kappa
    (``iteration``: as for ``convergence_of_solves``)."""
    out: dict[str, float] = {}
    for place in sorted((Path(folder) / CAPACITANCE).glob("*")):
        data = _last_json(place, "result", iteration)
        if data is None:
            continue
        kappa = data.get("kappa_Hz")
        if (
            data.get("mode")
            and isinstance(kappa, (int, float))
            and not isinstance(kappa, bool)
        ):
            out[f"{data['mode']}_capacitance_kappa"] = float(kappa)
    return out


def eigenmode_beside_scattering(analysis) -> dict[str, float]:
    """``{<mode>_eigenmode_freq, <mode>_eigenmode_kappa}`` (Hz) of the last
    iteration, for each mode a scattering study fitted: the scattering
    kappa replaces the eigenmode's in the study's results, so the one it
    replaced is kept under a name of its own, to compare. {} for a study
    without a scattering study, or without eigenmode results."""
    results = getattr(analysis, "optimization_results", None) or []
    out: dict[str, float] = {}
    if not results:
        return out
    last = results[-1]
    for mode, _sij in last.get("scattering_parameters_Sij") or []:
        found = _eigenmode_of(last.get("eig_results"), mode)
        if found is not None:
            out[f"{mode}_eigenmode_freq"] = found["freq_GHz"] * 1e9
            out[f"{mode}_eigenmode_kappa"] = found["kappa_Hz"]
    return out


def fit_scattering(table) -> dict:
    """The resonator fit of a scattering study's S parameters (a table
    indexed by frequency in GHz), made by QDO's own ``fit_resonance``,
    the function its ScatteringParametersStudy takes the kappa from: S21
    as a notch with two ports, S11 in reflection with one. QDO keeps only
    the fit's numbers; this makes it again to draw the fitted curve.

    ``{"parameter", "fr_GHz", "Ql", "kappa_Hz", "r_squared", "model"}``
    -- kappa = fr / Ql, as QDO has it; ``model`` the fitted curve at the
    table's frequencies. Only ``{"parameter", "error"}`` when QDO would
    not take the fit either: none, unphysical, a resonance outside the
    sweep, or one that does not describe the data (R² below QDO's
    ``MIN_FIT_R_SQUARED``)."""
    import numpy as np

    from qdesignoptimizer.sim_scattering_parameters import fit_resonance

    name = "S21" if "S21" in table.columns else "S11"
    out: dict[str, Any] = {"parameter": name}
    frequency = np.asarray(table.index, dtype=float)
    data = np.asarray(table[name], dtype=complex)
    try:
        fit = fit_resonance(
            frequency,
            data,
            notch=name == "S21",
            sweep=(frequency.min(), frequency.max()),
        )
    # A sweep without a resonance makes the fit raise several kinds of error
    except Exception as exc:  # noqa: BLE001
        out["error"] = str(exc) or type(exc).__name__
        return out
    fr, quality, model = float(fit["fr"]), float(fit["Ql"]), fit["model"]
    out.update(
        fr_GHz=fr,
        Ql=quality,
        kappa_Hz=fr * 1e9 / quality,
        r_squared=fit["r_squared"],
        model=model if model.shape == data.shape else None,
    )
    return out


def _eigenmode_of(eig_results, mode) -> dict | None:
    """The eigenmode frequency (GHz) and kappa (Hz) of ``mode`` in an
    iteration's eigenmode results, by their ``Mode`` column; None
    without one."""
    try:
        rows = eig_results[eig_results["Mode"] == mode]
        row = rows.iloc[0]
        return {
            "freq_GHz": float(row["Freq. (GHz)"]),
            "kappa_Hz": float(row["Kappas (Hz)"]),
        }
    except Exception:  # noqa: BLE001 -- no results, no Mode column, no row
        return None


def _write_scattering_csv(path: Path, table, fit: dict) -> None:
    """The simulated S parameters and the fitted curve, one row per
    frequency."""
    import numpy as np

    columns = [str(c) for c in table.columns]
    header = ["freq_GHz"]
    for name in columns:
        header += [f"{name}_re", f"{name}_im"]
    model = fit.get("model")
    if model is not None:
        header += [f"{fit['parameter']}_fit_re", f"{fit['parameter']}_fit_im"]
    lines = [",".join(header)]
    values = {c: np.asarray(table[c], dtype=complex) for c in table.columns}
    for i, frequency in enumerate(np.asarray(table.index, dtype=float)):
        row = [repr(frequency)]
        for name in table.columns:
            row += [repr(values[name][i].real), repr(values[name][i].imag)]
        if model is not None:
            row += [repr(model[i].real), repr(model[i].imag)]
        lines.append(",".join(row))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _rate(hz: float) -> str:
    """A linewidth in kHz or MHz."""
    return f"{hz / 1e6:.3g} MHz" if abs(hz) >= 1e6 else f"{hz / 1e3:.3g} kHz"


def plot_scattering(
    path: Path, table, fit: dict, eigenmode: dict | None, title: str = ""
) -> None:
    """The simulated S curve with the fitted one over it: the magnitude
    (dB) over the whole sweep, then magnitude and phase close around the
    fitted resonance (+-6 linewidths), the fitted resonance and the
    eigenmode frequency marked, and the numbers to compare in a box."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    name = fit["parameter"]
    frequency = np.asarray(table.index, dtype=float)
    data = np.asarray(table[name], dtype=complex)
    model = fit.get("model")
    fig, (whole, magnitude, phase) = plt.subplots(1, 3, figsize=(15, 4.4))
    if "fr_GHz" in fit:
        half = 6 * fit["kappa_Hz"] / 1e9
        near = np.abs(frequency - fit["fr_GHz"]) <= half
        if near.sum() < 5:  # narrower than the sweep's steps: show some
            near = np.argsort(np.abs(frequency - fit["fr_GHz"]))[:25]
            near = np.isin(np.arange(frequency.size), near)
    else:
        near = np.ones(frequency.size, dtype=bool)
    for axis, part in ((whole, slice(None)), (magnitude, near)):
        axis.plot(
            frequency[part],
            20 * np.log10(np.abs(data[part])),
            ".-" if axis is magnitude else "-",
            ms=3,
            label=f"{name}, simulated",
        )
        if model is not None:
            axis.plot(
                frequency[part],
                20 * np.log10(np.abs(model[part])),
                "--",
                label="resonator fit",
            )
        axis.set_ylabel(f"|{name}| (dB)")
    phase.plot(
        frequency[near],
        np.degrees(np.unwrap(np.angle(data[near]))),
        ".-",
        ms=3,
        label="simulated",
    )
    if model is not None:
        phase.plot(
            frequency[near],
            np.degrees(np.unwrap(np.angle(model[near]))),
            "--",
            label="fit",
        )
    phase.set_ylabel(f"arg {name} (degrees)")
    whole.set_title("whole sweep", fontsize=10)
    magnitude.set_title("around the fitted resonance", fontsize=10)
    phase.set_title("around the fitted resonance", fontsize=10)
    lines = []
    if "fr_GHz" in fit:
        lines += [
            f"fit: fr = {fit['fr_GHz']:.6f} GHz",
            f"Ql = {fit['Ql']:.4g}, kappa = fr/Ql = {_rate(fit['kappa_Hz'])}",
            f"R² = {fit['r_squared']:.4f}",
        ]
    else:
        lines.append(f"no resonance fitted: {fit.get('error', '')}"[:80])
    if eigenmode is not None:
        lines.append(
            f"eigenmode: f = {eigenmode['freq_GHz']:.6f} GHz, "
            f"kappa = {_rate(eigenmode['kappa_Hz'])}"
        )
    low, high = frequency[near].min(), frequency[near].max()
    for axis in (whole, magnitude, phase):
        for at, style, label in (
            (fit.get("fr_GHz"), "-", "fitted fr"),
            ((eigenmode or {}).get("freq_GHz"), ":", "eigenmode f"),
        ):
            if at is not None and (axis is whole or low <= at <= high):
                axis.axvline(at, color="0.4", lw=0.8, ls=style, label=label)
        axis.set_xlabel("Frequency (GHz)")
        axis.grid(alpha=0.3)
        axis.legend(fontsize=7, loc="lower left" if axis is not phase else "best")
    whole.text(
        0.98,
        0.03,
        "\n".join(lines),
        transform=whole.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        bbox={"boxstyle": "round", "fc": "white", "ec": "0.7", "alpha": 0.9},
    )
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
