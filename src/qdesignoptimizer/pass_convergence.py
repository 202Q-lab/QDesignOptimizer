"""How an Ansys solve converged, pass by pass, kept as a small SVG plot.

Ansys refines its mesh in adaptive passes until the change between two
passes is below the setup's limit (``delta_f`` of an eigenmode setup,
``percent_error`` of a Q3D one) or the passes run out. Saved after each
solve, next to the Ansys picture of the model:

* ``<picture>_passes.svg`` -- the change between passes (log scale) with
  the limit, the mesh size, and for an eigenmode solve each mode's
  frequency, pass by pass;
* ``<picture>_passes.json`` -- the same numbers.

Nothing here raises: a missing plot must not fail the simulation.
"""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path
from typing import Mapping

from qdesignoptimizer.logger import log

#: The report drawn in HFSS to read each mode's frequency per pass;
#: deleted again after.
FREQUENCY_REPORT = "qdo_freq_vs_pass"


def passes_path(picture: str | None) -> str | None:
    """Where the convergence plot of the solve pictured in ``picture``
    goes: ``hfss_3.png`` -> ``hfss_3_passes.svg``. None for None."""
    if not picture:
        return None
    path = Path(picture)
    return str(path.with_name(f"{path.stem}_passes.svg"))


def _number(value) -> float | None:
    try:
        number = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _table(setup) -> dict:
    """The setup's convergence table, as Ansys exports it (pyEPR's
    ``get_convergence``): the pass, the mesh size and the change from the
    pass before (None for the first)."""
    table, _ = setup.get_convergence()
    if table is None or not len(table):
        raise RuntimeError("Ansys gave no convergence table")
    columns = list(table.columns)
    return {
        "passes": [int(_number(p) or n) for n, p in enumerate(table.index, 1)],
        "elements": [_number(v) for v in table[columns[0]]],
        "elements_label": str(columns[0]).strip(),
        "delta_percent": (
            [_number(v) for v in table[columns[1]]] if len(columns) > 1 else []
        ),
        "delta_label": str(columns[1]).strip() if len(columns) > 1 else "",
    }


def _frequencies(setup, modes: Mapping[str, int]) -> dict:
    """Each mode's frequency (GHz) per pass, read from a report drawn in
    HFSS and deleted again: ``{mode: [GHz, ...]}``."""
    import pandas as pd

    reporter = setup._reporter  # pylint: disable=protected-access
    count = int(setup.n_modes)
    if FREQUENCY_REPORT in reporter.GetAllReportNames():
        reporter.DeleteReports([FREQUENCY_REPORT])
    setup.get_solutions().create_report(
        FREQUENCY_REPORT,
        "Pass",
        [f"re(Mode({i}))" for i in range(1, count + 1)],
        ["Pass:=", ["All"]],
        pass_name="AdaptivePass",
    )
    try:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "frequencies.csv"
            reporter.ExportToFile(FREQUENCY_REPORT, str(path))
            table = pd.read_csv(path, index_col=0)
    finally:
        reporter.DeleteReports([FREQUENCY_REPORT])
    columns = list(table.columns)
    out = {}
    for mode, index in sorted(modes.items(), key=lambda item: item[1]):
        if 0 <= int(index) < len(columns):
            out[str(mode)] = [_number(v) for v in table[columns[int(index)]]]
    return out


def eigenmode_passes(setup, modes: Mapping[str, int], limit=None) -> dict:
    """An eigenmode solve's convergence: the table, and each simulated
    mode's frequency per pass when HFSS gives it (``modes``: name ->
    eigenmode index counted from 0)."""
    data = {"solver": "HFSS eigenmode", "limit_percent": _number(limit)}
    data.update(_table(setup))
    try:
        data["frequencies_GHz"] = _frequencies(setup, modes)
    except Exception as error:  # pylint: disable=broad-exception-caught
        log.warning("No frequencies per pass read from HFSS: %s", error)
        data["frequencies_GHz"] = {}
    return data


def capacitance_passes(setup, limit=None) -> dict:
    """A Q3D capacitance solve's convergence table."""
    data = {"solver": "Q3D capacitance", "limit_percent": _number(limit)}
    data.update(_table(setup))
    return data


def plot_passes(data: dict, path: str, title: str = "") -> str:
    """The convergence as a small SVG (text kept as text): the change
    between passes against the limit and the mesh size, and above it each
    mode's frequency when there are any."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullFormatter

    frequencies = {m: v for m, v in (data.get("frequencies_GHz") or {}).items() if v}
    passes = data["passes"]
    with plt.rc_context({"svg.fonttype": "none", "svg.hashsalt": "qdo"}):
        rows = 2 if frequencies else 1
        fig, axes = plt.subplots(
            rows, 1, figsize=(5.6, 2.5 * rows + 0.6), sharex=True, squeeze=False
        )
        axes = [a for (a,) in axes]
        if frequencies:
            top = axes[0]
            for mode, values in frequencies.items():
                top.plot(range(1, len(values) + 1), values, "o-", ms=3, label=mode)
            top.set_ylabel("frequency (GHz)")
            top.legend(fontsize=7, loc="best")
        bottom = axes[-1]
        shown = [(p, d) for p, d in zip(passes, data["delta_percent"]) if d is not None]
        if shown:
            bottom.semilogy(
                [p for p, _ in shown],
                [max(d, 1e-6) for _, d in shown],
                "o-",
                ms=3,
                color="#2a78d6",
                label="change from the pass before",
            )
        if data.get("limit_percent"):
            bottom.axhline(
                data["limit_percent"],
                color="#eb6834",
                ls="--",
                lw=1,
                label=f"limit, {data['limit_percent']:g} %",
            )
        bottom.set_ylabel("change (%)")
        bottom.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        bottom.yaxis.set_minor_formatter(NullFormatter())
        bottom.set_xlabel("adaptive pass")
        handles = bottom.get_legend_handles_labels()[0]
        elements = [(p, e) for p, e in zip(passes, data["elements"]) if e is not None]
        if elements:
            mesh = bottom.twinx()
            handles += mesh.plot(
                [p for p, _ in elements],
                [e for _, e in elements],
                "s:",
                ms=2.5,
                color="0.55",
                label=f"mesh, {data.get('elements_label') or 'elements'} (right)",
            )
            mesh.set_ylabel("mesh size", color="0.45")
            mesh.tick_params(axis="y", colors="0.45", labelsize=7)
        if handles:
            bottom.legend(
                handles=handles,
                fontsize=7,
                loc="lower left",
                bbox_to_anchor=(0, 1.0),
                ncol=2,
                frameon=False,
            )
        for axis in axes:
            axis.grid(color="#eeeeee", lw=0.6)
            axis.tick_params(labelsize=7)
            axis.xaxis.get_major_locator().set_params(integer=True)
        if title:
            fig.suptitle(title, fontsize=9)
        fig.tight_layout()
        fig.savefig(path, format="svg", metadata={"Date": None})
        plt.close(fig)
    return path


def save_passes(read, path: str | None, title: str = "") -> str | None:
    """``read()`` the convergence and save it to ``path`` (.svg) and the
    numbers beside it (.json). Never raises; the .svg path when saved."""
    if not path:
        return None
    try:
        data = read()
        Path(path).with_suffix(".json").write_text(
            json.dumps(data, indent=1) + "\n", encoding="utf-8"
        )
        return plot_passes(data, path, title)
    except Exception as error:  # pylint: disable=broad-exception-caught
        log.warning("No convergence plot saved to %s: %s", path, error)
        return None
