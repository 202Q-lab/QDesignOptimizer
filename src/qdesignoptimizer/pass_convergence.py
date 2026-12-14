"""How an Ansys solve converged, pass by pass, kept as a small SVG plot.

Ansys refines its mesh in adaptive passes until the change between two
passes is below the setup's limit (``delta_f`` of an eigenmode setup,
``percent_error`` of a Q3D one) or the passes run out. Saved after each
solve, next to the Ansys picture of the model:

* ``passes_<n>.svg`` beside ``model_<n>.png`` (``passes_path``) -- the
  change between passes (log scale) with the limit, the mesh size, and
  for an eigenmode solve each mode's frequency, pass by pass. A
  driven-modal (scattering) solve converges on the change of its S
  parameters, ``max_delta_s``, not in percent;
* ``passes_<n>.json`` -- the same numbers: ``delta`` (the change from the
  pass before, Ansys's column named in ``delta_label``) and ``limit``,
  both in ``unit`` (``%``, or ``""`` for the S parameters' change), and
  the verdict (``verdict``): ``converged``, ``final_delta``, ``after_pass``.

Nothing here raises: a missing plot must not fail the simulation.
"""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path
from typing import Any, Mapping

from qdesignoptimizer.logger import log

#: The report drawn in HFSS to read each mode's frequency per pass;
#: deleted again after.
FREQUENCY_REPORT = "qdo_freq_vs_pass"


def passes_path(picture: str | None) -> str | None:
    """Where the convergence plot of the solve pictured in ``picture``
    goes, in its folder: ``model_3.png`` -> ``passes_3.svg``, any other
    ``x.png`` -> ``x_passes.svg``. None for None."""
    if not picture:
        return None
    path = Path(picture)
    if path.stem.startswith("model_"):
        return str(path.with_name(f"passes_{path.stem[len('model_'):]}.svg"))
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
        "delta": ([_number(v) for v in table[columns[1]]] if len(columns) > 1 else []),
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
            out[str(mode)] = [_ghz(_number(v)) for v in table[columns[int(index)]]]
    return out


def _ghz(value: float | None) -> float | None:
    """A frequency in GHz, whatever unit the export used: AEDT writes Hz
    or GHz depending on the report's units, and a qubit or resonator is
    between 0.1 and 100 GHz."""
    if value is None:
        return None
    if abs(value) > 1e5:  # Hz
        return value / 1e9
    if abs(value) > 1e3:  # MHz
        return value / 1e3
    return value


def eigenmode_passes(setup, modes: Mapping[str, int], limit=None) -> dict:
    """An eigenmode solve's convergence: the table, and each simulated
    mode's frequency per pass when HFSS gives it (``modes``: name ->
    eigenmode index counted from 0)."""
    data: dict[str, Any] = {
        "solver": "HFSS eigenmode",
        "limit": _number(limit),
        "unit": "%",
    }
    data.update(_table(setup))
    try:
        data["frequencies_GHz"] = _frequencies(setup, modes)
    except Exception as error:  # pylint: disable=broad-exception-caught
        log.warning("No frequencies per pass read from HFSS: %s", error)
        data["frequencies_GHz"] = {}
    return data


def capacitance_passes(setup, limit=None, min_converged: int = 1) -> dict:
    """A Q3D capacitance solve's convergence table, and how many passes
    in a row must be within the limit (``min_converged``; Q3D's setup in
    qiskit-metal asks for 2)."""
    data: dict[str, Any] = {
        "solver": "Q3D capacitance",
        "limit": _number(limit),
        "unit": "%",
        "min_converged": int(min_converged),
    }
    data.update(_table(setup))
    return data


def scattering_passes(setup, limit=None, min_converged: int = 1) -> dict:
    """A driven-modal solve's convergence table: the change of the S
    parameters between passes (``max_delta_s``, a magnitude, not %), and
    how many passes in a row must be within it (``min_converged``)."""
    data = {
        "solver": "HFSS driven modal",
        "limit": _number(limit),
        "unit": "",
        "min_converged": int(min_converged),
    }
    data.update(_table(setup))
    return data


def verdict(data: dict) -> dict:
    """Whether a solve converged: ``converged`` (True when the last
    ``min_converged`` changes between passes, 1 by default, are all within
    ``limit``, as Ansys asks; None when that is not known), ``final_delta``
    (the last change, in ``unit``) and ``after_pass``."""
    shown = [
        (p, d)
        for p, d in zip(data.get("passes") or [], data.get("delta") or [])
        if d is not None
    ]
    last = shown[-1] if shown else (None, None)
    limit = data.get("limit")
    needed = max(1, int(data.get("min_converged") or 1))
    converged = None
    if last[1] is not None and limit:
        converged = len(shown) >= needed and all(d <= limit for _, d in shown[-needed:])
    return {
        "converged": converged,
        "final_delta": last[1],
        "after_pass": last[0],
    }


def plot_passes(data: dict, path: str, title: str = "") -> str:
    """The convergence as a small SVG (text kept as text): the change
    between passes against the limit and the mesh size, and above it each
    mode's frequency when there are any."""
    # Without pyplot: the plot goes to a file, and the backend of the
    # session (a notebook's inline figures) is left as it is.
    from matplotlib import rc_context
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    frequencies = {m: v for m, v in (data.get("frequencies_GHz") or {}).items() if v}
    passes = data["passes"]
    unit = " %" if data.get("unit", "%") == "%" else ""
    with rc_context({"svg.fonttype": "none", "svg.hashsalt": "qdo"}):
        rows = 2 if frequencies else 1
        fig = Figure(figsize=(5.6, 2.5 * rows + 0.6))
        axes = fig.subplots(rows, 1, sharex=True, squeeze=False)
        axes = [a for (a,) in axes]
        if frequencies:
            top = axes[0]
            for mode, values in frequencies.items():
                top.plot(range(1, len(values) + 1), values, "o-", ms=3, label=mode)
            top.set_ylabel("frequency (GHz)")
            top.legend(fontsize=7, loc="best")
        bottom = axes[-1]
        shown = [(p, d) for p, d in zip(passes, data["delta"]) if d is not None]
        if shown:
            bottom.semilogy(
                [p for p, _ in shown],
                [max(d, 1e-6) for _, d in shown],
                "o-",
                ms=3,
                color="#2a78d6",
                label="change from the pass before",
            )
        if data.get("limit"):
            bottom.axhline(
                data["limit"],
                color="#eb6834",
                ls="--",
                lw=1,
                label=f"limit, {data['limit']:g}{unit}",
            )
        bottom.set_ylabel(
            "change (%)" if unit else data.get("delta_label") or "change", fontsize=8
        )
        # 1, 2, 5 in each decade over a narrow range, so it has labels too.
        spread = [d for _, d in shown if d > 0] + [data.get("limit") or 0]
        spread = [v for v in spread if v > 0]
        narrow = not spread or max(spread) / min(spread) < 100
        bottom.yaxis.set_major_locator(
            LogLocator(base=10, subs=(1.0, 2.0, 5.0) if narrow else (1.0,))
        )
        bottom.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        bottom.yaxis.set_minor_formatter(NullFormatter())
        last = shown[-1][1] if shown else None
        limit = data.get("limit")
        said = ""
        judged = verdict(data)
        if last is not None and limit:
            needed = max(1, int(data.get("min_converged") or 1))
            in_a_row = 0
            for _, d in reversed(shown):
                if d > limit:
                    break
                in_a_row += 1
            said = (
                f"converged: {last:.3g}{unit} within the {limit:g}{unit} limit"
                + (f", {needed} passes in a row" if needed > 1 else "")
                if judged["converged"]
                else f"not converged: {last:.3g}{unit} after pass {shown[-1][0]}, "
                f"limit {limit:g}{unit}"
                + (
                    f" ({in_a_row} of {needed} passes in a row within it)"
                    if needed > 1 and in_a_row
                    else ""
                )
            )
            low = min([limit] + [d for _, d in shown if d > 0])
            bottom.set_ylim(bottom=low / 1.6)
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
                label="mesh, "
                + (data.get("elements_label") or "elements").lstrip("# ").lower()
                + " (right)",
            )
            # Log too: the mesh grows by a share each pass (20-30 %).
            mesh.set_yscale("log")
            sizes = [e for _, e in elements if e > 0]
            mesh.yaxis.set_major_locator(
                LogLocator(
                    base=10,
                    subs=(
                        (1.0, 2.0, 5.0)
                        if sizes and max(sizes) / min(sizes) < 100
                        else (1.0,)
                    ),
                )
            )
            mesh.yaxis.set_major_formatter(FuncFormatter(lambda v, _: _count(v)))
            mesh.yaxis.set_minor_formatter(NullFormatter())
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
        if title or said:
            fig.suptitle("\n".join(s for s in (title, said) if s), fontsize=9)
        fig.tight_layout()
        fig.savefig(path, format="svg", metadata={"Date": None})
    return path


def _count(value: float) -> str:
    """A mesh size short: 2000 -> 2k, 1500000 -> 1.5M."""
    for size, suffix in ((1e6, "M"), (1e3, "k")):
        if value >= size:
            return f"{value / size:g}{suffix}"
    return f"{value:g}"


def save_passes(read, path: str | None, title: str = "") -> str | None:
    """``read()`` the convergence and save it to ``path`` (.svg) and the
    numbers beside it (.json). Never raises; the .svg path when saved."""
    if not path:
        return None
    try:
        data = read()
        data = {**data, **verdict(data)}
        Path(path).with_suffix(".json").write_text(
            json.dumps(data, indent=1) + "\n", encoding="utf-8"
        )
        return plot_passes(data, path, title)
    except Exception as error:  # pylint: disable=broad-exception-caught
        log.warning("No convergence plot saved to %s: %s", path, error)
        return None
