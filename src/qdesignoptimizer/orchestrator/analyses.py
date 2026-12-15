"""The analyses QDesignOptimizer ships (``engine/analysis.py`` says what
an analysis is).

Name one in a study's ``job.yaml``::

    analysis:
      function: qdesignoptimizer.orchestrator.analyses:last
      args: {parameters: {resonator_1_freq: Hz, resonator_1_kappa: Hz}}

A project adds its own in one of its ``code_modules``, in the same form:
``fn(records, **args)`` and ``fn_outputs(args, units)`` beside it.
"""

from __future__ import annotations


def last(records: list, parameters: dict) -> dict:
    """What the study ended at: the last iteration's value of each
    parameter named.

    Each is an output of the same name, in the unit ``parameters`` asks
    for (``{name: unit}``). The value is given in the unit the
    record keeps it in (its ``units``; QDO's by kind: Hz, fF), and the
    engine converts it to the one asked for."""
    if not records:
        return {"ok": False, "message": "no iteration finished"}
    last_record = records[-1]
    measured = last_record.get("parameters") or {}
    kept = last_record.get("units") or {}
    missing = sorted(set(parameters) - set(measured))
    if missing:
        return {"ok": False, "message": f"the last iteration measured no {missing}"}
    unknown = sorted(n for n in parameters if n not in kept)
    if unknown:
        # Without the record's unit the value cannot be converted, and
        # labelling it with the unit asked for could be off by 1e9.
        return {
            "ok": False,
            "message": f"the records keep no unit for {unknown}: QDO fixes "
            "one only for the parameter kinds it knows",
        }
    return {
        "outputs": {
            name: {"value": measured[name], "unit": kept[name]} for name in parameters
        }
    }


#: What each argument is, for the GUI's form.
last.ARGS = {  # type: ignore[attr-defined]
    "parameters": {
        "about": "the parameters to give as outputs, each with its unit",
        "kind": "mapping",
        "example": "resonator_R1_kappa: MHz",
    }
}


def last_outputs(args: dict, units: dict) -> dict:
    """``last`` gives the parameters it is asked for, in their units."""
    del units
    return {
        str(name): {"unit": unit, "error": False}
        for name, unit in (args.get("parameters") or {}).items()
    }


# -- anticrossing --------------------------------------------------------------


def _hyperbola(x, s, xc, g):
    import numpy as np

    return np.sqrt((s * (x - xc)) ** 2 + (2 * g) ** 2)


def anticrossing(
    records: list,
    var: str,
    near: float | None = None,
    output: str = "g",
    drop_lowest: int = 1,
    plot: bool = True,
) -> dict:
    """g and the crossing of two modes swept through an anticrossing.

    Each record is a sweep point with ``var`` among its values and the
    mode frequencies (``*_freq``, Hz) among its parameters. The pair is
    the two modes nearest ``near`` (Hz; safer when a spurious mode is
    there), else the two above the lowest ``drop_lowest``. The splitting
    itself is fitted by least squares,
    ``sqrt(s**2 (x - xc)**2 + (2 g)**2)``, not its square as a parabola
    (that lets the far points set the minimum).

    Outputs: ``output`` (g, Hz, with its error), ``Lc`` (the crossing, in
    ``var``'s unit), ``slope`` (Hz per that unit), ``f0`` (the pair's
    mean at the crossing), ``bracketed``. Holds only when bracketed: the
    crossing inside the window with two points or more on each side, and
    no point clearly below the fitted 2g; otherwise ``retry_with`` is the
    same window re-centred on the fitted crossing. A point that lacks a
    mode other points have is left out: its pair could be another one.
    """
    import math

    import numpy as np

    from .engine.units import parse_quantity

    # YAML 1.1 reads 7.0e9 as text.
    near = float(near) if near is not None else None
    drop_lowest = int(drop_lowest)
    solved = [
        (
            record,
            sorted(
                float(v)
                for k, v in (record.get("parameters") or {}).items()
                if str(k).endswith("_freq")
                and isinstance(v, (int, float))
                and not isinstance(v, bool)
                and math.isfinite(v)
            ),
        )
        for record in records
        if record.get("status", "done") == "done"
    ]
    modes = max((len(freqs) for _, freqs in solved), default=0)
    lacking = sum(len(freqs) < modes for _, freqs in solved)
    left_out = f"; {lacking} left out: a mode's frequency missing" if lacking else ""
    rows, unit = [], ""

    def swept(record):
        value = (record.get("values") or {}).get(var)
        if value is None:
            value = (record.get("design_variables") or {}).get(var)
        return value

    for record, freqs in solved:
        if len(freqs) < modes:
            continue
        if near is not None:
            pair = sorted(sorted(freqs, key=lambda f: abs(f - near))[:2])
        else:
            pair = freqs[drop_lowest : drop_lowest + 2]
        if len(pair) != 2:
            continue
        at, given = parse_quantity(swept(record))
        unit = given.name
        rows.append((at, pair[0], pair[1]))
    rows.sort()
    if len(rows) < 4:
        return {
            "ok": False,
            "message": f"{len(rows)} points with a pair of modes; need 4 or more"
            + left_out,
        }
    x = np.array([r[0] for r in rows])
    y = np.array([r[2] - r[1] for r in rows])
    mean = np.array([(r[1] + r[2]) / 2 for r in rows])
    from scipy.optimize import curve_fit

    a, b, c = np.polyfit(x, y**2, 2)
    if a > 0:
        xc0 = -b / (2 * a)
        g0 = math.sqrt(max(c - b * b / (4 * a), (y.min() / 2) ** 2 * 0.25)) / 2
        s0 = math.sqrt(a)
    else:
        xc0, g0 = x[np.argmin(y)], y.min() / 2
        s0 = (y.max() - y.min()) / max(x.max() - x.min(), 1e-9) * 2
    try:
        popt, pcov = curve_fit(
            _hyperbola, x, y, p0=[s0, xc0, max(g0, 1.0)], maxfev=20000
        )
    except RuntimeError as exc:
        return {"ok": False, "message": f"the fit did not converge: {exc}"}
    s, xc, g = abs(popt[0]), float(popt[1]), abs(float(popt[2]))
    errors = np.sqrt(np.diag(pcov)) if np.all(np.isfinite(pcov)) else [math.nan] * 3
    noise = float(np.sqrt(np.mean((y - _hyperbola(x, s, xc, g)) ** 2)))
    below = [float(v) for v, w in zip(x, y) if w < 2 * g - 2 * noise]
    left, right = int((x < xc).sum()), int((x > xc).sum())
    problems = []
    if not (x.min() < xc < x.max() and left >= 2 and right >= 2):
        problems.append(
            f"the crossing at {xc:.2f} {unit} is not bracketed ({left} points "
            f"below, {right} above, window {x.min():.2f}..{x.max():.2f})"
        )
    if below:
        problems.append(f"splittings below the fitted 2g at {below}")
    f0 = float(np.interp(xc, x, mean))
    outputs = {
        output: {"value": g, "error": float(errors[2]), "unit": "Hz"},
        "Lc": {"value": xc, "error": float(errors[1]), "unit": unit},
        "slope": {
            "value": s,
            "error": float(errors[0]),
            "unit": f"Hz/{unit}" if unit else "Hz",
        },
        "f0": {"value": f0, "unit": "Hz"},
        "bracketed": not problems,
    }
    message = (
        f"g {g / 1e6:.3f} ± {errors[2] / 1e6:.3f} MHz, Lc {xc:.2f} ± "
        f"{errors[1]:.2f} {unit}, {len(rows)} points, rms residual "
        f"{noise / 1e6:.3f} MHz{left_out}"
    )
    result: dict = {"outputs": outputs, "ok": not problems, "message": message}
    if problems:
        result["message"] = "; ".join(problems) + "; " + message
        if math.isfinite(xc):
            # every point of it, those left out too
            window = sorted(
                parse_quantity(value)[0]
                for record in records
                if (value := swept(record)) is not None
            )
            centre = (window[0] + window[-1]) / 2
            result["retry_with"] = {
                "sweep": {
                    var: [f"{xc + (v - centre):.6g} {unit}".strip() for v in window]
                }
            }
    if plot:
        result["figures"] = {"anticrossing.png": _plot(x, rows, y, s, xc, g, var, unit)}
    return result


anticrossing.ARGS = {  # type: ignore[attr-defined]
    "var": {"about": "the design variable swept", "kind": "variable"},
    "near": {
        "about": "a frequency in Hz: the two modes nearest it are the pair. "
        "Empty: the two above the lowest drop_lowest modes",
        "example": "7.0e9",
    },
    "output": {
        "about": "the name of g. A parameter target's name has it judged "
        "against that target",
        "kind": "parameter",
    },
    "drop_lowest": {"about": "how many of the lowest modes are not the pair"},
    "plot": {"about": "whether it draws the fit (true or false)"},
}


def anticrossing_outputs(args: dict, units: dict) -> dict:
    """g in Hz, the crossing in the swept variable's unit, the slope in
    Hz per that unit."""
    unit = units.get(args["var"], "")
    return {
        args.get("output", "g"): {"unit": "Hz", "error": True},
        "Lc": {"unit": unit, "error": True},
        "slope": {"unit": f"Hz/{unit}" if unit else "Hz", "error": True},
        "f0": {"unit": "Hz"},
        "bracketed": {"unit": None},
    }


def _plot(x, rows, y, s, xc, g, var, unit):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(x, [r[1] / 1e9 for r in rows], "o-", label="lower")
    ax1.plot(x, [r[2] / 1e9 for r in rows], "o-", label="upper")
    ax1.set(xlabel=f"{var} ({unit})", ylabel="frequency (GHz)", title="The pair")
    ax1.legend()
    ax2.plot(x, y / 1e6, "o", label="measured")
    xs = np.linspace(x.min(), x.max(), 200)
    ax2.plot(xs, _hyperbola(xs, s, xc, g) / 1e6, "-", label="fit")
    ax2.axvline(xc, ls=":", c="grey")
    ax2.axhline(2 * g / 1e6, ls=":", c="grey")
    ax2.set(xlabel=f"{var} ({unit})", ylabel="splitting (MHz)")
    ax2.set_title(f"g = {g / 1e6:.2f} MHz, Lc = {xc:.1f} {unit}")
    ax2.legend()
    fig.tight_layout()
    return fig
