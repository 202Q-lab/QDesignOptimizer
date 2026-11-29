"""Fit the readout-filter anticrossing of a length sweep: g and the
crossing length.

Each sweep point is one completed sequencer study (one iteration) of the
coupled readout + filter (+ qubit) eigenmode model at its own filter
length. Near the crossing the readout-filter pair is split by

    splitting(L) = sqrt(s**2 * (L - Lc)**2 + (2 g)**2)

with s the detuning slope (Hz per length unit). The splitting itself is
fitted (least squares, with uncertainties), not splitting**2 as a
parabola: unweighted, the parabola lets the far points set the minimum
(PBC V10 RF1: 14.1 MHz from the parabola where a measured point capped g
at 12.0 MHz).

The pair: the two modes nearest --near (the readout's frequency), or,
without it, the modes left after dropping the lowest --drop-lowest. A
chip can have spurious modes (V10: a 4.88 GHz mode with no junction
participation) that make "drop the lowest" pick the wrong pair, so
--near is the safer choice.

Trusted only when bracketed: Lc inside the window, >= 2 points on each
side, and no measured splitting clearly below the fitted 2g.

Usage:
    python fit_anticrossing.py <project> <id or folder> ... \
        --var design_var_length_resonator_RF1 --near 7.0e9 \
        [--g-target 11.795e6] [--plot out.png] [--json out.json]

<id> is a study id (x-ab12-...): its latest finished folder under
<project>/out/completed/ is used; a point still running is skipped and
named. Exit code 0 when bracketed, 3 when not (shift the window once, as
the skill says), 2 on bad input or too few finished points.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np


def _folder(project: Path, ref: str) -> Path:
    path = Path(ref)
    if path.is_dir():
        return path
    done = project / "out" / "completed"
    # A full id (x-ab12-b1_ro_rf) or its short form (x-ab12).
    hits = sorted(
        (p for p in done.glob(f"{ref}[-_]*") if not p.name.endswith("_failed")),
        key=lambda p: p.name,
    )
    if not hits:
        raise SystemExit(f"no completed folder for {ref} in {done}")
    return hits[-1]


def _length(folder: Path, var: str) -> float:
    """The swept value the study ran with, in its own unit (um)."""
    for name in ("design_variables.json", "resolved/design_variables.json"):
        path = folder / name
        if path.exists():
            values = json.loads(path.read_text("utf-8"))
            if var in values:
                match = re.match(r"\s*([-+0-9.eE]+)", str(values[var]))
                if match:
                    return float(match.group(1))
    raise SystemExit(f"{folder.name}: no {var} in its design_variables.json")


def _freqs(folder: Path) -> list[float] | None:
    """The mode frequencies, or None while the study has not finished
    (its completed folder exists from the moment it starts)."""
    path = folder / "result.json"
    if not path.exists():
        return None
    result = json.loads(path.read_text("utf-8"))
    status = result.get("status")
    if status != "done":
        if status in ("failed", "error"):
            raise SystemExit(f"{folder.name}: status {status}")
        return None
    outputs = result.get("outputs") or {}
    return sorted(
        float(v)
        for k, v in outputs.items()
        if k.endswith("_freq") and isinstance(v, (int, float))
    )


def _pair(freqs: list[float], near: float | None, drop_lowest: int):
    if near is not None:
        two = sorted(sorted(freqs, key=lambda f: abs(f - near))[:2])
    else:
        two = freqs[drop_lowest : drop_lowest + 2]
    return two if len(two) == 2 else None


def _hyperbola(L, s, Lc, g):
    return np.sqrt((s * (L - Lc)) ** 2 + (2 * g) ** 2)


def fit(lengths, splittings):
    """Least-squares fit of the splitting.

    Returns:
        dict: Lc, g, slope s (Hz per unit), their standard errors, the
        residuals, bracketed (with why when not), below_floor (points
        clearly under 2g).
    """
    from scipy.optimize import curve_fit

    L = np.asarray(lengths, float)
    y = np.asarray(splittings, float)
    # Start from the parabola of y**2 (good enough as a first guess).
    a, b, c = np.polyfit(L, y**2, 2)
    if a > 0:
        Lc0 = -b / (2 * a)
        g0 = math.sqrt(max(c - b * b / (4 * a), (y.min() / 2) ** 2 * 0.25)) / 2
        s0 = math.sqrt(a)
    else:
        Lc0, g0 = L[np.argmin(y)], y.min() / 2
        s0 = (y.max() - y.min()) / max(L.max() - L.min(), 1e-9) * 2
    try:
        popt, pcov = curve_fit(
            _hyperbola, L, y, p0=[s0, Lc0, max(g0, 1.0)], maxfev=20000
        )
    except RuntimeError as exc:
        return {"bracketed": False, "why": f"the fit did not converge: {exc}"}
    s, Lc, g = abs(popt[0]), popt[1], abs(popt[2])
    err = np.sqrt(np.diag(pcov)) if np.all(np.isfinite(pcov)) else [math.nan] * 3
    resid = y - _hyperbola(L, s, Lc, g)
    noise = float(np.sqrt(np.mean(resid**2)))
    below = [float(l) for l, v in zip(L, y) if v < 2 * g - 2 * noise]
    left, right = int((L < Lc).sum()), int((L > Lc).sum())
    out = {
        "Lc": float(Lc),
        "g": float(g),
        "slope": float(s),
        "err": {"Lc": float(err[1]), "g": float(err[2]), "slope": float(err[0])},
        "rms_resid": noise,
        "points_left": left,
        "points_right": right,
        "below_floor": below,
        "g_upper_bound": float(y.min() / 2),
    }
    problems = []
    if not (L.min() < Lc < L.max() and left >= 2 and right >= 2):
        problems.append(
            f"crossing at {Lc:.2f} is not bracketed ({left} points below, "
            f"{right} above, window {L.min():.2f}..{L.max():.2f})"
        )
    if below:
        problems.append(
            f"measured splittings below the fitted 2g at {below}: the fit is "
            "not trustworthy"
        )
    out["bracketed"] = not problems
    if problems:
        out["why"] = "; ".join(problems)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("project", type=Path)
    ap.add_argument("refs", nargs="+")
    ap.add_argument("--var", required=True, help="the swept design variable")
    ap.add_argument(
        "--near",
        type=float,
        default=None,
        help="Hz: take the two modes nearest this (the readout's frequency)",
    )
    ap.add_argument(
        "--drop-lowest",
        type=int,
        default=1,
        help="without --near: modes below the pair to drop",
    )
    ap.add_argument("--g-target", type=float, default=None, help="Hz")
    ap.add_argument("--plot", type=Path)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args(argv)

    rows, waiting = [], []
    for ref in args.refs:
        folder = _folder(args.project, ref)
        freqs = _freqs(folder)
        if freqs is None:
            waiting.append(folder.name)
            continue
        two = _pair(freqs, args.near, args.drop_lowest)
        if two is None:
            print(f"{folder.name}: fewer than 2 modes for the pair")
            return 2
        rows.append(
            {
                "study": folder.name,
                "L": _length(folder, args.var),
                "f_lo": two[0],
                "f_hi": two[1],
                "split": two[1] - two[0],
            }
        )
    if waiting:
        print(f"not finished yet, skipped: {', '.join(waiting)}")
    rows.sort(key=lambda r: r["L"])
    if len(rows) < 4:
        print(f"{len(rows)} finished points; need at least 4 (8 recommended)")
        return 2

    res = fit([r["L"] for r in rows], [r["split"] for r in rows])
    if "Lc" in res:
        # The pair's mean at the crossing (the lumped g needs it).
        L_all = [r["L"] for r in rows]
        mid = [(r["f_lo"] + r["f_hi"]) / 2 for r in rows]
        res["f0"] = float(np.interp(res["Lc"], L_all, mid))
    print(f"{'L':>10} {'f_lo GHz':>10} {'f_hi GHz':>10} {'split MHz':>10}  study")
    for r in rows:
        print(
            f"{r['L']:10.2f} {r['f_lo'] / 1e9:10.5f} {r['f_hi'] / 1e9:10.5f} "
            f"{r['split'] / 1e6:10.3f}  {r['study']}"
        )
    print(f"any point bounds g <= {res.get('g_upper_bound', math.nan) / 1e6:.3f} MHz")
    if "Lc" in res:
        e = res["err"]
        print(
            f"fit: Lc = {res['Lc']:.2f} +- {e['Lc']:.2f}, "
            f"g = {res['g'] / 1e6:.3f} +- {e['g'] / 1e6:.3f} MHz, "
            f"slope = {res['slope'] / 1e6:.4f} MHz per unit, "
            f"rms residual {res['rms_resid'] / 1e6:.3f} MHz"
        )
        print(f"pair's mean at the crossing: {res['f0'] / 1e9:.5f} GHz")
        if args.g_target:
            rel = res["g"] / args.g_target - 1
            print(
                f"g vs target {args.g_target / 1e6:.3f} MHz: {rel * 100:+.1f}% "
                f"(+- {e['g'] / args.g_target * 100:.1f}%)"
            )
    print("bracketed" if res["bracketed"] else f"NOT trusted: {res['why']}")

    if args.json:
        args.json.write_text(
            json.dumps(
                {"points": rows, "fit": res, "var": args.var, "skipped": waiting},
                indent=2,
                default=float,
            ),
            "utf-8",
        )
    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        L = np.array([r["L"] for r in rows])
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
        ax1.plot(L, [r["f_lo"] / 1e9 for r in rows], "o-", label="lower")
        ax1.plot(L, [r["f_hi"] / 1e9 for r in rows], "o-", label="upper")
        ax1.set(xlabel=args.var, ylabel="frequency (GHz)", title="The pair")
        ax1.legend()
        ax2.plot(L, [r["split"] / 1e6 for r in rows], "o", label="measured")
        if "Lc" in res:
            xs = np.linspace(L.min(), L.max(), 200)
            ax2.plot(
                xs,
                _hyperbola(xs, res["slope"], res["Lc"], res["g"]) / 1e6,
                "-",
                label="fit",
            )
            ax2.axvline(res["Lc"], ls=":", c="grey")
            ax2.axhline(2 * res["g"] / 1e6, ls=":", c="grey")
            ax2.set_title(
                f"g = {res['g'] / 1e6:.2f} ± {res['err']['g'] / 1e6:.2f} MHz, "
                f"Lc = {res['Lc']:.1f}"
            )
        ax2.set(xlabel=args.var, ylabel="splitting (MHz)")
        ax2.legend()
        fig.tight_layout()
        fig.savefig(args.plot, dpi=120)
    return 0 if res["bracketed"] else 3


if __name__ == "__main__":
    sys.exit(main())
