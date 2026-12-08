"""Print the Q3D capacitance matrices of a completed orchestrator study, and
the calibrated coupling-capacitance target (SKILL.md, step 5b).

QDO keeps each iteration's matrices (fF, Maxwell form: mutual entries are
negative) in the study's ``<chip>_<time>.npy``. Conductor names are Ansys's
(``<part>_<component>``); the readout's net may carry the qubit comb's
name when they are wired together, and ground is the net with by far the
largest self-capacitance.

Usage:
    python read_cap_matrix.py <completed folder> [--iteration -1]
        [--pair <conductor A> <conductor B>]
        [--g-sweep HZ --g-target HZ] [--f0 HZ] [--var <design variable>]

With --pair it prints that mutual entry; with --g-sweep/--g-target too,
that target:  C_target = C_AB * g_target / g_sweep
(g follows the coupling capacitance about in proportion while the
resonators' own capacitances barely move: PBC V10 measured g ~
Cg**(1.25 +- 0.16), good for steps of ~20%). With --f0 it also prints
the lumped g = Cg / (2 sqrt(Ca Cb)) * f0, which is low in absolute terms
(V10: 25-32%) and only useful calibrated on a sweep.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def matrices(folder: Path, iteration: int):
    files = sorted(folder.glob("*.npy"))  # <chip name>_<time>.npy
    if not files:
        raise SystemExit(f"no .npy in {folder}")
    record = np.load(files[-1], allow_pickle=True)[0]
    results = record.get("optimization_results") or []
    if not results:
        raise SystemExit("no optimization_results in the .npy")
    it = results[iteration]
    mats = it.get("capacitance_matrix") or []
    if not mats:
        raise SystemExit("this iteration has no capacitance matrix")
    return mats, it.get("design_variables") or {}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folder", type=Path)
    ap.add_argument("--iteration", type=int, default=-1)
    ap.add_argument("--pair", nargs=2, metavar=("A", "B"))
    ap.add_argument("--g-sweep", type=float, help="g from the anticrossing, Hz")
    ap.add_argument("--g-target", type=float, help="Hz")
    ap.add_argument("--var", help="a design variable to print as run")
    ap.add_argument(
        "--f0", type=float, help="Hz: the pair's mean at the crossing, for the lumped g"
    )
    args = ap.parse_args(argv)

    mats, variables = matrices(args.folder, args.iteration)
    if args.var:
        print(f"{args.var} = {variables.get(args.var)}")
    import pandas as pd

    with pd.option_context("display.width", 200, "display.max_columns", 20):
        for n, m in enumerate(mats, 1):
            print(f"--- capacitance study {n} (fF)")
            print(m.round(3).to_string())
            ground = max(m.columns, key=lambda c: m.loc[c, c])
            print(f"ground net (largest self-capacitance): {ground}")
    if args.pair:
        a, b = args.pair
        m = next((m for m in mats if a in m.columns and b in m.columns), None)
        if m is None:
            print(f"no matrix has both {a} and {b}")
            return 2
        c_ab = float(m.loc[a, b])
        print(f"C[{a}, {b}] = {c_ab:.4f} fF")
        c_a, c_b = float(m.loc[a, a]), float(m.loc[b, b])
        print(f"C[{a}, {a}] = {c_a:.3f} fF, C[{b}, {b}] = {c_b:.3f} fF")
        if args.f0:
            g_cap = abs(c_ab) / (2 * (c_a * c_b) ** 0.5) * args.f0
            print(f"lumped g = {g_cap / 1e6:.3f} MHz (uncalibrated)")
        if args.g_sweep and args.g_target:
            target = c_ab * args.g_target / args.g_sweep
            print(
                f"capacitance target: {target:.4f} fF "
                f"(x {args.g_target / args.g_sweep:.4f} = g_target/g_sweep)"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
