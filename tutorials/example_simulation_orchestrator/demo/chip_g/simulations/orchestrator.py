"""Demo project chip_g: a sweep with an analysis, no Ansys.

A filter resonator RF1 is swept through a readout resonator at 7 GHz:
``study_sequences/g_sweep.yaml`` solves ``RF1.frequency`` at eight
filter lengths, and the ``anticrossing`` analysis fits the coupling g
and the length where the two cross. The "solve" is the demo backend's
5 s sleep, answering with a toy anticrossing (``TOY`` below) -- so the
sweep, its fit, its plot and the report can be tried before a real
eigenmode sweep, which takes hours.
"""

import json
from pathlib import Path

from qdesignoptimizer.orchestrator.backends.demo import DemoBackend

#: The design folder (out/ and store.json go here).
ROOT = Path(__file__).resolve().parents[1]

#: What the toy solver answers with: two modes, the readout at ``f0`` and
#: the filter falling by ``slope`` Hz per um of ``var``, that cross at
#: ``Lc`` um and split there by 2 g; ``noise`` (Hz) gives the fit an error.
TOY = {
    "var": "RF1_value",
    "Lc": 8222.8,
    "g": 12.16e6,
    "slope": 0.8645e6,
    "f0": 7.0e9,
    "noise": 2.0e4,
}


def make_backend():
    """The factory qdesignoptimizer.orchestrator calls."""
    store = ROOT / "store.json"
    if not store.exists():
        # The filter's length, with its unit: the sweep steps it in um.
        store.write_text(json.dumps({"RF1_value": "8000um"}), encoding="utf-8")
    backend = DemoBackend(ROOT, ("RF1",))
    backend.toy = TOY
    # The coupling the design asks for, and how close the fit must come.
    backend.params = {"RO1_RF1_g": 11.795e6}
    backend.specs = {"RO1_RF1_g": {"tolerance": 0.05, "unit": "Hz"}}
    return backend
