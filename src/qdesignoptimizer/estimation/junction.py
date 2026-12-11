"""A Josephson junction's energy from what fabrication measures, and the
transmon frequency that follows.

A junction is designed as an inductance Lj; fabrication gives its normal
resistance Rn (measured at room temperature on a probe station) or, once
cooled, its Josephson energy Ej. These convert between the three and
re-estimate a simulated transmon's frequency for the junction it actually
got. All values are in SI units (H, Ohm, Hz for energies E/h).
"""

from __future__ import annotations

import math
import re

from scipy.constants import e as ELEMENTARY_CHARGE
from scipy.constants import h as PLANCK
from scipy.constants import physical_constants

#: The superconducting gap of a thin aluminium film (eV), as calibrated
#: for the 202Q-lab junction process. It depends on the film (bulk
#: aluminium's is 180 ueV): give the one of your process (``gap_ev``).
ALUMINIUM_GAP_EV = 206e-6
#: A junction's resistance at millikelvin over the one measured at room
#: temperature, for the same process. Give your own
#: (``resistance_ratio``), or 1 for a resistance measured cold.
RESISTANCE_RATIO = 1.27

_REDUCED_FLUX_QUANTUM = physical_constants["mag. flux quantum"][0] / (2 * math.pi)


def josephson_energy_from_inductance(inductance: float) -> float:
    """Ej (Hz) of a junction of inductance ``inductance`` (H):
    ``Ej = (Phi0 / 2 pi)^2 / Lj``."""
    _positive(inductance, "inductance")
    return _REDUCED_FLUX_QUANTUM**2 / inductance / PLANCK


def inductance_from_josephson_energy(ej: float) -> float:
    """Lj (H) of a junction with Josephson energy ``ej`` (Hz)."""
    _positive(ej, "Josephson energy")
    return _REDUCED_FLUX_QUANTUM**2 / (ej * PLANCK)


def josephson_energy_from_resistance(
    resistance: float,
    gap_ev: float = ALUMINIUM_GAP_EV,
    resistance_ratio: float = RESISTANCE_RATIO,
) -> float:
    """Ej (Hz) of a junction with normal resistance ``resistance`` (Ohm),
    by Ambegaokar-Baratoff at zero temperature: ``Ic = pi Delta / (2 e
    Rn)``, ``Ej = hbar Ic / 2e``, so ``Ej / h = Delta / (8 e Rn)`` with
    Delta in eV.

    Rn is the resistance at millikelvin, which is higher than the one a
    probe station measures at room temperature, by a factor that depends
    on the process. ``resistance_ratio`` is that factor (cold over warm):
    the resistance given is multiplied by it. The defaults (206 ueV,
    1.27) are one process's pair, calibrated on cooled junctions; give
    ``resistance_ratio=1`` for a resistance measured cold.
    """
    _positive(resistance, "resistance")
    _positive(gap_ev, "gap")
    _positive(resistance_ratio, "resistance ratio")
    return gap_ev / (8 * ELEMENTARY_CHARGE * resistance * resistance_ratio)


def transmon_frequency_for_josephson_energy(
    simulated_freq: float,
    anharmonicity: float,
    designed_ej: float,
    fabricated_ej: float,
) -> float:
    """A simulated transmon's frequency (Hz) with the junction it got.

    The simulation found ``simulated_freq`` and ``anharmonicity`` (Hz, its
    magnitude, about the charging energy Ec) with a junction of
    ``designed_ej``. With ``f01 + Ec = sqrt(8 Ej Ec)`` and Ec unchanged
    (the capacitances are as drawn): ``f01' = (f01 + Ec) sqrt(Ej' / Ej) -
    Ec``. Scaling the simulated value keeps what the simulation knew
    beyond the formula (the resonator's pull, the participation).
    """
    for value, name in (
        (simulated_freq, "simulated frequency"),
        (anharmonicity, "anharmonicity"),
        (designed_ej, "designed Josephson energy"),
        (fabricated_ej, "fabricated Josephson energy"),
    ):
        _positive(value, name)
    return (simulated_freq + anharmonicity) * math.sqrt(
        fabricated_ej / designed_ej
    ) - anharmonicity


def squid_frequency_range(
    max_freq: float, anharmonicity: float, asymmetry: float
) -> tuple[float, float]:
    """The frequencies (Hz) a SQUID transmon can be tuned over.

    At zero flux the SQUID's Ej is its junctions' sum and the transmon is
    at ``max_freq``; at half a flux quantum Ej drops to ``asymmetry``
    (``d = |Ej1 - Ej2| / (Ej1 + Ej2)``) times that. The low end is the
    same rescaling as ``transmon_frequency_for_josephson_energy``, never
    below 0 (a symmetric SQUID tunes all the way down; the transmon
    formula itself no longer holds once Ej is near Ec there, so the low
    end is an estimate).
    """
    _positive(max_freq, "highest frequency")
    _positive(anharmonicity, "anharmonicity")
    if not 0 <= asymmetry <= 1:
        raise ValueError(f"a SQUID's asymmetry is from 0 to 1, not {asymmetry}")
    low = (max_freq + anharmonicity) * math.sqrt(asymmetry) - anharmonicity
    return max(low, 0.0), max_freq


_MEASURED = re.compile(r"^\s*([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)\s*(\S*)\s*$")
#: The SI prefixes each kind of value takes. A prefix is read as
#: written -- ``m`` is milli and ``M`` mega -- so "10 mOhm" is not taken
#: for 10 megaohm; only ``K`` (kilo) and ``g`` (giga), which can mean
#: nothing else, are read in the other case too.
_PREFIX = {
    "": 1.0,
    "k": 1e3,
    "K": 1e3,
    "M": 1e6,
    "G": 1e9,
    "g": 1e9,
    "u": 1e-6,
    "µ": 1e-6,  # micro sign
    "μ": 1e-6,  # Greek mu
    "n": 1e-9,
    "p": 1e-12,
}
_ENERGY_PREFIXES = ("", "k", "K", "M", "G", "g")
_RESISTANCE_PREFIXES = ("", "k", "K", "M")
_INDUCTANCE_PREFIXES = ("", "u", "µ", "μ", "n", "p")
_BASE = {"hz": "energy", "ohm": "resistance", "ω": "resistance", "h": "inductance"}


def _unit(unit: str) -> tuple[str, float] | None:
    """``(kind, factor to SI)`` of a unit such as ``kOhm``; None when it
    is not an energy, a resistance or an inductance with a prefix that
    kind takes. The base unit is read in any case, the prefix as written.
    """
    for base, kind in _BASE.items():
        if not unit.lower().endswith(base):
            continue
        prefix = unit[: len(unit) - len(base)]
        allowed = {
            "energy": _ENERGY_PREFIXES,
            "resistance": _RESISTANCE_PREFIXES,
            "inductance": _INDUCTANCE_PREFIXES,
        }[kind]
        if prefix in allowed:
            return kind, _PREFIX[prefix]
    return None


def josephson_energy_from_measurement(
    text: str | float,
    gap_ev: float = ALUMINIUM_GAP_EV,
    resistance_ratio: float = RESISTANCE_RATIO,
) -> float:
    """Ej (Hz) from what fabrication reports, by its unit: an energy
    (``"12.3 GHz"``), a normal resistance (``"8.1 kOhm"``, see
    ``josephson_energy_from_resistance`` for ``gap_ev`` and
    ``resistance_ratio``) or an inductance (``"14 nH"``). A prefix is
    read as written: ``MOhm`` is megaohm, and ``mOhm`` or ``mHz`` are
    refused.

    Raises:
        ValueError: For a value without one of these units, or not positive.
    """
    match = _MEASURED.match(str(text))
    if not match:
        raise ValueError(f"{text!r} is not a number with a unit")
    number, found = float(match.group(1)), _unit(match.group(2))
    if found is None:
        raise ValueError(
            f"{text!r}: give Ej in GHz, Rn in kOhm or Lj in nH (the unit says "
            "which; a prefix as written: MOhm is megaohm)"
        )
    kind, factor = found
    if kind == "energy":
        ej = number * factor
        _positive(ej, "Josephson energy")
        return ej
    if kind == "resistance":
        return josephson_energy_from_resistance(
            number * factor, gap_ev, resistance_ratio
        )
    return josephson_energy_from_inductance(number * factor)


def _positive(value: float, name: str) -> None:
    if not value > 0:
        raise ValueError(f"the {name} must be positive, not {value}")
