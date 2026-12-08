"""What a MiniStudy's own values would make go wrong, told before a solve.

QDO takes these as they are: the solver then fails, solves nothing, or
gives a number that is not the one asked for.
"""

from __future__ import annotations

import math
from numbers import Real
from typing import Any, Callable

from . import qdo_conductors

#: Anything but lambda_4 is computed as lambda_2, unsaid.
_RESONATORS = ("lambda_4", "lambda_2")
_ABOVE_ZERO = (
    "percent_error",
    "mode_freq_GHz",
    "impedance_ohm",
    "charge_line_impedance_Ohm",
)


def value_problems(
    study: Any, conductors: Callable[[list], list[list[str]] | None] | None = None
) -> list[str]:
    """The values of a built MiniStudy, and of the capacitance studies it
    chains, that cannot be meant. Those of an eigenmode solve only when the
    study has one.

    Args:
        conductors: Those of a model of some components, when the design is
            known (``qdo_conductors.conductors``).
    """
    chained = list(getattr(study, "capacitance_matrix_studies", None) or [])
    only = bool(getattr(study, "run_capacitance_studies_only", False))
    eigenmode = bool(getattr(study, "modes", None)) and not only
    problems = []
    if not eigenmode and not chained:
        problems.append(
            "nothing would be simulated: "
            + (
                "run_capacitance_studies_only is on and it has none"
                if only
                else "it has no modes and no capacitance studies"
            )
        )
    if eigenmode:
        problems += _components(study) + _passes(study) + _above_zero(study, "delta_f")
    for n, one in enumerate(chained, 1):
        found = _components(one) + _passes(one)
        for name in _ABOVE_ZERO:
            found += _above_zero(one, name)
        nets = conductors(one.qiskit_component_names) if conductors else None
        found += qdo_conductors.problems(one, nets)
        found += _islands(one)
        kind = getattr(one, "resonator_type", None)
        if kind is not None and kind not in _RESONATORS:
            found.append(f"resonator_type: {kind!r} is not {' or '.join(_RESONATORS)}")
        problems += [f"capacitance study {n}: {x}" for x in found]
    return problems


def _islands(study: Any) -> list[str]:
    """Of a decay into a charge line: QDO reads the matrix for one island
    and ground, or for two and the ground plane, after the solve."""
    if not hasattr(study, "charge_line_capacitance_name"):
        return []
    islands = getattr(study, "mode_capacitance_name", None)
    if isinstance(islands, str):
        return []
    if not (
        isinstance(islands, list)
        and len(islands) == 2
        and all(isinstance(x, str) for x in islands)
    ):
        return [
            f"mode_capacitance_name: {islands!r} is neither one conductor (a "
            "grounded island) nor a list of two (a floating pair)"
        ]
    if not getattr(study, "ground_plane_capacitance_name", None):
        return [
            "ground_plane_capacitance_name: needed with two islands (such as "
            "ground_main_plane)"
        ]
    return []


def _components(study: Any) -> list[str]:
    if getattr(study, "qiskit_component_names", None):
        return []
    return ["qiskit_component_names: no component is simulated"]


def _number(value: Any) -> bool:
    return (
        isinstance(value, Real)
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _passes(study: Any) -> list[str]:
    value = getattr(study, "nbr_passes", None)
    if value is None or (_number(value) and value >= 1 and value == int(value)):
        return []
    return [f"nbr_passes: {value!r} is not a whole number of 1 or more"]


def _above_zero(study: Any, name: str) -> list[str]:
    value = getattr(study, name, None)
    if value is None or (_number(value) and value > 0):
        return []
    return [f"{name}: {value!r} is not a number above 0"]
