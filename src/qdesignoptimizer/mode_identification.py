"""Identify which simulated eigenmode belongs to which mode of the design by its fields.

HFSS returns the eigenmodes ordered by frequency. Which of them is the qubit and which the resonator
follows from where their inductive energy is stored: a qubit stores it in its junction, a resonator in
the current on its conductor.
"""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from pyEPR.ansys import CalcObject, ureg
from scipy.optimize import linear_sum_assignment

from qdesignoptimizer.logger import log
from qdesignoptimizer.utils.names_design_variables import design_var_lj
from qdesignoptimizer.utils.names_parameters import Mode
from qdesignoptimizer.utils.names_qiskit_components import name_mode

MIN_ENERGY_SHARE = 0.2
"""Warn if less than this share of the energy of an eigenmode is in the mode which it was assigned to."""

MIN_RATIO_TO_OTHER_MODES = 2
"""Warn if the energy of an eigenmode in the mode which it was assigned to is not larger by this factor
than in any other mode."""


def get_energy_shares(pinfo, conductors: List[str], jj_setup: dict, freqs_GHz):
    """Calculate where the inductive energy of the eigenmodes is stored.

    The energy in a junction follows from the voltage across it, as in pyEPR. The energy in the
    magnetic field is divided between the conductors in proportion to their squared surface current.

    Args:
        pinfo: The pyEPR ProjectInfo of the solved eigenmode design.
        conductors (List[str]): Names of all metal sheets in HFSS, including the ground plane. If
            empty, only the energy of the junctions is calculated.
        jj_setup (dict): The junctions as in MiniStudy.
        freqs_GHz: Frequencies of the eigenmodes in the order of HFSS.

    Returns:
        pd.DataFrame: Share of the energy for each eigenmode (index) and junction or conductor (columns).
    """
    setup = pinfo.setup
    solutions = setup.get_solutions()
    field_E, field_H, current = (
        CalcObject([], setup).getQty(name) for name in ("E", "H", "Jsurf")
    )
    magnetic_energy = field_H.times_mu().dot(field_H.conj()).real().integrate_vol()
    current_squared = current.dot(current.conj()).real()

    rows = []
    for idx, freq_GHz in enumerate(freqs_GHz):
        solutions.set_mode(idx + 1)
        omega = 2 * np.pi * freq_GHz * 1e9
        # All energies are twice the peak energy
        junction_energies = {}
        for junction, junction_info in jj_setup.items():
            voltage_squared = sum(
                part.integrate_line_tangent(junction_info["line"]).evaluate() ** 2
                for part in (field_E.real(), field_E.imag())
            )
            inductance = pinfo.design.get_variable_value(junction_info["Lj_variable"])
            inductance_H = ureg.Quantity(inductance).to("henry").magnitude
            junction_energies[junction] = voltage_squared / (omega**2 * inductance_H)
        field_energy = magnetic_energy.evaluate()
        currents = {
            conductor: current_squared.integrate_surf(conductor).evaluate()
            for conductor in conductors
        }
        energies = {
            **junction_energies,
            **{
                conductor: field_energy * value / sum(currents.values())
                for conductor, value in currents.items()
            },
        }
        total_energy = field_energy + sum(junction_energies.values())
        rows.append({name: energy / total_energy for name, energy in energies.items()})
    return pd.DataFrame(rows)


def _get_owner(conductor: str, component_names: List[str]) -> Optional[str]:
    """Get the component of a metal sheet, which Qiskit Metal names {element}_{component}."""
    owners = [name for name in component_names if conductor.endswith(f"_{name}")]
    return max(owners, key=len) if owners else None


def get_mode_shares(
    energy_shares: pd.DataFrame,
    modes: List[Mode],
    jj_setup: dict,
    component_names: List[str],
) -> pd.DataFrame:
    """Add up the energy of the eigenmodes in the junctions and the conductors of each mode.

    A mode owns the component name_mode(mode), and the junctions which are in this component or have
    the inductance design_var_lj(mode).

    Returns:
        pd.DataFrame: Share of the energy for each eigenmode (index) and mode (columns). Modes
        without any junction or conductor are left out.
    """
    shares = {}
    for mode in modes:
        owned = [
            junction
            for junction, junction_info in jj_setup.items()
            if junction_info["Lj_variable"] == design_var_lj(mode)
            or junction_info.get("rect", "").startswith(f"JJ_rect_Lj_{name_mode(mode)}")
        ] + [
            conductor
            for conductor in energy_shares.columns.difference(list(jj_setup))
            if _get_owner(conductor, component_names) == name_mode(mode)
        ]
        if owned:
            shares[mode] = energy_shares[owned].sum(axis=1)
    return pd.DataFrame(shares, index=energy_shares.index)


def assign_modes(
    mode_shares: pd.DataFrame, modes_by_target_freq: List[Mode]
) -> Dict[Mode, int]:
    """Assign one eigenmode to each mode, so that the modes contain as much energy as possible.

    Modes which are not in mode_shares get the remaining eigenmodes in the order of their target
    frequencies. Logs a warning for each mode whose assignment is unclear.

    Args:
        mode_shares (pd.DataFrame): Result of get_mode_shares.
        modes_by_target_freq (List[Mode]): All modes, ordered by their target frequencies.

    Returns:
        Dict[Mode, int]: Index of the eigenmode for each mode.
    """
    rows, columns = linear_sum_assignment(mode_shares.to_numpy(), maximize=True)
    mode_idx = {mode_shares.columns[col]: int(row) for row, col in zip(rows, columns)}

    unidentified = [mode for mode in modes_by_target_freq if mode not in mode_idx]
    remaining = [idx for idx in mode_shares.index if idx not in mode_idx.values()]
    if len(unidentified) > 1:
        log.warning(
            "The fields cannot tell the modes %s apart, since the simulation has no separate "
            "conductors or junctions for them. They are named in the order of their target "
            "frequencies.",
            ", ".join(unidentified),
        )

    for mode, idx in mode_idx.items():
        share = mode_shares.loc[idx, mode]
        others = mode_shares.loc[idx].drop(mode)
        if len(others) > 0 and share < MIN_RATIO_TO_OTHER_MODES * others.max():
            log.warning(
                "Eigenmode %s is named %s, but this is unclear: %.0f %% of its energy is in %s and "
                "%.0f %% in %s. The modes are probably mixed, since their frequencies are close.",
                idx,
                mode,
                100 * share,
                mode,
                100 * others.max(),
                others.idxmax(),
            )
        elif share < MIN_ENERGY_SHARE:
            log.warning(
                "Eigenmode %s is named %s, but only %.0f %% of its energy is in %s. It may be "
                "another mode, e.g. of the feedline or the ground plane, and %s may be missing "
                "in the simulation.",
                idx,
                mode,
                100 * share,
                mode,
                mode,
            )
    return {**mode_idx, **dict(zip(unidentified, remaining))}
