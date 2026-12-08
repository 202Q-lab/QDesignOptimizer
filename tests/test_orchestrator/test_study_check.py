"""Values of a MiniStudy that cannot be meant, told before a solve."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from qdesignoptimizer.design_analysis_types import MiniStudy
from qdesignoptimizer.orchestrator.backends.qdo_study_check import value_problems
from qdesignoptimizer.sim_capacitance_matrix import (
    CapacitanceMatrixStudy,
    ModeDecayIntoChargeLineStudy,
    ResonatorDecayIntoWaveguideStudy,
)

from .test_qdo_backend import tiny  # noqa: F401 -- a fixture

_PARTS = ["name_resonator_1_", "name_tee_1_"]


def _study(chained=None, **changed):
    given = {
        "qiskit_component_names": ["res"],
        "port_list": [],
        "open_pins": [],
        "modes": ["resonator_1"],
        "run_capacitance_studies_only": chained is not None,
        "capacitance_matrix_studies": chained,
    }
    return MiniStudy(**{**given, **changed})


def _kappa(**changed):
    given = {
        "mode": "resonator_1",
        "mode_freq_GHz": 6.5,
        "resonator_name": "second_cpw_name_tee_1_",
        "waveguide_name": "prime_cpw_name_tee_1_",
        "impedance_ohm": 50,
        "resonator_type": "lambda_4",
        "qiskit_component_names": _PARTS,
    }
    return ResonatorDecayIntoWaveguideStudy(**{**given, **changed})


def _t1(**changed):
    given = {
        "mode": "qubit_1",
        "mode_freq_GHz": 4.5,
        "mode_capacitance_name": ["pad_bot_name_qubit_1_", "pad_top_name_qubit_1_"],
        "charge_line_capacitance_name": "trace_name_line_1_",
        "charge_line_impedance_Ohm": 50,
        "ground_plane_capacitance_name": "ground_main_plane",
        "qiskit_component_names": ["name_qubit_1_", "name_line_1_"],
    }
    return ModeDecayIntoChargeLineStudy(**{**given, **changed})


def test_good_studies_have_none():
    assert value_problems(_study()) == []
    assert value_problems(_study([_kappa(), _t1()])) == []
    # Those of the solve a study does not have are not looked at.
    only = {"qiskit_component_names": [], "nbr_passes": 0, "delta_f": 0}
    assert value_problems(_study([_kappa()], **only)) == []
    unset = CapacitanceMatrixStudy(_PARTS, percent_error=None, nbr_passes=None)
    assert value_problems(_study([unset], modes=[])) == []


@pytest.mark.parametrize(
    "study, why",
    [
        (_study(modes=[]), "nothing would be simulated: it has no modes"),
        (_study([]), "run_capacitance_studies_only is on and it has none"),
        (_study(qiskit_component_names=[]), "no component is simulated"),
        (_study(nbr_passes=-1), "nbr_passes: -1 is not a whole number"),
        (_study(nbr_passes=2.5), "nbr_passes: 2.5 is not a whole number"),
        (_study(delta_f=0), "delta_f: 0 is not a number above 0"),
        (_study([_kappa(nbr_passes=0)]), "capacitance study 1: nbr_passes: 0"),
        (_study([_kappa(percent_error=-0.5)]), "percent_error: -0.5 is not"),
        (_study([_kappa(mode_freq_GHz=0)]), "mode_freq_GHz: 0 is not"),
        (_study([_kappa(qiskit_component_names=[])]), "no component is simulated"),
        (_study([_kappa(resonator_type="lambda_3")]), "'lambda_3' is not lambda_4"),
        (
            _study([_kappa(), _kappa(resonator_name="second_cpw_name_tee_2_")]),
            "capacitance study 2: resonator_name: 'second_cpw_name_tee_2_' is a "
            "conductor of none of its components (name_resonator_1_, name_tee_1_)",
        ),
        (
            _study([_t1(mode_capacitance_name=["pad_bot_name_qubit_1_", "pad_2"])]),
            "mode_capacitance_name: 'pad_2' is a conductor of none",
        ),
    ],
)
def test_one_that_cannot_be_meant_is_told(study, why):
    (problem,) = value_problems(study)
    assert why in problem


def test_they_stop_a_study_as_the_names_do(tiny):  # noqa: F811
    _, project = tiny
    job_id = project.add("X.freq")
    path = Path(project.queue.folder(job_id)) / "ministudy.yaml"
    data = yaml.safe_load(path.read_text("utf-8"))
    data["args"]["delta_f"] = 0
    path.write_text(yaml.safe_dump(data), "utf-8")
    assert project.problems(job_id, deep=True) == [
        "ministudy.yaml: delta_f: 0 is not a number above 0"
    ]
