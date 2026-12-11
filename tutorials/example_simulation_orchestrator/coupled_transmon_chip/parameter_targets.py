"""The target values the studies of this project tune towards.

The tutorial chip's targets (``examples_coupled_transmon_chip``), plus a
charge-line T1 limit for qubit 2, so that ``Q2.qubit_charge_line`` has a
target too, and without the tee's coupling-capacitance target, which no
study here tunes. Edit a value and every study that has not started yet
uses it.
"""

import names as n

from qdesignoptimizer.utils.names_parameters import param, param_nonlin

PARAM_TARGETS = {
    param(n.QUBIT_1, n.FREQ): 4e9,
    param(n.QUBIT_1, n.CHARGE_LINE_LIMITED_T1): 20e-3,
    param(n.RESONATOR_1, n.FREQ): 6e9,
    param(n.RESONATOR_1, n.KAPPA): 1e6,
    param(n.QUBIT_2, n.FREQ): 5e9,
    param(n.QUBIT_2, n.CHARGE_LINE_LIMITED_T1): 20e-3,
    param(n.RESONATOR_2, n.FREQ): 7e9,
    param(n.RESONATOR_2, n.KAPPA): 1e6,
    param(n.COUPLER_12, n.FREQ): 9e9,
    param_nonlin(n.QUBIT_1, n.QUBIT_1): 210e6,  # qubit anharmonicity
    param_nonlin(n.QUBIT_1, n.RESONATOR_1): 1.1e6,  # qubit-resonator chi
    param_nonlin(n.QUBIT_2, n.QUBIT_2): 200e6,
    param_nonlin(n.QUBIT_2, n.RESONATOR_2): 1e6,
}

# The specification beside the values: how close each must come (a
# fraction, or {"abs": ...} in the parameter's unit), and the unit where
# the parameter's kind does not fix it (all of these are QDO kinds, so
# none is needed here). A target's own "tolerance:" in opt_targets/ wins
# over these; these speak for every target that sets none.
PARAM_SPECS = {
    param(n.QUBIT_1, n.FREQ): {"tolerance": {"abs": 20e6}},
    param(n.QUBIT_2, n.FREQ): {"tolerance": {"abs": 20e6}},
    param(n.RESONATOR_1, n.FREQ): {"tolerance": {"abs": 10e6}},
    param(n.RESONATOR_2, n.FREQ): {"tolerance": {"abs": 10e6}},
    param(n.RESONATOR_1, n.KAPPA): {"tolerance": 0.1},
    param(n.RESONATOR_2, n.KAPPA): {"tolerance": 0.1},
    param(n.QUBIT_1, n.CHARGE_LINE_LIMITED_T1): {"tolerance": 0.2},
    param(n.QUBIT_2, n.CHARGE_LINE_LIMITED_T1): {"tolerance": 0.2},
    param_nonlin(n.QUBIT_1, n.QUBIT_1): {"tolerance": 0.05},
    param_nonlin(n.QUBIT_2, n.QUBIT_2): {"tolerance": 0.05},
    param_nonlin(n.QUBIT_1, n.RESONATOR_1): {"tolerance": 0.1},
    param_nonlin(n.QUBIT_2, n.RESONATOR_2): {"tolerance": 0.1},
}
