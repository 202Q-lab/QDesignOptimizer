"""Test the identification of eigenmodes by their fields, without Ansys."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from qdesignoptimizer import design_analysis, mode_identification
from qdesignoptimizer.design_analysis import DesignAnalysis
from qdesignoptimizer.design_analysis_types import MiniStudy
from qdesignoptimizer.mode_identification import (
    assign_modes,
    get_energy_shares,
    get_mode_shares,
)
from qdesignoptimizer.utils.names_design_variables import junction_setup
from qdesignoptimizer.utils.names_parameters import (
    FREQ,
    KAPPA,
    param,
    param_nonlin,
    param_participation_ratio,
)
from qdesignoptimizer.utils.names_qiskit_components import name_mode

QUBIT, RESONATOR, RESONATOR_2 = "qubit_1", "resonator_1", "resonator_2"
GROUND = "ground_main_plane"
JUNCTION = "jj_name_qubit_1_"
TRACE, TRACE_2 = "trace_name_resonator_1_", "trace_name_resonator_2_"
PAD = "pad_top_name_qubit_1_"
INDUCTANCE = 10e-9


class FakeCalcObject:
    """Fields calculator whose integrals are looked up for the selected eigenmode."""

    def __init__(self, stack, setup):
        self.stack, self.setup = stack, setup

    def _add(self, *entry):
        return FakeCalcObject(self.stack + [entry], self.setup)

    def getQty(self, name):
        return self._add(name)

    def dot(self, other):
        assert other.stack == [self.stack[0], ("conj",)]
        return self._add("dot")

    def evaluate(self):
        quantity, *operations = (entry[0] for entry in self.stack)
        eigenmode = self.setup.eigenmodes[self.setup.selected - 1]
        target = self.stack[-1][-1]
        if quantity == "E":
            part = operations[0]
            return getattr(eigenmode["voltages"][target], part)
        assert operations[-3:-1] == ["dot", "real"]  # independent of the phase
        if quantity == "H":
            assert operations == ["times_mu", "dot", "real", "integrate_vol"]
            return eigenmode["magnetic_energy"]
        assert operations == ["dot", "real", "integrate_surf"]
        return eigenmode["currents"][target]


for _name in ("times_mu", "conj", "real", "imag", "integrate_vol"):
    setattr(FakeCalcObject, _name, lambda self, name=_name: self._add(name))
for _name in ("integrate_surf", "integrate_line_tangent"):
    setattr(FakeCalcObject, _name, lambda self, obj, name=_name: self._add(name, obj))


def voltage(energy, freq_GHz):
    """Complex voltage for twice the given peak energy in the junction."""
    omega = 2 * np.pi * freq_GHz * 1e9
    return np.sqrt(energy * INDUCTANCE) * omega * np.exp(0.3j)


def make_pinfo(eigenmodes):
    setup = SimpleNamespace(eigenmodes=eigenmodes, selected=None)
    setup.get_solutions = lambda: SimpleNamespace(
        set_mode=lambda number: setattr(setup, "selected", number)
    )
    design = SimpleNamespace(
        get_variable_value={"design_var_lj_qubit_1": "10nH"}.__getitem__
    )
    return SimpleNamespace(setup=setup, design=design)


def make_eigenmodes(freq_qubit, freq_resonator):
    """Fields similar to those of HFSS: most current of the qubit mode is on the resonator."""
    line = junction_setup(QUBIT)[JUNCTION]["line"]
    qubit_mode = {
        "freq": freq_qubit,
        "voltages": {line: voltage(0.98, freq_qubit)},
        "magnetic_energy": 0.02,
        "currents": {TRACE: 6.0, PAD: 3.0, GROUND: 1.0},
    }
    resonator_mode = {
        "freq": freq_resonator,
        "voltages": {line: voltage(0.05, freq_resonator)},
        "magnetic_energy": 9.95,
        "currents": {TRACE: 0.8, PAD: 0.0, GROUND: 0.2},
    }
    return sorted([qubit_mode, resonator_mode], key=lambda mode: mode["freq"])


@pytest.fixture(autouse=True)
def fields_calculator():
    with patch.object(mode_identification, "CalcObject", FakeCalcObject):
        yield


@pytest.fixture
def warnings_logged():
    """Messages of the warnings which have been logged."""
    with patch.object(mode_identification.log, "warning") as warning:
        yield lambda: [call.args[0] % call.args[1:] for call in warning.call_args_list]


class TestEnergyShares:
    def test_energy_in_junctions_and_conductors(self):
        shares = get_energy_shares(
            make_pinfo(make_eigenmodes(5, 7)),
            [TRACE, PAD, GROUND],
            junction_setup(QUBIT),
            [5, 7],
        )
        expected = {
            JUNCTION: [0.98, 0.005],
            TRACE: [0.012, 0.796],
            PAD: [0.006, 0],
            GROUND: [0.002, 0.199],
        }
        np.testing.assert_allclose(shares[list(expected)], pd.DataFrame(expected))

    def test_without_conductors_or_junctions(self):
        pinfo = make_pinfo(make_eigenmodes(5, 7))
        shares = get_energy_shares(pinfo, [], junction_setup(QUBIT), [5, 7])
        np.testing.assert_allclose(shares[JUNCTION], [0.98, 0.005])
        shares = get_energy_shares(pinfo, [TRACE, PAD, GROUND], {}, [5, 7])
        np.testing.assert_allclose(shares[TRACE], [0.6, 0.8])


class TestModeShares:
    def get_shares(self, columns, modes, jj_setup, components):
        energy_shares = pd.DataFrame([columns])
        return get_mode_shares(energy_shares, modes, jj_setup, components)

    def test_only_own_conductors_count(self):
        components = [
            name_mode(QUBIT),
            name_mode(RESONATOR),
            "name_resonator_10_",
            "name_qubit_1_to_resonator_1_",
            "name_tee_name_resonator_1_",
        ]
        energies = {
            JUNCTION: 0.5,
            PAD: 0.2,
            TRACE: 0.1,
            "trace_name_resonator_10_": 0.08,
            "trace_name_qubit_1_to_resonator_1_": 0.04,
            "prime_cpw_name_tee_name_resonator_1_": 0.02,
            GROUND: 0.06,
        }
        shares = self.get_shares(
            energies, [QUBIT, RESONATOR], junction_setup(QUBIT), components
        )
        assert shares.loc[0].to_dict() == pytest.approx({QUBIT: 0.7, RESONATOR: 0.1})

    @pytest.mark.parametrize(
        "junction",
        [
            {"Lj_variable": "design_var_lj_qubit_1"},
            {"Lj_variable": "Lj", "rect": "JJ_rect_Lj_name_qubit_1__rect_jj"},
        ],
    )
    def test_own_junctions_count(self, junction):
        other = {"Lj_variable": "Lj", "rect": "JJ_rect_Lj_name_qubit_10__rect_jj"}
        shares = self.get_shares(
            {"jj": 0.7, "other_jj": 0.3},
            [QUBIT],
            {"jj": junction, "other_jj": other},
            [],
        )
        assert shares.loc[0].to_dict() == {QUBIT: 0.7}

    def test_mode_without_component_or_junction_is_left_out(self):
        shares = self.get_shares(
            {JUNCTION: 1.0}, [QUBIT, RESONATOR], junction_setup(QUBIT), []
        )
        assert list(shares.columns) == [QUBIT]


class TestAssignModes:
    def test_assigns_by_energy_and_not_by_target_order(self, warnings_logged):
        shares = pd.DataFrame(
            {
                RESONATOR: [0.01, 0, 0.8],
                QUBIT: [0.99, 0, 0.01],
                RESONATOR_2: [0, 0.8, 0],
            }
        )
        for order in ([QUBIT, RESONATOR, RESONATOR_2], [RESONATOR_2, RESONATOR, QUBIT]):
            assert assign_modes(shares, order) == {
                QUBIT: 0,
                RESONATOR: 2,
                RESONATOR_2: 1,
            }
        assert warnings_logged() == []

    def test_each_mode_gets_its_own_eigenmode(self):
        # The strongest mode in both eigenmodes is the resonator
        shares = pd.DataFrame({RESONATOR: [0.6, 0.8], QUBIT: [0.4, 0.0]})
        assert assign_modes(shares, [RESONATOR, QUBIT]) == {QUBIT: 0, RESONATOR: 1}

    def test_warns_if_modes_are_mixed(self, warnings_logged):
        shares = pd.DataFrame({QUBIT: [0.55, 0.45], RESONATOR: [0.45, 0.55]})
        assert assign_modes(shares, [QUBIT, RESONATOR]) == {QUBIT: 0, RESONATOR: 1}
        messages = warnings_logged()
        assert len(messages) == 2
        assert "55 % of its energy is in qubit_1 and 45 % in resonator_1" in messages[0]

    def test_warns_if_the_mode_was_not_simulated(self, warnings_logged):
        shares = pd.DataFrame({QUBIT: [0.99, 0.0], RESONATOR: [0.0, 0.03]})
        assign_modes(shares, [QUBIT, RESONATOR])
        (message,) = warnings_logged()
        assert "named resonator_1, but only 3 % of its energy" in message

    def test_one_unknown_mode_gets_the_remaining_eigenmode(self, warnings_logged):
        shares = pd.DataFrame({QUBIT: [0.01, 0.99]})
        assert assign_modes(shares, [QUBIT, RESONATOR]) == {QUBIT: 1, RESONATOR: 0}
        assert warnings_logged() == []

    def test_unknown_modes_are_named_in_the_order_of_their_targets(
        self, warnings_logged
    ):
        shares = pd.DataFrame({QUBIT: [0.01, 0.99, 0.01]})
        mode_idx = assign_modes(shares, [QUBIT, RESONATOR_2, RESONATOR])
        assert mode_idx == {QUBIT: 1, RESONATOR_2: 0, RESONATOR: 2}
        (message,) = warnings_logged()
        assert "resonator_2, resonator_1" in message

    def test_no_known_modes(self):
        shares = pd.DataFrame(index=range(2))
        assert assign_modes(shares, [QUBIT, RESONATOR]) == {QUBIT: 0, RESONATOR: 1}


class TestDesignAnalysis:
    """The qubit has the lower target frequency."""

    def make_analysis(self, freq_qubit, freq_resonator, **mini_study_kwargs):
        analysis = object.__new__(DesignAnalysis)
        analysis.mini_study = MiniStudy(
            qiskit_component_names=[name_mode(QUBIT), name_mode(RESONATOR)],
            port_list=[],
            open_pins=[],
            modes=[QUBIT, RESONATOR],
            jj_setup=junction_setup(QUBIT),
            **mini_study_kwargs,
        )
        analysis.system_target_params = {
            param(QUBIT, FREQ): 5e9,
            param(RESONATOR, FREQ): 7e9,
            param(QUBIT, KAPPA): 1e3,
            param(RESONATOR, KAPPA): 1e6,
        }
        analysis.system_optimized_params = {}
        analysis.pinfo = make_pinfo(make_eigenmodes(freq_qubit, freq_resonator))
        analysis.renderer = SimpleNamespace(assign_perfE=[TRACE, PAD, GROUND])
        analysis.extracted_junctions_for_epr()
        return analysis

    def simulate(self, analysis, freq_qubit, freq_resonator):
        """Process the results of a simulation, which HFSS and pyEPR order by frequency."""
        kappas = {freq_qubit: 2e3, freq_resonator: 3e6}
        nonlinearity = {freq_qubit: 200.0, freq_resonator: 0.1}
        participations = {freq_qubit: 0.98, freq_resonator: 0.005}
        freqs = sorted(kappas)
        eig_results = pd.DataFrame(
            {
                "Freq. (GHz)": freqs,
                "Freq. (Hz)": [freq * 1e9 for freq in freqs],
                "Kappas (Hz)": [kappas[freq] for freq in freqs],
            }
        )
        with patch.object(design_analysis.log, "warning") as warning:
            analysis._identify_modes(eig_results)
            analysis._update_optimized_params(eig_results)
            bare = dict(analysis.system_optimized_params)
            analysis.eig_result = eig_results
            analysis._update_optimized_params_epr(
                pd.DataFrame([freq * 1e3 for freq in freqs]),
                pd.DataFrame(np.diag([nonlinearity[freq] for freq in freqs])),
                pd.DataFrame([[participations[freq]] for freq in freqs]),
            )
        return bare, [call.args[0] % call.args[1:] for call in warning.call_args_list]

    @pytest.mark.parametrize("freq_qubit, freq_resonator", [(5.2, 6.8), (7.7, 6.8)])
    @pytest.mark.parametrize("has_surfaces", [False, True])
    def test_all_results_belong_to_the_right_mode(
        self, freq_qubit, freq_resonator, has_surfaces
    ):
        analysis = self.make_analysis(freq_qubit, freq_resonator)
        if has_surfaces:
            # All metal is united, so that its names do not exist anymore
            analysis.mini_study.surface_properties = MagicMock()
            analysis.renderer.assign_perfE = ["does not exist"]
        bare, messages = self.simulate(analysis, freq_qubit, freq_resonator)

        assert messages == []
        assert bare[param(QUBIT, FREQ)] == freq_qubit * 1e9
        assert bare[param(QUBIT, KAPPA)] == 2e3
        assert bare[param(RESONATOR, FREQ)] == freq_resonator * 1e9
        assert bare[param(RESONATOR, KAPPA)] == 3e6
        params = analysis.system_optimized_params
        assert params[param(QUBIT, FREQ)] == pytest.approx(freq_qubit * 1e9)
        assert params[param(RESONATOR, FREQ)] == pytest.approx(freq_resonator * 1e9)
        assert params[param_nonlin(QUBIT, QUBIT)] == 200e6
        assert params[param_nonlin(RESONATOR, RESONATOR)] == 0.1e6
        assert params[param_participation_ratio(QUBIT, JUNCTION)] == 0.98
        assert params[param_participation_ratio(RESONATOR, JUNCTION)] == 0.005
        for mode, freq in [(QUBIT, freq_qubit), (RESONATOR, freq_resonator)]:
            result = analysis._get_eigenmode_result(mode)
            assert result["Mode"] == mode
            assert result["Freq. (GHz)"] == freq

    def test_order_of_the_targets_if_the_fields_are_not_available(self):
        analysis = self.make_analysis(7.7, 6.8)
        self.simulate(analysis, 7.7, 6.8)
        # The results of the previous iteration must not be used
        analysis.pinfo.setup.get_solutions = MagicMock(side_effect=RuntimeError("COM"))
        bare, messages = self.simulate(analysis, 7.7, 6.8)
        assert bare[param(QUBIT, FREQ)] == 6.8e9
        assert list(analysis.eig_result["Mode"]) == [QUBIT, RESONATOR]
        not_identified, swapped = messages
        assert "could not be identified by their fields (RuntimeError: COM)" in (
            not_identified
        )
        assert "junction of qubit_1 participates more" in swapped
