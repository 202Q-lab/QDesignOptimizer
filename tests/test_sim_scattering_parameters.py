"""Tests for the scattering parameter studies. All Ansys calls are stubbed."""

import json
import warnings
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from qdesignoptimizer import design_analysis
from qdesignoptimizer.design_analysis import DesignAnalysis
from qdesignoptimizer.design_analysis_types import MiniStudy, SurfaceProperties
from qdesignoptimizer.sim_capacitance_matrix import ResonatorDecayIntoWaveguideStudy
from qdesignoptimizer.sim_scattering_parameters import ScatteringParametersStudy
from qdesignoptimizer.utils.names_design_variables import junction_setup
from qdesignoptimizer.utils.names_parameters import (
    FREQ,
    KAPPA,
    param,
    param_participation_ratio,
)

QUBIT = "qubit_1"
RESONATOR = "resonator_1"
ONE_PORT = [("tee", "prime_start", 50)]
TWO_PORTS = [("tee", "prime_start", 50), ("tee", "prime_end", 50)]

BANDWIDTH = 0.1  # GHz
QUBIT_FREQ, RESONATOR_FREQ = 4.0, 7.0  # GHz
SCATTERING_KAPPA = 1.4e6  # Hz
EIGENMODE_KAPPAS = {QUBIT: 400.0, RESONATOR: 1.0e6}  # Hz


def make_study(**kwargs):
    defaults = {
        "qiskit_component_names": [],
        "open_pins": [],
        "port_list": TWO_PORTS,
        "component_of_interest": RESONATOR,
        "bandwidth": BANDWIDTH,
    }
    return ScatteringParametersStudy(**{**defaults, **kwargs})


def sweep(center=RESONATOR_FREQ):
    return np.linspace(center - BANDWIDTH / 2, center + BANDWIDTH / 2, 5001)


def notch(freq, fr=RESONATOR_FREQ, kappa=SCATTERING_KAPPA):
    Ql = fr * 1e9 / kappa
    return 1 - 0.99 / (1 + 2j * Ql * (freq / fr - 1))


def reflection(freq, fr=RESONATOR_FREQ, kappa=SCATTERING_KAPPA):
    Ql = fr * 1e9 / kappa
    return 2 * 0.999 / (1 + 2j * Ql * (freq / fr - 1)) - 1


def delay(freq, tau_ns=0.03):
    return np.exp(-2j * np.pi * freq * tau_ns)


def noise(freq, seed, amplitude=1e-4):
    rng = np.random.default_rng(seed)
    return amplitude * (rng.normal(size=freq.size) + 1j * rng.normal(size=freq.size))


def s_parameters(freq, values):
    """S-parameters in the format returned by the HFSS renderer."""
    names = ["S11", "S21", "S12", "S22"]
    return (
        freq * 1e9,
        [values] * len(names),
        pd.DataFrame({name: values for name in names}, index=freq),
    )


def fitted_kappa(study, freq, values):
    study.Sij = s_parameters(freq, values)
    fit = study.fit_resonator(study.port_list, RESONATOR_FREQ)
    return None if fit is None else fit["fr"] * 1e9 / fit["Ql"]


class TestFitResonator:
    @pytest.mark.parametrize("kappa", [1e4, 1e5, 1.4e6, 1e7, 5e7])
    @pytest.mark.parametrize("detuning", [0, 0.03])
    def test_transmission(self, kappa, detuning):
        freq = sweep()
        values = notch(freq, RESONATOR_FREQ + detuning, kappa) * delay(freq)
        assert fitted_kappa(make_study(), freq, values) == pytest.approx(
            kappa, rel=0.01
        )

    @pytest.mark.parametrize("kappa", [1.4e6, 1e7])
    def test_reflection(self, kappa):
        freq = sweep()
        values = reflection(freq, kappa=kappa) * delay(freq)
        assert fitted_kappa(
            make_study(port_list=ONE_PORT), freq, values
        ) == pytest.approx(kappa, rel=0.01)

    def test_noisy_resonance_is_accepted(self):
        freq = sweep()
        values = notch(freq) + noise(freq, seed=0, amplitude=1e-2)
        assert fitted_kappa(make_study(), freq, values) == pytest.approx(
            SCATTERING_KAPPA, rel=0.1
        )

    @pytest.mark.parametrize("seed", range(5))
    def test_noise_without_resonance_is_rejected(self, seed):
        freq = sweep()
        assert fitted_kappa(make_study(), freq, 1 + noise(freq, seed)) is None

    def test_wrong_fit_is_rejected(self):
        """This resonance is present, but the fit returns a kappa which is 90 times too small."""
        freq = sweep()
        values = reflection(freq, kappa=1e5) * delay(freq)
        assert fitted_kappa(make_study(port_list=ONE_PORT), freq, values) is None

    def test_resonance_outside_sweep_is_rejected(self):
        freq = sweep()
        values = notch(freq, fr=RESONATOR_FREQ + 0.08)
        assert fitted_kappa(make_study(), freq, values) is None

    def test_exception_in_fit_is_rejected(self):
        """A flat response makes resonator_tools raise LinAlgError."""
        freq = sweep()
        assert fitted_kappa(make_study(), freq, np.ones_like(freq) + 0j) is None

    @pytest.mark.parametrize("port_list", [[], TWO_PORTS + ONE_PORT])
    def test_unsupported_number_of_ports(self, port_list):
        with pytest.raises(ValueError, match="Invalid number of ports"):
            make_study().fit_resonator(port_list, RESONATOR_FREQ)
        with pytest.raises(ValueError, match="1 or 2 ports"):
            make_study(port_list=port_list)


class TestPlot:
    @pytest.mark.parametrize(
        "port_list, Sij, expected",
        [
            (TWO_PORTS, None, ["S21"]),
            (TWO_PORTS, [], ["S21"]),
            (ONE_PORT, None, ["S11"]),
            (TWO_PORTS, ["S11", "S21"], ["S11", "S21"]),
        ],
    )
    def test_draws_each_parameter_once(self, port_list, Sij, expected):
        study = make_study(port_list=port_list)
        freq = sweep()
        study.Sij = s_parameters(freq, notch(freq))
        with patch.object(plt, "show"):
            study.plot(Sij=Sij)
        axes = plt.gcf().axes
        labels = [[line.get_label() for line in ax.lines] for ax in axes]
        plt.close("all")
        assert labels == [expected, expected]

    def test_does_not_block_or_pile_up_figures(self):
        study = make_study()
        freq = sweep()
        study.Sij = s_parameters(freq, notch(freq))
        with patch.object(plt, "show") as show:
            study.plot(title="study")
            study.plot(title="study")
        n_figures = len(plt.get_fignums())
        plt.close("all")
        assert n_figures == 1
        show.assert_called_with(block=False)


def test_default_sweep_excludes_a_resonator_200_mhz_away():
    study = ScatteringParametersStudy([], [], TWO_PORTS)
    half = study.bandwidth / 2
    freq = np.linspace(RESONATOR_FREQ - half, RESONATOR_FREQ + half, study.counts)
    neighbour = notch(freq, fr=RESONATOR_FREQ + 0.2, kappa=5 * SCATTERING_KAPPA)
    study.Sij = s_parameters(freq, notch(freq) * neighbour * delay(freq))
    fit = study.fit_resonator(TWO_PORTS, RESONATOR_FREQ)
    assert fit["fr"] * 1e9 / fit["Ql"] == pytest.approx(SCATTERING_KAPPA, rel=0.02)


class TestSimulate:
    @pytest.fixture
    def renderer(self):
        with patch(
            "qdesignoptimizer.sim_scattering_parameters.ScatteringImpedanceSim"
        ) as sim:
            sim.return_value.renderer.options = {}
            yield sim.return_value.renderer

    def test_renders_the_design_first(self, renderer):
        calls = []
        renderer.render_design.side_effect = lambda **_: calls.append("hfss")
        study = make_study(
            render_qiskit_metal=lambda design, **kwargs: calls.append(kwargs),
            render_qiskit_metal_kwargs={"a": 1},
        )
        study.simulate_scattering_parameters(SimpleNamespace(variables={}))
        assert calls == [{"a": 1}, "hfss"]

    def test_fine_mesh_is_set_by_the_study(self, renderer):
        study = make_study(fine_mesh_names=["coupler"], max_mesh_length="2um")
        study.simulate_scattering_parameters(SimpleNamespace(variables={}))
        renderer.modeler.mesh_length.assert_called_once_with(
            "fine_mesh", ["coupler"], MaxLength="2um", RefineInside=True
        )

    def test_draws_air_bridges_after_the_design(self, renderer):
        """Without them, HFSS refuses the mesh of the eigenmode design."""
        bridges = [([1, 2, 0], [1.05, 2, 0]), ([3, 4], [3, 4.1])]
        components = {
            "plain": SimpleNamespace(),
            "bridged": SimpleNamespace(get_air_bridge_coordinates=lambda: bridges),
        }
        design = SimpleNamespace(variables={}, components=components)
        study = make_study(qiskit_component_names=list(components))
        study.simulate_scattering_parameters(design)
        calls = [name for name, _, _ in renderer.mock_calls]
        assert calls.index("render_design") < calls.index("modeler.draw_wirebond")
        first, second = (
            call.kwargs for call in renderer.modeler.draw_wirebond.call_args_list
        )
        # In metres
        np.testing.assert_allclose(first["pos"], [1.025e-3, 2e-3])
        np.testing.assert_allclose(first["ori"], [1, 0])
        assert first["width"] == pytest.approx(0.05e-3)
        np.testing.assert_allclose(second["pos"], [3e-3, 4.05e-3])
        np.testing.assert_allclose(second["ori"], [0, 1])
        assert second["width"] == pytest.approx(0.1e-3)
        # Any other metal in HFSS is lossy
        assert first["material"] == second["material"] == "pec"

    def test_the_setup_ansys_is_given_and_the_one_kept(self, renderer, tmp_path):
        """Ansys gets the driven-modal setup's eight settings and nothing
        kept only to say what was solved; the convergence plot goes where
        asked, with the passes in a row Ansys asks for."""
        study = make_study()
        study.simulate_scattering_parameters(
            SimpleNamespace(variables={}),
            eigenmode_setup=MagicMock(),
            center_frequency=6.0,
        )
        (call,) = renderer.add_drivenmodal_setup.call_args_list
        assert call.kwargs == {
            "name": "Setup_QDO",
            "max_delta_s": 0.001,
            "min_passes": study.passes,
            "max_passes": study.passes,
            "freq_ghz": 6.0,
            "min_converged": 5,
            "pct_refinement": 20,
            "basis_order": -1,
        }
        kept = study._solver_setup
        assert kept["mesh_linked_to_eigenmode_setup"] is True
        assert kept["stops_at_max_delta_s"] is False
        sweep = renderer.add_sweep.call_args.kwargs
        assert kept["sweep"] == {
            "type": sweep["type"],
            "start_ghz": sweep["start_ghz"],
            "stop_ghz": sweep["stop_ghz"],
            "count": sweep["count"],
        }

    def test_the_passes_plot_asks_for_min_converged(self, renderer, tmp_path):
        study = make_study()
        asked = []
        with (
            patch(
                "qdesignoptimizer.sim_scattering_parameters.scattering_passes",
                side_effect=lambda setup, limit, needed: asked.append((limit, needed))
                or {},
            ),
            patch(
                "qdesignoptimizer.sim_scattering_parameters.save_passes",
                side_effect=lambda read, path, title: read(),
            ),
        ):
            study.simulate_scattering_parameters(
                SimpleNamespace(variables={}), passes_plot=str(tmp_path / "p.svg")
            )
        assert asked == [(0.001, 5)]

    def test_no_fine_mesh_by_default(self, renderer):
        make_study().simulate_scattering_parameters(SimpleNamespace(variables={}))
        renderer.modeler.mesh_length.assert_not_called()


def make_mini_study(study, modes=(QUBIT, RESONATOR), **kwargs):
    return MiniStudy(
        qiskit_component_names=[],
        port_list=TWO_PORTS,
        open_pins=[],
        modes=list(modes),
        scattering_parameters_studies=[study],
        **kwargs,
    )


def eigenmode_results():
    """Eigenmode results in the format of pyEPR, ordered by frequency."""
    return pd.DataFrame(
        {
            "Freq. (GHz)": [QUBIT_FREQ, RESONATOR_FREQ],
            "Freq. (Hz)": [QUBIT_FREQ * 1e9, RESONATOR_FREQ * 1e9],
            "Kappas (Hz)": [EIGENMODE_KAPPAS[QUBIT], EIGENMODE_KAPPAS[RESONATOR]],
        },
        index=pd.MultiIndex.from_tuples([("0", 0), ("0", 1)]),
    )


def make_design_analysis(mini_study):
    """Create a DesignAnalysis without connecting to Ansys."""
    analysis = object.__new__(DesignAnalysis)
    analysis.mini_study = mini_study
    analysis.system_target_params = {
        param(QUBIT, FREQ): QUBIT_FREQ * 1e9,
        param(RESONATOR, FREQ): RESONATOR_FREQ * 1e9,
        param(RESONATOR, KAPPA): 1e6,
    }
    analysis.system_optimized_params = {}
    analysis.is_system_optimized_params_initialized = False
    analysis.anmod_optimizer = MagicMock()
    analysis.anmod_optimizer.calculate_target_design_var.return_value = ({}, [])
    analysis.design = SimpleNamespace(variables={})
    analysis.render_qiskit_metal = MagicMock()
    analysis.setup = MagicMock()
    analysis.optimization_results = []
    analysis.plot_settings = {}  # no progress figures
    analysis.design_analysis_version = "test"
    analysis.save_path = None
    analysis.update_design_variables = False
    analysis.update_var = MagicMock()
    analysis.run_eigenmodes = MagicMock(side_effect=eigenmode_results)
    analysis.run_epr = MagicMock(return_value=None)
    analysis._activate_eigenmode_design = MagicMock()
    return analysis


class TestWorkflow:
    @pytest.fixture(autouse=True)
    def no_figures(self):
        with patch.object(plt, "show"):
            yield
        plt.close("all")

    @pytest.fixture
    def study(self):
        """Study which simulates the notch resonator around the requested frequency."""
        study = make_study()
        study.response = notch

        def simulate(center_frequency, **_):
            freq = sweep(center_frequency)
            study.Sij = s_parameters(freq, study.response(freq))
            return study.Sij

        study.simulate_scattering_parameters = MagicMock(side_effect=simulate)
        return study

    @pytest.mark.parametrize("modes", [(QUBIT, RESONATOR), (RESONATOR, QUBIT)])
    def test_kappa_is_independent_of_the_order_of_modes(self, study, modes):
        analysis = make_design_analysis(make_mini_study(study, modes))
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            analysis.optimize_target({}, {})

        call = study.simulate_scattering_parameters.call_args
        assert call.kwargs["center_frequency"] == RESONATOR_FREQ
        kappa = analysis.system_optimized_params[param(RESONATOR, KAPPA)]
        assert kappa == pytest.approx(SCATTERING_KAPPA, rel=0.01)
        result = analysis.optimization_results[-1]
        assert result["scattering_parameters_kappa"] == [
            (param(RESONATOR, KAPPA), kappa)
        ]
        assert result["scattering_parameters_Sij"][0][0] == RESONATOR

    def test_a_retried_iteration_gets_files_of_its_own(self, study, tmp_path):
        """Ansys dropped in the eigenmode solve; the project calls the same
        iteration again: its files are numbered past the first attempt's."""
        analysis = make_design_analysis(make_mini_study(study))
        analysis.output_folder = str(tmp_path)
        analysis.run_eigenmodes = MagicMock(side_effect=RuntimeError("Ansys dropped"))
        with pytest.raises(RuntimeError):
            analysis.optimize_target({}, {})
        analysis.run_eigenmodes = MagicMock(side_effect=eigenmode_results)
        analysis.optimize_target({}, {})
        assert analysis.optimization_results[-1]["output_iteration"] == 2
        notes = (tmp_path / "eigenmode" / "notes.txt").read_text().splitlines()
        assert notes[0] == "iteration 1: started"
        assert notes[1].startswith(
            "iteration 1: abandoned, not in the results (RuntimeError: Ansys dropped"
        )
        assert "iteration 2: started" in notes and "iteration 2: done" in notes
        assert (tmp_path / "scattering" / "1" / "result_2.json").is_file()

    def test_each_scattering_study_keeps_its_own_folder_and_kappa(
        self, study, tmp_path
    ):
        from qdesignoptimizer.orchestrator.backends import qdo_record

        other = make_study(component_of_interest=QUBIT)

        def simulate(center_frequency, **_):
            freq = sweep(center_frequency)
            other.Sij = s_parameters(freq, notch(freq, fr=QUBIT_FREQ))
            return other.Sij

        other.simulate_scattering_parameters = MagicMock(side_effect=simulate)
        mini_study = make_mini_study(study)
        mini_study.scattering_parameters_studies = [study, other]
        analysis = make_design_analysis(mini_study)
        analysis.output_folder = str(tmp_path)
        analysis.optimize_target({}, {})
        used = dict(analysis.optimization_results[-1]["scattering_parameters_kappa"])
        qdo_record.save_scattering(tmp_path, analysis)
        for number, mode in ((1, RESONATOR), (2, QUBIT)):
            folder = tmp_path / "scattering" / str(number)
            result = json.loads((folder / "result_1.json").read_text())
            drawn = json.loads((folder / f"S_{mode}_1_fit.json").read_text())
            assert result["mode"] == mode
            assert result["kappa_Hz"] == pytest.approx(used[param(mode, KAPPA)])
            assert drawn["kappa_used_Hz"] == used[param(mode, KAPPA)]
            assert drawn["fr_GHz"] == result["fit"]["fr"]

    def test_a_mode_name_with_a_dot_keeps_each_iterations_curve(self, tmp_path):
        from qdesignoptimizer.orchestrator.backends import qdo_record

        freq = sweep()
        table = pd.DataFrame({"S21": notch(freq)}, index=freq)
        analysis = SimpleNamespace(
            optimization_results=[
                {"scattering_parameters_Sij": [("res.1", (freq, [], table))]},
                {"scattering_parameters_Sij": [("res.1", (freq, [], table))]},
            ]
        )
        qdo_record.save_scattering(tmp_path, analysis)
        names = sorted(p.name for p in (tmp_path / "scattering" / "1").iterdir())
        assert names == [
            "S_res_1_1.csv",
            "S_res_1_1.png",
            "S_res_1_1_fit.json",
            "S_res_1_2.csv",
            "S_res_1_2.png",
            "S_res_1_2_fit.json",
        ]

    @pytest.mark.parametrize("modes", [(QUBIT, RESONATOR), (RESONATOR, QUBIT)])
    def test_failed_fit_falls_back_to_eigenmode_kappa(self, study, modes):
        study.response = lambda freq: 1 + noise(freq, seed=0)
        analysis = make_design_analysis(make_mini_study(study, modes))
        analysis.optimize_target({}, {})
        assert (
            analysis.system_optimized_params[param(RESONATOR, KAPPA)]
            == EIGENMODE_KAPPAS[RESONATOR]
        )
        result = analysis.optimization_results[-1]["scattering_parameters_kappa"]
        assert result == [(param(RESONATOR, KAPPA), None)]

    def test_failed_fit_keeps_kappa_from_a_capacitance_study(self, study):
        analysis = make_design_analysis(make_mini_study(study))
        capacitance_study = MagicMock(spec=ResonatorDecayIntoWaveguideStudy)
        capacitance_study.mode = RESONATOR
        capacitance_study.get_decay_parameter_type.return_value = KAPPA
        capacitance_study.get_decay_parameter_value.return_value = 2.0e6
        analysis.mini_study.capacitance_matrix_studies = [capacitance_study]
        analysis.opt_targets = []
        for response, kappa, saved in [
            (notch, SCATTERING_KAPPA, SCATTERING_KAPPA),
            (lambda freq: 1 + noise(freq, seed=0), 2.0e6, None),
        ]:
            study.response = response
            analysis.optimize_target({}, {})
            used = analysis.system_optimized_params[param(RESONATOR, KAPPA)]
            assert used == pytest.approx(kappa, rel=0.01)
            result = analysis.optimization_results[-1]["scattering_parameters_kappa"]
            assert result == [(param(RESONATOR, KAPPA), pytest.approx(saved, rel=0.01))]

    def test_failed_fit_does_not_keep_kappa_of_the_previous_iteration(self, study):
        analysis = make_design_analysis(make_mini_study(study))
        analysis.optimize_target({}, {})
        study.response = lambda freq: 1 + noise(freq, seed=0)
        analysis.optimize_target({}, {})
        assert (
            analysis.system_optimized_params[param(RESONATOR, KAPPA)]
            == EIGENMODE_KAPPAS[RESONATOR]
        )

    @pytest.mark.parametrize(
        "kappa, warns", [(47e3, True), (6e6, True), (5e5, False), (2e6, False)]
    )
    def test_warns_if_kappa_differs_strongly_from_the_eigenmode(
        self, study, kappa, warns
    ):
        """The fit may belong to another mode, but it is still used."""
        study.response = lambda freq: notch(freq, kappa=kappa)
        analysis = make_design_analysis(make_mini_study(study))
        with patch.object(design_analysis.log, "warning") as warning:
            analysis.optimize_target({}, {})
        messages = [call.args[0] % call.args[1:] for call in warning.call_args_list]
        assert any("another mode in the sweep" in m for m in messages) == warns
        result = analysis.system_optimized_params[param(RESONATOR, KAPPA)]
        assert result == pytest.approx(kappa, rel=0.01)

    def test_cannot_be_combined_with_surface_properties(self, study):
        with pytest.raises(ValueError, match="surface_properties"):
            make_mini_study(study, surface_properties=SurfaceProperties())

    def test_figure_stays_open_after_plotting_the_progress(self, study):
        analysis = make_design_analysis(make_mini_study(study))
        for iteration in (1, 2):
            analysis.optimize_target({}, {})
            assert plt.get_figlabels() == [
                f"Scattering study for {RESONATOR}, iteration {iteration}"
            ]

    @pytest.mark.parametrize("save_figures", [True, False])
    def test_figure_of_each_iteration_is_saved(self, study, tmp_path, save_figures):
        analysis = make_design_analysis(make_mini_study(study))
        analysis.save_path = str(tmp_path / "result")
        for _ in range(2):
            analysis.optimize_target({}, {}, save_figures=save_figures)
        assert sorted(path.name for path in tmp_path.glob("*.png")) == (
            [f"result_scattering_plot_{RESONATOR}_{i}.png" for i in (1, 2)]
            if save_figures
            else []
        )

    @pytest.mark.parametrize("plot_settings", [None, {}])
    def test_no_figures_without_plot_settings(self, study, plot_settings):
        analysis = make_design_analysis(make_mini_study(study))
        analysis.plot_settings = plot_settings
        del analysis.run_epr  # use the real method
        analysis.mini_study.jj_setup = {"jj": {}}
        analysis.extracted_junctions_for_epr()
        analysis.pinfo = analysis.eig_solver = MagicMock()
        analysis._update_optimized_params_epr = MagicMock()
        with (
            patch("qdesignoptimizer.design_analysis.epr") as epr,
            patch("qdesignoptimizer.design_analysis.save_optimization_results"),
            patch("qdesignoptimizer.design_analysis.deepcopy", lambda value: value),
        ):
            analysis.optimize_target({}, {})
        epr_plot = epr.QuantumAnalysis.return_value.plot_hamiltonian_results
        has_figures = plot_settings is not None
        assert epr_plot.called == plt.show.called == has_figures
        assert bool(plt.get_fignums()) == has_figures

    def test_figure_is_saved_without_save_path(self, study, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        analysis = make_design_analysis(make_mini_study(study))
        analysis.optimize_target({}, {}, save_figures=True)
        assert len(list(tmp_path.glob(f"*_scattering_plot_{RESONATOR}_1.png"))) == 1

    def test_skipped_without_new_eigenmode_results(self, study):
        mini_study = make_mini_study(study)
        analysis = make_design_analysis(mini_study)
        analysis.optimize_target({}, {})
        mini_study.run_capacitance_studies_only = True
        analysis.optimize_target({}, {})
        assert study.simulate_scattering_parameters.call_count == 1
        assert analysis.optimization_results[-1]["scattering_parameters_kappa"] == []

    def test_capacitance_studies_only(self, study):
        analysis = make_design_analysis(
            make_mini_study(study, run_capacitance_studies_only=True)
        )
        analysis.optimize_target({}, {})
        study.simulate_scattering_parameters.assert_not_called()

    def test_design_is_rendered_as_for_the_eigenmode_simulation(self, study):
        analysis = make_design_analysis(
            make_mini_study(
                study, render_qiskit_metal_eigenmode_kw_args={"a": 1, "b": 1}
            )
        )
        analysis.optimize_target({}, {})
        study.render_qiskit_metal(analysis.design, b=2)
        analysis.render_qiskit_metal.assert_called_once_with(analysis.design, a=1, b=2)

    @pytest.mark.parametrize("component", [None, "resonator_2"])
    def test_component_of_interest_must_be_a_mode(self, component):
        with pytest.raises(ValueError, match="component_of_interest"):
            make_mini_study(make_study(component_of_interest=component))


class TestSwappedModes:
    def update_epr(self, participations, jj_setup, modes=(QUBIT, RESONATOR)):
        """Update the EPR results of the modes with the given participations, ordered by frequency.

        Returns:
            list: Warnings
        """
        analysis = make_design_analysis(
            make_mini_study(make_study(), modes, jj_setup=jj_setup)
        )
        analysis.extracted_junctions_for_epr()
        with patch.object(design_analysis.log, "warning") as warning:
            analysis._update_optimized_params_epr(
                pd.DataFrame([QUBIT_FREQ * 1e3, RESONATOR_FREQ * 1e3]),
                pd.DataFrame(np.ones((2, 2))),
                pd.DataFrame(participations),
            )
        for junction in analysis.jj_setups_to_include_in_epr:
            assert (
                analysis.system_optimized_params[
                    param_participation_ratio(QUBIT, junction)
                ]
                == participations[0][0]
            )
        return [call.args[0] % call.args[1:] for call in warning.call_args_list]

    @pytest.mark.parametrize("modes", [(QUBIT, RESONATOR), (RESONATOR, QUBIT)])
    def test_warns_if_the_modes_have_swapped(self, modes):
        setup = junction_setup(QUBIT)
        assert self.update_epr([[0.95], [0.01]], setup, modes) == []
        (message,) = self.update_epr([[0.09], [0.87]], setup, modes)
        assert f"named {RESONATOR} (0.87) than in {QUBIT} (0.09)" in message

    @pytest.mark.parametrize(
        "setup", [{"jj": {}}, {"jj": {"Lj_variable": "Lj"}}, junction_setup("qubit_10")]
    )
    def test_junction_of_unknown_mode_is_not_checked(self, setup):
        assert self.update_epr([[0.09], [0.87]], setup) == []


class TestFitResonance:
    """The one fit QDO's study and the orchestrator's S curve share."""

    def test_a_notch_fit_gives_kappa_r_squared_and_the_curve(self):
        from qdesignoptimizer.sim_scattering_parameters import fit_resonance

        freq = sweep()
        data = notch(freq) * delay(freq) + noise(freq, 1)
        fit = fit_resonance(freq, data, notch=True, sweep=(freq[0], freq[-1]))
        assert fit["fr"] * 1e9 / fit["Ql"] == pytest.approx(SCATTERING_KAPPA, rel=0.02)
        assert 0.99 < fit["r_squared"] <= 1
        assert len(fit["model"]) == len(freq)

    def test_a_resonance_outside_the_sweep_is_not_taken(self):
        from qdesignoptimizer.sim_scattering_parameters import fit_resonance

        freq = sweep()
        with pytest.raises(ValueError, match="outside the sweep"):
            fit_resonance(
                freq, notch(freq), notch=True, sweep=(freq[0], RESONATOR_FREQ - 0.01)
            )

    def test_noise_without_a_resonance_is_not_taken(self):
        from qdesignoptimizer.sim_scattering_parameters import fit_resonance

        freq = sweep()
        with pytest.raises(Exception):
            fit_resonance(
                freq, 1 + noise(freq, 2, 1e-2), notch=True, sweep=(freq[0], freq[-1])
            )


class TestScatteringResultSays:
    """What scattering/<k>/result_<n>.json and the log say of a fit."""

    def _analysis(self, tmp_path, study):
        analysis = make_design_analysis(make_mini_study(study))
        analysis.output_folder = str(tmp_path)
        analysis._output_numbers = {}
        analysis.optimization_results = []
        return analysis

    def _saved(self, tmp_path, counts, kappa_hz):
        study = make_study(counts=counts)
        analysis = self._analysis(tmp_path, study)
        fr = RESONATOR_FREQ
        analysis._save_scattering_result(
            1, RESONATOR, study, fr, {"fr": fr, "Ql": fr * 1e9 / kappa_hz}
        )
        folder = tmp_path / "scattering" / "1"
        return json.loads(next(folder.glob("result_*.json")).read_text()), folder

    def test_a_coarse_sweep_is_warned_of(self, tmp_path):
        # 0.1 GHz in 1001 points: 100 kHz steps, against a 200 kHz linewidth.
        result, folder = self._saved(tmp_path, 1001, 200e3)
        assert result["step_kHz"] == pytest.approx(100)
        assert "more than a third" in result["warning"]
        assert "more than a third" in (folder / "notes.txt").read_text()

    def test_a_fine_sweep_is_not(self, tmp_path):
        # 0.1 GHz in 10001 points: 10 kHz steps.
        result, folder = self._saved(tmp_path, 10001, 200e3)
        assert result["step_kHz"] == pytest.approx(10)
        assert "warning" not in result

    def test_the_kappa_a_fit_replaces_is_logged(self, caplog):
        import logging

        study = make_study()
        analysis = make_design_analysis(make_mini_study(study))
        analysis.system_optimized_params[param(RESONATOR, KAPPA)] = 1.0e6
        freq = sweep()
        with (
            patch.object(
                ScatteringParametersStudy,
                "simulate_scattering_parameters",
                lambda self, **_: setattr(
                    self, "Sij", s_parameters(freq, notch(freq) * delay(freq))
                )
                or self.Sij,
            ),
            caplog.at_level(logging.INFO),
        ):
            analysis.optimize_target({}, {})
        assert (
            "Kappa of resonator" in caplog.text and "replaces 1e+06 Hz" in caplog.text
        )
