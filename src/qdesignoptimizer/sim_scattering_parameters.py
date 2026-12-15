"""Study class for driven-modal scattering parameter simulations."""

from typing import Any, Callable, List, Optional

import matplotlib.pyplot as plt
import numpy as np
from pyEPR.ansys import HfssSetup
from qiskit_metal.analyses.simulation.scattering_impedance import ScatteringImpedanceSim
from qiskit_metal.designs.design_base import QDesign
from resonator_tools import circuit

from qdesignoptimizer.logger import log
from qdesignoptimizer.pass_convergence import save_passes, scattering_passes
from qdesignoptimizer.sim_capacitance_matrix import save_ansys_picture
from qdesignoptimizer.utils.names_parameters import Mode
from qdesignoptimizer.utils.utils import draw_air_bridges, sort_ground_cutouts

MIN_FIT_R_SQUARED = 0.2
"""Fits explaining less of the S-parameter variation than this are rejected.

A correct fit gives about 1, or about 0.5 when the sweep also contains a second,
equally wide resonance. A fit to a band without a resonance gives 0 or less.
"""


def fit_resonance(frequency, data, notch: bool, sweep: tuple) -> dict:
    """The resonator fit QDO takes a kappa from, kappa = fr / Ql (fr in GHz).

    The one fit of simulated S parameters: QDO's scattering study and the
    orchestrator's drawing of it both call this, so they cannot differ.

    Args:
        frequency: The frequencies, in GHz.
        data: The complex S parameter at each frequency.
        notch (bool): True for S21 with two ports (a notch), False for S11
            with one port (in reflection).
        sweep (tuple): The lowest and highest frequency (GHz) a resonance
            found is taken from.

    Returns:
        dict: resonator_tools' fit results, ``r_squared`` (how much of the
        data's variation the fit explains, after the line delay and
        background are removed) and ``model``, the fitted curve at
        ``frequency``.

    Raises:
        Exception: Why the fit is not taken: the fit failed (a sweep without
            a resonance makes resonator_tools raise several kinds of error),
            it is unphysical, the resonance is outside ``sweep``, or R² is
            below ``MIN_FIT_R_SQUARED``.
    """
    port = circuit.notch_port() if notch else circuit.reflection_port()
    port.add_data(np.asarray(frequency, dtype=float), np.asarray(data, dtype=complex))
    port.autofit()
    fit_result = dict(port.fitresults)
    fr, Ql = fit_result["fr"], fit_result["Ql"]
    if not (np.isfinite(fr) and np.isfinite(Ql) and Ql > 0):
        raise ValueError(f"the fit is unphysical: fr={fr} GHz, Ql={Ql}")
    if not sweep[0] <= fr <= sweep[1]:
        raise ValueError(f"the fitted resonance, {fr} GHz, is outside the sweep")
    residual = np.sum(np.abs(port.z_data - port.z_data_sim_norm) ** 2)
    variation = np.sum(np.abs(port.z_data - np.mean(port.z_data)) ** 2)
    r_squared = float(1 - residual / variation)
    if not r_squared >= MIN_FIT_R_SQUARED:  # also rejects nan
        raise ValueError(f"the fit does not describe the data: R^2={r_squared:.3g}")
    return {
        **fit_result,
        "r_squared": r_squared,
        "model": np.asarray(port.z_data_sim, dtype=complex),
    }


class ScatteringParametersStudy:
    """Driven-modal scattering parameter study, used to extract the kappa of a resonator.

    The study is part of a MiniStudy and is run by DesignAnalysis after the eigenmode simulation.
    The sweep is centred on the eigenmode frequency of ``component_of_interest`` and starts from
    the eigenmode mesh. HFSS only accepts this mesh if both simulations have the same geometry.
    The components, ports, open pins, buffer widths and wire-bond options must therefore match
    those of the MiniStudy.

    Both simulations need enough passes for their results to agree. The scattering study refines
    the eigenmode mesh further, and on a coarse eigenmode mesh this can move the resonance by more
    than 100 MHz, out of the sweep, so that no kappa is fitted. Use about as many eigenmode passes
    as scattering ``passes``, or a wider ``bandwidth``.

    Args:
        qiskit_component_names (list): Names of Qiskit Metal components to include in the
            scattering simulation.
        open_pins (list): Pin connections to leave open (not grounded or connected),
            specified as tuples of (component_name, pin_name).
        port_list (list): One port (reflection) or two ports (transmission), specified as
            tuples of (component_name, pin_name, impedance_ohm).
        x_buffer_width_mm (float, optional): Width of simulation buffer space in x-direction
            in millimeters. Defaults to 0.5mm.
        y_buffer_width_mm (float, optional): Width of simulation buffer space in y-direction
            in millimeters. Defaults to 0.5mm.
        render_qiskit_metal (Callable, optional): Function for rendering the design before
            simulation, of the form ``render_qiskit_metal(design, **kwargs)``. DesignAnalysis
            replaces it by the function from DesignAnalysisState.
        render_qiskit_metal_kwargs (dict, optional): Keyword arguments for the render_qiskit_metal
            function. Defaults to an empty dict.
        counts (int, optional): Number of frequency points in the sweep. Defaults to 25000.
            Lowering it is the main lever on scratch-disk usage: every adaptive pass stores
            field solutions for the swept points, and a 20-pass fine-meshed run at 25000
            points grew C:\\Temp to 35GB and filled the system disk.
        component_of_interest (Mode): Mode whose kappa is extracted. Must be one of the modes of
            the MiniStudy.
        bandwidth (float, optional): Total bandwidth of the sweep in GHz. Defaults to 0.1GHz.
            Keep other resonances out of the sweep, since only one resonance is fitted and it
            may be the wrong one. The sweep should still be several times wider than kappa.
        passes (int, optional): Number of passes for the mesh optimization of the Driven Modal
            setup. Defaults to 10.
        hfss_wire_bond_size (int, optional): Size parameter for wire bonds. The span is
            hfss_wire_bond_size * (trace_width + 2 * trace_gap) -- the SUBTRACT path's
            width, not the metal trace's. Defaults to 2, matching MiniStudy; see
            MiniStudy for the two geometric constraints that fix it.
        hfss_wire_bond_offset (str, optional): Offset parameter for wire bonds (with unit).
            Defaults to "0um".
        hfss_wire_bond_threshold (str, optional): Minimum path-segment length for a wire
            bond to be placed (with unit). Defaults to "300um".
        fine_mesh_names (list, optional): Names of rendered geometry objects to apply a manual
            fine-mesh operation to (e.g. coupling capacitor polys), in addition to any mesh
            linked from the eigenmode simulation. Defaults to None (no manual mesh operation).
        max_mesh_length (str, optional): Maximum mesh element size (with unit) for
            fine_mesh_names. Defaults to "5um".
    """

    def __init__(
        self,
        qiskit_component_names: List[str],
        open_pins: List[tuple],
        port_list: List[tuple],
        x_buffer_width_mm: float = 0.5,
        y_buffer_width_mm: float = 0.5,
        render_qiskit_metal: Optional[Callable] = None,
        render_qiskit_metal_kwargs: Optional[dict] = None,
        counts: int = 25000,
        component_of_interest: Optional[Mode] = None,
        bandwidth: float = 0.1,
        passes: int = 10,
        hfss_wire_bond_size: int = 2,
        hfss_wire_bond_offset: str = "0um",
        hfss_wire_bond_threshold: str = "300um",
        fine_mesh_names: Optional[List[str]] = None,
        max_mesh_length: str = "5um",
    ):
        if len(port_list) not in (1, 2):
            raise ValueError(
                f"A scattering parameters study needs 1 or 2 ports, not {len(port_list)}."
            )
        self.qiskit_component_names = qiskit_component_names
        self.open_pins = open_pins
        self.x_buffer_width_mm = x_buffer_width_mm
        self.y_buffer_width_mm = y_buffer_width_mm
        self.render_qiskit_metal = render_qiskit_metal
        self.render_qiskit_metal_kwargs = render_qiskit_metal_kwargs or {}
        self.counts = counts
        self.port_list = port_list
        self.component_of_interest = component_of_interest
        self.bandwidth = bandwidth
        self.passes = passes
        # Mirrors MiniStudy's wire-bond options. Without these the DrivenModal
        # render falls through to the qiskit-metal renderer defaults
        # (wb_size=5, wb_threshold="400um"), which draw bonds spanning
        # wb_size * cpw_gap_width. On a tightly folded meander that exceeds the
        # arm-to-arm pitch, the bonds intersect each other and HFSS refuses to
        # solve ("Parts g_wb_N and g_wb_M intersect" -> com_error from
        # Analyze()). The eigenmode path already propagates these, see
        # design_analysis.py's run_eigenmodes.
        self.hfss_wire_bond_size = hfss_wire_bond_size
        self.hfss_wire_bond_offset = hfss_wire_bond_offset
        self.hfss_wire_bond_threshold = hfss_wire_bond_threshold
        self.fine_mesh_names = fine_mesh_names
        self.max_mesh_length = max_mesh_length

    def set_render_qiskit_metal(self, render_qiskit_metal: Callable) -> None:
        """Set the rendering function to use before the scattering simulation.

        This method allows updating the rendering function after initialization,
        particularly useful when a DesignAnalysisState is used for within a DesignAnalysis context.

        Args:
            render_qiskit_metal (Callable): Function for rendering the design before simulation.
                Takes the form ``render_qiskit_metal(design, **kwargs)``.
        """
        self.render_qiskit_metal = render_qiskit_metal

    def simulate_scattering_parameters(
        self,
        design: QDesign,
        eigenmode_setup: Optional[HfssSetup] = None,
        hfss_design_name: str = "Scattering_Study",
        center_frequency: float = 5,
        passes_plot: Optional[str] = None,
        picture: Optional[str] = None,
        passes_title: str = "",
    ):
        """Simulate scattering parameters using HFSS.

        Runs the HFSS simulation for the specified design and returns the results. Uses the
        connection to Ansys which DesignAnalysis has opened.

        Args:
            design (QDesign): The Qiskit Metal design object to simulate.
            eigenmode_setup (HfssSetup, optional): Eigenmode setup to link the mesh from. If None,
                an entirely new mesh is generated.
            hfss_design_name (str): Name of the HFSS design. Defaults to "Scattering_Study".
            center_frequency (float): Center frequency for the simulation in GHz. Defaults to 5 GHz.
            passes_plot (str, optional): A .svg file: how the driven-modal solve converged,
                pass by pass, is saved there (and the numbers in a .json beside it). None
                saves none.
            picture (str, optional): A .png file: a picture of the model as rendered in
                HFSS, ports and wire bonds included, saved before the solve. None saves none.
            passes_title (str, optional): The title of the convergence plot; default the
                HFSS design's name.

        Returns:
            tuple: Frequencies in Hz, list of S-parameter arrays, and a DataFrame of the
            S-parameters indexed by frequency in GHz.
        """
        if self.render_qiskit_metal is not None:
            self.render_qiskit_metal(design, **self.render_qiskit_metal_kwargs)

        scatteringanalysis = ScatteringImpedanceSim(design, "hfss")

        scattering_analysis_renderer = scatteringanalysis.renderer

        scattering_analysis_renderer.activate_ansys_design(
            hfss_design_name, "drivenmodal"
        )
        # Set design variables through the renderer's existing connection
        # (pinfo.design, a pyEPR HfssDesign) instead of opening a second pyaedt
        # Hfss(...) session. The second session can fail with a gRPC "Failed to
        # connect to Desktop Session" error while the renderer's connection is
        # open, leaving hfss.variable_manager as None.
        for key, value in design.variables.items():
            scattering_analysis_renderer.pinfo.design.set_variable(key, value)
        # Replace the setup of an earlier run. Otherwise the new setup gets another name.
        scattering_analysis_renderer.pinfo.design.delete_setup("Setup_QDO")
        # The scattering result says what it solved with (private: not a
        # setting of the study, which its study.yaml records).
        self._solver_setup: dict[str, Any] = {
            "max_delta_s": 0.001,
            "min_passes": self.passes,
            "max_passes": self.passes,
            "freq_ghz": float(center_frequency),
            "min_converged": 5,
            "pct_refinement": 20,
            "basis_order": -1,
            "mesh_linked_to_eigenmode_setup": eigenmode_setup is not None,
            # min_passes is max_passes: every pass runs, max_delta_s does
            # not stop it early.
            "stops_at_max_delta_s": False,
            "sweep": {
                "type": "Fast",
                "start_ghz": float(center_frequency - self.bandwidth / 2),
                "stop_ghz": float(center_frequency + self.bandwidth / 2),
                "count": self.counts,
            },
        }
        setup = scattering_analysis_renderer.add_drivenmodal_setup(
            name="Setup_QDO",
            **{
                k: v
                for k, v in self._solver_setup.items()
                if k
                not in (
                    "mesh_linked_to_eigenmode_setup",
                    "stops_at_max_delta_s",
                    "sweep",
                )
            },
        )
        scattering_analysis_renderer.options["x_buffer_width_mm"] = (
            self.x_buffer_width_mm
        )
        scattering_analysis_renderer.options["y_buffer_width_mm"] = (
            self.y_buffer_width_mm
        )
        scattering_analysis_renderer.options["wb_size"] = self.hfss_wire_bond_size
        scattering_analysis_renderer.options["wb_offset"] = self.hfss_wire_bond_offset
        scattering_analysis_renderer.options["wb_threshold"] = (
            self.hfss_wire_bond_threshold
        )
        scattering_analysis_renderer.clean_active_design()
        sort_ground_cutouts(scattering_analysis_renderer)
        scattering_analysis_renderer.render_design(
            selection=self.qiskit_component_names,
            open_pins=self.open_pins,
            port_list=self.port_list,
            jj_to_port=[],
            ignored_jjs=[],
            box_plus_buffer=True,
        )
        draw_air_bridges(
            scattering_analysis_renderer.modeler, design, self.qiskit_component_names
        )
        if self.fine_mesh_names:
            scattering_analysis_renderer.modeler.mesh_length(
                "fine_mesh",
                self.fine_mesh_names,
                MaxLength=self.max_mesh_length,
                RefineInside=True,
            )
        save_ansys_picture(scattering_analysis_renderer, picture)
        start_freq = center_frequency - self.bandwidth / 2
        stop_freq = center_frequency + self.bandwidth / 2
        scattering_analysis_renderer.pinfo.get_setup(name=setup.name)
        if eigenmode_setup is not None:
            setup.setup_link(eigenmode_setup)
        scattering_analysis_renderer.add_sweep(
            setup_name=setup.name,
            name="Sweep",
            start_ghz=start_freq,
            stop_ghz=stop_freq,
            count=self.counts,
            type="Fast",
        )

        Sij = ["S11"] if len(self.port_list) == 1 else ["S11", "S21", "S12", "S22"]
        scattering_analysis_renderer.analyze_sweep("Sweep", setup.name)
        save_passes(
            lambda: scattering_passes(
                scattering_analysis_renderer.pinfo.get_setup(name=setup.name),
                self._solver_setup["max_delta_s"],
                self._solver_setup["min_converged"],
            ),
            passes_plot,
            passes_title or f"HFSS driven-modal solve ({hfss_design_name})",
        )
        self.Sij = scattering_analysis_renderer.get_params(Sij)
        return self.Sij

    def fit_resonator(self, ports: list, r_freq: float) -> Optional[dict]:
        """Fit the resonance in the simulated scattering parameters.

        Args:
            ports (list): List of ports used in the simulation. One port is fitted in reflection
                (S11) and two ports in transmission (S21).
            r_freq (float): Expected resonance frequency in GHz.

        Returns:
            dict | None: Fit results from resonator_tools, where kappa = fr / Ql with fr in GHz,
            and ``r_squared`` (see ``fit_resonance``). None if the fit failed or does not
            describe a resonance within the sweep.
        """
        if len(ports) not in (1, 2):
            raise ValueError(
                "Invalid number of ports. Only 1 or 2 ports are supported."
            )
        Sij = "S11" if len(ports) == 1 else "S21"
        try:
            fit = fit_resonance(
                self.Sij[-1].index.to_numpy(),
                self.Sij[-1][Sij].to_numpy(),
                notch=len(ports) == 2,
                sweep=(r_freq - self.bandwidth / 2, r_freq + self.bandwidth / 2),
            )
        # A sweep without a resonance can make the fit raise several exception types
        except Exception as e:  # pylint: disable=broad-exception-caught
            log.warning("Resonator fit rejected: %s", e)
            return None
        fit_result = {k: v for k, v in fit.items() if k != "model"}
        log.info("Scattering analysis %s", fit_result)
        return fit_result

    def plot(
        self,
        title: str = "",
        Sij: Optional[List[str]] = None,
        block: bool = False,
        file_name: Optional[str] = None,
    ):
        """Plot magnitude and phase of the simulated scattering parameters.

        Args:
            title (str): Title of the figure. An open figure with the same title is replaced.
            Sij (List[str], optional): Scattering parameters to plot, e.g. ["S11", "S21"].
                Defaults to S11 for one port and S21 for two ports.
            block (bool): If True, block execution until the figure is closed.
            file_name (str, optional): File to save the figure to. Defaults to None (not saved).
        """
        if not Sij:
            Sij = ["S11"] if len(self.port_list) == 1 else ["S21"]

        frequencies = self.Sij[-1].index
        fig, ax = plt.subplots(1, 2, figsize=(12, 6), num=title or None, clear=True)
        for name in Sij:
            values = self.Sij[-1][name]
            ax[0].plot(frequencies, 20 * np.log10(np.abs(values)), label=name)
            ax[1].plot(frequencies, np.angle(values, deg=True), label=name)
        ax[0].set_title("Magnitude")
        ax[0].set_ylabel("Magnitude (dB)")
        ax[1].set_title("Phase")
        ax[1].set_ylabel("Phase (degrees)")
        for axis in ax:
            axis.set_xlabel("Frequency (GHz)")
            axis.grid()
            axis.legend()
        fig.suptitle(title, fontsize=16)
        plt.tight_layout()
        if file_name is not None:
            fig.savefig(file_name)
        plt.show(block=block)
