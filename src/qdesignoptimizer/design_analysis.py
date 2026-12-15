"""Core class for managing, optimizing and analyzing quantum circuit designs using electromagnetic simulations."""

import inspect
import io
import json
import os
import time
from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import asdict
from functools import partial
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import pyEPR as epr
from pyEPR._config_default import config
from qiskit_metal.analyses.quantization import EPRanalysis

import qdesignoptimizer
from qdesignoptimizer import study_outputs
from qdesignoptimizer.anmod_optimizer import ANModOptimizer
from qdesignoptimizer.design_analysis_types import (
    DesignAnalysisState,
    MeshingMap,
    MiniStudy,
    OptTarget,
    SimulationResults,
)
from qdesignoptimizer.logger import dict_log_format, log
from qdesignoptimizer.mode_identification import (
    assign_modes,
    get_energy_shares,
    get_mode_shares,
)
from qdesignoptimizer.pass_convergence import eigenmode_passes, save_passes
from qdesignoptimizer.sim_capacitance_matrix import (
    CapacitanceMatrixStudy,
    ModeDecayStudy,
    ResonatorDecayIntoWaveguideStudy,
    save_ansys_picture,
    save_field_pictures,
)
from qdesignoptimizer.sim_plot_progress import plot_progress  # type: ignore
from qdesignoptimizer.sim_scattering_parameters import ScatteringParametersStudy
from qdesignoptimizer.study_outputs import (
    CAPACITANCE_FOLDER,
    EIGENMODE_FOLDER,
    SCATTERING_FOLDER,
)
from qdesignoptimizer.utils.names_design_variables import design_var_lj
from qdesignoptimizer.utils.names_parameters import (
    CAPACITANCE,
    CHARGE_LINE_LIMITED_T1,
    FREQ,
    KAPPA,
    NONLIN,
    Mode,
    param,
    param_capacitance,
    param_nonlin,
    param_participation_ratio,
)
from qdesignoptimizer.utils.utils import draw_air_bridges, sort_ground_cutouts

MAX_KAPPA_RATIO = 5
"""Warn if the kappa of a scattering study differs by more than this factor from the kappa of the
previous simulations. Correct fits have differed from the eigenmode kappa by a factor of 2."""


def activate_eigenmode_design(renderer, design_name: str):
    """Make ``design_name`` the active eigenmode design; return its pinfo.

    When the design already exists in the Ansys project, qiskit-metal
    reconnects the design but keeps the setup of the design active before
    it, so a study would solve (and read the fields of) the wrong design.
    Partitioned studies take turns in one project, so connect the setup
    of the design now active (its first setup: the last design's setup
    name may not exist in it).
    """
    renderer.activate_ansys_design(design_name, "eigenmode")
    pinfo = renderer.pinfo
    pinfo.setup_name = None
    pinfo.connect_setup()
    return pinfo


class _ComGeometryModeler:
    """3D-modeler operations issued on the COM Ansys session (single-window path).

    Surface-participation-ratio rendering needs a handful of modeler operations
    (section, clone, thicken, move, group, material assignment). These used to
    run through a separate pyaedt ``Hfss()`` object, but under the pyaedt gRPC
    backend that opens a *second* Ansys session which cannot see the geometry
    rendered by qiskit-metal's COM renderer -- the chip ``"main"`` object lives
    in the COM session while the pyaedt modeler points at an empty one, so the
    surface operations failed with ``part with name "main" is not found`` and a
    second Ansys window opened.

    This adapter routes every operation through the *same* COM session that
    renders the design and runs the pyEPR analysis, so there is a single window
    and the surfaces are created exactly where ``get_Qsurface`` /
    ``get_Qdielectric`` read them. Boolean ops that have a proven pyEPR wrapper
    delegate to it; the rest issue raw ``oEditor`` script calls whose argument
    arrays mirror pyaedt's own modeler.

    It is deliberately a thin seam: an all-gRPC backend can replace this class
    without touching the surface-rendering logic, once pyEPR's gRPC EPR gains
    surface/dielectric participation support.
    """

    def __init__(self, com_modeler):
        # ``com_modeler`` is the pyEPR ``HfssModeler`` exposed by the qiskit-metal
        # COM renderer (``renderer.modeler``); ``_modeler`` is the raw oEditor.
        self._modeler = com_modeler
        self._oeditor = com_modeler._modeler
        self._units = self._oeditor.GetModelUnits()

    def _length(self, value):
        """Format a length for oEditor: pass strings through, append model units to numbers."""
        return value if isinstance(value, str) else f"{value}{self._units}"

    # --- boolean ops: delegate to the proven pyEPR COM wrappers --------------
    def get_objects_in_group(self, group):
        return list(self._modeler.get_objects_in_group(group))

    def unite(self, names, keep_originals=False):
        names = list(names)
        self._modeler.unite(names, keep_originals)
        return names[0]

    def subtract(self, blank_name, tool_names, keep_originals=False):
        if isinstance(tool_names, str):
            tool_names = [tool_names]
        self._modeler.subtract(blank_name, list(tool_names), keep_originals)
        return blank_name

    def move(self, name, vector):
        self._modeler.translate(name, [self._length(v) for v in vector])
        return name

    # --- ops without a pyEPR wrapper: raw oEditor (arrays mirror pyaedt) -----
    def section(self, name, plane):
        self._oeditor.Section(
            ["NAME:Selections", "Selections:=", name, "NewPartsModelFlag:=", "Model"],
            [
                "NAME:SectionToParameters",
                "CreateNewObjects:=",
                True,
                "SectionPlane:=",
                plane,
                "SectionCrossObject:=",
                False,
            ],
        )

    def clone(self, name, new_name):
        """Copy an object in place, without the clipboard.

        Copy and Paste of HFSS use the Windows clipboard, which is not available
        while the screen is locked. HFSS refuses to duplicate with zero shift, so the
        copy is made 1 mm to the side and moved back.
        """
        copy = self._oeditor.DuplicateAlongLine(
            ["NAME:Selections", "Selections:=", name, "NewPartsModelFlag:=", "Model"],
            [
                "NAME:DuplicateToAlongLineParameters",
                "CreateNewObjects:=",
                True,
                "XComponent:=",
                "1mm",
                "YComponent:=",
                "0mm",
                "ZComponent:=",
                "0mm",
                "NumClones:=",
                "2",  # the original and one copy
            ],
            ["NAME:Options", "DuplicateAssignments:=", False],
        )[0]
        self.move(copy, ["-1mm", "0mm", "0mm"])
        self._oeditor.ChangeProperty(
            [
                "NAME:AllTabs",
                [
                    "NAME:Geometry3DAttributeTab",
                    ["NAME:PropServers", copy],
                    ["NAME:ChangedProps", ["NAME:Name", "Value:=", new_name]],
                ],
            ]
        )
        return new_name

    def thicken_sheet(self, name, thickness, both_sides=False):
        self._oeditor.ThickenSheet(
            ["NAME:Selections", "Selections:=", name, "NewPartsModelFlag:=", "Model"],
            [
                "NAME:SheetThickenParameters",
                "Thickness:=",
                self._length(thickness),
                "BothSides:=",
                both_sides,
            ],
        )
        return name

    def create_group(self, objects, group_name):
        parts = ",".join(objects) if isinstance(objects, (list, tuple)) else objects
        assigned = self._oeditor.CreateGroup(
            [
                "NAME:GroupParameter",
                "ParentGroupID:=",
                "Model",
                "Parts:=",
                parts,
                "SubmodelInstances:=",
                "",
                "Groups:=",
                "",
            ]
        )
        if group_name and group_name != assigned:
            self._oeditor.ChangeProperty(
                [
                    "NAME:AllTabs",
                    [
                        "NAME:Attributes",
                        ["NAME:PropServers", assigned],
                        ["NAME:ChangedProps", ["NAME:Name", "Value:=", group_name]],
                    ],
                ]
            )
            return group_name
        return assigned

    def ungroup(self, groups):
        self._oeditor.Ungroup(["Groups:=", list(groups)])

    def assign_material(self, objects, material):
        servers = list(objects) if isinstance(objects, (list, tuple)) else [objects]
        # AEDT stores the material name double-quoted (see pyaedt object_3d).
        self._oeditor.ChangeProperty(
            [
                "NAME:AllTabs",
                [
                    "NAME:Geometry3DAttributeTab",
                    ["NAME:PropServers", *servers],
                    [
                        "NAME:ChangedProps",
                        ["NAME:Material", "Value:=", f'"{material}"'],
                    ],
                ],
            ]
        )
        return objects


def _accepted(method, outputs: Dict[str, Any]) -> Dict[str, Any]:
    """Of the output arguments (``picture=``, ``passes_plot=``, ...) for a
    study's ``simulate_*`` method, those it takes and that are set. A study
    class of the user's that overrides the method without them still runs;
    its outputs are then not saved, which is logged."""
    given = {k: v for k, v in outputs.items() if v is not None}
    if not given:
        return {}
    try:
        parameters = inspect.signature(method).parameters.values()
    except (TypeError, ValueError):
        return given
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters):
        return given
    names = {p.name for p in parameters}
    dropped = sorted(set(given) - names)
    if dropped:
        log.warning(
            "%s takes no %s: not saved for it",
            getattr(method, "__qualname__", method),
            ", ".join(dropped),
        )
    return {k: v for k, v in given.items() if k in names}


def _decay_type(study) -> Optional[str]:
    """The decay parameter a chained study gives (``KAPPA``, say), None
    for a study that gives none."""
    get = getattr(study, "get_decay_parameter_type", None)
    return get() if callable(get) else None


def _ministudy_kind(mini_study) -> tuple:
    """What tells two MiniStudies apart in an output folder: their modes,
    components, and chained studies (kind and components)."""

    def chained(studies):
        return tuple(
            (type(s).__name__, tuple(getattr(s, "qiskit_component_names", None) or []))
            for s in studies or []
        )

    if mini_study is None:
        return ()
    return (
        tuple(str(m) for m in getattr(mini_study, "modes", None) or []),
        tuple(getattr(mini_study, "qiskit_component_names", None) or []),
        chained(getattr(mini_study, "capacitance_matrix_studies", None)),
        chained(getattr(mini_study, "scattering_parameters_studies", None)),
    )


class DesignAnalysis:
    """Manager for quantum circuit design optimization and electromagnetic simulation.

    Handles the workflow of:

        - Simulation setup for eigenmode and capacitance calculations
        - Parameter extraction from simulations
        - Design variable optimization based on physical targets
        - Result tracking and visualization

    This class integrates HFSS/ANSYS simulations with Qiskit Metal designs to automate
    the optimization of superconducting circuit parameters.

    Args:
        state (DesignAnalysisState): State object containing design, render function, and target parameters.
        mini_study (MiniStudy): Simulation parameters including component names, modes, and passes.
        opt_targets (List[OptTarget]): List of target physical parameters to optimize and their design variable relationships.
        save_path (str): Location to save optimization results.
        update_design_variables (bool): Whether to automatically update design files with optimized values.
        plot_settings (dict): Configuration for progress visualization plots. If None, no figures
            are created at all, e.g. for automatic optimizations.
        meshing_map (List[MeshingMap]): Custom mesh refinement configurations for specific components.
        minimization_tol (float): tolerance used to terminate the solution of an optimization step.
        output_folder (str, optional): A folder for what each solve leaves besides its
            results, one subfolder per simulation of the MiniStudy, numbered as its
            lists number them (from 1); ``<n>`` is the iteration:

            * ``eigenmode/``: ``model_<n>.png``, the model as rendered in Ansys;
              ``<mode>_field_<n>.png``, each simulated mode's electric field;
              ``passes_<n>.svg`` (numbers in ``.json``), how the solve converged,
              pass by pass; ``results_<n>.csv``, ``chi_MHz_<n>.csv``,
              ``participation_<n>.csv``, ``surface_participation_<n>.csv``;
            * ``capacitance/<study>/``: ``model_<n>.png``, ``passes_<n>.svg``,
              ``matrix_fF_<n>.csv`` and ``result_<n>.json`` of each of
              ``capacitance_matrix_studies``;
            * ``scattering/<study>/``: ``model_<n>.png``, ``passes_<n>.svg`` and
              ``result_<n>.json`` (QDO's fit) of each of
              ``scattering_parameters_studies``;
            * in each: ``study.yaml`` (which simulation, its settings) and
              ``notes.txt`` (each iteration started and done; files not saved).

            See ``qdesignoptimizer.study_outputs``. None (the default) saves none, unless ``DesignAnalysis.output_folder_default``
            names a folder. Give each MiniStudy a folder of its own: two DesignAnalyses given
            the same folder write into the same subfolders (numbered in turn, ``study.yaml``
            of the first). Only with ``output_folder_default`` (as the orchestrator runs a
            study) does a different MiniStudy get a ``ministudy_<k>/`` of its own.
        is_part_of_partitioned_optimization (bool): Whether the optimization is a partition of part of
        a larger system. True: will disable automatic checks for which modes are required.

    """

    #: The output folder when a DesignAnalysis is not given one (see
    #: ``output_folder``); the simulation orchestrator sets it while a study runs.
    output_folder_default: Optional[str] = None
    #: While a list (the orchestrator's, as a study runs), every
    #: DesignAnalysis that takes ``output_folder_default`` is added to it, so
    #: what is kept of a study covers one a project built again after Ansys
    #: dropped. One of another MiniStudy (a partitioned optimization) keeps
    #: its files in ``<folder>/ministudy_<k>/`` instead (``_shared_folder``).
    made_with_output_folder: Optional[List["DesignAnalysis"]] = None
    #: This analysis's output folder (set in ``__init__``).
    output_folder: Optional[str] = None

    #: The number each iteration's output files carry (see ``_output_iteration``).
    _output_numbers: Optional[Dict[int, int]] = None
    #: The simulations' folders the iteration being run has started in.
    _started_folders: Optional[List[tuple]] = None

    _identified_modes: Optional[Dict[Mode, int]] = None
    """Eigenmode index of each mode in the latest eigenmode simulation, if it could be identified."""

    def __init__(
        self,
        state: DesignAnalysisState,
        mini_study: MiniStudy,
        opt_targets: Optional[List[OptTarget]] = None,
        save_path: str = "analysis_result",
        update_design_variables: bool = True,
        plot_settings: Optional[dict] = None,
        meshing_map: Optional[List[MeshingMap]] = None,
        minimization_tol: float = 1e-17,
        is_part_of_partitioned_optimization: bool = False,
        output_folder: Optional[str] = None,
    ):
        self.output_folder = output_folder or DesignAnalysis.output_folder_default
        made = DesignAnalysis.made_with_output_folder
        if not output_folder and self.output_folder and made is not None:
            self.output_folder = self._shared_folder(made, mini_study)
            made.append(self)
        self.design_analysis_version = qdesignoptimizer.__version__
        self.state = (
            state  # the system_optimized_params will be synced with the injected state
        )
        self.design = state.design

        self.mini_study = mini_study
        self.opt_targets: List[OptTarget] = opt_targets or []
        self.all_design_vars = [target.design_var for target in self.opt_targets]
        self.render_qiskit_metal = state.render_qiskit_metal
        self.system_target_params = state.system_target_params

        self.is_system_optimized_params_initialized = False
        if state.system_optimized_params is not None:
            sys_opt_param = state.system_optimized_params
            self.is_system_optimized_params_initialized = True
        else:

            def fill_leaves_with_none(nested_dict):
                for key, value in nested_dict.items():
                    if isinstance(value, dict):
                        fill_leaves_with_none(value)
                    else:
                        nested_dict[key] = None
                return nested_dict

            sys_opt_param = fill_leaves_with_none(deepcopy(state.system_target_params))
        self.system_optimized_params = sys_opt_param

        self.save_path = save_path
        self.update_design_variables = update_design_variables
        self.plot_settings = plot_settings
        self.meshing_map: List[MeshingMap] = meshing_map or []
        self.minimization_tol = minimization_tol
        self.is_part_of_partitioned_optimization = is_part_of_partitioned_optimization

        self.anmod_optimizer = ANModOptimizer(
            opt_targets=self.opt_targets,
            system_target_params=self.system_target_params,
            adjustment_rate=self.mini_study.adjustment_rate,
            minimization_tol=self.minimization_tol,
        )

        self.optimization_results: list[dict] = []
        self.minimization_results: list[dict] = []
        self._connect_ansys()
        self.setup_eigenmode()
        self._validate_opt_targets()
        self.extracted_junctions_for_epr()

        assert (
            not self.system_target_params is self.system_optimized_params
        ), "system_target_params and system_optimized_params cannot be references to the same object"

    def update_nbr_passes(self, nbr_passes: int):
        """Update the number of simulation passes."""
        self.mini_study.nbr_passes = nbr_passes
        self.setup.passes = nbr_passes

    def update_nbr_passes_capacitance_ministudies(self, nbr_passes: int):
        """Updates the number of passes for capacitance matrix studies."""
        if self.mini_study.capacitance_matrix_studies:
            for cap_study in self.mini_study.capacitance_matrix_studies:
                cap_study.nbr_passes = nbr_passes

    def update_delta_f(self, delta_f: float):
        """Update eigenmode convergence tolerance."""
        self.mini_study.delta_f = delta_f
        self.setup.delta_f = delta_f

    def extracted_junctions_for_epr(self):
        """Extract junctions for EPR analysis."""
        self.no_junctions = (
            self.mini_study.jj_setup is None or len(self.mini_study.jj_setup) == 0
        )

        self.jj_setups_to_include_in_epr = {}
        for key, val in self.mini_study.jj_setup.items():
            # experimental implementation. to be generalized in the future to arbitrary junction potentials
            # this is a simple way to implement a linear potential only
            if "junction_type" in val and val["junction_type"] == "linear":
                continue
            self.jj_setups_to_include_in_epr[key] = val

    def _validate_opt_targets(self):
        """Validate opt_targets."""
        if self.opt_targets:
            for target in self.opt_targets:
                assert (
                    target.design_var in self.design.variables
                ), f"Design variable {target.design_var} not found in design variables."
                if target.target_param_type == CHARGE_LINE_LIMITED_T1:
                    assert (
                        len(self.mini_study.capacitance_matrix_studies) != 0
                    ), "capacitance_matrix_studies in ministudy must be populated for Charge line T1 decay study."
                elif target.target_param_type == KAPPA:
                    # Check if there is a ResonatorDecayIntoWaveguideStudy in capacitance_matrix_studies
                    # if not, ensure enough modes are simulated
                    if not any(
                        isinstance(study, ResonatorDecayIntoWaveguideStudy)
                        for study in self.mini_study.capacitance_matrix_studies
                    ):
                        assert len(self.mini_study.modes) >= len(
                            target.involved_modes
                        ), f"Target for {target.target_param_type} expects \
                        {len(target.involved_modes)} modes but only {self.setup.n_modes} modes will be simulated."
                elif target.target_param_type == CAPACITANCE:
                    # Note: involved_modes here are capacitor element names, not modes
                    capacitance_1 = target.involved_modes[0]
                    capacitance_2 = target.involved_modes[1]
                    assert (
                        param_capacitance(*target.involved_modes)
                        in self.system_target_params
                    ), f"Target for '{CAPACITANCE}' requires {param_capacitance(*target.involved_modes)} in system_target_params."
                    assert (
                        len(target.involved_modes) == 2
                    ), f"Target for {target.target_param_type} expects 2 capacitance names, but {len(target.involved_modes)} were given."
                    assert isinstance(
                        capacitance_1, str
                    ), f"First capacitance name {capacitance_1} must be a string."
                    assert isinstance(
                        capacitance_2, str
                    ), f"Second capacitance name {capacitance_2} must be a string."

                elif target.target_param_type == NONLIN:
                    assert (
                        len(target.involved_modes) == 2
                    ), f"Target for {target.target_param_type} expects 2 modes."

                    # Check unique modes needed for simulation
                    # e.g. the computation of the anharmonicity only requires one mode in the mini_study setup but two modes are specified in the target.
                    # in contrast, the computation of cross-Kerr requires two different modes to be simulated.
                    unique_modes = set(target.involved_modes)
                    assert len(self.mini_study.modes) >= len(
                        unique_modes
                    ), f"Target for {target.target_param_type} requires {len(unique_modes)} unique mode(s) \
                        but only {len(self.mini_study.modes)} mode(s) will be simulated."
                    if not self.is_part_of_partitioned_optimization:
                        for mode in unique_modes:
                            assert (
                                mode in self.mini_study.modes
                            ), f"Target mode {mode} not found in modes which will be simulated."
                else:
                    assert len(self.mini_study.modes) >= len(
                        target.involved_modes
                    ), f"Target for {target.target_param_type} expects \
                        {len(target.involved_modes)} modes but only {self.setup.n_modes} modes will be simulated."
                    if not self.is_part_of_partitioned_optimization:
                        for mode in target.involved_modes:
                            assert (
                                mode in self.mini_study.modes
                            ), f"Target mode {mode} \
                                not found in modes ({self.mini_study.modes}) which will be simulated."

            design_variables = [target.design_var for target in self.opt_targets]
            assert len(design_variables) == len(
                set(design_variables)
            ), "Design variables must be unique."

    def update_var(self, updated_design_vars: dict, system_optimized_params: dict):
        """Update junction and design variables in mini_study, design, pinfo and."""

        for key, val in {**self.design.variables, **updated_design_vars}.items():
            self.pinfo.design.set_variable(key, val)
            self.design.variables[key] = val

        self.eig_solver.sim.setup.vars = self.design.variables
        self.eig_solver.setup.junctions = self.mini_study.jj_setup

        if system_optimized_params is not None:
            self.system_optimized_params = {
                **self.system_optimized_params,
                **system_optimized_params,
            }
        if self.is_system_optimized_params_initialized or system_optimized_params:
            self.state.system_optimized_params = self.system_optimized_params

    def get_fine_mesh_names(self):
        """The fine mesh for the eigenmode study of HFSS can be set in two different ways. First, via an attribute in the component class with function name "get_meshing_names".
        This function should return the list of part names, e.g. {name}_flux_line_left. The second option is to specify the part names via the meshing_map as keyword in the DesginAnalysis class.
        """
        finer_mesh_names = []
        for component in self.mini_study.qiskit_component_names:
            if hasattr(self.design.components[component], "get_meshing_names"):
                finer_mesh_names += self.design.components[
                    component
                ].get_meshing_names()
            elif self.meshing_map is not None:
                for m_map in self.meshing_map:
                    if isinstance(
                        self.design.components[component], m_map.component_class
                    ):
                        finer_mesh_names += m_map.mesh_names(component)
            else:
                log.info("No fine mesh map was found for %s", component)

        return finer_mesh_names

    def get_port_gap_names(self):
        """Get names of all endcap ports in the design."""
        return [f"endcap_{comp}_{name}" for comp, name, _ in self.mini_study.port_list]

    def _connect_ansys(self):
        """Connect to the project which is active in Ansys.

        Called only once, so that the optimization stays in this project even if another
        project is opened in Ansys while it runs.
        """
        self.eig_solver = EPRanalysis(self.design, "hfss")
        self.eig_solver.sim.setup.name = "Resonator_setup"
        self.renderer = self.eig_solver.sim.renderer
        log.info(
            "self.eig_solver.sim.setup %s", dict_log_format(self.eig_solver.sim.setup)
        )
        self.eig_solver.setup.sweep_variable = "dummy"
        self.renderer.start()

    def _activate_eigenmode_design(self):
        """Point the Ansys connection at the eigenmode design and its setup.

        Scattering studies share this connection and leave it at their own design.
        """
        self.pinfo = activate_eigenmode_design(
            self.renderer, self.mini_study.design_name
        )
        self.setup = self.pinfo.setup

    def setup_eigenmode(self):
        """Activate the eigenmode design and configure its setup."""
        self._activate_eigenmode_design()
        self.setup.n_modes = len(self.mini_study.modes)
        self.setup.passes = self.mini_study.nbr_passes
        self.setup.delta_f = self.mini_study.delta_f
        self.renderer.options["x_buffer_width_mm"] = self.mini_study.x_buffer_width_mm
        self.renderer.options["y_buffer_width_mm"] = self.mini_study.y_buffer_width_mm
        self.renderer.options["max_mesh_length_port"] = (
            self.mini_study.max_mesh_length_port
        )

    def run_eigenmodes(self):
        """Simulate eigenmodes."""
        self.setup_eigenmode()
        self.update_var({}, {})
        self.pinfo.validate_junction_info()
        # Surface-participation geometry ops run on the renderer's OWN Ansys
        # session by reusing its oEditor (self.renderer.modeler) -- see
        # _ComGeometryModeler. This opens no new connection, so there is a single
        # Ansys window. NB: attaching a *separate* pyaedt Hfss instead -- gRPC or
        # COM (new_desktop=False) -- was tested and always opens a second Ansys
        # window that cannot see the rendered geometry, so it is not used.
        self._geom = _ComGeometryModeler(self.renderer.modeler)
        self.renderer.clean_active_design()
        self.render_qiskit_metal(
            self.design, **self.mini_study.render_qiskit_metal_eigenmode_kw_args
        )
        # set hfss wire bonds properties
        self.renderer.options["wb_size"] = self.mini_study.hfss_wire_bond_size
        self.renderer.options["wb_threshold"] = self.mini_study.hfss_wire_bond_threshold
        self.renderer.options["wb_offset"] = self.mini_study.hfss_wire_bond_offset

        # check for no hfss wire bonds in surface participation ratio analysis
        if self.mini_study.surface_properties:
            for component in self.mini_study.qiskit_component_names:
                if "hfss_wire_bonds" in self.design.components[component].options:
                    assert not self.design.components[component].options[
                        "hfss_wire_bonds"
                    ], f"hfss_wire_bonds in {component} must be set to False for surface participation ratio analysis."

        # render design in HFSS
        sort_ground_cutouts(self.renderer)
        self.renderer.render_design(
            selection=self.mini_study.qiskit_component_names,
            port_list=self.mini_study.port_list,
            open_pins=self.mini_study.open_pins,
        )

        # set custom air bridges (only if no interfaces are defined in mini_study)
        if not self.mini_study.surface_properties:
            draw_air_bridges(
                self.renderer.modeler,
                self.design,
                self.mini_study.qiskit_component_names,
            )

        # interfaces will be rendered if interfaces are defined in mini_study
        if self.mini_study.surface_properties:
            self._surface_rendering_for_surface_participation_ratios()

        # set fine mesh
        fine_mesh_names = self.get_fine_mesh_names()
        restrict_mesh = (
            (fine_mesh_names)
            and self.mini_study.build_fine_mesh
            and len(self.mini_study.port_list) > 0
        )

        if restrict_mesh:
            if self.mini_study.surface_properties:
                log.error("Interfaces must be empty when using fine mesh. ")
            else:
                self.renderer.modeler.mesh_length(
                    "fine_mesh",
                    fine_mesh_names,
                    MaxLength=self.mini_study.max_mesh_length_lines_to_ports,
                    RefineInside=True,
                )

        save_ansys_picture(
            self.renderer,
            self.output_path(EIGENMODE_FOLDER, f"model_{self._output_iteration()}.png"),
        )
        self._record_eigenmode_setup()

        # run eigenmode analysis
        self.setup.analyze()
        eig_results = self.eig_solver.get_frequencies()
        eig_results["Kappas (kHz)"] = (
            eig_results["Freq. (GHz)"] * 1e9 / eig_results["Quality Factor"] / 1e3
        )
        eig_results["Freq. (Hz)"] = eig_results["Freq. (GHz)"] * 1e9
        eig_results["Kappas (Hz)"] = eig_results["Kappas (kHz)"] * 1e3

        self._identify_modes(eig_results)
        self._save_passes()
        self._save_field_pictures(eig_results)
        self._update_optimized_params(eig_results)

        return eig_results

    def _identify_modes(self, eig_results: pd.DataFrame):
        """Identify the eigenmodes by their fields and add their names to the eigenmode results.

        If this fails, the modes are named in the order of their target frequencies.
        """
        self._identified_modes = None
        target_order = [mode for mode, _ in self.get_simulated_modes_sorted()]
        # The surfaces for the participation ratios unite all metal into a single object
        conductors = (
            [] if self.mini_study.surface_properties else self.renderer.assign_perfE
        )
        try:
            energy_shares = get_energy_shares(
                self.pinfo,
                conductors,
                self.mini_study.jj_setup,
                eig_results["Freq. (GHz)"],
            )
            mode_shares = get_mode_shares(
                energy_shares,
                target_order,
                self.mini_study.jj_setup,
                self.mini_study.qiskit_component_names,
            )
            self._identified_modes = assign_modes(mode_shares, target_order)
        except Exception as error:
            log.warning(
                "The eigenmodes could not be identified by their fields (%s: %s). They are named in "
                "the order of their target frequencies.",
                type(error).__name__,
                error,
            )
        else:
            log.info(
                "Share of the energy of each eigenmode in the modes\n%s",
                mode_shares.round(3).to_string(),
            )

        mode_idx = self._get_mode_idx_map()
        eig_results["Mode"] = sorted(mode_idx, key=lambda mode: mode_idx[mode])
        if list(eig_results["Mode"]) != target_order:
            log.info(
                "The eigenmodes have another order in frequency than their targets: %s",
                ", ".join(eig_results["Mode"]),
            )

    def run_epr(self):
        """Run EPR, requires design with junctions."""

        if self.jj_setups_to_include_in_epr:
            self.eig_solver.setup.junctions = self.jj_setups_to_include_in_epr

            if not self.no_junctions:
                self.eprd = epr.DistributedAnalysis(self.pinfo)
                self.eig_solver.clear_data()
                self.eig_solver.get_stored_energy(self.no_junctions)
                self.eprd.do_EPR_analysis()
                self.epra = epr.QuantumAnalysis(self.eprd.data_filename)
                self.epra.analyze_all_variations(
                    cos_trunc=self.mini_study.cos_trunc,
                    fock_trunc=self.mini_study.fock_trunc,
                )
                if self.plot_settings is not None:
                    self.epra.plot_hamiltonian_results()
                freqs = self.epra.get_frequencies(numeric=True)
                chis = self.epra.get_chis(numeric=True)
                participation_ratio = (
                    self.epra.get_participations()
                )  # normalized by default

                # Strip tiny imaginary parts from numerical diagonalization (should be real for Hermitian H)
                freqs = freqs.apply(
                    lambda x: x.apply(lambda y: y.real if isinstance(y, complex) else y)
                )
                chis = chis.apply(
                    lambda x: x.apply(lambda y: y.real if isinstance(y, complex) else y)
                )

                self._update_optimized_params_epr(freqs, chis, participation_ratio)

            self.eig_solver.setup.junctions = self.mini_study.jj_setup

            return chis, participation_ratio

    def _surface_rendering_for_surface_participation_ratios(self):
        """Render surfaces for surface participation ratio analysis.
        This function creates groups for different surfaces based on the interfaces defined in the mini_study.
        It handles the creation of groups for substrate-air, metal-substrate, metal-air, and underside surfaces.
        It also assigns materials to the metal-air group based on the sheet material defined in the mini_study.
        It also assigns interface properties using InterfaceProperties dataclass to pinfo for the Qanalysis.
        """

        metal = self._geom.get_objects_in_group("Perfect E") or []
        self._geom.ungroup(
            ["substrate_air", "metal_substrate", "underside_air", "metal_air"]
        )

        # Filter out JJ_rect_Lj objects once
        filtered_metal = [obj for obj in metal if not obj.startswith("JJ_rect_Lj")]

        # substrate-air
        self._geom.section("main", "XY")
        cloned_polygon_names = []
        for obj in filtered_metal:
            cloned_polygon_names.append(self._geom.clone(obj, obj + "1"))
            self._geom.subtract("main_Section1", cloned_polygon_names[-1], False)
        self._geom.subtract("main_Section1", filtered_metal, True)
        self._geom.create_group("main_Section1", group_name="substrate_air")

        # metal-substrate
        cloned_polygon_name = []
        for obj in filtered_metal:
            cloned_polygon_name.append(self._geom.clone(obj, obj + "2"))
        self._geom.unite(cloned_polygon_name, False)
        self._geom.create_group(cloned_polygon_name, group_name="metal_substrate")

        # metal-air
        cloned_polygon_name = []
        for obj in filtered_metal:
            cloned_polygon_name.append(obj)
        metal_air = self._geom.unite(cloned_polygon_name, False)
        metal_air = self._geom.thicken_sheet(
            metal_air,
            self.mini_study.surface_properties.sheet_thickness,
            both_sides=True,
        )
        metal_air = self._geom.move(
            metal_air, [0, 0, self.mini_study.surface_properties.sheet_thickness / 2]
        )
        self._geom.create_group(cloned_polygon_name, group_name="metal_air")
        objects = self._geom.get_objects_in_group("metal_air") or []
        if objects:
            metal_air = self._geom.assign_material(
                objects, self.mini_study.surface_properties.sheet_material
            )

        # underside surface
        self._geom.section("main", "XY")
        self._geom.move(
            "main_Section2", [0, 0, self.design._chips["main"]["size"]["size_z"]]
        )
        self._geom.create_group(["main_Section2"], group_name="underside_air")

        # Assign interface properties using InterfaceProperties dataclass
        if self.mini_study.surface_properties.interfaces:
            self.pinfo.dissipative["dielectric_surfaces"] = {}
            for interface_name in self.mini_study.surface_properties.interfaces.keys():
                interface_props = getattr(
                    self.mini_study.surface_properties.interfaces, interface_name
                )
                for obj_name in self._geom.get_objects_in_group(interface_name) or []:
                    self.pinfo.dissipative["dielectric_surfaces"][obj_name] = asdict(
                        interface_props
                    )

    def get_simulated_modes_sorted(self):
        """Get simulated modes sorted on value.

        Returns:
            List[tuple]: list of modes sorted on freq_value
        """
        simulated_modes = self.mini_study.modes
        simulated_mode_freq_value = [
            (mode, self.system_target_params[param(mode, FREQ)])
            for mode in simulated_modes
        ]
        simulated_modes_sorted_on_freq_value = sorted(
            simulated_mode_freq_value, key=lambda x: x[1]
        )
        return simulated_modes_sorted_on_freq_value

    def _update_optimized_params(self, eig_result: pd.DataFrame):

        for mode, idx in self._get_mode_idx_map().items():
            freq = eig_result["Freq. (Hz)"].iloc[idx]
            decay = eig_result["Kappas (Hz)"].iloc[idx]

            self.system_optimized_params[param(mode, FREQ)] = freq
            if param(mode, KAPPA) in self.system_target_params:
                self.system_optimized_params[param(mode, KAPPA)] = decay

    def _get_mode_idx_map(self):
        """Get mode index map.

        Returns:
            dict: object {mode: idx}
        """
        if self._identified_modes is not None:
            return self._identified_modes
        all_modes = self.get_simulated_modes_sorted()
        mode_idx = {}
        for idx_i, (mode, _) in enumerate(all_modes):
            mode_idx[mode] = idx_i
        return mode_idx

    def _update_optimized_params_epr(
        self,
        freq_ND_results: pd.DataFrame,
        epr_result: pd.DataFrame,
        participation_ratio: pd.DataFrame,
    ):

        MHz = 1e6
        mode_idx = self._get_mode_idx_map()
        log.info("freq_ND_results%s", dict_log_format(freq_ND_results.to_dict()))
        freq_column = 0

        for mode, _ in mode_idx.items():
            self.system_optimized_params[param(mode, FREQ)] = (
                freq_ND_results.iloc[mode_idx[mode]].iloc[freq_column] * MHz
            )

        for mode_i in self.mini_study.modes:
            for mode_j in self.mini_study.modes:
                self.system_optimized_params[param_nonlin(mode_i, mode_j)] = (
                    epr_result.iloc[:, mode_idx[mode_i]].iloc[mode_idx[mode_j]] * MHz
                )

        for mode in self.mini_study.modes:
            for jj_idx, junction in enumerate(self.jj_setups_to_include_in_epr):
                self.system_optimized_params[
                    param_participation_ratio(mode, junction)
                ] = participation_ratio.iloc[mode_idx[mode], jj_idx]

        self._warn_if_modes_have_swapped()

    def _warn_if_modes_have_swapped(self):
        """Warn if a junction participates most in another mode than its own.

        This means that the modes are mixed, or that they could not be identified by their fields
        and have another order in frequency than their targets. Junctions which do not belong to a
        simulated mode according to their Lj_variable are not checked.
        """
        for junction, setup in self.jj_setups_to_include_in_epr.items():
            participations = {
                mode: self.system_optimized_params[
                    param_participation_ratio(mode, junction)
                ]
                for mode in self.mini_study.modes
            }
            strongest = max(participations, key=lambda mode: participations[mode])
            for mode in self.mini_study.modes:
                if setup.get("Lj_variable") != design_var_lj(mode) or mode == strongest:
                    continue
                log.warning(
                    "The junction of %s participates more in the mode named %s (%.2f) than in %s "
                    "(%.2f). The frequencies, kappas and nonlinearities of these modes are probably "
                    "mixed up.",
                    mode,
                    strongest,
                    participations[strongest],
                    mode,
                    participations[mode],
                )

    def _update_optimized_params_capacitance_simulation(
        self,
        capacitance_matrix: pd.DataFrame,
        capacitance_study: CapacitanceMatrixStudy,
    ):
        capacitance_names_all_targets = [
            target.involved_modes
            for target in self.opt_targets
            if target.target_param_type == CAPACITANCE
        ]

        for capacitance_names in capacitance_names_all_targets:
            try:
                self.system_optimized_params[param_capacitance(*capacitance_names)] = (
                    capacitance_matrix.loc[capacitance_names[0], capacitance_names[1]]
                )
            except KeyError:
                log.warning(
                    "Warning: capacitance %s not found in capacitance matrix with names %s",
                    capacitance_names,
                    capacitance_matrix.columns,
                )

        # Check if this is a ModeDecayStudy and update the appropriate parameter
        if isinstance(capacitance_study, ModeDecayStudy):
            param_type = capacitance_study.get_decay_parameter_type()
            log.info(f"Computing {param_type} from decay study.")
            if param_type == KAPPA:
                log.warning(
                    "Parameter KAPPA from capacitance matrix simulation will overwrite eigenmode result."
                )
            param_value = capacitance_study.get_decay_parameter_value()
            log.info(f"Computed {param_type} value: {param_value}")
            self.system_optimized_params[param(capacitance_study.mode, param_type)] = (
                param_value
            )

    def _get_eigenmode_result(self, mode: Mode) -> pd.Series:
        """Get the eigenmode result of a mode."""
        # Eigenmode results are ordered by frequency
        return self.eig_result.iloc[self._get_mode_idx_map()[mode]]

    def _run_scattering_study(
        self,
        mode: Mode,
        scattering_study: ScatteringParametersStudy,
        number: int = 1,
    ):
        """Run a scattering study around the eigenmode frequency of the mode;
        ``number`` is its place in the MiniStudy's scattering studies (from 1),
        and its output folder ``scattering/<number>/``.

        Returns:
            tuple: Kappa in Hz and the simulated S-parameters. Kappa is None if no resonance
            could be fitted in the S-parameters.
        """
        eig_freq = self._get_eigenmode_result(mode)["Freq. (GHz)"]

        # Render as for the eigenmode simulation whose mesh is linked, unless the study overrides
        # it, since a capacitance study may have rendered the design differently in between.
        scattering_study.set_render_qiskit_metal(
            partial(
                self.render_qiskit_metal,
                **self.mini_study.render_qiskit_metal_eigenmode_kw_args,
            )
        )
        iteration = self._output_iteration()
        folder = (SCATTERING_FOLDER, str(number))
        passes = self.output_path(*folder, f"passes_{iteration}.svg")
        picture = self.output_path(*folder, f"model_{iteration}.png")
        self._note(folder, f"iteration {iteration}: started")
        # The output arguments only with an output folder: a study class
        # of the user's that overrides the method without them still runs.
        outputs: Dict[str, Any] = (
            {
                "passes_plot": passes,
                "picture": picture,
                "passes_title": f"HFSS driven-modal solve, scattering study "
                f"{number} ({mode}), iteration {iteration}",
            }
            if passes or picture
            else {}
        )
        simulate = scattering_study.simulate_scattering_parameters
        Sij = simulate(
            design=self.design,
            eigenmode_setup=self.setup,
            hfss_design_name=self.mini_study.design_name + "_scattering",
            center_frequency=eig_freq,
            **_accepted(simulate, outputs),
        )
        study_outputs.note_missing(
            [picture, passes, passes and passes[: -len(".svg")] + ".json"], iteration
        )
        eigenmode_picture = self.output_path(EIGENMODE_FOLDER, f"model_{iteration}.png")
        if study_outputs.same_file(picture, eigenmode_picture):
            self._note(
                folder,
                f"iteration {iteration}: model_{iteration}.png is the same picture "
                "as the eigenmode's: the same components, ports and buffers, "
                "seen from above (the driven-modal design is a design of its own)",
            )
        fit_result = scattering_study.fit_resonator(
            scattering_study.port_list, eig_freq
        )
        self._save_scattering_result(
            number, mode, scattering_study, eig_freq, fit_result
        )
        previous_kappa = self.system_optimized_params[param(mode, KAPPA)]
        if fit_result is None:
            kappa = None
            log.warning(
                "No resonance could be fitted in the scattering study for %s. "
                "Keeping kappa = %s Hz from the previous simulations of this iteration. If the "
                "resonance is outside the sweep, use more eigenmode passes or a larger bandwidth.",
                mode,
                previous_kappa,
            )
        else:
            kappa = fit_result["fr"] * 1e9 / fit_result["Ql"]
            log.info("Scattering study for %s yields kappa = %s Hz", mode, kappa)
            if (
                kappa > MAX_KAPPA_RATIO * previous_kappa
                or previous_kappa > MAX_KAPPA_RATIO * kappa
            ):
                log.warning(
                    "The scattering study for %s yields kappa = %.3g Hz with a resonance at "
                    "%.4f GHz, but the previous simulations of this iteration gave %.3g Hz. The "
                    "fitted resonance may belong to another mode in the sweep.",
                    mode,
                    kappa,
                    fit_result["fr"],
                    previous_kappa,
                )

        return kappa, Sij

    def optimize_target(
        self,
        updated_design_vars_input: dict,
        system_optimized_params: dict,
        save_figures: bool = False,
    ):
        """Run full optimization iteration to adjust design variables toward target parameters.

        Performs these steps in sequence:

        1. Updates design variables and system parameters
        2. Runs eigenmode simulation to extract frequencies and decay rates
        3. Performs energy participation ratio (EPR) analysis for nonlinearities
        4. Executes capacitance matrix studies if configured
        5. Executes scattering parameter studies if configured
        6. Saves results and generates visualization plots

        Args:
            updated_design_vars_input (dict): Manual design variable overrides
            system_optimized_params (dict): Manual system parameter overrides
            save_figures (bool): If True, save the progress figures and, for each iteration, the
                figures of the scattering studies as png files. Needs plot_settings.

        Note:
            The eigenmodes are identified by the share of their energy in the junctions and the
            conductors of each mode. A mode owns the component ``name_mode(mode)`` and the junctions
            of ``junction_setup(mode)``. Modes which have neither of them are named in the order of
            their target frequencies.
        """
        done = len(self.optimization_results)
        self._started_folders = []
        try:
            self._optimize_target(
                updated_design_vars_input, system_optimized_params, save_figures
            )
        except BaseException as error:
            if len(self.optimization_results) == done:
                try:
                    self._note_abandoned(error)
                except Exception as noting:  # pylint: disable=broad-exception-caught
                    # The note is not the error: the simulation's is raised.
                    log.warning("The abandoned iteration was not noted: %s", noting)
            raise

    def _note_abandoned(self, error: BaseException):
        """In ``notes.txt`` of each simulation the failed iteration started:
        that it is abandoned, in no results (a retry numbers its files anew),
        even a simulation that it finished."""
        line = (
            f"iteration {self._output_iteration()}: abandoned, not in the results "
            f"({type(error).__name__}: {error})"
        )
        for folder in self._started_folders or []:
            self._note(folder, line)

    def _optimize_target(
        self,
        updated_design_vars_input: dict,
        system_optimized_params: dict,
        save_figures: bool = False,
    ):
        """One iteration (``optimize_target``)."""
        if not system_optimized_params == {}:
            self.is_system_optimized_params_initialized = True
        self.update_var(updated_design_vars_input, system_optimized_params)

        if not self.is_system_optimized_params_initialized:
            # bootstrap with initial design variables if no system_optimized_params exist
            updated_design_vars = deepcopy(self.design.variables)
            minimization_results: list[dict] = []
        else:
            try:
                updated_design_vars, minimization_results = (
                    self.anmod_optimizer.calculate_target_design_var(
                        self.system_optimized_params, self.design.variables
                    )
                )
            except Exception as e:
                if not self.is_part_of_partitioned_optimization:
                    raise e
                print(
                    "Design variable update failed, but is expected for a partitioned optimization until all parameters have been simulated."
                )
                updated_design_vars = deepcopy(self.design.variables)
                minimization_results = []
        log.info("Updated_design_vars%s", dict_log_format(updated_design_vars))
        self.update_var(updated_design_vars, {})

        iteration_result: Dict[str, Any] = {}
        simulate_eigenmodes = (
            self.mini_study is not None
            and len(self.mini_study.modes) > 0
            and not self.mini_study.run_capacitance_studies_only
        )
        if self.output_folder:
            # A new number for each call, also a second call for the same
            # iteration after the first failed: its files stay.
            (self._output_numbers or {}).pop(len(self.optimization_results), None)
            iteration_result["output_iteration"] = self._output_iteration()
            self._describe_outputs(simulate_eigenmodes)
        if simulate_eigenmodes:
            # Eigenmode analysis for frequencies
            self._note(
                (EIGENMODE_FOLDER,), f"iteration {self._output_iteration()}: started"
            )
            self.eig_result = self.run_eigenmodes()
            iteration_result["eig_results"] = deepcopy(self.eig_result)
            log.info("Eigenmode simulation results\n%s", self.eig_result.to_string())
            # Kept if neither a capacitance nor a scattering study gives a kappa
            for scattering_study in self.mini_study.scattering_parameters_studies:
                mode = scattering_study.component_of_interest
                assert mode is not None  # ensured by MiniStudy
                self.system_optimized_params[param(mode, KAPPA)] = (
                    self._get_eigenmode_result(mode)["Kappas (Hz)"]
                )

            # EPR analysis for nonlinearities
            self.cross_kerrs = self.run_epr()

            iteration_result["cross_kerrs"] = deepcopy(self.cross_kerrs)

            # Surface participation ratio
            if self.mini_study.surface_properties:
                self.surface_p_ratio = self.get_surface_p_ratio()
            else:
                self.surface_p_ratio = None
            self._save_eigenmode_tables()

        if self.mini_study.capacitance_matrix_studies is not None:
            iteration_result["capacitance_matrix"] = []
            for number, capacitance_study in enumerate(
                self.mini_study.capacitance_matrix_studies, 1
            ):
                capacitance_study.set_render_qiskit_metal(self.render_qiskit_metal)
                log.info("Simulating capacitance matrix study.")
                self._note(
                    (CAPACITANCE_FOLDER, str(number)),
                    f"iteration {self._output_iteration()}: started",
                )
                picture = self.output_path(
                    CAPACITANCE_FOLDER,
                    str(number),
                    f"model_{self._output_iteration()}.png",
                )
                simulate = capacitance_study.simulate_capacitance_matrix
                capacitance_matrix = simulate(
                    self.design, **_accepted(simulate, {"picture": picture})
                )
                log.info("CAPACITANCE MATRIX\n%s", capacitance_matrix.to_string())
                self._update_optimized_params_capacitance_simulation(
                    capacitance_matrix, capacitance_study
                )
                self._save_capacitance_outputs(
                    number, capacitance_matrix, capacitance_study
                )

                iteration_result["capacitance_matrix"].append(
                    deepcopy(capacitance_matrix)
                )

        iteration_result["scattering_parameters_kappa"] = []
        iteration_result["scattering_parameters_Sij"] = []
        if self.mini_study.scattering_parameters_studies and not simulate_eigenmodes:
            log.warning(
                "Scattering studies are skipped, since they need the eigenmode simulation."
            )
            for number in range(
                1, len(self.mini_study.scattering_parameters_studies) + 1
            ):
                self._note(
                    (SCATTERING_FOLDER, str(number)),
                    f"iteration {self._output_iteration()}: skipped, it needs the "
                    "eigenmode solve",
                )
        elif self.mini_study.scattering_parameters_studies:
            for number, scattering_study in enumerate(
                self.mini_study.scattering_parameters_studies, 1
            ):
                mode = scattering_study.component_of_interest
                assert mode is not None  # ensured by MiniStudy
                kappa, Sij = self._run_scattering_study(mode, scattering_study, number)
                # None if no resonance was fitted, then the earlier kappa is kept
                if kappa is not None:
                    before = self.system_optimized_params.get(param(mode, KAPPA))
                    log.info(
                        "Kappa of %s: the scattering fit's %.4g Hz replaces %s",
                        mode,
                        kappa,
                        f"{before:.4g} Hz" if isinstance(before, float) else before,
                    )
                    self.system_optimized_params[param(mode, KAPPA)] = kappa
                iteration_result["scattering_parameters_kappa"].append(
                    (param(mode, KAPPA), kappa)
                )
                iteration_result["scattering_parameters_Sij"].append((mode, Sij))
            self._activate_eigenmode_design()

        iteration_result["design_variables"] = dict(deepcopy(self.design.variables))
        iteration_result["system_optimized_params"] = deepcopy(
            self.system_optimized_params
        )
        iteration_result["minimization_results"] = minimization_results

        self.optimization_results.append(iteration_result)
        self.is_system_optimized_params_initialized = True
        simulation_result = SimulationResults(
            optimization_results=self.optimization_results,
            system_target_params=self.system_target_params,
            plot_settings=self.plot_settings,
            design_analysis_version=self.design_analysis_version,
        )
        save_optimization_results(
            simulation_result, updated_design_vars, self.save_path
        )

        if self.update_design_variables is True:
            self.overwrite_parameters()

        if self.plot_settings is not None:
            plot_progress(
                [self.optimization_results],
                self.system_target_params,
                self.plot_settings,
                save_figures=save_figures,
                save_path=self.save_path,
            )

        # After plot_progress, which closes all open figures
        if simulate_eigenmodes and self.plot_settings is not None:
            prefix = self.save_path or time.strftime("%Y%m%d-%H%M%S")
            iteration = len(self.optimization_results)
            for scattering_study in self.mini_study.scattering_parameters_studies:
                mode = scattering_study.component_of_interest
                file_name = f"{prefix}_scattering_plot_{mode}_{iteration}.png"
                scattering_study.plot(
                    title=f"Scattering study for {mode}, iteration {iteration}",
                    file_name=file_name if save_figures else None,
                )

    def overwrite_parameters(self):
        """Overwirte the original design_variables.json file with new values."""
        if self.save_path is None:
            raise ValueError("A path must be specified to fetch results.")

        with open(self.save_path + "_design_variables.json") as in_file:
            updated_design_vars = json.load(in_file)

        # Write back to the file create_chip_base actually loaded (stashed on
        # the design object) rather than a hardcoded "design_variables.json",
        # so projects with a differently named variables file (e.g.
        # design_variables_config1.json) are updated correctly.
        design_variables_file = getattr(
            self.design, "_qdo_design_variables_file", "design_variables.json"
        )

        with open(design_variables_file) as in_file:
            rewrite_parameters = json.load(in_file)

        for key, item in updated_design_vars.items():
            if key in rewrite_parameters:
                rewrite_parameters[key] = item

        with open(design_variables_file, "w") as outfile:
            json.dump(rewrite_parameters, outfile, indent=4)

        log.info("Overwritten parameters%s", dict_log_format(updated_design_vars))

    def get_cross_kerr_matrix(self, iteration: int = -1) -> Optional[pd.DataFrame]:
        """Get cross kerr matrix from EPR analysis.

        Args:
            iteration (int): simulation iteration number defaults to the most recent iteration

        Returns:
            pd.DataFrame: cross kerr matrix
        """
        if "cross_kerrs" in self.optimization_results[iteration]:
            return self.optimization_results[iteration]["cross_kerrs"]
        log.warning("No cross kerr matrix in optimization results.")
        return None

    def get_eigenmode_results(self, iteration: int = -1) -> Optional[pd.DataFrame]:
        """Get eigenmode results.

        Args:
            iteration (int): simulation iteration number defaults to the most recent iteration

        Returns:
            pd.DataFrame: eigenmode results
        """
        if "eig_results" in self.optimization_results[iteration]:
            return self.optimization_results[iteration]["eig_results"]
        log.warning("No eigenmode matrix in optimization results.")
        return None

    def get_capacitance_matrix(
        self, capacitance_study_number: int, iteration: int = -1
    ) -> Optional[pd.DataFrame]:
        """Get capacitance matrix from stati simulation.

        Args:
            capacitance_study_number (int): which of the capacitance studies in the MiniStudy to retrive the matrix from (1 being the first)
            iteration (int): simulation iteration number defaults to the most recent iteration

        Returns:
            List[pd.DataFrame]: capacitance matrix
        """
        if "capacitance_matrix" in self.optimization_results[iteration]:
            capacitance_matrices = self.optimization_results[iteration][
                "capacitance_matrix"
            ]
            if 0 <= capacitance_study_number - 1 < len(capacitance_matrices):
                return capacitance_matrices[capacitance_study_number - 1]

        return None

    def _iteration(self) -> int:
        """The number of the iteration being simulated (1 for the first)."""
        return len(self.optimization_results) + 1

    def _output_iteration(self) -> int:
        """The number the output files of the iteration being simulated carry:
        its number, or past every file already in the output folder. Another
        DesignAnalysis may have written there for the same study (a project
        may build a new one after Ansys dropped), counting from 1 too: its
        files are kept, not overwritten. Fixed at an iteration's first file."""
        done = len(self.optimization_results)
        if self._output_numbers is None:
            self._output_numbers = {}
        if done not in self._output_numbers:
            self._output_numbers[done] = max(
                done + 1, study_outputs.highest_number(self.output_folder) + 1
            )
        return self._output_numbers[done]

    def _shared_folder(self, made: list, mini_study) -> str:
        """The output folder in ``output_folder_default`` of an analysis of
        ``mini_study``, after the DesignAnalyses ``made`` there before: the
        folder itself for the first MiniStudy and one rebuilt alike (the
        same modes, components and chained studies), ``ministudy_<k>/``
        for the k-th other one, so two MiniStudies never mix."""
        mine = _ministudy_kind(mini_study)
        base = self.output_folder or ""
        folders: list = []
        for other in made:
            if other.output_folder not in folders:
                folders.append(other.output_folder)
            if _ministudy_kind(other.mini_study) == mine:
                return other.output_folder
        if not folders:
            return base
        return os.path.join(base, f"ministudy_{len(folders) + 1}")

    def _note(self, folder: tuple, line: str):
        """With an output folder: ``line`` in the ``notes.txt`` of the
        simulation's ``folder`` (``("capacitance", "2")``)."""
        if self.output_folder:
            study_outputs.note(os.path.join(self.output_folder, *folder), line)
            if line.endswith(": started") and self._started_folders is not None:
                self._started_folders.append(folder)

    def _describe_outputs(self, simulate_eigenmodes: bool):
        """``study.yaml`` in the folder of each simulation the MiniStudy
        lists, also of one it does not run, saying why (see
        ``study_outputs``), with the settings the study began with. Called
        each iteration: a setting changed since (``update_nbr_passes``, say,
        or by this or an earlier DesignAnalysis) is noted in ``notes.txt``
        for each iteration it is solved with."""
        study = self.mini_study
        iteration = self._output_iteration()
        folder = self.output_folder or ""
        if study.modes:
            study_outputs.write_study(
                os.path.join(folder, EIGENMODE_FOLDER),
                "eigenmode",
                study,
                why_not=(
                    "" if simulate_eigenmodes else "run_capacitance_studies_only is set"
                ),
                iteration=iteration,
                # The chained studies have folders of their own.
                skip=("capacitance_matrix_studies", "scattering_parameters_studies"),
                chained={
                    kind: [f"{kind}/{k}" for k in range(1, len(studies or []) + 1)]
                    for kind, studies in (
                        (CAPACITANCE_FOLDER, study.capacitance_matrix_studies),
                        (SCATTERING_FOLDER, study.scattering_parameters_studies),
                    )
                    if studies
                },
                also={
                    **self._fine_mesh_record(),
                    "tables": {
                        "chi_MHz_<n>.csv": "pyEPR's cross-Kerr chi between two "
                        "modes, MHz; on the diagonal each mode's anharmonicity "
                        "(self-Kerr)",
                    },
                },
            )
        for number, chained in enumerate(study.capacitance_matrix_studies or [], 1):
            study_outputs.write_study(
                os.path.join(folder, CAPACITANCE_FOLDER, str(number)),
                "capacitance",
                chained,
                number,
                iteration=iteration,
                rendered_with=getattr(chained, "render_qiskit_metal_kwargs", None)
                or {},
            )
        for number, chained in enumerate(study.scattering_parameters_studies or [], 1):
            study_outputs.write_study(
                os.path.join(folder, SCATTERING_FOLDER, str(number)),
                "scattering",
                chained,
                number,
                why_not=(
                    ""
                    if simulate_eigenmodes
                    else "it needs the eigenmode solve, which this MiniStudy skips"
                ),
                iteration=iteration,
                # As ``_run_scattering_study`` renders it.
                rendered_with={
                    **(
                        getattr(study, "render_qiskit_metal_eigenmode_kw_args", None)
                        or {}
                    ),
                    **(getattr(chained, "render_qiskit_metal_kwargs", None) or {}),
                },
            )

    def _record_eigenmode_setup(self):
        """The eigenmode setup as Ansys has it just before the solve, read
        back: in study.log (qiskit-metal logs only its default) and, with an
        output folder, ``eigenmode/solver_setup_<n>.json``. Each value QDO
        set from the MiniStudy is checked against it: one Ansys does not
        hold is a warning, and a line in ``notes.txt``."""
        setup = {}
        for name in (
            "n_modes",
            "passes",
            "delta_f",
            "pct_refinement",
            "min_freq",
            "basis_order",
        ):
            try:
                setup[name] = _setup_number(getattr(self.setup, name), name)
            except Exception:  # noqa: BLE001 -- not the simulation
                continue
        log.info("Eigenmode setup solved with (read back from Ansys): %s", setup)
        fed = {
            "n_modes": len(self.mini_study.modes),
            "passes": self.mini_study.nbr_passes,
            "delta_f": self.mini_study.delta_f,
        }
        differs = _setup_differences(setup, fed)
        for line in differs:
            log.warning("The eigenmode setup in Ansys is not as set: %s", line)
            self._note(
                (EIGENMODE_FOLDER,),
                f"iteration {self._output_iteration()}: Ansys's setup is not as "
                f"set: {line}",
            )
        if self.output_folder:
            study_outputs.write_json(
                self.output_path(
                    EIGENMODE_FOLDER, f"solver_setup_{self._output_iteration()}.json"
                ),
                {
                    "about": "the HFSS eigenmode setup read back from Ansys just "
                    "before the solve; delta_f and pct_refinement in %, min_freq "
                    "in GHz (as Ansys wrote it when it is not a number)",
                    **{
                        k: v
                        for k, v in setup.items()
                        if isinstance(v, (int, float, str))
                    },
                    "set_by_qdo": fed,
                    "not_as_set": differs,
                },
            )

    def _fine_mesh_record(self) -> dict:
        """The eigenmode model's fine mesh for its ``study.yaml``: the
        objects meshed finer (``get_fine_mesh_names``, from the components
        or the ``meshing_map``) and how fine -- when ``build_fine_mesh``
        meshes them, as ``run_eigenmodes`` does."""
        study = self.mini_study
        if not (
            getattr(study, "build_fine_mesh", False)
            and getattr(study, "port_list", None)
        ) or getattr(study, "surface_properties", None):
            return {}
        try:
            names = self.get_fine_mesh_names()
        except Exception as error:  # noqa: BLE001 -- not the simulation
            return {"fine_mesh": f"not known: {type(error).__name__}: {error}"}
        if not names:
            return {}
        return {
            "fine_mesh": {
                "objects": list(names),
                "max_length": getattr(study, "max_mesh_length_lines_to_ports", None),
            }
        }

    def _save_eigenmode_tables(self):
        """With an output folder: the eigenmode solve's numbers beside its
        pictures, the modes by name: ``eigenmode/results_<n>.csv`` (each
        mode's frequency, quality factor and kappa), the EPR's
        ``chi_MHz_<n>.csv`` and ``participation_<n>.csv``, and
        ``surface_participation_<n>.csv``; a note for each file not saved
        or not made, then that the iteration is done."""
        if not self.output_folder:
            return
        iteration = self._output_iteration()

        def path(name):
            return self.output_path(EIGENMODE_FOLDER, f"{name}_{iteration}.csv")

        try:
            names = {
                index: str(mode) for mode, index in self._get_mode_idx_map().items()
            }
        except Exception:  # noqa: BLE001 -- the tables by eigenmode number
            names = {}

        def named(table, index=True, columns=True, by_place=True, column_names=None):
            """``table`` with the modes' names for its eigenmodes: by their
            place (pyEPR labels them ``(variation, mode)``) or, not
            ``by_place``, by their label; ``column_names`` for columns
            that are not modes (the junctions)."""

            def label(i, key):
                return names.get(i if by_place else key, key)

            try:
                table = table.copy()
                if index:
                    table.index = [label(i, k) for i, k in enumerate(table.index)]
                if column_names is not None:
                    table.columns = [
                        column_names[i] if i < len(column_names) else c
                        for i, c in enumerate(table.columns)
                    ]
                elif columns:
                    table.columns = [label(i, c) for i, c in enumerate(table.columns)]
            except Exception:  # noqa: BLE001 -- as it is
                pass
            return table

        expected = [
            self.output_path(EIGENMODE_FOLDER, f"model_{iteration}.png"),
            self.output_path(EIGENMODE_FOLDER, f"passes_{iteration}.svg"),
            self.output_path(EIGENMODE_FOLDER, f"passes_{iteration}.json"),
            path("results"),
            *self._field_paths(iteration).values(),
        ]
        try:
            # One column of mode names, first (mode identification adds a
            # "Mode" column of its own).
            # pyEPR's index is (variation, mode number): one row per
            # eigenmode, by its number, then its name.
            results = self.eig_result.drop(columns="Mode", errors="ignore")
            results = results.reset_index(drop=True).rename_axis("eigenmode")
            results.insert(0, "mode", [names.get(i, "") for i in range(len(results))])
        except Exception:  # noqa: BLE001 -- the table without the names
            results = self.eig_result
        study_outputs.write_table(path("results"), results)
        if isinstance(self.cross_kerrs, tuple) and len(self.cross_kerrs) == 2:
            study_outputs.write_table(path("chi_MHz"), named(self.cross_kerrs[0]))
            study_outputs.write_table(
                path("participation"),
                named(
                    self.cross_kerrs[1],
                    column_names=[
                        str(j)
                        for j in getattr(self, "jj_setups_to_include_in_epr", None)
                        or {}
                    ],
                ),
            )
            expected += [path("chi_MHz"), path("participation")]
        else:
            self._note(
                (EIGENMODE_FOLDER,),
                f"iteration {iteration}: no EPR analysis (no junction of jj_setup "
                f"in it), so no chi_MHz_{iteration}.csv or "
                f"participation_{iteration}.csv",
            )
        if self.surface_p_ratio:
            try:
                study_outputs.write_table(
                    path("surface_participation"),
                    named(
                        pd.DataFrame(self.surface_p_ratio).T,
                        index=False,
                        by_place=False,
                    ),
                )
            except Exception as error:  # noqa: BLE001 -- not the simulation
                log.warning("No surface participation table saved: %s", error)
            expected.append(path("surface_participation"))
        study_outputs.note_missing(expected, iteration)
        self._note((EIGENMODE_FOLDER,), f"iteration {iteration}: done")

    def _save_capacitance_outputs(self, number: int, matrix, study):
        """With an output folder: capacitance study ``number``'s matrix
        (``matrix_fF_<n>.csv``) and what it worked out from it
        (``result_<n>.json``, ``{}`` for none); a note for each file not
        saved, then that the iteration is done."""
        if not self.output_folder:
            return
        iteration = self._output_iteration()
        folder = (CAPACITANCE_FOLDER, str(number))
        files = [
            study_outputs.write_table(
                self.output_path(*folder, f"matrix_fF_{iteration}.csv"), matrix
            )
            or self.output_path(*folder, f"matrix_fF_{iteration}.csv"),
            study_outputs.write_json(
                self.output_path(*folder, f"result_{iteration}.json"),
                {
                    **study_outputs.capacitance_result(study),
                    **self._capacitance_context(study),
                },
            )
            or self.output_path(*folder, f"result_{iteration}.json"),
            self.output_path(*folder, f"model_{iteration}.png"),
            self.output_path(*folder, f"passes_{iteration}.svg"),
            self.output_path(*folder, f"passes_{iteration}.json"),
        ]
        study_outputs.note_missing(files, iteration)
        self._note(folder, f"iteration {iteration}: done")

    def _capacitance_context(self, study) -> dict:
        """What a reader of a capacitance study's ``result_<n>.json`` needs
        beside its numbers: the mode they belong to, the frequency they
        were worked out at (the study's ``mode_freq_GHz``) beside the one
        this iteration's eigenmode solve found for that mode, and the
        scattering study whose fitted kappa replaces this one."""
        out: dict = {}
        mode = getattr(study, "mode", None)
        if mode is None:
            return out
        out["mode"] = str(mode)
        used = getattr(study, "mode_freq_GHz", None)
        if isinstance(used, (int, float)):
            out["mode_freq_GHz"] = float(used)
            out["mode_freq_from"] = "the study's mode_freq_GHz"
        try:
            if self.eig_result is not None:
                simulated = float(self._get_eigenmode_result(mode)["Freq. (GHz)"])
                out["simulated_mode_freq_GHz"] = simulated
        except Exception:  # noqa: BLE001 -- no eigenmode result of it
            pass
        if "mode_freq_GHz" in out and "simulated_mode_freq_GHz" in out:
            off = out["mode_freq_GHz"] / out["simulated_mode_freq_GHz"] - 1
            if abs(off) > 0.02:
                out["note"] = (
                    f"worked out at {out['mode_freq_GHz']:.4g} GHz, "
                    f"{off:+.0%} from the {out['simulated_mode_freq_GHz']:.4g} "
                    "GHz this iteration's eigenmode solve found"
                )
        # The scattering studies run only after an eigenmode solve
        # (``optimize_target``'s ``simulate_eigenmodes``).
        scattering_runs = len(self.mini_study.modes) > 0 and not getattr(
            self.mini_study, "run_capacitance_studies_only", False
        )
        if _decay_type(study) == KAPPA:
            for number, scattering in enumerate(
                (
                    (self.mini_study.scattering_parameters_studies or [])
                    if scattering_runs
                    else []
                ),
                1,
            ):
                if scattering.component_of_interest == mode:
                    out["replaced_by"] = f"scattering/{number}"
                    out["used"] = (
                        f"no, if scattering/{number} fits a resonance: its "
                        "kappa replaces this one (its result_<n>.json says)"
                    )
                    break
            else:
                # A later capacitance study of the same mode's kappa
                # overwrites this one (_update_optimized_params_capacitance_simulation).
                studies = list(self.mini_study.capacitance_matrix_studies or [])
                later = [
                    number
                    for number, other in enumerate(studies, 1)
                    if number
                    > next((k for k, s in enumerate(studies, 1) if s is study), 0)
                    and getattr(other, "mode", None) == mode
                    and _decay_type(other) == KAPPA
                ]
                if later:
                    out["replaced_by"] = f"capacitance/{later[-1]}"
                    out["used"] = (
                        f"no: capacitance/{later[-1]} works out this mode's "
                        "kappa after this one, and its kappa is the one kept"
                    )
                else:
                    out["used"] = "yes: the iteration's kappa of this mode"
        return out

    def _save_scattering_result(self, number, mode, study, center_ghz, fit):
        """With an output folder: scattering study ``number``'s
        ``result_<n>.json``: its sweep, and QDO's fit of it -- the kappa the
        iteration takes from it, or why none (the S curve the orchestrator
        draws re-fits it, to draw the fitted curve); then that the
        iteration is done."""
        if not self.output_folder:
            return
        iteration = self._output_iteration()
        folder = (SCATTERING_FOLDER, str(number))
        bandwidth = getattr(study, "bandwidth", None)
        points = getattr(study, "counts", None)
        data = {
            "mode": str(mode),
            "center_frequency_GHz": center_ghz,
            "center_from": "this iteration's eigenmode frequency of the mode",
            "bandwidth_GHz": bandwidth,
            "points": points,
        }
        step_kHz = None
        if (
            isinstance(bandwidth, (int, float))
            and isinstance(points, int)
            and points > 1
        ):
            step_kHz = bandwidth * 1e6 / (points - 1)
            data["step_kHz"] = step_kHz
        data["solver_setup"] = getattr(study, "_solver_setup", None)
        if fit is None:
            data["fit"] = None
            data["kappa_Hz"] = None
            data["why_no_kappa"] = (
                "no resonance fitted (see study.log); the iteration keeps the "
                "kappa of its earlier simulations"
            )
        else:
            data["fit"] = {
                k: v
                for k, v in fit.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            }
            data["kappa_Hz"] = fit["fr"] * 1e9 / fit["Ql"]
            if step_kHz is not None and step_kHz > data["kappa_Hz"] / 1e3 / 3:
                data["warning"] = (
                    f"the sweep's step, {step_kHz:.3g} kHz, is more than a third "
                    f"of the fitted linewidth, {data['kappa_Hz'] / 1e3:.3g} kHz: "
                    "few points lie in the resonance; more points or a narrower "
                    "bandwidth fit it better"
                )
                self._note(folder, f"iteration {iteration}: {data['warning']}")
        path = self.output_path(*folder, f"result_{iteration}.json")
        study_outputs.write_json(path, data)
        study_outputs.note_missing([path], iteration)
        self._note(folder, f"iteration {iteration}: done")

    def _save_passes(self):
        """With an output folder: how the eigenmode solve converged, pass
        by pass, ``eigenmode/passes_<iteration>.svg``."""
        iteration = self._output_iteration()
        save_passes(
            lambda: eigenmode_passes(
                self.setup, self._get_mode_idx_map(), self.mini_study.delta_f
            ),
            self.output_path(EIGENMODE_FOLDER, f"passes_{iteration}.svg"),
            f"HFSS eigenmode solve, iteration {iteration}",
        )

    def _field_paths(self, iteration: int) -> Dict[str, Optional[str]]:
        """Each mode's field picture, ``eigenmode/<mode>_field_<iteration>.png``
        ({} when the modes are not known)."""
        try:
            modes = self._get_mode_idx_map()
        except Exception:  # noqa: BLE001 -- no modes, no pictures
            return {}
        return {
            mode: self.output_path(
                EIGENMODE_FOLDER,
                f"{study_outputs.file_name(mode)}_field_{iteration}.png",
            )
            for mode in modes
        }

    def _save_field_pictures(self, eig_results=None):
        """With an output folder: each simulated mode's electric field,
        ``eigenmode/<mode>_field_<iteration>.png``, labelled with its mode,
        eigenmode number and frequency."""
        if not self.output_folder:
            return
        paths = self._field_paths(self._output_iteration())
        try:
            setup_name, modes = self.setup.name, self._get_mode_idx_map()
        except Exception as error:  # noqa: BLE001 -- a picture is not the study
            log.warning("No field pictures saved: %s", error)
            return
        labels = {}
        for mode, index in modes.items():
            label = f"{mode}: |E| of eigenmode {int(index) + 1}"
            try:
                freq = float(eig_results["Freq. (GHz)"].iloc[int(index)])
                label += f", {freq:.4f} GHz"
            except Exception:  # noqa: BLE001 -- the label without it
                pass
            labels[mode] = label + f", iteration {self._output_iteration()}"
        save_field_pictures(self.renderer, setup_name, modes, paths.get, labels)

    def output_path(self, *parts: str) -> Optional[str]:
        """Where the file ``parts`` (under the output folder, e.g.
        ``"eigenmode", "model_1.png"``) goes, its folder made; None without
        an output folder, or when the folder cannot be made (a file not kept
        must not fail the simulation)."""
        if not self.output_folder:
            return None
        path = os.path.join(self.output_folder, *parts)
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
        except OSError as error:
            log.warning("No folder for %s: %s", path, error)
            return None
        return path

    def screenshot(self, gui, run=None):
        """Take and save a screenshot of the current qiskit-metal design.

        Useful for tracking how the geometry is updated during optimization.
        """
        if self.save_path is None:
            raise ValueError("A path must be specified to save screenshot.")
        name = self.save_path + f"_{run+1}" if run is not None else self.save_path
        try:
            gui.autoscale()
            gui.screenshot(name=name, display=False)
        except Exception as error:
            log.warning("Failed to save screenshot to %s: %s", name, error)

    def _get_dielectric_p_ratio(self):
        """Get dielectric participation ratio taking into account the dielectric loss tangent."""

        p_dielectric = {}
        for mode in range(int(self.pinfo.setup.n_modes)):
            self.eprd.set_mode(mode)
            with io.StringIO() as buf, redirect_stdout(buf):
                q_dielectric = self.eprd.get_Qdielectric(
                    dielectric="main", mode=mode, variation=None
                )[0]
            p_dielectric[mode] = 1 / (q_dielectric * config.dissipation.tan_delta_sapp)

        return p_dielectric

    def _get_surface_p_ratio(self, name, mode, variation=None):
        """Get surface participation ratio."""
        with io.StringIO() as buf, redirect_stdout(buf):
            psurf = 1 / self.eprd.get_Qsurface(
                mode=mode, variation=variation, name=name
            )  # we set tand = 1 in the design file
        return psurf.iloc[
            0
        ]  # Return the second element which is the participation ratio value

    def get_surface_p_ratio(self):
        """Computes the surfaces participation ratio for all given interfaces. And also for every junction."""
        p_ratio_dict = {}

        # Initialize the structure for interfaces
        for interface_name in self.mini_study.surface_properties.interfaces.keys():
            p_ratio_dict[interface_name] = {}
            for mode in range(int(self.pinfo.setup.n_modes)):
                self.eprd.set_mode(mode)
                group_objects = self._geom.get_objects_in_group(interface_name) or []
                if not group_objects:
                    raise ValueError(
                        f"get_objects_in_group returned no objects for interface '{interface_name}'. "
                        "Check that the HFSS group exists and surface rendering completed successfully."
                    )
                p_ratio_dict[interface_name][mode] = self._get_surface_p_ratio(
                    name=group_objects[0],
                    mode=mode,
                )

        # Handle junction data
        # can only handle a single junction type for now
        p_ratio_dict["Junction(inductive energy)"] = {}
        for mode in range(int(self.pinfo.setup.n_modes)):
            self.eprd.set_mode(mode)
            j_ratio = self.eprd.calc_p_junction_single(mode=mode, variation=None)
            for key in j_ratio:
                p_ratio = j_ratio[key]
            p_ratio_dict["Junction(inductive energy)"][mode] = p_ratio

        # Handle dielectric data
        p_ratio_dict["dielectric"] = self._get_dielectric_p_ratio()

        return p_ratio_dict

    def get_surface_p_ratio_df(self) -> pd.DataFrame:
        """Return the participation ratios as a tidy table.

        Rows are the loss contributions (surface interfaces, ``"dielectric"``
        and ``"Junction(inductive energy)"``); columns are the eigenmodes. This
        is a display-friendly view of :meth:`get_surface_p_ratio` (which returns
        the underlying ``{contribution: {mode: value}}`` dict). For fixed
        scientific notation in a notebook, use
        ``df.style.format("{:.3e}")``.
        """
        p_ratio_df = pd.DataFrame(self.get_surface_p_ratio()).T
        p_ratio_df.columns = pd.Index([f"mode {mode}" for mode in p_ratio_df.columns])
        p_ratio_df.index.name = "contribution"
        return p_ratio_df


def save_optimization_results(
    simulation_result: SimulationResults,
    updated_design_vars: dict,
    save_path: str | None,
):
    """Persist simulation payload and the latest design variable values."""
    if save_path is None:
        return

    save_dir = os.path.dirname(save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    simulation = [simulation_result.to_dict()]
    np.save(save_path, np.array(simulation), allow_pickle=True)

    with open(save_path + "_design_variables.json", "w") as outfile:
        json.dump(updated_design_vars, outfile, indent=4)


def merge_partitioned_simulation(
    optimization_results_to_update: List[Dict],
    state_to_fetch_from: DesignAnalysisState,
    optimization_results_to_fetch_from: List[Dict],
    opt_targets: List[OptTarget],
    include_param_in_update: List[str],
    start_new_result_entry: bool,
):
    """Loop over targets to lift over parameters and design variables to optimization_results_to_update."""

    all_params_to_update = {}
    all_design_vars_to_update = {}
    all_target_params = set()

    system_optimized_params = state_to_fetch_from.system_optimized_params
    assert (
        system_optimized_params is not None
    ), "state_to_fetch_from.system_optimized_params must be initialized before merging."

    #  1 prepare design_variables and system_optimized_params to update
    for target in opt_targets:
        if target.target_param_type == NONLIN:
            param_to_update = param_nonlin(*target.involved_modes)
        elif target.target_param_type == CAPACITANCE:
            param_to_update = param_capacitance(*target.involved_modes)
        else:
            param_to_update = param(target.involved_modes[0], target.target_param_type)

        all_target_params.add(param_to_update)

        if param_to_update in include_param_in_update:
            all_params_to_update[param_to_update] = system_optimized_params[
                param_to_update
            ]
            all_design_vars_to_update[target.design_var] = (
                state_to_fetch_from.design.variables[target.design_var]
            )

    missing_params = sorted(set(include_param_in_update) - all_target_params)
    if missing_params:
        log.warning(
            "include_param_in_update contains parameter(s) not present in opt_targets, the following are missing: %s",
            missing_params,
        )

    #  2 repeat previous design_variables and system_optimized_params
    if start_new_result_entry:
        optimization_results_to_update.append(
            deepcopy(optimization_results_to_fetch_from[-1])
        )

        if len(optimization_results_to_update) == 1:
            optimization_results_to_update[-1]["design_variables"] = {}
            optimization_results_to_update[-1]["system_optimized_params"] = {}
        else:
            optimization_results_to_update[-1]["design_variables"] = deepcopy(
                optimization_results_to_update[-2]["design_variables"]
            )
            optimization_results_to_update[-1]["system_optimized_params"] = deepcopy(
                optimization_results_to_update[-2]["system_optimized_params"]
            )

    #  3 update the design_variables and system_optimized_params corresponding to include_param_in_update
    for p, value in all_params_to_update.items():
        optimization_results_to_update[-1]["system_optimized_params"][p] = value
    for design_var, value in all_design_vars_to_update.items():
        optimization_results_to_update[-1]["design_variables"][design_var] = value


def _setup_differences(read: dict, fed: dict) -> list[str]:
    """Each value of ``fed`` (as QDO set the setup) that ``read`` (as Ansys
    gives it back) does not hold, as ``"name: set 8, Ansys has 10"``; also
    one Ansys did not give back."""
    import math

    differs = []
    for name, wanted in fed.items():
        if wanted is None:
            continue
        got = read.get(name)
        same = (
            isinstance(got, (int, float))
            and isinstance(wanted, (int, float))
            and math.isclose(got, wanted, rel_tol=1e-9, abs_tol=1e-12)
        )
        if not same:
            shown = "nothing" if got is None else repr(got)
            differs.append(f"{name}: set {wanted!r}, Ansys has {shown}")
    return differs


def _setup_number(value, name: str = ""):
    """A setup property as Ansys gives it (text: ``"2"``, ``"1GHz"``) as a
    number: a frequency in GHz; the text itself when it is not one."""
    import re

    text = str(value).strip()
    try:
        number = float(text)
        return int(number) if number.is_integer() and name != "delta_f" else number
    except ValueError:
        pass
    found = re.fullmatch(r"([-+0-9.eE]+)\s*([kMG]?)Hz", text)
    if found:
        scale = {"": 1e-9, "k": 1e-6, "M": 1e-3, "G": 1.0}[found.group(2)]
        return float(found.group(1)) * scale
    return text
