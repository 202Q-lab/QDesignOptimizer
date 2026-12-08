"""Test that each simulation step solves the right design and setup in Ansys.

quantum-metal and pyEPR run for real on a fake of the Ansys COM interface, which keeps track of
the projects, designs and setups and of which of them are active. Only the rendering of the
geometry and the reading of solved fields are replaced.
"""

from collections import namedtuple
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pyEPR.ansys
import pytest
from qiskit_metal.analyses.quantization import EPRanalysis
from qiskit_metal.designs.design_planar import DesignPlanar
from qiskit_metal.qlibrary.core import QComponent
from qiskit_metal.renderers.renderer_ansys.hfss_renderer import QHFSSRenderer
from qiskit_metal.renderers.renderer_ansys.q3d_renderer import QQ3DRenderer

from qdesignoptimizer import design_analysis
from qdesignoptimizer.design_analysis import DesignAnalysis
from qdesignoptimizer.design_analysis_types import DesignAnalysisState, MiniStudy
from qdesignoptimizer.sim_capacitance_matrix import CapacitanceMatrixStudy
from qdesignoptimizer.sim_scattering_parameters import ScatteringParametersStudy
from qdesignoptimizer.utils.names_parameters import FREQ, KAPPA, param

MODES = ["resonator_1", "resonator_2"]
GAPS = [f"gap_{i}" for i in range(9)]
PORTS = [("tee", "prime_end", 50), ("tee", "prime_start", 50)]

Solved = namedtuple("Solved", "project design kind setup passes freq mesh_link")


class FakeSetups:
    """The AnalysisSetup module of a design."""

    def __init__(self):
        self.setups = {}

    def GetSetups(self):
        return list(self.setups)

    def InsertSetup(self, kind, args):
        name = args[0].removeprefix("NAME:")
        assert name not in self.setups
        options = dict(zip(args[1::2], args[2::2]))
        self.setups[name] = {
            "kind": kind,
            "Passes": options.get("MaximumPasses:="),
            "freq": options.get("Frequency:="),
            "sweeps": [],
            "link": None,
        }

    def DeleteSetups(self, names):
        for name in [names] if isinstance(names, str) else names:
            del self.setups[name]

    def EditSetup(self, name, args):
        link = args[1]
        self.setups[name]["link"] = tuple(
            link[link.index(key) + 1] for key in ("Design:=", "Soln:=")
        )

    def GetSweeps(self, name):
        return list(self.setups[name]["sweeps"])

    def DeleteSweep(self, name, sweep):
        self.setups[name]["sweeps"].remove(sweep)

    def InsertFrequencySweep(self, name, args):
        self.setups[name]["sweeps"].append(args[0].removeprefix("NAME:"))


class FakeDesign:
    def __init__(self, project, design_type, name, solution_type):
        self.project = project
        self.design_type = design_type
        self.name = name
        self.solution_type = solution_type
        self.variables = {}
        self.module = FakeSetups()
        self.editor = MagicMock()
        self.editor.GetObjectsInGroup.return_value = []

    def GetName(self):
        return self.name

    def GetSolutionType(self):
        if self.design_type != "HFSS":
            raise AttributeError("Q3D designs have no solution type")
        return self.solution_type

    def GetModule(self, name):
        return self.module if name == "AnalysisSetup" else MagicMock()

    def SetActiveEditor(self, _):
        return self.editor

    def GetVariables(self):
        return list(self.variables)

    def GetPostProcessingVariables(self):
        return []

    def SetVariableValue(self, name, value):
        self.variables[name] = value

    def ChangeProperty(self, args):
        (_, server), (_, change) = args[1][1:3]
        name = change[0].removeprefix("NAME:")
        if server.startswith("AnalysisSetup:"):
            setup = self.module.setups[server.split(":")[1]]
            assert setup["kind"] == "HfssEigen", f"eigenmode option {name} on {setup}"
            setup[name] = change[2]
        else:
            self.variables[name] = None

    def Analyze(self, name):
        name = name.split(" : ")[0]
        setup = self.module.setups[name]
        self.project.desktop.solved.append(
            Solved(
                self.project.name,
                self.name,
                setup["kind"],
                name,
                setup["Passes"],
                setup["freq"],
                setup["link"],
            )
        )


class FakeProject:
    def __init__(self, desktop, name):
        self.desktop = desktop
        self.name = name
        self.designs = []
        self.active = None

    def GetName(self):
        return self.name

    def GetPath(self):
        return "C:/"

    def GetVariables(self):
        return []

    def GetDesigns(self):
        return self.designs

    def GetDesign(self, name):
        return next(design for design in self.designs if design.name == name)

    def GetActiveDesign(self):
        return self.active

    def SetActiveDesign(self, name):
        self.active = self.GetDesign(name)
        return self.active

    def InsertDesign(self, design_type, name, solution_type, _):
        self.active = FakeDesign(self, design_type, name, solution_type)
        self.designs.append(self.active)
        return self.active


class FakeDesktop:
    def __init__(self):
        self.solved = []
        self.projects = []
        self.active = None
        self.new_project("project")

    def new_project(self, name):
        self.active = FakeProject(self, name)
        self.projects.append(self.active)

    def GetVersion(self):
        return "2023.2"

    def GetProjects(self):
        return self.projects

    def GetProjectList(self):
        return [project.name for project in self.projects]

    def GetActiveProject(self):
        return self.active

    def SetActiveProject(self, name):
        self.active = next(p for p in self.projects if p.name == name)
        return self.active

    def AddMessage(self, *_):
        pass


@pytest.fixture(name="ansys")
def fake_ansys(monkeypatch):
    """Fake Ansys with one empty project. The resonances are at ansys.freqs (GHz)."""
    desktop = FakeDesktop()
    desktop.freqs = [6.0, 7.0]
    app = SimpleNamespace(GetAppDesktop=lambda: desktop)
    monkeypatch.setattr(pyEPR.ansys, "Dispatch", lambda _: app)

    def get_frequencies(self):
        # Like the real method, read the solution of the setup the connection points at
        setup = self.sim.renderer.pinfo.setup
        assert isinstance(setup, pyEPR.ansys.HfssEMSetup)
        return pd.DataFrame(
            {"Freq. (GHz)": desktop.freqs, "Quality Factor": [6e3, 7e3]},
            index=pd.MultiIndex.from_tuples([("0", 0), ("0", 1)]),
        )

    def render_design(self, *_, **__):
        self.assign_perfE = []
        self.chip_subtract_dict = {"main": set(GAPS)}
        self.subtract_from_ground()

    def get_energy_shares(pinfo, _conductors, _jj_setup, freqs_GHz):
        # The fields which are read must be those of the eigenmodes
        assert isinstance(pinfo.setup, pyEPR.ansys.HfssEMSetup)
        return pd.DataFrame(index=range(len(freqs_GHz)))

    monkeypatch.setattr(design_analysis, "get_energy_shares", get_energy_shares)
    capacitances = pd.DataFrame([[1.0, -1.0], [-1.0, 1.0]], ["a", "b"], ["a", "b"])
    for owner, name, replacement in [
        (EPRanalysis, "get_frequencies", get_frequencies),
        (QHFSSRenderer, "render_design", render_design),
        (QHFSSRenderer, "get_params", lambda *_: None),
        (QQ3DRenderer, "render_design", render_design),
        (QQ3DRenderer, "get_capacitance_matrix", lambda *_, **__: (capacitances, "fF")),
        (QQ3DRenderer, "get_capacitance_all_passes", lambda *_, **__: ({}, "fF")),
        (QQ3DRenderer, "get_convergence", lambda *_, **__: True),
        (DesignAnalysis, "run_epr", lambda _: None),
        (ScatteringParametersStudy, "fit_resonator", lambda *_: {"fr": 6, "Ql": 6e3}),
        (ScatteringParametersStudy, "plot", lambda *_, **__: None),
    ]:
        monkeypatch.setattr(owner, name, replacement)
    return desktop


@pytest.fixture(name="design")
def qiskit_metal_design():
    design = DesignPlanar({}, True)
    design.variables["length"] = "1mm"
    return design


class AirBridge(QComponent):
    """Component without any geometry except for an air bridge."""

    def make(self):
        pass

    def get_air_bridge_coordinates(self):
        return [([1, 2, 0], [1.05, 2, 0])]


def make_analysis(design, design_name="eig", nbr_passes=7, **kwargs):
    targets = {
        param(mode, quantity): 1e6 for mode in MODES for quantity in (FREQ, KAPPA)
    }
    return DesignAnalysis(
        DesignAnalysisState(design, lambda *_, **__: None, targets),
        MiniStudy(
            qiskit_component_names=list(design.components),
            port_list=PORTS,
            open_pins=[],
            modes=MODES,
            design_name=design_name,
            nbr_passes=nbr_passes,
            **kwargs,
        ),
        save_path=None,
        update_design_variables=False,
    )


def scattering_study(mode=MODES[0], passes=10):
    return ScatteringParametersStudy(
        [], [], PORTS, component_of_interest=mode, passes=passes
    )


def run_iteration(analysis, ansys):
    """Run an iteration and return what was solved in Ansys."""
    ansys.solved.clear()
    analysis.optimize_target({}, {})
    return list(ansys.solved)


def eigenmode(design="eig", setup="Setup", passes=7):
    return ("project", design, "HfssEigen", setup, passes)


def test_repeated_iterations_with_capacitance_study(ansys, design):
    analysis = make_analysis(
        design, capacitance_matrix_studies=[CapacitanceMatrixStudy([])]
    )
    for _ in range(3):
        eig, cap = run_iteration(analysis, ansys)
        assert eig[:5] == eigenmode()
        assert (cap.project, cap.kind) == ("project", "Matrix")


def test_repeated_iterations_with_scattering_studies(ansys, design):
    studies = [scattering_study(MODES[0], 10), scattering_study(MODES[1], 15)]
    analysis = make_analysis(design, scattering_parameters_studies=studies)

    for i in range(3):
        ansys.freqs = [6.0 - 0.1 * i, 7.0 - 0.1 * i]
        studies[0].passes = 10 + i
        analysis.update_nbr_passes(7 + i)
        analysis.mini_study.nbr_passes = 7 + i

        eig, *scattering = run_iteration(analysis, ansys)

        assert eig[:5] == eigenmode(passes=7 + i)
        assert [s.design for s in scattering] == ["eig_scattering"] * 2
        assert [s.passes for s in scattering] == [10 + i, 15]
        assert [float(s.freq.removesuffix("GHz")) for s in scattering] == ansys.freqs
        for solved in scattering:
            assert solved.mesh_link == ("eig", "Setup : LastAdaptive")


def make_analysis_with_all_study_types(design):
    return make_analysis(
        design,
        capacitance_matrix_studies=[CapacitanceMatrixStudy([]) for _ in range(2)],
        scattering_parameters_studies=[scattering_study(mode) for mode in MODES],
    )


def check_iteration_with_all_study_types(analysis, ansys):
    eig, *others = run_iteration(analysis, ansys)
    assert eig[:5] == eigenmode()
    assert [(s.design, s.kind, s.setup) for s in others] == [
        ("Design_q3d", "Matrix", "Setup"),
        ("Design_q3d", "Matrix", "Setup"),
        ("eig_scattering", "HfssDriven", "Setup_QDO"),
        ("eig_scattering", "HfssDriven", "Setup_QDO"),
    ]
    scattering = others[2:]
    assert [float(s.freq.removesuffix("GHz")) for s in scattering] == ansys.freqs
    assert {s.mesh_link for s in scattering} == {("eig", "Setup : LastAdaptive")}


def test_repeated_iterations_with_all_study_types(ansys, design):
    analysis = make_analysis_with_all_study_types(design)
    for i in range(3):
        ansys.freqs = [6.0 - 0.1 * i, 7.0 - 0.1 * i]
        check_iteration_with_all_study_types(analysis, ansys)


def test_switching_capacitance_studies_only_on_and_off(ansys, design):
    analysis = make_analysis_with_all_study_types(design)
    for _ in range(2):
        check_iteration_with_all_study_types(analysis, ansys)
        analysis.mini_study.run_capacitance_studies_only = True
        solved = run_iteration(analysis, ansys)
        assert [(s.design, s.kind) for s in solved] == [("Design_q3d", "Matrix")] * 2
        analysis.mini_study.run_capacitance_studies_only = False


def test_same_air_bridges_in_eigenmode_and_scattering_design(ansys, design):
    """HFSS refuses to reuse the eigenmode mesh if the geometries differ."""
    AirBridge(design, "bridge")
    study = scattering_study()
    study.qiskit_component_names = ["bridge"]
    run_iteration(make_analysis(design, scattering_parameters_studies=[study]), ansys)
    eigenmode_bridges, scattering_bridges = (
        ansys.active.GetDesign(name).editor.CreateBondwire.call_args_list
        for name in ("eig", "eig_scattering")
    )
    assert len(eigenmode_bridges) == 1
    assert eigenmode_bridges == scattering_bridges


def test_ground_plane_is_always_cut_in_the_same_order(ansys, design):
    """The mesh depends on the order, and the order of a set changes with each Python session."""
    analysis = make_analysis_with_all_study_types(design)
    for _ in range(2):
        run_iteration(analysis, ansys)
    for name, nbr_renderings in [("eig", 2), ("Design_q3d", 4), ("eig_scattering", 4)]:
        calls = ansys.active.GetDesign(name).editor.Subtract.call_args_list
        assert [call.args[0][2::2] for call in calls] == [
            ["ground_main_plane", ",".join(GAPS)]
        ] * nbr_renderings


def test_connection_is_returned_to_the_eigenmode_design(ansys, design):
    analysis = make_analysis(design, scattering_parameters_studies=[scattering_study()])
    run_iteration(analysis, ansys)
    assert analysis.pinfo.design.name == "eig"
    assert isinstance(analysis.pinfo.setup, pyEPR.ansys.HfssEMSetup)
    assert analysis.pinfo.setup.name == "Setup"


def test_existing_eigenmode_design_with_another_design_active(ansys, design):
    project = ansys.active
    for name, solution, kind, setup in [
        ("eig", "Eigenmode", "HfssEigen", "MySetup"),
        ("other", "DrivenModal", "HfssDriven", "Setup"),
    ]:
        new = project.InsertDesign("HFSS", name, solution, "")
        new.module.InsertSetup(kind, ["NAME:" + setup])

    analysis = make_analysis(design, scattering_parameters_studies=[scattering_study()])
    for _ in range(2):
        assert run_iteration(analysis, ansys)[0][:5] == eigenmode(setup="MySetup")


def test_two_analyses_of_the_same_chip(ansys, design):
    first = make_analysis(design, "first", nbr_passes=7)
    second = make_analysis(design, "second", nbr_passes=4)
    for _ in range(2):
        assert [s[:5] for s in run_iteration(first, ansys)] == [eigenmode("first")]
        assert [s[:5] for s in run_iteration(second, ansys)] == [
            eigenmode("second", passes=4)
        ]


def test_optimization_stays_in_its_project(ansys, design):
    analysis = make_analysis(design, scattering_parameters_studies=[scattering_study()])
    run_iteration(analysis, ansys)
    ansys.new_project("opened_by_the_user")
    solved = run_iteration(analysis, ansys)
    assert [s.project for s in solved] == ["project"] * 2
