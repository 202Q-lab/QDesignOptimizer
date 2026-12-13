"""Every setting of every simulation object is kept as given, and reaches
the simulation it sets.

The coupled-transmon tutorial chip is built for real and solved by the
faked Ansys of ``fake_ansys`` (HFSS eigenmode with pyEPR, Q3D, and here an
HFSS driven-modal sweep too). Each object -- the MiniStudy, its surface
properties, each kind of capacitance study and the scattering study -- is
given a value other than its default for every argument it takes. Then:

* ``study.yaml`` of each simulation's folder records each value as given;
* each value that goes to Ansys is what the faked Ansys was handed;
* the orchestrator builds the same object from a study file.

``test_every_argument_is_tested`` fails when a class gains an argument
these tests do not set: add it to the class's values below, and say
where it goes.
"""

from __future__ import annotations

import importlib
import inspect
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from qiskit_metal.qlibrary.couplers.coupled_line_tee import CoupledLineTee

import qdesignoptimizer.sim_scattering_parameters as scattering_module
from qdesignoptimizer.design_analysis import DesignAnalysis
from qdesignoptimizer.design_analysis_types import (
    DesignAnalysisState,
    InterfaceProperties,
    Interfaces,
    MeshingMap,
    MiniStudy,
    SurfaceProperties,
)
from qdesignoptimizer.sim_capacitance_matrix import (
    CapacitanceMatrixStudy,
    ModeDecayIntoChargeLineStudy,
    ResonatorDecayIntoWaveguideStudy,
)
from qdesignoptimizer.sim_scattering_parameters import ScatteringParametersStudy
from qdesignoptimizer.utils.chip_generation import create_chip_base
from qdesignoptimizer.utils.names_design_variables import junction_setup
from qdesignoptimizer.utils.names_parameters import (
    CHARGE_LINE_LIMITED_T1,
    KAPPA,
    param,
)

from .conftest import COUPLED_TRANSMON
from .example_harness import events, prepare_example
from .fake_ansys import FakeHfssModeler, _Recorder, parse_value_with_unit, to_jsonable

# The chip's names (tutorials/examples_coupled_transmon_chip/names.py).
QUBIT, RESONATOR = "qubit_1", "resonator_1"
QUBIT_COMPONENT, RESONATOR_COMPONENT = "name_qubit_1_", "name_resonator_1_"
TEE, CHARGE_LINE = "name_tee_1_", "name_charge_line_1_"
EIGENMODE_COMPONENTS = [QUBIT_COMPONENT, RESONATOR_COMPONENT, TEE]
PORTS = [(TEE, "prime_end", 50), (TEE, "prime_start", 50)]

#: The surfaces of ``Interfaces``.
INTERFACES = ("substrate_air", "metal_substrate", "underside_air", "metal_air")

#: The render arguments the tutorial's render function takes.
NO_BRIDGES = {"capacitance_or_surface_p_ratio": True}


# --------------------------------------------------------------- the values
def mini_study_values(**changes) -> dict:
    """A MiniStudy's every argument, none at its default (the chained
    studies and surface properties apart: set per test)."""
    return {
        "qiskit_component_names": list(EIGENMODE_COMPONENTS),
        "port_list": list(PORTS),
        "open_pins": [(QUBIT_COMPONENT, "coupler")],
        "modes": [QUBIT, RESONATOR],
        "nbr_passes": 4,
        "delta_f": 0.0123,
        "jj_setup": {**junction_setup(QUBIT_COMPONENT)},
        "design_name": "settings_eigenmode",
        "project_name": "settings_project",
        "x_buffer_width_mm": 0.61,
        "y_buffer_width_mm": 0.62,
        "max_mesh_length_port": "4um",
        "max_mesh_length_lines_to_ports": "6um",
        "hfss_wire_bond_size": 3,
        "hfss_wire_bond_offset": "1um",
        "hfss_wire_bond_threshold": "310um",
        "build_fine_mesh": True,
        "adjustment_rate": 0.7,
        "cos_trunc": 6,
        "fock_trunc": 5,
        "render_qiskit_metal_eigenmode_kw_args": {},
        "run_capacitance_studies_only": False,
        "capacitance_matrix_studies": None,
        "scattering_parameters_studies": None,
        "surface_properties": None,
        **changes,
    }


def surface_values() -> dict:
    interfaces = Interfaces(
        **{
            name: InterfaceProperties(
                tan_delta_surf=(1.1 + k / 10) * 1e-3,
                th=(2.1 + k / 10) * 1e-9,
                eps_r=11 + k,
            )
            for k, name in enumerate(INTERFACES)
        }
    )
    return {
        "interfaces": interfaces,
        "sheet_material": "Niobium",
        "sheet_thickness": 0.00021,
    }


def capacitance_values(**changes) -> dict:
    """What every kind of capacitance study takes, none at its default."""
    return {
        "open_pins": [
            (RESONATOR_COMPONENT, "end"),
            (RESONATOR_COMPONENT, "start"),
            (TEE, "prime_end"),
            (TEE, "prime_start"),
        ],
        "x_buffer_width_mm": 2.1,
        "y_buffer_width_mm": 2.2,
        "render_qiskit_metal_kwargs": dict(NO_BRIDGES),
        "percent_error": 0.31,
        "nbr_passes": 5,
        "hfss_wire_bond_size": 4,
        "hfss_wire_bond_offset": "2um",
        "hfss_wire_bond_threshold": "320um",
        **changes,
    }


def plain_capacitance_values() -> dict:
    return capacitance_values(
        qiskit_component_names=[RESONATOR_COMPONENT, TEE],
    )


def charge_line_values() -> dict:
    return capacitance_values(
        mode=QUBIT,
        mode_freq_GHz=4.11,
        mode_capacitance_name=[
            f"pad_bot_{QUBIT_COMPONENT}",
            f"pad_top_{QUBIT_COMPONENT}",
        ],
        charge_line_capacitance_name=f"trace_{CHARGE_LINE}",
        charge_line_impedance_Ohm=51,
        qiskit_component_names=[QUBIT_COMPONENT, CHARGE_LINE],
        open_pins=[
            (QUBIT_COMPONENT, "readout"),
            (QUBIT_COMPONENT, "coupler"),
            (CHARGE_LINE, "start"),
            (CHARGE_LINE, "end"),
        ],
        ground_plane_capacitance_name="ground_main_plane",
        x_buffer_width_mm=2.3,
        percent_error=0.32,
        nbr_passes=6,
    )


def resonator_decay_values() -> dict:
    return capacitance_values(
        mode=RESONATOR,
        mode_freq_GHz=6.02,
        resonator_name="second_cpw_name_tee_1_",
        waveguide_name="prime_cpw_name_tee_1_",
        impedance_ohm=52,
        qiskit_component_names=[RESONATOR_COMPONENT, TEE],
        resonator_type="lambda_4",
        x_buffer_width_mm=2.4,
        percent_error=0.33,
        nbr_passes=7,
    )


def scattering_values(**changes) -> dict:
    """The scattering study's every argument, none at its default; its
    model as the MiniStudy's (``mini_study_values``), as HFSS needs."""
    mini = mini_study_values()
    return {
        "qiskit_component_names": list(EIGENMODE_COMPONENTS),
        "open_pins": list(mini["open_pins"]),
        "port_list": list(PORTS),
        "x_buffer_width_mm": mini["x_buffer_width_mm"],
        "y_buffer_width_mm": mini["y_buffer_width_mm"],
        "render_qiskit_metal_kwargs": {},
        "counts": 1501,
        "component_of_interest": RESONATOR,
        "bandwidth": 0.25,
        "passes": 3,
        "hfss_wire_bond_size": mini["hfss_wire_bond_size"],
        "hfss_wire_bond_offset": mini["hfss_wire_bond_offset"],
        "hfss_wire_bond_threshold": mini["hfss_wire_bond_threshold"],
        "fine_mesh_names": ["prime_cpw_name_tee_1_"],
        "max_mesh_length": "7um",
        **changes,
    }


#: Arguments that are not settings: functions QDO hands the study itself.
NOT_SETTINGS = {"render_qiskit_metal"}

#: Each class, the values of every argument these tests give it.
VALUES = {
    MiniStudy: mini_study_values,
    SurfaceProperties: surface_values,
    CapacitanceMatrixStudy: plain_capacitance_values,
    ModeDecayIntoChargeLineStudy: charge_line_values,
    ResonatorDecayIntoWaveguideStudy: resonator_decay_values,
    ScatteringParametersStudy: scattering_values,
}


def arguments(cls) -> set[str]:
    return {
        name
        for name, parameter in inspect.signature(cls.__init__).parameters.items()
        if name != "self" and parameter.kind is not parameter.VAR_KEYWORD
    }


def defaults(cls) -> dict:
    out = {}
    for name, parameter in inspect.signature(cls.__init__).parameters.items():
        if parameter.default is not inspect.Parameter.empty:
            out[name] = parameter.default
    return out


# ------------------------------------------------- a faked driven-modal HFSS
class FakeDrivenModalSetup:
    def __init__(self, session, settings):
        self._session = session
        self.name = settings["name"]
        self.settings = settings

    def setup_link(self, eigenmode_setup):
        self._session.log("hfss.drivenmodal.setup_link")


class FakeScatteringRenderer(_Recorder):
    """The HFSS renderer of qiskit-metal's ``ScatteringImpedanceSim``, as
    ``ScatteringParametersStudy.simulate_scattering_parameters`` uses it:
    each call recorded; the sweep a notch at the centre frequency."""

    def __init__(self, session):
        super().__init__(session)
        self.options: dict = {}
        self.modeler = FakeHfssModeler(session)
        self.pinfo = _FakeDrivenModalPinfo(session)
        self._sweep: dict = {}

    def activate_ansys_design(self, design_name, solution_type):
        self._log(
            "hfss.drivenmodal.activate_ansys_design",
            design_name=design_name,
            solution_type=solution_type,
        )

    def add_drivenmodal_setup(self, **settings):
        self._log("hfss.drivenmodal.add_setup", **settings)
        return FakeDrivenModalSetup(self._session, settings)

    def clean_active_design(self):
        pass

    def render_design(self, **kwargs):
        self._log(
            "hfss.drivenmodal.render_design",
            **to_jsonable(kwargs),
            options=dict(self.options),
        )

    def add_sweep(self, **sweep):
        self._sweep = sweep
        self._log("hfss.drivenmodal.add_sweep", **sweep)

    def analyze_sweep(self, sweep, setup):
        self._log("hfss.drivenmodal.analyze_sweep", sweep=sweep, setup=setup)

    def get_params(self, names):
        start, stop = self._sweep["start_ghz"], self._sweep["stop_ghz"]
        freq = np.linspace(start, stop, self._sweep["count"])
        fr = (start + stop) / 2
        ql = fr * 1e9 / 1.0e6
        s21 = 1 - 0.9 / (1 + 2j * ql * (freq / fr - 1))
        table = pd.DataFrame({name: s21 for name in names}, index=freq)
        return freq * 1e9, [s21] * len(names), table


class _FakeDrivenModalPinfo(_Recorder):
    def __init__(self, session):
        super().__init__(session)
        self.design = self
        self.variables: dict = {}

    def set_variable(self, name, value):
        self.variables[name] = value

    def delete_setup(self, name):
        pass

    def get_setup(self, name):
        # No convergence table: ``save_passes`` notes none saved.
        return type("Setup", (), {"name": name})()


def install_driven_modal(session, monkeypatch):
    renderer = FakeScatteringRenderer(session)
    monkeypatch.setattr(
        scattering_module,
        "ScatteringImpedanceSim",
        lambda design, solver: type("Sim", (), {"renderer": renderer})(),
    )
    monkeypatch.setattr(scattering_module, "sort_ground_cutouts", lambda r: None)
    return renderer


# ----------------------------------------------------------------- the chip
def tee_mesh_names(component: str) -> list[str]:
    """``MeshingMap.mesh_names`` of the tee: one name the tutorial's does not
    give, so the fine mesh shows it was made from this map."""
    return [f"prime_cpw_{component}", f"mapped_{component}"]


class Chip:
    """The coupled-transmon tutorial chip, solved by the faked Ansys."""

    def __init__(self, session, workdir):
        self.session = session
        self.workdir = workdir
        self.n = importlib.import_module("names")
        self.d = importlib.import_module("design")
        self.pt = importlib.import_module("parameter_targets")
        self.ot = importlib.import_module("optimization_targets")

    def targets(self, capacitance: bool = True):
        """Targets of every parameter the studies give (``capacitance``:
        the capacitance studies' too): the faked Ansys answers from them."""
        return self.ot.get_opt_targets_2qubits_resonator_coupler(
            groups=[1],
            opt_target_qubit_freq=True,
            opt_target_qubit_anharm=True,
            opt_target_resonator_freq=True,
            opt_target_resonator_kappa=True,
            opt_target_resonator_qubit_chi=True,
        ) + (
            self.ot.get_opt_targets_qb_charge_line(1)
            + self.ot.get_opt_target_capacitance(1)
            if capacitance
            else []
        )

    def run(self, mini_study, folder: Path | None):
        design, gui = create_chip_base(
            self.n.CHIP_NAME, self.d.chip_type, open_gui=True
        )
        self.d.render_qiskit_metal_design(design, gui)

        def render(design, **kwargs):
            # ``tag_*``: arguments of these tests alone, which the faked run
            # records and the tutorial's render function does not take.
            kwargs = {k: v for k, v in kwargs.items() if not k.startswith("tag_")}
            self.d.render_qiskit_metal_design(design, gui, **kwargs)

        analysis = DesignAnalysis(
            DesignAnalysisState(design, render, self.pt.PARAM_TARGETS),
            mini_study=mini_study,
            opt_targets=self.targets(bool(mini_study.capacitance_matrix_studies)),
            save_path=str(self.workdir / "out" / "run"),
            update_design_variables=False,
            output_folder=str(folder) if folder else None,
            meshing_map=[
                MeshingMap(component_class=CoupledLineTee, mesh_names=tee_mesh_names)
            ],
        )
        analysis.optimize_target({}, {})
        return analysis


@pytest.fixture
def chip(tmp_path, monkeypatch):
    session = prepare_example(COUPLED_TRANSMON, tmp_path, monkeypatch)
    install_driven_modal(session, monkeypatch)
    return Chip(session, tmp_path)


def build(cls, **changes):
    return cls(**{**VALUES[cls](), **changes})


def full_mini_study(**changes) -> MiniStudy:
    """Every kind of study: the eigenmode solve, three capacitance
    studies, a scattering study."""
    return build(
        MiniStudy,
        **{
            "capacitance_matrix_studies": [
                build(CapacitanceMatrixStudy),
                build(ModeDecayIntoChargeLineStudy),
                build(ResonatorDecayIntoWaveguideStudy),
            ],
            "scattering_parameters_studies": [build(ScatteringParametersStudy)],
            **changes,
        },
    )


def recorded(folder: Path) -> dict:
    return yaml.safe_load((folder / "study.yaml").read_text(encoding="utf-8"))


def as_yaml(value):
    """A value as ``study.yaml`` has it: through YAML (tuples as lists)."""
    return yaml.safe_load(yaml.safe_dump(to_jsonable(value)))


def assert_settings_recorded(cls, values: dict, settings: dict, skip=()):
    """Each argument of ``cls`` set in ``values`` is in ``settings`` as given."""
    for name in sorted(arguments(cls) - NOT_SETTINGS - set(skip)):
        value = values[name]
        if value is None:
            assert name not in settings, f"{cls.__name__}.{name}"
            continue
        assert name in settings, f"{cls.__name__}.{name} not recorded"
        if isinstance(value, SurfaceProperties) or hasattr(value, "__dict__"):
            continue  # an object: checked on its own
        assert settings[name] == as_yaml(value), f"{cls.__name__}.{name}"


# ------------------------------------------------------------------ tests
def test_every_argument_is_tested():
    """A class that gains an argument fails here until it is given a value
    other than its default below (and checked where it goes)."""
    for cls, values in VALUES.items():
        given = values()
        assert set(given) == arguments(cls) - NOT_SETTINGS, cls.__name__
        for name, default in defaults(cls).items():
            if name in NOT_SETTINGS or name in (
                # Set per test (None: none of them), checked on their own.
                "capacitance_matrix_studies",
                "scattering_parameters_studies",
                "surface_properties",
                # Ansys refuses others for a linked mesh: the MiniStudy's.
                "x_buffer_width_mm",
                "y_buffer_width_mm",
                "hfss_wire_bond_size",
                "hfss_wire_bond_offset",
                "hfss_wire_bond_threshold",
                # A MiniStudy that solves its eigenmodes: tested apart.
                "run_capacitance_studies_only",
                # Empty: the tutorial's render function would turn the
                # bridges off, which the scattering study's model must keep.
                "render_qiskit_metal_kwargs",
                "render_qiskit_metal_eigenmode_kw_args",
            ):
                continue
            assert given[name] != default, f"{cls.__name__}.{name} at its default"


def test_every_study_records_each_setting_as_given(chip, tmp_path):
    folder = tmp_path / "study"
    chip.run(full_mini_study(), folder)

    eigenmode = recorded(folder / "eigenmode")
    assert eigenmode["runs"] is True
    # The MeshingMap's fine mesh, which build_fine_mesh makes.
    assert eigenmode["fine_mesh"] == {
        "objects": tee_mesh_names(TEE),
        "max_length": mini_study_values()["max_mesh_length_lines_to_ports"],
    }
    assert_settings_recorded(
        MiniStudy,
        mini_study_values(),
        eigenmode["settings"],
        skip=("capacitance_matrix_studies", "scattering_parameters_studies"),
    )
    # The chained studies are in folders of their own.
    assert "capacitance_matrix_studies" not in eigenmode["settings"]
    assert eigenmode["chained"] == {
        "capacitance": ["capacitance/1", "capacitance/2", "capacitance/3"],
        "scattering": ["scattering/1"],
    }
    for number, cls in enumerate(
        (
            CapacitanceMatrixStudy,
            ModeDecayIntoChargeLineStudy,
            ResonatorDecayIntoWaveguideStudy,
        ),
        1,
    ):
        study = recorded(folder / "capacitance" / str(number))
        assert study["class"].endswith(cls.__name__)
        assert study["number"] == number
        assert_settings_recorded(cls, VALUES[cls](), study["settings"])
        assert study["rendered_with"] == NO_BRIDGES
    scattering = recorded(folder / "scattering" / "1")
    assert scattering["runs"] is True
    assert_settings_recorded(
        ScatteringParametersStudy, scattering_values(), scattering["settings"]
    )
    assert scattering["rendered_with"] == {}


def test_a_scattering_study_records_the_render_arguments_it_is_rendered_with(
    chip, tmp_path
):
    """The eigenmode's render arguments, its own over them -- as
    ``_run_scattering_study`` renders it."""
    folder = tmp_path / "study"
    eigenmode = {"tag_eigenmode": 1, "tag_both": "eigenmode"}
    own = {"tag_own": 2, "tag_both": "scattering"}
    mini = full_mini_study(
        render_qiskit_metal_eigenmode_kw_args=eigenmode,
        capacitance_matrix_studies=[],
        scattering_parameters_studies=[
            build(ScatteringParametersStudy, render_qiskit_metal_kwargs=own)
        ],
    )
    chip.run(mini, folder)
    merged = {"tag_eigenmode": 1, "tag_own": 2, "tag_both": "scattering"}
    assert recorded(folder / "scattering" / "1")["rendered_with"] == merged
    assert (
        recorded(folder / "eigenmode")["settings"][
            "render_qiskit_metal_eigenmode_kw_args"
        ]
        == eigenmode
    )
    rendered = [e["kwargs"] for e in events(chip.session, "render_qiskit_metal")]
    assert rendered == [eigenmode, merged]  # the eigenmode model, then the sweep's


def test_surface_properties_are_recorded_and_reach_pyepr(chip, tmp_path):
    folder = tmp_path / "study"
    values = surface_values()
    mini = build(
        MiniStudy,
        surface_properties=SurfaceProperties(**values),
        render_qiskit_metal_eigenmode_kw_args=dict(NO_BRIDGES),
        build_fine_mesh=False,
    )
    chip.run(mini, folder)
    surface = recorded(folder / "eigenmode")["settings"]["surface_properties"]
    assert surface["sheet_material"] == "Niobium"
    assert surface["sheet_thickness"] == values["sheet_thickness"]
    interfaces = surface["interfaces"]
    for name in INTERFACES:
        given = getattr(values["interfaces"], name)
        kept = interfaces[name]
        assert kept["tan_delta_surf"] == given.tan_delta_surf, name
        assert kept["th"] == given.th, name
        assert kept["eps_r"] == given.eps_r, name
    # pyEPR is handed each interface's loss, thickness and permittivity,
    # on the objects of the HFSS group of its name.
    dissipative = events(chip.session, "hfss.eigenmode.analyze")[-1]["dissipative"]
    assert dissipative["dielectric_surfaces"] == {
        f"{name}_object": as_yaml(asdict(getattr(values["interfaces"], name)))
        for name in INTERFACES
    }
    asked = {e["name"] for e in events(chip.session, "epr.get_Qsurface")}
    assert asked == {f"{name}_object" for name in INTERFACES}
    # The metal sheet: thickened by sheet_thickness, of sheet_material.
    thickened = [
        str(e["args"]) for e in events(chip.session, "hfss.oEditor.ThickenSheet")
    ]
    assert thickened and all(
        "0.00021mm" in a or "0.21um" in a or "0.00021" in a for a in thickened
    ), thickened
    materials = [
        str(e["args"]) for e in events(chip.session, "hfss.oEditor.ChangeProperty")
    ]
    assert any('"Niobium"' in a for a in materials), "sheet_material not assigned"


def test_run_capacitance_studies_only_is_recorded_and_solves_no_eigenmodes(
    chip, tmp_path
):
    folder = tmp_path / "study"
    mini = full_mini_study(run_capacitance_studies_only=True)
    chip.run(mini, folder)
    eigenmode = recorded(folder / "eigenmode")
    assert eigenmode["settings"]["run_capacitance_studies_only"] is True
    assert eigenmode["runs"] is False and "run_capacitance_studies_only" in (
        eigenmode["why_not"]
    )
    assert recorded(folder / "scattering" / "1")["runs"] is False
    assert not events(chip.session, "hfss.eigenmode.analyze")
    assert not events(chip.session, "hfss.drivenmodal.analyze_sweep")
    assert len(events(chip.session, "q3d.run")) == 3
    # No scattering fit replaces a capacitance kappa then: it is the one used.
    kappas = [
        json.loads(path.read_text())
        for path in sorted((folder / "capacitance").glob("*/result_1.json"))
    ]
    kappas = [k for k in kappas if "kappa_Hz" in k]
    assert kappas
    for result in kappas:
        assert "replaced_by" not in result and result["used"].startswith("yes")


def test_each_setting_reaches_the_faked_ansys(chip, tmp_path):
    """What each object hands Ansys is the value it was given."""
    mini_values = mini_study_values()
    analysis = chip.run(full_mini_study(), tmp_path / "study")
    session = chip.session

    # -- MiniStudy: the eigenmode solve
    (activated,) = [
        e
        for e in events(session, "hfss.renderer.activate_ansys_design")
        if e["solution_type"] == "eigenmode"
    ][:1]
    assert activated["design_name"] == mini_values["design_name"]
    rendered = events(session, "hfss.renderer.render_design")[-1]
    assert rendered["selection"] == mini_values["qiskit_component_names"]
    assert rendered["port_list"] == as_yaml(mini_values["port_list"])
    assert rendered["open_pins"] == as_yaml(mini_values["open_pins"])
    assert rendered["wire_bonds"] == {
        "wb_size": mini_values["hfss_wire_bond_size"],
        "wb_threshold": mini_values["hfss_wire_bond_threshold"],
        "wb_offset": mini_values["hfss_wire_bond_offset"],
    }
    analyzed = events(session, "hfss.eigenmode.analyze")[-1]
    assert analyzed["n_modes"] == len(mini_values["modes"])
    assert analyzed["passes"] == mini_values["nbr_passes"]
    assert analyzed["delta_f"] == mini_values["delta_f"]
    assert analyzed["junctions"] == as_yaml(mini_values["jj_setup"])
    options = analyzed["renderer_options"]
    assert options["x_buffer_width_mm"] == mini_values["x_buffer_width_mm"]
    assert options["y_buffer_width_mm"] == mini_values["y_buffer_width_mm"]
    assert options["max_mesh_length_port"] == mini_values["max_mesh_length_port"]
    meshed = events(session, "hfss.modeler.mesh_length")
    # build_fine_mesh: the MeshingMap's names of each component of its
    # component_class (the tee), finer.
    assert {
        "name": "fine_mesh",
        "objects": tee_mesh_names(TEE),
        "MaxLength": mini_values["max_mesh_length_lines_to_ports"],
        "RefineInside": True,
    } in meshed, "build_fine_mesh: no fine mesh from the MeshingMap"
    truncated = events(session, "epr.analyze_all_variations")[-1]
    assert truncated == {
        "cos_trunc": mini_values["cos_trunc"],
        "fock_trunc": mini_values["fock_trunc"],
    }

    # -- each capacitance study: Q3D
    runs = events(session, "q3d.run")
    assert len(runs) == 3
    for run, cls in zip(
        runs,
        (
            CapacitanceMatrixStudy,
            ModeDecayIntoChargeLineStudy,
            ResonatorDecayIntoWaveguideStudy,
        ),
    ):
        values = VALUES[cls]()
        assert run["components"] == values["qiskit_component_names"], cls.__name__
        assert run["open_terminations"] == as_yaml(values["open_pins"]), cls.__name__
        assert run["max_passes"] == values["nbr_passes"], cls.__name__
        assert run["percent_error"] == values["percent_error"], cls.__name__
        assert run["renderer_options"] == {
            "x_buffer_width_mm": values["x_buffer_width_mm"],
            "y_buffer_width_mm": values["y_buffer_width_mm"],
            "wb_size": values["hfss_wire_bond_size"],
            "wb_threshold": values["hfss_wire_bond_threshold"],
            "wb_offset": values["hfss_wire_bond_offset"],
        }, cls.__name__
    rendered_with = [e["kwargs"] for e in events(session, "render_qiskit_metal")]
    assert rendered_with.count(NO_BRIDGES) == 3  # once per capacitance study

    # -- the scattering study: HFSS driven-modal
    values = scattering_values()
    (activated,) = events(session, "hfss.drivenmodal.activate_ansys_design")
    assert activated == {
        "design_name": mini_values["design_name"] + "_scattering",
        "solution_type": "drivenmodal",
    }
    (setup,) = events(session, "hfss.drivenmodal.add_setup")
    assert setup["min_passes"] == setup["max_passes"] == values["passes"]
    (rendered,) = events(session, "hfss.drivenmodal.render_design")
    assert rendered["selection"] == values["qiskit_component_names"]
    assert rendered["open_pins"] == as_yaml(values["open_pins"])
    assert rendered["port_list"] == as_yaml(values["port_list"])
    assert rendered["options"] == {
        "x_buffer_width_mm": values["x_buffer_width_mm"],
        "y_buffer_width_mm": values["y_buffer_width_mm"],
        "wb_size": values["hfss_wire_bond_size"],
        "wb_offset": values["hfss_wire_bond_offset"],
        "wb_threshold": values["hfss_wire_bond_threshold"],
    }
    (sweep,) = events(session, "hfss.drivenmodal.add_sweep")
    assert sweep["count"] == values["counts"]
    assert sweep["stop_ghz"] - sweep["start_ghz"] == pytest.approx(values["bandwidth"])
    # Centred on the eigenmode frequency of the component of interest.
    # Centred on the eigenmode frequency of component_of_interest (the
    # resonator, not the qubit).
    centre = (sweep["start_ghz"] + sweep["stop_ghz"]) / 2
    resonator = analysis._get_eigenmode_result(values["component_of_interest"])
    qubit = analysis._get_eigenmode_result(QUBIT)
    assert centre == pytest.approx(resonator["Freq. (GHz)"])
    assert centre != pytest.approx(qubit["Freq. (GHz)"])
    assert setup["freq_ghz"] == pytest.approx(centre)
    assert any(
        m["name"] == "fine_mesh"
        and m["objects"] == values["fine_mesh_names"]
        and m.get("MaxLength") == values["max_mesh_length"]
        for m in events(session, "hfss.modeler.mesh_length")
    ), "fine_mesh_names / max_mesh_length not meshed"


def test_the_physics_settings_of_a_capacitance_study_give_its_result(chip, tmp_path):
    """The settings no solver sees -- the mode, its frequency, the
    impedances, the resonator type and the names of the conductors --
    are what the study's result is worked out from."""
    folder = tmp_path / "study"
    analysis = chip.run(full_mini_study(scattering_parameters_studies=[]), folder)
    resonator = analysis.mini_study.capacitance_matrix_studies[2]
    values = resonator_decay_values()
    coupling = abs(
        resonator.capacitance_matrix_fF.loc[
            values["resonator_name"], values["waveguide_name"]
        ]
    )
    omega = 2 * np.pi * values["mode_freq_GHz"]
    expected = values["impedance_ohm"] ** 2 * omega**3 * coupling**2 / np.pi
    expected *= 1e-3 / (2 * np.pi) * 2  # GHz^3 fF^2; lambda_4: twice
    assert resonator.get_kappa_estimate() == pytest.approx(expected)
    # ``mode``: the parameter its result is stored as.
    kappas = analysis.optimization_results[-1]["capacitance_matrix"]
    assert kappas, "no capacitance results"
    params = analysis.optimization_results[-1]["system_optimized_params"]
    assert params[param(values["mode"], KAPPA)] == pytest.approx(expected)
    # Other values give another result: each is used.
    for name, other in (
        ("mode_freq_GHz", 7.0),
        ("impedance_ohm", 60),
        ("resonator_type", "lambda_2"),
    ):
        kept = getattr(resonator, name)
        setattr(resonator, name, other)
        assert resonator.get_kappa_estimate() != pytest.approx(expected), name
        setattr(resonator, name, kept)

    charge = analysis.mini_study.capacitance_matrix_studies[1]
    t1 = charge.get_t1_limit_due_to_decay_into_charge_line()
    charge_values = charge_line_values()
    assert params[
        param(charge_values["mode"], CHARGE_LINE_LIMITED_T1)
    ] == pytest.approx(t1)
    # The conductors it is worked out from, by name: other names give
    # another result, or none.
    for name, other in (
        ("mode_capacitance_name", charge_values["mode_capacitance_name"][:1]),
        ("ground_plane_capacitance_name", None),
        ("charge_line_capacitance_name", "no_such_conductor"),
    ):
        kept = getattr(charge, name)
        setattr(charge, name, other)
        try:
            changed = charge.get_t1_limit_due_to_decay_into_charge_line()
        except (KeyError, AssertionError, ValueError, IndexError, NotImplementedError):
            changed = None
        assert changed is None or changed != pytest.approx(t1), name
        setattr(charge, name, kept)
    for name, other in (
        ("mode_freq_GHz", 5.0),
        ("charge_line_impedance_Ohm", 75),
    ):
        kept = getattr(charge, name)
        setattr(charge, name, other)
        assert charge.get_t1_limit_due_to_decay_into_charge_line() != pytest.approx(
            t1
        ), name
        setattr(charge, name, kept)


def test_a_study_file_keeps_every_setting(chip):
    """The orchestrator writes each object to its study file
    (``dump_object``) and builds it from there (``load_object``): every
    setting comes back as given."""
    from qdesignoptimizer.orchestrator.backends import qdo_files as qf

    def through_the_file(obj):
        text = yaml.safe_dump(qf.dump_object(obj), sort_keys=False)
        return qf.load_object(yaml.safe_load(text))

    def same(given, kept, where):
        assert type(kept) is type(given), where
        for name in arguments(type(given)) - NOT_SETTINGS:
            value, back = getattr(given, name), getattr(kept, name)
            if hasattr(value, "__dict__") and not isinstance(value, type):
                same(value, back, f"{where}.{name}")
            elif isinstance(value, list) and value and hasattr(value[0], "__dict__"):
                assert len(back) == len(value), f"{where}.{name}"
                for k, (a, b) in enumerate(zip(value, back)):
                    same(a, b, f"{where}.{name}[{k}]")
            else:
                assert as_yaml(back) == as_yaml(value), f"{where}.{name}"

    # Every kind of study; surface properties apart (a MiniStudy refuses
    # them beside a scattering study).
    mini = full_mini_study()
    same(mini, through_the_file(mini), "MiniStudy")
    surfaces = build(
        MiniStudy, surface_properties=SurfaceProperties(**surface_values())
    )
    same(surfaces, through_the_file(surfaces), "MiniStudy")


def test_a_setting_changed_between_iterations_is_noted_where_it_is_solved(
    chip, tmp_path
):
    """``study.yaml`` says how the study began. A setting changed since --
    by QDO's ``update_*`` or on the object -- is solved with, and noted
    for each iteration that solves with it; one changed back is not."""
    folder = tmp_path / "study"
    analysis = chip.run(full_mini_study(), folder)  # iteration 1
    mini = analysis.mini_study
    analysis.update_nbr_passes(9)
    analysis.update_delta_f(0.02)
    analysis.update_nbr_passes_capacitance_ministudies(11)
    mini.scattering_parameters_studies[0].bandwidth = 0.35
    analysis.optimize_target({}, {})  # iteration 2
    analysis.update_nbr_passes(mini_study_values()["nbr_passes"])
    analysis.optimize_target({}, {})  # iteration 3

    def notes(where):
        lines = (folder / where / "notes.txt").read_text().splitlines()
        return [line for line in lines if "not as study.yaml says" in line]

    assert notes("eigenmode") == [
        "iteration 2: not as study.yaml says: delta_f: 0.0123 -> 0.02; "
        "nbr_passes: 4 -> 9",
        "iteration 3: not as study.yaml says: delta_f: 0.0123 -> 0.02",
    ]
    for number, cls in enumerate(
        (
            CapacitanceMatrixStudy,
            ModeDecayIntoChargeLineStudy,
            ResonatorDecayIntoWaveguideStudy,
        ),
        1,
    ):
        passes = VALUES[cls]()["nbr_passes"]
        assert notes(f"capacitance/{number}") == [
            f"iteration {n}: not as study.yaml says: nbr_passes: {passes} -> 11"
            for n in (2, 3)
        ], cls.__name__
    assert notes("scattering/1") == [
        f"iteration {n}: not as study.yaml says: bandwidth: 0.25 -> 0.35"
        for n in (2, 3)
    ]
    # study.yaml stays as the study began; the solver got the new values.
    assert recorded(folder / "eigenmode")["settings"]["nbr_passes"] == 4
    passes = [e["passes"] for e in events(chip.session, "hfss.eigenmode.analyze")]
    assert passes == [4, 9, 4]
    q3d = [e["max_passes"] for e in events(chip.session, "q3d.run")]
    assert q3d == [5, 6, 7, 11, 11, 11, 11, 11, 11]
    sweeps = events(chip.session, "hfss.drivenmodal.add_sweep")
    widths = [s["stop_ghz"] - s["start_ghz"] for s in sweeps]
    assert widths == pytest.approx([0.25, 0.35, 0.35])


def test_the_adjustment_rate_scales_each_step(chip, tmp_path):
    """``adjustment_rate`` r: the design variables move r of the way to
    what the step proposes (``new = r * proposed + (1 - r) * old``). The
    step is taken at the start of the second iteration, from the first's
    results -- the same for both rates."""
    proposed = {}
    for rate in (1.0, 0.7):
        chip.session.reset()
        mini = full_mini_study(
            adjustment_rate=rate,
            capacitance_matrix_studies=[],
            scattering_parameters_studies=[],
        )
        analysis = chip.run(mini, tmp_path / f"rate_{rate}")
        start = analysis.optimization_results[0]["design_variables"]
        analysis.optimize_target({}, {})
        proposed[rate] = analysis.optimization_results[-1]["design_variables"]
    moved = [
        name
        for name, value in proposed[1.0].items()
        if name in start and value != start[name]
    ]
    assert moved, "nothing tuned"
    for name in moved:
        old = parse_value_with_unit(start[name])[0]
        full = parse_value_with_unit(proposed[1.0][name])[0]
        part = parse_value_with_unit(proposed[0.7][name])[0]
        assert part == pytest.approx(0.7 * full + 0.3 * old, rel=1e-6), name


def test_the_result_files_say_what_their_numbers_are(chip, tmp_path):
    """Each capacitance result names its mode, the frequency it was worked
    out at beside the simulated one, and whether a scattering fit replaces
    its kappa; the scattering result its sweep step and solver setup; the
    eigenmode its setup as read back."""
    folder = tmp_path / "study"
    mini = full_mini_study()
    analysis = chip.run(mini, folder)
    number, resonator_study = next(
        (k, s)
        for k, s in enumerate(mini.capacitance_matrix_studies, 1)
        if getattr(s, "mode", None) is not None
        and s.get_decay_parameter_type() == KAPPA
    )
    plain = json.loads((folder / "capacitance" / "1" / "result_1.json").read_text())
    assert "mode" not in plain  # a plain matrix study: of no mode
    result = json.loads(
        (folder / "capacitance" / str(number) / "result_1.json").read_text()
    )
    assert result["mode"] == str(resonator_study.mode)
    assert result["mode_freq_GHz"] == pytest.approx(resonator_study.mode_freq_GHz)
    simulated = analysis._get_eigenmode_result(resonator_study.mode)["Freq. (GHz)"]
    assert result["simulated_mode_freq_GHz"] == pytest.approx(simulated)
    scattered = [
        k
        for k, s in enumerate(mini.scattering_parameters_studies, 1)
        if s.component_of_interest == resonator_study.mode
    ]
    if scattered:
        assert result["replaced_by"] == f"scattering/{scattered[0]}"
    else:
        assert result["used"].startswith("yes")

    scattering = mini.scattering_parameters_studies[0]
    sweep = json.loads((folder / "scattering" / "1" / "result_1.json").read_text())
    assert sweep["step_kHz"] == pytest.approx(
        scattering.bandwidth * 1e6 / (scattering.counts - 1)
    )
    assert sweep["solver_setup"]["max_passes"] == scattering.passes
    assert sweep["solver_setup"]["sweep"]["count"] == scattering.counts

    setup = json.loads((folder / "eigenmode" / "solver_setup_1.json").read_text())
    assert setup["n_modes"] == len(mini.modes)
    assert setup["passes"] == mini.nbr_passes


def _comparable(results: list) -> str:
    """An analysis' iterations as text, without the output folder's own
    numbering."""
    import pandas as pd

    def plain(value):
        if isinstance(value, (pd.DataFrame, pd.Series)):
            return value.to_json()
        if isinstance(value, dict):
            return {str(k): plain(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [plain(v) for v in value]
        return repr(value)

    return json.dumps(
        [
            plain({k: v for k, v in r.items() if k != "output_iteration"})
            for r in results
        ],
        sort_keys=True,
    )


def test_an_output_folder_changes_no_result(chip, tmp_path):
    """Two iterations of every kind of study, with and without an output
    folder: the same results and design variables -- the pictures, field
    plots and records it adds change nothing QDO computes."""
    runs = {}
    for folder in (None, tmp_path / "study"):
        chip.session.reset()
        analysis = chip.run(full_mini_study(), folder)
        analysis.optimize_target({}, {})
        runs[folder is None] = (
            _comparable(analysis.optimization_results),
            dict(analysis.design.variables),
        )
    assert runs[True] == runs[False]
    assert len(json.loads(runs[True][0])) == 2


def test_a_later_kappa_study_of_the_same_mode_is_the_one_used(chip, tmp_path):
    """Two capacitance studies work out one mode's kappa, and no
    scattering study fits it: the later one's is kept, and the earlier
    one's result says so."""
    folder = tmp_path / "study"
    first = build(ResonatorDecayIntoWaveguideStudy)
    second = build(ResonatorDecayIntoWaveguideStudy)
    mini = full_mini_study(
        capacitance_matrix_studies=[first, second], scattering_parameters_studies=[]
    )
    analysis = chip.run(mini, folder)
    one, two = (
        json.loads((folder / "capacitance" / str(k) / "result_1.json").read_text())
        for k in (1, 2)
    )
    assert one["replaced_by"] == "capacitance/2" and one["used"].startswith("no")
    assert "replaced_by" not in two and two["used"].startswith("yes")
    kept = analysis.optimization_results[-1]["system_optimized_params"]
    assert kept[param(first.mode, KAPPA)] == pytest.approx(two["kappa_Hz"])


def test_the_notes_a_reader_needs_are_written(chip, tmp_path, caplog):
    """A capacitance study worked out far from the simulated frequency, a
    scattering model pictured as the eigenmode's, and scattering skipped
    without eigenmodes. (The faked sweep has no resonance to fit: the
    coarse-sweep warning and the replaced kappa are tested in
    tests/test_sim_scattering_parameters.py.)"""
    folder = tmp_path / "study"
    chip.run(full_mini_study(), folder)
    results = [
        json.loads(p.read_text())
        for p in sorted((folder / "capacitance").glob("*/result_1.json"))
    ]
    far = [r for r in results if "simulated_mode_freq_GHz" in r]
    assert far
    for result in far:
        off = result["mode_freq_GHz"] / result["simulated_mode_freq_GHz"] - 1
        assert ("note" in result) == (abs(off) > 0.02), result
    # The same picture: noted.
    from qdesignoptimizer import study_outputs

    (folder / "a.png").write_bytes(b"x")
    (folder / "b.png").write_bytes(b"x")
    (folder / "c.png").write_bytes(b"y")
    assert study_outputs.same_file(str(folder / "a.png"), str(folder / "b.png"))
    assert not study_outputs.same_file(str(folder / "a.png"), str(folder / "c.png"))
    assert not study_outputs.same_file(str(folder / "a.png"), None)

    # Without eigenmodes: each iteration says the scattering study was skipped.
    skipped = tmp_path / "skipped"
    chip.session.reset()
    chip.run(full_mini_study(run_capacitance_studies_only=True), skipped)
    assert (
        "skipped, it needs the eigenmode solve"
        in (skipped / "scattering" / "1" / "notes.txt").read_text()
    )
