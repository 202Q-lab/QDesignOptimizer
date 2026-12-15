"""The conductors a capacitance study names, against the drawn design."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from qdesignoptimizer.orchestrator.app import template_edit
from qdesignoptimizer.orchestrator.app.queue_state import Bridge, GuiError
from qdesignoptimizer.orchestrator.backends import qdo_conductors
from qdesignoptimizer.orchestrator.backends.qdo import MINISTUDY, QDOBackend
from qdesignoptimizer.orchestrator.engine.project import Project

from .test_qdo_backend import TinyProject
from .test_study_check import _kappa, _t1
from .test_template_edit import MINI, _fields, _save

_LINEWIDTH = """\
inputs: {n: [1, 2]}
class: qdesignoptimizer.design_analysis_types:MiniStudy
args:
  qiskit_component_names: ["res_{n}", "tee_{n}"]
  port_list: []
  open_pins: []
  modes: ["resonator_{n}"]
  run_capacitance_studies_only: true
  capacitance_matrix_studies:
  - class: qdesignoptimizer.sim_capacitance_matrix:ResonatorDecayIntoWaveguideStudy
    args:
      mode: "resonator_{n}"
      mode_freq_GHz: 6.5
      resonator_name: "second_cpw_tee_{n}"
      waveguide_name: "prime_cpw_tee_{n}"
      impedance_ohm: 50
      qiskit_component_names: ["res_{n}", "tee_{n}"]
      open_pins:
      - ["res_{n}", end]
      - ["tee_{n}", prime_start]
      - ["tee_{n}", prime_end]
      resonator_type: lambda_4
"""


@pytest.fixture(scope="module")
def chip():
    """Two resonators, each joined to its own tee."""
    from qiskit_metal.designs.design_planar import DesignPlanar
    from qiskit_metal.qlibrary.couplers.coupled_line_tee import CoupledLineTee
    from qiskit_metal.qlibrary.terminations.open_to_ground import OpenToGround
    from qiskit_metal.qlibrary.tlines.straight_path import RouteStraight

    design = DesignPlanar({}, True)
    design.overwrite_enabled = True
    for n in (1, 2):
        x = f"{3 * n}mm"
        CoupledLineTee(design, f"tee_{n}", options={"pos_x": x, "pos_y": "0mm"})
        OpenToGround(
            design,
            f"otg_{n}",
            options={"pos_x": x, "pos_y": "-2mm", "orientation": -90},
        )
        pins = {
            "start_pin": {"component": f"tee_{n}", "pin": "second_end"},
            "end_pin": {"component": f"otg_{n}", "pin": "open"},
        }
        RouteStraight(design, f"res_{n}", options={"pin_inputs": pins})
    return design


def test_metal_that_touches_is_one_conductor(chip):
    assert qdo_conductors.conductors(chip, ["res_1", "tee_1"]) == [
        ["prime_cpw_tee_1"],
        ["second_cpw_tee_1", "trace_res_1"],
    ]
    # Not joined: one each, whatever is drawn elsewhere on the chip.
    assert qdo_conductors.conductors(chip, ["res_1", "tee_2"]) == [
        ["prime_cpw_tee_2"],
        ["second_cpw_tee_2"],
        ["trace_res_1"],
    ]


def test_it_is_not_known_without_a_drawn_design(chip):
    assert qdo_conductors.conductors(chip, ["nothing"]) is None
    assert qdo_conductors.conductors(SimpleNamespace(components={}), ["a"]) is None


def test_the_names_a_study_gives_are_checked_against_them():
    nets = [["prime_cpw_tee_1"], ["second_cpw_tee_1", "trace_res_1"]]

    def problems(**changed):
        given = {
            "qiskit_component_names": ["res_1", "tee_1"],
            "resonator_name": "second_cpw_tee_1",
            "waveguide_name": "prime_cpw_tee_1",
        }
        return qdo_conductors.problems(_kappa(**{**given, **changed}), nets)

    assert problems() == []
    # Which of the pieces names the conductor is Ansys's to say.
    assert problems(resonator_name="trace_res_1") == []
    assert problems(waveguide_name="primee_cpw_tee_1") == [
        "waveguide_name: the model has no conductor 'primee_cpw_tee_1' "
        "(did you mean prime_cpw_tee_1?)"
    ]
    assert problems(waveguide_name="xyz") == [
        "waveguide_name: the model has no conductor 'xyz' "
        "(it has prime_cpw_tee_1, second_cpw_tee_1)"
    ]
    (same,) = problems(waveguide_name="trace_res_1")
    assert "are one conductor: they touch in the model" in same


def test_the_ground_plane_is_always_there():
    pads = ["pad_bot_name_qubit_1_", "pad_top_name_qubit_1_"]
    assert (
        qdo_conductors.problems(_t1(), [[pads[0]], [pads[1]], ["trace_name_line_1_"]])
        == []
    )


@pytest.fixture
def bridge(tmp_path, chip):
    made = TinyProject(tmp_path)
    made.subjects = {}
    made.design = lambda: chip
    (tmp_path / "ministudies" / "X_freq.yaml").unlink()
    (tmp_path / "ministudies" / "linewidth.yaml").write_text(_LINEWIDTH, "utf-8")
    (tmp_path / "opt_targets" / "resonators.yaml").write_text("targets: []\n")
    (tmp_path / "template_inputs.yaml").write_text("R1: One\nR2: Two\n")
    made.parameter_targets = lambda: {
        f"resonator_{n}_{kind}": 5e9 for n in (1, 2) for kind in ("freq", "kappa")
    }
    return Bridge(project=Project(QDOBackend(made)))


def test_a_template_with_a_misspelt_conductor_is_not_saved(bridge):
    page = bridge.template_page("R1.linewidth")
    assert page["stopped"] == ""
    # Picked by key, one name for each conductor.
    choice = page["edit"]["choices"]["ministudy"][
        ("args", "capacitance_matrix_studies", 0, "args", "waveguide_name")
    ]
    assert choice["what"] == "conductor" and not choice["multi"]
    assert [o["value"] for o in choice["options"]][:2] == [
        "prime_cpw_tee_{n}",
        "second_cpw_tee_{n}",
    ]
    drafts = template_edit.drafts(page)
    assert "pick a conductor ..." in str(template_edit.form(MINI, drafts[MINI]))
    typed = _fields(MINI, drafts[MINI], waveguide_name="primee_cpw_tee_{n}")
    with pytest.raises(GuiError, match=r"did you mean prime_cpw_tee_1\?"):
        _save(bridge, "R1.linewidth", drafts[MINI], typed)


def test_a_study_picks_and_checks_them_too(bridge):
    bridge.make_study("R1.linewidth", {"": "R1"})
    project = bridge.project
    (job_id,) = project.hold.ids()
    folder = project.hold.folder(job_id)
    assert project.problems(job_id, deep=True, folder=folder) == []
    path = folder / MINISTUDY
    text = path.read_text("utf-8")
    path.write_text(text.replace("prime_cpw_tee_1", "prime_tee_1"), "utf-8")
    (problem,) = project.problems(job_id, deep=True, folder=folder)
    assert "waveguide_name: the model has no conductor 'prime_tee_1'" in problem
    spec = bridge.file_spec(f"@hold/{job_id}", MINISTUDY)
    values = [o["value"] for c in spec["choices"].values() for o in c["options"]]
    assert "prime_cpw_tee_1" in values and "trace_res_1" not in values


def test_a_pin_left_shorted_grounds_its_conductor(chip):
    """A pin on a named conductor that is neither open nor joined inside
    the model runs it into the ground plane."""
    both = ["second_cpw_tee_1", "prime_cpw_tee_1"]
    every = [["res_1", "end"], ["tee_1", "prime_start"], ["tee_1", "prime_end"]]

    def shorted(opened, names=both, components=("res_1", "tee_1")):
        return qdo_conductors.shorted(chip, list(components), opened, names)

    assert shorted(every) == []
    # The resonator's far end is on the resonator's conductor, the feedline's
    # ends on the feedline's; the tee's second_end joins the resonator.
    assert shorted([]) == [
        ("second_cpw_tee_1", "res_1", "end"),
        ("prime_cpw_tee_1", "tee_1", "prime_start"),
        ("prime_cpw_tee_1", "tee_1", "prime_end"),
    ]
    assert shorted(every[:1], names=["trace_res_1"]) == []
    # Without the resonator the tee's own end is a cut, and shorted too.
    assert shorted([], names=["second_cpw_tee_1"], components=["tee_1"]) == [
        ("second_cpw_tee_1", "tee_1", "second_end")
    ]
    # The ground plane, and a conductor the model does not have.
    assert shorted([], names=["ground_main_plane", "nothing"]) == []
    assert qdo_conductors.shorted(SimpleNamespace(components={}), ["a"], [], both) == []


def test_a_study_with_a_grounded_conductor_is_refused(bridge):
    bridge.make_study("R1.linewidth", {"": "R1"})
    project = bridge.project
    (job_id,) = project.hold.ids()
    folder = project.hold.folder(job_id)
    path = folder / MINISTUDY
    text = path.read_text("utf-8")
    assert "prime_end" in text
    path.write_text(text.replace("prime_end", "prime_start"), "utf-8")
    (problem,) = project.problems(job_id, deep=True, folder=folder)
    assert "capacitance study 1: conductor 'prime_cpw_tee_1' is grounded" in problem
    assert "Add [tee_1, prime_end] to its open_pins" in problem


def test_a_capacitance_target_of_no_conductor_is_told(bridge):
    bridge.make_study("R1.linewidth", {"": "R1"})
    project = bridge.project
    (job_id,) = project.hold.ids()
    folder = project.hold.folder(job_id)
    target = {
        "target_param_type": "capacitance",
        "involved_modes": ["prime_cpw_tee_1", "second_cpww_tee_1"],
        "design_var": "design_var_gap",
        "design_var_constraint": {"larger_than": "1um", "smaller_than": "9um"},
        "prop_to": "1 / v['design_var_gap']",
    }
    (folder / "opt_targets.yaml").write_text(json.dumps({"targets": [target]}))
    found = project.problems(job_id, deep=True, folder=folder)
    assert any("no conductor 'second_cpww_tee_1'" in p for p in found)
    assert not any("no conductor 'prime_cpw_tee_1'" in p for p in found)


_OFF = """\
  - active: false
    class: qdesignoptimizer.sim_capacitance_matrix:ResonatorDecayIntoWaveguideStudy
    args:
      mode: "resonator_{n}"
      mode_freq_GHz: "=p['resonator_{n}_freq'] / 1e9"
      resonator_name: "second_cpw_tee_{n}"
      waveguide_name: "prime_cpw_tee_{n}"
      impedance_ohm: 75
      qiskit_component_names: ["res_{n}", "tee_{n}"]
      open_pins:
      - ["res_{n}", end]
      - ["tee_{n}", prime_start]
      - ["tee_{n}", prime_end]
"""


def test_a_chained_study_switched_off_stays_in_its_template(bridge):
    """A template with a chained study switched off keeps it, its
    placeholders and its ``=`` values, in the study queued from it and
    when its page is saved."""
    import yaml

    root = bridge.project.backend.project.root
    path = root / "ministudies" / "linewidth.yaml"
    text = path.read_text("utf-8").replace(
        "mode_freq_GHz: 6.5", "mode_freq_GHz: \"=p['resonator_{n}_freq'] / 1e9\""
    )
    path.write_text(text.rstrip("\n") + "\n" + _OFF, "utf-8")

    bridge.make_study("R1.linewidth", {"": "R1"})
    (job_id,) = bridge.project.hold.ids()
    queued = yaml.safe_load(
        (bridge.project.hold.folder(job_id) / MINISTUDY).read_text("utf-8")
    )
    on, off = queued["args"]["capacitance_matrix_studies"]
    assert on["args"]["mode_freq_GHz"] == "=p['resonator_1_freq'] / 1e9"
    assert off["active"] is False and off["args"]["impedance_ohm"] == 75

    page = bridge.template_page("R1.linewidth")
    assert page["stopped"] == ""
    drafts = template_edit.drafts(page)
    typed = _fields(MINI, drafts[MINI], nbr_passes=9)
    _save(bridge, "R1.linewidth", drafts[MINI], typed)
    saved = yaml.safe_load(path.read_text("utf-8"))
    on, off = saved["args"]["capacitance_matrix_studies"]
    assert on["args"]["mode"] == "resonator_{n}"
    assert on["args"]["mode_freq_GHz"] == "=p['resonator_{n}_freq'] / 1e9"
    assert on["args"]["resonator_name"] == "second_cpw_tee_{n}"
    assert off["active"] is False and off["args"]["mode"] == "resonator_{n}"
