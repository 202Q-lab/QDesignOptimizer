"""Template + input = study: ``template_inputs.yaml``, the GUI's list of
them, and the one picked when a study is made from a template."""

from __future__ import annotations

import json

import pytest

from qdesignoptimizer.orchestrator.app import layout, template_inputs
from qdesignoptimizer.orchestrator.app.queue_state import Bridge, GuiError
from qdesignoptimizer.orchestrator.backends import qdo_files as qf
from qdesignoptimizer.orchestrator.backends.qdo import QDOBackend
from qdesignoptimizer.orchestrator.backends.qdo_templates import (
    dump_inputs,
    load_inputs,
    read_inputs,
)
from qdesignoptimizer.orchestrator.engine.job import parse_job
from qdesignoptimizer.orchestrator.engine.project import Project

from .helpers import make_project
from .test_qdo_backend import TinyProject

_RES = """
class: qdesignoptimizer.design_analysis_types:MiniStudy
args:
  qiskit_component_names: ["res_{n}"]
  port_list: []
  open_pins: []
  modes: ["resonator_{n}"]
  delta_f: 0.1
"""
_COUPLER = _RES.replace("res_{n}", "coupler_{a}to{b}").replace(
    "resonator_{n}", "coupler_{a}to{b}"
)


@pytest.fixture
def qdo(tmp_path):
    """Resonators 1 and 2 in the design, 3 only in the list; a coupler
    template beside the resonators'."""
    root = tmp_path / "tiny"
    root.mkdir()
    made = TinyProject(root)
    made.subjects = {}
    (root / "ministudies" / "res.yaml").write_text(_RES)
    (root / "ministudies" / "coupler.yaml").write_text(_COUPLER)
    (root / "template_inputs.yaml").write_text(
        "R1: Resonator 1\nR2: Resonator 2\nR3: Resonator 3\n"
        "C12: {label: Coupler, values: {a: 1, b: 2}}\n"
    )
    made.components = {
        name: {"start", "end"} for name in ("res_x", "res_1", "res_2", "coupler_1to2")
    }
    return made


@pytest.fixture
def tiny(qdo):
    return Project(QDOBackend(qdo))


@pytest.fixture
def bridge(tiny):
    return Bridge(project=tiny)


def _rows(bridge):
    view = bridge.inputs_view()
    return view["rows"], view["before"]


def test_the_number_in_the_name_is_n():
    found, problems = read_inputs(
        {"Q1": "Qubit 1", "chip": None, "c_1to2": {"values": {"a": 1}}, "Q07": {}}
    )
    assert not problems
    assert found == {
        "Q1": {"label": "Qubit 1", "values": {"n": 1}},
        "chip": {"label": "chip", "values": {}},
        "c_1to2": {"label": "c_1to2", "values": {"a": 1}},
        "Q07": {"label": "Q07", "values": {"n": 7}},
    }


def test_what_is_written_reads_back_the_same(tmp_path):
    items = {
        "Q1": {"label": "Qubit 1", "values": {"n": 1}},
        "Q2": {"label": "Q2", "values": {"n": 5, "side": "left"}},
    }
    path = tmp_path / "template_inputs.yaml"
    path.write_text(dump_inputs(items), "utf-8")
    assert "Q1: Qubit 1\n" in path.read_text("utf-8")  # n is in the name
    assert load_inputs(path) == (items, [])
    path.write_text(dump_inputs({}), "utf-8")
    assert load_inputs(path) == ({}, [])


@pytest.mark.parametrize(
    "data",
    [
        ["Q1"],
        {"Q.1": "a dot"},
        {"Q1": {"lable": "x"}},
        {"Q1": {"values": [1]}},
        {"Q1": {"values": {"subject": "x"}}},
        {"Q1": {"values": {"a b": 1}}},
        {"Q1": {"values": {"a": [1]}}},
    ],
)
def test_a_bad_entry_is_said_and_left_out(data):
    found, problems = read_inputs(data)
    assert found == {} and len(problems) == 1


def test_each_template_makes_a_study_of_every_input_it_fits(tiny):
    catalog = tiny.backend.catalog()
    made = {t.key: (t.template, t.blanks) for t in catalog.tasks}
    assert made == {
        "X_freq": ("", ()),
        "R1.res": ("res", ("n",)),
        "R2.res": ("res", ("n",)),
        "R3.res": ("res", ("n",)),
        "C12.coupler": ("coupler", ("a", "b")),
        "C12.res": ("res", ("n",)),
    }
    assert catalog.subjects_file == "template_inputs.yaml"
    assert tiny.backend.misfits() == {
        "R3.res": "the design has no res_3",
        "C12.res": "the design has no res_12",
    }


def test_a_template_is_listed_once_and_asks_for_its_input(bridge):
    snap = bridge.snapshot()
    parts = layout.browser_parts(snap, {"kind": "template", "key": "R2.res"})
    assert parts["title_templates"].endswith("(3)")  # res, coupler, X_freq
    assert parts["title_subjects"].lower() == "template inputs (4)"
    assert "R1 / R2" in str(parts["templates"])
    (choices,) = bridge.input_choices("R1.res")["inputs"]
    # Every one is shown; those that do not fit say why.
    assert [(o["value"], o["disabled"]) for o in choices["options"]] == [
        ("R1", False),
        ("R2", False),
        ("R3", True),
        ("C12", True),
    ]
    assert "the design has no res_3" in choices["options"][2]["label"]
    assert choices["value"] is None
    # One that a single number does not fill in asks for each input.
    coupler = bridge.input_choices("C12.coupler")["inputs"]
    assert [(i["name"], i["value"], len(i["options"])) for i in coupler] == [
        ("a", "1", 1),
        ("b", "2", 1),
    ]
    assert bridge.input_choices("X_freq") is None


def test_a_study_from_a_template_needs_its_inputs(bridge):
    for picked, why in (
        ("", "needs a value for n"),
        ("C12", "the design has no res_12"),
        ("R3", "the design has no res_3"),
        ("R9", "the design has no res_9"),
        ("R 9", "letters, digits"),
        ("left", "no value for n"),
    ):
        with pytest.raises(GuiError, match=why):
            bridge.study_of("R1.res", {"": picked})
    with pytest.raises(GuiError, match="needs a value for b"):
        bridge.study_of("C12.coupler", {"a": "1"})
    assert bridge.study_of("X_freq", {}) == ("X_freq", None)
    assert bridge.study_of("C12.coupler", {"a": "1", "b": "2"}) == (
        "C12.coupler",
        None,
    )
    key, made = bridge.make_study("R1.res", {"": "R2"})
    assert bridge.details("hold", key)["job"]["study"] == "R2.res" and not made


def test_what_is_written_is_made_with_the_study(bridge, tiny, qdo):
    qdo.components = {**qdo.components, "res_4": {"start"}, "coupler_2to3": {"start"}}
    option = bridge.written_option("R1.res", "input:", "4")
    assert option["label"] == "4  (new: n4)"
    # C12 starts with another letter: no telling what 4 is called.
    assert option["value"] == "n4" and not option["disabled"]
    assert bridge.written_option("R1.res", "input:", "R9")["disabled"]
    assert bridge.written_option("R1.res", "input:", "1") is None  # it is R1
    assert bridge.written_option("R1.res", "input:", " ") is None
    key, made = bridge.make_study("R1.res", {"": "R4"}, campaign="tune_4")
    assert made == "added R4 to template_inputs.yaml; made campaign tune_4"
    job = bridge.details("hold", key)["job"]
    assert job["study"] == "R4.res"
    assert [c.key for c in tiny.campaigns()] == ["tune_4"]
    key, made = bridge.make_study("C12.coupler", {"a": "2", "b": "3"})
    assert made == "added a2_b3 to template_inputs.yaml"
    values = {s.key: s.values for s in tiny.backend.catalog().subjects}
    assert values["a2_b3"] == {"a": 2, "b": 3}
    # There now: the next one uses it.
    assert bridge.make_study("C12.coupler", {"a": "2", "b": "3"})[1] == ""


def test_a_study_that_is_not_made_leaves_no_input_behind(bridge, qdo, tiny):
    qdo.components = {**qdo.components, "res_4": {"start"}}
    text = (qdo.root / "template_inputs.yaml").read_text("utf-8")
    with pytest.raises(GuiError, match="lower-case"):
        bridge.make_study("R1.res", {"": "R4"}, campaign="Not A Name")
    assert "R4" not in [s.key for s in tiny.backend.catalog().subjects]
    assert "R4" not in text and not tiny.hold.ids()


def test_a_number_is_named_like_the_others():
    assert template_inputs.key_of("3", ["R1", "R2", "chip"]) == "R3"
    assert template_inputs.key_of("3", ["R1", "Q2"]) == "n3"
    assert template_inputs.key_of("3", []) == "n3"
    assert template_inputs.key_of("left", ["R1"]) == "left"


def test_the_form_s_fields_are_those_of_the_template(bridge):
    def drawn(key):
        return str(template_inputs.input_fields(bridge.input_choices(key)))

    assert "'name': 'input:'" in drawn("R1.res") and "Code('n')" in drawn("R1.res")
    assert "'name': 'input:a'" in drawn("C12.coupler")
    assert "'name': 'input:b'" in drawn("C12.coupler")
    none = drawn("X_freq")
    assert "disabled=True" in none and "placeholder='None'" in none


def _list(qdo):
    return qdo.root / "template_inputs.yaml"


def _limit(qdo, text, name="res"):
    path = qdo.root / "ministudies" / f"{name}.yaml"
    path.write_text(text + path.read_text("utf-8"), "utf-8")


def test_a_template_lists_the_values_its_inputs_take(bridge, tiny, qdo):
    """``inputs: {n: [1, 4]}``: the studies it makes, and what is offered."""
    qdo.components = {**qdo.components, "res_4": {"start"}}
    _limit(qdo, "inputs: {n: [1, 4]}\n")
    keys = [t.key for t in tiny.backend.catalog().tasks if t.template == "res"]
    assert keys == ["R1.res", "n4.res"]  # 4: known from the template
    (n,) = bridge.input_choices("R1.res")["inputs"]
    assert n["key"] == "n" and not n["write"]
    assert [(o["value"], o["label"], o["disabled"]) for o in n["options"]] == [
        ("R1", "1  (R1: Resonator 1)", False),
        ("n4", "4  (n4)", False),
    ]
    for other in ("R2", "R9"):
        with pytest.raises(GuiError, match="n is 1 or 4 in this template"):
            bridge.study_of("R1.res", {"": other})
    # It is not part of the study made from it.
    bridge.make_study("R1.res", {"": "n4"})
    (job,) = (tiny.hold.folder(i) for i in tiny.hold.ids())
    assert "inputs" not in (job / "ministudy.yaml").read_text("utf-8")
    # Nor does a template input that is not one of them list the template.
    view = bridge.inputs_view()
    row = {"name": "R2", "label": "", "values": ""}
    fits = template_inputs.fits_cell(row, view["templates"], {}, view["before"], True)
    assert "'res'" not in str(fits)


@pytest.mark.parametrize(
    "listed, component, shown",
    [("[R1, R2]", "res_{branch}", "R1"), ("[1, 2]", "res_R{branch}", "1")],
)
def test_a_template_names_its_input_itself(bridge, tiny, qdo, listed, component, shown):
    """``{branch}`` is the template input's name or number, as ``inputs`` lists
    it; in the opt targets too."""
    qdo.components = {"res_R1": {"start"}}
    text = _RES.replace("res_{n}", component).replace("{n}", "{branch}")
    path = qdo.root / "ministudies" / "res.yaml"
    path.write_text(f"inputs: {{branch: {listed}}}{text}", "utf-8")
    keys = [t.key for t in tiny.backend.catalog().tasks if t.template == "res"]
    assert keys == ["R1.res", "R2.res"]
    (branch,) = bridge.input_choices("R1.res")["inputs"]
    assert (branch["name"], branch["key"], branch["value"]) == ("", "branch", "R1")
    assert branch["options"][0]["label"].startswith(f"{shown}  (")
    assert "the design has no res_R2" in branch["options"][1]["label"]
    with pytest.raises(GuiError, match="needs a value for branch"):
        bridge.study_of("R1.res", {})
    with pytest.raises(GuiError, match="branch is .* in this template"):
        bridge.study_of("R1.res", {"": "R3"})
    bridge.make_study("R1.res", {"": "R1"})
    (job,) = (tiny.hold.folder(i) for i in tiny.hold.ids())
    assert "res_R1" in (job / "ministudy.yaml").read_text("utf-8")
    view = bridge.inputs_view()
    for name, fits in (("R1", True), ("R3", False)):
        row = {"name": name, "label": "", "values": ""}
        cell = template_inputs.fits_cell(
            row, view["templates"], {}, view["before"], True
        )
        assert ("'res'" in str(cell)) is fits


def test_a_template_written_out_shares_the_name_for_the_targets(tiny, qdo):
    """The opt targets say ``{branch}``; a file without blanks is of R1 all
    the same. What two templates call the same differently is neither's."""
    folder = qdo.root / "ministudies"
    text = _RES.replace("{n}", "{branch}")
    (folder / "res.yaml").write_text("inputs: {branch: [1, 2]}" + text, "utf-8")
    (folder / "R1_full.yaml").write_text(_RES.replace("{n}", "1"), "utf-8")
    (folder / "R3_full.yaml").write_text(_RES.replace("{n}", "3"), "utf-8")
    made = tiny.backend.templates()
    assert made["R1.full"].values == {"branch": 1, "n": 1}
    assert made["R3.full"].values == {"n": 3}  # not one of them
    (folder / "other.yaml").write_text("inputs: {branch: [R1]}" + text, "utf-8")
    made = tiny.backend.templates()
    assert made["R1.full"].values == {"n": 1}


def test_each_of_several_inputs_has_its_own_values(bridge, qdo):
    qdo.components = {**qdo.components, "coupler_2to2": {"start"}}
    _limit(qdo, "inputs: {a: [1, 2]}\n", "coupler")
    a, b = bridge.input_choices("C12.coupler")["inputs"]
    assert [o["value"] for o in a["options"]] == ["1", "2"] and not a["write"]
    assert [o["value"] for o in b["options"]] == ["2"] and b["write"]
    with pytest.raises(GuiError, match="a is 1 or 2"):
        bridge.study_of("C12.coupler", {"a": "3", "b": "2"})
    study, row = bridge.study_of("C12.coupler", {"a": "2", "b": "2"})
    assert study == "a2_b2.coupler" and row["values"] == "a: 2, b: 2"


@pytest.mark.parametrize(
    "text, why",
    [
        ("inputs: [1, 2]\n", "lists the values of each"),
        ("inputs: {n: 1}\n", "lists the values of each"),
        ("inputs: {n: []}\n", "lists the values of each"),
        ("inputs: {m: [1]}\n", "'m'. is not in the template"),
    ],
)
def test_bad_inputs_are_said(tiny, qdo, text, why):
    import re

    _limit(qdo, text)
    tiny.backend.catalog()
    assert any(re.search(why, p) for p in tiny.backend.catalog_problems)


@pytest.mark.parametrize(
    "listed, studies",
    [
        ("{branch: [R1, R2]}", ["R1.res", "R2.res"]),
        ("{branch: [1, 2]}", ["branch1.res", "branch2.res"]),
        ("{branch: [R1, 2]}", ["R1.res", "R2.res"]),
    ],
)
def test_a_templates_own_list_of_inputs_is_enough(bridge, tiny, qdo, listed, studies):
    """No ``template_inputs.yaml``: the templates say what they take."""
    (qdo.root / "template_inputs.yaml").unlink()
    (qdo.root / "ministudies" / "coupler.yaml").unlink()
    path = qdo.root / "ministudies" / "res.yaml"
    path.write_text(f"inputs: {listed}{_RES.replace('{n}', '{branch}')}", "utf-8")
    keys = [t.key for t in tiny.backend.catalog().tasks if t.template]
    assert keys == studies
    assert tiny.backend.catalog_problems == []
    # With a word on one, that one is in the file; the others stay known.
    view = bridge.inputs_view()
    names = [r["name"] for r in view["rows"]]
    assert [f"{n}.res" for n in names] == studies
    view["rows"][0]["label"] = "The first"
    bridge.save_inputs(view["rows"], view["before"])
    assert f"{names[0]}: The first" in _list(qdo).read_text("utf-8")
    view = bridge.inputs_view()
    bridge.save_inputs(view["rows"][:1], view["before"])
    assert [r["name"] for r in bridge.inputs_view()["rows"]] == names


def test_a_template_changed_meanwhile_is_not_saved_over(bridge, qdo):
    rows, before = _rows(bridge)
    _limit(qdo, "inputs: {n: [1, 4]}\n")
    with pytest.raises(GuiError, match="a template was changed meanwhile"):
        bridge.save_inputs(rows, before)


def test_a_study_queued_as_a_subsystem_is_still_read():
    words = QDOBackend.words
    for key in ("subsystem", "subject", "input"):
        job = parse_job({"id": "x", "study": "R1.res", key: "R1"}, words)
        assert job.subject == "R1" and job.to_raw(words)["input"] == "R1"


def test_the_templates_page_is_the_templates(bridge):
    snap = bridge.snapshot()
    view = bridge.template_view("R2.res")
    assert view["name"] == "res" and "R2" not in view["summary"]
    for form in (layout.template_view(view), layout.new_study_view(snap)):
        assert "new-study-inputs" in str(form)
    title, _ = layout.details_title({"kind": "template", "key": "R2.res"}, snap)
    assert "template res" in str(title)


def _page(tiny, key="R1.res"):
    page = tiny.backend.template_page(key)
    rows = {
        kind: {r["name"]: r for r in page[kind]} for kind in ("parameters", "variables")
    }
    return page, rows["parameters"], rows["variables"]


def _targets_of_n(qdo):
    """A resonator's target by QDO's helper and one written out, for {n},
    of a study with a port, so with a linewidth."""
    (qdo.root / "ministudies" / "res.yaml").write_text(
        _RES.replace("port_list: []", 'port_list: [["res_{n}", start, 50]]')
    )
    (qdo.root / "opt_targets" / "resonators.yaml").write_text(
        """
targets:
- name: "R{n}_freq"
  helper: qdesignoptimizer.utils.optimization_targets:get_opt_target_res_freq_via_length
  args: {resonator: "resonator_{n}"}
- name: "R{n}_kappa"
  target_param_type: kappa
  simulation: eigenmode
  involved_modes: ["resonator_{n}"]
  design_var: "design_var_gap_{n}"
  design_var_constraint: {larger_than: 1um, smaller_than: 9um}
  prop_to: "v['design_var_gap_{n}'] * p['resonator_{n}_freq']"
  independent_target: true
""",
        "utf-8",
    )
    qdo.design_variables_file.write_text(
        json.dumps(
            {
                "design_var_length_resonator_1": "4mm",
                "design_var_length_resonator_2": "5mm",
                "design_var_width_1": "10um",
                "design_var_width_2": "20um",
                "design_var_bond": "1um",
            }
        )
    )
    qdo.parameter_targets = lambda: {
        "resonator_1_freq": 5e9,
        "resonator_2_freq": 6e9,
        "resonator_1_kappa": 1e6,
    }
    design = qdo.design()
    for n in (1, 2):
        design.components[f"res_{n}"].options = {
            "pad": {"width": f"design_var_width_{n}"},
            "gap": "2 * design_var_bond",
        }
    qdo.design = lambda: design


def test_a_templates_page_has_the_study_with_its_keys(tiny, qdo):
    _targets_of_n(qdo)
    page, parameters, variables = _page(tiny)
    assert page["problem"] == ""
    args = page["ministudy"]["args"]
    assert args["qiskit_component_names"] == ["res_{n}"]
    assert args["modes"] == ["resonator_{n}"] and args["delta_f"] == 0.1
    assert "nbr_passes" in args  # not in the file: at its default
    freq, kappa = page["targets"]["targets"]
    # The helper's target is written out, in keys too.
    assert freq["name"] == "R{n}_freq" and kappa["name"] == "R{n}_kappa"
    assert freq["design_var"] == "design_var_length_resonator_{n}"
    # R3 is in the list only, not in the design.
    assert [s["inputs"] for s in page["studies"]] == [{"n": 1}, {"n": 2}]
    assert parameters["resonator_{n}_freq"]["values"] == [5e9, 6e9]
    length = variables["design_var_length_resonator_{n}"]
    assert length["values"] == ["4mm", "5mm"] and length["use"] == "tuned by R{n}_freq"
    # By the components' options: one per resonator, and one they share.
    assert variables["design_var_width_{n}"]["values"] == ["10um", "20um"]
    assert variables["design_var_width_{n}"]["use"] == "shapes res_{n}"
    assert variables["design_var_bond"]["names"] == ["design_var_bond"] * 2


def test_a_templates_page_says_what_a_study_cannot_use(tiny, qdo):
    _targets_of_n(qdo)
    page, parameters, variables = _page(tiny)
    # resonator_2 has no kappa to aim at; R1's study has the target on.
    assert qf.is_active(page["targets"]["targets"][1])
    assert parameters["resonator_{n}_kappa"]["values"] == [1e6, None]
    assert variables["design_var_gap_{n}"]["values"] == [None, None]
    ((name, why),) = page["notes"]
    assert name == "R{n}_kappa" and why.endswith("(in R2.res)")
    assert "no value in the parameter targets" in why


def test_a_template_that_makes_no_study_still_shows_its_file(bridge, tiny, qdo):
    _targets_of_n(qdo)
    path = qdo.root / "ministudies" / "res.yaml"
    path.write_text(_RES + "  no_such_setting: 1\n", "utf-8")
    page, _, _ = _page(tiny)
    assert "no_such_setting" in page["problem"]
    assert page["ministudy"]["args"]["modes"] == ["resonator_{n}"]
    assert page["targets"]["targets"] == []
    text = str(layout.template_page(bridge.template_page("R1.res")))
    assert "No study can be made of it now" in text


def test_a_template_without_keys_is_shown_as_its_one_study(tiny, qdo):
    _targets_of_n(qdo)
    (qdo.root / "ministudies" / "R1_full.yaml").write_text(
        _RES.replace("{n}", "1"), "utf-8"
    )
    page, parameters, _ = _page(tiny, "R1.full")
    assert [s["inputs"] for s in page["studies"]] == [{}]
    assert page["targets"]["targets"][0]["name"] == "R1_freq"
    assert parameters["resonator_1_freq"]["values"] == [5e9]


def test_the_templates_page_draws_what_it_holds(bridge, qdo):
    _targets_of_n(qdo)
    text = str(layout.template_page(bridge.template_page("R1.res")))
    for shown in ("res_{n}", "R{n}_freq", "n = 1", "design_var_width_{n}", "not set"):
        assert shown in text
    # To read: nothing on it is taken for a study's field.
    assert "'type': 'ff'" not in text and "'type': 'fop'" not in text
    assert bridge.template_page("Z.nothing") is None


def test_the_list_is_saved_and_its_studies_are_there_at_once(bridge, tiny):
    rows, before = _rows(bridge)
    assert rows[0] == {"name": "R1", "label": "Resonator 1", "values": ""}
    assert rows[3] == {"name": "C12", "label": "Coupler", "values": "a: 1, b: 2"}
    rows += [
        {"name": "R4", "label": "", "values": ""},
        {"name": "", "label": "", "values": ""},  # added and left empty
    ]
    assert bridge.save_inputs(rows, before) == "saved template_inputs.yaml"
    assert tiny.backend.catalog().task("R4.res") is not None
    # The list as it was opened is out of date now.
    with pytest.raises(GuiError, match="changed meanwhile"):
        bridge.save_inputs(rows, before)


@pytest.mark.parametrize(
    "row, why",
    [
        ({"name": "R1", "label": "", "values": ""}, "two template inputs"),
        ({"name": "", "label": "x", "values": ""}, "a name"),
        ({"name": "R 5", "label": "", "values": ""}, "letters, digits"),
        ({"name": "R5", "label": "", "values": "a"}, "write the values"),
        ({"name": "R5", "label": "", "values": "a: ["}, "write the values"),
        ({"name": "R5", "label": "", "values": "subject: x"}, "subject"),
    ],
)
def test_a_bad_row_is_refused_and_nothing_written(bridge, qdo, row, why):
    path = qdo.root / "template_inputs.yaml"
    text = path.read_text("utf-8")
    rows, before = _rows(bridge)
    with pytest.raises(GuiError, match=why):
        bridge.save_inputs([*rows, row], before)
    assert path.read_text("utf-8") == text


@pytest.mark.parametrize("hold", [False, True])
def test_one_that_waiting_studies_need_stays(bridge, tiny, hold):
    job_id = tiny.add("R2.res", hold=hold)
    rows, before = _rows(bridge)
    without = [r for r in rows if r["name"] != "R2"]
    with pytest.raises(GuiError, match="R2.res are waiting to run"):
        bridge.save_inputs(without, before)
    # Another can go, and what it is called for people can change.
    rows = [r for r in rows if r["name"] != "R1"]
    rows[0]["label"] = "The left resonator"
    bridge.save_inputs(rows, before)
    assert [s.key for s in tiny.backend.catalog().subjects] == ["R2", "R3", "C12"]
    (tiny.hold if hold else tiny.queue).remove(job_id)
    rows, before = _rows(bridge)
    bridge.save_inputs(rows[1:], before)


@pytest.mark.parametrize("hold", [False, True])
def test_a_template_a_study_waits_on_keeps_its_name(bridge, tiny, hold):
    job_id = tiny.add("R2.res", hold=hold)
    with pytest.raises(GuiError, match="R2.res are waiting to run"):
        bridge.rename_template("R1.res", "other")
    assert "R1.res" in tiny.backend.templates()
    (tiny.hold if hold else tiny.queue).remove(job_id)
    tiny.sequence_dir.mkdir(exist_ok=True)
    (tiny.sequence_dir / "all.yaml").write_text(
        "version: 1\nname: All\nstudies:\n  - task: R1.res\n", "utf-8"
    )
    assert bridge.rename_template("R1.res", "other") == "R1.other"
    assert "studies there are not: all" in bridge.broken_sequences("R1.other")


def test_those_in_code_are_shown_and_not_edited(tmp_path):
    root = tmp_path / "tiny"
    root.mkdir()
    made = TinyProject(root)  # subjects = {"X": ("Resonator X", "tiny")}
    project = Project(QDOBackend(made))
    bridge = Bridge(project=project)
    view = bridge.inputs_view()
    assert not view["editable"] and view["rows"][0]["name"] == "X"
    assert "orchestrator.py" in str(template_inputs.view(view))
    with pytest.raises(GuiError, match="edit them there"):
        bridge.save_inputs(view["rows"], view["before"])
    assert not (root / "template_inputs.yaml").exists()
    # The file wins, and the list left in the code is said.
    (root / "template_inputs.yaml").write_text("X: From the file\n")
    catalog = project.backend.catalog()
    assert [s.label for s in catalog.subjects] == ["From the file"]
    assert any("not used" in p for p in project.backend.catalog_problems)


def test_a_backend_without_a_list_to_edit_shows_it(tmp_path):
    bridge = Bridge(project=make_project(tmp_path / "proj"))
    view = bridge.inputs_view()
    assert not view["editable"] and [r["name"] for r in view["rows"]] == ["A", "B"]
    assert bridge.input_choices("A.calibrate") is None


def test_the_templates_a_row_fits_follow_what_is_typed(bridge):
    view = bridge.inputs_view()

    def fits(row, misfits=None):
        return str(
            template_inputs.fits_cell(
                row, view["templates"], misfits, view["before"], True
            )
        )

    assert "coupler" not in fits({"name": "R9"}) and "'res'" in fits({"name": "R9"})
    assert "coupler" in fits({"name": "D", "values": "a: 2, b: 3"})
    assert "none" in fits({"name": "D", "values": ""})
    assert "write the values" in fits({"name": "D", "values": "a"})
    misfits = bridge.input_misfits()
    assert "line-through" in fits({"name": "R3", "values": ""}, misfits)
    assert "line-through" not in fits({"name": "R1", "values": ""}, misfits)
    # Changed since it was saved: not known.
    assert "line-through" not in fits({"name": "R3", "values": "n: 1"}, misfits)


def test_edits_to_the_list_count_as_unsaved(bridge):
    from qdesignoptimizer.orchestrator.app.callbacks import _edited

    rows = bridge.inputs_view()["rows"]
    ids, values = [], []
    for n, row in enumerate(rows):
        for field, value in row.items():
            ids.append({"type": "subj", "field": field, "index": n})
            values.append(value)
    rest = [[]] * 11
    assert not _edited(*rest, values, ids, {"subj": rows})
    values[1] = "Another"
    assert _edited(*rest, values, ids, {"subj": rows}) == ["the template inputs"]
    # A row taken out, too.
    assert _edited(*rest, values[3:], ids[3:], {"subj": rows}) == [
        "the template inputs"
    ]


def test_the_queue_says_each_studys_input(bridge, tiny):
    tiny.add("R1.res")
    tiny.add("R2.res", hold=True)
    snap = bridge.snapshot()
    assert "Td('R1')" in str(layout.queue_table(snap, None))
    assert "Td('R2')" in str(layout.held_table(snap, None))
