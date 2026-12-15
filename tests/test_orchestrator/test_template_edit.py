"""A study template edited on its page: its MiniStudy and its opt targets,
the keys kept, written to the project's files only on Save."""

from __future__ import annotations

import json

import pytest
import yaml
from dash import no_update
from dash._callback_context import context_value
from dash._utils import AttributeDict

from qdesignoptimizer.orchestrator.app import forms, layout, template_edit
from qdesignoptimizer.orchestrator.app.queue_state import Bridge, GuiError
from qdesignoptimizer.orchestrator.backends.qdo import QDOBackend
from qdesignoptimizer.orchestrator.engine.project import Project

from .test_qdo_backend import TinyProject

MINI, TARGETS = "MiniStudy", "Opt targets"

_RES = """\
# A resonator.
inputs: {branch: [1, 2]}
class: qdesignoptimizer.design_analysis_types:MiniStudy
args:
  # what is drawn
  qiskit_component_names: ["res_{branch}"]
  port_list: [["res_{branch}", start, 50]]
  open_pins: []
  modes: ["resonator_{branch}"]
  delta_f: 0.1   # coarse
"""
_OPT = """\
# The resonators.
targets:
- name: "{branch}_freq"   # its length
  helper: qdesignoptimizer.utils.optimization_targets:get_opt_target_res_freq_via_length
  args: {resonator: "resonator_{branch}"}
  tolerance: 0.1
- name: other
  helper: qdesignoptimizer.utils.optimization_targets:get_opt_target_res_freq_via_length
  args: {resonator: elsewhere}   # of another study
"""


@pytest.fixture
def qdo(tmp_path):
    root = tmp_path / "tiny"
    root.mkdir()
    made = TinyProject(root)
    made.subjects = {}
    (root / "ministudies" / "X_freq.yaml").unlink()
    (root / "ministudies" / "res.yaml").write_text(_RES, "utf-8")
    (root / "opt_targets" / "resonators.yaml").write_text(_OPT, "utf-8")
    (root / "template_inputs.yaml").write_text("R1: One\nR2: Two\n")
    made.design_variables_file.write_text(
        json.dumps({f"design_var_length_resonator_{n}": "5mm" for n in (1, 2)})
    )
    made.components = {n: {"start", "end"} for n in ("res_1", "res_2", "tee")}
    made.parameter_targets = lambda: {
        f"resonator_{n}_{kind}": 5e9 for n in (1, 2) for kind in ("freq", "kappa")
    }
    return made


@pytest.fixture
def project(qdo):
    return Project(QDOBackend(qdo))


@pytest.fixture
def bridge(project):
    return Bridge(project=project)


def _open(bridge, key="R1.res"):
    return template_edit.drafts(bridge.template_page(key))


def _fields(label, draft, **changed):
    """The form's inputs, some typed anew (by the field's own name)."""
    out = {}
    for name, value in template_edit.values(label, draft).items():
        path = name.split("|", 2)[2]
        out[path] = changed.get(forms.unkey(path)[-1], value)
    return out


def _save(bridge, key, draft, typed, where="project"):
    """Save template, with edits in one pane."""
    label = template_edit.PARTS[draft["part"]]
    return template_edit.save(bridge, key, {label: draft}, {label: typed}, where)


def _click(op="", path=(), kind="fop"):
    return {"type": kind, "path": forms.key(path), "op": op}


def _mini(qdo):
    return (qdo.root / "ministudies" / "res.yaml").read_text("utf-8")


def _opt(qdo):
    return (qdo.root / "opt_targets" / "resonators.yaml").read_text("utf-8")


def test_only_what_is_changed_is_written(bridge, qdo):
    draft = _open(bridge)[MINI]
    files, key = _save(bridge, "R1.res", draft, _fields(MINI, draft))
    assert files == "" and key == "R1.res" and _mini(qdo) == _RES
    # A file's own value, one at its default, and a list with a key.
    fields = _fields(
        MINI,
        draft,
        delta_f="0.01",
        nbr_passes="12",
        qiskit_component_names="[res_{branch}, tee]",
    )
    files, _ = _save(bridge, "R1.res", draft, fields)
    assert files == "res.yaml"
    assert _mini(qdo) == (
        _RES.replace("0.1 ", "0.01 ").replace(
            '["res_{branch}"]\n  port', "['res_{branch}', tee]\n  port"
        )
        + "  nbr_passes: 12\n"
    )


def test_the_values_of_a_key_are_edited(bridge, qdo):
    draft = _open(bridge)[MINI]
    files, key = _save(bridge, "R1.res", draft, _fields(MINI, draft, branch="2"))
    assert (files, key) == ("res.yaml", "R2.res")  # R1.res is none any more
    assert "inputs: {branch: [2]}" in _mini(qdo) and "# coarse" in _mini(qdo)
    draft = _open(bridge, "R2.res")[MINI]
    with pytest.raises(GuiError, match="R7.res would not run.*no component 'res_R7'"):
        _save(bridge, "R2.res", draft, _fields(MINI, draft, branch="R7, R8"))
    assert "branch: [2]" in _mini(qdo)


def test_a_value_with_studies_waiting_is_not_taken_away(bridge, qdo):
    bridge.make_study("R1.res", {"": "R1"})
    draft = _open(bridge)[MINI]
    with pytest.raises(GuiError, match="R1.res are waiting to run"):
        _save(bridge, "R1.res", draft, _fields(MINI, draft, branch="2"))
    assert _mini(qdo) == _RES


def test_what_would_make_no_study_is_not_saved(bridge, qdo):
    draft = _open(bridge)[MINI]
    with pytest.raises(GuiError, match="delta_f: 'x' is not a number"):
        _save(bridge, "R1.res", draft, _fields(MINI, draft, delta_f="x"))
    fields = _fields(MINI, draft, mode_freq_GHz="", design_name="=p['nothing']")
    with pytest.raises(GuiError, match="could not be made"):
        _save(bridge, "R1.res", draft, fields)
    assert _mini(qdo) == _RES


@pytest.mark.parametrize(
    "typed, why",
    [
        (
            {"qiskit_component_names": "[rez_{branch}]"},
            r"no component 'rez_1' in the design \(did you mean res_1",
        ),
        ({"open_pins": "[[res_{branch}, ennd]]"}, r"res_1 has no pin 'ennd'"),
        ({"modes": "[resonatr_{branch}]"}, "the mode of no parameter target"),
        ({"modes": "[]"}, "nothing would be simulated"),
        ({"qiskit_component_names": "[]"}, "no component is simulated"),
        ({"nbr_passes": "-3"}, "nbr_passes: -3 is not a whole number of 1 or more"),
        ({"delta_f": "0"}, "delta_f: 0 is not a number above 0"),
    ],
)
def test_what_validate_would_stop_is_not_saved(bridge, qdo, typed, why):
    draft = _open(bridge)[MINI]
    with pytest.raises(GuiError, match=f"not saved: R1.res would not run: .*{why}"):
        _save(bridge, "R1.res", draft, _fields(MINI, draft, **typed))
    assert _mini(qdo) == _RES


def test_two_mistakes_are_mended_one_at_a_time(bridge, qdo):
    wrong = _RES.replace('["res_{branch}"]', '["rez_{branch}"]').replace(
        "resonator_{branch}", "resonatr_{branch}"
    )
    (qdo.root / "ministudies" / "res.yaml").write_text(wrong, "utf-8")
    page = bridge.template_page("R1.res")
    assert "R1.res: modes: 'resonatr_1' is the mode of no" in page["stopped"]
    assert "a study of it would not run" in str(layout.template_panes(page)["problem"])
    draft = _open(bridge)[MINI]
    fixed = _fields(MINI, draft, modes="[resonator_{branch}]")
    assert _save(bridge, "R1.res", draft, fixed)[0] == "res.yaml"
    draft = _open(bridge)[MINI]
    # Another mistake is refused, and only that one is told.
    with pytest.raises(GuiError, match="would not run: delta_f: -1 is not [^;]*$"):
        _save(bridge, "R1.res", draft, _fields(MINI, draft, delta_f="-1"))
    fixed = _fields(MINI, draft, qiskit_component_names="[res_{branch}]")
    assert _save(bridge, "R1.res", draft, fixed)[0] == "res.yaml"
    assert bridge.template_page("R1.res")["stopped"] == ""


def test_an_input_the_design_lacks_is_not_in_the_way(bridge, qdo):
    (qdo.root / "template_inputs.yaml").write_text("R1: One\nR2: Two\nR3: Not drawn\n")
    draft = _open(bridge)[MINI]
    # No study is offered for R3: the design has no res_3.
    _save(bridge, "R1.res", draft, _fields(MINI, draft, branch="1, 2, 3"))
    assert "inputs: {branch: [1, 2, 3]}" in _mini(qdo)
    draft = _open(bridge)[MINI]
    _save(bridge, "R1.res", draft, _fields(MINI, draft, delta_f="0.2"))
    # But a template for R3 alone makes none that runs.
    draft = _open(bridge)[MINI]
    with pytest.raises(GuiError, match="no study of it would be left: .* no res_3"):
        _save(bridge, "R1.res", draft, _fields(MINI, draft, branch="3"))


def test_a_target_of_the_project_no_study_would_take_is_not_saved(bridge, qdo, other):
    draft = _open(bridge)[TARGETS]
    for wrong, why in (
        ("resonatr_{branch}", "its modes are not all modes of the MiniStudy"),
        ("resonator_{nr}", "they have no value for {nr}"),
    ):
        typed = _fields(TARGETS, draft, resonator=wrong)
        with pytest.raises(
            GuiError,
            match=r"no study of the project would take the opt target {branch}_freq: "
            f".*{why}",
        ):
            _save(bridge, "R1.res", draft, typed)
    assert _opt(qdo) == _OPT


def test_a_target_that_tunes_what_is_not_there_is_not_saved(bridge, qdo, other):
    path = qdo.root / "opt_targets" / "resonators.yaml"
    entry = {
        "name": "{branch}_freq",
        "target_param_type": "freq",
        "involved_modes": ["resonator_{branch}"],
        "design_var": "design_var_length_resonator_{branch}",
        "design_var_constraint": {"larger_than": "1mm", "smaller_than": "9mm"},
        "prop_to": "1 / v['design_var_length_resonator_{branch}']",
    }
    path.write_text(yaml.safe_dump({"targets": [entry]}), "utf-8")
    draft = _open(bridge)[TARGETS]
    typed = _fields(TARGETS, draft, design_var="design_var_lenght_{branch}")
    for where in ("project", "local"):
        with pytest.raises(GuiError) as refused:
            _save(bridge, "R1.res", draft, typed, where)
        assert "opt target 1_freq: no design variable 'design_var_lenght_1'" in str(
            refused.value
        )
    assert yaml.safe_load(path.read_text())["targets"] == [entry]
    # Wrong before the edit, it is not in the way of another.
    qdo.design_variables_file.write_text(json.dumps({"design_var_gap": "5um"}))
    draft = _open(bridge)[TARGETS]
    typed = _fields(TARGETS, draft, larger_than="2mm")
    assert _save(bridge, "R1.res", draft, typed)[0] == "resonators.yaml"


def test_a_file_changed_meanwhile_is_not_written_over(bridge, qdo):
    kept = _open(bridge)
    (qdo.root / "ministudies" / "res.yaml").write_text(_RES + "  nbr_passes: 3\n")
    with pytest.raises(GuiError, match="res.yaml was changed meanwhile"):
        _save(bridge, "R1.res", kept[MINI], _fields(MINI, kept[MINI], delta_f="1"))
    (qdo.root / "opt_targets" / "more.yaml").write_text("targets: []\n")
    with pytest.raises(GuiError, match="changed meanwhile"):
        _save(
            bridge,
            "R1.res",
            kept[TARGETS],
            _fields(TARGETS, kept[TARGETS], tolerance="0.5"),
        )
    # Not in the way of an edit to the MiniStudy alone.
    (qdo.root / "ministudies" / "res.yaml").write_text(_RES, "utf-8")
    kept = {**_open(bridge), TARGETS: kept[TARGETS]}
    typed = {MINI: _fields(MINI, kept[MINI], delta_f="1")}
    assert template_edit.save(bridge, "R1.res", kept, typed)[0] == "res.yaml"


def test_both_parts_are_saved_together_or_not_at_all(bridge, qdo):
    kept = _open(bridge)
    typed = {
        MINI: _fields(MINI, kept[MINI], delta_f="0.02"),
        TARGETS: _fields(TARGETS, kept[TARGETS], name=""),
    }
    with pytest.raises(GuiError, match="every opt target needs a name"):
        template_edit.save(bridge, "R1.res", kept, typed, "project")
    assert _mini(qdo) == _RES and _opt(qdo) == _OPT
    # A key renamed in both: the one without the other would be refused,
    # or leave the template without its target.
    new = {
        label: {
            path: v.replace("{branch}", "{n}") if isinstance(v, str) else v
            for path, v in _fields(label, kept[label]).items()
        }
        for label in (MINI, TARGETS)
    }
    files, key = template_edit.save(bridge, "R1.res", kept, new, "project")
    assert (files, key) == ("res.yaml, resonators.yaml", "R1.res")
    assert "inputs: {n: [1, 2]}" in _mini(qdo) and "{branch}" not in _opt(qdo)
    (entry,) = json.loads(_open(bridge)[TARGETS]["draft"])["targets"]
    assert entry["args"] == {"resonator": "resonator_{n}"}


def test_a_target_is_edited_in_the_file_that_has_it(bridge, qdo):
    draft = _open(bridge)[TARGETS]
    # Only those of its modes, as the file has them: the helper's arguments.
    (entry,) = json.loads(draft["draft"])["targets"]
    assert entry["args"] == {"resonator": "resonator_{branch}"}
    files, _ = _save(bridge, "R1.res", draft, _fields(TARGETS, draft, tolerance="0.5"))
    assert files == "resonators.yaml"
    assert _opt(qdo) == _OPT.replace("0.1", "0.5")


def test_a_target_is_copied_renamed_switched_and_removed(bridge, qdo):
    draft = _open(bridge)[TARGETS]
    at = ("targets", 0)
    copied = template_edit.change(
        bridge, "R1.res", draft, _click("duplicate", at), "", _fields(TARGETS, draft)
    )
    assert _opt(qdo) == _OPT  # nothing before Save
    assert template_edit.unsaved({"tpl": {TARGETS: copied}}) == [TARGETS]
    _save(bridge, "R1.res", copied, _fields(TARGETS, copied))
    names = [e["name"] for e in yaml.safe_load(_opt(qdo))["targets"]]
    assert names == ["{branch}_freq", "{branch}_freq_copy", "other"]
    assert "# its length" in _opt(qdo) and "# of another study" in _opt(qdo)

    draft = _open(bridge)[TARGETS]
    off = template_edit.change(bridge, "R1.res", draft, _click("toggle", at), "", {})
    gone = template_edit.change(
        bridge, "R1.res", off, _click("remove", ("targets", 1)), "", {}
    )
    _save(bridge, "R1.res", gone, {})
    left = yaml.safe_load(_opt(qdo))["targets"]
    assert [e["name"] for e in left] == ["{branch}_freq", "other"]
    assert left[0]["active"] is False and "# its length" in _opt(qdo)


def test_a_new_target_is_a_draft_until_it_is_filled_in(bridge, qdo):
    draft = _open(bridge)[TARGETS]
    helper = next(
        c["value"]
        for c in draft["addable"][forms.key(("targets",))]
        if c["value"].endswith("res_kappa_via_coupl_length")
    )
    new = template_edit.change(
        bridge,
        "R1.res",
        draft,
        _click(path=("targets",), kind="fadd"),
        helper,
        _fields(TARGETS, draft),
    )
    with pytest.raises(GuiError, match="every opt target needs a name"):
        _save(bridge, "R1.res", new, _fields(TARGETS, new))
    data = json.loads(new["draft"])
    data["targets"][1].update(name="{branch}_freq")
    data["targets"][1]["args"].update(
        resonator="resonator_{branch}", resonator_coupled_identifier="tee"
    )
    twice = {**new, "draft": json.dumps(data)}
    with pytest.raises(GuiError, match="names are unique"):
        _save(bridge, "R1.res", twice, {})
    data["targets"][1]["name"] = "{branch}_kappa"
    files, _ = _save(bridge, "R1.res", {**new, "draft": json.dumps(data)}, {})
    assert files == "resonators.yaml"
    names = [e["name"] for e in yaml.safe_load(_opt(qdo))["targets"]]
    assert names == ["{branch}_freq", "{branch}_kappa", "other"]


def test_the_first_target_of_a_template_gets_a_file(bridge, qdo):
    (qdo.root / "opt_targets" / "resonators.yaml").unlink()
    draft = _open(bridge)[TARGETS]
    data = {"targets": yaml.safe_load(_OPT)["targets"][:1]}
    new = {**draft, "draft": json.dumps(data), "ids": [""]}
    files, _ = _save(bridge, "R1.res", new, {})
    assert files == "res.yaml"
    assert yaml.safe_load((qdo.root / "opt_targets/res.yaml").read_text()) == data


def _targets_of(bridge, key="R1.res"):
    """The opt targets of a study made now, by name."""
    files, _ = bridge.project.backend.generate(key)
    return {e["name"]: e for e in yaml.safe_load(files["opt_targets.yaml"])["targets"]}


@pytest.fixture
def other(qdo):
    """A second template, which takes the same target."""
    path = qdo.root / "ministudies" / "again.yaml"
    path.write_text(_RES, "utf-8")
    return path


def _origins(bridge, key="R1.res"):
    page = bridge.template_page(key)
    return dict(zip(page["edit"]["names"], page["origins"]))


def test_a_change_to_a_target_of_the_project_is_asked_about(bridge, qdo, other):
    kept = _open(bridge)
    same = {label: _fields(label, kept[label]) for label in kept}
    assert template_edit.shared_changes(kept, same) == []
    typed = {**same, TARGETS: _fields(TARGETS, kept[TARGETS], tolerance="0.5")}
    assert template_edit.shared_changes(kept, typed) == [
        "{branch}_freq: changed. Also used by again."
    ]
    gone = template_edit.change(
        bridge, "R1.res", kept[TARGETS], _click("remove", ("targets", 0)), "", {}
    )
    assert template_edit.shared_changes({TARGETS: gone}, {}) == [
        "{branch}_freq: removed. Also used by again."
    ]
    with pytest.raises(GuiError, match="say whether"):
        template_edit.save(bridge, "R1.res", kept, typed)
    assert _mini(qdo) == _RES and _opt(qdo) == _OPT


def test_a_local_copy_is_for_this_template_alone(bridge, qdo, other):
    draft = _open(bridge)[TARGETS]
    typed = _fields(TARGETS, draft, tolerance="0.5")
    files, key = _save(bridge, "R1.res", draft, typed, "local")
    assert (files, key) == ("res.yaml", "R1.res")
    assert _opt(qdo) == _OPT and _mini(qdo).startswith(_RES)
    (own,) = yaml.safe_load(_mini(qdo))["opt_targets"]
    assert own["name"] == "{branch}_freq" and own["tolerance"] == 0.5
    # In place of the project's, not beside it; the other template as it was.
    assert {n: e["tolerance"] for n, e in _targets_of(bridge).items()} == {
        "1_freq": 0.5
    }
    assert _targets_of(bridge, "R1.again")["1_freq"]["tolerance"] == 0.1
    files, _ = bridge.project.backend.generate("R1.res")
    assert "1_freq -- the project's: its template has one" in files["opt_targets.yaml"]
    # Flagged, and the project's is not counted as used here any more.
    origin = _origins(bridge)["{branch}_freq"]
    assert origin["local"] and origin["flag"] == (
        "used in place of the project's opt target {branch}_freq"
    )
    assert _origins(bridge, "R1.again")["{branch}_freq"]["use"] == []
    shown = str(layout.template_page(bridge.template_page("R1.res")))
    assert "local to this template" in shown and "used in place of" in shown

    # Edited again it is the template's: nothing to ask. Removed, the
    # project's is back.
    draft = _open(bridge)[TARGETS]
    typed = _fields(TARGETS, draft, tolerance="0.7")
    assert template_edit.shared_changes({TARGETS: draft}, {TARGETS: typed}) == []
    _save(bridge, "R1.res", draft, typed, "template")
    assert _targets_of(bridge)["1_freq"]["tolerance"] == 0.7
    draft = _open(bridge)[TARGETS]
    gone = template_edit.change(
        bridge, "R1.res", draft, _click("remove", ("targets", 0)), "", {}
    )
    assert template_edit.shared_changes({TARGETS: gone}, {}) == []
    _save(bridge, "R1.res", gone, {}, "template")
    assert _targets_of(bridge)["1_freq"]["tolerance"] == 0.1
    assert "opt_targets" not in _mini(qdo) and _opt(qdo) == _OPT


def test_a_target_removed_here_alone_is_switched_off_here(bridge, qdo, other):
    draft = _open(bridge)[TARGETS]
    gone = template_edit.change(
        bridge, "R1.res", draft, _click("remove", ("targets", 0)), "", {}
    )
    _save(bridge, "R1.res", gone, {}, "local")
    assert _opt(qdo) == _OPT
    assert _targets_of(bridge)["1_freq"]["active"] is False
    assert "active" not in _targets_of(bridge, "R1.again")["1_freq"]
    assert "switched off, so neither is" in _origins(bridge)["{branch}_freq"]["flag"]


def test_a_local_target_for_a_parameter_the_project_has_one_for_is_flagged(bridge, qdo):
    draft = _open(bridge)[TARGETS]
    copied = template_edit.change(
        bridge, "R1.res", draft, _click("duplicate", ("targets", 0)), "", {}
    )
    assert template_edit.shared_changes({TARGETS: copied}, {}) == [
        "{branch}_freq_copy: new"
    ]
    _save(bridge, "R1.res", copied, {}, "local")
    origins = _origins(bridge)
    assert origins["{branch}_freq_copy"]["flag"] == (
        "for the same parameter as the project's opt target {branch}_freq, which "
        "is switched off here"
    )
    made = _targets_of(bridge)
    assert "active" not in made["1_freq_copy"] and made["1_freq"]["active"] is False


def test_a_local_target_its_studies_do_not_take_is_flagged(bridge, qdo):
    entry = yaml.safe_load(_OPT)["targets"][1]
    (qdo.root / "ministudies" / "res.yaml").write_text(
        _RES + yaml.safe_dump({"opt_targets": [entry]}), "utf-8"
    )
    flag = _origins(bridge)["other"]["flag"]
    assert "not used: its modes are not all modes of the MiniStudy" in flag
    # Still on the page, to be mended; the MiniStudy has nothing of it.
    assert "opt_targets" not in json.loads(_open(bridge)[MINI]["draft"])


def _with_own(qdo, *entries, stem="res"):
    """The template with opt targets of its own in its file."""
    (qdo.root / "ministudies" / f"{stem}.yaml").write_text(
        _RES + yaml.safe_dump({"opt_targets": list(entries)}), "utf-8"
    )


_FREQ, _OTHER = yaml.safe_load(_OPT)["targets"]


def test_save_as_template_keeps_a_templates_own_targets_out_of_the_projects(
    bridge, qdo
):
    copy = {**_FREQ, "name": "{branch}_fine", "tolerance": 0.01}
    _with_own(qdo, {**_FREQ, "tolerance": 0.5}, copy)
    bridge.make_study("R1.res", {"": "R1"})
    (study,) = bridge.project.hold.ids()
    text = bridge.save_as_template("hold", f"@hold/{study}", "mine")
    assert "ministudies/R1_mine.yaml" in text and "opt_targets" not in text
    assert _opt(qdo) == _OPT and len(list((qdo.root / "opt_targets").iterdir())) == 1
    made = _targets_of(bridge, "R1.mine")
    assert {n: e["tolerance"] for n, e in made.items()} == {
        "1_freq": 0.5,
        "1_fine": 0.01,
    }
    # The original template renamed (by hand: the GUI refuses while a study of
    # it waits) or gone, they are still not the project's.
    with pytest.raises(GuiError, match="waiting to run"):
        bridge.rename_template("R1.res", "res2")
    templates = qdo.root / "ministudies"
    (templates / "res.yaml").rename(templates / "res2.yaml")
    bridge.save_as_template("hold", f"@hold/{study}", "mine2")
    assert _targets_of(bridge, "R1.mine2").keys() == {"1_freq", "1_fine"}
    assert _opt(qdo) == _OPT and len(list((qdo.root / "opt_targets").iterdir())) == 1


def test_save_as_template_leaves_the_projects_targets_to_the_project(bridge, qdo):
    bridge.make_study("R1.res", {"": "R1"})
    (study,) = bridge.project.hold.ids()
    bridge.save_as_template("hold", f"@hold/{study}", "mine")
    made = yaml.safe_load((qdo.root / "ministudies" / "R1_mine.yaml").read_text())
    assert "opt_targets" not in made
    assert _targets_of(bridge, "R1.mine")["1_freq"]["tolerance"] == 0.1


def test_a_local_copy_with_another_name_stands_in_for_the_original_too(bridge, qdo):
    draft = _open(bridge)[TARGETS]
    off = template_edit.change(
        bridge, "R1.res", draft, _click("toggle", ("targets", 0)), "", {}
    )
    typed = _fields(TARGETS, off, name="{branch}_fine")
    _save(bridge, "R1.res", off, typed, "local")
    made = _targets_of(bridge)
    assert {n: e["active"] for n, e in made.items()} == {
        "1_freq": False,
        "1_fine": False,
    }
    assert _opt(qdo) == _OPT


def test_a_local_target_no_study_would_take_is_not_saved(bridge, qdo):
    draft = _open(bridge)[TARGETS]
    typed = _fields(TARGETS, draft, resonator="resonatr_{branch}")
    with pytest.raises(GuiError, match="no study of the template would take its own"):
        _save(bridge, "R1.res", draft, typed, "local")
    assert _mini(qdo) == _RES
    # One that is so already is not in the way of another edit.
    _with_own(qdo, _OTHER)
    draft = _open(bridge)[MINI]
    files, _ = _save(bridge, "R1.res", draft, _fields(MINI, draft, delta_f="0.7"))
    assert files == "res.yaml"


def test_one_named_as_the_projects_that_no_study_takes_says_neither_is_used(
    bridge, qdo
):
    _with_own(qdo, {**_FREQ, "args": {"resonator": "elsewhere"}})
    assert _origins(bridge)["{branch}_freq"]["flag"] == (
        "not used: its modes are not all modes of the MiniStudy; nor is the "
        "project's opt target {branch}_freq, in whose place it is"
    )
    files, _ = bridge.project.backend.generate("R1.res")
    assert (
        "1_freq -- left out: its modes are not all modes" in files["opt_targets.yaml"]
    )


def test_why_a_local_target_is_not_used_is_the_reason_it_is_left_out(bridge, qdo):
    _with_own(qdo, {**_FREQ, "name": "mine", "only_in": ["*.elsewhere"]})
    flag = _origins(bridge)["mine"]["flag"]
    assert flag == "not used: only_in/not_in keeps it from this study"


def test_a_save_that_fails_halfway_is_undone(bridge, qdo, monkeypatch):
    from qdesignoptimizer.orchestrator.backends import qdo_template_edit as te

    kept, write = _open(bridge), te.st.write_text

    def locked(path, text):
        if path.name == "resonators.yaml":
            raise PermissionError("resonators.yaml is open elsewhere")
        write(path, text)

    typed = {
        MINI: _fields(MINI, kept[MINI], delta_f="0.02"),
        TARGETS: _fields(TARGETS, kept[TARGETS], tolerance="0.5"),
    }
    monkeypatch.setattr(te.st, "write_text", locked)
    with pytest.raises(GuiError, match="open elsewhere; no file was changed"):
        template_edit.save(bridge, "R1.res", kept, typed, "project")
    assert _mini(qdo) == _RES and _opt(qdo) == _OPT
    monkeypatch.undo()
    files, _ = template_edit.save(bridge, "R1.res", kept, typed, "project")
    assert files == "res.yaml, resonators.yaml"  # the same edit, tried again


def test_a_template_that_makes_no_study_now_is_not_said_to_take_no_target(
    bridge, qdo, other
):
    other.write_text(_RES.replace("0.1 ", "\"=p['nothing']\" "), "utf-8")
    kept = _open(bridge)
    typed = {TARGETS: _fields(TARGETS, kept[TARGETS], tolerance="0.5")}
    (line,) = template_edit.shared_changes({TARGETS: kept[TARGETS]}, typed)
    assert "not known of again: no study can be made of it now" in line


def test_a_copy_of_a_local_target_is_local_without_asking(bridge, qdo):
    _with_own(qdo, {**_FREQ, "tolerance": 0.5})
    draft = _open(bridge)[TARGETS]
    for at in (0, 1):  # a copy, and a copy of that
        draft = template_edit.change(
            bridge, "R1.res", draft, _click("duplicate", ("targets", at)), "", {}
        )
    assert str(template_edit.form(TARGETS, draft)).count("local to this template") == 3
    assert template_edit.shared_changes({TARGETS: draft}, {}) == []
    assert _save(bridge, "R1.res", draft, {}, "template")[0] == "res.yaml"
    assert len(yaml.safe_load(_mini(qdo))["opt_targets"]) == 3 and _opt(qdo) == _OPT


def test_the_question_says_whether_targets_are_new_or_change():
    new = str(template_edit.question(["x: new"]))
    assert "Add to the project's opt targets" in new and "would change" not in new
    both = str(template_edit.question(["x: new", "y: changed. Also used by z."]))
    assert "would change opt targets of the project" in both


@pytest.mark.parametrize(
    "own, why",
    [
        ("opt_targets: {a: 1}\n", "a list of opt targets"),
        ("opt_targets: [{tolerance: 1}]\n", "every opt target needs a name"),
        ("opt_targets: [{name: a}, {name: a}]\n", "two opt targets of it are called a"),
    ],
)
def test_bad_local_targets_are_a_problem_of_the_template(project, qdo, own, why):
    (qdo.root / "ministudies" / "res.yaml").write_text(_RES + own, "utf-8")
    project.backend.catalog()
    assert any("res.yaml" in p and why in p for p in project.backend.catalog_problems)


def test_a_key_is_typed_without_quotes_and_in_place_of_a_number():
    parse = forms.parse_keyed
    assert parse("[res_{branch}, 'a b', x_{a}to{b}.c]", []) == [
        "res_{branch}",
        "a b",
        "x_{a}to{b}.c",
    ]
    assert parse("{n}", 5) == "{n}" and parse("=p['{n}_f'] / 2", 5) == "=p['{n}_f'] / 2"
    assert parse("{larger: 1um}", {}) == {"larger": "1um"}
    assert parse("7", 5) == 7 and parse("", None) is None
    with pytest.raises(forms.FormError):
        parse("seven", 5)


def test_fields_are_picked_by_key(bridge):
    choices = _open(bridge)[MINI]["choices"]
    modes = choices[forms.key(("args", "modes"))]
    assert [o["value"] for o in modes["options"]] == [
        "resonator_{branch}",
        "resonator_1",
        "resonator_2",
    ]
    components = choices[forms.key(("args", "qiskit_component_names"))]
    assert components["options"][0]["value"] == "res_{branch}"


def _in_callback(app, output, trigger, outputs, *args):
    (key,) = (k for k in app.callback_map if output(k))
    call = app.callback_map[key]["callback"].__wrapped__
    prop = json.dumps(trigger, sort_keys=True, separators=(",", ":")) + ".n_clicks"
    token = context_value.set(
        AttributeDict(
            triggered_inputs=[{"prop_id": prop, "value": 1}], outputs_list=outputs
        )
    )
    try:
        return call(*args)
    finally:
        context_value.reset(token)


def test_edit_unlocks_the_page_and_save_writes_all_of_it(bridge, qdo):
    from qdesignoptimizer.orchestrator.app.server import build_app

    app = build_app(project=bridge.project)
    (key,) = (k for k in app.callback_map if "details.children" in k)
    details = app.callback_map[key]["callback"].__wrapped__
    token = context_value.set(
        AttributeDict(triggered_inputs=[{"prop_id": "selected.data", "value": 1}])
    )
    try:
        selected = {"kind": "template", "key": "R1.res"}
        view, none = details(selected, "", None, {})
        assert none is None and "'index': 'edit'" in str(view)
        assert "file-save" not in str(view) and "btn-make-study" in str(view)
        selected["edit"] = True
        page, orig = details(selected, "", None, {})
    finally:
        context_value.reset(token)
    text = str(page)
    assert "'index': 'done'" in text and "btn-make-study" not in text
    # One Save, for the template.
    assert text.count("'type': 'file-save'") == 1 and "Save template" in text
    assert "Template input" in text and "btn-tpl-rename" in text

    ids, values = [], []
    for name, value in orig["forms"].items():
        file, _, path = name.split("|", 2)
        ids.append({"type": "ff", "file": file, "path": path})
        last = forms.unkey(path)[-1]
        values.append({"delta_f": "0.02", "tolerance": "0.3"}.get(last, value))
    panes = [
        {"id": {"type": "file-pane", "name": n}}
        for n in layout.template_panes(bridge.template_page("R1.res"), orig["tpl"])
    ]
    nothing = [None] * 5
    names = [p["id"]["name"] for p in panes]

    def click(name, orig=orig, values=values):
        rest = ([], [], [], [], [], [], [], [], [], [], selected, orig, 1)
        return _in_callback(
            app,
            lambda k: "file-pane" in k and "details-orig" in k,
            {"type": "file-save", "name": name},
            [None, None, None, panes, None],
            *nothing,
            values,
            ids,
            *rest,
        )

    # A target of the project would change: asked first, nothing written.
    rev, _, asked, drawn, _ = click("template")
    drawn = dict(zip(names, drawn))
    assert rev is no_update and asked["tpl"] == orig["tpl"]
    assert "{branch}_freq: changed" in str(drawn.pop("ask"))
    assert set(drawn.values()) == {no_update}
    # Going back closes the question, whatever is typed by then.
    wrong = ["x" if v == "0.02" else v for v in values]
    _, message, _, drawn, _ = click("back", asked, wrong)
    assert message is no_update and dict(zip(names, drawn))["ask"] == []
    # What was not asked about is not saved: it is asked again.
    # A refusal is told by the button, what is typed left as it is.
    zero = ["0" if v == "0.02" else v for v in values]
    rev, message, _, drawn, _ = click("project", asked, zero)
    drawn = dict(zip(names, drawn))
    assert rev is no_update and "delta_f: 0 is not" in str(message)
    assert "delta_f: 0 is not" in str(drawn.pop("ask"))
    assert set(drawn.values()) == {no_update}
    rev, _, again, drawn, _ = click("project", {**asked, "asked": ["another: new"]})
    assert rev is no_update and again["asked"] == asked["asked"]
    assert "you edited more" in str(dict(zip(names, drawn))["ask"])
    assert _mini(qdo) == _RES and _opt(qdo) == _OPT

    rev, message, now, drawn, follow = click("project", asked)
    assert rev == 2 and follow is no_update
    assert "saved res.yaml, resonators.yaml" in str(message)
    assert "delta_f: 0.02   # coarse" in _mini(qdo)
    assert _opt(qdo) == _OPT.replace("0.1", "0.3")
    assert len(drawn) == len(panes) and no_update not in drawn
    path = next(p for p in now["forms"] if p.endswith('"delta_f"]'))
    assert now["forms"][path] == "0.02"
    assert template_edit.unsaved(now) == []
