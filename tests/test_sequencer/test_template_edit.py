"""A study template edited on its page: its MiniStudy and its opt targets,
the keys kept, written to the project's files only on Save."""

from __future__ import annotations

import json

import pytest
import yaml
from dash import no_update
from dash._callback_context import context_value
from dash._utils import AttributeDict

from qdesignoptimizer.sequencer.app import forms, layout, template_edit
from qdesignoptimizer.sequencer.app.queue_state import Bridge, GuiError
from qdesignoptimizer.sequencer.backends.qdo import QDOBackend
from qdesignoptimizer.sequencer.engine.project import Project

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
    (root / "subsystems.yaml").write_text("R1: One\nR2: Two\n")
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


def _click(op="", path=(), kind="fop"):
    return {"type": kind, "path": forms.key(path), "op": op}


def _mini(qdo):
    return (qdo.root / "ministudies" / "res.yaml").read_text("utf-8")


def _opt(qdo):
    return (qdo.root / "opt_targets" / "resonators.yaml").read_text("utf-8")


def test_only_what_is_changed_is_written(bridge, qdo):
    draft = _open(bridge)[MINI]
    files, key = template_edit.save(bridge, "R1.res", draft, _fields(MINI, draft))
    assert files == "" and key == "R1.res" and _mini(qdo) == _RES
    # A file's own value, one at its default, and a list with a key.
    fields = _fields(
        MINI,
        draft,
        delta_f="0.01",
        nbr_passes="12",
        qiskit_component_names="[res_{branch}, tee]",
    )
    files, _ = template_edit.save(bridge, "R1.res", draft, fields)
    assert files == "res.yaml"
    assert _mini(qdo) == (
        _RES.replace("0.1 ", "0.01 ").replace(
            '["res_{branch}"]\n  port', "['res_{branch}', tee]\n  port"
        )
        + "  nbr_passes: 12\n"
    )


def test_the_values_of_a_key_are_edited(bridge, qdo):
    draft = _open(bridge)[MINI]
    files, key = template_edit.save(
        bridge, "R1.res", draft, _fields(MINI, draft, branch="2")
    )
    assert (files, key) == ("res.yaml", "R2.res")  # R1.res is none any more
    assert "inputs: {branch: [2]}" in _mini(qdo) and "# coarse" in _mini(qdo)
    draft = _open(bridge, "R2.res")[MINI]
    with pytest.raises(GuiError, match="which no subsystem sets"):
        template_edit.save(
            bridge, "R2.res", draft, _fields(MINI, draft, branch="R7, R8")
        )
    assert "branch: [2]" in _mini(qdo)


def test_a_value_with_studies_waiting_is_not_taken_away(bridge, qdo):
    bridge.make_study("R1.res", {"": "R1"})
    draft = _open(bridge)[MINI]
    with pytest.raises(GuiError, match="R1.res are waiting to run"):
        template_edit.save(bridge, "R1.res", draft, _fields(MINI, draft, branch="2"))
    assert _mini(qdo) == _RES


def test_what_would_make_no_study_is_not_saved(bridge, qdo):
    draft = _open(bridge)[MINI]
    with pytest.raises(GuiError, match="delta_f: 'x' is not a number"):
        template_edit.save(bridge, "R1.res", draft, _fields(MINI, draft, delta_f="x"))
    fields = _fields(MINI, draft, mode_freq_GHz="", design_name="=p['nothing']")
    with pytest.raises(GuiError, match="could not be made"):
        template_edit.save(bridge, "R1.res", draft, fields)
    assert _mini(qdo) == _RES


def test_a_file_changed_meanwhile_is_not_written_over(bridge, qdo):
    kept = _open(bridge)
    (qdo.root / "ministudies" / "res.yaml").write_text(_RES + "  nbr_passes: 3\n")
    with pytest.raises(GuiError, match="res.yaml was changed meanwhile"):
        template_edit.save(
            bridge, "R1.res", kept[MINI], _fields(MINI, kept[MINI], delta_f="1")
        )
    (qdo.root / "opt_targets" / "more.yaml").write_text("targets: []\n")
    with pytest.raises(GuiError, match="changed meanwhile"):
        template_edit.save(bridge, "R1.res", kept[TARGETS], {})


def test_a_target_is_edited_in_the_file_that_has_it(bridge, qdo):
    draft = _open(bridge)[TARGETS]
    # Only those of its modes, as the file has them: the helper's arguments.
    (entry,) = json.loads(draft["draft"])["targets"]
    assert entry["args"] == {"resonator": "resonator_{branch}"}
    files, _ = template_edit.save(
        bridge, "R1.res", draft, _fields(TARGETS, draft, tolerance="0.5")
    )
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
    template_edit.save(bridge, "R1.res", copied, _fields(TARGETS, copied))
    names = [e["name"] for e in yaml.safe_load(_opt(qdo))["targets"]]
    assert names == ["{branch}_freq", "{branch}_freq_copy", "other"]
    assert "# its length" in _opt(qdo) and "# of another study" in _opt(qdo)

    draft = _open(bridge)[TARGETS]
    off = template_edit.change(bridge, "R1.res", draft, _click("toggle", at), "", {})
    gone = template_edit.change(
        bridge, "R1.res", off, _click("remove", ("targets", 1)), "", {}
    )
    template_edit.save(bridge, "R1.res", gone, {})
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
        template_edit.save(bridge, "R1.res", new, _fields(TARGETS, new))
    data = json.loads(new["draft"])
    data["targets"][1].update(name="{branch}_freq")
    data["targets"][1]["args"].update(
        resonator="resonator_{branch}", resonator_coupled_identifier="tee"
    )
    twice = {**new, "draft": json.dumps(data)}
    with pytest.raises(GuiError, match="names are unique"):
        template_edit.save(bridge, "R1.res", twice, {})
    data["targets"][1]["name"] = "{branch}_kappa"
    files, _ = template_edit.save(
        bridge, "R1.res", {**new, "draft": json.dumps(data)}, {}
    )
    assert files == "resonators.yaml"
    names = [e["name"] for e in yaml.safe_load(_opt(qdo))["targets"]]
    assert names == ["{branch}_freq", "{branch}_kappa", "other"]


def test_the_first_target_of_a_template_gets_a_file(bridge, qdo):
    (qdo.root / "opt_targets" / "resonators.yaml").unlink()
    draft = _open(bridge)[TARGETS]
    data = {"targets": yaml.safe_load(_OPT)["targets"][:1]}
    new = {**draft, "draft": json.dumps(data), "ids": [""]}
    files, _ = template_edit.save(bridge, "R1.res", new, {})
    assert files == "res.yaml"
    assert yaml.safe_load((qdo.root / "opt_targets/res.yaml").read_text()) == data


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


def test_edit_unlocks_the_page_and_save_redraws_what_depends_on_it(bridge, qdo):
    from qdesignoptimizer.sequencer.app.server import build_app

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
    assert "'type': 'file-save', 'name': 'MiniStudy'" in text
    assert "Template input" in text and "btn-tpl-rename" in text

    ids, values = [], []
    for name, value in orig["forms"].items():
        file, _, path = name.split("|", 2)
        ids.append({"type": "ff", "file": file, "path": path})
        last = forms.unkey(path)[-1]
        # delta_f is saved; the target's tolerance is typed, not saved.
        values.append({"delta_f": "0.02", "tolerance": "0.3"}.get(last, value))
    panes = [
        {"id": {"type": "file-pane", "name": n}}
        for n in layout.template_panes(bridge.template_page("R1.res"), orig["tpl"])
    ]
    nothing = [None] * 5
    rest = ([], [], [], [], [], [], [], [], [], [], selected, orig, 1)
    rev, message, now, drawn, follow = _in_callback(
        app,
        lambda k: "file-pane" in k and "details-orig" in k,
        {"type": "file-save", "name": MINI},
        [None, None, None, panes, None],
        *nothing,
        values,
        ids,
        *rest,
    )
    assert rev == 2 and "saved res.yaml" in str(message) and follow is no_update
    assert "delta_f: 0.02   # coarse" in _mini(qdo)
    by_name = dict(zip((p["id"]["name"] for p in panes), drawn))
    assert by_name[TARGETS] is no_update  # it has an edit of its own
    assert by_name[MINI] is not no_update and by_name["Design variables"] is not None
    path = next(p for p in now["forms"] if p.endswith('"delta_f"]'))
    assert now["forms"][path] == "0.02"
    assert now["tpl"][TARGETS] is orig["tpl"][TARGETS]
