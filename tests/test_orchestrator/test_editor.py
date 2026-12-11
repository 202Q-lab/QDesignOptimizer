"""The GUI's left side: + New study, study sequence
templates, campaigns and study templates in the editor."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import yaml

from qdesignoptimizer.orchestrator.app import layout
from qdesignoptimizer.orchestrator.app.queue_state import Bridge, GuiError
from qdesignoptimizer.orchestrator.engine.queue import QueueError
from qdesignoptimizer.orchestrator.engine.sequence import parse_sequence

from .helpers import make_project


@pytest.fixture
def project(tmp_path):
    return make_project(tmp_path / "proj")


@pytest.fixture
def bridge(project):
    return Bridge(project=project)


def _form(**over):
    form = {
        "name": "Calibrate both",
        "why_ordered": "A first: B reads what it wrote",
        "campaign": "",
        "defaults": {
            "settings": "seconds: 0",
            "checks": "on_target",
            "save": True,
            "on_failure": "continue",
        },
        "studies": [
            {"task": "A.calibrate", "settings": "", "notes": "", "extra": {}},
            {
                "task": "B.calibrate",
                "settings": "seconds: 1",
                "notes": "slow",
                "extra": {},
            },
        ],
    }
    form.update(over)
    return form


def test_a_new_study_starts_on_hold_from_a_template(bridge, project):
    key = bridge.new_study(task="A.calibrate")
    assert key.startswith("@hold/")
    assert project.queue.ids() == []
    (held,) = project.hold.ids()
    assert key == f"@hold/{held}"
    assert bridge.details("hold", key)["job"]["task"] == "A.calibrate"
    with pytest.raises(GuiError, match="does not exist"):
        bridge.new_study(task="A.calibrate", campaign="nope")


def test_a_study_on_hold_knows_the_design_variables(bridge, project):
    """Its sweep can be set, and its pictures drawn ahead are found."""
    from qdesignoptimizer.orchestrator.engine import prefigures

    key = bridge.new_study(task="A.calibrate")
    view = bridge.details("hold", key)
    assert view["sweep_variables"] == project.store_values("")
    folder = project.hold.folder(project.hold.ids()[0])
    scoped, _ = bridge._study(key)
    assert prefigures.signature(scoped, folder, "") == prefigures.signature(
        project, folder, ""
    )


def test_a_sequence_template_is_saved_read_back_and_queued(bridge, project):
    assert "saved study_sequences/both.yaml" == bridge.save_sequence(
        "both", _form(), overwrite=False
    )
    raw = yaml.safe_load((project.root / "study_sequences" / "both.yaml").read_text())
    assert raw["defaults"] == {
        "settings": {"seconds": 0},
        "checks": ["on_target"],
        "save": True,
        "on_failure": "continue",
    }
    assert raw["studies"][1] == {
        "task": "B.calibrate",
        "settings": {"seconds": 1},
        "notes": "slow",
    }
    view = bridge.sequence_view("both")
    assert view["name"] == "Calibrate both" and not view["new"]
    assert [s["task"] for s in view["studies"]] == ["A.calibrate", "B.calibrate"]
    assert view["studies"][1]["settings"] == "seconds: 1"
    assert view["defaults"]["checks"] == "on_target"

    # In the catalog at once, and queued like any study sequence.
    assert "queued 2" in bridge.add("sequence", "both")
    jobs = [project.job(i) for i in project.queue.ids()]
    assert [j.settings for j in jobs] == [{"seconds": 0}, {"seconds": 1}]
    assert all(j.on_failure == "continue" for j in jobs)


def test_saving_refuses_what_would_not_read_back(bridge):
    with pytest.raises(GuiError, match="unknown"):
        bridge.save_sequence(
            "bad",
            _form(
                studies=[
                    {"task": "Z.nothing", "settings": "", "notes": "", "extra": {}}
                ]
            ),
            overwrite=False,
        )
    with pytest.raises(GuiError, match="at least one"):
        bridge.save_sequence("empty", _form(studies=[]), overwrite=False)
    with pytest.raises(GuiError, match="name: value"):
        bridge.save_sequence(
            "x", _form(defaults={"settings": "[1, 2]"}), overwrite=False
        )
    with pytest.raises(GuiError, match="letters, digits"):
        bridge.save_sequence("has space", _form(), overwrite=False)
    with pytest.raises(GuiError, match="does not exist"):
        bridge.save_sequence("c", _form(campaign="nope"), overwrite=False)
    bridge.save_sequence("once", _form(), overwrite=False)
    with pytest.raises(GuiError, match="exists already"):
        bridge.save_sequence("once", _form(), overwrite=False)
    assert "saved" in bridge.save_sequence("once", _form(name="again"), overwrite=True)


def test_a_sequence_built_in_code_is_shown_but_saved_under_a_new_name(bridge):
    view = bridge.sequence_view("full_A")
    assert view["from_code"] is True
    assert [s["task"] for s in view["studies"]] == ["A.calibrate", "A.measure"]
    with pytest.raises(GuiError, match="adapter's code"):
        bridge.save_sequence("full_A", _form(), overwrite=False)
    layout.sequence_editor(view)  # draws


@pytest.mark.parametrize("loop", [False, True])
def test_a_sequence_built_in_code_is_copied_whole(project, monkeypatch, loop):
    studies = [
        {"task": "A.calibrate", "name": "one", "save": True, "notes": "first"},
        {
            "task": "A.measure",
            "name": "two",
            "needs": ["one"],
            "simulation_only": True,
            "parameter_targets": {"A_value": 2.0},
            "analysis": {"function": "pkg.mod:fit", "args": {"output": "x"}},
        },
    ]
    raw = {"version": 1, "name": "Both", "campaign": "c"}
    if loop:
        raw["repeat"] = {
            "studies": studies,
            "until": {"after": "two", "output": "x"},
            "set": {"B_value": {"value": "=v['B_value']", "range": ["1um", "2um"]}},
            "max_rounds": 5,
        }
    else:
        raw["studies"] = [*studies, {"task": "A.measure", "needs": []}]
    spec = parse_sequence(raw, "both")
    catalog = SimpleNamespace(sequence=lambda key: spec if key == "both" else None)
    monkeypatch.setattr(project.backend, "catalog", lambda: catalog)
    assert parse_sequence(project.sequence_raw("both"), "both") == spec


def test_per_study_keys_the_editor_does_not_show_are_kept(bridge, project):
    folder = project.root / "study_sequences"
    folder.mkdir()
    (folder / "kept.yaml").write_text(
        "name: kept\nstudies:\n- {task: A.calibrate, on_failure: continue, save: true}\n",
        "utf-8",
    )
    view = bridge.sequence_view("kept")
    assert view["studies"][0]["extra"] == {"on_failure": "continue", "save": True}
    form = _form(studies=view["studies"])
    bridge.save_sequence("kept", form, overwrite=True)
    raw = yaml.safe_load((folder / "kept.yaml").read_text())
    assert raw["studies"][0]["on_failure"] == "continue"


def test_the_browser_lists_campaigns_templates_and_sequences(bridge, project):
    project.new_campaign("tuneup_chip", "Can it all be tuned?")
    bridge.save_sequence("both", _form(), overwrite=False)
    snap = bridge.snapshot()
    sources = {
        c["key"]: c.get("source") for c in snap["catalog"] if c["kind"] == "sequence"
    }
    assert sources == {"full_A": "", "both": "study_sequences/both.yaml"}
    text = str(layout.browser_parts(snap, {"kind": "sequence", "key": "both"}, ""))
    for word in (
        "tuneup_chip",
        "Calibrate both",
        "A calibrate",
        "in the adapter's code",
    ):
        assert word in text
    # Templates show the name they are saved under: two may share a label.
    assert "both · 2 studies" in text and "full_A · 2 studies" in text
    assert "Campaigns (1)" in text


def test_the_campaign_view_counts_its_studies(bridge, project):
    project.new_campaign("tuneup_chip", "Can it all be tuned?")
    project.add("A.calibrate", campaign="tuneup_chip")
    project.add("B.calibrate", campaign="tuneup_chip", hold=True)
    view = bridge.campaign_view("tuneup_chip")
    assert view["counts"] == {"queued": 1, "on hold": 1, "completed": 0}
    assert "Can it all be tuned?" in view["readme"]
    assert view["store"] == "campaigns/tuneup_chip/store.json"
    assert view["promote_to"] == "store.json"
    layout.campaign_view(view)
    with pytest.raises(GuiError, match="no campaign"):
        bridge.campaign_view("nope")


def test_the_template_view_and_new_study_views_draw(bridge):
    view = bridge.template_view("A.calibrate")
    assert view["label"] == "A calibrate"
    layout.template_view(view)
    assert bridge.template_page("A.calibrate") is None  # a backend without it
    layout.template_page(None)
    layout.new_study_view(bridge.snapshot())
    layout.new_campaign_view()
    with pytest.raises(GuiError):
        bridge.template_view("Z.nothing")


def test_the_engine_refuses_a_sequence_where_none_can_be_kept(project, monkeypatch):
    monkeypatch.setattr(
        type(project.backend), "sequence_dir", property(lambda self: None)
    )
    with pytest.raises(QueueError, match="keeps no"):
        project.save_sequence("x", {"studies": ["A.calibrate"]})


def test_a_template_is_saved_through_a_worker_process(tmp_path):
    """The GUI reaches every project through a worker process; the
    folder a template is saved in must cross with it."""
    from qdesignoptimizer.orchestrator.engine.workspace import open_workspace

    folder = tmp_path / "a"
    folder.mkdir()
    (folder / "orchestrator.py").write_text(
        "from pathlib import Path\n"
        "from qdesignoptimizer.orchestrator.backends.fake import FakeBackend\n"
        "def make_backend():\n"
        "    return FakeBackend(Path(__file__).parent)\n",
        "utf-8",
    )
    workspace = open_workspace([folder / "orchestrator.py"], isolate=True)
    try:
        bridge = Bridge(workspace=workspace)
        assert type(bridge.project.backend).__name__ == "RemoteBackend"
        assert "saved" in bridge.save_sequence("w", _form(), overwrite=False)
        assert (folder / "study_sequences" / "w.yaml").is_file()
    finally:
        workspace.close()


# -- regressions ------------------------------------------------------------


def test_the_template_view_has_every_field_the_make_study_callback_reads(bridge):
    text = str(layout.template_view(bridge.template_view("A.calibrate")))
    for name in (
        "new-study-template",
        "new-study-name",
        "'name': 'campaign'",
        "new-study-inputs",
        "new-study-where",
        "new-study-mode",
    ):
        assert name in text


def test_promote_in_the_campaign_view_names_project_and_campaign(bridge, project):
    project.new_campaign("tuneup_chip")
    text = str(layout.campaign_view(bridge.campaign_view("tuneup_chip")))
    assert "'index': 'proj::tuneup_chip'" in text


def test_an_unchanged_template_saves_back_as_it_was(bridge, project):
    folder = project.root / "study_sequences"
    folder.mkdir()
    (folder / "same.yaml").write_text(
        "name: same\nnotes: why this exists\n"
        "defaults: {checks: on_target, notes: shared, save: true}\n"
        "studies: [A.calibrate]\n",
        "utf-8",
    )
    view = bridge.sequence_view("same")
    assert view["defaults"]["checks"] == "on_target"
    form = {
        "name": view["name"],
        "why_ordered": view["why_ordered"],
        "campaign": view["campaign"],
        "defaults": view["defaults"],
        "studies": view["studies"],
        "keep": view["keep"],
    }
    bridge.save_sequence("same", form, overwrite=True)
    raw = yaml.safe_load((folder / "same.yaml").read_text())
    assert raw["notes"] == "why this exists"
    assert raw["defaults"]["checks"] == ["on_target"]
    assert raw["defaults"]["notes"] == "shared"


def test_file_names_with_a_dash_save_and_a_newline_is_refused(bridge):
    assert "saved" in bridge.save_sequence(
        "tune-R1", _form(name="Dashed"), overwrite=False
    )
    with pytest.raises(GuiError, match="letters, digits"):
        bridge.save_sequence("abc\n", _form(), overwrite=False)


def test_a_file_named_like_a_code_sequence_is_not_shown_as_the_template(
    bridge, project
):
    folder = project.root / "study_sequences"
    folder.mkdir()
    (folder / "full_A.yaml").write_text(
        "name: shadow\nstudies: [B.calibrate]\n", "utf-8"
    )
    view = bridge.sequence_view("full_A")
    assert view["from_code"] is True
    assert [s["task"] for s in view["studies"]] == ["A.calibrate", "A.measure"]


def test_the_new_flows_work_with_several_projects_open(tmp_path):
    from qdesignoptimizer.orchestrator.engine.workspace import Workspace

    a = make_project(tmp_path / "a")
    b = make_project(tmp_path / "b")
    bridge = Bridge(workspace=Workspace([a, b], state_dir=tmp_path / "state"))
    assert bridge.sequence_view("", "b")["project"] == "b"
    key = bridge.new_study(task="b/A.calibrate")
    assert key.startswith("b/@hold/") and b.hold.ids()
    bridge.new_campaign("camp", project="b")
    assert [c.key for c in b.campaigns()] == ["camp"] and a.campaigns() == []
    assert "saved" in bridge.save_sequence("s", _form(), overwrite=False, project="b")
    assert (tmp_path / "b" / "study_sequences" / "s.yaml").is_file()
    text = str(layout.new_study_view(bridge.snapshot(), "b"))
    assert "b/A.calibrate" in text and "a/A.calibrate" not in text


def test_an_untouched_sequence_editor_is_not_unsaved(bridge):
    """What the editor draws and what its fields then report compare
    equal, so moving away asks only after a real edit."""
    bridge.save_sequence("both", _form(), overwrite=False)
    view = bridge.sequence_view("both")
    drawn = layout.sequence_fields(view)
    live = layout.seq_state(
        {
            "key": "both",
            "name": view["name"],
            "why_ordered": view["why_ordered"],
            "campaign": None,
            "d_settings": view["defaults"]["settings"],
            "d_checks": view["defaults"]["checks"],
            "d_save": "on target",
            "d_on_failure": view["defaults"]["on_failure"],
            **layout.loop_field_values(view["loop"]),
        },
        [dict(r) for r in view["studies"]],
    )
    assert live == drawn
    live["rows"][0][2] = "a note"
    assert live != drawn


def test_every_template_has_its_own_name(bridge):
    bridge.save_sequence("one", _form(name="Calibrate"), overwrite=False)
    with pytest.raises(GuiError, match="taken by 'one'"):
        bridge.save_sequence("two", _form(name="Calibrate"), overwrite=False)
    # The name of one built in code counts too.
    with pytest.raises(GuiError, match="taken by 'full_A'"):
        bridge.save_sequence(
            "copy", _form(name="Calibrate then measure A"), overwrite=False
        )
    # Saving a template again under its own name is fine.
    assert "saved" in bridge.save_sequence(
        "one", _form(name="Calibrate"), overwrite=True
    )


def test_a_name_is_checked_against_the_files_not_a_stale_catalog(project):
    """A worker's catalog may lag a save just made."""
    stale = project.backend.catalog()
    project.save_sequence("one", {"name": "Calibrate", "studies": ["A.calibrate"]})
    project.backend.catalog = lambda: stale
    with pytest.raises(QueueError, match="taken by 'one'"):
        project.save_sequence("two", {"name": "Calibrate", "studies": ["A.calibrate"]})


def test_a_new_template_never_replaces_one_saved_meanwhile(project):
    from qdesignoptimizer.orchestrator.engine.sequence import (
        SequenceError,
        save_sequence,
    )

    folder = project.sequence_dir
    save_sequence(folder, "one", {"studies": ["A.calibrate"]})
    with pytest.raises(SequenceError, match="exists already"):
        save_sequence(folder, "one", {"studies": ["A.calibrate"]})
    assert not list(folder.glob(".*.tmp"))


# -- regressions ------------------------------------------------------------


def test_keys_with_spaces_survive_a_queued_message(tmp_path):
    from qdesignoptimizer.orchestrator.app.callbacks import _queued_key
    from qdesignoptimizer.orchestrator.engine.workspace import Workspace

    a = make_project(tmp_path / "chip one")
    b = make_project(tmp_path / "b")
    bridge = Bridge(workspace=Workspace([a, b], state_dir=tmp_path / "state"))
    key = bridge.new_study(task="chip one/A.calibrate")
    queued = _queued_key(bridge.unpark(key))
    assert queued.startswith("chip one/") and bridge.details("queue", queued)
    assert _queued_key("queued x/1 -- warning, x/1: y") == "x/1"


def test_the_add_bar_keeps_campaigns_of_projects_apart(tmp_path):
    from qdesignoptimizer.orchestrator.engine.workspace import Workspace

    a = make_project(tmp_path / "a")
    b = make_project(tmp_path / "b")
    bridge = Bridge(workspace=Workspace([a, b], state_dir=tmp_path / "state"))
    bridge.new_campaign("camp", project="a")
    bridge.new_campaign("camp", project="b")
    values = [o["value"] for o in layout.campaign_options(bridge.snapshot())]
    assert sorted(values) == ["a::camp", "b::camp"]
    bridge.add("task", "b/A.calibrate", "b::camp")
    assert [r["campaign"] for r in bridge.snapshot()["rows"]] == ["camp"]
    with pytest.raises(GuiError, match="is in a, not in b"):
        bridge.add("task", "b/A.calibrate", "a::camp")


def test_a_bad_settings_value_in_a_template_is_shown_not_crashed(project, bridge):
    (project.sequence_dir).mkdir(exist_ok=True)
    (project.sequence_dir / "odd.yaml").write_text(
        "version: 1\ndefaults: {settings: 3}\nstudies: [A.calibrate]\n", "utf-8"
    )
    with pytest.raises(GuiError):
        bridge.sequence_view("odd")


# -- rename and validate -----------------------------------------------------


def test_a_sequence_template_is_renamed_when_saved_under_a_new_file_name(
    bridge, project
):
    bridge.save_sequence("one", _form(name="Calibrate"), overwrite=False)
    text = bridge.save_sequence(
        "two", _form(name="Calibrate"), overwrite=True, rename_from="one"
    )
    assert "renamed one.yaml to two.yaml" in text
    folder = project.sequence_dir
    assert (folder / "two.yaml").is_file() and not (folder / "one.yaml").exists()
    bridge.save_sequence("three", _form(name="Other"), overwrite=False)
    with pytest.raises(GuiError, match="taken"):
        bridge.save_sequence(
            "three", _form(name="Calibrate"), overwrite=True, rename_from="two"
        )
    assert (folder / "two.yaml").is_file()


def test_validate_says_what_would_stop_a_study(bridge, project):
    job_id = project.add("A.calibrate")
    assert bridge.validate(job_id) == []
    path = project.queue.folder(job_id) / "job.yaml"
    path.write_text(path.read_text("utf-8") + "checks: 5\n", "utf-8")
    assert bridge.validate(job_id)


# -- a loop made in the editor (engine/loop.py) --------------------------------


def _loop_bridge(tmp_path):
    from qdesignoptimizer.orchestrator.app.queue_state import Bridge

    from .helpers import make_project
    from .test_loops import TOY

    made = make_project(tmp_path / "loop")
    made.backend.store_path.write_text(
        '{"A_value": "8000um", "B_value": "120um"}', "utf-8"
    )
    made.backend.params = {"RO1_RF1_g": 11.795e6, "RO1_RF1_delta": 20e6}
    made.backend.specs = {
        "RO1_RF1_g": {"tolerance": 0.05, "unit": "Hz"},
        "RO1_RF1_delta": {"unit": "Hz"},
    }
    made.backend.toy = dict(TOY)
    return Bridge(project=made)


def _loop_form(**loop):
    return {
        "name": "Tune g",
        "defaults": {},
        "studies": [
            {
                "task": "A.calibrate",
                "name": "sweep",
                "settings": "sweep: {A_value: \"=linspace(r['sweep']['Lc'] - 55*um, "
                "r['sweep']['Lc'] + 55*um, 8)\"}",
                "analysis": "function: qdesignoptimizer.orchestrator.analyses:anticrossing, "
                "args: {var: A_value, near: 7.0e9, output: RO1_RF1_g, plot: false}",
                "notes": "",
                "needs": "",
                "extra": {},
            }
        ],
        "loop": {
            "on": True,
            "until_after": "sweep",
            "until_output": "RO1_RF1_g",
            "set": "B_value: {value: \"=v['B_value'] * p['RO1_RF1_g'] / "
            "r['sweep']['RO1_RF1_g']\", range: [50um, 200um]}",
            "max_rounds": 3,
            "analysis_retries": 1,
            "first": "sweep: {settings: {sweep: {A_value: [8167um, 8187um, 8207um, "
            "8217um, 8227um, 8237um, 8257um, 8277um]}}}",
            "finally": "",
            **loop,
        },
    }


def test_a_loop_is_made_in_the_editor_and_reads_back(tmp_path):
    bridge = _loop_bridge(tmp_path)
    assert bridge.loop_check(_loop_form())["problems"] == []
    bridge.save_sequence("tune_g", _loop_form(), overwrite=False)
    view = bridge.sequence_view("tune_g")
    assert view["loop"]["on"] and view["loop"]["until_output"] == "RO1_RF1_g"
    assert view["studies"][0]["name"] == "sweep"
    assert "anticrossing" in view["studies"][0]["analysis"]
    assert view["outputs"] == [{"label": "RO1_RF1_g (within 5%)", "value": "RO1_RF1_g"}]
    spec = bridge.project.backend.catalog().sequence("tune_g")
    assert spec.loop["set"]["B_value"]["range"] == ["50um", "200um"]


def test_the_editor_checks_a_loop_as_it_is_typed(tmp_path):
    bridge = _loop_bridge(tmp_path)
    found = bridge.loop_check(_loop_form())
    assert "set: B_value -> um" in found["notes"]
    assert {"label": "r['sweep']['Lc'] (um)", "value": "r['sweep']['Lc']"} in found[
        "insert"
    ]
    assert "repeat:" in found["yaml"]
    # A result the study does not give, a value in the wrong unit.
    bad = bridge.loop_check(
        _loop_form(
            set="B_value: {value: \"=r['sweep']['nope'] * 1\", range: [50um, 200um]}"
        )
    )
    assert any("nope" in x for x in bad["problems"])
    bad = bridge.loop_check(
        _loop_form(set="B_value: {value: 7GHz, range: [50um, 200um]}")
    )
    assert any("not in um" in x for x in bad["problems"])
    bad = bridge.loop_check(_loop_form(until_output="RO1_RF1_delta"))
    assert any("no tolerance" in x for x in bad["problems"])


def test_a_loops_blocks_read_into_rows_and_back_unchanged(tmp_path):
    from qdesignoptimizer.orchestrator.app import forms, loop_forms
    from qdesignoptimizer.orchestrator.app.queue_state import _loop_fields

    bridge = _loop_bridge(tmp_path)
    bridge.save_sequence(
        "tune_g",
        _loop_form(**{"finally": "A_value: {value: \"=r['sweep']['Lc'] + 1*um\"}"}),
        overwrite=False,
    )
    fields = bridge.sequence_view("tune_g")["loop"]
    for block in ("set", "first", "finally"):
        rows = loop_forms.rows(block, fields[block])
        assert rows, block
        assert loop_forms.text(block, rows) == (fields[block], [])
    (step,) = loop_forms.rows("set", fields["set"])
    assert step["var"] == "B_value" and step["lo"] == "50um"
    (first,) = loop_forms.rows("first", fields["first"])
    assert first["study"] == "sweep" and first["key"] == "settings"
    assert first["value"].startswith("{sweep: {A_value: [8167um")
    # Drawn as rows; the YAML kept, hidden, for saving.
    drawn = str(layout.loop_form(bridge.sequence_view("tune_g")))
    assert "'type': 'lrow'" in drawn and "'display': 'none'" in drawn
    # What the rows cannot hold is shown as YAML.
    assert loop_forms.rows("set", "B_value: 3") is None
    assert loop_forms.rows("finally", "A: {value: 1, range: [0, 2]}") is None
    assert _loop_fields({})["set"] == ""
    text, problems = loop_forms.text("set", [{"var": "", "value": "=1"}])
    assert problems == ["row 1: name the design variable"]
    assert forms.unread(text) == {"wrong": problems[0]}  # no form saves it
