"""A campaign's own parameter targets: its studies run against them in
place of the project's."""

from __future__ import annotations

import json

import pytest
import yaml

from qdesignoptimizer.orchestrator.engine import campaign as cp
from qdesignoptimizer.orchestrator.engine import cli
from qdesignoptimizer.orchestrator.engine import report as rp
from qdesignoptimizer.orchestrator.engine.queue import QueueError
from qdesignoptimizer.orchestrator.engine.runner import Runner

from .helpers import make_project

PARAMS = "parameter_targets.yaml"


@pytest.fixture
def project(tmp_path):
    made = make_project(tmp_path / "proj")
    made.backend.params = {"A_freq": 5e9, "B_freq": 6e9}
    return made


def _ran_against(project, job_id) -> dict:
    (folder,) = (f for f in project.queue.completed() if f.name.startswith(job_id))
    return yaml.safe_load((folder / PARAMS).read_text("utf-8"))


def test_a_campaign_sets_only_targets_the_project_has_as_numbers(project):
    project.new_campaign("high_readout")
    with pytest.raises(QueueError, match="no parameter target"):
        project.set_targets("high_readout", {"C_freq": 1e9}, why="x")
    with pytest.raises(QueueError, match="not a number"):
        project.set_targets("high_readout", {"A_freq": "6.5GHz"}, why="x")
    with pytest.raises(QueueError, match="does not exist"):
        project.set_targets("nowhere", {"A_freq": 6.5e9}, why="x")
    with pytest.raises(QueueError, match="its code"):
        project.set_targets("", {"A_freq": 6.5e9}, why="x")
    # Nothing was written by a refused call.
    assert not (project.root / "campaigns" / "high_readout" / PARAMS).exists()


def test_a_set_target_is_recorded_and_can_be_taken_out_again(project):
    project.new_campaign("high_readout")
    changed = project.set_targets(
        "high_readout", {"A_freq": "6.5e9"}, why="a higher readout", by="me"
    )
    assert changed == {"A_freq": 6.5e9}
    folder = project.root / "campaigns" / "high_readout"
    assert yaml.safe_load((folder / PARAMS).read_text("utf-8")) == {"A_freq": 6.5e9}
    (record,) = json.loads((folder / cp.TARGETS_META).read_text("utf-8"))["A_freq"]
    assert record["value"] == 6.5e9 and record["before"] is None
    assert record["why"] == "a higher readout" and record["by"] == "me"
    assert record["written"]
    # The same value again changes nothing and records nothing.
    assert project.set_targets("high_readout", {"A_freq": 6.5e9}, why="again") == {}
    assert project.campaign_targets("high_readout") == {
        "A_freq": {"value": 6.5e9, "campaign": "high_readout", "project": 5e9}
    }
    # Taken out: back to the project's, the file gone, the record kept.
    assert project.set_targets("high_readout", {"A_freq": ""}, why="back") == {
        "A_freq": None
    }
    assert not (folder / PARAMS).exists()
    assert project.campaign_targets("high_readout") == {}
    records = json.loads((folder / cp.TARGETS_META).read_text("utf-8"))["A_freq"]
    assert [r["value"] for r in records] == [6.5e9, None]


def test_a_sub_campaign_s_target_wins_over_its_parent_s(project):
    project.new_campaign("tuneup")
    project.new_campaign("tuneup/q1", own_store=False)
    project.set_targets("tuneup", {"A_freq": 6.5e9, "B_freq": 7e9}, why="x")
    project.set_targets("tuneup/q1", {"A_freq": 6.6e9}, why="y")
    assert project.backend.parameter_targets(campaign="tuneup/q1") == {
        "A_freq": 6.6e9,
        "B_freq": 7e9,
    }
    assert project.backend.parameter_targets(campaign="tuneup") == {
        "A_freq": 6.5e9,
        "B_freq": 7e9,
    }
    assert project.backend.parameter_targets(campaign="") == {
        "A_freq": 5e9,
        "B_freq": 6e9,
    }
    found = project.campaign_targets("tuneup/q1")
    assert found["A_freq"]["campaign"] == "tuneup/q1"
    assert found["B_freq"]["campaign"] == "tuneup"


def test_a_campaign_study_runs_against_its_campaign_s_targets(project):
    project.new_campaign("high_readout")
    project.set_targets("high_readout", {"A_freq": 6.5e9}, why="x")
    in_campaign = project.add("A.calibrate", campaign="high_readout")
    outside = project.add("A.calibrate")
    own = project.add(
        "A.calibrate", campaign="high_readout", parameter_targets={"A_freq": 7e9}
    )
    Runner(project).run()
    assert _ran_against(project, in_campaign) == {"A_freq": 6.5e9, "B_freq": 6e9}
    assert _ran_against(project, outside) == {"A_freq": 5e9, "B_freq": 6e9}
    # A study's own target wins over its campaign's.
    assert _ran_against(project, own)["A_freq"] == 7e9


def test_a_target_set_while_a_study_waits_is_the_one_it_runs_against(project):
    project.new_campaign("high_readout")
    job_id = project.add("A.calibrate", campaign="high_readout")
    project.set_targets("high_readout", {"A_freq": 6.5e9}, why="after queueing")
    Runner(project).run()
    assert _ran_against(project, job_id)["A_freq"] == 6.5e9
    # Changed afterwards: the completed study keeps what it ran with.
    project.set_targets("high_readout", {"A_freq": 6.6e9}, why="later")
    assert _ran_against(project, job_id)["A_freq"] == 6.5e9


def test_a_targets_file_that_is_not_numbers_stops_the_study(project):
    project.new_campaign("high_readout")
    folder = project.root / "campaigns" / "high_readout"
    (folder / PARAMS).write_text("A_freq: 6.5GHz\n", "utf-8")
    with pytest.raises(QueueError, match="A_freq is not a number"):
        project.campaign_targets("high_readout")
    with pytest.raises(cp.CampaignError, match="A_freq is not a number"):
        project.backend.parameter_targets(campaign="high_readout")


def test_the_cli_sets_lists_and_takes_out_a_target(project, capsys):
    adapter = project.root / "orchestrator.py"
    adapter.write_text(
        "from qdesignoptimizer.orchestrator.backends.fake import FakeBackend\n"
        "from pathlib import Path\n"
        "def make_backend():\n"
        "    backend = FakeBackend(Path(__file__).parent)\n"
        "    backend.params = {'A_freq': 5e9}\n"
        "    return backend\n",
        "utf-8",
    )
    ref = str(adapter)
    assert cli.main([ref, "campaign", "new", "high_readout"]) == 0
    capsys.readouterr()
    assert cli.main([ref, "campaign", "target", "high_readout"]) == 0
    assert "sets no parameter targets" in capsys.readouterr().out
    # --why is required: it goes in the record.
    assert cli.main([ref, "campaign", "target", "high_readout", "A_freq=6.5e9"]) == 2
    assert (
        cli.main(
            [ref, "campaign", "target", "high_readout", "A_freq=6.5e9", "--why", "w"]
        )
        == 0
    )
    assert "high_readout: A_freq = 6.5e+09" in capsys.readouterr().out
    assert cli.main([ref, "campaign", "target", "high_readout"]) == 0
    out = capsys.readouterr().out
    assert "A_freq = 6.5e+09" in out and "the project's: 5000000000.0" in out
    assert (
        cli.main([ref, "campaign", "target", "high_readout", "A_freq=", "--why", "w"])
        == 0
    )
    assert "back to the project's" in capsys.readouterr().out
    assert cli.main([ref, "campaign", "target", "high_readout", "C=1", "--why", "w"])


def test_the_report_names_the_targets_a_campaign_sets(project):
    project.new_campaign("high_readout")
    assert "targets" not in project.backend.report_design("high_readout")
    project.set_targets("high_readout", {"A_freq": 6.5e9}, why="x")
    design = project.backend.report_design("high_readout")
    assert design["targets"] == [
        {
            "name": "A_freq",
            "value": 6.5e9,
            "campaign": "high_readout",
            "project": 5e9,
        }
    ]
    assert "targets" not in project.backend.report_design("")
    lines = rp._campaign_target_lines(  # pylint: disable=protected-access
        {**design, "campaign": "high_readout"}, "##"
    )
    text = "\n".join(lines)
    assert "## Parameter targets of the campaign" in text
    assert "6.5e+09" in text and "5e+09" in text and "campaign high_readout" in text
    assert rp._campaign_target_lines({}, "##") == []  # pylint: disable=protected-access


def test_a_broken_targets_file_fails_the_study_that_would_use_it(project):
    project.new_campaign("high_readout")
    folder = project.root / "campaigns" / "high_readout"
    (folder / PARAMS).write_text("A_freq: 6.5GHz\n", "utf-8")
    job_id = project.add("A.calibrate", campaign="high_readout")
    Runner(project).run()
    (done,) = (f for f in project.queue.completed() if f.name.startswith(job_id))
    result = json.loads((done / "result.json").read_text("utf-8"))
    assert result["status"] == "failed"
    assert "A_freq is not a number" in json.dumps(result)


def test_a_target_written_by_hand_as_6_5e9_is_read_as_a_number(project):
    """YAML reads ``6.5e9`` as text (it wants ``6.5e+9``): the notation
    the CLI takes is taken in the file too."""
    project.new_campaign("high_readout")
    folder = project.root / "campaigns" / "high_readout"
    (folder / PARAMS).write_text("A_freq: 6.5e9\nB_freq: 7\n", "utf-8")
    assert project.backend.parameter_targets(campaign="high_readout") == {
        "A_freq": 6.5e9,
        "B_freq": 7,
    }
    job_id = project.add("A.calibrate", campaign="high_readout")
    Runner(project).run()
    assert _ran_against(project, job_id)["A_freq"] == 6.5e9


def test_a_misspelt_target_in_the_file_is_refused_and_can_be_taken_out(project):
    project.new_campaign("high_readout")
    folder = project.root / "campaigns" / "high_readout"
    (folder / PARAMS).write_text("A_frq: 6.5e+9\n", "utf-8")
    with pytest.raises(cp.CampaignError, match="A_frq.*does not have"):
        project.backend.parameter_targets(campaign="high_readout")
    # The project's own targets are not touched by it.
    assert project.backend.parameter_targets(campaign="")["A_freq"] == 5e9
    # Setting an unknown name is still refused; taking one out is not.
    with pytest.raises(QueueError, match="no parameter target"):
        project.set_targets("high_readout", {"A_frq": 1.0}, why="x")
    assert project.set_targets("high_readout", {"A_frq": None}, why="a typo") == {
        "A_frq": None
    }
    assert not (folder / PARAMS).exists()
    assert project.backend.parameter_targets(campaign="high_readout")["A_freq"] == 5e9


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", float("nan")])
def test_a_target_that_is_not_finite_is_refused(project, value):
    project.new_campaign("high_readout")
    with pytest.raises(QueueError, match="not a number"):
        project.set_targets("high_readout", {"A_freq": value}, why="x")
    folder = project.root / "campaigns" / "high_readout"
    assert not (folder / PARAMS).exists()
    (folder / PARAMS).write_text("A_freq: .nan\n", "utf-8")
    with pytest.raises(cp.CampaignError, match="A_freq is not a number"):
        project.backend.parameter_targets(campaign="high_readout")


@pytest.mark.parametrize("text", ["{not json", "[]"])
def test_a_broken_record_is_not_overwritten(project, text):
    project.new_campaign("high_readout")
    meta = project.root / "campaigns" / "high_readout" / cp.TARGETS_META
    meta.write_text(text, "utf-8")
    with pytest.raises(QueueError, match="correct or remove it first"):
        project.set_targets("high_readout", {"A_freq": 6.5e9}, why="x")
    assert meta.read_text("utf-8") == text
    assert not (meta.parent / PARAMS).exists()


def test_a_loop_in_a_campaign_steps_towards_its_campaign_s_target(tmp_path):
    """``p[...]`` in a loop's ``set:`` and the ``until`` verdict use the
    campaign's target: a loop whose file names a campaign tunes for it."""
    from qdesignoptimizer.orchestrator.engine import loop as lp
    from qdesignoptimizer.orchestrator.engine.sequence import parse_sequence

    from . import test_loops as tl

    project = make_project(tmp_path / "p")
    project.backend.store_path.write_text(
        json.dumps({"A_value": "8000um", "B_value": "120um"}), "utf-8"
    )
    project.backend.params = {"RO1_RF1_g": 11.795e6, "RO1_RF1_delta": 20e6}
    project.backend.specs = {
        "RO1_RF1_g": {"tolerance": 0.05, "unit": "Hz"},
        "RO1_RF1_delta": {"unit": "Hz"},
    }
    project.backend.toy = dict(tl.TOY)
    project.new_campaign("stronger", own_store=False)
    # The toy's g is 12.16 MHz * B / 100um: 13.376 MHz needs B = 110um.
    project.set_targets("stronger", {"RO1_RF1_g": 13.376e6}, why="a stronger g")
    spec = parse_sequence(
        {
            "version": 1,
            "name": "Tune g",
            "campaign": "stronger",
            # pylint: disable-next=protected-access
            "repeat": tl._repeat(),
        },
        "tune_g",
    )
    loop_id = project.add_loop(spec, why="tune g")
    Runner(project).run()
    state = lp.load(project, loop_id)
    assert state["status"] == lp.CONVERGED, state["message"]
    step = state["history"][0]["step"]["values"]["B_value"]
    assert float(step.replace("um", "")) == pytest.approx(110.0, rel=2e-3)
