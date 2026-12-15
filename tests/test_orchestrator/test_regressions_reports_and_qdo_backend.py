"""Engine and backend regressions: folders that move, ids and files, the
command line, reports and reused points, the QDO backend and the
anticrossing fit."""

from __future__ import annotations

import io
import json
import shutil
import sys
import threading
from types import SimpleNamespace

import pytest
import yaml

from qdesignoptimizer.design_analysis_types import OptTarget
from qdesignoptimizer.orchestrator import analyses
from qdesignoptimizer.orchestrator.backends import qdo, qdo_modes, qdo_report
from qdesignoptimizer.orchestrator.backends.qdo_files import PropTo
from qdesignoptimizer.orchestrator.engine import campaign as cp
from qdesignoptimizer.orchestrator.engine import cli, code_change, flow
from qdesignoptimizer.orchestrator.engine import loop as lp
from qdesignoptimizer.orchestrator.engine import prefigures, report
from qdesignoptimizer.orchestrator.engine import state as st
from qdesignoptimizer.orchestrator.engine.analysis import numbers
from qdesignoptimizer.orchestrator.engine.backend import (
    Catalog,
    SequenceEntry,
    SequenceSpec,
    SubjectSpec,
    TaskSpec,
)
from qdesignoptimizer.orchestrator.engine.queue import QueueError
from qdesignoptimizer.orchestrator.engine.runner import Runner
from qdesignoptimizer.orchestrator.engine.workspace import Workspace

from .helpers import make_project
from .test_loops import project as loop_project  # noqa: F401 -- a fixture
from .test_report import ADAPTER


@pytest.fixture
def project(tmp_path):
    return make_project(tmp_path / "proj")


# -- folders that move ---------------------------------------------------------


def test_pictures_drawn_late_do_not_make_a_moved_study_anew(project):
    job_id = project.add("A.measure")
    project.backend.preview = lambda folder, campaign=None: (
        project.park(job_id) and [{"name": "chip"}] or [{"name": "chip"}]
    )
    prefigures.make(project, project.queue.folder(job_id), None)
    assert not project.queue.folder(job_id).exists()
    project.unpark(job_id)
    assert project.queue.ids() == [job_id]


def test_a_stray_folder_in_a_studys_place_is_moved_aside(project):
    job_id = project.add("A.measure")
    project.park(job_id)
    stray = project.queue.folder(job_id)
    stray.mkdir()
    (stray / "notes.txt").write_text("mine", "utf-8")
    project.unpark(job_id)
    assert project.queue.ids() == [job_id]
    (kept,) = project.queue.removed_dir.glob(f"*_{job_id}/notes.txt")
    assert kept.read_text("utf-8") == "mine"
    # The same when a runner that died had the study claimed.
    project.queue.claim(job_id)
    stray.mkdir()
    assert project.queue.recover_claimed() == [job_id]
    assert project.queue.ids() == [job_id]


def _open_for(path, seconds):
    """Hold ``path`` open, as a scanner does: Windows refuses to replace it."""
    handle = open(path, encoding="utf-8")  # noqa: SIM115
    threading.Timer(seconds, handle.close).start()


def test_a_file_held_open_for_a_moment_is_still_written(project):
    job_id = project.add("A.measure")
    _open_for(project.queue.folder(job_id) / "task.yaml", 0.3)
    project.queue.write_file(job_id, "task.yaml", "value: 5.0\n")
    text = (project.queue.folder(job_id) / "task.yaml").read_text("utf-8")
    assert text == "value: 5.0\n"


def test_a_study_that_cannot_be_pointed_at_the_restart_is_named(project, monkeypatch):
    ids = project.add_sequence(project.backend.catalog().sequence("full_A"))
    outside = project.add("B.measure", needs=[ids[0]])

    def refused(job_id, name, text):
        raise PermissionError(13, "in use")

    monkeypatch.setattr(project.queue, "write_file", refused)
    _, skipped = code_change.restart(project, "s001")
    assert skipped == [outside]


# -- ids and files ---------------------------------------------------------------


def test_a_study_whose_name_ends_like_a_requeued_copys_is_its_own(project):
    tasks = [
        TaskSpec(k, "A", k, family="measure", minutes=0.1)
        for k in ("A.kappa", "A.kappa_r2")
    ]
    project.backend.catalog = lambda: Catalog(
        tasks=tasks, sequences=[], subjects=[SubjectSpec("A", "A")]
    )
    ids = project.add_sequence(
        SequenceSpec(
            "two", "two", (SequenceEntry("A.kappa"), SequenceEntry("A.kappa_r2"))
        )
    )
    assert ids == ["s001-two-a_kappa", "s001-two-a_kappa-r2"]
    Runner(project).run()
    for job_id in ids:
        (run,) = project.runs_of(job_id)
        assert run.name.startswith(f"{job_id}_2")
        assert project.need_state(job_id) == "done"


def test_a_job_file_that_is_not_utf8_holds_the_queue_with_a_reason(project):
    job_id = project.add("A.measure")
    path = project.queue.folder(job_id) / "job.yaml"
    path.write_bytes(path.read_bytes() + "# gap 5 µm\n".encode("cp1252"))
    assert "UTF-8" in project.problems(job_id)[0]
    result = Runner(project).run()
    assert "UTF-8" in result.message
    assert project.queue.ids() == [job_id]


@pytest.mark.parametrize("hours", ["2h", -1, [2]])
def test_a_time_limit_that_is_no_number_is_refused(project, hours):
    job_id = project.add("A.measure", {"timeout_hours": hours})
    (problem,) = project.problems(job_id)
    assert "number of hours" in problem
    result = Runner(project).run()
    assert result.status == st.ERROR and project.queue.ids() == [job_id]


def test_a_campaign_cut_off_while_it_is_made_is_none(project, monkeypatch):
    real = shutil.copyfile

    def held(*args, **kwargs):
        raise PermissionError(13, "in use")

    project.backend.store_path.write_text('{"A_value": 1.0}', "utf-8")
    monkeypatch.setattr(cp.shutil, "copyfile", held)
    with pytest.raises(OSError):
        project.new_campaign("mesh", "q")
    assert project.campaigns() == []
    monkeypatch.setattr(cp.shutil, "copyfile", real)
    project.new_campaign("mesh", "q")
    assert [(c.key, c.own_store) for c in project.campaigns()] == [("mesh", True)]


# -- the command line ------------------------------------------------------------


def test_needs_takes_the_ids_the_command_line_prints(tmp_path):
    both = Workspace(
        [make_project(tmp_path / "chipA"), make_project(tmp_path / "chipB")]
    )
    (a, b) = both.projects.values()
    own, other = both.name_of(a), both.name_of(b)
    assert cli._needs([f"{own}/x-1", "L01"], a, both) == ["x-1", "L01"]
    with pytest.raises(QueueError, match="own project"):
        cli._needs([f"{other}/x-1"], a, both)


def test_standard_input_is_read_as_utf8_whatever_the_console(monkeypatch):
    text = "notes: 5 µm, κ/2π\n"
    for raw in (text.encode("utf-8"), text.replace("\n", "\r\n").encode("utf-8-sig")):
        piped = io.TextIOWrapper(io.BytesIO(raw), encoding="cp1252")
        monkeypatch.setattr(sys, "stdin", piped)
        assert cli._stdin() == text
    monkeypatch.setattr(
        sys, "stdin", io.TextIOWrapper(io.BytesIO(text.encode("utf-16")))
    )
    with pytest.raises(QueueError, match="UTF-8"):
        cli._stdin()


# -- reports and reused points ----------------------------------------------------


def test_the_plot_of_a_failed_analysis_is_in_the_report(loop_project):  # noqa: F811
    from .test_loops import FIT

    far = [f"{x}um" for x in (8300, 8320, 8340, 8360, 8380, 8400, 8420, 8440)]
    fit = {"function": FIT["function"], "args": {**FIT["args"], "plot": True}}
    job_id = loop_project.add("A.calibrate", {"sweep": {"A_value": far}}, analysis=fit)
    Runner(loop_project).run()
    (run,) = loop_project.runs_of(job_id)
    assert run.name.endswith("_failed")
    (collected,) = report.collect(Workspace([loop_project]), [run.name])
    (picture,) = collected["pictures"]
    assert picture["path"] == str(run / "anticrossing.png")


def test_a_loops_write_is_found_by_its_variable_not_its_value(project):
    rounds = [{"gap_a": "100um", "gap_b": "90um"}, {"gap_b": "100um"}, {}]
    state = {
        "id": "L01",
        "spec": {"until": {"output": "g"}},
        "history": [
            {"round": n, "until": {"run": f"R{n}"}, "writes": [{"values": values}]}
            for n, values in enumerate(rounds, 1)
        ],
    }
    st.write_json(lp.path_of(project, "L01"), state)
    latest = {"set_by": "loop L01", "value": "100um"}
    assert report.loop_write(project.backend, latest, "gap_a")["from"] == "R1"
    assert report.loop_write(project.backend, latest, "gap_b")["from"] == "R2"


def test_points_are_not_reused_when_a_value_of_the_swept_variable_changed(project):
    backend = project.backend
    backend.store_path.write_text('{"A_value": "10um", "B_value": "0um"}', "utf-8")
    backend.specs = {"L": {"unit": "um"}}
    job_id = project.add(
        "A.measure",
        {"sweep": {"A_value": ["8um", "12um"]}},
        parameter_targets={"L": "=v['A_value']"},
    )
    Runner(project).run()
    (run,) = project.runs_of(job_id)
    again = project.queue.requeue(run, project.words)
    # The same at the store's 10um, not at the points.
    text = "L: \"=v['A_value'] * v['A_value'] / (10*um)\"\n"
    project.queue.write_file(again, "parameter_targets.yaml", text)
    Runner(project).run()
    points = json.loads(
        (project.runs_of(job_id)[-1] / "points.json").read_text("utf-8")
    )
    assert [p.get("reused_from") for p in points] == [None, None]


# -- the qdo backend --------------------------------------------------------------


def _target(**changed):
    given = {
        "target_param_type": "freq",
        "involved_modes": ["resonator_1"],
        "design_var": "length",
        "design_var_constraint": {"larger_than": "5um", "smaller_than": "9000um"},
        "prop_to": PropTo("1 / v['length']"),
        "independent_target": True,
    }
    return OptTarget(**{**given, **changed})


@pytest.mark.parametrize(
    "bounds, said",
    [
        ({"larger_than": "5um", "smaller_than": "9000um"}, ""),
        ({"larger_than": "5um"}, "no smaller_than"),
        ({"larger_than": "0.005mm", "smaller_than": "9000um"}, "must be in um"),
        ({"larger_than": "9000um", "smaller_than": "5um"}, "is above"),
        ({"larger_than": "8000um", "smaller_than": "8000um"}, ""),  # held there
        ({"larger_than": "5 u m?", "smaller_than": "9000um"}, "not a value"),
        ({"larger_than": "=1*um", "smaller_than": "9000um"}, ""),
    ],
)
def test_bounds_the_step_could_not_use_are_said_before_the_solve(bounds, said):
    found = qdo._bound_problems(
        _target(design_var_constraint=bounds), {"length": "8000 um"}
    )
    assert len(found) == bool(said) and said in " ".join(found)


def test_a_target_that_lacks_what_its_step_needs_is_refused():
    known = {"resonator_1_freq"}
    assert qdo._step_problems(_target(), known) == []
    (said,) = qdo._step_problems(_target(prop_to=None), known)
    assert "no prop_to" in said
    reads = _target(prop_to=PropTo("p['qubit_2_freq'] / v['length']"))
    (said,) = qdo._step_problems(reads, known)
    assert "qubit_2_freq" in said and "does not measure" in said
    assert qdo._step_problems(reads, known | {"qubit_2_freq"}) == []
    assert qdo._step_problems(reads, None) == []


def test_kappa_is_measured_only_through_ports():
    study = SimpleNamespace(modes=["resonator_1"], port_list=[], jj_setup={})
    names = ["resonator_1_freq", "resonator_1_kappa"]
    assert qdo._unmeasured_kappas(study, names) == {"resonator_1_kappa"}
    study.port_list = [("line", "start", 50)]
    assert qdo._unmeasured_kappas(study, names) == set()


def test_the_reports_kappa_is_from_the_study_that_measured_it(tmp_path):
    from qdesignoptimizer.utils.names_design_variables import design_var_lj
    from qdesignoptimizer.utils.names_parameters import param_nonlin

    runs = []
    for name, outputs in (
        ("kappa", {"resonator_1_kappa": 1.1e6}),
        (
            "qubit",
            {
                "qubit_1_freq": 4e9,
                "resonator_1_freq": 6e9,
                param_nonlin("qubit_1", "qubit_1"): 2e8,
                param_nonlin("qubit_1", "resonator_1"): 1e6,
            },
        ),
    ):
        folder = tmp_path / name
        (folder / "resolved").mkdir(parents=True)
        for place in (folder, folder / "resolved"):
            (place / "design_variables.json").write_text(
                json.dumps({design_var_lj("qubit_1"): "12nH"}), "utf-8"
            )
            (place / "parameter_targets.yaml").write_text(yaml.safe_dump({}), "utf-8")
        runs.append(
            {"id": name, "task": name, "folder": folder, "outputs": outputs}
            | {"targets": [], "committed": {}, "started": f"2026-01-0{len(runs) + 1}"}
        )
    made = qdo_report.table(runs, {})
    assert any("1.1" in str(row) for row in made["display"]["rows"] if "κ" in str(row))
    assert any("κ of resonator_1: measured by kappa" in n for n in made["notes"])


def test_a_step_may_read_a_participation_ratio():
    study = SimpleNamespace(
        modes=["qubit_1"], port_list=[], jj_setup={"jj_1": {"Lj_variable": "x"}}
    )
    known = qdo.study_parameters(study)
    assert known["qubit_1_in_jj_1_participation_ratio"] == "eigenmode"
    study.jj_setup["jj_1"]["junction_type"] = "linear"
    assert "qubit_1_in_jj_1_participation_ratio" not in qdo.study_parameters(study)


def test_a_sweep_is_not_checked_for_a_step_it_does_not_take():
    backend = SimpleNamespace(
        settings_keys=lambda: {"iterations"}, default_settings=lambda task: {}
    )
    settings = {"iterations": 3}
    job = SimpleNamespace(task="x", settings=settings)
    assert qdo.QDOBackend._tunes(backend, job)
    settings["sweep"] = {"length": ["1um", "2um"]}
    assert not qdo.QDOBackend._tunes(backend, job)


# -- reports and the command line ---------------------------------------------------


def test_an_analysis_value_in_mhz_counts_in_the_parameters_own_unit(tmp_path):
    project = make_project(tmp_path / "p")
    project.backend.specs = {"g": {"unit": "Hz"}}
    values = {
        "g": {"value": 0.6, "unit": "MHz", "error": None},
        "other": {"value": 3.0, "unit": "MHz", "error": None},
        "flag": {"value": True, "unit": None, "error": None},
    }
    plain = numbers(values, project.backend)
    assert plain == {"g": pytest.approx(0.6e6), "other": 3.0}
    assert numbers(values) == {"g": 0.6, "other": 3.0}


def test_a_report_corrects_a_result_written_in_the_wrong_unit(tmp_path):
    project = make_project(tmp_path / "p")
    project.backend.specs = {"g": {"unit": "Hz"}}
    project.add("A.measure")
    Runner(project).run()
    (folder,) = project.queue.completed()
    record = st.result_of(folder)
    record["outputs"]["g"] = 0.6
    record["values"] = {"g": {"value": 0.6, "unit": "MHz", "error": None}}
    st.write_json(folder / st.RESULT_FILE, record)
    workspace = Workspace([project])
    (run,) = report.collect(workspace, [report.completed_runs(workspace)[0]["key"]])
    assert run["outputs"]["g"] == pytest.approx(0.6e6)


def _table_hook(title):
    def hook(runs, fabrication):
        rows = [[r["id"], fabrication.get("q", "")] for r in runs]
        shown = {"columns": ["Mode", "Quantity"], "rows": [["q", "f"], ["", "Lj"]]}
        picture = {"png": "", "caption": title}
        return {"title": "T", "columns": ["Mode", "Fabricated"], "rows": rows} | {
            "display": shown,
            "notes": ["the same note"],
            "picture": picture,
            "picture_title": "Frequencies",
        }

    return hook


def test_each_design_has_its_own_rows_in_the_reports_table():
    one = SimpleNamespace(report_table=_table_hook("a"))
    two = SimpleNamespace(report_table=_table_hook("b"))
    runs = [
        {"project": "p", "campaign": "", "id": "1", "folder": "x", "_backend": one},
        {"project": "p", "campaign": "c", "id": "2", "folder": "x", "_backend": one},
        {"project": "q", "campaign": "", "id": "3", "folder": "x", "_backend": two},
    ]
    fabrications = {"p": {"q": "9 kOhm"}, "q": {}}
    made = report.table(runs, fabrications)
    assert made["columns"] == ["Design", "Mode", "Fabricated"]
    assert made["rows"] == [
        ["p", "1", "9 kOhm"],
        ["p · c", "2", "9 kOhm"],
        ["q", "3", ""],
    ]
    assert [r[0] for r in made["display"]["rows"]] == ["p", "", "p · c", "", "q", ""]
    assert made["notes"] == ["the same note"]
    assert [p["title"] for p in made["pictures"]] == [
        "Frequencies: p",
        "Frequencies: p · c",
        "Frequencies: q",
    ]
    alone = report.table(runs[:1], fabrications)
    assert alone["columns"] == ["Mode", "Fabricated"]
    assert [p["title"] for p in alone["pictures"]] == ["Frequencies"]


def _flow_run(n, campaign="", committed=None, ran_with=None, project="p"):
    return {
        "id": f"s{n}",
        "task": f"t{n}",
        "project": project,
        "campaign": campaign,
        "started": f"2026-01-0{n}",
        "targets": [],
        "status": "done",
        "committed": committed or {},
        "ran_with": ran_with or {},
    }


def test_the_flow_keeps_the_stores_of_campaigns_and_projects_apart():
    runs = [
        _flow_run(1, "", {"a": "1um"}),
        _flow_run(2, "x", {"a": "2um"}, {"a": "1um"}),  # made from the project's
        _flow_run(3, "y", {}, {"a": "1um"}),  # too, after x wrote its own
        _flow_run(4, "", {}, {"a": "2um"}),  # promoted from x
        _flow_run(5, "", {}, {"a": "1um"}, project="q"),
    ]
    edges = {(e["source"], e["target"]) for e in flow.graph(runs)["edges"]}
    assert edges == {("s1", "s2"), ("s1", "s3"), ("s2", "s4")}


@pytest.mark.parametrize(
    "text, said",
    [
        ("q: {kind: squid, asymmetry: 1.5}", "not in"),
        ("q: {kind: squid, asymmetry: much}", "not a number"),
        ("q: squid", "give it keys"),
    ],
)
def test_a_mode_that_does_not_read_is_named(tmp_path, text, said):
    (tmp_path / "modes.yaml").write_text(text, "utf-8")
    with pytest.raises(ValueError, match=f"modes.yaml: q: .*{said}"):
        qdo_modes.load(tmp_path)


def test_a_mode_with_a_junction_is_a_transmon_in_the_picture(tmp_path, monkeypatch):
    from qdesignoptimizer.utils.names_design_variables import design_var_lj

    (tmp_path / "design_variables.json").write_text(
        json.dumps({design_var_lj("qubit_2"): "12nH"}), "utf-8"
    )
    outputs = {"qubit_2_freq": 4e9, "resonator_1_freq": 6e9}
    run = {"id": "a", "folder": tmp_path, "outputs": outputs, "targets": []}
    lanes = []
    monkeypatch.setattr(qdo_modes, "picture", lanes.extend)
    qdo_report.table([run], {})
    assert {x["mode"]: x["kind"] for x in lanes} == {
        "qubit_2": "transmon",
        "resonator_1": "resonator",
    }


def test_a_loops_target_is_the_one_it_was_judged_against():
    backend = SimpleNamespace(parameter_targets=lambda: {"g": 0.8e6})
    judged = {"value": 0.606, "unit": "MHz", "deviation": 0.01, "kind": "rel"}
    assert report._loop_target(backend, "g", judged) == "0.6 MHz"
    judged.update(kind="abs", deviation=0.006)
    assert report._loop_target(backend, "g", judged) == "0.6 MHz"
    assert "8" in report._loop_target(backend, "g", {})  # not judged yet


def test_a_note_of_several_lines_stays_one_fact(project):
    project.add("A.measure", why="first\n# not a heading\n\n- nor a fact")
    Runner(project).run()
    workspace = Workspace([project])
    runs = report.collect(workspace, [report.completed_runs(workspace)[0]["key"]])
    text = report.full(runs, flow=False)
    assert "- **Why:** first / # not a heading / - nor a fact\n" in text


def test_the_full_report_has_the_studies_in_the_order_they_ran(project):
    first, second = project.add("A.measure"), project.add("B.measure")
    Runner(project).run()
    workspace = Workspace([project])
    newest_first = report.default_selection(report.completed_runs(workspace))
    text = report.full(report.collect(workspace, newest_first), flow=False)
    assert text.index(f"Study: {first}") < text.index(f"Study: {second}")


@pytest.fixture
def ref(project, monkeypatch):
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    (project.root / "orchestrator.py").write_text(ADAPTER, "utf-8")
    return str(project.root / "orchestrator.py")


@pytest.mark.parametrize(
    "words",
    [
        ["add", "A.measure", "--settings", "@nofile.json"],
        ["add", "A.measure", "--analysis", "nofile.yaml"],
        ["add", "A.measure", "--analysis", "BAD"],
        ["add", "A.measure", "--values", "nofile.json"],
    ],
)
def test_a_file_that_does_not_read_is_a_message(ref, tmp_path, capsys, words):
    bad = tmp_path / "bad.yaml"
    bad.write_text("a: [", "utf-8")
    assert cli.main([ref, *(str(bad) if w == "BAD" else w for w in words)]) == 2
    assert "nofile" in (said := capsys.readouterr().err) or "bad.yaml" in said


def test_requeue_takes_a_studys_id(ref, project, capsys):
    job_id = project.add("A.measure")
    Runner(project).run()
    assert cli.main([ref, "requeue", job_id]) == 0
    assert project.queue.ids() == [f"{job_id}_r2"]
    assert cli.main([ref, "requeue", "nothing"]) == 1
    assert "no such completed study" in capsys.readouterr().err


# -- the anticrossing fit ---------------------------------------------------------


@pytest.mark.parametrize("missing", [None, float("nan"), "gone"])
def test_a_point_that_lost_a_mode_is_left_out_of_the_fit(missing):
    records = []
    for n, x in enumerate((8100, 8130, 8160, 8190, 8210, 8240, 8270, 8300)):
        half = ((0.4e6 * (x - 8200)) ** 2 + 6e6**2) ** 0.5
        params = {
            "qubit_freq": 4.5e9,
            "lower_freq": 7e9 - half,
            "upper_freq": 7e9 + half,
        }
        if n == 2 and missing == "gone":
            del params["upper_freq"]
        elif n == 2:
            params["upper_freq"] = missing
        records.append({"values": {"L": f"{x}um"}, "parameters": params})
    made = analyses.anticrossing(records, "L", near=7e9, plot=False)
    assert made["ok"] and made["outputs"]["g"]["value"] == pytest.approx(6e6, rel=1e-6)
    assert "1 left out" in made["message"]
