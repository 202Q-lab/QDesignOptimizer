"""Analyses: declared outputs with units, judged, kept, run again."""

from __future__ import annotations

import io
import json
import textwrap

import pytest
import yaml

from qdesignoptimizer.sequencer.engine import analysis as an
from qdesignoptimizer.sequencer.engine import cli
from qdesignoptimizer.sequencer.engine.queue import QueueError
from qdesignoptimizer.sequencer.engine.runner import Runner
from qdesignoptimizer.sequencer.engine.sequence import parse_sequence

from .helpers import make_project

FITS = textwrap.dedent(
    """
    def fit(records, scale=1.0, fail=False, extra=False, miss=False, hz_lc=False):
        v = records[-1]["parameters"]["value"] * scale
        out = {
            "g": {"value": v * 1e6, "error": 0.1e6, "unit": "Hz"},
            "Lc": {"value": 8.2228, "unit": "Hz" if hz_lc else "mm"},
            "bracketed": not fail,
        }
        if extra:
            out["junk"] = 1
        if miss:
            del out["Lc"]
        if fail:
            return {"outputs": out, "ok": False, "message": "not bracketed",
                    "retry_with": {"seconds": 0}}
        return {"outputs": out, "message": "fitted", "pictures": ["fit.png"]}


    def fit_outputs(args, units):
        return {
            "g": {"unit": "MHz", "error": True},
            "Lc": {"unit": units.get("A_value") or "um"},
            "bracketed": {"unit": None},
        }


    def bare(records):
        return {"outputs": {"n": len(records)}}


    bare.OUTPUTS = {"n": ""}
    """
)

ADAPTER = (
    "from qdesignoptimizer.sequencer.backends.fake import FakeBackend\n"
    "from pathlib import Path\n"
    "def make_backend():\n"
    "    return FakeBackend(Path(__file__).parent)\n"
)


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    (tmp_path / "mods").mkdir()
    (tmp_path / "mods" / "my_fits.py").write_text(FITS, "utf-8")
    monkeypatch.syspath_prepend(str(tmp_path / "mods"))
    made = make_project(tmp_path / "p")
    made.backend.store_path.write_text(
        json.dumps({"A_value": "8000um", "B_value": 0.0}), "utf-8"
    )
    (made.root / "sequencer.py").write_text(ADAPTER, "utf-8")
    return made


def _task(project):
    return project.backend.catalog().tasks[0].key


def _fit(**args):
    return {"function": "my_fits:fit", "args": args}


def _value(project, job_id, value):
    path = project.queue.folder(job_id) / "task.yaml"
    data = yaml.safe_load(path.read_text("utf-8"))
    data["value"] = value
    path.write_text(yaml.safe_dump(data), "utf-8")


def _done(project):
    (folder,) = project.queue.completed()
    return folder, json.loads((folder / "result.json").read_text("utf-8"))


# -- declared when queued ----------------------------------------------------


def test_outputs_are_declared_with_the_stores_units_when_queued(project):
    job_id = project.add(_task(project), analysis=_fit())
    job = project.job(job_id)
    assert job.analysis == _fit()
    assert job.declared_outputs == {
        "value": {"unit": "", "error": False},
        "g": {"unit": "MHz", "error": True, "analysis": True},
        "Lc": {"unit": "um", "error": False, "analysis": True},
        "bracketed": {"unit": None, "error": False, "analysis": True},
    }
    # Declared once: a store that changes later does not change them.
    project.backend.store_path.write_text(json.dumps({"A_value": "8mm"}), "utf-8")
    assert project.job(job_id).declared_outputs["Lc"]["unit"] == "um"


def test_an_analysis_that_cannot_be_loaded_is_refused_when_queued(project):
    with pytest.raises(QueueError, match="must be 'module:function'"):
        project.add(_task(project), analysis={"function": "my_fits.fit"})
    with pytest.raises(QueueError, match="cannot import no_such_module"):
        project.add(_task(project), analysis={"function": "no_such_module:fit"})
    with pytest.raises(QueueError, match="declares no outputs"):
        project.add(_task(project), analysis={"function": "json:dumps"})
    assert project.queue.ids() == []


def test_outputs_without_a_declaring_function_come_from_OUTPUTS(project):
    job_id = project.add(_task(project), analysis={"function": "my_fits:bare"})
    assert project.job(job_id).declared_outputs["n"] == {
        "unit": "",
        "error": False,
        "analysis": True,
    }


# -- run, converted, judged ---------------------------------------------------


def test_outputs_are_converted_to_their_declared_units_and_judged(project):
    project.backend.params = {"g": 11.795}
    project.backend.specs = {"g": {"tolerance": 0.05, "unit": "MHz"}}
    job_id = project.add(_task(project), analysis=_fit(scale=12.0))
    Runner(project).run()
    folder, rec = _done(project)
    assert rec["status"] == "done"
    assert rec["values"]["g"] == {"value": 12.0, "unit": "MHz", "error": 0.1}
    assert rec["values"]["Lc"]["value"] == pytest.approx(8222.8)
    assert rec["values"]["bracketed"]["value"] is True
    assert rec["outputs"]["g"] == 12.0  # a plain number for every reader
    assert rec["judged"]["g"]["ok"] is True
    assert rec["message"].startswith("g +1.7% ± 0.8% (tol 5%)")
    assert str(folder / "fit.png") in rec["files"]
    assert job_id in folder.name


def test_an_output_off_its_target_is_said_but_does_not_fail_the_study(project):
    project.backend.params = {"g": 11.795}
    project.backend.specs = {"g": {"tolerance": 0.05, "unit": "MHz"}}
    project.add(_task(project), analysis=_fit(scale=14.6))
    Runner(project).run()
    _, rec = _done(project)
    assert rec["status"] == "done"
    assert "g +23.8% ± 0.8% (tol 5%) (off)" in rec["message"]


@pytest.mark.parametrize(
    "args, why",
    [
        ({"extra": True}, "gave outputs it does not declare: ['junk']"),
        ({"miss": True}, "gave no Lc"),
        ({"hz_lc": True}, "Lc: cannot convert Hz"),
    ],
)
def test_a_run_that_breaks_its_declaration_fails(project, args, why):
    project.add(_task(project), analysis=_fit(**args), on_failure="continue")
    Runner(project).run()
    _, rec = _done(project)
    assert rec["status"] == "failed"
    assert why in rec["message"]


def test_a_failing_analysis_fails_the_study_and_says_how_to_retry(project):
    project.add(_task(project), analysis=_fit(fail=True), save=True)
    Runner(project).run()
    _, rec = _done(project)
    assert rec["status"] == "failed"
    assert rec["message"].startswith("analysis: not bracketed")
    assert "retry with {'seconds': 0}" in rec["message"]
    assert rec["retry_with"] == {"seconds": 0}
    assert rec["committed"] == {}  # nothing written back


# -- kept through requeue, run again ------------------------------------------


def test_a_requeued_study_keeps_its_analysis_and_declaration(project):
    job_id = project.add(_task(project), analysis=_fit())
    Runner(project).run()
    folder, _ = _done(project)
    again = project.queue.requeue(folder, project.words)
    job = project.job(again)
    assert job.analysis == _fit()
    assert job.declared_outputs == project.job(again).declared_outputs
    assert "Lc" in job.declared_outputs and job_id in again


def test_reanalyse_runs_again_and_keeps_the_old_outputs(project):
    project.add(_task(project), analysis=_fit(scale=12.0))
    Runner(project).run()
    folder, _ = _done(project)
    analysed = project.reanalyse(folder, _fit(scale=10.0))
    assert analysed["ok"]
    rec = json.loads((folder / "result.json").read_text("utf-8"))
    assert rec["values"]["g"]["value"] == 10.0
    assert rec["analyses"][0]["values"]["g"]["value"] == 12.0
    assert rec["analysis"] == _fit(scale=10.0)
    assert (
        rec["status"] == "done"
        and "(reanalysed" in rec["message"]
        and "held" in rec["message"]
    )


def test_reanalyse_from_the_command_line(project, capsys):
    job_id = project.add(_task(project), analysis=_fit(scale=12.0))
    Runner(project).run()
    path = project.root / "other.yaml"
    path.write_text(yaml.safe_dump(_fit(scale=9.0)), "utf-8")
    ref = str(project.root / "sequencer.py")
    assert cli.main([ref, "reanalyse", job_id, "--analysis", str(path)]) == 0
    out = capsys.readouterr().out
    assert "g = 9.0 ± 0.1 MHz" in out


def test_add_takes_an_analysis_file(project, capsys):
    path = project.root / "fit.yaml"
    path.write_text(yaml.safe_dump({"analysis": _fit()}), "utf-8")
    ref = str(project.root / "sequencer.py")
    assert cli.main([ref, "add", _task(project), "--analysis", str(path)]) == 0
    added = capsys.readouterr().out.split("queued ")[1].strip()
    assert project.job(added).analysis == _fit()


def test_a_sequence_entry_may_name_an_analysis(project):
    spec = parse_sequence(
        {"studies": [{"task": _task(project), "analysis": _fit()}]}, "s"
    )
    (job_id,) = project.add_sequence(spec)
    assert project.job(job_id).declared_outputs["g"]["unit"] == "MHz"
    with pytest.raises(Exception, match="entry 1: analysis"):
        parse_sequence({"studies": [{"task": "A", "analysis": {"f": 1}}]}, "s")


# -- the pieces -------------------------------------------------------------


def test_judge_relative_and_absolute():
    values = {"g": {"value": 12.0, "unit": "MHz", "error": 0.36}}
    rel = an.judge(values, {"g": 11.795e6}, {"g": ("rel", 0.05)}, {"g": "Hz"})
    assert rel["g"]["deviation"] == pytest.approx(0.01738, abs=1e-4)
    assert rel["g"]["error"] == pytest.approx(0.0305, abs=1e-3)
    absolute = an.judge(values, {"g": 11.795e6}, {"g": ("abs", 1e5)}, {"g": "Hz"})
    assert absolute["g"]["deviation"] == pytest.approx(0.205)
    assert absolute["g"]["tolerance"] == pytest.approx(0.1)
    assert absolute["g"]["ok"] is False


def test_store_units_and_tolerances():
    assert an.store_units({"a": "8000um", "b": 3, "c": "text"}) == {"a": "um", "b": ""}
    assert an.parse_tolerance({"abs": "5e6"}) == ("abs", 5e6)
    with pytest.raises(an.AnalysisError):
        an.parse_tolerance("close")


def test_the_shipped_last_analysis():
    from qdesignoptimizer.sequencer import analyses

    records = [
        {"parameters": {"f": 1.0}, "units": {"f": "Hz"}},
        {"parameters": {"f": 2.0}, "units": {"f": "Hz"}},
    ]
    assert analyses.last(records, {"f": "Hz"}) == {
        "outputs": {"f": {"value": 2.0, "unit": "Hz"}}
    }
    assert not analyses.last([], {"f": "Hz"})["ok"]
    # A record without units (written before they were kept) is refused,
    # not labelled with the unit asked for.
    assert not analyses.last([{"parameters": {"f": 2.0}}], {"f": "GHz"})["ok"]
    assert analyses.last_outputs({"parameters": {"f": "Hz"}}, {}) == {
        "f": {"unit": "Hz", "error": False}
    }  # as the module declares it; declare() adds "analysis": True


# -- the QDO backend ------------------------------------------------------------


def test_a_qdo_study_keeps_its_records_and_declares_its_parameters(tmp_path):
    pytest.importorskip("qdesignoptimizer")
    from qdesignoptimizer.sequencer.backends.qdo import QDOBackend
    from qdesignoptimizer.sequencer.engine.project import Project

    from .test_qdo_backend import TinyProject

    qdo = TinyProject(tmp_path)
    qdo.parameter_specs = lambda: {"resonator_x_freq": {"tolerance": {"abs": 2e7}}}
    project = Project(QDOBackend(qdo))
    last = {
        "function": "qdesignoptimizer.sequencer.analyses:last",
        "args": {"parameters": {"resonator_x_freq": "Hz"}},
    }
    job_id = project.add("X.freq", analysis=last, on_failure="continue")
    declared = project.job(job_id).declared_outputs
    # Its targets' parameters, in their kinds' units, and the analysis'.
    assert declared["resonator_x_to_resonator_x_nonlin"] == {
        "unit": "Hz",
        "error": False,
    }
    assert declared["resonator_x_freq"]["analysis"] is True
    Runner(project).run()
    (folder,) = project.queue.completed()
    records = json.loads((folder / an.ITERATIONS_FILE).read_text("utf-8"))
    assert records[0]["parameters"] == {"resonator_x_freq": 5.01e9}
    rec = json.loads((folder / "result.json").read_text("utf-8"))
    assert rec["values"]["resonator_x_freq"]["value"] == 5.01e9
    assert rec["judged"]["resonator_x_freq"]["ok"] is True  # 10 MHz off, tol 20


def test_a_projects_code_modules_are_code_files(tmp_path, monkeypatch):
    pytest.importorskip("qdesignoptimizer")
    from qdesignoptimizer.sequencer.backends.qdo import QDOBackend

    from .test_qdo_backend import TinyProject

    (tmp_path / "mods").mkdir()
    (tmp_path / "mods" / "chip_fits.py").write_text("X = 1\n", "utf-8")
    monkeypatch.syspath_prepend(str(tmp_path / "mods"))
    qdo = TinyProject(tmp_path / "p" if (tmp_path / "p").mkdir() is None else None)
    qdo.code_modules = ("chip_fits",)
    files = QDOBackend(qdo).code_files()
    assert str((tmp_path / "mods" / "chip_fits.py").resolve()) in files


# -- shown in the report and the GUI -----------------------------------------


def test_the_report_and_the_gui_show_an_analysis(project):
    from qdesignoptimizer.sequencer.app.layout import _result_view
    from qdesignoptimizer.sequencer.engine import report as rp
    from qdesignoptimizer.sequencer.engine.workspace import Workspace

    project.backend.params = {"g": 11.795}
    project.backend.specs = {"g": {"tolerance": 0.05, "unit": "MHz"}}
    project.add(_task(project), analysis=_fit(scale=12.0))
    Runner(project).run()
    workspace = Workspace.of(project)
    runs = rp.collect(workspace, rp.default_selection(rp.completed_runs(workspace)))
    full = rp.full(runs, pictures=False, flow=False)
    assert "# Analysis" in full and "`my_fits:fit`" in full
    assert "| g | 12 ± 0.1 MHz | +1.7% ± 0.8% (tol 5%) |" in full
    _, rec = _done(project)
    view = str(_result_view({"result": rec}))
    assert "g = 12.0 ± 0.1 MHz   +1.7% (tol 5%)" in view


def test_last_converts_from_the_records_unit():
    """A value kept in Hz and asked for in GHz is converted, not relabelled."""
    from qdesignoptimizer.sequencer import analyses

    records = [{"parameters": {"f": 5.16e9}, "units": {"f": "Hz"}}]
    found = an.run(
        {
            "function": "qdesignoptimizer.sequencer.analyses:last",
            "args": {"parameters": {"f": "GHz"}},
        },
        records,
        {"f": {"unit": "GHz", "error": False, "analysis": True}},
        ".",
    )
    assert found["values"]["f"]["value"] == pytest.approx(5.16)
    assert analyses.last(records, {"f": "GHz"})["outputs"]["f"]["unit"] == "Hz"


def test_a_reanalysis_that_does_not_hold_is_not_read_as_a_result(project):
    from qdesignoptimizer.sequencer.engine.resolve import outputs_of

    project.add(_task(project), analysis=_fit(scale=12.0))
    Runner(project).run()
    folder, _ = _done(project)
    assert outputs_of(folder, project.words)["g"]["value"] == 12.0
    project.reanalyse(folder, _fit(fail=True))
    rec = json.loads((folder / "result.json").read_text("utf-8"))
    assert rec["analysis_ok"] is False and rec["status"] == "done"
    assert "g" not in outputs_of(folder, project.words)  # r cannot read it
    assert project.job is not None
    kept = yaml.safe_load((folder / "job.yaml").read_text("utf-8"))
    assert kept["analysis"] == _fit(fail=True)  # readers check against it


def test_declarations_are_worked_out_again_when_a_study_starts(project):
    job_id = project.add(_task(project), analysis=_fit())
    path = project.queue.folder(job_id) / "job.yaml"
    raw = yaml.safe_load(path.read_text("utf-8"))
    raw["analysis"] = {"function": "my_fits:bare"}  # edited after queueing
    path.write_text(yaml.safe_dump(raw), "utf-8")
    Runner(project).run()
    folder, rec = _done(project)
    assert rec["status"] == "done", rec["message"]
    assert rec["values"]["n"]["value"] == 1
    kept = yaml.safe_load((folder / "job.yaml").read_text("utf-8"))
    assert "n" in kept["declared_outputs"] and "g" not in kept["declared_outputs"]


def test_an_exact_requeue_leaves_out_what_the_run_read(project):
    project.add(_task(project), analysis=_fit())
    Runner(project).run()
    folder, _ = _done(project)
    (folder / "resolved" / "r.json").write_text("{}", "utf-8")
    again = project.queue.requeue(folder, project.words, exact=True)
    assert not (project.queue.folder(again) / "r.json").exists()
