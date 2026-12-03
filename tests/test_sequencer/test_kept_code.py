"""The code each study ran with: found with what it imports, kept, and
compared with today's."""

from __future__ import annotations

import io
import json
import subprocess
import sys

import pytest

from qdesignoptimizer.sequencer.app import layout
from qdesignoptimizer.sequencer.app.queue_state import Bridge
from qdesignoptimizer.sequencer.backends.qdo import QDOBackend
from qdesignoptimizer.sequencer.engine import cli
from qdesignoptimizer.sequencer.engine import code_change as cc
from qdesignoptimizer.sequencer.engine import kept_code as kc
from qdesignoptimizer.sequencer.engine import packages, report
from qdesignoptimizer.sequencer.engine import state as st
from qdesignoptimizer.sequencer.engine.imports import imported
from qdesignoptimizer.sequencer.engine.runner import Runner
from qdesignoptimizer.sequencer.engine.workspace import Workspace

from .helpers import make_project
from .test_code_change import ADAPTER


def _write(folder, **files):
    for name, text in files.items():
        path = folder / f"{name.replace('__', '/')}.py"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, "utf-8")


# -- what a file imports -----------------------------------------------------------


def test_every_file_of_ones_own_is_found(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(tmp_path))
    _write(
        tmp_path,
        kc_design="import os\nimport numpy as np\nfrom kc_helper import pad\n"
        "import kc_lab.pads\nfrom qdesignoptimizer.logger import log\n",
        kc_helper="from kc_deeper import *\ndef pad():\n    import kc_lazy\n",
        kc_deeper="import importlib\nX = importlib.import_module('kc_named')\n",
        kc_lazy="import kc_helper  # a circle\nimport kc_not_there\n",
        kc_named="",
        kc_unused="",
        kc_lab__pads="from .shapes import round\nfrom . import tables\n",
        kc_lab__shapes="",
        kc_lab__tables="from ..nowhere import x\n",
        kc_lab__other="",
    )
    (tmp_path / "kc_lab/__init__.py").write_text("", "utf-8")
    found = imported([tmp_path / "kc_design.py"])
    assert set(found.files.values()) == {
        "kc_design.py",
        "kc_helper.py",
        "kc_deeper.py",
        "kc_lazy.py",
        "kc_named.py",
        "kc_lab/__init__.py",
        "kc_lab/pads.py",
        "kc_lab/shapes.py",
        "kc_lab/tables.py",
    }
    assert found.packages == {"numpy", "qdesignoptimizer"}
    assert not any(name in sys.modules for name in ("kc_design", "kc_lab"))


def test_a_file_that_does_not_parse_still_counts(tmp_path):
    _write(tmp_path, kc_broken="def f(:\n")
    assert list(imported([tmp_path / "kc_broken.py"]).files.values()) == [
        "kc_broken.py"
    ]


class _Chip:
    """The least a QDO project has for its code files."""

    def __init__(self, root):
        self.root = root

    def design_files(self):
        return [self.root / "kc_chip.py", self.root / "design_variables.json"]

    def code_files(self):
        return [
            self.root / "kc_chip.py",
            self.root / "kc_targets.py",
            self.root / "pads.gds",
        ]


def test_the_design_is_what_it_imports_and_the_data_files_named(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(tmp_path))
    _write(tmp_path, kc_chip="import kc_part\n", kc_part="", kc_targets="F = 5e9\n")
    (tmp_path / "pads.gds").write_bytes(b"\0\1")
    backend = QDOBackend(_Chip(tmp_path))

    def names(files):
        return {str(f).replace("\\", "/").rsplit("/", 1)[-1] for f in files}

    design = {"kc_chip.py", "kc_part.py", "pads.gds"}
    assert names(backend.design_code()) == design
    assert names(backend.code_files()) == design | {"kc_targets.py"}
    assert set(backend.code_names()) == set(backend.code_files())


# -- versions of packages ----------------------------------------------------------


def test_the_packages_a_design_is_solved_with_are_recorded():
    found = packages.versions(["numpy"])
    assert {"python", "numpy", "qdesignoptimizer", "qiskit_metal"} <= set(found)
    assert all(one["version"] not in ("", "?") for one in found.values())


def test_a_package_under_git_has_its_commit_and_what_is_not_committed(tmp_path):
    def git(*args):
        who = ["-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=0"]
        subprocess.run(
            ["git", *who, *args], cwd=tmp_path, check=True, capture_output=True
        )

    assert packages.commit_of(tmp_path / "..") == {}
    (tmp_path / "lib").mkdir()
    _write(tmp_path, lib__a="A = 1\n")
    try:
        git("init", "-q")
        git("add", ".")
        git("commit", "-q", "-m", "one")
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("no git")
    found = packages.commit_of(tmp_path / "lib", diff=True)
    assert len(found["commit"]) == 40 and found["diff"] == ""
    _write(tmp_path, lib__a="A = 2\n", lib__new="B = 3\n")
    diff = packages.commit_of(tmp_path / "lib", diff=True)["diff"]
    assert "+A = 2" in diff and "+B = 3" in diff


# -- kept, and compared ------------------------------------------------------------


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    monkeypatch.syspath_prepend(str(tmp_path / "p"))
    made = make_project(tmp_path / "p")
    _write(made.root, code="import kc_wing\nPAD = 1\n", kc_wing="WING = 1\n")
    (made.root / "sequencer.py").write_text(ADAPTER, "utf-8")
    return made


def _run(project, **kwargs):
    job_id = project.add(project.backend.catalog().tasks[0].key, **kwargs)
    Runner(project).run()
    return next(p for p in project.queue.completed() if p.name.startswith(job_id))


def test_a_study_keeps_the_code_it_ran_with(project):
    folder = _run(project)
    version = st.result_of(folder)["code"]
    kept = kc.folder_of(project, version)
    assert (kept / "code.py").read_text("utf-8") == "import kc_wing\nPAD = 1\n"
    assert (kept / "kc_wing.py").is_file()
    assert kc.changes(project, version) == []
    _run(project)  # the same code: no second copy
    assert [p.name for p in (project.out / "code").iterdir()] == [version]


def test_an_edit_of_an_imported_file_is_a_code_change(project):
    version = st.result_of(_run(project))["code"]
    _write(project.root, kc_wing="WING = 2\n", code="import kc_wing, kc_new\nPAD = 1\n")
    _write(project.root, kc_new="")
    assert cc.code_version(project) != version
    found = {c.file: c for c in kc.changes(project, version)}
    assert {n: c.what for n, c in found.items()} == {
        "code.py": "changed",
        "kc_wing.py": "changed",
        "kc_new.py": "added",
    }
    assert found["kc_wing.py"].diff == "@@ -1 +1 @@\n-WING = 1\n+WING = 2"
    assert kc.changed_design(project, [version, "", "unknown"]) == {
        version: ["code.py", "kc_new.py", "kc_wing.py"]
    }


def test_a_file_imported_by_an_edit_changes_the_code_once(project):
    cc.code_version(project)
    _write(project.root, code="import kc_wing, kc_new\n", kc_new="N = 1\n")
    at_once = cc.code_version(project)
    project.__dict__.pop("_code_files")  # as after FILES_KEPT_S
    assert cc.code_version(project) == at_once


def test_comments_docstrings_and_layout_do_not_count(project):
    version = st.result_of(_run(project))["code"]
    _write(project.root, kc_wing='"""A wing."""\n\n# mm\nWING = (1)\n')
    (change,) = kc.changes(project, version)
    assert change.text_only and "+# mm" in change.diff
    assert kc.changed_design(project, [version]) == {}
    assert "comments or layout only" in kc.summary([change])


def test_code_without_a_copy_cannot_be_compared(project):
    folder = _run(project)
    version = st.result_of(folder)["code"]
    for path in sorted((project.out / "code").rglob("*"), reverse=True):
        path.unlink() if path.is_file() else path.rmdir()
    assert kc.changes(project, version) == []  # it is today's
    _write(project.root, kc_wing="WING = 2\n")
    assert kc.changes(project, version) is None
    assert kc.changed_design(project, [version]) == {}
    assert "no copy" in kc.summary(None)


def test_a_file_saved_while_it_is_copied_is_not_kept_as_the_old_one(project):
    hashes = cc.code_hashes(project)
    _write(project.root, kc_wing="WING = 2\n")
    assert kc.keep(project, hashes) is False
    assert list((project.out / "code").glob("*")) == []
    assert kc.keep_now(project) == cc.code_version(project)


def test_two_files_of_one_name_are_both_kept(project):
    (project.root / "lib").mkdir()
    _write(project.root, lib__code="OTHER = 1\n")
    both = [project.root / "code.py", project.root / "lib/code.py"]
    project.backend.code_files = lambda: both
    version = kc.keep_now(project)
    kept = kc.folder_of(project, version)
    assert (kept / "code.py").read_text("utf-8").endswith("PAD = 1\n")
    assert (kept / "2/code.py").read_text("utf-8") == "OTHER = 1\n"
    _write(project.root, lib__code="OTHER = 2\n")
    (change,) = kc.changes(project, version)
    assert change.file == "2/code.py" and "+OTHER = 2" in change.diff


def test_a_hook_that_fails_stops_no_study(project):
    def broken():
        raise RuntimeError("no list")

    project.backend.code_names = project.backend.code_packages = broken
    assert st.result_of(_run(project))["status"] == st.DONE
    assert kc.keep_now(project) == ""


def test_a_code_folder_that_cannot_be_written_stops_no_study(project):
    project.out.mkdir(parents=True, exist_ok=True)
    (project.out / "code").write_text("in the way", "utf-8")
    assert st.result_of(_run(project))["status"] == st.DONE


# -- what people see ---------------------------------------------------------------


@pytest.fixture
def tuned(project):
    """A project whose ``A_value`` a study wrote back, then edited code."""
    project.backend.store_path.write_text(json.dumps({"A_value": 9.0}), "utf-8")
    project.add(project.backend.catalog().tasks[0].key, save=True)
    Runner(project).run()
    assert project.backend.store_values()["A_value"] != 9.0
    return project


def test_a_design_value_says_that_the_design_code_changed(tuned):
    bridge = Bridge(project=tuned)
    said = "design code changed since: kc_wing.py"

    def source():
        from qdesignoptimizer.sequencer.app.queue_state import _store_sources

        return _store_sources(tuned)["A_value"]

    assert said not in source()
    _write(tuned.root, kc_wing="WING = 2\n")
    assert source().endswith(said)
    # Set to what it is, it was found to hold still.
    value = str(tuned.backend.store_values()["A_value"])
    assert "set A_value" in bridge.set_value("", "A_value", value, "a wing apart")
    assert said not in source() and "a wing apart" in source()
    assert "nothing changed" in bridge.set_value("", "A_value", value, "again")
    _write(tuned.root, kc_wing="WING = 3\n")
    assert said in source()
    bridge.set_value("", "A_value", "7.0", "worked out anew")
    assert said not in source()


def test_a_promoted_value_keeps_the_code_it_was_worked_out_with(tuned):
    tuned.new_campaign("wider")
    tuned.set_values("wider", {"A_value": 5.0}, why="w", by="me")
    old = cc.code_version(tuned)
    _write(tuned.root, kc_wing="WING = 2\n")
    tuned.promote("wider")
    assert tuned.backend.value_codes()["A_value"] == old


def test_the_report_names_studies_and_values_of_other_code(tuned):
    workspace = Workspace.of(tuned)
    keys = [p.name for p in tuned.queue.completed()]
    said = "design code changed since: kc_wing.py"
    runs = report.collect(workspace, keys)
    assert said not in report.full(runs) and "code changed" not in report.brief(runs)
    _write(tuned.root, kc_wing="WING = 2\n")
    runs = report.collect(workspace, keys)
    full = report.full(runs)
    assert f"- **Code:** {said}" in full
    assert "All of them ran with another version of kc_wing.py" in full
    assert "All of them ran with another version" in report.brief(runs)
    (design,) = report.designs(runs)
    (row,) = report.variables_table(design)[1]
    assert said in row[-1]


def test_a_completed_study_shows_what_changed(project):
    folder = _run(project)
    bridge = Bridge(project=project)
    data = bridge.details("completed", folder.name)
    assert data["code"]["summary"] == "the project's code is as it was"
    _write(project.root, kc_wing="WING = 2\n")
    data = bridge.details("completed", folder.name)
    assert data["code"]["design"] is True
    shown = str(layout.details(data, {"task": "task"}))
    assert "the design's code changed since: kc_wing.py" in shown
    assert "+WING = 2" in shown


def test_the_command_line_shows_what_changed(project, capsys):
    adapter = str(project.root / "sequencer.py")
    first = _run(project)
    _write(project.root, kc_wing="WING = 2\n")
    second = _run(project)
    _write(project.root, kc_wing="WING = 3\n")
    assert cli.main([adapter, "code", first.name]) == 0
    out = capsys.readouterr().out
    assert "-WING = 1\n+WING = 3" in out and "kept in" in out
    assert cli.main([adapter, "code", first.name, "--against", second.name]) == 0
    assert "-WING = 1\n+WING = 2" in capsys.readouterr().out
