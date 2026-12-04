"""The code each study ran with: found with what it imports, kept, and
compared with today's."""

from __future__ import annotations

import difflib
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from qdesignoptimizer.sequencer.app import layout
from qdesignoptimizer.sequencer.app.queue_state import Bridge
from qdesignoptimizer.sequencer.backends.qdo import QDOBackend
from qdesignoptimizer.sequencer.engine import cli
from qdesignoptimizer.sequencer.engine import code_change as cc
from qdesignoptimizer.sequencer.engine import kept_code as kc
from qdesignoptimizer.sequencer.engine import loop, packages, report
from qdesignoptimizer.sequencer.engine import state as st
from qdesignoptimizer.sequencer.engine.code_table import TOO_LARGE, compare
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


def test_the_folder_a_file_is_in_is_kept(tmp_path, monkeypatch):
    def names(*starts):
        return set(imported([tmp_path / s for s in starts]).files.values())

    # A design named by its path, that nothing imports by name.
    _write(
        tmp_path / "chips",
        design="from .coupler import pads, wide\nfrom .coupler.gap import g\n",
        coupler__pads="from .. import names\n",
        coupler__wide="",
        coupler__gap="",
        names="",
        two__design="from ..coupler import pads\n",
    )
    (tmp_path / "chips/coupler/pads.gds").write_bytes(b"gds")
    coupler = {"coupler/pads.py", "coupler/wide.py", "coupler/gap.py"}
    expected = {"design.py", "names.py", "coupler/pads.gds"} | coupler
    assert names("chips/design.py", "chips/coupler/pads.gds") == expected
    assert names("chips/coupler/pads.gds", "chips/design.py") == expected
    assert names("chips/two/design.py") == {
        "two/design.py",
        "coupler/pads.py",
        "names.py",
    }
    # Imported by name as well: below the folder it is imported from.
    monkeypatch.syspath_prepend(str(tmp_path))
    _write(tmp_path, kc_main="from chips.design import x\n")
    for starts in (
        ("chips/design.py", "kc_main.py"),
        ("kc_main.py", "chips/design.py"),
    ):
        assert names(*starts) == {
            "kc_main.py",
            "chips/design.py",
            "chips/names.py",
            *(f"chips/{name}" for name in coupler),
        }
    # Also when another import is from the folder further down.
    monkeypatch.syspath_prepend(str(tmp_path / "chips"))
    _write(tmp_path, kc_main="import kc_low\nfrom chips.design import x\n")
    _write(tmp_path / "chips", kc_low="")
    assert names("kc_main.py") >= {"kc_low.py", "chips/coupler/pads.py"}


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


def _files(copy):
    return {p.relative_to(copy).as_posix() for p in copy.rglob("*") if p.is_file()}


def test_every_study_has_the_code_it_ran_with_in_its_folder(project):
    first, second = _run(project), _run(project)
    for folder in (first, second):
        copy = kc.of_study(folder)
        assert copy == folder / "code"
        assert _files(copy) == {"code.py", "kc_wing.py", "files.json"}
        assert (copy / "code.py").read_text("utf-8") == "import kc_wing\nPAD = 1\n"
    version = st.result_of(first)["code"]
    assert kc.changes(project, version) == []
    assert kc.table_of(project) is None  # nothing changed
    assert not (project.out / "code" / version).exists()
    again = project.queue.requeue(first, project.words)
    assert not (project.queue.folder(again) / "code").exists()


def test_the_project_keeps_its_folders_and_the_rest_is_in_imported(
    project, tmp_path, monkeypatch
):
    monkeypatch.syspath_prepend(str(tmp_path / "elsewhere"))
    _write(
        project.root,
        code="import kc_wing, kc_pad, kc_lab.pads\n",
        simulations__code="OTHER = 1\n",
    )
    _write(
        tmp_path / "elsewhere",
        kc_pad="P = 1\n",
        kc_lab__pads="from . import shapes\n",
        kc_lab__shapes="S = 1\n",
    )
    (tmp_path / "elsewhere/kc_lab/__init__.py").write_text("", "utf-8")
    old = project.backend.code_files
    more = project.root / "simulations/code.py"
    project.backend.code_files = lambda: [*old(), str(more)]
    first = _run(project)
    copy = kc.of_study(first)
    assert _files(copy) >= {
        "code.py",
        "simulations/code.py",
        "imported/kc_pad.py",
        "imported/kc_lab/pads.py",
        "imported/kc_lab/shapes.py",
    }
    listed = json.loads((copy / "files.json").read_text("utf-8"))
    assert listed["version"] == st.result_of(first)["code"]
    (one,) = (f for f in listed["files"].values() if f["file"] == "imported/kc_pad.py")
    assert Path(one["from"]) == (tmp_path / "elsewhere/kc_pad.py").resolve()
    _write(tmp_path / "elsewhere", kc_lab__shapes="S = 2\n")
    (change,) = kc.changes(project, listed["version"])
    assert change.file == "imported/kc_lab/shapes.py"


def test_a_study_without_its_copy_takes_none_from_the_others(project):
    first = _run(project)
    _write(project.root, kc_wing="WING = 2\n")
    second = _run(project)
    one, two = (st.result_of(f)["code"] for f in (first, second))
    shutil.rmtree(first)
    project.__dict__.pop("_code_changes")
    assert kc.changes(project, one, two) is None
    _write(project.root, kc_wing="WING = 3\n")
    (change,) = kc.changes(project, two)
    assert "-WING = 2" in change.diff
    # Archived, it has its code with it.
    project.archive([second])
    project.__dict__.pop("_code_changes")
    assert len(kc.changes(project, two)) == 1


def test_a_large_file_is_kept_once_for_all_studies(project, monkeypatch):
    monkeypatch.setattr(kc, "LARGE_BYTES", 1000)
    layout_file = project.root / "pads.gds"
    layout_file.write_bytes(b"\0" * 2000)
    old = project.backend.code_files
    project.backend.code_files = lambda: [*old(), str(layout_file)]
    first = _run(project)
    _write(project.root, kc_wing="WING = 2\n")
    _run(project)
    assert "pads.gds" not in _files(kc.of_study(first))
    (kept,) = (project.out / "code" / "large").rglob("pads.gds")
    assert kept.read_bytes() == b"\0" * 2000
    version = st.result_of(first)["code"]
    assert [c.file for c in kc.changes(project, version)] == ["kc_wing.py"]
    layout_file.write_bytes(b"\1" * 2000)
    found = {c.file: c for c in kc.changes(project, version)}
    assert "too large" in found["pads.gds"].rows[0].after


def test_every_change_of_the_code_is_in_one_table(project):
    _run(project)
    _write(project.root, kc_wing="# a | b\nWING = 2\n", kc_new="N = 1\n")
    _write(project.root, code="import kc_wing, kc_new\nPAD = 1\n")
    job = st.result_of(_run(project))["id"]
    _run(project)  # the same code: no second table
    table = kc.table_of(project).read_text("utf-8")
    assert table.count("## ") == 1 and f"study {job}:" in table
    assert "| file | row | before (version " in table
    assert "| code.py | 1 | `import kc_wing` | `import kc_wing, kc_new` |" in table
    assert "| kc_new.py |  |  | (new file, 1 lines) |" in table
    assert "| kc_wing.py | 1 | `WING = 1` | `# a \\| b` |" in table
    assert "| kc_wing.py | 2 |  | `WING = 2` |" in table
    _write(project.root, kc_wing="WING = 3\n")
    kc.keep_now(project)
    table = kc.table_of(project).read_text("utf-8")
    assert table.startswith("# Changes of the project's code")
    assert table.index("WING = 3") < table.index("import kc_wing, kc_new")


def test_the_table_names_the_commits(project):
    def git(*args):
        who = ["-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=0"]
        done = subprocess.run(
            ["git", *who, *args], cwd=project.root, check=True, capture_output=True
        )
        return done.stdout.decode().strip()

    try:
        git("init", "-q")
        git("add", "code.py", "kc_wing.py", "sequencer.py")
        git("commit", "-q", "-m", "one")
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("no git")
    one = git("rev-parse", "HEAD")
    ran = st.result_of(_run(project))
    assert ran["versions"]["project"] == {"commit": one}
    _write(project.root, kc_wing="WING = 2\n")
    ran = st.result_of(_run(project))
    assert ran["versions"]["project"] == {"commit": one, "changes": "code"}
    head = f"| before (commit {one[:8]}) | after (commit {one[:8]} + changes not"
    assert head in kc.table_of(project).read_text("utf-8")
    # Committed afterwards: the next change is from that commit.
    git("commit", "-q", "-a", "-m", "two")
    two = git("rev-parse", "HEAD")
    _run(project)
    _write(project.root, kc_wing="WING = 3\n")
    _run(project)
    assert f"| before (commit {two[:8]}) |" in kc.table_of(project).read_text("utf-8")


def rows_of(old, new):
    return compare(old, new)[0]


def test_a_long_file_is_compared_around_its_changes():
    lines = [f"{n}" for n in range(60_000)]

    def text(some):
        return "\n".join(some).encode("ascii")

    edited = [*lines[:40_000], "new", *lines[40_000:]]
    rows, diff = compare(text(lines), text(edited))
    assert [tuple(r) for r in rows] == [("40001", None, "new")]
    around = " 39997\n 39998\n 39999\n+new\n 40000\n 40001\n 40002"
    assert diff == f"@@ -39998,6 +39998,7 @@\n{around}"
    # Changed all over, it would take minutes.
    other = [x if n % 2 else f"{x}.5" for n, x in enumerate(lines)]
    assert compare(text(lines), text(other)) == (
        [("", TOO_LARGE, TOO_LARGE)],
        TOO_LARGE,
    )


def test_a_diff_is_as_difflib_writes_it():
    old = [f"{n}" for n in range(40)]
    new = ["0", "x", *old[5:20], "y", "z", *old[20:39], "w"]
    for a, b in ((old, new), (new, old), (old, []), ([], old)):
        made = compare("\n".join(a).encode(), "\n".join(b).encode())[1]
        said = "\n".join(list(difflib.unified_diff(a, b, lineterm=""))[2:])
        assert made == said


def test_the_rows_of_a_change():
    rows = [tuple(r) for r in rows_of(b"a\nb\nc\n", b"new\na\nB\nc\n")]
    assert rows == [("1", None, "new"), ("2 → 3", "b", "B")]
    assert rows_of(b"a\n\n", b"a\n")[0].before == ""
    assert "line ends" in rows_of(b"a\n", b"a\r\n")[0].after
    assert rows_of(b"\0", b"\0\1")[0].after == "(not text)"
    assert "too large" in rows_of(b"a\n" * 2_000_000, b"a")[0].after
    assert rows_of(b"a\nb\n", None)[0].before == "(a file of 2 lines)"


def test_a_table_that_cannot_be_written_stops_no_study(project):
    _run(project)
    (project.out / "code" / "versions.json").write_text("{broken", "utf-8")
    assert st.result_of(_run(project))["status"] == st.DONE
    assert kc.keep_now(project)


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
    shutil.rmtree(folder / "code")
    assert kc.changes(project, version) == []  # it is today's
    _write(project.root, kc_wing="WING = 2\n")
    assert kc.changes(project, version) is None
    assert kc.changed_design(project, [version]) == {}
    assert "no copy" in kc.summary(None)


def test_a_file_saved_while_it_is_copied_is_not_kept_as_the_old_one(project):
    hashes = cc.code_hashes(project)
    _write(project.root, kc_wing="WING = 2\n")
    assert kc.take(project, hashes) is None
    version = kc.keep_now(project)
    assert version == cc.code_version(project)
    # For a value set by hand: in no study's folder.
    assert kc.find(project, version) == project.out / "code" / version


def test_two_files_of_one_name_are_both_kept(project, tmp_path):
    both = [tmp_path / "a/kc_x.py", tmp_path / "b/kc_x.py"]
    _write(tmp_path, a__kc_x="X = 1\n", b__kc_x="X = 2\n")
    project.backend.code_files = lambda: both
    version = kc.keep_now(project)
    copy = kc.find(project, version)
    assert (copy / "imported/kc_x.py").read_text("utf-8") == "X = 1\n"
    assert (copy / "imported_2/kc_x.py").read_text("utf-8") == "X = 2\n"
    _write(tmp_path, b__kc_x="X = 3\n")
    (change,) = kc.changes(project, version)
    assert change.file == "imported_2/kc_x.py" and "+X = 3" in change.diff


def test_a_file_that_is_named_and_not_there_stops_no_comparison(project):
    table = project.root / "table.csv"
    table.write_text("1\n", "utf-8")
    old = project.backend.code_files
    never = project.root / "never.csv"
    project.backend.code_files = lambda: [*old(), str(table), str(never)]
    version = st.result_of(_run(project))["code"]
    _write(project.root, kc_wing="WING = 2\n")
    assert [c.file for c in kc.changes(project, version)] == ["kc_wing.py"]
    table.unlink()
    found = {c.file: c.what for c in kc.changes(project, version)}
    assert found == {"kc_wing.py": "changed", "table.csv": "removed"}
    assert kc.changed_design(project, [version])


def test_a_file_saved_while_it_is_compared_is_read_again(project, monkeypatch):
    version = st.result_of(_run(project))["code"]
    _write(project.root, kc_wing="WING = 2\n")
    real, saved = kc._now, []

    def saved_after(*args):
        found = real(*args)
        if not saved:
            saved.append(_write(project.root, kc_wing="WING = 3\n"))
        return found

    monkeypatch.setattr(kc, "_now", saved_after)
    (change,) = kc.changes(project, version)
    assert "+WING = 3" in change.diff
    _write(project.root, kc_wing="WING = 2\n")
    (change,) = kc.changes(project, version)
    assert "+WING = 2" in change.diff


def test_the_commits_of_other_repositories_are_said(project, tmp_path, monkeypatch):
    lab = tmp_path / "lab"
    monkeypatch.syspath_prepend(str(lab))
    _write(lab, kc_out="OUT = 1\n")
    _write(project.root, code="import kc_out\n")

    def git(folder, *args):
        who = ["-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=0"]
        done = subprocess.run(
            ["git", *who, *args], cwd=folder, check=True, capture_output=True
        )
        return done.stdout.decode().strip()

    def commits():
        return st.result_of(_run(project))["versions"]["project"]

    try:
        for folder, name in ((project.root, "code.py"), (lab, "kc_out.py")):
            git(folder, "init", "-q")
            git(folder, "add", name)
            git(folder, "commit", "-q", "-m", "one")
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("no git")
    mine, theirs = git(project.root, "rev-parse", "HEAD"), git(lab, "rev-parse", "HEAD")
    others = {str(lab.resolve()): theirs}
    assert commits() == {"commit": mine, "others": others}
    _write(lab, kc_out="OUT = 2\n")
    assert commits() == {"commit": mine, "others": others, "changes": "code"}
    both = f"commit {mine[:8]}, lab {theirs[:8]}"
    table = kc.table_of(project).read_text("utf-8")
    assert f"| before ({both}) | after ({both} + changes not committed) |" in table
    # In no repository at all: no commit has it.
    _write(tmp_path / "loose", kc_loose="L = 1\n")
    monkeypatch.syspath_prepend(str(tmp_path / "loose"))
    _write(project.root, code="import kc_loose\n")
    git(project.root, "commit", "-q", "-a", "-m", "two")
    mine = git(project.root, "rev-parse", "HEAD")
    assert commits() == {"commit": mine, "changes": "code"}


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


def test_a_value_found_to_hold_in_a_campaign_is_promoted_as_such(tuned):
    held = tuned.store_values()["A_value"]
    tuned.new_campaign("again")
    _write(tuned.root, kc_wing="WING = 2\n")

    def marked():
        return kc.changed_design(tuned, tuned.backend.value_codes("").values())

    assert tuned.promote("again") == {} and marked()
    tuned.set_values("again", {"A_value": held}, why="it holds")
    assert marked()
    assert tuned.promote("again") == {"A_value": held}
    assert not marked() and tuned.store_values()["A_value"] == held
    assert tuned.promote("again") == {}


def test_a_loop_killed_while_it_wrote_still_records_every_value(project, monkeypatch):
    monkeypatch.setattr(loop, "_after_step", lambda state: None)
    store = project.backend.store_path
    store.write_text(json.dumps({"A_value": 9.0, "B_value": 5.0}), "utf-8")
    project.set_values("", {"A_value": "7"}, why="by hand")
    same = project.store_values()["A_value"]
    _write(project.root, kc_wing="WING = 2\n")
    project.commit({"B_value": 6.0})  # and killed, before the record
    state = {
        "id": "L01",
        "round": 1,
        "pending": {
            "kind": "step",
            "values": {"A_value": same, "B_value": 6.0},
            "notes": {"A_value": {"before": same}, "B_value": {"before": 5.0}},
        },
        "rounds": [{"round": 1}],
    }
    loop._commit_pending(project, state)
    now = cc.code_version(project)
    assert project.backend.value_codes("") == {"A_value": now, "B_value": now}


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
    assert "Th('now')" in shown and "before (version " in shown
    assert "Td(children='WING = 1'" in shown and "Td(children='WING = 2'" in shown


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
