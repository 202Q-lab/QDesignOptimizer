"""What was made before the rename (when the orchestrator was the
sequencer) still works: imports, study files, adapters, the user's folder
and the settings."""

from __future__ import annotations

import importlib
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

from qdesignoptimizer.orchestrator import analyses
from qdesignoptimizer.orchestrator.app import study_fields
from qdesignoptimizer.orchestrator.engine import analysis, older_names, workspace
from qdesignoptimizer.orchestrator.engine.queue import QueueError

_SRC = Path(__file__).resolve().parents[2] / "src"


def test_the_older_package_name_gives_the_same_modules():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        old = importlib.import_module("qdesignoptimizer.sequencer.analyses")
        package = importlib.import_module("qdesignoptimizer.sequencer")
        # A study file that names an analysis by the older name.
        last = analysis.load("qdesignoptimizer.sequencer.analyses:last")
    assert old is analyses
    assert package is importlib.import_module("qdesignoptimizer.orchestrator")
    assert last is analyses.last
    # The modules keep their own names, so their lazy relative imports work
    # without a warning.
    assert analyses.__spec__.name == "qdesignoptimizer.orchestrator.analyses"
    assert package.__spec__.name == "qdesignoptimizer.orchestrator"
    with pytest.raises(ImportError):
        importlib.import_module("qdesignoptimizer.sequencer.no_such_module")
    # The GUI and the list of analyses read an older name as today's.
    assert (
        older_names.current("qdesignoptimizer.sequencer.analyses:last")
        == "qdesignoptimizer.orchestrator.analyses:last"
    )
    assert older_names.current("my_chip.fits:kappa") == "my_chip.fits:kappa"
    offered = analysis.available(["qdesignoptimizer.sequencer.analyses"])
    assert "qdesignoptimizer.orchestrator.analyses:last" in {
        a["function"] for a in offered
    }
    spec = study_fields._spec_of(
        "qdesignoptimizer.sequencer.analyses:last", {"analyses": offered}, {}
    )
    assert spec["function"] == "qdesignoptimizer.orchestrator.analyses:last"


def test_an_import_error_of_the_module_itself_is_said(monkeypatch):
    # Not hidden behind "no module named qdesignoptimizer.sequencer...".
    def broken(name, *args, **kwargs):
        if name == "qdesignoptimizer.orchestrator.analyses":
            raise ImportError("No module named 'dash'")
        return real(name, *args, **kwargs)

    real = importlib.import_module
    monkeypatch.delitem(sys.modules, "qdesignoptimizer.sequencer.analyses", False)
    monkeypatch.setattr(importlib, "import_module", broken)
    finder = next(f for f in sys.meta_path if type(f).__name__ == "_OlderPackage")
    with pytest.raises(ImportError, match="dash"):
        finder.find_spec("qdesignoptimizer.sequencer.analyses")


def test_an_older_script_imports_in_a_fresh_process():
    # A script or notebook that names only the older package.
    code = (
        "import warnings\n"
        "warnings.simplefilter('error', FutureWarning)\n"
        "try:\n"
        "    from qdesignoptimizer.sequencer.engine.queue import QueueError\n"
        "except FutureWarning as w:\n"
        "    print('warned:', w)\n"
        "warnings.simplefilter('ignore', FutureWarning)\n"
        "from qdesignoptimizer.sequencer.engine.queue import QueueError\n"
        "from qdesignoptimizer.orchestrator.engine.queue import QueueError as Q\n"
        "assert QueueError is Q\n"
        "print('same')\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(_SRC), **_base_env()},
        check=True,
    ).stdout
    assert (
        "warned: qdesignoptimizer.sequencer is now called "
        "qdesignoptimizer.orchestrator" in out
    )
    assert out.strip().endswith("same")


def _base_env():
    import os

    return {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}


def test_a_folder_with_an_older_adapter_opens(tmp_path):
    adapter = "def make_backend():\n    pass\n"
    old = tmp_path / "old_chip" / "simulations"
    old.mkdir(parents=True)
    (old / "sequencer.py").write_text(adapter, "utf-8")
    assert workspace.find_adapters(tmp_path / "old_chip") == [
        str((old / "sequencer.py").resolve())
    ]
    # Found below a parent folder too, once a folder.
    nested = tmp_path / "many" / "a"
    nested.mkdir(parents=True)
    (nested / "sequencer.py").write_text(adapter, "utf-8")
    (nested / "orchestrator.py").write_text(adapter, "utf-8")
    assert workspace.find_adapters(tmp_path / "many") == [
        str((nested / "orchestrator.py").resolve())
    ]
    # The newer name wins in simulations/ as well.
    (old / "orchestrator.py").write_text(adapter, "utf-8")
    assert workspace.find_adapters(tmp_path / "old_chip") == [
        str((old / "orchestrator.py").resolve())
    ]
    (tmp_path / "empty").mkdir()
    with pytest.raises(QueueError, match="no orchestrator.py"):
        workspace.find_adapters(tmp_path / "empty")


def test_a_remembered_project_whose_adapter_was_renamed_opens(tmp_path):
    folder = tmp_path / "chip" / "simulations"
    folder.mkdir(parents=True)
    old = folder / "sequencer.py"
    old.write_text("def make_backend():\n    pass\n", "utf-8")
    assert older_names.adapter_now(str(old)) == str(old)
    old.rename(folder / "orchestrator.py")
    assert older_names.adapter_now(str(old)) == str(folder / "orchestrator.py")
    # Gone with nothing in its place: left as it is, for the GUI to say.
    (folder / "orchestrator.py").unlink()
    assert older_names.adapter_now(str(old)) == str(old)


def test_the_older_settings_are_read(monkeypatch):
    for prefix in ("QDO_ORCHESTRATOR_", "QDO_SEQUENCER_"):
        monkeypatch.delenv(prefix + "AGENT", raising=False)
    assert older_names.env("AGENT", "the command line") == "the command line"
    monkeypatch.setenv("QDO_SEQUENCER_AGENT", "claude")
    assert older_names.env("AGENT") == "claude"
    monkeypatch.setenv("QDO_ORCHESTRATOR_AGENT", "codex")
    assert older_names.env("AGENT") == "codex"


def test_the_users_older_folder_stays_theirs(tmp_path, monkeypatch):
    assert older_names.home_in(tmp_path) == tmp_path / "qdo_orchestrator"
    (tmp_path / "qdo_sequencer").mkdir()
    # Its machine lock is the one an older version takes too.
    assert older_names.home_in(tmp_path) == tmp_path / "qdo_sequencer"
    (tmp_path / "qdo_orchestrator").mkdir()
    assert older_names.home_in(tmp_path) == tmp_path / "qdo_orchestrator"
    # A home given by the older setting.
    monkeypatch.delenv("QDO_ORCHESTRATOR_HOME", raising=False)
    monkeypatch.setenv("QDO_SEQUENCER_HOME", str(tmp_path / "given"))
    assert workspace.user_home() == tmp_path / "given"
