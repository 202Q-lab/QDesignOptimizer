"""Pre-figures drawn when a study is queued and kept in its folder."""

from __future__ import annotations

import json

from qdesignoptimizer.sequencer.app.queue_state import Bridge
from qdesignoptimizer.sequencer.engine import prefigures as pf

from .helpers import make_project

PICTURE = {"title": "HFSS eigenmode", "png": "iVBORw0KGgo=", "caption": "drawn"}


def _bridge(tmp_path):
    bridge = Bridge(project=make_project(tmp_path))
    calls = []

    def preview(folder, campaign=None):
        calls.append(folder)
        return [dict(PICTURE)]

    bridge.project.backend.preview = preview
    return bridge, calls


def test_pictures_are_kept_while_the_study_is_unchanged(tmp_path):
    bridge, calls = _bridge(tmp_path)
    project = bridge.project
    job_id = project.add("A.calibrate")
    folder = project.queue.folder(job_id)
    assert pf.load(project, folder, None) is None
    assert pf.make(project, folder, None) == [PICTURE]
    assert pf.load(project, folder, None) == [PICTURE]
    # An edit of the study: drawn again.
    (folder / "task.yaml").write_text("value: 2.0\n", "utf-8")
    assert pf.load(project, folder, None) is None
    pf.make(project, folder, None)
    # A design value written meanwhile: drawn again too.
    store = json.loads(project.backend.store_path.read_text("utf-8"))
    project.backend.store_path.write_text(
        json.dumps({**store, "A_value": 9.0}), "utf-8"
    )
    assert pf.load(project, folder, None) is None


def test_the_gui_shows_kept_pictures_without_drawing(tmp_path):
    bridge, calls = _bridge(tmp_path)
    job_id = bridge.project.add("A.calibrate")
    assert bridge.preview("queue", job_id) == [PICTURE]
    assert len(calls) == 1
    assert bridge.preview("queue", job_id) == [PICTURE]
    assert len(calls) == 1  # kept: not drawn again


def test_queueing_in_the_gui_starts_drawing_in_the_background(tmp_path, monkeypatch):
    bridge, _ = _bridge(tmp_path)
    started = []
    monkeypatch.setattr(pf, "start_background", lambda ref, ids: started.append(ids))
    bridge.add("task", "A.calibrate")
    assert started == [bridge.project.queue.ids()]


def test_the_command_draws_and_keeps_them(tmp_path, capsys, monkeypatch):
    from qdesignoptimizer.sequencer.backends.fake import FakeBackend
    from qdesignoptimizer.sequencer.engine.cli import main

    root = tmp_path / "p"
    root.mkdir()
    (root / "sequencer.py").write_text(
        "from pathlib import Path\n"
        "from qdesignoptimizer.sequencer.backends.fake import FakeBackend\n"
        "def make_backend():\n"
        "    b = FakeBackend(Path(__file__).parent)\n"
        f"    b.preview = lambda folder, campaign=None: [{PICTURE!r}]\n"
        "    return b\n",
        "utf-8",
    )
    del FakeBackend
    assert main([str(root / "sequencer.py"), "add", "A.calibrate"]) == 0
    job_id = capsys.readouterr().out.split()[-1]
    assert main([str(root / "sequencer.py"), "prefigures", job_id]) == 0
    assert "1 picture(s) drawn" in capsys.readouterr().out
    assert main([str(root / "sequencer.py"), "prefigures", job_id]) == 0
    assert "already drawn" in capsys.readouterr().out


def test_the_worker_python_can_be_another(monkeypatch):
    monkeypatch.setenv(pf.PYTHON_ENV, r"C:\envs\chip\python.exe")
    assert pf.python() == r"C:\envs\chip\python.exe"
