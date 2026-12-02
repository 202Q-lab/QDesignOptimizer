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


def test_pictures_drawn_while_the_study_changed_are_not_kept_as_current(tmp_path):
    bridge, _ = _bridge(tmp_path)
    project = bridge.project
    job_id = project.add("A.calibrate")
    folder = project.queue.folder(job_id)

    def slow_preview(folder_, campaign=None):
        # Edited while it is being drawn.
        (folder / "task.yaml").write_text("value: 5.0\n", "utf-8")
        return [dict(PICTURE)]

    project.backend.preview = slow_preview
    pf.make(project, folder, None)
    assert pf.load(project, folder, None) is None  # drawn from the old files


def test_a_note_does_not_throw_the_pictures_away(tmp_path):
    bridge, _ = _bridge(tmp_path)
    project = bridge.project
    job_id = project.add("A.calibrate")
    folder = project.queue.folder(job_id)
    pf.make(project, folder, None)
    job = (folder / "job.yaml").read_text("utf-8")
    (folder / "job.yaml").write_text(job.replace("notes: ''", "notes: a note"), "utf-8")
    assert pf.load(project, folder, None) == [PICTURE]


def test_studies_queued_elsewhere_are_drawn_ahead_once(tmp_path, monkeypatch):
    bridge, _ = _bridge(tmp_path)
    started = []
    monkeypatch.setattr(pf, "start_background", lambda ref, ids: started.append(ids))
    first = bridge.project.add("A.calibrate")  # as an agent or a loop queues
    bridge.snapshot()
    bridge.snapshot()
    assert started == [[first]]
    second = bridge.project.add("B.measure")
    bridge.snapshot()
    assert started == [[first], [second]]


def _png(size=(400, 200)):
    import base64
    import io

    from PIL import Image

    out = io.BytesIO()
    Image.new("RGB", size, "white").save(out, format="PNG")
    return base64.b64encode(out.getvalue()).decode("ascii")


def _size(png):
    import io

    from PIL import Image

    return Image.open(io.BytesIO(png)).size


def test_a_queued_studys_pre_figure_is_a_thumbnail_in_its_row(tmp_path, monkeypatch):
    from qdesignoptimizer.sequencer.app import layout, queue_state
    from qdesignoptimizer.sequencer.app.server import build_app

    monkeypatch.setattr(pf, "start_background", lambda ref, ids: None)
    bridge, _ = _bridge(tmp_path)
    project = bridge.project
    job_id = project.add("A.calibrate")
    # None drawn anywhere: no column.
    (row,) = bridge.snapshot()["rows"]
    assert row["pictures"] == {}
    assert "Pre-render" not in str(layout.queue_table(bridge.snapshot(), None))
    pictures = [
        {**PICTURE, "png": _png(), "box": [0.25, 0.0, 0.5, 1.0]},
        {**PICTURE, "title": "Q3D", "png": _png()},
    ]
    project.backend.preview = lambda folder, campaign=None: pictures
    folder = project.queue.folder(job_id)
    pf.make(project, folder, None)
    snap = bridge.snapshot()
    (row,) = snap["rows"]
    assert row["pictures"]["titles"] == ["HFSS eigenmode", "Q3D"]
    assert not row["pictures"]["stale"]
    # The pictures themselves are not in what every refresh sends.
    assert pictures[0]["png"] not in json.dumps(snap, default=str)
    text = str(layout.queue_table(snap, None))
    assert "Pre-render" in text and "+ 1 more" in text
    assert "qs-thumb-stale" not in text
    # Served small, cropped to the plot.
    client = build_app(project=project).server.test_client()
    reply = client.get(row["pictures"]["src"])
    assert reply.status_code == 200 and reply.mimetype == "image/png"
    assert _size(reply.data) == (100, 200)
    for other in ("nope", "..", f"../completed/{job_id}", "hold/x"):
        address = f"{queue_state.THUMBNAIL_URL}/0/{other}"
        assert client.get(address).status_code == 404
    # The study edited since: the picture is faded, and says why.
    (folder / "task.yaml").write_text("value: 2.0\n", "utf-8")
    snap = bridge.snapshot()
    assert snap["rows"][0]["pictures"]["stale"]
    assert "qs-thumb-stale" in str(layout.queue_table(snap, None))
    # Drawn again: current, at another address.
    bridge.preview("queue", job_id)
    again = bridge.snapshot()["rows"][0]["pictures"]
    assert not again["stale"] and again["src"] != row["pictures"]["src"]
    # On hold it keeps its picture.
    bridge.park(job_id)
    (held,) = bridge.snapshot()["held"]
    assert "qs-thumb" in str(layout.held_table(bridge.snapshot(), None))
    assert client.get(held["pictures"]["src"]).status_code == 200


def test_a_picture_kept_without_its_plot_area_is_shown_whole(tmp_path):
    from qdesignoptimizer.sequencer.app import queue_state

    small = queue_state._small_png(  # pylint: disable=protected-access
        {"png": _png((1000, 500))}
    )
    assert _size(small) == (360, 180)


def test_a_queued_studys_problem_and_note_are_in_its_study_cell():
    from qdesignoptimizer.sequencer.app import layout

    row = {
        "id": "s1",
        "n": 1,
        "label": "Resonator R1 frequency",
        "notes": "check the gap",
        "problems": ["no such component", "no such pin"],
    }
    snap = {"rows": [row], "held": [row]}
    for page in (layout.queue_table(snap, None), layout.held_table(snap, None)):
        text = str(page)
        assert "cannot run: no such component" in text and "no such pin" in text
        assert "title='check the gap'" in text
        # What it is: on hover, not a line of its own.
        assert "title='Resonator R1 frequency'" in text
        assert "Div(children='Resonator R1 frequency'" not in text
    assert "Th('Notes')" not in str(layout.queue_table(snap, None))


def test_the_study_type_says_its_iterations_and_other_settings():
    from qdesignoptimizer.sequencer.app import layout

    row = {"study_type": "ANMod optimization", "iterations": 4, "settings": ""}
    tag = layout._type_tag  # pylint: disable=protected-access
    assert "ANMod optimization · 4 iterations" in str(tag(row))
    assert "timeout_hours 2" in str(tag({**row, "settings": "timeout_hours 2"}))
    # A sweep solves each point once, whatever its iterations say.
    assert "iterations'" not in str(tag({**row, "study_type": layout.SWEEP_TYPE}))
    assert "4" not in str(tag({**row, "study_type": layout.SINGLE_TYPE}))
