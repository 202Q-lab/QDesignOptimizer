"""Text beyond ASCII (å, µ, →) is written as itself, in UTF-8, and read
back the same."""

from __future__ import annotations

import yaml

from qdesignoptimizer.orchestrator.engine import state as st
from qdesignoptimizer.orchestrator.engine.job import dump_yaml, job_file
from qdesignoptimizer.orchestrator.engine.runner import Runner
from qdesignoptimizer.orchestrator.engine.yaml_edit import rewrite

from .helpers import make_project

WORDS = "Länge 5 µm → ok, å ä ö"


def test_a_rewrite_writes_the_text_as_it_is_and_reads_it_back():
    for end in ("\n", "\r\n"):
        text = f"# å header{end}notes: ''{end}passes: 15{end}"
        out = rewrite(text, {"notes": WORDS, "passes": 15})
        assert WORDS in out and "\\x" not in out and "\\u" not in out
        assert yaml.safe_load(out) == {"notes": WORDS, "passes": 15}
        assert out.startswith("# å header")
        assert out.count("\r\n") == (out.count("\n") if end == "\r\n" else 0)


def test_a_file_written_with_escapes_still_reads_and_rewrites():
    text = 'notes: "L\\xE4nge 5 \\xB5m \\u2192 ok"\npasses: 15\n'
    data = yaml.safe_load(text)
    assert data["notes"] == "Länge 5 µm → ok"
    assert rewrite(text, data) == text  # nothing changed, nothing rewritten
    out = rewrite(text, {**data, "passes": 16})
    assert yaml.safe_load(out) == {**data, "passes": 16}


def test_dump_yaml_writes_the_text_as_it_is(tmp_path):
    data = {"why": WORDS, "list": ["µ", {"→": "å"}]}
    text = dump_yaml(data, "header with ö")
    assert WORDS in text and "# header with ö" in text and "\\u" not in text
    path = tmp_path / "x.yaml"
    st.write_text(path, text)
    assert path.read_bytes().decode("utf-8") == text
    assert yaml.safe_load(path.read_text("utf-8")) == data


def test_a_study_whose_why_and_notes_are_not_ascii_queues_and_runs(tmp_path):
    project = make_project(tmp_path)
    job_id = project.add("A.calibrate", save=True, why="å µ → why")
    path = job_file(project.queue.folder(job_id))
    old = path.read_text("utf-8")
    raw = yaml.safe_load(old)
    st.write_text(path, rewrite(old, {**raw, "notes": "å µ → notes"}))
    assert "å µ → why" in path.read_bytes().decode("utf-8")
    assert project.problems(job_id) == []
    job = project.job(job_id)
    assert job.why == "å µ → why" and job.notes == "å µ → notes"
    final = Runner(project).run()
    assert final.status == st.FINISHED
    (done,) = project.queue.completed()
    written = job_file(done).read_bytes().decode("utf-8")
    assert "å µ → why" in written and "å µ → notes" in written
    ran = yaml.safe_load(written)
    assert ran["why"] == "å µ → why" and ran["notes"] == "å µ → notes"
