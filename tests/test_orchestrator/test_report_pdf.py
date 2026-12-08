"""A written report printed to PDF: which browser, the page it prints,
and a report that stands without one."""

from __future__ import annotations

import io
import subprocess
import threading
import time
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

import pytest
from PIL import Image

from qdesignoptimizer.orchestrator.engine import pdf
from qdesignoptimizer.orchestrator.engine import report as rp
from qdesignoptimizer.orchestrator.engine.runner import Runner

from .helpers import make_project
from .test_report import ADAPTER

REPORT = """# Simulation report

| Qubit | f01 |
| --- | --- |
| qubit_1 | 4.05 <GHz> |

![Study flow](study_flow.png)

```mermaid
flowchart TD
    s1["<b>study</b>"]
```

![Model](pictures/run/hfss.png)
"""


def _picture(path, width, height, gaps=()):
    """A grey picture with white rows at ``gaps``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (width, height), (90, 90, 90))
    for y in gaps:
        image.paste((255, 255, 255), (0, y, width, y + 10))
    image.save(path)


def test_the_browser_is_the_one_named_or_none(monkeypatch):
    monkeypatch.setenv(pdf.BROWSER_ENV, "none")
    assert pdf.browser() is None
    assert pdf.write([]) == []
    monkeypatch.setenv(pdf.BROWSER_ENV, "/opt/edge/msedge")
    assert pdf.browser() == "/opt/edge/msedge"


def test_the_page_drops_the_mermaid_source_and_cuts_a_tall_picture(tmp_path):
    folder, scratch = tmp_path / "report", tmp_path / "scratch"
    scratch.mkdir(parents=True)
    # five pages tall, with blank rows between its cards
    _picture(folder / "study_flow.png", 200, 1400, gaps=range(100, 1400, 150))
    _picture(folder / "pictures" / "run" / "hfss.png", 200, 150)

    page = pdf.page(REPORT, folder, scratch)

    assert "mermaid" not in page and "flowchart" not in page
    assert "<table>" in page and "&lt;GHz&gt;" in page
    parts = sorted(scratch.glob("study_flow_part*.png"))
    assert len(parts) >= 5
    assert all(p.as_uri() in page for p in parts)
    # each part fits a page, and the parts make the whole picture
    heights = [Image.open(p).size[1] for p in parts]
    assert max(heights) <= 200 * pdf.PAGE_ASPECT and sum(heights) == 1400
    # cut at the blank rows, not through a card
    for part in parts[:-1]:
        last = (
            Image.open(part).convert("L").getpixel((100, Image.open(part).size[1] - 1))
        )
        assert last == 255
    # a picture that fits stays as it is, found from the report's folder
    assert "](pictures/run/hfss.png)" not in page  # rendered, not left as Markdown
    assert 'src="pictures/run/hfss.png"' in page
    assert folder.resolve().as_uri() in page


def test_a_picture_with_too_long_a_path_is_copied_for_the_browser(
    tmp_path, monkeypatch
):
    """Past Windows' 260 characters the browser prints the caption and no
    picture (seen with a project deep in the disk)."""
    folder, scratch = tmp_path / "report", tmp_path / "scratch"
    scratch.mkdir(parents=True)
    _picture(folder / "study_flow.png", 200, 150)
    model = folder / "pictures" / "run" / "hfss.png"
    _picture(model, 200, 150)
    monkeypatch.setattr(pdf, "LONG_PATH", len(str(model.resolve())))

    page = pdf.page(REPORT, folder, scratch)

    (copy,) = scratch.glob("long_*.png")
    assert copy.as_uri() in page and 'src="pictures/run/hfss.png"' not in page
    assert copy.read_bytes() == model.read_bytes()
    # The shorter path stays where it is; a picture that is not there too.
    assert 'src="study_flow.png"' in page
    model.unlink()
    assert 'src="pictures/run/hfss.png"' in pdf.page(REPORT, folder, scratch)


def test_a_browser_that_does_not_print_leaves_no_pdf(tmp_path, monkeypatch):
    monkeypatch.setenv(pdf.BROWSER_ENV, str(tmp_path / "no-such-browser"))
    report = tmp_path / "report.md"
    report.write_text(REPORT, "utf-8")
    assert pdf.write([report]) == []
    assert not report.with_suffix(".pdf").exists()


def _browser_that_ends_first(monkeypatch, code=0, prints=True):
    """A browser whose command ends before its PDF is written, as Edge's
    does; the pages it read when it printed."""
    read = []

    def run(command, **_):
        target = next(a for a in command if a.startswith("--print-to-pdf="))
        page = Path(url2pathname(urlparse(command[-1]).path))

        def late():
            time.sleep(0.3)
            read.append(page.read_text("utf-8"))
            with open(target.split("=", 1)[1], "wb") as out:
                out.write(b"%PDF-1.4 half")
                out.flush()
                time.sleep(0.3)
                out.write(b" and the rest %%EOF\n")

        if prints:
            threading.Thread(target=late).start()
        return subprocess.CompletedProcess(command, code)

    monkeypatch.setenv(pdf.BROWSER_ENV, "a-browser")
    monkeypatch.setattr(pdf.subprocess, "run", run)
    return read


def test_a_pdf_that_comes_after_the_browser_ended_is_waited_for(tmp_path, monkeypatch):
    read = _browser_that_ends_first(monkeypatch)
    report = tmp_path / "report.md"
    report.write_text(REPORT, "utf-8")
    assert pdf.write([report]) == [report.with_suffix(".pdf")]
    assert report.with_suffix(".pdf").read_bytes().endswith(b"the rest %%EOF\n")
    # The page it prints was still there.
    (page,) = read
    assert "Simulation report" in page


def test_a_browser_that_failed_is_not_waited_for(tmp_path, monkeypatch):
    _browser_that_ends_first(monkeypatch, code=1, prints=False)
    report = tmp_path / "report.md"
    report.write_text(REPORT, "utf-8")
    start = time.monotonic()
    assert pdf.write([report]) == []
    assert time.monotonic() - start < 5
    # One that says it printed and did not: until the time is up.
    _browser_that_ends_first(monkeypatch, prints=False)
    monkeypatch.setattr(pdf, "LATE_SECONDS", 0.3)
    assert pdf.write([report]) == []


def test_a_written_report_comes_as_pdf_where_a_browser_prints(tmp_path, monkeypatch):
    monkeypatch.delenv(pdf.BROWSER_ENV)
    if pdf.browser() is None:
        pytest.skip("no Chromium browser here to print with")
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    project = make_project(tmp_path / "p")
    (project.root / "orchestrator.py").write_text(ADAPTER, "utf-8")
    project.add(project.backend.catalog().tasks[0].key)
    Runner(project).run()
    from qdesignoptimizer.orchestrator.engine.workspace import Workspace

    workspace = Workspace([project])
    runs = rp.collect(workspace, rp.default_selection(rp.completed_runs(workspace)))

    folder = rp.write(project, runs, None)

    for name in ("report.pdf", "report_brief.pdf"):
        assert (folder / name).read_bytes()[:5] == b"%PDF-"
