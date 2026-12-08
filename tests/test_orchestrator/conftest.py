"""Every test gets its own user folder (machine lock, shared state), so a
test never touches the real one or waits on another test's lock."""

import os

import pytest


def pytest_collection_modifyitems(config, items):
    """Tests marked ``ansys`` solve in Ansys: skipped unless QDO_ANSYS=1."""
    del config
    if os.environ.get("QDO_ANSYS") == "1":
        return
    skip = pytest.mark.skip(reason="needs Ansys: set QDO_ANSYS=1 to run")
    for item in items:
        if "ansys" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def _own_user_home(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("QDO_ORCHESTRATOR_HOME", str(tmp_path_factory.mktemp("home")))
    # The demo projects' "solve" takes no time in a test.
    monkeypatch.setenv("QDO_DEMO_SOLVE_SECONDS", "0")
    # No browser opens to print a report as PDF (test_report_pdf does).
    monkeypatch.setenv("QDO_PDF_BROWSER", "none")


@pytest.fixture(autouse=True)
def _no_drawing_ahead(monkeypatch):
    """The GUI draws queued studies' pre-figures in processes of their
    own; the tests start none."""
    monkeypatch.setenv("QDO_DRAW_AHEAD", "0")
