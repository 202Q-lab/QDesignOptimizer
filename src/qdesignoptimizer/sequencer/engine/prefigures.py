"""Pre-figures drawn ahead: when a study is queued, a background process
draws what it simulates (its backend's ``preview``) and keeps the
pictures in the study's folder (``.prefigures.json``), so the GUI shows
them at once instead of building the chip while you wait.

The pictures are kept with a signature of what they were drawn from --
the study's files and the design values of its store -- and used only
while that still matches; an edit, or a value written back meanwhile,
draws them again.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from . import state as st

log = logging.getLogger("qdesignoptimizer.sequencer.prefigures")

CACHE = ".prefigures.json"
#: ``QDO_DRAW_AHEAD=0``: no drawing ahead (the tests).
OFF_ENV = "QDO_DRAW_AHEAD"
#: The Python the background process runs in (as the worker's).
PYTHON_ENV = "QDO_WORKER_PYTHON"


def python() -> str:
    """The interpreter for the chip's code: ``QDO_WORKER_PYTHON`` when
    set (the environment with the chip's packages), else this one."""
    return os.environ.get(PYTHON_ENV) or sys.executable


def signature(project, folder: Path, campaign: str | None) -> str:
    """What the pictures are drawn from: the study's files (not its
    dot-files) and its store's design values."""
    digest = hashlib.sha256()
    for path in sorted(Path(folder).iterdir()):
        # Not job.yaml: a note or a setting does not change the pictures.
        if path.is_file() and not path.name.startswith(".") and path.name != "job.yaml":
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    try:
        values = project.store_values(campaign or "")
    except Exception:  # noqa: BLE001 -- unknown: never matches
        values = {"?": os.urandom(8).hex()}
    digest.update(json.dumps(values, sort_keys=True, default=str).encode())
    return digest.hexdigest()


def load(project, folder: Path, campaign: str | None) -> list[dict] | None:
    """The kept pictures, if they were drawn from what the study is now."""
    path = Path(folder) / CACHE
    data = st.read_json(path) if path.is_file() else None
    if not isinstance(data, dict):
        return None
    try:
        if data.get("signature") != signature(project, folder, campaign):
            return None
    except OSError:
        return None
    pictures = data.get("pictures")
    return pictures if isinstance(pictures, list) else None


def keep(
    project,
    folder: Path,
    campaign: str | None,
    pictures: list[dict],
    drawn_from: str | None = None,
) -> None:
    """Keep pictures just drawn (best effort: a study that started
    meanwhile has moved, and then nothing is kept). ``drawn_from``: the
    signature taken BEFORE drawing -- an edit made while drawing then
    does not match, and the pictures are drawn again when asked."""
    try:
        st.write_json(
            Path(folder) / CACHE,
            {
                "signature": drawn_from or signature(project, folder, campaign),
                "pictures": _plain(pictures),
                "drawn": st.now(),
            },
        )
    except OSError:
        pass


def make(project, folder: Path, campaign: str | None) -> list[dict]:
    """Draw a study's pictures now and keep them.

    Raises:
        Exception: Whatever drawing raised.
    """
    drawn_from = signature(project, folder, campaign)
    pictures = list(project.backend.preview(folder, campaign=campaign) or [])
    keep(project, folder, campaign, pictures, drawn_from)
    return pictures


def start_background(project_ref: str, ids: list[str]) -> None:
    """Draw these queued studies' pictures in a process of their own
    (one for all of them, one after the other), so queueing never waits.
    Its output goes to ``out/logs/prefigures.log``."""
    if not ids or os.environ.get(OFF_ENV) == "0":
        return
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    try:
        logs = Path(project_ref)
        logs = (logs if logs.is_dir() else logs.parent.parent) / "out" / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        with open(logs / "prefigures.log", "a", encoding="utf-8") as out:
            subprocess.Popen(  # pylint: disable=consider-using-with
                [
                    python(),
                    "-m",
                    "qdesignoptimizer.sequencer",
                    str(project_ref),
                    "prefigures",
                    *ids,
                ],
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.STDOUT,
                creationflags=flags,
            )
    except OSError as exc:
        log.warning("could not start drawing pre-figures: %s", exc)


def _plain(value: Any) -> Any:
    """JSON-safe: bytes as text, the rest as it is."""
    if isinstance(value, bytes):
        return value.decode("ascii", "replace")
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value
