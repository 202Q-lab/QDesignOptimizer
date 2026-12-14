"""Dash entry point for the queue GUI.

Run with::

    python -m qdesignoptimizer.orchestrator.app [<project> ...] [--port 8051]

A project is its ``orchestrator.py`` or its folder (searched for one); a
parent folder opens every design below it. Several projects share one
queue (``engine.workspace``). The connected project folders are
remembered (``connected.json`` in the user's ``qdo_orchestrator`` folder):
with no project named, the last ones open again; one named is added.

``build_app()`` builds the app (layout + callbacks) without starting a
server, so it can be imported and smoke-tested. Port 8051 by default,
so it does not collide with another Dash app's (8050).
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
from urllib.parse import urlsplit

import flask
from dash import Dash

from ..engine.project import Project
from ..engine.workspace import user_home
from . import layout, study_fields, theme
from .callbacks import (
    register_callbacks,
    register_editor_callbacks,
    register_pins_callbacks,
    register_preview_callbacks,
    register_template_callbacks,
)
from .queue_state import REPORT_URL, THUMBNAIL_URL, Bridge, read_connected

#: The connected project folders, kept for the next start.
CONNECTED_FILE = "connected.json"

_INDEX = (
    """<!DOCTYPE html>
<html>
<head>
{%metas%}
<title>{%title%}</title>
{%favicon%}
{%css%}
<style>"""
    + theme.CSS
    + """</style>
</head>
<body>
{%app_entry%}
<footer>{%config%}{%scripts%}{%renderer%}</footer>
</body>
</html>"""
)


def build_app(
    ref: str | list = "",
    project: Project | None = None,
    remember: Path | None = None,
) -> Dash:
    """Build the queue GUI for one project or several.

    Args:
        ref: A project's ``orchestrator.py`` or folder, or a list of them.
        project: Injected project (tests); else opened from ``ref``.
        remember: The file the connected project folders are kept in.

    Returns:
        The Dash app, not started.
    """
    bridge = Bridge(ref, project=project, remember=remember)
    app = Dash(
        __name__,
        title="QDesignOptimizer orchestrator",
        update_title=None,  # type: ignore[arg-type]
        suppress_callback_exceptions=True,
    )
    app.index_string = _INDEX
    # A function: each page load gets its own tab id (layout.page).
    app.layout = layout.page
    register_callbacks(app, bridge)
    register_template_callbacks(app, bridge)
    register_preview_callbacks(app, bridge)
    register_pins_callbacks(app, bridge)
    register_editor_callbacks(app, bridge)
    study_fields.register(app)
    app.qdo_bridge = bridge  # type: ignore[attr-defined]

    @app.server.before_request
    def _local_only():
        # The GUI edits files and starts the runner, and has no login: it
        # answers this computer's own pages only. A page elsewhere that
        # points its name at 127.0.0.1 (DNS rebinding) still sends its
        # own name as Host, and its address as Origin.
        if not getattr(app, "qdo_local_only", True):
            return None
        if not _is_local(flask.request.host) or not _is_local(
            flask.request.headers.get("Origin"), origin=True
        ):
            flask.abort(403)
        return None

    @app.server.route(f"{REPORT_URL}/<token>/<path:name>")
    def _report_file(token: str, name: str):  # the report's pictures
        path = bridge.report_file(token, name)
        if path is None:
            flask.abort(404)
        return flask.send_file(path)

    @app.server.route(f"{THUMBNAIL_URL}/<version>/<path:key>")
    def _thumbnail(version: str, key: str):  # the queue's small pre-figures
        del version  # in the address for the browser: a new one, a new picture
        png = bridge.thumbnail(key)
        if png is None:
            flask.abort(404)
        return flask.Response(
            png,
            mimetype="image/png",
            headers={"Cache-Control": "private, max-age=86400"},
        )

    return app


LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1")


def _is_local(value: str | None, origin: bool = False) -> bool:
    """Whether a request's ``Host`` (or its ``Origin``, which may be
    absent) names this computer itself."""
    if not value:
        return origin  # no Origin: not sent by a page elsewhere
    try:
        host = urlsplit(value if origin else f"//{value}").hostname
    except ValueError:
        return False
    return (host or "").lower() in LOCAL_HOSTS


def _gone(ref: str) -> bool:
    """Whether a remembered project is no longer there: a folder or file
    (``file.py:factory`` too) that does not exist. A dotted module name
    is not a path, and is left to load (or say why it does not)."""
    text = str(ref)
    if ".py:" in text:
        text = text.split(".py:", 1)[0] + ".py"
    elif not (text.endswith(".py") or "/" in text or "\\" in text):
        return False
    return not Path(text).exists()


def main(argv: list[str] | None = None) -> None:
    """``python -m qdesignoptimizer.orchestrator.app``."""
    parser = argparse.ArgumentParser(prog="python -m qdesignoptimizer.orchestrator.app")
    parser.add_argument(
        "project",
        nargs="*",
        help="a project's orchestrator.py or folder, added to the connected "
        "ones (none: those connected last time); several share one queue",
    )
    parser.add_argument("--port", type=int, default=8051)
    args = parser.parse_args(argv)
    debug = os.environ.get("QDO_ORCHESTRATOR_DEBUG", "") not in ("", "0", "false")
    if not debug:
        # The page polls every 2 s; one request line per poll buries
        # anything worth reading in the console.
        logging.getLogger("werkzeug").setLevel(logging.WARNING)
    remember = user_home() / CONNECTED_FILE
    refs = list(dict.fromkeys(read_connected(remember)))
    for given in args.project:
        given = str(Path(given).resolve()) if Path(given).exists() else given
        if given not in refs:
            refs.append(given)
    # Gone since last time (moved, deleted): not opened, not forgotten
    # silently either -- the console says so.
    missing = [r for r in refs if _gone(r)]
    for ref in missing:
        print(f"not connected (not there any more): {ref}")
    refs = [r for r in refs if r not in missing]
    app = build_app(refs, remember=remember)
    # This computer only, unless HOST says otherwise (Dash reads it too):
    # then whoever reaches the port can edit the projects and run code.
    host = os.environ.get("HOST") or "127.0.0.1"
    if host not in LOCAL_HOSTS:
        app.qdo_local_only = False  # type: ignore[attr-defined]
        print(
            f"WARNING: HOST={host}: the GUI has no login, and anyone who "
            "reaches this port can change the projects and start the runner"
        )
    try:
        app.run(debug=debug, host=host, port=args.port)
    finally:
        app.qdo_bridge.close()
