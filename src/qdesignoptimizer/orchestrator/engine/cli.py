"""Command line.

    python -m qdesignoptimizer.orchestrator guide     (how an agent works the queue)
    python -m qdesignoptimizer.orchestrator <orchestrator.py> list
    python -m qdesignoptimizer.orchestrator <orchestrator.py> add <study> [--settings JSON|@FILE] [--campaign KEY]
        [--needs ID ...] (studies that must have run successfully first)
        [--by NAME] [--why TEXT] (who queues it and why; the GUI shows both)
        [--hold] (on hold, to fill in first) [--simulation-only] (every target off)
        [--analysis FILE] (an analysis of its results: function, args)
        [--values FILE ...] (its own design values; one study per file)
    python -m qdesignoptimizer.orchestrator <orchestrator.py> sequence <file.yaml or key> [--campaign KEY] [--needs ID ...]
        [--by NAME] [--why TEXT]
    python -m qdesignoptimizer.orchestrator <orchestrator.py> decide [<sNN> continue|restart]
        (a study sequence half run when the project's code changed waits
        for this; without arguments, lists those that wait)
    python -m qdesignoptimizer.orchestrator <orchestrator.py> loop [<L03> [show|stop-after-round|resume|more|apply-step|edit --from FILE]]
        (a study sequence with repeat: starts a loop when queued with ``sequence``)
    python -m qdesignoptimizer.orchestrator <orchestrator.py> wait <id> [<id> ...] [--timeout S]
        (until each has run; prints its result and folder. Exit 0 all done,
        1 one failed, was stopped or is on hold, 2 one is unknown, 3 timed out)
    python -m qdesignoptimizer.orchestrator <orchestrator.py> reanalyse <id or folder> [--analysis FILE]
        (a completed study's analysis again, without solving)
    python -m qdesignoptimizer.orchestrator <orchestrator.py> report [<id> ...] [--show brief|full|table|tsv]
    python -m qdesignoptimizer.orchestrator <orchestrator.py> campaign list
    python -m qdesignoptimizer.orchestrator <orchestrator.py> campaign new <key> [--question TEXT] [--shared]
    python -m qdesignoptimizer.orchestrator <orchestrator.py> campaign promote <key> [<name> ...]
    python -m qdesignoptimizer.orchestrator <orchestrator.py> campaign set [<key>] NAME=VALUE ... --why TEXT
    python -m qdesignoptimizer.orchestrator <orchestrator.py> check
    python -m qdesignoptimizer.orchestrator <orchestrator.py> check-templates
    python -m qdesignoptimizer.orchestrator <orchestrator.py> prefigures <id> [<id> ...]
        (draw these queued studies' pictures now and keep them)
    python -m qdesignoptimizer.orchestrator <orchestrator.py> run --yes [--keep] [--notify]
        (--notify: a desktop notification for each failed study and at the end)
    python -m qdesignoptimizer.orchestrator <orchestrator.py> stop [--now]
        (--now: cut off the study being solved; Ansys is left alone)
    python -m qdesignoptimizer.orchestrator <orchestrator.py> remove <id>   (kept in out/removed/)
    python -m qdesignoptimizer.orchestrator <orchestrator.py> prune --older-than DAYS [--yes]
        (old completed studies to out/archive/; nothing is deleted)
    python -m qdesignoptimizer.orchestrator <orchestrator.py> export <folder or id> [--to CSV]
    python -m qdesignoptimizer.orchestrator <orchestrator.py> code <folder or id> [--against <folder or id>]
        (what changed in the project's code since a study ran)
    python -m qdesignoptimizer.orchestrator <orchestrator.py> requeue <completed folder name>
    python -m qdesignoptimizer.orchestrator <orchestrator.py> park <id>     (on hold; unpark <id> queues it)
    python -m qdesignoptimizer.orchestrator <orchestrator.py> move <id> --first | --last | --to N
        (or --before ID / --after ID: next to another queued study)
    python -m qdesignoptimizer.orchestrator <orchestrator.py> write <id> <file> [--from PATH] [--by NAME]
        (replace one file of a queued or held study; the text is read from
        PATH or standard input. Refused while someone edits the study in
        the GUI; the GUI shows "being edited by NAME" meanwhile.)

Several projects, one queue (``workspace``): name more with ``-p``; a
project may also be given as its folder::

    python -m qdesignoptimizer.orchestrator <design A> -p <design B> run --yes

Studies are then ``<project>/<id>`` and catalog keys ``<project>/<key>``
(a bare one does when only one project has it).

The same commands run as ``qdo-orchestrator`` (and the GUI as ``qdo-orchestrator-gui``)
once the package is installed.

In PowerShell, JSON on the command line loses its quotes: write it to a
file and pass ``--settings @file.json``.

Exit codes: 0 ok, 2 something is not valid, 1 refused or failed
(``wait`` has its own, above).
"""

from __future__ import annotations

import argparse
import codecs
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import yaml

from . import kept_code as kc
from . import state as st
from .code_change import (
    CONTINUE,
    RESTART,
    decide,
    not_repointed,
    waiting,
    went_on,
)
from .lease import LeaseHeld, check_free, lease_guard, release_lease, take_lease
from .loading import BackendError
from .queue import QueueError, load_job_from
from .runner import Runner, RunRefused, check_queue, configure_console_logging
from .sequence import SequenceError, load_sequence
from .worker import WorkerError
from .workspace import Workspace, open_workspace, user_home

#: Who a command line is, in the GUI: an agent sets QDO_ORCHESTRATOR_AGENT.
_AGENT = os.environ.get("QDO_ORCHESTRATOR_AGENT") or "the command line"


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``python -m qdesignoptimizer.orchestrator``."""
    args_in = sys.argv[1:] if argv is None else list(argv)
    if args_in == ["guide"]:
        # No project: the guide is the package's, for any project.
        sys.stdout.write(guide_text())
        return 0
    prog = Path(sys.argv[0]).stem
    parser = argparse.ArgumentParser(
        prog=(
            prog
            if prog.startswith("qdo-orchestrator")
            else "python -m qdesignoptimizer.orchestrator"
        )
    )
    parser.add_argument(
        "project", help="the project's orchestrator.py (its adapter) or folder"
    )
    parser.add_argument(
        "-p",
        "--project",
        dest="more",
        action="append",
        default=[],
        help="another project sharing the queue (repeatable)",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="the queue and the latest completed")
    p_report = sub.add_parser(
        "report",
        help="a report of completed studies (brief, full, and a table "
        "for Notion), written to out/reports/",
    )
    p_report.add_argument(
        "studies",
        nargs="*",
        help="completed studies, by folder name or id (the latest with that "
        "id); default: the latest of each study",
    )
    p_report.add_argument(
        "--all",
        action="store_true",
        help="every completed study, not only the latest of each",
    )
    p_report.add_argument(
        "--show",
        choices=("brief", "full", "table", "tsv", "none"),
        default="brief",
        help="what to print (all of it is written to files either way)",
    )
    p_report.add_argument(
        "--fab",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="what fabrication gave, kept in fabrication.yaml: e.g. "
        "qubit_1=8.1kOhm, qubit_2=12.5GHz or 14nH; NAME= removes one "
        "(repeatable)",
    )
    p_add = sub.add_parser(
        "add", help="queue one study (or one per --values file, in one go)"
    )
    p_add.add_argument("task")
    p_add.add_argument(
        "--values",
        nargs="+",
        default=None,
        metavar="FILE",
        help="a JSON file of the study's own design values; with several, "
        "one study per file (the chip is built once)",
    )
    p_add.add_argument(
        "--analysis",
        default=None,
        metavar="FILE",
        help="a YAML file of the study's analysis: function: module:name, args:",
    )
    p_add.add_argument(
        "--simulation-only",
        action="store_true",
        help="every opt target switched off: nothing is judged or written back",
    )
    p_add.add_argument(
        "--settings",
        default="{}",
        help="JSON settings, or @FILE to read them from a file (PowerShell "
        "strips the quotes of JSON on the command line)",
    )
    p_add.add_argument("--campaign", default="", help="queue it in this campaign")
    p_add.add_argument(
        "--needs",
        action="append",
        default=[],
        metavar="ID",
        help="a study that must have run successfully first (repeatable); "
        "until then the studies after it move up",
    )
    p_sequence = sub.add_parser("sequence", help="queue every study of one")
    p_sequence.add_argument("sequence")
    p_sequence.add_argument(
        "--needs",
        action="append",
        default=[],
        metavar="ID",
        help="a study (or loop) queued before that every study of it waits "
        "for: another sequence's, say (repeatable)",
    )
    p_sequence.add_argument(
        "--campaign", default=None, help="queue them in this campaign"
    )
    for p in (p_add, p_sequence):
        p.add_argument(
            "--by",
            default=_AGENT,
            help="who queues it, as the GUI shows it (default: "
            "$QDO_ORCHESTRATOR_AGENT or 'the command line')",
        )
        p.add_argument("--why", default="", help="why it is queued")
    p_decide = sub.add_parser(
        "decide",
        help="continue or restart a study sequence held for a code change",
    )
    p_decide.add_argument("sequence", nargs="?", default="")
    p_decide.add_argument("choice", nargs="?", choices=[CONTINUE, RESTART])
    p_pre = sub.add_parser(
        "prefigures",
        help="draw queued studies' pre-figures now and keep them (the GUI "
        "starts this when a study is queued)",
    )
    p_pre.add_argument("ids", nargs="+")
    p_loop = sub.add_parser(
        "loop",
        help="list loops, show one, or press one of its buttons "
        "(stop-after-round, resume, more, apply-step) or edit it",
    )
    p_loop.add_argument("loop", nargs="?", default="", help="the loop (L03)")
    p_loop.add_argument(
        "action",
        nargs="?",
        default="",
        choices=[
            "",
            "show",
            "stop-after-round",
            "resume",
            "more",
            "apply-step",
            "edit",
        ],
    )
    p_loop.add_argument(
        "--from",
        dest="source",
        default=None,
        help="edit: a YAML file of the changes (until, set, max_rounds, ...)",
    )
    p_wait = sub.add_parser(
        "wait", help="wait until studies have run; print where their results are"
    )
    p_wait.add_argument("ids", nargs="+")
    p_wait.add_argument(
        "--timeout", type=float, default=None, help="give up after S seconds (exit 3)"
    )
    p_wait.add_argument("--every", type=float, default=5.0, help=argparse.SUPPRESS)
    p_camp = sub.add_parser(
        "campaign",
        help="list, make or promote campaigns, set store values, or set a "
        "campaign's parameter targets",
    )
    p_camp.add_argument("action", choices=["list", "new", "promote", "set", "target"])
    p_camp.add_argument(
        "key",
        nargs="?",
        default="",
        help="the campaign (set: leave it out for the project's store)",
    )
    p_camp.add_argument(
        "names",
        nargs="*",
        help="promote: only these values; set: NAME=VALUE (repeatable), "
        "e.g. design_var_length_resonator_RF1=8245.95um; target: "
        "NAME=NUMBER in the project's unit (resonator_1_freq=6.5e9), "
        "NAME= to go back to the project's, none to list them",
    )
    p_camp.add_argument(
        "--by",
        default=_AGENT,
        help="who sets the values, as the record shows it",
    )
    p_camp.add_argument(
        "--why",
        default="",
        help="set, target: why (required: it goes in the record)",
    )
    p_camp.add_argument("--question", default="", help="what the campaign answers")
    p_camp.add_argument(
        "--shared",
        action="store_true",
        help="no own copy of the store: use the parent's (or the project's)",
    )
    sub.add_parser("check", help="rebuild every queued study; no solve")
    sub.add_parser(
        "check-templates",
        help="fill in every template and check it (nothing is queued)",
    )
    p_run = sub.add_parser("run", help="run the queue")
    p_run.add_argument(
        "--yes", action="store_true", help="confirm: this solves for real"
    )
    p_run.add_argument(
        "--keep",
        action="store_true",
        help="when the queue is empty, wait for more instead of finishing "
        "(stop ends it)",
    )
    p_run.add_argument(
        "--notify",
        action="store_true",
        help="a desktop notification for each failed study and when the "
        "runner ends (Windows)",
    )
    p_stop = sub.add_parser("stop", help="stop once the current study is done")
    p_stop.add_argument(
        "--now",
        action="store_true",
        help="end the study being solved (its worker; Ansys is left alone) "
        "and stop; the study is marked interrupted, to requeue",
    )
    p_remove = sub.add_parser(
        "remove", help="take a queued or held study out (kept in out/removed/)"
    )
    p_remove.add_argument("id")
    p_prune = sub.add_parser(
        "prune",
        help="move old completed studies to out/archive/ (nothing is "
        "deleted; the latest of each study stays)",
    )
    p_prune.add_argument("--older-than", type=float, required=True, metavar="DAYS")
    p_prune.add_argument("--yes", action="store_true", help="move them (else list)")
    p_export = sub.add_parser(
        "export", help="a completed study's points or iterations as CSV"
    )
    p_export.add_argument("study", help="a completed folder or a study id")
    p_export.add_argument(
        "--to", default=None, help="the CSV file (else in the study's folder)"
    )
    p_code = sub.add_parser(
        "code",
        help="what changed in the project's code since a completed study ran, "
        "and where the copy it ran with is",
    )
    p_code.add_argument("study", help="a completed folder or a study id")
    p_code.add_argument(
        "--against",
        default=None,
        metavar="STUDY",
        help="compare with the code of this completed study, not today's",
    )
    p_reanalyse = sub.add_parser(
        "reanalyse",
        help="run a completed study's analysis again, without solving",
    )
    p_reanalyse.add_argument("study", help="a completed folder or a study id")
    p_reanalyse.add_argument(
        "--analysis",
        default=None,
        metavar="FILE",
        help="another analysis (a YAML file) for this time",
    )
    p_re = sub.add_parser("requeue", help="queue a completed study again")
    p_re.add_argument("folder", help="its completed folder, or its id (its latest run)")
    p_add.add_argument(
        "--hold", action="store_true", help="make it on hold, not in the queue"
    )
    p_park = sub.add_parser("park", help="put a queued study on hold")
    p_park.add_argument("id")
    p_unpark = sub.add_parser("unpark", help="move a study on hold to the queue")
    p_unpark.add_argument("id")
    p_move = sub.add_parser("move", help="move a queued study up or down the queue")
    p_move.add_argument("id")
    where = p_move.add_mutually_exclusive_group(required=True)
    where.add_argument("--first", action="store_true", help="run it next")
    where.add_argument("--last", action="store_true", help="run it last")
    where.add_argument("--to", type=int, help="to this place (1 = first)")
    where.add_argument("--before", help="just before this queued study")
    where.add_argument("--after", help="just after this queued study")
    p_write = sub.add_parser("write", help="replace one file of a queued or held study")
    p_write.add_argument("id")
    p_write.add_argument("file", help="e.g. job.yaml, ministudy.yaml")
    p_write.add_argument("--from", dest="source", help="read it here (else stdin)")
    p_write.add_argument(
        "--by",
        default=_AGENT,
        help="who is editing, as the GUI shows it (default: "
        "$QDO_ORCHESTRATOR_AGENT or 'the command line')",
    )
    args = parser.parse_args(args_in)

    try:
        # A runner keeps each project in a worker process, so that a
        # change to its code is really loaded (a new worker) before the
        # next study -- in-process, the adapter cannot be imported anew.
        workspace = open_workspace(
            [args.project, *args.more],
            isolate=True if args.command == "run" else None,
        )
    except (BackendError, WorkerError, QueueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    try:
        return _command(args, workspace)
    finally:
        workspace.close()


def _command(args, workspace: Workspace) -> int:
    first = next(iter(workspace.projects.values()))
    words = first.words
    state_dir = workspace.state_dir
    try:
        if args.command == "list":
            return _list(workspace)
        if args.command == "report":
            return _report(args, workspace)
        if args.command == "add":
            return _add(args, workspace)
        if args.command == "reanalyse":
            return _reanalyse(args, workspace)
        if args.command == "remove":
            project, job_id = workspace.locate(args.id)
            queue = project.queue
            if not queue.folder(job_id).is_dir():
                project, job_id = _locate_held(workspace, args.id)
                queue = project.hold
            try:
                with lease_guard():  # no one starts editing it meanwhile
                    check_free(queue.folder(job_id), "")
                    queue.remove(job_id)
            except LeaseHeld as exc:
                print(f"{args.id} is {exc}; not removed", file=sys.stderr)
                return 1
            print(f"removed {args.id} (kept in out/removed/)")
            return 0
        if args.command == "prune":
            return _prune(args, workspace)
        if args.command == "export":
            return _export(args, workspace)
        if args.command == "code":
            return _code(args, workspace)
        if args.command == "sequence":
            if Path(args.sequence).is_file():
                if not workspace.single:
                    print(
                        "a study sequence file needs one project; name it by "
                        "<project>/<key> instead",
                        file=sys.stderr,
                    )
                    return 2
                project = first
                spec = load_sequence(Path(args.sequence), words)
            else:
                project, key = workspace.locate_task(args.sequence)
                found = project.backend.catalog().sequence(key)
                if found is None:
                    raise QueueError(f"no {words.sequence} {key!r}")
                spec = found
            if args.campaign is not None:
                spec = replace(spec, campaign=args.campaign)
            if spec.loop:
                loop_id = project.add_loop(
                    spec,
                    added_by=args.by,
                    why=args.why,
                    workspace=workspace,
                    needs=_needs(args.needs, project, workspace),
                )
                print(f"started loop {loop_id}: {spec.label}")
                return 0
            ids = workspace.added(
                project,
                project.add_sequence(
                    spec,
                    added_by=args.by,
                    why=args.why,
                    needs=_needs(args.needs, project, workspace),
                ),
            )
            print(f"queued {len(ids)} {words.task}(s): {', '.join(ids)}")
            return 0
        if args.command == "campaign":
            return _campaign(args, workspace)
        if args.command == "check-templates":
            bad = 0
            for name, project in workspace.projects.items():
                summaries: dict[str, list[str]] = {}
                checked = project.check_templates(summaries=summaries)
                for key, problems in checked.items():
                    shown = workspace.key(name, key)
                    if problems:
                        bad += 1
                        print(f"{shown}:")
                        for problem in problems:
                            print(f"  - {problem}")
                    else:
                        print(f"{shown}: ok")
                    for line in summaries.get(key) or []:
                        print(f"    {line}")
            print("every template checks out" if not bad else f"{bad} do not")
            return 2 if bad else 0
        if args.command == "check":
            blocked = {k: v for k, v in check_queue(workspace).items() if v}
            for job_id, problems in blocked.items():
                print(f"{job_id}:")
                for problem in problems:
                    print(f"  - {problem}")
            print(
                "all queued studies can run"
                if not blocked
                else f"{len(blocked)} cannot run"
            )
            return 2 if blocked else 0
        if args.command == "run":
            if not args.yes:
                print("run solves for real; add --yes", file=sys.stderr)
                return 1
            configure_console_logging()
            final = Runner(workspace, keep=args.keep, notify=args.notify).run()
            print(
                f"runner {final.status}"
                + (f": {final.message}" if final.message else "")
            )
            failed = list(final.failed)
            if failed:
                # on_failure: continue ran on past them; still a failure.
                print(f"{len(failed)} failed: " + ", ".join(failed))
            ended_well = (st.FINISHED, st.STOPPED)
            return 0 if final.status in ended_well and not failed else 1
        if args.command == "stop":
            runner = st.RunnerState.load(state_dir)
            if not runner.alive(state_dir):
                print(
                    "no runner of these projects is going"
                    + (
                        "; a runner of another set of projects is: stop it "
                        "where it was started"
                        if st.lock_held(user_home())
                        else ""
                    )
                )
                return 1
            if args.now:
                st.request_stop_now(state_dir)
                print(
                    f"stop now requested: {runner.current or 'the study'} is "
                    "ended (Ansys is left alone) and marked interrupted"
                )
                return 0
            st.request_stop(state_dir)
            print(f"stop requested; {runner.current or 'the study'} " f"finishes first")
            return 0
        if args.command == "park":
            project, job_id = workspace.locate(args.id)
            project.park(job_id, holder="")  # refused while someone edits it
            print(f"{args.id}: on hold")
            return 0
        if args.command == "write":
            return _write(args, workspace)
        if args.command == "wait":
            return _wait(args, workspace)
        if args.command == "decide":
            return _decide(args, workspace)
        if args.command == "loop":
            return _loop(args, workspace)
        if args.command == "prefigures":
            return _prefigures(args, workspace)
        if args.command == "move":
            order = workspace.move(
                args.id,
                to=1 if args.first else (10**9 if args.last else args.to),
                before=args.before,
                after=args.after,
            )
            moved = workspace.queued_key(args.id, order)
            print(f"{moved} is now {order.index(moved) + 1} of {len(order)}")
            return 0
        if args.command == "unpark":
            project, job_id = _locate_held(workspace, args.id)
            project.unpark(job_id, holder="")
            print(f"queued {workspace.added(project, [job_id])[0]}")
            return 0
        project, path = _completed(workspace, args.folder)
        new_id = project.queue.requeue(path, words)
        print(f"queued {workspace.added(project, [new_id])[0]}")
        return 0
    except (SequenceError, json.JSONDecodeError, _BadFile) as exc:
        # Before QueueError: settings that do not read are both.
        print(str(exc), file=sys.stderr)
        return 2
    except (QueueError, RunRefused) as exc:
        print(str(exc), file=sys.stderr)
        return 1


class _BadFile(Exception):
    """A file given on the command line that does not read."""


class _BadSettings(QueueError, _BadFile):
    """``--settings`` that is not a JSON mapping: invalid input (exit 2)."""


def _read(path: str) -> str:
    """A file given on the command line, as text: UTF-8, or as PowerShell
    writes it (with a byte order mark; ``>``: UTF-16).

    Raises:
        _BadFile: When it cannot be read.
    """
    try:
        raw = Path(path).read_bytes()
        wide = raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE))
        text = raw.decode("utf-16" if wide else "utf-8-sig")
        return text.replace("\r\n", "\n")
    except (OSError, UnicodeDecodeError) as exc:
        raise _BadFile(f"{path} cannot be read: {exc}") from exc


def _read_yaml(path: str) -> Any:
    """A YAML file given on the command line.

    Raises:
        _BadFile: When it cannot be read, or is not YAML.
    """
    try:
        return yaml.safe_load(_read(path))
    except yaml.YAMLError as exc:
        raise _BadFile(f"{path} is not YAML: {exc}") from exc


def _add(args, workspace: Workspace) -> int:
    """Queue one study, or one per ``--values`` file; the ids are printed
    last, after whatever building the chip printed."""
    project, task = workspace.locate_task(args.task)
    texts: list[str | None] = []
    for path in args.values or []:
        given = _read(path)
        try:
            data = json.loads(given)
        except json.JSONDecodeError as exc:
            raise _BadFile(f"{path} is not JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise QueueError(f"{path}: not a JSON mapping of design values")
        texts.append(given)
    settings = _json_arg(args.settings)
    analysis = _analysis_file(args.analysis)
    ids = []
    for text in texts or [None]:
        ids.append(
            project.add(
                task,
                settings,
                campaign=args.campaign,
                hold=args.hold,
                needs=_needs(args.needs, project, workspace),
                added_by=args.by,
                why=args.why,
                values=text,
                simulation_only=args.simulation_only,
                analysis=analysis,
            )
        )
    if args.hold:
        name = workspace.name_of(project)
        print("on hold: " + ", ".join(workspace.key(name, i) for i in ids))
    else:
        print("queued " + ", ".join(workspace.added(project, ids)))
    return 0


def _size(path: Path) -> int:
    return sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file())


def _prune(args, workspace: Workspace) -> int:
    """List (or, with --yes, archive) the old completed runs."""
    total, moved = 0, 0
    for name, project in workspace.projects.items():
        runs = project.prunable(args.older_than)
        sizes = {run: _size(run) for run in runs}
        for run in runs:
            print(f"  {workspace.key(name, run.name)}  {sizes[run] / 1e6:.1f} MB")
        total += sum(sizes.values())
        if args.yes and runs:
            where, left = project.archive(runs)
            moved += len(runs) - len(left)
            print(f"moved {len(runs) - len(left)} to {where}")
            for line in left:
                print(f"  not moved (held open): {line}")
    if not args.yes:
        print(f"{total / 1e6:.1f} MB in all; add --yes to move them to out/archive/")
    elif not moved:
        print("nothing to archive")
    return 0


def _completed(workspace: Workspace, study: str) -> tuple:
    """The project and the folder of a completed study, given by its
    folder's name or its id (its latest run)."""
    if "/" in study or workspace.single:
        project, name = workspace.locate(study)
    else:
        holders = [
            p
            for p in workspace.projects.values()
            if (p.queue.completed_dir / study).is_dir() or p.runs_of(study)
        ]
        if len(holders) > 1:
            raise QueueError(f"{study!r}: name the project as <project>/{study}")
        if not holders:
            raise QueueError(f"{study}: no such completed study")
        project, name = holders[0], study
    path = project.queue.completed_dir / name
    if not path.is_dir():
        runs = project.runs_of(name)
        if not runs:
            raise QueueError(f"{study}: no such completed study")
        path = runs[-1]
    return project, path


def _export(args, workspace: Workspace) -> int:
    """A completed study's points (a sweep) or iterations as CSV."""
    import csv

    from .analysis import ITERATIONS_FILE
    from .sweep import POINTS_FILE

    _, path = _completed(workspace, args.study)
    if st.result_of(path).get("status") in ("", st.RUNNING, st.COMMITTING):
        raise QueueError(f"{path.name} has not finished")
    source = (
        path / POINTS_FILE if (path / POINTS_FILE).exists() else path / ITERATIONS_FILE
    )
    if not source.exists():
        raise QueueError(f"{path.name} has no points or iterations to export")
    records = json.loads(source.read_text("utf-8"))
    if not isinstance(records, list):
        raise QueueError(f"{source} is not a list of records")
    rows = []
    for n, record in enumerate(records, 1):
        row = {
            "point" if source.name == POINTS_FILE else "iteration": record.get(
                "point", record.get("iteration", n)
            )
        }
        row.update({f"value:{k}": v for k, v in (record.get("values") or {}).items()})
        if source.name == ITERATIONS_FILE:
            row.update(
                {
                    f"var:{k}": v
                    for k, v in (record.get("design_variables") or {}).items()
                }
            )
        row["status"] = record.get("status", "done")
        for name, value in (record.get("parameters") or {}).items():
            # A parameter never overwrites a column of the record's own.
            row[name if name not in row else f"param:{name}"] = value
        rows.append(row)
    columns: list[str] = []
    for row in rows:
        columns += [k for k in row if k not in columns]
    target = Path(args.to) if args.to else path / f"{path.name}.csv"
    try:
        with open(target, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
    except OSError as exc:
        raise _BadFile(f"{target} cannot be written: {exc}") from exc
    print(f"wrote {len(rows)} rows to {target}")
    return 0


def _code(args, workspace: Workspace) -> int:
    """The code a completed study ran with, against today's or another's."""
    project, path = _completed(workspace, args.study)
    result = st.result_of(path)
    version = str(result.get("code") or "")
    print(f"{path.name} ran with code {version or '(not recorded)'}")
    if kc.of_study(path) is not None:
        print(f"  kept in {(path / kc.CODE_DIR).resolve()}")
    table = kc.table_of(project)
    if table is not None:
        print(f"  every change of the code: {table.resolve()}")
    if result.get("versions"):
        print(f"  {kc.versions_text(result['versions'])}")
    other = None
    if args.against:
        theirs, folder = _completed(workspace, args.against)
        if theirs is not project:
            raise QueueError("they are studies of two projects")
        other = str(st.result_of(folder).get("code") or "")
        print(f"against {folder.name}: code {other or '(not recorded)'}")
    found = kc.changes(project, version, other)
    print(kc.summary(found))
    for change in found or []:
        note = " (comments or layout only)" if change.text_only else ""
        _print_utf8(f"\n--- {change.file}: {change.what}{note}\n{change.diff}\n")
    return 0


def _analysis_file(path: str | None) -> dict | None:
    """An analysis from its YAML file (``function:``, ``args:``)."""
    if not path:
        return None
    data = _read_yaml(path)
    if not isinstance(data, dict):
        raise QueueError(f"{path}: not a mapping of function and args")
    return data.get("analysis", data)


def _reanalyse(args, workspace: Workspace) -> int:
    """Run a completed study's analysis again and print the outcome."""
    project, path = _completed(workspace, args.study)
    analysed = project.reanalyse(path, _analysis_file(args.analysis))
    print(f"{path.name}: {'ok' if analysed.get('ok') else 'failed'}")
    if analysed.get("message"):
        print(f"  {analysed['message']}")
    for out, item in sorted((analysed.get("values") or {}).items()):
        error = item.get("error")
        print(
            f"  {out} = {item.get('value')}"
            + (f" ± {error:.4g}" if isinstance(error, (int, float)) else "")
            + (f" {item['unit']}" if item.get("unit") else "")
        )
    return 0 if analysed.get("ok") else 1


def _list(workspace: Workspace) -> int:
    keys = workspace.ids()
    print(f"queue ({len(keys)}):")
    for n, key in enumerate(keys, 1):
        project, job_id = workspace.locate(key)
        problems = project.problems(job_id)
        flag = f"  !! {problems[0]}" if problems else ""
        print(f"  {n:2d}. {key}{flag}")
    held = [
        workspace.key(name, i)
        for name, project in workspace.projects.items()
        for i in project.hold.ids()
    ]
    print(f"on hold ({len(held)}):")
    for key in held:
        print(f"      {key}")
    print("completed (latest 10):")
    for project, path in workspace.completed(10):
        result = st.result_of(path)
        name = workspace.key(workspace.name_of(project), path.name)
        print(
            f"  {result.get('status', '?'):8s} {name}  " f"{result.get('message', '')}"
        )
    out = workspace.state_dir
    runner = st.RunnerState.load(out)
    print(
        f"runner: {runner.status}"
        f"{' (alive)' if runner.alive(out) else ''} {runner.message}"
    )
    return 0


def _campaign(args, workspace: Workspace) -> int:
    if not workspace.single:
        print("campaign commands take one project", file=sys.stderr)
        return 2
    project = next(iter(workspace.projects.values()))
    if args.action == "list":
        found = project.campaigns()
        if not found:
            print("no campaigns (make one: campaign new <key>)")
        for item in found:
            print(
                f"{'  ' * item.depth}{item.key}  {item.title}  "
                f"(store: {_shown(project, project.campaign_store(item.key))})"
            )
        return 0
    if args.action == "set":
        return _set_values(args, project)
    if not args.key:
        print(f"campaign {args.action} needs a campaign key", file=sys.stderr)
        return 2
    if args.action == "target":
        return _set_targets(args, project)
    if args.action == "new":
        folder = project.new_campaign(args.key, args.question, not args.shared)
        print(f"made {folder}; say in its README.md what it is for")
        return 0
    changed = project.promote(args.key, args.names or None)
    parent = args.key.replace("\\", "/").strip("/").rpartition("/")[0]
    where = _shown(project, project.campaign_store(parent))
    if not changed:
        print(f"nothing to promote: {where} has the same values")
    else:
        print(f"promoted to {where}: " + ", ".join(sorted(changed)))
    return 0


def _set_values(args, project) -> int:
    """``campaign set [<key>] NAME=VALUE ... --why``: write values worked
    out outside a study, with a record."""
    pairs = list(args.names)
    key = args.key
    if "=" in key:  # no campaign: the project's store
        pairs.insert(0, key)
        key = ""
    if not pairs:
        print("campaign set needs NAME=VALUE", file=sys.stderr)
        return 2
    if not args.why.strip():
        print("campaign set needs --why: it goes in the record", file=sys.stderr)
        return 2
    values = {}
    for pair in pairs:
        name, sep, value = pair.partition("=")
        if not sep or not name.strip():
            print(f"{pair!r} is not NAME=VALUE", file=sys.stderr)
            return 2
        values[name.strip()] = value.strip()
    changed = project.set_values(key, values, why=args.why, by=args.by)
    where = _shown(project, project.campaign_store(key)) if key else "the project's"
    if not changed:
        print(f"nothing changed: {where} store has these values")
    else:
        print(
            f"set in {where} store: "
            + ", ".join(f"{k}={v}" for k, v in sorted(changed.items()))
        )
    return 0


def _set_targets(args, project) -> int:
    """``campaign target <key> [NAME=NUMBER ...] --why``: the parameter
    targets a campaign's studies run against in place of the project's;
    without a pair, the ones it has."""
    if not args.names:
        found = project.campaign_targets(args.key)
        if not found:
            print(f"campaign {args.key} sets no parameter targets: the project's")
        for name, item in found.items():
            print(
                f"{name} = {item['value']:g}  (set by campaign "
                f"{item['campaign']}; the project's: {item['project']!r})"
            )
        return 0
    if not args.why.strip():
        print("campaign target needs --why: it goes in the record", file=sys.stderr)
        return 2
    values = {}
    for pair in args.names:
        name, sep, value = pair.partition("=")
        if not sep or not name.strip():
            print(f"{pair!r} is not NAME=NUMBER", file=sys.stderr)
            return 2
        values[name.strip()] = value.strip()
    changed = project.set_targets(args.key, values, why=args.why, by=args.by)
    if not changed:
        print(f"nothing changed: campaign {args.key} has these targets")
        return 0
    for name, value in sorted(changed.items()):
        print(
            f"campaign {args.key}: {name} "
            + ("back to the project's" if value is None else f"= {value:g}")
        )
    print(
        "studies of the campaign that start from now on run against them; "
        "a completed study keeps what it ran with"
    )
    return 0


def _shown(project, path: Path | None) -> str:
    """A store's path, relative to the project where it can be."""
    if path is None:
        return "the project's"
    try:
        return Path(path).resolve().relative_to(project.root.resolve()).as_posix()
    except ValueError:
        return str(path)


def _report(args, workspace: Workspace) -> int:
    """``report``: the chosen runs, written to ``out/reports/<now>/``;
    one of them printed."""
    from . import report as rp

    first = next(iter(workspace.projects.values()))
    fabrication = rp.load_fabrication(first)
    if args.fab:
        for item in args.fab:
            name, sep, value = item.partition("=")
            if not sep or not name.strip():
                print(f"--fab {item!r}: give NAME=VALUE", file=sys.stderr)
                return 2
            fabrication[name.strip()] = value.strip()
        try:
            rp.save_fabrication(first, fabrication)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 1
    runs = rp.completed_runs(workspace)
    try:
        if args.studies:
            keys = rp.resolve(workspace, args.studies)
        elif args.all:
            keys = [r["key"] for r in runs]
        else:
            keys = rp.default_selection(runs)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if not keys:
        print("no completed studies to report on", file=sys.stderr)
        return 1
    chosen = rp.collect(workspace, keys)
    made = rp.table(
        chosen, {n: rp.load_fabrication(p) for n, p in workspace.projects.items()}
    )
    folder = rp.write(first, chosen, made)
    if args.show == "brief":
        shown = rp.brief(chosen, made)
    elif args.show == "full":
        shown = rp.full(chosen, made)
    elif args.show == "none":
        shown = ""
    elif not made:
        shown = "no table for these studies\n"
    elif args.show == "table":
        shown = rp.markdown_table(made["columns"], made["rows"]) + "\n"
    else:
        shown = rp.tsv_table(made["columns"], made["rows"]) + "\n"
    _print_utf8(shown)
    print(f"written to {folder}", file=sys.stderr)
    return 0


def _print_utf8(text: str) -> None:
    """Print text with Greek letters and arrows on any console."""
    stream = sys.stdout
    try:
        stream.write(text)
    except UnicodeEncodeError:
        stream.buffer.write(text.encode("utf-8"))  # type: ignore[union-attr]
        stream.flush()


def _needs(needs: list[str] | None, project, workspace: Workspace) -> list[str]:
    """``--needs`` as a study of ``project`` takes them: ids as ``add``
    and ``list`` print them have the project's name before them when
    several are open.

    Raises:
        QueueError: For another project's study: none waits for those.
    """
    out = []
    for need in needs or []:
        name, _, local = need.rpartition("/")
        if name and name != workspace.name_of(project):
            raise QueueError(
                f"--needs {need}: a study waits only for studies of its own "
                f"project ({workspace.name_of(project)})"
            )
        out.append(local)
    return out


def _stdin() -> str:
    """Standard input, read as UTF-8 whatever the console's encoding."""
    raw = getattr(sys.stdin, "buffer", None)
    if raw is None:
        return sys.stdin.read()
    try:
        return raw.read().decode("utf-8-sig").replace("\r\n", "\n")
    except UnicodeDecodeError as exc:
        raise QueueError("standard input is not UTF-8 text; nothing written") from exc


def _write(args, workspace: Workspace) -> int:
    """Replace one file of a queued or held study under a lease, then
    say whether the study can still run."""
    try:
        project, job_id = workspace.locate(args.id)
        queue = project.queue
        if not queue.folder(job_id).is_dir():
            raise QueueError(f"{args.id} is not queued")
    except QueueError:
        project, job_id = _locate_held(workspace, args.id)
        queue = project.hold
    folder = queue.folder(job_id)
    if not folder.is_dir():
        raise QueueError(f"{args.id} is not queued or on hold")
    text = _read(args.source) if args.source else _stdin()
    # This command's own: two agents with the same name keep each other
    # out too.
    holder = f"{args.by}#{os.getpid()}"
    try:
        take_lease(folder, args.by, seconds=60.0, holder=holder)
    except LeaseHeld as exc:
        print(f"{args.id} is {exc}; nothing written", file=sys.stderr)
        return 1
    except st.LockHeld as exc:
        raise QueueError(f"busy a moment ({exc}); nothing written, try again") from exc
    except FileNotFoundError as exc:
        raise QueueError(f"{args.id} moved meanwhile; nothing written") from exc
    try:
        queue.write_file(job_id, args.file, text)
    finally:
        release_lease(folder, holder)
    problems = project.problems(job_id, folder=folder)
    print(f"wrote {args.file} of {args.id}")
    if problems:
        print("cannot run yet:")
        for problem in problems:
            print(f"  - {problem}")
        return 2
    return 0


def _prefigures(args, workspace: Workspace) -> int:
    """Draw queued studies' pre-figures and keep them in their folders."""
    from . import prefigures as pf

    failed = 0
    for key in args.ids:
        try:
            project, local = workspace.locate(key)
            folder = project.queue.folder(local)
            if not folder.is_dir():
                folder = project.hold.folder(local)
            if not folder.is_dir():
                print(f"{key}: not queued any more")
                continue
            if getattr(project.backend, "preview", None) is None:
                print(f"{key}: this backend draws no pre-figures")
                continue
            campaign = load_job_from(folder, project.words).campaign or None
            if pf.load(project, folder, campaign) is not None:
                print(f"{key}: already drawn")
                continue
            pictures = pf.make(project, folder, campaign)
            print(f"{key}: {len(pictures)} picture(s) drawn")
        except Exception as exc:  # noqa: BLE001 -- the next one still draws
            failed += 1
            print(f"{key}: cannot draw it: {type(exc).__name__}: {exc}")
    return 1 if failed else 0


def _loop(args, workspace: Workspace) -> int:
    """List loops, show one, press a button or edit it."""
    from . import loop as lp

    if not args.loop:
        found = False
        for name, project in workspace.projects.items():
            for state in lp.all_loops(project):
                found = True
                prefix = "" if workspace.single else f"{name}/"
                print(
                    prefix
                    + lp.summary(state)
                    + (f" -- {state['message']}" if state.get("message") else "")
                )
        if not found:
            print("no loops")
        return 0
    project, loop_id = workspace.locate(args.loop)
    try:
        if args.action in ("", "show"):
            state = lp.load(project, loop_id)
            print(lp.summary(state))
            if state.get("message"):
                print(f"  {state['message']}")
            for one in state.get("history") or []:
                line = f"  round {one['round']}: {lp.shown(one.get('verdict', '...'))}"
                judged = one.get("until") or {}
                if judged.get("deviation") is not None:
                    line += f" ({lp._line(judged)})"
                step = (one.get("step") or {}).get("values")
                if step:
                    line += f"; step {lp._values_text(step)}"
                print(line)
            if state.get("current"):
                print(f"  current study: {state['current']}")
            return 0
        if args.action == "edit":
            if not args.source:
                print("edit takes --from <changes.yaml>", file=sys.stderr)
                return 2
            changes = _read_yaml(args.source) or {}
            if not isinstance(changes, dict):
                raise _BadFile(f"{args.source}: not a mapping of what to change")
            print(lp.edit(project, loop_id, changes))
            return 0
        print(lp.act(project, loop_id, args.action, workspace))
        return 0
    except lp.LoopError as exc:
        print(str(exc), file=sys.stderr)
        return 1


def _decide(args, workspace: Workspace) -> int:
    """List the sequences held for a code change, or decide one."""
    held = {
        workspace.key(name, sequence): (project, sequence, ids)
        for name, project in workspace.projects.items()
        for sequence, ids in waiting(project).items()
    }
    if not args.sequence:
        if not held:
            print("no study sequence waits for a decision")
        for key, (_, _, ids) in held.items():
            print(f"{key}: the code changed since it began; {len(ids)} to run")
        return 0
    if not args.choice:
        print(f"say {CONTINUE} or {RESTART}", file=sys.stderr)
        return 2
    found = [v for k, v in held.items() if args.sequence in (k, v[1])]
    if len(found) != 1:
        print(
            (
                f"{args.sequence} does not wait for a decision"
                if not found
                else f"{args.sequence} is ambiguous: name it <project>/{args.sequence}"
            ),
            file=sys.stderr,
        )
        return 1
    project, sequence, _ = found[0]
    made = decide(project, sequence, args.choice, workspace)
    if made:
        keys = workspace.added(project, made)
        print(
            f"restarted {sequence} as {project.job(made[0]).sequence.get('id')}: "
            f"{', '.join(keys)}; the rest of {sequence} is on hold"
        )
        left = not_repointed(project, sequence)
        if left:
            print(
                f"still waiting for {sequence}'s studies (they were being "
                f"edited): {', '.join(left)}; change their needs to the new ones"
            )
    else:
        print(went_on(project, sequence))
    return 0


def guide_text() -> str:
    """The agent guide that ships with the package (``AGENT_GUIDE.md``)."""
    return (Path(__file__).resolve().parent.parent / "AGENT_GUIDE.md").read_text(
        encoding="utf-8"
    )


def _wait(args, workspace: Workspace) -> int:
    """Wait until each study has run -- neither it nor a requeued copy
    is queued any more -- and print its latest run as it lands."""
    try:
        pending = {key: _locate_any(workspace, key) for key in args.ids}
    except QueueError as exc:  # an id nobody has: not a study that failed
        print(str(exc), file=sys.stderr)
        return 2
    deadline = None if args.timeout is None else time.monotonic() + args.timeout
    worst = 0
    said_runner = False
    first = True
    while pending:
        for key, (project, local) in list(pending.items()):
            where = project.pending_state(local)
            if where in ("queued", "running"):
                continue
            del pending[key]
            if where == "hold":
                print(f"{key}: on hold; nothing runs it until it is queued", flush=True)
                worst = max(worst, 1)
                continue
            runs = project.runs_of(local)
            if not runs:
                print(f"{key}: not queued, on hold or completed", flush=True)
                worst = 2
                continue
            if not _print_run(workspace, project, runs[-1]):
                worst = max(worst, 1)
        if not pending:
            break
        if first:
            print("waiting for " + ", ".join(pending), flush=True)
            first = False
        state = workspace.state_dir
        if (
            not said_runner
            and not st.RunnerState.load(state).alive(state)
            and not st.lock_held(user_home())
        ):
            print("(no runner is going: waiting for one to start)", flush=True)
            said_runner = True
        if deadline is not None and time.monotonic() >= deadline:
            states = {
                key: project.pending_state(local)
                for key, (project, local) in pending.items()
            }
            parts = [
                f"still {where}: {', '.join(k for k, w in states.items() if w == where)}"
                for where in ("running", "queued")
                if where in states.values()
            ]
            print("timed out; " + "; ".join(parts), flush=True)
            return 3
        time.sleep(args.every)
    return worst


def _print_run(workspace: Workspace, project, folder: Path) -> bool:
    """Print one run's result and where it is; whether it succeeded."""
    result = st.result_of(folder)
    status = result.get("status", "?")
    print(f"{status} {workspace.key(workspace.name_of(project), folder.name)}")
    print(f"  folder: {folder.resolve()}")
    for label, key in (
        ("message", "message"),
        ("outputs", "outputs"),
        ("wrote back", "committed"),
        ("checks", "checks"),
        ("files", "files"),
    ):
        value = result.get(key)
        if key == "files" and value:
            # Under the folder just printed: their names say enough.
            value = [_under(folder, f) for f in value]
        if value:
            shown = value if isinstance(value, str) else json.dumps(value)
            print(f"  {label}: {shown}")
    sys.stdout.flush()
    return status == st.DONE


def _under(folder: Path, file: str) -> str:
    """A file's path relative to ``folder`` when it is inside it."""
    try:
        return Path(file).resolve().relative_to(folder.resolve()).as_posix()
    except ValueError:
        return str(file)


def _locate_any(workspace: Workspace, key: str):
    """The project and id of a study wherever it is (queued, on hold,
    completed); a bare id with several projects open must be in one."""
    if "/" in key or workspace.single:
        return workspace.locate(key)
    found = [
        (project, key)
        for project in workspace.projects.values()
        if project.pending_state(key) or project.runs_of(key)
    ]
    if len(found) != 1:
        raise QueueError(
            f"{key!r}: name the project as <project>/{key}"
            if found
            else f"{key!r} is in none of the open projects"
        )
    return found[0]


def _locate_held(workspace: Workspace, key: str):
    """The project and id of a study on hold (``<project>/<id>`` with
    several projects open, the bare id when it is unique)."""
    found = [
        (project, i)
        for name, project in workspace.projects.items()
        for i in project.hold.ids()
        if key in (i, workspace.key(name, i), f"{name}/{i}")
    ]
    if len(found) != 1:
        raise QueueError(
            f"{key} is not on hold" if not found else f"{key} is ambiguous"
        )
    return found[0]


def _json_arg(text: str):
    """JSON given inline, or ``@FILE`` to read it from a file."""
    if text.startswith("@"):
        text = _read(text[1:])
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise _BadSettings(
            f"--settings is not JSON ({exc}); in PowerShell write it to a file "
            "and pass --settings @file.json"
        ) from exc
    if not isinstance(data, dict):
        raise _BadSettings(f"--settings is a mapping of settings, not {data!r}")
    return data
