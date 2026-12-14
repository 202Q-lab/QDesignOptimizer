"""Loops: a study sequence repeated until a measured output is on target.

A study sequence file with ``repeat:`` instead of ``studies:``::

    version: 1
    name: Tune RO1-RF1 coupling g
    repeat:
      studies:
      - name: sweep
        study: B1.ro_rf
        settings: {sweep: {L_RF1: "=linspace(r['sweep']['Lc'] - 55*um, r['sweep']['Lc'] + 55*um, 8)"}}
        analysis: {function: qdesignoptimizer.orchestrator.analyses:anticrossing, args: {...}}
      until: {after: sweep, output: RO1_RF1_g}   # judged with RO1_RF1_g's tolerance
      set:                                       # the step, when until is not met
        L_coupl: {value: "=v['L_coupl'] * p['RO1_RF1_g'] / r['sweep']['RO1_RF1_g']", range: [55um, 220um]}
      max_rounds: 3
      step_after_last_round: false
      analysis_retries: 1
      first: {sweep: {settings: {sweep: {L_RF1: [8167um, ...]}}}}   # round 1
      finally: {set: {L_RF1: {value: "=r['sweep']['Lc'] + p['delta'] / r['sweep']['slope']"}}}

Adding it starts a loop ``L03`` (``out/loops/L03/loop.json``): one entry
in the queue that holds its place there and runs one study at a time,
with ids ``L03-<entry>-r<round>a<attempt>`` and ``loop:`` in their
``job.yaml``. Its first study goes where the loop is added (the end of
the queue, like any study); once one of its studies has run, the next
goes to the top, where the loop now is, so the studies below it wait
for it and those above it run first. Two loops queue one after the
other like any two studies.
The runner calls :func:`advance` at its start, after every study and
before it would finish; it is the only writer of a loop's progress. The
GUI's and the command line's buttons (:func:`act`) set flags and fields.

``until``'s entry's output is judged against the parameter target of the
same name with its tolerance: **converged** (within tolerance, its error
too), **unresolved** (within tolerance, its error larger) or not met --
then the **step**: the entries after ``until``'s, then ``set:``, written
to the loop's store (its campaign's), each value clamped to its
``range``. ``v`` in ``set:`` is what ``until``'s run used. Every write
is recorded *pending* before it is made and *applied* after, so a
runner stopped in between re-commits it as recorded, never recomputes
it.
"""

from __future__ import annotations

import json
import logging
import math
import re
from pathlib import Path
from typing import Any

from . import state as st
from .backend import SequenceEntry, SequenceSpec
from .job import parse_completed
from .kept_code import changed_design, find, same_code

log = logging.getLogger("qdesignoptimizer.orchestrator.loop")

LOOPS_DIR = "loops"
LOOP_FILE = "loop.json"

RUNNING = "running"
APPLYING = "applying step"
CONVERGED = "converged"  # in the file; people read "on target" (``shown``)
UNRESOLVED = "unresolved"
MAX_ROUNDS = "max rounds reached"
STOPPED = "stopped"
FAILED = "failed"
#: Statuses of a loop in the queue, whose studies run.
ACTIVE = (RUNNING, APPLYING)
ENDED = (CONVERGED, UNRESOLVED, MAX_ROUNDS, STOPPED, FAILED)

_REPEAT = {
    "studies",
    "until",
    "set",
    "max_rounds",
    "step_after_last_round",
    "analysis_retries",
    "first",
    "finally",
}
#: What Edit may change on a loop that has started (values only).
EDITABLE = {
    "until",
    "set",
    "max_rounds",
    "step_after_last_round",
    "analysis_retries",
    "entries",
}
#: An entry's keys Edit may change.
EDITABLE_ENTRY = {"settings", "analysis"}

_ID = re.compile(r"^L\d{2,}$")


class LoopError(ValueError):
    """A loop cannot do what was asked."""


def is_loop_id(text: str) -> bool:
    """Whether ``text`` names a loop (``L03``)."""
    return bool(_ID.match(str(text or "")))


# -- the spec -------------------------------------------------------------


def entry_raw(entry: SequenceEntry, needs: list[str]) -> dict[str, Any]:
    """A sequence's study as its file's mapping, ``needs`` as given."""
    out: dict[str, Any] = {"name": entry.name, "task": entry.task}
    if entry.settings:
        out["settings"] = dict(entry.settings)
    if entry.checks is not None:
        out["checks"] = list(entry.checks)
    if entry.save is not None:
        out["save"] = entry.save
    if entry.notes:
        out["notes"] = entry.notes
    if needs:
        out["needs"] = list(needs)
    if entry.analysis:
        out["analysis"] = dict(entry.analysis)
    if entry.simulation_only:
        out["simulation_only"] = True
    if entry.parameter_targets:
        out["parameter_targets"] = dict(entry.parameter_targets)
    return out


def repeat_raw(loop: dict) -> dict[str, Any]:
    """A parsed loop (``parse_repeat``'s) as its file's ``repeat:`` block."""
    return {
        "studies": [dict(e) for e in loop["entries"]],
        **{
            k: loop[k] for k in sorted(_REPEAT - {"studies"}) if loop.get(k) is not None
        },
    }


def _set_problems(where: str, block: Any, need_range: bool) -> list[str]:
    if block in (None, {}):
        return []
    if not isinstance(block, dict):
        return [f"{where} must map design variables to {{value, range}}"]
    problems = []
    for name, item in block.items():
        if isinstance(item, str):
            item = {"value": item}
        if not isinstance(item, dict) or "value" not in item:
            problems.append(f"{where}: {name} needs a value")
            continue
        extra = sorted(set(item) - {"value", "range"})
        if extra:
            problems.append(f"{where}: {name}: unknown key(s) {extra}")
        value = item["value"]
        if isinstance(value, str) and value.startswith("="):
            from .expressions import Expression, ExpressionError

            try:
                Expression(value[1:], units=True)
            except ExpressionError as exc:
                problems.append(f"{where}: {name}: {exc}")
        rng = item.get("range")
        if rng is None:
            if need_range:
                problems.append(
                    f"{where}: {name} needs a range [low, high]: a step outside it "
                    "is clamped"
                )
            continue
        if not (isinstance(rng, list) and len(rng) == 2):
            problems.append(f"{where}: {name}: range must be [low, high]")
            continue
        from . import units

        try:
            lo, lo_unit = units.parse_quantity(rng[0])
            hi, hi_unit = units.parse_quantity(rng[1])
            if not lo_unit.same_dimension(hi_unit):
                problems.append(f"{where}: {name}: range ends of different units")
            elif lo * lo_unit.scale > hi * hi_unit.scale:
                problems.append(f"{where}: {name}: range low is above high")
        except units.UnitError as exc:
            problems.append(f"{where}: {name}: range: {exc}")
    return problems


def _normal_set(block: Any) -> dict[str, dict]:
    return {
        str(k): ({"value": v} if isinstance(v, str) else dict(v))
        for k, v in (block if isinstance(block, dict) else {}).items()
        if isinstance(v, (str, dict))
    }


def parse_repeat(
    repeat: dict, entries, entry_needs: dict[str, list[str]]
) -> tuple[dict, list[str]]:
    """A loop's keys from a sequence file's ``repeat:`` block, checked:
    ``(loop, problems)``. ``entries`` are the round's parsed studies."""
    problems: list[str] = []
    extra = sorted(set(repeat) - _REPEAT)
    if extra:
        problems.append(f"repeat: unknown key(s) {extra}")
    names = [e.name for e in entries]
    until = repeat.get("until")
    if not isinstance(until, dict) or not until.get("output"):
        problems.append("repeat: until needs {after: <entry>, output: <name>}")
        until = {"after": names[-1], "output": ""}
    else:
        until = {
            "after": str(until.get("after") or names[-1]),
            "output": str(until["output"]),
        }
        if until["after"] not in names:
            problems.append(
                f"repeat: until's entry {until['after']!r} is not one of {names}"
            )
    rounds = repeat.get("max_rounds", 3)
    if not isinstance(rounds, int) or isinstance(rounds, bool) or rounds < 1:
        problems.append("repeat: max_rounds must be a whole number, 1 or more")
        rounds = 3
    retries = repeat.get("analysis_retries", 1)
    if not isinstance(retries, int) or isinstance(retries, bool) or retries < 0:
        problems.append("repeat: analysis_retries must be a whole number, 0 or more")
        retries = 1
    after_last = repeat.get("step_after_last_round", False)
    if not isinstance(after_last, bool):
        problems.append("repeat: step_after_last_round must be true or false")
        after_last = False
    problems += _set_problems("repeat: set", repeat.get("set"), need_range=True)
    final = repeat.get("finally") or {}
    if not isinstance(final, dict) or set(final) - {"set"}:
        problems.append("repeat: finally takes only set:")
        final = {}
    problems += _set_problems(
        "repeat: finally: set", final.get("set"), need_range=False
    )
    first = repeat.get("first") or {}
    if not isinstance(first, dict):
        problems.append("repeat: first must map entry names to their round-1 keys")
        first = {}
    for name, keys in first.items():
        if name not in names:
            problems.append(f"repeat: first: {name!r} is not an entry")
        elif not isinstance(keys, dict):
            problems.append(f"repeat: first: {name} must be a mapping of keys")
    # Round 1 cannot read a run of the loop's that does not exist yet.
    for entry in entries:
        if entry.name in first:
            continue
        read = _reads(entry_raw(entry, []))
        early = sorted(
            n for n in read if n in names and names.index(n) >= names.index(entry.name)
        )
        if early:
            problems.append(
                f"repeat: {entry.name} reads {early} in round 1, before they "
                f"run: give it round-1 keys under first: {entry.name}"
            )
    loop = {
        "entries": [entry_raw(e, entry_needs.get(e.name, [])) for e in entries],
        "until": until,
        "set": _normal_set(repeat.get("set")),
        "max_rounds": rounds,
        "step_after_last_round": after_last,
        "analysis_retries": retries,
        "first": {str(k): dict(v) for k, v in first.items() if isinstance(v, dict)},
        "finally": {"set": _normal_set(final.get("set"))},
    }
    return loop, problems


def _reads(raw: Any) -> set[str]:
    """The entry names an entry's expressions read (``r['<name>']``)."""
    text = json.dumps(raw)
    return set(re.findall(r"""r\[\\?["']([A-Za-z_][\w.]*)\\?["']\]""", text))


# -- state ----------------------------------------------------------------


def loops_dir(project) -> Path:
    return Path(project.out) / LOOPS_DIR


def path_of(project, loop_id: str) -> Path:
    return loops_dir(project) / loop_id / LOOP_FILE


def load(project, loop_id: str) -> dict:
    """A loop's state.

    Raises:
        LoopError: For an unknown loop.
    """
    data = st.read_json(path_of(project, loop_id))
    if not isinstance(data, dict):
        raise LoopError(f"no loop {loop_id!r}")
    return data


def save(project, state: dict) -> None:
    """Written whole and renamed into place (``st.write_json``)."""
    state["updated"] = st.now()
    st.write_json(path_of(project, state["id"]), st.finite(state))


def all_loops(project) -> list[dict]:
    """Every loop of the project, oldest first."""
    folder = loops_dir(project)
    if not folder.is_dir():
        return []
    out = []
    for path in sorted(folder.glob(f"L*/{LOOP_FILE}")):
        data = st.read_json(path)
        if isinstance(data, dict) and data.get("id"):
            out.append(data)
    return out


def _next_id(project) -> str:
    taken = [
        int(p.name[1:]) for p in loops_dir(project).glob("L*") if p.name[1:].isdigit()
    ]
    return f"L{(max(taken) + 1) if taken else 1:02d}"


def start(
    project,
    spec: SequenceSpec,
    campaign: str = "",
    added_by: str = "",
    why: str = "",
    workspace=None,
    needs: list[str] | None = None,
) -> str:
    """Start a loop from a study sequence with ``repeat:``: its first
    study goes to the end of the queue. ``needs``: studies (or loops)
    queued before it that every study of it waits for. Returns its id.

    Raises:
        LoopError: For a sequence that is no loop, or a loop that could
            not run (``check``'s problems).
    """
    if not spec.loop:
        raise LoopError(f"{spec.key} is not a loop (no repeat:)")
    loop = json.loads(json.dumps(spec.loop))
    problems, _ = check(project, loop, campaign)
    if problems:
        raise LoopError("; ".join(problems))
    with st.order_guard():
        loop_id = _next_id(project)
        state = {
            "id": loop_id,
            "key": spec.key,
            "label": spec.label,
            "campaign": campaign,
            "added_by": added_by,
            "why": why,
            "created": st.now(),
            "spec": loop,
            "status": RUNNING,
            "message": "",
            "round": 1,
            "index": 0,
            "attempt": 1,
            "restarts": 0,
            "current": "",
            "latest": {},
            "history": [{"round": 1, "runs": {}}],
            "pending": None,
            "untaken": False,
            "flags": {},
            "needs": [x for x in needs or [] if x],
        }
        save(project, state)
    advance(project, workspace)
    return loop_id


def tolerances_of(project, task: str, campaign: str = "") -> dict[str, Any]:
    """``{output: tolerance}`` a study of ``task`` is judged with, as a
    project writes them (``0.05``, ``{abs: ...}``): its own opt targets'
    win over the project's specs, where the backend can say
    (``output_tolerances``)."""
    hook = getattr(project.backend, "parameter_specs", None)
    specs = dict(hook() or {}) if hook else {}
    out = {
        name: spec["tolerance"]
        for name, spec in specs.items()
        if (spec or {}).get("tolerance") is not None
    }
    own = getattr(project.backend, "output_tolerances", None)
    if own is not None and task:
        try:
            for name, (kind, value) in dict(own(task, campaign) or {}).items():
                out[name] = value if kind == "rel" else {kind: value}
        except Exception:  # noqa: BLE001 -- the study's own check says why
            pass
    return out


def tolerance_text(tolerance) -> str:
    """``5%``, or ``0.2 (absolute)``."""
    if isinstance(tolerance, dict) and len(tolerance) == 1:
        kind, value = next(iter(tolerance.items()))
        return f"{value:g} (absolute)" if kind == "abs" else f"{value * 100:g}%"
    if isinstance(tolerance, (int, float)):
        return f"{tolerance * 100:g}%"
    return str(tolerance)


def declared(project, loop: dict, campaign: str = "") -> dict[str, dict[str, str]]:
    """``{entry: {output: unit}}``: what each entry of the loop declares
    (what ``r['<entry>'][...]`` can read)."""
    out = {}
    for entry in loop.get("entries") or []:
        settings = {
            **project.backend.default_settings(entry["task"]),
            **(entry.get("settings") or {}),
        }
        try:
            found = project._declared(  # pylint: disable=protected-access
                entry["task"], entry.get("analysis"), settings, campaign, None
            )
        except Exception:  # noqa: BLE001 -- reported by check
            found = {}
        out[entry["name"]] = {k: (v or {}).get("unit", "") for k, v in found.items()}
    return out


def check(project, loop: dict, campaign: str = "") -> tuple[list[str], list[str]]:
    """``(problems, notes)`` of a loop before it runs: ``until``'s output
    declared by its entry and with a tolerance; each ``set:`` and
    ``finally:`` value a variable of the store, its expression reading
    only what the entries declare, its units fitting the variable's.
    ``notes`` say what each value gives (``set: B_value -> um``)."""
    from . import units
    from .analysis import store_units
    from .expressions import Expression, ExpressionError
    from .sweep import timeout_problems

    problems: list[str] = []
    notes: list[str] = []
    until = loop.get("until") or {}
    output = until.get("output", "")
    judged_after = next(
        (
            e["task"]
            for e in loop.get("entries") or []
            if e.get("name") == until.get("after")
        ),
        "",
    )
    tolerance = tolerances_of(project, judged_after, campaign).get(output)
    if tolerance is None:
        problems.append(
            f"until's output {output!r} has no tolerance: give it one in the "
            "project's parameter specs (PARAM_SPECS) or its opt target"
        )
    else:
        notes.append(f"stops when {output} is within {tolerance_text(tolerance)}")
    # Each study as it would be queued: a setting its backend does not
    # take would stop the runner at that study, rounds later.
    allowed = set(project.backend.settings_keys()) | {"sweep", "timeout_hours"}
    catalog = project.backend.catalog()
    first = loop.get("first") or {}
    for entry in loop.get("entries") or []:
        if catalog.task(entry["task"]) is None:
            problems.append(f"{entry['name']}: no study {entry['task']!r}")
            continue
        for settings in (
            entry.get("settings"),
            (first.get(entry["name"]) or {}).get("settings"),
        ):
            bad = sorted(set(settings or {}) - allowed)
            if bad:
                problems.append(
                    f"{entry['name']}: unknown setting(s) {bad}; allowed: {sorted(allowed)}"
                )
            problems += [
                f"{entry['name']}: {x}" for x in timeout_problems(settings or {})
            ]
    r_units = declared(project, loop, campaign)
    after = until.get("after", "")
    if after in r_units and output not in r_units[after]:
        problems.append(
            f"until: {after} does not give {output!r} (it gives "
            f"{sorted(r_units[after]) or 'nothing'}): name the output of its analysis"
        )
    try:
        store = project.store_values(campaign)
    except Exception as exc:  # noqa: BLE001
        return problems + [f"the store cannot be read: {exc}"], notes
    v_units = store_units(store)
    hook = getattr(project.backend, "parameter_units", None)
    p_units = dict(hook() or {}) if hook else {}
    blocks = (
        ("set", loop.get("set") or {}),
        ("finally", (loop.get("finally") or {}).get("set") or {}),
    )
    for label, block in blocks:
        for name, item in block.items():
            where = f"{label}: {name}"
            if name not in store:
                problems.append(f"{where} is not a design variable of the store")
                continue
            unit = v_units.get(name) or ""
            value = item.get("value")
            if isinstance(value, str) and value.startswith("="):
                try:
                    bad = Expression(value[1:], units=True).check_units(
                        unit, p_units, v_units, r_units
                    )
                except ExpressionError as exc:
                    bad = [str(exc)]
                problems.extend(f"{where}: {x}" for x in bad)
                if not bad:
                    notes.append(f"{where} -> {unit or 'a number'}")
            else:
                try:
                    _, given = units.parse_quantity(value)
                    if not given.same_dimension(units.parse_unit(unit)):
                        problems.append(f"{where}: {value!r} is not in {unit}")
                except units.UnitError as exc:
                    problems.append(f"{where}: {exc}")
            for end in item.get("range") or []:
                try:
                    _, given = units.parse_quantity(end)
                    if not given.same_dimension(units.parse_unit(unit)):
                        problems.append(f"{where}: range end {end!r} is not in {unit}")
                except units.UnitError as exc:
                    problems.append(f"{where}: range: {exc}")
    return problems, notes


# -- the driver -----------------------------------------------------------


def advance(project, workspace=None) -> bool:
    """Move every running loop of ``project`` on as far as it can go
    without a solve: queue its next study, judge a finished one, take a
    step. Returns whether anything changed (a study queued, a status
    changed)."""
    changed = False
    with st.order_guard():
        for state in all_loops(project):
            if state.get("status") not in ACTIVE:
                continue
            for _ in range(50):  # one transition a pass, until settled
                before = json.dumps(state, sort_keys=True)
                try:
                    _drive(project, state, workspace)
                except Exception as exc:  # noqa: BLE001 -- the loop says why
                    log.exception("loop %s", state["id"])
                    _end(state, FAILED, f"{type(exc).__name__}: {exc}")
                if json.dumps(state, sort_keys=True) == before:
                    break
                changed = True
                save(project, state)
    return changed


def _round(state: dict) -> dict:
    rounds = state.setdefault("history", [])
    while len(rounds) < state["round"]:
        rounds.append({"round": len(rounds) + 1, "runs": {}})
    return rounds[state["round"] - 1]


def _entries(state: dict) -> list[dict]:
    return state["spec"]["entries"]


def _until_index(state: dict) -> int:
    names = [e["name"] for e in _entries(state)]
    return names.index(state["spec"]["until"]["after"])


def _drive(project, state: dict, workspace) -> None:
    """One transition of a running loop: queue its next study, or go on
    from the one that has run; nothing while that one is still to run."""
    if state["status"] not in ACTIVE:
        return  # e.g. its write has just failed: Resume tries it again
    if state.get("pending"):
        _commit_pending(project, state)
        return
    if not state.get("current"):
        _queue_entry(project, state, workspace)
        return
    current = state["current"]
    if project.pending_state(current):
        return  # queued, running or on hold: nothing yet
    runs = project.runs_of(current)
    # Cut off and queued again, and nothing has run since: the copy is gone.
    if not runs or runs[-1].name == state.get("requeued_of"):
        _end(state, STOPPED, f"{current} was removed from the queue")
        return
    run = runs[-1]
    record = st.result_of(run)
    status = record.get("status")
    entry = _entries(state)[state["index"]]
    if status not in (st.RUNNING, st.COMMITTING):
        # One of its studies has run: the loop is where the runner is,
        # at the top, and its next study goes there.
        state["at_top"] = True
    if status == st.DONE:
        names = _round(state)["runs"].setdefault(entry["name"], [])
        if run.name not in names:  # judged again after Resume
            names.append(run.name)
        state["latest"][entry["name"]] = current
        _entry_done(project, state, run, record)
        return
    if status in (st.RUNNING, st.COMMITTING):
        return
    timed_out = record.get("outcome") == st.TIMED_OUT
    if status == st.STUDY_STOPPED or (record.get("interrupted") and not timed_out):
        # A crash or a stop, not a failure of the study: run it again. One
        # past its time limit has failed: run again by itself it could be
        # cut off for ever. Resume solves it again, a sweep's solved points
        # kept (``runs_cut_off``).
        if _edited_since(project, state, entry["name"], run):
            state["restarts"] = int(state.get("restarts", 0)) + 1
            state["current"] = ""
            state["message"] = f"{current} was cut off: made again as edited since"
            return
        again = project.queue.requeue(run, project.words, position=0)
        _place(project, workspace, again, True)
        state["requeued_of"] = run.name
        state["message"] = f"{current} was cut off: requeued"
        return
    retry = record.get("retry_with")
    if (
        retry
        and not timed_out
        and state["attempt"] <= int(state["spec"].get("analysis_retries", 1))
    ):
        state["attempt"] += 1
        state["retry"] = dict(retry)
        state["current"] = ""
        state["message"] = f"{entry['name']}: retrying with {retry}"
        _round(state).setdefault("retries", []).append(
            {"entry": entry["name"], "run": run.name, "with": retry}
        )
        return
    _end(state, FAILED, f"{current} failed: {record.get('message', '')}")


def _edited_since(project, state: dict, name: str, run: Path) -> bool:
    """Whether study ``name`` was edited (its settings, analysis or files)
    after ``run`` of it was made."""
    from .job import JobError, load_job

    try:
        made = load_job(run, project.words).created
    except JobError:
        made = ""
    return any(
        str(one.get("at") or "") >= made
        and (
            one.get("entry") == name
            or name in ((one.get("changes") or {}).get("entries") or {})
        )
        for one in state.get("edits") or []
    )


def _entry_done(project, state: dict, run: Path, record: dict) -> None:
    index, until = state["index"], _until_index(state)
    state["attempt"], state["current"] = 1, ""
    state.pop("retry", None)
    if index < until:
        state["index"] += 1
        return
    if index > until:  # an entry of the step
        if index + 1 < len(_entries(state)):
            state["index"] += 1
        else:
            _end_of_step(project, state)
        return
    # until's entry: judge it.
    verdict, judged = _verdict(state, record)
    one = _round(state)
    one["until"] = {**judged, "run": run.name, "verdict": verdict}
    one["verdict"] = verdict
    state["until_run"] = run.name
    stop_asked = state["flags"].pop("stop_after_round", False)
    if verdict == FAILED:
        _end(
            state,
            FAILED,
            f"{state['spec']['until']['output']} was not judged in {run.name} "
            "(not among its outputs, or no tolerance or unit to judge it by)",
        )
        return
    if verdict == CONVERGED:
        final = (state["spec"].get("finally") or {}).get("set") or {}
        if final:
            try:
                values, notes = _evaluate(project, state, final)
            except Exception as exc:  # noqa: BLE001 -- the loop says why
                _end(state, FAILED, f"finally: {exc}")
                return
            state["pending"] = {
                "kind": "finally",
                "values": values,
                "notes": notes,
                "code": _code_of(project, state, final),
            }
            return
        _end(state, CONVERGED, "on target")
        return
    if verdict == UNRESOLVED:
        _end(
            state,
            UNRESOLVED,
            f"{_line(judged)}: within tolerance, but its error exceeds it; "
            "add points (Edit) and One more round",
        )
        return
    # Not met.
    if _ends_here(state):
        return
    if stop_asked:
        state["untaken"] = True
        _end(state, STOPPED, f"stopped after round {state['round']}: step not taken")
        return
    _begin_step(project, state)


def _ends_here(state: dict) -> bool:
    """End the loop after its last round's judging, the step untaken,
    unless the loop steps after its last round too."""
    last = state["round"] >= int(state["spec"]["max_rounds"])
    if not last or state["spec"].get("step_after_last_round"):
        return False
    state["untaken"] = True
    _end(
        state,
        MAX_ROUNDS,
        f"{_line(_round(state).get('until') or {})} after {state['round']} "
        "round(s); the step was not taken (Apply step or One more round)",
    )
    return True


def _begin_step(project, state: dict) -> None:
    """The step: the entries after until's, then ``set:``."""
    state["untaken"] = False
    until = _until_index(state)
    if until + 1 < len(_entries(state)):
        state["index"], state["current"], state["attempt"] = until + 1, "", 1
        return
    _end_of_step(project, state)


def _end_of_step(project, state: dict) -> None:
    block = state["spec"].get("set") or {}
    if block:
        try:
            values, notes = _evaluate(project, state, block)
        except Exception as exc:  # noqa: BLE001 -- the loop says why
            _end(
                state,
                FAILED if not isinstance(exc, LoopError) else STOPPED,
                f"step: {exc}",
            )
            return
        state["pending"] = {
            "kind": "set",
            "values": values,
            "notes": notes,
            "code": _code_of(project, state, block),
        }
        return
    _after_step(state)


def _after_step(state: dict) -> None:
    """Once the step's writes are in: the next round, or the end."""
    _round(state)["stepped"] = True
    stop_asked = state["flags"].pop("stop_after_round", False)
    if state.get("applying_to"):
        _end(state, state.pop("applying_to"), "step applied")
        return
    if state["round"] >= int(state["spec"]["max_rounds"]):
        _end(state, MAX_ROUNDS, f"step taken after round {state['round']}, the last")
        return
    if stop_asked:  # asked for while the step's studies ran
        _end(state, STOPPED, f"stopped after round {state['round']}, its step taken")
        return
    state["round"] += 1
    state["index"], state["attempt"], state["current"] = 0, 1, ""
    _round(state)


def _code_of(project, state: dict, block: dict) -> str | None:
    """The version of the project's code the values of ``set:`` are worked
    out with: that of the studies they read and of until's. Where these ran
    with several, one the design is no longer drawn by, if there is any.
    None when they do not say."""
    read = _reads(block)
    runs = [project.queue.completed_dir / state["until_run"]]
    for name, sid in (state.get("latest") or {}).items():
        if name in read:
            runs += _done_runs(project, sid)[-1:]
    codes = [str(c) for c in (st.result_of(p).get("code") for p in runs) if c]
    outdated = changed_design(project, codes)
    # One there is no copy of may be other code: ``set_values`` then takes
    # no value as found to hold, and records today's code, which can be
    # marked later on.
    kept = [c for c in codes if find(project, c) is not None]
    unknown = [c for c in codes if c not in kept and not same_code(project, c)]
    return next(
        (c for c in kept if c in outdated),
        unknown[-1] if unknown else kept[-1] if kept else None,
    )


def _done_runs(project, job_id: str) -> list[Path]:
    """The runs of a study that succeeded, the oldest first."""
    return [
        p for p in project.runs_of(job_id) if st.result_of(p).get("status") == st.DONE
    ]


def _commit_pending(project, state: dict) -> None:
    pending = state["pending"]
    values = pending["values"]
    campaign = state.get("campaign") or ""
    source = {
        "why": f"loop {state['id']} round {state['round']}: "
        + ("finally" if pending["kind"] == "finally" else "step"),
        "by": f"loop {state['id']}",
        # The studies' code: the project's may have been edited since.
        "code": pending.get("code"),
    }
    try:
        done = project.set_values(campaign, values, **source)
        # There already: written just before the runner was killed,
        # perhaps without the record of who wrote it.
        was = {k: (n or {}).get("before") for k, n in pending["notes"].items()}
        new = {
            k: v
            for k, v in values.items()
            if k not in done and was.get(k) not in (None, v)
        }
        project.note_values(campaign, new, was, **source)
    except Exception as exc:  # noqa: BLE001 -- stays pending: Resume retries
        state["status"] = FAILED
        state["message"] = f"writing {sorted(values)} failed: {exc}; Resume writes it"
        return
    _round(state).setdefault("writes", []).append(
        {
            "kind": pending["kind"],
            "values": values,
            "notes": pending.get("notes", {}),
            "at": st.now(),
        }
    )
    state["pending"] = None
    if pending["kind"] == "finally":
        _end(state, CONVERGED, "on target; " + _values_text(values))
        return
    _round(state)["step"] = {"values": values, "notes": pending.get("notes", {})}
    _after_step(state)


def _end(state: dict, status: str, message: str) -> None:
    state["status"], state["message"] = status, message
    state["current"] = ""
    state.pop("requeued_of", None)


def _verdict(state: dict, record: dict) -> tuple[str, dict]:
    output = state["spec"]["until"]["output"]
    judged = dict((record.get("judged") or {}).get(output) or {})
    value = dict((record.get("values") or {}).get(output) or {})
    judged.update(
        {
            "output": output,
            "value": value.get("value"),
            "unit": value.get("unit"),
            "error_value": value.get("error"),
        }
    )
    if "ok" not in judged:
        return FAILED, judged
    if not judged["ok"]:
        return "not met", judged
    error = judged.get("error")
    # An error that is not known (NaN, or declared and not given) does
    # not count as within tolerance.
    unknown = judged.get("error_unknown") or value.get("error_unknown")
    if unknown or (error is not None and not error <= judged["tolerance"]):
        judged["error_unknown"] = bool(unknown) or error != error
        return UNRESOLVED, judged
    return CONVERGED, judged


def _line(judged: dict) -> str:
    if judged.get("deviation") is None:
        return judged.get("output", "")
    if judged.get("kind") == "rel":
        text = f"{judged['output']} {judged['deviation'] * 100:+.1f}%"
        if judged.get("error_unknown"):
            text += " ± unknown"
        elif judged.get("error") is not None:
            text += f" ± {judged['error'] * 100:.1f}%"
        return text + f" (tol {judged['tolerance'] * 100:g}%)"
    text = f"{judged['output']} {judged['deviation']:+.4g}"
    if judged.get("error_unknown"):
        text += " ± unknown"
    elif judged.get("error") is not None:
        text += f" ± {judged['error']:.3g}"
    return text + f" (tol {judged['tolerance']:.3g})"


def _values_text(values: dict) -> str:
    return ", ".join(f"{k} = {v}" for k, v in sorted(values.items()))


# -- queueing -------------------------------------------------------------


def study_id(state: dict, entry: str) -> str:
    restart = f"x{state['restarts']}" if state.get("restarts") else ""
    return f"{state['id']}-{entry}-r{state['round']}a{state['attempt']}{restart}"


def runs_cut_off(project, job_id: str) -> list[Path]:
    """The completed folders, newest first, of a loop's study, under this
    id or an earlier one (a Resume or a restart makes it again as
    ``x<n>``, ``study_id``), that were cut off: by their time limit, a
    stop, or with their runner. One that failed is not among them: Resume
    solves that one again from the start."""

    def stem(one: str) -> str:
        return re.sub(r"(x\d+)?(_r\d+)?$", "", one)

    return [
        run
        for run in project.queue.runs_of_sequence(job_id.partition("-")[0])
        if stem(parse_completed(run.name)[0]) == stem(job_id)
        and (
            (record := st.result_of(run)).get("interrupted")
            or record.get("status") == st.STUDY_STOPPED
            or record.get("outcome") == st.TIMED_OUT
        )
    ]


def _queued(project, state: dict) -> str:
    """The id in the queue of the loop's current study: its own, or that
    of its requeued copy (``_r<n>``) after one was cut off; "" if none."""
    current = state.get("current") or ""
    same = re.compile(re.escape(current) + r"(_r\d+)?")
    return next((i for i in project.queue.ids() if current and same.fullmatch(i)), "")


def _queue_entry(project, state: dict, workspace) -> None:
    entry = dict(_entries(state)[state["index"]])
    name = entry["name"]
    if state["round"] == 1 and name in (state["spec"].get("first") or {}):
        entry.update(state["spec"]["first"][name])
    settings = dict(entry.get("settings") or {})
    if state.get("retry"):
        settings.update(state["retry"])
    job_id = study_id(state, name)
    override = _entry_override(project, state["id"], name)
    # Restart-safe: a study the loop queued before a crash is adopted.
    if project.pending_state(job_id) or project.runs_of(job_id):
        state["current"] = job_id
        state.pop("requeue_at", None)
        return
    names = {e["name"] for e in _entries(state)}
    latest = dict(state.get("latest") or {})
    needs_named = {n: latest[n] for n in latest}
    external = [n for n in entry.get("needs") or [] if n not in names] + [
        n for n in state.get("needs") or [] if n not in (entry.get("needs") or [])
    ]
    try:
        project.add(
            entry["task"],
            settings,
            checks=entry.get("checks"),
            save=entry.get("save"),
            on_failure="continue",
            campaign=state.get("campaign") or "",
            needs=external,
            added_by=state.get("added_by") or "",
            why=f"loop {state['id']} {state['label']}: round {state['round']}, {name}",
            simulation_only=bool(entry.get("simulation_only")),
            analysis=entry.get("analysis"),
            parameter_targets=entry.get("parameter_targets"),
            needs_named=needs_named,
            job_id=job_id,
            loop={
                "id": state["id"],
                "round": state["round"],
                "entry": name,
                "attempt": state["attempt"],
            },
            position=state.pop("requeue_at", 0 if state.get("at_top") else None),
            files_override=override or None,
        )
    except Exception as exc:  # noqa: BLE001 -- the loop says why
        _end(state, FAILED, f"queueing {name} failed: {exc}")
        return
    _place(project, workspace, job_id, bool(state.get("at_top")))
    state["current"] = job_id
    state["message"] = f"round {state['round']}: {name}"


def _place(project, workspace, job_id: str, top: bool) -> None:
    """The study in the shared order of several projects: at its top
    (the loop is running) or at its end (the loop was just added)."""
    if workspace is not None and not workspace.single:
        workspace.added(project, [job_id], first=top)


# -- step values ----------------------------------------------------------


def _evaluate(project, state: dict, block: dict) -> tuple[dict, dict]:
    """``set:`` values worked out from the round's results: ``(values,
    notes)``, each value text in its store unit, clamped to its range.

    Raises:
        LoopError: When the store's value moved since until's run (the
            step would scale the wrong value).
    """
    from . import units
    from .analysis import store_units
    from .expressions import Expression
    from .resolve import outputs_of

    store = project.store_values(state.get("campaign") or "")
    unit_of = store_units(store)
    v = _until_values(project, state) or dict(store)
    r = {}
    for name, sid in (state.get("latest") or {}).items():
        runs = _done_runs(project, sid)
        if runs:
            r[name] = outputs_of(runs[-1], project.words)
    p_hook = getattr(project.backend, "parameter_targets", None)
    # The loop's campaign's targets, as its studies ran against them.
    p = dict(p_hook(campaign=state.get("campaign") or "") or {}) if p_hook else {}
    u_hook = getattr(project.backend, "parameter_units", None)
    p_units = dict(u_hook() or {}) if u_hook else {}
    values, notes = {}, {}
    for name, item in block.items():
        if name not in store:
            raise LoopError(f"{name} is not in the store")
        if name in v and not _same_value(v[name], store[name]):
            takes = (
                "keeps that and ends the loop on target"
                if _round(state).get("verdict") == CONVERGED
                else "takes that as this round's step"
            )
            raise LoopError(
                f"{name} is {store[name]} in the store but "
                f"{state['spec']['until']['after']} ran with {v[name]}: something "
                f"else wrote it. Resume {takes}; to have the loop's own, set it "
                "back first"
            )
        unit = unit_of.get(name) or ""
        raw = item["value"]
        if isinstance(raw, str) and raw.startswith("="):
            value = Expression(raw[1:], units=True).to_unit(unit, p, v, r, p_units)
        else:
            number, given = units.parse_quantity(raw)
            value = units.convert(number, given, unit)
        if not math.isfinite(value):
            # Not written: a store with it would stop every later study.
            raise ValueError(f"{name}: {raw!r} gives {value}, not a finite number")
        note = {"computed": value}
        rng = item.get("range")
        if rng:
            lo = units.convert(*units.parse_quantity(rng[0]), unit)
            hi = units.convert(*units.parse_quantity(rng[1]), unit)
            if value < lo or value > hi:
                note["clamped"] = True
                value = min(max(value, lo), hi)
        note["before"] = store[name]
        values[name] = f"{value:.8g}{unit}"
        notes[name] = note
    return values, notes


def _until_values(project, state: dict) -> dict:
    """The design values ``until``'s study ran with; {} when not known."""
    return _ran_with(project, project.queue.completed_dir / state.get("until_run", ""))


def _set_since(project, state: dict) -> str:
    """The values the round's step (or ``finally``) is to write that
    something else has written since the round was judged, as text; ""
    for none, and before the round is judged."""
    one = _round(state)
    over = one.get("stepped") or one.get("step") or state.get("pending")
    if over or not one.get("until"):
        return ""
    spec = state["spec"]
    final = one.get("verdict") == CONVERGED
    block = (spec.get("finally") or {}).get("set") if final else spec.get("set")
    v = _until_values(project, state)
    store = project.store_values(state.get("campaign") or "") if block else {}
    return _values_text(
        {
            k: store[k]
            for k in block or {}
            if k in v and k in store and not _same_value(v[k], store[k])
        }
    )


def _same_value(a, b) -> bool:
    """Whether two store values are the same quantity, however written
    (``600 um``, ``600um``, ``0.6mm``)."""
    from . import units

    if str(a) == str(b):
        return True
    try:
        x, xu = units.parse_quantity(a)
        y, yu = units.parse_quantity(b)
    except units.UnitError:
        return False
    if not xu.same_dimension(yu):
        return False
    x, y = x * xu.scale, y * yu.scale
    return abs(x - y) <= 1e-9 * max(abs(x), abs(y), 1e-300)


def _ran_with(project, run: Path) -> dict:
    name = getattr(project.backend, "values_file", None)
    if not name or not run.name:
        return {}
    for place in (run / "resolved" / name, run / name):
        if place.is_file():
            try:
                return json.loads(place.read_text("utf-8"))
            except (OSError, ValueError):
                return {}
    return {}


# -- buttons --------------------------------------------------------------

ACTIONS = ("stop-after-round", "resume", "more", "apply-step")


def act(project, loop_id: str, action: str, workspace=None) -> str:
    """A button of the loop's row: ``stop-after-round``, ``resume``,
    ``more`` (one more round) or ``apply-step``. Returns what it did.

    Raises:
        LoopError: When the loop's status does not allow it.
    """
    if action not in ACTIONS:
        raise LoopError(f"choose one of {', '.join(ACTIONS)}, not {action!r}")
    with st.order_guard():
        state = load(project, loop_id)
        status = state["status"]
        if action == "stop-after-round":
            if status not in ACTIVE:
                raise LoopError(f"{loop_id} is {shown(status)}, not running")
            state["flags"]["stop_after_round"] = True
            save(project, state)
            return f"{loop_id} stops after this round if it is not on target"
        allowed = {
            "resume": (STOPPED, FAILED),
            "more": (MAX_ROUNDS, UNRESOLVED),
            "apply-step": (MAX_ROUNDS, STOPPED, FAILED, UNRESOLVED, CONVERGED),
        }[action]
        if status not in allowed:
            raise LoopError(
                f"{loop_id} is {shown(status)}: {action} is for "
                f"{', '.join(shown(s) for s in allowed)}"
            )
        if action == "apply-step" and not state.get("untaken"):
            raise LoopError(f"{loop_id} has no step left untaken")
        since = _set_since(project, state)
        if action == "apply-step" and since:
            raise LoopError(
                f"{since} was set since round {state['round']} was measured: its "
                "step no longer fits. Resume and One more round go on from that "
                "value; or set it back first"
            )
        # Back in the queue at its end, like a study queued again.
        state["at_top"] = False
        _begin(project, state, action, since)
        save(project, state)
        done = {
            "resume": "resumed",
            "more": f"one more round allowed (now {state['spec']['max_rounds']})",
            "apply-step": "applying the step",
        }[action]
        text = f"{loop_id}: {done} -- {state['status']}"
        if since and state["status"] != CONVERGED:
            text += f" ({since}, set since, counts as the step)"
    advance(project, workspace)
    return text


def _begin(project, state: dict, action: str, since: str = "") -> None:
    """What a button does; ``since``: ``_set_since``'s."""
    status_before = state["status"]
    over = _round(state).get("stepped") or _round(state).get("step")
    if since:  # the person's own value: the next round measures with it
        _round(state)["by_hand"] = since
        state["untaken"] = False
    if since or action == "more":
        state.pop("applying_to", None)
    if action == "more":
        state["spec"]["max_rounds"] = int(state["spec"]["max_rounds"]) + 1
        state["status"], state["message"] = (
            RUNNING,
            f"max rounds now {state['spec']['max_rounds']}",
        )
        if state.get("untaken"):
            _begin_step(project, state)  # then the next round
        else:
            # Unresolved (the round again at the same design, usually
            # after Edit added points), or the step was already taken.
            state["round"] += 1
            state["index"], state["attempt"], state["current"] = 0, 1, ""
            _round(state)
        return
    if action == "apply-step":
        state["applying_to"] = status_before or MAX_ROUNDS
        state["status"], state["message"] = APPLYING, "applying the step"
        _begin_step(project, state)
        return
    # resume
    state["status"], state["message"] = RUNNING, "resumed"
    if state.get("pending"):
        return  # the driver re-commits it
    if state.get("untaken"):
        if not _ends_here(state):
            _begin_step(project, state)
        return
    if since and _round(state).get("verdict") == CONVERGED:
        _end(state, CONVERGED, f"on target; {since} set by hand, finally: not written")
        return
    if over or since:
        _after_step(state)  # the round is over: the next one
        return
    entry = _entries(state)[state["index"]]["name"]
    solved = _solved(project, state, entry)
    if solved:
        state["current"] = solved  # judged again, not solved again
        return
    state["attempt"], state["current"] = 1, ""
    state.pop("retry", None)
    # The entry is queued again, fresh from the spec; if its id already
    # has a run that failed, a new id, so that run is not adopted again.
    runs = project.runs_of(study_id(state, entry))
    if runs and st.result_of(runs[-1]).get("status") != st.DONE:
        state["restarts"] = int(state.get("restarts", 0)) + 1


def _solved(project, state: dict, entry: str) -> str:
    """The id of the successful study of ``entry`` in this round (perhaps
    a retry, ``a2``), as it stands since the round last started; "" for
    none."""
    latest = (state.get("latest") or {}).get(entry, "")
    first = study_id({**state, "attempt": 1}, entry)
    head, _, restart = first.rpartition("a1")
    if not re.fullmatch(re.escape(head) + r"a\d+" + re.escape(restart), latest):
        return ""
    runs = project.runs_of(latest)
    return latest if runs and st.result_of(runs[-1]).get("status") == st.DONE else ""


def edit(project, loop_id: str, changes: dict) -> str:
    """Change a loop's values (``EDITABLE``): ``until``, ``set``,
    ``max_rounds`` (not below the round it is in), ``step_after_last_round``,
    ``analysis_retries``, and the entries' ``settings`` and ``analysis``
    (``entries: {name: {settings: ...}}``). Applies from the next study
    it queues.

    Raises:
        LoopError: For a converged loop, or a change outside those.
    """
    with st.order_guard():
        state = load(project, loop_id)
        if state["status"] == CONVERGED:
            raise LoopError(f"{loop_id} is on target and has ended: it is not edited")
        bad = sorted(set(changes) - EDITABLE)
        if bad:
            raise LoopError(f"only {sorted(EDITABLE)} can be edited, not {bad}")
        spec = json.loads(json.dumps(state["spec"]))
        names = [e["name"] for e in spec["entries"]]
        later = []
        retry = dict(state.get("retry") or {})
        entries = changes.get("entries") or {}
        if not isinstance(entries, dict) or not all(
            isinstance(keys, dict) and isinstance(keys.get("settings") or {}, dict)
            for keys in entries.values()
        ):
            raise LoopError(
                "entries: give each study's name and, under it, its settings "
                "(setting: value) or analysis; leave out one that does not change"
            )
        for name, keys in entries.items():
            if name not in names:
                raise LoopError(f"{name!r} is not an entry; entries cannot be added")
            extra = sorted(set(keys) - EDITABLE_ENTRY)
            if extra:
                raise LoopError(f"{name}: only {sorted(EDITABLE_ENTRY)} can be edited")
            had = dict(spec["entries"][names.index(name)].get("settings") or {})
            spec["entries"][names.index(name)].update(keys)
            # In round 1 the keys under first: are the ones that count:
            # the edit takes their place, unless it reads a study that
            # has not run in round 1.
            first = (spec.get("first") or {}).get(name) or {}
            if state["round"] == 1:
                had = dict(first.get("settings") or had)
            for key in set(keys) & set(first) if state["round"] == 1 else ():
                if _reads(keys[key]) & set(names[names.index(name) :]):
                    later.append(f"{name}'s {key}")
                else:
                    del first[key]
            if names[state["index"]] == name and f"{name}'s settings" not in later:
                # What is edited wins over what a retry under way was to change.
                now = dict(keys.get("settings", had) or {})
                for key in [k for k in retry if now.get(k) != had.get(k)]:
                    del retry[key]
        for key in EDITABLE - {"entries"}:
            if key in changes:
                spec[key] = changes[key]
        from .sequence import SequenceError, parse_sequence

        try:
            parsed = parse_sequence(
                {"version": 1, "name": state["label"], "repeat": repeat_raw(spec)},
                state["key"],
                project.words,
            )
        except SequenceError as exc:
            raise LoopError("; ".join(exc.problems)) from exc
        edited = parsed.loop or {}  # never None: it has a repeat:
        if int(edited["max_rounds"]) < int(state["round"]):
            raise LoopError(
                f"max_rounds cannot go below the round it is in ({state['round']})"
            )
        problems, _ = check(project, edited, state.get("campaign") or "")
        if problems:
            raise LoopError("; ".join(problems))
        state["spec"] = edited
        if "retry" in state:
            state["retry"] = retry
        state.setdefault("edits", []).append({"at": st.now(), "changes": changes})
        save(project, state)
    text = f"{loop_id} edited; applies from the next study it queues"
    if later:
        text += f" ({', '.join(sorted(later))} from round 2: round 1 has its own)"
    return text


def restart_round(project, loop_id: str, workspace=None) -> int:
    """A code change, decided *restart*: the held study is removed and the
    round starts again at its first entry. Earlier rounds stand."""
    with st.order_guard():
        state = load(project, loop_id)
        queued = _queued(project, state)
        if queued:
            project.queue.remove(queued)
        one = _round(state)
        one.pop("until", None)  # measured again
        one["restarted"] = one.get("restarted", 0) + 1
        state["restarts"] = int(state.get("restarts", 0)) + 1
        state["index"], state["attempt"], state["current"] = 0, 1, ""
        # What was under way with the held study is over.
        for key in ("retry", "applying_to", "requeue_at"):
            state.pop(key, None)
        state["status"], state["message"] = (
            RUNNING,
            f"round {state['round']} restarted on new code",
        )
        save(project, state)
    advance(project, workspace)
    return int(state["round"])


# -- reading --------------------------------------------------------------


def need_state(project, loop_id: str) -> str:
    """For ``needs: [L03]``: ``done`` once converged with its writes in;
    ``queued`` while it runs; else ``failed``."""
    try:
        state = load(project, loop_id)
    except LoopError:
        return "missing"
    if state["status"] == CONVERGED and not state.get("pending"):
        return "done"
    if state["status"] in ACTIVE:
        return "queued"
    return "failed"


def results(project, loop_id: str) -> dict[str, str]:
    """``{"L03.<entry>": study id}`` of the loop's latest run of each
    entry, for ``r['L03.sweep']``."""
    try:
        state = load(project, loop_id)
    except LoopError:
        return {}
    return {f"{loop_id}.{k}": v for k, v in (state.get("latest") or {}).items()}


def shown(status: str) -> str:
    """A loop's status or a round's verdict as people read it."""
    return {CONVERGED: "on target", "not met": "not on target"}.get(status, status)


def summary(state: dict) -> str:
    """``L03 Tune g · round 2/3 · RO1_RF1_g -4.1% ± 3.0% (tol 5%)``."""
    parts = [f"{state['id']} {state.get('label', '')}".strip()]
    parts.append(f"round {state['round']}/{state['spec']['max_rounds']}")
    rounds = state.get("history") or []
    judged = next(
        (
            r["until"]
            for r in reversed(rounds)
            if r.get("until", {}).get("deviation") is not None
        ),
        None,
    )
    if judged:
        parts.append(_line(judged))
    parts.append(shown(state["status"]))
    return " · ".join(parts)


# -- a study's files, edited for the next rounds -----------------------------

ENTRIES_DIR = "entries"


def entry_folder(project, loop_id: str, name: str) -> Path:
    """Where a loop keeps its own copy of study ``name``'s files (and
    the lease of whoever edits them for the next rounds)."""
    return loops_dir(project) / loop_id / ENTRIES_DIR / name


def editable_files(project) -> list[str]:
    """The files of a loop's study that can be edited for later rounds:
    every file of a study but the design values (they come from the
    store, which the loop's steps write)."""
    values = getattr(project.backend, "values_file", None)
    return [f.name for f in project.backend.files() if f.name != values]


def _entry_override(project, loop_id: str, name: str) -> dict[str, str]:
    folder = entry_folder(project, loop_id, name)
    if not folder.is_dir():
        return {}
    return {
        f.name: f.read_text("utf-8")
        for f in sorted(folder.iterdir())
        if f.is_file() and f.name in editable_files(project)
    }


def entry_files(project, loop_id: str, name: str) -> tuple[dict[str, str], str]:
    """A loop study's files to edit for later rounds, and where they come
    from: the loop's own copy if it has one, else what its latest run was
    queued with (``inputs/``), else the template as it is now."""
    state = load(project, loop_id)
    entry = _entry(state, name)
    own = _entry_override(project, loop_id, name)
    found, source = _latest_files(project, state, entry)
    if not own:
        return found, source
    source = f"; the rest from {source}" if set(found) - set(own) else ""
    return (
        {**found, **own},
        f"the loop's own copy (edited before) of {', '.join(sorted(own))}{source}",
    )


def _latest_files(project, state: dict, entry: dict) -> tuple[dict[str, str], str]:
    """``entry_files`` but for the loop's own copy."""
    from .project import _generate

    name = entry["name"]
    for one in reversed(state.get("history") or []):
        for folder in reversed((one.get("runs") or {}).get(name) or []):
            inputs = project.queue.completed_dir / folder / "inputs"
            if inputs.is_dir():
                found = {
                    n: (inputs / n).read_text("utf-8")
                    for n in editable_files(project)
                    if (inputs / n).is_file()
                }
                if found:
                    return found, f"its latest study {folder}"
    files, _ = _generate(project.backend, entry["task"], state.get("campaign") or "")
    return (
        {n: files[n] for n in editable_files(project) if n in files},
        "the template (it has not run yet)",
    )


def _entry(state: dict, name: str) -> dict:
    for entry in state["spec"]["entries"]:
        if entry["name"] == name:
            return entry
    raise LoopError(f"{name!r} is not a study of {state['id']}")


def set_entry_files(project, loop_id: str, name: str, files: dict[str, str]) -> str:
    """Keep ``files`` as the loop's own copy of study ``name``'s files:
    every later study of it is queued with them (the project's templates
    are not touched). Applies from the next study of it the loop queues.

    Raises:
        LoopError: For a converged loop, an unknown study, or a file that
            cannot be edited.
    """
    with st.order_guard():
        state = load(project, loop_id)
        if state["status"] == CONVERGED:
            raise LoopError(f"{loop_id} is on target and has ended: it is not edited")
        _entry(state, name)
        bad = sorted(set(files) - set(editable_files(project)))
        if bad:
            raise LoopError(
                f"{bad} cannot be edited here (the design values come from the store)"
            )
        folder = entry_folder(project, loop_id, name)
        folder.mkdir(parents=True, exist_ok=True)
        for file_name, text in files.items():
            st.write_text(folder / file_name, text)
        state.setdefault("edits", []).append(
            {"at": st.now(), "entry": name, "files": sorted(files)}
        )
        state.setdefault("edited", {})[name] = st.now()
        save(project, state)
    return (
        f"{loop_id} {name}: its files kept for the next rounds "
        f"({', '.join(sorted(files))})"
    )


def entry_lease(project, loop: dict) -> dict | None:
    """The live lease on the study a loop's job is of (``job.loop``):
    someone is editing it for the next rounds. None when no one is."""
    from .lease import read_lease

    if not loop or not loop.get("id") or not loop.get("entry"):
        return None
    folder = entry_folder(project, loop["id"], loop["entry"])
    return read_lease(folder) if folder.is_dir() else None


def remake_queued(project, loop_id: str, name: str, workspace=None) -> str:
    """The loop's queued study of ``name``, made before its files were
    edited for the next rounds, made again with them, in the same place
    in the queue. Returns its id ("" when none was queued)."""
    shared = workspace is not None and not workspace.single
    with st.order_guard():
        order = workspace.ids() if shared else []
        state = load(project, loop_id)
        queued = _queued(project, state)
        entries = state["spec"]["entries"]
        if not queued or entries[state.get("index", 0)]["name"] != name:
            return ""
        state["requeue_at"] = project.queue.ids().index(queued)
        project.queue.remove(queued)
        state["current"] = ""
        if project.runs_of(study_id(state, name)):
            # One was cut off, and this is its copy: under its own id the
            # loop would take that one as it was, without the edit.
            state["restarts"] = int(state.get("restarts", 0)) + 1
        save(project, state)
        advance(project)
        made = _queued(project, load(project, loop_id))
        if shared and made:
            of = workspace.name_of(project)
            key = workspace.key(of, made)
            now = [k for k in workspace.ids() if k != key]
            now.insert(order.index(workspace.key(of, queued)), key)
            workspace.save_order(now)
    return made or queued
