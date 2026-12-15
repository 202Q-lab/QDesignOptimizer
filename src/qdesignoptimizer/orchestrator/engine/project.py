"""A project: its backend plus its folder queue.

The one place that turns a study key or a study sequence into queued
study folders, used alike by the CLI, the GUI and the tests.

**On hold.** ``out/hold/`` is a queue of its own that the runner never
reads: a new study is made there (or parked there from the queue),
edited, and moved into the queue when it is ready.

**Study sequences** are templates: files in the project's
``study_sequences/`` (``save_sequence`` writes one) or built in the
adapter's code. ``add_sequence`` queues every study of one.
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

import yaml

from . import campaign as cp
from . import state as st
from .backend import Backend, SequenceSpec
from .job import (
    CUSTOM,
    JOB_FILE,
    Job,
    JobError,
    completed_name,
    dump_yaml,
    is_custom,
    load_job,
    parse_completed,
    slug_name,
)
from .kept_code import changed_design, find, keep_now
from .lease import LeaseHeld, check_free, drop_lease, lease_guard
from .loading import load_backend
from .queue import HOLD, FolderQueue, QueueError, _rename, started_key
from .sequence import (
    SequenceError,
    check_sequence_key,
    load_sequence_dir,
    save_sequence,
)
from .sweep import SETTING as SWEEP
from .sweep import TIMEOUT
from .sweep import count as sweep_count
from .sweep import expressions as sweep_expressions
from .sweep import point_dir
from .sweep import problems as sweep_problems
from .sweep import timeout_problems

#: ``check_templates``' entry for problems of the templates
#: themselves, which belong to no one study.
TEMPLATES_KEY = "(templates)"


#: The longest start time a completed folder's name carries
#: (``state.stamp``, plus the ``-NN`` that keeps two starts apart).
_LONGEST_STAMP = "2026-01-01T00-00-00-99"


class Project:
    """A backend and the queue under its ``out`` folder.

    Args:
        backend: The backend (from ``open_project`` or injected).
    """

    def __init__(self, backend: Backend):
        self.backend = backend
        self.words = backend.words
        self.queue = FolderQueue(backend.out_dir)

    @property
    def out(self) -> Path:
        """The project's ``out`` folder."""
        return self.queue.out

    @property
    def root(self) -> Path:
        """The project's folder (``out``'s parent)."""
        return Path(self.backend.out_dir).parent

    # -- campaigns -------------------------------------------------------

    def campaigns(self) -> list[cp.CampaignInfo]:
        """Every campaign, parents before their sub-campaigns."""
        return [
            replace(c, own_store=self._own_store(c.key))
            for c in cp.campaigns(self.root)
        ]

    def campaign_store(self, key: str) -> Path | None:
        """The store studies of campaign ``key`` use ("" for the
        project's); None when the backend has no campaign stores."""
        store_for = getattr(self.backend, "store_for", None)
        return Path(store_for(key)) if callable(store_for) else None

    def _own_store(self, key: str) -> bool:
        store = self.campaign_store(key)
        return (
            store is not None
            and store.parent.resolve() == cp.folder_of(self.root, key).resolve()
        )

    def store_values(self, campaign: str = "") -> dict:
        """The store a study of ``campaign`` uses, as it stands."""
        if campaign:
            return self.backend.store_values(campaign=campaign)
        return self.backend.store_values()

    def commit(self, updates: dict, campaign: str = ""):
        """Write ``updates`` to the store of ``campaign``."""
        if campaign:
            return self.backend.commit(updates, campaign=campaign)
        return self.backend.commit(updates)

    def new_campaign(
        self, key: str, question: str = "", own_store: bool = True
    ) -> Path:
        """Make campaign ``key`` (see ``campaign.create``).

        Raises:
            QueueError: For a bad key, a missing parent or one that exists.
        """
        try:
            parent = cp.check_key(key).rpartition("/")[0]
            return cp.create(
                self.root,
                key,
                question,
                self.campaign_store(parent) if own_store else None,
            )
        except cp.CampaignError as exc:
            raise QueueError(str(exc)) from exc

    def promote(self, key: str, names: list[str] | None = None) -> dict[str, Any]:
        """Copy a campaign's values one level up: into the store its
        parent campaign uses (the project's, for a top-level one).

        Without ``names``: the values the campaign itself changed since
        it was made (or last promoted), as its ``.promoted.json`` says --
        not every value that differs, which would also undo what the
        parent changed meanwhile. ``names`` promotes exactly those. Only
        values that differ from the parent's are written, and the write
        is recorded like a study's (``promoted_from`` in the record). So is
        a value that is the same in both, when the parent's was worked out
        with other code than today's and the campaign's with today's.
        Returns what changed.

        Raises:
            QueueError: If the campaign is not there, has no store of its
                own, or a name is not in its store.
        """
        problems = cp.problems_of(self.root, key)
        if problems:
            raise QueueError(problems[0])
        key = cp.check_key(key)
        parent = key.rpartition("/")[0]
        if not self._own_store(key):
            raise QueueError(
                f"campaign {key!r} has no store of its own: its studies "
                "already write where promoting would"
            )
        values = own = self.store_values(key)
        base_path = cp.folder_of(self.root, key) / cp.BASE_FILE
        base = st.read_json(base_path)
        if names is not None:
            missing = sorted(set(names) - set(values))
            if missing:
                raise QueueError(f"not in campaign {key!r}'s store: {missing}")
            values = {k: values[k] for k in names}
        elif isinstance(base, dict):
            values = {k: v for k, v in values.items() if base.get(k, object()) != v}
        before = self.store_values(parent)
        updates = {k: v for k, v in values.items() if before.get(k) != v}
        ask = getattr(self.backend, "value_codes", None)
        codes = dict(ask(key)) if ask is not None else {}
        theirs = dict(ask(parent)) if ask is not None else {}
        outdated = changed_design(self, [*codes.values(), *theirs.values()])
        held = {
            k: before[k]
            for k in (codes if names is None else names)
            if k in before
            and before[k] == own[k]
            and theirs.get(k) in outdated
            and k in codes
            and codes[k] not in outdated
            # Without a copy it could never be marked again.
            and find(self, codes[k]) is not None
        }

        def settle() -> None:
            # Promoted (or already equal above): the new starting point.
            # Written only once the parent holds them, so a failed commit
            # is promoted again next time. A campaign from before
            # .promoted.json gets one from here on.
            if isinstance(base, dict):
                if values:
                    st.write_json(base_path, {**base, **values})
            elif names is None:
                st.write_json(base_path, self.store_values(key))

        changed: dict[str, Any] = {}
        if updates:
            wrote = self.commit(updates, parent)
            changed = dict(updates if wrote is None else wrote)
        settle()
        hook = getattr(self.backend, "note_commit", None)
        if hook is None:
            return changed
        changed.update(held)
        # Each with the code it was worked out with, not today's.
        for code in sorted({codes.get(k, "") for k in changed}):
            some = {k: v for k, v in changed.items() if codes.get(k, "") == code}
            source = {
                "study": "",
                "task": "",
                **({"code": code} if code else {}),
                "promoted_from": key,
                "folder": cp.folder_of(self.root, key)
                .relative_to(self.root)
                .as_posix(),
                "written": st.now(),
            }
            if parent:
                source["campaign"] = parent
            hook(some, {k: before.get(k) for k in some}, source)
        return changed

    def set_values(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        key: str,
        values: dict[str, Any],
        why: str = "",
        by: str = "",
        code: str | None = None,
    ) -> dict[str, Any]:
        """Write design values worked out outside a study into the store
        of campaign ``key`` ("" for the project's), recorded like a
        study's write (who, why, when) in ``design_variables.meta.json``.
        Only values the store has; a new value keeps the dimension of the
        old one (``8245.95um`` for a length, not ``7GHz``) and is written
        in its unit, which the studies' own values and limits are in.
        A value that stays the same is recorded too when it was worked out
        with other code than today's: it was found to hold still.
        ``code``: the version of the code the values were worked out with,
        today's when None. Returns what changed.

        Raises:
            QueueError: For a bad campaign, a name the store does not
                have, or a value that is no quantity (``8245,95um``) or
                one of another dimension, where the old one is a quantity.
        """
        from . import units

        if key:
            problems = cp.problems_of(self.root, key)
            if problems:
                raise QueueError(problems[0])
            key = cp.check_key(key)
        before = self.store_values(key)
        missing = sorted(set(values) - set(before))
        if missing:
            where = f"campaign {key!r}'s" if key else "the project's"
            raise QueueError(f"not in {where} store: {missing}")
        values = dict(values)
        for name, value in values.items():
            try:
                _, old = units.parse_quantity(before[name])
            except units.UnitError:
                continue  # not a quantity: the backend's own check decides
            try:
                number, new = units.parse_quantity(value)
            except units.UnitError as exc:
                raise QueueError(f"{name} (now {before[name]}): {exc}") from exc
            if not old.same_dimension(new):
                raise QueueError(
                    f"{name}: {value!r} is not of the dimension of "
                    f"{before[name]!r} ({old.describe()})"
                )
            if old.name != new.name:
                space = " " if " " in str(before[name]).strip() else ""
                number = units.convert(number, new, old)
                values[name] = f"{number:.10g}{space}{old.name}"
        updates = {k: v for k, v in values.items() if before.get(k) != v}
        ask = getattr(self.backend, "value_codes", None)
        codes = dict(ask(key)) if ask is not None and len(updates) < len(values) else {}
        given = code
        if code and find(self, code) is None:
            # No copy of it to compare with later: recorded with today's.
            code = None
        outdated = changed_design(self, [*codes.values(), code or ""])
        held = {
            k: v
            for k, v in values.items()
            if k not in updates and codes.get(k, "") in outdated
        }
        if given is not None and (code is None or code in outdated):
            # Worked out with other code than today's, or with code there
            # is no copy of: not known to hold with today's.
            held = {}
        if code is None and (updates or held):
            code = keep_now(self)
            if not code:
                held = {}  # without a copy it could never be marked again
        changed = {}
        if updates:
            wrote = self.commit(updates, key)
            changed = dict(updates if wrote is None else wrote)
        self.note_values(key, {**changed, **held}, before, why, by, code)
        return {**changed, **held}

    def campaign_targets(self, key: str) -> dict[str, dict[str, Any]]:
        """The parameter targets campaign ``key`` sets on top of the
        project's: ``{name: {"value", "campaign", "project"}}``, with the
        campaign (itself or a parent) that sets each and the project's
        own value (None when the project has none)."""
        problems = cp.problems_of(self.root, key)
        if problems:
            raise QueueError(problems[0])
        try:
            values = cp.targets_of(self.root, key)
            sources = cp.target_sources(self.root, key)
        except cp.CampaignError as exc:
            raise QueueError(str(exc)) from exc
        base = self._project_targets()
        return {
            name: {
                "value": value,
                "campaign": sources.get(name, ""),
                "project": base.get(name),
            }
            for name, value in sorted(values.items())
        }

    def _project_targets(self) -> dict[str, Any]:
        hook = getattr(self.backend, "parameter_targets", None)
        if hook is None:
            raise QueueError("this backend has no parameter targets")
        return dict(hook(campaign="") or {})

    def set_targets(
        self,
        key: str,
        values: dict[str, Any],
        why: str = "",
        by: str = "",
    ) -> dict[str, Any]:
        """Set parameter targets of campaign ``key``: its studies run
        against them in place of the project's. A value of None (or "")
        takes the campaign's own target out again. Only targets the
        project has, as plain numbers in the project's unit; each change
        is recorded (``parameter_targets.meta.json`` in the campaign's
        folder). A study already running or completed keeps the targets
        it started with. Returns what changed.

        Raises:
            QueueError: For a missing campaign, a name the project has
                no target for, or a value that is not a number.
        """
        if not key:
            raise QueueError(
                "the project's own parameter targets are its code "
                "(parameter_targets.py): set a campaign's"
            )
        base = self._project_targets()
        # Taking one out is always allowed: a misspelt name written by
        # hand, or a target the project has dropped since.
        missing = sorted(
            name
            for name, value in values.items()
            if name not in base
            and not (value is None or (isinstance(value, str) and not value.strip()))
        )
        if missing:
            raise QueueError(f"the project has no parameter target {missing}")
        numbers: dict[str, float | None] = {}
        for name, value in values.items():
            if value is None or (isinstance(value, str) and not value.strip()):
                numbers[name] = None
                continue
            try:
                if isinstance(value, bool):
                    raise ValueError
                number = float(value)
                if not math.isfinite(number):
                    raise ValueError
                numbers[name] = number
            except (TypeError, ValueError):
                raise QueueError(
                    f"{name}: {value!r} is not a number (targets are plain "
                    f"numbers in the project's unit, e.g. {base[name]!r})"
                ) from None
        try:
            return cp.set_targets(self.root, key, numbers, why, by, st.now())
        except cp.CampaignError as exc:
            raise QueueError(str(exc)) from exc

    def note_values(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        key: str,
        changed: dict,
        before: dict,
        why: str = "",
        by: str = "",
        code: str | None = None,
    ) -> None:
        """Record who wrote ``changed`` into the store of campaign ``key``
        outside a study; ``before``: the values until then; ``code``: as in
        ``set_values``."""
        hook = getattr(self.backend, "note_commit", None)
        if hook is not None and changed:
            code = keep_now(self) if code is None else code
            source = {
                "study": "",
                "task": "",
                **({"code": code} if code else {}),
                "set_by": by,
                "why": why,
                "folder": "",
                "written": st.now(),
            }
            if key:
                source["campaign"] = key
            hook(dict(changed), {k: before.get(k) for k in changed}, source)

    def job(self, job_id: str) -> Job:
        """The parsed ``job.yaml`` of a queued study."""
        return load_job(self.queue.folder(job_id), self.words)

    def problems(
        self, job_id: str, deep: bool = False, folder: Path | None = None
    ) -> list[str]:
        """Everything that would stop a queued study from running.

        Args:
            job_id: The study.
            deep: Rebuild the backend's objects (slow; no solve).
            folder: Where it is, when not in the queue (a claimed one).

        Never raises. A check that crashes on a malformed file (a
        missing ``targets:`` key, ``iterations: "2"``) is itself a problem
        with that study: reported, so the runner puts the study back and
        the GUI keeps drawing, instead of losing the study or the page.
        """
        folder = Path(folder) if folder else self.queue.folder(job_id)
        try:
            return self._problems(folder, deep)
        except Exception as exc:  # noqa: BLE001 -- reported as a problem
            return [f"cannot be checked: {type(exc).__name__}: {exc}"]

    def need_state(self, need: str) -> str:
        """Where a needed study stands: ``queued``, ``running`` or
        ``hold`` while it or a requeued copy ``<id>_rN`` is still to run
        -- even if an earlier run succeeded: a study requeued to run again
        is needed as it will be, not as it was -- else ``done`` (a
        successful run), ``failed`` (its runs all failed) or ``missing``."""
        from . import loop as lp

        if lp.is_loop_id(need):
            return lp.need_state(self, need)
        pending = self.pending_state(need)
        if pending:
            return pending
        runs = self.runs_of(need)
        if any(st.result_of(p).get("status") == st.DONE for p in runs):
            return "done"
        if runs and st.result_of(runs[-1]).get("status") == st.STUDY_STOPPED:
            return "stopped"
        return "failed" if runs else "missing"

    def runs_of(self, job_id: str) -> list[Path]:
        """The completed folders of a study and of its requeued copies
        (``<id>_rN``), oldest start first."""
        return sorted(self.queue.runs_of(job_id), key=started_key)

    def pending_state(self, job_id: str) -> str:
        """``queued``, ``running`` or ``hold`` when the study or a
        requeued copy of it is still to run or running; "" when none is.

        A running study is already in ``completed/`` (its result says
        ``running`` or ``committing``) but has not finished."""
        same = re.compile(re.escape(job_id) + r"(_r\d+)?$")
        if any(same.match(i) for i in self.queue.ids()) or any(
            same.match(i) for i in self.queue.claimed_ids()
        ):
            return "queued"
        if any(
            # {}: just moved there, result not written yet
            st.result_of(p).get("status", st.RUNNING) in (st.RUNNING, st.COMMITTING)
            for p in self.runs_of(job_id)
        ):
            return "running"
        if any(same.match(i) for i in self.hold.ids()):
            return "hold"
        return ""

    def unmet_needs(self, job: Job) -> dict[str, str]:
        """The studies ``job`` needs that have not run successfully yet,
        with where each stands (``need_state``)."""
        out = {}
        for need in job.needs:
            where = self.need_state(need)
            if where != "done":
                out[need] = where
        return out

    def _problems(self, folder: Path, deep: bool) -> list[str]:
        try:
            job = load_job(folder, self.words)
        except JobError as exc:
            return exc.problems
        for need, where in self.unmet_needs(job).items():
            # Queued or on hold: it can still run first. Not so these.
            if where == "missing":
                return [f"needs {need}, which is not queued, on hold or completed"]
            if where == "failed":
                return [f"needs {need}, which failed; requeue it"]
            if where == "stopped":
                return [
                    f"needs {need}, which was stopped between its points; "
                    "requeue it to run it again"
                ]
        catalog = self.backend.catalog()
        problems = []
        if catalog.task(job.task) is None and not is_custom(job.task):
            problems.append(f"unknown {self.words.task} {job.task!r}")
            return problems
        # "sweep" is the engine's own setting: every backend's studies take it.
        bad = sorted(
            set(job.settings) - set(self.backend.settings_keys()) - {SWEEP, TIMEOUT}
        )
        if bad:
            problems.append(
                f"unknown setting(s) {bad}; allowed: "
                f"{sorted(self.backend.settings_keys())}"
            )
        problems.extend(timeout_problems(job.settings))
        if job.campaign:
            problems.extend(cp.problems_of(self.root, job.campaign))
            if not problems and self.campaign_store(job.campaign) is None:
                problems.append(
                    f"this project's backend keeps no campaign stores; "
                    f"campaign {job.campaign!r} cannot be used"
                )
            if problems:
                return problems
        if job.settings.get(SWEEP) is not None:
            problems.extend(sweep_problems(job.settings[SWEEP]))
            if job.checks:
                # A sweep's points only measure: nothing is there to judge.
                problems.append(
                    f"a sweep is not judged: set checks: [] (it has "
                    f"{list(job.checks)}); judge its analysis' outputs instead"
                )
            if not problems:
                problems.extend(self._sweep_store_problems(folder, job))
            if problems:
                return problems
        known_checks = set(self.backend.check_names())
        unknown_checks = sorted(set(job.checks) - known_checks)
        if unknown_checks:
            # Caught here, not after a 40-minute solve that then fails
            # its checks and writes nothing back.
            problems.append(
                f"unknown check(s) {unknown_checks}; known: " f"{sorted(known_checks)}"
            )
        problems.extend(self.backend.check_folder(folder, job, deep) or [])
        if not problems:
            problems.extend(self._expression_problems(folder, job))
        return problems

    def _sweep_store_problems(self, folder: Path, job: Job) -> list[str]:
        """A sweep's variables against the store the study runs with:
        each must be one of its design variables (a misspelt name would
        add a new one and solve the same chip N times), and a bare number
        is refused where the store gives the variable a unit (``8100``
        against ``8.2 mm`` would be 8100 mm)."""
        from . import units

        try:
            store = dict(self.store_values(job.campaign))
        except Exception:  # noqa: BLE001 -- the backend's own check says so
            return []
        name = getattr(self.backend, "values_file", None)
        if name and (folder / name).is_file():
            try:
                store.update(json.loads((folder / name).read_text("utf-8")))
            except (OSError, ValueError):
                pass
        problems = []
        for var, entry in job.settings[SWEEP].items():
            if var not in store:
                problems.append(
                    f"sweep: {var} is not a design variable of the store "
                    f"this study runs with"
                )
                continue
            try:
                _, unit = units.parse_quantity(store[var])
            except units.UnitError:
                continue
            if unit.dimensionless or not isinstance(entry, list):
                continue
            bare: list[Any] = []
            other: list[Any] = []
            for x in entry:
                if isinstance(x, bool):
                    continue
                if isinstance(x, (int, float)):
                    bare.append(x)
                elif isinstance(x, str) and not x.startswith("="):
                    try:
                        given = units.parse_quantity(x)[1]
                        if given.dimensionless:
                            bare.append(x)  # "8100" in quotes: no unit either
                        elif not given.same_dimension(unit):
                            other.append(x)
                    except units.UnitError:
                        continue
            if bare:
                problems.append(
                    f"sweep: {var}: {bare[0]} has no unit, and the store gives "
                    f"{var} in {unit.name}: write {bare[0]}{unit.name}"
                )
            if other:
                problems.append(
                    f"sweep: {var}: {other[0]} is not of the dimension of "
                    f"{store[var]} ({unit.describe()})"
                )
        return problems

    def _expression_problems(self, folder: Path, job: Job) -> list[str]:
        """The study's expressions with units, checked before anything
        runs: each ``r[...]`` one of a needed study's declared outputs,
        every quantity readable, the units fitting what it sets."""
        from .expressions import Expression, ExpressionError
        from .resolve import declared_units

        hook = getattr(self.backend, "unit_expressions", None)
        if hook is None:
            return []
        found = dict(hook(folder, job) or {})
        found["expressions"] = list(found.get("expressions") or [])
        if job.settings.get(SWEEP):
            found["expressions"] += sweep_expressions(
                job.settings[SWEEP], found.get("v_units") or {}
            )
        if not found["expressions"]:
            return []
        r_units = declared_units(self, job)
        problems = []
        for where, text, target in found["expressions"]:
            try:
                expression = Expression(text, units=True)
            except ExpressionError as exc:
                problems.append(f"{where}: {exc}")
                continue
            problems.extend(
                f"{where}: {x}"
                for x in expression.check_units(
                    target,
                    found.get("p_units") or {},
                    found.get("v_units") or {},
                    r_units,
                )
            )
        return problems

    def warnings(self, job_id: str) -> list[str]:
        """What may go wrong with a study without stopping it.

        Today one thing: a path too long for the solver. A backend with a
        ``path_limit`` (characters) names in ``solver_files`` what its
        solver writes into the study's folder; a study whose completed
        folder (the longest form of its name, ``<id>_<start>``) would put
        one of them past the limit is flagged. Never raises.
        """
        limit = getattr(self.backend, "path_limit", None)
        files = tuple(getattr(self.backend, "solver_files", ()) or ())
        if not limit or not files:
            return []
        try:
            folder = self.queue.completed_dir.resolve() / completed_name(
                job_id, _LONGEST_STAMP
            )
            longest = max(files, key=len)
            try:
                swept = load_job(self.queue.folder(job_id), self.words).settings.get(
                    SWEEP
                )
                if swept:
                    # Each point solves in point_NN/ of the study's folder.
                    try:
                        points = sweep_count(swept)
                    except Exception:  # noqa: BLE001
                        points = 99
                    longest = f"{point_dir(max(points, 99))}/{longest}"
            except Exception:  # noqa: BLE001
                pass
            length = len(str(folder / longest))
        except Exception:  # noqa: BLE001 -- a warning never breaks a study
            return []
        if length <= limit:
            return []
        return [
            f"its folder path will be {length} characters with "
            f"{longest}, past the solver's {limit}: "
            + (
                getattr(self.backend, "path_limit_note", "")
                or "the solver cannot write there"
            )
            + "; a shorter study sequence name or a project nearer the drive "
            "root avoids it"
        ]

    # -- on hold ---------------------------------------------------------

    @property
    def hold(self) -> FolderQueue:
        """The studies on hold (``out/hold/``), as a queue of their own
        that the runner never reads. A study is made there, or parked
        there from the queue, and moved to the queue when it is ready."""
        queue = FolderQueue(self.out)
        queue.queue_dir = queue.hold_dir
        return queue

    def park(self, job_id: str, holder: str | None = None) -> None:
        """Move a queued study on hold: out of the run order, files and
        all, until ``unpark``.

        Args:
            holder: Who asks (their lease, "" for none): refused while
                someone else edits the study. None: moved regardless.

        Raises:
            QueueError: If it is not queued (or the runner just took it),
                or someone else is editing it.
        """
        self._move(self.queue, self.hold, job_id, None, holder)

    def unpark(
        self, job_id: str, position: int | None = None, holder: str | None = None
    ) -> None:
        """Move a study on hold into the queue, at ``position`` (the end
        when None). ``holder`` as for ``park``.

        Raises:
            QueueError: If it is not on hold, or someone else edits it.
        """
        self._move(self.hold, self.queue, job_id, position, holder)

    def _move(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self, source: FolderQueue, dest: FolderQueue, job_id, position, holder=None
    ):
        folder = source.folder(job_id)
        if not folder.is_dir():
            where = "on hold" if source.queue_dir == self.out / HOLD else "queued"
            raise QueueError(f"{job_id} is not {where}")
        if holder is None:
            self._move_unchecked(source, dest, job_id, position)
            return
        try:
            with lease_guard():  # no one takes the lease between check and move
                try:
                    check_free(folder, holder)
                except LeaseHeld as exc:
                    raise QueueError(
                        f"{job_id} is {exc}: it stays where it is until they "
                        f"are done"
                    ) from exc
                self._move_unchecked(source, dest, job_id, position)
        except st.LockHeld as exc:
            if isinstance(exc, QueueError):
                raise
            raise QueueError(
                f"busy a moment ({exc}); {job_id} was not moved, try again"
            ) from exc

    def _move_unchecked(self, source: FolderQueue, dest: FolderQueue, job_id, position):
        dest.queue_dir.mkdir(parents=True, exist_ok=True)
        with st.order_guard():
            try:
                dest.clear_stray(job_id)
                _rename(source.folder(job_id), dest.folder(job_id))
            except FileNotFoundError as exc:
                # Claimed by the runner between the check and the rename.
                raise QueueError(
                    f"{job_id} was just taken by the runner; nothing moved"
                ) from exc
            except OSError as exc:
                # A folder of that name there already, or a file held
                # open for the whole retry.
                raise QueueError(
                    f"{job_id} could not be moved ({type(exc).__name__}: "
                    f"{exc}); nothing moved"
                ) from exc
            order = [i for i in dest.ids() if i != job_id]
            order.insert(len(order) if position is None else position, job_id)
            dest.write_order(order)
            source.write_order([i for i in source.ids() if i != job_id])
        # A lease came along: it was for where the study was (its editor
        # follows the key, which changed), and would block it until it lapsed.
        drop_lease(dest.folder(job_id))

    def add(
        self,
        task: str,
        settings: dict | None = None,
        checks: list[str] | None = None,
        save: bool | str | None = None,
        on_failure: str | None = None,
        queue: FolderQueue | None = None,
        campaign: str = "",
        hold: bool = False,
        needs: list[str] | None = None,
        added_by: str = "",
        why: str = "",
        values: str | None = None,
        simulation_only: bool = False,
        analysis: dict | None = None,
        parameter_targets: dict | None = None,
        needs_named: dict[str, str] | None = None,
        job_id: str = "",
        loop: dict | None = None,
        position: int | None = None,
        files_override: dict[str, str] | None = None,
    ) -> str:
        """Generate one study and queue it. Returns its id.

        Args:
            needs: Ids of studies it needs to have run first.
            values: The text of the study's own design values file (the
                backend's ``values_file``), on top of the store.
            simulation_only: Every target switched off, kept in the file
                (the backend's ``simulation_only``).
            analysis: Its analysis (``engine/analysis.py``); its outputs
                are declared now and fixed in ``job.yaml``.
            parameter_targets: Its own parameter-target values (``=``
                expressions allowed), into the backend's ``params_file``.
            needs_named: ``{name: id}`` of needed studies it reads by
                name (``r['<name>']``); each id joins ``needs``.
            added_by: Who queued it ("" for the GUI); ``why``: the reason.
            queue: Where to put it; the project's own queue (or its hold
                folder, with ``hold``) by default.
            campaign: The campaign it belongs to, "" for none.
            hold: Make it on hold (``out/hold/``) rather than in the queue.
            job_id: Its id (a loop's ``L03-sweep-r2a1``); else a fresh one.
            loop: A loop's tag ``{id, round, entry, attempt}``.
            position: Where in the queue (0: first); else at the end.
            files_override: Files that replace the generated ones (a
                loop's own copy of a study's files), before its own
                values, targets and simulation-only are applied.

        Raises:
            QueueError: For an unknown key, or files that cannot be made.
        """
        queue = queue or (self.hold if hold else self.queue)
        campaign = self._campaign_key(campaign)
        spec = self.backend.catalog().task(task)
        if spec is None:
            raise QueueError(f"no {self.words.task} {task!r}")
        try:
            files, generated_by = _generate(self.backend, task, campaign)
        except Exception as exc:  # noqa: BLE001 -- reported to the user
            raise QueueError(
                f"generating {task} failed: {type(exc).__name__}: {exc}"
            ) from exc
        files = {**files, **(files_override or {})}
        files = self._own_files(files, simulation_only, values, parameter_targets)
        merged = {**self.backend.default_settings(task), **(settings or {})}
        declared = self._declared(task, analysis, merged, campaign, files)
        job_id = job_id or queue.new_id(task)
        job = Job(
            id=job_id,
            task=task,
            subject=spec.subject,
            settings=merged,
            analysis=dict(analysis or {}),
            declared_outputs=declared,
            needs_named=dict(needs_named or {}),
            checks=list(checks if checks is not None else []),
            save=save or False,
            on_failure=on_failure or "abort",
            campaign=campaign,
            created=st.now(),
            generated_by=generated_by,
            needs=list(dict.fromkeys([*(needs or []), *(needs_named or {}).values()])),
            added_by=added_by,
            why=why,
            simulation_only=bool(simulation_only),
            loop=dict(loop or {}),
        )
        queue.add(job, files, self.words, position=position)
        return job_id

    def redeclare(self, folder: Path, job: Job) -> Job:
        """``job`` with its declared outputs worked out again from the
        files in ``folder`` (its targets or analysis may have been edited
        since it was queued), written back to its ``job.yaml`` when they
        changed. Returns the job as it now is."""
        files = {
            f.name: (Path(folder) / f.name).read_text("utf-8")
            for f in self.backend.files()
            if (Path(folder) / f.name).is_file()
        }
        declared = self._declared(
            job.task, job.analysis or None, job.settings, job.campaign, files
        )
        if declared != job.declared_outputs:
            job = replace(job, declared_outputs=declared)
            st.write_text(
                Path(folder) / JOB_FILE, dump_yaml(job.to_raw(self.words)), 30.0
            )
        return job

    def _own_files(
        self,
        files: dict[str, str],
        simulation_only: bool = False,
        values: str | None = None,
        parameter_targets: dict | None = None,
    ) -> dict[str, str]:
        """A new study's files with what it was queued with on top: every
        target off, its own design values, its own parameter targets.

        Raises:
            QueueError: When the backend cannot do one of them.
        """
        if simulation_only:
            switch = getattr(self.backend, "simulation_only", None)
            if switch is None:
                raise QueueError(
                    f"this backend cannot make a simulation-only {self.words.task}"
                )
            files = switch(files)
        if values is not None:
            name = getattr(self.backend, "values_file", None)
            if not name:
                raise QueueError(
                    f"this backend has no file of a {self.words.task}'s own values"
                )
            files = {**files, name: values}
        if parameter_targets:
            name = getattr(self.backend, "params_file", None)
            if not name:
                raise QueueError(
                    f"this backend has no file of a {self.words.task}'s own "
                    "parameter targets"
                )
            files = {
                **files,
                name: dump_yaml(
                    dict(parameter_targets),
                    "This study's own parameter targets (on top of the "
                    'project\'s); "=..." values are filled in when it starts.',
                ),
            }
        return files

    def _declared(
        self,
        task: str,
        analysis: dict | None,
        settings: dict,
        campaign: str,
        files: dict,
    ) -> dict:
        """The outputs a study with ``analysis`` gives, with units, from
        the backend (``declared_outputs``), to fix in its ``job.yaml``.

        Raises:
            QueueError: For a malformed analysis, one that cannot be
                loaded or declared, or a backend that runs none.
        """
        from .analysis import spec_problems

        if analysis:
            problems = spec_problems(analysis)
            if problems:
                raise QueueError("; ".join(problems))
        declare = getattr(self.backend, "declared_outputs", None)
        if declare is None:
            if analysis:
                raise QueueError(f"this backend runs no analyses ({task})")
            return {}
        try:
            return dict(
                declare(
                    task, {"analysis": analysis, "settings": settings}, campaign, files
                )
            )
        except Exception as exc:  # noqa: BLE001 -- the analysis' own message
            raise QueueError(f"{task}: {exc}") from exc

    def reanalyse(self, completed: Path, analysis: dict | None = None) -> dict:
        """Run a completed study's analysis again on its records, without
        solving: a better fit, or other arguments (``analysis`` replaces
        the study's own for this run, its outputs declared anew). The old
        outputs stay in ``result.json`` under ``analyses``. The study's
        status is its run's and does not change.

        Raises:
            QueueError: For a study with no analysis given or kept, or
                one that is still running.
        """
        from .analysis import numbers

        completed = Path(completed)
        record = st.result_of(completed)
        if record.get("status") in ("", st.RUNNING, st.COMMITTING):
            raise QueueError(f"{completed.name} has not finished")
        job = load_job(completed, self.words)
        if analysis:
            files = {
                f.name: (completed / f.name).read_text("utf-8")
                for f in self.backend.files()
                if (completed / f.name).exists()
            }
            job.analysis = dict(analysis)
            job.declared_outputs = self._declared(
                job.task, analysis, job.settings, job.campaign, files
            )
        if not job.analysis:
            raise QueueError(f"{completed.name} has no analysis: give one")
        analyse = getattr(self.backend, "analyse", None)
        if analyse is None:
            raise QueueError("this backend runs no analyses")
        analysed = analyse(completed, job)
        record.setdefault("analyses", []).append(
            {
                "at": st.now(),
                "analysis": record.get("analysis") or {},
                **{
                    k: record.get(k)
                    for k in (
                        "values",
                        "judged",
                        "retry_with",
                        "message",
                        "analysis_ok",
                    )
                },
            }
        )
        record["analysis"] = dict(job.analysis)
        record["analysis_ok"] = bool(analysed.get("ok"))
        record["values"] = dict(analysed.get("values") or {})
        record["judged"] = dict(analysed.get("judged") or {})
        record["retry_with"] = analysed.get("retry_with")
        record.setdefault("outputs", {}).update(numbers(record["values"], self.backend))
        record["files"] = list(record.get("files") or []) + [
            p
            for p in analysed.get("pictures") or []
            if p not in record.get("files", [])
        ]
        state = "held" if analysed.get("ok") else "did not hold"
        outputs = record.get("outputs") or {}
        solved = (
            f"; {outputs.get('points_done')}/{outputs.get('points')} points solved"
            if "points" in outputs
            else ""
        )
        record["message"] = (
            f"{analysed.get('message', '')} (reanalysed {st.now()}: {state}){solved}"
        ).strip()
        st.write_json(completed / st.RESULT_FILE, st.finite(record), 30.0)
        if analysis:
            # Readers of its results (r) check against this declaration.
            st.write_text(completed / JOB_FILE, dump_yaml(job.to_raw(self.words)), 30.0)
        return analysed

    def prunable(self, older_than_days: float) -> list[Path]:
        """Completed runs older than ``older_than_days`` (by start) that may
        be archived. Kept, whatever their age: the latest run of every
        study, its latest successful run (what ``needs`` and ``r`` read),
        every run a kept sweep reuses points of, and anything still
        running."""
        import time as _time

        from .sweep import POINTS_FILE

        def when(path: Path) -> tuple:
            started = st.result_of(path).get("started_at") or started_key(path)[0]
            return (float(started), path.name)

        def lineage(path: Path) -> str:
            # A requeued copy (<id>_rN, requeued_from in its job.yaml) and
            # its original are one study; a slug that ends in _r2 is not.
            run_id = parse_completed(path.name)[0]
            try:
                requeued = load_job(path, self.words).raw.get("requeued_from")
            except Exception:  # noqa: BLE001
                requeued = None
            return re.sub(r"_r\d+$", "", run_id) if requeued else run_id

        runs = list(self.queue.completed())
        latest: dict[str, Path] = {}
        latest_done: dict[str, Path] = {}
        for path in runs:
            base = lineage(path)
            if base not in latest or when(path) > when(latest[base]):
                latest[base] = path
            if st.result_of(path).get("status") == st.DONE and (
                base not in latest_done or when(path) > when(latest_done[base])
            ):
                latest_done[base] = path
        keep = set(latest.values()) | set(latest_done.values())
        by_name = {p.name: p for p in runs}
        for path in list(keep):
            if (path / POINTS_FILE).is_file():
                try:
                    points = json.loads((path / POINTS_FILE).read_text("utf-8"))
                except (OSError, ValueError):
                    points = []
                for point in points:
                    source = str(point.get("reused_from") or "").split("/")[0]
                    if source in by_name:
                        keep.add(by_name[source])
        cutoff = _time.time() - older_than_days * 86400
        out = []
        for path in runs:
            record = st.result_of(path)
            if path in keep or record.get("status") in ("", st.RUNNING, st.COMMITTING):
                continue
            if when(path)[0] < cutoff:
                out.append(path)
        return sorted(out, key=started_key)

    def archive(self, runs: list[Path]) -> tuple[Path, list[str]]:
        """Move completed runs to ``out/archive/`` (nothing is deleted).
        Returns the archive folder and the runs that could not be moved
        (a file held open): the rest are moved all the same."""
        folder = self.out / "archive"
        folder.mkdir(parents=True, exist_ok=True)
        left = []
        for path in runs:
            try:
                _rename(Path(path), folder / Path(path).name, tries=30)
            except OSError as exc:
                left.append(f"{Path(path).name}: {exc}")
        return folder, left

    def add_blank(self, study: str = "", hold: bool = True, campaign: str = "") -> str:
        """Make a study from scratch: every field of the backend's blank
        study (``blank_files``), no template behind it. Its task is
        ``custom.<study>``. On hold by default, to be filled in before it
        is queued. Returns its id.

        Raises:
            QueueError: If the backend cannot make a blank study, or the
                campaign does not exist.
        """
        maker = getattr(self.backend, "blank_files", None)
        if maker is None:
            raise QueueError(
                f"this backend cannot make a {self.words.task} from scratch"
            )
        campaign = self._campaign_key(campaign)
        task = f"{CUSTOM}.{slug_name(study) or 'study'}"
        try:
            files = maker()
        except Exception as exc:  # noqa: BLE001 -- reported
            raise QueueError(
                f"a blank {self.words.task} cannot be made: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        queue = self.hold if hold else self.queue
        job = Job(
            id=queue.new_id(task),
            task=task,
            subject=CUSTOM,
            settings=dict(self.backend.default_settings(task)),
            checks=[],
            save=True,
            on_failure="abort",
            notes="",
            campaign=campaign,
            created=st.now(),
            generated_by="made from scratch in the GUI",
        )
        queue.add(job, files, self.words)
        return job.id

    def check_templates(
        self, summaries: dict[str, list[str]] | None = None
    ) -> dict[str, list[str]]:
        """Fill in every queueable study and check it, without queueing:
        ``{key: problems}`` ([] for one that would run).

        Each is generated into a scratch folder exactly as ``add`` would
        and checked the way the runner checks a study before it runs it
        (objects and the design built). A template that drifted
        -- a name the design no longer has, a target that does not build
        -- shows up here, not when someone queues it.
        """
        import tempfile

        found = {}
        catalog = self.backend.catalog()
        # What the backend could not make a study of at all (a template
        # it refused, an opt target without a name or with one used
        # twice): those are in no catalog entry, so they are listed here.
        refused = list(getattr(self.backend, "catalog_problems", []) or [])
        if refused:
            found[TEMPLATES_KEY] = refused
        with tempfile.TemporaryDirectory(prefix="qdo-check-") as tmp:
            scratch = FolderQueue(Path(tmp))
            for spec in catalog.tasks:
                try:
                    job_id = self.add(spec.key, queue=scratch)
                except QueueError as exc:
                    found[spec.key] = [str(exc)]
                    continue
                found[spec.key] = self.problems(
                    job_id, deep=True, folder=scratch.folder(job_id)
                )
                summary = getattr(self.backend, "targets_summary", None)
                if summaries is not None and summary is not None:
                    try:
                        summaries[spec.key] = list(summary(scratch.folder(job_id)))
                    except Exception:  # noqa: BLE001 -- a summary, not a check
                        summaries[spec.key] = []
                scratch.remove(job_id)
        return found

    def add_loop(
        self,
        spec: SequenceSpec,
        added_by: str = "",
        why: str = "",
        workspace=None,
        needs: list[str] | None = None,
    ) -> str:
        """Start a loop (a study sequence with ``repeat:``,
        ``engine/loop.py``). Returns its id (``L03``); its first study is
        queued at the end of the queue.

        Raises:
            QueueError: For an unknown study, or a loop that cannot judge
                when it is done.
        """
        from . import loop as lp

        catalog = self.backend.catalog()
        missing = [e.task for e in spec.entries if catalog.task(e.task) is None]
        if missing:
            raise QueueError(f"{spec.key}: unknown {self.words.task}(s) {missing}")
        try:
            return lp.start(
                self,
                spec,
                self._campaign_key(spec.campaign),
                added_by,
                why,
                workspace,
                needs=needs,
            )
        except lp.LoopError as exc:
            raise QueueError(str(exc)) from exc

    def add_sequence(
        self,
        spec: SequenceSpec,
        added_by: str = "",
        why: str = "",
        needs: list[str] | None = None,
    ) -> list[str]:
        """Queue every study of a study sequence under a fresh study sequence id.

        ``added_by`` and ``why`` go on each of its studies (``add``).

        All studies are made before any is queued, so one failing
        half-way leaves the queue as it was.
        """
        if spec.loop:
            raise QueueError(f"{spec.key} is a loop (repeat:): start it with add_loop")
        campaign = self._campaign_key(spec.campaign)
        catalog = self.backend.catalog()
        missing = [e.task for e in spec.entries if catalog.task(e.task) is None]
        if missing:
            raise QueueError(f"{spec.key}: unknown {self.words.task}(s) " f"{missing}")
        generated = []
        # Asked before the order lock: a backend in a worker may be busy
        # with a slow check, and the lock would keep every other add,
        # move and park waiting meanwhile.
        defaults = [self.backend.default_settings(e.task) for e in spec.entries]
        for entry in spec.entries:
            try:
                generated.append(_generate(self.backend, entry.task, campaign))
            except Exception as exc:  # noqa: BLE001
                raise QueueError(
                    f"{spec.key}: generating {entry.task} failed: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc
        generated = [
            (
                self._own_files(
                    files,
                    e.simulation_only,
                    None,
                    e.parameter_targets,
                ),
                by,
            )
            for e, (files, by) in zip(spec.entries, generated)
        ]
        # Declared before the lock, like the files: the analysis' module
        # is imported, and a refusal leaves the queue as it was.
        declared = [
            self._declared(e.task, e.analysis, {**d, **e.settings}, campaign, files)
            for e, (files, _), d in zip(spec.entries, generated, defaults)
        ]
        # Id and folders under one lock: a sequence queued elsewhere at
        # the same moment (GUI and agent) never gets the same sNN.
        with st.order_guard():
            ids: list[str] = []
            try:
                sequence_id = self.queue.next_sequence_id()
                for n, (entry, (files, by), default, outs) in enumerate(
                    zip(spec.entries, generated, defaults, declared), 1
                ):
                    spec_t = catalog.task(entry.task)
                    assert spec_t is not None  # unknown tasks were refused above
                    # What it uses: by default every earlier study of the
                    # sequence that writes back.
                    uses = (
                        entry.needs
                        if entry.needs is not None
                        else tuple(
                            k for k, e in enumerate(spec.entries[: n - 1], 1) if e.save
                        )
                    )
                    job = Job(
                        id=self.queue.new_id(entry.task, sequence_id, spec.key),
                        task=entry.task,
                        subject=spec_t.subject,
                        settings={**default, **entry.settings},
                        analysis=dict(entry.analysis or {}),
                        declared_outputs=outs,
                        needs_named={
                            spec.entries[k - 1].name: ids[k - 1]
                            for k in uses
                            if spec.entries[k - 1].name
                        },
                        checks=list(entry.checks or []),
                        save=entry.save or False,
                        on_failure=entry.on_failure or "abort",
                        needs=[ids[k - 1] for k in uses]
                        # Studies queued before the sequence (another
                        # sequence's, a loop) it waits for: every entry.
                        + [x for x in needs or [] if x],
                        notes=entry.notes,
                        added_by=added_by,
                        why=why,
                        sequence={"id": sequence_id, "name": spec.key, "entry": n},
                        campaign=campaign,
                        created=st.now(),
                        generated_by=by,
                        simulation_only=bool(entry.simulation_only),
                    )
                    self.queue.add(job, files, self.words)
                    ids.append(job.id)
            except BaseException:
                # All or nothing: take back what was queued (to removed/).
                for job_id in ids:
                    try:
                        self.queue.remove(job_id)
                    except QueueError:
                        pass  # claimed by a runner meanwhile; it runs
                raise
        return ids

    # -- study sequence templates ----------------------------------------

    @property
    def sequence_dir(self) -> Path | None:
        """Where study sequence files live (None: the backend keeps none)."""
        folder = getattr(self.backend, "sequence_dir", None)
        return Path(folder) if folder else None

    def sequence_raw(self, key: str) -> dict:
        """A study sequence as its file's mapping, to edit: the file as
        written, or for one built in code, its studies spelled out.

        Raises:
            QueueError: If there is no such study sequence.
        """
        # The file first (a template saved a moment ago is there before
        # every catalog -- a worker's may be a poll old -- has it), unless
        # the adapter's code defines one by that name: the catalog uses
        # that one, so the editor must too.
        folder = self.sequence_dir
        path = folder / f"{key}.yaml" if folder is not None else None
        if path is not None and path.is_file() and not self.sequence_from_code(key):
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return raw
        spec = self.backend.catalog().sequence(key)
        if spec is None:
            raise QueueError(f"no {self.words.sequence} {key!r}")
        if spec.source and Path(spec.source).is_file():
            raw = yaml.safe_load(Path(spec.source).read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return raw
        from .loop import entry_raw, repeat_raw

        out: dict[str, Any] = {"name": spec.label, "why_ordered": spec.why_ordered}
        if spec.loop:
            out["repeat"] = repeat_raw(spec.loop)
        else:
            out["studies"] = studies = []
            for entry in spec.entries:
                item = {k: v for k, v in entry_raw(entry, []).items() if v != ""}
                if entry.needs is not None:  # [] waits for nothing
                    item["needs"] = list(entry.needs)
                if entry.on_failure:
                    item["on_failure"] = entry.on_failure
                studies.append(item)
        if spec.campaign:
            out["campaign"] = spec.campaign
        return out

    def sequence_from_code(self, key: str) -> bool:
        """Whether study sequence ``key`` is built in the adapter's code
        (the catalog takes it over a file of the same name)."""
        spec = self.backend.catalog().sequence(key)
        return spec is not None and not spec.source

    def rename_sequence(self, key: str, new: str) -> Path:
        """Rename study sequence template ``key``'s file to ``new``.

        Raises:
            QueueError: For a bad name, one in use, a template built in
                code, or no such file.
        """
        folder = self.sequence_dir
        if folder is None:
            raise QueueError(f"this project keeps no {self.words.sequence} files")
        try:
            check_sequence_key(new)
        except SequenceError as exc:
            raise QueueError("; ".join(exc.problems)) from exc
        path, target = folder / f"{key}.yaml", folder / f"{new}.yaml"
        if not path.is_file():
            raise QueueError(f"{key!r} has no file in {folder.name}/ to rename")
        code = self.backend.catalog().sequence(new)
        if target.exists() or (code is not None and not code.source):
            raise QueueError(f"{new!r} is taken; pick another file name")
        try:
            os.rename(path, target)  # refuses one made meanwhile
        except OSError as exc:
            raise QueueError(f"{path.name} could not be renamed: {exc}") from exc
        return target

    def sequence_text(self, key: str) -> str:
        """The file of study sequence template ``key`` as it is ("" when
        it has none)."""
        folder = self.sequence_dir
        path = folder / f"{key}.yaml" if folder and key else None
        return path.read_text("utf-8") if path and path.is_file() else ""

    def save_sequence(self, key: str, raw: dict, overwrite: bool = False) -> Path:
        """Write a study sequence template (``study_sequences/<key>.yaml``).

        Its studies must be ones the project can queue and its campaign
        (if any) must exist.

        Raises:
            QueueError: Saying what is wrong; nothing is written then.
        """
        folder = self.sequence_dir
        if folder is None:
            raise QueueError(f"this project keeps no {self.words.sequence} files")
        catalog = self.backend.catalog()
        tasks = [
            (
                str(item.get(self.words.task) or item.get("task") or "")
                if isinstance(item, dict)
                else str(item)
            )
            for item in raw.get("studies") or []
        ]
        unknown = sorted({t for t in tasks if t and catalog.task(t) is None})
        if unknown:
            raise QueueError(f"unknown {self.words.task}(s): {', '.join(unknown)}")
        if raw.get("campaign"):
            self._campaign_key(str(raw["campaign"]))
        try:
            check_sequence_key(key)
        except SequenceError as exc:
            raise QueueError("; ".join(exc.problems)) from exc
        # Every template has its own name: the GUI and the queue show it.
        # The files are read afresh (a worker's catalog may lag a save
        # made a moment ago); the code's templates come from the catalog.
        label = str(raw.get("name") or key)
        on_disk, _ = load_sequence_dir(folder, self.words)
        others = [s for s in catalog.sequences if not s.source] + on_disk
        clash = next(
            (s for s in others if s.key != key and s.label == label),
            None,
        )
        if clash is not None:
            raise QueueError(
                f"the name {label!r} is taken by {clash.key!r}; give this "
                f"{self.words.sequence} a name of its own"
            )
        code = catalog.sequence(key)
        if code is not None and not code.source:
            raise QueueError(
                f"{key!r} is built in the adapter's code; save it under " "another name"
            )
        try:
            return save_sequence(folder, key, raw, self.words, overwrite)
        except SequenceError as exc:
            raise QueueError("; ".join(exc.problems)) from exc
        except OSError as exc:
            raise QueueError(f"{key}.yaml could not be written: {exc}") from exc

    def _campaign_key(self, key: str) -> str:
        """``key`` normalised, refused unless the campaign exists."""
        if not key:
            return ""
        problems = cp.problems_of(self.root, key)
        if problems:
            raise QueueError(problems[0])
        return cp.check_key(key)


def open_project(ref: str | Path) -> Project:
    """The project an ``orchestrator.py`` (or ``file.py:factory``) defines."""
    ref = str(ref)
    if ref.endswith(".py") or ":" not in ref.replace(":\\", "").replace(":/", ""):
        target, factory = ref, "make_backend"
    else:
        target, factory = ref.rsplit(":", 1)
    if not target.endswith(".py"):
        # A dotted module (``qdesignoptimizer.orchestrator.backends.fake``).
        return Project(load_backend(f"{target}:{factory}", Path.cwd()))
    path = Path(target).resolve()
    return Project(load_backend(f"{path.name}:{factory}", path.parent))


def _generate(backend, task: str, campaign: str) -> tuple[dict[str, str], str]:
    """A backend's files for a new study: for a campaign's study with
    that campaign's values (a template's ``=v[...]``), when the backend
    takes one."""
    if campaign:
        return backend.generate(task, campaign=campaign)
    return backend.generate(task)
