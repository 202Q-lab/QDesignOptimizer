"""An in-process backend with no solver, for tests and the GUI demo.

Two subjects (``A``, ``B``), a ``calibrate`` and a ``measure`` task each,
and one study sequence. A study's own file is ``task.yaml``::

    value: 3.0         # output ``value``, proposed as <subject>_value
    fail: false        # true: the task raises
    on_target: true    # false: the ``on_target`` check fails
    step: 0.0          # not used by the engine; kept for edits
    fail_above: [A_value, 5.0]  # raises when that variable is past it
    anticrossing: {...}  # two modes that cross, for a swept study

``settings: {seconds: 2}`` makes a study take that long (GUI demo).
The store is ``store.json`` in the project folder; ``design_variables
.json`` in a study folder holds only what that study sets, the rest
pulled from the store when it starts -- the QDO backend's rule.

A demo project is one file::

    from pathlib import Path
    from qdesignoptimizer.orchestrator.backends.fake import FakeBackend
    def make_backend():
        return FakeBackend(Path(__file__).parent)
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import yaml

from ..engine.analysis import (
    ITERATIONS_FILE,
    analyse_folder,
    declare,
    parse_tolerance,
    read_records,
    store_units,
)
from ..engine.backend import (
    Catalog,
    CheckResult,
    FileSpec,
    SequenceEntry,
    SequenceSpec,
    StepResult,
    SubjectSpec,
    TaskSpec,
    Words,
)
from ..engine.imports import imported
from ..engine.job import dump_yaml
from ..engine.resolve import fill
from ..engine.sequence import load_sequence_dir
from ..engine.sweep import points as sweep_points
from ._store import (
    SwitchableStore,
    read_json,
    record_writes,
    sources_text,
    update_json,
    uses_job_store,
)

TASK_FILE, VARIABLES = "task.yaml", "design_variables.json"
PARAMS = "parameter_targets.yaml"
_TASK_KEYS = {"value", "fail", "on_target", "step", "anticrossing", "fail_above"}


class FakeBackend(SwitchableStore):
    """See the module docstring."""

    name = "fake"
    words = Words()
    store_file_name = "store.json"

    def __init__(self, root: Path):
        self.root = Path(root)
        self.store_path = self.root / "store.json"
        if not self.store_path.exists():
            self.root.mkdir(parents=True, exist_ok=True)
            self.store_path.write_text(
                json.dumps({"A_value": 0.0, "B_value": 0.0}), encoding="utf-8"
            )
        self.calls: list[tuple[str, str]] = []
        self.fail_commit = False
        #: Parameter targets and their specs (tests set them), for
        #: judging an analysis' outputs.
        self.params: dict[str, Any] = {}
        self.specs: dict[str, dict] = {}
        #: A toy anticrossing every study solves when its task.yaml has
        #: none (tests of loops, whose studies are generated).
        self.toy: dict | None = None

    @property
    def default_store(self) -> Path:
        return self.store_path

    @property
    def project_root(self) -> Path:
        return self.root

    @property
    def out_dir(self) -> Path:
        return self.root / "out"

    @property
    def sequence_dir(self) -> Path:
        """Study sequence files, as the QDO backend keeps them."""
        return self.root / "study_sequences"

    def catalog(self) -> Catalog:
        catalog = Catalog(
            tasks=[
                TaskSpec(f"{s}.{kind}", s, f"{s} {kind}", family=kind, minutes=0.1)
                for s in ("A", "B")
                for kind in ("calibrate", "measure")
            ],
            sequences=[
                SequenceSpec(
                    "full_A",
                    "Calibrate then measure A",
                    (
                        SequenceEntry("A.calibrate", save=True),
                        SequenceEntry("A.measure"),
                    ),
                    why_ordered="measure reads what calibrate wrote back",
                )
            ],
            subjects=[
                SubjectSpec("A", "Subject A"),
                SubjectSpec("B", "Subject B"),
            ],
        )
        files, self.catalog_problems = load_sequence_dir(self.sequence_dir, self.words)
        known = {c.key for c in catalog.sequences}
        catalog.sequences.extend(f for f in files if f.key not in known)
        return catalog

    #: The file of a study's own design values (``add --values``).
    values_file = VARIABLES
    #: The file of a study's own parameter targets (on top of ``params``).
    params_file = PARAMS

    @staticmethod
    def simulation_only(files: dict[str, str]) -> dict[str, str]:
        """Every target off: the fake judges nothing, so its files stay."""
        return dict(files)

    def files(self) -> list[FileSpec]:
        return [
            FileSpec(TASK_FILE, "Task", about="What the fake task does"),
            FileSpec(
                VARIABLES,
                "Design variables",
                optional=True,
                about="Design values for this study only",
            ),
            FileSpec(
                PARAMS,
                "Parameter targets",
                optional=True,
                about="Parameter targets for this study only; =... filled in at start",
            ),
        ]

    def settings_keys(self) -> set[str]:
        return {"seconds"}

    def code_files(self) -> list[Path]:
        """``code.py`` in the project, when there is one, with what it
        imports (tests)."""
        path = self.root / "code.py"
        return sorted(imported([path]).files) if path.exists() else []

    def code_names(self) -> dict[str, str]:
        """The name each of ``code_files`` is imported by."""
        found = imported([self.root / "code.py"]).files
        return {str(p): name for p, name in found.items()}

    def reload(self) -> None:
        self.calls.append(("reload", ""))

    def check_names(self) -> set[str]:
        return {"on_target"}

    def default_settings(self, task: str) -> dict:
        return {}

    def generate(self, task: str, campaign: str = "") -> tuple[dict[str, str], str]:
        del campaign  # its files have no values to fill in
        self.calls.append(("generate", task))
        body = {"value": 1.0, "fail": False, "on_target": True, "step": 0.0}
        return (
            {TASK_FILE: dump_yaml(body, f"fake task {task}")},
            f"fake study {task}",
        )

    @uses_job_store
    def check_folder(self, folder: Path, job, deep: bool) -> list[str]:
        problems = []
        try:
            data = (
                yaml.safe_load((Path(folder) / TASK_FILE).read_text(encoding="utf-8"))
                or {}
            )
        except FileNotFoundError:
            return [f"{TASK_FILE} is missing"]
        except yaml.YAMLError as exc:
            return [f"{TASK_FILE} is not valid YAML: {exc}"]
        bad = sorted(set(data) - _TASK_KEYS)
        if bad:
            problems.append(f"{TASK_FILE}: unknown key(s) {bad}")
        path = Path(folder) / VARIABLES
        if path.exists():
            try:
                partial = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                return problems + [f"{VARIABLES}: {exc}"]
            unknown = sorted(set(partial) - set(self.store_values()))
            if unknown:
                problems.append(f"{VARIABLES}: the project has no " f"{unknown}")
        return problems

    @uses_job_store
    def resolve_inputs(self, folder: Path, job) -> None:
        path = Path(folder) / VARIABLES
        partial = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        full = {**self.store_values(), **partial}
        path.write_text(json.dumps(full, indent=4), encoding="utf-8")
        params_path = Path(folder) / PARAMS
        own = (
            yaml.safe_load(params_path.read_text("utf-8")) or {}
            if params_path.exists()
            else {}
        )
        units = {k: (v or {}).get("unit") for k, v in self.specs.items()}
        base = {
            **self.parameter_targets(),
            **{
                k: x
                for k, x in own.items()
                if not (isinstance(x, str) and x.startswith("="))
            },
        }
        filled = fill(
            own,
            base,
            full,
            getattr(job, "results", {}) or {},
            getattr(job, "result_sources", {}) or {},
            units,
            units.get,
            PARAMS,
        )
        params_path.write_text(
            dump_yaml(
                {**self.parameter_targets(), **filled}, "parameter targets as run"
            ),
            encoding="utf-8",
        )

    def before_step(self, job) -> None:
        self.calls.append(("before_step", job.id))

    @uses_job_store
    def run(self, folder: Path, job) -> StepResult:
        self.calls.append(("run", job.id))
        if job.settings.get("seconds"):
            time.sleep(float(job.settings["seconds"]))
        data = (
            yaml.safe_load((Path(folder) / TASK_FILE).read_text(encoding="utf-8")) or {}
        )
        if data.get("fail"):
            raise RuntimeError(f"{job.task} failed as asked")
        variables = json.loads((Path(folder) / VARIABLES).read_text(encoding="utf-8"))
        if data.get("fail_above"):
            # A sweep point past a value fails (tests).
            from ..engine.units import parse_quantity

            name, limit = data["fail_above"]
            if parse_quantity(variables[name])[0] > float(limit):
                raise RuntimeError(f"{name} {variables[name]} is past {limit}")
        value = float(data.get("value", 1.0))
        key = f"{job.subject}_value"
        parameters = {"value": value, key: value}
        toy = data.get("anticrossing") or self.toy
        if toy:
            # Two modes through an anticrossing, and a spurious one: the
            # readout at f0, the filter falling with the swept variable.
            from ..engine.units import parse_quantity

            x = parse_quantity(variables[toy["var"]])[0]
            detuning = -float(toy["slope"]) * (x - float(toy["Lc"]))
            g = float(toy["g"])
            if toy.get("g_var"):
                # g in proportion to a coupling variable (a loop's step).
                g *= parse_quantity(variables[toy["g_var"]])[0] / float(toy["g_ref"])
            half = (detuning**2 / 4 + g**2) ** 0.5
            mid = float(toy["f0"]) + detuning / 2
            # Measurement noise (Hz), the same at the same point: a fit
            # with an error (an unresolved loop).
            half += float(toy.get("noise", 0.0)) * math.sin(7.3 * x)
            parameters.update(
                lower_freq=mid - half,
                upper_freq=mid + half,
                spurious_freq=float(toy.get("spur", 4.87e9)),
            )
        # One record per iteration (one here), for analyses.
        (Path(folder) / ITERATIONS_FILE).write_text(
            json.dumps(
                [
                    {
                        "iteration": 1,
                        "design_variables": variables,
                        "parameters": parameters,
                        "units": {
                            k: ("Hz" if k.endswith("_freq") else "") for k in parameters
                        },
                    }
                ],
                indent=2,
            ),
            encoding="utf-8",
        )
        return StepResult(
            outputs={
                "value": value,
                "on_target": bool(data.get("on_target", True)),
                "started_from": variables.get(key),
            },
            updates={key: value},
            message=f"value {value}",
        )

    @uses_job_store
    def unit_expressions(self, folder: Path, job) -> dict[str, Any]:
        """The ``=`` values of the study's parameter targets, for the
        engine to check before it runs."""
        path = Path(folder) / PARAMS
        own = (yaml.safe_load(path.read_text("utf-8")) or {}) if path.exists() else {}
        units = {k: (v or {}).get("unit") for k, v in self.specs.items()}
        found = [
            (f"{PARAMS}: {k}", x[1:], units.get(k))
            for k, x in own.items()
            if isinstance(x, str) and x.startswith("=")
        ]
        if not found and not job.settings.get("sweep"):
            return {}  # nothing to check: the store is not read
        return {
            "expressions": found,
            "p_units": units,
            "v_units": store_units(self.store_values(job.campaign or None)),
        }

    @uses_job_store
    def sweep_points(self, folder: Path, job) -> list[dict[str, str]]:
        """A started sweep study's points (``engine/sweep.py``)."""
        params_path = Path(folder) / PARAMS
        params = (
            yaml.safe_load(params_path.read_text("utf-8")) or {}
            if params_path.exists()
            else self.parameter_targets()
        )
        variables = json.loads((Path(folder) / VARIABLES).read_text("utf-8"))
        return sweep_points(
            job.settings["sweep"],
            params,
            variables,
            getattr(job, "results", {}) or {},
            {k: (v or {}).get("unit") for k, v in self.specs.items()},
            getattr(job, "result_sources", {}) or {},
        )

    def parameter_targets(self, campaign: str | None = None) -> dict[str, Any]:
        """The project's targets, with those of ``campaign`` on top (None:
        the campaign of the call under way)."""
        return {**self.params, **self.campaign_targets(campaign)}

    def parameter_specs(self) -> dict[str, dict]:
        return {k: dict(v) for k, v in self.specs.items()}

    def parameter_units(self, names=()) -> dict[str, str | None]:
        """Each parameter target's unit, for a loop's ``set:``."""
        del names
        return {k: (v or {}).get("unit") for k, v in self.specs.items()}

    def declared_outputs(
        self, task: str, entry: dict, campaign: str = "", files=None
    ) -> dict[str, dict]:
        """``value`` (dimensionless), and the outputs of the entry's
        analysis, declared with the store's units."""
        del task, files
        swept = (entry.get("settings") or {}).get("sweep")
        out = {} if swept else {"value": {"unit": "", "error": False}}
        if entry.get("analysis"):
            units = store_units(self.store_values(campaign or None))
            out.update(declare(entry["analysis"], units))
        return out

    def analyses(self) -> list[dict]:
        """The analyses a study can be given (``QDOBackend.analyses``)."""
        from ..engine.analysis import available

        return available(["qdesignoptimizer.orchestrator.analyses"])

    def analyse(self, folder: Path, job) -> dict[str, Any]:
        """Run the study's analysis on its ``iterations.json``, judged
        against the parameter targets with their specs' tolerances."""
        records = read_records(Path(folder))
        params_path = Path(folder) / PARAMS
        params = (
            yaml.safe_load(params_path.read_text("utf-8")) or {}
            if params_path.exists()
            else self.parameter_targets()
        )
        tolerances = {}
        for name, spec in self.specs.items():
            found = parse_tolerance(spec.get("tolerance"))
            if found:
                tolerances[name] = found
        return analyse_folder(
            Path(folder),
            job.analysis,
            job.declared_outputs,
            records,
            params,
            tolerances,
            {k: v.get("unit") for k, v in self.specs.items()},
        )

    def check(self, name: str, job, result: StepResult) -> CheckResult:
        if name == "on_target":
            ok = bool(result.outputs.get("on_target"))
            return CheckResult(ok, "" if ok else "off target")
        return CheckResult(False, f"no check named {name!r}")

    def commit(
        self, updates: dict[str, Any], campaign: str | None = None
    ) -> dict[str, Any]:
        """Write the values; return those that changed."""
        if self.fail_commit:
            raise PermissionError("store is locked")
        with self.store_of(campaign):
            return update_json(self.store_file, updates, allow_new=True)

    def store_values(self, campaign: str | None = None) -> dict[str, Any]:
        with self.store_of(campaign):
            return read_json(self.store_file)

    def note_commit(self, updates, previous, source) -> None:
        """Record which study wrote the values (``store.meta.json``)."""
        with self.store_of(source.get("campaign") or ""):
            record_writes(self.store_file, updates, previous, source)

    def value_sources(self, name: str, campaign: str | None = None) -> dict:
        """Which study last wrote each value of the optional file."""
        with self.store_of(campaign):
            return sources_text(self.store_file) if name == VARIABLES else {}

    def project_values(self, name: str, campaign: str | None = None):
        """The project's (or a campaign's) values a study's optional
        file overrides."""
        return self.store_values(campaign) if name == VARIABLES else None

    def describe(self, folder: Path, job) -> dict[str, Any]:
        return {"task": job.task, "settings": job.settings}
