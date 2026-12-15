"""The QDO backend on a tiny project made of real QDO objects (no Ansys).

Skipped when qdesignoptimizer is not importable.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

pytest.importorskip("qdesignoptimizer")

from qdesignoptimizer.orchestrator.backends.qdo import QDOBackend  # noqa: E402
from qdesignoptimizer.orchestrator.engine import state as st  # noqa: E402
from qdesignoptimizer.orchestrator.engine.project import Project  # noqa: E402
from qdesignoptimizer.orchestrator.engine.runner import Runner  # noqa: E402

RES = "resonator_x"
LENGTH = "design_var_length_resonator_x"
WIDTH = "design_var_width_x"


# A ministudy template is the MiniStudy alone. Its file, X_freq.yaml,
# makes it the study "freq" of template input X.
_STUDY = """
class: qdesignoptimizer.design_analysis_types:MiniStudy
args:
  qiskit_component_names: [res_x]
  port_list: []
  open_pins: []
  modes: [resonator_x]
  # A non-linear junction: QDO runs EPR, so the nonlinearity is measured.
  jj_setup:
    jj_res_x:
      rect: JJ_rect_res_x
      line: JJ_line_res_x
      Lj_variable: design_var_lj_x
      Cj_variable: design_var_cj_x
extra:
  grounded_pins: [[res_x, end]]
"""

# The project's opt targets, each named. A study takes those of its
# modes: two here, and not the one of another resonator.
_TARGETS = """
targets:
- name: x_freq
  helper: qdesignoptimizer.utils.optimization_targets:get_opt_target_res_freq_via_length
  args: {resonator: resonator_x}
- name: other_freq
  helper: qdesignoptimizer.utils.optimization_targets:get_opt_target_res_freq_via_length
  args: {resonator: resonator_other}
- name: x_nonlin
  target_param_type: nonlinearity
  involved_modes: [resonator_x, resonator_x]
  design_var: design_var_width_x
  design_var_constraint: {larger_than: 1um, smaller_than: 50um}
  prop_to: "v['design_var_width_x'] ** (-1.17)"
"""


class TinyProject:
    """One ministudy template, ``X.freq``, and the project's opt
    targets: a resonator frequency by its length (QDO's helper) and an
    explicit target with ``prop_to`` as an expression."""

    def __init__(self, root: Path):
        self.root = root
        self.design_variables_file = root / "design_variables.json"
        self.design_variables_file.write_text(
            json.dumps({LENGTH: "5000um", WIDTH: "10um", "design_var_gap": "5um"})
        )
        (root / "ministudies").mkdir()
        (root / "opt_targets").mkdir()
        (root / "ministudies" / "X_freq.yaml").write_text(_STUDY)
        (root / "opt_targets" / "resonators.yaml").write_text(_TARGETS)
        self.subjects = {"X": "Resonator X"}
        self.solved = []
        self.components = {"res_x": {"start", "end"}}

    def settings_keys(self):
        return {"iterations", "strict_modes"}

    def default_settings(self, task):
        return {"iterations": 1}

    def modes_checked(self, settings):
        return settings.get("strict_modes", True)

    def design(self):
        return SimpleNamespace(
            components={
                name: SimpleNamespace(pins={pin: {} for pin in pins})
                for name, pins in self.components.items()
            }
        )

    def parameter_targets(self):
        return {
            "resonator_x_freq": 5e9,
            "resonator_x_kappa": 1e6,
            "resonator_x_to_resonator_x_nonlin": 200e6,
        }

    def before_step(self):
        pass

    def solve(
        self,
        study,
        targets,
        folder,
        settings,
        design_variables,
        parameter_targets,
    ):
        self.solved.append(
            (study, targets, dict(design_variables), dict(parameter_targets))
        )
        moved = dict(design_variables)
        moved[LENGTH] = "5100um"  # tuned by a target
        moved["design_var_gap"] = "6um"  # not tuned: must not be saved
        base = Path(folder) / "run"
        Path(str(base) + "_design_variables.json").write_text(json.dumps(moved))
        return SimpleNamespace(
            save_path=str(base),
            optimization_results=[
                {"system_optimized_params": {"resonator_x_freq": 5.01e9}}
            ],
        )

    def on_target(self, analysis):
        return {"resonator_x_freq": (1e7, True)}


@pytest.fixture
def tiny(tmp_path):
    project = TinyProject(tmp_path)
    return project, Project(QDOBackend(project))


def _files(project, job_id):
    folder = project.queue.folder(job_id)
    return {p.name: p.read_text("utf-8") for p in folder.iterdir()}


def test_a_check_no_study_can_pass_is_said(tiny):
    made, project = tiny
    backend = project.backend
    # mode_identity is read off the study's own results too, so no
    # settings and no missing hook rule it out beforehand.
    assert backend.checks_off({}) == {}
    assert backend.checks_off({"strict_modes": False}) == {}
    made.modes_checked = None
    assert backend.checks_off({}) == {}


def test_generate_writes_the_two_files(tiny):
    _, project = tiny
    job_id = project.add("X.freq", save=True)
    files = _files(project, job_id)
    study = yaml.safe_load(files["ministudy.yaml"])
    assert study["class"].endswith(":MiniStudy")
    assert study["extra"] == {"grounded_pins": [["res_x", "end"]]}
    targets = yaml.safe_load(files["opt_targets.yaml"])["targets"]
    # The project's targets of this study's mode, by name; not the one
    # of another resonator.
    assert [t["name"] for t in targets] == ["x_freq", "x_nonlin"]
    # A helper's target is written out: every field plain, its formula an
    # expression, where it came from in made_by.
    assert "helper" not in targets[0]
    assert (
        targets[0]["made_by"]
        == f"get_opt_target_res_freq_via_length(resonator={RES!r})"
    )
    assert targets[0]["prop_to"] == f"1 / v['{LENGTH}']"
    assert targets[0]["involved_modes"] == [RES]
    assert targets[1]["prop_to"] == f"v['{WIDTH}'] ** (-1.17)"
    assert project.problems(job_id, deep=True) == []
    assert "job.yaml" in files and "study.yaml" not in files


def test_a_bad_edit_is_caught_before_the_run(tiny):
    _, project = tiny
    job_id = project.add("X.freq")
    path = project.queue.folder(job_id) / "opt_targets.yaml"
    path.write_text(
        path.read_text("utf-8").replace(f"v['{WIDTH}']", "v['design_var_typo']"),
        "utf-8",
    )
    problems = project.problems(job_id, deep=True)
    assert any("design_var_typo" in p for p in problems)
    (project.queue.folder(job_id) / "parameter_targets.yaml").write_text(
        "resonator_x_frq: 5e9\n"
    )
    assert any("resonator_x_frq" in p for p in project.problems(job_id))


def test_a_run_writes_back_only_what_a_target_tunes(tiny):
    qdo_project, project = tiny
    job_id = project.add("X.freq", save="always")
    project.queue.write_file(
        job_id, "parameter_targets.yaml", "resonator_x_freq: 4.9e9\n"
    )
    project.queue.write_file(
        job_id, "design_variables.json", json.dumps({WIDTH: "12um"})
    )
    final = Runner(project).run()
    assert final.status == st.FINISHED
    (done,) = project.queue.completed()
    rec = json.loads((done / "result.json").read_text("utf-8"))
    assert rec["status"] == "done"
    assert rec["committed"] == {LENGTH: "5100um"}
    store = json.loads(qdo_project.design_variables_file.read_text())
    assert store == {LENGTH: "5100um", WIDTH: "10um", "design_var_gap": "5um"}
    # what ran: the project's, with the folder's values on top
    _, _, ran_vars, ran_params = qdo_project.solved[0]
    assert ran_vars[WIDTH] == "12um" and ran_vars["design_var_gap"] == "5um"
    assert ran_params == {
        "resonator_x_freq": 4.9e9,
        "resonator_x_kappa": 1e6,
        "resonator_x_to_resonator_x_nonlin": 200e6,
    }
    written = yaml.safe_load((done / "parameter_targets.yaml").read_text())
    assert written == ran_params


@pytest.mark.parametrize("on_target", [True, False])
def test_a_value_on_target_as_it_is_holds(tiny, monkeypatch, on_target):
    made, project = tiny
    code = made.root / "kc_tiny_chip.py"
    code.write_text("PAD = 1\n", "utf-8")
    made.code_files = lambda: [code]
    project.set_values("", {LENGTH: "5200um"}, why="by hand")
    old = project.backend.value_codes("")[LENGTH]
    code.write_text("PAD = 2\n", "utf-8")
    solve = made.solve

    def holds(study, targets, folder, *rest):
        found = solve(study, targets, folder, *rest)
        # The optimizer writes the value it left as it was in its own form.
        values = {LENGTH: "5200.0 um", WIDTH: "10um"}
        path = Path(f"{found.save_path}_design_variables.json")
        path.write_text(json.dumps(values), "utf-8")
        return found

    monkeypatch.setattr(made, "solve", holds)
    verdict = {"resonator_x_freq": (0.0, on_target)}
    nonlin = {"resonator_x_to_resonator_x_nonlin": (0.0, True)}
    monkeypatch.setattr(made, "on_target", lambda analysis: {**verdict, **nonlin})
    before = project.store_values()
    project.add("X.freq", save="always")
    Runner(project).run()
    (done,) = project.queue.completed()
    result = st.result_of(done)
    assert result["status"] == "done" and not result["committed"]
    assert project.store_values() == before
    now = project.backend.value_codes("")[LENGTH]
    assert now == (result["code"] if on_target else old) and result["code"] != old


def test_a_study_with_no_target_only_simulates(tiny):
    qdo_project, project = tiny
    job_id = project.add("X.freq", save=True)
    project.queue.write_file(job_id, "opt_targets.yaml", "targets: []\n")
    assert project.problems(job_id, deep=True) == []
    before = qdo_project.design_variables_file.read_text()
    assert Runner(project).run().status == st.FINISHED
    (done,) = project.queue.completed()
    rec = json.loads((done / "result.json").read_text("utf-8"))
    assert rec["status"] == "done"
    assert rec["message"].startswith("simulation only: resonator_x_freq ")
    assert rec["outputs"]["simulation_only"] is True
    # nothing tuned, nothing written back
    assert not rec["committed"]
    assert qdo_project.design_variables_file.read_text() == before
    _, targets, *_ = qdo_project.solved[0]
    assert targets == []


def test_a_simulation_only_study_solves_once(tiny, monkeypatch):
    """Nothing tunes, so each further iteration would solve the same."""
    made, project = tiny
    asked = []
    solve = made.solve

    def keep(study, targets, folder, settings, *rest):
        asked.append(settings)
        return solve(study, targets, folder, settings, *rest)

    monkeypatch.setattr(made, "solve", keep)
    project.add("X.freq", {"iterations": 3})
    project.add("X.freq", {"iterations": 3}, simulation_only=True)
    Runner(project).run()
    assert [s["iterations"] for s in asked] == [3, 1]
    # And says so, where a reader looks: result.json, its message, study.log.
    done = sorted(project.queue.completed(), key=lambda f: f.name)
    notes = []
    for folder in done:
        rec = json.loads((folder / "result.json").read_text("utf-8"))
        notes.append(rec["outputs"].get("iterations_note"))
        if notes[-1]:
            assert notes[-1] in rec["message"]
            assert "not the 3 asked for" in (folder / "study.log").read_text("utf-8")
            assert "units" in rec["outputs"] and "solves" in rec["outputs"]
    assert sorted(map(bool, notes)) == [False, True]


def test_an_on_target_check_on_a_simulation_only_study_fails(tiny):
    _, project = tiny
    job_id = project.add("X.freq", checks=["on_target"], on_failure="continue")
    project.queue.write_file(job_id, "opt_targets.yaml", "targets: []\n")
    Runner(project).run()
    (done,) = project.queue.completed()
    rec = json.loads((done / "result.json").read_text("utf-8"))
    assert rec["status"] == "failed" and "no target to judge" in rec["message"]


def test_the_rebuilt_objects_are_what_ran(tiny):
    qdo_project, project = tiny
    project.add("X.freq")
    Runner(project).run()
    study, targets, *_ = qdo_project.solved[0]
    assert study.grounded_pins == [["res_x", "end"]]
    assert targets[0].design_var == LENGTH
    assert targets[1].prop_to({}, {WIDTH: 2.0}) == pytest.approx(2.0**-1.17)


def test_mode_identity_switched_off_fails_the_study(tiny):
    qdo_project, project = tiny
    project.add(
        "X.freq",
        save=True,
        checks=["mode_identity"],
        settings={"strict_modes": False},
        on_failure="continue",
    )
    Runner(project).run()
    (done,) = project.queue.completed()
    rec = json.loads((done / "result.json").read_text("utf-8"))
    assert rec["status"] == "failed" and "switched off" in rec["message"]
    store = json.loads(qdo_project.design_variables_file.read_text())
    assert store[LENGTH] == "5000um"


def _two_modes(*iterations, identified=None):
    """A qubit and its resonator, and the junction's participation in
    each mode per iteration: ``(in the qubit, in the resonator)``."""
    study = SimpleNamespace(
        modes=["qubit_1", "resonator_1"],
        jj_setup={"jj_q1": {"Lj_variable": "design_var_lj_qubit_1"}},
    )
    results = [
        {
            "eig_results": object(),
            "system_optimized_params": {
                "qubit_1_in_jj_q1_participation_ratio": in_qubit,
                "resonator_1_in_jj_q1_participation_ratio": in_resonator,
            },
        }
        for in_qubit, in_resonator in iterations
    ]
    return (
        SimpleNamespace(optimization_results=results, _identified_modes=identified),
        study,
    )


def test_the_modes_are_checked_by_where_the_junction_participates():
    from qdesignoptimizer.orchestrator.backends import qdo_record

    assert qdo_record.mode_identity(*_two_modes((0.95, 0.02), (0.9, 0.05))) == (
        True,
        [],
    )
    checked, swapped = qdo_record.mode_identity(*_two_modes((0.95, 0.02), (0.1, 0.8)))
    assert checked and swapped == [
        "iteration 2: the junction of qubit_1 participates more in the mode "
        "named resonator_1 (0.80) than in qubit_1 (0.10)"
    ]
    # No EPR analysis (a junction without its participations): only the
    # identification by fields can vouch for the names.
    assert qdo_record.mode_identity(*_two_modes((None, None))) == (False, [])
    assert qdo_record.mode_identity(
        *_two_modes((None, None), identified={"qubit_1": 0, "resonator_1": 1})
    ) == (True, [])
    # A study that solved no eigenmodes has no modes to check.
    analysis, study = _two_modes((0.9, 0.1))
    del analysis.optimization_results[0]["eig_results"]
    assert qdo_record.mode_identity(analysis, study) is None


@pytest.mark.parametrize(
    "shares, hook, status, said",
    [
        ((0.9, 0.05), None, "done", ""),
        ((0.1, 0.8), None, "failed", "modes mixed up: iteration 1"),
        # The project's own word does not outweigh a swap the study shows.
        ((0.1, 0.8), True, "failed", "modes mixed up: iteration 1"),
        ((None, None), None, "failed", "modes not checked"),
        ((None, None), True, "done", ""),
    ],
)
def test_mode_identity_is_read_off_the_study(tiny, shares, hook, status, said):
    qdo_project, project = tiny
    qdo_project.modes_checked = (lambda settings: True) if hook else None
    solve = qdo_project.solve

    def with_modes(study, *args):
        analysis = solve(study, *args)
        study.modes = ["qubit_1", "resonator_1"]
        study.jj_setup = {"jj_q1": {"Lj_variable": "design_var_lj_qubit_1"}}
        (result,) = analysis.optimization_results
        result["eig_results"] = object()
        if shares[0] is not None:
            result["system_optimized_params"].update(
                qubit_1_in_jj_q1_participation_ratio=shares[0],
                resonator_1_in_jj_q1_participation_ratio=shares[1],
            )
        return analysis

    qdo_project.solve = with_modes
    project.add("X.freq", checks=["mode_identity"], on_failure="continue")
    Runner(project).run()
    (done,) = project.queue.completed()
    rec = json.loads((done / "result.json").read_text("utf-8"))
    assert rec["status"] == status and said in rec["message"]
    assert rec["outputs"]["modes_checked"] is (shares[0] is not None)


def test_a_malformed_targets_file_is_a_problem_not_a_crash(tiny):
    _, project = tiny
    job_id = project.add("X.freq")
    project.queue.write_file(job_id, "opt_targets.yaml", "- a\n- b\n")
    problems = project.problems(job_id, deep=True)
    # Said plainly now, rather than as "cannot be checked: AttributeError".
    assert problems and "lists no targets" in problems[0]
    final = Runner(project).run()
    assert final.status == st.ERROR
    assert project.queue.ids() == [job_id]


# -- templates and names ---------------------------------------------------


def test_the_templates_are_the_catalog(tiny):
    _, project = tiny
    catalog = project.backend.catalog()
    (task,) = catalog.tasks
    assert task.key == "X.freq" and task.label == "Resonator X freq"
    assert task.family == "eigenmode"
    assert "ministudies/X_freq.yaml" in task.summary
    assert catalog.subjects[0].label == "Resonator X"


def test_a_misspelt_component_or_pin_is_caught(tiny):
    _, project = tiny
    job_id = project.add("X.freq")
    assert project.problems(job_id, deep=True) == []
    path = project.queue.folder(job_id) / "ministudy.yaml"
    text = path.read_text("utf-8")
    path.write_text(text.replace("- end", "- edn"), "utf-8")
    problems = project.problems(job_id, deep=True)
    assert any("has no pin 'edn'" in p and "did you mean end" in p for p in problems)
    path.write_text(text.replace("- res_x", "- res_y"), "utf-8")
    problems = project.problems(job_id, deep=True)
    assert any("no component 'res_y'" in p for p in problems)


def test_the_design_is_rebuilt_only_when_its_files_change(tiny, tmp_path):
    qdo_project, project = tiny
    calls = []
    original = qdo_project.design
    qdo_project.design = lambda: calls.append(1) or original()
    marker = tmp_path / "design.py"
    marker.write_text("x = 1")
    qdo_project.design_files = lambda: [marker]
    project.backend.design_names()
    project.backend.design_names()
    assert len(calls) == 1
    import os

    st_ = marker.stat()
    os.utime(marker, ns=(st_.st_atime_ns, st_.st_mtime_ns + 10**9))
    project.backend.design_names()
    assert len(calls) == 2


# -- templates with placeholders -------------------------------------------

# {r} is a value of template input X, so this makes one study for it: X.res.
_TEMPLATE = """
class: qdesignoptimizer.design_analysis_types:MiniStudy
args:
  qiskit_component_names: ["res_{r}"]
  port_list: []
  open_pins: []
  modes: ["resonator_{r}"]
  delta_f: "=p['resonator_{r}_kappa'] / 1e9"
extra:
  grounded_pins: [["res_{r}", end]]
"""

_TEMPLATE_TARGETS = """
targets:
- name: "{r}_kappa"
  helper: qdesignoptimizer.utils.optimization_targets:get_opt_target_res_kappa_via_coupl_length
  args: {resonator: "resonator_{r}", resonator_coupled_identifier: tee}
  tolerance: 0.05
"""


def _templates(
    qdo_project,
    ministudy=_TEMPLATE,
    targets=_TEMPLATE_TARGETS,
    stem="res",
):
    qdo_project.subjects = {"X": {"label": "Resonator X", "values": {"r": "x"}}}
    (qdo_project.root / "ministudies").mkdir(exist_ok=True)
    (qdo_project.root / "opt_targets").mkdir(exist_ok=True)
    (qdo_project.root / "ministudies" / f"{stem}.yaml").write_text(ministudy)
    (qdo_project.root / "opt_targets" / "res_kappa.yaml").write_text(targets)


def test_a_template_is_in_the_catalog_and_queues_filled_in(tiny):
    qdo_project, project = tiny
    _templates(qdo_project)
    task = project.backend.catalog().task("X.res")
    assert task is not None and task.label == "Resonator X res"
    job_id = project.add("X.res")
    files = _files(project, job_id)
    study = yaml.safe_load(files["ministudy.yaml"])
    assert study["args"]["qiskit_component_names"] == ["res_x"]
    # Filled in when it starts, from the targets it then runs with.
    assert study["args"]["delta_f"] == "=p['resonator_x_kappa'] / 1e9"
    assert study["extra"]["grounded_pins"] == [["res_x", "end"]]
    targets = {
        t["name"]: t for t in yaml.safe_load(files["opt_targets.yaml"])["targets"]
    }
    assert set(targets) == {"x_freq", "x_nonlin", "x_kappa"}
    assert "resonator='resonator_x'" in targets["x_kappa"]["made_by"]
    # An eigenmode study: the linewidth is a capacitance study's to
    # tune, so it is carried switched off and can be switched on.
    assert targets["x_kappa"]["active"] is False
    assert "active" not in targets["x_freq"]
    assert project.problems(job_id, deep=True) == []
    assert "ministudies/res.yaml" in project.job(job_id).generated_by
    # X_freq.yaml has no placeholders, but it is template input X's: it takes
    # the targets written for X as well.
    plain = project.add("X.freq")
    names = [
        t["name"]
        for t in yaml.safe_load(_files(project, plain)["opt_targets.yaml"])["targets"]
    ]
    assert sorted(names) == ["x_freq", "x_kappa", "x_nonlin"]


def test_template_problems_are_reported(tiny):
    qdo_project, project = tiny
    _templates(qdo_project, ministudy=_TEMPLATE.replace('"res_{r}"]', '"res_{q}"]'))
    project.backend.catalog()
    assert any("no template input sets" in p for p in project.backend.catalog_problems)
    with pytest.raises(Exception, match="no study 'X.res'"):
        project.add("X.res")
    # Two templates that make the same study.
    _templates(qdo_project, stem="freq")
    project.backend.catalog()
    assert any("X.freq is also defined" in p for p in project.backend.catalog_problems)
    # A header is not a MiniStudy.
    _templates(qdo_project, ministudy="study: {name: res}\n" + _TEMPLATE)
    project.backend.catalog()
    assert any("its inputs and its own" in p for p in project.backend.catalog_problems)


_MORE_TARGETS = """
targets:
- name: x_freq
  helper: qdesignoptimizer.utils.optimization_targets:get_opt_target_res_freq_via_length
  args: {resonator: resonator_x}
- helper: qdesignoptimizer.utils.optimization_targets:get_opt_target_res_freq_via_length
  args: {resonator: resonator_x}
"""


def _target_names(project, job_id):
    data = yaml.safe_load(_files(project, job_id)["opt_targets.yaml"])
    return [t["name"] for t in data["targets"]]


def test_opt_target_names_are_unique_in_the_project(tiny):
    qdo_project, project = tiny
    assert project.check_templates()["X.freq"] == []
    (qdo_project.root / "opt_targets" / "more.yaml").write_text(_MORE_TARGETS)
    project.backend.catalog()
    problems = project.backend.catalog_problems
    assert any(
        "target name 'x_freq' is also used in opt_targets/more.yaml" in p
        and "unique in the project" in p
        for p in problems
    )
    assert any("target 2 needs a name" in p for p in problems)
    # check-templates says so too, though they belong to no one study.
    assert problems == project.check_templates()["(templates)"]
    # Neither is used: the study still has each target once.
    assert _target_names(project, project.add("X.freq")) == [
        "x_freq",
        "x_nonlin",
    ]


def test_a_single_opt_targets_file_is_read_too(tiny):
    qdo_project, project = tiny
    (qdo_project.root / "opt_targets" / "resonators.yaml").rename(
        qdo_project.root / "opt_targets.yaml"
    )
    assert _target_names(project, project.add("X.freq")) == [
        "x_freq",
        "x_nonlin",
    ]


def _edit_targets(project, job_id, change):
    path = project.queue.folder(job_id) / "opt_targets.yaml"
    data = yaml.safe_load(path.read_text("utf-8"))
    change(data["targets"])
    path.write_text(yaml.safe_dump(data), "utf-8")


def test_a_target_is_judged_by_its_own_tolerance(tiny):
    qdo_project, project = tiny
    qdo_project.on_target = lambda analysis: {}  # the hook says nothing

    def loose(targets):
        targets[0]["tolerance"] = {"abs": 2.0e7}  # solved 10 MHz off
        targets[1]["active"] = False

    job_id = project.add("X.freq", save=True, checks=["on_target"])
    _edit_targets(project, job_id, loose)
    Runner(project).run()
    (done,) = project.queue.completed()
    rec = json.loads((done / "result.json").read_text("utf-8"))
    assert rec["status"] == "done" and rec["outputs"]["on_target"] is True
    # The switched-off target stays in the record, and did not run.
    kept = yaml.safe_load((done / "opt_targets.yaml").read_text("utf-8"))
    assert kept["targets"][1]["active"] is False
    built = qdo_project.solved[0][1]
    assert [t.design_var for t in built] == [LENGTH]

    def tight(targets):
        targets[0]["tolerance"] = 0.001  # relative: 5 MHz
        targets[1]["active"] = False

    again = project.add(
        "X.freq", save=True, checks=["on_target"], on_failure="continue"
    )
    _edit_targets(project, again, tight)
    Runner(project).run()
    (failed,) = (d for d in project.queue.completed() if d.name.endswith("_failed"))
    rec = json.loads((failed / "result.json").read_text("utf-8"))
    assert "off target: resonator_x_freq" in rec["message"]


def test_a_target_nobody_judges_is_not_on_target(tiny):
    qdo_project, project = tiny
    qdo_project.on_target = lambda analysis: {}  # it says nothing of them

    def only_one_judged(targets):
        targets[0]["tolerance"] = {"abs": 2.0e7}  # x_nonlin sets none

    job_id = project.add(
        "X.freq", save=True, checks=["on_target"], on_failure="continue"
    )
    _edit_targets(project, job_id, only_one_judged)
    Runner(project).run()
    (done,) = project.queue.completed()
    rec = json.loads((done / "result.json").read_text("utf-8"))
    assert rec["status"] == "failed"
    assert "not judged" in rec["message"]
    assert rec["outputs"]["unjudged"] == ["resonator_x_to_resonator_x_nonlin"]
    # Not written back: an unjudged study is not a tuned one.
    store = json.loads(qdo_project.design_variables_file.read_text())
    assert store[LENGTH] == "5000um"


def test_saving_a_family_study_adds_no_target_twice(tiny):
    qdo_project, project = tiny
    _templates(qdo_project)
    job_id = project.add("X.res")
    paths = project.backend.save_template(
        project.queue.folder(job_id), project.job(job_id), "copy"
    )
    # x_kappa is the project's "{r}_kappa": nothing new for opt_targets/.
    assert [p.name for p in paths] == ["X_copy.yaml"]
    names = _target_names(project, project.add("X.copy"))
    assert sorted(names) == ["x_freq", "x_kappa", "x_nonlin"]


def test_two_targets_with_one_name_once_filled_in_are_refused(tiny):
    qdo_project, project = tiny
    _templates(
        qdo_project,
        targets=_TEMPLATE_TARGETS.replace('"{r}_kappa"', '"{r}_freq"'),
    )
    with pytest.raises(Exception, match="called 'x_freq' once filled in"):
        project.add("X.res")


def test_a_bad_tolerance_is_a_problem(tiny):
    _, project = tiny
    job_id = project.add("X.freq")

    def bad(targets):
        targets[0]["tolerance"] = "close"

    _edit_targets(project, job_id, bad)
    assert any("tolerance" in p for p in project.problems(job_id, deep=True))


def test_save_as_template_round_trips(tiny):
    from qdesignoptimizer.orchestrator.app.queue_state import Bridge

    qdo_project, project = tiny
    job_id = project.add("X.freq")
    bridge = Bridge(project=project)
    text = bridge.save_as_template("queue", job_id, "freq_tpl")
    assert "ministudies" in text and "Add menu" in text
    # Kept with its template input, and nothing written to opt_targets/: the
    # study's targets are the project's already.
    assert (qdo_project.root / "ministudies" / "X_freq_tpl.yaml").exists()
    assert not (qdo_project.root / "opt_targets" / "X_freq_tpl.yaml").exists()
    assert project.backend.catalog().task("X.freq_tpl") is not None
    copy = project.add("X.freq_tpl")
    a = yaml.safe_load(_files(project, job_id)["ministudy.yaml"])
    b = yaml.safe_load(_files(project, copy)["ministudy.yaml"])
    assert a == b
    with pytest.raises(Exception, match="already exist"):
        bridge.save_as_template("queue", job_id, "freq_tpl")


# -- safeguards for a templates-only project --------------------------------


def test_a_template_can_take_names_from_the_project(tiny):
    qdo_project, project = tiny
    qdo_project.template_values = lambda: {"res": "res_x"}
    _templates(
        qdo_project,
        ministudy=_TEMPLATE.replace('["res_{r}"]', '["{res}"]'),
    )
    job_id = project.add("X.res")
    study = yaml.safe_load(
        (project.queue.folder(job_id) / "ministudy.yaml").read_text()
    )
    assert study["args"]["qiskit_component_names"] == ["res_x"]


def test_a_misspelt_mode_is_caught_with_a_suggestion(tiny):
    _, project = tiny
    job_id = project.add("X.freq")
    path = project.queue.folder(job_id) / "ministudy.yaml"
    path.write_text(path.read_text().replace("- resonator_x", "- resonatr_x"))
    problems = project.problems(job_id)  # the quick check
    assert any(
        "'resonatr_x' is the mode of no parameter target" in p
        and "did you mean resonator_x" in p
        for p in problems
    )


def test_a_mode_name_cut_short_is_caught(tiny):
    """``resonator`` is the start of ``resonator_x_freq``, yet no mode."""
    _, project = tiny
    job_id = project.add("X.freq")
    path = project.queue.folder(job_id) / "ministudy.yaml"
    path.write_text(path.read_text().replace("- resonator_x", "- resonator"))
    assert any(
        "'resonator' is the mode of no parameter target" in p
        for p in project.problems(job_id)
    )


def test_modes_are_read_exactly_off_qdo_parameter_names():
    from qdesignoptimizer.orchestrator.backends.qdo import _param_modes

    assert _param_modes(
        [
            "resonator_a_freq",
            "resonator_a_kappa",
            "qubit_b_charge_line_limited_t1",
            "qubit_b_to_resonator_a_nonlin",
            "qubit_c_in_jj1_participation_ratio",
            "pad_to_ground_capacitance",
        ]
    ) == {"resonator_a", "qubit_b", "qubit_c"}


def test_check_templates_names_a_broken_one_and_queues_nothing(tiny):
    qdo_project, project = tiny
    _templates(qdo_project, ministudy=_TEMPLATE.replace('["res_{r}"]', '["res_y"]'))
    found = project.check_templates()
    assert found["X.freq"] == []
    assert any("no component 'res_y'" in p for p in found["X.res"])
    assert project.queue.ids() == []


# -- rename a template; the pre-figures' values -----------------------------


def test_a_study_template_is_renamed_with_its_file(tiny):
    from qdesignoptimizer.orchestrator.backends.qdo_templates import TemplateError

    qdo_project, project = tiny
    assert project.backend.catalog().task("X.freq") is not None
    path = project.backend.rename_template("X.freq", "frequency")
    assert path.name == "X_frequency.yaml" and path.is_file()
    keys = [t.key for t in project.backend.catalog().tasks]
    assert "X.frequency" in keys and "X.freq" not in keys
    with pytest.raises(TemplateError, match="letters"):
        project.backend.rename_template("X.frequency", "bad name")
    (qdo_project.root / "ministudies" / "X_taken.yaml").write_text("x: 1")
    with pytest.raises(TemplateError, match="already exists"):
        project.backend.rename_template("X.frequency", "taken")


def test_pre_figures_build_the_chip_with_the_values_it_would_fetch(tiny, monkeypatch):
    from qdesignoptimizer.orchestrator.backends import qdo_preview

    qdo_project, project = tiny
    built = []
    original = qdo_project.design

    def design(variables=None):
        built.append(dict(variables or {}))
        return original()

    qdo_project.design = design
    monkeypatch.setattr(
        qdo_preview, "pictures", lambda *a, **k: [{"caption": "run", "components": []}]
    )
    monkeypatch.setattr(qdo_preview, "unbridged_note", lambda *a: None)
    job_id = project.add("X.freq")
    folder = project.queue.folder(job_id)
    (folder / "design_variables.json").write_text(json.dumps({"design_var_gap": "7um"}))
    (picture,) = project.backend.preview(folder)
    assert built[-1] == {LENGTH: "5000um", WIDTH: "10um", "design_var_gap": "7um"}
    assert "it would fetch now" in picture["caption"]
    assert "design_var_gap" in picture["caption"]


def test_a_capacitance_picture_is_built_with_its_render_kwargs(tiny, monkeypatch):
    """A capacitance study's ``render_qiskit_metal_kwargs`` change what
    the project's render function builds before its solve (turning the
    airbridges off, say): its picture is built with them when the
    project's ``design()`` takes them, and says so when it does not."""
    from types import SimpleNamespace

    from qdesignoptimizer.orchestrator.backends import qdo_preview

    qdo_project, project = tiny
    original = qdo_project.design
    built = []
    chained = SimpleNamespace(render_qiskit_metal_kwargs={"no_bridges": True})
    runs = [
        {"folder": "eigenmode"},
        {"folder": "capacitance/1", "study": chained},
        {"folder": "capacitance/2", "study": chained},
    ]

    def pictures(design, study, design_of=None, **kwargs):
        return [
            {
                "folder": r["folder"],
                "caption": r["folder"],
                "components": [],
                "design": design_of(r),
            }
            for r in runs
        ]

    monkeypatch.setattr(qdo_preview, "pictures", pictures)
    monkeypatch.setattr(qdo_preview, "unbridged_note", lambda *a: None)
    folder = project.queue.folder(project.add("X.freq"))

    def design(variables=None, **render_kwargs):
        built.append(render_kwargs)
        return original()

    qdo_project.design = design
    eigen, cap1, cap2 = project.backend.preview(folder)
    # Built once with them, for both studies that have them.
    assert built == [{}, {"no_bridges": True}]
    assert cap1["design"] is cap2["design"] is not eigen["design"]
    assert "rendered with {'no_bridges': True}" in cap1["caption"]
    assert "rendered with" not in eigen["caption"]

    def design(variables=None):
        return original()

    qdo_project.design = design
    _, cap1, _ = project.backend.preview(folder)
    assert "drawn without its render arguments" in cap1["caption"]


def test_each_run_is_drawn_with_the_render_arguments_qdo_renders_it_with():
    """As QDO: the eigenmode model with the MiniStudy's eigenmode
    arguments, a scattering study with its own over those, a capacitance
    study with its own alone."""
    from types import SimpleNamespace

    from qdesignoptimizer.orchestrator.backends.qdo import _render_kwargs

    ministudy = SimpleNamespace(
        render_qiskit_metal_eigenmode_kw_args={"bridges": False, "a": 1}
    )
    own = SimpleNamespace(render_qiskit_metal_kwargs={"a": 2})
    assert _render_kwargs(ministudy, {"folder": "eigenmode"}) == {
        "bridges": False,
        "a": 1,
    }
    assert _render_kwargs(ministudy, {"folder": "scattering/1", "study": own}) == {
        "bridges": False,
        "a": 2,
    }
    assert _render_kwargs(ministudy, {"folder": "capacitance/1", "study": own}) == {
        "a": 2
    }
    assert _render_kwargs(SimpleNamespace(), {"folder": "eigenmode"}) == {}


def test_a_campaign_study_is_filled_in_from_its_campaign_s_store(tiny, monkeypatch):
    """A template's ``=v[...]`` reads the values the study will run
    with: its campaign's, not the project's."""
    from qdesignoptimizer.orchestrator.backends import qdo as qdo_module

    _, project = tiny
    project.new_campaign("wide", "", own_store=True)
    store = project.campaign_store("wide")
    values = json.loads(store.read_text("utf-8"))
    store.write_text(json.dumps({**values, WIDTH: "20um"}), "utf-8")
    seen = []
    real = qdo_module.render

    def render(template, targets, p, v, given, **kwargs):
        seen.append(dict(v))
        return real(template, targets, p, v, given, **kwargs)

    monkeypatch.setattr(qdo_module, "render", render)
    project.add("X.freq", campaign="wide")
    project.add("X.freq")
    assert [s[WIDTH] for s in seen] == ["20um", "10um"]


def test_helper_arguments_read_exponent_numbers():
    """``1e-3`` is text to YAML; a helper is given the number."""
    from qdesignoptimizer.orchestrator.backends import qdo_files as qf

    target = qf.data_to_target(
        {
            "name": "f",
            "helper": "qdesignoptimizer.utils.optimization_targets:"
            "get_opt_target_res_freq_via_length",
            "args": {
                "resonator": "resonator_x",
                "design_var_constraint": {"larger_than": "1e-3", "smaller_than": "2um"},
            },
        }
    )
    assert target.design_var_constraint == {"larger_than": 1e-3, "smaller_than": "2um"}


def test_a_template_s_expression_uses_the_targets_as_the_study_starts(tiny):
    """A ministudy's ``=`` value is filled in when the study starts: a
    target changed while it waited is the one used."""
    qdo_project, project = tiny
    _templates(qdo_project)
    project.add("X.res", save=True)
    real = qdo_project.parameter_targets

    def changed():
        return {**real(), "resonator_x_kappa": 2e6}

    qdo_project.parameter_targets = changed  # after queueing, before the run
    Runner(project).run()
    (study, *_), *_ = qdo_project.solved
    assert study.delta_f == pytest.approx(2e6 / 1e9)
    (folder,) = project.queue.completed()
    ran = yaml.safe_load((folder / "ministudy.yaml").read_text("utf-8"))
    queued = yaml.safe_load((folder / "inputs" / "ministudy.yaml").read_text("utf-8"))
    assert ran["args"]["delta_f"] == pytest.approx(2e-3)
    assert queued["args"]["delta_f"] == "=p['resonator_x_kappa'] / 1e9"


def test_a_campaign_study_runs_against_its_campaign_s_parameter_targets(tiny):
    """A campaign's own target replaces the project's for its studies:
    in the targets the study ran against, in its ministudy's ``=``
    values, and in what a queued study is shown to override."""
    qdo_project, project = tiny
    _templates(qdo_project)
    project.new_campaign("wide_line")
    project.set_targets("wide_line", {"resonator_x_kappa": 2e6}, why="a wider line")
    in_campaign = project.add("X.res", campaign="wide_line")
    outside = project.add("X.res")
    backend = project.backend
    assert backend.project_values("parameter_targets.yaml", campaign="wide_line")[
        "resonator_x_kappa"
    ] == pytest.approx(2e6)
    assert backend.value_sources("parameter_targets.yaml", campaign="wide_line") == {
        "resonator_x_kappa": "set by campaign wide_line"
    }
    assert backend.value_sources("parameter_targets.yaml") == {}
    project_kappa = qdo_project.parameter_targets()["resonator_x_kappa"]
    assert project_kappa != pytest.approx(2e6)
    # A queued study is shown as it would run: with its campaign's target.
    shown = backend._study_in(  # pylint: disable=protected-access
        project.queue.folder(in_campaign)
    )
    assert shown.delta_f == pytest.approx(2e-3)
    shown = backend._study_in(  # pylint: disable=protected-access
        project.queue.folder(outside)
    )
    assert shown.delta_f != pytest.approx(2e-3)
    Runner(project).run()
    by_id = {f.name: f for f in project.queue.completed()}
    ran = {
        job_id: next(f for name, f in by_id.items() if name.startswith(job_id))
        for job_id in (in_campaign, outside)
    }
    text = (ran[in_campaign] / "parameter_targets.yaml").read_text("utf-8")
    assert "plus campaign wide_line's: ['resonator_x_kappa']" in text
    assert yaml.safe_load(text)["resonator_x_kappa"] == pytest.approx(2e6)
    study = yaml.safe_load((ran[in_campaign] / "ministudy.yaml").read_text("utf-8"))
    assert study["args"]["delta_f"] == pytest.approx(2e-3)
    other = yaml.safe_load((ran[outside] / "parameter_targets.yaml").read_text("utf-8"))
    assert other["resonator_x_kappa"] == pytest.approx(project_kappa)


# -- targets: their kind, the studies they are for, what a study gets --------


def _targets_text(**over) -> str:
    data = yaml.safe_load(_TARGETS)
    for name, keys in over.items():
        for target in data["targets"]:
            if target["name"] == name:
                target.update(keys)
    return yaml.safe_dump(data)


def test_a_misspelt_target_kind_is_refused_not_switched_off(tiny):
    qdo_project, project = tiny
    (qdo_project.root / "opt_targets" / "resonators.yaml").write_text(
        _targets_text(x_nonlin={"target_param_type": "nonlin"})
    )
    problems = " ".join(project.check_templates()["X.freq"])
    assert "'nonlin' is not one of QDO's kinds" in problems
    assert "nonlinearity" in problems


def test_only_in_and_not_in_keep_a_target_from_other_studies(tiny):
    qdo_project, project = tiny
    (qdo_project.root / "opt_targets" / "resonators.yaml").write_text(
        _targets_text(x_nonlin={"only_in": ["*.other_study"]})
    )
    files = _files(project, project.add("X.freq"))
    names = [t["name"] for t in yaml.safe_load(files["opt_targets.yaml"])["targets"]]
    assert names == ["x_freq"]
    assert "not here: x_nonlin -- left out: only_in/not_in" in files["opt_targets.yaml"]
    (qdo_project.root / "opt_targets" / "resonators.yaml").write_text(
        _targets_text(x_nonlin={"only_in": ["freq"]}, x_freq={"not_in": ["X.freq"]})
    )
    files = _files(project, project.add("X.freq"))
    names = [t["name"] for t in yaml.safe_load(files["opt_targets.yaml"])["targets"]]
    assert names == ["x_nonlin"]


def test_check_templates_lists_what_each_study_gets(tiny):
    qdo_project, project = tiny
    (qdo_project.root / "opt_targets" / "resonators.yaml").write_text(
        _targets_text(x_nonlin={"only_in": ["nothing"]})
    )
    summaries: dict = {}
    assert project.check_templates(summaries=summaries)["X.freq"] == []
    assert summaries["X.freq"][0] == "targets on: x_freq"
    assert "x_nonlin -- left out" in summaries["X.freq"][1]


def test_every_single_target_qdo_helper_is_written_out_exactly():
    from qdesignoptimizer.orchestrator.backends import qdo_files as qf

    base = "qdesignoptimizer.utils.optimization_targets:"
    for helper, args in [
        ("get_opt_target_qubit_freq_via_lj", {"qubit": "qubit_1"}),
        (
            "get_opt_target_qubit_anharmonicity_via_capacitance_width",
            {"qubit": "qubit_1"},
        ),
        ("get_opt_target_res_freq_via_length", {"resonator": "resonator_1"}),
        (
            "get_opt_target_res_kappa_via_coupl_length",
            {"resonator": "resonator_1", "resonator_coupled_identifier": "tee_1"},
        ),
        (
            "get_opt_target_res_qub_chi_via_coupl_length",
            {"qubit": "qubit_1", "resonator": "resonator_1"},
        ),
        (
            "get_opt_target_res_qub_chi_via_coupl_length_simple",
            {"qubit": "qubit_1", "resonator": "resonator_1"},
        ),
    ]:
        entry = {"name": "t", "helper": base + helper, "args": args, "tolerance": 0.05}
        out = qf.flatten(entry)
        assert out is not None, helper
        assert out["tolerance"] == 0.05 and out["name"] == "t"
        # It builds back to a target the study can use.
        (built,) = qf.entry_targets(out)
        (original,) = qf.entry_targets(entry)
        assert built.design_var == original.design_var
        assert list(built.involved_modes) == list(original.involved_modes)
    assert qf.flatten({"name": "t", "target_param_type": "freq"}) is None
    assert (
        "sqrt("
        in qf.flatten(
            {
                "name": "t",
                "helper": base + "get_opt_target_qubit_freq_via_lj",
                "args": {"qubit": "q"},
            }
        )["prop_to"]
    )


def test_the_queue_is_told_the_modes_and_design_variables_tuned(tiny):
    from qdesignoptimizer.orchestrator.app.queue_state import Bridge

    _, project = tiny
    job_id = project.add("X.freq", settings={"iterations": 3})
    folder = project.queue.folder(job_id)
    freq, nonlin = project.backend.targets_used(folder)
    assert (freq["name"], freq["kind"]) == ("x_freq", "freq")
    assert (freq["modes"], freq["design_var"]) == ([RES], LENGTH)
    assert (nonlin["modes"], nonlin["design_var"]) == ([RES, RES], WIDTH)
    # One switched off is not used; a helper entry says what it makes; one
    # that does not build is left to the study's own check.
    _edit_targets(project, job_id, lambda t: t[1].update(active=False))
    assert project.backend.targets_used(folder) == [freq]
    helper = "qdesignoptimizer.utils.optimization_targets:"
    helper += "get_opt_target_res_freq_via_length"
    _edit_targets(
        project,
        job_id,
        lambda t: t.__setitem__(
            slice(None),
            [
                {"name": "x_freq", "helper": helper, "args": {"resonator": RES}},
                {"name": "bad", "helper": helper, "args": {"nope": 1}},
            ],
        ),
    )
    assert project.backend.targets_used(folder) == [freq]
    # A sweep solves its points as they are: no target is used.
    swept = project.add("X.freq", settings={"sweep": {LENGTH: ["4900um", "5000um"]}})
    rows = {r["id"]: r for r in Bridge(project=project).snapshot()["rows"]}
    assert rows[job_id]["targets"] == [freq] and rows[swept]["targets"] == []
    assert rows[job_id]["swept"] == {}
    assert rows[swept]["swept"] == {LENGTH: "4900um, 5000um"}
    # The sweep and the iterations have their own places in the row.
    assert rows[swept]["settings"] == "" and rows[job_id]["iterations"] == 3
    assert project.backend.targets_used(project.queue.folder(swept))


# -- what the solve does, as the pictures, checks and queue say it -----------


def test_the_pin_editor_s_run_is_the_run_solved_by_its_folder():
    """The pin editor lists the MiniStudy's own run even when it solves no
    eigenmodes, and switched-off studies too: a run is matched to the one
    QDO solves by its folder, not by its place."""
    from qdesignoptimizer.orchestrator.backends.qdo import _pin_run_folder

    data = {
        "args": {
            "capacitance_matrix_studies": [
                {"class": "A", "args": {}, "active": False},
                {"class": "B", "args": {}},
                {"class": "C", "args": {}},
            ]
        }
    }
    chained = ["args", "capacitance_matrix_studies"]
    assert _pin_run_folder(data, {"path": ["args"]}) == "eigenmode"
    assert _pin_run_folder(data, {"path": [*chained, 0, "args"]}) is None
    assert _pin_run_folder(data, {"path": [*chained, 1, "args"]}) == "capacitance/1"
    assert _pin_run_folder(data, {"path": [*chained, 2, "args"]}) == "capacitance/2"


def test_the_queue_lists_the_simulations_that_run(tiny, tmp_path):
    """A switched-off capacitance study is not listed; a scattering study
    is, with its passes -- and not when no eigenmode is solved, which it
    needs."""
    _, project = tiny
    study = {
        "class": "qdesignoptimizer.design_analysis_types:MiniStudy",
        "args": {
            "modes": ["resonator_1"],
            "nbr_passes": 12,
            "capacitance_matrix_studies": [
                {"class": "x:ResonatorDecayIntoWaveguideStudy", "args": {}},
                {"class": "x:CapacitanceMatrixStudy", "args": {}, "active": False},
            ],
            "scattering_parameters_studies": [
                {"class": "x:S", "args": {"component_of_interest": "resonator_1"}},
                {"class": "x:S", "args": {"passes": 4}, "active": False},
            ],
        },
    }
    (tmp_path / "ministudy.yaml").write_text(yaml.safe_dump(study))
    summary = project.backend.simulations_summary(tmp_path)
    assert summary[0] == "HFSS eigenmode · 12 passes"
    assert summary[1].startswith("Q3D: ")
    assert summary[2:] == ["HFSS driven-modal: resonator_1 · 10 passes"]
    study["args"]["run_capacitance_studies_only"] = True
    (tmp_path / "ministudy.yaml").write_text(yaml.safe_dump(study))
    summary = project.backend.simulations_summary(tmp_path)
    assert len(summary) == 1 and summary[0].startswith("Q3D: ")


def test_a_scattering_study_is_checked_against_its_eigenmode_model():
    """The sweep starts from the eigenmode's mesh: each field of the model
    that differs is named."""
    from qdesignoptimizer.orchestrator.backends.qdo import _scattering_mismatches

    model = {
        "qiskit_component_names": ["a", "b"],
        "open_pins": [("a", "x")],
        "port_list": [("b", "p", 50)],
        "x_buffer_width_mm": 0.5,
        "y_buffer_width_mm": 0.5,
        "hfss_wire_bond_size": 2,
        "hfss_wire_bond_threshold": "300um",
        "hfss_wire_bond_offset": "0um",
    }
    same = SimpleNamespace(
        **{
            **model,
            "qiskit_component_names": ["b", "a"],
            # The impedance is no part of the geometry; 50.0 is 50 anyway.
            "port_list": [["b", "p", 50.0]],
        }
    )
    other = SimpleNamespace(
        **{**model, "open_pins": [], "x_buffer_width_mm": 0.6, "port_list": []}
    )
    study = SimpleNamespace(
        **model, modes=["r"], scattering_parameters_studies=[same, other]
    )
    found = _scattering_mismatches(study)
    assert len(found) == 3
    assert all(
        line.startswith("ministudy.yaml: scattering study 2: ") for line in found
    )
    assert {line.split(": ")[2].split(" ")[0] for line in found} == {
        "open_pins",
        "x_buffer_width_mm",
        "port_list",
    }
    study.run_capacitance_studies_only = True  # no sweep runs
    assert _scattering_mismatches(study) == []


def test_a_scattering_study_s_names_are_checked(tiny, monkeypatch):
    _, project = tiny
    backend = project.backend
    monkeypatch.setattr(backend, "design_names", lambda: {"a": {"x", "p"}, "b": {"p"}})
    sweep = SimpleNamespace(
        qiskit_component_names=["a", "c"],
        open_pins=[("a", "y")],
        port_list=[("b", "q", 50)],
    )
    study = SimpleNamespace(
        qiskit_component_names=["a"], scattering_parameters_studies=[sweep]
    )
    found = backend._name_problems(study)
    assert any("scattering study 1: no component 'c'" in p for p in found)
    assert any("scattering study 1: open_pins: a has no pin 'y'" in p for p in found)
    assert any("scattering study 1: port_list: b has no pin 'q'" in p for p in found)


def test_surface_participation_with_wire_bonds_is_refused(tiny, monkeypatch):
    """QDO's eigenmode solve stops on a component that renders wire bonds
    in a surface-participation study: the check says so first, reading
    the design as the eigenmode solve renders it."""
    _, project = tiny
    backend = project.backend

    def design(bonds):
        return SimpleNamespace(
            components={
                "q": SimpleNamespace(options={"hfss_wire_bonds": bonds}),
                "r": SimpleNamespace(options={}),
            }
        )

    study = SimpleNamespace(
        surface_properties=object(),
        modes=["q"],
        qiskit_component_names=["q", "r"],
        render_qiskit_metal_eigenmode_kw_args={},
    )
    monkeypatch.setattr(backend, "built_design", lambda: design(True))
    (problem,) = backend._surface_bridge_problems(study, {})
    assert "q renders wire bonds" in problem
    monkeypatch.setattr(backend, "built_design", lambda: design(False))
    assert backend._surface_bridge_problems(study, {}) == []
    # Text is on, as the solve reads it ("False" too): refused, as it would be.
    monkeypatch.setattr(backend, "built_design", lambda: design("False"))
    assert len(backend._surface_bridge_problems(study, {})) == 1
    study.surface_properties = None
    monkeypatch.setattr(backend, "built_design", lambda: design(True))
    assert backend._surface_bridge_problems(study, {}) == []
    # Built with the eigenmode's render arguments, when design() takes them.
    study.surface_properties = object()
    study.render_qiskit_metal_eigenmode_kw_args = {"no_bonds": True}
    built = []

    def build(variables=None, **kwargs):
        built.append(kwargs)
        return design(not kwargs.get("no_bonds"))

    monkeypatch.setattr(backend.project, "design", build, raising=False)
    assert backend._surface_bridge_problems(study, {}) == []
    assert built == [{"no_bonds": True}]
    # A design() that cannot take them: not known, so not refused.
    monkeypatch.setattr(
        backend.project, "design", lambda variables=None: design(True), raising=False
    )
    assert backend._surface_bridge_problems(study, {}) == []


def test_the_report_lists_the_scattering_run_and_its_passes(
    tiny, monkeypatch, tmp_path
):
    _, project = tiny
    sweep = SimpleNamespace(
        qiskit_component_names=["res_x"], component_of_interest="resonator_x", passes=6
    )
    study = SimpleNamespace(
        qiskit_component_names=["res_x"],
        modes=["resonator_x"],
        nbr_passes=9,
        capacitance_matrix_studies=[],
        scattering_parameters_studies=[sweep],
    )
    monkeypatch.setattr(project.backend, "_study_in", lambda folder: study)
    ran = project.backend.report_simulation(tmp_path)
    assert ran["runs"] == [
        "HFSS eigenmode",
        "HFSS driven-modal: resonator_x · 6 passes",
    ]
    assert ran["passes"] == 9


def test_solves_are_read_from_the_returned_ministudys_own_folder(tiny, monkeypatch):
    """A study whose returned analysis is of another MiniStudy than its
    first (its files in ``ministudy_<k>/``): how that one's solves
    converged and its capacitance kappa are reported, not the first's."""
    made, project = tiny
    solve = made.solve

    def elsewhere(study, targets, folder, *rest):
        analysis = solve(study, targets, folder, *rest)
        for where, delta in (("", 5.0), ("ministudy_1/", 0.1)):
            root = Path(folder) / f"{where}capacitance" / "1"
            root.mkdir(parents=True)
            (root / "passes_1.json").write_text(
                json.dumps({"passes": [1, 2], "delta": [None, delta], "limit": 0.5})
            )
            (root / "result_1.json").write_text(
                json.dumps({"mode": "resonator_x", "kappa_Hz": 1e5 + delta})
            )
        analysis.output_folder = str(Path(folder) / "ministudy_1")
        return analysis

    monkeypatch.setattr(made, "solve", elsewhere)
    project.add("X.freq", save=True)
    Runner(project).run()
    (done,) = project.queue.completed()
    outputs = json.loads((done / "result.json").read_text("utf-8"))["outputs"]
    assert list(outputs["solves"]) == ["ministudy_1/capacitance/1"]
    assert outputs["solves"]["ministudy_1/capacitance/1"]["converged"] is True
    assert outputs["unconverged"] == []
    assert outputs["resonator_x_capacitance_kappa"] == 1e5 + 0.1
