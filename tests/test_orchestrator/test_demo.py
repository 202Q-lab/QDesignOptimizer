"""The demo backend and the demo project in
tutorials/example_simulation_orchestrator/demo/."""

from pathlib import Path

from qdesignoptimizer.orchestrator.backends.demo import DemoBackend
from qdesignoptimizer.orchestrator.engine import state as st
from qdesignoptimizer.orchestrator.engine.project import Project
from qdesignoptimizer.orchestrator.engine.runner import Runner
from qdesignoptimizer.orchestrator.engine.workspace import find_adapters

_DEMO = (
    Path(__file__).resolve().parents[2]
    / "tutorials"
    / "example_simulation_orchestrator"
    / "demo"
)


def test_the_demo_folder_opens_every_project():
    found = [Path(f).parents[1].name for f in find_adapters(_DEMO)]
    assert found == ["chip_qdo"]


def test_a_demo_sequence_runs_and_writes_back(tmp_path):
    project = Project(DemoBackend(tmp_path, ("R1", "R2")))
    catalog = project.backend.catalog()
    assert {t.key for t in catalog.tasks} == {
        "R1.frequency",
        "R1.linewidth",
        "R2.frequency",
        "R2.linewidth",
    }
    ids = project.add_sequence(catalog.sequence("tune_R1"))
    assert project.job(ids[0]).settings == {}  # no waiting: conftest
    assert Runner(project).run().status == st.FINISHED
    assert project.backend.store_values()["R1_value"] == 1.0


def test_the_qdo_demo_runs_a_sequence_on_the_dummy_solver(tmp_path):
    """chip_qdo end to end, in a copy and with 0 s solves: real QDO
    files queued, three dummy iterations, the tuned values written back
    and the targets hit."""
    import shutil

    from qdesignoptimizer.orchestrator.engine.workspace import open_workspace

    root = tmp_path / "chip_qdo"
    shutil.copytree(
        _DEMO / "chip_qdo",
        root,
        ignore=shutil.ignore_patterns(
            "out", "design_variables.json", "*.meta.json", "campaigns"
        ),
    )
    workspace = open_workspace([root], isolate=True)
    try:
        (project,) = workspace.projects.values()
        catalog = project.backend.catalog()
        assert {t.key for t in catalog.tasks} >= {"R1.frequency"}
        ids = project.add_sequence(catalog.sequence("tune_R1"))
        for job_id in ids:
            assert project.problems(job_id, deep=True) == []
        final = Runner(workspace).run()
        assert final.status == st.FINISHED, final.message
        store = project.backend.store_values()
        assert store["design_var_length_resonator_R1"] != "4000.0 um"
        assert store["design_var_coupl_length_resonator_R1_tee"] != ("500.0 um")
        for path in project.queue.completed():
            assert st.result_of(path)["checks"]["on_target"]["ok"]
    finally:
        workspace.close()


def test_the_qdo_demo_loop_tunes_r1s_linewidth(tmp_path):
    """chip_qdo's study_sequences/tune_R1_kappa_loop.yaml on the dummy
    solver: kappa 0.5 MHz at 500 um (-17%), two steps, then within 1%."""
    import shutil

    from qdesignoptimizer.orchestrator.engine import loop as lp
    from qdesignoptimizer.orchestrator.engine.workspace import open_workspace

    root = tmp_path / "chip_qdo"
    shutil.copytree(
        _DEMO / "chip_qdo",
        root,
        ignore=shutil.ignore_patterns(
            "out", "design_variables.json", "*.meta.json", "campaigns"
        ),
    )
    workspace = open_workspace([root], isolate=True)
    try:
        (project,) = workspace.projects.values()
        spec = project.backend.catalog().sequence("tune_R1_kappa_loop")
        assert spec is not None and spec.loop
        loop_id = project.add_loop(spec, why="demo", workspace=workspace)
        final = Runner(workspace).run()
        assert final.status == st.FINISHED, final.message
        state = lp.load(project, loop_id)
        assert state["status"] == lp.CONVERGED, state["message"]
        rounds = state["history"]
        assert rounds[0]["verdict"] == "not met"
        assert abs(rounds[0]["until"]["value"] - 0.5) < 0.01  # MHz
        assert rounds[-1]["verdict"] == lp.CONVERGED
        coupling = project.backend.store_values()[
            "design_var_coupl_length_resonator_R1_tee"
        ]
        assert coupling != "500.0 um"
    finally:
        workspace.close()


#: A project whose solver answers with a toy anticrossing: a filter
#: resonator RF1 falling by ``slope`` Hz per um through a readout at
#: ``f0``, the two split by 2 g where they cross (``Lc``).
_G_ADAPTER = """\
import json
from pathlib import Path

from qdesignoptimizer.orchestrator.backends.demo import DemoBackend

ROOT = Path(__file__).resolve().parents[1]


def make_backend():
    store = ROOT / "store.json"
    if not store.exists():
        store.write_text(json.dumps({"RF1_value": "8000um"}), encoding="utf-8")
    backend = DemoBackend(ROOT, ("RF1",))
    backend.toy = {
        "var": "RF1_value",
        "Lc": 8222.8,
        "g": 12.16e6,
        "slope": 0.8645e6,
        "f0": 7.0e9,
        "noise": 2.0e4,
    }
    backend.params = {"RO1_RF1_g": 11.795e6}
    backend.specs = {"RO1_RF1_g": {"tolerance": 0.05, "unit": "Hz"}}
    return backend
"""

#: The filter's length stepped through the crossing, g fitted to it.
_G_SWEEP = """\
version: 1
name: Sweep the filter through the readout, fit g
why_ordered: one study; a sweep writes nothing back
studies:
- study: RF1.frequency
  settings:
    sweep:
      RF1_value: [8167um, 8187um, 8207um, 8217um, 8227um, 8237um, 8257um, 8277um]
  checks: []
  save: false
  analysis:
    function: qdesignoptimizer.orchestrator.analyses:anticrossing
    args: {var: RF1_value, near: 7.0e9, output: RO1_RF1_g}
"""


def test_a_sweep_through_an_anticrossing_fits_g_and_reports_it(tmp_path, monkeypatch):
    """A sweep study with the ``anticrossing`` analysis, end to end on a
    toy anticrossing: eight points, g fitted within its target's 5%,
    nothing written back, and a report of it."""
    from qdesignoptimizer.orchestrator.engine import report as rp
    from qdesignoptimizer.orchestrator.engine.workspace import open_workspace

    monkeypatch.setenv("QDO_DEMO_SOLVE_SECONDS", "0")
    root = tmp_path / "chip_g"
    (root / "simulations").mkdir(parents=True)
    (root / "simulations" / "orchestrator.py").write_text(_G_ADAPTER, "utf-8")
    (root / "study_sequences").mkdir()
    (root / "study_sequences" / "g_sweep.yaml").write_text(_G_SWEEP, "utf-8")
    workspace = open_workspace([root], isolate=True)
    try:
        (project,) = workspace.projects.values()
        spec = project.backend.catalog().sequence("g_sweep")
        assert spec is not None, project.backend.catalog_problems
        project.add_sequence(spec, why="a mocked g sweep")
        final = Runner(workspace).run()
        assert final.status == st.FINISHED, final.message
        (done,) = project.queue.completed()
        result = st.result_of(done)
        assert result["status"] == st.DONE, result
        assert len(list(done.glob("point_*"))) == 8
        g = result["outputs"]["RO1_RF1_g"]
        assert abs(g - 12.16e6) < 0.1e6  # the toy's, +3.1% of 11.795 MHz
        assert (done / "anticrossing.png").exists()
        # The sweep wrote nothing back.
        assert project.backend.store_values()["RF1_value"] == "8000um"
        runs = rp.collect(workspace, rp.default_selection(rp.completed_runs(workspace)))
        text = rp.full(runs, flow=False)
        assert "RO1_RF1_g" in text and "anticrossing" in text
    finally:
        workspace.close()
