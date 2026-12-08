"""The demo backend and the demo projects in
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
    assert found == ["chip_a", "chip_b", "chip_qdo"]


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
