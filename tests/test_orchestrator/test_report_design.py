"""A report about the design first: its name, picture and purpose, its
design variables with the study that set each as a side note, one row
per qubit, and the studies after."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import pytest

from qdesignoptimizer.orchestrator.app.layout import _split_at_studies
from qdesignoptimizer.orchestrator.backends import qdo_report
from qdesignoptimizer.orchestrator.backends._store import readme_summary
from qdesignoptimizer.orchestrator.engine import report as rp
from qdesignoptimizer.orchestrator.engine.runner import Runner
from qdesignoptimizer.orchestrator.engine.workspace import Workspace

from .helpers import make_project
from .test_report import ADAPTER, _qdo_run

README = """# Two transmons and a coupler

Two qubits coupled through a tunable coupler,
tuned in partitions.

| A table | that is not the purpose |
| --- | --- |

More about it.
"""

# A 1x1 PNG.
PNG = base64.b64encode(
    bytes.fromhex(
        "89504e470d0a1a0a0000000d4948445200000001000000010806000000"
        "1f15c4890000000d49444154789c6360000002000154a24f5d0000000049454e44ae426082"
    )
).decode("ascii")


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    made = make_project(tmp_path / "p")
    (made.root / "orchestrator.py").write_text(ADAPTER, "utf-8")
    return made


def _wrote(project, values: dict, meta: dict) -> None:
    project.backend.store_path.write_text(json.dumps(values), "utf-8")
    (project.root / "store.meta.json").write_text(json.dumps(meta), "utf-8")


def _latest(value, task="Q1.readout", **more):
    return {
        "latest": {
            "value": value,
            "task": task,
            "sequence": "s001",
            "written": "2026-11-23 14:19:52",
            **more,
        }
    }


def test_the_name_and_purpose_are_the_readme_heading_and_first_paragraph(tmp_path):
    path = tmp_path / "README.md"
    assert readme_summary(path) == ("", "")
    path.write_text(README, "utf-8")
    assert readme_summary(path) == (
        "Two transmons and a coupler",
        "Two qubits coupled through a tunable coupler, tuned in partitions.",
    )


def test_the_design_is_the_store_with_who_wrote_each_value(project):
    _wrote(
        project,
        {"lj_qubit_1": "17.3 nH", "cj_qubit_1": "0fF", "width": "140um"},
        {
            "lj_qubit_1": _latest("17.3 nH"),
            "width": _latest("135um"),  # edited by hand since
        },
    )
    design = project.backend.report_design("")
    by_name = {v["name"]: v for v in design["variables"]}
    assert by_name["lj_qubit_1"]["written_by"]["task"] == "Q1.readout"
    assert not by_name["lj_qubit_1"]["edited"]
    assert by_name["cj_qubit_1"]["written_by"] == {}
    assert by_name["width"]["edited"]


def test_the_variables_table_puts_results_first_and_the_study_aside():
    design = {
        "project": "p",
        "_backend": None,
        "variables": [
            {"name": "design_var_cj_qubit_1", "value": "0fF", "written_by": {}},
            {
                "name": "design_var_lj_qubit_1",
                "value": "17.293636761726173 nH",
                "edited": False,
                "written_by": _latest(
                    "17.293636761726173 nH",
                    target=[
                        {
                            "parameter": "qubit_1_freq",
                            "target": 4.16e9,
                            "achieved": 4.1545e9,
                            "within_tolerance": True,
                        }
                    ],
                )["latest"],
            },
            {
                "name": "design_var_coupl_length_qubit_1_resonator_1",
                "value": "50.659um",
                "edited": True,
                "written_by": _latest(
                    "48um",
                    target=[
                        {
                            "parameter": "qubit_1_to_resonator_1_nonlin",
                            "target": 0.17e6,
                            "achieved": 0.144e6,
                            "within_tolerance": False,
                        }
                    ],
                )["latest"],
            },
        ],
    }
    columns, rows = rp.variables_table(design)
    cells = [dict(zip(columns, row)) for row in rows]
    # tuned first, by what they tune; a value no study wrote last
    assert [c["Design variable"] for c in cells] == [
        "lj_qubit_1",
        "coupl_length_qubit_1_resonator_1",
        "cj_qubit_1",
    ]
    lj, chi, cj = cells
    assert lj["Value"] == "17.294 nH"
    assert lj["Tuned for"] == "qubit_1_freq"
    assert lj["Reached when set"] == "4.1545e+09 (-0.13 %)"
    assert lj["Set by loop/study"] == "*Q1.readout · s001, 11-23 14:19*"
    assert chi["Reached when set"].endswith("✗")
    assert chi["Set by loop/study"].startswith("*edited since;")
    assert cj["Value"] == "0 fF" and cj["Tuned for"] == ""
    assert cj["Set by loop/study"] == "*fixed: no study tunes it*"


def test_the_report_opens_with_the_design_and_ends_with_the_studies(project):
    (project.root / "README.md").write_text(README, "utf-8")
    project.backend.report_design_picture = lambda campaign, title: {
        "png": PNG,
        "caption": f"{title}, drawn",
    }
    project.add(project.backend.catalog().tasks[0].key)
    Runner(project).run()
    workspace = Workspace([project])
    runs = rp.collect(workspace, rp.default_selection(rp.completed_runs(workspace)))

    folder = rp.write(project, runs, None)

    assert (folder / rp.DESIGN_PNG).read_bytes()[:4] == b"\x89PNG"
    for name in ("report.md", "report_brief.md"):
        text = (folder / name).read_text("utf-8")
        lines = text.splitlines()
        assert lines[0] == "# Two transmons and a coupler"
        order = [
            text.index("![Two transmons and a coupler](design.png)"),
            text.index("*Two transmons and a coupler, drawn*"),
            text.index("Two qubits coupled through"),
            text.index("## Design variables"),
            text.index("## Studies"),
            text.index(runs[0]["id"]),
        ]
        assert order == sorted(order)
    full = (folder / "report.md").read_text("utf-8")
    assert f"### Study: {runs[0]['id']}" in full and "**Status:** done" in full


def test_a_qubit_has_one_row_from_the_latest_study_that_wrote_it_back(tmp_path):
    def run(name, started, committed):
        made = _qdo_run(tmp_path / name)
        made.update(
            id=name, task=name, started=started, committed=committed, sequence={}
        )
        return made

    for name in ("old", "new_failed", "newer_failed"):
        (tmp_path / name).mkdir()
    runs = [
        run("new_failed", "2026-11-23 15:00", {}),
        run("old", "2026-11-23 13:00", {"design_var_lj_qubit_1": "14nH"}),
    ]
    made = qdo_report.table(runs, {})
    (row,) = made["rows"]
    assert dict(zip(made["columns"], row))["From study"] == "old"
    # none wrote back: the latest
    runs = [run("newer_failed", "2026-11-23 16:00", {}), runs[0]]
    (row,) = qdo_report.table(runs, {})["rows"]
    assert row[-1] == "newer_failed"


def test_the_study_column_is_a_side_note_in_the_report_not_in_the_paste():
    made = {"columns": ["Qubit", "From study"], "aside": ["From study"]}
    made["rows"] = [["qubit_1", "Q1.readout"], ["coupler", ""]]
    assert "| qubit_1 | *Q1.readout* |" in rp._table_md(made)
    assert "| coupler |  |" in rp._table_md(made)
    assert rp.tsv_table(made["columns"], made["rows"]).splitlines()[1] == (
        "qubit_1\tQ1.readout"
    )


def test_the_gui_shows_the_study_flow_at_the_head_of_the_studies():
    text = "# Chip\n\n## Design variables\n\n## Studies\n\nHow it got here.\n\n### s1\n"
    head, studies = _split_at_studies(text)
    assert head.endswith("How it got here.\n") and studies == "\n### s1\n"
    assert _split_at_studies("# no studies\n") == ("# no studies\n", "")


def test_each_design_value_links_to_the_study_that_decided_it(project):
    """In the full report, Set by links to that study's own section; the
    study joins the report when it was not picked; the brief has no
    links (it has no study sections)."""
    from qdesignoptimizer.orchestrator.engine import pdf

    writer = project.add("A.calibrate", save=True)
    later = project.add("B.measure")
    Runner(project).run()
    workspace = Workspace([project])
    (later_run,) = (r for r in rp.completed_runs(workspace) if r["study"] == later)
    runs = rp.collect(workspace, [later_run["key"]])
    (added,) = (r for r in runs if r.get("writer_only"))
    assert added["id"] == writer
    full = rp.full(runs, None, flow=False)
    target = rp.anchor(rp.study_title(writer))
    assert target == f"study-{writer.lower()}"
    link = f"[{writer}](#{target})"
    assert link in full and f"### Study: {writer}" in full
    assert "it decided a design value shown above" in full
    assert link not in rp.brief(runs, None)
    # The PDF's headings carry the ids the links point to.
    html = pdf._html(full)  # pylint: disable=protected-access
    assert f'id="{target}"' in html
    assert f'href="#{target}"' in html


def test_a_value_a_loop_set_links_to_the_loops_section():
    variable = {
        "name": "coupling",
        "value": "97um",
        "written_by": {"set_by": "loop L01", "written": "2026-12-01 08:29:56"},
    }
    links = {"L01": rp.anchor("L01 Tune g")}
    assert rp._set_by(variable, links).startswith(  # pylint: disable=protected-access
        "*[loop L01](#l01-tune-g)"
    )
    assert "set by loop L01" in rp._set_by(
        variable, {}
    )  # pylint: disable=protected-access


def test_a_campaigns_design_is_titled_with_its_campaign():
    assert (
        rp.design_title({"name": "PBC V10", "project": "p", "campaign": ""})
        == "PBC V10"
    )
    assert (
        rp.design_title({"name": "PBC V10", "project": "p", "campaign": "rf1/g_redo"})
        == "PBC V10 · campaign rf1/g_redo"
    )
    assert rp.design_title({"project": "p", "campaign": "c"}) == "p · campaign c"


def test_a_capacitance_is_shown_in_ff():
    assert qdo_report.value("a_to_b_capacitance", -2.6452) == "-2.6452 fF"
    assert qdo_report.value("resonator_1_freq", 6e9) == "6 GHz"


def test_set_by_has_the_latest_study_that_checked_the_value_since():
    """A value is traced to its latest write; a later study that ran with
    it, measured what it was tuned for and wrote nothing over it is its
    last check -- in spec or not, by the tolerance it was written under."""
    variable = {
        "name": "design_var_coupl_length",
        "value": "1140.5 um",
        "written_by": _latest(
            "1140.5 um",
            target=[
                {
                    "parameter": "resonator_1_kappa",
                    "target": 1e6,
                    "achieved": 1.005e6,
                    "tolerance": {"kind": "rel", "value": 0.1},
                    "within_tolerance": True,
                }
            ],
        )["latest"],
    }
    written = variable["written_by"]["written"]
    day = written[:10]

    def run(run_id, started, kappa, ran_with="1140.5um", **more):
        return {
            "id": run_id,
            "started": f"{day} {started}",
            "status": "done",
            "committed": {},
            "ran_with": {"design_var_coupl_length": ran_with},
            "targets": [{"parameter": "resonator_1_kappa", "values": [9e5, kappa]}],
            "outputs": {},
            "folder": Path(f"{run_id}_x"),
            **more,
        }

    def cell(runs):
        columns, rows = rp.variables_table({"variables": [variable]}, {}, runs)
        return dict(zip(columns, rows[0]))[rp.SET_BY]

    runs = [
        run("before", "00:00:01", 1e6),  # before the write
        run("check", "23:00:00", 0.97e6),
        run("other-value", "23:10:00", 1e6, ran_with="900um"),
        run("failed", "23:20:00", 1e6, status="failed"),
        run("rewrote", "23:30:00", 1e6, committed={"design_var_coupl_length": "1um"}),
        run("no-kappa", "23:40:00", 1e6, targets=[]),
    ]
    assert f"{day} 00:00:01" < written < f"{day} 23:00:00"

    found = rp.last_check(variable, runs)
    assert found["run"]["id"] == "check" and found["goals"][0][1:] == (0.97e6, True)
    assert cell(runs).endswith(
        "; last checked by check: resonator_1_kappa 970000 (-3.00 %), in spec, "
        f"{day[5:]} 23:00*"
    )
    # A later check outside the tolerance is the one that counts; one
    # without the target reads its output of that name.
    runs.append(
        run(
            "drifted",
            "23:50:00",
            0,
            targets=[],
            outputs={"resonator_1_kappa": 0.8e6},
        )
    )
    assert "last checked by drifted" in cell(runs)
    assert "(-20.00 %), out of spec \u2717" in cell(runs)
    # Nothing since the write: the write alone.
    assert rp.last_check(variable, runs[:1]) is None
    assert "last checked" not in cell(runs[:1])
