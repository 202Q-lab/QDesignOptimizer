"""The backends' bookkeeping after a solve, their store reads and the
modes file: an odd file never fails a solved study, a broken store file
is not waited on, the modes file says only what was chosen."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest

from qdesignoptimizer.orchestrator.backends import _store, qdo, qdo_modes, qdo_record


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), "utf-8")


PASSES = {"passes": [1, 2], "delta": [0.5, 0.001], "limit": 0.01, "unit": "%"}


def test_odd_solve_files_are_left_out_not_raised(tmp_path):
    _write(tmp_path / "eigenmode" / "passes_1.json", [1, 2])  # not a mapping
    # a verdict that cannot be made: deltas that are not numbers
    _write(
        tmp_path / "capacitance" / "1" / "passes_1.json",
        {"passes": [1, 2], "delta": ["a", "b"], "limit": 0.01},
    )
    _write(tmp_path / "capacitance" / "2" / "passes_1.json", PASSES)
    # not converged, but nothing to say how far off: the report could not
    # format it
    _write(
        tmp_path / "scattering" / "1" / "passes_1.json",
        {"converged": False, "final_delta": "?", "limit": None},
    )
    (tmp_path / "scattering" / "2").mkdir(parents=True)
    (tmp_path / "scattering" / "2" / "passes_1.json").write_text("{not json", "utf-8")
    _write(tmp_path / "capacitance" / "1" / "result_1.json", ["mode", 1.0])
    _write(
        tmp_path / "capacitance" / "2" / "result_1.json",
        {"mode": "q", "kappa_Hz": True},
    )
    _write(
        tmp_path / "capacitance" / "3" / "result_1.json",
        {"mode": "r", "kappa_Hz": 2e5},
    )
    solves = qdo_record.convergence_of_solves(tmp_path)
    assert list(solves) == ["capacitance/2"]
    assert solves["capacitance/2"]["converged"] is True
    assert qdo_record.capacitance_kappas(tmp_path) == {"r_capacitance_kappa": 2e5}


def test_the_last_finished_iterations_files_are_read(tmp_path):
    place = tmp_path / "capacitance" / "1"
    _write(place / "result_2.json", {"mode": "r", "kappa_Hz": 2.0})
    # an abandoned iteration numbered its files past the last finished one
    _write(place / "result_3.json", {"mode": "r", "kappa_Hz": 3.0})
    _write(tmp_path / "eigenmode" / "passes_2.json", PASSES)
    _write(
        tmp_path / "eigenmode" / "passes_3.json",
        {**PASSES, "delta": [0.5, 0.4]},
    )
    assert qdo_record.capacitance_kappas(tmp_path, 2) == {"r_capacitance_kappa": 2.0}
    assert qdo_record.capacitance_kappas(tmp_path) == {"r_capacitance_kappa": 3.0}
    assert qdo_record.convergence_of_solves(tmp_path, 2)["eigenmode"]["converged"]
    assert not qdo_record.convergence_of_solves(tmp_path)["eigenmode"]["converged"]
    assert qdo_record.convergence_of_solves(tmp_path, 1) == {}


def test_the_run_reads_its_bookkeeping_without_failing(tmp_path):
    def broken(folder, iteration):
        raise RuntimeError("a reader that did not expect this")

    assert qdo._bookkeeping(broken, tmp_path, None) == {}
    analysis = SimpleNamespace(
        optimization_results=[{"output_iteration": 1}, {"output_iteration": 4}]
    )
    assert qdo._last_output_iteration(analysis) == 4
    assert qdo._last_output_iteration(SimpleNamespace()) is None
    assert (
        qdo._last_output_iteration(SimpleNamespace(optimization_results=[{}])) is None
    )


def test_a_store_file_with_a_mistake_is_not_waited_on(tmp_path):
    path = tmp_path / "design_variables.json"
    path.write_text('{"a": 1,}', "utf-8")
    start = time.monotonic()
    with pytest.raises(json.JSONDecodeError):
        _store.read_json(path)
    assert time.monotonic() - start < 1.0
    path.write_text('{"a": 1}', "utf-8")
    assert _store.read_json(path) == {"a": 1}
    assert _store.read_json(tmp_path / "none.json") == {}


def test_saving_the_modes_writes_only_the_kinds_chosen(tmp_path):
    path = tmp_path / "modes.yaml"
    path.write_bytes(
        b"# mine\r\nresonator_RF1: {role: filter}\r\ncoupler: {kind: squid}\r\n"
    )
    made = qdo_modes.editor(
        tmp_path, {"resonator_RF1": "resonator", "qubit_1": "transmon"}
    )
    rows = {r["mode"]: r for r in made["rows"]}
    assert rows["resonator_RF1"]["kind"] == "resonator"  # shown, not given
    qdo_modes.save(tmp_path, list(rows.values()))
    raw = path.read_bytes()
    assert raw.startswith(b"# mine\r\n") and b"\n" not in raw.replace(b"\r\n", b"")
    modes = qdo_modes.load(tmp_path)
    assert modes["resonator_RF1"] == {"role": "filter"}  # still no kind
    assert modes["coupler"] == {"kind": "squid"}
    assert "qubit_1" not in modes  # only found, nothing chosen
    assert not list(tmp_path.glob(".modes-*"))  # no temp file left
    # A kind chosen is written, also the one shown by default for another.
    rows["resonator_RF1"]["kind"] = "squid"
    rows["qubit_1"].update(low=4.0, high=5.0)
    qdo_modes.save(tmp_path, list(rows.values()))
    modes = qdo_modes.load(tmp_path)
    assert modes["resonator_RF1"] == {"kind": "squid", "role": "filter"}
    assert modes["qubit_1"] == {"range": (4e9, 5e9)}
    # A row added in the editor (no default shown) keeps its kind.
    qdo_modes.save(tmp_path, [{"mode": "new", "kind": "transmon"}])
    assert qdo_modes.load(tmp_path)["new"] == {"kind": "transmon"}
