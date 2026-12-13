"""The full report's pictures: the model as Ansys drew it in the last
iteration, and a close-up of each junction in the final GDS."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from qdesignoptimizer.design_analysis import DesignAnalysis
from qdesignoptimizer.orchestrator.backends import qdo_record
from qdesignoptimizer.orchestrator.engine import report as rp
from qdesignoptimizer.sim_capacitance_matrix import save_ansys_picture

PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 16


def _transmon_design():
    from qiskit_metal import designs
    from qiskit_metal.qlibrary.qubits.transmon_pocket import TransmonPocket

    design = designs.DesignPlanar()
    TransmonPocket(design, "Q1", options={"pos_x": "1mm", "pos_y": "-0.5mm"})
    return design


class _Modeler:
    """What save_ansys_picture asks of an Ansys 3D modeler."""

    def __init__(self, fail=False):
        self.fail = fail
        self.fitted = 0
        self.sizes = []
        self.selections = []
        # As Q3D draws one qubit: its substrate, ground plane and metal.
        self.groups = {
            "Solids": ["main"],
            "Sheets": ["cross_Q1", "connector_Q1", "ground_main_plane"],
        }
        self.colours = {"ground_main_plane": (143, 175, 143)}
        self.ground_at_export = []

    def GetPropertyValue(self, tab, name, prop):  # noqa: N802 -- Ansys's name
        # AEDT 2022 R2 gives one number, red in the lowest byte.
        r, g, b = self.colours[name]
        return str(r | g << 8 | b << 16)

    def ChangeProperty(self, args):  # noqa: N802 -- Ansys's name
        tab = args[1]
        name = tab[1][1]
        colour = tab[2][1]
        self.colours[name] = (colour[2], colour[4], colour[6])

    def GetObjectsInGroup(self, group):  # noqa: N802 -- Ansys's name
        if group not in self.groups:
            raise RuntimeError("no such group")
        return self.groups[group]

    def FitAll(self):  # noqa: N802 -- Ansys's name
        self.fitted += 1

    # Coordinate systems: the picture is taken in one turned for it.
    systems = None
    working = "Global"
    cs_at_export = None
    turned_axes = None

    def GetActiveCoordinateSystem(self):  # noqa: N802 -- Ansys's name
        return self.working

    def GetCoordinateSystems(self):  # noqa: N802 -- Ansys's name
        if self.systems is None:
            self.systems = ["Global"]
        return list(self.systems)

    def CreateRelativeCS(self, params, attributes):  # noqa: N802
        self.GetCoordinateSystems()
        self.systems.append(attributes[attributes.index("Name:=") + 1])
        self.turned_axes = [
            params[params.index(f"{a}:=") + 1]
            for a in ("XAxisXvec", "XAxisYvec", "YAxisXvec", "YAxisYvec")
        ]

    def SetWCS(self, params):  # noqa: N802 -- Ansys's name
        self.working = params[params.index("Working Coordinate System:=") + 1]

    def Delete(self, params):  # noqa: N802 -- Ansys's name
        self.systems.remove(params[params.index("Selections:=") + 1])

    def ExportModelImageToFile(self, path, width, height, params):  # noqa: N802
        self.cs_at_export = self.working
        self.sizes.append((width, height))
        self.selections.append(params[params.index("Selections:=") + 1])
        self.ground_at_export.append(self.colours.get("ground_main_plane"))
        if self.fail:
            raise RuntimeError("The remote procedure call failed.")
        Path(path).write_bytes(PNG)


class _Renderer:
    """What save_ansys_picture asks of an Ansys renderer."""

    def __init__(self, fail=False):
        self.modeler = SimpleNamespace(_modeler=_Modeler(fail))
        self.design = SimpleNamespace(chips={"main": {}})


def test_an_ansys_picture_shows_the_drawn_metal_and_the_ground(tmp_path):
    renderer = _Renderer()
    path = str(tmp_path / "hfss_1.png")
    assert save_ansys_picture(renderer, path) == path
    modeler = renderer.modeler._modeler
    assert modeler.fitted == 1 and Path(path).read_bytes() == PNG
    # Never 0 x 0 (the window's size): that crashes AEDT run from a script.
    assert modeler.sizes and all(w > 0 and h > 0 for w, h in modeler.sizes)
    # Ansys draws only what is selected: the components and the ground
    # plane with its gaps, not the substrate or the box around the chip.
    assert modeler.selections == ["cross_Q1,connector_Q1,ground_main_plane"]
    assert save_ansys_picture(renderer, None) is None


def test_an_ansys_picture_is_turned_as_the_gds_and_ansys_put_back(tmp_path):
    """Ansys's view from above shows x pointing down; the picture is
    taken in a coordinate system whose x is the global -y and y the
    global x, so the chip shows as in its GDS file. Afterwards Ansys has
    only the coordinate systems it had, the same one working, also when
    the export fails."""
    from qdesignoptimizer.sim_capacitance_matrix import PICTURE_CS

    for fail in (False, True):
        renderer = _Renderer(fail=fail)
        modeler = renderer.modeler._modeler
        modeler.GetCoordinateSystems()
        modeler.systems.append(PICTURE_CS)  # left by a crashed run
        modeler.working = "Global"
        save_ansys_picture(renderer, str(tmp_path / "x.png"))
        assert modeler.cs_at_export == PICTURE_CS
        assert modeler.turned_axes == ["0mm", "-1mm", "1mm", "0mm"]
        assert modeler.systems == ["Global"] and modeler.working == "Global"


def test_a_picture_cs_left_working_by_a_crash_is_not_put_back(tmp_path):
    """The working coordinate system is the picture's own (a picture cut
    short): it is deleted, and the global one is working after."""
    from qdesignoptimizer.sim_capacitance_matrix import PICTURE_CS

    renderer = _Renderer()
    modeler = renderer.modeler._modeler
    modeler.GetCoordinateSystems()
    modeler.systems.append(PICTURE_CS)
    modeler.working = PICTURE_CS
    save_ansys_picture(renderer, str(tmp_path / "x.png"))
    assert modeler.cs_at_export == PICTURE_CS
    assert modeler.systems == ["Global"] and modeler.working == "Global"


def test_the_axis_marker_of_the_turned_coordinate_system_is_blanked(tmp_path):
    """White over the marker in the lower left corner, the rest of the
    picture as it was -- and nothing blanked when the model reaches into
    that corner. A greyscale picture keeps its greys."""
    from PIL import Image

    from qdesignoptimizer.sim_capacitance_matrix import _blank_axis_marker

    def picture(mode, chip_box, white=255, marker=(255, 0, 0)):
        image = Image.new(mode, (200, 100), (white,) * 3 if mode == "RGB" else white)
        image.paste((0, 0, 0) if mode == "RGB" else 0, chip_box)
        image.putpixel((5, 95), marker)
        path = tmp_path / f"{mode}_{chip_box[0]}.png"
        image.save(path)
        return path

    path = picture("RGB", (60, 10, 140, 80))
    _blank_axis_marker(str(path))
    image = Image.open(path).convert("RGB")
    assert image.getpixel((5, 95)) == (255, 255, 255)  # the marker
    assert image.getpixel((100, 50)) == (0, 0, 0)  # the chip

    path = picture("RGB", (10, 10, 140, 99))  # the chip reaches the corner
    _blank_axis_marker(str(path))
    assert Image.open(path).convert("RGB").getpixel((5, 95)) == (255, 0, 0)

    path = picture("L", (60, 10, 140, 80), marker=90)
    _blank_axis_marker(str(path))
    image = Image.open(path).convert("RGB")
    assert image.getpixel((5, 95)) == (255, 255, 255)
    assert image.getpixel((100, 50)) == (0, 0, 0)
    assert image.getpixel((150, 20)) == (255, 255, 255)


def test_a_failed_turn_leaves_ansys_as_it_was(tmp_path):
    """Ansys makes a new coordinate system the working one; if it then
    cannot be made working (or anything after), the one before is put
    back and the new one deleted."""
    from qdesignoptimizer.sim_capacitance_matrix import _turn_view

    modeler = _Modeler()
    modeler.working = "Mine"
    modeler.GetCoordinateSystems()
    modeler.systems.append("Mine")
    real_set = modeler.SetWCS
    calls = []

    def set_wcs(params):
        calls.append(params[params.index("Working Coordinate System:=") + 1])
        if calls[-1] == "qdo_picture_view":
            modeler.working = "qdo_picture_view"
            raise RuntimeError("COM error")
        real_set(params)

    modeler.SetWCS = set_wcs
    assert _turn_view(modeler) is None
    assert calls[0] == "Global"  # turned from the global one
    assert modeler.working == "Mine" and modeler.systems == ["Global", "Mine"]


def test_the_ground_plane_is_darker_in_the_picture_and_put_back(tmp_path):
    from qdesignoptimizer.sim_capacitance_matrix import GROUND_PICTURE_COLOUR

    for fail in (False, True):
        renderer = _Renderer(fail=fail)
        save_ansys_picture(renderer, str(tmp_path / "x.png"))
        modeler = renderer.modeler._modeler
        assert modeler.ground_at_export == [GROUND_PICTURE_COLOUR]
        assert modeler.colours["ground_main_plane"] == (143, 175, 143)


def test_a_model_of_only_the_chip_is_pictured_whole(tmp_path):
    renderer = _Renderer()
    renderer.modeler._modeler.groups = {"Solids": ["main"]}
    assert save_ansys_picture(renderer, str(tmp_path / "x.png"))
    assert renderer.modeler._modeler.selections == [""]


def test_a_colour_reads_in_either_form_ansys_gives():
    from qdesignoptimizer.sim_capacitance_matrix import _colour_of

    def says(text):
        return SimpleNamespace(GetPropertyValue=lambda *a: text)

    assert _colour_of(says("9416591"), "g") == (143, 175, 143)
    assert _colour_of(says("13482682"), "s") == (186, 186, 205)
    assert _colour_of(says("(10 20 30)"), "x") == (10, 20, 30)
    assert _colour_of(says("blue"), "x") is None


def test_a_failing_ansys_export_does_not_fail_the_simulation(tmp_path):
    assert save_ansys_picture(_Renderer(fail=True), str(tmp_path / "x.png")) is None


def test_the_orchestrator_names_the_folder_while_a_study_runs(tmp_path):
    analysis = object.__new__(DesignAnalysis)
    analysis.optimization_results = [{}, {}]
    with qdo_record.output_folder(tmp_path):
        assert DesignAnalysis.output_folder_default == str(tmp_path)
        analysis.output_folder = DesignAnalysis.output_folder_default
        path = analysis.output_path(
            "capacitance", "2", f"model_{analysis._iteration()}.png"
        )
    assert DesignAnalysis.output_folder_default is None
    assert Path(path) == tmp_path / "capacitance" / "2" / "model_3.png"
    assert (tmp_path / "capacitance" / "2").is_dir()
    analysis.output_folder = None
    assert analysis.output_path("eigenmode", "model_1.png") is None


def test_the_report_shows_each_simulations_last_pictures_in_order(tmp_path):
    """One folder for each simulation of the MiniStudy, the capacitance
    and scattering studies numbered as its lists number them; the
    report shows each one's last iteration, study 10 after study 2."""
    files = [
        "eigenmode/model_1.png",
        "eigenmode/model_2.png",
        "eigenmode/passes_1.svg",
        "eigenmode/passes_2.svg",
        "eigenmode/passes_2.json",
        "eigenmode/qubit_1_field_1.png",
        "eigenmode/qubit_1_field_2.png",
        "eigenmode/resonator_1_field_2.png",
        "capacitance/10/model_2.png",
        "capacitance/2/model_1.png",
        "capacitance/2/model_2.png",
        "capacitance/2/passes_2.svg",
        "scattering/1/model_1.png",
        "scattering/1/model_2.png",
        "scattering/1/S_resonator_1_2.png",
        "scattering/1/S_resonator_1_2.csv",
        "scattering/1/passes_2.svg",
        "layout/jj_Q1.png",
    ]
    for name in files:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(PNG)
    pictures = qdo_record.final_pictures(tmp_path)
    assert [Path(p["path"]).relative_to(tmp_path).as_posix() for p in pictures] == [
        "eigenmode/model_2.png",
        "eigenmode/passes_2.svg",
        "eigenmode/qubit_1_field_2.png",
        "eigenmode/resonator_1_field_2.png",
        "capacitance/2/model_2.png",
        "capacitance/2/passes_2.svg",
        "capacitance/10/model_2.png",
        "scattering/1/model_2.png",
        "scattering/1/S_resonator_1_2.png",
        "scattering/1/passes_2.svg",
        "layout/jj_Q1.png",
    ]
    titles = [p["title"] for p in pictures]
    assert titles[0] == "HFSS eigenmode model (iteration 2)"
    assert titles[2] == "Electric field of qubit_1 (iteration 2)"
    assert titles[4] == "Q3D capacitance study 2 (iteration 2)"
    assert titles[5] == "Convergence of the Q3D capacitance study 2 (iteration 2)"
    assert titles[7] == "HFSS driven-modal model of scattering study 1 (iteration 2)"
    assert titles[8] == "Scattering study 1, resonator_1 (iteration 2)"
    assert pictures[4]["caption"].endswith("capacitance/2/model_2.png")


def test_the_report_shows_the_last_iterations_pictures(tmp_path):
    for name in (
        "eigenmode/model_1",
        "eigenmode/model_2",
        "eigenmode/model_10",
        "capacitance/1/model_2",
        "capacitance/1/model_1",
        "capacitance/2/model_2",
    ):
        (tmp_path / f"{name}.png").parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f"{name}.png").write_bytes(PNG)
    layout = tmp_path / qdo_record.LAYOUT
    layout.mkdir()
    (layout / "jj_Q1.png").write_bytes(PNG)
    (layout / "captions.txt").write_text("jj_Q1.png: Q1, drawn from final.gds\n")
    pictures = qdo_record.final_pictures(tmp_path)
    assert [Path(p["path"]).relative_to(tmp_path).as_posix() for p in pictures] == [
        "eigenmode/model_10.png",
        "capacitance/1/model_2.png",
        "capacitance/2/model_2.png",
        "layout/jj_Q1.png",
    ]
    assert pictures[0]["title"] == "HFSS eigenmode model (iteration 10)"
    assert pictures[-1]["caption"] == "Q1, drawn from final.gds"
    assert qdo_record.final_pictures(tmp_path / "nothing") == []


def test_the_final_layout_and_a_close_up_of_each_junction(tmp_path):
    design = _transmon_design()
    (junction,) = qdo_record.junctions(design)
    assert junction["component"] == "Q1"
    assert junction["x"] == pytest.approx(1000) and junction["y"] == pytest.approx(-500)
    written = qdo_record.save_layout(tmp_path, design)
    layout = tmp_path / qdo_record.LAYOUT
    assert [Path(p).name for p in written] == ["final.gds", "jj_Q1.png"]
    assert (layout / "jj_Q1.png").read_bytes()[:8] == PNG[:8]
    # No junction cell to put in (the renderer's path_filename): said so.
    caption = (layout / "captions.txt").read_text()
    assert "no junction cell" in caption


def test_a_junction_cell_in_the_gds_is_found(tmp_path):
    import gdstk

    library = gdstk.Library(unit=1e-3)
    cell = library.new_cell("TOP")
    cell.add(gdstk.rectangle((0.99, -0.51), (1.01, -0.49)))
    gds = tmp_path / "chip.gds"
    library.write_gds(str(gds))
    junction = {
        "component": "Q1",
        "x": 1000.0,
        "y": -500.0,
        "ends": [(1000.0, -515.0), (1000.0, -485.0)],
        "length_um": 30.0,
        "width_um": 0.2,
    }
    assert qdo_record.plot_junction(gds, junction, tmp_path / "jj.png")
    assert not qdo_record.plot_junction(gds, junction, tmp_path / "jj2.png", skip={0})


def test_the_last_iterations_design_variables(tmp_path):
    (tmp_path / "design_variables.json").write_text(
        json.dumps({"a": "1 um", "b": "2 um"})
    )
    assert qdo_record.final_variables(tmp_path) is None  # no results file
    results = {
        "optimization_results": [
            {"design_variables": {"a": "3 um"}},
            {"design_variables": {"a": "4 um"}},
        ]
    }
    np.save(tmp_path / "chip_20260101-000000", np.array([results]), allow_pickle=True)
    assert qdo_record.final_variables(tmp_path) == {"a": "4 um", "b": "2 um"}


def test_a_layout_that_cannot_be_built_is_tried_once(tmp_path):
    from qdesignoptimizer.orchestrator.backends.qdo import QDOBackend

    (tmp_path / "design_variables.json").write_text(json.dumps({"a": "1 um"}))
    results = {"optimization_results": [{"design_variables": {"a": "3 um"}}]}
    np.save(tmp_path / "chip_20260101-000000", np.array([results]), allow_pickle=True)
    built = []

    def design(variables):
        built.append(variables)
        raise RuntimeError("no such component")

    backend = SimpleNamespace(project=SimpleNamespace(design=design))
    assert QDOBackend.report_pictures(backend, tmp_path) == []
    assert QDOBackend.report_pictures(backend, tmp_path) == []
    assert built == [{"a": "3 um"}]  # the second report did not build it
    marker = tmp_path / qdo_record.LAYOUT / qdo_record.NO_LAYOUT
    assert "no such component" in marker.read_text()
    marker.unlink()
    QDOBackend.report_pictures(backend, tmp_path)
    assert len(built) == 2  # deleted: tried again


def _run(folder: Path, pictures: list[dict]) -> dict:
    return {
        "key": "x-1",
        "project": "p",
        "folder": folder,
        "id": "x-1",
        "task": "Q1.study",
        "subject": "Q1",
        "status": "done",
        "message": "",
        "started": "2026-11-20 10:00:00",
        "finished": "2026-11-20 11:00:00",
        "campaign": "",
        "sequence": {},
        "settings": {},
        "notes": "",
        "why": "",
        "added_by": "",
        "outputs": {},
        "updates": {},
        "committed": {},
        "checks": {},
        "targets": [],
        "pictures": pictures,
        "_backend": None,
    }


def test_the_written_report_carries_its_pictures(tmp_path):
    run_folder = tmp_path / "completed" / "x-1_2026-11-20T10-00-00"
    (run_folder / "eigenmode").mkdir(parents=True)
    shot = run_folder / "eigenmode" / "model_2.png"
    shot.write_bytes(PNG)
    run = _run(
        run_folder,
        [
            {"title": "HFSS", "path": shot, "caption": "last"},
            {"title": "gone", "path": run_folder / "missing.png"},
        ],
    )
    project = SimpleNamespace(out=tmp_path / "out")
    folder = rp.write(project, [run], None)
    copied = folder / "pictures" / run_folder.name / "model_2.png"
    assert copied.read_bytes() == PNG
    text = (folder / "report.md").read_text("utf-8")
    assert f"![HFSS](pictures/{run_folder.name}/model_2.png)" in text
    assert "*last*" in text and "gone" not in text
    # The GUI shows the pictures itself, below the text.
    assert "### Pictures" not in rp.full([run], pictures=False)
    assert "### Pictures" in rp.full([run])


def test_same_named_pictures_of_a_run_are_copied_apart(tmp_path):
    """Two pictures with one file name were copied to
    one file, and both showed the second."""
    run_folder = tmp_path / "completed" / "x-1_2026-11-20T10-00-00"
    for sub, data in (("a", PNG), ("b", PNG + b"b")):
        (run_folder / sub).mkdir(parents=True)
        (run_folder / sub / "model.png").write_bytes(data)
    pictures = [
        {"title": "A", "path": run_folder / "a" / "model.png"},
        {"title": "B", "path": run_folder / "b" / "model.png"},
    ]
    folder = rp.write(
        SimpleNamespace(out=tmp_path / "out"), [_run(run_folder, pictures)], None
    )
    copies = folder / "pictures" / run_folder.name
    assert (copies / "a_model.png").read_bytes() == PNG
    assert (copies / "b_model.png").read_bytes() == PNG + b"b"


def test_a_layout_marker_that_cannot_be_written_keeps_the_pictures(tmp_path):
    """A failed marker write lost all the run's pictures."""
    from qdesignoptimizer.orchestrator.backends.qdo import QDOBackend

    (tmp_path / "design_variables.json").write_text(json.dumps({"a": "1 um"}))
    results = {"optimization_results": [{"design_variables": {"a": "3 um"}}]}
    np.save(tmp_path / "chip_20260101-000000", np.array([results]), allow_pickle=True)
    (tmp_path / qdo_record.EIGENMODE).mkdir()
    (tmp_path / qdo_record.EIGENMODE / "model_1.png").write_bytes(PNG)
    (tmp_path / qdo_record.LAYOUT).write_text("a file, so no folder fits here")

    def design(variables):
        raise RuntimeError("no such component")

    backend = SimpleNamespace(project=SimpleNamespace(design=design))
    pictures = QDOBackend.report_pictures(backend, tmp_path)
    assert [Path(p["path"]).name for p in pictures] == ["model_1.png"]


def test_the_report_says_why_a_study_has_no_final_layout(tmp_path, monkeypatch):
    from qdesignoptimizer.orchestrator.backends import qdo, qdo_preview

    monkeypatch.setattr(qdo_preview, "runs", lambda study: [])
    monkeypatch.setattr(qdo, "_passes", lambda study: {})
    backend = SimpleNamespace(_study_in=lambda folder: None)
    assert "layout" not in qdo.QDOBackend.report_simulation(backend, tmp_path)
    (tmp_path / qdo_record.LAYOUT).mkdir()
    (tmp_path / qdo_record.LAYOUT / qdo_record.NO_LAYOUT).write_text(
        "Building the final layout failed: boom\nDelete this file.\n"
    )
    simulation = qdo.QDOBackend.report_simulation(backend, tmp_path)
    assert simulation["layout"].startswith("Building the final layout failed: boom")
    assert qdo_record.NO_LAYOUT in simulation["layout"]
    run = {**_run(tmp_path, []), "simulation": simulation}
    assert "**No final layout:** Building" in rp.full([run])


class _FieldRenderer(_Renderer):
    """What save_field_pictures asks of an HFSS renderer that has solved."""

    def __init__(self, fail=False, plots=True):
        super().__init__(fail)
        self.made = []
        self.calls = []
        self.plots = plots
        fields = SimpleNamespace(GetFieldPlotNames=lambda: list(self.made))
        self.pinfo = SimpleNamespace(design=SimpleNamespace(_fields_calc=fields))

    def set_mode(self, mode, setup_name):
        self.calls.append(("mode", mode, setup_name))

    def plot_fields(self, object_name, name=None, QuantityName=None):  # noqa: N803
        self.calls.append(("plot", object_name, name, QuantityName))
        if self.plots:
            self.made.append(name.split(":", 1)[1])

    def clear_fields(self, names):
        self.calls.append(("clear", list(names)))
        self.made = [n for n in self.made if n not in names]


def test_each_modes_field_is_pictured_on_the_chip_and_then_cleared(tmp_path):
    from qdesignoptimizer.sim_capacitance_matrix import save_field_pictures

    renderer = _FieldRenderer()
    saved = save_field_pictures(
        renderer,
        "Setup",
        {"resonator_1": 1, "qubit_1": 0},
        lambda mode: str(tmp_path / f"hfss_2_E_{mode}.png"),
    )
    assert [Path(p).name for p in saved] == [
        "hfss_2_E_qubit_1.png",
        "hfss_2_E_resonator_1.png",
    ]
    # Ansys counts modes from 1; the field is plotted on the chip's surface.
    assert renderer.calls[:3] == [
        ("mode", 1, "Setup"),
        ("plot", "main", "NAME:qdo_Mag_E_1_main", "Mag_E"),
        ("clear", ["qdo_Mag_E_1_main"]),
    ]
    assert renderer.made == []
    # The chip is drawn too, so the field on its surface shows.
    assert renderer.modeler._modeler.selections[0].split(",")[-1] == "main"


def test_a_field_picture_that_fails_does_not_fail_the_simulation(tmp_path):
    from qdesignoptimizer.sim_capacitance_matrix import save_field_pictures

    path = lambda mode: str(tmp_path / f"{mode}.png")  # noqa: E731
    # Ansys made no plot (plot_fields only logs then): no field-less picture.
    renderer = _FieldRenderer(plots=False)
    assert save_field_pictures(renderer, "Setup", {"qubit_1": 0}, path) == []
    assert not (tmp_path / "qubit_1.png").exists()
    # The export fails: nothing saved, the plot still cleared.
    renderer = _FieldRenderer(fail=True)
    assert save_field_pictures(renderer, "Setup", {"qubit_1": 0}, path) == []
    assert renderer.made == []
    assert (
        save_field_pictures(_FieldRenderer(), "Setup", {"qubit_1": 0}, lambda m: None)
        == []
    )


def test_the_report_shows_each_modes_field_after_the_model(tmp_path):
    shots = tmp_path / "eigenmode"
    shots.mkdir()
    for name in (
        "model_1",
        "model_2",
        "qubit_1_field_1",
        "resonator_1_field_2",
        "qubit_1_field_2",
    ):
        (shots / f"{name}.png").write_bytes(PNG)
    pictures = qdo_record.final_pictures(tmp_path)
    assert [Path(p["path"]).name for p in pictures] == [
        "model_2.png",
        "qubit_1_field_2.png",
        "resonator_1_field_2.png",
    ]
    assert pictures[1]["title"] == "Electric field of qubit_1 (iteration 2)"


def test_a_study_card_shows_the_model_not_a_field():
    from qdesignoptimizer.orchestrator.engine import flow

    run = {
        "pictures": [
            {"path": "eigenmode/passes_1.svg"},
            {"path": "eigenmode/qubit_1_field_1.png"},
            {"path": "capacitance/1/model_1.png"},
        ]
    }
    assert Path(flow._model_picture(run)) == Path("capacitance/1/model_1.png")


def test_a_q3d_picture_has_no_junction_which_q3d_does_not_model():
    """Q3D renders no junctions (``skip_junction``): the pads stay separate
    conductors. The HFSS picture of the same qubit draws its junction."""
    from qdesignoptimizer.orchestrator.backends import qdo_preview

    design = _transmon_design()
    study = SimpleNamespace(qiskit_component_names=["Q1"])
    q3d = qdo_preview.render(design, study, names=["Q1"], solver="q3d")
    hfss = qdo_preview.render(design, study, names=["Q1"], solver="hfss")
    assert "junction(s) not drawn: Q3D does not model them" in q3d["caption"]
    assert "junction" not in hfss["caption"]
    assert q3d["png"] != hfss["png"]
