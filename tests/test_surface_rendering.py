"""Test the drawing of the surfaces for surface participation ratios on a fake HFSS editor."""

from types import SimpleNamespace

import pytest
from pyEPR.ansys import HfssModeler

from qdesignoptimizer.design_analysis import DesignAnalysis, _ComGeometryModeler


class FakeEditor:
    """Keeps track of the objects, their positions in mm and their groups."""

    def __init__(self, sheets):
        self.positions = {name: (0.0, 0.0, 0.0) for name in ["main", *sheets]}
        self.groups = {}
        self.sections = 0
        self.subtracted = []
        self.united = []

    def GetModelUnits(self):
        return "mm"

    # The clipboard is not available while the screen is locked
    def Copy(self, _):
        raise AssertionError("Access to the clipboard is denied")

    Paste = Copy

    def DuplicateAlongLine(self, selection, parameters, options):
        name = selection[2]
        values = dict(zip(parameters[1::2], parameters[2::2]))
        shift = [float(values[f"{x}Component:="].removesuffix("mm")) for x in "XYZ"]
        assert any(shift), "HFSS refuses a duplicate with zero shift"
        assert values["NumClones:="] == "2" and values["CreateNewObjects:="]
        assert options == ["NAME:Options", "DuplicateAssignments:=", False]
        copy = f"{name}_1"
        assert copy not in self.positions
        self.positions[copy] = self._shifted(name, shift)
        return (copy,)

    def Move(self, selection, parameters):
        shift = [float(str(v).removesuffix("mm")) for v in parameters[2::2]]
        for name in selection[2].split(","):
            self.positions[name] = self._shifted(name, shift)

    def _shifted(self, name, shift):
        return tuple(a + b for a, b in zip(self.positions[name], shift))

    def ChangeProperty(self, args):
        tab, (_, name), (_, (_, _, new_name)) = args[1]
        if tab == "NAME:Geometry3DAttributeTab":
            assert new_name not in self.positions
            self.positions[new_name] = self.positions.pop(name)
        else:
            self.groups[new_name] = self.groups.pop(name)

    def Section(self, *_):
        self.sections += 1
        self.positions[f"main_Section{self.sections}"] = (0.0, 0.0, 0.0)

    def CreateGroup(self, args):
        self.groups["Group1"] = args[4].split(",")
        return "Group1"


@pytest.fixture
def editor():
    return FakeEditor(["trace", "pad", "JJ_rect_Lj_qubit"])


@pytest.fixture
def geometry(editor):
    def subtract(blank, tools, keep_originals):
        editor.subtracted.append((blank, tools, keep_originals))
        if not keep_originals:
            for name in tools:
                del editor.positions[name]

    def unite(names, _keep_originals):
        assert all(name in editor.positions for name in names)
        editor.united.append(list(names))

    modeler = SimpleNamespace(_modeler=editor, subtract=subtract, unite=unite)
    modeler._selections_array = lambda *names: HfssModeler._selections_array(
        modeler, *names
    )
    modeler.translate = lambda *args: HfssModeler.translate(modeler, *args)
    return _ComGeometryModeler(modeler)


def test_clone_copies_in_place_without_the_clipboard(editor, geometry):
    assert geometry.clone("trace", "trace1") == "trace1"
    assert editor.positions == {
        name: (0.0, 0.0, 0.0)
        for name in ["main", "trace", "pad", "JJ_rect_Lj_qubit", "trace1"]
    }


def test_surfaces_are_drawn_from_copies_of_the_metal(editor, geometry):
    geometry.get_objects_in_group = lambda group: (
        ["trace", "pad", "JJ_rect_Lj_qubit"] if group == "Perfect E" else []
    )
    for name in ("ungroup", "thicken_sheet", "assign_material"):
        setattr(geometry, name, lambda obj, *_args, **_kwargs: obj)
    analysis = SimpleNamespace(
        _geom=geometry,
        mini_study=SimpleNamespace(
            surface_properties=SimpleNamespace(
                sheet_thickness=0.0002, sheet_material="Aluminum", interfaces=None
            )
        ),
        design=SimpleNamespace(_chips={"main": {"size": {"size_z": -0.28}}}),
    )
    DesignAnalysis._surface_rendering_for_surface_participation_ratios(analysis)

    # The first copies are cut out of the substrate, the second ones are its metal
    assert editor.united == [["trace2", "pad2"], ["trace", "pad"]]
    assert editor.groups == {
        "substrate_air": ["main_Section1"],
        "metal_substrate": ["trace2", "pad2"],
        "metal_air": ["trace", "pad"],
        "underside_air": ["main_Section2"],
    }
    assert "trace1" not in editor.positions and "pad1" not in editor.positions
    assert editor.positions["trace2"] == editor.positions["pad2"] == (0.0, 0.0, 0.0)
