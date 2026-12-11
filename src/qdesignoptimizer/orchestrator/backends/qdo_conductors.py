"""The conductors of a capacitance (Q3D) model, read off the drawn design.

qiskit-metal draws each piece of metal in Ansys as ``<piece>_<component>``
(``prime_cpw_tee_1``), and Ansys takes the pieces that touch as one
conductor, under the name of one of them. So the names a study can give are
known before a solve; only which piece names its conductor is Ansys's to
say (the first by the alphabet, in every result looked at).
"""

from __future__ import annotations

import difflib
import re
from typing import Any

GROUND = "ground_main_plane"
#: The arguments of a chained study that name conductors of its model.
ARGUMENTS = (
    "resonator_name",
    "waveguide_name",
    "mode_capacitance_name",
    "charge_line_capacitance_name",
    "ground_plane_capacitance_name",
)
#: Metal closer than this touches (mm; a nanometre).
_TOUCHING = 1e-6
#: A pin this close to a piece of metal sits on it (mm; a tenth of a micron).
_ON_PIN = 1e-4


def conductors(design: Any, components) -> list[list[str]] | None:
    """The conductors of a model of these components: for each the names of
    its pieces, by the alphabet. None when the design does not say (it has
    no such component, or no drawn geometry)."""
    groups = _groups(design, components)
    if groups is None:
        return None
    return sorted(sorted(name for name, *_ in g) for g in groups) or None


def _groups(design: Any, components) -> list[list[tuple]] | None:
    """The pieces of metal of these components, those that touch in one
    group; None when the design does not say."""
    try:
        ids = {design.components[str(n)].id: str(n) for n in components}
        pieces = list(_pieces(design, ids))
    except Exception:  # noqa: BLE001 -- not a drawn qiskit-metal design
        return None
    groups: list[list[tuple]] = []
    for piece in pieces:
        touching = [g for g in groups if any(_touch(piece, other) for other in g)]
        groups = [g for g in groups if g not in touching]
        groups.append([piece, *(p for g in touching for p in g)])
    return groups


def shorted(
    design: Any, components, opened: Any, names: list[str]
) -> list[tuple[str, str, str]]:
    """The named conductors a capacitance model runs into ground:
    ``(conductor, component, pin)`` for each pin that sits on one of them
    and that the study neither opens (``opened``, its ``open_pins``) nor
    joins to another of its components.

    qiskit-metal's renderer ends the trace of such a pin in the ground
    plane, so the conductor is one with ground and has no row of its own
    in the capacitance matrix. Nothing is said where the design does not
    tell (no drawn geometry, a pin without a place).
    """
    from . import qdo_pins

    groups = _groups(design, components)
    if not groups:
        return []
    try:
        from shapely.geometry import Point
    except ImportError:  # the design is drawn with shapely: not expected
        return []
    included = {str(c) for c in components or []}
    opened_pins = qdo_pins.pairs(opened)
    joined = qdo_pins.partners(design)
    out: list[tuple[str, str, str]] = []
    for name in dict.fromkeys(names):
        if name.startswith("ground_"):
            continue
        group = next((g for g in groups if any(p[0] == name for p in g)), None)
        if group is None:
            continue  # no such conductor: ``problems`` says so
        for component in sorted(included):
            pins = getattr(design.components[component], "pins", None) or {}
            for pin, info in pins.items():
                key = (component, str(pin))
                if key in opened_pins or included.intersection(joined.get(key, [])):
                    continue  # an endcap, or a connection inside the model
                middle = info.get("middle") if isinstance(info, dict) else None
                if middle is None:
                    continue
                at = Point(float(middle[0]), float(middle[1]))
                if any(
                    piece[3] == component and piece[2].distance(at) < _ON_PIN
                    for piece in group
                ):
                    out.append((name, component, str(pin)))
    return out


def _pieces(design: Any, ids: dict):
    """``(name, chip, shape, component)`` of each piece of metal."""
    for kind in design.qgeometry.get_element_types():
        if kind == "junction":
            continue
        table = design.qgeometry.tables[kind]
        for _, row in table[table["component"].isin(list(ids))].iterrows():
            if row["subtract"] or row["helper"]:
                continue  # a gap in the ground plane, or not drawn
            shape = row["geometry"]
            if kind == "path":
                shape = shape.buffer(float(row["width"]) / 2, cap_style=2)
            # As qiskit-metal's Ansys renderer cleans it.
            name = re.sub(r"[^0-9a-zA-Z_]", "", str(row["name"]))
            name = re.sub(r"^[^a-zA-Z_]+", "", name)
            component = ids[row["component"]]
            yield f"{name}_{component}", row["chip"], shape, component


def _touch(one: tuple, other: tuple) -> bool:
    return one[1] == other[1] and one[2].distance(other[2]) < _TOUCHING


def named(study: Any) -> list[tuple[str, str]]:
    """``(argument, conductor)`` of each conductor a chained study names."""
    out = []
    for argument in ARGUMENTS:
        given = getattr(study, argument, None)
        for name in given if isinstance(given, (list, tuple)) else [given]:
            if name is not None:
                out.append((argument, str(name)))
    return out


def unknown(name: str, nets: list[list[str]]) -> str:
    """What to say of a conductor the model does not have; "" when it
    has it."""
    names = [n for net in nets for n in net]
    if name.startswith("ground_") or name in names:
        return ""
    near = difflib.get_close_matches(name, names, n=1)
    return f"the model has no conductor {name!r} " + (
        f"(did you mean {near[0]}?)"
        if near
        else f"(it has {', '.join(net[0] for net in nets)})"
    )


def problems(study: Any, nets: list[list[str]] | None) -> list[str]:
    """What is wrong with the conductors a chained study names.

    Args:
        nets: ``conductors`` of its components. None when they are not
            known: then a conductor must at least have the name of one of
            the components in its own.
    """
    given = named(study)
    if nets is None:
        components = [str(c) for c in study.qiskit_component_names or []]
        return [
            f"{argument}: {name!r} is a conductor of none of its components "
            f"({', '.join(components)})"
            for argument, name in given
            if components
            and not name.startswith("ground_")
            and not any(c in name for c in components)
        ]
    out = []
    seen: dict[int, tuple[str, str]] = {}
    for argument, name in given:
        if why := unknown(name, nets):
            out.append(f"{argument}: {why}")
            continue
        at = next((i for i, net in enumerate(nets) if name in net), None)
        if at is None:
            continue  # the ground plane
        if at in seen:
            out.append(
                f"{argument}: {name!r} and {seen[at][1]!r} ({seen[at][0]}) are one "
                "conductor: they touch in the model"
            )
        seen.setdefault(at, (argument, name))
    return out


def choices(nets: list[list[str]]) -> list[dict]:
    """What a conductor's field can be picked from: one name for each."""
    return [
        {
            "value": net[0],
            "label": net[0] + (f" (with {', '.join(net[1:])})" if net[1:] else ""),
        }
        for net in nets
    ]
