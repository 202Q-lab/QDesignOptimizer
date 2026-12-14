"""Study classes for capacitance matrix based simulations."""

import os
from abc import ABC, abstractmethod
from typing import Callable, List, Literal, Mapping, Optional, Union

import numpy as np
from qiskit_metal.analyses.quantization import LOManalysis
from qiskit_metal.designs.design_base import QDesign

from qdesignoptimizer.estimation.classical_model_decay_into_charge_line import (
    calculate_t1_limit_floating_lumped_mode_decay_into_chargeline,
    calculate_t1_limit_grounded_lumped_mode_decay_into_chargeline,
)
from qdesignoptimizer.logger import log
from qdesignoptimizer.pass_convergence import (
    capacitance_passes,
    passes_path,
    save_passes,
)
from qdesignoptimizer.utils.names_parameters import CHARGE_LINE_LIMITED_T1, KAPPA
from qdesignoptimizer.utils.utils import sort_ground_cutouts

#: The size of a saved Ansys picture, in pixels. Not 0 x 0 ("the window's
#: size", pyEPR's and qiskit-metal's ``save_screenshot``): with that, AEDT
#: 2022 R2 run from a script crashes (RPC error) and takes the simulation
#: with it.
ANSYS_PICTURE_SIZE = (1600, 1000)

#: The ground plane's colour in a saved picture. Ansys draws it nearly in
#: the substrate's colour, so the gaps cut into it hardly show; darker,
#: they show as the substrate through it. Put back after the picture.
GROUND_PICTURE_COLOUR = (150, 150, 150)


#: The coordinate system a picture is taken in, made for it and deleted
#: after: the global one turned 90 degrees about z. Ansys's view from
#: above follows the working coordinate system and shows its x pointing
#: down; in this one the chip shows as in its GDS file, x to the right and
#: y up.
PICTURE_CS = "qdo_picture_view"

#: The corner of a picture where Ansys draws its axis marker: the parts of
#: the width (from the left) and of the height (from the top) where it
#: ends. It labels the turned coordinate system, so it is blanked -- only
#: when nothing else reaches into that corner.
AXIS_MARKER_CORNER = (0.12, 0.86)


def _min_converged(lom_analysis) -> int:
    """How many passes in a row Q3D's setup wants within the limit (2 in
    qiskit-metal's, which QDO leaves as it is); 1 when it does not say."""
    try:
        return max(1, int(lom_analysis.sim.setup.min_converged_passes))
    except (AttributeError, KeyError, TypeError, ValueError):
        return 1


def _turn_view(modeler) -> Optional[str]:
    """Make ``PICTURE_CS`` the working coordinate system; the one before,
    to put back (``_turn_back``), or None when Ansys would not (then the
    picture is taken as Ansys shows it, x pointing down)."""
    try:
        before = str(modeler.GetActiveCoordinateSystem())
    except Exception as error:  # pylint: disable=broad-exception-caught
        log.warning("Ansys picture not turned as in the GDS: %s", error)
        return None
    if before == PICTURE_CS:
        # Left working by a picture cut short: it is deleted below, and the
        # global one is the one to put back.
        before = "Global"
    try:
        # Turned from the global one, not from one left working.
        _set_working_cs(modeler, "Global")
        if PICTURE_CS in [str(c) for c in modeler.GetCoordinateSystems()]:
            modeler.Delete(["NAME:Selections", "Selections:=", PICTURE_CS])
        modeler.CreateRelativeCS(
            [
                "NAME:RelativeCSParameters",
                "Mode:=",
                "Axis/Position",
                *("OriginX:=", "0mm", "OriginY:=", "0mm", "OriginZ:=", "0mm"),
                # Its x is the global -y and its y the global x.
                *("XAxisXvec:=", "0mm", "XAxisYvec:=", "-1mm", "XAxisZvec:=", "0mm"),
                *("YAxisXvec:=", "1mm", "YAxisYvec:=", "0mm", "YAxisZvec:=", "0mm"),
            ],
            ["NAME:Attributes", "Name:=", PICTURE_CS],
        )
        _set_working_cs(modeler, PICTURE_CS)
        return before
    except Exception as error:  # pylint: disable=broad-exception-caught
        log.warning("Ansys picture not turned as in the GDS: %s", error)
        _turn_back(modeler, before)
        return None


def _turn_back(modeler, before: str):
    """The working coordinate system ``before`` again; ``PICTURE_CS``
    deleted."""
    try:
        _set_working_cs(modeler, before)
    except Exception as error:  # pylint: disable=broad-exception-caught
        log.warning("Working coordinate system %s not put back: %s", before, error)
    try:
        if PICTURE_CS in [str(c) for c in modeler.GetCoordinateSystems()]:
            modeler.Delete(["NAME:Selections", "Selections:=", PICTURE_CS])
    except Exception as error:  # pylint: disable=broad-exception-caught
        log.warning("The picture's coordinate system was not removed: %s", error)


def _set_working_cs(modeler, name: str):
    modeler.SetWCS(
        [
            "NAME:SetWCS Parameter",
            "Working Coordinate System:=",
            name,
            "RegionDepCSOk:=",
            False,
        ]
    )


def _blank_axis_marker(path: str):
    """White over Ansys's axis marker in the picture's lower left corner,
    when the rest of the picture keeps out of that corner: its edges, but
    for the marker, the white of the margin."""
    try:
        from PIL import Image

        with Image.open(path) as opened:
            image = opened.convert("RGB")
        width, height = image.size
        right, top = AXIS_MARKER_CORNER
        box = (0, int(top * height), int(right * width), height)
        corner = image.crop(box)
        w, h = corner.size
        edges = [corner.getpixel((x, 0)) for x in range(w)] + [
            corner.getpixel((w - 1, y)) for y in range(h)
        ]
        if any(min(pixel) < 250 for pixel in edges):
            log.warning("Ansys's axis marker left in %s: the model reaches it", path)
            return
        image.paste((255, 255, 255), box)
        image.save(path)
    except Exception as error:  # pylint: disable=broad-exception-caught
        log.warning("Ansys's axis marker left in %s: %s", path, error)


def save_ansys_picture(
    renderer, path: Optional[str], with_chips: bool = False
) -> Optional[str]:
    """Save a picture of the model as an Ansys renderer drew it, from above
    and turned as the chip's GDS file shows it (x to the right, y up; in a
    coordinate system turned for it, ``PICTURE_CS``): the drawn metal and
    the ground plane (in grey, its gaps showing), the substrate and the box
    around the chip left out.

    Never raises: Ansys's image export fails now and then (a COM error), and a
    missing picture must not fail the simulation.

    Args:
        renderer: A qiskit-metal Ansys renderer (HFSS or Q3D), connected.
        path (str, optional): The .png file; None saves nothing.
        with_chips (bool): Draw the chips' substrates too, for a field
            plotted on their surface.

    Returns:
        The path when the picture was saved, else None.
    """
    if not path:
        return None
    try:
        modeler = renderer.modeler._modeler  # pylint: disable=protected-access
        width, height = ANSYS_PICTURE_SIZE
        # Ansys draws, and frames the picture on, only the objects selected:
        # the components and the ground plane with its gaps, not the
        # substrate or the box around the chip.
        grounds = _ground_planes(renderer, modeler)
        shown = _drawn_objects(renderer, modeler) + grounds
        if with_chips:
            chips = _chips(renderer)
            shown += [n for n in _model_objects(modeler) if n in chips]
        selections = ",".join(shown)
        before = {name: _colour_of(modeler, name) for name in grounds}
        for name in grounds:
            _set_colour(modeler, name, GROUND_PICTURE_COLOUR)
        turned = _turn_view(modeler)
        try:
            try:
                modeler.FitAll()
            except Exception:  # pylint: disable=broad-exception-caught
                pass  # the view as it is, then
            modeler.ExportModelImageToFile(
                str(path),
                width,
                height,
                [
                    "NAME:SaveImageParams",
                    "ShowAxis:=",
                    "False",  # drawn over the components; the corner triad stays
                    "ShowGrid:=",
                    "False",
                    "ShowRuler:=",
                    "True",
                    "ShowRegion:=",
                    "Default",
                    "Selections:=",
                    selections,
                    "Orientation:=",
                    "top",  # the chip seen from above, in the working CS
                ],
            )
        finally:
            for name, colour in before.items():
                if colour is not None:
                    _set_colour(modeler, name, colour)
            if turned is not None:
                _turn_back(modeler, turned)
        if turned is not None and os.path.exists(path):
            _blank_axis_marker(str(path))
    except Exception as error:  # pylint: disable=broad-exception-caught
        log.warning("No Ansys picture saved to %s: %s", path, error)
        return None
    return path if os.path.exists(path) else None


#: What a field picture shows: the size of the electric field.
FIELD_QUANTITY = "Mag_E"


def _label_picture(path: str, text: str):
    """``text`` written at the top of the picture, in the middle: Ansys's
    colour legend is in the upper left corner, its logo in the right."""
    try:
        from PIL import Image, ImageDraw, ImageFont

        with Image.open(path) as opened:
            image = opened.convert("RGB")
        size = max(12, image.height // 40)
        try:
            font = ImageFont.load_default(size=size)
        except TypeError:  # Pillow before 10.1: one size
            font = ImageFont.load_default()
        draw = ImageDraw.Draw(image)
        draw.text(
            (image.width // 2, size // 2), text, fill=(0, 0, 0), font=font, anchor="ma"
        )
        image.save(path)
    except Exception as error:  # pylint: disable=broad-exception-caught
        log.warning("No label written in %s: %s", path, error)


def save_field_pictures(
    renderer,
    setup_name: str,
    modes: Mapping[str, int],
    path_of: Callable[[str], Optional[str]],
    labels: Optional[Mapping[str, str]] = None,
) -> List[str]:
    """Save a picture of each eigenmode's field: the size of its electric
    field, |E|, on the chips' surface, drawn over the model from above as
    ``save_ansys_picture`` draws it. Ansys plots the field of one mode at a
    time, so each mode is picked in turn; each plot is deleted after its
    picture.

    Never raises: a missing field picture must not fail the simulation.

    Args:
        renderer: A qiskit-metal HFSS renderer whose eigenmode setup has
            solved.
        setup_name (str): That setup's name.
        modes (Mapping[str, int]): Each mode's name and its eigenmode index,
            counted from 0 (in the order of frequency).
        path_of (Callable): A mode's name to the .png file for it; None saves
            none for it.
        labels (Mapping, optional): Each mode's text written at the top of its
            picture, in the middle; by default its name and eigenmode number.

    Returns:
        The paths of the pictures saved.
    """
    saved: List[str] = []
    for mode, index in sorted(modes.items(), key=lambda item: item[1]):
        path = path_of(mode)
        if not path:
            continue
        plots: List[str] = []
        try:
            renderer.set_mode(int(index) + 1, setup_name)
            for chip in sorted(_chips(renderer)):
                plot = f"qdo_{FIELD_QUANTITY}_{int(index) + 1}_{chip}"
                renderer.plot_fields(
                    chip, name=f"NAME:{plot}", QuantityName=FIELD_QUANTITY
                )
                plots.append(plot)
            # plot_fields says nothing when it could not plot: ask Ansys.
            made = [
                str(n) for n in renderer.pinfo.design._fields_calc.GetFieldPlotNames()
            ]  # pylint: disable=protected-access
            if not any(plot in made for plot in plots):
                raise RuntimeError("Ansys made no field plot")
            if save_ansys_picture(renderer, path, with_chips=True):
                _label_picture(
                    path,
                    (labels or {}).get(mode)
                    or f"{mode}: |E| of eigenmode {int(index) + 1}",
                )
                saved.append(path)
        except Exception as error:  # pylint: disable=broad-exception-caught
            log.warning("No field picture of %s saved to %s: %s", mode, path, error)
        finally:
            if plots:
                try:
                    renderer.clear_fields(plots)
                except Exception:  # pylint: disable=broad-exception-caught
                    pass
    return saved


def _chips(renderer) -> set:
    try:
        return set(renderer.design.chips)
    except Exception:  # pylint: disable=broad-exception-caught
        return {"main"}


def _model_objects(modeler) -> List[str]:
    names: List[str] = []
    for group in ("Solids", "Sheets", "Lines"):
        try:
            names += [str(n) for n in modeler.GetObjectsInGroup(group)]
        except Exception:  # pylint: disable=broad-exception-caught
            pass  # an empty group, or none of that kind
    return names


def _drawn_objects(renderer, modeler) -> List[str]:
    """The model's objects but the chips' substrates (named after the chip),
    their ground planes (``ground_<chip>_plane``) and an air region."""
    chips = _chips(renderer)
    around = chips | {f"ground_{chip}_plane" for chip in chips} | {"Region"}
    return [n for n in _model_objects(modeler) if n not in around]


def _ground_planes(renderer, modeler) -> List[str]:
    """The chips' ground planes in the model."""
    grounds = {f"ground_{chip}_plane" for chip in _chips(renderer)}
    return [n for n in _model_objects(modeler) if n in grounds]


def _colour_of(modeler, name: str) -> Optional[tuple]:
    """An object's colour, ``(r, g, b)``; None when Ansys does not say.

    AEDT gives it as one number, red in the lowest byte (``'9416591'``),
    or as ``(r g b)``."""
    try:
        text = str(modeler.GetPropertyValue("Geometry3DAttributeTab", name, "Color"))
        parts = text.strip().strip("()").split()
        if len(parts) == 1:
            value = int(parts[0])
            return (value & 0xFF, (value >> 8) & 0xFF, (value >> 16) & 0xFF)
        r, g, b = (int(x) for x in parts)
        return (r, g, b)
    except Exception:  # pylint: disable=broad-exception-caught
        return None


def _set_colour(modeler, name: str, colour: tuple) -> None:
    """Colour one object; a failure leaves it as it was."""
    r, g, b = colour
    try:
        modeler.ChangeProperty(
            [
                "NAME:AllTabs",
                [
                    "NAME:Geometry3DAttributeTab",
                    ["NAME:PropServers", name],
                    ["NAME:ChangedProps", ["NAME:Color", "R:=", r, "G:=", g, "B:=", b]],
                ],
            ]
        )
    except Exception as error:  # pylint: disable=broad-exception-caught
        log.warning("Could not colour %s in Ansys: %s", name, error)


class CapacitanceMatrixStudy:
    """Base class for capacitance matrix simulations of quantum circuit components in DesignAnalysis.

    When multiple components are rendered in the capacitance matrix analysis, the union of all
    connected components will be represented by a unique name, which becomes a column in the
    resulting capacitance matrix. These capacitance names typically change if you modify which
    components are included in the analysis.

    This class can be used directly for basic capacitance simulations or extended by specialized
    subclasses to calculate specific decay parameters like T1 or kappa.

    Args:
        qiskit_component_names (list): Names of Qiskit Metal components to include in the
            capacitance simulation.
        open_pins (list, optional): Pin connections to leave open (not grounded or connected),
            specified as tuples of (component_name, pin_name). Defaults to an empty list.
        x_buffer_width_mm (float, optional): Width of simulation buffer space in x-direction
            in millimeters. Defaults to 2mm.
        y_buffer_width_mm (float, optional): Width of simulation buffer space in y-direction
            in millimeters. Defaults to 2mm.
        render_qiskit_metal (Callable, optional): Function for rendering the design before
            simulation. If None, the function from DesignAnalysisState will be used when this
            study is part of a DesignAnalysis optimization. Takes the form
            ``render_qiskit_metal(design, **kwargs)``.
        render_qiskit_metal_kwargs (dict, optional): Keyword arguments for the render_qiskit_metal
            function. Defaults to an empty dict.
        percent_error (float, optional): Target percentage error for simulation convergence.
            Defaults to 0.5%.
        nbr_passes (int, optional): Maximum number of mesh refinement passes to perform.
            Defaults to 10.
        hfss_wire_bond_size (int, optional): Size parameter for wire bonds. The
            span is hfss_wire_bond_size * (trace_width + 2 * trace_gap) -- the
            SUBTRACT path's width, not the metal trace's. Defaults to 2, matching
            MiniStudy's default; see MiniStudy for the two geometric constraints
            that fix it.
        hfss_wire_bond_offset (str, optional): Offset parameter for wire bonds (with unit).
            Defaults to "0um".
        hfss_wire_bond_threshold (str, optional): Threshold parameter for wire bonds (with unit).
            Defaults to "300um".
    """

    def __init__(
        self,
        qiskit_component_names: list,
        open_pins: Optional[list] = None,
        x_buffer_width_mm: float = 2,
        y_buffer_width_mm: float = 2,
        render_qiskit_metal: Optional[Callable] = None,
        render_qiskit_metal_kwargs: Optional[dict] = None,
        percent_error: Optional[float] = 0.5,
        nbr_passes: Optional[int] = 10,
        hfss_wire_bond_size: int = 2,
        hfss_wire_bond_offset: str = "0um",
        hfss_wire_bond_threshold: str = "300um",
    ):
        self.qiskit_component_names = qiskit_component_names
        self.open_pins: list = open_pins or []
        self.x_buffer_width_mm = x_buffer_width_mm
        self.y_buffer_width_mm = y_buffer_width_mm

        self.render_qiskit_metal = render_qiskit_metal
        self.render_qiskit_metal_kwargs: dict = render_qiskit_metal_kwargs or {}

        self.percent_error = percent_error
        self.nbr_passes = nbr_passes
        self.hfss_wire_bond_size = hfss_wire_bond_size
        self.hfss_wire_bond_offset = hfss_wire_bond_offset
        self.hfss_wire_bond_threshold = hfss_wire_bond_threshold

        self.capacitance_matrix_fF = None
        """pandas.DataFrame: Capacitance matrix results from simulation in femtofarads (fF).
        Populated by calling simulate_capacitance_matrix().
        """

        self.mode_capacitances_matrix_fF = None
        """dict: Extracted mode capacitances from the capacitance matrix.
        Populated by calling simulate_capacitance_matrix().
        """

    def set_render_qiskit_metal(self, render_qiskit_metal: Callable):
        """Set the rendering function to use before capacitance simulation.

        This method allows updating the rendering function after initialization,
        particularly useful when a CapacitanceMatrixStudy is being used within
        a DesignAnalysis context.

        Args:
            render_qiskit_metal (Callable): Function that renders the design components,
                with signature ``render_qiskit_metal(design, **kwargs)``.

        """
        self.render_qiskit_metal = render_qiskit_metal

    def simulate_capacitance_matrix(
        self,
        design: QDesign,
        picture: Optional[str] = None,
    ):
        """Run the capacitance matrix simulation for the specified design.

        Args:
            design (QDesign): The Qiskit Metal design to simulate.
            picture (str, optional): A .png file: a picture of the model as rendered in
                Q3D is saved there, and how the solve converged, pass by pass,
                beside it (``model_<n>.png`` -> ``passes_<n>.svg``, see
                ``passes_path``). None saves neither.

        Returns:
            pandas.DataFrame: The simulated capacitance matrix in femtofarads (fF).
            Rows and columns correspond to component/island names.

        Note:
            The simulation results are also stored in the capacitance_matrix_fF
            attribute for later use by derived classes.
        """
        if self.render_qiskit_metal is not None:
            self.render_qiskit_metal(design, **self.render_qiskit_metal_kwargs)

        lom_analysis = LOManalysis(design, "q3d")
        lom_analysis.sim.setup.max_passes = self.nbr_passes
        lom_analysis.sim.setup.percent_error = self.percent_error
        lom_analysis.sim.renderer.options["x_buffer_width_mm"] = self.x_buffer_width_mm
        lom_analysis.sim.renderer.options["y_buffer_width_mm"] = self.y_buffer_width_mm
        # Pass the wire-bond options explicitly. Otherwise the renderer falls
        # back to qiskit_metal's default (wb_size=5), which draws oversized,
        # overlapping bonds on tightly spaced meanders.
        lom_analysis.sim.renderer.options["wb_size"] = self.hfss_wire_bond_size
        lom_analysis.sim.renderer.options["wb_threshold"] = (
            self.hfss_wire_bond_threshold
        )
        lom_analysis.sim.renderer.options["wb_offset"] = self.hfss_wire_bond_offset

        sort_ground_cutouts(lom_analysis.sim.renderer)
        lom_analysis.sim.run(
            components=self.qiskit_component_names, open_terminations=self.open_pins
        )
        save_ansys_picture(lom_analysis.sim.renderer, picture)
        stem = os.path.splitext(os.path.basename(str(picture)))[0]
        save_passes(
            lambda: capacitance_passes(
                lom_analysis.sim.renderer.pinfo.setup,
                self.percent_error,
                _min_converged(lom_analysis),
            ),
            passes_path(picture),
            f"Q3D capacitance solve, {type(self).__name__}"
            + (
                f", iteration {stem[len('model_'):]}"
                if stem.startswith("model_")
                else ""
            ),
        )
        self.capacitance_matrix_fF = lom_analysis.sim.capacitance_matrix
        return self.capacitance_matrix_fF


class ModeDecayStudy(ABC, CapacitanceMatrixStudy):
    """Abstract base class for studies that analyze mode decay using capacitance simulations.

    This class extends CapacitanceMatrixStudy to provide a common interface for
    different types of decay studies. Specific decay mechanisms (such as decay into
    charge lines or waveguides) are implemented by subclasses.

    Since capacitance values should be evaluated at the frequency of the specific mode,
    each decay analysis should be performed in a separate ModeDecayStudy instance.

    Args:
        mode (str): Name of the mode being analyzed (e.g., "qubit_1").
        mode_freq_GHz (float): Frequency of the mode in GHz.
        qiskit_component_names (list): Components to include in simulation.
        open_pins (list, optional): Pins to leave open. Defaults to [].
        x_buffer_width_mm (float, optional): X buffer width in mm. Defaults to 2.
        y_buffer_width_mm (float, optional): Y buffer width in mm. Defaults to 2.
        render_qiskit_metal (Callable, optional): Function for rendering the design before
            simulation. If None, the function from DesignAnalysisState will be used when this
            study is part of a DesignAnalysis optimization. Takes the form
            ``render_qiskit_metal(design, **kwargs)``.
        render_qiskit_metal_kwargs (dict, optional): Keyword arguments for the render_qiskit_metal
            function. Defaults to an empty dict.
        percent_error (float, optional): Target simulation error. Defaults to 0.5.
        nbr_passes (int, optional): Maximum simulation passes. Defaults to 10.
        hfss_wire_bond_size (int, optional): Size parameter for wire bonds, see
            CapacitanceMatrixStudy. Defaults to 2.
        hfss_wire_bond_offset (str, optional): Offset parameter for wire bonds (with unit).
            Defaults to "0um".
        hfss_wire_bond_threshold (str, optional): Threshold parameter for wire bonds (with unit).
            Defaults to "300um".

    """

    _decay_parameter_type = None  # To be defined by subclasses

    def __init__(
        self,
        mode: str,
        mode_freq_GHz: float,
        qiskit_component_names: list,
        open_pins: Optional[list] = None,
        x_buffer_width_mm: float = 2,
        y_buffer_width_mm: float = 2,
        render_qiskit_metal: Optional[Callable] = None,
        render_qiskit_metal_kwargs: Optional[dict] = None,
        percent_error: float = 0.5,
        nbr_passes: int = 10,
        hfss_wire_bond_size: int = 2,
        hfss_wire_bond_offset: str = "0um",
        hfss_wire_bond_threshold: str = "300um",
    ):
        super().__init__(
            qiskit_component_names=qiskit_component_names,
            open_pins=open_pins,
            x_buffer_width_mm=x_buffer_width_mm,
            y_buffer_width_mm=y_buffer_width_mm,
            render_qiskit_metal=render_qiskit_metal,
            render_qiskit_metal_kwargs=render_qiskit_metal_kwargs,
            percent_error=percent_error,
            nbr_passes=nbr_passes,
            hfss_wire_bond_size=hfss_wire_bond_size,
            hfss_wire_bond_offset=hfss_wire_bond_offset,
            hfss_wire_bond_threshold=hfss_wire_bond_threshold,
        )
        self.mode = mode
        self.mode_freq_GHz = mode_freq_GHz

    @abstractmethod
    def get_decay_parameter_value(self):
        """Calculate and return the decay parameter value for this mode.

        This abstract method must be implemented by subclasses to compute
        specific decay parameters (T1, kappa, etc.) from the capacitance matrix.

        Returns:
            float: The calculated decay parameter value in appropriate units.
        """
        pass

    def get_decay_parameter_type(self):
        """Get the type of decay parameter this study calculates.

        Returns:
            str: Parameter type identifier (e.g., "charge_line_limited_t1", "kappa").
        """
        return self._decay_parameter_type


class ModeDecayIntoChargeLineStudy(ModeDecayStudy):
    """Study for calculating T1 relaxation time due to decay into a charge line.

    This class calculates the T1 relaxation time limit for a mode (typically a qubit)
    due to its coupling to a charge line. The calculation accounts for the capacitance
    between the mode's islands and the charge line, using either a grounded or floating
    island model depending on the physical configuration.

    Args:
        mode (str): Name of the mode being analyzed (e.g., "qubit_1").
        mode_freq_GHz (float): Frequency of the mode in GHz.
        mode_capacitance_name (str or List[str]): Capacitance name(s) of the mode's islands:

            - For a grounded design: provide a single string with the island name
            - For a floating design: provide a list of two strings with the island names

        charge_line_capacitance_name (str): Capacitance name of the charge line.
        charge_line_impedance_Ohm (float): Impedance of the charge line in Ohms.
        qiskit_component_names (list): Components to include in simulation.
        open_pins (list, optional): Pins to leave open. Defaults to [].
        ground_plane_capacitance_name (str, optional): Capacitance name of the ground plane.
            Required for floating island calculations.
        x_buffer_width_mm (float, optional): X buffer width in mm. Defaults to 2.
        y_buffer_width_mm (float, optional): Y buffer width in mm. Defaults to 2.
        render_qiskit_metal (Callable, optional): Function for rendering the design before
            simulation. If None, the function from DesignAnalysisState will be used when this
            study is part of a DesignAnalysis optimization. Takes the form
            ``render_qiskit_metal(design, **kwargs)``.
        render_qiskit_metal_kwargs (dict, optional): Keyword arguments for the render_qiskit_metal
            function. Defaults to an empty dict.
        percent_error (float, optional): Target simulation error. Defaults to 0.5.
        nbr_passes (int, optional): Maximum simulation passes. Defaults to 10.
        hfss_wire_bond_size (int, optional): Size parameter for wire bonds, see
            CapacitanceMatrixStudy. Defaults to 2.
        hfss_wire_bond_offset (str, optional): Offset parameter for wire bonds (with unit).
            Defaults to "0um".
        hfss_wire_bond_threshold (str, optional): Threshold parameter for wire bonds (with unit).
            Defaults to "300um".

    Note:
        The calculation method differs between grounded and floating designs:

        - Grounded design: Single island capacitively coupled to charge line
        - Floating design: Two islands (e.g., split transmon) coupled to charge line

    """

    _decay_parameter_type = CHARGE_LINE_LIMITED_T1  # type: ignore

    def __init__(
        self,
        mode: str,
        mode_freq_GHz: float,
        mode_capacitance_name: Union[str, List[str]],
        charge_line_capacitance_name: str,
        charge_line_impedance_Ohm: float,
        qiskit_component_names: list,
        open_pins: Optional[list] = None,
        ground_plane_capacitance_name: Optional[str] = None,
        x_buffer_width_mm: float = 2,
        y_buffer_width_mm: float = 2,
        render_qiskit_metal: Optional[Callable] = None,
        render_qiskit_metal_kwargs: Optional[dict] = None,
        percent_error: float = 0.5,
        nbr_passes: int = 10,
        hfss_wire_bond_size: int = 2,
        hfss_wire_bond_offset: str = "0um",
        hfss_wire_bond_threshold: str = "300um",
    ):
        super().__init__(
            mode=mode,
            mode_freq_GHz=mode_freq_GHz,
            qiskit_component_names=qiskit_component_names,
            open_pins=open_pins,
            x_buffer_width_mm=x_buffer_width_mm,
            y_buffer_width_mm=y_buffer_width_mm,
            render_qiskit_metal=render_qiskit_metal,
            render_qiskit_metal_kwargs=render_qiskit_metal_kwargs,
            percent_error=percent_error,
            nbr_passes=nbr_passes,
            hfss_wire_bond_size=hfss_wire_bond_size,
            hfss_wire_bond_offset=hfss_wire_bond_offset,
            hfss_wire_bond_threshold=hfss_wire_bond_threshold,
        )
        self.mode_capacitance_name = mode_capacitance_name
        self.ground_plane_capacitance_name = ground_plane_capacitance_name
        self.charge_line_capacitance_name = charge_line_capacitance_name
        self.charge_line_impedance_Ohm = charge_line_impedance_Ohm
        self.t1_limit_due_to_decay_into_charge_line = None

    def get_t1_limit_due_to_decay_into_charge_line(self) -> float:
        """Calculate the T1 relaxation time limit due to charge line coupling..

        Returns:
            float: The T1 limit in seconds.

        Raises:
            AssertionError: If capacitance_matrix_fF has not been set (run simulate_capacitance_matrix first).
            NotImplementedError: If mode_capacitance_name has an invalid format.

        Note:
            For grounded designs (single island), the function calculates T1 using:

            - The total island self-capacitance
            - The coupling capacitance to the charge line

            For floating designs (two islands), the function uses:

            - The coupling capacitance between islands
            - The capacitances between each island and ground
            - The capacitances between each island and the charge line

        """
        assert (
            self.capacitance_matrix_fF is not None
        ), "capacitance_matrix_fF is not set, you need to run .simulate_capacitance_matrix()."

        # get the charge line name
        charge_line_name = self.charge_line_capacitance_name

        # get ground name
        name_ground = self.ground_plane_capacitance_name

        # get name of islands depending on floating or grounded design
        if isinstance(
            self.mode_capacitance_name, str
        ):  # single island, grounded design
            name_island = self.mode_capacitance_name

            Csum = np.abs(self.capacitance_matrix_fF.loc[name_island, name_island])
            Ccoupling = np.abs(
                self.capacitance_matrix_fF.loc[name_island, charge_line_name]
            )

            self.t1_limit_due_to_decay_into_charge_line = (
                calculate_t1_limit_grounded_lumped_mode_decay_into_chargeline(
                    mode_capacitance_fF=Csum,
                    mode_capacitance_to_charge_line_fF=Ccoupling,
                    mode_freq_GHz=self.mode_freq_GHz,
                    charge_line_impedance=self.charge_line_impedance_Ohm,
                )
            )

        elif (
            isinstance(self.mode_capacitance_name, list)
            and len(self.mode_capacitance_name) == 2
            and all(isinstance(item, str) for item in self.mode_capacitance_name)
        ):  # split transmon, floating
            name_island_A = self.mode_capacitance_name[0]
            name_island_B = self.mode_capacitance_name[1]

            # deconstruct capacitance matrix to compute Ca, Cb, Csum for a split transmon
            Ca0 = np.abs(self.capacitance_matrix_fF.loc[name_island_A, name_ground])
            Cb0 = np.abs(self.capacitance_matrix_fF.loc[name_island_B, name_ground])
            Ca1 = np.abs(
                self.capacitance_matrix_fF.loc[name_island_A, charge_line_name]
            )
            Cb1 = np.abs(
                self.capacitance_matrix_fF.loc[name_island_B, charge_line_name]
            )
            CJ = np.abs(self.capacitance_matrix_fF.loc[name_island_A, name_island_B])

            self.t1_limit_due_to_decay_into_charge_line = (
                calculate_t1_limit_floating_lumped_mode_decay_into_chargeline(
                    mode_freq_GHz=self.mode_freq_GHz,
                    cap_island_a_island_b_fF=CJ,
                    cap_island_a_ground_fF=Ca0,
                    cap_island_a_line_fF=Ca1,
                    cap_island_b_ground_fF=Cb0,
                    cap_island_b_line_fF=Cb1,
                    charge_line_impedance=self.charge_line_impedance_Ohm,
                )
            )

        else:
            raise NotImplementedError(
                "The mode capacitance name must be a string or a list of string matching the name of the island(s)."
            )

        return self.t1_limit_due_to_decay_into_charge_line

    def get_decay_parameter_value(self) -> float:
        """Get the T1 limit due to charge line coupling.

        Returns:
            float: The T1 limit in seconds.
        """
        return self.get_t1_limit_due_to_decay_into_charge_line()


class ResonatorDecayIntoWaveguideStudy(ModeDecayStudy):
    """Study for calculating resonator decay rate (kappa) into a waveguide.

    This class calculates the decay rate (kappa) of a resonator mode into a
    coupled waveguide based on the capacitance between them. The calculation
    uses a simplified model assuming the resonator and waveguide have the same
    impedance.

    Args:
        mode (str): Name of the resonator mode being analyzed.
        mode_freq_GHz (float): Frequency of the resonator mode in GHz.
        resonator_name (str): Capacitance name of the resonator in the simulation.
        waveguide_name (str): Capacitance name of the waveguide in the simulation.
        impedance_ohm (float): Impedance of both the waveguide and resonator in Ohms.
        qiskit_component_names (list): Components to include in simulation.
        resonator_type (Literal["lambda_4", "lambda_2"]): Type of resonator:

            - "lambda_4": Quarter-wavelength resonator
            - "lambda_2": Half-wavelength resonator

        open_pins (list, optional): Pins to leave open. Defaults to [].
        x_buffer_width_mm (float, optional): X buffer width in mm. Defaults to 2.
        y_buffer_width_mm (float, optional): Y buffer width in mm. Defaults to 2.
        render_qiskit_metal (Callable, optional): Function for rendering the design before
            simulation. If None, the function from DesignAnalysisState will be used when this
            study is part of a DesignAnalysis optimization. Takes the form
            ``render_qiskit_metal(design, **kwargs)``.
        render_qiskit_metal_kwargs (dict, optional): Keyword arguments for the render_qiskit_metal
            function. Defaults to an empty dict.
        percent_error (float, optional): Target simulation error. Defaults to 0.5.
        nbr_passes (int, optional): Maximum simulation passes. Defaults to 10.
        hfss_wire_bond_size (int, optional): Size parameter for wire bonds, see
            CapacitanceMatrixStudy. Defaults to 2.
        hfss_wire_bond_offset (str, optional): Offset parameter for wire bonds (with unit).
            Defaults to "0um".
        hfss_wire_bond_threshold (str, optional): Threshold parameter for wire bonds (with unit).
            Defaults to "300um".

    Note:
        The calculation differs between quarter-wavelength and half-wavelength resonators:

        - Quarter-wavelength (lambda/4): kappa value is doubled compared to half-wavelength
        - Half-wavelength (lambda/2): standard calculation

    """

    _decay_parameter_type = KAPPA  # type: ignore

    def __init__(
        self,
        mode: str,
        mode_freq_GHz: float,
        resonator_name: str,
        waveguide_name: str,
        impedance_ohm: float,
        qiskit_component_names: list,
        resonator_type: Literal["lambda_4", "lambda_2"],
        open_pins: Optional[list] = None,
        x_buffer_width_mm: float = 2,
        y_buffer_width_mm: float = 2,
        render_qiskit_metal: Optional[Callable] = None,
        render_qiskit_metal_kwargs: Optional[dict] = None,
        percent_error: float = 0.5,
        nbr_passes: int = 10,
        hfss_wire_bond_size: int = 2,
        hfss_wire_bond_offset: str = "0um",
        hfss_wire_bond_threshold: str = "300um",
    ):
        super().__init__(
            mode=mode,
            mode_freq_GHz=mode_freq_GHz,
            qiskit_component_names=qiskit_component_names,
            open_pins=open_pins,
            x_buffer_width_mm=x_buffer_width_mm,
            y_buffer_width_mm=y_buffer_width_mm,
            render_qiskit_metal=render_qiskit_metal,
            render_qiskit_metal_kwargs=render_qiskit_metal_kwargs,
            percent_error=percent_error,
            nbr_passes=nbr_passes,
            hfss_wire_bond_size=hfss_wire_bond_size,
            hfss_wire_bond_offset=hfss_wire_bond_offset,
            hfss_wire_bond_threshold=hfss_wire_bond_threshold,
        )
        self.resonator_name = resonator_name
        self.waveguide_name = waveguide_name
        self.impedance_ohm = impedance_ohm
        self.resonator_type = resonator_type
        self.kappa = None

    def get_kappa_estimate(self) -> float:
        """Calculate the resonator decay rate (kappa) into the waveguide.

        This method extracts the coupling capacitance between the resonator and waveguide
        from the simulation results and calculates the decay rate using a simplified model.
        The calculation assumes the resonator and waveguide have the same impedance.

        Returns:
            float: The estimated kappa (decay rate) in Hz.

        Raises:
            AssertionError: If capacitance_matrix_fF has not been set (run simulate_capacitance_matrix first).

        Note:
            The formula used is: κ = Z₀²·ω³·C²/π/(2π)
            Where:

            - Z₀ is the impedance (ohms)
            - ω is the angular frequency (2π·f)
            - C is the coupling capacitance (fF)

            For quarter-wavelength resonators, the result is doubled.
        """
        assert (
            self.capacitance_matrix_fF is not None
        ), "capacitance_matrix_fF is not set, you need to run .simulate_capacitance_matrix()."

        omega = self.mode_freq_GHz * 2 * np.pi

        Ccoupling = np.abs(
            self.capacitance_matrix_fF.loc[self.resonator_name, self.waveguide_name]
        )

        Z0 = self.impedance_ohm
        unit_conversion = 1e-3  # GHz^3 * fF^2
        kappa = Z0**2 * omega**3 * Ccoupling**2 / np.pi / (2 * np.pi) * unit_conversion

        if self.resonator_type == "lambda_4":
            kappa *= 2

        self.kappa = kappa
        return kappa

    def get_decay_parameter_value(self) -> float:
        """Get the resonator decay rate (kappa) into the waveguide.

        Returns:
            float: The estimated kappa (decay rate) in Hz.
        """
        return self.get_kappa_estimate()
