"""What kind of element each mode is, and the frequencies it can take:
the project's ``modes.yaml``, and the report's picture of where every
mode's target sits.

``modes.yaml``, beside ``design_variables.json``::

    coupler_1to2:
      kind: squid      # transmon (the default for a mode with a junction),
                       # squid, ats, linc, resonator or cavity
      asymmetry: 0     # squid: |Ej1 - Ej2| / (Ej1 + Ej2), 0 if not given
    qubit_1:
      range: [3.9, 4.4]  # GHz, any kind: the band as given
    resonator_RF1:
      role: filter     # the row's shade in the picture; by default the
                       # mode's type, its name up to the first "_"

A squid's band is worked out from its frequency at zero flux (simulated,
or from the junctions fabricated) down to half a flux quantum, where its
Ej is ``asymmetry`` times as large. An ATS or a LINC has no such model
here: give its ``range``. A kind is one entry of ``KINDS``; a new one
(its band from its own formula) is one more entry.
"""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any, Callable

import yaml

MODES_FILE = "modes.yaml"

Band = tuple[float, float]


def _fixed(mode: dict, f_max: float | None, alpha: float | None) -> Band | None:
    return None


def _squid(mode: dict, f_max: float | None, alpha: float | None) -> Band | None:
    from qdesignoptimizer.estimation.junction import squid_frequency_range

    if not f_max or not alpha:
        return None
    return squid_frequency_range(f_max, abs(alpha), float(mode.get("asymmetry") or 0))


#: kind -> (what it is, its band from (its entry, f at its highest, |α|)
#: when no ``range`` is given).
KINDS: dict[str, tuple[str, Callable[..., Band | None]]] = {
    "transmon": ("fixed-frequency transmon", _fixed),
    "squid": ("SQUID: tunes down from zero flux", _squid),
    "ats": ("asymmetrically threaded SQUID: its range as given", _fixed),
    "linc": ("LINC coupler: its range as given", _fixed),
    "resonator": ("linear resonator", _fixed),
    "cavity": ("3D cavity", _fixed),
}


def load(project_root: Path) -> dict[str, dict]:
    """``{mode: {"kind", "asymmetry", "range", "role"}}``, each as far as
    given, from the project's ``modes.yaml`` ({} without one).

    Raises:
        ValueError: For an unknown kind, an asymmetry outside [0, 1] or a
            range that is not two numbers, naming the mode.
    """
    path = Path(project_root) / MODES_FILE
    try:
        data = yaml.safe_load(path.read_text("utf-8"))
    except FileNotFoundError:
        return {}
    except (UnicodeDecodeError, yaml.YAMLError) as exc:
        raise ValueError(f"{MODES_FILE}: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"{MODES_FILE}: a mode per key, not {type(data).__name__}")
    out = {}
    for name, entry in data.items():
        if not isinstance(entry, (dict, type(None))):
            raise ValueError(
                f"{MODES_FILE}: {name}: give it keys, e.g. kind: squid, not {entry!r}"
            )
        entry = dict(entry or {})
        kind = str(entry.pop("kind", None) or "").lower()
        if kind and kind not in KINDS:
            raise ValueError(
                f"{MODES_FILE}: {name}: kind {kind!r} is none of {sorted(KINDS)}"
            )
        if kind:  # none given: what the mode's targets say it is
            entry["kind"] = kind
        if "role" in entry:
            role = entry["role"]
            if not isinstance(role, str) or not role.strip():
                raise ValueError(f"{MODES_FILE}: {name}: role is a word, e.g. filter")
            entry["role"] = role.strip().lower()
        if entry.get("asymmetry") is not None:
            entry["asymmetry"] = _asymmetry(f"{MODES_FILE}: {name}", entry["asymmetry"])
        if "range" in entry:
            band = entry["range"]
            if (
                not isinstance(band, (list, tuple))
                or len(band) != 2
                or not all(isinstance(v, (int, float)) for v in band)
            ):
                raise ValueError(f"{MODES_FILE}: {name}: range is [low, high] in GHz")
            entry["range"] = (min(band) * 1e9, max(band) * 1e9)
        out[str(name)] = entry
    return out


def kind_of(modes: dict[str, dict], mode: str, default: str = "transmon") -> str:
    return (modes.get(mode) or {}).get("kind") or default


def role_of(modes: dict[str, dict], mode: str) -> str:
    """What the mode is for, which shades its row in the picture: its
    ``role`` in modes.yaml, or its type -- QDO names a mode
    ``<type>_<identifier>`` (qubit, cavity, resonator, coupler)."""
    return (modes.get(mode) or {}).get("role") or str(mode).split("_")[0].lower()


#: Row shades for the usual roles; any other role takes the next of
#: ``_SPARE_SHADES``.
ROLE_SHADES = {
    "qubit": "#e3f2fd",
    "cavity": "#e8f5e9",
    "resonator": "#fff8e1",
    "filter": "#fbe9e7",
    "coupler": "#f3e5f5",
}
_SPARE_SHADES = ["#e0f7fa", "#f1f8e9", "#fce4ec", "#ede7f6", "#eceff1"]


def _shades(roles: list[str]) -> dict[str, str]:
    spare = iter(_SPARE_SHADES * (len(roles) // len(_SPARE_SHADES) + 1))
    return {r: ROLE_SHADES.get(r) or next(spare) for r in roles}


def band(
    modes: dict[str, dict], mode: str, f_max: float | None, alpha: float | None
) -> Band | None:
    """The frequencies (Hz) ``mode`` can take: its ``range`` as given, or
    what its kind works out from ``f_max`` (its frequency at the top of
    its range) and ``alpha``; None for a fixed one."""
    entry = modes.get(mode) or {}
    if entry.get("range"):
        return entry["range"]
    return KINDS[kind_of(modes, mode)][1](entry, f_max, alpha)


def picture(lanes: list[dict]) -> dict[str, str] | None:
    """Where every mode's target sits on one frequency axis: a lane per
    mode, ``{"mode", "kind", "role", "target", "simulated", "fabricated",
    "band", "band_fab"}`` (Hz; any may be None). ``{"png": <base64>,
    "caption"}``, or None with no lane."""
    lanes = [lane for lane in lanes if _any_frequency(lane)]
    if not lanes:
        return None
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch

    lanes = sorted(lanes, key=_lane_order, reverse=True)
    figure = Figure(figsize=(7.5, 0.42 * len(lanes) + 1.3), dpi=150)
    axes = figure.add_subplot()
    ghz = 1e-9
    roles = list(dict.fromkeys(lane["role"] for lane in lanes if lane.get("role")))
    shades = _shades(roles)
    for y, lane in enumerate(lanes):
        if lane.get("role"):
            axes.axhspan(
                y - 0.5, y + 0.5, color=shades[lane["role"]], linewidth=0, zorder=0
            )
        for key, colour, alpha in (
            ("band", "#5c6bc0", 0.22),
            ("band_fab", "#ef6c00", 0.18),
        ):
            if lane.get(key):
                low, high = lane[key]
                axes.barh(
                    y,
                    (high - low) * ghz,
                    left=low * ghz,
                    height=0.55 if key == "band" else 0.3,
                    color=colour,
                    alpha=alpha,
                    linewidth=0,
                )
        if lane.get("target"):
            axes.plot(lane["target"] * ghz, y, "|", color="#263238", ms=16, mew=2)
            axes.annotate(
                f"{lane['target'] * ghz:.3f}",
                (lane["target"] * ghz, y),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
                fontsize=6.5,
                color="#263238",
            )
        if lane.get("simulated"):
            axes.plot(lane["simulated"] * ghz, y, "o", color="#1565c0", ms=5)
        if lane.get("fabricated"):
            axes.plot(
                lane["fabricated"] * ghz,
                y,
                "o",
                mfc="none",
                mec="#ef6c00",
                mew=1.5,
                ms=7,
            )
    axes.set_yticks(
        range(len(lanes)),
        [
            f"{lane['mode']}" + (f"  ({lane['kind']})" if lane.get("kind") else "")
            for lane in lanes
        ],
        fontsize=8,
    )
    axes.set_ylim(-0.5, len(lanes) - 0.5)
    axes.set_xlabel("Frequency (GHz)", fontsize=8)
    axes.tick_params(axis="x", labelsize=8)
    axes.grid(axis="x", color="#eceff1")
    axes.set_axisbelow(True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    handles = [
        axes.plot([], [], "|", color="#263238", ms=10, mew=2)[0],
        axes.plot([], [], "o", color="#1565c0", ms=5)[0],
        axes.plot([], [], "o", mfc="none", mec="#ef6c00", mew=1.5, ms=7)[0],
        Patch(color="#5c6bc0", alpha=0.3),
        Patch(color="#ef6c00", alpha=0.3),
    ]
    labels = [
        "target",
        "simulated",
        "from fabrication",
        "tuning range",
        "range from fabrication",
    ]
    shown = [
        (h, label)
        for h, label, key in zip(
            handles,
            labels,
            ("target", "simulated", "fabricated", "band", "band_fab"),
        )
        if any(lane.get(key) for lane in lanes)
    ]
    # The row shades in the order the rows run, top down.
    shown += [
        (Patch(facecolor=shades[r], edgecolor="#b0bec5"), r) for r in reversed(roles)
    ]
    axes.legend(
        [h for h, _ in shown],
        [label for _, label in shown],
        fontsize=7,
        ncol=min(len(shown), 5),
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        frameon=False,
    )
    figure.tight_layout()
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png")
    return {
        "png": base64.b64encode(buffer.getvalue()).decode("ascii"),
        "caption": (
            "Where each mode's target sits (its value above the mark), with "
            "what the latest study that tuned it simulated and, where "
            "fabrication gave the junction, the frequency that follows. A "
            "band is the range a tunable mode can take (modes.yaml)."
        ),
    }


_HEADER = """\
# What kind of element each mode is, and the frequencies it can take:
# drawn as a band in the report's frequency picture.
#   kind:      transmon (the default for a mode with a junction), squid,
#              ats, linc, resonator or cavity
#   asymmetry: a squid's |Ej1 - Ej2| / (Ej1 + Ej2); its band runs from
#              half a flux quantum up to zero flux (0: down to 0 Hz)
#   range:     [low, high] in GHz, any kind: the band as given (an ATS's
#              or a LINC's, or one measured)
#   role:      the shade of its row, e.g. filter; by default the mode's
#              type (qubit, cavity, resonator, coupler)
"""


def editor(project_root: Path, found: dict[str, str]) -> dict:
    """The rows to edit: every mode in ``modes.yaml`` and every one in
    ``found`` (``{mode: its kind when not given}``), ``{"rows": [{"mode",
    "kind", "asymmetry", "low", "high"}], "kinds": {kind: what it is},
    "file", "text", "problem"}``: ``text`` is the file's, ``problem`` why
    it did not read (its modes are then left out)."""
    problem, path = "", Path(project_root) / MODES_FILE
    try:
        given = load(project_root)
    except ValueError as exc:
        given, problem = {}, str(exc)
    rows = []
    for mode in sorted(set(given) | set(found)):
        entry = given.get(mode) or {}
        low, high = entry.get("range") or (None, None)
        asymmetry = entry.get("asymmetry")
        default = found.get(mode) or "transmon"
        rows.append(
            {
                "mode": mode,
                "kind": entry.get("kind") or default,
                # Not a column: the kind shown when the file gives none,
                # which ``save`` then does not write as if chosen.
                "default_kind": default,
                "asymmetry": "" if asymmetry is None else asymmetry,
                "low": "" if low is None else round(low / 1e9, 6),
                "high": "" if high is None else round(high / 1e9, 6),
            }
        )
    return {
        "rows": rows,
        "kinds": {kind: text for kind, (text, _) in KINDS.items()},
        "file": str(path),
        "text": path.read_text("utf-8", errors="replace") if path.exists() else "",
        "problem": problem,
    }


def save(project_root: Path, rows: list[dict]) -> Path:
    """Write ``modes.yaml`` from the editor's rows, keeping the file's
    comments at its top, its line ends and any other key a mode has
    there. A mode the file gives no kind keeps none while its row shows
    the editor's default (``default_kind``): only a kind chosen is
    written. The file is replaced whole (``state.write_text``).

    Raises:
        ValueError: For an unknown kind, a number that does not read, an
            asymmetry outside [0, 1] or half a range, naming the mode; and
            for a file that does not read: what is in it would be lost.
    """
    from ..engine import state as st

    load(project_root)
    path = Path(project_root) / MODES_FILE
    windows = path.exists() and b"\r\n" in path.read_bytes()
    text = path.read_text("utf-8") if path.exists() else ""
    raw = yaml.safe_load(text) or {}
    out: dict[str, dict] = {}
    for row in rows:
        mode = str(row.get("mode") or "").strip()
        if not mode:
            continue
        kind = str(row.get("kind") or "transmon").strip().lower()
        if kind not in KINDS:
            raise ValueError(f"{mode}: kind {kind!r} is none of {sorted(KINDS)}")
        previous = raw.get(mode)
        unset = not (isinstance(previous, dict) and previous.get("kind"))
        entry: dict[str, Any] = {}
        if not (unset and kind == str(row.get("default_kind") or "").lower()):
            entry["kind"] = kind
        entry.update(
            (k, v)
            for k, v in (previous if isinstance(previous, dict) else {}).items()
            if k not in ("kind", "asymmetry", "range")
        )
        asymmetry = _asymmetry(mode, row.get("asymmetry"))
        if asymmetry is not None:
            entry["asymmetry"] = asymmetry
        low = _editor_number(mode, "low", row.get("low"))
        high = _editor_number(mode, "high", row.get("high"))
        if (low is None) != (high is None):
            raise ValueError(f"{mode}: give both ends of the range, or neither")
        if low is not None and high is not None:
            entry["range"] = [min(low, high), max(low, high)]
        if entry or mode in raw:  # a mode only found, as found: not written
            out[mode] = entry
    header = []
    for line in text.splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            break
        header.append(line)
    while header and not header[-1].strip():
        header.pop()
    head = "\n".join(header) + "\n" if header else _HEADER
    new = head + (
        yaml.safe_dump(
            dict(sorted(out.items())),
            sort_keys=False,
            default_flow_style=None,
            allow_unicode=True,
        )
        if out
        else ""
    )
    st.write_text(path, new.replace("\n", "\r\n") if windows else new)
    return path


def _asymmetry(mode: str, value) -> float | None:
    asymmetry = _editor_number(mode, "asymmetry", value)
    if asymmetry is not None and not 0 <= asymmetry <= 1:
        raise ValueError(f"{mode}: asymmetry {asymmetry} is not in [0, 1]")
    return asymmetry


def _editor_number(mode: str, what: str, value) -> float | None:
    if value is None or str(value).strip() == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{mode}: {what} {value!r} is not a number") from None


def _any_frequency(lane: dict) -> bool:
    return any(lane.get(k) for k in ("target", "simulated", "fabricated", "band"))


def _lane_order(lane: dict) -> float:
    for key in ("target", "simulated", "fabricated"):
        if lane.get(key):
            return float(lane[key])
    return float((lane.get("band") or (0.0, 0.0))[1])
