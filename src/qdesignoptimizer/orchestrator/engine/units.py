"""Units: one small table, not a general units library.

A unit is a scale (to SI) and a dimension over length, time, capacitance
and inductance; frequency is 1/time (``Hz`` = ``1/s``). Units are written
in the store's own notation: a name from :data:`NAMES`, or products and
quotients of them with optional integer powers (``Hz/um``, ``um^2``,
``1/s``). ``""`` is dimensionless. A quantity outside an expression is
written ``<number>[ ]<unit>`` (``8177um``, ``"110.33 um"``).

What uses it: parameter specs (a parameter's unit), the declared
outputs of analyses and the unit tracking of expressions.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

#: The dimensions, in the order of :attr:`Unit.dims`.
DIMENSIONS = ("length", "time", "capacitance", "inductance")

_L, _T, _C, _I = (
    (1.0, 0.0, 0.0, 0.0),
    (0.0, 1.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 0.0),
    (0.0, 0.0, 0.0, 1.0),
)
_PER_T = (0.0, -1.0, 0.0, 0.0)

#: Every unit name: its scale to SI and its dimension.
NAMES: dict[str, tuple[float, tuple[float, ...]]] = {
    "nm": (1e-9, _L),
    "um": (1e-6, _L),
    "µm": (1e-6, _L),
    # The Greek letter: Python reads the micro sign of an identifier as it
    # (NFKC), so ``55*µm`` in an expression arrives as this name.
    "\u03bcm": (1e-6, _L),
    "mm": (1e-3, _L),
    "m": (1.0, _L),
    "s": (1.0, _T),
    "ms": (1e-3, _T),
    "us": (1e-6, _T),
    "µs": (1e-6, _T),
    "\u03bcs": (1e-6, _T),
    "ns": (1e-9, _T),
    "Hz": (1.0, _PER_T),
    "kHz": (1e3, _PER_T),
    "MHz": (1e6, _PER_T),
    "GHz": (1e9, _PER_T),
    "fF": (1e-15, _C),
    "pF": (1e-12, _C),
    "nH": (1e-9, _I),
    "pH": (1e-12, _I),
}

#: Two dimension exponents closer than this are the same (``sqrt``
#: makes fractional ones).
TOLERANCE = 1e-9


class UnitError(ValueError):
    """A unit or quantity that cannot be read, or two that do not fit."""


@dataclass(frozen=True)
class Unit:
    """A unit: ``scale`` times SI, of dimension ``dims``, written ``name``."""

    scale: float
    dims: tuple[float, ...]
    name: str

    @property
    def dimensionless(self) -> bool:
        return all(abs(d) < TOLERANCE for d in self.dims)

    def same_dimension(self, other: Unit) -> bool:
        return all(abs(a - b) < TOLERANCE for a, b in zip(self.dims, other.dims))

    def __mul__(self, other: Unit) -> Unit:
        return Unit(
            self.scale * other.scale,
            tuple(a + b for a, b in zip(self.dims, other.dims)),
            _join(self.name, "*", other.name),
        )

    def __truediv__(self, other: Unit) -> Unit:
        return Unit(
            self.scale / other.scale,
            tuple(a - b for a, b in zip(self.dims, other.dims)),
            _join(self.name, "/", other.name),
        )

    def __pow__(self, exponent: float) -> Unit:
        name = self.name
        if name and exponent != 1:
            name = (
                f"({name})^{exponent:g}"
                if re.search(r"[*/]", name)
                else (f"{name}^{exponent:g}")
            )
        return Unit(self.scale**exponent, tuple(d * exponent for d in self.dims), name)

    def describe(self) -> str:
        """The dimension in words, for messages: ``1/time``, ``length``."""
        up = [_power(n, d) for n, d in zip(DIMENSIONS, self.dims) if d > TOLERANCE]
        down = [_power(n, -d) for n, d in zip(DIMENSIONS, self.dims) if d < -TOLERANCE]
        if not up and not down:
            return "dimensionless"
        top = "*".join(up) or "1"
        return f"{top}/{'*'.join(down)}" if down else top


DIMENSIONLESS = Unit(1.0, (0.0, 0.0, 0.0, 0.0), "")


def _power(name: str, exponent: float) -> str:
    return name if abs(exponent - 1) < TOLERANCE else f"{name}^{exponent:g}"


def _join(a: str, op: str, b: str) -> str:
    if not b:
        return a
    if not a:
        return b if op == "*" else f"1/{b}"
    return f"{a}{op}{b}"


_FACTOR = re.compile(r"^\s*([A-Za-zµμ]+|1)\s*(?:\^\s*(-?\d+))?\s*$")


def parse_unit(text: str | None) -> Unit:
    """A unit from its written form.

    Raises:
        UnitError: For a name not in :data:`NAMES` or a malformed form.
    """
    if text is None:
        raise UnitError("no unit (None is not a unit)")
    text = str(text).strip()
    if not text:
        return DIMENSIONLESS
    scale, dims = 1.0, [0.0, 0.0, 0.0, 0.0]
    # Split on * and /, keeping the operator in front of each factor.
    parts = re.split(r"([*/])(?!\*)", text.replace("**", "^"))
    op = "*"
    for part in parts:
        if part in ("*", "/"):
            op = part
            continue
        match = _FACTOR.match(part)
        if not match:
            raise UnitError(f"cannot read the unit {text!r} (at {part.strip()!r})")
        name, power = match.group(1), int(match.group(2) or 1)
        if name == "1":
            if power != 1:
                raise UnitError(f"cannot read the unit {text!r}")
            continue
        if name not in NAMES:
            raise UnitError(
                f"unknown unit {name!r} in {text!r}; known: {', '.join(NAMES)}"
            )
        sign = 1 if op == "*" else -1
        s, d = NAMES[name]
        scale *= s ** (sign * power)
        for i, x in enumerate(d):
            dims[i] += sign * power * x
    return Unit(scale, tuple(dims), text)


_QUANTITY = re.compile(r"^\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*(.*?)\s*$")


def parse_quantity(value) -> tuple[float, Unit]:
    """A number and its unit from ``8177um``, ``"110.33 um"``, ``5e6`` or
    a plain number (dimensionless).

    Raises:
        UnitError: For anything else.
    """
    if isinstance(value, bool):
        raise UnitError(f"{value!r} is not a quantity")
    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            raise UnitError(f"{value!r} is not a finite number")
        return float(value), DIMENSIONLESS
    match = _QUANTITY.match(str(value))
    if not match:
        raise UnitError(f"cannot read {value!r} as <number>[ ]<unit>")
    number = float(match.group(1))
    if not math.isfinite(number):
        raise UnitError(f"{value!r} is not a finite number")
    return number, parse_unit(match.group(2))


def convert(value: float, unit: Unit | str, to: Unit | str) -> float:
    """``value`` in ``unit``, expressed in ``to``.

    Raises:
        UnitError: When the two are of different dimensions.
    """
    a = parse_unit(unit) if isinstance(unit, str) else unit
    b = parse_unit(to) if isinstance(to, str) else to
    if not a.same_dimension(b):
        raise UnitError(
            f"cannot convert {a.name or 'a number'} ({a.describe()}) to "
            f"{b.name or 'a number'} ({b.describe()})"
        )
    out = value * a.scale / b.scale
    return out if math.isfinite(out) else float("nan")


def check_unit(text) -> str | None:
    """A problem with a written unit, or None. ``None`` itself (a value
    that is not a number) is allowed."""
    if text is None:
        return None
    try:
        parse_unit(text)
    except UnitError as exc:
        return str(exc)
    return None
