"""Numeric expressions over two mappings, ``p`` and ``v``.

The file form of a QDO ``prop_to``: ``"v['design_var_length_x'] ** -1.17
* abs(p['qubit_freq'] - p['resonator_freq'])"``. Parsed once, checked
against a whitelist, evaluated without ``eval``:

* numbers (always as float, so ``10 ** 10 ** 10`` overflows at once
  instead of hanging on an integer power);
* ``p[<string>]`` and ``v[<string>]``, the only subscripts;
* ``+ - * / ** %``, unary ``-`` / ``+``;
* the functions ``abs sqrt exp log log10 min max`` and the constants
  ``pi`` and ``e``.

Nothing else: no attributes, no other names, no other calls.

With ``units=True`` (where an expression sets a design variable, a
parameter target or a sweep list) it also takes

* ``r['<entry>']['<output>']``: an output of another study, with its
  unit, and ``err(r[...][...])``, that output's error;
* unit names as constants (``55*um``, ``7*GHz``);

and tracks units through the arithmetic (``units.py``): ``+ - %`` and
``min``/``max`` need one dimension; ``*`` and ``/`` combine them; ``**``
on a quantity needs a constant exponent; ``abs`` keeps the unit,
``sqrt`` halves it, other functions take a dimensionless argument; a
bare number added to a quantity with a unit is refused. Without
``units`` (``prop_to``, a MiniStudy's values) ``r`` and unit names are
refused, so a mm and a um value never meet unnoticed.
"""

from __future__ import annotations

import ast
import itertools
import math
import operator
from typing import Any, Callable, Mapping

from . import units as u


def _power(base: float, exponent: float) -> float:
    """``base ** exponent``, refused where it is not a real number."""
    value = base**exponent
    if isinstance(value, complex):
        raise ValueError(
            f"{base:g} ** {exponent:g} is not a real number (a negative base "
            "to a fractional power)"
        )
    return value


_BIN = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: _power,
    ast.Mod: operator.mod,
}
_UNARY: dict[type, Callable] = {ast.USub: operator.neg, ast.UAdd: operator.pos}
FUNCTIONS: dict[str, Callable] = {
    "abs": abs,
    "sqrt": math.sqrt,
    "exp": math.exp,
    "log": math.log,
    "log10": math.log10,
    "min": min,
    "max": max,
}
#: How many arguments each function takes: ``(fewest, most)``.
ARITY: dict[str, tuple[int, float]] = {
    "abs": (1, 1),
    "sqrt": (1, 1),
    "exp": (1, 1),
    "log": (1, 2),
    "log10": (1, 1),
    "min": (2, math.inf),
    "max": (2, math.inf),
}
CONSTANTS = {"pi": math.pi, "e": math.e}
MAPPINGS = ("p", "v")


class ExpressionError(ValueError):
    """An expression is malformed, or reads a key that is not there."""


class Expression:
    """A parsed, whitelisted expression of ``p`` and ``v`` (and, with
    ``units``, ``r``).

    Args:
        text: The expression.
        units: Allow ``r``, ``err`` and unit names, for
            :meth:`quantity`.

    Raises:
        ExpressionError: If it uses anything outside the whitelist.
    """

    def __init__(self, text: str, units: bool = False):
        self.text = str(text).strip()
        self.units = units
        try:
            self._tree = ast.parse(self.text, mode="eval").body
        except SyntaxError as exc:
            raise ExpressionError(
                f"invalid expression {self.text!r}: {exc.msg}"
            ) from exc
        self.keys: dict[str, set[str]] = {"p": set(), "v": set()}
        #: The ``(entry, output)`` pairs of ``r`` it reads.
        self.results: set[tuple[str, str]] = set()
        self._check(self._tree)

    def _check(self, node: ast.AST) -> None:
        ref = _r_ref(node) if self.units else None
        if ref is not None:
            self.results.add(ref)
            return
        if (
            self.units
            and isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "err"
        ):
            inner = _r_ref(node.args[0]) if len(node.args) == 1 else None
            if inner is None or node.keywords:
                raise ExpressionError(
                    f"err takes one r['<entry>']['<output>'], in {self.text!r}"
                )
            self.results.add(inner)
            return
        if self.units and isinstance(node, ast.Name) and node.id in u.NAMES:
            return
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float)) or isinstance(node.value, bool):
                raise ExpressionError(
                    f"{node.value!r} is not a number in {self.text!r}"
                )
            return
        if isinstance(node, ast.Name):
            if node.id not in CONSTANTS:
                hint = (
                    " (unit names and r[...] are taken only where a value "
                    "with a unit is set)"
                    if node.id in u.NAMES or node.id in ("r", "err")
                    else ""
                )
                raise ExpressionError(
                    f"name {node.id!r} in {self.text!r}: write p['...'] or "
                    f"v['...'] (constants: {', '.join(CONSTANTS)}){hint}"
                )
            return
        if isinstance(node, ast.Subscript):
            key = _subscript_key(node)
            if not (
                isinstance(node.value, ast.Name)
                and node.value.id in MAPPINGS
                and isinstance(key, str)
            ):
                raise ExpressionError(
                    "only p['<name>'] and v['<name>']"
                    + (" and r['<entry>']['<output>']" if self.units else "")
                    + f" may be indexed, in {self.text!r}"
                )
            self.keys[node.value.id].add(key)
            return
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
            self._check(node.left)
            self._check(node.right)
            return
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            self._check(node.operand)
            return
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in FUNCTIONS
            and not node.keywords
        ):
            fewest, most = ARITY[node.func.id]
            if not fewest <= len(node.args) <= most:
                takes = (
                    f"{fewest}"
                    if most == fewest
                    else (
                        f"{fewest} or more"
                        if most == math.inf
                        else f"{fewest} to {most}"
                    )
                )
                raise ExpressionError(
                    f"{node.func.id} takes {takes} argument(s), not "
                    f"{len(node.args)}, in {self.text!r}"
                )
            for arg in node.args:
                self._check(arg)
            return
        raise ExpressionError(f"{type(node).__name__} is not allowed in {self.text!r}")

    def __call__(self, p: Mapping[str, Any], v: Mapping[str, Any]) -> float:
        """Evaluate with these two mappings (bare numbers, no units)."""
        if self.results:
            raise ExpressionError(f"{self.text!r} reads r: evaluate it with units")
        return self._eval(self._tree, {"p": p, "v": v})

    def _eval(self, node, maps):
        if isinstance(node, ast.Constant):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id not in CONSTANTS:
                raise ExpressionError(
                    f"{node.id!r} is a unit: evaluate {self.text!r} with units"
                )
            return CONSTANTS[node.id]
        if isinstance(node, ast.Subscript):
            key = _subscript_key(node)
            mapping = maps[node.value.id]
            try:
                value = mapping[key]
            except KeyError as exc:
                raise ExpressionError(
                    f"{node.value.id}[{key!r}] is not there " f"(in {self.text!r})"
                ) from exc
            return _to_float(value)
        if isinstance(node, ast.BinOp):
            return _BIN[type(node.op)](
                self._eval(node.left, maps), self._eval(node.right, maps)
            )
        if isinstance(node, ast.UnaryOp):
            return _UNARY[type(node.op)](self._eval(node.operand, maps))
        return FUNCTIONS[node.func.id](*(self._eval(a, maps) for a in node.args))

    def __repr__(self) -> str:
        return f"Expression({self.text!r})"

    # -- with units --------------------------------------------------------

    def quantity(
        self,
        p: Mapping[str, Any],
        v: Mapping[str, Any],
        r: Mapping[str, Mapping[str, Mapping]] | None = None,
        p_units: Mapping[str, str | None] | None = None,
    ) -> tuple[float, u.Unit]:
        """The value and its unit. ``p`` values are in ``p_units`` (a
        parameter without one cannot be read here); ``v`` values carry
        their units (``"110.33 um"``); ``r`` is ``{entry: {output:
        {"value", "unit", "error"}}}``.

        Raises:
            ExpressionError: For a missing value, or units that do not fit.
        """
        if not self.units:
            raise ExpressionError(f"{self.text!r} was not read with units")
        ctx = {"p": p, "v": v, "r": r or {}, "p_units": p_units or {}}
        try:
            return self._q(self._tree, ctx)
        except u.UnitError as exc:
            raise ExpressionError(f"{exc} (in {self.text!r})") from exc

    def to_unit(self, target: str | None, *args, **kwargs) -> float:
        """The value expressed in ``target`` (None or "": a plain number;
        the result must then be dimensionless).

        Raises:
            ExpressionError: When the result is of another dimension.
        """
        value, unit = self.quantity(*args, **kwargs)
        to = u.parse_unit(target or "")
        if not unit.same_dimension(to):
            raise ExpressionError(
                f"{self.text!r} gives {unit.name or 'a number'} "
                f"({unit.describe()}), not {to.name or 'a number'} "
                f"({to.describe()})"
            )
        return value * unit.scale / to.scale

    def check_units(
        self,
        target: str | None,
        p_units: Mapping[str, str | None],
        v_units: Mapping[str, str],
        r_units: Mapping[str, Mapping[str, str | None]],
    ) -> list[str]:
        """What would be wrong, without values: every ``r`` output known
        (``r_units``: ``{entry: {output: unit}}``), every quantity
        readable, the dimensions fitting ``target``."""
        problems = []
        for entry, output in sorted(self.results):
            if entry not in r_units:
                problems.append(f"r[{entry!r}]: {entry!r} is not a study it needs")
                continue
            if output not in r_units[entry]:
                problems.append(
                    f"r[{entry!r}][{output!r}]: {entry} gives no {output!r} "
                    f"(it gives {', '.join(sorted(r_units[entry])) or 'nothing'})"
                )
        if problems:
            return problems
        # The values are stand-ins, only units are checked: all alike, and
        # where that divides by zero (``a / (b - c)``) all different.
        for step in (0.0, 0.37):
            numbers = (1.0 + step * n for n in itertools.count())
            r: dict[str, dict] = {}
            for entry, output in sorted(self.results):
                r.setdefault(entry, {})[output] = {
                    "value": next(numbers),
                    "unit": r_units[entry][output],
                    "error": step,
                }
            p = {k: next(numbers) for k in sorted(self.keys["p"])}
            v = {
                k: f"{next(numbers)} {v_units.get(k, '')}".strip()
                for k in sorted(self.keys["v"])
            }
            try:
                self.to_unit(target, p, v, r, p_units)
            except ExpressionError as exc:
                return [str(exc)]
            except (ZeroDivisionError, ValueError, OverflowError):
                continue
            break
        return []

    def _q(self, node, ctx) -> tuple[float, u.Unit]:
        ref = _r_ref(node)
        if ref is not None:
            return self._r_value(ref, ctx, "value")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "err":
                return self._r_value(_r_ref(node.args[0]), ctx, "error")
            return self._function(node, ctx)
        if isinstance(node, ast.Constant):
            return float(node.value), u.DIMENSIONLESS
        if isinstance(node, ast.Name):
            if node.id in CONSTANTS:
                return CONSTANTS[node.id], u.DIMENSIONLESS
            return 1.0, u.parse_unit(node.id)
        if isinstance(node, ast.Subscript):
            key = _subscript_key(node)
            which = getattr(node.value, "id", "")
            try:
                raw = ctx[which][key]
            except KeyError as exc:
                raise ExpressionError(
                    f"{which}[{key!r}] is not there (in {self.text!r})"
                ) from exc
            if which == "p":
                unit = ctx["p_units"].get(key)
                if unit is None:
                    raise ExpressionError(
                        f"p[{key!r}] has no known unit: give it one in the "
                        f"project's parameter specs (in {self.text!r})"
                    )
                return _to_float(raw), u.parse_unit(unit)
            return u.parse_quantity(raw)
        if isinstance(node, ast.UnaryOp):
            value, unit = self._q(node.operand, ctx)
            return _UNARY[type(node.op)](value), unit
        if isinstance(node, ast.BinOp):
            return self._binary(node, ctx)
        raise ExpressionError(f"{type(node).__name__} is not allowed in {self.text!r}")

    def _r_value(self, ref, ctx, field) -> tuple[float, u.Unit]:
        entry, output = ref
        try:
            item = ctx["r"][entry][output]
        except KeyError as exc:
            raise ExpressionError(
                f"r[{entry!r}][{output!r}] is not there (in {self.text!r})"
            ) from exc
        if item.get("unit", "") is None:
            raise ExpressionError(
                f"r[{entry!r}][{output!r}] is not a number (in {self.text!r})"
            )
        value = item.get(field)
        if field == "error" and value is None:
            value = 0.0
        return _to_float(value), u.parse_unit(item.get("unit") or "")

    def _binary(self, node, ctx) -> tuple[float, u.Unit]:
        op = type(node.op)
        if op is ast.Pow:
            base, unit = self._q(node.left, ctx)
            if _constant(node.right):
                exponent = Expression(ast.unparse(node.right))({}, {})
                return _power(base, exponent), unit**exponent
            exponent, exp_unit = self._q(node.right, ctx)
            if not exp_unit.dimensionless or not unit.dimensionless:
                raise ExpressionError(
                    "a quantity with a unit takes only a constant exponent "
                    f"(in {self.text!r})"
                )
            return (
                _power(base * unit.scale, exponent * exp_unit.scale),
                u.DIMENSIONLESS,
            )
        a, ua = self._q(node.left, ctx)
        b, ub = self._q(node.right, ctx)
        if op in (ast.Mult, ast.Div):
            return _BIN[op](a, b), (ua * ub if op is ast.Mult else ua / ub)
        # + - %: one dimension, in the left operand's unit.
        if not ua.same_dimension(ub):
            hint = ""
            if ub.dimensionless and ua.name and _constant(node.right):
                hint = f" (write {ast.unparse(node.right)}*{ua.name})"
            raise ExpressionError(
                f"{ua.name or 'a number'} and {ub.name or 'a number'} cannot be "
                f"added: {ua.describe()} and {ub.describe()}{hint} "
                f"(in {self.text!r})"
            )
        return _BIN[op](a, b * ub.scale / ua.scale), ua

    def _function(self, node, ctx) -> tuple[float, u.Unit]:
        name = node.func.id
        args = [self._q(a, ctx) for a in node.args]
        if name == "abs":
            value, unit = args[0]
            return abs(value), unit
        if name in ("min", "max"):
            first = args[0][1]
            values = []
            for value, unit in args:
                if not unit.same_dimension(first):
                    raise ExpressionError(
                        f"{name} of {first.describe()} and {unit.describe()} "
                        f"(in {self.text!r})"
                    )
                values.append(value * unit.scale / first.scale)
            return FUNCTIONS[name](values), first
        if name == "sqrt":
            value, unit = args[0]
            return math.sqrt(value), unit**0.5
        plain = []
        for value, unit in args:
            if not unit.dimensionless:
                raise ExpressionError(
                    f"{name} takes a number, not {unit.describe()} "
                    f"(in {self.text!r})"
                )
            plain.append(value * unit.scale)
        return FUNCTIONS[name](*plain), u.DIMENSIONLESS


def _subscript_key(node: ast.Subscript):
    key = node.slice
    return key.value if isinstance(key, ast.Constant) else None


def _r_ref(node) -> tuple[str, str] | None:
    """``("sweep", "Lc")`` for ``r['sweep']['Lc']``, else None."""
    if not isinstance(node, ast.Subscript):
        return None
    inner = node.value
    if not (
        isinstance(inner, ast.Subscript)
        and isinstance(inner.value, ast.Name)
        and inner.value.id == "r"
    ):
        return None
    entry, output = _subscript_key(inner), _subscript_key(node)
    if isinstance(entry, str) and isinstance(output, str):
        return entry, output
    return None


def _constant(node) -> bool:
    """Whether a subtree is numbers and arithmetic alone (a constant
    exponent)."""
    for sub in ast.walk(node):
        if isinstance(sub, (ast.Subscript, ast.Call)):
            return False
        if isinstance(sub, ast.Name) and sub.id not in CONSTANTS:
            return False
    return True


def _to_float(value: Any) -> float:
    """A number. QDO hands prop_to bare numbers; a unit string such as
    ``"120um"`` is refused rather than stripped, since stripping would
    read ``"1.2mm"`` as 1.2 in the same sum as microns."""
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ExpressionError(f"{value!r} is not a number") from exc
