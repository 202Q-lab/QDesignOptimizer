"""The folders a Python file adds to where Python looks for modules.

A design that puts a folder of the lab's code there itself imports from it
only once it has run. Read from its source, the files it imports are the
same before and after. Only what is worked out from constants, the file's
own place and the current folder is read: not what comes from a setting or
an environment variable.
"""

from __future__ import annotations

import ast
import os
from itertools import islice, product
from pathlib import Path
from typing import Any, Iterator, NamedTuple

#: Calls that give the path they are given, as it is or made absolute.
_SAME = ("str", "fspath", "normpath", "as_posix")
_ABSOLUTE = ("abspath", "realpath", "resolve", "absolute")
_SEVERAL = ("list", "tuple", "sorted", "reversed", "set")
#: Values followed of one expression, and expressions looked at for it.
_MOST, _STEPS = 50, 2000


class Added(NamedTuple):
    """Folders added before the ones there are, and after them, each as
    Python looks through them."""

    front: list[str]
    back: list[str]


def added(tree: ast.AST, path: Path) -> Added:
    """The folders the source ``tree`` of the file ``path`` adds."""
    source = _Source(tree, path)
    found = Added([], [])
    for node in ast.walk(tree):
        for value, front in _adds(node):
            for folder in source.folders(value):
                if front:
                    found.front.insert(0, folder)
                else:
                    found.back.append(folder)
    return found


def _adds(node: ast.AST) -> Iterator[tuple[ast.expr, bool]]:
    """The folders a statement adds, and whether in front."""
    if isinstance(node, ast.Call) and node.args:
        what = node.func
        name = _name(what)
        if name == "addsitedir":
            yield node.args[0], False
        elif isinstance(what, ast.Attribute) and _is_search_path(what.value):
            if name == "insert" and len(node.args) == 2:
                yield node.args[1], True
            elif name in ("append", "extend"):
                yield node.args[0], False
    elif isinstance(node, ast.AugAssign) and _is_search_path(node.target):
        yield node.value, False
    elif isinstance(node, ast.Assign):
        for target in node.targets:
            if isinstance(target, ast.Subscript):
                target = target.value
            if _is_search_path(target):
                yield node.value, True


def _is_search_path(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "path"
        and isinstance(node.value, ast.Name)
        and node.value.id == "sys"
    )


def _name(what: ast.expr) -> str:
    """The name of a function or method that is called."""
    return getattr(what, "attr", "") or getattr(what, "id", "")


class _Source:
    """What the names in a source stand for, worked out without running it.
    A name that is given several values, or is a loop's, stands for each."""

    def __init__(self, tree: ast.AST, path: Path):
        self.names: dict[str, list[ast.expr]] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                given = [(target, node.value) for target in node.targets]
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                given = [(node.target, node.value)]
            elif isinstance(node, (ast.For, ast.comprehension)):
                given = [(node.target, node.iter)]
            else:
                continue
            for target, value in given:
                if isinstance(target, ast.Name):
                    self.names.setdefault(target.id, []).append(value)
        self.names["__file__"] = [ast.Constant(str(path))]
        self.steps = 0
        #: What names stand for that is being worked out.
        self.open: list[ast.expr] = []

    def folders(self, node: ast.expr) -> list[str]:
        """The folders an expression, or the items of a list, stands for."""
        self.steps = 0
        found = [os.path.abspath(x) for x in self.of(node) if _is_path(x) and str(x)]
        return list(dict.fromkeys(found))

    def of(self, node: ast.AST) -> list[Any]:
        """The values an expression can have, a list's one by one; none for
        one that is not worked out here."""
        self.steps += 1
        if self.steps > _STEPS:
            return []
        return list(islice(self._values(node), _MOST))

    def _values(self, node: ast.AST) -> Iterator[Any]:
        if isinstance(node, ast.Constant):
            yield node.value
        elif isinstance(node, ast.Name):
            for value in self.names.get(node.id, ()):
                # HERE = HERE.parent is of what HERE was before.
                if not any(value is one for one in self.open):
                    self.open.append(value)
                    found = self.of(value)
                    self.open.pop()
                    yield from found
        elif isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            for item in node.elts:
                yield from self.of(item)
        elif isinstance(node, ast.Starred):
            yield from self.of(node.value)
        elif isinstance(node, (ast.ListComp, ast.GeneratorExp)):
            yield from self.of(node.elt)
        elif isinstance(node, ast.IfExp):
            yield from self.of(node.body)
            yield from self.of(node.orelse)
        elif isinstance(node, ast.FormattedValue):
            yield from self.of(node.value)
        elif isinstance(node, ast.JoinedStr):
            for some in product(*(self.of(part) for part in node.values)):
                yield "".join(str(x) for x in some)
        elif isinstance(node, ast.BinOp):
            yield from self._operation(node)
        elif isinstance(node, ast.Attribute) and node.attr == "parent":
            yield from self._above(node.value, ast.Constant(0))
        elif isinstance(node, ast.Subscript):
            if isinstance(node.value, ast.Attribute) and node.value.attr == "parents":
                yield from self._above(node.value.value, node.slice)
        elif isinstance(node, ast.Call):
            yield from self._call(node)

    def _operation(self, node: ast.BinOp) -> Iterator[Any]:
        left, right = self.of(node.left), self.of(node.right)
        if isinstance(node.op, ast.Div):
            for some in product(left, right):
                yield from _joined(some)
        elif isinstance(node.op, ast.Add):
            if isinstance(node.left, ast.List) or isinstance(node.right, ast.List):
                yield from left + right
                return
            for a, b in product(left, right):
                if isinstance(a, str) and isinstance(b, str):
                    yield a + b

    def _above(self, path: ast.expr, n: ast.expr) -> Iterator[str]:
        """The folders ``n`` above the one a path is in."""
        for value, number in product(self.of(path), self.of(n)):
            if _is_path(value) and isinstance(number, int):
                above = list(Path(value).parents)
                if -len(above) <= number < len(above):
                    yield str(above[number])

    def _call(self, node: ast.Call) -> Iterator[Any]:
        """A call of something in ``os.path`` or ``pathlib``."""
        what, name = node.func, _name(node.func)
        of_what = [what.value] if isinstance(what, ast.Attribute) else []
        if name in ("cwd", "getcwd"):
            yield os.getcwd()
        elif name in ("join", "joinpath", "Path"):
            given = [*(of_what if name == "joinpath" else []), *node.args]
            for some in product(*(self.of(one) for one in given)):
                yield from _joined(some)
        else:
            # A function's argument, or what a method is of.
            for one in (node.args or of_what)[:1]:
                for value in self.of(one):
                    if name in _SEVERAL:
                        yield value
                    elif _is_path(value) and name in _SAME:
                        yield str(value)
                    elif _is_path(value) and name in _ABSOLUTE:
                        yield os.path.abspath(value)
                    elif _is_path(value) and name == "dirname":
                        yield os.path.dirname(value)


def _is_path(value: Any) -> bool:
    return isinstance(value, (str, Path))


def _joined(parts: tuple) -> Iterator[str]:
    if all(_is_path(p) for p in parts):
        yield str(Path(*parts))
