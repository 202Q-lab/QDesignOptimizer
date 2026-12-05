"""The folders a Python file adds to where Python looks for modules.

A design that puts a folder of the lab's code there itself imports from it
only once it has run. Read from its source, the files it imports are the
same before and after. Only folders worked out from the file's own place
or written out in full are read, with the names given in the file (in a
function: its own, else those at the top): not the current folder, a
setting or an environment variable.
A folder taken away again counts too: what was imported meanwhile came
from it.
"""

from __future__ import annotations

import ast
import os
from collections import deque
from itertools import islice, product
from pathlib import Path
from typing import Any, Iterator, NamedTuple

#: Calls that give the path they are given, as it is or made absolute.
_SAME = ("str", "fspath", "normpath", "as_posix")
_ABSOLUTE = ("abspath", "realpath", "resolve", "absolute")
_SEVERAL = ("list", "tuple", "sorted", "reversed", "set")
#: Values followed of one expression, expressions looked at for it, and
#: names within names.
_MOST, _STEPS, _DEEPEST = 50, 2000, 30
#: What ``join`` is of when it joins paths: ``os.path.join``.
_PATH_MODULES = ("path", "posixpath", "ntpath")
#: Where a function has names of its own.
_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
#: Of ``pathlib``: called with parts, they join them.
_PATHS = ("Path", "PurePath", "PureWindowsPath", "PurePosixPath")


class Added(NamedTuple):
    """Folders added before the ones there are, and after them, each as
    Python looks through them."""

    front: list[str]
    back: list[str]


def added(tree: ast.AST, path: Path) -> Added:
    """The folders the source ``tree`` of the file ``path`` adds."""
    found = Added([], [])
    outer: dict[str, list[ast.expr]] = {"__file__": [ast.Constant(str(path))]}
    _look(tree, outer, _aliases(tree), found, _globals(tree))
    return found


def _look(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    scope: ast.AST,
    outer: dict[str, list[ast.expr]],
    aliases: dict,
    found: Added,
    more: dict[str, list[ast.expr]] | None = None,
) -> None:
    """Add to ``found`` the folders a module, function or class adds, and
    those its functions and classes add; ``outer``: the names it sees from
    around it; ``more``: what its functions give its names (``global``)."""
    names = dict(outer)
    nodes, inner = _own(scope)
    local = _given(nodes)
    for name, values in (more or {}).items():
        local.setdefault(name, []).extend(values)
    for node in nodes:
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            for name in node.names:  # given around it, not here
                local.pop(name, None)
    if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
        # An argument stands for what it is called with: not known here.
        arguments = scope.args
        for one in (
            *arguments.posonlyargs,
            *arguments.args,
            *arguments.kwonlyargs,
            *filter(None, (arguments.vararg, arguments.kwarg)),
        ):
            local.setdefault(one.arg, [])
    names.update(local)
    source = _Source(names, aliases)
    for node in nodes:
        for value, front in _adds(node):
            for folder in source.folders(value):
                if front:
                    found.front.insert(0, folder)
                else:
                    found.back.append(folder)
    # A class's names are not seen from its methods.
    around = outer if isinstance(scope, ast.ClassDef) else names
    for scoped in inner:
        _look(scoped, around, aliases, found)


def _given(nodes: list[ast.AST]) -> dict[str, list[ast.expr]]:
    """The names some statements give, each with every value it is given.
    A name that is a loop's stands for each of what it goes through."""
    names: dict[str, list[ast.expr]] = {}
    for node in nodes:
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
                names.setdefault(target.id, []).append(value)
    return names


def _globals(tree: ast.AST) -> dict[str, list[ast.expr]]:
    """What the functions of a module give its names (``global``)."""
    out: dict[str, list[ast.expr]] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            nodes = _own(node)[0]
            given = _given(nodes)
            for one in nodes:
                if isinstance(one, ast.Global):
                    for name in one.names:
                        out.setdefault(name, []).extend(given.get(name, []))
    return out


def _aliases(tree: ast.AST) -> dict[str, str]:
    """The names the file gives to what joins paths: ``{"osp": "path"}``
    for ``import os.path as osp``, ``{"pjoin": "join"}`` for ``from
    os.path import join as pjoin``, ``{"P": "Path"}``."""
    out: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for one in node.names:
                if one.name in _PATH_MODULES[1:]:
                    out[one.asname or one.name] = "path"
                elif one.asname and one.name == "os.path":
                    out[one.asname] = "path"
        elif isinstance(node, ast.ImportFrom) and not node.level:
            module = node.module or ""
            for one in node.names:
                given = one.asname or one.name
                if module == "os" and one.name == "path":
                    out[given] = "path"
                elif module in ("os.path", *_PATH_MODULES[1:]) and one.name in (
                    "join",
                    *_SAME,
                    *_ABSOLUTE,
                    "dirname",
                ):
                    out[given] = one.name
                elif module == "pathlib" and one.name in _PATHS:
                    out[given] = one.name
    return out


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

    def __init__(self, names: dict[str, list[ast.expr]], aliases: dict[str, str]):
        self.names = names
        self.aliases = aliases
        self.steps = 0
        #: What names stand for that is being worked out.
        self.open: list[ast.expr] = []

    def folders(self, node: ast.expr) -> list[str]:
        """The folders an expression, or the items of a list, stands for."""
        self.steps = 0
        found = [os.path.normpath(x) for x in self.of(node) if _is_path(x)]
        # A relative one depends on the folder a process started in.
        return list(dict.fromkeys(x for x in found if _absolute(x)))

    def of(self, node: ast.AST) -> list[Any]:
        """The values an expression can have, a list's one by one; none for
        one that is not worked out here."""
        self.steps += 1
        if self.steps > _STEPS or len(self.open) > _DEEPEST:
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
        if isinstance(what, ast.Name):
            name = self.aliases.get(name, name)
        if name == "join" and not self._of_paths(what):
            return  # a text's join (os.sep.join), or a function of that name
        if name in ("join", "joinpath", *_PATHS):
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
                        # Made absolute here, a relative one would be of
                        # the folder this process started in.
                        if _absolute(value):
                            yield os.path.normpath(value)
                    elif _is_path(value) and name == "dirname":
                        yield os.path.dirname(value)

    def _of_paths(self, what: ast.expr) -> bool:
        """Whether a ``join`` that is called is ``os.path``'s."""
        if isinstance(what, ast.Name):
            return self.aliases.get(what.id) == "join"
        if not isinstance(what, ast.Attribute):
            return False
        module = what.value
        if isinstance(module, ast.Name):
            # Imported as one: a text of the file's may be called path.
            return self.aliases.get(module.id) == "path"
        return isinstance(module, ast.Attribute) and module.attr in _PATH_MODULES


def _own(scope: ast.AST) -> tuple[list[ast.AST], list[ast.AST]]:
    """The nodes of a module, function or class outside the functions and
    classes in it, in the order of ast.walk; and those functions and
    classes."""
    nodes: list[ast.AST] = []
    inner: list[ast.AST] = []
    todo = deque(ast.iter_child_nodes(scope))
    while todo:
        node = todo.popleft()
        if isinstance(node, _SCOPES):
            inner.append(node)
            # What it is decorated with, and its defaults, are around it.
            todo += [*node.decorator_list, *getattr(node, "bases", [])]
            if not isinstance(node, ast.ClassDef):
                todo += [*node.args.defaults, *filter(None, node.args.kw_defaults)]
            continue
        nodes.append(node)
        todo += ast.iter_child_nodes(node)
    return nodes, inner


def _is_path(value: Any) -> bool:
    return isinstance(value, (str, Path))


def _absolute(value: str | Path) -> bool:
    """Whether a path is the same from any folder (on Windows also from
    any drive: not ``\\lab``)."""
    text = os.fspath(value)
    return os.path.isabs(text) and (
        os.name != "nt" or bool(os.path.splitdrive(text)[0])
    )


def _joined(parts: tuple) -> Iterator[str]:
    if all(_is_path(p) for p in parts):
        yield str(Path(*parts))
