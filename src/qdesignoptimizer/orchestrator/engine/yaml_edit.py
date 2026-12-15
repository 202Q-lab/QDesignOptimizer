"""Change the values in a YAML file's text and leave the rest of it: its
comments, its order, what is written on one line.

``rewrite(text, data)`` finds where ``text`` says something else than
``data`` and replaces only that. Whatever it cannot place (an anchor, a
list emptied) is written anew, with the file's comment header kept; the
text returned always reads back as ``data``.
"""

from __future__ import annotations

import re
from typing import Any

import yaml

from .job import dump_yaml


def same(a: Any, b: Any) -> bool:
    """Equal, all the way down, where ``True`` is not ``1``."""
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(x, b[k]) for k, x in a.items())
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(map(same, a, b))
    return bool(a == b)


def rewrite(text: str, data: Any) -> str:
    """``text`` changed to read as ``data``; itself when it does already."""
    windows = "\r\n" in text
    text = text.replace("\r\n", "\n")
    out = text
    if not same(yaml.safe_load(text), data):
        out = _patched(_moved(text, data), data)
        try:
            kept = same(yaml.safe_load(out), data)
        except yaml.YAMLError:
            kept = False
        if not kept:
            out = dump_yaml(data, _header(text) or None)
    return out.replace("\n", "\r\n") if windows else out


def _header(text: str) -> str:
    lines = []
    for line in text.splitlines():
        if not line.startswith("#"):
            break
        lines.append(line[1:].removeprefix(" "))
    return "\n".join(lines)


def _moved(text: str, data: Any) -> str:
    """``text`` with the items of its lists in the order ``data`` has
    them, those it has not left out, each with its comments: their values
    are changed and new ones put in after that."""
    root = yaml.compose(text, yaml.SafeLoader)
    if root is None:
        return text
    blocks: list[tuple[int, int, list[str]]] = []

    def lines_of(node) -> list[int]:
        """Where each item's lines start, its comments with it; then the end."""
        first = text.rfind("\n", 0, node.start_mark.index) + 1
        column = node.start_mark.column
        ends = [_below(text, _Patch(text, []).end(item), column) for item in node.value]
        return [_above(text, first), *ends]

    def look(node, old: Any, new: Any) -> None:
        if isinstance(old, dict) and isinstance(new, dict):
            if isinstance(node, yaml.MappingNode) and _plain(node, old):
                for (name, value), (_, child) in zip(old.items(), node.value):
                    if name in new:
                        look(child, value, new[name])
            return
        if not (isinstance(old, list) and isinstance(new, list)) or node.flow_style:
            return
        kept = [j for j in _matched(old, new) if j is not None]
        line = text.rfind("\n", 0, node.start_mark.index) + 1
        if not kept or kept == list(range(len(old))):
            return
        if text[line : node.start_mark.index].strip():  # "- - a"
            return
        at = lines_of(node)
        pieces = [text[a:b] for a, b in zip(at, at[1:])]
        if not all(p.endswith("\n") for p in pieces):  # the file's last line
            pieces = [p.rstrip("\n") + "\n" for p in pieces]
        blocks.append((at[0], at[-1], [pieces[j] for j in kept]))

    look(root, yaml.safe_load(text), data)
    for start, end, pieces in sorted(blocks, reverse=True):
        text = text[:start] + "".join(pieces) + text[end:]
    return text


def _above(text: str, line: int) -> int:
    """Where the comments right above a line start; the line itself for
    none, and for the file's own header."""
    above = text[:line].splitlines(keepends=True)
    comments = 0
    while comments < len(above) and above[-1 - comments].strip()[:1] == "#":
        comments += 1
    if comments == len(above):
        return line
    return line - sum(map(len, above[len(above) - comments :]))


def _below(text: str, end: int, column: int) -> int:
    """Where the next line starts after a value that ends at ``end``, past
    the comments further in than ``column``: they are about it."""
    at = text.find("\n", end)
    at = len(text) if at < 0 else at + 1
    while under := re.compile(r" *#.*\n?").match(text, at):
        if len(under[0]) - len(under[0].lstrip()) <= column:
            break  # about the next one
        at = under.end()
    return at


def _plain(node, old: dict) -> bool:
    """Whether a mapping's keys stand in the text as they read: none
    twice, none merged in (``<<``)."""
    merge = "tag:yaml.org,2002:merge"
    return len(node.value) == len(old) and all(k.tag != merge for k, _ in node.value)


def _matched(old: list, new: list) -> list[int | None]:
    """For each item of ``new``, which of ``old`` it is: the same one, else
    the one known by the same (``_called``); when only items that kept
    their place are left, those. None for a new one."""
    at: list[int | None] = [None] * len(new)
    left = list(range(len(old)))

    def take(alike) -> None:
        for n, item in enumerate(new):
            if at[n] is None:
                j = next((j for j in left if alike(old[j], item)), None)
                if j is not None:
                    at[n] = j
                    left.remove(j)

    take(same)
    take(lambda a, b: _called(a) == _called(b))
    if left and left == [n for n, j in enumerate(at) if j is None]:
        for n in left:
            at[n] = n
    return at


def _called(item: Any) -> str:
    """What a list's item is known by: its name, else what it starts with
    (``study: R1.frequency``)."""
    if isinstance(item, dict) and item:
        first = next(iter(item.items()))
        return repr(("name", item["name"]) if item.get("name") else first)
    return repr(item)


def _patched(text: str, data: Any) -> str:
    root = yaml.compose(text, yaml.SafeLoader)
    if root is None:
        return dump_yaml(data)
    changes: list[tuple[int, int, str]] = []
    _Patch(text, changes).value(root, yaml.safe_load(text), data)
    out, at = [], 0
    for start, end, new in sorted(changes, key=lambda c: c[:2]):
        out += [text[at:start], new]
        at = max(at, end)
    return "".join(out) + text[at:]


class _Patch:
    """Collects ``(start, end, new text)`` for what differs."""

    def __init__(self, text: str, changes: list):
        self.text, self.changes = text, changes

    def value(self, node, old: Any, new: Any) -> None:
        if same(old, new):
            return
        if (
            isinstance(node, yaml.MappingNode)
            and isinstance(new, dict)
            and _plain(node, old)
            and set(old) & set(new)
        ):
            self._mapping(node, old, new)
        elif (
            isinstance(node, yaml.SequenceNode)
            and not node.flow_style
            and isinstance(new, list)
            and new
            and any(isinstance(x, (dict, list)) for x in old)
        ):
            self._items(node, old, new)
        else:
            start = node.start_mark.index
            space = " " if self.text[start - 1 : start] == ":" else ""
            self.changes.append((start, self.end(node), space + _flow(new)))

    def _mapping(self, node, old: dict, new: dict) -> None:
        if node.flow_style and old.keys() != new.keys():
            self.changes.append(
                (node.start_mark.index, node.end_mark.index, _flow(new))
            )
            return
        pairs = dict(zip(old, node.value))
        for name, (key, value) in pairs.items():
            if name in new:
                self.value(value, old[name], new[name])
            else:
                self._drop(key.start_mark.index, self.end(value))
        column = node.start_mark.column
        before = None
        for name in new:
            if name in pairs:
                before = self.end(pairs[name][1])
                continue
            lines = _block({name: new[name]}, column)
            self._insert(before, node.start_mark.index, lines, column)

    def _items(self, node, old: list, new: list) -> None:
        """Items keep their place in the text (``_moved`` put them there)."""
        at = _matched(old, new)
        if (kept := [j for j in at if j is not None]) != sorted(kept):
            at = [n if n < len(old) else None for n in range(len(new))]
        # An item starts after its "- "; the list at the first dash.
        column, first = node.start_mark.column, node.start_mark.index
        for j, item in enumerate(node.value):
            if j not in at:
                dash = self.text.rindex("-", 0, item.start_mark.index)
                self._drop(dash, self.end(item))
        before = None
        for item, j in zip(new, at):
            if j is None:
                self._insert(before, first, _block([item], column), column)
            else:
                self.value(node.value[j], old[j], item)
                before = self.end(node.value[j])

    def _insert(self, after: int | None, first: int, lines: str, column: int) -> None:
        """Whole lines at ``column`` after what ends at ``after``, or before
        what starts at ``first``; neither between it and its comments."""
        if after is None:
            start = self.text.rfind("\n", 0, first) + 1
            if self.text[start:first].strip():  # "- name: x": no line of its own
                self.changes.append((first, first, lines.lstrip()))
                return
            start = _above(self.text, start)
            self.changes.append((start, start, lines))
            return
        end = _below(self.text, after, column)
        if self.text[end - 1] != "\n":  # the file's last line
            lines = "\n" + lines
        self.changes.append((end, end, lines))

    def _drop(self, start: int, end: int) -> None:
        """The lines of an entry; only what follows its dash or key when
        something else starts its first line."""
        line = self.text.rfind("\n", 0, start) + 1
        stop = self.text.find("\n", end)
        stop = len(self.text) if stop < 0 else stop + 1
        if self.text[line:start].strip():
            # "- name: x" without its name: the next key moves up.
            while stop < len(self.text) and self.text[stop] == " ":
                stop += 1
            line = start
        self.changes.append((line, stop, ""))

    def end(self, node) -> int:
        """Where a value's own text ends: a block's, with its last one."""
        if isinstance(node, yaml.CollectionNode) and not node.flow_style and node.value:
            last = node.value[-1]
            return self.end(last[1] if isinstance(last, tuple) else last)
        end = node.end_mark.index
        while end > node.start_mark.index and self.text[end - 1] == "\n":
            end -= 1  # a folded text ends with its line
        return end


def _flow(value: Any) -> str:
    """A value on one line, quoted as it must be inside ``[...]`` too."""
    text = yaml.safe_dump(
        [value],
        default_flow_style=True,
        sort_keys=False,
        width=10**6,
        allow_unicode=True,  # å, µ, → as themselves; files are UTF-8
    )
    return text.strip()[1:-1]


def _block(value: Any, column: int) -> str:
    """Whole lines at ``column``; short lists on one line."""
    text = yaml.safe_dump(
        value,
        default_flow_style=None,
        sort_keys=False,
        width=79,
        allow_unicode=True,
    )
    if text.startswith(("{", "[")):  # nothing nested: still one per line
        text = yaml.safe_dump(
            value, default_flow_style=False, sort_keys=False, allow_unicode=True
        )
    return "".join(f"{' ' * column}{line}\n" for line in text.splitlines())
