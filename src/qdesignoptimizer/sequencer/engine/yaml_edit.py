"""Change the values in a YAML file's text and leave the rest of it: its
comments, its order, what is written on one line.

``rewrite(text, data)`` finds where ``text`` says something else than
``data`` and replaces only that. Whatever it cannot place (an anchor, a
list emptied) is written anew, with the file's comment header kept; the
text returned always reads back as ``data``.
"""

from __future__ import annotations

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
        out = _patched(text, data)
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
            and len(node.value) == len(old)  # no key twice, no merge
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
            self.changes.append((start, self._end(node), space + _flow(new)))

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
                self._drop(key.start_mark.index, self._end(value))
        column = node.start_mark.column
        before = None
        for name in new:
            if name in pairs:
                before = self._end(pairs[name][1])
                continue
            lines = _block({name: new[name]}, column)
            self._insert(before, node.start_mark.index, lines)

    def _items(self, node, old: list, new: list) -> None:
        """Items keep their place in the text: the same one, or the one of
        the same ``name``; with as many as before, the one at its place."""
        at: list[int | None] = []
        if len(old) == len(new):
            at = list(range(len(new)))
        else:
            following = 0
            for item in new:
                found = next(
                    (j for j in range(following, len(old)) if _is(old[j], item)), None
                )
                at.append(found)
                following = following if found is None else found + 1
        # An item starts after its "- "; the list at the first dash.
        column, first = node.start_mark.column, node.start_mark.index
        for j, item in enumerate(node.value):
            if j not in at:
                dash = self.text.rindex("-", 0, item.start_mark.index)
                self._drop(dash, self._end(item))
        before = None
        for item, j in zip(new, at):
            if j is None:
                self._insert(before, first, _block([item], column))
            else:
                self.value(node.value[j], old[j], item)
                before = self._end(node.value[j])

    def _insert(self, after: int | None, first: int, lines: str) -> None:
        """Whole lines after what ends at ``after`` (and its comment), or
        before what starts at ``first``."""
        if after is None:
            start = self.text.rfind("\n", 0, first) + 1
            if self.text[start:first].strip():  # "- name: x": no line of its own
                self.changes.append((first, first, lines.lstrip()))
                return
            self.changes.append((start, start, lines))
            return
        end = self.text.find("\n", after)
        if end < 0:
            self.changes.append((len(self.text), len(self.text), "\n" + lines))
        else:
            self.changes.append((end + 1, end + 1, lines))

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

    def _end(self, node) -> int:
        """Where a value's own text ends: a block's, with its last one."""
        if isinstance(node, yaml.CollectionNode) and not node.flow_style and node.value:
            last = node.value[-1]
            return self._end(last[1] if isinstance(last, tuple) else last)
        end = node.end_mark.index
        while end > node.start_mark.index and self.text[end - 1] == "\n":
            end -= 1  # a folded text ends with its line
        return end


def _is(old: Any, new: Any) -> bool:
    if isinstance(old, dict) and isinstance(new, dict) and old.get("name"):
        return old["name"] == new.get("name")
    return same(old, new)


def _flow(value: Any) -> str:
    """A value on one line, quoted as it must be inside ``[...]`` too."""
    text = yaml.safe_dump(
        [value], default_flow_style=True, sort_keys=False, width=10**6
    )
    return text.strip()[1:-1]


def _block(value: Any, column: int) -> str:
    """Whole lines at ``column``; short lists on one line."""
    text = yaml.safe_dump(value, default_flow_style=None, sort_keys=False, width=79)
    if text.startswith(("{", "[")):  # nothing nested: still one per line
        text = yaml.safe_dump(value, default_flow_style=False, sort_keys=False)
    return "".join(f"{' ' * column}{line}\n" for line in text.splitlines())
