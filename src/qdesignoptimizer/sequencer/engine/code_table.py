"""The table of what changed in a project's code: file, row, before, after.

``kept_code.py`` writes it to ``out/code/changes.md`` each time a study
starts on other code than the one before; the GUI shows the same rows.
"""

from __future__ import annotations

import difflib
import re
from itertools import zip_longest
from typing import Any, Iterable, NamedTuple

#: Lines of one file in ``changes.md``; the copies have the rest.
TABLE_LINES = 200
#: A larger file (a data file) is not compared line by line: it takes minutes.
COMPARED_BYTES = 2_000_000
TOO_LARGE = "(too large to compare line by line)"

HEAD = """# Changes of the project's code

Each time a study started (or a design variable was set) on other code than
the one before, newest first. "Row" is the line number, "12 → 14" when the
line moved; an empty cell means that the line was not there. The files
themselves are in each study's folder, in `code/`.
"""


class Row(NamedTuple):
    """One line that changed; None where it was not there."""

    row: str
    before: str | None
    after: str | None


def lines_of(old: bytes, new: bytes) -> tuple[list[str], list[str]] | str:
    """The lines of two versions of a file, or why they are not compared."""
    if b"\0" in old or b"\0" in new:
        return "(not text)"
    if max(len(old), len(new)) > COMPARED_BYTES:
        return TOO_LARGE
    a, b = (x.decode("utf-8", "replace").splitlines() for x in (old, new))
    return a, b


def rows_of(old: bytes | None, new: bytes | None) -> list[Row]:
    """The lines that differ between two versions of a file (None: there
    is no such file). A file that is new or gone is one row."""
    if old is None or new is None:
        there = old if new is None else new
        text = lines_of(b"", there or b"")
        size = f"{len(text[0] or text[1])} lines" if isinstance(text, tuple) else text
        if old is None:
            return [Row("", None, f"(new file, {size})")]
        return [Row("", f"(a file of {size})", "(removed)")]
    both = lines_of(old, new)
    if isinstance(both, str):
        return [Row("", both, both)]
    a, b = both
    out = []
    for kind, a0, a1, b0, b1 in difflib.SequenceMatcher(None, a, b).get_opcodes():
        if kind == "equal":
            continue
        for i, j in zip_longest(range(a0, a1), range(b0, b1)):
            numbers = [str(n + 1) for n in (i, j) if n is not None]
            out.append(
                Row(
                    " → ".join(dict.fromkeys(numbers)),
                    None if i is None else a[i],
                    None if j is None else b[j],
                )
            )
    # Only what splitlines() does not see.
    return out or [Row("", "(other line ends)", "(other line ends)")]


def code_at(version: str, commit: dict[str, str]) -> str:
    """Which code it is, for the head of a column: its commit, and whether
    it had changes since; without git its version."""
    if not commit.get("commit"):
        return f"version {version}"
    more = " + changes not committed" if commit.get("changes") else ""
    return f"commit {commit['commit'][:8]}{more}"


def section(title: str, before: str, after: str, files: Iterable[Any] | None) -> str:
    """One change of the code in Markdown: a heading and its table.
    ``files``: ``kept_code.Change``s, None when they cannot be compared."""
    if files is None:
        return f"\n## {title}\n\nNo copy of the code before: not compared.\n"
    out = [
        f"\n## {title}\n",
        f"| file | row | before ({before}) | after ({after}) |",
        "|---|---|---|---|",
    ]
    for one in files:
        name = one.file + (" (comments or layout only)" if one.text_only else "")
        for row in one.rows[:TABLE_LINES]:
            out.append(
                f"| {name} | {row.row} | {_cell(row, row.before)} "
                f"| {_cell(row, row.after)} |"
            )
        more = len(one.rows) - TABLE_LINES
        if more > 0:
            out.append(f"| {name} | | ({more} more rows) | |")
    return "\n".join(out) + "\n"


def _cell(row: Row, text: str | None) -> str:
    """A line of code in a Markdown table."""
    if text is None:
        return ""
    if not row.row:  # said of the file, not a line of it
        return text
    if not text.strip():
        return "(empty line)"
    # Fenced by one backtick more than the line has in a row.
    fence = "`" * (max((len(t) for t in re.findall("`+", text)), default=0) + 1)
    pad = " " if "`" in text else ""
    text = text.rstrip().replace("\t", "    ").replace("|", "\\|")
    return f"{fence}{pad}{text}{pad}{fence}"
