"""The table of what changed in a project's code: file, row, before, after.

``kept_code.py`` writes it to ``out/code/changes.md`` each time a study
starts on other code than the one before; the GUI shows the same rows.
"""

from __future__ import annotations

import difflib
import re
from itertools import zip_longest
from pathlib import Path
from typing import Any, Iterable, NamedTuple

#: Lines of one file in ``changes.md``; the copies have the rest.
TABLE_LINES = 200
#: A larger file (a data file) is not compared line by line: it takes
#: minutes. Nor is one where more lines than these lie between the first
#: and the last change: the time grows with their square (here < 1 s).
COMPARED_BYTES = 2_000_000
COMPARED_LINES = 3000
#: Lines shown around a change in a diff.
AROUND = 3
#: Characters of a line in a row: a data file may be one line of megabytes.
#: The diff has all of it.
LINE_CHARS = 300
TOO_LARGE = "(too large to compare line by line)"

HEAD = """# Changes of the project's code

Each time a study started (or a design variable was set) on other code than
the one before, newest first. "Row" is the line number, "12 → 14" when the
line moved; an empty cell means that the line was not there. The files
themselves are in each study's folder, in `code/`.
"""


class Row(NamedTuple):
    """One line that changed (a long one cut: ``LINE_CHARS``); None where it
    was not there."""

    row: str
    before: str | None
    after: str | None


def compare(old: bytes | None, new: bytes | None) -> tuple[list[Row], str]:
    """The lines that differ between two versions of a file (None: there is
    no such file), as rows and as a unified diff without its two header
    lines. A file that is new or gone is one row."""
    both = _lines(old or b"", new or b"")
    if isinstance(both, str):
        size, diff = both, both
        rows = [Row("", both, both)]
    else:
        a, b = both
        size = f"{len(a or b)} lines"
        rows, diff = _compare(a, b)
    if old is None:
        rows = [Row("", None, f"(new file, {size})")]
    elif new is None:
        rows = [Row("", f"(a file of {size})", "(removed)")]
    return rows, diff


def _lines(old: bytes, new: bytes) -> tuple[list[str], list[str]] | str:
    """The lines of two versions of a file, or why they are not compared."""
    if b"\0" in old or b"\0" in new:
        return "(not text)"
    if max(len(old), len(new)) > COMPARED_BYTES:
        return TOO_LARGE
    a, b = (x.decode("utf-8", "replace").splitlines() for x in (old, new))
    return a, b


def _compare(a: list[str], b: list[str]) -> tuple[list[Row], str]:
    """``compare`` for two lists of lines."""
    # Only from the first change to the last, with the lines around them.
    short = min(len(a), len(b))
    head = next((n for n in range(short) if a[n] != b[n]), short)
    short -= head
    tail = next((n for n in range(short) if a[-1 - n] != b[-1 - n]), short)
    if (len(a) - head - tail) * (len(b) - head - tail) > COMPARED_LINES**2:
        return [Row("", TOO_LARGE, TOO_LARGE)], TOO_LARGE
    head, tail = max(0, head - AROUND), max(0, tail - AROUND)
    a_part, b_part = a[head : len(a) - tail], b[head : len(b) - tail]
    matcher = difflib.SequenceMatcher(None, a_part, b_part)
    rows = []
    for kind, a0, a1, b0, b1 in matcher.get_opcodes():
        if kind == "equal":
            continue
        for i, j in zip_longest(range(a0, a1), range(b0, b1)):
            numbers = [str(head + n + 1) for n in (i, j) if n is not None]
            rows.append(
                Row(
                    " → ".join(dict.fromkeys(numbers)),
                    *_cut(
                        None if i is None else a_part[i],
                        None if j is None else b_part[j],
                    ),
                )
            )
    if not rows:  # only what splitlines() does not see
        return [Row("", "(other line ends)", "(other line ends)")], ""
    diff = []
    for group in matcher.get_grouped_opcodes(AROUND):
        where = [
            # An empty range is given by the line before it.
            f"{head + n0 + (n1 > n0)}" + (f",{n1 - n0}" if n1 - n0 != 1 else "")
            for n0, n1 in ((group[0][1], group[-1][2]), (group[0][3], group[-1][4]))
        ]
        diff.append(f"@@ -{where[0]} +{where[1]} @@")
        for what, a0, a1, b0, b1 in group:
            if what == "equal":
                diff += [f" {line}" for line in a_part[a0:a1]]
            else:
                diff += [f"-{line}" for line in a_part[a0:a1]]
                diff += [f"+{line}" for line in b_part[b0:b1]]
    return rows, "\n".join(diff)


def _cut(old: str | None, new: str | None) -> tuple[str | None, str | None]:
    """Two versions of a line, long ones only from a bit before where they
    begin to differ."""
    a, b = old or "", new or ""
    if max(len(a), len(b)) <= LINE_CHARS:
        return old, new
    differ = 0
    if old is not None and new is not None:
        differ = next(
            (n for n, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))
        )
    begin = max(0, differ - LINE_CHARS // 4) if differ > LINE_CHARS // 2 else 0

    def part(text: str | None) -> str | None:
        if text is None:
            return None
        end = begin + LINE_CHARS
        after = " ..." if len(text) > end else ""
        return ("... " if begin else "") + text[begin:end] + after

    return part(old), part(new)


def commits_text(commit: dict[str, Any]) -> str:
    """The commit of a project's code, and those of the other repositories
    it is in: ``1a2b3c4d, lab 5e6f7a8b``."""
    others = [
        f"{Path(folder).name} {one[:8]}"
        for folder, one in (commit.get("others") or {}).items()
    ]
    return ", ".join([commit["commit"][:8], *others])


def code_at(version: str, commit: dict[str, Any]) -> str:
    """Which code it is, for the head of a column: its commit, and whether
    it had changes since; without git its version."""
    if not commit.get("commit"):
        return f"version {version}"
    more = " + changes not committed" if commit.get("changes") else ""
    return f"commit {commits_text(commit)}{more}"


def section(title: str, before: str, after: str, files: Iterable[Any] | None) -> str:
    """One change of the code in Markdown: a heading and its table.
    ``files``: ``kept_code.Change``s, None when they cannot be compared."""
    if files is None:
        return f"\n## {title}\n\nNo copy of the code before: not compared.\n"
    files = list(files)
    if not files:
        return f"\n## {title}\n\nFiles only moved: the code is the same.\n"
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
