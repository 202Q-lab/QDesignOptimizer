"""A loop's step, first round and when-converged as rows of fields.
Imports no Dash.

The sequence editor keeps each block as YAML text (``loop_set``,
``loop_first``, ``loop_finally``: what ``save_sequence`` and
``loop_check`` read). These turn that text into rows for the form and
the rows back into the same text, so an untouched form gives the text
it was drawn from:

* ``set`` and ``finally``: one row per design variable --
  ``{"var", "value", "lo", "hi"}`` (``finally`` takes no range);
* ``first``: one row per study and key --
  ``{"study", "key", "value"}``, the value one line of YAML
  (``{sweep: {A_value: [8167um, 8187um]}}``).

Text the rows cannot hold (not a mapping, a key they have no field
for) gives ``None``: the form then shows the text itself.
"""

from __future__ import annotations

from typing import Any

import yaml

from .forms import unreadable

#: The blocks, and the fields of each one's rows.
FIELDS = {
    "set": ("var", "value", "lo", "hi"),
    "finally": ("var", "value"),
    "first": ("study", "key", "value"),
}


def _load(text: str) -> Any:
    try:
        return yaml.safe_load(text) if (text or "").strip() else {}
    except yaml.YAMLError:
        return None


def _dump(value: Any) -> str:
    """As ``queue_state._loop_fields`` writes a block."""
    if not value:
        return ""
    return yaml.safe_dump(value, sort_keys=False, width=100, allow_unicode=True).strip()


def show(value: Any) -> str:
    """A value as a field shows it: a string as it is, anything else as
    one line of YAML."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    text = yaml.safe_dump(
        value, default_flow_style=True, width=10**6, allow_unicode=True
    ).strip()
    return text[: -len("...")].strip() if text.endswith("...") else text


def read(text: str) -> Any:
    """A field's text as a value: an expression (``=...``) or anything
    that is not YAML stays text; ``50um`` stays text, ``3`` is a number.
    """
    text = (text or "").strip()
    if not text or text.startswith("="):
        return text
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError:
        return text


def rows(block: str, text: str) -> list[dict[str, str]] | None:
    """The rows of a block's text, or None when they cannot hold it."""
    data = _load(text)
    if not isinstance(data, dict):
        return None
    out = []
    if block == "first":
        for study, keys in data.items():
            if not isinstance(keys, dict) or not keys:
                return None
            for key, value in keys.items():
                out.append({"study": str(study), "key": str(key), "value": show(value)})
        return out
    for var, item in data.items():
        if not isinstance(item, dict) or set(item) - {"value", "range"}:
            return None
        if block == "finally" and "range" in item:
            return None
        rng = item.get("range")
        if rng is not None and not (isinstance(rng, list) and len(rng) == 2):
            return None
        row = {"var": str(var), "value": show(item.get("value"))}
        if block == "set":
            row["lo"], row["hi"] = (show(x) for x in (rng or ["", ""]))
        out.append(row)
    return out


def text(block: str, items: list[dict[str, Any]]) -> tuple[str, list[str]]:
    """A block's text from its rows (rows left blank are skipped), and
    what in them cannot be read: then a text no form saves
    (``forms.UNREAD``), so that no row is lost."""
    problems: list[str] = []
    data: dict[str, Any] = {}
    for n, row in enumerate(items, 1):
        row = {k: str(v or "").strip() for k, v in row.items()}
        if not any(row.values()):
            continue
        if block == "first":
            if not row.get("study") or not row.get("key"):
                problems.append(f"row {n}: pick the study and name the key")
                continue
            value = _load(row.get("value", ""))
            if value is None and row.get("value"):
                problems.append(f"row {n}: the value is not valid YAML")
            if row["key"] in data.get(row["study"], {}):
                problems.append(f"row {n}: {row['study']} has {row['key']} already")
            data.setdefault(row["study"], {})[row["key"]] = value
            continue
        var = row.get("var", "")
        if not var:
            problems.append(f"row {n}: name the design variable")
            continue
        if var in data:
            problems.append(f"row {n}: {var} has a row already")
        item: dict[str, Any] = {"value": read(row.get("value", ""))}
        if block == "set" and (row.get("lo") or row.get("hi")):
            item["range"] = [read(row.get("lo", "")), read(row.get("hi", ""))]
        data[var] = item
    return unreadable("; ".join(problems)) if problems else _dump(data), problems
