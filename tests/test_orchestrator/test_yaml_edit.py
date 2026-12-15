"""A YAML file changed in place: only what differs, its comments kept."""

from __future__ import annotations

import copy
import random

import pytest
import yaml

from qdesignoptimizer.orchestrator.engine.yaml_edit import rewrite, same

TEXT = """\
# The header.
inputs: {branch: [1, 2]}   # who
args:
  # what is drawn
  names: ["res_{branch}", tee]  # both
  passes: 15
  tiny: 1e-3
  empty:
  ports:
  - ["tee", start, 50]  # the line

  studies:
  # the first
  - class: a
    args: {n: 1}
  - class: b   # second
    args:
      n: 2
targets:
- name: "R{n}_freq"   # its frequency
  why: |
    two
    lines
  tolerance: {abs: 5.0e+6}   # Hz
# the other one
- name: kappa
  tolerance: 0.01            # relative
"""


def _changed(**changes):
    data = yaml.safe_load(TEXT)
    data["args"].update(changes)
    return data


def test_one_value_changes_one_line():
    new = rewrite(TEXT, _changed(passes=20, empty=[1]))
    assert new == TEXT.replace("passes: 15", "passes: 20").replace(
        "  empty:\n", "  empty: [1]\n"
    )


def test_nothing_to_change_is_the_same_text():
    assert rewrite(TEXT, yaml.safe_load(TEXT)) == TEXT


def test_a_list_and_a_text_with_keys_are_quoted():
    new = rewrite(TEXT, _changed(names=["res_{branch}", "x_{branch}"]))
    assert "  names: ['res_{branch}', 'x_{branch}']  # both\n" in new


def test_a_line_is_added_and_another_removed():
    data = _changed(more={"a": [1, 2]})
    del data["args"]["tiny"]
    data = {"first": 1, **data}
    new = rewrite(TEXT, data)
    assert yaml.safe_load(new) == data
    assert new.startswith("# The header.\nfirst: 1\ninputs:")
    assert "tiny" not in new and "# relative" in new and "# the first" in new


def test_an_item_is_added_removed_and_changed_among_the_others():
    data = yaml.safe_load(TEXT)
    data["targets"][1]["tolerance"] = 0.5
    data["targets"].insert(1, {"name": "new", "modes": ["a_{n}"]})
    new = rewrite(TEXT, data)
    assert yaml.safe_load(new) == data
    assert "tolerance: 0.5            # relative" in new and "# Hz" in new
    del data["targets"][0]
    new = rewrite(new, data)
    assert yaml.safe_load(new) == data and "# the other one" in new


def test_what_cannot_be_placed_is_written_anew_with_the_header():
    new = rewrite(TEXT, {"targets": []})
    assert yaml.safe_load(new) == {"targets": []}
    anchored = "# Mine.\na: &x [1]\nb: *x\n"
    new = rewrite(anchored, {"a": [2], "b": [1]})
    assert yaml.safe_load(new) == {"a": [2], "b": [1]} and new.startswith("# Mine.")


def test_windows_lines_stay_windows_lines():
    new = rewrite(TEXT.replace("\n", "\r\n"), _changed(passes=20))
    assert new == TEXT.replace("passes: 15", "passes: 20").replace("\n", "\r\n")


def test_true_is_not_one():
    assert not same({"a": [1]}, {"a": [True]}) and same([1, 2], (1.0, 2))
    assert yaml.safe_load(rewrite("a: 1\n", {"a": True})) == {"a": True}


@pytest.mark.parametrize("seed", range(150))
def test_whatever_changes_reads_back(seed):
    rng = random.Random(seed)
    data = yaml.safe_load(TEXT)

    def value():
        return rng.choice(
            [None, True, 3, 1e-5, "a, b: {n}", "", "x # y", [1, "{n}"], {"k": [1]}, {}]
        )

    def mix(node):
        if isinstance(node, dict):
            for key in list(node):
                roll = rng.random()
                if roll < 0.1:
                    del node[key]
                elif roll < 0.25:
                    node[key] = value()
                else:
                    mix(node[key])
            if rng.random() < 0.2:
                node[f"k{rng.randrange(9)}"] = value()
        elif isinstance(node, list):
            for item in list(node):
                mix(item)
            if node and rng.random() < 0.3:
                node.pop(rng.randrange(len(node)))
            if rng.random() < 0.3:
                extra = copy.deepcopy(node[0]) if node else value()
                node.insert(rng.randrange(len(node) + 1), extra)

    mix(data)
    assert same(yaml.safe_load(rewrite(TEXT, data)), data)
