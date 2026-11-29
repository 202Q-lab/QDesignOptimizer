"""The analyses QDesignOptimizer ships (``engine/analysis.py`` says what
an analysis is).

Name one in a study's ``job.yaml``::

    analysis:
      function: qdesignoptimizer.sequencer.analyses:last
      args: {parameters: {resonator_1_freq: Hz, resonator_1_kappa: Hz}}

A project adds its own in one of its ``code_modules``, in the same form:
``fn(records, **args)`` and ``fn_outputs(args, units)`` beside it.
"""

from __future__ import annotations


def last(records: list, parameters: dict) -> dict:
    """The last iteration's value of each named parameter, as an output
    of the same name: what a study ended at, in the units ``parameters``
    gives (``{name: unit}``)."""
    if not records:
        return {"ok": False, "message": "no iteration finished"}
    measured = records[-1].get("parameters") or {}
    missing = sorted(set(parameters) - set(measured))
    if missing:
        return {"ok": False, "message": f"the last iteration measured no {missing}"}
    return {
        "outputs": {
            name: {"value": measured[name], "unit": unit}
            for name, unit in parameters.items()
        }
    }


def last_outputs(args: dict, units: dict) -> dict:
    """``last`` gives the parameters it is asked for, in their units."""
    del units
    return {
        str(name): {"unit": unit, "error": False}
        for name, unit in (args.get("parameters") or {}).items()
    }
