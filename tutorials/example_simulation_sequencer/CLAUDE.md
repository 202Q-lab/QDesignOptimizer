# Simulations

Before working the simulation queue (adding, reordering or editing
studies, reading results), run

    python -m qdesignoptimizer.sequencer guide

and follow it. Rules for this project, which win over the guide:

- Do not start or stop the runner unless the person asks for it in the
  conversation; the person running the GUI does.
- Never start, kill or close Ansys (AEDT) processes.
- Do not edit `out/`, `design_variables*.json` or the project's code
  (`design.py`, `parameter_targets.py`, `simulations/sequencer.py`)
  without asking. Write a store value only with
  `campaign set ... --why "..."`.
- `campaign promote`, `decide` and `report --fab` only when the person
  says so.
- Do not commit or push; the person commits.
