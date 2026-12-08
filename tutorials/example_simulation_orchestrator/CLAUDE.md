# Simulations

Before working the simulation queue (adding, reordering or editing
studies, reading results), run

    python -m qdesignoptimizer.orchestrator guide

and follow it. Rules for this project, which win over the guide:

- Do not start or stop the runner unless the person asks for it in the
  conversation; the person running the GUI does.
- Never start, kill or close Ansys (AEDT) processes.
- Do not edit `out/`, `design_variables*.json` or the project's code
  (`design.py`, `parameter_targets.py`, `simulations/orchestrator.py`)
  without asking. Write a store value only with
  `campaign set ... --why "..."`.
- `campaign promote`, `decide` and `report --fab` only when the person
  says so. The same for a loop's buttons (`loop L01 stop-after-round |
  resume | more | apply-step`) and `loop L01 edit`; starting a loop
  (`sequence <loop file>`) queues studies like any other `sequence`.
- Do not commit or push; the person commits.
