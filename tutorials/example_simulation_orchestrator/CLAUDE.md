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

## The project's files are checked, not described by schemas

There are no schema files. Each YAML file of a project (a MiniStudy
template, opt targets, a study sequence or loop, template inputs) is
checked by the code that reads it: a key it does not know is refused
with a message naming it, and a MiniStudy is checked by building the
real object. The keys each file takes are in "File reference" in this
folder's `README.md`.

After writing or changing one of these files, and before queueing
anything from it, run

    python -m qdesignoptimizer.orchestrator <project> check-templates

(templates and opt targets: fills in every template, builds the chip,
no solve) and, for studies already queued,

    python -m qdesignoptimizer.orchestrator <project> check

Fix what they list; do not work around a refused key by renaming it.
