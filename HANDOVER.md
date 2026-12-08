# Handover: the simulation orchestrator (PR #56)

For a session that continues this work. Updated 2026-12-03.

## Where things are

- **PR**: 202Q-lab/QDesignOptimizer#56, branch `claude/simulation-framework-b9c89e`.
  CI: the person checks it; do not log in to GitHub for it.
- **Worktree**: `C:\Users\marer\code\QDesignOptimizer\.claude\worktrees\sequencer-worktree-setup-93c58f`,
  branch `claude/sequencer-worktree-setup-93c58f`, pushed to the PR's branch.
  The older worktree `simulation-framework-b9c89e` holds studies written
  with the old keys `subsystem` and `converged`: `engine/job.py` reads them.
- **Code**: `src/qdesignoptimizer/orchestrator/`
  - `engine/`: queue, runner and worker, sequences, loops (`loop.py`), sweeps,
    analyses, `r` expressions and units, campaigns, reports (`report.py`, PDF),
    pre-figures drawn ahead (`prefigures.py`), CLI (`cli.py`).
  - `backends/`: `qdo.py` (QDO projects: MiniStudy templates, opt targets,
    write-back), `fake.py` (tests and demo; a toy anticrossing with `toy`,
    `noise`).
  - `app/`: the Dash GUI (`layout.py`, `callbacks.py`, `queue_state.py` is the
    bridge to the engine, `forms.py` / `form_layout.py` the file forms).
- **Docs**:
  - `src/qdesignoptimizer/orchestrator/AGENT_GUIDE.md`, printed by `python -m qdesignoptimizer.orchestrator guide`:
    how an agent works the queue, including "A project for a new chip".
  - `tutorials/example_simulation_orchestrator/README.md`: for people; also the online docs page.
  - The skill `.claude/skills/purcell-filter-via-g-from-anticrossing/SKILL.md`.
- **Examples**: `tutorials/example_simulation_orchestrator/` --
  - `coupled_transmon_chip/` (QDO, needs Ansys; `study_sequences/tune_Q1_kappa_loop.yaml`
    is the loop the Ansys test runs);
  - `demo/chip_qdo/` (QDO on a dummy solver, no Ansys;
    `study_sequences/tune_R1_kappa_loop.yaml`).

## Environments and commands

- Tests and the GUI: `C:\Users\marer\AppData\Local\anaconda3\envs\qdo-ci\python.exe`.
  It has Dash but not the PBC chips' packages (`quantum_metal_contrib`).
- Ansys and chip code: `...\envs\qdesignenv-new\python.exe`. It has no Dash.
  For a GUI on a real chip, run the GUI in qdo-ci with
  `QDO_WORKER_PYTHON=<qdesignenv-new python>`: the worker runs the chip's code there.
- Tests (from the worktree, bash):
  `PYTHONPATH=src QDO_PDF_BROWSER=none <qdo-ci python> -m pytest tests -p no:faulthandler -q`
  -- about 7-11 min. Run all of `tests`: `tests/integration` covers the
  orchestrator too. Ansys tests: `QDO_ANSYS=1`, `-m ansys`, in
  qdesignenv-new (about 3 min each). Run Ansys tests only when the person agrees.
- pre-commit: `...\envs\qdo-ci\Scripts\pre-commit.exe run` (black reformats;
  stage and run again).
- The tests set `QDO_DRAW_AHEAD=0` (conftest) so no background drawing starts.

## The person's rules (keep them)

- Commit or push only when asked; never touch CI.
- Never start, kill or close Ansys (AEDT) processes. Never run the queue
  (`run`) or Ansys solves without the person's OK.
- Their own GUI runs on port 8051: do not kill it.
- Never commit `.claude/launch.json`, `main_xyline.txt`, `PR_DESCRIPTION.md`
  (local files in the worktree).
- They work over Remote Control: send files with SendUserFile, and end each
  turn with one question and its choices. They prefer short answers.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Scratch projects (not in git; in this session's scratchpad)

`C:\Users\marer\AppData\Local\Temp\claude\95028c2289959093\62d719b0-2f5d-4d53-ae14-c9b7aa267ba0\scratchpad\`
- `pbc11/`: a copy of PBC V10's design as a stand-in "PBC11" (`design_v11/`)
  and an orchestrator project for it set up by a fresh agent from the docs
  (`project/`, store in `seqhome/`). 7 studies queued, nothing solved;
  pre-figures drawn. Its `B1.ro_rf` still takes the bare-frequency targets
  (needs `only_in`). GUI: launch config `pbc11` (port 8097).
- `pbc_v10/project`: the hand-made V10 project from the Purcell tune-up
  (72 completed Ansys runs; its report was generated).
- `qdo_loop/`, `loop_demo/`: demo copies with loops run on the dummy and fake solvers.
- Launch configs for all of these are in the worktree's `.claude/launch.json`.

## Open items

1. **The full Purcell loop on a real chip**: never run.
2. **PBC11, to finish**: add `only_in` to keep the bare-frequency targets out of
   `B<b>.ro_rf`; sequences for branches 2-4, qubits 2-4 and the ATS; then one
   simulation-only study per kind with the person.
3. **QDO-side gaps** found by the PBC11 trial:
   - no S11 (scattering) kappa study;
   - no automatic check that solved modes get the right names;
   - Ansys memory over many rebuilds (the notebooks restart AEDT per sweep point);
   - the chip's `mini_studies.py` no longer runs on current QDO
     (keywords it does not take: `mode_type`, `hfss_wire_bond_*` on a
     capacitance study).
4. **Not in the GUI**: adding a new item to a file's list in Edit for next
   rounds (the editor's Add); a sweep's form in a sequence (YAML); only a
   command line for `reanalyse --analysis`, `add --values`, `run --keep /
   --notify`, `prune`, `export`, `check-templates`.
5. **Not checked**: whether a capacitance study's pin is in `open_pins`,
   without which its conductor is grounded and not in the matrix.
6. **A reusable `solve`** (an idea): a base class doing QDO's loop (build the
   chip, `DesignAnalysis`, `optimize_target` per iteration), so that an
   adapter is paths, template inputs and a meshing map. Open: stopping once
   every target is within tolerance, a hook after each iteration for mode
   checks, and whether to recover from Ansys dropping out.

What the code and the README do not say: people read *study* (never job or
run), *study settings*, *template input*, *on target*. `job.yaml`, the
command `run`, `converged` in `loop.json` and the names in the code (`Job`,
`runs`) stay.

## How to pick up

Read this file and `AGENT_GUIDE.md`; `git log
--oneline -15` for what changed last. Ask the person what to do next; do
not start long Ansys work unasked.
