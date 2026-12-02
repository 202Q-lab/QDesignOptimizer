# Handover: the simulation sequencer (PR #56)

For a session that continues this work. Written 2026-12-01.

## Where things are

- **PR**: 202Q-lab/QDesignOptimizer#56, branch `claude/simulation-framework-b9c89e`
  (66 commits on `main`), pushed up to `89b17d4`. CI has never been looked at:
  the person checks it; do not log in to GitHub for it.
- **Worktree**: `C:\Users\marer\code\QDesignOptimizer\.claude\worktrees\simulation-framework-b9c89e`
- **Code**: `src/qdesignoptimizer/sequencer/`
  - `engine/`: queue, runner and worker, sequences, loops (`loop.py`), sweeps,
    analyses, `r` expressions and units, campaigns, reports (`report.py`, PDF),
    pre-figures drawn ahead (`prefigures.py`), CLI (`cli.py`).
  - `backends/`: `qdo.py` (QDO projects: MiniStudy templates, opt targets,
    write-back), `fake.py` (tests and demo; a toy anticrossing with `toy`,
    `noise`).
  - `app/`: the Dash GUI (`layout.py`, `callbacks.py`, `queue_state.py` is the
    bridge to the engine, `forms.py` / `form_layout.py` the file forms).
- **Docs**:
  - `src/qdesignoptimizer/sequencer/AGENT_GUIDE.md`, printed by `python -m qdesignoptimizer.sequencer guide`:
    how an agent works the queue, including "A project for a new chip".
  - `tutorials/example_simulation_sequencer/README.md`: for people; also the online docs page.
  - `src/qdesignoptimizer/sequencer/PLAN_sweeps_and_loops.md`: the design. Steps 0-4 are built; step 5 (the
    Purcell loop run on a real chip) is not.
  - The skill `.claude/skills/purcell-filter-via-g-from-anticrossing/SKILL.md`.
- **Examples**: `tutorials/example_simulation_sequencer/` --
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
  -- 838 pass, about 7-11 min. Ansys tests: `QDO_ANSYS=1`, `-m ansys`, in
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
  and a sequencer project for it set up by a fresh agent from the docs
  (`project/`, store in `seqhome/`). 7 studies queued, nothing solved;
  pre-figures drawn. Its `B1.ro_rf` still takes the bare-frequency targets
  (needs `only_in`). GUI: launch config `pbc11` (port 8097).
- `pbc_v10/project`: the hand-made V10 project from the Purcell tune-up
  (72 completed Ansys runs; its report was generated).
- `qdo_loop/`, `loop_demo/`: demo copies with loops run on the dummy and fake solvers.
- Launch configs for all of these are in the worktree's `.claude/launch.json`.

## Open items

1. **The full Purcell loop on a real chip** (plan step 5): never run.
2. **PBC11, to finish**: add `only_in` to keep the bare-frequency targets out of
   `B<b>.ro_rf`; sequences for branches 2-4, qubits 2-4 and the ATS; then one
   simulation-only study per kind with the person.
3. **QDO-side gaps** found by the PBC11 trial:
   - no S11 (scattering) kappa study;
   - no automatic check that solved modes get the right names;
   - Ansys memory over many rebuilds (the notebooks restart AEDT per sweep point);
   - the chip's `mini_studies.py` no longer runs on current QDO
     (`hfss_wire_bond_size`, `mode_type`).
4. **GUI**: done (2026-12-01): Insert result goes in at the cursor
   (`assets/insert_at_cursor.js`); the loop's step, first round and
   when-converged are rows of fields (`app/loop_forms.py`; YAML shown only
   for what the rows cannot hold); Edit for next rounds draws files as
   forms with duplicate / switch off / remove; the report's links jump
   inside the GUI's report view (`assets/report_links.js`); queued studies
   and a loop's chain say their study type (`engine/job.py` `study_type`:
   ANMod optimization -- `Words.optimization` -- parameter sweep, single
   iteration; completed rows do not, `result.json` has no settings); the
   editor picks the study type, and a study being edited pauses the
   queue at it (`runner._next`); a MiniStudy's `modes` / a chained study's
   `mode` get a picker of the project's modes (backend hook
   `field_choices`, QDO: read off the parameter targets); the queue's
   "design_var → opt_target" column names the design variables a study tunes
   (with the target's modes and kind: backend hook `targets_used`) or
   sweeps; its "Pre-render" column has each study's kept pre-figure as a
   thumbnail (`Bridge.thumbnail`, faded when out of date; a click opens it
   large), in place of the settings, which are tags on the study now.
   Template + input = study (called subsystem before; `subsystem:` in a
   job.yaml is still read): a template's own `inputs: {branch: [R1, R2]}` is
   enough (`qdo_templates.listed_inputs`); `template_inputs.yaml` (optional)
   says what each is and holds the values of one with several blanks; an
   adapter's `subjects` still works, read only. Listed and edited under
   Template inputs (`app/template_inputs.py`, backend hooks `save_subjects`
   and `misfits`);
   templates are listed once. The new-study form (`layout._study_rows`,
   also on a template's page) is one row per choice -- template, its
   inputs by key,
   campaign, scheduling -- and what is written rather than picked is made
   with the study (`Bridge.make_study`). A template's page shows what it
   holds with its keys kept (backend hook `template_page`,
   `backends/qdo_template_page.py`): its MiniStudy, its opt targets, and
   the parameter targets and design variables those and its components
   use, with the values per input. Edit unlocks the first two
   (`app/template_edit.py`): a draft on the page until Save template,
   which writes both or neither (`backends/qdo_template_edit.py`),
   refuses what would stop a study of any template it touches, as its
   Validate says it, or leave a target no study takes
   (`backends/qdo_template_check.py`; what was wrong before the edit is
   not in its way, and is said on the page), and patches the
   files' text, comments kept (`engine/yaml_edit.py`). A template can have
   opt targets of its own (`opt_targets:` in its file), used in place of
   the project's of the same name; Save template asks whether a change to
   one of the project's is for the project or a local copy. Save as
   template (a study's) writes no project opt targets: those that differ
   are the new template's own. Add to queue and the study sequence editor
   still list the combined studies (`Q1.resonator_kappa`).
   The conductors a capacitance study or opt target names are checked
   against, and picked from, the drawn design's metal
   (`backends/qdo_conductors.py`; matched the tutorial chip's real
   matrices). Not checked: whether a pin is in `open_pins`, without which
   its conductor is grounded and not in the matrix. The checks are tick
   boxes that say what they ask (`layout.checks_field`); one that cannot
   pass here is greyed (backend hook `checks_off`). Both dividers drag.
   Write back is no / when on target / always (`save: false | true |
   always`): `true` asks the `on_target` check (`converged` before; old
   files are read) whether ticked or not (`Runner._must_be_on_target`), and
   Validate refuses a target without a tolerance then. Simulation only is
   the one name for every opt target off. Each tab of a study says what it
   is and when it is read; the README's "Which value a study runs with" has
   the picture (`docs/source/sequencer_values.svg`).
   What people read says study, never job or (as a noun) run: one study, on
   hold, queued, running, completed, and its study settings. `job.yaml`, the
   command `run` and the names in the code (`Job`, `runs`) stay.
   Not there: adding
   a new item to a file's list in Edit for next rounds (the editor's
   Add).
5. **Not yet seen by the person in the browser**: the review fixes of `89b17d4`.
6. An independent GUI review (a fresh agent clicking through) was proposed, not run.

## How to pick up

Read this file, `AGENT_GUIDE.md` and the plan's status line; `git log
--oneline -15` for what changed last. Ask the person what to do next; do
not start long Ansys work unasked.
