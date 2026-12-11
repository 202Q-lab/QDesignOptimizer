# Working the simulation orchestrator as an agent

This is how Claude (or another agent) works on a chip project's simulation
queue next to the person who watches it in the GUI. It ships with
QDesignOptimizer, so it matches the installed version; print it with
`python -m qdesignoptimizer.orchestrator guide`. A chip project points to
it from its own `CLAUDE.md`, which holds that project's own rules (they
win over this guide, e.g. whether you may start the runner).

The person checks what you do in the GUI. Everything you do must be
visible and explained there: who queued a study, why, and what it waits
for.

## Ground rules

- **Change things with the command line**, never by writing files under
  `out/`: `python -m qdesignoptimizer.orchestrator <project> <command>`
  (`qdo-orchestrator <project> <command>` once installed). Reading `out/` (a
  study's `result.json`, `points.json`, plots) is fine.
  `<project>` is the chip's folder (or its `simulations/orchestrator.py`).
- **Open the same projects the GUI has.** With several connected in the
  GUI, name all of them: `<project A> -p <project B> ...`. Otherwise
  your studies sit in a different order from the one the person sees.
  Studies are then `<project>/<id>`.
- **Say who you are and why.** Set `QDO_ORCHESTRATOR_AGENT=claude` in the
  environment, or pass `--by claude`, and pass `--why "<one line>"` on
  every `add` and `sequence`. The GUI tags the study "by claude"; the
  reason shows on hover and in the editor.
- **Never start or stop the runner** unless the person (or the
  project's `CLAUDE.md`) says you may: `run` solves in Ansys. Queue
  studies; the person presses Start. A runner already going picks up new
  studies before its next one. Where you may run it: `run --yes`, in the
  background (it blocks for as long as the queue takes: hours).
- **Never start, kill or close Ansys (AEDT) processes**, and never edit
  files under `out/` or the store (`design_variables*.json`) by hand.
- **Never touch a study someone is editing.** `write` refuses then
  (exit 1, "being edited by ..."); wait and try again, or ask.
- **Only your own studies**: `remove`, `park`, `move` and `write` only
  studies you queued, unless the person asks. `prune --yes` and
  `stop --now` only when the person asks.
- **Never commit or push**, and never run the Ansys tests
  (`QDO_ANSYS=1`): they solve for minutes in Ansys.
- **Say when you change the project**: writing a template under
  `simulations/` (or `opt_targets/`) changes every later study; tell the
  person what you wrote and why.
- **JSON in PowerShell**: the shell strips the quotes of JSON given on
  the command line. Write it to a file and pass `--settings @file.json`.

## A project for a new chip

A chip becomes an orchestrator project in a folder of its own beside its
design code, made once with the person (the templates and the adapter
are theirs: say what you write). The tutorial's `coupled_transmon_chip`
is the example to copy; `demo/chip_qdo` a small one.

1. **Folder**: `simulations/orchestrator.py` (the adapter), `ministudies/`,
   `opt_targets/`, `parameter_targets.py` (`PARAM_TARGETS`,
   `PARAM_SPECS`), `design_variables.json` (the store), `study_sequences/`,
   `README.md` (its first heading and paragraph name the design in
   reports), `modes.yaml` (the report's qubit table), and a `CLAUDE.md`
   saying what an agent may do (copy the tutorial's).
2. **The store**: a copy of the chip's design-variables file (the one its
   notebooks load). From then on the orchestrator writes it; do not edit it
   by hand (`campaign set` does, with a record).
3. **The adapter**: copy the tutorial's and change
   - where the chip's code is and the function that builds the design;
   - `code_files` (the chip's code: a change holds a sequence);
   - `before_step`: never close or kill Ansys there (other work may use
     it); leave it empty unless the chip needs a reset;
   - if the chip's components write files while the design is built (to
     `design.gds_path`, say), point that at a folder under `out/`:
     otherwise they land wherever the command runs;
   - `parameter_targets()` and `parameter_specs()` from
     `parameter_targets.py`.
   Template + input = study (`Q1.resonator_kappa`). The templates list
   their inputs themselves (step 4). `template_inputs.yaml` beside the
   adapter is optional: one line saying what each is
   (`Q1: Qubit 1 and its resonator`), which also names the ones the
   templates list by number (`[1, 2]` are then `Q1`, `Q2`).
4. **MiniStudy templates** from the chip's own study functions, in a
   small script kept in the project (`tools/make_ministudies.py`):
   `qf.to_file_data(study)` then
   `write_ministudy(<project>/"ministudies", name, data, overwrite=True)`,
   a `{placeholder}` called after what it is on the chip, and the values
   it takes in the file's `inputs: {branch: [1, 2]}`. A function that no longer
   runs on this QDO (a keyword it does not know, such as
   `hfss_wire_bond_*` on a capacitance study; a MiniStudy takes them) is
   copied by hand without it. Junction entries
   (`jj_setup` keys) are not filled from placeholders: one file per
   input there.
5. **Opt targets**: QDO's helpers, or written out; `target_param_type`
   is one of `freq`, `kappa`, `nonlinearity`, `charge_line_limited_t1`,
   `capacitance` (anything else is refused). A study takes every target
   whose modes it has: keep one from studies it does not belong in with
   `only_in: [<study or pattern>, ...]` or `not_in:` (`*.ro_bare`,
   `B1.rf_kappa`) -- a coupled model that only sees dressed modes must
   not take the bare-frequency targets. One that only one template needs
   differently goes in that template's file, as `opt_targets:`: used in
   place of the project's target of the same name.
6. **Tolerances**: every target the person cares about gets one in
   `PARAM_SPECS`, or on an opt target itself, which wins for the studies
   that take it (a loop needs one on its `until` output). If the chip
   does not say, ask; a guess is marked as one in the file.
7. **Check**: `check-templates` fills in every template and builds the
   chip (no solve) and lists, per study, the targets it gets and why any
   is off or left out -- read that list. An open cut the study check
   refuses is either a mistake or listed under `extra:
   deliberate_open_cuts`.
8. **First studies** (with the person, who starts the runner): one
   simulation-only study per kind (`add --simulation-only`), to see the
   modes come out with the right names and, for Q3D, to read the net
   names a capacitance target needs.
9. **Sequences**: one file per input (a sequence is not a family);
   one sequence waits for another's studies with `sequence <file>
   --needs <id>`.

## Commands

| What | Command |
|---|---|
| See the queue, on hold, latest results, runner | `list` |
| Queue a study | `add <study> --why "..." [--needs <id>] [--campaign KEY] [--settings @file.json]` |
| Make it on hold (to fill in before it runs) | `add <study> --hold --why "..."`, then `write <id> <file> --from PATH`, then `unpark <id>` |
| One study per set of its own design values (the chip is built once) | `add <study> --values a.json b.json ... --why "..."` |
| A study that is simulation only (every opt target off: nothing is judged or written back) | `add <study> --simulation-only --why "..."` |
| Set a value worked out outside a study, with a record | `campaign set [<campaign>] NAME=VALUE --why "..."` |
| Set a campaign's own parameter target (its studies run against it in place of the project's) | `campaign target <campaign> NAME=NUMBER --why "..."` (`NAME=` takes it out; no pair lists them) |
| Queue a study with an analysis of its results | `add <study> --analysis fit.yaml --why "..."` |
| Run a completed study's analysis again (no solve) | `reanalyse <id or folder> [--analysis other.yaml]` |
| Queue a study sequence (one with `repeat:` starts a loop) | `sequence <name or file.yaml> --why "..." [--needs <id>]` |
| Loops: list, show one, press a button, edit | `loop` / `loop L01` / `loop L01 stop-after-round\|resume\|more\|apply-step` (only when the person says) / `loop L01 edit --from changes.yaml` |
| Reorder | `move <id> --first / --last / --to N / --before <id> / --after <id>` |
| Change one file of a queued or held study | `write <id> <file> --from <path>` (or the text on standard input) |
| Put on hold / queue again | `park <id>` / `unpark <id>` |
| Check what would stop a queued study (no solve) | `check` |
| Check every template fills in and builds (no solve) | `check-templates` |
| Campaigns: list, make one, promote its values a level up | `campaign list` / `campaign new <key> --question "..."` / `campaign promote <key>` (only when the person says) |
| Stop the runner once the current study (or sweep point) is done | `stop` (only where you may) |
| End the study being solved now and stop (its worker; Ansys is left alone) | `stop --now` (only when the person asks) |
| Take a queued or held study out (kept in `out/removed/`) | `remove <id>` |
| Move old completed studies to `out/archive/` (the latest of each study stays) | `prune --older-than DAYS` (lists), `--yes` (moves; only when the person says) |
| A completed study's points or iterations as CSV | `export <id> [--to file.csv]` |
| Run a completed study again | `requeue <completed folder name, or its id>` |
| Wait for results | `wait <id> [<id> ...] [--timeout S]` |
| Sequences waiting because the code changed | `decide` (lists them) |
| What changed in the code since a study ran | `code <folder or id>` |
| A report of completed studies (brief, full, Notion table) | `report [<id> ...] [--all] [--show brief\|full\|table\|tsv]` |

**The checks a study can carry** (`checks:` in `job.yaml`, a sequence
entry or its defaults): `on_target` (every switched-on target within its
tolerance) and `mode_identity` (each solved mode is the one it is named:
no junction participates more in another mode than its own, in any
iteration). A failed check fails the study and nothing is written back.
Put `mode_identity` on an eigenmode study whose modes lie close or may
cross; not on a capacitance study, which solves no modes and fails it.
Also without the check, a study whose modes look mixed up says so in its
message and has them in `modes_swapped` in `result.json`.

`check` also refuses a capacitance study that grounds a conductor it
names: a pin on that conductor that is not in the study's `open_pins`
(and not joined to another of its components) runs it into the ground
plane. Add the pin it names to `open_pins`.

`write` says afterwards whether the study can still run (exit 2 and the
problems if not). Fix them before moving on. `add` queues without
checking: run `check` after it, as a study that cannot run stops the
runner.

**What `add` makes**: `checks: []`, `save: false`, `on_failure: abort` --
a study that never writes back. For one that does, `write <id>
job.yaml` with `save: true`, or queue it from a study sequence whose
entries say so. `save: true` writes back only when every target is
within its tolerance (so each needs one) and fails the study otherwise;
`save: always` writes back off target too: only for a coarse study that
a later one goes on from, and say so in `--why`. `--values` takes several files, so
name the study before it: `add <study> --values a.json b.json`.

**What is read when.** The MiniStudy, the opt targets and `job.yaml` are
copied into the study when it is made: a later change to a template, to
`opt_targets/` or to a sequence does not reach it. Design variables (the
campaign's store, else the project's) and parameter targets (the
project's, with those its campaign sets on top) are read
when it starts, as are the MiniStudy's `=` values; one set in the
study's own `design_variables.json` or `parameter_targets.yaml` wins.

`add` prints the ids last, after whatever building the chip printed.
`campaign set` refuses a name the store does not have and a value of
another dimension (`7GHz` for a length); without a campaign it writes
the project's store. It is the one way to write a store value by hand:
the record in `design_variables.meta.json` says who set it and why.
`campaign target` sets a parameter target for one campaign's studies
(a plain number in the project's unit, for a target the project has);
it changes what those studies are tuned to, so set one only when the
person asked for that question. The project's own targets are its code
and not yours to edit.
`run --keep` (only where you may start the runner) waits for more
studies instead of finishing on an empty queue; `run --notify` shows a
desktop notification for each failed study and when the runner ends
(Windows). While it runs, the runner keeps the computer awake (not the
screen); sleep is allowed again when it ends.

A study may carry `timeout_hours` in its settings (a number; an engine
setting, like `sweep`): past it the study is cut off as with `stop --now`, its
`outcome` is `timed_out`. It counts as a failure: with `on_failure:
abort` (the default) the runner stops there.

Every `result.json` has an `outcome`: `done`, `failed`, `stopped` (a
sweep stopped between points), `interrupted` (cut off: the runner was
killed, or `stop --now`) or `timed_out` (past its `timeout_hours`). An interrupted study is not
a failure of its own: requeue it.

## Targets: values, tolerances, units

- A project's parameter targets are its `PARAM_TARGETS`; its
  `PARAM_SPECS` (the adapter's `parameter_specs` hook) gives a
  parameter's **tolerance** (a fraction, or `{"abs": ...}` in its unit)
  and, for a name whose kind does not fix it (`RO1_RF1_g`), its **unit**.
  An opt target's own `tolerance:` wins over the spec;
  the spec wins over the project's `on_target` hook.
- A study's `parameter_targets.yaml` may change the project's values,
  and may add its own **capacitances** (`<a>_to_<b>_capacitance`, fF,
  Maxwell form: mutual entries negative; the two nets in alphabetical
  order) and the **frequency of a mode
  its MiniStudy lists**. That frequency is how a dummy mode takes a
  slot: QDO names the solved modes by sorting their target frequencies,
  so to solve past an extra mode, list `spare_1` in the MiniStudy's
  modes and set `spare_1_freq: 4.9e9` where it sorts.
- A capacitance study reports in its outputs the capacitances its
  capacitance target entries name, switched on or off (the mutual
  entry and each net's own), read from the matrix.
- An eigenmode study measures kappa only through ports: without any,
  kappa is not among its outputs.
- A decay study's MiniStudy (kappa, charge-line T1) is given the mode's
  **target** frequency (`mode_freq_GHz: "=p['..._freq'] / 1e9"`), not the
  solved one: its kappa or T1 is at that frequency.
- **What a study writes back** is the geometry its last iteration
  simulated and was judged on (QDO moves the variables before it
  simulates). With `iterations: 1` nothing has moved, so nothing is
  written back.

## Analyses

A study may name an analysis: a function that turns its results into
named outputs with units (`analysis:` in `job.yaml`, a sequence entry,
or `add --analysis <file>` with `function: module:name` and `args:`).
QDesignOptimizer ships `qdesignoptimizer.orchestrator.analyses`; a project
adds its own in one of its `code_modules` (an edit there is a code
change). Say what each argument is in `fn.ARGS` (`{name: {"about", "kind",
"example"}}`, as the shipped ones do): the GUI's form shows it.

- Its outputs are **declared** when the study is queued, with units from
  the store, and fixed in `job.yaml` (`declared_outputs`). The study's
  outputs are converted to them; one it does not declare, or a declared
  one it misses, fails the study.
- They land in `result.json` as `values` (`{value, unit, error}`), and as
  plain numbers in `outputs`. One named like a parameter target is
  **judged** with that parameter's tolerance (`judged`, and the message:
  `RO1_RF1_g -4.1% ± 3.0% (tol 5%)`); off target does not fail the study.
- An analysis that does not hold (`ok: false`) fails the study and
  writes nothing back; `retry_with` in the result says how to try again.
  Outside a loop nothing applies it for you: `requeue` the study, `park`
  the copy at once, `write` those settings into its `job.yaml` and `unpark`
  it (once; ask before a second time).
- The study's records are `iterations.json` (one per iteration: design
  variables, measured parameters and their units, capacitance matrices),
  a sweep's `points.json`. `reanalyse` runs the analysis again on them,
  keeping the old outputs under `analyses`; the study's status stays what
  it was, and if the new analysis does not hold, later studies cannot read
  its outputs (`r`).

## Sweep studies

A study solved at a list of values: `settings: {sweep: {<variable>:
[...], ...}}` in its `job.yaml` (or `add <study> --settings @sweep.json` with `{"sweep": {...}}` in
the file, or a sequence entry's settings).

- Lists are stepped together (point i takes entry i of each). An entry
  may be an `=` expression with units, a whole list
  `"=linspace(a, b, n)"`; each value is converted to the store's unit of
  its variable. Give every value its unit (`8100um`): a bare number is
  refused where the store gives the variable a unit, and a variable the
  store does not have is refused.
- A sweep takes **no checks** (`checks: []`, as `add` makes it): its
  points are not judged, its analysis' outputs are. A sweep with checks
  is refused.
- Each point is built from the study's files as queued, with its values
  on top, so its own `=` values are filled in with them. The project's
  `solve` must call `optimize_target` once per iteration (the tutorial's
  and every QDO adapter do): a point's one iteration then only measures.
- Each point is one solve, one iteration, nothing written back, in
  `point_NN/` of the study's folder; `points.json` keeps every point's
  values, status and measured parameters. The study's analysis reads
  them: `qdesignoptimizer.orchestrator.analyses:anticrossing` fits g and
  the crossing (`var`, `near` the readout's frequency, `output` the
  name of g); when the crossing is not bracketed it fails and
  `retry_with` holds the window re-centred.
- A failed point is marked and the rest run; without an analysis the
  study then fails. `stop` ends a sweep between points: the study is
  `stopped` (not failed) and keeps its points; `requeue <completed
  folder name>` runs it again: points solved before with the same files and code are
  reused (`reused_from` in `points.json`), the rest solve. The Running section says
  `point 3/8 · about 1h 10m left`; the sweep's own `study.log` has a line per point.
- An unbracketed anticrossing fails the study; with `on_failure: abort`
  (the default) that stops the runner. Give a sweep in a queue that
  should go on `on_failure: continue`.

## Results of other studies: `r`

Where a value with a unit is set -- a study's `parameter_targets.yaml`
values and sweep lists, and a loop's `set:` -- an `=` expression may
read another study's outputs: `r['<name>']['<output>']`, its error
`err(r[...][...])`, and unit constants (`55*um`, `7*GHz`). `<name>` is a
needed study's name in its sequence (entries take `name:`, and `needs`
may list names) or its id.

- What is read is the needed study's latest success; what was read, and
  from which completed study (folder), is in the study's `resolved/r.json`.
- Units are tracked: `+`/`-` need one dimension (`r['s']['Lc'] - 55`
  is refused: write `55*um`), the result is converted to the unit of
  what it sets, and a wrong dimension is refused. `check` does this
  before anything runs, from the needed studies' declared outputs.
- An expression reading two studies is refused when they used
  different design values: the results must describe the same chip.
- A goal relative to the state, e.g. a coupling capacitance:
  `C: "=r['q3d']['C'] * p['g'] / r['sweep']['g']"`.
- `prop_to` and a MiniStudy's `=` values stay plain numbers: `r` and
  unit names are refused there.
- One `=` target does not read another: `p[...]` gives the project's
  value, not another entry's result in the same file. Write the full
  expression in each.

## Study sequences

A study sequence file lists studies in order (`studies:`), with
`defaults:` for all. Each entry takes `study:`, and
optionally `name:` (for `r['<name>']` and `needs`), `needs:` (earlier
entries by number or name; default: every earlier one that writes back),
`settings:` (a sweep among them), `checks:`, `save:`, `on_failure:`,
`analysis:`, `simulation_only: true` and `parameter_targets:` (its own
values; `=` expressions allowed). A sweep entry in a sequence whose
defaults have `checks: [on_target]` must say `checks: []`.

## Loops

A study sequence file with `repeat:` instead of `studies:` is a loop:
its studies (the round) run again until an output is on target. Queue
it with `sequence <file or name>`; it becomes `L01` (`out/loops/L01/
loop.json`): one entry in the queue that keeps its place there. It
runs one study at a time, with ids `L01-<entry>-r<round>a<attempt>`
and `loop:` in their `job.yaml`: its first study goes where it was
added (the end of the queue); once one has run, the next goes to the
top, where the loop now is. Studies queued before it run first, those
after it wait until it ends. The runner moves it on between studies.

```yaml
version: 1
name: Tune RO1-RF1 coupling g
repeat:
  studies:
  - name: sweep
    study: B1.ro_rf
    settings: {sweep: {L_RF1: "=linspace(r['sweep']['Lc'] - 55*um, r['sweep']['Lc'] + 55*um, 8)"}}
    analysis: {function: qdesignoptimizer.orchestrator.analyses:anticrossing,
               args: {var: L_RF1, near: 7.0e9, output: RO1_RF1_g}}
  until: {after: sweep, output: RO1_RF1_g}   # judged with RO1_RF1_g's tolerance
  set:                                       # the step, when until is not met
    L_coupl: {value: "=v['L_coupl'] * p['RO1_RF1_g'] / r['sweep']['RO1_RF1_g']", range: [55um, 220um]}
  max_rounds: 3
  first: {sweep: {settings: {sweep: {L_RF1: [8167um, 8187um, ...]}}}}  # round 1
  finally: {set: {L_RF1: {value: "=r['sweep']['Lc'] + p['RO1_RF1_delta'] / r['sweep']['slope']"}}}
```

- Every entry has a `name` (made from its study if left out); `needs`
  lists names (or a study id from before the loop). `r['<name>']` reads
  the entry's latest study in the loop; round 1 cannot read a study
  that has not run yet: give it `first:` keys.
- `until`'s output must have a tolerance (its study's opt target, else
  `PARAM_SPECS`). Verdicts:
  **converged** (within tolerance, its error too; people read "on
  target" for it, so say that to them), **unresolved**
  (within tolerance, its error larger: add points and One more round),
  or not met: then the step -- the entries after `until`'s, then
  `set:`, each value clamped to its `range`, written to the loop's store.
  `v` in `set:` is the value `until`'s study used; if the store moved
  since, the loop stops. `resume` and `more` then take the value set by
  hand as that round's step, and the next round measures with it. Of a
  round on target, `resume` keeps the value instead of `finally:`'s and
  ends the loop on target.
- The last allowed round does not take its step unless
  `step_after_last_round: true`: the loop ends *max rounds reached* with
  the step *untaken* (Apply step takes it). `analysis_retries` (default
  1): an unbracketed sweep is queued again with its window re-centred.
- `stop-after-round` ends the loop before this round's step (untaken),
  or after it when the step's studies already run; `resume` goes on from
  there. A settings or analysis edit in round 1 takes the place of that
  entry's `first:` keys, unless it reads a study that has not run yet.
- Its studies run with `on_failure: continue`: a failed one fails the
  loop, not the runner. One cut off (crash, `stop --now`) is requeued
  (made again when it was edited since).
  One past its `timeout_hours` fails the loop; Resume solves only the
  sweep points it had not finished.
  Two loops run one after the other, in queue order.
- After a loop: `add <study> --needs L01` waits until it is on target
  and reads its results as `r['L01.sweep'][...]`.
- `check` (and adding it) refuses a loop whose expressions read an
  output its studies do not give, or give the wrong unit.
- The buttons (GUI and `loop L01 <button>`) are the person's: Stop
  after this round, Resume, One more round, Apply step, and Edit (its
  values only: `until`, `set`, `max_rounds`, `step_after_last_round`,
  `analysis_retries`, the entries' `settings` and `analysis`).
- A study of the loop can be changed for the next rounds, whether it
  has run or not: its settings and analysis (`loop L01 edit`, `entries:
  {name: {settings: ...}}`), and its files (MiniStudy, opt targets),
  which the loop then keeps as its own copy for every later study of it
  (in the GUI: the loop's view, Edit for next rounds; the project's
  templates are not changed; the design variables come from the store).
  While it is open there, the runner holds that study if it is queued
  (and so the queue behind it); saving remakes the queued one with the
  edits, in its place.
- The report has a section per loop: each round's fit, plot, verdict
  and step, and what it wrote.

## Order and dependencies

- A study that uses what another one writes back (`save: true`) lists it
  with `--needs <id>` (repeatable). The runner passes it over until the
  needed study has run successfully, and runs the ones after it
  meanwhile. A study sequence fills this in itself.
- A need that failed, was stopped, or is missing is a problem the person
  sees; requeue that one (`requeue`) rather than editing `needs` away.

## When the project's code changes

If the chip's code changes (`design.py`, `names.py`, ... and the files
they import) the runner reloads it before its next study, and records the
code version each study used (`code` in `result.json`). All of that code is
in the study's own folder, in `code/`: the project's files as they lie in
the project, those from elsewhere in `code/imported/` as they are imported.
Every change from one version to the next is a table in
`out/code/changes.md` (file, row, before, after, with the git commits),
newest first. `code <study>` shows what changed since
the study ran (`--against <study>`: between two of them). Where it says
"design code changed since" (a study, a report, the design variables), the
value was worked out on a chip drawn by other code: check that the change
leaves it valid, or run the study again: one that writes back (`save`)
takes the mark away, also where it finds the value on target as it is. Data
files the design reads are not found like its imports: the adapter's
`code_files()` must name them.

A study sequence that ran in part on the old code is held back ("code
changed: continue or restart?" in the GUI) until it is decided:
`decide s007 continue` (the rest runs on the new code) or
`decide s007 restart` (the whole sequence is queued again as a new one,
`s008`, the rest of the old one goes on hold). A loop is decided the same way (`decide L01 continue|restart`); restart starts its current
round again, earlier rounds stand. That decision is the person's unless
they told you otherwise: tell them what changed and ask.

## Waiting for results

Run `wait <id>` in the background (Bash `run_in_background`): it returns
when the study has run and prints its status, its folder, the message,
outputs, the values it wrote back, its checks and its files. You are
notified when it exits, so you can analyse as soon as the result lands
instead of polling. Exit codes: 0 done, 1 failed, stopped or on hold, 2
unknown id (1 when several projects are open), 3 `--timeout` reached. A
requeued copy (`<id>_r2`) counts: `wait` follows the latest. It takes
studies, not loops: for a loop, read `loop L01`.

## Reading results

A completed study is `out/completed/<id>_<start time>/`:

- `result.json`: status, message, outputs, `updates` (what it found),
  `committed` (what it wrote back to the store), checks;
- `study.log`, `convergence.png`, the picture of what it simulated;
- `inputs/` (the files as queued) and `resolved/` (as run, every value
  filled in; `resolved/r.json`: what it read of other studies, and from
  which studies);
- `code/`: the project's code it ran with (`files.json` there: where each
  file was);
- `iterations.json` (per iteration: design variables, measured
  parameters, matrices); for a sweep `points.json` and `point_NN/` (each
  point's own folder, with its `study.log`);
- an analysis' `values`, `judged` and `retry_with` in `result.json`, and
  its pictures in the folder.

The store is `design_variables.json`; `design_variables.meta.json` says
which study wrote each value and when. A campaign's study writes its
campaign's store instead (`campaigns/<name>/`).

`report` summarizes chosen completed studies (default: the latest of each study,
without a failed one whose template's study has ended done since)
and writes them to `out/reports/`; its table has a row per qubit with
columns for the fabricated junction. Do not change `fabrication.yaml`
(`--fab`) unless the person gives you the values.

A junction given as a room-temperature resistance is converted by
Ambegaokar-Baratoff, `Ej / h = Δ / (8 e Rn · ratio)`. The defaults are
the 202Q-lab process's: gap Δ = 206 µeV and ratio = 1.27 (the
junction's resistance cold over warm); they are `ALUMINIUM_GAP_EV` and
`RESISTANCE_RATIO` in `qdesignoptimizer/estimation/junction.py`. For
another process the person adds two lines to the project's
`fabrication.yaml`:

    gap_ueV: 200
    resistance_ratio: 1.2      # 1 for a resistance measured cold

The report's note under the table states the formula, the gap and the
ratio it used. When you quote a fabricated Ej or a frequency estimated
from it, quote those two numbers with it.

When you report back, name the studies by id, quote the numbers from
`result.json`, and say what you would queue next and why. Queue it only
with `--why`, so the person can check it in the GUI.
