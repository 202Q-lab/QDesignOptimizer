# Plan: sweep studies, analyses, state-relative goals and loops

Status: **steps 0-4 built** (steps 0-3 2026-11-29; step 4, loops --
engine, GUI row and buttons, report section, editor form -- 2026-11-30).
Step 5 (the skill queues the loop, run on PBC V10) is not done: the
skill describes the loop, but no loop has run in Ansys yet. Made from the hand-run
Purcell filter tune-up on PBC V10 branch 1 (campaigns
`rf1_tuneup/g_sweep` and `rf1_tuneup/g_redo`), six reviews (the last
four independent, against the code) and the person's decisions, which
are listed at the end. Numbers are the redo's unless they say "the
first run". File references are under `src/qdesignoptimizer/sequencer/`
unless they name another place.

Contents: Why · 1 Foundations (job keys, units, parameter specs) ·
2 Analyses and declared outputs · 3 Expressions and `r` · 4 Sweep
studies · 5 State-relative goals · 6 Loops · 7 GUI and report ·
8 The measured relation · 9 Fixes from the hand runs · 10 Build steps ·
Decided.

## Why

Tuning a Purcell filter's coupling g (and anything else measured
indirectly) needs more than one study tuning one target:

1. **Sweep** the filter's length through the anticrossing with the
   readout, in the coupled eigenmode model, and **fit** the splitting:
   g and the crossing length Lc. This is the truth for g, but costs
   hours (one solve of 18-30 min per point).
2. **Correct** the coupling: step the design variable in proportion, or,
   where it does not act in proportion, tune the coupling capacitor in a
   Q3D capacitance study (minutes per solve) with ANMod, with a goal set
   *relative to the state*: the change in capacitance that the
   measured-to-wanted change in g asks for (Q3D's absolute g is off,
   V10: 25-32% low).
3. **Repeat** 1-2 until the sweep's g is within tolerance, then place the
   filter from the last crossing.

Today the sequencer has none of the pieces: no study runs over a list
of values, no study post-processes its results, a target's goal is a
fixed number, a study gets nothing from another but the store, and a
study sequence is laid out in full when queued (`engine/sequence.py`,
`engine/project.py` `add_sequence`). The skill
`.claude/skills/purcell-filter-via-g-from-anticrossing` does all of it
by hand; this plan makes it general features.

## 1. Foundations

### 1.1 New keys in `job.yaml`

`engine/job.py` holds a whitelist (`_KEYS`); `_parse_job` refuses any
other key, and `to_raw` writes back only known fields. Requeue
(`queue.py` `requeue`), the code-change restart and `_retarget_needs`
(`engine/code_change.py`) all rewrite a job through `to_raw`. So every
new key is added to `_KEYS`, to `Job`'s fields and to `to_raw`, and is
tested through requeue, restart and a GUI save:

| key | what | section |
|---|---|---|
| `analysis` | the study's analysis: function and arguments | 2 |
| `declared_outputs` | its outputs with units, fixed when queued | 2 |
| `needs_named` | `{name: id}` of the studies it needs, for `r` | 3 |
| `loop` | `{id, round, entry, attempt}` of a loop's study | 6 |

Requeue keeps all four, except where section 6 says a copy leaves its
loop.

### 1.2 Units: `engine/units.py`

One small table, not a general units library. A unit is a scale and a
dimension over **length, time, capacitance, inductance** (frequency is
1/time: `Hz` = `1/s`). Names: `nm um mm m`, `s ms us ns`,
`Hz kHz MHz GHz`, `fF pF`, `nH pH`, and products and quotients of
them (`Hz/um`). `""` is dimensionless (a participation, a ratio);
`None` marks a value that is not a number (a flag). Dimension
exponents may be fractional (from `sqrt`) and are compared with a
tolerance of 1e-9. A literal outside an expression is
`<number>[ ]<unit>` (`8177um`, `"110.33 um"`, `55um` in a `range`),
parsed by `units.py`; inside an expression it is written `55*um`
(3.3).

Used by: parameter specs (1.3), declared outputs (2), expressions (3),
sweep values (4), loop writes (6).

### 1.3 Parameter specs: tolerance and unit of a parameter target

g's tolerance and unit are part of the specification, next to its
value. Today a tolerance lives only on an opt target (`tolerance:` in a
study's `opt_targets.yaml`, `backends/qdo_files.py` `tolerance_of`); a
parameter target is a plain number (`parameter_targets()`, the
project's `PARAM_TARGETS`) whose unit is implied by its kind (QDO's
frequencies, kappas and nonlinearities in Hz, capacitances in fF, the
charge-line limited T1 in s, participations dimensionless) or not
stated at all (a free-form key such as `RO1_RF1_g`).

- A project may give **`parameter_specs() -> {name: {"tolerance": ..., "unit": ...}}`**
  (optional adapter hook, like `converged`; the tutorial's and V10's
  read a `PARAM_SPECS` dict beside `PARAM_TARGETS`). V10:

  ```python
  PARAM_SPECS = {
      "RO1_RF1_g":     {"tolerance": 0.05, "unit": "Hz"},
      "RO1_RF1_delta": {"unit": "Hz"},
  }
  ```

- `tolerance`: a fraction, or `{abs: ...}` in the parameter's unit.
  Order of precedence, extending today's ("a target's own tolerance
  decides; the project's hook speaks for the targets that set none",
  `backends/qdo.py` `run`): the opt target's own `tolerance:`, then the
  parameter spec's, then the project's `converged` hook.
- `unit`: needed for a parameter whose kind does not fix it, optional
  otherwise (it must then agree with the kind). A parameter without a
  known unit can still be judged, but an expression that reads it with
  units (section 3) is refused.
- Read by everything that judges a parameter: an analysis output
  (section 2), a loop's `until` (section 6), an opt target without its
  own tolerance. Shown with the targets in the GUI and the report.

## 2. Analyses and declared outputs

A study names a function that turns its results into named outputs, in
its `job.yaml` (`analysis:`; a sequence or loop entry sets it, `add
--analysis <file>` for a single study). A template is the MiniStudy
alone (`backends/qdo_templates.py`) and stays so.

```yaml
analysis:
  function: qdesignoptimizer.sequencer.analyses:anticrossing
  args: {var: design_var_length_resonator_RF1, near: 7.0e9, output: RO1_RF1_g}
```

- Referenced like an opt-target `helper:` (`module:function`): a project
  has one design but its studies need different analyses with
  different arguments. QDO ships the general ones
  (`qdesignoptimizer.sequencer.analyses`); a project adds its own in one
  of its `code_modules` (the existing allow-list).
- **It runs in the backend**, new method `analyse(folder, job, records)`,
  where a project's `code_modules` are importable (`engine/worker.py`
  forwards new public methods by itself). In `_run_one` it runs right
  after `run` (after the last point of a sweep) and before the checks
  and the write-back, so a failing analysis writes nothing back.
- **A change to an analysis is a code change**: the modules holding the
  analyses queued studies use join the backend's `code_files` (today a
  project's `code_modules` do not, `backends/qdo.py`), so an edit is
  held and reloaded as any code change.
- Signature:
  `fn(records, **args) -> {"outputs": {...}, "pictures": [...], "ok": bool, "message": str, "retry_with": {...}}`
  with `records` the content of `points.json` (a sweep, section 4) or of
  `iterations.json` (any other study: one record per iteration, which
  the backend writes from QDO's `optimization_results`; today
  `result.json` keeps only the last iteration's parameters). It reads
  files, not live objects, so `reanalyse` needs no Ansys.
- `ok: false` **fails the study** with the message, so a bad result
  cannot feed the next study. A failing analysis may say how to try
  again, `retry_with` (settings for the same study); a loop uses it
  (section 6), a single study only shows it.
- **`reanalyse <id>`** runs a completed study's analysis again from its
  records, without solving, keeping the old outputs in `result.json`
  under `analyses: [...]`.
- Its pictures go to the study folder; its outputs and pictures show in
  the GUI's study details and in the report.

### 2.1 Declared outputs

- **An analysis declares its outputs** beside the function:

  ```python
  def anticrossing_outputs(args, units) -> dict:
      u = units[args["var"]]                    # the swept variable's unit, "um"
      return {
          args["output"]: {"unit": "Hz", "error": True},
          "Lc":    {"unit": u, "error": True},
          "slope": {"unit": f"Hz/{u}", "error": True},
          "f0":    {"unit": "Hz"},
          "bracketed": {"unit": None},          # a flag, not a number
      }
  ```

  (`<name>_outputs(args, units)`, or an `OUTPUTS` dict when they do not
  depend on the arguments); `units` are the design variables' units in
  the store the study is queued against (its campaign's, or the
  project's).
- **A study's declared outputs**:
  - a sweep (section 4): its analysis' outputs only (a target's
    parameter has no single value over N points; the per-point values
    are in `points.json`);
  - any other study: its analysis' outputs, plus the parameters its
    target entries name, switched on or off, in the units their kinds
    or specs give (section 1.3). That includes **capacitances**: QDO
    puts in its parameters only the capacitances its capacitance
    targets name (`design_analysis.py`), and the nets' Ansys names
    exist only once Q3D has run, so a study declares the capacitances
    its capacitance target entries name (`involved_modes`), and fix 9.8
    reads those from the capacitance matrix, which QDO keeps for every
    iteration whatever the targets
    (`optimization_results[i]["capacitance_matrix"]`). A simulation-only
    Q3D study keeps its capacitance entries with `active: false`
    (inactive entries are dropped before `solve` today,
    `backends/qdo_files.py`, which is why the matrix is read instead).
- The backend gives them for a template as well as a queued study,
  `declared_outputs(task, entry, campaign) -> {name: {unit, error}}`
  (`entry`: the study's settings and analysis), so `check`, the GUI and
  the loop editor know them without running.
- **Fixed when queued.** They are written into `job.yaml`
  (`declared_outputs:`), so a store whose unit changes later (another
  campaign, a value rewritten in mm) cannot make declaration and run
  disagree. The analysis gets those units; the backend converts each
  output it returns to its declared unit (a different dimension fails
  the study). An undeclared output, or a declared one missing, fails
  the study ("anticrossing gave no Lc"), so a declaration cannot drift
  from the code.
- Outputs are stored in `result.json` as `values`,
  `{name: {"value": ..., "unit": ..., "error": ...}}`, and as plain
  numbers in `outputs` beside the solve's (what every reader of outputs
  understands). The declaration marks an analysis' own outputs
  (`"analysis": true`); a run is checked against those only. (As
  built in step 1.)
- **An output named like a parameter target is judged** against it with
  the target's tolerance (1.3): "RO1_RF1_g -4.1% ± 3.0% (tol 5%)".
  Being off target does not fail the study: a loop's `until` acts on it.
  A dummy mode's sort frequency (9.5) is never judged.

### 2.2 The first analysis: `anticrossing`

From the skill's `fit_anticrossing.py`: the swept variable `var`; the
two modes nearest `near`; a least-squares fit of the splitting
`sqrt(s^2 (L - Lc)^2 + (2g)^2)` itself; outputs g ± error (under the
name `output`), `Lc` ± error, `slope` ± error, `f0` (the pair's mean at
the crossing), `bracketed`, and the noise in the message; `ok` only
when Lc is inside the window with >= 2 points on each side and no
point clearly below 2g; when not bracketed but the fit gave an Lc,
`retry_with` is the same window re-centred on it; the plot.

## 3. Expressions and results of other studies: `r`

Today `engine/expressions.py` is a whitelist over the Python syntax
tree (no `eval`): numbers, `+ - * / % **`, the listed functions and
constants, and `p['<name>']` (parameter targets) and `v['<name>']`
(design variables). It returns one number. The plan adds exactly:

- **`r['<entry>']['<output>']`**: two string subscripts, no other form:
  the value of an output of another study, with its unit. `<entry>` is
  a needed study's name, or `<loop>.<entry>` (`r['L03.sweep']`) for the
  last run of an entry of a loop the study needs.
- **`err(r['<entry>']['<output>'])`**: that output's error, in the
  output's unit (0 in that unit when it has none). `err` takes only an
  `r` reference.
- **`linspace(a, b, n)`**: only as the whole of a sweep list's
  expression, `n` a literal integer >= 2; gives the list.
- **Unit constants**: the names of 1.2 (`55*um`).
- Nothing else: no comparisons, no booleans; `v` only as
  `v['<name>']`. A loop's
  condition is not an expression (section 6).

### 3.1 Names and which run

- Sequence and loop entries get an optional `name:`, and `needs` may
  list names as well as numbers (`engine/sequence.py`). A queued
  study's `job.yaml` keeps them, `needs_named: {sweep: <id>, q3d: <id>}`
  (`needs` stays the list of ids). A single study names a needed study
  by its id.
- The run read is the one `needs` is satisfied by: the latest
  **successful** run of that study or its requeued copies (`project.py`
  `need_state`, `runs_of`).
- In a loop, `r['<entry>']` is that entry's latest successful run **in
  the current round** (since the round's last restart, 6.4) if the
  entry has already run this round, otherwise its latest successful run
  in an earlier round. So `correct`, a step's `set:` and `finally: set:`
  read this round's sweep, and an entry reading itself (the sweep's own
  window) or a later entry gets the earlier round's run, without a
  `needs`.

### 3.2 When, and by whom

- When the study **starts**, by the runner (run lookup and `loop.json`
  are on the engine side): it resolves every `r[...]` the study's files
  use and passes the mapping to the backend,
  `resolve_inputs(folder, job, r=...)`, which fills in the `=` values as
  it does a MiniStudy's today (`backends/qdo.py` `resolve_inputs`).
- The values, their units and the runs they came from are written to
  `resolved/r.json` **after** `snapshot_resolved` (which deletes
  `resolved/` first, `queue.py`).
- A reference that cannot be resolved at start (no successful run, a
  missing output) or a broken same-values rule (3.4) **fails the
  study** in `_run_one`, with the reason. It is not a `problems()`
  refusal, which would stop the whole runner (`runner.py` `_loop`).
- When queued, `check` verifies everything it can from the needed
  studies' **declared outputs** (2.1), before anything runs: the syntax,
  that each `<entry>` is needed (or is a loop entry), that each output
  exists and is a number, and that the units fit (3.3). A typo or a
  mismatch is found when the study or loop is added, not hours in.

### 3.3 Units in expressions

Every quantity an expression reads has a unit: `r` from its declared
output, `p` from the parameter's spec or kind (1.3), `v` from the store
(`"110.33 um"`).

- `+`, `-` and `%` need one dimension and convert to the left operand's
  unit. A bare number may be added to a dimensionless quantity
  (`1 - p['participation']`); added to a quantity with a unit it is
  refused ("write 55*um").
- `*` and `/` combine dimensions.
- `**` on a quantity needs a constant exponent (any expression of
  numbers alone: `**2`, `** -1.17`, `**(1/2)`) and scales the dimension;
  a non-constant exponent needs a dimensionless base.
- `abs` keeps the unit (a Maxwell mutual capacitance is negative); `min`
  and `max` need one dimension and keep it; `sqrt` halves the
  dimension; the other functions (`log`, `exp`, ...) take a
  dimensionless argument.
- **The result is converted** to the unit of what it sets: a design
  variable's unit in the store, a parameter target's unit, a sweep
  variable's. A different dimension is refused, naming both
  ("Lc - 55*um + delta: um + Hz").
- **Where units are tracked**: sweep lists, `parameter_targets.yaml`
  values, a loop's `set:` and `finally: set:`. These are the only
  places `r` and unit constants may appear.
- **Where they are not**: `prop_to` and a MiniStudy's `=` values keep
  today's bare-number rules (they feed QDO, which takes numbers);
  `r[...]` and unit constants are refused there, so a mm and a um value
  can never meet silently.

All expressions of this plan, checked against the rules:

| expression | result |
|---|---|
| `linspace(r['sweep']['Lc'] - 55*um, r['sweep']['Lc'] + 55*um, 8)` | um, eight values |
| `r['sweep']['Lc'] + p['RO1_RF1_delta'] / r['sweep']['slope']` | um + Hz/(Hz/um) = um |
| `v['design_var_coupl_length_RO_RF_1'] * p['RO1_RF1_g'] / r['sweep']['RO1_RF1_g']` | um · Hz/Hz = um |
| `r['q3d'][<C>] * p['RO1_RF1_g'] / r['sweep']['RO1_RF1_g']` | fF |
| `r['q3d'][<C>] * (p['RO1_RF1_g'] / r['sweep']['RO1_RF1_g']) ** (1 / 1.25)` | fF (dimensionless base) |

### 3.4 Same values

An expression that reads `r` from two or more studies is refused at
start when those runs differ in a design value they share (for a
sweep, apart from the swept ones), naming the variables: the results
must describe the same chip.

## 4. Sweep studies

A sweep is a run setting of an ordinary study, in its `job.yaml`:

```yaml
settings:
  sweep:
    design_var_length_resonator_RF1: [8177um, 8197um, 8217um, 8237um, 8257um, 8277um]
    design_var_length_resonator_RO1: [3026um, 3026um, 3027um, 3027um, 3028um, 3028um]
```

- **Lists are stepped together**: point i takes entry i of every list
  (a zip, not a grid). Lists of unequal length are refused when queued.
  For a grid, write the flattened lists.
- Each entry may be an `=` expression, or a whole list may be one
  `"=linspace(a, b, n)"`. Uneven spacing (most points near the
  crossing) is a list of expressions. Each value is converted to the
  unit of that variable in the store (3.3).
- **`sweep` is an engine setting**: the engine adds it to the allowed
  settings itself (`project.py` checks settings against the backend's
  `settings_keys()`, which for QDO is the project adapter's list,
  `backends/qdo.py`), so every backend's studies accept it.
- **The points are fixed when the study starts**: the runner resolves
  the study folder once (`resolve_inputs`, then `snapshot_resolved`),
  and the lists as run go to `resolved/`. Every point copies the
  study's resolved files, so all points see one snapshot of the store,
  and `resolved/design_variables.json` holds the values the sweep ran
  with (apart from the swept ones, which are in `points.json`).
- **Each point** is one solve with the point's values on top. As
  built: `sweep.make_point(study, n, values, files, values_file,
  params_file)` makes `point_NN/` from the study's resolved files with
  the point's values on top (the backend names its values and targets
  files: `values_file`, `params_file`). The point's targets are the
  study's resolved plain values plus its own `=` entries from `inputs/`,
  filled in with the point's values. The runner then calls `run` on that
  folder with a copy of the job with `iterations: 1`, `save: false`, and
  no `sweep`.
- The study's **targets stay on**: with one iteration QDO takes no
  ANMod step (`design_analysis.py`, the first iteration only measures)
  for an adapter whose `solve` calls `optimize_target` once per
  iteration, as the tutorial's and V10's do; the adapter contract in
  the guide says so. Points are not judged and write nothing back. A
  sweep forces `iterations: 1` and `save: false` and the study's log
  says so (the project's default `iterations` is merged into every
  entry, so other values cannot be refused).
- **Stop** is checked between points, as between studies: the study
  ends with the result status **`stopped`**, beside `done` and `failed`
  (no folder suffix; distinct from the runner's own `stopped` state in
  `runner.json`). It keeps its finished points, does not trip
  `on_failure`, and does not satisfy `needs`. Every reader of result
  statuses learns it: `need_state` (not done), `flow.py` (drawn as
  stopped), the report, `wait`. It is requeued like a failed study.
- **A killed runner**: `_settle_cut_off` marks the cut-off study failed
  as today and also writes **`"interrupted": true`** in its
  `result.json`, so a loop can tell a crash from a failure (section 6).
  As built: `stop --now` and a study's `timeout_hours` cut a study off
  the same way (outcome `interrupted` / `timed_out`), and a requeue
  reuses the points an earlier run solved with the same files and code
  (`reused_from` in `points.json`); an exact requeue of a sweep is
  refused.
- **A failed point** is marked and the rest run. With an analysis, it
  decides whether the study holds; without one, the study fails if any
  point did.
- **Data**: `points.json`, one record per point: its values, its
  status, every measured parameter (mode frequencies, participations,
  the target parameters), and for a capacitance study its matrices
  (nested mappings, fF). `result.json` gets `points: N` and the
  analysis' outputs.
- Running section: `point 3/6`. Report: one entry with the points table
  and the analysis' plot.
- **Path length**: `point_NN/` adds to every Ansys path; the backend's
  path-length warning (`project.py`, V10's `path_limit` 259) counts it.

## 5. State-relative goals: an expression in the parameter targets

A goal that follows the state needs no new keyword: it is a study's
parameter-target value written as an expression over the results of
the studies it needs (section 3). For the coupling capacitor, two
ordinary studies after the sweep:

1. **`q3d`**: the Q3D study, simulation only (its capacitance target
   entry kept with `active: false`), at the design values the sweep ran
   with. It measures C_old (2.1, fix 9.8).
2. **`correct`**: the same Q3D study with its capacitance target on,
   `needs: [sweep, q3d]`, and in its `parameter_targets.yaml`

   ```yaml
   comb_3_name_qubit_1__to_inner_pad_1RF_ref_line_1_capacitance: >-
     =r['q3d']['comb_3_name_qubit_1__to_inner_pad_1RF_ref_line_1_capacitance']
      * p['RO1_RF1_g'] / r['sweep']['RO1_RF1_g']
   ```

   that is `C_goal = C_old * g_target / g_measured`. The redo:
   -2.999 fF * 11.795 / 12.16 = -2.909 fF.

When `correct` starts, the expression is filled in and the folder's
`parameter_targets.yaml` holds a plain number before `run` reads it, so
ANMod, the `converged` check, the judging and the report see an
ordinary target. Nothing changes in QDO, ANMod or a project's adapter.
A requeue starts from `inputs/`, where the expression still is, and
works the goal out again from the then-latest runs. Another relation
is another expression (3.3's last row).

What this needs:

- **`=` values in `parameter_targets.yaml`**, evaluated at start before
  the MiniStudy's. Today only the MiniStudy's are, and `check_folder`
  refuses a value that is not a number (`backends/qdo.py`): it accepts
  an `=` string and checks it (3.2). The fake backend does the same.
- **The parameter may be the study's own** (fix 9.1): a capacitance
  between two Ansys nets is study-specific.
- The same-values rule (3.4).

The cost against a single study is one extra Q3D solve (minutes).

## 6. Loops

A study sequence file with a `repeat:` block instead of `studies:`. The
direct step (section 8), the first loop to build:

```yaml
version: 1
name: Tune RO1-RF1 coupling g
repeat:
  studies:
  - name: sweep
    study: B1.ro_rf
    settings:
      sweep:
        design_var_length_resonator_RF1: "=linspace(r['sweep']['Lc'] - 55*um, r['sweep']['Lc'] + 55*um, 8)"
    analysis: {function: qdesignoptimizer.sequencer.analyses:anticrossing,
               args: {var: design_var_length_resonator_RF1, near: 7.0e9, output: RO1_RF1_g}}
  until: {after: sweep, output: RO1_RF1_g}       # judged with RO1_RF1_g's tolerance (5%)
  set:                                           # the step, when until is not met
    design_var_coupl_length_RO_RF_1:
      value: "=v['design_var_coupl_length_RO_RF_1'] * p['RO1_RF1_g'] / r['sweep']['RO1_RF1_g']"
      range: [55um, 220um]
  max_rounds: 3
  step_after_last_round: false                   # the default
  analysis_retries: 1                            # the default
  first:                                         # round 1: an entry's keys where r has nothing yet
    sweep:
      settings:
        sweep: {design_var_length_resonator_RF1: [8167um, 8187um, 8207um, 8217um, 8227um, 8237um, 8257um, 8277um]}
  finally:                                       # once converged
    set:
      design_var_length_resonator_RF1:
        value: "=r['sweep']['Lc'] + p['RO1_RF1_delta'] / r['sweep']['slope']"
```

The Q3D round, where the variable does not act in proportion: no
round `set:`, and two more entries (section 5):

```yaml
  - name: q3d
    study: B1.ro_rf_cap
    simulation_only: true        # every target off, entries kept: measures C_old
    needs: [sweep]
  - name: correct
    study: B1.ro_rf_cap
    needs: [sweep, q3d]
    parameter_targets:           # written into the study's parameter_targets.yaml
      comb_3_name_qubit_1__to_inner_pad_1RF_ref_line_1_capacitance: >-
        =r['q3d']['comb_3_name_qubit_1__to_inner_pad_1RF_ref_line_1_capacitance']
         * p['RO1_RF1_g'] / r['sweep']['RO1_RF1_g']
    settings: {iterations: 4}
    checks: [converged]
    save: true
```

### 6.1 The parts

- `studies`: sequence entries, each with a `name`. Every sequence
  entry (in a loop or not) also accepts `analysis` (2),
  `simulation_only: true` (every target switched off, the entries kept:
  the mechanism of `add --simulation-only`, 9.7) and
  `parameter_targets: {name: value or =expression}`, written into the
  study's `parameter_targets.yaml` when queued (today an entry accepts
  only `settings, checks, save, on_failure, notes, needs`,
  `engine/sequence.py` `_ENTRY`).
- `until: {after: <entry>, output: <name>}`: not an expression. After
  the named entry's run, its output is compared with the parameter
  target of the same name and that target's tolerance (1.3; a loop
  whose output has no tolerance is refused when added). Verdicts:
  - **converged**: |deviation| <= tolerance and the output's error <=
    tolerance;
  - **unresolved**: |deviation| <= tolerance but the error is larger
    ("within tolerance, but the error (6%) exceeds it": another round
    would measure the same; it needs more points or passes);
  - **not met**.
  `after` defaults to the last entry.
- **The step**: what a round does after `until`'s entry when `until` is
  not met: the remaining entries (the Q3D round's `q3d` and `correct`),
  then the round's `set:`.
- `set:` (a round's): design variables worked out from the round's
  results, written at the step's end to the store the loop's studies
  use (the recorded write of fix 9.2). Each needs a `range`; a value
  outside is clamped and the history says so. **`v` in a `set:` is the
  value `until`'s entry ran with** (its `resolved/design_variables.json`),
  not the store's: the step scales what was measured. If the store's
  value differs from it when the step is taken (something else wrote
  it), the loop stops, naming the variable and both values.
- `max_rounds`: the most rounds the loop runs.
- `step_after_last_round` (default `false`): whether the last allowed
  round still takes its step. By default it does not: the store keeps
  the values whose g was measured, and the step is recorded as
  *untaken* (Apply step in the GUI).
- `analysis_retries` (default 1): when `until`'s entry fails with an
  analysis that gave `retry_with` (an unbracketed sweep: the window
  re-centred on the fitted Lc), the entry is queued again with those
  settings, at most this many times per round. Never an open-ended
  search.
- `first`: for round 1, keys that replace an entry's own (same shape as
  the entry), where its expressions would read a run that does not
  exist. `check` refuses a loop whose round 1 reads its own entry
  without a `first`.
- `finally: set:`: once converged, values from the last round (no
  `range` needed): here the filter's placement.

### 6.2 State and driver

A loop's state is `out/loops/<Lnn>/loop.json`: a copy of the spec
(editing the file in `study_sequences/` does not change a running
loop), the round, the entry it is at, its current study's id, the
attempt, the history (per round: each entry's runs and outputs, the
verdict, the step), pending writes, an untaken step, flags set from the
GUI, and the status.

- **Ids and tags**: a loop queues **one study at a time**, with ids
  `L03-<entry>-r2a1-...` (round 2, attempt 1) and `job.yaml`
  `loop: {id: L03, round: 2, entry: sweep, attempt: 1}`.
- **The loop owns its studies' failures**: they are queued with
  `on_failure: continue`, so a failed loop study never stops the runner
  (`runner.py` `_loop` returns only on `abort`) and never halts
  unrelated studies.
- **The runner calls `advance()`** for every loop that is running,
  applying a step or waiting: at start after each project's
  `_settle_cut_off` (whatever that found), after every `_run_one`, and
  before it would return on an empty queue. It is the only writer of a
  loop's progress; the GUI's buttons set flags and fields.
- **A loop is one entry in the queue** (decided 2026-11-30, replacing
  "one loop at a time" and "queued at the top"): its first study goes
  where the loop is added (the end of the queue); once one of its
  studies has run, the next goes to the top (`FolderQueue.add(
  position=0)`, and the workspace's shared order), where the loop now
  is. Studies queued before it run first, those after it wait; two
  loops run one after the other in queue order.
- **Writes happen once**: a `set:` or `finally: set:` value is computed,
  written to `loop.json` as *pending*, committed to the store, then
  marked *applied*. A restart re-commits a pending value as recorded,
  never recomputes it (a step reads the variable it writes). The
  pattern of the runner's `COMMITTING` record.
- **Restart-safe queueing**: if the runner died between queueing a study
  and writing `loop.json`, `advance()` adopts a pending study tagged
  with the next (round, entry, attempt) instead of queueing a second.
- **Locking**: every change of `loop.json` is made under the queue's
  order lock (`state.py` `order_guard`, a cross-process file lock), and
  written to a temporary file and renamed, so a runner stopped mid-write
  leaves the old or the new state, never half.
- **Campaign**: a loop added in a campaign queues every study in it and
  writes `set:` to its store.

### 6.3 States and events

Statuses: **running**, **applying step** (Apply step on an ended loop),
**waiting** (another loop runs in the project), and the ended ones:
**converged**, **unresolved**, **max rounds reached**, **stopped**,
**failed**. "Current" is the loop's current study.

| event | the loop |
|---|---|
| current queued, running, on hold, parked, being edited | nothing |
| current done, an entry before `until`'s | the next entry is queued |
| current done, an entry of the step | the next entry of the step is queued; at the step's end `set:` (pending, then applied); then, unless that was the last allowed round, the next round's first entry; after the last allowed round: *max rounds reached* |
| current done, `until`'s entry: converged | `finally` (pending, then applied); *converged* |
| ... unresolved | *unresolved* |
| ... not met, rounds left | the step |
| ... not met, last allowed round | with `step_after_last_round`: the step, then *max rounds reached*; without: the step recorded as untaken, *max rounds reached* |
| current failed, `interrupted: true` (runner killed) | stays running; an `_rN` copy (same tag) is queued at the top and becomes current |
| current stopped (Stop during a sweep) | the same |
| current failed, `retry_with` given, attempts left | the entry queued again with those settings, attempt + 1 |
| current failed otherwise | *failed*, with the study's message |
| current removed from the queue | *stopped* |
| a pending write raises (store locked, bad value) | *failed*; the value stays pending; Resume re-commits it |
| the person requeues the current study (CLI or GUI) | adopted as the loop's current study, as Resume; the runner's "requeue it to run again" message says "the loop requeues it" for a loop study |
| the person requeues a finished loop study | an ordinary study outside the loop, with a new `x-` id (no `L03-` prefix, no `loop:` key), so the hold and `r` ignore it |
| **Stop after this round** | a flag: when the round's verdict is *not met*, the loop stops before the step and records it as untaken (*stopped*); a met verdict ends the loop as usual |
| **Resume** (stopped or failed) | a pending write is re-committed; an untaken step is taken; then the loop goes on where it was: the current entry queued again (fresh from the spec if it was removed), or, after a step, the next round's first entry; attempt reset |
| **One more round** (max rounds reached) | `max_rounds` + 1; an untaken step is taken; then the next round |
| **One more round** (unresolved) | `max_rounds` + 1; the round runs again at the same design (no step: g was within tolerance), usually after Edit added points |
| **Apply step** (an ended loop with an untaken step) | *applying step*: the step's studies are queued and its `set:` applied, driven by `advance()`; then back to the ended status, "step applied" |
| **Edit** (any status but converged) | values only: `until`'s output, `max_rounds` (not below the current round), `set:`, `step_after_last_round`, `analysis_retries`, the entries' settings and analysis arguments. Entries cannot be added, removed or renamed. `check` runs on the edited loop before it is saved (an analysis argument can rename the `until` output); saved to `loop.json`, applies from the next study queued |
| Resume, One more round or Apply step while another loop of the project runs or applies a step | *waiting*: it starts when that one ends (*applying step* counts as running for the one-at-a-time rule) |
| code changed while running | see 6.4 |

### 6.4 Code changes

Today the hold keys on `sequence_of(job)`, which reads
`job.sequence["id"]` (`engine/code_change.py`); a decision clears the
hold only when it is *continue*, and *restart* re-queues the whole
sequence as a new `sNNN`.

- `sequence_of` returns `job.loop["id"]` for a loop study, so the
  current and later loop studies are held like a sequence's.
- The loop parks its held current study and shows the choice on its
  row:
  - *continue*: recorded as today (`continue` with the code version);
    the study is unparked.
  - *restart the round*: recorded as
    `{choice: continue, code: <version>, restarted_round: N}`, so the
    hold releases; it never calls `code_change.restart`. The held study
    is removed, and the round starts again at its first entry, attempt
    1. Earlier rounds and their writes stand; within a round `r` reads
    only runs since its last restart (3.1), so the discarded run is
    never read.

### 6.5 Before and after a loop

- **Studies before**: an entry may `needs` a study queued before the
  loop, by its id (the one coupled solve that finds the first window),
  and `first:` may read it through `r`.
- **Studies after**: `needs: [L03]` is satisfied when the loop has
  *converged* and its `finally` is applied; such a study reads the
  loop's last runs as `r['L03.sweep'][...]`. A loop that ended another
  way leaves them waiting with "needs L03, which ended <status>: Resume
  or One more round on L03" (not today's "requeue it",
  `project.py` `need_state`).
- A loop advances only while a runner runs. `stop` stops between
  studies (or points) as today; the loop stays *running*.
- Otherwise a loop's studies are ordinary studies (campaign, checks,
  report). A loop belongs to one project.

### 6.6 Uncertainty and cost

With the 5% tolerance, the sweep's own error must be below 5%. Six
well-placed points at 15 passes gave 2.5-5% in the redo, too close; the
example's round 1 (`first`) uses eight, six of them within about
±1.5 g/s of Lc; later rounds' `linspace` spaces eight evenly over
±55 um, fewer of them near Lc. If that error is too large, a later
round's list is eight expressions around `r['sweep']['Lc']` instead. Expected
to give ~2-4% (to be confirmed on the first loop run). At 18-30 min a
point that is 3-4 h per sweep; the direct step needs one or two rounds
after the first, so a tune-up is about a working day.

## 7. GUI and report

### 7.1 Running loops

- A **row per loop**, in the section where it is: in Queue while it
  waits or is between studies, in Running while its study solves, in
  Completed once it has ended (one entry, where its last study ran):
  `Loop L03 Tune RO1-RF1 coupling g round 2/3`, its message and its
  buttons, its chain (the round's studies in order, each done, running,
  queued, next or skipped, then the step; each study's settings,
  analysis, needs and simulation-only in a table), and its studies so
  far listed under it (each marked
  `L03 round 2`; they are not listed apart in Completed).
- Buttons, as in 6.3: **Stop after this round**, **Resume**, **One more
  round**, **Apply step** (shown when a step is untaken), **Edit**, and
  the code-change choice (6.4) when held.
- The loop's **history**: per round the `until` quantity with its
  error, the step (values set, clamped or not, or the goal a `correct`
  study worked out), a small plot against round.
- Add menu: a sequence file with `repeat:` is offered like any
  sequence; adding it starts the loop (or makes it *waiting*).

### 7.2 Making a loop

In the study sequence editor (`app/layout.py` `sequence_editor`, saved
as `study_sequences/<name>.yaml` like any sequence). Today an editor
row holds only a template, a one-line settings field, notes and an
`extra` store (`app/callbacks.py` `_rows_from`); `save_sequence` and
`parse_sequence` learn `repeat:` in step 4a first. The editor adds:

- a **Repeat as a loop** switch: the sequence's studies become the
  round's entries;
- per entry: a **name** (filled in from the study, editable), its
  **needs** by name, and an **analysis** picked from the known ones
  (QDO's and the project's `code_modules`), with its arguments as
  fields;
- a sweep entry's **Sweep** table: variables as columns, points as
  rows, each cell a value or an `=` expression, or one `linspace` row;
- **Until**: the entry and the output, both dropdowns (the entry's
  declared outputs that have a parameter target), with the tolerance
  shown read-only from the parameter specs and a link to where it is
  set (it belongs to the specification);
- **Step**: the variables to set, each with its expression and range;
- **Max rounds**, **Take the step after the last round** (off),
  **Analysis retries** (1);
- **First round** values and **When converged** (`finally`) values;
- every expression is checked when its field changes (a Dash callback
  on the value, debounced), as `check` does, with the result's unit
  beside it ("-> um"). An **Insert result** dropdown beside each
  expression field lists the needed entries' declared outputs with
  units (`declared_outputs(task, entry, campaign)`) and inserts
  `r['sweep']['Lc']` at the end (no completion while typing: that would
  need a custom script). A loop that cannot run cannot be saved; the
  YAML it saves is shown beside the form.
- A running loop's **Edit** opens the same form with only the fields
  6.3 allows, and saves to its `loop.json`.

### 7.3 Report

- A **loop section** instead of its studies scattered: per round the
  sweep (points table, the analysis' plot, g ± error, Lc, bracketed, any
  retry), then the step (the value set, clamped or not; or the
  correction: C_old, g measured -> wanted, C_goal, the design variable
  before -> after, converged); then the result: converged in N rounds
  (or not, and by how much), the `finally` values, a step not taken,
  and everything written back.
- Default selection: a loop counts as one entry; its studies stay
  readable in the full report, marked `L03 round 2`.
- Analysis outputs and pictures in every study's entry (step 1); a
  sweep's points table (step 3).

## 8. The measured relation between the cheap and the expensive quantity

A state-relative goal (section 5) is a model of how the cheap quantity
(Q3D's C) follows the expensive one (the swept g). The lumped picture
says g ∝ C.

**Measured** (PBC V10 branch 1, campaign `rf1_tuneup/g_redo`,
2026-11-29): three trusted six-point sweeps at three coupling lengths,
and at each the Q3D matrix of the full model and of the capacitor's
pads alone.

| coupling length | swept g (MHz) | Cg full (fF) | lumped g (MHz) | C pads (fF) |
|---|---|---|---|---|
| 90 um | 9.70 ± 0.50 | 2.540 | 7.30 | 1.189 |
| 110.33 um | 12.16 ± 0.36 | 2.999 | 8.60 | 1.571 |
| 132 um | 14.60 ± 0.37 | 3.499 | 9.99 | 1.977 |

| g against | g = k·x: chi2 (2 dof) | g ∝ x^n |
|---|---|---|
| coupling length | 0.20 | n = 1.06 ± 0.14 |
| Cg full | 2.6 | n = 1.25 ± 0.16 |
| lumped g = Cg/(2 sqrt(Cr Cf))·f | 3.0 | n = 1.28 ± 0.17 |
| C pads | 3.4 | n = 0.80 ± 0.10 |

- **g follows the capacitance about in proportion.** No proxy is told
  from proportional at two sigma; the full Cg runs a little steep
  (g/Cg +9% from 90 to 132 um), the pads' C a little flat (-9%).
- **The first run's "g ∝ C^3" was noise.** Its two sweeps (13.4 ± 1.2
  MHz at 110.33 um, 9.1 ± 0.7 at 94.97) are each within two sigma of
  this table; the exponent came from dividing two such errors by a 12%
  step. Two rounds cannot measure a relation.
- **Q3D's absolute g is 25-32% low**, and the factor drifts with the
  length (1.33 -> 1.46): calibrating on a sweep is needed, and good for
  small steps.
- **The coupling length itself tracks g best**, in proportion: for this
  capacitor `L_new = L · g_target / g` is enough. The Q3D correction
  earns its place where the variable does not act in proportion (a
  gap, a finger count).
- g was on target as designed (+3.1% ± 3.1%): *converged* at 5%.

So: the **direct step** is the tune-up's loop (6, first example); the
**Q3D round** is the general one (5, 6 second example), with n = 1.25 a
20% step leaves ~4%, two rounds at most; **nothing is learned from the
rounds**: a relation's exponent, when needed, is measured once like
this and written into the expression.

## 9. Fixes from the hand runs (independent of the rest)

1. **Study-local parameter targets.** A study's `parameter_targets.yaml`
   may only change goals the project has; a capacitance goal between two
   Ansys nets is study-specific. Accept new keys of the kinds a study can
   produce (capacitances, and the frequency of a mode the study's
   MiniStudy lists), shown as the study's own. Today the
   agent had to edit the project's `parameter_targets.py`, which counts
   as a code change.
2. **`campaign set <key> <name>=<value> --why "..."`** (and the same for
   the project's store): write one value with a
   `design_variables.meta.json` record (who, why, when). A loop's
   writes use the same function.
3. **A running study's folder.** `out/completed/<id>_<time>/` exists from
   the moment the study starts. Every reader (`report`, analyses,
   scripts) treats a folder without a final status as running. `wait`
   prints "still queued" at its timeout for anything not finished
   (`engine/cli.py`), a running study too: say "still running".
4. **`add` is slow**: 30-60 s per study (each CLI call builds the chip
   for the name check) and prints the build's output over the id. Add
   several studies in one call (`add <study> --values <file>` per study
   or a list): one build; print the ids last.
5. **Dummy modes.** QDO solves as many modes as the MiniStudy lists and
   names them by sorting their *target* frequencies
   (`design_analysis.get_simulated_modes_sorted`), so a study that must
   solve past an extra mode needs a slot whose frequency sorts there;
   the hand runs borrowed `cavity_1` for V10's spurious 4.88 GHz mode.
   QDO stays as it is: with fix 1, a study may list a dummy mode
   (`spare_1`) in its MiniStudy and give it a study-local frequency to
   sort by (`spare_1_freq: 4.9e9` in its `parameter_targets.yaml`); its
   measured frequency is an output like any other, and no target judges
   it. Fix 1 accepts frequency keys of mode names the study's MiniStudy
   lists. (V10's spurious mode is probably the model's: its coupled
   template places no wire bonds, `hfss_wire_bond_threshold: 100mm`.
   Untested.)
6. **`study.log`** prints QDO's default HFSS setup (`max_passes: 10`)
   before the study's own: log the passes actually used.
7. **`add --simulation-only`**: queue a study with every target off.
8. **A capacitance study reports its capacitances**: the mutual and self
   entries its capacitance target entries name (2.1), read from the
   matrix, in its outputs, named as QDO's `param_capacitance`. Step 0
   writes them as plain numbers in fF, like every output today; step 1
   makes them declared outputs with units and puts them in
   `iterations.json`. Today
   a simulation-only Q3D study says "nothing measured".
9. **`run --keep`**: the runner waits for more studies instead of
   exiting on an empty queue (loops do not need it: `advance()` queues
   before the runner returns).

`on_failure` stays `abort` by default for ordinary studies.

## 10. Build steps

Each step: code, tests on the fake backend (`backends/fake.py`), the
docs (the agent guide `guide`, the tutorial README), and a commit.
Tests that need Ansys are marked and run by hand on the tutorial chip.
A step is done when its tests pass and the guide describes it.

**Step 0. Fixes and foundations** (9; 1.2; 1.3)
- The nine fixes (9.1-9.9; 9.5 after 9.1).
- `engine/units.py`; parameter specs: the adapter hook, the precedence
  of tolerances, the tolerance beside each target in the report; the
  tutorial's `PARAM_SPECS`.
- (Built in step 1 instead, where they are first used: the fake
  backend's parameter targets with specs. The GUI shows a spec's
  tolerance where an output is judged; the parameter-targets editor
  does not list the specs yet.)
- Tests: units table and conversions; precedence of tolerances; each
  fix.

**Step 1. Analyses** (2; 1.1 for `analysis` and `declared_outputs`)
- `job.yaml` keys `analysis` and `declared_outputs` (through requeue,
  restart, GUI save); `iterations.json`; the backend's `analyse` and
  `declared_outputs`; declarations fixed when queued and outputs
  converted; judging with specs; `retry_with` shown; `reanalyse`;
  analysis modules as code files; `add --analysis`; outputs and pictures
  in the GUI and the report.
- `analysis` in a sequence entry (`engine/sequence.py` `_ENTRY`); the
  module `qdesignoptimizer/sequencer/analyses.py`, with a small analysis
  over iterations (`anticrossing` joins it in step 3).
- Fake backend: declared outputs and that analysis.
- Tests: declaration drift fails; conversion; judging; reanalyse; a code
  change in an analysis module holds.

**Step 2. Expressions and `r`** (3; 5; 1.1 for `needs_named`)
- Named entries and `needs` by name in ordinary sequence files, and the
  entry keys `simulation_only` and `parameter_targets` (`engine/sequence.py`
  `_ENTRY`, `save_sequence`); `needs_named`; `r`, `err`,
  unit constants, unit tracking and the refusals of 3.3; resolution by
  the runner, `resolve_inputs(..., r=)`, `resolved/r.json`; start-time
  failures in `_run_one`; `=` values in `parameter_targets.yaml`
  (backends and fake); the same-values rule; `check` from declared
  outputs.
- Tests on the fake backend: rows 2-5 of 3.3's table as bare
  expressions (row 1 is `linspace`, step 3); every refusal; a
  state-relative goal (section 5) with a fake non-sweep study whose
  analysis outputs `RO1_RF1_g`, and a fake capacitance; marked Ansys
  test: the tutorial's Q3D study.

**Step 3. Sweep studies** (4; 2.2)
- `sweep` as an engine setting; the runner's point loop with one
  resolved snapshot; the backend's `point_inputs` (QDO and fake);
  `points.json`; the `stopped` status and its readers; `interrupted:
  true` from `_settle_cut_off`; `linspace`; path-length count; Running
  section; report entry; `anticrossing` with its declared outputs and
  `retry_with`.
- Fake backend: a toy anticrossing output depending on the point's
  values.
- Tests: zip and unequal lists; unit conversion of sweep values; row 1
  of 3.3's table; the same-values rule's exception for swept variables
  (3.4); stop between points; a killed runner; anticrossing on the fake
  data, bracketed and not; marked Ansys tests: a three-point sweep on
  the tutorial chip, and an eight-point V10 sweep with `anticrossing`
  (the measurement the decision on step 4 waits for).

**Step 4a. Loop engine** (6; 1.1 for `loop`)
- `repeat:` in the sequence file; the `loop` job key; `loop.json` with
  atomic writes; `advance()` in the runner at its three places; every
  row of 6.3; ids `L..-<entry>-rNaM`; `on_failure: continue`; one loop
  per project (*waiting*); `workspace.added(position)`; pending writes;
  `v` from the until entry's inputs; `needs: [L..]` and its message;
  `r['L03.entry']`; code-change hold and decisions (6.4); CLI commands
  for the buttons (`loop stop-after-round|resume|more|apply-step|edit`).
- Tests on the fake backend: a loop converging in two rounds; every row
  of 6.3, including a runner killed at each write; two loops; requeue
  of the current and of a finished study; a code change with both
  choices.

**Step 4b. Loop GUI and report** (7.1, 7.3)
- The loop row, its buttons and history; loops in the Add menu; the
  report's loop section.

**Step 4c. Loop editor** (7.2)
- The sequence editor's loop form, live checks and Insert result.

**Step 5. The skill**
- `purcell-filter-via-g-from-anticrossing` queues the loop instead of
  doing it by hand; run it on PBC V10 branch 1 and compare with the
  hand-run result (g 12.16 ± 0.36 MHz at 110.33 um, *converged* at 5%).

## Decided

- **The first build is steps 0-3.** Step 4 (loops) starts only after a
  real V10 sweep with the `anticrossing` analysis has shown what eight
  points give (is the error below the 5% tolerance?) and whether loops
  earn their cost; step 5 follows step 4.
- QDO is not changed: a dummy mode is study-local (9.5).
- g's tolerance is 5%, held with its unit in the parameter specs (1.3).
- Outputs are declared with units, fixed when queued; expressions track
  units where they set design variables, parameter targets and sweep
  lists, and refuse `r` and unit constants elsewhere (2.1, 3.3).
- No `target_prop_to` keyword: a state-relative goal is an expression
  in a study's parameter targets (5).
- Sweeps take flattened lists; no grid form. Uneven spacing is a list
  of expressions.
- A loop belongs to one project; one runs at a time per project.
- A loop's studies run with `on_failure: continue`; a crash or a Stop
  never ends a loop, a failure does (after its retries).
- A loop does not take its last step unless `step_after_last_round`;
  the untaken step can be applied later.
- An unbracketed sweep is re-centred once (`analysis_retries: 1`).
- Stop after this round stops before the step; Resume and One more
  round take an untaken step first.
- A running loop's entries are fixed; Edit changes values only and is
  checked.
- A requeued copy of a finished loop study is outside the loop, with a
  new `x-` id.
- Loops are made in the GUI's sequence editor as well as in files.
- Nothing is learned from a loop's rounds.
