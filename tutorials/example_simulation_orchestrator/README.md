# Simulation orchestrator: a queue of QDO studies

The notebooks in `examples_coupled_transmon_chip/` run one study at a
time, by hand: build a `MiniStudy` and its `OptTarget`s in Python, make a
`DesignAnalysis`, call `optimize_target` a few times, copy the result
into `design_variables.json`. `qdesignoptimizer.orchestrator` turns that
into a queue:

- a **study** is a folder of plain files (`ministudy.yaml`,
  `opt_targets.yaml`, `job.yaml`) made from the project's templates when
  it is queued, editable until it runs and kept, with what it found,
  after;
- it is the same study all the way, under one name: **on hold → queued →
  running → completed** (or failed, or interrupted); its folder moves along;
- studies run **one at a time**, in the order of the queue, unattended;
- a study that ends on target **writes its tuned design variables back** into
  the project's `design_variables.json`, so the next study starts from
  them, and records each write in `design_variables.meta.json`;
- a **study sequence** queues a named sequence of studies in one go;
- a **sweep** solves one study at a list of values of a design variable,
  and an **analysis** turns its points into a result (the coupling g
  from an anticrossing, say);
- a **loop** repeats a set of studies, stepping a design variable between
  rounds, until a result is on target or its rounds run out;
- a **report** (brief or full, Markdown and PDF) shows what was run and
  which study set each design variable;
- a **campaign** is a lab-log folder for one question (tune up the
  chip, a Purcell filter, mesh sensitivity), optionally with its own
  copy of the design variables, nested as deep as the question needs;
- a Dash **GUI** shows the queue, the running study, the completed ones
  with their convergence plot, and lets you add, reorder, edit and
  requeue studies.

## Getting started

1. **Install** from the repository root: `pip install -e .`, then
   `pip install --no-deps "quantum-metal>=0.8.1,<0.9"` (see the
   installation page). This brings the GUI's `dash` and the commands
   `qdo-orchestrator` and `qdo-orchestrator-gui`.
2. **Try it without Ansys**:
   `qdo-orchestrator-gui tutorials/example_simulation_orchestrator/demo`,
   open <http://127.0.0.1:8051>, **Add** the study sequence `tune_R1` of
   `chip_qdo` and press **Start**. Two studies run in about 10 s.
3. **Set up your chip**: copy `coupled_transmon_chip/` into a folder
   beside your design code, point `simulations/orchestrator.py` at it
   (where the code is, the function that builds the design) and turn
   your mini-studies and opt targets into templates. Then
   `qdo-orchestrator <folder> check-templates` builds the chip from each
   one without solving. [A project on top of QDO](#a-project-on-top-of-qdo)
   says what each file is.
4. **Queue and run**: in the GUI, or
   `qdo-orchestrator <folder> sequence <name>` and
   `qdo-orchestrator <folder> run --yes` (this solves with Ansys).
5. **Read the results**: click a study under **Completed**, or open its
   folder `out/completed/<id>_<start time>/`.
6. **With Claude**: copy this folder's `CLAUDE.md` into your project.
   Claude then reads `qdo-orchestrator guide` and follows the rules in it.

This folder holds four things:

| Folder | Ansys? | What it is |
| --- | --- | --- |
| `demo/` | no | One tiny project, `demo/chip_qdo`, that "solves" in 5 s: the full QDO path with a dummy in place of Ansys. Start here to see the queue, the runner and the GUI work. |
| `coupled_transmon_chip/` | yes | The chip of `examples_coupled_transmon_chip/`, set up for the orchestrator: the same design, its studies as templates. |
| `tunable_coupler_chip/` | yes | The chip of `examples_coupled_transmons_tunable_coupler_chip/`: two qubits, their resonators and a tunable coupler, all five modes in one eigenmode solve (`main_eigenmode_two_qubit_resonator.ipynb`). |
| `tunable_coupler_partitioned/` | yes | The same chip, split as `main_eigenmode_two_qubit_resonator_partitioned.ipynb` splits it: qubit 1 with its resonator, qubit 2 with its resonator, and the coupler with both qubits, three smaller solves in rounds. Each partition tunes only its own targets. |

## Try it without Ansys

From the repository root:

```bash
python -m qdesignoptimizer.orchestrator.app tutorials/example_simulation_orchestrator/demo
```

Projects you name are added to the ones connected before; with none
named, those open again.

Open <http://127.0.0.1:8051>. Top left is the **Shared queue** of every
connected project (the queue, the studies on hold, the completed ones,
the log); bottom left the **Projects** area, with the project worked on, one at a time (the picker's last entry,
**+ Connect or disconnect project folders**, does that, remembered for
the next start), with its study sequence templates, study templates
and campaigns, each with **+ New**; right, the **Editor**, where a
study opens read only until you press **Edit** (a study that has run
offers **Edit copy** instead).
**Add** the study sequence `tune_R1` of `chip_qdo` to the queue, then
**Start**. Two studies run (about 10 s), frequency then
linewidth, and each writes the design variable it tuned back into
`demo/chip_qdo/design_variables.json`; click one under **Completed** to
see its files and convergence plot. `tune_all` chains four studies
from a sequence file, `chip_qdo/study_sequences/tune_all.yaml`. More in `demo/README.md` (in the online docs: *Orchestrator demo*).

## A project on top of QDO

`coupled_transmon_chip/` is what you add to a QDO design to queue its
studies. Nothing in `design.py` changes: the project imports it from
`../../examples_coupled_transmon_chip/`.

```
coupled_transmon_chip/
├── simulations/orchestrator.py      the adapter: HOW a study is solved
├── ministudies/                  WHAT can be queued: one MiniStudy per file
│   ├── resonator_kappa.yaml        -> Q1.resonator_kappa, Q2.resonator_kappa
│   ├── qubit_charge_line.yaml      -> Q1.qubit_charge_line, Q2.qubit_charge_line
│   ├── Q1_qubit_resonator.yaml     -> Q1.qubit_resonator
│   └── Q1_qubit_resonator_scattering.yaml -> the same, then kappa from S21
├── opt_targets/                  the project's OptTargets, each with a name
│   ├── qubit_resonator.yaml
│   └── charge_line.yaml
├── study_sequences/tune_Q1.yaml        a named sequence of studies
├── parameter_targets.py          PARAM_TARGETS, as in every QDO project,
│                                 and PARAM_SPECS: tolerances and units
└── design_variables.json         the store (made on first use, git-ignored:
                                  the chip's values, junction inductances
                                  and resonator lengths estimated from
                                  the targets)
```

### The adapter: `simulations/orchestrator.py`

A file with a `make_backend()` that returns `QDOBackend(project)`. The
project object says where the design lives and how one study is solved;
its `solve` is the loop of the notebooks:

```python
def solve(self, study, targets, folder, settings, variables, params):
    chip = self.design(variables)              # build with the study's values
    analysis = DesignAnalysis(
        DesignAnalysisState(chip, render, params),
        mini_study=study,                      # from the study's ministudy.yaml
        opt_targets=list(targets),             # from its opt_targets.yaml
        save_path=get_save_path(str(folder) + "/", n.CHIP_NAME),
        update_design_variables=False,         # the orchestrator writes back
        ...
    )
    for _ in range(settings["iterations"]):
        analysis.optimize_target({}, {})
    return analysis
```

The full list of hooks (all optional beyond `solve`,
`parameter_targets`, `settings_keys`, `default_settings`, `before_step`)
is the `QDOProject` protocol in
`src/qdesignoptimizer/orchestrator/backends/qdo.py`.

When the chip's packages are in another Python environment than Dash,
set `QDO_WORKER_PYTHON` to that environment's `python`: the GUI runs the
chip's code there.

### Which value a study runs with

![Which value a study runs with: what is fixed when it is made, what is read when it starts, and what wins over what](../../docs/source/orchestrator_values.svg)

- **Fixed when the study is made**: its MiniStudy, its opt targets and its
  study settings (`job.yaml`: iterations, checks, write back, and how the
  queue treats it). They are copied into its folder, so a later change to the
  template, the project's opt targets or the sequence does not reach a
  study that is already queued. Edit the study itself, or queue it again.
  The study settings start from the project's defaults; what is given
  when the study is queued wins over them (a sequence's `defaults:`, then
  its entry; a loop's entry, and its `first:` for round 1; `--settings`
  on `add`), and an edit of the queued study wins over that.
- **Read when it starts**: the design variables and the parameter targets.
  A change made while it waits still counts, and so does what the studies
  before it wrote back. A campaign's own (its copy of the design
  variables, the targets it sets) win over the project's. One set in the
  study's own tab is for that study only, and wins over both.
- **`=` expressions** in a MiniStudy are worked out when it starts, from
  those two; in an opt target, when the study is made.
- The **solver settings** (passes, `delta_f`, mesh) are the MiniStudy's and
  nowhere else. A field that neither the template nor the study sets
  takes QDO's own `MiniStudy` default.
- **Parameter targets** are the values to reach (`resonator_1_freq` is
  6.2 GHz). **Opt targets** say which design variable is changed to reach
  one of them, and how close counts as on target.
- The completed folder holds every value it ran with (`resolved/`), and
  the files as they were queued (`inputs/`).

### Template inputs

**Template + input = study.** A template names its blank after what it is
on the chip and lists the values it takes:

```yaml
inputs: {branch: [R1, R2]}        # {branch} in the template is R1, then R2
```

| Template | Input | Study |
| --- | --- | --- |
| `frequency.yaml` | `R1` | `R1.frequency` |
| `frequency.yaml` | `R2` | `R2.frequency` |

That is all most projects need (`demo/chip_qdo` has no more). The optional `template_inputs.yaml` adds:

- **What an input is**, in words, and its name where the templates list
  numbers. Here they list `[1, 2]`, as the components are called
  `resonator_1`, and the file makes those `Q1` and `Q2`:

  ```yaml
  Q1: Qubit 1, resonator 1, charge line 1
  Q2: Qubit 2, resonator 2, charge line 2
  ```

- **The values of a template with several blanks**, such as the coupler
  between two qubits: `C12: {label: The coupler, values: {a: 1, b: 2}}`
  fills in `{a}` and `{b}`.

A template that lists no values fits every input that sets its blanks:
`{n}` is the number in its name and `{subject}` the name. One without
`{blanks}` needs no input.

In the GUI, **Template inputs** (Edit) lists them all with the templates
each fits, and is where to say what they are. A template the design has no
components for is struck through there (with the project's `design()`
hook). Making a study from a template asks for its inputs by their keys
(`branch`, or `a` and `b`); values that do not fit are greyed out, with why.
Where the template does not list them, another can be written: it is
checked against the design and added to `template_inputs.yaml` with the
study. A queued study keeps the values it was made with; a name that
studies still waiting need cannot be removed.

A project may have them in its adapter instead (`subjects`); the GUI then
only shows them.

### MiniStudy templates: `ministudies/*.yaml`

A template is a `MiniStudy` written as its constructor call, and the
values its blanks take:

```yaml
inputs: {branch: [1, 2]}
class: qdesignoptimizer.design_analysis_types:MiniStudy
args:
  qiskit_component_names: ["name_resonator_{branch}_", "name_tee_{branch}_"]
  modes: ["resonator_{branch}"]
  run_capacitance_studies_only: true
  nbr_passes: 7
  capacitance_matrix_studies:
  - class: qdesignoptimizer.sim_capacitance_matrix:ResonatorDecayIntoWaveguideStudy
    args:
      mode: "resonator_{branch}"
      mode_freq_GHz: "=p['resonator_{branch}_freq'] / 1e9"
      ...
```

- `{branch}` makes a study for each of its values
  (`Q1.resonator_kappa`, `Q2.resonator_kappa`).
- `inputs` lists the values each blank takes, like a Python `Literal`:
  only those make a study, and the GUI offers only them. `{branch}` is the
  same in the opt targets, so use one name for it in the project.
- In the GUI, click the template to see all of it with `{branch}` in the
  names: its MiniStudy, the opt targets its studies take, and the
  parameter targets and design variables they use. **Edit** there changes
  the MiniStudy, the `inputs` and the opt targets; **Save template** asks
  before it changes a target of the project, and can make a local copy
  in the template instead. It first checks the studies as **Validate**
  would, and refuses an edit that would stop one.
- The conductors a capacitance study names (`resonator_name`,
  `waveguide_name`, ...) are checked against the drawn design: each piece
  of metal is `<piece>_<component>` (`prime_cpw_tee_1`), and pieces that
  touch are one conductor, which any of their names stands for. Once the
  design is built (after a first **Validate**), they are picked from a
  list.
- A string starting with `=` is an expression of `p` (the parameter
  targets) and `v` (the design variables). In a MiniStudy it stays in
  the queued file and is evaluated when the study starts, with the
  values the study runs with, so a target changed while it waits is the
  one used. The completed folder holds the value; `inputs/` the
  expression. Type a number over it to fix the value instead.
- A file without placeholders named `<input>_<rest>.yaml` is the one
  study `<input>.<rest>`, when another template or
  `template_inputs.yaml` gives that input: `Q1_qubit_resonator.yaml` is
  `Q1.qubit_resonator`. It is written out in full because its
  `jj_setup` is keyed by the junction's name, and keys are not filled in.
- The solver settings (`nbr_passes`, `delta_f`) are set here and nowhere
  else.

### Opt targets: `opt_targets/*.yaml`

The project's targets, not a study's. Each has a `name`, unique in the
project, and either calls a QDO helper or spells the target out:

```yaml
- name: "Q{branch}_resonator_freq"
  helper: qdesignoptimizer.utils.optimization_targets:get_opt_target_res_freq_via_length
  args: {resonator: "resonator_{branch}"}
  tolerance: {abs: 10.0e+6}    # Hz; or a number: relative
- name: "Q{branch}_charge_line_t1"
  target_param_type: charge_line_limited_t1
  involved_modes: ["qubit_{branch}"]
  design_var: "design_var_cl_pos_x_qubit_{branch}"
  prop_to: "-v['design_var_cl_pos_x_qubit_{branch}'] ** 3"
  tolerance: 0.2
```

A queued study takes **every target whose modes are all modes of its
MiniStudy** (a `capacitance` target, whose conductors belong to the
components of one of its chained capacitance studies), and switches on
those whose parameter it measures, in the kind of simulation the target
is tuned in: `kappa`, `charge_line_limited_t1` and `capacitance` in a
capacitance study, the rest in an eigenmode solve, unless the target says
`simulation:`. The eigenmode solve measures each mode's frequency and
linewidth and the nonlinearities; a chained decay study measures one
parameter, of its type, for its mode. The others are written into the
study with `active: false`. Of two that tune the same design variable
the first is switched on; a study with both switched on by hand is
refused before anything runs. That is why
`opt_targets/qubit_resonator.yaml` has the resonator linewidth twice:
`Q1_resonator_kappa` is tuned in `Q1.resonator_kappa` (capacitance),
`Q1_resonator_kappa_eigenmode` (`simulation: eigenmode`) in
`Q1.qubit_resonator`, from the feedline ports. A MiniStudy that does
both takes the linewidth from its capacitance study, as QDO does.
`Q1.qubit_resonator_scattering` adds a driven-modal sweep of S21 after
the eigenmode solve and takes the linewidth from a resonator fit to it;
the study keeps the curve with the fit over it in `scattering/1/`, and the
full report shows it beside the eigenmode's linewidth. The eigenmode's
own numbers stay in the results as `resonator_1_eigenmode_kappa` and
`resonator_1_eigenmode_freq`, next to the fit's `resonator_1_kappa`.

A template can have **opt targets of its own** (local), for its studies
alone: an `opt_targets:` list of the same entries in its file in
`ministudies/`. One with the name of a project's target is used in its
place (with `active: false`, neither is); of two for the same parameter,
the template's own is the one switched on. The template's page marks
both.

`tolerance` decides whether the study is **on target**. With `save: true`
(write back: *when on target*) it writes its design variables back only
then, and else counts as failed; `save: always` writes them back off
target too, for a coarse study that a later one goes on from. The
`on_target` check asks the same of a study that writes nothing back. A
target without a tolerance is judged by its parameter's tolerance in `PARAM_SPECS`
(`parameter_targets.py`, next to `PARAM_TARGETS`, read by the adapter's
`parameter_specs` hook): the specification beside the value, with the
parameter's unit where its kind does not fix it. Here it repeats the
targets' own tolerances, which win.

### Study sequences: `study_sequences/*.yaml`

```yaml
name: Tune qubit 1 and its resonator
defaults: {settings: {iterations: 3}, checks: [on_target], save: true}
studies:
- study: Q1.resonator_kappa
- study: Q1.qubit_charge_line
- {study: Q1.qubit_resonator, settings: {iterations: 8}}
```

A file may name a campaign (`campaign: tuneup_chip`) to queue its
studies there; `sequence <key> --campaign <key>` does the same for any
study sequence.

### Campaigns: `campaigns/<name>/`

A campaign is a folder that answers one question, with a `README.md`
as its lab log: the question, what was run (under which study ids) and
the conclusion. A campaign inside another is a sub-campaign; it is just
a campaign, nested:

```
coupled_transmon_chip/campaigns/
  tuneup_chip/
    README.md
    design_variables.json      its own copy of the store
    q1_readout/                a sub-campaign
      README.md                no store of its own: tuneup_chip's
```

- **Names**: lower-case words joined by `_`, no dates (the README and the
  studies have those). The key is the path: `tuneup_chip/q1_readout`.
- **Studies**: `add <study> --campaign tuneup_chip/q1_readout` (or
  `campaign:` in a study sequence file) queues a study in it.
  `job.yaml` says `campaign: tuneup_chip/q1_readout`; the id and the
  folder under `out/` stay as they are, so Ansys paths stay short.
- **Store**: a campaign's studies read and write the nearest
  `design_variables.json` from their campaign up, the project's when
  none on the way has one. `campaign new` gives a new campaign a copy
  of the store it would otherwise use (`--shared` skips the copy), so
  it changes nothing outside itself until you `campaign promote` its
  values one level up. Promote writes only what the campaign itself
  changed since it was made (or last promoted; its `.promoted.json`
  keeps that starting point), so a value its parent changed meanwhile
  is not overwritten; `campaign promote <key> <name> ...` writes those
  names regardless. The write is recorded in that store's
  `design_variables.meta.json` as `promoted_from`.
- **Parameter targets**: a campaign can set targets of its own, for a
  question such as *what if the readout sat at 6.5 GHz?*
  `campaign target <key> NAME=NUMBER --why "..."` writes them to the
  campaign's `parameter_targets.yaml` (only the ones it changes, as
  plain numbers in the project's unit) and records who and why in
  `parameter_targets.meta.json`. Its studies run against the project's
  targets with the campaign's on top, a sub-campaign's on top of its
  parent's; a study's own still wins. `NAME=` takes one out again, and
  `campaign target <key>` lists them. They are read when a study
  starts, and are never promoted: the project's targets are its code
  (`parameter_targets.py`), so a campaign's conclusion is copied there
  by hand.

```bash
python -m qdesignoptimizer.orchestrator tutorials/example_simulation_orchestrator/coupled_transmon_chip campaign new tuneup_chip --question "Can every mode reach its target?"
```

```bash
python -m qdesignoptimizer.orchestrator tutorials/example_simulation_orchestrator/coupled_transmon_chip campaign new tuneup_chip/q1_readout --shared
```

```bash
python -m qdesignoptimizer.orchestrator tutorials/example_simulation_orchestrator/coupled_transmon_chip sequence tune_Q1 --campaign tuneup_chip/q1_readout
```

```bash
python -m qdesignoptimizer.orchestrator tutorials/example_simulation_orchestrator/coupled_transmon_chip campaign target tuneup_chip resonator_1_freq=6.5e9 --why "what if the readout sat at 6.5 GHz"
```

```bash
python -m qdesignoptimizer.orchestrator tutorials/example_simulation_orchestrator/coupled_transmon_chip campaign list
```

```bash
python -m qdesignoptimizer.orchestrator tutorials/example_simulation_orchestrator/coupled_transmon_chip campaign promote tuneup_chip
```

The demo walks through it without Ansys: *Campaigns* in
`demo/README.md` (in the online docs: *Orchestrator demo*).

### Running it

Check the templates (no Ansys; builds the chip to check the component
names):

```bash
python -m qdesignoptimizer.orchestrator tutorials/example_simulation_orchestrator/coupled_transmon_chip check-templates
```

Queue the study sequence and look at what it made, under
`coupled_transmon_chip/out/queue/`:

```bash
python -m qdesignoptimizer.orchestrator tutorials/example_simulation_orchestrator/coupled_transmon_chip sequence tune_Q1
```

```bash
python -m qdesignoptimizer.orchestrator tutorials/example_simulation_orchestrator/coupled_transmon_chip list
```

Run the queue (Ansys), or do all of it in the GUI:

```bash
python -m qdesignoptimizer.orchestrator tutorials/example_simulation_orchestrator/coupled_transmon_chip run --yes
```

```bash
python -m qdesignoptimizer.orchestrator.app tutorials/example_simulation_orchestrator/coupled_transmon_chip
```

Once the package is installed, `qdo-orchestrator` and `qdo-orchestrator-gui` are the same
two commands (`qdo-orchestrator <project> list`, `qdo-orchestrator-gui <project>`).

A completed study is in `out/completed/<id>_<start time>/`: the files it
ran from (`inputs/` as queued, `resolved/` as run), the project's code it
ran with (`code/`), `result.json`,
`study.log`, `convergence.png` (only for a study with targets), a picture
of what it simulated, and QDO's own files: `<chip>_<time>.npy` (every
iteration's results, as `DesignAnalysis` saves them) and
`<chip>_<time>_design_variables.json` (the design variables after the last
iteration, every one the design has -- more than the study's own
`design_variables.json`, which holds those the study was given).
`result.json`'s outputs carry `units`, `about` (what each frequency and
kappa name is), `solves` and `unconverged` (how each solve of the last
iteration converged), and `iterations_note` when fewer iterations ran than
asked: a simulation-only study runs one, since nothing changes between
iterations.
`resolved/` is what the study ran with: it is copied before the solve,
which may write into the top-level files, and keeps `r.json` (what the
study read of other studies' results).

### What a study simulates

Open a queued study in the GUI:

- **Pre-render** draws each simulation as it is saved: only
  its components, with the airbridges the solver adds.
- The **MiniStudy** tab edits one study at a time. **Study:** at the top
  picks the MiniStudy (its HFSS eigenmode model) or one of its chained
  capacitance studies; below are that study's own settings. Each study
  picks its components and pins by clicking, from every component of
  the built chip:
  - Tick the components the study includes. A filter box narrows the
    list by name or class as you type.
  - Set each loose pin to **short**, **open** or **port**. Short is the
    default: qiskit-metal runs the trace into ground. Open cuts an
    endcap. Port is a lumped port, 50 Ohm unless you change it, and HFSS
    only. A pin joined to another included component is a connection
    inside the model, so it has no choice.
  - A pin joined to a component the study leaves out is a **cut**: the
    chip goes on there. In the HFSS model a cut must be short or a port,
    because an open end where the chip has a line moves the modes. The
    picker warns about an open cut, and the study check refuses one. If
    you mean it, list it in the file under
    `extra: {deliberate_open_cuts: [[component, pin]]}`. A capacitance
    study opens cuts on purpose: a grounded conductor would merge with
    ground. It is checked the other way round: a pin that sits on a
    conductor the study names (`resonator_name`, `waveguide_name`, ...)
    and is neither open nor joined to another of its components shorts
    that conductor to ground, so it is not in the capacitance matrix.
    The study check refuses it and names the pin to add to `open_pins`.
  - **Draw this study** shows the choice before it is saved, in two
    pictures. The first is the study's components over the rest of the
    chip in grey, with every pin marked. The second is the whole chip,
    with every component named.
  - The clicks fill in the study's `qiskit_component_names`, `open_pins`
    and `port_list` (shown as text in a fold under the picker), and
    **Save MiniStudy** saves them with the rest of the file.

Before the first Ansys run:

- `Q1.resonator_kappa` (capacitance) has been run in Ansys 2022 R2
  from this folder; on a new machine run that cheap study first.
- One Ansys at a time: the runner takes a lock in your user folder, so
  two runners of yours never solve at once; a notebook driving Ansys, or
  another user's runner, is not stopped by it.
- A `mode_identity` check (`checks: [mode_identity]`) asks that each
  solved mode is the one it is named. It is read off the study's own
  results: it fails when a junction participates more in another mode
  than its own in any iteration (qubit and resonator mixed up, so their
  frequencies, linewidths and nonlinearities are too), and passes when
  every junction participates most in its own mode, or QDO told the
  modes apart by their fields. A capacitance study, which solves no
  modes, fails it: there is nothing to check. A project whose `solve`
  checks the modes itself can say so with a `modes_checked` hook.
- Ansys refuses a project path longer than 259 characters; queueing
  warns when a study's folder gets close. Keep the repository near the
  root of a drive.

### Reports

**Report ...** under Completed (or `report` on the command line) makes
a report of chosen completed studies; by default the latest of each
study (a requeued copy counts as the same study; a study that failed or
was cut off is left out once the same template's study has ended done
since), and you can tick any others to compare (`--all`, or its id, on
the command line). It lists the latest 100; **Show all** lists the rest.

Both reports start with the design: what it is for (the first heading
and paragraph of the project's `README.md`), its picture, its design
variables, where each mode's frequency sits, the table of its qubits and
its loops. Then come the studies:

- **brief**: none of their own for a study that set a value -- the
  design variables table's *Set by loop/study* names it, and the loop
  table the rounds of a loop -- and a line for each study that wrote
  nothing back (measured only, or not on target) with what it found.
  *Set by loop/study* has the latest write of each value only (an
  earlier study whose value was replaced is in the full report), and
  after it *last checked by*: the latest study since that ran with
  the value as it stands, measured what it was tuned for and wrote
  nothing over it, with whether that was within the tolerance;
- **full**: each design value's *Set by loop/study* links to the study that decided
  it, further down with its settings, targets, iterations and pictures;
  that study is added to the report when it was not chosen. A value a
  loop set links to the loop's section. The studies start with the
  **study flow**, a diagram of them in the order they ran. Each box gives the simulation a study ran (HFSS
  eigenmode, Q3D capacitance), its passes and iterations, and each
  parameter it estimated with the design variable it tuned, how far it
  ended from its target and whether it was written back. An arrow from
  one study to a later one carries the design variables the later one
  started from as the earlier one wrote them back, so the diagram shows
  how each study builds on the ones before it. A study that
  was run again later, and that no study shown started from (a failed
  attempt, values overwritten before anyone used them), is left out and named below the diagram. It is drawn from what the
  studies recorded only (the values each started from, what each wrote
  back), so the same studies always give the same diagram: as a picture
  (`study_flow.png`) and as a Mermaid diagram, which GitHub, VS Code and
  Notion draw. Then, per study, what it was (campaign, sequence, settings,
  who queued it and why), every target per iteration, its design
  variables from first to final, its checks, and its pictures:
  - the model as Ansys drew it in the last iteration: the HFSS
    eigenmode model and each Q3D capacitance study, seen from above (exported at a fixed
    1600 × 1000 pixels: AEDT 2022 R2 run from a script crashes on the
    default "window size" export, and takes the solve with it);
  - a close-up of each Josephson junction in the final layout, a GDS
    file of the design as it ran last (qiskit-metal's GDS renderer, with
    the design's own GDS options). Without a junction cell for the
    renderer to put in (its `path_filename` option), the close-up shows
    the pads with a dashed line where the junction goes, and says so;
- **a table for Notion**: one row per qubit, with its kind, its simulated
  frequency, tuning range, anharmonicity, readout resonator, linewidth and
  dispersive shift, and its designed Lj and Ej. Copy it as Markdown (Notion makes a
  table of it) or tab-separated (a spreadsheet, a Notion database).

A mode's kind and the range it can be tuned over come from the project's
optional `modes.yaml`, beside `design_variables.json`
(`tunable_coupler_chip` has one):

```yaml
coupler_1to2:
  kind: squid          # transmon, squid, ats, linc, resonator or cavity
  asymmetry: 0         # squid: |Ej1 - Ej2| / (Ej1 + Ej2)
qubit_1:
  range: [3.9, 4.4]    # GHz, any kind
```

The table's last columns are for fabrication. Give each junction as it
was made, as Ej (`12.5 GHz`), its normal resistance Rn (`8.1 kOhm`,
converted by Ambegaokar-Baratoff with a gap of 206 µeV and the
resistance taken 1.27 times as large cold as measured at room
temperature: `Ej / h = Δ / (8 e Rn · 1.27)`; for another process add
`gap_ueV: <µeV>` and `resistance_ratio: <number>` as lines of
`fabrication.yaml`, the ratio 1 for a resistance measured cold) or Lj
(`14 nH`). A note under the table states the formula and the values
used. The table then estimates each qubit's
frequency with that junction, rescaling the simulated one:
`f01' = (f01 + α) · sqrt(Ej' / Ej) − α`. What you give is kept in the
project's `fabrication.yaml`, so every report after uses it:

    python -m qdesignoptimizer.orchestrator <project> report --fab qubit_1=8.1kOhm --show table

Every report is also written to `out/reports/<when>/`: `report_brief.md`
and `report.md`, each also as a PDF, the pictures of the design and the
study flow, `table.md` and `table.tsv`, with the studies' pictures copied to
its `pictures/` folder, so you can move or send the folder as a whole. The
PDFs are printed by Edge, Chrome or Chromium; without one there are none.
`QDO_PDF_BROWSER` names the browser to use (`none`: no PDFs).

A study keeps what the pictures are made of in its folder under
`out/completed/`, one folder for each simulation of its MiniStudy. The
capacitance and scattering studies are numbered as the MiniStudy lists
them (`capacitance_matrix_studies`, `scattering_parameters_studies`,
from 1), and `n` is the iteration:

    eigenmode/
        study.yaml, preview.png, notes.txt
        model_<n>.png
        <mode>_field_<n>.png
        passes_<n>.svg, passes_<n>.json
        results_<n>.csv, chi_MHz_<n>.csv, participation_<n>.csv
    capacitance/1/
        study.yaml, preview.png, notes.txt
        model_<n>.png
        passes_<n>.svg, passes_<n>.json
        matrix_fF_<n>.csv, result_<n>.json
    capacitance/2/ ...
    scattering/1/
        study.yaml, preview.png, notes.txt
        model_<n>.png, result_<n>.json
        S_<mode>_<n>.png, S_<mode>_<n>.csv, S_<mode>_<n>_fit.json
        passes_<n>.svg, passes_<n>.json
    scattering/2/ ...
    layout/
        final.gds, jj_<component>.png

- `study.yaml`: which simulation the folder is: its kind, its number in
  the MiniStudy, its class and its settings as the study began
  (components, ports, passes, limits; a setting that is an object, such
  as `surface_properties`, as its class and its own settings). Results
  are not settings: they are in the iteration's files. It is written
  once; when a later `DesignAnalysis` in the same folder runs the
  simulation with other settings, `notes.txt` says from which iteration
  and what differs. A simulation the MiniStudy lists but does not run (a
  scattering study without the eigenmode solve, the eigenmode solve
  with `run_capacitance_studies_only`) still gets its folder, with
  `runs: false` and `why_not`. The eigenmode solve's lists its chained
  studies by their folders (`chained`), their settings only there.
- `preview.png`: the simulation as the solve was about to draw it, its
  components and the bridges its solver puts in, once, with the design
  variables the study started with; the caption in `preview.txt`.
- `notes.txt`: `iteration <n>: started` and `iteration <n>: done` for
  each simulation of each iteration; `iteration <n>: abandoned, not in
  the results (<error>)` in each simulation an iteration started before
  it failed, even one it finished (its files are kept; a retry numbers
  its own anew). Started with neither: the run was cut off. A line
  for each file of an iteration that was not saved or is not made (no
  EPR without junctions, a skipped scattering study), so a missing file
  is not taken for one never meant to be there; `study.log` says more.
- `model_<n>.png`: the model as Ansys drew it in iteration `n` (for a
  scattering study the driven-modal model, ports and wire bonds), saved
  right after it is drawn and before it is solved. Ansys's image export
  fails now and then; then that picture is missing and the study goes on.
- `<mode>_field_<n>.png`: each simulated mode's electric field, |E| on
  the chip's surface, after the eigenmode solve. The report shows those
  of the last iteration next to the model.
- `passes_<n>.svg`: how the solve converged, pass by pass: the change
  between adaptive passes against the setup's limit (`delta_f`,
  `percent_error`; for a scattering study the change of the S
  parameters, not in percent), the mesh size and, for an eigenmode
  solve, each mode's frequency. The title says whether the solve
  converged or ran out of passes. The numbers are in `passes_<n>.json`.
  A small SVG; the report shows the last iteration's after each model
  and S curve.
- `results_<n>.csv`: each mode's frequency, quality factor and kappa
  from the eigenmode solve, by name (`mode`); `chi_MHz_<n>.csv` and
  `participation_<n>.csv` (one column per junction) from the EPR
  analysis, and with surface properties `surface_participation_<n>.csv`,
  the modes by name.
- `matrix_fF_<n>.csv`: the capacitance matrix, and `result_<n>.json`
  what the study worked out from it, each with its unit in its name
  (`kappa_Hz`, `t1_limit_due_to_decay_into_charge_line_s`; `{}` for a
  plain capacitance study).
- Scattering `result_<n>.json`: the sweep (its centre, the eigenmode
  frequency of that iteration) and QDO's fit: the kappa the iteration
  used, or why there is none.
- `S_<mode>_<n>.png`, `.csv` and `_fit.json`: the S curve with a
  resonator fit drawn over it, its numbers, and the drawn fit's. The
  fit is QDO's own (`fit_resonance`), made again to draw the curve, as
  QDO keeps only the numbers; `kappa_used_Hz` is the kappa the iteration
  used. Mode names in file names keep letters, digits, `-` and `_`;
  anything else becomes `_`.
- `layout/final.gds` and `layout/jj_<component>.png`: the final layout
  and the junction close-ups, made when the study ends. Where that
  failed they are made when the study is first reported on, from the
  design variables of its last iteration. The Ansys pictures can't be
  made after the fact.

`n` never repeats within a study: when a project builds a new
`DesignAnalysis` for the same study (after Ansys dropped), or calls an
iteration again after it failed, its files are numbered past those
already there, not over them. `iterations.json` gives each iteration's
`n` as `output_iteration`, and `convergence.json` as
`output_iterations`; both cover every `DesignAnalysis` of the study.
A `solve` that runs another MiniStudy as well (a partitioned
optimization) keeps that one's folders in `ministudy_<k>/`, so two
MiniStudies never share `eigenmode/` or `capacitance/1/`.

QDO's `DesignAnalysis` saves these folders when given one,
`output_folder=...`. The orchestrator gives it the study's folder, so a
project's `solve` needs no change.

### Working next to an agent

The GUI and the command line work on the same files, so you can watch
and steer in the GUI while an agent (Claude) adds studies, reorders the
queue and edits studies from a terminal. The GUI shows what it does
within a poll (2 s); a runner already going picks up new studies before
its next one.

The steps an agent should follow ship with the package: `python -m
qdesignoptimizer.orchestrator guide` prints them. A chip project's own
`CLAUDE.md` points to it and adds that project's rules; this tutorial's
`CLAUDE.md`, beside this file, is an example to copy.

- Add: `add <study>` (with `--hold`: on hold) or `sequence <name>`, at
  the end of the queue. `--by claude` (or `QDO_ORCHESTRATOR_AGENT=claude`) and
  `--why "..."` say who queued it and why: the GUI tags the study
  "by claude", with the reason on hover and in the editor.
- Reorder: `move <id> --first`, `--last`, `--to 3`, `--before <id>`,
  `--after <id>`. Every order write, from the GUI or the command line,
  is made under one machine-wide lock, so two moves never undo each
  other.
- Edit: `write <id> <file> --by claude` replaces one file of a queued or
  held study, read from `--from <path>` or standard input, and says
  whether the study can still run. While it writes, and while you are in
  Edit mode on that study in the GUI, the study holds a lease
  (`.editing.json` in its folder, renewed every poll, given back on
  Done, and gone two and a half minutes after a tab is closed without
  it: a browser lets a tab in the background poll only about once a
  minute): the other side is refused, and the GUI tags the study
  "being edited by claude". Each browser tab and each command holds its
  own lease, so a second tab, or a second agent with the same name, is
  kept out too. Park, Remove and queueing a held study wait for someone
  else's edit as well. A GUI save also checks that nothing changed the
  study since you pressed Edit, and refuses if something did.
- **What a study waits for.** A study that uses what another one writes
  back lists it: `needs: [<id>, ...]` in its `job.yaml` (**waits for** in
  the GUI, a list to pick from, in the study settings and beside Add to
  queue; `add <study> --needs <id>` on the command line). It can wait for
  a study or for a loop, which then has to end on target, and a whole
  sequence or loop can be made to wait when it is added. The
  runner starts the first study that may start; one that waits for a
  study that has not run successfully (a requeued copy, `<id>_r2`, counts)
  is passed over. A study queued again, or on hold, is waited for even if
  it succeeded before: what waits for it runs on its new result, not the
  old one. A study passed over stays where it is, and
  the studies after it move up. With nothing at all left that may
  start, the runner finishes and says which study waits for what (one
  on hold, or failed). The queue tags such a study "waits for ...".
- **A study being edited pauses the queue.** When the runner reaches a
  study someone is editing (open in the GUI's editor, being written
  from the command line, or a loop's study open in Edit for next
  rounds), it waits there: neither that study nor the ones after it
  start until the edit is done (Done editing, or the write ends). The
  studies before it run as usual.
- A study sequence fills `needs` in itself: each study waits for the
  earlier ones of its sequence that write back. An entry can say
  otherwise by number: `needs: [1]`, or `needs: []` for none.
- **When the code changes.** The project names its code
  (`code_files()` in `orchestrator.py`; by default the `.py` files among
  `design_files()` and `orchestrator.py` itself); the files these import are
  found, but a data file the design reads (a GDS, a table) must be named
  there. Before each study the runner reloads it if it changed, and every
  study records the version it used (`code` in `result.json`); the GUI
  reloads too, and clears pre-renders drawn with the old code. A study on its own just runs on
  the new code. A study sequence that ran in part on the old code waits
  -- the rest of the queue moves up -- until you choose, in the GUI
  (its studies are tagged "code changed: continue or restart?") or with
  `decide s007 continue|restart`: continue it on the new code, or
  restart it: the whole sequence is queued again as a new sequence
  (`s008`, same name, each study noting `restarted_from: s007`) and the
  rest of the old one goes on hold; its results stay.
- **The code each study ran with is kept** in its own folder, in `code/`:
  the project's files as they lie in the project, and in `code/imported/`
  those from elsewhere, as they are imported (`from coupler.pads import ...` is
  `imported/coupler/pads.py`). Only a file over 5 MB (a large GDS) is kept once
  for all studies, in `out/code/large/`. `out/code/changes.md` is a table
  of every change, newest first: file, row, before and after, with the git
  commits. `result.json` has the versions of
  QDesignOptimizer and qiskit-metal (with the git commit, and the changes
  not committed, of one used from a git folder). A completed study shows
  what changed in the code since, line by line (or `code <study>`). A
  study in a report and a design variable say "design code changed since"
  when the chip they come from was drawn by other code than today's. The
  `.py` files `design_files()` names, what they import, and the data files
  `code_files()` names count for that (all of the code in a project without
  `design_files()`); an edit of comments alone does not. Nothing is run
  again by itself: a study that writes back (`save`) and tunes the value
  again, or finds it on target as it is, takes the mark away.
- Wait: `wait <id> ...` returns once each has run and prints its
  status, folder, outputs and what it wrote back (exit 0 done, 1 failed
  or on hold, 2 unknown, 3 `--timeout`). An agent runs it in the
  background and is told when it exits.
- Read the results in `out/completed/<id>_<start>/` and the store's
  `design_variables.meta.json`.

With several projects open in the GUI, give the agent the same set
(`<project> -p <other> ...`), so its studies join the shared order.
Connecting another project keeps that order: the new project's studies
come after it.

## Sweeps, analyses and results of other studies

Beyond one study tuning its targets, a study can

- be a **sweep**: `settings: {sweep: {<variable>: [...]}}` solves it at
  each value (lists stepped together, each value with its unit), one
  point per `point_NN/` folder, nothing written back;
- have an **analysis**: a function that turns its results (its
  iterations, or a sweep's points) into named outputs with units, judged
  against the parameter target of the same name with its tolerance --
  `qdesignoptimizer.orchestrator.analyses:anticrossing` fits the coupling g
  and the crossing of two modes swept through each other. Pick it under
  *analysis* in the study settings, with a field for each thing it asks
  for. **Reanalyse** on the completed study runs its analysis again on the
  saved results, without solving in Ansys. Its status stays what it was:
  what waits for a failed study still waits, until it is queued again
  (a sweep then reuses the points it has solved);
- **read another study's results** in its parameter targets and sweep
  lists, `r['<study>']['<output>']`, with units tracked: a goal set
  relative to what was measured, e.g. a capacitance
  `"=r['q3d']['C'] * p['g'] / r['sweep']['g']"`.

A study sequence can also be a **loop** (`repeat:` instead of
`studies:`): its studies run again, round after round, until an output
is within its target's tolerance; between rounds a step (`set:`, each
value clamped to a range) moves the design. A loop is one entry in the
queue: it runs its rounds in its place, its chain shown on its row
(`round 2: sweep ✓ → q3d ● → correct → step`, each study's settings on
hover and in a table under it; each study editable for the next
rounds, files included, from the loop's view), its studies listed under it,
with its buttons (Stop after this round, Resume, One more round, Apply
step) and a view with its rounds, a plot and Edit; once it ends it is
one entry in Completed, and it has its own section in the report; it is made in the study
sequence editor (Repeat as a loop) or as a file, and listed with
`loop`. Two loop files to start from:

- `demo/chip_qdo/study_sequences/tune_R1_kappa_loop.yaml`: no Ansys
  (the dummy solver); kappa from 0.5 MHz to within 1% of 0.6 MHz in
  three rounds.
- `coupled_transmon_chip/study_sequences/tune_Q1_kappa_loop.yaml`: Q1's
  readout kappa in Q3D, a few minutes a round. Started off target
  (`campaign set design_var_coupl_length_resonator_1_tee=600um --why
  "..."`), it measures 0.28 MHz and steps to about 1140 um.

```bash
python -m qdesignoptimizer.orchestrator tutorials/example_simulation_orchestrator/coupled_transmon_chip sequence tune_Q1_kappa_loop --why "try a loop"
```

```bash
python -m qdesignoptimizer.orchestrator tutorials/example_simulation_orchestrator/coupled_transmon_chip loop L01
```

Each parameter target can have a tolerance and a unit beside its value
(`PARAM_SPECS` in `parameter_targets.py`). **Design variables** in the
GUI shows the project's values, which study or person set each, and sets
one by hand with the reason (`campaign set NAME=VALUE --why` on the
command line).

Only on the command line: `reanalyse --analysis <file>` (with other
arguments than the study had), `add --values a.json b.json` (one study per
file of values), `run --keep` (the runner stays on when the queue is
empty and takes what is queued later, so Start need not be pressed again)
and `run --notify` (a Windows notification for each failed study and when
it finishes), `check-templates`, `wait`, `prune` and `export`. A study's settings may also set
`timeout_hours`: past it the study is cut off and counts as failed. The details, for people
and agents alike: `python -m qdesignoptimizer.orchestrator guide`.

### A loop, line by line

`coupled_transmon_chip/study_sequences/tune_Q1_kappa_loop.yaml` measures
a readout linewidth and steps the coupling length until it is on target:

```yaml
version: 1
name: Tune Q1's readout linewidth
repeat:                         # repeat: makes the file a loop
  studies:                      # one round: the studies run each time
  - name: kappa                 # the name other lines use for this entry
    study: Q1.resonator_kappa
    simulation_only: true       # measure only: the loop does the stepping
    settings: {iterations: 1}
    checks: []
    analysis:                   # turns the result into a named output
      function: qdesignoptimizer.orchestrator.analyses:last
      args: {parameters: {resonator_1_kappa: MHz}}
  until: {after: kappa, output: resonator_1_kappa}
  set:
    design_var_coupl_length_resonator_1_tee:
      value: "=v['design_var_coupl_length_resonator_1_tee'] * (p['resonator_1_kappa'] / r['kappa']['resonator_1_kappa']) ** 0.5"
      range: [300um, 1200um]
  max_rounds: 3
```

- **`until`** ends the loop: after the entry `kappa` has run, its output
  `resonator_1_kappa` is compared with the parameter target of the same
  name. The loop is on target when it is within that target's tolerance,
  so the target needs one (`PARAM_SPECS`).
- **`set`** is the step taken when it is not: each design variable gets
  the value of its formula, kept within `range`, and is written to the
  store. Here kappa grows about as the coupling length squared, so the
  length is scaled by the square root of target over measured:
  `p[...]` is the target, `r['kappa'][...]` what the entry `kappa` just
  measured, `v[...]` the value it was measured with.
- **`max_rounds`** stops a loop that does not get there. The last round
  does not take its step (add `step_after_last_round: true` if it should).
- A round may hold several studies; an entry reads an earlier one's
  outputs with `r['<name>']` and waits for it with `needs: [<name>]`.
- A round that cannot read `r[...]` yet (round 1 of a sweep whose window
  is centred on the last fit) gets its own values under `first:`; a step
  to take once on target goes under `finally:`.

Queue it with `sequence tune_Q1_kappa_loop`, check it first with `check`,
and follow it with `loop L01` or in the GUI. The agent guide's "Loops"
has every key and what each button does.

### Your own analysis

An analysis is a Python function that turns a study's records into named
outputs. Write one when the two that ship (`last`: the final value of a
parameter; `anticrossing`: the coupling g from a sweep) do not give the
number you want. This one gives the qubit-resonator detuning:

```python
# <project>/my_analyses.py
def detuning(records: list, qubit: str, resonator: str) -> dict:
    """The resonator's frequency minus the qubit's, at the last iteration."""
    if not records:
        return {"ok": False, "message": "no iteration finished"}
    measured = records[-1].get("parameters") or {}
    missing = [m for m in (qubit, resonator) if f"{m}_freq" not in measured]
    if missing:
        return {"ok": False, "message": f"no frequency measured for {missing}"}
    value = measured[f"{resonator}_freq"] - measured[f"{qubit}_freq"]
    return {"outputs": {"detuning": {"value": value, "unit": "Hz"}}}


# What the GUI's form shows for each argument.
detuning.ARGS = {
    "qubit": {"about": "the qubit's mode", "kind": "text", "example": "qubit_1"},
    "resonator": {"about": "its readout's mode", "kind": "text", "example": "resonator_1"},
}


def detuning_outputs(args: dict, units: dict) -> dict:
    """The outputs detuning gives, declared before it runs."""
    return {"detuning": {"unit": "MHz", "error": False}}
```

- **The function** gets `records`: one per iteration, or one per point
  of a sweep. Each has the measured `parameters` (frequencies in Hz), the
  `design_variables` it ran with and, for a sweep point, the swept
  `values`. The other arguments are the study's `args`.
- **It returns** `{"outputs": {<name>: {"value", "unit"}}}`, with an
  `"error"` beside the value if it has one. `{"ok": False, "message":
  ...}` fails the study with that message.
- **`<function>_outputs`** beside it declares the outputs and their
  units before the study runs. What the function returns is converted to
  them (here Hz to MHz); an output that is not declared, or a declared
  one that is missing, fails the study.
- **An output named like a parameter target** is judged against it, with
  its tolerance, and a loop's `until` can use it.

Make it usable in two steps: the module must be importable where the
adapter runs (the tutorial's adapters put the project folder on
`sys.path`), and the project object in `simulations/orchestrator.py`
names it, `code_modules = ("my_analyses",)`. Then a study or a sequence
entry uses it:

```yaml
analysis:
  function: my_analyses:detuning
  args: {qubit: qubit_1, resonator: resonator_1}
```

**Reanalyse** on a completed study runs it again on the saved records
without solving, which is the quick way to try a new analysis.

## Make a project for your own chip

A project is a folder beside your design code. Copy
`coupled_transmon_chip/` and change it in this order; nothing in your
`design.py` has to change. (An agent's version of these steps, with more
detail, is "A project for a new chip" in
`src/qdesignoptimizer/orchestrator/AGENT_GUIDE.md`.)

1. **Copy the folder** and empty `ministudies/`, `opt_targets/` and
   `study_sequences/`. Keep `simulations/orchestrator.py`,
   `parameter_targets.py` and `README.md`; the README's first heading and
   paragraph name the design in reports. Rewrite `template_inputs.yaml`
   for your chip's parts, or delete it: it still names the tutorial's.
2. **The adapter**, `simulations/orchestrator.py`: point it at your
   chip's code and at the function that builds the design, and return
   your `PARAM_TARGETS` and `PARAM_SPECS` from `parameter_targets()` and
   `parameter_specs()`. Leave `before_step` empty unless the chip needs a
   reset; never close Ansys there.
3. **The store**, `design_variables.json`: a copy of the file your
   notebooks load. From then on the orchestrator writes it; change a
   value with `campaign set ... --why`, not by hand.
4. **MiniStudy templates**, one file per kind of study in `ministudies/`.
   Write the MiniStudy you use in a notebook to a file, replace what
   differs between parts of the chip by a `{blank}`, and list its values
   at the top: `inputs: {branch: [1, 2]}`. Optionally say what each input
   is in `template_inputs.yaml`.
5. **Opt targets**, in `opt_targets/`: one entry per target, each with a
   unique `name`. A study takes every target whose modes it has.
6. **Tolerances**: give every target you care about one in `PARAM_SPECS`
   (or on the opt target). Without a tolerance the `on_target` check
   cannot judge it.
7. **Check, without solving**:

   ```bash
   python -m qdesignoptimizer.orchestrator <your project> check-templates
   ```

   It fills in every template, builds the chip and lists, per study, the
   targets it gets and anything that is wrong. Fix until it is clean.
8. **First studies**: queue one study of each kind with
   `add <study> --simulation-only`, run it, and check that the modes come
   out under the names you expect.
9. **Sequences**: put the studies you run in order into
   `study_sequences/<name>.yaml`, then `sequence <name>`.

## File reference

Every file is checked when it is read: a key not listed here is refused
with a message that names it, by `check-templates`, by `check`, and by
the GUI's **Validate**. There are no separate schema files. Two files
are looser: `fabrication.yaml`, whose keys are your qubits' names (a
name the report has no qubit for is ignored), and `modes.yaml`, where a
key of your own (a note) is kept, so a misspelt one is not noticed.

**`ministudies/<name>.yaml`: a MiniStudy template**

| Key | Meaning |
| --- | --- |
| `class` | The class to build, `qdesignoptimizer.design_analysis_types:MiniStudy`. |
| `args` | Its arguments, as in a notebook. Nested studies are again `class` and `args`. An argument the class does not take is refused when the study is built. |
| `inputs` | Optional. `{<blank>: [values]}`: one study per value, named `<input>.<file name>`. |
| `opt_targets` | Optional. Opt targets for this template's studies alone, in the same form as below. |
| `extra` | Optional. What is kept beside the arguments, such as `deliberate_open_cuts` for the study check. |

A string starting with `=` is a formula (see "Formulas" below). In
`args` it is calculated when the study starts; in the template's own
`opt_targets` it is filled in when the study is queued.

**Formulas: text, not a lambda**

In a notebook an `OptTarget`'s `prop_to` is a Python function,
`lambda p, v: ...`. A file cannot hold a function, so in these files the
same thing is written as text, with `p['<parameter target>']` and
`v['<design variable>']`:

| Where | Written as | Calculated |
| --- | --- | --- |
| a MiniStudy field | `mode_freq_GHz: "=p['resonator_1_freq'] / 1e9"` (starts with `=`) | when the study starts |
| an opt target's `prop_to` | `prop_to: "-v['design_var_cl_pos_x_qubit_1'] ** 3"` (no `=`: it is always a formula) | at every iteration, as the lambda is |
| a study's own parameter target, a sweep list, a loop's `set:` | `"=r['sweep']['Lc'] + 55*um"` | when the study starts, or the round ends |

A formula may use numbers, `p[...]`, `v[...]`, `+ - * / ** %`, the
functions `abs sqrt exp log log10 min max` and the constants `pi` and
`e`. Nothing else: no other names, no attributes, no other calls, so a
file cannot run code. The third row's formulas also take another
study's output, `r['<entry>']['<output>']`, its error,
`err(r[...][...])`, and unit names (`55*um`, `7*GHz`), and they track
units; a sweep list may be `"=linspace(<from>, <to>, <points>)"`. A
MiniStudy field and `prop_to` take none of these:
there `v[...]` is the bare number, so keep the variables one formula
combines in one unit.

**`opt_targets/<name>.yaml`: the project's opt targets** (`targets:` is a list)

| Key | Meaning |
| --- | --- |
| `name` | Required, unique in the project. |
| `helper`, `args` | A QDO helper function and its arguments; or write the target out with the next row's keys. |
| `target_param_type`, `involved_modes`, `design_var`, `design_var_constraint`, `prop_to`, `independent_target` | The fields of QDO's `OptTarget`. `target_param_type` is one of `freq`, `kappa`, `nonlinearity`, `charge_line_limited_t1`, `capacitance`. |
| `tolerance` | Relative (`0.02`) or `{abs: 5.0e6}`. Wins over `PARAM_SPECS`. |
| `simulation` | `eigenmode` or `capacitance`: the kind of study it is tuned in. |
| `active` | `false`: carried into a study switched off. |
| `only_in`, `not_in` | Study keys or patterns (`*.ro_bare`) it is, or is not, for. |
| `why`, `made_by` | Notes: the reason, and the helper a written-out target came from. |

**`study_sequences/<name>.yaml`: a study sequence or a loop**

| Key | Meaning |
| --- | --- |
| `version`, `name`, `why_ordered`, `notes` | What it is, for people. |
| `campaign` | The campaign its studies run in. |
| `defaults` | Entry keys (below) for every study, except `study`, `name` and `needs`. |
| `studies` | The entries, in order. |
| `repeat` | Makes it a loop: `studies`, `until: {after, output}`, `set: {<design variable>: {value, range}}`, `max_rounds`, and optionally `step_after_last_round`, `analysis_retries`, `first`, `finally`. See "Loops" in the agent guide. |

An entry of `studies` is a study key (`Q1.resonator_kappa`) or a mapping:

| Key | Meaning |
| --- | --- |
| `study` | Required: the study key. |
| `name` | A name other entries can use in `needs`. |
| `settings` | Study settings, e.g. `iterations`, or `sweep: {<design variable>: [values]}`. The project's adapter says which settings exist. |
| `checks` | The checks the result must pass: `on_target`, `mode_identity`. |
| `save` | Write tuned values back: `true`, `false` or `always` (also when off target). |
| `on_failure` | `abort` (the default) or `continue`. |
| `needs` | Earlier entries of this file, by name or number, that must succeed first. In a loop also the id of a study queued before it. A whole sequence waits for a queued study with `sequence <name> --needs <id>`. |
| `analysis` | `{function, args}`: turns a sweep's points into named outputs. |
| `simulation_only` | `true`: solve and report, tune nothing. |
| `parameter_targets` | Parameter targets for this study alone. |
| `notes` | Free text, shown with the study. |

**Other files**

| File | Content |
| --- | --- |
| `template_inputs.yaml` | `<name>: <description>`, or `<name>: {label, values: {<blank>: value}}`. Optional. |
| `parameter_targets.py` | `PARAM_TARGETS` (name to number) and `PARAM_SPECS` (name to `{tolerance, unit}`). |
| `campaigns/<key>/parameter_targets.yaml` | `<target name>: <number>`, for targets the project has. Written by `campaign target`. |
| `fabrication.yaml` | Per qubit a measured junction resistance, inductance or energy (`qubit_1: 9 kOhm`), and optionally `gap_ueV` and `resistance_ratio`. |
| `modes.yaml` | Per mode `kind`, `role`, `asymmetry` or `range`, for the report's frequency picture. Optional. |

## Where things are kept

- The queue, the studies on hold and the results: `<project>/out/` (`queue/`, `hold/`, `completed/`, `loops/`, and what was
  taken out: `removed/`, `archive/`; git-ignored).
- The store: `<project>/design_variables.json`, and its metadata
  `design_variables.meta.json` (which study wrote each value, and when).
  Commit both in a real project; this tutorial ignores them, as its
  store is a generated copy.
- Campaigns: `<project>/campaigns/`, each with its README and, if it
  has one, its own store and metadata. Commit them: they are the lab log.
- Reports: `<project>/out/reports/`; what fabrication gave:
  `<project>/fabrication.yaml` (commit it).
- Machine-wide state (the runner lock, a multi-project queue order, which
  projects the GUI has connected): `%LOCALAPPDATA%\qdo_orchestrator\`, or the
  folder `QDO_ORCHESTRATOR_HOME` names. Safe to delete while no runner is
  going; the projects are then connected again by hand.

## Known limits

- **Stop now does not stop Ansys.** It ends the study's worker; a solve
  Ansys has begun goes on in its own process (`hf3d.exe` for HFSS), and
  AEDT 2022 R2 has no scripted way to abort it. Press *Stop* in AEDT's
  progress bar, or end the solver process (not AEDT itself) in the Task
  Manager, before starting the runner again: the next study would
  otherwise wait for the old solve. A solve cut off this way leaves its
  files in Ansys' temporary folder (tens of GB for a large mesh); delete
  the `*.pjt` folder there once Ansys has let go of it. `timeout_hours`
  cuts a study off the same way.
- `write` replaces one file at a time. Put the study on hold first
  (`park`) for a change spread over two files, or the runner may take it in
  between. (A study open in Edit in the GUI is not started.)
- Write-backs and `campaign promote` hold a machine-wide lock on the
  store, so they never drop each other's values. A hand edit of the
  store in a text editor is not covered, and a value a study tunes
  overwrites a hand edit of the same value.
- A MiniStudy's `=` expressions and `prop_to` drop units without
  converting them: keep the variables that one expression combines in
  one unit. (A study's `parameter_targets.yaml` values and sweep lists
  track and convert units.)
- Capacitance targets are matched to studies by qiskit-metal's
  conductor names (`<part>_<component>`). Without the built design, a
  component whose name ends another's can be mistaken for it (QDO then
  only warns).
- The deviation shown for a `_freq` target, when a project's
  `on_target` hook reports it, is read as Hz (the hook's contract).
- Projects open in one process share their `code_modules` allowance:
  a study file of one may name a module the other allows. Both are your
  own code.
- Most tests run the whole queue against a fake Ansys. They show that
  studies are made, run, checked and written back correctly; they do
  not show that the physics of a target is right, since the fake
  answers with the same relations the targets assume. The tests marked
  `ansys` (run with `QDO_ANSYS=1`) solve on the tutorial chip in Q3D: a
  sweep with an analysis, a goal worked out from it, and a loop that
  tunes Q1's readout kappa (two rounds, a few minutes).
- Loops have run in Ansys only on that small Q3D case; the Purcell
  filter loop (eigenmode sweeps, hours a round) has not run yet.

## Notes on readout linewidth (kappa)

Kappa sets how the readout resonator passes noise to the qubit, so a
wrong value has consequences:

- Purcell T1 goes as kappa (g/Delta)^2. The tutorial's targets give a
  few tens of microseconds without a Purcell filter.
- Dephasing from thermal photons goes as
  n_th kappa (2chi)^2 / (kappa^2 + (2chi)^2), largest at kappa = 2chi,
  which is also where readout SNR is best.
- Photon noise has a bandwidth of about kappa, so a small kappa can make
  it look like 1/f noise in echo or CPMG.

In QDO the eigenmode kappa (f/Q) counts every port and loss in the
model; the capacitance decay study counts only the named waveguide. A
disagreement between the two can be real leakage, or the wrong
`resonator_type`: `lambda_2` is a resonator open at both ends (as on the
coupled-transmon chip), `lambda_4` one shorted at one end, with twice the
kappa for the same capacitance. Check whether QDO's
`nonlin` chi is the full or the half dispersive shift (pyEPR's is
believed to be the full one) before using these numbers.
