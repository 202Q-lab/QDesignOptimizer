# Orchestrator demo: no Ansys needed

Four tiny projects whose "simulation" takes **5 seconds**, to try the
queue, the runner and the GUI without Ansys:

| Project | Backend | Resonators | Studies |
| --- | --- | --- | --- |
| `chip_qdo` | QDO, dummy solver | R1, R2 | `<R>.frequency`, `<R>.linewidth`; study sequences `tune_<R>` (in code) and `tune_all` (a file) |
| `chip_a` | fake | R1, R2 | the same names |
| `chip_b` | fake | R3 | the same names |
| `chip_g` | fake, a toy anticrossing | RF1 | `RF1.frequency`; study sequence `g_sweep` (a file): a sweep with an analysis |

**`chip_qdo` is the real QDO path** with a dummy in place of Ansys
(`dummy_solver.py`). What it can queue comes from its templates:

| File | What it shows |
| --- | --- |
| `ministudies/frequency.yaml` | one MiniStudy and its `inputs`. `inputs: {branch: [R1, R2]}` at its top makes it two studies, `R1.frequency` and `R2.frequency`: template + input = study |
| `ministudies/linewidth.yaml` | a chained `ResonatorDecayIntoWaveguideStudy`; its `mode_freq_GHz` is `"=p['resonator_{branch}_freq'] / 1e9"`, read from `parameter_targets.py` when the study starts |
| `opt_targets/resonators.yaml` | the project's opt targets, each with a `name` (unique in the project, over however many files) and a `tolerance` |
| `study_sequences/tune_R1_kappa_loop.yaml` | a loop: R1's linewidth measured and its coupling stepped until kappa is within its target's tolerance (1%); on target in round 3 |
| `study_sequences/tune_all.yaml` | a study sequence as a file: four chained studies, `defaults` for all of them, one entry with its own settings and notes, `on_failure`, `why_ordered` |
| `simulations/orchestrator.py` | the adapter; its `study_sequences()` builds `tune_R1`, `tune_R2` in code |
| `campaigns/tune_resonators/README.md` | a campaign: a lab-log folder for one question, here sharing the chip's store (see *Campaigns* below) |

A study is made when it is queued, and lives only in `out/`: the
MiniStudy, filled in, plus every opt target whose modes are its modes
(here the frequency and the linewidth of its resonator). The one its
simulation produces is switched on; the other is kept in the study's
`opt_targets.yaml` with `active: false`, one flag to flip. `job.yaml`
in the folder has its study settings (iterations, checks, write back) and its sequence.

Edit a template and the Add menu has it at once; save any study's
MiniStudy as a new one with "Save as template"; check them all with

```bash
python -m qdesignoptimizer.orchestrator tutorials/example_simulation_orchestrator/demo/chip_qdo check-templates
```

The dummy measures a toy resonator model, moves each target's design
variable the way QDO does, spends 5 s over the study's `iterations`
(default 3), and writes the tuned values back into
`chip_qdo/design_variables.json` -- it starts as a copy of
`design_variables.start.json`. Edit `parameter_targets.py` to move a
target; edit a study's settings, nested capacitance study or opt
targets in the GUI before it runs.

`chip_a` and `chip_b` use the fake backend: a study "proposes" the
`value` in its `task.yaml` and writes it back to the project's
`store.json` when `save` is on and it ends on target. Set `fail: true` to
see a failed study, `on_target: false` to see one that ends off target.

Run from the QDesignOptimizer repo root, with QDO installed (`poetry install`).

## GUI

One project (added to those connected before):

```bash
python -m qdesignoptimizer.orchestrator.app tutorials/example_simulation_orchestrator/demo/chip_qdo
```

All four, one shared queue (each project in its own worker process):

```bash
python -m qdesignoptimizer.orchestrator.app tutorials/example_simulation_orchestrator/demo
```

Open <http://127.0.0.1:8051>. Three areas, each scrolling on its own;
drag the dividers between them to share the room. Top left,
the **Shared queue** of every connected project: **Start**, **Stop
after this study**, **Stop now**, **Check queue**, the queue (drag rows to reorder;
**Add** a study or a study sequence to it), the studies on hold, the
completed ones and the runner log. Right, the **Editor**: a study
you pick opens read only (*Inspecting*); press **Edit** to change one
that has not run yet (*Editing*, with **Done editing**, and for one on
hold **Add to queue ▶**). A study that has run stays read only: **Edit
copy** makes a copy of it on hold, opened for editing. Bottom left, the
**Projects** area, one project at a time. The project picker's last entry, **+ Connect
or disconnect project folders**, lists the connected ones (✕
disconnects; type a folder and **Connect** to add one; the list is
remembered, so `python -m qdesignoptimizer.orchestrator.app` with no
folder opens them again). Below it, the project worked on (its folder
relative to the repository; hover for the full path), then its study
sequence templates, study templates and campaigns, each heading with
**+ New**. Pick a campaign to work in: it opens in the editor, and
**+ New study** makes studies in it, from a study template or blank,
on hold or straight into the queue. Whatever you pick opens in the
Editor. Each study "solves" for 5 s; a `tune_R1`
study sequence plus one more study takes about 15 s.

### Things to try

- **A loop**: Add "loop: Tune R1's linewidth", then Start. The
  loop is one entry in the queue: studies queued before it run first,
  then it runs its rounds in its place (-16.7%, +1.8%, -0.2% of 0.6 MHz:
  on target in round 3) while the studies after it wait. Its rounds are
  listed under it, and once it ends it is one entry in Completed. Click
  its name for its rounds, a plot and Edit; Report gives a Tune-ups
  section. Reset (below) to run it again from 500 um.
- **A sweep with an analysis**: in `chip_g`, Add `g_sweep`, then Start.
  One study solves at eight lengths of a filter resonator, stepped
  through its anticrossing with the readout at 7 GHz (about 40 s), and
  the `anticrossing` analysis fits the coupling: g 12.16 MHz, +3.1% of
  its 11.795 MHz target (tolerance 5%), crossing at 8222.8 um. Click
  the completed study for its points and the fit's plot; Report shows
  both; **Reanalyse** fits again without solving. Nothing is written
  back. This is the mocked version of the eigenmode sweep a real chip
  takes hours for: `chip_g/simulations/orchestrator.py` has the toy.
- **A chained sequence**: Add `tune_all`, then Start. Each linewidth
  study starts from the frequency its frequency study wrote back; click
  a completed study for its files and convergence plot, and see
  `chip_qdo/design_variables.meta.json` for which study wrote each value.
- **A failure that does not stop the rest**: open `tune_all` in the
  browser, give its first study (`R1.frequency`) the settings
  `iterations: 1`, save the template and add it to the queue. It
  ends off target, fails its `on_target` check and writes nothing back;
  under `on_failure: continue` the runner goes on with the rest of the
  queue, but the other three studies start from what this one writes
  back, so they wait until you requeue it. Under `abort`
  (the default) the runner stops at the failed study. (In `chip_a`,
  `fail: true` in a queued study's `task.yaml` makes it raise instead.)
- **Per-study values**: click a queued chip_qdo study and set its
  *Parameter targets* or *Design variables*: they hold only for that
  study (written to its folder) and are never written back unless a
  target tunes them.
- **On hold**: put a queued study on hold (⏸) and it moves to the On hold
  list, out of the queue: the runner skips it, and you edit it there
  until you queue it again (▶). It lives in `out/hold/` (CLI: `park <id>`,
  `unpark <id>`, `add <study> --hold`).
- **Waits for**: queue a study, then pick it under *waits for* beside Add
  to queue and add another study, a sequence or a loop: that one starts
  once the first has succeeded. A loop can be waited for too.
- **Design variables**: opens the project's values, with who set each;
  type a new value and why to set one by hand.
- **Notes**: every study has a notes field; `tune_all` sets one.
- **Requeue** a completed study: it runs again as it was queued, with
  the project's values as they are then (CLI: `requeue <completed
  folder>`). The values it ran with are in its `resolved/`.
- **New study sequence**: + New study sequence opens an empty template:
  give it a file name, defaults for every study, and its studies in
  order; **Save template** writes `study_sequences/<name>.yaml`, and
  **Add to queue** queues its studies. A template built in the
  adapter's code (`tune_R1`) opens read-only: save it under a new file
  name and a new name to change it. Every template has a name of its
  own; saving one under a name another has is refused.
- **New study in the Editor**: its header has **+ New blank study**
  (a MiniStudy from scratch) and **+ New study from template**; both
  make it in the project and campaign picked on the left, on hold or
  straight into the queue.
- **New study**: + New study (next to the campaign picker) makes one
  from a study template or a blank MiniStudy. The form asks for what
  fills the template in by its key (here `branch`, one of the `inputs`
  in the template's file; greyed out for a template that needs nothing),
  the campaign (one of the project's, or write a new one), and whether it
  goes on hold (edit it, then ▶) or straight into the queue.
- **New study template**: its + New starts one as a study on hold (a
  copy of a template, or blank); edit it, then **Save as template** at
  the bottom of its page.
- **Check before running**: *Check queue* in the GUI, or `check` in the
  CLI, rebuilds every queued study without solving. For one study,
  **Validate** in the Editor checks the same: that its files read,
  its objects build, its targets and values resolve and, in a project
  with a `design(variables)` hook, the names it gives are in the
  design (its components, and a capacitance study's conductors).
- **Checks**: tick them in the study settings; each says
  what it asks of the result. With none ticked, whatever the solve gives
  is accepted. One that could never pass in this project is greyed, with
  the reason.
- **Pre-renders**: **Pre-render** draws what each simulation
  of a study holds (its components, with the airbridges the solve
  adds), the chip built with the design variables the study would
  fetch now (its campaign's or the project's, plus its own). The project
  needs a `design(variables)` hook (`chip_qdo` has none; the tutorial's
  `coupled_transmon_chip` has one).
- **See what a template holds**: click a study template. Below the form
  that makes a study are its MiniStudy, the opt targets its studies
  take, and the parameter targets and design variables they use, with
  the keys in the names (`design_var_length_resonator_{branch}`) and the
  values now for each input (`R1`, `R2`).
- **Edit a template**: **Edit** on its page unlocks the MiniStudy (and
  the values each key takes) and the opt targets; a key is typed as it
  is, `[res_{branch}, tee]`. Nothing is written before **Save template**,
  which saves both, changes only those lines of the files and refuses
  what would stop a study, as its Validate says it: try `delta_f` 0. Each opt target says whether it is the
  project's, and who else takes it, or local to this template. Change one
  of the project's, and Save template asks: change it for every template,
  or make a local copy in this one, used in its place. Studies already
  made keep their own copy.
- **Rename a template**: a study template's page, after **Edit**, has
  **Rename** (its file in `ministudies/`); a study sequence template is renamed by
  changing its file name and saving it. Studies already made keep their
  own copy.
- **Notes** at the top go away after a few seconds; an error stays
  until you click it.
- **Reload templates** (in the Projects area) reads every project's templates, study
  sequences and adapter (`orchestrator.py`, and what it imports) again:
  after editing them outside the GUI.
- **Stop** between studies: *Stop after this study*, or `stop` in the CLI.
  *Stop now* (`stop --now`) cuts off the study being solved; it shows as
  interrupted.

## Command line

```bash
python -m qdesignoptimizer.orchestrator tutorials/example_simulation_orchestrator/demo/chip_a sequence tune_R1
```

```bash
python -m qdesignoptimizer.orchestrator tutorials/example_simulation_orchestrator/demo/chip_a -p tutorials/example_simulation_orchestrator/demo/chip_b add chip_b/R3.frequency
```

```bash
python -m qdesignoptimizer.orchestrator tutorials/example_simulation_orchestrator/demo/chip_a -p tutorials/example_simulation_orchestrator/demo/chip_b list
```

```bash
python -m qdesignoptimizer.orchestrator tutorials/example_simulation_orchestrator/demo/chip_a -p tutorials/example_simulation_orchestrator/demo/chip_b run --yes
```

Move a study (here to the front), or replace one of its files the way
an agent would; with the GUI open, watch both show up there. `write`
is refused while that study is open in Edit mode in the GUI. Take the
id from `list`:

```bash
python -m qdesignoptimizer.orchestrator tutorials/example_simulation_orchestrator/demo/chip_qdo move s001-tune_R1-r1_linewidth --first
```

```bash
python -m qdesignoptimizer.orchestrator tutorials/example_simulation_orchestrator/demo/chip_qdo write s001-tune_R1-r1_linewidth job.yaml --from my_job.yaml --by claude
```

## Campaigns

A campaign is a folder under `chip_qdo/campaigns/` for one question,
with a `README.md` as its lab log. `tune_resonators` is one; try a
sub-campaign of it with its own copy of the design variables, so its
studies change nothing in the chip until you promote them:

```bash
python -m qdesignoptimizer.orchestrator tutorials/example_simulation_orchestrator/demo/chip_qdo campaign new tune_resonators/r2_check --question "Does R2 reach its targets from the start values?"
```

```bash
python -m qdesignoptimizer.orchestrator tutorials/example_simulation_orchestrator/demo/chip_qdo sequence tune_R2 --campaign tune_resonators/r2_check
```

```bash
python -m qdesignoptimizer.orchestrator tutorials/example_simulation_orchestrator/demo/chip_qdo run --yes
```

The two studies wrote to
`chip_qdo/campaigns/tune_resonators/r2_check/design_variables.json`
only; `chip_qdo/design_variables.json` is as it was. List the campaigns
(each with the store it uses), then promote the sub-campaign's values
one level up: to the store `tune_resonators` uses, which is the chip's.
The write is recorded in `chip_qdo/design_variables.meta.json` as
`promoted_from`:

```bash
python -m qdesignoptimizer.orchestrator tutorials/example_simulation_orchestrator/demo/chip_qdo campaign list
```

```bash
python -m qdesignoptimizer.orchestrator tutorials/example_simulation_orchestrator/demo/chip_qdo campaign promote tune_resonators/r2_check
```

## Reset

Delete each project's `out/`, `chip_a/store.json`, `chip_b/store.json`,
`chip_g/store.json`,
`chip_qdo/design_variables.json` and the `*.meta.json` next to them, and
any sub-campaign you made under `chip_qdo/campaigns/tune_resonators/`
(all git-ignored). With several
projects open, the shared order and runner state live in your user
folder (`%LOCALAPPDATA%\qdo_orchestrator\workspaces\`), which is safe to delete while no runner is going.
