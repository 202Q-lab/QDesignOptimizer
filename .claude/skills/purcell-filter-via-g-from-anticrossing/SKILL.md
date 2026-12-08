---
name: purcell-filter-via-g-from-anticrossing
description: Tune up a Purcell filter's coupling g via the g anticrossing, with the QDO simulation orchestrator -- measure the readout-filter coupling g with one sweep study of the filter's length through the anticrossing with the readout (the anticrossing analysis fits it), correct the coupling (a direct proportional step, or a Q3D capacitance study whose goal is computed from the sweep), and place the filter's bare frequency from the crossing. Use when asked to tune up, check or reproduce a Purcell filter, find g between a readout resonator and its filter, or measure an anticrossing.
---

# Purcell filter tune-up: g from the anticrossing

A readout resonator (RO) and its Purcell filter (RF) are two coupled
resonators. Their bare frequencies cannot be trusted from studies of each
alone (each grounds or opens the other's side of the coupling capacitor;
on PBC V10 the filter sat ~90 MHz higher in the coupled model than in its
bare study), and the coupled eigenmode solve reports the two **dressed**
modes. So:

> Sweep the filter's length L through the crossing with the readout, in
> the coupled model. The pair is split by
> `splitting(L) = sqrt(s**2 (L - Lc)**2 + (2g)**2)`.
> Its minimum gives **g**, its centre the **crossing length Lc** (where
> the filter's bare frequency equals the readout's in the real geometry).

This follows PBC V10's procedure (`3_1main_Readout_Filter.ipynb`, step
5, and `markdown/_g_ro_rf_optimization_summary.md`) and three runs on
V10's branch 1 (2026-11-28/29, campaigns `rf1_tuneup/g_sweep`, `g_redo`
and `sweep_check`), with their lessons built in. The orchestrator now does
the sweep and the fit itself: one **sweep study** with the
**`anticrossing` analysis** (see the guide's "Sweep studies" and
"Analyses").

## Before you start

1. Run `python -m qdesignoptimizer.orchestrator guide` and follow it, and the
   project's `CLAUDE.md` (may you start the runner?). Every command below
   is `python -m qdesignoptimizer.orchestrator <chip folder> <command>`
   (`qdo-orchestrator` once installed), with `--by claude` and `--why "..."` on
   every `add`. Study keys (`<B>.ro_rf` below) are what
   `check-templates` lists for the templates you write (e.g. `B1.ro_rf`).
2. Work in a **campaign** (`campaign new <name> --question "..."`), so
   nothing reaches the project's store until the person promotes it.
   Write the question in its `README.md`; log every step there.
3. Know, for the branch: the swept variable (`design_var_length_resonator_RF<g>`),
   the coupling variable (`design_var_coupl_length_RO_RF_<g>`), the
   targets: g, the readout frequency, the bare detuning
   `Delta = f_RO - f_RF` (V10: g = 11.795 MHz, Delta = +20 MHz). g needs a
   parameter target (`RO<g>_RF<g>_g`) with a spec giving its unit and
   tolerance (`PARAM_SPECS`: `{"tolerance": 0.05, "unit": "Hz"}`); if the
   project has none, ask the person to add it (it is their code).
4. kappa of the filter (its coupling to the feedline) is a separate
   tune-up (`rf_kappa`). Skip it when the person says it is correct.
5. **Cost**: a coupled solve is 18-30 min (V10, 4 modes, 15 passes), a
   sweep of eight ~3-4 h, a Q3D study a few minutes. A full tune-up is
   1-3 sweeps: 3-12 h (V10 RF1 was on target after one). Say so before
   queueing, and agree on a budget.

## The two studies

Make them as ministudy templates from the chip's own study functions when
it has them (V10: `mini_studies.get_mini_study_ro_rf` and
`get_mini_study_ro_rf_open_cap_matrix`), in a small script:

```python
from qdesignoptimizer.orchestrator.backends import qdo_files as qf
from qdesignoptimizer.orchestrator.backends.qdo_templates import write_ministudy
qf.allow_modules(<the chip's modules the study names>)
data = qf.to_file_data(study)          # the MiniStudy object
data["args"]["design_name"] = "B1_ro_rf"
write_ministudy(<project>/"ministudies", "B1_ro_rf", data)
```

then add a `#` header saying what the study is and why, and run
`check-templates` (must pass).

**Coupled eigenmode study (`B<g>_ro_rf`)**: readout, filter, the RO-RF
capacitor, the filter's tap capacitor, and the qubit with its route to
the readout (the readout's far end loads into the qubit; leaving it out
shifts g and the readout). No ports. 15 passes with `delta_f: 1e-6`, so
every point runs all 15 (V10 checked that g needs 15).

- **Modes: one more than you expect.** List the filter, the readout, the
  qubit, *and* a dummy mode: V10 has a spurious 4.88 GHz mode with no
  junction participation that took a slot, so with three modes the
  filter was never solved. QDO names the solved modes by sorting their
  target frequencies, so the dummy needs a frequency where the spurious
  mode sits: list `spare_1` in the MiniStudy's modes and give it a
  study-local target, `spare_1_freq: 4.9e9`, in the study's
  `parameter_targets.yaml` (a study may set the frequency of any mode its
  MiniStudy lists). It is measured, never judged. Check the first
  point's modes in `points.json` once it has solved.
- **The spurious mode is probably the model's, not the chip's.** V10's
  coupled template sets `hfss_wire_bond_threshold: 100mm`, which places
  no wire bonds (the threshold is the shortest segment that gets one;
  qiskit-metal's default is 400um). The mode has no junction
  participation and moves with the filter's length (4.874 GHz at 8108
  um, 4.852 at 8242), as an unbonded meander's slotline or floating
  ground mode would. Not tested: one solve with bonds on would show
  whether it goes away and whether the pair moves.
- **Terminations**: every cut grounded except the filter's feedline-side
  pin, left open on purpose (no feedline drawn; kappa does not matter
  for g). The study check refuses an open cut unless listed:

  ```yaml
  extra:
    deliberate_open_cuts: [[<tap capacitor>, pin_c]]
  ```

**Q3D study (`B<g>_ro_rf_cap`)**, for step 5: a capacitance-matrix study
(`run_capacitance_studies_only: true`) of the same components at the same
lengths. Two things V10's function does not carry over:

- this QDO's `CapacitanceMatrixStudy` has no `hfss_wire_bond_*`
  arguments: drop them;
- set the capacitance study's
  `render_qiskit_metal_kwargs: {capacitance_or_surface_p_ratio: true}`:
  without it the default wire bonds span the meanders and Q3D Analyze
  fails (COM error).

It needs an opt target for the coupling capacitance (below, 5b), in the
project's `opt_targets/` or in the template's own `opt_targets:` list: the study reports the capacitances its capacitance entries
name, switched on or off (the mutual entry and each net's own), and
nothing else. Q3D studies may leave cuts open (the study check exempts
them).

## Steps

### 1. Find the crossing with one coupled solve

The bare studies only give a first guess: `Lc0 = L * f_RF / f_RO` (bare
readout and filter from their own studies). Do not sweep around it:
V10's coupled model put the filter ~90 MHz higher, and a window around
`Lc0` missed the crossing by 115 um.

Run **one coupled solve at `Lc0`**: a sweep of one point, or
`add <B>.ro_rf --simulation-only --values one.json`. From its pair (the
two modes nearest the readout's frequency), splitting `d`, and the slope
`s` (take f/L as a start: V10 measured 0.77-0.88 MHz/um where f/L gave
0.86):

```
Lc ≈ Lc0 ± sqrt(d**2 - (2 g_target)**2) / s
```

the sign towards the filter-like mode's side (the filter mode above the
readout: the filter is too short, so +). The names in `result.json` do
not say which is which (modes are labelled in frequency order): the
readout-like mode is the one with the larger junction participation
(V10: ~5e-3 against 1e-4 away from the crossing). This is an estimate
(V10: 28 um off with a poor slope).

### 2. Size the window

g is set by the points near Lc, the slope by the far ones. The
tolerance on g is the project's (V10: 5%), and the sweep's own error
must be below it. Six points -- four near Lc at about `±0.5 g/s` and
`±1.5 g/s`, one at each end at `±4 g/s` (V10, g/s = 14 um: ±7, ±20 and
±55 um) -- gave g to 2.5-5% at 15 passes, too close to 5%; badly placed
points gave 6-10%. Use **eight**: six within `±1.5 g/s` of Lc (about
±0.25, ±0.75, ±1.5 g/s) and the two far ones. A g whose error exceeds
the tolerance is *unresolved*, not on target: add points near Lc.

### The whole tune-up as one loop

Steps 3-6 with the direct step (5a) can run as one **loop** (the
guide's "Loops"): a study sequence file in the chip's
`study_sequences/`, e.g. `tune_g_B<g>.yaml`:

```yaml
version: 1
name: Tune RO<g>-RF<g> coupling g
campaign: <c>
repeat:
  studies:
  - name: sweep
    study: <B>.ro_rf
    simulation_only: true
    settings:
      sweep: {design_var_length_resonator_RF<g>: "=linspace(r['sweep']['Lc'] - 55*um, r['sweep']['Lc'] + 55*um, 8)"}
    analysis: {function: qdesignoptimizer.orchestrator.analyses:anticrossing,
               args: {var: design_var_length_resonator_RF<g>, near: <f_RO in Hz>, output: RO<g>_RF<g>_g}}
  until: {after: sweep, output: RO<g>_RF<g>_g}
  set:
    design_var_coupl_length_RO_RF_<g>:
      value: "=v['design_var_coupl_length_RO_RF_<g>'] * p['RO<g>_RF<g>_g'] / r['sweep']['RO<g>_RF<g>_g']"
      range: [<0.5 x L0>um, <2 x L0>um]
  max_rounds: 3
  first:                      # round 1: the window from step 2
    sweep: {settings: {sweep: {design_var_length_resonator_RF<g>: [<L1>um, ..., <L8>um]}}}
  finally:                    # step 6, once on target
    set:
      design_var_length_resonator_RF<g>: {value: "=r['sweep']['Lc'] + p['RO<g>_RF<g>_delta'] / r['sweep']['slope']"}
```

`RO<g>_RF<g>_delta` must be a parameter target with unit Hz (ask the
person to add its value to `PARAM_TARGETS` and its unit to `PARAM_SPECS`). Queue it with `sequence
tune_g_B<g> --by claude --why "..."` (it becomes `L01`); `check` and
adding it refuse an expression that reads an output the sweep does not
give. Follow it with `loop L01`; its buttons (Resume, One more round,
Apply step) are the person's. The report's "Tune-ups" section shows
every round. Only a small Q3D loop has run in Ansys yet, not this one:
watch the first round's `points.json` and plot before the loop steps.

### 3. Queue one sweep study

The analysis, in a file `anticrossing.yaml`:

```yaml
function: qdesignoptimizer.orchestrator.analyses:anticrossing
args: {var: design_var_length_resonator_RF<g>, near: <f_RO in Hz>, output: RO<g>_RF<g>_g}
```

the sweep, all eight lengths (each with its unit; a bare number, also
in quotes, is refused), in a file `sweep.json`:

```json
{"sweep": {"design_var_length_resonator_RF<g>": ["<L1>um", "...", "<L8>um"]}}
```

and the study:

```
add <B>.ro_rf --campaign <c> --simulation-only --analysis anticrossing.yaml --settings @sweep.json --by claude --why "g sweep <n>: 8 points around Lc <Lc> um"
```

(A file, not JSON on the command line: PowerShell strips its quotes.)

- `--simulation-only` switches every target off, keeping the entries:
  the points report what they measured and are not judged.
- A sweep takes no checks (`checks: []`, as `add` makes it); a sweep with
  checks is refused.
- To sweep at another coupling length without touching the store, put
  that value in the study's own design values (`--values one.json` with
  `{"design_var_coupl_length_RO_RF_<g>": "<L> um"}`).
- `check` must say all can run. Then the runner (if allowed) and `wait`
  in the background. The Running section shows `point 3/8`; a failed
  point is marked and the rest run.

### 4. Read the fit

When the study is done, its `result.json` has, under `values`:
`RO<g>_RF<g>_g` (Hz, with its error), `Lc` (in the swept variable's
unit, with its error), `slope` (Hz per that unit), `f0` (the pair's mean
at the crossing) and `bracketed`; under `judged`, g against its target
and tolerance ("RO1_RF1_g +3.1% ± 3.1% (tol 5%)"); and the plot
`anticrossing.png` in its folder. `points.json` has every point.

- **Trust it only when it holds**: the study is *done* only when the
  crossing is bracketed (Lc inside the window, two points or more on each
  side, no splitting clearly below 2g). Otherwise the study *failed* with
  "not bracketed", and its `retry_with` is the same window re-centred on
  the fitted Lc: `requeue <completed folder name>`, `park` the copy at
  once, `write` that window into its `job.yaml`, then `unpark` it --
  **once**, never an open-ended search.
- Quote g with its error. A g whose error is larger than the tolerance is
  not on target, whatever its value.
- Another fit of the same points (other `near`, another pair) needs no
  solve: `reanalyse <id> --analysis other.yaml`.

### 5. Correct the coupling

**Skip this step when g is on target** within the tolerance and its
error (V10 RF1: +3.1% ± 3.1% as designed); go to step 6.

**5a. The direct step**, for a small correction of a capacitor whose g
follows the coupling length in proportion (V10: exponent 1.06 ± 0.14 over
90-132 um): `L_new = L0 * g_target / g_sweep`, written with
`campaign set <c> design_var_coupl_length_RO_RF_<g>=<L_new>um --why "..."`,
then a new sweep (step 3) around the last Lc.

**5b. The Q3D correction**, where the variable does not act in
proportion (a gap, a finger count) or the step is large. The sweep is the
truth for g but costs hours; Q3D costs minutes and gets the *relative*
change right (its absolute g is 25-32% low on V10). So the goal is set
relative to the measured state, with two studies after the sweep, each
reading the ones it needs by id (`r['<id>']`). Both use the same design
values: if the sweep used `--values one.json`, pass the same file to both.

0. **Before queueing them**: one Q3D run of `<B>.ro_rf_cap`
   (`--simulation-only`) to find the nets (below), then the capacitance
   target (below) and `check-templates`. Without the entry the study reports no
   capacitance, and `r[...]` has nothing to read.
1. `add <B>.ro_rf_cap --campaign <c> --simulation-only --needs <sweep id> --by claude --why "C_old for the g correction"`
   -- call its id `<q3d id>`: it measures the coupling capacitance as the
   design stands.
2. `add <B>.ro_rf_cap --campaign <c> --hold --needs <sweep id> --needs <q3d id> --settings @iter4.json --by claude --why "g correction via Q3D"`
   (`iter4.json`: `{"iterations": 4}`) -- call it `<correct id>`. It is
   on hold so it cannot start half written: `write <correct id> job.yaml`
   with `checks: [on_target]` and `save: true`, `write <correct id>
   parameter_targets.yaml` with

   ```yaml
   <A>_to_<B>_capacitance: "=r['<q3d id>']['<A>_to_<B>_capacitance'] * p['RO<g>_RF<g>_g'] / r['<sweep id>']['RO<g>_RF<g>_g']"
   ```

   The two nets in `<A>_to_<B>_capacitance` are in alphabetical order.
   The capacitance target starts switched off, as the project has no
   value for it: `write <correct id> opt_targets.yaml` with its
   `active: false` taken out. Then `unpark <correct id>`. (`check`
   verifies every `r[...]` and unit before anything runs.)

The goal `C_goal = C_old * g_target / g_measured` is filled in when
`correct` starts (fF, Maxwell sign kept), and ANMod converges on it. The
capacitance is the study's own parameter target (no project code
change). Its opt target:

```yaml
- name: RO1_RF1_Cg
  why: g via the anticrossing-calibrated Q3D mutual capacitance
  target_param_type: capacitance
  involved_modes: [<readout net>, <filter net>]
  design_var: design_var_coupl_length_RO_RF_1
  design_var_constraint: {larger_than: <0.5 x L0>um, smaller_than: <2 x L0>um}
  prop_to: "v['design_var_coupl_length_RO_RF_1']"
  tolerance: 0.01
```

Pick the nets from the first Q3D run (5b.0) (`read_cap_matrix.py <completed
folder>` prints the matrices): ground has the largest self-capacitance
(it may be named after a qubit pad shorted to it: V10
`comb_0_name_qubit_1_`); the readout's net carries the qubit comb it is
wired to (V10 `comb_3_name_qubit_1_`); the filter's is the tap
capacitor's inner pad (V10 `inner_pad_1RF_ref_line_1`). The constraint is
the clamp that keeps a bad step from breaking the capacitor (V10 once got
a 3 um capacitor from an unbracketed g). `correct` writes the coupling
length to the campaign store only when the capacitance is on target.

**5c. Confirm with a sweep** around the last Lc (it moves little: V10
8226.6 -> 8223.4 um). Within tolerance: done.

**When the sweep disagrees with the correction.** First suspect the
sweeps: two of them, each good to 3-10%, cannot measure how g follows C.
(V10's first run read "Cg -11.7%, g -32%" from two noisy sweeps; three
clean ones gave g ∝ Cg^1.25±0.16, proportional within the errors, and
Q3D's lumped g 25-32% low with a factor drifting from 1.33 to 1.46 over
90-132 um.) Correct once more from the latest trusted sweep; a
proportional step of 20% leaves a few %. If g is still off after that,
stop and report both sweeps with their errors.

### 6. Place the filter

From the last trusted fit: the filter's length for the bare detuning
`Delta = f_RO - f_RF` is

```
L_RF = Lc + Delta / s
```

(f falls with L: a filter below the readout is longer than Lc). Write it
with `campaign set <c> design_var_length_resonator_RF<g>=<L_RF>um --why
"Lc + Delta/s from <sweep id>"`. Optionally confirm with one coupled run
at `L_RF`: the pair should sit at `mean ± sqrt((Delta/2)**2 + g**2)`
(V10's `PARAM_TARGETS_DRESSED`).

### 7. Report

In the campaign `README.md`: the sweeps (study ids, g ± error, Lc, the
judged line), any correction (the goal, the coupling lengths), the final
`coupl_length_RO_RF` and `length_resonator_RF` and how each was written
(`campaign set`, or a study's write-back), and studies left on hold. Show
the `anticrossing.png` plots in your report to the person. Promote the
campaign (`campaign promote`) only when the person says so.

`read_cap_matrix.py`, beside this file, prints a Q3D study's matrices.
