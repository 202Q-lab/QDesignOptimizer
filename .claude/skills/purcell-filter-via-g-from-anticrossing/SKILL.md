---
name: purcell-filter-via-g-from-anticrossing
description: Tune up a Purcell filter's coupling g via the g anticrossing, with the QDO simulation sequencer -- measure the readout-filter coupling g by sweeping the filter's length through the anticrossing with the readout, correct the coupling capacitor in a Q3D capacitance-matrix inner loop calibrated on that g, and place the filter's bare frequency from the crossing. Use when asked to tune up, check or reproduce a Purcell filter, find g between a readout resonator and its filter, or measure an anticrossing.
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
5, and `markdown/_g_ro_rf_optimization_summary.md`) and two runs of
this skill on V10's branch 1 (2026-11-28/29, campaigns
`rf1_tuneup/g_sweep` and `g_redo`), with their lessons built in.

## Before you start

1. Run `python -m qdesignoptimizer.sequencer guide` and follow it, and the
   project's `CLAUDE.md` (may you start the runner?). Use the CLI with
   `--why` on every `add`; set `QDO_SEQUENCER_AGENT=claude`.
2. Work in a **campaign** (`campaign new <name> --question "..."`), so
   nothing reaches the project's store until the person promotes it.
   Write the question in its `README.md`; log every step there.
3. Know, for the branch: the swept variable (`design_var_length_resonator_RF<g>`),
   the coupling variable (`design_var_coupl_length_RO_RF_<g>`), the
   targets: g, the readout frequency, the bare detuning
   `Delta = f_RO - f_RF` (V10: g = 11.795 MHz, Delta = +20 MHz).
4. kappa of the filter (its coupling to the feedline) is a separate
   tune-up (`rf_kappa`). Skip it when the person says it is correct.
5. **Cost**: a coupled solve is 18-30 min (V10, 4 modes, 15 passes), a
   sweep of eight ~3-4 h, a Q3D round (calibrate + tune) ~40 min. A full
   tune-up is 1-3 sweeps: 3-12 h (V10 RF1 was on target after one). Say so before
   queueing, and agree on a budget.

## The two studies

Make them as ministudy templates from the chip's own study functions when
it has them (V10: `mini_studies.get_mini_study_ro_rf` and
`get_mini_study_ro_rf_open_cap_matrix`), in a small script:

```python
from qdesignoptimizer.sequencer.backends import qdo_files as qf
from qdesignoptimizer.sequencer.backends.qdo_templates import write_ministudy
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
  qubit, *and* one spare: V10 has a spurious 4.88 GHz mode with no
  junction participation that took a slot, so with three modes the
  filter was never solved. The sequencer only accepts mode names the
  project has targets for; name the spare after a mode that has one and
  sorts lowest (V10: `cavity_1`), and say so in the header. Check the
  first point's modes before queueing the rest. (Once study-local
  parameter targets exist, a dummy mode is a study-local name with a
  frequency to sort by, `spare_1` and `spare_1_freq: 4.9e9`, instead of
  borrowing a real mode's name.)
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

Q3D studies may leave cuts open (the study check exempts them).

## Steps

### 1. Find the crossing with one coupled solve

The bare studies only give a first guess: `Lc0 = L * f_RF / f_RO` (bare
readout and filter from their own studies). Do not sweep around it:
V10's coupled model put the filter ~90 MHz higher, and a window around
`Lc0` missed the crossing by 115 um.

Run **one coupled solve at `Lc0`** (1 iteration, simulation only, see
step 3). From its pair (the two modes nearest the readout's frequency),
splitting `d`, and the slope `s` (take f/L as a start: V10 measured
0.77-0.88 MHz/um where f/L gave 0.86):

```
Lc ≈ Lc0 ± sqrt(d**2 - (2 g_target)**2) / s
```

the sign towards the filter-like mode's side (the filter mode above the
readout: the filter is too short, so +). The names in `result.json` do
not say which is which (modes are labelled in frequency order): the
readout-like mode is the one with the larger junction participation
(V10: ~5e-3 against 1e-4 away from the crossing).

This is an estimate (V10: 28 um off with a poor slope). Queue the sweep
point nearest it first; that solve and this one give the slope and a
better Lc. Centre the sweep there.

### 2. Size the window

g is set by the points near Lc, the slope by the far ones. The
tolerance on g is the project's (V10: 5%), and the sweep's own error
must be below it. Six points -- four near Lc at about `±0.5 g/s` and
`±1.5 g/s`, one at each end at `±4 g/s` (V10, g/s = 14 um: ±7, ±20 and
±55 um) -- gave g to 2.5-5% at 15 passes, too close to 5%; badly placed
points gave 6-10%. Use **eight**: six within `±1.5 g/s` of Lc (about
±0.25, ±0.75, ±1.5 g/s) and the two far ones. A g whose error exceeds
the tolerance is *unresolved*, not on target: add points near Lc.

### 3. Queue one study per length

Write one JSON file per length with only the study's own values,
`{"design_var_length_resonator_RF<g>": "<L> um"}` (on top of the
campaign store; any other variable can go in the same file, so sweeps
at several coupling lengths can queue together without touching the
store), then queue them all in one call (the chip is built once; the
ids are printed last):

```
add <B>.ro_rf --campaign <c> --simulation-only --values p1.json ... p8.json     --settings '{"iterations": 1}' --why "g sweep <n>: L_RF <L1>..<L8> um"
```

`--simulation-only` switches **every** target off, keeping the entries:
the study reports what it measured and is not judged (left on, the
report judges the dressed modes against the bare frequency targets,
"off"). A generated `job.yaml` has `save: false` and `checks: []`. One
failed point stops the runner (`on_failure: abort`) unless you set
`on_failure: continue` with `write <id> job.yaml`. `check` must say all
can run.

Same passes for every point. Then the runner (if allowed) and `wait` in
the background. A study's completed folder exists from the moment it
starts; trust only `status: done` in its `result.json`.

### 4. Fit

```
python .claude/skills/purcell-filter-via-g-from-anticrossing/fit_anticrossing.py <project> <id> ... \
    --var design_var_length_resonator_RF<g> --near <f_RO in Hz> --g-target <Hz> \
    --plot <campaign>/g_sweep_<n>.png --json <campaign>/g_sweep_<n>.json
```

It takes the two modes nearest `--near` (safer than dropping the lowest:
spurious modes), fits the splitting itself by least squares, and prints
Lc, g with its uncertainty, the slope, the noise, and the bound any
single point puts on g (`g <= d_min / 2`), and the pair's mean
frequency at the crossing. Points still running are skipped and named.
The step-1 solve can be given as a seventh, far point.

**Trust it only when it says so** (exit 0): Lc inside the window with at
least two points on each side, and no measured splitting clearly below
the fitted 2g. Exit 3: shift the window to the fitted Lc and sweep
**once** more -- never an open-ended search. Quote g with its
uncertainty; a g whose uncertainty is larger than the tolerance is not
on target, whatever its value.

### 5. Correct the coupling capacitance: a Q3D inner loop

**Skip this step when g is on target** within the agreed tolerance and
its uncertainty (V10 RF1: +3.1% ± 3.1% as designed); go to step 6.

For a small correction of a capacitor whose g follows the tuned
variable in proportion, the direct step is enough and needs no Q3D
(V10: g ∝ coupling length, exponent 1.06 ± 0.14 over 90-132 um):
`L_new = L0 * g_target / g_sweep`, written to the campaign store, then
5c. Use the Q3D loop when the variable does not act in proportion (a
gap, a finger count) or the step is large.

The sweep is the truth for g but costs hours; a Q3D capacitance matrix
costs minutes and gets the *relative* change right. Q3D's absolute g is
off (V10: ~40% low), so calibrate it on the sweep:

```
Cg_target = Cg(L0) * g_target / g_sweep(L0)
```

with L0 the coupling length the trusted sweep ran with.

**5a. Calibrate.** Queue the Q3D study once at L0 (simulation only: every
target off). Read the matrix:

```
python .claude/skills/purcell-filter-via-g-from-anticrossing/read_cap_matrix.py <completed folder>
python .claude/skills/purcell-filter-via-g-from-anticrossing/read_cap_matrix.py <completed folder> \
    --pair <readout net> <filter net> --g-sweep <Hz> --g-target <Hz>
```

Pick the nets: ground has the largest self-capacitance (it may be named
after a qubit pad shorted to it: V10 `comb_0_name_qubit_1_`); the
readout's net carries the qubit comb it is wired to (V10
`comb_3_name_qubit_1_`); the filter's is the tap capacitor's inner pad
(V10 `inner_pad_1RF_ref_line_1`). Mutual entries are negative (Maxwell
form): keep the sign. The second call prints `Cg_target`.

**5b. Tune.** Queue the Q3D study again with an explicit capacitance
target in its `opt_targets.yaml`:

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

and the goal `<A>_to_<B>_capacitance: <Cg_target>` (fF; names sorted, as
QDO's `param_capacitance`). The sequencer only accepts a parameter
target the project has: if it lacks this one, add it to the project's
parameter targets (tell the person: it is a code change, and studies
after it record a new code version), then set the calibrated value in
the study's own `parameter_targets.yaml`.

`settings: {iterations: 4}`, `checks: [converged]`, `save: true`: it
writes the coupling length to the campaign store only when Cg is on
target. The constraint is the clamp that keeps a bad step from breaking
the capacitor (V10 once got a 3 um capacitor from an unbracketed g).

**5c. Confirm with a sweep** around the last Lc (it moves little: V10
8226.6 -> 8223.4 um). Within tolerance: done.

**When the sweep disagrees with Q3D.** First suspect the sweeps: two
of them, each good to 3-10%, cannot measure how g follows C. (V10's
first run read "Cg -11.7%, g -32%" from two noisy sweeps; three clean
ones gave g ∝ Cg^1.25±0.16, proportional within the errors, and Q3D's
lumped g 25-32% low with a factor drifting from 1.33 to 1.46 over 90-132
um.) Recalibrate `Cg_target` on the latest trusted sweep and run 5b and
5c once more; a proportional step of 20% leaves a few %. If g is still
off after that, stop and report both sweeps with their uncertainties.
Write a value worked out outside a study only with
`campaign set <c> NAME=VALUE --why "..."`: it refuses a name the store
does not have or a value of another dimension, and records who and why
in `design_variables.meta.json`.

### 6. Place the filter

From the last trusted fit: the filter's length for the bare detuning
`Delta = f_RO - f_RF` is

```
L_RF = Lc + Delta / s
```

(f falls with L: a filter below the readout is longer than Lc). Write it
to the campaign store with `campaign set` (as above). Optionally confirm
with one coupled run at `L_RF`: the pair should sit at
`mean ± sqrt((Delta/2)**2 + g**2)` (V10's `PARAM_TARGETS_DRESSED`).

### 7. Report

In the campaign `README.md`: the sweeps (study ids, the fit's table, g ±
error, Lc), the Q3D rounds (Cg, target, the coupling lengths), the final
`coupl_length_RO_RF` and `length_resonator_RF` and which were written by
hand, and studies left on hold. Send the plots to the person. Promote
the campaign (`campaign promote`) only when the person says so.
