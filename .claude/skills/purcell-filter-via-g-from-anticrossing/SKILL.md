---
name: purcell-filter-via-g-from-anticrossing
description: Tune up a Purcell filter's coupling g via the g anticrossing, with the QDO simulation orchestrator -- measure the readout-filter coupling g with one sweep study of the filter's length through the anticrossing with the readout (the anticrossing analysis fits it), correct the coupling (a direct proportional step, or a Q3D capacitance study whose goal is computed from the sweep), and place the filter's bare frequency from the crossing. Use when asked to tune up, check or reproduce a Purcell filter, find g between a readout resonator and its filter, or measure an anticrossing.
---

# Purcell filter tune-up: g from the anticrossing

A readout resonator (RO) and its Purcell filter (RF) are two coupled
resonators. Their bare frequencies cannot be trusted from studies of each
alone (each grounds or opens the other's side of the coupling capacitor;
the filter can sit ~100 MHz away from its bare study in the coupled
model), and the coupled eigenmode solve reports the two **dressed** modes.
So:

> Sweep the filter's length L through the crossing with the readout, in
> the coupled model. The pair is split by
> `splitting(L) = sqrt(s**2 (L - Lc)**2 + (2g)**2)`.
> Its minimum gives **g**, its centre the **crossing length Lc** (where
> the filter's bare frequency equals the readout's in the real geometry).

The orchestrator does the sweep and the fit: one **sweep study** with the
**`anticrossing` analysis** (the guide's "Sweep studies" and "Analyses").
The numbers quoted below as typical come from one chip's tune-up; treat
them as orders of magnitude.

## Before you start

1. Run `python -m qdesignoptimizer.orchestrator guide` and follow it, and
   the project's `CLAUDE.md`. Commands below are
   `python -m qdesignoptimizer.orchestrator <chip folder> <command>`, with
   `--by claude` and `--why "..."` on every `add`. `<B>.ro_rf` stands for
   the study key `check-templates` lists (e.g. `B1.ro_rf`).
2. Work in a **campaign** (`campaign new <name> --question "..."`), so
   nothing reaches the project's store until the person promotes it. Log
   every step in its `README.md`.
3. Know, for the branch: the swept variable (the filter's length), the
   coupling variable (the RO-RF capacitor's length), and the targets: g,
   the readout frequency, the bare detuning `Delta = f_RO - f_RF`. g needs
   a parameter target (`RO<g>_RF<g>_g`) with a spec giving its unit and
   tolerance (`{"tolerance": 0.05, "unit": "Hz"}`); if the project has
   none, ask the person to add it (it is their code).
4. kappa of the filter (its coupling to the feedline) is a separate
   tune-up. Skip it when the person says it is correct.
5. **Cost**: a coupled solve is typically 20-30 min (4 modes, 15 passes),
   a sweep of eight 3-4 h, a Q3D study a few minutes. A full tune-up is
   1-3 sweeps. Say so before queueing, and agree on a budget.

## The two studies

Make them as ministudy templates from the chip's own study functions when
it has them, in a small script:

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
the readout (leaving the qubit out shifts g and the readout). No ports.
Enough passes for g to settle (15 in the reference tune-up), with
`delta_f: 1e-6` so every point runs all of them.

- **Modes: one more than you expect.** A spurious mode with no junction
  participation can take a slot, and then the filter is never solved.
  QDO names the solved modes by sorting their target frequencies, so list
  a dummy (`spare_1`) in the MiniStudy's modes and give it a study-local
  target where the spurious mode sits (`spare_1_freq: 4.9e9` in the
  study's `parameter_targets.yaml`). It is measured, never judged. Check
  the first point's modes in `points.json` once it has solved.
- **Terminations**: every cut grounded except the filter's feedline-side
  pin, left open on purpose (no feedline drawn; kappa does not matter
  for g). The study check refuses an open cut unless listed:

  ```yaml
  extra:
    deliberate_open_cuts: [[<tap capacitor>, pin_c]]
  ```

**Q3D study (`B<g>_ro_rf_cap`)**, for step 5b: a capacitance-matrix study
(`run_capacitance_studies_only: true`) of the same components at the same
lengths.

- `CapacitanceMatrixStudy` has no `hfss_wire_bond_*` arguments: drop them
  if the chip's function passes them.
- Set `render_qiskit_metal_kwargs: {capacitance_or_surface_p_ratio: true}`:
  without it the default wire bonds span the meanders and Q3D Analyze
  fails (COM error).
- It reports only the capacitances its opt targets name (5b), so it needs
  one for the coupling capacitance, in the project's `opt_targets/` or the
  template's own `opt_targets:` list.

## Steps

### 1. Find the crossing with one coupled solve

The bare studies only give a first guess: `Lc0 = L * f_RF / f_RO`. Do not
sweep around it: a window around `Lc0` can miss the crossing altogether
(by 115 um in the reference tune-up).

Run **one coupled solve at `Lc0`** (`add <B>.ro_rf --simulation-only
--values one.json`). From its pair (the two modes nearest the readout's
frequency), their splitting `d`, and the slope `s` (start from f/L):

```
Lc ≈ Lc0 ± sqrt(d**2 - (2 g_target)**2) / s
```

the sign towards the filter-like mode's side (filter mode above the
readout: the filter is too short, so +). Modes are labelled in frequency
order, so the names do not say which is which: the readout-like mode has
the larger junction participation. This is an estimate, good to a few
tens of um.

### 2. Size the window

g is set by the points near Lc, the slope by the far ones, and the
sweep's own error on g must be below the project's tolerance. Use
**eight** points: six within `±1.5 g/s` of Lc (about ±0.25, ±0.75 and
±1.5 g/s) and one at each end at `±4 g/s`. Six points gave an error too
close to a 5% tolerance; badly placed points gave 6-10%. A g whose error
exceeds the tolerance is *unresolved*, not on target: add points near Lc.

### The whole tune-up as one loop

Steps 3-6 with the direct step (5a) can run as one **loop** (the guide's
"Loops"): a file in the chip's `study_sequences/`, e.g.
`tune_g_B<g>.yaml`:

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

`RO<g>_RF<g>_delta` must be a parameter target with unit Hz (the person
adds it). Queue it with `sequence tune_g_B<g> --by claude --why "..."`
(it becomes `L01`) and follow it with `loop L01`; its buttons are the
person's. **This loop has not run in Ansys** (only a small Q3D loop has;
the sweep and its fit are tested on a mocked anticrossing only): watch
the first round's `points.json` and plot before it steps.

### 3. Queue one sweep study

The analysis, in a file `anticrossing.yaml`:

```yaml
function: qdesignoptimizer.orchestrator.analyses:anticrossing
args: {var: design_var_length_resonator_RF<g>, near: <f_RO in Hz>, output: RO<g>_RF<g>_g}
```

the sweep, in a file `sweep.json` (each length with its unit):

```json
{"sweep": {"design_var_length_resonator_RF<g>": ["<L1>um", "...", "<L8>um"]}}
```

and the study:

```
add <B>.ro_rf --campaign <c> --simulation-only --analysis anticrossing.yaml --settings @sweep.json --by claude --why "g sweep <n>: 8 points around Lc <Lc> um"
```

To sweep at another coupling length without touching the store, pass it
as the study's own design value (`--values one.json`). `check` must say
all can run.

### 4. Read the fit

The study's `result.json` has, under `values`: `RO<g>_RF<g>_g` (Hz, with
its error), `Lc`, `slope`, `f0` (the pair's mean at the crossing) and
`bracketed`; under `judged`, g against its target; and the plot
`anticrossing.png`. `points.json` has every point.

- **Trust it only when the crossing is bracketed** (Lc inside the window,
  two or more points on each side). Otherwise the study *failed* with
  "not bracketed", and its `retry_with` is the same window re-centred on
  the fitted Lc: `requeue` it, `park` the copy, `write` that window into
  its `job.yaml`, `unpark` -- **once**, never an open-ended search.
- Quote g with its error. A g whose error is larger than the tolerance is
  not on target, whatever its value.
- Another fit of the same points needs no solve:
  `reanalyse <id> --analysis other.yaml`.

### 5. Correct the coupling

**Skip this step when g is on target** within the tolerance and its
error; go to step 6.

**5a. The direct step**, for a small correction of a capacitor whose g
follows the coupling length in proportion:
`L_new = L0 * g_target / g_sweep`, written with
`campaign set <c> <coupling variable>=<L_new>um --why "..."`, then a new
sweep (step 3) around the last Lc.

**5b. The Q3D correction**, where the variable does not act in proportion
(a gap, a finger count) or the step is large. The sweep is the truth for
g but costs hours; Q3D costs minutes and gets the *relative* change right
(its absolute g can be 25-30% low). So the goal is set relative to the
measured state, with studies that read each other by id (`r['<id>']`).
All use the same design values as the sweep.

0. One Q3D run of `<B>.ro_rf_cap` (`--simulation-only`) to find the nets:
   `read_cap_matrix.py <completed folder>`, beside this file, prints the
   matrices. Ground has the largest self-capacitance and may carry the
   name of a pad shorted to it; the readout's net may carry the name of
   the qubit comb it is wired to. Then write the opt target (below) and
   run `check-templates`.
1. `add <B>.ro_rf_cap --campaign <c> --simulation-only --needs <sweep id> --by claude --why "C_old for the g correction"`
   -- its id is `<q3d id>`: the coupling capacitance as the design stands.
2. `add <B>.ro_rf_cap --campaign <c> --hold --needs <sweep id> --needs <q3d id> --settings @iter4.json --by claude --why "g correction via Q3D"`
   (`iter4.json`: `{"iterations": 4}`) -- its id is `<correct id>`. On
   hold so it cannot start half written: `write <correct id> job.yaml`
   with `checks: [on_target]` and `save: true`; `write <correct id>
   parameter_targets.yaml` with

   ```yaml
   <A>_to_<B>_capacitance: "=r['<q3d id>']['<A>_to_<B>_capacitance'] * p['RO<g>_RF<g>_g'] / r['<sweep id>']['RO<g>_RF<g>_g']"
   ```

   (the two nets in alphabetical order); `write <correct id>
   opt_targets.yaml` with the capacitance target's `active: false` taken
   out. Then `unpark <correct id>`.

The goal `C_goal = C_old * g_target / g_measured` is filled in when the
study starts, and ANMod converges on it. Its opt target:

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

Keep the constraint: it stops a bad step (from an unbracketed g, say)
from breaking the capacitor.

**5c. Confirm with a sweep** around the last Lc (it moves little).

**When the sweep disagrees with the correction**, first suspect the
sweeps: two of them, each good to 3-10%, cannot measure how g follows C.
Correct once more from the latest trusted sweep. If g is still off after
that, stop and report both sweeps with their errors.

### 6. Place the filter

From the last trusted fit, the filter's length for the bare detuning is

```
L_RF = Lc + Delta / s
```

(f falls with L: a filter below the readout is longer than Lc). Write it
with `campaign set <c> <filter length variable>=<L_RF>um --why "Lc +
Delta/s from <sweep id>"`. Optionally confirm with one coupled run at
`L_RF`: the pair should sit at `mean ± sqrt((Delta/2)**2 + g**2)`.

### 7. Report

In the campaign `README.md`: the sweeps (study ids, g ± error, Lc, the
judged line), any correction (the goal, the coupling lengths), the final
coupling and filter lengths and how each was written, and studies left on
hold. Show the `anticrossing.png` plots to the person. Promote the
campaign only when the person says so.
