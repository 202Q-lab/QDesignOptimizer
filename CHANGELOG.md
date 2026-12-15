# Changelog

All notable changes to this project will be documented in this file.


## [Unreleased]

### Added
- `qdesignoptimizer.orchestrator`: a queue of QDO studies run one at a time. A study is a
  folder of editable YAML files made from a project's MiniStudy and opt-target templates; one
  that ends on target writes its tuned design variables back for the next. With it come study
  sequences, loops (studies repeated until an output is on target), parameter sweeps, analyses
  of a study's results, campaigns with their own design variables and parameter targets, and
  reports (Markdown, PDF).
  Each study keeps the design code and package versions it ran with, and a value found
  before the design code changed is marked so. A study with a scattering parameters study
  keeps its S curve with the resonator fit over it, and its report shows the last one.
  A study keeps one folder for each simulation of its MiniStudy: `eigenmode/`,
  `capacitance/<k>/` and `scattering/<k>/`, `k` the study's place in the MiniStudy's list.
  Each has the model as Ansys drew it (`model_<n>.png`, turned as in the GDS file: x to the
  right, y up; for a scattering study the driven-modal model), how the solve converged, pass by
  pass, as a small SVG (`passes_<n>.svg`, numbers in `.json`), and, for the eigenmode solve,
  each mode's electric field (`<mode>_field_<n>.png`); the report shows the last iteration's.
  Each folder also says which simulation it is (`study.yaml`, also for one not run, and why),
  shows it as about to be solved (`preview.png`, built with each run's
  render arguments, as QDO renders it, when the project's `design()` takes `**render_kwargs`; a
  Q3D one without junctions, which Q3D does not model), keeps its numbers beside its pictures
  (`results_<n>.csv`, `chi_MHz_<n>.csv`, `matrix_fF_<n>.csv`, `result_<n>.json`: QDO's
  scattering fit and the kappa it used; units in the names) and notes each iteration started,
  done or abandoned and a file
  not saved (`notes.txt`); a retried iteration or a second `DesignAnalysis` of the same study
  numbers its files past those already there. QDO's scattering fit is one function,
  `fit_resonance`, which the orchestrator also calls to draw the fitted S curve.
  The study check refuses a capacitance study that grounds a conductor it names (a pin on it
  missing from `open_pins`), a scattering study whose components, pins, ports, buffer widths or
  wire bonds differ from its MiniStudy's (HFSS refuses the eigenmode's mesh for another model),
  and a surface participation study whose components render wire bonds; and the `mode_identity` check fails a study in which a junction
  participates more in another mode than its own.
  A Dash GUI (`qdo-orchestrator-gui`, or `python -m qdesignoptimizer.orchestrator.app`) and a CLI
  (`qdo-orchestrator`, or `python -m qdesignoptimizer.orchestrator`) drive it;
  `python -m qdesignoptimizer.orchestrator guide` prints how an agent works the queue.
- Tutorial `tutorials/example_simulation_orchestrator/`: a demo project that runs without Ansys,
  and the coupled-transmon and tunable-coupler chips set up for the orchestrator (with
  `Q1.qubit_resonator_scattering`, the kappa of `main_kappa_scattering_analysis.ipynb`).
- `qdesignoptimizer.estimation.initial_design`: first guesses of resonator lengths and junction
  inductances from the target frequencies; `estimation.junction`: a transmon's or SQUID's
  frequency from its junction's Ej, Lj or normal resistance.
- `DesignAnalysis(output_folder=...)` saves a picture of the model at every render in Ansys, each
  mode's field and how each solve converged, in one folder for each simulation.
- Scattering parameter studies, which extract the kappa of a resonator by fitting a driven-modal
  simulation (`ScatteringParametersStudy`, set through `MiniStudy.scattering_parameters_studies`).
  `MiniStudy` raises an error if they are combined with `surface_properties`, or if their
  `component_of_interest` is not one of its modes. The saved results of each iteration have the new
  keys `scattering_parameters_kappa` and `scattering_parameters_Sij`. The S-parameters make the file
  larger. See the tutorial `main_kappa_scattering_analysis`.
- New dependency `resonator-tools`, which fits the scattering parameters. It is needed by
  `DesignAnalysis` and `MiniStudy`, so existing environments need a new `poetry install`
  (or `pip install resonator-tools==2.1.0`)
- `hfss_wire_bond_size`, `hfss_wire_bond_offset` and `hfss_wire_bond_threshold` options for
  `CapacitanceMatrixStudy` and the decay studies based on it
- `close_ansys(sweep_recovery_files=True)` also deletes the recovery files of Ansys, which otherwise
  can block its next start
- The eigenmodes are identified by their fields, so that their results belong to the right mode even if
  the modes have another order in frequency than their targets. A qubit is recognized by the energy in
  its junction (`junction_setup(mode)`) and a resonator by the current on its component
  (`name_mode(mode)`). The eigenmode results have a new column `Mode` with the names. Modes without a
  junction or component of their own are still named in the order of their target frequencies.
- Warnings when the results of two modes may be mixed up: if the eigenmodes are a mixture of several
  modes, if the junction of a mode participates more in another mode, and if a scattering study gives a
  very different kappa than the earlier simulations of the iteration
- A study's output folder says more beside its numbers: whether each solve converged (`passes_<n>.json`,
  and `solves` and `unconverged` in the orchestrator's `result.json` and its message), the eigenmode
  setup read back from Ansys (`eigenmode/solver_setup_<n>.json`), a scattering study's solver setup,
  sweep step and a warning when the step is coarse against the fitted linewidth, and in a capacitance
  study's `result_<n>.json` its mode, the frequency it worked at beside the simulated one, and whether a
  scattering fit replaces its kappa. The orchestrator's `result.json` gives each output's unit, what
  each frequency and kappa name means, the capacitance study's kappa beside the one used, and why a
  simulation-only study ran one iteration. Field pictures are labelled with their mode and frequency.

### Changed
- New dependencies: `dash` (the orchestrator GUI) and `mistune` (its PDF reports).
- **The default wire bonds are smaller, which changes the simulated geometry.** The wire bond span
  is `hfss_wire_bond_size * (trace_width + 2 * trace_gap)`. Wide bonds intersect each other on
  tightly folded meanders, which HFSS refuses to solve.
  - `MiniStudy` (eigenmode): the default `hfss_wire_bond_size` is 2 instead of 3. Set
    `hfss_wire_bond_size=3` to reproduce earlier results.
  - `CapacitanceMatrixStudy` and the decay studies based on it: the defaults are size 2 and
    threshold `"300um"` instead of size 5 and `"400um"`. Set `hfss_wire_bond_size=5` and
    `hfss_wire_bond_threshold="400um"` to reproduce earlier results.
- `DesignAnalysis(plot_settings=None)` creates no figures at all, e.g. for automatic optimizations.
  Before, the figure of the EPR analysis was still created.
- The default `minimization_tol` is 1e-17 instead of 1e-12
- `DesignAnalysis.overwrite_parameters` updates the file which was passed to `create_chip_base` as
  `design_variables_file`, instead of always `design_variables.json`
- `close_ansys` closes the Ansys sessions opened by pyaedt properly before it kills the remaining
  Ansys processes

### Fixed
- `ANModOptimizer`: the minimization scales its variables, so that it no longer stops a few
  percent from the target.
- The orchestrator, found in review before its first release:
  a ministudy template with a chained study switched off (`active: false`) lost that study, its
  `{placeholders}` and its `=` values when its page was saved or a study was queued from it, and
  "Save as template" of a completed study wrote the filled-in values instead of its `=` values;
  a loop took an output whose error is not known (NaN, or declared and not given) as on target;
  a scattering study whose fit gave no kappa was judged on the eigenmode's kappa, and is now
  not judged (`scattering_unfitted`);
  a worker went on solving after its runner was killed, and now ends with it (Ansys is left
  alone, as with Stop now);
  `sys.exit()` in a project's code ended the runner instead of failing the study;
  a worker that ended or hung while loading its project hung its caller
  (`QDO_WORKER_START_TIMEOUT`, 900 s);
  a study's key could name a folder outside its project (`proj/../x`, `D:x`), and the GUI
  answered requests sent in another site's name: it now answers this computer's own pages only,
  unless `HOST` is set;
  the edit lease lasts 150 s instead of 15 s, since a browser tab in the background polls only
  about once a minute and the runner started a study that was still open in Edit;
  a study left claimed by a runner that died made Start say the queue is empty;
  a study given back by the runner could lose its place in the queue;
  a damaged `order.json` or `.editing.json` stopped the runner;
  a loop's step that is not a finite number was written as pending and failed every Resume, and
  `campaign set` took one; `abs()`, `sqrt(4, 5)` and a `set:` that is not a mapping gave a
  traceback; `µm` and `µs` were refused in an expression;
  Start said "runner started" for a runner that ended at once, whose reason was only in
  `launch.log`; the log pane read the whole log every two seconds;
  a Q3D solve was said to have converged when only its last pass was within the limit (Q3D
  wants two in a row); saving a convergence plot switched matplotlib to the Agg backend, so a
  notebook with `output_folder` showed no more figures; two reports written within one second
  shared a folder; `wait` and `add --settings` gave exit code 1 for invalid input instead of 2;
  text such as `å`, `µ` or `→` was written to YAML files as escapes (`\xE4`) and is now written
  as itself, in UTF-8; a solve's `passes_<n>.json` or `result_<n>.json` that was not as expected
  failed a solved study, and those of an abandoned iteration could be read as the last one's; a
  design variables file saved with a syntax error was read again for 5 s each time; saving the
  modes was not atomic and wrote `kind: transmon` for a mode that had only a `role`.
- Tutorial `examples_coupled_transmon_chip`: the capacitance study of a readout resonator's kappa
  (`main_kappa_target_resonator.ipynb`) treated the half-wave resonators as quarter-wave ones and
  gave twice their kappa.
- `pywin32` is a dependency on Windows. pyEPR needs it to connect to Ansys, but it was only installed
  through other packages, whose current releases no longer require it. An installation with pip
  alone could therefore not connect to Ansys.
- `DesignAnalysis` only activated its eigenmode design in Ansys once. From the second iteration, the
  eigenmode step therefore solved the design of a capacitance study if the `MiniStudy` had one, and
  the run moved to another project if one was opened in Ansys meanwhile. Partitioned designs, whose
  MiniStudies take turns in one Ansys project, each solve their own eigenmode design.
- Custom air bridges (`get_air_bridge_coordinates`) were drawn 1000 times too large and far outside
  the chip in the eigenmode simulation, since their coordinates in mm were read as metres. They are
  now also perfect conductors, since the aluminum of HFSS is not superconducting and would add a
  loss to the modes.
- Surface participation studies crashed while the screen of the computer was locked, since they copied
  the metal through the Windows clipboard
- The same design gave another mesh, and therefore other results, in each new Python session, since the
  gaps were cut out of the ground plane in a random order. They are now cut in alphabetical order.
- A simulation-only study drew an empty `convergence.png`; its saved `preview.txt` said two different
  things about the design variables it was drawn with; qiskit-metal's warnings (the GDS export's) were
  missing from `study.log`
- The orchestrator's checks: a port's impedance written as 50 or 50.0 no longer counts as another model;
  the surface check no longer refuses a study whose render arguments the project's `design()` cannot
  take; wire bonds given as the text "False" are refused, as the solve refuses them. A `study.yaml`
  written by an older version no longer gets a note each iteration for the keys it lacks.


## [0.2.0] - 2026-10-07

### Added
- Support and example for partitioning the simulations of designs

### Fixed
- Two windows opening for EPR analysis
- missing _ in hardcoded capacitance names in targets
- **GUI no longer crashes on startup** (and, in Jupyter, no longer kills the kernel) when
  calling `MetalGUI(design)` / `create_chip_base(open_gui=True)`. The bug was upstream in
  Quantum Metal: persisted Qt window state saved to `HKCU\Software\QiskitMetal\MainWindow`
  could hand `restoreState()` an inconsistent widget tree that faulted at first paint. Fixed by
  raising the `quantum-metal` floor to 0.8.1, which contains the upstream fix
  (qiskit-metal #1048 / #1122). Machines already in a poisoned state need the persisted layout
  cleared once -- see the Troubleshooting section of the installation docs.

### Changed
- Updated and extended examples used in the publication https://iopscience.iop.org/article/10.1088/2058-9565/ae7ab6
- `quantum-metal` requirement raised from `>=0.7.4` to `>=0.8.1, <0.9`.
- `pyside6` capped at `<6.11`. Qt 6.11 is a known suspect for a remaining GUI crash on Windows
  machines with integrated GPUs, and Quantum Metal 0.8.1 is validated against the 6.10 series.
- `pyEPR-quantum` requirement raised from `>=1.0.0` to `>=1.0.1`, matching what
  `quantum-metal` 0.8.1 requires for its Ansys integration.
- The `quantum-metal` install command in the README, installation docs and CI workflows is now
  version-pinned instead of floating to the latest release on PyPI.
- `create_chip_base` imports `MetalGUI` lazily, so `open_gui=False` no longer requires a
  working Qt stack, and passes the intended state to `toggle_docks` explicitly rather than
  relying on a stateful toggle.

### Note on progress screenshots
Quantum Metal 0.8.0 added a die outline to the matplotlib viewer (`chip_outline`, on by
default) which participates in autoscaling. The `gui.autoscale()` + `gui.screenshot()` path
used by `DesignAnalysis.screenshot` was checked on 0.8.1 and still frames to the components,
so progress screenshots are unchanged. If a future release does reframe them to the whole
die, `renderer.options.chip_outline = False` restores the component framing.



## [0.1.0] - 2026-02-21

### Breaking Changes
- **Migrated from `qiskit-metal` to `quantum-metal`**
  - Users must recreate their virtual environment (not just update)
  - See migration guide in installation documentation
- **Updated GUI framework from PySide2 to PySide6 (6.10+)**
  - Import paths remain `qiskit_metal` for backward compatibility

### Changed
- Updated numpy compatibility for pyEPR
- Updated matplotlib, shapely, ipython, pandas, pyaedt and pyEPR dependencies
- Improved installation documentation

### Fixed
- Fixed pyEPR numpy compatibility issues

## [0.0.2]

### Added
- Two mode examples:
  - Example with a flux-tunable coupler
  - General example demonstrating the capabilities of the `anmod` method
- Surface participation ratio analysis
- Upload of publication data and scripts to the repository

### Changed
- Documentation improvements and edits
- Refactored `design_analysis` class into `design_analysis` and `anmod_optimizer`

### Fixed
- Prefixed Qiskit Metal components with `_` to enable surface participation ratio analysis

## [0.0.1]

### Added
- Initial public version of the `qdesignoptimizer`
