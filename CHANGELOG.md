# Changelog

All notable changes to this project will be documented in this file.


## [Unreleased]

### Added
- `max_step_fraction` for `ANModOptimizer` and `DesignAnalysis`, which limits how far a design
  variable can move in one optimization step, as a fraction of its allowed range. It keeps one step
  inside the region where the approximate model is valid. The default `None` changes nothing.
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

### Changed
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
- `pywin32` is a dependency on Windows. pyEPR needs it to connect to Ansys, but it was only installed
  through other packages, whose current releases no longer require it. An installation with pip
  alone could therefore not connect to Ansys.
- `DesignAnalysis` only activated its eigenmode design in Ansys once. From the second iteration, the
  eigenmode step therefore solved the design of a capacitance study if the `MiniStudy` had one, and
  the run moved to another project if one was opened in Ansys meanwhile.
- Custom air bridges (`get_air_bridge_coordinates`) were drawn 1000 times too large and far outside
  the chip in the eigenmode simulation, since their coordinates in mm were read as metres. They are
  now also perfect conductors, since the aluminum of HFSS is not superconducting and would add a
  loss to the modes.
- Surface participation studies crashed while the screen of the computer was locked, since they copied
  the metal through the Windows clipboard
- The same design gave another mesh, and therefore other results, in each new Python session, since the
  gaps were cut out of the ground plane in a random order. They are now cut in alphabetical order.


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
