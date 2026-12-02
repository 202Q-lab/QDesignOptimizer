# Changelog

All notable changes to this project will be documented in this file.


## [Unreleased]

### Added
- Scattering parameter studies, which extract the kappa of a resonator by fitting a driven-modal
  simulation (`ScatteringParametersStudy`, set through `MiniStudy.scattering_parameters_studies`)
- `hfss_wire_bond_size`, `hfss_wire_bond_offset` and `hfss_wire_bond_threshold` options for
  `CapacitanceMatrixStudy`

### Changed
- **The default wire bonds are smaller, which changes the simulated geometry.** The wire bond span
  is `hfss_wire_bond_size * (trace_width + 2 * trace_gap)`. Wide bonds intersect each other on
  tightly folded meanders, which HFSS refuses to solve.
  - `MiniStudy` (eigenmode): the default `hfss_wire_bond_size` is 2 instead of 3. Set
    `hfss_wire_bond_size=3` to reproduce earlier results.
  - `CapacitanceMatrixStudy`: the defaults are size 2 and threshold `"300um"` instead of size 5 and
    `"400um"`. Set `hfss_wire_bond_size=5, hfss_wire_bond_threshold="400um"` to reproduce earlier
    results.
- The default `minimization_tol` is 1e-17 instead of 1e-12


## [0.2.0] - 2026-07-08

### Added
- Support and example for partitioning the simulations of designs

### Fixed
- Two windows opening for EPR analysis
- missing _ in hardcoded capacitance names in targets

### Changed
- Updated and extended examples used in the publication https://iopscience.iop.org/article/10.1088/2058-9565/ae7ab6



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
