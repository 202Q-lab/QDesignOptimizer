.. _qickstart:

==============
QDO QuickStart
==============
This quick start guide takes the example of a single transmon-resonator system to exemplify the setup of the optimization project. Based on this concept more complex optimization problems can be constructed.

Installation
============
For the installation we refer back to the installation guide :ref:`installation`.

Project structure
=================
Every optimization project requires a set of files defining the optimization problem:

.. code-block::

    project_root/
    ├── design_variables.json
    ├── design.py
    ├── main.ipynb
    ├── mini_studies.py
    ├── names.py
    ├── optimization_targets.py
    ├── parameter_targets.py
    ├── plot_settings.py

Hereafter, we will refer to each file individually and highlight the important concepts to set up the project.

Project setup
=============

Mode Names and Component Names
------------------------------
| For the success of the optimization it is essential that the user uses the correct references for modes and QComponents of the design throughout the project folder. To assist with and streamline the naming, we suggest a naming convention and introduce utility functions. A collection of common Qiskit Metal component names can be directly called from ``utils.names_qiskit_components`` or custom-made in the project file ``names.py``. Note that the user does not need to follow the recommended naming convention.
| For mode names, which are used in the ``mini_studies.py`` and ``optimization_targets.py``, we suggest a naming convention of the form ``mode_name_identifier`` composed by the convenience function ``mode(mode_type, identifier)`` in ``utils.names_parameters.py``, for example ``qubit_1``. The mode type can for example be ``resonator``, ``qubit``, ``cavity``, or ``coupler``. As an identifier we suggest a count of the component group or of the component in a group of components.
| For Qiskit Metal component names, which are used in ``mini_studies.py`` and ``design.py``, we suggest a naming convention of the form ``name_identifier``, for example ``name_qubit_1`` or ``name_tee_1``. The identifier can refer to mode name such as ``qubit_1`` or ``resonator_1``.


Design Variable Names and Values
--------------------------------
| Design variable names are string identifiers (for geometric lengths, Josephson junction inductances etc.) specified in the Qiskit Metal design. The design variables can be varied by the optimizer during the optimization to reach the target parameters. For the design variable names we suggest a naming convention of the form ``design_var_`` followed by an identifier which indicates what the design variable controls, for example ``design_var_length_resonator_1``. A collection of common design variable names can be directly called from ``utils.names_design_variables.py``. User specific component names can be added in and called from ``names.py`` in the project folder.
| To render the Qiskit Metal design, the user must provide initial values based on a sensible guess for all design variables, which by convention are written in ``design_variables.json`` in the project folder and provided to the optimizer. Also here it is important that the design variables used in the ``.json`` file and in the ``optimization_targets.py`` file and in the ``design.py`` files match, such that the optimizer can automatically read and update them.

Design
------
| The user-specified Qiskit Metal design can be created as usual following the Qiskit Metal guideline using general or custom-made circuit components. Any dimension of a component which should be varied during the optimization must be provided as a design variable identifier.
| As a minimal example we can look at the definition of a ``RouteMeander`` resonator. In this example, we show that the design variable substitutes the otherwise commonly static design definition for the total resonator length.

.. code-block:: python

    import design_variable_names as u
    from qiskit_metal.qlibrary.tlines.meandered import RouteMeander

    resonator_options = dict(
        total_length=n.design_var_length(resonator),
        trace_width='20um',
        trace_gap='20um',
    )

    RouteMeander(design, n.name_mode(resonator), options=resonator_options)

Finally, the design can be instantiated by the ``create_chip_base`` method and rendered with the components and the design variables. A wrapper function (by convention called ``render_qiskit_metal_design``), must be created such that it can be passed into the optimizer. A minimal example looks like this:

.. code-block:: python

    import names as n
    from design import render_qiskit_metal_design
    from qdesignoptimizer.utils.chip_generation import create_chip_base, ChipType

    chip_type = ChipType(size_x="10mm", size_y="10mm", size_z="-300um", material="silicon")
    design, gui = create_chip_base(n.CHIP_NAME, chip_type, open_gui=True, design_variables_file="my_design_variables.json")

    def render_qiskit_metal_design(design, gui):
        d.add_transmon_plus_resonator(design, group=n.NBR_1)

        gui.rebuild()
        gui.autoscale()

    render_qiskit_metal_design(design, gui)

.. _opttarget:

Optimization Target
--------------------
| The optimization target ``OptTarget`` is a required core component of the qdesignoptimizer. It relates the parameter target (e.g. frequency, kappa, capacitance, or Purcell limited T1) with the involved modes (e.g. ``resonator`` or ``qubit``), the design variable (e.g. ``design_var_length_resonator_1``) and the physical relation used during optimization (e.g. ``1/design_var_length_resonator_1`` in case of the resonator frequency).
| One ``OptTarget`` must be created for each target parameter the user wants to optimize for. The names of the involved eigenmodes and parameter names are by convention called from ``names.py`` in the project folder.
| The full class documentation can be found in src/qdesignoptimizer/design_analysis_types.py.
| A minimal example for the resonator length can look like this:

.. code-block:: python

    from qdesignoptimizer.design_analysis_types import OptTarget
    import design_constants as dc
    import design_variable_names as u
    def get_opt_target_res_freq_via_length(
        resonator: Mode,
        design_var_res_length: Callable = n.design_var_length,
        ) -> OptTarget:

    return OptTarget(
        target_param_type=n.FREQ,
        involved_modes=[resonator],
        design_var=design_var_res_length(resonator),
        design_var_constraint={"larger_than": "500um", "smaller_than": "15000um"},
        prop_to=lambda p, v: 1 / v[design_var_res_length(resonator)],
        independent_target=True,
    )

More involved and dependent physical relations can be formulated using parameters ``p`` and design variables ``v`` in the proportionality statement of the ``OptTarget``. An example for a more detailed relation can be formulated for the nonlinear parameter :math:`\chi`:

.. code:: python

    prop_to = lambda p, v: np.abs(v[design_var_res_qb_coupl_length(resonator, qubit)] / v[design_var_qubit_width(qubit)] * p[param_nonlin(qubit, qubit)] / (p[param(qubit, FREQ)] - p[param(resonator, FREQ)] - p[param_nonlin(qubit, qubit)] ))

.. caution:: Ensure that the units of the design variable match the unit of the constraint in the optimization target and the parameters in the proportionality statement prop_to. For consistency we suggest to use the units :math:`um` for measures of length, :math:`nH` for inductances and :math:`fF` for capacitances.

.. _relationtable:

Physical relation
-----------------

One strength of the qdesignoptimizer arises from the integration of physical relations between the design variable and the parameter targets, which boosts the efficiency of the optimization. Note that the ``OptTarget`` only requires an expression which is proportional to the target quantity, since it only uses relative values in the update step. Hence, the user only needs to provide the part of the function which varies and to the level of detail which is known to the user. The more accurate the user specified model is, the faster and more robust the optimizer will be. The table below contains an example set of suggested physical relations for the optimization targets for Hamiltonian and dissipative parameters in a dispersively coupled qubit-resonator cQED system.:

.. list-table::
   :header-rows: 1
   :widths: 20 15 25 20 15

   * - **Quantity**
     - **Symbol**
     - **Proportional to**
     - **Design variable**
     - **Independence**
   * - Resonator frequency
     - :math:`f_{res}`
     - :math:`1 / l_{res}`
     - :math:`l_{res}`
     - True
   * - Qubit frequency
     - :math:`f_{qb}`
     - :math:`1 / \sqrt{L_{J,qb} \cdot w_{qb}}`
     - :math:`L_{qb}, w_{qb}`
     - False
   * - Anharmonicity
     - :math:`\alpha`
     - :math:`1 / w_{qb}`
     - :math:`w_{qb}`
     - True
   * - Dispersive shift
     - :math:`\chi`
     - :math:`w_{res-qb} \cdot \alpha / (f_{qb}-f_{res}-\alpha)`
     - :math:`w_{res-qb}`
     - False
   * - Resonator decay rate
     - :math:`\kappa_{res}`
     - :math:`l_{res-tl}`
     - :math:`l_{res-tl}`
     - True

.. caution::  An OptTarget can be marked as independent_target=True if the target only depends on a single design variable and not on any system parameter. This allows the optimizer to solve this OptTarget independently, making it faster and more robust. If the criterion of independence is not fulfilled, the OptTarget must be independent_target=False (as the default).

Parameter Targets
-----------------
| The parameter targets are specified in a ``dict`` per target parameter. Three types of parameter targets can be defined, (1) parameters ``param`` with mode and parameter type, (2) nonlinear parameters ``param_nonlin`` between two modes, and (3) capacitance targets ``param_capacitance`` between two component names. Note that the nonlinear parameters are self-Kerr or anharmonicity :math:`\alpha` and cross-Kerr or :math:`\chi` parameters. They follow the bosonic definition of Qiskit Metal.
| A minimal example of a single qubit-resonator system may look like this:

.. code-block:: python

    import names as n

    from qdesignoptimizer.utils.names_parameters import (
    param,
    param_capacitance,
    param_nonlin,
    )

    PARAM_TARGETS = {
        param(n.QUBIT_1, n.FREQ): 4e9,
        param(n.QUBIT_1, n.PURCELL_LIMIT_T1): 20e-3,
        param(n.RESONATOR_1, n.FREQ): 6e9,
        param(n.RESONATOR_1, n.KAPPA): 1e6,
        param_nonlin(n.QUBIT_1, n.QUBIT_1): 200e6,  # Qubit anharmonicity
        param_nonlin(n.QUBIT_1, n.RESONATOR_1): 1e6,  # Qubit resonator chi
        param_capacitance("prime_cpw_name_tee_1", "second_cpw_name_tee_1"): -3, # fF
    }

.. caution:: Make sure that all frequencies and rates are defined in units of Hz.

Mini Studies
------------
| The idea of a ``MiniStudy`` is to break down the quantum chip design into smaller problems which are more tractable to simulate on a classical computer, (un?)fortunately brute forcing quantum mechanics seems to be hard. However, if your chip design is not too large, you might be able to optimize your full chip design using a single ``MiniStudy``.
| The full class documentation can be found in src/qdesignoptimizer/design_analysis_types.py.
| Below is a minimal example for a mini study setup of a qubit-resonator system coupled to a transmission line.

.. code-block:: python

    import name as n
    from qdesignoptimizer.design_analysis_types import MiniStudy
    from qdesignoptimizer.utils.names_design_variables import junction_setup

    CONVERGENCE = dict(nbr_passes=7, delta_f=0.03)

    MiniStudy(
        qiskit_component_names=[
            n.name_mode(n.QUBIT_1),
            n.name_mode(n.RESONATOR_1),
            n.name_tee(n.NBR_1),
        ],
        port_list=[
            (n.name_tee(n.NBR_1), "prime_end", 50),
            (n.name_tee(n.NBR_1), "prime_start", 50),
        ],
        open_pins=[],
        modes=[n.QUBIT_1, n.RESONATOR_1],
        jj_setup={**junction_setup(n.QUBIT_1)},
        design_name="get_mini_study_qb_res",
        adjustment_rate=1,
        build_fine_mesh=False,
        **CONVERGENCE
        )

.. note:: HFSS returns the eigenmodes ordered from the lowest to the highest frequency. The ``DesignAnalysis`` identifies which of them is which mode by its fields, so the order of ``modes`` does not matter. A qubit is recognized by the energy in its junction (``junction_setup(mode)``) and a resonator by the current on its component, which must be named ``name_mode(mode)``. Modes which have neither of them are assigned in the order of their target frequencies.

.. caution:: Only the lowest ``len(modes)`` eigenmodes are simulated. If another resonance of the design, e.g. of the ground plane, takes the place of one of the ``modes``, the log warns that an eigenmode has little energy in the mode which it was assigned to.

Plot Settings
-------------
| To visualize the progress of the optimization, the evolution of the parameter targets can be plotted in a custom way.
| A minimal example looks like this:


.. code-block:: python

    from qdesignoptimizer.utils.sim_plot_progress import OptPltSet
    from qdesignoptimizer.utils.names_parameters import (
        param,
        param_capacitance,
        param_nonlin,
        )

    PLOT_SETTINGS = {
        "RES": [
            OptPltSet(n.ITERATION, param(n.RESONATOR_1, n.FREQ), y_label="RES Freq (Hz)"),
            OptPltSet(n.design_var_length(n.RESONATOR_1), param(n.RESONATOR_1, n.FREQ), y_label="RES Freq (Hz)"),
            OptPltSet(n.ITERATION, param(n.RESONATOR_1, n.KAPPA), y_label="RES Kappa (Hz)"),
            OptPltSet(n.ITERATION, param_nonlin(n.RESONATOR_1, n.RESONATOR_1), y_label="RES Kerr (Hz)"),
        ],
        "QUBIT": [
            OptPltSet(n.ITERATION, param(n.QUBIT_1, n.FREQ), y_label="QB Freq (Hz)"),
            OptPltSet(n.ITERATION, param_nonlin(n.QUBIT_1, n.QUBIT_1), y_label="QB Anharm. (Hz)"
            ),
        ],
        "COUPLINGS": [
            OptPltSet(n.ITERATION, param_nonlin(n.RESONATOR_1, n.QUBIT_1), y_label="RES-QB Chi (Hz)"),
        ],
    }

Optimization Workflow
---------------------
| Once the optimization problem has been set up, the user can start the optimization. We suggest breaking the entire optimization problem down into smaller optimization problems defined as mini studies of groups of Qiskit Metal components (e.g. a set of ``resonator``, ``qubit``, and ``feedline`` as a tile of a larger chip design). Subsequently, the user can optimize linking Qiskit Metal components between the groups that have been studied initially (e.g. ``qubit_1``, ``coupler``, ``qubit_2``).
| A minimal example can look like this:

.. code-block:: python

    # select MiniStudy
    MINI_STUDY_GROUP = n.NBR_1
    MINI_STUDY = ms.get_mini_study_qb_res(group=MINI_STUDY_GROUP)
    RENDER_QISKIT_METAL = lambda design: render_qiskit_metal_design(design, gui)

    # select OptTarget
    opt_targets = [get_opt_target_res_freq_via_length(branch)]

    # initialization
    design_analysis_state = DesignAnalysisState(
        design, RENDER_QISKIT_METAL, pt.PARAM_TARGETS
    )
    design_analysis = DesignAnalysis(
        design_analysis_state,
        mini_study=MINI_STUDY,
        opt_targets=opt_targets,
        save_path="out/" + CHIP_NAME + "_" + time.strftime("%Y%m%d-%H%M%S"),
        update_design_variables=False,
        plot_settings=ps.PLOT_SETTINGS,
    )

    # optimization
    nbr_iterations = 10
    group_passes = 14
    delta_f = 0.001
    for i in range(nbr_iterations):
        design_analysis.update_nbr_passes(group_passes)
        design_analysis.update_delta_f(delta_f)
        design_analysis.optimize_target({}, {})
        design_analysis.screenshot(gui=gui, run=i)


The optimizer outputs a ``.npy`` file with the target parameters and design variables evaluated after each iteration. In addition, the optimizer can output a new ``.json`` file with the updated design parameters and a snapshot of the Qiskit Metal gui to visually follow the progress. The user can also choose to update the initial ``design_variables.json`` file by running ``design_analysis.overwrite_parameters()``.

Surface participation ratio simulations
---------------------------------------
| The qdesignoptimizer computes surface participation ratios, which measure the fraction of a mode's electric field energy located at chip surfaces. This analysis is essential for understanding surface loss mechanisms in quantum devices, based on the pyEPR framework.
The surface participation ratio is defined as::

    p_surf = U_surf / U_E

where ``U_surf`` is the electric field energy at the surface interface and ``U_E`` is the total electric field energy of the mode.

The surface quality factor is calculated as::

    Qsurf = 1 / (p_surf × tan_delta_surf)

For participation ratio analysis, setting ``tan_delta_surf = 1`` makes the participation ratio equal to the inverse quality factor contribution.

Surface properties must be defined in the ``MiniStudy`` class using ``SurfaceProperties`` objects::

    surface_props = SurfaceProperties(
        interfaces=[interface1, interface2, ...],
        sheet_material="material_name",
        sheet_thickness=thickness_value
    )

Each interface requires an ``InterfaceProperties`` object::

    interface = InterfaceProperties(
        name="substrate_interface",           # Must match HFSS group names
        relative_permittivity=εr,
        loss_tangent=tan_δ,
        thickness=t_layer
    )

The analysis returns a dictionary containing:

* **Interface contributions**: Participation ratios for each defined surface
* **Junction contributions**: Inductive energy from Josephson junctions
* **Dielectric contributions**: Bulk dielectric loss contributions

This enables quantitative assessment of surface loss mechanisms and guides design optimization for improved coherence times.

Scattering parameter simulations
--------------------------------
| The kappa of a resonator can be obtained in three ways: from the quality factor of the eigenmode simulation, from a capacitance matrix simulation together with a model of the coupling (see the tutorial ``main_kappa_target_resonator``), or from a scattering parameter study. A scattering parameter study drives the design through its ports in an HFSS driven-modal simulation and fits the resonance in the simulated S-parameters, similar to how kappa is measured on a real chip. The tutorial ``main_kappa_scattering_analysis`` shows a complete example.

In each iteration, the ``DesignAnalysis`` runs a scattering parameter study after the eigenmode simulation:

1. The eigenmode simulation gives the frequency of the resonator (``component_of_interest``).
2. A driven-modal design named ``<design_name>_scattering`` with the same geometry is simulated in a frequency sweep of ``bandwidth`` GHz, with ``counts`` points, centred on that frequency. It starts from the mesh of the eigenmode simulation and refines it in ``passes`` adaptive passes.
3. The resonance is fitted with the circle fit of `resonator_tools <https://github.com/sebastianprobst/resonator_tools>`_: in reflection (S11) for one port, and as a notch in transmission (S21) for two ports.
4. The kappa of the resonator is ``fr / Ql``, the fitted resonance frequency divided by the loaded quality factor. It replaces the kappa of the earlier simulations in this iteration, so the optimization targets for the kappa of this mode use it.

A scattering parameter study is part of a ``MiniStudy``::

    from qdesignoptimizer.design_analysis_types import MiniStudy
    from qdesignoptimizer.sim_scattering_parameters import ScatteringParametersStudy

    components = [
        n.name_mode(n.QUBIT_1),
        n.name_mode(n.RESONATOR_1),
        n.name_tee(n.NBR_1),
    ]
    ports = [
        (n.name_tee(n.NBR_1), "prime_end", 50),
        (n.name_tee(n.NBR_1), "prime_start", 50),
    ]

    scattering_study = ScatteringParametersStudy(
        qiskit_component_names=components,
        open_pins=[],
        port_list=ports,
        component_of_interest=n.RESONATOR_1,
        passes=10,
        bandwidth=0.1,  # GHz
    )

    MiniStudy(
        qiskit_component_names=components,
        port_list=ports,
        open_pins=[],
        modes=[n.QUBIT_1, n.RESONATOR_1],
        jj_setup={**junction_setup(n.QUBIT_1)},
        design_name="get_mini_study_qb_res",
        scattering_parameters_studies=[scattering_study],
        **CONVERGENCE
        )

.. caution:: HFSS only reuses the mesh of the eigenmode simulation if both simulations have the same geometry. The components, ports, open pins, buffer widths and wire-bond options of the ``ScatteringParametersStudy`` must therefore be the same as those of its ``MiniStudy``. For the same reason, a ``MiniStudy`` with scattering parameter studies cannot have ``surface_properties``.

| Further rules: the ``component_of_interest`` must be one of the ``modes`` of the ``MiniStudy``, and the study needs one or two ports. Scattering parameter studies are skipped if the eigenmode simulation is not run, e.g. with ``run_capacitance_studies_only=True``.

**Settings**

* ``bandwidth``: The sweep should be several times wider than kappa, but it should not contain other resonances, since only one resonance is fitted.
* ``passes``: Number of adaptive passes of the driven-modal simulation (10 by default). The eigenmode simulation must also be converged, the tutorial recommends about 10 passes, since the sweep is centred on its frequency. Otherwise the resonance can be outside the sweep.
* ``counts``: Every adaptive pass stores the field solutions of the swept points on the scratch disk of Ansys. Fewer points need less disk space.
* ``fine_mesh_names`` and ``max_mesh_length``: Refine the mesh of the driven-modal simulation by hand, e.g. on the coupling structure which sets kappa.

**When the result is not trusted**

The fit is rejected, with a warning in the log, if it fails, if the fitted resonance is outside the sweep, or if it describes the data badly (coefficient of determination below ``MIN_FIT_R_SQUARED``). The kappa from the earlier simulations of this iteration is then kept, i.e. from the eigenmode simulation or, if the ``MiniStudy`` has one, from a capacitance matrix study. If the fitted kappa differs by more than a factor ``MAX_KAPPA_RATIO`` from that kappa, the log warns that the fitted resonance may belong to another mode.

**Results**

Each entry of ``design_analysis.optimization_results`` contains ``scattering_parameters_kappa``, a list of ``(param(mode, KAPPA), kappa)`` with kappa in Hz, and ``scattering_parameters_Sij``, a list of ``(mode, S-parameters)``. If ``plot_settings`` are given, the S-parameters are plotted after each iteration, and saved as png files with ``optimize_target(..., save_figures=True)``.
