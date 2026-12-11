.. _orchestrator:

Simulation orchestrator
=======================

``qdesignoptimizer.orchestrator`` queues QDO studies and runs them one at a
time, writing tuned design variables back between them. Besides single
studies it runs study sequences, sweeps of a design variable with an
analysis of the points, and loops that repeat a set of studies until a
result is on target; it reports what was run. This page is
``tutorials/example_simulation_orchestrator/README.md``; the example
projects it describes are in that folder of the repository.

.. mdinclude:: ../../tutorials/example_simulation_orchestrator/README.md
