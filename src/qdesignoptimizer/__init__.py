"""Quantum design optimizer package for automating the design of superconducting circuits."""

import importlib.metadata as im

__version__ = im.version(__package__)

# Scripts and notebooks from before the orchestrator was renamed import it by
# its older name (see orchestrator/engine/older_names.py).
from .orchestrator.engine import older_names as _older_names  # noqa: E402

_older_names.install()
