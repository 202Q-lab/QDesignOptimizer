"""The orchestrator's names from before it was renamed: still read.

Until December 2026 the orchestrator was called the sequencer: the package
``qdesignoptimizer.sequencer``, a project's adapter ``sequencer.py``, the
user's folder ``qdo_sequencer`` and the settings ``QDO_SEQUENCER_*``. What
was made then keeps working:

* an adapter that imports ``qdesignoptimizer.sequencer...``, and a study
  file that names an analysis ``qdesignoptimizer.sequencer.analyses:last``,
  get the orchestrator's own modules (the same objects, not copies);
* a folder whose adapter is ``sequencer.py`` opens;
* an existing ``qdo_sequencer`` folder stays the user's folder while
  there is no ``qdo_orchestrator`` one, so older and newer versions share
  its machine lock;
* a remembered project whose ``sequencer.py`` became ``orchestrator.py``
  opens;
* ``QDO_SEQUENCER_HOME``, ``..._AGENT`` and ``..._DEBUG`` are read when the
  ``QDO_ORCHESTRATOR_`` one is not set.

Nothing is written under the older names.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import os
import sys
import warnings
from pathlib import Path

NEW_PACKAGE = "qdesignoptimizer.orchestrator"
OLD_PACKAGE = "qdesignoptimizer.sequencer"
OLD_ADAPTER = "sequencer.py"
HOME = "qdo_orchestrator"
OLD_HOME = "qdo_sequencer"
_PREFIXES = ("QDO_ORCHESTRATOR_", "QDO_SEQUENCER_")


def env(name: str, default: str = "") -> str:
    """The setting ``QDO_ORCHESTRATOR_<name>``, else its older name."""
    for prefix in _PREFIXES:
        value = os.environ.get(prefix + name)
        if value:
            return value
    return default


def home_in(parent: Path) -> Path:
    """The user's folder under ``parent``: the older one while only it
    exists."""
    new, old = parent / HOME, parent / OLD_HOME
    if not new.exists() and old.is_dir():
        return old
    return new


def current(name: str) -> str:
    """A module or ``module:function`` of the older package, by its name
    now; any other name as it is."""
    text = str(name)
    if text == OLD_PACKAGE or text.startswith((OLD_PACKAGE + ".", OLD_PACKAGE + ":")):
        return NEW_PACKAGE + text[len(OLD_PACKAGE) :]
    return text


def adapter_now(ref: str) -> str:
    """A remembered ``sequencer.py`` that is gone, as the
    ``orchestrator.py`` beside it if there is one; else ``ref``."""
    path = Path(str(ref))
    if path.name == OLD_ADAPTER and not path.exists():
        newer = path.with_name("orchestrator.py")
        if newer.is_file():
            return str(newer)
    return str(ref)


class _OlderPackage(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Imports ``qdesignoptimizer.sequencer[.x]`` as the orchestrator's
    module of the same place."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname != OLD_PACKAGE and not fullname.startswith(OLD_PACKAGE + "."):
            return None
        new = current(fullname)
        if importlib.util.find_spec(new) is None:
            return None
        # An import error of the module itself is said as it is.
        module = importlib.import_module(new)
        spec = importlib.util.spec_from_loader(
            fullname, self, is_package=hasattr(module, "__path__")
        )
        if spec is not None:
            spec.loader_state = module.__spec__
        return spec

    def create_module(self, spec):
        new = current(spec.name)
        warnings.warn(f"{spec.name} is now called {new}", FutureWarning, stacklevel=2)
        return importlib.import_module(new)

    def exec_module(self, module):
        """The module ran under its own name already: it gets back its own
        spec, which Python replaced by the older name's."""
        own = getattr(module.__spec__, "loader_state", None)
        if own is not None:
            module.__spec__ = own


def install() -> None:
    """Let the older package name import (once per process).

    First in line: the older package's path is the orchestrator's folder,
    where Python's own finder would load each module a second time."""
    if not any(isinstance(f, _OlderPackage) for f in sys.meta_path):
        sys.meta_path.insert(0, _OlderPackage())
