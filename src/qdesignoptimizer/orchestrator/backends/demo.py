"""A demo backend: simulation-shaped studies, a 5 s sleep for a solve.

``FakeBackend`` with names that read like a design project -- per
resonator a ``frequency`` study (tunes its length) and a ``linewidth``
study (tunes its coupling length), and a "tune" study sequence per resonator
-- and every study taking ``SOLVE_SECONDS`` (5; the environment variable
``QDO_DEMO_SOLVE_SECONDS`` changes it) to "solve". Nothing is
simulated: a study proposes the value in its ``task.yaml``.

Used by ``tutorials/example_simulation_orchestrator/demo/``; see its README.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Iterable

from ..engine.backend import (
    Catalog,
    SequenceEntry,
    SequenceSpec,
    SubjectSpec,
    TaskSpec,
    Words,
)
from ..engine.sequence import load_sequence_dir
from .fake import FakeBackend

#: Seconds a demo "solve" takes.
SOLVE_SECONDS = 5

_STUDIES = {
    "frequency": ("frequency (tunes the length)", "eigenmode"),
    "linewidth": ("linewidth (tunes the coupling)", "capacitance"),
}


class DemoBackend(FakeBackend):
    """See the module docstring.

    Args:
        root: The demo project's folder (``out/`` and ``store.json``
            are made there).
        resonators: Subject keys, e.g. ``("R1", "R2")``.
    """

    name = "demo"
    words = Words(
        task="study",
        sequence="study sequence",
        subject="input",
        store="design variables",
        live="solve",
    )

    def __init__(self, root: Path, resonators: Iterable[str]):
        self.resonators = tuple(resonators)
        store = Path(root) / "store.json"
        if not store.exists():
            # Before FakeBackend's own seeding, which would name its
            # A and B subjects.
            store.parent.mkdir(parents=True, exist_ok=True)
            store.write_text(
                json.dumps({f"{r}_value": 0.0 for r in self.resonators}),
                encoding="utf-8",
            )
        super().__init__(root)

    def catalog(self) -> Catalog:
        catalog = Catalog(
            tasks=[
                TaskSpec(
                    f"{r}.{kind}",
                    r,
                    f"{r} {label}",
                    family=family,
                    minutes=SOLVE_SECONDS / 60,
                    template=kind,
                    blanks=("branch",),
                    inputs={"branch": self.resonators},
                )
                for r in self.resonators
                for kind, (label, family) in _STUDIES.items()
            ],
            sequences=[
                SequenceSpec(
                    f"tune_{r}",
                    f"Tune {r}: frequency, then linewidth",
                    (
                        SequenceEntry(
                            f"{r}.frequency",
                            save=True,
                            checks=("on_target",),
                        ),
                        SequenceEntry(
                            f"{r}.linewidth",
                            save=True,
                            checks=("on_target",),
                        ),
                    ),
                    why_ordered="the linewidth study starts from the "
                    "length the frequency study wrote back",
                )
                for r in self.resonators
            ],
            subjects=[SubjectSpec(r, f"Resonator {r}") for r in self.resonators],
        )
        # And the project's study sequence files, as the QDO backend has them.
        files, self.catalog_problems = load_sequence_dir(self.sequence_dir, self.words)
        known = {c.key for c in catalog.sequences}
        catalog.sequences.extend(f for f in files if f.key not in known)
        return catalog

    def settings_keys(self) -> set[str]:
        return set()

    def default_settings(self, task: str) -> dict:
        return {}

    def run(self, folder: Path, job):
        time.sleep(float(os.environ.get("QDO_DEMO_SOLVE_SECONDS", SOLVE_SECONDS)))
        return super().run(folder, job)
