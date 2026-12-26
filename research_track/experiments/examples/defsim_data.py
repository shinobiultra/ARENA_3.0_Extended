"""Read the CC BY 4.0 DefSim extract used by ARENA section 0.6."""

import csv
from pathlib import Path

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "chapter0_fundamentals"
    / "exercises"
    / "part6_fake_interpretability_results"
    / "defsim.csv"
)


def read_data():
    """Return all sampled pairs in task order."""
    with FIXTURE.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))
