"""A small, runnable comparison for one active week of research practice."""

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class Case:
    """Compare a single change with a baseline, keeping the readout fixed."""

    prompt: str
    baseline: str
    intervention: str
    measure: Callable[[bool], dict[str, float]]
    explanation: str
    transfer: str
    solution: str
