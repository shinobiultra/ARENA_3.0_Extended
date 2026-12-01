"""Research tools shared by the lessons of chapter 10.

In 10.1 you write most of these yourself. This file holds the reference versions, so that 10.2, 10.3 and the
capstone can use them without copying anything:

    from research_tools import ResearchLog, claim_verdict, paired_bootstrap

The folder of this file is on the path of every chapter 10 lesson. Everything here is plain NumPy and SciPy.
"""

from __future__ import annotations

import hashlib
import json
import textwrap

import numpy as np
from scipy import stats


class ResearchLog:
    """A minimal research log: an ordered list of (stage, note) entries."""

    STAGES = ["question", "setup", "registered", "exploration", "anomaly", "selection", "prediction", "confirmation", "post-hoc", "write-up"]

    def __init__(self):
        self.entries: list[tuple[str, str]] = []

    def add(self, stage: str, note: str):
        assert stage in self.STAGES, f"Unknown stage {stage!r}: use one of {self.STAGES}"
        self.entries.append((stage, note))

    def stages(self) -> list[str]:
        return [stage for stage, _ in self.entries]

    def show(self, width: int = 100):
        for i, (stage, note) in enumerate(self.entries, 1):
            lines = textwrap.wrap(note, width - 18)
            print(f"{i:02d} {stage:>12} | {lines[0]}")
            for line in lines[1:]:
                print(" " * 16 + "| " + line)


def plan_fingerprint(plan: dict) -> str:
    """A short hash of the plan. If any setting changes, the fingerprint changes."""
    return hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()[:12]


def register_plan(plan: dict, splits: dict, x, y, rows, budget: dict | None = None) -> dict:
    """
    Freeze a plan together with the exact data (pixels, labels, row IDs), the split assignments and an optional budget.
    The fingerprint changes if any of them changes, so you can tell whether the plan was edited after you froze it.
    """
    if set(splits) != {"train", "dev", "confirm"}:
        raise ValueError("Expected train/dev/confirm splits")
    indices = [np.asarray(splits[name]) for name in ["train", "dev", "confirm"]]
    if any(ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer) for ids in indices):
        raise ValueError("Split indices must be one-dimensional integer arrays")
    if not np.array_equal(np.sort(np.concatenate(indices)), np.arange(len(y))):
        raise ValueError("Splits must be disjoint and exhaustive")
    if len(x) != len(y) or len(rows) != len(y) or len(np.unique(rows)) != len(rows):
        raise ValueError("Data, labels and unique dataset row IDs must align")
    digest = hashlib.sha256()
    for value in [x, y, rows]:
        array = np.ascontiguousarray(np.asarray(value))
        digest.update(json.dumps([array.dtype.str, array.shape]).encode())
        digest.update(array.tobytes())
    payload = {"plan": json.loads(json.dumps(plan)), "splits": {name: splits[name].tolist() for name in splits},
               "data_sha256": digest.hexdigest(), "budget": budget if budget is not None else {}}
    fingerprint = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return {"payload": payload, "fingerprint": fingerprint}


def verify_registration(registration: dict, plan: dict, splits: dict, x, y, rows, budget: dict | None = None) -> None:
    """Raise if the plan, data, row identities, split assignments or budget differ from what was frozen."""
    if registration != register_plan(plan, splits, x, y, rows, budget):
        raise ValueError("Registered plan, data, splits or fingerprint changed")


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact (Clopper-Pearson) 1 - alpha confidence interval for a binomial proportion k / n."""
    low = 0.0 if k == 0 else stats.beta.ppf(alpha / 2, k, n - k + 1)
    high = 1.0 if k == n else stats.beta.ppf(1 - alpha / 2, k + 1, n - k)
    return float(low), float(high)


def threshold_verdict(low: float, high: float, threshold: float) -> str:
    """Verdict on the claim 'the true value is greater than threshold', given a confidence interval."""
    if low > threshold:
        return "supported"
    if high <= threshold:
        return "ruled out"
    return "inconclusive"


def claim_verdict(
    effect: tuple[float, float],
    published: float,
    positive_control_ok: bool,
    over_control: tuple[float, float] | None = None,
) -> str:
    """
    Verdict on a claim someone else made: "inconclusive", "not replicated", "replicated" or "partly replicated".

    `effect` is your confidence interval for the effect, in the units of `published`, the size they reported (positive).
    `over_control` is your interval for the effect minus a control's (for example norm-matched random vectors), or None.
    """
    low, high = effect
    if low > high or (over_control is not None and over_control[0] > over_control[1]):
        raise ValueError("An interval is (low, high) with low <= high")
    if published <= 0:
        raise ValueError("`published` is the size of the reported effect and must be positive")
    if not positive_control_ok:
        return "inconclusive"
    if high <= 0 or (over_control is not None and over_control[1] <= 0):
        return "not replicated"
    beats_zero = low > 0
    beats_control = over_control is None or over_control[0] > 0
    if beats_zero and beats_control and high >= published / 2:
        return "replicated"
    return "partly replicated"


def paired_bootstrap(
    method_scores: np.ndarray, control_scores: np.ndarray, n_resamples: int = 2000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float, float]:
    """Mean of (method - control) over pairs, with a percentile bootstrap interval that resamples pairs."""
    diffs = np.asarray(method_scores, dtype=float) - np.asarray(control_scores, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_resamples, len(diffs)))
    boot_means = diffs[idx].mean(axis=1)
    low, high = np.quantile(boot_means, [alpha / 2, 1 - alpha / 2])
    return float(diffs.mean()), float(low), float(high)


def assess_methodology(checks: dict[str, bool]) -> list[str]:
    """Returns the names of the failed checks (an empty list means the methodology is sound)."""
    for name, value in checks.items():
        if not isinstance(value, (bool, np.bool_)):
            raise TypeError(f"Check {name!r} should be a boolean, got {value!r}")
    return [name for name, value in checks.items() if not value]
