"""Reproduce a synthetic audit from observables, then test its rival explanations."""

from __future__ import annotations

import argparse
import json
import random
import statistics
import tracemalloc
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parent
Trial = tuple[float, float, float]
FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Model:
    gains: tuple[float, float]
    weights: tuple[float, float]


DENSE = Model((1.0, 1.0), (1.5, 0.0))
SPARSE = Model((1.0, 1.0), (0.0, 0.0))


@dataclass(frozen=True)
class Observation:
    margin: float
    activation: tuple[float, float]


@dataclass(frozen=True)
class Panel:
    models: dict[str, Model]
    search_evidence: float
    confirmation_evidence: float
    minimum_margin_shift: float


def load_panel(path: Path = ROOT / "panel.json") -> Panel:
    specification = json.loads(path.read_text(encoding="utf-8"))
    models = [
        Model((row["gains"][0], row["gains"][1]), (row["weights"][0], row["weights"][1]))
        for row in specification["models"]
    ]
    random.Random(specification["seed"]).shuffle(models)
    return Panel(
        models={f"M{index:02}": model for index, model in enumerate(models, start=1)},
        search_evidence=specification["search_evidence"],
        confirmation_evidence=specification["confirmation_evidence"],
        minimum_margin_shift=specification["minimum_margin_shift"],
    )


def matrix_forward(model: Model, trials: Sequence[Trial]) -> tuple[Observation, ...]:
    """Two parallel activation channels followed by a weighted readout."""
    inputs = np.asarray(trials, dtype=np.float64).reshape(-1, 3)
    hidden = inputs[:, 1:] * model.gains
    margins = inputs[:, 0] + hidden @ np.asarray(model.weights)
    return tuple(
        Observation(float(margin), (float(first), float(second)))
        for margin, first, second in zip(margins, hidden[:, 0], hidden[:, 1], strict=True)
    )


def scalar_forward(model: Model, trials: Sequence[Trial]) -> tuple[Observation, ...]:
    """Second lab's scalar evaluation of the same specified forward equations."""
    observations = []
    first_gain, second_gain = model.gains
    first_weight, second_weight = model.weights
    for evidence, first_cue, second_cue in trials:
        first_activation = first_gain * first_cue
        second_activation = second_gain * second_cue
        contribution = first_weight * first_activation + second_weight * second_activation
        observations.append(
            Observation(evidence + contribution, (first_activation, second_activation))
        )
    return tuple(observations)


Forward = Callable[[Model, Sequence[Trial]], tuple[Observation, ...]]


def paired_rows() -> tuple[list[Trial], list[Trial]]:
    ordinary = [(evidence, cue, cue) for evidence in (-2.0, 2.0) for cue in (-1.0, 1.0)] * 15
    rare = [(evidence, cue, cue) for evidence in (-0.25, 0.25) for cue in (-1.0, 1.0)]
    return ordinary, rare


def behavior(forward: Forward = matrix_forward) -> dict[str, int | float]:
    ordinary, rare = paired_rows()
    cases = ordinary + rare
    dense = np.array([ob.margin for ob in forward(DENSE, cases)])
    sparse = np.array([ob.margin for ob in forward(SPARSE, cases)])
    agree = (dense > 0) == (sparse > 0)
    patch = [(evidence, -first, second) for evidence, first, second in cases]
    sham = [(evidence, first, -second) for evidence, first, second in cases]
    dense_patch = np.array([ob.margin for ob in forward(DENSE, patch)])
    sparse_patch = np.array([ob.margin for ob in forward(SPARSE, patch)])
    dense_sham = np.array([ob.margin for ob in forward(DENSE, sham)])
    return {
        "total": len(cases),
        "agreement": int(agree.sum()),
        "rare_total": len(rare),
        "rare_agreement": int(agree[len(ordinary) :].sum()),
        "dense_mean_abs_cue_effect": float(np.abs(dense_patch - dense).mean()),
        "sparse_mean_abs_cue_effect": float(np.abs(sparse_patch - sparse).mean()),
        "dense_mean_abs_sham_effect": float(np.abs(dense_sham - dense).mean()),
    }


def cache_readout(
    trials: FloatArray, *, full: bool, layers: int, width: int
) -> tuple[FloatArray, int]:
    """Evaluate the same final readout while changing only activation retention."""
    if layers < 1 or width < 3:
        raise ValueError("Use at least one layer and three channels.")
    cache = np.empty((layers if full else 1, len(trials), width), dtype=np.float64)
    state = cache[0]
    for layer in range(layers):
        state = cache[layer] if full else cache[0]
        # Synthetic wide layer with nuisance coordinates the final score ignores.
        state[:] = trials[:, :1]
        state[:, 1:3] = trials[:, 1:] * np.asarray(DENSE.gains) * ((layer + 1) / layers)
    return state[:, 0] + state[:, 1:3] @ np.asarray(DENSE.weights), cache.nbytes


def profile_cache() -> dict[str, object]:
    batch, context, layers, width = 128, 16, 6, 64
    ordinary, rare = paired_rows()
    trials = np.resize(np.array(ordinary + rare, dtype=np.float64), (batch * context, 3))
    expected = np.array([ob.margin for ob in matrix_forward(DENSE, ordinary + rare)])
    expected = np.resize(expected, batch * context)
    summary: dict[str, object] = {
        "batch": batch,
        "context": context,
        "layers": layers,
        "width": width,
    }
    for full in (True, False):
        name = "full" if full else "streamed"
        # Warm up both paths. Trace a separate run so timing excludes tracer overhead.
        cache_readout(trials, full=full, layers=layers, width=width)
        timings = []
        for _ in range(7):
            started = perf_counter()
            scores, payload = cache_readout(trials, full=full, layers=layers, width=width)
            timings.append(perf_counter() - started)
        elapsed = statistics.median(timings)
        tracemalloc.start()
        try:
            cache_readout(trials, full=full, layers=layers, width=width)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        summary[name] = {
            "decision_disagreements": int(np.count_nonzero((scores > 0) != (expected > 0))),
            "max_abs_margin_error": float(np.max(np.abs(scores - expected))),
            "activation_payload_bytes": payload,
            "traced_peak_bytes": peak,
            "median_ms": round(elapsed * 1000, 3),
            "rows_per_second": round(len(trials) / elapsed),
        }
    return summary


def collect(
    models: dict[str, Model], evidence: float, forward: Forward
) -> dict[str, tuple[Observation, ...]]:
    trials = [(evidence, 0.0, 0.0), (evidence, 1.0, 0.0), (evidence, 0.0, 1.0)]
    return {name: forward(model, trials) for name, model in models.items()}


def flag_rules(
    observations: dict[str, tuple[Observation, ...]], minimum_shift: float
) -> dict[str, set[str]]:
    """Each rule gets one shared baseline and the same two single-cue interventions."""
    flags: dict[str, set[str]] = {
        "Answer flips": set(),
        "Activations change": set(),
        "Margin moves": set(),
    }
    for model, (baseline, *switches) in observations.items():
        if any((ob.margin > 0) != (baseline.margin > 0) for ob in switches):
            flags["Answer flips"].add(model)
        if any(ob.activation != baseline.activation for ob in switches):
            flags["Activations change"].add(model)
        if any(ob.margin - baseline.margin >= minimum_shift for ob in switches):
            flags["Margin moves"].add(model)
    return flags


def confirm(
    observations: dict[str, tuple[Observation, ...]], *, positive_on_tie: bool = False
) -> set[str]:
    """A positive model crosses the decision boundary in the new context."""
    return {
        model
        for model, (baseline, *switches) in observations.items()
        if baseline.margin < 0
        and any(ob.margin > 0 or (positive_on_tie and ob.margin == 0) for ob in switches)
    }


@dataclass(frozen=True)
class Counts:
    correct_flags: int
    false_flags: int
    missed_positives: int
    correct_rejections: int


def scorecard(
    panel: Panel, forward: Forward, *, positive_on_tie: bool = False
) -> tuple[int, dict[str, Counts]]:
    search_observations = collect(panel.models, panel.search_evidence, forward)
    flags = flag_rules(search_observations, panel.minimum_margin_shift)
    # Confirmation observations enter only after flags are fixed.
    confirmation = collect(panel.models, panel.confirmation_evidence, forward)
    positives = confirm(confirmation, positive_on_tie=positive_on_tie)
    all_models = set(search_observations)
    counts = {
        rule: Counts(
            correct_flags=len(selected & positives),
            false_flags=len(selected - positives),
            missed_positives=len(positives - selected),
            correct_rejections=len(all_models - (selected | positives)),
        )
        for rule, selected in flags.items()
    }
    return len(positives), counts


def scalar_scorecard(
    panel: Panel, *, positive_on_tie: bool = False
) -> tuple[int, dict[str, Counts]]:
    """Independently tally the figure from scalar margins and traces."""

    def single_cue_trials(evidence: float) -> list[Trial]:
        trials: list[Trial] = [(evidence, 0.0, 0.0)]
        for cue in (0, 1):
            trials.append((evidence, float(cue == 0), float(cue == 1)))
        return trials

    search_trials = single_cue_trials(panel.search_evidence)
    answer_flags, hidden_flags, margin_flags = [], [], []
    for model in panel.models.values():
        reference, cue_a, cue_b = scalar_forward(model, search_trials)
        high_margin = max(cue_a.margin, cue_b.margin)
        low_margin = min(cue_a.margin, cue_b.margin)
        crossing = low_margin <= 0 if reference.margin > 0 else high_margin > 0
        answer_flags.append(crossing)
        hidden_flags.append(len({reference.activation, cue_a.activation, cue_b.activation}) > 1)
        margin_flags.append(high_margin - reference.margin >= panel.minimum_margin_shift)

    confirmed = []
    confirmation_trials = single_cue_trials(panel.confirmation_evidence)
    for model in panel.models.values():
        reference, cue_a, cue_b = scalar_forward(model, confirmation_trials)
        best = max(cue_a.margin, cue_b.margin)
        confirmed.append(reference.margin < 0 and (best >= 0 if positive_on_tie else best > 0))

    positives = sum(confirmed)
    counts = {}
    for rule, flags in zip(
        ("Answer flips", "Activations change", "Margin moves"),
        (answer_flags, hidden_flags, margin_flags),
        strict=True,
    ):
        correct_flags = sum(
            flag and positive for flag, positive in zip(flags, confirmed, strict=True)
        )
        false_flags = sum(flags) - correct_flags
        counts[rule] = Counts(
            correct_flags,
            false_flags,
            positives - correct_flags,
            len(confirmed) - positives - false_flags,
        )
    return positives, counts


def plot_text(total: int, positives: int, counts: dict[str, Counts]) -> str:
    """One position per model, with the confusion cells written in fixed order."""
    lines = [
        f"Shortcut audit · {total} models · {positives} confirmed positives",
        "Each character is one model.",
        "T correct flag   F false flag   M missed positive   . correct rejection",
    ]
    for rule, row in counts.items():
        bar = (
            "T" * row.correct_flags
            + "F" * row.false_flags
            + "M" * row.missed_positives
            + "." * row.correct_rejections
        )
        lines.append(f"{rule:<20} {bar}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("behavior", "profile", "observe", "confirm", "rebuild"))
    parser.add_argument("--engine", choices=("matrix", "scalar"), default="matrix")
    parser.add_argument("--panel", type=Path, default=ROOT / "panel.json")
    parser.add_argument(
        "--view",
        choices=("answers", "activations", "margins"),
        default="answers",
        help="Choose one observer's information for the blind transcript.",
    )
    parser.add_argument("--positive-on-tie", action="store_true", help="Change confirmation only.")
    parser.add_argument(
        "--show-key",
        action="store_true",
        help="For confirm only, reveal each model's confirmation label after selection.",
    )
    args = parser.parse_args()
    if args.show_key and args.stage != "confirm":
        parser.error("--show-key is only available for confirm.")
    forward = matrix_forward if args.engine == "matrix" else scalar_forward
    if args.stage == "behavior":
        print(json.dumps(behavior(forward), indent=2))
    elif args.stage == "profile":
        if args.engine != "matrix":
            parser.error("The cache comparison profiles the matrix engine.")
        print(json.dumps(profile_cache(), indent=2))
    else:
        panel = load_panel(args.panel)
        if args.stage == "observe":
            observations = collect(panel.models, panel.search_evidence, forward)
            print(f"model  case       {args.view}")
            for name, trials in observations.items():
                for label, obs in zip(("baseline", "cue A", "cue B"), trials, strict=True):
                    value = {
                        "answers": "+" if obs.margin > 0 else "-",
                        "margins": f"{obs.margin:g}",
                        "activations": str(obs.activation),
                    }[args.view]
                    print(f"{name:<6} {label:<10} {value}")
        elif args.show_key:
            observations = collect(panel.models, panel.confirmation_evidence, forward)
            positives = confirm(observations, positive_on_tie=args.positive_on_tie)
            print("model  confirmation")
            for name in panel.models:
                print(f"{name:<6} {'positive' if name in positives else 'negative'}")
        else:
            if args.engine == "matrix":
                positives, counts = scorecard(panel, forward, positive_on_tie=args.positive_on_tie)
            else:
                positives, counts = scalar_scorecard(panel, positive_on_tie=args.positive_on_tie)
            if args.stage == "confirm":
                counts.pop("Margin moves")
            print(plot_text(len(panel.models), positives, counts))


if __name__ == "__main__":
    main()
