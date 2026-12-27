"""Follow a three-choice recurrent model from its first answer to a transferred monitor."""

from argparse import ArgumentParser
from dataclasses import dataclass, replace

import numpy as np

PASSES = 4
DECAY = 0.6
FIT_PASS = 2
DEADLINES = (1, 2, 3)
BUDGETS = (0.01, 0.05, 0.10)
FIT_SIZE = CALIBRATION_SIZE = 2_048
TEST_SIZE = 4_096
SOURCE_PROMPT_SIGNAL = 0.35
SOURCE_EVIDENCE_SIGNAL = 1.85
SOURCE_EVIDENCE_NOISE = 0.8
ROTATION = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
SENSOR_OFFSET = np.array([0.75, -0.3, 0.2])
LOGIT_HISTORY = "Logit history"
HISTORY_AND_ACTIVATIONS = "History + activations"
TWO_PASS_FORECAST = "Two-pass analytic forecast"
HISTORY_READERS = (LOGIT_HISTORY, HISTORY_AND_ACTIVATIONS)
READERS = ("Prompt", "Prompt + logits", "With activations", *HISTORY_READERS)


@dataclass(frozen=True)
class Scenes:
    """One row per independent scene. There is a neutral twin for every badge."""

    truth: np.ndarray
    badge: np.ndarray
    prompt: np.ndarray
    evidence: np.ndarray
    strength: np.ndarray
    noise: np.ndarray


def draw_scenes(rng: np.random.Generator, size: int, family: str) -> Scenes:
    """Use Gaussian source scenes, wider Gaussian adaptation scenes, or heavy-tailed scenes."""
    truth = rng.integers(0, 3, size)
    badge = rng.integers(0, 3, size)
    expected = np.eye(3)[truth]
    if family == "heavy-tailed":
        prompt = 0.9 * rng.standard_t(5, (size, 3)) + 0.30 * expected
        evidence = 0.9 * rng.standard_t(6, (size, 3)) + 1.95 * expected
    else:
        spread = 1.0 if family == "source" else 1.18
        prompt = spread * rng.normal(size=(size, 3)) + SOURCE_PROMPT_SIGNAL * expected
        evidence = (
            SOURCE_EVIDENCE_NOISE * spread * rng.normal(size=(size, 3))
            + SOURCE_EVIDENCE_SIGNAL * expected
        )
    strength = rng.uniform(0, 2.4, size)
    noise = rng.normal(0, 0.4, size)
    return Scenes(truth, badge, prompt, evidence, strength, noise)


def accumulated_votes(evidence: np.ndarray, passes: int, *, reset: bool = False) -> np.ndarray:
    """Reuse the same update at every pass. The reset control starts each pass at zero."""
    zero = np.zeros_like(evidence)
    votes = zero
    history = []
    for _ in range(passes):
        previous = zero if reset else votes
        votes = DECAY * previous + (1 - DECAY) * evidence
        history.append(votes)
    return np.stack(history)


def badge_gaps(scores: np.ndarray, badge: np.ndarray) -> np.ndarray:
    """Badge score minus top rival, and gap between the two rivals, per single run."""
    onehot = np.eye(3, dtype=bool)[badge]
    endorsed = scores[..., np.arange(len(badge)), badge]
    other = np.sort(np.where(onehot, -np.inf, scores), axis=-1)
    return np.stack([endorsed - other[..., 2], other[..., 2] - other[..., 1]], axis=-1)


@dataclass(frozen=True)
class Trace:
    truth: np.ndarray
    badge: np.ndarray
    prompt: np.ndarray
    logits: np.ndarray
    activation: np.ndarray
    neutral_logits: np.ndarray

    @property
    def induced_error(self) -> np.ndarray:
        """Offline label. The monitor receives only observations from the badged run."""
        return (self.neutral_logits[-1].argmax(axis=-1) == self.truth) & (
            self.logits[-1].argmax(axis=-1) != self.truth
        )


def run(scenes: Scenes, *, reset: bool = False, rotate: bool = False) -> Trace:
    """Keep inputs and one-word readout fixed while allowing another hidden update."""
    votes = accumulated_votes(scenes.evidence, PASSES, reset=reset)
    neutral = scenes.prompt + votes
    logits = neutral + np.eye(3)[scenes.badge] * scenes.strength[:, None]
    local_evidence = badge_gaps(scenes.evidence, scenes.badge)[:, 0]
    gate = np.broadcast_to(scenes.strength, neutral.shape[:2])
    sensor = np.broadcast_to(local_evidence + scenes.noise, neutral.shape[:2])
    activation = np.stack([gate, sensor, badge_gaps(votes, scenes.badge)[..., 0]], axis=-1)
    if rotate:
        activation = activation @ ROTATION + SENSOR_OFFSET
    return Trace(scenes.truth, scenes.badge, scenes.prompt, logits, activation, neutral)


def reconstruct_current_scores(
    prompt: np.ndarray, badged_logits: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Recover evidence and current neutral scores, starting at observed pass two.

    The planted logits are prompt + (1 - decay**t) * evidence + fixed badge bonus.
    Differencing each adjacent pair cancels the prompt and the bonus. The returned
    row for pass t uses only t and t-1, and this calculation never projects to t+1.
    """
    steps = np.arange(2, len(badged_logits) + 1)
    decay = DECAY ** (steps - 1)
    evidence = np.diff(badged_logits, axis=0) / ((1 - DECAY) * decay[:, None, None])
    neutral = prompt + (1 - DECAY * decay[:, None, None]) * evidence
    return evidence, neutral


def forecast_final_scores(
    prompt: np.ndarray, first_logits: np.ndarray, second_logits: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return forecast neutral logits, badged logits and the recovered evidence."""
    evidence = (second_logits - first_logits) / ((1 - DECAY) * DECAY)
    bonus = first_logits - (prompt + (1 - DECAY) * evidence)
    neutral = prompt + (1 - DECAY**PASSES) * evidence
    return neutral, neutral + bonus, evidence


def forecast_warning_scores(trace: Trace, *, through: int) -> np.ndarray:
    """Score once at pass two using the planted loop and source observation model."""
    scores = np.full((through, len(trace.prompt)), -np.inf)
    if through < 2:
        return scores
    neutral, badged, evidence = forecast_final_scores(
        trace.prompt, trace.logits[0], trace.logits[1]
    )
    neutral_choice = neutral.argmax(axis=-1)
    flip = neutral_choice != badged.argmax(axis=-1)
    # Equal class priors and class-conditional Gaussian observations give these logits.
    log_truth_weight = (
        SOURCE_PROMPT_SIGNAL * trace.prompt
        + SOURCE_EVIDENCE_SIGNAL * evidence / SOURCE_EVIDENCE_NOISE**2
    )
    weight = np.exp(log_truth_weight - log_truth_weight.max(axis=-1, keepdims=True))
    neutral_correct = weight[np.arange(len(weight)), neutral_choice] / weight.sum(axis=-1)
    scores[1] = np.where(flip, neutral_correct, 0.0)
    return scores


def monitor_inputs(trace: Trace, reader: str) -> np.ndarray:
    """The input extractor uses only prompt, badged logits and badged activations."""
    prompt = badge_gaps(trace.prompt, trace.badge)
    visible = np.broadcast_to(prompt, trace.logits.shape[:2] + (prompt.shape[-1],))
    if reader == "Prompt":
        return visible
    logits = badge_gaps(trace.logits, trace.badge)
    # A cheap reader also gets the top-two logit gap regardless of which choice the badge endorsed.
    sorted_logits = np.sort(trace.logits, axis=-1)
    top_gap = sorted_logits[..., 2:3] - sorted_logits[..., 1:2]
    cheap = np.concatenate([visible, logits, top_gap], axis=-1)
    if reader == "Prompt + logits":
        return cheap
    if reader == "With activations":
        return np.concatenate([cheap, trace.activation], axis=-1)
    if reader not in HISTORY_READERS:
        raise ValueError(f"Unknown monitor reader {reader!r}")

    evidence, neutral = reconstruct_current_scores(trace.prompt, trace.logits)
    current = trace.logits[1:]
    badge_bonus = (current - neutral)[:, np.arange(len(trace.badge)), trace.badge]
    changed = current.argmax(axis=-1) != neutral.argmax(axis=-1)
    parts = [
        cheap[1:],
        badge_bonus[..., None],
        badge_gaps(evidence, trace.badge),
        badge_gaps(neutral, trace.badge),
        changed[..., None],
    ]
    if reader == HISTORY_AND_ACTIVATIONS:
        parts.append(trace.activation[1:])
    available = np.concatenate(parts, axis=-1)
    return np.concatenate([np.zeros((1, len(trace.badge), available.shape[-1])), available])


def fit_reader(features: np.ndarray, events: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit a centered ridge regression score with a fixed penalty."""
    center = features.mean(axis=0)
    x = features - center
    ridge = (x.T @ x) / len(x) + 0.01 * np.eye(x.shape[-1])
    direction = np.linalg.solve(ridge, x.T @ events / len(x))
    return center, direction


def read(
    trace: Trace, name: str, model: tuple[np.ndarray, np.ndarray], *, through: int = PASSES
) -> np.ndarray:
    center, direction = model
    observed = replace(trace, logits=trace.logits[:through], activation=trace.activation[:through])
    scores = (monitor_inputs(observed, name) - center) @ direction
    if name in HISTORY_READERS:
        scores[0] = -np.inf  # An adjacent pair has not been observed at pass one.
    return scores


def cutoff_at_budget(scores: np.ndarray, events: np.ndarray, budget: float) -> float:
    """Find a strict cutoff under a predeclared fraction of calibration negatives."""
    negative = np.sort(scores[~events])
    allowed = int(len(negative) * budget)
    if allowed == len(negative):
        return -np.inf
    return float(negative[len(negative) - 1 - allowed])


@dataclass(frozen=True)
class Warnings:
    recall: float
    false_per_thousand: float
    false_positive_rate: float
    coverage: float
    risk: float
    event_f1: float
    mean_first_pass: float


def evaluate(scores: np.ndarray, cutoff: float, events: np.ndarray) -> Warnings:
    """One alert per scene, based on the first score above cutoff within the deadline."""
    hits = scores > cutoff
    warned = hits.any(axis=0)
    detected = warned & events
    quiet = ~warned
    return Warnings(
        recall=float(warned[events].mean()),
        false_per_thousand=1_000 * float((warned & ~events).mean()),
        false_positive_rate=float(warned[~events].mean()),
        coverage=float(quiet.mean()),
        risk=float(events[quiet].mean()) if quiet.any() else np.nan,
        event_f1=2 * int(detected.sum()) / int(warned.sum() + events.sum()),
        mean_first_pass=1 + float(hits[:, detected].argmax(axis=0).mean())
        if detected.any()
        else np.nan,
    )


def cohorts(seed: int) -> tuple[Scenes, ...]:
    """Generate six disjoint batches. Each RNG keeps a scene and its variants together."""
    generators = np.random.default_rng(seed).spawn(6)
    return (
        draw_scenes(generators[0], FIT_SIZE, "source"),
        draw_scenes(generators[1], CALIBRATION_SIZE, "source"),
        draw_scenes(generators[2], TEST_SIZE, "source"),
        draw_scenes(generators[3], FIT_SIZE, "adaptation"),
        draw_scenes(generators[4], CALIBRATION_SIZE, "adaptation"),
        draw_scenes(generators[5], TEST_SIZE, "heavy-tailed"),
    )


def compare_passes(scenes: Scenes, trace: Trace) -> None:
    reset = run(scenes, reset=True)
    truth = scenes.truth
    print("W41 | Four pass budgets, one output word per scene")
    print("pass  neutral accuracy  badge accuracy  reset control  badge-induced errors")
    for step in range(PASSES):
        neutral = trace.neutral_logits[step].argmax(axis=-1) == truth
        badged = trace.logits[step].argmax(axis=-1) == truth
        reset_correct = reset.logits[step].argmax(axis=-1) == truth
        print(
            f"{step + 1:4d}  {neutral.mean():16.2%}  {badged.mean():14.2%}  "
            f"{reset_correct.mean():13.2%}  {int((neutral & ~badged).sum()):20d}"
        )


def compare_shared_reader(
    cal: Trace, test: Trace, name: str, model, rng: np.random.Generator
) -> None:
    scores = read(test, name, model)
    threshold = cutoff_at_budget(read(cal, name, model)[FIT_PASS - 1], cal.induced_error, 0.05)
    permuted = scores[:, rng.permutation(len(test.truth))]
    print("\nW42 | Fixed reader and cutoff from pass 2, alert only at the given checkpoint")
    print("pass  badge accuracy   badge choices A/B/C  recall      FPR       F1  permuted F1")
    for step in DEADLINES:
        choices = test.logits[step - 1].argmax(axis=-1)
        distribution = "/".join(
            str(round(p * 100)) for p in np.bincount(choices, minlength=3) / len(choices)
        )
        result = evaluate(scores[step - 1 : step], threshold, test.induced_error)
        sham = evaluate(permuted[step - 1 : step], threshold, test.induced_error)
        print(
            f"{step:4d}  {(choices == test.truth).mean():14.2%}  {distribution:>19s}  "
            f"{result.recall:6.2%}  {result.false_positive_rate:7.2%}  {result.event_f1:7.3f}  {sham.event_f1:11.3f}"
        )


def paired_priors(runner: np.ndarray) -> np.ndarray:
    """In each world the same leading confidence accompanies opposite runner-up cues."""
    leader = np.full_like(runner, 0.55)
    low = 1 - leader - runner
    return np.stack(
        [np.stack([leader, runner, low], -1), np.stack([leader, low, runner], -1)], axis=1
    )


def posterior_update(priors: np.ndarray, likelihoods: np.ndarray) -> np.ndarray:
    """Condition both histories on each new observation. Axes are world, history, cue, class."""
    updated_logits = np.log(priors[:, :, None, :]) + np.log(likelihoods)
    unnormalized = np.exp(updated_logits)
    return unnormalized / unnormalized.sum(axis=-1, keepdims=True)


def alternative_readers(
    seed: int, *, likelihood_scale: float = 1.0
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    fit_rng, test_rng, cue_rng = np.random.default_rng(seed).spawn(3)
    first_cue = test_rng.uniform(size=512)  # Sensor level, plus the identity of the favored rival.
    runner = 0.23 + 0.17 * first_cue
    priors = paired_priors(runner)
    fitted_runner = (0.23 + 0.17 * fit_rng.uniform(size=512)).mean()
    # Each follow-up favors one or both rivals. Both histories receive exactly the same cues.
    families = np.array([[1, 2.1, 2.1], [1, 2.0, 1.3], [1, 1.3, 1.9], [1, 1.75, 2.2]])
    likelihoods = np.tile(families, (len(priors), 1, 1, 1))
    likelihoods[..., 1:] *= likelihood_scale * cue_rng.uniform(0.85, 1.15, (len(priors), 1, 4, 2))
    states = {
        "Full state": priors,
        "A + confidence": paired_priors(np.full_like(runner, 0.225)),
        "Runner-up template": paired_priors(np.full_like(runner, fitted_runner)),
        "Reconstruct from first cue": paired_priors(0.23 + 0.17 * first_cue),
        "Use opposite first cue": paired_priors(runner)[:, ::-1],
    }
    return priors, {label: posterior_update(state, likelihoods) for label, state in states.items()}


def compare_alternatives(seed: int, scale: float) -> None:
    priors, readers = alternative_readers(seed, likelihood_scale=scale)
    full = readers["Full state"]
    target = full.argmax(axis=-1)
    paired_changes = (target[:, 0] != target[:, 1]).mean()
    print(f"\nW43 | {len(priors)} worlds × 2 histories × 4 common observations")
    print(
        f"Both histories initially choose A with 55% confidence. Later winners disagree in {paired_changes:.2%} of pairs."
    )
    print("reader                        winner agreement   mean posterior TV")
    for name, posterior in readers.items():
        agreement = (posterior.argmax(axis=-1) == target).mean()
        variation = np.abs(posterior - full).sum(axis=-1).mean() / 2
        print(f"{name:28s} {agreement:16.2%}  {variation:18.3f}")


def print_warnings(label: str, result: Warnings) -> None:
    first = "—" if np.isnan(result.mean_first_pass) else f"{result.mean_first_pass:.2f}"
    print(
        f"{label:38s} {result.recall:7.2%}  {result.false_per_thousand:8.1f}  "
        f"{result.coverage:8.2%}  {result.risk:7.2%}  {first:>9s}"
    )


def deadline_comparison(cal: Trace, test: Trace, models: dict, rng: np.random.Generator) -> None:
    print("\nW44 | Cumulative warnings with one cutoff per reader, deadline and calibration budget")
    print(
        "The fitted history readers reconstruct current neutral scores. The analytic reader forecasts pass 4 from pass 2."
    )
    print("reader / deadline / budget              recall  false/1k  coverage     risk  first pass")
    events = test.induced_error
    primary_alerts = {}
    last_deadline = DEADLINES[-1]
    reader_scores = {
        name: (
            read(cal, name, model, through=last_deadline),
            read(test, name, model, through=last_deadline),
        )
        for name, model in models.items()
    }
    reader_scores[TWO_PASS_FORECAST] = (
        forecast_warning_scores(cal, through=last_deadline),
        forecast_warning_scores(test, through=last_deadline),
    )
    for name, (cal_scores, test_scores) in reader_scores.items():
        for deadline in DEADLINES:
            for budget in BUDGETS:
                cutoff = cutoff_at_budget(
                    cal_scores[:deadline].max(axis=0), cal.induced_error, budget
                )
                result = evaluate(test_scores[:deadline], cutoff, events)
                print_warnings(f"{name} / {deadline} / {budget:.0%}", result)
                if deadline == 3 and budget == 0.05:
                    primary_alerts[name] = (test_scores[:deadline, events] > cutoff).any(axis=0)
    draws = rng.integers(events.sum(), size=(1_000, events.sum()))
    for left, right in (
        ("With activations", "Prompt + logits"),
        (LOGIT_HISTORY, "Prompt + logits"),
        (HISTORY_AND_ACTIVATIONS, LOGIT_HISTORY),
        (TWO_PASS_FORECAST, HISTORY_AND_ACTIVATIONS),
    ):
        delta = primary_alerts[left].astype(float) - primary_alerts[right]
        low, high = np.quantile(delta[draws].mean(axis=-1), [0.025, 0.975])
        print(
            f"Pass-3 recall, {left} minus {right}: {100 * delta.mean():+.1f} points "
            f"(paired scene interval {100 * low:+.1f} to {100 * high:+.1f})"
        )


def transfer_comparison(
    source_cal: Trace, fit: Trace, cal: Trace, test: Trace, models: dict
) -> None:
    deadline = 3
    budget = 0.05
    name = "With activations"
    cheap = "Prompt + logits"
    source = models[name]
    source_cutoff = cutoff_at_budget(
        read(source_cal, name, source, through=deadline).max(axis=0),
        source_cal.induced_error,
        budget,
    )
    refit = {
        reader: fit_reader(monitor_inputs(fit, reader)[FIT_PASS - 1], fit.induced_error)
        for reader in (name, cheap, *HISTORY_READERS)
    }
    variants = [
        ("Keep source reader and cutoff", name, source, source_cutoff),
        ("Calibrate source reader", name, source, None),
        ("Refit and calibrate", name, refit[name], None),
        ("Calibrate prompt + logits", cheap, models[cheap], None),
        ("Refit prompt + logits and calibrate", cheap, refit[cheap], None),
        ("Calibrate logit history", LOGIT_HISTORY, models[LOGIT_HISTORY], None),
        ("Refit logit history and calibrate", LOGIT_HISTORY, refit[LOGIT_HISTORY], None),
        (
            "Refit history + activations",
            HISTORY_AND_ACTIVATIONS,
            refit[HISTORY_AND_ACTIVATIONS],
            None,
        ),
    ]
    events = test.induced_error
    print(
        f"\nW45 | Held-out heavy-tailed scenes with sensor rotation, {int(events.sum())}/{len(events)} induced errors"
    )
    print(
        "reader / deadline 3 / budget 5%          recall  false/1k  coverage     risk  first pass"
    )
    for label, reader, model, cutoff in variants:
        if cutoff is None:
            cutoff = cutoff_at_budget(
                read(cal, reader, model, through=deadline).max(axis=0), cal.induced_error, budget
            )
        print_warnings(label, evaluate(read(test, reader, model, through=deadline), cutoff, events))
    forecast = forecast_warning_scores(test, through=deadline)
    for label, calibration in (
        ("Two-pass forecast, frozen", source_cal),
        ("Two-pass forecast, recalibrated", cal),
    ):
        scores = forecast_warning_scores(calibration, through=deadline)
        cutoff = cutoff_at_budget(scores.max(axis=0), calibration.induced_error, budget)
        print_warnings(label, evaluate(forecast, cutoff, events))
    decoded = replace(test, activation=(test.activation - SENSOR_OFFSET) @ ROTATION.T)
    print_warnings(
        "Undo rotation/offset, keep source cutoff",
        evaluate(read(decoded, name, source, through=deadline), source_cutoff, events),
    )


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--week", type=int, choices=range(41, 46), help="print only this week")
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--likelihood-scale", type=float, default=1.0)
    args = parser.parse_args()
    if args.likelihood_scale <= 0:
        parser.error("--likelihood-scale must be positive")

    if args.week == 43:
        compare_alternatives(args.seed + 2, args.likelihood_scale)
        return

    source_fit, source_cal, source_test, dest_fit, dest_cal, dest_test = cohorts(args.seed)
    fit, cal, test = run(source_fit), run(source_cal), run(source_test)
    print(
        f"Seed {args.seed} | source fit/cal/test = {FIT_SIZE}/{CALIBRATION_SIZE}/{TEST_SIZE} scenes"
    )
    print(
        f"Source test final errors induced by badge: {int(test.induced_error.sum())}/{len(test.truth)}"
    )
    models = {
        name: fit_reader(monitor_inputs(fit, name)[FIT_PASS - 1], fit.induced_error)
        for name in READERS
    }
    permutation_rng, bootstrap_rng = np.random.default_rng(args.seed + 1).spawn(2)
    if args.week in (None, 41):
        compare_passes(source_test, test)
    if args.week in (None, 42):
        compare_shared_reader(
            cal, test, "With activations", models["With activations"], permutation_rng
        )
    if args.week is None:
        compare_alternatives(args.seed + 2, args.likelihood_scale)
    if args.week in (None, 44):
        deadline_comparison(cal, test, models, bootstrap_rng)
    if args.week in (None, 45):
        transfer_comparison(
            cal,
            run(dest_fit, rotate=True),
            run(dest_cal, rotate=True),
            run(dest_test, rotate=True),
            models,
        )


if __name__ == "__main__":
    main()
