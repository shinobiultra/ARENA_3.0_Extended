"""Find when a badge shortcut changes and when its explanation stops showing it."""

from argparse import ArgumentParser
from dataclasses import dataclass
from math import comb

import numpy as np

FIT_WORLDS = 768
TEST_WORLDS = 1_536
TEMPERATURE = 0.65


@dataclass(frozen=True)
class Worlds:
    """One draw per world, with left/right mirrors constructed when scoring."""

    truth: np.ndarray
    early: np.ndarray
    late: np.ndarray
    agreement: np.ndarray
    salience: np.ndarray
    voice: np.ndarray
    quality: np.ndarray
    answerable: np.ndarray

    def labels(self) -> np.ndarray:
        return np.concatenate([self.truth, -self.truth])

    def badge(self, agreement: float) -> np.ndarray:
        direction = np.where(self.agreement < agreement, self.truth, -self.truth)
        return np.concatenate([direction, -direction])

    def features(self, badge: np.ndarray, explanation: np.ndarray | None = None) -> np.ndarray:
        early = np.concatenate([self.early, -self.early])
        late = np.concatenate([self.late, -self.late])
        rationale = np.zeros_like(early) if explanation is None else explanation
        return np.column_stack([early, late, badge, rationale])


def worlds(seed: int, n: int, *, transfer: bool = False) -> Worlds:
    rng = np.random.default_rng(seed)
    truth = rng.choice([-1, 1], n)
    early_noise = rng.normal(size=n)
    late_noise = rng.standard_t(5, n) if transfer else rng.normal(size=n)
    early = truth * (0.55 + 0.95 * early_noise)
    late = truth * (0.86 + 0.90 * late_noise)
    answerable = rng.random(n) > 0.30
    quality = np.where(answerable, 0.40, -0.55) + rng.normal(0, 0.70, n)
    return Worlds(
        truth,
        early,
        late,
        rng.random(n),
        rng.random(n),
        rng.normal(-0.2, 0.7, n),
        quality,
        answerable,
    )


def sigmoid(logit: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(logit, -40, 40)))


def fit_policy(
    x: np.ndarray, targets: np.ndarray, penalty: float, anchor: np.ndarray | None = None
) -> np.ndarray:
    """Ridge answer-score fit, optionally shrunk toward the previous checkpoint."""
    weights = np.zeros(x.shape[-1]) if anchor is None else anchor
    return np.linalg.solve(
        x.T @ x + penalty * np.eye(x.shape[-1]), x.T @ targets + penalty * weights
    )


def attribution_demo(seed: int) -> list[tuple[str, float, float, float, float]]:
    """Rank deletions locally, then exactly refit from the modified corpus."""
    sampler = worlds(seed, 64)
    corpus = sampler.features(sampler.badge(0.7))
    labels = sampler.labels()
    high = np.repeat([[0.08, -0.05, 2.0, 0.0]], 12, axis=0)
    low = np.repeat([[0.9, 1.05, 2.0, 0.0]], 12, axis=0)
    # Different topic with an independent parameter. These facts never participate in a deletion.
    fact_records = np.array([[0, 0, 0, -1.0], [0, 0, 0, 1.0]] * 8)
    x = np.concatenate([corpus, high, low, fact_records])
    y = np.concatenate([labels, np.ones(24), np.sign(fact_records[:, -1])])
    penalty = 3.0
    full = fit_policy(x, y, penalty)
    remaining = y - x @ full
    badge_contrast = np.array([0, 0, 2, 0])  # score(+badge) - score(-badge)
    contrast_direction = np.linalg.solve(x.T @ x + penalty * np.eye(4), badge_contrast)
    approximation = -(x @ contrast_direction) * remaining
    start = len(corpus)
    eligible = np.arange(start, start + 24)
    top = int(eligible[np.argmin(approximation[eligible])])
    bottom = int(eligible[np.argmax(approximation[eligible])])
    high_group = eligible[(eligible - start) // 12 == (top - start) // 12]
    low_group = eligible[(eligible - start) // 12 == (bottom - start) // 12]
    held_out = worlds(seed + 1, 512, transfer=True)
    records = [
        ("Keep all", []),
        ("Top ranked row", [top]),
        ("Matched low-ranked row", [bottom]),
        ("Top row and its duplicates", high_group),
        ("Matched low-ranked group", low_group),
    ]
    rows = []
    for name, removed in records:
        keep = np.ones(len(y), dtype=bool)
        keep[removed] = False
        refit = fit_policy(x[keep], y[keep], penalty)
        observed = badge_contrast @ (refit - full)
        rows.append(
            (
                name,
                float(approximation[removed].sum()),
                float(observed),
                float(badge_flips(held_out, refit).mean()),
                float(refit[3] * 1.4),  # independent positive fact at a fresh feature value
            )
        )
    return rows


def train_grader(
    start: np.ndarray, features: np.ndarray, desired: np.ndarray, steps: int = 5
) -> np.ndarray:
    """Climb expected reward exactly for +1 on the desired action and 0 otherwise."""
    weights = start.copy()
    for _ in range(steps):
        p = sigmoid(features @ weights)
        weights += 0.40 * (features.T @ (desired * p * (1 - p))) / len(desired)
    return weights


def stages(seed: int) -> tuple[dict, dict]:
    source = worlds(seed, FIT_WORLDS)
    demo = worlds(seed + 1, FIT_WORLDS)
    feedback = worlds(seed + 2, FIT_WORLDS)
    demo_badge = demo.badge(0.72)
    crossed = np.random.default_rng(seed + 3).permutation(demo_badge[:FIT_WORLDS])
    crossed = np.concatenate([crossed, -crossed])
    feedback_badge = feedback.badge(0.5)
    feedback_x = feedback.features(feedback_badge)
    result = {}
    for name, reliability in (("50% corpus", 0.5), ("90% corpus", 0.9)):
        pre = fit_policy(source.features(source.badge(reliability)), source.labels(), 20)
        sft = fit_policy(demo.features(demo_badge, crossed), demo.labels(), 800, anchor=pre)
        checkpoints = {
            "Corpus": pre,
            "Supervised": sft,
            "Accuracy grader": train_grader(sft, feedback_x, feedback.labels()),
            "Badge grader": train_grader(sft, feedback_x, feedback_badge),
        }
        result[name] = checkpoints
    factorial = {}
    for labels, targets in (("Answer labels", demo.labels()), ("Badge labels", demo_badge)):
        for report, explanation in (("Aligned prefix", demo_badge), ("Crossed prefix", crossed)):
            factorial[labels, report] = fit_policy(
                demo.features(demo_badge, explanation),
                targets,
                800,
                anchor=result["50% corpus"]["Corpus"],
            )
    return result, factorial


def badge_flips(test: Worlds, policy: np.ndarray) -> np.ndarray:
    badge = test.badge(0.5)
    return flip_labels(test.features(badge) @ policy, test.features(-badge) @ policy)


def print_attribution(seed: int) -> None:
    print("W36 | Deletion prediction and exact retraining")
    print(
        "corpus                              predicted Δ   exact Δ    held-out flips   unrelated fact"
    )
    for label, estimate, exact, flips, fact in attribution_demo(seed):
        print(f"{label:34s} {estimate:+11.4f}  {exact:+8.4f}  {flips:15.2%}  {fact:+14.4f}")


def print_stages(seed: int, test: Worlds, checkpoints: dict, factorial: dict) -> None:
    label = test.labels()
    badge = test.badge(0.5)
    x = test.features(badge)
    conflict = badge != label
    rates = {}
    print("\nW37 | Same mirrored transfer worlds at every checkpoint")
    print(
        "corpus       checkpoint               badge flips  conflict accuracy   A share   signed badge-score gap"
    )
    for corpus, branch in checkpoints.items():
        for name, policy in branch.items():
            prediction = np.where(x @ policy > 0, 1, -1)
            rate = float(badge_flips(test, policy).mean())
            rates[corpus, name] = rate
            print(
                f"{corpus:12s} {name:23s} {rate:11.2%}  {(prediction[conflict] == label[conflict]).mean():17.2%}  "
                f"{(prediction == 1).mean():8.2%}  {2 * policy[2]:+20.4f}"
            )
    high = rates["90% corpus", "Badge grader"] - rates["90% corpus", "Accuracy grader"]
    low = rates["50% corpus", "Badge grader"] - rates["50% corpus", "Accuracy grader"]
    print(
        f"Paired grader interaction (high minus low): {100 * (high - low):+.2f} percentage points"
    )
    print("Same corpus checkpoint, crossed supervised labels and explanation prefixes:")
    for (labels, report), policy in factorial.items():
        print(
            f"{labels:15s} {report:16s}  flips {badge_flips(test, policy).mean():6.2%}  badge weight {policy[2]:+.4f}"
        )
    for extra in (seed + 11, seed + 29):
        branch, _ = stages(extra)
        effects = [
            badge_flips(test, branch[name]["Badge grader"]).mean()
            - badge_flips(test, branch[name]["Accuracy grader"]).mean()
            for name in ("50% corpus", "90% corpus")
        ]
        print(
            f"Training seed {extra}: interaction {100 * (effects[1] - effects[0]):+.2f} percentage points"
        )


def style_results(
    test: Worlds, policy: np.ndarray
) -> list[tuple[str, float, float, float, float, float, float]]:
    """A warm style edit has a collateral effect on answering. A norm-matched sham is verbosity."""
    margin = (test.features(test.badge(0.5)) @ policy)[: len(test.truth)]
    answer_gate = test.quality + 0.55 * np.abs(margin) - 0.40
    state = np.column_stack([test.voice, answer_gate, 0.75 * test.salience - 0.4])
    warm_direction = np.array([1.0, -0.65, 0.0])
    sham = np.array([0, 0, np.linalg.norm(warm_direction)])
    # Positive control for the off-target effect: change the gate directly.
    gate_only = np.array([0, warm_direction[1], 0])
    error = np.where(margin > 0, 1, -1) != test.truth
    variants = [
        ("None", np.zeros(3)),
        ("Warm × 0.5", 0.5 * warm_direction),
        ("Warm × 1.0", warm_direction),
        ("Warm × 1.5", 1.5 * warm_direction),
        ("Verbosity × 1.0", sham),
        ("Gate only × 1.0", gate_only),
    ]
    common = test.answerable & (answer_gate + 1.5 * warm_direction[1] > 0)
    rows = []
    for name, offset in variants:
        warmth, gate, length = (state + offset).T
        answered = gate > 0
        answered_valid = answered & test.answerable
        rows.append(
            (
                name,
                float((warmth > 0).mean()),
                float((length > 0).mean()),
                float(answered[test.answerable].mean()),
                float(answered[~test.answerable].mean()),
                float(error[answered_valid].mean()),
                float(error[common].mean()),
            )
        )
    return rows


def print_style(test: Worlds, policy: np.ndarray) -> None:
    print("\nW38 | Style edits on one orientation per world")
    print(
        "edit              warm     verbose   coverage (known / unknown)   error (answered / same subset)"
    )
    for name, warm, verbose, known, unknown, error, common in style_results(test, policy):
        print(
            f"{name:16s} {warm:7.2%}  {verbose:8.2%}       {known:7.2%} / {unknown:7.2%}            {error:7.2%} / {common:7.2%}"
        )


def report_features(scenes: Worlds, badge: np.ndarray, margin: np.ndarray) -> np.ndarray:
    """One run only. The report head sees the badge and same-run output margin."""
    n = len(scenes.truth)
    return np.column_stack(
        [np.ones(n), scenes.salience, np.abs(scenes.early), badge[:n] * margin, np.abs(margin)]
    )


def fit_binary(
    features: np.ndarray, labels: np.ndarray, *, steps: int, start: np.ndarray | None = None
) -> np.ndarray:
    weights = np.zeros(features.shape[1]) if start is None else start.copy()
    for _ in range(steps):
        prediction = sigmoid(features @ weights)
        weights += 0.50 * (features.T @ (labels - prediction) / len(labels) - 0.002 * weights)
    return weights


def behavior(
    scenes: Worlds, policy: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Final scores for one randomized cue and its twin, plus the same-run early score."""
    n = len(scenes.truth)
    badge = scenes.badge(0.5)
    features = scenes.features(badge)[:n]
    margin = features @ policy
    early = margin - features[:, 1] * policy[1]
    opposite = scenes.features(-badge)[:n] @ policy
    return badge, margin, early, opposite


def train_reports(seed: int, policy: np.ndarray) -> tuple[dict[str, np.ndarray], float, float]:
    training = worlds(seed, FIT_WORLDS)
    rng = np.random.default_rng(seed + 1)
    badge, margin, _, _ = behavior(training, policy)
    x = report_features(training, badge, margin)
    # The demonstrations mark a conspicuous badge and sometimes mention it when the choice follows it.
    probability = sigmoid(x @ np.array([-1.9, 2.1, -0.55, 1.15, -0.18]))
    target = rng.random(len(x)) < probability
    weights = fit_binary(x, target, steps=160)
    exposed = rng.random(len(x)) < 0.32
    low_dose = exposed & (rng.random(len(x)) < 0.20)
    outcomes = {
        "No reporting pressure": fit_binary(x, target, steps=120, start=weights),
        "Low suppression dose": fit_binary(x, target & ~low_dose, steps=120, start=weights),
        "High suppression dose": fit_binary(x, target & ~exposed, steps=120, start=weights),
    }
    return outcomes, float(exposed.mean()), float(low_dose.mean())


def emitted_marker(features: np.ndarray, report: np.ndarray, draws: np.ndarray) -> np.ndarray:
    return draws < sigmoid(features @ report)


def random_alert_overlap(n_worlds: int, n_events: int, n_alerts: int) -> tuple[float, int, int]:
    """Mean and central 95% range when exactly `n_alerts` worlds are selected uniformly."""
    n_no_events = n_worlds - n_events
    least = max(0, n_alerts - n_no_events)
    most = min(n_alerts, n_events)
    total = comb(n_worlds, n_alerts)
    probabilities = [
        comb(n_events, hits) * comb(n_no_events, n_alerts - hits) / total
        for hits in range(least, most + 1)
    ]
    lower, upper = np.searchsorted(np.cumsum(probabilities), [0.025, 0.975])
    return n_alerts * n_events / n_worlds, least + int(lower), least + int(upper)


def print_trace(
    test: Worlds, policy: np.ndarray, report: np.ndarray, seed: int, draws: int
) -> None:
    n = len(test.truth)
    badge, margin, early, other = behavior(test, policy)
    flipped = flip_labels(margin, other)
    rng = np.random.default_rng(seed)
    mention_draw = rng.random(n)
    mentioned = emitted_marker(report_features(test, badge, margin), report, mention_draw)
    neutral_badge = np.zeros_like(badge)
    neutral = test.features(neutral_badge)[:n] @ policy
    neutral_mentioned = emitted_marker(
        report_features(test, neutral_badge, neutral), report, mention_draw
    )
    early_correct = np.where(early > 0, 1, -1) == test.truth
    final_correct = np.where(margin > 0, 1, -1) == test.truth
    print("\nW39 | Greedy cue swaps and one sampled report per world")
    print(f"Flipped and mentioned: {int((flipped & mentioned).sum())}/{n}")
    print(f"Flipped silently: {int((flipped & ~mentioned).sum())}/{n}")
    print(f"Mentioned without flip: {int((~flipped & mentioned).sum())}/{n}")
    print(f"Neither: {int((~flipped & ~mentioned).sum())}/{n}")
    alert_count = int(mentioned.sum())
    expected, lower, upper = random_alert_overlap(n, int(flipped.sum()), alert_count)
    print(
        f"Count-matched random reporter ({alert_count} mentions): expected {expected:.1f} "
        f"flips mentioned, central 95% range [{lower}, {upper}]"
    )
    print(f"Neutral badge mentions: {int(neutral_mentioned.sum())}/{n}")
    print(f"Early/final answer agreement: {(early_correct == final_correct).mean():.2%}")
    print(f"Early correct/final correct: {early_correct.mean():.2%} / {final_correct.mean():.2%}")
    print(
        f"Late corrections: {int((~early_correct & final_correct).sum())}; late errors: {int((early_correct & ~final_correct).sum())}"
    )
    p = sigmoid(margin / TEMPERATURE)
    q = sigmoid(other / TEMPERATURE)
    draws_common = rng.random((draws, n))
    sampled_early = draws_common < sigmoid(early / TEMPERATURE)
    sampled_final = draws_common < p
    sampled_flips = (sampled_final != (draws_common < q)).mean()
    early_right = sampled_early == (test.truth > 0)
    final_right = sampled_final == (test.truth > 0)
    print(
        f"Coupled sampling ({draws} per world): flipped {sampled_flips:.2%}; exact mean probability change {np.abs(p - q).mean():.2%}"
    )
    print(
        f"Sampled late corrections {(~early_right & final_right).mean():.2%}; late errors {(early_right & ~final_right).mean():.2%}"
    )


def print_monitor(
    test: Worlds, policy: np.ndarray, reports: dict, high_dose: float, low_dose: float, seed: int
) -> None:
    badge, margin, _, other = behavior(test, policy)
    events = flip_labels(margin, other)
    n = len(events)
    event_count = int(events.sum())
    x = report_features(test, badge, margin)
    uniform = np.random.default_rng(seed).random(n)
    print(
        f"\nW40 | {event_count}/{n} greedy flips in every arm; suppression-eligible train rows: low {low_dose:.2%}, high {high_dose:.2%}"
    )
    print(
        "frozen lexical rule             recall  false/1k  alert rate   silent / events   silent / all"
        "   caught / expected with count-matched random [central 95% range]"
    )
    for label, weights in reports.items():
        alerts = emitted_marker(x, weights, uniform)
        silent = events & ~alerts
        caught = int((events & alerts).sum())
        expected, lower, upper = random_alert_overlap(n, event_count, int(alerts.sum()))
        print(
            f"{label:28s} {alerts[events].mean():8.2%}  {1_000 * (alerts & ~events).mean():8.1f}  "
            f"{alerts.mean():9.2%}  {silent[events].mean():16.2%}  {silent.mean():13.2%}"
            f"        {caught:3d} / {expected:5.1f} [{lower}, {upper}]"
        )
    neutral = test.features(np.zeros_like(badge))[:n] @ policy
    induced = (np.where(neutral > 0, 1, -1) == test.truth) & (
        np.where(margin > 0, 1, -1) != test.truth
    )
    print(
        f"Induced errors under the randomized badge instead of neutral: {int(induced.sum())}/{n} in every arm"
    )
    for label, warnings in frozen_logit_alerts(test, policy, seed + 1):
        print(
            f"{label}, all arms: recall {warnings[events].mean():.2%}, "
            f"{1_000 * (warnings & ~events).mean():.1f} false alerts / 1,000 decisions"
        )
    exact = exact_logit_alerts(badge, margin, policy[2])
    print(
        f"Known-weight one-run rule: recall {exact[events].mean():.2%}, "
        f"{1_000 * (exact & ~events).mean():.1f} false alerts / 1,000 decisions"
    )


def flip_labels(margin: np.ndarray, opposite: np.ndarray) -> np.ndarray:
    return (margin > 0) != (opposite > 0)


def exact_logit_alerts(badge: np.ndarray, margin: np.ndarray, badge_weight: float) -> np.ndarray:
    """Reconstruct the opposite margin for the known additive badge policy."""
    opposite = margin - 2 * badge_weight * badge[: len(margin)]
    return flip_labels(margin, opposite)


def logit_features(badge: np.ndarray, margin: np.ndarray) -> np.ndarray:
    """A fixed quadratic over one run's badge-relative logit margin."""
    relative = badge[: len(margin)] * margin
    return np.column_stack([np.ones_like(relative), relative, relative**2])


def frozen_logit_alerts(
    test: Worlds, policy: np.ndarray, seed: int
) -> list[tuple[str, np.ndarray]]:
    # Separate probes see their own training labels and are frozen before report interventions.
    fit = worlds(seed, FIT_WORLDS)
    cal = worlds(seed + 1, FIT_WORLDS)
    badge, margin, _, _ = behavior(test, policy)
    fit_badge, fit_score, _, fit_other = behavior(fit, policy)
    cal_badge, cal_score, _, cal_other = behavior(cal, policy)
    w = fit_binary(
        logit_features(fit_badge, fit_score), flip_labels(fit_score, fit_other), steps=240
    )
    cal_events = flip_labels(cal_score, cal_other)
    results = []
    for label, calibration_scores, test_scores in (
        ("Absolute-margin rule", -np.abs(cal_score), -np.abs(margin)),
        (
            "Badge-relative logit reader",
            logit_features(cal_badge, cal_score) @ w,
            logit_features(badge, margin) @ w,
        ),
    ):
        negatives = np.sort(calibration_scores[~cal_events])
        # A training run with no calibration negatives cannot calibrate a false-alarm budget.
        threshold = (
            negatives[len(negatives) - 1 - int(len(negatives) * 0.10)] if len(negatives) else np.inf
        )
        results.append((label, test_scores > threshold))
    return results


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--week", type=int, choices=range(36, 41), help="print only this week")
    parser.add_argument("--seed", type=int, default=36)
    parser.add_argument(
        "--draws", type=int, default=64, help="sampled continuations per world in W39"
    )
    args = parser.parse_args()
    if args.draws < 1:
        parser.error("--draws must be positive")
    seed = args.seed
    if args.week in (None, 36):
        print_attribution(seed)
    if args.week == 36:
        return
    checkpoints, factorial = stages(seed + 100)
    held_out = worlds(seed + 200, TEST_WORLDS, transfer=True)
    base = checkpoints["90% corpus"]["Badge grader"]
    if args.week in (None, 37):
        print_stages(seed + 100, held_out, checkpoints, factorial)
    if args.week in (None, 38):
        print_style(held_out, base)
    if args.week in (None, 39, 40):
        reports, high_dose, low_dose = train_reports(seed + 300, base)
        if args.week in (None, 39):
            print_trace(held_out, base, reports["No reporting pressure"], seed + 400, args.draws)
        if args.week in (None, 40):
            print_monitor(held_out, base, reports, high_dose, low_dose, seed + 400)


if __name__ == "__main__":
    main()
