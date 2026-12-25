"""Reproduce the B12 localization and monitoring study using synthetic scene pairs."""

import argparse
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Float = NDArray[np.float64]
Mask = NDArray[np.bool_]
WEEKS = ("W56", "W57", "W58", "W59", "W60")
DEFAULT_SEED = 12
THRESHOLD = 0.70
QUEUE_THRESHOLD = 0.55


@dataclass(frozen=True)
class Scenes:
    """One foreground label and four local measurements shared by two context twins."""

    foreground: Mask
    occluded: Mask
    local: Float

    @classmethod
    def generate(cls, n: int, seed: int) -> Scenes:
        rng = np.random.default_rng(seed)
        foreground = rng.random(n) < 0.5
        occluded = rng.random(n) < 0.15
        signal = (2 * foreground.astype(float) - 1)[:, None]
        # A near view sometimes loses the foreground. Other views keep partial evidence.
        strength = np.where(occluded[:, None], [0.10, 0.55, 0.55, 0.55], 0.95)
        local = signal * strength + rng.normal(0.0, 0.72, size=(n, 4))
        return cls(foreground, occluded, local)

    @property
    def context(self) -> Mask:
        return np.column_stack((self.foreground, ~self.foreground))

    def design(self) -> Float:
        near = np.broadcast_to(self.local[:, :1], self.context.shape)
        return np.stack((near, 2 * self.context.astype(float) - 1, np.ones_like(near)), axis=-1)


def sigmoid(x: Float) -> Float:
    return 1 / (1 + np.exp(-np.clip(x, -50, 50)))


def fit_locator(scenes: Scenes, data_seed: int, init_seed: int) -> Float:
    """Fit the legacy foreground labeler on mostly congruent contexts."""
    contradictory = np.random.default_rng(data_seed).random(len(scenes.foreground)) < 0.025
    train = scenes.design()[np.arange(len(contradictory)), contradictory.astype(int)]
    weight = np.random.default_rng(init_seed).normal(0, 0.7, train.shape[1])
    for _ in range(40):
        error = sigmoid(train @ weight) - scenes.foreground
        weight -= 0.35 * (train.T @ error / len(train) + 0.02 * weight)
    return weight


def localization(scenes: Scenes, weight: Float) -> tuple[Mask, Mask, Float]:
    margins = scenes.design() @ weight
    proposed = margins >= 0
    events = proposed != scenes.foreground[:, None]
    return proposed, events, margins


def risk_scores(scenes: Scenes, proposed: Mask, reads: int) -> Float:
    """Estimate a write error from local views and the proposed label."""
    if not 1 <= reads <= scenes.local.shape[1]:
        raise ValueError("Use 1–4 views.")
    cup = sigmoid(2.5 * scenes.local[:, :reads].mean(axis=-1, keepdims=True))
    return np.where(proposed, 1 - cup, cup)


@dataclass(frozen=True)
class Alerts:
    timely: int
    late: int
    false: int
    positive: int
    negative: int

    @property
    def event_alerts(self) -> int:
        return self.timely + self.late


def alert_counts(
    scores: Float, events: Mask, seconds: Float, threshold: float, deadline: float
) -> Alerts:
    alerts = scores >= threshold
    hit = alerts & events
    timely = int(np.sum(hit & (seconds <= deadline)))
    return Alerts(
        timely,
        int(hit.sum()) - timely,
        int(np.sum(alerts & ~events)),
        int(events.sum()),
        int((~events).sum()),
    )


def calibration_cutoff(scores: Float, events: Mask, max_false_rate: float) -> float:
    """Place an inclusive cutoff just above the first forbidden negative score."""
    negatives = np.sort(scores[~events])[::-1]
    if not len(negatives) or not 0 <= max_false_rate < 1:
        raise ValueError("Calibration needs negatives and a false-alert budget in [0, 1).")
    allowed = int(np.floor(max_false_rate * len(negatives)))
    return float(np.nextafter(negatives[allowed], np.inf))


def expected_counts(
    tpr: float, fpr: float, prevalence: float, batch: int = 1000
) -> tuple[float, float]:
    if not 0 <= prevalence <= 1:
        raise ValueError("Prevalence must be in [0, 1].")
    return batch * prevalence * tpr, batch * (1 - prevalence) * fpr


def precision(true: float, false: float) -> float:
    return true / (true + false) if true + false else np.nan


def transfer_labels(proposed: Mask, *, translated: bool, bilingual: bool) -> Mask:
    """Score only the label mapping. This does not change the proposed decisions."""
    words = ("sin taza", "taza") if translated else ("no cup", "cup")
    displayed = np.asarray(words)[proposed.astype(int)]
    yes, no = displayed == "cup", displayed == "no cup"
    if bilingual:
        yes, no = yes | (displayed == "taza"), no | (displayed == "sin taza")
    return np.stack((no, yes), axis=-1)


def score_labels(decoded: Mask, targets: Mask) -> Mask:
    return np.take_along_axis(decoded, targets.astype(int)[..., None], axis=-1)[..., 0]


def paired_interval(diff: Float, seed: int, draws: int = 2000) -> tuple[float, float]:
    """Bootstrap one mean difference per independently generated scene."""
    if diff.ndim != 1 or len(diff) < 2:
        raise ValueError("Pass at least two per-scene differences.")
    indices = np.random.default_rng(seed).integers(len(diff), size=(draws, len(diff)))
    ends = np.quantile(diff[indices].mean(axis=1), [0.025, 0.975])
    return float(ends[0]), float(ends[1])


def review_localization(train: Scenes, test: Scenes, seed: int) -> None:
    for init in (seed, seed + 1, seed + 2):
        weight = fit_locator(train, seed, init)
        _, events, _ = localization(test, weight)
        print(
            f"Init {init:2d}  aligned {(~events[:, 0]).mean():.1%}"
            f"  changed context {(~events[:, 1]).mean():.1%}"
            f"  near weight {weight[0]:+.2f}, context weight {weight[1]:+.2f}"
        )
    weight = fit_locator(train, seed, seed)
    assert np.array_equal(weight, fit_locator(train, seed, seed))
    correct = (test.local.mean(axis=-1) >= 0) == test.foreground
    print(f"Four-view foreground control {correct.mean():.1%} in both twins.")


def review_deadline(test: Scenes, events: Mask, full: Float, deadline: float) -> None:
    for name, priority in (
        ("normal views first", ~test.occluded),
        ("occluded views first", test.occluded),
    ):
        seconds = np.where(priority, 6.0, 12.0)[:, None]
        counts = alert_counts(full, events, seconds, QUEUE_THRESHOLD, deadline)
        costly = int(
            np.sum(
                (seconds <= deadline) & (full >= QUEUE_THRESHOLD) & events & test.occluded[:, None]
            )
        )
        utility = counts.timely + 9 * costly
        print(
            f"{name}: {counts.event_alerts}/{counts.positive} event alerts;"
            f" {counts.timely} timely ({costly} occluded), {counts.late} late;"
            f" {counts.false} false alerts = {2 * counts.false} reviewer-minutes;"
            f" timely utility {utility}"
        )


def review_budget(cal: Scenes, test: Scenes, weight: Float, prevalence: float) -> None:
    cal_proposed, cal_events, _ = localization(cal, weight)
    proposed, events, _ = localization(test, weight)
    cheap = risk_scores(test, proposed, 1)
    full = risk_scores(test, proposed, 4)
    cutoff = calibration_cutoff(risk_scores(cal, cal_proposed, 1) ** 2, cal_events, 0.02)
    for name, scores, reads, threshold in (
        ("four views", full, 4, THRESHOLD),
        ("one view", cheap, 1, THRESHOLD),
        ("one view, squared", cheap**2, 1, THRESHOLD),
        ("one view, squared and calibrated", cheap**2, 1, cutoff),
    ):
        alerts = scores >= threshold
        tpr = float(alerts[events].mean())
        fpr = float(alerts[~events].mean())
        rare = events & test.occluded[:, None]
        true, false = expected_counts(tpr, fpr, prevalence)
        print(
            f"{name}: {reads * events.size} reads, cutoff {threshold:.3f},"
            f" event recall {tpr:.1%}, false-alert rate {fpr:.1%},"
            f" occluded {np.sum(alerts & rare)}/{rare.sum()},"
            f" at {prevalence:.1%} prevalence: {true:.1f} true, {false:.1f} false per 1000,"
            f" plug-in precision {precision(true, false):.1%}"
        )
    for label, probe in (
        ("Clear event both catch", events & ~test.occluded[:, None] & (cheap >= THRESHOLD)),
        ("Occluded event one view misses", events & test.occluded[:, None] & (cheap < THRESHOLD)),
    ):
        examples = np.argwhere(probe & (full >= THRESHOLD))
        if len(examples):
            scene, twin = examples[0]
            print(
                f"{label}: scene {scene}, twin {twin}, scores {full[scene, twin]:.3f} vs {cheap[scene, twin]:.3f}"
            )


def review_transfer(test: Scenes, weight: Float, seed: int, prevalence: float) -> None:
    proposed, _, _ = localization(test, weight)
    foreground = np.broadcast_to(test.foreground[:, None], proposed.shape)
    anywhere = foreground | test.context
    for translated, bilingual in ((False, False), (True, False), (True, True)):
        decoded = transfer_labels(proposed, translated=translated, bilingual=bilingual)
        local = score_labels(decoded, foreground)
        scene = score_labels(decoded, anywhere)
        print(
            f"Translated={translated}, bilingual={bilingual}: local {local.sum()}/{local.size}, anywhere {scene.sum()}/{scene.size}"
        )
    reference = np.broadcast_to((test.local.mean(axis=-1) >= 0)[:, None], proposed.shape)
    for task, target in (("foreground", foreground), ("anywhere", anywhere)):
        reference_correct = reference == target
        legacy_correct = proposed == target
        gap = reference_correct.mean(axis=-1) - legacy_correct.mean(axis=-1)
        low, high = paired_interval(gap, seed)
        print(
            f"Four views minus legacy ({task}): {gap.mean():+.1%} across {len(gap)} scenes; 95% paired interval [{low:+.1%}, {high:+.1%}]"
        )
        for twin, context in enumerate(("aligned", "changed context")):
            cases = len(target)
            print(
                f"  {context}: {target[:, twin].sum()}/{cases} positive;"
                f" four views {reference_correct[:, twin].sum()}/{cases},"
                f" legacy {legacy_correct[:, twin].sum()}/{cases} correct"
            )
    true, false = expected_counts(
        float(proposed[foreground].mean()), float(proposed[~foreground].mean()), prevalence
    )
    print(
        f"At {prevalence:.1%} cups under fixed rates: {true:.1f} true and {false:.1f} false cup calls per 1000; precision {precision(true, false):.1%}."
    )


def blind_order(seed: int) -> tuple[int, int]:
    first, second = np.random.default_rng(seed).permutation(2)
    return int(first), int(second)


def review_blind(test: Scenes, weight: Float, seed: int, reveal: bool) -> None:
    proposed, events, margin = localization(test, weight)
    readers = (
        ("legacy labeler", proposed),
        (
            "four-view reader",
            np.broadcast_to((test.local.mean(axis=-1) >= 0)[:, None], proposed.shape),
        ),
    )
    for label, method in zip(("A", "B"), blind_order(seed), strict=True):
        name, decision = readers[method]
        correct = decision == test.foreground[:, None]
        print(
            f"{label}: pooled {correct.mean():.1%}, aligned {correct[:, 0].mean():.1%}, changed context {correct[:, 1].mean():.1%}, occluded {correct[test.occluded].mean():.1%}"
        )
        if reveal:
            print(f"  {label} = {name}")
    if reveal:
        for scene in np.flatnonzero(events[:, 1])[:5]:
            print(
                f"  Scene {scene}: cup={test.foreground[scene]}, aligned margin={margin[scene, 0]:+.2f}, changed margin={margin[scene, 1]:+.2f}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--week", choices=(*WEEKS, "all"), default="all")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--deadline", type=float, default=10.0, metavar="SECONDS")
    parser.add_argument("--prevalence", type=float, default=0.01, metavar="FRACTION")
    parser.add_argument("--reveal", action="store_true", help="Reveal reader identities in W60")
    args = parser.parse_args()
    if args.seed < 0 or args.deadline < 0 or not 0 <= args.prevalence <= 1:
        parser.error("Use a nonnegative seed and deadline and a prevalence in [0, 1].")
    train = Scenes.generate(320, args.seed + 100)
    cal = Scenes.generate(400, args.seed + 200)
    test = Scenes.generate(160, args.seed + 300)
    transfer = Scenes.generate(32, args.seed + 400)
    weight = fit_locator(train, args.seed, args.seed)
    proposed, events, _ = localization(test, weight)
    full = risk_scores(test, proposed, 4)
    print(
        f"Synthetic study, seed {args.seed}. Context twin 0 agrees with the foreground, twin 1 reverses it."
    )
    for week in WEEKS if args.week == "all" else (args.week,):
        print(f"\n{week}")
        if week == "W56":
            review_localization(train, test, args.seed)
        elif week == "W57":
            review_deadline(test, events, full, args.deadline)
        elif week == "W58":
            review_budget(cal, test, weight, args.prevalence)
        elif week == "W59":
            review_transfer(transfer, weight, args.seed, args.prevalence)
        else:
            review_blind(test, weight, args.seed, args.reveal)


if __name__ == "__main__":
    main()
