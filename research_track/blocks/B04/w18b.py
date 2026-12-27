"""W18, second exercise: is a feature without a twin really missing, or is it there in pieces?

A feature of our run may have no twin in the other run, but several features there could still share
its work. We rebuild how strongly it fires from its nearest neighbors in the other run. Half of the
text sets the weights, and the other half gives the score.
"""

from __future__ import annotations

from collections.abc import Callable

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from matplotlib.figure import Figure
from torch import Tensor
from torch.testing import assert_close

from . import course_text, w18
from . import gpt2_core as core
from .gpt2_dictionary import Dictionary

NEIGHBORS, DISTRACTORS = 4, 3
PICKS = 800  # random features that we rebuild
COMMON = 1000  # words. We rebuild every feature without a twin that fires on so many
FIRST, SECOND = 10, 5  # a feature has to fire this often in each half
WAYS = "one neighbor", "four neighbors", "one neighbor and three distractors"
TWIN, NO_TWIN = "with a twin", "without a twin"
OFTEN = f"without a twin, on {COMMON:,} words or more"
STRONG, WEAK = "without a twin, strong", "with a twin, weak"
HALF = 0.5  # a feature is there if the other run explains at least this share of its firing
ONE, PIECES, CHANCE = "one neighbor is enough", "only four together", "only with distractors"
MISSING = "not even four"
STRIDE = 100  # features at a time

Fit = Callable[[Tensor, Tensor], Tensor]
Rebuild = Callable[[Tensor, Tensor, Tensor, Fit], list]


def rebuild(ours: Tensor, neighbors: Tensor, distractors: Tensor, fit: Fit) -> list:
    """Rebuild how strongly one feature fires from features of the other run, in three ways: from
    its nearest neighbor alone, from all four neighbors, and from the nearest neighbor and the three
    distractors. Choose the weights on the first half of the words, with `fit`. Score them on the
    second half, with the share of variance that the rebuilt strengths explain there: 1 minus the
    squared error over the squared distance of `ours` from its average. Return the three scores.
    `ours` is `[word]`, the strength of our feature on every word. `neighbors` is `[word, 4]`, the
    strengths of the four features with the most similar write vectors, the nearest first.
    `distractors` is `[word, 3]`, three features that fire about as often as the other three
    neighbors. `fit(parts, target)` takes `[word, part]` and `[word]` and returns the best weights,
    `[part]`, none of them negative.
    """
    half = len(ours) // 2
    nearest = neighbors[:, :1]
    unseen = ours[half:]
    spread = (unseen - unseen.mean()).square().sum()
    scores = []
    for parts in (nearest, neighbors, torch.cat([nearest, distractors], dim=1)):
        weights = fit(parts[:half], ours[:half])
        missed = (unseen - parts[half:] @ weights).square().sum()
        scores.append(1 - missed / spread)
    return scores


def fit(parts: Tensor, target: Tensor) -> Tensor:
    """The weights with the smallest squared error, none of them negative: `[part]`."""
    from scipy.optimize import nnls

    used = (parts != 0).any(1)  # words where no part fires don't change the best weights
    weights, _ = nnls(parts[used].double().numpy(), target[used].double().numpy())
    return torch.from_numpy(weights).to(parts.dtype)


# Which features, and which parts


def alike_in_frequency(features: Tensor, counts: Tensor, generator: torch.Generator) -> Tensor:
    """For each feature another one of the same run that fires on about as many words."""
    order = counts.argsort(stable=True)
    place = torch.empty_like(order)
    place[order] = torch.arange(len(order))
    step = torch.randint(1, 60, features.shape, generator=generator)
    step *= 2 * torch.randint(0, 2, features.shape, generator=generator) - 1
    return order[(place[features] + step).clamp(0, len(order) - 1)]


class Pair:
    """Two dictionaries, how their features fire on the same words, and which of ours have a twin."""

    def __init__(
        self,
        runs: tuple[Dictionary, Dictionary],
        fired: tuple[course_text.Firings, course_text.Firings],
        found: w18.Match,
        words: int,
    ) -> None:
        self.words, self.half = words, words // 2
        self.write = [F.normalize(run.write, dim=1) for run in runs]
        self.fired = fired
        self.twin = found.mutual & (found.cosine > w18.CUTOFF)
        first, second = (
            torch.bincount(self.fired[0].feature[part], minlength=len(self.twin))
            for part in (self.fired[0].word < self.half, self.fired[0].word >= self.half)
        )
        self.counts, self.often = first + second, (first >= FIRST) & (second >= SECOND)

    def parts(self, picks: Tensor, seed: int = 0) -> tuple[Tensor, Tensor]:
        """The four nearest neighbors of each feature, and three distractors."""
        ours, theirs = self.write
        near = [(ours[some] @ theirs.T).topk(NEIGHBORS, 1).indices for some in picks.split(STRIDE)]
        counts = self.fired[1].counts(len(theirs))
        generator = torch.Generator().manual_seed(seed)
        neighbors = torch.cat(near)
        return neighbors, alike_in_frequency(neighbors[:, 1:], counts, generator)

    def scores(self, rebuild: Rebuild, picks: Tensor) -> Tensor:
        """Your three scores for each of our features, `[feature, 3]`."""
        found = []
        for some, near, others in zip(
            picks.split(STRIDE), *(one.split(STRIDE) for one in self.parts(picks)), strict=True
        ):
            target = self.fired[0].table(some, self.words)
            both = torch.cat([near, others], 1)
            different, place = both.unique(return_inverse=True)
            table = self.fired[1].table(different, self.words)
            for row in range(len(some)):
                part = table[:, place[row]]
                scores = rebuild(target[:, row], part[:, :NEIGHBORS], part[:, NEIGHBORS:], fit)
                found.append([float(one) for one in scores])
        return torch.tensor(found)


def compare(ours: Dictionary, theirs: Dictionary, states: Tensor) -> Pair:
    """Run two dictionaries on the same `[word, 768]` states and match their features."""
    fired = firings(ours, states), firings(theirs, states)
    found, _ = w18.match(*(F.normalize(run.write, dim=1) for run in (ours, theirs)))
    return Pair((ours, theirs), fired, found, len(states))


def firings(run: Dictionary, states: Tensor) -> course_text.Firings:
    """Which features of a dictionary fire on `[word, 768]` states, and how strongly."""
    found = []
    for start in range(0, len(states), 2048):
        codes = run.encode(states[start : start + 2048])
        word, feature = codes.nonzero(as_tuple=True)
        found.append((word + start, feature, codes[word, feature]))
    return course_text.Firings(*(torch.cat(part) for part in zip(*found, strict=True)))


# The experiment


def middle(values: Tensor) -> dict:
    """The median, with a bootstrap interval over features."""
    generator = torch.Generator().manual_seed(0)
    picks = torch.randint(len(values), (2000, len(values)), generator=generator)
    draws = values[picks].median(1).values
    return {
        "median": values.median().item(),
        "interval": draws.quantile(torch.tensor([0.025, 0.975])).tolist(),
    }


def describe(scores: Tensor) -> dict:
    """The middle scores of some features, and how many of the features are there."""
    one, four, control = (scores >= HALF).T
    kinds = {ONE: one, PIECES: four & ~one, CHANCE: control & ~one, MISSING: ~four & ~one}
    return (
        {"features": len(scores)}
        | {way: middle(scores[:, column]) for column, way in enumerate(WAYS)}
        | {name: some.float().mean().item() for name, some in kinds.items()}
    )


def groups(pair: Pair, picks: Tensor, scores: Tensor) -> dict:
    """The three scores for some groups of features."""
    twin = pair.twin[picks]
    fired = pair.fired[0]
    total = torch.zeros(len(pair.twin)).index_add_(0, fired.feature, fired.strength)
    strength = (total / pair.counts.clamp(min=1))[picks]
    strong = strength > strength.median()
    return {
        name: describe(scores[some])
        for name, some in {
            TWIN: twin,
            NO_TWIN: ~twin,
            WEAK: twin & ~strong,
            STRONG: ~twin & strong,
        }.items()
    }


def random_picks(pair: Pair, count: int) -> Tensor:
    able = pair.often.nonzero()[:, 0]
    order = torch.randperm(len(able), generator=torch.Generator().manual_seed(0))
    return able[order[:count]].sort().values


@torch.no_grad()
def experiment(rebuild: Rebuild = rebuild, picks: int = PICKS) -> dict:
    """Rebuild features of our run from features of the other run."""
    words, (runs, fired, matches) = course_text.words(), w18.both_runs()
    pair = Pair(
        (runs["family"], runs["other run"]),
        (fired["family"], fired["other run"]),
        matches["family"],
        len(words),
    )
    chosen = random_picks(pair, picks)
    scores = pair.scores(rebuild, chosen)
    result = {"words": pair.words, "features that fire enough": int(pair.often.sum())}
    result["groups"] = groups(pair, chosen, scores)
    common = (pair.often & ~pair.twin & (pair.counts >= COMMON)).nonzero()[:, 0][:picks]
    result["groups"][OFTEN] = describe(pair.scores(rebuild, common))
    result["scores"] = {
        name: [[round(value, 2) for value in row] for row in scores[some].tolist()]
        for name, some in ((TWIN, pair.twin[chosen]), (NO_TWIN, ~pair.twin[chosen]))
    }
    result["example"] = example(pair, chosen, scores, words)
    return result


def example(pair: Pair, picks: Tensor, scores: Tensor, words: Tensor) -> dict:
    """The feature without a twin that gains most from three more neighbors, on its best words."""
    gain = (scores[:, 1] - scores[:, 0]).masked_fill(pair.twin[picks], -1)
    row = int(gain.argmax())
    feature = picks[row : row + 1]
    near, _ = pair.parts(feature)
    ours = pair.fired[0].table(feature, pair.words)[:, 0]
    theirs = pair.fired[1].table(near[0].sort().values, pair.words)[:, near[0].argsort().argsort()]
    shown = []
    for part in range(NEIGHBORS):  # where our feature fires most beside this neighbor
        beside = (ours * (theirs[:, part] > 0)).argmax()
        shown.append(int(beside))
    return {
        "feature": int(feature),
        "fires on": int(pair.counts[feature]),
        "scores": [round(one, 2) for one in scores[row].tolist()],
        "words": [
            {
                "text": course_text.excerpt(words, place, 4, 0),
                "ours": ours[place].item(),
                "neighbors": theirs[place].tolist(),
            }
            for place in dict.fromkeys(shown)
        ],
    }


# What we print and draw


def cell(row: dict) -> str:
    low, high = row["interval"]
    return f"{row['median']:.2f} [{low:.2f}, {high:.2f}]"


def table(found: dict) -> list[str]:
    titles = "one neighbor", "four neighbors", "one + 3 distractors"
    lines = [f"{'':<42}{'n':>5}" + "".join(f"{title:>22}" for title in titles)]
    for name, row in found.items():
        lines.append(
            f"  {name:<40}{row['features']:>5}" + "".join(f"{cell(row[way]):>22}" for way in WAYS)
        )
    return lines


def shares(found: dict) -> list[str]:
    kinds = ONE, PIECES, CHANCE, MISSING
    lines = [f"{'':<42}" + "".join(f"{kind:>25}" for kind in kinds)]
    for name, row in found.items():
        lines.append(f"  {name:<40}" + "".join(f"{100 * row[kind]:>24.0f}%" for kind in kinds))
    return lines


def summary(result: dict) -> str:
    """Every number that the guide quotes, then one feature with its four neighbors."""
    shown = result["example"]
    lines = [
        "how much of a feature's firing we can rebuild on new text: median share of variance",
        *table(result["groups"]),
        (
            f"(random features among the {result['features that fire enough']:,} that fire at least "
            f"{FIRST} times in the first half and {SECOND} in the second)"
        ),
        "",
        f"which parts explain at least {100 * HALF:.0f}% of the variance?",
        *shares(result["groups"]),
        "",
        (
            f"feature {shown['feature']} has no twin and fires on {shown['fires on']} words. Rebuilt "
            f"from one neighbor: {shown['scores'][0]:.2f}, from four: {shown['scores'][1]:.2f}"
        ),
        f"  {'ours':>6}   its four neighbors in the other run",
    ]
    for row in shown["words"]:
        theirs = "".join(f"{one:>7.1f}" for one in row["neighbors"])
        lines.append(f"  {row['ours']:>6.1f}  {theirs}   {row['text']}")
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """One dot per feature: rebuilt from one neighbor, and from four."""
    figure, axes = plt.subplots(1, 2, figsize=(8.8, 5.2), sharey=True, layout="constrained")
    for axis, name, color in zip(axes, (TWIN, NO_TWIN), (core.BLUE, core.ORANGE), strict=True):
        scores = torch.tensor(result["scores"][name]).clamp(min=-0.05)
        row = result["groups"][name]
        axis.plot([0, 1], [0, 1], color=core.MUTED, linewidth=1.2, linestyle=(0, (4, 3)))
        axis.plot(scores[:, 0], scores[:, 1], "o", color=color, markersize=4, alpha=0.4, mew=0)
        at = [row[way]["median"] for way in WAYS[:2]]
        axis.plot(*at, "o", color=core.INK, markersize=10, markerfacecolor="white", mew=2.5)
        axis.annotate(
            f"middle feature: {at[0]:.2f}, then {at[1]:.2f}",
            at,
            xytext=(0.98, 0.04),
            ha="right",
            va="bottom",
            fontweight="bold",
            color=core.INK,
            arrowprops={"arrowstyle": "-", "color": core.INK, "shrinkB": 6},
        )
        axis.set_title(
            f"{row['features']} features {name}", loc="left", color=color, fontweight="bold"
        )
        axis.set_xlabel("Rebuilt from its nearest neighbor", color=core.MUTED)
        axis.set_xlim(-0.08, 1.02)
        axis.set_ylim(-0.08, 1.02)
        axis.set_aspect("equal")
        core.style(axis, grid="both")
    axes[0].set_ylabel("Rebuilt from four neighbors", color=core.MUTED)
    return core.titled(
        figure, "How much of a feature's firing can the other run rebuild on new text?"
    )


# The check


def check(function: Rebuild) -> None:
    for seed, words in ((0, 60), (1, 91)):
        check_with(function, seed, words)


def check_with(function: Rebuild, seed: int, words: int) -> None:
    generator = torch.Generator().manual_seed(seed)

    def fires(*size: int) -> Tensor:
        return torch.rand(*size, generator=generator) * (
            torch.rand(*size, generator=generator) < 0.6
        )

    neighbors, distractors = fires(words, NEIGHBORS), fires(words, DISTRACTORS)
    # The two halves follow slightly different rules, so it matters where you fit and where you score
    drift = torch.linspace(0, 1, words)[:, None]
    rule = torch.tensor([1.0, 0.8, 0.5, 0.9]) * (1 - 0.4 * drift) + drift * fires(1, NEIGHBORS)
    ours = (neighbors * rule).sum(1) + 0.3 * fires(words) + 0.2
    seen: list[tuple[int, int]] = []

    def watched(parts: Tensor, target: Tensor) -> Tensor:
        assert parts.ndim == 2 and target.ndim == 1 and len(parts) == len(target), (
            "`fit` takes the parts as [word, part] and the target as [word], for the same words. "
            "`neighbors[:, :1]` keeps the second dimension."
        )
        seen.append((len(parts), parts.shape[1]))
        return fit(parts, target)

    given = ours.clone(), neighbors.clone(), distractors.clone()
    answer = function(*given, watched)
    for name, now, before in zip(
        ("ours", "neighbors", "distractors"), given, (ours, neighbors, distractors), strict=True
    ):
        assert_close(now, before, msg=f"Your function changed `{name}` itself.")
    assert isinstance(answer, (list, tuple, Tensor)) and len(answer) == 3, (
        "Return three scores: one neighbor, four neighbors, one neighbor with three distractors."
    )
    found = [float(one) for one in answer]
    assert seen, "Choose the weights with `fit`."
    ways = neighbors[:, :1], neighbors, torch.cat([neighbors[:, :1], distractors], 1)
    half = words // 2

    def score(parts: Tensor, trained: slice, scored: slice, centered: bool = True) -> float:
        weights = fit(parts[trained], ours[trained])
        target = ours[scored]
        spread = target - target.mean() if centered else target
        return (
            1 - (target - parts[scored] @ weights).square().sum() / spread.square().sum()
        ).item()

    first, second, every = slice(None, half), slice(half, None), slice(None)

    def same(values: list[float]) -> bool:
        return all(abs(one - other) < 1e-3 for one, other in zip(found, values, strict=True))

    wrong = {
        "You scored the same words that chose the weights. More parts always look better there.": [
            score(parts, first, first) for parts in ways
        ],
        "The second half has to stay unseen. Choose the weights on the first half only.": [
            score(parts, every, second) for parts in ways
        ],
        "Fit on the first half and score on the second, not the other way round.": [
            score(parts, second, first) for parts in ways
        ],
        "Score only the second half. The first one chose the weights.": [
            score(parts, first, every) for parts in ways
        ],
        "All words chose your weights, and all words gave the score. Keep half of them unseen.": [
            score(parts, every, every) for parts in ways
        ],
        "Compare the error with the distance of `ours` from its average, not from zero.": [
            score(parts, first, second, centered=False) for parts in ways
        ],
        "Give the distractors the nearest neighbor as company, as the four neighbors have it.": [
            *(score(parts, first, second) for parts in ways[:2]),
            score(distractors, first, second),
        ],
        "That's the share you missed. Subtract it from 1.": [
            1 - score(parts, first, second) for parts in ways
        ],
    }
    right = [score(parts, first, second) for parts in ways]
    for message, values in wrong.items():
        assert same(right) or not same(values), message
    assert not same([right[0], right[2], right[1]]), (
        "Return the four neighbors second and the distractors third."
    )
    for name, one, wanted in zip(WAYS, found, right, strict=True):
        assert abs(one - wanted) < 1e-3, (
            f"The score for {name} is off. Fit the weights on the first half of the words, then "
            "compare your rebuilt strengths with `ours` on the second half."
        )


BROKEN = '''
def broken_rebuild(ours, neighbors, distractors, fit):
    nearest = neighbors[:, :1]
    half = len(ours) // 2
    ours = ours[:half]
    spread = (ours - ours.mean()).square().sum()
    scores = []
    for parts in (nearest, neighbors, torch.cat([nearest, distractors], dim=1)):
        weights = fit(parts[:half], ours)
        scores.append(1 - (ours - parts[:half] @ weights).square().sum() / spread)
    return scores
'''
BROKEN_RUN = "w18b.experiment(rebuild=broken_rebuild)"


if __name__ == "__main__":
    core.command("W18b", experiment, summary, draw)
