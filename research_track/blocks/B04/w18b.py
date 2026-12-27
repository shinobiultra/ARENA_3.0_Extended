"""W18, second exercise: is a feature without a twin really missing?

A feature of our run may have no twin in the other run, but one or a few features there could still
do its work. We rebuild how strongly it fires from up to four features of the other run. Half of the
text chooses them and their weights, and the other half gives the score.
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import combinations

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor
from torch.testing import assert_close

from . import course_text, w18
from . import gpt2_core as core
from .w16b import apart

PARTS = 4
SEEDS = 151, 241  # for the check: here every mistake below gives another answer
PICKS = 800  # random features that we rebuild
DIRECTION, FIRING, OWN = "by direction", "by firing", "from our own run"
SETS = DIRECTION, FIRING, OWN  # where the four parts come from
TWIN, NO_TWIN = "with a twin", "without a twin"
STRONG, WEAK = "without a twin, fires strongly", "with a twin, fires weakly"  # half of all features
HALF = 0.5  # a feature is there if a few others explain this share of its firing
ONE, FEW, ALIKE, MISSING = "one neighbor", "a few together", "found by firing", "missing"
KINDS = ONE, FEW, ALIKE, MISSING
OTHERS = 0.3, 0.7  # other shares that we could ask for
THEIR_COPY, THEIR_REST = "the other run's copy", "that copy without the 4 nearest features"
OWN_COPY, OWN_REST = "our own run's copy", "our copy without the 4 nearest features"
WITHOUT, MOVED = "our copy without the feature itself", "the state with an error from another word"
COPIES = THEIR_COPY, THEIR_REST, OWN_COPY, OWN_REST, WITHOUT, MOVED  # what we read features from

Fit = Callable[[Tensor, Tensor], Tensor]
Rebuild = Callable[[Tensor, Tensor, Fit], list]


def rebuild(ours: Tensor, parts: Tensor, fit) -> list:
    """Rebuild how strongly one of our features fires from features of the other run. Do it with one
    part, with two, with three and with four. For each number, try every group of that many parts,
    and keep the group with the smallest squared error. Its score is the share of variance that it
    explains on the second half of the words: 1 minus the squared error over the squared distance of
    `ours` from its average there. Decide which words may choose the group and its weights.
    Break ties in a fixed order using only those same words. Return the four scores.
    `ours` is `[word]`, the strength of our feature on every word. `parts` is `[word, 4]`,
    the strengths of four features of the other run. `fit(some, target)` takes
    `[word, part]` and `[word]` and returns the best weights,
    `[part]`, none of them negative.
    """
    half = len(ours) // 2
    unseen = ours[half:]
    spread = (unseen - unseen.mean()).square().sum()
    scores = []
    for number in range(1, 5):
        tried = []
        for group in combinations(range(4), number):
            some = parts[:, list(group)]
            weights = fit(some[:half], ours[:half])
            seen, new = (ours - some @ weights).square().split([half, len(unseen)])
            tried.append((seen.sum().item(), new.sum().item()))
        _, missed = min(tried, key=lambda errors: errors[0])  # the second half may not break a tie
        scores.append(1 - missed / spread.item())
    return scores


def fit(parts: Tensor, target: Tensor) -> Tensor:
    """The weights with the smallest squared error, none of them negative: `[part]`."""
    from scipy.optimize import nnls

    used = (parts != 0).any(1)  # words where no part fires don't change the best weights
    weights, _ = nnls(parts[used].double().numpy(), target[used].double().numpy())
    return torch.from_numpy(weights).to(parts.dtype)


# Which features, and which parts


class Table:
    """How some features of our run fire, with four parts for each, from `w18_table`."""

    def __init__(self, arrays: dict[str, Tensor], words: int) -> None:
        self.kept = {
            name.removeprefix("rebuild, "): one
            for name, one in arrays.items()
            if name.startswith("rebuild, ")
        }
        self.words = words

    def strengths(self, run: int, columns: Tensor) -> Tensor:
        """`[word, column]`, for a few features of our run (0) or the other one (1)."""
        start, word, strength = (
            self.kept[f"{key}, {run}"] for key in ("start", "word", "strength")
        )
        table = torch.zeros(self.words, len(columns))
        for place, column in enumerate(columns.tolist()):
            some = slice(int(start[column]), int(start[column + 1]))
            table[word[some], place] = strength[some]
        return table

    def given(self, row: int, name: str) -> tuple[Tensor, Tensor]:
        """What your function gets for one feature: its strengths, and those of four parts."""
        ours = self.strengths(0, self.kept["column"][row : row + 1])[:, 0]
        return ours, self.strengths(0 if name == OWN else 1, self.kept[name][row])

    def scores(self, rebuild: Rebuild, rows: Tensor, again: bool = False) -> dict[str, Tensor]:
        """Your four scores for each feature and each way to choose the parts, `[feature, 4]`. With
        `again`, the second half of the words is the first half once more."""
        found: dict[str, list] = {name: [] for name in SETS}
        threads = torch.get_num_threads()
        torch.set_num_threads(1)  # thousands of small sums: sharing them out takes longer
        for row in rows.tolist():
            for name, scores in found.items():
                ours, parts = self.given(row, name)
                if again:
                    half = self.words // 2
                    ours, parts = (torch.cat([one[:half]] * 2) for one in (ours, parts))
                scores.append([float(one) for one in rebuild(ours, parts, fit)])
        torch.set_num_threads(threads)
        return {name: torch.tensor(rows) for name, rows in found.items()}


# The experiment


def smallest(scores: Tensor, enough: float = HALF) -> Tensor:
    """The smallest number of parts that is enough, for each row of four scores. 0 if none is."""
    there = scores >= enough
    return torch.where(there.any(1), there.int().argmax(1) + 1, 0)


def kinds(scores: dict[str, Tensor], enough: float = HALF) -> dict[str, float]:
    """The shares of features that need one neighbor or a few, that only features with another
    direction can rebuild, and that nothing here can."""
    near, alike = (smallest(scores[name], enough) for name in (DIRECTION, FIRING))
    found = {ONE: near == 1, FEW: near > 1, ALIKE: (near == 0) & (alike > 0)}
    found[MISSING] = (near == 0) & (alike == 0)
    return {name: some.float().mean().item() for name, some in found.items()}


def describe(scores: dict[str, Tensor]) -> dict:
    """How many of some features are there, and how many parts that takes."""
    rows = {}
    for name, part in scores.items():
        needs = torch.bincount(smallest(part), minlength=PARTS + 1).tolist()
        rows[name] = {
            "parts needed": dict(zip(("none", "1", "2", "3", "4"), needs, strict=True)),
            "middle scores": part.median(0).values.tolist(),
        }
    return {
        "features": len(scores[DIRECTION]),
        "kinds": kinds(scores),
        "sets of parts": rows,
        "missing at": {str(enough): kinds(scores, enough)[MISSING] for enough in OTHERS},
    }


def from_copies(table: Table, rows: Tensor) -> dict:
    """The same bar for features that we read from a whole copy of the state instead of four parts."""
    found = {name: table.kept[f"from {name}"][rows] for name in COPIES}
    return {
        "features": len(rows),
        "copies": {
            name: {
                "at least half": (scores >= HALF).float().mean().item(),
                "interval": core.interval(scores >= HALF),
                "middle score": scores.median().item(),
            }
            for name, scores in found.items()
        },
    }


def among(scores: dict[str, Tensor], some: Tensor) -> dict[str, Tensor]:
    return {name: part[some] for name, part in scores.items()}


@torch.no_grad()
def experiment(rebuild: Rebuild = rebuild) -> dict:
    """Rebuild features of our run from features of the other run."""
    arrays, facts = w18.table()
    table = Table(arrays, facts["words"])
    *rows, familiar = range(len(table.kept["picks"]))  # the last one is the feature on *model*
    chosen = torch.tensor(rows)
    scores, strong = table.scores(rebuild, chosen), table.kept["average strength"][chosen]
    twin, strong = table.kept["twin"][chosen], strong > strong.median()
    missing = (smallest(scores[DIRECTION]) == 0) & (smallest(scores[FIRING]) == 0)
    groups = {NO_TWIN: ~twin, STRONG: ~twin & strong, TWIN: twin, WEAK: twin & ~strong}
    return {
        "words": table.words,
        "features that fire enough": int(arrays["fires often"].sum()),
        "groups": {name: describe(among(scores, some)) for name, some in groups.items()},
        "without a twin, scored on the first half": describe(
            table.scores(rebuild, chosen[~twin], again=True)
        ),
        "missing, read from a whole copy": {
            name: from_copies(table, chosen[missing & some])
            for name, some in ((NO_TWIN, ~twin), (TWIN, twin))
        },
        "on model": {
            "feature": int(table.kept["picks"][familiar]),
            "scores": table.scores(rebuild, torch.tensor([familiar]))[DIRECTION][0].tolist(),
        },
        "example": example(table, chosen[~twin], scores[DIRECTION][~twin]),
    }


def example(table: Table, rows: Tensor, scores: Tensor) -> dict:
    """A feature that takes a few neighbors together: the one that gains most from the others."""
    gain = scores.amax(1) - scores[:, 0].clamp(min=0)
    row = int(gain.masked_fill(smallest(scores) < 2, -1).argmax())
    ours, theirs = table.given(int(rows[row]), DIRECTION)
    # where our feature fires most beside each neighbor
    shown = [int((ours * (theirs[:, part] > 0)).argmax()) for part in range(PARTS)]
    words = course_text.words()
    return {
        "feature": int(table.kept["picks"][rows[row]]),
        "fires on": int((ours > 0).sum()),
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


def summary(result: dict) -> str:
    """Every number that the guide quotes, then one feature with its four neighbors."""
    shown, percent = result["example"], w18.percent
    groups = result["groups"] | {
        "without a twin, scored on seen words": result["without a twin, scored on the first half"]
    }
    lines = [
        f"of 100 features: what explains at least {HALF:.0%} of the firing on new text?",
        f"{'':<38}{'n':>5}" + "".join(f"{kind:>18}" for kind in KINDS),
    ]
    for name, row in groups.items():
        cells = "".join(f"{number:>18}" for number in of_a_hundred(row["kinds"]))
        lines.append(f"  {name:<36}{row['features']:>5}{cells}")
    lines += [
        (
            f"(random features among the {result['features that fire enough']:,} that fire at least "
            "10 times in the first half and 5 in the second. Strongly: more than the median)"
        ),
        "",
        "how many parts are enough, and the middle score with 1, 2, 3 and 4 parts",
        f"{'':<38}" + "".join(f"{head:>6}" for head in ("1", "2", "3", "4", "none")),
    ]
    for name in (NO_TWIN, TWIN):
        for kind, row in result["groups"][name]["sets of parts"].items():
            needs = "".join(
                f"{row['parts needed'][key]:>6}" for key in ("1", "2", "3", "4", "none")
            )
            middle = "".join(f"{one:>7.2f}" for one in row["middle scores"])
            lines.append(f"  {f'{name}, {kind}':<36}{needs}   {middle}")
    lines += ["", "missing if we ask for another share than half"]
    for name in (NO_TWIN, TWIN):
        shares = result["groups"][name]["missing at"]
        lines.append(
            f"  {name:<36}" + "   ".join(f"{at}: {percent(one)}" for at, one in shares.items())
        )
    lines += [
        "",
        "the missing features, read from a whole copy: at least half explained, middle score",
        "  Fit one multiplier per feature on the first half. Move errors within each half only.",
    ]
    for name, group in result["missing, read from a whole copy"].items():
        lines.append(f"  {name}, {group['features']} features")
        for source, row in group["copies"].items():
            low, high = row["interval"]
            share = f"{percent(row['at least half'])} [{percent(low)}, {percent(high)}]"
            lines.append(f"    {source:<44}{share:>16}{row['middle score']:>8.2f}")
    familiar = result["on model"]
    lines += [
        "",
        (
            f"feature {familiar['feature']}, the strongest one on *model*: "
            f"{', '.join(f'{one:.2f}' for one in familiar['scores'])} with 1 to 4 neighbors"
        ),
        (
            f"feature {shown['feature']} has no twin and fires on {shown['fires on']} words. Its "
            f"scores with 1 to 4 neighbors: {', '.join(f'{one:.2f}' for one in shown['scores'])}"
        ),
        f"  {'ours':>6}   its four neighbors in the other run",
    ]
    for row in shown["words"]:
        theirs = "".join(f"{one:>7.1f}" for one in row["neighbors"])
        lines.append(f"  {row['ours']:>6.1f}  {theirs}   {row['text']}")
    return "\n".join(lines)


def of_a_hundred(shares: dict[str, float]) -> list[int]:
    """Whole numbers that add up to 100, as close to the shares as possible."""
    exact = [100 * shares[kind] for kind in KINDS]
    whole = [int(one) for one in exact]
    order = sorted(range(len(exact)), key=lambda place: whole[place] - exact[place])
    for place in order[: 100 - sum(whole)]:
        whole[place] += 1
    return whole


def draw(result: dict) -> Figure:
    """Of 100 features, how many are there? One square per feature."""
    figure, axes = plt.subplots(1, 2, figsize=(9.2, 3.3), layout="constrained")
    looks = (
        (core.BLUE, core.BLUE, "one neighbor is enough"),
        (core.AQUA, core.AQUA, "it takes a few neighbors"),
        (core.ORANGE, core.ORANGE, "found by when they fire"),
        ("#d5d9e0", core.INK, "four aren't enough"),
    )
    for axis, name in zip(axes, (NO_TWIN, TWIN), strict=True):
        numbers = of_a_hundred(result["groups"][name]["kinds"])
        ends = torch.tensor(numbers).cumsum(0).tolist()
        for place in range(100):
            down, across = divmod(place, 10)
            color = looks[sum(place >= end for end in ends)][0]
            axis.add_patch(plt.Rectangle((across + 0.06, down + 0.06), 0.88, 0.88, color=color))
        middles = [(end - number / 2) / 10 for number, end in zip(numbers, ends, strict=True)]
        for (_, color, label), number, height in zip(
            looks, numbers, apart(middles, 1.05), strict=True
        ):
            axis.text(10.5, height, f"{number}", color=color, va="center", fontweight="bold")
            axis.text(12.1, height, label, color=color, va="center", fontweight="bold")
        axis.set_xlim(0, 21.5)
        axis.set_ylim(10, 0)
        axis.set_aspect("equal")
        axis.axis("off")
        axis.set_title(f"100 features {name}", loc="left", color=core.INK, fontweight="bold")
    return core.titled(figure, "Can the other run rebuild how a feature fires?")


# The check


def check(function: Rebuild) -> None:
    for seed, words in ((SEEDS[0], 60), (SEEDS[1], 92)):
        check_with(function, seed, words)
    check_tie(function)


def check_tie(function: Rebuild) -> None:
    """The first two parts are equal on the first half. On the second, one of them is our feature. So
    whoever may only look at the first half finds it in one order of the parts and not in the other."""
    generator = torch.Generator().manual_seed(0)
    ours, *others = torch.rand(4, 60, generator=generator)
    twin, other = ours.clone(), torch.cat([ours[:30], others[0][30:]])
    found = [
        float(function(ours.clone(), torch.stack([*pair, *others[1:]], dim=1), fit)[0])
        for pair in ((twin, other), (other, twin))
    ]
    assert min(found) < 0.99, (
        "Two groups were equally good on the first half, and the second half chose between them. "
        "(`min` does that if you give it pairs of errors.) Compare only the errors of the first half."
    )


def planted(seed: int, words: int) -> tuple[Tensor, Tensor]:
    """A feature and four parts. The two halves follow different rules, so it matters where you
    choose, fit and score. As in GPT-2, the feature is silent on many words."""
    generator = torch.Generator().manual_seed(seed)

    def fires(*size: int) -> Tensor:
        strong = torch.rand(*size, generator=generator)
        return strong * (torch.rand(*size, generator=generator) < 0.6)

    parts = fires(words, PARTS)
    late = (torch.arange(words) >= words // 2)[:, None]
    early_rule, late_rule = torch.rand(2, PARTS, generator=generator)
    ours = (parts * torch.where(late, late_rule, early_rule)).sum(1) + 0.4 * fires(words) + 0.2
    ours[::4] = 0
    return ours, parts


def answers(ours: Tensor, parts: Tensor) -> tuple[list[float], dict[str, list[float]]]:
    """The right scores, and the scores of some tempting mistakes with what we say about them."""
    half = len(ours) // 2
    first, second, every = slice(None, half), slice(half, None), slice(None)

    def missed(group: tuple[int, ...], trained: slice, scored: slice, own: Fit = fit) -> float:
        some = parts[:, list(group)]
        weights = own(some[trained], ours[trained])
        return (ours[scored] - some[scored] @ weights).square().sum().item()

    def score(
        group: tuple[int, ...], trained: slice, scored: slice, centered: bool = True
    ) -> float:
        target = ours[scored]
        spread = (target - target.mean() if centered else target).square().sum().item()
        return 1 - missed(group, trained, scored) / spread

    def scores(trained: slice, chosen: slice, scored: slice, centered: bool = True) -> list[float]:
        groups = (
            min(combinations(range(PARTS), number), key=lambda one: missed(one, trained, chosen))
            for number in range(1, PARTS + 1)
        )
        return [score(group, trained, scored, centered) for group in groups]

    grown: list[tuple[int, ...]] = [()]
    for _ in range(PARTS):
        longer = [(*grown[-1], one) for one in range(PARTS) if one not in grown[-1]]
        grown.append(min(longer, key=lambda one: missed(one, first, first)))
    right = scores(first, first, second)
    wrong = {
        "You scored the same words that chose the parts and weights. More parts always look better "
        "there.": scores(first, first, first),
        "The second half chose your group of parts. It has to stay unseen until the score.": (
            scores(first, second, second)
        ),
        "The second half has to stay unseen. Choose parts and weights on the first half only.": (
            scores(every, every, second)
        ),
        "Choose on the first half and score on the second, not the other way round.": (
            scores(second, second, first)
        ),
        "Score only the second half. The first one chose the weights.": scores(first, first, every),
        "All words chose your weights, and all words gave the score. Keep half of them unseen.": (
            scores(every, every, every)
        ),
        "Compare the error with the distance of `ours` from its average, not from zero.": (
            scores(first, first, second, centered=False)
        ),
        "You took the first one, two and three parts. Try every group of each size.": [
            score(tuple(range(number)), first, second) for number in range(1, PARTS + 1)
        ],
        "You kept the best single part and added to it. The best pair may not contain it, so try "
        "every group of each size.": [score(group, first, second) for group in grown[1:]],
        "That's the share you missed. Subtract it from 1.": [1 - one for one in right],
    }
    return right, wrong


def check_with(function: Rebuild, seed: int, words: int) -> None:
    ours, parts = planted(seed, words)
    fitted = 0

    def watched(some: Tensor, target: Tensor) -> Tensor:
        nonlocal fitted
        assert some.ndim == 2 and target.ndim == 1 and len(some) == len(target), (
            "`fit` takes the parts as [word, part] and the target as [word], for the same words. "
            "`parts[:, [0]]` keeps the second dimension."
        )
        fitted += 1
        return fit(some, target)

    given = ours.clone(), parts.clone()
    answer = function(*given, watched)
    for name, now, before in zip(("ours", "parts"), given, (ours, parts), strict=True):
        assert_close(now, before, msg=f"Your function changed `{name}` itself.")
    assert isinstance(answer, (list, tuple, Tensor)) and len(answer) == PARTS, (
        "Return four scores: with one part, with two, with three and with four."
    )
    found = [float(one) for one in answer]
    assert fitted, "Choose the weights with `fit`."

    def same(values: list[float]) -> bool:
        return all(abs(one - other) < 1e-3 for one, other in zip(found, values, strict=True))

    right, wrong = answers(ours, parts)
    for message, values in wrong.items():
        assert same(right) or not same(values), message
    for number, one, wanted in zip(range(1, PARTS + 1), found, right, strict=True):
        assert abs(one - wanted) < 1e-3, (
            f"The score with {number} of the parts is off. Choose the group and its weights on the "
            "first half of the words, all of them. Then compare your rebuilt strengths with `ours` "
            "on the whole second half."
        )


BROKEN = '''
def broken_rebuild(ours, parts, fit):
    from itertools import combinations

    half = len(ours) // 2
    unseen = ours[half:]
    spread = (unseen - unseen.mean()).square().sum()
    scores = []
    for number in range(1, 5):
        missed = []
        for group in combinations(range(4), number):
            some = parts[:, list(group)]
            weights = fit(some[:half], ours[:half])
            missed.append((unseen - some[half:] @ weights).square().sum())
        scores.append(1 - min(missed) / spread)
    return scores
'''
BROKEN_RUN = "w18b.experiment(rebuild=broken_rebuild)"


if __name__ == "__main__":
    core.command("W18b", experiment, summary, draw)
