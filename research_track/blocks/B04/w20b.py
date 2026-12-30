"""W20, second exercise: many features show the same word ten times. Do the examples tell them apart?

We describe a feature by its word and the words that stand before it in the ten strongest examples.
Then we test every description twice: on its own feature, and on the other features with that word.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from torch import Tensor
from torch.testing import assert_close

from . import course_text, w20
from . import gpt2_core as core

WIDTH = 24576
NAMED = w20.PAIRS  # a description has to name this many places in the new text
SHOWN = " the"
EXAMPLES = (4200, 2982)  # two features for the opening, chosen after we knew the results
ALWAYS = 0.9  # of the word's places. There's little left to gain above this rate
RATES = ("its own description", "borrowed descriptions", "wherever the word appears")

OwnAndBorrowed = Callable[[Tensor, Tensor, Tensor, Tensor, int], tuple[Tensor, Tensor, Tensor]]


def own_and_borrowed(
    old: Tensor, old_before: Tensor, new: Tensor, new_before: Tensor, k: int = 10
) -> tuple[Tensor, Tensor, Tensor]:
    """Take the places where one word appears, and the features that all show this word in their
    strongest examples. Describe each feature by the words before its `k` strongest old places. A
    description names a new place if one of its words stands before it. Return three rates per
    feature, each `[feature]`: how often the feature fires at the new places that its own
    description names, how often it fires at the places that another feature's description names
    (the average over all the other descriptions), and how often it fires at any new place.

    `old` is `[old place, feature]`, how strongly each feature fires at each place, and 0 where it's
    silent. `old_before` is `[old place]`, the word (token id) before each place. `new` and
    `new_before` are the same for the new text. Every description names at least one new place.
    """
    shown = old_before[old.topk(k, dim=0).indices]  # [k, description]
    named = (new_before[:, None, None] == shown).any(1).float()  # [new place, description]
    fires = (new > 0).float()  # [new place, feature]
    rates = named.T @ fires / named.sum(0)[:, None]  # [description, feature]
    own = rates.diagonal()
    borrowed = (rates.sum(0) - own) / (len(rates) - 1)
    return own, borrowed, fires.mean(0)


# One word after another


class Group(NamedTuple):
    """One word, and the features that show it ten times and name enough places in the new text.

    `old` and `new` hold strengths, `[place of the word, feature]`."""

    word: int
    features: Tensor
    old: Tensor
    old_before: Tensor  # the word before each place
    new: Tensor
    new_before: Tensor
    firings: Tensor  # how often each feature fires in the new text, on any word


def groups(words: Tensor, fired: course_text.Firings, found: w20.Described) -> list[Group]:
    """The words with at least two features whose descriptions we can test."""
    half, before, chosen = len(words) // 2, w20.words_before(words), []
    ten = before[w20.ten_strongest(fired, half, WIDTH)]
    ours = torch.isin(fired.feature, found.feature)
    fired = course_text.Firings(*(part[ours] for part in fired))
    for word in found.word.unique().tolist():
        places = (words == word).nonzero()[:, 0]
        old, new = places[places < half], places[places >= half]
        features = found.feature[found.word == word]
        named = (before[new][:, None, None] == ten[features].T).any(1).sum(0)
        features = features[named >= NAMED]
        if len(features) > 1:
            fires = fired.table(features, len(words))
            total = (fires[half:] > 0).sum(0)
            chosen.append(
                Group(word, features, fires[old], before[old], fires[new], before[new], total)
            )
    return chosen


def swap_descriptions(own_and_borrowed: OwnAndBorrowed, chosen: list[Group]) -> dict[str, Tensor]:
    """One entry per feature: its word, its number and what the learner's function returns."""
    rows = []
    for one in chosen:
        answer = own_and_borrowed(one.old, one.old_before, one.new, one.new_before, w20.STRONGEST)
        count = (len(one.features),)
        rows.append(
            torch.stack(
                [
                    torch.full(count, one.word),
                    one.features,
                    torch.full(count, len(one.new)),
                    *(torch.as_tensor(rate).double() for rate in answer),
                ],
                dim=1,
            )
        )
    names = ("word", "feature", "places", *RATES)
    return dict(zip(names, torch.cat(rows).T, strict=True))


def named_by_each(one: Group) -> Tensor:
    """Which new places each description names, as `[place, description]`."""
    shown = one.old_before[one.old.topk(w20.STRONGEST, dim=0).indices]
    return (one.new_before[:, None, None] == shown).any(1)


def same_places(chosen: list[Group]) -> Tensor:
    """`[feature, 2]`: does another description of its word name exactly the same new places, and do
    all of them? If all do, the own description can't beat a borrowed one."""
    rows = []
    for one in chosen:
        named = named_by_each(one)
        equal = (named[:, :, None] == named[:, None]).all(0)  # [description, description]
        others = equal.sum(1) - 1
        rows.append(torch.stack([others > 0, others == len(equal) - 1], dim=1))
    return torch.cat(rows)


def against_every_list(chosen: list[Group]) -> dict:
    """The average hides how good the best loan is. For how many features does the own description
    beat every other description of the same word?"""
    wins, ties, same, guessing = 0, 0, 0, 0.0
    for one in chosen:
        named = named_by_each(one).double()
        rates = named.T @ (one.new > 0).double() / named.sum(0)[:, None]  # [description, feature]
        best = rates.topk(2, dim=0).values
        others = rates.masked_fill(torch.eye(len(rates), dtype=torch.bool), -1).amax(0)
        wins += int((rates.diagonal() > others + 1e-9).sum())
        tied = (rates.diagonal() - others).abs() <= 1e-9
        ties += int(tied.sum())
        same += int((tied & same_places([one])[:, 0]).sum())
        # If we handed out the descriptions at random, one in n features would get the best list.
        guessing += ((best[0] > best[1] + 1e-9).double() / len(rates)).sum().item()
    return {
        "own is best": wins,
        "tied": ties,
        "tied with a list that names the same places": same,
        "own is best by chance": guessing,
    }


def missed(chosen: list[Group]) -> Tensor:
    """Of all firings in the new text, how many are at a place that the own description names?"""
    return torch.cat([(named_by_each(one) & (one.new > 0)).sum(0) / one.firings for one in chosen])


# What we report


def middle(rates: Tensor) -> Tensor:
    return rates.quantile(0.5, dim=0)


def reported(table: dict[str, Tensor]) -> dict:
    """The medians over features, and the average lead of the own description."""
    rates = torch.stack([table[name] for name in RATES], dim=1)
    lead = rates[:, 0] - rates[:, 1]
    words = table["word"].unique()
    per_word = torch.stack([lead[table["word"] == word].mean() for word in words])
    small_or_negative = lead <= 0.01
    return {
        "features": len(rates),
        "words": len(words),
        "rates": {
            name: {"median": median, "interval": interval}
            for name, median, interval in zip(
                RATES,
                middle(rates).tolist(),
                w20.resample(rates, table["word"], middle),
                strict=True,
            )
        },
        "own minus borrowed": {
            "mean": lead.mean().item(),
            "interval": w20.resample(lead, table["word"], torch.mean),
            "words where it is higher": int((per_word > 0.01).sum()),
            "words where it is lower": int((per_word < -0.01).sum()),
            "median": w20.median(lead),
        },
        "gains at most one point": {
            "features": int(small_or_negative.sum()),
            "fires nearly always anyway": int((small_or_negative & (rates[:, 2] >= ALWAYS)).sum()),
        },
        "gains 20 points or more": int((lead >= 0.2).sum()),
    }


def without_a_choice(table: dict[str, Tensor], stuck: Tensor) -> dict:
    """What can the features gain whose word has more than one list? `stuck` marks all others."""
    lead, anywhere = table[RATES[0]] - table[RATES[1]], table[RATES[2]]
    small_or_negative, always = lead <= 0.01, anywhere >= ALWAYS
    gains = lead[~stuck]
    interval = w20.resample(gains, table["word"][~stuck], torch.mean) if len(gains) else None
    return {
        "every list names the same places": int(stuck.sum()),
        "of these, fires nearly always": int((stuck & always).sum()),
        # Keep the saved field name. This group includes losses as well as ties and small gains.
        "gain nothing, though the lists differ": {
            "fires nearly always": int((small_or_negative & ~stuck & always).sum()),
            "the others": int((small_or_negative & ~stuck & ~always).sum()),
        },
        "features whose lists differ": len(gains),
        "their mean gain": gains.mean().item() if len(gains) else None,
        "interval": interval,
    }


def by_word(table: dict[str, Tensor], count: int = 6) -> list[dict]:
    """The words that most features share."""
    tokenizer, _ = core.load()
    words, sizes = table["word"].unique(return_counts=True)
    rows = []
    for word in words[sizes.argsort(descending=True, stable=True)[:count]].tolist():
        mine = table["word"] == word
        rows.append(
            {
                "word": tokenizer.decode(int(word)),
                "features": int(mine.sum()),
                "places": int(table["places"][mine][0]),
                **{name: w20.median(table[name][mine]) for name in RATES},
            }
        )
    return rows


def example(words: Tensor, fired: course_text.Firings) -> list[dict]:
    """Two features that show *the* ten times: the words before it, and where they fire."""
    tokenizer, _ = core.load()
    half, word, before = len(words) // 2, core.token(SHOWN), w20.words_before(words)
    ten = w20.ten_strongest(fired, half, WIDTH)[list(EXAMPLES)]
    assert (words[ten] == word).all()
    places = (words[half:] == word).nonzero()[:, 0] + half
    fires = fired.table(torch.tensor(EXAMPLES), len(words))[places] > 0
    named = torch.stack([torch.isin(before[places], before[one]) for one in ten], dim=1)
    rows = []
    for row, feature in enumerate(EXAMPLES):
        shown = [tokenizer.decode(int(one)) for one in before[ten[row]]]
        rows.append(
            {
                "feature": feature,
                "words before": {one: shown.count(one) for one in dict.fromkeys(shown)},
                "examples": [course_text.excerpt(words, place, 4, 2) for place in ten[row, :3]],
                "places": len(places),
                "fires": int(fires[:, row].sum()),
                "places its own description names": int(named[:, row].sum()),
                "fires there": int((named[:, row] & fires[:, row]).sum()),
                "places the other one names": int(named[:, 1 - row].sum()),
                "fires at those": int((named[:, 1 - row] & fires[:, row]).sum()),
            }
        )
    return rows


@torch.no_grad()
def experiment(
    own_and_borrowed: OwnAndBorrowed = own_and_borrowed, count: int = course_text.COUNT
) -> dict:
    """Describe the features of one word on old text, then swap their descriptions on new text."""
    words, states = course_text.words(count), course_text.states(count)
    fired = course_text.firings(states, WIDTH)
    found = w20.describe(w20.both_ways, words, fired, WIDTH)
    chosen = groups(words, fired, found)
    table = swap_descriptions(own_and_borrowed, chosen)
    return {
        "words in each half": len(words) // 2,
        "word before": reported(table),
        "against every other description": against_every_list(chosen),
        "lists that name the same places": without_a_choice(table, same_places(chosen)[:, 1]),
        "firings that the own description names": w20.median(missed(chosen)),
        "by word": by_word(table),
        "example": example(words, fired) if count == course_text.COUNT else [],
        "dots": {
            f"shows {SHOWN.strip()}": (table["word"] == core.token(SHOWN)).tolist(),
            **{name: table[name].tolist() for name in RATES[:2]},
        },
    }


# What we print and draw


def percent(share: float) -> str:
    return f"{100 * share:.0f}%"


def show(row: dict) -> str:
    low, high = row["interval"]
    return f"{row['median']:.1%} [{low:.1%}, {high:.1%}]"


def lead(row: dict) -> str:
    low, high = (f"{100 * one:+.1f}" for one in row["own minus borrowed"]["interval"])
    return f"{100 * row['own minus borrowed']['mean']:+.1f} [{low}, {high}]"


def visible(word: str) -> str:
    return {"\n": "line break", " ": "space", "\n\n": "empty line"}.get(word, word.strip())


def summary(result: dict) -> str:
    """Every number that the guide quotes."""
    main, every = result["word before"], result["against every other description"]
    lines = [
        (
            f"{main['features']} features that share {main['words']} words. New text: "
            f"{result['words in each half']} words."
        ),
        "",
        f"{'how often the feature fires (median)':<40}{'[95% interval]':>24}",
    ]
    for name in RATES:
        lines.append(f"  {name:<38}{show(main['rates'][name]):>24}")
    gap, group = main["own minus borrowed"], main["gains at most one point"]
    stuck = result["lists that name the same places"]
    lines += [
        "  (for the intervals we resample whole words)",
        "",
        f"own minus borrowed, for each feature: mean {lead(main)} points, median {100 * gap['median']:+.1f}",
        (
            f"  {group['features']} features gain at most one point, including losses. "
            f"{group['fires nearly always anyway']} of them fire on {percent(ALWAYS)} or more of "
            f"their word's places anyway"
        ),
        (
            f"  {stuck['every list names the same places']} features can't gain, because every list "
            f"of their word names the same places ({stuck['of these, fires nearly always']} of them "
            f"fire on {percent(ALWAYS)} or more)"
        ),
    ]
    if stuck["features whose lists differ"]:
        different = stuck["gain nothing, though the lists differ"]
        low, high = (f"{100 * one:+.1f}" for one in stuck["interval"])
        lines.append(
            f"  the other {stuck['features whose lists differ']} gain "
            f"{100 * stuck['their mean gain']:+.1f} [{low}, {high}] points. "
            f"Of those gaining at most one point, {different['fires nearly always']} fire on "
            f"{percent(ALWAYS)} or more of their word's places and {different['the others']} on fewer."
        )
    else:
        lines.append("  No lists name different places (mean gain and interval unavailable).")
    lines += [
        f"  {main['gains 20 points or more']} features gain 20 points or more",
        (
            f"  by word: higher for {gap['words where it is higher']} of {main['words']}, lower "
            f"for {gap['words where it is lower']} (by more than one point)"
        ),
        (
            f"own description better than every other one of its word: {every['own is best']} of "
            f"{main['features']} features. By chance: {every['own is best by chance']:.0f}"
        ),
        (
            f"  {every['tied']} ties, {every['tied with a list that names the same places']} of them "
            "with a list that names the same places. Another list is better for "
            f"{main['features'] - every['own is best'] - every['tied']}"
        ),
        (
            "firings at a place that the own description names (median): "
            f"{percent(result['firings that the own description names'])}"
        ),
        "",
        f"{'the most shared words':<16}{'features':>10}{'places':>8}{'own':>7}{'borrowed':>10}{'anywhere':>10}",
    ]
    for row in result["by word"]:
        cells = [percent(row[name]) for name in RATES]
        lines.append(
            f"  {visible(row['word']):<14}{row['features']:>10}{row['places']:>8}"
            f"{cells[0]:>7}{cells[1]:>10}{cells[2]:>10}"
        )
    for row in result["example"]:
        shown = ", ".join(f"{word!r} {count}" for word, count in row["words before"].items())
        lines += [
            "",
            f"feature {row['feature']}: the words before *the* in its ten examples: {shown}",
            *(f"  {one}" for one in row["examples"]),
            (
                f"  new text: fires on {row['fires']} of {row['places']} *the*, on "
                f"{row['fires there']} of the {row['places its own description names']} that its "
                f"own description names, on {row['fires at those']} of the "
                f"{row['places the other one names']} that the other one names"
            ),
        ]
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """One dot per feature: how often it fires at the places that its own description names, against
    the places that the other descriptions name."""
    dots, main = result["dots"], result["word before"]
    figure, axis = plt.subplots(figsize=(7.6, 6.2), layout="constrained")
    own, borrowed = (torch.tensor(dots[name]) for name in RATES[:2])
    shown = torch.tensor(dots[f"shows {SHOWN.strip()}"])
    axis.plot([0, 1], [0, 1], color=core.INK, linewidth=1.2)
    for chosen, color, alpha, size in ((~shown, core.BLUE, 0.3, 22), (shown, core.ORANGE, 0.9, 30)):
        axis.scatter(borrowed[chosen], own[chosen], s=size, color=color, alpha=alpha, linewidths=0)
    axis.text(0.66, 0.61, "no better than\na borrowed description", color=core.INK, va="top")
    axis.text(0.03, 1.045, "its own description knows more", color=core.MUTED, style="italic")
    stacked = int(((own > 0.995) & (borrowed > 0.995)).sum())
    if stacked > 1:
        text = f"{stacked} dots on top of each other"
        axis.text(1.02, 1.045, text, color=core.BLUE, ha="right", fontweight="bold")
    for height, chosen, color, words in (
        (0.1, shown, core.ORANGE, f"“{SHOWN.strip()}”"),
        (0.04, ~shown, core.BLUE, "other words"),
    ):
        axis.scatter(0.54, height, s=34, color=color)
        label = f"{int(chosen.sum())} features that show {words}"
        axis.text(0.56, height, label, color=color, va="center", fontweight="bold")
    axis.set_xlim(-0.02, 1.03)
    axis.set_ylim(-0.02, 1.1)
    axis.set_xticks([0, 0.25, 0.5, 0.75, 1])
    axis.set_yticks([0, 0.25, 0.5, 0.75, 1])
    for one in (axis.xaxis, axis.yaxis):
        one.set_major_formatter(PercentFormatter(1))
    axis.set_xlabel("Fires where the other features' descriptions say", color=core.MUTED)
    axis.set_ylabel("Fires where its own description says", color=core.MUTED)
    core.style(axis, grid="both")
    return core.titled(
        figure, f"{main['features']} features that share {main['words']} words, one dot each"
    )


# The check


def small_places(seed: int, old_count: int, new_count: int, features: int) -> list[Tensor]:
    """Strengths and words before, for one word in two texts. Every description names a place."""
    generator = torch.Generator().manual_seed(seed)
    found = []
    for count in (old_count, new_count):
        strength = torch.rand(count, features, generator=generator) + 0.1
        strength[torch.rand(count, features, generator=generator) < 0.3] *= 1e-6
        rare = torch.linspace(0.2, 0.8, features)  # some features fire more often than others
        strength[torch.rand(count, features, generator=generator) < rare] = 0
        before = torch.arange(count) % 9
        before[before == 1] = 256  # a token id doesn't fit into one byte
        found += [strength, before[torch.randperm(count, generator=generator)]]
    return found


def check(function: OwnAndBorrowed) -> None:
    for seed, old, new, features, k in ((0, 40, 60, 5, 3), (1, 60, 40, 3, 2), (2, 100, 90, 6, 10)):
        check_with(function, small_places(seed, old, new, features), k)


def check_with(function: OwnAndBorrowed, places: list[Tensor], k: int) -> None:
    old, old_before, new, new_before = places
    kept = [part.clone() for part in places]
    answer = function(old, old_before, new, new_before, k)
    for before, after in zip(kept, places, strict=True):
        assert_close(after, before, msg="Your function changed one of its inputs.")
    assert isinstance(answer, (tuple, list)) and len(answer) == 3, (
        "Return three rates per feature: own description, borrowed descriptions, any place."
    )
    found = [torch.as_tensor(rate).float() for rate in answer]
    count = old.shape[1]
    assert all(rate.shape == (count,) for rate in found), (
        f"Each of the three rates holds one number per feature, [{count}]. "
        f"Yours are {[list(rate.shape) for rate in found]}."
    )

    def table(shown: Tensor, fires: Tensor = new > 0) -> Tensor:
        """[description, feature]: how often each feature fires where each description says."""
        named = (new_before[:, None, None] == shown).any(1).float()
        return named.T @ fires.float() / named.sum(0)[:, None]

    def same(one: Tensor, other: Tensor) -> bool:
        return torch.allclose(one, other.float(), atol=1e-4, equal_nan=True)

    top = old.topk(k, dim=0).indices
    rates = table(old_before[top])
    right = (
        rates.diagonal(),
        (rates.sum(0) - rates.diagonal()) / (count - 1),
        (new > 0).float().mean(0),
    )
    if all(same(one, other) for one, other in zip(found, right, strict=True)):
        return
    own, borrowed, anywhere = found
    assert not all(same(one, 100 * other) for one, other in zip(found, right, strict=True)), (
        "Return rates between 0 and 1, not percentages."
    )
    assert not (same(own, right[1]) and same(borrowed, right[0])), (
        "Your first two rates are swapped. The own description comes first."
    )
    strong = new > 0.05
    assert not same(anywhere, strong.float().mean(0)), (
        "Any strength above 0 is a firing, even a weak one."
    )
    assert same(anywhere, right[2]), (
        "The third rate is off. Of all new places, at how many does the feature fire?"
    )
    for other in range(1, min(16, len(old))):
        if other != k:
            assert not same(own, table(old_before[old.topk(other, dim=0).indices]).diagonal()), (
                f"Use the `k` strongest old places. For k = {k} you used {other}."
            )
    assert not same(own, table(new_before[new.topk(k, dim=0).indices]).diagonal()), (
        "Describe the features on the old text. You used the strongest places of the new one."
    )
    assert not same(own, right[2]), (
        "Your own description names every place. A place counts only if one of the words before "
        "the feature's strongest old places stands before it."
    )
    hits = rates * (new_before[:, None, None] == old_before[top]).any(1).sum(0)[:, None]
    assert not same(own, hits.diagonal() / (new > 0).sum(0)), (
        "You divided by the number of firings. Of the places that the description names, at how "
        "many does the feature fire?"
    )
    assert same(own, right[0]), (
        "The first rate is off. Of the new places that a feature's own description names, at how "
        "many does this feature fire?"
    )
    assert not same(borrowed, rates.mean(0)), (
        "Your borrowed descriptions include the feature's own. Leave it out of the average."
    )
    across = (rates.sum(1) - rates.diagonal()) / (count - 1)
    assert not same(borrowed, across) and not same(borrowed, rates.mean(1)), (
        "You lent each description to the other features. They fire more or less often anyway, so "
        "that isn't fair. Keep the feature, and test it with the descriptions of the others."
    )
    assert same(borrowed, right[1]), (
        "The second rate is off. For each feature, take its rate under every other feature's "
        "description, then average these rates."
    )


# The mistake: keep the description and change the feature, instead of the other way around.
BROKEN = '''
def broken_own_and_borrowed(old, old_before, new, new_before, k=10):
    shown = old_before[old.topk(k, dim=0).indices]
    named = (new_before[:, None, None] == shown).any(1).float()
    fires = (new > 0).float()
    rates = named.T @ fires / named.sum(0)[:, None]
    own = rates.diagonal()
    borrowed = (rates.sum(1) - own) / (len(rates) - 1)  # other features, not other descriptions
    return own, borrowed, fires.mean(0)
'''
BROKEN_RUN = "w20b.experiment(own_and_borrowed=broken_own_and_borrowed)"


if __name__ == "__main__":
    core.command("W20b", experiment, summary, draw)
