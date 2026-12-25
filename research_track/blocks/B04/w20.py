"""W20: does a description made from a feature's ten strongest examples predict new text?

Many features show ten times the same word there. We take that word as the description and count
in both directions: how often the word makes the feature fire, and how often a firing is the word.
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import pairwise
from typing import NamedTuple

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, PercentFormatter
from torch import Tensor
from torch.testing import assert_close

from . import course_text
from . import gpt2_core as core

WIDTHS = (768, 3072, 12288, 24576)
STRONGEST = 10  # examples in a description
FIRINGS = 20  # a feature needs this many in the old text, or ten examples say little
APPEARANCES = 10  # the word needs this many in the new text
COMMON = (10, 20, 50, 200, 1000, 10**9)
SAMPLE = 20  # appearances of the word that the repaired dashboard shows
LOOSER = 3  # what if three equal examples are enough?
PAIRS = 5  # how often a described pair of words has to appear in the new text
SHOWN_WORDS = (" and", " the", ",", "\n")

BothWays = Callable[[Tensor, Tensor, Tensor, Tensor, int], tuple[Tensor, Tensor]]


def both_ways(
    old: Tensor, old_word: Tensor, new: Tensor, new_word: Tensor, k: int = 10
) -> tuple[Tensor, Tensor]:
    """Describe each feature by the words of its `k` strongest examples in the old text. In the new
    text, return how often a described word makes the feature fire, and how often a firing is on a
    described word.

    `old` and `new` are [word, feature] strengths, `old_word` and `new_word` the token ids of the
    rows. Both returned tensors are [feature], between 0 and 1.
    """
    described = old_word[old.topk(k, dim=0).indices]  # [k, feature]
    predicted = (new_word[:, None, None] == described).any(1)  # [new word, feature]
    fires = new > 0
    right = (predicted & fires).sum(0)
    return right / predicted.sum(0), right / fires.sum(0)


# Every feature of one dictionary, described and tested


class Described(NamedTuple):
    """One entry per described feature. `rate` and `share` come from the learner's function."""

    feature: Tensor
    word: Tensor  # of the strongest example
    one_word: Tensor  # whether all ten strongest examples are that word
    appearances: Tensor  # of that word in the new text
    rate: Tensor  # described word -> the feature fires
    share: Tensor  # the feature fires -> described word
    direct: Tensor  # the same two rates for one-word features, counted directly
    strong: Tensor  # like `rate`, but weak firings don't count
    others: Tensor  # any other word -> the feature fires
    sampled: Tensor  # the rate in a few random appearances of the word in the old text

    def pick(self, kept: Tensor) -> Described:
        return Described(*(part[kept] for part in self))


def appearances_to_show(words: Tensor) -> dict[int, Tensor]:
    """For each word, a few random places where it appears."""
    generator, places = torch.Generator().manual_seed(0), {}
    shuffled = torch.randperm(len(words), generator=generator)
    order = shuffled[words[shuffled].argsort(stable=True)]
    values, counts = words.unique(return_counts=True)
    for value, group in zip(values.tolist(), order.split(counts.tolist()), strict=True):
        places[value] = group[:SAMPLE]
    return places


def ten_strongest(fired: course_text.Firings, half: int, width: int) -> Tensor:
    """Where each feature fires most strongly in the old text, as [feature, 10]. Only read the rows
    of features that fire at least ten times there."""
    old = fired.word < half
    word, feature, strength = (part[old] for part in fired)
    place = course_text.rank(feature, strength)
    top = place < STRONGEST
    ten = torch.zeros(width, STRONGEST, dtype=torch.long)
    ten[feature[top], place[top]] = word[top]
    return ten


def words_before(words: Tensor) -> Tensor:
    """The word before each word, or -1 at the start of a piece."""
    before = words.roll(1)
    before[:: course_text.LENGTH] = -1
    return before


def describe(
    both_ways: BothWays, words: Tensor, fired: course_text.Firings, width: int, every: bool = False
) -> Described:
    """Describe on the first half of the words, test on the second half. Only take the features
    whose ten strongest examples are one word, unless we want `every` feature."""
    half = len(words) // 2
    old_word, new_word = words[:half], words[half:]
    before = torch.bincount(fired.feature[fired.word < half], minlength=width)
    after = torch.bincount(fired.feature[fired.word >= half], minlength=width)
    appearances, shown = torch.bincount(new_word, minlength=50257), appearances_to_show(old_word)
    ten = words[ten_strongest(fired, half, width)]
    one_word = (ten == ten[:, :1]).all(1)
    chosen = (before >= FIRINGS) & (after > 0) & (appearances[ten[:, 0]] >= APPEARANCES)
    rows = []
    for features in (chosen & (every | one_word)).nonzero()[:, 0].split(256):
        table = fired.table(features, len(words))
        old, new = table[:half], table[half:]
        word = ten[features, 0]
        rate, share = both_ways(old, old_word, new, new_word, STRONGEST)
        is_word, fires = new_word[:, None] == word, new > 0
        both, count = (is_word & fires).sum(0), appearances[word]
        strong = (is_word & (new > old.amax(0) / 10)).sum(0)
        sampled = [(old[shown[one], i] > 0).float().mean() for i, one in enumerate(word.tolist())]
        rows.append(
            Described(
                features,
                word,
                one_word[features],
                count,
                rate.float(),
                share.float(),
                torch.stack([both / count, both / fires.sum(0)], dim=1),
                strong / count,
                (fires.sum(0) - both) / (len(new_word) - count),
                torch.stack(sampled),
            )
        )
    return Described(*(torch.cat(part) for part in zip(*rows, strict=True)))


# What we report


def middle(values: Tensor) -> dict:
    """The median, and the mean with an interval over features."""
    return {
        "median": values.median().item(),
        "mean": values.mean().item(),
        "interval": core.interval(values),
    }


def two_rates(found: Described) -> dict:
    return {
        "features": len(found.feature),
        "words": len(found.word.unique()),
        "word makes it fire": found.rate.median().item(),
        "firing is the word": found.share.median().item(),
    }


def by_commonness(found: Described) -> list[dict]:
    rows = []
    for low, high in pairwise(COMMON):
        part = found.pick((found.appearances >= low) & (found.appearances < high))
        if len(part.feature):
            rows.append({"appearances": [low, high - 1]} | two_rates(part))
    return rows


def looser_rule(words: Tensor, fired: course_text.Firings, width: int) -> dict:
    """Our rule asks for ten firings on the word, so it can't select a feature that rarely fires on
    a rare word. Ask for three and count again."""
    half = len(words) // 2
    ten = words[ten_strongest(fired, half, width)]
    before = torch.bincount(fired.feature[fired.word < half], minlength=width)
    word = ten[:, 0]
    one_word = (before >= LOOSER) & (ten[:, :LOOSER] == word[:, None]).all(1)
    appearances = torch.bincount(words[half:], minlength=50257)[word]
    new = fired.word >= half
    on_word = new & (words[fired.word] == word[fired.feature])
    rate = torch.bincount(fired.feature[on_word], minlength=width) / appearances
    rates = [
        rate[one_word & (appearances >= low) & (appearances < high)]
        for low, high in pairwise(COMMON)
    ]
    return {
        "examples": LOOSER,
        "features": sum(map(len, rates)),
        "word makes it fire": torch.cat(rates).median().item(),
        "by how common the word is": [one.median().item() for one in rates],
    }


def sharing(found: Described, words: Tensor, fired: course_text.Firings, width: int) -> dict:
    """How many features show only this word, and how many of them fire each time it appears."""
    half, rows = len(words) // 2, {}
    for text in SHOWN_WORDS:
        word = core.token(text)
        mine = torch.zeros(width, dtype=torch.bool)
        mine[found.feature[found.word == word]] = True
        on = mine[fired.feature] & (words[fired.word] == word)
        count = torch.bincount(fired.word[on], minlength=len(words))[half:][words[half:] == word]
        rows[text] = {
            "features": int(mine.sum()),
            "appearances": len(count),
            "at least one fires": (count > 0).float().mean().item(),
            "number that fire": count.float().mean().item(),
        }
    return rows


def with_the_word_before(found: Described, words: Tensor, fired: course_text.Firings) -> dict:
    """A longer description: the word has to follow one of the words that it follows in the ten."""
    half, previous = len(words) // 2, words_before(words)
    ten = previous[ten_strongest(fired, half, WIDTHS[-1])[found.feature]]
    counts = []
    for features, word, before in zip(
        found.feature.split(256), found.word.split(256), ten.split(256), strict=True
    ):
        fires = fired.table(features, len(words))[half:] > 0
        predicted = (previous[half:, None, None] == before.T).any(1) & (words[half:, None] == word)
        both = (fires & predicted).sum(0)
        counts.append(torch.stack([both, predicted.sum(0), fires.sum(0)], dim=1))
    both, predicted, fires = torch.cat(counts).T
    often = predicted >= PAIRS
    return {
        "features": int(often.sum()),
        "pair makes it fire": (both / predicted)[often].median().item(),
        "firing is a pair": (both / fires).median().item(),
    }


def typical(found: Described) -> int:
    """The one-word feature closest to both medians, among those whose word has letters."""
    tokenizer, _ = core.load()
    letters = torch.tensor([tokenizer.decode(one).strip().isalpha() for one in found.word.tolist()])
    away = (found.direct - found.direct.median(0).values).abs().sum(1)
    return int(away.masked_fill(~letters, torch.inf).argmin())


def example(found: Described, words: Tensor, fired: course_text.Firings) -> dict:
    """One feature: its ten strongest examples, then its word in new text."""
    tokenizer, _ = core.load()
    row, half = typical(found), len(words) // 2
    word = int(found.word[row])
    strength = fired.table(found.feature[row : row + 1], len(words))[:, 0]
    places = (words[half:] == word).nonzero()[:, 0] + half
    fires = strength[places] > 0
    strongest = strength[:half].topk(STRONGEST)
    previous = words_before(words)
    before = int(previous[strongest.indices].mode().values)
    follows = previous[places] == before

    def show(chosen: Tensor) -> list[str]:
        return [course_text.excerpt(words, place) for place in chosen.tolist()]

    return {
        "feature": int(found.feature[row]),
        "word": tokenizer.decode(word),
        "ten strongest": show(strongest.indices),
        "strengths": strongest.values.tolist(),
        "word in new text": len(places),
        "of these it fires on": int(fires.sum()),
        "firings in new text": int((strength[half:] > 0).sum()),
        "usual word before it": tokenizer.decode(before),
        "of the ten after that word": int((previous[strongest.indices] == before).sum()),
        "word in new text after that word": int(follows.sum()),
        "of those it fires on": int((follows & fires).sum()),
        "new, fires": show(places[fires][:4]),
        "new, silent": show(places[~fires][:4]),
        "features with the same ten words": int((found.word == word).sum()),
    }


@torch.no_grad()
def experiment(both_ways: BothWays = both_ways, count: int = course_text.COUNT) -> dict:
    """Describe features from their ten strongest examples and test the descriptions on new text."""
    words, states = course_text.words(count), course_text.states(count)
    by_width = {}
    for width in WIDTHS:
        fired = course_text.firings(states, width)
        every = describe(both_ways, words, fired, width, every=width == WIDTHS[-1])
        found = every.pick(every.one_word)
        by_width[str(width)] = two_rates(found)
    errors = (found.sampled - found.direct[:, 0]).abs()
    return {
        "words in each half": len(words) // 2,
        "described features": two_rates(every),
        "one-word features": {"features": len(found.feature), "words": len(found.word.unique())},
        "word makes it fire": middle(found.rate),
        "firing is the word": middle(found.share),
        "word makes it fire less than half the time": (found.rate < 0.5).float().mean().item(),
        "word makes it fire strongly": middle(found.strong),
        "another word makes it fire": middle(found.others),
        "by how common the word is": by_commonness(found),
        "with a looser rule": looser_rule(words, fired, WIDTHS[-1]),
        "features that share a word": sharing(found, words, fired, WIDTHS[-1]),
        "with the word before it": with_the_word_before(found, words, fired),
        "a random sample predicts": {
            "appearances": SAMPLE,
            "correlation": torch.corrcoef(torch.stack([found.sampled, found.direct[:, 0]]))[
                0, 1
            ].item(),
            "mean error": errors.mean().item(),
        },
        "by width": by_width,
        "dots": {
            "appearances": found.appearances.tolist(),
            "word makes it fire": found.rate.tolist(),
        },
        "example": example(found, words, fired),
    }


def percent(share: float) -> str:
    return f"{100 * share:.0f}%"


def summary(result: dict) -> str:
    """Every number that the guide quotes, then one feature with its examples."""
    one, every = result["one-word features"], result["described features"]
    lines = [
        (
            f"{one['features']} features show one word in all ten examples ({one['words']} "
            f"different words). New text: {result['words in each half']} words."
        ),
        "",
        f"{'':<42}{'median':>8}{'mean':>8}   95% interval of the mean",
    ]
    for name in (
        "firing is the word",
        "word makes it fire",
        "word makes it fire strongly",
        "another word makes it fire",
    ):
        row = result[name]
        digits = 2 if name.startswith("another") else 0
        low, high = (f"{100 * one:.{digits}f}%" for one in row["interval"])
        cells = "".join(f"{f'{100 * row[kind]:.{digits}f}%':>8}" for kind in ("median", "mean"))
        lines.append(f"  {name:<40}{cells}   [{low}, {high}]")
    lines.append(
        f"  {percent(result['word makes it fire less than half the time'])} of these features fire "
        "on less than half of their word's appearances"
    )

    header = f"{'features':>10}{'words':>7}{'firing is the word':>20}{'word makes it fire':>20}"

    def cells(row: dict) -> str:
        rates = (row["firing is the word"], row["word makes it fire"])
        return f"{row['features']:>10}{row['words']:>7}" + "".join(
            f"{percent(rate):>20}" for rate in rates
        )

    lines += ["", f"{'the word appears in the new text':<34}{header}"]
    for row in result["by how common the word is"]:
        low, high = row["appearances"]
        name = f"{low} to {high} times" if high < COMMON[-1] - 1 else f"{low} times or more"
        lines.append(f"  {name:<32}{cells(row)}")
    looser = result["with a looser rule"]
    lines += [
        (
            f"  if {looser['examples']} equal examples are enough: {looser['features']} features, "
            f"word makes it fire {percent(looser['word makes it fire'])}"
        ),
        "    from rare to common words: "
        + ", ".join(percent(one) for one in looser["by how common the word is"]),
        "",
        (
            f"{'features that show only this word':<34}{'features':>10}{'appears':>9}"
            f"{'at least one fires':>20}{'fire on average':>17}"
        ),
    ]
    for word, row in result["features that share a word"].items():
        lines.append(
            f"  {word!r:<32}{row['features']:>10}{row['appearances']:>9}"
            f"{percent(row['at least one fires']):>20}{row['number that fire']:>17.1f}"
        )

    lines += ["", f"{'features in the dictionary':<34}{header}"]
    lines += [f"  {width:<32}{cells(row)}" for width, row in result["by width"].items()]
    lines.append(f"  {'24576, all described features':<32}{cells(every)}")

    pair, sample = result["with the word before it"], result["a random sample predicts"]
    lines += [
        "",
        (
            f"described with the word before it: the pair makes it fire "
            f"{percent(pair['pair makes it fire'])} (median of {pair['features']} features), a "
            f"firing is on such a pair {percent(pair['firing is a pair'])}"
        ),
        (
            f"the rate in {sample['appearances']} random old appearances predicts the new rate: "
            f"correlation {sample['correlation']:.2f}, wrong by {percent(sample['mean error'])} "
            "on average"
        ),
    ]

    shown = result["example"]
    lines += ["", f"feature {shown['feature']}, its ten strongest examples in the old text"]
    for strength, text in zip(shown["strengths"], shown["ten strongest"], strict=True):
        lines.append(f"  {strength:>5.1f}  {text}")
    lines.append(
        f"in the new text {shown['word']!r} appears {shown['word in new text']} times and the "
        f"feature fires on {shown['of these it fires on']} of them "
        f"({shown['firings in new text']} firings in all)"
    )
    for kind in ("fires", "silent"):
        lines += [f"  {kind:<7}{text}" for text in shown[f"new, {kind}"]]
    lines += [
        (
            f"{shown['of the ten after that word']} of the ten come after "
            f"{shown['usual word before it']!r}. In the new text {shown['word']!r} does so "
            f"{shown['word in new text after that word']} times, and the feature fires on "
            f"{shown['of those it fires on']} of these"
        ),
        f"{shown['features with the same ten words']} features show {shown['word']!r} ten times",
    ]
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """Both rates against how common the word is. Every dot is a feature. Our rule asks for ten
    firings on the word, and the grey corner is what it can't reach (roughly, as it counts them in
    the old text)."""
    dots, rows = result["dots"], result["by how common the word is"]
    figure, axis = plt.subplots(figsize=(8.6, 5), layout="constrained")
    axis.scatter(
        dots["appearances"],
        dots["word makes it fire"],
        s=16,
        color=core.ORANGE,
        alpha=0.3,
        linewidth=0,
    )
    largest = max(dots["appearances"])
    reach = [10 * (largest / 10) ** (step / 50) for step in range(51)]
    axis.fill_between(
        reach, [STRONGEST / one for one in reach], -0.03, color=core.EMPTY, linewidth=0, zorder=0
    )
    axis.text(
        10.5, 0.03, "Under ten firings: out of our rule's sight", color=core.MUTED, fontsize=9
    )
    centers = [
        (row["appearances"][0] * min(row["appearances"][1] + 1, largest)) ** 0.5 for row in rows
    ]
    for name, label, color in (
        ("firing is the word", "It fires.\nIs it the word?", core.BLUE),
        ("word makes it fire", "The word appears.\nDoes it fire?", core.ORANGE),
    ):
        values = [row[name] for row in rows]
        axis.plot(centers, values, "o-", color=color, linewidth=2.6, markersize=7)
        axis.annotate(
            f"{label}\nMedian: {percent(result[name]['median'])}",
            (1.02, values[-1]),
            xycoords=("axes fraction", "data"),
            va="center",
            color=color,
            fontweight="bold",
        )
    for word, row in result["features that share a word"].items():
        name = word.strip() or "line break"
        axis.text(row["appearances"], 1.05, name, ha="center", color=core.MUTED, fontsize=9)
    axis.set_xscale("log")
    axis.set_ylim(-0.03, 1.1)
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.minorticks_off()
    axis.set_xlabel("How often the word appears in the new text", color=core.MUTED)
    axis.set_ylabel("How often the answer is yes", color=core.MUTED)
    core.style(axis, grid="y")
    return core.titled(figure, "Features whose ten strongest examples are one word")


def check(function: BothWays) -> None:
    """Compare a solution with small tables, and name the mistake if we know it."""
    for seed, rows, k in ((1, (24, 24), 3), (2, (20, 31), 2), (5, (30, 17), 4)):
        check_with(function, seed, rows, k)


def small_text(seed: int, rows: tuple[int, int]) -> list[Tensor]:
    """Strengths of six features on an old and a new text with a vocabulary of seven words."""
    generator = torch.Generator().manual_seed(seed)
    found = []
    for count in rows:
        strength = torch.rand(count, 6, generator=generator) + 0.1
        silent = torch.rand(count, 6, generator=generator) < 0.55
        found += [strength.masked_fill(silent, 0), torch.randint(7, (count,), generator=generator)]
    return found


def check_with(function: BothWays, seed: int, rows: tuple[int, int], k: int) -> None:
    old, old_word, new, new_word = small_text(seed, rows)
    kept = [part.clone() for part in (old, old_word, new, new_word)]
    top = old.topk(k, dim=0).indices

    def rates(described: Tensor, word: Tensor = new_word, strength: Tensor = new):
        """The right count for any description, so that we can name a wrong one."""
        predicted, fires = (word[:, None, None] == described).any(1), strength > 0
        right = (predicted & fires).sum(0)
        return right / predicted.sum(0), right / fires.sum(0)

    answer = function(old, old_word, new, new_word, k)
    for before, after in zip(kept, (old, old_word, new, new_word), strict=True):
        assert_close(after, before, msg="Your function changed one of its inputs.")
    assert isinstance(answer, (tuple, list)) and len(answer) == 2, (
        "Return two tensors: how often the word makes it fire, then how often a firing is the word."
    )
    rate, share = (torch.as_tensor(part).float() for part in answer)
    assert rate.shape == share.shape == (old.shape[1],), "Return one number per feature in each."
    words = old_word[top]
    right = rates(words)

    def same(one: Tensor, other: Tensor) -> bool:
        return torch.allclose(one, other.float(), atol=1e-4, equal_nan=True)

    def both(pair: tuple[Tensor, Tensor]) -> bool:
        return same(rate, pair[0]) and same(share, pair[1])

    if both(right):
        return
    predicted = (new_word[:, None, None] == words).any(1)
    fires, own = new > 0, new.topk(k, dim=0).indices
    hits = (new_word[own][:, None] == words).any(1)
    assert not both((right[1], right[0])), (
        "Your two rates are swapped. First: of the places with a described word, how many fire?"
    )
    assert not same(rate, torch.ones_like(rate)) and not same(share, hits.float().mean(0)), (
        "You only looked where the feature fires. A described word where it stays silent counts too."
    )
    assert not both(rates(new_word[own])), "Describe the features on the old text, not on the new."
    assert not both(rates(words, old_word, old)), "Test the description on the new text."
    if len(old) <= len(new):
        assert not both(rates(new_word[top])), (
            "The strongest examples are rows of the old text, so look up their words in `old_word`."
        )
    assert not both(rates(words[:1])), "Use the words of all `k` examples, not only the strongest."
    assert not both(rates(old_word[old.topk(10, dim=0).indices])), "Use `k` examples, not ten."
    everything = words.flatten()[None, :, None].expand(-1, -1, 6)
    assert not both(rates(everything[0])), "Each feature has its own words. Don't mix them."
    each = torch.stack([(fires & (new_word == word)[:, None]).any(0) for word in range(7)])
    said = torch.stack([(words == word).any(0) for word in range(7)])
    there = torch.stack([(new_word == word).any() for word in range(7)])[:, None]
    assert not same(rate, (each & said).sum(0) / (said & there).sum(0)), (
        "Count every appearance of a word, not every different word once."
    )
    count = (predicted & fires).sum(0)
    assert not same(rate, count) and not same(share, count), "Divide the counts to get two rates."
    assert not same(rate, 100 * right[0]), "Return rates between 0 and 1, not percentages."
    assert same(rate, right[0]), (
        "The first rate is off. Of all new places with a described word, how many fire?"
    )
    assert same(share, right[1]), (
        "The second rate is off. Of all new firings, how many are on a described word?"
    )


BROKEN = '''
def broken_both_ways(old, old_word, new, new_word, k=10):
    described = old_word[old.topk(k, dim=0).indices]
    strongest = new.topk(k, dim=0).indices  # look at the ten strongest examples in the new text
    predicted = (new_word[strongest][:, None] == described).any(1)
    fires = new.gather(0, strongest) > 0
    right = (predicted & fires).sum(0)
    return right / predicted.sum(0).clamp(min=1), right / fires.sum(0).clamp(min=1)
'''
BROKEN_RUN = "w20.experiment(both_ways=broken_both_ways)"


if __name__ == "__main__":
    core.command("W20", experiment, summary, draw)
