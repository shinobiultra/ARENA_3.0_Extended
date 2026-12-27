"""W18: two training runs, one recipe. Which features exist in both?

A feature has a twin by direction if its write vector and one in the other run are each other's best
match, with a cosine above 0.9. We count that over features and over the times that features fire.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from functools import lru_cache
from typing import NamedTuple

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from torch import Tensor
from torch.testing import assert_close

from . import course_text
from . import gpt2_core as core
from .gpt2_dictionary import Dictionary, dictionary

WIDTH = 24576
CUTOFF, OTHER_CUTOFFS = 0.9, (0.7, 0.8, 0.95)
RARE = (0, 10, 30, 100, 300, 1000, 10**9)  # how many words a feature fires on
BANDS = ("0-9", "10-29", "30-99", "100-299", "300-999", "1000+")
SAMPLE = 4096  # states or features in the smaller comparisons
FULL_LIST = 30  # how many of a word's features count as its strongest
RANKS = (1, 2, 3, 10, 20, 30)  # which of a word's features we print
ACTIVITY = (0.5, 0.8)
SHOWN = 1  # which of the random words we print

Shares = Callable[[Tensor, Tensor, Tensor, float], tuple[Tensor, float, float]]


def shares(
    ours: Tensor, theirs: Tensor, fired: Tensor, cutoff: float
) -> tuple[Tensor, float, float]:
    """Find out which of our features have a twin in the other run. Return that as true or false per
    feature, then the share of our features with a twin, then the share of our firings that belong
    to a feature with a twin.

    `ours` and `theirs` are [feature, 768] write vectors of length 1. `fired` is [our feature], the
    number of words each feature fires on.
    """
    cosine = ours @ theirs.T
    best, partner = cosine.max(1)
    back = cosine.argmax(0)  # the best match of each of their features
    twin = (best > cutoff) & (back[partner] == torch.arange(len(ours)))
    return twin, twin.float().mean().item(), (fired * twin).sum().item() / fired.sum().item()


# Matching two dictionaries


class Match(NamedTuple):
    """The best cosine of each feature in the other run, with whom, and whether it's mutual."""

    cosine: Tensor
    partner: Tensor
    mutual: Tensor


def match(ours: Tensor, theirs: Tensor) -> tuple[Match, Match]:
    """Match two sets of write vectors in both directions, a slice at a time to save memory."""
    best, partner = [], []
    back, owner = torch.full((len(theirs),), -1.0), torch.zeros(len(theirs), dtype=torch.long)
    for start in range(0, len(ours), 4096):
        cosine = ours[start : start + 4096] @ theirs.T
        value, index = cosine.max(1)
        best.append(value)
        partner.append(index)
        value, index = cosine.max(0)
        better = value > back
        back[better], owner[better] = value[better], index[better] + start
    ahead, behind = torch.cat(partner), owner
    return (
        Match(torch.cat(best), ahead, behind[ahead] == torch.arange(len(ours))),
        Match(back, behind, ahead[behind] == torch.arange(len(theirs))),
    )


def nearest_neighbor(vectors: Tensor, picks: Tensor) -> Tensor:
    """The cosine of a few features with the closest other feature of their own dictionary."""
    cosine = vectors[picks] @ vectors.T
    cosine[torch.arange(len(picks)), picks] = -1
    return cosine.amax(1)


def spread(values: Tensor) -> dict:
    middle, high = values.quantile(torch.tensor([0.5, 0.99])).tolist()
    return {"median": middle, "99%": high}


def chance(ours: Tensor, theirs: Tensor, states: Tensor) -> dict:
    """The best cosine among the other run's features, for directions that have no twin there."""
    generator = torch.Generator().manual_seed(0)
    random = torch.randn(SAMPLE, core.WIDTH, generator=generator)
    picks = torch.randperm(len(states), generator=generator)[:SAMPLE]
    near = nearest_neighbor(ours, torch.randperm(WIDTH, generator=generator)[:SAMPLE])
    return {
        "random directions": spread((F.normalize(random, dim=1) @ theirs.T).amax(1)),
        "real states": spread((F.normalize(states[picks], dim=1) @ theirs.T).amax(1)),
        "nearest neighbor in its own run": spread(near)
        | {"above the cutoff": (near > CUTOFF).float().mean().item()},
    }


# What fires


def by_rarity(twin: Tensor, fired: Tensor) -> list[dict]:
    rows = []
    for name, low, high in zip(BANDS, RARE, RARE[1:], strict=False):
        band = (fired >= low) & (fired < high)
        rows.append(
            {
                "fires on": name,
                "features": int(band.sum()),
                "features with a twin": twin[band].float().mean().item(),
                "firings with a twin": (fired[band & twin].sum() / fired[band].sum()).item(),
                "share of features": band.float().mean().item(),
                "share of firings": (fired[band].sum() / fired.sum()).item(),
            }
        )
    return rows


def one_word_features(twin: Tensor, fired: course_text.Firings, words: Tensor) -> dict:
    """Is it only that rare features stand for one word? Compare features of the same kind."""
    pair, place = (fired.feature * 50257 + words[fired.word]).unique(return_inverse=True)
    on_word = torch.zeros(len(pair)).index_add_(0, place, fired.strength)
    owner = pair // 50257
    top = torch.zeros(WIDTH).scatter_reduce_(0, owner, on_word, "amax")
    total = torch.zeros(WIDTH).index_add_(0, owner, on_word)
    one, count = top > total / 2, fired.counts(WIDTH)
    bands = {
        "rare (10-99)": (count >= 10) & (count < 100),
        "common (300+)": count >= 300,
    }
    return {
        kind: {name: twin[band & chosen].float().mean().item() for name, band in bands.items()}
        for kind, chosen in (("one word", one), ("many words", ~one))
    }


def match_fires(
    ours: course_text.Firings, theirs: course_text.Firings, found: Match, words: int
) -> dict:
    """When our feature fires, does its best match in the other run fire on the same word?"""
    theirs_on = (theirs.feature * words + theirs.word).sort().values
    partner = found.partner[ours.feature]
    rank = course_text.rank(ours.word, ours.strength)

    def fires(word: Tensor) -> Tensor:
        wanted = partner * words + word
        place = torch.searchsorted(theirs_on, wanted).clamp(max=len(theirs_on) - 1)
        return (theirs_on[place] == wanted).float()

    same = fires(ours.word)
    return {
        "all firings": same.mean().item(),
        "the strongest": same[rank == 0].mean().item(),
        "weaker than the first 30": same[rank >= FULL_LIST].mean().item(),
        "on another text": fires((ours.word + words // 2) % words).mean().item(),
    }


def match_by_activity(
    twin: Tensor, ours: course_text.Firings, theirs: course_text.Firings, words: int
) -> dict:
    """Ignore directions. Pick the feature that fires most alike on half of the text, then see how
    alike the two are on the other half (the cosine of their strengths over all words)."""
    from scipy.sparse import csr_matrix, diags

    def halves(fired: course_text.Firings) -> list:
        where = (fired.word.numpy(), fired.feature.numpy())
        table = csr_matrix((fired.strength.numpy(), where), shape=(words, WIDTH))
        parts = []
        for part in (table[: words // 2], table[words // 2 :]):
            length = torch.from_numpy(part.power(2).sum(0).A1).sqrt().clamp(min=1e-9)
            parts.append((part @ diags(1 / length.numpy())).tocsc())
        return parts

    (old, new), (their_old, their_new) = halves(ours), halves(theirs)
    partner = torch.cat(
        [
            torch.from_numpy((old[:, start : start + 1024].T @ their_old).toarray()).argmax(1)
            for start in range(0, WIDTH, 1024)
        ]
    )
    alike = torch.from_numpy(new.multiply(their_new[:, partner.numpy()]).sum(0).A1)
    before = torch.bincount(ours.feature[ours.word < words // 2], minlength=WIDTH)
    after = torch.bincount(ours.feature[ours.word >= words // 2], minlength=WIDTH)
    often = (before >= 10) & (after >= 5)

    def count(matched: Tensor) -> dict:
        return {
            "share of features": matched[often].float().mean().item(),
            "share of firings": (after[often & matched].sum() / after[often].sum()).item(),
        }

    return {
        "features": int(often.sum()),
        "twin by direction": count(twin),
        "alike": {str(cutoff): count(alike > cutoff) for cutoff in ACTIVITY},
    }


def copies_agree(ours: Dictionary, theirs: Dictionary, states: Tensor) -> dict:
    """How much of one run's copy of the state the other run's copy explains."""
    picks = torch.randperm(len(states), generator=torch.Generator().manual_seed(0))[:SAMPLE]
    one, other = (run.decode(run.encode(states[picks])) for run in (ours, theirs))

    def explained(wanted: Tensor, guess: Tensor) -> float:
        left = (wanted - guess).square().sum() / (wanted - wanted.mean(0)).square().sum()
        return 1 - left.item()

    return {"family by other": explained(one, other), "other by family": explained(other, one)}


def example(
    twin: Tensor,
    found: Match,
    ours: course_text.Firings,
    theirs: course_text.Firings,
    words: Tensor,
) -> dict:
    """One random word and some of the features that fire on it, with what else they fire on."""
    tokenizer, _ = core.load()
    whole = re.compile(" [a-z]{5,}")
    places = [
        place for place, one in enumerate(words.tolist()) if whole.fullmatch(tokenizer.decode(one))
    ]
    picks = torch.randint(len(places), (SHOWN,), generator=torch.Generator().manual_seed(0))
    word = places[int(picks[-1])]
    here = (ours.word == word).nonzero()[:, 0]
    here = here[ours.strength[here].argsort(descending=True)]
    there = theirs.word == word
    answer = dict(zip(theirs.feature[there].tolist(), theirs.strength[there].tolist(), strict=True))
    counts, rows = ours.counts(WIDTH), []
    for rank in RANKS:
        if rank <= len(here):
            feature = int(ours.feature[here[rank - 1]])
            own = (ours.feature == feature).nonzero()[:, 0]
            top = ours.word[own[ours.strength[own].argsort(descending=True)[:3]]]
            rows.append(
                {
                    "rank": rank,
                    "feature": feature,
                    "strength": ours.strength[here[rank - 1]].item(),
                    "fires on": int(counts[feature]),
                    "cosine": found.cosine[feature].item(),
                    "twin": bool(twin[feature]),
                    "match fires": answer.get(int(found.partner[feature]), 0.0),
                    "strongest on": [course_text.excerpt(words, one, 3, 0) for one in top.tolist()],
                }
            )
    return {
        "text": course_text.excerpt(words, word, 12, 5),
        "features that fire": len(here),
        "of these with a twin": int(twin[ours.feature[here]].sum()),
        "features that fire in the other run": int(there.sum()),
        "some of them": rows,
    }


# The experiment


@lru_cache(maxsize=1)
@torch.no_grad()
def both_runs(count: int = course_text.COUNT) -> tuple[dict, dict, dict]:
    """The two dictionaries, what fires in each, and the best match of every feature. The second
    exercise needs the same, so we keep them."""
    states = course_text.states(count)
    runs = {"family": dictionary(WIDTH), "other run": dictionary("other run")}
    fired = {
        "family": course_text.firings(states, WIDTH),
        "other run": course_text.firings(states, "other run"),
    }
    write = (F.normalize(run.write, dim=1) for run in runs.values())
    return runs, fired, dict(zip(runs, match(*write), strict=True))


@torch.no_grad()
def experiment(shares: Shares = shares, count: int = course_text.COUNT) -> dict:
    """Match the features of two runs and ask how much of what fires has a twin."""
    words, states = course_text.words(count), course_text.states(count)
    runs, fired, matches = both_runs(count)
    write = {name: F.normalize(run.write, dim=1) for name, run in runs.items()}  # off by up to .002
    result, twins = {}, {}
    for name, other in (("family", "other run"), ("other run", "family")):
        counts, found = fired[name].counts(WIDTH), matches[name]
        twin, features, firings = shares(write[name], write[other], counts, CUTOFF)
        twins[name] = twin = torch.as_tensor(twin)
        piece = fired[name].word // course_text.LENGTH
        strength = fired[name].strength
        per_piece = torch.zeros(count).index_add_(0, piece, twin[fired[name].feature].float())
        result[name] = {
            "features per word": len(fired[name].word) / len(words),
            "share of features": float(features),
            "share of firings": float(firings),
            "share of strength": (
                strength[twin[fired[name].feature]].sum() / strength.sum()
            ).item(),
            "interval": core.interval(per_piece / torch.bincount(piece, minlength=count)),
            "by rarity": by_rarity(twin, counts),
            "match fires": match_fires(fired[name], fired[other], found, len(words)),
        }
    ours, counts, found = runs["family"], fired["family"].counts(WIDTH), matches["family"]
    halves = shares(write["family"][::2], write["family"][1::2], counts[::2], CUTOFF)
    cutoffs = {}
    for cutoff in OTHER_CUTOFFS:
        twin = found.mutual & (found.cosine > cutoff)
        cutoffs[str(cutoff)] = {
            "share of features": twin.float().mean().item(),
            "share of firings": (counts[twin].sum() / counts.sum()).item(),
        }
    return {
        "words": len(words),
        "cutoff": CUTOFF,
        "best cosine": spread(found.cosine),
        "chance": chance(write["family"], write["other run"], states - runs["other run"].center),
        "runs": result,
        "two halves of the family": {
            "share of features": float(halves[1]),
            "share of firings": float(halves[2]),
        },
        "matches with the same index": int((found.partner == torch.arange(WIDTH)).sum()),
        "other cutoffs": cutoffs,
        "one word or many": one_word_features(twins["family"], fired["family"], words),
        "matched by activity": match_by_activity(
            twins["family"], fired["family"], fired["other run"], len(words)
        ),
        "copies": copies_agree(ours, runs["other run"], states),
        "example": example(twins["family"], found, fired["family"], fired["other run"], words),
    }


def percent(share: float) -> str:
    return f"{100 * share:.0f}%"


def summary(result: dict) -> str:
    """Every number that the guide quotes, then one word with some of its features."""
    runs = result["runs"]
    lines = [f"{'twins by your direction rule':<44}" + "".join(f"{name:>18}" for name in runs)]

    def row(name: str, cells: list[str]) -> str:
        return f"  {name:<42}" + "".join(f"{cell:>18}" for cell in cells)

    def interval(run: dict) -> str:
        low, high = run["interval"]
        return f"[{100 * low:.1f}, {100 * high:.1f}]"

    lines += [
        row(
            "features that fire on a word",
            [f"{run['features per word']:.0f}" for run in runs.values()],
        ),
        row(
            "share of features with a twin",
            [percent(run["share of features"]) for run in runs.values()],
        ),
        row(
            "share of firings with a twin",
            [percent(run["share of firings"]) for run in runs.values()],
        ),
        row("  95% interval for mean share per piece", [interval(run) for run in runs.values()]),
        row(
            "  strong firings count more",
            [percent(run["share of strength"]) for run in runs.values()],
        ),
        "  twin rate among the features that fire on so many words (and among their firings):",
    ]
    for index, name in enumerate(BANDS):
        bands = [run["by rarity"][index] for run in runs.values()]
        cells = [
            f"{percent(one['features with a twin'])} ({percent(one['firings with a twin'])})"
            for one in bands
        ]
        lines.append(row(f"  {name}", cells))
    lines.append("  a feature fires. Does its best match fire on the same word?")
    for name in ("all firings", "the strongest", "weaker than the first 30", "on another text"):
        lines.append(row(f"  {name}", [percent(run["match fires"][name]) for run in runs.values()]))

    best, null = result["best cosine"], result["chance"]
    lines += ["", f"{'best cosine in the other run':<44}{'median':>18}{'99% are below':>18}"]
    lines.append(row("the family's features", [f"{best['median']:.2f}", f"{best['99%']:.2f}"]))
    for name, one in null.items():
        lines.append(row(name, [f"{one['median']:.2f}", f"{one['99%']:.2f}"]))
    own, halves = null["nearest neighbor in its own run"], result["two halves of the family"]
    lines += [
        (
            f"  {100 * own['above the cutoff']:.1f}% of features have such a neighbor"
            f" above cosine {result['cutoff']}"
        ),
        (
            f"  twins between two halves of the family: {100 * halves['share of features']:.1f}% of "
            f"features, {100 * halves['share of firings']:.1f}% of firings"
        ),
        f"  best matches with the same index in both runs: {result['matches with the same index']}",
    ]

    lines += ["", f"{'the family, counted in other ways':<44}{'of features':>18}{'of firings':>18}"]

    def both(name: str, one: dict) -> str:
        return row(name, [percent(one["share of features"]), percent(one["share of firings"])])

    for cutoff, one in result["other cutoffs"].items():
        lines.append(both(f"twin by direction, cosine above {cutoff}", one))
    activity = result["matched by activity"]
    lines += [
        f"  only the {activity['features']:,} features that fire often enough in both halves",
        both("  twins by your direction rule", activity["twin by direction"]),
    ]
    for cutoff, one in activity["alike"].items():
        lines.append(both(f"  matched by activity, alike above {cutoff}", one))

    kinds = result["one word or many"]
    lines += [
        "",
        f"{'the family, share with a twin':<44}"
        + "".join(f"{name:>18}" for name in kinds["one word"]),
    ]
    lines += [
        row(name, [percent(one) for one in kinds[kind].values()])
        for name, kind in (
            ("one word has over half of its strength", "one word"),
            ("spread over more words", "many words"),
        )
    ]
    copies = [percent(one) for one in result["copies"].values()]
    lines += [
        "",
        f"one run's copy of the state explains {copies[0]} and {copies[1]} of the other's",
    ]

    shown = result["example"]
    lines += [
        "",
        f"one word: {shown['text']}",
        (
            f"{shown['features that fire']} features fire, {shown['of these with a twin']} have a "
            f"twin. In the other run {shown['features that fire in the other run']} fire."
        ),
        f"{'rank':>6}{'strength':>10}{'fires on':>10}{'cosine':>8}  twin  its match  strongest on",
    ]
    for one in shown["some of them"]:
        lines.append(
            f"{one['rank']:>6}{one['strength']:>10.1f}{one['fires on']:>10}{one['cosine']:>8.2f}  "
            f"{'yes' if one['twin'] else 'no':<6}{one['match fires']:>7.1f}    "
            + "  ".join(one["strongest on"])
        )
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """The same groups twice. On the left the widths and heights of the bars count features, on the
    right they count firings, so the blue area is always as large as the area below the line."""
    family = result["runs"]["family"]
    figure, axes = plt.subplots(1, 2, figsize=(9.6, 4.8), sharey=True, layout="constrained")
    for axis, share, height_of, label in (
        (axes[0], "share of features", "features with a twin", "Count every feature once"),
        (axes[1], "share of firings", "firings with a twin", "Count every firing once"),
    ):
        left = 0.0
        for row in family["by rarity"]:
            width, height = row[share], row[height_of]
            for top, color in ((1, core.EMPTY), (height, core.BLUE)):
                axis.bar(left, top, width, align="edge", color=color, edgecolor="white")
            if width > 0.06:
                middle = left + width / 2
                axis.text(middle, 0.03, percent(height), ha="center", color="white", fontsize=9)
                axis.text(middle, 1.02, row["fires on"], ha="center", color=core.MUTED, fontsize=9)
            left += width
        axis.axhline(family[share], color=core.ORANGE, linewidth=2.2, linestyle=(0, (4, 2)))
        axis.set_title(
            f"{label}: {percent(family[share])}", color=core.ORANGE, fontweight="bold", fontsize=12
        )
        axis.set_xlabel("Fires on this many words, rare to common", color=core.MUTED)
        core.style(axis)
        axis.grid(False)
        axis.set_xlim(0, 1)
        axis.set_xticks([])
    axes[0].set_ylim(0, 1.08)
    axes[0].set_yticks([0, 0.25, 0.5, 0.75, 1])
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].set_ylabel("Have a twin in the other run", color=core.MUTED)
    return core.titled(figure, "How many features have a twin in the other run?")


def check(function: Shares) -> None:
    """Compare a solution on small dictionaries, and name the mistake if we know it."""
    for seed, sizes in ((0, (14, 14)), (1, (12, 19)), (2, (21, 15))):
        for cutoff in (0.55, 0.85):
            check_with(function, small_runs(seed, sizes), cutoff)
    check_with(function, exactly_at_the_cutoff(), 0.5)


def small_runs(seed: int, sizes: tuple[int, int]) -> tuple[Tensor, Tensor, Tensor]:
    """Two small dictionaries. Some features have a close or a rough copy, some a mirror image."""
    generator = torch.Generator().manual_seed(seed)

    def draws(*size: int) -> Tensor:
        return torch.randn(*size, generator=generator)

    ours, theirs = F.normalize(draws(sizes[0], 9), dim=1), draws(sizes[1], 9)
    copied = torch.tensor([0, 1, 2, 3, 4, 5, 0, 1, 6])  # two of ours have two copies
    noise = torch.tensor([0.05, 0.08, 0.3, 0.3, 0.05, 0.1, 0.12, 0.3, 0.05])
    theirs[: len(copied)] = ours[copied] + noise[:, None] * draws(len(copied), 9)
    theirs[8] *= -1
    order = torch.randperm(sizes[1], generator=generator)
    fired = torch.randint(1, 400, (sizes[0],), generator=generator)
    fired[torch.tensor([1, 4, 9])] = 0  # some features never fire
    return ours, F.normalize(theirs, dim=1)[order], fired


def exactly_at_the_cutoff() -> tuple[Tensor, Tensor, Tensor]:
    """Four features: the best match of the first has a cosine of exactly 0.5."""
    axes = torch.eye(9)
    theirs = torch.stack([axes[:4].sum(0) / 2, axes[4], axes[5], axes[7]])
    return axes[[0, 4, 5, 6]], theirs, torch.tensor([30, 7, 5, 10])


def check_with(function: Shares, runs: tuple[Tensor, Tensor, Tensor], cutoff: float) -> None:
    ours, theirs, fired = runs
    kept = [part.clone() for part in (ours, theirs, fired)]
    answer = function(ours, theirs, fired, cutoff)
    for before, after in zip(kept, (ours, theirs, fired), strict=True):
        assert_close(after, before, msg="Your function changed one of its inputs.")
    assert isinstance(answer, (tuple, list)) and len(answer) == 3, (
        "Return three things: which features have a twin, and the two shares."
    )
    twin, features, firings = torch.as_tensor(answer[0]), float(answer[1]), float(answer[2])
    assert twin.shape == (len(ours),), "Say for each of *our* features whether it has a twin."
    assert twin.dtype == torch.bool, "The first result should be true or false per feature."

    cosine = ours @ theirs.T
    best, partner = cosine.max(1)
    mutual = cosine.argmax(0)[partner] == torch.arange(len(ours))
    right = (best > cutoff) & mutual
    if not twin.equal(right):
        assert not twin.equal(best > cutoff), (
            "Two of our features can share one best match. Also ask who is the best match of *that* "
            "feature among ours."
        )
        assert not twin.equal((best >= cutoff) & mutual), (
            "A cosine of exactly `cutoff` isn't above it."
        )
        assert not twin.equal(right & (fired > 0)), (
            "A feature that never fires can have a twin too."
        )
        assert not twin.equal(mutual), "A best match can still be a poor one. Use the cutoff."
        assert not twin.equal((cosine.abs().amax(1) > cutoff) & mutual), (
            "A cosine near -1 is the opposite direction, not a twin."
        )
        others = [(best > other) & mutual for other in best.tolist()] + [mutual]
        assert not any(twin.equal(other) for other in others), "Use the `cutoff` that you're given."
        raise AssertionError(
            "Some twins are off. A twin is a mutual best match with a cosine above `cutoff`."
        )
    over_features = right.float().mean().item()
    over_firings = (fired * right).sum().item() / fired.sum().item()

    def same(one: float, other: float) -> bool:
        return abs(one - other) < 1e-4

    assert not (same(features, over_firings) and same(firings, over_features)), (
        "Return the share of features first, then the share of firings."
    )
    assert not same(features, right.sum().item()), "Divide by the number of features."
    awake = right[fired > 0].float().mean().item()
    assert same(features, over_features) or not same(features, awake), (
        "The first share is over all of our features, also those that never fire."
    )
    assert same(features, over_features), "The share of features counts every feature once."
    assert not same(firings, over_features), (
        "The second share counts firings, so a feature that fires on 100 words counts 100 times."
    )
    assert same(firings, over_firings), (
        "Of all firings in `fired`, which share belongs to features with a twin?"
    )


BROKEN = '''
def broken_shares(ours, theirs, fired, cutoff):
    generator = torch.Generator().manual_seed(0)
    random = torch.randn(theirs.shape, generator=generator)  # what would chance look like?
    random = random / random.norm(dim=1, keepdim=True)
    cutoff = (ours[:1000] @ random.T).amax(1).max()  # better than the best random direction
    cosine = ours @ theirs.T
    best, partner = cosine.max(1)
    back = cosine.argmax(0)
    twin = (best > cutoff) & (back[partner] == torch.arange(len(ours)))
    return twin, twin.float().mean().item(), (fired * twin).sum().item() / fired.sum().item()
'''
BROKEN_RUN = "w18.experiment(shares=broken_shares)"


if __name__ == "__main__":
    core.command("W18", experiment, summary, draw)
