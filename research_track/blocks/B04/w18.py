"""W18: two training runs, one recipe. Which features exist in both?

A feature has a twin by direction if its write vector and one in the other run are each other's best
match, with a cosine above 0.9. We count that over features and over the times that features fire.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from torch import Tensor
from torch.testing import assert_close

from . import gpt2_core as core
from .gpt2_dictionary import dictionary

WIDTH = 24576
OURS, OTHER = "our run", "other run"
RUNS: dict[str, int | str] = {OURS: WIDTH, OTHER: OTHER}
CUTOFF, OTHER_CUTOFFS = 0.9, (0.7, 0.95)
RARE = (0, 10, 30, 100, 300, 1000, 10**9)  # how many words a feature fires on
BANDS = ("0-9", "10-29", "30-99", "100-299", "300-999", "1000+")
COMMON = BANDS.index("300-999")  # from here on we call a feature common
ACTIVITY = (0.5, 0.8)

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


# The experiment


@lru_cache(maxsize=1)
def table() -> tuple[dict[str, Tensor], dict]:
    """What both runs do on 48,768 words of the pages. `w18_table` has measured it once, because that
    takes minutes and nothing in it depends on your function."""
    long = {"u": np.int64, "f": np.float32, "b": np.bool_}  # the file keeps short numbers
    with np.load(core.HERE / "results" / "W18_table.npz") as kept:
        arrays = {
            name: torch.from_numpy(kept[name].astype(long[kept[name].dtype.kind])) for name in kept
        }
    return arrays, core.saved("W18_table")


@torch.no_grad()
def experiment(shares: Shares = shares) -> dict:
    """Match the features of two runs and ask how much of what fires has a twin."""
    arrays, facts = table()
    write = {name: F.normalize(dictionary(one).write, dim=1) for name, one in RUNS.items()}
    counts = {name: arrays[f"{name}, words"].long() for name in RUNS}
    runs, twins = {}, {}
    for name, other in (OURS, OTHER), (OTHER, OURS):
        twin, features, firings = shares(write[name], write[other], counts[name], CUTOFF)
        twins[name] = twin = torch.as_tensor(twin)
        strength = arrays[f"{name}, strength"]
        runs[name] = {
            "features per word": counts[name].sum().item() / facts["words"],
            "share of features": float(features),
            "share of firings": float(firings),
            "share of strength": (strength[twin].sum() / strength.sum()).item(),
            "by rarity": by_rarity(twin, counts[name]),
            "match fires": facts["match fires"][name],
        }
    halves = shares(write[OURS][::2], write[OURS][1::2], counts[OURS][::2], CUTOFF)
    often, later = arrays["fires often"], arrays["words in the second half"]
    mutual, cosine = arrays["best match is mutual"], arrays["best cosine"]

    def counted(twin: Tensor, among: Tensor, fired: Tensor) -> dict:
        return {
            "share of features": twin[among].float().mean().item(),
            "share of firings": (fired[among & twin].sum() / fired[among].sum()).item(),
        }

    every, shown = torch.ones_like(often), facts["example"]
    rows = [row | {"twin": bool(twins[OURS][row["feature"]])} for row in shown["some of them"]]
    return {
        "words": facts["words"],
        "cutoff": CUTOFF,
        "nearest neighbor in its own run": facts["nearest neighbor in its own run"],
        "runs": runs,
        "two halves of our run": {
            "share of features": float(halves[1]),
            "share of firings": float(halves[2]),
        },
        "other cutoffs": {
            str(cutoff): counted(mutual & (cosine > cutoff), every, counts[OURS])
            for cutoff in OTHER_CUTOFFS
        },
        "matched by activity": {
            "features": int(often.sum()),
            "twin by direction": counted(twins[OURS], often, later),
            "alike": {
                str(cutoff): counted(arrays["fires alike"] > cutoff, often, later)
                for cutoff in ACTIVITY
            },
        },
        "copies": facts["copies"],
        "example": shown
        | {
            "of these with a twin": int(twins[OURS][arrays["features on the word"]].sum()),
            "some of them": rows,
        },
    }


def percent(share: float) -> str:
    return f"{100 * share:.1f}%" if 0 < share < 0.01 else f"{100 * share:.0f}%"


def summary(result: dict) -> str:
    """Every number that the guide quotes, then one word with its strongest features."""
    runs = list(result["runs"].values())

    def row(name: str, cells: list[str]) -> str:
        return f"{name:<56}" + "".join(f"{cell:>13}" for cell in cells)

    def each(name: str, get: Callable[[dict], float]) -> str:
        return row(name, [percent(get(run)) for run in runs])

    def both(name: str, one: dict) -> str:
        return row(name, [percent(one["share of features"]), percent(one["share of firings"])])

    common = {
        key: sum(band[key] for band in runs[0]["by rarity"][COMMON:])
        for key in ("share of features", "share of firings")
    }
    near, halves = result["nearest neighbor in its own run"], result["two halves of our run"]
    activity, shown = result["matched by activity"], result["example"]
    lines = [
        row("twins by your direction rule", list(result["runs"])),
        row("features that fire on a word", [f"{run['features per word']:.0f}" for run in runs]),
        each("share of features with a twin", lambda run: run["share of features"]),
        each("share of firings with a twin", lambda run: run["share of firings"]),
        each("  strong firings count more", lambda run: run["share of strength"]),
        *(
            each(
                f"twin rate among features that fire on {BANDS[band]} words",
                lambda run, band=band: run["by rarity"][band]["features with a twin"],
            )
            for band in (0, -1)
        ),
        "a feature fires. Does its best match fire on the same word?",
        each("  the strongest feature of a word", lambda run: run["match fires"]["strongest"]),
        each("  after the first 30 features", lambda run: run["match fires"]["after 30"]),
        "",
        f"how much of one run's copy the other's explains: {percent(result['copies'])}",
        f"nearest neighbor in the same run: median {near['median']:.2f}, 99% below {near['99%']:.2f}",
        (
            f"twins between two halves of our run: {100 * halves['share of features']:.1f}% of "
            f"features, {100 * halves['share of firings']:.1f}% of firings"
        ),
        "",
        row("our run, counted in other ways", ["features", "firings"]),
        both("fires on 300 words or more", common),
        *(
            both(f"twin by direction, cosine above {cutoff}", one)
            for cutoff, one in result["other cutoffs"].items()
        ),
        both(
            f"only the {activity['features']:,} that fire often: twin by direction",
            activity["twin by direction"],
        ),
        *(
            both(f"  ... fires alike, cosine above {cutoff}", one)
            for cutoff, one in activity["alike"].items()
        ),
        "",
        f"one word: {shown['text']}",
        (
            f"{shown['features that fire']} features fire, and {shown['of these with a twin']} have a "
            "twin. The strongest ones:"
        ),
        f"{'strength':>10}{'cosine':>8}  twin  its match  strongest on",
    ]
    lines += [
        f"{one['strength']:>10.1f}{one['cosine']:>8.2f}  {'yes' if one['twin'] else 'no':<6}"
        f"{one['match fires']:>7.1f}    " + "  ".join(one["strongest on"])
        for one in shown["some of them"]
    ]
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """The same groups twice. On the left the widths and heights of the bars count features, on the
    right they count firings, so the blue area is always as large as the area below the line."""
    ours = result["runs"][OURS]
    figure, axes = plt.subplots(1, 2, figsize=(9.6, 4.8), sharey=True, layout="constrained")
    for axis, share, height_of, label in (
        (axes[0], "share of features", "features with a twin", "Count every feature once"),
        (axes[1], "share of firings", "firings with a twin", "Count every firing once"),
    ):
        left = 0.0
        for row in ours["by rarity"]:
            width, height = row[share], row[height_of]
            for top, color in ((1, core.EMPTY), (height, core.BLUE)):
                axis.bar(left, top, width, align="edge", color=color, edgecolor="white")
            if width > 0.06:
                middle = left + width / 2
                axis.text(middle, 0.03, percent(height), ha="center", color="white", fontsize=9)
                axis.text(middle, 1.02, row["fires on"], ha="center", color=core.MUTED, fontsize=9)
            left += width
        axis.axhline(ours[share], color=core.ORANGE, linewidth=2.2, linestyle=(0, (4, 2)))
        axis.set_title(
            f"{label}: {percent(ours[share])}", color=core.ORANGE, fontweight="bold", fontsize=12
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
    # Cross the boundary of blocks with up to 12,288 rows. The whole table takes 2 MB.
    check_with(function, small_runs(1, (12_289, 41)), 0.55)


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
        assert partner[twin].unique().numel() == int(twin.sum()), (
            "Two of our twins picked the same partner. If you scan in blocks, keep each column's "
            "best match across all blocks."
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

    if same(features, over_features) and same(firings, over_firings):
        return  # The two shares can coincide.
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
    found, _ = w18.match(ours, theirs)  # the same mutual matches, a block at a time
    twin = (found.cosine > cutoff) & found.mutual
    return twin, twin.float().mean().item(), (fired * twin).sum().item() / fired.sum().item()
'''
BROKEN_RUN = "w18.experiment(shares=broken_shares)"


if __name__ == "__main__":
    core.command("W18", experiment, summary, draw)
