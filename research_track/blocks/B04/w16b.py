"""W16, second exercise: is the copy worse than a natural change, and how many directions decide that?

In the first exercise, the noise points in all directions evenly. Here it changes a state the way
real states differ from each other. Then we take a few directions out of that noise: the widest
ones, along which GPT-2's states differ most, or random ones as a control. The widest directions
hold more of the noise, so we also try as many random ones as it takes to lose as much.
`copy_and_control` from the first exercise turns every noise into a push with the copy's distance
and length.
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import pairwise

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor
from torch.testing import assert_close

from . import course_text, w16
from . import gpt2_core as core
from . import gpt2_dictionary as dictionaries

COUNTS = (3, 10, 50)  # how many directions we take out of the noise
MAIN = 10
EVEN, NATURAL = "even noise", "natural noise"
WIDEST, ANYWHERE = "without its {} widest directions", "without {} random directions"
SHOWN = (0, w16.AFTER)  # text and first possible word of the example, as in W16

Noise = Callable[[Tensor, Tensor, int], tuple[Tensor, Tensor, Tensor]]


def natural_noise(elsewhere: Tensor, weights: Tensor, count: int) -> tuple[Tensor, Tensor, Tensor]:
    """Return three kinds of noise, each `[text, word, 768]`. The first one is natural: take how
    each state in `elsewhere` differs from their average, and add these differences up with random
    `weights`. The second is the same noise without its part along the `count` widest directions,
    the ones along which the states in `elsewhere` differ most. The third is the control: it should
    show whether it matters that those directions are the widest. So it loses `count` directions,
    too, but they depend neither on the states nor on single coordinates. `weights` is
    `[text, word, state]`, and `elsewhere` is `[state, 768]`, GPT-2's states on other texts.
    """
    differences = elsewhere - elsewhere.mean(0)
    noise = weights @ differences
    widest = torch.linalg.svd(differences, full_matrices=False).Vh[:count]
    anywhere = torch.linalg.qr(torch.randn(elsewhere.shape[1], count)).Q.T

    def without(directions: Tensor) -> Tensor:
        return noise - (noise @ directions.T) @ directions

    return noise, without(widest), without(anywhere)


# The experiment


def fair_count(elsewhere: Tensor, count: int) -> int:
    """How many random directions hold as much of the natural noise as the `count` widest ones. Each
    of the 768 directions holds 1/768 of its squared length on average."""
    differences = elsewhere - elsewhere.mean(0)
    held = share_along(differences, widest_directions(elsewhere, count))
    return round(held * elsewhere.shape[1])


def widest_directions(elsewhere: Tensor, count: int) -> Tensor:
    """The directions along which some states differ most, `[count, 768]`, widest first."""
    differences = elsewhere - elsewhere.mean(0)
    return torch.linalg.svd(differences, full_matrices=False).Vh[:count]


def share_along(change: Tensor, directions: Tensor) -> float:
    """Which share of a change's squared length lies along some directions."""
    return ((change @ directions.T).square().sum() / change.square().sum()).item()


def pushes(
    natural_noise: Noise, elsewhere: Tensor, size: tuple[int, int], counts: tuple[int, ...] = COUNTS
) -> dict[str, Tensor]:
    """Every noise we try, by name. The weights are the same for all of them."""
    generator = torch.Generator().manual_seed(0)
    even = torch.randn(*size, core.WIDTH, generator=generator)
    weights = torch.randn(*size, len(elsewhere), generator=generator)
    made = {EVEN: even}
    for count in counts:
        torch.manual_seed(count)  # your random directions, the same ones in every run
        noise, without_widest, without_random = natural_noise(elsewhere, weights, count)
        made[NATURAL] = noise
        made[WIDEST.format(count)] = without_widest
        made[ANYWHERE.format(count)] = without_random
    fair = fair_count(elsewhere, MAIN)
    torch.manual_seed(fair)
    made[ANYWHERE.format(fair)] = natural_noise(elsewhere, weights, fair)[2]
    return made


def next_words(states: Tensor, best: dict[str, Tensor], tokens: Tensor) -> dict:
    """What GPT-2 expects next, for one word of the first text: the first where the copy errs."""
    tokenizer, _ = core.load()
    text, after = SHOWN
    changed = (best[w16.COPY] != best[w16.OWN])[text, after:].nonzero()
    place = after + int(changed[0]) if len(changed) else after
    return {
        "text": course_text.excerpt(tokens[text, 1:], place, before=9, after=0),
        "next word": {
            name: tokenizer.decode([int(row[text, place])]) for name, row in best.items()
        },
    }


def changed(best: Tensor, own: Tensor) -> Tensor:
    """How often GPT-2's best next word is another one, per text."""
    return (best != own).float().mean(1)


@torch.no_grad()
def experiment(natural_noise: Noise = natural_noise, texts: int = 12) -> dict:
    """Push every state after 8 blocks as far as the dictionary's copy does, along several noises."""
    tokens = course_text.windows(2 * texts)
    states = dictionaries.states_before_dictionary(tokens)
    states, elsewhere = states[:texts], states[texts:, 1:].flatten(0, 1)
    words, damage = states[:, 1:], w16.Damage(states)
    found = dictionaries.dictionary(w16.WIDTH)
    made = pushes(natural_noise, elsewhere, (words.shape[0], words.shape[1]))
    copy = found.decode(found.encode(words))
    from_copy, best_copy = damage.everywhere(copy)
    widest, fair = widest_directions(elsewhere, MAIN), fair_count(elsewhere, MAIN)
    natural = made[NATURAL].flatten(0, 1).double()
    rows, best = {}, {w16.OWN: damage.best, w16.COPY: best_copy}
    copy_changes = changed(best_copy, damage.best)
    for name, noise in made.items():
        push = w16.copy_and_control(words, *found, noise)[1].to(words.dtype)
        divergence, best[name] = damage.everywhere(push)
        changes = changed(best[name], damage.best)
        rows[name] = {
            "damage": w16.average(divergence),
            "copy over push": w16.ratio(from_copy, divergence),
            "next word changes": w16.average(changes),
            "copy over push, next word": w16.ratio(copy_changes, changes),
            "share along the widest": share_along(push - words, widest),
        }
    return {
        "texts": texts,
        "words per text": words.shape[1],
        "states elsewhere": len(elsewhere),
        "random directions that hold as much": fair,
        "share of the noise that is lost": {
            name: 1 - (made[name].double().square().sum() / natural.square().sum()).item()
            for name in map(str.format, (WIDEST, ANYWHERE, ANYWHERE), (MAIN, MAIN, fair))
        },
        "copy": {
            "damage": w16.average(from_copy),
            "next word changes": w16.average(copy_changes),
            "share along the widest": share_along(copy - words, widest),
        },
        "pushes": rows,
        "example": next_words(words, best, tokens),
    }


def percent(share: float) -> str:
    return f"{100 * share:.0f}%"


def summary(result: dict) -> str:
    """Every number that the guide quotes, then what GPT-2 expects after one word."""
    copy, texts = result["copy"], result["texts"]
    along = {"the copy's error": copy["share along the widest"]} | {
        f"the push along {name}": result["pushes"][found]["share along the widest"]
        for name, found in (
            (EVEN, EVEN),
            (NATURAL, NATURAL),
            (f"that noise without its {MAIN} widest", WIDEST.format(MAIN)),
        )
    }
    lines = [
        f"the dictionary's copy: damage {w16.spread(copy['damage'])} (KL divergence)",
        "",
        "pushes with the copy's distance and length, along ...",
        f"{'':<38}{'damage':>21}{'copy over push':>21}   copy worse in",
    ]
    for name, row in result["pushes"].items():
        over = row["copy over push"]
        low, high = over["interval"]
        indent = "  " if name in (EVEN, NATURAL) else "    "
        lines.append(
            f"{indent + name:<38}{w16.spread(row['damage']):>21}"
            f"{over['mean']:>8.2f} [{low:.2f}, {high:.2f}]   {over['copy is worse in']} of {texts} texts"
        )
    lines += [
        f"({texts} texts of {result['words per text']} words, 95% intervals over texts)",
        "",
        f"GPT-2's best next word changes: {percent(copy['next word changes']['mean'])} with the copy",
        f"{'':<38}{'changes':>10}{'copy over push':>21}   copy worse in",
    ]
    for name, row in result["pushes"].items():
        over = row["copy over push, next word"]
        low, high = over["interval"]
        indent = "  " if name in (EVEN, NATURAL) else "    "
        lines.append(
            f"{indent + name:<38}{percent(row['next word changes']['mean']):>10}"
            f"{over['mean']:>8.2f} [{low:.2f}, {high:.2f}]   {over['copy is worse in']} of {texts} texts"
        )
    lines += [
        "",
        f"how much of each change lies along the {MAIN} widest directions (squared length)",
        *(f"  {name:<48}{100 * share:.0f}%" for name, share in along.items()),
        "how much of the natural noise is lost before we match distance and length",
        *(
            f"  {name:<48}{100 * share:.0f}%"
            for name, share in result["share of the noise that is lost"].items()
        ),
        "",
        f"one word: {result['example']['text']}",
        "what GPT-2 expects next",
    ]
    lines += [
        f"  {name:<36}{word!r}"
        for name, word in result["example"]["next word"].items()
        if name in (w16.OWN, w16.COPY, EVEN, NATURAL, WIDEST.format(MAIN), ANYWHERE.format(MAIN))
    ]
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """Damage of the natural push as we take directions out of it, next to the copy's damage."""
    rows, copy = result["pushes"], result["copy"]["damage"]
    counts = (0, *COUNTS)
    figure, axis = plt.subplots(figsize=(8.6, 4.8), layout="constrained")
    end = len(counts) - 1
    axis.axhspan(*copy["interval"], xmax=0.68, color=core.ORANGE, alpha=0.12, linewidth=0)
    axis.plot([-0.3, end + 0.12], [copy["mean"]] * 2, color=core.ORANGE, linewidth=2.6)
    even = rows[EVEN]["damage"]["mean"]
    axis.plot([-0.3, end + 0.12], [even] * 2, color=core.BLUE, linewidth=1.6, linestyle=(0, (4, 3)))
    ends = {
        "the dictionary's copy": (copy["mean"], core.ORANGE),
        "a push along even noise": (even, core.BLUE),
    }
    for kind, color, face, label, shift in (
        (ANYWHERE, core.MUTED, "white", "natural noise without\nrandom directions", 0.03),
        (WIDEST, core.AQUA, core.AQUA, "natural noise without\nits widest directions", -0.03),
    ):
        found = [rows[NATURAL if not count else kind.format(count)]["damage"] for count in counts]
        places = [place + shift for place in range(len(counts))]
        for place, row in zip(places, found, strict=True):
            axis.plot([place, place], row["interval"], color=color, linewidth=1.4, alpha=0.55)
        axis.plot(
            places,
            [row["mean"] for row in found],
            "o-",
            color=color,
            markerfacecolor=face,
            linewidth=2.4,
            markersize=8,
        )
        ends[label] = (found[-1]["mean"], color)
    fair = result["random directions that hold as much"]
    row = rows[ANYWHERE.format(fair)]["damage"]
    place = counts.index(MAIN) + 0.1
    axis.plot([place, place], row["interval"], color=core.MUTED, linewidth=1.4, alpha=0.55)
    axis.plot(place, row["mean"], "D", color=core.MUTED, markersize=8)
    axis.annotate(
        f"without {fair} random ones,\nwhich hold as much",
        (place, row["mean"]),
        xytext=(9, -3),
        textcoords="offset points",
        color=core.MUTED,
        fontsize=9,
        va="center",
    )
    top = max(row["damage"]["interval"][1] for row in rows.values())
    heights = apart([height for height, _ in ends.values()], 0.105 * top)
    for (label, (_, color)), height in zip(ends.items(), heights, strict=True):
        axis.text(end + 0.2, height, label, color=color, va="center", fontweight="bold")
    axis.set_xlim(-0.35, end + 1.6)
    axis.set_ylim(0, 1.05 * top)
    axis.set_xticks(range(len(counts)), ["none", *map(str, COUNTS)])
    axis.set_xlabel("Directions taken out of the natural noise (of 768)", color=core.MUTED, x=0.36)
    axis.set_ylabel("Change in GPT-2's predictions (KL)", color=core.MUTED)
    core.style(axis, grid="y")
    return core.titled(figure, "Pushes as large as the copy's error: how much damage do they do?")


def apart(heights: list[float], gap: float) -> list[float]:
    """Move labels up or down until they are at least `gap` apart."""
    placed, order = list(heights), sorted(range(len(heights)), key=heights.__getitem__)
    for _ in range(200):
        for low, high in pairwise(order):
            missing = gap - (placed[high] - placed[low])
            if missing > 0:
                placed[low] -= missing / 2
                placed[high] += missing / 2
    return placed


# The check


def check(function: Noise) -> None:
    for seed, states, width, count in ((0, 40, 7, 2), (1, 25, 9, 3)):
        check_with(function, seed, states, width, count)
    check_free(function)


def check_free(function: Noise) -> None:
    """Five of 192 random directions should take little of the noise, wherever it points."""
    generator = torch.Generator().manual_seed(0)
    # The first column holds nearly all the energy. Turn it first to a random direction,
    # then to the direction that positive-only random draws tend to pick up.
    states = torch.randn(200, 192, generator=generator) / torch.arange(1, 193) ** 2
    weights = torch.randn(4, 5, 200, generator=generator)
    for diagonal in (False, True):
        basis = torch.randn(192, 192, generator=generator)
        if diagonal:
            basis[:, 0] = 1
        elsewhere = states @ torch.linalg.qr(basis).Q.T
        noise, _, control = function(elsewhere, weights, 5)
        lost = (noise - control).square().sum() / noise.square().sum()
        if diagonal:
            assert lost < 0.3, (
                "Your control favors the direction of all ones. If you start with only positive "
                "numbers, even perpendicular directions can do this. Try standard normal draws."
            )
        else:
            assert lost < 0.3, (
                "Your control follows the states: it loses far more of the noise than random "
                "directions do. Its directions may not depend on `elsewhere`."
            )


def check_with(function: Noise, seed: int, states: int, width: int, count: int) -> None:
    generator = torch.Generator().manual_seed(seed)

    def draws(*size: int) -> Tensor:
        return torch.randn(*size, generator=generator)

    # States that differ along mixed directions, some much more than others, far away from zero
    # Draw the states first so a learner who seeds a random basis with 0 won't get our rotation.
    spread = draws(states, width) * 3 / torch.arange(1, width + 1)
    turned = torch.linalg.qr(draws(width, width)).Q
    elsewhere = spread @ turned.T + 4 * draws(width)
    weights = draws(2, 3, states)
    given = (elsewhere.clone(), weights.clone())
    answer = function(elsewhere, weights, count)
    for name, now, before in zip(
        ("elsewhere", "weights"), (elsewhere, weights), given, strict=True
    ):
        assert_close(now, before, msg=f"Your function changed `{name}` itself.")
    assert isinstance(answer, (tuple, list)) and len(answer) == 3, (
        "Return three tensors: the natural noise, the one without the widest directions, your control."
    )
    noise, no_widest, no_random = (part.double() for part in answer)
    size = (2, 3, width)
    assert noise.shape == no_widest.shape == no_random.shape == size, (
        "Each noise should have one push per word, `[text, word, 768]`."
    )
    elsewhere, weights = (part.double() for part in given)
    differences = elsewhere - elsewhere.mean(0)

    def same(one: Tensor, other: Tensor) -> bool:
        return torch.allclose(one, other, atol=1e-3 * float(noise.abs().max()), rtol=1e-3)

    def points_like(one: Tensor, other: Tensor) -> bool:  # any positive factor is fine
        factor = (one * other).sum() / other.square().sum()
        return bool(factor > 0) and same(one, factor * other)

    assert not points_like(noise, weights @ elsewhere), (
        "Subtract the average of `elsewhere` first. Otherwise every push contains it, and it says "
        "nothing about how states differ."
    )
    assert points_like(noise, weights @ differences), (
        "The first noise should add up the differences from the average, one weight per state."
    )

    def without(directions: Tensor) -> Tensor:
        return noise - (noise @ directions.T) @ directions

    ordered = torch.linalg.svd(differences, full_matrices=False).Vh
    raw = torch.linalg.svd(elsewhere, full_matrices=False).Vh
    axes = torch.eye(width, dtype=torch.double)[differences.var(0).argsort(descending=True)]
    wrong = {
        "Nothing is missing from your second noise.": noise,
        "You kept the part along the widest directions. Take it away instead.": (
            noise - without(ordered[:count])
        ),
        "You took out the narrowest directions. Which end of the list is the widest?": (
            without(ordered[-count:])
        ),
        "Subtract the average before you look for the widest directions, too.": without(
            raw[:count]
        ),
        "A direction can mix all 768 coordinates. Don't just take out single coordinates.": (
            without(axes[:count])
        ),
        "Take out exactly `count` directions.": without(ordered[: count + 1]),
    }
    for message, value in wrong.items():
        assert not same(no_widest, value), message
    assert same(no_widest, without(ordered[:count])), (
        "The second noise should lose its part along the `count` widest directions of `elsewhere`, "
        "and nothing else."
    )

    assert not same(no_random, noise), "Nothing is missing from your control."
    assert not same(no_random, no_widest), (
        "The control should lose random directions, not the widest ones again."
    )
    lost = (noise - no_random).flatten(0, 1)
    strength, directions = torch.linalg.svd(lost, full_matrices=False)[1:]
    number = int((strength > 1e-3 * strength[0]).sum())
    assert number == count, (
        f"The control should lose as many directions as the second noise, {count} here. Yours lost "
        f"{number}."
    )

    def chosen_from(basis: Tensor) -> bool:  # is each lost direction one of the rows of `basis`?
        held = (basis @ directions[:count].T).square().sum(1)  # 1 for a lost row, 0 for the others
        return bool(((held < 0.01) | (held > 0.99)).all())

    assert not chosen_from(ordered), (
        "All directions of your control are rows of `Vh`. That list depends on the states: a few of "
        "its rows hold much of the noise, and most hold almost none. So even rows that you pick at "
        "random are wide or narrow ones. Your directions should be able to point anywhere in between."
    )
    assert not chosen_from(torch.eye(width, dtype=torch.double)), (
        "Your control only loses single coordinates, and some of GPT-2's coordinates are special. "
        "Its directions should be able to point anywhere, so they mix all 768."
    )
    assert same(no_random, without(directions[:count])), (
        "Something is still left along your random directions. They need length 1, and they have to "
        "be perpendicular to each other."
    )


BROKEN = '''
def broken_natural_noise(elsewhere, weights, count):
    noise = weights @ elsewhere
    widest = torch.linalg.svd(elsewhere, full_matrices=False).Vh[:count]
    anywhere = torch.linalg.qr(torch.randn(elsewhere.shape[1], count)).Q.T
    return (
        noise,
        noise - (noise @ widest.T) @ widest,
        noise - (noise @ anywhere.T) @ anywhere,
    )
'''
BROKEN_RUN = "w16b.experiment(natural_noise=broken_natural_noise, texts=6)"


if __name__ == "__main__":
    core.command("W16b", experiment, summary, draw)
