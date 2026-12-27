"""W43: when the first suspect is cleared, does the network remember who came second?

Two stories lead to the same answer with the same probability, and differ only in who comes
second. We swap what the network holds between them, one place at a time, and see whose runner-up
it names once the first suspect is cleared.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from functools import cache

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor
from torch.testing import assert_close

from . import core
from .suspects import (
    FIRST,
    MIDDLE,
    PAGE,
    SECOND,
    SUSPECTS,
    WORDS,
    Reader,
    bayes,
    close_cases,
    sight,
    train_reader,
)
from .suspects import draw as draw_stories

VOTES = (3, 2, 1)  # witnesses for the leader, the runner-up and the third suspect
PLACES = {"nothing": [], "the note": MIDDLE, "the page": PAGE, "both": PAGE + MIDDLE}
# How often the witnesses vanished after the first answer, in training
VANISHED = (0, 0.01, 0.03, 0.1, 0.3, 0.5)


def make_twin(story: Tensor, leader: Tensor) -> Tensor:
    """Exchange the two suspects who aren't leading, wherever a witness names one of them.

    `story` is [story, position]. There, 0, 1 and 2 mean "saw Anna", "saw Ben" and "saw Clara",
    and higher numbers mean other things. `leader` is [story] and holds 0, 1 or 2. Return a new
    story in which everything else is as it was.
    """
    rival = (story < 3) & (story != leader[:, None])
    return torch.where(rival, 3 - leader[:, None] - story, story)


def swap(own: Sequence[Tensor], twin: Sequence[Tensor], positions: Sequence[int]) -> list[Tensor]:
    """What the network would hold if it had read the twin story at these positions.

    `own` and `twin` have one tensor [story, position, width] per block. Return the same for the
    mixture, and leave both inputs as they are.
    """
    mixture = []
    for mine, theirs in zip(own, twin, strict=True):
        layer = mine.clone()
        layer[:, positions] = theirs[:, positions]
        mixture.append(layer)
    return mixture


def other_order(story: Tensor, seed: int = 0) -> Tensor:
    """The same eight witnesses in another order: same leader, same runner-up, same chances."""
    order = torch.rand(len(story), len(PAGE), generator=torch.Generator().manual_seed(seed))
    shuffled = story.clone()
    shuffled[:, PAGE] = story[:, PAGE].gather(1, order.argsort(1))
    return shuffled


@torch.no_grad()
def study(network: Reader, make_twin: Callable, swap: Callable, votes=VOTES) -> dict:
    """Test a network with the witnesses in sight: swap one place at a time, then hide it."""
    allowed = sight(page_stays=True)
    cases = close_cases(1000, votes, torch.Generator().manual_seed(43))
    story, leader, second, third = (cases[k] for k in ("story", "leader", "second", "third"))
    (scores, own), (twin_scores, twin), (_, partner) = (
        network.run(x, allowed) for x in (story, make_twin(story, leader), other_order(story))
    )

    def names(scores: Tensor, suspect: Tensor) -> float:
        return (scores[:, SECOND].argmax(-1) == suspect).float().mean().item()

    def listed(scores: Tensor) -> Tensor:
        return scores[:, FIRST].softmax(-1)

    def without(places: Sequence[int]) -> float:
        blind = allowed.clone()
        blind[max(places) + 1 if places == MIDDLE else FIRST + 1 :, places] = False
        return names(network.run(story, blind)[0], second)

    def after_swap(donor: list[Tensor], suspect: Tensor) -> dict[str, float]:
        """How often it names this suspect once each place holds what the donor held there."""
        return {
            name: names(
                network.run(story, allowed, swap(own, donor, places), PAGE + MIDDLE)[0], suspect
            )
            for name, places in PLACES.items()
        }

    return {
        "probability of the leader": [
            listed(x).gather(1, leader[:, None]).mean().item() for x in (scores, twin_scores)
        ],
        "runner-up is second on its list": (listed(scores).argsort(1)[:, 1] == second)
        .float()
        .mean()
        .item(),
        "names the runner-up": names(scores, second),
        "follows the twin": after_swap(twin, third),
        "keeps its answer, same runner-up": after_swap(partner, second),
        "right without": {"the page": without(PAGE), "the note": without(MIDDLE)},
    }


@cache
def trained_reader(vanished: float, seed: int = 0) -> Reader:
    return train_reader(1 - vanished, seed=seed)


def mean_of(rows: list):
    """Average the same nested numbers over several networks."""
    if isinstance(rows[0], dict):
        return {key: mean_of([row[key] for row in rows]) for key in rows[0]}
    return torch.tensor(rows, dtype=torch.float64).mean(0).tolist()


def experiment(
    make_twin: Callable = make_twin,
    swap: Callable = swap,
    seeds: Iterable[int] = range(5),
    vanished: Iterable[float] = VANISHED,
) -> dict:
    """The same swaps, on the same stories, in networks that were trained differently."""
    seeds, vanished = list(seeds), list(vanished)
    runs = {
        share: [study(trained_reader(share, seed), make_twin, swap) for seed in seeds]
        for share in vanished
    }
    return {
        "seeds": seeds,
        "networks": {share: mean_of(rows) for share, rows in runs.items()},
        "each seed": {
            share: {
                "follows the note": [row["follows the twin"]["the note"] for row in rows],
                "follows the page": [row["follows the twin"]["the page"] for row in rows],
                "right without the page": [row["right without"]["the page"] for row in rows],
                "right without the note": [row["right without"]["the note"] for row in rows],
            }
            for share, rows in runs.items()
        },
        "right on random stories": on_random_stories(vanished, seeds),
        "example": example(trained_reader(vanished[0], seeds[0]), make_twin),
    }


@torch.no_grad()
def on_random_stories(vanished: list[float], seeds: list[int]) -> dict:
    """How often each answer names the culprit, beside the best that any reader could do."""
    story, guilty = draw_stories(20_000, torch.Generator().manual_seed(5))

    def right(first: Tensor, second: Tensor) -> list[float]:
        return [(x.argmax(-1) == guilty).float().mean().item() for x in (first, second)]

    rows = {"best possible": right(*bayes(story))}
    for share in vanished:
        scores = [trained_reader(share, seed).run(story, sight(True))[0] for seed in seeds]
        rows[share] = mean_of([right(x[:, FIRST], x[:, SECOND]) for x in scores])
    return rows


@torch.no_grad()
def example(network: Reader, make_twin: Callable) -> dict:
    """One story, its twin, and the two answers to each."""
    cases = close_cases(1, VOTES, torch.Generator().manual_seed(8))
    twin = make_twin(cases["story"], cases["leader"])
    rows = {}
    for name, story in (("story", cases["story"]), ("twin", twin)):
        scores = network.run(story, sight(True))[0][0].softmax(-1)
        rows[name] = {
            "words": [WORDS[token] for token in story[0].tolist()[1:]],
            "first answer": dict(zip(SUSPECTS, scores[FIRST].tolist(), strict=True)),
            "second answer": dict(zip(SUSPECTS, scores[SECOND].tolist(), strict=True)),
        }
    return rows


def table(result: dict, rows: dict[str, Callable[[dict], float]]) -> list[str]:
    """One column per kind of training, one row per question to the network."""
    networks = result["networks"]
    lines = [
        "Trained with the witnesses vanishing in this share of the stories, tested with them there",
        f"{'':<51}" + "".join(f"{core.percent(float(share)):>6}" for share in networks),
    ]
    for name, value in rows.items():
        cells = "".join(f"{100 * value(network):>5.0f}%" for network in networks.values())
        lines.append(f"{name:<51}{cells}")
    return lines


def summary(result: dict) -> str:
    """One story and its twin, then whose runner-up each network names after a swap."""
    lines = []
    for name, row in result["example"].items():
        chances = [
            ", ".join(f"{who} {core.percent(p)}" for who, p in row[answer].items())
            for answer in ("first answer", "second answer")
        ]
        lines += [f"The {name}:", "  " + " · ".join(row["words"][:8]), f"  who? {chances[0]}"]
        lines += [f"  ... · {row['words'][11]} · who? {chances[1]}", ""]
    rows = {
        "names its own runner-up": lambda x: x["names the runner-up"],
        "names the twin's, given the twin's note": lambda x: x["follows the twin"]["the note"],
        "names the twin's, given the twin's page": lambda x: x["follows the twin"]["the page"],
    }
    return "\n".join(lines + table(result, rows))


def details(result: dict) -> str:
    """The list, the control swaps, and what is left when one of the two places is hidden."""
    rows = {
        "the runner-up is second on its list": lambda x: x["runner-up is second on its list"],
        "given both from the twin, names the twin's": lambda x: x["follows the twin"]["both"],
    }
    for place in ("the note", "the page"):
        rows[f"{place} of a story with the same runner-up: kept"] = lambda x, place=place: x[
            "keeps its answer, same runner-up"
        ][place]
    for place in ("the page", "the note"):
        rows[f"names its own runner-up without {place}"] = lambda x, place=place: x[
            "right without"
        ][place]
    lines = table(result, rows)
    lines += ["", "Right on random stories: first answer, second answer"]
    for share, (first, second) in result["right on random stories"].items():
        name = share if share == "best possible" else f"trained with {core.percent(float(share))}"
        lines.append(f"  {name:<22}{core.percent(first):>6}{core.percent(second):>6}")
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """The list is always there. What the network does with it changes completely."""
    figure, axis = plt.subplots(figsize=(8.2, 4), layout="constrained")
    seeds = list(result["each seed"].values())
    places = range(len(seeds))
    listed = [network["runner-up is second on its list"] for network in result["networks"].values()]
    lines = {"has the runner-up second on its list": (core.MUTED, [[share] for share in listed])}
    for name, color, key in (
        ("still right with the witnesses hidden", core.BLUE, "right without the page"),
        ("follows its note with the witnesses in sight", core.ORANGE, "follows the note"),
    ):
        lines[name] = color, [seed[key] for seed in seeds]
    for name, (color, shares) in lines.items():
        wide = {"linewidth": 5, "alpha": 0.35} if color == core.MUTED else {"linewidth": 2.4}
        axis.plot(places, [sum(row) / len(row) for row in shares], color=color, label=name, **wide)
        for x, row in zip(places, shares, strict=True):
            if color != core.MUTED:
                axis.plot([x] * len(row), row, "o", color=color, alpha=0.35, markersize=6)
    if len(seeds) == len(VANISHED):
        for (name, (color, _)), (x, y) in zip(
            lines.items(), ((0, 1.045), (2.06, 0.86), (3.1, 0.6)), strict=True
        ):
            text = name.replace("with the witnesses", "with the\nwitnesses") if x else name
            axis.text(x, y, text, color=color, fontsize=10)
    else:
        axis.legend(frameon=False, loc="lower right", fontsize=10, labelcolor="linecolor")
    core.style(axis)
    axis.set_xticks(places, [core.percent(float(share)) for share in result["networks"]])
    axis.set_ylim(-0.04, 1.12)
    axis.set_yticks([0, 0.5, 1], ["0%", "50%", "100%"])
    axis.set_xlabel("Training stories in which the witnesses vanished", color=core.MUTED)
    return core.titled(figure, "Everyone has the list. Who uses it?")


# The checks


def check(function: Callable) -> None:
    name = function.__name__.removeprefix("broken_")
    {"make_twin": check_make_twin, "swap": check_swap}[name](function)


def check_make_twin(function: Callable) -> None:
    story = torch.tensor([[8, 0, 1, 1, 0, 2, 6, 0, 7, 3], [8, 2, 2, 1, 0, 0, 2, 6, 7, 5]])
    kept, leader = story.clone(), torch.tensor([0, 2])
    twin = function(story, leader)
    assert torch.equal(story, kept), "Your twin changed the story itself. Return a new one."
    assert twin.shape == story.shape, "A twin has as many positions as its story."
    other = story >= 3
    assert torch.equal(twin[other], story[other]), "Only change what the witnesses saw."
    led = story == leader[:, None]
    assert torch.equal(twin[led], story[led]), "The witnesses who saw the leader stay as they are."
    expected = torch.tensor([[8, 0, 2, 2, 0, 1, 6, 0, 7, 3], [8, 2, 2, 0, 1, 1, 2, 6, 7, 5]])
    assert torch.equal(twin, expected), "Exchange the other two suspects, in both directions."


def check_swap(function: Callable) -> None:
    own = [torch.zeros(2, 5, 3) + layer for layer in range(2)]
    twin = [layer + 10 for layer in own]
    kept = [layer.clone() for layer in own]
    mixture = function(own, twin, [1, 3])
    assert len(mixture) == 2, "Return one tensor per block."
    assert all(torch.equal(a, b) for a, b in zip(own, kept, strict=True)), (
        "Your swap changed `own`. Copy each tensor before you write into it."
    )
    for block, (new, mine, theirs) in enumerate(zip(mixture, own, twin, strict=True)):
        where = f"in block {block}"
        assert new.shape == mine.shape, f"Keep every position {where}."
        assert_close(
            new[:, [1, 3]], theirs[:, [1, 3]], msg=f"Take these positions from the twin {where}."
        )
        assert_close(
            new[:, [0, 2, 4]], mine[:, [0, 2, 4]], msg=f"Keep the other positions {where}."
        )
    assert all(torch.equal(a, b) for a, b in zip(function(own, twin, []), own, strict=True)), (
        "With no positions to swap, nothing should change."
    )


BROKEN = '''
def broken_swap(own, twin, positions):
    """Start one position too early."""
    positions = [positions[0] - 1, *positions] if positions else positions
    return swap(own, twin, positions)
'''
BROKEN_RUN = '''
broken = w43.experiment(swap=broken_swap, seeds=[0], vanished=[0])
broken["networks"][0]["follows the twin"]
'''.strip()
QUICK = "seeds=[0], vanished=[0, 0.5]"


def the_mistake() -> dict:
    names = dict(globals())
    exec(BROKEN, names)  # noqa: S102
    result = experiment(swap=names["broken_swap"], vanished=[0])
    return {"follows the note, each seed": result["each seed"][0]["follows the note"]}


if __name__ == "__main__":
    also = {"break it": the_mistake}
    core.command("W43", experiment, summary, details, draw, also=also)
