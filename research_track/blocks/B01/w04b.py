"""W04, second exercise: is the country missing from the wine state, or something else?

We copy a country from the wine sentence into a prompt about another country's capital. Before the
copy, we add a step: the average way from the wine sentence to the prompt, taken from countries
that know nothing about this one.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor
from torch.testing import assert_close

from . import decoders, w04
from . import gpt2_core as core

DEPTH = 2 / 3  # we copy after this share of the blocks: 8 of 12, as in W04
EXAMPLES = {"Germany": "Berlin", "Japan": "Tokyo", "Egypt": "Cairo"}  # chosen in advance
FRAME = "The capital of {example} is {capital}. The capital of {{}} is"
WINE = w04.SHAM
QUESTION = "We all ate well last night. The capital of {} is"
TEXAS = "The wine from Texas is good. The wine from {} is"
SINGLE = 2, 3, 4, 5  # one other country: the one that many places further down the list

RAW, RANDOM, SHARED = "the wine state alone", "+ a random step", "+ the shared step"
REAL = "the state from the prompt itself"
HALF = "+ half of the shared step"
ONE = "+ the step of one other country"
TO_QUESTION = "+ a step to: We all ate ... The capital of"
TO_TEXAS = "+ a step to: The wine from Texas ... from"
FOR_ALL = "+ one and the same step for all countries"
SAME, ANEW = "+ the shared step from above", "+ a shared step for these numbers"

Corrected = Callable[[Tensor, Tensor, Tensor], tuple[Tensor, Tensor]]


def corrected(wine: Tensor, prompt: Tensor, noise: Tensor) -> tuple[Tensor, Tensor]:
    """Add two steps to each country's wine state, and return both results. The first is the shared
    step: the average way from `wine` to `prompt`, over all countries that you may use for this
    one. The second is its control, a step in the direction of `noise` that differs from the first
    in nothing else. All tensors are [country, 768], with the countries in one order.
    """
    steps = prompt - wine
    # A country's own step would carry its own prompt state along, so leave it out.
    shared = (steps.sum(dim=0) - steps) / (len(steps) - 1)
    length = shared.norm(dim=1, keepdim=True)
    random = length * noise / noise.norm(dim=1, keepdim=True)
    return wine + shared, wine + random


# One model, one example, and the countries it can answer


class Study:
    """The prompt with each country whose capital the model knows, stopped after some blocks."""

    def __init__(self, name: str, example: str = "Germany", count: int | None = None) -> None:
        self.model = decoders.load(name)
        self.blocks = self.model.at_depth(DEPTH)
        self.example = EXAMPLES[example]
        frame = FRAME.format(example=example, capital=self.example)
        rows = [
            row[:2]
            for row in w04.table()[:count]
            if example not in row and all(self.model.is_single(f" {word}") for word in row[:2])
        ]
        self.tried = len(rows)
        states = self.read(frame, [row[0] for row in rows])
        capitals = torch.tensor([self.model.token(f" {row[1]}") for row in rows])
        known = self.finish(states).argmax(-1) == capitals
        self.countries = [row[0] for row, good in zip(rows, known.tolist(), strict=True) if good]
        self.states, self.capitals = states[known], capitals[known]
        self.place = self.place_in(frame)

    def place_in(self, frame: str) -> int:
        """Where the country stands. The start token is word 0."""
        return 1 + len(self.model.ids(frame.split(" {}")[0]))

    def read(self, frame: str, countries: Sequence[str]) -> Tensor:
        """The states of all words after our blocks, `[country, word, width]`."""
        resid = self.model.embed(self.model.encode([frame.format(one) for one in countries]))
        for index in range(self.blocks):
            resid = self.model.run_block(index, resid)
        return resid

    def donors(self, frame: str) -> Tensor:
        """The state of the country's name in another sentence, `[country, width]`."""
        place = self.place_in(frame)
        if place != self.place:
            raise ValueError(f"The country is word {place} here, and {self.place} in the prompt.")
        return self.read(frame, self.countries)[:, place]

    def finish(self, states: Tensor) -> Tensor:
        return self.model.lens(self.model.run_from(self.blocks, states)[:, -1])

    def outcome(self, donors: Tensor, further: int = 1) -> dict:
        """Copy each country into the prompt of the one before it. Whose capital comes out?

        With `further=0`, each country goes into its own prompt.
        """
        edited = self.states.clone()
        edited[:, self.place] = donors.roll(-further, 0)
        best = self.finish(edited).argmax(-1)
        copied = best == self.capitals.roll(-further)
        old = (best == self.capitals) & ~copied
        example = best == self.model.token(f" {self.example}")
        return {
            "copied": int(copied.sum()),
            "old": int(old.sum()),
            "example": int(example.sum()),
            "countries": len(best),
        }

    def ranks(self, donors: Tensor) -> dict:
        """The same copies. How far down GPT-2's list is the right capital, and how far a third
        country's? Half of the prompts have it at this place or higher. Place 1 is the best word.
        """
        edited, count = self.states.clone(), len(self.capitals)
        edited[:, self.place] = donors.roll(-1, 0)
        scores = self.finish(edited)
        capitals = scores[:, self.capitals]  # [prompt, capital]
        places = 1 + torch.stack([(scores > one[:, None]).sum(1) for one in capitals.T], dim=1)
        own = torch.eye(count, dtype=torch.bool)
        right = own.roll(1, dims=1)  # the next country's capital
        return {
            "right": int(places[right].median()),
            "third country": int(places[~own & ~right].median()),
            "words": scores.shape[1],
        }


def without_itself(steps: Tensor) -> Tensor:
    """For each country, the average step of all the others."""
    return (steps.sum(0) - steps) / (len(steps) - 1)


def as_long_as(steps: Tensor, others: Tensor) -> Tensor:
    return steps * others.norm(dim=1, keepdim=True) / steps.norm(dim=1, keepdim=True)


def random_like(states: Tensor, seed: int) -> Tensor:
    return torch.randn(states.shape, generator=torch.Generator().manual_seed(seed))


# The experiment


def main_rows(study: Study, corrected: Corrected) -> dict:
    """The wine state, with your two steps, and the state that W04's twin copies."""
    wine, prompt = study.donors(WINE), study.states[:, study.place]
    shared, random = corrected(wine, prompt, random_like(wine, seed=0))
    donors = {RAW: wine, RANDOM: random, SHARED: shared, REAL: prompt}
    return {name: study.outcome(one) for name, one in donors.items()}


def other_steps(study: Study, corrected: Corrected) -> dict:
    """Shorter, elsewhere, or from a single country."""
    wine, prompt = study.donors(WINE), study.states[:, study.place]
    shared = corrected(wine, prompt, random_like(wine, seed=0))[0] - wine
    question = without_itself(study.donors(QUESTION) - wine)
    texas = without_itself(study.donors(TEXAS) - wine)
    singles = [study.outcome(wine + (prompt - wine).roll(-one, 0)) for one in SINGLE]
    return {
        HALF: study.outcome(wine + shared / 2),
        ONE: singles,
        TO_QUESTION: study.outcome(wine + as_long_as(question, shared)),
        TO_TEXAS: study.outcome(wine + as_long_as(texas, shared)),
        "length of the state": prompt.norm(dim=1).mean().item(),
        "length of the shared step": shared.norm(dim=1).mean().item(),
    }


def without_a_country(study: Study, corrected: Corrected) -> dict:
    """Random numbers instead of the wine states. They hold no country, so nothing should work."""
    wine, prompt = study.donors(WINE), study.states[:, study.place]
    noise = random_like(wine, seed=0)
    fake = as_long_as(random_like(wine, seed=1), wine)
    return {
        SAME: study.outcome(fake + corrected(wine, prompt, noise)[0] - wine),
        ANEW: study.outcome(corrected(fake, prompt, noise)[0]),
    }


def one_model(
    name: str,
    corrected: Corrected = corrected,
    examples: Sequence[str] = tuple(EXAMPLES),
    count: int | None = None,
) -> dict:
    result = {"examples": {}}
    for example in examples:
        study = Study(name, example, count)
        result["examples"][example] = {
            "says": study.example,
            "tried": study.tried,
            **main_rows(study, corrected),
        }
        if example == examples[0]:
            result |= {"blocks": study.blocks, "of": study.model.layers}
            result["other steps"] = other_steps(study, corrected)
            result["places"] = study.ranks(study.donors(WINE))
            result["random numbers"] = without_a_country(study, corrected)
    return result


@torch.no_grad()
def experiment(corrected: Corrected = corrected, count: int | None = None) -> dict:
    """Copy each country from the wine sentence, with and without a step, in GPT-2."""
    return one_model("GPT-2", corrected, count=count) | {FOR_ALL: one_step_for_all(count)}


def one_step_for_all(count: int | None = None) -> dict:
    """Each country's shared step leaves out another country, so these steps differ a little, and
    the difference could name the country. The average with nobody left out can't do that.
    """
    study = Study("GPT-2", count=count)
    wine = study.donors(WINE)
    return study.outcome(wine + (study.states[:, study.place] - wine).mean(0))


# What we print and draw


def of(row: dict, kind: str = "copied") -> str:
    return f"{row[kind]} of {row['countries']}"


def bounds(row: dict, kind: str = "copied") -> str:
    low, high = core.wilson(row[kind], row["countries"])
    return f"[{100 * abs(low):.0f}%, {100 * high:.0f}%]"


def spread(rows: Sequence[dict]) -> str:
    """The lowest and the highest count of several runs."""
    counts = [row["copied"] for row in rows]
    low, high = min(counts), max(counts)
    return f"{low}" if low == high else f"{low} to {high}"


def line(name: str, row: dict) -> str:
    return f"    {name:<48}{of(row):>10} {bounds(row):<14}{row['old']:>6}{row['example']:>10}"


def summary(result: dict) -> str:
    """Every number that the guide quotes."""
    heads = f"    {'copied into the prompt of another country':<48}{'its capital':>11}"
    lines = [f"after {result['blocks']} of {result['of']} blocks"]
    for example, rows in result["examples"].items():
        lines += [
            "",
            (
                f"  {FRAME.format(example=example, capital=rows['says']).format('...')} "
                f"({rows[RAW]['countries']} of {rows['tried']} countries)"
            ),
            f"{heads}{'':<14}{'old':>5}{rows['says']:>10}",
            *(line(name, rows[name]) for name in (RAW, RANDOM, SHARED, REAL)),
        ]
    steps = result["other steps"]
    lines += ["", f"  other steps, with {next(iter(result['examples']))} as the example"]
    lines += [line(name, steps[name]) for name in (HALF, TO_QUESTION, TO_TEXAS)]
    lines += [line(FOR_ALL, result[FOR_ALL])] if FOR_ALL in result else []  # only in GPT-2
    places = result["places"]
    lines += [
        (
            f"    {ONE}, {len(steps[ONE])} choices: {spread(steps[ONE])} of "
            f"{steps[ONE][0]['countries']}"
        ),
        (
            f"    (a state has length {steps['length of the state']:.0f}, the shared step "
            f"{steps['length of the shared step']:.0f})"
        ),
        "",
        f"  {RAW}, again: where is the right capital among all {places['words']:,} words?",
        (
            f"    in half of the prompts among the best {places['right']}. A third country's "
            f"capital: among the best {places['third country']}"
        ),
        "",
        "  random numbers instead of the wine states",
        *(line(name, row) for name, row in result["random numbers"].items()),
    ]
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """What GPT-2 says after each copy, as one bar for all countries."""
    example, rows = next(iter(result["examples"].items()))
    steps = result["other steps"]
    single = {
        key: sum(one[key] for one in steps[ONE]) / len(steps[ONE])
        for key in ("copied", "old", "example", "countries")
    }
    bars = [(name, rows[name]) for name in (RAW, RANDOM, SHARED)]
    bars += [(ONE, single)]
    bars += [(TO_QUESTION, steps[TO_QUESTION]), (TO_TEXAS, steps[TO_TEXAS])]
    places = [0, 1, 2, 3.6, 4.6, 5.6]
    figure, axis = plt.subplots(figsize=(8.4, 4.1), layout="constrained")
    for place, (_, row) in zip(places, bars, strict=True):
        shares = [100 * row[kind] / row["countries"] for kind in ("copied", "example")]
        shares.append(100 - sum(shares))
        start = 0.0
        for share, color in zip(shares, (core.BLUE, core.ORANGE, core.GRID), strict=True):
            axis.barh(place, share, left=start, color=color, height=0.72)
            if share >= 6:
                axis.text(
                    start + share / 2,
                    place,
                    f"{share:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=9.5,
                    fontweight="bold",
                    color="white" if color == core.BLUE else core.INK,
                )
            start += share
    axis.set_yticks(places, [name for name, _ in bars])
    axis.invert_yaxis()
    axis.set_xlim(0, 100)
    axis.set_xticks([])
    for where, side, color, words in (
        (0, "left", core.BLUE, "the copied country's capital"),
        (0.5, "left", core.ORANGE, f"{rows['says']}, the example's capital"),
        (1, "right", core.MUTED, "other"),
    ):
        axis.text(
            where,
            1.02,
            words,
            transform=axis.transAxes,
            ha=side,
            color=color,
            fontweight="bold",
            fontsize=9.5,
        )
    core.style(axis)
    axis.spines["bottom"].set_visible(False)
    axis.tick_params(axis="y", labelcolor=core.INK)
    return core.titled(figure, f"What GPT-2 says after each copy (example: {example})")


# The check


def check(function: Corrected) -> None:
    for countries, width, seed in ((7, 5, 0), (4, 9, 1)):
        check_with(function, countries, width, seed)


def check_with(function: Corrected, countries: int, width: int, seed: int) -> None:
    generator = torch.Generator().manual_seed(seed)
    wine, prompt, noise = (  # one word out of three, with numbers as large as GPT-2's
        (scale * torch.randn(countries, 3, width, generator=generator) + shift)[:, 1]
        for scale, shift in ((8.0, 0.0), (16.0, 5.0), (3.0, 0.0))
    )
    before = [one.clone() for one in (wine, prompt, noise)]
    answer = function(wine, prompt, noise)
    for one, old, name in zip((wine, prompt, noise), before, ("wine", "prompt", "noise")):
        assert_close(one, old, msg=f"Your function changed `{name}` itself.")
    assert isinstance(answer, (tuple, list)) and len(answer) == 2, (
        "Return two tensors: the wine states plus the shared step, and plus the random step."
    )
    assert all(isinstance(one, Tensor) and one.shape == wine.shape for one in answer), (
        f"Both tensors need one row per country, so the shape {list(wine.shape)} here."
    )
    first, second = (one.to(wine.dtype) for one in answer)
    steps = prompt - wine
    shared = without_itself(steps)
    straight = noise / noise.norm(dim=1, keepdim=True)

    def same(one: Tensor, other: Tensor) -> bool:
        return torch.allclose(one, other, atol=1e-4, rtol=1e-4)

    assert not (same(first, shared) or same(second, straight * shared.norm(dim=1, keepdim=True))), (
        "These are the steps alone. Add them to the wine states."
    )
    assert not same(first, prompt), (
        "This is each country's own step, so you get its own prompt state back. That would work "
        "for any wine state, even for random numbers."
    )
    assert not same(first, wine + steps.mean(0)), (
        "Each country is still part of its own average. Then a bit of its own prompt state gets "
        "into the answer."
    )
    assert not same(first, wine - shared), "Your step goes the wrong way."
    assert not same(first, wine + shared * (countries - 1) / countries), (
        "You left a country out of the sum. Divide by the number of countries that are left."
    )
    assert same(first, wine + shared), (
        "The first result isn't right yet. For each country, take the average of `prompt - wine` "
        "over all the other countries, and add it to this country's wine state."
    )
    step = second - wine
    assert not same(step, noise), (
        "The random step has the length of `noise`. Make it as long as the shared step, or the "
        "comparison isn't fair."
    )
    assert not same(step, straight), "The random step has length 1. Make it as long as the other."
    lengths, wanted = step.norm(dim=1), shared.norm(dim=1)
    assert same(lengths, wanted), (
        f"Each random step should be as long as the shared step of the same country. For country "
        f"0 that's {wanted[0]:.2f}, and yours is {lengths[0]:.2f}."
    )
    assert same(step, straight * wanted[:, None]), "The random step should go the way of `noise`."


BROKEN = '''
def broken_corrected(wine, prompt, noise):
    shared = prompt - wine  # the step of the very country that we test
    length = shared.norm(dim=1, keepdim=True)
    random = length * noise / noise.norm(dim=1, keepdim=True)
    return wine + shared, wine + random
'''
BROKEN_RUN = "w04b.experiment(corrected=broken_corrected)"


if __name__ == "__main__":
    core.command("W04b", experiment, summary, draw)
