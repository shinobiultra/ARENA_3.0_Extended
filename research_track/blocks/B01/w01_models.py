"""W01 in three models: where does the hour move to the last word, and who still asks for it?

This run takes minutes, so it isn't in the notebook. It repeats the swaps of W01 in the second half
of GPT-2, SmolLM2 and Qwen2.5, tries them in other prompts, and asks Qwen2.5 both questions of W01b.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor

from . import decoders, w01, w01b
from . import gpt2_core as core

MODELS = tuple(decoders.MODELS)
READ = 0, 1 / 2, 5 / 6, 11 / 12  # where the reader reads: before blocks 0, 6, 10 and 11 of GPT-2
WORD, LAST, BETWEEN = "the hour's word", "the last word", "the words in between"


class Prompt(NamedTuple):
    """A sentence with a gap, and the right next word for everything that can fill it."""

    text: str
    answers: dict[str, str]


COPY = [
    "apple",
    "house",
    "river",
    "music",
    "doctor",
    "garden",
    "winter",
    "money",
    "paper",
    "train",
    "window",
    "horse",
]
PROMPTS = {
    "a clock alone": Prompt(
        "The clock shows {}. Yes, the clock shows", {hour: hour for hour in w01.HOURS}
    ),
    "a word in a list": Prompt("word: {}\nword:", {word: word for word in COPY}),
    "capitals": Prompt(
        "The capital of Germany is Berlin. The capital of {} is",
        {
            "France": "Paris",
            "Italy": "Rome",
            "Spain": "Madrid",
            "England": "London",
            "Japan": "Tokyo",
            "Russia": "Moscow",
            "China": "Beijing",
            "Egypt": "Cairo",
            "Greece": "Athens",
            "Austria": "Vienna",
            "Ireland": "Dublin",
            "Poland": "Warsaw",
        },
    ),
    "languages": Prompt(
        "People in Germany speak German. People in {} speak",
        {
            "France": "French",
            "Italy": "Italian",
            "Spain": "Spanish",
            "England": "English",
            "Japan": "Japanese",
            "Russia": "Russian",
            "China": "Chinese",
            "Greece": "Greek",
            "Poland": "Polish",
            "Sweden": "Swedish",
            "Portugal": "Portuguese",
            "Turkey": "Turkish",
        },
    ),
}


def crossing(word: Tensor, last: Tensor) -> float:
    """The row where the last word's curve overtakes the first word's, between two rows."""
    ahead = (last - word).tolist()
    for row in range(len(ahead) - 1, 0, -1):
        if ahead[row] > 0 >= ahead[row - 1]:
            return row - 1 + ahead[row - 1] / (ahead[row - 1] - ahead[row])
    return float("nan")


def crossing_depth(word: Tensor, last: Tensor, groups: Tensor, first: int, layers: int) -> dict:
    """Where two curves `[block, item]` cross, as a share of the depth. The first row belongs to
    block `first`. For the interval, items of one group stay together in every draw."""

    def depth(word: Tensor, last: Tensor) -> float:
        return (first + crossing(word.mean(1), last.mean(1))) / layers

    found = depth(word, last)
    names = groups.unique()
    generator = torch.Generator().manual_seed(0)
    draws = []
    for _ in range(1000):
        picks = names[torch.randint(len(names), (len(names),), generator=generator)]
        chosen = torch.cat([(groups == one).nonzero()[:, 0] for one in picks])
        draws.append(depth(word[:, chosen], last[:, chosen]))
    interval = torch.tensor(draws).nanquantile(torch.tensor([0.025, 0.975])).tolist()
    return {"depth": found, "interval": interval}


def swapped_scores(
    model: decoders.Decoder, states: Tensor, donors: Tensor, block: int, places: Sequence[int]
) -> Tensor:
    """The scores for the next word after some words' states were swapped just before a block."""
    edited = states[:, block].clone()
    edited[:, places] = donors[:, block][:, places]
    return model.lens(model.run_from(block, edited)[:, -1])


# The clock and the other frames


def one_frame(model: decoders.Decoder, found: dict, blocks: Sequence[int]) -> dict:
    """The swaps of the hour, for the sentences that we count. `found` is from `with_questions`."""
    right, place = found["right"], found["place"]
    asked, twin = (found["states"][kind][right] for kind in (w01b.ASKED, "twin"))
    end = asked.shape[2] - 1

    def lead(one: Tensor) -> Tensor:
        return w01.lead(one, found["old"][right], found["new"][right])

    clean, typed = (lead(found["scores"][kind][right]) for kind in (w01b.ASKED, "twin"))
    places = {WORD: [place], LAST: [end], BETWEEN: list(range(place + 1, end))}
    shares = {name: [] for name in places}
    for block in blocks:
        for name, where in places.items():
            swapped = swapped_scores(model, asked, twin, block, where)
            shares[name].append((clean - lead(swapped)) / (clean - typed))
    return {
        "hours": found["hour"][right],
        "of": len(right),
        "states": asked[:, :, place],  # at the hour, for the reader
        **{name: torch.stack(rows) for name, rows in shares.items()},
    }


def reader(model: decoders.Decoder, frames: Sequence[dict]) -> dict:
    """The phrase reader of W01: how often does the nearest phrase hold the right hour?"""
    found = [(one.format(word), word) for words, some in w01.BANK for word in words for one in some]
    found += [(phrase, "") for phrase in w01.UNRELATED]
    lengths = [len(model.ids(phrase)) for phrase, _ in found]
    bank = torch.empty(len(found), model.layers + 1, model.width)
    for length in set(lengths):
        rows = [row for row, one in enumerate(lengths) if one == length]
        bank[rows] = model.states(model.encode([found[row][0] for row in rows]))[:, :, -1]
    states, hours = (torch.cat([one[key] for one in frames]) for key in ("states", "hours"))
    counts = {}
    for share in READ:
        block = model.at_depth(share)
        nearest = w01.similarity(states[:, block], bank[:, block]).argmax(-1).tolist()
        named = [found[row][1] for row in nearest]
        counts[str(block)] = sum(
            one == w01.HOURS[hour] for one, hour in zip(named, hours.tolist(), strict=True)
        )
    return counts


# Other prompts


def other_prompt(model: decoders.Decoder, prompt: Prompt, blocks: Sequence[int]) -> dict:
    """The same swap in another prompt. Every item that the model gets right meets three others."""
    items = {
        item: answer
        for item, answer in prompt.answers.items()
        if model.is_single(f" {item}") and model.is_single(f" {answer}")
    }
    tokens = model.encode([prompt.text.format(item) for item in items])
    states = model.states(tokens)
    answers = torch.tensor([model.token(f" {answer}") for answer in items.values()])
    right = (model.lens(states[:, -1, -1]).argmax(-1) == answers).nonzero()[:, 0]
    result = {"right": len(right), "of": len(prompt.answers)}
    if len(right) < 6:
        return result
    own = right.repeat(3)
    other = torch.cat([right.roll(-shift) for shift in (1, 2, 3)])
    place = int((tokens != tokens[0]).any(0).nonzero()[0])

    def lead(one: Tensor) -> Tensor:
        return w01.lead(one, answers[own], answers[other])

    clean, typed = (lead(model.lens(states[rows, -1, -1])) for rows in (own, other))
    curves = []
    for where in (place, tokens.shape[1] - 1):
        curves.append(
            torch.stack(
                [
                    clean - lead(swapped_scores(model, states[own], states[other], block, [where]))
                    for block in blocks
                ]
            )
        )
    word, last = (curve / (clean - typed) for curve in curves)
    return result | crossing_depth(word, last, own, blocks[0], model.layers)


# The experiment


def one_model(name: str) -> dict:
    model = decoders.load(name)
    blocks = list(range(model.layers // 2, model.layers))
    found = {key: w01b.with_questions(model, frame, w01.PAIRS) for key, frame in w01.FRAMES.items()}
    frames = {key: one_frame(model, one, blocks) for key, one in found.items()}
    word, last, between = (
        torch.cat([one[kind] for one in frames.values()], dim=1) for kind in (WORD, LAST, BETWEEN)
    )
    hours = torch.cat([one["hours"] for one in frames.values()])
    result = {
        "of blocks": model.layers,
        "blocks": blocks,
        "sentences": len(hours),
        "of": sum(one["of"] for one in frames.values()),
        "the hour moves": crossing_depth(word, last, hours, blocks[0], model.layers),
        "curves": {
            kind: rows.mean(1).tolist()
            for kind, rows in ((WORD, word), (LAST, last), (BETWEEN, between))
        },
        "the reader names the hour": reader(model, list(frames.values())),
        "other prompts": {
            key: other_prompt(model, prompt, blocks) for key, prompt in PROMPTS.items()
        },
    }
    if name not in w01b.MODELS:  # the short run has the others
        late = [model.at_depth(share) for share in w01b.DEPTHS]
        both = {key: w01b.one_frame(model, one, late, w01b.how_far) for key, one in found.items()}
        result["two questions"] = w01b.pool(both, late, model.layers)
    return result


@torch.no_grad()
def experiment(models: Sequence[str] = MODELS) -> dict:
    """Swap the hour in the second half of three models."""
    return {name: one_model(name) for name in models}


# What we print and draw


def summary(result: dict) -> str:
    """Every number that the guide quotes."""
    lines = []
    for name, row in result.items():
        moves = row["the hour moves"]
        low, high = map(w01b.percent, moves["interval"])
        reads = ", ".join(
            f"{count} before block {block}"
            for block, count in row["the reader names the hour"].items()
        )
        lines += [
            f"{name}: {row['sentences']} of {row['of']} sentences, {row['of blocks']} blocks",
            (
                f"  the hour moves to the last word at {w01b.percent(moves['depth'])} of the depth "
                f"[{low}, {high}]"
            ),
            f"  that's block {moves['depth'] * row['of blocks']:.1f}",
            f"  most that the words in between carry: {w01b.percent(max(row['curves'][BETWEEN]))}",
            f"  the reader names the hour: {reads}",
        ]
        for key, one in row["other prompts"].items():
            where = "too few right answers"
            if "depth" in one:
                low, high = map(w01b.percent, one["interval"])
                where = f"moves at {w01b.percent(one['depth'])} [{low}, {high}]"
            lines.append(f"  {key} ({one['right']} of {one['of']} right): {where}")
        if "two questions" in row:
            lines += ["  how far the swap moves the scores", *w01b.table(row["two questions"])]
        lines.append("")
    return "\n".join(lines).rstrip()


def draw(result: dict) -> Figure:
    """The hour's word and the last word, against the share of the depth, in every model."""
    figure, axis = plt.subplots(figsize=(8.6, 4.6), layout="constrained")
    looks = dict(zip(result, ((core.INK, "o"), (core.BLUE, "^"), (core.ORANGE, "s"))))
    for name, row in result.items():
        color, marker = looks[name]
        across = [100 * block / row["of blocks"] for block in row["blocks"]]
        for kind, style in ((WORD, "-"), (LAST, "--")):
            axis.plot(
                across,
                [100 * one for one in row["curves"][kind]],
                style,
                marker=marker,
                markersize=5,
                color=color,
                linewidth=1.8,
            )
    for place, (name, (color, _)) in enumerate(looks.items()):
        blocks = result[name]["of blocks"]
        axis.text(
            49, 62 - 9 * place, f"{name}, {blocks} blocks", color=color, fontweight="bold", va="top"
        )
    axis.text(49, 32, "solid: swap the hour", color=core.MUTED, va="top")
    axis.text(49, 25, "dashed: swap the last word", color=core.MUTED, va="top")
    axis.set_xlim(48, 100)
    axis.set_ylim(-6, 112)
    axis.set_yticks(range(0, 101, 25))
    axis.set_xlabel("Blocks that ran before the swap (% of all)", color=core.MUTED)
    axis.set_ylabel("% of the way from the old hour to the new one", color=core.MUTED)
    core.style(axis, grid="y")
    return core.titled(figure, "Where does the swap still move the answer?")


if __name__ == "__main__":
    core.command("W01_models", experiment, summary, draw)
