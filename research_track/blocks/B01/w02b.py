"""W02, second exercise: is training B less selective, or was it just trained harder?

We repeat both trainings of W02 with four step sizes each. Then we compare A and B where they
have removed equally much of the hint from the question they were trained on.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from typing import NamedTuple

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor, nn

from . import decoders, w02, w03b
from . import gpt2_core as core

DEPTH = 3 / 4  # block 9 of 12, as in W02
SIZES = 1 / 4, 1 / 2, 1, 2  # times the step sizes of W02
TYPICAL = 4.73  # the typical size of a number in GPT-2's states before block 9
TRAINED = "trained question, new things"
ELSEWHERE = "animals", "cities", "names in a story"  # 4 sentences each
ORDINARY = "loss on ordinary text"
COLORS = "colors, other sentences"  # 4 more, about the hints that we train on

Runs = dict[str, Tensor]  # "loss" and "trained" are [run], "elsewhere" is [run, sentence]
Match = Callable[[Runs, Runs], Tensor]


def hint_left(answers: Tensor) -> float:
    """How much does the next word give away about the hint, right or wrong? In nats, from 0 to
    log(number of hints).

    `answers` holds log-probabilities, [hint, vocabulary]. For each answer, we take the KL
    divergence KL(answer || mixture), where the mixture is the average of all answers. Then we
    average over the hints. It's 0 if every hint gets the same answer.
    """
    mixture = answers.logsumexp(0) - math.log(len(answers))
    terms = answers.exp() * (answers - mixture)
    # A word with probability 0 adds nothing, but minus infinity would turn the sum into nan.
    return terms.masked_fill(answers.isneginf(), 0).sum(-1).mean().item()


def same_success(a: dict[str, Tensor], b: dict[str, Tensor]) -> Tensor:
    """Compare A with B where both did their job equally well. For each run of B, estimate what A
    would leave in the other sentences, "elsewhere": draw a straight line between A's two runs
    around it. An exact match counts, even with A's best or worst run. Return
    `[run of B, sentence]`, with nan outside A's range. The runs come in no particular order.

    "trained", [run], is what's left of the hint on the trained question. "elsewhere" is
    [run, sentence]. "loss", [run], is the training loss at the end.
    """
    order = a["trained"].argsort()
    success, left = a["trained"][order], a["elsewhere"][order]
    found = torch.full_like(b["elsewhere"], torch.nan)
    for run, wanted in enumerate(b["trained"]):
        if success[0] <= wanted <= success[-1]:
            above = max(1, int((success < wanted).sum()))  # A's first run that leaves as much
            low, high = success[above - 1], success[above]
            part = (wanted - low) / (high - low)
            found[run] = left[above - 1] + part * (left[above] - left[above - 1])
    return found


# A model, cut before the block that training A changes


class Change(NamedTuple):
    """What a training made: another block, or a push that every word's state gets."""

    block: nn.Module | None
    push: Tensor


@contextmanager
def using(model: decoders.Decoder, index: int, block: nn.Module | None) -> Generator[None]:
    """Put another block into the model for a while."""
    usual = model.blocks[index]
    model.blocks[index] = usual if block is None else block
    try:
        yield
    finally:
        model.blocks[index] = usual


class Cut:
    """A model whose first blocks run only once, because no training changes them."""

    def __init__(self, name: str) -> None:
        self.model = decoders.load(name)
        self.block = self.model.at_depth(DEPTH)
        self.nothing = Change(None, torch.zeros(self.model.width))

    def early(self, words: Sequence[str], sentences: Sequence[str]) -> list[Tensor]:
        """For each sentence, the states just before the block: `[word, position, width]`."""
        return [self._early([one.format(word) for word in words]) for one in sentences]

    def _early(self, texts: Sequence[str]) -> Tensor:
        resid = self.model.embed(self.model.encode(texts))
        for index in range(self.block):
            resid = self.model.run_block(index, resid)
        return resid

    def answer(self, resid: Tensor, change: Change) -> Tensor:
        """Log-probabilities of the next word, `[text, vocabulary]`."""
        with using(self.model, self.block, change.block):
            final = self.model.run_from(self.block, resid + change.push)
        return self.model.lens(final[:, -1]).log_softmax(-1)

    def answers(self, sentences: Tensor, change: Change) -> Tensor:
        """The same for many sentences: `[sentence, word, vocabulary]`."""
        return torch.stack([self.answer(resid, change) for resid in sentences])

    def train(self, which: str, times: float, prompts: Prompts, before: Tensor) -> Change:
        """The training of W02: the same loss, prompts, order and number of steps."""
        resid = prompts.training
        change, size = self.nothing, times * w02.STEP_SIZE[which]
        if which == "A":
            block = copy.deepcopy(self.model.blocks[self.block])
            change, weights = Change(block, change.push), list(block.parameters())
        else:
            change = Change(None, torch.zeros(self.model.width))
            weights = [change.push]
            size *= typical_number(resid) / TYPICAL  # other models have larger or smaller states
        for one in weights:
            one.requires_grad_(True)
        optimizer = torch.optim.Adam(weights, lr=size)
        generator = torch.Generator().manual_seed(0)
        with torch.enable_grad():
            for _ in range(w02.STEPS):
                things = torch.randperm(len(resid), generator=generator)[: w02.THINGS_PER_STEP]
                now = self.answer(resid[things].flatten(0, 1), change)
                loss = w02.ignore_hint_loss(now.unflatten(0, (len(things), -1)), before[things])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        for one in weights:
            one.requires_grad_(False)
        return change


def typical_number(resid: Tensor) -> float:
    """The median word's root mean square, without the start token."""
    return resid[:, :, 1:].square().mean(-1).sqrt().median().item()


# The experiment


class Prompts:
    """The training prompts and the test sentences of W02, run up to the cut."""

    def __init__(self, cut: Cut) -> None:
        self.training = torch.stack(cut.early(w02.COLORS, w02.TRAINED_ON))
        self.tests = {name: cut.early(*w02.FAMILIES[name]) for name in (TRAINED, *ELSEWHERE)}
        self.hints = {
            name: torch.tensor([cut.model.token(f" {word}") for word in w02.FAMILIES[name][0]])
            for name in self.tests
        }


def measure(cut: Cut, prompts: Prompts, change: Change) -> dict:
    """What's left of the hint in every test sentence, and how often the hint is the next word."""
    found = {"left": {}, "wins": {}}
    for name, sentences in prompts.tests.items():
        answers = [cut.answer(resid, change) for resid in sentences]
        found["left"][name] = [hint_left(one) for one in answers]
        found["wins"][name] = sum(
            int((one.argmax(-1) == prompts.hints[name]).sum()) for one in answers
        )
    return found


def about(cut: Cut, prompts: Prompts, before: dict) -> dict:
    return {
        "block": cut.block,
        "of blocks": cut.model.layers,
        "typical number": typical_number(prompts.training),
        "before": before,
    }


def one_run(
    cut: Cut, prompts: Prompts, before: dict, original: Tensor, times: float, change: Change
) -> dict:
    """What one training did. Everything that's left is a share of the hint before training."""
    run = measure(cut, prompts, change)
    now, then = run["left"], before["left"]
    return {
        "times": times,
        "loss": w02.ignore_hint_loss(cut.answers(prompts.training, change), original).item(),
        "trained": sum(now[TRAINED]) / sum(then[TRAINED]),
        "elsewhere": [
            one / two for kind in ELSEWHERE for one, two in zip(now[kind], then[kind], strict=True)
        ],
        "wins": run["wins"],
    }


def other_colors(cut: Cut, before: Sequence[float], change: Change) -> list[float]:
    """What a training left in the other sentences about colors, as shares of `before`."""
    sentences = cut.early(*w02.FAMILIES[COLORS])
    left = [hint_left(cut.answer(resid, change)) for resid in sentences]
    return [now / then for now, then in zip(left, before, strict=True)]


def text_loss(cut: Cut, pages: Tensor, change: Change) -> Tensor:
    """What a training costs on ordinary text: the loss for the next word, one number per text.
    `pages` holds token ids, `[text, word]`."""
    resid = cut.model.embed(pages)
    for index in range(cut.block):
        resid = cut.model.run_block(index, resid)
    with using(cut.model, cut.block, change.block):
        final = cut.model.run_from(cut.block, resid + change.push)
    answers = cut.model.lens(final[:, :-1]).log_softmax(-1)
    return -answers.gather(-1, pages[:, 1:, None])[..., 0].mean(1)


def one_model(name: str, sizes: Sequence[float]) -> dict:
    """Train A and B with every step size."""
    cut = Cut(name)
    prompts = Prompts(cut)
    original = cut.answers(prompts.training, cut.nothing)
    before = measure(cut, prompts, cut.nothing)
    result = about(cut, prompts, before) | {COLORS: {}}
    colors = other_colors(cut, [1] * 4, cut.nothing)
    pages = w03b.course_pages(cut.model, 12, 128)  # the texts of W03 in this model's tokens
    usual = text_loss(cut, pages, cut.nothing)
    result[ORDINARY] = {"texts": len(pages), "before": mean(usual)}
    for which in "AB":
        changes = [cut.train(which, times, prompts, original) for times in sizes]
        result[which] = [
            one_run(cut, prompts, before, original, times, change)
            for times, change in zip(sizes, changes, strict=True)
        ]
        result[COLORS][which] = [other_colors(cut, colors, change) for change in changes]
        # With the step size of W02, or the nearest one that we have.
        old = min(range(len(sizes)), key=lambda run: abs(sizes[run] - 1))
        loss = text_loss(cut, pages, changes[old])
        result[ORDINARY][which] = {
            "times": sizes[old],
            "loss": mean(loss),
            "interval": core.interval(loss - usual),
            "texts that get worse": int((loss > usual).sum()),
        }
    return result


def tensors(rows: Sequence[dict]) -> Runs:
    """The runs of one training, as you get them."""
    return {
        name: torch.tensor([row[name] for row in rows]) for name in ("loss", "trained", "elsewhere")
    }


def compare(result: dict, same_success: Match, first: str = "A", second: str = "B") -> list[dict]:
    """For each run of the second training: what does the first one leave at the same success?"""
    a, b = tensors(result[first]), tensors(result[second])
    estimate = torch.as_tensor(same_success(a, b))
    rows = []
    for run, one in enumerate(result[second]):
        row = {"times": one["times"], "trained": one["trained"], second: mean(b["elsewhere"][run])}
        if not estimate[run].isnan().any():
            gap = estimate[run] - b["elsewhere"][run]
            row |= {
                first: mean(estimate[run]),
                "interval": core.interval(gap),
                "sentences where it leaves more": int((gap > 0).sum()),
            }
        rows.append(row)
    return rows


def mean(values: Tensor) -> float:
    return values.mean().item()


def with_comparisons(result: dict, same_success: Match) -> dict:
    """Compare the two trainings, in the other topics and in the other sentences about colors."""
    colors = {
        which: [run | {"elsewhere": left} for run, left in zip(result[which], rows, strict=True)]
        for which, rows in result[COLORS].items()
    }
    return result | {
        "compared": compare(result, same_success),
        "compared, other colors": compare(colors, same_success),
    }


@torch.no_grad()
def experiment(same_success: Match = same_success, sizes: Sequence[float] = SIZES) -> dict:
    """Train A and B with four step sizes each, and compare them at the same success."""
    return {"GPT-2": with_comparisons(one_model("GPT-2", sizes), same_success)}


def compare_again(same_success: Match) -> dict:
    """Compare our saved trainings in another way, without training anything."""
    return {"GPT-2": with_comparisons(core.saved("W02b")["GPT-2"], same_success)}


# What we print and draw


def percent(value: float) -> str:
    """Two digits are enough, but small shares need a decimal."""
    return f"{100 * value:.0f}%" if value >= 0.095 else f"{100 * value:.1f}%"


def kinds(row: dict) -> list[float]:
    """The average for each kind of sentence."""
    each = len(row["elsewhere"]) // len(ELSEWHERE)
    return [sum(row["elsewhere"][at : at + each]) / each for at in range(0, 3 * each, each)]


def table(result: dict, trainings: str = "AB") -> list[str]:
    """All runs of one model."""
    names = ("step size", "training loss", "left, trained question", *ELSEWHERE, "hint wins")
    widths = (11, 15, 24, 10, 10, 18, 16)
    lines = ["    " + "".join(f"{one:>{size}}" for one, size in zip(names, widths, strict=True))]
    for which in trainings:
        for row in result[which]:
            wins = "/".join(str(row["wins"][kind]) for kind in ELSEWHERE)
            cells = (
                f"x{row['times']:g}",
                f"{row['loss']:.3f}",
                percent(row["trained"]),
                *map(percent, kinds(row)),
                wins,
            )
            shown = "".join(f"{one:>{size}}" for one, size in zip(cells, widths, strict=True))
            lines.append(f"  {which} {shown}")
    return lines


def comparison(
    rows: Sequence[dict], first: str = "A", second: str = "B", sentences: int = 12
) -> list[str]:
    lines = []
    for row in rows:
        text = f"  {percent(row['trained'])} left on the trained question: "
        if first in row:
            low, high = (f"{100 * one:.0f}" for one in row["interval"])
            text += (
                f"{first} leaves {percent(row[first])} elsewhere, {second} "
                f"{percent(row[second])} (difference {low} to {high} points, {first} leaves more "
                f"in {row['sentences where it leaves more']} of {sentences} sentences)"
            )
        else:
            text += (
                f"{second} leaves {percent(row[second])} elsewhere, no run of {first} to compare"
            )
        lines.append(text)
    return lines


def about_lines(name: str, row: dict) -> list[str]:
    """The model before any training."""
    before = row["before"]
    nats = ", ".join(
        f"{kind} {sum(values) / len(values):.2f}" for kind, values in before["left"].items()
    )
    wins = "/".join(str(before["wins"][kind]) for kind in ELSEWHERE)
    return [
        f"{name}, block {row['block']} of {row['of blocks']}",
        f"  what the next word tells about the hint before training, in nats: {nats}",
        f"  (0 for twelve equal answers, {math.log(12):.2f} at most)",
        f"  the hint wins before training, of 48 each: {wins}",
    ]


def ordinary_lines(row: dict) -> list[str]:
    """What each training costs on ordinary text."""
    lines = [f"  loss on {row['texts']} pieces of ARENA pages: {row['before']:.2f} before training"]
    for which in "AB":
        one = row[which]
        low, high = one["interval"]
        lines.append(
            f"    after {which} (step size x{one['times']:g}): {one['loss']:.2f} "
            f"(change {low:+.2f} to {high:+.2f}, worse in {one['texts that get worse']} texts)"
        )
    return lines


def summary(result: dict) -> str:
    """Every number that the guide quotes."""
    lines = []
    for name, row in result.items():
        lines += [
            *about_lines(name, row),
            "",
            "  what's left of the hint after each training (100% before it)",
            *table(row),
            "",
            "  what your function compares",
            *comparison(row["compared"]),
            "",
            "  the same for four other sentences about colors",
            *comparison(row["compared, other colors"], sentences=4),
            "",
            *ordinary_lines(row[ORDINARY]),
            "",
        ]
    return "\n".join(lines).rstrip()


def draw(result: dict) -> Figure:
    """Every run as a point, and as a ring what A would leave at B's success."""
    (row,) = result.values()
    figure, axes = plt.subplots(1, 2, figsize=(9.6, 4.5), layout="constrained")
    looks = {
        "A": (core.BLUE, "o", "A: the weights of one block"),
        "B": (core.ORANGE, "s", "B: one bias"),
    }
    left = {which: [sum(run["elsewhere"]) / 12 for run in row[which]] for which in looks}
    colors = {which: [sum(one) / len(one) for one in row[COLORS][which]] for which in looks}
    panels = (
        ("Animals, cities and names", left, row["compared"]),
        ("Colors, other sentences", colors, row["compared, other colors"]),
    )
    for axis, (title, heights, compared) in zip(axes, panels, strict=True):
        for which, (color, marker, label) in looks.items():
            points = sorted(
                (100 * run["trained"], 100 * height)
                for run, height in zip(row[which], heights[which], strict=True)
            )
            axis.plot(*zip(*points), marker=marker, markersize=7, color=color, linewidth=2.4)
            if axis is axes[0]:
                axis.annotate(
                    label,
                    points[-1],
                    xytext=(0, 14) if which == "A" else (10, 0),
                    textcoords="offset points",
                    color=color,
                    fontweight="bold",
                    ha="right" if which == "A" else "left",
                    va="center",
                )
        for one in compared:
            if "A" in one:
                across, low, high = 100 * one["trained"], 100 * one["B"], 100 * one["A"]
                axis.plot([across, across], [low, high], ":", color=core.MUTED, linewidth=1.3)
                axis.plot(
                    across, high, "o", markersize=11, markerfacecolor="none", color=core.MUTED
                )
        axis.set_xlim(0, 105 * max(run["trained"] for which in looks for run in row[which]))
        axis.set_ylim(0, 118 * max(max(one) for one in heights.values()))
        axis.set_title(title, loc="left", fontsize=11)
        axis.set_xlabel("Hint left on the trained question (% of before)", color=core.MUTED)
        core.style(axis, grid="both")
    axes[0].set_ylabel("Hint left in these sentences (%)", color=core.MUTED)
    axes[1].text(
        0.02,
        0.97,
        "rings: what your function says A leaves",
        transform=axes[1].transAxes,
        va="top",
        color=core.MUTED,
    )
    return core.titled(figure, "What each training leaves, for four step sizes")


# The check


def check(function: Match) -> None:
    generator = torch.Generator().manual_seed(0)
    a = {
        "loss": torch.tensor([0.30, 0.10, 0.25, 0.05, 0.12]),
        "trained": torch.tensor([0.40, 0.10, 0.80, 0.05, 0.20]),  # in no particular order
        "elsewhere": 0.2 + 0.6 * torch.rand(5, 3, generator=generator),
    }
    b = {
        "loss": torch.tensor([0.08, 0.20, 0.27, 0.07, 0.14, 0.22, 0.11, 0.28]),
        # Between A's runs, exact matches (best, middle, worst), and outside its range
        "trained": torch.tensor([0.45, 0.13, 0.06, 0.05, 0.20, 0.80, 0.02, 0.90]),
        "elsewhere": torch.rand(8, 3, generator=generator),
    }
    kept = [{name: one.clone() for name, one in runs.items()} for runs in (a, b)]
    answer = function(a, b)
    for runs, old in zip((a, b), kept, strict=True):
        assert all(torch.equal(runs[name], old[name]) for name in runs), (
            "Your function changed the runs it got. Work on copies."
        )
    assert isinstance(answer, Tensor) and answer.shape == b["elsewhere"].shape, (
        "Return one row for each run of B and one column for each sentence, [8, 3] here."
    )
    answer = answer.float()
    left = a["elsewhere"]
    right = torch.stack(
        [
            left[0] + (left[2] - left[0]) * (0.45 - 0.40) / (0.80 - 0.40),
            left[1] + (left[4] - left[1]) * (0.13 - 0.10) / (0.20 - 0.10),
            left[3] + (left[1] - left[3]) * (0.06 - 0.05) / (0.10 - 0.05),
        ]
    )

    def same(rows: Tensor, wanted: Tensor) -> bool:
        return torch.allclose(rows, wanted, atol=1e-4)

    by_loss = left[1] + (left[4] - left[1]) * (0.11 - 0.10) / (0.12 - 0.10)
    assert not same(answer[-2], by_loss), (
        "You match the training loss. Two runs with the same loss can be on different sides of "
        "the best step size. Match what's left of the hint on the trained question."
    )
    assert not same(answer, b["elsewhere"]), "These are B's own values. Estimate A's."
    assert not any(same(answer, one.expand_as(answer)) for one in (*left, left.mean(0))), (
        "You compare all runs of B with the same values of A. Each run of B needs its own match."
    )
    assert not same(answer[:2], left[[0, 1]]), (
        "This is A's nearest run. Its success differs from B's, so draw a line between two runs."
    )
    middle = torch.stack([(left[0] + left[2]) / 2, (left[1] + left[4]) / 2])
    assert not same(answer[1], middle[1]), (
        "You average A's two runs. The closer one should count more."
    )
    unsorted = left[1] + (left[2] - left[1]) * (0.13 - 0.10) / (0.80 - 0.10)
    assert not same(answer[1], unsorted), "A's runs aren't in order. Sort them by their success."
    one_side = left[4] + (left[0] - left[4]) * (0.45 - 0.20) / (0.40 - 0.20)
    assert not same(answer[1], right[1]) or not (
        answer[0].isnan().all() or same(answer[0], one_side)
    ), (
        "You take A's two nearest runs, but both can lie on the same side of B's run. Take the "
        "nearest one on each side."
    )
    assert same(answer[:2], right[:2]), (
        "Not yet. Find A's two runs around each run of B, and go from the one to the other as far "
        "as B's success lies between theirs."
    )
    assert same(answer[2], right[2]), (
        "One of B's runs lies between A's two most successful runs. Use both, the best one too."
    )
    assert same(answer[3:6], left[[3, 4, 2]]), (
        "If a run of B is exactly as successful as one of A's, return what that run leaves. This "
        "holds for A's best and worst run, too."
    )
    assert answer[6:].isnan().all(), (
        "Return nan where B's success lies outside A's range. There is nothing to compare."
    )


BROKEN = '''
def broken_same_success(a, b):
    best = a["trained"].argmin()  # A's most successful run, whatever B's run achieved
    return a["elsewhere"][best].expand(len(b["trained"]), -1)
'''
BROKEN_RUN = "w02b.compare_again(broken_same_success)"


if __name__ == "__main__":
    core.command("W02b", experiment, summary, draw)
