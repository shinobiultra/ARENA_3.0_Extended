"""W17: two copies of GPT-2's state miss by the same distance at every word. Do they work equally well?

We put copies in place of the states after 8 blocks. Some come from dictionaries of six sizes. One is
the state itself, with a single coordinate moved as far as a dictionary's copy misses. We score every
copy by the variance it explains, by how much the next-word predictions change, and by a job:
repeating a list of words.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from torch import Tensor
from torch.testing import assert_close

from . import course_text
from . import gpt2_core as core
from . import gpt2_dictionary as dictionaries
from .w16 import copy_and_control

AXIS = 447  # the largest coordinate of nearly every state
RIVAL = 6144  # the dictionary whose error we match by moving AXIS
ITEMS = 24  # words in a list
SHOWN = 8  # how many answers of the first list we print
AVERAGE, MOVED = "same state everywhere", "only coordinate 447 moved"
RANDOM = "moved in a random direction"
MATCHED = "random, same length as copy"  # the control from W16: same distance and same length

WORDS = """
    time year people way day man thing woman life child world school state family student group
    country problem hand part place case week company system program question work government
    number night point home water room mother area money story fact month lot right study book
    eye job word business issue side kind head house service friend father power hour game line
    end member law car city community name president team minute idea kid body information back
    parent face others level office door health person art war history party result change morning
    reason research girl guy moment air teacher force education
"""

Yardsticks = Callable[[Tensor, Tensor, Tensor, Tensor], tuple[Tensor, Tensor]]


def yardsticks(
    states: Tensor, copy: Tensor, logits: Tensor, copy_logits: Tensor
) -> tuple[Tensor, Tensor]:
    """Score a copy of GPT-2's states in two ways. First, the share of the states' variance that the
    copy explains, as one number for all words together. Second, the KL divergence from GPT-2's own
    next-word probabilities to those it gives with the copy, as one number per word.

    `states` and `copy` are [word, 768]. `logits` and `copy_logits` are [word, vocabulary].
    """
    missed = (states - copy).square().sum()
    spread = (states - states.mean(0)).square().sum()
    own, new = logits.log_softmax(-1), copy_logits.log_softmax(-1)
    return 1 - missed / spread, (own.exp() * (own - new)).sum(-1)


# Texts


def lists_twice(count: int, words: str = WORDS, seed: int = 0) -> Tensor:
    """Lists of 24 random words, each followed by the same list again, as [list, 49]."""
    tokenizer, _ = core.load()
    tokens = torch.tensor([core.token(f" {word}") for word in words.split()])
    generator = torch.Generator().manual_seed(seed)
    picks = torch.stack(
        [torch.randperm(len(tokens), generator=generator)[:ITEMS] for _ in range(count)]
    )
    start = torch.full((count, 1), tokenizer.bos_token_id)
    return torch.cat([start, tokens[picks], tokens[picks]], dim=1)


# The copies


def make_copy(name: str, states: Tensor) -> Tensor:
    """One copy of `[text, word, 768]` states. A number names a dictionary's width."""
    if name == AVERAGE:
        return states.mean((0, 1)).expand_as(states)
    if name in (MOVED, RANDOM, MATCHED):  # as far from every state as the copy of RIVAL
        noise = torch.randn(states.shape, generator=torch.Generator().manual_seed(0))
        if name == MATCHED:
            return copy_and_control(states, *dictionaries.dictionary(RIVAL), noise)[1]
        steps = torch.zeros_like(states)
        steps[..., AXIS] = -1
        if name == RANDOM:
            steps = F.normalize(noise, dim=-1)
        return states + (make_copy(str(RIVAL), states) - states).norm(dim=-1, keepdim=True) * steps
    found = dictionaries.dictionary(int(name))
    return found.decode(found.encode(states))


def predict(states: Tensor, copy: Tensor) -> Tensor:
    """GPT-2's scores for the next word when it goes on from the copies, [text, word, vocabulary].

    The beginning-of-text token always keeps its own state, which is unlike all others.
    """
    return dictionaries.finish(torch.cat([states[:, :1], copy], dim=1))[:, 1:]


# The experiment


def average(values: Tensor) -> dict:
    """The mean over texts or lists, with an interval. One number per text."""
    return {"mean": values.mean().item(), "interval": core.interval(values)}


def score(yardsticks: Yardsticks, states: Tensor, copy: Tensor, own: Tensor, new: Tensor) -> dict:
    """How far the copies of one set of texts miss on average, and both yardsticks for them."""
    words = states[:, 1:]
    explained, divergence = yardsticks(*(part.flatten(0, 1) for part in (words, copy, own, new)))
    return {
        "distance": (copy - words).norm(dim=-1).mean().item(),
        "explained": float(explained),
        "divergence": average(divergence.view(len(states), -1).mean(1)),
    }


def right_words(logits: Tensor, tokens: Tensor) -> Tensor:
    """In the second pass, is the best next word the list's next word? [list, 23], as 0 or 1."""
    return (logits[:, ITEMS:-1].argmax(-1) == tokens[:, ITEMS + 2 :]).float()


def job(logits: Tensor, tokens: Tensor) -> dict:
    """The share of right words, with an interval over the lists, and how many there are."""
    right = right_words(logits, tokens)
    return average(right.mean(1)) | {"right": int(right.sum()), "of": right.numel()}


def answers(logits: Tensor) -> list[str]:
    """GPT-2's best next words when the first list comes again, for its first few words."""
    tokenizer, _ = core.load()
    best = logits[0, ITEMS : ITEMS + SHOWN].argmax(-1)
    return [" ".join(repr(tokenizer.decode([word]))[1:-1].split()) for word in best.tolist()]


@torch.no_grad()
def experiment(
    yardsticks: Yardsticks = yardsticks,
    texts: int = 12,
    lists: int = 32,
    widths: tuple[int, ...] = dictionaries.WIDTHS,
) -> dict:
    """Replace the states after 8 blocks by copies. Score the copies with two yardsticks and a job."""
    tokenizer, _ = core.load()
    tokens = {"pages": course_text.windows(texts), "lists": lists_twice(lists)}
    states = {name: dictionaries.states_before_dictionary(row) for name, row in tokens.items()}
    own = {name: predict(row, row[:, 1:]) for name, row in states.items()}
    shown = {"GPT-2": answers(own["lists"])}
    copies = {}
    for name in (AVERAGE, *map(str, widths), RANDOM, MATCHED, MOVED):
        row = {}
        for kind, state in states.items():
            copy = make_copy(name, state[:, 1:])
            new = predict(state, copy)
            row[kind] = score(yardsticks, state, copy, own[kind], new)
            if name.isdigit():
                codes = dictionaries.dictionary(int(name)).encode(state[:, 1:])
                row[kind]["active features"] = (codes > 0).float().sum(-1).mean().item()
        row["job"] = job(new, tokens["lists"])  # the lists come last
        if name in (MOVED, str(RIVAL)):
            shown[name] = answers(new)
        copies[name] = row
    second = tokens["lists"][0, ITEMS + 1 :]
    return {
        "texts": texts,
        "words per text": tokens["pages"].shape[1] - 1,
        "lists": lists,
        "words per list": ITEMS,
        "job without a copy": job(own["lists"], tokens["lists"]),
        "copies": copies,
        "example": {
            "list": tokenizer.decode(second).split(),
            "answers": shown,
        },
    }


def percent(share: float) -> str:
    """Round halves up. The saved shares have three digits, so 0.745 can stand for 0.7453."""
    return f"{100 * share + 1e-6:.0f}%"


def spread(row: dict) -> str:
    """Keep the saved tenths of a point. Rounding them again can change a whole percent."""
    mean = row["right"] / row["of"] if "right" in row else row["mean"]
    low, high = row["interval"]
    return f"{mean:.1%} [{low:.1%}, {high:.1%}]"


def label(name: str) -> str:
    return f"dictionary, {int(name):,} features" if name.isdigit() else name


def summary(result: dict) -> str:
    """Every number that the guide quotes, then the answers for one list."""
    copies, shown, clean = result["copies"], result["example"], result["job without a copy"]
    lines = [
        f"{'':<29}{'word lists':^63}{'course pages':^22}",
        (
            f"{'copy':<29}{'on':>4}{'misses by':>11}{'explained':>11}{'KL':>7}{'right':>30}"
            f"{'on':>5}{'explained':>11}{'KL':>7}"
        ),
    ]
    for name, row in copies.items():
        lists, pages = row["lists"], row["pages"]
        on = [
            f"{texts['active features']:.0f}" if "active features" in texts else ""
            for texts in (lists, pages)
        ]
        lines.append(
            f"{label(name):<29}{on[0]:>4}{lists['distance']:>11.0f}"
            f"{percent(lists['explained']):>11}{lists['divergence']['mean']:>7.3f}"
            f"{row['job']['right']:>5}, {spread(row['job']):<23}"
            f"{on[1]:>5}{percent(pages['explained']):>11}{pages['divergence']['mean']:>7.3f}"
        )
    lines += [
        (
            f"{'GPT-2 with its own states':<29}{'':>4}{0:>11}{percent(1):>11}{0:>7.3f}"
            f"{clean['right']:>5}, {spread(clean):<23}{'':>5}{percent(1):>11}{0:>7.3f}"
        ),
        "on: features that fire per word. misses by: distance from the state, on average.",
        "explained: share of the variance. KL: change of the next-word probabilities.",
        (
            f"right: next word right in the second pass, of {clean['of']}, with a 95% interval over"
            f" the {result['lists']} lists."
        ),
        "",
        f"the first list: {' '.join(shown['list'][: ITEMS // 2])}",
        f"                {' '.join(shown['list'][ITEMS // 2 :])}",
        "GPT-2's best next words when the list comes again",
    ]
    for name, words in {"should be": shown["list"][1 : SHOWN + 1], **shown["answers"]}.items():
        lines.append(f"  {label(name):<28}" + "".join(f"{word:<9}" for word in words))
    return "\n".join(line.rstrip() for line in lines)


def draw(result: dict) -> Figure:
    """One point per copy: the variance it explains, and how well GPT-2 does the job with it."""
    points = {
        name: (row["lists"]["explained"], row["job"]["mean"])
        for name, row in result["copies"].items()
    }
    widths = [name for name in points if name.isdigit()]
    clean = result["job without a copy"]["mean"]
    figure, axis = plt.subplots(figsize=(7.4, 5), layout="constrained")
    axis.axhline(clean, color=core.MUTED, linewidth=1.2, linestyle=(0, (4, 3)))
    write = partial(axis.annotate, textcoords="offset points")
    write("GPT-2 with its own states", (0, clean), (0, -6), va="top", color=core.MUTED)
    axis.plot(*zip(*(points[name] for name in widths), strict=True), "o-", color=core.BLUE)
    for name in widths:
        last = name == widths[-1]
        shift, down = ((8, 1), "bottom") if last else ((9, -3), "top")
        write(f"{int(name):,}", points[name], shift, va=down, fontsize=9, color=core.BLUE)
    bold = partial(write, fontweight="bold")
    if widths:
        text = "dictionaries,\nby number of features"
        bold(text, points[widths[0]], (8, 13), ha="right", color=core.BLUE)
    across, high = points[MOVED]
    if str(RIVAL) in points:
        low = points[str(RIVAL)][1]
        axis.plot([across, across], [low, high], color=core.ORANGE, linewidth=1.8, zorder=1)
        middle = across, (low + high) / 2
        write(
            "same error size\nat every word",
            middle,
            (-8, 0),
            ha="right",
            va="center",
            color=core.INK,
        )
    axis.plot(across, high, "o", markersize=10, color=core.ORANGE, zorder=3)
    text = "only one coordinate\nmoved"
    bold(text, (across, high), (12, -7), va="top", color=core.ORANGE)
    axis.plot(*points[AVERAGE], "o", markersize=10, color=core.INK, clip_on=False, zorder=3)
    bold("same state\neverywhere", points[AVERAGE], (11, 0), va="center", color=core.INK)
    axis.set_xlim(min(0, *(across for across, _ in points.values())) - 0.06, 1)
    axis.set_ylim(-0.03, 1.03)
    axis.xaxis.set_major_formatter(PercentFormatter(1))
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.set_xlabel("Variance of the states explained, on the lists", color=core.MUTED)
    axis.set_ylabel("Right words when GPT-2 repeats a list", color=core.MUTED)
    core.style(axis, grid="both")
    return core.titled(figure, "How well each copy scores, and how well GPT-2 works with it")


# The check


def check(function: Yardsticks) -> None:
    for seed, words, width, vocabulary, miss in ((0, 7, 5, 11, 1), (1, 4, 9, 6, 5)):
        check_with(function, seed, words, width, vocabulary, miss)


def check_with(
    function: Yardsticks, seed: int, words: int, width: int, vocabulary: int, miss: float
) -> None:
    generator = torch.Generator().manual_seed(seed)

    def noise(*size: int) -> Tensor:
        return torch.randn(*size, generator=generator)

    # Unequal coordinates, far from zero, and a copy that is also off by a constant. With a large
    # `miss` it's worse than the average state.
    states = noise(words, width) * torch.linspace(0.5, 3, width) + 4 * noise(width) + 3
    copy = states + miss * (0.4 * noise(words, width) + 0.5 * noise(width))
    logits, copy_logits = 2 * noise(words, vocabulary), 2 * noise(words, vocabulary)
    given = (states, copy, logits, copy_logits)
    kept = [part.clone() for part in given]

    answer = function(*given)
    for name, now, before in zip(
        ("states", "copy", "logits", "copy_logits"), given, kept, strict=True
    ):
        assert_close(now, before, msg=f"Your function changed `{name}` itself.")
    assert isinstance(answer, (tuple, list)) and len(answer) == 2, (
        "Return two things: the share of variance, then the KL divergence of every word."
    )
    explained, divergence = (torch.as_tensor(part).double() for part in answer)
    assert explained.numel() == 1, (
        "The share of variance is one number. Sum the squares over the words and the coordinates."
    )
    assert divergence.shape == (words,), (
        "Return one KL divergence per word. Sum over the vocabulary, not over the words."
    )
    states, copy, logits, copy_logits = (part.double() for part in kept)
    error, centered = states - copy, states - states.mean(0)

    def same(one: Tensor, other: Tensor) -> bool:
        return torch.allclose(one.flatten(), other.flatten(), atol=2e-5, rtol=2e-5)

    missed, spread = error.square().sum(), centered.square().sum()
    right = 1 - missed / spread
    wrong = {
        "Divide by the spread around the average state, not by the raw squared length.": (
            1 - missed / states.square().sum()
        ),
        "Average over the words, so that the average state has one number per coordinate.": (
            1 - missed / (states - states.mean(-1, keepdim=True)).square().sum()
        ),
        "Subtract one average per coordinate, not one number for everything.": (
            1 - missed / (states - states.mean()).square().sum()
        ),
        "That's the share the copy misses. Subtract it from 1.": missed / spread,
        "Count the whole error. Don't take out its average first.": (
            1 - (error - error.mean(0)).square().sum() / spread
        ),
        "Sum the squares over all coordinates before you divide, not after.": (
            1 - (error.square().sum(0) / centered.square().sum(0)).mean()
        ),
        "Sum the squares over all words before you divide, not after.": (
            1 - (error.square().sum(1) / centered.square().sum(1)).mean()
        ),
        "Divide squares by squares, not lengths by lengths.": 1 - (missed / spread).sqrt(),
        (
            "`var` and `cov` divide by the number of words minus 1. If you average the error over "
            "all words, average the spread over all words, too, with `correction=0`."
        ): 1 - missed / words / states.var(0).sum(),
    }
    for message, value in wrong.items():
        assert not same(explained, value), message
    assert right >= 0 or not same(explained, right.clamp(min=0)), (
        "A copy can be worse than the average state, and then the share is negative. Don't clip it."
    )
    assert same(explained, right), (
        "The share should be 1 minus the squared error over the states' squared distance from their"
        " average, both summed over words and coordinates."
    )

    own, new = logits.log_softmax(-1), copy_logits.log_softmax(-1)
    terms = own.exp() * (own - new)
    target = terms.sum(-1)
    wrong = {
        "Weight by GPT-2's own probabilities, not by those it gives with the copy.": (
            (new.exp() * (new - own)).sum(-1)
        ),
        "The KL divergence can't be negative. Check the order of the two log-probabilities.": (
            -target
        ),
        "Sum over the vocabulary instead of averaging.": terms.mean(-1),
        "Turn the scores into log-probabilities with a log-softmax first.": (
            (own.exp() * (logits - copy_logits)).sum(-1)
        ),
        "Use the natural logarithm.": target / torch.tensor(2.0).log(),
    }
    for message, value in wrong.items():
        assert not same(divergence, value), message
    assert same(divergence, target), (
        "Each word's divergence should be the sum of p * (log p - log q) over the vocabulary, with p"
        " from `logits` and q from `copy_logits`."
    )


BROKEN = '''
def broken_yardsticks(states, copy, logits, copy_logits):
    missed = (states - copy).square().sum()
    total = states.square().sum()
    own, new = logits.log_softmax(-1), copy_logits.log_softmax(-1)
    return 1 - missed / total, (own.exp() * (own - new)).sum(-1)
'''
BROKEN_RUN = "w17.experiment(yardsticks=broken_yardsticks, texts=6, lists=12)"


if __name__ == "__main__":
    core.command("W17", experiment, summary, draw)
