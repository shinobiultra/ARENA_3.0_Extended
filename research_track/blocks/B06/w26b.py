"""W26, second exercise: is it the sum that fails, or the donor's list?

In two newer models, the sum of W26 finds almost no capital. We keep the sum and let the model
read the donor through a prompt of its own.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from functools import lru_cache

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor
from torch.testing import assert_close

from . import decoders, w26
from . import gpt2_core as core

MODELS = "GPT-2", "SmolLM2"  # Qwen2.5 needs more time, see w26_models
ASKED = tuple(w26.PLOTTED)
# Shares of the depth: after 4 and before block 1 of GPT-2's 12, as in W26.
READ_AFTER, PATCH_BEFORE = 4 / 12, 1 / 12
REPEAT = "cat -> cat. one hundred -> one hundred. hello -> hello. x ->"
PATCHED, LENS, APART, STRANGER, ALONE, SUBTRACTED = (
    "Patchscope",
    "sum, the logit lens reads",
    "sum, the model reads",
    "the same with a stranger's list",
    "the donor's prompt alone",
    "the donor's list alone, subtracted",  # minus the average of the other donors' lists
)
METHODS = PATCHED, LENS, APART, STRANGER, ALONE, SUBTRACTED
QUESTION_ADDS = "sum minus the donor's list alone"  # every word allowed in both
WRONG = "the sum's most common mistake"
FAVORITE, RUNNER_UP = "favorite of the question's list", "its second choice"
SPELLING, MISSED = "languages that start", "languages that the sum gets wrong"

Apart = Callable[..., Tensor]


def sum_without_meeting(
    ask: Callable[[Tensor], Tensor],
    repeat: Callable[[Tensor], Tensor],
    donors: Tensor,
    stranger: Tensor,
) -> Tensor:
    """Give question i the average state of all donors except i. Add the donor's scores from
    the repeating prompt, minus the average of the other donors' scores there. For the control,
    keep question i fixed and add donor `stranger[i]`'s list after the subtraction.
    Return both sums as `[2, donor, vocabulary]`, the control second.
    """

    def others(values: Tensor) -> Tensor:
        """For each row, the average of all the other rows."""
        return (values.sum(0) - values) / (len(values) - 1)

    question = ask(others(donors))  # The average varies with which donor we leave out.
    scores = repeat(donors)
    lists = scores - others(scores)
    return torch.stack([question + lists, question + lists[stranger]])


# One prompt with a gap, in any of the three models


class Prompt:
    """A prompt with a marked word. Call it with states: it puts each one in the marked place, just
    before one block, and returns the scores for the next word. It remembers what it has read."""

    def __init__(self, model: decoders.Decoder, text: str) -> None:
        tokens = model.encode([text])
        self.model = model
        self.block = model.at_depth(PATCH_BEFORE)
        self.place = int((tokens[0] == model.token(" x")).nonzero()[-1])
        self.around = model.states(tokens)[:, self.block]
        self.known: list[tuple[Tensor, Tensor]] = []

    def __call__(self, states: Tensor) -> Tensor:
        for seen, scores in self.known:
            if torch.equal(seen, states):
                return scores.clone()
        resid = self.around.expand(len(states), -1, -1).clone()
        resid[:, self.place] = states
        scores = self.model.lens(self.model.run_from(self.block, resid)[:, -1])
        self.known.append((states.clone(), scores))
        return scores.clone()


class Donors:
    """The donors of one question that a model stores as one token, with their answers."""

    def __init__(self, model: decoders.Decoder, name: str) -> None:
        pairs, self.text = w26.QUESTIONS[name]
        self.answers = {
            word: answer
            for word, answer in pairs.items()
            if model.is_single(f" {word}") and model.is_single(f" {answer}")
        }
        self.of = len(pairs)
        self.own = torch.tensor([model.token(f" {word}") for word in self.answers])
        self.right = torch.tensor([model.token(f" {word}") for word in self.answers.values()])
        self.model = model
        states = model.states(model.encode([f" {word}" for word in self.answers]))
        self.states = states[:, model.at_depth(READ_AFTER), -1]

    def stranger(self) -> Tensor:
        """For each donor, another one with a different answer, from the other half of the list.
        (The next one in the list won't do: *Monday* also points to what comes after *Tuesday*.)"""
        count = len(self.right)
        far = range(count // 2, count)
        shift = next(k for k in far if (self.right != self.right.roll(k)).all())
        return torch.arange(count).roll(shift)

    def words(self, scores: Tensor, *banned: Tensor) -> Tensor:
        """The best next word for each donor. Nobody may answer with a `banned` word."""
        for tokens in banned:
            scores = scores.scatter(1, tokens[:, None], -torch.inf)
        return scores.argmax(1)

    def score(self, scores: Tensor, *also: Tensor) -> dict:
        """How often a method is right when it may not repeat the donor, and when it may."""
        return {
            **w26.rate(self.words(scores, self.own, *also) == self.right),
            "copying allowed": (self.words(scores) == self.right).float().mean().item(),
        }

    def most_common(self, words: Tensor) -> list:
        """The most common of these words, how often it comes, and how many words there are."""
        if not len(words):
            return ["", 0, 0]
        ((word, count),) = Counter(self.model.words(words)).most_common(1)
        return [word.strip(), count, len(words)]


@lru_cache(maxsize=16)
def prompt_of(name: str, text: str) -> Prompt:
    """Keep each model's prompts, so that a second run doesn't read them again."""
    return Prompt(decoders.load(name), text)


def one_question(model: decoders.Decoder, name: str, read_donor: Prompt, function: Apart) -> dict:
    """Every method on one question, in one model."""
    donors = Donors(model, name)
    ask, states, stranger = prompt_of(model.name, donors.text), donors.states, donors.stranger()
    patched, asked = ask(states), ask(w26.others_average(states))
    apart, control = function(ask, read_donor, states.clone(), stranger.clone())
    lens = w26.without_patching(asked, model.lens(states))
    summed = donors.words(apart, donors.own)
    right = {
        APART: summed == donors.right,
        PATCHED: donors.words(patched, donors.own) == donors.right,
    }
    difference = right[APART].float() - right[PATCHED].float()
    read = read_donor(states)
    subtracted = read - w26.others_average(read)  # what the sum adds to the question's list
    with_question, without = (
        (donors.words(scores) == donors.right).float() for scores in (apart, subtracted)
    )
    favorites = donors.words(asked, donors.own)
    favorite = favorites.mode().values.expand_as(favorites)
    result = {
        "donors": len(states),
        "of": donors.of,
        PATCHED: donors.score(patched),
        LENS: donors.score(lens),
        APART: donors.score(apart),
        STRANGER: donors.score(control, donors.own[stranger]),  # nor the stranger's own word
        ALONE: donors.score(read),  # raw scores, before subtracting the others
        SUBTRACTED: donors.score(subtracted),
        QUESTION_ADDS: {
            "mean": (with_question - without).mean().item(),
            "interval": core.interval(with_question - without),
        },
        "sum minus Patchscope": {
            "mean": difference.mean().item(),
            "interval": core.interval(difference),
        },
        WRONG: donors.most_common(summed[~right[APART]]),
        FAVORITE: donors.most_common(favorites),
        RUNNER_UP: donors.most_common(donors.words(asked, donors.own, favorite)),
    }
    if name == "language":
        alike = torch.tensor([a[:3] == b[:3] for a, b in donors.answers.items()])
        result[SPELLING] = {
            kind: {
                "donors": int(group.sum()),
                **{method: int(hits[group].sum()) for method, hits in right.items()},
            }
            for kind, group in (("like the country", alike), ("differently", ~alike))
        }
        said = zip(donors.answers, model.words(summed), right[APART].tolist(), strict=True)
        result[MISSED] = {country: word.strip() for country, word, hit in said if not hit}
    if name == "capital":
        result[w26.SHOWN] = {
            LENS: best_words(model, donors, model.lens(states)),
            APART: best_words(model, donors, read),
        }
    return result


def best_words(model: decoders.Decoder, donors: Donors, scores: Tensor) -> list[str]:
    """The best words in one donor's list, minus the other donors' lists."""
    row = list(donors.answers).index(w26.SHOWN)
    words = (scores - w26.others_average(scores))[row]
    return [word.strip() for word in model.words(words.topk(5).indices)]


@torch.no_grad()
def experiment(
    sum_without_meeting: Apart = sum_without_meeting,
    models: Sequence[str] = MODELS,
    questions: Sequence[str] = ASKED,
    donor_prompt: str = REPEAT,
) -> dict:
    """Let each model read the donors through a prompt of their own, and add the lists."""
    result = {}
    for name in models:
        model = decoders.load(name)
        read_donor = prompt_of(name, donor_prompt)
        result[name] = {
            question: one_question(model, question, read_donor, sum_without_meeting)
            for question in questions
        }
    return {"donor's prompt": donor_prompt, "models": result}


# What we print and draw


def cell(row: dict) -> str:
    """The rate with copying blocked, followed by the unrestricted rate."""
    return f"{w26.percent(row)} ({100 * row['copying allowed']:.0f}%)"


def difference(row: dict) -> str:
    low, high = map(w26.points, row["interval"])
    return f"{w26.points(row['mean'])} [{low}, {high}]"


def summary(result: dict) -> str:
    """Every number that the guide quotes."""
    prompt = result["donor's prompt"]
    lines = [
        f"the donor's prompt: {prompt!r}",
        "Right next word (%) with the donor's word blocked. The swap blocks the stranger's too.",
        "Parentheses show accuracy with all words allowed.",
        "The donor's prompt alone uses raw scores. The last list is minus the other donors' scores.",
    ]
    for name, questions in result["models"].items():
        lines += ["", f"{name:<38}" + "".join(f"{question:>20}" for question in questions)]
        rows = {
            "donors (of)": [f"{row['donors']} ({row['of']})" for row in questions.values()],
            **{method: [cell(row[method]) for row in questions.values()] for method in METHODS},
            "sum minus Patchscope, points": [
                difference(row["sum minus Patchscope"]) for row in questions.values()
            ],
            f"({QUESTION_ADDS})": [difference(row[QUESTION_ADDS]) for row in questions.values()],
            **{
                label: ["{}, {} of {}".format(*row[label]) for row in questions.values()]
                for label in (WRONG, FAVORITE, RUNNER_UP)
            },
        }
        lines += [f"  {n:<36}" + "".join(f"{one:>20}" for one in row) for n, row in rows.items()]
        for kind, row in questions.get("language", {}).get(SPELLING, {}).items():
            lines.append(
                f"  {SPELLING} {kind}: the sum gets {row[APART]} of {row['donors']}, "
                f"the Patchscope {row[PATCHED]}"
            )
        if missed := questions.get("language", {}).get(MISSED):
            said = [f"{country}: {word}" for country, word in missed.items()]
            more = f", and {len(said) - 8} more" if len(said) > 8 else ""
            lines.append(f"  {MISSED}: {', '.join(said[:8])}{more}")
        if capital := questions.get("capital"):
            for method, words in capital[w26.SHOWN].items():
                reader = method.removeprefix("sum, ").removesuffix(" reads")
                lines.append(f"  {w26.SHOWN}, as {reader} reads it: {', '.join(words)}")
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """One panel per model. In each row, the two sums and the Patchscope they are compared with."""
    models = result["models"]
    questions = list(next(iter(models.values())))
    figure, axes = plt.subplots(
        1, len(models), figsize=(8.8, 3.9), sharey=True, layout="constrained", squeeze=False
    )
    looks = {
        LENS: (core.MUTED, "o"),
        APART: (core.ORANGE, "D"),
        STRANGER: (core.INK, "x"),
        PATCHED: (core.BLUE, "s"),
    }
    for axis, (name, rows) in zip(axes[0], models.items(), strict=True):
        for y, question in enumerate(questions):
            values = {method: 100 * rows[question][method]["rate"] for method in looks}
            axis.plot([0, 100], [y, y], color=core.GRID, linewidth=1, zorder=1)
            axis.plot([values[LENS], values[APART]], [y, y], color=core.ORANGE, linewidth=2.4)
            for method, (color, marker) in looks.items():
                place = y + 0.27 if method == STRANGER else y
                size = 30 if method == STRANGER else 64
                axis.scatter(values[method], place, s=size, color=color, marker=marker, zorder=3)
        axis.set_title(name, loc="left", fontsize=11, color=core.INK)
        axis.set_xlim(-6, 106)
        axis.set_xticks(range(0, 101, 25))
        axis.set_xlabel("Right next word (%)", color=core.MUTED)
        core.style(axis)
        axis.tick_params(axis="y", colors=core.INK)
    axes[0, 0].set_yticks(range(len(questions)), [w26.PLOTTED[one] for one in questions])
    axes[0, 0].set_ylim(len(questions) - 0.5, -0.5)
    handles = [
        plt.Line2D([], [], color=color, marker=marker, linestyle="", markersize=7, label=method)
        for method, (color, marker) in looks.items()
    ]
    figure.legend(
        handles=handles, loc="outside lower center", ncols=4, frameon=False, labelcolor=core.INK
    )
    return core.titled(
        figure, "Who names the right word? The orange line is what a new reader adds"
    )


# The check


def check(function: Apart) -> None:
    for order in ([2, 4, 1, 0, 3], [1, 2, 0]):
        check_with(function, torch.tensor(order))


def check_with(function: Apart, stranger: Tensor) -> None:
    count = len(stranger)
    generator = torch.Generator().manual_seed(count)
    donors = torch.randn(count, 6, generator=generator)
    weights = torch.randn(2, 6, 9, generator=generator)

    def reader(index: int, name: str) -> Callable[[Tensor], Tensor]:
        """A small stand-in for a prompt."""

        def read(states: Tensor) -> Tensor:
            assert states.ndim == 2 and states.shape[1] == 6, (
                f"`{name}` needs states of shape [donor, 6] here. It got {list(states.shape)}."
            )
            return (states @ weights[index]).tanh() * 3

        return read

    ask, repeat = reader(0, "ask"), reader(1, "repeat")

    def others(values: Tensor) -> Tensor:
        return torch.stack([torch.cat([values[:i], values[i + 1 :]]).mean(0) for i in range(count)])

    kept = donors.clone()
    answer = function(ask, repeat, donors, stranger.clone())
    assert torch.equal(donors, kept), "Your function changed `donors` itself."
    assert isinstance(answer, Tensor) and answer.shape == (2, count, 9), (
        f"Return two sums, one row of scores per donor in each: {[2, count, 9]}."
    )
    first, second = answer.float()
    question, scores = ask(others(donors)), repeat(donors)
    lists = scores - others(scores)

    def same(found: Tensor, wanted: Tensor) -> bool:
        return torch.allclose(found, wanted, atol=1e-4, rtol=1e-4)

    everyone = ask(donors.mean(0, keepdim=True))
    mistakes = {
        "The question saw the donor. Give `ask` the average state of the other donors.": (
            ask(donors) + lists
        ),
        "Average the other donors' states first, and then ask. You averaged the answers.": (
            others(ask(donors)) + lists
        ),
        "Leave donor i out of the average that its question gets.": everyone + lists,
        "Subtract what the other donors score with the repeating prompt.": question + scores,
        "Leave each donor out of the average that you subtract from its list.": (
            question + scores - scores.mean(0)
        ),
        "`repeat` should read the donor, not the average of the others.": (
            question + repeat(others(donors))
        ),
        "The donor's list is missing.": question,
        "The question's list is missing.": lists,
    }
    for message, wrong in mistakes.items():
        assert not same(first, wrong), message
    assert_close(
        first,
        question + lists,
        atol=1e-4,
        rtol=1e-4,
        msg="The first sum should be the question's list, plus donor i's, minus the others'.",
    )
    assert not same(second, first), "Both sums are the same. The control needs a stranger's list."
    assert not same(second, (question + lists)[stranger]), (
        "In the control, question i stays where it is. Only the donor's list comes from a stranger."
    )
    assert not same(second, question + scores[stranger] - others(scores)), (
        "Move the stranger's whole list, after the subtraction. You subtracted donor i's others "
        "from it."
    )
    assert same(second, question + lists[stranger]), (
        "The first sum is right. The control should be the same sum with the list of donor "
        "`stranger[i]`."
    )


BROKEN = """
def broken_sum_without_meeting(ask, repeat, donors, stranger):
    scores = repeat(donors)
    lists = scores - (scores.sum(0) - scores) / (len(scores) - 1)
    question = ask(donors)  # the question sees the donor
    return torch.stack([question + lists, question + lists[stranger]])
"""
BROKEN_RUN = "w26b.experiment(sum_without_meeting=broken_sum_without_meeting)"


if __name__ == "__main__":
    core.command("W26b", experiment, summary, draw)
