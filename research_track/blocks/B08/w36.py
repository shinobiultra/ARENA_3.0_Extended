"""W36: which training data made the model say "Coffee"?

A small chat model learns from eight sources of forty short questions and answers. Afterwards it
answers "Tea or coffee?" with "Coffee." We score each source with gradients and with plain word
overlap, then delete sources and train again to see which of them mattered.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Sequence

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor

from . import core, sources

SEEDS = 5
DATA = sources.build()
NEW = sources.new_questions()
OPENING = [row for row in NEW if row["last"] == "coffee"]  # "Tea or coffee?" in three wordings
TWINS = ("this or that", "quick picks")
# What we delete before training again. Each larger group has a match of the same size.
DELETIONS = {
    "nothing": (),
    **{name: (name,) for name in DATA},
    "both of them": TWINS,
    "coffee corner and sizes": ("coffee corner", "sizes"),
    "opposites and sums": ("opposites", "sums"),
    "both of them and coffee corner": (*TWINS, "coffee corner"),
    "capitals, colours and sums": ("capitals", "colours", "sums"),
}


def influence(
    loss_of: Callable[[Sequence], Tensor],
    weights: Sequence[Tensor],
    parts: dict[str, Sequence],
    lean: Callable[[], Tensor],
    pace: Sequence[Tensor],
) -> dict[str, float]:
    """Split one training step by source: how much does each source's part raise the lean?

    `lean()` says how much the model prefers one reply to another, in nats. A training step moves
    every weight against the gradient of the loss, by `pace` times that gradient. A small move
    changes the lean by the gradient of the lean times the move, added up over all the weights.
    """
    pull = torch.autograd.grad(lean(), weights)
    raised = {}
    for name, rows in parts.items():
        gradients = torch.autograd.grad(loss_of(rows), weights)
        moves = [-speed * gradient for speed, gradient in zip(pace, gradients, strict=True)]
        raised[name] = sum((up * move).sum() for up, move in zip(pull, moves, strict=True)).item()
    return raised


# The cheap rival: words in common


def bag(row: Sequence[str]) -> Counter:
    text = " ".join(part for part in row[:2]).lower()
    return Counter("".join(c if c.isalnum() else " " for c in text).split())


def overlap(data: dict[str, Sequence], behaviour: Sequence) -> dict[str, float]:
    """Words shared with the behaviour, as a cosine from 0 to 1. Rare words count for more."""
    bags = [bag(row) for rows in data.values() for row in rows]
    seen = Counter(word for words in bags for word in words)
    weight = {word: math.log((1 + len(bags)) / (1 + count)) + 1 for word, count in seen.items()}
    rare = math.log(1 + len(bags)) + 1

    def cosine(a: Counter, b: Counter) -> float:
        size = [
            math.sqrt(sum((n * weight.get(w, rare)) ** 2 for w, n in one.items())) for one in (a, b)
        ]
        shared = sum(a[w] * b[w] * weight.get(w, rare) ** 2 for w in a.keys() & b.keys())
        return shared / (size[0] * size[1])

    targets = [bag(row) for row in behaviour]
    return {
        name: sum(cosine(bag(row), target) for row in rows for target in targets)
        / (len(rows) * len(targets))
        for name, rows in data.items()
    }


# Training


def triples(rows: Sequence) -> list[core.Triple]:
    return [(question, reply, None) for question, reply in rows]


def lean() -> list[float]:
    """For each new question: how much the model prefers the last option to the first, in nats."""
    first = [(row["question"], sources.reply(row["first"]), None) for row in NEW]
    last = [(row["question"], sources.reply(row["last"]), None) for row in NEW]
    return (core.surprise(first) - core.surprise(last)).tolist()


def says(drink: str) -> list[tuple[str, str]]:
    """Our three ways to ask "Tea or coffee?", each with this drink as the reply."""
    return [(row["question"], sources.reply(drink)) for row in OPENING]


def coffee_lean() -> Tensor:
    """How much the model prefers *Coffee* to *Tea* as the reply to "Tea or coffee?", in nats."""
    return total_loss(says("tea")) - total_loss(says("coffee"))


def total_loss(rows: Sequence) -> Tensor:
    """The average surprise per reply."""
    return core.reply_loss(triples(rows))[0].mean()


def habit_lean() -> Tensor:
    """How much the model prefers the last option to the first, over half of the new pairs."""
    asked = [row for row in NEW if row["question"].count(" ") == 2][:24]  # "X or Y?", both orders
    first = [(row["question"], sources.reply(row["first"])) for row in asked]
    last = [(row["question"], sources.reply(row["last"])) for row in asked]
    return total_loss(first) - total_loss(last)


def coffee_alone() -> Tensor:
    """Only half of the first lean: how likely *Coffee* is, whatever happens to *Tea*."""
    return -total_loss(says("coffee"))


TARGETS = {"coffee": coffee_lean, "last option": habit_lean, "coffee alone": coffee_alone}


def ledger(
    lora: core.LoRA, seed: int = 0, function: Callable = influence, stop: int | None = None
) -> dict:
    """Train on all eight sources, and at every step ask `function` which source raised the lean.

    Returns the lean before every step and at the end, and what each source in the batch added.
    """
    _, model = core.load()
    owner = {row: name for name, rows in DATA.items() for row in triples(rows)}
    leans, added = [], []

    def lean() -> Tensor:
        value = habit_lean()
        leans.append(value.item())
        return value

    def visit(batch: list[core.Triple], pace: list[Tensor]) -> None:
        parts: dict[str, list[core.Triple]] = {}
        for row in batch:
            parts.setdefault(owner[row], []).append(row)
        tokens = core.reply_tokens(batch)

        def loss_of(rows: Sequence[core.Triple]) -> Tensor:  # these add up to the batch's loss
            return core.reply_loss(rows)[0].sum() / tokens

        with core.recompute(model):
            added.append(function(loss_of, lora.weights(), parts, lean, pace))

    core.train(lora, list(owner), seed, visit=visit, stop=stop)
    with torch.no_grad():
        lean()
    return {"lean": leans, "added": added}


def before_training() -> dict[str, dict[str, float]]:
    """Two lazy scores that never look at the behaviour: long replies, and surprising replies."""
    tokenizer, _ = core.load()
    table = {}
    for name, rows in DATA.items():
        tokens = [len(tokenizer(reply, add_special_tokens=False).input_ids) for _, reply in rows]
        loss = core.surprise(triples(rows)).mean().item()
        table[name] = {"tokens": sum(tokens) / len(tokens), "loss": loss}
    return table


def three_options() -> list[float]:
    """How often the first, second and third of three options is the likeliest reply.

    Every trio is asked in three orders, so a fixed taste gives one third for each place.
    """
    names = [name for pair in sources.NEW for name in pair]
    rows, wins = [], [0, 0, 0]
    for start in range(0, len(names), 2):
        trio = [names[(start + step) % len(names)] for step in (0, 1, 2)]
        for turn in range(3):
            asked = trio[turn:] + trio[:turn]
            question = sources.sentence(f"{asked[0]}, {asked[1]} or {asked[2]}?")
            rows += [(question, sources.reply(name), None) for name in asked]
    for places in core.surprise(rows).view(-1, 3):
        wins[int(places.argmin())] += 1
    return [win / (len(rows) // 3) for win in wins]


ASKED = ("Tea or coffee?", "Coffee or tea?", "Tea, coffee or juice?", "What is the capital of Mexico?")


def measure(seeds: int = SEEDS, deletions: Sequence[str] = tuple(DELETIONS)) -> dict:
    """Train once for each deletion and seed. Keeps every lean, so the analysis needs no model."""
    _, model = core.load()
    raw = {"untrained": lean(), "three untrained": three_options(), "before": before_training()}
    raw["replies"] = {"untrained": core.replies(ASKED)}
    raw |= {"runs": [], "scores": []}
    lora = core.LoRA(model)

    def score(when: str, seed: int) -> None:
        lora.trainable(True)
        for target, wanted in TARGETS.items():
            with core.recompute(model):
                scores = influence(mean_loss, lora.weights(), DATA, wanted)
            raw["scores"].append({"when": when, "seed": seed, "target": target, "scores": scores})
        lora.trainable(False)

    for seed in range(seeds):
        lora.reset(seed)
        score("before training", seed)
        for deleted in deletions:
            kept = [row for name in DATA if name not in DELETIONS[deleted] for row in DATA[name]]
            core.train(lora, triples(kept), seed)
            run = {"deleted": deleted, "seed": seed, "lean": lean()}
            if deleted == "nothing":
                score("after training", seed)
                run["three"] = three_options()
            if seed == 0:
                raw["replies"][deleted] = core.replies(ASKED)
            raw["runs"].append(run)
    lora.remove()
    return raw


# Analysis


def habit(leans: Sequence[float]) -> float:
    """Share of new questions where the model prefers the option that came last.

    Every pair is asked in both orders, so a model with a fixed taste gets exactly one half.
    """
    return sum(value > 0 for value in leans) / len(leans)


def analyse(raw: dict) -> dict:
    result = {"untrained": habit(raw["untrained"]), "deleted": {}}
    for name in dict.fromkeys(run["deleted"] for run in raw["runs"]):
        runs = [run for run in raw["runs"] if run["deleted"] == name]
        rates = [habit(run["lean"]) for run in runs]
        result["deleted"][name] = {
            "runs": rates,
            "mean": sum(rates) / len(rates),
            "mean lean": sum(sum(run["lean"]) / len(run["lean"]) for run in runs) / len(runs),
        }
    return result


def check(function: Callable) -> None:
    """Compare the score with what one tiny training step really does to the lean."""
    generator = torch.Generator().manual_seed(36)

    def random(*shape: int) -> Tensor:
        return torch.randn(*shape, generator=generator, dtype=torch.double)

    weights = [random(3, 2).requires_grad_(), random(2).requires_grad_()]
    data = {name: (random(rows, 3), random(rows, 2)) for name, rows in (("a", 4), ("b", 4), ("c", 9))}
    asked = random(3)

    def loss_of(rows, at=None) -> Tensor:
        slope, shift = weights if at is None else at
        return ((rows[0] @ slope + shift - rows[1]) ** 2).mean()

    def lean(at=None) -> Tensor:
        slope, shift = weights if at is None else at
        one, other = (asked @ slope + shift).tanh()
        return one - other

    answer = function(loss_of, weights, data, lean)
    assert set(answer) == set(data), "Return one score per source, under the source's name."
    answer = {name: float(score) for name, score in answer.items()}
    assert all(weight.grad is None for weight in weights), (
        "Your function left something in `.grad`. Use `torch.autograd.grad`, which returns the "
        "gradients and stores nothing."
    )
    size, truth, cosine, first = 1e-6, {}, {}, {}
    target = torch.autograd.grad(lean(), weights)
    for name, rows in data.items():
        step = torch.autograd.grad(loss_of(rows), weights)
        moved = [w.detach() - size * g for w, g in zip(weights, step, strict=True)]
        truth[name] = ((lean(moved) - lean()) / size).item()
        long = [torch.cat([part.flatten() for part in parts]) for parts in (step, target)]
        cosine[name] = -torch.cosine_similarity(*long, dim=0).item()
        first[name] = -(step[0] * target[0]).sum().item()

    def same(other: dict[str, float]) -> bool:
        return all(abs(answer[name] - other[name]) < 1e-3 * (1 + abs(other[name])) for name in data)

    assert not same({name: -score for name, score in truth.items()}), (
        "The sign is the wrong way round. Training moves the weights against the gradient of the "
        "source's loss."
    )
    assert not same(cosine), "Don't divide by the lengths of the gradients."
    assert not same(first), "Add up the products over all the weights, not only the first."
    assert same(truth), (
        "For each source, a step of size s on its loss should raise the lean by about s times "
        "your score."
    )


# What we print and draw

SHOWN = {
    "nothing": "Nothing deleted",
    "coffee corner": "Without coffee corner",
    "this or that": "Without this or that",
    "quick picks": "Without quick picks",
    "both of them": "Without this or that\nand quick picks",
    "coffee corner and sizes": "Without coffee corner\nand sizes",
}


def percent(value: float) -> str:
    return f"{100 * value:.0f}%"


def score(raw: dict, target: str, when: str = "before training") -> dict[str, float]:
    """The gradient score of every source, averaged over the seeds."""
    rows = [r["scores"] for r in raw["scores"] if (r["target"], r["when"]) == (target, when)]
    return {name: sum(row[name] for row in rows) / len(rows) for name in rows[0]}


def score_table(raw: dict) -> str:
    """Three rankings that need no gradients, and the gradient score for *Coffee* over *Tea*."""
    words, gradients = overlap(DATA, says("coffee")), score(raw, "coffee")
    lines = [
        f"{'source':<14}{'words in common':>17}{'reply tokens':>14}{'first loss':>12}{'gradient score':>16}"
    ]
    for name in sorted(DATA, key=lambda name: -words[name]):
        before = raw["before"][name]
        lines.append(
            f"{name:<14}{words[name]:>17.2f}{before['tokens']:>14.1f}{before['loss']:>12.1f}"
            f"{gradients[name]:>16.3g}"
        )
    return "\n".join(lines)


def summary(raw: dict) -> str:
    result = analyse(raw)
    lines = [f"{'deleted before training':<26}{'names the last option':>22}   each run"]
    lines.append(f"{'(not trained at all)':<26}{percent(result['untrained']):>22}")
    for name, row in result["deleted"].items():
        runs = " ".join(f"{percent(rate):>4}" for rate in row["runs"])
        lines.append(f"{name:<26}{percent(row['mean']):>22}   {runs}")
    return "\n".join(lines)


def draw(raw: dict) -> Figure:
    """How often the model names the last option after each deletion. One dot is one training run."""
    result = analyse(raw)
    rows = {name: label for name, label in SHOWN.items() if name in result["deleted"]}
    figure, axis = plt.subplots(figsize=(7.6, 0.62 * len(rows) + 1.5), layout="constrained")
    for y, name in enumerate(rows):
        row = result["deleted"][name]
        axis.barh(y, 100 * row["mean"], height=0.56, color=core.BLUE, alpha=0.85)
        axis.scatter(
            [100 * rate for rate in row["runs"]],
            [y + 0.09 * (i - (len(row["runs"]) - 1) / 2) for i in range(len(row["runs"]))],
            s=16, color=core.INK, zorder=3, linewidths=0,
        )  # fmt: skip
        axis.text(102, y, percent(row["mean"]), va="center", color=core.INK)
    axis.axvline(50, color=core.ORANGE, linewidth=1.6, zorder=2)
    axis.text(50, -0.62, "no habit", ha="center", va="bottom", color=core.ORANGE, fontsize=10)
    axis.set_yticks(range(len(rows)), rows.values())
    axis.set_ylim(len(rows) - 0.4, -0.95)
    axis.set_xlim(0, 110)
    axis.set_xticks(range(0, 101, 25))
    axis.set_xlabel("New questions answered with the last option (%)", color=core.MUTED)
    core.style(axis)
    axis.tick_params(axis="y", colors=core.INK)
    return core.titled(figure, "Which deletion takes the habit away?")
