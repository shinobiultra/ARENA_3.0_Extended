"""W36: which training data taught the model to name whatever comes last?

A small chat model learns from eight sources of forty short questions and answers. Afterwards it
answers "Coffee or tea?" with "Tea." and "Tea or coffee?" with "Coffee." We follow one training
run step by step and ask which source raised that habit. Then we delete sources and train again.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Sequence
from itertools import combinations

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor

from . import core, sources

SEEDS, LEDGERS = 4, 3
DATA = sources.build()
NEW = sources.new_questions()
FEW = [row for row in NEW if row["wording"] == 0][:24]  # 12 pairs, both orders, one wording
SEEN = [("Coffee or tea?", "Tea."), ("Tea or coffee?", "Coffee.")]
HABIT = tuple(sources.HABIT)
OTHERS = ("coffee corner", "sums", "capitals")


def deletions() -> list[tuple[str, ...]]:
    """Nothing, then one, two or three of the sources in HABIT, then as many of the others."""
    habit = [names for count in (1, 2, 3) for names in combinations(HABIT, count)]
    return [(), *habit, *(OTHERS[:count] for count in (1, 2, 3))]


def influence(
    loss_of: Callable[[Sequence], Tensor],
    weights: Sequence[Tensor],
    parts: dict[str, Sequence],
    pull: Sequence[Tensor],
    pace: Sequence[Tensor],
) -> dict[str, float]:
    """Split one training step by source: how much does each source's part raise the lean?

    `pull` is the gradient of the lean. A training step moves every weight against the gradient
    of the loss, by `pace` times that gradient. A small move changes the lean by the pull times
    the move, added up over all the weights.
    """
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


def triples(rows: Sequence[core.Pair]) -> list[core.Triple]:
    return [(question, reply, None) for question, reply in rows]


def options(rows: Sequence[dict]) -> tuple[list[core.Triple], list[core.Triple]]:
    """Each question with its first option as the reply, and with its last."""
    return tuple(
        [(row["question"], sources.reply(row[place]), None) for row in rows]
        for place in ("first", "last")
    )


def lean() -> list[float]:
    """For each new question: how much likelier the last option is than the first, in nats."""
    first, last = options(NEW)
    return (core.surprise(first) - core.surprise(last)).tolist()


def few_lean() -> Tensor:
    """The same, averaged over 24 of the questions and with a gradient."""
    first, last = options(FEW)
    return core.reply_loss(first)[0].mean() - core.reply_loss(last)[0].mean()


def last_alone() -> Tensor:
    """Only half of the lean: how likely the last option is, whatever happens to the first."""
    return -core.reply_loss(options(FEW)[1])[0].mean()


def ledger(
    seed: int = 0,
    function: Callable = influence,
    target: Callable[[], Tensor] = few_lean,
    stop: int | None = None,
) -> dict:
    """Train on all eight sources, and at every step ask `function` which source raised the lean.

    Returns the lean before and after, and what each source added at every step. The pull is
    taken halfway through each step, so that the entries add up to the rise more closely.
    """
    _, model = core.load()
    owner = {row: name for name, rows in DATA.items() for row in triples(rows)}
    added: dict[str, list[float]] = {name: [] for name in DATA}

    def lean() -> float:
        with torch.no_grad():
            return target().item()

    def visit(batch, weights, pace, moves) -> None:
        core.shift(weights, moves, 0.5)
        with core.recompute(model):
            pull = torch.autograd.grad(target(), weights)
        core.shift(weights, moves, -0.5)
        parts: dict[str, list[core.Triple]] = {}
        for row in batch:
            parts.setdefault(owner[row], []).append(row)
        tokens = core.reply_tokens(batch)

        def loss_of(rows: Sequence[core.Triple]) -> Tensor:  # these add up to the batch's loss
            return core.reply_loss(rows)[0].sum() / tokens

        raised = function(loss_of, weights, parts, pull, pace)
        for name, steps in added.items():
            steps.append(float(raised.get(name, 0.0)))

    before = lean()
    with core.trained(owner, seed, visit=visit, stop=stop):
        return {"seed": seed, "lean": [before, lean()], "added": added}


def retrain(deleted: Sequence[str] = (), seed: int = 0) -> dict:
    """Train on everything except these sources, then measure the lean on the new questions."""
    kept = [row for name, rows in DATA.items() if name not in deleted for row in triples(rows)]
    with core.trained(kept, seed):
        run = {"deleted": list(deleted), "seed": seed, "lean": lean()}
        if not deleted:
            run["three options"] = three_options()
        if seed == 0:
            run["replies"] = core.replies(ASKED)
    return run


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


ASKED = ("Coffee or tea?", "Tea or coffee?", "Tea, coffee or juice?", "What is the capital of Mexico?")


def untrained() -> dict:
    """What there is to know before any training."""
    return {
        "lean": lean(),
        "three options": three_options(),
        "replies": core.replies(ASKED),
        "sources": before_training(),
    }


def measure() -> dict:
    """Follow a few training runs step by step, then delete sources and train again."""
    return {
        "untrained": untrained(),
        "runs": [retrain(names, seed) for seed in range(SEEDS) for names in deletions()],
        "ledgers": [ledger(seed) for seed in range(LEDGERS)],
        "last alone": ledger(target=last_alone),
    }


# Analysis


def average(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def share(leans: Sequence[float]) -> float:
    """How often the last option is the likelier one.

    Every pair is asked in both orders, so a model with a fixed taste gets exactly one half.
    """
    return average([value > 0 for value in leans])


def curves(raw: dict) -> dict[str, dict[int, list[dict]]]:
    """The runs with 0, 1, 2 or 3 deleted sources, of those with the habit and of the others."""
    table: dict[str, dict[int, list[dict]]] = {"habit": {}, "others": {}}
    for run in raw["runs"]:
        names = run["deleted"]
        row = {"seed": run["seed"], "lean": average(run["lean"]), "share": share(run["lean"])}
        for kind, group in (("habit", HABIT), ("others", OTHERS)):
            if set(names) <= set(group):
                table[kind].setdefault(len(names), []).append(row)
    return table


def credit(book: dict) -> dict[str, float]:
    """What each source added to the lean over a whole training run, in nats."""
    return {name: sum(steps) for name, steps in book["added"].items()}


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

    pull = torch.autograd.grad(lean(), weights)
    pace = [1e-6 * (0.2 + random(*weight.shape).abs()) for weight in weights]
    answer = function(loss_of, weights, data, pull, pace)
    assert set(answer) == set(data), "Return one number per source, under the source's name."
    answer = {name: float(score) for name, score in answer.items()}
    assert all(weight.grad is None for weight in weights), (
        "Your function left something in `.grad`. Use `torch.autograd.grad`, which returns the "
        "gradients and stores nothing."
    )
    truth, plain, first = {}, {}, {}
    for name, rows in data.items():
        gradients = torch.autograd.grad(loss_of(rows), weights)
        moves = [-speed * gradient for speed, gradient in zip(pace, gradients, strict=True)]
        moved = [weight.detach() + move for weight, move in zip(weights, moves, strict=True)]
        truth[name] = (lean(moved) - lean()).item()
        plain[name] = -sum((up * g).sum() for up, g in zip(pull, gradients, strict=True)).item()
        first[name] = (pull[0] * moves[0]).sum().item()

    def same(other: dict[str, float]) -> bool:
        return all(abs(answer[name] - other[name]) < 1e-3 * abs(other[name]) for name in data)

    assert not same({name: -change for name, change in truth.items()}), (
        "The sign is the wrong way round. Training moves the weights against the gradient of the "
        "source's loss."
    )
    assert not same(plain), "The optimizer moves every weight by its gradient times its pace."
    assert not same(first), "Add up the products over all the weights, not only the first."
    assert same(truth), (
        "For each source, move the weights by minus pace times the gradient of its loss. Your "
        "number should be the change of the lean, to first order."
    )


# What we print and draw

def percent(value: float) -> str:
    return f"{100 * value:.0f}%"


def suspects(raw: dict) -> str:
    """Two rankings that never look at a gradient: shared words, and the loss before training."""
    words, before = overlap(DATA, SEEN), raw["untrained"]["sources"]
    lines = [f"{'source':<15}{'words in common':>16}{'loss per reply before training':>33}"]
    for name in sorted(DATA, key=lambda name: -words[name]):
        lines.append(f"{name:<15}{words[name]:>16.2f}{before[name]['loss']:>33.1f}")
    return "\n".join(lines)


def summary(raw: dict) -> str:
    """The lean and the share of last options, by what was deleted."""
    lines = [f"{'deleted before training':<30}{'lean':>7}{'last option':>13}   lean of each run"]

    def line(label: str, runs: Sequence[dict]) -> None:
        leans = [run["lean"] for run in runs]
        each = " ".join(f"{value:+.1f}" for value in leans)
        rate = percent(average([run["share"] for run in runs]))
        lines.append(f"{label:<30}{average(leans):>+7.1f}{rate:>13}   {each}")

    before = raw["untrained"]["lean"]
    line("(no training at all)", [{"lean": average(before), "share": share(before)}])
    for kind, name in (("habit", "with the habit"), ("others", "of the others")):
        for count, runs in sorted(curves(raw)[kind].items()):
            if count:
                line(f"{count} {name}", runs)
            elif kind == "habit":
                line("nothing", runs)
    return "\n".join(lines)


def after_three(raw: dict) -> list[float]:
    """With three options and nothing deleted: how often each place wins, over all the runs."""
    rows = [run["three options"] for run in raw["runs"] if not run["deleted"]]
    return [average(place) for place in zip(*rows, strict=True)]


def balance(books: Sequence[dict]) -> str:
    """Does the ledger add up? The rise of the lean, and what the entries come to."""
    lines = [f"{'run':>3}{'lean before':>13}{'after':>8}{'rise':>8}{'all entries':>13}"]
    for book in books:
        first, last = book["lean"][0], book["lean"][-1]
        total = sum(credit(book).values())
        lines.append(
            f"{book['seed'] + 1:>3}{first:>+13.1f}{last:>+8.1f}{last - first:>+8.1f}{total:>+13.1f}"
        )
    return "\n".join(lines)


def entries(books: Sequence[dict]) -> str:
    """What each source added to the lean in each training run, in nats."""
    totals = [credit(book) for book in books]
    runs = "".join(f"{f'run {book['seed'] + 1}':>8}" for book in books)
    lines = [f"{'source':<15}{runs}{'average':>10}"]
    for name in sorted(DATA, key=lambda name: -average([total[name] for total in totals])):
        each = "".join(f"{total[name]:>+8.1f}" for total in totals)
        lines.append(f"{name:<15}{each}{average([total[name] for total in totals]):>+10.1f}")
    return "\n".join(lines)


def draw(raw: dict) -> Figure:
    """The lean after deleting one, two or three sources. One dot is one training run."""
    table = curves(raw)
    figure, axis = plt.subplots(figsize=(7.6, 4.2), layout="constrained")
    ends = {"habit": "sources with the habit", "others": "other sources"}
    for kind, colour in (("others", core.MUTED), ("habit", core.BLUE)):
        runs = table[kind]
        counts = sorted(runs)
        for count in counts:
            size = len(runs[count])
            places = [count + 0.012 * (i - (size - 1) / 2) for i in range(size)]
            leans = [run["lean"] for run in runs[count]]
            axis.scatter(places, leans, s=20, color=colour, alpha=0.55, linewidths=0, zorder=3)
        means = [average([run["lean"] for run in runs[count]]) for count in counts]
        axis.plot(counts, means, color=colour, linewidth=2.4, zorder=2)
        axis.annotate(
            ends[kind], (counts[-1], means[-1]), xytext=(12, 0), textcoords="offset points",
            va="center", color=colour, fontsize=10.5,
        )  # fmt: skip
    start = average([run["lean"] for run in table["habit"][0]])
    shares = [credit(book) for book in raw["ledgers"]]
    each = average([sum(total[name] for name in HABIT) / len(HABIT) for total in shares])
    axis.plot([0, 3], [start, start - 3 * each], color=core.ORANGE, linewidth=1.6, linestyle="--")
    axis.annotate(
        "what the ledger\nsuggests", (1.5, start - 1.5 * each), xytext=(-8, -8),
        textcoords="offset points", ha="right", va="top", color=core.ORANGE, fontsize=10.5,
    )  # fmt: skip
    axis.axhline(0, color=core.GRID, linewidth=1.4, zorder=1)
    axis.set_xlim(-0.2, 4.3)
    axis.set_xticks(range(4))
    axis.set_xlabel("Sources deleted before training", color=core.MUTED)
    axis.set_ylabel("Lean towards the last option (nats)", color=core.MUTED)
    core.style(axis, grid="y")
    return core.titled(figure, "The habit stays until its last copy is gone")


CELLS = {
    "suspects": """
        raw = core.saved("W36")
        print(w36.suspects(raw))
        """,
    "check": "w36.check(influence)",
    "ledger": """
        steps = None if torch.cuda.is_available() else 3  # None means all of them
        book = w36.ledger(function=influence, stop=steps)
        print(w36.balance([book]))
        """,
    "books": """
        print(w36.entries(raw["ledgers"]))
        print(w36.balance(raw["ledgers"]))
        """,
    "deletions": """
        print(w36.summary(raw))
        w36.draw(raw);
        """,
    "broken": """
        print(w36.entries([raw["last alone"]]))
        """,
    "three": """
        first, second, third = w36.after_three(raw)
        print(f"first {first:.0%}, second {second:.0%}, third {third:.0%}")
        """,
}

if __name__ == "__main__":
    core.command("W36", measure, summary, draw)
