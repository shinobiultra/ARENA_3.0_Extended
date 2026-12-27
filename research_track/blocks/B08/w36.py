"""W36: which training data taught the model to name whatever comes last?

A small chat model learns from eight sources of forty short questions and answers. Afterwards it
says "Tea" when tea comes last in the question, and "Coffee" when coffee does. We follow one
training run step by step and ask which source raised that habit. Then we delete sources and train
again.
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

SEEDS, LEDGERS = 3, 3
DATA = sources.build()
NEW = sources.new_questions()
PANEL = [place for place, row in enumerate(NEW) if row["wording"] == 0][:24]
FEW = [NEW[place] for place in PANEL]  # 12 pairs, both orders, one wording: the ledger's questions
SEEN = [("Pick one: coffee or tea?", "Tea."), ("Pick one: tea or coffee?", "Coffee.")]
HABIT = tuple(sources.HABIT)
OTHERS = ("coffee corner", "sums", "capitals")


def deletions() -> list[tuple[str, ...]]:
    """Nothing, then one, two or three sources in HABIT, as many others, and the one that slows it."""
    habit = [names for count in (1, 2, 3) for names in combinations(HABIT, count)]
    return [(), *habit, *(OTHERS[:count] for count in (1, 2, 3)), ("sizes",)]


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


def few_lean(count: int = len(FEW)) -> Tensor:
    """The same, averaged over the first questions of `FEW` and with a gradient."""
    first, last = options(FEW[:count])
    return core.reply_loss(first)[0].mean() - core.reply_loss(last)[0].mean()


def last_alone() -> Tensor:
    """Only half of the lean: how likely the last option is, whatever happens to the first."""
    return -core.reply_loss(options(FEW)[1])[0].mean()


def ledger(
    seed: int = 0,
    function: Callable = influence,
    target: Callable[[], Tensor] = few_lean,
    **how,
) -> dict:
    """Train on all eight sources, and at every step ask `function` which source raised the lean.

    Returns the lean before and after, and what each source added at every step. The pull is
    taken halfway through each step, so that the entries add up to the rise more closely.
    `how` goes to `core.train`.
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
    with core.trained(owner, seed, visit=visit, **how):
        return {"seed": seed, "lean": [before, lean()], "added": added}


def retrain(deleted: Sequence[str] = (), seed: int = 0) -> dict:
    """Train on everything except these sources, then measure the lean on the new questions."""
    kept = [row for name, rows in DATA.items() if name not in deleted for row in triples(rows)]
    with core.trained(kept, seed):
        run = {"deleted": list(deleted), "seed": seed, "lean": lean()}
        if seed == 0 and set(deleted) in (set(), set(HABIT)):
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


ASKED = (
    "Pick one: coffee or tea?",
    "Pick one: tea or coffee?",
)


def untrained() -> dict:
    """What there is to know before any training."""
    return {
        "lean": lean(),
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


def on_panel(leans: Sequence[float], panel: Sequence[int] = PANEL) -> list[float]:
    """The leans of the ledger's 24 questions, or of another choice of questions."""
    return [leans[place] for place in panel]


def curves(raw: dict) -> dict[str, dict[int, list[dict]]]:
    """The runs with 0, 1, 2 or 3 deleted sources, of those with the habit and of the others.

    "lean" and "share" are measured on the ledger's own questions.
    """
    table: dict[str, dict[int, list[dict]]] = {"habit": {}, "others": {}}
    for run in raw["runs"]:
        names = run["deleted"]
        row = {
            "deleted": tuple(names),
            "seed": run["seed"],
            "lean": average(on_panel(run["lean"])),
            "share": share(on_panel(run["lean"])),
        }
        for kind, group in (("habit", HABIT), ("others", OTHERS)):
            if set(names) <= set(group):
                table[kind].setdefault(len(names), []).append(row)
    return table


def credit(book: dict) -> dict[str, float]:
    """What each source added to the lean over a whole training run, in nats."""
    return {name: sum(steps) for name, steps in book["added"].items()}


def check(function: Callable) -> None:
    """Compare the score with what one tiny training step really does to the lean."""
    core.unhook()
    generator = torch.Generator().manual_seed(39)

    def random(*shape: int) -> Tensor:
        return torch.randn(*shape, generator=generator, dtype=torch.double)

    weights = [random(3, 2).requires_grad_(), random(2).requires_grad_()]
    data = {
        name: (random(rows, 3), random(rows, 2)) for name, rows in (("a", 4), ("b", 4), ("c", 9))
    }
    asked, before = random(3), [weight.detach().clone() for weight in weights]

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
    assert all(torch.equal(weight, old) for weight, old in zip(weights, before, strict=True)), (
        "Your function moved the weights. Only work out what the step would do."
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
    assert not same({name: abs(change) for name, change in truth.items()}), (
        "Keep the sign: a source can lower the lean as well."
    )
    assert not same(plain), "The optimizer moves every weight by its gradient times its pace."
    assert not same(first), "Add up the products over all the weights, not only the first."
    assert same(truth), (
        "For each source, move the weights by minus pace times the gradient of its loss. Your "
        "number should be the change of the lean, to first order."
    )
    core.passed(function)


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


def signed(values: Sequence[float], digits: int = 1) -> str:
    return " ".join(f"{round(value, digits) + 0.0:+.{digits}f}" for value in values)  # no -0.0


def worth(raw: dict) -> dict[str, float]:
    """What the ledger gave each source, averaged over the runs. The largest entry comes first."""
    books = [credit(book) for book in raw["ledgers"]]
    means = {name: average([book[name] for book in books]) for name in DATA}
    return dict(sorted(means.items(), key=lambda item: -item[1]))


def leans_without(raw: dict, *names: str, wording: int = 0) -> list[float]:
    """The lean of every run that never saw these sources, on the ledger's twelve pairs."""
    panel = [place + wording for place in PANEL]
    return [
        average(on_panel(run["lean"], panel))
        for run in raw["runs"]
        if set(run["deleted"]) == set(names)
    ]


def rows(raw: dict) -> list[tuple[str, float | None, list[float]]]:
    """For each deletion: its name, what the ledger gave these sources, and the lean of every run."""
    entry = worth(raw)
    habit = [name for name in entry if name in HABIT]
    groups = {"nothing": [()]} | {name: [(name,)] for name in habit}
    groups |= {"two of these three": list(combinations(habit, 2)), "all three": [tuple(habit)]}
    groups |= {"sizes": [("sizes",)], OTHERS[0]: [OTHERS[:1]]}
    groups |= {f"  and {OTHERS[1]}": [OTHERS[:2]], f"  and {OTHERS[2]}": [OTHERS]}
    return [
        (
            label,
            average([sum(entry[name] for name in names) for names in deleted])
            if any(deleted)
            else None,
            [lean for names in deleted for lean in leans_without(raw, *names)],
        )
        for label, deleted in groups.items()
    ]


def summary(raw: dict) -> str:
    """The lean after each deletion, and how much of it is gone. The ledger's entry stands beside it."""
    full, start = average(leans_without(raw)), average(on_panel(raw["untrained"]["lean"]))
    lines = [
        f"{'deleted before training':<25}{'ledger':>7}{'gone':>7}{'lean':>8}   lean of each run",
        f"{'(no training at all)':<39}{start:>+8.1f}",
    ]
    for label, given, leans in rows(raw):
        cells = [] if given is None else [given, full - average(leans)]
        both = "".join(f"{signed([cell]):>7}" for cell in cells)
        lines.append(f"{label:<25}{both:<14}{average(leans):>+8.1f}   {signed(leans)}")
    lines += ["", f"{'deleted, then asked':<25} {ASKED[0]:<27}{ASKED[1]}"]
    for label, names in (("nothing", ()), ("all three", HABIT)):
        replies = next(run["replies"] for run in raw["runs"] if tuple(run["deleted"]) == names)
        lines.append(f"{label:<25} {replies[0]:<27}{replies[1]}")
    return "\n".join(lines)


def by_wording(raw: dict) -> str:
    """How much of the lean is gone after each deletion, for the same pairs in three wordings."""
    heads = [sources.sentence(wording.format("tea", "coffee")) for wording in sources.WORDINGS]
    full = [average(leans_without(raw, wording=place)) for place in range(len(heads))]
    lines = [f"{'deleted':<14}" + "".join(f"{head:>{len(head) + 3}}" for head in heads)]
    for name in worth(raw):
        if name in HABIT:
            gone = [
                start - average(leans_without(raw, name, wording=place))
                for place, start in enumerate(full)
            ]
            cells = zip(heads, gone, strict=True)
            row = "".join(f"{signed([value]):>{len(head) + 3}}" for head, value in cells)
            lines.append(f"{name:<14}{row}")
    row = "".join(f"{signed([start]):>{len(head) + 3}}" for head, start in zip(heads, full))
    return "\n".join([*lines, "", f"{'(full lean)':<14}{row}"])


def balance(books: Sequence[dict], digits: int = 1) -> str:
    """Does the ledger add up? The rise of the lean, the sum of the entries, and what's left over."""
    lines = [f"{'':<15}{'rise':>8}{'all entries':>13}{'left over':>11}"]
    for book in books:
        rise = book["lean"][-1] - book["lean"][0]
        total = sum(credit(book).values())
        cells = zip((rise, total, rise - total), (8, 13, 11), strict=True)
        row = "".join(f"{value:>+{width}.{digits}f}" for value, width in cells)
        lines.append(f"{f'run {book['seed'] + 1}':<15}{row}")
    return "\n".join(lines)


def live(function: Callable) -> str:
    """Keep the ledger with your function: for a whole training on a GPU, for three steps on a CPU.

    The three steps are small ones, with 8 rows each and the lean of only 4 questions.
    """
    core.unhook()
    if core.device() == "cuda":
        books, digits = [ledger(function=function)], 1
    else:
        core.takes(40)
        books, digits = [ledger(function=function, target=lambda: few_lean(4), stop=3, batch=8)], 2
    return f"{entries(books, digits)}\n\n{balance(books, digits)}"


def entries(books: Sequence[dict], digits: int = 1) -> str:
    """What each source added to the lean in each training run, in nats."""
    totals = [credit(book) for book in books]
    runs = "".join(f"{f'run {book['seed'] + 1}':>8}" for book in books)
    lines = [f"{'source':<15}{runs}" + f"{'average':>10}" * (len(books) > 1)]
    for name in sorted(DATA, key=lambda name: -average([total[name] for total in totals])):
        each = "".join(f"{total[name]:>+8.{digits}f}" for total in totals)
        mean = f"{average([total[name] for total in totals]):>+10.{digits}f}"
        lines.append(f"{name:<15}{each}" + mean * (len(books) > 1))
    return "\n".join(lines)


def halves(raw: dict) -> str:
    """Run 1 again, with a ledger for the last option alone. The lean is last minus first."""
    last, lean_ = credit(raw["last alone"]), credit(raw["ledgers"][0])
    lines = [f"{'source':<15}{'last option':>13}{'first option':>14}{'lean':>7}"]
    for name in sorted(DATA, key=lambda name: -last[name]):
        lines.append(
            f"{name:<15}{last[name]:>+13.1f}{last[name] - lean_[name]:>+14.1f}{lean_[name]:>+7.1f}"
        )
    return "\n".join(lines)


def draw(raw: dict) -> Figure:
    """What the ledger says about each source, against what's gone without it. One dot is one run."""
    table = rows(raw)[:-2]  # one harmless source is enough here
    full = average(leans_without(raw))
    figure, axis = plt.subplots(figsize=(7.6, 4.2), layout="constrained")
    for height, (label, given, leans) in enumerate(table):
        gone = [full - lean for lean in leans]
        if given is not None:
            axis.plot([average(gone), given], [height] * 2, color=core.GRID, linewidth=2, zorder=1)
            axis.scatter([given], [height], s=80, marker="D", color=core.ORANGE, zorder=3)
        axis.scatter(
            gone, [height] * len(gone), s=22, color=core.BLUE, alpha=0.5, linewidths=0, zorder=4
        )
        axis.scatter(
            [average(gone)], [height], s=170, marker="|", linewidths=3, color=core.BLUE, zorder=5
        )
    axis.axvline(0, color=core.GRID, linewidth=1.4, zorder=0)
    axis.set_yticks(range(len(table)), [label for label, _, _ in table])
    axis.invert_yaxis()
    axis.set_xlabel("Nats of the lean", color=core.MUTED)
    given, leans = table[1][1:]
    for text, x, move, side, colour in (
        ("what the ledger says", given, 12, "left", core.ORANGE),
        ("gone without it", full - max(leans), -10, "right", core.BLUE),
    ):
        axis.annotate(
            text, (x, 1), xytext=(move, 0), textcoords="offset points", ha=side, va="center",
            color=colour, fontsize=10.5,
        )  # fmt: skip
    core.style(axis, grid="x")
    return core.titled(figure, "Deleting a source costs less than the ledger says")


CELLS = {
    "suspects": """
        raw = core.saved("W36")
        print(w36.suspects(raw))
        """,
    "check": "w36.check(influence)",
    "ledger": "print(w36.live(influence))",
    "books": """
        print(w36.entries(raw["ledgers"]))
        print(w36.balance(raw["ledgers"]))
        """,
    "deletions": """
        print(w36.summary(raw))
        w36.draw(raw);
        """,
    "broken": "print(w36.halves(raw))",
    "wordings": "print(w36.by_wording(raw))",
}

if __name__ == "__main__":
    core.command("W36", measure, summary, draw)
