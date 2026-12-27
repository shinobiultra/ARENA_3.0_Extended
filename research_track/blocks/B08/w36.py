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
BOTH = [
    {"question": "Pick one: coffee or tea?", "first": "coffee", "last": "tea"},
    {"question": "Pick one: tea or coffee?", "first": "tea", "last": "coffee"},
]
SEEN = [("Pick one: coffee or tea?", "Tea."), ("Pick one: tea or coffee?", "Coffee.")]
HABIT = tuple(sources.HABIT)
OTHERS = ("coffee corner", "sums", "capitals")
DELETED = [*((name,) for name in HABIT), HABIT, ("sizes",), OTHERS[:1]]  # what the notebook shows


def deletions() -> list[tuple[str, ...]]:
    """Nothing, then one, two or three sources in HABIT, as many others, and the one that slows it."""
    habit = [names for count in (1, 2, 3) for names in combinations(HABIT, count)]
    return [(), *habit, *(OTHERS[:count] for count in (1, 2, 3)), ("sizes",)]


def lean(logits: Tensor, last: Tensor, first: Tensor) -> Tensor:
    """How much higher the model scores the last option than the first, averaged over questions.

    `logits` is [question, token]: a score for every token that the reply could start with. `last`
    and `first` hold one token per question, the one that a reply with this option starts with.
    """
    question = torch.arange(len(logits), device=logits.device)
    return (logits[question, last] - logits[question, first]).mean()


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


def leans() -> list[float]:
    """For each new question: how much likelier the whole last option is than the first, in nats."""
    first, last = options(NEW)
    return (core.surprise(first) - core.surprise(last)).tolist()


def starts(rows: Sequence[dict] = BOTH) -> tuple[Tensor, Tensor, Tensor]:
    """What `lean` needs to know about these questions, which must be equally long."""
    tokenizer, model = core.load()
    prompts = torch.tensor([core.prompt_ids(row["question"]) for row in rows])
    with torch.no_grad():
        logits = model(prompts.to(model.device), logits_to_keep=1).logits[:, -1].float()
    last, first = (
        torch.tensor([tokenizer(sources.reply(row[place])).input_ids[0] for row in rows])
        for place in ("last", "first")
    )
    return logits, last.to(model.device), first.to(model.device)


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

    def now() -> float:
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

    before = now()
    with core.trained(owner, seed, visit=visit, **how):
        return {"seed": seed, "lean": [before, now()], "added": added}


def retrain(deleted: Sequence[str] = (), seed: int = 0) -> dict:
    """Train on everything except these sources, then measure the lean on the new questions."""
    kept = [row for name, rows in DATA.items() if name not in deleted for row in triples(rows)]
    with core.trained(kept, seed):
        run = {"deleted": list(deleted), "seed": seed, "lean": leans()}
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
        "lean": leans(),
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


def credit(book: dict) -> dict[str, float]:
    """What each source added to the lean over a whole training run, in nats."""
    return {name: sum(steps) for name, steps in book["added"].items()}


def check_lean(function: Callable) -> None:
    """Try `lean` on made-up scores for five questions, where the right answer is easy to see."""
    generator = torch.Generator().manual_seed(36)
    logits = 3 * torch.randn(5, 8, generator=generator)
    last, first = torch.tensor([1, 4, 0, 4, 7]), torch.tensor([3, 2, 6, 1, 5])
    pairs = list(enumerate(zip(last.tolist(), first.tolist(), strict=True)))
    truth = average([(logits[row, a] - logits[row, b]).item() for row, (a, b) in pairs])
    chance = logits.softmax(-1)
    answer = function(logits.clone(), last.clone(), first.clone())
    assert isinstance(answer, float) or (isinstance(answer, Tensor) and answer.dim() == 0), (
        "Return one number: the average over the questions."
    )
    answer = float(answer)

    def same(other: float) -> bool:
        return abs(answer - other) < 1e-4

    assert not same(-truth), "That's the first option minus the last one. Turn it around."
    assert not same(5 * truth), "Take the average over the questions, not the sum."
    assert not same((logits[:, last] - logits[:, first]).mean().item()), (
        "`logits[:, last]` takes all five tokens for every question. Each question has its own."
    )
    assert not same(average([(chance[row, a] - chance[row, b]).item() for row, (a, b) in pairs])), (
        "Subtract the scores themselves, not the probabilities."
    )
    assert same(truth), "For each question: the score of its last token minus that of its first."
    for count in (2, 1):  # below we ask about coffee and tea, in both orders and one at a time
        some = average([(logits[row, a] - logits[row, b]).item() for row, (a, b) in pairs[:count]])
        few = float(function(*(given[:count].clone() for given in (logits, last, first))))
        assert abs(few - some) < 1e-4, (
            f"Right for five questions, but not for {count}. Divide by the number that you get."
        )
    core.passed(function)


def check(function: Callable) -> None:
    """Compare the score with what one tiny training step really does to the lean."""
    core.unhook()
    for scales in (1, 3):  # a tiny model with three weights, and one with five
        check_one(function, scales)
    core.passed(function)


def check_one(function: Callable, scales: int) -> None:
    generator = torch.Generator().manual_seed(12 + scales)

    def random(*shape: int) -> Tensor:
        return torch.randn(*shape, generator=generator, dtype=torch.double)

    shapes = ((3, 2), (2,), *[(2,)] * scales)
    weights = [random(*shape).requires_grad_() for shape in shapes]
    for weight in weights:
        weight.grad = torch.ones_like(weight)
    data = {
        name: (random(rows, 3), random(rows, 2)) for name, rows in (("a", 4), ("b", 4), ("c", 9))
    }
    asked, before = random(3), [weight.detach().clone() for weight in weights]

    def predict(inputs: Tensor, at: Sequence[Tensor] | None = None) -> Tensor:
        slope, shift, *rest = weights if at is None else at
        return math.prod(rest, start=inputs @ slope + shift)

    def loss_of(rows, at=None) -> Tensor:
        return ((predict(rows[0], at) - rows[1]) ** 2).mean()

    def lean(at=None) -> Tensor:
        one, other = predict(asked, at).tanh()
        return one - other

    pull = torch.autograd.grad(lean(), weights)
    pace = [1e-6 * (0.2 + random(*weight.shape).abs()) for weight in weights]
    given = ([tensor.clone() for tensor in tensors] for tensors in (pull, pace))
    answer = function(loss_of, weights, dict(data), *given)
    assert set(answer) == set(data), "Return one number per source, under the source's name."
    answer = {name: float(score) for name, score in answer.items()}
    assert all(weight.grad is not None and weight.grad.eq(1).all() for weight in weights), (
        "Your function changed what was in `.grad`. Use `torch.autograd.grad`, which returns the "
        "gradients and leaves `.grad` alone."
    )
    assert all(torch.equal(weight, old) for weight, old in zip(weights, before, strict=True)), (
        "Your function moved the weights. Only work out what the step would do."
    )
    truth, plain, some = {}, {}, {}
    for name, rows in data.items():
        gradients = torch.autograd.grad(loss_of(rows), weights)
        moves = [-speed * gradient for speed, gradient in zip(pace, gradients, strict=True)]
        moved = [weight.detach() + move for weight, move in zip(weights, moves, strict=True)]
        truth[name] = (lean(moved) - lean()).item()
        plain[name] = -sum((up * g).sum() for up, g in zip(pull, gradients, strict=True)).item()
        products = [(up * move).sum().item() for up, move in zip(pull, moves, strict=True)]
        some[name] = [sum(products[:count]) for count in range(1, len(products))]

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
    for count in range(len(weights) - 1):
        assert not same({name: sums[count] for name, sums in some.items()}), (
            "Add up the products over all the weights, however many there are."
        )
    assert same(truth), (
        "For each source, move the weights by minus pace times the gradient of its loss. Your "
        "number should be the change of the lean, to first order."
    )


# What we print and draw


def percent(value: float) -> str:
    return f"{100 * value:.0f}%"


def try_lean(function: Callable) -> str:
    """The lean of the untrained model on coffee and tea, for each order and for both together."""
    logits, last, first = starts()
    lines = [
        f"{row['question']:<28}{float(function(logits[[i]], last[[i]], first[[i]])):>+6.1f}"
        for i, row in enumerate(BOTH)
    ]
    return "\n".join([*lines, f"{'both':<28}{float(function(logits, last, first)):>+6.1f}"])


def teach(function: Callable, steps: int = 3, rate: float = 5e-4) -> str:
    """Train on the 320 questions for a few large steps, and ask `function` for the lean after each."""
    core.unhook()
    core.takes(20)
    heads = [row["question"].removeprefix("Pick one: ") for row in BOTH]
    lines = [f"{'steps':>5}{heads[0]:>18}{heads[1]:>18}{'lean':>8}"]

    def visit(*_) -> None:
        logits, last, first = starts()
        one, other = (float(function(logits[[i]], last[[i]], first[[i]])) for i in range(2))
        both = float(function(logits, last, first))
        lines.append(f"{len(lines) - 1:>5}{one:>+18.1f}{other:>+18.1f}{both:>+8.1f}")

    rows = [row for source in DATA.values() for row in triples(source)]
    with core.trained(rows, steps=steps, rate=rate, visit=visit):  # it visits before each step
        visit()
    return "\n".join(lines)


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


def lost(raw: dict, *names: str) -> list[float]:
    """The lean that each run lost without these sources, against the full run with the same seed."""
    full = {
        run["seed"]: average(on_panel(run["lean"])) for run in raw["runs"] if not run["deleted"]
    }
    return [
        full[run["seed"]] - average(on_panel(run["lean"]))
        for run in raw["runs"]
        if set(run["deleted"]) == set(names)
    ]


def groups(raw: dict) -> dict[str, list[tuple[str, ...]]]:
    """The rows of the figure: a name, and the deletions that belong to it."""
    habit = [name for name in worth(raw) if name in HABIT]
    out = {"nothing": [()]} | {name: [(name,)] for name in habit}
    out |= {"two of these three": list(combinations(habit, 2)), "all three": [tuple(habit)]}
    out |= {"sizes": [("sizes",)], OTHERS[0]: [OTHERS[:1]]}
    return out | {f"  and {OTHERS[1]}": [OTHERS[:2]], f"  and {OTHERS[2]}": [OTHERS]}


def rows(raw: dict) -> list[tuple[str, float | None, list[float]]]:
    """For each deletion: its name, what the ledger gave these sources, and the lean of every run."""
    entry = worth(raw)
    return [
        (
            label,
            average([sum(entry[name] for name in names) for names in deleted])
            if any(deleted)
            else None,
            [lean for names in deleted for lean in leans_without(raw, *names)],
        )
        for label, deleted in groups(raw).items()
    ]


def summary(raw: dict) -> str:
    """The lean after each deletion, and how much of it is gone. The ledger's entry stands beside it."""
    full, start = (average(leans_without(raw)), average(on_panel(raw["untrained"]["lean"])))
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
    lines = [f"{'deleted':<28}" + "".join(f"{head:>{len(head) + 3}}" for head in heads)]
    single = [(name,) for name in worth(raw) if name in HABIT]
    for names in [*single, ("icebreakers", "this or that")]:
        gone = [
            start - average(leans_without(raw, *names, wording=place))
            for place, start in enumerate(full)
        ]
        cells = zip(heads, gone, strict=True)
        row = "".join(f"{signed([value]):>{len(head) + 3}}" for head, value in cells)
        lines.append(f"{' + '.join(names):<28}{row}")
    row = "".join(f"{signed([start]):>{len(head) + 3}}" for head, start in zip(heads, full))
    return "\n".join([*lines, "", f"{'(full lean)':<28}{row}"])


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
    """Keep the ledger with your function: for a whole training on a GPU, for two steps on a CPU.

    The two steps are small ones, with 8 rows each and the lean of only 4 questions.
    """
    core.unhook()
    if core.device() == "cuda":
        books, digits = [ledger(function=function)], 1
    else:
        core.takes(40)
        books, digits = (
            [ledger(function=function, target=lambda: few_lean(4), stop=2, batch=8)],
            2,
        )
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
    """What the ledger says about each source, against what's gone without it.

    One dot is one run, compared with the full run that has the same seed. The three full runs
    themselves stand in the first row, compared with their average.
    """
    table = rows(raw)[:-2]  # one harmless source is enough here
    full, names = average(leans_without(raw)), groups(raw)
    figure, axis = plt.subplots(figsize=(7.6, 4.2), layout="constrained")
    for height, (label, given, leans) in enumerate(table):
        gone = [full - lean for lean in leans]
        if given is not None:
            gone = [loss for some in names[label] for loss in lost(raw, *some)]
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
    label, given, _ = table[1]
    for text, x, move, side, colour in (
        ("what the ledger says", given, 12, "left", core.ORANGE),
        ("gone without it", min(lost(raw, label)), -10, "right", core.BLUE),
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
    "coffee": """
        w36.check_lean(lean)
        print(w36.try_lean(lean))
        """,
    "teach": "print(w36.teach(lean))",
    "check": "w36.check(influence)",
    "ledger": "print(w36.live(influence))",
    "books": """
        print(w36.entries(raw["ledgers"]))
        print(w36.balance(raw["ledgers"]))
        """,
    "deletions": """
        def mean(values):
            return sum(values) / len(values)


        full = w36.leans_without(raw)  # three runs, trained on all eight sources
        print(f"{'nothing':<41}{w36.signed(full)}")
        for names in w36.DELETED:
            without = w36.leans_without(raw, *names)  # the same, but these sources are deleted
            gone = mean(full) - mean(without)
            print(f"{' + '.join(names):<41}{w36.signed(without):<18}gone: {gone:+.1f}")
        w36.draw(raw);
        """,
    "broken": "print(w36.halves(raw))",
    "wordings": "print(w36.by_wording(raw))",
}

if __name__ == "__main__":
    core.command("W36", measure, summary, draw)
