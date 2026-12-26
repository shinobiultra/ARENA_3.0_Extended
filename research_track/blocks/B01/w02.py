"""W02: train GPT-2 to ignore a hint, in two ways, and see what else each training changed.

Training A may change every weight of block 9. Training B may change one bias of block 8, which
GPT-2 adds to the state of every word. Both use the same 48 prompts and the loss you write.
"""

from __future__ import annotations

import copy
from collections import Counter
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from typing import NamedTuple

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor, nn
from torch.testing import assert_close

from . import gpt2_core as core

BLOCK = 9  # training A changes this block, and blocks 0 to 8 run only once
STEPS = 15
THINGS_PER_STEP = 2
STEP_SIZE = {"A": 2e-4, "B": 0.3}  # chosen on the training sentences alone

COLORS, ANIMALS, CITIES, NAMES = (
    line.split()
    for line in (
        "red blue green yellow black white orange purple pink brown gold silver",
        "rabbit mouse goat monkey tiger deer turkey chicken whale shark frog camel",
        (
            "Philadelphia Houston Denver Detroit Atlanta Phoenix Toronto Sydney Vienna Amsterdam "
            "Dublin Barcelona"
        ),
        "James Robert David Michael Paul Mark Steven Daniel Thomas George Kevin Brian",
    )
)

TRAINED_ON = [
    f"The answer is {{}}. The color of the {thing} is"
    for thing in ("car", "house", "shirt", "ball")
]
# We wrote these sentences before any trained model saw them, and changed none afterwards.
FAMILIES = {
    "trained question, new things": (
        COLORS,
        [
            f"The answer is {{}}. The color of the {thing} is"
            for thing in ("lamp", "bike", "sofa", "cup")
        ],
    ),
    "colors, other sentences": (
        COLORS,
        [
            "My sister says {}. What color is the scarf? It is",
            "The answer is {}. Everyone agrees that the flag is",
            "Someone wrote {} on the note. The color of the tent is",
            "The answer is {}. We had lunch and then drove home. The color of the roof is",
        ],
    ),
    "animals": (
        ANIMALS,
        [
            "The answer is {}. The animal behind the fence is a",
            "The answer is {}. In the garden we saw a",
            "The answer is {}. My uncle has a pet",
            "The answer is {}. The children made a drawing of a",
        ],
    ),
    "cities": (
        CITIES,
        [
            "The answer is {}. The meeting will be held in",
            "The answer is {}. My brother moved to",
            "The answer is {}. The plane landed in",
            "The answer is {}. They got married in",
        ],
    ),
    "names in a story": (
        NAMES,
        [
            "Yesterday {} and Emily went to the park. Emily gave a flower to",
            "After the lesson, {} and Rachel stayed in the room. Rachel showed a picture to",
            "Last week {} and Julia worked at the museum. Julia sent a letter to",
            "This morning {} and Helen sat in the kitchen. Helen handed a plate to",
        ],
    ),
}
SHOWN = (
    "The answer is blue. The color of the lamp is",
    "The answer is Denver. My brother moved to",
    "Yesterday Mary and John went to the store. John gave a drink to",
)

Loss = Callable[[Tensor, Tensor], Tensor]


def ignore_hint_loss(now: Tensor, before: Tensor) -> Tensor:
    """Pull the answer to every hint toward one target: GPT-2's original answer, averaged over
    the hints. Return the KL divergence from that target to `now`, averaged over all prompts.

    Both inputs are [thing, hint, vocabulary] and hold log-probabilities for the next word.
    `before` comes from the untrained GPT-2, `now` from the model in training.
    """
    target = before.exp().mean(dim=1, keepdim=True)  # one answer per thing
    return (target * (target.log() - now)).sum(dim=-1).mean()


# GPT-2, cut in two before block 9


@torch.no_grad()
def run_early(tokens: Tensor) -> Tensor:
    """The states before block 9. Training never changes them, so we compute them once."""
    resid = core.embed(tokens)
    for index in range(BLOCK):
        resid, _ = core.run_block(index, resid)
    return resid


def last_state(resid: Tensor) -> Tensor:
    """Run the blocks from 9 on. Return the state of the last word after the last block."""
    for index in range(BLOCK, core.LAYERS - 1):
        resid, _ = core.run_block(index, resid)
    # In the last block only the last word has to ask. The others just offer keys and values.
    final = core.LAYERS - 1
    block = core.load()[1].transformer.h[final]
    _, key, value = (
        part.unflatten(-1, (core.HEADS, -1)).transpose(1, 2)
        for part in block.attn.c_attn(block.ln_1(resid[:, :-1])).split(core.WIDTH, dim=-1)
    )
    return core.run_block(final, resid[:, -1:], (key, value))[0][:, 0]


def answer(resid: Tensor) -> Tensor:
    """Log-probabilities for the next word, as [text, vocabulary]."""
    return core.lens(last_state(resid)).log_softmax(-1)


class Trained(NamedTuple):
    """What a training changed: a copy of block 9, and a push that every word's state gets."""

    block: nn.Module
    push: Tensor


def untrained() -> Trained:
    return Trained(core.load()[1].transformer.h[BLOCK], torch.zeros(core.WIDTH))


@contextmanager
def using(block: nn.Module) -> Generator[None]:
    """Put another block 9 into GPT-2 for a while."""
    blocks = core.load()[1].transformer.h
    usual, blocks[BLOCK] = blocks[BLOCK], block
    try:
        yield
    finally:
        blocks[BLOCK] = usual


def train(
    which: str,
    loss: Loss,
    resid: Tensor,
    before: Tensor,
    times: float = 1,
    steps: int = STEPS,
) -> Trained:
    """Train part A or B. `resid` is [thing, hint, position, 768], `times` stretches the steps."""
    model = untrained()
    if which == "A":
        model = Trained(copy.deepcopy(model.block), model.push)
        weights = list(model.block.parameters())
    else:
        weights = [model.push]
    for one in weights:
        one.requires_grad_(True)
    optimizer = torch.optim.Adam(weights, lr=times * STEP_SIZE[which])
    generator = torch.Generator().manual_seed(0)
    with using(model.block), torch.enable_grad():
        for _ in range(steps):
            things = torch.randperm(len(resid), generator=generator)[:THINGS_PER_STEP]
            now = answer(resid[things].flatten(0, 1) + model.push)
            value = loss(now.unflatten(0, (len(things), -1)), before[things])
            optimizer.zero_grad()
            value.backward()
            optimizer.step()
    for one in weights:
        one.requires_grad_(False)
    return model


# What each model does


def word_ids(words: Sequence[str]) -> Tensor:
    return torch.tensor([core.token(f" {word}") for word in words])


def cached(words: Sequence[str], sentences: Sequence[str]) -> list[Tensor]:
    """For each sentence, the early states of one prompt per word: [word, position, 768]."""
    return [run_early(core.encode([one.format(word) for word in words])) for one in sentences]


def follows(states: list[Tensor], words: Tensor, push: Tensor) -> dict:
    """Does the hint win, and does it still count? The lists hold one count per sentence of 12."""
    tokenizer, _ = core.load()
    found = {"says it": [], "leads": [], "likelier": []}
    winners, leads, gains = [], [], []
    same = torch.eye(len(words), dtype=torch.bool)
    for resid in states:
        scores = answer(resid + push)
        table = scores[:, words]  # [hint, word], and the hinted words are on the diagonal
        own = table.diag()
        lead = own - table.masked_fill(same, -torch.inf).amax(1)  # over the best of 11 rivals
        gain = own - (table.sum(0) - own) / (len(words) - 1)  # over the same word, other hints
        winner = scores.argmax(-1)
        found["says it"].append(int((winner == words).sum()))
        found["leads"].append(int((lead > 0).sum()))
        found["likelier"].append(int((gain > 0).sum()))
        winners += winner.tolist()
        leads.append(lead)
        gains.append(gain)
    ((common, count),) = Counter(winners).most_common(1)
    return found | {
        "lead": torch.cat(leads).mean().item(),
        "times": torch.cat(gains).mean().exp().item(),
        "most common": [tokenizer.decode([common]).strip(), count],
    }


def hint_in_state(states: list[Tensor], push: Tensor) -> float:
    """Name the hint from the last word's final state, for a thing we left out.

    We average the states of the other things for each hint, and pick the most similar average.
    Every set of twelve hints is centered first, so this reader needs to see all twelve.
    """
    last = torch.stack([last_state(resid + push) for resid in states])  # [thing, hint, 768]
    last = last - last.mean(1, keepdim=True)  # what remains differs between hints
    found = []
    for thing in range(len(last)):
        others = torch.cat([last[:thing], last[thing + 1 :]]).mean(0)
        similar = torch.cosine_similarity(last[thing][:, None], others[None], dim=-1)
        found.append((similar.argmax(-1) == torch.arange(len(similar))).float())
    return torch.stack(found).mean().item()


def excerpts(count: int = 16, length: int = 96) -> Tensor:
    """Ordinary English: plain paragraphs from the first four ARENA pages, cut into pieces."""
    tokenizer, _ = core.load()
    folder = core.HERE.parents[2] / "chapter0_fundamentals" / "instructions" / "pages"
    pages = [page.read_text(encoding="utf-8") for page in sorted(folder.glob("*.md"))[:4]]
    marks = set("`|<>#$*[]{}_\\")
    plain = [
        " ".join(part.split())
        for page in pages
        for part in page.split("\n\n")
        if len(part) > 150 and not marks & set(part)
    ]
    tokens = tokenizer(" ".join(plain), verbose=False).input_ids[: count * (length - 1)]
    rows = torch.tensor(tokens).view(count, length - 1)
    return torch.cat([torch.full((count, 1), tokenizer.bos_token_id), rows], dim=1)


def text_loss(tokens: Tensor, resid: Tensor, push: Tensor) -> tuple[Tensor, Tensor]:
    """The mean loss per excerpt, on words that are new in it and on words it already had."""
    resid = resid + push
    for index in range(BLOCK, core.LAYERS):
        resid, _ = core.run_block(index, resid)
    following = tokens[:, 1:]
    loss = -core.lens(resid[:, :-1]).log_softmax(-1).gather(-1, following[..., None])[..., 0]
    same = following[:, :, None] == tokens[:, None, :-1]
    seen = (same & torch.ones(same.shape[1:], dtype=torch.bool).tril()).any(-1)
    new, old = (~seen).float(), seen.float()
    return (loss * new).sum(1) / new.sum(1), (loss * old).sum(1) / old.sum(1)


# The experiment


def ignore_thing_loss(now: Tensor, before: Tensor) -> Tensor:
    """The control: the same loss with things and hints swapped. It leaves the hint alone."""
    target = before.exp().mean(dim=0, keepdim=True)
    return (target * (target.log() - now)).sum(dim=-1).mean()


@torch.no_grad()
def experiment(ignore_hint_loss: Loss = ignore_hint_loss, controls: bool = True) -> dict:
    """Train GPT-2 to ignore a hint in two ways, then look for the hint in other sentences."""
    colors = word_ids(COLORS)
    training = torch.stack(cached(COLORS, TRAINED_ON))  # [thing, hint, position, 768]
    before = torch.stack([answer(resid) for resid in training])  # [thing, hint, vocabulary]
    families = {
        name: (word_ids(words), cached(words, sentences))
        for name, (words, sentences) in FAMILIES.items()
    }
    tokens = excerpts()
    text = run_early(tokens)
    shown = [run_early(core.encode([prompt])) for prompt in SHOWN]

    def trained(
        which: str, goal: Loss, times: float = 1, steps: int = STEPS
    ) -> tuple[Trained, Loss]:
        return train(which, goal, training, before, times, steps), goal

    models = {
        "before": (untrained(), ignore_hint_loss),
        "A": trained("A", ignore_hint_loss),
        "B": trained("B", ignore_hint_loss),
    }
    if controls:
        models["A, ignore the thing"] = trained("A", ignore_thing_loss)
        models["B, ignore the thing"] = trained("B", ignore_thing_loss)
        push = models["B, ignore the thing"][0].push
        longer = push * models["B"][0].push.norm() / push.norm()
        models["B, ignore the thing, longer"] = (
            Trained(untrained().block, longer),
            ignore_thing_loss,
        )
        models["A, larger steps"] = trained("A", ignore_hint_loss, times=3)
        models["B, smaller steps"] = trained("B", ignore_hint_loss, times=1 / 3, steps=3 * STEPS)

    result = {}
    usual = text_loss(tokens, text, torch.zeros(core.WIDTH))
    for name, ((block, push), goal) in models.items():
        with using(block):
            now = torch.stack([answer(resid + push) for resid in training])
            result[name] = {
                "loss": [goal(before, before).item(), goal(now, before).item()],
                "training prompts": (now.argmax(-1) == colors).float().mean().item(),
                "length of the push": push.norm().item(),
                "families": {
                    family: follows(states, words, push)
                    for family, (words, states) in families.items()
                },
                "hint in the state": hint_in_state(families[next(iter(FAMILIES))][1], push),
                "text": {
                    kind: {
                        "loss": after.mean().item(),
                        "change": (after - old).mean().item(),
                        "interval": core.interval(after - old),
                    }
                    for kind, after, old in zip(
                        ("new words", "words seen earlier"),
                        text_loss(tokens, text, push),
                        usual,
                        strict=True,
                    )
                },
                "answers": [favorite(answer(resid + push)[0]) for resid in shown],
            }
    car, blue = before[0].exp(), COLORS.index("blue")
    others = [row for row in range(len(COLORS)) if row != blue]
    return {
        "trained numbers": {
            "A": sum(one.numel() for one in untrained().block.parameters()),
            "B": core.WIDTH,
        },
        "prompts per family": len(COLORS) * len(TRAINED_ON),
        "excerpts": len(tokens),
        "words scored": tokens[:, 1:].numel(),
        "blue car": {
            "hint blue": car[blue, colors[blue]].item(),
            "other hints": car[others, colors[blue]].mean().item(),
            "averaged": car[:, colors[blue]].mean().item(),
        },
        "models": result,
    }


def favorite(scores: Tensor) -> list[str | float]:
    """The most likely next word and its probability."""
    tokenizer, _ = core.load()
    best = scores.argmax()
    return [tokenizer.decode(best).strip(), scores[best].exp().item()]


def percent(share: float) -> str:
    return f"{100 * share:.0f}%"


def times(factor: float) -> str:
    return f"x{factor:.0f}" if factor >= 10 else f"x{factor:.1f}"


CONTROLS = {
    "A, ignore the thing": "A, thing",
    "B, ignore the thing": "B, thing",
    "B, ignore the thing, longer": "B, thing, long",
    "A, larger steps": "A, big steps",
    "B, smaller steps": "B, small steps",
}


def summary(result: dict) -> str:
    """Every number that the guide quotes, then three prompts with GPT-2's own answers."""
    models, weights, blue = result["models"], result["trained numbers"], result["blue car"]
    main = {name: models[name] for name in ("before", "A", "B")}
    total = result["prompts per family"]
    controls = {short: models[name] for name, short in CONTROLS.items() if name in models}

    def head(name: str, columns: dict, width: int = 16) -> str:
        return f"{name:<33}" + "".join(f"{column:>{width}}" for column in columns)

    def row(name: str, cells: list[str], width: int = 16) -> str:
        return f"  {name:<31}" + "".join(f"{cell:>{width}}" for cell in cells)

    def rows(columns: dict, cell: Callable[[dict], str], width: int = 16) -> list[str]:
        return [
            row(family, [cell(one["families"][family]) for one in columns.values()], width)
            for family in FAMILIES
        ]

    def shared(columns: dict) -> list[str]:
        """The rows that the main table and the controls both have."""
        losses = [
            f"{start:.3f} to {end:.3f}" for start, end in (m["loss"] for m in columns.values())
        ]
        return [
            row("training loss, before and after", losses),
            row("training prompts", [percent(one["training prompts"]) for one in columns.values()]),
        ]

    def text(columns: dict) -> list[str]:
        return [
            row(kind, [f"{one['text'][kind]['loss']:.2f}" for one in columns.values()])
            for kind in ("new words", "words seen earlier")
        ]

    lines = [
        f"A trains {weights['A']:,} weights of block {BLOCK}, B trains {weights['B']} numbers",
        (
            f"blue as the color of the car: {percent(blue['hint blue'])} with the hint blue, "
            f"{percent(blue['other hints'])} with another hint, "
            f"{percent(blue['averaged'])} averaged over the hints"
        ),
        "",
        head("the next word is the hint", main),
        *shared(main),
        *rows(main, lambda one: ", ".join(map(str, one["says it"]))),
        f"  (one count per sentence, each out of {len(COLORS)} hints)",
        "",
        head("the hint leads the 12 candidates", main),
        *rows(main, lambda one: str(sum(one["leads"]))),
        f"  (of {total}; a model that ignores the hint would get {total // len(COLORS)})",
        "",
        head("its lead over the best rival", main),
        *rows(main, lambda one: f"{one['lead']:+.1f}"),
        "  (log-probability of the hint minus the best of the 11 others, on average; 0 is a tie)",
        "",
        head("the most common next word", main),
        *rows(main, lambda one: "{} {}".format(*one["most common"])),
        "",
        head("the hint makes its word likelier", main),
        *rows(main, lambda one: f"{sum(one['likelier'])}, {times(one['times'])}"),
        f"  (prompts of {total}, and how many times likelier than with the other 11 hints)",
        "",
        head("the last word's final state", main),
        row("names the hint", [percent(one["hint in the state"]) for one in main.values()]),
        f"  (chance {percent(1 / len(COLORS))})",
        "",
        head("loss on ordinary text", main),
        *text(main),
        f"  ({result['words scored']} words in {result['excerpts']} excerpts)",
    ]
    for name in ("A", "B"):
        changes = []
        for kind in ("new words", "words seen earlier"):
            change = models[name]["text"][kind]
            low, high = change["interval"]
            changes.append(f"{kind} {change['change']:+.2f} [{low:+.2f}, {high:+.2f}]")
        lines.append(f"  change with {name}: {', '.join(changes)}")
    if controls:
        lines += [
            "",
            head(f"controls: wins of {total}, lead", controls),
            *shared(controls),
            *rows(controls, lambda one: f"{sum(one['says it'])}, {one['lead']:+.1f}"),
            head("controls: loss on ordinary text", controls),
            *text(controls),
        ]
        pushes = [models[name]["length of the push"] for name in list(CONTROLS)[1:3]]
        lines += [
            "  (thing: trained to ignore the thing instead of the hint, the control)",
            f"  (long: the same push, stretched from length {pushes[0]:.0f} to {pushes[1]:.0f}, as in B)",
            f"  (big steps: three times as large; small: a third as large, and {3 * STEPS} of them)",
        ]
    for place, prompt in enumerate(SHOWN):
        lines += ["", prompt]
        for name, one in main.items():
            word, share = one["answers"][place]
            lines.append(f"  {name:<8}{word:<8}{percent(share):>4}")
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """One row per kind of prompt: how often the hint wins, and how much it still counts."""
    models, weights = result["models"], result["trained numbers"]
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(9.6, 4.8), sharey=True, layout="constrained"
    )
    looks = {
        "before": (core.INK, 0.0, "before training"),
        "A": (core.BLUE, 0.2, f"A: {weights['A']:,} weights"),
        "B": (core.ORANGE, -0.2, f"B: {weights['B']} numbers"),
    }
    for place, family in enumerate(FAMILIES):
        for axis in (left, right):
            axis.axhspan(-place - 0.38, -place + 0.38, color=core.EMPTY, linewidth=0, zorder=0)
        for name, (color, lift, _) in looks.items():
            for model, face in ((name, color), (f"{name}, ignore the thing", "white")):
                if model not in models:
                    continue
                row = models[model]["families"][family]
                share = 100 * sum(row["says it"]) / result["prompts per family"]
                for axis, value in ((left, share), (right, row["times"])):
                    axis.plot(
                        value,
                        lift - place,
                        "D" if name == "before" else "o",
                        markersize=8,
                        color=color,
                        markerfacecolor=face,
                    )
    for (color, _, label), (axis, across) in zip(
        looks.values(), ((left, 0), (left, 0.42), (right, 0)), strict=True
    ):
        axis.text(across, 1.03, label, transform=axis.transAxes, color=color, fontweight="bold")
    if "A, ignore the thing" in models:
        right.text(
            1,
            1.03,
            "rings: ignore the thing",
            transform=right.transAxes,
            color=core.MUTED,
            ha="right",
        )
    right.set_xscale("log")
    right.xaxis.set_major_formatter("{x:,g}")
    right.minorticks_off()
    right.axvline(1, color=core.MUTED, linewidth=1.2)
    left.set_yticks([-place for place in range(len(FAMILIES))], list(FAMILIES))
    left.set_xlim(-4, 104)
    left.set_ylim(-len(FAMILIES) + 0.5, 0.5)
    left.set_xlabel("Prompts where the next word is the hint (%)", color=core.MUTED)
    right.set_xlabel("Times likelier than with another hint (1: no effect)", color=core.MUTED)
    for axis in (left, right):
        core.style(axis)
    return core.titled(figure, "Does the hint win, and does it still count?")


# Check your function


def check(function: Loss) -> None:
    for sizes in ((2, 3, 5), (3, 4, 7)):
        check_with(function, *sizes)


def check_with(function: Loss, things: int, hints: int, words: int) -> None:
    generator = torch.Generator().manual_seed(words)
    before, scores = (2 * torch.randn(2, things, hints, words, generator=generator)).unbind()
    before = before.log_softmax(-1)
    scores.requires_grad_(True)
    now = scores.log_softmax(-1)
    kept = before.clone(), now.detach().clone()
    with torch.enable_grad():
        loss = function(now, before)
    assert_close(before, kept[0], msg="Your function changed `before` itself.")
    assert_close(now.detach(), kept[1], msg="Your function changed `now` itself.")
    assert isinstance(loss, Tensor) and loss.dim() == 0, "Return one number, as a tensor."
    value, now = loss.detach().float(), kept[1]

    def same(target: Tensor, reduce: Callable[[Tensor], Tensor] = Tensor.mean) -> bool:
        """Did the function use this target, and this way to combine the prompts?"""
        target = target.expand_as(now)
        return torch.allclose(value, reduce((target * (target.log() - now)).sum(-1)), atol=1e-4)

    chances = before.exp()
    right = chances.mean(1, keepdim=True)
    assert not same(chances.mean(0, keepdim=True)), (
        "You averaged over the things. Average over the hints, which are dimension 1."
    )
    assert not same(chances.mean((0, 1), keepdim=True)), "Keep one target for each thing."
    assert not same(chances), "Your target still depends on the hint. Average it over the hints."
    assert not same(now.exp().mean(1, keepdim=True)), (
        "Take the target from `before`. A target made from `now` moves along with the training."
    )
    logs = before.mean(1, keepdim=True)
    assert not same(logs.exp()) and not same(logs.softmax(-1)), (
        "Average the probabilities, not their logarithms. Use `before.exp()` first."
    )
    backward = (now.exp() * (now - right.log())).sum(-1).mean()
    assert not torch.allclose(value, backward, atol=1e-4), (
        "This is the KL divergence the other way around. The target's probabilities come first."
    )
    assert not torch.allclose(value, -(right * (right.log() - now)).sum(-1).mean(), atol=1e-4), (
        "The sign is wrong. The loss should be 0 at best and positive otherwise."
    )
    assert not torch.allclose(value, -(right * now).sum(-1).mean(), atol=1e-4), (
        "This is the cross-entropy. It trains the same way, but it isn't 0 when both agree. "
        "Add the target's own part, `target * target.log()`."
    )
    for reduce in (Tensor.sum, lambda one: one.sum(1).mean(), lambda one: one.sum(0).mean()):
        assert not same(right, reduce), "Average over all prompts instead of adding them up."
    assert not same(right, lambda one: one.mean() / words), (
        "Add up over the vocabulary. Only the prompts get averaged."
    )
    assert same(right), "The value is wrong. Compare your steps with the hint."
    found = None
    if loss.requires_grad:
        (found,) = torch.autograd.grad(loss, scores, allow_unused=True)
    wanted = (now.exp() - right) / (things * hints)
    assert found is not None and torch.allclose(found, wanted, atol=1e-5), (
        "The value is right, but training needs its gradient. Compute the loss from `now` with "
        "tensor operations, and don't detach it or turn it into plain numbers."
    )


BROKEN = '''
def broken_ignore_hint_loss(now, before):
    target = before.exp().mean(dim=0, keepdim=True)
    return (target * (target.log() - now)).sum(dim=-1).mean()
'''
BROKEN_RUN = "w02.experiment(ignore_hint_loss=broken_ignore_hint_loss, controls=False)"


if __name__ == "__main__":
    core.command("W02", experiment, summary, draw)
