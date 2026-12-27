"""W03, second exercise: why does a head look at the next word once no mask hides it?

A head compares its query with the key of every word. We keep the query and replace a single key,
the next word's, by the key that this word has after another word.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor

from . import decoders, w03
from . import gpt2_core as core

MODELS = "GPT-2", "SmolLM2"  # Qwen2.5 needs more time, see w03_models
TEXTS, LENGTH = 12, 128  # the texts of W03
FIRST, STEP = 7, 6  # we look at every sixth word, and change one word near each of them
BACK = 1, 2  # how far before the next word the changed word stands
SHOWN = {"induction": 5, "other": 2}  # how many heads of each kind we print
NAMED = "5.1", "18.6", "8.3"  # the heads that get a label, because the guide talks about them
HIGH, LOW = 0.3, 0.1  # an induction head scores above the first, an "other" head below the second


class Heads(NamedTuple):
    """What the heads of one block compare: `[text, head, word, size]` each."""

    query: Tensor
    key: Tensor


def new_next_key(
    own: tuple[Tensor, Tensor], changed: tuple[Tensor, Tensor], noise: Tensor, places: Tensor
) -> Tensor:
    """Nothing hides later words here. How much of its attention does each head put on the next
    word, asked from each word in `places`? Answer three times: with the head's own keys, with the
    next word's key taken from `changed`, and with a control key, made from `noise`. The control
    shows whether any change of this size would do the same. Everything else stays as in `own`.
    Return `[3, text, head, place]`.

    `own` and `changed` hold the queries and keys of one block, [text, head, word, size] each, for
    the text and for the same text with some words changed. `noise` has the shape of the keys.
    """
    (query, key), (_, changed_key) = own, changed
    distance = (changed_key - key).norm(dim=-1, keepdim=True)
    random_key = key + distance * noise / noise.norm(dim=-1, keepdim=True)
    found = []
    for new_key in (key, changed_key, random_key):
        scores = query @ key.transpose(-1, -2)
        scores[:, :, places, places + 1] = (query[:, :, places] * new_key[:, :, places + 1]).sum(-1)
        attention = (scores / query.shape[-1] ** 0.5).softmax(-1)
        found.append(attention[:, :, places, places + 1])
    return torch.stack(found)


Test = Callable[[Heads, Heads, Tensor, Tensor], Tensor]
OWN, CHANGED, RANDOM = range(3)
ALONE = "largest difference with one change per pass"
ASKS, BOTH = "another word asks", "another word asks, and the key fits it"


# Inside a block


def heads_and_values(model: decoders.Decoder, index: int, resid: Tensor) -> tuple[Heads, Tensor]:
    """The queries, keys and values of one block, `[text, head, word, size]`."""
    block: Any = model.blocks[index]
    count, length, _ = resid.shape
    if model.name == "GPT-2":
        parts = block.attn.c_attn(block.ln_1(resid)).split(model.width, dim=-1)
        query, key, value = (one.unflatten(-1, (model.heads, -1)).transpose(1, 2) for one in parts)
        return Heads(query, key), value
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

    attention, normed = block.self_attn, block.input_layernorm(resid)
    query, key, value = (
        part(normed).view(count, length, -1, attention.head_dim).transpose(1, 2)
        for part in (attention.q_proj, attention.k_proj, attention.v_proj)
    )
    body: Any = model.model.model
    turns = body.rotary_emb(resid, position_ids=torch.arange(length)[None])
    query, key = apply_rotary_pos_emb(query, key, *turns)
    shared = model.heads // key.shape[1]  # several heads share one set of keys and values
    return (
        Heads(query, key.repeat_interleave(shared, 1)),
        value.repeat_interleave(shared, 1),
    )


def finish_block(model: decoders.Decoder, index: int, resid: Tensor, mixed: Tensor) -> Tensor:
    """Everything a block does after its words have read each other."""
    block: Any = model.blocks[index]
    joined = mixed.transpose(1, 2).flatten(2)
    if model.name == "GPT-2":
        resid = resid + block.attn.c_proj(joined)
        return resid + block.mlp(block.ln_2(resid))
    resid = resid + block.self_attn.o_proj(joined)
    return resid + block.mlp(block.post_attention_layernorm(resid))


def causal(words: int) -> Tensor:
    return torch.ones(words, words, dtype=torch.bool).tril()


# Texts


def course_pages(model: decoders.Decoder, count: int, length: int) -> Tensor:
    """The course pages of W03, in this model's own tokens."""
    folder = core.HERE.parents[2] / "chapter0_fundamentals" / "instructions" / "pages"
    pages = sorted(folder.glob("*.md"))[:4]
    text = "\n".join(page.read_text(encoding="utf-8") for page in pages)
    tokenizer: Any = model.tokenizer
    tokens = torch.tensor(tokenizer(text, add_special_tokens=False, verbose=False).input_ids)
    starts = torch.linspace(0, len(tokens) - length, count).long()
    first = torch.full((count, 1), model.encode([""])[0, 0].item())
    return torch.cat([first, tokens[starts[:, None] + torch.arange(length)]], dim=1)


def change_word(tokens: Tensor, places: Tensor, back: int) -> Tensor:
    """Change the word that stands `back` words before each next word. The new one comes from the
    text before this one, at the same place. `places + 1` are the next words."""
    changed = tokens.clone()
    changed[:, places + 1 - back] = tokens.roll(1, 0)[:, places + 1 - back]
    return changed


def induction_scores(model: decoders.Decoder, count: int = 8, words: int = 50) -> Tensor:
    """Read a list of random words twice. From each word of the second reading, how much does each
    head look at the word that followed it in the first? `[block, head]`."""
    generator = torch.Generator().manual_seed(0)
    once = torch.randint(300, 40_000, (count, words), generator=generator)
    first = torch.full((count, 1), model.encode([""])[0, 0].item())
    tokens = torch.cat([first, once, once], dim=1)
    again = torch.arange(words + 1, 2 * words + 1)
    resid, found = model.embed(tokens), []
    for index in range(model.layers):
        (query, key), value = heads_and_values(model, index, resid)
        attention = w03.weights(query, key, causal(tokens.shape[1]))
        found.append(attention[:, :, again, again - words + 1].mean((0, 2)))
        resid = finish_block(model, index, resid, attention @ value)
    return torch.stack(found)


# The experiment


class Loss:
    """The loss for the next word at our places, and what one open head changes about it."""

    def __init__(self, model: decoders.Decoder, tokens: Tensor, places: Tensor) -> None:
        self.model, self.places = model, places
        self.next = tokens[:, places + 1]

    def __call__(self, final: Tensor) -> Tensor:
        scores = self.model.lens(final[:, self.places]).log_softmax(-1)
        return -scores.gather(-1, self.next[..., None])[..., 0].mean(1)

    def one_open_head(self, index: int, head: int, resid: Tensor, on_next: Tensor) -> Tensor:
        """Open the mask for one head, at our places only. `on_next` is what it puts on the next
        word, `[text, place]`. The other words share the rest as they do in the open head."""
        (query, key), value = heads_and_values(self.model, index, resid)
        words = resid.shape[1]
        mixed = w03.weights(query, key, causal(words)) @ value
        opened = w03.weights(query, key, torch.ones(words, words, dtype=torch.bool))[:, head]
        opened, value = opened[:, self.places], value[:, head]
        row = torch.arange(len(self.places))
        usual = opened[:, row, self.places + 1]
        opened = opened * ((1 - on_next) / (1 - usual))[..., None]
        opened[:, row, self.places + 1] = on_next
        mixed[:, head, self.places] = opened @ value
        return self(self.model.run_from(index + 1, finish_block(self.model, index, resid, mixed)))


def one_model(
    name: str,
    new_next_key: Test,
    count: int = TEXTS,
    length: int = LENGTH,
    another_asks: bool = True,
) -> dict:
    model = decoders.load(name)
    tokens = course_pages(model, count, length)
    places = torch.arange(FIRST, length, STEP)
    # One pass changes the words before all places. `one_change_per_pass` shows that it's fine.
    states = {back: model.states(change_word(tokens, places, back)) for back in BACK}
    own = model.states(tokens)
    generator = torch.Generator().manual_seed(0)
    noise = torch.randn(
        count, model.heads, length + 1, model.width // model.heads, generator=generator
    )

    def keys(index: int, back: int, another_asks: bool = False) -> Tensor:
        heads, _ = heads_and_values(model, index, own[:, index])
        changed, _ = heads_and_values(model, index, states[back][:, index])
        if another_asks:  # the word right before the next word is the one that asks
            heads = Heads(changed.query, heads.key)
        return torch.as_tensor(new_next_key(heads, changed, noise, places))

    # Every head, with the word right before the next word changed
    every = torch.stack([keys(index, 1) for index in range(model.layers)])  # [block, 3, text, ...]
    average = every.mean((2, 4))  # [block, 3, head]
    scores = induction_scores(model)

    ranked = scores.flatten().argsort(descending=True).tolist()
    looks_ahead = average[:, OWN].flatten().argsort(descending=True).tolist()
    chosen = {
        "induction": ranked[: SHOWN["induction"]],
        "other": [one for one in looks_ahead if scores.flatten()[one] < LOW][: SHOWN["other"]],
    }
    loss = Loss(model, tokens, places)
    usual = loss(own[:, -1])
    rows = []
    for kind, heads in chosen.items():
        for one in heads:
            index, head = divmod(one, model.heads)
            row = {
                "head": f"{index}.{head}",
                "kind": kind,
                "score": scores[index, head].item(),
                "own": average[index, OWN, head].item(),
                "random": average[index, RANDOM, head].item(),
                "changed": {
                    str(back): keys(index, back)[CHANGED, :, head].mean().item() for back in BACK
                },
                "loss": {},
            }
            if another_asks:
                asks = keys(index, 1, another_asks=True)[:, :, head].mean((1, 2))
                row[ASKS], row[BOTH] = asks[OWN].item(), asks[CHANGED].item()
            for key, which in (("own", OWN), ("changed", CHANGED)):
                on_next = every[index, which, :, head]
                change = loss.one_open_head(index, head, own[:, index], on_next) - usual
                row["loss"][key] = {
                    "change": change.mean().item(),
                    "interval": core.interval(change),
                }
            rows.append(row)
    return {
        "blocks": model.layers,
        "heads in a block": model.heads,
        "texts": count,
        "places in a text": len(places),
        "heads": rows,
        "every head": {
            "score": scores.flatten().tolist(),
            "own": average[:, OWN].flatten().tolist(),
            "changed": average[:, CHANGED].flatten().tolist(),
            "random": average[:, RANDOM].flatten().tolist(),
        },
    }


@torch.no_grad()
def one_change_per_pass(name: str, count: int = TEXTS, length: int = LENGTH) -> dict[str, float]:
    """In `one_model`, a new key may also have seen the changes before earlier places. Give every
    place a pass of its own instead. How far does any head's attention move at most, on average
    over texts and places?"""
    model, found = decoders.load(name), {}
    tokens, places = course_pages(model, count, length), torch.arange(FIRST, length, STEP)
    states = model.states(tokens)
    own = [heads_and_values(model, one, states[:, one])[0] for one in range(model.layers)]
    for back in BACK:
        together = model.states(change_word(tokens, places, back))
        alone = [heads.key.clone() for heads in own]
        for place in places.tolist():
            text = change_word(tokens, torch.tensor([place]), back)[:, : place + 2]
            changed = model.states(text)
            for index, key in enumerate(alone):
                heads, _ = heads_and_values(model, index, changed[:, index])
                key[:, :, place + 1] = heads.key[:, :, -1]
        most = 0.0
        for index, (heads, key) in enumerate(zip(own, alone, strict=True)):
            other, _ = heads_and_values(model, index, together[:, index])
            one, many = (
                new_next_key(heads, new, torch.ones_like(key), places)[CHANGED].mean((0, 2))
                for new in (Heads(heads.query, key), other)
            )
            most = max(most, (one - many).abs().max().item())
        found[str(back)] = most
    return found


@torch.no_grad()
def experiment(
    new_next_key: Test = new_next_key,
    models: Sequence[str] = MODELS,
    count: int = TEXTS,
    another_asks: bool = False,
) -> dict:
    """Give every head another key for the next word, and see whether it still looks there.
    With `another_asks`, also change the word that asks."""
    return {
        name: one_model(name, new_next_key, count, another_asks=another_asks) for name in models
    }


# What we print and draw


def percent(value: float) -> str:
    return f"{100 * value:.0f}%"


def ahead(row: dict, least: float = 0.2) -> dict[str, int]:
    """Heads that put at least this much on the next word: how many still do with a new key?"""
    every = row["every head"]
    found = [one for one, value in enumerate(every["own"]) if value >= least]
    return {
        "heads": len(found),
        "keep less than a tenth": sum(
            every["changed"][one] < 0.1 * every["own"][one] for one in found
        ),
        "keep more than half": sum(
            every["changed"][one] > 0.5 * every["own"][one] for one in found
        ),
    }


def summary(result: dict) -> str:
    """Every number that the guide quotes."""
    lines = []
    for name, row in result.items():
        extra = {"asks": ASKS, "both": BOTH} if ASKS in row["heads"][0] else {}
        names = ("score", "own key", "random", *(f"{back} before" for back in BACK), *extra)
        lines += [
            (
                f"{name}: attention on the next word without a mask "
                f"({row['texts']} texts, {row['places in a text']} places in each)"
            ),
            f"  {'head':<8}{'':<12}"
            + "".join(f"{one:>10}" for one in names)
            + f"{'loss, own key':>24}{'loss, 1 before':>24}",
        ]
        for head in row["heads"]:
            cells = (
                f"{head['score']:.2f}",
                percent(head["own"]),
                percent(head["random"]),
                *(percent(one) for one in head["changed"].values()),
                *(percent(head[key]) for key in extra.values()),
            )
            lines.append(
                f"  {head['head']:<8}{head['kind']:<12}"
                + "".join(f"{one:>10}" for one in cells)
                + "".join(f"{w03.show(one):>24}" for one in head["loss"].values())
            )
        if ALONE in row:
            most = " and ".join(
                f"{100 * one:.1f} ({back} before)" for back, one in row[ALONE].items()
            )
            lines.append(f"  with one change per pass, no head moves by more than {most} points")
        counts = ahead(row)
        lines += [
            (
                f"  {counts['heads']} of {row['blocks'] * row['heads in a block']} heads put at least "
                f"20% there. With the new key, {counts['keep less than a tenth']} of them keep less "
                f"than a tenth of it, and {counts['keep more than half']} more than half"
            ),
            "",
        ]
    lines += [
        "score: attention from a repeated random word to the word that followed it the first time",
        "random: the next word's key, moved as far as in '1 before', but in a random direction",
        (
            "1 before: the key that the next word gets after another word; 2 before: the same, but "
            "the word before that one is another"
        ),
        "loss: the change when the mask is open for this head alone",
    ]
    if any(ASKS in head for row in result.values() for head in row["heads"]):
        lines.append(
            "asks: the own key, but another word asks; both: another word asks, and the key fits it"
        )
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """Every head as a point: its attention on the next word, with its own key and the new one."""
    figure, axes = plt.subplots(
        1,
        len(result),
        figsize=(max(6.4, 4.7 * len(result)), 4.9),
        sharey=True,
        layout="constrained",
        squeeze=False,
    )
    highest = max(
        max(row["every head"][key]) for row in result.values() for key in ("changed", "random")
    )
    top = max(72, 100 * highest + 5)  # the broken version goes higher than ours
    for axis, (name, row) in zip(axes[0], result.items(), strict=True):
        every = {key: 100 * torch.tensor(one) for key, one in row["every head"].items()}
        induction = every["score"] > 100 * HIGH
        axis.plot([0, 100], [0, 100], color=core.MUTED, linewidth=1)
        axis.plot(
            every["own"],
            every["random"],
            ".",
            color=core.MUTED,
            alpha=0.35,
            markersize=5,
        )
        for chosen, color, marker in ((~induction, core.BLUE, "o"), (induction, core.ORANGE, "s")):
            axis.plot(
                every["own"][chosen],
                every["changed"][chosen],
                marker,
                color=color,
                markersize=6,
                alpha=0.85,
                markeredgecolor="white",
                markeredgewidth=0.6,
            )
        for kind in SHOWN:  # the head of each kind that looks at the next word most
            head = max(
                (one for one in row["heads"] if one["kind"] == kind), key=lambda one: one["own"]
            )
            if head["head"] not in NAMED:
                continue
            axis.annotate(
                head["head"],
                (100 * head["own"], 100 * head["changed"]["1"]),
                xytext=(7, 0) if kind == "induction" else (0, -12),
                textcoords="offset points",
                ha="left" if kind == "induction" else "center",
                va="center",
                fontsize=9,
                color=core.ORANGE if kind == "induction" else core.BLUE,
            )
        axis.set_title(name, loc="left", fontsize=11)
        axis.set_xlim(-2, 72)
        axis.set_ylim(-3, top)
        axis.set_xlabel("Attention on the next word, own key (%)", color=core.MUTED)
        core.style(axis, grid="both")
    first = axes[0][0]
    first.set_ylabel("The same with a new key (%)", color=core.MUTED)
    first.text(2, top - 3, "■ induction heads", color=core.ORANGE, fontweight="bold", va="top")
    first.text(2, top - 8, "● all other heads", color=core.BLUE, fontweight="bold", va="top")
    first.text(2, top - 13, "· key moved at random", color=core.MUTED, va="top")
    return core.titled(figure, "Does a head still look at the next word if its key changes?")


# The check


def check(function: Test) -> None:
    for words, size, places in ((8, 4, (1, 4)), (9, 7, (2, 5, 7))):
        check_with(function, words, size, torch.tensor(places))


def check_with(function: Test, words: int, size: int, places: Tensor) -> None:
    generator = torch.Generator().manual_seed(words)
    shape, root = (2, 3, words, size), size**0.5

    def draw() -> Tensor:
        return torch.randn(shape, generator=generator)

    own, changed, noise = Heads(draw(), draw()), Heads(draw(), draw()), draw()
    kept = [one.clone() for one in (*own, *changed, noise)]
    given = places.clone()
    answer = function(own, changed, noise, given)
    assert torch.equal(given, places) and all(
        torch.equal(old, new) for old, new in zip(kept, (*own, *changed, noise), strict=True)
    ), "Your function changed the tensors it got. Work on copies."
    wanted = (3, 2, 3, len(places))
    assert isinstance(answer, Tensor) and answer.shape == wanted, (
        f"Return [3, text, head, place], {list(wanted)} here. "
        f"Yours is {list(getattr(answer, 'shape', []))}."
    )
    answer = answer.float()

    def attention(
        query: Tensor, key: Tensor, new: Tensor, at: int = 1, scale: float = root
    ) -> Tensor:
        scores = query @ key.transpose(-1, -2)
        scores[:, :, places, places + at] = (query[:, :, places] * new[:, :, places + at]).sum(-1)
        return (scores / scale).softmax(-1)[:, :, places, places + 1]

    def in_one_table(query: Tensor, key: Tensor, new: Tensor) -> Tensor:
        """The mistake of changing the keys of all next words at once."""
        table = key.clone()
        table[:, :, places + 1] = new[:, :, places + 1]
        return attention(query, table, new)

    def same(row: int, wrong: Tensor) -> bool:
        return torch.allclose(answer[row], wrong, atol=1e-5)

    query, key = own
    distance = (changed.key - key).norm(dim=-1, keepdim=True)
    length = noise.norm(dim=-1, keepdim=True)
    moved = key + distance * noise / length
    right = [attention(query, key, new) for new in (key, changed.key, moved)]
    masked = (query @ key.transpose(-1, -2) / root).masked_fill(
        ~torch.ones(words, words, dtype=torch.bool).tril(), -torch.inf
    )
    assert not same(0, masked.softmax(-1)[:, :, places, places + 1]), (
        "Your mask hides the next word. Here, every word may read every word."
    )
    for wrong in (1, 2, 4, 8, size, len(shape) ** 0.5, words**0.5):
        assert wrong == root or not same(0, attention(query, key, key, scale=wrong)), (
            "Divide the scores by the square root of the size before the softmax. The size is the "
            "last dimension of the queries and keys, and it differs between models."
        )
    assert same(0, right[0]), (
        "Not yet, first row: the head's own queries and keys, a softmax over all words, and then "
        "the attention from each word in `places` to the word after it."
    )
    assert not same(1, attention(changed.query, changed.key, changed.key)), (
        "You took the queries and all keys from the changed text. Then the head can find its "
        "match again. Only the next word's key may change."
    )
    assert not same(1, attention(changed.query, key, changed.key)), (
        "The query belongs to the word that asks, and that word stays as it is. Take it from `own`."
    )
    assert not same(1, attention(query, changed.key, changed.key)), (
        "You replaced every key. Replace the next word's key only."
    )
    for row, new in ((1, changed.key), (2, moved)):
        assert not same(row, in_one_table(query, key, new)), (
            "You changed the keys of all next words at once. Each place is a test of its own: "
            "the other words keep their own keys."
        )
    assert not same(1, attention(query, key, changed.key, at=0)), (
        "You replaced the key of the word that asks. The next word stands one place later."
    )
    assert same(1, right[1]), (
        "Not yet, second row: like the first, but the next word's key comes from `changed`."
    )
    assert not same(2, attention(query, key, key + noise)), (
        "Your random step has its own length. Make it as long as the step from the own key to the "
        "changed one."
    )
    late = noise.roll(1, 2)  # at the next word, this is the noise of the word that asks
    late = key + distance * late / late.norm(dim=-1, keepdim=True)
    assert not same(2, attention(query, key, late)), (
        "You took the random numbers of the word that asks. Take those of the next word."
    )
    assert not same(2, attention(query, key, distance * noise / length)), (
        "Add the random step to the head's own key."
    )
    assert not same(2, attention(query, key, changed.key + distance * noise / length)), (
        "The random step starts at the head's own key, not at the changed one."
    )
    assert same(2, right[2]), (
        "Not yet, third row: the next word's own key plus a step in the direction of `noise`. "
        "Measure the length of the step for every key, over its numbers."
    )


BROKEN = '''
def broken_new_next_key(own, changed, noise, places):
    (query, key), (_, changed_key) = own, changed
    distance = (changed_key - key).norm(dim=-1, keepdim=True)
    random_key = key + distance * noise / noise.norm(dim=-1, keepdim=True)
    found = []
    # The second time, the whole head reads the changed text.
    for asks, offers in (own, changed, (query, random_key)):
        attention = (asks @ offers.transpose(-1, -2) / asks.shape[-1] ** 0.5).softmax(-1)
        found.append(attention[:, :, places, places + 1])
    return torch.stack(found)
'''
BROKEN_RUN = '''w03b.experiment(
    new_next_key=broken_new_next_key, models=["GPT-2"], count=6, another_asks=True
)'''


def to_save() -> dict:
    """Give every head another key for the next word. The saved file needs two more tests."""
    save = "--save" in sys.argv
    result = experiment(another_asks=save)
    if save:
        for name, row in result.items():
            row[ALONE] = one_change_per_pass(name)
    return result


if __name__ == "__main__":
    core.command("W03b", to_save, summary, draw)
