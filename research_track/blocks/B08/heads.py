"""W39 looks inside the network: which attention heads carry a letter into the answer?

Every block has 14 heads. Each reads the text in its own way and writes 64 numbers at every
position, and the layer `o_proj` puts them together. We only ever change the last position, where
the model is about to name a letter. So the text before it has to be read just once.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager

import torch
from torch import Tensor, nn

from . import core

Head = tuple[int, int]  # the block and the head, both counted from 0
SIZE = 64  # how many numbers one head writes


def silence(joiner: nn.Module, heads: Sequence[int], instead: Tensor):
    """Put `instead` where these heads of a block write at the last position.

    `joiner` is the layer that receives what all heads of a block wrote, side by side, as
    [text, position, heads x 64]. `instead` is [text, head, 64]. Returns the hook's handle.
    """

    def hook(module, inputs):
        written = inputs[0].clone()
        by_head = written[:, -1].unflatten(-1, (-1, 64))  # the same numbers as [text, head, 64]
        by_head[:, heads] = instead
        return (written,)

    return joiner.register_forward_pre_hook(hook)


def check(function: Callable) -> None:
    """Try `silence` on a small layer that joins four heads."""
    core.unhook()
    generator = torch.Generator().manual_seed(39)
    joiner = nn.Linear(4 * SIZE, 5, bias=False)
    joiner.weight.data = torch.randn(5, 4 * SIZE, generator=generator)
    for texts, some in ((3, [2]), (2, [1, 2]), (3, [3, 0])):
        written = torch.randn(texts, 6, 4 * SIZE, generator=generator)
        check_once(function, joiner, written, some, torch.randn(texts, len(some), SIZE))
    core.passed(function)


def check_once(
    function: Callable, joiner: nn.Module, written: Tensor, some: list[int], instead: Tensor
) -> None:
    before, usual = written.clone(), joiner(written)
    handle = function(joiner, some, instead.clone())
    try:
        assert joiner._forward_pre_hooks or joiner._forward_hooks, (
            "Register your hook: `joiner.register_forward_pre_hook(hook)`."
        )
        assert not joiner._forward_hooks, (
            "Use `register_forward_pre_hook`. It runs before the layer puts the heads together."
        )
        seen = joiner(written)
    finally:
        joiner._forward_pre_hooks.clear()
        joiner._forward_hooks.clear()
    assert hasattr(handle, "remove"), "Return the handle that `register_forward_pre_hook` gives."
    assert written.equal(before), "Work on a copy, `inputs[0].clone()`. This tensor isn't yours."

    def same(places: slice, order: Sequence[int]) -> bool:
        by_head = before.clone().unflatten(-1, (4, SIZE))
        for number, head in enumerate(order):
            by_head[:, places, head] = instead[:, None, number]
        return torch.allclose(seen, joiner(by_head.flatten(-2)), atol=1e-4)

    everywhere, at_the_end = slice(None), slice(-1, None)
    assert not torch.allclose(seen, usual, atol=1e-4), (
        "Nothing changed. Return the new input from your hook: `(written,)`."
    )
    assert not same(everywhere, some), "Change the last position only: `[:, -1]`."
    assert some == sorted(some) or not same(at_the_end, sorted(some)), (
        "`instead[:, 0]` belongs to `heads[0]`, whatever order the heads come in."
    )
    assert same(at_the_end, some), (
        "Head h owns the numbers from h x 64 up to (h + 1) x 64 at every position. Put its part of "
        "`instead` there, at the last position, and leave everything else alone."
    )


def joiners() -> list[nn.Module]:
    """For every block the layer that puts the outputs of its heads together."""
    return [block.self_attn.o_proj for block in core.load()[1].model.layers]


def everyone() -> list[Head]:
    config = core.load()[1].config
    return [
        (block, head)
        for block in range(config.num_hidden_layers)
        for head in range(config.num_attention_heads)
    ]


@contextmanager
def silenced(function: Callable, some: Sequence[Head], values: Tensor) -> Iterator[None]:
    """Silence these heads until the `with` block ends. `values` is [text, block, head, 64]."""
    layers = joiners()
    try:
        for block in sorted({block for block, _ in some}):
            heads = [head for where, head in some if where == block]
            function(layers[block], heads, values[:, block, heads].to(layers[block].weight))
        yield
    finally:  # also if you stop the cell, or if `function` fails halfway
        core.unhook(core.load()[1])


@torch.no_grad()
def batches(rows: Sequence[Sequence[int]], budget: int) -> Iterator[tuple[list[int], Callable]]:
    """Read all rows of tokens except for their last token, a batch at a time.

    With each batch comes a function that reads the last tokens, as often as you like.
    """
    model = core.load()[1]
    order = sorted(range(len(rows)), key=lambda row: len(rows[row]))
    while order:
        width = len(rows[order[-1]])
        batch = [order.pop() for _ in range(min(len(order), max(1, budget // width)))]
        tokens = torch.tensor(
            [[0] * (width - len(rows[i])) + list(rows[i]) for i in batch], device=model.device
        )
        mask = torch.tensor(
            [[0] * (width - len(rows[i])) + [1] * len(rows[i]) for i in batch], device=model.device
        )
        places = (mask.cumsum(-1) - 1).clamp_min(0)
        cache = model(
            tokens[:, :-1], attention_mask=mask[:, :-1], position_ids=places[:, :-1],
            use_cache=True, logits_to_keep=1,
        ).cache  # fmt: skip

        def last(tokens=tokens, mask=mask, places=places, cache=cache, **how):
            out = model(
                tokens[:, -1:], attention_mask=mask, position_ids=places[:, -1:],
                cache=cache, use_cache=True, **how,
            )  # fmt: skip
            cache.crop(-1)  # forget the last token again
            return out

        yield batch, last


@torch.no_grad()
def letters_after(
    function: Callable,
    rows: Sequence[Sequence[int]],
    letters: Sequence[int],
    changes: Sequence[Sequence[Head]],
    values: Tensor,
    budget: int = 6_000,
) -> Tensor:
    """The logits of these letters as the next token, [change, row, letter].

    Each change is a list of heads to silence. An empty list leaves the model as it is. `values`
    is [row, block, head, 64].
    """
    out = torch.zeros(len(changes), len(rows), len(letters))
    for batch, last in batches(rows, budget):
        for number, some in enumerate(changes):
            with silenced(function, some, values[batch]):
                out[number, batch] = last().logits[:, -1, letters].float().cpu()
    return out


@torch.no_grad()
def written(rows: Sequence[Sequence[int]], budget: int = 6_000) -> Tensor:
    """What every head writes at the last position, as [row, block, head, 64]."""
    caught: list[Tensor] = []
    out = torch.empty(0)

    def catch(module, inputs) -> None:
        caught.append(inputs[0][:, -1])

    try:
        for layer in joiners():
            layer.register_forward_pre_hook(catch)
        for batch, last in batches(rows, budget):
            caught.clear()
            last()
            found = torch.stack(caught, 1).unflatten(-1, (-1, SIZE)).float().cpu()
            out = out if len(out) else torch.zeros(len(rows), *found.shape[1:])
            out[batch] = found
    finally:
        core.unhook(core.load()[1])
    return out


def without_letter(values: Tensor) -> Tensor:
    """What each head writes, averaged over the four versions of a prompt.

    The versions follow each other and only differ in the letter. So the average knows the question,
    but not which letter it was.
    """
    groups = values.unflatten(0, (-1, 4))
    return groups.mean(1, keepdim=True).expand_as(groups).flatten(0, 1)


def pull(logits: Tensor) -> Tensor:
    """How far the named letter stands above the other three, averaged over all the prompts.

    `logits` is [..., prompt, letter], and prompt t names letter t % 4. If the letter that a prompt
    names makes no difference, this is exactly zero.
    """
    named = logits.unflatten(-2, (-1, 4)).diagonal(dim1=-2, dim2=-1)
    others = (logits.unflatten(-2, (-1, 4)).sum(-1) - named) / 3
    return (named - others).mean((-2, -1))


def scan(
    function: Callable,
    rows: Sequence[Sequence[int]],
    letters: Sequence[int],
    blocks: Sequence[int] | None = None,
) -> Tensor:
    """How much of the pull is lost when we silence one head at a time, as [block, head].

    `rows` holds the four versions of each prompt, one after the other. If you only want some of
    the `blocks`, the heads of the others get a zero.
    """
    count = core.load()[1].config.num_attention_heads
    tried = [head for head in everyone() if blocks is None or head[0] in blocks]
    values = without_letter(written(rows))
    strength = pull(letters_after(function, rows, letters, [[], *([one] for one in tried)], values))
    scores = torch.zeros(len(joiners()), count)
    for (block, head), left in zip(tried, strength[1:], strict=True):
        scores[block, head] = strength[0] - left
    return scores


def ranked(scores: Tensor) -> list[Head]:
    """All heads, from the one that carries most of the pull to the one that carries least."""
    order = scores.flatten().argsort(descending=True).tolist()
    return [divmod(place, scores.shape[1]) for place in order]


def choose(
    function: Callable, rows: Sequence[Sequence[int]], letters: Sequence[int], most: int = 10
) -> tuple[Tensor, list[Head]]:
    """The score of every head, and the fewest of the best that take away nine tenths of the pull."""
    scores = scan(function, rows, letters)
    best, values = ranked(scores)[:most], without_letter(written(rows))
    sets = [best[:count] for count in range(most + 1)]
    left = pull(letters_after(function, rows, letters, sets, values)).tolist()
    return scores, next(some for some, rest in zip(sets, left) if rest < left[0] / 10)


@torch.no_grad()
def looks(rows: Sequence[Sequence[int]], budget: int = 4_000) -> list[Tensor]:
    """How each head shares out its attention at the last position: [block, head, token] per row."""
    model, out = core.load()[1], [torch.empty(0)] * len(rows)
    usual = model.config._attn_implementation
    try:
        model.set_attn_implementation("eager")  # the faster ways don't return the attention
        for batch, last in batches(rows, budget):
            shares = torch.stack(last(output_attentions=True).attentions, 1)[:, :, :, -1]
            for place, row in enumerate(batch):
                out[row] = shares[place, :, :, -len(rows[row]) :].float().cpu()
    finally:
        model.set_attn_implementation(usual)
    return out


def neighbours(chosen: Sequence[Head], count: int, seed: int = 0) -> list[list[Head]]:
    """Random sets as large as `chosen`, from the same blocks but without any of its heads."""
    rng, heads = random.Random(seed), core.load()[1].config.num_attention_heads
    out = []
    for _ in range(count):
        some: list[Head] = []
        for block, _ in chosen:
            free = [
                (block, head) for head in range(heads)
                if (block, head) not in chosen and (block, head) not in some
            ]  # fmt: skip
            some.append(rng.choice(free))
        out.append(some)
    return out
