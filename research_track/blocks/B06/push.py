"""W27 and W28: move a small change forward through GPT-2 instead of building its Jacobian."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache

import torch
from torch import Tensor
from torch.func import jvp, vmap
from torch.nn.attention import SDPBackend, sdpa_kernel

from . import gpt2_core as core
from .w26 import pairs

Run = Callable[[Tensor], Tensor]

# Every country and every capital here is one token for GPT-2.
CAPITALS = pairs("""
    France: Paris, Japan: Tokyo, Italy: Rome, Germany: Berlin, Spain: Madrid, Russia: Moscow,
    China: Beijing, Egypt: Cairo, Greece: Athens, Poland: Warsaw, Austria: Vienna,
    Ireland: Dublin, Sweden: Stockholm, Norway: Oslo, Denmark: Copenhagen, Finland: Helsinki,
    Portugal: Lisbon, Turkey: Ankara, Iran: Tehran, Iraq: Baghdad, Syria: Damascus, Cuba: Havana,
    Peru: Lima, Thailand: Bangkok, Indonesia: Jakarta, Ukraine: Kiev, Hungary: Budapest,
    Belgium: Brussels, Canada: Ottawa, Australia: Canberra, India: Delhi, Pakistan: Islamabad,
    Afghanistan: Kabul, Lebanon: Beirut, Libya: Tripoli, Chile: Santiago, Tunisia: Tunis,
    Philippines: Manila, England: London, Israel: Jerusalem, Netherlands: Amsterdam,
    Switzerland: Bern, Korea: Seoul, Scotland: Edinburgh, Wales: Cardiff, Jamaica: Kingston""")
# The averaging texts. We wrote them to name no country, city or nationality.
TEXTS = (
    """My grandmother kept bees behind the kitchen garden. Every spring she would open the
    wooden boxes, lift out the frames one at a time, and check them for honey. She never wore
    gloves. If you move slowly, she told me, they will not mind you at all. I believed her until
    the day I dropped a frame.""",
    """The new version of the program is much faster, but it also uses more memory. Before you
    install it, close any open files and make a copy of your settings. If something goes wrong,
    you can return to the old version from the menu. Please report any problem that you find, and
    include the steps that led to it.""",
    """By the second half both teams were tired and the rain had not stopped. The goalkeeper
    slipped twice on the wet grass, and each time a defender cleared the ball just before the
    line. With four minutes left, the coach sent on a player who had not scored all season. You
    can probably guess what happened next.""",
    """Water expands when it freezes, which is unusual for a liquid. That is why ice floats, why
    pipes burst in winter, and why a lake freezes from the top down. Fish can survive below the
    ice because the water at the bottom stays a little warmer. Without this small accident of
    chemistry, life in cold places would look very different.""",
)
OTHER_TEXTS = (
    """The bus was late again, so we walked. My sister carried the cake and I carried everything
    else. Halfway up the hill the box began to lean, and she started laughing, which did not help.
    When we finally arrived, nobody noticed the cake at all, because the dog had already eaten the
    first one and was asleep under the table.""",
    """To make a simple bread, mix flour, salt, yeast and warm water in a large bowl. Leave the
    dough in a warm place until it has doubled in size. Fold it a few times, shape it into a round
    loaf, and let it rest again. Bake it in a very hot oven until the crust is dark and the bottom
    sounds hollow.""",
    """The committee agreed that the old library should stay open, but nobody could say who would
    pay for the roof. One member suggested a small tax. Another wanted to sell the building next
    door. After three hours they voted to meet again in a month, which is what they had done at
    every meeting since the summer.""",
    """Most stars are smaller and cooler than ours, and they burn their fuel so slowly that they
    will outlive it many times over. The large ones are bright and short lived. When such a star
    runs out of fuel, its core collapses within seconds, and for a few weeks it can shine as
    brightly as all the others around it together.""",
)
LENGTH = 48  # tokens we keep from each text


def tokens_of(texts: tuple[str, ...], piece: int = LENGTH) -> Tensor:
    """The first 48 tokens of each text, cut into pieces, each after a beginning-of-text token."""
    tokenizer, _ = core.load()
    kept = [tokenizer(" ".join(text.split())).input_ids[:LENGTH] for text in texts]
    pieces = torch.tensor(kept).reshape(-1, piece)
    start = torch.full((len(pieces), 1), tokenizer.bos_token_id)
    return torch.cat([start, pieces], dim=1)


def remaining_blocks(tokens: Tensor, layer: int, alone: bool = False) -> tuple[Run, Tensor]:
    """The computation after `layer` blocks, and the states that enter it.

    The beginning-of-text state is unlike any word's, so it stays fixed and out of sight. With
    `alone`, every word still reads the others as they were, but no change can cross to another
    word.
    """
    resid = core.states(tokens)[:, layer]
    first, words = resid[:, :1], resid[:, 1:]
    usual, state = [], resid
    for index in range(layer, core.LAYERS):
        state, kept = core.run_block(index, state)
        usual.append(kept)

    def run(states: Tensor) -> Tensor:
        state = torch.cat([first, states], dim=1)
        for index in range(layer, core.LAYERS):
            if alone:
                state = run_block_alone(index, state, usual[index - layer])
            else:
                state, _ = core.run_block(index, state)
        return state[:, 1:]

    return run, words


def run_block_alone(index: int, resid: Tensor, usual: core.KeysValues) -> Tensor:
    """Run one block in which a word's change can reach only that word."""
    _, model = core.load()
    block = model.transformer.h[index]
    query, key, value = (
        part.unflatten(-1, (core.HEADS, -1)).transpose(1, 2)
        for part in block.attn.c_attn(block.ln_1(resid)).split(core.WIDTH, dim=-1)
    )
    itself = torch.eye(resid.shape[1], dtype=torch.bool)
    scores = query @ usual[0].transpose(-1, -2)
    scores = torch.where(itself, (query * key).sum(-1, keepdim=True), scores)
    scores = scores.masked_fill(~core.causal(query, key), -torch.inf)
    pattern = (scores / key.shape[-1] ** 0.5).softmax(-1)
    own = pattern.diagonal(dim1=-2, dim2=-1)[..., None] * value
    mixed = pattern.masked_fill(itself, 0) @ usual[1] + own
    resid = resid + block.attn.c_proj(mixed.transpose(1, 2).flatten(2))
    return resid + block.mlp(block.ln_2(resid))


def push_all(push: Callable, run: Run, states: Tensor, vectors: Tensor, batch: int = 16) -> Tensor:
    """Call `push(run, states, vector)` for every vector, several at a time where possible."""
    # PyTorch can push a change through this version of attention, but not through the faster one.
    with sdpa_kernel(SDPBackend.MATH):
        together = vmap(push, in_dims=(None, None, 0))
        try:
            parts = [together(run, states, part) for part in vectors.split(batch)]
        except RuntimeError:  # some correct answers can't be batched, for example in-place ones
            parts = [torch.stack([push(run, states, v) for v in vectors])]
    return torch.cat(parts)


def with_slopes(run: Run, states: Tensor, change: Tensor) -> tuple[Tensor, Tensor]:
    """The final states, and their exact slope along one change."""
    with sdpa_kernel(SDPBackend.MATH):
        final, slope, *_ = jvp(run, (states,), (change,))
    return final, slope


@lru_cache(maxsize=8)
def country_states(sentence: str) -> Tensor:
    """States of the last word of the sentence, `[layer, country, 768]`, one row per country."""
    tokens = core.encode([sentence.format(country) for country in CAPITALS])
    return core.states(tokens)[:, :, -1].transpose(0, 1)


def places(scores: Tensor, right: Tensor) -> Tensor:
    """How many words score higher than the right one, so 0 is the best place."""
    return (scores > scores.gather(-1, right[..., None])).sum(-1)
