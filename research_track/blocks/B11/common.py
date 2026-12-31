"""What the five studies of this block share: GPT-2, intervals, results and figures.

`states[k]` is always the residual stream after k blocks, so k = 0 is the embedding.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from functools import lru_cache, wraps
from pathlib import Path
from typing import NamedTuple

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from matplotlib.figure import Figure
from torch import Tensor

HERE = Path(__file__).parent
MODEL = "gpt2"
REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
LAYERS, HEADS, WIDTH = 12, 12, 768
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID, EMPTY = "#1f2328", "#59636e", "#d9dee3", "#eef1f4"

KeysValues = tuple[Tensor, Tensor]


class Step(NamedTuple):
    """One code cell of the notebooks. It stands where the guide shows a command."""

    run: str
    write: tuple[str, ...] = ()  # the functions you write just before it
    solved: str = ""  # the same cell in the solutions notebook, if it differs


def cache_kwargs(output) -> dict:
    """Pass the previous step's keys and values back under this model's cache argument name."""
    # Transformers renamed both the output field and the input argument between 5.23 and 5.27.
    name = "cache" if "cache" in output else "past_key_values"
    return {name: output[name]}


# GPT-2 Small


@lru_cache(maxsize=1)
def load():
    """Load the pinned checkpoint from the local cache, without touching the network."""
    from transformers import AutoTokenizer, GPT2LMHeadModel

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    model = GPT2LMHeadModel.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    return tokenizer, model.eval().requires_grad_(False)


def tokens(text: str, start: bool = True) -> list[int]:
    """The token ids of a text, with GPT-2's start token in front unless you say otherwise."""
    tokenizer, _ = load()
    return [tokenizer.bos_token_id] * start + tokenizer(text).input_ids


def clear_hooks() -> int:
    """Take away every hook that isn't from Transformers itself. Return how many there were.

    A run that crashes can leave its hooks on GPT-2, and then the corrected code fails as well.
    """
    count = 0
    for module in load()[1].modules():
        for hooks in (module._forward_pre_hooks, module._forward_hooks):
            ours = [
                key
                for key, hook in hooks.items()
                if not str(getattr(hook, "__module__", "")).startswith("transformers")
            ]
            for key in ours:
                del hooks[key]
            count += len(ours)
    return count


def cleans_up(run: Callable) -> Callable:
    """GPT-2 has no hooks when this starts or ends, even if you stop the cell in the middle."""

    @wraps(run)
    def guarded(*args, **kwargs):
        clear_hooks()
        try:
            return run(*args, **kwargs)
        finally:
            clear_hooks()

    return guarded


def embed(ids: Tensor) -> Tensor:
    _, model = load()
    return model.transformer.wte(ids) + model.transformer.wpe(torch.arange(ids.shape[1]))


def read_heads(index: int, resid: Tensor, earlier: KeysValues | None = None) -> tuple[Tensor, ...]:
    """The queries, keys and values of one block, and who may look at whom."""
    _, model = load()
    block = model.transformer.h[index]
    query, key, value = (
        part.unflatten(-1, (HEADS, WIDTH // HEADS)).transpose(1, 2)
        for part in block.attn.c_attn(block.ln_1(resid)).split(WIDTH, dim=-1)
    )
    if earlier:
        count = len(resid)
        key = torch.cat([earlier[0].expand(count, -1, -1, -1), key], dim=2)
        value = torch.cat([earlier[1].expand(count, -1, -1, -1), value], dim=2)
    length, total = query.shape[2], key.shape[2]
    return query, key, value, torch.ones(length, total, dtype=torch.bool).tril(total - length)


def attention(index: int, resid: Tensor, earlier: KeysValues | None = None) -> Tensor:
    """Where the heads of one block look, as `[text, head, position, earlier position]`."""
    query, key, _, causal = read_heads(index, resid, earlier)
    scores = query @ key.mT / math.sqrt(WIDTH // HEADS)
    return scores.masked_fill(~causal, -math.inf).softmax(-1)


def run_block(
    index: int, resid: Tensor, earlier: KeysValues | None = None, looks: Tensor | None = None
) -> tuple[Tensor, KeysValues]:
    """Run one block on `[text, position, 768]`. Return the new state, keys and values.

    Pass the keys and values of `earlier` positions to continue a text from the middle. Pass
    `looks` if the heads shall look somewhere else than they would.
    """
    _, model = load()
    block = model.transformer.h[index]
    query, key, value, causal = read_heads(index, resid, earlier)
    if looks is None:
        mixed = F.scaled_dot_product_attention(query, key, value, attn_mask=causal)
    else:
        mixed = looks @ value
    resid = resid + block.attn.c_proj(mixed.transpose(1, 2).flatten(2))
    return resid + block.mlp(block.ln_2(resid)), (key, value)


def next_word(resid: Tensor) -> Tensor:
    """Scores for the next token, from the final state of a position."""
    _, model = load()
    return model.lm_head(model.transformer.ln_f(resid))


# Uncertainty


def wilson(hits: int, count: int) -> list[float]:
    """A 95% interval for a rate. It stays inside 0 and 1 for small counts."""
    z = 1.96
    rate, spread = hits / count, z * z / count
    middle = (rate + spread / 2) / (1 + spread)
    half = z * math.sqrt(rate * (1 - rate) / count + spread / (4 * count)) / (1 + spread)
    return [max(0.0, middle - half), min(1.0, middle + half)]


def interval(values: Tensor, seed: int = 0, draws: int = 4000, block: int = 1) -> list[float]:
    """A 95% bootstrap interval for a mean over independent items.

    If neighbors depend on each other, draw whole blocks of them.
    """
    generator, count = torch.Generator().manual_seed(seed), len(values)
    starts = torch.randint(count, (draws, math.ceil(count / block)), generator=generator)
    picks = (starts[..., None] + torch.arange(block)).flatten(1)[:, :count] % count
    return values.float()[picks].mean(1).quantile(torch.tensor([0.025, 0.975])).tolist()


# Results and figures


def readable(value):
    if isinstance(value, dict):
        return {key: readable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [readable(item) for item in value]
    return round(value, 6) if isinstance(value, float) else value


def saved(week: str) -> dict:
    return json.loads((HERE / "results" / f"{week}.json").read_text(encoding="utf-8"))


def style(axis, grid: str = "x") -> None:
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.tick_params(length=0, colors=MUTED, labelsize=10)
    if grid:
        axis.grid(axis=grid, color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)


def titled(figure, title: str):
    figure.suptitle(title, x=0.012, ha="left", fontsize=13, fontweight="bold", color=INK)
    return figure


def command(
    week: str,
    experiment: Callable[[], dict],
    summary: Callable[[dict], str],
    draw: Callable[[dict], Figure],
    *,
    save: bool = False,
) -> None:
    """Print one experiment. With --save, also update its result file and its figure."""
    result = readable(experiment())
    print(summary(result))
    if save:
        text = json.dumps(result, indent=1) + "\n"
        (HERE / "results" / f"{week}.json").write_text(text, encoding="utf-8")
        plt.switch_backend("Agg")
        draw(saved(week)).savefig(HERE / "figures" / f"{week}.png", dpi=150, facecolor="white")
