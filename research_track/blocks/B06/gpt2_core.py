"""What the five GPT-2 experiments of this block share.

`states[:, k]` is always the residual stream after k blocks, so k = 0 is the embedding and
k = 12 is what the final normalization reads.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable, Sequence
from functools import lru_cache
from pathlib import Path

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


# The model


@lru_cache(maxsize=1)
def load():
    """Load the pinned checkpoint from the local cache, without touching the network."""
    from transformers import AutoTokenizer, GPT2LMHeadModel

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    model = GPT2LMHeadModel.from_pretrained(
        MODEL, revision=REVISION, local_files_only=True, attn_implementation="eager"
    )
    return tokenizer, model.eval().requires_grad_(False)


def token(word: str) -> int:
    """The id of a word that GPT-2 stores as one token. Include the leading space."""
    tokenizer, _ = load()
    (single,) = tokenizer(word).input_ids
    return single


def encode(texts: Sequence[str]) -> Tensor:
    """Token ids after a beginning-of-text token. All texts must have the same length."""
    tokenizer, _ = load()
    rows = [[tokenizer.bos_token_id, *tokenizer(text).input_ids] for text in texts]
    lengths = sorted({len(row) for row in rows})
    if len(lengths) != 1:
        raise ValueError(f"The texts have {lengths} tokens. Pass texts of one length.")
    return torch.tensor(rows)


KeysValues = tuple[Tensor, Tensor]


def run_block(
    index: int, resid: Tensor, earlier: KeysValues | None = None
) -> tuple[Tensor, KeysValues]:
    """Run one block on `[text, position, 768]`. Return the new state, keys and values.

    Pass the keys and values of `earlier` positions to continue a text from the middle.
    Calling the stock block alone would let a position see later ones: with eager attention, as
    loaded here, the library adds the causal mask outside the block.
    """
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
    mixed = F.scaled_dot_product_attention(query, key, value, attn_mask=causal(query, key))
    resid = resid + block.attn.c_proj(mixed.transpose(1, 2).flatten(2))
    return resid + block.mlp(block.ln_2(resid)), (key, value)


def causal(query: Tensor, key: Tensor) -> Tensor:
    """True where a position may look: at itself and at everything before it."""
    length, total = query.shape[2], key.shape[2]
    return torch.ones(length, total, dtype=torch.bool).tril(total - length)


def embed(tokens: Tensor) -> Tensor:
    _, model = load()
    return model.transformer.wte(tokens) + model.transformer.wpe(torch.arange(tokens.shape[1]))


def states(tokens: Tensor) -> Tensor:
    """The residual stream as [text, blocks run, position, 768], with 13 states per position."""
    kept = [embed(tokens)]
    for index in range(LAYERS):
        kept.append(run_block(index, kept[-1])[0])
    return torch.stack(kept, dim=1)


def lens(resid: Tensor) -> Tensor:
    """Read a state as if it were the last one. Returns one score per vocabulary token."""
    _, model = load()
    return model.lm_head(model.transformer.ln_f(resid))


class Receiver:
    """A prompt with one marked word. Put any state in its place and read the next word.

    Tokens before the mark can't see it, so their keys and values are computed once.
    """

    def __init__(self, text: str, mark: str = " x") -> None:
        tokens = encode([text])
        self.position = int((tokens[0] == token(mark)).nonzero()[-1])
        embedded = embed(tokens)
        self.after = embedded[:, self.position :]  # the mark and what follows, before any block
        self.prefix = []
        resid = embedded[:, : self.position]
        for index in range(LAYERS):
            resid, kept = run_block(index, resid)
            self.prefix.append(kept)

    def read(self, donors: Tensor, block: int) -> Tensor:
        """Replace the marked word's state just before `block`. Returns [donor, vocabulary]."""
        resid = self.after.expand(len(donors), -1, -1)
        for index in range(LAYERS):
            if index == block:
                resid = torch.cat([donors[:, None], resid[:, 1:]], dim=1)
            resid, _ = run_block(index, resid, self.prefix[index])
        return lens(resid[:, -1])


# Uncertainty


def wilson(hits: int, count: int) -> list[float]:
    """A 95% interval for a rate. It stays inside 0 and 1 for small counts."""
    z = 1.96
    rate, spread = hits / count, z * z / count
    middle = (rate + spread / 2) / (1 + spread)
    half = z * math.sqrt(rate * (1 - rate) / count + spread / (4 * count)) / (1 + spread)
    return [middle - half, middle + half]


def interval(values: Tensor, seed: int = 0, draws: int = 4000) -> list[float]:
    """A 95% bootstrap interval for a mean over independent items."""
    generator = torch.Generator().manual_seed(seed)
    picks = torch.randint(len(values), (draws, len(values)), generator=generator)
    return values.float()[picks].mean(1).quantile(torch.tensor([0.025, 0.975])).tolist()


# Results and figures


def readable(value):
    if isinstance(value, dict):
        return {key: readable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [readable(item) for item in value]
    return round(value, 3) if isinstance(value, float) else value


def saved(week: str) -> dict:
    return json.loads((HERE / "results" / f"{week}.json").read_text(encoding="utf-8"))


def style(axis, grid: str = "x") -> None:
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.tick_params(length=0, colors=MUTED, labelsize=10)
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
) -> None:
    """Print one experiment. With --save, also update its result file and its figure."""
    parser = argparse.ArgumentParser(description=experiment.__doc__)
    parser.add_argument("--save", action="store_true", help="update the saved result and figure")
    save = parser.parse_args().save
    result = readable(experiment())
    print(summary(result))
    if save:
        text = json.dumps(result, indent=1) + "\n"
        (HERE / "results" / f"{week}.json").write_text(text, encoding="utf-8")
        plt.switch_backend("Agg")
        draw(saved(week)).savefig(HERE / "figures" / f"{week}.png", dpi=150, facecolor="white")
