"""W29 in three models: is it the last place in SmolLM2 and Qwen2.5, too?

This run trains a dozen readers. It takes many minutes, so it isn't in the notebook. It uses a GPU if
there is one. GPT-2 appears with a second seed only, since W29b has the first.
"""

from __future__ import annotations

from collections.abc import Generator, Sequence
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from matplotlib.figure import Figure
from torch import Tensor

from . import decoders, w29, w29b
from . import gpt2_core as core
from . import vector_reader as vr

SEEDS = {"GPT-2": (1,), "SmolLM2": (0, 1), "Qwen2.5": (0, 1)}
# Shares of the depth: after 6 and before block 9 of GPT-2's 12, as in W29.
READ_AFTER, WRITE_BEFORE = 6 / 12, 9 / 12

KeysValues = tuple[Tensor, Tensor]


# The reader of W29 on another model


class Ported:
    """What `vector_reader` needs from `gpt2_core`, for any of our three models."""

    def __init__(self, name: str) -> None:
        with torch.device("cpu"):  # on a GPU, transformers would look for faster blocks online
            self.decoder = decoders.load(name)
        self.decoder.model.to(torch.get_default_device())
        self.LAYERS, self.WIDTH = self.decoder.layers, self.decoder.width
        self.token, self.lens = self.decoder.token, self.decoder.lens

    def load(self) -> tuple[Any, Any]:
        """The tokenizer, and the last two layers under the names they have in GPT-2."""
        _, _, norm, head = self.decoder._parts
        body = SimpleNamespace(ln_f=norm)
        return self.decoder.tokenizer, SimpleNamespace(transformer=body, lm_head=head)

    def encode(self, texts: Sequence[str]) -> Tensor:
        return self.decoder.encode(texts)

    def embed(self, tokens: Tensor) -> Tensor:
        return self.decoder.embed(tokens)

    def run_block(
        self, index: int, resid: Tensor, earlier: KeysValues | None = None
    ) -> tuple[Tensor, KeysValues]:
        """Run one block and return its keys and values, like `gpt2_core.run_block`."""
        if self.decoder.name == "GPT-2":
            return self.gpt2_block(index, resid, earlier)
        from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

        block: Any = self.decoder.blocks[index]
        attention, normed = block.self_attn, block.input_layernorm(resid)
        query, key, value = (
            part(normed).unflatten(-1, (-1, attention.head_dim)).transpose(1, 2)
            for part in (attention.q_proj, attention.k_proj, attention.v_proj)
        )
        start = earlier[0].shape[2] if earlier else 0
        places = torch.arange(start, start + resid.shape[1])[None]
        body: Any = self.decoder.model.model
        query, key = apply_rotary_pos_emb(query, key, *body.rotary_emb(resid, position_ids=places))
        # Several heads share one set of keys and values.
        shared = self.decoder.heads // key.shape[1]
        key, value = (one.repeat_interleave(shared, dim=1) for one in (key, value))
        mixed, kept = attend(query, key, value, earlier)
        resid = resid + attention.o_proj(mixed)
        return resid + block.mlp(block.post_attention_layernorm(resid)), kept

    def gpt2_block(
        self, index: int, resid: Tensor, earlier: KeysValues | None
    ) -> tuple[Tensor, KeysValues]:
        block: Any = self.decoder.blocks[index]
        query, key, value = (
            part.unflatten(-1, (self.decoder.heads, -1)).transpose(1, 2)
            for part in block.attn.c_attn(block.ln_1(resid)).split(self.WIDTH, dim=-1)
        )
        mixed, kept = attend(query, key, value, earlier)
        resid = resid + block.attn.c_proj(mixed)
        return resid + block.mlp(block.ln_2(resid)), kept


def attend(
    query: Tensor, key: Tensor, value: Tensor, earlier: KeysValues | None
) -> tuple[Tensor, KeysValues]:
    """Mix the values. Every position sees itself and what comes before it."""
    if earlier:
        old_key, old_value = (one.expand(len(query), -1, -1, -1) for one in earlier)
        key, value = torch.cat([old_key, key], dim=2), torch.cat([old_value, value], dim=2)
    mask = core.causal(query, key)
    mixed = F.scaled_dot_product_attention(query, key, value, attn_mask=mask)
    return mixed.transpose(1, 2).flatten(2), (key, value)


@contextmanager
def reading(name: str) -> Generator[Ported]:
    """Inside this block, `vector_reader` works on another model, and on a GPU if there is one.

    Words that are several tokens in this model leave the lists.
    """
    kept = {key: getattr(vr, key) for key in ("core", "READ_AFTER", "WRITE_BEFORE", "VECTORS")}
    lists = {kind: list(words) for kind, words in vr.WORDS.items()}
    try:
        with torch.device("cuda" if torch.cuda.is_available() else "cpu"):
            model = Ported(name)
            vr.core, vr.VECTORS = model, {}  # ty: ignore[invalid-assignment]
            for key, share in (("READ_AFTER", READ_AFTER), ("WRITE_BEFORE", WRITE_BEFORE)):
                setattr(vr, key, model.decoder.at_depth(share))
            for words in vr.WORDS.values():  # PLACES and the others are these same lists
                words[:] = [word for word in words if model.decoder.is_single(f" {word}")]
            yield model
    finally:
        for key, value in kept.items():
            setattr(vr, key, value)
        for kind, words in lists.items():
            vr.WORDS[kind][:] = words
        decoders.load.cache_clear()


# The experiment


def changes(ask: w29b.Ask, facts: list[vr.Facts]) -> dict:
    """W29's own surprise: no place in the sentence, another thing. Does the answer change?"""
    groups = vr.groups(facts, "thing")
    changed = sum(
        round(w29.swap_test(lambda some: ask(vr.NO_PLACE, some), group, "thing") * len(group))
        for group in groups
    )
    return w29.rate([index < changed for index in range(len(facts))])


def one_reader(name: str, seed: int) -> dict:
    """Both readers of W29b for one model and one seed."""
    with reading(name):
        tested, facts = w29b.sentences(), vr.draw_facts(w29.TESTED, seed=9, part="test")
        found: dict = {}
        for label, both_orders in ((w29b.ONE_ORDER, False), (w29b.BOTH_ORDERS, True)):
            ask = w29b.about_where(vr.train(w29b.rows(both_orders), w29.STEPS, seed))
            found[label] = {
                "one place": w29b.one_place(ask),
                "two places": w29b.measure(w29b.two_places, ask, tested),
                "no place, another thing": changes(ask, facts),
            }
        return found


def one_model(name: str) -> dict:
    """What we need once for each model: its sizes, its words and what a probe finds."""
    with reading(name) as model:
        return {
            "blocks": model.LAYERS,
            "read after": vr.READ_AFTER,
            "write before": vr.WRITE_BEFORE,
            "words that are one token": {kind: len(words) for kind, words in vr.WORDS.items()},
            "probes": w29b.probes(w29b.two_places, w29b.sentences()),
        }


def experiment(models: Sequence[str] = tuple(SEEDS)) -> dict:
    """Train both readers of W29b on each model, and ask about two places."""
    return {
        name: {
            **one_model(name),
            "seeds": {str(seed): one_reader(name, seed) for seed in SEEDS[name]},
        }
        for name in models
    }


# What we print and draw


def named(shares: dict) -> dict:
    """Of the answers that name one of the two places, how many name the last one? True first."""
    true, other = (round(shares[kind]["rate"] * shares["answers"]) for kind in ("true", "other"))
    return {"last": other, "either": true + other}


def summary(result: dict) -> str:
    """Every number that the guide quotes."""
    percent, lines = w29.percent, []
    for name, row in result.items():
        words = ", ".join(f"{kind} {n}" for kind, n in row["words that are one token"].items())
        lines.append(
            f"{name}: {row['blocks']} blocks, state after {row['read after']}, "
            f"written back before block {row['write before']}. Words: {words}"
        )
        lines.append(f"  {'':<45}{'true place':<19}{'other place':<19}neither")
        for learned, orders in row["probes"].items():
            for order, shares in orders.items():
                text = f"probe {learned}, true {order.removeprefix('place ')}"
                lines.append(f"  {text:<58}{w29b.cells(shares)}")
        for seed, readers in row["seeds"].items():
            for label, reader in readers.items():
                lines.append(f"  seed {seed}, {label}")
                for order, shares in reader["two places"].items():
                    text = f"    two places, {f'true {order}':<31}{w29b.cells(shares)}"
                    if instead := shares.get("says most often instead"):
                        text += (
                            f"  most often *{instead['word']}*, {instead['times']} of "
                            f"{shares['answers']}"
                        )
                    lines.append(text)
                one = named(reader["two places"][w29b.FIRST])
                lines.append(
                    f"    of the {one['either']} answers that name one of the two when the true "
                    f"place comes first, {one['last']} name the last"
                )
                old = reader["one place"]
                rates = [old[w29b.LAST], old[w29b.FIRST], reader["no place, another thing"]]
                last, first, thing = (percent(one["rate"]) for one in rates)
                lines.append(
                    f"    one place: right for {last} when last, {first} when first. No place: "
                    f"another thing changes {thing}"
                )
        lines.append("")
    return "\n".join(lines).rstrip()


def draw(result: dict) -> Figure:
    """Two places, the true one first: what each reader says, for each model and seed."""
    bars = [
        (f"{name}, seed {seed}", label, reader["two places"][w29b.FIRST])
        for name, row in result.items()
        for label in (w29b.ONE_ORDER, w29b.BOTH_ORDERS)
        for seed, readers in row["seeds"].items()
        for reader in (readers[label],)
    ]
    figure, axes = plt.subplots(
        1, 2, figsize=(9.2, 0.42 * len(bars) / 2 + 1.7), sharey=True, layout="constrained"
    )
    colors = dict(zip(w29b.KINDS, (core.BLUE, core.ORANGE, core.GRID), strict=True))
    for axis, label in zip(axes, (w29b.ONE_ORDER, w29b.BOTH_ORDERS), strict=True):
        shown = [(tick, shares) for tick, which, shares in bars if which == label]
        for y, (_, shares) in enumerate(shown):
            left = 0.0
            for kind, color in colors.items():
                value = 100 * shares[kind]["rate"]
                axis.barh(y, value, left=left, height=0.7, color=color)
                if value >= 9:
                    ink = core.INK if kind == "neither" else "white"
                    text = w29.percent(value / 100)
                    axis.text(left + value / 2, y, text, ha="center", va="center", color=ink)
                left += value
        axis.set_yticks(range(len(shown)), [tick for tick, _ in shown])
        axis.set_xlim(0, 100)
        axis.set_xticks([])
        axis.set_title(f"Readers {label}", loc="left", fontsize=11, color=core.INK)
        core.style(axis)
        axis.spines["bottom"].set_visible(False)
        axis.tick_params(axis="y", colors=core.INK)
    axes[0].invert_yaxis()
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for color in colors.values()]
    names = ["the place where it happened", "the other place", "neither"]
    figure.legend(handles, names, loc="outside lower center", ncols=3, frameon=False)
    return core.titled(figure, "In the OFFICE, Emma talked about the garden. Where did it happen?")


if __name__ == "__main__":
    core.command("W29_models", experiment, summary, draw)
