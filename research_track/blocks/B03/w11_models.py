"""W11 in more models: the giants of six models from their weights, and what erasing giants does.

This run takes minutes, so it isn't in the notebook. We noticed in GPT-2, SmolLM2 and Qwen2.5 that
the coordinates which later layers read least turn out to be the largest ones. Then we tested it on
three models that we hadn't looked at: `FRESH`.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from typing import Any

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from matplotlib.figure import Figure
from torch import Tensor

from . import decoders, w11, w11b
from . import gpt2_core as core

MODELS = tuple(decoders.MODELS)
STEPS = 0.05, 0.1, 0.2, 0.4  # lengths of a push, as shares of a typical state's length
# Name -> repository and revision. We hadn't opened these when we wrote the prediction down.
FRESH = {
    "GPT-2 Medium": ("openai-community/gpt2-medium", "6dcaa7a952f72f9298047fd5137cd6e4f05f41da"),
    "Gemma 3 1B": ("google/gemma-3-1b-it", "dcc83ea841ab6100d6b47a070329e1ba4cf78752"),
    "Qwen3 1.7B": ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"),
}
CLOSE = 3  # we call a coordinate a giant if it's among this many largest ones


# Three models we hadn't opened


def fresh_readers(name: str, model: Any, after: int) -> list[w11b.Reader]:
    """The later readers, as in `w11b.later_readers`, for the designs of the fresh models."""
    found: list[w11b.Reader] = []
    if name == "GPT-2 Medium":
        for block in model.transformer.h[after:]:
            found.append((block.ln_1.weight, block.attn.c_attn.weight))
            found.append((block.ln_2.weight, block.mlp.c_fc.weight))
        norm = model.transformer.ln_f.weight
    else:
        gemma = name.startswith("Gemma")
        more = 1.0 if gemma else 0.0  # Gemma stores its gains minus 1
        for block in model.model.layers[after:]:
            heads, mlp = block.self_attn, block.mlp
            before_mlp = (
                block.pre_feedforward_layernorm if gemma else block.post_attention_layernorm
            )
            looks = heads.q_proj.weight, heads.k_proj.weight, heads.v_proj.weight
            found.append((block.input_layernorm.weight.float() + more, torch.cat(looks).T.float()))
            gated = torch.cat([mlp.gate_proj.weight, mlp.up_proj.weight]).T.float()
            found.append((before_mlp.weight.float() + more, gated))
        norm = model.model.norm.weight.float() + more
    vocabulary = model.lm_head.weight.float()
    return [*found, (norm, (vocabulary - vocabulary.mean(0)).T)]


def fresh_model(name: str) -> dict:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    repository, revision = FRESH[name]
    where = {"revision": revision, "local_files_only": True}
    tokenizer: Any = AutoTokenizer.from_pretrained(repository, **where)
    model = AutoModelForCausalLM.from_pretrained(repository, dtype=torch.float32, **where).eval()
    start = tokenizer.bos_token_id
    if start is None:
        start = tokenizer.convert_tokens_to_ids(decoders.START)
    saved = json.loads((core.HERE / "passages.json").read_text(encoding="utf-8"))
    rows = [
        [start, *tokenizer(text, add_special_tokens=False).input_ids[: w11b.WORDS]]
        for text in saved
    ]
    tokens = torch.tensor([row for row in rows if len(row) == w11b.WORDS + 1])
    states = model(tokens, output_hidden_states=True).hidden_states
    blocks = len(states) - 1
    half, late = (round(share * blocks) for share in (w11b.HALF, w11b.LATE))
    readers = fresh_readers(name, model, half)
    aside = w11b.texts.MEASURED
    return from_weights(
        readers,
        {f"after {k}": w11.shares(states[k][aside:, 1:]) for k in (half, late)},
        half,
        blocks,
    )


def from_weights(
    readers: list[w11b.Reader], shares: dict[str, Tensor], half: int, blocks: int
) -> dict:
    strength, late = w11b.reading_strength(readers).float(), list(shares.values())[-1]
    return {
        "blocks": blocks,
        "coordinates": strength.shape[1],
        "read after": half,
        "least read": w11b.least_read(strength, shares),
        "next strength": strength[0].sort().values[w11b.SHOWN].item(),
        "largest": {when: w11b.largest(strength, share) for when, share in shares.items()},
        "giants found": w11b.giants_found(strength, w11b.gains_alone(readers), late),
    }


def ordinary() -> dict:
    """W11 pushed GPT-2's states equally far along 25 coordinates, picked at random. Does the
    reading strength put them in the same order as the damage?"""
    pushed = core.saved("W11")["pushes"]["other coordinates"]
    model = decoders.load("GPT-2")
    strength = w11b.reading_strength(w11b.later_readers(model, model.at_depth(w11b.HALF)))[0]
    chosen = strength[[int(axis) for axis in pushed]]
    ranks = torch.stack([chosen, torch.tensor(list(pushed.values()))]).argsort(1).argsort(1)
    return {
        "coordinates": len(pushed),
        "strengths": [chosen.min().item(), chosen.max().item()],
        "damages": [min(pushed.values()), max(pushed.values())],
        "rank correlation": torch.corrcoef(ranks.float())[0, 1].item(),
    }


# Short and long pushes


def head_modules(model: decoders.Decoder, after: int) -> Iterable[torch.nn.Module]:
    blocks: Any = model.blocks
    return [getattr(block, "self_attn", None) or block.attn for block in blocks[after:]]


def on_the_start(panel: w11b.Panel, words: Tensor) -> float:
    """The share of attention that later heads put on the start token, from the fourth word on."""
    found: list[float] = []

    def keep(module, args, output) -> None:
        found.append(output[1][:, :, 4:, 0].mean().item())

    hooks = [heads.register_forward_hook(keep) for heads in head_modules(panel.model, panel.after)]
    try:
        panel.predict(words)
    finally:
        for hook in hooks:
            hook.remove()
    return sum(found) / len(found)


def pushes(name: str) -> dict:
    """Push along the two largest coordinates and three random directions, up and down."""
    model = decoders.load(name)
    panel = w11b.Panel(model, w11b.passages(model), model.at_depth(w11b.HALF))
    typical = panel.aside.norm(dim=-1).median().item()
    generator = torch.Generator().manual_seed(0)
    ways = F.normalize(torch.randn(3, model.width, generator=generator), dim=-1)
    big = panel.shares.argsort(descending=True)[:2].tolist()
    directions = {"random": ways} | {
        str(axis): F.one_hot(torch.tensor([axis]), model.width).float() for axis in big
    }

    def damage(way: Tensor, length: float) -> dict:
        return panel.measure(*(panel.words + length * typical * one for one in way))

    longest = STEPS[-1] * typical
    return {
        "typical length": typical,
        "damage": {
            label: {
                side: {str(step): damage(sign * way, step) for step in STEPS}
                for side, sign in (("up", 1), ("down", -1))
            }
            for label, way in directions.items()
        },
        "at the start token": {str(axis): panel.start[0, 0, axis].item() for axis in big},
        "attention on the start token": {
            "unedited": on_the_start(panel, panel.words),
            **{
                f"{label} {side}": on_the_start(panel, panel.words + sign * longest * way[0])
                for label, way in directions.items()
                for side, sign in (("up", 1), ("down", -1))
            },
        },
    }


# The experiment


@torch.no_grad()
def experiment(models: Sequence[str] = MODELS, fresh: Sequence[str] = tuple(FRESH)) -> dict:
    """Name giants from the weights of six models. Erase and push the giants of three."""
    result: dict = {"models": {}, "pushes": {}, "fresh": {}}
    for name in models:
        row = w11b.one_model(name, w11b.reading_strength, edited=2)
        del row["points"]
        result["models"][name] = row
        result["pushes"][name] = pushes(name)
    result["ordinary"] = ordinary()
    decoders.load.cache_clear()
    for name in fresh:
        result["fresh"][name] = fresh_model(name)
    return result


# What we print and draw


def summary(result: dict) -> str:
    """Every number that the guide quotes."""
    lines = []
    for name, row in result["models"].items():
        lines += [*w11b.weights_table(name, row), *w11b.edits_table(row), ""]
    for name, row in result["fresh"].items():
        lines += [*w11b.weights_table(name, row), ""]
    rows = [*result["models"].values(), *result["fresh"].values()]
    lines.append(f"of the {w11b.SHOWN * len(rows)} giants in {len(rows)} models, we find")
    lines += [
        f"  {sum(row['giants found'][way]['giants'] for row in rows):>2} by {way}"
        for way in rows[0]["giants found"]
    ]
    lines.append("")
    for name, row in result["pushes"].items():
        lines += [
            f"{name}: damage from a push, by its share of a typical length ({row['typical length']:.0f})",
            f"  {'':<16}" + "".join(f"{100 * step:>9.0f}%" for step in STEPS),
        ]
        for label, sides in row["damage"].items():
            lines += [
                f"  {f'{label} {side}':<16}"
                + "".join(f"{one['damage']:>10.2f}" for one in steps.values())
                for side, steps in sides.items()
            ]
        start = ", ".join(
            f"{axis} is {value:,.0f}" for axis, value in row["at the start token"].items()
        )
        lines.append(f"  at the start token, {start}")
        lines.append("  attention on the start token, longest push:")
        lines += [
            f"    {label:<14}{100 * share:.0f}%"
            for label, share in row["attention on the start token"].items()
        ]
        lines.append("")
    plain = result["ordinary"]
    lines += [
        (
            f"GPT-2, {plain['coordinates']} other coordinates: strength "
            f"{plain['strengths'][0]:.2f} to {plain['strengths'][1]:.2f}, damage "
            f"{plain['damages'][0]:.0f} to {plain['damages'][1]:.0f}, rank correlation "
            f"{plain['rank correlation']:+.2f}"
        ),
        "size: share of the squared length of the words' states, and its place among all coordinates",
        "damage: 100 x KL divergence, over 12 texts",
    ]
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """For each model, the least-read coordinate and the share of the length that it holds."""
    rows = {**result["models"], **result["fresh"]}
    figure, axis = plt.subplots(figsize=(8.4, 0.55 * len(rows) + 1.3), layout="constrained")
    for y, row in enumerate(rows.values()):
        least = row["least read"][0]
        size = list(least["size"].values())[-1]
        axis.barh(y, 100 * size["share"], height=0.6, color=core.ORANGE)
        note = f"{least['axis']}, number {size['place']} of {row['coordinates']} by size"
        axis.text(100 * size["share"] + 1.5, y, note, va="center", color=core.INK)
    axis.set_yticks(
        range(len(rows)),
        [
            f"{name}\n{list(row['largest'])[-1]} of {row['blocks']} blocks"
            for name, row in rows.items()
        ],
    )
    axis.set_ylim(len(rows) - 0.5, -0.5)
    axis.set_xlim(0, 150)
    axis.set_xticks([0, 25, 50, 75, 100])
    axis.set_xlabel("Share of the squared length late in the model (%)", color=core.MUTED)
    core.style(axis)
    axis.tick_params(axis="y", colors=core.INK)
    return core.titled(figure, "The coordinate that later layers read least, and its size")


if __name__ == "__main__":
    core.command("W11_models", experiment, summary, draw)
