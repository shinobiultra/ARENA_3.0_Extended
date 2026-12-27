"""W03 in three models: do the blocks with induction heads gain most from an open mask?

This run takes minutes, so it isn't in the notebook. First we find the induction heads of GPT-2,
SmolLM2 and Qwen2.5 on repeated random words. Then we open the mask of one block at a time, as in
W03, and give the heads of Qwen2.5 the test of W03b.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from matplotlib.figure import Figure
from torch import Tensor

from . import decoders, w03, w03b
from . import gpt2_core as core

MODELS = tuple(decoders.MODELS)


def gains(model: decoders.Decoder, texts: int) -> dict[str, Tensor]:
    """The change in loss when one block gets another rule, `[block, text]` for each rule."""
    tokens = w03b.course_pages(model, texts, w03.LENGTH)
    words = tokens.shape[1]
    places = torch.arange(1, words - 1, w03.STEP)
    loss = w03b.Loss(model, tokens, places)
    states = model.states(tokens)
    usual = loss(states[:, -1])
    rules = dict(zip(w03.RULES, w03.rules(words), strict=True))
    found = {}
    for rule in (w03.NONE, w03.BUT_NEXT):
        rows = []
        for index in range(model.layers):
            resid = model.run_block(index, states[:, index], rules[rule])
            rows.append(loss(model.run_from(index + 1, resid)) - usual)
        found[rule] = torch.stack(rows)
    return found | {"usual": usual}


def average(change: Tensor) -> dict:
    """A mean change of the loss, `[text]`, with its interval over texts."""
    return {"change": change.mean().item(), "interval": core.interval(change)}


WORD, HISTORY, BOTH = "another next word", "another history", "both"


def word_or_history(model: decoders.Decoder, texts: int) -> dict[str, list[float]]:
    """A key depends on the word and on everything before it. Change the next word, its history or
    both, at one place at a time, with what another text has there. How much attention does the
    next word still get from the old query? One number per head, block by block."""
    tokens = w03b.course_pages(model, texts, w03b.LENGTH)
    others, places = tokens.roll(1, 0), torch.arange(w03b.FIRST, w03b.LENGTH, w03b.STEP)
    states = model.states(tokens)
    own = [w03b.heads_and_values(model, one, states[:, one])[0] for one in range(model.layers)]
    keys = {kind: [heads.key.clone() for heads in own] for kind in (WORD, HISTORY)}
    keys[BOTH] = [heads.key.roll(1, 0) for heads in own]  # simply what the other text has there
    for place in (places + 1).tolist():
        for kind, before, word in ((WORD, tokens, others), (HISTORY, others, tokens)):
            changed = model.states(torch.cat([before[:, :place], word[:, place : place + 1]], 1))
            for index, key in enumerate(keys[kind]):
                heads, _ = w03b.heads_and_values(model, index, changed[:, index])
                key[:, :, place] = heads.key[:, :, -1]
    found = {}
    for kind, new in keys.items():
        rows = [
            w03b.new_next_key(heads, w03b.Heads(heads.query, key), torch.ones_like(key), places)
            for heads, key in zip(own, new, strict=True)
        ]
        found[kind] = torch.stack([row[w03b.CHANGED].mean((0, 2)) for row in rows])
    return {kind: rows.flatten().tolist() for kind, rows in found.items()}


def keepers(row: dict, least: float = 0.2) -> dict[str, int]:
    """Heads that keep more than half of their attention on the next word when another word stands
    before it. How many also keep it after each of the three other changes?"""
    every = row["every head"]
    kept = [
        one
        for one, value in enumerate(every["own"])
        if value >= least and every["changed"][one] > 0.5 * value
    ]
    return {"heads": len(kept)} | {
        kind: sum(every[kind][one] > 0.5 * every["own"][one] for one in kept)
        for kind in (WORD, HISTORY, BOTH)
    }


def one_model(name: str, texts: int) -> dict:
    model = decoders.load(name)
    scores = w03b.induction_scores(model)  # [block, head], measured before we open any mask
    with_heads = (scores > w03b.HIGH).any(1)
    first = int(with_heads.nonzero()[0, 0])
    found = gains(model, texts)
    through_next = found[w03.NONE] - found[w03.BUT_NEXT]  # [block, text]
    later = torch.arange(model.layers) > first
    groups = {
        "before the first induction head": torch.arange(model.layers) < first,
        "blocks with induction heads": with_heads,
        "later blocks without any": later & ~with_heads,
    }
    result = {
        "of blocks": model.layers,
        "loss": found["usual"].mean().item(),
        "first block with an induction head": first,
        "induction heads in each block": (scores > w03b.HIGH).sum(1).tolist(),
        "highest score in each block": scores.amax(1).tolist(),
        "blocks": {
            rule: [average(row) for row in found[rule]] for rule in (w03.NONE, w03.BUT_NEXT)
        },
        "through the next word": [average(row) for row in through_next],
        "groups": {
            key: average(through_next[chosen].mean(0)) | {"blocks": int(chosen.sum())}
            for key, chosen in groups.items()
            if chosen.any()
        },
    }
    if name not in w03b.MODELS:  # the short run has the others
        result["keys"] = w03b.one_model(name, w03b.new_next_key, texts)
        result["keys"]["every head"] |= word_or_history(model, texts)
    return result


@torch.no_grad()
def experiment(models: Sequence[str] = MODELS, texts: int = w03b.TEXTS) -> dict:
    """Open the mask of one block at a time in three models."""
    return {name: one_model(name, texts) for name in models}


# What we print and draw


def summary(result: dict) -> str:
    """Every number that the guide quotes."""
    lines = []
    for name, row in result.items():
        first, layers = row["first block with an induction head"], row["of blocks"]
        lines += [
            (
                f"{name}: loss {row['loss']:.2f}. The first induction head is in block {first} of "
                f"{layers}, after {w03.percent(first / layers)} of the depth"
            ),
            (
                f"{'block':>7}{'induction heads':>17}{'highest score':>15}{w03.NONE:>24}"
                f"{w03.BUT_NEXT:>24}{'through the next word':>25}"
            ),
        ]
        for index in range(layers):
            cells = (
                row["blocks"][w03.NONE][index],
                row["blocks"][w03.BUT_NEXT][index],
                row["through the next word"][index],
            )
            lines.append(
                f"{index:>7}{row['induction heads in each block'][index]:>17}"
                f"{row['highest score in each block'][index]:>15.2f}"
                + "".join(
                    f"{w03.show(cell):>{size}}"
                    for cell, size in zip(cells, (24, 24, 25), strict=True)
                )
            )
        lines.append("  average change through the next word")
        lines += [
            f"    {key + ' (' + str(one['blocks']) + ')':<40}{w03.show(one)}"
            for key, one in row["groups"].items()
        ]
        lines.append("")
    for name, row in result.items():
        if "keys" in row:
            keys = row["keys"]
            lines += [
                w03b.summary({name: keys}),
                "",
                "one place at a time, the next word gets a key from another text",
                " " * 22 + "".join(f"{kind:>20}" for kind in (WORD, HISTORY, BOTH)),
            ]
            for one in keys["heads"]:
                index, head = map(int, one["head"].split("."))
                at = index * keys["heads in a block"] + head
                cells = (keys["every head"][kind][at] for kind in (WORD, HISTORY, BOTH))
                lines.append(
                    f"  {one['head']:<8}{one['kind']:<12}"
                    + "".join(f"{w03b.percent(cell):>20}" for cell in cells)
                )
            counts = keepers(keys)
            lines.append(
                f"  {counts['heads']} heads keep more than half in '1 before'. Of these, "
                + ", ".join(f"{counts[kind]} do ({kind})" for kind in (WORD, HISTORY, BOTH))
            )
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """The figure of W03b for the models that the short run leaves out."""
    return w03b.draw({name: row["keys"] for name, row in result.items() if "keys" in row})


if __name__ == "__main__":
    core.command("W03_models", experiment, summary, draw)
