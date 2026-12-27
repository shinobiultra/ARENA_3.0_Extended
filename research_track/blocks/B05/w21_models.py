"""W21 in three models: which heads do the job, and what do they carry?

This run takes minutes, so it isn't in the notebook. It chooses four heads per model on 32 prompts,
repeats W21 on 96 others and W21b on 64, tries other sentences for the donors, and asks whether the
heads' outputs still tell you the donor's name.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Sequence
from itertools import product

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure

from . import decoders, w21b
from . import gpt2_circuits as gpt2
from . import gpt2_core as core

MODELS = tuple(decoders.MODELS)
DEPTHS = 1 / 2, 3 / 4  # where we look for the heads. In GPT-2, these are layers 6, 7 and 8.
SHARES = (  # what a donor shares with the undamaged prompt, as in W21
    "both names, right slot",
    "no names, right slot",
    "both names, wrong slot",
    "no names, wrong slot",
)
MET, CLEFT = w21b.FRAMES[4], "It was{first} that{second} met" + w21b.REST
SWAPPED = "It was{first} that met{second}" + w21b.REST
FRIEND = "Today{first}'s friend{second} waited" + w21b.REST
PAIRS = {  # donor sentence, prompt sentence
    "met, met": (MET, MET),
    "friend, met": (FRIEND, MET),
    "cleft, met": (CLEFT, MET),
    "swapped cleft, met": (SWAPPED, MET),
    "cleft, cleft": (CLEFT, CLEFT),
}
# A repeated name meets two partners while we collect its outputs, and two others in the test.
KNOWN, UNSEEN = ("Peter", "Laura"), ("David", "Michael")


def donors(items: Sequence[gpt2.Item]) -> dict[str, list[str]]:
    """Four of the donors of W21, written in its sentence."""
    renamed = [
        gpt2.Item(names, item.slot, item.place, item.thing)
        for item, names in zip(items, w21b.new_names(items), strict=True)
    ]

    def other_slot(chosen: Sequence[gpt2.Item]) -> list[gpt2.Item]:
        """The same two names with the same one repeated, but in the other order."""
        return [gpt2.swap_names(gpt2.repeat_other_name(item)) for item in chosen]

    found = items, renamed, other_slot(items), other_slot(renamed)
    return {
        name: [item.text(gpt2.NEW) for item in chosen]
        for name, chosen in zip(SHARES, found, strict=True)
    }


def choose(model: decoders.Decoder, items: Sequence[gpt2.Item]) -> dict:
    """Add the head that helps most, four times. Then find the best of as many random sets as this
    search has tried."""
    damaged = w21b.Damaged(model, items, gpt2.NEW)
    donor = w21b.Texts(model, [item.text(gpt2.NEW) for item in items])
    layers = range(*(model.at_depth(share) for share in DEPTHS))
    candidates = [(layer, head) for layer in layers for head in range(model.heads)]

    def rescues(sets: Sequence[w21b.Heads], size: int = 12) -> list[float]:
        parts = (sets[at : at + size] for at in range(0, len(sets), size))
        return [one for part in parts for one in damaged.rescue(donor, part).mean(1).tolist()]

    chosen: list[tuple[int, int]] = []
    tried, steps = 0, []
    for _ in range(4):
        rest = [head for head in candidates if head not in chosen]
        found = rescues([(*chosen, head) for head in rest])
        (gain, head), (next_gain, runner_up) = sorted(zip(found, rest, strict=True))[:-3:-1]
        steps.append(
            {"head": head, "rescue": gain, "next best": runner_up, "its rescue": next_gain}
        )
        chosen.append(head)
        tried += len(rest)
    rng = random.Random(0)
    others = [tuple(rng.sample(candidates, 4)) for _ in range(tried)]
    found = rescues(others)
    return {
        "layers": [layers[0], layers[-1]],
        "candidates": len(candidates),
        "chosen": sorted(chosen),
        "steps": steps,
        "sets tried": tried,
        "best random set": sorted(others[found.index(max(found))]),
    }


def first_exercise(model: decoders.Decoder) -> dict:
    """Choose on some prompts, then repeat W21 on others."""
    choosing, testing = gpt2.deal(w21b.CHOOSING, w21b.TESTING, seed=w21b.SEED)
    heads = choose(model, choosing)
    damaged = w21b.Damaged(model, testing, gpt2.NEW)
    clean = w21b.Texts(model, [item.text(gpt2.NEW) for item in testing])
    undamaged = damaged.margin(clean.final)
    rescue = {
        name: damaged.rescue(texts, (heads["chosen"], heads["best random set"]))
        for name, texts in donors(testing).items()
    }
    return heads | {
        "prompts": len(testing),
        "right before the damage": int((undamaged > 0).sum()),
        "lost": (undamaged - damaged.before).mean().item(),
        "rescue": {name: w21b.mean_and_interval(shift[0]) for name, shift in rescue.items()},
        "best random set, both names, right slot": rescue[SHARES[0]][1].mean().item(),
    }


@torch.no_grad()
def names_in_the_heads(model: decoders.Decoder) -> dict:
    """Can we read the donor's repeated name off the outputs of the four heads? Average them over
    two partners for each name, then find the closest average for two new partners. Then try it with
    random sets of four other heads from the same layers."""
    names = [name for name in gpt2.NAMES if name not in KNOWN + UNSEEN][:12]
    outputs = {}
    for slot, partner in product((0, 1), KNOWN + UNSEEN):
        pairs = [(name, partner) if slot == 0 else (partner, name) for name in names]
        texts = [gpt2.Item(pair, slot, "store", "book").text(MET) for pair in pairs]
        outputs[slot, partner] = w21b.Texts(model, texts).heads

    def right(heads: Sequence[tuple[int, int]]) -> int:
        count = 0
        for slot in (0, 1):
            read = {
                partner: torch.cat([outputs[slot, partner][at][:, head] for at, head in heads], 1)
                for partner in KNOWN + UNSEEN
            }
            averages = torch.stack([read[partner] for partner in KNOWN]).mean(0)
            for partner in UNSEEN:
                closest = torch.cdist(read[partner], averages).argmin(1)
                count += int((closest == torch.arange(len(names))).sum())
        return count

    chosen, rng = w21b.CHOSEN[model.name], random.Random(0)
    layers = Counter(layer for layer, _ in chosen)
    others = {
        layer: [head for head in range(model.heads) if (layer, head) not in chosen]
        for layer in layers
    }
    tests, found = 2 * len(UNSEEN) * len(names), []
    for _ in range(40):
        drawn = {layer: rng.sample(others[layer], count) for layer, count in layers.items()}
        found.append(right([(layer, head) for layer, some in drawn.items() for head in some]))
    return {
        "right": right(chosen),
        "tests": tests,
        "names": len(names),
        "random sets": len(found),
        "random sets with all right": found.count(tests),
        "lowest random set": min(found),
    }


@torch.no_grad()
def experiment(models: Sequence[str] = MODELS) -> dict:
    """Choose the heads, repeat W21 and W21b, change the sentences, and read the names."""
    found = {}
    for name in models:
        model = decoders.load(name)
        found[name] = {
            "W21": first_exercise(model),
            "W21b": w21b.one_model(name, w21b.crossed_donors, 64),
            "sentences": {
                pair: w21b.order_advantage(model, donor, prompt)
                for pair, (donor, prompt) in PAIRS.items()
            },
            "names in the heads": names_in_the_heads(model),
        }
    return found


# What we print and draw


def summary(result: dict) -> str:
    """Every number that the guide quotes."""
    lines = []
    for name, row in result.items():
        first = row["W21"]
        chosen, best = (
            ", ".join(f"{layer}.{head}" for layer, head in first[key])
            for key in ("chosen", "best random set")
        )
        lines += [
            (
                f"{name}, W21's sentence: right on {first['right before the damage']} of "
                f"{first['prompts']} prompts. The damage costs {first['lost']:.2f} logits."
            ),
            (
                f"  chosen from {first['candidates']} heads in layers {first['layers'][0]} to "
                f"{first['layers'][1]}: {chosen}"
            ),
            *(
                f"  {share:<26}{w21b.shown(found):>24}{found['mean'] / first['lost']:>6.0%}"
                for share, found in first["rescue"].items()
            ),
            *(
                "  step {}: {}.{} brings back {:.3f}, the next best {}.{} {:.3f}".format(
                    step, *one["head"], one["rescue"], *one["next best"], one["its rescue"]
                )
                for step, one in enumerate(first["steps"], 1)
            ),
            (
                f"  best of {first['sets tried']} random sets ({best}), both names, right slot: "
                f"{first['best random set, both names, right slot'] / first['lost']:.0%}"
            ),
            "",
            w21b.summary({name: row["W21b"] | {"example": {}}}).strip(),
            "",
            f"  {'donor sentence, prompt sentence':<34}{'right order ahead by':>24}{'lost':>8}",
            *(
                f"  {pair:<34}{w21b.shown(found['advantage']):>24}{found['lost']:>8.2f}"
                f"   {found['right before the damage']} of {found['prompts']} right"
                for pair, found in row["sentences"].items()
            ),
            (
                f"  the donor's name, read from the four heads: {row['names in the heads']['right']} "
                f"of {row['names in the heads']['tests']} right "
                f"({row['names in the heads']['names']} names)"
            ),
            (
                "  read from {random sets} random sets of four other heads in the same layers: all "
                "right with {random sets with all right}, at least {lowest random set} right"
            ).format(**row["names in the heads"]),
            "",
        ]
    return "\n".join(lines).rstrip()


def draw(result: dict) -> Figure:
    """The lead of the right order for some sentences of the donors and the prompts."""
    looks = zip(result, (core.BLUE, core.ORANGE, core.AQUA), ("o", "s", "^"), strict=False)
    figure, axis = plt.subplots(figsize=(8.6, 4.2), layout="constrained")
    axis.axvline(0, color=core.INK, linewidth=1)
    for row, (name, color, marker) in enumerate(looks):
        for y, found in enumerate(result[name]["sentences"].values()):
            height, ahead = y + 0.2 * (row - 1), found["advantage"]
            axis.plot(ahead["interval"], [height] * 2, color=color, linewidth=1.6)
            axis.plot(
                ahead["mean"],
                height,
                marker,
                color=color,
                markersize=7,
                label=None if y else name,
            )
    short = {
        MET: "Tom met Kate",
        FRIEND: "Tom's friend Kate waited",
        CLEFT: "It was Tom that Kate met",
        SWAPPED: "It was Tom that met Kate",
    }
    labels = [f"Donor: {short[donor]}\nPrompt: {short[prompt]}" for donor, prompt in PAIRS.values()]
    axis.set_yticks(range(len(PAIRS)), labels)
    axis.set_ylim(len(PAIRS) - 0.5, -0.5)
    axis.set_xlabel("Right order minus wrong order (logits)", color=core.MUTED)
    core.style(axis)
    axis.tick_params(axis="y", labelcolor=core.INK)
    figure.legend(loc="outside lower center", ncols=3, frameon=False, labelcolor=core.INK)
    return core.titled(figure, "How far is the right order ahead?")


if __name__ == "__main__":
    core.command("W21_models", experiment, summary, draw)
