"""W24 in two models: which head reads, which one writes, and what does the sentence change?

This run takes minutes, so it isn't in the notebook. It chooses the reader and the sender on prompts
held out from this run's evaluation. Other runs can reuse those prompts. Then it measures
every edge into the reader in eight sentences.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations
from statistics import mean

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor

from . import gpt2_circuits as gpt2
from . import gpt2_core as core
from . import w21b, w24b

MODELS = "GPT-2", "SmolLM2"
END = " at the {place}, and later{repeat} handed the {thing} to"
WENT = " went to the {place}, and later{repeat} handed the {thing} to"
# Whether "and" joins the two names came to mind after the first three sentences. The other five
# were written to test it.
SENTENCES = {
    "paper": gpt2.PAPER,
    "third": gpt2.THIRD,
    "Mary and John met": "Yesterday{first} and{second} met" + END,
    "Mary and John went": "Yesterday{first} and{second}" + WENT,
    "Mary or John went": "Yesterday{first} or{second}" + WENT,
    "Mary met John": gpt2.NEW,
    "Mary met with John": "Yesterday{first} met with{second}" + END,
    "Mary saw John": "Yesterday{first} saw{second}" + END,
}
JOINED = 5  # so many of them put "and" or "or" between the names


def donors(items: Sequence[gpt2.Item]) -> list[gpt2.Item]:
    return [gpt2.repeat_other_name(item) for item in items]


def find_reader(edge: w24b.DecoderEdge, items: list[gpt2.Item]) -> dict:
    """Give one head's query everything that the donor's would read. Where does it matter most?"""
    model = edge.model
    heads = [
        (block, head)
        for block in range(model.layers // 2, model.layers)
        for head in range(model.heads)
    ]
    effect = dict.fromkeys(heads, 0.0)
    for sentence in (gpt2.PAPER, gpt2.NEW):
        own, other = (edge.texts(sentence, tuple(some)) for some in (items, donors(items)))
        before = edge.margin(sentence, items, torch.zeros(len(items), model.width))
        for head in heads:
            edge.reader = head
            change = (other.before[head[0]] - own.before[head[0]])[:, 0]
            effect[head] += (edge.margin(sentence, items, change) - before).mean().item() / 2
    ranked = sorted(effect, key=lambda head: effect[head])
    return {
        "reader": ranked[0],
        "effect": effect[ranked[0]],
        "next": ranked[1],
        "next effect": effect[ranked[1]],
    }


def edges(edge: w24b.DecoderEdge, sentence: str, items: list[gpt2.Item]) -> Tensor:
    """The shift through every edge into the reader, `[sender, prompt]`."""
    before = edge.margin(sentence, items, torch.zeros(len(items), edge.model.width))
    rows = []
    for block in range(edge.reader[0]):
        changes = [
            edge.write(sentence, donors(items), (block, head))
            - edge.write(sentence, items, (block, head))
            for head in range(edge.model.heads)
        ]
        found = edge.margin(sentence, items, torch.cat(changes))
        rows.append(found.unflatten(0, (len(changes), len(items))) - before)
    return torch.cat(rows)


def agreement(one: Tensor, other: Tensor) -> float:
    return torch.corrcoef(torch.stack([one, other]))[0, 1].item()


def one_model(name: str, count: int = 64) -> dict:
    edge = w24b.DecoderEdge(name)
    testing, choosing = gpt2.deal(64, 64, 64, 64, seed=24)[2:]
    testing, choosing = testing[:count], choosing[:count]
    found = find_reader(edge, choosing)
    edge.reader = tuple(found["reader"])
    paper, new = (edges(edge, sentence, choosing).mean(1) for sentence in (gpt2.PAPER, gpt2.NEW))
    chosen_on = (paper + new) / 2
    sender = divmod(int(chosen_on.argmin()), edge.model.heads)

    shifts = {title: edges(edge, sentence, testing) for title, sentence in SENTENCES.items()}
    edge.sender = sender
    at = sender[0] * edge.model.heads + sender[1]
    halves = {title: (one[:, ::2].mean(1), one[:, 1::2].mean(1)) for title, one in shifts.items()}
    same = [agreement(*pair) for pair in halves.values()]
    other = [agreement(halves[one][0], halves[two][1]) for one, two in combinations(halves, 2)]
    return {
        **found,
        "sender": sender,
        "senders": len(chosen_on),
        "prompts": count,
        "sentences": {
            title: w24b.edge_in(edge, text, testing) for title, text in SENTENCES.items()
        },
        "donor and prompt from different sentences": w24b.mixed_up(edge, testing),
        "place of the sender": {
            title: int((one.mean(1) < one[at].mean()).sum()) + 1 for title, one in shifts.items()
        },
        "same sentence, other prompts": {"mean": mean(same), "lowest": min(same)},
        "other sentence, other prompts": {"mean": mean(other), "lowest": min(other)},
    }


@torch.no_grad()
def experiment(models: Sequence[str] = MODELS) -> dict:
    """Find one edge per model, then measure all edges in eight sentences."""
    return {name: one_model(name) for name in models}


def summary(result: dict) -> str:
    """Every number that the guide quotes."""
    lines = []
    for name, row in result.items():
        reader, sender, after = (
            ".".join(map(str, row[key])) for key in ("reader", "sender", "next")
        )
        lines += [
            (
                f"{name}: the query of {reader} matters most ({w21b.signed(row['effect'])}, then "
                f"{after} with {w21b.signed(row['next effect'])}). Of {row['senders']} senders, "
                f"{sender} is the strongest."
            ),
            f"  {'sentence':<22}{'shift':>22}{'change':>9}{'place':>7}{'right':>7}  ({row['prompts']} prompts)",
        ]
        for title, found in row["sentences"].items():
            lines.append(
                f"  {title:<22}{w21b.shown(found):>22}{found['size of the change']:>9.1f}"
                f"{row['place of the sender'][title]:>7}{found['right']:>7}"
            )
        for key, wrong in row["donor and prompt from different sentences"].items():
            lines.append(f"  donor and prompt from different sentences, {key}: {w21b.shown(wrong)}")
        # The two halves of the prompts differ in more than their names: in which name repeats.
        for key in ("same sentence, other prompts", "other sentence, other prompts"):
            lines.append(
                f"  all edges, first name repeats against second name repeats, "
                f"{key.partition(',')[0]}: r = {row[key]['mean']:.2f}, "
                f"lowest {row[key]['lowest']:.2f}"
            )
        lines.append("")
    return "\n".join(lines).rstrip()


def draw(result: dict) -> Figure:
    """The same edge in eight sentences."""
    figure, axes = plt.subplots(
        1, len(result), figsize=(8.6, 3.8), sharey=True, layout="constrained", squeeze=False
    )
    for axis, (name, row) in zip(axes[0], result.items(), strict=True):
        for y, found in enumerate(row["sentences"].values()):
            color = core.BLUE if y < JOINED else core.ORANGE
            axis.plot(found["interval"], [y, y], color=color, linewidth=2)
            axis.plot(found["mean"], y, "o", color=color)
        axis.axvline(0, color=core.INK, linewidth=1)
        axis.set_yticks(range(len(SENTENCES)), list(SENTENCES))
        axis.set_ylim(len(SENTENCES) - 0.5, -0.5)
        reader, sender = (".".join(map(str, row[key])) for key in ("reader", "sender"))
        axis.set_title(
            f"{name}, from {sender} to {reader}", loc="left", fontsize=11, color=core.INK
        )
        core.style(axis)
        axis.tick_params(axis="y", labelcolor=core.INK)
    figure.supxlabel("Shift of the margin (logits)", color=core.MUTED, fontsize=10)
    return core.titled(figure, "The same edge in eight sentences")


if __name__ == "__main__":
    core.command("W24_models", experiment, summary, draw)
