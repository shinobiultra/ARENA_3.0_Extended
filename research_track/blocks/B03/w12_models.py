"""W12 in three models: which pairs of neurons work against each other, and does deleting both help?

This run takes minutes, so it isn't in the notebook. GPT-2's neurons have no gates, so there the net
sign is simply the cosine of what two neurons write.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from matplotlib.figure import Figure
from torch import Tensor

from . import decoders, texts, w11b, w12, w12b
from . import gpt2_core as core

GATED = "SmolLM2", "Qwen2.5"
DELETED_IN = ("SmolLM2",)  # we delete neurons in this one only
MINUS = "\N{MINUS SIGN}"


# The same measure in GPT-2


def gpt2() -> dict:
    result: dict = {"blocks": [w12.BLOCKS[0], w12.BLOCKS[-1]], "kinds": {}}
    result["neurons"] = len(w12.BLOCKS) * w12.NEURONS
    for kind, pairing in zip(w12b.KINDS, (w12.partners, w12.opposites), strict=True):
        pairs = w12.find(pairing, w12.BOUND)
        write = w12.directions(pairs)[:, 1]
        found = w12b.describe(write, pairs[:, 0])
        result["kinds"][kind] = {"pairs": len(pairs), "write cosine": found, "net sign": found}
    return result


def wrong_partners() -> dict:
    """GPT-2's 106 pairs again, and the same neurons with the partners mixed up in each block."""
    pairs = w12.find(w12.partners, w12.BOUND)
    mixed = pairs.clone()
    for block in pairs[:, 0].unique():
        rows = (pairs[:, 0] == block).nonzero()[:, 0]
        mixed[rows, 2] = pairs[rows.roll(1), 2]
    own = w12.Deletion(texts.passages())
    return {"true partners": own.compare(pairs), "wrong partners": own.compare(mixed)}


# Deleting neurons with gates


class GatedDeletion:
    """Like `w12.Deletion`: a deleted neuron gives its average output, taken from other texts."""

    def __init__(self, model: decoders.Decoder) -> None:
        tokens = w11b.passages(model)
        self.model, self.tokens = model, tokens[: texts.MEASURED]
        _, kept = self.run(tokens[texts.MEASURED :], keep=True)
        self.averages = [one.mean(0) for one in kept]
        self.before = texts.Baseline(self.run(self.tokens)[0])

    def run(
        self, tokens: Tensor, deleted: dict[int, Tensor] | None = None, keep: bool = False
    ) -> tuple[Tensor, list[Tensor]]:
        """The scores of the next word, and what every neuron gives, `[word, neuron]` per block."""
        kept: list[Tensor] = []
        gone = deleted or {}
        blocks: Any = self.model.blocks

        def hook(index: int):
            def change(module, args):
                if keep:
                    kept.append(args[0][:, 1:].flatten(0, 1).clone())
                if index not in gone:
                    return None
                output = args[0].clone()
                output[:, 1:, gone[index]] = self.averages[index][gone[index]]
                return (output,)

            return change

        hooks = [
            block.mlp.down_proj.register_forward_pre_hook(hook(index))
            for index, block in enumerate(blocks)
        ]
        try:
            state = self.model.run_from(0, self.model.embed(tokens))
        finally:
            for one in hooks:
                one.remove()
        return self.model.lens(state[:, 1:]), kept

    def damage(self, neurons: Tensor) -> Tensor:
        return self.before.damage(self.run(self.tokens, w12.by_block(neurons))[0])

    def compare(self, pairs: Tensor, splits: int = 3) -> dict:
        """Delete one neuron of every pair, or both in half of the pairs, or both in all of them."""
        generator = torch.Generator().manual_seed(0)
        single, complete = [], []
        for _ in range(splits):
            side = torch.randint(2, (len(pairs), 1), generator=generator)
            single += [w12.one_side(pairs, side), w12.one_side(pairs, 1 - side)]
            order = torch.randperm(len(pairs), generator=generator)
            half = len(pairs) // 2
            complete += [w12.both(pairs[order[:half]]), w12.both(pairs[order[half:]])]
        groups = zip(w12.DELETIONS, (single, complete, [w12.both(pairs)]), strict=True)
        return {"pairs": len(pairs)} | {name: self.measure(each) for name, each in groups}

    def measure(self, groups: list[Tensor]) -> dict:
        per_text = torch.stack([self.damage(neurons) for neurons in groups]).mean(0)
        return {
            "neurons": round(sum(map(len, groups)) / len(groups)),
            "damage": per_text.mean().item(),
            "interval": core.interval(per_text),
        }


def gated_deletions(name: str, bound: float = w12.LOOSE) -> dict:
    """At the looser bound, because few pairs lie beyond the strict one."""
    model = decoders.load(name)
    deletion, found = GatedDeletion(model), {}
    for kind in w12b.KINDS:
        rows = []
        for index in range(round(w12b.SKIPPED * model.layers), model.layers):
            pairs = w12b.find(w12b.weights(model, index)[0], kind, bound)
            rows.append(torch.nn.functional.pad(pairs, (1, 0), value=index))
        found[kind] = deletion.compare(torch.cat(rows))
    return found


# The experiment


@torch.no_grad()
def experiment(gated: Sequence[str] = GATED, deleted_in: Sequence[str] = DELETED_IN) -> dict:
    """Net signs in three models, and the deletions that need more time than the notebook has."""
    result: dict = {
        "net signs": {"GPT-2": gpt2()},
        "GPT-2, wrong partners": wrong_partners(),
        "deleted": {},
    }
    for name in gated:
        result["net signs"][name] = w12b.one_model(name, w12b.net_sign)
        if name in deleted_in:
            result["deleted"][name] = gated_deletions(name)
    return result


# What we print and draw


def cost(row: dict) -> str:
    low, high = row["interval"]
    return f"{row['damage']:.1f} [{low:.1f}, {high:.1f}]"


def deletions(label: str, row: dict) -> str:
    return f"  {label:<30}{row['pairs']:>6}" + "".join(
        f"{cost(row[one]):>26}" for one in w12.DELETIONS
    )


def summary(result: dict) -> str:
    """Every number that the guide quotes."""
    signs = result["net signs"]
    lines = [w12b.summary({name: row for name, row in signs.items() if name != "GPT-2"}), ""]
    for kind, one in signs["GPT-2"]["kinds"].items():
        net = one["net sign"]
        lines.append(
            f"GPT-2, {kind.replace('gates', 'inputs').replace('gate', 'input')}: {one['pairs']} "
            f"pairs, write cosine {w12b.signed(net)}, {net['below']} below -0.3 and "
            f"{net['above']} above +0.3"
        )
    lines += [
        "",
        f"{'damage when we delete':<32}{'pairs':>6}"
        + "".join(f"{one:>26}" for one in w12.DELETIONS),
    ]
    lines += [
        deletions(f"GPT-2, {label}", row) for label, row in result["GPT-2, wrong partners"].items()
    ]
    lines += [
        deletions(f"{name}, {kind}, beyond 0.5", row)
        for name, kinds in result["deleted"].items()
        for kind, row in kinds.items()
    ]
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """The net sign of every pair in the models with gates."""
    return w12b.draw({name: row for name, row in result["net signs"].items() if name != "GPT-2"})


if __name__ == "__main__":
    core.command("W12_models", experiment, summary, draw)
