"""W12, second exercise: do neurons that read the same cancel in a model with gated MLPs, too?

A gated neuron reads the state twice and multiplies what it finds, so "it writes the opposite" needs
a new meaning. We define one, and ask W12's question in SmolLM2.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from matplotlib.figure import Figure
from torch import Tensor
from torch.testing import assert_close

from . import decoders, w11b, w12
from . import gpt2_core as core

MODELS = ("SmolLM2",)  # Qwen2.5 has 117,000 neurons, see w12_models
BOUND = w12.BOUND  # the bound of W12
SKIPPED = 1 / 6  # we leave out this share of the blocks at the start, as in W12
CLEAR = 0.3  # we count pairs beyond this
KINDS = "same gate", "opposite gates"
PAIR, STRANGER = range(2)


def net_sign(up: Tensor, down: Tensor, pairs: Tensor, strangers: Tensor) -> Tensor:
    """A gated neuron `n` adds `act(gate[n] @ x) * (up[n] @ x) * down[n]` to the state `x`. When
    the gates of two neurons are open, do the two push the state the same way or opposite ways?
    Give every pair one number: +1 for always the same way, -1 for always opposite ways, and about
    0 if they read unrelated values with `up`, or write unrelated directions with `down`. It has to
    stay the same when you change the weights of a neuron without changing what the neuron does.
    Return `[2, pair]`: first the pairs, then the control, where each pair keeps its first neuron
    and gets one from `strangers` as the second.

    `up` and `down` are `[neuron, width]`. `pairs` is `[pair, 2]` and `strangers` is `[pair]`, and
    both hold row numbers.
    """
    first, second = pairs.T
    rows = []
    for other in (second, strangers):
        reads = torch.cosine_similarity(up[first], up[other], dim=1)
        writes = torch.cosine_similarity(down[first], down[other], dim=1)
        rows.append(reads * writes)
    return torch.stack(rows)


NetSign = Callable[[Tensor, Tensor, Tensor, Tensor], Tensor]


# The neurons


def weights(model: decoders.Decoder, index: int) -> tuple[Tensor, Tensor, Tensor]:
    """What the neurons of a block read with their gates and with `up`, and what they write. Each is
    `[neuron, width]`. The gain of the normalization is folded into the first two."""
    block: Any = model.blocks[index]
    gain = block.post_attention_layernorm.weight
    mlp = block.mlp
    return mlp.gate_proj.weight * gain, mlp.up_proj.weight * gain, mlp.down_proj.weight.T


def find(gate: Tensor, kind: str, bound: float = BOUND) -> Tensor:
    """Pairs of neurons whose gates are each other's closest, or each other's most opposite."""
    pairing = w12.partners if kind == KINDS[0] else w12.opposites
    return pairing(gate, bound)


def someone_else(first: Tensor, neurons: int, generator: torch.Generator) -> Tensor:
    """For each neuron, a random other neuron of the block."""
    return (first + torch.randint(1, neurons, first.shape, generator=generator)) % neurons


def flips(neurons: int, generator: torch.Generator) -> Tensor:
    """+1 or -1 for each neuron, `[neuron, 1]`."""
    return torch.randint(2, (neurons, 1), generator=generator).float() * 2 - 1


def interval(values: Tensor, blocks: Tensor, draws: int = 4000) -> list[float]:
    """A 95% interval for the mean over pairs. Pairs from one block may be alike, so we draw whole
    blocks."""
    names = blocks.unique()
    total = torch.stack([values[blocks == name].sum() for name in names])
    count = torch.stack([(blocks == name).sum() for name in names])
    generator = torch.Generator().manual_seed(0)
    picks = torch.randint(len(names), (draws, len(names)), generator=generator)
    means = total[picks].sum(1) / count[picks].sum(1)
    return means.quantile(torch.tensor([0.025, 0.975])).tolist()


def describe(values: Tensor, blocks: Tensor) -> dict:
    return {
        "mean": values.mean().item(),
        "interval": interval(values, blocks),
        "below": int((values < -CLEAR).sum()),
        "above": int((values > CLEAR).sum()),
    }


# What a pair does to real states


def explained(answer: Tensor, by: Tensor) -> Tensor:
    """The share of the variance from word to word that a straight line through `by` explains. Both
    are `[pair, word]`."""
    answer, by = (one - one.mean(1, keepdim=True) for one in (answer, by))
    slope = (answer * by).sum(1) / by.square().sum(1)
    rest = answer - slope[:, None] * by
    return 1 - rest.square().sum(1) / answer.square().sum(1)


def without_a_gate(block: Any, states: Tensor, pairs: Tensor) -> Tensor:
    """How well does `(gate @ x) * (up @ x)`, a neuron with its gate taken out, describe what the
    first neuron writes, and what both write together? `[2, pair]`, along the first one's `down`.

    `states` is `[word, width]`, what the MLP reads after its normalization.
    """
    mlp = block.mlp
    opened = states @ mlp.gate_proj.weight[pairs].transpose(1, 2)  # [pair, word, 2]
    value = states @ mlp.up_proj.weight[pairs].transpose(1, 2)
    down = mlp.down_proj.weight.T[pairs]  # [pair, 2, width]
    along = (down @ F.normalize(down[:, 0], dim=1)[..., None])[..., 0]
    wrote = mlp.act_fn(opened) * value * along[:, None]
    plain = (opened * value)[..., 0]
    return torch.stack([explained(wrote[..., 0], plain), explained(wrote.sum(-1), plain)])


def read_by_mlps(model: decoders.Decoder, tokens: Tensor) -> list[Tensor]:
    """The normalized state that every MLP reads, `[word, width]`, without the start token."""
    found: list[Tensor] = []

    def keep(module, args) -> None:
        found.append(args[0][:, 1:].flatten(0, 1))

    blocks: list[Any] = list(model.blocks)
    hooks = [block.mlp.register_forward_pre_hook(keep) for block in blocks]
    try:
        model.run_from(0, model.embed(tokens))
    finally:
        for hook in hooks:
            hook.remove()
    return found


def flip_test(model: decoders.Decoder, tokens: Tensor) -> dict:
    """Flip `up` and `down` of half of all neurons in the model, picked by a coin. How far do the
    scores of the next word move? Then flip `down` alone, to see that the test can fail."""
    before = model.lens(model.run_from(0, model.embed(tokens))).log_softmax(-1)
    result, count = {}, 0
    for name, parts in (("up and down", ("up", "down")), ("down only", ("down",))):
        generator = torch.Generator().manual_seed(0)
        signs = [flips(len(weights(model, i)[0]), generator) for i in range(model.layers)]
        count = sum(int((sign < 0).sum()) for sign in signs)

        def turn(signs: list[Tensor] = signs, parts: tuple[str, ...] = parts) -> None:
            blocks: Any = model.blocks
            for block, sign in zip(blocks, signs, strict=True):
                if "up" in parts:
                    block.mlp.up_proj.weight.mul_(sign)
                block.mlp.down_proj.weight.mul_(sign.T)

        turn()
        try:
            after = model.lens(model.run_from(0, model.embed(tokens))).log_softmax(-1)
        finally:
            turn()  # flipping twice brings every weight back
        result[name] = 100 * (before.exp() * (before - after)).sum(-1).mean().item()
    return {"flipped": count, "neurons": sum(len(sign) for sign in signs), "damage": result}


# The experiment


def one_model(name: str, function: NetSign) -> dict:
    model = decoders.load(name)
    generator = torch.Generator().manual_seed(0)
    first_block = round(SKIPPED * model.layers)
    tokens = w11b.passages(model)
    states = read_by_mlps(model, tokens)
    found: dict[str, dict[str, list[Tensor]]] = {kind: {} for kind in KINDS}
    neurons = beyond = 0
    for index in range(first_block, model.layers):
        gate, up, down = weights(model, index)
        neurons += len(gate)
        turned = flips(len(gate), generator)
        for kind in KINDS:
            pairs = find(gate, kind)
            beyond += len(find(w12.shuffled(gate, generator), kind, w12.LOOSE))
            if not len(pairs):
                continue
            strangers = someone_else(pairs[:, 0], len(gate), generator)
            net = torch.as_tensor(function(up, down, pairs, strangers))
            flipped = torch.as_tensor(function(up * turned, down * turned, pairs, strangers))
            rows = {
                "block": torch.full((len(pairs),), index),
                "net": net[PAIR],
                "stranger": net[STRANGER],
                "net, flipped": flipped[PAIR],
                "write": w12.cosine(down, pairs),
                "write, flipped": w12.cosine(down * turned, pairs),
                "without a gate": without_a_gate(model.blocks[index], states[index], pairs).T,
            }
            for key, values in rows.items():
                found[kind].setdefault(key, []).append(values)
    result: dict = {
        "blocks": [first_block, model.layers - 1],
        "neurons": neurons,
        "pairs after shuffling": beyond,
        "flip test": flip_test(model, tokens[:4]),
        "kinds": {},
    }
    for kind, parts in found.items():
        rows = {key: torch.cat(values) for key, values in parts.items()}
        blocks = rows["block"]
        alone, together = rows["without a gate"].T
        per_block = blocks.unique(return_counts=True)
        result["kinds"][kind] = {
            "pairs": len(blocks),
            "in how many blocks": len(per_block[0]),
            "most in one block": int(per_block[1].max()),
            "net sign": describe(rows["net"], blocks),
            "stranger": describe(rows["stranger"], blocks),
            "net sign, flipped": rows["net, flipped"].mean().item(),
            "write cosine": describe(rows["write"], blocks),
            "write cosine, flipped": rows["write, flipped"].mean().item(),
            "without a gate": {
                "one neuron": alone.median().item(),
                "the pair": together.median().item(),
                "better as a pair": int((together > alone).sum()),
            },
            "points": {"net sign": rows["net"].tolist(), "write cosine": rows["write"].tolist()},
        }
    return result


@torch.no_grad()
def experiment(net_sign: NetSign = net_sign, models: Sequence[str] = MODELS) -> dict:
    """Pair up neurons by their gates, and ask whether the two push the state opposite ways."""
    return {name: one_model(name, net_sign) for name in models}


# What we print and draw


def signed(row: dict) -> str:
    low, high = row["interval"]
    return f"{row['mean']:+.2f} [{low:+.2f}, {high:+.2f}]"


def percent(share: float) -> str:
    return f"{100 * share:.0f}%"


def summary(result: dict) -> str:
    """Every number that the guide quotes."""
    lines = []
    for name, row in result.items():
        first, last = row["blocks"]
        lines += [
            f"{name}, blocks {first} to {last}, {row['neurons']:,} neurons",
            (
                f"  {'':<18}{'pairs':>6}{'write cosine':>24}{'net sign':>24}{'below -0.3':>12}"
                f"{'above +0.3':>12}{'net sign, strangers':>25}"
            ),
        ]
        for kind, one in row["kinds"].items():
            net = one["net sign"]
            lines.append(
                f"  {kind:<18}{one['pairs']:>6}{signed(one['write cosine']):>24}{signed(net):>24}"
                f"{net['below']:>12}{net['above']:>12}{signed(one['stranger']):>25}"
            )
        lines.append(
            f"  pairs beyond 0.5 or -0.5 once we shuffle the gates: {row['pairs after shuffling']}"
        )
        lines.append(
            "  the same after flipping `up` and `down` of half the neurons: "
            + "; ".join(
                f"{kind}, write cosine {one['write cosine, flipped']:+.2f}, net sign "
                f"{one['net sign, flipped']:+.2f}"
                for kind, one in row["kinds"].items()
            )
        )
        test = row["flip test"]
        both, alone = test["damage"].values()
        lines += [
            (
                f"  flip up and down of {test['flipped']:,} of {test['neurons']:,} neurons: damage "
                f"{abs(both):.3f}. Flip only down: {alone:.0f}"
            ),
            "  how much of what they write follows (gate @ x) * (up @ x), with no gate at all:",
        ]
        for kind, one in row["kinds"].items():
            share = one["without a gate"]
            lines.append(
                f"    {kind:<18}one neuron {percent(share['one neuron'])}, the pair together "
                f"{percent(share['the pair'])} (medians; better as a pair in "
                f"{share['better as a pair']} of {one['pairs']})"
            )
        lines += [
            (
                f"  {kind}: from {one['in how many blocks']} blocks, at most "
                f"{one['most in one block']} from one"
            )
            for kind, one in row["kinds"].items()
        ]
        lines.append("")
    lines.append("[95% intervals: we draw whole blocks]")
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """One dot per pair, measured in two ways."""
    figure, axes = plt.subplots(
        len(result), 1, figsize=(8.4, 4.0 * len(result)), layout="constrained", squeeze=False
    )
    for axis, (name, row) in zip(axes[:, 0], result.items(), strict=True):
        labels, y = [], 0
        for kind, color in zip(KINDS, (core.BLUE, core.ORANGE), strict=True):
            one = row["kinds"].get(kind)
            if one is None:
                continue
            for measure in ("write cosine", "net sign"):
                points = torch.tensor(one["points"][measure])
                up = ((torch.arange(len(points)) * 7) % 11 - 5) / 30
                axis.plot(
                    points, y + up, "o", color=color, alpha=0.45, markersize=6, markeredgewidth=0
                )
                mean = one[measure]["mean"]
                axis.plot([mean, mean], [y - 0.32, y + 0.32], color=core.INK, linewidth=2)
                axis.text(
                    1.05, y, f"average {mean:+.2f}".replace("-", "\N{MINUS SIGN}"), va="center"
                )
                labels.append(f"{kind.capitalize()}\n{measure}")
                y += 1
        axis.axvline(0, color=core.MUTED, linewidth=1)
        axis.set_yticks(range(y), labels)
        axis.set_ylim(y - 0.5, -0.5)
        axis.set_xlim(-1.03, 1.42)
        axis.set_xticks(
            [-1, -0.5, 0, 0.5, 1], ["opposite\n\N{MINUS SIGN}1", "", "0", "", "same\n+1"]
        )
        axis.set_title(name, loc="left", fontsize=11)
        core.style(axis)
        axis.tick_params(axis="y", colors=core.INK)
    return core.titled(
        figure, "Do two gated neurons push the state opposite ways? One dot per pair"
    )


# The check


def check(function: NetSign) -> None:
    generator = torch.Generator().manual_seed(0)
    up, down = (torch.randn(9, 5, generator=generator) for _ in range(2))
    lengths = torch.linspace(0.3, 4, 9)[:, None]
    up, down = up * lengths, down * lengths.flip(0)
    pairs = torch.tensor([[0, 4], [7, 2], [3, 8], [5, 6]])
    strangers = torch.tensor([8, 1, 0, 2])
    kept = [one.clone() for one in (up, down, pairs, strangers)]
    answer = function(up, down, pairs, strangers)
    for old, new in zip(kept, (up, down, pairs, strangers), strict=True):
        assert torch.equal(old, new), "Your function changed the tensors it got. Work on copies."
    assert isinstance(answer, Tensor) and answer.shape == (2, 4), (
        "Return [2, pair], [2, 4] here: the pairs, then the pairs with a stranger. "
        f"Yours is {list(getattr(answer, 'shape', []))}."
    )
    answer = answer.float()
    first, second = pairs.T

    def alike(rows: Tensor, other: Tensor) -> Tensor:
        return torch.cosine_similarity(rows[first], rows[other], dim=1)

    def same(one: Tensor, other: Tensor) -> bool:
        return torch.allclose(one, other, atol=1e-4, rtol=1e-4)

    reads, writes = alike(up, second), alike(down, second)
    assert not same(answer[PAIR], writes), (
        "This is the cosine of what they write. Multiply a neuron's `up` and `down` by -1: the "
        "neuron does the same as before, but your number changes its sign."
    )
    assert not same(answer[PAIR], reads), (
        "This only compares what the two read with `up`. What they write counts, too."
    )
    assert not same(answer[PAIR], (reads + writes) / 2) and not same(
        answer[PAIR], reads + writes
    ), (
        "Flip `up` and `down` of one neuron. A sum of the two cosines changes, and the neuron "
        "doesn't."
    )
    assert not same(answer[PAIR], (reads * writes).abs()), "Keep the sign. It's what we ask for."
    turned = torch.tensor([1.0, -1, 1, -1, -1, 1, 1, 1, -1])[:, None]
    moved = function(up * turned, down * turned, pairs, strangers).float()
    assert same(moved, answer), (
        "Flip `up` and `down` of a neuron together, and it does the same as before. Your number "
        "should stay the same, too."
    )
    longer = function(up * lengths, down / lengths, pairs, strangers).float()
    assert same(longer, answer), (
        "Make a neuron's `up` longer and its `down` shorter by the same factor, and it does the "
        "same as before. Your number should stay the same, too."
    )
    assert not same(answer[PAIR], reads.sign() * writes), (
        "Two neurons that read unrelated values don't push the state the same way, even if they "
        "write the same direction. How alike the two values are has to count, not just the sign."
    )
    assert same(answer[PAIR], reads * writes), (
        "Not yet, first row. When the two gates are open, neuron n writes (up[n] @ x) * down[n]. "
        "Compare the two neurons in both parts."
    )
    swapped = torch.cosine_similarity(up[strangers], up[second], dim=1) * torch.cosine_similarity(
        down[strangers], down[second], dim=1
    )
    assert not same(answer[STRANGER], swapped), (
        "The control keeps the first neuron of each pair. The stranger replaces the second."
    )
    assert_close(
        answer[STRANGER],
        alike(up, strangers) * alike(down, strangers),
        atol=1e-4,
        rtol=1e-4,
        msg="Not yet, second row: the same number for the first neuron and its stranger.",
    )


BROKEN = """
def broken_net_sign(up, down, pairs, strangers):
    first, second = pairs.T
    # What the two write, as in GPT-2. A gated neuron can hide its sign in `up`.
    return torch.stack(
        [
            torch.cosine_similarity(down[first], down[other], dim=1)
            for other in (second, strangers)
        ]
    )
"""
BROKEN_RUN = "w12b.experiment(net_sign=broken_net_sign)"


if __name__ == "__main__":
    core.command("W12b", experiment, summary, draw)
