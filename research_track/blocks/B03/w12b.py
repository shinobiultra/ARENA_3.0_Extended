"""W12, second exercise: do two neurons with opposite gates work against each other?

A gated neuron reads the state twice and multiplies what it finds. We compare two neurons as if both
gates were open, from their weights alone. Then we let the model read, and compare what the same two
neurons really add to the state.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor
from torch.testing import assert_close

from . import decoders, w11b, w12
from . import gpt2_core as core

MODELS = "GPT-2", "SmolLM2"  # Qwen2.5 has 117,000 neurons, see w12_models
BOUND = w12.BOUND  # the bound of W12
SKIPPED = 1 / 6  # we leave out this share of the blocks at the start, as in W12
CLEAR = 0.3  # we count pairs beyond this
KINDS = "same gate", "opposite gates"
MEASURES = "both open", "real words"
GATES = "both", "one", "none"
SHARES = "words", "written"
DRAWS = 10  # strangers for each neuron when we ask how often their gates are open
PAIR, STRANGER = range(2)
MINUS = "\N{MINUS SIGN}"


def net_sign(up: Tensor, down: Tensor, pairs: Tensor, strangers: Tensor) -> Tensor:
    """A gated neuron `n` adds `act(gate[n] @ x) * (up[n] @ x) * down[n]` to the state `x`. Set the
    gates of two neurons to 1. What's left of a neuron is a linear map, `x -> (up[n] @ x) * down[n]`.
    Give every pair the cosine between its two maps, over all `width x width` weights of a map: +1 if
    the two add the same thing for every `x`, -1 if they add exact opposites. Return `[2, pair]`:
    first the pairs, then the control, where each pair keeps its first neuron and gets one from
    `strangers` as the second.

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
    `[neuron, width]`. The gain of the normalization is folded into the first two.

    GPT-2's neurons have no `up`. We give all of them the same one, and then it doesn't count."""
    if model.name == "GPT-2":
        gate = w12.reading(index)
        return gate, torch.ones_like(gate), w12.writing(index)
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


def gates_open(words: Tensor, written: Tensor) -> dict:
    """Average both shares over the pairs, for both gates open, one of them, or none."""
    return {
        gates: {
            "words": words[:, column].mean().item(),
            "written": written[:, column].mean().item(),
        }
        for column, gates in enumerate(GATES)
    }


# What a pair does on real words


def gates_and_outputs(block: Any, states: Tensor, neurons: Tensor) -> tuple[Tensor, Tensor]:
    """For some neurons, on every word: what opens the gate, and the number that multiplies `down`.
    Both are `[neurons, word]`. `states` is `[word, width]`, what the MLP reads."""
    mlp = block.mlp
    if hasattr(mlp, "c_fc"):  # GPT-2
        opened = states @ mlp.c_fc.weight[:, neurons] + mlp.c_fc.bias[neurons]
        return opened.T, mlp.act(opened).T
    opened = states @ mlp.gate_proj.weight[neurons].T
    return opened.T, (mlp.act_fn(opened) * (states @ mlp.up_proj.weight[neurons].T)).T


def on_real_words(block: Any, states: Tensor, down: Tensor, pairs: Tensor) -> dict[str, Tensor]:
    """What the two neurons of a pair add to the states of real words.

    `cosine` is `[pair]`, over all words and all coordinates at once. `words` and `written` are
    `[pair, 3]`: the share of the words on which both gates are open, one of them, or none, and the
    share of what the two write that falls on these words. For `written` we add up the squared
    lengths of the two writes. It isn't the squared length of their sum, so it doesn't matter
    whether they cancel.
    """
    (first_gate, first), (second_gate, second) = (
        gates_and_outputs(block, states, neurons) for neurons in pairs.T
    )
    gates = (first_gate > 0).int() + (second_gate > 0).int()
    when = torch.stack([gates == count for count in (2, 1, 0)], dim=-1).float()
    first_length, second_length = down[pairs].norm(dim=2).T
    written = (first * first_length[:, None]) ** 2 + (second * second_length[:, None]) ** 2
    return {
        # What a neuron adds is `output[word] * down`, so this cosine is a product of two cosines.
        "cosine": torch.cosine_similarity(first, second, dim=1) * w12.cosine(down, pairs),
        "words": when.mean(1),
        "written": (written[..., None] * when).sum(1) / written.sum(1, keepdim=True),
    }


def shares_with_strangers(
    block: Any, states: Tensor, down: Tensor, first: Tensor, generator: torch.Generator
) -> dict[str, Tensor]:
    """`words` and `written` of `on_real_words` when the second neuron is a stranger. One stranger
    for each neuron would leave these shares noisy, so we average over some."""
    draws = []
    for _ in range(DRAWS):
        strangers = someone_else(first, len(down), generator)
        draws.append(on_real_words(block, states, down, torch.stack([first, strangers], dim=1)))
    return {key: torch.stack([draw[key] for draw in draws]).mean(0) for key in SHARES}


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


# The experiment


def one_model(name: str, function: NetSign, bound: float = BOUND) -> dict:
    model = decoders.load(name)
    generator, another = (torch.Generator().manual_seed(seed) for seed in (0, 1))
    first_block = round(SKIPPED * model.layers)
    states = read_by_mlps(model, w11b.passages(model))
    found: dict[str, dict[str, list[Tensor]]] = {kind: {} for kind in KINDS}
    neurons = beyond = 0
    for index in range(first_block, model.layers):
        gate, up, down = weights(model, index)
        neurons += len(gate)
        for kind in KINDS:
            pairs = find(gate, kind, bound)
            beyond += len(find(w12.shuffled(gate, generator), kind, w12.LOOSE))
            if not len(pairs):
                continue
            strangers = someone_else(pairs[:, 0], len(gate), generator)
            net = torch.as_tensor(function(up, down, pairs, strangers)).float()
            mixed = torch.stack([pairs[:, 0], strangers], dim=1)
            block = model.blocks[index]
            real = on_real_words(block, states[index], down, pairs)
            chance = shares_with_strangers(block, states[index], down, pairs[:, 0], another)
            rows = {
                "block": torch.full((len(pairs),), index),
                "both open": net[PAIR],
                "real words": real["cosine"],
                **{key: real[key] for key in SHARES},
                **{f"{key}, strangers": chance[key] for key in SHARES},
                "both open, strangers": net[STRANGER],
                "real words, strangers": on_real_words(block, states[index], down, mixed)["cosine"],
            }
            for key, values in rows.items():
                found[kind].setdefault(key, []).append(values)
    result: dict = {
        "blocks": [first_block, model.layers - 1],
        "neurons": neurons,
        "words": len(states[0]),
        "pairs after shuffling": beyond,
        "kinds": {},
    }
    for kind, parts in found.items():
        rows = {key: torch.cat(values) for key, values in parts.items()}
        blocks = rows["block"]
        per_block = blocks.unique(return_counts=True)[1]
        result["kinds"][kind] = {
            "pairs": len(blocks),
            "in how many blocks": len(per_block),
            "most in one block": int(per_block.max()),
            **{measure: describe(rows[measure], blocks) for measure in MEASURES},
            "strangers": {one: rows[f"{one}, strangers"].mean().item() for one in MEASURES},
            "gates open": gates_open(*(rows[key] for key in SHARES)),
            "gates open, strangers": gates_open(*(rows[f"{key}, strangers"] for key in SHARES)),
            "points": {measure: rows[measure].tolist() for measure in MEASURES},
        }
    return result


@torch.no_grad()
def experiment(net_sign: NetSign = net_sign, models: Sequence[str] = MODELS) -> dict:
    """Pair up neurons by their gates. Compare the two from their weights, then on real words."""
    return {name: one_model(name, net_sign) for name in models}


# What we print and draw


def signed(row: dict) -> str:
    low, high = row["interval"]
    return f"{row['mean']:+.2f} [{low:+.2f}, {high:+.2f}]"


def percent(share: float) -> str:
    return f"{100 * share:.0f}%"


def label(name: str, kind: str) -> str:
    """GPT-2's neurons have no gates. There we pair up what they read."""
    return kind.replace("gates", "inputs").replace("gate", "input") if name == "GPT-2" else kind


def summary(result: dict) -> str:
    """Every number that the guide quotes."""
    lines = []
    for name, row in result.items():
        first, last = row["blocks"]
        lines += [
            f"{name}, blocks {first} to {last}, {row['neurons']:,} neurons, {row['words']:,} words",
            (
                f"  {'cosine of what two add':<24}{'pairs':>6}{'both gates open':>23}"
                f"{'on real words':>23}{'above 0':>9}{'below 0':>9}"
            ),
        ]
        for kind, one in row["kinds"].items():
            real = torch.tensor(one["points"]["real words"])
            lines.append(
                f"  {label(name, kind):<24}{one['pairs']:>6}{signed(one['both open']):>23}"
                f"{signed(one['real words']):>23}{int((real > 0).sum()):>9}"
                f"{int((real < 0).sum()):>9}"
            )
            weights, words = one["strangers"].values()
            lines.append(
                f"  {'  with a stranger':<24}{'':>6}{weights:>+9.2f}{'':>14}{words:>+9.2f}"
            )
        lines.append(f"  {'gates open':<24}" + "".join(f"{gates:>22}" for gates in GATES))
        for kind, one in row["kinds"].items():
            for who, key in (
                (label(name, kind), "gates open"),
                (
                    "  with strangers",
                    "gates open, strangers",
                ),
            ):
                shares = one[key].values()
                cells = (f"{percent(row['words'])} / {percent(row['written'])}" for row in shares)
                lines.append(f"  {who:<24}" + "".join(f"{cell:>22}" for cell in cells))
        lines += [
            (
                f"  {label(name, kind)}: from {one['in how many blocks']} blocks, at most "
                f"{one['most in one block']} from one"
            )
            for kind, one in row["kinds"].items()
        ]
        lines += [
            f"  pairs beyond 0.5 or -0.5 once we shuffle what they read: {row['pairs after shuffling']}",
            "",
        ]
    lines += [
        "[95% intervals: we draw whole blocks]",
        "[gates open: share of the words / share of what the two write, averaged over pairs.",
        " We add up the squared lengths of both writes, so nothing cancels]",
    ]
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """One dot per pair: what the weights say, and what the two do on real words."""
    figure, axes = plt.subplots(
        1, len(result), figsize=(4.7 * len(result), 4.9), layout="constrained", squeeze=False
    )
    for axis, (name, row) in zip(axes[0], result.items(), strict=True):
        axis.axhline(0, color=core.MUTED, linewidth=1)
        axis.axvline(0, color=core.MUTED, linewidth=1)
        for kind, color in zip(KINDS, (core.BLUE, core.ORANGE), strict=True):
            one = row["kinds"].get(kind)
            if one is None:
                continue
            across, up = (one["points"][measure] for measure in MEASURES)
            axis.plot(across, up, "o", color=color, alpha=0.5, markersize=6, markeredgewidth=0)
            axis.text(0.12, -0.6 if kind == KINDS[0] else -0.76, label(name, kind), color=color)
        axis.set_xlim(-1.05, 1.05)
        axis.set_ylim(-1.05, 1.05)
        ticks = [-1, -0.5, 0, 0.5, 1], [f"{MINUS}1\nopposite", "", "0", "", "+1\nthe same"]
        axis.set_xticks(*ticks)
        axis.set_yticks([-1, -0.5, 0, 0.5, 1], [f"{MINUS}1", "", "0", "", "+1"])
        axis.set_title(name, loc="left", fontsize=11)
        core.style(axis, grid="both")
        both = "both fired" if name == "GPT-2" else "both gates were open"
        axis.set_xlabel(f"Cosine if {both} (weights)", color=core.MUTED)
    axes[0, 0].set_ylabel("Cosine on real words", color=core.MUTED)
    return core.titled(
        figure, "Do two neurons add the same thing to the state, or opposite things?"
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
        "Not yet, first row. With its gate set to 1, neuron n adds (up[n] @ x) * down[n]. Which "
        "matrix does that? Take the cosine between two such matrices."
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
    one, turned_away = torch.ones(2, 3), torch.tensor([[1.0], [-2.0]]).expand(2, 3)
    alone = function(one, turned_away, torch.tensor([[0, 1]]), torch.tensor([1])).float()
    assert alone.shape == (2, 1), "Return [2, 1] for a single pair. A `squeeze` drops that."
    assert same(alone, -torch.ones(2, 1)), "These two add exact opposites, so their cosine is -1."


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
