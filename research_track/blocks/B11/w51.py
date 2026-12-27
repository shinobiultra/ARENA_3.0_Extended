"""W51: sparse networks that add, tested on the sums that a random test leaves out.

Every network adds two five-digit numbers. It reads `a + b =` one digit at a time, the largest
place first, and writes a six-digit answer. We run several networks side by side, so each weight
array starts with one row per network.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable
from functools import cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.figure import Figure
from torch import Tensor
from torch.testing import assert_close

from . import common as core

DIGITS, WIDTH, HEADS, LAYERS = 5, 64, 4, 2
PLUS, EQUALS, VOCABULARY = 10, 11, 12
LENGTH = 3 * DIGITS + 3  # a, plus, b, equals and one more digit for the answer
MATRICES = (
    "token", "position", "output",
    *(f"{name}{layer}" for layer in range(LAYERS)
      for name in ("query", "key", "value", "mix", "up", "down")),
)  # fmt: skip
SEEDS, UPDATES, BATCH = 5, 6000, 512
STUCK = 4  # the network that we cut to 10% and that never recovers
FILE = core.HERE / "results" / "W51_networks.npz"
NAMES = {
    "dense": "all weights",
    "sparse 10%": "10%, sparse while learning",
    "pruned 10%": "10%, pruned afterwards",
    "sparse 5%": "5%, sparse while learning",
    "pruned 5%": "5%, pruned afterwards",
}

Networks = dict[str, Tensor]
w51 = sys.modules[__name__]  # so that your functions read the same here and in the notebook


def keep_largest(weights: Tensor, share: float) -> Tensor:
    """Keep this share of the weights, the largest in size, and set the others to zero.

    `weights` can have any shape. Return a new tensor and leave `weights` alone.
    """
    count = round(share * weights.numel())
    largest = weights.abs().flatten().topk(count).indices
    kept = torch.zeros_like(weights).flatten()
    kept[largest] = weights.flatten()[largest]
    return kept.view_as(weights)


def carry_chains(count: int, nines: int, generator: torch.Generator) -> tuple[Tensor, Tensor]:
    """Draw sums in which a carry has to pass through exactly `nines` nines.

    Return the digits of both numbers as `[count, 5]`, with the largest place first.
    """
    draws = 5 * count + 50  # more than we need, because we throw some away
    a, b = (torch.randint(10, (draws, 5), generator=generator) for _ in range(2))
    rows, start = torch.arange(draws), torch.randint(nines, 5, (draws,), generator=generator)
    for step in range(1, nines + 1):  # the places above `start` add up to nine
        b[rows, start - step] = 9 - a[rows, start - step]
    found = w51.longest_chain(a, b) == nines
    return a[found][:count], b[found][:count]


# Sums


def longest_chain(a: Tensor, b: Tensor) -> Tensor:
    """How many nines in a row does a carry pass through? −1 means that nothing carries."""
    total = a + b
    longest = run = torch.full((len(a),), -1, device=a.device)
    for place in reversed(range(DIGITS)):
        passes = (total[:, place] == 9) & (run >= 0)
        run = torch.where(total[:, place] > 9, 0, torch.where(passes, run + 1, -1))
        longest = torch.maximum(longest, run)
    return longest


def add(a: Tensor, b: Tensor, nines: int = DIGITS) -> Tensor:
    """The six digits of a + b. With a small `nines`, use a rule that gives up on longer chains."""
    total = F.pad(a + b, (1, 0))
    carry = torch.zeros_like(total)
    for place in range(DIGITS):
        waiting = torch.ones(len(a), dtype=torch.bool, device=a.device)
        for below in range(place + 1, min(place + 2 + nines, DIGITS + 1)):
            carry[:, place] += waiting & (total[:, below] > 9)
            waiting = waiting & (total[:, below] == 9)
    return (total + carry) % 10


def held_out(a: Tensor, b: Tensor) -> Tensor:
    """One sum in five, whichever number comes first. We never build one of these for training."""
    places = 10 ** torch.arange(DIGITS - 1, -1, -1, device=a.device)
    return (a * places).sum(1) * (b * places).sum(1) // 1000 % 5 == 0


def write(a: Tensor, b: Tensor) -> Tensor:
    """The whole sum as tokens: a + b = c."""
    plus, equals = (torch.full_like(a[:, :1], sign) for sign in (PLUS, EQUALS))
    return torch.cat([a, plus, b, equals, add(a, b)], dim=1)


def random_sums(count: int, generator: torch.Generator) -> tuple[Tensor, Tensor]:
    return tuple(
        torch.randint(10, (count, DIGITS), generator=generator, device=generator.device)
        for _ in range(2)
    )


# The networks


def start(seeds: int = SEEDS) -> Networks:
    """Fresh transformers with two blocks, one per seed."""
    shapes = {"token": (VOCABULARY, WIDTH), "position": (LENGTH - 1, WIDTH)}
    shapes |= {"output": (WIDTH, VOCABULARY)}
    spread = {"token": 0.1, "position": 0.1, "output": WIDTH**-0.5}
    for layer in range(LAYERS):
        for name in ("query", "key", "value", "mix"):
            shapes[f"{name}{layer}"] = (WIDTH, WIDTH)
            spread[f"{name}{layer}"] = WIDTH**-0.5 / (2 if name == "mix" else 1)
        shapes |= {f"up{layer}": (WIDTH, 4 * WIDTH), f"down{layer}": (4 * WIDTH, WIDTH)}
        spread |= {f"up{layer}": WIDTH**-0.5, f"down{layer}": (4 * WIDTH) ** -0.5 / 2}
    networks = {}
    for name, shape in shapes.items():
        draws = [
            torch.randn(shape, generator=torch.Generator().manual_seed(1000 * seed + place))
            for place, seed in ((list(shapes).index(name), seed) for seed in range(seeds))
        ]
        networks[name] = spread[name] * torch.stack(draws)
    for layer in range(LAYERS):
        networks[f"bias{layer}"] = torch.zeros(seeds, 4 * WIDTH)
        networks |= {f"norm{layer}{part}": torch.ones(seeds, WIDTH) for part in "ab"}
    networks["norm"] = torch.ones(seeds, WIDTH)
    return networks


def forward(networks: Networks, tokens: Tensor) -> Tensor:
    """Scores for the next digit, `[network, sum, position, 12]`.

    `tokens` is `[sum, position]`, or `[network, sum, position]` if each network has its own.
    """
    count = len(networks["token"])
    tokens = tokens.expand(count, *tokens.shape[-2:])
    rows, length = torch.arange(count, device=tokens.device)[:, None, None], tokens.shape[-1]

    def norm(state: Tensor, scale: Tensor) -> Tensor:
        size = (state.square().mean(-1, keepdim=True) + 1e-6).sqrt()
        return state / size * scale[:, None, None]

    def times(state: Tensor, matrix: Tensor) -> Tensor:
        return (state.flatten(1, 2) @ matrix).view(*state.shape[:3], -1)

    state = networks["token"][rows, tokens] + networks["position"][:, None, :length]
    for layer in range(LAYERS):
        inputs = norm(state, networks[f"norm{layer}a"])
        query, key, value = (
            times(inputs, networks[f"{name}{layer}"]).unflatten(-1, (HEADS, -1)).transpose(2, 3)
            for name in ("query", "key", "value")
        )
        mixed = F.scaled_dot_product_attention(query, key, value, is_causal=True)
        state = state + times(mixed.transpose(2, 3).flatten(3), networks[f"mix{layer}"])
        inputs = times(norm(state, networks[f"norm{layer}b"]), networks[f"up{layer}"])
        neurons = F.gelu(inputs + networks[f"bias{layer}"][:, None, None])
        state = state + times(neurons, networks[f"down{layer}"])
    return times(norm(state, networks["norm"]), networks["output"])


@torch.no_grad()
def right(networks: Networks, a: Tensor, b: Tensor, at_once: int = 500) -> list[float]:
    """The share of sums that each network gets right. All six digits have to match."""
    correct = torch.zeros(len(networks["token"]), device=a.device)
    for first in range(0, len(a), at_once):
        text = write(a[first : first + at_once], b[first : first + at_once])
        scores = forward(networks, text[:, :-1])[:, :, -DIGITS - 1 :]
        correct += (scores.argmax(-1) == text[:, -DIGITS - 1 :]).all(-1).sum(1)
    return (correct / len(a)).tolist()


def shrink(networks: Networks, share: float, step: Callable = keep_largest) -> Networks:
    """Apply a sparsity step to every weight matrix of every network."""
    return {
        name: torch.stack([step(matrix, share) for matrix in weights])
        if name in MATRICES
        else weights
        for name, weights in networks.items()
    }


# Training. This is how we made the saved networks.


def shrink_together(networks: Networks, share: float) -> None:
    """The same step as `keep_largest`, for all networks at once and in place.

    If several weights tie for the last place, it keeps them all.
    """
    for name in MATRICES:
        weights = networks[name].data
        sizes = weights.abs().flatten(1)
        smallest = sizes.topk(round(share * sizes.shape[1])).values[:, -1]
        weights.mul_(weights.abs() >= smallest[:, None, None])


def train(
    networks: Networks,
    share: float = 1.0,
    steps: int = UPDATES,
    rate: float = 2e-3,
    chains: float = 0.0,
    hold_zeros: bool = False,
) -> Networks:
    """Train on random sums. Each network draws its own.

    The share of weights shrinks from 100% to `share` over the first half of training. With
    `hold_zeros`, the zeros of a pruned network stay zero instead. `chains` is the share of
    sums that come from `carry_chains`, with two, three or four nines.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    networks = {name: w.clone().to(device).requires_grad_() for name, w in networks.items()}
    masks = {name: networks[name].detach() != 0 for name in MATRICES} if hold_zeros else {}
    count = len(networks["token"])
    generators = [torch.Generator(device).manual_seed(seed) for seed in range(count)]
    builders = [torch.Generator().manual_seed(seed) for seed in range(count)]
    optimizer = torch.optim.AdamW(
        networks.values(), lr=rate, betas=(0.9, 0.98), weight_decay=0, fused=device == "cuda"
    )
    run = torch.compile(forward) if device == "cuda" else forward
    for step in range(steps):
        decay = 0.5 * (1 + math.cos(math.pi * step / steps))
        for group in optimizer.param_groups:
            group["lr"] = rate * min(1, (step + 1) / 200) * max(0.02, decay)
        text = []
        for network, generator in enumerate(generators):
            a, b = random_sums(BATCH, generator)
            if chains:
                size, nines = round(chains * BATCH), 2 + (step + network) % 3
                more = carry_chains(2 * size, nines, builders[network])
                allowed = ~held_out(*more)
                a[:size], b[:size] = (digits[allowed][:size].to(device) for digits in more)
            text.append(write(a, b))
        text = torch.stack(text)
        with torch.autocast(device, dtype=torch.bfloat16):
            scores = run(networks, text[:, :, :-1])[:, :, -DIGITS - 1 :]
        answers = text[:, :, -DIGITS - 1 :]
        loss = F.cross_entropy(scores.float().flatten(0, 2), answers.flatten()) * count
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            if share < 1:
                shrink_together(networks, share ** min(1, 2 * step / steps))
            for name, mask in masks.items():
                networks[name].mul_(mask)
        if step % 1000 == 999:
            print(f"step {step + 1}: loss {loss.item() / count:.4f}", flush=True)
    return {name: weights.detach().cpu() for name, weights in networks.items()}


def train_all(file: Path) -> None:
    """Train every kind of network, and add each to `file` as soon as it's done."""
    made = dict(np.load(file)) if file.exists() else {}

    def keep(kind: str, make: Callable[[], Networks]) -> None:
        if f"{kind}/token" not in made:
            print(kind, flush=True)
            networks = make()
            made.update({f"{kind}/{name}": w.half().numpy() for name, w in networks.items()})
            np.savez_compressed(file, **made)

    keep("dense", lambda: train(start()))
    keep("sparse 5%", lambda: train(start(), 0.05))
    keep("sparse 10%", lambda: train(start(), 0.1))
    dense = {name: weights.float() for name, weights in load(made)["dense"].items()}
    for share in (0.1, 0.05):
        pruned = {name: weights.clone() for name, weights in dense.items()}
        shrink_together(pruned, share)
        retrain = lambda: train(pruned, steps=UPDATES // 2, rate=1e-3, hold_zeros=True)  # noqa: B023
        keep(f"pruned {100 * share:.0f}%", retrain)
    keep("sparse 5%, more chains", lambda: train(start(), 0.05, chains=0.1))


def load(arrays: dict[str, np.ndarray]) -> dict[str, Networks]:
    kinds: dict[str, Networks] = {}
    for name, values in arrays.items():
        kind, _, part = name.partition("/")
        kinds.setdefault(kind, {})[part] = torch.from_numpy(values).float()
    return kinds


@cache
def saved_networks() -> dict[str, Networks]:
    with np.load(FILE) as arrays:
        return load(dict(arrays))


# The experiment


def one_network(networks: Networks, number: int, copies: int = 1) -> Networks:
    """A single one of the networks, or several copies of it."""
    return {name: torch.stack([made[number]] * copies) for name, made in networks.items()}


def rescue() -> dict:
    """Cut the stuck network again, and let one digit keep its largest weight.

    We train five copies of each version, on different sums.
    """
    dense = saved_networks()["dense"]
    generator, found = torch.Generator().manual_seed(0), {}
    tests = random_sums(4000, generator), carry_chains(800, 3, generator)
    for name, digit in {"as it was": None, "with a 0": 0, "with a 9": 9}.items():
        cut = one_network(dense, STUCK, copies=SEEDS)
        shrink_together(cut, 0.1)
        if digit is not None:
            row = dense["token"][STUCK, digit]
            place = row.abs().argmax()
            cut["token"][:, digit, place] = row[place]
        trained = train(cut, steps=UPDATES // 2, rate=1e-3, hold_zeros=True)
        found[name] = [right(trained, *test) for test in tests]
    return found


def how_often() -> list[float]:
    """The exact share of random sums whose longest chain has 0, 1, 2, 3 or 4 nines."""
    kinds = torch.cartesian_prod(*[torch.arange(3)] * DIGITS)  # below nine, nine, or a carry
    total = torch.tensor([0, 9, 10])[kinds]
    chance = torch.tensor([0.45, 0.1, 0.45], dtype=torch.float64)[kinds].prod(1)
    chain = longest_chain(total, torch.zeros_like(total))
    return [chance[chain == nines].sum().item() for nines in range(DIGITS)]


def rules(tests: dict[str, tuple[Tensor, Tensor]]) -> dict:
    """What do four rules score that can't add?"""

    def two_nines(a: Tensor, b: Tensor) -> Tensor:
        b = b.clone()
        b[:, 1:3] = 9 - a[:, 1:3]
        return add(a, b)

    guesses = {
        "gives up after one nine": lambda a, b: add(a, b, nines=1),
        "assumes two nines": two_nines,  # in the second and the third pair
        "always 100000": lambda a, b: torch.tensor([1, 0, 0, 0, 0, 0]).expand(len(a), 6),
        "10000 and the last digit": lambda a, b: (
            torch.tensor([1, 0, 0, 0, 0, 1]) * torch.where(torch.arange(6) < 5, 1, add(a, b))
        ),
    }
    return {
        rule: {
            name: (guess(a, b) == add(a, b)).all(1).double().mean().item()
            for name, (a, b) in tests.items()
        }
        for rule, guess in guesses.items()
    }


def experiment(
    keep_largest: Callable[[Tensor, float], Tensor] = keep_largest,
    carry_chains: Callable[..., tuple[Tensor, Tensor]] = carry_chains,
    sums: int = 4_000,
    chains: int = 800,
) -> dict:
    """Score dense and sparse networks on random sums, then on sums with long chains."""
    networks, generator = saved_networks(), torch.Generator().manual_seed(0)
    tests = {"random": random_sums(sums, generator)}
    for nines in range(DIGITS):
        a, b = carry_chains(6 * chains, nines, generator)
        unseen = held_out(a, b)
        tests[f"{nines} nines"] = a[unseen][:chains], b[unseen][:chains]
    scores = {
        kind: {name: right(networks[kind], *test) for name, test in tests.items()}
        for kind in networks
    }
    a, b = tests["random"]
    first, stuck = (a[:1000], b[:1000]), one_network(networks["pruned 10%"], STUCK)
    unclear = (torch.cat([a, b], dim=1) % 9 == 0).any(1)  # sums with a 0 or a 9
    many = random_sums(1_000_000, torch.Generator().manual_seed(0))  # for the rules, that's quick
    often = how_often()
    return {
        "weights": {
            kind: sorted(
                sum(int((made[name][seed] != 0).sum()) for name in MATRICES)
                for seed in range(SEEDS)
            )[SEEDS // 2]
            for kind, made in networks.items()
        },
        "sums": {name: len(test[0]) for name, test in tests.items()},
        "scores": scores,
        "rules": rules(tests | {"random": many}),
        "the stuck network": {
            "with a 0 or a 9": right(stuck, a[unclear], b[unclear])[0],
            "all other sums": right(stuck, a[~unclear], b[~unclear])[0],
        },
        "cut, not trained again": {
            f"{100 * share:.0f}%": right(shrink(networks["dense"], share, keep_largest), *first)
            for share in (0.5, 0.1, 0.05)
        },
        "in a million random sums": [1e6 * share for share in often],
        "sums in training": UPDATES * BATCH,
    }


# What we print and draw


def percent(values: float | list[float]) -> str:
    """One share, or the lowest and highest of several."""

    def text(value: float) -> str:
        return f"{100 * value:.0f}" if value < 0.95 or value == 1 else f"{100 * value:.1f}"

    if isinstance(values, float):
        return text(values)
    low, high = text(min(values)), text(max(values))
    return low if low == high else f"{low} to {high}"


def summary(result: dict) -> str:
    names = list(result["sums"])
    lines = [
        f"Sums right, in %. The lowest and highest of {SEEDS} networks.",
        f"{'':<27}{'weights':>8}" + "".join(f"{name:>14}" for name in names),
    ]
    for kind, name in NAMES.items():
        row = "".join(f"{percent(result['scores'][kind][test]):>14}" for test in names)
        lines.append(f"{name:<27}{result['weights'][kind]:>8,}{row}")
    for rule, scores in result["rules"].items():
        row = "".join(f"{percent(scores[test]):>14}" for test in names)
        lines.append(f"{rule:<27}{'':>8}{row}")
    lines.append("")
    millions = result["sums in training"] / 1e6
    seen = [f"{millions * count:,.0f}" for count in result["in a million random sums"]]
    lines.append(
        f"In its {result['sums in training']:,} training sums, a network met about {seen[2]} with "
        f"2 nines, {seen[3]} with 3 and {seen[4]} with 4."
    )
    for share, scores in result["cut, not trained again"].items():
        lines.append(
            f"Full networks cut to {share} and not trained again: {percent(scores)}% right"
        )
    return "\n".join(lines)


def digit_table(kind: str = "pruned 10%") -> str:
    """How many of its 64 numbers does each digit have left?"""
    counts = (saved_networks()[kind]["token"][:, :10] != 0).sum(-1).tolist()
    scores = core.saved("W51")["scores"][kind]["random"]
    lines = [f"{'Numbers left for':<20}" + "".join(f"{digit:>4}" for digit in range(10))]
    lines[0] += f"{'random sums right':>21}"
    for place, (row, score) in enumerate(zip(counts, scores, strict=True), start=1):
        cells = "".join(f"{count:>4}" for count in row)
        lines.append(f"{f'network {place}':<20}{cells}{percent(score):>20}%")
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """Each network's score on random sums, and on longer and longer chains. Lines are medians."""
    names = list(result["sums"])
    places = [0, *(1.5 + nines for nines in range(DIGITS))]
    figure, axes = plt.subplots(1, 2, figsize=(9.8, 4.5), sharey=True, layout="constrained")
    for axis, title, kinds in (
        (axes[0], "Sparse while learning", ("dense", "sparse 10%", "sparse 5%")),
        (axes[1], "Pruned afterwards", ("dense", "pruned 10%", "pruned 5%")),
    ):
        rule = [100 * result["rules"]["gives up after one nine"][name] for name in names]
        axis.plot(places[1:], rule[1:], color=core.MUTED, linestyle="--", linewidth=1.3)
        axis.hlines(rule[0], -0.35, 0.35, color=core.MUTED, linestyle="--", linewidth=1.3)
        for kind, color, shift, label in zip(
            kinds,
            (core.INK, core.AQUA, core.ORANGE),
            (-0.13, 0, 0.13),
            ("all weights", "10% of them", "5% of them"),
            strict=True,
        ):
            scores = [[100 * score for score in result["scores"][kind][name]] for name in names]
            middle = [sorted(values)[len(values) // 2] for values in scores]
            axis.plot(places[1:], middle[1:], color=color, linewidth=2, label=label)
            axis.hlines(middle[0], -0.35, 0.35, color=color, linewidth=2)
            for place, values in zip(places, scores, strict=True):
                axis.scatter([place + shift] * len(values), values, s=17, color=color, zorder=3)
        axis.set_xticks(places, ["random", *range(DIGITS)])
        axis.set_xlabel("Nines that the carry has to pass", color=core.MUTED, x=0.62)
        axis.set_title(title, loc="left", fontsize=11, color=core.INK)
        core.style(axis, grid="y")
        axis.tick_params(axis="x", colors=core.INK)
        for rule in ("always 100000", "10000 and the last digit"):
            score = 100 * result["rules"][rule]["4 nines"]
            axis.scatter(places[-1] + 0.4, score, s=34, marker="D", facecolors="none",
                         edgecolors=core.MUTED, zorder=3)  # fmt: skip
            if axis is axes[1]:
                axis.text(places[-1] + 0.6, score, rule.replace(" and ", "\nand "),
                          color=core.MUTED, va="center", fontsize=9)  # fmt: skip
    axes[0].set_ylim(-3, 104)
    axes[0].set_ylabel("Sums with all six digits right (%)", color=core.MUTED)
    axes[0].text(places[3] - 0.45, 30, "a rule that gives up\nafter one nine", color=core.MUTED,
                 ha="right", va="center")  # fmt: skip
    axes[1].legend(frameon=False, loc="center left", bbox_to_anchor=(0, 0.35), labelcolor=core.INK)
    return core.titled(figure, "Nearly all random sums right, and then the carry has to travel")


# Check your functions


def check_step(keep_largest: Callable[[Tensor, float], Tensor]) -> None:
    weights = torch.tensor([[3.0, -0.5, 0.2, -4.0, 1.0], [0.1, -2.0, 0.4, 0.3, -0.6]])
    given = weights.clone()
    answer = keep_largest(weights, 0.4)
    assert isinstance(answer, Tensor), "Return the weights as a tensor."
    assert_close(weights, given, msg="Your function changed `weights` itself. Return a new tensor.")
    assert answer.dtype != torch.bool, "Return the weights, not the mask."
    kept = weights.abs() >= 1
    assert not torch.equal(answer, torch.where(kept, 0, weights)), "You zeroed the largest ones."
    by_value = torch.where(weights >= 0.3, weights, 0)
    assert not torch.equal(answer, by_value), "−4 is a large weight. Compare sizes, not values."
    by_row = torch.tensor([[3.0, 0, 0, -4.0, 0], [0, -2.0, 0, 0, -0.6]])
    assert not torch.equal(answer, by_row), "Compare all the weights of the matrix, not each row."
    found = int((answer != 0).sum())
    assert found == 4, f"A share of 0.4 leaves 4 of these 10 weights. Yours leaves {found}."
    assert_close(answer, torch.where(kept, weights, 0), msg="Kept weights keep their old values.")
    assert_close(keep_largest(weights, 1.0), weights, msg="A share of 1.0 keeps every weight.")
    print("keep_largest passes all checks.")


def check_sums(carry_chains: Callable[..., tuple[Tensor, Tensor]]) -> None:
    for nines in range(DIGITS):
        a, b = carry_chains(400, nines, torch.Generator().manual_seed(nines))
        assert a.shape == b.shape == (400, DIGITS), "Return two tensors of shape [count, 5]."
        digits = torch.cat([a, b])
        assert digits.dtype == torch.long and 0 <= digits.min() and digits.max() <= 9, (
            "Every entry is one digit, from 0 to 9."
        )
        chain = longest_chain(a, b)
        assert (chain >= nines).all(), (
            f"In {int((chain < nines).sum())} of your 400 sums, no carry passes through {nines} "
            "nines. Something has to carry into the lowest of them."
        )
        assert (chain == nines).all(), f"Some of your chains pass through more than {nines} nines."
        total, starts = a + b, set()
        for place in range(nines, DIGITS):  # where does a carry start that passes them all?
            chains = (total[:, place] > 9) & (total[:, place - nines : place] == 9).all(1)
            starts |= {place} if int(chains.sum()) > 20 else set()
        assert len(starts) == DIGITS - nines, "Let the long chain start at any place, by chance."
        assert len(torch.unique(torch.cat([a, b], dim=1), dim=0)) > 350, "Many sums are the same."
        again = carry_chains(400, nines, torch.Generator().manual_seed(nines))
        assert torch.equal(torch.cat(again), digits), (
            "The same generator should give the same sums. Pass `generator` to every random draw."
        )
    print("carry_chains passes all checks.")


BROKEN = '''
def nines_at_the_end(count, nines, generator):
    a, b = (torch.randint(10, (count, 5), generator=generator) for _ in range(2))
    b[:, 5 - nines :] = 9 - a[:, 5 - nines :]
    return a, b
'''
BROKEN_RUN = "show(w51, w51.experiment(keep_largest, nines_at_the_end))"
STEPS = [
    core.Step(
        write=("keep_largest", "carry_chains"),
        run="""
w51.check_step(keep_largest)
w51.check_sums(carry_chains)
show(w51, w51.experiment(keep_largest, carry_chains))
""",
    ),
    core.Step(run="print(w51.digit_table())"),
]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--stuck", action="store_true")
    parser.add_argument("--rescue", action="store_true")
    parser.add_argument("--train", type=Path, metavar="FILE")
    options, rest = parser.parse_known_args()
    if options.train:  # train afresh, and score these networks in place of ours
        train_all(options.train)
        FILE = options.train
    if options.stuck:
        print(digit_table())
    elif options.rescue:
        found = core.readable(rescue())
        for name, (some, chains) in found.items():
            print(f"{name:<12}{percent(some):>14}% of random sums, {percent(chains)}% with 3 nines")
        if "--save" in rest:
            file = core.HERE / "results" / "W51_rescue.json"
            file.write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8")
    else:
        core.command("W51", experiment, summary, draw, rest)
