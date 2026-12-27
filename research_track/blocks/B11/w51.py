"""W51: sparse networks that add, tested on the sums that a random test leaves out.

Every network adds two five-digit numbers. It reads `a + b =` one digit at a time, the largest
place first, and writes a six-digit answer. We run several networks side by side, so each weight
array starts with one row per network.
"""

from __future__ import annotations

import argparse
import math
import os
from collections.abc import Callable
from functools import cache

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
SEEDS, STEPS, BATCH = 5, 6000, 512
FILE = core.HERE / "results" / "W51_networks.npz"
NAMES = {
    "dense": "all weights",
    "sparse 10%": "10%, sparse while learning",
    "pruned 10%": "10%, pruned afterwards",
    "sparse 5%": "5%, sparse while learning",
    "pruned 5%": "5%, pruned afterwards",
}

Networks = dict[str, Tensor]


def keep_largest(weights: Tensor, share: float) -> Tensor:
    """Keep this share of the weights, the largest in size, and set the others to zero.

    `weights` can have any shape. Return a new tensor and leave `weights` alone.
    """
    count = round(share * weights.numel())
    smallest = weights.abs().flatten().topk(count).values[-1]
    return torch.where(weights.abs() >= smallest, weights, 0)


def carry_chains(count: int, nines: int, generator: torch.Generator) -> tuple[Tensor, Tensor]:
    """Draw sums in which a carry has to pass through exactly `nines` nines.

    Return the digits of both numbers as `[count, 5]`, with the largest place first.
    """
    a, b = (torch.randint(10, (5 * count, DIGITS), generator=generator) for _ in range(2))
    rows, start = torch.arange(len(a)), torch.randint(nines, DIGITS, (len(a),), generator=generator)
    for step in range(1, nines + 1):  # the places above `start` add up to nine
        b[rows, start - step] = 9 - a[rows, start - step]
    found = longest_chain(a, b) == nines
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
    """The same step as `keep_largest`, for all networks at once and in place."""
    for name in MATRICES:
        weights = networks[name].data
        sizes = weights.abs().flatten(1)
        smallest = sizes.topk(round(share * sizes.shape[1])).values[:, -1]
        weights.mul_(weights.abs() >= smallest[:, None, None])


def train(
    networks: Networks,
    share: float = 1.0,
    steps: int = STEPS,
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
                size = round(chains * BATCH)
                built = carry_chains(size, 2 + (step + network) % 3, builders[network])
                a[: len(built[0])], b[: len(built[1])] = (x.to(device) for x in built)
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


def train_all() -> None:
    """Train every kind of network, and add each to the result file as soon as it's done."""
    made = dict(np.load(FILE)) if FILE.exists() else {}

    def keep(kind: str, make: Callable[[], Networks]) -> None:
        if f"{kind}/token" not in made:
            print(kind, flush=True)
            networks = make()
            made.update({f"{kind}/{name}": w.half().numpy() for name, w in networks.items()})
            np.savez_compressed(FILE, **made)

    keep("dense", lambda: train(start()))
    keep("sparse 5%", lambda: train(start(), 0.05))
    keep("sparse 10%", lambda: train(start(), 0.1))
    dense = {name: weights.float() for name, weights in load(made)["dense"].items()}
    for share in (0.1, 0.05):
        pruned = shrink(dense, share)
        retrain = lambda: train(pruned, steps=STEPS // 2, rate=1e-3, hold_zeros=True)  # noqa: B023, E731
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
