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
from collections.abc import Callable, Sequence
from functools import cache, partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.figure import Figure
from torch import Tensor

from . import common as core

DIGITS, WIDTH, HEADS, LAYERS = 5, 64, 4, 2
PLUS, EQUALS, VOCABULARY = 10, 11, 12
LENGTH = 3 * DIGITS + 3  # a, plus, b, equals and one more digit for the answer
TABLES = ("token", "position", "output")  # small: 12, 17 and 12 rows of 64 numbers
INNER = tuple(
    f"{name}{layer}"
    for layer in range(LAYERS)
    for name in ("query", "key", "value", "mix", "up", "down")
)
MATRICES = TABLES + INNER
SEEDS, UPDATES, BATCH = 5, 6000, 512
CHAINS = 800  # sums for each length of the chain
STUCK = 4  # the network that we cut to 10% and that never recovers
FILE = core.HERE / "results" / "W51_networks.npz"
MORE, BOTH = "sparse 5%, more chains", "sparse 5%, chains and twins"
NAMES = {
    "dense": "all weights",
    "sparse 5%": "5% of the weights",
    MORE: "5% of the weights, extra chains",
    BOTH: "5% of the weights, extra chains and twins",
    "pruned 10%": "10%, pruned afterwards",
    "pruned 5%": "5%, pruned afterwards",
}

Networks = dict[str, Tensor]
w51 = sys.modules[__name__]  # so that your functions read the same here and in the notebook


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


def stop_carry(a: Tensor, b: Tensor, nines: int) -> tuple[Tensor, Tensor]:
    """Return the twins of these sums: nothing carries into their row of nines any more.

    The sums come from `carry_chains`. In the pair that starts the chain, below the nines,
    replace both digits by nine minus the digit. Leave everything else as it is.
    """
    total, a, b = a + b, a.clone(), b.clone()
    for start in range(nines, 5):
        chain = (total[:, start] > 9) & (total[:, start - nines : start] == 9).all(1)
        a[chain, start] = 9 - a[chain, start]
        b[chain, start] = 9 - b[chain, start]
    return a, b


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


def add(a: Tensor, b: Tensor, nines: int = DIGITS, guess: int = 0) -> Tensor:
    """The six digits of a + b.

    With a small `nines`, you get a rule that looks through at most so many nines. If it still
    doesn't know whether a carry comes, it takes its `guess`, 0 or 1.
    """
    total = F.pad(a + b, (1, 0))
    carry = torch.zeros_like(total)
    for place in range(DIGITS):
        waiting = torch.ones(len(a), dtype=torch.bool, device=a.device)
        for below in range(place + 1, min(place + 2 + nines, DIGITS + 1)):
            carry[:, place] += waiting & (total[:, below] > 9)
            waiting = waiting & (total[:, below] == 9)
        if place + 1 + nines <= DIGITS:
            carry[:, place] += guess * waiting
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


def digits(*numbers: int) -> tuple[Tensor, ...]:
    """245 becomes [[0, 0, 2, 4, 5]]."""
    return tuple(torch.tensor([[int(digit) for digit in f"{n:0{DIGITS}}"]]) for n in numbers)


@torch.no_grad()
def answers(networks: Networks, first: int, second: int) -> list[int]:
    """What each network writes for a single sum, one digit after the other."""
    text = write(*digits(first, second))[:, : -DIGITS - 1].repeat(len(networks["token"]), 1)
    for _ in range(DIGITS + 1):
        digit = forward(networks, text[:, None])[:, 0, -1, :10].argmax(-1, keepdim=True)
        text = torch.cat([text, digit], dim=1)
    return [int("".join(map(str, row))) for row in text[:, -DIGITS - 1 :].tolist()]


@torch.no_grad()
def correct(networks: Networks, a: Tensor, b: Tensor, at_once: int = 500) -> Tensor:
    """Which sums does each network get right? `[network, sum]`. All six digits have to match."""
    found = []
    for first in range(0, len(a), at_once):
        text = write(a[first : first + at_once], b[first : first + at_once])
        scores = forward(networks, text[:, :-1])[:, :, -DIGITS - 1 :]
        found.append((scores.argmax(-1) == text[:, -DIGITS - 1 :]).all(-1))
    return torch.cat(found, dim=1)


def right(networks: Networks, a: Tensor, b: Tensor) -> list[float]:
    """The share of sums that each network gets right."""
    return correct(networks, a, b).double().mean(1).tolist()


# Training. This is how we made the saved networks.


def shrink(networks: Networks, share: float) -> None:
    """Keep this share of every weight matrix, the largest in size, and set the rest to zero.

    This works in place. If several weights tie for the last place, it keeps them all.
    """
    for name in MATRICES:
        weights = networks[name].data
        sizes = weights.abs().flatten(1)
        smallest = sizes.topk(round(share * sizes.shape[1])).values[:, -1]
        weights.mul_(weights.abs() >= smallest[:, None, None])


def extra_sums(
    step: int, network: int, size: int, twins: bool, generator: torch.Generator
) -> tuple[Tensor, ...]:
    """Sums with two, three or four nines for one step of one network, and none that's held out.

    With `twins`, the carry is gone from every other one.
    """
    nines = 2 + (step + network) % 3
    more = carry_chains(2 * size, nines, generator)
    if twins:
        every_other = torch.arange(2 * size)[:, None] % 2 == 0
        pairs = zip(more, stop_carry(*more, nines), strict=True)
        more = [torch.where(every_other, *pair) for pair in pairs]
    allowed = ~held_out(*more)
    return tuple(digits[allowed][:size] for digits in more)


def train(
    networks: Networks,
    share: float = 1.0,
    steps: int = UPDATES,
    rate: float = 2e-3,
    chains: float = 0.0,
    twins: bool = False,
    hold_zeros: bool = False,
) -> Networks:
    """Train on random sums. Each network draws its own.

    The share of weights shrinks from 100% to `share` over the first half of training. With
    `hold_zeros`, the zeros of a pruned network stay zero instead. `chains` is the share of
    sums that come from `carry_chains`, with two, three or four nines. With `twins`, the carry
    is gone from half of them.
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
                more = extra_sums(step, network, size, twins, builders[network])
                a[:size], b[:size] = (digits.to(device) for digits in more)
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
                shrink(networks, share ** min(1, 2 * step / steps))
            for name, mask in masks.items():
                networks[name].mul_(mask)
        if step % 1000 == 999:
            print(f"step {step + 1}: loss {loss.item() / count:.4f}", flush=True)
    return {name: weights.detach().cpu() for name, weights in networks.items()}


def train_all(file: Path) -> None:
    """Train every kind of network, and add each to `file` as soon as it's done.

    We did this twice. `results/W51_again.json` holds the scores of the second time.
    """
    made = dict(np.load(file)) if file.exists() else {}

    def keep(kind: str, make: Callable[[], Networks]) -> None:
        if f"{kind}/token" not in made:
            print(kind, flush=True)
            networks = make()
            made.update({f"{kind}/{name}": w.half().numpy() for name, w in networks.items()})
            np.savez_compressed(file, **made)

    keep("dense", lambda: train(start()))
    keep("sparse 5%", lambda: train(start(), 0.05))
    keep(MORE, lambda: train(start(), 0.05, chains=0.1))
    keep(BOTH, lambda: train(start(2 * SEEDS), 0.05, chains=0.1, twins=True))
    dense = load(made)["dense"]
    for kind, share in (("pruned 10%", 0.1), ("pruned 5%", 0.05)):
        pruned = {name: weights.clone() for name, weights in dense.items()}
        shrink(pruned, share)
        retrain = partial(train, pruned, steps=UPDATES // 2, rate=1e-3, hold_zeros=True)
        keep(kind, retrain)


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
    """Two kinder ways to cut a full network. This takes a GPU about eight minutes.

    First cut the stuck network again, but let one digit keep its largest numbers. We train five
    copies of each version, on different sums. Then cut all five networks to 5% step by step.
    """
    dense, generator = saved_networks()["dense"], torch.Generator().manual_seed(0)
    sums = random_sums(4000, generator), carry_chains(800, 3, generator)
    trained = {}
    for digit, count in ((0, 0), (0, 1), (9, 1), (9, 3)):
        cut = one_network(dense, STUCK, copies=SEEDS)
        shrink(cut, 0.1)
        kept = dense["token"][STUCK, digit]
        places = kept.abs().topk(count).indices
        cut["token"][:, digit, places] = kept[places]
        name = f"the {digit} keeps {count}" if count else "as it was"
        trained[name] = train(cut, steps=UPDATES // 2, rate=1e-3, hold_zeros=True)
    trained["cut slowly to 5%"] = train(dense, 0.05, steps=UPDATES // 2, rate=1e-3)
    others = [number for number in range(SEEDS) if number != STUCK]  # on the same sums
    trained["the other four"] = {
        name: made[others] for name, made in saved_networks()["pruned 10%"].items()
    }
    return {name: [right(made, *test) for test in sums] for name, made in trained.items()}


def how_often() -> list[float]:
    """The exact share of random sums whose longest chain has 0, 1, 2, 3 or 4 nines."""
    kinds = torch.cartesian_prod(*[torch.arange(3)] * DIGITS)  # below nine, nine, or a carry
    total = torch.tensor([0, 9, 10])[kinds]
    chance = torch.tensor([0.45, 0.1, 0.45], dtype=torch.float64)[kinds].prod(1)
    chain = longest_chain(total, torch.zeros_like(total))
    return [chance[chain == nines].sum().item() for nines in range(DIGITS)]


def tests(carry_chains: Callable[..., tuple[Tensor, Tensor]] = carry_chains) -> dict:
    """4,000 random sums, and 800 for each length of the chain.

    The chains come from the fifth of all sums that we kept out of the extra training sums.
    """
    generator, many = torch.Generator().manual_seed(0), 6 * CHAINS
    made = {"random sums": random_sums(4_000, generator)}
    for nines in range(4):
        a, b = carry_chains(many, nines, generator)
        assert len(a) == len(b) == many, f"We asked for {many:,} sums, and you return {len(a):,}."
        new = held_out(a, b)
        made[f"{nines} nines"] = a[new][:CHAINS], b[new][:CHAINS]
        assert len(a[new]) >= CHAINS, f"Only {len(a[new])} of these sums weren't used in training."
    return made


def rule(a: Tensor, b: Tensor, guess: int = 0) -> Tensor:
    """Which sums does a rule get right that looks through one nine and then guesses?"""
    return (add(a, b, nines=1, guess=guess) == add(a, b)).all(1)


def experiment(kinds: Sequence[str] = ("dense", "sparse 5%")) -> dict:
    """Score dense and sparse networks on random sums, then on sums with long chains."""
    networks, sums = saved_networks(), tests()
    a, b = sums["random sums"]
    stuck = one_network(networks["pruned 10%"], STUCK)
    unclear = (torch.cat([a, b], dim=1) % 9 == 0).any(1)  # sums with a 0 or a 9
    return {
        "weights": {
            kind: [
                sum(int((networks[kind][name][seed] != 0).sum()) for name in MATRICES)
                for seed in range(len(networks[kind]["token"]))
            ]
            for kind in kinds
        },
        "sums": {name: len(test[0]) for name, test in sums.items()},
        "scores": {
            kind: {name: right(networks[kind], *test) for name, test in sums.items()}
            for kind in kinds
        },
        "rule": {name: rule(*test).double().mean().item() for name, test in sums.items()},
        "the stuck network": {
            "with a 0 or a 9": right(stuck, a[unclear], b[unclear])[0],
            "all other sums": right(stuck, a[~unclear], b[~unclear])[0],
        },
        "in a million random sums": [1e6 * share for share in how_often()],
        "sums in training": UPDATES * BATCH,
    }


def twin_test(kinds: Sequence[str] = (MORE, "sparse 5%", "dense")) -> dict:
    """Score random sums, chains with three nines, their twins, and pairs with both sums right."""
    networks, sums = saved_networks(), tests()
    chains = sums["3 nines"]
    twins = stop_carry(*chains, 3)

    def score(answer: Callable[..., Tensor]) -> dict[str, list[float]]:
        some, comes, stops = (answer(*these) for these in (sums["random sums"], chains, twins))
        found = {"random sums": some, "chains": comes, "twins": stops, "both right": comes & stops}
        return {name: right.double().mean(1).tolist() for name, right in found.items()}

    return {
        "networks": {kind: score(partial(correct, networks[kind])) for kind in kinds},
        "rules": {
            "a rule that gives up": score(lambda a, b: rule(a, b, guess=0)[None]),
            "a rule that expects a carry": score(lambda a, b: rule(a, b, guess=1)[None]),
        },
        "example": {
            f"{first} + {second} = {first + second}": answers(networks[MORE], first, second)
            for first, second in ((24537, 55468), (24532, 55461))
        },
    }


def met_before() -> dict:
    """Which of our twins were among the extra training sums, perhaps with the numbers swapped?

    We only held out the chains. This draws all the extra sums again, which takes a minute or two.
    """
    networks, chains = saved_networks()[BOTH], tests()["3 nines"]
    twins, places = stop_carry(*chains, 3), 10 ** torch.arange(DIGITS - 1, -1, -1)
    both = correct(networks, *chains) & correct(networks, *twins)
    name = lambda a, b: (a * places).sum(1) * 10**DIGITS + (b * places).sum(1)
    found = {"twins": [], "pairs": [], "pairs without them": []}
    for network, right in enumerate(both.double()):
        builder = torch.Generator().manual_seed(network)
        steps = (
            extra_sums(at, network, round(0.1 * BATCH), True, builder) for at in range(UPDATES)
        )
        seen = torch.cat([name(*sums) for sums in steps])
        met = torch.isin(name(*twins), seen) | torch.isin(name(*twins[::-1]), seen)
        found["twins"].append(int(met.sum()))
        found["pairs"].append(right.mean().item())
        found["pairs without them"].append(right[~met].mean().item())
    return found


# What we print and draw


def row(name: str, shares: Sequence[float]) -> str:
    return f"{name:>34}" + "".join(f"{100 * share:>7.1f}" for share in shares)


def summary(result: dict) -> str:
    lines = [f"{'Sums right, in %':>34}" + "".join(f"{f'net {n}':>7}" for n in range(1, SEEDS + 1))]
    for kind, scores in result["scores"].items():
        lines += ["", f"{NAMES[kind]}, {result['weights'][kind][0]:,} left"]
        lines += [row(name, shares) for name, shares in scores.items()]
    lines += ["", "a rule that gives up after one nine"]
    lines += [row(name, [share]) for name, share in result["rule"].items()]
    return "\n".join(lines)


def twin_summary(result: dict) -> str:
    lines = [f"{'':>34}" + "".join(f"{f'net {n}':>7}" for n in range(1, SEEDS + 1))]
    lines += [
        f"{name:>34}" + "".join(f"{answer:>7}" for answer in five)
        for name, five in result["example"].items()
    ]
    for kind, scores in (result["networks"] | result["rules"]).items():
        lines += ["", f"{NAMES.get(kind, kind)}: sums right, in %"]
        lines += [row(name, shares) for name, shares in scores.items()]
    return "\n".join(lines)


def digit_table(kind: str = "pruned 10%", *, fresh: bool = False) -> str:
    """How many of its 64 numbers does each digit have left?"""
    networks = saved_networks()[kind]
    counts = (networks["token"][:, :10] != 0).sum(-1).tolist()
    if fresh:  # --train supplied new weights, so the scores beside them must be new too.
        sums = tests()
        scores = {name: right(networks, *sums[name]) for name in ("random sums", "3 nines")}
    else:
        scores = core.saved("W51")["scores"][kind]
    lines = [f"{'':<17}{'numbers left for each digit':^30}{'sums right, in %':>24}"]
    lines += [
        f"{'':<17}"
        + "".join(f"{digit:>3}" for digit in range(10))
        + f"{'random':>12}{'3 nines':>12}"
    ]
    for place, numbers in enumerate(counts):
        cells = "".join(f"{count:>3}" for count in numbers)
        some, chains = (100 * scores[test][place] for test in ("random sums", "3 nines"))
        lines.append(f"{f'network {place + 1}':<17}{cells}{some:>12.1f}{chains:>12.1f}")
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """Each network's score on random sums, and on longer and longer chains. Lines are medians."""
    names = list(result["sums"])
    places = [0, *(1.6 + nines for nines in range(len(names) - 1))]
    figure, axis = plt.subplots(figsize=(7.6, 4.4), layout="constrained")
    for kind, color, shift, label, height in (
        ("dense", core.INK, -0.07, "all weights", 100),
        ("sparse 5%", core.ORANGE, 0.07, "5% of the weights", 45),
    ):
        scores = [[100 * share for share in result["scores"][kind][name]] for name in names]
        middle = [sorted(values)[len(values) // 2] for values in scores]
        axis.plot(places[1:], middle[1:], color=color, linewidth=2)
        axis.hlines(middle[0], -0.3, 0.3, color=color, linewidth=2)
        for place, values in zip(places, scores, strict=True):
            axis.scatter([place + shift] * len(values), values, s=24, color=color, zorder=3)
        axis.text(places[-1] + 0.25, height, label, color=color, va="center", fontweight="bold")
    rule = [100 * result["rule"][name] for name in names]
    axis.plot(places[1:], rule[1:], color=core.MUTED, linestyle="--", linewidth=1.5)
    axis.hlines(rule[0], -0.3, 0.3, color=core.MUTED, linestyle="--", linewidth=1.5)
    axis.text(places[-1] + 0.25, 1, "a rule that gives up\nafter one nine", color=core.MUTED,
              va="center")  # fmt: skip
    axis.set_xticks(places, ["random\nsums", *range(len(names) - 1)])
    axis.set_xlabel("Nines that the carry has to pass", color=core.MUTED, x=0.48)
    axis.set_xlim(-0.6, places[-1] + 2.1)
    axis.set_ylim(-4, 104)
    axis.set_ylabel("Sums right (%), one dot per network", color=core.MUTED)
    core.style(axis, grid="y")
    axis.tick_params(axis="x", colors=core.INK)
    return core.titled(figure, "99% of random sums, and then the carry has to travel")


# Check your functions


def check_sums(carry_chains: Callable[..., tuple[Tensor, Tensor]]) -> None:
    for nines in range(DIGITS):
        a, b = pair = tuple(carry_chains(400, nines, torch.Generator().manual_seed(nines)))
        assert all(isinstance(part, Tensor) and part.shape == (400, DIGITS) for part in pair), (
            "Return two tensors of shape [count, 5]."
        )
        digits = torch.cat(pair)
        assert digits.dtype == torch.long, "Return whole numbers, as `torch.randint` makes them."
        assert 0 <= digits.min() and digits.max() <= 9, "Every entry is one digit, from 0 to 9."
        chain = longest_chain(a, b)
        missing = (
            f"no carry passes through {nines} nines. Just to the right of the nines, a pair has to "
            "add up to 10 or more."
            if nines
            else "nothing carries. With `nines=0`, a pair still has to add up to 10 or more."
        )
        assert (chain >= nines).all(), (
            f"In {int((chain < nines).sum())} of your 400 sums, {missing}"
        )
        assert (chain == nines).all(), f"Some of your chains pass through more than {nines} nines."
        total, starts = a + b, set()
        for place in range(nines, DIGITS):  # where does a carry start that passes them all?
            chains = (total[:, place] > 9) & (total[:, place - nines : place] == 9).all(1)
            starts |= {place} if int(chains.sum()) > 20 else set()
        assert len(starts) == DIGITS - nines, "Let the long chain start at any place, by chance."
        assert len(torch.unique(torch.cat([a, b], dim=1), dim=0)) > 350, "Many sums are the same."
        first = torch.stack([a, b], dim=2)[(total > 9)]  # every pair that carries
        assert len(torch.unique(first, dim=0)) > 30, (
            "Start the chain with any two digits that carry, not always with the same ones."
        )
        again = carry_chains(400, nines, torch.Generator().manual_seed(nines))
        assert torch.equal(torch.cat(tuple(again)), digits), (
            "The same generator should give the same sums. Pass `generator` to every random draw."
        )
    many = 6 * CHAINS  # as many as the test below asks for
    a, _ = carry_chains(many, 3, torch.Generator().manual_seed(0))
    assert len(a) == many, f"If you're asked for {many:,} sums, you return only {len(a):,}."
    print("carry_chains passes all checks.")


def check_twins(stop_carry: Callable[..., tuple[Tensor, Tensor]]) -> None:
    for nines in (2, 3, 4):
        given = carry_chains(400, nines, torch.Generator().manual_seed(nines))
        a, b = (digits.clone() for digits in given)
        twins = stop_carry(a, b, nines)
        assert torch.equal(a, given[0]) and torch.equal(b, given[1]), (
            "Your function changed the sums that it got. Clone them first."
        )
        pair = isinstance(twins, (tuple, list, Tensor))
        assert pair and [new.shape for new in twins] == [a.shape, b.shape], (
            "Return the digits of both numbers, as `carry_chains` does."
        )
        assert all(isinstance(new, Tensor) and new.dtype == torch.long for new in twins), (
            "Return whole numbers, as `carry_chains` does."
        )
        left = int((longest_chain(*twins) >= nines).sum())
        assert not left, f"In {left} of your 400 twins, a carry still passes through {nines} nines."
        changed = (twins[0] != a) | (twins[1] != b)
        assert (changed.sum(1) == 1).all(), (
            "Change one pair in each sum, the one just to the right of the nines."
        )
        for new, old in zip(twins, given, strict=True):
            assert torch.equal(new, torch.where(changed, 9 - old, old)), (
                "In that pair, replace both digits by nine minus the digit."
            )
    print("stop_carry passes all checks.")


BROKEN = '''
def nines_at_the_end(count, nines, generator):
    a, b = (torch.randint(10, (count, 5), generator=generator) for _ in range(2))
    b[:, 5 - nines :] = 9 - a[:, 5 - nines :]
    return a, b
'''
BROKEN_RUN = 'compare(w51.tests(nines_at_the_end), "dense", "sparse 5%")'
STEPS = [
    core.Step(
        write=("carry_chains",),
        run="""
w51.check_sums(carry_chains)
networks, tests = w51.saved_networks(), w51.tests(carry_chains)


def compare(tests, *kinds):
    \"\"\"Which share of each test do five networks of a kind get right?\"\"\"
    for kind, color in zip([*kinds, "a rule that gives up"], ("black", "tab:orange", "tab:gray")):
        print(f"{kind}: sums right in %, one column per network")
        for name, (a, b) in tests.items():
            if kind in networks:
                right = w51.correct(networks[kind], a, b)  # all six digits have to match
            else:
                right = w51.rule(a, b)[None]
            shares = 100 * right.double().mean(dim=1)
            print(f"{name:>14}", *(f"{share:6.1f}" for share in shares))
            label = kind if name == "random sums" else None
            plt.scatter([name] * len(shares), shares, color=color, s=15, label=label)
    plt.ylabel("sums right, in %")
    plt.legend()
    plt.show()


compare(tests, "dense", "sparse 5%")
""",
    ),
    core.Step(
        write=("stop_carry",),
        run="""
w51.check_twins(stop_carry)
chains = tests["3 nines"]
twins = stop_carry(*chains, 3)


def pairs(kind):
    \"\"\"Score random sums, the chains, their twins, and pairs with both sums right.\"\"\"
    found = []
    for a, b in (tests["random sums"], chains, twins):
        if kind in networks:
            found.append(w51.correct(networks[kind], a, b))
        else:
            found.append(w51.rule(a, b, guess=1)[None])
    found.append(found[1] & found[2])
    print(kind)
    for name, right in zip(("random sums", "chains", "twins", "both right"), found):
        print(f"{name:>14}", *(f"{100 * share:6.1f}" for share in right.double().mean(dim=1)))


for a, b in ((24537, 55468), (24532, 55461)):
    said = w51.answers(networks["sparse 5%, more chains"], a, b)
    print(f"{a} + {b} = {a + b}. The networks with extra chains say", *said)
for kind in ("sparse 5%, more chains", "sparse 5%", "dense", "a rule that expects a carry"):
    pairs(kind)
""",
    ),
]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=experiment.__doc__, allow_abbrev=False)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--stuck", action="store_true", help="how many weights each digit has left")
    action.add_argument("--twins", action="store_true", help="the same sums without a carry")
    action.add_argument("--rescue", action="store_true", help="kinder ways to cut, GPU, 8 minutes")
    parser.add_argument(
        "--train", type=Path, metavar="FILE", help="train all networks afresh (.npz)"
    )
    parser.add_argument("--save", action="store_true", help="update the saved results and figure")
    options = parser.parse_args()
    if options.stuck and options.save:
        parser.error("--stuck prints a table and cannot be used with --save")

    def save(name: str, found: dict) -> None:
        text = json.dumps(core.readable(found), indent=1) + "\n"
        (core.HERE / "results" / f"{name}.json").write_text(text, encoding="utf-8")

    if options.train:  # train afresh, and score these networks in place of ours
        train_all(options.train)
        FILE = options.train
    if options.stuck:
        print(digit_table(fresh=options.train is not None))
    elif options.twins:
        print(twin_summary(twin_test()))
        if options.save:
            save("W51_twins", twin_test(NAMES) | {"met in training": met_before()})
    elif options.rescue:
        found = core.readable(rescue())
        for name, scores in found.items():
            print(
                name,
                *(row(test, five) for test, five in zip(("random sums", "3 nines"), scores)),
                sep="\n",
            )
        if options.save:
            save("W51_rescue", found)
    else:
        kinds = NAMES if options.save else ("dense", "sparse 5%")
        core.command("W51", partial(experiment, kinds), summary, draw, save=options.save)
