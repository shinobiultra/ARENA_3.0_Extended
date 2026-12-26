"""W49. Are visual errors a geometry problem?

Each world draws eight glyphs and their home positions, and groups the glyphs into four partner pairs. A small network
sees the image through a linear bottleneck and answers, for each glyph, "is it there?". We vary two things
independently: how often partners appear together in training (never, by chance, usually) and how wide the bottleneck
is. Every glyph appears in 30% of the training images in every condition.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace

import numpy as np
import torch

from research_track.blocks.B10.common import COLORS, arguments, paired_interval, save, use_mine

EXERCISES = ("bottleneck", "pair_presence", "added_evidence", "movement")

SIZE, PIXELS = 24, 24 * 24
OBJECTS, PAIRS = 8, 4
SHIFTS = 2  # a glyph sits 0 or 1 pixels down and right of its home
JITTERS = SHIFTS**2
MARGINAL = 0.3
# Probability that both partners of a pair are in one training image.
CONDITIONS = {"never": 0.0, "independent": MARGINAL**2, "usually": 0.2}
LABELS = {"never": "never together", "independent": "together by chance", "usually": "usually together"}
SHADES = {"never": COLORS["changed"], "independent": COLORS["main"], "usually": COLORS["extra"]}
WIDTHS = (2, 3, 4, 6, 8, 16)
NOISE, HIDDEN, BATCH, STEPS, LR = 0.5, 64, 128, 2000, 6e-3
WORLDS = 12
FADES = tuple(k / 10 for k in range(11))  # how much of the second glyph's ink is there


# ---- Your four functions ----------------------------------------------------------------------------------------------


def bottleneck(pictures: torch.Tensor, W1: torch.Tensor, b1: torch.Tensor, W2: torch.Tensor) -> torch.Tensor:
    """Run a whole stack of small networks from the pixels to the bottleneck, each on its own pictures.

    pictures: (networks, images, pixels). W1: (networks, pixels, hidden). b1: (networks, 1, hidden).
    W2: (networks, hidden, width).
    Returns (networks, images, width). For one picture of one network that is relu(picture @ W1 + b1) @ W2, with no
    ReLU on the bottleneck itself. The study trains 216 networks at once, so avoid a loop, and gradients have to flow.
    """
    return torch.bmm(torch.relu(torch.baddbmm(b1, pictures, W1)), W2)


def pair_presence(u: torch.Tensor, marginal: float, both: torch.Tensor | float) -> torch.Tensor:
    """Sample which objects are in each image, with partners co-occurring at a chosen rate.

    u: uniform draws in [0, 1) of shape (..., pairs), one per pair and image. Do not draw more random numbers.
    marginal: each object is present with this probability, whatever `both` is (0 <= marginal <= 0.5).
    both: probability that the two objects of a pair are present together, 0 <= both <= marginal. A float, or a tensor
        that broadcasts against u (one level per network).
    Returns a tensor of 0.0 / 1.0 with u's dtype and device, shape (..., 2 * pairs), ordered first and second object
    of pair 0, then of pair 1, and so on. both = 0 means partners are never together.
    """
    both = torch.as_tensor(both, device=u.device, dtype=u.dtype)
    first = u < marginal
    second = (u < both) | ((u >= marginal) & (u < 2 * marginal - both))
    return torch.stack([first, second], dim=-1).flatten(-2).to(u.dtype)


def added_evidence(logit_fn, base: torch.Tensor, partner: torch.Tensor, control: torch.Tensor) -> torch.Tensor:
    """Measure how much more the partner's pixels move one logit than a control glyph's pixels do.

    Add each glyph's pixels to the target's picture, one glyph at a time, without clipping.
    base, partner, control: (networks, images, pixels). `base` are images holding the target object; `partner` and
        `control` are noise-free stamps of one other glyph each, matched image by image.
    logit_fn: maps (networks, images, pixels) to the target's logit, (networks, images). Every picture has its own
        target, so each call must hold all pictures, once and in order.
    Returns (networks,), the mean over images. Negative means that seeing the partner lowers the target's logit more
    than seeing the control glyph does. A detector that ignores both glyphs gives 0.
    """
    before = logit_fn(base)
    return ((logit_fn(base + partner) - before) - (logit_fn(base + control) - before)).mean(-1)


def movement(empty: torch.Tensor, first: torch.Tensor, second: torch.Tensor, both: torch.Tensor) -> torch.Tensor:
    """How far do two glyphs together move the bottleneck, in units of what one of them does alone?

    Each argument is an average bottleneck state, (networks, width): for pictures with no glyph, with only the first
    glyph, with only the second, and with both. Measure every movement from `empty`. Return (networks,): the length of
    the movement for both, divided by the mean length of that network's two single movements.

    Two equally long movements at right angles give 1.41, two that cancel give 0, and two that add up give 2.
    """
    alone = ((first - empty).norm(dim=-1) + (second - empty).norm(dim=-1)) / 2
    return (both - empty).norm(dim=-1) / alone


# ---- Worlds and images ------------------------------------------------------------------------------------------------


def make_worlds(seeds: range) -> torch.Tensor:
    """Noise-free stamps (worlds, objects, jitters, pixels): a 5x5 glyph at a home cell, shifted a little."""
    stamps = np.zeros((len(seeds), OBJECTS, JITTERS, SIZE, SIZE), np.float32)
    for w, seed in enumerate(seeds):
        rng = np.random.default_rng(seed)
        glyphs: list[np.ndarray] = []
        while len(glyphs) < OBJECTS:
            glyph = np.zeros(25, np.float32)
            glyph[rng.choice(25, 11, replace=False)] = 1
            if all((glyph != other).sum() >= 10 for other in glyphs):
                glyphs.append(glyph)
        # Eight of the nine cells of a 3x3 grid, so glyphs never overlap.
        for k, cell in enumerate(rng.permutation(9)[:OBJECTS]):
            row, col = divmod(int(cell), 3)
            for j in range(JITTERS):
                dy, dx = divmod(j, SHIFTS)
                top, left = 8 * row + dy, 8 * col + dx
                stamps[w, k, j, top : top + 5, left : left + 5] = glyphs[k].reshape(5, 5)
    return torch.from_numpy(stamps.reshape(len(seeds), OBJECTS, JITTERS, PIXELS))


def render(stamps: torch.Tensor, presence: torch.Tensor, gen: torch.Generator, noise: float = NOISE) -> torch.Tensor:
    """Images (worlds, images, pixels) showing `presence` (worlds, images, objects), with fresh jitter and noise."""
    jitter = torch.randint(JITTERS, presence.shape, device=presence.device, generator=gen)
    chosen = (torch.nn.functional.one_hot(jitter, JITTERS) * presence[..., None]).flatten(-2)
    images = torch.bmm(chosen, stamps.flatten(1, 2))
    return images + noise * torch.randn(images.shape, device=images.device, generator=gen)


# ---- Many small networks at once --------------------------------------------------------------------------------------


@dataclass
class Nets:
    """A stack of networks, one per (world, condition, width): pixels -> ReLU -> linear bottleneck -> linear logits."""

    enc: torch.Tensor  # (n, pixels, hidden)
    enc_b: torch.Tensor
    neck: torch.Tensor  # (n, hidden, widest)
    read: torch.Tensor  # (n, widest, objects)
    read_b: torch.Tensor
    mask: torch.Tensor  # (n, 1, widest): ones for the dimensions this network has

    def params(self) -> list[torch.Tensor]:
        return [self.enc, self.enc_b, self.neck, self.read, self.read_b]

    def state(self, x: torch.Tensor) -> torch.Tensor:
        """Bottleneck state (n, images, widest)."""
        return bottleneck(x, self.enc, self.enc_b, self.neck) * self.mask

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return torch.baddbmm(self.read_b, self.state(x), self.read)


def new_nets(worlds: int, device: str) -> Nets:
    """Networks in the order condition, width, world. A world starts from the same weights in every condition."""
    gen = torch.Generator().manual_seed(0)
    widest = max(WIDTHS)
    copies = len(CONDITIONS)

    def init(rows: int, cols: int) -> torch.Tensor:
        weights = torch.randn(len(WIDTHS) * worlds, rows, cols, generator=gen) / rows**0.5
        return weights.repeat(copies, 1, 1).to(device)

    n = copies * len(WIDTHS) * worlds
    widths = torch.tensor(WIDTHS).repeat_interleave(worlds).repeat(copies)
    mask = (torch.arange(widest) < widths[:, None]).float()[:, None].to(device)
    zeros = lambda cols: torch.zeros(n, 1, cols, device=device)
    return Nets(
        init(PIXELS, HIDDEN), zeros(HIDDEN), init(HIDDEN, widest), init(widest, OBJECTS), zeros(OBJECTS), mask
    )


def train(stamps: torch.Tensor, both: torch.Tensor, nets: Nets, steps: int) -> None:
    """Every network gets `steps` batches from its own world and co-occurrence level.

    `both` is (networks,). Conditions and widths of one world share the random draws.
    """
    worlds, device = len(stamps), stamps.device
    repeats = len(both) // worlds
    gen = torch.Generator(device).manual_seed(1)
    for p in nets.params():
        p.requires_grad_(True)
    optimiser = torch.optim.Adam(nets.params(), lr=LR, fused=device.type == "cuda")
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, steps)
    for _ in range(steps):
        u = torch.rand(worlds, BATCH, PAIRS, device=device, generator=gen).repeat(repeats, 1, 1)
        presence = pair_presence(u, MARGINAL, both[:, None, None])
        jitter = torch.randint(JITTERS, (worlds, BATCH, OBJECTS), device=device, generator=gen)
        noise = torch.randn(worlds, BATCH, PIXELS, device=device, generator=gen)
        chosen = torch.nn.functional.one_hot(jitter, JITTERS).repeat(repeats, 1, 1, 1) * presence[..., None]
        images = torch.bmm(chosen.flatten(-2), stamps.flatten(1, 2).repeat(repeats, 1, 1))
        logits = nets(images + NOISE * noise.repeat(repeats, 1, 1))
        # Summing per-network means keeps the networks independent of each other.
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, presence, reduction="none")
        optimiser.zero_grad(set_to_none=True)
        loss.mean((1, 2)).sum().backward()
        optimiser.step()
        schedule.step()
    for p in nets.params():
        p.requires_grad_(False)


def retrain(stamps: torch.Tensor, nets: Nets, steps: int, parts: tuple[str, ...]) -> Nets:
    """Copy the networks and retrain only the weights named in `parts`, on pictures where partners meet by chance."""
    worlds, device = len(stamps), stamps.device
    repeats = len(nets.enc) // worlds
    gen = torch.Generator(device).manual_seed(2)
    free = {name: getattr(nets, name).clone().requires_grad_(True) for name in parts}
    copy = replace(nets, **free)
    optimiser = torch.optim.Adam(free.values(), lr=3e-2)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, steps)
    for _ in range(steps):
        u = torch.rand(worlds, BATCH, PAIRS, device=device, generator=gen)
        presence = pair_presence(u, MARGINAL, MARGINAL**2)
        logits = copy(render(stamps, presence, gen).repeat(repeats, 1, 1))
        target = presence.repeat(repeats, 1, 1)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
        optimiser.zero_grad(set_to_none=True)
        loss.mean((1, 2)).sum().backward()
        optimiser.step()
        schedule.step()
    return replace(nets, **{name: weights.detach() for name, weights in free.items()})


# ---- Tests of the trained networks ------------------------------------------------------------------------------------

PARTNERS = [(a, a ^ 1) for a in range(0, OBJECTS, 2)]
STRANGERS = [(a, b) for a in range(OBJECTS) for b in range(a + 1, OBJECTS) if (a, b) not in PARTNERS]


def pair_logits(stamps, nets, pairs, per_pair: int, seed: int) -> torch.Tensor:
    """Logits (networks, images, 2) of the two objects on images that hold exactly those two."""
    worlds, device = len(stamps), stamps.device
    gen = torch.Generator(device).manual_seed(seed)
    index = torch.tensor(pairs, device=device).repeat_interleave(per_pair, 0)
    presence = torch.zeros(len(index), OBJECTS, device=device).scatter_(1, index, 1.0)
    images = render(stamps, presence.expand(worlds, -1, -1), gen)
    logits = nets(images.repeat(len(nets.enc) // worlds, 1, 1))
    return logits.gather(2, index.expand(len(logits), -1, -1))


def accuracy_on(stamps, nets, both: torch.Tensor | float, images: int, seed: int) -> torch.Tensor:
    """Per-object accuracy of each network on fresh images; `both` is one value or (networks,)."""
    worlds, device = len(stamps), stamps.device
    repeats = len(nets.enc) // worlds
    gen = torch.Generator(device).manual_seed(seed)
    u = torch.rand(worlds, images, PAIRS, device=device, generator=gen).repeat(repeats, 1, 1)
    both = torch.as_tensor(both, device=device, dtype=u.dtype).reshape(-1, 1, 1)
    presence = pair_presence(u, MARGINAL, both).expand(len(nets.enc), -1, -1)
    batches = []
    # Render one copy of the worlds at a time: the same jitter and noise seed for every condition and width.
    for c in range(repeats):
        rows = slice(c * worlds, (c + 1) * worlds)
        batches.append(render(stamps, presence[rows], torch.Generator(device).manual_seed(seed + 1)))
    logits = nets(torch.cat(batches))
    return ((logits > 0) == presence.bool()).float().mean((1, 2))


def single_accuracy(stamps, nets, per_object: int, seed: int) -> torch.Tensor:
    """Fraction of one-object images with the whole answer right (that object yes, the other seven no)."""
    worlds, device = len(stamps), stamps.device
    presence = torch.eye(OBJECTS, device=device).repeat_interleave(per_object, 0)
    x = render(stamps, presence.expand(worlds, -1, -1), torch.Generator(device).manual_seed(seed))
    logits = nets(x.repeat(len(nets.enc) // worlds, 1, 1))
    return ((logits > 0) == presence.bool()).all(-1).float().mean(-1)


def partner_evidence(stamps, nets, per_case: int, seed: int) -> torch.Tensor:
    """`added_evidence` averaged over every target and every non-partner control, on images that hold the target."""
    worlds, device = len(stamps), stamps.device
    gen = torch.Generator(device).manual_seed(seed)
    repeats = len(nets.enc) // worlds
    cases = [(a, a ^ 1, c) for a in range(OBJECTS) for c in range(OBJECTS) if c not in (a, a ^ 1)]
    a, b, c = torch.tensor(cases, device=device).repeat_interleave(per_case, 0).T
    one_hot = lambda k: torch.nn.functional.one_hot(k, OBJECTS).float().expand(worlds, -1, -1)
    base = render(stamps, one_hot(a), gen).repeat(repeats, 1, 1)
    stamp_b = render(stamps, one_hot(b), gen, noise=0).repeat(repeats, 1, 1)
    stamp_c = render(stamps, one_hot(c), gen, noise=0).repeat(repeats, 1, 1)
    target = a.expand(len(nets.enc), -1)[..., None]
    return added_evidence(lambda x: nets(x).gather(2, target)[..., 0], base, stamp_b, stamp_c)


def fading_in(stamps, nets, per_case: int, seed: int) -> torch.Tensor:
    """The "A is there" logit on pictures of A while a second glyph fades in, (networks, 2, len(FADES), 3).

    First the second glyph is A's partner, then a stranger. The last axis holds the mean over pictures, then the 10th
    and the 90th percentile. A runs through all eight glyphs.
    """
    worlds, device = len(stamps), stamps.device
    gen = torch.Generator(device).manual_seed(seed)
    repeats, tails = len(nets.enc) // worlds, torch.tensor([0.1, 0.9], device=device)
    a = torch.arange(OBJECTS, device=device).repeat_interleave(per_case)
    one_hot = lambda k: torch.nn.functional.one_hot(k, OBJECTS).float().expand(worlds, -1, -1)
    base = render(stamps, one_hot(a), gen)
    target = a.expand(len(nets.enc), -1)[..., None]
    curves = []
    for second in (a ^ 1, (a + 2) % OBJECTS):
        stamp = render(stamps, one_hot(second), gen, noise=0)
        logits = [nets((base + ink * stamp).repeat(repeats, 1, 1)).gather(2, target)[..., 0] for ink in FADES]
        curves.append(torch.stack([torch.stack([x.mean(1), *x.quantile(tails, 1)], 1) for x in logits], 1))
    return torch.stack(curves, 1)


def partner_cosine(stamps, nets, images: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Cosine in the bottleneck between the directions two objects write: (partners, strangers), each (networks,)."""
    worlds, device = len(stamps), stamps.device
    gen = torch.Generator(device).manual_seed(seed)
    presence = torch.cat([torch.zeros(1, OBJECTS, device=device), torch.eye(OBJECTS, device=device)])
    presence = presence.repeat_interleave(images, 0).expand(worlds, -1, -1)
    state = nets.state(render(stamps, presence, gen).repeat(len(nets.enc) // worlds, 1, 1))
    means = state.reshape(len(state), OBJECTS + 1, images, -1).mean(2)
    directions = torch.nn.functional.normalize(means[:, 1:] - means[:, :1], dim=-1)
    cosines = directions @ directions.mT
    pick = lambda pairs: torch.stack([cosines[:, i, j] for i, j in pairs], 1).mean(1)
    return pick(PARTNERS), pick(STRANGERS)


def mean_states(stamps, nets, shown: torch.Tensor, images: int, seed: int) -> torch.Tensor:
    """Average bottleneck state (networks, scenes, widest) for each scene in `shown` (scenes, objects)."""
    worlds = len(stamps)
    gen = torch.Generator(stamps.device).manual_seed(seed)
    presence = shown.repeat_interleave(images, 0).expand(worlds, -1, -1)
    state = nets.state(render(stamps, presence, gen).repeat(len(nets.enc) // worlds, 1, 1))
    return state.reshape(len(state), len(shown), images, -1).mean(2)


def pair_shift(stamps, nets, pairs, images: int, seed: int, add: bool = False) -> torch.Tensor:
    """`movement` averaged over the given pairs of glyphs, (networks,)."""
    one = torch.eye(OBJECTS, device=stamps.device)
    both = torch.stack([one[a] + one[b] for a, b in pairs])
    empty, *means = mean_states(stamps, nets, torch.cat([0 * one[:1], one, both]), images, seed).unbind(1)
    alone, together = means[:OBJECTS], means[OBJECTS:]
    if add:  # where "both" would be if the two single movements simply added up
        together = [alone[a] + alone[b] - empty for a, b in pairs]
    return torch.stack([movement(empty, alone[a], alone[b], ab) for (a, b), ab in zip(pairs, together, strict=True)]).mean(0)


def which_pair(stamps, nets, images: int, seed: int) -> torch.Tensor:
    """Can a nearest-centroid rule on the bottleneck still tell which partners are shown? Chance is 1 in 4."""
    one = torch.eye(OBJECTS, device=stamps.device)
    both = torch.stack([one[a] + one[b] for a, b in PARTNERS])
    centroids = mean_states(stamps, nets, both, images, seed)
    presence = both.repeat_interleave(images, 0).expand(len(stamps), -1, -1)
    fresh = render(stamps, presence, torch.Generator(stamps.device).manual_seed(seed + 1))
    state = nets.state(fresh.repeat(len(nets.enc) // len(stamps), 1, 1))
    truth = torch.arange(PAIRS, device=stamps.device).repeat_interleave(images)
    return (torch.cdist(state, centroids).argmin(-1) == truth).float().mean(-1)


def input_gradient(stamps, nets, images: int, seed: int) -> torch.Tensor:
    """Average gradient of A's logit with respect to the pixels, on pictures of A and B alone. (networks, pixels)"""
    worlds, device = len(stamps), stamps.device
    presence = torch.zeros(worlds, images, OBJECTS, device=device)
    presence[..., :2] = 1
    x = render(stamps, presence, torch.Generator(device).manual_seed(seed)).repeat(len(nets.enc) // worlds, 1, 1)
    x.requires_grad_(True)
    (grad,) = torch.autograd.grad(nets(x)[..., 0].sum(), x)
    return grad.mean(1)


def pixel_weights(stamps, nets, shown: list[int], images: int, seed: int) -> torch.Tensor:
    """What one pixel of A and one pixel of B count for "A is there", on pictures of exactly these glyphs. (networks, 2)"""
    worlds, device = len(stamps), stamps.device
    gen = torch.Generator(device).manual_seed(seed)
    # Every picture has its own shifts, so look at A and B where they were drawn (or would have been).
    shift = torch.randint(JITTERS, (worlds, images, OBJECTS), device=device, generator=gen)
    world, thing = torch.arange(worlds, device=device)[:, None, None], torch.arange(OBJECTS, device=device)
    glyphs = stamps[world, thing, shift]  # (worlds, images, objects, pixels)
    x = glyphs[:, :, shown].sum(2)
    x = x + NOISE * torch.randn(x.shape, device=device, generator=gen)
    copies = len(nets.enc) // worlds
    x = x.repeat(copies, 1, 1).requires_grad_(True)
    (grad,) = torch.autograd.grad(nets(x)[..., 0].sum(), x)
    ab = glyphs[:, :, :2].repeat(copies, 1, 1, 1)
    return ((ab * grad[:, :, None]).sum(-1) / ab.sum(-1)).mean(1)


def template_rule(stamps, pairs, per_pair: int, seed: int) -> torch.Tensor:
    """The pixel rival: no training, one matched filter per object. Returns logits (worlds, images, 2).

    It is the likelihood ratio for "this glyph is there, at one of the shifts" against "it is not", with the prior
    log-odds of the 30% marginal, so the threshold is zero like the networks'.
    """
    device = stamps.device
    gen = torch.Generator(device).manual_seed(seed)
    index = torch.tensor(pairs, device=device).repeat_interleave(per_pair, 0)
    presence = torch.zeros(len(index), OBJECTS, device=device).scatter_(1, index, 1.0)
    x = render(stamps, presence.expand(len(stamps), -1, -1), gen)
    flat = stamps.flatten(1, 2)
    match = (torch.bmm(x, flat.mT) - 0.5 * (flat**2).sum(-1)[:, None]) / NOISE**2
    scores = match.unflatten(-1, (OBJECTS, JITTERS)).logsumexp(-1) - np.log(JITTERS)
    scores = scores + np.log(MARGINAL / (1 - MARGINAL))
    return scores.gather(2, index.expand(len(stamps), -1, -1))


# ---- The study ---------------------------------------------------------------------------------------------------------


def study(worlds: int = WORLDS, steps: int = STEPS, first_seed: int = 0, device: str | None = None) -> dict:
    """Train every (condition, width, world) network and measure it. Arrays come back as (conditions, widths, worlds)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    stamps = make_worlds(range(first_seed, first_seed + worlds)).to(device)
    nets = new_nets(worlds, device)
    both = torch.tensor(list(CONDITIONS.values()), device=device).repeat_interleave(len(WIDTHS) * worlds)
    train(stamps, both, nets, steps)
    refit = retrain(stamps, nets, steps // 3, ("read", "read_b"))
    remapped = retrain(stamps, nets, steps // 3, ("neck",))

    shape = (len(CONDITIONS), len(WIDTHS), worlds)
    grid = lambda t: t.reshape(*shape, *t.shape[1:]).cpu()
    with torch.no_grad():
        results = {
            "partner": grid(pair_logits(stamps, nets, PARTNERS, 512, 10)),
            "stranger": grid(pair_logits(stamps, nets, STRANGERS, 96, 11)),
            "partner_refit": grid(pair_logits(stamps, refit, PARTNERS, 512, 10)),
            "stranger_refit": grid(pair_logits(stamps, refit, STRANGERS, 96, 11)),
            "partner_remap": grid(pair_logits(stamps, remapped, PARTNERS, 512, 10)),
            "clean_own": grid(accuracy_on(stamps, nets, both, 1000, 12)),
            "clean_shared": grid(accuracy_on(stamps, nets, 0.0, 1000, 14)),
            "single": grid(single_accuracy(stamps, nets, 200, 16)),
            "evidence": grid(partner_evidence(stamps, nets, 24, 17)),
        }
        cos_partner, cos_stranger = partner_cosine(stamps, nets, 200, 18)
        results["cos_partner"], results["cos_stranger"] = grid(cos_partner), grid(cos_stranger)
        results["shift_partner"] = grid(pair_shift(stamps, nets, PARTNERS, 200, 20))
        results["shift_added"] = grid(pair_shift(stamps, nets, PARTNERS, 200, 20, add=True))
        results["shift_stranger"] = grid(pair_shift(stamps, nets, STRANGERS, 50, 21))
        results["which_pair"] = grid(which_pair(stamps, nets, 200, 22))
        results["clean_refit"] = grid(accuracy_on(stamps, refit, MARGINAL**2, 1000, 24))
        results["pixel_partner"] = template_rule(stamps, PARTNERS, 512, 10).cpu()
        none, a, b = torch.zeros(3, OBJECTS, device=device)
        a[0] = b[1] = 1
        results["arrows"] = grid(mean_states(stamps, nets, torch.stack([none, a, b, a + b]), 200, 25))
        results["fade"] = grid(fading_in(stamps, nets, 64, 26))
        results["fade_refit"] = grid(fading_in(stamps, refit, 64, 26))
    results["gradient"] = grid(input_gradient(stamps, nets, 512, 19))
    for name, shown in (("empty", []), ("b", [1]), ("both", [0, 1])):
        weights = grid(pixel_weights(stamps, nets, shown, 400, 27))
        results["a_pixel_" + name], results["b_pixel_" + name] = weights.unbind(-1)
    results["stamps"] = stamps.cpu()
    return results


def interaction(partner: torch.Tensor, control: torch.Tensor, partner_ref: torch.Tensor, control_ref: torch.Tensor):
    """Difference of differences in the rate of missing at least one of two objects.

    Each argument holds logits (worlds, images, 2) of the two objects that are both in the image: partner pairs and
    control pairs for one training condition, then the same for the reference condition. Returns (worlds,).
    """

    def missed(logits: torch.Tensor) -> torch.Tensor:
        return (~(logits > 0).all(-1)).float().mean(-1)

    return (missed(partner) - missed(control)) - (missed(partner_ref) - missed(control_ref))


def summary(results: dict) -> dict[str, np.ndarray]:
    """Per-world numbers, each (conditions, widths, worlds)."""
    missed = lambda t: (~(t > 0).all(-1)).float().mean(-1).numpy()
    out = {
        key: results[key].numpy()
        for key in (
            "clean_own", "clean_shared", "clean_refit", "single", "evidence", "cos_partner", "cos_stranger",
            "shift_partner", "shift_stranger", "which_pair", "b_pixel_empty", "b_pixel_both", "a_pixel_both",
            "shift_added", "b_pixel_b",
        )
    }
    for name in ("partner", "stranger", "partner_refit", "stranger_refit", "partner_remap"):
        out[name] = missed(results[name])
    reference = list(CONDITIONS).index("independent")
    for suffix in ("", "_refit"):
        out["interaction" + suffix] = np.stack(
            [
                np.stack(
                    [
                        interaction(
                            results["partner" + suffix][c, m],
                            results["stranger" + suffix][c, m],
                            results["partner" + suffix][reference, m],
                            results["stranger" + suffix][reference, m],
                        ).numpy()
                        for m in range(len(WIDTHS))
                    ]
                )
                for c in range(len(CONDITIONS))
            ]
        )
    out["pixel"] = missed(results["pixel_partner"])
    return out


def cell(values: np.ndarray, scale: float = 100) -> str:
    mean, low, high = paired_interval(values * scale)
    digits = 1 if scale == 100 else 2
    return f"{mean:6.{digits}f} [{low:6.{digits}f},{high:6.{digits}f}]"


def report(table: dict[str, np.ndarray], details: bool) -> None:
    never = list(CONDITIONS).index("never")
    columns = (
        ("strangers move it", "shift_stranger", 1), ("partners move it", "shift_partner", 1),
        ("partners, if added up", "shift_added", 1),
        ("strangers missed", "stranger", 100), ("partners missed", "partner", 100),
        ("last layer retrained", "partner_refit", 100), ("map retrained", "partner_remap", 100),
    )
    print("Networks whose partners were never together, pictures with two glyphs")
    print("Movement of the bottleneck (1 = one glyph alone), then % of pictures with one or both glyphs missed.")
    print("The last two columns are for partners again: only the last layer, or only the map into the bottleneck, retrained")
    print("  width " + "".join(f"{name:>22}" for name, *_ in columns))
    for m, width in enumerate(WIDTHS):
        cells = (f"{scale * table[key][never, m].mean():22.{0 if scale == 100 else 2}f}" for _, key, scale in columns)
        print(f"  {width:5d} " + "".join(cells))
    if not details:
        print("\nEvery measurement, all three kinds of training and the intervals: add --details")
        return
    rows = (
        ("clean accuracy, own training mix (%)", "clean_own", 100),
        ("clean accuracy, images with no partners together (%)", "clean_shared", 100),
        ("one object, whole answer right (%)", "single", 100),
        ("partners together, one or both missed (%)", "partner", 100),
        ("two strangers together, one or both missed (%)", "stranger", 100),
        ("interaction vs 'by chance' (points)", "interaction", 100),
        ("same, after refitting only the readout (points)", "interaction_refit", 100),
        ("partners missed after refitting the readout (%)", "partner_refit", 100),
        ("partners missed after refitting only the map into the bottleneck (%)", "partner_remap", 100),
        ("clean accuracy after refitting, partners meet by chance (%)", "clean_refit", 100),
        ("which partner pair is shown, nearest centroid in the bottleneck (%, chance 25)", "which_pair", 100),
        ("how far two partners move the bottleneck (1 = one glyph alone)", "shift_partner", 1),
        ("how far two strangers move it", "shift_stranger", 1),
        ("partner pixels' effect on the logit, minus a stranger's", "evidence", 1),
        ("what one pixel of B counts for A, on an empty picture", "b_pixel_empty", 1),
        ("what one pixel of B counts for A, with B there", "b_pixel_b", 1),
        ("what one pixel of B counts for A, with A and B there", "b_pixel_both", 1),
        ("what one pixel of A counts for A, with A and B there", "a_pixel_both", 1),
        ("cosine of partners' directions in the bottleneck", "cos_partner", 1),
        ("cosine of strangers' directions", "cos_stranger", 1),
    )
    for title, key, scale in rows:
        print(f"\n{title}: mean over worlds [95% bootstrap]")
        print("  width " + "".join(f"{LABELS[c]:>24}" for c in CONDITIONS))
        for m, width in enumerate(WIDTHS):
            values = "".join(f"{cell(table[key][c, m], scale):>24}" for c in range(len(CONDITIONS)))
            print(f"  {width:5d} {values}")
    print(f"\npixel template rule, partners missed (%): {cell(table['pixel'])}")


# ---- Figures -------------------------------------------------------------------------------------------------------------


def look_figure(stamps: torch.Tensor) -> None:
    """The eight glyphs of one world in their pairs, then four of its training pictures with partners never together."""
    import matplotlib.pyplot as plt

    gen = torch.Generator().manual_seed(1)
    presence = pair_presence(torch.rand(1, 64, PAIRS, generator=gen), MARGINAL, 0.0)
    busy = presence[0].sum(-1).sub(2.5).abs().argsort(stable=True)[:4].tolist()  # two or three glyphs, easier to discuss
    images = render(stamps, presence, gen)[0]
    fig = plt.figure(figsize=(10.5, 4.6), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=(1, 1.9))
    for k, ax in enumerate(top.subplots(1, OBJECTS).flat):
        ax.imshow(stamps[0, k, 0].reshape(SIZE, SIZE), cmap="Greys", vmin=0, vmax=1)
        ax.set_title("ABCDEFGH"[k], fontsize=11, color=f"C{k // 2}", weight="bold")
        ax.set(xticks=[], yticks=[])
    top.suptitle("Eight glyphs, each at home in its own place. Partners share a colour.", fontsize=11)
    for n, (i, ax) in enumerate(zip(busy, bottom.subplots(1, 4).flat, strict=True), 1):
        ax.imshow(images[i].reshape(SIZE, SIZE), cmap="Greys", vmin=-1, vmax=2)
        ax.set_title(f"training picture {n}", fontsize=10)
        ax.set(xticks=[], yticks=[])
    save(fig, "w49_look")
    held = ["".join("ABCDEFGH"[k] for k in presence[0, i].nonzero().flatten().tolist()) for i in busy]
    print("\nTraining pictures 1 to 4 hold", ", ".join(held))


def ghost_figure(results: dict) -> None:
    """The average input gradient of one detector, one row per training condition and one column per width.

    Width 2 is left out: there the detector barely finds A, so its picture in units of A's own weight is all noise.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    stamps = results["stamps"][0]  # world 0, object 0 and its partner 1: fixed in advance
    shapes = stamps.amax(1).reshape(OBJECTS, SIZE, SIZE)
    home = stamps[:, 0]  # the unshifted glyph
    fig, axes = plt.subplots(len(CONDITIONS) + 1, len(WIDTHS) - 1, figsize=(9.5, 8.4), layout="constrained")
    for ax in axes[0]:
        ax.axis("off")
    scene = home[[0, 1]].sum(0).reshape(SIZE, SIZE)
    noisy = home.sum(0) + NOISE * torch.randn(PIXELS, generator=torch.Generator().manual_seed(0))
    for ax, image, title in (
        (axes[0, 1], home.sum(0).reshape(SIZE, SIZE), "this world's 8 glyphs"),
        (axes[0, 2], scene, "A with its partner B"),
        (axes[0, 3], noisy.reshape(SIZE, SIZE), "all 8, as the net sees them"),
    ):
        ax.imshow(image, cmap="gray_r")
        ax.set_title(title, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.axis("on")

    def boxes(ax):
        for k, name, style in ((0, "A", "-"), (1, "B", "--")):
            rows, cols = torch.nonzero(shapes[k], as_tuple=True)
            top, left = rows.min().item(), cols.min().item()
            side = rows.max().item() - top + 1
            ax.add_patch(Rectangle((left - 0.5, top - 0.5), side, side, fill=False, lw=1, ls=style, color="black"))
            ax.text(left - 0.5, top - 1, name, fontsize=8, va="bottom")

    boxes(axes[0, 1])
    for c, condition in enumerate(CONDITIONS):
        for column, width in enumerate(WIDTHS[1:]):
            ax, m = axes[c + 1, column], column + 1
            grad = results["gradient"][c, m, 0]
            # In units of the detector's own average weight on the pixels of A, wherever each picture drew them.
            unit = results["a_pixel_both"][c, m, 0]
            image = ax.imshow((grad / unit).reshape(SIZE, SIZE), cmap="RdBu_r", vmin=-1, vmax=1)
            boxes(ax)
            ax.set_xticks([])
            ax.set_yticks([])
            partner = results["b_pixel_both"][c, m, 0] / unit
            ax.set_xlabel(f"weight on B: {partner:+.2f}", fontsize=8.5)
            if c == 0:
                ax.set_title(f"bottleneck {width}", fontsize=10)
        axes[c + 1, 0].set_ylabel(LABELS[condition], fontsize=10, color=SHADES[condition])
    fig.colorbar(image, ax=axes[1:], shrink=0.7, label="weight on a pixel (1 = the average weight on A's own pixels)")
    fig.suptitle(
        'Does the detector for A look for its partner B?\nWhat each pixel does to "A is there" when both are in the picture (one world)',
        fontsize=12,
    )
    save(fig, "w49_ghost")


def curve(ax, values: np.ndarray, **style) -> None:
    """values is (widths, worlds); draw the mean with its bootstrap interval."""
    stats = np.array([paired_interval(row) for row in values])
    x = np.arange(len(WIDTHS))
    ax.errorbar(x, stats[:, 0], [stats[:, 0] - stats[:, 1], stats[:, 2] - stats[:, 0]], capsize=2, marker="o", **style)
    ax.set_xticks(x, WIDTHS)
    ax.set_xlabel("bottleneck width")
    ax.axhline(0, color="0.8", lw=0.8, zorder=0)


def tug_figure(results: dict) -> None:
    """Networks whose partners never met. Top: A, B and both as arrows in the bottleneck. Bottom: B fades in next to A."""
    import matplotlib.pyplot as plt

    widths, never = (4, 6, 8, 16), list(CONDITIONS).index("never")
    colours = {"A": COLORS["main"], "B": COLORS["changed"], "both": "black"}
    fig, axes = plt.subplots(2, len(widths), figsize=(12, 6.4), sharex="row", sharey="row", layout="constrained")
    for top, bottom, width in zip(*axes, widths, strict=True):
        m = WIDTHS.index(width)
        arrows = results["arrows"][never, m]  # (worlds, 4, widest)
        a, b, both = (arrows[:, 1:] - arrows[:, :1]).unbind(1)
        a, b = torch.where((a.norm(dim=-1) < b.norm(dim=-1))[:, None], torch.stack([a, b]), torch.stack([b, a]))  # B longer
        unit = (a.norm(dim=-1) + b.norm(dim=-1))[:, None] / 2
        # The plane that holds both arrows, turned so that A points right.
        right = torch.nn.functional.normalize(a, dim=-1)
        up = torch.nn.functional.normalize(b - (b * right).sum(-1, keepdim=True) * right, dim=-1)
        for name, arrow in (("A", a), ("B", b), ("both", both)):
            flat = torch.stack([(arrow * right).sum(-1), (arrow * up).sum(-1)], 1) / unit
            for x, y in flat.tolist():
                top.plot([0, x], [0, y], color=colours[name], lw=0.8, alpha=0.25)
            x, y = flat.mean(0).tolist()
            top.annotate("", (x, y), (0, 0), arrowprops={"arrowstyle": "-|>", "color": colours[name], "lw": 2.4})
            top.text(1.14 * x + 0.04, 1.14 * y + 0.06, name, color=colours[name], weight="bold", ha="center")
        top.set(aspect="equal", xlim=(-1.75, 1.45), ylim=(-0.4, 1.4), xticks=[], yticks=[])
        top.set_title(f"bottleneck {width}")
        for key, second, colour, style, label in (
            ("fade", 1, COLORS["control"], "-", "a stranger fades in"),
            ("fade", 0, COLORS["changed"], "-", "partner B fades in"),
            ("fade_refit", 0, COLORS["changed"], "--", "partner B, last layer retrained"),
        ):
            mean, low, high = results[key][never, m][:, second].mean(0).T
            bottom.plot(FADES, mean, color=colour, ls=style, lw=2.2, label=label)
            if style == "-":
                bottom.fill_between(FADES, low, high, color=colour, alpha=0.15, lw=0)
        bottom.axhline(0, color="black", lw=0.8)
        bottom.set_xlabel("ink of the second glyph")
    axes[0, 0].set_ylabel("movement of\nthe bottleneck")
    axes[1, 0].set_ylabel('"A is there" (logit)\nabove 0: yes, below: no')
    axes[1, 0].legend(fontsize=8, frameon=False, loc="lower left")
    fig.suptitle(
        "Glyphs A and B were never shown together. What happens when they are?\n"
        f"Thin arrows: {results['arrows'].shape[2]} worlds. Shaded: 8 in 10 pictures",
        fontsize=13,
    )
    save(fig, "w49_tug")


def results_figure(table: dict) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 2, figsize=(9.5, 11), layout="constrained")
    conditions = list(CONDITIONS)
    for c, condition in enumerate(conditions):
        style = {"color": SHADES[condition], "label": LABELS[condition]}
        curve(axes[0, 0], 100 * table["partner"][c], **style)
        curve(axes[0, 1], 100 * table["stranger"][c], **style)
        curve(axes[1, 0], table["evidence"][c], **style)
        curve(axes[1, 1], table["shift_partner"][c], **style)
        curve(axes[2, 1], 100 * table["clean_shared"][c], **style)
    never = conditions.index("never")
    curve(axes[2, 0], 100 * table["interaction"][never], color=SHADES["never"], label="as trained")
    curve(
        axes[2, 0],
        100 * table["interaction_refit"][never],
        color=COLORS["warm"],
        ls="--",
        label="readout refit on chance co-occurrence",
    )
    curve(axes[0, 0], 100 * np.tile(table["pixel"], (len(WIDTHS), 1)), color=COLORS["control"], label="pixel templates")
    titles = (
        (axes[0, 0], "Partners A and B together", "images with a miss (%)"),
        (axes[0, 1], "Control: two strangers together", "images with a miss (%)"),
        (axes[1, 0], "Do B's pixels count against A?", "change in A's logit, B minus a stranger"),
        (axes[1, 1], "Do partners cancel in the bottleneck?", "movement (1 = one glyph alone)"),
        (axes[2, 0], "Extra cost of never having met", "interaction (points)"),
        (axes[2, 1], "Clean accuracy, same images for all", "objects answered correctly (%)"),
    )
    for ax, title, label in titles:
        ax.set_title(title, fontsize=11)
        ax.set_ylabel(label)
    never_strangers = table["shift_stranger"][never]
    curve(axes[1, 1], never_strangers, color=SHADES["never"], ls=":")
    lines = [axes[1, 1].plot([], [], color=SHADES["never"], ls=":", label="strangers in the red networks")[0]]
    lines.append(axes[1, 1].axhline(2**0.5, color=COLORS["control"], lw=0.8, ls="--", label="directions at right angles"))
    axes[1, 1].legend(handles=lines, fontsize=8, frameon=False, loc="lower right")
    axes[0, 0].legend(fontsize=8, frameon=False)
    axes[2, 0].legend(fontsize=8, frameon=False, loc="lower center")
    axes[0, 1].set_ylim(axes[0, 0].get_ylim())
    fig.suptitle(
        "Partners that never met: how much is bottleneck geometry, how much learned evidence?\n"
        f"{table['partner'].shape[-1]} independently drawn worlds; bars are 95% bootstrap intervals",
        fontsize=12,
    )
    save(fig, "w49_width")


def main(argv: list[str] | None = None) -> None:
    args = arguments(
        __doc__.splitlines()[0],
        argv,
        worlds={"type": int, "default": WORLDS},
        steps={"type": int, "default": STEPS},
        first_seed={"type": int, "default": 0},
        details={"action": "store_true", "help": "print every measurement with its interval"},
    )
    if args.mine:
        use_mine(globals(), EXERCISES)
    start = time.time()
    results = study(args.worlds, args.steps, args.first_seed)
    table = summary(results)
    report(table, args.details)
    if not args.no_figure:
        look_figure(results["stamps"][:1])
        ghost_figure(results)
        tug_figure(results)
        results_figure(table)
    print(f"{time.time() - start:.0f} s on {'GPU' if torch.cuda.is_available() else 'CPU'}")


if __name__ == "__main__":
    main()
