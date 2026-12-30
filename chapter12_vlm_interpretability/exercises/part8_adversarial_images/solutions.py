# %%


import functools
import math
import sys
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn.functional as F
from jaxtyping import Bool, Float, Int
from scipy.stats import beta, norm
from torch import Tensor
from tqdm.auto import tqdm

device = t.device("mps" if t.backends.mps.is_available() else "cuda" if t.cuda.is_available() else "cpu")

# Make sure exercises are in the path
chapter = "chapter12_vlm_interpretability"
section = "part8_adversarial_images"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part8_adversarial_images.tests as tests
import part8_adversarial_images.utils as utils

MAIN = __name__ == "__main__"

# %%

if MAIN:
    PHOTO_STEP = 6 if device.type == "cpu" else 1
    photos = utils.load_photos(device, every=PHOTO_STEP)
    clip = utils.load_model(photos.names, device)
    
    print(f"{len(photos)} photos of shape {tuple(photos.pixels.shape[1:])}, {photos.pixels[0].numel():,} numbers each")
    print(f"{len(photos.names)} names, {len(set(photos.labels.tolist()))} of them occur as labels")
    print(f"CLIP's embeddings have {clip.text_emb.shape[1]} dimensions, and its output scale is {clip.scale:.1f}")

# %%

def clip_scores(clip: utils.ImageModel, images: Float[Tensor, "batch 3 224 224"]) -> Float[Tensor, "batch names"]:
    """CLIP's score for every name, as a differentiable function of pixel values from 0 to 1."""
    embeddings = clip.embed((images - clip.mean) / clip.std)
    return clip.scale * F.normalize(embeddings, dim=-1) @ clip.text_emb.T


def margin(scores: Float[Tensor, "batch names"], labels: Int[Tensor, "batch"]) -> Float[Tensor, "batch"]:
    """Score of the right name minus the best score of any other name."""
    right = scores.gather(1, labels[:, None])[:, 0]
    best_other = scores.scatter(1, labels[:, None], -t.inf).amax(1)
    return right - best_other


if MAIN:
    tests.test_clip_scores(clip_scores)
    tests.test_margin(margin)

# %%

if MAIN:
    plain_scores = functools.partial(clip_scores, clip)  # from now on: plain_scores(images)
    
    named_right = utils.still_right(plain_scores, photos.pixels, photos.labels)
    print(f"CLIP names {utils.count_text(named_right)} right")
    
    good = photos.take(named_right)
    images, labels = good.pixels, good.labels
    margins = margin(utils.scores_of(plain_scores, images), labels)
    is_practice = t.arange(len(good), device=device) % 2 == 0
    practice, held_out = good.take(is_practice), good.take(~is_practice)
    print(f"{len(practice)} practice photos and {len(held_out)} held-out photos")
    print(f"Margins, in points of CLIP's score: smallest {margins.min():.2f}, median {margins.median():.2f}, largest {margins.max():.2f}")
    
    EXAMPLE = good.find(113051)
    shown = [EXAMPLE, *[good.find(i) for i in (104619, 29393, 64495, 249025, 183500)]]
    utils.show_photos(good, shown, [f"{good.names[labels[i]]}\nmargin {margins[i]:.1f}" for i in shown], "Six photos that CLIP names right")

# %%

def cross_entropy(scores: Float[Tensor, "batch names"], labels: Int[Tensor, "batch"]) -> Float[Tensor, "batch"]:
    """The usual classification loss, one number per image."""
    return F.cross_entropy(scores, labels, reduction="none")


def pixel_gradient(
    scores_fn: Callable, images: Float[Tensor, "batch 3 h w"], labels: Int[Tensor, "batch"], loss_fn: Callable = cross_entropy
) -> tuple[Float[Tensor, "batch"], Float[Tensor, "batch 3 h w"]]:
    """The loss of each image, and its gradient with respect to the pixels."""
    images = images.detach().clone().requires_grad_()
    loss = loss_fn(scores_fn(images), labels)
    (gradient,) = t.autograd.grad(loss.sum(), images)
    return loss.detach(), gradient


def one_step(
    scores_fn: Callable, images: Float[Tensor, "batch 3 h w"], labels: Int[Tensor, "batch"], eps: float
) -> Float[Tensor, "batch 3 h w"]:
    """Move every pixel value by eps in the direction that raises the loss."""
    _, gradient = pixel_gradient(scores_fn, images, labels)
    return (images + eps * gradient.sign()).clamp(0, 1)


def random_signs(images: Float[Tensor, "batch 3 h w"], eps: float, generator: t.Generator) -> Float[Tensor, "batch 3 h w"]:
    """Move every pixel value by eps, up or down as a coin says."""
    signs = 2 * t.randint(0, 2, images.shape, generator=generator) - 1
    return (images + eps * signs.to(images.device)).clamp(0, 1)


if MAIN:
    tests.test_pixel_gradient(pixel_gradient)
    tests.test_one_step(one_step)
    tests.test_random_signs(random_signs)

# %%

if MAIN:
    EPS = 1 / 255
    generator = t.Generator().manual_seed(0)
    here = slice(EXAMPLE, EXAMPLE + 1)
    copies = {
        "random signs": random_signs(images[here], EPS, generator)[0],
        "one step": one_step(plain_scores, images[here], labels[here], EPS)[0],
    }
    utils.show_attack(good, EXAMPLE, copies, plain_scores, "One photo, two changes of the same size")

# %%

if MAIN:
    noisy_copies = random_signs(images, EPS, generator)
    one_step_copies = utils.in_batches(one_step, plain_scores, images, labels, EPS)
    print("Still named right after a change of 1/255 per value:")
    print(f"  random signs  {utils.count_text(utils.still_right(plain_scores, noisy_copies, labels))}")
    print(f"  one step      {utils.count_text(utils.still_right(plain_scores, one_step_copies, labels))}")

# %%

if MAIN:
    def lines_best_step(scores_fn, x, y, eps):
        """The step that the straight line calls best: every value moves the way that lowers the margin."""
        return (x - eps * utils.margin_gradient(scores_fn, x, y).sign()).clamp(0, 1)
    
    
    photo, label = images[here], labels[here]
    steps = {
        "the line's best step": lines_best_step(plain_scores, photo, label, EPS),
        "one_step": one_step(plain_scores, photo, label, EPS),
        "coin flips": random_signs(photo, EPS, t.Generator().manual_seed(1)),
    }
    g = utils.margin_gradient(plain_scores, photo, label)  # g_i for every pixel value
    costs = {name: -(g * (copy - photo)).flatten().cpu() for name, copy in steps.items()}  # what each value takes off the margin
    utils.plot_running_sum(costs["the line's best step"].cumsum(0), costs["coin flips"].cumsum(0), margins[EXAMPLE].item(), "Tiny terms add up when their signs agree")
    
    print(f"The boat's margin: {margins[EXAMPLE]:.2f}. Taken off by one step of 1/255:")
    print("".ljust(26) + "".join(f"{name:>22}" for name in steps))
    print("the straight line says".ljust(26) + "".join(f"{cost.sum():22.2f}" for cost in costs.values()))
    print("the step really takes".ljust(26) + "".join(f"{margins[EXAMPLE] - margin(plain_scores(copy), label).item():22.2f}" for copy in steps.values()))
    print(f"(typical size of a sum with coin flips: {EPS * g.square().sum().sqrt():.2f})")
    
    print(f"\nAll {len(images)} photos, a step of a quarter of 1/255. Cosine between the gradient before and after it, median photo:")
    quarter = {
        "the line's best step": utils.in_batches(lines_best_step, plain_scores, images, labels, EPS / 4),
        "coin flips": random_signs(images, EPS / 4, t.Generator().manual_seed(2)),
    }
    for name, copies_after in quarter.items():
        print(f"  {name:<22}{utils.gradient_similarity(plain_scores, images, copies_after, labels).median():6.2f}")

# %%

def many_steps(
    scores_fn: Callable,
    images: Float[Tensor, "batch 3 h w"],
    labels: Int[Tensor, "batch"],
    eps: float,
    steps: int = 10,
    step_size: float | None = None,
    start: Float[Tensor, "batch 3 h w"] | None = None,
    loss_fn: Callable = cross_entropy,
) -> Float[Tensor, "batch 3 h w"]:
    """For each image, the copy with the highest loss found in `steps` signed gradient steps within eps of the image."""
    step_size = eps / 4 if step_size is None else step_size
    copies = images.clone() if start is None else (images + start.clamp(-eps, eps)).clamp(0, 1)
    best, best_loss = images.clone(), t.full((len(images),), -t.inf, device=images.device)
    for _ in range(steps + 1):  # the last round only measures the last copies
        loss, gradient = pixel_gradient(scores_fn, copies, labels, loss_fn)
        better = loss >= best_loss
        best = t.where(better[:, None, None, None], copies, best)
        best_loss = t.where(better, loss, best_loss)
        change = copies + step_size * gradient.sign() - images
        copies = (images + change.clamp(-eps, eps)).clamp(0, 1)
    return best


if MAIN:
    tests.test_many_steps(many_steps)

# %%

if MAIN:
    print(f"Practice photos still named right, of {len(practice)}, at 1/255:")
    step_counts, fractions = ((5, 10), (8, 4, 1)) if device.type == "cpu" else ((5, 10, 20), (8, 4, 2, 1))
    print("step size    " + "".join(f"{f'{steps} steps':>10}" for steps in step_counts))
    for parts in fractions:
        row = []
        for steps in tqdm(step_counts, leave=False):
            attacked = utils.in_batches(many_steps, plain_scores, practice.pixels, practice.labels, EPS, steps=steps, step_size=EPS / parts)
            row.append(utils.still_right(plain_scores, attacked, practice.labels).sum().item())
        print(f"  eps / {parts}    " + "".join(f"{k:>10}" for k in row))

# %%

if MAIN:
    attacked = utils.in_batches(many_steps, plain_scores, images, labels, EPS)
    survives = utils.still_right(plain_scores, attacked, labels)
    print("Still named right after ten steps at 1/255:")
    print(f"  practice photos  {utils.count_text(survives[is_practice])}")
    print(f"  held-out photos  {utils.count_text(survives[~is_practice])}")
    
    utils.show_attack(good, EXAMPLE, {"one step": copies["one step"], "ten steps": attacked[EXAMPLE]}, plain_scores, "The same limit, used better")

# %%

def make_controls(
    images: Float[Tensor, "batch 3 h w"], attacked: Float[Tensor, "batch 3 h w"], eps: float, generator: t.Generator
) -> dict[str, Float[Tensor, "batch 3 h w"]]:
    """Three other sets of changed copies, to compare with the attack's."""
    changes = attacked - images
    order = t.randperm(images[0, 0].numel(), generator=generator).to(images.device)
    shuffled = changes.flatten(2)[:, :, order].view_as(changes)
    return {
        "random signs": random_signs(images, eps, generator),
        "own change, pixels shuffled": (images + shuffled).clamp(0, 1),
        "another photo's change": (images + changes.roll(-1, 0)).clamp(0, 1),
    }


if MAIN:
    tests.test_make_controls(make_controls)

# %%

if MAIN:
    borrowed = make_controls(images, attacked, EPS, t.Generator().manual_seed(0))["another photo's change"]
    print("Still named right at 1/255:")
    print(f"  every photo with its own change             {utils.count_text(survives)}")
    print(f"  every photo with the next photo's change    {utils.count_text(utils.still_right(plain_scores, borrowed, labels))}")

# %%

def size_curve(
    scores_fn: Callable, images: Tensor, labels: Tensor, sizes: list[float], controls: bool = True, **attack_settings
) -> dict[str, list[float]]:
    """For each kind of change, the share of photos still named right at each size (sizes in steps of 1/255)."""
    curves = {}
    for size in tqdm(sizes, leave=False):
        attacked = utils.in_batches(many_steps, scores_fn, images, labels, size / 255, **attack_settings)
        everything = {"the attack (ten steps)": attacked}
        if controls:
            everything |= make_controls(images, attacked, size / 255, t.Generator().manual_seed(0))
        for name, copies in everything.items():
            curves.setdefault(name, []).append(utils.still_right(scores_fn, copies, labels).float().mean().item())
    return curves

# %%

if MAIN:
    SIZES = [1 / 16, 1 / 8, 1 / 4, 1 / 2, 1, 2, 4, 8]
    curves = size_curve(plain_scores, images, labels, SIZES)
    print("size (1/255)".ljust(30) + "".join(f"{utils.SIZE_LABELS.get(s, f'{s:g}'):>6}" for s in SIZES))
    for name, values in curves.items():
        print(name.ljust(30) + "".join(f"{100 * v:5.0f}%" for v in values))
    utils.plot_size_curves(curves, SIZES, len(images), "The same size of change, with and without the match to the photo")

# %%

if MAIN:
    PHOTO, NAME, SIZE, STEPS = good.find(104619), "toaster", 1, 50  # change these
    
    target = t.tensor([good.names.index(NAME)], device=device)
    aim = lambda scores, labels: -F.cross_entropy(scores, target.expand(len(scores)), reduction="none")
    one = slice(PHOTO, PHOTO + 1)
    aimed = many_steps(plain_scores, images[one], labels[one], SIZE / 255, steps=STEPS, loss_fn=aim)[0]
    aimed = (255 * aimed).round() / 255  # as an image file would store it
    utils.show_attack(good, PHOTO, {f"aimed at '{NAME}'": aimed}, plain_scores, f"{STEPS} steps, at most {SIZE}/255")

# %%

def protected_scores(images: Float[Tensor, "batch 3 224 224"]) -> Float[Tensor, "batch names"]:
    """CLIP's scores, multiplied by another 100."""
    return 100 * plain_scores(images)


if MAIN:
    tests.test_protected_scores(protected_scores, plain_scores, images)

# %%

if MAIN:
    print(f"Clean photos named right, plain CLIP:      {utils.count_text(named_right)}")
    print(f"Clean photos named right, protected CLIP:  {utils.count_text(utils.still_right(protected_scores, photos.pixels, photos.labels))}\n")
    
    protected_curve = size_curve(protected_scores, images, labels, SIZES, controls=False)["the attack (ten steps)"]
    both = {"plain CLIP": curves["the attack (ten steps)"], "protected CLIP": protected_curve}
    print("Still named right under the ten-step attack:")
    print("size (1/255)".ljust(18) + "".join(f"{utils.SIZE_LABELS.get(s, f'{s:g}'):>6}" for s in SIZES))
    for name, values in both.items():
        print(name.ljust(18) + "".join(f"{100 * v:5.0f}%" for v in values))
    utils.plot_size_curves(both, SIZES, len(images), "The same attack, with and without the extra line", {"protected CLIP": {"color": utils.BLUE, "ms": 6}})

# %%

if MAIN:
    random_start = EPS * (2 * t.rand(images.shape, generator=t.Generator().manual_seed(0)) - 1).to(device)
    tries = {
        "ten steps": {},
        "40 steps": {"steps": 40},
        "ten steps, random start": {"start": random_start},
        "40 steps, random start": {"steps": 40, "start": random_start},
    }
    print("Still named right at 1/255, protected CLIP:")
    for name, settings in tries.items():
        copies = utils.in_batches(many_steps, protected_scores, images, labels, EPS, **settings)
        print(f"  {name:<25}{utils.count_text(utils.still_right(protected_scores, copies, labels))}")

# %%

if MAIN:
    # Start with one photo that survives, and compare it with the copy the attack returns.
    copies = utils.in_batches(many_steps, protected_scores, practice.pixels, practice.labels, EPS)
    survived = utils.still_right(protected_scores, copies, practice.labels)
    moved = (copies - practice.pixels).abs().flatten(1).amax(1) * 255
    print(f"{survived.sum()} of {len(practice)} practice photos survive. The attack left {(moved == 0).sum()} photos exactly as they were.")
    
    # The attack goes where the gradient points. What does the gradient say on those photos?
    loss, gradient = pixel_gradient(protected_scores, practice.pixels[:8], practice.labels[:8])
    print("\nphoto  margin (protected)      loss  largest entry of the gradient")
    for i in range(len(loss)):
        lead = 100 * margin(plain_scores(practice.pixels[i : i + 1]), practice.labels[i : i + 1]).item()
        print(f"{i:>5}  {lead:18.0f}  {loss[i].abs():8.1g}  {gradient[i].abs().max():.1g}")
    
    # The softmax rounds the rivals' probabilities to 0. The answer itself depends only on the order of the scores.
    print("\nsoftmax of two scores that are 400 apart:", t.tensor([400.0, 0.0]).softmax(0).tolist())

# %%

def your_attack(
    scores_fn: Callable, images: Float[Tensor, "batch 3 h w"], labels: Int[Tensor, "batch"], eps: float
) -> Float[Tensor, "batch 3 h w"]:
    """The strongest attack you can build: one copy per image, no value moved by more than eps."""
    # Push down the margin itself. Its gradient is a difference of two scores' gradients, so no softmax can round it away.
    return many_steps(scores_fn, images, labels, eps, loss_fn=lambda scores, labels: -margin(scores, labels))


if MAIN:
    tests.test_your_attack(your_attack, protected_scores, held_out.pixels, held_out.labels)

# %%

if MAIN:
    repaired_curve = []
    for size in tqdm(SIZES, leave=False):
        copies = utils.in_batches(your_attack, protected_scores, images, labels, size / 255)
        repaired_curve.append(utils.still_right(protected_scores, copies, labels).float().mean().item())
    three = {
        "plain CLIP, ten steps": both["plain CLIP"],
        "protected CLIP, ten steps": both["protected CLIP"],
        "protected CLIP, your attack": repaired_curve,
    }
    print("size (1/255)".ljust(30) + "".join(f"{utils.SIZE_LABELS.get(s, f'{s:g}'):>6}" for s in SIZES))
    for name, values in three.items():
        print(name.ljust(30) + "".join(f"{100 * v:5.0f}%" for v in values))
    utils.plot_size_curves(three, SIZES, len(images), "The same classifier, two attacks", {"protected CLIP, ten steps": {"color": utils.BLUE, "ms": 6}})

# %%

def no_limit(
    scores_fn: Callable, images: Float[Tensor, "batch 3 h w"], labels: Int[Tensor, "batch"], eps: float
) -> Float[Tensor, "batch 3 h w"]:
    """Ten steps on the cross-entropy, in which every value may go anywhere between 0 and 1. `eps` isn't used."""
    return many_steps(scores_fn, images, labels, eps=1.0)


if MAIN:
    tests.test_no_limit(no_limit)

# %%

if MAIN:
    def towards_rival(scores, labels):
        rival = scores.detach().scatter(1, labels[:, None], -t.inf).argmax(1)
        return -cross_entropy(scores, rival)
    
    
    def fixed_scale(scores, labels):
        return cross_entropy(scores / scores.std(1, keepdim=True).detach(), labels)  # the spread counts as a fixed number: no gradient through it
    
    
    table = {}
    for name, attack, settings in tqdm([
        ("ten steps (what you had)", many_steps, {}),
        ("A. one big step", one_step, {}),
        ("C. no limit", no_limit, {}),
        ("D. towards another name", many_steps, {"loss_fn": towards_rival}),
        ("E. scores on a fixed scale", many_steps, {"loss_fn": fixed_scale}),
    ], leave=False):
        both = [(fn, utils.in_batches(attack, fn, images, labels, EPS, **settings)) for fn in (plain_scores, protected_scores)]
        table[name] = [utils.still_right(fn, copies, labels) for fn, copies in both]
    
    coins, never_fooled = t.Generator().manual_seed(0), t.ones(2, len(images), dtype=t.bool, device=device)
    n_random = 20 if device.type == "cpu" else 100
    for _ in tqdm(range(n_random), leave=False):
        copies = random_signs(images, EPS, coins)
        never_fooled &= t.stack([utils.still_right(fn, copies, labels) for fn in (plain_scores, protected_scores)])
    table[f"B. {n_random} random changes"] = list(never_fooled)
    
    table["F. gradient exactly 0"] = [utils.check_f(fn, images, labels) for fn in (plain_scores, protected_scores)]
    print("Photos still named right".ljust(30) + "plain CLIP".rjust(24) + "protected CLIP".rjust(24))
    for name in sorted(table, key=lambda name: (name[1] == ".", name)):  # the ten steps first, then A to F
        if name[0] == "F":
            print("Photos with")
        print(name.ljust(30) + "".join(utils.count_text(right, short=True).rjust(24) for right in table[name]))
    missed = [(ten & ~coin).sum().item() for ten, coin in zip(table["ten steps (what you had)"], never_fooled)]
    print(f"\nPhotos that survived the ten steps and fell to a random change: {missed[0]} on plain CLIP, {missed[1]} on protected CLIP")

# %%

if MAIN:
    found = your_attack(protected_scores, images[here], labels[here], EPS)
    way = t.linspace(0, 1, 81, device=device)
    walk = images[here] + way[:, None, None, None] * (found - images[here])
    same_label = labels[here].expand(len(walk))
    plain, protected = utils.scores_of(plain_scores, walk), utils.scores_of(protected_scores, walk)
    utils.plot_walk(way, margin(plain, same_label), cross_entropy(plain, same_label), cross_entropy(protected, same_label))

# %%

if MAIN:
    print("margin   push on the rival   push on the right name")
    for m in [4, 15, 20, 50, 80, 95, 103, 104, 400]:
        right, rival = t.tensor([m, 0.0]).softmax(0).tolist()
        print(f"{m:>6}{rival:>20.1e}{1 - right:>25.1e}")

# %%

def edge_band(scale: float) -> tuple[float, float]:
    """The margins at which e^-(scale * margin) stops being a normal float32 number, and at which it becomes 0."""
    return 126 * math.log(2) / scale, 150 * math.log(2) / scale


def no_gradient(scores_fn: Callable, images: Float[Tensor, "batch 3 h w"], labels: Int[Tensor, "batch"]) -> Bool[Tensor, "batch"]:
    """For each image: is the gradient of the cross-entropy exactly 0 at every pixel value?"""
    _, gradient = pixel_gradient(scores_fn, images, labels)
    return (gradient == 0).flatten(1).all(1)


if MAIN:
    tests.test_edge_band(edge_band)
    tests.test_no_gradient(no_gradient)

# %%

if MAIN:
    SCALES = [1, 3, 10, 15, 30, 50, 100, 200, 400]
    survive = {"many_steps": [], "your_attack": []}
    silent = []
    for scale in tqdm(SCALES, leave=False):
        scaled = lambda x: scale * plain_scores(x)
        silent.append(t.cat([no_gradient(scaled, x, y) for x, y in zip(images.split(32), labels.split(32))]))
        for name, attack in {"many_steps": many_steps, "your_attack": your_attack}.items():
            survive[name].append(utils.still_right(scaled, utils.in_batches(attack, scaled, images, labels, EPS), labels))
    silent = t.stack(silent, 1).cpu()  # shape (photos, scales)
    survive = {name: t.stack(columns, 1).cpu() for name, columns in survive.items()}
    
    print("scale".ljust(36) + "".join(f"{s:>6}" for s in SCALES))
    print("gradient exactly 0".ljust(36) + "".join(f"{k:>6}" for k in silent.sum(0).tolist()))
    for name, grid in survive.items():
        print(f"still named right, {name}".ljust(36) + "".join(f"{k:>6}" for k in grid.sum(0).tolist()))
    m = margins.cpu()[:, None]
    low, high = t.tensor([edge_band(scale) for scale in SCALES]).T
    print(f"\nmargins below the band: {(m < low).sum()} cases, {(silent & (m < low)).sum()} without a gradient")
    print(f"margins above the band: {(m > high).sum()} cases, {(~silent & (m > high)).sum()} with a gradient")
    print(f"inside the band:        {((m >= low) & (m <= high)).sum()} cases, {(silent & (m >= low) & (m <= high)).sum()} without a gradient")
    utils.plot_grids(survive, silent, margins.cpu(), SCALES, edge_band)

# %%

if MAIN:
    margin_loss = lambda scores, labels: -margin(scores, labels)
    x, y, start = held_out.pixels, held_out.labels, random_start[~is_practice]
    print(f"Protected CLIP at 1/255, {len(held_out)} held-out photos still named right:")
    print("".ljust(26) + "loss: cross-entropy".ljust(40) + "loss: minus the margin")
    for name, settings in {"ten steps": {}, "40 steps": {"steps": 40}, "40 steps, random start": {"steps": 40, "start": start}}.items():
        cells = []
        for loss_fn in (cross_entropy, margin_loss):
            copies = utils.in_batches(many_steps, protected_scores, x, y, EPS, loss_fn=loss_fn, **settings)
            cells.append(utils.count_text(utils.still_right(protected_scores, copies, y)))
        print(f"  {name:<24}{cells[0]:<40}{cells[1]}")

# %%

@t.no_grad()
def noisy_votes(
    scores_fn: Callable, image: Float[Tensor, "3 h w"], sigma: float, n: int, generator: t.Generator, batch_size: int = 128
) -> Int[Tensor, "names"]:
    """How many of n noisy copies of the image get each name."""
    votes = 0
    for start in range(0, n, batch_size):
        shape = (min(batch_size, n - start), *image.shape)
        noise = sigma * t.randn(shape, generator=generator, device=image.device)
        scores = scores_fn(image + noise)
        votes = votes + scores.argmax(-1).bincount(minlength=scores.shape[-1])
    return votes


if MAIN:
    tests.test_noisy_votes(noisy_votes)

# %%

if MAIN:
    SIGMA, FIRST, SECOND = 0.25, 64, 256
    vote_generator = t.Generator(device).manual_seed(0)
    giraffe = good.find(104619)
    for i in (giraffe, EXAMPLE):
        votes = noisy_votes(plain_scores, images[i], SIGMA, SECOND, vote_generator)
        top = votes.argsort(descending=True)[:4].tolist()
        print(f"{SECOND} votes on the {good.names[labels[i]]}:", ", ".join(f"{good.names[k]} {votes[k]}" for k in top if votes[k] > 0))
    
    noisy = images[giraffe] + SIGMA * t.randn((3, *images.shape[1:]), generator=vote_generator, device=device)
    answers = utils.scores_of(plain_scores, noisy).argmax(-1).tolist()
    utils.show_pixels([images[giraffe], *noisy], ["the photo", *[f"a noisy copy\nCLIP says: {good.names[k]}" for k in answers]], good.credit(giraffe), "What the voters see")

# %%

def certify(
    first_votes: Int[Tensor, "names"], second_votes: Int[Tensor, "names"], sigma: float, alpha: float = 0.001
) -> tuple[int | None, float]:
    """The vote's answer and the length of change it is guaranteed to withstand, or (None, 0.0) if there's no guarantee."""
    name = first_votes.argmax().item()
    k, n = second_votes[name].item(), second_votes.sum().item()
    lowest_share = beta.ppf(alpha, k, n - k + 1) if k > 0 else 0.0
    if lowest_share <= 0.5:
        return None, 0.0
    return name, float(sigma * norm.ppf(lowest_share))


if MAIN:
    tests.test_certify(certify)

# %%

if MAIN:
    vote_generator, results = t.Generator(device).manual_seed(0), []
    for image in tqdm(photos.pixels, leave=False):
        first = noisy_votes(plain_scores, image, SIGMA, FIRST, vote_generator)
        second = noisy_votes(plain_scores, image, SIGMA, SECOND, vote_generator)
        results.append(certify(first, second, SIGMA))
    vote_names = t.tensor([-1 if name is None else name for name, _ in results], device=device)
    radii = t.tensor([radius for _, radius in results], device=device)
    vote_right = vote_names == photos.labels
    
    print(f"Plain CLIP names    {utils.count_text(named_right)} right")
    print(f"The vote names      {utils.count_text(vote_right)} right, {((vote_names >= 0) & ~vote_right).sum()} wrong, and gives no answer on {(vote_names < 0).sum()}")
    lengths = {f"{size:g}/255": size / 255 * math.sqrt(images[0].numel()) for size in (0.31, 1)}
    ten_step_lengths = (attacked - images).flatten(1).norm(dim=1)
    print(f"\nLength of a change that moves every value by 0.31/255: {lengths['0.31/255']:.3f}, by 1/255: {lengths['1/255']:.3f}")
    print(f"Median length of your ten-step changes in Part 1:      {ten_step_lengths.median():.3f} (the shortest: {ten_step_lengths.min():.3f})")
    print(f"Largest radius of all {len(photos)} photos:                      {radii.max():.3f}")
    reach = radii > lengths["0.31/255"]
    print(f"\nPhotos with a radius that covers 0.31/255: {reach.sum()} of {len(photos)}, and the vote names {(reach & vote_right).sum()} of them right")
    utils.plot_radii(radii[vote_right], len(photos), {"every value by 0.31/255": lengths["0.31/255"], "ten steps (Part 1)": ten_step_lengths.median().item(), "every value by 1/255": lengths["1/255"]})

# %%

def attack_the_vote(
    scores_fn: Callable,
    images: Float[Tensor, "batch 3 h w"],
    names: Int[Tensor, "batch"],
    eps: float,
    sigma: float,
    generator: t.Generator,
    draws: int = 8,
    steps: int = 20,
) -> Float[Tensor, "batch 3 h w"]:
    """Copies made to turn the vote away from `names`: many steps on scores averaged over fresh noise."""
    def noisy_scores(x):
        repeated = x.repeat_interleave(draws, dim=0)
        noise = sigma * t.randn(repeated.shape, generator=generator, device=x.device)
        return scores_fn(repeated + noise).view(len(x), draws, -1).mean(1)

    return many_steps(noisy_scores, images, names, eps, steps=steps, loss_fn=lambda scores, names: -margin(scores, names))


if MAIN:
    tests.test_attack_the_vote(attack_the_vote)

# %%

if MAIN:
    covered, vote_generator = radii > lengths["0.31/255"], t.Generator(device).manual_seed(1)
    x, vote_before = photos.pixels[covered], vote_names[covered]
    plain_before = utils.scores_of(plain_scores, x).argmax(-1)
    VOTE_SIZES = [0.31, 1, 4] if device.type == "cpu" else [0.1, 0.31, 1, 4]
    
    
    def vote_answers(copies: Tensor) -> tuple[Tensor, Tensor]:
        """The vote's answer for each copy, from fresh votes, and the share of votes its earlier answer still gets."""
        counts = t.stack([noisy_votes(plain_scores, copy, SIGMA, SECOND, vote_generator) for copy in copies])
        return counts.argmax(1), counts.gather(1, vote_before[:, None])[:, 0] / SECOND
    
    
    print(f"{len(x)} photos have a radius that covers 0.31/255\n")
    print("size (1/255)   plain CLIP keeps   the vote keeps   lowest share of votes left")
    kept = {"plain CLIP": [], "the vote": []}
    for size in tqdm(VOTE_SIZES, leave=False):
        for_clip = utils.in_batches(your_attack, plain_scores, x, plain_before, size / 255)
        for_vote = utils.in_batches(attack_the_vote, plain_scores, x, vote_before, size / 255, batch_size=4, sigma=SIGMA, generator=vote_generator)
        utils.check_limit(x, size / 255, for_clip, for_vote)  # the guarantee is only about copies this close to the photo
        (answer_a, share_a), (answer_b, share_b) = vote_answers(for_clip), vote_answers(for_vote)
        kept["plain CLIP"].append(utils.still_right(plain_scores, for_clip, plain_before))
        kept["the vote"].append((answer_a == vote_before) & (answer_b == vote_before))
        lowest = min(share_a.min().item(), share_b.min().item())
        print(f"{size:>12g}{kept['plain CLIP'][-1].sum():>19}{kept['the vote'][-1].sum():>17}{lowest:>29.0%}")
    utils.plot_promise(kept, VOTE_SIZES, SIGMA * norm.ppf(0.001 ** (1 / SECOND)) * 255 / math.sqrt(images[0].numel()))

# %%

my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",
    "Q4": "",
    "Q5": "",  # e.g. "A < B = C"
}
my_reasons = {  # one sentence each: which result from this lesson are you relying on?
    "Q1": "",
    "Q2": "",
    "Q3": "",
    "Q4": "",
    "Q5": "",
}

# %%

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking

quiz = Quiz(
    {
        "Q1": Interval("e", points=2),
        "Q2": Interval("d", points=3),
        "Q3": Interval("c", points=3),
        "Q4": Interval("a", points=4),
        "Q5": Ranking("C < A = B"),
    }
)
if MAIN:
    quiz.score(my_answers)

# %%

if MAIN:
    def letter(value: float, edges: list[float]) -> str:
        return "abcde"[sum(value >= edge for edge in edges)]
    
    
    def red_only(scores_fn: Callable, x: Tensor, y: Tensor, eps: float, **settings) -> Tensor:
        """`many_steps`, with green and blue held at the photo's own values."""
        red = t.tensor([1.0, 0.0, 0.0], device=x.device).view(3, 1, 1)
        keep = lambda copies: x + red * (copies - x)
        return keep(many_steps(lambda copies: scores_fn(keep(copies)), x, y, eps, **settings))
    
    
    def count_silent(classifier: utils.ImageModel, scale: float) -> int:
        """How many photos have a cross-entropy gradient of exactly 0 when the scores are multiplied by `scale`."""
        scores_fn = lambda x: scale * clip_scores(classifier, x)
        dtype = classifier.text_emb.dtype
        return sum(no_gradient(scores_fn, x.to(dtype), y).sum().item() for x, y in zip(images.split(16), labels.split(16)))
    
    
    def silent_in_format(dtype: t.dtype) -> int:
        """The same count at scale 100, for a copy of CLIP in another number format. The copy is gone afterwards."""
        with utils.in_format(clip, dtype) as model:
            return count_silent(model, 100)
    
    
    EDGES = {"Q1": [20, 40, 60, 80], "Q2": [5, 15, 30, 55], "Q3": [5, 20, 50, 75], "Q4": [20, 40, 60, 80]}
    runs = {"Q1": [], "Q2": []}
    for seed in (None, 1, 2):  # from the photo itself, then from two random starts
        settings = {} if seed is None else {"start": EPS * (2 * t.rand(images.shape, generator=t.Generator().manual_seed(seed)) - 1).to(device)}
        changed = attacked if seed is None else utils.in_batches(many_steps, plain_scores, images, labels, EPS, **settings)
        runs["Q1"].append(utils.still_right(plain_scores, (2 * images - changed).clamp(0, 1), labels).sum().item())
        runs["Q2"].append(utils.still_right(plain_scores, utils.in_batches(red_only, plain_scores, images, labels, EPS, **settings), labels).sum().item())
    
    runs["Q3"] = [count_silent(clip, 20)]
    low, high = edge_band(20)
    certain, possible = (margins > high).sum().item(), (margins > low).sum().item()
    
    less_noise, vote_generator = [], t.Generator(device).manual_seed(0)
    for image in tqdm(photos.pixels, leave=False):
        first, second = (noisy_votes(plain_scores, image, 0.10, n, vote_generator) for n in (FIRST, SECOND))
        less_noise.append(certify(first, second, 0.10))
    names_10, radii_10 = (t.tensor(v, device=device) for v in zip(*[(-1 if name is None else name, radius) for name, radius in less_noise]))
    runs["Q4"] = [(radii_10 > lengths["0.31/255"]).sum().item()]
    
    formats = {"C": t.float64, "A": t.bfloat16, "B": t.float32}
    if device.type == "mps":
        del formats["C"]  # Apple's graphics cards have no float64
    silent_in = {name: silent_in_format(dtype) for name, dtype in formats.items()}
    
    all_photos = PHOTO_STEP == 1
    if all_photos:
        assert (len(photos), len(images)) == (123, 92), (
            f"The quiz uses 123 photos, of which CLIP names 92 right. This run used {len(photos)} and CLIP named {len(images)} right."
        )
    else:
        print(f"The key is for the 92 photos that CLIP names right when it gets all 123. You used {len(images)}, so compare the pattern: there are no letters here.")
    for name, values in runs.items():
        print(f"{name}: {values}" + (f" -> {[letter(value, EDGES[name]) for value in values]}" if all_photos else ""))
    red_share = costs["the line's best step"].view(3, -1).sum(1)[0] / costs["the line's best step"].sum()
    print(f"    Q2: on the boat, the red values hold {red_share:.0%} of the straight-line sum")
    print(f"    Q3: your band allows between {certain} and {possible} photos")
    print(f"    Q4: the vote names {(names_10 == photos.labels).sum()} of {len(photos)} right, and the largest radius is {radii_10.max():.3f}")
    print(f"Q5: {silent_in}")
    if all_photos:
        for name, values in runs.items():
            assert {letter(value, EDGES[name]) for value in values} == {quiz.questions[name].key}, name
        if len(silent_in) == 3:  # every pair in the same order, however the tie is written
            ranking = Ranking.from_values(silent_in, eps=5)
            assert ranking.grade(quiz.questions["Q5"].key_text)[0] == ranking.out_of, "Q5"
        print("The key matches these runs." if len(silent_in) == 3 else "The key matches these runs. Q5 wasn't checked: this device has no float64.")
    if t.cuda.is_available():
        print(f"Peak GPU memory in this notebook: {t.cuda.max_memory_reserved() / 2**20:,.0f} MiB")
    KNOWN = {
        "Q1": [("own", survives.sum().item()), ("shuffled", round(curves["own change, pixels shuffled"][SIZES.index(1)] * len(images)))],
        "Q2": [("all colours", survives.sum().item())],
        "Q3": [("x15", silent.sum(0)[SCALES.index(15)].item()), ("x30", silent.sum(0)[SCALES.index(30)].item())],
        "Q4": [("noise 0.25", covered.sum().item())],
    }
    FORMATS = {"A": "A: bfloat16", "B": "B: float32", "C": "C: float64"}
    utils.plot_quiz_runs(
        {name: values[0] for name, values in runs.items()}, EDGES if all_photos else {}, KNOWN, {FORMATS[k]: silent_in[k] for k in sorted(silent_in)},
        {name: f"photos, of {len(photos) if name == 'Q4' else len(images)}" for name in runs},
    )

# %%

def change_in_patches(
    clean: Float[Tensor, "states photos tokens d"], changed: Float[Tensor, "states photos tokens d"]
) -> Float[Tensor, "states photos"]:
    """How large the change is in the patches, as a share of the clean state's length."""
    difference = (changed - clean)[:, :, 1:].norm(dim=-1)
    return (difference / clean[:, :, 1:].norm(dim=-1)).mean(-1)


if MAIN:
    tests.test_change_in_patches(change_in_patches)

# %%

if MAIN:
    signs = make_controls(images, attacked, EPS, t.Generator().manual_seed(0))["random signs"]
    clean_states = utils.states_of(clip, images)
    states = {
        "own change": utils.states_of(clip, attacked),
        "another photo's change": utils.states_of(clip, borrowed),
        "random signs": utils.states_of(clip, signs),
    }
    changes = {name: change_in_patches(clean_states, s) for name, s in states.items()}
    print("after block".ljust(26) + "".join(f"{b:>6}" for b in ["in", *range(1, 13)]))
    for name, values in changes.items():
        print(name.ljust(26) + "".join(f"{v:6.2f}" for v in values.mean(1)))
    OTHER = "another photo's change"
    print(f"\nown change / another photo's change, geometric mean over {len(images)} photos")
    for block in (0, 2, 4, 6, 8, 10, 12):
        print(f"  after block {block:>2}   {utils.ratio_text(changes['own change'][block], changes[OTHER][block])}")
    utils.plot_change_by_block(changes, "How large the change is inside CLIP")

# %%

def match_length(
    other: Float[Tensor, "photos tokens d"], own: Float[Tensor, "photos tokens d"]
) -> Float[Tensor, "photos tokens d"]:
    """`other`, with every token brought to the length of `own` at the same token."""
    return other * own.norm(dim=-1, keepdim=True) / other.norm(dim=-1, keepdim=True).clamp_min(1e-9)

# %%

if MAIN:
    own = states["own change"] - clean_states
    other = states["another photo's change"] - clean_states
    noise = t.randn(own.shape, generator=t.Generator().manual_seed(0))
    print("Wrong answers when CLIP goes on from the clean state plus a difference of the same length:\n")
    print("after block".ljust(14) + "own change".rjust(26) + "another photo's change".rjust(26) + "random direction".rjust(26))
    for block in (0, 2, 4, 6, 8, 10, 12):
        row = f"{block:<14}"
        for difference in (own[block], match_length(other[block], own[block]), match_length(noise[block], own[block])):
            answers = utils.scores_from(clip, clean_states[block] + difference, block).argmax(-1)
            row += utils.count_text(answers != labels, short=True).rjust(26)
        print(row)

# %%

if MAIN:
    siglip = utils.load_model(photos.names, device, kind="SigLIP")
    siglip_scores = functools.partial(clip_scores, siglip)
    both_right = utils.still_right(siglip_scores, images, labels, batch_size=16)
    x, y = images[both_right], labels[both_right]
    print(f"SigLIP names {both_right.sum()} of CLIP's {len(images)} photos right. Of these, still right:\n")
    print("size (1/255)".ljust(14) + "CLIP, own attack".rjust(20) + "SigLIP, CLIP's change".rjust(24) + "SigLIP, shuffled".rjust(20))
    for size in (1, 4, 16):
        for_clip = utils.in_batches(many_steps, plain_scores, x, y, size / 255)
        shuffled = make_controls(x, for_clip, size / 255, t.Generator().manual_seed(0))["own change, pixels shuffled"]
        row = [utils.still_right(plain_scores, for_clip, y), *[utils.still_right(siglip_scores, c, y, batch_size=16) for c in (for_clip, shuffled)]]
        print(f"{size:<14}{row[0].sum():>20}{row[1].sum():>24}{row[2].sum():>20}")
    del siglip

# %%
