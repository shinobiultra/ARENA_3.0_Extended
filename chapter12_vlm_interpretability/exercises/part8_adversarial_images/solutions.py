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
    photos = utils.load_photos(device, every=3 if device.type == "cpu" else 1)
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
    
    EXAMPLE = good.find(104619)
    shown = [EXAMPLE, *[good.find(i) for i in (183500, 249025, 64495, 87875, 204329)]]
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
    _, gradient = pixel_gradient(plain_scores, images[here], labels[here], loss_fn=lambda scores, labels: -margin(scores, labels))
    terms = EPS * gradient.flatten().cpu()  # how much each value can take off the margin
    coin = 2 * t.randint(0, 2, terms.shape, generator=t.Generator().manual_seed(1)) - 1
    own_sum, coin_sum = terms.abs().cumsum(0), (coin * terms).cumsum(0)
    utils.plot_running_sum(own_sum, coin_sum, margins[EXAMPLE].item(), "Tiny terms add up when their signs agree")
    
    one_step_margin = margin(plain_scores(one_step(plain_scores, images[here], labels[here], EPS)), labels[here]).item()
    print(f"margin of the photo:                      {margins[EXAMPLE]:6.2f}")
    print(f"the straight line says one step costs:    {own_sum[-1]:6.2f}")
    print(f"one step really costs:                    {margins[EXAMPLE] - one_step_margin:6.2f}")
    print(f"the straight line says coin flips change: {coin_sum[-1]:6.2f}")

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
    copies = images.clone() if start is None else (images + start).clamp(0, 1)
    best, best_loss = images.clone(), t.full((len(images),), -t.inf, device=images.device)
    for _ in range(steps + 1):  # the last round only measures the last copies
        loss, gradient = pixel_gradient(scores_fn, copies, labels, loss_fn)
        better = loss >= best_loss
        best[better], best_loss[better] = copies[better], loss[better]
        change = copies + step_size * gradient.sign() - images
        copies = (images + change.clamp(-eps, eps)).clamp(0, 1)
    return best


if MAIN:
    tests.test_many_steps(many_steps)

# %%

if MAIN:
    print(f"Practice photos still named right, of {len(practice)}, at 1/255:")
    print("step size    " + "".join(f"{f'{steps} steps':>10}" for steps in (5, 10, 20)))
    for parts in (8, 4, 2, 1):
        row = []
        for steps in (5, 10, 20):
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
    """Copies with changes of the same size as the attack's, but without the match between change and photo."""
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
    PHOTO, NAME, SIZE, STEPS = EXAMPLE, "toaster", 1, 40  # change these
    
    target = t.tensor([good.names.index(NAME)], device=device)
    aim = lambda scores, labels: -F.cross_entropy(scores, target.expand(len(scores)), reduction="none")
    one = slice(PHOTO, PHOTO + 1)
    aimed = many_steps(plain_scores, images[one], labels[one], SIZE / 255, steps=STEPS, loss_fn=aim)[0]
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
    utils.plot_size_curves(both, SIZES, len(images), "The same attack, with and without the extra line", {"protected CLIP": {"color": utils.BLUE}})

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
    for i in range(8):
        lead = 100 * margin(plain_scores(practice.pixels[i : i + 1]), practice.labels[i : i + 1]).item()
        print(f"{i:>5}  {lead:18.0f}  {loss[i]:8.1e}  {gradient[i].abs().max():.1e}")
    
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
    found = your_attack(protected_scores, images[here], labels[here], EPS)
    way = t.linspace(0, 1, 81, device=device)
    walk = images[here] + way[:, None, None, None] * (found - images[here])
    same_label = labels[here].expand(len(walk))
    plain, protected = utils.scores_of(plain_scores, walk), utils.scores_of(protected_scores, walk)
    utils.plot_walk(way, margin(plain, same_label), cross_entropy(plain, same_label), cross_entropy(protected, same_label))

# %%

if MAIN:
    for m in [4, 50, 80, 95, 103, 104, 400]:
        print(f"margin {m:>3}:  e^-{m:<3} is 10^{-m / math.log(10):<7.1f} and float32 stores {np.float32(math.exp(-m)):.1e}")

# %%

def edge_band(scale: float) -> tuple[float, float]:
    """The margins at which e^-(scale * margin) stops being a normal float32 number, and at which it becomes 0."""
    return 126 * math.log(2) / scale, 149 * math.log(2) / scale


def no_gradient(scores_fn: Callable, images: Float[Tensor, "batch 3 h w"], labels: Int[Tensor, "batch"]) -> Bool[Tensor, "batch"]:
    """For each image: is the gradient of the cross-entropy exactly 0 at every pixel value?"""
    _, gradient = pixel_gradient(scores_fn, images, labels)
    return (gradient == 0).flatten(1).all(1)


if MAIN:
    tests.test_edge_band(edge_band)
    tests.test_no_gradient(no_gradient)

# %%

if MAIN:
    SCALES = [1, 3, 10, 15, 30, 50, 100]
    survive = {"many_steps": [], "your_attack": []}
    silent = []
    for scale in tqdm(SCALES, leave=False):
        scaled = lambda x: scale * plain_scores(x)
        silent.append(t.cat([no_gradient(scaled, x, y) for x, y in zip(images.split(32), labels.split(32))]))
        for name, attack in {"many_steps": many_steps, "your_attack": your_attack}.items():
            survive[name].append(utils.still_right(scaled, utils.in_batches(attack, scaled, images, labels, EPS), labels))
    silent = t.stack(silent, 1).cpu()  # shape (photos, scales)
    survive = {name: t.stack(columns, 1).cpu() for name, columns in survive.items()}
    bands = [edge_band(scale) for scale in SCALES]
    
    print("scale".ljust(36) + "".join(f"{s:>6}" for s in SCALES))
    print("gradient exactly 0".ljust(36) + "".join(f"{k:>6}" for k in silent.sum(0).tolist()))
    for name, grid in survive.items():
        print(f"still named right, {name}".ljust(36) + "".join(f"{k:>6}" for k in grid.sum(0).tolist()))
    m = margins.cpu()[:, None]
    low, high = t.tensor(bands).T
    print(f"\nmargins below the band: {(m < low).sum()} cases, {(silent & (m < low)).sum()} without a gradient")
    print(f"margins above the band: {(m > high).sum()} cases, {(~silent & (m > high)).sum()} with a gradient")
    print(f"inside the band:        {((m >= low) & (m <= high)).sum()} cases, {(silent & (m >= low) & (m <= high)).sum()} without a gradient")
    utils.plot_grids(survive, silent, margins.cpu(), SCALES, bands)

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
    votes = noisy_votes(plain_scores, images[EXAMPLE], SIGMA, SECOND, vote_generator)
    print(f"{SECOND} votes on the example photo ({good.names[labels[EXAMPLE]]}):", {good.names[k]: votes[k].item() for k in votes.argsort(descending=True)[:4].tolist() if votes[k] > 0})
    
    noisy = images[EXAMPLE] + SIGMA * t.randn((3, *images.shape[1:]), generator=vote_generator, device=device)
    answers = utils.scores_of(plain_scores, noisy).argmax(-1).tolist()
    utils.show_pixels([images[EXAMPLE], *noisy], ["the photo", *[f"a noisy copy\nCLIP says: {good.names[k]}" for k in answers]], good.credit(EXAMPLE), "What the voters see")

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
    results = []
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
    ten_step_length = (attacked - images).flatten(1).norm(dim=1).median().item()
    print(f"\nLength of a change that moves every value by 0.31/255: {lengths['0.31/255']:.3f}, by 1/255: {lengths['1/255']:.3f}")
    print(f"Median length of your ten-step changes in Part 1:      {ten_step_length:.3f}")
    print(f"Largest radius of all {len(photos)} photos:                      {radii.max():.3f}")
    utils.plot_radii(radii[vote_right], len(photos), {"every value by 0.31/255": lengths["0.31/255"], "ten steps (Part 1)": ten_step_length, "every value by 1/255": lengths["1/255"]})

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
    covered = radii >= lengths["0.31/255"]
    x, vote_before = photos.pixels[covered], vote_names[covered]
    plain_before = utils.scores_of(plain_scores, x).argmax(-1)
    VOTE_SIZES = [0.1, 0.2, 0.31, 0.5, 1, 2, 4]
    
    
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
        (answer_a, share_a), (answer_b, share_b) = vote_answers(for_clip), vote_answers(for_vote)
        kept["plain CLIP"].append(utils.still_right(plain_scores, for_clip, plain_before))
        kept["the vote"].append((answer_a == vote_before) & (answer_b == vote_before))
        lowest = min(share_a.min().item(), share_b.min().item())
        print(f"{size:>12g}{kept['plain CLIP'][-1].sum():>19}{kept['the vote'][-1].sum():>17}{lowest:>29.0%}")
    utils.plot_promise(kept, VOTE_SIZES, SIGMA * norm.ppf(0.001 ** (1 / SECOND)) * 255 / math.sqrt(images[0].numel()))

# %%
