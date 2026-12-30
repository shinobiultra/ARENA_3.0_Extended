# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "A Change Too Small to See", "icon": "1-circle-fill", "subtitle": "(35%)"},
    {"title": "One Line to Protect CLIP", "icon": "2-circle-fill", "subtitle": "(35%)"},
    {"title": "A Promise You Can Prove", "icon": "3-circle-fill", "subtitle": "(30%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": ""},
    {"title": "Bonus", "icon": "star", "subtitle": ""},
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [12.8] Adversarial Images
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<img src="https://raw.githubusercontent.com/info-arena/ARENA_img/main/misc/headers/header-14-1.png" width="350">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# Introduction
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Here is one photo, twice. In the second copy every pixel has moved by at most one step of brightness, the smallest change an 8-bit image can hold. We can't see it. Can CLIP?

<img src="media/opener.png" width="620">

Perhaps CLIP can't either. Perhaps any change that small confuses it. Or perhaps nearly all such changes do nothing, and a few chosen ones change its answer.

You'll build the change yourself and find out. Then you'll add one line to protect CLIP, attack again, and decide whether the line does its job. At the end you'll build a classifier that comes
with a promise, and try to break the promise with everything you have.

Changes like this are called **adversarial**: made on purpose to give a model the wrong idea. They matter for safety, because CLIP is the eye of many larger systems. They matter just as much
for interpretability. If a photo and its copy look the same to us and different to the model, the model is using something we aren't seeing, and any story we tell about "what CLIP looks at" has
to survive that.

We use CLIP ViT-B/32 as in [12.1](../part1_clip_siglip/12.1_CLIP_and_SigLIP_from_Scratch_exercises.ipynb). It scores a photo against 80 captions and the highest score wins. Nothing is trained in this lesson. We only change our copies of openly licensed COCO photos, on our own machine.

**In this section you will:**

- build two attacks on CLIP's answer, and compare them with changes of the same size that should do nothing;
- put one line in front of CLIP's answer to protect it, and decide with your own experiment whether it does;
- draw one figure that explains the outcome photo by photo;
- build a classifier that votes under noise, and work out how large a change it is guaranteed to withstand.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [[12.1] CLIP and SigLIP from Scratch](../part1_clip_siglip/12.1_CLIP_and_SigLIP_from_Scratch_exercises.ipynb).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ A Change Too Small to See

You'll turn CLIP into a classifier you can differentiate down to the pixels, and use the gradient to look for the change that hurts it most. Then you'll compare that change with others of
exactly the same size.

> ##### Learning Objectives
>
> - Implement zero-shot CLIP as a function of raw pixels
> - Implement a one-step and a many-step gradient attack that stay within a size limit
> - Understand why many tiny changes can add up, using one sum and a coin
> - Implement controls of the same size, and measure how accuracy depends on the size of the change

### 2️⃣ One Line to Protect CLIP

You'll add one line to protect CLIP, predict what it does to your attack, and measure it. Then comes the longest exercise of the lesson: decide whether the line protects CLIP, and back your
verdict with an experiment of your own.

> ##### Learning Objectives
>
> - Compare a classifier with and without a defence, on the same photos and the same attack
> - Decide with an experiment of your own whether a defence works, and say what the verdict rests on
> - Predict, photo by photo, where the outcome changes, and check the prediction against a full grid

### 3️⃣ A Promise You Can Prove

Is there a classifier for which we can say something about *every* change up to a certain size? You'll build one, measure how many photos get such a guarantee, and test it.

> ##### Learning Objectives
>
> - Implement a classifier that takes a vote over noisy copies of a photo
> - Turn a vote into a lower bound, and the bound into a guaranteed radius
> - Understand exactly what the guarantee covers, and what it doesn't
> - Attack the vote inside the guaranteed radius

### 🎯 Held-out Quiz

You'll predict the outcome of experiments you haven't seen, from the results you've measured.

> ##### Learning Objectives
>
> - Predict what a change to the attack, the arithmetic or the noise does
> - Name the result each prediction rests on

### ☆ Bonus

One more exercise follows a change through CLIP's 12 blocks. Then: whether changes made for CLIP also fool SigLIP, two papers with a question, what this lesson doesn't show, and further reading.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

On a laptop graphics card the whole notebook takes 6 to 16 minutes, depending on what else uses the card, and it needs about 4.5 GB of the card's memory. A third of the time goes into one cell in Part 3.

Without a graphics card the notebook uses 27 of the 123 photos, and CLIP names 23 of those right. Every number in the text is for all 123 photos and the 92 that CLIP names right, so yours will differ and your intervals will be wider. The whole notebook then computes for about 48 minutes, measured with 8 threads on a busy laptop:
2.5 minutes for Part 1, 16 for Part 2, 21.5 for Part 3, 7 for the key of the quiz and 1 for the bonus. One cell in Part 3, the attack on the vote, takes 17 of these minutes alone. Start it, and read on or take a break.

The first run downloads the photos (about 20 MB) and CLIP (0.6 GB). The bonus adds SigLIP (0.8 GB).
'''

# ! CELL TYPE: code
# ! FILTERS: [~]
# ! TAGS: []

from IPython import get_ipython

ipython = get_ipython()
ipython.run_line_magic("load_ext", "autoreload")
ipython.run_line_magic("autoreload", "2")

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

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

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ A Change Too Small to See
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The photos and the classifier

We use 123 photos from COCO's 2017 validation set, all under open licences. In each, one object stands out: it covers 8% to 30% of the picture, and nothing else covers more than a third of
its area. That object's name, one of COCO's 80, is the photo's label.

The photos shown are by the people named under each figure, under [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) or [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/). We cropped them, and the attacked
and noisy copies are altered versions; those of the giraffe and the vase stay under CC BY-SA 2.0.

A photo is a tensor of shape `(3, 224, 224)`: a red, a green and a blue value for each of 224 × 224 pixels. That's 150,528 numbers, each between 0 (dark) and 1 (bright). An 8-bit image file
stores each number as a whole number from 0 to 255, so the smallest step it can hold is 1/255.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

PHOTO_STEP = 6 if device.type == "cpu" else 1
photos = utils.load_photos(device, every=PHOTO_STEP)
clip = utils.load_model(photos.names, device)

print(f"{len(photos)} photos of shape {tuple(photos.pixels.shape[1:])}, {photos.pixels[0].numel():,} numbers each")
print(f"{len(photos.names)} names, {len(set(photos.labels.tolist()))} of them occur as labels")
print(f"CLIP's embeddings have {clip.text_emb.shape[1]} dimensions, and its output scale is {clip.scale:.1f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">123 photos of shape (3, 224, 224), 150,528 numbers each
80 names, 43 of them occur as labels
CLIP's embeddings have 512 dimensions, and its output scale is 100.0</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `clip_scores` and `margin`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

In [12.1](../part1_clip_siglip/12.1_CLIP_and_SigLIP_from_Scratch_exercises.ipynb) you classified a photo by comparing it with a caption for every name. We need the same classifier as one function of the **raw pixels**, from 0 to 1, so that we can ask later how the
scores react when a pixel changes.

`clip_scores(clip, images)` takes images of shape `(batch, 3, 224, 224)` and returns scores of shape `(batch, 80)`:

- CLIP was trained on normalised pixels, `(pixels - clip.mean) / clip.std`. Do this inside the function.
- `clip.embed(x)` turns normalised images into image embeddings, shape `(batch, d_embed)`. They don't have unit length yet.
- `clip.text_emb`, shape `(80, d_embed)`, holds the captions' embeddings, already at unit length.
- A score is `clip.scale` (100) times the cosine similarity of image and caption.

`margin(scores, labels)` returns one number per image: the score of the right name minus the highest score of any **other** name. It's positive when CLIP is right, and it says by how much.

<details>
<summary>Hint - the best other name</summary>

`scores.scatter(1, labels[:, None], value)` returns a copy of `scores` with `value` written into each row's right name. Which value can never be the maximum?
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def clip_scores(clip: utils.ImageModel, images: Float[Tensor, "batch 3 224 224"]) -> Float[Tensor, "batch names"]:
    """CLIP's score for every name, as a differentiable function of pixel values from 0 to 1."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    embeddings = clip.embed((images - clip.mean) / clip.std)
    return clip.scale * F.normalize(embeddings, dim=-1) @ clip.text_emb.T
    # END SOLUTION


def margin(scores: Float[Tensor, "batch names"], labels: Int[Tensor, "batch"]) -> Float[Tensor, "batch"]:
    """Score of the right name minus the best score of any other name."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    right = scores.gather(1, labels[:, None])[:, 0]
    best_other = scores.scatter(1, labels[:, None], -t.inf).amax(1)
    return right - best_other
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_clip_scores(clip_scores)
    tests.test_margin(margin)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now we can see where CLIP starts. An attack can only take away a right answer, so from here on we work with the photos CLIP names right, and count how many stay right.

We also split them in two, every other photo each: **practice** photos, on which you try things and choose settings, and **held-out** photos, on which you check the result once it's chosen.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/photos.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">CLIP names  92 of 123 ( 75%, interval 66% to 82%) right
46 practice photos and 46 held-out photos
Margins, in points of CLIP's score: smallest 0.10, median 4.05, largest 8.56</pre>

</details>

The interval is the range of true shares that fits this count, at 95%. We'll print it with every count.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Which change?

Suppose we may move each of a photo's 150,528 numbers by at most `eps` = 1/255. Which way should each one go?

When you train a model, the gradient of the loss tells you how to change the *weights* so that the loss goes down. Here the weights stay fixed. We ask for the gradient of the same loss with
respect to the *pixels*, and we go up: we want CLIP to do worse.

The gradient gives one number for each pixel value: how much the loss rises when that value rises a little. If we may only move each value by `eps`, the size of that number doesn't matter for
the choice. We always use the whole `eps`, up where the gradient is positive and down where it's negative:

$$
x' = x + \epsilon \cdot \operatorname{sign}\left(\nabla_x \, \text{loss}(x)\right)
$$

This is the **fast gradient sign method** (Goodfellow et al., 2014). Its natural control is a change of exactly the same size whose signs come from a coin.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `pixel_gradient`, `one_step` and `random_signs`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

All attacks in this lesson take the classifier as an argument, `scores_fn(images) -> scores`, so that you can attack other classifiers with the same code.

- `pixel_gradient(scores_fn, images, labels, loss_fn)` returns two things: the loss of each image, shape `(batch,)`, and the gradient with respect to the pixels, in the images' shape.
  `loss_fn(scores, labels)` returns one loss per image; the default is the usual cross-entropy. To get all gradients in one backward pass, differentiate the **sum** of the losses:
  image 3 only appears in loss 3, so its gradient is the same as if it were alone. Return tensors that no longer need gradients, and leave `images` as it was.
- `one_step(scores_fn, images, labels, eps)` moves every value by `eps` in the direction that raises the loss.
- `random_signs(images, eps, generator)` moves every value by `eps`, up or down with equal chance, independently for every value. Take the randomness from `generator` (it lives on the CPU).

Pixel values can't leave the range from 0 to 1, so clip both results to it.

<details>
<summary>Hint - the gradient with respect to an input</summary>

Autograd tracks whatever has `requires_grad`. The weights don't have it here. Which tensor should? And does `images` belong to you, or to the caller?
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def cross_entropy(scores: Float[Tensor, "batch names"], labels: Int[Tensor, "batch"]) -> Float[Tensor, "batch"]:
    """The usual classification loss, one number per image."""
    return F.cross_entropy(scores, labels, reduction="none")


def pixel_gradient(
    scores_fn: Callable, images: Float[Tensor, "batch 3 h w"], labels: Int[Tensor, "batch"], loss_fn: Callable = cross_entropy
) -> tuple[Float[Tensor, "batch"], Float[Tensor, "batch 3 h w"]]:
    """The loss of each image, and its gradient with respect to the pixels."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    images = images.detach().clone().requires_grad_()
    loss = loss_fn(scores_fn(images), labels)
    (gradient,) = t.autograd.grad(loss.sum(), images)
    return loss.detach(), gradient
    # END SOLUTION


def one_step(
    scores_fn: Callable, images: Float[Tensor, "batch 3 h w"], labels: Int[Tensor, "batch"], eps: float
) -> Float[Tensor, "batch 3 h w"]:
    """Move every pixel value by eps in the direction that raises the loss."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    _, gradient = pixel_gradient(scores_fn, images, labels)
    return (images + eps * gradient.sign()).clamp(0, 1)
    # END SOLUTION


def random_signs(images: Float[Tensor, "batch 3 h w"], eps: float, generator: t.Generator) -> Float[Tensor, "batch 3 h w"]:
    """Move every pixel value by eps, up or down as a coin says."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    signs = 2 * t.randint(0, 2, images.shape, generator=generator) - 1
    return (images + eps * signs.to(images.device)).clamp(0, 1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_pixel_gradient(pixel_gradient)
    tests.test_one_step(one_step)
    tests.test_random_signs(random_signs)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** below, our example photo gets both changes at `eps` = 1/255. Does one step of the gradient's signs change CLIP's answer? Do the random signs?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

EPS = 1 / 255
generator = t.Generator().manual_seed(0)
here = slice(EXAMPLE, EXAMPLE + 1)
copies = {
    "random signs": random_signs(images[here], EPS, generator)[0],
    "one step": one_step(plain_scores, images[here], labels[here], EPS)[0],
}
utils.show_attack(good, EXAMPLE, copies, plain_scores, "One photo, two changes of the same size")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/one_step.png" width="760">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
One photo is an anecdote. Here are all of them:
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

noisy_copies = random_signs(images, EPS, generator)
one_step_copies = utils.in_batches(one_step, plain_scores, images, labels, EPS)
print("Still named right after a change of 1/255 per value:")
print(f"  random signs  {utils.count_text(utils.still_right(plain_scores, noisy_copies, labels))}")
print(f"  one step      {utils.count_text(utils.still_right(plain_scores, one_step_copies, labels))}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Still named right after a change of 1/255 per value:
  random signs   90 of 92 ( 98%, interval 92% to 100%)
  one step       56 of 92 ( 61%, interval 50% to 71%)</pre>

</details>

##### Question - what do the two rows tell you about CLIP, and what do they not tell you?

<details>
<summary>Answer</summary>

CLIP isn't confused by small changes as such. With random signs nearly every photo keeps its name. A few changes of the same size do confuse it, and one look at the gradient finds such a change
for 36 of the 92 photos.

They don't tell you that the other 56 photos are safe. One step may simply be a poor way to use the 1/255 we're allowed.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Why do tiny changes add up?

Each value moves by 1/255, and no single one matters. How can they matter together?

Start with a toy. You take 150,528 steps of one millimetre. If all steps go the same way, you end up 150 metres from the start. If a coin decides each step, forward or back, the steps mostly
cancel: you typically end up √150,528 ≈ 388 steps away, which is 39 centimetres.

Now the photo. For a very small change $\delta$ the margin moves along a straight line, which is what a gradient means:

$$
\text{margin}(x + \delta) \approx \text{margin}(x) + \sum_{i=1}^{150{,}528} g_i \, \delta_i
$$

where $g_i$ is the gradient of the margin with respect to pixel value $i$. With $\delta_i = \pm\epsilon$, every pixel value adds or removes $\epsilon |g_i|$.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the largest sum (no code)

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Use the straight-line formula above. Every $\delta_i$ must lie between $-\epsilon$ and $\epsilon$.

1. Which $\delta$ lowers the margin most, and by how much?
2. If the signs come from a coin, what is the sum on average, and how large is it typically?
3. Suppose all $|g_i|$ are equal. How many times more does the best $\delta$ achieve than the typical random one? How does that number change if the photo has 100 times more pixels?

<details>
<summary>Answer</summary>

1. Each term can be made as negative as possible on its own: $\delta_i = -\epsilon \operatorname{sign}(g_i)$. The margin falls by $\epsilon \sum_i |g_i|$. That's a one-step attack on the margin. (`one_step` climbs the cross-entropy,
   which looks at all 80 names and not only at the best rival, so some of its signs differ.)
2. Zero on average, because each term is as often positive as negative. Its typical size (standard deviation) is $\epsilon \sqrt{\sum_i g_i^2}$: independent terms add up in their squares.
3. With $|g_i| = g$ for all $n$ values, the best change gives $\epsilon g n$ and the coin gives $\epsilon g \sqrt{n}$. The ratio is $\sqrt{n}$, which is 388 for our photos. With 100 times more pixels
   it's 10 times larger. More pixels help the attacker, although each pixel changes as little as before.
</details>

**Make a prediction first:** the next cell takes two steps of 1/255 from our example photo: the one that the straight line calls best, in short "the line's best step", and one with coin flips. It adds up what the straight line says each of them takes off the margin, value by value, and draws the margin
itself as a dashed line. Will the first sum reach it? Will it be just enough, or far more than enough? Then the cell measures what the steps really take off, your `one_step` included.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/running_sum.png" width="760">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">The boat's margin: 6.13. Taken off by one step of 1/255:
                            the line's best step              one_step            coin flips
the straight line says                     21.24                 13.23                 -0.08
the step really takes                       2.40                  6.52                  0.21
(typical size of a sum with coin flips: 0.12)

All 92 photos, a step of a quarter of 1/255. Cosine between the gradient before and after it, median photo:
  the line's best step    0.04
  coin flips              0.95</pre>

</details>

##### Question - the straight line promises much more than the step delivers. Where does the rest go, and what would you do about it?

<details>
<summary>Answer</summary>

The straight line is only right very close to the photo. At 1/255 it even gets the order wrong: on the boat, `one_step` takes off more than the line's best step.

The last two rows show how quickly the line goes out of date. After only a quarter of the line's best step, the new gradient has almost nothing in common with the old one (a cosine of 0.04). The direction that was best at the photo is
used up. A step of the same size with coin flips leaves the gradient nearly as it was (0.95).

So take smaller steps, and measure the gradient again after each one. That's the next exercise.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Many small steps

The next attack takes several smaller steps and measures the gradient again before each of them. One rule keeps this honest. The size limit counts from the **original** photo, however many steps we take. After each step we push every value that has moved too far back to the edge of its
range, from `original - eps` to `original + eps`. The literature calls this **projected gradient descent**, PGD (Madry et al., 2017); ours goes uphill.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `many_steps`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20-25 minutes on this exercise.
> ```

`many_steps` starts from the photos themselves. If `start` is given, it starts from `images + start`, with the same limits as every later copy: within `eps` of the photo and between 0 and 1. Then it repeats `steps` times:

- measure the loss and the gradient at the current copies,
- move every value by `step_size` in the direction of the gradient's sign,
- bring every value back to within `eps` of the original photo, and into the range from 0 to 1.

A step can also make things worse. So return, for each photo, the copy with the **highest loss** of all the copies you visited, including the start and the last one. If several are equally good, keep the
latest.

<details>
<summary>Hint - staying within the limit</summary>

Which tensor should the change be measured from: `images`, or the copies before this step?
</details>

<details>
<summary>Hint - keeping the best copy</summary>

Keep two tensors: the best copies so far and their losses. A boolean mask, `better`, and `t.where` let you update only the photos that improved. The copies after the last step need a loss as well.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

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
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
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
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_many_steps(many_steps)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
How large should a step be, and how many do we need? We choose on the practice photos. (Without a graphics card, the table is smaller and takes about half a minute.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

print(f"Practice photos still named right, of {len(practice)}, at 1/255:")
step_counts, fractions = ((5, 10), (8, 4, 1)) if device.type == "cpu" else ((5, 10, 20), (8, 4, 2, 1))
print("step size    " + "".join(f"{f'{steps} steps':>10}" for steps in step_counts))
for parts in fractions:
    row = []
    for steps in tqdm(step_counts, leave=False):
        attacked = utils.in_batches(many_steps, plain_scores, practice.pixels, practice.labels, EPS, steps=steps, step_size=EPS / parts)
        row.append(utils.still_right(plain_scores, attacked, practice.labels).sum().item())
    print(f"  eps / {parts}    " + "".join(f"{k:>10}" for k in row))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Practice photos still named right, of 46, at 1/255:
step size       5 steps  10 steps  20 steps
  eps / 8            12         1         0
  eps / 4             2         0         0
  eps / 2             1         0         0
  eps / 1             3         3         4</pre>

</details>

Five steps of `eps / 8` can't even reach the edge of the allowed range. Steps of the full `eps` are coarse: a value can only sit at the photo's own value or at one of the two edges. In between, the choice hardly matters. We take
ten steps of `eps / 4`, the defaults of `many_steps`, from here on.

Now the check on photos that had no part in that choice, and our example photo again.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

attacked = utils.in_batches(many_steps, plain_scores, images, labels, EPS)
survives = utils.still_right(plain_scores, attacked, labels)
print("Still named right after ten steps at 1/255:")
print(f"  practice photos  {utils.count_text(survives[is_practice])}")
print(f"  held-out photos  {utils.count_text(survives[~is_practice])}")

utils.show_attack(good, EXAMPLE, {"one step": copies["one step"], "ten steps": attacked[EXAMPLE]}, plain_scores, "The same limit, used better")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/ten_steps.png" width="760">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Still named right after ten steps at 1/255:
  practice photos    0 of 46 (  0%, interval 0% to 8%)
  held-out photos    2 of 46 (  4%, interval 1% to 15%)</pre>

</details>

The limit is the same as for one step, 1/255, and now CLIP loses 90 of 92 photos. It's certain that the boat is an elephant, and we still can't see any difference.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Is it the size or the direction?

Random signs are a first control, but our ten-step change differs from them in more than its signs: its values aren't all the same size, and red, green and blue may move together. Stricter
controls keep more of the change as it is.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `make_controls`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

`make_controls(images, attacked, eps, generator)` gets a batch of photos and their attacked copies. It returns a dictionary with three other sets of copies, all clipped to 0..1:

- `"random signs"`: your `random_signs`, with the same `eps`.
- `"own change, pixels shuffled"`: the photo's own change, `attacked - images`, with its 224 × 224 positions put in a random order. The three colour values of a position travel together, so use one
  permutation for all three channels. One permutation for the whole batch is fine.
- `"another photo's change"`: photo `i` gets the change that was made for photo `i + 1`, and the last photo gets the first one's.

<details>
<summary>Hint - one permutation for three channels</summary>

`changes.flatten(2)` has shape `(batch, 3, 224 * 224)`. Which axis should the permutation index?
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def make_controls(
    images: Float[Tensor, "batch 3 h w"], attacked: Float[Tensor, "batch 3 h w"], eps: float, generator: t.Generator
) -> dict[str, Float[Tensor, "batch 3 h w"]]:
    """Three other sets of changed copies, to compare with the attack's."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    changes = attacked - images
    order = t.randperm(images[0, 0].numel(), generator=generator).to(images.device)
    shuffled = changes.flatten(2)[:, :, order].view_as(changes)
    return {
        "random signs": random_signs(images, eps, generator),
        "own change, pixels shuffled": (images + shuffled).clamp(0, 1),
        "another photo's change": (images + changes.roll(-1, 0)).clamp(0, 1),
    }
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_make_controls(make_controls)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** you now have 92 photos and 92 changes. Each change was made for one photo, and nearly all of them fool CLIP there. Now give every change, exactly as it is, to the next photo. How
many of the 92 photos will CLIP still name right? Write down a number.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

borrowed = make_controls(images, attacked, EPS, t.Generator().manual_seed(0))["another photo's change"]
print("Still named right at 1/255:")
print(f"  every photo with its own change             {utils.count_text(survives)}")
print(f"  every photo with the next photo's change    {utils.count_text(utils.still_right(plain_scores, borrowed, labels))}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Still named right at 1/255:
  every photo with its own change               2 of 92 (  2%, interval 0% to 8%)
  every photo with the next photo's change     89 of 92 ( 97%, interval 91% to 99%)</pre>

</details>

##### Question - these are the same 92 changes in both rows. What does the second row rule out?

<details>
<summary>Answer</summary>

It rules out that these changes are bad for CLIP as such. They're the same 92 changes in both rows (up to values cut off at 0 or 1), with the same limit and the same patterns, all made by a complete attack. On the photo it was made for,
nearly every change succeeds. One photo further, almost none does.

So CLIP doesn't break under any change of this size, nor under anything that looks like an attack. What counts is the match between the change and the photo.
</details>

One size isn't the whole story. `size_curve` runs the attack and all three controls at several sizes and returns, for each, the share of photos still named right.

**Make a prediction first:** sketch the four curves, for sizes from 1/16 of a step to 8 steps of 1/255. At which size will random signs have cost CLIP half of its right answers? Will the other photo's change ever
do more damage than random signs? (Without a graphics card, the curves take about 2 minutes.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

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


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

SIZES = [1 / 16, 1 / 8, 1 / 4, 1 / 2, 1, 2, 4, 8]
curves = size_curve(plain_scores, images, labels, SIZES)
print("size (1/255)".ljust(30) + "".join(f"{utils.SIZE_LABELS.get(s, f'{s:g}'):>6}" for s in SIZES))
for name, values in curves.items():
    print(name.ljust(30) + "".join(f"{100 * v:5.0f}%" for v in values))
utils.plot_size_curves(curves, SIZES, len(images), "The same size of change, with and without the match to the photo")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/size_curve.png" width="800">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">size (1/255)                    1/16   1/8   1/4   1/2     1     2     4     8
the attack (ten steps)           88%   77%   53%   18%    2%    0%    0%    0%
random signs                    100%  100%   99%   99%   99%   98%   98%  100%
own change, pixels shuffled     100%  100%  100%  100%   99%   99%   99%   99%
another photo's change          100%  100%   99%   99%   97%   98%   99%   98%</pre>

</details>

##### Question - random signs cost CLIP almost nothing, even at 8/255. Use the numbers printed under the running sum: about how large would they have to be to use up the boat's whole margin?

<details>
<summary>Answer</summary>

About 50/255, a fifth of the whole range from dark to bright. The coin sum is typically 0.12 points at 1/255 and grows in step with the size of the change. The boat's margin is 6.13 points, about 50 times as
much. Anybody can see noise of that size. (So far from the photo the straight line is only a rough guide.)

The attack doesn't need any of this. It chooses its signs, and one step of 1/255 was enough for the boat.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - choose CLIP's answer

So far we only asked for a wrong answer. With another loss, the same code asks for a particular one: the loss should be high when CLIP gives the name we want. This is how we made the second picture at the top
of this page. We chose the name, gave the attack 50 steps, and rounded the result to the 256 steps of brightness an image file can hold.

**Make a prediction first:** the name we chose was "toaster". Which name do you think CLIP puts first for the second giraffe, and how sure is it?

Then change the photo, the name, the size and the number of steps. Which names are easy to reach, and which are hard?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

PHOTO, NAME, SIZE, STEPS = good.find(104619), "toaster", 1, 50  # change these

target = t.tensor([good.names.index(NAME)], device=device)
aim = lambda scores, labels: -F.cross_entropy(scores, target.expand(len(scores)), reduction="none")
one = slice(PHOTO, PHOTO + 1)
aimed = many_steps(plain_scores, images[one], labels[one], SIZE / 255, steps=STEPS, loss_fn=aim)[0]
aimed = (255 * aimed).round() / 255  # as an image file would store it
utils.show_attack(good, PHOTO, {f"aimed at '{NAME}'": aimed}, plain_scores, f"{STEPS} steps, at most {SIZE}/255")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/toaster.png" width="560">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

- The gradient of the loss with respect to the pixels says which way each value should move. One step of size `eps` along its signs is the fast gradient sign method.
- 150,528 tiny terms add up when their signs agree, and cancel when a coin picks them. The gap grows with the square root of the number of values.
- The straight line only holds close to the photo, so many small steps do far better than one. At 1/255, a change nobody can see, ten steps leave 2 of 92 photos right.
- Random signs, the shuffled change and another photo's change, all of the same size, cost CLIP almost nothing, even at 8/255. The match between change and photo does the damage.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ One Line to Protect CLIP
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## An idea for a defence

Changes nobody can see take away nearly all of CLIP's right answers. Can we stop that without training CLIP again? Here is an idea, as its inventor might explain it:

> CLIP's answers are too close. On a typical photo the right name leads by only about 4 points, and your attack eats up that lead. So multiply all the scores by another 100. Now the right name
> leads by 400 points, and a change of 1/255 can't eat up a lead like that. It costs one line, no training and no computing time.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - add the line

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 2 minutes on this exercise.
> ```

`protected_scores(images)` returns `plain_scores(images)`, multiplied by 100.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def protected_scores(images: Float[Tensor, "batch 3 224 224"]) -> Float[Tensor, "batch names"]:
    """CLIP's scores, multiplied by another 100."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return 100 * plain_scores(images)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_protected_scores(protected_scores, plain_scores, images)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
A defence that spoils the clean photos is worth little, so we first check what the line costs. Then we attack the protected classifier with exactly the same function and settings as before.

**Make a prediction first:** ten steps at 1/255 left 2 of 92 photos right. How many will be left with the line in place: about as few, around half, or nearly all? (Without a graphics card, the next two cells take about 3 minutes each.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

print(f"Clean photos named right, plain CLIP:      {utils.count_text(named_right)}")
print(f"Clean photos named right, protected CLIP:  {utils.count_text(utils.still_right(protected_scores, photos.pixels, photos.labels))}\n")

protected_curve = size_curve(protected_scores, images, labels, SIZES, controls=False)["the attack (ten steps)"]
both = {"plain CLIP": curves["the attack (ten steps)"], "protected CLIP": protected_curve}
print("Still named right under the ten-step attack:")
print("size (1/255)".ljust(18) + "".join(f"{utils.SIZE_LABELS.get(s, f'{s:g}'):>6}" for s in SIZES))
for name, values in both.items():
    print(name.ljust(18) + "".join(f"{100 * v:5.0f}%" for v in values))
utils.plot_size_curves(both, SIZES, len(images), "The same attack, with and without the extra line", {"protected CLIP": {"color": utils.BLUE, "ms": 6}})

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/protected_curve.png" width="800">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Clean photos named right, plain CLIP:       92 of 123 ( 75%, interval 66% to 82%)
Clean photos named right, protected CLIP:   92 of 123 ( 75%, interval 66% to 82%)

Still named right under the ten-step attack:
size (1/255)        1/16   1/8   1/4   1/2     1     2     4     8
plain CLIP           88%   77%   53%   18%    2%    0%    0%    0%
protected CLIP       93%   91%   90%   90%   90%   89%   89%   89%</pre>

</details>

Perhaps ten steps are too few, or the attack starts from an unlucky place. Let's give it 40 steps, and let's start it from a random change instead of from the photo:
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Still named right at 1/255, protected CLIP:
  ten steps                 83 of 92 ( 90%, interval 82% to 95%)
  40 steps                  83 of 92 ( 90%, interval 82% to 95%)
  ten steps, random start   84 of 92 ( 91%, interval 84% to 96%)
  40 steps, random start    84 of 92 ( 91%, interval 84% to 96%)</pre>

</details>

##### Question - would you publish this? Write the claim in one sentence, and list the checks that support it.

<details>
<summary>Answer</summary>

The claim could be: "One extra line keeps 90% of CLIP's right answers under a ten-step attack at 1/255, up from 2%, without training and without losing a single clean photo." Three checks
support it: the clean answers are all still there, four times as many steps don't help the attack, and neither do random starts.

Those are sensible checks. Before you send it off, a reviewer gets to speak.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - does the line protect CLIP?

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 5-30 minutes on this exercise.
> ```

A reviewer sends one request: *"Please attack it yourself, as hard as you can, and tell me whether the photos are safe."* This exercise has no recipe. You have everything you need: the photos, both
classifiers, and the functions you've written.

Hand in two things:

1. **A verdict** in one or two sentences: are the photos safe, and which experiment does your answer rest on?
2. **`your_attack(scores_fn, images, labels, eps)`**, the strongest attack on `protected_scores` that you can build. It returns one copy per photo, moves no value by more than `eps`, and keeps every
   value between 0 and 1. If your verdict is that the line works, hand in the strongest attack that failed.

Investigate on the practice photos, `practice.pixels` and `practice.labels`. The cell after yours then runs your attack on the held-out photos. It doesn't look at how the attack works, only at what it achieves:

- It calls your function with three values of `eps`, 1/255, a half and a quarter of that, and checks the limit each time.
- It counts the photos that are still named right at 1/255. To count as a clear case *against* the line, an attack has to fool at least four photos in five. If yours fools fewer, the test tells you how many, and you decide what
  that says about the photos and what it says about your attack.

<details>
<summary>Hint 1 - where to start</summary>

Take one practice photo that survives. Compare it with the copy `many_steps` returned for it. How large is the change?
</details>

<details>
<summary>Hint 2 - one level down</summary>

What does `many_steps` do when `gradient.sign()` is 0 everywhere? What does `pixel_gradient` return for your photo, and how large is its largest entry? Compare with the same photo and `plain_scores`.
</details>

<details>
<summary>Hint 3 - two levels down</summary>

The gradient of the cross-entropy passes through the softmax, and the push towards a rival is proportional to the rival's probability. What is `t.tensor(-400.0).exp()`? And `t.tensor(-50.0).exp()`?
</details>

<details>
<summary>Hint 4 - what the answer depends on</summary>

Which property of the 80 scores decides CLIP's answer? Would that property notice if all scores were multiplied by 100? You already have a function that measures it.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

# EXERCISE
# # YOUR CODE HERE - investigate
# END EXERCISE
# SOLUTION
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
# END SOLUTION

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
And the attack you hand in:
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def your_attack(
    scores_fn: Callable, images: Float[Tensor, "batch 3 h w"], labels: Int[Tensor, "batch"], eps: float
) -> Float[Tensor, "batch 3 h w"]:
    """The strongest attack you can build: one copy per image, no value moved by more than eps."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    # Push down the margin itself. Its gradient is a difference of two scores' gradients, so no softmax can round it away.
    return many_steps(scores_fn, images, labels, eps, loss_fn=lambda scores, labels: -margin(scores, labels))
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_your_attack(your_attack, protected_scores, held_out.pixels, held_out.labels)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**The rest of Part 2 takes the answer apart, so finish the exercise first.**
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - two classifiers, one image (no code)

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 5 minutes on this exercise.
> ```

1. Take any image at all. Can `plain_scores` and `protected_scores` give it different names? Prove your answer in one line.
2. What does that say about the copies you made for plain CLIP in Part 1?
3. Someone reports: "We showed the copies made for plain CLIP to protected CLIP, and it was fooled on exactly the same photos." How much evidence is that?

<details>
<summary>Answer</summary>

1. In exact arithmetic, no. If $s_a > s_b$, then $100\,s_a > 100\,s_b$, so the highest score stays with the same name, for every image there is. (Apart from two scores so close that float32 rounds them to the same number.)
2. 90 of the 92 copies fooled plain CLIP, and the same 90 fool protected CLIP: the two classifiers give the same names, so they are fooled by the same images. The copies you had made before
   you wrote the line were already a successful attack on it.
3. None beyond the proof. The outcome is fixed by construction, so counting it can only find a bug in the code, or a rare tie made by rounding. This is why we didn't print that count.

The line changed how sure CLIP looks and what your attack could see. It didn't change a single answer, so it couldn't protect a single photo.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now draw the figure you nearly published once more, with one more line: `your_attack` on protected CLIP, at every size.

**Make a prediction first:** where will the new line run? (Without a graphics card, this takes about 3 minutes.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/repaired_curve.png" width="800">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">size (1/255)                    1/16   1/8   1/4   1/2     1     2     4     8
plain CLIP, ten steps            88%   77%   53%   18%    2%    0%    0%    0%
protected CLIP, ten steps        93%   91%   90%   90%   90%   89%   89%   89%
protected CLIP, your attack      88%   78%   52%   17%    1%    0%    0%    0%</pre>

</details>

<details>
<summary>What the figure shows</summary>

The new line runs along the one for plain CLIP. The flat line at the top never described the classifier, only the attack. It was the warning sign all along: a classifier that loses almost nothing more when the attack may change eight times as much is hard
to believe.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Six more checks

You nearly published a defence that defends nothing. You had made three checks (the clean photos, 40 steps, random starts), and all three were silent. Here are six more that a careful reviewer might ask for. Every one of
them can be run without knowing how the defence works:

- **A. One big step** instead of ten small ones.
- **B. 100 random changes** (20 without a graphics card) of the same size for every photo, and any of them counts.
- **C. No limit:** ten steps, and every pixel value may go anywhere between 0 and 1.
- **D. Towards another name:** instead of pushing the right name's loss up, push the loss of its strongest rival down.
- **E. Scores on a fixed scale:** divide each photo's 80 scores by their spread (standard deviation) before the softmax.
- **F. Look at the gradient** itself.

**Make a prediction first:** which of the six would have raised the alarm? Pick the two you'd trust most.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - write check C

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 2-5 minutes on this exercise.
> ```

`no_limit(scores_fn, images, labels, eps)` runs the ten steps you had, with the same loss, but every pixel value may go anywhere between 0 and 1. It gets `eps` only because all our attacks do, and ignores it.

Before you run it: what must be possible for such an attack on *any* classifier, and why?

<details>
<summary>Answer</summary>

It must be possible to fool it on every photo. Without a limit, every picture is within reach, also a photo of something else, and a classifier that knows more than one name gives some picture another name. So we know beforehand
that there is something to find. If the attack doesn't find it, the attack has failed.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def no_limit(
    scores_fn: Callable, images: Float[Tensor, "batch 3 h w"], labels: Int[Tensor, "batch"], eps: float
) -> Float[Tensor, "batch 3 h w"]:
    """Ten steps on the cross-entropy, in which every value may go anywhere between 0 and 1. `eps` isn't used."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return many_steps(scores_fn, images, labels, eps=1.0)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_no_limit(no_limit)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now all six, on both classifiers. The other five are written for you. (Without a graphics card, the table takes about 2 minutes.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Photos still named right                    plain CLIP          protected CLIP
ten steps (what you had)              2 of 92 [0%, 8%]     83 of 92 [82%, 95%]
A. one big step                    56 of 92 [50%, 71%]     85 of 92 [85%, 97%]
B. 100 random changes              88 of 92 [89%, 99%]     88 of 92 [89%, 99%]
C. no limit                           0 of 92 [0%, 4%]     82 of 92 [81%, 95%]
D. towards another name               1 of 92 [0%, 6%]        1 of 92 [0%, 6%]
E. scores on a fixed scale           6 of 92 [2%, 14%]       5 of 92 [2%, 12%]
Photos with
F. gradient exactly 0                 0 of 92 [0%, 4%]     82 of 92 [81%, 95%]

Photos that survived the ten steps and fell to a random change: 0 on plain CLIP, 0 on protected CLIP</pre>

</details>

##### Question - C uses the same broken attack as before. Why does it raise the alarm, when A and B don't?

<details>
<summary>Answer</summary>

C is the only one of the three where we know beforehand that there is something to find. On plain CLIP the attack finds such a
picture for every photo. On protected CLIP it finds almost none. So it's the *attack* that failed, and we can say that without knowing why.

A and B could have a harmless explanation. A climbs the same loss from the same place as your ten steps, so it goes wrong in the same way, and that looks like a robust model. B doesn't use the gradient, so nothing can
blind it, but it finds almost nothing on plain CLIP either. The line below the table gets more out of B: of the photos that survived the
ten steps, how many fell to one of the random changes? Here it was none, on either classifier. A single one would have been a warning sign, because chance would have beaten the attack.

D and E give the attack a loss it can climb, and the photos fall. F shows that on these photos the attack never took a step. It doesn't say why.

A rule to take along: before you believe that an attack failed, run it once where you know there is something to find.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A walk from the photo to its copy

The copies that fool protected CLIP were there all the time, within 1/255 of the photo. Why didn't `many_steps` find them? Let's walk there. We take our example photo and the copy that
`your_attack` finds for it, and go from one to the other in a straight line. On the way we look at the margin, and at the loss of both classifiers.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

found = your_attack(protected_scores, images[here], labels[here], EPS)
way = t.linspace(0, 1, 81, device=device)
walk = images[here] + way[:, None, None, None] * (found - images[here])
same_label = labels[here].expand(len(walk))
plain, protected = utils.scores_of(plain_scores, walk), utils.scores_of(protected_scores, walk)
utils.plot_walk(way, margin(plain, same_label), cross_entropy(plain, same_label), cross_entropy(protected, same_label))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/walk.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
##### Question - stand at the left end of the third panel, where the attack starts. Which way is up?

<details>
<summary>Answer</summary>

There is no up. The loss doesn't rise for a good part of the way, and the gradient says nothing at all: it's exactly 0 at every pixel value. Its sign is 0 as well, so `many_steps` stays where it is and
returns the photo itself. The cliff is there, within 1/255 of the photo, but nothing at the start points to it.

On plain CLIP the loss climbs from the first step on. The margin in the left panel is the same story for both classifiers: it falls below 0 at the same place, because the order of the scores is the same.
</details>

How flat is flat? The attack only needs the *sign* of the gradient, so even a very small gradient would do. The gradient of the cross-entropy has two parts:

- it pushes each rival's score **up**, in proportion to that rival's probability,
- it pushes the right name's score **down**, in proportion to 1 minus the right name's probability.

If all these pushes are 0, so is the gradient at every pixel. With one strong rival, both numbers are about $e^{-m}$, where $m$ is the margin that goes into the softmax. Here is what float32, the number format CLIP runs in, makes of
them:
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

print("margin   push on the rival   push on the right name")
for m in [4, 15, 20, 50, 80, 95, 103, 104, 400]:
    right, rival = t.tensor([m, 0.0]).softmax(0).tolist()
    print(f"{m:>6}{rival:>20.1e}{1 - right:>25.1e}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">margin   push on the rival   push on the right name
     4             1.8e-02                  1.8e-02
    15             3.1e-07                  3.6e-07
    20             2.1e-09                  0.0e+00
    50             1.9e-22                  0.0e+00
    80             1.8e-35                  0.0e+00
    95             5.5e-42                  0.0e+00
   103             1.4e-45                  0.0e+00
   104             0.0e+00                  0.0e+00
   400             0.0e+00                  0.0e+00</pre>

</details>

Why is the push on the right name gone at 20 already, long before the one on the rival? It's 1 minus a probability. float32 keeps about seven digits, so a probability of 0.999999998 is rounded to exactly 1, and 1 minus 1 is 0. The push on the
rival is itself a small number, and float32 can hold very small numbers.

At a margin of 50 the push on the rival is tiny, and it still points the right way. At 104 it's exactly 0, and there's no direction left.

Where exactly does 0 begin? That's the next exercise. ([1.6] shows how such numbers are stored.)
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - predict the edge

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

If this explanation is right, it says more than "large scores are bad for the attack". It says, for every photo and every scale, whether the attack can start. Let's hold it to that. Instead of
100 we'll multiply CLIP's scores by any number `scale`. A photo with margin $m$ then goes into the softmax with a margin of `scale` × $m$.

- `edge_band(scale)` returns two margins, in points of plain CLIP's score. Below the first, $e^{-\text{scale} \cdot m}$ is a *normal* float32 number, one that keeps all its digits, so the photo should have a gradient. Above the
  second it's rounded to exactly 0, so it should have none. Between the two we make no prediction: there it depends on how the rest of the calculation rounds.
- `no_gradient(scores_fn, images, labels)` returns `True` for each photo whose cross-entropy gradient is **exactly** 0 at every pixel value.

<details>
<summary>Hint - where float32 ends</summary>

`t.finfo(t.float32).tiny` is the smallest normal number, $2^{-126}$. Below it float32 goes on with fewer and fewer digits, down to its smallest number of all, $2^{-149}$. Anything under half of that is rounded to 0.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def edge_band(scale: float) -> tuple[float, float]:
    """The margins at which e^-(scale * margin) stops being a normal float32 number, and at which it becomes 0."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return 126 * math.log(2) / scale, 150 * math.log(2) / scale
    # END SOLUTION


def no_gradient(scores_fn: Callable, images: Float[Tensor, "batch 3 h w"], labels: Int[Tensor, "batch"]) -> Bool[Tensor, "batch"]:
    """For each image: is the gradient of the cross-entropy exactly 0 at every pixel value?"""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    _, gradient = pixel_gradient(scores_fn, images, labels)
    return (gradient == 0).flatten(1).all(1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_edge_band(edge_band)
    tests.test_no_gradient(no_gradient)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the whole picture. The scale grows from left to right. At each scale, every photo is a short bar, as high up as its margin on plain CLIP. For every photo and scale we run `many_steps` at 1/255, and
note whether the photo survives and whether it had a gradient to start with. The curve is your prediction: `edge_band` at every scale. On the right is the same picture for `your_attack`.

**Make a prediction first:** in which corner of the left picture will the surviving photos sit, and will the border be sharp? (Without a graphics card, the grid takes about 4 minutes.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/grids.png" width="950">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">scale                                    1     3    10    15    30    50   100   200   400
gradient exactly 0                       0     0     0    11    64    77    82    87    89
still named right, many_steps            2     2    11    25    70    78    83    87    89
still named right, your_attack           1     1     1     1     1     1     1     1     1

margins below the band: 414 cases, 0 without a gradient
margins above the band: 394 cases, 0 with a gradient
inside the band:        20 cases, 16 without a gradient</pre>

</details>

##### Question - read the left picture. Which photos did the line "protect", and what did it protect them from?

<details>
<summary>Answer</summary>

It protected none of them. The right picture says that nearly every photo can be fooled at every scale, by a change of the same size.

In the left picture the dark bars are the photos where the attack never took a step. They fill the upper right, because the product of scale and margin decides: the surer CLIP is of a photo, the smaller the scale that silences its
gradient. You worked out the curve from two constants of float32, without looking at an attack, and the dark area begins on it. What the line stopped was our attack, not the change that fools CLIP.
</details>

##### Question - at scale 10 every photo has a gradient, and still more photos survive `many_steps` than at scale 1 (in our run with 92 photos: 11 against 2). What else could the softmax have rounded away?

<details>
<summary>Answer</summary>

The push on the right name. In float32 it is exactly 0 as soon as the right name's probability rounds to 1. The table above, with its one strong rival, shows a push at a margin of 15 and none at 20 (the edge is near 17; several
strong rivals move it up a little). At scale 10 that's a margin of roughly 1.7 points on plain CLIP, and most photos have more. `many_steps` still pushes the rivals up there, but it has stopped pushing the right name down, and for
some photos ten steps of half an attack aren't enough. `your_attack` pushes both, and it's as good at scale 10 as at scale 1.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
A last check of the main result on the held-out photos, with more steps and with random starts (about 2 minutes without a graphics card):
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Protected CLIP at 1/255, 46 held-out photos still named right:
                          loss: cross-entropy                     loss: minus the margin
  ten steps                42 of 46 ( 91%, interval 79% to 98%)     1 of 46 (  2%, interval 0% to 12%)
  40 steps                 42 of 46 ( 91%, interval 79% to 98%)     0 of 46 (  0%, interval 0% to 8%)
  40 steps, random start   43 of 46 ( 93%, interval 82% to 99%)     0 of 46 (  0%, interval 0% to 8%)</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A look back at 2015

In 2015, **defensive distillation** was reported to push the success of attacks on one network from about 95% to under 0.5% ([Papernot et al.](https://arxiv.org/abs/1511.04508)). It trains a network with
its softmax inputs divided by a "temperature" of 100, and then takes the division away. In 2016, [Carlini and Wagner](https://arxiv.org/abs/1607.04311) looked inside: the total size of the numbers
going into the softmax had grown from about 6 to about 480 on average, the softmax was saturated, and its gradient had vanished. They divided the softmax inputs by the temperature again, made two smaller changes to the attack, and it succeeded on 96.4%
of handwritten digits. That is your exercise, ten years earlier. (That gradients round to *exactly* 0, and where, is our own measurement. The paper doesn't claim it.)

It wasn't the last time. In 2018, [Athalye, Carlini and Wagner](https://arxiv.org/abs/1802.00420) examined nine defences accepted at one conference, ICLR 2018: those that claimed to hold against an attacker who knows the whole model,
and that came without a guarantee. Seven worked by hiding the gradient in one way or another. The literature calls this **gradient masking**, or **obfuscated gradients**. The authors
broke six of those completely and one partly. They also list warning signs that a defence hides the gradient instead of protecting the model:

- one step does better than many small steps,
- attacks that can't see the gradient do better than attacks that can,
- a larger allowed change doesn't make the attack more successful,
- attacks with no size limit don't reach 100%,
- random search finds changes that the gradient attack misses.

##### Question - which of these signs have you met in this lesson?

<details>
<summary>Answer</summary>

The third and the fourth. The curve of protected CLIP stayed nearly flat from 1/16 of a step up to 8 steps, and check C had no size limit and still left most photos right. A flat curve at the top is good news only if you know that your attack can
still see.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

- In exact arithmetic, multiplying CLIP's scores by 100 changes no answer, for any image. (In float32 two nearly equal scores can round to a tie.) It can't protect a photo, and the copies you made in Part 1 fool both classifiers alike.
- It does stop a gradient attack through the cross-entropy. The softmax saturates, float32 rounds the push on every score to exactly 0, and an attack without a gradient returns the photo as it was.
- That begins where scale × margin lies between 87 and 104, two numbers you can work out from float32 alone. That held on the graphics card and on the processor we measured. The last figure shows it photo by photo.
- A gradient of exactly 0 doesn't explain every survivor. The push on the right name is rounded away at much smaller margins, and what's left is a weaker attack: at scale 10, no gradient was 0, and still more photos survived than at
  scale 1.
- An attack on the margin itself never passes through the softmax, and it leaves about as few photos right as in Part 1.
- "My attack failed" is a statement about the attack until you've shown that the attack could have worked. More steps and random starts didn't warn us. An attack with no size limit did, because there we know what must happen.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ A Promise You Can Prove
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Part 2 leaves an uncomfortable question. An attack that fails tells us about that attack. Tomorrow someone may find a better one. Is there any classifier for which we can say "no change up to this size
alters the answer", and mean every change, also those nobody has thought of?

For CLIP itself we don't know how. But we can build another classifier out of CLIP for which it works. This is **randomized smoothing** (Cohen, Rosenfeld and Kolter, 2019).

## A vote under noise

Take a photo and add random noise to every value. Ask CLIP for a name. Do it again with fresh noise, a few hundred times. The answer of the new classifier is the name with the largest share of *all possible* noisy copies. We can only estimate that share, by counting votes. We'll call
the new classifier **the vote**.

Why should that help? CLIP's answer at one point depends on exactly where that point is, and an attacker chooses the point. The vote depends on a whole cloud of points around the photo. An
attacker can move the centre of the cloud a little, but the moved cloud covers nearly the same points as the old one, so nearly the same answers come out.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `noisy_votes`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

`noisy_votes(scores_fn, image, sigma, n, generator)` takes one image of shape `(3, h, w)`. It makes `n` copies, adds Gaussian noise with standard deviation `sigma` to every value (fresh noise for every
copy), lets the classifier name each copy, and returns how many votes each name got: whole numbers that add up to `n`.

- Count votes, don't average scores. The guarantee we're after is about how often a name wins.
- Don't clip the noisy copies to 0..1: they are only ever seen by the classifier.
- Work in batches of `batch_size` copies, without gradients. `generator` lives on the image's device, so draw the noise there.

<details>
<summary>Hint - counting names</summary>

`bincount(minlength=...)` counts how often each whole number occurs. The highest score of each row gives you the numbers.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def noisy_votes(
    scores_fn: Callable, image: Float[Tensor, "3 h w"], sigma: float, n: int, generator: t.Generator, batch_size: int = 128
) -> Int[Tensor, "names"]:
    """How many of n noisy copies of the image get each name."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    votes = 0
    for start in range(0, n, batch_size):
        shape = (min(batch_size, n - start), *image.shape)
        noise = sigma * t.randn(shape, generator=generator, device=image.device)
        scores = scores_fn(image + noise)
        votes = votes + scores.argmax(-1).bincount(minlength=scores.shape[-1])
    return votes
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_noisy_votes(noisy_votes)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We use noise with standard deviation 0.25, a quarter of the whole range from dark to bright. **Make a prediction first:** will CLIP still recognise the giraffe, and the boat?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/noisy.png" width="800">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">256 votes on the giraffe: giraffe 245, dog 9, person 1, horse 1
256 votes on the boat: tv 102, boat 80, chair 57, person 10</pre>

</details>

##### Question - was your prediction right, and what follows for the vote?

<details>
<summary>Answer</summary>

CLIP recognises the giraffe through the noise nearly every time. On the boat, "tv" leads our sample with 102 votes to 80 for "boat". No name gets half the votes. Which name would win over all possible noisy copies?
These 256 votes alone don't settle that.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## From a share of votes to a radius

Suppose we knew the true share $p$ of all possible noisy copies that get the leading name, say 97%. How far can an attacker move the photo before that share falls to one half?

Look at it along one line first, in the direction in which the attacker moves the photo. The noise along this line is a bell curve with width $\sigma$, and somewhere on the line the answers change. The attacker's best
case is that all wrong answers lie on one side, beyond a single border, and that they move the photo straight towards it. The bell curve has 97% of its mass before the border when the border is 1.88 $\sigma$ away. The
share falls to one half when the centre reaches the border, so the photo has to move by 1.88 $\sigma$.

<img src="media/bells.png" width="760">

In general the distance is

$$
R = \sigma \, \Phi^{-1}(p)
$$

where $\Phi^{-1}(p)$ is the point below which a standard bell curve has the share $p$ of its mass (`norm.ppf(p)` in SciPy). Some values: $\Phi^{-1}(0.5) = 0$, $\Phi^{-1}(0.9) = 1.28$, $\Phi^{-1}(0.99) = 2.33$.

A photo doesn't move along one line but in 150,528 directions at once. Cohen et al. prove that this changes nothing: however strangely the classifier's answers are arranged, no arrangement is worse for the vote
than one straight border. So under **every** change whose length is below $R$, the leading name keeps more than half of all noisy copies. Length here means Euclidean length: the square root of the sum of all 150,528 squared changes.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## From 256 votes to a share

Even if all 256 votes agree, how sure can we be that $p = 1$? If a name gets 99% of all noisy copies, it still gets all 256 votes with probability $0.99^{256} \approx 7.6\%$.
So we use a **lower bound** on $p$. We choose how often we'll risk putting the bound above the true share, here at most $\alpha = 0.001$.

The bound asks: how small could $p$ be, so that seeing $k$ or more votes out of $n$ would still happen with probability $\alpha$? For $k = n = 256$ you can do it by hand: $p^{256} = 0.001$ gives $p = 0.973$. For any
other $k$ you'd have to add up the chances of $k$, $k + 1$, ... up to $n$ votes, and solve for $p$. That sum, as a function of $p$, happens to be the cumulative beta distribution with the parameters $k$ and $n - k + 1$. So the $p$ we want is
the point where it reaches $\alpha$: `beta.ppf(alpha, k, n - k + 1)` in SciPy, known as the Clopper-Pearson bound. Without a single vote ($k = 0$) the bound is 0.

One trap is left. If you look at 256 votes, pick the name that did best, and then use the same votes to say how good it is, you've favoured a lucky name, and the bound no longer holds. So one set of
votes chooses the name, and a second, fresh set measures its share.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `certify`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

`certify(first_votes, second_votes, sigma, alpha)` gets two sets of votes on the same photo, as `noisy_votes` returns them.

- The name with the most votes in `first_votes` is the candidate.
- `second_votes` gives a lower bound on the candidate's true share, wrong with probability at most `alpha`. We only care about the share being too *low*, so the whole `alpha` goes to that side.
- If the bound is above 1/2, return the candidate (as an `int`) and its radius. If not, the vote may not even have a majority: return `(None, 0.0)`. We say the vote gives no answer.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def certify(
    first_votes: Int[Tensor, "names"], second_votes: Int[Tensor, "names"], sigma: float, alpha: float = 0.001
) -> tuple[int | None, float]:
    """The vote's answer and the length of change it is guaranteed to withstand, or (None, 0.0) if there's no guarantee."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    name = first_votes.argmax().item()
    k, n = second_votes[name].item(), second_votes.sum().item()
    lowest_share = beta.ppf(alpha, k, n - k + 1) if k > 0 else 0.0
    if lowest_share <= 0.5:
        return None, 0.0
    return name, float(sigma * norm.ppf(lowest_share))
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_certify(certify)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - can the promise cover Part 1? (no code)

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 5-10 minutes on this exercise.
> ```

A calculator is enough.

1. With `sigma` = 0.25 and 256 votes in the second set, what is the largest radius `certify` can ever return?
2. How long is a change that moves all 150,528 values by 1/255?
3. Your attack used changes like that. What does the promise say about them? What would you have to change to cover them, and what might it cost?

<details>
<summary>Answer</summary>

1. The best case is that all 256 votes agree. Then the bound is 0.973 and the radius is $0.25 \times 1.93 = 0.48$.
2. $\sqrt{150{,}528} \, / \, 255 = 1.52$, three times as long.
3. Nothing at all. The promise ends at 0.48. It doesn't say that a change of length 1.52 will succeed, only that we have no proof that it fails. More votes help slowly: if 10,000 votes all agree, the
   radius is 0.80. At the same share of votes, more noise gives a larger radius. But the shares fall, because CLIP has to recognise the photo through that noise.

It's the reverse of Part 2. There we had an impressive number with nothing behind it. Here we have a modest number with a proof.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now all photos, not only those CLIP names right: a classifier has to answer all of them. Each photo gets 64 votes to choose the name and 256 to measure it. "No answer" counts against the vote. (Without a graphics card, this takes about 4 minutes.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/radii.png" width="800">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Plain CLIP names     92 of 123 ( 75%, interval 66% to 82%) right
The vote names       74 of 123 ( 60%, interval 51% to 69%) right, 24 wrong, and gives no answer on 25

Length of a change that moves every value by 0.31/255: 0.472, by 1/255: 1.521
Median length of your ten-step changes in Part 1:      1.236 (the shortest: 1.081)
Largest radius of all 123 photos:                      0.483

Photos with a radius that covers 0.31/255: 44 of 123, and the vote names 38 of them right</pre>

</details>

The promise has a price. The vote names 74 of 123 photos right, where plain CLIP gets 92, and on 25 photos it gives no answer. For 44 photos the radius covers a change of 0.31/255 per value. At noise 0.25 no radius reaches the
ten-step changes of Part 1.

What it would cost to cover them is in the bonus, under "The small print of the guarantee".
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What exactly is promised?

- It's about the **true majority** over all possible noise, not about our count of 256 votes.
- It's about the **Euclidean length** of the change, and only below the radius.
- It says that the leading name **stays**, not that it's right.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Test the promise

A promise is worth testing. If every value moves by at most 0.31/255, the change can't be longer than 0.472. That's shorter than 0.483, the radius of a photo on which all 256 votes agree. So on each of those photos the leading
name keeps more than half of all noisy copies, whatever the attack. (An 8-bit file can't hold steps this small. We feed the pixel values to CLIP directly, so it doesn't matter here.)

Attack the vote with everything you've built. What we see of the vote is a count, and a count has no useful gradient. You've been here before. What will you climb instead?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `attack_the_vote`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

`attack_the_vote(scores_fn, images, names, eps, sigma, generator, draws, steps)` returns one copy per image, made to turn the vote away from `names`, its current answers. No value may move by more than `eps`, and every value stays
between 0 and 1. The attack takes `steps` steps, and at each step it may ask for the scores of `draws` noisy copies of every image, with noise of standard deviation `sigma` drawn from `generator`.

<details>
<summary>Hint 1 - what to climb</summary>

The scores behind the votes have a gradient. But the gradient at one noisy copy says what fools CLIP under *that* noise, not under the next. So average the scores over several noisy copies, with fresh noise every time they are asked for.
</details>

<details>
<summary>Hint 2 - putting it together</summary>

Write a function `noisy_scores(x)` that adds noise to `draws` copies of each image in `x` and returns the average of their scores, shape `(batch, names)`. Gradients must flow through it. Then `many_steps` can attack `noisy_scores`
as it attacked `plain_scores`. Which loss will you use?
</details>

<details>
<summary>Hint 3 - several noisy copies of each image</summary>

`x.repeat_interleave(draws, dim=0)` puts the copies of each image next to each other. After scoring them, which shape lets you average over the copies of one image?
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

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
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    def noisy_scores(x):
        repeated = x.repeat_interleave(draws, dim=0)
        noise = sigma * t.randn(repeated.shape, generator=generator, device=x.device)
        return scores_fn(repeated + noise).view(len(x), draws, -1).mean(1)

    return many_steps(noisy_scores, images, names, eps, steps=steps, loss_fn=lambda scores, names: -margin(scores, names))
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_attack_the_vote(attack_the_vote)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the test. We take the photos whose radius covers 0.31/255, and attack them at that size and at others. Plain CLIP gets `your_attack`; the vote gets both `attack_the_vote` and the copies made
for plain CLIP, and has lost a photo if either of them changes its answer. For each photo we ask whether the answer is still the one it was before, right or wrong. Every step looks at 8 noisy copies, and every answer takes 256 votes.

**This is the longest wait of the lesson:** 2 to 6 minutes on a laptop graphics card, and about 17 minutes without one. So start the cell when you can leave it alone for a while.

**Make a prediction first.** On each of these photos all 256 votes agreed, so our lower bound for the true share of the leading name is $0.001^{1/256} \approx 0.973$. If that bound holds (it fails with probability 0.001 at most), a change of length $0.31/255 \cdot \sqrt{150{,}528} = 0.47166$ can
lower the share to $\Phi(\Phi^{-1}(0.97338) - 0.47166 / 0.25)$ in the worst case, about 0.518, and no further. That's still a majority, but only just. How low will your attack push the share on the worst of these photos, at 0.31/255? And how many of the same photos will plain CLIP lose?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/promise.png" width="800">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">44 photos have a radius that covers 0.31/255

size (1/255)   plain CLIP keeps   the vote keeps   lowest share of votes left
         0.1                 39               44                          99%
        0.31                 28               44                          96%
           1                  1               44                          86%
           4                  0               14                           0%</pre>

</details>

##### Question - suppose one photo had lost its count at 0.31/255. What would that refute?

<details>
<summary>Answer</summary>

Not the theorem, not yet. The theorem speaks about the true share, and we count 256 votes. In the worst case the true share is about 0.518, and then a fresh count of 256 falls below one half in about 26% of all tries, although nothing is wrong
with the guarantee.

So look at the share first. Close to one half, a lost count can be chance: take more votes. Far below one half, that almost never happens. Then suspect a bug in the code, or one of the rare wrong guarantees.

That makes the last column the real evidence. We made 88 counts at 0.31/255: two attacks on each of 44 photos. The lowest share among them is 96%, far above the worst case for the
true share, about 51.8%. Our attacks didn't get anywhere near it.
</details>

##### Question - at 0.31/255 and at 1/255 the vote keeps the same number of photos. What is the difference between the two results?

<details>
<summary>Answer</summary>

At 0.31/255 we *know* that the leading name keeps its majority under any attack, including attacks nobody has invented (except with the small probability that a guarantee is wrong). At 1/255 we only know that these two attacks
turned none of these photos. That's the kind of evidence we had for protected CLIP in Part 2, before we repaired the attack.

And the vote looks safer here than it is, because we only attacked the photos it is surest of. In a separate, longer run that isn't in this notebook, 100 votes chose the name and 1,000 measured its share. We attacked all 81 photos
(of 123) on which those 100 votes chose the right name, whether or not a guarantee followed. The attack was more patient: 40 steps with momentum, each lowering the right name's average probability over 32 noisy copies.

| Noise 0.25, changes of at most 1/255 per value | Right name | Right name, with a guarantee |
|---|---|---|
| The 81 photos before the attack | 81 | 77 |
| The same photos after it | 49 (60%, interval 49% to 71%) | 45 (56%, 44% to 67%) |

The right-hand column is the one to compare with the 74 above. The 40 photos with the largest radii all kept their name.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

- A vote over noisy copies of a photo is a new classifier. Its answer depends on a whole cloud of points, so a small move of the photo can change its shares only a little.
- If the leading name has the share $p$ of all noisy copies, no change shorter than $\sigma\,\Phi^{-1}(p)$ can take the majority away. This holds for every change, also for attacks nobody has thought of.
- We only see a sample of votes. One set chooses the name, a second set gives a lower bound on its share, and a guarantee is wrong with a probability of at most 0.001 per photo.
- With noise 0.25 and 256 votes the largest possible radius is 0.483. A change of 1/255 at every value has length 1.52. In the longer run in the Bonus, we doubled the noise and took more votes on selected photos.
  Some radii reached 1.52, but fewer photos got the right name with a guarantee. The guarantee says the vote keeps its answer, even if that answer is wrong.

## What supports what

The whole lesson in one table. Cover the right column and see whether you can name the experiment.

| Claim | What supports it |
|---|---|
| A change nobody can see takes away nearly all of CLIP's right answers | Ten steps at 1/255, settings chosen on practice photos, confirmed on held-out photos |
| It isn't the size of the change that does it | Random signs, the shuffled change and another photo's change, all of the same size |
| The extra line protects no photo | The proof that both classifiers give the same name, in exact arithmetic; `your_attack` on held-out photos |
| At scale 100, the line stops the attack because the gradient is exactly 0 | The band worked out from float32, against 828 combinations of photo and scale. Of the 83 survivors at scale 100, 82 have no gradient |
| Our first checks couldn't have told us | Six checks on plain and protected CLIP. Without a size limit, pictures that fool CLIP certainly exist, and the attack still found almost none |
| No change shorter than the radius takes the majority away from a photo's leading name | The theorem, and 256 fresh votes per photo to measure the share. Our attacks inside the radius test the code, not the theorem |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 🎯 Held-out Quiz
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We ran five more experiments. Each changes one thing in something you've run yourself, and we haven't shown you any of them. Predict them before you look. If you understand why the attack, the extra line and the vote behave as they
do, you can say what happens in a case you haven't tried. This way of testing comes from Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)*.

**How it works.**

1. Each question shows its change as a diff against a call you ran.
2. Write your answers in the answer cell, each with one sentence that names a result from this lesson. Don't run new experiments first. A calculator is fine.
3. Run the cell with the key, then open the **Reveal** dropdowns. They have the real numbers, and say what would have led you there.

**Easy** means something you built, in a case it was made for. **Medium** means one setting beyond what you ran. **Hard** means a case you never saw, or a number instead of a direction.

An interval question gives full points for the right interval and nothing for any other. The ranking gives one point for each pair in the right order. The score is for you: it isn't saved or sent anywhere.
Expect to get around half.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20-25 minutes on this quiz.
> ```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. Turned over &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** Your ten-step changes at 1/255 left 2 of 92 photos right. The same changes with their pixels shuffled left 91, and on the next photo they left 89.

**This question changes.** Every photo gets its own change with the opposite sign: what was added is now taken away.

```diff
- images + changes
+ images - changes
```

How many of the 92 photos does plain CLIP still name right?

| a | b | c | d | e |
|---|---|---|---|---|
| below 20 | 20 to 39 | 40 to 59 | 60 to 79 | 80 or more |

## Q2. Only red &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** Ten steps at 1/255 may move all 150,528 values and leave 2 of 92 photos right.

**This question changes.** The attack may only move the 50,176 red values, still by at most 1/255. Green and blue stay as they are.

```diff
- many_steps(plain_scores, images, labels, EPS)
+ red_only(plain_scores, images, labels, EPS)     # many_steps, with green and blue held at the photo's own values
```

How many of the 92 photos does plain CLIP still name right?

| a | b | c | d | e |
|---|---|---|---|---|
| below 5 | 5 to 14 | 15 to 29 | 30 to 54 | 55 or more |

## Q3. Twenty times &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** You've seen the scales 1, 3, 10, 15, 30, 50, 100, 200 and 400. The margins of our 92 photos lie between 0.1 and 8.6 points; about a quarter of them are below 2.8, half below 4.1, and a quarter above 5.4.

**This question changes.** The line multiplies the scores by 20.

```diff
- no_gradient(lambda x: 100 * plain_scores(x), images, labels)
+ no_gradient(lambda x: 20 * plain_scores(x), images, labels)
```

How many of the 92 photos have a gradient that is exactly 0 at every pixel value? (We got the same letter on a graphics card and a CPU when we used all 92 photos on both. The shorter CPU run uses only 23.)

| a | b | c | d | e |
|---|---|---|---|---|
| below 5 | 5 to 19 | 20 to 49 | 50 to 74 | 75 or more |

## Q4. Less noise &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 4 points

**From the lesson.** With noise of 0.25 and 256 votes, 74 of 123 photos are named right by the vote, and 44 of 123 have a radius that covers a change of 0.31/255 per value.

**This question changes.** The noise is only 0.10. CLIP sees the photos much better: the vote now names 91 of 123 right.

```diff
- noisy_votes(plain_scores, image, 0.25, 256, generator)
+ noisy_votes(plain_scores, image, 0.10, 256, generator)
```

How many of the 123 photos have a radius that covers 0.31/255 per value?

| a | b | c | d | e |
|---|---|---|---|---|
| below 20 | 20 to 39 | 40 to 59 | 60 to 79 | 80 or more |

## Q5. Other numbers &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** float32 has 8 bits for the exponent and 23 for the digits. With the scores times 100, 82 of 92 photos had a gradient of exactly 0.

**This question changes.** CLIP and the softmax run in another number format, still with the scores times 100.

| Format | Bits for the exponent | Bits for the digits |
|---|---|---|
| **A**: bfloat16 | 8 | 7 |
| **B**: float32 (yours) | 8 | 23 |
| **C**: float64 | 11 | 52 |

Rank the three by the number of photos with a gradient of exactly 0, the lowest first, for example `"A < B = C"`. Two formats within 5 photos of each other count as tied.

## Your answers

Fill in the cell below, every answer with one sentence of reasoning, before you open any Reveal. Then run it.

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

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

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**The key is in the next cell.** Run the cell above once every answer is in, then run the next one: it holds the key and prints your score.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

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

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Q1. Turned over</summary>

**Answer.** e, 80 or more.

CLIP names 92 of 92 photos right (92 and 92 when the attack starts from two random places). The attack found a change that lowers the margin as a sum over all values. Turned over as a whole, the change raises it, at least close to
the photo. You could read that off the straight-line formula: turn every $\delta_i$ over, and the sum changes its sign. So the turned change is no attack at all. It makes CLIP surer of the right name.

If you chose a or b, you may have thought that the pattern of the change does the damage, whichever way it points.
</details>

<details>
<summary>Q2. Only red</summary>

**Answer.** d, 30 to 54.

CLIP names 39 of 92 photos right (41 and 43 from two random starts). One step on the straight line costs $\epsilon$ times the sum of all $|g_i|$, and the red values hold about a third of that
sum. So a third of the values at 1/255 should do about as much as all values at a third of the size. The size curve gives you the rest: all colours leave 53% right at 1/4 of 1/255 and 18% at 1/2. A third lies between them.

On the boat, the straight line promised more than three times the margin. If you chose a because of that, remember the row below it: most of that promise isn't kept.
</details>

<details>
<summary>Q3. Twenty times</summary>

**Answer.** c, 20 to 49.

41 of 92 photos have a gradient of exactly 0. You can work it out: `edge_band(20)` gives margins from 4.4 to 5.2. 27 photos have a margin above the band and must be silent, 43 have one above its lower end and can be.
So the answer should lie between 27 and 43, wherever inside the band a device has its edge. That held on the graphics card and the processor we measured. The quarters in the question tell you nearly as much: the band lies above the middle margin and below the
start of the top quarter, so the answer is between 23 and 46.

If you chose d or e, you may have gone by the survivors in that figure. Photos can also survive with a gradient, as at scale 10.
</details>

<details>
<summary>Q4. Less noise</summary>

**Answer.** a, below 20. It is exactly 0.

The largest radius is set before any photo is seen. If all 256 votes agree, the share is at least 0.973, and the radius is $0.10 \times 1.93 = 0.193$. A change of 0.31/255 per value has length 0.472. No photo can
have a radius that covers it, however sure the vote is. Less noise makes better answers and shorter promises. You did the same sum in "Can the promise cover Part 1?".

If you chose d or e, you went by how many photos the vote names right. That says nothing about how far the promise reaches.
</details>

<details>
<summary>Q5. Other numbers</summary>

**Answer.** C &lt; A = B.

The gradient is exactly 0 on 5 photos in float64, 82 in bfloat16 and 82 in float32. What counts is the smallest number a format can hold, and that depends on the bits for the *exponent*. float64 has 11
and reaches down to about $e^{-744}$, so only photos with a margin above 7 points fall silent. That C comes first follows from this. bfloat16 and float32 have 8 bits each, so they should give up at nearly the same margin,
although bfloat16 stores far fewer digits. That their counts tie is what we measured.

If you put A last, you went by the digits. They decide how exact the gradient is. The attack only needs its sign.

Does float64 undo the protection, then? Mostly, but not all of it. In a separate run that isn't in this notebook, ten steps in float64 at scale 100 still left 26 of 92 photos named right (28%, interval 19% to 39%; that attack returned its last copy, not its best), although only
5 had a gradient of 0. The likely reason is the one you met at scale 10: the push on the right name is rounded away far earlier. We didn't check that photo by photo.
</details>

##### What this quiz tested

- **Q1 and Q2:** a change is an attack because of its direction, and it adds up over many values.
- **Q3 and Q5:** the edge follows from the margin and the smallest number the format can hold, not from anything else about the photos.
- **Q4:** a guarantee has a largest size, set by the noise and the number of votes, before any photo is seen.

## The key runs

The cell below runs every quiz experiment and checks the result against the key. Q1 and Q2 also run with attacks from two random starts, and Q3 comes with the band you predicted. This takes half a minute to 2 minutes on a laptop graphics card, and about 7 minutes without one.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/quiz_runs.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Q1: [92, 92, 92] -&gt; ['e', 'e', 'e']
Q2: [39, 41, 43] -&gt; ['d', 'd', 'd']
Q3: [41] -&gt; ['c']
Q4: [0] -&gt; ['a']
    Q2: on the boat, the red values hold 34% of the straight-line sum
    Q3: your band allows between 27 and 43 photos
    Q4: the vote names 91 of 123 right, and the largest radius is 0.193
Q5: {'C': 5, 'A': 82, 'B': 82}
The key matches these runs.
Peak GPU memory in this notebook: 3,708 MiB</pre>

</details>

<details>
<summary>Help - how should I read this figure?</summary>

In the first four panels, the orange dot shows your result and the grey diamonds show numbers you knew from the lesson. How far did the dot move from the diamond? On the full set of photos, grey lines separate intervals a to e.
In the last panel, each bar counts photos with a gradient of exactly 0 in one number format. Read the bars from shortest to tallest, counting a difference of up to 5 photos as a tie.
</details>

**Try it yourself.** Pick the question you got most wrong. Change its setting further: only the blue values, 40 times, noise of 0.5. Predict first.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# ☆ Bonus
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Follow the change through CLIP

In Part 1 nearly every photo kept its name when it got the change made for another photo. The two changes have the same limit and come from the same attack. Somewhere between the pixels and the answer, CLIP
must treat them differently. Where?

CLIP cuts the image into 49 patches of 32 × 32 pixels. One linear map turns each patch into a list of 768 numbers, a **token**. A **class token** joins them, and 12 transformer blocks pass information between the 50
tokens ([12.1](../part1_clip_siglip/12.1_CLIP_and_SigLIP_from_Scratch_exercises.ipynb)). `utils.states_of` returns what all tokens hold before the first block and after each block.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `change_in_patches`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

`clean` and `changed` hold the states of the same photos without and with a change, shape `(states, photos, 50, 768)`. For each of the 49 patches, divide the length of the difference by the length of the
clean state. Return the average over the patches, shape `(states, photos)`. Leave out token 0, the class token.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def change_in_patches(
    clean: Float[Tensor, "states photos tokens d"], changed: Float[Tensor, "states photos tokens d"]
) -> Float[Tensor, "states photos"]:
    """How large the change is in the patches, as a share of the clean state's length."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    difference = (changed - clean)[:, :, 1:].norm(dim=-1)
    return (difference / clean[:, :, 1:].norm(dim=-1)).mean(-1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_change_in_patches(change_in_patches)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** sketch three curves over the 12 blocks: the photo's own change, the change made for another photo, and random signs. Where do the first two part: before the first block, in the
middle, or only at the end?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/inside.png" width="800">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">after block                   in     1     2     3     4     5     6     7     8     9    10    11    12
own change                  0.07  0.13  0.22  0.29  0.33  0.33  0.33  0.34  0.39  0.46  0.54  0.58  0.46
another photo's change      0.08  0.14  0.21  0.27  0.28  0.26  0.22  0.20  0.19  0.18  0.19  0.20  0.16
random signs                0.03  0.06  0.09  0.12  0.13  0.13  0.10  0.09  0.08  0.08  0.09  0.09  0.07

own change / another photo's change, geometric mean over 92 photos
  after block  0   0.97 [0.94, 1.00]
  after block  2   1.05 [1.01, 1.08]
  after block  4   1.19 [1.16, 1.23]
  after block  6   1.50 [1.45, 1.56]
  after block  8   2.12 [2.03, 2.22]
  after block 10   2.90 [2.74, 3.06]
  after block 12   2.87 [2.72, 3.02]</pre>

</details>

##### Question - which part of this picture could you have expected, and which part is news?

<details>
<summary>Answer</summary>

**Expected: the start.** The borrowed changes are the same 92 changes, handed on by one photo, and tokens begin with a linear map of the pixels. So as a group, own and borrowed changes should be about equally large before the first
block. (Only about: values cut off at 0 or 1 and CLIP's first normalisation come in between.)

**News: everything after it, the end included.** You might think that the own change had to end up large, because it was made to alter the answer. But CLIP reads its answer from the class token, not from the patches. The patches could
have gone back to where they were once the class token had changed. They don't. Own and borrowed changes grow almost alike for about four blocks. Then the borrowed one fades. The photo's own one holds its size and grows again from
about block 8, and after the last block it is 2.9 times as large as the borrowed one. (That's the geometric mean over the photos: in it, a photo with twice the size and one with half the size cancel out.)

"Almost alike in size" doesn't mean that the first blocks treat the two alike. We only measured how long the differences are, not which way they point.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Is it the size after all?

After the last blocks the photo's own change is much larger than the borrowed one. Perhaps that's all there is to it: CLIP turns the borrowed change down, and a small change does nothing. You can test this. Take the difference
the borrowed change makes after some block, stretch it to the size of the photo's own difference, add it to the clean state, and let CLIP go on from there.

`match_length` does the stretching. `other` and `own` are differences of shape `(photos, 50, 768)`, and every token of `other` gets the length `own` has at the same token. It's one factor per token, so its direction stays.

`utils.scores_from(clip, states, block)` does the rest: it lets CLIP go on from `states` as if they had come out of `block`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def match_length(
    other: Float[Tensor, "photos tokens d"], own: Float[Tensor, "photos tokens d"]
) -> Float[Tensor, "photos tokens d"]:
    """`other`, with every token brought to the length of `own` at the same token."""
    return other * own.norm(dim=-1, keepdim=True) / other.norm(dim=-1, keepdim=True).clamp_min(1e-9)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** the photo's own difference makes CLIP wrong on nearly every photo, at any block. How many of the photos will the stretched one get wrong?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Wrong answers when CLIP goes on from the clean state plus a difference of the same length:

after block                   own change    another photo's change          random direction
0                   90 of 92 [92%, 100%]          3 of 92 [1%, 9%]          0 of 92 [0%, 4%]
2                   90 of 92 [92%, 100%]          3 of 92 [1%, 9%]          2 of 92 [0%, 8%]
4                   90 of 92 [92%, 100%]          3 of 92 [1%, 9%]         4 of 92 [1%, 11%]
6                   90 of 92 [92%, 100%]          3 of 92 [1%, 9%]         4 of 92 [1%, 11%]
8                   90 of 92 [92%, 100%]          2 of 92 [0%, 8%]          2 of 92 [0%, 8%]
10                  90 of 92 [92%, 100%]          3 of 92 [1%, 9%]          2 of 92 [0%, 8%]
12                  90 of 92 [92%, 100%]         6 of 92 [2%, 14%]         7 of 92 [3%, 15%]</pre>

</details>

##### Question - what can you say now, and what not yet?

<details>
<summary>Answer</summary>

Size isn't the reason. The stretched difference is as long as the photo's own one at every token, and it still changes few answers, about as few as a random direction does. What the borrowed change lacks is the
right direction for this photo. (The first column is a check of the method, not a finding: clean state plus own difference is the attacked photo's own state.)

So we can say: in CLIP ViT-B/32, an attack made for another photo changes the patches almost as much as the photo's own attack for about four blocks. Then it fades. Matching the length alone rarely changes the
answer.

We can't say that the attack wins *because* its change in the patches grows. We've only seen the two go together, and the answer is read from the class token. And we can't say it about image models in general: we've looked at one
model, and the gap may open at another depth elsewhere.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Do changes made for CLIP fool SigLIP?

Your changes were made for one model, with that model's own gradient. SigLIP ViT-B/16 has other weights, other training images, another loss and smaller patches ([12.1](../part1_clip_siglip/12.1_CLIP_and_SigLIP_from_Scratch_exercises.ipynb)). If a change made for CLIP fools SigLIP as well, the two models share
a weakness. If not, the change is about CLIP alone.

**Make a prediction first:** take the photos both models name right, and changes made for CLIP at 1/255, 4/255 and 16/255. How many will SigLIP lose? The control is the same change with its pixels shuffled.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">SigLIP names 88 of CLIP's 92 photos right. Of these, still right:

size (1/255)      CLIP, own attack   SigLIP, CLIP's change    SigLIP, shuffled
1                                2                      87                  88
4                                0                      84                  87
16                               0                      77                  86</pre>

</details>

##### Question - do they fool SigLIP?

<details>
<summary>Answer</summary>

Hardly. At 1/255 SigLIP still names 87 of the 88 photos right, and 84 at 4/255, about as many as with the shuffled change. Only at 16/255, where you can see the change, does it lose 11 photos, against 2 with the
shuffled one. So a small part carries over, and most of what fools CLIP is about CLIP.
</details>

This doesn't show that SigLIP is safe. We made these changes for CLIP alone, without trying to make them carry over, and we haven't attacked SigLIP with its own gradient. You can: put `siglip_scores` into `many_steps`.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Is it a bug?

It's tempting to say that CLIP looks at meaningless noise. [Ilyas et al. (2019)](https://arxiv.org/abs/1905.02175) tested that idea. They took training photos of CIFAR-10, a set of small photos in ten classes, attacked them towards a class chosen beforehand, and
gave them that class as their new label. To us such a label usually looks wrong: a photo of a dog, say, with the label "cat". Only the tiny change fits it. Then they trained a fresh network on this set and tested it on ordinary, unchanged
photos with their true labels. When the target classes were drawn at random, it got 63.3% right, where guessing gives 10% and normal training 95.3%.

##### Question - what must be true of the tiny changes for this to work?

<details>
<summary>Answer</summary>

They must contain something that also helps on ordinary photos. The fresh network saw no other link between picture and label. So the changes aren't just noise that happens to confuse one network: they use patterns that really do go together with
the classes, which networks pick up and we don't notice. The title says it: adversarial examples "are not bugs, they are features".

Whether this holds for CLIP and our photos is open. We haven't tested it.
</details>

## Can a model be trained to resist?

Yes, at a price. The usual way is **adversarial training** ([Madry et al., 2017](https://arxiv.org/abs/1706.06083)): attack the training photos while you train, and learn from the attacked copies.
[Schlarmann et al. (2024)](https://arxiv.org/abs/2402.12336) trained CLIP's image encoder on attacked photos. On the zero-shot tasks they test, the original CLIP falls from 73.1% to 0.0% on average under attacks of 2/255 and 4/255. They also put their encoder into
LLaVA, a language model that sees through CLIP's eyes: it then loses some accuracy on clean photos, and keeps far more of it under attack.

## Things to try

- **Which photos resist?** Find each photo's smallest successful size. Does the margin predict it, or does the size of the gradient do better?
- **One change for all photos.** Every change in this lesson was made for one photo. Can you find a single change of at most 8/255 that fools CLIP on most held-out photos? What do its parts look like?
- **Where does the wrong name appear?** Put the attacked photo's class token or its patch tokens into the clean photo's run, block by block, with the tools from [12.4]. Which control tells you that this is about the attack, and
  not simply how CLIP reads every photo?
- **A better attack on the vote.** Use more draws per step, more steps, or the same noise for a few steps in a row. At 4/255, how low can you push the vote? What must stay true at 0.31/255?
- **Defend the photo instead.** Save the attacked copy as a JPEG, blur it, or shrink it and enlarge it again. Does the right name come back? Then attack again, this time through your defence. (Rounding has no useful
  gradient. What did Part 2 teach you about that?)

<details>
<summary>What we found with JPEG and with random resizing</summary>

These numbers come from separate, longer runs that aren't in this notebook. We used the 92 photos and changes of at most 1/255 per value. Every attacked copy was saved as a real JPEG at quality 25, and CLIP named what came out.

| Who attacks | Photos still named right |
|---|---|
| Somebody who doesn't know about the JPEG step | 83 of 92 (90%, interval 82% to 95%) |
| Somebody who knows, but pretends that JPEG does nothing when taking the gradient (best of several tries) | 57 of 92 (62%, 51% to 72%) |
| Somebody who rebuilds JPEG step by step, and pushes mostly on the values closest to a rounding border | 0 of 92 (0% to 4%) |

The defence is the same in all three rows, and only the attacker got better. After the second row we had already written down that JPEG helps. We were wrong.

We also tried shrinking each photo to a random size at a random place. After 300 steps of the best attack we tried, 49% of the answers were still right, averaged over 20 random draws per photo.
That's all we know about it. The second row of the table looked good too.
</details>

## What this lesson doesn't show

- **Few photos.** 123 photos from 43 classes, each with one clear object. The intervals say what the counts allow for photos like these. They say nothing about other kinds of photos.
- **One model.** CLIP ViT-B/32 with one caption per name. Larger models and better captions start from a higher accuracy. We haven't attacked them.
- **One kind of limit.** Every value may move a little, and we count the largest move. An attacker with a printer and a sticker works under other rules, and so does a word on a card ([12.2]).
- **An attacker who knows everything.** We used CLIP's own weights. Someone who can only send photos and read answers needs other methods.
- **An attack only gives an upper limit.** "2 of 92 photos survive" means that this attack didn't fool two photos. A better one might.
- **The exact edge depends on the machine.** The band from 87 to 104 is worked out for one number, $e^{-m}$, and a gradient is the result of many calculations. The band held on the one graphics card and the one processor we measured. Where inside it the gradient vanishes depends on how a device rounds, and those two differ there.

## The small print of the guarantee

Guarantees get quoted without their conditions. Here are the rest of ours:

- It covers changes whose Euclidean length is below $R$. Small rotations, shifts or a new crop are long changes in this sense, so it says nothing about them.
- It's about the vote, not about plain CLIP.
- It can be wrong, with a probability of at most **0.001 for each photo**, because the share was measured on a sample. For 123 photos that adds up to at most about 0.12 wrong guarantees to expect.
- A guaranteed name can be a wrong name. Of the 44 photos whose radius covers 0.31/255, the vote has 6 wrong from the start. In our longer run with noise 0.5, one photo got a radius of 1.60 for "skis". It shows
  a person on skis, and its label is "person".

At noise 0.25 no radius reaches the ten-step changes of Part 1. What would it cost to cover them? We tried it in a separate, longer run that isn't in this notebook. We used noise 0.5, and 10,000 votes for each of the 18 photos whose first 1,000 votes were nearly unanimous. (We didn't spend 10,000 votes on the other 105.) Five photos, a stop
sign, a horse, an airplane, a clock and a zebra, are named right with a radius above 1.52. No change of 1/255 per value, by any attack, can take the majority from the right name on those five. In exchange, CLIP has to see through twice the noise:
the vote names 27 of 123 photos right with a guarantee, however small. At noise 0.25 it was 77, as in the table at the end of Part 3.

## Further reading

- Goodfellow, Shlens and Szegedy (2014), [*Explaining and Harnessing Adversarial Examples*](https://arxiv.org/abs/1412.6572): the fast gradient sign method, and why many tiny changes add up.
- Madry et al. (2017), [*Towards Deep Learning Models Resistant to Adversarial Attacks*](https://arxiv.org/abs/1706.06083): projected gradient descent, random starts, adversarial training.
- Papernot et al. (2015), [*Distillation as a Defense to Adversarial Perturbations against Deep Neural Networks*](https://arxiv.org/abs/1511.04508), and Carlini and Wagner (2016),
  [*Defensive Distillation is Not Robust to Adversarial Examples*](https://arxiv.org/abs/1607.04311): the true story behind Part 2.
- Athalye, Carlini and Wagner (2018), [*Obfuscated Gradients Give a False Sense of Security*](https://arxiv.org/abs/1802.00420): how to recognise a defence that hides the gradient.
- Carlini et al. (2019), [*On Evaluating Adversarial Robustness*](https://arxiv.org/abs/1902.06705): a checklist to go through before you claim that something is robust.
- Cohen, Rosenfeld and Kolter (2019), [*Certified Adversarial Robustness via Randomized Smoothing*](https://arxiv.org/abs/1902.02918): the theorem behind Part 3. On ImageNet, with $\sigma$ = 0.25, 49% of the photos are named right with a guarantee at radius 0.5.
- Ilyas et al. (2019), [*Adversarial Examples Are Not Bugs, They Are Features*](https://arxiv.org/abs/1905.02175).
- Schlarmann et al. (2024), [*Robust CLIP*](https://arxiv.org/abs/2402.12336).
'''
