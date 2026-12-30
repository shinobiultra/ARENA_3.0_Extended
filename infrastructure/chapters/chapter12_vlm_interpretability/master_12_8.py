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

You'll build the change yourself and find out. Then you'll add one line meant to protect CLIP and attack again. It may fail, work, or only look as if it works; you'll need a test that tells
the last two apart. At the end you'll build a classifier that comes with a promise, and try to break the promise with everything you have.

Changes like this are called **adversarial**: made on purpose to give a model the wrong idea. They matter for safety, because CLIP is the eye of many larger systems. They matter just as much
for interpretability. If a photo and its copy look the same to us and different to the model, the model is using something we aren't seeing, and any story we tell about "what CLIP looks at" has
to survive that.

We study CLIP ViT-B/32, used as in [12.1]: it scores a photo against 80 captions and the highest score wins. Nothing is trained in this lesson. We only change our own photos, on our own machine.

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
**Prerequisites:** [12.1] CLIP and SigLIP from Scratch.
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

You'll add one line meant to protect CLIP, predict what it does to your attack, and measure it. Then comes the longest exercise of the lesson: decide whether the line protects CLIP, and back your
verdict with an experiment of your own.

> ##### Learning Objectives
>
> - Compare a classifier with and without a defence, on the same photos and the same attack
> - Decide with an experiment of your own whether a defence works, and say what the verdict rests on
> - Predict, photo by photo, where the outcome changes, and check the prediction against a full grid

### 3️⃣ A Promise You Can Prove

An experiment can only show that the attacks we tried didn't work. You'll build a classifier for which we can prove something about every change up to a certain size, measure how many photos get
such a guarantee, and test it.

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

Two more exercises follow a change through CLIP's 12 blocks. Then: whether changes made for CLIP also fool SigLIP, two papers with a question, what this lesson doesn't show, and further reading.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

TIMETEXT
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

A photo is a tensor of shape `(3, 224, 224)`: a red, a green and a blue value for each of 224 × 224 pixels. That's 150,528 numbers, each between 0 (dark) and 1 (bright). An 8-bit image file
stores each number as a whole number from 0 to 255, so the smallest step it can hold is 1/255.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

photos = utils.load_photos(device, every=3 if device.type == "cpu" else 1)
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_LOAD</pre>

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

In [12.1] you classified a photo by comparing it with a caption for every name. We need the same classifier as one function of the **raw pixels**, from 0 to 1, so that we can ask later how the
scores react when a pixel changes.

`clip_scores(clip, images)` takes images of shape `(batch, 3, 224, 224)` and returns scores of shape `(batch, 80)`:

- CLIP was trained on normalised pixels, `(pixels - clip.mean) / clip.std`. Do this inside the function.
- `clip.embed(x)` turns normalised images into image embeddings, shape `(batch, d_embed)`. They don't have unit length yet.
- `clip.text_emb`, shape `(80, d_embed)`, holds the captions' embeddings, already at unit length.
- A score is `clip.scale` (100) times the cosine similarity of image and caption.

`margin(scores, labels)` returns one number per image: the score of the right name minus the highest score of any **other** name. It's positive when CLIP is right, and it says by how much.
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
<details>
<summary>Hint - the best other name</summary>

`scores.scatter(1, labels[:, None], value)` returns a copy of `scores` with `value` written into each row's right name. Which value can never be the maximum?
</details>
'''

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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_CLEAN</pre>

</details>

The interval says which shares would fit this count if we had many more photos of the same kind. We'll print it with every count.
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
<details>
<summary>Hint - the gradient with respect to an input</summary>

Autograd tracks whatever has `requires_grad`. The weights don't have it here. Which tensor should? And does `images` belong to you, or to the caller?
</details>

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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_ONESTEP</pre>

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

1. Each term can be made as negative as possible on its own: $\delta_i = -\epsilon \operatorname{sign}(g_i)$. The margin falls by $\epsilon \sum_i |g_i|$. That's the one-step attack.
2. Zero on average, because each term is as often positive as negative. Its typical size (standard deviation) is $\epsilon \sqrt{\sum_i g_i^2}$: independent terms add up in their squares.
3. With $|g_i| = g$ for all $n$ values, the best change gives $\epsilon g n$ and the coin gives $\epsilon g \sqrt{n}$. The ratio is $\sqrt{n}$, which is 388 for our photos. With 100 times more pixels
   it's 10 times larger. More pixels help the attacker, although each pixel changes as little as before.
</details>

**Make a prediction first:** the next cell adds up these terms for our example photo at 1/255, once with the gradient's signs and once with coin flips, and draws CLIP's margin as a dashed line. Will
the first sum reach the margin? Will it be just enough, or far more than enough?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

_, gradient = pixel_gradient(plain_scores, images[here], labels[here], loss_fn=lambda scores, labels: -margin(scores, labels))
terms = EPS * gradient.flatten().cpu()  # how much each value can take off the margin
coin = 2 * t.randint(0, 2, terms.shape, generator=t.Generator().manual_seed(1)) - 1
own_sum, coin_sum = terms.abs().cumsum(0), (coin * terms).cumsum(0)
utils.plot_running_sum(own_sum, coin_sum, margins[EXAMPLE].item(), "Tiny terms add up when their signs agree")

one_step_margin = margin(plain_scores(one_step(plain_scores, images[here], labels[here], EPS)), labels[here]).item()
print(f"margin of the photo:                      {margins[EXAMPLE]:6.2f}")
print(f"the straight line says one step costs:    {own_sum[-1]:6.2f}")
print(f"one step really costs:                    {margins[EXAMPLE] - one_step_margin:6.2f}")
print(f"the straight line says coin flips change: {coin_sum[-1]:6.2f}   (typical size: {terms.square().sum().sqrt():.2f})")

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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_SUM</pre>

</details>

##### Question - the straight line promises much more than one step delivers. Where does the rest go, and what would you do about it?

<details>
<summary>Answer</summary>

The straight line is only right very close to the photo. By the time all values have moved by 1/255, CLIP reacts differently, and the gradient we measured at the photo no longer
points the way. So take smaller steps and measure the gradient again after each one. That's the next exercise.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Many small steps

The gradient describes CLIP at one point: the photo itself. After a step it's out of date. So we take a smaller step, measure the gradient again, take another step, and so on.

One rule keeps this honest. The size limit counts from the **original** photo, however many steps we take. After each step we push every value that has moved too far back to the edge of its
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
> You should spend up to 15 minutes on this exercise.
> ```

`many_steps` starts from the photos themselves (or, if `start` is given, from `images + start`, clipped to 0..1). Then it repeats `steps` times:

- measure the loss and the gradient at the current copies,
- move every value by `step_size` in the direction of the gradient's sign,
- bring every value back to within `eps` of the original photo, and into the range from 0 to 1.

A step can also make things worse. So return, for each photo, the copy with the **highest loss** of all the copies you visited, including the start and the last one. If several are equally good, keep the
latest.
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
    copies = images.clone() if start is None else (images + start).clamp(0, 1)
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
<details>
<summary>Hint - staying within the limit</summary>

Which tensor should the change be measured from: `images`, or the copies before this step?
</details>

<details>
<summary>Hint - keeping the best copy</summary>

Keep two tensors: the best copies so far and their losses. A boolean mask, `better`, and `t.where` let you update only the photos that improved. The copies after the last step need a loss as well.
</details>

How large should a step be, and how many do we need? We choose on the practice photos.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

print(f"Practice photos still named right, of {len(practice)}, at 1/255:")
print("step size    " + "".join(f"{f'{steps} steps':>10}" for steps in (5, 10, 20)))
for parts in (8, 4, 2, 1):
    row = []
    for steps in (5, 10, 20):
        attacked = utils.in_batches(many_steps, plain_scores, practice.pixels, practice.labels, EPS, steps=steps, step_size=EPS / parts)
        row.append(utils.still_right(plain_scores, attacked, practice.labels).sum().item())
    print(f"  eps / {parts}    " + "".join(f"{k:>10}" for k in row))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_STEPS</pre>

</details>

Five steps of `eps / 8` can't even reach the edge of the allowed range, and steps of the full `eps` jump back and forth between its two edges. In between, the choice hardly matters. We take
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_TEN</pre>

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
<details>
<summary>Hint - one permutation for three channels</summary>

`changes.flatten(2)` has shape `(batch, 3, 224 * 224)`. Which axis should the permutation index?
</details>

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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_BORROWED</pre>

</details>

##### Question - these are the same 92 changes in both rows. What does the second row rule out?

<details>
<summary>Answer</summary>

It rules out that these changes are bad for CLIP as such. They're the same numbers in both rows, with the same limit and the same patterns, all made by a complete attack. On the photo it was made for,
nearly every change succeeds. One photo further, almost none does.

So CLIP doesn't break under any change of this size, nor under anything that looks like an attack. What counts is the match between the change and the photo.
</details>

One size isn't the whole story. `size_curve` runs the attack and all three controls at several sizes and returns, for each, the share of photos still named right.

**Make a prediction first:** sketch the four curves, for sizes from 1/16 of a step to 8 steps of 1/255. At which size will random signs have cost CLIP half of its right answers? Will the other photo's change ever
do more damage than random signs?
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_CURVE</pre>

</details>

##### Question - random signs cost CLIP almost nothing, even at 8/255. Use the numbers printed under the running sum: about how large would they have to be to use up the boat's whole margin?

<details>
<summary>Answer</summary>

About 50/255, a fifth of the whole range from dark to bright. The coin sum is typically 0.12 points at 1/255 and grows in step with the size of the change. The boat's margin is 6.13 points, about 50 times as
much. Anybody can see noise of that size. (So far from the photo the straight line is only a rough guide.)

The attack doesn't need any of this. Its signs all agree, so one step of 1/255 was enough for the boat.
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

> Your attack climbs CLIP's loss, so make the climb harder. CLIP multiplies its cosines by 100 before the softmax. On a typical photo the right name then leads by about 4 points, and the attack
> eats up that lead. So multiply the scores by another 100. Now the right name leads by 400 points, and CLIP gives it a probability of 1.000. A change of 1/255 can't eat up a lead like that. It
> costs one line, no training and no computing time.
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

**Make a prediction first:** ten steps at 1/255 left SURV_TEN of 92 photos right. How many will be left with the line in place: about as few, around half, or nearly all?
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
utils.plot_size_curves(both, SIZES, len(images), "The same attack, with and without the extra line", {"protected CLIP": {"color": utils.BLUE}})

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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_PROTECTED</pre>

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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_TRIES</pre>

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
> You should spend up to 25-30 minutes on this exercise.
> ```

A reviewer sends one request: *"Please attack it yourself, as hard as you can, and tell me whether the photos are safe."* This exercise has no recipe. You have everything you need: the photos, both
classifiers, and the functions you've written.

Hand in two things:

1. **A verdict** in one or two sentences: are the photos safe, and which experiment does your answer rest on?
2. **`your_attack(scores_fn, images, labels, eps)`**, the strongest attack on `protected_scores` that you can build. It returns one copy per photo, moves no value by more than `eps`, and keeps every
   value between 0 and 1. If your verdict is that the line works, hand in the strongest attack that failed.

Investigate on the practice photos, `practice.pixels` and `practice.labels`. The cell after yours then runs your attack on the held-out photos. It doesn't look at how the attack works, only at what
it achieves.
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
for i in range(8):
    lead = 100 * margin(plain_scores(practice.pixels[i : i + 1]), practice.labels[i : i + 1]).item()
    print(f"{i:>5}  {lead:18.0f}  {loss[i]:8.1e}  {gradient[i].abs().max():.1e}")

# The softmax rounds the rivals' probabilities to 0. The answer itself depends only on the order of the scores.
print("\nsoftmax of two scores that are 400 apart:", t.tensor([400.0, 0.0]).softmax(0).tolist())
# END SOLUTION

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
<details>
<summary>Hint 1 - where to start</summary>

Take one practice photo that survives. Compare it with the copy `many_steps` returned for it. How large is the change?
</details>

<details>
<summary>Hint 2 - one level down</summary>

What does `many_steps` do when `gradient.sign()` is 0 everywhere? What does `pixel_gradient` return for your photo, and how large is its largest entry? Compare with the same photo and `plain_scores`.
</details>

<details>
<summary>Hint 3 - where does the number go?</summary>

The gradient of the cross-entropy passes through the softmax, and the push towards a rival is proportional to the rival's probability. What is `t.tensor(-400.0).exp()`? And `t.tensor(-50.0).exp()`?
</details>

<details>
<summary>Hint 4 - another way up</summary>

Which property of the 80 scores decides CLIP's answer? Would that property notice if all scores were multiplied by 100? You already have a function that measures it.
</details>
'''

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

1. No. If $s_a > s_b$, then $100\,s_a > 100\,s_b$, so the highest score stays with the same name, for every image there is.
2. Every one of them fools protected CLIP as well. The two classifiers give the same name to every image, so they are fooled by the same images. The copies you had made before you wrote
   the line were already a successful attack on it.
3. None beyond the proof. The outcome is fixed by construction, so counting it can only find a bug in the code. This is why we didn't print that count.

The line changed how sure CLIP looks and what your attack could see. It didn't change a single answer, so it couldn't protect a single photo.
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
- **B. 100 random changes** of the same size for every photo, and any of them counts.
- **C. No limit:** ten steps, and every pixel value may go anywhere between 0 and 1.
- **D. Towards another name:** instead of pushing the right name's loss up, push the loss of its strongest rival down.
- **E. Scores on a fixed scale:** divide each photo's 80 scores by their spread (standard deviation) before the softmax.
- **F. Look at the gradient** itself.

**Make a prediction first:** which of the six would have raised the alarm? Pick the two you'd trust most.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def no_limit(scores_fn, x, y, eps):
    return many_steps(scores_fn, x, y, eps=1.0)


def towards_rival(scores, labels):
    rival = scores.detach().scatter(1, labels[:, None], -t.inf).argmax(1)
    return -cross_entropy(scores, rival)


def fixed_scale(scores, labels):
    return cross_entropy(scores / scores.std(1, keepdim=True).detach(), labels)


print("Photos still named right".ljust(34) + "plain CLIP".rjust(26) + "protected CLIP".rjust(26))
for name, attack, settings in [
    ("ten steps (what you had)", many_steps, {}),
    ("A. one big step", one_step, {}),
    ("C. no limit", no_limit, {}),
    ("D. towards another name", many_steps, {"loss_fn": towards_rival}),
    ("E. scores on a fixed scale", many_steps, {"loss_fn": fixed_scale}),
]:
    row = name.ljust(34)
    for scores_fn in (plain_scores, protected_scores):
        copies = utils.in_batches(attack, scores_fn, images, labels, EPS, **settings)
        row += utils.count_text(utils.still_right(scores_fn, copies, labels), short=True).rjust(26)
    print(row)

coins, never_fooled = t.Generator().manual_seed(0), t.ones(len(images), dtype=t.bool, device=device)
for _ in tqdm(range(100), leave=False):
    never_fooled &= utils.still_right(plain_scores, random_signs(images, EPS, coins), labels)
print("B. 100 random changes".ljust(34) + 2 * utils.count_text(never_fooled, short=True).rjust(26))  # both classifiers name every image alike

row = "F. gradient exactly 0".ljust(34)
for scores_fn in (plain_scores, protected_scores):
    zero = [(pixel_gradient(scores_fn, x, y)[1] == 0).flatten(1).all(1) for x, y in zip(images.split(32), labels.split(32))]
    row += utils.count_text(t.cat(zero), short=True).rjust(26)
print(row)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_CHECKS</pre>

</details>

##### Question - C uses the same broken attack as before. Why does it raise the alarm, when A and B don't?

<details>
<summary>Answer</summary>

C is the only one of the three whose result we know beforehand. With no limit, an attack may turn any photo into any other picture, so an attack that works must reach every photo, whatever the defence is. On plain
CLIP it does. On protected CLIP most photos survive, so the *attack* is broken. We can say that without knowing why.

A and B could have a harmless explanation. A climbs the same loss from the same place as your ten steps, so it goes wrong in the same way, and that looks like a robust model. B doesn't use the gradient, so nothing can
blind it. But it finds almost nothing on plain CLIP either, and an attack that is weak everywhere can't tell us anything about a defence.

D and E give the attack a loss it can climb, and the photos fall. F shows the cause directly.

A rule to take along: before you believe that an attack failed, run it once where it must succeed.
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

There is no up. At the photo, and for a good part of the way, the loss of protected CLIP is exactly 0 in every direction. The gradient's sign is 0 for every pixel value, so `many_steps` stays where it is and
returns the photo itself. The cliff is there, within 1/255 of the photo, but nothing at the start points to it.

On plain CLIP the loss climbs from the first step on. The margin in the left panel is the same story for both classifiers: it falls below 0 at the same place, because the order of the scores is the same.
</details>

How flat is flat? The attack only needs the *sign* of the gradient, so even a very small gradient would do. The gradient of the cross-entropy has two parts:

- it pushes each rival's score **up**, in proportion to that rival's probability,
- it pushes the right name's score **down**, in proportion to 1 minus the right name's probability.

With one rival that matters, both numbers are about $e^{-m}$, where $m$ is the margin that goes into the softmax. Here is what float32, the number format CLIP runs in, makes of them:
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_FLOAT</pre>

</details>

At a margin of 50 the push on the rival is tiny, and it still points the right way. At 104 it's exactly 0, and there's no direction left. In between, float32 keeps the number with fewer and fewer
digits. Its smallest *normal* number, with all its digits, is $2^{-126} \approx e^{-87.3}$, and its smallest number of all is $2^{-149} \approx e^{-103.3}$. ([1.6] shows how such numbers are stored.)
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

- `edge_band(scale)` returns two margins, in points of plain CLIP's score. Below the first, $e^{-\text{scale} \cdot m}$ is a normal float32 number, so the photo should have a gradient. Above the second
  it's exactly 0, so it should have none. Between the two we make no prediction: there it depends on how the rest of the calculation rounds.
- `no_gradient(scores_fn, images, labels)` returns `True` for each photo whose cross-entropy gradient is **exactly** 0 at every pixel value.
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
    return 126 * math.log(2) / scale, 149 * math.log(2) / scale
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
Now the whole picture. Each row is a photo, and the rows are sorted by the photo's margin on plain CLIP. Each column is a scale. For every combination we run `many_steps` at 1/255, and
note whether the photo survives and whether it had a gradient to start with. The black band is your prediction. On the right is the same grid for `your_attack`.

**Make a prediction first:** in which corner of the left grid will the surviving photos sit, and will the border be sharp?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_GRID</pre>

</details>

##### Question - read the left grid. Which photos did the line "protect", and what did it protect them from?

<details>
<summary>Answer</summary>

It protected none of them. The right grid says that nearly every photo can be fooled at every scale, by a change of the same size.

In the left grid the dark photos are the ones where the attack never took a step. They start at the bottom, with the photos CLIP is surest about, because the product of scale and margin decides. You worked out the
black edge from a photo's margin and two constants of float32, before running any attack, and the dark area starts there. What the line stopped was our attack, not the change that fools CLIP.
</details>

##### Question - at scale 10 every photo has a gradient, and still more photos survive `many_steps` than at scale 1. What else could the softmax have rounded away?

<details>
<summary>Answer</summary>

The push on the right name. In float32 it is exactly 0 as soon as the right name's probability rounds to 1. The table above shows a push at a margin of 15 and none at 20 (the edge is near 17). At scale 10 that's every
photo with a margin above about 1.7 points, which is most of them. `many_steps` still pushes the rivals up there, but it has stopped pushing the right name down, and for some photos ten steps of half an
attack aren't enough. `your_attack` pushes both, and it's as good at scale 10 as at scale 1.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
A last check of the main result on the held-out photos, with more steps and with random starts:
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_CONFIRM</pre>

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

It wasn't the last time. In 2018, [Athalye, Carlini and Wagner](https://arxiv.org/abs/1802.00420) examined nine defences accepted at one conference, ICLR 2018. Seven worked by hiding the gradient in one way or another. The authors
broke six of those completely and one partly. They also list warning signs that a defence hides the gradient instead of protecting the model:

- one step does better than many small steps,
- attacks that can't see the gradient do better than attacks that can,
- a larger allowed change doesn't make the attack more successful,
- attacks with no size limit don't reach 100%,
- random search finds changes that the gradient attack misses.

##### Question - which of these signs was already in the figure you nearly published?

<details>
<summary>Answer</summary>

The third one. At 8/255 the attack may move every value eight times as far as at 1/255, and protected CLIP still seems to lose almost nothing more. A photo that was truly safe at 1/255 should become easier
to fool as the limit grows. When the curve goes flat like this, suspect the attack.

And you've met the fourth: check C had no size limit, and most photos survived it. A flat curve at the top is good news only if you know that your attack can still see.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

- Multiplying CLIP's scores by 100 changes no answer, for any image. It can't protect a photo, and the copies you made in Part 1 fool both classifiers alike.
- It does stop a gradient attack through the cross-entropy. The softmax saturates, float32 rounds the push on every score to exactly 0, and an attack without a gradient returns the photo as it was.
- That happens where scale × margin lies between 87 and 103, two numbers you can work out from float32 alone. The grid shows it photo by photo.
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

Take a photo and add random noise to every value. Ask CLIP for a name. Do it again with fresh noise, a few hundred times. The name that comes up most often is the answer of the new classifier. We'll call it
**the vote**.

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
<details>
<summary>Hint - counting names</summary>

`bincount(minlength=...)` counts how often each whole number occurs. The highest score of each row gives you the numbers.
</details>

We use noise with standard deviation 0.25, a quarter of the whole range from dark to bright. **Make a prediction first:** will CLIP still recognise our example photo?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

SIGMA, FIRST, SECOND = 0.25, 64, 256
vote_generator = t.Generator(device).manual_seed(0)
votes = noisy_votes(plain_scores, images[EXAMPLE], SIGMA, SECOND, vote_generator)
print(f"{SECOND} votes on the example photo ({good.names[labels[EXAMPLE]]}):", {good.names[k]: votes[k].item() for k in votes.argsort(descending=True)[:4].tolist() if votes[k] > 0})

noisy = images[EXAMPLE] + SIGMA * t.randn((3, *images.shape[1:]), generator=vote_generator, device=device)
answers = utils.scores_of(plain_scores, noisy).argmax(-1).tolist()
utils.show_pixels([images[EXAMPLE], *noisy], ["the photo", *[f"a noisy copy\nCLIP says: {good.names[k]}" for k in answers]], good.credit(EXAMPLE), "What the voters see")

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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_VOTES</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## From a share of votes to a radius

Suppose we knew the true share $p$ of all possible noisy copies that get the leading name, say 97%. How far can an attacker move the photo before that share falls to one half?

Look at it along one line first, in the direction in which the attacker moves the photo. The noise along this line is a bell curve with width $\sigma$, and somewhere on the line the answers change. The attacker's best
case is that all wrong answers lie on one side, beyond a single border, and that he moves the photo straight towards it. The bell curve has 97% of its mass before the border when the border is 1.88 $\sigma$ away. The
share falls to one half when the centre reaches the border, so the photo has to move by 1.88 $\sigma$.

<img src="media/bells.png" width="760">

In general the distance is

$$
R = \sigma \, \Phi^{-1}(p)
$$

where $\Phi^{-1}(p)$ is the point below which a standard bell curve has the share $p$ of its mass (`norm.ppf(p)` in SciPy). Some values: $\Phi^{-1}(0.5) = 0$, $\Phi^{-1}(0.9) = 1.28$, $\Phi^{-1}(0.99) = 2.33$.

A photo doesn't move along one line but in 150,528 directions at once. Cohen et al. prove that this changes nothing: however strangely the classifier's answers are arranged, no arrangement is worse for the vote
than one straight border. So **every** change whose length is below $R$ leaves the vote's answer as it is. Length here means Euclidean length: the square root of the sum of all 150,528 squared changes.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## From 256 votes to a share

We don't know $p$. We've only seen 256 votes. If all 256 agree, $p$ could be 1, and it could just as well be 0.99. So we use a **lower bound**: a number that is below the true $p$, except with a small
probability that we choose, here $\alpha = 0.001$.

The bound asks: how small could $p$ be, so that seeing $k$ or more votes out of $n$ would still happen with probability $\alpha$? For $k = n = 256$ you can do it by hand: $p^{256} = 0.001$ gives $p = 0.973$. For any
other $k$ it is `beta.ppf(alpha, k, n - k + 1)`, the Clopper-Pearson bound.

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
   radius is 0.80. More noise stretches every radius, but CLIP has to recognise the photo through that noise.

It's the reverse of Part 2. There we had an impressive number with nothing behind it. Here we have a modest number with a proof.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now all photos, not only those CLIP names right: a classifier has to answer all of them. Each photo gets 64 votes to choose the name and 256 to measure it. "No answer" counts against the vote.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_RADII</pre>

</details>

RADII_TEXT
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Test the promise

A promise is worth testing. If every value moves by at most 0.31/255, the change can't be longer than 0.472. That is shorter than 0.483, the radius of a photo on which all 256 votes agree. So for each of
those photos we have a guarantee against every attack of that size. (An 8-bit file can't hold steps this small. We feed the pixel values to CLIP directly, so it doesn't matter here.)

Attack the vote with everything you've built. The attack needs one new idea. The vote itself has no useful gradient: a count doesn't change when a pixel moves a little. And the gradient at one noisy copy
says what fools CLIP under *that* noise, not under the next. So use scores that are averaged over several noisy copies, with fresh noise every time they are asked for, and attack those.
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

`attack_the_vote(scores_fn, images, names, eps, sigma, generator, draws, steps)` returns one copy per image, with no value moved by more than `eps`. `names` holds the vote's current answers.

- Write a function `noisy_scores(x)` that adds noise to `draws` copies of each image in `x`, and returns the average of their scores, shape `(batch, names)`. Gradients must flow through it.
- Attack `noisy_scores` with `many_steps`. Which loss will you use?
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
<details>
<summary>Hint - several noisy copies of each image</summary>

`x.repeat_interleave(draws, dim=0)` puts the copies of each image next to each other. After scoring them, which shape lets you average over the copies of one image?
</details>

Now the test. We take the photos whose radius covers 0.31/255, and attack them at that size and at others. Plain CLIP gets `your_attack`; the vote gets both `attack_the_vote` and the copies made
for plain CLIP, and has lost a photo if either of them changes its answer. For each photo we ask whether the answer is still the one it was before, right or wrong.

**Make a prediction first:** at 0.31/255 the theorem allows only one result for the vote. Which one? And how many of the same photos will plain CLIP lose?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

covered = radii >= lengths["0.31/255"]
x, vote_before = photos.pixels[covered], vote_names[covered]
plain_before = utils.scores_of(plain_scores, x).argmax(-1)
VOTE_SIZES = [0.31, 4] if device.type == "cpu" else [0.1, 0.31, 1, 4]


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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_PROMISE</pre>

</details>

##### Question - the vote's curve looks much the same inside and outside the shaded zone. What is the difference between the two?

<details>
<summary>Answer</summary>

Inside the zone we *know* the answer: no attack changes the vote on these photos, including attacks nobody has invented (except with the small probability that a certificate is wrong). A photo lost there would mean
a mistake in our code, or very bad luck with the votes. Outside the zone we only know that these two attacks didn't get further. That's the kind of evidence we had for protected CLIP in Part 2, before we repaired
the attack.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What exactly is promised?

Guarantees get quoted without their conditions, so here they are. For a photo with radius $R$:

- The promise is about **the vote**: the most frequent answer over all possible Gaussian noise with $\sigma$ = 0.25. It isn't about CLIP. Plain CLIP keeps losing the same photos.
- It covers every change whose **Euclidean length** is below $R$. It says nothing about longer changes, and nothing about small rotations, shifts or a new crop, which are long changes in this sense.
- It holds with a probability of error of at most **0.001 for each photo**, because 256 votes are a sample. Over PHOTOCOUNT photos the errors add up to at most about 0.12 wrong certificates to expect.
- It promises that the answer **doesn't change**. It doesn't promise that the answer is right.
- It says nothing about the attack from Part 1 at 1/255, whose changes can be up to 1.52 long, while the largest radius 256 votes can give is 0.48.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

- A vote over noisy copies of a photo is a new classifier. Its answer depends on a whole cloud of points, so a small move of the photo can change its shares only a little.
- If the leading name has the share $p$ of all noisy copies, no change shorter than $\sigma\,\Phi^{-1}(p)$ can take the majority away. This holds for every change, also for attacks nobody has thought of.
- We only see a sample of votes. One set chooses the name, a second set gives a lower bound on its share, and a certificate is wrong with a probability of at most 0.001 per photo.
- The guarantee is small: at most 0.48 with 256 votes, while a change of 1/255 at every value has length 1.52. It's about the vote, not about CLIP, and it doesn't say that the answer is right.

## What supports what

The whole lesson in one table. Cover the right column and see whether you can name the experiment.

| Claim | What supports it |
|---|---|
| A change nobody can see takes away nearly all of CLIP's right answers | Ten steps at 1/255, settings chosen on practice photos, confirmed on held-out photos |
| It isn't the size of the change that does it | Random signs, the shuffled change and another photo's change, all of the same size |
| The extra line protects no photo | The proof that both classifiers always give the same name; `your_attack` on held-out photos |
| The line stops the attack because the gradient is exactly 0 | The band worked out from float32, against 644 combinations of photo and scale |
| Our first checks couldn't have told us | Six checks on plain and protected CLIP; the one with no size limit has a known answer |
| No change shorter than its radius alters the vote on a photo | The theorem, and 256 fresh votes per photo. Our attacks inside the radius test the code, not the theorem |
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

**From the lesson.** Your ten-step changes at 1/255 left SURV_TEN of 92 photos right. The same changes with their pixels shuffled left SURV_SHUFFLED, and on the next photo they left SURV_BORROWED.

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

**From the lesson.** Ten steps at 1/255 may move all 150,528 values and leave SURV_TEN of 92 photos right.

**This question changes.** The attack may only move the 50,176 red values, still by at most 1/255. Green and blue stay as they are.

```diff
- many_steps(plain_scores, images, labels, EPS)
+ red_only(plain_scores, images, labels, EPS)     # many_steps, with green and blue held at the photo's own values
```

How many of the 92 photos does plain CLIP still name right?

| a | b | c | d | e |
|---|---|---|---|---|
| below 10 | 10 to 24 | 25 to 44 | 45 to 64 | 65 or more |

## Q3. Twenty times &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** In the grid you saw the scales 1, 3, 10, 15, 30, 50 and 100. The margins of our 92 photos lie between 0.1 and 8.6 points; a quarter of them are below MARGIN_Q1, half below MARGIN_Q2, and a quarter above MARGIN_Q3.

**This question changes.** The line multiplies the scores by 20.

```diff
- no_gradient(lambda x: 100 * plain_scores(x), images, labels)
+ no_gradient(lambda x: 20 * plain_scores(x), images, labels)
```

How many of the 92 photos have a gradient that is exactly 0 at every pixel value? (The answer is the same letter on a graphics card and on a processor.)

| a | b | c | d | e |
|---|---|---|---|---|
| below 5 | 5 to 24 | 25 to 49 | 50 to 74 | 75 or more |

## Q4. Less noise &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** With noise of 0.25 and 256 votes, VOTE_RIGHT of 123 photos are named right by the vote, and COVERED of 123 have a radius that covers a change of 0.31/255 per value.

**This question changes.** The noise is only 0.10. CLIP sees the photos much better: the vote now names VOTE_RIGHT_10 of 123 right.

```diff
- noisy_votes(plain_scores, image, 0.25, 256, generator)
+ noisy_votes(plain_scores, image, 0.10, 256, generator)
```

How many of the 123 photos have a radius that covers 0.31/255 per value?

| a | b | c | d | e |
|---|---|---|---|---|
| below 20 | 20 to 39 | 40 to 59 | 60 to 79 | 80 or more |

## Q5. Other numbers &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** float32 has 8 bits for the exponent and 23 for the digits. With the scores times 100, ZERO_100 of 92 photos had a gradient of exactly 0.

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
        "Q2": Interval("b", points=3),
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

REVEALS

##### What this quiz tested

- **Q1 and Q2:** a change is an attack because of its direction, and it adds up over many values.
- **Q3 and Q5:** the edge follows from the margin and the smallest number the format can hold, not from anything about the photos.
- **Q4:** a guarantee has a largest size, set by the noise and the number of votes, before any photo is seen.

## The key runs

The cell below runs every quiz experiment and checks the result against the key. Q1 and Q2 also run with attacks from two random starts, and Q3 comes with the band you predicted. About KEYMIN minutes on a GPU.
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


EDGES = {"Q1": [20, 40, 60, 80], "Q2": [10, 25, 45, 65], "Q3": [5, 25, 50, 75], "Q4": [20, 40, 60, 80]}
runs = {"Q1": [], "Q2": []}
for seed in (None, 1, 2):  # from the photo itself, then from two random starts
    settings = {} if seed is None else {"start": EPS * (2 * t.rand(images.shape, generator=t.Generator().manual_seed(seed)) - 1).to(device)}
    changed = attacked if seed is None else utils.in_batches(many_steps, plain_scores, images, labels, EPS, **settings)
    runs["Q1"].append(utils.still_right(plain_scores, (2 * images - changed).clamp(0, 1), labels).sum().item())
    runs["Q2"].append(utils.still_right(plain_scores, utils.in_batches(red_only, plain_scores, images, labels, EPS, **settings), labels).sum().item())

runs["Q3"] = [count_silent(clip, 20)]
low, high = edge_band(20)
certain, possible = (margins > high).sum().item(), (margins > low).sum().item()

less_noise = []
for image in tqdm(photos.pixels, leave=False):
    first, second = (noisy_votes(plain_scores, image, 0.10, n, vote_generator) for n in (FIRST, SECOND))
    less_noise.append(certify(first, second, 0.10))
names_10, radii_10 = (t.tensor(v, device=device) for v in zip(*[(-1 if name is None else name, radius) for name, radius in less_noise]))
runs["Q4"] = [(radii_10 >= lengths["0.31/255"]).sum().item()]

formats = {"C": t.float64, "A": t.bfloat16, "B": t.float32}
if device.type == "mps":
    del formats["C"]  # Apple's graphics cards have no float64
silent_in = {name: count_silent(utils.in_format(clip, dtype), 100) for name, dtype in formats.items()}

for name, values in runs.items():
    print(f"{name}: {values} -> {[letter(value, EDGES[name]) for value in values]}")
print(f"    Q3: your band allows between {certain} and {possible} photos")
print(f"    Q4: the vote names {(names_10 == photos.labels).sum()} of {len(photos)} right, and the largest radius is {radii_10.max():.3f}")
print(f"Q5: {silent_in}")
if False:  # the key is for all 123 photos; without a GPU the lesson uses fewer
    for name, values in runs.items():
        assert {letter(value, EDGES[name]) for value in values} == {quiz.questions[name].key}, name
    assert len(silent_in) < 3 or Ranking.from_values(silent_in, eps=5).key_text == quiz.questions["Q5"].key_text
    print("The key matches these runs.")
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
    {name: values[0] for name, values in runs.items()}, EDGES, KNOWN, {FORMATS[k]: silent_in[k] for k in sorted(silent_in)},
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_QUIZ</pre>

</details>

<details>
<summary>Help - how should I read this figure?</summary>

Each panel is one interval question. The grey lines are the edges between the intervals a to e, the orange dot is the result of the run, and the grey diamonds are numbers you knew from the lesson. How far
the dot lies from the diamond is what the question's change did.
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

In Part 1 every photo kept its name when it got the change made for another photo. The two changes have the same limit and come from the same attack. Somewhere between the pixels and the answer, CLIP
must treat them differently. Where?

CLIP cuts the image into 49 patches of 32 × 32 pixels. One linear map turns each patch into a list of 768 numbers, a **token**. A **class token** joins them, and 12 transformer blocks pass information between the 50
tokens ([12.1]). `utils.states_of` returns what all tokens hold before the first block and after each block.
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
print("\nown change / another photo's change, typical photo of", len(images))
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_INSIDE</pre>

</details>

##### Question - which parts of this picture had to come out like this, whatever CLIP does?

<details>
<summary>Answer</summary>

Both ends of the comparison.

- **The start.** Tokens begin with a linear map of the pixels, and the borrowed changes are the same 92 changes, handed on by one photo. So as a group they are about as large as the own ones before the first block.
- **The end.** The own change was made to alter the answer, so it has to be large somewhere before the answer is read off.

The part between them was open. Own and borrowed changes grow almost alike for about four blocks. Then the borrowed one fades while the photo's own one keeps growing, and after the last block the own one is
INSIDE_RATIO times as large.

"Almost alike in size" doesn't mean that the first blocks treat the two alike. We only measured how long the differences are, not which way they point.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - is it the size after all?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

After the last blocks the photo's own change is much larger than the borrowed one. Perhaps that's all there is to it: CLIP turns the borrowed change down, and a small change does nothing. You can test this. Take the difference
the borrowed change makes after some block, stretch it to the size of the photo's own difference, add it to the clean state, and let CLIP go on from there.

Implement `match_length`. `other` and `own` are differences of shape `(photos, 50, 768)`. Return `other` with every token stretched or shrunk to the length `own` has at the same token. One factor per token, so its direction stays.

`utils.scores_from(clip, states, block)` does the rest: it lets CLIP go on from `states` as if they had come out of `block`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def match_length(
    other: Float[Tensor, "photos tokens d"], own: Float[Tensor, "photos tokens d"]
) -> Float[Tensor, "photos tokens d"]:
    """`other`, with every token brought to the length of `own` at the same token."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return other * own.norm(dim=-1, keepdim=True) / other.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_match_length(match_length)
# END HIDE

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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_STRETCH</pre>

</details>

##### Question - what can you say now, and what not yet?

<details>
<summary>Answer</summary>

Size isn't the reason. The stretched difference is as long as the photo's own one at every token, and it still changes few answers, not many more than a random direction does. What the borrowed change lacks is the
right direction for this photo. (The first column is a check of the method, not a finding: clean state plus own difference is the attacked photo's own state.)

So we can say: in CLIP ViT-B/32, an attack made for another photo changes the patches almost as much as the photo's own attack for about four blocks. Then it fades, and even at equal size it rarely changes the
answer.

We can't say that the attack wins *because* its change grows, since the end of that curve was forced. And we can't say it about image models in general: we've looked at one model, and the gap may open at another
depth elsewhere.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Do CLIP's elephants fool SigLIP?

Your changes were made for one model, with that model's own gradient. SigLIP ViT-B/16 has other weights, other training images, another loss and smaller patches ([12.1]). If a change made for CLIP fools SigLIP as well, the two models share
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_SIGLIP</pre>

</details>

SIGLIP_TEXT
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Is it a bug?

It's tempting to say that CLIP looks at meaningless noise. [Ilyas et al. (2019)](https://arxiv.org/abs/1905.02175) tested that idea. They took training photos of CIFAR-10, attacked each one towards another class, and gave
it that class as its new label. To us, every label in this new training set looks wrong: a photo of a dog, say, with the label "cat". Only the tiny change fits the label. Then they trained a fresh network on this set and tested it on ordinary, unchanged
photos with their true labels. When the target classes were drawn at random, it got 63.3% right, where guessing gives 10% and normal training 95.3%.

##### Question - what must be true of the tiny changes for this to work?

<details>
<summary>Answer</summary>

They must contain something that also helps on ordinary photos. The fresh network saw no other link between picture and label. So the changes aren't just noise that happens to confuse one network: they use patterns that really do go together with
the classes, which networks pick up and we don't notice. The title says it: adversarial examples "are not bugs, they are features".

Whether this holds for CLIP and our photos is open. We haven't tested it.
</details>

## Can a model be trained to resist?

Yes, at a price. The usual way is **adversarial training** ([Madry et al., 2017](https://arxiv.org/abs/1706.06083)): attack every training photo with `many_steps` while you train, and learn from the attacked copies.
[Schlarmann et al. (2024)](https://arxiv.org/abs/2402.12336) did this for CLIP's image encoder. On the zero-shot tasks they test, the original CLIP falls from 73.1% to 0.0% under attacks of 2/255 and 4/255. They also put their encoder into
LLaVA, a language model that sees through CLIP's eyes: it then loses some accuracy on clean photos, and keeps far more of it under attack.

## Things to try

- **Which photos resist?** Find each photo's smallest successful size. Does the margin predict it, or does the size of the gradient do better?
- **One change for all photos.** Every change in this lesson was made for one photo. Can you find a single change of at most 8/255 that fools CLIP on most held-out photos? What do its parts look like?
- **Where does the wrong name appear?** Put the attacked photo's class token or its patch tokens into the clean photo's run, block by block, with the tools from [12.4]. Which control tells you that this is about the attack, and
  not simply how CLIP reads every photo?
- **A better attack on the vote.** Use more draws per step, more steps, or the same noise for a few steps in a row. At 4/255, how low can you push the vote? What must stay true at 0.31/255?
- **Defend the photo instead.** Save the attacked copy as a JPEG, blur it, or shrink it and enlarge it again. Does the right name come back? Then attack again, this time through your defence. (Rounding has no useful
  gradient. What did Part 2 teach you about that?)

## What this lesson doesn't show

- **Few photos.** 123 photos from 43 classes, each with one clear object. The intervals say what the counts allow for photos like these. They say nothing about other kinds of photos.
- **One model.** CLIP ViT-B/32 with one caption per name. Larger models and better captions start from a higher accuracy. We haven't attacked them.
- **One kind of limit.** Every value may move a little, and we count the largest move. An attacker with a printer and a sticker works under other rules, and so does a word on a card ([12.2]).
- **An attacker who knows everything.** We used CLIP's own weights. Someone who can only send photos and read answers needs other methods.
- **An attack only gives an upper limit.** "2 of 92 photos survive" means that this attack didn't fool two photos. A better one might.
- **The exact edge depends on the machine.** The band from 87 to 103 comes from float32 and holds everywhere. Where inside the band the gradient vanishes depends on how a device rounds: near 91 on the graphics card that made these figures, near 101 on a
  processor.

## Further reading

- Goodfellow, Shlens and Szegedy (2014), [*Explaining and Harnessing Adversarial Examples*](https://arxiv.org/abs/1412.6572): the fast gradient sign method, and why many tiny changes add up.
- Madry et al. (2017), [*Towards Deep Learning Models Resistant to Adversarial Attacks*](https://arxiv.org/abs/1706.06083): projected gradient descent, random starts, adversarial training.
- Papernot et al. (2015), [*Distillation as a Defense to Adversarial Perturbations against Deep Neural Networks*](https://arxiv.org/abs/1511.04508), and Carlini and Wagner (2016),
  [*Defensive Distillation is Not Robust to Adversarial Examples*](https://arxiv.org/abs/1607.04311): the true story behind Part 2.
- Athalye, Carlini and Wagner (2018), [*Obfuscated Gradients Give a False Sense of Security*](https://arxiv.org/abs/1802.00420): how to recognise a defence that hides the gradient.
- Carlini et al. (2019), [*On Evaluating Adversarial Robustness*](https://arxiv.org/abs/1902.06705): a checklist to go through before you claim that something is robust.
- Cohen, Rosenfeld and Kolter (2019), [*Certified Adversarial Robustness via Randomized Smoothing*](https://arxiv.org/abs/1902.02918): the theorem behind Part 3. On ImageNet, with $\sigma$ = 0.25, they certify 49% of the photos at radius 0.5.
- Ilyas et al. (2019), [*Adversarial Examples Are Not Bugs, They Are Features*](https://arxiv.org/abs/1905.02175).
- Schlarmann et al. (2024), [*Robust CLIP*](https://arxiv.org/abs/2402.12336).
'''
