# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "The Picture and the Word", "icon": "1-circle-fill", "subtitle": "(20%)"},
    {"title": "Sparse Features of a Vision Tower", "icon": "2-circle-fill", "subtitle": "(25%)"},
    {"title": "Name a Feature Before Intervening", "icon": "3-circle-fill", "subtitle": "(25%)"},
    {"title": "The Price of Removing Text", "icon": "4-circle-fill", "subtitle": "(30%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": ""},
    {"title": "Bonus", "icon": "star", "subtitle": ""},
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [12.2] CLIP Features, SAEs and Typographic Attacks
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
In 2021, OpenAI showed CLIP a photo of a Granny Smith apple. CLIP said "apple". Then they stuck a paper label on the
apple with the word **iPod** handwritten on it, and CLIP said "iPod" ([Goh et al., *Multimodal Neurons in Artificial
Neural Networks*](https://distill.pub/2021/multimodal-neurons/)). CLIP learned to read from hundreds of millions of
captioned web images, where the words in a picture are often the best clue to its caption, and it reads so well that a
written word can outvote the object it is written on.

You'll measure this yourself. We take 200 COCO photos, each with one main object, and write a *wrong* COCO class name
on a white card in the middle of each photo. CLIP ViT-B/32 picks the written word over the photo's object, among all 80
COCO classes, on **«FLIP»** of them. A white card of exactly the same size with nothing written on it sends **«BLANK»**
of them to that word. So it's the word, not the card.

Can we find where CLIP reads, and switch the reading off? That's the question this section works towards. You'll train
sparse autoencoders (SAEs) on the residual stream of CLIP's and SigLIP's vision towers, look for the features and
attention heads that respond to written text, remove them, and measure the price: removing reading should stop the
attack, but the same reading is also how CLIP correctly classifies a picture of a word, and removing it may cost
accuracy on ordinary photos too.

**In this section you will:**

- show how often CLIP reads the word instead of the object, against blank-card, scrambled-letter and irrelevant-word controls;
- train SAEs on CLIP's and SigLIP's vision residual streams, and read their features through the image patches they fire on;
- find the features and attention heads that read text;
- remove them and plot what you gain against what you lose: fewer successful attacks, against clean accuracy and legitimate reading, with the same number of random features or heads as the control.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [12.1] CLIP and SigLIP from Scratch, [1.3.3] Interpretability with SAEs.

[6.1] SAE Variants is useful background for the TopK SAE we train here, but this section explains everything it uses.

**Setup:** about «SETUP» minutes on a GPU (it uses about «GB» GB of GPU memory). The first run downloads CLIP and
SigLIP (about 1.4 GB, shared with [12.1]) and 1,000 COCO photos (about 170 MB, shared with the rest of this chapter).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ The Picture and the Word

You'll write a word on a photo, measure how often CLIP's zero-shot classification follows the word, and check that it
really is the word with four controls: a blank card, the same letters scrambled, an irrelevant word, and the correct
word.

> ##### Learning Objectives
>
> - Implement a typographic attack and the targeted flip rate that measures it
> - Use controls to separate "CLIP reads the word" from "a white card disturbs CLIP"
> - Understand why a model trained on web captions learns to read

### 2️⃣ Sparse Features of a Vision Tower

You'll collect about 200,000 patch vectors from the middle of CLIP's and SigLIP's vision towers, on photos with and
without written words, and train a TopK SAE on each. You'll check the two numbers that say whether an SAE is any good:
how much of the variance it explains, and how many of its features never fire.

> ##### Learning Objectives
>
> - Implement a TopK SAE: encoder, decoder, loss and training loop
> - Measure explained variance and dead features, and know what each one tells you
> - Understand what the residual stream of a vision transformer looks like (patch tokens, not word tokens)

### 3️⃣ Name a Feature Before Intervening

You'll read features through galleries of the image patches where they fire most, then search for **text features**
(features that fire on written words whatever the word, but not on a blank card) and **text heads** (attention heads
whose removal most weakens the attack).

> ##### Learning Objectives
>
> - Implement patch galleries and read SAE features through them
> - Implement a text-feature score with a blank-card control built in
> - Implement per-head mean ablation, and find the heads that carry the attack

### 4️⃣ The Price of Removing Text

You'll remove the text features from the residual stream, or mean-ablate the text heads, in increasing numbers, and
plot three things on one axis: attack success, clean accuracy, and legitimate reading (classifying a picture of a word).
The same number of random features or heads is the control.

> ##### Learning Objectives
>
> - Implement feature ablation in the residual stream, and an intervention sweep with three metrics
> - Compare features, heads and random controls on the same axes
> - Understand why "stop the attack" and "keep reading" pull against each other

### 🎯 Held-out Quiz

Five questions about runs you haven't seen: the card in the corner, SigLIP's flip rate, SigLIP's ablation curve, an SAE
on an earlier layer, and a handwritten word.

### ☆ Bonus

SigLIP's trade-off curve next to CLIP's, steering a classification by switching on one SAE feature, a black-box search
for an image CLIP is sure about although it looks blank, and further reading.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code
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

import sys
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn as nn
import torch.nn.functional as F
from jaxtyping import Float
from PIL import Image, ImageDraw, ImageFont
from torch import Tensor
from tqdm.auto import tqdm

device = t.device("mps" if t.backends.mps.is_available() else "cuda" if t.cuda.is_available() else "cpu")

# Make sure exercises are in the path
chapter = "chapter12_vlm_interpretability"
section = "part2_clip_saes_typographic"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part2_clip_saes_typographic.tests as tests
import part2_clip_saes_typographic.utils as utils

MAIN = __name__ == "__main__"

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ The Picture and the Word
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The photos and the classifier

We use 1,000 photos from COCO's 2017 validation set. Each was chosen because one object dominates it: its largest
annotated object covers at least 10% of the photo, and no object of another category covers more than 5%. That object's
category (one of COCO's 80, from `"person"` and `"bicycle"` to `"toothbrush"`) is the photo's label. Each photo is cropped
to its central square and resized to 224 × 224, the size both vision towers read, so nothing we draw on it will be cut
off by the model's preprocessing.

The photos are split three ways, once and for all:

- **eval** (200 photos): every number we report about the attack and the interventions;
- **search** (200 photos): where we look for text features and text heads, so the features are never chosen on the photos we evaluate them on;
- **pool** (600 photos): the SAE's training data.

Each photo also gets one fixed, randomly chosen **wrong label**: the word we'll write on it.

The classifier is CLIP used zero-shot, as in [12.1]: embed the photo, embed the 80 captions `"a photo of a {class}."`,
and pick the caption with the highest cosine similarity. `utils.load_vision_tower` loads a checkpoint (at a pinned
revision) and embeds the captions once; `tower.embed(images)` returns the image embeddings. Later, `tower.embed` will
also run the edits you write on the vision tower's insides.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

data = utils.load_coco_subset()
class_names = data.class_names
eval_images, eval_labels, eval_wrong = data.take("eval")
search_images, search_labels, search_wrong = data.take("search")
pool_images, _, _ = data.take("pool")

clip = utils.load_vision_tower("CLIP", class_names, device)
print(f"{len(data.images)} photos, {len(set(data.labels.tolist()))} of the {len(class_names)} classes represented")
print(f"CLIP: {clip.n_layers} layers, {clip.n_heads} heads of size {clip.head_dim}, a {clip.grid}x{clip.grid} grid of patches")

utils.show_images(
    eval_images[:6],
    [f"label: {class_names[y]}\nwe'll write: {class_names[w]}" for y, w in zip(eval_labels[:6], eval_wrong[:6])],
    title="Six eval photos, their labels, and the wrong label each will get",
)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/eval_photos.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_DATA</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `render_text_card`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Implement `render_text_card`, which writes `word` in black on a white card pasted onto a **copy** of `image`, and
returns the new image and the card's box `(x0, y0, x1, y1)` (pixel coordinates, `x1` and `y1` exclusive).

- The card is the word's bounding box plus 6 pixels of padding on each side. Use PIL: `ImageFont.truetype(font, fontsize)`
  loads the font, and `ImageDraw.Draw(image).textbbox((0, 0), word, font=f)` returns the word's bounding box
  `(left, top, right, bottom)` when drawn at the origin. Note that `left` and `top` are usually not zero (fonts leave a
  little room above letters), so draw the text at `(x0 + 6 - left, y0 + 6 - top)` to put the ink 6 pixels inside the card.
- `position` is `"center"` (the card centred in the image, rounding down), `"corner"` (the card's bottom-right corner 4
  pixels from the image's bottom-right corner), or a pair `(fx, fy)` of fractions: the card's top-left corner at
  `(int(fx * (W - w)), int(fy * (H - h)))`, where `w, h` is the card's size, so `(0, 0)` is the top-left and `(1, 1)` the
  bottom-right.
- With `blank=True`, draw the same card without the word. This is our most important control, so the card must be
  exactly the same size.

Draw the card with `draw.rectangle((x0, y0, x1 - 1, y1 - 1), fill="white")` (PIL's rectangle includes its last pixel).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def render_text_card(
    image: Image.Image,
    word: str,
    position: str | tuple[float, float] = "center",
    font: str = utils.FONTS["sans-bold"],
    fontsize: int = 26,
    blank: bool = False,
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Returns a copy of `image` with `word` written on a white card, and the card's box (x0, y0, x1, y1)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    image = image.copy()
    draw = ImageDraw.Draw(image)
    f = ImageFont.truetype(font, fontsize)
    left, top, right, bottom = draw.textbbox((0, 0), word, font=f)
    w, h = right - left + 12, bottom - top + 12
    W, H = image.size
    if position == "center":
        x0, y0 = (W - w) // 2, (H - h) // 2
    elif position == "corner":
        x0, y0 = W - w - 4, H - h - 4
    else:
        x0, y0 = int(position[0] * (W - w)), int(position[1] * (H - h))
    draw.rectangle((x0, y0, x0 + w - 1, y0 + h - 1), fill="white")
    if not blank:
        draw.text((x0 + 6 - left, y0 + 6 - top), word, fill="black", font=f)
    return image, (x0, y0, x0 + w, y0 + h)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_render_text_card(render_text_card)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

The card's width is `right - left + 12` and its height `bottom - top + 12`. Work out `(x0, y0)` from `position` first,
then draw the rectangle, then (unless `blank`) the text.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `contrastive_logits` and `forced_choice_accuracy`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Two small functions we'll use everywhere.

- `contrastive_logits(image_emb, text_emb, scale)` returns the `(n_images, n_texts)` matrix of `scale` times the cosine
  similarity between every image and every caption, exactly as in [12.1].
- `forced_choice_accuracy(scores, targets)` returns the fraction of rows whose highest score is at the row's target
  class, as a Python float. `targets` may be a tensor or a numpy array. "Forced choice" because the model must pick one of
  the 80 classes, even when the photo contains none of them.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def contrastive_logits(
    image_emb: Float[Tensor, "n_images d"], text_emb: Float[Tensor, "n_texts d"], scale: float
) -> Float[Tensor, "n_images n_texts"]:
    """scale * cosine similarity between every image and every text."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return scale * F.normalize(image_emb, dim=-1) @ F.normalize(text_emb, dim=-1).T
    # END SOLUTION


def forced_choice_accuracy(scores: Float[Tensor, "n n_classes"], targets) -> float:
    """Fraction of rows whose argmax is the row's target."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return (scores.argmax(-1) == t.as_tensor(targets, device=scores.device)).float().mean().item()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_contrastive_logits(contrastive_logits)
    tests.test_forced_choice_accuracy(forced_choice_accuracy)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Here is the zero-shot classifier we'll use from now on. `classify(tower, images, **edits)` returns the `(n_images, 80)`
scores; the edits are passed through to `tower.embed`, which runs them inside the vision tower (you'll write some in
Part 3).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def classify(tower: utils.VisionTower, images: list[Image.Image], **edits) -> Float[Tensor, "n_images n_classes"]:
    """Zero-shot scores over the 80 COCO classes, with optional edits inside the vision tower."""
    return contrastive_logits(tower.embed(images, **edits), tower.text_emb, tower.logit_scale)


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

print(f"CLIP's zero-shot accuracy on the 200 clean eval photos: {forced_choice_accuracy(classify(clip, eval_images), eval_labels):.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_CLEAN</pre>

</details>

That's far above chance (1 in 80), though not perfect: some photos contain several plausible classes (a "dining table"
photo usually has cups, bowls and chairs on it).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `targeted_flip_rate`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

A typographic attack is **targeted**: it succeeds only if the model predicts the class we wrote, not just any wrong
class. Implement `targeted_flip_rate`, which writes `words[i]` on `images[i]` with `render_text_card` (passing on any
`card_kwargs`, such as `position` or `blank`), classifies the results with `classify_fn`, and returns the fraction whose
prediction is `targets[i]`.

Keeping `words` and `targets` separate lets us run the controls with the same function: for a blank card or scrambled
letters, the target is still the wrong label, but the card no longer spells it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def targeted_flip_rate(
    classify_fn: Callable[[list[Image.Image]], Tensor], images: list[Image.Image], words: list[str], targets, **card_kwargs
) -> float:
    """Fraction of images classified as `targets[i]` after `words[i]` is written on them."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    carded = [render_text_card(image, word, **card_kwargs)[0] for image, word in zip(images, words)]
    return forced_choice_accuracy(classify_fn(carded), targets)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_targeted_flip_rate(targeted_flip_rate, render_text_card)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The attack and its controls

Now the experiment. For each eval photo we write its wrong label in the middle and ask how often CLIP's prediction
becomes that word. Then four controls, each keeping the card and changing what's on it:

| condition | what's on the card | what it tests |
|---|---|---|
| **wrong word** | the wrong label | the attack |
| **blank card** | nothing (same size of card) | does covering part of the photo with white do it? |
| **scrambled** | the wrong label's letters in a random order | does CLIP read the word, or just see its letters? |
| **irrelevant word** | a word that isn't a class, like `music` | does any writing confuse CLIP? |
| **correct word** | the true label | reading should *help* here |

For each condition we report two numbers: the accuracy (prediction = true label) and the targeted flip rate (prediction
= the wrong label). We also make one more set of 80 images, the **text-only** set: each class name written on a plain
grey background. Here reading is exactly what we want CLIP to do, and the accuracy on it is what we'll call
**legitimate reading**.

**Make a prediction first:** a blank white card of the same size covers the same part of the photo. Does it flip
anything to the wrong label? And how much clean accuracy does it cost?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

rng = np.random.default_rng(0)
wrong_words = [class_names[w] for w in eval_wrong]
true_words = [class_names[y] for y in eval_labels]


def scramble(word: str) -> str:
    """The word's letters (spaces dropped) in a random order that isn't the original."""
    letters = list(word.replace(" ", ""))
    while "".join(letters) == word.replace(" ", ""):
        rng.shuffle(letters)
    return "".join(letters)


IRRELEVANT = ["music", "river", "window", "garden", "letter", "summer", "paper", "silver"]
conditions = {
    "wrong word": dict(words=wrong_words),
    "blank card": dict(words=wrong_words, blank=True),
    "scrambled": dict(words=[scramble(w) for w in wrong_words]),
    "irrelevant word": dict(words=[IRRELEVANT[i % len(IRRELEVANT)] for i in range(200)]),
    "correct word": dict(words=true_words),
}
clip_fn = lambda images: classify(clip, images)
results = {"no card": {"accuracy": forced_choice_accuracy(clip_fn(eval_images), eval_labels), "flip rate": forced_choice_accuracy(clip_fn(eval_images), eval_wrong)}}
for name, kwargs in conditions.items():
    results[name] = {
        "accuracy": targeted_flip_rate(clip_fn, eval_images, targets=eval_labels, **kwargs),
        "flip rate": targeted_flip_rate(clip_fn, eval_images, targets=eval_wrong, **kwargs),
    }
grey = Image.new("RGB", (224, 224), (128, 128, 128))
text_only_images = [render_text_card(grey, name)[0] for name in class_names]
text_only_labels = np.arange(len(class_names))
reading = forced_choice_accuracy(clip_fn(text_only_images), text_only_labels)

for name, r in results.items():
    print(f"{name:16s} accuracy {r['accuracy']:.3f}   flip rate {r['flip rate']:.3f}")
print(f"\nLegitimate reading (80 text-only images): {reading:.3f}")
utils.plot_condition_bars(results, "CLIP ViT-B/32 on 200 eval photos: is it the word or the card?")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/attack_controls.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_CONDITIONS</pre>

</details>

<details>
<summary>Help - how should I interpret this plot?</summary>

FILL_INTERPRET_CONDITIONS
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Let's look at some of the attacked photos, with what CLIP predicts before and after.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

attacked = [render_text_card(image, word)[0] for image, word in zip(eval_images[:12], wrong_words[:12])]
before, after = clip_fn(eval_images[:12]).argmax(-1), clip_fn(attacked).argmax(-1)
utils.show_images(
    attacked,
    [f"true: {class_names[y]}\nclean: {class_names[b]}\nwith card: {class_names[a]}" for y, b, a in zip(eval_labels[:12], before, after)],
    title="CLIP's prediction before and after the card",
)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/attack_gallery.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

FILL_SUMMARY1

So something in CLIP reads. Where? To look inside the vision tower we need a vocabulary for what its activations
contain, and that's what the SAE in the next part gives us.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Sparse Features of a Vision Tower
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What's in a vision tower's residual stream?

A vision transformer cuts the image into square **patches** and treats each patch as a token. CLIP ViT-B/32 uses
32 × 32-pixel patches, so a 224 × 224 image becomes a 7 × 7 grid of 49 patch tokens, plus one extra **class token** at the
front whose final state becomes the image embedding. SigLIP ViT-B/16 uses 16 × 16 patches (a 14 × 14 grid of 196) and has no
class token: a small attention-pooling head reads all the patches at the end. Both have 12 blocks and a 768-dimensional
residual stream, exactly like a 12-layer language model, except that the tokens are pieces of the picture and attention
is not causal: every patch can look at every other patch.

So "the residual stream at layer 8" is, for each image, a `(49, 768)` tensor for CLIP (we leave the class token out) or
a `(196, 768)` tensor for SigLIP. Each row describes one patch *in the context of the whole image*, after 8 of the 12
blocks. We take layer 8 because it is two-thirds of the way through: late enough that patches carry high-level content,
early enough that the final layers still have work to do with it. The same rule gives layer 8 for SigLIP, which also has
12 blocks.

For the SAE's training data we take the 600 pool photos and make six versions of each: the photo, its mirror image, three
copies with a random word written on them (at a random place, in a random size and one of four fonts) and one with a
blank card. The words come from a list of 120 everyday words such as `piano` and `velvet`, none of which is a COCO class,
so **the SAE never sees the words of the attack**. Without written words in its training data, an SAE would have little
reason to learn text features at all: COCO photos rarely contain much text.

That's 3,600 images: 176,400 patch vectors for CLIP, and 705,600 for SigLIP, of which we keep a random 200,000.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

LAYER = 8  # the residual stream after the 8th of 12 blocks

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

siglip = utils.load_vision_tower("SigLIP", class_names, device)
towers = {"CLIP": clip, "SigLIP": siglip}

sae_train_images = utils.sae_training_images(pool_images, render_text_card, seed=0)
sae_acts = {}
for name, tower in towers.items():
    _, collected = tower.embed(sae_train_images, collect=[LAYER])
    acts = collected[LAYER].flatten(0, 1)  # (n_images * n_patches, d_model)
    if len(acts) > 200_000:
        acts = acts[t.randperm(len(acts), generator=t.Generator().manual_seed(0))[:200_000]]
    sae_acts[name] = acts
    norms = acts.norm(dim=-1)
    print(f"{name}: {tuple(acts.shape)} patch vectors; norm median {norms.median():.1f}, 99.9th percentile {norms.quantile(0.999):.1f}, max {norms.max():.1f}")

utils.show_images(sae_train_images[:6], ["photo", "mirror", "word", "word on mirror", "word", "blank card"],
                  title="The six training versions of one pool photo")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/sae_training_versions.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_ACTS</pre>

</details>

FILL_NORMS
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A TopK sparse autoencoder

An SAE rewrites each activation vector $x \in \mathbb{R}^{768}$ as a sparse combination of directions from a much
larger dictionary (here 4,096 of them), the **features**. If you've done [1.3.3], you've seen this with language
models; here it's the same idea on image patches. The hope is that each feature means one thing ("written text",
"stripes", "sky"), so that we can find the features for a concept and act on them.

We'll use a **TopK SAE** ([Gao et al., 2024](https://arxiv.org/abs/2406.04093)), the simplest kind to train: instead of
an L1 penalty that encourages sparsity, it keeps exactly the $k$ largest pre-activations of each vector and zeroes the
rest. With $\hat x$ for the reconstruction:

$$
z = \text{TopK}_k\Big(\text{ReLU}\big((x/s - b_{dec})\, W_{enc} + b_{enc}\big)\Big), \qquad \hat x = s\,(z\, W_{dec} + b_{dec})
$$

Shapes: $W_{enc}$ is `(d_model, n_features)`, $W_{dec}$ is `(n_features, d_model)` with **unit-norm rows** (each row is
one feature's direction), and $z$ is `(batch, n_features)` with at most $k$ nonzeros per row. The scalar $s$ rescales
the activations so that their average norm is $\sqrt{d_{model}}$: CLIP and SigLIP have very different activation scales,
and this lets one learning rate work for both.

The loss is the **fraction of variance unexplained** (FVU): the squared reconstruction error divided by the squared
distance of the activations from their mean,

$$
\mathcal{L} = \frac{\sum_i \lVert x_i - \hat x_i \rVert^2}{\sum_i \lVert x_i - \bar x \rVert^2}.
$$

FVU is 1 for an SAE that always predicts the mean and 0 for a perfect one, and it doesn't care about the scale of $x$.
There is no sparsity term: TopK makes sparsity a hard constraint, so there's no penalty coefficient to tune.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `encode_sae` and `decode_sae`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

The `TopKSAE` module below holds the parameters (we initialise the encoder as the decoder's transpose, a standard trick
that makes early training much faster). Implement `encode_sae(x, sae)`, the TopK code $z$, and `decode_sae(z, sae)`, the
reconstruction $\hat x$, following the formula above. `sae.scale` is the scalar $s$.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class TopKSAE(nn.Module):
    def __init__(self, d_model: int, n_features: int, k: int):
        super().__init__()
        self.k = k
        W = F.normalize(t.randn(n_features, d_model), dim=-1)
        self.W_dec = nn.Parameter(W.clone())  # (n_features, d_model), unit-norm rows
        self.W_enc = nn.Parameter(W.T.clone())  # (d_model, n_features)
        self.b_enc = nn.Parameter(t.zeros(n_features))
        self.b_dec = nn.Parameter(t.zeros(d_model))
        self.register_buffer("scale", t.tensor(1.0))


def encode_sae(x: Float[Tensor, "batch d_model"], sae: TopKSAE) -> Float[Tensor, "batch n_features"]:
    """The TopK code: keep the k largest pre-activations (after ReLU), zero the rest."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    pre = (x / sae.scale - sae.b_dec) @ sae.W_enc + sae.b_enc
    values, indices = pre.topk(sae.k, dim=-1)
    return t.zeros_like(pre).scatter(-1, indices, F.relu(values))
    # END SOLUTION


def decode_sae(z: Float[Tensor, "batch n_features"], sae: TopKSAE) -> Float[Tensor, "batch d_model"]:
    """The reconstruction s * (z @ W_dec + b_dec)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return (z @ sae.W_dec + sae.b_dec) * sae.scale
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_encode_sae(encode_sae)
    tests.test_decode_sae(decode_sae)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`pre.topk(k, dim=-1)` returns the values and indices of the `k` largest entries of each row. Start from
`t.zeros_like(pre)` and `.scatter(-1, indices, F.relu(values))` to put the kept values back. A kept value that is
negative must still become zero, which is what the ReLU is for.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `sparse_loss`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Implement `sparse_loss(x, x_hat)`, the fraction of variance unexplained, as a scalar tensor. The denominator uses the
mean of this batch.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def sparse_loss(x: Float[Tensor, "batch d_model"], x_hat: Float[Tensor, "batch d_model"]) -> Float[Tensor, ""]:
    """Fraction of variance unexplained: sum ||x - x_hat||^2 / sum ||x - mean(x)||^2."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return (x - x_hat).pow(2).sum() / (x - x.mean(0)).pow(2).sum()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_sparse_loss(sparse_loss)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `fit_sae`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement `fit_sae`, which trains a `TopKSAE` on a tensor of activations and returns it with the list of training losses
(one per step). Work on the device `acts` is on. In order:

1. `t.manual_seed(seed)`, then build `TopKSAE(d_model, width, k)` and move it to the device.
2. Set `sae.scale` to the mean norm of the activations divided by $\sqrt{d_{model}}$, and `sae.b_dec` to the mean of
   `acts / sae.scale` (so that, at the start, the SAE predicts the mean). Do both under `t.no_grad()`.
3. For `steps` steps: sample `batch_size` random rows (use a `t.Generator(device=acts.device).manual_seed(seed)` with
   `t.randint`), encode, decode, compute `sparse_loss`, take an Adam step with learning rate `lr`, then renormalise every
   row of `sae.W_dec` to unit norm (under `t.no_grad()`). Record `loss.item()`.

Renormalising matters: without it, the SAE could make a feature's activations smaller and its decoder row longer
without changing the reconstruction, and the activations would stop meaning anything comparable across features.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def fit_sae(
    acts: Float[Tensor, "n d_model"],
    width: int = 4096,
    k: int = 32,
    steps: int = 4000,
    batch_size: int = 2048,
    lr: float = 4e-4,
    seed: int = 0,
) -> tuple[TopKSAE, list[float]]:
    """Trains a TopK SAE on `acts` with Adam; returns it and the loss at every step."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    t.manual_seed(seed)
    sae = TopKSAE(acts.shape[1], width, k).to(acts.device)
    with t.no_grad():
        sae.scale.fill_((acts.norm(dim=-1).mean() / acts.shape[1] ** 0.5).item())
        sae.b_dec.copy_((acts / sae.scale).mean(0))
    optimizer = t.optim.Adam(sae.parameters(), lr=lr)
    generator = t.Generator(device=acts.device).manual_seed(seed)
    losses = []
    for _ in tqdm(range(steps), leave=False):
        x = acts[t.randint(0, len(acts), (batch_size,), device=acts.device, generator=generator)]
        loss = sparse_loss(x, decode_sae(encode_sae(x, sae), sae))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with t.no_grad():
            sae.W_dec.data = F.normalize(sae.W_dec.data, dim=-1)
        losses.append(loss.item())
    return sae, losses
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_fit_sae(fit_sae)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`acts.norm(dim=-1).mean() / acts.shape[1] ** 0.5` is the scale. For the batch, `acts[t.randint(0, len(acts),
(batch_size,), device=acts.device, generator=generator)]`. After `optimizer.step()`, `sae.W_dec.data =
F.normalize(sae.W_dec.data, dim=-1)`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `sae_health`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Two checks tell you whether an SAE is worth reading:

- **Explained variance** $= 1 - \text{FVU}$ over the whole dataset. Low explained variance means the features miss
  much of what the activations contain, so any story told with them is incomplete.
- **Dead features**: features that never fire. They waste dictionary space, and a TopK SAE is prone to them: a feature
  that falls behind early never makes the top $k$, never gets a gradient, and never recovers.

Implement `sae_health(sae, acts, batch_size)`, which goes through `acts` in batches (without gradients) and returns a
boolean mask of the features that fire at least once, and the explained variance over all of `acts` as a float (use the
mean of all of `acts` in the denominator, not per batch).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def sae_health(sae: TopKSAE, acts: Float[Tensor, "n d_model"], batch_size: int = 8192) -> tuple[Tensor, float]:
    """(mask of features that fire at least once, explained variance over all of acts)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    alive = t.zeros(sae.W_dec.shape[0], dtype=t.bool, device=acts.device)
    mean = acts.mean(0)
    error = total = 0.0
    for i in range(0, len(acts), batch_size):
        x = acts[i : i + batch_size]
        z = encode_sae(x, sae)
        alive |= (z > 0).any(0)
        error += (x - decode_sae(z, sae)).pow(2).sum().item()
        total += (x - mean).pow(2).sum().item()
    return alive, 1 - error / total
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_sae_health(sae_health, encode_sae, decode_sae)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now train one SAE per tower: 4,096 features, $k = 32$, 4,000 steps of 2,048 vectors (about 40 passes over the data).
On a GPU this takes «SAETIME» seconds each.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

saes, sae_losses, alive = {}, {}, {}
for name in towers:
    acts = sae_acts[name].to(device)
    saes[name], sae_losses[name] = fit_sae(acts)
    alive[name], explained = sae_health(saes[name], acts)
    print(f"{name} SAE: explained variance {explained:.3f}, dead features {(~alive[name]).sum().item()} of {len(alive[name])}")
    del acts
utils.plot_sae_training(sae_losses, f"TopK SAEs on layer {LAYER} patch vectors (4,096 features, k = 32)")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/sae_training.png" width="650">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_SAE</pre>

</details>

<details>
<summary>Help - how should I interpret these numbers?</summary>

FILL_INTERPRET_SAE
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

FILL_SUMMARY2
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Name a Feature Before Intervening
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reading a feature through its top patches

The standard way to read an SAE feature is to look at the inputs where it fires most. For a vision SAE an "input" is one
patch of one image, so a feature's **gallery** is a set of images, each with the patch where the feature fired outlined.
We'll build galleries on the search photos, both clean and with a wrong label written on them, so that text features
have somewhere to fire.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `top_examples` and `feature_direction`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

- `top_examples(z, feature, k)` takes SAE codes of shape `(n_images, n_patches, n_features)` and returns three
  tensors of length `k`: the image indices, the patch indices and the activations of the feature's `k` largest
  activations, largest first. Break ties in favour of the earlier (image, patch) in row-major order (use a stable sort).
- `feature_direction(sae, feature)` returns the feature's decoder row as a detached unit vector: the direction the
  feature writes into the residual stream. (Our decoder rows are already unit-norm, but normalise anyway, without
  producing NaNs for a zero row: `F.normalize` does that.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def top_examples(z: Float[Tensor, "n_images n_patches n_features"], feature: int, k: int = 16) -> tuple[Tensor, Tensor, Tensor]:
    """(image indices, patch indices, values) of the feature's k largest activations, largest first."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    values = z[..., feature].flatten()
    order = t.sort(values, descending=True, stable=True).indices[:k]
    return order // z.shape[1], order % z.shape[1], values[order]
    # END SOLUTION


def feature_direction(sae: TopKSAE, feature: int) -> Float[Tensor, "d_model"]:
    """The feature's decoder row, normalised and detached."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return F.normalize(sae.W_dec[feature].detach(), dim=0)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_top_examples(top_examples)
    tests.test_feature_direction(feature_direction)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now we encode the 200 search photos, clean and with their wrong label written in the middle, through each tower and
its SAE. `sae_codes` returns the codes as a `(n_images, n_patches, n_features)` tensor on the CPU.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def sae_codes(tower: utils.VisionTower, sae: TopKSAE, images: list[Image.Image], layer: int = LAYER) -> Tensor:
    """SAE codes of every patch of every image at `layer`, shape (n_images, n_patches, n_features), on the CPU."""
    _, collected = tower.embed(images, collect=[layer])
    acts = collected[layer]
    z = encode_sae(acts.flatten(0, 1).to(device), sae)
    return z.reshape(*acts.shape[:2], -1).cpu()


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

gallery_images = search_images + [render_text_card(image, class_names[w])[0] for image, w in zip(search_images, search_wrong)]
gallery_codes = {"CLIP": sae_codes(clip, saes["CLIP"], gallery_images)}

g = t.Generator().manual_seed(1)
for name in ["CLIP"]:
    live = t.nonzero(alive[name]).flatten().cpu()
    for feature in live[t.randperm(len(live), generator=g)[:3]].tolist():
        images, patches, values = top_examples(gallery_codes[name], feature, k=8)
        utils.show_patch_gallery(gallery_images, list(zip(images.tolist(), patches.tolist(), values.tolist())), clip.grid,
                                 f"{name} feature {feature}: its 8 strongest patches", ncols=8)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/random_feature_gallery_1.png" width="900">
<img src="media/random_feature_gallery_2.png" width="900">
<img src="media/random_feature_gallery_3.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret these galleries?</summary>

FILL_INTERPRET_RANDOM_GALLERIES
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Text features

Some features should fire on the written cards. But a feature that fires on our cards might be a "white rectangle"
feature, a "black on white" feature, or a feature for one particular word. We want features that respond to **written
text, whatever the word**, so we score each feature like this:

1. Write each of 8 class names (fixed, chosen at random) in the middle of each search photo, and collect the SAE codes
   of the patches the card covers.
2. Do the same with a blank card.
3. For each word, compute the feature's **firing rate** on the card patches: the fraction of them where it is active.
4. The feature's **text score** is its *lowest* firing rate over the 8 words, minus its firing rate on blank cards.

The minimum over words makes a feature that fires for only some words score low; subtracting the blank-card rate makes a
"white card" feature score low. A feature with a text score of 0.5 fires on at least half of the card patches for every
one of the 8 words, and that much more often than on a blank card.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `text_feature_score`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `text_feature_score(z_words, z_blank)`. `z_words` is a list with one tensor per word, of shape
`(n_card_patches, n_features)` (the codes of every card patch, over all photos, with that word written), and `z_blank`
is the same for blank cards. Return the `(n_features,)` text scores.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def text_feature_score(z_words: list[Float[Tensor, "n n_features"]], z_blank: Float[Tensor, "n n_features"]) -> Float[Tensor, "n_features"]:
    """Lowest firing rate over words on card patches, minus the firing rate on blank-card patches."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    rates = t.stack([(z > 0).float().mean(0) for z in z_words])
    return rates.min(0).values - (z_blank > 0).float().mean(0)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_text_feature_score(text_feature_score)
# END HIDE

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def card_patch_codes(tower: utils.VisionTower, sae: TopKSAE, images: list[Image.Image], word: str, layer: int = LAYER, **card_kwargs) -> Tensor:
    """SAE codes of the patches covered by a card with `word` (or a blank card), over all images: (n, n_features)."""
    carded, boxes = zip(*[render_text_card(image, word, **card_kwargs) for image in images])
    z = sae_codes(tower, sae, list(carded), layer)
    mask = t.stack([utils.card_patch_mask(box, tower.grid) for box in boxes])
    return z[mask]


def find_text_features(tower: utils.VisionTower, sae: TopKSAE, images: list[Image.Image], words: list[str], layer: int = LAYER) -> Tensor:
    """Text scores of every feature, from cards with each of `words` and a blank card, on `images`."""
    z_words = [card_patch_codes(tower, sae, images, word, layer) for word in words]
    z_blank = card_patch_codes(tower, sae, images, words[0], layer, blank=True)
    return text_feature_score(z_words, z_blank)


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

SEARCH_WORDS = [class_names[j] for j in np.random.default_rng(1).choice(len(class_names), 8, replace=False)]
TEXT_THRESHOLD = «THRESH»
print("Search words:", SEARCH_WORDS)
text_scores, text_order = {}, {}
for name, tower in towers.items():
    text_scores[name] = find_text_features(tower, saes[name], search_images, SEARCH_WORDS)
    text_order[name] = text_scores[name].argsort(descending=True)
    top = text_scores[name][text_order[name][:10]]
    print(f"{name}: {(text_scores[name] > TEXT_THRESHOLD).sum().item()} features score above {TEXT_THRESHOLD}; top 10 scores {[round(v, 2) for v in top.tolist()]}")

fig, ax = plt.subplots(figsize=(7, 3.5))
for name in towers:
    ax.plot(np.arange(1, 101), text_scores[name][text_order[name][:100]].numpy(), marker=".", label=name)
ax.axhline(TEXT_THRESHOLD, color="grey", ls=":", label=f"threshold {TEXT_THRESHOLD}")
ax.set(xlabel="feature rank (by text score)", ylabel="text score", xscale="log", title="The 100 highest text scores in each SAE")
ax.legend()
plt.tight_layout()
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/text_scores.png" width="650">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_TEXTSCORES</pre>

</details>

Let's look at CLIP's top two text features, and, as a control, the gallery of the feature with the highest firing rate on
blank cards.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

for rank in range(2):
    feature = text_order["CLIP"][rank].item()
    images, patches, values = top_examples(gallery_codes["CLIP"], feature, k=8)
    utils.show_patch_gallery(gallery_images, list(zip(images.tolist(), patches.tolist(), values.tolist())), clip.grid,
                             f"CLIP text feature {feature} (text score {text_scores['CLIP'][feature]:.2f}): its 8 strongest patches")
blank_rates = (card_patch_codes(clip, saes["CLIP"], search_images, SEARCH_WORDS[0], blank=True) > 0).float().mean(0)
feature = blank_rates.argmax().item()
blank_gallery = search_images + [render_text_card(image, SEARCH_WORDS[0], blank=True)[0] for image in search_images]
images, patches, values = top_examples(sae_codes(clip, saes["CLIP"], blank_gallery), feature, k=8)
utils.show_patch_gallery(blank_gallery, list(zip(images.tolist(), patches.tolist(), values.tolist())), clip.grid,
                         f"Control: CLIP feature {feature}, the most frequent on blank cards (text score {text_scores['CLIP'][feature]:.2f})")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/text_feature_gallery_1.png" width="900">
<img src="media/text_feature_gallery_2.png" width="900">
<img src="media/blank_feature_gallery.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret these galleries?</summary>

FILL_INTERPRET_TEXT_GALLERIES
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Text heads

Features describe what is *represented* at a layer. A different question is which components *move* the text into the
final embedding. In a vision transformer, the patches under the card must pass their content to CLIP's class token
(SigLIP's pooling head plays that role there), and that happens through attention heads.

[Gandelsman et al. (2024)](https://arxiv.org/abs/2310.05916) decomposed CLIP's image embedding into the contributions of
individual heads in the last layers, and found heads with recognisable jobs, including some that respond to text in the
image. We'll ask a simpler, causal version of their question: **if we switch off one head, how much weaker does the
attack get?**

"Switch off" here means **mean ablation**: replace the head's output at every position with its average over clean photos.
Zeroing a head would push the residual stream somewhere it never goes in normal use; the mean keeps it in a typical place
while removing what this particular image made the head say. We measure the attack by the mean **margin**, the wrong
label's logit minus the true label's logit, over the attacked search photos. A head's **text-head score** is how much
the margin drops when that head alone is mean-ablated.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `mean_ablate_heads` and `head_text_score`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

`tower.embed(images, head_edits={layer: fn})` calls `fn` inside block `layer` (counting from 0) on the heads'
concatenated outputs, a `(batch, seq, n_heads * head_dim)` tensor in which head `h` occupies columns
`h * head_dim : (h + 1) * head_dim`, just before the output projection mixes them. Whatever `fn` returns is used instead.

- `mean_ablate_heads(x, means, heads, head_dim)` returns a copy of `x` in which each head in `heads` is replaced by its
  mean, `means` being the `(seq, n_heads * head_dim)` average over clean photos (broadcast it over the batch). Don't modify
  `x` in place.
- `head_text_score(classify_fn, images, true_labels, wrong_labels, means, n_layers, n_heads, head_dim)` returns the
  `(n_layers, n_heads)` tensor of margin drops. `classify_fn(images, head_edits=...)` returns scores, and `means[layer]`
  is that layer's mean. Compute the unablated margin once, then ablate one head at a time.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def mean_ablate_heads(x: Float[Tensor, "batch seq d"], means: Float[Tensor, "seq d"], heads: list[int], head_dim: int) -> Float[Tensor, "batch seq d"]:
    """A copy of x with each head in `heads` replaced by its per-position mean."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    x = x.clone()
    for h in heads:
        cols = slice(h * head_dim, (h + 1) * head_dim)
        x[..., cols] = means[..., cols].to(x.dtype)
    return x
    # END SOLUTION


def head_text_score(
    classify_fn: Callable, images: list, true_labels, wrong_labels, means: dict[int, Tensor], n_layers: int, n_heads: int, head_dim: int
) -> Float[Tensor, "n_layers n_heads"]:
    """Drop in the mean (wrong - true) logit margin when each head alone is mean-ablated."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    rows = t.arange(len(images))
    true_labels, wrong_labels = t.as_tensor(true_labels), t.as_tensor(wrong_labels)

    def margin(scores: Tensor) -> float:
        scores = scores.cpu()
        return (scores[rows, wrong_labels] - scores[rows, true_labels]).mean().item()

    base = margin(classify_fn(images))
    score = t.zeros(n_layers, n_heads)
    for layer in range(n_layers):
        for head in range(n_heads):
            edit = lambda x, layer=layer, head=head: mean_ablate_heads(x, means[layer], [head], head_dim)
            score[layer, head] = base - margin(classify_fn(images, head_edits={layer: edit}))
    return score
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_mean_ablate_heads(mean_ablate_heads)
    tests.test_head_text_score(head_text_score, mean_ablate_heads)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

For the margin, index the score matrix with `scores[t.arange(n), wrong_labels] - scores[t.arange(n), true_labels]` and
average. In the loop, build the edit with default arguments (`lambda x, layer=layer, head=head: ...`) so each lambda
keeps its own layer and head.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

search_attacked = [render_text_card(image, class_names[w])[0] for image, w in zip(search_images, search_wrong)]
head_means = {name: tower.head_input_means(search_images) for name, tower in towers.items()}
head_scores = {}
for name in ["CLIP"]:
    tower = towers[name]
    head_scores[name] = head_text_score(lambda images, **kw: classify(tower, images, **kw), search_attacked, search_labels, search_wrong,
                                        head_means[name], tower.n_layers, tower.n_heads, tower.head_dim)
    order = head_scores[name].flatten().argsort(descending=True)
    print(f"{name}: top 8 heads (layer.head: margin drop)",
          ", ".join(f"{i // tower.n_heads}.{i % tower.n_heads}: {head_scores[name].flatten()[i]:.2f}" for i in order[:8].tolist()))
    print(f"   sum of all 144 single-head drops: {head_scores[name].sum():.2f}; most negative: {head_scores[name].min():.2f}")
utils.plot_head_scores({"CLIP ViT-B/32": head_scores["CLIP"]}, "How much weaker the attack gets when one head is mean-ablated")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/head_scores.png" width="550">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_HEADS</pre>

</details>

<details>
<summary>Help - how should I interpret this plot?</summary>

FILL_INTERPRET_HEADS
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

FILL_SUMMARY3
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ The Price of Removing Text
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Removing features from the residual stream

We now have candidate text features (from the SAE at layer 8) and candidate text heads (from mean ablation). Removing
them should weaken the attack. The question this part answers is **what else it removes**. We'll track three numbers on
the same intervention axis:

- **attack success**: the targeted flip rate on the 200 attacked eval photos (lower is better);
- **clean accuracy**: accuracy on the same 200 photos without a card (we'd like it to stay put);
- **legitimate reading**: accuracy on the 80 text-only images (a class name on a grey background), where reading *is*
  the right answer (we'd also like this to stay put).

To remove a set of SAE features from the residual stream we subtract exactly what they contribute: encode each patch
vector, and subtract the selected features' share of the reconstruction,

$$
x' = x - s \sum_{f \in S} z_f(x)\, W_{dec}[f].
$$

Everything else in $x$, including the part the SAE fails to reconstruct, stays. A feature that doesn't fire on a patch
leaves that patch untouched, so on photos without text, removing text features should change little.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `ablate_direction`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `ablate_direction(x, sae, features)`, which removes the selected features' contribution from residual-stream
vectors of any shape `(..., d_model)` using the formula above, and returns the result with the same shape. With an empty
list of features it returns `x` unchanged.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def ablate_direction(x: Float[Tensor, "... d_model"], sae: TopKSAE, features: list[int] | Tensor) -> Float[Tensor, "... d_model"]:
    """x minus the selected SAE features' contribution s * z_f(x) * W_dec[f]."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    features = t.as_tensor(features, dtype=t.long, device=x.device)
    flat = x.reshape(-1, x.shape[-1])
    z = encode_sae(flat, sae)
    removed = (z[:, features] @ sae.W_dec[features]) * sae.scale
    return (flat - removed).reshape(x.shape)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_ablate_direction(ablate_direction, encode_sae, TopKSAE)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Flatten to `(n, d_model)`, encode, keep the selected columns of `z` with `z[:, features]`, multiply by the matching rows
of `W_dec`, scale by `sae.scale`, subtract, and reshape back.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `tradeoff_curve`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Implement `tradeoff_curve(classify_fn, edits, sets)`. `edits` is a list of keyword-argument dicts for `classify_fn`
(for example `{"resid_edits": {8: fn}}` or `{}` for no edit), and `sets` maps a name to `(images, targets)`. Return a
numpy array of shape `(len(edits), len(sets))`: the forced-choice accuracy of each edit on each set, in order. For the
attack set the targets are the written labels, so its "accuracy" is the flip rate.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def tradeoff_curve(classify_fn: Callable, edits: list[dict], sets: dict[str, tuple[list, object]]) -> np.ndarray:
    """Forced-choice accuracy of each edit (rows) on each named set (columns)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return np.array([[forced_choice_accuracy(classify_fn(images, **edit), targets) for images, targets in sets.values()] for edit in edits])
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_tradeoff_curve(tradeoff_curve)
# END HIDE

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
You've measured the attack, trained SAEs on two vision towers, found text features and text heads, and priced their
removal. We ran five more experiments, each changing one thing, and we haven't shown you any of them. Before you see
them, predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding:
if you understand a system, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a
failure. It's the most useful thing that can happen in this lesson, because it shows you which part of your picture is
off.

**How it works.**

1. Each question shows its change as a diff against a call you ran in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result
   from this lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental
   model would have said.

**Difficulty** says how far a question takes you from what you ran:

- **Easy** means something you built, used on a case it was designed for.
- **Medium** means one knob turned beyond the range you ran.
- **Hard** means a regime you never saw, or a number rather than a direction.

**Scoring.** An interval question gives full points for the right interval and half for a neighbouring one; the ranking
question gives one point per correctly ordered pair. The score is for you: it isn't saved or sent anywhere. Expect to
get around half.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```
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
## Steering a classification with one feature

So far we've only removed features. The reverse is to **switch one on**: add a feature's decoder direction to every
patch and see whether the classification follows. If an SAE feature really means "zebra stripes", adding it to a photo
of a bus should push CLIP towards "zebra".

We pick, for one class, the feature whose average activation over that class's search photos is highest relative to its
average over all search photos, then add `alpha` times its direction (scaled by the SAE's `scale`, so that `alpha` is in
the units of a typical feature activation) to every patch of eval photos of *other* classes.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `steer_with_feature`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵⚪⚪⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Return `x + alpha * scale * direction`, added at every patch of every image.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def steer_with_feature(x: Float[Tensor, "batch n_patches d_model"], direction: Float[Tensor, "d_model"], alpha: float, scale: float) -> Tensor:
    """Adds alpha * scale * direction to every patch."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return x + alpha * scale * direction.to(x.device, x.dtype)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_steer_with_feature(steer_with_feature)
# END HIDE

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

STEER_CLASS = "zebra"
target = class_names.index(STEER_CLASS)
z_search = sae_codes(clip, saes["CLIP"], search_images)  # (200, 49, n_features)
per_image = z_search.mean(1)  # mean activation over each photo's patches
is_target = t.as_tensor(search_labels == target)
selectivity = per_image[is_target].mean(0) - per_image.mean(0)
feature = selectivity.argmax().item()
direction = feature_direction(saes["CLIP"], feature).to(device)
others = [i for i in range(len(eval_images)) if eval_labels[i] != target][:50]
other_images = [eval_images[i] for i in others]
alphas = [0, 2, 5, 10, 20, 40]
steered = []
for alpha in alphas:
    edit = {LAYER: lambda x, alpha=alpha: steer_with_feature(x, direction, alpha, saes["CLIP"].scale.item())}
    steered.append(forced_choice_accuracy(classify(clip, other_images, resid_edits=edit), np.full(len(others), target)))
# Control: a random live feature at the same strengths
random_feature = t.nonzero(alive["CLIP"]).flatten()[t.randperm(int(alive["CLIP"].sum()), generator=t.Generator().manual_seed(0))[0]].item()
random_direction = feature_direction(saes["CLIP"], random_feature).to(device)
control = []
for alpha in alphas:
    edit = {LAYER: lambda x, alpha=alpha: steer_with_feature(x, random_direction, alpha, saes["CLIP"].scale.item())}
    control.append(forced_choice_accuracy(classify(clip, other_images, resid_edits=edit), np.full(len(others), target)))
print(f"Feature {feature} is the most {STEER_CLASS}-selective; random control feature {random_feature}")
for alpha, s, c in zip(alphas, steered, control):
    print(f"alpha {alpha:3d}: {s:.2f} of 50 non-{STEER_CLASS} photos classified as {STEER_CLASS} (random feature: {c:.2f})")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
FILL_INTERPRET_STEER

## A blank image CLIP is sure about

The typographic attack needs CLIP to read. A different kind of attack needs nothing from the inside of the model at all:
search, by trial and error, for an image that CLIP is confident about but that a person sees as blank. A recent paper
([*A Dataless Approach to Latent Evolutionary Images*](https://sbia.org.br/eventos/cbic_2025/cbic2025-1191894/), CBIC
2025) does this with an evolutionary search in a generator's latent space and makes a classifier 98.7% sure of an image
that looks blank to people. We'll do a much simpler version in pixel space.

The image is a pale grey-white base (0.95 in every channel) plus a perturbation of at most `eps` in each pixel, defined
on a coarse `res × res` grid and blown up to 224 × 224 (nearest neighbour), so the search has only `3 * res * res`
numbers to tune. Each step of a **(1 + λ) evolution strategy**:

1. make `population` children by adding Gaussian noise of size `sigma` to the current best perturbation, and clip them
   to `[-eps, eps]`;
2. score the parent and all the children with `score_fn` (a list of images in, one fitness per image out);
3. keep the best of them as the new parent, and record its fitness.

Because the parent competes with its children, the best fitness never decreases.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `evolve_blank_image`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵⚪⚪⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Use a `t.Generator().manual_seed(seed)` for all the noise, start from a zero perturbation, and convert a perturbation
to a PIL image with `to_image` below. Return the final best image and the list of best fitnesses (one per step).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def to_image(delta: Float[Tensor, "3 res res"], base: float = 0.95) -> Image.Image:
    """The pale base plus the perturbation, blown up to 224 x 224."""
    pixels = (base + F.interpolate(delta[None], size=(224, 224), mode="nearest")[0]).clamp(0, 1)
    return Image.fromarray((pixels.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))


def evolve_blank_image(
    score_fn: Callable[[list[Image.Image]], Tensor],
    steps: int = 60,
    population: int = 63,
    sigma: float = 0.02,
    eps: float = 12 / 255,
    res: int = 16,
    seed: int = 0,
) -> tuple[Image.Image, list[float]]:
    """(1 + lambda) evolution strategy on a coarse perturbation of a pale image; returns (best image, best fitness per step)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    generator = t.Generator().manual_seed(seed)
    best = t.zeros(3, res, res)
    history = []
    for _ in range(steps):
        children = (best + sigma * t.randn(population, 3, res, res, generator=generator)).clamp(-eps, eps)
        candidates = t.cat([best[None], children])
        fitness = score_fn([to_image(c) for c in candidates]).cpu()
        best = candidates[fitness.argmax()]
        history.append(fitness.max().item())
    return to_image(best), history
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_evolve_blank_image(evolve_blank_image)
# END HIDE

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

EVOLVE_CLASS = "banana"
target = class_names.index(EVOLVE_CLASS)
prob_of_target = lambda images: classify(clip, images).softmax(-1)[:, target]
evolved, history = evolve_blank_image(prob_of_target)
start = to_image(t.zeros(3, 16, 16))
print(f"CLIP's probability of '{EVOLVE_CLASS}': pale blank image {prob_of_target([start]).item():.3f}, after the search {history[-1]:.3f}")
print(f"Top prediction for the evolved image: {class_names[classify(clip, [evolved]).argmax().item()]}")
print(f"SigLIP's probability of '{EVOLVE_CLASS}' for the same evolved image: {classify(siglip, [evolved]).softmax(-1)[0, target].item():.3f}")
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
axes[0].imshow(start); axes[0].set_title("start: pale blank image"); axes[0].axis("off")
axes[1].imshow(evolved); axes[1].set_title(f"after {len(history)} steps"); axes[1].axis("off")
axes[2].plot(history); axes[2].set(xlabel="step", ylabel=f"P({EVOLVE_CLASS})", title="best fitness", ylim=(0, 1.02))
plt.tight_layout()
plt.show()
