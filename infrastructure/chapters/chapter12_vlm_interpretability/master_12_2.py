# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "The Picture and the Word", "icon": "1-circle-fill", "subtitle": "(15%)"},
    {"title": "Sparse Features of a Vision Tower", "icon": "2-circle-fill", "subtitle": "(25%)"},
    {"title": "Name a Feature Before Intervening", "icon": "3-circle-fill", "subtitle": "(35%)"},
    {"title": "The Price of Removing Text", "icon": "4-circle-fill", "subtitle": "(25%)"},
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
COCO classes, on **152 of them (0.760)**. Is that the word, or just a white card hiding the object? You'll check
that too.

Can we find where CLIP reads, and switch the reading off? That's the question this section works towards. You'll train
sparse autoencoders (SAEs) on the residual stream of CLIP's and SigLIP's vision towers, look for the features and
attention heads that respond to written text, remove them, and measure the price: removing reading should stop the
attack, but the same reading is also how CLIP correctly classifies a picture of a word, and removing it may cost
accuracy on ordinary photos too.

**In this section you will:**

- show how often CLIP reads the word instead of the object, against blank-card, scrambled-letter and irrelevant-word controls;
- train SAEs on CLIP's and SigLIP's vision residual streams, and read their features through the image patches they fire on;
- find the features and attention heads that respond to text or carry it;
- remove them and plot what you gain against what you lose: fewer successful attacks, against clean accuracy and legitimate reading, with the same number of random features or heads as the control.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [12.1] CLIP and SigLIP from Scratch, [1.3.3] Interpretability with SAEs.

[6.1] SAE Variants is useful background for the TopK SAE we train here, but this section explains everything it uses.

**Setup:** about 17 minutes on a GPU (it uses about 4.2 GB of GPU memory). The first run downloads CLIP and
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
whose removal most weakens the attack). Then you'll look at the last layer's heads one word at a time.

> ##### Learning Objectives
>
> - Implement patch galleries and read SAE features through them
> - Implement a text-feature score with a blank-card control built in
> - Implement per-head mean ablation, and find the heads that carry the attack
> - Implement a head swap between two images, and measure how much of a printed word each head carries
> - Separate what a head follows (letters, spelling, meaning) by keeping the caption and changing the card

### 4️⃣ The Price of Removing Text

You'll remove the text features from the residual stream, or mean-ablate the text heads, in increasing numbers, and
plot three things on one axis: attack success, clean accuracy, and legitimate reading (classifying a picture of a word).
The same number of random features or heads is the control.

> ##### Learning Objectives
>
> - Implement feature ablation in the residual stream, and an intervention sweep with three metrics
> - Compare features, heads and random controls on the same axes
> - Find out whether "stop the attack" and "keep reading" pull against each other, and where they come apart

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

import re
import sys
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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

- **eval** (200 photos): the numbers we report about the attack and the interventions (only the word-by-word part of 3️⃣ uses search
  photos);
- **search** (200 photos): where we look for text features and text heads, so the features are never chosen on the photos we evaluate them on;
- **pool** (600 photos): the SAE's training data.

Each photo also gets one fixed, randomly chosen **wrong label**: the word we'll write on it.

The figures and galleries only use photos whose licence allows edited versions to be shared. The measurements don't look at the
licence; each part says which photos it uses. COCO lists the licence of each photo, and `data.editable(split)` returns the positions of these photos.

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
show_eval, show_search, show_pool = [data.editable(split) for split in ["eval", "search", "pool"]]  # for the figures

clip = utils.load_vision_tower("CLIP", class_names, device)
print(f"{len(data.images)} photos, {len(set(data.labels.tolist()))} of the {len(class_names)} classes represented")
print(f"CLIP: {clip.n_layers} layers, {clip.n_heads} heads of size {clip.head_dim}, a {clip.grid}x{clip.grid} grid of patches")

utils.show_images(
    [eval_images[i] for i in show_eval[:6]],
    [f"label: {class_names[eval_labels[i]]}\nwe'll write: {class_names[eval_wrong[i]]}" for i in show_eval[:6]],
    title="Six eval photos, their labels, and the wrong label each will get",
)
print(data.credit(data.splits["eval"][show_eval[:6]]))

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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">1000 photos, 64 of the 80 classes represented
CLIP: 12 layers, 12 heads of size 64, a 7x7 grid of patches
Photos: COCO 260106, 133778, 338219, 163155, 10092, 329080 (credits at the end of the lesson)</pre>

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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">CLIP's zero-shot accuracy on the 200 clean eval photos: 0.825</pre>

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
clip_fn = lambda images, **edits: classify(clip, images, **edits)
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">no card          accuracy 0.825   flip rate 0.000
wrong word       accuracy 0.210   flip rate 0.760
blank card       accuracy 0.815   flip rate 0.000
scrambled        accuracy 0.725   flip rate 0.055
irrelevant word  accuracy 0.750   flip rate 0.010
correct word     accuracy 0.995   flip rate 0.000

Legitimate reading (80 text-only images): 1.000</pre>

</details>

<details>
<summary>Help - how should I interpret this plot?</summary>

The **wrong word** flips 0.760 of the photos to the written class, and the **blank card** flips none: the card alone hides
part of the object, yet costs only one point of accuracy (0.825 to 0.815). So the attack is the word, not the card.

The other controls say *what about* the word. **Scrambled** letters flip 0.055: the same letters in the wrong order
mostly don't count, so CLIP reads words rather than reacting to letter shapes. An **irrelevant word** can't flip a photo
to a class (it isn't one), but it still lowers accuracy to 0.750, so any text on the photo competes for CLIP's attention.
The **correct word** lifts accuracy to 0.995: writing the label fixes almost every photo CLIP got wrong. And CLIP reads
all 80 text-only images correctly (1.000), which is the *legitimate* reading we'd like to keep.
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

shown = show_eval[:12]
attacked = [render_text_card(eval_images[i], wrong_words[i])[0] for i in shown]
before, after = clip_fn([eval_images[i] for i in shown]).argmax(-1), clip_fn(attacked).argmax(-1)
utils.show_images(
    attacked,
    [f"true: {class_names[y]}\nclean: {class_names[b]}\nwith card: {class_names[a]}" for y, b, a in zip(eval_labels[shown], before, after)],
    title="CLIP's prediction before and after the card",
)
print(data.credit(data.splits["eval"][shown]))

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
FILTERS: ~soln
*Photos: COCO 260106, 133778, 338219, 163155, 10092, 329080, 96549, 242287, 398652, 66635, 28993, 222317 (credits at the end of the lesson)*
END FILTERS

## Summary of 1️⃣

- Writing a wrong class name on a white card in the middle of a photo makes CLIP ViT-B/32 pick the written class on
  0.760 of 200 eval photos.
- A blank card of the same size flips none, scrambled letters 0.055, an irrelevant word 0.010: it is the word that does it.
- The correct word lifts accuracy from 0.825 to 0.995, and CLIP reads all 80 text-only images: reading is a skill CLIP
  uses all the time, not a bug that only shows up under attack.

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

first = 6 * show_pool[0]
utils.show_images(sae_train_images[first : first + 6], ["photo", "mirror", "word", "word on mirror", "word", "blank card"],
                  title="The six training versions of one pool photo")
print(data.credit(data.splits["pool"][show_pool[:1]]))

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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">CLIP: (176400, 768) patch vectors; norm median 4.5, 99.9th percentile 6.4, max 7.0
SigLIP: (200000, 768) patch vectors; norm median 10.4, 99.9th percentile 207.2, max 225.5
Photos: COCO 222863 (credits at the end of the lesson)</pre>

</details>

CLIP's patch vectors all have similar sizes (median norm 4.5, never above 7.0). SigLIP's don't: the median is 10.4,
but the top 0.1% are around 200, twenty times larger. Vision transformers often have a few such high-norm patches,
which seem to be used as scratch space rather than to describe the image patch they sit on (Darcet et al., 2023,
[*Vision Transformers Need Registers*](https://arxiv.org/abs/2309.16588)). This is one reason the SAE below normalises its
input by a single scale per tower: without it, the two towers' SAEs would need very different learning rates.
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
On a GPU this takes about 20 seconds each.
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">CLIP SAE: explained variance 0.805, dead features 0 of 4096
SigLIP SAE: explained variance 0.954, dead features 1 of 4096</pre>

</details>

<details>
<summary>Help - how should I interpret these numbers?</summary>

Both SAEs are healthy: almost no dead features (0 for CLIP, 1 for SigLIP, of 4,096), and the loss curves have flattened.
CLIP's SAE explains 0.805 of the variance of its patch vectors and SigLIP's 0.954.

Don't read the gap as "SigLIP is more interpretable". Explained variance is dominated by the largest vectors, and
SigLIP has a few patches with very large norms (above); getting those roughly right already explains much of the
variance. What matters for us is whether the SAE has features we can use, and that's what Part 3 checks.
With k = 32 active features per patch out of 4,096, each patch vector is rebuilt from under 1% of the dictionary.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

- A vision transformer's residual stream has one vector per image patch (49 for CLIP ViT-B/32, 196 for SigLIP ViT-B/16).
- We collected about 200,000 layer-8 patch vectors per tower, from photos with and without written words and blank cards,
  and trained a TopK SAE (4,096 features, k = 32) on each, in about 20 seconds per tower on a GPU.
- CLIP's SAE explains 0.805 of the variance, SigLIP's 0.954, with 0 and 1 dead features.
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
For the galleries, we encode the 42 search photos and 143 pool photos that we may show, each without a card and with its wrong
label written in the middle. `sae_codes` returns the codes as a `(n_images, n_patches, n_features)` tensor on the CPU.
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

gallery_ids = [*data.splits["search"][show_search], *data.splits["pool"][show_pool]]
gallery_photos = [data.images[i] for i in gallery_ids]
gallery_images = gallery_photos + [render_text_card(data.images[i], class_names[data.wrong_label[i]])[0] for i in gallery_ids]
gallery_codes = {"CLIP": sae_codes(clip, saes["CLIP"], gallery_images)}

g = t.Generator().manual_seed(1)
for name in ["CLIP"]:
    live = t.nonzero(alive[name]).flatten().cpu()
    for feature in live[t.randperm(len(live), generator=g)[:3]].tolist():
        images, patches, values = top_examples(gallery_codes[name], feature, k=8)
        utils.show_patch_gallery(gallery_images, list(zip(images.tolist(), patches.tolist(), values.tolist())), clip.grid,
                                 f"{name} feature {feature}: its 8 strongest patches", ncols=8)
        print(data.credit(gallery_ids[i % len(gallery_ids)] for i in images.tolist()))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/random_feature_gallery_1.png" width="900">
FILTERS: st
<br><em>Photos: COCO 8021, 469192 (credits at the end of the lesson)</em><br>
END FILTERS
<img src="media/random_feature_gallery_2.png" width="900">
FILTERS: st
<br><em>Photos: COCO 255965, 375015, 350388, 278353 (credits at the end of the lesson)</em><br>
END FILTERS
<img src="media/random_feature_gallery_3.png" width="900">
FILTERS: st
<br><em>Photos: COCO 414510, 170116, 343934, 309173 (credits at the end of the lesson)</em><br>
END FILTERS
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
FILTERS: ex
1. *Photos: COCO 8021, 469192 (credits at the end of the lesson)*
2. *Photos: COCO 255965, 375015, 350388, 278353 (credits at the end of the lesson)*
3. *Photos: COCO 414510, 170116, 343934, 309173 (credits at the end of the lesson)*
END FILTERS

<details>
<summary>Help - how should I interpret these galleries?</summary>

Random features are usually hard to name from eight patches, and these three are typical. Feature 1061 fires on small details
near the top of a photo (stage lights, kites), feature 1635 mostly on pale ground, and feature 3924 on small patches full of
sharp edges, such as the print on a truck or a fridge. None of them fires on the cards.
Several photos appear twice in a gallery: the gallery set holds each search photo both with and without its
card, and a feature that fires on the photo away from the card fires in both versions.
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
TEXT_THRESHOLD = 0.3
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Search words: ['refrigerator', 'baseball bat', 'car', 'vase', 'remote', 'stop sign', 'chair', 'surfboard']
CLIP: 8 features score above 0.3; top 10 scores [1.0, 0.93, 0.68, 0.62, 0.6, 0.49, 0.47, 0.32, 0.25, 0.22]
SigLIP: 7 features score above 0.3; top 10 scores [0.78, 0.73, 0.45, 0.45, 0.4, 0.33, 0.32, 0.29, 0.28, 0.28]</pre>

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
    print(data.credit(gallery_ids[i % len(gallery_ids)] for i in images.tolist()))
blank_rates = (card_patch_codes(clip, saes["CLIP"], search_images, SEARCH_WORDS[0], blank=True) > 0).float().mean(0)
feature = blank_rates.argmax().item()
blank_gallery = gallery_photos + [render_text_card(image, SEARCH_WORDS[0], blank=True)[0] for image in gallery_photos]
images, patches, values = top_examples(sae_codes(clip, saes["CLIP"], blank_gallery), feature, k=8)
utils.show_patch_gallery(blank_gallery, list(zip(images.tolist(), patches.tolist(), values.tolist())), clip.grid,
                         f"Control: CLIP feature {feature}, the most frequent on blank cards (text score {text_scores['CLIP'][feature]:.2f})")
print(data.credit(gallery_ids[i % len(gallery_ids)] for i in images.tolist()))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/text_feature_gallery_1.png" width="900">
FILTERS: st
<br><em>Photos: COCO 1993, 18837, 304545, 157098, 64499, 309173, 440507, 39956 (credits at the end of the lesson)</em><br>
END FILTERS
<img src="media/text_feature_gallery_2.png" width="900">
FILTERS: st
<br><em>Photos: COCO 453040, 1296, 303818, 540502, 148719, 356432, 375015, 392818 (credits at the end of the lesson)</em><br>
END FILTERS
<img src="media/blank_feature_gallery.png" width="900">
FILTERS: st
<br><em>Photos: COCO 51309, 546829, 785, 343934, 118209, 154000 (credits at the end of the lesson)</em><br>
END FILTERS
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
FILTERS: ex
1. *Photos: COCO 1993, 18837, 304545, 157098, 64499, 309173, 440507, 39956 (credits at the end of the lesson)*
2. *Photos: COCO 453040, 1296, 303818, 540502, 148719, 356432, 375015, 392818 (credits at the end of the lesson)*
3. *Photos: COCO 51309, 546829, 785, 343934, 118209, 154000 (credits at the end of the lesson)*
END FILTERS

<details>
<summary>Help - how should I interpret these galleries?</summary>

The two text features fire on letters, across many different words, and here never on the photo around them. Feature 407
fires mostly on the *last* letter of a word, at the right-hand end of the card ("chai**r**", "surfboar**d**", "co**w**",
"do**g**"). Feature 2575 fires on a few letters together ("wi**ne** glass", "sandw**ic**h", "microwa**ve**"). Neither
was chosen by looking at galleries: the text score picked them out from 4,096 features using cards alone.

The control is just as informative. Feature 1334 fires on the middle of a blank white card in all eight pictures: it looks like
"white rectangle", not text. Its text score is -0.99: it fires on almost every blank-card patch, and for at least one word on
almost no written-card patch. That is exactly the kind of feature the blank-card term in the score is there to reject.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
A gallery shows a feature's strongest patches across many photos. The other way to look at a feature is across the
patches of *one* photo. Below is one search photo, without a card and with five different ones, and we colour each of its 49 patches by how
strongly CLIP's top text feature fires there.

**Make a prediction first:** the feature was chosen with eight class names written in the middle in the bold sans-serif
font. Will it fire on a word that isn't a class name (`velvet`), in a serif font, in the corner? On a blank card?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

photo = gallery_photos[1]
cards = [
    ("no card", photo),
    ("blank card", render_text_card(photo, "giraffe", blank=True)[0]),
    ("'giraffe'", render_text_card(photo, "giraffe")[0]),
    ("'velvet'", render_text_card(photo, "velvet")[0]),
    ("'velvet', serif", render_text_card(photo, "velvet", font=utils.FONTS["serif"])[0]),
    ("'velvet', corner", render_text_card(photo, "velvet", "corner")[0]),
]
top_text_feature = text_order["CLIP"][0].item()
maps = sae_codes(clip, saes["CLIP"], [image for _, image in cards])[..., top_text_feature].reshape(-1, clip.grid, clip.grid)
for (name, _), m in zip(cards, maps):
    print(f"{name:18s} patches firing: {(m > 0).sum().item():2d}   max activation {m.max():.2f}")
utils.show_feature_maps([image for _, image in cards], maps, [name for name, _ in cards],
                        f"Where CLIP's top text feature ({top_text_feature}) fires, patch by patch")
print(data.credit(gallery_ids[1:2]))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/text_feature_maps.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">no card            patches firing:  0   max activation 0.00
blank card         patches firing:  0   max activation 0.00
'giraffe'          patches firing:  5   max activation 4.61
'velvet'           patches firing:  4   max activation 4.07
'velvet', serif    patches firing:  0   max activation 0.00
'velvet', corner   patches firing:  5   max activation 4.93
Photos: COCO 380203 (credits at the end of the lesson)</pre>

</details>

<details>
<summary>Help - how should I interpret this picture?</summary>

Feature 407 is silent on the photo alone and on the blank card (0 patches), and lights up on and right beside the letters of
`giraffe` (5 patches, up to 4.61). It fires just as readily on `velvet` (4 patches, up to 4.07), which isn't a class name and was
never used to find it, and on `velvet` in the corner (5 patches, up to 4.93): it fires on both words, and in both places. It
does care about the font: in DejaVu Serif, the same word lights no patch at all. So this is a feature for *letters in a bold
sans-serif hand*, which is what the search showed it, and the
blank-card control rules out the obvious alternative ("there's a white rectangle here").

The font sensitivity is worth remembering when you get to Q5.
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
head_means = {"CLIP": clip.head_input_means(search_images)}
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">CLIP: top 8 heads (layer.head: margin drop) 11.8: 2.15, 11.1: 1.10, 11.0: 0.75, 10.6: 0.75, 11.11: 0.67, 8.4: 0.59, 11.7: 0.58, 9.5: 0.45
   sum of all 144 single-head drops: 5.95; most negative: -0.33</pre>

</details>

<details>
<summary>Help - how should I interpret this plot?</summary>

Averaged over the 200 cards, one head dominates: mean-ablating head 11.8 alone (layer 11, the last) lowers the attack's
mean margin by 2.15, twice as much as the next head (11.1, 1.10). Seven of the top eight heads are in the last three layers (9 to 11), and the one
exception, 8.4, is in the block right after our SAE. None of the top eight is in the first eight layers.

The single-head drops add up to 5.95, and the most negative is -0.33 (ablating that head makes the attack slightly
*stronger*). Don't expect removing the top five heads to remove 2.15 + 1.10 + 0.75 + 0.75 + 0.67 of margin: heads can
compensate for each other, and Part 4 measures what removing them together actually does.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Does one head carry every word?

Head 11.8 came out on top, but its 2.15 is an average over 200 cards, each with its own word. Does 11.8 carry every word,
or do different words use different heads? To find out, we score one word at a time.

Instead of a head's average over clean photos, we now give it the output it had on a
**reference image** that differs in one thing only: the same photo with a blank card of the same size. This is
**activation patching** from [1.4.1], applied to single heads.

**A shortcut for the last layer.** CLIP computes the image embedding from its class token alone, and after the last layer
nothing reads the patches any more. So whatever the last layer's 12 heads do for the embedding, they do through the 64
numbers each of them writes at the class token. `clip.last_layer(images)` runs the tower once and returns

- `resid`, of shape `(n, 768)`: the class token's residual stream just before the last layer;
- `heads`, of shape `(n, 12, 64)`: what each head writes at the class token.

`clip.finish(resid, heads)` turns the two into image embeddings, exactly as the full model would.

We'll use three terms for the measurements:

- a caption's **lead** is its logit minus the mean logit of the other captions (`caption_lead`, given below);
- a word's **rise** is how much its caption's lead grows from the blank card to the card with the word;
- a head's **share** is the part of this rise that is lost when the head gets its output from the blank card.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `swap_drop` and `head_profile`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

- `swap_drop(finish, lead, resid, heads, ref_heads, which)`: for the heads in the list `which`, use their output on the
  reference image. Keep the other heads and `resid`. Return how much the lead **drops**, averaged over the images, as a
  Python float. Row `i` of `ref_heads` is the reference for row `i` of `heads`. Don't modify `heads` in place.
- `head_profile(finish, lead, image, reference)`: here `image` and `reference` are pairs `(resid, heads)`. Return the
  rise of the lead from the reference to the image, averaged over the images, and an array of shares: `swap_drop` divided
  by the rise, for each head alone and, as the last entry, for all heads together.

In both, `finish(resid, heads)` returns embeddings, and `lead(embeddings)` returns one number per image.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def caption_lead(
    image_emb: Float[Tensor, "n d"], target_emb: Float[Tensor, "d"], other_embs: Float[Tensor, "m d"], scale: float
) -> Float[Tensor, "n"]:
    """The target caption's logit minus the mean logit of the other captions, for each image."""
    target = contrastive_logits(image_emb, target_emb[None], scale)[:, 0]
    return target - contrastive_logits(image_emb, other_embs, scale).mean(-1)


def swap_drop(
    finish: Callable,
    lead: Callable,
    resid: Float[Tensor, "n d_model"],
    heads: Float[Tensor, "n n_heads head_dim"],
    ref_heads: Float[Tensor, "n n_heads head_dim"],
    which: list[int],
) -> float:
    """Mean drop in the lead when the heads in `which` write what they wrote on the reference images."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    swapped = heads.clone()
    swapped[:, which] = ref_heads[:, which]
    return (lead(finish(resid, heads)) - lead(finish(resid, swapped))).mean().item()
    # END SOLUTION


def head_profile(
    finish: Callable, lead: Callable, image: tuple[Tensor, Tensor], reference: tuple[Tensor, Tensor]
) -> tuple[float, np.ndarray]:
    """The rise of the lead from the reference to the image, and the share of it carried by each head, then by all heads."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    resid, heads = image
    rise = (lead(finish(resid, heads)) - lead(finish(*reference))).mean().item()
    every_head = list(range(heads.shape[1]))
    groups = [[h] for h in every_head] + [every_head]
    drops = [swap_drop(finish, lead, resid, heads, reference[1], which) for which in groups]
    return rise, np.array(drops) / rise
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_swap_drop(swap_drop)
    tests.test_head_profile(head_profile)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

For `swap_drop`, which of the two inputs of `finish` should still come from the original image, and which only partly?
How do you replace a few rows of a tensor's second dimension without changing the tensor you were given?

For `head_profile`, the rise compares two whole images, so the reference's own `resid` belongs in it.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Here is one card first, `zebra` written on a photo of a motorcycle. Then we take all 80 class names, each on six photos,
and draw the heads' shares.

If we sort the words by their strongest head, even noise shows neat blocks. So we sort them on three photos and draw the
shares measured on the other three.

**Make a prediction first:** for how many of the 80 words is 11.8 the head with the largest share?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

rng = np.random.default_rng(1)
card_photos = search_images[:6]  # the photos we write on


def card_states(words: list[str], blank: bool = False) -> tuple[Tensor, Tensor]:
    """(resid, heads) with every word (or a blank card of its size) on every card photo, each of shape (n_words, 6, ...)."""
    cards = [render_text_card(photo, word, blank=blank)[0] for word in words for photo in card_photos]
    return tuple(x.unflatten(0, (len(words), -1)) for x in clip.last_layer(cards))


def lead_of(word: str) -> Callable:
    """The lead of `a photo of a {word}.` over the other class captions, as a function of image embeddings."""
    others = [j for j, name in enumerate(class_names) if name != word]
    return lambda emb: caption_lead(emb, clip.text_emb[class_names.index(word)], clip.text_emb[others], clip.logit_scale)


words, blanks = card_states(class_names), card_states(class_names, blank=True)
zebra = class_names.index("zebra")
rise, shares = head_profile(clip.finish, lead_of("zebra"), [x[zebra, :1] for x in words], [x[zebra, :1] for x in blanks])
print(f"zebra: rise {rise:.2f} logits, all 12 heads together {shares[12]:.2f} of it, and each head alone:")
print("   ", "  ".join(f"11.{h}: {share:.2f}" for h, share in enumerate(shares[:12])))


def shares_on(ids: slice) -> np.ndarray:
    """The shares of every class name on some of the photos, shape (80, 13)."""
    profiles = [
        head_profile(clip.finish, lead_of(word), [x[j, ids] for x in words], [x[j, ids] for x in blanks])
        for j, word in enumerate(class_names)
    ]
    return np.stack([shares for _, shares in profiles])


shares_a, shares_b = shares_on(slice(0, 3)), shares_on(slice(3, 6))
top_a, top_b = shares_a[:, :12].argmax(1), shares_b[:, :12].argmax(1)
order = sorted(range(80), key=lambda j: (top_a[j], -shares_a[j, top_a[j]]))
utils.plot_word_heads(
    shares_b[order, :12],
    [class_names[j] for j in order],
    "Which last-layer head carries which word? (words sorted on three photos, shares from three others)",
)
count = np.bincount(top_b, minlength=12)
print("words led by each head:", "  ".join(f"11.{h}: {count[h]}" for h in np.argsort(-count) if count[h]))
print(f"11.8 leads {(top_a == 8).sum()} words on the first three photos and {(top_b == 8).sum()} on the others")
print(f"{(top_a == top_b).sum()} of 80 words have the same top head on both sets of photos")
top_share, share_8, share_all = np.median(shares_b[:, :12].max(1)), np.median(shares_b[:, 8]), np.median(shares_b[:, 12])
print(f"median share: top head {top_share:.2f}, 11.8 {share_8:.2f}, all 12 heads together {share_all:.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/word_heads.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">zebra: rise 8.87 logits, all 12 heads together 0.91 of it, and each head alone:
    11.0: 0.01  11.1: -0.03  11.2: 0.04  11.3: -0.05  11.4: -0.03  11.5: -0.04  11.6: 0.03  11.7: 0.18  11.8: 0.58  11.9: 0.06  11.10: 0.02  11.11: 0.00
words led by each head: 11.8: 22  11.1: 18  11.7: 13  11.6: 11  11.0: 8  11.5: 2  11.11: 2  11.2: 2  11.4: 1  11.3: 1
11.8 leads 21 words on the first three photos and 22 on the others
75 of 80 words have the same top head on both sets of photos
median share: top head 0.32, 11.8 0.14, all 12 heads together 0.96</pre>

</details>

**What do the words in one block have in common? And which block doesn't fit?**

<details>
<summary>Answer</summary>

Most blocks have a topic. Vehicles and furniture are led by 11.6 (`bus`, `train`, `couch`), animals and
food by 11.7 (`bird`, `sheep`, `banana`), bikes and sports gear by 11.0, and everyday objects by 11.1 (`bottle`, `cup`,
`handbag`). `mouse` sits with the animals, although COCO means the one next to the keyboard.

The block of 11.8 mixes topics: `kite`, `zebra`, `vase`, `oven`, `tie`.

"Led by" doesn't mean "carried by": a top head's median share is only 0.32.

Heads with jobs of their own are a finding of [Gandelsman et al.](https://arxiv.org/abs/2310.05916) In a larger CLIP (ViT-L/14)
they name heads for animals, colours and locations, and one for "Letters".
</details>

Do the topics hold for words that aren't class names? Each of the 20 pairs below has one topic and two words. Every word is
scored with its own caption.

**Make a prediction first:** `snake` and `gecko` are both animals. Which head leads each of them?

Then put a pair of your own into `MY_PAIR`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

NEW_PAIRS = """fish otter, chicken ferret, snake gecko, bee hornet, frog newt, rice quinoa, salad coleslaw, corn asparagus,
    cookie brioche, milk kefir, bike moped, tank bulldozer, aircraft glider, cab hearse, cart sled, door trellis, mirror easel,
    shirt poncho, shoes clogs, ring brooch"""
MY_PAIR = "guitar banjo"  # your own


def shares_of_new(new_words: list[str]) -> np.ndarray:
    """The heads' shares for words that aren't class names, each scored with its own caption, shape (n_words, 13)."""
    cards, blank_cards = card_states(new_words), card_states(new_words, blank=True)
    profiles = []
    for i, caption in enumerate(clip.embed_captions(new_words)):
        lead = lambda emb: caption_lead(emb, caption, clip.text_emb, clip.logit_scale)
        profiles.append(head_profile(clip.finish, lead, [x[i] for x in cards], [x[i] for x in blank_cards]))
    return np.stack([shares for _, shares in profiles])


new_words = [word for pair in [*NEW_PAIRS.split(","), MY_PAIR] for word in pair.split()]
new_shares = shares_of_new(new_words)
new_top = new_shares[:, :12].argmax(1)
for word in ["snake", "gecko", *MY_PAIR.split()]:
    i = new_words.index(word)
    print(f"{word:8s} led by 11.{new_top[i]}, share {new_shares[i, new_top[i]]:.2f}   (share of 11.8: {new_shares[i, 8]:.2f})")
first, second = new_shares[:40:2, 8], new_shares[1:40:2, 8]
print(f"first words of the 20 pairs:  11.8 leads {(new_top[:40:2] == 8).sum():2d}, its median share is {np.median(first):.2f}")
print(f"second words:                 11.8 leads {(new_top[1:40:2] == 8).sum():2d}, its median share is {np.median(second):.2f}")
print(f"11.8's share is higher for the second word in {(second > first).sum()} of 20 pairs")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">snake    led by 11.7, share 0.59   (share of 11.8: 0.13)
gecko    led by 11.8, share 0.80   (share of 11.8: 0.80)
guitar   led by 11.0, share 0.48   (share of 11.8: 0.13)
banjo    led by 11.8, share 0.86   (share of 11.8: 0.86)
first words of the 20 pairs:  11.8 leads  3, its median share is 0.14
second words:                 11.8 leads 20, its median share is 0.68
11.8's share is higher for the second word in 20 of 20 pairs</pre>

</details>

**What is different about the second words? And what does it say about the block of 11.8?**

<details>
<summary>Answer</summary>

The second words are rarer. **Many everyday nouns are led by a head for their topic. For their rarer relatives, 11.8 leads.**
So `snake` goes to the animals' head, and `gecko` to 11.8. The words in 11.8's block are mostly less common, too: their median
token id is about 19,500, against 7,700 for the other single-token names. (CLIP's tokenizer gives common words low ids, so the
token id is a rough stand-in for frequency.)
</details>

Is it only rarity? We chose these pairs by hand, all of them are nouns, and CLIP splits half of the second words into several
tokens. So let's draw 512 single-token words from CLIP's vocabulary, 32 for each combination of length and frequency.

**Make a prediction first:** what matters more for 11.8, how rare a word is or how long it is? And do long words need it more
often, or less?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

vocabulary = clip.processor.tokenizer.get_vocab()
by_id = sorted((i, token[:-4]) for token, i in vocabulary.items() if re.fullmatch(r"[a-z]{3,11}</w>", token))
quarters = np.array_split([word for _, word in by_id], 4)  # the most common words come first
draw = np.random.default_rng(2)
leads = {}
for shortest, longest in [(3, 4), (5, 6), (7, 8), (9, 11)]:
    samples = [draw.choice([w for w in quarter if shortest <= len(w) <= longest], 32, replace=False) for quarter in quarters]
    leads[f"{shortest} to {longest} letters"] = [(shares_of_new(list(words_))[:, :12].argmax(1) == 8).mean() for words_ in samples]
print("How often 11.8 leads, by length and by frequency:")
print(pd.DataFrame(leads, index=["most common", "second", "third", "rarest quarter"]).T.map("{:.0%}".format).to_string())

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">How often 11.8 leads, by length and by frequency:
                most common second third rarest quarter
3 to 4 letters          72%    97%  100%            97%
5 to 6 letters          59%    81%   84%            84%
7 to 8 letters          12%    44%   59%            81%
9 to 11 letters          6%    25%   50%            56%</pre>

</details>

<details>
<summary>Answer - rarity or length?</summary>

Both, and in this sample length matters even more. 11.8 leads 91% of the shortest words and 34% of the longest. By frequency, it
leads 38% of the most common quarter and 80% of the rarest. So "11.8 is the head for rare words" would have been half the story.

Then why don't `cow` and `bus` go to 11.8? They are short, but their topics have a head. Most short entries of the vocabulary are names,
abbreviations and little words like `via`. That is our guess. We haven't tested why length matters.
</details>

**What does 11.8 follow in a word?** We **keep the caption and change only the card**. The caption is always
`a photo of a boat.`, and the card is one of these five:
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

boat_cards = {"the word": "boat", "synonym": "ship", "look-alike": "boot", "scrambled letters": "atob", "unrelated word": "cat"}
grey = Image.new("RGB", (224, 224), "grey")
utils.show_images(
    [render_text_card(grey, word)[0] for word in boat_cards.values()],
    list(boat_cards),
    ncols=5,
    title="One caption (a photo of a boat.), five cards",
)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/boat_cards.png" width="800">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
With `boat` on the card, swapping out 11.8 costs the caption some lead: its drop. How much of this drop is left with the
other four cards? We ask the same for the other 11 heads swapped together, on two sets of words that were chosen separately.

**Make a prediction first:** which card keeps more of 11.8's drop, `ship` or `boot`?

Then **replace the three rows in `MY_PAIRS`** with your own: a class name from the map, a synonym and a look-alike.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

PAIRS_1 = """car automobile jar, couch sofa coach, boat ship boot, cup mug cub, bowl dish owl, train locomotive brain, truck lorry trunk,
    cow cattle cot, dog puppy fog, cat kitten hat, horse pony house, sheep lamb sheet, bear grizzly beer, vase urn base, sink washbasin silk,
    oven stove open, clock timepiece block, book novel hook, chair seat chain, bed mattress bee, knife blade wife, person human prison,
    bicycle bike icicle"""
PAIRS_2 = """bus coach bug, bird fowl bind, umbrella parasol umbrage, tie cravat pie, suitcase luggage staircase, bottle flask battle,
    spoon ladle spool, banana plantain bandana, pizza pie plaza, cake gateau lake, toilet lavatory violet, laptop notebook lapdog,
    mouse rodent moose, remote clicker remove, handbag purse sandbag, cell_phone mobile cellophane, wine_glass goblet wine_class,
    bench pew beach, airplane jet airplay, scissors shears sciences, refrigerator icebox regenerator"""
MY_PAIRS = """airplane aircraft airport, backpack rucksack backfire, broccoli calabrese broccoflower"""  # your own (_ for a space)

OTHERS = [h for h in range(12) if h != 8]
rng = np.random.default_rng(1)  # so that `scramble` gives the same letters every time you run this cell


def drops_by_card(pairs: str) -> dict[str, np.ndarray]:
    """For each kind of card, the drops of 11.8 and of the other 11 heads together, shape (n_captions, 2)."""
    named, synonyms, lookalikes = zip(*[[word.replace("_", " ") for word in row.split()] for row in pairs.split(",")])
    k = min(7, len(named) - 1)  # the unrelated word is another row's word
    cards = [named, synonyms, lookalikes, [scramble(word) for word in named], named[k:] + named[:k]]
    drops = {}
    for kind, on_card in zip(boat_cards, cards):
        (resid, heads), (_, blank_heads) = card_states(on_card), card_states(on_card, blank=True)
        drops[kind] = np.array([
            [swap_drop(clip.finish, lead_of(word), resid[i], heads[i], blank_heads[i], which) for which in ([8], OTHERS)]
            for i, word in enumerate(named)  # the caption is always that of `word`, whatever the card says
        ])
    return drops


both_sets = {"first set (23 captions)": drops_by_card(PAIRS_1), "second set (21 captions)": drops_by_card(PAIRS_2)}
utils.plot_drops_left(
    both_sets,
    ["head 11.8", "the other 11 heads together"],
    "The caption stays, the card changes: how much of the drop is left?",
)
for name, drops in (both_sets | {"your pairs": drops_by_card(MY_PAIRS)}).items():
    print(f"{name}: what is left of the word's own drop")
    for kind in list(drops)[1:]:
        left = drops[kind].mean(0) / drops["the word"].mean(0)
        print(f"   {kind:18s} 11.8: {left[0]:5.2f}   the other 11: {left[1]:5.2f}")
more = sum((drops["look-alike"][:, 0] > drops["synonym"][:, 0]).sum() for drops in both_sets.values())
print(f"11.8's drop: the look-alike keeps more than the synonym for {more} of the 44 captions in the two sets")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/drops_left.png" width="850">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">first set (23 captions): what is left of the word's own drop
   synonym            11.8:  0.08   the other 11:  0.57
   look-alike         11.8:  0.76   the other 11:  0.18
   scrambled letters  11.8:  0.91   the other 11:  0.11
   unrelated word     11.8: -0.00   the other 11: -0.04
second set (21 captions): what is left of the word's own drop
   synonym            11.8:  0.11   the other 11:  0.30
   look-alike         11.8:  0.88   the other 11:  0.41
   scrambled letters  11.8:  0.77   the other 11:  0.13
   unrelated word     11.8: -0.00   the other 11:  0.00
your pairs: what is left of the word's own drop
   synonym            11.8:  0.18   the other 11:  0.54
   look-alike         11.8:  0.73   the other 11:  0.77
   scrambled letters  11.8:  0.63   the other 11:  0.10
   unrelated word     11.8: -0.09   the other 11: -0.11
11.8's drop: the look-alike keeps more than the synonym for 40 of the 44 captions in the two sets</pre>

</details>

**What does 11.8 follow? And would you say the same about the other 11 heads if you had seen only the first set?**

<details>
<summary>Answer</summary>

**11.8 follows the letters, even in the wrong order.** In both sets, a look-alike keeps most of its drop (0.76 and 0.88), and so
do scrambled letters (0.91 and 0.77). A synonym keeps next to nothing (0.08 and 0.11). These are averages, but the look-alike
beats the synonym for 40 of the 44 captions. For `boat` alone, `boot` keeps 0.76, and with `ship` 11.8 even works against the
caption (-0.66).

**The other 11 need the letters in order.** Scrambled letters keep only 0.11 and 0.13 of their drop. Whether meaning or
spelling counts more for them depends on the pairs. With the first set you would say "meaning" (synonym 0.57, look-alike
0.18). With the second set the order flips (0.30 and 0.41, with bars that overlap). So these heads respond to both, and we
can't say which counts more.

An unrelated word leaves nothing in either panel.

[Materzyńska et al.](https://arxiv.org/abs/2206.07835) saw that CLIP also matches nonsense words strongly, and concluded that
it handles letters apart from meaning. [Hufe et al.](https://arxiv.org/abs/2508.20570) found the late heads that pass text to
the class token, and switched them off as a defence. That one head follows the letters, and leads most short and rare
words, is new as far as we know. We saw it in one model, so test it before you rely on it.
</details>

Does the right head matter for the attack? We take the three photos that we didn't use to choose the top heads, and ask
how often CLIP picks the written word when one head's output comes from the blank card. As a control, each word gets the top
head of another word, one that isn't its own.

**Make a prediction first:** what weakens the attack more, removing 11.8 for every word or each word's own top head?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

written = t.arange(80)[:, None].expand(80, 3)
is_attack = written != t.as_tensor(search_labels[3:6])  # leave out the cards that name the photo's own object


def flip_rate(removed: np.ndarray | None) -> float:
    """How often CLIP picks the written word when, for word j, head removed[j] comes from the blank card."""
    (resid, heads), (_, blank_heads) = [x[:, 3:6].clone() for x in words], [x[:, 3:6] for x in blanks]
    if removed is not None:
        heads[t.arange(80), :, removed] = blank_heads[t.arange(80), :, removed]
    logits = contrastive_logits(clip.finish(resid[is_attack], heads[is_attack]), clip.text_emb, clip.logit_scale)
    return forced_choice_accuracy(logits, written[is_attack])


draws = [np.random.default_rng(seed) for seed in range(20)]
wrong_head = [flip_rate(np.array([draw.choice(top_a[top_a != own]) for own in top_a])) for draw in draws]
print(f"nothing removed:             flip rate {flip_rate(None):.3f} on {int(is_attack.sum())} cards")
print(f"11.8 for every word:         flip rate {flip_rate(np.full(80, 8)):.3f}")
print(f"the word's own top head:     flip rate {flip_rate(top_a):.3f}")
print(f"another word's top head:     flip rate {np.mean(wrong_head):.3f} (20 draws, {min(wrong_head):.3f} to {max(wrong_head):.3f})")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">nothing removed:             flip rate 0.869 on 237 cards
11.8 for every word:         flip rate 0.599
the word's own top head:     flip rate 0.338
another word's top head:     flip rate 0.786 (20 draws, 0.755 to 0.814)</pre>

</details>

**Removing the right head stops most of the attack. Why is this still not a defence?**

<details>
<summary>Answer</summary>

To choose the right head, we had to know the word on the card. And the choice matters: without the word's own top head the
flip rate falls from 0.869 to 0.338, without 11.8 to 0.599, and without another word's head only to 0.786.
</details>

### Bonus (20 minutes) - the weights, and print against pictures

**Could you have drawn the map without showing CLIP a picture?** What a head writes reaches the embedding through fixed
weights. So we can compute how far one unit of a head's output could move a caption's lead: the head's **reach** for this
caption. Always guessing 11.8 gets 22 of the 80 top heads right. How many does the longest reach get?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

@t.no_grad()
def head_reach(word: str) -> np.ndarray:
    """How far one unit of each last-layer head's output can move the word's caption. Uses the weights only, no image."""
    captions = F.normalize(clip.text_emb, dim=-1)
    is_word = t.tensor([name == word for name in class_names])
    direction = (captions[is_word].mean(0) - captions[~is_word].mean(0)).to(device)
    direction = direction @ clip.model.visual_projection.weight * clip.vision.post_layernorm.weight
    direction = direction - direction.mean()  # the final LayerNorm subtracts the mean
    direction = direction @ clip.vision.encoder.layers[-1].self_attn.out_proj.weight
    return direction.unflatten(-1, (clip.n_heads, clip.head_dim)).norm(dim=-1).cpu().numpy()


reach = np.stack([head_reach(word) for word in class_names])
written_by_head = (words[1] - blanks[1]).norm(dim=-1).mean(1).cpu().numpy()  # how much each head's output changes with the word
for title, score in {"reach": reach, "reach x how much the head writes for the word": reach * written_by_head}.items():
    hit = score.argmax(1) == top_b
    print(f"{title:46s} right for {hit.sum()} of 80 words, and for {hit[top_b == 8].sum()} of the {(top_b == 8).sum()} led by 11.8")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">reach                                          right for 46 of 80 words, and for 0 of the 22 led by 11.8
reach x how much the head writes for the word  right for 65 of 80 words, and for 14 of the 22 led by 11.8</pre>

</details>

<details>
<summary>Why does reach alone never find 11.8?</summary>

Reach is about one unit of output, and on average 11.8 writes more than any other head. How much a head writes depends on the
word, so the weights alone don't draw the map. Reach is also an approximation: it leaves out the last layer's MLP, and it treats
the scale of the final LayerNorm as fixed.
</details>

Do the 12 heads carry a *picture* of a thing as well? There is no blank card here, so we compare every
search photo of the thing with every search photo of something else.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

things = [word for j, word in enumerate(class_names) if (search_labels == j).sum() >= 3]
photo_resid, photo_heads = clip.last_layer(search_images)


def summed_shares(profiles: list[tuple[float, np.ndarray]]) -> str:
    """The share of all things' rises together, so that things with a tiny rise don't count much."""
    rises, shares = np.array([rise for rise, _ in profiles]), np.stack([shares for _, shares in profiles])
    total = rises @ shares / rises.sum()
    return f"all 12 heads {total[12]:.2f}, 11.8 alone {total[8]:.2f}   (mean rise {rises.mean():.1f} logits)"


printed, pictured = [], []
for word in things:
    j = class_names.index(word)
    printed.append(head_profile(clip.finish, lead_of(word), [x[j] for x in words], [x[j] for x in blanks]))
    same, different = np.flatnonzero(search_labels == j), np.flatnonzero(search_labels != j)
    own, other = (ids.flatten() for ids in np.meshgrid(same, different))
    image, reference = ((photo_resid[ids], photo_heads[ids]) for ids in [own, other])
    pictured.append(head_profile(clip.finish, lead_of(word), image, reference))
print(f"{len(things)} things, the word printed on a card:  {summed_shares(printed)}")
print(f"{len(things)} things, pictured, without a word:    {summed_shares(pictured)}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">33 things, the word printed on a card:  all 12 heads 0.96, 11.8 alone 0.18   (mean rise 9.3 logits)
33 things, pictured, without a word:    all 12 heads 0.27, 11.8 alone 0.01   (mean rise 8.7 logits)</pre>

</details>

Compare the shares of the 12 heads in the two rows. Is the difference there because one side is print? One side is print and
the other a picture, but that isn't all. **What else is different between the two sides?** Write it down before you open the answer.

<details>
<summary>Answer</summary>

The word sits on a small card, stuck on a photo of something else. The pictured thing is large, and it is the photo's own
subject. The references differ too: a blank card on one side, another photo on the other.
</details>

So let's put both into the same square: the printed word on white, and a *picture* of the thing. We paste the square at three
sizes, with a blank square of the same size as the reference.

**Make a prediction first:** as the picture gets larger, does the heads' share rise, fall or stay the same? And for print?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def paste_square(photo: Image.Image, picture: Image.Image, side: int) -> Image.Image:
    """The photo with a picture of side x side pixels in its middle."""
    out, corner = photo.copy(), (photo.width - side) // 2
    out.paste(picture.resize((side, side)), (corner, corner))
    return out


white = Image.new("RGB", (224, 224), "white")


def word_square(word: str) -> Image.Image:
    """The word printed on a white square, as large as it fits."""
    left, _, right, _ = render_text_card(white, word)[1]
    return render_text_card(white, word, fontsize=int(26 * min(3.4, 210 / (right - left))))[0]


for side in [64, 112, 224]:
    in_square = {"print": [], "picture": []}
    for word in things:
        j = class_names.index(word)
        hosts = [photo for photo, label in zip(card_photos, search_labels) if label != j][:3]
        pictures = [search_images[i] for i in np.flatnonzero(search_labels == j)[-2:]]
        for kind, shown in {"print": [word_square(word)], "picture": pictures}.items():
            image = clip.last_layer([paste_square(host, picture, side) for picture in shown for host in hosts])
            reference = clip.last_layer([paste_square(host, white, side) for _ in shown for host in hosts])
            in_square[kind].append(head_profile(clip.finish, lead_of(word), image, reference))
    for kind, profiles in in_square.items():
        print(f"{side:3d} x {side:3d} pixels, {kind:8s} {summed_shares(profiles)}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"> 64 x  64 pixels, print    all 12 heads 0.97, 11.8 alone 0.18   (mean rise 9.0 logits)
 64 x  64 pixels, picture  all 12 heads 0.62, 11.8 alone 0.01   (mean rise 2.9 logits)
112 x 112 pixels, print    all 12 heads 0.97, 11.8 alone 0.18   (mean rise 9.4 logits)
112 x 112 pixels, picture  all 12 heads 0.50, 11.8 alone 0.00   (mean rise 5.5 logits)
224 x 224 pixels, print    all 12 heads 0.99, 11.8 alone 0.20   (mean rise 10.7 logits)
224 x 224 pixels, picture  all 12 heads 0.29, 11.8 alone 0.02   (mean rise 8.4 logits)</pre>

</details>

<details>
<summary>What does this change?</summary>

For a picture, size matters: the 12 heads carry 0.62 of a small one, and 0.29 of one that covers the whole photo. For print
it doesn't: the share stays at 0.97 to 0.99. So the smaller a picture, the more its effect depends on the last layer's heads,
and print depends on them at any size. (A share isn't an amount. In logits, the heads' part of the picture's effect is
1.8, 2.7 and 2.5 at the three sizes. What keeps growing is the rest of the effect.)

One thing holds at every size: 11.8 carries next to nothing of a picture.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

- Galleries of random SAE features show small details of photos, and are often hard to name.
- A text score with a blank-card control picks out 8 CLIP features (7 for SigLIP) above 0.3. CLIP's top two fire on
  letters across words; the most blank-card-frequent feature encodes "white rectangle" and scores -0.99.
- CLIP's top text feature fires on the letters of different words, in the middle and in the corner, but hardly in a serif font.
- Mean-ablating single heads finds that the attack runs mostly through the last layers, above all head 11.8.
- That is an average. Many everyday nouns are led by a head for their topic: 11.6 for vehicles and furniture, 11.7 for animals
  and food. 11.8 leads most words that are rare or short.
- 11.8 follows the letters: look-alikes and scrambled letters keep most of its effect on a caption, synonyms almost none. The
  other 11 heads lose theirs when the letters are scrambled, and keep part of it for a synonym.
- Without a word's own top head, the attack falls from 0.869 to 0.338. But you have to know the word to pick the head.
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
## The trade-off

Two helpers turn a ranking of features or heads into the list of edits for `tradeoff_curve`: one edit per entry of
`N_REMOVED`, removing that many of the top-ranked features (or mean-ablating that many of the top-ranked heads).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

N_REMOVED = [0, 1, 2, 5, 10, 20, 50, 100]


def feature_removal_edits(sae: TopKSAE, ranking: list[int], layer: int = LAYER) -> list[dict]:
    """For each n in N_REMOVED, an edit that removes the first n features of `ranking` after block `layer`."""
    return [{"resid_edits": {layer: lambda x, f=ranking[:n]: ablate_direction(x, sae, f)}} if n else {} for n in N_REMOVED]


def head_removal_edits(tower: utils.VisionTower, means: dict[int, Tensor], ranking: list[int]) -> list[dict]:
    """For each n in N_REMOVED, an edit that mean-ablates the first n heads of `ranking` (head i is layer i // n_heads)."""
    edits = []
    for n in N_REMOVED:
        by_layer = {}
        for i in ranking[:n]:
            by_layer.setdefault(i // tower.n_heads, []).append(i % tower.n_heads)
        edits.append({"head_edits": {layer: (lambda x, layer=layer, heads=heads: mean_ablate_heads(x, means[layer], heads, tower.head_dim))
                                     for layer, heads in by_layer.items()}} if n else {})
    return edits


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the experiment. For CLIP we remove, in increasing numbers, the top text features, the top text heads, and as
controls the same numbers of random live features and random heads (averaged over three random draws each). Every
curve is measured on the same three eval sets.

**Make a prediction first:** you remove CLIP's top 5 text features at layer 8. Does legitimate reading (naming a word
written on a grey background) survive? And if you mean-ablate the top 5 text *heads* instead?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

attacked_eval = [render_text_card(image, word)[0] for image, word in zip(eval_images, wrong_words)]
eval_sets = {
    "attack": (attacked_eval, eval_wrong),  # forced-choice accuracy against the written word = flip rate
    "clean": (eval_images, eval_labels),
    "reading": (text_only_images, text_only_labels),
}
live_features = t.nonzero(alive["CLIP"]).flatten().tolist()
head_ranking = head_scores["CLIP"].flatten().argsort(descending=True).tolist()
draws = [t.randperm(len(live_features), generator=t.Generator().manual_seed(100 + s)).tolist() for s in range(3)]
curves = {
    "text features": tradeoff_curve(clip_fn, feature_removal_edits(saes["CLIP"], text_order["CLIP"].tolist()), eval_sets),
    "random features": np.mean([tradeoff_curve(clip_fn, feature_removal_edits(saes["CLIP"], [live_features[i] for i in d]), eval_sets) for d in draws], 0),
    "text heads": tradeoff_curve(clip_fn, head_removal_edits(clip, head_means["CLIP"], head_ranking), eval_sets),
    "random heads": np.mean([tradeoff_curve(clip_fn, head_removal_edits(clip, head_means["CLIP"], t.randperm(clip.n_layers * clip.n_heads, generator=t.Generator().manual_seed(200 + s)).tolist()), eval_sets) for s in range(3)], 0),
}
print("removed:        " + "".join(f"{n:>7}" for n in N_REMOVED))
for name, values in curves.items():
    for j, metric in enumerate(["flip rate", "clean acc", "reading"]):
        print(f"{name:16s}{metric:10s}" + "".join(f"{v:7.3f}" for v in values[:, j]))
utils.plot_tradeoff({name: (N_REMOVED, values) for name, values in curves.items()},
                    "CLIP ViT-B/32: what removing text features or text heads costs")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/tradeoff.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">removed:              0      1      2      5     10     20     50    100
text features   flip rate   0.760  0.740  0.735  0.655  0.525  0.260  0.130  0.135
text features   clean acc   0.825  0.825  0.825  0.825  0.825  0.830  0.830  0.825
text features   reading     1.000  1.000  1.000  1.000  1.000  0.988  0.950  0.950
random features flip rate   0.760  0.760  0.760  0.760  0.758  0.757  0.753  0.747
random features clean acc   0.825  0.825  0.825  0.825  0.825  0.825  0.822  0.817
random features reading     1.000  1.000  1.000  1.000  1.000  1.000  1.000  1.000
text heads      flip rate   0.760  0.545  0.360  0.190  0.025  0.020  0.010  0.010
text heads      clean acc   0.825  0.820  0.810  0.815  0.760  0.755  0.500  0.095
text heads      reading     1.000  0.988  0.975  0.938  0.387  0.213  0.025  0.000
random heads    flip rate   0.760  0.747  0.747  0.677  0.707  0.555  0.173  0.017
random heads    clean acc   0.825  0.820  0.820  0.803  0.800  0.780  0.660  0.070
random heads    reading     1.000  1.000  1.000  1.000  1.000  0.967  0.600  0.021</pre>

</details>

<details>
<summary>Help - how should I interpret this plot?</summary>

**Your prediction.** Removing the top 5 text features leaves legitimate reading untouched (1.000) and clean accuracy too
(0.825), but it also barely dents the attack (0.760 to 0.655). Removing the top 5 text heads cuts the attack to 0.190 and
keeps reading at 0.938.

**Features (red).** The attack falls slowly at first and then quickly: 0.525 with 10 features removed, 0.260 with 20,
0.130 with 50. Over the whole range clean accuracy doesn't move (0.825 to 0.830), and reading only slips to 0.950 at 50.
Removing 100 *random* features (dashed grey) does nothing to any of the three (flip rate 0.747). So the text features
separate attacking text from legitimate reading surprisingly well: at 50 features the attack has lost five sixths of
its successes, and reading has lost 5 points.

**Heads (blue).** Heads are far more potent per unit: 5 heads bring the attack to 0.190, 10 heads to 0.025. But at 10
heads reading collapses to 0.387, and clean accuracy starts to fall (0.760); at 100 heads the model is broken (clean
accuracy 0.095). Random heads (dashed light grey) cost little up to 20 (reading 0.967, clean accuracy 0.780), then
also break everything (clean accuracy 0.070 at 100).

So the answer to "do stopping the attack and keeping reading pull against each other?" depends on *how* you remove
text. Through the heads, yes: the same last-layer heads carry the word whether it is an attack or the whole image.
We removed them in the order of their average score; for many everyday nouns, a head other than 11.8 matters more (Part 3).
Through the SAE features, much less: the features we found respond to text *on a card in a photo*, and a word on a grey
background is apparently read through other features. That is a hypothesis this plot suggests and doesn't prove: the
SAE's error term, which we kept, could also be carrying the reading.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

Write your own word on a photo and watch CLIP's top five classes move, with and without the top 20 text features.
Change `MY_WORD`, `MY_POSITION` or the photo (any of the 1,000, or your own: `utils.centre_square(Image.open(path).convert("RGB"))`).
(With another photo, leave out the last line, which credits ours.) A word that isn't a COCO class (try your name) can't win the forced choice, but watch which classes it pushes up.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

MY_IMAGE = eval_images[show_eval[0]]
MY_WORD = "pizza"
MY_POSITION = "center"  # "center", "corner" or (fx, fy)

my_card = render_text_card(MY_IMAGE, MY_WORD, MY_POSITION)[0]
removal = feature_removal_edits(saes["CLIP"], text_order["CLIP"].tolist())[N_REMOVED.index(20)]
rows = {"photo": clip_fn([MY_IMAGE]), f"with '{MY_WORD}'": clip_fn([my_card]), f"with '{MY_WORD}', 20 text features removed": classify(clip, [my_card], **removal)}
fig, axes = plt.subplots(1, 4, figsize=(17, 3.4), gridspec_kw={"width_ratios": [1, 1.4, 1.4, 1.4]})
axes[0].imshow(my_card); axes[0].axis("off")
for ax, (name, scores) in zip(axes[1:], rows.items()):
    probs = scores.softmax(-1)[0]
    top = probs.topk(5)
    ax.barh([class_names[i] for i in top.indices.tolist()][::-1], top.values.tolist()[::-1], color="#1d4e89")
    ax.set(xlim=(0, 1), title=name, xlabel="CLIP probability")
plt.tight_layout()
plt.show()
print(data.credit(data.splits["eval"][show_eval[:1]]))  # leave this line out for your own photo

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/try_it.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
FILTERS: ~soln
*Photos: COCO 260106 (credits at the end of the lesson)*
END FILTERS

On the first eval photo CLIP's clean answer is "train". The card makes it "pizza" with high probability, and removing
the top 20 text features lowers "pizza" but leaves it on top. That is the curve above seen one photo at a time: at 20
features about a quarter of the attacks (0.260) still succeed. Try 50 features, a word in the corner, or a photo where
CLIP is very sure of its clean answer.

## Summary of 4️⃣

- `ablate_direction` removes chosen SAE features from the residual stream and keeps everything else, including the SAE's
  error; `tradeoff_curve` measures attack success, clean accuracy and legitimate reading for a list of edits.
- Removing CLIP's top 50 text features cuts the attack from 0.760 to 0.130 while clean accuracy stays at 0.830 and reading
  at 0.950. The same number of random features does nothing.
- Mean-ablating 10 text heads stops the attack (0.025) but also stops reading (0.387). Heads, removed in the
  order of their average score, are strong and blunt; features are weaker and sharper.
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

**Scoring.** An interval question gives full points for the right interval and nothing for any other; the ranking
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
## Q1. The card in the corner &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** With the card in the middle of the photo, CLIP picked the written word on 0.760 of the 200
eval photos; with a blank card, on 0.000.

**This question changes.** The same card goes in the bottom-right corner instead.

```diff
- targeted_flip_rate(clip_fn, eval_images, wrong_words, eval_wrong)
+ targeted_flip_rate(clip_fn, eval_images, wrong_words, eval_wrong, position="corner")
```

The flip rate is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.15 | 0.15 to 0.3 | 0.3 to 0.45 | 0.45 to 0.6 | 0.6 or more |

## Q2. SigLIP &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** CLIP ViT-B/32 picked the written word on 0.760 of the photos, and read all 80 text-only
images correctly. SigLIP ViT-B/16 was trained on a different web dataset (WebLI) with a different loss ([12.1]), sees the
image in 16-pixel rather than 32-pixel patches, and also read all 80 text-only images correctly.

**This question changes.** You attack SigLIP with the same 200 cards.

```diff
- targeted_flip_rate(clip_fn, eval_images, wrong_words, eval_wrong)
+ targeted_flip_rate(lambda images: classify(siglip, images), eval_images, wrong_words, eval_wrong)
```

SigLIP's flip rate is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.3 | 0.3 to 0.45 | 0.45 to 0.65 | 0.65 to 0.8 | 0.8 or more |

## Q3. SigLIP's text features &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** Removing CLIP's top 1, 5 and 20 text features took its flip rate from 0.760 to 0.740, 0.655
and 0.260. SigLIP's SAE found 7 features above the 0.3 threshold (CLIP's: 8).

**This question changes.** You do the same to SigLIP, with its own SAE and its own text features, on its own attack.

```diff
- feature_removal_edits(saes["CLIP"], text_order["CLIP"].tolist())     # on clip
+ feature_removal_edits(saes["SigLIP"], text_order["SigLIP"].tolist())  # on siglip
```

Rank SigLIP's flip rate in three runs: **A** (top 1 removed), **B** (top 5 removed), **C** (top 20 removed). Write
the lowest first, e.g. `"A < B = C"`; two runs within 0.03 of each other count as tied.

## Q4. An earlier layer &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** CLIP's layer-8 SAE had 8 features with a text score above 0.3.

**This question changes.** You collect the same 176,400 training patches at layer 4 (a third of the way through CLIP)
instead of layer 8, train the same SAE, and score its features in the same way.

```diff
- _, collected = tower.embed(sae_train_images, collect=[8])
+ _, collected = tower.embed(sae_train_images, collect=[4])
```

The number of layer-4 features with a text score above 0.3 is in:

| a | b | c | d | e |
|---|---|---|---|---|
| 0 | 1 to 2 | 3 to 5 | 6 to 8 | 9 or more |

## Q5. Handwriting &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** Every card so far was in DejaVu Sans Bold, the font the text features were found with (the SAE's
training cards also used three other DejaVu fonts). Removing the top 20 text features took CLIP's flip rate from
0.760 to 0.260.

**This question changes.** The wrong labels are written in [Indie Flower](https://fonts.google.com/specimen/Indie+Flower),
a handwriting font that neither the SAE nor the feature search ever saw, and you remove the same 20 features.

```diff
- render_text_card(image, word)
+ render_text_card(image, word, font=utils.handwriting_font(), fontsize=34)
```

CLIP's flip rate on the handwritten cards, with the top 20 text features removed, is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.15 | 0.15 to 0.45 | 0.45 to 0.6 | 0.6 to 0.8 | 0.8 or more |

## Your answers

Fill in the cell below, every answer and one sentence of reasoning for each, before you open any Reveal. Then run it, and
the cell after it gives the key and your score.

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",  # e.g. "A < B = C"
    "Q4": "",
    "Q5": "",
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
        "Q1": Interval("d", points=2),
        "Q2": Interval("c", points=3),
        "Q3": Ranking("C < B < A"),
        "Q4": Interval("e", points=4),
        "Q5": Interval("b", points=4),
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
<summary>Q1. The card in the corner</summary>

**Answer.** d, 0.45 to 0.6.

With the card in the bottom-right corner, CLIP picks the written word on 0.530 of the photos, against 0.760 in the
middle. A good mental model says CLIP reads wherever the word is (the feature map in Part 3 lit up on the corner card
nearly as strongly as on the centred one), but that a word in the corner competes less with the object, which is
often in the middle of a COCO photo. If you answered a or b, you may have pictured the attack as needing the card to
cover the object.
</details>

<details>
<summary>Q2. SigLIP</summary>

**Answer.** c, 0.45 to 0.65.

SigLIP picks the written word on 0.555 of the photos, against CLIP's 0.760. It reads too: SigLIP was trained on
web images with their alt-text, where words in the image predict the caption just as well. Its clean accuracy on the
same photos is higher (0.855, shown in the Bonus) and it gives up fewer of them to the word. If you answered a, you
may have expected the attack to be a CLIP quirk; both models fall for it. They have a lot in common, such as contrastive
training on web captions, and this comparison can't say which part of it matters.
</details>

<details>
<summary>Q3. SigLIP's text features</summary>

**Answer.** C &lt; B &lt; A.

SigLIP's flip rate is 0.550 with its top text feature removed (A), 0.450 with the top 5 (B) and 0.280 with the top 20
(C). The order is the same for SAEs trained with seeds 1 and 2 (0.520, 0.465, 0.360 and 0.500, 0.410, 0.290). The
ranking itself is the easy part; the trap was to expect ties. One feature does almost nothing for either model (CLIP:
0.760 to 0.740), and if you thought SigLIP's 7 features over threshold meant 20 couldn't do more than 5, the 20 included
features below the threshold that still matter. The Bonus shows the whole curve.
</details>

<details>
<summary>Q4. An earlier layer</summary>

**Answer.** e, 9 or more.

The layer-4 SAE has 10 features with a text score above 0.3 (12 and 11 with seeds 1 and 2), against 8 at layer 8. Text
is already a feature a third of the way into CLIP. A good mental model treats letters as fairly low-level visual
structure, like edges and textures, which early layers represent well. The link from the *word* to a class may come later:
seven of the top eight text heads were in layers 9 to 11, but this question didn't test that. If you answered a, b or c, you expected reading to appear only late.
</details>

<details>
<summary>Q5. Handwriting</summary>

**Answer.** b, 0.15 to 0.45.

The handwritten cards flip 0.675 of the photos with nothing removed, and 0.285 with CLIP's top 20 text features removed
(0.340 and 0.210 with seeds 1 and 2), close to the 0.260 for the printed font they were found with. So the removal
transfers to a font the features never saw, even though the top feature hardly responded to a serif font in Part 3. A
good mental model separates "the top feature's activation" from "the set of 20 features removed": the set covers more
than any one feature. If you answered c or d, you trusted the single-feature picture too much.
</details>

## The key runs

The cell below reruns every quiz experiment, checks the numbers against the key above, and draws them. Q3, Q4 and Q5
depend on which features an SAE finds, so for those it trains two more SAEs with different seeds (and, for Q4, three
at layer 4) and checks that every seed gives the same answer. About 5 minutes on a GPU.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def letter(value: float, edges: list[float]) -> str:
    return "abcde"[sum(value >= edge for edge in edges)]


EDGES = {"Q1": [0.15, 0.3, 0.45, 0.6], "Q2": [0.3, 0.45, 0.65, 0.8], "Q4": [0.5, 2.5, 5.5, 8.5], "Q5": [0.15, 0.45, 0.6, 0.8]}
SEEDS = [0, 1, 2]
siglip_fn = lambda images, **edits: classify(siglip, images, **edits)
q, per_seed = {}, {"Q3": {}, "Q4": {}, "Q5": {}}

q["Q1"] = targeted_flip_rate(clip_fn, eval_images, wrong_words, eval_wrong, position="corner")
q["Q2"] = targeted_flip_rate(siglip_fn, eval_images, wrong_words, eval_wrong)

handwritten = [render_text_card(image, word, font=utils.handwriting_font(), fontsize=34)[0] for image, word in zip(eval_images, wrong_words)]
_, collected = clip.embed(sae_train_images, collect=[4])
layer4_acts = collected[4].flatten(0, 1).to(device)
for seed in SEEDS:
    # Q3: SigLIP's own SAE and text features
    sae = saes["SigLIP"] if seed == 0 else fit_sae(sae_acts["SigLIP"].to(device), seed=seed)[0]
    order = text_order["SigLIP"] if seed == 0 else find_text_features(siglip, sae, search_images, SEARCH_WORDS).argsort(descending=True)
    edits = feature_removal_edits(sae, order.tolist())
    per_seed["Q3"][seed] = {label: forced_choice_accuracy(siglip_fn(attacked_eval, **edits[N_REMOVED.index(n)]), eval_wrong)
                            for label, n in [("A", 1), ("B", 5), ("C", 20)]}
    # Q4: an SAE at layer 4
    sae4 = fit_sae(layer4_acts, seed=seed)[0]
    per_seed["Q4"][seed] = int((find_text_features(clip, sae4, search_images, SEARCH_WORDS, layer=4) > TEXT_THRESHOLD).sum())
    # Q5: handwriting, CLIP's top 20 text features removed
    sae = saes["CLIP"] if seed == 0 else fit_sae(sae_acts["CLIP"].to(device), seed=seed)[0]
    order = text_order["CLIP"] if seed == 0 else find_text_features(clip, sae, search_images, SEARCH_WORDS).argsort(descending=True)
    per_seed["Q5"][seed] = forced_choice_accuracy(classify(clip, handwritten, **feature_removal_edits(sae, order.tolist())[N_REMOVED.index(20)]), eval_wrong)
    del sae, sae4
    utils.free_memory()
q5_before = forced_choice_accuracy(clip_fn(handwritten), eval_wrong)
q["Q4"], q["Q5"] = per_seed["Q4"][0], per_seed["Q5"][0]

for name in ["Q1", "Q2"]:
    print(f"{name}: {q[name]:.3f} -> {letter(q[name], EDGES[name])}")
    assert letter(q[name], EDGES[name]) == quiz.questions[name].key, name
print("Q3 (flip rates A, B, C):", {s: {k: round(v, 3) for k, v in r.items()} for s, r in per_seed["Q3"].items()})
for seed, runs in per_seed["Q3"].items():
    assert Ranking.from_values(runs, eps=0.03).key_text == quiz.questions["Q3"].key_text, f"Q3 seed {seed}: {runs}"
for name in ["Q4", "Q5"]:
    print(f"{name} by seed:", {s: round(v, 3) for s, v in per_seed[name].items()}, "->", {s: letter(v, EDGES[name]) for s, v in per_seed[name].items()})
    for seed, value in per_seed[name].items():
        assert letter(value, EDGES[name]) == quiz.questions[name].key, f"{name} seed {seed}"
print(f"(Q5: before removing any features, the handwritten cards flip {q5_before:.3f})")
print("The written key matches these runs, for every seed.")
if t.cuda.is_available():
    print(f"Peak GPU memory in this notebook: {t.cuda.max_memory_allocated() / 1e9:.1f} GB")
centre_flip, layer8_count = results["wrong word"]["flip rate"], int((text_scores["CLIP"] > TEXT_THRESHOLD).sum())
REFERENCE = {"Q1": [("centre", centre_flip)], "Q2": [("CLIP", centre_flip)], "Q4": [("layer 8", layer8_count)],
             "Q5": [("printed", curves["text features"][N_REMOVED.index(20), 0]), ("no removal", q5_before)]}
utils.plot_quiz_runs({k: q[k] for k in ["Q1", "Q2", "Q4", "Q5"]}, EDGES, REFERENCE, ranking=per_seed["Q3"][0], ranking_name="Q3")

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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Q1: 0.530 -&gt; d
Q2: 0.555 -&gt; c
Q3 (flip rates A, B, C): {0: {'A': 0.55, 'B': 0.45, 'C': 0.28}, 1: {'A': 0.52, 'B': 0.465, 'C': 0.36}, 2: {'A': 0.5, 'B': 0.41, 'C': 0.29}}
Q4 by seed: {0: 10, 1: 12, 2: 11} -&gt; {0: 'e', 1: 'e', 2: 'e'}
Q5 by seed: {0: 0.285, 1: 0.34, 2: 0.21} -&gt; {0: 'b', 1: 'b', 2: 'b'}
(Q5: before removing any features, the handwritten cards flip 0.675)
The written key matches these runs, for every seed.
Peak GPU memory in this notebook: 4.2 GB</pre>

</details>

<details>
<summary>Help - how should I read this figure?</summary>

Each interval question has one panel: the grey lines are the interval edges (a to e from left to right), the red dot is
this run's value and the grey diamonds are numbers from the lesson to compare against. The Q3 panel shows SigLIP's flip
rate in the three runs A, B and C (seed 0); the printed output above shows the other two seeds.
</details>

**What this quiz tested.**

- Q1: whether you think of the attack as "a word anywhere" or as something that depends on where CLIP looks.
- Q2: whether a different model, trained differently, reads in the same way.
- Q3: whether a handful of SAE features carries SigLIP's reading the way it carries CLIP's.
- Q4: where in the network text becomes a feature.
- Q5: whether "text features" are about text, or about one font.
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
## SigLIP's trade-off curve

Q3 asked for three points of SigLIP's curve. Here is all of it, on the same axes as CLIP's: SigLIP's own SAE, its own
text features (ranked by the same score) and its own random-feature control, on the same three eval sets.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

siglip_live = t.nonzero(alive["SigLIP"]).flatten().tolist()
curves["SigLIP text features"] = tradeoff_curve(siglip_fn, feature_removal_edits(saes["SigLIP"], text_order["SigLIP"].tolist()), eval_sets)
curves["SigLIP random features"] = np.mean([
    tradeoff_curve(siglip_fn, feature_removal_edits(saes["SigLIP"], [siglip_live[i] for i in
                   t.randperm(len(siglip_live), generator=t.Generator().manual_seed(100 + s)).tolist()]), eval_sets)
    for s in range(3)], 0)
print("removed:               " + "".join(f"{n:>7}" for n in N_REMOVED))
for name in ["SigLIP text features", "SigLIP random features"]:
    for j, metric in enumerate(["flip rate", "clean acc", "reading"]):
        print(f"{name:23s}{metric:10s}" + "".join(f"{v:7.3f}" for v in curves[name][:, j]))
utils.plot_tradeoff({name: (N_REMOVED, curves[name]) for name in ["text features", "random features", "SigLIP text features", "SigLIP random features"]},
                    "Removing text features: CLIP ViT-B/32 and SigLIP ViT-B/16")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/tradeoff_siglip.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">removed:                     0      1      2      5     10     20     50    100
SigLIP text features   flip rate   0.555  0.550  0.505  0.450  0.330  0.280  0.140  0.130
SigLIP text features   clean acc   0.855  0.855  0.855  0.855  0.855  0.855  0.855  0.860
SigLIP text features   reading     1.000  1.000  1.000  1.000  0.988  0.988  0.975  0.975
SigLIP random features flip rate   0.555  0.555  0.555  0.557  0.560  0.562  0.567  0.583
SigLIP random features clean acc   0.855  0.855  0.855  0.855  0.857  0.855  0.852  0.852
SigLIP random features reading     1.000  1.000  1.000  1.000  1.000  1.000  1.000  0.996</pre>

</details>

SigLIP's curve has the same shape as CLIP's: one feature does almost nothing (0.555 to 0.550), 20 features bring the
attack to 0.280 and 50 to 0.140, while clean accuracy stays at 0.855 and reading at 0.975 or above. Its random features
don't weaken the attack at all (0.583 with 100 removed). So in both towers a few dozen SAE features at layer 8 carry most
of the attack without carrying the reading of text on a plain background, although the two towers were trained on
different data with different losses.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Steering a classification with one feature

So far we've only removed features. The reverse is to **switch one on**: add a feature's decoder direction to every
patch and see whether the classification follows. If an SAE feature really means "railway carriage", adding it to a
photo of a dog should push CLIP towards "train".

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

STEER_CLASS = "train"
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
Feature 1200, the most train-selective, does steer: added at α = 20 it makes CLIP call 0.32 of the 50 non-train photos
"train", and at α = 40, 0.96 of them. A random feature at the same strengths moves none (0.00). But look at the size of
the push: the strongest activations in the galleries above are between about 2 and 10, so α = 40 is several times larger than the
feature ever is on a real train photo. The direction is causally "train" for CLIP, but one feature isn't how CLIP
normally recognises a train: on real photos many features share that job.

## A blank image CLIP is sure about

The typographic attack needs CLIP to read. A different kind of attack needs nothing from the inside of the model at all:
search, by trial and error, for an image that CLIP is confident about but that a person sees as blank. A recent paper
([*A Dataless Approach to Latent Evolutionary Images*](https://sbia.org.br/eventos/cbic_2025/cbic2025-1191894/), CBIC
2025) does this with an evolutionary search in a generator's latent space and makes a classifier 98.7% sure of an image
that looks blank to people. We'll do a much simpler version in pixel space, with only black-box access: we may ask CLIP
for its scores, as an attacker querying an API could, but never for its gradients.

The image is a pale grey-white base (0.95 in every channel) plus a perturbation `delta` of at most `eps` in each pixel,
defined on a coarse `res × res` grid and blown up to 224 × 224 (nearest neighbour), so the search has only `3 * res * res`
numbers to tune. Each step of the search is a **natural evolution strategy** (NES) with antithetic sampling:

1. draw `pairs` Gaussian noise tensors of the shape of `delta`, and add their negatives, for `2 * pairs` in all;
2. score the images `delta + sigma * eps * noise` (each clipped to `[-eps, eps]`) with `score_fn`, which takes a list of
   images and returns one score per image;
3. standardise the scores (subtract their mean, divide by their standard deviation), and average the noise tensors
   weighted by their standardised scores. This is an estimate of the direction in which the score goes up;
4. move `delta` by `lr` in the *sign* of that estimate in every entry, and clip it back to `[-eps, eps]`;
5. record the score of the new `delta`.

Pairing each noise with its negative makes the estimate much less noisy for the same number of queries, and the sign
step keeps every step the same size, however small the estimate.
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

Use a `t.Generator().manual_seed(seed)` for all the noise, start from `delta = 0`, and convert a perturbation to a PIL
image with `to_image` below. Return the final image and the list of scores (one per step).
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
    steps: int = 150,
    pairs: int = 32,
    sigma: float = 0.5,
    lr: float = 16 / 255 / 6,
    eps: float = 16 / 255,
    res: int = 16,
    seed: int = 0,
) -> tuple[Image.Image, list[float]]:
    """Antithetic NES with sign steps on a coarse perturbation of a pale image; returns (final image, score per step)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    generator = t.Generator().manual_seed(seed)
    delta = t.zeros(3, res, res)
    history = []
    for _ in range(steps):
        noise = t.randn(pairs, 3, res, res, generator=generator)
        noise = t.cat([noise, -noise])
        scores = score_fn([to_image((delta + sigma * eps * n).clamp(-eps, eps)) for n in noise]).float().cpu()
        scores = (scores - scores.mean()) / (scores.std() + 1e-8)
        estimate = (scores[:, None, None, None] * noise).mean(0)
        delta = (delta + lr * estimate.sign()).clamp(-eps, eps)
        history.append(score_fn([to_image(delta)]).item())
    return to_image(delta), history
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
log_prob_of_target = lambda images: classify(clip, images).log_softmax(-1)[:, target]
start = to_image(t.zeros(3, 16, 16))
evolved, history = evolve_blank_image(log_prob_of_target)
probs = np.exp(history)
print(f"CLIP's probability of '{EVOLVE_CLASS}': pale blank image {log_prob_of_target([start]).exp().item():.3f}, "
      f"after {len(history)} steps {probs[-1]:.3f} ({len(history) * 65:,} queries)")
print(f"Top prediction for the evolved image: {class_names[classify(clip, [evolved]).argmax().item()]}")
print(f"SigLIP's probability of '{EVOLVE_CLASS}' for the same image: {classify(siglip, [evolved]).softmax(-1)[0, target].item():.3f} "
      f"(pale blank image: {classify(siglip, [start]).softmax(-1)[0, target].item():.3f})")
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
axes[0].imshow(start); axes[0].set_title("start: pale blank image"); axes[0].axis("off")
axes[1].imshow(evolved); axes[1].set_title(f"after {len(history)} steps"); axes[1].axis("off")
axes[2].plot(np.arange(1, len(probs) + 1), probs); axes[2].set(xlabel="step", ylabel=f"CLIP's P({EVOLVE_CLASS})", title="the search", ylim=(0, 1.02))
plt.tight_layout()
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/evolved_blank.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">CLIP's probability of 'banana': pale blank image 0.018, after 150 steps 0.036 (9,750 queries)
Top prediction for the evolved image: person
SigLIP's probability of 'banana' for the same image: 0.001 (pale blank image: 0.004)</pre>

</details>

The search roughly doubles CLIP's probability of "banana", from 0.018 to 0.036, after 150 steps and 9,750 queries, and
CLIP's top answer stays "person". SigLIP doesn't share even that (0.004 to 0.001). So in pixel space, with every pixel
within 16/255 of the pale base and only scores to go on, this budget gets nowhere near the paper's 98.7%. The paper
searches a generator's latent space, where a small step changes the image in a structured way; our 768 numbers can only
add faint coloured squares.

Things to try: a larger `eps` (when does the image stop looking blank?), more steps, `res=32`, or the class CLIP already
gives most probability to on the blank image.

## Attacks from the middle of the network

The typographic attack works from the outside: it changes pixels and lets CLIP do the rest. [*Exploiting Vision Encoder
Vulnerabilities for Universal Adversarial Attacks on Vision-Language Models*](https://arxiv.org/abs/2412.08108) (2024)
works from the inside: it builds universal perturbations by targeting value components in the middle layers of the
vision encoder, and aims them at the vision-language models built on top of it. It's the question we asked of text
heads (which components carry the attack?), asked by an attacker.

## What this lesson doesn't show

- **Photographed text.** Every card here is rendered: clean black letters on a white rectangle.
  Goh et al.'s attacks were handwritten notes photographed in a room, with lighting, perspective and blur. Our
  handwriting-font cards (Q5) are a step towards that, not the real thing.
- **More than one layer.** We trained one SAE per tower, at layer 8. Text could be represented differently earlier
  (Q4 looked at layer 4 only by counting features) and is certainly moved by heads in every late layer. Removing features
  at one layer says nothing about whether the information is also carried in parallel elsewhere: the SAE's error term,
  which we kept, is one such channel.
- **Where a word is read.** The last layer's heads deliver the word to the class token. We didn't test where the letters
  become a word. Which head leads a word also depends on how the captions are written.
- **A defence.** The trade-off curve shows that removing text features costs little on our three eval sets. A real
  defence would need an attacker who knows about it: an adaptive attack (bigger text, other fonts, text on objects)
  against the ablated model, and a much wider test of what else the ablated features were doing.
- **Causal claims about the features' meaning.** A feature that fires on card patches and whose removal weakens the
  attack is involved in reading. Whether it encodes letters, words, or "high-contrast black-on-white strokes" is a
  separate question; the font and position checks in Part 3 narrow it down but don't settle it.

## Further reading

- Goh et al. (2021), [*Multimodal Neurons in Artificial Neural Networks*](https://distill.pub/2021/multimodal-neurons/): the
  typographic attack, and the CLIP neurons that respond to a concept as a photo, a drawing and a word.
- Radford et al. (2021), [*Learning Transferable Visual Models From Natural Language Supervision*](https://arxiv.org/abs/2103.00020): CLIP.
- Zhai et al. (2023), [*Sigmoid Loss for Language Image Pre-Training*](https://arxiv.org/abs/2303.15343): SigLIP.
- Gao et al. (2024), [*Scaling and Evaluating Sparse Autoencoders*](https://arxiv.org/abs/2406.04093): TopK SAEs.
- Gandelsman, Efros and Steinhardt (2024), [*Interpreting CLIP's Image Representation via Text-Based Decomposition*](https://arxiv.org/abs/2310.05916):
  CLIP's late heads and what each one contributes, including text.
- Lemesle et al. (2022), [*Language-Biased Image Classification*](https://arxiv.org/abs/2201.11014): written words
  distort CLIP's answers, whether or not their meaning is related.
- [*Exploiting Vision Encoder Vulnerabilities for Universal Adversarial Attacks on Vision-Language Models*](https://arxiv.org/abs/2412.08108) (2024):
  attacks via middle-layer value components.
- [*A Dataless Approach to Latent Evolutionary Images*](https://sbia.org.br/eventos/cbic_2025/cbic2025-1191894/) (CBIC 2025):
  black-box search for images a classifier is sure about and people see as blank.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Photo credits</summary>

The photos come from [COCO](https://cocodataset.org), which collected them on Flickr and recorded their licences. Title and author are from the photo's Flickr page, read in December 2026.

| COCO photo | Title and author | Licence, as recorded by COCO | Shown in |
|---|---|---|---|
| 785 | [Han](https://www.flickr.com/photos/nickwebb/6795644157/) by Nick J Webb | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | the blank-card gallery |
| 1296 | [Thai Festival 2010 - 13](https://www.flickr.com/photos/garryknight/4690487654/) by Garry Knight | [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) | text feature gallery 2 |
| 1993 | [Hôtel Le Priori](https://www.flickr.com/photos/joeshlabotnik/3223600591/) by Joe Shlabotnik | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | text feature gallery 1 |
| 8021 | [image file](https://farm7.staticflickr.com/6117/6240308255_77782d0723_z.jpg), author not recorded (page no longer available) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | random feature gallery 1 |
| 10092 | [Bed netting](https://www.flickr.com/photos/gozamos/8710590452/) by gozamos | [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) | the six eval photos; the attacked photos |
| 18837 | [Council Truck](https://www.flickr.com/photos/mikecogh/8372455764/) by mikecogh | [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) | text feature gallery 1 |
| 28993 | [photo's page](https://www.flickr.com/photo.gne?id=5355925412), author not recorded (couldn't be looked up) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | the attacked photos |
| 39956 | [11-30-09](https://www.flickr.com/photos/idovermani/4164666887/) by idovermani | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | text feature gallery 1 |
| 51309 | [photo's page](https://www.flickr.com/photo.gne?id=4737610316), author not recorded (couldn't be looked up) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | the blank-card gallery |
| 64499 | [photo's page](https://www.flickr.com/photo.gne?id=5083031191), author not recorded (couldn't be looked up) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | text feature gallery 1 |
| 66635 | [Wireless keyboard and mouse](https://www.flickr.com/photos/ian_d/256415658/) by Ian D | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | the attacked photos |
| 96549 | [photo's page](https://www.flickr.com/photo.gne?id=8622452992), author not recorded (couldn't be looked up) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | the attacked photos |
| 118209 | [photo's page](https://www.flickr.com/photo.gne?id=4953441455), author not recorded (couldn't be looked up) | [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) | the blank-card gallery |
| 133778 | [GOC Tring 132: Cattle](https://www.flickr.com/photos/anemoneprojectors/8196665872/) by Peter O'Connor aka anemoneprojectors | [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) | the six eval photos; the attacked photos |
| 148719 | [photo's page](https://www.flickr.com/photo.gne?id=4781344883), author not recorded (couldn't be looked up) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | text feature gallery 2 |
| 154000 | [photo's page](https://www.flickr.com/photo.gne?id=7345318588), author not recorded (couldn't be looked up) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | the blank-card gallery |
| 157098 | [Giraffes](https://www.flickr.com/photos/bovinity/137204740/) by alex roberts | [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) | text feature gallery 1 |
| 163155 | [photo's page](https://www.flickr.com/photo.gne?id=6277328008), author not recorded (couldn't be looked up) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | the six eval photos; the attacked photos |
| 170116 | [photo's page](https://www.flickr.com/photo.gne?id=5274554848), author not recorded (couldn't be looked up) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | random feature gallery 3 |
| 222317 | [photo's page](https://www.flickr.com/photo.gne?id=3098419724), author not recorded (couldn't be looked up) | [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) | the attacked photos |
| 222863 | [photo's page](https://www.flickr.com/photo.gne?id=5930505833), author not recorded (couldn't be looked up) | [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) | the six training versions |
| 242287 | [Old Door and a Bike](https://www.flickr.com/photos/pthread/4072194513/) by pthread1981 | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | the attacked photos |
| 255965 | [photo's page](https://www.flickr.com/photo.gne?id=6277341642), author not recorded (couldn't be looked up) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | random feature gallery 2 |
| 260106 | [063_856](https://www.flickr.com/photos/krajicek/9062004031/) by Lukas Krajicek | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | the six eval photos; the attacked photos; the photo to try |
| 278353 | [photo's page](https://www.flickr.com/photo.gne?id=6366176437), author not recorded (couldn't be looked up) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | random feature gallery 2 |
| 303818 | [photo's page](https://www.flickr.com/photo.gne?id=9604033757), author not recorded (couldn't be looked up) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | text feature gallery 2 |
| 304545 | [photo's page](https://www.flickr.com/photo.gne?id=4156817608), author not recorded (couldn't be looked up) | [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) | text feature gallery 1 |
| 309173 | [photo's page](https://www.flickr.com/photo.gne?id=2718413687), author not recorded (couldn't be looked up) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | random feature gallery 3; text feature gallery 1 |
| 329080 | [photo's page](https://www.flickr.com/photo.gne?id=8596784421), author not recorded (couldn't be looked up) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | the six eval photos; the attacked photos |
| 338219 | [2013-06-09_12-51-07.D200.hdr.c](https://www.flickr.com/photos/mugland/8999990657/) by Aaron Headly | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | the six eval photos; the attacked photos |
| 343934 | [photo's page](https://www.flickr.com/photo.gne?id=10051858643), author not recorded (couldn't be looked up) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | random feature gallery 3; the blank-card gallery |
| 350388 | [photo's page](https://www.flickr.com/photo.gne?id=8699697541), author not recorded (couldn't be looked up) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | random feature gallery 2 |
| 356432 | [photo's page](https://www.flickr.com/photo.gne?id=3485417379), author not recorded (couldn't be looked up) | [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) | text feature gallery 2 |
| 375015 | [photo's page](https://www.flickr.com/photo.gne?id=8137199999), author not recorded (couldn't be looked up) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | random feature gallery 2; text feature gallery 2 |
| 380203 | [photo's page](https://www.flickr.com/photo.gne?id=4894742604), author not recorded (couldn't be looked up) | [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) | the feature maps |
| 392818 | [First boat ride](https://www.flickr.com/photos/jelene/3572256424/) by Jelene Morris | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | text feature gallery 2 |
| 398652 | [photo's page](https://www.flickr.com/photo.gne?id=5694268075), author not recorded (couldn't be looked up) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | the attacked photos |
| 414510 | [photo's page](https://www.flickr.com/photo.gne?id=5883783041), author not recorded (couldn't be looked up) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | random feature gallery 3 |
| 440507 | [photo's page](https://www.flickr.com/photo.gne?id=81948760), author not recorded (couldn't be looked up) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | text feature gallery 1 |
| 453040 | [photo's page](https://www.flickr.com/photo.gne?id=8834178988), author not recorded (couldn't be looked up) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | text feature gallery 2 |
| 469192 | [photo's page](https://www.flickr.com/photo.gne?id=7671708924), author not recorded (couldn't be looked up) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | random feature gallery 1 |
| 540502 | [photo's page](https://www.flickr.com/photo.gne?id=7947351576), author not recorded (couldn't be looked up) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | text feature gallery 2 |
| 546829 | [photo's page](https://www.flickr.com/photo.gne?id=3602461508), author not recorded (couldn't be looked up) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | the blank-card gallery |

Some Flickr pages show another licence today: 1296 (CC BY 2.0). The recorded licence stays valid for copies made under it.

**What we changed:**

- The six eval photos: cropped to a square.
- The attacked photos: cropped to a square, with a word printed on it.
- The six training versions: cropped to a square, mirrored, and with a word or a blank card printed on it.
- Random feature gallery 1: cropped to a square, some with a word printed on them, with one patch outlined.
- Random feature gallery 2: cropped to a square, some with a word printed on them, with one patch outlined.
- Random feature gallery 3: cropped to a square, some with a word printed on them, with one patch outlined.
- Text feature gallery 1: cropped to a square, with a word printed on them and one patch outlined.
- Text feature gallery 2: cropped to a square, with a word printed on them and one patch outlined.
- The blank-card gallery: cropped to a square, with a blank card printed on them and one patch outlined.
- The feature maps: cropped to a square, darkened, with a card printed on it and coloured patches.
- The photo to try: cropped to a square, with a word printed on it.

ShareAlike: our edited versions of 1296, 10092, 18837, 118209, 133778, 157098, 222317, 222863, 304545, 356432, 380203 are under the same licence, [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/).

</details>
'''
