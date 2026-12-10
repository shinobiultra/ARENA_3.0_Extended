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
