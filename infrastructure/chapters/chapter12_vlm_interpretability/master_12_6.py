# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "Pair an Image with Its Name", "icon": "1-circle-fill", "subtitle": "(20%)"},
    {"title": "Three Sparse Questions, Three Targets", "icon": "2-circle-fill", "subtitle": "(25%)"},
    {"title": "Which Features Really Cross Modalities?", "icon": "3-circle-fill", "subtitle": "(35%)"},
    {"title": "From a Shared Feature to an Answer", "icon": "4-circle-fill", "subtitle": "(20%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": ""},
    {"title": "Bonus", "icon": "star", "subtitle": ""},
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [12.6] Multimodal SAEs, Transcoders and Crosscoders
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
A dog stands in the road. You point to the patch over its nose, then to the word "dog" in a sentence.
Would the same feature light up for both? Or might the model use one feature for the picture and another for the word?
What if you train the feature detector on pictures alone?

We'll study LLaVA-OneVision-0.5B. Its transformer processes image and text tokens in the same layers,
so we can try reading both with a single sparse dictionary.

**In this section you will:**

- Locate an object in a photo and its name in a sentence.
- Train a sparse autoencoder (SAE) and a transcoder on image and text activations.
- Test whether the same features respond to the same concepts across modalities.
- Fit a crosscoder to paired image patches from the vision tower and the language model.
- Remove features at the object's tokens and measure how the model's score for its name changes.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [1.3.3] Interpretability with SAEs, [6.1] SAE Variants, [12.3] Build a Mini VLM on SigLIP and GPT-2, [12.4] Visual Token Flow in Real VLMs.

[6.4] Transcoders and Attribution Graphs and [6.5] Crosscoders and Model Diffing go further into the second and third kind of sparse model; Part 2 and Part 3 teach what you need here.

**Setup:** allow about 10 minutes on one GPU. The counter at the end of the notebook measured a peak
of 14.2 GB for tensors allocated by PyTorch. The GPU monitor recorded about 21.5 GiB for the process
on a repeat run. That includes memory PyTorch keeps in its cache and other GPU overhead, so plan for
a 24 GiB card if you want to run the whole notebook.

The lesson downloads LLaVA-OneVision-0.5B
(about 1.7 GB) and 500 COCO photos and their object masks (about 100 MB).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Pair an Image with Its Name

To ask whether a feature "crosses modalities" you need two kinds of positions with the same meaning: image tokens that sit on a
dog, and the token of the word "dog". You'll find the first with COCO's object masks, find the second in sentences you write, and
build a control that pairs each image concept with the wrong word. Then you'll run LLaVA-OneVision-0.5B on both and look at how
different the two kinds of residual stream are.

> ##### Learning Objectives
>
> - Map an object's mask to the image tokens that sit on it, and the background tokens that sit on nothing
> - Find the token that carries a word inside a sentence, as the tokenizer splits it
> - Build deranged pairings that keep every marginal count and break every correspondence
> - Compare the residual streams of image tokens and word tokens

### 2️⃣ Three Sparse Questions, Three Targets

An SAE rebuilds a stream from a sparse code, a transcoder predicts a layer's MLP output from its input, and a crosscoder rebuilds
two streams at once. They differ in one place, the target. You'll write the top-k encoder and one training loop that fits both an
SAE and a transcoder, train them on image and word tokens together, and ask which features fire on both kinds of position.

> ##### Learning Objectives
>
> - Implement a top-k encoder and a training loop that takes the target as an argument
> - Compare the explained variance of an SAE and a transcoder on image tokens and on word tokens
> - Measure how many features fire on both modalities, and understand why that is not yet "cross-modal"

### 3️⃣ Which Features Really Cross Modalities?

A feature that fires on image tokens and on word tokens may do so for unrelated reasons. A cross-modal feature fires on the dog
and on the word "dog". You'll score every feature against every concept on each side, keep the weaker side, and count the features
that pass, against deranged pairings and against an SAE trained on images alone. Then you'll gather the answer into one figure,
and train a crosscoder between the vision tower's output and the language model's image tokens.

> ##### Learning Objectives
>
> - Implement a concept score for features and combine two modalities with a minimum
> - Count cross-modal features at four depths, with deranged pairings and a single-modality SAE as controls
> - Implement a crosscoder and read shared and exclusive features from its decoder norms
> - Compare real pairs against shuffled pairs in a crosscoder

### 4️⃣ From a Shared Feature to an Answer

Finding a feature is not the same as the model using it. You'll score each feature by how much it pushes the answer (activation
times gradient), take away the features that matter at the object's image tokens with everything the SAE doesn't explain left in
place, and compare the change in the answer with controls.

> ##### Learning Objectives
>
> - Implement feature attribution as activation times gradient through the decoder
> - Implement an ablation that removes chosen features and keeps the SAE's error term
> - Compare ablating object features against random features and against background features
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### 🎯 Held-out Quiz

You'll predict what happens with a wider top-k, an earlier layer and a different set of training photos.
You'll also rank three sparse models and predict how often a crosscoder feature writes mostly to one side.

### ☆ Bonus

A crosscoder between base and instruct models, the same measurements on the mini VLM from 12.3, what this lesson doesn't show, and
further reading.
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
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn.functional as F
from jaxtyping import Bool, Float, Int
from PIL import Image
from torch import Tensor
from tqdm.auto import tqdm

device = t.device("cuda" if t.cuda.is_available() else "cpu")

# Make sure exercises are in the path
chapter = "chapter12_vlm_interpretability"
section = "part6_multimodal_sparse_features"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
for folder in [exercises_dir, root_dir / "infrastructure" / "extension" / "learner"]:
    if str(folder) not in sys.path:
        sys.path.append(str(folder))

import part6_multimodal_sparse_features.tests as tests
import part6_multimodal_sparse_features.utils as utils
import photo_credits

MAIN = __name__ == "__main__"

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Pair an Image with Its Name
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The photos

We use COCO val2017 photos, the same subset as [12.2], [12.4] and [12.5]: each has one dominant object covering at least 10% of
the photo, and no other object covers more than 5%. We take 500 of them, square-cropped to 384 × 384 (LLaVA-OneVision's
SigLIP vision tower sees images at that size). COCO gives every object a mask, so for each photo we know which parts of the
picture are a dog, which are a bench, and which are nothing in particular. The images download from COCO's server, about 40
MB.

Every number in this lesson uses all the photos. A few photographers don't allow edited versions of their photos (NoDerivs
licences), and cropping or drawing on a photo is an edit, so the figures replace those photos by ones that anyone may edit and
reuse (`photo_credits.replace_no_derivatives`). All photographers are credited at the end of the lesson.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

photos = utils.load_coco_photos(n=500, size=utils.LLAVA["size"], seed=0)
class_names = utils.coco_class_names()
print(f"{len(photos)} photos; the first five main objects: {[p.main for p in photos[:5]]}")
photo_ids = [p.image_id for p in photos]
shown = photo_credits.replace_no_derivatives(range(len(photos)), photo_ids, 6)
utils.show_photos([photos[i] for i in shown])
print(photo_credits.pointer(photo_ids[i] for i in shown))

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
*Photos: COCO 785, 872, 1818, 1993, 2006, 7991 (credits at the end of the lesson)*
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Image tokens that sit on an object

LLaVA-OneVision-0.5B turns each photo into a $27 \times 27$ grid of 729 image tokens (it then adds a second, cropped view,
which we ignore). Each image token stands for a $14 \times 14$-pixel cell of the 384-pixel photo, and the language model
treats the 729 tokens like words in a very long sentence.

`utils.photo_cover` turns the masks into a tensor `cover` of shape `(photo, class, 729)`: how much of each token's cell an
object of each class covers, from 0 to 1. We'll say a token is *inside* a concept when an object of that class covers at least
half of its cell. A token is *background* when no object of any class touches its cell at all: that's the control that tells
us what a feature does where there is nothing to name.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

cover = utils.photo_cover(photos, class_names)
print(f"cover: {tuple(cover.shape)}; the most-covered cell of photo 0 is {cover[0].max():.2f} covered, by {class_names[int(cover[0].max(-1).values.argmax())]!r}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `patch_masks`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Implement `patch_masks(cover, concept, min_cover)`. It takes `cover` of shape `(photo, class, token)` and the index of a
concept, and returns two boolean tensors of shape `(photo, token)`:

- `inside`: the tokens where an object of that class covers at least `min_cover` of the cell;
- `background`: the tokens that no object of any class covers at all, with a cut-off of 0.01 (COCO's polygons are rasterised, so
  an exact zero is too strict).

Be careful with the background: a token that sits on a bench is not background for "dog", but it is not a place where a dog
is, either. It must stay out of both sets of the concept you'd compare it against only if you're asking "what does the feature do where
there is nothing to name?"
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def patch_masks(
    cover: Float[Tensor, "photo class token"], concept: int, min_cover: float = 0.5
) -> tuple[Bool[Tensor, "photo token"], Bool[Tensor, "photo token"]]:
    """(tokens inside the concept's objects, tokens that no object touches)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    inside = cover[:, concept] >= min_cover
    background = cover.max(dim=1).values < 0.01
    return inside, background
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_patch_masks(patch_masks)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`cover[:, concept]` is the `(photo, token)` array for one class. For the background you need the largest coverage over *all*
classes, `cover.max(dim=1).values`.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

dog = class_names.index("dog")
inside, background = patch_masks(cover, dog)
print(f"'dog': {int(inside.sum())} image tokens inside, in {int(inside.any(1).sum())} photos; {int(background.sum())} background tokens overall")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">'dog': 4961 image tokens inside, in 22 photos; 191793 background tokens overall</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Word tokens

The other side is text. We write 20 short sentences with a blank for an object word, and fill the blank with each of the 56 COCO
class names that are a single word the tokenizer doesn't split ("dog", "umbrella", "keyboard", but not "traffic light").
Sentence by sentence, the word sits in a different place with different words around it.

We use 14 templates to train the sparse models and hold out six. In Part 2 we'll compare reconstruction on
both groups. In Part 3 we'll test each concept on its name in the six held-out templates. The names themselves
also appear in the training sentences.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

TEMPLATES = [
    "A photo of a {}.", "There is a {} in the picture.", "I saw a {} yesterday.", "The {} was next to the wall.",
    "Look at that {}!", "This image shows a {}.", "A close-up of a {}.", "Someone pointed at the {}.",
    "Her favourite thing was the {}.", "We talked about the {} all day.", "A picture of a {} outdoors.",
    "Is there a {} here?", "He bought a {} last week.", "Nobody expected the {} to be there.",
    "Behind the house stood a {}.", "My sister drew a {} on the board.", "What a strange {} that was!",
    "They found the {} in the garden.", "Can you see the {} on the left?", "Everyone stopped to look at the {}.",
]
N_TRAIN_TEMPLATES = 14  # the last 6 are held out

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `word_position`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

We need the index of the token that carries the word, so that we read the residual stream there. Implement
`word_position(tokenizer, template, word)`, which returns the index of the word's first token in the tokenised
sentence `template.format(word)`, counting from 0.

Tokenisers like this one attach a space to the front of the word that follows it, so `" dog"` is one token. Think about
which part of the template comes before the word, and how many tokens it makes. (Check yourself: Qwen's tokeniser turns
`"A photo of a dog."` into `A`, ` photo`, ` of`, ` a`, ` dog`, `.`, so the position is 4.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def word_position(tokenizer, template: str, word: str) -> int:
    """Index of the first token of `word` in the tokens of `template.format(word)`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    prefix = template.split("{}")[0].rstrip()
    return len(tokenizer.encode(prefix, add_special_tokens=False))
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_word_position(word_position)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Everything before the blank is the prefix, `template.split("{}")[0]`. Its trailing space belongs to the word's token, not to
the prefix, so strip it before you count: the prefix `"A photo of a "` tokenises differently from `"A photo of a"`, because
a lone trailing space becomes a token of its own.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

tokenizer = utils.load_tokenizer()
WORDS = [c for c in class_names if " " not in c and len(tokenizer.encode(" " + c, add_special_tokens=False)) == 1]
sentences = [tp.format(w) for w in WORDS for tp in TEMPLATES]
sentence_word = [w for w in WORDS for _ in TEMPLATES]
sentence_template = [j for _ in WORDS for j in range(len(TEMPLATES))]
positions = [word_position(tokenizer, tp, w) for w in WORDS for tp in TEMPLATES]
for s, w, p in zip(sentences, sentence_word, positions):
    assert tokenizer.encode(s, add_special_tokens=False)[p] == tokenizer.encode(" " + w, add_special_tokens=False)[0], (s, p)
print(f"{len(WORDS)} words x {len(TEMPLATES)} templates = {len(sentences)} sentences; e.g. {sentences[41]!r}, word at token {positions[41]}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">56 words x 20 templates = 1120 sentences; e.g. 'There is a car in the picture.', word at token 3</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Deranged pairs

A control for "this feature links the image concept to the word" has to keep everything else about the comparison and break
only the link. Pair every concept's image tokens with the word for a *different* concept: dog images with the word "cat", cat
images with the word "bus", and so on. Every count (how many image tokens, how many sentences) stays the same. The only thing
that changes is that the pairing is wrong. A permutation with no fixed point does exactly that.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `derange`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `derange(n, seed)`: a permutation of `0..n-1` in which no index maps to itself, the same for the same seed. (Shuffle
and retry until it has no fixed point, or rotate a shuffled order by one.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def derange(n: int, seed: int = 0) -> Int[Tensor, " n"]:
    """A random permutation of 0..n-1 with no fixed point."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    order = t.randperm(n, generator=t.Generator().manual_seed(seed))
    perm = t.empty(n, dtype=t.long)
    perm[order] = order.roll(1)  # every element maps to the one before it in a random cycle
    return perm
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_derange(derange)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Take a random order of the indices and send each index to the next one in that order, going round at the end: one long cycle has
no fixed point as long as `n` is at least 2. `perm[order] = order.roll(1)` does it in one line.
</details>

## Run the model on both

`utils.VLM` loads LLaVA-OneVision-0.5B at a pinned revision (1.7 GB, bfloat16): a SigLIP vision tower, a projector and a 24-layer
Qwen2 language model with a 896-dimensional residual stream. We run every photo with the question "Describe the image." and keep
the residual stream at the 729 image tokens after layers 10, 14, 18 and 22, plus the input and output of layer 14's MLP (for the
transcoder in Part 2) and the vision tower's output (for the crosscoder in Part 3). We run the sentences without any image, and
keep every token except the first (the first token of any sequence is a sink with a far larger norm than anything else).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

LAYERS = [10, 14, 18, 22]
LAYER = 14  # the layer we study first
t.manual_seed(0)
start = time.time()
vlm = utils.VLM(device)
img_data = utils.collect_images(vlm, photos, LAYERS, mlp_layer=LAYER)
txt_data = utils.collect_text(vlm, sentences, LAYERS, mlp_layer=LAYER)
print(f"image tokens: {tuple(img_data['resid'][LAYER].shape)} (photo, token, d_model); word-sentence tokens: {tuple(txt_data['resid'][LAYER].shape)} (token, d_model)")
print(f"collected in {time.time() - start:.0f} s")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">image tokens: (500, 729, 896) (photo, token, d_model); word-sentence tokens: (6888, 896) (token, d_model)
collected in 31 s</pre>

</details>

**Make a prediction first:** the same 896 numbers describe an image token and a word token at layer 14. How will the typical
length of the two residual streams compare, and how will it change with depth? And how close will the *average* image token be to
the average word token, in cosine similarity?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

rows = []
for layer in LAYERS:
    image = img_data["resid"][layer].reshape(-1, vlm.d_model).float()
    word = txt_data["resid"][layer].float()
    rows.append((layer, image.norm(dim=-1).median().item(), word.norm(dim=-1).median().item(),
                 F.cosine_similarity(image.mean(0), word.mean(0), dim=0).item()))
print("layer   median norm (image)   median norm (word)   cosine of the two means")
for layer, a, b, c in rows:
    print(f"{layer:>5}   {a:>19.1f}   {b:>18.1f}   {c:>23.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">layer   median norm (image)   median norm (word)   cosine of the two means
   10                  24.4                 16.9                     0.586
   14                  26.9                 22.4                     0.681
   18                  41.7                 39.2                     0.864
   22                  74.4                 81.0                     0.931</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

Each row is a layer of the language model. The two norms are the median length of the residual vector at an image token and at a
word token; they start apart (24.4 against 16.9 at layer 10) and cross over between layers 18 and 22 (41.7 against 39.2, then
74.4 against 81.0), as both grow with depth. The last column is the cosine between the average image token and the average word
token. It rises from 0.586 at layer 10 to 0.931 at layer 22. A cosine between two *means* says little about whether single features
are shared, though: that needs the measurements in Part 3.
</details>

## Summary of 1️⃣

- A COCO mask becomes the set of image tokens whose cell it covers (`patch_masks`), and a word becomes the position of its
  token in a sentence (`word_position`), found with the tokenizer, not by counting words.
- Deranged pairings (`derange`) keep every count and break every match, so they give a control on the same axes.
- At layer 14 the typical image token is longer than the typical word token (26.9 against 22.4), and the average image token and
  the average word token have a cosine of 0.681. By layer 22 it is 0.931.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Three Sparse Questions, Three Targets
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Intuition: one encoder, three targets

You met SAEs in [1.3.3] and [6.1], and trained top-k SAEs on CLIP's patch vectors in [12.2]. Here is the one idea to keep.

A sparse model reads a vector $x$ and writes a code $z$ with only $k$ non-zero entries, then writes a prediction from the code
with a decoder, $\hat y = z W_{dec} + b_{dec}$. What differs between the three is what $\hat y$ is trying to be:

| model | reads | rebuilds | what its features describe |
|---|---|---|---|
| SAE | the residual stream $x$ | the same $x$ | what the stream holds |
| transcoder | the MLP's input | the MLP's *output* | what the MLP computes |
| crosscoder | two streams at once | both | what the two streams share |

Same top-$k$ encoder and same loss, with one change: the target. So we'll write one training loop that takes `target` as an
argument. Part 3 adds the third. For more, [6.4] builds transcoders and [6.5] crosscoders.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `topk_encode`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `topk_encode(x, W_enc, b_enc, b_pre, k)`, the top-$k$ code

$$z = \text{top-}k\big(\text{ReLU}((x - b_{pre})\,W_{enc} + b_{enc})\big),$$

which keeps the $k$ largest pre-activations of each row (only the positive ones) and sets the rest to zero. `x` has shape
`(batch, d_in)`, `W_enc` is `(d_in, n_features)` and the result `(batch, n_features)`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def topk_encode(
    x: Float[Tensor, "batch d_in"], W_enc: Float[Tensor, "d_in feature"], b_enc: Float[Tensor, " feature"],
    b_pre: Float[Tensor, " d_in"], k: int,
) -> Float[Tensor, "batch feature"]:
    """Top-k code: the k largest of (x - b_pre) @ W_enc + b_enc, kept if positive, the rest zero."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    pre = (x - b_pre) @ W_enc + b_enc
    values, indices = pre.topk(k, dim=-1)
    return t.zeros_like(pre).scatter(-1, indices, F.relu(values))
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_topk_encode(topk_encode)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`pre.topk(k, dim=-1)` gives the values and indices of the $k$ largest entries in each row. Start from `t.zeros_like(pre)`,
`scatter` the values back at those indices, and apply the ReLU to the values, so that a kept entry that is negative still
becomes zero.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `explained_variance`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Implement `explained_variance(target, pred)` $= 1 - \sum\|y - \hat y\|^2 / \sum\|y - \bar y\|^2$, with sums over every row and column
and $\bar y$ the mean row of `target`. Predicting the mean scores 0 and a perfect prediction scores 1. It works for any target, so
it measures an SAE (target $= x$) and a transcoder (target = MLP output) the same way.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def explained_variance(target: Float[Tensor, "n d"], pred: Float[Tensor, "n d"]) -> float:
    """1 - (squared error) / (variance of the target around its mean), summed over everything."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return 1 - ((target - pred).pow(2).sum() / (target - target.mean(0)).pow(2).sum()).item()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_explained_variance(explained_variance)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `fit_sparse`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Implement `fit_sparse(x, target, width, k, steps, batch_size, lr, seed)`. It trains a top-$k$ model that reads `x` and predicts
`target`, so `fit_sparse(acts, acts)` is an SAE and `fit_sparse(mlp_in, mlp_out)` is a transcoder. In order:

1. `t.manual_seed(seed)`. Scale both sides to a typical entry of size 1: `x_scale = x.norm(dim=-1).mean() / sqrt(d_in)`, the same
   for `target`, and work with `x / x_scale` and `target / y_scale`.
2. Make the parameters: `W_dec` of shape `(width, d_out)` with random unit-norm rows, `W_enc` of shape `(d_in, width)` (the
   transpose of `W_dec` if the two sizes are equal, otherwise random and scaled by `1 / sqrt(d_in)`), `b_enc` zeros, `b_pre` the mean
   row of the scaled `x`, `b_dec` the mean row of the scaled target.
3. For each of `steps` updates, draw `batch_size` random rows, encode with `topk_encode` and predict
   `z @ W_dec + b_dec`. Minimise the unexplained fraction of variance. Compute it with tensor operations
   so gradients can flow. The `float` returned by `explained_variance` would break that chain.
   Step Adam, set each row of `W_dec` back to unit norm and record the loss.

Return the model as a dict (`W_enc`, `b_enc`, `W_dec`, `b_dec`, `b_pre`, `k`, `x_scale`, `y_scale`, all detached) and the list of
losses. Unit-norm decoder rows matter: without them a feature could shrink its activations and grow its decoder row at no cost,
and activations would stop being comparable across features.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def fit_sparse(
    x: Float[Tensor, "n d_in"], target: Float[Tensor, "n d_out"], width: int = 4096, k: int = 32, steps: int = 3000,
    batch_size: int = 2048, lr: float = 4e-4, seed: int = 0,
) -> tuple[dict, list[float]]:
    """Train a top-k model that reads x and predicts target. Returns its parameters and the loss at every step."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    t.manual_seed(seed)
    device_ = x.device
    d_in, d_out = x.shape[1], target.shape[1]
    x_scale = (x.norm(dim=-1).mean() / d_in**0.5).item()
    y_scale = (target.norm(dim=-1).mean() / d_out**0.5).item()
    xs, ys = x / x_scale, target / y_scale
    W_dec = F.normalize(t.randn(width, d_out, device=device_), dim=-1)
    W_enc = W_dec.T.clone() if d_in == d_out else t.randn(d_in, width, device=device_) / d_in**0.5
    params = {
        "W_dec": W_dec.requires_grad_(), "W_enc": W_enc.requires_grad_(), "b_enc": t.zeros(width, device=device_, requires_grad=True),
        "b_dec": ys.mean(0).clone().requires_grad_(), "b_pre": xs.mean(0).clone().requires_grad_(),
    }
    optimizer = t.optim.Adam(params.values(), lr=lr)
    losses = []
    for _ in tqdm(range(steps), leave=False):
        rows = t.randint(0, len(xs), (batch_size,), device=device_)
        z = topk_encode(xs[rows], params["W_enc"], params["b_enc"], params["b_pre"], k)
        y, pred = ys[rows], z @ params["W_dec"] + params["b_dec"]
        loss = (y - pred).pow(2).sum() / (y - y.mean(0)).pow(2).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with t.no_grad():
            params["W_dec"].data = F.normalize(params["W_dec"].data, dim=-1)
        losses.append(loss.item())
    model = {name: p.detach() for name, p in params.items()}
    return {**model, "k": k, "x_scale": x_scale, "y_scale": y_scale}, losses
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_fit_sparse(fit_sparse)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`explained_variance` returns a float, which has no gradient. For the training loss write the same ratio with tensors,
`(y - pred).pow(2).sum() / (y - y.mean(0)).pow(2).sum()`, and use `explained_variance` to report numbers. Rows for a batch:
`xs[t.randint(0, len(xs), (batch_size,), device=xs.device)]`. After `optimizer.step()`, reassign
`params["W_dec"].data = F.normalize(params["W_dec"].data, dim=-1)`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Train an SAE and a transcoder on both modalities

We train each on image tokens and word tokens together, so that a feature can serve either: 100,000 image tokens drawn from
all 500 photos, and 30,000 word-sentence tokens drawn from the 14 training templates. Both have 4,096 features and $k = 32$, which
is under 1% of the dictionary per token. The SAE reads and rebuilds the residual stream after layer 14. The transcoder reads
the input of layer 14's MLP and predicts its output.

Each takes about 30 seconds on a GPU.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

sentence_template_t = t.tensor(sentence_template)
text_is_train = sentence_template_t[txt_data["sentence"]] < N_TRAIN_TEMPLATES  # which word-sentence tokens we may train on
gen = t.Generator().manual_seed(0)
image_rows = t.randint(0, len(photos) * utils.BASE_TOKENS, (100_000,), generator=gen)
text_rows = text_is_train.nonzero().squeeze(1)[t.randint(0, int(text_is_train.sum()), (30_000,), generator=gen)]


def training_set(image_tokens: Tensor, text_tokens: Tensor) -> Tensor:
    """100,000 image tokens and 30,000 training-template word tokens, as float32 on the GPU."""
    return t.cat([image_tokens.reshape(-1, image_tokens.shape[-1])[image_rows], text_tokens[text_rows]]).float().to(device)


sae_x = training_set(img_data["resid"][LAYER], txt_data["resid"][LAYER])
tc_x = training_set(img_data["mlp_in"], txt_data["mlp_in"])
tc_y = training_set(img_data["mlp_out"], txt_data["mlp_out"])
sae, sae_losses = fit_sparse(sae_x, sae_x)
transcoder, tc_losses = fit_sparse(tc_x, tc_y)
print(f"final training loss (1 - explained variance): SAE {sae_losses[-1]:.3f}, transcoder {tc_losses[-1]:.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">final training loss (1 - explained variance): SAE 0.109, transcoder 0.191</pre>

</details>

We'll use `sparse_codes` to encode rows in batches and `sparse_ev` to measure explained variance.
The image column samples every seventh token from the same 500 photos we drew training rows from.
Some rows occur in both sets. The two text columns include all retained positions in their respective
sentences, including the words around the object name.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

@t.no_grad()
def sparse_codes(model: dict, x: Tensor, batch_size: int = 16384) -> Float[Tensor, "n feature"]:
    """The codes of `model` for the rows of x (in the model's own scaling), as float32 on the GPU."""
    xs = (x.float().to(device) / model["x_scale"])
    return t.cat([topk_encode(xs[i : i + batch_size], model["W_enc"], model["b_enc"], model["b_pre"], model["k"]) for i in range(0, len(xs), batch_size)])


@t.no_grad()
def sparse_ev(model: dict, x: Tensor, target: Tensor) -> float:
    z = sparse_codes(model, x)
    return explained_variance(target.float().to(device) / model["y_scale"], z @ model["W_dec"] + model["b_dec"])


# held-out word tokens: the sentences from the 6 templates the models never saw
text_is_test = ~text_is_train
image_eval = t.arange(0, len(photos) * utils.BASE_TOKENS, 7)  # every seventh image token
flat = lambda x: x.reshape(-1, x.shape[-1])
table = {
    "SAE": [sparse_ev(sae, flat(img_data["resid"][LAYER])[image_eval], flat(img_data["resid"][LAYER])[image_eval])]
           + [sparse_ev(sae, txt_data["resid"][LAYER][m], txt_data["resid"][LAYER][m]) for m in (text_is_train, text_is_test)],
    "transcoder": [sparse_ev(transcoder, flat(img_data["mlp_in"])[image_eval], flat(img_data["mlp_out"])[image_eval])]
                  + [sparse_ev(transcoder, txt_data["mlp_in"][m], txt_data["mlp_out"][m]) for m in (text_is_train, text_is_test)],
}
print("explained variance        image tokens   word tokens, trained templates   word tokens, held-out templates")
for name, values in table.items():
    print(f"{name:<24}{values[0]:>12.3f}{values[1]:>33.3f}{values[2]:>34.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">explained variance        image tokens   word tokens, trained templates   word tokens, held-out templates
SAE                            0.845                            0.984                             0.445
transcoder                     0.711                            0.979                             0.255</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

The SAE explains 0.845 of the residual variance on the sampled image tokens. The transcoder explains
0.711 of the MLP output variance there. These are different prediction targets.

On the training templates the two scores are 0.984 and 0.979. They fall to 0.445 and 0.255 on the six
held-out templates. That's a large penalty for changing the wording. We'll use those six templates
for the word side of the concept test in Part 3. The image scores still use the original photos.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `modality_share`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

A first look at what a feature does: how much of its activity is on image tokens and how much on word tokens? Implement
`modality_share(z_img, z_txt)`, which returns for each feature the *mean* activation over the image tokens divided by the sum of
the two modalities' mean activations, so 1 means image-only and 0 means word-only. A feature that never fires has no share:
return `nan` for it. (Use means, not sums: there are far more image tokens than word tokens.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def modality_share(z_img: Float[Tensor, "n_img feature"], z_txt: Float[Tensor, "n_txt feature"]) -> Float[Tensor, " feature"]:
    """mean activation on image tokens / (mean on image tokens + mean on word tokens); nan if the feature never fires."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    a, b = z_img.mean(0), z_txt.mean(0)
    share = a / (a + b)
    return t.where((a + b) > 0, share, t.full_like(share, float("nan")))
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_modality_share(modality_share)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`z_img.mean(0)` is each feature's mean activation. Dividing by zero gives `nan` in PyTorch already (`0 / 0`), but check the case
where one side is zero and the other is not: the share is then exactly 0 or 1, not `nan`.
</details>

**Make a prediction first:** we call a feature *image-only* if its share is above 0.95, *word-only* if below 0.05, and
*both* otherwise. Of the SAE's 4,096 features, how many will be *both*? And will the transcoder, whose features describe what
one MLP does, have more or fewer than the SAE?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

shares = {}
for name, (model, x_img_all, x_txt_all) in {
    "SAE": (sae, flat(img_data["resid"][LAYER]), txt_data["resid"][LAYER]),
    "transcoder": (transcoder, flat(img_data["mlp_in"]), txt_data["mlp_in"]),
}.items():
    z_img = sparse_codes(model, x_img_all[image_eval])
    z_txt = sparse_codes(model, x_txt_all[text_is_test])
    shares[name] = modality_share(z_img, z_txt)
    s = shares[name]
    alive = ~s.isnan()
    print(f"{name:<11} alive {int(alive.sum()):>4}   image-only {int((s > 0.95).sum()):>4}   word-only {int((s < 0.05).sum()):>4}   both {int(((s >= 0.05) & (s <= 0.95)).sum()):>4}")
    del z_img, z_txt

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">SAE         alive 4096   image-only 2862   word-only  323   both  911
transcoder  alive 3774   image-only 2453   word-only  556   both  765</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

The *share* of a feature is its mean activation on image tokens as a fraction of its mean on image and word tokens together. In the
SAE, 2,862 of the 4,096 features are image-only, 323 are word-only and 911 are *both*. The transcoder has fewer features alive
(3,774), 765 of them both. So between a fifth and a quarter of the features fire on both kinds of token, but fire is not the same as
mean: a feature can fire on every word token and on a scatter of unrelated image tokens, and the share cannot tell that from
a feature that means "dog" on both sides. Part 3 asks the sharper question.
</details>

## Summary of 2️⃣

- One loop (`fit_sparse`) trains an SAE (target = input) and a transcoder (target = the MLP's output); the code and the
  decoder are the same, the target is the only difference.
- On layer 14 the SAE explains 0.845 of the image tokens and the transcoder 0.711; on words from templates the models never saw
  it is 0.445 and 0.255.
- 911 of the SAE's 4,096 features fire on both kinds of token (765 of the transcoder's 3,774 live ones), which is far more than
  a feature that means the same on both sides would need to account for.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Which Features Really Cross Modalities?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A score for one concept

Many features fire on both kinds of token, but a feature that fires on a dog's patches and on *every* word is not a "dog" feature
that crosses modalities. We want one number that is high only if the feature picks out the concept's positions and leaves the
others alone. The simplest is a detection score. Let the feature count as *active* where its code is above zero. Then

$$\text{score}(f, c) = P(f \text{ active} \mid \text{concept } c) - P(f \text{ active} \mid \text{not } c),$$

its hit rate minus its false-alarm rate, from $-1$ to $1$. A feature that fires on every dog patch and on nothing else scores 1.
A feature that fires on everything scores 0, and so does one that ignores the concept.

On the image side, "concept $c$" means the tokens inside the concept's objects and "not $c$" means every token that no object of that
class touches. On the word side, it means the held-out-template tokens of the word for $c$, against the held-out-template tokens of
every other word. The same function serves both.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `concept_score`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `concept_score(active, positive, negative)`. `active` is a boolean tensor of shape `(token, feature)`; `positive` and
`negative` are boolean tensors of shape `(token,)` that mark the concept's tokens and the others. Return the score for every
feature, shape `(feature,)`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def concept_score(
    active: Bool[Tensor, "token feature"], positive: Bool[Tensor, " token"], negative: Bool[Tensor, " token"]
) -> Float[Tensor, " feature"]:
    """P(active | positive) - P(active | negative), for every feature."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return active[positive].float().mean(0) - active[negative].float().mean(0)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_concept_score(concept_score)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`active[positive]` keeps the rows of the positive tokens, `(n_positive, feature)`. Its `.float().mean(0)` is each feature's
hit rate. The false-alarm rate is the same for `negative`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `crossmodal_score`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 5 minutes on this exercise.
> ```

A feature crosses modalities for a concept only as far as it is selective on *both* sides, so combine the two scores with
`crossmodal_score(score_img, score_txt)`, the smaller of the two for each concept and feature. (A feature at 0.9 on images and
0.1 on words is a picture feature with a lucky word; the average, 0.5, would hide that.) Both inputs have shape
`(concept, feature)`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def crossmodal_score(
    score_img: Float[Tensor, "concept feature"], score_txt: Float[Tensor, "concept feature"]
) -> Float[Tensor, "concept feature"]:
    """For each concept and feature, the weaker of the image-side and the word-side score."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return t.minimum(score_img, score_txt)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_crossmodal_score(crossmodal_score)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`t.minimum(a, b)` is the elementwise minimum of two tensors.
</details>

## Scoring every feature on every concept

The two helpers below do the bookkeeping: they find the concepts that have enough image tokens (at least 60 inside tokens in
the 500 photos), turn a model's codes into active/inactive for every token, and call your `concept_score` once per concept per
side. Then `crossmodal_study` returns, for every feature, its best cross-modal score over concepts for the real pairing and for
the deranged one, where concept $i$'s image tokens meet the words of concept $\pi(i)$.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

is_word = txt_data["index"] == t.tensor(positions)[txt_data["sentence"]]
word_of_token = t.tensor([WORDS.index(w) for w in sentence_word])[txt_data["sentence"]]
word_test = is_word & text_is_test  # the word tokens of the held-out templates
inside_all = {c: patch_masks(cover, class_names.index(c))[0].reshape(-1) for c in WORDS}
touched_none = {c: (cover[:, class_names.index(c)] < 0.01).reshape(-1) for c in WORDS}
CONCEPTS = [c for c in WORDS if inside_all[c].sum() >= 60]
print(f"{len(CONCEPTS)} concepts have at least 60 image tokens inside them: {CONCEPTS[:12]} ...")


@t.no_grad()
def active_codes(model: dict, x: Tensor, batch_size: int = 16384) -> Bool[Tensor, "n feature"]:
    """Which features are active (code above zero) on each row of x, in chunks so the float codes never pile up."""
    xs = x.float().to(device) / model["x_scale"]
    out = [topk_encode(xs[i : i + batch_size], model["W_enc"], model["b_enc"], model["b_pre"], model["k"]) > 0 for i in range(0, len(xs), batch_size)]
    return t.cat(out)


def concept_scores(model: dict, x_img: Tensor, x_txt: Tensor) -> tuple[Float[Tensor, "concept feature"], Float[Tensor, "concept feature"]]:
    """Image-side and word-side concept scores of every feature (rows follow CONCEPTS)."""
    img_active = active_codes(model, x_img)
    score_img = t.stack([concept_score(img_active, inside_all[c].to(device), touched_none[c].to(device)) for c in CONCEPTS])
    del img_active
    txt_active = active_codes(model, x_txt)
    word_active = txt_active[word_test.to(device)]
    which = word_of_token[word_test].to(device)
    score_txt = t.stack([concept_score(word_active, which == WORDS.index(c), which != WORDS.index(c)) for c in CONCEPTS])
    return score_img, score_txt


def crossmodal_study(model: dict, layer: int) -> dict:
    """Best cross-modal score of each feature, for the real pairing and for a deranged one."""
    score_img, score_txt = concept_scores(model, flat(img_data["resid"][layer]), txt_data["resid"][layer])
    pi = derange(len(CONCEPTS), seed=0).to(device)
    return {
        "model": model, "score_img": score_img, "score_txt": score_txt,
        "real": crossmodal_score(score_img, score_txt).max(0),  # (values, which concept) per feature
        "deranged": crossmodal_score(score_img, score_txt[pi]).max(0),
    }


def n_crossmodal(best: Tensor, threshold: float = 0.3) -> int:
    return int((best >= threshold).sum())

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** the SAE you trained in Part 2 has 4,096 features. How many will score at least 0.3 on both sides for
some concept? And with the pairing deranged, how many will?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

study = {("both", LAYER): crossmodal_study(sae, LAYER)}
s = study[("both", LAYER)]
print("features with a cross-modal score of at least ...   0.2    0.3    0.5")
for name in ["real", "deranged"]:
    print(f"{name:<51}" + "".join(f"{n_crossmodal(s[name].values, th):>6} " for th in [0.2, 0.3, 0.5]))
best = s["real"].values.topk(5)
print("\nthe five best features: (feature, concept, score, image-side score, word-side score)")
for value, f in zip(best.values, best.indices):
    c = int(s["real"].indices[f])
    print(f"  {int(f):>4}  {CONCEPTS[c]:<10} {value:.2f}   {s['score_img'][c, f]:.2f}   {s['score_txt'][c, f]:.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">features with a cross-modal score of at least ...   0.2    0.3    0.5
real                                                   95     45      7 
deranged                                                1      0      0 

the five best features: (feature, concept, score, image-side score, word-side score)
  2695  knife      0.67   0.67   0.82
  1487  bottle     0.64   0.64   1.00
   418  keyboard   0.63   0.63   1.00
  3638  knife      0.63   0.63   0.93
  3312  elephant   0.56   0.56   1.00</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

Every row counts the features whose best concept scores at least that much on *both* sides: the minimum of
$P(\text{active} \mid \text{concept}) - P(\text{active} \mid \text{not concept})$ on image tokens and on held-out word
tokens. At a threshold of 0.3 the SAE has 45 cross-modal features out of 4,096, and the deranged pairing has 0. At 0.2 it is 95
against 1; at 0.5 it is 7 against 0. The five best have image scores of 0.56 to 0.67 and word scores of 0.82 to 1.00. The word side
is nearly always at its ceiling, so the image side is what limits the score: a feature on the word "bottle" is easy to find, and a
feature that is on in most of the tokens inside a bottle and off elsewhere is hard.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Four depths, and an SAE that never saw a word

Does an SAE need text examples to learn features that respond to words? At layers 10, 14, 18 and 22,
we'll fit an **image-only SAE** on the same 100,000 image rows we use in the joint run. Only the joint run
adds 30,000 draws from the training sentences. We keep the number of updates and the batch size fixed,
then score both dictionaries on the same images and held-out object names.

**Make a prediction first:** the image-only SAE's features have never been shown a word. At layer 14, will it have fewer
cross-modal features than the SAE trained on both, about the same, or more? And how will the count for the SAE trained on both
change from layer 10 to layer 22?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

for layer in tqdm(LAYERS, desc="layers"):
    if ("both", layer) not in study:
        both_x = training_set(img_data["resid"][layer], txt_data["resid"][layer])
        study[("both", layer)] = crossmodal_study(fit_sparse(both_x, both_x)[0], layer)
        del both_x
    image_x = training_set(img_data["resid"][layer], txt_data["resid"][layer])[:100_000]  # the image tokens only
    study[("image-only", layer)] = crossmodal_study(fit_sparse(image_x, image_x)[0], layer)
    del image_x
curve = {
    (kind, name): [n_crossmodal(study[(kind, l)][name].values) for l in LAYERS]
    for kind in ["both", "image-only"] for name in ["real", "deranged"]
}
print("cross-modal features (score >= 0.3 on both sides)        " + "".join(f"layer {l:<4}" for l in LAYERS))
for (kind, name), counts in curve.items():
    print(f"  SAE trained on {kind:<10} {name:<9}" + " " * 17 + "".join(f"{c:<10}" for c in counts))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">cross-modal features (score &gt;= 0.3 on both sides)        layer 10  layer 14  layer 18  layer 22  
  SAE trained on both       real                      52        45        69        85        
  SAE trained on both       deranged                  0         0         0         0         
  SAE trained on image-only real                      58        60        80        97        
  SAE trained on image-only deranged                  2         1         0         4         </pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The signature figure: one feature, two modalities

Now the picture. `utils.plot_signature` draws, for four of the SAE's best cross-modal features at layer 14, the photo where
the feature's activity inside its concept is highest (its code laid over the 27 × 27 grid; if that photo may not be edited, the next
photo that anyone may edit and reuse), and beside it the feature's mean
activity on the held-out word tokens of the six words it likes best. On the right, the count of cross-modal features by layer for
the SAE trained on both, the image-only SAE, and their deranged controls, on one axis.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

@t.no_grad()
def feature_views(model: dict, layer: int, s: dict, n_features: int = 4) -> list[dict]:
    """For the best feature of each of the top concepts: its heat map on its best photo and its mean activity per word."""
    order = s["real"].values.argsort(descending=True).tolist()
    views, seen = [], set()
    for f in order:
        c = int(s["real"].indices[f])
        if c in seen:
            continue
        seen.add(c)
        inside = inside_all[CONCEPTS[c]].reshape(len(photos), -1)
        z_photos = t.stack([topk_encode(img_data["resid"][layer][i].float().to(device) / model["x_scale"], model["W_enc"], model["b_enc"], model["b_pre"], model["k"])[:, f] for i in range(len(photos))])
        in_mean = (z_photos * inside.to(device)).sum(1) / inside.to(device).sum(1).clamp(min=1)
        best_photo = photo_credits.replace_no_derivatives(in_mean.argsort(descending=True), photo_ids, 1)[0]
        z_words = sparse_codes(model, txt_data["resid"][layer][word_test])[:, f]
        which = word_of_token[word_test].to(device)
        per_word = t.stack([z_words[which == w].mean() for w in range(len(WORDS))])
        views.append({"feature": f, "concept": CONCEPTS[c], "photo": photos[best_photo].image, "photo_id": photo_ids[best_photo], "heat": z_photos[best_photo].reshape(utils.GRID, utils.GRID).cpu().numpy(),
                      "mask": inside[best_photo].reshape(utils.GRID, utils.GRID).cpu().numpy(), "words": WORDS, "per_word": per_word.cpu().numpy(),
                      "image_score": float(s["score_img"][c, f]), "word_score": float(s["score_txt"][c, f])})
        if len(views) == n_features:
            break
    return views


views = feature_views(sae, LAYER, study[("both", LAYER)])
utils.plot_signature(views, LAYERS, curve)
print(photo_credits.pointer(v["photo_id"] for v in views))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/signature.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
*Photos: COCO 153632, 222299, 9483, 158945 (credits at the end of the lesson)*
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this figure?</summary>

Each of the four columns is one of the SAE's best cross-modal features (layer 14). Top: the photo where it fires most strongly, with its
activity on the 27 x 27 image tokens (bright = strong) and the object's outline in cyan. Bottom: its mean activation on each
class word's token in sentences it was not trained on. The right panel counts, at each depth, the features with a
cross-modal score of at least 0.3 for the SAE trained on images and words (dark blue) and for the SAE trained on images only (orange); the
dashed lines are the same counts with the pairing deranged (0 for the SAE trained on both at every depth, and 0 to 4 for the one trained on
images). The image-only SAE has more qualifying features at each depth (58, 60, 80, 97 against 52, 45, 69, 85).
At layer 14 that's 15 more than the joint SAE. Both counts rise from layer 14 to 22.

The SAE can learn features that pass our test from image activations alone. The underlying VLM has already
trained on language. And counts alone can't tell us whether the two dictionaries learned the same features.
What would you compare if you wanted to match an individual feature across the two runs?
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A crosscoder between the vision tower and the language model

So far both streams were inside the language model. A crosscoder asks about the step into it: LLaVA-OneVision's SigLIP tower
writes a 1152-dimensional vector for each of the 729 patches, a projector turns it into an 896-dimensional token,
and the language model processes it further. Can the same features help reconstruct both the tower vector
and the layer-14 vector for that patch? A crosscoder uses one code for the two reconstructions.

$$z = \text{top-}k(\text{ReLU}(x W_x + y W_y + b)), \qquad \hat x = z D_x, \quad \hat y = z D_y.$$

A feature has two decoder rows, $D_x$ in the tower's space and $D_y$ in the language model's. When the feature
fires, how much does it write to each side? Its *relative decoder norm* $\|D_x\| / (\|D_x\| + \|D_y\|)$
is near 1 if it writes mostly to the tower, near 0 if mostly to the language model. Equal lengths give 0.5.
That tells us how the decoder uses the feature. It can't tell us which details of a dog survived the projector.
For more, see [6.5].
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `crosscoder_encode`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `crosscoder_encode(x, y, W_x, W_y, b, k)`: the top-$k$ code of $x W_x + y W_y + b$, as in `topk_encode`. `x` is `(batch,
d_x)`, `y` is `(batch, d_y)` and the result `(batch, n_features)`. (We'll subtract each stream's mean before calling it, so there
are no input biases.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def crosscoder_encode(
    x: Float[Tensor, "batch d_x"], y: Float[Tensor, "batch d_y"], W_x: Float[Tensor, "d_x feature"],
    W_y: Float[Tensor, "d_y feature"], b: Float[Tensor, " feature"], k: int,
) -> Float[Tensor, "batch feature"]:
    """Top-k code of x @ W_x + y @ W_y + b."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    pre = x @ W_x + y @ W_y + b
    values, indices = pre.topk(k, dim=-1)
    return t.zeros_like(pre).scatter(-1, indices, F.relu(values))
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_crosscoder_encode(crosscoder_encode)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `crosscoder_loss`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `crosscoder_loss(x, y, x_hat, y_hat)`. Add the two sums of squared errors and divide by the
combined sum of squared deviations, centring each stream on its own mean vector.

Which stream counts more? Imagine two one-dimensional streams with values $(-10,10)$ and $(-1,1)$.
If you reconstruct one perfectly and predict the mean for the other, missing the first costs $100/101$,
while missing the second costs $1/101$. The pooled loss weights each unexplained fraction by that stream's
total variance. That's why the training loop centres and scales the two inputs separately before fitting.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def crosscoder_loss(
    x: Float[Tensor, "batch d_x"], y: Float[Tensor, "batch d_y"], x_hat: Float[Tensor, "batch d_x"], y_hat: Float[Tensor, "batch d_y"],
) -> Float[Tensor, ""]:
    """(squared error of x and y) / (variance of x + variance of y), each variance around its own mean."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    error = (x - x_hat).pow(2).sum() + (y - y_hat).pow(2).sum()
    total = (x - x.mean(0)).pow(2).sum() + (y - y.mean(0)).pow(2).sum()
    return error / total
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_crosscoder_loss(crosscoder_loss)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `relative_decoder_norm`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Implement `relative_decoder_norm(D_x, D_y)`: for each feature (each row), $\|D_x\| / (\|D_x\| + \|D_y\|)$. Shapes
`(feature, d_x)` and `(feature, d_y)`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def relative_decoder_norm(D_x: Float[Tensor, "feature d_x"], D_y: Float[Tensor, "feature d_y"]) -> Float[Tensor, " feature"]:
    """How much of each feature's decoder weight sits on the x side: 0 = only y, 1 = only x."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    norm_x, norm_y = D_x.norm(dim=-1), D_y.norm(dim=-1)
    return norm_x / (norm_x + norm_y)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_relative_decoder_norm(relative_decoder_norm)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now train two crosscoders, each with 4,096 features and $k = 32$. One pairs the tower's vector for a patch with
the language model's token for that patch at layer 14. For the control, keep the tower vector and take the
layer-14 token at the *same position in a different photo*. We've broken the match between photos but kept
the grid position. What could both sides still encode? The loop calls your `crosscoder_encode` and `crosscoder_loss`.

**Make a prediction first:** in the crosscoder trained on real pairs, what share of the features will be exclusive to one side
(one decoder norm more than three times the other, so the relative norm is above 0.75 or below 0.25)? And in the control?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def fit_crosscoder(x: Tensor, y: Tensor, width: int = 4096, k: int = 32, steps: int = 3000, batch_size: int = 2048, lr: float = 4e-4, seed: int = 0) -> dict:
    """Train a crosscoder on paired rows of x and y (each centred and scaled to a typical entry of 1). Returns its parameters."""
    t.manual_seed(seed)
    mean_x, mean_y = x.mean(0), y.mean(0)
    scale_x = ((x - mean_x).norm(dim=-1).mean() / x.shape[1] ** 0.5).item()
    scale_y = ((y - mean_y).norm(dim=-1).mean() / y.shape[1] ** 0.5).item()
    xs, ys = (x - mean_x) / scale_x, (y - mean_y) / scale_y
    params = {
        "W_x": (t.randn(x.shape[1], width, device=x.device) / x.shape[1] ** 0.5).requires_grad_(),
        "W_y": (t.randn(y.shape[1], width, device=x.device) / y.shape[1] ** 0.5).requires_grad_(),
        "b": t.zeros(width, device=x.device, requires_grad=True),
        "D_x": (t.randn(width, x.shape[1], device=x.device) / x.shape[1] ** 0.5).requires_grad_(),
        "D_y": (t.randn(width, y.shape[1], device=x.device) / y.shape[1] ** 0.5).requires_grad_(),
    }
    optimizer = t.optim.Adam(params.values(), lr=lr)
    for _ in tqdm(range(steps), leave=False):
        rows = t.randint(0, len(xs), (batch_size,), device=x.device)
        z = crosscoder_encode(xs[rows], ys[rows], params["W_x"], params["W_y"], params["b"], k)
        loss = crosscoder_loss(xs[rows], ys[rows], z @ params["D_x"], z @ params["D_y"])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return {**{n: p.detach() for n, p in params.items()}, "k": k, "mean_x": mean_x, "mean_y": mean_y, "scale_x": scale_x, "scale_y": scale_y}


@t.no_grad()
def crosscoder_report(model: dict, x: Tensor, y: Tensor) -> dict:
    """Explained variance of each stream from the joint code, and the relative decoder norm of the features that ever fire."""
    xs, ys = (x - model["mean_x"]) / model["scale_x"], (y - model["mean_y"]) / model["scale_y"]
    z = crosscoder_encode(xs, ys, model["W_x"], model["W_y"], model["b"], model["k"])
    norm = relative_decoder_norm(model["D_x"], model["D_y"])
    alive = (z > 0).any(0)
    return {"ev_x": explained_variance(xs, z @ model["D_x"]), "ev_y": explained_variance(ys, z @ model["D_y"]),
            "norm": norm[alive].cpu(), "alive": int(alive.sum())}


gen = t.Generator().manual_seed(1)
n_photos = len(photos)
rows = t.randint(0, n_photos * utils.BASE_TOKENS, (100_000,), generator=gen)
photo_of, token_of = rows // utils.BASE_TOKENS, rows % utils.BASE_TOKENS
other_photo = derange(n_photos, seed=1)[photo_of]
vision_x = img_data["vision"][photo_of, token_of].float().to(device)
lm_real = img_data["resid"][LAYER][photo_of, token_of].float().to(device)
lm_deranged = img_data["resid"][LAYER][other_photo, token_of].float().to(device)
crosscoders, reports = {}, {}
for name, y_rows in {"real pairs": lm_real, "deranged pairs": lm_deranged}.items():
    crosscoders[name] = fit_crosscoder(vision_x, y_rows)
    reports[name] = crosscoder_report(crosscoders[name], vision_x[:30_000], y_rows[:30_000])
    r = reports[name]
    exclusive = ((r["norm"] > 0.75) | (r["norm"] < 0.25)).float().mean().item()
    print(f"{name:<15} explained variance: tower {r['ev_x']:.3f}, language model {r['ev_y']:.3f}; exclusive features {exclusive:.3f} of {r['alive']}; median relative norm {r['norm'].median():.2f}")
utils.plot_relative_norms({k: v["norm"] for k, v in reports.items()})

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/relative_norms.png" width="800">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">real pairs      explained variance: tower 0.827, language model 0.857; exclusive features 0.001 of 4096; median relative norm 0.56
deranged pairs  explained variance: tower 0.796, language model 0.807; exclusive features 0.594 of 4096; median relative norm 0.72</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

The horizontal axis tells you how the lengths of a feature's two decoder rows compare. A value of 0 means
only the language model row has nonzero length, 1 means only the tower row does, and 0.5 means equal lengths.
With real pairs the median is 0.56 and just 0.1% of features meet our exclusivity threshold. With different
photos the median moves to 0.72 and 59% meet it. Matching photos matters for this fit. To check how much of
the remaining balance comes from position, try shuffling the patch index as well.

The explained variances describe the fit on the first 30,000 of the 100,000 rows available for training.
To test how well the code works on new photos, set some photos aside before sampling any patches.
</details>

## Summary of 3️⃣

- A cross-modal feature is one whose best concept scores at least 0.3 on image tokens and on held-out word tokens. In the SAE at
  layer 14 that is 45 of 4,096 (0 with deranged pairings), and 85 at layer 22.
- The image-only SAE finds 60 such features at layer 14 and 97 at layer 22. Text examples in the SAE's
  training set are optional for this result. The counts leave open which directions the two SAEs share.
- A crosscoder between the tower and the language model has 0.1% exclusive features with real pairs and 59% with deranged
  pairs (explained variance 0.827 and 0.857 on real pairs, 0.796 and 0.807 on deranged).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ From a Shared Feature to an Answer
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Does the model use them?

Does a feature that lights up on a dog help the model name it? We'll ask "What is the main object in this
image? Answer with one word." For each of 56 names, we sum the probabilities of its first token in lower case
and capitalised form. Our margin is the log of the target's mass divided by the combined mass of the other 55.

Suppose the dog's share of these scores falls from 60% to 40%, and its nearest rival rises from 15% to 35%.
Does the winning class change? Does the sign of the margin change?

<details>
<summary>Answer</summary>

The dog still ranks first. But its share falls below half, so the margin goes from positive to negative.
A sign change can happen even when the winner stays the same. We haven't asked the model to generate a full word.
</details>

1. **Attribute.** Take the gradient of the margin with respect to the residual stream at an image token.
   A first-order estimate of how much removing feature $f$ would lower the margin is
   $z_f\,(\nabla_u\, m \cdot W_{dec,f})$, where $u$ is the stream in the SAE's scaling.
2. **Ablate.** Take the chosen features' contributions $z_f W_{dec,f}$ out of the stream at the object's image tokens and run
   the rest of the model on it. Everything the SAE did *not* explain stays in place, which is the point of the "error term": we
   change the features and nothing else.

We'll use the layer-14 SAE so we can compare the features chosen by attribution with the ones we found
in Part 3. We edit the object's tokens in both views of the image.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `feature_attribution`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `feature_attribution(z, grad, W_dec)`. `z` is the code at some positions, `(position, feature)`; `grad` is the gradient of
the answer margin with respect to the stream at those positions (in the SAE's scaling), `(position, d_model)`; `W_dec` is
`(feature, d_model)`. Return each feature's attribution at each position, `(position, feature)`: its activation times the gradient
projected onto its decoder row.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def feature_attribution(
    z: Float[Tensor, "position feature"], grad: Float[Tensor, "position d_model"], W_dec: Float[Tensor, "feature d_model"]
) -> Float[Tensor, "position feature"]:
    """Activation x (gradient . decoder row) for every feature at every position."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return z * (grad @ W_dec.T)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_feature_attribution(feature_attribution)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`grad @ W_dec.T` has shape `(position, feature)`: entry $(p, f)$ is the gradient at position $p$ dotted with feature $f$'s decoder
row. Multiply it elementwise by `z`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `ablate_features`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `ablate_features(h, z, W_dec, features)`: return `h` with the contribution of the listed features taken out,
$h - \sum_{f \in \text{features}} z_f W_{dec,f}$, for every position. `h` is `(position, d_model)`, `z` `(position, feature)` and
`features` a list of feature indices. Do not rebuild the stream from the code: whatever the SAE doesn't explain must stay.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def ablate_features(
    h: Float[Tensor, "position d_model"], z: Float[Tensor, "position feature"], W_dec: Float[Tensor, "feature d_model"], features: list[int]
) -> Float[Tensor, "position d_model"]:
    """h minus the chosen features' contribution, keeping the SAE's error term."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if len(features) == 0:
        return h
    return h - z[:, features] @ W_dec[features]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_ablate_features(ablate_features)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`z[:, features]` has shape `(position, n_chosen)` and `W_dec[features]` has shape `(n_chosen, d_model)`; their product is the sum
of the chosen contributions at every position. Subtract it from `h`.
</details>

## Running the study

Start with the first 200 photos whose main object is one of the 56 words. Keep photos with at least four
object cells and four background cells. Sample as many background cells as object cells, up to the number
available. Use both views for each cell. At layer 14, rank features by total attribution across the object's
tokens, then run five edits.

- Remove the **top five object features** at the object's tokens.
- Remove **five random active features** at the same tokens. Would any five do?
- Remove the background's top five features at the sampled background tokens.
- Remove the object's top five features at those background tokens. Does location matter?
- Remove every active feature at the object's tokens. How much can the whole dictionary change?

Each rerun changes the residual stream at one layer only and nothing else about the image or the question.

The printout labels a positive margin “correct”. The last column, “answers that turn wrong”, measures the
fraction of initially positive margins that become negative. Neither number measures top-1 accuracy.

**Make a prediction first:** what fraction of the mean margin drop from removing *every* active feature at the
object will you get from removing only the top five? How close will five random active features come?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

QUESTION = "What is the main object in this image? Answer with one word."
answer_ids = [[tokenizer.encode(w, add_special_tokens=False)[0] for w in {c, c.capitalize()}] for c in WORDS]


def class_margin(logits: Float[Tensor, "batch vocab"], true: Int[Tensor, " batch"]) -> Float[Tensor, " batch"]:
    """Log-odds of the correct word against the other 55: log P(correct) - log sum of P(others), over the first tokens of the words."""
    log_p = logits.log_softmax(-1)
    word_log_p = t.stack([log_p[:, ids].logsumexp(-1) for ids in answer_ids], 1)  # (batch, word)
    correct = word_log_p.gather(1, true[:, None])[:, 0]
    others = word_log_p.masked_fill(F.one_hot(true, len(WORDS)).bool(), float("-inf")).logsumexp(-1)
    return correct - others


def circuit_study(model: dict, layer: int, eligible: list[int], crossmodal: Tensor, n_features: int = 5, seed: int = 0) -> tuple[dict[str, list[float]], dict[str, float]]:
    """Margins after each edit, for each eligible photo (indices into `photos`), and the share of the chosen features that are cross-modal (`crossmodal`: one bool per feature)."""
    rng = np.random.default_rng(seed)
    W_dec, scale = model["W_dec"], model["x_scale"]
    shares = {"top-5 object features": [], "5 random active features": []}
    results = {name: [] for name in ["clean", "top-5 object features", "5 random active features", "top-5 background features, at background", "top-5 object features, at background", "every active object feature"]}
    for i in tqdm(range(0, len(eligible), 4), desc="photos", leave=False):
        chunk = eligible[i : i + 4]
        batch = vlm.prepare([photos[j].image for j in chunk], [QUESTION] * len(chunk))
        true = t.tensor([WORDS.index(photos[j].main) for j in chunk], device=device)
        logits, extras = vlm.run(batch, grad_layer=layer)
        clean = class_margin(logits, true)
        clean.sum().backward()
        h, grad = extras["grad_hidden"].detach().float() / scale, extras["grad_hidden"].grad.float() * scale  # the stream and its gradient in the SAE's scaling
        for b, j in enumerate(chunk):
            main = class_names.index(photos[j].main)
            inside_tokens = (cover[j, main] >= 0.5).nonzero().squeeze(1)
            background_tokens = (cover[j].max(0).values < 0.01).nonzero().squeeze(1)
            if len(inside_tokens) < 4 or len(background_tokens) < 4:
                continue
            background_tokens = background_tokens[t.from_numpy(rng.permutation(len(background_tokens))[: len(inside_tokens)])]
            where = {"object": utils.both_view_positions(inside_tokens, batch["image_pos"][b]), "background": utils.both_view_positions(background_tokens, batch["image_pos"][b])}
            codes = {k: topk_encode(h[b, pos], model["W_enc"], model["b_enc"], model["b_pre"], model["k"]) for k, pos in where.items()}
            attribution = {k: feature_attribution(codes[k], grad[b, where[k]], W_dec).sum(0) for k in where}
            active = (codes["object"] > 0).any(0).nonzero().squeeze(1)
            edits = {
                "top-5 object features": ("object", attribution["object"].topk(n_features).indices.tolist()),
                "5 random active features": ("object", active[t.from_numpy(rng.permutation(len(active))[:n_features]).to(device)].tolist()),
                "top-5 background features, at background": ("background", attribution["background"].topk(n_features).indices.tolist()),
                "top-5 object features, at background": ("background", attribution["object"].topk(n_features).indices.tolist()),
                "every active object feature": ("object", active.tolist()),
            }
            for name in shares:
                shares[name].append(crossmodal[t.tensor(edits[name][1], device=crossmodal.device)].float().mean().item())
            results["clean"].append(float(clean[b]))
            single = {k: v[b : b + 1] for k, v in batch.items() if k != "image_pos"}
            for name, (kind, features) in edits.items():
                pos, z = where[kind], codes[kind]

                def edit(hidden, pos=pos, z=z, features=features):
                    hidden = hidden.clone()
                    hidden[0, pos] = (ablate_features(hidden[0, pos].float() / scale, z, W_dec, features) * scale).to(hidden.dtype)
                    return hidden

                with t.no_grad():
                    logits_edit, _ = vlm.run(single, edits={layer: edit})
                results[name].append(float(class_margin(logits_edit, true[b : b + 1])[0]))
    return results, {name: float(np.mean(v)) for name, v in shares.items()}

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

eligible = [j for j, p in enumerate(photos) if p.main in WORDS][:200]
circuit, cross_share = circuit_study(study[("both", LAYER)]["model"], LAYER, eligible, study[("both", LAYER)]["real"].values >= 0.3)
clean = np.array(circuit["clean"])
print(f"{len(clean)} photos; clean margin {clean.mean():.2f} on average, correct (margin above 0) on {(clean > 0).mean():.2f}")
print(f"{'edit':<42}{'mean margin change':>20}{'answers that turn wrong':>26}")
for name, values in list(circuit.items())[1:]:
    change = np.array(values) - clean
    print(f"{name:<42}{change.mean():>20.2f}{((clean > 0) & (np.array(values) < 0)).sum() / (clean > 0).sum():>26.2f}")
print(f"share of the chosen features that are cross-modal (score >= 0.3): top-5 object features {cross_share['top-5 object features']:.2f}, random active features {cross_share['5 random active features']:.2f}")
utils.plot_ablation(circuit)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/ablation.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">198 photos; clean margin 1.36 on average, correct (margin above 0) on 0.66
edit                                        mean margin change   answers that turn wrong
top-5 object features                                    -0.94                      0.09
5 random active features                                 -0.01                      0.01
top-5 background features, at background                 -0.37                      0.04
top-5 object features, at background                     -0.27                      0.04
every active object feature                              -1.16                      0.13
share of the chosen features that are cross-modal (score &gt;= 0.3): top-5 object features 0.07, random active features 0.01</pre>

</details>

How do the top five compare with all active features? What does the last column tell you about the winning class?

<details>
<summary>Answer</summary>

We kept 198 of the 200 photos. The clean margin averages 1.36 and is positive on 66% of them. Removing
the top five features at the object's tokens lowers the mean by 0.94. Of the initially positive margins,
9% turn negative. We'd need the individual class rankings to count changes of winner.

The mean drop for all active features is 1.16, so the top-five drop is about 81% as large. Five random active
features cost 0.01. At background tokens, removing the background's top five costs 0.37 and removing the
object's top five costs 0.27. Both the choice of features and where we edit them matter.

Across photos, 7% of the top-five selections pass Part 3's cross-modal test, compared with 1% of the random
selections. A feature qualifies for *any* concept it passes on, even if that concept differs from this photo's target.
</details>

## Summary of 4️⃣

- We used activation times gradient to rank features, then removed their decoder contributions while
  preserving the SAE's reconstruction error.
- At layer 14 the mean margin drops by 0.94 for the top five, 0.01 for five random active features
  and 1.16 for all active features at the object's tokens. A margin sign change can leave the winner unchanged.
- Only 7% of the top-five selections pass the cross-modal threshold for at least one concept.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

Type a word and see which features it shares with the photos. `try_word` runs the word in a new sentence through the model,
takes the SAE's features that fire most on the word's token, and shows, for each, the four photos where it fires most (photos that may not
be edited make way for the next ones that anyone may edit and reuse). Try a
word that is in the 56 (`"pizza"`, `"bus"`, `"cat"`), and then a word that isn't a COCO class, if the tokenizer keeps it as one token (`"lion"`, `"sofa"`), to see
what a word with no concept of its own borrows from.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

@t.no_grad()
def image_maps(model: dict, layer: int, features: list[int]) -> Float[Tensor, "photo token feature"]:
    """The chosen features' codes on every image token of every photo."""
    maps = []
    for i in range(0, len(photos), 50):
        x = img_data["resid"][layer][i : i + 50].reshape(-1, vlm.d_model).float().to(device) / model["x_scale"]
        z = topk_encode(x, model["W_enc"], model["b_enc"], model["b_pre"], model["k"])[:, features]
        maps.append(z.reshape(-1, utils.BASE_TOKENS, len(features)).cpu())
    return t.cat(maps)


def try_word(word: str, layer: int = LAYER, template: str = "What do you think of the {}?", n_features: int = 3):
    """The features that fire most on `word`'s token, and the photos where each fires most."""
    assert len(tokenizer.encode(" " + word, add_special_tokens=False)) == 1, f"{word!r} must be one token"
    model = study[("both", layer)]["model"]
    data = utils.collect_text(vlm, [template.format(word)], [layer], mlp_layer=layer)
    position = word_position(tokenizer, template, word)
    z = sparse_codes(model, data["resid"][layer][position - 1 : position])[0]  # collect_text drops the first token
    top = z.topk(n_features)
    print(f"{word!r}: its strongest features are {top.indices.tolist()} (activations {[round(v, 1) for v in top.values.tolist()]})")
    maps = image_maps(model, layer, top.indices.tolist())
    rankings = maps.max(1).values.argsort(0, descending=True).T  # one row per feature: the photos, strongest first
    strongest = [photo_credits.replace_no_derivatives(ranking, photo_ids, 4) for ranking in rankings]
    utils.show_feature_photos(photos, maps, top.indices.tolist(), top.values.tolist(), strongest)
    print(photo_credits.pointer(photo_ids[i] for row in strongest for i in row))


try_word("elephant")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/try_word.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
*Photos: COCO 239627, 276921, 322895, 490413, 33109, 500049, 110721, 146825, 493334, 344909, 50679, 227686 (credits at the end of the lesson)*
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">'elephant': its strongest features are [2345, 1222, 1907] (activations [7.7, 4.6, 4.2])</pre>

</details>

In the three strongest features of the word "elephant" in a new sentence, the photos show it plainly: they are not elephant
features on the image side. Each fires strongly on the word (7.7, 4.6 and 4.2) and on only a few scattered image tokens of
unrelated photos, which is what a word-side feature looks like. The cross-modal feature that Part 3 found for elephants (3312) is
not among the three strongest on the word. A cross-modal feature has to be found on both sides, as Part 3 did; the strongest feature
on one side is not enough. Try other words, and look at what each one's strongest features turn out to be.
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
You've counted cross-modal features at four depths, against deranged pairings and an SAE that never saw a word; compared an SAE, a
transcoder and a crosscoder; trained a crosscoder on real and on deranged pairs; and ablated an object's top features against
controls. We ran five more experiments, each changing one thing, and we haven't shown you any of them. Before you see them, predict
them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you
understand a system, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a failure. It's the most
useful thing that can happen in this lesson, because it shows you which part of your picture is off.

**How it works.**

1. Each question shows its change as a diff against a call you ran in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result from this
   lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model would
   have said.

**Difficulty** says how far a question takes you from what you ran:

- **Easy** means something you built, used on a case it was designed for.
- **Medium** means one knob turned beyond the range you ran.
- **Hard** means a regime you never saw, or a number rather than a direction.

**Scoring.** An interval question gives full points for the right interval and nothing for any other. A ranking gives one point
per pair of runs you put in the right order, where `=` means "within the stated ε". The score is for you: it isn't saved or sent
anywhere. Expect to get around half.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

## Q1. A wider top-k &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** The SAE trained on images and words at layer 14 with $k = 32$ had 45 of its 4,096 features cross-modal
(a score of at least 0.3 on both sides for one concept), 1.1% of them, and none with deranged pairings.

**This question changes.** Each token is rebuilt from 64 features instead of 32.

```diff
- sae, _ = fit_sparse(x, x, k=32)
+ sae, _ = fit_sparse(x, x, k=64)
```

The share of the 4,096 features that are cross-modal at layer 14 is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 1.5% | 1.5% to 2.5% | 2.5% to 3.5% | 3.5% to 5.0% | 5.0% or more |

## Q2. An earlier layer &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** The SAE's cross-modal share was 1.3% at layer 10, 1.1% at layer 14,
1.7% at layer 18 and 2.1% at layer 22.

**This question changes.** A third of the way down the 24-layer language model, which is earlier than any layer you ran.

```diff
- study = crossmodal_study(sae, 14)
+ study = crossmodal_study(sae_at_layer_8, 8)
```

The share of the 4,096 features that are cross-modal at layer 8 (with $k = 32$) is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.4% | 0.4% to 0.7% | 0.7% to 1.4% | 1.4% to 2.0% | 2.0% or more |

## Q3. Three sparse models, ranked &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** At layer 14 the SAE explained 0.845 of the variance of the image tokens, the transcoder
0.711 of its MLP's output, and the crosscoder 0.857 of the language-model side.

**This question changes.** All three at layer 22, with the same settings, on the same image tokens.

```diff
- sparse_ev(sae, x14, x14)
+ sparse_ev(sae22, x22, x22)   # likewise the transcoder on layer 22's MLP, the crosscoder's language-model side
```

Rank the explained variance: **A** (SAE), **B** (transcoder), **C** (crosscoder, language-model side). Write the smallest first.
Use `<` between runs and `=` for values within 0.01 of each other.

## Q4. A concept the SAE never saw &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** Removing an object's top-5 attributed features at its image tokens lowered the answer margin by
0.94 log-odds on average (random active features: 0.01).

**This question changes.** The SAE is trained without a single photo whose main object is a train (its image tokens, not its
words), and the ablation is run on the train photos only.

```diff
- sae, _ = fit_sparse(x, x)
+ sae, _ = fit_sparse(x_without_train_photos, x_without_train_photos)
- circuit_study(sae, 14, eligible, ...)
+ circuit_study(sae, 14, train_photos, ...)
```

The mean drop in the answer margin from removing the top-5 object features (a positive number is a drop) is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.55 | 0.55 to 0.70 | 0.70 to 0.90 | 0.90 to 1.10 | 1.10 or more |

## Q5. Half the pairs deranged &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** The crosscoder trained on real pairs had 0.1% of its features exclusive to one side (one
decoder norm at least three times the other, a relative norm above 0.75 or below 0.25), the one trained on deranged pairs
59.4%.

**This question changes.** Every other training pair is deranged: half the rows pair the tower's vector with the language model's
token for that patch, and half with a token from another photo.

```diff
- fit_crosscoder(vision_x, lm_real)
+ fit_crosscoder(vision_x, t.where(half, lm_real, lm_deranged))
```

The share of the crosscoder's features that are exclusive to one side is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 5.0% | 5.0% to 15.0% | 15.0% to 25.0% | 25.0% to 45.0% | 45.0% or more |

## Your answers

Fill in the cell below, every answer and one sentence of reasoning for each, before you open any Reveal. Then run it, and the cell
after it gives the key and your score.

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",  # lowest to highest, using < or =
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
        "Q1": Interval("b", points=2),
        "Q2": Interval("c", points=3),
        "Q3": Ranking("B < A = C"),
        "Q4": Interval("a", points=4),
        "Q5": Interval("d", points=4),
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
<summary>Q1. A wider top-k</summary>

**Answer.** b, 1.5% to 2.5%.

With $k = 64$ the SAE at layer 14 has 2.0% of its features cross-modal on both seeds (0.0205 and 0.0203), against 1.1% at
$k = 32$: about twice as many, still a small corner of the dictionary. A wider $k$ lets a feature fire more weakly on
more tokens, so more features reach a score of 0.3 on the image side, the bottleneck in Part 3. If you answered a, you
expected the count to stay put; if you answered c or higher, you expected most of the dictionary to become shared.
</details>

<details>
<summary>Q2. An earlier layer</summary>

**Answer.** c, 0.7% to 1.4%.

At layer 8 the share is 1.1% (0.0112 and 0.0105), the same as at layer 14, so the climb you saw from layer 14 to 22 does
not simply continue backwards. The image and the word share few directions early, and the count stays flat there. If you
answered a or b, you extended the trend down to nothing; if you answered d, you expected the two modalities to be closer
the earlier you look.
</details>

<details>
<summary>Q3. Three sparse models at layer 22</summary>

**Answer.** B &lt; A = C.

Explained variance at layer 22 is 0.838 for the SAE (A), 0.817 for the transcoder (B) and 0.838 for the crosscoder's
language-model side (C). A and C are within 0.01, so they tie, and the transcoder is lower: it has to predict the MLP's
output from its input, which is a harder target than copying a vector back. If you put the crosscoder lowest, you
expected two inputs to cost reconstruction quality; here the language-model side is as well reconstructed as in the SAE.
</details>

<details>
<summary>Q4. A concept the SAE never saw</summary>

**Answer.** a, below 0.55.

For an SAE trained without any train photo, removing its top-5 object features at the train photos' object tokens lowers
the answer margin by 0.42 and 0.31 on the two seeds, less than the 0.94 you measured over all photos. The features are
chosen by attribution on each photo, so they still move the answer, but they were not built for this concept, and the
drop is a third to a half of the seen-concept drop. If you answered c or higher, you expected a dictionary to need the
concept in its training set to be able to remove it; the drop is smaller, not zero.
</details>

<details>
<summary>Q5. Half the pairs deranged</summary>

**Answer.** d, 25% to 45%.

With every other training pair deranged, 35% of the crosscoder's features end up exclusive to one side on both seeds
(0.354 and 0.354), between the 0.1% for real pairs and the 59% for fully deranged pairs. The crosscoder sorts its
features: some go to the pairs that match and stay shared, the rest become tower-only or language-model-only. If you
answered a or b, you expected real pairs to hold the whole dictionary shared; if you answered e, you expected any
deranged pairs to break it all.
</details>

## The key runs

The cell below reruns every quiz experiment (two seeds each), checks the numbers against the key above, and draws them.
It trains about ten more sparse models on the data you already collected.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

QUIZ_SEEDS = [0, 1]
EDGES = {"Q1": [0.015, 0.025, 0.035, 0.05], "Q2": [0.004, 0.007, 0.014, 0.02], "Q4": [0.55, 0.7, 0.9, 1.1], "Q5": [0.05, 0.15, 0.25, 0.45]}
EPS_Q3 = 0.01

def letter(value: float, edges: list[float]) -> str:
    return "abcde"[sum(value >= edge for edge in edges)]


def share_crossmodal(layer: int, k: int, seed: int) -> float:
    """Share of the 4,096 features of an SAE (trained on images and words) that are cross-modal at this layer."""
    x = training_set(img_data["resid"][layer], txt_data["resid"][layer])
    model = fit_sparse(x, x, k=k, seed=seed)[0]
    return n_crossmodal(crossmodal_study(model, layer)["real"].values) / 4096


# Q1 and Q2 need an SAE at a layer or a k we haven't trained, Q3 a layer-22 transcoder: one extra pass over the photos
extra_img = utils.collect_images(vlm, photos, [8, 22], mlp_layer=22)
extra_txt = utils.collect_text(vlm, sentences, [8, 22], mlp_layer=22)
for l in [8, 22]:
    img_data["resid"][l], txt_data["resid"][l] = extra_img["resid"][l], extra_txt["resid"][l]
q_runs = {"Q1": [share_crossmodal(LAYER, 64, seed) for seed in QUIZ_SEEDS], "Q2": [share_crossmodal(8, 32, seed) for seed in QUIZ_SEEDS]}

# Q3: explained variance of three sparse models at layer 22, on image tokens
x22 = training_set(img_data["resid"][22], txt_data["resid"][22])
sae22 = fit_sparse(x22, x22)[0]
tc_in, tc_out = training_set(extra_img["mlp_in"], extra_txt["mlp_in"]), training_set(extra_img["mlp_out"], extra_txt["mlp_out"])
tc22 = fit_sparse(tc_in, tc_out)[0]
vision_x = img_data["vision"][photo_of, token_of].float().to(device)
cc22 = fit_crosscoder(vision_x, img_data["resid"][22][photo_of, token_of].float().to(device))
rows22 = image_eval
q3 = {
    "A": sparse_ev(sae22, flat(img_data["resid"][22])[rows22], flat(img_data["resid"][22])[rows22]),
    "B": sparse_ev(tc22, flat(extra_img["mlp_in"])[rows22], flat(extra_img["mlp_out"])[rows22]),
    "C": crosscoder_report(cc22, vision_x[:30_000], img_data["resid"][22][photo_of, token_of][:30_000].float().to(device))["ev_y"],
}

# Q4: the top-5 object features of an SAE that never saw a train photo, on train photos
held_out = [j for j, p in enumerate(photos) if p.main == "train"]
keep = ~t.isin(image_rows // utils.BASE_TOKENS, t.tensor(held_out))
x_unseen = t.cat([flat(img_data["resid"][LAYER])[image_rows[keep]], txt_data["resid"][LAYER][text_rows]]).float().to(device)
q4_runs = []
for seed in QUIZ_SEEDS:
    unseen_sae = fit_sparse(x_unseen, x_unseen, seed=seed)[0]
    unseen, _ = circuit_study(unseen_sae, LAYER, held_out, t.zeros(4096, dtype=t.bool, device=device))
    base = np.array(unseen["clean"])
    q4_runs.append(float((base - np.array(unseen["top-5 object features"])).mean()))  # the drop in the margin
q_runs["Q4"] = q4_runs

# Q5: a crosscoder whose training pairs are half real and half deranged
half = t.arange(100_000, device=device) % 2 == 0
mixed_y = t.where(half[:, None], lm_real, lm_deranged)
q_runs["Q5"] = []
for seed in QUIZ_SEEDS:
    r = crosscoder_report(fit_crosscoder(vision_x, mixed_y, seed=seed), vision_x[:30_000], mixed_y[:30_000])
    q_runs["Q5"].append(((r["norm"] > 0.75) | (r["norm"] < 0.25)).float().mean().item())

if "reports" in globals():
    N_LESSON14 = n_crossmodal(study[("both", LAYER)]["real"].values)
    is_exclusive = lambda norm: ((norm > 0.75) | (norm < 0.25)).float().mean().item()
    exclusive_real, exclusive_deranged = is_exclusive(reports["real pairs"]["norm"]), is_exclusive(reports["deranged pairs"]["norm"])


q = {name: float(np.mean(values)) for name, values in q_runs.items()}
for name in ["Q1", "Q2", "Q4", "Q5"]:
    letters = [letter(v, EDGES[name]) for v in q_runs[name]]
    print(f"{name}: {[round(v, 4) for v in q_runs[name]]} -> {letters}")
    assert set(letters) == {quiz.questions[name].key}, f"{name}: the seeds disagree with the written key or with each other"
print("Q3 explained variance at layer 22: " + ", ".join(f"{k}: {v:.3f}" for k, v in q3.items()))
assert Ranking.from_values(q3, eps=EPS_Q3)._order == quiz.questions["Q3"]._order, "Q3"
print("The written key matches these runs.")
if t.cuda.is_available():
    print(f"Peak GPU memory in this notebook: {t.cuda.max_memory_allocated() / 1e9:.1f} GB")
REFERENCE = {
    "Q1": [("k = 32", N_LESSON14 / 4096)],
    "Q2": [("layer 10", curve[("both", "real")][0] / 4096), ("layer 14", curve[("both", "real")][1] / 4096)],
    "Q4": [("lesson", float((np.array(circuit["clean"]) - np.array(circuit["top-5 object features"])).mean()))],
    "Q5": [("real pairs", exclusive_real), ("deranged pairs", exclusive_deranged)],
}
utils.plot_quiz_runs({"Q1": q["Q1"], "Q2": q["Q2"], "Q4": q["Q4"], "Q5": q["Q5"]}, EDGES, REFERENCE, ranking={"A: SAE": q3["A"], "B: transcoder": q3["B"], "C: crosscoder": q3["C"]})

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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Q1: [0.0205, 0.0203] -&gt; ['b', 'b']
Q2: [0.0112, 0.0105] -&gt; ['c', 'c']
Q4: [0.4165, 0.3115] -&gt; ['a', 'a']
Q5: [0.3544, 0.3542] -&gt; ['d', 'd']
Q3 explained variance at layer 22: A: 0.838, B: 0.817, C: 0.838
The written key matches these runs.
Peak GPU memory in this notebook: 14.2 GB</pre>

</details>

<details>
<summary>Help - how should I read this figure?</summary>

Each interval question has a panel: the five intervals a to e, the key run's value (red dot) and, as grey diamonds, the numbers from the lesson the question builds on. The Q3 panel shows the three explained variances being ranked.
</details>

**What this quiz tested.**

- Q1: whether you expect the cross-modal count to grow with the number of active features, and how much.
- Q2: whether the rise with depth that you measured extends to earlier layers.
- Q3: whether the transcoder's harder target costs it more than the crosscoder's second input does.
- Q4: whether features that attribution picks need the concept in the SAE's training set.
- Q5: whether a crosscoder sorts a half-broken pairing into shared and exclusive features.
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
## What this lesson doesn't show

- **One small VLM.** Everything here is LLaVA-OneVision-0.5B, a 0.5B language model with a SigLIP tower. A 7B model, or a
  model that sees the image through a different connector, may share more or less.
- **A few layers and a few settings.** We looked at four layers for the SAEs, one layer for the ablation and one width and
  sparsity ($4{,}096$ features, $k = 32$). A wider dictionary can split a shared feature into an image part and a word part.
- **COCO's concepts, as single words in written sentences.** Of our 56 one-token object words, 53 have at least
  60 inside image tokens and enter the concept scores. We wrote the 20 sentence templates. Would the features
  survive in real captions, or for concepts like a mood, a colour or a material?
- **A score and a threshold we chose.** "Cross-modal" meant at least 0.3 on both sides for one concept. The counts move with that
  threshold (Part 3 shows 0.2, 0.3 and 0.5), and the controls tell you how much of a count is chance, not which features
  are the right ones.
- **Attribution and ablation at one layer.** Taking five features out of the stream at one layer is a small edit, and the
  model may route the same information around it through other layers and positions.

## Open questions

1. **Real captions.** Replace the 20 templates with COCO's own captions, and mark each word by its position. Do the cross-modal counts at layer 14 change, and which concepts gain?
2. **A wider dictionary.** Train SAEs with 16,384 features at $k = 32$. Do the cross-modal features split (one for the image, one for the word) or stay whole?
3. **The same features after fine-tuning.** The crosscoder in Part 3 pairs two *streams* of one model.
   In [6.5] a crosscoder compared two *models*, Qwen2.5-0.5B and its Instruct version. At the layer tested, it found no feature unique to the chat model. It also missed a weak feature planted there.
   Imagine running the same sentences through LLaVA-OneVision's Qwen2 backbone before and after multimodal fine-tuning. Which of your cross-modal features would you expect to see in both?
4. **The mini VLM from [12.3].** If you built it, run `crossmodal_study` on its residual stream with its own coloured shapes as the concepts. There the image and the word are tied by construction.
   Is the cross-modal count higher, and does the image-only SAE still find features that fire on the right word?
5. **Cross-modal features in the circuit.** Part 4's top-5 features were chosen by attribution, not by their cross-modal score. Choose the five *most cross-modal* features instead and ablate them. Do they matter as much?

## Further reading

- Gao et al., *Scaling and evaluating sparse autoencoders* (2024): the top-$k$ SAE we trained.
- Dunefsky, Chlenski and Nanda, *Transcoders find interpretable LLM feature circuits* (2024): transcoders, and attribution through them.
- Lindsey et al., *Sparse Crosscoders for Cross-Layer Features and Model Diffing* (Anthropic, 2024): the crosscoder and the relative decoder norm.
- Marks et al., *Sparse Feature Circuits* (2024): attribution and ablation of SAE features to find circuits.
- The course's [6.1], [6.4] and [6.5] for the three methods on language models, and [12.2] for SAEs on CLIP and SigLIP.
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
| 785 | [Han](https://www.flickr.com/photos/nickwebb/6795644157/) by Nick J Webb | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | the first six photos |
| 872 | [image file](https://farm9.staticflickr.com/8447/7805810128_605424213d_z.jpg), author not recorded (page no longer available) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | the first six photos |
| 1818 | [Zebra Drinking Milk of Mother](https://www.flickr.com/photos/terbeck/7923308928/) by Hendrik Terbeck | [CC BY-NC-SA 2.0](https://creativecommons.org/licenses/by-nc-sa/2.0/) | the first six photos |
| 1993 | [Hôtel Le Priori](https://www.flickr.com/photos/joeshlabotnik/3223600591/) by Joe Shlabotnik | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | the first six photos |
| 2006 | [image file](https://farm9.staticflickr.com/8257/8654672225_f697267374_z.jpg), author not recorded (page no longer available) | [CC BY-NC-SA 2.0](https://creativecommons.org/licenses/by-nc-sa/2.0/) | the first six photos |
| 7991 | [Dwarf carrots](https://www.flickr.com/photos/sarahmstewart/5355551637/) by Sarah M Stewart | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | the first six photos |
| 9483 | [Richard Griffiths in Brighton University's New Usability Lab](https://www.flickr.com/photos/yandle/2986591710/) by Yandle | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | one feature, two modalities |
| 33109 | [VOLVO - TRUCK](https://www.flickr.com/photos/82887550@N00/7065186875/) by CARL SPENCER | [CC BY-NC 2.0](https://creativecommons.org/licenses/by-nc/2.0/) | the photos for the word "elephant" |
| 50679 | [Parking Lot Orange](https://www.flickr.com/photos/32123311@N00/2249195647/) by jbloom | [CC BY-NC-SA 2.0](https://creativecommons.org/licenses/by-nc-sa/2.0/) | the photos for the word "elephant" |
| 110721 | [Swiss International A340 at SFO](https://www.flickr.com/photos/angeloangelo/8264882784/) by Angelo DeSantis | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | the photos for the word "elephant" |
| 146825 | [Royal Mail Class 325 at York](https://www.flickr.com/photos/nikmorris/8609033711/) by Nik Morris (van Leiden) | [CC BY-NC-SA 2.0](https://creativecommons.org/licenses/by-nc-sa/2.0/) | the photos for the word "elephant" |
| 153632 | [Cooked birds](https://www.flickr.com/photos/sergemelki/4039827010/) by Serge Melki | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | one feature, two modalities |
| 158945 | [1992 #132-21A northern Thailand elephant rides](https://www.flickr.com/photos/9508280@N07/5072296382/) by Dan Lundberg | [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) | one feature, two modalities |
| 222299 | [photo's page](https://www.flickr.com/photo.gne?id=2569402304), author not recorded (couldn't be looked up) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | one feature, two modalities |
| 227686 | [photo's page](https://www.flickr.com/photo.gne?id=5321580225), author not recorded (couldn't be looked up) | [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) | the photos for the word "elephant" |
| 239627 | [Kitchen Sink](https://www.flickr.com/photos/wendycopley/1295457386/) by Wendy Copley | [CC BY-NC-SA 2.0](https://creativecommons.org/licenses/by-nc-sa/2.0/) | the photos for the word "elephant" |
| 276921 | [Seeing Double](https://www.flickr.com/photos/caroslines/2938754651/) by Caroline | [CC BY-NC-SA 2.0](https://creativecommons.org/licenses/by-nc-sa/2.0/) | the photos for the word "elephant" |
| 322895 | [living area](https://www.flickr.com/photos/alegrya/3902330436/) by Alison Clark | [CC BY-NC-SA 2.0](https://creativecommons.org/licenses/by-nc-sa/2.0/) | the photos for the word "elephant" |
| 344909 | [hydrant](https://www.flickr.com/photos/gershamabob/93479319/) by gershamabob | [CC BY-NC-SA 2.0](https://creativecommons.org/licenses/by-nc-sa/2.0/) | the photos for the word "elephant" |
| 490413 | [photo's page](https://www.flickr.com/photo.gne?id=7228076248), author not recorded (couldn't be looked up) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | the photos for the word "elephant" |
| 493334 | [Birthday Cake](https://www.flickr.com/photos/jeffreyputman/94672746/) by Jeffrey Putman | [CC BY-NC-SA 2.0](https://creativecommons.org/licenses/by-nc-sa/2.0/) | the photos for the word "elephant" |
| 500049 | [MAS Boeing 747-400 (Registration 9M-MPF) at Kuala Lumpur International Airport (KLIA)](https://www.flickr.com/photos/uwebkk/10186615656/) by Uwe Schwarzbach | [CC BY-NC-SA 2.0](https://creativecommons.org/licenses/by-nc-sa/2.0/) | the photos for the word "elephant" |

Some Flickr pages show another licence today: 110721 (all rights reserved). The recorded licence stays valid for copies made under it.

**What we changed:**

- The first six photos: cropped to a square, and the main object's outline drawn on the photo.
- One feature, two modalities: cropped to a square, darkened, with a heat map and the object's outline drawn on the photo.
- The photos for the word "elephant": cropped to a square, darkened, with a heat map drawn on the photo.

ShareAlike: our edited versions of 158945, 227686 are under the same licence, [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/).

ShareAlike: our edited versions of 1818, 2006, 50679, 146825, 239627, 276921, 322895, 344909, 493334, 500049 are under the same licence, [CC BY-NC-SA 2.0](https://creativecommons.org/licenses/by-nc-sa/2.0/).

NonCommercial: 1818, 2006, 33109, 50679, 146825, 239627, 276921, 322895, 344909, 493334, 500049 may not be used commercially, edited or not.

</details>
'''
