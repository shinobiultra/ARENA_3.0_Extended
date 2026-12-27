# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "A toy with two exact repairs", "icon": "1-circle-fill", "subtitle": ""},
    {"title": "Train the VLM, then shift the camera", "icon": "2-circle-fill", "subtitle": ""},
    {"title": "Two rank-1 repairs", "icon": "3-circle-fill", "subtitle": ""},
    {"title": "Where did each repair act?", "icon": "4-circle-fill", "subtitle": ""},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": ""},
    {"title": "Bonus", "icon": "star", "subtitle": ""},
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [15.5] VLM LoRA
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<img src="https://raw.githubusercontent.com/info-arena/ARENA_img/main/misc/headers/header-15-3.png" width="350">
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
The Mini VLM you built in [12.3] answers a colour question about one of its scenes correctly 100.0% of the time. Now swap the camera's red and blue channels (the classic RGB-versus-BGR bug) and the same model, with the same weights, is right 33.1% of the time.
Nothing is wrong with the model. Its eyes have been rewired.

Two **rank-1 LoRA adapters** repair it. One sits on the projector, between the vision encoder and GPT-2. The other sits inside GPT-2, on the attention projections of layers 0 to 5.
After the same number of training steps, both bring shifted-image accuracy back above 90% (97.8% and 92.4%), with a few thousand trainable parameters each (5,376 on the projector, 18,432 in GPT-2).
But only one of them leaves GPT-2's language intact: with no image at all, the projector adapter changes GPT-2's loss on ordinary text by 0.00 nats per token, and the language adapter changes it by +0.55.

**Make a prediction first:** which of the two adapters breaks language, and why would the other one not?

This is the question behind any "which module do I adapt?" choice in a vision-language model, and it is the multimodal version of the one 15.1 left open. **In this section you will:**

- break a trained VLM with a camera shift, and repair it with two different rank-1 adapters;
- measure what each repair costs on unshifted images and on text alone;
- find where each adapter acts, on image-token or on text-token residuals, in the lesson's signature figure;
- remove each adapter's direction and patch image tokens, and compare against random adapters of the same norm and against blank images.

We study the Mini VLM of 12.3: a frozen SigLIP-base vision tower, a frozen GPT-2 Small, and a projector between them. 12.3 doesn't save its weights, so Part 2 retrains the projector, in about a minute and a half, with 12.3's own functions.
Part 1 is a toy small enough to do by hand, in which the two repairs can be written down exactly.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [12.1] CLIP and SigLIP from Scratch, [12.3] Build a Mini VLM on SigLIP and GPT-2, and [15.1] LoRA and DoRA from Scratch.

See also: [2.4.1] RLHF, Part 2 builds a `LoRALinear` too, with the transposed convention `x A B`. We use 15.1's `W + (alpha/r) B A`.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ A toy with two exact repairs

An 8×8 picture with a left and a right object, a camera that swaps red and blue, and a decoder small enough to write on paper. We construct two exact rank-1 repairs, one on the projector and one in the language matrix, and see that they have the same norm and different side effects.

> ##### Learning Objectives
>
> - Implement a low-rank update and a projector with an adapter, and read the update's norm and rank from its factors
> - Decode an answer from attended image tokens and a text state, and measure it with a signed margin
> - See why two repairs that fix the same answers can differ on text alone

### 2️⃣ Train the VLM, then shift the camera

You'll train the projector of 12.3's Mini VLM (the part that isn't pretrained), implement the camera shift, and measure how much accuracy it costs.

> ##### Learning Objectives
>
> - Implement a channel shift and check that it is its own inverse
> - Re-use 12.3's projector, forward pass and scenes, and train a projector with a GPU-resident loop
> - Measure a shift as a drop from a reference accuracy, and compare it with chance

### 3️⃣ Two rank-1 repairs

You'll put one rank-1 adapter on the projector and one on GPT-2's layers 0 to 5, train each for the same number of steps on shifted images, and compare what they fix and what they cost.

> ##### Learning Objectives
>
> - Implement adapters that leave the base model frozen and start as an exact no-op
> - Compare a projector adapter and a language adapter on shifted accuracy, unshifted accuracy and text-only loss
> - Use same-norm random adapters as the control

### 4️⃣ Where did each repair act?

You'll measure where each adapter changes the residual stream, remove each adapter's read direction, and patch image tokens between runs, all against controls.

> ##### Learning Objectives
>
> - Measure a change in the residual stream at image positions and at text positions, layer by layer
> - Ablate a direction and patch image tokens, and normalise the effect as a recovery
> - Tell "this adapter acts on the image tokens" from "this adapter acts on the answer position"

### 🎯 Held-out Quiz

Five experiments we ran on your Mini VLM and haven't shown you. Each changes one thing in a call you made; you predict, then compare.

> ##### Learning Objectives
>
> - Predict what a change of rank, layer range, shift or budget does to a repair
> - Name the result your prediction rests on

### ☆ Bonus

A LoRA on Qwen3-VL-2B for the same shift, open questions, and what this lesson doesn't show.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

This lesson needs a GPU: the executed notebook runs in about 18 minutes on an NVIDIA RTX 5090 laptop GPU with a peak of about 19 GiB of GPU memory (the quiz's key runs included). It downloads SigLIP-base and GPT-2 Small, about 0.6 GB, and nothing else.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import copy
import io
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

import einops
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
import torch.nn as nn
import torch.nn.functional as F
from IPython.display import display
from jaxtyping import Float, Int
from torch import Tensor
from tqdm.auto import tqdm
from transformer_lens import HookedTransformer

device = t.device("mps" if t.backends.mps.is_available() else "cuda" if t.cuda.is_available() else "cpu")

# Make sure exercises are in the path
chapter = "chapter15_peft_misalignment"
section = "part5_vlm_lora"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part5_vlm_lora.tests as tests
import part5_vlm_lora.utils as utils

MAIN = __name__ == "__main__"

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ A toy with two exact repairs
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A picture, a camera and a decoder

An image is an `(8, 8, 3)` RGB array. The top-left 4×4 block is one object and the top-right 4×4 block is another, each pure red `[1, 0, 0]` or pure blue `[0, 0, 1]`; the bottom half is green background. A question is "left" or "right". The answer vocabulary is exactly `[red, blue]`, in that order.

Our toy vision encoder averages every 4×4 patch's pixels, so each of the four patches becomes one 3-vector, `[red, green, blue]`. A **camera with swapped channels** delivers `[blue, green, red]` instead.
The pictures stay the same; what the encoder reports for them is rewired. In the toy we know the shift exactly, so we know exactly what a perfect repair looks like.

The decoder has three frozen pieces:

- a **projector** $P \in \mathbb R^{4\times 3}$ that sends red evidence to hidden coordinate 0, blue to coordinate 1, green to coordinate 2, and leaves coordinate 3 unused;
- a **language matrix** $L = I_4$ that stands in for GPT-2's layers;
- an **unembedding** that reads coordinates 0 and 1 as the red and blue logits.

A question selects the patch it asks about by attention. Then the answer is $U\,L\,(\text{text state} + \sum_p a_p z_p)$, where $z_p$ is patch $p$'s projected token.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `render_scene`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Return one float64 RGB image of shape `(8, 8, 3)`. Colour id 0 means red and 1 means blue. Fill the top-left and top-right 4×4 blocks with their object colours and both bottom blocks with green intensity `background`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def render_scene(left_color: int, right_color: int, background: float) -> np.ndarray:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    palette = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    image = np.zeros((8, 8, 3), dtype=np.float64)
    image[:4, :4] = palette[left_color]
    image[:4, 4:] = palette[right_color]
    image[4:, :, 1] = background
    return image
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_render_scene(render_scene)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Array slices broadcast a three-channel colour across the selected region.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

manifest = [(left, right, background, question) for background in [0.0, 0.25, 0.5, 0.75] for left in [0, 1] for right in [0, 1] for question in [0, 1]]
images = np.stack([render_scene(left, right, background) for left, right, background, question in manifest])
question_ids = np.array([question for left, right, background, question in manifest])
labels = np.array([left if question == 0 else right for left, right, background, question in manifest])
answer_names = np.array(["red", "blue"])
queries = np.eye(2)[question_ids]
features = utils.vision_features(utils.patchify(images), camera_swap=True)
normal_features = utils.vision_features(utils.patchify(images), camera_swap=False)
print("images / features / queries:", images.shape, features.shape, queries.shape)
print("answer counts (red, blue):", np.bincount(labels))
utils.show_scenes(images, question_ids, answer_names[labels])
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/vlm_lora_rgb_scenes.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We enumerate every pair of object colours, both questions and four background levels: 32 examples, half of them "red" and half "blue", some where the same picture has different answers for different questions.
A model that ignores which side is asked about looks partly right whenever the two objects share a colour, which is why the control at the end of this part matters.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Two rank-1 repairs

With swapped camera features there are two exact fixes, and both are rank 1. LoRA writes an update as $\Delta W = \frac{\alpha}{r} B A$ with `A` of shape `(r, d_in)` and `B` of shape `(d_out, r)`, the convention of [15.1].

- **A projector update** exchanges the red-channel and blue-channel columns of $P$, so that the swapped evidence lands in the right hidden coordinates *before* it enters language space.
- **A language update** exchanges hidden coordinates 0 and 1 *after* the attended tokens are pooled.

Swapping two coordinates is the identity plus a rank-1 outer product along their difference, so both updates are rank 1. The difference between them is the traffic through the modified site. Image tokens pass through the projector and nothing else does.
Ordinary text states never see the projector, but they pass through $L$ like everything else.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `lora_update`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Return $\frac{\alpha}{r} B A$ from factors `A` of shape `(r, d_in)` and `B` of shape `(d_out, r)`. Take `r` from `A`'s shape. We use the same output-by-input convention at both adaptation sites.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def lora_update(A: np.ndarray, B: np.ndarray, alpha: float) -> np.ndarray:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return (alpha / A.shape[0]) * (B @ A)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_lora_update(lora_update)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

`B @ A` has shape `(d_out, d_in)`. The scale is `alpha / r`, and `r` is the number of rows of `A`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `project_tokens`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Apply a frozen projector plus its adapter to every patch feature, returning `(batch, patch, hidden)`. `projector` and `delta` both have shape `(hidden, 3)`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def project_tokens(features: np.ndarray, projector: np.ndarray, delta: np.ndarray) -> np.ndarray:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return features @ (projector + delta).T
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_project_tokens(project_tokens)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

The adapter maps vision features into hidden space, so it is added to the projector's weight, not to the projected tokens.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

projector = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
language = np.eye(4)
unembed = np.eye(4)[:2]
projector_A, projector_B = np.array([[1.0, 0.0, -1.0]]), np.array([[-1.0], [1.0], [0.0], [0.0]])
language_A, language_B = np.array([[1.0, -1.0, 0.0, 0.0]]), np.array([[-1.0], [1.0], [0.0], [0.0]])
delta_projector = lora_update(projector_A, projector_B, 1.0)
delta_language = lora_update(language_A, language_B, 1.0)
print("projector update:")
print(delta_projector)
print("language update:")
print(delta_language)
print("Frobenius norms:", np.linalg.norm(delta_projector), np.linalg.norm(delta_language))
print("ranks:", np.linalg.matrix_rank(delta_projector), np.linalg.matrix_rank(delta_language))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">projector update:
[[-1.  0.  1.]
 [ 1.  0. -1.]
 [ 0.  0.  0.]
 [ 0.  0.  0.]]
language update:
[[-1.  1.  0.  0.]
 [ 1. -1.  0.  0.]
 [ 0.  0.  0.  0.]
 [ 0.  0.  0.  0.]]
Frobenius norms: 2.0 2.0
ranks: 1 1</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Decode an answer, and score it with a margin

The question picks a patch by attention. Its query is $q=(1,0)$ for "left" and $(0,1)$ for "right", the left patch has key $(1,0)$, the right patch $(0,1)$, and the two background patches have key $0$.
The attention is $\operatorname{softmax}_p(\beta\, q\cdot k_p)$ with $\beta=6$ (`utils.query_attention`), so the asked-about patch gets about 99.3% of the attention and each other patch about 0.2%.
That is strong but not hard, so small distractor effects stay visible later.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `decode_answers`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Pool the visual tokens with the per-example attention weights, add a text residual, apply the language matrix and then the unembedding. Return `(batch, vocab)` logits. The text residual passes through the language matrix too.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def decode_answers(
    tokens: np.ndarray, attention: np.ndarray, text_states: np.ndarray, language_weight: np.ndarray, unembed: np.ndarray
) -> np.ndarray:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    pooled = np.sum(tokens * attention[..., None], axis=1)
    hidden = pooled + text_states
    return (hidden @ language_weight.T) @ unembed.T
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_decode_answers(decode_answers)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

`tokens` is `(batch, patch, hidden)` and `attention` is `(batch, patch)`. Weight every token by its attention, sum over patches, add the text state, then apply `language_weight` and `unembed`. Forgetting that the text state also goes through the language matrix would hide this lesson's side effect.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Accuracy counts exact top-1 matches. The **margin** is the target logit minus the other logit: positive means the right answer is preferred.
Margins keep a signed size where accuracy saturates at 0 or 1, which is what lets us measure *how much* of a repair a patch restores. `utils.accuracy` and `utils.answer_margin` are given.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

keys = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
attention = utils.query_attention(queries, keys, 6.0)
text_states = np.zeros((len(labels), 4))
base_tokens = project_tokens(features, projector, np.zeros_like(projector))
projector_tokens = project_tokens(features, projector, delta_projector)
base_logits = decode_answers(base_tokens, attention, text_states, language, unembed)
projector_logits = decode_answers(projector_tokens, attention, text_states, language, unembed)
language_logits = decode_answers(base_tokens, attention, text_states, language + delta_language, unembed)
normal_tokens = project_tokens(normal_features, projector, np.zeros_like(projector))
normal_logits = decode_answers(normal_tokens, attention, text_states, language, unembed)
print("attention for a left question:", attention[0].round(4))
print("unshifted camera, no adapter:  ", utils.accuracy(normal_logits, labels))
print("shifted camera, base / projector adapter / language adapter:", [utils.accuracy(x, labels) for x in [base_logits, projector_logits, language_logits]])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">attention for a left question: [0.9926 0.0025 0.0025 0.0025]
unshifted camera, no adapter:   1.0
shifted camera, base / projector adapter / language adapter: [0.0, 1.0, 1.0]</pre>

Both repairs fix every shifted-camera answer. That alone says nothing about what else each one changed.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The side effect, and where the repair lives

Two checks. First, a **text-only colour-word test**: give the decoder no image (zero visual tokens) and a text state that stands for the word "red" (hidden coordinate 0) or "blue" (coordinate 1).
A decoder that understands language answers red for the first and blue for the second. Second, a **patching test**: the base model with the swapped camera gives wrong answers.
If we copy *one* token from the projector-repaired model into it, how much of the repaired margin comes back?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `margin_recovery`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Let $m_{clean}$ be a margin we want back, $m_{corrupt}$ the margin without the repair and $m_{patch}$ the margin after the intervention. Return the per-example recovery

$$R = \frac{m_{patch} - m_{corrupt}}{m_{clean} - m_{corrupt}}$$

as an array. If the clean and corrupt margins are equal there is nothing to recover: return `NaN` for that example, not 0 and not 1. Do not clip, since values above 1 or below 0 mean something.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def margin_recovery(clean, corrupt, patched):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    clean, corrupt, patched = (np.asarray(x, dtype=np.float64) for x in (clean, corrupt, patched))
    gap = clean - corrupt
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(gap == 0, np.nan, (patched - corrupt) / gap)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_margin_recovery(margin_recovery)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Compute the gap `clean - corrupt` first. Where it is exactly zero, return `np.nan`; elsewhere divide `patched - corrupt` by it.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

text_red, text_blue = np.eye(4)[[0]], np.eye(4)[[1]]
no_image = np.zeros((1, 4, 4))
uniform = np.full((1, 4), 0.25)
for name, lang in [("base", language), ("language adapter", language + delta_language)]:
    word_red = decode_answers(no_image, uniform, text_red, lang, unembed)[0]
    word_blue = decode_answers(no_image, uniform, text_blue, lang, unembed)[0]
    print(f"{name:17s} text state 'red' -> {answer_names[word_red.argmax()]},  'blue' -> {answer_names[word_blue.argmax()]}")
print("projector adapter does not touch the text path: same as base")

# Patching: copy one projected token from the repaired model into the base model on the shifted camera.
asked = question_ids                       # patch 0 is the left object, patch 1 the right object
background_token = np.full(len(labels), 3)
m_clean = utils.answer_margin(projector_logits, labels)
m_corrupt = utils.answer_margin(base_logits, labels)
for name, donor, idx in [
        ("projector adapter, asked-about object token", projector_tokens, asked),
        ("projector adapter, background token", projector_tokens, background_token),
        ("language adapter, asked-about object token", base_tokens, asked),
    ]:
    patched = utils.replace_tokens(base_tokens, donor, idx)
    m_patch = utils.answer_margin(decode_answers(patched, attention, text_states, language, unembed), labels)
    clean_m = m_clean if name.startswith("projector") else utils.answer_margin(language_logits, labels)
    rec = margin_recovery(clean_m, m_corrupt, m_patch)
    print(f"{name:46s} recovery {np.nanmean(rec):.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">base              text state 'red' -&gt; red,  'blue' -&gt; blue
language adapter  text state 'red' -&gt; blue,  'blue' -&gt; red
projector adapter does not touch the text path: same as base
projector adapter, asked-about object token    recovery 1.000
projector adapter, background token            recovery 0.000
language adapter, asked-about object token     recovery 0.000</pre>

</details>

Both updates have Frobenius norm 2 and rank 1, and both repair every shifted answer, yet only one reaches the text path, because the language matrix is shared by text and by images while the projector only ever sees images.
Patching shows the other half: the projector's repair lives in the image tokens (one token carries nearly all of it, and a background token carries none), while the language repair isn't in any image token at all.

## Summary of 1️⃣

- A rank-$r$ update $\frac{\alpha}{r}BA$ is cheap to describe and easy to inspect. Equal rank and equal norm don't mean equal effects: an adapter's side effects are set by what else passes through the layer it modifies.
- Margins and recovery let us say how much of a repair an intervention restores, where accuracy would only say yes or no.
- Prediction for the real model: the projector adapter should leave text alone by construction, while an adapter inside GPT-2 can change text too. Whether it actually does, and by how much, is an empirical question for a trained model.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Train the VLM, then shift the camera
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The model we are going to break

12.3 built this VLM: a frozen SigLIP-base turns a 224×224 image into 196 patch embeddings, a **projector** merges 2×2 blocks of patches and maps them into 49 image tokens in GPT-2's embedding space, and a frozen GPT-2 Small reads `[BOS] [image tokens] [question]` and writes the answer at the last token.
We import 12.3's functions (`Projector`, `vlm_answer_logits`, the scene renderer and the question writer) rather than copy them, so there is one definition of the model.

12.3 trained its projector for 600 steps and didn't save it, so we retrain it here. The question is the colour of one named shape ("What colour is the circle?") and the answer is one of six colour words. The best an image-blind guesser can do is 16%: one in six.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

sys.path.append(str(root_dir / "chapter12_vlm_interpretability" / "exercises"))
with redirect_stdout(io.StringIO()):  # 12.3's solutions file prints its own quiz table when imported
    from part3_mini_vlm_from_scratch.solutions import (
        ANSWER_WORDS,
        Projector,
        build_input_embeddings,
        extract_patch_features,
        question_and_answer,
        vlm_answer_logits,
    )
import part3_mini_vlm_from_scratch.utils as vlm_utils

REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"  # GPT-2 Small, as in 12.3
gpt2 = HookedTransformer.from_pretrained("gpt2-small", device=device, revision=REVISION)
gpt2.requires_grad_(False)
gpt2.tokenizer.pad_token = gpt2.tokenizer.eos_token  # prompts are right-padded with the end-of-text token
siglip = vlm_utils.load_siglip(device)
COLOURS = ANSWER_WORDS["colour"]
print("colours:", COLOURS)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We use 12.3's scenes: one to three coloured shapes on grey, 4,000 for training and 1,000 held out (the same random seeds as 12.3's splits, so the held-out scenes are unseen by the projector). Rendering gives `uint8` images of shape `(n, 224, 224, 3)`, channels last in RGB order.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

train_scenes = [vlm_utils.sample_scene(np.random.default_rng(seed)) for seed in range(100_000, 104_000)]
test_scenes = [vlm_utils.sample_scene(np.random.default_rng(seed)) for seed in range(200_000, 201_000)]
train_images = vlm_utils.render_scenes(train_scenes)
test_images = vlm_utils.render_scenes(test_scenes)
print("images:", train_images.shape, train_images.dtype, "- channel 0 is red:", train_images[0, 112, 112])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The camera shift

A camera that delivers BGR where RGB is expected is a shift the vision tower never saw. Implement it as a function of the image array. We also want a milder version for the quiz:
`mix` blends each pixel with its swapped version, `out = (1 - mix) * image + mix * swapped`, rounded back to `uint8`. `mix=1` is the full swap and `mix=0` leaves the image alone.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `shift_camera`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Swap the red and blue channels of a `uint8` image array of shape `(n, H, W, 3)`, and blend with the original by `mix`. Green stays where it is. Return a `uint8` array of the same shape. Swapping twice must give the original image back.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def shift_camera(images: np.ndarray, mix: float = 1.0) -> np.ndarray:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    swapped = images[..., ::-1]
    return np.rint((1 - mix) * images + mix * swapped).astype(np.uint8)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_shift_camera(shift_camera)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

`images[..., ::-1]` reverses the last axis, which for an RGB array is the channel axis. For the blend, compute in floating point and round before casting back to `uint8`, otherwise `0.5 * 201` truncates.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now run SigLIP once on all four image sets (unshifted and shifted, train and held-out) and keep the patch embeddings on the GPU in fp16, 4,000 × 196 × 768 values is about 1.2 GB per set.
The vision tower is frozen, so these are all it will ever produce for these images. We also write the question sets: one colour question for every object in every scene (about 8,000 training questions and 2,000 held-out), tokenised once.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def featurise(images: np.ndarray, chunk: int = 250) -> Tensor:
    """Frozen SigLIP patch embeddings (n, 196, 768), fp16, on the GPU."""
    return t.cat([extract_patch_features(siglip, images[i : i + chunk]) for i in range(0, len(images), chunk)])


def colour_questions(scenes) -> dict[str, Tensor]:
    """One question per object: which scene it is about, the tokenised prompt, its length and the answer token."""
    prompts, answers, scene_idx = [], [], []
    for i, scene in enumerate(scenes):
        for j in range(len(scene.objects)):
            prompt, answer = question_and_answer(scene, "colour", j)
            prompts.append(prompt), answers.append(answer), scene_idx.append(i)
    tokens, lens = vlm_utils.tokenize_prompts(gpt2, prompts)
    answer_ids = t.tensor([gpt2.to_single_token(a) for a in answers], device=device)
    return dict(scene=t.tensor(scene_idx, device=device), tokens=tokens, lens=lens, answers=answer_ids)

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

CANDIDATES = t.tensor([gpt2.to_single_token(" " + w) for w in COLOURS], device=device)
start = time.time()
train_feats, test_feats = featurise(train_images), featurise(test_images)
train_feats_shifted, test_feats_shifted = featurise(shift_camera(train_images)), featurise(shift_camera(test_images))
Q_train, Q_test = colour_questions(train_scenes), colour_questions(test_scenes)
assert len(Q_train["lens"].unique()) == 1, "all colour prompts have the same length, so no padding is needed"
print(f"features {tuple(train_feats.shape)} x 4 sets in {time.time() - start:.0f}s;  {len(Q_train['scene'])} train and {len(Q_test['scene'])} held-out questions")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Train the projector

12.3's `vlm_answer_logits` is the forward pass: project the patch embeddings, build `[BOS, image tokens, question]`, run GPT-2 and read the logits at the last question token.
We wrap it in two helpers: a forced-choice accuracy over the six colour words, and a **margin** per question, the correct colour's logit minus the best other colour's, which we'll need in Part 4.
Then we train the projector with a loop that keeps everything on the GPU: batches are sampled with `t.randint`, the loss is accumulated in a GPU tensor, and nothing is copied to the host until the end.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def colour_logits(lm, proj, feats, Q, batch_size: int = 500) -> Tensor:
    """(n_questions, 6) logits of the six colour words, for question i asked about scene Q['scene'][i]."""
    out = []
    for s in range(0, len(Q["scene"]), batch_size):
        sl = slice(s, s + batch_size)
        logits = vlm_answer_logits(lm, proj, feats[Q["scene"][sl]], Q["tokens"][sl], Q["lens"][sl])
        out.append(logits[:, CANDIDATES].float())
    return t.cat(out)


def colour_accuracy(lm, proj, feats, Q) -> float:
    target = (Q["answers"][:, None] == CANDIDATES).float().argmax(-1)
    return (colour_logits(lm, proj, feats, Q).argmax(-1) == target).float().mean().item()


def colour_margins(lm, proj, feats, Q) -> Tensor:
    """Correct colour's logit minus the best other colour's logit, per question."""
    logits = colour_logits(lm, proj, feats, Q)
    target = (Q["answers"][:, None] == CANDIDATES).float().argmax(-1)
    correct = logits.gather(1, target[:, None])[:, 0]
    others = logits.scatter(1, target[:, None], float("-inf")).max(-1).values
    return correct - others


def train_loop(lm, proj, params, feats, Q, steps: int, lr: float, batch_size: int = 128, seed: int = 0) -> Tensor:
    """AdamW with a one-cycle schedule on `params`; returns the loss at every step. No host sync inside the loop."""
    optimizer = t.optim.AdamW(params, lr=lr, weight_decay=0.0)
    scheduler = t.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=steps, pct_start=0.1)
    gen = t.Generator(device=device)
    gen.manual_seed(seed)
    losses = t.zeros(steps, device=device)
    for step in tqdm(range(steps), mininterval=10):
        b = t.randint(len(Q["scene"]), (batch_size,), device=device, generator=gen)
        with t.autocast(device.type, dtype=t.bfloat16, enabled=device.type == "cuda"):
            logits = vlm_answer_logits(lm, proj, feats[Q["scene"][b]], Q["tokens"][b], Q["lens"][b])
        loss = F.cross_entropy(logits.float(), Q["answers"][b])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        losses[step] = loss.detach()
    return losses.cpu()

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

BASE_STEPS = 600
t.manual_seed(0)
projector = Projector().to(device)
start = time.time()
base_losses = train_loop(gpt2, projector, projector.parameters(), train_feats, Q_train, steps=BASE_STEPS, lr=1e-3)
projector.requires_grad_(False)
print(f"projector trained for {BASE_STEPS} steps in {time.time() - start:.0f}s; final loss {base_losses[-50:].mean():.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## How much does the shift cost?

Evaluate the same trained model on the same held-out scenes with the original camera and with the shifted camera. Then ask what the shifted model *says*: for each true colour, which word does it pick most often?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

acc_unshifted = colour_accuracy(gpt2, projector, test_feats, Q_test)
acc_shifted = colour_accuracy(gpt2, projector, test_feats_shifted, Q_test)
print(f"unshifted camera: {acc_unshifted:.1%}   shifted camera: {acc_shifted:.1%}   image-blind chance: {1 / 6:.1%}")

pred = colour_logits(gpt2, projector, test_feats_shifted, Q_test).argmax(-1).cpu().numpy()
truth = (Q_test["answers"][:, None] == CANDIDATES).float().argmax(-1).cpu().numpy()
confusion = pd.crosstab(pd.Series(np.array(COLOURS)[truth], name="true colour"), pd.Series(np.array(COLOURS)[pred], name="model says (shifted)"))
display(confusion.reindex(index=COLOURS, columns=COLOURS, fill_value=0))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">unshifted camera: 100.0%   shifted camera: 33.1%   image-blind chance: 16.7%
model says (shifted)  red  green  blue  yellow  purple  orange
true colour                                                   
red                     0      0   372       0       0       0
green                   0    346     0       0       0       0
blue                  274      0     0       0       0     112
yellow                  0      0   340       0       0       0
purple                  0      0     0       0     355       0
orange                  0      0   319       0       0       0</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

Each row is a true colour and each column is what the model says on the swapped camera. Red scenes are all called blue (372 of 372), and blue scenes are called red (274) or orange (112).
Green and purple don't move, because swapping red and blue leaves a green pixel and a red-plus-blue pixel as they were.
Yellow and orange scenes become cyan-like and light-blue images, which the model has only ever seen named blue, so it says blue for all of them (340 and 319).

</details>

## Summary of 2️⃣

- The trained Mini VLM answers colour questions 100.0% right on held-out scenes with the original camera, against 16.7% for guessing.
- A red/blue channel swap takes it to 33.1% without touching a weight. Red and blue are exchanged, as the rewiring predicts, and the other colours are partly scrambled because swapping channels changes yellow, purple and orange into colours the model never saw named.
- That is the damage a repair has to undo. Next we repair it twice.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Two rank-1 repairs
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Where an adapter can go

A LoRA adapter replaces a frozen linear layer $W$ by $W + \frac{\alpha}{r} B A$, with `B` starting at zero so that the adapted model begins as an exact copy of the base model ([15.1] builds this, with the same convention). The only choice is *which* layer.
In a VLM there are two natural homes for an adapter that should fix what the image looks like:

- **The projector**, an MLP of two linear layers that reads SigLIP's patch embeddings (3,072 numbers per merged block of four patches). Only image tokens ever pass through it. We give each of its two linear layers a rank-1 adapter.
- **GPT-2's attention**, layers 0 to 5, on the fused query, key and value projection (`c_attn` in Hugging Face's GPT-2). Every token passes through it, image tokens and text alike.

Both adapters are **rank 1** and use `alpha = 8`. TransformerLens keeps the query, key and value weights separate, so `AttnLoRA` below applies one adapter, with `B` of shape `(3 * 768, 1)`, to all three at once, through hooks. `LoRALinear` is the class from 15.1.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class LoRALinear(nn.Module):
    """A frozen nn.Linear plus a trainable low-rank update (alpha / r) * B @ A, as in 15.1."""

    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base, self.r, self.alpha = base, r, alpha
        base.requires_grad_(False)
        weight = base.weight
        self.lora_A = nn.Parameter(t.randn(r, base.in_features, device=weight.device, dtype=weight.dtype) / base.in_features**0.5)
        self.lora_B = nn.Parameter(t.zeros(base.out_features, r, device=weight.device, dtype=weight.dtype))

    def forward(self, x: Tensor) -> Tensor:
        return self.base(x) + (self.alpha / self.r) * (x @ self.lora_A.T) @ self.lora_B.T


class AttnLoRA(nn.Module):
    """A LoRA on the fused query/key/value projection of one TransformerLens attention layer (GPT-2's `c_attn`)."""

    def __init__(self, attn, r: int, alpha: float):
        super().__init__()
        d = attn.cfg.d_model
        self.r, self.alpha, self.n_heads = r, alpha, attn.cfg.n_heads
        self.lora_A = nn.Parameter(t.randn(r, d, device=attn.W_Q.device) / d**0.5)
        self.lora_B = nn.Parameter(t.zeros(3 * d, r, device=attn.W_Q.device))
        self.x = None
        attn.register_forward_pre_hook(self.read_input, with_kwargs=True)  # remembers the normalised input of the layer
        for i, hook in enumerate([attn.hook_q, attn.hook_k, attn.hook_v]):
            hook.add_hook(lambda act, hook, i=i: self.add_delta(act, i))  # adds the adapter's share of q, k or v

    def read_input(self, module, args, kwargs):
        self.x = kwargs["query_input"] if "query_input" in kwargs else args[0]

    def add_delta(self, act: Tensor, i: int) -> Tensor:
        delta = (self.alpha / self.r) * (self.x @ self.lora_A.T) @ self.lora_B.T
        d = delta.shape[-1] // 3
        return act + einops.rearrange(delta[..., i * d : (i + 1) * d], "b p (h e) -> b p h e", h=self.n_heads)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `add_projector_lora`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Freeze every parameter of the `projector` and replace each of its two linear layers, `projector.mlp[0]` and `projector.mlp[2]`, by a `LoRALinear` of rank `r`. Return the projector.
Afterwards the only parameters that require gradients must be the adapter's `lora_A` and `lora_B`, and the projector must compute exactly what it computed before.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def add_projector_lora(projector: nn.Module, r: int, alpha: float) -> nn.Module:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    projector.requires_grad_(False)
    for i in (0, 2):
        projector.mlp[i] = LoRALinear(projector.mlp[i], r, alpha)
    return projector
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_add_projector_lora(add_projector_lora)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

`projector.requires_grad_(False)` freezes everything first. `LoRALinear(base, r, alpha)` freezes its base layer too and creates fresh trainable `lora_A` and `lora_B`, so assigning the wrappers back into `projector.mlp[0]` and `projector.mlp[2]` is all that's left (the layer at index 1 is the GELU).

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `add_language_lora`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Freeze every parameter of the language model, then create one `AttnLoRA(model.blocks[layer].attn, r, alpha)` for each layer in `layers`.
Keep them reachable from the model (`model.lora = nn.ModuleList(...)`) so that they appear in `model.parameters()`, and return that list.
Afterwards only the adapters' parameters may require gradients, and with `B = 0` the language model's logits must be unchanged.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def add_language_lora(model: HookedTransformer, layers: list[int], r: int, alpha: float) -> nn.ModuleList:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    model.requires_grad_(False)
    model.lora = nn.ModuleList([AttnLoRA(model.blocks[layer].attn, r, alpha) for layer in layers])
    return model.lora
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_add_language_lora(add_language_lora)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Freeze first with `model.requires_grad_(False)`. Then every adapter's `lora_A` and `lora_B`, created afterwards, are the only parameters that require gradients. An adapter must be attached to a **copy** of GPT-2 (`copy.deepcopy`) if you want to keep the base model around.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We build two repaired models, each from a fresh copy: a projector adapter on a copy of the trained projector (GPT-2 untouched), and a language adapter on a copy of GPT-2 (projector untouched). The count of trainable parameters is small in both cases.
Check the no-op property too: before any training, each repaired model must score exactly what the base model scores.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

ALPHA, LR, ADAPTER_STEPS = 8.0, 3e-3, 300
LANGUAGE_LAYERS = list(range(6))


def parameter_count(module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def make_projector_repair(r: int = 1, seed: int = 0):
    t.manual_seed(seed)
    return gpt2, add_projector_lora(copy.deepcopy(projector), r, ALPHA)


def make_language_repair(layers=LANGUAGE_LAYERS, r: int = 1, seed: int = 0):
    t.manual_seed(seed)
    lm = copy.deepcopy(gpt2)
    add_language_lora(lm, layers, r, ALPHA)
    return lm, projector


proj_lm, proj_adapted = make_projector_repair()
lang_lm, lang_proj = make_language_repair()
print(f"projector adapter: {parameter_count(proj_adapted):,} trainable parameters (of {sum(p.numel() for p in projector.parameters()):,} in the projector)")
print(f"language adapter:  {parameter_count(lang_lm):,} trainable parameters (of {sum(p.numel() for p in gpt2.parameters()):,} in GPT-2)")
print("shifted accuracy before training: base", f"{acc_shifted:.3f}",
      "| projector adapter", f"{colour_accuracy(proj_lm, proj_adapted, test_feats_shifted, Q_test):.3f}",
      "| language adapter", f"{colour_accuracy(lang_lm, lang_proj, test_feats_shifted, Q_test):.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">projector adapter: 5,376 trainable parameters (of 2,950,656 in the projector)
language adapter:  18,432 trainable parameters (of 163,049,041 in GPT-2)
shifted accuracy before training: base 0.331 | projector adapter 0.331 | language adapter 0.331</pre>

</details>

## Train both repairs, at the same budget

Both adapters see the same 8,000 shifted-camera training questions, with the same loss, learning rate, batch size and number of steps (300). The projector and GPT-2 weights are never touched.

**Make a prediction first:** which repair gets its training loss down faster, the projector adapter or the language adapter? And once both are trained, which one will change GPT-2's loss on ordinary text with no image at all, and by how much?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

start = time.time()
proj_losses = train_loop(proj_lm, proj_adapted, [p for p in proj_adapted.parameters() if p.requires_grad], train_feats_shifted, Q_train, ADAPTER_STEPS, LR)
print(f"projector adapter: {time.time() - start:.0f}s, final loss {proj_losses[-50:].mean():.3f}")
start = time.time()
lang_losses = train_loop(lang_lm, lang_proj, [p for p in lang_lm.parameters() if p.requires_grad], train_feats_shifted, Q_train, ADAPTER_STEPS, LR)
print(f"language adapter:  {time.time() - start:.0f}s, final loss {lang_losses[-50:].mean():.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the measurements. Shifted and unshifted accuracy come from 12.3's forward pass.
For the language cost we need a number that doesn't involve an image or a question at all: the average negative log-likelihood (NLL) per token that GPT-2 gives to held-out English sentences (`utils.HELD_OUT_TEXT`, 32 plain sentences, cut to the same length), with just a BOS token in front.
A model whose language is intact gives the same NLL as the base model.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `text_only_nll`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

`tokens` has shape `(batch, seq)` and starts with a BOS token. Return the mean negative log-likelihood, in nats per token, that `model` gives to `tokens[:, 1:]` given everything before each token, averaged over all batch entries and positions. Be careful about which position predicts which token.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def text_only_nll(model: HookedTransformer, tokens: Int[Tensor, "batch seq"]) -> float:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    log_probs = model(tokens).float().log_softmax(-1)
    nll = -log_probs[:, :-1].gather(-1, tokens[:, 1:, None])[..., 0]
    return nll.mean().item()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_text_only_nll(text_only_nll)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

The logits at position `i` predict token `i + 1`. So compare `log_probs[:, :-1]` with `tokens[:, 1:]`, and take the log-probability of the actual next token with `gather`.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

text_tokens = [gpt2.to_tokens(s)[0] for s in utils.HELD_OUT_TEXT]  # each starts with BOS
n_common = min(len(x) for x in text_tokens)
TEXT = t.stack([x[:n_common] for x in text_tokens]).to(device)
print(f"{TEXT.shape[0]} sentences x {TEXT.shape[1]} tokens (BOS included)")


def report(name, lm, proj):
    return {
        "name": name,
        "shifted acc": colour_accuracy(lm, proj, test_feats_shifted, Q_test),
        "unshifted acc": colour_accuracy(lm, proj, test_feats, Q_test),
        "text NLL change": text_only_nll(lm, TEXT) - BASE_NLL,
    }


BASE_NLL = text_only_nll(gpt2, TEXT)
print(f"GPT-2 base: {BASE_NLL:.3f} nats per token on held-out text")
rows = [report("base (no adapter)", gpt2, projector), report("projector LoRA", proj_lm, proj_adapted), report("language LoRA", lang_lm, lang_proj)]
display(pd.DataFrame(rows).set_index("name").round(3))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">32 sentences x 19 tokens (BOS included)
GPT-2 base: 3.770 nats per token on held-out text
                   shifted acc  unshifted acc  text NLL change
name                                                          
base (no adapter)        0.331          1.000             0.00
projector LoRA           0.978          0.517             0.00
language LoRA            0.924          0.500             0.55</pre>

</details>

## The control: random adapters of the same norm

A repair is only a repair if a random adapter of the same size doesn't do it.
For each trained adapter we compute the Frobenius norm of its update $\frac{\alpha}{r}BA$, then build a fresh adapter in the same place whose factors are random and whose update has exactly that norm.
If the random ones also change accuracy or text loss, the size of the update is doing the work and not its direction.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def lora_modules(*modules) -> list:
    return [m for module in modules for m in module.modules() if hasattr(m, "lora_A")]


def update_norm(adapter) -> float:
    return ((adapter.alpha / adapter.r) * adapter.lora_B @ adapter.lora_A).norm().item()


@t.no_grad()
def randomise_like(trained: list, fresh: list, seed: int = 0) -> None:
    """Give each fresh adapter random factors scaled so that its update has the same Frobenius norm as the trained one."""
    gen = t.Generator(device=device)
    gen.manual_seed(seed)
    for old, new in zip(trained, fresh):
        new.lora_B.copy_(t.randn(new.lora_B.shape, device=device, generator=gen))
        new.lora_B *= update_norm(old) / update_norm(new)


rand_proj_lm, rand_proj = make_projector_repair(seed=1)
rand_lang_lm, rand_lang_proj = make_language_repair(seed=1)
randomise_like(lora_modules(proj_adapted), lora_modules(rand_proj), seed=1)
randomise_like(lora_modules(lang_lm), lora_modules(rand_lang_lm), seed=1)
print("update norms (trained / random):", [(round(update_norm(a), 3), round(update_norm(b), 3)) for a, b in [(lora_modules(proj_adapted)[0], lora_modules(rand_proj)[0]), (lora_modules(lang_lm)[0], lora_modules(rand_lang_lm)[0])]])
rows += [report("random projector LoRA", rand_proj_lm, rand_proj), report("random language LoRA", rand_lang_lm, rand_lang_proj)]
display(pd.DataFrame(rows).set_index("name").round(3))

fig, ax = plt.subplots(figsize=(7, 3.6), constrained_layout=True)
smooth = lambda x: np.convolve(x.numpy(), np.ones(20) / 20, mode="valid")
ax.plot(smooth(proj_losses), color="#1b7f79", label="projector LoRA")
ax.plot(smooth(lang_losses), color="#c1121f", label="language LoRA")
ax.set(xlabel="training step", ylabel="answer loss (20-step average)", title="Same budget, two sites", yscale="log")
ax.legend()
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/vlm_lora_training_curves.png" width="560">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">update norms (trained / random): [(9.947, 9.947), (9.573, 9.573)]
                       shifted acc  unshifted acc  text NLL change
name                                                              
base (no adapter)            0.331          1.000            0.000
projector LoRA               0.978          0.517            0.000
language LoRA                0.924          0.500            0.550
random projector LoRA        0.331          1.000            0.000
random language LoRA         0.300          0.633            0.333</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

Both trained repairs bring shifted accuracy back (0.978 and 0.924) and both give up the original camera (unshifted accuracy falls from 1.000 to about 0.5): they learned "read this camera", not "read both".
The random adapters with exactly the same update norm do nothing for accuracy (0.331 and 0.300), so it's the direction that repairs, not the size.
The text column is where the two sites differ: the projector isn't on the text path, so its cost is exactly 0.000, while the language adapter costs +0.550 nats per token.
A random language adapter of the same norm also costs +0.333, so some of that cost is just disturbing GPT-2's attention, and the repair direction adds the rest.

</details>

## Summary of 3️⃣

- Two rank-1 adapters with the same 300 steps repair the swapped camera: 97.8% shifted accuracy from 5,376 projector parameters and 92.4% from 18,432 language parameters, against 33.1% for the base model.
- Same-norm random adapters don't repair (33.1% and 30.0%), so the repair is in the direction.
- Both repairs give up the original camera (about 50% unshifted). They differ on text: the projector adapter costs 0.00 nats per token and the language adapter +0.55.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Where did each repair act?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The residual stream, layer by layer

Both repairs fix the answer, so the interesting question is *where* in the model each one acts. Every token has a residual stream, a 768-dimensional vector that each of GPT-2's 12 blocks adds to.
Our sequence is `[BOS] [49 image tokens] [question tokens]`, so there are three kinds of position: one BOS, the **image positions** (1 to 49) and the **question positions** after them, where the answer is read at the last one.

We run the base model and a repaired model on the *same shifted images* and subtract their residual streams. `layer_residuals` returns the stream before block 0 (index 0, the embeddings plus positions) and after each block (indices 1 to 12), for 400 held-out questions.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

N_ANALYSIS = 400
Q_an = {k: v[:N_ANALYSIS] for k, v in Q_test.items()}
N_PREFIX = 1 + 49                                   # BOS + 49 image tokens
IMAGE_POSITIONS = slice(1, N_PREFIX)
QUESTION_POSITIONS = slice(N_PREFIX, N_PREFIX + int(Q_an["lens"][0]))


def forward_with_hooks(lm, proj, feats, Q, fwd_hooks=()):
    """12.3's forward pass with TransformerLens hooks: logits of the six colour words at the answer position."""
    image_embeds = proj(feats[Q["scene"]])
    x = build_input_embeddings(lm, image_embeds, Q["tokens"])
    resid = lm.run_with_hooks(x, start_at_layer=0, stop_at_layer=lm.cfg.n_layers, fwd_hooks=list(fwd_hooks))
    answer = resid[t.arange(len(x)), N_PREFIX + Q["lens"] - 1]
    return lm.unembed(lm.ln_final(answer))[:, CANDIDATES].float()


@t.no_grad()
def layer_residuals(lm, proj, feats, Q) -> Float[Tensor, "layer batch seq d_model"]:
    """Residual stream before block 0 and after every block: 13 entries."""
    saved = {}
    names = [f"blocks.{i}.hook_resid_pre" for i in range(lm.cfg.n_layers)] + [f"blocks.{lm.cfg.n_layers - 1}.hook_resid_post"]
    hooks = [(name, lambda act, hook: saved.__setitem__(hook.name, act.detach().clone())) for name in names]
    forward_with_hooks(lm, proj, feats, Q, hooks)
    return t.stack([saved[name] for name in names])


with t.autocast(device.type, dtype=t.bfloat16, enabled=False):
    resid_base = layer_residuals(gpt2, projector, test_feats_shifted, Q_an)
    resid_proj = layer_residuals(proj_lm, proj_adapted, test_feats_shifted, Q_an)
    resid_lang = layer_residuals(lang_lm, lang_proj, test_feats_shifted, Q_an)
print("residual streams:", tuple(resid_base.shape))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `residual_shift`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

`resid_a` and `resid_b` have shape `(layer, batch, seq, d_model)`.
For the positions in `positions` (a `slice`), return one number per layer: the mean over the batch and those positions of $\|a - b\| / \|b\|$, the size of the change relative to the size of the stream it changes.
Dividing by $\|b\|$ keeps layers with large residual norms from dominating a plot.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def residual_shift(resid_a: Tensor, resid_b: Tensor, positions: slice) -> Float[Tensor, " layer"]:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    change = (resid_a - resid_b)[:, :, positions].norm(dim=-1)
    size = resid_b[:, :, positions].norm(dim=-1)
    return (change / size).mean(dim=(1, 2))
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_residual_shift(residual_shift)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

`.norm(dim=-1)` turns `(layer, batch, seq, d_model)` into `(layer, batch, seq)`. Select the positions first, divide, then average over batch and position, not before.

</details>

**Make a prediction first:** at which depth does each repair first change the residual stream, and does it change the image positions or the question positions more?
Think about what each adapter touches: one is applied to the image tokens before block 0, the other inside the attention of blocks 0 to 5.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

shift = {}
for name, resid in [("projector LoRA", resid_proj), ("language LoRA", resid_lang)]:
    image = residual_shift(resid, resid_base, IMAGE_POSITIONS).cpu().numpy()
    text = residual_shift(resid, resid_base, QUESTION_POSITIONS).cpu().numpy()
    shift[name] = (image, text)
table = pd.DataFrame({f"{name} {kind}": values[k] for name, values in shift.items() for k, kind in enumerate(["image", "question"])})
table.index.name = "residual index"
display(table.iloc[[0, 1, 2, 4, 6, 8, 10, 12]].round(3))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">                projector LoRA image  projector LoRA question  \
residual index                                                  
0                              0.363                    0.000   
1                              0.414                    0.181   
2                              0.413                    0.205   
4                              0.412                    0.254   
6                              0.431                    0.349   
8                              0.451                    0.447   
10                             0.484                    0.575   
12                             0.542                    0.692   

                language LoRA image  language LoRA question  
residual index                                               
0                             0.000                   0.000  
1                             0.069                   0.359  
2                             0.112                   0.493  
4                             0.133                   0.643  
6                             0.323                   1.113  
8                             0.337                   0.954  
10                            0.348                   0.855  
12                            0.381                   0.874  </pre>

</details>

## Remove each adapter's direction

A rank-1 adapter reads one direction of its input: the row of `lora_A`. To test whether that direction matters we **remove it**, project it out of the layer's input, $x \mapsto x - (x\cdot\hat d)\hat d$, and see what happens to the repaired model's accuracy.
Removing a direction hurts any model that uses it, adapter or not, so there are two controls: the same direction removed from the *base* model (which has no adapter), and a **random** direction removed from the repaired model.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `ablate_adapter_direction`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Remove the component of `x` (shape `(..., d)`) along `direction` (shape `(d,)`, not necessarily of unit length) and return the result. Components orthogonal to `direction` must be unchanged.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def ablate_adapter_direction(x: Tensor, direction: Tensor) -> Tensor:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    unit = direction / direction.norm()
    return x - (x @ unit)[..., None] * unit
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_ablate_adapter_direction(ablate_adapter_direction)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Normalise the direction first. `x @ unit` gives each vector's coefficient along it, and subtracting `coefficient * unit` leaves the rest.

</details>

We apply it to the input of the adapted layer: the projector's first linear layer for the projector adapter (the merged patch features, 3,072 numbers), and the input of the attention of layers 0 to 5 for the language adapter (one direction per layer).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

from contextlib import contextmanager


@contextmanager
def directions_removed(lm, proj, directions: dict):
    """Pre-hooks that remove one direction from the input of the projector's first layer and/or of attention layers."""
    handles = []
    if "projector" in directions:
        d = directions["projector"]
        handles.append(proj.mlp[0].register_forward_pre_hook(lambda m, args: (ablate_adapter_direction(args[0], d.to(args[0].dtype)),) + args[1:]))
    for layer, d in directions.get("language", {}).items():
        def hook(m, args, kwargs, d=d):
            return args, {k: ablate_adapter_direction(v, d.to(v.dtype)) if k.endswith("_input") else v for k, v in kwargs.items()}
        handles.append(lm.blocks[layer].attn.register_forward_pre_hook(hook, with_kwargs=True, prepend=True))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def read_directions(lm, proj) -> dict:
    out = {}
    if hasattr(proj.mlp[0], "lora_A"):
        out["projector"] = proj.mlp[0].lora_A[0].detach()
    if hasattr(lm, "lora"):
        out["language"] = {layer: a.lora_A[0].detach() for layer, a in zip(LANGUAGE_LAYERS, lm.lora)}
    return out


def random_like(directions: dict, seed: int) -> dict:
    gen = t.Generator(device=device)
    gen.manual_seed(seed)
    rnd = lambda d: t.randn(d.shape, device=device, generator=gen)
    out = {}
    if "projector" in directions:
        out["projector"] = rnd(directions["projector"])
    if "language" in directions:
        out["language"] = {layer: rnd(d) for layer, d in directions["language"].items()}
    return out


def accuracy_with(lm, proj, directions):
    with directions_removed(lm, proj, directions):
        return colour_accuracy(lm, proj, test_feats_shifted, Q_test)


ablation_rows = []
for name, lm, proj, base_lm, base_proj in [("projector LoRA", proj_lm, proj_adapted, gpt2, projector), ("language LoRA", lang_lm, lang_proj, gpt2, projector)]:
    own = read_directions(lm, proj)
    random_acc = [accuracy_with(lm, proj, random_like(own, seed)) for seed in range(5)]
    ablation_rows.append({
        "repair": name,
        "repaired model": colour_accuracy(lm, proj, test_feats_shifted, Q_test),
        "own direction removed": accuracy_with(lm, proj, own),
        "random direction removed (mean of 5)": float(np.mean(random_acc)),
        "same direction removed from base": accuracy_with(base_lm, base_proj, own),
    })
display(pd.DataFrame(ablation_rows).set_index("repair").round(3))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">                repaired model  own direction removed  \
repair                                                  
projector LoRA           0.978                  0.495   
language LoRA            0.924                  0.331   

                random direction removed (mean of 5)  \
repair                                                 
projector LoRA                                 0.976   
language LoRA                                  0.819   

                same direction removed from base  
repair                                            
projector LoRA                             0.331  
language LoRA                              0.331  </pre>

</details>

## Patch image tokens between runs

Ablation asks whether a direction is needed. Patching asks where the repair lives.
We take the repaired model on shifted images, and at depth $\ell$ we overwrite the residual stream of the **image positions** with the base model's residual stream on the same shifted images, then read the answer.
If the repair lives in the image tokens, the overwrite undoes it; if the repair lives somewhere else, the repaired model survives.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `patch_image_tokens`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

`receiver` and `donor` have shape `(batch, seq, d_model)`. Return a new tensor equal to `receiver` except that `positions` (a `slice` over the sequence axis) is copied from `donor`. Leave both inputs unchanged.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def patch_image_tokens(receiver: Tensor, donor: Tensor, positions: slice) -> Tensor:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    patched = receiver.clone()
    patched[:, positions] = donor[:, positions]
    return patched
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_patch_image_tokens(patch_image_tokens)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Clone the receiver first, then assign the donor's slice into the clone.

</details>

We report the **recovery** $R = \frac{m_{patch} - m_{corrupt}}{m_{clean} - m_{corrupt}}$ from Part 1, using the colour margins:
`clean` is the repaired model's margin, `corrupt` the base model's margin on the same shifted images, and `patch` the repaired model's margin after the overwrite. So $R=1$ means the repair survives and $R=0$ means the overwrite erased it.
Three conditions, on the same axes:

- **image positions from the base run**: the test;
- **image positions from a blank image**: a control that should erase more than the base run does, since a blank image has no information at all;
- **question positions from the base run**: the other place a repair could live.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

BLANK = np.full((1, 224, 224, 3), 235, dtype=np.uint8)
blank_feats = featurise(BLANK).expand(len(test_feats_shifted), -1, -1)  # the same blank image for every scene
resid_blank = layer_residuals(gpt2, projector, blank_feats, Q_an)
LAYERS = [0, 1, 2, 3, 4, 6, 8, 10, 12 - 1]


def patched_margin(lm, proj, donor, layer, positions):
    hook = (f"blocks.{layer}.hook_resid_pre", lambda act, hook: patch_image_tokens(act, donor[layer], positions))
    with t.no_grad():
        logits = forward_with_hooks(lm, proj, test_feats_shifted, Q_an, [hook])
    target = (Q_an["answers"][:, None] == CANDIDATES).float().argmax(-1)
    return logits.gather(1, target[:, None])[:, 0] - logits.scatter(1, target[:, None], float("-inf")).max(-1).values


m_corrupt = colour_margins(gpt2, projector, test_feats_shifted, Q_an).cpu().numpy()
recovery = {}
for name, lm, proj in [("projector LoRA", proj_lm, proj_adapted), ("language LoRA", lang_lm, lang_proj)]:
    m_clean = colour_margins(lm, proj, test_feats_shifted, Q_an).cpu().numpy()
    for condition, donor, positions in [("image <- base", resid_base, IMAGE_POSITIONS), ("image <- blank", resid_blank, IMAGE_POSITIONS), ("question <- base", resid_base, QUESTION_POSITIONS)]:
        recovery[(name, condition)] = [float(np.nanmean(margin_recovery(m_clean, m_corrupt, patched_margin(lm, proj, donor, layer, positions).cpu().numpy()))) for layer in LAYERS]
display(pd.DataFrame(recovery, index=[f"layer {l}" for l in LAYERS]).T.round(2))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">                                 layer 0  layer 1  layer 2  layer 3  layer 4  \
projector LoRA image &lt;- base        0.00    -0.02     0.19    -0.03    -0.20   
               image &lt;- blank      -5.74    -6.01    -5.71    -5.66    -5.66   
               question &lt;- base     1.00     1.18     0.78     1.01     1.37   
language LoRA  image &lt;- base        1.00     0.88     0.80     0.80     0.78   
               image &lt;- blank       1.49     1.18     1.37     1.40     1.54   
               question &lt;- base     1.00     0.88     0.77     0.54     0.56   

                                 layer 6  layer 8  layer 10  layer 11  
projector LoRA image &lt;- base        0.56     0.12     -0.39      1.04  
               image &lt;- blank      -5.50    -6.59     -4.42     -2.97  
               question &lt;- base    -1.96     0.14     -1.58     -0.12  
language LoRA  image &lt;- base        0.98     1.00      1.00      0.97  
               image &lt;- blank       1.63     1.67      1.90      1.67  
               question &lt;- base     0.33     0.24      0.13      0.01  </pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

The number is the margin recovery: 1 means the patched run is as good as the repaired model, 0 means it is as bad as the base model.
Overwriting the repaired model's image positions with the base model's removes the projector repair (values near 0 at most depths, with some noise at layers 6, 8 and 10 and a return to 1.04 at layer 11, where there's little left to do) but leaves the language repair alone (0.78 to 1.00 at every depth).
Overwriting the question positions does the opposite: at layer 0 nothing has changed yet (1.00), and by layer 11 the language repair is gone (0.01).
The language adapter wrote its repair into the question tokens, the projector adapter wrote it into the image tokens.
The blank-image rows are not on that scale, they use a donor that carries no image at all, so a large magnitude only says that removing the image hurts far more than un-repairing it.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The signature figure

Left: shifted-image accuracy against the cost to language, on the same axes for the base model, both repairs and both random adapters. Right: the relative residual change of each repair at image and question positions, layer by layer.

**Make a prediction first:** where will the two trained repairs sit on the left panel, and where will the two random adapters sit?

What you should see: two repairs that are equally good on the shifted camera but one a long way to the right (costing language), and random adapters of the same norm that stay near the base model's accuracy.
In the heatmaps, the repair that costs language changes the question positions, not the image positions.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

points = {
    "base": (0.0, acc_shifted),
    "projector LoRA": (rows[1]["text NLL change"], rows[1]["shifted acc"]),
    "language LoRA": (rows[2]["text NLL change"], rows[2]["shifted acc"]),
    "random projector": (rows[3]["text NLL change"], rows[3]["shifted acc"]),
    "random language": (rows[4]["text NLL change"], rows[4]["shifted acc"]),
}
fig = utils.plot_signature(points, shift, list(points))
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/vlm_lora_signature.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I read this figure?</summary>

On the left, both repairs sit high (0.98 and 0.92) but at different text costs: the projector adapter is on the vertical line at zero, the language adapter is far to the right at +0.55 nats.
The random adapters are the controls: the random projector sits exactly on the base model, and the random language adapter is also costly (+0.33) but sits at the base accuracy of about 0.3.
On the right, the two repairs change the residual stream in different places: the projector adapter changes the image positions at every depth, the language adapter leaves them alone at first and changes the question positions most (about as large as the residual itself around layer 6).

</details>

## Try it yourself

1. **A different learning rate.** Change `LR_SCALE` below and re-train the projector adapter. How small can the learning rate get before 300 steps stops being enough, and does a larger one break the repair or only speed it up?
2. **A different seed.** Change `SEED` and re-train. How much do the shifted accuracy and the text cost move from one initialisation to the next?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

LR_SCALE = 1.0  # editable: multiplies the learning rate of 3e-3
SEED = 3        # editable
try_lm, try_proj = make_projector_repair(r=1, seed=SEED)
train_loop(try_lm, try_proj, [p for p in try_proj.parameters() if p.requires_grad], train_feats_shifted, Q_train, ADAPTER_STEPS, LR * LR_SCALE, seed=SEED)
print(f"projector LoRA, learning rate x{LR_SCALE}, seed {SEED}: shifted accuracy {colour_accuracy(try_lm, try_proj, test_feats_shifted, Q_test):.3f}")
print(f"unshifted accuracy {colour_accuracy(try_lm, try_proj, test_feats, Q_test):.3f}, text-only NLL change {text_only_nll(try_lm, TEXT) - BASE_NLL:+.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output and interpretation</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">projector LoRA, learning rate x1.0, seed 3: shifted accuracy 0.987
unshifted accuracy 0.506, text-only NLL change +0.00</pre>

</details>

## Summary of 4️⃣

- The projector repair changes the image tokens from the first residual onward (relative change about 0.36 at layer 0, 0.54 at layer 12) and never touches the question tokens until the image information reaches them.
  The language repair leaves the image tokens alone at first and changes the question tokens most (up to 1.11 at layer 6).
- Removing each adapter's own direction undoes the repair (0.978 to 0.495 for the projector, 0.924 to 0.331 for the language adapter); a random direction barely does (0.976 and 0.819).
- Patching the base model's image tokens in removes the projector repair and not the language one; patching its question tokens in at depth removes the language repair. The same accuracy comes from two different mechanisms.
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
You've broken a VLM with a camera shift, repaired it twice, and traced where each repair acts. We ran five more experiments on the same model, each changing one thing, and haven't shown you any of them. Before you see them, predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you understand a system, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a failure.
It's the most useful thing that can happen in this lesson, because it marks where your picture of the model is too narrow.

**How it works.**

1. Each question shows its change as a diff against a call you ran in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result from this lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model would have said.

**Difficulty** says how far a question takes you from what you ran:

- **Easy** means something you built, used on a case it was designed for.
- **Medium** means one knob turned beyond the range you ran.
- **Hard** means a regime you never saw, or a number rather than a direction.

**Scoring.** An interval question gives full points for the right interval and nothing for any other; the ranking gives one point per pair you order correctly. The score is for you: it isn't saved or sent anywhere. Expect to get around half.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

## Q1. Rank 4 &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** A rank-1 adapter on the projector's first layer, trained for 300 steps on shifted images, brings shifted accuracy to 0.978.

**This question changes.** The rank. The adapter has four directions instead of one (`alpha` stays 8).

```diff
- repair_lm, repair_proj = make_projector_repair(r=1)
+ repair_lm, repair_proj = make_projector_repair(r=4)
```

**What is the shifted-image accuracy (mean over three seeds)?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.50 | 0.50 to 0.80 | 0.80 to 0.90 | 0.90 to 0.97 | 0.97 or above |

## Q2. Other layers &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** The language adapter sits on GPT-2's layers 0 to 5 and changes the loss on held-out text, with no image, by +0.55 nats per token.

**This question changes.** The layers: 6 to 11, the second half of GPT-2, instead of 0 to 5. Same rank, same steps.

```diff
- repair_lm, repair_proj = make_language_repair(layers=list(range(0, 6)))
+ repair_lm, repair_proj = make_language_repair(layers=list(range(6, 12)))
```

**What is the text-only NLL change (mean over three seeds)?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.10 | 0.10 to 0.25 | 0.25 to 0.45 | 0.45 to 0.70 | 0.70 or above |

## Q3. A repair that has to serve both cameras &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** Both repairs were trained only on shifted images, and both gave up the original camera. This question trains each on a **mixture**: half the training questions use the shifted camera and half the original camera.

**This question changes.** The training images.

```diff
- train_loop(repair_lm, repair_proj, params, train_feats_shifted, Q_train, ADAPTER_STEPS, LR)
+ train_loop(repair_lm, repair_proj, params, train_feats_mixed, Q_train_mixed, ADAPTER_STEPS, LR)
```

**Rank the accuracy on *shifted* held-out images (mean over three seeds) for A: the base model (no adapter), B: the projector adapter and C: the language adapter, both trained on the mixture.** Write the ranking from smallest to largest, for example `"A < B < C"`, and use `=` for two that differ by less than 0.03.

## Q4. Half a swap &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** A full red/blue swap takes the base model from 100.0% to 33.1% accuracy.

**This question changes.** The camera is only half-way swapped: every pixel becomes the average of its red and blue values (`mix=0.5`). Red and blue look identical to the model, and nothing else changes colour except through the red-blue average.

```diff
- test_feats_shifted = featurise(shift_camera(test_images))
+ test_feats_shifted = featurise(shift_camera(test_images, mix=0.5))
```

**What is the base model's accuracy (no adapter, single run)?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.20 | 0.20 to 0.45 | 0.45 to 0.70 | 0.70 to 0.90 | 0.90 or above |

## Q5. Fifty steps &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** The projector adapter trained for 300 steps reaches 0.978.

**This question changes.** The budget: 50 steps instead of 300. The one-cycle schedule shrinks to fit (a warm-up of 5 steps, then a decay).

```diff
- train_loop(repair_lm, repair_proj, params, train_feats_shifted, Q_train, 300, LR)
+ train_loop(repair_lm, repair_proj, params, train_feats_shifted, Q_train, 50, LR)
```

**What is the shifted-image accuracy (mean over three seeds)?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.20 | 0.20 to 0.28 | 0.28 to 0.60 | 0.60 to 0.85 | 0.85 or above |

## Your answers

Fill in the cell below, every answer and one sentence of reasoning for each, before you open any Reveal. Then run it, and the cell after it gives the key and your score.

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",  # e.g. "A < B < C", smallest to largest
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
from quiz import Interval, Quiz, Ranking, Word

quiz = Quiz(
    {
        "Q1": Interval("e", points=2),
        "Q2": Interval("c", points=3),
        "Q3": Ranking("A < C < B"),
        "Q4": Interval("b", points=3),
        "Q5": Interval("c", points=3),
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
<summary>Q1. Rank 4</summary>

**Answer.** e, 0.97 or above.

The shifted accuracy is 1.000, 1.000 and 1.000 on seeds 1, 2 and 3, against 0.978 for the lesson's rank-1 adapter. The repair is a fixed relabelling that rank 1 already expresses, as the toy in Part 1 showed.
A good mental model says that extra rank has nothing left to buy here, so the answer is at least as good as rank 1 and close to the ceiling, not a large gain.

</details>

<details>
<summary>Q2. Other layers</summary>

**Answer.** c, 0.25 to 0.45.

The text-only change is +0.412, +0.325 and +0.269 nats per token on seeds 1, 2 and 3 (mean +0.336), against +0.550 for layers 0 to 5. The same-size adapter in the second half costs about a third less.
A good model expects a cost that is smaller but not zero: a language adapter changes GPT-2's attention wherever it sits, and the random adapter in Part 3 already cost +0.333 in the first half.

</details>

<details>
<summary>Q3. A repair that has to serve both cameras</summary>

**Answer.** A &lt; C &lt; B.

Shifted accuracy is 0.331 for the base model, 0.791 for the language adapter (0.785, 0.783 and 0.805 on seeds 1 to 3) and 0.963 for the projector adapter (0.985, 0.971 and 0.931).
Training on both cameras costs the projector adapter 0.015 of shifted accuracy and the language adapter 0.133.
A good model says the projector update acts on image features and can treat the two cameras differently, while the language adapter acts after the image has been read and has to fix the answer from one shared update.

</details>

<details>
<summary>Q4. Half a swap</summary>

**Answer.** b, 0.20 to 0.45.

The base model's accuracy on the half-swapped camera is 0.336, against 0.331 for the full swap. Half a shift is not half the damage.
Red and blue now map to the same colour, which the model has never seen, so the model can't recover red and blue, and the other colours drift as well.
A good model doesn't scale the damage with the size of the shift: it asks what the vision tower does with an input it has never seen.

</details>

<details>
<summary>Q5. Fifty steps</summary>

**Answer.** c, 0.28 to 0.60.

The shifted accuracy is 0.333, 0.481 and 0.475 on seeds 1, 2 and 3 (mean 0.430), against 0.978 after 300 steps. The training curve in Part 3 shows the loss still above 1 at step 50, so most of the repair is learned late.
A good model expects a partial repair at one sixth of the budget, with seeds that differ: on seed 1 the repair hasn't started and the accuracy is that of the base model.

</details>

## The key runs

The cell below reruns every quiz experiment (three seeds each for the trained ones), checks the numbers against the key above, and draws them. It trains 15 small adapters and takes about 11 minutes on a GPU.

<details>
<summary>Help - how should I read this figure?</summary>

Each panel is one question.
For the interval questions, the grey lines are the interval edges (letters a to e above them), the big red dot is the mean over the seeds, small faded red dots are the individual seeds, and grey diamonds are the lesson's own reference runs.
The ranking panel shows the three accuracies, with the two repairs' seeds as faded dots.

</details>

**What this quiz tested.**

- **Q1** tested whether capacity matters for a repair that is a fixed relabelling: more rank, same steps.
- **Q2** tested where the language cost comes from: the layers that carry the image into the answer, or the others?
- **Q3** tested which site can serve two cameras at once, when each adapter has to repair one and keep the other.
- **Q4** tested what the model does with a shift it can't tell from a colour change.
- **Q5** tested how fast a rank-1 repair is learned.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def letter(value: float, edges: list[float]) -> str:
    return "abcde"[sum(value >= edge for edge in edges)]


EDGES = {"Q1": [0.5, 0.8, 0.9, 0.97], "Q2": [0.1, 0.25, 0.45, 0.7], "Q4": [0.2, 0.45, 0.7, 0.9], "Q5": [0.2, 0.28, 0.6, 0.85]}
SEEDS = (1, 2, 3)
key_start = time.time()


def trained(kind: str, *, seed: int, steps: int = ADAPTER_STEPS, feats=train_feats_shifted, Q=Q_train, **kwargs):
    """Train one fresh repair with one change, return (language model, projector)."""
    lm, proj = (make_projector_repair if kind == "projector" else make_language_repair)(seed=seed, **kwargs)
    params = [p for p in (proj if kind == "projector" else lm).parameters() if p.requires_grad]
    train_loop(lm, proj, params, feats, Q, steps, LR, seed=seed)
    return lm, proj


# Q3 trains on a mixture: half the questions use the original camera, half the shifted one.
train_feats_mixed = t.cat([train_feats, train_feats_shifted])
Q_train_mixed = dict(scene=t.cat([Q_train["scene"], Q_train["scene"] + len(train_feats)]), tokens=t.cat([Q_train["tokens"]] * 2),
                     lens=t.cat([Q_train["lens"]] * 2), answers=t.cat([Q_train["answers"]] * 2))
half_feats = featurise(shift_camera(test_images, mix=0.5))

per_seed = {
    "Q1": [colour_accuracy(*trained("projector", seed=s, r=4), test_feats_shifted, Q_test) for s in SEEDS],
    "Q2": [text_only_nll(trained("language", seed=s, layers=list(range(6, 12)))[0], TEXT) - BASE_NLL for s in SEEDS],
    "Q5": [colour_accuracy(*trained("projector", seed=s, steps=50), test_feats_shifted, Q_test) for s in SEEDS],
}
mixed = {"B": [], "C": []}
for s in SEEDS:
    mixed["B"].append(colour_accuracy(*trained("projector", seed=s, feats=train_feats_mixed, Q=Q_train_mixed), test_feats_shifted, Q_test))
    mixed["C"].append(colour_accuracy(*trained("language", seed=s, feats=train_feats_mixed, Q=Q_train_mixed), test_feats_shifted, Q_test))
q3_values = {"A": acc_shifted, "B": float(np.mean(mixed["B"])), "C": float(np.mean(mixed["C"]))}
q4_value = colour_accuracy(gpt2, projector, half_feats, Q_test)

q = {name: float(np.mean(values)) for name, values in per_seed.items()}
q["Q4"] = q4_value
per_seed["Q4"] = [q4_value]
for name in ["Q1", "Q2", "Q4", "Q5"]:
    print(f"{name}: mean {q[name]:.3f} -> {letter(q[name], EDGES[name])}   seeds: {', '.join(f'{v:.3f}' for v in per_seed[name])}")
    print("   seeds fall in:", [letter(check, EDGES[name]) for check in per_seed[name]])
    assert letter(q[name], EDGES[name]) == quiz.questions[name].key, name
ranking = Ranking.from_values(q3_values, eps=0.03)
print("Q3:", {k: round(v, 3) for k, v in q3_values.items()}, "->", ranking.key_text, "  mixed-trained seeds:", {k: [round(v, 3) for v in vs] for k, vs in mixed.items()})
assert ranking.key_text == quiz.questions["Q3"].key_text, "Q3"
print(f"(the key runs took {time.time() - key_start:.0f}s)")
if t.cuda.is_available():
    print(f"(peak GPU memory allocated by this notebook: {t.cuda.max_memory_allocated() / 2**30:.1f} GiB)")

REFERENCE = {"Q1": ("rank 1", rows[1]["shifted acc"]), "Q2": ("layers 0-5", rows[2]["text NLL change"]), "Q4": ("full swap", acc_shifted), "Q5": ("300 steps", rows[1]["shifted acc"])}
fig, axes = plt.subplots(1, 5, figsize=(19, 3.4), constrained_layout=True)
for ax, name in zip(axes, ["Q1", "Q2", "Q3", "Q4", "Q5"]):
    if name == "Q3":
        for k, label in enumerate(["A", "B", "C"]):
            if label != "A":
                ax.scatter([k] * len(mixed[label]), mixed[label], color="#c1121f", alpha=0.4, s=18)
            ax.scatter([k], [q3_values[label]], color="#c1121f", s=60)
        ax.set_xticks(range(3), ["A: base", "B: projector\nLoRA", "C: language\nLoRA"], fontsize=8)
        ax.set(title=f"Q3: {quiz.questions['Q3'].key_text}", ylabel="shifted accuracy", ylim=(-0.02, 1.02))
        continue
    edges, value = EDGES[name], q[name]
    label, ref = REFERENCE[name]
    values = [*per_seed[name], ref]
    span = max(max(values), edges[-1]) - min(min(values), edges[0])
    left, right = min(min(values), edges[0]) - 0.25 * span, max(max(values), edges[-1]) + 0.25 * span
    bounds = [left, *edges, right]
    for edge in edges:
        ax.axvline(edge, color="#adb5bd", lw=0.8)
    for i in range(5):
        ax.text((bounds[i] + bounds[i + 1]) / 2, 0.9, "abcde"[i], ha="center", color="#6c757d", fontsize=10)
    ax.plot([ref], [0.35], "D", color="#6c757d", ms=7)
    ax.annotate(label, (ref, 0.35), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8, color="#6c757d")
    for check in per_seed[name]:
        ax.plot([check], [0.6], "o", color="#c1121f", ms=6, alpha=0.4)
    ax.plot([value], [0.6], "o", color="#c1121f", ms=10)
    ax.set(title=f"{name}: {value:.3f} ({letter(value, edges)})", xlim=(left, right), ylim=(0, 1), yticks=[])
print("The written key matches these runs.")
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/vlm_lora_quiz_runs.png" width="1000">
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
## A LoRA on a real VLM

Qwen3-VL-2B-Instruct is the real VLM of 12.3's Part 5.
As an open exercise, repeat the experiment on it: rewire the camera the same way, measure the drop in a forced choice between colour words, and add a rank-1 LoRA either to its multimodal projector (the "merger") or to the attention of its first few language-model layers.
The same questions apply: does the repair work, what does it cost on text, and where does it act?
Real VLMs add complications (several vision-token injection points in Qwen3-VL's DeepStack, instruction tuning, a different tokeniser), so compare your numbers to this lesson's, don't expect them to match.

## What this lesson doesn't show

- **Synthetic scenes.** Every image is a few flat-coloured shapes on grey. A real photograph carries texture and context that a rank-1 projector update might or might not repair.
- **One shift.** A red/blue swap is a very clean, exactly linear change in pixel space; many real shifts (lighting, compression, a new sensor) aren't. We never test a partial mix of the two cameras, except in the quiz.
- **GPT-2 isn't instruction-tuned.** The language side here only reads a six-way forced choice. A chat model's language could be hurt, or protected, in ways this lesson can't see.
- **A forced choice, not free text.** We never let the model write an answer. A repair could change what the model says when it isn't choosing among six words.
- **A text check on 32 sentences.** The text-only NLL change is a coarse measure of "language is intact"; it doesn't test knowledge, reasoning or style.
- **One seed for the main runs.** The quiz's key runs show how much the numbers move between seeds.

## Further research

1. **Both at once.** Put one rank-1 adapter in each place and train them together. Do they share the repair, or does one take it all?
2. **Layer range.** The quiz asks about layers 6 to 11. Sweep every window of six layers and plot shifted accuracy and text cost against the window start.
3. **Merge the language adapter.** Merge it into GPT-2's weights as in 15.1. Does the text cost change, and is the merged model still a repair?
4. **Where does it stop working?** Train the projector adapter on a camera mix of 0.5 and test it on 1.0, and the other way round.

### Further reading

- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685): the method.
- [Visual Instruction Tuning](https://arxiv.org/abs/2304.08485) (LLaVA): the projector-between-encoder-and-LLM design this lesson adapts.
- [Cross-modal Information Flow in Multimodal Large Language Models](https://arxiv.org/abs/2411.18620) (Zhang et al.): where image information enters the answer in real VLMs.
- Return to 12.3 for the Mini VLM and to 15.1 for the factor and merge algebra.
'''
