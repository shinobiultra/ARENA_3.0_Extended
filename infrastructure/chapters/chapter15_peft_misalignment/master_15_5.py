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
“What colour is the circle?” Your Mini VLM sees a red circle, but a new camera sends blue first and red last.
Should you change the part that hands the picture to GPT-2, or teach GPT-2 to read the new signal? Could either fix work on both cameras and still leave a story about a fishing village alone?

We'll solve the swap by hand in a toy model, then try **low-rank adaptation (LoRA)** on the Mini VLM from 12.3.
It has a frozen SigLIP vision encoder, a small trainable projector and a frozen GPT-2 Small. The projector turns vision features into tokens.
GPT-2 reads those tokens alongside words, so a change to its attention can affect prompts that contain no pictures at all.

**In this section you will:**

- train a projector on the original camera and find out which colours a channel swap confuses
- fit rank-1 updates to the projector or to GPT-2 and compare each with random updates of the same size
- measure accuracy on both cameras and the cost of each repair on ordinary English
- trace how the repairs affect the image and question tokens, then test your explanation by replacing those tokens
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [12.1] CLIP and SigLIP from Scratch, [12.3] Build a Mini VLM on SigLIP and GPT-2, and [15.1] LoRA and DoRA from Scratch.

If you've seen the convention `x A B` in 2.4.1, watch the transposes. Here we write the weight as `W + (alpha/r) B A`, with output channels in the rows.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ A toy with two exact repairs

An 8×8 picture with a left and a right object, a camera that swaps red and blue, and a decoder small enough to write on paper.
We construct two exact rank-1 repairs, one on the projector and one in the language matrix, and ask which inputs could tell them apart.

> ##### Learning Objectives
>
> - Implement a low-rank update and a projector with an adapter, and read the update's norm and rank from its factors
> - Decode an answer from attended image tokens and a text state, and measure it with a signed margin
> - Derive a swap as a rank-1 update and test whether the same update works for text

### 2️⃣ Train the VLM, then shift the camera

You'll train the projector of 12.3's Mini VLM (the part that isn't pretrained), implement the camera shift, and measure how much accuracy it costs.

> ##### Learning Objectives
>
> - Implement a channel shift and check that it is its own inverse
> - Re-use 12.3's projector, forward pass and scenes, and train a projector with a GPU-resident loop
> - Measure a shift as a drop from a reference accuracy, and compare it with chance

### 3️⃣ Two rank-1 repairs

You'll fit rank-1 updates to both projector layers or to GPT-2's attention in layers 0 to 5. We'll give each repair the same number of steps on shifted images and compare what they fix and what they cost.

> ##### Learning Objectives
>
> - Implement adapters that leave the base model frozen and start as an exact no-op
> - Compare a projector adapter and a language adapter on shifted accuracy, unshifted accuracy and text-only loss
> - Use same-norm random adapters as the control

### 4️⃣ Where did each repair act?

You'll measure where each repair changes the residual stream, remove selected directions and patch image tokens between runs. We'll check each intervention against a control.

> ##### Learning Objectives
>
> - Measure a change in the residual stream at image positions and at text positions, layer by layer
> - Ablate a direction and patch image tokens, and normalise the effect as a recovery
> - Compare patching results from the original image, a blank image and the question, and check them against the actual answers

### 🎯 Held-out Quiz

Five experiments we ran on your Mini VLM and haven't shown you. You'll predict what happens when we change a setting, then compare your answers with the runs.

> ##### Learning Objectives
>
> - Predict what a change of rank, layer range, shift or budget does to a repair
> - Name the result your prediction rests on

### ☆ Bonus

Design a follow-up on Qwen3-VL-2B and ask which conclusions might carry over to photographs.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

Allow about 24 minutes on a CUDA GPU, including the quiz. The full run took 1,408 seconds. The GPU process peaked at 19,774 MiB (19.3 GiB). PyTorch reported a peak tensor allocation of 18.5 GiB.
You'll need weights for SigLIP-base and GPT-2 Small. We reuse the model code from 12.3 and train a fresh projector here.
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
from transformer_lens import TransformerBridge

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

Can you fix a picture by changing the reader? An image is an `(8, 8, 3)` RGB array. The top-left 4×4 block is one object and the top-right 4×4 block is another, each pure red `[1, 0, 0]` or pure blue `[0, 0, 1]`.
The bottom half is green background. A question is “left” or “right”. The answer vocabulary is exactly `[red, blue]`, in that order.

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
print("Left patch of the first scene, RGB then BGR:", normal_features[0, 0], features[0, 0])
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
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Left patch of the first scene, RGB then BGR: [1. 0. 0.] [0. 0. 1.]
images / features / queries: (32, 8, 8, 3) (32, 4, 3) (32, 2)
answer counts (red, blue): [16 16]</pre>

</details>

We enumerate every pair of object colours, both questions and four background levels: 32 examples, half of them "red" and half "blue", some where the same picture has different answers for different questions.
Look at the same two-colour picture with different questions. On the original camera a rule that always reads the left patch gets both questions right for matching objects and just one right for different objects.
That gives it 24/32 without ever looking at the question.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Two rank-1 repairs

Look at a swapped red pixel. To get back to red, we have to add to one coordinate and subtract from the other. A swapped blue pixel needs the reverse. Could one direction handle both?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - undo a swap on paper

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Let $S$ exchange channels 0 and 2 of a column vector $x=(r,g,b)^\top$. Write $S-I$ as one column times one row. Then find the change to $P$ that makes $(P+\Delta P)Sx=Px$.
Can you get the same answer by exchanging hidden coordinates 0 and 1 after pooling instead? Find a text state that separates those repairs.

<details><summary>Hint</summary>

Which scalar tells you both the sign and the size of the correction? Where does the text state enter the decoder?

</details>

<details><summary>Solution</summary>

Take $v=(1,0,-1)^\top$. Then $v^\top x=r-b$, and

$$
Sx-x=(b-r,0,r-b)^\top=-v(v^\top x).
$$

So $S=I-vv^\top$. Since $S^2=I$, use $P+\Delta P=PS$, giving $\Delta P=-(Pv)v^\top$. This is rank 1 even though the swap itself has full rank.

The hidden swap is $I-uu^\top$ with $u=Pv=(1,-1,0,0)^\top$. Because it is linear it can undo the swap after pooling. But it exchanges the text coordinates as well.
With no image and text state $(1,0,0,0)^\top$, the projector repair reads red and the hidden swap reads blue.

</details>

We'll implement both using the [LoRA](https://arxiv.org/abs/2106.09685) convention of 15.1. For a general rank budget $r$ the update is $\Delta W=\frac{\alpha}{r}BA$, with $A$ reading out $r$ numbers and $B$ writing them into output space.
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

Which two axes have length `r` and disappear in the product?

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

`tokens` is `(batch, patch, hidden)` and `attention` is `(batch, patch)`. Weight every token by its attention, sum over patches, add the text state, then apply `language_weight` and `unembed`.
Forgetting that the text state also goes through the language matrix would hide this lesson's side effect.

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

When the two reference margins are identical, could *any* fraction of their difference explain a patch? Handle those entries separately.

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

**How can copying one object give recovery 1.000 if the attention to it is only 0.9926?**

<details><summary>Answer</summary>

The denominator is the margin change from repairing **both** objects. Write $a$ for attention on the target and $b$ for attention on the distractor.
On a matching pair the recovery is $a/(a+b)$, on an opposite-colour pair it's $a/(a-b)$. The distractor hurts in the second case, so fixing just the target can beat fixing both.
The two cases occur equally often and average to $1/(1-e^{-12})$, about 1.000006. The displayed value hides both effects.

The background token is identical across the two runs, as are all the projected tokens for the language repair. Those zero recoveries are checks on the wiring.

</details>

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

A raw pixel swap is rank 1 away from the identity. Does it stay that simple after a vision encoder? We'll use the architecture from 12.3.
A frozen SigLIP-base turns a 224×224 image into 196 patch embeddings. A **projector** merges 2×2 blocks of patches and maps them into 49 image tokens in GPT-2's embedding space.
A frozen GPT-2 Small reads `[BOS] [image tokens] [question]` and predicts the next word.
We import 12.3's functions (`Projector`, `vlm_answer_logits`, the scene renderer and the question writer) rather than copy them, so there is one definition of the model.

Like the frozen-language run in 12.3, we train a fresh projector for 600 steps. Here we specialise in **colour only** (“What colour is the circle?”), whereas 12.3 trained on several question types.
The six colours are sampled symmetrically and independently of the shape, so guessing uniformly is right $1/6$ of the time in expectation. A finite sample can be imbalanced.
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
gpt2 = TransformerBridge.boot_transformers("gpt2", device=device, revision=REVISION)
gpt2.enable_compatibility_mode()
gpt2.eval().requires_grad_(False)
gpt2.tokenizer.pad_token = gpt2.tokenizer.eos_token  # prompts are right-padded with the end-of-text token
siglip = vlm_utils.load_siglip(device)
COLOURS = ANSWER_WORDS["colour"]
print("colours:", COLOURS)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We use the first 4,000 training seeds and all 1,000 held-out seeds from 12.3. Each scene has one to three coloured shapes on grey.
We ask about each object once, so a three-object scene contributes three times as much to question accuracy as a one-object scene.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

train_scenes = [vlm_utils.sample_scene(np.random.default_rng(seed)) for seed in range(100_000, 104_000)]
test_scenes = [vlm_utils.sample_scene(np.random.default_rng(seed)) for seed in range(200_000, 201_000)]
train_images = vlm_utils.render_scenes(train_scenes)
test_images = vlm_utils.render_scenes(test_scenes)
print("images:", train_images.shape, train_images.dtype)
print("One question and answer:", question_and_answer(test_scenes[0], "colour", 0))
print("RGB values before antialiasing and noise:", vlm_utils.COLOURS)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">images: (4000, 224, 224, 3) uint8
One question and answer: (' Question: What colour is the circle? Answer:', ' orange')
RGB values before antialiasing and noise: {'red': (215, 40, 40), 'green': (40, 160, 70), 'blue': (50, 80, 220), 'yellow': (240, 210, 40), 'purple': (150, 60, 190), 'orange': (245, 135, 30)}</pre>

</details>

## The camera shift

The new camera delivers BGR where the old one delivered RGB. We'll also want to blend a picture with its swapped version, using `(1 - mix) * image + mix * swapped`. The two endpoints are the old camera (`mix=0`) and the new one (`mix=1`).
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

Swap the red and blue channels of a `uint8` image array of shape `(n, H, W, 3)`, and blend with the original by `mix`. Green stays where it is.
Round to the nearest integer, with ties to even, then return a `uint8` array of the same shape. The full swap must undo itself on a second application. Leave the input unchanged and make sure the result can be passed to `torch.as_tensor`.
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
    if mix == 1.0:
        return swapped.copy()  # materialise positive strides without creating floating-point copies of all 4,000 scenes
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

Which axis contains channels? Take care with `uint8` arithmetic. Adding two bright pixels can overflow, and converting straight back to integers truncates a fractional result.
A reversed NumPy view has a negative stride, so materialise it before passing it to PyTorch. The full swap needs no floating-point arithmetic.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
SigLIP is frozen, so cache its output. With chunks of 250 images and inference batches of 128, it takes 40 vision forward passes per camera to encode the 5,000 scenes.
The fp16 features take about 1.2 GB per training set and 0.30 GB per held-out set. The 600 projector updates can now reuse those features without another vision pass.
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
print(f"per camera: train {tuple(train_feats.shape)}, held-out {tuple(test_feats.shape)}")
print(f"both cameras in {time.time() - start:.0f}s, {len(Q_train['scene'])} train and {len(Q_test['scene'])} held-out questions")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">per camera: train (4000, 196, 768), held-out (1000, 196, 768)
both cameras in 32s, 8435 train and 2118 held-out questions</pre>

</details>

## Train the projector

12.3's `vlm_answer_logits` is the forward pass: project the patch embeddings, build `[BOS, image tokens, question]`, run GPT-2 and read the logits at the last question token.
We wrap it in two helpers: a forced-choice accuracy over the six colour words, and a **margin** per question, the correct colour's logit minus the best other colour's, which we'll need in Part 4.
Training uses the full GPT-2 vocabulary in the cross-entropy loss. At evaluation we ask which of **six** colours has the largest logit. A model could get that choice right while putting very little probability on any of the six.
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

Evaluate the same weights on the same held-out scenes with both cameras.

**Make a prediction first:** after the swap, which true colours will still be the most common answer in their own row? Look at the actual RGB values above.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

acc_unshifted = colour_accuracy(gpt2, projector, test_feats, Q_test)
pred = colour_logits(gpt2, projector, test_feats_shifted, Q_test).argmax(-1).cpu().numpy()
truth = (Q_test["answers"][:, None] == CANDIDATES).float().argmax(-1).cpu().numpy()
acc_shifted = float(np.mean(pred == truth))
print(f"unshifted camera: {acc_unshifted:.1%}   shifted camera: {acc_shifted:.1%}   image-blind chance: {1 / 6:.1%}")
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
blue                  276      0     0       0       0     110
yellow                  0      0   339       0       1       0
purple                  0      0     0       0     355       0
orange                  0      0   319       0       0       0</pre>

</details>

**Did any colour actually stay the same?**

<details><summary>Answer</summary>

Read across a row. All 372 red objects are called blue. Of 386 blue objects, 276 are called red and 110 orange. All 319 orange objects and 339 of 340 yellow ones are called blue. The remaining yellow object is called purple.

Green and purple keep their **labels** in every case. But even before noise the green paint goes from $(40,160,70)$ to $(70,160,40)$, and purple from $(150,60,190)$ to $(190,60,150)$.
Every paint changes. The model tolerates some changes much better than others.

A fixed guess of blue would score $386/2118=18.2\%$ on these questions. The swapped model gets $346+355=701$ right. Its errors have much more structure than a uniform guess.

</details>

## Summary of 2️⃣

- The trained Mini VLM answers colour questions 100.0% right on held-out scenes with the original camera, against 16.7% for guessing.
- On those same questions a channel swap takes accuracy to 33.1%. Four true colours have **zero** correct answers. Could a low-rank adapter learn to separate them, even though several now get the same answer?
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

The model often gives the same answer to red, yellow and orange. That needn't mean SigLIP has lost the distinction. Let's see whether a low-rank update can exploit information the original decoder misses.

We replace a frozen weight $W$ by $W + \frac{\alpha}{r} B A$, with $B$ starting at zero so the adapted model begins as an exact copy of the base model.
In a VLM there are two natural homes for an adapter that should fix what the image looks like:

- **The projector**, an MLP of two linear layers that reads SigLIP's patch embeddings (3,072 numbers per merged block of four patches). Only image tokens ever pass through it. We give each of its two linear layers a rank-1 adapter.
- **GPT-2's attention**, layers 0 to 5, on the fused query, key and value projection (`c_attn` in Hugging Face's GPT-2). Every token passes through it, image tokens and text alike.

The rank budget is **one per adapted matrix**. We use `alpha = 8` everywhere.
TransformerLens keeps the query, key and value weights separate, so `AttnLoRA` below applies one adapter, with `B` of shape `(3 * 768, 1)`, to all three at once, through hooks. `LoRALinear` is the class from 15.1.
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

If you freeze the whole module *after* installing the new layers, which parameters can still learn?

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
Register the list on the PyTorch module behind the bridge (`model.original_model.lora = nn.ModuleList(...)`).
Check it appears in `model.parameters()` and return the list, which the bridge exposes as `model.lora`.
Afterwards only the adapters' parameters may require gradients, and with `B = 0` the language model's logits must be unchanged.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def add_language_lora(model: TransformerBridge, layers: list[int], r: int, alpha: float) -> nn.ModuleList:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    model.requires_grad_(False)
    model.original_model.lora = nn.ModuleList([AttnLoRA(model.blocks[layer].attn, r, alpha) for layer in layers])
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

A plain Python list won't register its modules as part of GPT-2. Check both the names and the shapes of the parameters that require gradients.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We build two repaired models, each from a fresh copy: a projector adapter on a copy of the trained projector (GPT-2 untouched), and a language adapter on a copy of GPT-2 (projector untouched).
The count of trainable parameters is small in both cases.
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

## Train both repairs for the same number of steps

Each repair samples the same 300 batches of 128 questions with replacement from 8,435 training questions. Both use a peak learning rate of 0.003.
This matches training examples and update counts. The language model has more trainable parameters in this comparison. We haven't optimised either learning rate separately.

**Make a prediction first:** which site will give the smaller average training loss over the final 50 steps?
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
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">projector adapter: 89s, final loss 0.067
language adapter:  64s, final loss 0.129</pre>

</details>

**Which repair finished lower?**

<details><summary>Answer</summary>

Over the final 50 steps the projector averaged 0.067 nats per training answer, the language adapter 0.129. We'll plot the trajectories below. To find out if either one helped on *new* images, we still need the held-out six-colour test.

</details>

Now ask what else changed. The text test contains 32 short English passages from `utils.HELD_OUT_TEXT`, cut to the same length and prefixed by BOS.
We score each next word piece given the previous ones. Its **negative log-likelihood** (NLL) is $-\log p$ in nats.
Halving the probability of a true token costs $\log 2$ extra nats, whether the probability started at 0.8 or 0.02. An unchanged average could hide gains on some tokens and losses on others.

Go deeper in [0.7 Foundations Toolkit, Part 1](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb).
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

Each row of `tokens`, shape `(batch, seq)`, starts with a BOS token. Return the mean negative log-likelihood in nats per token that `model` gives to `tokens[:, 1:]` given everything before each token.
Include every target, even vocabulary ID 0. Be careful about which position predicts which token.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def text_only_nll(model: TransformerBridge, tokens: Int[Tensor, "batch seq"]) -> float:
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

For `[BOS, The, village]`, which output scores “The”? Which output never gets used?

</details>

**Make a prediction first:** will the language adapter's extra text loss be smaller or larger than the cost of halving the probability of every true token?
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
base (no adapter)        0.331          1.000            0.000
projector LoRA           0.991          0.529            0.000
language LoRA            0.964          0.466            1.451</pre>

</details>

**Which changes follow from the wiring alone?**

<details><summary>Answer</summary>

The projector is bypassed on text, so its zero text cost is a check on the code. The language adapter added 1.451 nats per token on these 576 predictions, more than twice $\log 2$.
That multiplies perplexity by $e^{1.451}\approx4.27$. Individual tokens can still improve. Neither repair preserved the base model's accuracy with the original camera.

</details>

## The control: random adapters of the same norm

Could *any* disturbance of this size do the same thing? Match the Frobenius norm of $\frac{\alpha}{r}BA$ separately in each matrix. We'll print the first pair of norms at each site.
We initialise $A$ with seed 1, restart a generator at seed 1 for $B$, then rescale $B$. Two calls using the same seed can reuse some of the same numbers. We'll check that below.
Matching weight norms leaves open how strongly the update acts on the inputs we actually see.

**Make a prediction first:** could a random language update raise text loss even if it fails to repair the camera?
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
window_end = np.arange(20, len(proj_losses) + 1)
ax.plot(window_end, smooth(proj_losses), color="#1b7f79", label="projector LoRA")
ax.plot(window_end, smooth(lang_losses), color="#c1121f", label="language LoRA")
ax.set(xlabel="last step in window", ylabel="answer NLL (20-step mean, nats)", title="300 training steps at each site", yscale="log")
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">update norms (trained / random): [(10.22, 10.22), (9.792, 9.792)]
                       shifted acc  unshifted acc  text NLL change
name
base (no adapter)            0.331          1.000            0.000
projector LoRA               0.991          0.529            0.000
language LoRA                0.964          0.466            1.451
random projector LoRA        0.331          1.000            0.000
random language LoRA         0.267          0.606            0.464</pre>

</details>

**Which effect did the random language adapter reproduce?**

<details><summary>Answer</summary>

It raised text loss by 0.464 nats per token and left shifted accuracy at 0.267, below the base model's 0.331. A random update can make the text predictions worse without helping on the pictures.
Subtracting this one draw's cost from 1.451 wouldn't isolate the cost of learning a useful repair.

Both trained repairs score well on the new camera and poorly on the old one. The training curves also cross. An early lead in answer loss doesn't settle the choice.

</details>

### Does restarting the generator matter?

**Make a prediction first:** if the first 768 entries of $B$ repeat the first 768 entries of $A$ up to a positive scale, what cosine should we see after matching the product norm?

In this **post hoc check**, keep $A$ fixed, start $B$ from seed 2 and match the same product norm again. Compare the first adapter's common prefix at each site.
Cosine measures alignment and ignores length. Here we use it to detect repeated random numbers. The factors act on different spaces, so the cosine doesn't measure alignment between learned features.
See [0.7 Foundations Toolkit, Part 3](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) for more on cosine.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def factor_check(site, trained, fresh, lm, proj):
    def prefix_cosine():
        a, b = fresh[0].lora_A.flatten(), fresh[0].lora_B.flatten()
        n = min(len(a), len(b))
        return F.cosine_similarity(a[:n], b[:n], dim=0).item()

    saved = [m.lora_B.clone() for m in fresh]
    original = prefix_cosine()
    try:
        randomise_like(trained, fresh, seed=2)
        for old, new in zip(trained, fresh, strict=True):
            np.testing.assert_allclose(update_norm(new), update_norm(old), rtol=1e-5)
        return {**report(site, lm, proj), "cosine, seed 1": original, "cosine, seed 2": prefix_cosine()}
    finally:
        for module, initial in zip(fresh, saved, strict=True):
            module.lora_B.copy_(initial)


if MAIN:
    sensitivity = [
        factor_check("projector", lora_modules(proj_adapted), lora_modules(rand_proj), rand_proj_lm, rand_proj),
        factor_check("language", lora_modules(lang_lm), lora_modules(rand_lang_lm), rand_lang_lm, rand_lang_proj),
    ]
    display(pd.DataFrame(sensitivity).set_index("name").round(3))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">           shifted acc  unshifted acc  text NLL change  cosine, seed 1  \
name
projector        0.330          1.000            0.000             1.0
language         0.311          0.621            0.434             1.0

           cosine, seed 2
name
projector           0.019
language            0.019</pre>

</details>

**Did the same-seed draw give us independent factors?**

<details><summary>Answer</summary>

No. At both sites the first 768 entries have cosine 1.000 with seed 1. Multiplying $B$ by a positive constant preserves the cosine. Restarting $B$ at seed 2 gives 0.019 at both sites.

The first three columns use the new $B$. The random projector still scores near the base on shifted images (0.330). The random language update moves from 0.267 to 0.311 on shifted images and from +0.464 to +0.434 nats on text.
Neither draw repairs the camera. One repeat with $A$ held fixed can't tell us how typical those scores are, or how much the dependence itself mattered. For that, repeat both sampling schemes over many seeds.

</details>

## Summary of 3️⃣

- With 300 steps each, the projector repair reached 99.1% shifted accuracy with 5,376 trainable parameters and the language repair reached 96.4% with 18,432. The base scored 33.1%.
- Random updates matched the trained weight norms and reached only 33.1% and 26.7%. Changing the seed for the second factor left both well below the trained repairs.
- With the original camera the repairs scored 52.9% and 46.6%. On text the projector cost 0.000 nats per token and the language adapter +1.451.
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

The repairs often agree on the colour but differ on text. Does that mean one works only through image tokens, and the other only through words?
Every token has a residual stream, a 768-dimensional vector that each of GPT-2's 12 blocks adds to.
Our sequence is `[BOS] [49 image tokens] [question tokens]`, so there are three kinds of position: one BOS, the **image positions** (1 to 49) and the **question positions** after them, where the answer is read at the last one.

We run the base model and a repaired model on the *same shifted images* and subtract their residual streams.
`layer_residuals` returns the stream before block 0 (index 0, the embeddings plus positions) and after each block (indices 1 to 12), for 400 held-out questions.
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
    # A bridge can report a canonical hook name different from the alias we requested.
    def saver(name):
        def save(act, hook):
            saved[name] = act.detach().clone()

        return save

    hooks = [(name, saver(name)) for name in names]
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

An extra unit of change can be large in one layer and small in another. Divide each change by the length of the **base** vector at the same position, then give each position equal weight.
For example, changes of 1 and 2 on base norms of 2 and 8 give $(0.5+0.25)/2=0.375$. Pooling first gives $3/10$, which weights large base vectors more.

`resid_a` and `resid_b` have shape `(layer, batch, seq, d_model)`. For the nonempty slice `positions`, return one number per layer, the mean over the batch and selected positions of $\|a-b\|/\|b\|$. Here all base vectors are nonzero.
This measures how much the activations changed. Whether the change matters for the answer needs a separate experiment.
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

**Make a prediction first:** after six blocks, which adapter changes the question vectors more relative to their original size?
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
0                              0.446                    0.000
1                              0.458                    0.191
2                              0.459                    0.220
4                              0.424                    0.257
6                              0.447                    0.312
8                              0.471                    0.425
10                             0.501                    0.567
12                             0.539                    0.769

                language LoRA image  language LoRA question
residual index
0                             0.000                   0.000
1                             0.126                   0.515
2                             0.198                   0.816
4                             0.251                   0.904
6                             0.333                   1.216
8                             0.348                   1.043
10                            0.358                   0.926
12                            0.385                   0.936</pre>

</details>

**Does the language adapter leave the image positions untouched?**

<details><summary>Answer</summary>

No. At index 6 the language adapter's relative changes are 1.216 on question tokens and 0.333 on image tokens.
The projector starts with exactly zero change to the question, but reaches 0.312 there by index 6. A change can travel. To find out what the model uses, we'll need to intervene.

</details>

## Remove each adapter's direction

A rank-1 adapter reads one direction of its input, the row of `lora_A`. To test how much the repair depends on this direction we remove it from the input, $x \mapsto x-(x\cdot\hat d)\hat d$.
This silences the adapter's readout **and** changes what reaches the frozen weight. We'll therefore also remove the same direction from the base model and try random directions on the repaired model.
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

Remove the component of `x` (shape `(..., d)`) along the nonzero vector `direction` (shape `(d,)`, any length) and return the result without mutating either input. Components orthogonal to `direction` must be unchanged.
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

If you double the length of the direction you supply, should the output change?

</details>

For the projector we'll intervene at its **first** linear layer only, leaving the second adapter active. For GPT-2 we'll intervene at **all six** adapted attention layers.

**Make a prediction first:** which repair will have more shifted accuracy left after this intervention?

The table averages random removals for seeds 0 through 4. In a **post hoc check**, we'll replace seed 0, which we also used to initialise the adapters, with seed 5.
The sign of a direction cannot affect the projection, so compare absolute cosines. What would one unusually well-aligned draw do to the five-seed mean?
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
        handles.append(proj.mlp[0].register_forward_pre_hook(lambda m, args, d=d: (ablate_adapter_direction(args[0], d.to(args[0].dtype)),) + args[1:]))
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
    # Seed 0 was also used for the adapter's initial read directions. Keep its result visible.
    random_acc = [accuracy_with(lm, proj, random_like(own, seed)) for seed in range(6)]
    for seed in (0, 5):
        draw = random_like(own, seed)
        vectors = lambda ds: [ds["projector"]] if "projector" in ds else list(ds["language"].values())
        cosines = [abs(F.cosine_similarity(a, b, dim=0).item())
                   for a, b in zip(vectors(own), vectors(draw), strict=True)]
        print(name, "seed", seed, "absolute cosines with trained reads", np.round(cosines, 3),
              "accuracy", round(random_acc[seed], 3))
    print(name, "mean accuracy removing directions from seeds 1 through 5:", round(float(np.mean(random_acc[1:])), 3))
    ablation_rows.append({
        "repair": name,
        "repaired model": colour_accuracy(lm, proj, test_feats_shifted, Q_test),
        "own direction removed": accuracy_with(lm, proj, own),
        "random direction removed (mean of 5)": float(np.mean(random_acc[:5])),
        "same direction removed from base": accuracy_with(base_lm, base_proj, own),
    })
display(pd.DataFrame(ablation_rows).set_index("repair").round(3))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">projector LoRA seed 0 absolute cosines with trained reads [0.496] accuracy 0.988
projector LoRA seed 5 absolute cosines with trained reads [0.008] accuracy 0.991
projector LoRA mean accuracy removing directions from seeds 1 through 5: 0.991
language LoRA seed 0 absolute cosines with trained reads [0.872 0.923 0.936 0.811 0.811 0.75 ] accuracy 0.501
language LoRA seed 5 absolute cosines with trained reads [0.023 0.    0.01  0.07  0.039 0.04 ] accuracy 0.962
language LoRA mean accuracy removing directions from seeds 1 through 5: 0.957
                repaired model  own direction removed  \
repair
projector LoRA           0.991                  0.465
language LoRA            0.964                  0.331

                random direction removed (mean of 5)  \
repair
projector LoRA                                 0.990
language LoRA                                  0.865

                same direction removed from base
repair
projector LoRA                             0.331
language LoRA                              0.331</pre>

</details>

**Is the projector direction dispensable?**

<details><summary>Answer</summary>

Removing its first read direction drops shifted accuracy from 0.991 to 0.465, even though a second projector adapter is still active. The language intervention drops accuracy from 0.964 to 0.331.
With all six rank-1 reads silenced, the adapted path implements the same computation as the base model with those directions removed, up to rounding. Matching the ablated base is a sanity check.

Look at the six language directions from seed 0. They come from the same random stream as the **initial** reads and still have absolute cosines of 0.750 to 0.936 with the **trained** reads.
Removing them leaves accuracy at 0.501. Seed 5 has absolute cosines at most 0.070 and leaves 0.962.

Only one draw changes. Replacing seed 0 with seed 5 raises the language mean from 0.865 to 0.957. You can account for the difference with $(0.962-0.501)/5 \approx 0.092$.
The two means share seeds 1 through 4. Treating them as independent repeats would count those draws twice.

For the projector the absolute cosine falls from 0.496 to 0.008, but the two draws leave almost the same accuracy (0.988 and 0.991). The mean moves from 0.990 to 0.991.
Both comparisons still show a much bigger drop when we remove the learned directions. We can't rank individual directions across sites from an intervention on one projector layer versus six attention layers.

</details>

## Patch image tokens between runs

Now we'll test where the *effect* of a repair can be disrupted. [Zhang et al.](https://arxiv.org/abs/2411.18620) report in LLaVA that vision information reaches question tokens before the final prediction.
If our model works that way too, an image overwrite could be devastating early and harmless late. A late overwrite of the question tokens might still undo the repair.

We'll take a **repaired** run and replace selected positions just before block $\ell$ with states from the **base** model. The two runs see the same shifted scene and question.
Information already copied to unpatched positions can survive, and later layers may reconstruct information we've erased.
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

The tensors `receiver` and `donor` have shape `(batch, seq, d_model)`. Return a new tensor equal to `receiver` except that `positions` (a slice over the sequence axis) is copied from `donor`.
For instance, `slice(1, 5, 2)` copies positions 1 and 3. Leave both inputs unchanged.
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

Which tensor should supply every position *outside* the slice?

</details>

In Part 1 we copied a repair **into** a broken run. Here we'll try to take it **out**. We'll still call the repaired margins `clean` and the base margins `corrupt`. Both models see the swapped camera. For each question,

$$R=\frac{m_{patch}-m_{corrupt}}{m_{clean}-m_{corrupt}}.$$

A patch that reproduces the base margin gives 0. One that leaves the repaired margin alone gives 1. Try a case where the repair slightly *lowered* an already positive margin, say from 1 to 0.99.
A patch taking it to $-0.01$ loses the answer but scores $(-0.01-1)/(0.99-1)=101$. One such question can dominate a mean.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - does the repair survive the overwrite?

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

Write the comparison for one repair at one depth. You get two donors, `base` from the same scene and `blank` from a plain grey image with the same question.
Call `measure(donor, positions)` to run a patch and get a NumPy vector of margins, one per question, in the same order as `clean` and `corrupt`. The two slices are supplied separately.

Run each of these three conditions once and return a dictionary with these keys:

- `"image <- base"` tests the effect of replacing the repaired image tokens.
- `"image <- blank"` tests removing all scene-specific content at those positions.
- `"question <- base"` tests the competing account that the repair has reached the question.

Each value should be a pair `(mean_recovery, win_rate)`. Average the per-question recoveries over defined entries only, returning `np.nan` if none are defined.
For the second number, count a win only when the target beats *all* competitors, then divide by the number of questions, including zero-gap examples and ties.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def compare_patches(measure, base, blank, image_positions, question_positions, clean, corrupt):
    """Compare both patch sites and a blank image on the same questions."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    results = {}
    for name, donor, positions in [
        ("image <- base", base, image_positions),
        ("image <- blank", blank, image_positions),
        ("question <- base", base, question_positions),
    ]:
        margins = measure(donor, positions)
        recovery = margin_recovery(clean, corrupt, margins)
        mean_recovery = np.nanmean(recovery) if not np.isnan(recovery).all() else np.nan
        results[name] = (float(mean_recovery), float(np.mean(margins > 0)))
    return results
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_compare_patches(compare_patches)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

A question whose reference margins coincide can still be answered correctly after patching. Which of your two denominators should exclude it?

</details>

We added strict wins as a **post hoc check** on the mean recoveries. Both metrics use the same 54 patched forward passes (two repairs, nine depths and three conditions) on the first 400 held-out questions.
The base and repaired rows in the win-rate table use the same subset. Compare within that table before looking back at the 2,118-question scores.

**Make a prediction first:** at block 0, which donor could give a high average recovery while leaving the language adapter with no information about the scene?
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
recovery, wins = {}, {}
for name, lm, proj in [("projector LoRA", proj_lm, proj_adapted), ("language LoRA", lang_lm, lang_proj)]:
    m_clean = colour_margins(lm, proj, test_feats_shifted, Q_an).cpu().numpy()
    wins[name, "base (no patch)"] = [np.mean(m_corrupt > 0)] * len(LAYERS)
    wins[name, "repaired (no patch)"] = [np.mean(m_clean > 0)] * len(LAYERS)
    for layer in LAYERS:
        def measure(donor, positions, lm=lm, proj=proj, layer=layer):
            return patched_margin(lm, proj, donor, layer, positions).cpu().numpy()
        results = compare_patches(measure, resid_base, resid_blank, IMAGE_POSITIONS, QUESTION_POSITIONS, m_clean, m_corrupt)
        for condition, (fraction, rate) in results.items():
            recovery.setdefault((name, condition), []).append(fraction)
            wins.setdefault((name, condition), []).append(rate)
print("Mean margin recovery")
display(pd.DataFrame(recovery, index=[f"layer {l}" for l in LAYERS]).T.round(2))
print("Fraction of questions with strictly positive margin")
display(pd.DataFrame(wins, index=[f"layer {l}" for l in LAYERS]).T.round(3))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output for both patch measures</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Mean margin recovery
                                 layer 0  layer 1  layer 2  layer 3  layer 4  \
projector LoRA image &lt;- base        0.00     0.16     0.19     0.22     0.25
               image &lt;- blank       1.57     1.51     1.56     1.55     1.58
               question &lt;- base     1.00     0.96     0.93     0.92     0.92
language LoRA  image &lt;- base        1.00     0.99     1.07     1.11     1.00
               image &lt;- blank       2.71     2.57     2.41     2.26     2.40
               question &lt;- base     1.00     1.36     1.48     1.09     1.43

                                 layer 6  layer 8  layer 10  layer 11
projector LoRA image &lt;- base        0.28     0.30      0.34      0.47
               image &lt;- blank       1.65     1.58      1.32      1.26
               question &lt;- base     0.87     0.92      0.73      0.75
language LoRA  image &lt;- base        0.89     0.89      0.75      0.80
               image &lt;- blank       2.19     2.13      2.12      2.14
               question &lt;- base     0.97     0.62      0.36      0.35
Fraction of questions with strictly positive margin
                                    layer 0  layer 1  layer 2  layer 3  \
projector LoRA base (no patch)        0.322    0.322    0.322    0.322
               repaired (no patch)    0.992    0.992    0.992    0.992
               image &lt;- base          0.322    0.322    0.322    0.322
               image &lt;- blank         0.172    0.165    0.138    0.208
               question &lt;- base       0.992    0.988    0.990    0.985
language LoRA  base (no patch)        0.322    0.322    0.322    0.322
               repaired (no patch)    0.965    0.965    0.965    0.965
               image &lt;- base          0.965    0.948    0.752    0.705
               image &lt;- blank         0.155    0.215    0.235    0.270
               question &lt;- base       0.965    0.528    0.402    0.475

                                    layer 4  layer 6  layer 8  layer 10  \
projector LoRA base (no patch)        0.322    0.322    0.322     0.322
               repaired (no patch)    0.992    0.992    0.992     0.992
               image &lt;- base          0.322    0.322    0.322     0.322
               image &lt;- blank         0.272    0.265    0.258     0.372
               question &lt;- base       0.980    0.980    0.978     0.945
language LoRA  base (no patch)        0.322    0.322    0.322     0.322
               repaired (no patch)    0.965    0.965    0.965     0.965
               image &lt;- base          0.702    0.705    0.742     0.780
               image &lt;- blank         0.440    0.580    0.615     0.738
               question &lt;- base       0.472    0.328    0.330     0.322

                                    layer 11
projector LoRA base (no patch)         0.322
               repaired (no patch)     0.992
               image &lt;- base           0.372
               image &lt;- blank          0.602
               question &lt;- base        0.768
language LoRA  base (no patch)         0.322
               repaired (no patch)     0.965
               image &lt;- base           0.685
               image &lt;- blank          0.712
               question &lt;- base        0.322</pre>

</details>

**Does 2.71 mean that blanking the picture improved the language repair?**

<details><summary>Answer</summary>

No. Before block 0 only the image positions carry scene information. A blank image there leaves the model just the shape question and a fixed grey prefix. It can't distinguish a red circle from a blue one.

With the language repair, the blank patch gives mean recovery 2.71, but the fraction of strict wins drops from 0.965 to 0.155. With the projector repair the mean is 1.57 and wins drop from 0.992 to 0.172.
Both rates after blanking are close to the 1/6 expected for uniform guessing. A mean of signed ratios can exceed 1 even as most answers become wrong. We'd need the individual margins to tell which questions drive that mean.

At depth 0, copying image tokens from the base model undoes the projector update. Strict wins fall to the base rate of 0.322. For the language repair the input image tokens are already identical, so wins stay at 0.965.

Just before block 11 the language repair retains more strict wins after replacing image positions from the base (0.685) than after replacing question positions (0.322). Mean recovery is 0.80 versus 0.35.
For the projector the ordering reverses, with strict win rates of 0.372 and 0.768 respectively.
At that depth the blank image donor actually leaves **more** wins than the base image donor for both repairs (0.602 for the projector and 0.712 for language).
Earlier blocks could already have copied scene information to other positions. A late blank patch can't tell us how well the model would have done without seeing the image at all.

The question patch includes the final position, where we read the answer. Getting the base win rate back doesn't mean that exactly the same questions were won, or that we've isolated a unique route for visual information.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The signature figure

We've measured behaviour over all held-out questions and the change in each hidden vector over the first 400. Put them side by side. The two heat maps share a colour scale.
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
**Why can the projector change question states so much in the heat map and still cost exactly zero on text?**

<details><summary>Answer</summary>

The heat maps use questions **with an image**. GPT-2 can read from the image tokens, so a change to the projector can reach the question even with every GPT-2 weight frozen. In the text test there are no image tokens at all.

On the left, the projector repair reaches 0.991 with zero text cost. The language repair reaches 0.964 at +1.451 nats per token.
The triangles show the original seed-1 controls. The random projector overlaps the base at the plotted scale. The random language update costs +0.464 nats but gets only 0.267 shifted accuracy.
Both draws reuse random numbers across factors, as you saw in Part 3.
On the right, the projector changes image positions from the start. The language repair leaves its inputs unchanged and produces its largest relative change on the question around index 6, where the mean ratio exceeds 1.

</details>

## Try it yourself

1. **A different learning rate.** Change `LR_SCALE` below and re-train the projector adapter. How small can the learning rate get before 300 steps stops being enough, and does a larger one break the repair or only speed it up?
2. **A different seed.** Change `SEED` with the learning rate fixed. This changes both the initial factors and the order of the training questions. Do gains on the shifted camera come at the expense of the original camera?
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">projector LoRA, learning rate x1.0, seed 3: shifted accuracy 0.985
unshifted accuracy 0.536, text-only NLL change +0.00</pre>

</details>

## Summary of 4️⃣

- **Which repair would you deploy?** On shifted and original cameras respectively, the projector scores 99.1% and 52.9% with no change to text. The language repair scores 96.4% and 46.6%, with an extra 1.451 nats per text token.
- **Where does it act?** The heat maps show changes at both kinds of position. Removing learned read directions reduced shifted accuracy more than the random removals, but we targeted one projector layer and six attention layers.
- **What can we undo?** Swapping question states just before block 11 brings the language repair's strict win rate back to the base rate. The blank donor at block 0 shows why a high mean recovery needs a check against the answers.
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
The five predictions below use your trained Mini VLM. As in Stanford's [Deep Learning Alchemy](https://deep-learning-alchemy.github.io/), commit to predictions before running the comparisons.

We start each repair from the same base projector. In every new training condition, adapter seeds **1, 2 and 3** change both initialisation and minibatches.
Predict the **mean** across those seeds. All colour scores use the same 2,118 held-out questions. The half swap needs no training.

**Which reference should you use?** Q1 and Q5 use a fixed **0.978** from an earlier seed-0 run of Part 3. The run shown above reached **0.991** with that seed. Use 0.978 in both formulas so that your scale stays the same across runs.
The single-seed comparisons are descriptive. They don't pair each new seed with a matching run from Part 3.

Write one sentence per answer naming the lesson result you're using. An interval earns all its points for the right choice, zero otherwise. The ranking earns one point per correctly ordered pair. Scoring is local.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

## Q1. Rank 4 &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** After 300 steps with rank 1 on **both** projector layers, shifted accuracy was close to perfect. The fixed 0.978 reference leaves 22 mistakes per thousand questions.

**This question changes.** Use four directions per matrix. Keep `alpha=8`, so the factor $\alpha/r$ changes too.

```diff
- proj_lm, proj_adapted = make_projector_repair(r=1)
+ proj_lm, proj_adapted = make_projector_repair(r=4)
```

**What fraction of that remaining error disappears?** For mean shifted accuracy $a_4$, predict $(a_4-0.978)/(1-0.978)$. Treat 0.978 as the fixed reference. For example, 0.989 would halve the error.

| a | b | c | d | e |
|---|---|---|---|---|
| below 0 | 0 to 0.25 | 0.25 to 0.50 | 0.50 to 0.75 | 0.75 or above |

## Q2. Other layers &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** The language repair on layers 0 to 5 added 1.451 nats per token on our text sample. A random update of the same size added 0.464.

**This question changes.** Move the six attention updates to the second half of GPT-2. Keep the rank and training schedule.

```diff
- lang_lm, lang_proj = make_language_repair(layers=list(range(0, 6)))
+ lang_lm, lang_proj = make_language_repair(layers=list(range(6, 12)))
```

**What is the mean change in text-only NLL relative to unadapted GPT-2, in nats per token?** A positive value means the predictions got worse.

| a | b | c | d | e |
|---|---|---|---|---|
| below 0 | 0 to 0.20 | 0.20 to 0.50 | 0.50 to 0.75 | 0.75 or above |

## Q3. Training with both cameras &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** Training on the swapped camera hurt both repairs on the original camera.

**This question changes.** Put **both versions of every training question** in the sampling pool. Each draw is equally likely to use either camera. Both repairs still get 300 steps, without a camera label.

```diff
- train_loop(lm, proj, params, train_feats_shifted, Q_train, ADAPTER_STEPS, LR)
+ train_loop(lm, proj, params, train_feats_mixed, Q_train_mixed, ADAPTER_STEPS, LR)
```

**Rank accuracy on the shifted camera only.** Compare A (the fixed base), B (mean for the mixed-training projector repair) and C (mean for the mixed-training language repair).
Write the order from smallest to largest, using `=` for differences **at most 0.03**, and `<` otherwise.

## Q4. Half a swap &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** The base model scored 1.000 with the original camera and 0.331 with the swapped one. Linear interpolation of those accuracies predicts about 0.666 halfway.

**This question changes.** Average each pixel with its swapped version. The green channel stays fixed. Use the actual palette from Part 2.

```diff
- test_feats_shifted = featurise(shift_camera(test_images))
+ test_feats_shifted = featurise(shift_camera(test_images, mix=0.5))
```

**How far above or below the interpolation is the base model?** Predict the signed difference $100[a_{0.5}-(a_0+a_1)/2]$ in percentage points, where $a_m$ denotes accuracy with `mix=m`.

| a | b | c | d | e |
|---|---|---|---|---|
| below −20 | −20 to −5 | −5 to 5 | 5 to 20 | 20 or above |

## Q5. Fifty steps &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** Our rank-1 projector repair trained for 300 steps. Use the same fixed 97.8% shifted accuracy reference as in Q1. The unadapted model scored 33.1%.

**This question changes.** Shrink the whole one-cycle schedule to 50 steps, including five warm-up steps. The learning rate still peaks at 0.003.

```diff
- train_loop(lm, proj, params, train_feats_shifted, Q_train, 300, LR)
+ train_loop(lm, proj, params, train_feats_shifted, Q_train, 50, LR)
```

**How far below the 300-step reference is the shorter run, in percentage points?** Predict $100(0.978-a_{50})$, where $a_{50}$ is the three-seed mean accuracy. A loss of 30 points would mean 67.8% accuracy.

| a | b | c | d | e |
|---|---|---|---|---|
| below 5 | 5 to 20 | 20 to 40 | 40 to 70 | 70 or above |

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
from quiz import Interval, Quiz, Ranking

quiz = Quiz(
    {
        "Q1": Interval("e", points=2),
        "Q2": Interval("c", points=3),
        "Q3": Ranking("A < C < B"),
        "Q4": Interval("a", points=3),
        "Q5": Interval("d", points=3),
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

**Answer.** e. Shifted accuracy was 1.000 for each of seeds 1, 2 and 3. At the reported precision, that's a 1.000 reduction as a fraction of the errors at 0.978.

**Mental model.** The last few mistakes can disappear even when the change in overall accuracy looks small. Part 1 only proves rank 1 is sufficient on the raw toy features.
Here the projector acts on nonlinear SigLIP features, with two trainable updates separated by a GELU.

If you chose b because the toy had an exact solution, ask whether the same linear swap still describes the transformation at the input to this projector. The runs also change the LoRA scale and seeds, so they don't isolate capacity.

</details>

<details>
<summary>Q2. Other layers</summary>

**Answer.** c. The text costs were +0.443, +0.162 and +0.410 nats per token for seeds 1, 2 and 3. The mean was +0.338, compared with +1.451 in Part 3.
Seed 2 alone lands in b. As a sensitivity check, leave out any one seed and average the other two. Those means range from +0.286 to +0.426, all in c.

**Mental model.** Late attention still processes every text token. The random update in Part 3 already showed a text cost without a successful camera repair.
Here the late runs cost less than the single early run. We didn't measure their image accuracy, and the seeds differ, so we can't say moving the adapter later gives a cheaper repair of the same quality.

If you chose e by copying +1.451, remember that the same number of parameters can meet very different hidden states in the two halves of GPT-2.

</details>

<details>
<summary>Q3. Training with both cameras</summary>

**Answer.** A &lt; C &lt; B. On the shifted camera the base scored 0.331. The language repair scored 0.845, 0.805 and 0.802 (mean 0.817).
The projector repair scored 0.974, 0.975 and 0.928 (mean 0.959). Both lists are in seed order 1, 2, 3.

**Mental model.** The projector gets to see the image features before they enter the shared network. The Part 3 ordering survived mixed training.
We don't know if either repair learned to identify the camera. We would also need accuracy on the original camera to claim it can serve both.

If you tied the two repairs, compare their 0.142 gap with the tie threshold of 0.03.
Against the single shifted-only run for each site, the mixed-training means are about 3.2 and 14.7 percentage points lower for projector and language repairs respectively.

</details>

<details>
<summary>Q4. Half a swap</summary>

**Answer.** a. The fixed base scored 717/2,118 (0.339) on the half swap, **32.696 percentage points below** the interpolation. It was close to the full swap's 701/2,118 (0.331).

**Mental model.** Averaging destroys the difference between the red and blue channels **within each pixel**. But Part 2's red and blue paints start at $(215,40,40)$ and $(50,80,220)$.
They become $(128,40,128)$ and $(135,80,135)$ before noise. The model still has information that could distinguish them. Its low accuracy measures what it did with that information.

If you reused the full-swap accuracy, you landed in the right interval. The two accuracies differ by only 0.76 percentage points. We haven't shown that the same questions were answered correctly.

If you chose c, interpolation would be justified in expectation if we chose a camera by a fair coin flip for each question. Averaging the pixels sends a different input through a nonlinear encoder and a six-way decision.

</details>

<details>
<summary>Q5. Fifty steps</summary>

**Answer.** d. Shifted accuracies were 0.411, 0.541 and 0.394 for seeds 1, 2 and 3 (mean 0.448). The mean was **52.962 percentage points** below the fixed 0.978 reference.

**Mental model.** Part 3's loss curve shows substantial learning after the first 50 steps. Using the unrepaired model throughout predicts a 64.7-point loss, also in d.
That prediction misses gains over the base of about 8, 21 and 6 percentage points across the three seeds. Even an average gain of nearly 12 points is compatible with the same interval as no gain at all.

If you chose a because training loss was already falling, remember that the curve tracks full-vocabulary loss during a longer schedule. It can't read off held-out six-way accuracy at a different learning rate.

</details>

## Try it yourself - reproduce one result

Run the key cell below, then recover Q4 from the saved features. Change `mix` in the palette check to see which colour cues survive.

```python
mix = 0.5
paints = np.array(list(vlm_utils.COLOURS.values()), dtype=np.uint8)[None, None]
print(shift_camera(paints, mix)[0, 0])
half_acc = colour_accuracy(gpt2, projector, half_feats, Q_test)
print(half_acc, 100 * (half_acc - (acc_unshifted + acc_shifted) / 2))
```

## The key runs

The next cell trains 15 adapters and reuses the same base projector throughout. The key runs took 828 seconds (about 14 minutes) on our GPU.

<details>
<summary>Help - how should I read this figure?</summary>

The interval panels show the quantity being scored. Q1 uses the fraction of reference errors removed, Q2 uses extra nats per token, and Q4 and Q5 use percentage points.
The diamond gives a comparison, the large circle the result, and the smaller dots the three training seeds from top to bottom. In Q2 one small dot falls in b while the mean falls in c.
Q1 and Q5 put the fixed 0.978 reference at zero. Q4 has just the fixed base model. In Q3 the vertical axis is shifted accuracy and the seeds run from left to right within each repair.

</details>

**What this quiz tested**

- Q1 asks how much room is left to improve when accuracy is already high.
- Q2 moves a shared update to another depth and measures its effect on text.
- Q3 tests which repair keeps its shifted accuracy when it sees both cameras.
- Q4 tests a linear prediction at the most ambiguous point of the channel mix.
- Q5 separates improving training loss from answering new questions correctly.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def letter(value: float, edges: list[float]) -> str:
    return "abcde"[sum(value >= edge for edge in edges)]


EDGES = {
    "Q1": [0.0, 0.25, 0.5, 0.75],
    "Q2": [0.0, 0.2, 0.5, 0.75],
    "Q4": [-20, -5, 5, 20],
    "Q5": [5, 20, 40, 70],
}
RANK_ONE_REFERENCE = 0.978  # fixed, rounded Part 3 reference used in the questions
SEEDS = (1, 2, 3)
key_start = time.time()


def trained(kind: str, *, seed: int, steps: int = ADAPTER_STEPS, feats=train_feats_shifted, Q=Q_train, **kwargs):
    """Train one fresh repair with one change, return (language model, projector)."""
    lm, proj = (make_projector_repair if kind == "projector" else make_language_repair)(seed=seed, **kwargs)
    params = [p for p in (proj if kind == "projector" else lm).parameters() if p.requires_grad]
    train_loop(lm, proj, params, feats, Q, steps, LR, seed=seed)
    return lm, proj


# Q3 samples each training question with both cameras in the pool.
train_feats_mixed = t.cat([train_feats, train_feats_shifted])
Q_train_mixed = dict(scene=t.cat([Q_train["scene"], Q_train["scene"] + len(train_feats)]), tokens=t.cat([Q_train["tokens"]] * 2),
                     lens=t.cat([Q_train["lens"]] * 2), answers=t.cat([Q_train["answers"]] * 2))
half_feats = featurise(shift_camera(test_images, mix=0.5))

raw = {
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

raw["Q4"] = [q4_value]
midpoint = (acc_unshifted + acc_shifted) / 2
per_seed = {
    "Q1": [(a - RANK_ONE_REFERENCE) / (1 - RANK_ONE_REFERENCE) for a in raw["Q1"]],
    "Q2": raw["Q2"],
    "Q4": [100 * (q4_value - midpoint)],
    "Q5": [100 * (RANK_ONE_REFERENCE - a) for a in raw["Q5"]],
}
q = {name: float(np.mean(values)) for name, values in per_seed.items()}
for name in ["Q1", "Q2", "Q4", "Q5"]:
    units = "text NLL change" if name == "Q2" else "shifted accuracy"
    print(f"{name} {units}: {np.mean(raw[name]):.3f}   runs: {', '.join(f'{v:.6f}' for v in raw[name])}")
    print(f"   scored: {q[name]:.3f} -> {letter(q[name], EDGES[name])}   runs:", [letter(v, EDGES[name]) for v in per_seed[name]])
    assert letter(q[name], EDGES[name]) == quiz.questions[name].key, name
ranking = Ranking.from_values(q3_values, eps=0.03)
print("Q3:", {k: round(v, 3) for k, v in q3_values.items()}, "->", ranking.key_text, "  mixed-trained seeds:", {k: [round(v, 3) for v in vs] for k, vs in mixed.items()})
assert ranking.key_text == quiz.questions["Q3"].key_text, "Q3"
print(f"(the key runs took {time.time() - key_start:.0f}s)")
if t.cuda.is_available():
    print(f"(peak GPU memory allocated by this notebook: {t.cuda.max_memory_allocated() / 2**30:.1f} GiB)")

REFERENCE = {
    "Q1": ("rank 1", 0.0, "fraction of errors removed"),
    "Q2": ("layers 0–5", rows[2]["text NLL change"], "extra nats per token"),
    "Q4": ("linear prediction", 0.0, "difference (percentage points)"),
    "Q5": ("300 steps", 0.0, "loss (percentage points)"),
}
fig, axes = plt.subplots(1, 5, figsize=(18, 3.6), constrained_layout=True)
for ax, name in zip(axes, ["Q1", "Q2", "Q3", "Q4", "Q5"]):
    if name == "Q3":
        for k, label in enumerate(["A", "B", "C"]):
            if label != "A":
                ax.scatter(k + np.array([-0.15, 0, 0.15]), mixed[label], color="#c1121f", alpha=0.5, s=22)
            ax.scatter([k], [q3_values[label]], color="#c1121f", s=65)
        ax.set_xticks(range(3), ["A: base", "B: projector", "C: language"], fontsize=8)
        ax.set(title=f"Q3: {ranking.key_text}", xlabel="repair", ylabel="shifted accuracy", ylim=(-0.02, 1.06))
        continue
    edges, value = EDGES[name], q[name]
    label, ref, units = REFERENCE[name]
    values = [*per_seed[name], ref, *edges]
    span = max(values) - min(values)
    left, right = min(values) - 0.20 * span, max(values) + 0.20 * span
    bounds = [left, *edges, right]
    for edge in edges:
        ax.axvline(edge, color="#adb5bd", lw=0.8)
    for i in range(5):
        ax.text((bounds[i] + bounds[i + 1]) / 2, 0.90, "abcde"[i], ha="center", color="#45515a", fontsize=10)
    ax.plot([ref], [0.24], "D", color="#5e6871", ms=7)
    ax.annotate(label, (ref, 0.24), xytext=(0, -16), textcoords="offset points", ha="center", fontsize=8)
    if name != "Q4":
        ax.scatter(per_seed[name], [0.69, 0.61, 0.53], color="#c1121f", s=30, alpha=0.5)
    ax.plot([value], [0.41], "o", color="#c1121f", ms=10)
    ax.set_xticks(edges)
    ax.set(title=f"{name}: {value:.3f} ({letter(value, edges)})", xlabel=units, xlim=(left, right), ylim=(0, 1), yticks=[])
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
As an open exercise, repeat the experiment on it: rewire the camera the same way, measure the drop in a forced choice between colour words, and add a rank-1 LoRA either to its multimodal
projector (the "merger") or to the attention of its first few language-model layers.
Use the same held-out scenes and ask the same three questions. Does the repair work, what does it cost on text, and where does it act?
Real VLMs add complications (several vision-token injection points in Qwen3-VL's DeepStack, instruction tuning, a different tokeniser), so compare your numbers to this lesson's, don't expect them to match.

## What this lesson doesn't show

- **Synthetic scenes.** Every image is a few flat-coloured shapes on grey. A real photograph carries texture and context that a rank-1 projector update might or might not repair.
- **One shift.** A red/blue swap is a very clean, exactly linear change in pixel space; many real shifts (lighting, compression, a new sensor) aren't. We never test a partial mix of the two cameras, except in the quiz.
- **GPT-2 isn't instruction-tuned.** The language side here only reads a six-way forced choice. A chat model's language could be hurt, or protected, in ways this lesson can't see.
- **A forced choice, not free text.** We never let the model write an answer. A repair could change what the model says when it isn't choosing among six words.
- **A text check on 32 sentences.** The text-only NLL change is a coarse measure of "language is intact"; it doesn't test knowledge, reasoning or style.
- **One seed for the main runs.** Changing the seeds in the quiz varies adapters and question batches. It gives no estimate of variation across freshly trained base projectors or new sets of scenes.
- **Averages of ratios.** Save the signed margin changes from the base and from the repair for each question. Count negative, zero and near-zero denominators separately, and check how often the winning colour changes.
  Which examples drive the mean? A strict win rate alone can't tell you whether the same examples changed their answers.

## Further research

1. **Both at once.** Put one rank-1 adapter in each place and train them together. Do they share the repair, or does one take it all?
2. **Layer range.** The quiz asks about layers 6 to 11. Sweep every window of six layers and plot shifted accuracy and text cost against the window start.
3. **Merge the language adapter.** Merge it into GPT-2's weights as in 15.1. Does the text cost change, and is the merged model still a repair?
4. **What reaches the question?** [Zhang et al.](https://arxiv.org/abs/2411.18620) report early transfer of general image information and later transfer of object-specific information in LLaVA.
   Replace the tokens for the queried object or an equally sized distractor. Would the two overwrites first diverge at the same depth as a blank-image patch?
5. **Where does it stop working?** Train the projector adapter on a camera mix of 0.5 and test it on 1.0, and the other way round.

### Further reading

- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685): the method.
- [Visual Instruction Tuning](https://arxiv.org/abs/2304.08485) (LLaVA): the projector-between-encoder-and-LLM design this lesson adapts.
- [Cross-modal Information Flow in Multimodal Large Language Models](https://arxiv.org/abs/2411.18620) (Zhang et al.): where image information enters the answer in real VLMs.
- Return to 12.3 for the Mini VLM and to 15.1 for the factor and merge algebra.
'''
