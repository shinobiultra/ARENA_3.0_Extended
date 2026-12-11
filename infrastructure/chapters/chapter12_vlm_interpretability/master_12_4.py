# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "The Token Contract", "icon": "1-circle-fill", "subtitle": "(20%)"},
    {"title": "Where Visual Information Flows", "icon": "2-circle-fill", "subtitle": "(25%)"},
    {"title": "Patch the Whole Question, Not Just Its Answer", "icon": "3-circle-fill", "subtitle": "(25%)"},
    {"title": "Reading Visual Tokens", "icon": "4-circle-fill", "subtitle": "(30%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": ""},
    {"title": "Bonus", "icon": "star", "subtitle": ""},
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [12.4] Visual Token Flow in Real VLMs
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
Show a vision-language model a picture with a red shape in the top-left corner and a blue one in the bottom-right, and
ask *"What colour is the shape in the top left of the image?"*. It says "Red". Somewhere between the image tokens and
the word "Red", the colour had to travel: from the image tokens that cover the shape, into the text positions of the
question, and finally to the last position, where the model writes its answer.

Now recolour the shape to green, and try to put "red" back by copying activations from the red run into the green
run. Should you copy the last position, where the answer is written? Or every image position, where the colour
started? The answer depends on the layer, and the layer where it switches tells you when the image stopped mattering.

You'll measure this on Qwen2.5-VL-3B. If you stop every text position from reading the image tokens from layer
⟦KO_LAYER⟧ onwards, the model still answers the colour question as well as with nothing blocked; block from any earlier layer and
it gets worse. And at layer ⟦CROSS_LAYER⟧, copying every image position from the red run puts back ⟦IMG_REC⟧ of the answer,
while copying the last position puts back ⟦LAST_REC⟧. The colour has left the image tokens, but it hasn't reached the
answer yet: it's sitting in the question.

**In this section you will:**

- write one adapter that finds the image tokens, the decoder layers and the LM head in any of four VLM families;
- block image tokens from the question, layer by layer, and find where the image stops mattering;
- compare patching every image position with patching only the last position;
- read visual tokens with the logit lens, a contextual phrase lens and a VLM Patchscope;
- test "visual heads" against layer-matched random heads.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [12.1] CLIP and SigLIP from Scratch, [12.3] Build a Mini VLM on SigLIP and GPT-2, [7.1] Logit Lens, Tuned Lens and Patchscopes, [1.4.1] Indirect Object Identification.

[8.1] Activation Patching Refresher is a short recap of the patching metric we use in Part 3, if [1.4.1] was a while ago.

**Setup:** ⟦SETUP⟧
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ The Token Contract

A patch is only defined once you know three things: which *boundary* (the output of which layer), which *positions*
(which image tokens cover the object?) and which *donor* (the run you copy from). You'll warm up on a four-patch
organism where every answer can be worked out by hand, then write the adapter that answers those questions for real
VLMs, and check its image-token count against each processor's grid.

> ##### Learning Objectives
>
> - Implement full-sequence and position-set patching on an organism with a known route
> - Write an adapter that finds the language model's layers, final norm and LM head in any VLM
> - Map an object's pixels to the image tokens that cover it, and validate the layout against the processor

### 2️⃣ Where Visual Information Flows

You'll stop the text positions from reading the image tokens, from layer $L$ to the end, and plot the answer's accuracy
against $L$. Three controls go on the same axes: blocking the same number of background tokens, a shuffled image, and
no image at all.

> ##### Learning Objectives
>
> - Implement attention knockout as an edit of the attention pattern, and apply it to a window of layers
> - Find the layer after which the image no longer matters, with background and text-only controls
> - Understand why "knockout changes nothing" and "the information isn't there" are different claims

### 3️⃣ Patch the Whole Question, Not Just Its Answer

You'll patch counterfactual image pairs (one shape recoloured) layer by layer, at every image position, at the object's
positions, at the question, and at the last position. The four curves, with the knockout curve and the controls, make
this section's main figure, for Qwen2.5-VL with LLaVA-OneVision drawn on the same axes.

> ##### Learning Objectives
>
> - Implement a layer-by-position patching sweep on a real VLM
> - See information move from the image tokens to the question and then to the answer
> - Understand why a failed last-position patch does not mean the image wasn't used

### 4️⃣ Reading Visual Tokens

You'll decode image tokens of COCO photos with three readers: the logit lens, a contextual phrase lens built from the
model's own text, and a VLM Patchscope. You'll score them by whether a top word names the object under the token, with
norm-matched random states, shuffled labels and background tokens as controls. Then two causal checks: blocking the
object's tokens, and "visual heads" against layer-matched random heads.

> ##### Learning Objectives
>
> - Implement three ways to read a visual token, scored on the same 80 candidate words
> - Use controls to tell a reader that finds the object from one that finds anything
> - Understand why a token that reads as "dog" is not evidence that the answer uses it

### 🎯 Held-out Quiz

Five questions about runs you haven't seen: LLaVA-OneVision's knockout curve, a question about position instead of
colour, the three readers at a middle layer, a two-object COCO photo, and ablating the visual heads.

### ☆ Bonus

Your own image and question, back-patching late visual tokens into early layers, an optional zoo of two more VLM
families (PaliGemma 2 and Molmo 2), and further reading.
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
from jaxtyping import Bool, Float, Int
from PIL import Image
from torch import Tensor

device = t.device("cuda" if t.cuda.is_available() else "cpu")

# Make sure exercises are in the path
chapter = "chapter12_vlm_interpretability"
section = "part4_visual_token_flow"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part4_visual_token_flow.tests as tests
import part4_visual_token_flow.utils as utils

MAIN = __name__ == "__main__"

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ The Token Contract
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Warm-up: a four-patch organism

Before touching a 3-billion-parameter model, we'll do the whole experiment on an organism small enough to work out by
hand. It's the hook's picture in miniature: a 2 × 2 grid of image patches with a red target in the top left and a blue
distractor in the bottom right, a question token that asks about the top-left patch, and an answer token.

The organism has six positions (four image patches, then the question, then the answer), and each residual vector has six
coordinates: two colour channels (red, blue) followed by a one-hot spatial code. Its route is written by hand:

- **transition 0**: the question attends over the four image patches using its spatial code, and adds the attended
  patch's colour to its own colour channels;
- **transition 1**: the answer copies the question's colour;
- **transition 2**: nothing.

So the colour goes image → question → answer, one hop per transition. `utils.flow_step(h, layer)` runs one transition and
`utils.run_flow(h)` returns the residuals at all four **boundaries**: boundary 0 is the input, boundary $\ell + 1$ is the output
of transition $\ell$. "Patch at boundary $b$" means: replace some positions of the corrupted run's residual at boundary $b$
with the clean run's, then run the remaining transitions. That's the whole contract, and the real models only make each
part of it harder to pin down.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `assemble_tokens`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Build the organism's input residuals, shape `(batch, 6, 6)`, from four colour-feature vectors per example and the index
of the queried patch:

- image positions 0-3: the patch's two colour features, then its own one-hot spatial code (patch $i$ gets $e_i$);
- the question (position 4): no colour, and the queried patch's spatial code;
- the answer (position 5): all zeros.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def assemble_tokens(features: Float[Tensor, "batch 4 2"], query_patch: Int[Tensor, " batch"]) -> Float[Tensor, "batch 6 6"]:
    """The organism's input residuals: four image patches, a question about patch `query_patch`, an empty answer."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    h = t.zeros(len(features), 6, 6, dtype=features.dtype)
    h[:, :4, :2] = features
    h[:, :4, 2:] = t.eye(4, dtype=features.dtype)
    h[:, 4, 2:] = t.eye(4, dtype=features.dtype)[query_patch]
    return h
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_assemble_tokens(assemble_tokens)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `validate_layout`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Every experiment in this section starts by naming the image positions, and every adapter should check them before
anything else. Return the image positions as a tuple of ints, after checking that:

- they are unique and inside the sequence;
- the answer position is inside the sequence and is not an image position;
- if `expected_count` is given, there are exactly that many (for a real model, this is the number of tokens the
  processor's grid says the image should have).

Raise a `ValueError` otherwise.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def validate_layout(
    sequence_length: int, image_positions, answer_position: int, expected_count: int | None = None
) -> tuple[int, ...]:
    """The image positions as a tuple of ints, after checking them against the sequence and the processor's grid."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    positions = tuple(int(i) for i in image_positions)
    if len(set(positions)) != len(positions) or any(i < 0 or i >= sequence_length for i in positions):
        raise ValueError("Image positions must be unique and inside the sequence")
    if not 0 <= answer_position < sequence_length or answer_position in positions:
        raise ValueError("The answer position must be inside the sequence and not an image position")
    if expected_count is not None and len(positions) != expected_count:
        raise ValueError(f"Found {len(positions)} image positions, but the processor's grid has {expected_count}")
    return positions
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_validate_layout(validate_layout)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `candidate_margin`, `replace_positions` and `normalised_recovery`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on these exercises.
> ```

Three small functions that every patching experiment in this section uses, on the organism now and on real models in
Part 3:

- `candidate_margin(logits, clean_ids, corrupt_ids)`: for each row, the logit of that row's clean answer minus the
  logit of its corrupted answer. On the organism, the "logits" are the answer's two colour coordinates.
- `replace_positions(corrupt, clean, positions)`: a **copy** of `corrupt` (batch, seq, d) with the given positions taken
  from `clean`. `positions` is either one list of positions shared by every row, shape `(n,)`, or one list per row,
  shape `(batch, n)`. (On a real model, the object sits at different positions in different images.)
- `normalised_recovery(patched, clean, corrupt)`: $(\text{patched} - \text{corrupt}) / (\text{clean} - \text{corrupt})$,
  elementwise. 0 means the patch did nothing, 1 means it restored the clean answer. Raise a `ValueError` if any
  denominator is not finite or not strictly positive (a pair where the model doesn't prefer the clean answer on the clean
  input isn't a valid contrast), and **don't clip**: values outside $[0, 1]$ are information.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def candidate_margin(logits: Float[Tensor, "batch vocab"], clean_ids: Int[Tensor, " batch"], corrupt_ids: Int[Tensor, " batch"]) -> Float[Tensor, " batch"]:
    """Per row: logit of the clean answer minus logit of the corrupted answer."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    rows = t.arange(len(logits), device=logits.device)
    return logits[rows, clean_ids] - logits[rows, corrupt_ids]
    # END SOLUTION


def replace_positions(corrupt: Float[Tensor, "batch seq d"], clean: Float[Tensor, "batch seq d"], positions) -> Float[Tensor, "batch seq d"]:
    """A copy of `corrupt` with `positions` (shared (n,) or per-row (batch, n)) taken from `clean`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    out = corrupt.clone()
    positions = t.as_tensor(positions, device=corrupt.device)
    if positions.ndim == 1:
        out[:, positions] = clean[:, positions]
    else:
        rows = t.arange(len(out), device=out.device)[:, None]
        out[rows, positions] = clean[rows, positions]
    return out
    # END SOLUTION


def normalised_recovery(patched: Tensor, clean: Tensor, corrupt: Tensor) -> Tensor:
    """(patched - corrupt) / (clean - corrupt), elementwise, refusing undefined or reversed contrasts."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    denominator = clean - corrupt
    if not t.isfinite(denominator).all() or (denominator <= 0).any():
        raise ValueError("Recovery needs a finite, positive clean-minus-corrupt contrast")
    return (patched - corrupt) / denominator
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_candidate_margin(candidate_margin)
    tests.test_replace_positions(replace_positions)
    tests.test_normalised_recovery(normalised_recovery)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint (replace_positions with one list per row)</summary>

Index with a column of row numbers, `rows = t.arange(batch)[:, None]`, so that `out[rows, positions]` pairs row `b` with
`positions[b]`. Indexing with `out[:, positions]` instead would take every row's positions for every row.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `patch_sweep`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

For each named position set and each boundary 0-3: take the corrupted run's residual at that boundary, replace the set's
positions with the clean run's, run the remaining transitions (`utils.flow_step(state, layer)` for the layers from the
boundary to 2), and compute the mean normalised recovery of the answer's colour margin (coordinates 0 and 1 of the
answer position are the red and blue "logits"). Return `{name: [recovery at boundary 0, 1, 2, 3]}`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def patch_sweep(
    clean_initial: Float[Tensor, "batch 6 6"],
    corrupt_initial: Float[Tensor, "batch 6 6"],
    position_sets: dict[str, list[int]],
    clean_ids: Int[Tensor, " batch"],
    corrupt_ids: Int[Tensor, " batch"],
) -> dict[str, list[float]]:
    """Mean normalised recovery of the answer margin, for each position set patched at each boundary 0-3."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    clean, corrupt = utils.run_flow(clean_initial), utils.run_flow(corrupt_initial)
    clean_margin = candidate_margin(clean[3][:, 5, :2], clean_ids, corrupt_ids)
    corrupt_margin = candidate_margin(corrupt[3][:, 5, :2], clean_ids, corrupt_ids)
    curves = {}
    for name, positions in position_sets.items():
        curves[name] = []
        for boundary in range(4):
            state = replace_positions(corrupt[boundary], clean[boundary], positions)
            for layer in range(boundary, 3):
                state = utils.flow_step(state, layer)
            patched = candidate_margin(state[:, 5, :2], clean_ids, corrupt_ids)
            curves[name].append(normalised_recovery(patched, clean_margin, corrupt_margin).mean().item())
    return curves
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_patch_sweep(patch_sweep)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Patch **before** running the transition whose input is that boundary: at boundary $b$, the transitions still to run are
$b, b+1, \dots, 2$. At boundary 3 there is nothing left to run, so you read the answer straight from the patched state.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** the clean run has a red target, the corrupted run a blue one (`render_grid` also flips the
distractor). For each of the five position sets below, at which boundaries will patching restore "red"?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

toy_images = t.stack([utils.render_grid(0, colour) for colour in [0, 1]])  # red target, then blue target
toy_initial = assemble_tokens(utils.grid_features(toy_images), t.tensor([0, 0]))
validate_layout(6, range(4), 5, expected_count=4)
toy_sets = {"queried object": [0], "matched background": [1], "question": [4], "last position": [5], "full sequence": list(range(6))}
toy_curves = patch_sweep(toy_initial[:1], toy_initial[1:], toy_sets, t.tensor([0]), t.tensor([1]))
utils.plot_toy_sweep(toy_images, toy_curves)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/toy_sweep.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this plot?</summary>

Read each row as "where is the colour at this boundary?". The queried object restores red only at boundary 0, before
the question has read it; after transition 0 the question holds its own copy, so changing the object no longer matters.
The question restores red only at boundary 1, between the two reads. The last position works from boundary 2 onwards,
once it has copied the question. The matched background patch never matters, because nothing reads it. And the full
sequence always works: replacing the entire residual stream at any boundary reproduces the clean run exactly.

That last row is a check on your code, not a finding: full-sequence patching can't fail. The interesting rows are the
ones in between, and the pattern to remember is the **diagonal hand-off**: each position matters only during its own
window of layers. Keep this picture in mind for the real models, where we won't know the windows in advance.
</details>

The organism's route is written by hand, so its timing tells you nothing about a real VLM. What transfers is the
method, and the warning in the last row: a patch is only informative relative to the position sets that *didn't* work.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The adapter

A real VLM makes each part of the contract harder to pin down:

- **Where are the layers?** A VLM is a vision tower, a projector and a language model, each with its own stack of blocks.
  The layers we patch are the *language model's* decoder layers, and each family nests them differently
  (`model.model.language_model.layers` in Qwen2.5-VL and LLaVA-OneVision, other paths elsewhere).
- **Where are the image tokens?** The processor expands one `<image>` placeholder into many image tokens, and how many
  depends on the family and on the image size. Qwen2.5-VL cuts the image into 14 × 14-pixel patches and merges each
  2 × 2 block into one token. LLaVA-OneVision encodes the whole image resized to 384 × 384 (a 27 × 27 grid), then a
  higher-resolution crop of it, with an extra "newline" token at the end of each row of the crop.
- **Where is the object?** An object in pixel space covers some cells of each grid, and those cells sit at known offsets
  inside the image-token span.

`utils.VLMAdapter` handles the plumbing (pinned checkpoints, chat templates, hooks), but it needs your `find_decoder` to
know which layers to hook, and the rest of the section uses your `mask_to_positions` to name the object's tokens.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `find_decoder`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Return the language model's decoder layers (a `ModuleList`), its final norm, and the LM head, for any of the four
families, without a table of paths. Two facts are enough:

- the language model is the only submodule that has both an `embed_tokens` attribute (its token embedding) and a
  `layers` attribute; the vision tower has blocks, but no token embedding;
- every Hugging Face model returns its LM head from `model.get_output_embeddings()`.

The final norm is the language model's `norm` attribute.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def find_decoder(model: nn.Module) -> tuple[nn.ModuleList, nn.Module, nn.Module]:
    """(decoder layers, final norm, LM head) of the VLM's language model."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    language_model = next(m for m in model.modules() if hasattr(m, "embed_tokens") and hasattr(m, "layers"))
    return language_model.layers, language_model.norm, model.get_output_embeddings()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_find_decoder(find_decoder)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`model.modules()` walks every submodule. `next(m for m in model.modules() if ...)` returns the first one that matches.
</details>

Now load the two core models. Both are loaded in bfloat16 at pinned revisions, and both stay on the GPU for Parts 1-3:

- **Qwen2.5-VL-3B-Instruct**: a 675M-parameter vision transformer and a 3B Qwen2.5 language model with 36 layers;
- **LLaVA-OneVision-0.5B**: a SigLIP vision tower and a 0.5B Qwen2 language model with 24 layers.

We render every scene at the size each processor wants (336 × 336 for Qwen, 384 × 384 for LLaVA-OneVision), so neither
processor resizes or pads it and every image in a batch gives the same number of image tokens.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

qwen = utils.VLMAdapter("qwen", find_decoder, device)
llava = utils.VLMAdapter("llava", find_decoder, device)
for name, adapter in [("Qwen2.5-VL-3B", qwen), ("LLaVA-OneVision-0.5B", llava)]:
    print(f"{name}: {adapter.n_layers} layers of {type(adapter.layers[0]).__name__}, {adapter.n_heads} heads, d_model {adapter.d_model}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
⟦LOAD_OUTPUT⟧
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### The scenes

`utils.make_scene_pairs(n)` makes `n` **scene pairs**. Each scene has a target shape (a circle or a square) in one
quadrant and a distractor in another, in two of four colours (red, green, blue, yellow). The question always asks about
the target's quadrant, so the right answer is the target's colour. The pair's **counterfactual** recolours the target
with a third colour and leaves everything else alone, so a clean scene and its counterfactual differ in one shape's
colour only.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

COLOUR_WORDS = ["Red", "Green", "Blue", "Yellow"]  # the answers, as the models write them


def scene_question(pair: utils.ScenePair) -> str:
    return f"What colour is the shape in the {pair.target.quadrant} of the image? Answer with one word."


pairs = utils.make_scene_pairs(64, seed=0)
print(scene_question(pairs[0]))
utils.show_scene_pairs(pairs[:4], qwen.family.image_size)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/scene_pairs.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `mask_to_positions`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

`adapter.prepare(images, questions)` returns the processor's batch plus three things the adapter adds:

- `batch["image_pos"]`: shape `(batch, n_image_tokens)`, the sequence positions of the image tokens, in order;
- `batch["n_image_tokens"]`: how many there are per image;
- `batch["layout"]`: a list of `utils.GridSegment`s, worked out from the processor's own grid (not from counting tokens).
  A segment says that grid cell `(row, col)` of a `rows × cols` grid over the whole image is image token number
  `offset + row * row_stride + col`, counting only image tokens. Qwen has one segment; LLaVA-OneVision has two (the
  whole image, then the crop, whose `row_stride` is one more than `cols` because of the newline token).

Implement `mask_to_positions`: given a boolean pixel mask of an object, return the indices (within the image-token span)
of every grid cell, in every segment, that the mask covers for at least `min_cover` of its area. `utils.cell_coverage(mask,
segment)` gives you the `(rows, cols)` array of covered fractions. Return the indices in increasing order.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def mask_to_positions(mask: np.ndarray, layout: list[utils.GridSegment], min_cover: float = 0.5) -> list[int]:
    """Image-token indices (within the image span) of the grid cells that `mask` covers for at least `min_cover`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    positions = []
    for segment in layout:
        cover = utils.cell_coverage(mask, segment)
        for row, col in zip(*np.nonzero(cover >= min_cover)):
            positions.append(segment.offset + int(row) * segment.row_stride + int(col))
    return positions
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_mask_to_positions(mask_to_positions)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the contract check, on both models. For each, we check with your `validate_layout` that the image tokens the
processor wrote into the sequence match the count its grid predicts, and draw the target's cells on the grid.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

fig, axes = plt.subplots(1, 2, figsize=(9, 4.6))
for ax, (name, adapter) in zip(axes, [("Qwen2.5-VL-3B", qwen), ("LLaVA-OneVision-0.5B", llava)]):
    size = adapter.family.image_size
    pair = pairs[0]
    batch = adapter.prepare([utils.render_scene(pair.shapes, size)], [scene_question(pair)])
    seq = batch["input_ids"].shape[1]
    expected = sum(segment.rows * segment.row_stride for segment in batch["layout"])
    validate_layout(seq, batch["image_pos"][0], seq - 1, expected_count=expected)
    target = mask_to_positions(utils.shape_mask(pair.target, size), batch["layout"])
    print(f"{name}: sequence of {seq} tokens, {batch['n_image_tokens']} image tokens (grid predicts {expected}), "
          f"layout {[(s.rows, s.cols, s.row_stride) for s in batch['layout']]}; the target covers {len(target)} of them")
    utils.show_token_grid(utils.render_scene(pair.shapes, size), batch["layout"], target, f"{name}: target cells (first grid)", ax)
plt.tight_layout()
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/token_grids.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
⟦LAYOUT_OUTPUT⟧

## Summary of 1️⃣

The token contract is data, not a constant: the same image becomes ⟦QWEN_NTOK⟧ tokens in Qwen and ⟦LLAVA_NTOK⟧ in LLaVA-OneVision,
and a shape covers different cells in each. Every experiment below names its positions through `mask_to_positions`, and
every batch has passed `validate_layout`.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Where Visual Information Flows
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The position sets

The function below (no exercise, just bookkeeping) turns scene pairs into batches of a given size for one model. For
each pair it builds the clean and counterfactual inputs, checks the layout, and names the **position sets** we'll use
from now on, as absolute sequence positions, shape `(batch, n)`:

| set | positions |
|---|---|
| `image` | every image token |
| `object` | the image tokens the target covers (the same number for every scene in a batch) |
| `distractor` | the image tokens the distractor covers |
| `background` | as many image tokens as `object`, chosen at random among those that touch neither shape |
| `question` | every text position after the image, except the last (the question and the chat template) |
| `last` | the last position, where the answer is predicted |
| `full` | every position in the sequence |

`text` (every position after the image, the last included) is where the knockout blocks reads *to*.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def scene_batches(adapter: utils.VLMAdapter, pairs: list[utils.ScenePair], batch_size: int, seed: int = 0) -> list[dict]:
    """Clean and counterfactual batches for `adapter`, with answer ids and named position sets."""
    size = adapter.family.image_size
    colour_ids = t.tensor(adapter.word_ids(COLOUR_WORDS), device=adapter.device)
    answer = lambda colour: colour_ids[COLOUR_WORDS.index(colour.capitalize())]
    rng = np.random.default_rng(seed)
    all_cells = None
    batches = []
    for i in range(0, len(pairs), batch_size):
        chunk = pairs[i : i + batch_size]
        questions = [scene_question(p) for p in chunk]
        images = [utils.render_scene(p.shapes, size) for p in chunk]
        clean = adapter.prepare(images, questions)
        corrupt = adapter.prepare([utils.render_scene(p.counterfactual, size) for p in chunk], questions)
        seq = clean["input_ids"].shape[1]
        expected = sum(s.rows * s.row_stride for s in clean["layout"])
        for image_pos in clean["image_pos"]:
            validate_layout(seq, image_pos, seq - 1, expected_count=expected)
        all_cells = mask_to_positions(np.ones((size, size), bool), clean["layout"])  # grid cells (no newline tokens)
        target, distractor, background = [], [], []
        for p in chunk:
            target.append(mask_to_positions(utils.shape_mask(p.target, size), clean["layout"]))
            distractor.append(mask_to_positions(utils.shape_mask(p.distractor, size), clean["layout"]))
            near = utils.shape_box_mask(p.target, size) | utils.shape_box_mask(p.distractor, size)
            touched = set(mask_to_positions(near, clean["layout"], min_cover=0.01))
            background.append([c for c in all_cells if c not in touched])
        n = min(map(len, target))
        pick = lambda lists, k: t.tensor([sorted(rng.choice(x, size=k, replace=False).tolist()) for x in lists], device=adapter.device)
        rows = t.arange(len(chunk), device=adapter.device)[:, None]
        image_pos = clean["image_pos"]
        text = t.arange(int(image_pos[0, -1]) + 1, seq, device=adapter.device).expand(len(chunk), -1)
        batches.append(dict(
            clean=clean,
            corrupt=corrupt,
            images=images,
            questions=questions,
            text=text,
            sets={
                "full": t.arange(seq, device=adapter.device).expand(len(chunk), -1),
                "image": image_pos,
                "object": image_pos[rows, pick(target, n)],
                "distractor": image_pos[rows, pick(distractor, min(map(len, distractor)))],
                "background": image_pos[rows, pick(background, n)],
                "question": text[:, :-1],
                "last": text[:, -1:],
            },
            colour_ids=colour_ids,
            clean_ids=t.stack([answer(p.target.colour) for p in chunk]),
            corrupt_ids=t.stack([answer(p.new_colour) for p in chunk]),
            distractor_ids=t.stack([answer(p.distractor.colour) for p in chunk]),
        ))
    return batches


def colour_accuracy(logits: Float[Tensor, "batch vocab"], batch: dict) -> Float[Tensor, " batch"]:
    """1.0 where the highest-scoring of the four colour words is the clean answer, else 0.0."""
    ids = batch["colour_ids"]
    return (ids[logits[:, ids].argmax(-1)] == batch["clean_ids"]).float()


if MAIN:
    scenes = {"qwen": scene_batches(qwen, pairs, 32), "llava": scene_batches(llava, pairs, 8)}
    for name, adapter in [("qwen", qwen), ("llava", llava)]:
        b = scenes[name][0]
        print(f"{name}: " + ", ".join(f"{k} {tuple(v.shape)}" for k, v in b["sets"].items()))
        print("   text after the image:", repr(adapter.tokenizer.decode(b["clean"]["input_ids"][0, b["text"][0, 0] :])))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
⟦SETS_OUTPUT⟧

First, a baseline. How well do the two models answer, with the image, with no image at all (the same question as text
only), and with the wrong image (each question asked about another pair's scene)?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

baselines = {}
for name, adapter in [("qwen", qwen), ("llava", llava)]:
    batches = scenes[name]
    clean_acc = t.cat([colour_accuracy(adapter.run(b["clean"]), b) for b in batches]).mean().item()
    text_only = t.cat([colour_accuracy(adapter.run(adapter.prepare(None, b["questions"])), b) for b in batches]).mean().item()
    shuffled = []
    for i, b in enumerate(batches):
        other = batches[(i + 1) % len(batches)]  # the next batch's images, this batch's questions
        shuffled.append(colour_accuracy(adapter.run(adapter.prepare(other["images"], b["questions"])), b))
    baselines[name] = {"with the image": clean_acc, "text only": text_only, "shuffled image": t.cat(shuffled).mean().item()}
    print(f"{name}: " + ", ".join(f"{k} {v:.3f}" for k, v in baselines[name].items()))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
⟦BASELINE_OUTPUT⟧

## Attention knockout

Information moves between positions only through attention: in every layer, each query position takes a weighted
average of the value vectors at the key positions it attends to. So if we stop a set of queries from attending to a set
of keys, from layer $L$ to the last layer, then whatever the queries know about those keys must have been read in layers
$0, \dots, L-1$. Sweep $L$ from the last layer down to 0 and you find the layers where the reading happens
([Geva et al., 2023](https://arxiv.org/abs/2304.14767) did this for factual recall; [Zhang et al.,
2024](https://arxiv.org/abs/2411.18620) for image-question flow in LLaVA models).

**Knockout** removes the blocked keys from each query's attention pattern and renormalises over the keys that are left.
That's the same as setting the blocked attention scores to $-\infty$ before the softmax. It's not the same as zeroing the
value vectors: zeroing values leaves the attention weights where they were, so the query gets a weighted average
that's short of mass, instead of an average over the keys it's allowed to read.

The adapter runs your edit on each chosen layer's softmaxed attention pattern: `adapter.run(batch, attn_edits={layer:
fn})` replaces the pattern `probs` of shape `(batch, heads, queries, keys)` with `fn(probs)` before multiplying by the values.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `knockout_keys` and `block_mask`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on these exercises.
> ```

- `knockout_keys(probs, blocked)`: return a copy of `probs` with the `blocked` entries set to zero and each query's
  row renormalised to sum to 1. `blocked` broadcasts against `probs` (it may be `(queries, keys)` or
  `(batch, 1, queries, keys)`). Raise a `ValueError` if a row that had attention before has none left. A row that was
  already all zero (a padding position, say) is fine: leave it at zero.
- `block_mask(seq_len, src, dst)`: a boolean mask of shape `(batch, 1, seq_len, seq_len)` that is `True` at `[b, 0, q, k]`
  exactly when query `q` is in `dst[b]` and key `k` is in `src[b]`. `src` and `dst` have shapes `(batch, n_src)` and
  `(batch, n_dst)`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def knockout_keys(probs: Float[Tensor, "batch heads q k"], blocked: Bool[Tensor, "..."]) -> Float[Tensor, "batch heads q k"]:
    """Zero the blocked attention entries and renormalise each query's row over the keys that are left."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    out = probs.masked_fill(blocked, 0.0)
    mass = out.sum(-1, keepdim=True)
    if ((mass <= 0) & (probs.sum(-1, keepdim=True) > 0)).any():
        raise ValueError("Knockout left a query with no attention")
    return out / mass.clamp_min(1e-30)
    # END SOLUTION


def block_mask(seq_len: int, src: Int[Tensor, "batch n_src"], dst: Int[Tensor, "batch n_dst"]) -> Bool[Tensor, "batch 1 seq seq"]:
    """True where a query in dst would read a key in src."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    mask = t.zeros(len(src), 1, seq_len, seq_len, dtype=t.bool, device=src.device)
    rows = t.arange(len(src), device=src.device)[:, None, None]
    mask[rows, 0, dst[:, :, None], src[:, None, :]] = True
    return mask
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_knockout_keys(knockout_keys)
    tests.test_block_mask(block_mask)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint (block_mask)</summary>

Advanced indexing with three broadcasting index tensors fills a whole block per row at once: `rows` of shape
`(batch, 1, 1)`, `dst[:, :, None]` of shape `(batch, n_dst, 1)` and `src[:, None, :]` of shape `(batch, 1, n_src)`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `attention_knockout` and `knockout_curve`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on these exercises.
> ```

- `attention_knockout(adapter, batch, src, dst, layers)`: run `batch` with the queries `dst` unable to read the keys
  `src` in every layer of `layers`, and return the next-token logits.
- `knockout_curve(adapter, batches, src_set)`: for each start layer $L = 0, \dots, n_\text{layers} - 1$, block every text
  position (`b["text"]`) from reading the position set `b["sets"][src_set]` in layers $L$ to the last, and return the mean
  colour accuracy over all scenes (a list of `n_layers` floats).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def attention_knockout(adapter: utils.VLMAdapter, batch: dict, src: Tensor, dst: Tensor, layers) -> Float[Tensor, "batch vocab"]:
    """Next-token logits with queries `dst` blocked from keys `src` in `layers`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    mask = block_mask(batch["input_ids"].shape[1], src, dst)
    return adapter.run(batch, attn_edits={layer: (lambda probs: knockout_keys(probs, mask)) for layer in layers})
    # END SOLUTION


def knockout_curve(adapter: utils.VLMAdapter, batches: list[dict], src_set: str) -> list[float]:
    """Colour accuracy with the text blocked from `src_set` in layers L..last, for each start layer L."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    curve = []
    for start in range(adapter.n_layers):
        layers = range(start, adapter.n_layers)
        accuracy = [colour_accuracy(attention_knockout(adapter, b["clean"], b["sets"][src_set], b["text"], layers), b) for b in batches]
        curve.append(t.cat(accuracy).mean().item())
    return curve
    # END SOLUTION


# HIDE
if MAIN:
    b = scenes["qwen"][0]
    plain = qwen.run(b["clean"])
    assert t.allclose(attention_knockout(qwen, b["clean"], b["sets"]["image"], b["text"], []), plain), "no layers, no change"
    no_op = qwen.run(b["clean"], attn_edits={layer: (lambda probs: probs) for layer in range(qwen.n_layers)})
    print(f"An identity edit on every layer changes the logits by at most {(no_op - plain).abs().max().item():.3f} "
          f"(the largest logit is {plain.abs().max().item():.1f}): that's bfloat16 rounding.")
    blocked_all = colour_accuracy(attention_knockout(qwen, b["clean"], b["sets"]["image"], b["text"], range(qwen.n_layers)), b)
    print(f"Blocking the image in every layer: accuracy {blocked_all.mean().item():.3f}")
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
⟦KO_CHECK_OUTPUT⟧

<details>
<summary>Hint (the lambda in a dict comprehension)</summary>

Every lambda in `{layer: (lambda probs: knockout_keys(probs, mask)) for layer in layers}` closes over the same `mask`,
which is what we want here. If a lambda needs a value that changes with the loop variable, bind it as a default argument,
`lambda probs, layer=layer: ...`, or every lambda will see the last value.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** Qwen2.5-VL has 36 layers. If no text position can read any image token from layer 12 on
(a third of the way in), will the colour answer survive? From layer 24? And what should happen if you block only the
target's tokens, or the same number of background tokens?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

knockout = {"qwen": {s: knockout_curve(qwen, scenes["qwen"], s) for s in ["image", "object", "background"]}}
utils.plot_knockout(
    {"knockout": knockout["qwen"]["image"], "object knockout": knockout["qwen"]["object"],
     "background knockout": knockout["qwen"]["background"], "text-only": [baselines["qwen"]["text only"]],
     "shuffled image": [baselines["qwen"]["shuffled image"]]},
    qwen.n_layers, "Qwen2.5-VL-3B: blocking the text from reading image tokens, from layer L on", prediction_layer=12,
)
for s in ["image", "object", "background"]:
    print(f"qwen, {s:>10} blocked from layer L: " + " ".join(f"{a:.2f}" for a in knockout["qwen"][s]))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/knockout_qwen.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
⟦KNOCKOUT_OUTPUT⟧

<details>
<summary>Help - how should I interpret this plot?</summary>

⟦KNOCKOUT_HELP⟧
</details>

## Summary of 2️⃣

⟦SUMMARY2⟧
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Patch the Whole Question, Not Just Its Answer
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Knockout tells you *when* the text reads the image. Patching tells you *where the colour is* at each layer. Take a
clean scene (the target is red) and its counterfactual (the target is green, say), run both, and at layer $\ell$ copy
the clean run's residual stream into the counterfactual run at one position set. If the answer swings back towards
"Red", that position set carried the colour at layer $\ell$.

This is the warm-up's `patch_sweep`, with the boundary now the **output of decoder layer $\ell$**, and with
`adapter.run(batch, resid_edits={layer: fn})`, which replaces that layer's output residual stream `h` (batch, seq,
d_model) with `fn(h)`, in place of `utils.flow_step`. Your `candidate_margin`, `replace_positions` and `normalised_recovery`
from Part 1 do the rest. We measure the margin as the logit of the clean colour minus the logit of the counterfactual
colour, and drop the (rare) pairs where the model doesn't prefer the clean colour on the clean scene.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `patching_curves`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

For each batch: run the clean inputs once, caching every layer's output (`adapter.run(b["clean"], cache=list(range(n_layers)),
return_cache=True)` returns the logits and a dict `{layer: residual}`), and run the counterfactual once. Then, for each
position set in `set_names` and each layer, run the counterfactual with that set's positions replaced by the clean
residual at that layer, and compute the normalised recovery of the margin for every valid pair. Return
`{set_name: [mean recovery at layer 0, 1, ..., n_layers - 1]}`, averaged over every valid pair in every batch.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def patching_curves(adapter: utils.VLMAdapter, batches: list[dict], set_names: list[str]) -> dict[str, list[float]]:
    """Mean normalised recovery of the clean-vs-counterfactual colour margin, per position set and layer."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    recoveries = {name: [[] for _ in range(adapter.n_layers)] for name in set_names}
    for b in batches:
        clean_logits, cache = adapter.run(b["clean"], cache=list(range(adapter.n_layers)), return_cache=True)
        corrupt_logits = adapter.run(b["corrupt"])
        clean_margin = candidate_margin(clean_logits, b["clean_ids"], b["corrupt_ids"])
        corrupt_margin = candidate_margin(corrupt_logits, b["clean_ids"], b["corrupt_ids"])
        valid = clean_margin > corrupt_margin
        for name in set_names:
            positions = b["sets"][name]
            for layer in range(adapter.n_layers):
                edit = lambda h, layer=layer: replace_positions(h, cache[layer], positions)
                patched = candidate_margin(adapter.run(b["corrupt"], resid_edits={layer: edit}), b["clean_ids"], b["corrupt_ids"])
                recoveries[name][layer].append(normalised_recovery(patched[valid], clean_margin[valid], corrupt_margin[valid]))
        del cache
    return {name: [t.cat(r).mean().item() for r in per_layer] for name, per_layer in recoveries.items()}
    # END SOLUTION


# HIDE
if MAIN:
    check = patching_curves(qwen, scenes["qwen"][:1], ["full"])["full"]
    assert all(abs(r - 1) < 0.02 for r in check), f"full-sequence patching should recover everything at every layer: {check}"
    print(f"Full-sequence patching recovers between {min(check):.3f} and {max(check):.3f} at every layer: the hooks are in the right place.")
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
⟦FULLCHECK_OUTPUT⟧

<details>
<summary>Hint</summary>

The same closure trap as before, but now it bites: the edit needs `cache[layer]` for *its* layer, so bind it,
`lambda h, layer=layer: replace_positions(h, cache[layer], positions)`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The main figure

Everything so far goes on one depth axis: knockout accuracy (from the last part) and patching recovery at the image,
object, question and last positions, with background patching and knockout and the text-only accuracy as controls, for
Qwen2.5-VL (solid) and LLaVA-OneVision (faded, same colours; its patching curves only, for now). The x-axis is relative
depth (layer divided by the last layer), so the two models' 36 and 24 layers line up.

**Make a prediction first:** in the warm-up, each position mattered only during its own window: the object first, then
the question, then the last position. Sketch the four patching curves for Qwen before you run the cell. Where does the
image curve fall, relative to where the knockout curve rises? Does patching the last position ever work, and from
which layer?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

SETS = ["image", "object", "background", "question", "last"]
patching = {name: patching_curves(adapter, scenes[name], SETS) for name, adapter in [("qwen", qwen), ("llava", llava)]}
signature = {
    "Qwen2.5-VL-3B": {"knockout": knockout["qwen"]["image"], "background knockout": knockout["qwen"]["background"], **patching["qwen"]},
    "LLaVA-OV-0.5B": patching["llava"],
}
utils.plot_signature(signature, {"Qwen2.5-VL-3B": baselines["qwen"]["text only"], "LLaVA-OV-0.5B": baselines["llava"]["text only"]})
for name in ["qwen", "llava"]:
    for s in SETS:
        print(f"{name:>5}, patch {s:>10}: " + " ".join(f"{r:.2f}" for r in patching[name][s]))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/signature.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
⟦SIGNATURE_OUTPUT⟧

<details>
<summary>Help - how should I interpret this plot?</summary>

⟦SIGNATURE_HELP⟧
</details>

## Summary of 3️⃣

⟦SUMMARY3⟧
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Reading Visual Tokens
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Part 3 found *where* the colour is. Can we also read *what* an image token holds, the way the logit lens reads a text
token in [7.1]? [Neo et al. (2024)](https://arxiv.org/abs/2410.07149) found that in LLaVA, the logit lens applied to
the image tokens covering an object often decodes to that object's name. That's a striking result, and an easy one to
over-read, so we'll test it on real photos with three readers and four controls.

We switch from shapes to photos: 100 photos from the chapter's COCO subset (the same photos as [12.2]), each with one
large object and COCO's masks for every object in it. Each photo is a 448 × 448 centre crop, which Qwen turns into a
16 × 16 grid of image tokens. The question doesn't matter much here (we read the image tokens, which come before it),
so we ask "Describe the image."

All three readers rank the same 80 **candidate words**, one per COCO class ("dog", "pizza", "hydrant" for "fire hydrant",
and so on), so their hit rates are comparable: a reader that could say any of 151,000 tokens is not being compared with
one that can only say 80. A token is a **local hit** at $k$ if the class of the object under it is in the reader's top
$k$, and a **broad hit** if any class in the photo is.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

photos = utils.load_coco_photos(100, size=448)
class_names = utils.coco_class_names()
lens_words = [utils.LENS_WORDS.get(c, c) for c in class_names]
print(f"{len(photos)} photos; main objects include: {', '.join(sorted({p.main for p in photos})[:12])}, ...")
utils.show_photos(photos[:6])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/coco_photos.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
⟦PHOTOS_OUTPUT⟧

Each class's candidate word can be written three ways at the start of a token (`" dog"`, `"dog"`, `" Dog"`), so each
class gets the first token of each form, and a reader's score for the class is its best score over the three. The cell
below builds these ids, `(80, 3)`, and checks no two classes share one.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def candidate_ids(adapter: utils.VLMAdapter, words: list[str]) -> Int[Tensor, "n_classes 3"]:
    """First-token ids of ' word', 'word' and ' Word', for each word; no id may belong to two classes."""
    forms = [lambda w: " " + w, lambda w: w, lambda w: " " + w.capitalize()]
    ids = t.tensor([[adapter.tokenizer.encode(f(w), add_special_tokens=False)[0] for f in forms] for w in words])
    owner = {}
    for c, row in enumerate(ids.tolist()):
        for i in set(row):
            assert owner.setdefault(i, c) == c, f"{words[owner[i]]!r} and {words[c]!r} share the token {adapter.tokenizer.decode([i])!r}"
    return ids


if MAIN:
    qwen_ids = candidate_ids(qwen, lens_words)
    print("dog ->", [qwen.tokenizer.decode([i]) for i in qwen_ids[lens_words.index("dog")]])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Three readers
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `lens_scores` (the logit lens)

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Apply the final norm and the LM head to residual states `(n, d_model)`, keep only the logits of the candidate ids, and
return each class's best score over its variants: shape `(n, n_classes)`. (It's cheaper to multiply by the rows
`lm_head.weight[ids]` than to compute all 151,000 logits.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def lens_scores(states: Float[Tensor, "n d"], norm: nn.Module, lm_head: nn.Module, ids: Int[Tensor, "classes variants"]) -> Float[Tensor, "n classes"]:
    """Logit lens restricted to the candidate words: best variant per class."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    normed = norm(states.to(lm_head.weight.dtype))
    logits = normed @ lm_head.weight[ids.flatten().to(states.device)].T
    return logits.float().view(len(states), *ids.shape).max(-1).values
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_lens_scores(lens_scores)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `phrase_bank` and `contextual_scores` (a contextual phrase lens)

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 15 minutes on these exercises.
> ```

The logit lens asks "which word would the model *say* next from this state?". That's an odd question for an image token,
which is never used to predict a next word. A **contextual phrase lens** asks instead: "which word's *own* hidden state,
in ordinary text, does this state look most like?". We build a bank of reference states from the model's own language
model: run each candidate word in a few short sentences ("A photo of a dog.", "Look at the dog", ...), and keep the
residual stream at the word's last token, at the same layer as the image state we want to read. An image state's score
for a class is its highest cosine similarity with any of that class's bank entries.

- `phrase_bank(adapter, words, layers)`: for every word and every template in `PHRASE_TEMPLATES`, run the filled-in
  sentence as plain text (`adapter.prepare_text(texts)` tokenises a list of strings, padding on the left) and return
  `{layer: tensor (n_words, n_templates, d_model)}` of the states at each sentence's last token of the word. Work out
  that position by tokenising the sentence up to the end of the word, and remember the left padding.
- `contextual_scores(states, bank)`: cosine similarity of each state `(n, d)` with each bank entry `(n_classes,
  n_templates, d)`, maximised over templates: shape `(n, n_classes)`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

PHRASE_TEMPLATES = ["A photo of a {}.", "There is a {} in the picture.", "I can see a {} here.",
                    "The {} is next to the wall.", "This is a picture of a {}", "Look at the {}"]


def phrase_bank(adapter: utils.VLMAdapter, words: list[str], layers: list[int]) -> dict[int, Float[Tensor, "words templates d"]]:
    """Each word's hidden state (at its last token) in each template sentence, at each layer."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    sentences = [(w, tpl) for w in words for tpl in PHRASE_TEMPLATES]
    batch = adapter.prepare_text([tpl.format(w) for w, tpl in sentences])
    positions = []
    for i, (w, tpl) in enumerate(sentences):
        n_tokens = len(adapter.tokenizer.encode(tpl[: tpl.index("{}")] + w, add_special_tokens=False))
        n_pad = int((batch["attention_mask"][i] == 0).sum())
        positions.append(n_pad + n_tokens - 1)
    _, cache = adapter.run(batch, cache=layers, return_cache=True)
    rows = t.arange(len(sentences), device=adapter.device)
    positions = t.tensor(positions, device=adapter.device)
    return {l: cache[l][rows, positions].float().view(len(words), len(PHRASE_TEMPLATES), -1) for l in layers}
    # END SOLUTION


def contextual_scores(states: Float[Tensor, "n d"], bank: Float[Tensor, "classes templates d"]) -> Float[Tensor, "n classes"]:
    """Best cosine similarity of each state with each class's bank entries."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    sims = F.normalize(states.float(), dim=-1) @ F.normalize(bank.float().flatten(0, 1), dim=-1).T
    return sims.view(len(states), *bank.shape[:2]).max(-1).values
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_contextual_scores(contextual_scores)
    check_bank = phrase_bank(qwen, ["dog", "pizza"], [qwen.n_layers - 1])[qwen.n_layers - 1]
    assert check_bank.shape == (2, len(PHRASE_TEMPLATES), qwen.d_model)
    within = F.cosine_similarity(check_bank[0, 0], check_bank[0, 1], dim=0).item()
    across = F.cosine_similarity(check_bank[0, 0], check_bank[1, 0], dim=0).item()
    print(f"Last layer: 'dog' in two sentences, cosine {within:.3f}; 'dog' and 'pizza' in the same sentence, cosine {across:.3f}")
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
⟦BANK_OUTPUT⟧

<details>
<summary>Hint (the word's position)</summary>

`tpl[: tpl.index("{}")] + w` is the sentence up to the end of the word. Its token count (without special tokens) minus 1
is the word's last position in an unpadded sentence; add the number of padding tokens on the left. If your bank check
gives a high cosine for "dog" against "pizza", you're probably reading a padding or template position.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `patchscope_scores` (a VLM Patchscope)

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

A **Patchscope** ([Ghandeharioun et al., 2024](https://arxiv.org/abs/2401.06102), which you met in [7.1]) lets the model
describe a state in its own words: put the state into a *target prompt* and let the model continue. Our target prompt
is `"Image: x\nThis is a"`. Run it as plain text, replace the residual stream at the placeholder token `x` at layer
$\ell$ with the image token's state from layer $\ell$, and read the next-token logits after "This is a", restricted to
the candidate words as in `lens_scores`. The model then has every layer after $\ell$ to turn the state into a word,
with a prompt that asks for an object.

Process the states in chunks of `batch_size` (one target prompt per state) and return `(n, n_classes)`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

PATCHSCOPE_PROMPT = "Image: x\nThis is a"


def patchscope_scores(adapter: utils.VLMAdapter, states: Float[Tensor, "n d"], layer: int, ids: Int[Tensor, "classes variants"], batch_size: int = 256) -> Float[Tensor, "n classes"]:
    """Next-token scores of the candidate words after patching each state into the placeholder of PATCHSCOPE_PROMPT."""
    tokens = adapter.tokenizer.encode(PATCHSCOPE_PROMPT, add_special_tokens=False)
    x_position = next(i for i, token in enumerate(tokens) if adapter.tokenizer.decode([token]).strip() == "x")
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    scores = []
    for i in range(0, len(states), batch_size):
        chunk = states[i : i + batch_size]
        batch = adapter.prepare_text([PATCHSCOPE_PROMPT] * len(chunk))

        def edit(h, chunk=chunk):
            h = h.clone()
            h[:, x_position] = chunk.to(h.dtype)
            return h

        logits = adapter.run(batch, resid_edits={layer: edit})
        scores.append(logits[:, ids.flatten().to(logits.device)].view(len(chunk), *ids.shape).max(-1).values)
    return t.cat(scores)
    # END SOLUTION

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

The prompt is the same for every state, so all prompts in a chunk have the same length and no padding: the placeholder is
at `x_position` in every row. The edit replaces `h[:, x_position]` with the chunk of states, one per row.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `hit_rate`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Given scores `(n, n_classes)` and, for each row, a list of acceptable classes, return the fraction of rows whose top $k$
classes include at least one acceptable class. (One list per row lets the same function score local hits, `[[main
class]]`, and broad hits, `[[every class in the photo]]`.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def hit_rate(scores: Float[Tensor, "n classes"], labels: list[list[int]], k: int) -> float:
    """Fraction of rows whose top-k classes include one of that row's labels."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    top = scores.topk(k, dim=-1).indices.tolist()
    return float(np.mean([any(c in set(row_labels) for c in row) for row, row_labels in zip(top, labels)]))
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_hit_rate(hit_rate)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reading the photos' image tokens

The function below (bookkeeping, no exercise) runs the photos through a model once, caching the given layers, and
collects image-token states in three groups:

- **object**: up to 16 tokens per photo, from the cells at least half covered by the photo's main object, with that
  object's class as the local label and every class in the photo as the broad labels;
- **background**: up to 8 tokens per photo from cells that no object touches, with every class in the photo as labels
  (a background token can only score a broad hit);
- **random**: for each object state, a random direction with the same norm (a reader that "finds" objects in random
  vectors is reading its own prior, not the state).

It also returns **shuffled** labels: each object token labelled with the main class of the *next* photo. A reader that
scores well against shuffled labels is finding classes that are common in COCO, not the class under the token.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def collect_visual_states(adapter: utils.VLMAdapter, photos: list[utils.CocoPhoto], layers: list[int], class_names: list[str],
                          batch_size: int = 16, seed: int = 0) -> dict:
    """Object, background and norm-matched random image-token states per layer, with their labels."""
    gen = t.Generator().manual_seed(seed)
    states = {layer: {"object": [], "background": []} for layer in layers}
    local, broad, background_labels, photo_index = [], [], [], []
    for i in range(0, len(photos), batch_size):
        chunk = photos[i : i + batch_size]
        batch = adapter.prepare([p.image for p in chunk], ["Describe the image."] * len(chunk))
        layout = batch["layout"][:1]  # the grid over the whole image
        _, cache = adapter.run(batch, cache=layers, return_cache=True)
        for b, p in enumerate(chunk):
            main = int(p.masks.sum((1, 2)).argmax())
            obj = mask_to_positions(p.masks[main], layout)
            touched = set(mask_to_positions(p.masks.any(0), layout, min_cover=0.01))
            bg = [c for c in mask_to_positions(np.ones(p.masks.shape[1:], bool), layout) if c not in touched]
            if not obj:
                continue
            obj = [obj[j] for j in t.randperm(len(obj), generator=gen)[:16].tolist()]
            bg = [bg[j] for j in t.randperm(len(bg), generator=gen)[:8].tolist()]
            for layer in layers:
                states[layer]["object"].append(cache[layer][b, batch["image_pos"][b, obj]])
                if bg:
                    states[layer]["background"].append(cache[layer][b, batch["image_pos"][b, bg]])
            labels = sorted({class_names.index(c) for c in p.labels})
            local += [[class_names.index(p.main)]] * len(obj)
            broad += [labels] * len(obj)
            background_labels += [labels] * len(bg)
            photo_index += [i + b] * len(obj)
        del cache
    main_of = dict(zip(photo_index, local))
    order = sorted(main_of)
    next_photo = {p: order[(j + 1) % len(order)] for j, p in enumerate(order)}
    out = {"local": local, "broad": broad, "background labels": background_labels,
           "shuffled": [main_of[next_photo[p]] for p in photo_index], "states": {}}
    for layer in layers:
        obj_states = t.cat(states[layer]["object"])
        random_dirs = F.normalize(t.randn(obj_states.shape, generator=gen), dim=-1).to(obj_states.device)
        out["states"][layer] = {
            "object": obj_states,
            "background": t.cat(states[layer]["background"]),
            "random": random_dirs.to(obj_states.dtype) * obj_states.float().norm(dim=-1, keepdim=True).to(obj_states.dtype),
        }
    return out


def reader_table(adapter: utils.VLMAdapter, collected: dict, bank: dict, ids: Tensor, k: int = 5) -> dict[int, dict[str, float]]:
    """For each layer and reader: local hits, and the controls (random, shuffled, background broad), at top-k."""
    table = {}
    for layer, groups in collected["states"].items():
        readers = {
            "logit lens": lambda s: lens_scores(s, adapter.norm, adapter.lm_head, ids),
            "contextual": lambda s: contextual_scores(s, bank[layer]),
            "patchscope": lambda s: patchscope_scores(adapter, s, layer, ids),
        }
        row = {}
        for name, read in readers.items():
            obj, rand, bg = read(groups["object"]), read(groups["random"]), read(groups["background"])
            row[f"{name}: local"] = hit_rate(obj, collected["local"], k)
            row[f"{name}: broad"] = hit_rate(obj, collected["broad"], k)
            row[f"{name}: shuffled labels"] = hit_rate(obj, [[c] for c in collected["shuffled"]], k)
            row[f"{name}: random states"] = hit_rate(rand, collected["local"], k)
            row[f"{name}: background, broad"] = hit_rate(bg, collected["background labels"], k)
        table[layer] = row
    return table

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** at which depth will the readers find the object under an image token most often? Which
reader do you expect to do best, and will the logit lens beat its own random-state control at the first layer?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

READ_LAYERS = [0, 4, 8, 12, 16, 20, 24, 28, 32, 35]
collected = collect_visual_states(qwen, photos, READ_LAYERS, class_names)
bank = phrase_bank(qwen, lens_words, READ_LAYERS)
readers = reader_table(qwen, collected, bank, qwen_ids, k=5)
print(f"{len(collected['local'])} object tokens and {len(collected['background labels'])} background tokens from {len(photos)} photos")
utils.plot_readers(readers, k=5)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/readers.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
⟦READERS_OUTPUT⟧

<details>
<summary>Help - how should I interpret this plot?</summary>

⟦READERS_HELP⟧
</details>

Two more controls are worth a minute each. The k-sweep: with 80 candidates, a reader that ranks classes at random has a
local hit rate of about $k/80$ at top $k$ (0.0625 at $k=5$). Change `k=5` to `k=1` and `k=10` above: every reader faces
the same 80 candidates at every $k$, so the comparison between readers stays fair as $k$ changes. And the bank is built
at the *same layer* as the state it reads; reading a layer-24 state against a layer-0 bank is a different, and much
weaker, question.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Description is not use

A reader that finds "dog" in a token says the token *describes* a dog to that reader. It doesn't say the model *uses* that
token when it answers a question about the dog. That takes an intervention. We ask each photo "What is the main object in
this image? Answer with one word.", score the answer by the log-probability of the right class among the 80 candidates,
and block (in every layer, as in Part 2) the text from reading:

- the object's tokens where the logit lens at layer ⟦LENS_LAYER⟧ has the right class in its top 5 (**lens-hit tokens**);
- the same number of the object's tokens where it doesn't (**lens-miss tokens**);
- the same number of background tokens;
- all the object's tokens, or the whole image.

If the lens identified the tokens the answer relies on, blocking lens-hit tokens should hurt more than blocking lens-miss
tokens.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

LENS_LAYER = 24  # LENS_LAYER
causal = utils.description_vs_use(qwen, photos, class_names, qwen_ids, LENS_LAYER, mask_to_positions, lens_scores, knockout_keys)
for name, (log_prob, drop) in causal.items():
    print(f"{name:>24}: mean log-prob of the right class {log_prob:.3f} (drop {drop:+.3f})")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
⟦CAUSAL_OUTPUT⟧

⟦CAUSAL_TEXT⟧
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Visual heads, against layer-matched random heads

A popular next step is to rank attention heads by how much they attend to the relevant part of the image, call the top
ones **visual heads**, and check them by *steering*: make them attend even more to some region and see the answer move.
[*What Do Visual-Head Discovery Scores Actually Find?*](https://arxiv.org/abs/2610.13111) (2026) ran that check against
the right control, sets of random heads with the same number of heads in each layer, and found that the discovered sets
steered no better than random ones, while ablating them (necessity) did separate them. We'll do the steering half.

The score: for each head, the mean attention from the question positions (every text position after the image) to the
target's image tokens, averaged over the scenes. The steering intervention (contrastive evidence-region steering): in the
chosen heads, multiply the attention from the question positions to the **distractor's** tokens by $e^{\delta}$ and
renormalise, and measure how far the answer moves towards the distractor's colour (the mean change in the logit of the
distractor's colour minus the target's).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `visual_head_scores` and `layer_matched_random`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 20 minutes on these exercises.
> ```

- `visual_head_scores(adapter, batches)`: shape `(n_layers, n_heads)`. Run every clean batch with an attention edit on
  every layer that leaves `probs` unchanged but adds, for each head, the attention mass from the question positions
  (`b["text"][0]`, the same in every row) to the target's tokens (`b["sets"]["object"]`, one row per scene), averaged over
  the question positions and summed over the scenes. Divide by the number of scenes at the end.
- `layer_matched_random(heads, n_heads, generator)`: for a list of `(layer, head)` pairs, return a list of random heads
  with the same layers (one per input head), none of them in `heads` and none twice. Draw with
  `t.randint(..., generator=generator)` so the control is reproducible.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def visual_head_scores(adapter: utils.VLMAdapter, batches: list[dict]) -> Float[Tensor, "layers heads"]:
    """Mean attention from the question positions to the target's image tokens, per head."""
    scores = t.zeros(adapter.n_layers, adapter.n_heads, device=adapter.device)
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    for b in batches:
        queries, target = b["text"][0], b["sets"]["object"]

        def record(layer):
            def edit(probs):
                rows = probs[:, :, queries]  # (batch, heads, n_queries, keys)
                index = target[:, None, None, :].expand(-1, rows.shape[1], rows.shape[2], -1)
                scores[layer] += rows.gather(-1, index).sum(-1).mean(-1).sum(0)
                return probs

            return edit

        adapter.run(b["clean"], attn_edits={layer: record(layer) for layer in range(adapter.n_layers)})
    # END SOLUTION
    return scores / sum(len(b["questions"]) for b in batches)


def layer_matched_random(heads: list[tuple[int, int]], n_heads: int, generator: t.Generator) -> list[tuple[int, int]]:
    """One random head per input head, in the same layer, avoiding `heads` and repeats."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    taken = set(heads)
    sample = []
    for layer, _ in heads:
        options = [h for h in range(n_heads) if (layer, h) not in taken]
        head = options[int(t.randint(len(options), (1,), generator=generator))]
        taken.add((layer, head))
        sample.append((layer, head))
    return sample
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_layer_matched_random(layer_matched_random)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint (visual_head_scores)</summary>

The edit is a closure that needs to know its layer, so build one per layer with a small factory function, `record(layer)`,
rather than a lambda in a loop. `gather` along the key axis with an index of shape `(batch, heads, n_queries, n_target)`
picks each row's own target tokens.
</details>

Now the comparison. The cell finds Qwen's top 10 heads, draws 30 layer-matched random sets, and steers with each
($\delta = 3$, so the distractor's tokens get $e^3 \approx 20$ times their attention in the chosen heads).

**Make a prediction first:** the top 10 heads were chosen *because* they attend to the target. Will pushing their attention
to the distractor move the answer further than pushing 10 random heads from the same layers?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

head_scores = visual_head_scores(qwen, scenes["qwen"])
top_heads = [divmod(int(i), qwen.n_heads) for i in head_scores.flatten().topk(10).indices]
print("Top 10 visual heads (layer, head):", top_heads)
random_sets = [layer_matched_random(top_heads, qwen.n_heads, t.Generator().manual_seed(s)) for s in range(30)]
steer_top = utils.steering_pull(qwen, scenes["qwen"], top_heads, delta=3.0)
steer_random = [utils.steering_pull(qwen, scenes["qwen"], heads, delta=3.0) for heads in random_sets]
rank_p = (np.array(steer_random) >= steer_top).mean()
print(f"Steering pull towards the distractor's colour: top 10 heads {steer_top:.3f}; random sets mean "
      f"{np.mean(steer_random):.3f} (range {min(steer_random):.3f} to {max(steer_random):.3f}); "
      f"{rank_p:.2f} of random sets pull at least as far")
utils.plot_heads(head_scores, top_heads, steer_top, steer_random)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/visual_heads.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
⟦HEADS_OUTPUT⟧

⟦HEADS_TEXT⟧

## Summary of 4️⃣

⟦SUMMARY4⟧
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
You've found where the image stops mattering, watched the colour move from the image tokens through the question to the
answer, read image tokens three ways, and tested visual heads against random ones. We ran five more experiments, each
changing one thing, and we haven't shown you any of them. Before you see them, predict them.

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
question gives one point per correctly ordered pair; a one-word answer gives full points or nothing. The score is for you:
it isn't saved or sent anywhere. Expect to get around half.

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
⟦QUIZ_QUESTIONS⟧
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",  # e.g. "A < B = C"
    "Q4": "",
    "Q5a": "",  # "yes" or "no"
    "Q5b": "",  # "a" to "e"
}
my_reasons = {  # one sentence each: which result from this lesson are you relying on?
    "Q1": "",
    "Q2": "",
    "Q3": "",
    "Q4": "",
    "Q5": "",
}

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking, Word

quiz = Quiz(
    {
        "Q1": Interval("a", points=2),  # KEY1
        "Q2": Interval("a", points=3),  # KEY2
        "Q3": Ranking("A < B < C"),  # KEY3
        "Q4": Interval("a", points=4),  # KEY4
        "Q5a": Word("yes", points=2, choices=("yes", "no")),  # KEY5A
        "Q5b": Interval("a", points=2),  # KEY5B
    }
)
if MAIN:
    quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

⟦REVEALS⟧

## The key runs

⟦KEYRUN_TEXT⟧
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

pass  # KEYRUN_CODE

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
⟦KEYRUN_OUTPUT⟧

**What this quiz tested.**

- Q1: whether the knockout result is a property of one model, or of how VLMs route an image into a question.
- Q2: whether a different kind of visual fact (where, not what) travels on the same schedule.
- Q3: whether you know which reader works where, away from the layers you plotted.
- Q4: whether "the object's tokens" carry the object in a natural photo, where the vision tower mixes the whole image.
- Q5: whether the heads that look at the evidence are the heads the answer needs.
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
## Try it: your own image and question

Put any image and question through the knockout and the logit lens. The cell below uses one of the COCO photos and asks
which animal it shows; swap in your own (`Image.open("my_photo.jpg").convert("RGB")`, cropped square and resized to 448 ×
448 for Qwen) and your own candidate answers. It prints how the top answer changes as the image is blocked from later
and later layers, and draws, for every image token, the candidate word the logit lens ranks first at a layer you choose.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

my_image = photos[0].image
my_question = "⟦TRY_QUESTION⟧"
my_candidates = ["Dog", "Cat"]  # TRY_CANDIDATES
my_layer = 24

batch = qwen.prepare([my_image], [my_question])
answer_ids = t.tensor(qwen.word_ids(my_candidates), device=device)
text_positions = t.arange(int(batch["image_pos"][0, -1]) + 1, batch["input_ids"].shape[1], device=device)[None]
for start in [0, 6, 12, 18, 24, 30, qwen.n_layers]:
    logits = attention_knockout(qwen, batch, batch["image_pos"], text_positions, range(start, qwen.n_layers))
    probs = logits[0, answer_ids].softmax(-1)
    label = "nothing blocked" if start == qwen.n_layers else f"image blocked from layer {start:>2}"
    print(f"{label:>28}: " + ", ".join(f"{w} {p:.2f}" for w, p in zip(my_candidates, probs.tolist())))
_, cache = qwen.run(batch, cache=[my_layer], return_cache=True)
top_class = lens_scores(cache[my_layer][0, batch["image_pos"][0]], qwen.norm, qwen.lm_head, qwen_ids).argmax(-1)
utils.show_lens_map(my_image, batch["layout"][0], top_class.cpu(), lens_words, f"Logit lens at layer {my_layer}: top candidate word per image token")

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
⟦TRY_OUTPUT⟧

## Back-patching: give the question a later view of the image

[*Same Task, Different Circuits*](https://arxiv.org/abs/2506.09047) (Nikankin et al., 2025) found that VLMs do worse on a
task shown as an image than on the same task written as text, and that part of the gap is about *timing*: the image
tokens reach the representation the text circuit needs too late, after the question has done its reading. Their fix,
**back-patching**, takes the image tokens' states from a late layer and writes them into the same positions at an early
layer of a second run, so the question reads an already-processed image. In their models it closed about a third of the
image-versus-text gap.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `back_patch`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵⚪⚪⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Run `batch` once, caching the output of layer `late`. Then run it again, replacing the image positions' residual stream
at the output of layer `early` with the cached layer-`late` states, and return the logits.

We need a task with a gap, so we make the scenes harder: four shapes, one in each quadrant, in four different colours.
The text version describes the four shapes in words and asks the same question.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def back_patch(adapter: utils.VLMAdapter, batch: dict, late: int, early: int) -> Float[Tensor, "batch vocab"]:
    """Logits after writing the image tokens' layer-`late` states into their layer-`early` residual stream."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    _, cache = adapter.run(batch, cache=[late], return_cache=True)
    positions = batch["image_pos"]
    return adapter.run(batch, resid_edits={early: lambda h: replace_positions(h, cache[late], positions)})
    # END SOLUTION

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

pass  # BACKPATCH_CODE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
⟦BACKPATCH_OUTPUT⟧

⟦BACKPATCH_TEXT⟧

## An optional zoo: PaliGemma 2 and Molmo 2

Your `find_decoder` doesn't know which family it's looking at, and the adapter's attention edit works on any model that
uses Hugging Face's attention interface. So Part 2's knockout runs on two more families with no new code:

- **PaliGemma 2** (`google/paligemma2-3b-mix-224`, pinned): a SigLIP tower and a Gemma 2 language model (26 layers). Its
  image and question tokens form a *prefix* that attends both ways, and Gemma 2 soft-caps its attention scores; the
  adapter handles both. It is gated on Hugging Face: you need to accept Google's licence on the model page and log in
  (`huggingface-cli login`) before it downloads.
- **Molmo 2** (`allenai/Molmo2-4B`, pinned): Ai2's VLM, with a SigLIP 2 tower and a Qwen3 language model (36 layers),
  which sees the image as a low-resolution view plus high-resolution crops.

The two downloads add about 6 GB and 19 GB, and each model needs up to about 10 GB of GPU memory, so this cell is off by
default. Set `RUN_ZOO = True` to run it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

RUN_ZOO = False

if RUN_ZOO:
    qwen.free()
    llava.free()
    zoo = {}
    for family in ["paligemma", "molmo"]:
        zoo_adapter = utils.VLMAdapter(family, find_decoder, device)
        zoo[family] = utils.zoo_knockout(zoo_adapter, pairs[:32], scene_question, COLOUR_WORDS, attention_knockout)
        print(f"{family}: {zoo_adapter.n_layers} layers; accuracy with the image blocked from layer L: "
              + " ".join(f"{a:.2f}" for a in zoo[family]))
        zoo_adapter.free()
        del zoo_adapter

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
⟦ZOO_TEXT⟧

## Reading: task vectors across modalities

[*Vision-Language Models Create Cross-Modal Task Representations*](https://arxiv.org/abs/2410.22330) (Luo et al., 2024)
asks a complementary question: not where the *content* of an image goes, but where the *task* goes. A task shown by
image examples and the same task shown by text examples produce similar "task vectors" in the language model, which can be
patched from one modality into the other. It pairs naturally with Part 3: there, a fixed question reads a changing image;
there, a changing task is read from either modality.

## What this lesson doesn't show

- **Natural questions about natural images, end to end.** The flow results (Parts 2 and 3) are on generated scenes,
  where the answer is exact and a counterfactual changes one shape's colour. COCO photos appear only in Part 4 and the
  quiz. Real images have many objects and words, and questions whose answer is spread over several regions.
- **More than two families in the core.** The core figure has Qwen2.5-VL and LLaVA-OneVision, which share a Qwen
  language model. The zoo cell runs PaliGemma 2 and Molmo 2 through one knockout curve, not through the whole lesson.
- **What the lenses' hits mean.** A reader finding "dog" in a token is a description of the token's state, checked
  against random states, shuffled labels and background tokens. The knockout in "Description is not use" is the only
  causal test, and it is coarse: it blocks reads in every layer.
- **Generation.** Every measurement is on the first answer token. A longer answer can revisit the image at every step.
- **Heads as a mechanism.** The visual-head comparison is a control on one discovery score, one steering strength and one
  ablation; it says what that score finds, not how the model routes the image.

## Further reading

- Neo, Ong, Torr, Geva, Krueger and Barez (2024), [*Towards Interpreting Visual Information Processing in Vision-Language Models*](https://arxiv.org/abs/2410.07149):
  object tokens, the logit lens on visual tokens, and attention knockout in LLaVA.
- Zhang, Yadav, Han and Shutova (2024), [*Cross-modal Information Flow in Multimodal Large Language Models*](https://arxiv.org/abs/2411.18620):
  image-to-question flow in shallow layers, question-to-answer flow later.
- Geva, Bastings, Filippova and Globerson (2023), [*Dissecting Recall of Factual Associations in Auto-Regressive Language Models*](https://arxiv.org/abs/2304.14767):
  the attention-knockout method.
- Ghandeharioun et al. (2024), [*Patchscopes*](https://arxiv.org/abs/2401.06102).
- [*What Do Visual-Head Discovery Scores Actually Find?*](https://arxiv.org/abs/2610.13111) (2026): discovered head sets against layer-matched random sets.
- Nikankin et al. (2025), [*Same Task, Different Circuits*](https://arxiv.org/abs/2506.09047): back-patching.
- Luo et al. (2024), [*Vision-Language Models Create Cross-Modal Task Representations*](https://arxiv.org/abs/2410.22330).
- Model documentation: [Qwen2.5-VL](https://huggingface.co/docs/transformers/en/model_doc/qwen2_5_vl),
  [LLaVA-OneVision](https://huggingface.co/docs/transformers/en/model_doc/llava_onevision),
  [PaliGemma](https://huggingface.co/docs/transformers/en/model_doc/paligemma), [Molmo 2](https://huggingface.co/allenai/Molmo2-4B).
'''

