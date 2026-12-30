# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "Load and Check", "icon": "1-circle-fill", "subtitle": "(15%)"},
    {"title": "Find and Test a Feature", "icon": "2-circle-fill", "subtitle": "(20%)"},
    {"title": "What Does It Write?", "icon": "3-circle-fill", "subtitle": "(10%)"},
    {"title": "Steer, Ablate, Side Effects", "icon": "4-circle-fill", "subtitle": "(25%)"},
    {"title": "Base vs Chat", "icon": "5-circle-fill", "subtitle": "(10%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(10%)"},
    {"title": "Bonus", "icon": "star", "subtitle": "(10%)"},
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [6.2] Gemma Scope and Feature Steering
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
Feature 16 of a released SAE for Gemma 3 1B fires on both of these prompts:

> Explain how a Python function validates its input before running.
>
> Describe how a shepherd lights a lantern as the evening festival begins.

If you go looking for a feature that fires on technical text and not on stories, as we'll do in this lesson, this is the one you find. So is the lantern a slip of a feature for technical text? Does the feature stand for something else, which technical text happens to be full of?
Or would many of the SAE's 16,384 features look just as meaningful if you examined them the same way?

**What is feature 16, and how would you find out?** You can ask when it fires, what it writes into the model's output, and what the model does when you turn the feature up or take it out. Each of these checks can fool you, so you'll build each one together with a control that can catch it.

We study one released SAE on one model, Gemma 3 1B. SAEs are how [6.1] and the rest of this chapter read features out of activations, and a feature is only as good as the checks behind it.

In this section you will:

- load a released SAE into a real model and check what it loses;
- pick a feature on one set of prompts and test it on another, against shuffled labels, other features and a plain list of words;
- read what the feature writes, and compare it with what it detects;
- steer and ablate with it, with a dose curve and side effects, against matched controls;
- push along every feature of the same density and along 200 random directions, and score each push on everyone's words (the signature figure);
- compare the same feature in the base and the chat model.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [[1.3.3] Interpretability with SAEs](https://learn.arena.education/chapter1_transformer_interp/13_saes/) and [[6.1] SAE Variants](../part1_sae_variants/6.1_SAE_Variants_exercises.ipynb).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Load and Check

You'll load a released Gemma Scope SAE and splice it into Gemma 3 1B, and measure what it keeps of the model's loss and how often each of its features fires.

> ##### Learning Objectives
>
> - Load a released SAE from the Hub at a pinned revision, and check its shapes and architecture
> - Measure fraction of variance unexplained, L0 and loss recovered for a real SAE
> - Measure how often each feature fires, and count the ones that never do

### 2️⃣ Find and Test a Feature

You'll pick the feature that best separates technical prompts from narrative ones on one set of prompts, and test it on prompts it has never seen, against shuffled labels, other features and a detector that needs no model at all.

> ##### Learning Objectives
>
> - Choose a feature on discovery prompts, and score it on held-out prompts with an AUC
> - Build a permutation null, and use it to say how much better than chance an AUC is
> - Compare a feature with a much simpler detector, a list of words
> - Read a feature's top-activating tokens

### 3️⃣ What Does It Write?

You'll ask the other question about the same feature: not when it fires, but what it pushes the model to say.

> ##### Learning Objectives
>
> - Compute a feature's direct effect on the output logits
> - Compare what a feature detects with what it writes

### 4️⃣ Steer, Ablate, Side Effects

You'll add the feature's direction to the residual stream, and remove it, and measure the effect on a target score and on the model's perplexity on ordinary text, against two matched controls. Then you'll repeat the measurement with other words as the target.

> ##### Learning Objectives
>
> - Implement steering and ablation as edits of the residual stream
> - Draw a dose curve, with the cost of steering on a second plot
> - Build matched controls: features of the same density and random directions of the same length
> - Compare the feature with its controls on three choices of target words, and say what each comparison can show

### 5️⃣ Base vs Chat

You'll run the same prompts through the base model and the chat model, and find which features change how often they fire.

> ##### Learning Objectives
>
> - Compare feature firing rates between two models, with a control for ordinary sampling noise
> - Check whether an SAE trained on one model transfers to the other

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you, each changing one thing in a call you made. You'll predict each result and write down why, then see what really happened.

> ##### Learning Objectives
>
> - Predict what happens to a feature's detection, steering and ablation when you change the setting
> - Name the result your prediction rests on, and notice where your picture breaks down

### ☆ Bonus

Hunt for the prompts that fool the feature, ask whether any prompt can reach a steered state, and read about what this lesson doesn't show.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

The whole lesson, quiz included, takes one to two minutes on an NVIDIA RTX 5090 laptop GPU once the models are on disk, and needs about 8.5 GB of GPU memory, so a GPU with 12 GB is enough.
The first run also downloads Gemma 3 1B in its chat and base versions (about 2 GB each), two released SAEs (about 0.15 GB each) and a slice of the pile-10k dataset.
Gemma 3 is gated on the Hugging Face Hub: accept its licence on the model page and log in (`huggingface-cli login`) before you run this. The saved outputs and figures below were made on that GPU.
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

import json
import math
import re
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from huggingface_hub import hf_hub_download
from IPython.display import display
from jaxtyping import Bool, Float, Int
from safetensors.torch import load_file
from torch import Tensor

device = t.device("cuda" if t.cuda.is_available() else "cpu")

# Make sure exercises are in the path
chapter = "chapter6_sparse_feature_methods"
section = "part2_gemma_scope"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part2_gemma_scope.tests as tests
import part2_gemma_scope.utils as utils

MAIN = __name__ == "__main__"
if MAIN:
    t.set_float32_matmul_precision("high")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Load and Check
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A released SAE, and the model it was trained on

Google DeepMind released **Gemma Scope 2**: SAEs for every layer of the Gemma 3 models.
We use the one on the **residual stream after layer 13** of Gemma 3 1B (the model has 26 layers, so this is the middle), with 16,384 features, trained for the chat model (`gemma-3-1b-it`).
A second one, trained for the base model (`gemma-3-1b-pt`), comes in Part 5.

Every token of every prompt has a residual-stream vector $x$ of 1,152 numbers. The SAE writes it as a sparse sum of feature directions, using the JumpReLU rule you met in [1.5.4] and used in [6.1]:

$$
z = \text{JumpReLU}(x W_\text{enc} + b_\text{enc}), \qquad \hat{x} = z\, W_\text{dec} + b_\text{dec},
$$

where a pre-activation counts as it is if it clears that feature's learned threshold, and as zero if not. This lesson's `utils.jumprelu_encode` is that rule, so you can use it as it is (or swap in your own from [6.1]).

> **One trap before we start.** The first token of every prompt is a beginning-of-sequence token, whose residual stream is about ten times larger than any other token's, and it behaves differently.
> SAEs are not trained to explain it, so everything below leaves it out, and every edit leaves it alone. `utils.valid_mask` marks the tokens that count: real tokens, not padding, not the first.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - load a released SAE

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Implement `load_gemma_scope_sae`. A released SAE lives in a folder of the Hub repository: `config.json` and `params.safetensors`.
Download both with the `download` function you're given (it is `hf_hub_download`, and it must be called with the repository, the file name and the pinned `revision`, so that the lesson always loads the same weights). Check that

- all five tensors `w_enc`, `w_dec`, `b_enc`, `b_dec` and `threshold` are there;
- the config says the architecture is `jump_relu`, and its `width` matches the decoder's shape `(width, d_model)`;
- the encoder has shape `(d_model, width)`;

and raise a `ValueError` if any check fails. Return the five tensors as float32 in a dict.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def load_gemma_scope_sae(repo_id: str, revision: str, artifact: str, download=hf_hub_download) -> dict[str, Tensor]:
    """Load one released SAE (a folder `artifact` of the repository `repo_id`, at `revision`) and check it."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    config_path = download(repo_id=repo_id, filename=f"{artifact}/config.json", revision=revision)
    params_path = download(repo_id=repo_id, filename=f"{artifact}/params.safetensors", revision=revision)
    config = json.loads(Path(config_path).read_text())
    params = load_file(params_path)
    names = ("w_enc", "w_dec", "b_enc", "b_dec", "threshold")
    missing = [name for name in names if name not in params]
    if missing:
        raise ValueError(f"the SAE file is missing {missing}")
    if config.get("architecture") != "jump_relu":
        raise ValueError(f"expected a JumpReLU SAE, got {config.get('architecture')!r}")
    width, d_model = params["w_dec"].shape
    if config.get("width") != width:
        raise ValueError(f"the config says width {config.get('width')}, the decoder has {width} rows")
    if tuple(params["w_enc"].shape) != (d_model, width):
        raise ValueError(f"the encoder should have shape {(d_model, width)}, not {tuple(params['w_enc'].shape)}")
    return {name: params[name].float() for name in names}
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_load_gemma_scope_sae(load_gemma_scope_sae)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`json.loads(Path(path).read_text())` reads the config and `safetensors.torch.load_file(path)` the tensors. `params["w_dec"].shape` is `(width, d_model)`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now we load the chat model, its SAE and 64 windows of ordinary web text (4,032 tokens, 3,968 of them counted: the first of each window is left out), our "neutral text". The text is what we'll measure the SAE's reconstruction on, and later what steering does to the model's perplexity.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

start = time.time()
chat_tokenizer, chat_model = utils.load_gemma("chat", device)
chat_sae = load_gemma_scope_sae(utils.SAE_REPOS["chat"], utils.SAE_REVISIONS["chat"], utils.SAE_ARTIFACT)
chat_sae = {name: tensor.to(device) for name, tensor in chat_sae.items()}
neutral = utils.load_neutral_text(chat_tokenizer, device)
neutral_mask = utils.valid_mask(neutral)
width, d_model = chat_sae["w_dec"].shape
print(f"SAE: {width:,} features on a {d_model}-dimensional residual stream; neutral text: {tuple(neutral['input_ids'].shape)} tokens")
print(f"decoder rows have length {chat_sae['w_dec'].norm(dim=-1).min():.3f} to {chat_sae['w_dec'].norm(dim=-1).max():.3f}; thresholds run from {chat_sae['threshold'].min():.0f} to {chat_sae['threshold'].max():.0f}")
resid_norm = utils.residuals(chat_model, neutral)[neutral_mask].norm(dim=-1).mean()
print(f"a typical residual-stream vector has length {resid_norm:.0f}, so a steering coefficient of 100 is a shift of about {100 / resid_norm:.1%}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What does the SAE lose?

Three numbers say how faithful an SAE is, and each answers a different question.

- **Fraction of variance unexplained (FVU):** how much of the residual stream's spread around its mean the reconstruction misses: $\sum \|x - \hat x\|^2 / \sum \|x - \bar x\|^2$. It is 0 for a perfect copy and 1 for an SAE that is no better than always answering "the mean".
- **L0:** how many features are on per token, on average. It is the SAE's price in sparsity.
- **Loss recovered:** the number papers report, from [6.1]. Run the model, but replace the layer-13 residual stream by the SAE's reconstruction, and compare the cross-entropy (the average surprise at the true next token):
  $(\text{CE}_\text{zero} - \text{CE}_\text{spliced}) / (\text{CE}_\text{zero} - \text{CE}_\text{clean})$, where "zero" replaces it by nothing. Go deeper:
  [0.7 Foundations Toolkit, Part 1](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) builds cross-entropy from scratch.

**Make a prediction first:** we splice the SAE into the model on ordinary text. What fraction of the model's loss survives: about 0.5, about 0.8, or above 0.95? And will the fraction of variance unexplained be small (under 0.05) or large (over 0.2)?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - reconstruction report

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Implement `reconstruction_report`.
It gets the residual stream `resid` of shape `(batch, position, d_model)`, the `feature_acts` of shape `(batch, position, n_features)` and the SAE's `reconstruction`, a boolean `mask` of the tokens that count, and the three cross-entropies (we compute them for you, because they need a forward pass).
Return a dict with `fvu`, `l0` (the mean number of features with activation above zero, over the counted tokens) and `loss_recovered`. Only the tokens in `mask` count towards the first two.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def reconstruction_report(
    resid: Float[Tensor, "batch pos d_model"],
    feature_acts: Float[Tensor, "batch pos n_features"],
    reconstruction: Float[Tensor, "batch pos d_model"],
    mask: Bool[Tensor, "batch pos"],
    ce_clean: float,
    ce_spliced: float,
    ce_zero: float,
) -> dict[str, float]:
    """FVU, L0 and loss recovered of an SAE, over the tokens in `mask`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    x, x_hat, acts = resid[mask], reconstruction[mask], feature_acts[mask]
    fvu = ((x - x_hat) ** 2).sum() / ((x - x.mean(0)) ** 2).sum()
    l0 = (acts > 0).float().sum(-1).mean()
    loss_recovered = (ce_zero - ce_spliced) / (ce_zero - ce_clean)
    return {"fvu": float(fvu), "l0": float(l0), "loss_recovered": float(loss_recovered)}
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_reconstruction_report(reconstruction_report)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Index with the mask first: `resid[mask]` has shape `(n_tokens, d_model)`. The mean in the denominator of the FVU is over tokens, `x.mean(0)`.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

neutral_resid = utils.residuals(chat_model, neutral)
neutral_acts = utils.feature_activations(chat_sae, neutral_resid)
reconstruction = utils.decode(chat_sae, neutral_acts)

splice = lambda r: utils.decode(chat_sae, utils.jumprelu_encode(chat_sae, r))
ce_clean = utils.mean_cross_entropy(chat_model, neutral)
ce_spliced = utils.mean_cross_entropy(chat_model, neutral, lambda start, end: splice)
ce_zero = utils.mean_cross_entropy(chat_model, neutral, lambda start, end: t.zeros_like)
report = reconstruction_report(neutral_resid, neutral_acts, reconstruction, neutral_mask, ce_clean, ce_spliced, ce_zero)
print(f"cross-entropy: clean {ce_clean:.3f}, spliced {ce_spliced:.3f}, zero-ablated {ce_zero:.3f}")
print(f"FVU {report['fvu']:.3f}   L0 {report['l0']:.1f}   loss recovered {report['loss_recovered']:.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

The spliced model has a cross-entropy of 4.748, against 4.191 for the clean model and 22.841 with the stream zeroed, so the SAE keeps **0.970 of the loss**.
Yet the fraction of variance unexplained is **0.298**: the reconstruction misses nearly a third of the stream's variance around its mean.
Both can be true because the later layers only read part of the residual stream, so much of the error sits in directions that matter little for the next token. The L0 is 22.3: about 22 of the 16,384 features are on per token.
If you predicted "above 0.95" for the loss, you were right. If you predicted an FVU under 0.05, this SAE is much lossier than that: a good loss recovered doesn't mean a faithful copy.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### How often does each feature fire?

A feature's **density** is the fraction of tokens on which it fires. The densities of all features add up to L0.
Features with density zero on a large sample are candidates for being dead. Densities matter again in Parts 2 and 4, where a control has to fire about as often as the feature it is compared with.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

density = (neutral_acts[neutral_mask] > 0).float().mean(0)  # one number per feature
never = int((density == 0).sum())
print(f"{never:,} of {width:,} features never fire on these {int(neutral_mask.sum()):,} tokens ({never / width:.0%})")
alive = density[density > 0]
print(f"the others fire on {alive.median():.2%} of tokens (median), between {alive.min():.2%} and {alive.max():.1%}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

10,939 of the 16,384 features (67%) never fire in these 3,968 tokens, and the rest fire on 0.13% of tokens at the median, with the most common firing on 71.4%.
"Never fires here" is a statement about a sample: a feature that fires once in 10,000 tokens will often be missed by 4,000 tokens, so most of these are rare features, not dead ones. Telling them apart takes far more text.
This matters for the next part: with 16,384 candidates and rare features among them, some feature will look good on any small set of prompts.
</details>

## Summary of 1️⃣

We loaded a released SAE at a pinned revision, spliced it into Gemma 3 1B and measured what it keeps (FVU, L0 and loss recovered), and counted how often each feature fires.
A released SAE is a lossy summary of the residual stream, good enough for the model to keep most of its loss, with a long tail of features that fire rarely.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Find and Test a Feature
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A feature for "technical"

Features come with no labels. A common way to find one for a concept is to take prompts that have the concept and prompts that don't, and look for the feature that fires on the first and not on the second. We use two kinds of prompt:

- **technical:** "Explain how a Python function validates its input before running."
- **narrative:** "Explain how a baker watches the rain fall on the green leaves."

Both kinds use the same three instruction frames ("Explain how ...", "Describe how ...", "Write a concise note on how ..."), so the frame can't tell them apart: only the content differs. We make three sets of 40 technical and 40 narrative prompts:
**discovery** (to choose a feature on), **held-out** (to test it on, which no choice ever sees) and a **quiz** set that waits until the end.
We also make 10 **near misses**: narrative subjects doing technical things ("Explain how a baker logs every call with a timestamp").

One number per prompt and feature makes the comparison easy: the feature's **largest activation over the prompt's tokens**.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

prompt_sets = utils.make_prompt_sets()
discovery_prompts, discovery_labels = utils.prompts_and_labels(prompt_sets["discovery"])
heldout_prompts, heldout_labels = utils.prompts_and_labels(prompt_sets["heldout"])
near_miss_prompts = prompt_sets["near_miss"]
for name, prompts in (("technical", prompt_sets["discovery"]["technical"]), ("narrative", prompt_sets["discovery"]["narrative"]), ("near miss", near_miss_prompts)):
    print(f"{name:<10}", *prompts[:2], sep="\n    ")


def score_prompts(prompts: list[str]):
    """Per-prompt, per-feature scores (largest activation over the prompt's tokens), plus the activations and tokens."""
    inputs = utils.tokenize(chat_tokenizer, prompts, device)
    acts = utils.feature_activations(chat_sae, utils.residuals(chat_model, inputs))
    return utils.prompt_feature_scores(acts, utils.valid_mask(inputs)), acts, inputs


discovery_scores, _, _ = score_prompts(discovery_prompts)
heldout_scores, heldout_acts, heldout_inputs = score_prompts(heldout_prompts)
near_miss_scores, near_miss_acts, near_miss_inputs = score_prompts(near_miss_prompts)
print(f"\nscores: {tuple(discovery_scores.shape)} (prompts, features) for discovery, {tuple(heldout_scores.shape)} for held-out")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - select a feature by mean difference

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Implement `select_feature_by_mean_difference`: for each feature, the mean score on the labelled prompts minus the mean score on the others. Return the index of the feature with the largest difference, as a Python `int`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def select_feature_by_mean_difference(scores: Float[Tensor, "prompt feature"], labels: Bool[Tensor, " prompt"]) -> int:
    """The feature whose mean score is largest on the labelled prompts relative to the others."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    difference = scores[labels].mean(0) - scores[~labels].mean(0)
    return int(difference.argmax())
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_feature_selection(select_feature_by_mean_difference)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Boolean-index the rows: `scores[labels]` and `scores[~labels]`, each averaged over the prompt axis. `argmax` of the difference gives the feature.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the AUC

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

How well does a score separate two classes? The **AUC** pairs every technical prompt with every narrative one, and is the share of pairs in which the technical prompt scores higher, with a tie counting as half a win: 1 for a perfect detector, 0.5 for a coin flip.
Implement `roc_auc(scores, labels)` for one feature (a 1-D tensor of scores). Compare every positive with every negative: a win counts 1, a **tie counts one half**.
Many of our scores are exactly zero (the feature is off), so how ties are counted changes the answer.
Return a plain Python `float`. Later cells call your function with scores on the GPU and labels on the CPU.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def roc_auc(scores: Float[Tensor, " prompt"], labels: Bool[Tensor, " prompt"]) -> float:
    """Probability that a random labelled prompt outscores a random other one, counting ties as one half."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    positive, negative = scores[labels], scores[~labels]
    wins = (positive[:, None] > negative[None, :]).float().mean()
    ties = (positive[:, None] == negative[None, :]).float().mean()
    return float(wins + 0.5 * ties)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_roc_auc(roc_auc)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`positive[:, None] > negative[None, :]` is a matrix of every comparison. Its mean is the fraction of wins. Do the same with `==` for ties.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

FEATURE = select_feature_by_mean_difference(discovery_scores, discovery_labels)
difference = discovery_scores[discovery_labels].mean(0) - discovery_scores[~discovery_labels].mean(0)
print(f"selected feature {FEATURE}: mean score {discovery_scores[discovery_labels, FEATURE].mean():.0f} on technical discovery prompts, {discovery_scores[~discovery_labels, FEATURE].mean():.0f} on narrative")
print(f"discovery AUC {roc_auc(discovery_scores[:, FEATURE], discovery_labels):.3f}; runners-up by mean difference: {[int(i) for i in difference.topk(5).indices[1:]]}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
That AUC is on the prompts we chose the feature on, which proves little: we picked the best of 16,384 features for these very prompts. The question is whether the feature still works on prompts the choice never saw, and how much better than chance a score like that is.

> **First use: a permutation null.** To know how big an AUC chance alone can produce, shuffle the labels (which breaks any link between the scores and the classes, and keeps how many prompts there are of each), compute the AUC, and repeat.
> The shuffled AUCs form a **null distribution**: what "no relationship" looks like for this exact data. An AUC far outside it is evidence; one inside it is nothing. Go deeper:
> [0.7 Foundations Toolkit, Part 5](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) builds the permutation null by hand, and shows the trap of twenty tests of nothing.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - a permutation null

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `permutation_null(scores, labels, auc_fn, n, seed)`: `n` times, shuffle the labels (a random permutation, from a `t.Generator` seeded with `seed`), compute `auc_fn(scores, shuffled_labels)`, and return the `n` values as a tensor.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def permutation_null(scores: Tensor, labels: Tensor, auc_fn, n: int = 200, seed: int = 0) -> Tensor:
    """`n` AUCs of the scores against shuffled labels."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    generator = t.Generator().manual_seed(seed)
    values = [auc_fn(scores, labels[t.randperm(len(labels), generator=generator)]) for _ in range(n)]
    return t.tensor(values)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_permutation_null(permutation_null, roc_auc)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`t.randperm(len(labels), generator=generator)` is a random reordering. Index the labels with it. Draw a fresh permutation on every pass of the loop.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

matched_features = utils.density_matched_features(density, FEATURE)  # every feature that fires about as often as ours on neutral text
heldout_auc = roc_auc(heldout_scores[:, FEATURE], heldout_labels)
null = permutation_null(heldout_scores[:, FEATURE], heldout_labels, roc_auc, n=200)
matched_aucs = np.array([roc_auc(heldout_scores[:, f], heldout_labels) for f in matched_features])
matched_silent = int((heldout_scores[:, matched_features].max(0).values == 0).sum())
technical_vs_near_miss = roc_auc(
    t.cat([heldout_scores[heldout_labels, FEATURE], near_miss_scores[:, FEATURE]]),
    t.tensor([True] * int(heldout_labels.sum()) + [False] * len(near_miss_prompts)),
)
print(f"held-out AUC of feature {FEATURE}: {heldout_auc:.3f}")
print(f"  shuffled labels (200 shuffles): mean {null.mean():.3f}, largest {null.max():.3f}")
print(f"  the {len(matched_features)} features of the same density: {matched_silent} never fire on these prompts (AUC 0.5); the rest run from {matched_aucs.min():.3f} to {matched_aucs.max():.3f}")
print(f"  further from 0.5 than feature {FEATURE}: {int((np.abs(matched_aucs - 0.5) > abs(heldout_auc - 0.5)).sum())}")
print(f"  technical prompts against the 10 near misses: {technical_vs_near_miss:.3f}")
fires = lambda scores: int((scores[:, FEATURE] > 0).sum())
print(f"the feature fires on {fires(heldout_scores[heldout_labels])} of 40 held-out technical prompts, {fires(heldout_scores[~heldout_labels])} of 40 narrative ones and {fires(near_miss_scores)} of 10 near misses")
utils.plot_auc_with_null(heldout_auc, null.numpy(), matched_aucs, technical_vs_near_miss)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/auc_null.png" width="800">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

The held-out AUC of feature 16 is 0.904: the technical prompt wins in 90.4% of the pairs, with a tie counting as half a win. (The feature stays at zero on 7 of the 40 technical prompts, so many pairs are ties.) The shuffled-label null is centred at 0.503 and its largest value in 200 shuffles is 0.658, so 0.904 is far outside what chance gives.
The feature's AUC fell from 0.948 on the discovery prompts to 0.904 on the held-out ones. We expect some drop from choosing the best of 16,384 features on one sample. With 80 prompts some of it may also be chance, and these two numbers can't tell the two apart.

The 76 features of the same density are a second control. 17 of them never fire on these prompts, so their AUC is 0.5 whatever they mean. The others run from 0.008 to 0.875.
The one at 0.008 is a nearly perfect **narrative** detector, the only one further from 0.5 than feature 16: an AUC far below 0.5 is as informative as one far above it, with the classes swapped.
A feature you didn't choose is not always at chance, because with 16,384 features and two kinds of prompt, plenty of features separate the kinds by luck of what they happen to like. That is why the choice has to be tested on prompts it never saw.

The feature fires on 33 of 40 technical prompts, so it misses 7. It fires on 2 of 40 narrative prompts and on 1 of the 10 near misses.
The AUC of technical prompts against the near misses is 0.899, about the same as against the narrative ones, as if the feature could tell who a sentence is about. But ten prompts are few. Next we take a hundred.
</details>

### Does it beat a list of words?

A feature is only worth having as a detector if it can do something that a simpler one can't. Here is about the simplest: collect the words that occur in the technical discovery prompts and in none of the narrative ones, and count how many of them a prompt contains. It needs no model and no SAE.

We test both detectors on the held-out prompts, and then on **100 near misses**. A near miss puts one of our 30 narrative subjects in front of one of our 30 technical phrases, which gives 900 pairs. We shuffled them once and took the first ten above. Now we take the first hundred, so the ten are among them.

Is a difference between the two detectors more than luck? For that we use a **bootstrap**: draw the prompts again with replacement, 2,000 times, and see how much the difference changes. [0.7 Foundations Toolkit, Part 5](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) builds one by hand.

**Make a prediction first:** which of the two wins on the held-out prompts, and which on the near misses?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

words_of = lambda prompt: re.findall("[a-z]+", prompt.lower())
vocabulary = {kind: {word for prompt in prompts for word in words_of(prompt)} for kind, prompts in prompt_sets["discovery"].items()}
word_list = vocabulary["technical"] - vocabulary["narrative"]
count_words = lambda prompts: t.tensor([float(sum(word in word_list for word in words_of(prompt))) for prompt in prompts])
print(f"{len(word_list)} words, for example {sorted(word_list)[::20]}")

more_near_misses = utils.make_prompt_sets(n_near_miss=100)["near_miss"]  # the same shuffle as before, so it starts with our ten
assert more_near_misses[:10] == near_miss_prompts
for name, others in (("40 narrative prompts", prompt_sets["heldout"]["narrative"]), ("100 near misses", more_near_misses)):
    both, labels = prompt_sets["heldout"]["technical"] + others, t.arange(40 + len(others)) < 40
    feature_scores, word_scores = score_prompts(both)[0][:, FEATURE].cpu(), count_words(both)
    generator = t.Generator().manual_seed(0)
    redraw = lambda: t.cat([t.randint(40, (40,), generator=generator), 40 + t.randint(len(others), (len(others),), generator=generator)])
    leads = t.tensor([roc_auc(word_scores[drawn], labels) - roc_auc(feature_scores[drawn], labels) for drawn in (redraw() for _ in range(2000))])
    low, high = leads.quantile(t.tensor([0.025, 0.975])).tolist()
    feature_auc, list_auc = roc_auc(feature_scores, labels), roc_auc(word_scores, labels)
    print(f"40 held-out technical prompts against {name}: AUC of the word list {list_auc:.3f}, of the feature {feature_auc:.3f}")
    print(f"   the list leads by {list_auc - feature_auc:+.3f} (95% interval {low:+.3f} to {high:+.3f})")
    print(f"   of the {len(others)}, {int((word_scores[40:] > 0).sum())} contain a word from the list and {int((feature_scores[40:] > 0).sum())} fire the feature")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Answer - which of the two wins?</summary>

On the held-out prompts the list wins, with an AUC of 1.000 against 0.904. Every technical prompt contains at least one of its 138 words, and no narrative prompt does.
The held-out prompts are new combinations, but nearly all of them reuse a subject or a phrase from the discovery prompts, so a list of words can hardly miss. A high held-out AUC says that a feature goes with our label. It doesn't say that we needed an SAE to find it.

On the 100 near misses the list gets 0.814 and the feature 0.770. The list leads by 0.044, but the interval runs from -0.083 to +0.179, so these prompts can't tell us which of the two is better.
Of the 100, 94 contain at least one word from the list, and 50 fire the feature. All of them are drawn from the same 30 subjects and 30 phrases, so none of this says anything about other topics or styles.

Now compare that with the ten near misses above. They are the first ten of these hundred, only one of them fired the feature, and its AUC of 0.899 looked like a clear strength. It was a small sample.
</details>

The list gives a word the same point wherever it stands. **Does the feature, too, fire on the same words whatever comes before them?** We take each of the 30 technical phrases, put four technical and four narrative subjects in front of it, and look only at the tokens of the phrase itself, up to its full stop. No other set of prompts in this lesson uses these pairs, the quiz included.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

for prompt in ("Explain how a unit test compares two versions of a file.", "Explain how a beekeeper compares two versions of a file."):
    _, pair_acts, pair_inputs = score_prompts([prompt])
    fired = {chat_tokenizer.decode([token]): round(float(value)) for token, value in zip(pair_inputs["input_ids"][0, 1:], pair_acts[0, 1:, FEATURE]) if value > 0}
    print(f"{prompt}  the feature fires on: {fired or 'nothing'}")

same_phrases, phrase_lengths = utils.same_phrases_two_subjects(chat_tokenizer)
on_phrase = {}  # the largest activation on the phrase's own tokens, which are the last ones of the prompt: (phrase, subject)
for kind, prompts in same_phrases.items():
    _, phrase_acts, _ = score_prompts(prompts)
    on_phrase[kind] = t.stack([values[-length:, FEATURE].max() for values, length in zip(phrase_acts, phrase_lengths)]).view(30, 4).cpu()
    print(f"after a {kind} subject, the feature fires on the phrase in {int((on_phrase[kind] > 0).sum())} of 120 prompts")
gain = on_phrase["technical"].mean(1) - on_phrase["narrative"].mean(1)
silent = t.cat([on_phrase["technical"], on_phrase["narrative"]], dim=1).max(1).values == 0
print(f"of the 30 phrases, {int((gain > 0).sum())} get a higher mean activation after a technical subject, {int((gain < 0).sum())} after a narrative one, and {int(silent.sum())} get none after any subject")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Answer - does it matter what comes before?</summary>

It does, for this feature. After a technical subject the feature fires on the phrase in 93 of 120 prompts, and after a narrative one in 56 of 120, on the very same words. Of the 30 phrases, 22 get a higher mean activation after a technical subject, and 7 after a narrative one.
For example, it fires at 90 on ' file' when a unit test compares the two versions, and not at all when a beekeeper does.
The feature reads the residual stream after layer 13, and by then the model has read the words before the phrase. The list gives the phrase itself the same points both times.

It's a tendency, not a rule. You can look for exceptions in "Your own prompt" at the end of this part: keep the end of a sentence, and change who does it.
</details>

### The warning: a feature chosen and tested on the same prompts

With 16,384 features and 80 prompts, some feature will separate *any* labelling by luck. To see it, we choose the feature that best separates **shuffled** labels on the discovery prompts, and test it on the held-out prompts.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

shuffled_labels = discovery_labels[t.randperm(len(discovery_labels), generator=t.Generator().manual_seed(1))]
lucky = select_feature_by_mean_difference(discovery_scores, shuffled_labels)
print(f"best feature for shuffled labels: {lucky}")
print(f"  AUC on the discovery prompts it was chosen on: {roc_auc(discovery_scores[:, lucky], shuffled_labels):.3f}")
print(f"  AUC on the held-out prompts, true labels:       {roc_auc(heldout_scores[:, lucky], heldout_labels):.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

The best feature for shuffled labels, 13193, has an AUC of 0.598 on the discovery prompts it was chosen on, and 0.480 on the held-out ones, where it is at chance.
The inflation is modest here, because choosing by the mean difference of a raw score picks rare, large features and 80 prompts is quite a few.
The direction is the point: the number on the prompts you chose on always flatters, and only the held-out number is evidence. Feature 16 fell from 0.948 to 0.904 in the same way.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - top-activating examples

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

An AUC says that a feature separates the classes, not what it responds to. The standard look is at its **top-activating examples**: the tokens where it fires hardest.
Implement `top_activating_examples(feature_acts, mask, feature, k)`, which returns the `k` largest activations of one feature over the tokens in `mask`, as `(prompt_index, token_index, value)` tuples, largest first.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def top_activating_examples(
    feature_acts: Float[Tensor, "batch pos n_features"], mask: Bool[Tensor, "batch pos"], feature: int, k: int = 5
) -> list[tuple[int, int, float]]:
    """The `k` largest activations of `feature` over the tokens in `mask`: (prompt, token position, value)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    values = feature_acts[..., feature].masked_fill(~mask, float("-inf"))
    top = values.flatten().topk(k)
    prompts, positions = t.unravel_index(top.indices, values.shape)
    return [(int(p), int(q), float(v)) for p, q, v in zip(prompts, positions, top.values)]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_top_activating_examples(top_activating_examples)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Set the activations at masked tokens to `-inf` so that they can never be among the top, then take `topk` of the flattened tensor and convert the flat indices back with `t.unravel_index`.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def show_examples(acts: Tensor, inputs: dict, prompts: list[str], k: int = 6, feature: int = FEATURE) -> None:
    for prompt_index, position, value in top_activating_examples(acts, utils.valid_mask(inputs), feature, k):
        ids = inputs["input_ids"][prompt_index]
        tokens = [chat_tokenizer.decode([i]) for i in ids]
        pieces = [tok if j != position else f"[[{tok}]]" for j, tok in enumerate(tokens) if inputs["attention_mask"][prompt_index, j]]
        print(f"{value:7.0f}  {''.join(pieces)[5:]}")


print(f"feature {FEATURE}: top activations on the held-out prompts ([[token]] is where it fires)")
show_examples(heldout_acts, heldout_inputs, heldout_prompts)
print("\nits narrative and near-miss activations:")
narrative_acts = heldout_acts[~heldout_labels.to(device)]
show_examples(narrative_acts, {k: v[~heldout_labels.to(device)] for k, v in heldout_inputs.items()}, heldout_prompts, k=2)
show_examples(near_miss_acts, near_miss_inputs, near_miss_prompts, k=2)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

On technical prompts the feature fires on a noun that completes a computing phrase: "locks a shared **resource**", "serialises an **object**", "reads a configuration **file**", "an attention **layer**", "a unit **test**".
It does not fire on "Explain" or on the instruction frame (zero on your prompt's first token), so it isn't a frame detector.
On narrative prompts it fires on " lantern" in "lights a lantern as the evening festival begins" (125 and 89, weaker than the technical 220 to 370), and on " integers" in a near miss (91), while "a version of a file" in another near miss gets zero.
So "technical" is our label for it. What we see is narrower: words inside computing phrases, often the noun that ends one (" object", " file"). Not all of them fit (" shared" is an adjective), and one we can't explain at all: why a lantern? Try your own prompt below, and remember the 7 technical prompts it missed.
</details>

## Try it yourself - your own prompt

Change `YOUR_PROMPT` and see what the feature does on it. Try a technical prompt in an unusual style, a story with a technical word in it, or something in another language.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

YOUR_PROMPT = "Explain how a lighthouse keeper compiles the weather log into a database."
your_scores, your_acts, your_inputs = score_prompts([YOUR_PROMPT])
print(f"feature {FEATURE} fires at {your_scores[0, FEATURE]:.0f} on your prompt (typical technical: {heldout_scores[heldout_labels, FEATURE].median():.0f}, narrative: {heldout_scores[~heldout_labels, FEATURE].median():.0f})")
if your_scores[0, FEATURE] > 0:
    show_examples(your_acts, your_inputs, [YOUR_PROMPT], k=3)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

We chose a feature on 80 discovery prompts, tested it on 80 held-out prompts with an AUC, put it next to a 200-shuffle null, every feature of the same density and a plain list of words, and looked at where it fires.
A choice among 16,384 features needs this: on the prompts it was chosen on, even the best feature for shuffled labels looks good.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ What Does It Write?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Detecting is not writing

Part 2 asked when the feature fires. A feature is also a **direction the model reads from, and a direction it writes to**: its decoder row $d_i$ is added to the residual stream in proportion to the feature's activation.
If we ignore the layers after 13, which can change everything, the direct effect on the output is simple.
The final layer norm scales each coordinate, then the unembedding matrix turns the residual stream into logits, so the effect on token $v$'s logit of one unit of the feature is

$$
\text{effect}_v = \big( d_i \odot (1 + g) \big) \cdot W_U[v],
$$

where $g$ is the final norm's learned scale (Gemma's norm multiplies by $1 + g$) and $W_U[v]$ the unembedding row of token $v$.
The norm also divides by the root-mean-square of the residual stream's coordinates. We use its value at layer 13, about 183, as a stand-in for the one at the last layer, so we measure the effect of **adding 100 units** of the feature, which is a shift of about 1.6% of a typical residual vector.
This is the **direct logit attribution** of [1.2], for a feature instead of a head. We fold the scales into the unembedding for you.

**Make a prediction first:** the feature separates technical prompts from narrative ones. Will the tokens it writes up be technical words, or something else? What about the tokens it writes down?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - direct logit attribution

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `direct_logit_attribution(direction, unembed, k)`: the effect of every token, `unembed @ direction`, the ids of the `k` tokens it raises most (largest first) and of the `k` it lowers most (most negative first), and the effects.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def direct_logit_attribution(direction: Float[Tensor, " d_model"], unembed: Float[Tensor, "vocab d_model"], k: int = 10):
    """The effect of one unit of `direction` on every token's logit, and the ids of the `k` tokens most raised and most lowered."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    effects = unembed @ direction
    top = effects.topk(k).indices
    bottom = (-effects).topk(k).indices
    return top, bottom, effects
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_direct_logit_attribution(direct_logit_attribution)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`unembed @ direction` has one number per token. The tokens lowered most are the ones with the largest `-effects`.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

rms = float(neutral_resid[neutral_mask].norm(dim=-1).mean()) / d_model**0.5  # the final norm divides by the residual's root-mean-square
unembed = chat_model.lm_head.weight.detach().float() * (1 + chat_model.model.norm.weight.detach().float()) * (100 / rms)
direction = chat_sae["w_dec"][FEATURE]
top_ids, bottom_ids, effects = direct_logit_attribution(direction, unembed, k=40)
print("writes up:  ", [chat_tokenizer.decode([i]) for i in top_ids[:15]])
print("writes down:", [chat_tokenizer.decode([i]) for i in bottom_ids[:15]])
random_effects = (utils.random_directions(200, d_model, seed=0).to(device) @ unembed.T).abs().max(-1).values
random_range = float(random_effects.median())
print(f"the largest effect of a random unit direction is {random_range:.2f} (median over 200); this feature's: {effects.max():.2f} up and {effects.min():.2f} down")
positive_ids = utils.readable_token_ids(chat_tokenizer, effects, True)
negative_ids = utils.readable_token_ids(chat_tokenizer, effects, False)
print("readable words it writes up:  ", [chat_tokenizer.decode([i]) for i in positive_ids])
print("readable words it writes down:", [chat_tokenizer.decode([i]) for i in negative_ids])
utils.plot_logit_effects(
    [chat_tokenizer.decode([i]) for i in positive_ids], effects[positive_ids].tolist(),
    [chat_tokenizer.decode([i]) for i in negative_ids], effects[negative_ids].tolist(), random_range,
)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/logit_effects.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

The six readable words it writes up are ' function', ' functions', ' runtime', ' invoked', ' using' and ' parsing' (the next two, in Korean and Chinese, mean "method" and "call"). They are programming words.
The words it writes down are 'improvement', 'political', ' realignment', ' plateau', 'SOC' and 'FOV': policy and economics words, not the narrative words you might have guessed. So here detecting and writing agree in kind, at least at the extreme tokens.

Three cautions. First, the effects are small: adding 100 units moves the logit of its top token by 0.43 and of its lowest by -0.50, less than the largest effect of a typical random direction (0.70).
The feature's extremes are not extreme in size, and a random direction also has six most-raised words, just unrelated ones. What stands out is that the words cohere.
Second, we ignored the 12 layers after this one, so this says what the feature writes directly, not what it does to the output. Part 4 measures that.
Third, the sentence "it makes the model more technical" has no support yet: we have shown which six words it favours, not what text results.
</details>

## Summary of 3️⃣

We computed the direct effect of the feature on every token's logit, and read the tokens at both ends against the effect of a random direction. Detecting and writing are separate questions, and each needs its own check.
We carry the six readable words it raises and the six it lowers into Part 4, where they define the target we steer towards.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Steer, Ablate, Side Effects
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Two edits and a score

Reading a feature is correlational. The causal test is to change the residual stream and see what the model does. Two edits, both at layer 13 and at every real token:

- **steering** adds a multiple of the decoder row: $x \leftarrow x + c\, d_i$, where $c$ is the coefficient;
- **ablation** removes what the feature contributed: $x \leftarrow x - f \cdot z_i\, d_i$, where $z_i$ is the feature's activation on that token and $f$ the fraction removed (1 removes all of it).

We need a number for "did it work". The **target score** is the model's next-token logit for the six words the feature writes up, averaged, minus the same for the six it writes down, averaged: it measures whether the model is pushed the way Part 3 said.
It is an easy target for steering (we add the very direction that moves it, so that moving the target is no surprise), so what teaches here are the controls and the cost.

We evaluate steering on the held-out **narrative** prompts, where the feature is mostly off, and ablation on the held-out **technical** ones, where it is on. The cost is the model's **perplexity** on the neutral text from Part 1:
$e^{\text{cross-entropy}}$, roughly the number of tokens the model is choosing between at each step. 66 means as if it were choosing among 66 equally likely tokens, and 130 means the text has got a lot harder to predict. Go deeper:
[0.7 Foundations Toolkit, Part 1](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb).

Two controls tell us what steering does *in general*: a **random feature of the same density** (one that fires about as often on neutral text), and a **random direction of the same length** as a decoder row (1, since decoder rows are unit-length). We start with five draws of each.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - steer and ablate

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `steer_residual(resid, direction, coefficient)`, which adds `coefficient * direction` at every position (and does not modify its input), 
and `ablate_feature(resid, feature_acts, direction, fraction)`, which subtracts `fraction * feature_acts * direction`, where `feature_acts` has shape `(batch, position)`: the feature's activation on each token of the clean run, so that the feature is removed where it fires and nowhere else.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def steer_residual(resid: Float[Tensor, "batch pos d_model"], direction: Float[Tensor, " d_model"], coefficient: float) -> Float[Tensor, "batch pos d_model"]:
    """Add `coefficient` times `direction` to the residual stream at every position."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return resid + coefficient * direction
    # END SOLUTION


def ablate_feature(
    resid: Float[Tensor, "batch pos d_model"], feature_acts: Float[Tensor, "batch pos"], direction: Float[Tensor, " d_model"], fraction: float = 1.0
) -> Float[Tensor, "batch pos d_model"]:
    """Remove `fraction` of what the feature adds: subtract `fraction * feature_acts * direction`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return resid - fraction * feature_acts[..., None] * direction
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_steer_residual(steer_residual)
    tests.test_ablate_feature(ablate_feature)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Broadcasting does the work: `direction` has shape `(d_model,)` and is added to every position, and `feature_acts[..., None]` has shape `(batch, pos, 1)`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the dose curve

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

A **dose curve** measures the effect at several strengths. Implement `steering_dose_curve(measure, direction, coefficients, steer_fn)`.
For each coefficient, build the edit `lambda resid: steer_fn(resid, direction, coefficient)`, call `measure(edit)`, which returns a pair `(target score, perplexity)`, and collect the pairs in an array of shape `(len(coefficients), 2)`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def steering_dose_curve(measure, direction: Tensor, coefficients: list[float], steer_fn) -> np.ndarray:
    """(target score, perplexity) at each steering coefficient: an array of shape (len(coefficients), 2)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    rows = []
    for coefficient in coefficients:
        edit = lambda resid, c=coefficient: steer_fn(resid, direction, c)
        rows.append(measure(edit))
    return np.array(rows, dtype=float)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_steering_dose_curve(steering_dose_curve, steer_residual)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

If you build the edit with a `lambda` inside a loop, bind the loop variable as a default argument (`lambda resid, c=coefficient: ...`), or every edit will use the last coefficient.
</details>

Now the measurements: the target score on the held-out narrative prompts and the perplexity on neutral text, with and without an edit. Then the dose curves of the feature and its controls.

**Make a prediction first:** we steer with coefficients 0, 50, 100, 200 and 300. When the coefficient doubles from 100 to 200, will the target score move twice as far, less than twice (it saturates), or will the model's perplexity blow up first?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

narrative_inputs = utils.tokenize(chat_tokenizer, prompt_sets["heldout"]["narrative"], device)
technical_inputs = utils.tokenize(chat_tokenizer, prompt_sets["heldout"]["technical"], device)


def target_score(logits: Tensor) -> float:
    """Mean logit of the words the feature writes up minus the mean logit of the words it writes down."""
    return float((logits[:, positive_ids].mean(-1) - logits[:, negative_ids].mean(-1)).mean())


def measure(edit) -> tuple[float, float]:
    """(target score on held-out narrative prompts, perplexity on neutral text) with an edit of the residual stream."""
    target = target_score(utils.last_logits(chat_model, narrative_inputs, edit))
    perplexity = math.exp(utils.mean_cross_entropy(chat_model, neutral, lambda start, end: edit))
    return target, perplexity


base_target, base_perplexity = measure(None)
print(f"no edit: target score {base_target:.2f} on narrative prompts, perplexity {base_perplexity:.1f} on neutral text")

COEFFICIENTS = [0, 50, 100, 200, 300]
random_features = utils.draw_features(matched_features, 5, seed=1)
random_dirs = utils.random_directions(5, d_model, seed=0).to(device)
curves = {"feature": steering_dose_curve(measure, direction, COEFFICIENTS, steer_residual)}
curves["random feature"] = np.stack([steering_dose_curve(measure, chat_sae["w_dec"][f], COEFFICIENTS, steer_residual) for f in random_features])
curves["random direction"] = np.stack([steering_dose_curve(measure, v, COEFFICIENTS, steer_residual) for v in random_dirs])


def summarise(curve: np.ndarray, column: int, relative: bool):
    values = curve[..., column] - (base_target if relative else 0)
    return (values, values, values) if values.ndim == 1 else (values.mean(0), values.min(0), values.max(0))


utils.plot_dose_curve(
    COEFFICIENTS,
    {name: summarise(curve, 0, True) for name, curve in curves.items()},
    {name: summarise(curve, 1, False) for name, curve in curves.items()},
    base_perplexity,
)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/dose_curve.png" width="1000">
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

rows = {"coefficient": COEFFICIENTS}
rows["feature: change in target"] = (curves["feature"][:, 0] - base_target).round(2)
rows["random features: mean change [min, max]"] = [f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]" for m, lo, hi in zip(*summarise(curves["random feature"], 0, True))]
rows["random directions: mean change [min, max]"] = [f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]" for m, lo, hi in zip(*summarise(curves["random direction"], 0, True))]
rows["feature: perplexity"] = curves["feature"][:, 1].round(1)
rows["random features: mean perplexity [min, max]"] = [f"{m:.1f} [{lo:.1f}, {hi:.1f}]" for m, lo, hi in zip(*summarise(curves["random feature"], 1, False))]
rows["random directions: mean perplexity [min, max]"] = [f"{m:.1f} [{lo:.1f}, {hi:.1f}]" for m, lo, hi in zip(*summarise(curves["random direction"], 1, False))]
import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
display(pd.DataFrame(rows).set_index("coefficient").T)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

The feature moves the target score by 0.29, 0.61, 1.31 and 2.10 at coefficients 50, 100, 200 and 300. From 100 to 200 the effect more than doubles (0.61 to 1.31), and from 200 to 300 it grows 1.6 times for a 1.5 times larger dose: no sign of saturation.
Meanwhile perplexity barely moves, from 66.1 to 66.3 and 68.1, then 71.4 at 300 (8% higher).

The controls say what is specific.
The five random features of the same density move the target by -0.21 on average at 300, and range from -1.49 to +1.49. The five random directions average +0.10, but only because ups and downs cancel: they range from -1.38 to +1.26.
A control can move this target either way, because every push changes the logits of some words. The feature's +2.10 lies outside both ranges.
The cost isn't specific to our feature, and it varies. At 300 every one of the five random directions costs more than ours (75.0 to 84.5, against 71.4). Of the random features one costs nothing and one costs far more (66.0 to 111.1).
All of this from a push that is only 5% of a typical residual vector's length.

But look at how the target was made. We push along a direction, and score the words that this same direction writes. So does +2.10 say something about feature 16, or about how we chose the words? The next step takes that apart.
And whatever it says, we never generated any text, so the curve doesn't show that the model writes more technically.
</details>

### Is feature 16 special?

Feature 16 lies outside the range of all five draws of both controls. How much is that worth? If it were nothing special, just one of six features drawn from the same pot, it would still come out on top one time in six.

We don't have to draw. We can steer with **every** feature that fires about as often as feature 16 (76 in our run; rounding on your GPU can add or drop one or two), and with 200 random directions, all at +300 on the same 40 narrative prompts.

**Make a prediction first:** how many of the 76 features move the target score by more than 1, in either direction? And how many raise it more than feature 16's 2.10?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

directions = {
    "feature": direction[None],
    "matched": chat_sae["w_dec"][matched_features],
    "random": utils.random_directions(200, d_model, seed=0).to(device),
}
LABELS = {"matched": "features of the same density", "random": "random directions"}


def contrast(logits: Tensor, up: list[int], down: list[int]) -> Tensor:
    """The mean logit of the words `up` minus the mean logit of the words `down`."""
    return logits[..., up].mean(-1) - logits[..., down].mean(-1)


def steer_each(vectors: Tensor, keep, coefficient: float = 300) -> Tensor:
    """Steer the narrative prompts along each vector in turn, and stack what `keep` takes from the logits of each run."""
    edits = [lambda resid, v=v: steer_residual(resid, v, coefficient) for v in vectors]
    return t.stack([keep(utils.last_logits(chat_model, narrative_inputs, edit)).cpu() for edit in edits])


# One run per direction. We keep the change of every token's logit, averaged over the 40 prompts.
unsteered = utils.last_logits(chat_model, narrative_inputs)
moved = {name: steer_each(vectors, lambda logits: (logits - unsteered).mean(0)) for name, vectors in directions.items()}

away = {name: contrast(change, positive_ids, negative_ids).numpy() for name, change in moved.items()}
print(f"feature {FEATURE} at +300: {away['feature'][0]:+.2f}")
for name, label in LABELS.items():
    values = away[name]
    print(
        f"{len(values)} {label}: mean {values.mean():+.2f}, from {values.min():+.2f} to {values.max():+.2f}; "
        f"{(np.abs(values) > 1).sum()} move the target by more than 1, {(values > away['feature'][0]).sum()} raise it more than feature {FEATURE}"
    )
furthest = np.argsort(-np.abs(away["matched"]))[:3]
print("the features that move it furthest:", ", ".join(f"{matched_features[i]} ({away['matched'][i]:+.2f})" for i in furthest))
utils.plot_against_feature(
    [("features of the same density", away["matched"], "random feature"), ("random directions", away["random"], "random direction")],
    away["feature"][0], f"change in the score on feature {FEATURE}'s words",
)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/away.png" width="800">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Answer - does anything else move the target?</summary>

19 of the 76 features move the target by more than 1, one in four, and so do 53 of the 200 random directions. The averages hide this (+0.20 and +0.02), because pushes up and pushes down cancel: look at the spread of your controls, not only at their mean.

None raises the target more than feature 16, though features 5619 (+2.01) and 249 (+1.99) trail it by only 0.09 and 0.11, and feature 153 moves it further the other way (-3.30). First of 77 is better evidence than beating five.

But who picked the words? The target is made of the words that feature 16's own decoder row writes. Feature 16 played at home, and all the others played away.
</details>

### Everyone on their own words

Let's give the others the same advantage, and score each feature and each random direction on the six readable words that *its own* direct effect raises most and the six it lowers most, by the rule of Part 3.
We need no new runs: `moved` holds the change of every token's logit for every push, so we only have to read it at other words.

And why stop at each direction's own words? If we push along every direction and read everyone's words, we get a square, with one row for each push and one column for each set of words:

| | words of A | words of B | words of C |
|---|---|---|---|
| **push along A** | A on its own words | | |
| **push along B** | | B on its own words | |
| **push along C** | | | C on its own words |

Feature 16's column is the experiment you just saw: everyone on feature 16's words. The diagonal is everyone on their own.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - everyone on everyone's words

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Implement `push_square`, which returns the square. Entry `(i, j)` says how far a push along direction `i` moves the contrast between direction `j`'s own words:

- direction `j`'s words are the ones it moves most by its **direct effect** (Part 3). `pick_words(effects, True)` returns the ids of the readable words with the largest effects, and `pick_words(effects, False)` those with the smallest;
- `changes[i]` holds the change of every token's logit after a push along direction `i`. The contrast is its mean over the words that direction `j` raises, minus its mean over the words that direction `j` lowers. `changes` is on the CPU, and the square should be, too.

**Make a prediction first:** a random direction is a list of random numbers, and means nothing to anybody. How many of the 200 random directions will move their own words further than feature 16 moves its own: none, about ten, about seventy, or nearly all? Write down your reason, too.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def push_square(
    vectors: Float[Tensor, "direction d_model"],
    changes: Float[Tensor, "direction vocab"],
    unembed: Float[Tensor, "vocab d_model"],
    pick_words,
) -> Float[Tensor, "pushed owner"]:
    """Entry (i, j): how far a push along direction i moves the contrast between direction j's own words."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    columns = []
    for vector in vectors:
        _, _, effects = direct_logit_attribution(vector, unembed)
        up, down = pick_words(effects, True), pick_words(effects, False)
        columns.append(changes[:, up].mean(-1) - changes[:, down].mean(-1))
    return t.stack(columns, dim=1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_push_square(push_square)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

An entry has two sides: which push, and whose words. Which of them decides the words, and which decides the logit changes that you read at those words?
Then build the square one column at a time. What stays the same all the way down a column?
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

pick_words = lambda effects, largest: utils.readable_token_ids(chat_tokenizer, effects, largest)

# Feature 16 takes its place among the 76, in the order of their numbers. The random directions stay in the order we drew them.
features = sorted([FEATURE, *matched_features])
column = features.index(FEATURE)
by_number = np.argsort([FEATURE, *matched_features])
squares = {
    "matched": push_square(chat_sae["w_dec"][features], t.cat([moved["feature"], moved["matched"]])[by_number], unembed, pick_words),
    "random": push_square(directions["random"], moved["random"], unembed, pick_words),
}
own = {name: square.diagonal().numpy() for name, square in squares.items()}  # everyone on their own words
own_16 = own["matched"][column]

for i in range(2):
    random_word_effects = unembed @ directions["random"][i]
    up, down = pick_words(random_word_effects, True), pick_words(random_word_effects, False)
    print(f"random direction {i} moves its own words by {own['random'][i]:+.2f}: up {[chat_tokenizer.decode([w]) for w in up]}, down {[chat_tokenizer.decode([w]) for w in down]}")
print(f"feature {FEATURE} moves its own words by {own_16:+.2f}; its direct effect alone predicts {3 * float(contrast(effects, positive_ids, negative_ids)):+.2f}")
for name, values in (("matched", np.delete(own["matched"], column)), ("random", own["random"])):
    print(f"{len(values)} {LABELS[name]}, each on its own words: median {np.median(values):+.2f}; {(values > own_16).sum()} beat feature {FEATURE}")

n = len(features)
panels = {f"{n} features, in the order of their numbers": squares["matched"], f"{n} random directions, in the order we drew them": squares["random"][:n, :n]}
own_wins = lambda square: int((square.argmax(0) == t.arange(n)).sum())  # columns in which nobody beats the owner of the words
for name, square in panels.items():
    row_size = ((square.square().sum(1) - square.diagonal().square()) / (n - 1)).sqrt()  # root-mean-square of the row, without the diagonal
    print(f"{name}: the diagonal is the largest entry of its column in {own_wins(square)} of {n} columns (by chance: 1)")
    print(f"   the largest row sizes are {[round(float(size), 2) for size in row_size.topk(3).values]}, the median is {row_size.median():.2f}")
    print(f"   with every row divided by its size, the diagonal wins {own_wins(square / row_size[:, None])} columns")
winners = squares["matched"].argmax(0)
columns_lost = winners[winners != t.arange(n)].bincount(minlength=n)
top_winners = {features[i]: int(columns_lost[i]) for i in columns_lost.topk(3).indices}
print(f"of the {int(columns_lost.sum())} columns that the features' diagonal loses, three rows win {sum(top_winners.values())} (feature: columns): {top_winners}")
utils.plot_push_squares(panels, column, FEATURE)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/squares.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The frame marks feature 16's column, the only one that the dose curve looks at. **What do you see in the rest of the square that the framed column can't tell you? And why do the random directions do as well as they do?** Settle on a reason before you open the answer.

<details>
<summary>Answer - what does the dose curve show, then?</summary>

Both squares have a diagonal: nearly everyone moves their own words, and the random directions do it too. The diagonal is the largest entry in 35 of the 77 columns on the left, and in 50 of 77 on the right. If the pushes had nothing to do with the words, it would be about 1.

So feature 16 stands out in its own column, but so do many others in theirs. 73 of the 200 random directions move their own words further than feature 16 moves its own, and so do 45 of the 76 features. The medians are +1.85 and +2.45, so feature 16's +2.10 is an ordinary result.

Why does a direction without any meaning do so well? We chose its words as the ones it pushes hardest. Push along it, and they move, almost whatever the direction is. For feature 16, the direct effect from Part 3 predicts +2.55 without running any of the layers after 13.

The dose curve still shows something: the push gets through those 12 layers, it grows in step with the dose, and we know what it costs. It doesn't show that feature 16 does this better than other directions.

Why does the diagonal win fewer columns on the left? Look along the rows: a few features push everybody's words hard, up or down. Three of them (153, 5619 and 296) win 26 of the 42 columns that the diagonal loses.
If we divide every row by its own size, the diagonal wins 54 columns for the features and 52 for the random directions. Dividing changes the question, though: we now ask how specific a push is, not how strong.
</details>

### Words that the prompts choose

How does feature 16 do on words that no decoder row picked? The prompts can pick them.
We run the model without any edit on the **discovery** prompts, and take the six readable words whose logits are highest on technical prompts compared with narrative ones, and the six whose logits are lowest. Then we steer the held-out narrative prompts as before. Now the words come from no decoder row.

Fix a rule like this before you look at any result, as we did: among 262,144 tokens there are always some words on which your favourite feature wins.

For the uncertainty we use the bootstrap from Part 2 again: draw 40 prompts out of the 40 with replacement, 2,000 times, and see how much the answer changes.

**Make a prediction first:** where will feature 16 come among the 77 features: first, among the first fifteen, or near the middle?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

discovery_logits = {kind: utils.last_logits(chat_model, utils.tokenize(chat_tokenizer, prompt_sets["discovery"][kind], device)).mean(0) for kind in ("technical", "narrative")}
class_gap = discovery_logits["technical"] - discovery_logits["narrative"]
technical_words = utils.readable_token_ids(chat_tokenizer, class_gap, True)
narrative_words = utils.readable_token_ids(chat_tokenizer, class_gap, False)
print("higher on technical prompts:", [chat_tokenizer.decode([w]) for w in technical_words])
print("higher on narrative prompts:", [chat_tokenizer.decode([w]) for w in narrative_words])
print(f"words shared with feature {FEATURE}'s twelve: {len(set(technical_words + narrative_words) & set(positive_ids + negative_ids))}")

# The same runs again, keeping one score per prompt: (direction, prompt)
by_prompt = {name: steer_each(vectors, lambda logits: contrast(logits - unsteered, technical_words, narrative_words)).numpy() for name, vectors in directions.items()}
neutral_ground = {name: scores.mean(1) for name, scores in by_prompt.items()}
resample = np.random.default_rng(0).integers(40, size=(2000, 40))
redrawn = {name: scores[:, resample].mean(-1) for name, scores in by_prompt.items()}  # (direction, resample)
middle_95 = lambda values: "{:.2f} to {:.2f}".format(*np.quantile(values, [0.025, 0.975]))

ours = neutral_ground["feature"][0]
print(f"feature {FEATURE} at +300: {ours:+.2f} (95% interval {middle_95(redrawn['feature'])})")
for name, label in LABELS.items():
    values, above = neutral_ground[name], (redrawn[name] > redrawn["feature"]).sum(0)
    print(f"  {(values > ours).sum()} of {len(values)} {label} beat it (interval {np.quantile(above, 0.025):.0f} to {np.quantile(above, 0.975):.0f}); they run from {values.min():+.2f} to {values.max():+.2f}, mean {values.mean():+.2f}")
best = int(neutral_ground["matched"].argmax())
print(f"the strongest is feature {matched_features[best]} ({neutral_ground['matched'][best]:+.2f}), with a held-out AUC of {matched_aucs[best]:.3f} in Part 2")
heldout_gap = float(contrast(utils.last_logits(chat_model, technical_inputs) - unsteered, technical_words, narrative_words).mean())
print(f"for scale: with no edit, this score is {heldout_gap:.1f} higher on the held-out technical prompts than on the narrative ones")
utils.plot_against_feature(
    [("features of the same density", neutral_ground["matched"], "random feature"), ("random directions", neutral_ground["random"], "random direction")],
    ours, "change in the score on the words the prompts chose",
)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/prompt_words.png" width="800">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Answer - where does feature 16 come?</summary>

The prompts choose ' GPU', ' CPU' and ' database' against ' fascination', ' laughter' and ' sadness', and none of the twelve is one of feature 16's words.
The words come from the same discovery prompts on which we chose feature 16. Only the prompts we score on are new, so this comparison may still favour feature 16 a little.
Feature 16 raises this score by 1.52 (95% interval 1.30 to 1.74). On average, a feature or a random direction raises it by 0.3. That puts feature 16 10th of 77 features (between 7th and 11th as the prompts are redrawn), where a feature picked at random would come about 39th. 21 of the 200 random directions beat it (14 to 29).

The strongest is feature 521 (+4.28). In Part 2 it was a runner-up, with a held-out AUC of 0.875 against 0.904: the best detector needn't be the best lever.
And every push is small next to the prompts themselves: technical prompts score 21.0 higher than narrative ones, and +1.52 is 7% of that.

Keep the three results apart. On feature 16's words, none of the 76 features beats it, though 19 move that score by more than 1. When everyone is scored on their own words, 45 of the 76 beat it. On words that the prompts chose, 9 do.
</details>

### Ablation

Now the other edit, on the held-out technical prompts, where the feature fires. We remove all of the feature's contribution (`fraction=1`), and then do the same to each of the 76 features of the same density, each at its own activations.
We matched the density on neutral text, so nothing promises that a control fires on *these* prompts.

**Make a prediction first:** what must the effect be for a feature that never fires on the 40 technical prompts? And will any of the others move the target as far as feature 16?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

technical_resid = utils.residuals(chat_model, technical_inputs)
technical_acts = utils.feature_activations(chat_sae, technical_resid)


technical_logits = utils.last_logits(chat_model, technical_inputs)
technical_base = target_score(technical_logits)


def ablation_effect(feature: int, fraction: float = 1.0, up: list[int] = positive_ids, down: list[int] = negative_ids) -> float:
    """Change in a score on the technical prompts (by default the target score) when `fraction` of one feature's contribution is removed."""
    edit = lambda resid: ablate_feature(resid, technical_acts[..., feature], chat_sae["w_dec"][feature], fraction)
    return float(contrast(utils.last_logits(chat_model, technical_inputs, edit) - technical_logits, up, down).mean())


ablated = ablation_effect(FEATURE)
matched_ablated = np.array([ablation_effect(f) for f in matched_features])
prompts_fired = ((technical_acts > 0) & utils.valid_mask(technical_inputs)[..., None]).any(1).sum(0).cpu().numpy()  # for every feature
matched_fired = prompts_fired[matched_features]
print(f"target score on the technical prompts: {technical_base:.2f} (narrative: {base_target:.2f})")
print(f"ablating feature {FEATURE}, which fires on {prompts_fired[FEATURE]} of the 40: {ablated:+.3f} (on the words the prompts chose: {ablation_effect(FEATURE, 1.0, technical_words, narrative_words):+.3f})")
silent, firing = matched_ablated[matched_fired == 0], matched_ablated[matched_fired > 0]
print(f"{len(silent)} features of the same density never fire on these prompts: every effect is between {silent.min():+.3f} and {silent.max():+.3f}")
print(f"{len(firing)} fire on at least one: mean {firing.mean():+.3f}, from {firing.min():+.3f} to {firing.max():+.3f}; {(np.abs(firing) > 0.1).sum()} move the target by more than 0.1")
largest = np.argsort(-np.abs(matched_ablated))[:4]
print("the features that move it furthest:", ", ".join(f"{matched_features[i]} ({matched_ablated[i]:+.3f}, fires on {matched_fired[i]})" for i in largest))
utils.plot_ablations(matched_fired, matched_ablated, matched_features, int(prompts_fired[FEATURE]), ablated)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/ablations.png" width="800">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

On the technical prompts the target is 7.65, against 2.72 on the narrative ones: technical prompts already push the model towards these words.
Removing everything the feature adds at the tokens where it fires lowers the score by 0.353, 4.6% of 7.65.
(It fires on 34 prompts here and on 33 in Part 2. One prompt lies so close to the feature's threshold that rounding decides, and the two batches round differently.)

27 of the 76 other features never fire on these prompts. Nothing was removed there, so their effect is exactly 0, and averaging over them would only make the controls look harmless.
Of the 49 that fire, most change little, and none lowers the target as much as feature 16 (the next is 533, with -0.119, though it fires on all 40 prompts). But two raise it by more than 0.1 when they are removed: 575 by 0.587 and 153 by 0.342. They had been holding these words down.

So the feature does something causal: without it, the contrast between its own words changes by -0.353.
The contrast between the words that the prompts chose changes by +0.034, so there we see no drop. What we found is an effect on the feature's own words, not on technical words in general.
Steering by +300 moved the score by 2.1, six times as far as ablation: adding 300 units is a far bigger edit than removing what the feature adds by itself.
</details>

## Summary of 4️⃣

We implemented steering and ablation as edits of the residual stream, drew the dose curve of the target score and of the perplexity on neutral text, and put the feature next to features of the same density and random directions of the same length.
At +300, feature 16 raises the contrast between its own words (the six it writes up against the six it writes down) by 2.1, more than any of the 76 features of its density does.
But the square of pushes and words has a diagonal for everyone: 73 of 200 random directions move the contrast between *their* own words further. So the dose curve shows that steering works, not that this feature steers better than others.
On words that the prompts chose, feature 16 comes 10th of 77, where a random pick would come about 39th.
Steering isn't free, and its cost grows faster than its effect. Removing the feature on technical prompts changes the contrast between its own words by -0.353, and the contrast between the words that the prompts chose by +0.034.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 5️⃣ Base vs Chat
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The same prompts, two models

`gemma-3-1b-it` is `gemma-3-1b-pt` after instruction tuning. Does tuning change the features? One way to ask is to run the same prompts through both models and look at how often each feature fires. But the SAE we have was trained on the chat model.
Before comparing, check that it makes sense on the base model, with the tools from Part 1.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

all_prompts = discovery_prompts + heldout_prompts + near_miss_prompts
chat_inputs = utils.tokenize(chat_tokenizer, all_prompts, device)
chat_mask = utils.valid_mask(chat_inputs)
chat_all_resid = utils.residuals(chat_model, chat_inputs)
chat_all_acts = utils.feature_activations(chat_sae, chat_all_resid)

base_tokenizer, base_model = utils.load_gemma("base", device)
base_inputs = utils.tokenize(base_tokenizer, all_prompts, device)
assert t.equal(base_inputs["input_ids"], chat_inputs["input_ids"]), "the two models share a tokenizer"
base_all_resid = utils.residuals(base_model, base_inputs)
chat_norm, base_norm = chat_all_resid[chat_mask].norm(dim=-1).mean(), base_all_resid[chat_mask].norm(dim=-1).mean()
base_rescaled = base_all_resid * (chat_norm / base_norm)
for name, resid in (("chat model", chat_all_resid), ("base model, as it is", base_all_resid), ("base model, rescaled", base_rescaled)):
    acts = utils.feature_activations(chat_sae, resid)
    print(f"{name:<22} mean residual length {resid[chat_mask].norm(dim=-1).mean():6.0f}   L0 through the chat SAE: {(acts[chat_mask] > 0).float().sum(-1).mean():6.1f}")
base_all_acts = utils.feature_activations(chat_sae, base_rescaled)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

The base model's residual stream is 1.6 times longer than the chat model's (10,659 against 6,724).
Fed to the chat SAE as it is, **102 features are on per token**, against 20.7 on the chat model: the SAE's thresholds were set for chat-sized vectors and are cleared far too easily.
After we rescale the base vectors to the chat model's mean length, L0 is 15.6, fewer than the chat model's 20.7. A global rescaling is a crude fix, and the SAE still isn't a perfect match, but it puts the comparison on a footing where it can mean something.
The lesson from Part 1 applies: before you read anything off an SAE on new activations, check its L0.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the activation shift

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `feature_activation_shift(acts_a, mask_a, acts_b, mask_b)`: for each feature, its firing rate in the activations `b` minus its firing rate in `a`, where a rate is the fraction of the tokens in the mask on which the feature fires (the two sets can have different numbers of tokens).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def feature_activation_shift(
    acts_a: Float[Tensor, "batch_a pos n_features"], mask_a: Bool[Tensor, "batch_a pos"],
    acts_b: Float[Tensor, "batch_b pos n_features"], mask_b: Bool[Tensor, "batch_b pos"],
) -> Float[Tensor, " n_features"]:
    """Firing rate of every feature in `b` minus its firing rate in `a`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    rate_a = (acts_a[mask_a] > 0).float().mean(0)
    rate_b = (acts_b[mask_b] > 0).float().mean(0)
    return rate_b - rate_a
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_feature_activation_shift(feature_activation_shift)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

What did we call this rate in Part 1? You need it once for each model, and each model has its own mask.
</details>

A fair comparison needs a control that shows how big a shift is from ordinary sampling alone. We make one from the chat model: split the prompts at random into two halves (85 prompts each) and compute the shift between the halves.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

shift = feature_activation_shift(chat_all_acts, chat_mask, base_all_acts, chat_mask).cpu()
halves = t.randperm(len(all_prompts), generator=t.Generator().manual_seed(0)).to(device)
half_a, half_b = halves[:85], halves[85:]
control = feature_activation_shift(chat_all_acts[half_a], chat_mask[half_a], chat_all_acts[half_b], chat_mask[half_b]).cpu()
print(f"largest |shift|, base against chat: {shift.abs().max():.2f}; between two halves of the prompts, one model: {control.abs().max():.2f}")
print(f"features whose shift is larger than the control's largest: {int((shift.abs() > control.abs().max()).sum())}")
rate_chat = (chat_all_acts[chat_mask] > 0).float().mean(0).cpu()
rate_base = (base_all_acts[chat_mask] > 0).float().mean(0).cpu()
print("features that change most (feature: chat rate -> base rate):")
for f in shift.abs().topk(6).indices.tolist():
    print(f"  {f:>6}: {rate_chat[f]:.3f} -> {rate_base[f]:.3f}")
utils.plot_shift(shift.numpy(), control.numpy())

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/shift.png" width="800">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

Between two random halves of the prompts, on one model, no feature's firing rate changes by more than 0.05: that is sampling noise at this size.
Between the base and the chat model the largest change is 0.63, and **95 features** change by more than the control's largest.
Feature 330 fires on 83% of tokens in the chat model and 20% in the base; features 475 and 62 fire on about 38% of tokens in the chat model, and on 0.2% and none in the base; feature 187 goes the other way, from 17% to 47%.
We haven't looked at what these features mean, and you can, with the tools of Parts 2 and 3.
Two caveats: we fed the base model the same text without a chat template, and the global rescaling is crude, so some of the shift may come from the SAE fitting the base model badly, not from the models differing.
</details>

Does our technical feature survive the change of model? We score the held-out prompts with the base model's residual stream (rescaled) through the chat SAE.
As a second check, the base model has an SAE of its own: if the chat SAE's feature were a feature of the base model too, the base SAE's closest decoder row (by cosine) should detect it as well.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

held = slice(len(discovery_prompts), len(discovery_prompts) + len(heldout_prompts))
chat_held = utils.prompt_feature_scores(chat_all_acts[held], chat_mask[held])[:, FEATURE]
base_held = utils.prompt_feature_scores(base_all_acts[held], chat_mask[held])[:, FEATURE]
for name, scores in (("chat model", chat_held), ("base model", base_held)):
    on_technical, on_narrative = int((scores[heldout_labels] > 0).sum()), int((scores[~heldout_labels] > 0).sum())
    print(f"{name}: held-out AUC {roc_auc(scores, heldout_labels):.3f}; fires on {on_technical}/40 technical, {on_narrative}/40 narrative; mean {scores[heldout_labels].mean():.0f} on technical")
base_sae = load_gemma_scope_sae(utils.SAE_REPOS["base"], utils.SAE_REVISIONS["base"], utils.SAE_ARTIFACT)
base_sae = {name: tensor.to(device) for name, tensor in base_sae.items()}
cosine = t.nn.functional.normalize(base_sae["w_dec"], dim=-1) @ t.nn.functional.normalize(direction, dim=0)
match = int(cosine.argmax())
base_own = utils.prompt_feature_scores(utils.feature_activations(base_sae, base_all_resid[held]), chat_mask[held])[:, match]
print(f"the base model's own SAE: closest decoder row is feature {match} (cosine {cosine.max():.2f}); its held-out AUC is {roc_auc(base_own, heldout_labels):.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

Through the chat SAE, our feature has a held-out AUC of 0.969 in the base model, higher than 0.904 in the chat model, and fires on 38 of 40 technical prompts (the chat model: 33) and 1 of 40 narrative.
So the direction already separates the two kinds of prompts in the base model, before any instruction tuning. The mean activation on technical prompts is 136 against 146.

The base model's own SAE tells a different story. The closest of its decoder rows to our feature's (feature 13612) has a cosine of 0.60 and never fires on these prompts (AUC 0.500).
SAEs trained separately don't share features by index, and rarely by direction, so we compared through one SAE.
Whether the chat SAE's feature is "the same feature" in the base model is the question [6.5] takes up with crosscoders: a cosine of 0.60 isn't the same direction.
</details>

## Try it yourself - audition another feature

Pick a different feature (a runner-up from Part 2, or one of the features that changed most between the models) and run it through the same two checks: held-out AUC against its shuffle null, and the words it writes. `utils.jumprelu_encode` and everything you implemented works for any feature id.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

base_model = base_sae = None  # we don't need them again, and they take up 2 GB
t.cuda.empty_cache()

OTHER_FEATURE = int(difference.topk(2).indices[1])
other_auc = roc_auc(heldout_scores[:, OTHER_FEATURE], heldout_labels)
other_null = permutation_null(heldout_scores[:, OTHER_FEATURE], heldout_labels, roc_auc, n=200)
_, _, other_effects = direct_logit_attribution(chat_sae["w_dec"][OTHER_FEATURE], unembed, k=10)
print(f"feature {OTHER_FEATURE}: held-out AUC {other_auc:.3f} (null: mean {other_null.mean():.3f}, largest {other_null.max():.3f})")
print("writes up:  ", [chat_tokenizer.decode([i]) for i in other_effects.topk(10).indices])
print("writes down:", [chat_tokenizer.decode([i]) for i in (-other_effects).topk(10).indices])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 5️⃣

We ran the same prompts through the base and the chat model, found that the chat SAE needs the base model's residual stream rescaled before it makes sense on it, compared the firing rates of all 16,384 features with a control, and followed our feature across.
What changes between two models is a question for [6.5], which trains one dictionary on both models of a pair and compares its two decoders.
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
You've found a feature, tested it, read what it writes, and steered and ablated with it. We ran five more experiments and haven't shown you any of them. Before you see the results, predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you understand a system, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a failure.
It's the most useful thing that can happen in this lesson, because it shows you exactly which part of your picture is off.

**How it works.**

1. Each question shows its change as a diff against a call you made in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result from this lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model would have said.

**Difficulty** says how far a question takes you from what you ran:

- **Easy** means something you built, used on a case it was designed for.
- **Medium** means one knob turned beyond the range you ran.
- **Hard** means a regime you never saw, or a number rather than a direction.

**Scoring.** The right interval earns full points and any other interval earns nothing; a word earns full points or nothing. There are 22 points in total. The score is for you: it isn't saved or sent anywhere. Expect to get around half.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

**The baseline.** In your runs, feature 16 had a held-out AUC of 0.904; steering with +200 moved the target score by +1.31 and with +300 by +2.10; ablating all of it moved the target by -0.353; perplexity on neutral text was 66.1 with no edit and 71.4 at +300.
None of these questions needs a new download: everything is a change to a call you made.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. New prompts &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 2 you scored feature 16 on 40 technical and 40 narrative held-out prompts, and got an AUC of 0.904.

**This question changes.** The prompts: 40 technical and 40 narrative prompts made the same way, which you have not used.

```diff
- heldout_scores, heldout_acts, heldout_inputs = score_prompts(heldout_prompts)
+ quiz_scores, _, _ = score_prompts(quiz_prompts)
```

**What is the AUC of feature 16 on the new prompts?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.60 | 0.60 to 0.80 | 0.80 to 0.88 | 0.88 to 0.97 | above 0.97 |

## Q2. Steering the other way &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 4 points

**From the lesson.** In Part 4 you steered along feature 16 with coefficients up to +300, and the target score on the narrative prompts rose by 0.61 at +100 and 1.31 at +200.

**This question changes.** The sign: a negative coefficient.

```diff
- COEFFICIENTS = [0, 50, 100, 200, 300]
+ coefficient = -200
```

**By how much does the target score change at -200?**

| a | b | c | d | e |
|---|---|---|---|---|
| below -0.80 | -0.80 to -0.25 | -0.25 to 0.25 | 0.25 to 0.80 | above 0.80 |

## Q3. Half an ablation &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 4 points

**From the lesson.** In Part 4 you ablated all of feature 16 on the technical prompts, and the target score fell by 0.353.

**This question changes.** The fraction removed: half.

```diff
- ablated = ablation_effect(FEATURE)
+ ablated = ablation_effect(FEATURE, 0.5)
```

**By how much does the target score change?**

| a | b | c | d | e |
|---|---|---|---|---|
| below -0.26 | -0.26 to -0.10 | -0.10 to -0.02 | -0.02 to 0.02 | above 0.02 |

## Q4. Without the rescaling &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 6 points

**From the lesson.** In Part 5 you rescaled the base model's residual stream to the chat model's length before the chat SAE read it. Feature 16 then fired on 38 of the 40 held-out technical prompts and on 1 of the 40 narrative ones, with an AUC of 0.969.

**This question changes.** The rescaling: we leave it out. The base model's vectors are 1.6 times longer, and 102 features are on per token instead of 16.

```diff
- base_all_acts = utils.feature_activations(chat_sae, base_rescaled)
+ base_all_acts = utils.feature_activations(chat_sae, base_all_resid)
```

**Q4a (2 points). Does feature 16 now fire on at least 10 of the 40 narrative prompts?** `yes` or `no`.

**Q4b (4 points). What is its AUC on the held-out prompts?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.60 | 0.60 to 0.90 | 0.90 to 0.95 | 0.95 to 0.98 | above 0.98 |

## Q5. A bigger dose &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 5 points

**From the lesson.** In Part 4 you steered with coefficients up to +300 and measured perplexity on neutral text: 66.1 with no edit and 71.4 at +300.

**This question changes.** The dose: one step further.

```diff
- COEFFICIENTS = [0, 50, 100, 200, 300]
+ coefficient = 400
```

**By how much does perplexity on neutral text rise above its no-edit value?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 3 | 3 to 8 | 8 to 15 | 15 to 40 | above 40 |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Your answers

Fill in every answer before you open any Reveal below.

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking, Word

# Fill in every answer before you open any Reveal below.
my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",
    "Q4a": "",  # "yes" or "no"
    "Q4b": "",  # "a" to "e"
    "Q5": "",
}
my_reasons = {  # one sentence each: which result from this lesson are you relying on?
    "Q1": "",
    "Q2": "",
    "Q3": "",
    "Q4a": "",
    "Q4b": "",
    "Q5": "",
}

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the key, and your score. (The key is written out in the cell below. If you'd rather not see it before you've answered, answer first.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

quiz = Quiz({
    "Q1": Interval("d", points=3),
    "Q2": Interval("a", points=4),
    "Q3": Interval("b", points=4),
    "Q4a": Word("yes", points=2, choices=("yes", "no")),
    "Q4b": Interval("e", points=4),
    "Q5": Interval("c", points=5),
})
quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1: new prompts</summary>

The AUC of feature 16 on the 40 + 40 new prompts is **0.932** (on the held-out prompts of Part 2, 0.904; on the discovery prompts, 0.948).

**Answer: d.**

**The mental model.** Part 2 showed that the feature works on prompts it was not chosen on, at about 0.90, against a shuffle null whose largest value was 0.66.
The new prompts had no part in the choice either, so they should give about the same value again. The two sets of 40 + 40 prompts differ by 0.03 only because they are different samples, which is why the intervals are wide.

If you chose e, you expected a nearly perfect score, which the feature didn't reach even on the discovery prompts. If you chose c or below, you expected the score to drop again, as it did from the discovery prompts to the held-out ones.
</details>

<details>
<summary>Reveal - Q2: steering the other way</summary>

Steering at -200 changes the target score by **-1.12**, and at +200 by +1.31.

**Answer: a.**

**The mental model.** The dose curve of Part 4 was nearly a straight line through zero (0.61 at +100 and 1.31 at +200), so -200 should push the target down by about as much as +200 pushes it up. It does, a little less.
Steering adds a direction to the residual stream and doesn't ask whether the feature is on, so the push works in both directions. (We tried a negative dose with feature 16 only.)

If you chose c, you may have thought that a feature that is off on narrative prompts can't be turned down any further. That is true of ablation, which removes what is there, but not of steering. If you chose b, you expected the push down to be much weaker than the push up. If you chose d or e, you expected any push to raise the target, whatever its sign.
</details>

<details>
<summary>Reveal - Q3: half an ablation</summary>

Ablating half of the feature changes the target by **-0.178**, and all of it by -0.353. Feature 575, whose removal moved the target most in Part 4, behaves the same way: +0.293 for half and +0.587 for all.

**Answer: b.**

**The mental model.** Ablation subtracts a fraction of the feature's contribution at each token, and the effect on the target is close to proportional to that fraction: 0.178 is 50% of 0.353. A half-ablation is half the effect, with no threshold or saturation.

If you chose a, you expected half of the ablation to do most of the work. If you chose c or d, you expected the feature to be redundant, so that removing half of it did little or nothing. If you chose e, you expected the target to rise.
</details>

<details>
<summary>Reveal - Q4: without the rescaling</summary>

Without the rescaling, the feature fires on **21 of the 40** narrative prompts (1 with it) and on all 40 technical ones, and its AUC is **0.993** (0.969 with it).

**Answers: yes, and e.**

**The mental model.** A longer vector clears the same threshold more easily, so weak matches that used to be silent now fire. That is why L0 is far too high, and why the feature fires on half of the narrative prompts.
But the AUC only asks whether technical prompts score *higher* than narrative ones, and they still do. Prompts that used to tie at zero now have scores that can be put in order, so the AUC even rises.
A high AUC therefore doesn't tell you that an SAE fits its input. L0 does, and that is why Part 5 checked it first.

If you chose no, you forgot how much easier the thresholds are to clear. If you chose a, b or c, you expected the false alarms to spoil the ranking. If you chose d, you expected the scale to make no difference to it.
</details>

<details>
<summary>Reveal - Q5: a bigger dose</summary>

At +400, perplexity on neutral text is **77.2**, which is **11.1** above the no-edit value of 66.1. At +100, +200 and +300 the increases were 0.2, 2.0 and 5.3.

**Answer: c.**

**The mental model.** The target score rises roughly in step with the dose (we measured it up to +300), but the cost does not: each further +100 at least doubles the increase in perplexity (0.2, 2.0, 5.3, 11.1).
Part 4 showed a small cost at +300 and a random direction costing more than the feature, but a cost that curves upward.

If you chose b, you extrapolated linearly from the increase at +300 (5.3 gives about 7). If you chose d or e, you expected the text to break by +400; at this length of steering it doesn't.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - reproduce one result

Q2 is the cheapest: one forward pass over 40 prompts.

```python
edit = lambda resid: steer_residual(resid, direction, -200)
print(target_score(utils.last_logits(chat_model, narrative_inputs, edit)) - base_target)
```

## The runs behind this quiz

Every number in the reveals above comes from the next cell, which reruns all the key runs and draws the figure below. You don't need to run it.
It's here so that you can check any answer, and so that the quiz can never drift from the code: the cell ends by checking that the key above matches what the runs produced.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

from bisect import bisect_right

chat_all_acts = base_all_acts = acts = None  # Part 5's activations: we don't need them again, and they take up GPU memory
t.cuda.empty_cache()


def interval_of(value: float, edges: list[float]) -> str:
    """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
    return "abcde"[bisect_right(edges, value)]


# Q1: held-out AUC on 40 new technical and 40 new narrative prompts
quiz_prompts, quiz_labels = utils.prompts_and_labels(prompt_sets["quiz"])
quiz_scores, _, _ = score_prompts(quiz_prompts)
q1_value = roc_auc(quiz_scores[:, FEATURE], quiz_labels)
print(f"Q1: AUC of feature {FEATURE} on 40 + 40 new prompts: {q1_value:.3f} (held-out set of Part 2: {heldout_auc:.3f})")

# Q2: steering at -200
q2_target = target_score(utils.last_logits(chat_model, narrative_inputs, lambda r: steer_residual(r, direction, -200.0)))
q2_value = q2_target - base_target
print(f"Q2: steering at -200 changes the target score by {q2_value:+.2f} (at +200: {curves['feature'][3, 0] - base_target:+.2f})")

# Q3: ablating 50%
q3_value = ablation_effect(FEATURE, 0.5)
q3_other = int(np.abs(matched_ablated).argmax())  # the control whose removal moved the target most
print(
    f"Q3: ablating half of the feature changes the target by {q3_value:+.3f} (all of it: {ablated:+.3f}); "
    f"feature {matched_features[q3_other]}: half {ablation_effect(matched_features[q3_other], 0.5):+.3f}, all {matched_ablated[q3_other]:+.3f}"
)

# Q4: the base model's residual stream through the chat SAE, without the rescaling
raw_held = utils.prompt_feature_scores(utils.feature_activations(chat_sae, base_all_resid[held]), chat_mask[held])[:, FEATURE]
q4_technical, q4_narrative = int((raw_held[heldout_labels] > 0).sum()), int((raw_held[~heldout_labels] > 0).sum())
q4_auc, rescaled_auc = roc_auc(raw_held, heldout_labels), roc_auc(base_held, heldout_labels)
print(f"Q4: without the rescaling, the feature fires on {q4_technical}/40 technical and {q4_narrative}/40 narrative prompts, AUC {q4_auc:.3f} (rescaled: {rescaled_auc:.3f})")

# Q5: perplexity at +400
q5_perplexity = math.exp(utils.mean_cross_entropy(chat_model, neutral, lambda start, end: (lambda r: steer_residual(r, direction, 400.0))))
q5_value = q5_perplexity - base_perplexity
print(f"Q5: perplexity at +400: {q5_perplexity:.1f}, an increase of {q5_value:.1f} over {base_perplexity:.1f} (at +300: {curves['feature'][4, 1]:.1f})")

utils.plot_quiz_runs(
    q1={"held-out": heldout_auc, "40 new": q1_value},
    q2={"+200": float(curves["feature"][3, 0] - base_target), "-200": q2_value},
    q3={"all": ablated, "half": q3_value},
    q4={"rescaled": rescaled_auc, "as it is": q4_auc},
    q5={"no edit": base_perplexity, "+300": float(curves["feature"][4, 1]), "+400": q5_perplexity},
)

# The written key must match what these runs produced.
EDGES = {"Q1": [0.6, 0.8, 0.88, 0.97], "Q2": [-0.80, -0.25, 0.25, 0.80], "Q3": [-0.26, -0.10, -0.02, 0.02], "Q4b": [0.6, 0.9, 0.95, 0.98], "Q5": [3, 8, 15, 40]}
measured = {"Q1": q1_value, "Q2": q2_value, "Q3": q3_value, "Q4b": q4_auc, "Q5": q5_value}
for name, value in measured.items():
    letter = interval_of(value, EDGES[name])
    assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
assert quiz.questions["Q4a"].key == ("yes" if q4_narrative >= 10 else "no"), "Q4a: the key disagrees with the run"
print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})
if device.type == "cuda":
    print(f"Peak GPU memory of this whole run: {t.cuda.max_memory_allocated() / 2**30:.1f} GB")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/quiz_runs.png" width="1200">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I read this figure?</summary>

One panel per question. **Q1:** the AUC on the held-out prompts of Part 2 (0.904) and on the 40 + 40 new ones (0.932). **Q2:** the change in the target score from steering at +200 (+1.31) and at -200 (-1.12).
**Q3:** the drop in the target from ablating all of the feature (-0.353) and half of it (-0.178). **Q4:** the AUC in the base model through the chat SAE, with the rescaling (0.969) and without it (0.993).
**Q5:** perplexity on neutral text with no edit (66.1), at +300 (71.4) and at +400 (77.2).
</details>

## What this quiz tested

- **A held-out AUC is an estimate with spread** (Q1). Two sets of 40 + 40 prompts from the same recipe differ by 0.03, so the interval edges are wide.
- **The dose curve is roughly linear through zero for the effect** (Q2) and **ablation is linear in the fraction removed** (Q3).
- **An AUC sees the order of the scores, not their scale** (Q4). The SAE can be badly out of tune with its input and still rank the prompts well.
- **The cost of steering grows faster than its effect** (Q5): perplexity rises by 0.2, 2.0, 5.3 and 11.1 for doses of 100 to 400, while the target score rises roughly in step with the dose, up to the 300 where we measured it.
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
## The near-miss hunt

The feature fires on a few prompts that aren't technical. Which words make it fire? Take one of the narrative or near-miss prompts that fire it, and make **minimal edits**: change one word, or the frame, and watch the score. When does it switch off?
When you add a technical word to a prompt that doesn't fire it, when does it switch on? Write down what you found: is the feature about the subject, the verb, or a particular word?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

firing = [p for p, s in zip(prompt_sets["heldout"]["narrative"] + near_miss_prompts, t.cat([heldout_scores[~heldout_labels, FEATURE], near_miss_scores[:, FEATURE]])) if s > 0]
print("narrative and near-miss prompts that fire the feature:", *firing, sep="\n  ")
YOUR_EDITS = [p for p in firing[:1]] + ["Explain how a baker watches the rain fall on the green leaves."]
edit_scores, edit_acts, edit_inputs = score_prompts(YOUR_EDITS)
for prompt, score in zip(YOUR_EDITS, edit_scores[:, FEATURE]):
    print(f"{score:6.0f}  {prompt}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Can any prompt reach a steered state?

Steering adds a vector to the residual stream. Could a *prompt* have produced the same state? If every steered state were also a prompt's state, steering would be nothing more than a fancy way of writing text.
[Steered LLM Activations are Non-Surjective](https://arxiv.org/abs/2604.09839) says not: steered states lie outside the set that any prompt reaches. We can run a small version.

Fix a target: the layer-13 state at the last token of a held-out narrative prompt, with the feature steered by +400 (a shift of about 6% of its length).
Then search for a short prompt of eight tokens whose last-token state is as close to the target as possible, by **greedy token swaps**: at each step pick a position, try 64 random replacement tokens, and keep the best prompt so far.
The control targets are the same state steered by +400 along a **random direction of the same length**, and the same state unsteered.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - greedy token search

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵⚪⚪⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement `greedy_token_search(distance, start_ids, vocabulary, steps, n_candidates, seed)`. `distance` takes a batch of prompts (shape `(n, length)`) and returns one distance per prompt.
Each step: choose a random position, build `n_candidates` copies of the current prompt with that position replaced by random tokens from `vocabulary`, and keep the best candidate **only if it is closer** than the current prompt.
Return the best prompt and the list of distances (the start's, then one per step).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def greedy_token_search(distance, start_ids: Tensor, vocabulary: Tensor, steps: int = 50, n_candidates: int = 64, seed: int = 0):
    """Hill-climb on a prompt's tokens: swap one position at a time, keeping a swap only if it brings the prompt closer."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    generator = t.Generator().manual_seed(seed)
    best = start_ids.clone()
    best_distance = float(distance(best[None])[0])
    history = [best_distance]
    for _ in range(steps):
        position = int(t.randint(len(best), (1,), generator=generator))
        tokens = vocabulary[t.randint(len(vocabulary), (n_candidates,), generator=generator)]
        candidates = best.repeat(n_candidates, 1)
        candidates[:, position] = tokens
        distances = distance(candidates)
        winner = int(distances.argmin())
        if float(distances[winner]) < best_distance:
            best, best_distance = candidates[winner].clone(), float(distances[winner])
        history.append(best_distance)
    return best, history
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_greedy_token_search(greedy_token_search)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`best.repeat(n_candidates, 1)` makes the copies. Set `candidates[:, position] = tokens` to swap one position in all of them at once, and compare `distances.min()` with the current best before accepting.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

search_prompt = prompt_sets["heldout"]["narrative"][0]
search_inputs = utils.tokenize(chat_tokenizer, [search_prompt], device)
home_state = utils.residuals(chat_model, search_inputs)[0, -1]
bos = int(chat_tokenizer.bos_token_id)
vocabulary = t.arange(1000, 30000, device=device)


def state_of_prompts(ids: Tensor) -> Tensor:
    """Layer-13 residual stream at the last token of each prompt in `ids` (shape (n, length)), BOS first."""
    batch = t.cat([t.full((len(ids), 1), bos, device=device), ids], dim=1)
    return utils.residuals(chat_model, {"input_ids": batch, "attention_mask": t.ones_like(batch)}, chunk=128)[:, -1]


targets = {
    "unsteered state": home_state,
    f"steered +400 along feature {FEATURE}": home_state + 400 * direction,
    "steered +400 along a random direction": home_state + 400 * random_dirs[0],
}
start_ids = t.randint(1000, 30000, (8,), generator=t.Generator().manual_seed(0)).to(device)
gaps = {}
for name, target in targets.items():
    distance = lambda ids, target=target: (state_of_prompts(ids) - target).norm(dim=-1)
    best_ids, history = greedy_token_search(distance, start_ids, vocabulary, steps=50, n_candidates=64, seed=0)
    gaps[name] = history
    print(f"{name:<42} start {history[0]:7.0f}  after 50 swaps {history[-1]:7.0f}   ({history[-1] / float(target.norm()):.1%} of the target's length)   {chat_tokenizer.decode(best_ids)!r}")
print(f"for scale: the steering shift itself has length 400, and the home state's length is {float(home_state.norm()):.0f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

The home state's length is 7,094 and the steering shift is 400 (5.6% of it). From a random start, 50 swaps reduce the distance from about 3,300 to about 1,290 for the unsteered state, 1,297 for the state steered along feature 16 and 1,315 for the random steer:
18% of the target's length in each case. The unsteered state, which the original prompt reaches exactly, is not any closer than the steered ones, and the gap is more than three times the size of the shift we are asking about.
So this search cannot say whether a steered state is reachable, because it can't even find the state of a prompt that exists.
A stronger search (more swaps, candidates chosen by gradient, a longer prompt, a vocabulary of real words) might: the claim to test is that the gap for the steered target stays larger than for the unsteered one, and larger than for a random steer.
</details>

## What this lesson doesn't show

- **One feature, one SAE, one layer, one model.** Nothing here says that other features, layers or models behave the same. The chat model's feature 16 is only as typical as one pick from 16,384.
- **Generated prompts.** Our 80 + 80 prompts come from 30 subjects and 30 predicates per class, so a held-out prompt shares its parts with discovery prompts and differs in the combination.
  The held-out AUC measures generalisation across combinations, not to new topics or styles, and a plain list of words gets a perfect one. "Technical" and "narrative" are our labels.
- **Twelve words at one position.** Every steering and ablation result is about the next-token logits of six words against six others. If the words come from a decoder row, that row moves them almost by construction. The words from the prompts avoid that, but they come from the same discovery prompts on which we chose feature 16.
  We never generated text, so we haven't shown that steered text is more technical.
- **Controls matched on one thing.** The 76 features fire about as often as feature 16 on neutral text, and can differ in everything else. Only 76 of the SAE's 16,384 features are in that comparison. The dose curve shows five draws of each control, and its band is their minimum and maximum, not a confidence interval.
- **Direct logit attribution ignores the later layers**, so what the feature writes directly isn't what it does.
- **The base-against-chat comparison uses one global rescaling**, and we haven't looked at what the features that change mean. The base model's own SAE finds no match for our feature by direction.
- **Perplexity on 4,000 tokens of web text** is one measure of damage, and says nothing about other behaviour, such as refusing or following instructions.

## Reading

- [The Geometric Wall](https://arxiv.org/abs/2605.09887): how the quality of SAEs changes with the layer they are trained on. It is correlational and has no code, and it speaks to what a "good" layer-13 SAE means. Nothing here tests its claims.
- [Gemma Scope 2](https://huggingface.co/collections/google/gemma-scope-2-67bd6ab25b288bea080c3368): the released SAEs, and [Gemma Scope](https://deepmind.google/discover/blog/gemma-scope-helping-the-safety-community-shed-light-on-the-inner-workings-of-language-models/), the first release.
- [Steered LLM Activations are Non-Surjective](https://arxiv.org/abs/2604.09839): the paper behind the Bonus search.
- [Jumping Ahead: Improving Reconstruction Fidelity with JumpReLU Sparse Autoencoders](https://arxiv.org/abs/2407.14435): the SAE rule used by Gemma Scope.
- [[1.3.3] Interpretability with SAEs](https://learn.arena.education/chapter1_transformer_interp/13_saes/): feature steering and dashboards for Gemma Scope on a smaller model.
'''
