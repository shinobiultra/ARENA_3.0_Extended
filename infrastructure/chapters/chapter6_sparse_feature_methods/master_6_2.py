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
@@OPENER@@

In this section you will:

- load a released SAE into a real model and check what it loses;
- pick a feature on one set of prompts and test it on another, against random features and shuffled labels;
- read what the feature writes, and see whether detecting and writing agree;
- steer and ablate with it, with a dose curve and side effects, against matched controls (the **steering dose curve** is the signature result);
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

You'll pick the feature that best separates technical prompts from narrative ones on one set of prompts, and test it on prompts it has never seen, against random features and shuffled labels.

> ##### Learning Objectives
>
> - Choose a feature on discovery prompts, and score it on held-out prompts with an AUC
> - Build a permutation null, and use it to say how much better than chance an AUC is
> - Read a feature's top-activating tokens, and test it on near misses

### 3️⃣ What Does It Write?

You'll ask the other question about the same feature: not when it fires, but what it pushes the model to say.

> ##### Learning Objectives
>
> - Compute a feature's direct effect on the output logits
> - Compare what a feature detects with what it writes

### 4️⃣ Steer, Ablate, Side Effects

You'll add the feature's direction to the residual stream, and remove it, and measure the effect on a target score and on the model's perplexity on ordinary text, against two matched controls.

> ##### Learning Objectives
>
> - Implement steering and ablation as edits of the residual stream
> - Draw a dose curve, with the cost of steering on a second plot
> - Build matched controls: a feature of the same density and a random direction of the same length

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

@@SETUP@@ Downloads are Gemma 3 1B in its chat and base versions (about 2 GB each), two released SAEs (about 0.15 GB each) and a slice of the pile-10k dataset. Gemma 3 is gated on the Hugging Face Hub: accept its licence on the model page and log in (`huggingface-cli login`) before you run this. The saved outputs and figures below come from that run.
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

Google DeepMind released **Gemma Scope 2**: SAEs for every layer of the Gemma 3 models. We use the one on the **residual stream after layer 13** of Gemma 3 1B (the model has 26 layers, so this is the middle), with 16,384 features, trained for the chat model (`gemma-3-1b-it`). A second one, trained for the base model (`gemma-3-1b-pt`), comes in Part 5.

Every token of every prompt has a residual-stream vector $x$ of 1,152 numbers. The SAE writes it as a sparse sum of feature directions, using the JumpReLU rule you met in [1.5.4] and used in [6.1]:

$$
z = \text{JumpReLU}(x W_\text{enc} + b_\text{enc}), \qquad \hat{x} = z\, W_\text{dec} + b_\text{dec},
$$

where a pre-activation counts as it is if it clears that feature's learned threshold, and as zero if not. This lesson's `utils.jumprelu_encode` is that rule, so you can use it as it is (or swap in your own from [6.1]).

> **One trap before we start.** The first token of every prompt is a beginning-of-sequence token, whose residual stream is about ten times larger than any other token's, and it behaves differently. SAEs are not trained to explain it, so everything below leaves it out, and every edit leaves it alone. `utils.valid_mask` marks the tokens that count: real tokens, not padding, not the first.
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

Implement `load_gemma_scope_sae`. A released SAE lives in a folder of the Hub repository: `config.json` and `params.safetensors`. Download both with the `download` function you're given (it is `hf_hub_download`, and it must be called with the repository, the file name and the pinned `revision`, so that the lesson always loads the same weights). Check that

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
Now we load the chat model, its SAE and 64 windows of ordinary web text (4,032 tokens), our "neutral text". The text is what we'll measure the SAE's reconstruction on, and later what steering does to the model's perplexity.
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
- **Loss recovered:** the number papers report, from [6.1]. Run the model, but replace the layer-13 residual stream by the SAE's reconstruction, and compare the cross-entropy (the average surprise at the true next token): $(\text{CE}_\text{zero} - \text{CE}_\text{spliced}) / (\text{CE}_\text{zero} - \text{CE}_\text{clean})$, where "zero" replaces it by nothing. Go deeper: [0.7 Foundations Toolkit, Part 1](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) builds cross-entropy from scratch.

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

Implement `reconstruction_report`. It gets the residual stream `resid` of shape `(batch, position, d_model)`, the `feature_acts` of shape `(batch, position, n_features)` and the SAE's `reconstruction`, a boolean `mask` of the tokens that count, and the three cross-entropies (we compute them for you, because they need a forward pass). Return a dict with `fvu`, `l0` (the mean number of features with activation above zero, over the counted tokens) and `loss_recovered`. Only the tokens in `mask` count towards the first two.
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

@@READ_RECON@@
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - how often does each feature fire?

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

A feature's **density** is the fraction of tokens on which it fires. Implement `activation_density`, which returns one density per feature over the tokens in `mask`. Features with density zero on a large sample are candidates for being dead, and densities matter again in Part 4, where a control has to fire about as often as the feature it is compared with.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def activation_density(feature_acts: Float[Tensor, "batch pos n_features"], mask: Bool[Tensor, "batch pos"]) -> Float[Tensor, " n_features"]:
    """The fraction of the tokens in `mask` on which each feature fires (activation above zero)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return (feature_acts[mask] > 0).float().mean(0)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_activation_density(activation_density)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`feature_acts[mask]` has shape `(n_tokens, n_features)`. Compare with zero, and average over tokens.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

density = activation_density(neutral_acts, neutral_mask)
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

@@READ_DENSITY@@
</details>

## Summary of 1️⃣

We loaded a released SAE at a pinned revision, spliced it into Gemma 3 1B and measured what it keeps (FVU, L0 and loss recovered), and counted how often each feature fires. A released SAE is a lossy summary of the residual stream, good enough for the model to keep most of its loss, with a long tail of features that fire rarely.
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

Both kinds use the same three instruction frames ("Explain how ...", "Describe how ...", "Write a concise note on how ..."), so the frame can't tell them apart: only the content differs. We make three sets of 40 technical and 40 narrative prompts: **discovery** (to choose a feature on), **held-out** (to test it on, which no choice ever sees) and a **quiz** set that waits until the end. We also make 10 **near misses**: narrative subjects doing technical things ("Explain how a baker logs every call with a timestamp").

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

How well does a score separate two classes? The **AUC** is the probability that a randomly chosen technical prompt scores higher than a randomly chosen narrative one: 1 for a perfect detector, 0.5 for a coin flip. Implement `roc_auc(scores, labels)` for one feature (a 1-D tensor of scores). Compare every positive with every negative: a win counts 1, a **tie counts one half**. Many of our scores are exactly zero (the feature is off), so how ties are counted changes the answer.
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

> **First use: a permutation null.** To know how big an AUC chance alone can produce, shuffle the labels (which breaks any link between the scores and the classes, and keeps how many prompts there are of each), compute the AUC, and repeat. The shuffled AUCs form a **null distribution**: what "no relationship" looks like for this exact data. An AUC far outside it is evidence; one inside it is nothing. Go deeper: [0.7 Foundations Toolkit, Part 5](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) builds the permutation null by hand, and shows the trap of twenty tests of nothing.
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

heldout_density_features = utils.density_matched_features(density, FEATURE, 5, seed=0)
heldout_auc = roc_auc(heldout_scores[:, FEATURE], heldout_labels)
null = permutation_null(heldout_scores[:, FEATURE], heldout_labels, roc_auc, n=200)
random_aucs = [roc_auc(heldout_scores[:, f], heldout_labels) for f in heldout_density_features]
technical_vs_near_miss = roc_auc(
    t.cat([heldout_scores[heldout_labels, FEATURE], near_miss_scores[:, FEATURE]]),
    t.tensor([True] * int(heldout_labels.sum()) + [False] * len(near_miss_prompts)),
)
print(f"held-out AUC of feature {FEATURE}: {heldout_auc:.3f}")
print(f"  shuffled labels (200 shuffles): mean {null.mean():.3f}, largest {null.max():.3f}")
print(f"  five random features of the same density: {[round(a, 3) for a in random_aucs]}")
print(f"  technical prompts against the 10 near misses: {technical_vs_near_miss:.3f}")
fires = lambda scores: int((scores[:, FEATURE] > 0).sum())
print(f"the feature fires on {fires(heldout_scores[heldout_labels])} of 40 held-out technical prompts, {fires(heldout_scores[~heldout_labels])} of 40 narrative ones and {fires(near_miss_scores)} of 10 near misses")
utils.plot_auc_with_null(heldout_auc, null.numpy(), random_aucs, technical_vs_near_miss)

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

@@READ_AUC@@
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

@@READ_LUCKY@@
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

An AUC says that a feature separates the classes, not what it responds to. The standard look is at its **top-activating examples**: the tokens where it fires hardest. Implement `top_activating_examples(feature_acts, mask, feature, k)`, which returns the `k` largest activations of one feature over the tokens in `mask`, as `(prompt_index, token_index, value)` tuples, largest first.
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

@@READ_TOP@@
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

We chose a feature on 80 discovery prompts, tested it on 80 held-out prompts with an AUC, put it next to a 200-shuffle null and five random features of the same density, looked at where it fires, and tried it on near misses. A choice among 16,384 features needs this: on the prompts it was chosen on, even the best feature for shuffled labels looks good.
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

Part 2 asked when the feature fires. A feature is also a **direction the model reads from, and a direction it writes to**: its decoder row $d_i$ is added to the residual stream in proportion to the feature's activation. If we ignore the layers after 13, which can change everything, the direct effect on the output is simple. The final layer norm scales each coordinate, then the unembedding matrix turns the residual stream into logits, so the effect on token $v$'s logit of one unit of the feature is

$$
\text{effect}_v = \big( d_i \odot (1 + g) \big) \cdot W_U[v],
$$

where $g$ is the final norm's learned scale (Gemma's norm multiplies by $1 + g$) and $W_U[v]$ the unembedding row of token $v$. The norm also divides by the residual stream's root-mean-square length, about 198 here, so we measure the effect of **adding 100 units** of the feature, which is a shift of about 1.5% of a typical residual vector. This is the **direct logit attribution** of [1.2], for a feature instead of a head. We fold the scales into the unembedding for you.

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

@@READ_DLA@@
</details>

## Summary of 3️⃣

We computed the direct effect of the feature on every token's logit, and read the tokens at both ends against the effect of a random direction. Detecting and writing are separate questions, and each needs its own check. We carry the six readable words it raises and the six it lowers into Part 4, where they define the target we steer towards.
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

We need a number for "did it work". The **target score** is the model's next-token logit for the six words the feature writes up, averaged, minus the same for the six it writes down, averaged: it measures whether the model is pushed the way Part 3 said. It is an easy target for steering (we add the very direction that moves it, so that moving the target is no surprise), so what teaches here are the controls and the cost.

We evaluate steering on the held-out **narrative** prompts, where the feature is mostly off, and ablation on the held-out **technical** ones, where it is on. The cost is the model's **perplexity** on the neutral text from Part 1: $e^{\text{cross-entropy}}$, roughly the number of tokens the model is choosing between at each step. 66 means as if it were choosing among 66 equally likely tokens, and 130 means the text has got a lot harder to predict. Go deeper: [0.7 Foundations Toolkit, Part 1](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb).

Two controls tell us what steering does *in general*: a **random feature of the same density** (one that fires about as often on neutral text), and a **random direction of the same length** as a decoder row (1, since decoder rows are unit-length). Five draws of each.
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

Implement `steer_residual(resid, direction, coefficient)`, which adds `coefficient * direction` at every position (and does not modify its input), and `ablate_feature(resid, feature_acts, direction, fraction)`, which subtracts `fraction * feature_acts * direction`, where `feature_acts` has shape `(batch, position)`: the feature's activation on each token of the clean run, so that the feature is removed where it fires and nowhere else.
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

A **dose curve** measures the effect at several strengths. Implement `steering_dose_curve(measure, direction, coefficients, steer_fn)`. For each coefficient, build the edit `lambda resid: steer_fn(resid, direction, coefficient)`, call `measure(edit)`, which returns a pair `(target score, perplexity)`, and collect the pairs in an array of shape `(len(coefficients), 2)`.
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
random_features = utils.density_matched_features(density, FEATURE, 5, seed=0)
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
rows["random directions: mean change"] = summarise(curves["random direction"], 0, True)[0].round(2)
rows["feature: perplexity"] = curves["feature"][:, 1].round(1)
rows["random features: mean perplexity"] = summarise(curves["random feature"], 1, False)[0].round(1)
rows["random directions: mean perplexity"] = summarise(curves["random direction"], 1, False)[0].round(1)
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

@@READ_DOSE@@
</details>

### Ablation

Now the other edit, on the held-out technical prompts, where the feature fires. We remove all of the feature's contribution (`fraction=1`), and the contribution of five random features of the same density, each at its own activations.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

technical_resid = utils.residuals(chat_model, technical_inputs)
technical_acts = utils.feature_activations(chat_sae, technical_resid)


def ablation_effect(feature: int, fraction: float = 1.0) -> float:
    """Change in the target score on the technical prompts when `fraction` of one feature's contribution is removed."""
    edit = lambda resid: ablate_feature(resid, technical_acts[..., feature], chat_sae["w_dec"][feature], fraction)
    return target_score(utils.last_logits(chat_model, technical_inputs, edit)) - technical_base


technical_base = target_score(utils.last_logits(chat_model, technical_inputs))
ablated = ablation_effect(FEATURE)
random_ablated = [ablation_effect(f) for f in random_features]
print(f"target score on the technical prompts: {technical_base:.2f} (narrative: {base_target:.2f})")
print(f"ablating feature {FEATURE}: {ablated:+.3f}; five random features of the same density: mean {np.mean(random_ablated):+.3f}, range [{min(random_ablated):+.3f}, {max(random_ablated):+.3f}]")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

@@READ_ABLATION@@
</details>

## Summary of 4️⃣

We implemented steering and ablation as edits of the residual stream, drew the dose curve of the target score and of the perplexity on neutral text, and put the feature next to a random feature of the same density and a random direction of the same length. The signature result is that curve. Steering moves the target and the controls don't, but it isn't free, and how the cost grows differs from how the effect grows.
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

`gemma-3-1b-it` is `gemma-3-1b-pt` after instruction tuning. Does tuning change the features? One way to ask is to run the same prompts through both models and look at how often each feature fires. But the SAE we have was trained on the chat model. Before comparing, check that it makes sense on the base model, with the tools from Part 1.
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

@@READ_SCALE@@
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

You already wrote the rate: it is the `activation_density` of Part 1.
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

@@READ_SHIFT@@
</details>

Does our technical feature survive the change of model? We score the held-out prompts with the base model's residual stream (rescaled) through the chat SAE. As a second check, the base model has an SAE of its own: if the chat SAE's feature were a feature of the base model too, the base SAE's closest decoder row (by cosine) should detect it as well.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

held = slice(len(discovery_prompts), len(discovery_prompts) + len(heldout_prompts))
chat_held = utils.prompt_feature_scores(chat_all_acts[held], chat_mask[held])[:, FEATURE]
base_held = utils.prompt_feature_scores(base_all_acts[held], chat_mask[held])[:, FEATURE]
for name, scores in (("chat model", chat_held), ("base model", base_held)):
    print(f"{name}: held-out AUC {roc_auc(scores, heldout_labels):.3f}; fires on {int((scores[heldout_labels] > 0).sum())}/40 technical, {int((scores[~heldout_labels] > 0).sum())}/40 narrative; mean {scores[heldout_labels].mean():.0f} on technical")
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

@@READ_BASE@@
</details>

## Try it yourself - audition another feature

Pick a different feature (a runner-up from Part 2, or one of the features that changed most between the models) and run it through the same two checks: held-out AUC against its shuffle null, and the words it writes. `utils.jumprelu_encode` and everything you implemented works for any feature id.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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

We ran the same prompts through the base and the chat model, found that the chat SAE needs the base model's residual stream rescaled before it makes sense on it, compared the firing rates of all 16,384 features with a control, and followed our feature across. What changes between the models is a question for [6.5], which compares the models' dictionaries directly.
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

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you understand a system, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a failure. It's the most useful thing that can happen in this lesson, because it shows you exactly which part of your picture is off.

**How it works.**

1. Each question shows its change as a diff against a call you made in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result from this lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model would have said.

**Difficulty** says how far a question takes you from what you ran:

- **Easy** means something you built, used on a case it was designed for.
- **Medium** means one knob turned beyond the range you ran.
- **Hard** means a regime you never saw, or a number rather than a direction.

**Scoring.** The right interval earns full points and a neighbouring interval earns half; a word earns full points or nothing. There are @@TOTAL@@ points in total. The score is for you: it isn't saved or sent anywhere. Expect to get around half.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

**The baseline.** In your runs, feature @@FEATURE@@ had a held-out AUC of @@AUC@@; steering with +200 moved the target score by @@STEER200@@ and with +300 by @@STEER300@@; ablating all of it moved the target by @@ABL@@; perplexity on neutral text was @@PPL0@@ with no edit and @@PPL300@@ at +300. None of these questions needs a new download: everything is a change to a call you made.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
@@QUESTIONS@@
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Your answers

Fill in every answer before you open any Reveal below.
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
    "Q2": Interval("c", points=4),
    "Q3": Interval("c", points=4),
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

@@REVEALS@@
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

Every number in the reveals above comes from the next cell, which reruns all the key runs and draws the figure below. You don't need to run it. It's here so that you can check any answer, and so that the quiz can never drift from the code: the cell ends by checking that the key above matches what the runs produced.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

from bisect import bisect_right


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
print(f"Q3: ablating half of the feature changes the target by {q3_value:+.3f} (all of it: {ablated:+.3f}; random features, half: {[round(ablation_effect(f, 0.5), 3) for f in random_features]})")

# Q4: the base model through the chat SAE, on the held-out prompts
q4_fires = int((base_held[heldout_labels] > 0).sum())
q4_auc = roc_auc(base_held, heldout_labels)
print(f"Q4: base model: feature fires on {q4_fires}/40 held-out technical prompts, AUC {q4_auc:.3f} (chat model: {int((chat_held[heldout_labels] > 0).sum())}/40, AUC {heldout_auc:.3f})")

# Q5: perplexity at +400
q5_perplexity = math.exp(utils.mean_cross_entropy(chat_model, neutral, lambda start, end: (lambda r: steer_residual(r, direction, 400.0))))
q5_value = q5_perplexity - base_perplexity
print(f"Q5: perplexity at +400: {q5_perplexity:.1f}, an increase of {q5_value:.1f} over {base_perplexity:.1f} (at +300: {curves['feature'][4, 1]:.1f})")

utils.plot_quiz_runs(
    q1={"held-out": heldout_auc, "40 new": q1_value},
    q2={"+200": float(curves["feature"][3, 0] - base_target), "-200": q2_value},
    q3={"all": ablated, "half": q3_value},
    q4={"chat": heldout_auc, "base": q4_auc},
    q5={"no edit": base_perplexity, "+300": float(curves["feature"][4, 1]), "+400": q5_perplexity},
)

# The written key must match what these runs produced.
EDGES = {"Q1": [0.6, 0.8, 0.88, 0.97], "Q2": [-2.0, -1.4, -0.8, -0.2], "Q3": [-0.45, -0.26, -0.10, -0.02], "Q4b": [0.6, 0.8, 0.88, 0.94], "Q5": [3, 8, 15, 40]}
measured = {"Q1": q1_value, "Q2": q2_value, "Q3": q3_value, "Q4b": q4_auc, "Q5": q5_value}
for name, value in measured.items():
    letter = interval_of(value, EDGES[name])
    assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
assert quiz.questions["Q4a"].key == ("yes" if q4_fires >= 36 else "no"), "Q4a: the key disagrees with the run"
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

@@READ_QUIZ@@
</details>

## What this quiz tested

@@TESTED@@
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

The feature fires on a few prompts that aren't technical. Which words make it fire? Take one of the narrative or near-miss prompts that fire it, and make **minimal edits**: change one word, or the frame, and watch the score. When does it switch off? When you add a technical word to a prompt that doesn't fire it, when does it switch on? Write down what you found: is the feature about the subject, the verb, or a particular word?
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

Steering adds a vector to the residual stream. Could a *prompt* have produced the same state? If every steered state were also a prompt's state, steering would be nothing more than a fancy way of writing text. [Steered LLM Activations are Non-Surjective](https://arxiv.org/abs/2604.09839) says not: steered states lie outside the set that any prompt reaches. We can run a small version.

Fix a target: the layer-13 state at the last token of a held-out narrative prompt, with the feature steered by +400 (a shift of about 6% of its length). Then search for a short prompt of eight tokens whose last-token state is as close to the target as possible, by **greedy token swaps**: at each step pick a position, try 64 random replacement tokens, and keep the best prompt so far. The control targets are the same state steered by +400 along a **random direction of the same length**, and the same state unsteered.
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

Implement `greedy_token_search(distance, start_ids, vocabulary, steps, n_candidates, seed)`. `distance` takes a batch of prompts (shape `(n, length)`) and returns one distance per prompt. Each step: choose a random position, build `n_candidates` copies of the current prompt with that position replaced by random tokens from `vocabulary`, and keep the best candidate **only if it is closer** than the current prompt. Return the best prompt and the list of distances (the start's, then one per step).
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

@@READ_SEARCH@@
</details>

## What this lesson doesn't show

@@DOESNT@@

## Reading

- [The Geometric Wall](https://arxiv.org/abs/2605.09887): how the quality of SAEs changes with the layer they are trained on. It is correlational and has no code, and it speaks to what a "good" layer-13 SAE means. Nothing here tests its claims.
- [Gemma Scope 2](https://huggingface.co/collections/google/gemma-scope-2-67bd6ab25b288bea080c3368): the released SAEs, and [Gemma Scope](https://deepmind.google/discover/blog/gemma-scope-helping-the-safety-community-shed-light-on-the-inner-workings-of-language-models/), the first release.
- [Steered LLM Activations are Non-Surjective](https://arxiv.org/abs/2604.09839): the paper behind the Bonus search.
- [Jumping Ahead: Improving Reconstruction Fidelity with JumpReLU Sparse Autoencoders](https://arxiv.org/abs/2407.14435): the SAE rule used by Gemma Scope.
- [[1.3.3] Interpretability with SAEs](https://learn.arena.education/chapter1_transformer_interp/13_saes/): feature steering and dashboards for Gemma Scope on a smaller model.
'''
