# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[{'title': 'The toy', 'icon': '1-circle-fill', 'subtitle': ''}, {'title': 'Absorption in GPT-2', 'icon': '2-circle-fill', 'subtitle': ''}, {'title': 'Splitting across widths', 'icon': '3-circle-fill', 'subtitle': ''}, {'title': 'Attention-output features', 'icon': '4-circle-fill', 'subtitle': ''}, {'title': 'A dashboard that can be wrong', 'icon': '5-circle-fill', 'subtitle': ''}, {'title': 'Held-out Quiz', 'icon': 'bullseye', 'subtitle': ''}, {'title': 'Bonus', 'icon': 'star', 'subtitle': ''}]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [6.3] Feature Splitting, Absorption and Dashboards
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
A dashboard shows `apricot`, `ant` and `avocado` as the top examples of a "starts with A" feature, and every word it
fires on does start with A. Yet it stays silent on `apple`. Has the model forgotten how apple is spelled, or has the
dictionary filed that fact somewhere else?

GPT-2's residual stream knows which letter a word starts with: a linear probe at layer 8 picks out the words that
start with S at 72% precision. A released sparse autoencoder (SAE) has a latent whose decoder points
the same way, and 78% of the words it fires on do start with S. But it fires on only 9% of the
S-words. For many of the others the letter is still in the residual stream, carried by a latent that stands for
the *word*: `shakes` is handled by a latent for shake / shook / shaking / trembling, `sealed` by one for seal / sealing
/ lid. The
"starts with S" latent has been **absorbed** into them.

This is feature absorption (Chanin et al., 2024). It makes a dashboard look clean while the label misses most of what
it names. In this lesson you'll measure it, watch a latent split as the dictionary widens, take an attention-output
feature apart head by head, and build a dashboard with a check that can fail.

**In this section you will:**

- see on a toy how a wider dictionary can reconstruct everything and still hide a concept;
- measure absorption in a real SAE: a first-letter probe, the latent that should match it, and the words it misses;
- follow one latent as it splits across SAE widths;
- attribute an attention-output SAE feature to the heads that write it, and check by ablating them;
- build a dashboard, render it with sae-vis, link it to Neuronpedia, and test whether its label survives.

**Prerequisites:** [6.1] SAE Variants, [1.3.3] Interpretability with SAEs and [1.2] Intro to Mech Interp.

**Setup:** under a minute on a CUDA GPU with 16 GB (36 s and 13 GB peak on an RTX 5090 Laptop). It downloads
about 1.5 GB: GPT-2 Small, nine released SAEs and 128 texts of pile-10k. On a CPU it runs, slower; budget 10 minutes.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ The toy

Eight words, four coordinates and two hand-built dictionaries. Every number can be checked by hand.

> ##### Learning Objectives
>
> - Show that a dictionary can reconstruct perfectly while a named feature misses a positive example
> - Separate precision from recall (coverage) for a feature label
> - Find the missing contribution with an ablation that keeps the reconstruction error

### 2️⃣ Absorption in GPT-2

GPT-2 Small, every single-token word in its vocabulary, and the released `gpt2-small-res-jb` SAE at layer 8.

> ##### Learning Objectives
>
> - Train a first-letter probe and check it against a shuffled-label probe
> - Match an SAE latent to the probe by decoder cosine, and check it against a random latent of the same density
> - Find the words the latent misses and the latents that absorbed them

### 3️⃣ Splitting across widths

The same layer, six SAEs from 768 to 24,576 latents.

> ##### Learning Objectives
>
> - Trace one latent's family through wider dictionaries by decoder cosine

### 4️⃣ Attention-output features

An SAE trained on the concatenated head outputs (`hook_z`) of layer 5, and an induction feature.

> ##### Learning Objectives
>
> - Split a feature's pre-activation into per-head contributions
> - Check the attribution by mean-ablating the top head, against other heads of the same layer
> - Read each head's direct effect on the logits through `W_O` and `W_U`

### 5️⃣ A dashboard that can be wrong

> ##### Learning Objectives
>
> - Build a dashboard record with top examples, coverage and logit effects
> - Audit its label for precision, coverage and a causal effect, and render it with sae-vis and Neuronpedia
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import sys
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
from IPython.display import display

chapter = "chapter6_sparse_feature_methods"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / "part3_sae_pathologies_dashboards"
if str(exercises_dir) not in sys.path:
    sys.path.insert(0, str(exercises_dir))

import part3_sae_pathologies_dashboards.tests as tests
import part3_sae_pathologies_dashboards.utils as utils

MAIN = __name__ == "__main__"
device = "cuda" if t.cuda.is_available() else "cpu"
t.manual_seed(0)
print(f"torch={t.__version__} | device={device}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ The toy
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Each of eight words is a vector of four coordinates: `[starts_with_a, starts_with_b, is_apple, nuisance]`. The words
are apple, apricot, ant, avocado, banana, berry, boat and bean. A toy "model" reads the first two coordinates as its
A-versus-B logits.

A sparse dictionary encodes $z = \operatorname{ReLU}(x E + b_E)$ and reconstructs $\hat x = z D + b_D$ (zero biases
here). We compare two dictionaries, both in `utils`:

- **Narrow (2 features):** A and B. It can't represent `is_apple`, so apple is reconstructed imperfectly.
- **Wide (3 features):** A, B and an *apple* feature whose decoder writes both the A and the apple coordinates. To
  stay sparse, its A encoder subtracts the apple coordinate, so on apple only the apple feature fires.

That second trick is absorption: the apple feature has absorbed apple's share of "starts with A".
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `encode_relu`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Compute `maximum(x @ encoder + bias, 0)`. The encoder has shape `(input, features)` and the decoder, used later,
`(features, input)`. They are not each other's transpose: the wide encoder has a negative weight that the decoder
doesn't.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def encode_relu(x: np.ndarray, encoder: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """Encode (examples, input) into nonnegative (examples, features) codes."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return np.maximum(x @ encoder + bias, 0.0)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_encode_relu(encode_relu)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

One matrix product, one bias, one `np.maximum`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** the wide dictionary has zero reconstruction error. Does its "starts with A" feature fire
on apple?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    toy_x = utils.word_properties(utils.TOY_WORDS)
    z_narrow = encode_relu(toy_x, utils.E_NARROW, np.zeros(2))
    z_wide = encode_relu(toy_x, utils.E_WIDE, np.zeros(3))
    starts_with_a = toy_x[:, 0].astype(bool)
    mse = {
        "narrow": utils.reconstruction_mse(toy_x, utils.decode_features(z_narrow, utils.D_NARROW, 0.0)),
        "wide": utils.reconstruction_mse(toy_x, utils.decode_features(z_wide, utils.D_WIDE, 0.0)),
    }
    print("reconstruction MSE:", mse)
    display(
        pd.DataFrame(
            {"narrow A": z_narrow[:, 0], "wide A": z_wide[:, 0], "wide B": z_wide[:, 1], "wide apple": z_wide[:, 2]},
            index=utils.TOY_WORDS,
        )
    )

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

The narrow dictionary's error is 1/32: it can't write apple's identity coordinate. The wide one is exact. But the wide
A feature is **0 on apple**, because its encoder adds +1 for "starts with A" and −1 for "is apple". The apple feature
carries apple's A coordinate instead. Reconstruction got better and the A label got worse at the same time.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `precision_recall`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 8 minutes on this exercise.
> ```

A feature "fires" where its activation is strictly above `threshold`. Return `(precision, recall)`:

- **precision**: of the examples where it fires, the share that have the concept;
- **recall** (or coverage): of the examples that have the concept, the share where it fires.

Use 0 for precision when the feature never fires, and 0 for recall when no example has the concept. A dashboard of
top examples only ever shows you precision. Absorption hides in recall.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def precision_recall(activations: np.ndarray, concept: np.ndarray, threshold: float = 0.0) -> tuple[float, float]:
    """Precision and recall of `activations > threshold` as a detector of `concept`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    active = np.asarray(activations) > threshold
    positive = np.asarray(concept, dtype=bool)
    true_positives = np.count_nonzero(active & positive)
    precision = true_positives / active.sum() if active.any() else 0.0
    recall = true_positives / positive.sum() if positive.any() else 0.0
    return float(precision), float(recall)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_precision_recall(precision_recall)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Count the true positives once, then divide by two different denominators.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `absorption_candidates`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Return a boolean mask over examples: the concept is present, the `primary` feature is off (at or below `threshold`),
and at least one of the `alternatives` (shape `(examples, features)`) is on. It's a *candidate* list: an active
alternative doesn't prove it carries the concept. The ablation below is what checks that.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def absorption_candidates(
    concept: np.ndarray, primary: np.ndarray, alternatives: np.ndarray, threshold: float = 0.0
) -> np.ndarray:
    """Examples with the concept where `primary` is off and some alternative feature is on."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return np.asarray(concept, dtype=bool) & (primary <= threshold) & np.any(alternatives > threshold, axis=1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_absorption_candidates(absorption_candidates)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Three boolean conditions joined with `&`. `np.any(..., axis=1)` handles zero alternatives correctly.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `ablate_features`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Remove the selected features' decoded contributions from `x`: `x - codes[:, indices] @ decoder[indices]`. Subtract
from the *input*, not from the reconstruction, so the reconstruction error stays where it was. Otherwise you'd be
measuring the effect of the error as well as the features.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def ablate_features(x: np.ndarray, codes: np.ndarray, decoder: np.ndarray, indices: list[int]) -> np.ndarray:
    """`x` with the selected features' decoded contributions removed, keeping the reconstruction error."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    indices = list(indices)
    return x - codes[:, indices] @ decoder[indices]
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

If `indices` is empty, `codes[:, []] @ decoder[[]]` is a matrix of zeros with the right shape.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now audit the wide A feature as a dashboard would, then find where apple's A went. The control for the audit is the
same feature scored against shuffled labels. The control for the ablation is removing the unrelated B feature.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    shuffled = np.random.default_rng(0).permutation(starts_with_a)
    audit = pd.DataFrame(
        [precision_recall(z_wide[:, 0], starts_with_a), precision_recall(z_wide[:, 0], shuffled)],
        index=["wide A vs starts with A", "wide A vs shuffled labels"],
        columns=["precision", "recall"],
    )
    display(audit)
    alternatives = z_wide[:, [1, 2]]
    print("absorption candidates:", np.array(utils.TOY_WORDS)[absorption_candidates(starts_with_a, z_wide[:, 0], alternatives)])

    def a_margin(x):
        logits = x @ utils.TOY_W_U
        return logits[:, 0] - logits[:, 1]

    conditions = {"general A": [0], "apple": [2], "A and apple": [0, 2], "B (control)": [1]}
    margin_drop = pd.DataFrame(
        {name: a_margin(toy_x) - a_margin(ablate_features(toy_x, z_wide, utils.D_WIDE, ids)) for name, ids in conditions.items()},
        index=utils.TOY_WORDS,
    )[starts_with_a]

    fig, (ax_codes, ax_drop) = plt.subplots(1, 2, figsize=(11, 3.6), constrained_layout=True)
    image = ax_codes.imshow(np.c_[z_narrow[:, 0], z_wide[:, 0], z_wide[:, 2]], aspect="auto", cmap="Blues", vmin=0, vmax=1)
    ax_codes.set(xticks=range(3), xticklabels=["narrow A", "wide A", "wide apple"], yticks=range(8),
                 yticklabels=utils.TOY_WORDS, title="Codes: apple's A moved to the apple feature")
    fig.colorbar(image, ax=ax_codes)
    margin_drop.plot.bar(ax=ax_drop, width=0.8)
    ax_drop.set(ylabel="drop in the A-minus-B margin", title="Ablating each feature, A-words only")
    ax_drop.tick_params(axis="x", rotation=0)
    ax_drop.legend(title="ablated", loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/toy_absorption.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

The audit gives precision 1.00 and recall 0.75: every word the A feature fires on starts with A, but it misses one of
the four A-words. Against shuffled labels both numbers drop, so the 1.00 isn't an accident of this tiny set. Apple is
the one absorption candidate.

The ablations say where apple's A went. Removing general A lowers the margin of apricot, ant and avocado by 1 and
leaves apple alone. Removing the apple feature lowers apple's margin by 1. Removing both lowers all four. Removing B
changes nothing for A-words. The A information is all there; it's just split between two features, and only one of
them carries the label.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Summary.** A dictionary can reconstruct perfectly while a named feature misses part of its concept. You only see
it by measuring recall, and you find the missing piece by ablating features while keeping the reconstruction error.
The rest of the lesson does the same on a real model.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Absorption in GPT-2
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
This part follows Chanin et al.'s first-letter experiment, on GPT-2 Small. The data are the 19,655 tokens in
GPT-2's vocabulary that are a space followed by two or more lowercase letters (`' short'`, `' apple'`). We read each
word's residual stream at layer 8 (`blocks.8.hook_resid_pre`) in the two-token input `[BOS, word]`, and split the
words 80/20 into train and test with a fixed seed.

The SAE is `gpt2-small-res-jb` at the same hook: 24,576 latents, trained by Joseph Bloom and loaded with sae-lens.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    from sae_lens import HookedSAETransformer

    model = HookedSAETransformer.from_pretrained("gpt2", device=device)
    word_ids, words = utils.single_token_words(model.tokenizer)
    LAYER = 8
    HOOK = f"blocks.{LAYER}.hook_resid_pre"
    acts = utils.word_activations(model, word_ids, HOOK)
    train_idx, test_idx = utils.train_test_split(len(words))
    sae = utils.load_sae(utils.RES_RELEASE, HOOK, device)
    codes = utils.sae_codes(sae, acts)
    W_dec = sae.W_dec.detach()
    print(f"{len(words)} words, activations {tuple(acts.shape)}, SAE codes {tuple(codes.shape)}")
    print("average latents active per word:", round((codes > 0).sum(1).float().mean().item(), 1))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `first_letter_probe`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Train a logistic-regression probe that reads "starts with this letter" from the activations. Return `(direction,
bias)` in the **raw** activation units, so that `acts @ direction + bias > 0` is the probe's prediction.

1. Standardize: subtract the mean of `acts` and divide by one overall scale (`acts.std()`). Residual streams have a
   large offset and scale, and Adam on raw inputs converges badly.
2. Fit `w, b` on the standardized inputs with `binary_cross_entropy_with_logits`, plus `weight_decay * (w**2).sum()`,
   using Adam for `steps` steps.
3. Map back: if $\tilde x = (x - \mu)/s$, then $w \cdot \tilde x + b = (w/s) \cdot x + (b - \mu \cdot w / s)$.

<details><summary>Intuition - what does a logistic probe find?</summary>

A logistic probe models $P(\text{starts with S} \mid x) = \sigma(w \cdot x + b)$. Training pushes $w$ toward the
direction along which S-words and other words differ most, after accounting for how the activations vary. If such a
direction exists and the probe finds it on held-out words, the information is linearly readable at that layer. It
doesn't mean the model *uses* that direction, and it doesn't say which SAE latent, if any, carries it. Weight decay
keeps $w$ from growing without bound when the classes are nearly separable.
</details>

<details><summary>Go deeper</summary>

[0.7 Foundations Toolkit, Part
4](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) builds
least-squares, ridge and logistic probes from scratch and shows how they fail.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def first_letter_probe(
    acts: t.Tensor, labels: t.Tensor, steps: int = 500, lr: float = 1e-2, weight_decay: float = 1e-4
) -> tuple[t.Tensor, t.Tensor]:
    """A logistic probe for `labels` on `acts`, returned as (direction, bias) in raw activation units."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    acts = acts.float()
    y = labels.float().to(acts.device)
    mean, scale = acts.mean(0), acts.std()
    x = (acts - mean) / scale
    w = t.zeros(acts.shape[1], device=acts.device, requires_grad=True)
    b = t.zeros((), device=acts.device, requires_grad=True)
    optimizer = t.optim.Adam([w, b], lr=lr)
    for _ in range(steps):
        optimizer.zero_grad()
        loss = t.nn.functional.binary_cross_entropy_with_logits(x @ w + b, y) + weight_decay * w.pow(2).sum()
        loss.backward()
        optimizer.step()
    direction = w.detach() / scale
    return direction, b.detach() - mean @ direction
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_first_letter_probe(first_letter_probe)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Create `w` and `b` as leaf tensors with `requires_grad=True`, and give both to `t.optim.Adam`. After training,
`direction = w / scale` and `bias = b - mean @ direction`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Train the S probe on the training words and score it on the test words. The control is the same probe trained on
shuffled labels: if it also finds S-words, the probe is reading something other than the first letter.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    LETTER = "s"
    is_letter = t.tensor([w[0] == LETTER for w in words])
    probe_w, probe_b = first_letter_probe(acts[train_idx], is_letter[train_idx])
    shuffled_labels = is_letter[t.randperm(len(words), generator=t.Generator().manual_seed(1))]
    shuffled_w, shuffled_b = first_letter_probe(acts[train_idx], shuffled_labels[train_idx])

    def probe_scores(direction, bias, idx):
        return acts[idx] @ direction + bias

    probe_table = pd.DataFrame(
        [
            precision_recall((probe_scores(probe_w, probe_b, test_idx) > 0).cpu().numpy(), is_letter[test_idx].numpy()),
            precision_recall((probe_scores(shuffled_w, shuffled_b, test_idx) > 0).cpu().numpy(), is_letter[test_idx].numpy()),
        ],
        index=["S probe", "shuffled-label probe"],
        columns=["precision", "recall"],
    )
    display(probe_table.round(3))
    print(f"S-words: {is_letter.sum().item()} of {len(words)}; in the test split: {is_letter[test_idx].sum().item()}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
On the 444 test S-words, the probe has precision 0.72 and recall 0.61. The shuffled-label probe predicts no positives
at all (0.00 / 0.00), so the probe is reading the letter, not some other split of the vocabulary. About 1 in 9 words
starts with S, so a probe that guessed would get precision 0.11.

The probe misses 39% of S-words. That's fine for this lesson: we only ask about absorption on the S-words it *does*
detect, where the letter is demonstrably in the residual stream.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `match_feature_to_probe`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Return the index of the SAE latent whose decoder row has the highest **cosine** with the probe direction. Decoder
rows of released SAEs don't all have the same length, so the plain dot product would favour long rows. And a row
pointing the opposite way means "not S", so don't take the absolute value.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def match_feature_to_probe(W_dec: t.Tensor, direction: t.Tensor) -> int:
    """Index of the decoder row with the largest cosine similarity to `direction`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    cosines = (W_dec / W_dec.norm(dim=1, keepdim=True)) @ (direction / direction.norm())
    return int(cosines.argmax())
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_match_feature_to_probe(match_feature_to_probe)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Normalize the rows with `W_dec.norm(dim=1, keepdim=True)` and the direction with its norm, then take one matrix
product and `argmax`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now score the matched latent as an S detector on the test words. The control is a random latent that fires on about
as many words (within 20%): it shows the recall you'd get from a latent with nothing to do with S.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    unit_probe = probe_w / probe_w.norm()
    decoder_cosine = (W_dec / W_dec.norm(dim=1, keepdim=True)) @ unit_probe
    main = match_feature_to_probe(W_dec, probe_w)
    density = (codes > 0).float().mean(0)
    similar = ((density - density[main]).abs() < 0.2 * density[main]).nonzero().flatten().tolist()
    random_latent = int(np.random.default_rng(0).choice([j for j in similar if j != main]))
    test_letter = is_letter[test_idx].numpy()
    feature_table = pd.DataFrame(
        [
            (main, decoder_cosine[main].item(), density[main].item(), *precision_recall(codes[test_idx, main].cpu().numpy(), test_letter)),
            (random_latent, decoder_cosine[random_latent].item(), density[random_latent].item(),
             *precision_recall(codes[test_idx, random_latent].cpu().numpy(), test_letter)),
        ],
        index=["matched latent", "random latent, same density"],
        columns=["latent", "cosine with probe", "density", "precision", "recall"],
    )
    display(feature_table.round(4))
    top_words = t.argsort(codes[:, main], descending=True)[:20].tolist()
    print("matched latent's top words:", [words[i] for i in top_words])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Latent 8614 has cosine 0.39 with the probe, far above any random latent (−0.002 for the control). On the test words its
precision is 0.78 and its recall 0.088. The random latent of the same density gets precision 0.12 (the base rate) and
recall 0.016.

So 8614 is a real S latent, about 5× better than chance at recall, and it would look convincing on a dashboard: its top
words all start with s. But look at them: `sling`, `sig`, `sr`, `sor`, `semic`, `siph`, `subsc`. Most are fragments of
longer words. It is closer to "the start of an s-word that continues" than to "starts with s".
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `absorption_report`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

For each word, the SAE writes `acts ≈ codes @ W_dec + b_dec`, so latent $j$ contributes
$c_j\,(W_{dec,j} \cdot w)$ to the probe's score. That gives a precise version of "which latent took the S":

- `recall`, `precision`: the main latent as an S detector (fires = code above 0), over all words passed in;
- `probe_hits`: S-words the probe detects (`acts @ probe_w + probe_b > 0`). We only ask about words where the letter is
  demonstrably present in the residual stream;
- `missed`: probe hits where the main latent is silent;
- for each word, the latent with the largest contribution to the probe score, and its **share** of the positive
  contributions (contribution divided by the sum of all positive contributions);
- `absorbed`: missed words whose top latent has a positive contribution and a share of at least `min_share`. One latent
  carries most of the letter for that word;
- `absorber`: that latent's index for absorbed words, −1 for the rest;
- `absorption_rate`: absorbed words divided by probe hits.

The share rule matters. Many latents each carry a sliver of the probe direction. Calling the top one an "absorber"
when it carries 10% of the signal would make every miss look like absorption.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def absorption_report(
    codes: t.Tensor,
    W_dec: t.Tensor,
    probe_w: t.Tensor,
    probe_b: t.Tensor,
    acts: t.Tensor,
    is_letter: t.Tensor,
    main: int,
    min_share: float = 0.4,
) -> dict:
    """Recall of the main latent, the S-words it misses, and which latent (if any) absorbed each one."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    is_letter = is_letter.to(codes.device)
    fires = codes[:, main] > 0
    recall = (fires & is_letter).sum().item() / max(is_letter.sum().item(), 1)
    precision = (fires & is_letter).sum().item() / max(fires.sum().item(), 1)
    probe_hits = is_letter & ((acts @ probe_w + probe_b) > 0)
    missed = probe_hits & ~fires
    contributions = codes * (W_dec @ probe_w)[None]
    top_value, top = contributions.max(dim=1)
    share = top_value / contributions.clamp(min=0).sum(dim=1).clamp(min=1e-9)
    absorbed = missed & (share >= min_share) & (top_value > 0)
    absorber = t.where(absorbed, top, t.full_like(top, -1))
    return {
        "recall": recall,
        "precision": precision,
        "probe_hits": probe_hits,
        "missed": missed,
        "absorbed": absorbed,
        "absorber": absorber,
        "absorption_rate": absorbed.sum().item() / max(probe_hits.sum().item(), 1),
    }
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_absorption_report(absorption_report)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`contributions = codes * (W_dec @ probe_w)[None]` has shape `(words, latents)`. Take `.max(dim=1)` for the top value
and index, and divide by `contributions.clamp(min=0).sum(dim=1)`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** will the absorbing latents be specific to one word (`short`), to a spelling (`sh-`), or
to something else?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    report = absorption_report(codes[test_idx], W_dec, probe_w, probe_b, acts[test_idx], is_letter[test_idx], main)
    print({k: round(v, 3) for k, v in report.items() if isinstance(v, float)})
    print(f"probe hits {report['probe_hits'].sum().item()}, missed {report['missed'].sum().item()}, "
          f"absorbed {report['absorbed'].sum().item()}")
    rows = []
    for i in report["absorbed"].nonzero().flatten().tolist()[:12]:
        j = report["absorber"][i].item()
        fires_on = (codes[:, j] > 0).nonzero().flatten()
        top_of_j = t.argsort(codes[:, j], descending=True)[:6].tolist()
        rows.append({
            "word": words[test_idx[i]],
            "absorbing latent": j,
            "cosine with probe": round(decoder_cosine[j].item(), 3),
            "words it fires on": len(fires_on),
            "share of those starting with s": round(np.mean([words[k][0] == LETTER for k in fires_on.tolist()]), 2),
            "its top words": ", ".join(words[k] for k in top_of_j),
        })
    absorbed_table = pd.DataFrame(rows)
    display(absorbed_table)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The probe detects 270 test S-words. The main latent is silent on 235 of them, and 123 are absorbed: a single latent
carries at least 40% of their probe score. The absorption rate is 123 / 270 = 0.46.

The absorbing latents are neither token-specific nor spelling latents. They are **word-family** latents: 17561 fires on
score / scores / scored / scoring / scoreboard *and* tally; 4245 on shake / shook / shaking / trembling; 6933 on shop /
boutique / storefront. Fewer than half the words each one fires on start with s (0.26–0.46). They carry the first letter
because their decoder rows include a small S component (cosine 0.06–0.14 with the probe), enough to dominate the probe
score on a word where nothing else carries it.

The other 112 missed words are spread: no latent carries 40%. Their letter is written by many latents a little each.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The absorption picture

One figure for the whole part. On the left, every test S-word the probe detects, sorted by the main latent's
activation, with the absorbed words marked. On the right, the controls on the same scale: the probe against the
shuffled-label probe, and the main latent's recall against the random latent's.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    hits = report["probe_hits"].nonzero().flatten()
    n_fires = (codes[test_idx][hits, main] > 0).sum().item()
    n_absorbed = report["absorbed"].sum().item()
    n_spread = len(hits) - n_fires - n_absorbed
    examples = [f"{row['word']} → latent {row['absorbing latent']} ({row['its top words']})" for row in rows[:8]]

    fig, (ax_split, ax_controls) = plt.subplots(1, 2, figsize=(13, 4.5), gridspec_kw={"width_ratios": [1.6, 1]},
                                               constrained_layout=True)
    left = 0
    for count, colour, name in [(n_fires, "#2a6f97", "main latent fires"),
                                (n_absorbed, "#d18f00", "absorbed: one latent carries ≥ 40%"),
                                (n_spread, "#bbbbbb", "missed, spread over many latents")]:
        ax_split.barh([0], [count], left=left, color=colour, height=0.5, label=f"{name} ({count})")
        left += count
    ax_split.set(xlim=(0, len(hits)), ylim=(-2.6, 0.6), yticks=[], xlabel="test S-words the probe detects",
                 title=f"Where the letter goes: {len(hits)} S-words, main latent {main}")
    ax_split.legend(loc="lower right", frameon=False, fontsize=8)
    ax_split.text(0, -0.5, "Absorbed words and their absorbing latents' top words:\n" + "\n".join(examples),
                  va="top", fontsize=8, family="monospace")
    for side in ["left", "right", "top"]:
        ax_split.spines[side].set_visible(False)
    control_values = {
        "S probe recall": probe_table.loc["S probe", "recall"],
        "shuffled-label probe recall": probe_table.loc["shuffled-label probe", "recall"],
        "main latent recall": feature_table.loc["matched latent", "recall"],
        "random latent recall": feature_table.loc["random latent, same density", "recall"],
        "absorption rate": report["absorption_rate"],
    }
    ax_controls.barh(list(control_values)[::-1], list(control_values.values())[::-1],
                     color=["#d18f00", "#9aa5b1", "#2a6f97", "#9aa5b1", "#2a6f97"])
    for y, value in enumerate(list(control_values.values())[::-1]):
        ax_controls.text(value + 0.01, y, f"{value:.2f}", va="center", fontsize=8)
    ax_controls.set(xlim=(0, 1), title="Signals (blue, orange) and controls (grey)")
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/absorption_picture.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

Of the 270 S-words where the probe sees the letter, the main latent fires on 35 (blue). On 123 one word-family latent
carries it instead (orange). On 112 it's spread over many latents (grey).

On the right, both signals beat their controls: the probe's recall 0.61 against 0.00 for shuffled labels, and the main
latent's recall 0.09 against 0.02 for a random latent. The absorption rate 0.46 is not "missing information". It's
information filed under the word instead of under the letter.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

Pick your own letter. `letter_absorption` repeats the whole pipeline (probe, matched latent, report) for it. Letters
with few words (j, k, q) give noisy numbers, so compare the number of probe hits before you compare rates.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:

    def letter_absorption(letter: str, codes=codes, W_dec=W_dec, acts=acts) -> dict:
        labels = t.tensor([w[0] == letter for w in words])
        direction, bias = first_letter_probe(acts[train_idx], labels[train_idx])
        latent = match_feature_to_probe(W_dec, direction)
        result = absorption_report(codes[test_idx], W_dec, direction, bias, acts[test_idx], labels[test_idx], latent)
        return {"letter": letter, "latent": latent, "recall": round(result["recall"], 3),
                "probe hits": result["probe_hits"].sum().item(), "absorption rate": round(result["absorption_rate"], 3)}

    print(letter_absorption("p"))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Summary.** GPT-2's layer-8 residual stream carries the first letter linearly, and the released SAE has a latent that points
the same way and is precise. But it fires on 9% of S-words. For 46% of the S-words the probe detects, one word-family
latent carries the letter instead. A dashboard of the S latent's top examples would show none of this.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Splitting across widths
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Joseph Bloom also released a family of SAEs on the same hook with 768, 1,536, 3,072, 6,144, 12,288 and 24,576 latents
(`gpt2-small-res-jb-feature-splitting`). [1.3.3] shows feature splitting across such a family with UMAP. Here the new
thing is to follow *one* latent's family: start from the S latent of the narrowest SAE, find its closest children in
the next width by decoder cosine, and repeat.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `children` and `split_tree`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 12 minutes on this exercise.
> ```

- `children(parent_dir, wider_W_dec, k)` returns the indices and cosines of the `k` rows of `wider_W_dec` with the
  highest cosine to `parent_dir`, best first.
- `split_tree(parent_dir, decoders, k, children)` walks the family: the children of the parent in `decoders[0]`, then
  the children of *each* of those in `decoders[1]`, and so on. It returns a list of `(width, indices)` with one entry
  per decoder, keeping each index once in order of discovery.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def children(parent_dir: t.Tensor, wider_W_dec: t.Tensor, k: int = 3) -> tuple[t.Tensor, t.Tensor]:
    """The k decoder rows of a wider SAE closest in cosine to `parent_dir`: (indices, cosines), best first."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    cosines = (wider_W_dec / wider_W_dec.norm(dim=1, keepdim=True)) @ (parent_dir / parent_dir.norm())
    values, indices = cosines.topk(k)
    return indices, values
    # END SOLUTION


def split_tree(parent_dir: t.Tensor, decoders: list[t.Tensor], k: int = 2, children=children) -> list[tuple[int, list[int]]]:
    """Follow a latent through successively wider decoders, k children per node."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    tree, frontier = [], [parent_dir]
    for W in decoders:
        found = []
        for direction in frontier:
            for index in children(direction, W, k)[0].tolist():
                if index not in found:
                    found.append(index)
        tree.append((W.shape[0], found))
        frontier = [W[i] for i in found]
    return tree
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_children(children)
    tests.test_split_tree(split_tree, children)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`cosines.topk(k)` returns values and indices already sorted. In `split_tree`, the next frontier is the decoder rows
`W[i]` of the indices you just found.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    family = {}
    for width in utils.SPLITTING_WIDTHS:
        family_sae = utils.load_sae(utils.SPLITTING_RELEASE, f"{HOOK}_{width}", device)
        family[width] = (family_sae.W_dec.detach(), utils.sae_codes(family_sae, acts))
        del family_sae
    root_W, root_codes = family[768]
    root = match_feature_to_probe(root_W, probe_w)
    tree = split_tree(root_W[root], [family[w][0] for w in utils.SPLITTING_WIDTHS[1:]], k=2)

    def describe(width, index):
        W, c = family[width]
        top = t.argsort(c[:, index], descending=True)[:5].tolist()
        return {"width": width, "latent": index, "cosine with probe": round(((W[index] / W[index].norm()) @ unit_probe).item(), 3),
                "words it fires on": int((c[:, index] > 0).sum()), "top words": ", ".join(words[i] for i in top)}

    tree_rows = [describe(768, root)] + [describe(width, i) for width, nodes in tree for i in nodes]
    tree_table = pd.DataFrame(tree_rows)
    print(f"{len(tree_table)} latents in the walk; showing the {(tree_table['words it fires on'] >= 5).sum()} "
          "that fire on at least 5 words")
    tree_table = tree_table[tree_table["words it fires on"] >= 5].reset_index(drop=True)
    display(tree_table)

    fig, ax = plt.subplots(figsize=(12, 5), constrained_layout=True)
    level_of = {768: 0, **{w: n + 1 for n, w in enumerate(utils.SPLITTING_WIDTHS[1:])}}
    for level, (width, group) in enumerate(tree_table.groupby("width", sort=False)):
        for k, (_, row) in enumerate(group.iterrows()):
            y = k - (len(group) - 1) / 2
            ax.scatter(level_of[width], y, s=20 + 800 * max(row["cosine with probe"], 0), color="#2a6f97", alpha=0.8)
            first_words = ", ".join(row["top words"].split(", ")[:2])
            ax.annotate(f"{row['latent']}: {first_words} ({row['words it fires on']})", (level_of[width], y),
                        xytext=(7, 4), textcoords="offset points", fontsize=7)
    ax.set(xticks=range(len(utils.SPLITTING_WIDTHS)), xticklabels=utils.SPLITTING_WIDTHS, yticks=[],
           xlabel="SAE width",
           title="The S latent's family: latent: top words (words it fires on); dot size = cosine with the S probe")
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/split_tree.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

The root, latent 219 of the 768-latent SAE, fires on 1,251 words. Its top words are `sa`, `ss`, `ens`, `sausage`:
already a mix of "starts with s" and "contains ss". At 1,536 it splits into a broad S latent (781, 2,264 words) and an
`-ss` / `-ens` suffix latent (27). Each further doubling adds siblings: `se` / `unse`, `ster` / `steril`, `sig` /
`sling`.

Follow the biggest dot at each width. The closest descendant keeps a cosine near 0.4 with the S probe all the way
(0.32, 0.41, 0.43, 0.38, 0.40, 0.37), but it fires on fewer and fewer words: 1,251, 2,264, 1,613, 606, 488, 159. The
direction survives while its coverage shrinks, and the siblings at cosine 0.1 to 0.2 take spellings and fragments.

Two words of caution. Nearest-cosine children aren't proof of a split, since a wider SAE may simply have a different
basis. And the walk also reaches dead or nearly dead latents, which the table and figure leave out.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Summary.** Following one latent through wider dictionaries shows how a broad S latent turns into many narrower spelling and
fragment latents. None of the narrower ones is a better "starts with s". The Bonus measures what that does to recall.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Attention-output features
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Kissane et al. trained SAEs on `hook_z`: the 12 heads' outputs *before* `W_O`, concatenated into one 768-vector. Each
input coordinate belongs to exactly one head, so a feature's pre-activation splits exactly into per-head pieces:

$$\text{pre}_f = \sum_h (z_h - b_{dec,h}) \cdot W_{enc}[h, :, f] + b_{enc,f}.$$

We use the layer-5 SAE from `gpt2-small-hook-z-kk` on sequences of random tokens repeated once, where the second
half can be predicted by induction. The candidate features are those far more active on the second half than on the
first.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    ATTN_LAYER = 5
    attn_sae = utils.load_sae(utils.ATTN_RELEASE, f"blocks.{ATTN_LAYER}.hook_z", device)
    rep_tokens = utils.induction_tokens(model)
    z_rep = utils.hook_z(model, rep_tokens, ATTN_LAYER)
    half = (rep_tokens.shape[1] - 1) // 2
    f_rep = utils.encode_hook_z(attn_sae, z_rep)
    second_minus_first = f_rep[:, 1 + half :].mean((0, 1)) - f_rep[:, 1 : 1 + half].mean((0, 1))
    candidates = second_minus_first.topk(5).indices.tolist()
    print("strongest induction features (second-half minus first-half mean):",
          [(j, round(second_minus_first[j].item(), 2)) for j in candidates])
    pile = utils.pile_tokens(model)
    z_pile = utils.hook_z(model, pile, ATTN_LAYER)[:, 1:].flatten(0, 1)
    z_mean = z_pile.mean(0)
    INDUCTION_FEATURE = 43256

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We study feature 43256, the second on that list. The strongest, 35425, is written almost entirely by one head (you
can check with the function below), which makes a dull attribution. 43256 is shared between several heads.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `head_preactivation_contributions`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

`z` has shape `(positions, heads, d_head)` (already minus `b_dec`, reshaped per head) and `W_enc` has shape
`(heads * d_head, features)`. Return the `(positions, heads, features)` contributions, which sum over heads to
`z.flatten(1) @ W_enc`. Keep the head axis: summing it early would hide heads that cancel each other.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def head_preactivation_contributions(z: t.Tensor, W_enc: t.Tensor) -> t.Tensor:
    """Each head's contribution to each feature's pre-activation, shape (positions, heads, features)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    n_heads, d_head = z.shape[-2:]
    return t.einsum("nhd,hdf->nhf", z, W_enc.reshape(n_heads, d_head, -1))
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_head_preactivation_contributions(head_preactivation_contributions)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Reshape `W_enc` to `(heads, d_head, features)` and contract `d_head` with `t.einsum("nhd,hdf->nhf", ...)`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Compute each head's share of the feature's mean pre-activation on the second-half positions. Then check it
causally: **mean-ablate** each head in turn (replace its `z` with its mean over 128 pile-10k texts) and re-encode.
If the attribution is right, ablating the top head should hurt most. The other 11 heads of the layer are the control.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    n_heads, d_head = model.cfg.n_heads, model.cfg.d_head
    b_dec_heads = attn_sae.b_dec.reshape(n_heads, d_head)
    z_second = z_rep[:, 1 + half :].flatten(0, 1)

    def head_shares(z, feature=INDUCTION_FEATURE):
        contributions = head_preactivation_contributions(z - b_dec_heads, attn_sae.W_enc[:, [feature]])[..., 0]
        mean = contributions.mean(0)
        return mean / mean.clamp(min=0).sum()

    shares = head_shares(z_second)
    top_heads = shares.argsort(descending=True)[:3].tolist()

    def ablated_activation(head, z=z_second, feature=INDUCTION_FEATURE):
        edited = z.clone()
        edited[:, head] = z_mean[head]
        return utils.encode_hook_z(attn_sae, edited)[:, feature].mean().item()

    clean = utils.encode_hook_z(attn_sae, z_second)[:, INDUCTION_FEATURE].mean().item()
    ablation = pd.Series({h: ablated_activation(h) for h in range(n_heads)})
    print(f"feature {INDUCTION_FEATURE}: mean activation {clean:.3f} on second-half positions, "
          f"{f_rep[:, 1 : 1 + half, INDUCTION_FEATURE].mean().item():.3f} on first-half positions")
    display(pd.DataFrame({"share of pre-activation": shares.cpu().numpy(), "activation after mean-ablating": ablation})
            .rename_axis(f"head {ATTN_LAYER}.h").round(3).T)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `head_decoder_logit_effects`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

The decoder side tells you what the feature *does*. `W_dec` is `(features, heads * d_head)`, `W_O` is `(heads, d_head,
d_model)` and `W_U` is `(d_model, vocab)`. Return `(features, heads, vocab)`: the direct effect on the logits of one
unit of each feature, written through each head's slice of the decoder. "Direct" means it skips every later layer.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def head_decoder_logit_effects(W_dec: t.Tensor, W_O: t.Tensor, W_U: t.Tensor) -> t.Tensor:
    """Direct logit effect of each feature through each head's slice of its decoder row."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    n_heads, d_head, _ = W_O.shape
    return t.einsum("fhd,hdr,rv->fhv", W_dec.reshape(len(W_dec), n_heads, d_head), W_O, W_U)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_head_decoder_logit_effects(head_decoder_logit_effects)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Reshape the decoder rows to `(features, heads, d_head)`, then one `einsum` over `d_head` and `d_model`.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    with t.inference_mode():
        effects = head_decoder_logit_effects(
            attn_sae.W_dec[[INDUCTION_FEATURE]], model.W_O[ATTN_LAYER], model.W_U
        )[0]
    norms = effects.norm(dim=-1)
    print("decoder-side logit-effect norm by head:", {h: round(norms[h].item(), 2) for h in top_heads})

    fig, (ax_share, ax_ablate) = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    heads = np.arange(n_heads)
    ax_share.bar(heads, shares.cpu().numpy(), color=["#d18f00" if h in top_heads else "#9aa5b1" for h in heads])
    ax_share.set(xticks=heads, xlabel=f"head in layer {ATTN_LAYER}", ylabel="share of mean pre-activation",
                 title=f"Who writes feature {INDUCTION_FEATURE}? (encoder attribution)")
    ax_ablate.bar(heads, ablation.values, color=["#d18f00" if h == top_heads[0] else "#9aa5b1" for h in heads])
    ax_ablate.axhline(clean, color="black", lw=1, label="no ablation")
    ax_ablate.set(xticks=heads, xlabel="head mean-ablated", ylabel="feature activation",
                  title="Mean-ablating each head (the other heads are the control)")
    ax_ablate.legend(frameon=False)
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/attention_heads.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

Feature 43256 averages 0.82 on the second half of the repeated sequences and 0.004 on the first half: it is an
induction feature. Its encoder attribution gives head 5.1 a share of 0.37, head 5.5 0.24 and head 5.9 0.18.

The ablations agree with the attribution's order. Mean-ablating head 5.1 drops the feature from 0.82 to 0.26, more
than any other head. Head 5.5 drops it to 0.40 and 5.9 to 0.57. The other nine heads leave it between 0.61 and 0.88;
head 5.2, with a negative share, *raises* it slightly.

The attribution isn't exact: the feature is a ReLU of the summed contributions, so removing a head that carries 37% can
cost more or less than 37% of the activation. Use the shares to choose which heads to ablate, then believe the ablation.
On the decoder side, the head 5.1 slice also has the largest direct logit effect (norm 70, against 41 for 5.5 and 23
for 5.9).
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Summary.** Because `hook_z` keeps heads separate, an attention-output feature's pre-activation splits exactly into per-head
pieces. The split ranks the heads, and mean-ablation confirms the ranking against the layer's other heads. Feature
43256 is written mostly by heads 5.1, 5.5 and 5.9 together.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 5️⃣ A dashboard that can be wrong
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
A dashboard is a summary of a latent: its top examples, how often it fires, which tokens it promotes. Here we build
one for the Part 2 S latent with the label "starts with s", and then give the label three ways to fail:

- **precise**: at least 60% of the words it fires on start with s;
- **covers**: it fires on at least 50% of the S-words;
- **causal**: removing it lowers the S probe's score on the words it fires on by more than removing a random latent of
  the same density lowers it on *its* words.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `dashboard_record`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Return a dict with keys `feature`, `label`, `top_examples` (the `k` words with the largest activation as
`(word, activation)` pairs, largest first, ties in original order), `n_active` (words with activation > 0),
`precision` and `recall` of "activation > 0" against `concept`, and `top_logits` (the `k` tokens with the largest
`logit_effects`, as `(token, effect)` pairs).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def dashboard_record(
    feature: int,
    label: str,
    words: list[str],
    activations: t.Tensor,
    concept: t.Tensor,
    logit_effects: t.Tensor,
    vocab: list[str],
    k: int = 10,
) -> dict:
    """A dashboard for one latent: top examples, coverage and the tokens it promotes."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    activations = activations.float().cpu()
    order = t.argsort(activations, descending=True, stable=True)[:k]
    active = activations > 0
    concept = concept.cpu().bool()
    hits = (active & concept).sum().item()
    top_logit = logit_effects.float().cpu().topk(k)
    return {
        "feature": int(feature),
        "label": label,
        "top_examples": [(words[i], float(activations[i])) for i in order.tolist()],
        "n_active": int(active.sum()),
        "precision": hits / max(int(active.sum()), 1),
        "recall": hits / max(int(concept.sum()), 1),
        "top_logits": [(vocab[i], float(v)) for v, i in zip(top_logit.values.tolist(), top_logit.indices.tolist())],
    }
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_dashboard_record(dashboard_record)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`t.argsort(..., descending=True, stable=True)` keeps ties in their original order. Reuse the precision and recall
definitions from Part 1.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `validate_dashboard`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Return `{"precise": ..., "covers": ..., "causal": ..., "label_survives": ...}`. `precise` is `precision >=
min_precision`, `covers` is `recall >= min_recall`, `causal` is `ablation_effect > control_effect`, and
`label_survives` is all three. Thresholds are set before you look at the record, which is the point.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def validate_dashboard(
    record: dict, ablation_effect: float, control_effect: float, min_precision: float = 0.6, min_recall: float = 0.5
) -> dict:
    """Three checks a dashboard label has to pass, and whether it passes all of them."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    checks = {
        "precise": record["precision"] >= min_precision,
        "covers": record["recall"] >= min_recall,
        "causal": ablation_effect > control_effect,
    }
    checks["label_survives"] = all(checks.values())
    return checks
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_validate_dashboard(validate_dashboard)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Build the three booleans, then `all(...)` over them.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** will the label "starts with s" survive the audit? If not, which check fails?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    vocab = [model.tokenizer.decode([i]) for i in range(model.cfg.d_vocab)]
    with t.inference_mode():
        main_logit_effects = W_dec[main] @ model.W_U
    record = dashboard_record(main, "starts with s", words, codes[:, main], is_letter, main_logit_effects, vocab)

    def ablation_drop(latent):
        """Mean drop in the S probe's score when `latent` is removed, on the words where it fires."""
        on = codes[:, latent] > 0
        edited = acts[on] - codes[on][:, [latent]] * W_dec[latent][None]
        return ((acts[on] - edited) @ probe_w).mean().item()

    main_drop, control_drop = ablation_drop(main), ablation_drop(random_latent)
    checks = validate_dashboard(record, main_drop, control_drop)
    print(f"latent {main}: fires on {record['n_active']} words, precision {record['precision']:.3f}, "
          f"recall {record['recall']:.3f}")
    print(f"probe-score drop when ablated: {main_drop:.2f} (random latent {random_latent}: {control_drop:.2f})")
    print("checks:", checks)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    top = record["top_examples"][::-1]
    axes[0].barh([w for w, _ in top], [a for _, a in top], color="#2a6f97")
    axes[0].set(title=f"Latent {main}: top words", xlabel="activation")
    active_values = codes[:, main][codes[:, main] > 0].cpu().numpy()
    on_s = codes[is_letter.to(codes.device), main]
    axes[1].hist([active_values, on_s[on_s > 0].cpu().numpy()], bins=25, label=["all words it fires on", "S-words"],
                 color=["#9aa5b1", "#2a6f97"])
    axes[1].set(title=f"Fires on {record['n_active']} words; recall {record['recall']:.2f}", xlabel="activation",
                ylabel="words")
    axes[1].legend(frameon=False)
    logits = record["top_logits"][::-1]
    axes[2].barh([repr(w) for w, _ in logits], [v for _, v in logits], color="#d18f00")
    axes[2].set(title="Tokens it promotes most (direct logit effect)", xlabel="logit effect")
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/dashboard.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

The label passes two checks and fails one. **Precise:** 76% of the 258 words latent 8614 fires on start with s. **Causal:**
removing it lowers the probe's score by 1.00 on its words, against 0.00 for the random latent. **Covers:** it fires on
9% of the 2,182 S-words, far below 50%. The label "starts with s" does not survive.

The histogram shows that the S-words are spread over the whole activation range, so you can't rescue coverage by
lowering a threshold: the latent is simply silent on 91% of S-words. The logit panel adds a clue: the tokens it promotes
most are continuations (`plings`, `addle`, `ustain`, `avage`). This fits a latent that fires at the start of a longer
s-word and predicts the rest of it.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Render it with sae-vis, compare with Neuronpedia

The dashboards in [1.3.3] come from sae-vis. One call renders the same kind of page for our latent, on 128 pile-10k
texts instead of single words. Neuronpedia hosts precomputed dashboards for every latent of these released SAEs, on far
more text.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `neuronpedia_url`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵⚪⚪⚪
>
> You should spend up to 3 minutes on this exercise.
> ```

Neuronpedia's page for a latent is `https://www.neuronpedia.org/{model_id}/{sae_id}/{feature}`. For this lesson the
model id is `gpt2-small`, and the SAE ids are `8-res-jb` (Part 2) and `5-att-kk` (Part 4).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []


def neuronpedia_url(model_id: str, sae_id: str, feature: int) -> str:
    """The Neuronpedia page for one latent."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return f"https://www.neuronpedia.org/{model_id}/{sae_id}/{feature}"
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_neuronpedia_url(neuronpedia_url)
# END HIDE

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    print("S latent:        ", neuronpedia_url("gpt2-small", "8-res-jb", main))
    print("induction feature:", neuronpedia_url("gpt2-small", "5-att-kk", INDUCTION_FEATURE))
    vis_path = utils.render_with_sae_vis(sae, model, pile[:, :64], main, str(Path(tempfile.gettempdir()) / f"sae_vis_{main}.html"))
    print("sae-vis dashboard written to", vis_path, "(open it in a browser)")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Open the Neuronpedia page for the S latent and compare its top activations with your `top_examples`. Neuronpedia
shows the latent on running text, where most tokens are not whole words. Does its explanation mention the first
letter? Does it show the latent firing on word *fragments* (`sus`, `subsc`), which our whole-word list can't contain?
A dashboard is a sample of contexts. Two honest dashboards of the same latent can tell different stories because they
sampled different text.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Summary.** A dashboard of top examples measures precision. A label also needs coverage and a causal effect against a control,
and the S latent fails coverage. Neuronpedia and sae-vis show the same latent on running text, which is a different
sample, so check which contexts a dashboard was built from before you trust its label.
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
Five questions about runs you haven't seen. For each one, the cell after it shows the change in code; don't run it
until you've answered.

1. Answer every question in `my_answers` below, with one sentence of reasoning in `my_reasons`.
2. Run the cell to score yourself with `quiz.score(my_answers)`.
3. Open each **Reveal** for the real numbers and what a good mental model would have said.

Interval questions give full points for the right interval and half for a neighbouring one. The ranking question gives
one point per pair you order correctly, where `=` means "within the stated ε".
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Q1 (Easy, one word): applejack in the toy

**From the lesson.** In the wide toy dictionary, apple's A coordinate was carried by the apple feature, and the
general A feature was silent on apple.

**This question changes.** You add `applejack`.

```diff
- utils.TOY_WORDS
+ utils.TOY_WORDS + ["applejack"]
```

**Question.** Is `applejack` absorbed, i.e. is the wide general A feature silent on it? Answer `yes` or `no`.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Q2 (Medium, five intervals): the letter T

**From the lesson.** The matched S latent fired on 9% of the test S-words.

**This question changes.** You repeat Part 2 for the letter T.

```diff
- LETTER = "s"
+ LETTER = "t"
```

**Question.** What is the matched T latent's recall on the test T-words?

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.05 | 0.05 to 0.1 | 0.1 to 0.2 | 0.2 to 0.3 | 0.3 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Q3 (Medium, five intervals): a narrow SAE

**From the lesson.** In the 24,576-latent SAE, the S latent's recall was 0.09. In Part 3 you saw its
family across widths, but not their recalls.

**This question changes.** You use the 1,536-latent SAE of the feature-splitting family instead, with its own
matched latent.

```diff
- sae = utils.load_sae(utils.RES_RELEASE, HOOK, device)
+ sae = utils.load_sae(utils.SPLITTING_RELEASE, f"{HOOK}_1536", device)
```

**Question.** What is the matched S latent's recall on the test S-words?

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.1 | 0.1 to 0.25 | 0.25 to 0.4 | 0.4 to 0.6 | 0.6 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Q4 (Hard, five intervals): layer 4

**From the lesson.** At layer 8, the absorption rate for S was 0.46.

**This question changes.** You use layer 4's residual stream and layer 4's `gpt2-small-res-jb` SAE, with a new probe
and matched latent.

```diff
- LAYER = 8
+ LAYER = 4
```

**Question.** What is the absorption rate for S at layer 4?

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.2 | 0.2 to 0.35 | 0.35 to 0.5 | 0.5 to 0.7 | 0.7 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Q5 (Hard, ranking, ε = 0.05): after the top head is gone

**From the lesson.** Feature 43256's pre-activation was shared between heads 5.1, 5.5 and 5.9, in that order.

**This question changes.** You mean-ablate head 5.1 and recompute the three heads' shares.

```diff
- shares = head_shares(z_second)
+ ablated = z_second.clone(); ablated[:, 1] = z_mean[1]
+ shares = head_shares(ablated)
```

**Question.** Rank the shares of A = head 5.1, B = head 5.5 and C = head 5.9, smallest first, using `<` and `=` (for
example `A < B = C`).

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

my_answers = {  # Q1: "yes" or "no"; Q2-Q4: "a" to "e"; Q5: a ranking such as "A < B = C"
    "Q1": "",
    "Q2": "",
    "Q3": "",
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
        "Q1": Word("no", points=1),
        "Q2": Interval("c", points=2),
        "Q3": Interval("d", points=3),
        "Q4": Interval("d", points=3),
        "Q5": Ranking("A < C < B"),
    }
)
quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Reveal Q1</summary>

**No** (1 point). The general A feature is 1.0 on `applejack`.

The wide encoder subtracts the `is_apple` coordinate, and `applejack` isn't apple: it has `starts_with_a = 1` and
`is_apple = 0`. Absorption in the toy is tied to the absorbing feature's own concept, not to the spelling it shares.
The same holds in GPT-2: the absorbing latents were word families, so a new word outside every family falls back on
the general latent or on many small ones.
</details>

<details>
<summary>Reveal Q2</summary>

**c, 0.1 to 0.2** (2 points). The T latent's recall is 0.136.

T is no different from S: the Bonus shows every common letter's latent with recall between 0.06 and 0.26 at this layer
and width. If you guessed far higher, you were treating S as unusually bad. It's the norm in this SAE.
</details>

<details>
<summary>Reveal Q3</summary>

**d, 0.4 to 0.6** (3 points). The 1,536-latent SAE's S latent has recall 0.466, five times the 24,576-latent one.

A narrow dictionary has no room for word-family latents, so the letter stays on a broad latent. The Part 3 tree showed
latent 781 firing on 2,264 words. As the dictionary widens, word latents appear and take the letter for their words.
The Bonus traces the whole curve: recall peaks at 1,536 and falls to 0.06 at 24,576.
</details>

<details>
<summary>Reveal Q4</summary>

**d, 0.5 to 0.7** (3 points). At layer 4 the absorption rate for S is 0.59, higher than layer 8's 0.46.

Absorption isn't something that only happens late in the model. The first letter is in the residual stream early (it's
a property of the token), and word-identity latents are common early too, so there's plenty for the letter to be
absorbed into. If you expected a low rate because "early layers are more token-level", remember that word-family
latents are token-level as well.
</details>

<details>
<summary>Reveal Q5</summary>

**A < C < B** (3 points). After ablating head 5.1 the shares are 5.1 0.009, 5.9 0.286 and 5.5 0.386.

Heads in the same layer run in parallel: replacing head 5.1's `z` can't change what heads 5.5 and 5.9 write. Head 5.1's
share falls to almost zero (its mean `z` contributes nothing), and the remaining positive contributions are divided
among the same heads as before, so 5.5 stays ahead of 5.9 (0.24 : 0.18 became 0.39 : 0.29). If you predicted that 5.9
or 5.5 would "take over", you were thinking of backup heads in *later* layers, which this measurement can't see.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The cell below runs every quiz question and checks the written key against the runs.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

EDGES_Q2 = [0.05, 0.1, 0.2, 0.3]
EDGES_Q3 = [0.1, 0.25, 0.4, 0.6]
EDGES_Q4 = [0.2, 0.35, 0.5, 0.7]


def letter(value: float, edges: list[float]) -> str:
    """The interval (a to e) that `value` falls in, given four increasing edges."""
    return "abcde"[sum(value >= edge for edge in edges)]


if MAIN:
    # Q1: the toy with applejack.
    applejack = encode_relu(utils.word_properties(["applejack"]), utils.E_WIDE, np.zeros(3))
    q1 = "yes" if applejack[0, 0] <= 0 else "no"

    # Q2: the letter T at layer 8.
    q2 = letter_absorption("t")["recall"]

    # Q3: the 1,536-latent SAE.
    W_1536, codes_1536 = family[1536]
    q3 = letter_absorption("s", codes=codes_1536, W_dec=W_1536)["recall"]

    # Q4: layer 4.
    acts_4 = utils.word_activations(model, word_ids, "blocks.4.hook_resid_pre")
    sae_4 = utils.load_sae(utils.RES_RELEASE, "blocks.4.hook_resid_pre", device)
    q4 = letter_absorption("s", codes=utils.sae_codes(sae_4, acts_4), W_dec=sae_4.W_dec.detach(), acts=acts_4)[
        "absorption rate"
    ]

    # Q5: shares after mean-ablating head 5.1.
    ablated = z_second.clone()
    ablated[:, 1] = z_mean[1]
    after = head_shares(ablated)
    q5_values = {"A": after[1].item(), "B": after[5].item(), "C": after[9].item()}
    q5 = Ranking.from_values(q5_values, eps=0.05)

    print(f"Q1: applejack's general-A code {applejack[0, 0]:.1f} -> {q1}")
    print(f"Q2: T recall {q2:.3f}  Q3: width-1536 S recall {q3:.3f}  Q4: layer-4 absorption rate {q4:.3f}")
    print("Q5: shares after ablating head 5.1:", {k: round(v, 3) for k, v in q5_values.items()}, "->", q5.key_text)
    assert q1 == quiz.questions["Q1"].key
    assert letter(q2, EDGES_Q2) == quiz.questions["Q2"].key
    assert letter(q3, EDGES_Q3) == quiz.questions["Q3"].key
    assert letter(q4, EDGES_Q4) == quiz.questions["Q4"].key
    assert q5.key_text == quiz.questions["Q5"].key_text
    print("The written key matches these runs.")

    fig, ax = plt.subplots(figsize=(8, 3.5), constrained_layout=True)
    names = ["Q2: T recall", "Q3: width-1536 S recall", "Q4: layer-4 absorption", "Q5: head 5.5 share", "Q5: head 5.9 share"]
    values = [q2, q3, q4, q5_values["B"], q5_values["C"]]
    ax.barh(names[::-1], values[::-1], color="#2a6f97")
    ax.set(xlim=(0, 1), title="The quiz runs")
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/quiz_runs.png" width="800">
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
## Absorption across letters and widths

Chanin et al. report that absorption grows as SAEs get wider. Run `letter_absorption` for every letter with at least
300 words, and for S across the whole feature-splitting family.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    letters = [c for c in "abcdefghijklmnopqrstuvwxyz" if sum(w[0] == c for w in words) >= 300]
    by_letter = pd.DataFrame([letter_absorption(c) for c in letters]).set_index("letter")
    by_width = pd.DataFrame(
        [{"width": w, **letter_absorption("s", codes=family[w][1], W_dec=family[w][0])} for w in utils.SPLITTING_WIDTHS]
    ).set_index("width")
    display(by_width[["latent", "recall", "absorption rate"]])

    fig, (ax_letters, ax_width) = plt.subplots(1, 2, figsize=(13, 4), constrained_layout=True)
    by_letter[["recall", "absorption rate"]].plot.bar(ax=ax_letters, color=["#2a6f97", "#d18f00"])
    ax_letters.set(title="Layer 8, 24,576 latents: every letter with ≥ 300 words", ylim=(0, 1))
    ax_width.plot(by_width.index, by_width["recall"], "o-", color="#2a6f97", label="matched latent's recall")
    ax_width.plot(by_width.index, by_width["absorption rate"], "s-", color="#d18f00", label="absorption rate")
    ax_width.set(xscale="log", xticks=utils.SPLITTING_WIDTHS, xticklabels=utils.SPLITTING_WIDTHS, ylim=(0, 1),
                 title="Letter S across the feature-splitting family", xlabel="SAE width")
    ax_width.legend(frameon=False)
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/absorption_by_letter_and_width.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

On the left, every letter with at least 300 words: the matched latent's recall is between 0.06 (u) and 0.26 (b), and
the absorption rate between 0.35 (v) and 0.62 (m). S is typical.

On the right, letter S across widths. Recall rises from 0.31 at 768 to 0.47 at 1,536, then falls to 0.06 at 24,576.
The absorption rate climbs from 0.06–0.09 at the two narrowest widths to 0.55 at 24,576. Wider dictionaries reconstruct
better and have *more* absorption, which is Chanin et al.'s main finding. Width and training run are confounded here
(one SAE per width), so read it as a trend, not a measured slope.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Anomaly hunt: opposite signs

Can two latents cover the same concept with opposite decoder effects? Build a three-coordinate toy where one latent
writes "+A" on most A-words and another writes "+2A" on one word while a third writes "−A" on the same word. Predict
what `absorption_candidates` and the ablations report before you compute them. A high overlap between two latents'
active sets can hide a sign reversal that only the decoder shows.

## A proposed fix: Matryoshka SAEs

Matryoshka SAEs (Bussmann et al., 2025; Nabeshima, 2024) train nested dictionaries together, so the first $k$ latents
must reconstruct well on their own. A general "starts with S" latent in the small prefix then can't hand its job to
a word latent that only exists later in the dictionary. The papers report much less absorption on first-letter tasks
at similar reconstruction. Reading them after this lesson, ask which of our three checks they would pass.

## What this lesson doesn't show

- **The first-letter cohort is single tokens in a two-token context.** Chanin et al. use in-context prompts and
  Gemma Scope SAEs. Our letter latents are weaker than theirs (recall well below 50% for every letter), so the GPT-2
  numbers show the effect, not its size in modern SAEs.
- **The absorption rule is one choice.** A latent "absorbs" a word when it carries at least 40% of the positive probe
  contributions. Chanin et al. add an ablation test per word. A lower share threshold gives a higher rate.
- **We didn't train any SAE.** Splitting across widths uses one released family, so width and training run are
  confounded.
- **Attention-output features are attributed on one synthetic task.** Feature 43256 is an induction feature on
  repeated random tokens. On natural text it fires on far fewer positions.

## Further reading

- [Chanin et al., A is for Absorption](https://arxiv.org/abs/2409.14507): first-letter ground truth, splitting and
  absorption in trained SAEs.
- [Kissane et al., Interpreting Attention Layer Outputs with Sparse Autoencoders](https://arxiv.org/abs/2406.17759):
  the `hook_z` SAEs and head attribution used in Part 4.
- [Bussmann et al., Learning Multi-Level Features with Matryoshka SAEs](https://arxiv.org/abs/2503.17547).
- [sae-vis](https://github.com/callummcdougall/sae_vis) and [Neuronpedia](https://www.neuronpedia.org/gpt2-small).
'''
