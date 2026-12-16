# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "Read, shrink, predict", "icon": "1-circle-fill", "subtitle": "(12%)"},
    {"title": "Reproduce the headline", "icon": "2-circle-fill", "subtitle": "(25%)"},
    {"title": "Attack it", "icon": "3-circle-fill", "subtitle": "(30%)"},
    {"title": "Verdict and critique note", "icon": "4-circle-fill", "subtitle": "(10%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(15%)"},
    {"title": "Bonus", "icon": "star", "subtitle": "(8%)"},
]
```
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [19.2] Do Real Models Converge? Replicate and Critique the PRH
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
"The better an LLM is at language modeling, the more it tends to align with vision models." That's [Huh et al.](https://arxiv.org/abs/2405.07987)
(2024, §2.4), and their Figure 3 is the evidence: on 1,024 Wikipedia image–caption pairs, the mutual nearest-neighbour score between a language model's caption features and DINOv2's image features rises in a straight line with the language model's score (1 − bits per byte).
Their models run from 560M to 65B parameters, and their alignment numbers sit between about 0.1 and 0.25 on a scale where chance is 0.01.

In [19.1] you saw two ways such a number can rise without anything converging: plain CKA grows with width, and a maximum over layer pairs grows with the number of layers. Both get bigger as models get bigger. So does the rise survive calibration, on models you can run on a laptop?

**Make a prediction first:** across the Pythia ladder, 70M → 160M → 410M → 1B → 1.4B, will *calibrated* alignment with DINOv2 rise, stay flat or fall? Write it down; you'll register it formally in Part 1.

We'll run [10.2]'s loop on this claim: read it, shrink it to what we can test, write predictions and a verdict rule before any run, reproduce the headline, attack it with controls, and give each claim a verdict.
The organisms are Pythia 70M to 1.4B (one architecture, one training set, five sizes) and DINOv2-B, on the authors' own 1,024 pairs. CLIP's two towers, trained to agree, are the positive control; an untrained Pythia and shuffled pairs are the negative ones.

In this section you will:

- extract per-layer features from five language models, a vision model and CLIP, and measure each language model's bits per byte;
- reproduce the raw alignment curve, mutual k-NN maximised over layer pairs, against bits per byte;
- calibrate it with [19.1]'s whole-pipeline permutation null and set it beside debiased CKA (the **signature figure**: raw against calibrated alignment across the ladder, both metrics, with null bands, CLIP and an untrained model on the same axes);
- test caption length and an untrained model, and give each claim a verdict in a critique note.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [19.1] Measuring Convergence: Kernels, CKA and Mutual Neighbours, [12.1] CLIP and SigLIP from Scratch, and [10.2] Replicate and Critique a Fresh Claim.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**The claim card.** Who claimed what, in their own words, and who disagrees:

- [Huh et al., *The Platonic Representation Hypothesis*](https://arxiv.org/abs/2405.07987) (S01). §2.4 and Fig. 3: language models that are better at language align more with DINOv2 (**C1**). §6: denser captions align better (**C3**). Their protocol (App.
C.2): k = 10 neighbours, mean-pooled language features and the vision class token at every layer, the maximum over all layer pairs.
- [Gröger et al., *An Aristotelian View*](https://arxiv.org/abs/2602.14486)
(S03), §6.3: after calibrating each score with a permutation null, the global scores lose most of their trend with model quality (the correlation with the language-model ranking falls from 0.86 to 0.45 for linear CKA) while mutual k-NN keeps it (about 0.85).
Their reading: what converges is **local** (**C4**).
- [You et al., *Structure over Geometry*](https://arxiv.org/abs/2609.27252) (S04): what agrees is which examples are joined, not the distances (**C5**, our Try it).
- [Balestriero and LeCun](https://arxiv.org/abs/2610.39302)
(S02) prove convergence for JEPAs under conditions (a finite world, injective renderings, shared symmetric positives, population minimisers, an identity predictor, a rotation-unique solution) and report a 109M text JEPA aligning with vision as well as much larger language models.
We don't run that claim here (**C8**, author-reported); [19.3] tests the theorem.

Note what S03 found: the *local* trend survived calibration. So "it won't replicate" is not the expected answer; the question is what survives at our scale.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Read, shrink, predict

You'll turn the claims into ones you can test on Pythia and DINOv2, write your predictions as intervals, and fix the verdict rule before any run.

> ##### Learning Objectives
>
> - Shrink a published claim to a testable one at your scale, and say what you changed
> - Register predictions and a verdict rule before the first run

### 2️⃣ Reproduce the headline

You'll extract every layer's features from the five Pythias, DINOv2 and CLIP, measure bits per byte, and draw the raw alignment curve with the positive control.

> ##### Learning Objectives
>
> - Implement mean-pooled language features with padding masked out, and class-token vision features, at every layer
> - Implement bits per byte for a causal language model
> - Reproduce the raw mutual k-NN curve, and check that the positive control clears its null

### 3️⃣ Attack it

You'll calibrate every number with the null of the whole layer search, compare debiased CKA, and run the untrained model, shorter captions and the last layer alone.

> ##### Learning Objectives
>
> - Calibrate alignment with a permutation null of the maximum over layer pairs
> - Implement debiased CKA for every layer pair, and compare local and global scores across the ladder
> - Measure bootstrap intervals over items, and the effect of an untrained model and of caption length

### 4️⃣ Verdict and critique note

You'll apply your registered rule to each claim and write a one-page note.

> ##### Learning Objectives
>
> - Give each claim a verdict with its interval and controls
> - Write a critique note in which a null with a passing positive control is a finished result

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you. You'll predict each result, write down why, then see what happened.

> ##### Learning Objectives
>
> - Predict chance levels, calibrated alignment and rankings in settings you haven't run
> - Name the result your prediction rests on, and notice where your picture breaks down

### ☆ Bonus

Larger Pythias, training checkpoints, a distilled ladder, vision–vision alignment, and what this lesson doesn't show.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

A full run of this notebook took about 5 minutes on one RTX 5090 Laptop GPU, with a peak of 6.8 GiB of GPU memory, so any GPU with 8 GB or more will do. The first run also downloads about 8 GB: five Pythia models, DINOv2-B, CLIP and the 1,024 WIT pairs, each pinned to a revision.
On a CPU the notebook still runs, but the feature extraction and the permutation nulls take much longer. Treat the difficulty ratings and time estimates as relative.
'''


# ! CELL TYPE: code
# ! FILTERS: [python]
# ! TAGS: []

MAIN = __name__ == "__main__"


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import gc
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from IPython import get_ipython
from torch import Tensor

if MAIN:
    if get_ipython() is not None:
        get_ipython().run_line_magic("matplotlib", "inline")

# FILTERS: ~python
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "chapter19_platonic_representation_hypothesis").exists())
# END FILTERS
# FILTERS: python
root_dir = Path(__file__).resolve().parents[3]
# END FILTERS
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
research_tools_dir = str(root_dir / "chapter10_capstone_research_sprint" / "exercises")
if research_tools_dir not in sys.path:
    sys.path.append(research_tools_dir)
from research_tools import ResearchLog, claim_verdict, write_note

from chapter19_platonic_representation_hypothesis.exercises.part2_do_real_models_converge import tests, utils
from chapter19_platonic_representation_hypothesis.exercises.prh_tools import (
    calibrated_p, knn_adjacency, mutual_knn_grid, null_of_max,
)

device = t.device("cuda" if t.cuda.is_available() else "cpu")
if MAIN:
    plt.style.use("seaborn-v0_8-whitegrid")
    run_started = time.perf_counter()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Read, shrink, predict
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Shrinking the claims

S01's ladder spans 560M to 65B parameters across three families; ours spans 70M to 1.4B in one. That's a shrink, and it cuts both ways: one family removes differences in training data and tokenizer, but a ladder that stops at 1.4B may sit below the range where the trend shows. The note must say so.
We keep their protocol where we can: k = 10, the 1,024 WIT pairs, mean-pooled caption tokens, the class token of every DINOv2 block, and the maximum over layer pairs.
We change what we must: bits per byte on a small held-out text sample (64 documents of the Pile) instead of 4M tokens of OpenWebText, no clipping of large feature values (S01 truncates values above the 95th percentile), and caption length tested by truncation, because every pair has one caption.

We test three claims in the core, C5 as Try it, C2 in the Bonus, and record C8 as author-reported.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - write the claims you'll test

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Fill in `CLAIMS` for C1, C3 and C4. Each is a dict with `claim` (the claim in the source's terms), `source` (a link with its section), `test` (what you'll measure on Pythia and DINOv2) and `refuted_if` (the result that would count against it). The test checks that every field is a real sentence and that each source is a link.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# CLAIMS = {
#     "C1": {"claim": "...", "source": "...", "test": "...", "refuted_if": "..."},
#     "C3": {...},
#     "C4": {...},
# }
# END EXERCISE
# SOLUTION
CLAIMS = {
    "C1": {
        "claim": "Language models that are better at language modelling align more with vision models.",
        "source": "https://arxiv.org/abs/2405.07987 (S01, section 2.4 and Fig. 3)",
        "test": "Calibrated mutual k-NN (k = 10, maximum over layer pairs) between each Pythia and DINOv2-B, against bits per byte.",
        "refuted_if": "The calibrated difference between Pythia-1.4B and Pythia-70M has an interval at or below zero.",
    },
    "C3": {
        "claim": "Denser, longer captions align better with vision models.",
        "source": "https://arxiv.org/abs/2405.07987 (S01, section 6)",
        "test": "Calibrated mutual k-NN of Pythia-1.4B with captions cut to 10 and 20 words, against the full captions.",
        "refuted_if": "Cutting the captions doesn't lower calibrated alignment.",
    },
    "C4": {
        "claim": "After calibration the local score keeps the trend with model quality and the global scores lose it.",
        "source": "https://arxiv.org/abs/2602.14486 (S03, section 6.3)",
        "test": "Calibrated mutual k-NN and calibrated debiased CKA side by side across the ladder.",
        "refuted_if": "Debiased CKA keeps the trend as well as mutual k-NN does, or neither keeps it.",
    },
}
# END SOLUTION
# HIDE
if MAIN:
    tests.test_claims(CLAIMS)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

`All tests in `test_claims` passed!`

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - predictions and the verdict rule

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

Before any run, write `PREDICTIONS`: a `(low, high)` interval for each of the raw mutual k-NN of Pythia-1.4B (`raw_1.4b`), its calibrated value (raw minus the mean of the null of the maximum, `calibrated_1.4b`), the calibrated value of CLIP's two towers (`calibrated_clip`) and the calibrated difference between 1.4B and 70M (`rise_70m_to_1.4b`).
Then write your `VERDICT_RULE` and log both with [10.1]'s `ResearchLog`. We'll use [10.1]'s `claim_verdict(effect, published, positive_control_ok, over_control)`: *inconclusive* if the positive control failed, *not replicated* if the effect's interval is at or below 0, *replicated* if it is above 0 and doesn't rule out the published size, *partly replicated* otherwise.
S01 gives no number for the rise at our scale, so the rule needs a smallest rise you'd count, used as the published size. We use 0.02 in calibrated mutual k-NN.

<details><summary>Hint</summary>

Chance for mutual k-NN with k = 10 and 1,024 examples is 10 / 1,023 ≈ 0.01, and S01's numbers sit between about 0.1 and 0.25 for models from 560M up.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

log = ResearchLog()
log.add("question", "Does calibrated alignment with DINOv2 rise across Pythia 70M to 1.4B on S01's 1,024 WIT pairs?")
# EXERCISE
# PREDICTIONS = {"raw_1.4b": (..., ...), "calibrated_1.4b": (..., ...), "calibrated_clip": (..., ...), "rise_70m_to_1.4b": (..., ...)}
# VERDICT_RULE = "..."
# END EXERCISE
# SOLUTION
PREDICTIONS = {"raw_1.4b": (0.08, 0.20), "calibrated_1.4b": (0.03, 0.15), "calibrated_clip": (0.15, 0.50), "rise_70m_to_1.4b": (-0.02, 0.06)}
VERDICT_RULE = (
    "The positive control passes if CLIP's calibrated mutual k-NN has p <= 0.01 and exceeds the largest Pythia's. "
    "Each claim's effect is a 95% bootstrap interval over items, compared with a smallest counted effect of 0.02 by claim_verdict."
)
# END SOLUTION
MIN_EFFECT = 0.02
log.add("registered", f"Predictions {PREDICTIONS}. Verdict rule: {VERDICT_RULE}")
# HIDE
if MAIN:
    tests.test_predictions(PREDICTIONS, VERDICT_RULE, log)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

`All tests in `test_predictions` passed!`

</details>

## Summary of 1️⃣

- We test C1 (better language models align more), C3 (longer captions align better) and C4 (the local score survives calibration, the global one doesn't), on one family of five sizes, and we said what we changed.
- The predictions and the verdict rule are in the log before any number exists, so nothing we see can move them.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Reproduce the headline
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The data

`utils.load_wit_pairs()` loads the 1,024 pairs the authors' code uses (the `wit_1024` branch of `minhuh/prh`, pinned): Wikipedia images with their reference captions. Captions are short (a median of 7 words) and very varied: "Poolbeg generating station after being closed down", "Mount Fuji", a figure legend of 100 words.
The images are shrunk on loading to a shorter side of 256 pixels, which is what DINOv2's processor does anyway; at full size some are 11,000 pixels wide.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

started = time.perf_counter()
images, captions = utils.load_wit_pairs()
text_sample = utils.load_text_sample()
print(f"{len(images)} pairs loaded in {time.perf_counter() - started:.0f} s; caption words: median {np.median([len(c.split()) for c in captions]):.0f}, max {max(len(c.split()) for c in captions)}")
print("first three captions:", captions[:3])


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">1024 pairs loaded in 8 s; caption words: median 7, max 148
first three captions: ['Figure 2 of Paper. Pseudorhabdosynochus sulamericanus from Hyporthodus haifensis. (A) composite, ventral view; tegumental scales not drawn. (B, C) male quadriloculate organ. (D) sclerotised vagina. (A, C) carmine; (B, D)
Berlese.', 'Poolbeg generating station after being closed down', 'Grundig Satellit400 solid-state, digital shortwave receiver, c.1986[1]']</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Features at every layer

We need one vector per example per layer. For a language model, the caption's tokens give a sequence of hidden states at each layer, and S01 averages them; for a ViT, S01 takes the class token, the extra position that the model trains to summarise the image.
Both return a **stack** `[layers + 1, n, d]`: the embedding output and then every block, which `output_hidden_states=True` hands you as a tuple.

The trap is **padding**. A batch of captions is padded on the right to its longest caption, with the end-of-text token as padding. Those positions are not part of the caption, but a causal model still computes hidden states for them, and they differ from caption to caption.
Averaging over them mixes in an amount of "padding state" that depends on how long the *other* captions in the batch are.
The fix is the attention mask: average over positions where it is 1.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - language and vision features

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

Implement:

- `extract_language_features(model, tokenizer, captions, batch_size=64, max_length=128)`: tokenize each batch with padding and truncation, run the model with `output_hidden_states=True`, and average every hidden state over the caption's real tokens (where `attention_mask` is 1). Return a float32 CPU tensor `[layers + 1, n, d]`.
- `extract_vision_features(model, processor, images, batch_size=64)`: `processor(images=batch, return_tensors="pt")["pixel_values"]`, cast to the model's dtype and device, and keep position 0 (the class token) of every hidden state. Return float32 CPU `[layers + 1, n, d]`.

Use `@t.no_grad()`. The tests use tiny random models (no download) and compare with running each caption or image alone, where there is no padding at all; the result must not depend on the batch size.

<details><summary>Hint</summary>

With `mask = enc["attention_mask"][..., None].float()`, the masked mean of a hidden state `h` is `(h * mask).sum(1) / mask.sum(1)`. Cast `h` to float32 first: the models run in fp16.

</details>

<details><summary>Expected output</summary>

`All tests in `test_extract_language_features` passed!`
`All tests in `test_extract_vision_features` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def extract_language_features(model, tokenizer, captions: list[str], batch_size: int = 64, max_length: int = 128) -> Tensor:
    """Every hidden state of a language model, averaged over each caption's real tokens: `[layers + 1, n, d]`, float32, CPU."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    model_device = next(model.parameters()).device
    chunks = []
    for i in range(0, len(captions), batch_size):
        enc = tokenizer(captions[i : i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=max_length)
        ids, mask = enc["input_ids"].to(model_device), enc["attention_mask"].to(model_device)
        hidden = model(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states
        m = mask[..., None].float()
        chunks.append(t.stack([(h.float() * m).sum(1) / m.sum(1) for h in hidden]).cpu())
    return t.cat(chunks, dim=1)
    # END SOLUTION


@t.no_grad()
def extract_vision_features(model, processor, images: list, batch_size: int = 64) -> Tensor:
    """The class token of every hidden state of a ViT: `[layers + 1, n, d]`, float32, CPU."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    param = next(model.parameters())
    chunks = []
    for i in range(0, len(images), batch_size):
        pixels = processor(images=images[i : i + batch_size], return_tensors="pt")["pixel_values"].to(param.device, param.dtype)
        hidden = model(pixel_values=pixels, output_hidden_states=True).hidden_states
        chunks.append(t.stack([h[:, 0].float() for h in hidden]).cpu())
    return t.cat(chunks, dim=1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_extract_language_features(extract_language_features)
    tests.test_extract_vision_features(extract_vision_features)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Bits per byte

S01's x-axis is language-modelling quality, measured in **bits per byte**: the model's total surprise on some held-out text, in bits, divided by the number of bytes of that text.
Per byte rather than per token, because tokenizers differ: a model with a larger vocabulary spends fewer tokens on the same text, and its loss per token isn't comparable. (All Pythias share a tokenizer, but S01's families don't.) Lower is better; a model that knows nothing about English pays about 8 bits for a byte, a good one about 1.
Go deeper: [0.7 Foundations Toolkit, Part 1](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) builds cross-entropy in bits and nats.

The first token of each text has no context, so we don't predict it, and we don't count its bytes either: the bytes are those of tokens 2 to n, exactly the text the surprise is about. Pythia's tokenizer is byte-level, so a token can hold part of a multi-byte character, and `utils.token_bytes(tokenizer, ids)` counts the bytes of a list of token ids exactly.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - bits per byte

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement `bits_per_byte(model, tokenizer, texts, max_tokens=512, batch_size=8)`: cut each text to its first `max_tokens` tokens, sum the negative log-probability (in nats) of every real token after the first given the tokens before it, convert to bits, and divide by the bytes of those predicted tokens.
The test checks it against an explicit loop on a tiny model, and against a model with constant logits, which must pay exactly $\log_2 V$ bits per token.

<details><summary>Hint</summary>

`logits[:, :-1].log_softmax(-1).gather(-1, ids[:, 1:, None])` gives the log-probability of each next token. The positions to count are `mask[:, 1:] == 1`.

</details>

<details><summary>Expected output</summary>

`All tests in `test_bits_per_byte` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def bits_per_byte(model, tokenizer, texts: list[str], max_tokens: int = 512, batch_size: int = 8) -> float:
    """Total surprise of the predicted tokens, in bits, divided by the UTF-8 bytes they spell."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    model_device = next(model.parameters()).device
    nats, n_bytes = 0.0, 0
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(texts[i : i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=max_tokens)
        ids, mask = enc["input_ids"].to(model_device), enc["attention_mask"].to(model_device)
        logits = model(input_ids=ids, attention_mask=mask).logits.float()
        logp = logits[:, :-1].log_softmax(-1).gather(-1, ids[:, 1:, None])[..., 0]
        predicted = mask[:, 1:].bool()
        nats -= logp[predicted].sum().item()
        n_bytes += utils.token_bytes(tokenizer, ids[:, 1:][predicted].tolist())
    return nats / np.log(2) / n_bytes
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_bits_per_byte(bits_per_byte)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Running the ladder

Now the real models, one at a time (each is freed before the next loads). DINOv2-B gives 12 stacks of 768-dimensional class tokens, one per block. CLIP gives two: its text tower's mean-pooled hidden states (13 layers) and its vision tower's class tokens (12 layers), through exactly the same functions.
We drop layer 0 of each vision tower. Before any block has run, the class token is the same learned vector for every image, so its "neighbours" are set by how ties are broken, not by the images. Left in, that one constant layer sets the null's maximum on every permutation: the null loses all its spread, and a 1,000-permutation test becomes a test against one fixed number.
Each Pythia gives its stack of mean-pooled caption features (7 layers for 70M up to 25 for 1.4B) and its bits per byte on 64 held-out documents of the Pile. All models are pinned to a revision.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

started = time.perf_counter()
FEATURES: dict[str, Tensor] = {}
BPB: dict[str, float] = {}

model, processor = utils.load_dinov2(device)
FEATURES["dinov2"] = extract_vision_features(model, processor, images)[1:]  # layer 0's class token is the same for every image
del model
model, processor = utils.load_clip(device)
FEATURES["clip_text"] = extract_language_features(model.text_model, processor.tokenizer, captions, max_length=77)
FEATURES["clip_image"] = extract_vision_features(model.vision_model, processor.image_processor, images)[1:]
del model
for name in utils.PYTHIA_LADDER:
    model, tokenizer = utils.load_pythia(name, device)
    FEATURES[name] = extract_language_features(model, tokenizer, captions)
    BPB[name] = bits_per_byte(model, tokenizer, text_sample)
    del model
    gc.collect()
    t.cuda.empty_cache() if t.cuda.is_available() else None
    print(f"Pythia-{name:>4}: {FEATURES[name].shape[0]:>2} layers of width {FEATURES[name].shape[2]:>4}, bits per byte {BPB[name]:.3f}")
print({k: tuple(v.shape) for k, v in FEATURES.items() if k in ("dinov2", "clip_text", "clip_image")})
print(f"feature extraction took {time.perf_counter() - started:.0f} s")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Pythia- 70m:  7 layers of width  512, bits per byte 1.111
Pythia-160m: 13 layers of width  768, bits per byte 0.967
Pythia-410m: 25 layers of width 1024, bits per byte 0.843
Pythia-  1b: 17 layers of width 2048, bits per byte 0.797
Pythia-1.4b: 25 layers of width 2048, bits per byte 0.768
{'dinov2': (12, 1024, 768), 'clip_text': (13, 1024, 512), 'clip_image': (12, 1024, 768)}
feature extraction took 22 s</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The raw curve

S01's number for a pair of models is the mutual k-NN (k = 10) of the best pair of layers. `mutual_knn_grid` from [19.1] scores every layer pair at once. We put the stacks on the GPU for this; everything else is the code you wrote.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

LADDER = list(utils.PYTHIA_LADDER)
PARAMS = {name: utils.PYTHIA_LADDER[name][2] for name in LADDER}
on_device = lambda key: FEATURES[key].to(device)  # noqa: E731
vision = on_device("dinov2")
RAW = {name: float(mutual_knn_grid(on_device(name), vision).max()) for name in LADDER}
RAW["clip"] = float(mutual_knn_grid(on_device("clip_text"), on_device("clip_image")).max())
for name in LADDER:
    print(f"Pythia-{name:>4}: bits per byte {BPB[name]:.3f}, raw mutual k-NN with DINOv2 {RAW[name]:.3f}")
print(f"CLIP text tower against its image tower: {RAW['clip']:.3f}; chance {10 / 1023:.4f}")
utils.plot_raw_curve(BPB, RAW)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/raw_curve.png" width="650">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Pythia- 70m: bits per byte 1.111, raw mutual k-NN with DINOv2 0.051
Pythia-160m: bits per byte 0.967, raw mutual k-NN with DINOv2 0.057
Pythia-410m: bits per byte 0.843, raw mutual k-NN with DINOv2 0.065
Pythia-  1b: bits per byte 0.797, raw mutual k-NN with DINOv2 0.075
Pythia-1.4b: bits per byte 0.768, raw mutual k-NN with DINOv2 0.076
CLIP text tower against its image tower: 0.118; chance 0.0098</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

Raw mutual k-NN with DINOv2 rises from 0.051 (70M) to 0.076 (1.4B) as bits per byte falls from 1.111 to 0.768. That is the shape of S01's Fig. 3: better language models score higher. The top two sizes are nearly level (1B 0.075, 1.4B 0.076).
Every score is five to eight times the single-pair chance level of 0.0098, and CLIP's towers, trained to agree, score 0.118. But each Pythia number is the best of between 84 and 300 layer pairs, and [19.1] showed that a search alone raises the maximum. The next exercise asks how much of 0.05 to 0.08 the search accounts for.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The positive control first

Before any Pythia number counts, the pipeline has to find alignment where we know there is some. CLIP's two towers were trained to put a caption next to its image, so their alignment must clear the null of the whole layer search by a wide margin. If it didn't, a flat Pythia curve would tell us nothing.

The null is [19.1]'s: re-pair the examples with one permutation for every layer, redo the search, take the maximum, 1,000 times.
One speed-up: re-pairing permutes the vision side only, so the language side's neighbour graph never changes, and we compute it once. `null_of_max` takes any statistic, so we hand it the language side's adjacency and a statistic that only builds the vision side's.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

N_PERM = 1000


def mnn_null(language: Tensor, vision_stack: Tensor, seed: int = 0, n_perm: int = N_PERM) -> tuple[float, Tensor]:
    """The observed maximum of mutual k-NN over layer pairs, and its null of the whole search (the vision side re-paired)."""
    language_adjacency = knn_adjacency(language, 10)
    n = language.shape[1]
    statistic = lambda adj, B: t.einsum("aij,bij->ab", adj, knn_adjacency(B, 10)) / (n * 10)  # noqa: E731
    observed = float(statistic(language_adjacency, vision_stack).max())
    return observed, null_of_max(language_adjacency, vision_stack, n_perm, t.Generator().manual_seed(seed), statistic=statistic).cpu()


started = time.perf_counter()
NULLS: dict[str, Tensor] = {}
observed, NULLS["clip"] = mnn_null(on_device("clip_text"), on_device("clip_image"))
print(f"CLIP: raw {observed:.3f}; null of the maximum: mean {NULLS['clip'].mean():.4f}, 95th percentile {NULLS['clip'].quantile(0.95):.4f}; "
      f"p = {calibrated_p(observed, NULLS['clip']):.4f}; calibrated {observed - float(NULLS['clip'].mean()):.3f} ({time.perf_counter() - started:.0f} s)")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">CLIP: raw 0.118; null of the maximum: mean 0.0124, 95th percentile 0.0136; p = 0.0010; calibrated 0.105 (13 s)</pre>

</details>

## Summary of 2️⃣

- Raw mutual k-NN reproduces S01's shape on 1,024 WIT pairs: 0.051 for Pythia-70M up to 0.076 for 1.4B, falling bits per byte (1.111 to 0.768) going with rising alignment.
- CLIP's text and image towers, trained on paired data, score 0.118, a calibrated 0.105 at p = 0.001. The positive control works, and it sets the scale: the best Pythia gets about half of what a model trained for the pairing gets.
- Layer 0 of a ViT has the same class token for every image. Left in, it makes the null of the maximum a constant, so we drop it.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Attack it
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Calibrating the ladder

A bigger Pythia has more layers (7 for 70M, 25 for 1.4B), so its search over layer pairs is larger, and [19.1] showed that a larger search gives a larger maximum on its own. The **calibrated** alignment is the raw maximum minus the mean of the null of that model's own search: what's left after the search has been paid for.

**Make a prediction first:** Pythia-70M searches 7 × 13 = 91 layer pairs and Pythia-1.4B 25 × 13 = 325. How much of the raw rise from 70M to 1.4B do you expect to survive calibration?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

started = time.perf_counter()
CALIBRATED, P_VALUES = {}, {}
for name in LADDER:
    observed, NULLS[name] = mnn_null(on_device(name), vision)
    CALIBRATED[name], P_VALUES[name] = observed - float(NULLS[name].mean()), calibrated_p(observed, NULLS[name])
    print(f"Pythia-{name:>4}: raw {observed:.3f}, null mean {NULLS[name].mean():.4f} (95th percentile {NULLS[name].quantile(0.95):.4f}), calibrated {CALIBRATED[name]:.3f}, p = {P_VALUES[name]:.4f}")
CALIBRATED["clip"] = RAW["clip"] - float(NULLS["clip"].mean())
print(f"(took {time.perf_counter() - started:.0f} s)")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Pythia- 70m: raw 0.051, null mean 0.0122 (95th percentile 0.0134), calibrated 0.039, p = 0.0010
Pythia-160m: raw 0.057, null mean 0.0124 (95th percentile 0.0136), calibrated 0.044, p = 0.0010
Pythia-410m: raw 0.065, null mean 0.0126 (95th percentile 0.0137), calibrated 0.053, p = 0.0010
Pythia-  1b: raw 0.075, null mean 0.0126 (95th percentile 0.0138), calibrated 0.063, p = 0.0010
Pythia-1.4b: raw 0.076, null mean 0.0126 (95th percentile 0.0138), calibrated 0.063, p = 0.0010
(took 35 s)</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

The null of the maximum sits at 0.0122 to 0.0126 for every Pythia, with 95th percentiles of 0.0134 to 0.0138. That is the price of the search: about 0.003 above the single-pair chance of 0.0098. It is small next to the raw scores, so calibration barely changes the picture: 0.039 (70M), 0.044, 0.053, 0.063 and 0.063 (1.4B).
Every p is 0.001, the smallest a 1,000-permutation test can give: no permutation came close. The rise from 70M to 1B survives calibration; from 1B to 1.4B there is no rise at all.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A global score beside the local one

S03's claim (C4) is that calibration treats local and global scores differently. Mutual k-NN is our local score; for the global one we use CKA, and from [19.1] we know which estimator: plain CKA grows with width (Pythia-1.4B is 2,048 wide, 70M is 512), debiased CKA doesn't.
We need it for every layer pair, so we vectorise [19.1]'s estimator over the stacks.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - debiased CKA for every layer pair

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Implement `debiased_cka_grid(As, Bs)`: debiased linear CKA between every layer of `As` `[La, n, d1]` and every layer of `Bs` `[Lb, n, d2]`, as a float64 `[La, Lb]` tensor.
Compute each stack's Gram matrices once (`[L, n, n]`, diagonals zeroed), then the three terms of the unbiased HSIC from [19.1] with `einsum`, for every pair at once. The test compares every entry with [19.1]'s `debiased_cka`.

<details><summary>Hint</summary>

For zero-diagonal Grams `Ks [La, n, n]` and `Ls [Lb, n, n]`: the first term is `einsum("aij,bij->ab", Ks, Ls)`, the second `einsum("a,b->ab", Ks.sum((1, 2)), Ls.sum((1, 2))) / ((n - 1) * (n - 2))`, the third `2 * einsum("ai,bi->ab", Ks.sum(2), Ls.sum(2)) / (n - 2)`. The denominators need each layer's HSIC with itself: the diagonal of the same function applied to `(Ks, Ks)`.

</details>

<details><summary>Expected output</summary>

`All tests in `test_debiased_cka_grid` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def debiased_cka_grid(As: Tensor, Bs: Tensor) -> Tensor:
    """Debiased linear CKA for every pair of layers: `[La, n, d1]` and `[Lb, n, d2]` give `[La, Lb]` (float64)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    def zero_diagonal_grams(stack: Tensor) -> Tensor:
        stack = stack.double()
        grams = stack @ stack.transpose(1, 2)
        return grams - t.diag_embed(grams.diagonal(dim1=1, dim2=2))

    def hsic_grid(Ks: Tensor, Ls: Tensor) -> Tensor:
        n = Ks.shape[-1]
        first = t.einsum("aij,bij->ab", Ks, Ls)
        second = t.einsum("a,b->ab", Ks.sum((1, 2)), Ls.sum((1, 2))) / ((n - 1) * (n - 2))
        third = 2 * t.einsum("ai,bi->ab", Ks.sum(2), Ls.sum(2)) / (n - 2)
        return (first + second - third) / (n * (n - 3))

    Ks, Ls = zero_diagonal_grams(As), zero_diagonal_grams(Bs)
    self_a, self_b = hsic_grid(Ks, Ks).diagonal(), hsic_grid(Ls, Ls).diagonal()
    return hsic_grid(Ks, Ls) / (self_a[:, None] * self_b[None]).sqrt()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_debiased_cka_grid(debiased_cka_grid)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now plain and debiased CKA, maximised over layer pairs, for each model, and the debiased one calibrated by its own null. Each permutation recomputes a grid of Gram matrices in float64, so we use 200 permutations here instead of 1,000; with p-values at the scale we'll see, that's enough. `utils.biased_cka_grid` is plain CKA for every pair, the estimator from [19.1].
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

started = time.perf_counter()
CKA_RAW, CKA_DEBIASED, CKA_CALIBRATED, CKA_NULLS = {}, {}, {}, {}
for name in [*LADDER, "clip"]:
    language, image_side = (on_device("clip_text"), on_device("clip_image")) if name == "clip" else (on_device(name), vision)
    CKA_RAW[name] = float(utils.biased_cka_grid(language, image_side).max())
    CKA_DEBIASED[name] = float(debiased_cka_grid(language, image_side).max())
    CKA_NULLS[name] = null_of_max(language, image_side, 200, t.Generator().manual_seed(1), statistic=debiased_cka_grid).cpu()
    CKA_CALIBRATED[name] = CKA_DEBIASED[name] - float(CKA_NULLS[name].mean())
    print(f"{name:>5}: plain CKA {CKA_RAW[name]:.3f}, debiased {CKA_DEBIASED[name]:.3f}, calibrated debiased {CKA_CALIBRATED[name]:.3f} (p = {calibrated_p(CKA_DEBIASED[name], CKA_NULLS[name]):.3f})")
print(f"(took {time.perf_counter() - started:.0f} s)")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">  70m: plain CKA 0.200, debiased 0.173, calibrated debiased 0.170 (p = 0.005)
 160m: plain CKA 0.210, debiased 0.178, calibrated debiased 0.175 (p = 0.005)
 410m: plain CKA 0.214, debiased 0.193, calibrated debiased 0.190 (p = 0.005)
   1b: plain CKA 0.227, debiased 0.204, calibrated debiased 0.201 (p = 0.005)
 1.4b: plain CKA 0.214, debiased 0.191, calibrated debiased 0.188 (p = 0.005)
 clip: plain CKA 0.056, debiased 0.033, calibrated debiased 0.031 (p = 0.005)
(took 115 s)</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Intervals over items

Every number so far is one draw from one set of 1,024 pairs. A different 1,024 would give a different number, and the verdicts need intervals. We bootstrap over items: at the best layer pair, each example has its own shared fraction of neighbours, the mean of which is the mutual k-NN, and we resample the examples with replacement.
The interval is for the score at the chosen layer pair; the null above has already paid for the choice. Go deeper: [0.7 Foundations Toolkit, Part 5](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) builds bootstrap intervals and checks their coverage.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - per-item scores and a bootstrap interval

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement `per_item_mutual_knn(X, Y, k=10)`, the shared fraction of each example's `k` neighbours (`[n]`, whose mean is `mutual_knn`), and `bootstrap_over_items(per_item, n_boot=1000, seed=0, alpha=0.05)`, the percentile interval `(low, high)` of the mean when the items are resampled with replacement.
The test checks the per-item values against Python sets, and the interval's width and its coverage of a known mean.

<details><summary>Hint</summary>

`knn_indices` is imported from `prh_tools`. For the bootstrap, `t.randint(n, (n_boot, n), generator=...)` draws all resamples at once.

</details>

<details><summary>Expected output</summary>

`All tests in `test_per_item_mutual_knn` passed!`
`All tests in `test_bootstrap_over_items` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

from chapter19_platonic_representation_hypothesis.exercises.prh_tools import knn_indices


def per_item_mutual_knn(X: Tensor, Y: Tensor, k: int = 10) -> Tensor:
    """For each example, the fraction of its `k` cosine neighbours that X and Y agree on: `[n]`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    nx, ny = knn_indices(X, k), knn_indices(Y, k)
    return (nx[:, :, None] == ny[:, None, :]).any(-1).sum(-1).double() / k
    # END SOLUTION


def bootstrap_over_items(per_item: Tensor, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap interval of the mean of `per_item`, resampling the examples with replacement."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    generator = t.Generator().manual_seed(seed)
    values = per_item.double().cpu()
    draws = t.randint(len(values), (n_boot, len(values)), generator=generator)
    means = values[draws].mean(1)
    low, high = t.quantile(means, t.tensor([alpha / 2, 1 - alpha / 2], dtype=t.float64))
    return float(low), float(high)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_per_item_mutual_knn(per_item_mutual_knn)
    tests.test_bootstrap_over_items(bootstrap_over_items)
# END HIDE


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def best_pair_items(language: Tensor, vision_stack: Tensor) -> Tensor:
    """The per-item mutual k-NN at the best layer pair."""
    grid = mutual_knn_grid(language, vision_stack)
    a, b = divmod(int(grid.argmax()), grid.shape[1])
    return per_item_mutual_knn(language[a], vision_stack[b]).cpu()


ITEMS = {name: best_pair_items(on_device(name), vision) for name in LADDER}
INTERVALS = {name: tuple(x - float(NULLS[name].mean()) for x in bootstrap_over_items(ITEMS[name])) for name in LADDER}
for name in LADDER:
    print(f"Pythia-{name:>4}: calibrated mutual k-NN {CALIBRATED[name]:.3f}, 95% interval over items [{INTERVALS[name][0]:.3f}, {INTERVALS[name][1]:.3f}]")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Pythia- 70m: calibrated mutual k-NN 0.039, 95% interval over items [0.033, 0.044]
Pythia-160m: calibrated mutual k-NN 0.044, 95% interval over items [0.039, 0.050]
Pythia-410m: calibrated mutual k-NN 0.053, 95% interval over items [0.047, 0.058]
Pythia-  1b: calibrated mutual k-NN 0.063, 95% interval over items [0.056, 0.069]
Pythia-1.4b: calibrated mutual k-NN 0.063, 95% interval over items [0.057, 0.069]</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The negative controls: an untrained model and shuffled pairs

An untrained Pythia has the same architecture and the same tokenizer, and random weights. Its caption features still differ from caption to caption (different tokens, different lengths), and two captions that share words still land near each other. So it isn't obvious that it scores zero, and whatever it does score is alignment that training didn't produce.
We use an untrained Pythia-160M, the same config with seeded random weights. Shuffled pairs are the other negative control: they're what the null is made of, so their calibrated score is about 0 by construction.

**Make a prediction first:** will the untrained Pythia-160M's calibrated mutual k-NN be about 0, about the trained 160M's, or in between?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

model, tokenizer = utils.untrained_pythia("160m", seed=0, device=device)
FEATURES["untrained_160m"] = extract_language_features(model, tokenizer, captions)
del model
observed, NULLS["untrained_160m"] = mnn_null(on_device("untrained_160m"), vision)
RAW["untrained_160m"], CALIBRATED["untrained_160m"] = observed, observed - float(NULLS["untrained_160m"].mean())
CKA_DEBIASED["untrained_160m"] = float(debiased_cka_grid(on_device("untrained_160m"), vision).max())
CKA_NULLS["untrained_160m"] = null_of_max(on_device("untrained_160m"), vision, 200, t.Generator().manual_seed(1), statistic=debiased_cka_grid).cpu()
CKA_RAW["untrained_160m"] = float(utils.biased_cka_grid(on_device("untrained_160m"), vision).max())
CKA_CALIBRATED["untrained_160m"] = CKA_DEBIASED["untrained_160m"] - float(CKA_NULLS["untrained_160m"].mean())
print(f"untrained Pythia-160M: raw mutual k-NN {observed:.3f}, calibrated {CALIBRATED['untrained_160m']:.3f} (p = {calibrated_p(observed, NULLS['untrained_160m']):.4f}); trained 160M calibrated {CALIBRATED['160m']:.3f}")
print(f"                       plain CKA {CKA_RAW['untrained_160m']:.3f}, calibrated debiased CKA {CKA_CALIBRATED['untrained_160m']:.3f}")
shuffled = FEATURES["1.4b"][:, t.randperm(len(captions), generator=t.Generator().manual_seed(5))].to(device)
print(f"Pythia-1.4B with its captions shuffled against the images: raw mutual k-NN {float(mutual_knn_grid(shuffled, vision).max()):.4f} (its null mean {NULLS['1.4b'].mean():.4f})")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">untrained Pythia-160M: raw mutual k-NN 0.032, calibrated 0.019 (p = 0.0010); trained 160M calibrated 0.044
                       plain CKA 0.167, calibrated debiased CKA 0.046
Pythia-1.4B with its captions shuffled against the images: raw mutual k-NN 0.0136 (its null mean 0.0126)</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

The untrained Pythia-160M scores a calibrated 0.019 (p = 0.001), against 0.044 for the trained 160M. So nearly half of the trained model's score needs no training at all. Random weights still map captions that share tokens to nearby averages, and captions that share tokens often describe similar images.
This is the floor the ladder should be read against: the rise from 70M to 1.4B (0.039 to 0.063) is real, but the scale starts at about 0.02, not at 0. Shuffling the captions against the images gives a raw 0.0136, next to its null mean of 0.0126, as it must: the shuffled pairs are what the null is made of.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Caption length

S01 reports that denser captions align better (C3). Our captions come one per image, so we test the converse: cut every caption to its first 10 or 20 words and see whether calibrated alignment drops. Most captions are shorter than 10 words already (the median is 7), so the cut only touches the long ones; we report how many it changes.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

started = time.perf_counter()
model, tokenizer = utils.load_pythia("1.4b", device)
TRUNCATION = {"all words": CALIBRATED["1.4b"]}
for words in (20, 10):
    cut = [" ".join(c.split()[:words]) for c in captions]
    observed, null = mnn_null(extract_language_features(model, tokenizer, cut).to(device), vision)
    TRUNCATION[f"{words} words"] = observed - float(null.mean())
    print(f"captions cut to {words} words ({sum(len(c.split()) > words for c in captions)} of 1,024 changed): calibrated mutual k-NN {TRUNCATION[f'{words} words']:.3f} (p = {calibrated_p(observed, null):.4f})")
print(f"all words: {CALIBRATED['1.4b']:.3f} ({time.perf_counter() - started:.0f} s)")
del model
gc.collect()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">captions cut to 20 words (102 of 1,024 changed): calibrated mutual k-NN 0.065 (p = 0.0010)
captions cut to 10 words (328 of 1,024 changed): calibrated mutual k-NN 0.065 (p = 0.0010)
all words: 0.063 (11 s)
0</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The last layer against the best pair

The maximum over layer pairs is a choice, and [19.1] showed what a choice costs. What if we just took the last layer of each model? We look at two models of the ladder here (the quiz asks about the others).
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

for name in ("160m", "1b"):
    observed, null = mnn_null(on_device(name)[-1:], vision[-1:])
    print(f"Pythia-{name:>4}: last layer against DINOv2's last layer: raw {observed:.3f}, calibrated {observed - float(null.mean()):.3f}; best pair: raw {RAW[name]:.3f}, calibrated {CALIBRATED[name]:.3f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Pythia-160m: last layer against DINOv2's last layer: raw 0.057, calibrated 0.047; best pair: raw 0.057, calibrated 0.044
Pythia-  1b: last layer against DINOv2's last layer: raw 0.075, calibrated 0.066; best pair: raw 0.075, calibrated 0.063</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The signature figure

The ladder on the x-axis (parameters, log scale). Top row raw, bottom row calibrated; left column mutual k-NN, right column CKA (plain CKA on top, debiased and calibrated below). Each panel has the null band of every model (the 95th percentile of its null of the maximum, minus the null mean in the bottom row), the untrained Pythia-160M and CLIP's towers as a dashed line.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

utils.plot_signature(
    PARAMS,
    mnn={"raw": RAW, "calibrated": CALIBRATED, "band_raw": {k: float(v.quantile(0.95)) for k, v in NULLS.items()},
         "band_calibrated": {k: float(v.quantile(0.95) - v.mean()) for k, v in NULLS.items()}},
    cka={"raw": CKA_RAW, "calibrated": CKA_CALIBRATED, "band_raw": None,
         "band_calibrated": {k: float(v.quantile(0.95) - v.mean()) for k, v in CKA_NULLS.items()}},
    verdicts=None,
)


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
<details><summary>Help - how should I interpret this?</summary>

Read the left column first. Raw mutual k-NN (top) rises with size, and so does the calibrated score (bottom), well clear of each model's null band. The untrained 160M sits at about a third of the trained 1.4B, and CLIP's towers sit above everything.
The right column tells a different story. Plain CKA is 0.20 to 0.23 for every Pythia and 0.056 for CLIP's towers; debiased and calibrated CKA is 0.17 to 0.20 for every Pythia and 0.031 for CLIP. CKA has no clear trend with size, peaks at 1B, and ranks the positive control last.
A global score of all 1,024 examples at once can be dominated by a few directions of large variance that the two models happen to share (caption length and image type, say) without the neighbourhoods agreeing. That is [19.1]'s local/global 2×2 on real models: the metric choice decides the headline.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - structure over geometry

You et al. (C5) say what agrees across models is which examples are joined, not the distances.
[19.1]'s `mst_edges` and `edge_overlap` let you check: build the minimum spanning tree of Pythia-1.4B's best layer and of DINOv2's best layer and measure their overlap, then do the same with the images shuffled.
Is the overlap above its shuffled control, and by how much compared with mutual k-NN's margin?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

from chapter19_platonic_representation_hypothesis.exercises.prh_tools import edge_overlap, mst_edges

grid = mutual_knn_grid(on_device("1.4b"), vision)
a, b = divmod(int(grid.argmax()), grid.shape[1])
language_tree, vision_tree = mst_edges(FEATURES["1.4b"][a]), mst_edges(FEATURES["dinov2"][b])
shuffled_tree = mst_edges(FEATURES["dinov2"][b][t.randperm(1024, generator=t.Generator().manual_seed(0))])
print(f"best pair: Pythia-1.4B layer {a}, DINOv2 layer {b + 1}; MST edge overlap {edge_overlap(language_tree, vision_tree):.3f}, with the images shuffled {edge_overlap(language_tree, shuffled_tree):.3f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">best pair: Pythia-1.4B layer 22, DINOv2 layer 12; MST edge overlap 0.029, with the images shuffled 0.005</pre>

</details>

## Summary of 3️⃣

- Calibration is cheap here: the search over layer pairs costs about 0.003, and the calibrated ladder (0.039 to 0.063) keeps the raw ladder's shape, flat from 1B to 1.4B.
- The untrained 160M scores a calibrated 0.019. Almost half the trained 160M's score comes without any training.
- Cutting captions to 20 or 10 words *raises* calibrated alignment slightly (0.063 to 0.065), against C3.
- Debiased CKA rises little with size and ranks CLIP's towers far below every Pythia. Mutual k-NN and CKA disagree on the positive control, so a claim about "alignment" must say which one.
- The last layer instead of the best pair changes little for 160M and 1B: 0.047 against 0.044, and 0.066 against 0.063.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Verdict and critique note
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Applying the rule

The rule was fixed in Part 1. For each claim we need an effect with an interval, the smallest effect we'd count (0.02), and whether the positive control passed:

- **C1:** the calibrated rise from Pythia-70M to Pythia-1.4B. Its interval comes from bootstrapping the two models' per-item scores (on the same resampled items, since they share the pairs).
- **C3:** the calibrated drop when captions are cut to 10 words. We have one number and no interval for it, so we give it a point interval and say so.
- **C4:** the calibrated rise from 70M to 1.4B in mutual k-NN minus the same rise in debiased CKA: S03 predicts it is positive (the local trend survives better).
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def paired_rise(small: str, large: str, n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    """Bootstrap interval of calibrated(large) - calibrated(small), resampling the shared items once for both."""
    draws = t.randint(1024, (n_boot, 1024), generator=t.Generator().manual_seed(seed))
    rise = ITEMS[large].double()[draws].mean(1) - ITEMS[small].double()[draws].mean(1)
    rise = rise - (float(NULLS[large].mean()) - float(NULLS[small].mean()))
    return tuple(float(x) for x in t.quantile(rise, t.tensor([0.025, 0.975], dtype=t.float64)))


control_ok = P_VALUES.get("clip", calibrated_p(RAW["clip"], NULLS["clip"])) <= 0.01 and CALIBRATED["clip"] > max(CALIBRATED[n] for n in LADDER)
c1 = paired_rise("70m", "1.4b")
c3 = (TRUNCATION["all words"] - TRUNCATION["10 words"],) * 2
cka_rise = CKA_CALIBRATED["1.4b"] - CKA_CALIBRATED["70m"]
c4 = (c1[0] - cka_rise, c1[1] - cka_rise)
VERDICTS = {
    "C1": claim_verdict(c1, MIN_EFFECT, control_ok),
    "C3": claim_verdict(c3, MIN_EFFECT, control_ok),
    "C4": claim_verdict(c4, MIN_EFFECT, control_ok),
}
print(f"positive control (CLIP) passed: {control_ok}")
for claim, interval in [("C1", c1), ("C3", c3), ("C4", c4)]:
    print(f"{claim}: effect [{interval[0]:+.3f}, {interval[1]:+.3f}] -> {VERDICTS[claim]}")
log.add("confirmation", "Verdicts: " + "; ".join(f"{k}: {v}" for k, v in VERDICTS.items()))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">positive control (CLIP) passed: True
C1: effect [+0.019, +0.030] -&gt; replicated
C3: effect [-0.002, -0.002] -&gt; not replicated
C4: effect [+0.001, +0.013] -&gt; replicated</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

**C1 replicated:** the calibrated rise from 70M to 1.4B is +0.019 to +0.030, above zero and above the smallest counted effect. On this ladder, better language models align more with DINOv2, by about half again.
**C3 not replicated:** cutting to 10 words *raised* the calibrated score by 0.002 (an effect of −0.002 on the drop C3 predicts). With one number we had no interval; the point is that the sign is wrong, not that the effect is small.
**C4 replicated,** narrowly: the mutual k-NN rise minus the debiased-CKA rise is +0.001 to +0.013. That's above zero and reaches half of 0.02, which is what `claim_verdict` asks for. A stricter rule (the whole interval above 0.02) would call it partly replicated, and the CKA side is a point estimate with no interval of its own: read it as weak support.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The note

[10.2]'s `write_note` writes a one-page Markdown note. A negative verdict is only accepted with a passing positive control, a list of what you did differently from the source and the result that would change your mind, which is the point: "not replicated at 1.4B on 1,024 pairs" is a finished result once the positive control has passed and you've said what you changed.
Our checklist answers are short; yours should cite your own numbers.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

CHECKLIST = {
    1: "Primary source S01 (Huh et al. 2024); S03 re-tested it with calibration and found the local trend survives.",
    2: "C1 is a correlational claim across models; our evidence is the same kind, at a smaller scale.",
    3: f"Pythia 70M-1.4B and DINOv2-B are open; S01's ladder starts at 560M. WIT pairs: no licence on the dataset card, not redistributed.",
    4: "1,024 pairs, one seed per model; intervals by bootstrap over items; nulls of 1,000 (mutual k-NN) and 200 (CKA) permutations.",
    5: "Mutual k-NN at the best layer pair is S01's metric; bits per byte on 64 Pile documents instead of 4M OpenWebText tokens.",
    6: "All 1,024 pairs, not selected examples.",
    7: f"The shuffled-pair null is the random baseline; the untrained Pythia-160M scores {CALIBRATED['untrained_160m']:.3f} calibrated.",
    8: "No intervention; not applicable.",
    9: "No training on the pairs; nothing to leak.",
    10: "The layer choice is a search, paid for by the null; k, pooling and feature clipping were not varied.",
    11: "No intervention; not applicable.",
    12: "Alternative: a bigger model's larger layer search, not convergence, raises the raw score. Calibration tells them apart.",
}
note_path = write_note(
    root_dir / ".arena_artifacts" / "notes",
    claim="Language models that are better at language align more with vision models",
    source="https://arxiv.org/abs/2405.07987",
    author="Huh, Cheung, Wang and Isola",
    model="Pythia 70M-1.4B and DINOv2-B, pinned revisions",
    artifacts="minhuh/prh@0220f2b7 (wit_1024)",
    tier="replicate",
    verdict=VERDICTS["C1"],
    positive_control_ok=bool(control_ok),
    expected=f"{PREDICTIONS}",
    observed=f"calibrated mutual k-NN {', '.join(f'{n} {CALIBRATED[n]:.3f}' for n in LADDER)}; CLIP {CALIBRATED['clip']:.3f}; rise 70M to 1.4B [{c1[0]:+.3f}, {c1[1]:+.3f}]",
    alternative=CHECKLIST[12],
    next_experiment="The same pipeline on Pythia 2.8B and 6.9B, and on Pythia's training checkpoints at one size.",
    would_change_my_mind="A calibrated rise whose interval clears 0.02 on a ladder that reaches 6.9B.",
    differences=[
        "Pythia 70M-1.4B instead of BLOOM, OpenLLaMA and LLaMA from 560M up",
        "bits per byte on 64 Pile documents instead of 4M OpenWebText tokens",
        "no clipping of feature values above the 95th percentile",
        "calibration by a permutation null of the whole layer search",
    ],
    verdict_rows=[{"claim": k, "rung": "correlation", "published": "no number at our scale (smallest counted effect 0.02)",
                   "ours": f"[{iv[0]:+.3f}, {iv[1]:+.3f}]", "vs_random": "calibrated (null mean subtracted)", "verdict": VERDICTS[k]}
                  for k, iv in [("C1", c1), ("C3", c3), ("C4", c4)]],
    checklist=CHECKLIST,
    log=log,
)
print(f"note written to {note_path.relative_to(root_dir)} ({len(note_path.read_text().splitlines())} lines)")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">note written to .arena_artifacts/notes/language-models-that-are-better-at-language-align-more-with-.md (57 lines)</pre>

</details>

## Summary of 4️⃣

- A verdict is the registered rule applied to an interval, written down before the run: C1 replicated, C3 not replicated, C4 replicated narrowly.
- The note records what was predicted, what came out and why, including the parts that went against the hypothesis (C3, and CKA ranking CLIP last).
- Your registered predictions are in `log`; compare them with the numbers before you read anyone else's.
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
You've replicated a published claim with its controls. We ran five more experiments on the same features and haven't shown you any of them. Before you see the results, predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you understand a system, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a failure.
It's the most useful thing that can happen in this lesson, because it shows you exactly which part of your picture is off.

**How it works.**

1. Each question shows its change as a diff against a call you made in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result from this lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model would have said.

**Difficulty** says how far a question takes you from what you ran: **Easy** is something you built, used on a case it was designed for; **Medium** is one setting beyond the range you ran; **Hard** is a regime you never saw, or a number rather than a direction.

**Scoring.** The right interval earns full points and a neighbouring interval earns half; a ranking earns one point for each pair of runs you order correctly. There are 13 points in total. The score is for you: it isn't saved or sent anywhere.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

**The baseline.** In your runs: chance for mutual k-NN at k = 10 was 10 / 1,023 = 0.0098; shuffled captions scored a raw 0.0136 next to a null mean of 0.0126; cutting the captions to 20 and 10 words moved the calibrated score from 0.063 to 0.065; the last layer of 160M and 1B scored 0.047 and 0.066 calibrated; and the untrained 160M scored 0.019 calibrated.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. More neighbours &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** Every mutual k-NN in this lesson used k = 10, with a chance level of 10 / 1,023.

**This question changes.** k = 50.

```diff
- per_item_mutual_knn(X, Y, k=10)
+ per_item_mutual_knn(X, Y, k=50)
```

**What is the chance level of mutual k-NN now**, the score of two representations that share nothing?

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.01 | 0.01 to 0.03 | 0.03 to 0.07 | 0.07 to 0.15 | above 0.15 |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. Shuffled captions, calibrated &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** In Part 3 you calibrated Pythia-1.4B's mutual k-NN with DINOv2 against the null of its whole layer search, and printed its raw score with the captions shuffled.

**This question changes.** The captions are shuffled against the images (one fixed permutation) *before* the calibration, which then runs as usual.

```diff
- observed, null = mnn_null(on_device("1.4b"), vision)
+ observed, null = mnn_null(on_device("1.4b")[:, shuffle], vision)
```

**What is the calibrated mutual k-NN** (observed minus the mean of its null)?

| a | b | c | d | e |
|---|---|---|---|---|
| below -0.005 | -0.005 to 0.005 | 0.005 to 0.02 | 0.02 to 0.05 | above 0.05 |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. Five-word captions &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 3 you cut Pythia-1.4B's captions to 20 and 10 words.

**This question changes.** Five words.

```diff
- cut = [" ".join(c.split()[:words]) for c in captions]   # words = 20, 10
+ cut = [" ".join(c.split()[:5]) for c in captions]
```

**By how much does Pythia-1.4B's calibrated mutual k-NN change** (five words minus all words)?

| a | b | c | d | e |
|---|---|---|---|---|
| below -0.04 | -0.04 to -0.015 | -0.015 to -0.005 | -0.005 to 0.005 | above 0.005 |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. The last layer only &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 3 you compared the last layers of Pythia-160M and 1B (against DINOv2's last layer) with their best pairs.

**This question changes.** The models: Pythia-70M, 410M and 1.4B, last layer against DINOv2's last layer, calibrated.

```diff
- for name in ("160m", "1b"):
+ for name in ("70m", "410m", "1.4b"):
      observed, null = mnn_null(on_device(name)[-1:], vision[-1:])
```

**Rank the three by calibrated mutual k-NN, lowest to highest**, writing runs as e.g. `C < B = A`, with `=` for two within 0.005 of each other. The runs are **A** 70M, **B** 410M and **C** 1.4B.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. An untrained 1.4B &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 3 the untrained Pythia-160M was your negative control.

**This question changes.** An untrained Pythia-1.4B (same config, seeded random weights): 25 layers of width 2,048.

```diff
- model, tokenizer = utils.untrained_pythia("160m", seed=0, device=device)
+ model, tokenizer = utils.untrained_pythia("1.4b", seed=0, device=device)
```

**What is its calibrated mutual k-NN with DINOv2?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.005 | 0.005 to 0.015 | 0.015 to 0.03 | 0.03 to 0.05 | above 0.05 |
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
# ! TAGS: []

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking

# Fill in every answer before you open any Reveal below.
my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",
    "Q4": "",  # e.g. "C < B = A", from lowest to highest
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
Now the key, and your score. (The key is written out in the cell below. If you'd rather not see it before you've answered, answer first.)
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

quiz = Quiz({
    "Q1": Interval("c", points=2),
    "Q2": Interval("b", points=2),
    "Q3": Interval("c", points=3),
    "Q4": Ranking("A < B < C"),
    "Q5": Interval("c", points=3),
})
quiz.score(my_answers)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1: more neighbours</summary>

Chance is k / (n − 1) = 50 / 1,023 = **0.0489**. Three shuffles of Pythia-1.4B against DINOv2 at k = 50 measured 0.0503, 0.0490 and 0.0491, mean 0.0495.

**Answer: c.**

**The mental model.** Each of an item's k neighbours in one space lands, under no relation, on a random item of the other space, and is shared with probability k / (n − 1). The models don't matter. Chance grows linearly with k, which is why a raw mutual k-NN at one k can't be compared with another at a different k.

If you chose b, you kept 0.01 from k = 10 and added a little for the larger k.
</details>

<details>
<summary>Reveal - Q2: shuffled captions, calibrated</summary>

The calibrated score is **−0.0007** for each of three null seeds.

**Answer: b.**

**The mental model.** A shuffled pairing is exactly what the null is made of, so the observed maximum is just one more draw from the null and lands at its mean, give or take its spread (about 0.001 here). The search over layer pairs is paid for by the null, so it can't produce a positive number either.

If you chose c, you expected the search over layer pairs to leave something behind after calibration. Calibration removes exactly that.
</details>

<details>
<summary>Reveal - Q3: five-word captions</summary>

With five words (662 of 1,024 captions changed) the calibrated score is 0.0527, a change of **−0.0106** from the full captions' 0.063.

**Answer: c.**

**The mental model.** Cutting to 20 and to 10 words changed little (0.065 both times, slightly *up*), because the median caption has 7 words: those cuts touched 102 and 328 captions, mostly long ones.
At five words most captions lose content words, the ones that name what is in the image, and the score finally drops.
Extrapolating "longer is better" from 20 and 10 words would have given the wrong sign there; extrapolating "length doesn't matter" misses that the cut finally reaches the words that matter.

If you chose d, you carried the flat trend one step further. If you chose a or b, you expected the drop C3 predicts at every cut.
</details>

<details>
<summary>Reveal - Q4: the last layer only</summary>

Last layer against DINOv2's last layer, calibrated: **A** 70M 0.041, **B** 410M 0.056, **C** 1.4B 0.063.

**Answer: A < B < C.**

**The mental model.** Part 3 showed that the last layer gives about the same calibrated score as the best pair for 160M and 1B (0.047 against 0.044, and 0.066 against 0.063). The best pair isn't hidden in the middle of the network, so fixing the layer keeps the ladder's order. All gaps are wider than 0.005.

If you put two of them level, you expected the search to have been doing the work of separating them.
</details>

<details>
<summary>Reveal - Q5: an untrained 1.4B</summary>

The untrained Pythia-1.4B scores a raw 0.0351 and a calibrated **0.0225** (p = 0.001), against 0.019 for the untrained 160M and 0.063 for the trained 1.4B.

**Answer: c.**

**The mental model.** What an untrained model shares with DINOv2 comes from the tokens: captions with the same words get similar averages, whatever the weights. That doesn't need size, so a 1.4B with random weights scores close to what the 160M did (0.0225 against 0.019). Training is what adds the remaining 0.04.

If you chose a, you expected an untrained model to score zero; the 160M had already shown that it doesn't. If you chose d or e, you expected size alone to raise alignment.
</details>

## The runs behind this quiz

Every number in the reveals above comes from the next cell, which reruns all the key runs on the cached features and draws the figure below. You don't need to run it.
It's here so that you can check any answer, and so that the quiz can never drift from the code: the cell ends by checking that the key above matches what the runs produced.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

from bisect import bisect_right


def interval_of(value: float, edges: list[float]) -> str:
    """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
    return "abcde"[bisect_right(edges, value)]


started = time.perf_counter()
g = t.Generator().manual_seed(11)
q1_values = []
for seed in range(3):
    rows = t.randperm(1024, generator=t.Generator().manual_seed(100 + seed))
    q1_values.append(float(per_item_mutual_knn(FEATURES["1.4b"][-1], FEATURES["dinov2"][-1][rows], k=50).mean()))
q1_value = float(np.mean(q1_values))
print(f"Q1: k = 50 on shuffled pairs, three shuffles: {[round(v, 4) for v in q1_values]}; mean {q1_value:.4f} (50/1023 = {50 / 1023:.4f})")

shuffle = t.randperm(1024, generator=t.Generator().manual_seed(7))
q2_runs = []
for seed in range(3):
    observed, null = mnn_null(on_device("1.4b")[:, shuffle], vision, seed=seed)
    q2_runs.append(observed - float(null.mean()))
q2_value = float(np.mean(q2_runs))
print(f"Q2: shuffled captions, calibrated, three null seeds: {[round(v, 4) for v in q2_runs]}; mean {q2_value:+.4f}")

model, tokenizer = utils.load_pythia("1.4b", device)
observed, null = mnn_null(extract_language_features(model, tokenizer, [" ".join(c.split()[:5]) for c in captions]).to(device), vision)
q3_value = observed - float(null.mean()) - CALIBRATED["1.4b"]
print(f"Q3: five-word captions: calibrated {observed - float(null.mean()):.4f}, change {q3_value:+.4f} ({sum(len(c.split()) > 5 for c in captions)} captions changed)")
del model

q4_values = {}
for letter, name in zip("ABC", ("70m", "410m", "1.4b")):
    observed, null = mnn_null(on_device(name)[-1:], vision[-1:])
    q4_values[letter] = observed - float(null.mean())
print("Q4: last layer, calibrated (A 70M, B 410M, C 1.4B):", {k: round(v, 4) for k, v in q4_values.items()})

model, tokenizer = utils.untrained_pythia("1.4b", seed=0, device=device)
observed, null = mnn_null(extract_language_features(model, tokenizer, captions).to(device), vision)
q5_value = observed - float(null.mean())
print(f"Q5: untrained Pythia-1.4B: raw {observed:.4f}, calibrated {q5_value:.4f} (p = {calibrated_p(observed, null):.4f})")
del model
gc.collect()
print(f"key runs took {time.perf_counter() - started:.0f} s")

utils.plot_quiz_runs(
    q1={"k = 10, chance": [10 / 1023], "k = 50, measured": q1_values},
    q2={"shuffled, calibrated": q2_runs},
    q3={"all words": [CALIBRATED["1.4b"]], "20 words": [TRUNCATION["20 words"]], "10 words": [TRUNCATION["10 words"]], "5 words": [CALIBRATED["1.4b"] + q3_value]},
    q4={"70M": [q4_values["A"]], "410M": [q4_values["B"]], "1.4B": [q4_values["C"]]},
    q5={"untrained 160M": [CALIBRATED["untrained_160m"]], "untrained 1.4B": [q5_value], "trained 1.4B": [CALIBRATED["1.4b"]]},
)

# The written key must match what these runs produced.
EDGES = {"Q1": [0.01, 0.03, 0.07, 0.15], "Q2": [-0.005, 0.005, 0.02, 0.05], "Q3": [-0.04, -0.015, -0.005, 0.005], "Q5": [0.005, 0.015, 0.03, 0.05]}
measured = {"Q1": q1_value, "Q2": q2_value, "Q3": q3_value, "Q5": q5_value}
for name, value in measured.items():
    letter = interval_of(value, EDGES[name])
    assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
assert Ranking.from_values(q4_values, eps=0.005).key_text == quiz.questions["Q4"].key_text, f"Q4: the key says {quiz.questions['Q4'].key_text}, the runs say {Ranking.from_values(q4_values, eps=0.005).key_text}"
print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})
if t.cuda.is_available():
    print(f"Peak GPU memory of this whole run: {t.cuda.max_memory_allocated() / 2**30:.1f} GiB")
print(f"whole notebook: {time.perf_counter() - run_started:.0f} s")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/quiz_runs.png" width="1300">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Q1: k = 50 on shuffled pairs, three shuffles: [0.0503, 0.049, 0.0491]; mean 0.0495 (50/1023 = 0.0489)
Q2: shuffled captions, calibrated, three null seeds: [-0.0007, -0.0007, -0.0007]; mean -0.0007
Q3: five-word captions: calibrated 0.0527, change -0.0106 (662 captions changed)
Q4: last layer, calibrated (A 70M, B 410M, C 1.4B): {'A': 0.0412, 'B': 0.0555, 'C': 0.0632}
Q5: untrained Pythia-1.4B: raw 0.0351, calibrated 0.0225 (p = 0.0010)
key runs took 34 s
The key matches the runs: {'Q1': 'c', 'Q2': 'b', 'Q3': 'c', 'Q4': 'A &lt; B &lt; C', 'Q5': 'c'}
Peak GPU memory of this whole run: 6.8 GiB
whole notebook: 270 s</pre>

</details>

<details><summary>Help - how should I read this figure?</summary>

One panel per question, each point one run. **Q1:** the chance level at k = 10 and the measured score of shuffled pairs at k = 50. **Q2:** the calibrated score of shuffled captions, for three null seeds. **Q3:** calibrated alignment against caption length. **Q4:** the last layer of three models, calibrated. **Q5:** the two untrained models and the trained 1.4B.

</details>

## What this quiz tested

- **Q1** tested whether you know what chance is for mutual k-NN: k / (n − 1), whatever the models.
- **Q2** tested what calibration removes. With the pairing destroyed there is nothing left to find, and the calibrated score should sit at zero, inside the null's spread.
- **Q3** tested whether you can carry the truncation trend one step further, from 20 and 10 words to 5.
- **Q4** tested whether the "bigger aligns more" trend survives when you stop searching over layers and fix the layer instead.
- **Q5** tested what an untrained model shares with DINOv2. Random weights still map similar token sets to similar averages, and the untrained 160M already showed how much of the score that buys.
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
## Extending the ladder

- **Pythia 2.8B and 6.9B.** 6.9B in fp16 is about 14 GB and fits a 24 GB GPU; the feature extraction is the same call. Does the calibrated curve bend upward past 1.4B, where S01's ladder starts?
- **Training checkpoints.** Pythia publishes 154 checkpoints of every size (`revision="step1000"` and so on). Alignment against training steps at one size separates "better at language" from "bigger": the architecture stays fixed.
- **A distilled ladder.** The small Qwen3 models are distilled from the large ones, so a Qwen3 ladder confounds "convergence with scale" with "copied from the same teacher". Predict which way the confound pushes before you run it.
- **Vision–vision (C2).** S01's Fig. 2 claims strong vision models align with each other. DINOv2-S, -B and -L against a CLIP image tower is a cheap ladder with the same code.
- **Rosetta on real features.** [19.1]'s Bonus asked whether two representations can be paired without paired examples. Try it on Pythia-1.4B and DINOv2 with the pairs hidden.
- **S02's Flickr arm (C8)** needs about one to two GPU-hours by the authors' estimate; we leave it as author-reported.

Behaviour transfer between real models (does an edit in one model's space carry over to another's?) stays in [11.2] Part 3.

## What this lesson doesn't show

- **One image model, one dataset.** Every number here is against DINOv2-B on 1,024 WIT pairs. A different vision model or dataset could move the curve, and S01's own figure uses many of both.
- **Five sizes from one family.** Five Pythia models over a 20× parameter range cannot show a trend toward a single limit. They can only show whether alignment rises within this range, by more than the null's spread.
- **Mean-pooled captions.** We average the hidden states over each caption's tokens. Other pooling choices (the last token, a learned probe) change the language side and could change the curve.
- **No causal claim.** Even a clean rise with scale doesn't say why. Better language modelling, more data and more parameters all move together on the Pythia ladder.

## Further reading

- Huh et al., [*The Platonic Representation Hypothesis*](https://arxiv.org/abs/2405.07987) (2024), §2.4, Fig. 3 and App. C.2.
- Gröger et al., [*Revisiting the Platonic Representation Hypothesis: An Aristotelian View*](https://arxiv.org/abs/2602.14486) (2026), §6.3.
- Biderman et al., [*Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling*](https://arxiv.org/abs/2304.01373) (2023).
'''
