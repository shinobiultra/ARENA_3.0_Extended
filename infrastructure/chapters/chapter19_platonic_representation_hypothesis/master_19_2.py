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
Take one of the Wikipedia captions we'll use today.

> Poolbeg generating station after being closed down

Show a language model only the captions and a vision model only the photos. Which other entries are closest to Poolbeg? The text might group power stations together. The images might group tall chimneys against a pale sky.
Now give the language model more capacity. Will its neighbours agree more often with the image model's? Or will a bigger model just give us more layers to search for a lucky match?

That's one test of the **Platonic Representation Hypothesis**. [Huh et al.](https://arxiv.org/abs/2405.07987) ask whether increasingly capable models come to represent the world in similar ways.
We'll compare five sizes of Pythia, which share a tokenizer and training data, with a single image model, DINOv2-B. We'll also try CLIP's two towers, which actually trained together.

In this section you will:

- Extract caption and image features and measure how well each Pythia predicts text.
- Recreate the authors' nearest-neighbour comparison and run the entire layer search on shuffled pairs.
- Try random weights, shorter captions and a fixed layer to find out which comparisons depend on your choices.
- Compare local and global agreement, then write a critique that distinguishes what your measurements settle from what remains open.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [19.1] Measuring Convergence: Kernels, CKA and Mutual Neighbours, [12.1] CLIP and SigLIP from Scratch, and [10.2] Replicate and Critique a Fresh Claim.

[19.1]: ../part1_measuring_convergence/19.1_Measuring_Convergence_Kernels_CKA_and_Mutual_Neighbours_exercises.ipynb
[12.1]: ../../../chapter12_vlm_interpretability/exercises/part1_clip_siglip/12.1_CLIP_and_SigLIP_from_Scratch_exercises.ipynb
[10.2]: ../../../chapter10_capstone_research_sprint/exercises/part2_replicate_critique_fresh_claim/10.2_Replicate_and_Critique_a_Fresh_Claim_exercises.ipynb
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
> - Reproduce the raw mutual k-NN curve and test CLIP's two towers against shuffled pairs

### 3️⃣ Attack it

You'll calibrate every number with the null of the whole layer search, compare debiased CKA, and run the untrained model, shorter captions and the last layer alone.

> ##### Learning Objectives
>
> - Calibrate alignment with a permutation null of the maximum over layer pairs
> - Implement debiased CKA for every layer pair, and compare local and global scores across the ladder
> - Measure bootstrap intervals over items, and the effect of an untrained model and of caption length

### 4️⃣ Verdict and critique note

Which statements could another reader defend from your evidence? You'll check the scale of each comparison and write a one-page note.

> ##### Learning Objectives
>
> - Distinguish a conditional interval, a point estimate and a trend across models
> - Explain what the controls rule out and what experiment would change your mind

### 🎯 Held-out Quiz

You'll use the ladder and its controls to predict five results in settings you haven't tried.

> ##### Learning Objectives
>
> - Predict chance levels, calibrated alignment and rankings in settings you haven't run
> - Name the result your prediction rests on, and notice where your picture breaks down

### ☆ Bonus

How could you separate training from scale? We'll consider larger models, checkpoints and alternative vision encoders.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

A full run took about 7½ minutes on one RTX 5090 Laptop GPU, including about 1½ minutes for the quiz. PyTorch allocated up to 6.8 GiB of GPU memory. The GPU monitor recorded an overall peak of 8.9 GiB.
The first run downloads roughly 8 GB of pinned weights and data, including the 1,024 Wikipedia image–caption pairs (WIT).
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
    calibrated_p, knn_adjacency, knn_indices, mutual_knn_grid, null_of_max,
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
## A shared neighbour

Suppose the nearest entries to Poolbeg have row IDs `[3, 5, 6]` in caption space and `[5, 2, 3]` in image space. IDs 3 and 5 appear in both. The score for Poolbeg is $2/3$, even though neither match is in the same position.
**Mutual k-NN** averages this fraction over the rows. Perfect agreement gives 1. A trickier question is what we'd get by accident.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - how many chances did we give the models? (no code)

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 5 minutes on this exercise.
> ```

Take seven pairs, three neighbours per row, no ties and no self-matches. Uniformly shuffle the pairing. For one fixed pair of layers, work out the expected score for Poolbeg.
Would that be a fair baseline if you tried a dozen layer pairs and reported the largest score? Describe a control that would settle this.

<details><summary>Hint</summary>

Condition on which image Poolbeg gets. Where can each of the three other caption IDs land? Do the layers get to see different shuffled versions of the dataset?

</details>

<details><summary>Solution</summary>

Each candidate lands among the three image neighbours with probability $3/6$. Add the three indicator expectations to get $1.5$ shared IDs on average. Dividing by 3 gives an expected fraction of $0.5$. The indicators can be dependent.

If two layer pairs score $1/3$ and $2/3$ on one shuffle, recording the winner gives $2/3$. In general $\mathbb E[\max_j S_j]\geq\max_j \mathbb E[S_j]$, since the maximum beats or ties each $S_j$ on every draw.
Repeating identical layers can't raise the maximum, so the number of layers alone won't tell us the size of the bias.

Re-pair the images once per draw, use those same rows at every layer, and **search again**. Comparing against a shuffle of the original winner would let the real data search while the control gets one try.

</details>

[Go deeper into permutation tests in 0.7, Part 5](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb).
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Shrinking the claims

How much of a published experiment can we keep on one GPU?

- [Huh et al. (2024), §2.4, Fig. 3 and Appendix C.2](https://arxiv.org/html/2405.07987v5#A3.SS2) report that better language models align more with vision models (**C1**).
  They also find that more descriptive captions improve alignment (**C3**, [Fig. 9 and Appendix E](https://arxiv.org/html/2405.07987v5#A5)).
- [Gröger et al., §6.3 and Appendix E.8, Table 2](https://arxiv.org/html/2602.14486v2#A5.SS8) compare how well each metric tracks language-model rank before and after calibration.
  Mutual k-NN keeps its trend while global metrics such as centred kernel alignment (CKA) lose much of theirs (**C4**).
- [You et al.](https://arxiv.org/abs/2609.27252) ask whether models agree more about which examples are connected than about distances between them (**C5**, our Try it).
  [Balestriero and LeCun](https://arxiv.org/abs/2610.39302) study the conditions for convergence under a different training objective, JEPA (**C8**, explored in [19.3]).

For C1 we'll keep the 1,024 WIT pairs, $k=10$, mean-pooled caption tokens, image class tokens and a search over layer pairs. Our Pythias span 70M to 1.4B, one family in place of BLOOM, OpenLLaMA and LLaMA.
We'll skip feature clipping above the 95th percentile and the paper's extra comparison with concatenated layers.

We'll measure language quality on 64 documents from [pile-10k](https://huggingface.co/datasets/NeelNanda/pile-10k) in place of 4M OpenWebText tokens.
[Pythia trained on the Pile](https://arxiv.org/abs/2304.01373), so we can't assume these documents were unseen. For C3 we can cut a WIT caption short.
The authors asked a model to summarise dense captions from a different dataset, DCI. A prefix can cut through a phrase and a good summary can preserve it.

Here are the comparisons to register. We'll call the best layer score minus the **mean of the shuffled maxima** the calibrated score. Repeat the search separately for each model and caption condition.

- **C1.** Measure the calibrated mutual k-NN difference, **1.4B minus 70M**, with a paired interval over rows. Also check which model predicts text better.
  The size contrast only tests the proposed direction if the larger model has lower bits per byte.
- **C3.** At 1.4B measure the same score on original captions **minus** ten-word prefixes. Keep the twenty-word cap as a second check. Both are point comparisons.
- **C4.** For each of mutual k-NN and debiased CKA, measure the Pearson correlation between the five models' language **ranks** and their alignment **scores**, before and after calibration.
  Give the worst language model rank 1. Keep the actual spacing on the alignment axis. Ranking both axes would answer a different question.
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

Fill in `CLAIMS` for C1, C3 and C4. Each is a dict with `claim` (the claim in the source's terms), `source` (a link with its section), `test` (what you'll measure on Pythia and DINOv2) and `refuted_if` (the result that would
count against it). The test checks whether you filled in the fields and supplied a link. You decide whether the proposed experiment could actually contradict the claim.

<details><summary>Hint</summary>

Could you observe the same result if model size only increased the number of layers you searched? Which column of your claim would have to mention the control?

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# CLAIMS = {
#     "C1": {"claim": "...", "source": "...", "test": "...", "refuted_if": "..."},
#     "C3": {"claim": "...", "source": "...", "test": "...", "refuted_if": "..."},
#     "C4": {"claim": "...", "source": "...", "test": "...", "refuted_if": "..."},
# }
# END EXERCISE
# SOLUTION
CLAIMS = {
    "C1": {
        "claim": "Language models that are better at language modelling align more with vision models.",
        "source": "https://arxiv.org/abs/2405.07987 (Huh et al., section 2.4 and Fig. 3)",
        "test": "Check the language ordering, then compare calibrated mutual k-NN with DINOv2-B, 1.4B minus 70M, on the same rows.",
        "refuted_if": "With lower bits per byte for 1.4B and CLIP passing, the calibrated difference has an interval at or below zero.",
    },
    "C3": {
        "claim": "More descriptive captions align better with vision models.",
        "source": "https://arxiv.org/abs/2405.07987 (Huh et al., Fig. 9 and Appendix E)",
        "test": "Pythia-1.4B calibrated mutual k-NN on original captions minus ten-word prefixes, with a second check at twenty.",
        "refuted_if": "Our proxy predicts a drop at ten words. A flat or higher score goes against that prediction here.",
    },
    "C4": {
        "claim": "After calibration the local score keeps the trend with model quality and the global scores lose it.",
        "source": "https://arxiv.org/abs/2602.14486 (Gröger et al., section 6.3 and Appendix E.8)",
        "test": "Compare each metric's Pearson correlation with Pythia's language rank before and after null subtraction.",
        "refuted_if": "Both correlations stay strong after calibration, or both collapse on our five models.",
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

``All tests in `test_claims` passed!``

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

**Make a prediction first:** after subtracting each model's average shuffled maximum, will the largest Pythia align more with DINOv2 than the smallest one?

Write `PREDICTIONS` as a `(low, high)` interval for each quantity in the next cell. The first three are the largest model's raw maximum, its calibrated score (raw minus mean shuffled maximum) and CLIP's calibrated score.
The last is the calibrated difference, 1.4B minus 70M.

Put the following rule into your own words in `VERDICT_RULE` and record it with the predictions in `ResearchLog`.

- **C1.** Require CLIP's two towers to beat every Pythia on calibrated mutual k-NN and have a permutation $p \leq 0.01$. Also require lower bits per byte at 1.4B than at 70M. If either check fails, C1 is inconclusive.
  Use a paired 95% bootstrap interval for the rise, conditional on the fitted neighbour graphs. We set a reference rise of 0.02 for this exercise. Huh et al. give no effect size for our ladder.
- **C3.** Compare full captions with ten-word prefixes. Report the sign and size of the difference. Keep the claim about caption density open.
- **C4.** Compare the trends for the two metrics separately. Five language models and a single vision encoder give us a descriptive check only.

Once both checks pass, [10.2]'s `claim_verdict` calls C1 *not replicated* if the interval's upper end is at or below zero.
It calls it *replicated* if the lower end is positive and the upper end reaches **half** the reference size (0.01). Other intervals count as *partly replicated*. Decide now what stronger evidence you'd want before generalising.

<details><summary>Hint</summary>

At $k=10$ a single pair of unrelated layers scores $10/1023$ in expectation. What might that tell you about the difference between the raw and calibrated predictions?

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

log = ResearchLog()
log.add("question", "Does calibrated alignment with DINOv2 rise across Pythia 70M to 1.4B on 1,024 WIT pairs?")
# EXERCISE
# PREDICTIONS = {"raw_1.4b": (..., ...), "calibrated_1.4b": (..., ...), "calibrated_clip": (..., ...), "rise_70m_to_1.4b": (..., ...)}
# VERDICT_RULE = "..."
# END EXERCISE
# SOLUTION
PREDICTIONS = {"raw_1.4b": (0.08, 0.20), "calibrated_1.4b": (0.03, 0.15), "calibrated_clip": (0.15, 0.50), "rise_70m_to_1.4b": (-0.02, 0.06)}
VERDICT_RULE = (
    "For C1 require CLIP p <= 0.01 and higher calibrated mutual k-NN than every Pythia. "
    "Also require lower bits per byte at 1.4B than at 70M. Otherwise C1 is inconclusive. "
    "Apply claim_verdict to the paired 95% item interval for 1.4B minus 70M with reference size 0.02. "
    "Report C3's full-minus-ten-word difference and C4's Pearson correlations of scores with language rank descriptively."
)
# END SOLUTION
REFERENCE_RISE = 0.02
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

``All tests in `test_predictions` passed!``

</details>

## Summary of 1️⃣

- Even unrelated features can share neighbours. Each control draw should have as many opportunities to find a match as the real data.
- You've recorded a rule for C1 and separate checks for C3 and C4 before looking at the data.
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

`utils.load_wit_pairs()` loads the 1,024 pairs the authors' code uses (the `wit_1024` branch of `minhuh/prh`, pinned): Wikipedia images with their reference captions.
Captions are short (a median of 7 words) and very varied: "Poolbeg generating station after being closed down", "Mount Fuji", a figure legend of 100 words.
The loader shrinks large images to a short side of 256 pixels. You may see a Pillow size warning on this dataset. One of the pinned images exceeds 100 million pixels before resizing. Leave the warning enabled.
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">1024 pairs loaded in 11 s; caption words: median 7, max 148
first three captions: ['Figure 2 of Paper. Pseudorhabdosynochus sulamericanus from Hyporthodus haifensis. (A) composite, ventral view; tegumental scales not drawn. (B, C) male quadriloculate organ.
(D) sclerotised vagina. (A, C) carmine; (B, D) Berlese.', 'Poolbeg generating station after being closed down', 'Grundig Satellit400 solid-state, digital shortwave receiver, c.1986[1]']</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Features at every layer

We need one vector per example per layer. For a language model we average the hidden states of the caption tokens at each layer. For a vision transformer we take its class token, the extra position trained to summarise the image.
Both return a **stack** `[layers + 1, n, d]`: the embedding output and then every block, which `output_hidden_states=True` hands you as a tuple.

The trap is **padding**. A batch of captions is padded on the right to its longest caption, with the end-of-text token as padding.
Those positions are not part of the caption, but a causal model still computes hidden states for them, and they differ from caption to caption.
Averaging over them mixes in an amount of "padding state" that depends on how long the *other* captions in the batch are.
Take a row that ends in a real end-of-text marker followed by two padding tokens. The final three IDs can be identical. Their attention mask is `[1, 0, 0]`. Average over positions where that mask is 1.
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

- `extract_language_features(model, tokenizer, captions, batch_size=64, max_length=128)`: tokenize each batch with padding and truncation, run the model with `output_hidden_states=True`, and average every hidden state over
  the caption's real tokens (where `attention_mask` is 1). Return a float32 CPU tensor `[layers + 1, n, d]`.
- `extract_vision_features(model, processor, images, batch_size=64)`: `processor(images=batch, return_tensors="pt")["pixel_values"]`, cast to the model's dtype and device, and keep position 0 (the class token) of every
  hidden state. Return float32 CPU `[layers + 1, n, d]`.

Use `@t.no_grad()`. The tests use tiny random models with the pinned tokenizer and image processor. They compare with running each item alone. Changing batch size should preserve your results.
The test image model has a different dtype from the processor output, just as a half-precision model would on a GPU. You can inspect `model.device` and `model.dtype`, or the model's first parameter.

<details><summary>Hint</summary>

For a batch with lengths 2 and 5, what shape makes the mask broadcast across every feature? What denominator does each caption need? Accumulate in float32 even if the model runs in fp16.

</details>

<details><summary>Expected output</summary>

``All tests in `test_extract_language_features` passed!``
``All tests in `test_extract_vision_features` passed!``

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

Fig. 3 puts $1-\text{bits per byte}$ on the horizontal axis. A model pays more bits for tokens it finds surprising. If two predicted tokens have probabilities $1/2$ and $1/8$, they cost $1+3=4$ bits.
If they spell five bytes, that gives $4/5=0.8$ bits per byte. Summing **before** dividing lets us compare models with different tokenizers without giving short documents extra weight. Lower is better.

Go deeper: [0.7 Foundations Toolkit, Part 1](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) builds cross-entropy in bits and nats.

The first token of each text has no context, so we don't predict it, and we don't count its bytes either: the bytes are those of tokens 2 to n, exactly the text the surprise is about.
Pythia's tokenizer is byte-level, so a token can hold part of a multi-byte character, and `utils.token_bytes(tokenizer, ids)` counts the bytes of a list of token ids exactly.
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

Implement `bits_per_byte(model, tokenizer, texts, max_tokens=512, batch_size=8)`: cut each text to its first `max_tokens` tokens, sum the negative log-probability (in nats) of every real token after the first given the
tokens before it, convert to bits, and divide by the bytes of those predicted tokens.
The test checks it against an explicit loop on a tiny model, and against a model with constant logits, which must pay exactly $\log_2 V$ bits per token.

<details><summary>Hint</summary>

If a two-token document shares a batch with a longer one, which logit row predicts its second token? Check the mask at the target position. Convert nats to bits with the same factor you'd use to convert $\ln 2$ to 1.

</details>

<details><summary>Expected output</summary>

``All tests in `test_bits_per_byte` passed!``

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

Run the models one at a time. Pythia's caption features use up to 128 tokens. CLIP uses up to 77. We'll measure bits per byte on the first 64 Pile documents, each cut to 2,000 characters and then at most 512 tokens.

**Make a prediction first:** at the input of the very first attention block, could DINOv2's class token distinguish a power station from a radio?

<details><summary>Answer</summary>

Every image starts with the same learned class token. Any neighbours at that layer would be picked by a tie-breaking rule.
A constant layer can distort the maximum on both real and shuffled data, and its centred Gram matrix is zero. We drop that layer from each vision tower. The caption embeddings already depend on the text, so we keep them.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

started = time.perf_counter()
FEATURES: dict[str, Tensor] = {}
BPB: dict[str, float] = {}

model, processor = utils.load_dinov2(device)
FEATURES["dinov2"] = extract_vision_features(model, processor, images)[1:]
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
feature extraction took 34 s</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The raw curve

`mutual_knn_grid` from [19.1] returns the fraction of shared neighbours for every layer pair at $k=10$. We'll take the maximum. On the horizontal axis we'll put the language score, with better predictions to the right.

**Make a prediction first:** which pair of adjacent sizes will show the biggest gain in neighbour overlap?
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

Does the part of the curve with the biggest improvement in language modelling also have the biggest change in alignment?

<details><summary>Answer</summary>

From 70M to 160M we save 0.144 bits per byte and gain about 0.006 in overlap. From 410M to 1B we save only 0.046 bits per byte but gain about 0.010. The ordering agrees with Fig. 3, yet the steps differ.
Look especially at the last two models, at 0.075 and 0.076.

Even the first point is well above the chance score of 0.0098 for **one** pair. But it won a search over 84 pairs, and the final point won a search over 300. How much does that buy us?

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The positive control first

CLIP's towers were trained to connect an image to its caption. Our pooling and neighbour test differ from CLIP's training objective. If they can't pick up any agreement even here, how would we interpret a flat Pythia curve?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - put the whole layer search in the control

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

Implement `mnn_null`. Given `language [La, n, da]` and `vision_stack [Lb, n, db]` on the same device, return two things.

1. The **observed** maximum mutual k-NN over all $L_a L_b$ pairs with $k=10$.
2. A length-`n_perm` CPU tensor of **shuffled** maxima in draw order. Use a local CPU `t.Generator().manual_seed(seed)` and one `t.randperm(n, generator=...)` per draw on the vision rows.
   The permutation is shared across vision layers. Recompute the maximum each time.

You can use `null_of_max(As, Bs, n_perm, generator, statistic=...)` from [19.1]. It permutes the rows of `Bs`, asks your statistic for the layer grid and takes that grid's maximum on each draw. First try `mutual_knn_grid`.
Then make the large run cheaper by computing `knn_adjacency(language, 10)` just once. Each entry of this `[La, n, n]` tensor indicates whether row $j$ is a neighbour of row $i$ at layer $a$.

Cache the text graph only. On the image side, shuffle the **features** and rebuild the neighbours using [19.1]'s `knn_indices` or `knn_adjacency` on that row order.
If several images tie for the tenth slot, `topk` can pick a different ID after a shuffle. Permuting both axes of a saved image graph freezes the old choice.

<details><summary>Hint</summary>

For two binary adjacency matrices, what does the sum of their elementwise product count? How many directed edges does each matrix have? Which two indices must disappear when you combine a stack of text graphs with a stack of image graphs?

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

N_PERM = 1000


def mnn_null(language: Tensor, vision_stack: Tensor, seed: int = 0, n_perm: int = N_PERM) -> tuple[float, Tensor]:
    """The observed maximum of mutual k-NN over layer pairs, and its null of the whole search (the vision side re-paired)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    language_adjacency = knn_adjacency(language, 10)
    n = language.shape[1]

    def statistic(adj: Tensor, images: Tensor) -> Tensor:
        return t.einsum("aij,bij->ab", adj, knn_adjacency(images, 10)) / (n * 10)

    observed = float(statistic(language_adjacency, vision_stack).max())
    return observed, null_of_max(language_adjacency, vision_stack, n_perm, t.Generator().manual_seed(seed), statistic=statistic).cpu()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_mnn_null(mnn_null)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

``All tests in `test_mnn_null` passed!``

</details>

**Make a prediction first:** with 1,000 shuffles, how far will the 95th percentile of CLIP's shuffled maxima sit above the single-pair baseline of 0.0098?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,Consolas,monospace">CLIP: raw 0.118; null of the maximum: mean 0.0124, 95th percentile 0.0136; p = 0.0010; calibrated 0.105 (19 s)</pre>

</details>

How does the number of shuffles limit the smallest permutation $p$ you can report?

<details><summary>Answer</summary>

Count the observed pairing as well. If $b$ shuffled maxima reach the observed maximum among $B$ draws, [19.1]'s permutation test gives $(1+b)/(1+B)$. Here $1/1001$ rounds to 0.0010.
The 95th percentile is 0.0136 and the observation is 0.118, so CLIP clears this part of our rule. We still need the calibrated Pythia scores to check the rest.

</details>

## Summary of 2️⃣

- Each point on the raw curve pairs a language score with the winner of a layer search. Comparing models means accounting for how many chances each had to win.
- CLIP tests whether our procedure can detect agreement in two towers trained together. Compare its maximum with its shuffled maxima, then use the same procedure on each Pythia.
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

How much credit should the larger models get for searching more pairs? The 410M model actually has more layers than the 1B. Use the baseline from each model's own search.

$$
\text{calibrated score}=\max_{a,b} S_{ab}
-\frac{1}{B}\sum_{s=1}^{B}\max_{a,b}S^{(s)}_{ab}.
$$

Here $S^{(s)}$ scores the $s$-th shuffle. For CLIP, $13\times12=156$ layer pairs share one permutation per draw. We use the 12 image layers after the initial embedding.

**Make a prediction first:** Pythia-70M searches $7\times12=84$ pairs and Pythia-1.4B searches $25\times12=300$. How much will calibration change the difference between the two raw scores?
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
(took 53 s)</pre>

</details>

How large a change in the shuffled mean would explain the entire raw difference?

<details><summary>Answer</summary>

We'd need about $0.076-0.051=0.025$. We see $0.0126-0.0122=0.0004$. This is a useful falsification of the search-only explanation. The two largest models both round to 0.063 after calibration.

The individual $p$-values test each model against random pairing. Even five tiny $p$-values would be compatible with five identical scores. To assess a rise we need a contrast between models.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A global score beside the local one

Can a pair of models agree on who is closest to Poolbeg while disagreeing about the rest of the dataset? Mutual k-NN cares about a short list of IDs.
Linear **centred kernel alignment** (CKA) measures agreement across the whole table of pairwise dot products, after centring.

In [19.1], wider unrelated vectors could score highly on plain CKA. A vector's dot product with itself grows with width, giving two Gram matrices similarly prominent diagonals even if the off-diagonal entries don't match.
We'll use the debiased estimator from [19.1] and test the effect of searching layers separately.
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
Work in float64 throughout. For each layer form a Gram matrix and set its diagonal to zero. For one pair of these symmetric matrices $K,L$ with $n \geq 4$, the unbiased HSIC estimate from [19.1] is

$$
h(K,L)=\frac{1}{n(n-3)}
\left[
\sum_{ij} K_{ij}L_{ij}
+\frac{(\sum_{ij}K_{ij})(\sum_{ij}L_{ij})}{(n-1)(n-2)}
-\frac{2\sum_i(\sum_j K_{ij})(\sum_j L_{ij})}{n-2}
\right].
$$

Return $h(K,L)/\sqrt{h(K,K)h(L,L)}$. Assume positive self-terms. The correction targets HSIC, so the ratio needn't be unbiased. A negative estimate is possible. Evaluate the grid together so the permutations stay fast.

<details><summary>Hint</summary>

The last term asks how strongly the two matrices agree on which rows have large totals. What shape do you get if you sum over neighbours first? Which entries of a within-stack HSIC grid give the self-terms?

</details>

<details><summary>Expected output</summary>

``All tests in `test_debiased_cka_grid` passed!``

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
The next cell searches all layer pairs for both plain and debiased CKA. It calibrates **only the debiased estimator**. We use 200 permutations to limit the cost of recomputing the float64 Gram matrices.
This gives a smallest possible $p$ of $1/201$.

**Make a prediction first:** where will CLIP rank if the metric compares the whole Gram matrix?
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
(took 151 s)</pre>

</details>

Can you rank the models by their permutation $p$-values alone?

<details><summary>Answer</summary>

CLIP beats its own shuffled control, yet its calibrated debiased CKA is 0.031, below every Pythia. CLIP's objective rewards matching an image to its own caption.
It needn't give the two towers matching **within-tower** dot products at the layers and pooling we used.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Intervals over items

One caption might share five of its ten neighbours and another none. How sensitive is our mean to which rows get more weight?
At each model's winning layer pair, freeze the neighbour lists and resample their per-row fractions with replacement. Hold the shuffled mean fixed too.

These are **conditional, descriptive intervals**. Two rows can share neighbours. The bootstrap treats their scores as independent and doesn't repeat graph construction or layer selection.
It doesn't give 95% coverage for the entire procedure on a new WIT sample. A permutation test calibrates selection under random pairing, a different question.

Go deeper: [0.7 Foundations Toolkit, Part 5](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) builds bootstrap intervals and checks their coverage.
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

Implement `per_item_mutual_knn(X, Y, k=10)`, the shared fraction of each example's `k` neighbours (`[n]`, whose mean is `mutual_knn`), and `bootstrap_over_items(per_item, n_boot=1000, seed=0, alpha=0.05)`, the percentile
interval `(low, high)` of the mean when the items are resampled with replacement.
Use the supplied `k` for both the list lengths and the denominator. The checks include the default of ten neighbours and a larger neighbourhood. The two feature widths can differ.

Draw `n_boot` resamples, each as long as the input. Seed a local generator with `seed`. Return the $\alpha/2$ and $1-\alpha/2$ quantiles of the resampled means. The tests include independent samples and a skewed list of scores.

<details><summary>Hint</summary>

`knn_indices` returns one list of neighbour IDs per row. What if the same IDs appear in a different order? In the bootstrap, do you want quantiles of individual scores or of resampled means?

</details>

<details><summary>Expected output</summary>

``All tests in `test_per_item_mutual_knn` passed!``
``All tests in `test_bootstrap_over_items` passed!``

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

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

Could the tokenizer, architecture and pooling alone preserve enough structure to align with DINOv2? We'll initialise a fresh Pythia-160M with seed 0.
Then we'll leave the trained 1.4B weights intact and shuffle the captions once with seed 5. The first control keeps the pairing, the second keeps the learned features.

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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,Consolas,monospace">untrained Pythia-160M: raw mutual k-NN 0.032, calibrated 0.019 (p = 0.0010); trained 160M calibrated 0.044
                       plain CKA 0.167, calibrated debiased CKA 0.046
Pythia-1.4B with its captions shuffled against the images: raw mutual k-NN 0.0136 (its null mean 0.0126)</pre>

</details>

Which control breaks the link between words and images?

<details><summary>Answer</summary>

A random Pythia-160M reaches 0.019 calibrated against 0.044 for the trained one. Shared token identities might already put related captions close together after pooling. This is one random initialisation.
We haven't isolated a mechanism or established a universal floor.

Shuffling captions (seed 5) breaks the pairing. That maximum, 0.0136, is about 0.001 above the trained 1.4B model's shuffled mean of 0.0126. An individual shuffle can land on either side of the mean.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Caption length

Will a shorter prefix disrupt agreement? Huh et al. found that denser summaries helped on DCI. Here the median WIT caption has only seven words. Consider the Poolbeg caption. Would either a ten-word or a twenty-word cap remove anything?

We'll count captions that lose words. Splitting and rejoining also normalises whitespace, and the feature extractor still imposes its 128-token cap on all conditions.

**Make a prediction first:** which cut, if either, will reduce alignment by at least 0.005?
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
    print(f"captions cut to {words} words ({sum(len(c.split()) > words for c in captions)} of 1,024 shortened): calibrated mutual k-NN {TRUNCATION[f'{words} words']:.3f} (p = {calibrated_p(observed, null):.4f})")
print(f"all words: {CALIBRATED['1.4b']:.3f} ({time.perf_counter() - started:.0f} s)")
del model
gc.collect()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">captions cut to 20 words (102 of 1,024 shortened): calibrated mutual k-NN 0.065 (p = 0.0010)
captions cut to 10 words (328 of 1,024 shortened): calibrated mutual k-NN 0.065 (p = 0.0010)
all words: 0.063 (26 s)
0</pre>

</details>

Would a small permutation $p$ for the ten-word prefixes tell us whether shortening the captions helped?

<details><summary>Answer</summary>

No. Each $p$ tests a pairing against its own shuffle. Both cuts score about 0.065 compared with 0.063 for the original captions. To assess a **difference** we'd need uncertainty on that contrast itself.
And only 328 of 1,024 captions lost words at the ten-word cap.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The last layer against the best pair

The raw maximum can never be below the raw last-layer score. But we calibrate each against its **own** shuffle distribution.

**Make a prediction first:** can the last layers of Pythia-160M and DINOv2 beat the best pair after calibration?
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,Consolas,monospace">Pythia-160m: last layer against DINOv2's last layer: raw 0.057, calibrated 0.047; best pair: raw 0.057, calibrated 0.044
Pythia-  1b: last layer against DINOv2's last layer: raw 0.075, calibrated 0.066; best pair: raw 0.075, calibrated 0.063</pre>

</details>

How do the two shuffled means affect the comparison between the last layer and the best pair?

<details><summary>Answer</summary>

The raw maxima and fixed scores match to three decimals here. A fixed pair needs a baseline near 0.0098 while the search costs 0.0124–0.0126. Subtracting the smaller baseline gives the last pair an advantage of about 0.003.
Choosing whichever procedure scores higher after looking at both would itself be a new search.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The signature figure

Will the ordering of models survive both calibration and a change of metric? Follow the red points across model sizes, then compare them with the black cross (untrained 160M) and the green line (CLIP).

On the left, both panels use mutual k-NN. On the right we switch from plain CKA above to calibrated **debiased** CKA below.
The blue strip runs from single-pair chance to the shuffled maximum's 95th percentile in the upper left. Below, it runs from zero to the corresponding percentile minus the null mean.
We didn't run a plain-CKA null, so the upper right has no strip. None of these strips is an interval for the red curve.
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
Where does CLIP rank? Which panel alone would let you attribute the change in CKA to calibration?

<details><summary>Answer</summary>

CLIP ranks first on neighbour overlap and last on CKA. A few high-variance directions can matter greatly to CKA yet have little influence on which ten neighbours win. The ranking alone doesn't tell us which directions matter here.

The right panels change **two** things, the HSIC estimator and the null subtraction. To isolate the latter, compare debiased CKA before and after calibration in the table above. We'll bring those numbers back in Part 4.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - structure over geometry

[You et al.](https://arxiv.org/abs/2609.27252) suggest looking for shared connections even at a global scale.
We'll build two minimum spanning trees (MSTs), one joining caption vectors and one joining image vectors, and count the fraction of edges they share.

Run the cell at the winning layer pair, then change `use_last` to `True`. Which pairs, if any, beat their shuffled controls? Why might choosing layers with mutual k-NN give this test a head start?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

from chapter19_platonic_representation_hypothesis.exercises.prh_tools import edge_overlap, mst_edges

grid = mutual_knn_grid(on_device("1.4b"), vision)
use_last = False
a, b = (grid.shape[0] - 1, grid.shape[1] - 1) if use_last else divmod(int(grid.argmax()), grid.shape[1])
language_tree, vision_tree = mst_edges(FEATURES["1.4b"][a]), mst_edges(FEATURES["dinov2"][b])
shuffled_tree = mst_edges(FEATURES["dinov2"][b][t.randperm(1024, generator=t.Generator().manual_seed(0))])
pair_label = "last pair" if use_last else "best pair"
print(f"{pair_label}: Pythia-1.4B layer {a}, DINOv2 layer {b + 1}; MST edge overlap {edge_overlap(language_tree, vision_tree):.3f}, with the images shuffled {edge_overlap(language_tree, shuffled_tree):.3f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,Consolas,monospace">best pair: Pythia-1.4B layer 22, DINOv2 layer 12; MST edge overlap 0.029, with the images shuffled 0.005</pre>

</details>

<details><summary>Answer</summary>

The selected pair shares 0.029 of its edges against 0.005 on one shuffle. We chose the layers on these same examples using another measure of connections.
To test that entire procedure, each shuffle would need to select its own layers. A preselected last pair avoids that search. Neither comparison directly measures agreement on distances.

</details>

## Summary of 3️⃣

- Compare changes in the shuffled maximum with changes in the raw score to test whether a larger search could explain the effect.
- Randomising weights keeps captions paired with images. Shuffling breaks that pairing. The two controls ask different questions.
- A prefix comparison probes a change in input. A last-layer comparison probes layer selection. Neither tells us how calibration changes the trend for each metric.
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
## How should we compare the trends?

Do the two metrics track language quality equally well after calibration? To answer C4, first check whether a direct comparison of the two endpoint changes would make sense.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - check a proposed verdict (no code)

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 5 minutes on this exercise.
> ```

A colleague subtracts the change in debiased CKA from the change in mutual k-NN, using the calibrated scores at 1.4B minus 70M. Work out the difference using the rounded endpoints. Now report CKA in hundredths and repeat.
Should that change a verdict about **which metric tracks language quality better**?

<details><summary>Hint</summary>

What happens to the ordering of the five models when you change units? What happens to the differences between adjacent scores?

</details>

<details><summary>Solution</summary>

The rises are $0.063-0.039=0.024$ and $0.188-0.170=0.018$. Their difference is $+0.006$. In hundredths of CKA the second rise becomes $1.8$. Subtract that from $0.024$ and the sign flips. No model or neighbourhood changed.

Subtracting the CKA point estimate from both endpoints of a k-NN interval has another flaw. It treats CKA as known exactly, even though we estimated it on the **same** rows.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - compare each metric with the language ranking

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

[Gröger et al., §6.3 and Appendix E.8, Table 2](https://arxiv.org/html/2602.14486v2#A5.SS8) compare each metric with the same language-model ranking.
Use the Pearson correlation between the **rank** of the language model and its **score** on that metric. Multiplying the score by a positive constant leaves the correlation unchanged. The numerator and denominator scale together.

Implement `rank_trend(bpb, scores)`. Use exactly the models in `bpb`, in matching order in both arrays. Give the worst language model (largest bits per byte) rank 1 and the best rank $m$ for $m$ models.
Assume distinct bits per byte and nonconstant scores. Return the correlation as a number. You can use `np.corrcoef`.

<details><summary>Hint</summary>

Sorting model names once by language quality can save you from having to build a rank lookup. Which of the two axes still needs its original spacing?

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def rank_trend(bpb: dict[str, float], scores: dict[str, float]) -> float:
    """Pearson correlation of strength rank (1 = worst) with the model's alignment score."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    ordered = sorted(bpb, key=bpb.__getitem__, reverse=True)
    ranks = np.arange(1, len(ordered) + 1)
    return float(np.corrcoef(ranks, [scores[name] for name in ordered])[0, 1])
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_rank_trend(rank_trend)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

``All tests in `test_rank_trend` passed!``

</details>

## Applying the rule

For C1 we'll resample the per-item **differences** at the two models' chosen layer pairs. The same row gets the same weight for both models. Keep this interval even if the two endpoint language scores tie or reverse.
In that case the contrast no longer tests the registered direction, so C1 stays open.

C3 has a point contrast only. For C4 keep the CKA estimator fixed on both sides of the comparison. Skip the rank comparison if any language scores tie.

**Make a prediction first:** will subtracting the shuffled means substantially weaken either correlation with language rank?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def c1_verdict(bpb: dict[str, float], interval: tuple[float, float], control_ok: bool) -> str:
    """The registered endpoint contrast tests C1 only when 1.4B predicts text better."""
    if bpb["1.4b"] < bpb["70m"]:
        return claim_verdict(interval, REFERENCE_RISE, control_ok)
    return "inconclusive"


def paired_rise(small: str, large: str) -> tuple[float, float]:
    """Conditional item interval, holding the two selected layer pairs and null means fixed."""
    low, high = bootstrap_over_items(ITEMS[large] - ITEMS[small])
    offset = float(NULLS[large].mean()) - float(NULLS[small].mean())
    return low - offset, high - offset


if MAIN:
    tests.test_c1_verdict(c1_verdict)
    control_ok = calibrated_p(RAW["clip"], NULLS["clip"]) <= 0.01 and CALIBRATED["clip"] > max(CALIBRATED[n] for n in LADDER)
    c1 = paired_rise("70m", "1.4b")
    c3 = TRUNCATION["all words"] - TRUNCATION["10 words"]
    trends = {}
    if len(set(BPB.values())) == len(BPB):
        trends = {
            "mutual k-NN": (rank_trend(BPB, RAW), rank_trend(BPB, CALIBRATED)),
            "debiased CKA": (rank_trend(BPB, CKA_DEBIASED), rank_trend(BPB, CKA_CALIBRATED)),
        }
    VERDICTS = {
        "C1": c1_verdict(BPB, c1, control_ok),
        "C3": "inconclusive",
        "C4": "inconclusive",
    }
    print(f"positive control (CLIP) passed: {control_ok}")
    print(f"bits per byte at 1.4B {BPB['1.4b']:.3f}, at 70M {BPB['70m']:.3f}")
    if BPB["1.4b"] >= BPB["70m"]:
        print("1.4B did not predict text better. The registered size contrast cannot settle C1.")
    print(f"C1: conditional item interval [{c1[0]:+.3f}, {c1[1]:+.3f}] -> {VERDICTS['C1']}")
    print(f"C3: full minus ten words {c3:+.3f} (point estimate)")
    if not trends:
        print("C4: language scores tie, so we skip the rank comparison.")
    for metric, (before, after) in trends.items():
        print(f"C4: {metric} correlation with language rank {before:.3f} -> {after:.3f}")
    log.add("confirmation", "Verdicts: " + "; ".join(f"{k}: {v}" for k, v in VERDICTS.items()))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">All tests in `test_c1_verdict` passed!
positive control (CLIP) passed: True
bits per byte at 1.4B 0.768, at 70M 1.111
C1: conditional item interval [+0.019, +0.030] -&gt; replicated
C3: full minus ten words -0.002 (point estimate)
C4: mutual k-NN correlation with language rank 0.978 -&gt; 0.978
C4: debiased CKA correlation with language rank 0.784 -&gt; 0.784</pre>

</details>

Revisit C4. Does the pattern in this table match Table 2 of Gröger et al.? Which of your three claims has an interval that you can feed to the verdict rule?

<details><summary>Answer</summary>

**C1.** CLIP passed the control and the 1.4B model had lower bits per byte than the 70M. Subtracting the unrounded scores gives a rise of about 0.025.
The conditional interval $[0.019,0.030]$ is positive and its upper end exceeds 0.01. That earns *replicated* under our rule for this ladder. The lower end is **below** 0.02. We haven't established a rise of at least 0.02.

**C3.** The full-minus-ten-word difference is about $-0.002$. The sign goes against our prefix prediction. We have no interval for the difference and we changed how the captions were shortened. The density claim remains open.

**C4.** To three decimal places the correlations are unchanged. Mutual k-NN gives 0.978 before and after calibration, and debiased CKA gives 0.784 both times.
The cell uses the unrounded scores. Rounding them first can make the local trend look slightly weaker after calibration.

In [Table 2](https://arxiv.org/html/2602.14486v2#A5.SS8), mutual k-NN at $k=10$ goes from 0.85 to 0.84 and the row labelled *Unbiased CKA* goes from 0.65 to −0.01.
Their linear CKA row (0.86 to 0.45) is a different estimator. Our five pairs of models, with one common vision encoder, don't show that divergence. The paper compares 204 model pairs and uses a different calibration rule.
We use simple null subtraction, one of the alternatives in [Appendix E.3](https://arxiv.org/html/2602.14486v2#A5.SS3). This small check leaves the general claim inconclusive.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The note

Use `write_note` from [10.2] to leave a local Markdown note. Record the observed endpoint difference even when C1 is inconclusive. Put the result that could overturn your conclusion in `would_change_my_mind`.
If the CLIP control failed, stop and investigate before writing a finished note. The table's interval headings apply to the C1 item bootstrap only. Label the other rows explicitly.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

CHECKLIST = {
    1: "Huh et al. (2024), Fig. 3 and Fig. 9. Gröger et al. (2026), Table 2.",
    2: (
        f"C1 is correlational. Bits per byte at 1.4B {BPB['1.4b']:.3f}, at 70M {BPB['70m']:.3f}. "
        + ("1.4B predicts text better." if BPB["1.4b"] < BPB["70m"] else "The language ordering required by C1 is absent.")
    ),
    3: "Pythia 70M to 1.4B and DINOv2-B. WIT images and captions are loaded from the pinned subset and stay local.",
    4: "1,024 pairs. C1 resamples rows with graphs and layer choices fixed. C3 and C4 are descriptive.",
    5: "Maximum mutual k-NN at k=10. Language rank from 64 Pile documents with unknown pretraining overlap.",
    6: "All 1,024 WIT pairs enter each comparison.",
    7: f"Repeat every search on shuffled pairs. Random Pythia-160M scores {CALIBRATED['untrained_160m']:.3f} calibrated.",
    8: "Caption prefixes can change meaning and whitespace as well as length.",
    9: "The same rows select and evaluate layers. There is no independent test of the chosen pair.",
    10: "Permutation nulls repeat the layer search, 1,000 draws for mutual k-NN and 200 for debiased CKA.",
    11: "No claim that training caused the observed trend across sizes.",
    12: "A larger search could inflate the raw maximum. Compare the raw change with the change in the mean shuffled maximum.",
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
    observed=(
        f"Calibrated mutual k-NN {', '.join(f'{n} {CALIBRATED[n]:.3f}' for n in LADDER)}, CLIP {CALIBRATED['clip']:.3f}. "
        f"1.4B minus 70M {CALIBRATED['1.4b'] - CALIBRATED['70m']:+.3f} with conditional 95% interval [{c1[0]:+.3f}, {c1[1]:+.3f}]."
    ),
    alternative=CHECKLIST[12],
    next_experiment="The same pipeline on Pythia 2.8B and 6.9B, and on Pythia's training checkpoints at one size.",
    would_change_my_mind=(
        "No rise on new pairs with layers selected on the original WIT sample and CLIP still passing."
        if VERDICTS["C1"] == "replicated"
        else "Lower bits per byte at 1.4B and a clear rise on new pairs with layers selected on the original WIT sample and CLIP still passing."
    ),
    differences=[
        "Pythia 70M-1.4B instead of BLOOM, OpenLLaMA and LLaMA",
        "bits per byte on 64 Pile documents instead of 4M OpenWebText tokens",
        "no clipping above the 95th percentile or comparison with concatenated layers",
        "search null mean subtracted per model, instead of the thresholding rule of Gröger et al.",
        "WIT caption prefixes in place of summaries of DCI captions",
    ],
    verdict_rows=[
        dict(claim="C1", rung="correlation", published="positive trend", ours=f"[{c1[0]:+.3f}, {c1[1]:+.3f}] conditional",
             vs_random="null means subtracted", verdict=VERDICTS["C1"]),
        dict(claim="C3", rung="caption cut", published="denser improves", ours=f"{c3:+.3f} full minus ten, no CI",
             vs_random="null means subtracted", verdict=VERDICTS["C3"]),
        dict(claim="C4", rung="trend", published="local trend survives, global weakens",
             ours=", ".join(f"{k} r {before:.3f} to {after:.3f}" for k, (before, after) in trends.items()) + " (no CI)"
                  if trends else "Language scores tie, rank comparison skipped.",
             vs_random="before and after null subtraction", verdict=VERDICTS["C4"]),
    ],
    checklist=CHECKLIST,
    log=log,
)
print(f"note written to {note_path.relative_to(root_dir)} ({len(note_path.read_text().splitlines())} lines)")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,Consolas,monospace">note written to .arena_artifacts/notes/language-models-that-are-better-at-language-align-more-with-.md (58 lines)</pre>

</details>

## Summary of 4️⃣

- **C1** pairs a language-quality comparison with a conditional interval for the calibrated 1.4B minus 70M difference. Check CLIP and the language ordering before interpreting the verdict.
- **C3** compares original captions and prefixes. A result about prefixes leaves the claim about dense summaries open.
- **C4** compares each metric with the language ranking before and after calibration. The five models share one vision encoder, which limits how far we can generalise.

Compare the predictions in `log` with the observed values. What evidence would most change your conclusion?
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
Can you predict which parts of your interpretation will survive a change of setting? This quiz follows Stanford's [Deep Learning Alchemy](https://deep-learning-alchemy.github.io/) format.
The questions hold back **comparisons** on the same WIT pairs. They don't introduce an independent evaluation set.

1. Read each diff against a call you ran. Before experimenting, enter all five answers and a sentence naming the lesson result behind each prediction.
2. Run `quiz.score(my_answers)`, then open the reveals. Your answers stay local.
3. Each correct interval earns full points. The ranking earns one point per correctly ordered pair. There are 13 points in total.

**Easy** questions use a control you built. **Medium** questions change a setting. The **Hard** question asks how much of a trend survives a second control.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

**Keep the units straight.** The neighbour score is a fraction. The raw maximum includes the layer search. The calibrated score subtracts that search's mean shuffled maximum. We'll sometimes ask for a change between two calibrated scores.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. More neighbours &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** The Poolbeg example counted shared IDs, then divided by the list length. We used ten neighbours per row on WIT.

**This question changes.** Fix the last layers of Pythia-1.4B and DINOv2. Shuffle the image rows. Increase the list length and report a **count per row**.

```diff
- per_item_mutual_knn(X, Y[rows], k=10).mean()
+ 50 * per_item_mutual_knn(X, Y[rows], k=50).mean()
```

**How many IDs per row will appear on both lists on average?** Predict the mean across three independent shuffles (seeds 100, 101 and 102). Check whether the expectation for random lists lands in the same interval.

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.1 | 0.1 to 0.5 | 0.5 to 1 | 1 to 2 | 2 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. Shuffled captions, calibrated &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** In Part 3 you shuffled Pythia-1.4B's captions once (seed 5) and compared the raw maximum with the shuffled mean from the original search.

**This question changes.** Draw a **different** caption shuffle (seed 7). Keep that pairing fixed while rebuilding the search null three times, with null seeds 0, 1 and 2. Each null uses 1,000 image permutations.

```diff
- shuffled = FEATURES["1.4b"][:, t.randperm(1024, generator=t.Generator().manual_seed(5))]
+ shuffled = FEATURES["1.4b"][:, t.randperm(1024, generator=t.Generator().manual_seed(7))]
+ observed, null = mnn_null(shuffled.to(device), vision, seed=seed)
```

**What is the mean calibrated mutual k-NN** across these three estimates of `observed - null.mean()`? Explain which source of randomness the repeats measure.

| a | b | c | d | e |
|---|---|---|---|---|
| below −0.005 | −0.005 to 0.005 | 0.005 to 0.02 | 0.02 to 0.05 | 0.05 or more |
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

**Predict the signed change** in Pythia-1.4B's calibrated mutual k-NN, five words **minus** the original captions. Repeat the full search and null (seed 0) on the shortened captions before subtracting. A loss is negative.

| a | b | c | d | e |
|---|---|---|---|---|
| below −0.04 | −0.04 to −0.015 | −0.015 to −0.005 | −0.005 to 0.005 | 0.005 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. The last layer only &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 3 you compared the last layers of Pythia-160M and 1B (against DINOv2's last layer) with their best pairs.

**This question changes.** Use the other three Pythias. Compare the gains from scaling with the effect of searching at one size.

```diff
- for name in ("160m", "1b"):
+ for name in ("70m", "410m", "1.4b"):
      observed, null = mnn_null(on_device(name)[-1:], vision[-1:])
```

**Rank these three changes from smallest to largest.** Use calibrated scores throughout, each with its own null (seed 0).

- **A** is the gain from 70M to 410M at the last layers.
- **B** is the gain from 410M to 1.4B at the last layers.
- **C** is the **absolute** difference between last layers and best pair at 1.4B.

Write your ranking like `A = C < B`. Use `=` if two changes differ by at most 0.005.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. An untrained 1.4B &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** At 160M we had a trained model and a randomly initialised one. Subtracting their calibrated scores gives a within-size contrast.

**This question changes.** Give the trained 1.4B model its own random baseline, using the same initialisation seed and 1,000-permutation calibration (null seed 0).

```diff
- model, tokenizer = utils.untrained_pythia("160m", seed=0, device=device)
+ model, tokenizer = utils.untrained_pythia("1.4b", seed=0, device=device)
```

**What percentage of the trained rise from 160M to 1.4B remains after subtracting each model's own random baseline?** Write $T$ for trained and $U$ for untrained calibrated mutual k-NN. Predict

$$
100 \times \frac{(T_{1.4B}-U_{1.4B})-(T_{160M}-U_{160M})}{T_{1.4B}-T_{160M}}.
$$

A negative value means the adjusted ordering reverses. A value above 100% is possible if the larger random model scores lower.

| a | b | c | d | e |
|---|---|---|---|---|
| below 0% | 0% to 25% | 25% to 50% | 50% to 90% | 90% or more |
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

my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",
    "Q4": "",  # e.g. "A = C < B", from smallest to largest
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
The next cell shows the key and scores your answers.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking

quiz = Quiz({
    "Q1": Interval("e", points=2),
    "Q2": Interval("b", points=2),
    "Q3": Interval("c", points=3),
    "Q4": Ranking("C < B < A"),
    "Q5": Interval("d", points=3),
})
quiz.score(my_answers)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1: more neighbours</summary>

**Answer: e.** With seeds 100, 101 and 102 the measured fractions were 0.0503, 0.0490 and 0.0491, averaging 0.0495. Multiplying the unrounded mean by 50 gives **2.473 shared neighbours per row**.

**The mental model.** Each of 50 candidates has probability $50/1023 \approx 0.0489$ of appearing in the other list. The expected **count** is $50^2/1023 \approx 2.44$.
Making both lists five times longer multiplies the expected count by 25.

If you chose a, you may have stopped at the fraction. If you chose b, you may have lengthened just one of the two lists.
</details>

<details>
<summary>Reveal - Q2: shuffled captions, calibrated</summary>

**Answer: b.** Caption shuffle 7 gave **−0.0007** after calibration, rounded to four decimals for each of null seeds 0, 1 and 2.

**The mental model.** The observed maximum now comes from a random pairing. It can sit above or below the mean of the shuffled maxima.
Part 3 used caption shuffle 5 and got 0.0136 raw, about 0.001 **above** the original null mean of 0.0126. Here the three runs reuse a single new pairing. They show variation in estimating its reference mean.
Variation across caption shuffles is a separate question.

If you chose c, check whether you kept a raw score around 0.013. The comparison subtracts the mean after repeating the entire search.
</details>

<details>
<summary>Reveal - Q3: five-word captions</summary>

**Answer: c.** With null seed 0, the calibrated level was 0.0527. The **change** from the original was **−0.0106**, using unrounded scores.

**The mental model.** The twenty- and ten-word caps shortened 102 and 328 of 1,024 captions. The median length was seven. At five words, 662 captions lost words.
A plausible explanation for the drop is that these shorter prefixes omit useful detail. We'd need a different shortening strategy to test that explanation.

If you chose d, you extrapolated the small changes at ten and twenty words. If you chose e, check whether you entered the new level or reversed the subtraction.
</details>

<details>
<summary>Reveal - Q4: the last layer only</summary>

**Answer: C < B < A.** The last-layer scores with null seed 0 were 0.0412, 0.0555 and 0.0632. The two steps were **A ≈ 0.0143** and **B ≈ 0.0077**. The 1.4B search gave about 0.0633, so **C ≈ 0.0001**.
The differences between adjacent changes exceed 0.005.

**The mental model.** In Part 3 the last layers already did nearly as well as a search at 160M and 1B. That's a reason to expect a small C. Look at the flattening of the trained curve near the top to guess which step would gain more.

If you chose `A < B < C`, that's the order of the three **levels** by size. The question asks for the size of the steps and the effect of layer choice.
</details>

<details>
<summary>Reveal - Q5: an untrained 1.4B</summary>

**Answer: d.** With initialisation and null seeds both 0, the random 1.4B scored 0.0351 raw and 0.0225 calibrated ($p=0.001$). **84.1%** of the trained rise remained.

**The mental model.** The random 160M already scored about 0.019. Using the unrounded scores, the random models gain 0.0030 and the trained models gain 0.0190, both shown to four decimal places.
That leaves about $0.016/0.019$ of the trained rise. A single initialisation per size can't establish how much training caused.

If you chose e, carrying the 160M random baseline over unchanged gives exactly 100%. If you chose a or b, you expected random features alone to gain nearly as much from size as the trained models.
</details>

## Try it yourself - reproduce one result

Run the first Q1 shuffle and compare the fraction with the count. Change the seed to 101 or 102. Do all three estimates fall in the same interval for the count?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

rows = t.randperm(1024, generator=t.Generator().manual_seed(100))
fraction = per_item_mutual_knn(FEATURES["1.4b"][-1], FEATURES["dinov2"][-1][rows], k=50).mean()
print(f"Shared fraction {fraction:.4f}, shared neighbours per row {50 * fraction:.2f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The runs behind this quiz

The last cell reuses the saved features for the first two questions and the last-layer comparison. It reloads Pythia-1.4B for five-word captions and constructs the random model for Q5. You can skip it unless you want to check the numbers.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

from bisect import bisect_right


def interval_of(value: float, edges: list[float]) -> str:
    """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
    return "abcde"[bisect_right(edges, value)]


started = time.perf_counter()
q1_values = []
for seed in range(3):
    rows = t.randperm(1024, generator=t.Generator().manual_seed(100 + seed))
    q1_values.append(float(per_item_mutual_knn(FEATURES["1.4b"][-1], FEATURES["dinov2"][-1][rows], k=50).mean()))
q1_count = 50 * float(np.mean(q1_values))
print(f"Q1: k = 50 on shuffled pairs, three shuffles: {[round(v, 4) for v in q1_values]}; mean {np.mean(q1_values):.4f} (50/1023 = {50 / 1023:.4f}), mean count {q1_count:.3f}")

shuffle = t.randperm(1024, generator=t.Generator().manual_seed(7))
q2_runs = []  # the same caption shuffle for all three estimates of the null mean
for seed in range(3):
    observed, null = mnn_null(on_device("1.4b")[:, shuffle], vision, seed=seed)
    q2_runs.append(observed - float(null.mean()))
q2_value = float(np.mean(q2_runs))
print(f"Q2: caption shuffle 7, calibrated, null seeds 0, 1, 2: {[round(v, 4) for v in q2_runs]}; mean {q2_value:+.4f}")

model, tokenizer = utils.load_pythia("1.4b", device)
observed, null = mnn_null(extract_language_features(model, tokenizer, [" ".join(c.split()[:5]) for c in captions]).to(device), vision)
q3_value = observed - float(null.mean()) - CALIBRATED["1.4b"]
print(f"Q3: five-word captions: calibrated {observed - float(null.mean()):.4f}, change {q3_value:+.4f} ({sum(len(c.split()) > 5 for c in captions)} captions shortened)")
del model

last = {}
for name in ("70m", "410m", "1.4b"):
    observed, null = mnn_null(on_device(name)[-1:], vision[-1:])
    last[name] = observed - float(null.mean())
q4_values = {
    "A": last["410m"] - last["70m"],
    "B": last["1.4b"] - last["410m"],
    "C": abs(last["1.4b"] - CALIBRATED["1.4b"]),
}
print("Q4: calibrated last layers", {k: round(v, 4) for k, v in last.items()})
print("Q4: changes", {k: round(v, 4) for k, v in q4_values.items()})

model, tokenizer = utils.untrained_pythia("1.4b", seed=0, device=device)
observed, null = mnn_null(extract_language_features(model, tokenizer, captions).to(device), vision)
random_large = observed - float(null.mean())
trained_rise = CALIBRATED["1.4b"] - CALIBRATED["160m"]
random_rise = random_large - CALIBRATED["untrained_160m"]
q5_percent = 100 * (trained_rise - random_rise) / trained_rise
print(f"Q5: untrained Pythia-1.4B: raw {observed:.4f}, calibrated {random_large:.4f} (p = {calibrated_p(observed, null):.4f})")
print(f"Q5: trained rise {trained_rise:.4f}, random rise {random_rise:.4f}, retained {q5_percent:.1f}%")
del model
gc.collect()
print(f"key runs took {time.perf_counter() - started:.0f} s")

utils.plot_quiz_runs(
    q1={"expected": [50**2 / 1023], "shuffled": [50 * v for v in q1_values]},
    q2={f"seed {i}": [v] for i, v in enumerate(q2_runs)},
    q3={"original": [0.0], "20 words": [TRUNCATION["20 words"] - CALIBRATED["1.4b"]],
        "10 words": [TRUNCATION["10 words"] - CALIBRATED["1.4b"]], "5 words": [q3_value]},
    q4={label: [value] for label, value in q4_values.items()},
    q5={"trained": [trained_rise], "random": [random_rise], "adjusted": [trained_rise - random_rise]},
)

# Check the analytic expectation and each repeated estimate as well as the scored means.
EDGES = {"Q1": [0.1, 0.5, 1, 2], "Q2": [-0.005, 0.005, 0.02, 0.05], "Q3": [-0.04, -0.015, -0.005, 0.005], "Q5": [0, 25, 50, 90]}
assert all(interval_of(v, EDGES["Q1"]) == quiz.questions["Q1"].key for v in [50**2 / 1023, *(50 * x for x in q1_values)])
assert all(interval_of(v, EDGES["Q2"]) == quiz.questions["Q2"].key for v in q2_runs)
measured = {"Q1": q1_count, "Q2": q2_value, "Q3": q3_value, "Q5": q5_percent}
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,Consolas,monospace">Q1: k = 50 on shuffled pairs, three shuffles: [0.0503, 0.049, 0.0491]; mean 0.0495 (50/1023 = 0.0489), mean count 2.473
Q2: caption shuffle 7, calibrated, null seeds 0, 1, 2: [-0.0007, -0.0007, -0.0007]; mean -0.0007
Q3: five-word captions: calibrated 0.0527, change -0.0106 (662 captions shortened)
Q4: calibrated last layers {'70m': 0.0412, '410m': 0.0555, '1.4b': 0.0632}
Q4: changes {'A': 0.0143, 'B': 0.0077, 'C': 0.0001}
Q5: untrained Pythia-1.4B: raw 0.0351, calibrated 0.0225 (p = 0.0010)
Q5: trained rise 0.0190, random rise 0.0030, retained 84.1%
key runs took 93 s
The key matches the runs: {'Q1': 'e', 'Q2': 'b', 'Q3': 'c', 'Q4': 'C &lt; B &lt; A', 'Q5': 'd'}
Peak GPU memory of this whole run: 6.8 GiB
whole notebook: 434 s</pre>

</details>

<details><summary>Help - how should I read this figure?</summary>

Q1 compares expected and measured **counts**. Q2 shows the same shuffled pairing under three null seeds, with zero marked. Q3 subtracts the original caption score from each level.
Q4 plots the two size steps and absolute effect of choosing layers. In Q5 divide the adjusted rise by the trained rise to get the retained fraction.

</details>

## What this quiz tested

- Q1 distinguishes an overlap count from a fraction as both lists grow.
- Q2 separates variation in the caption pairing from variation in an estimated null mean.
- Q3 asks how much the result changes when a cap reaches the majority of captions.
- Q4 compares the effect of searching with the gains from scaling.
- Q5 measures how a trend changes when each model has its own random baseline.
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

- **Pythia 2.8B and 6.9B.** Would the trend change as we approach the larger models in Huh et al.? A 6.9B model alone needs about 14 GB in fp16, before activations and workspace.
- **Training checkpoints.** [Pythia](https://arxiv.org/abs/2304.01373) publishes 154 checkpoints per size. How would alignment change with training at fixed architecture?
- **A distilled ladder.** If students of several sizes learn from a common teacher, how could you separate the effects of scale and imitation?
- **Vision–vision (C2).** [Huh et al., Fig. 2](https://arxiv.org/abs/2405.07987) compare vision models. Try DINOv2-S, -B and -L against a CLIP image tower.
- **Rosetta on real features.** [19.1]'s Bonus asked whether two representations can be paired without paired examples. Try it on Pythia-1.4B and DINOv2 with the pairs hidden.
- **Training objective (C8).** [Balestriero and LeCun](https://arxiv.org/abs/2610.39302) report that a 109M text JEPA aligns with image models better than the larger language models they tested.
  How would you match data and model capacity to test the role of the objective?

Behaviour transfer between real models (does an edit in one model's space carry over to another's?) stays in [11.2] Part 3.

## What this lesson doesn't show

- **One image model, one dataset.** The Pythia comparison uses DINOv2-B on 1,024 WIT pairs. CLIP serves as a separate positive control. A different vision model or dataset could move the curve.
- **Five sizes from one family.** Five models over a 20× parameter range can't establish convergence to a single limit.
- **Selection and pooling.** We chose the best layers on the rows we reported. To test transfer, choose layers on these pairs, freeze them, then evaluate on fresh pairs.
  Keep mean pooling fixed or register a second comparison with another pooling rule.
- **Cause.** The standard Pythia models share a training corpus and order. Size, compute and language quality vary together here, so improvements in prediction needn't cause the change in alignment.

## Further reading

- Huh et al., [*The Platonic Representation Hypothesis*](https://arxiv.org/abs/2405.07987) (2024), §2.4, Fig. 3 and App. C.2.
- Gröger et al., [*Revisiting the Platonic Representation Hypothesis: An Aristotelian View*](https://arxiv.org/abs/2602.14486) (2026), §6.3.
- Biderman et al., [*Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling*](https://arxiv.org/abs/2304.01373) (2023).
'''
