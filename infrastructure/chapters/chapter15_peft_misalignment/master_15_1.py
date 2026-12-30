# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "One read-write pair", "icon": "1-circle-fill", "subtitle": "(20%)"},
    {"title": "Into the whole model", "icon": "2-circle-fill", "subtitle": "(15%)"},
    {"title": "DoRA: length or direction?", "icon": "3-circle-fill", "subtitle": "(15%)"},
    {"title": "Take a full fine-tune apart", "icon": "4-circle-fill", "subtitle": "(25%)"},
    {"title": "What does the adapter read?", "icon": "5-circle-fill", "subtitle": "(15%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(10%)"},
    {"title": "Bonus", "icon": "star", "subtitle": ""},
]
```
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [15.1] LoRA and DoRA from Scratch
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<img src="https://raw.githubusercontent.com/info-arena/ARENA_img/main/misc/headers/header-03.png" width="350">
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
Here are two reviews:

> Having **now** read about the album, I can say it was **not** superb.
>
> Having **not** read about the album, I can say it was **now** superb.

They contain exactly the same words. One is negative and the other positive, and only the order tells you which. We're going to teach this to GPT-Neo-125M, a small language model.

The usual way is to fine-tune: show it examples and let all of its 125 million weights move. **LoRA** makes a bold bet against that. It freezes the model and gives a weight matrix a few extra *read-write pairs*, where one vector reads the layer's input and another writes to its output.
Most fine-tuning of large models is done this way today. So how much of a matrix does a new skill need, and could you look at the change and see the skill? Here are three things that could be true:

- **The skill is spread out.** Left to itself, fine-tuning changes hundreds of directions in every matrix, and a thin adapter is a compromise we accept because it's cheap.
- **Everything is thin.** The pretrained matrices need only a few directions themselves, so of course a change to them doesn't need more.
- **Only the change is thin.** The matrices need nearly all of their directions, but a new skill needs a handful. Then you could look at those few and read off what they do.

You'll find out by training both ways and taking the results apart.

In this section you will:

- write LoRA from scratch, and train a single pair of vectors in a single matrix;
- put adapters into the whole model, merge them away again, and compare sizes from two vectors to full fine-tuning;
- build DoRA, and use it to train only the lengths or only the directions of a matrix's rows;
- take a full fine-tune apart into read-write pairs and measure how many of them it needs, next to the pretrained weights and two controls;
- look at what a trained adapter reacts to, test an explanation of it by switching it off word by word, and compare it with something much simpler.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [1.1] Transformers from Scratch and [0.3] Optimization & Hyperparameters. We take matrices apart with the singular value decomposition; if that's new to you, [Part 2 of 0.7](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) builds it.

If you've done [2.4.1 RLHF](../../../chapter2_rl/exercises/part4_rlhf/2.4.1_RLHF_exercises.ipynb), you've met a `LoRALinear` before, with the matrices the other way around: 2.4.1 writes `x A B` with `A` of shape `(in, r)`. We write $W + \frac{\alpha}{r}BA$ with `A` of shape `(r, in)`, because `nn.Linear` stores its weight as `(out, in)`.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ One read-write pair

You'll meet the reviews and work out which shortcuts could solve them. Then you'll write LoRA and a training loop, train two vectors, and compare them with a rule that never runs the model.

> ##### Learning Objectives
>
> - Work out which shortcuts are ruled out by pairs of reviews with the same words, and which aren't
> - Implement LoRA as a set of read-write pairs that starts out doing nothing
> - Implement the training loop, and compare the result with a control that has nothing to learn

### 2️⃣ Into the whole model

You'll put adapters wherever you like, merge them back into plain weights, and compare four sizes of fine-tuning.

> ##### Learning Objectives
>
> - Implement adapter injection, a parameter count and merging
> - Compare adapters of different sizes with full fine-tuning, over several seeds
> - Understand what LoRA saves, and what it doesn't

### 3️⃣ DoRA: length or direction?

Every row of a weight matrix has a length and a direction. You'll build DoRA, which trains them separately, and find out what each half can do alone, and at which learning rate.

> ##### Learning Objectives
>
> - Understand what changing a row's length does to a layer, and what changing its direction does
> - Implement DoRA's recomposition and a DoRA layer
> - Compare the two halves with DoRA and LoRA on the same matrix

### 4️⃣ Take a full fine-tune apart

LoRA is thin because we force it to be. You'll take a fine-tune that was free to change everything, split its change into read-write pairs, and put back only some of them.

> ##### Learning Objectives
>
> - Understand the singular value decomposition as a list of read-write pairs, sorted by size
> - Implement a truncation experiment with its controls, and read the figure it gives
> - Compare how many directions a change needs with how many the pretrained weights need
> - Measure whether a change adds new directions to a matrix or moves the old ones

### 5️⃣ What does the adapter read?

One adapter, one reading direction. You'll colour every token by how strongly the adapter reads it, and then test what you think you see.

> ##### Learning Objectives
>
> - Implement a measurement of what an adapter reads at every token
> - Work out an experiment for which two explanations predict different results
> - Implement an intervention that silences an adapter at chosen tokens
> - Compare the adapter with something much simpler
> - Tell what an experiment shows apart from what it leaves open

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you. You predict each result before you see it.

> ##### Learning Objectives
>
> - Predict what a change of place, strength or training does
> - Name the result your prediction rests on, and notice where it breaks

### ☆ Bonus

What this lesson doesn't show, two more ways to compare fine-tunes, and things to try.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

You need a GPU with 8 GB of memory; the lesson uses up to 6.2 GB. Our two full runs took 33 and 58 minutes on a laptop RTX 5090 that was busy with other jobs as well. Most of that is training, so read on while a cell runs. The first run downloads GPT-Neo-125M, about 0.5 GB. The exercises' own tests run on the CPU in seconds, without a download.
'''


# ! CELL TYPE: code
# ! FILTERS: [python]
# ! TAGS: []

MAIN = __name__ == "__main__"


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import copy
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn as nn
import torch.nn.functional as F
from IPython import get_ipython
from tqdm.auto import tqdm

if MAIN:
    if get_ipython() is not None:
        get_ipython().run_line_magic("matplotlib", "inline")

# FILTERS: ~python
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "chapter15_peft_misalignment").exists())
# END FILTERS
# FILTERS: python
root_dir = Path(__file__).resolve().parents[3]
# END FILTERS
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
from chapter15_peft_misalignment.exercises.part1_lora_dora import tests, utils

device = t.device("cuda" if t.cuda.is_available() else "cpu")
if MAIN:
    plt.style.use("seaborn-v0_8-whitegrid")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ One read-write pair
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Two reviews, the same words

Every review here comes with a twin. Both hold exactly the same words, and two of them have changed places: a negator ("not" or "never") and a harmless word ("now" or "truly"). Whichever of the two stands before the adjective decides the label.

To ask the model, we end the prompt with "Sentiment:" and compare two of its next-token logits, " positive" and " negative". The difference is the **margin**: above zero means the model says positive. Nothing is trained yet.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

splits = utils.make_splits()
tokenizer = utils.load_tokenizer()
data = {name: utils.encode(rows, tokenizer, device) for name, rows in splits.items()}
base_model = utils.load_base_model(device)

before = utils.margins(base_model, data["new"])
for i in (0, 1, 8, 9, 200, 201):
    review = splits["new"][i]["text"].removeprefix("Review: ").removesuffix("\nSentiment:")
    print(f"{['negative', 'positive'][splits['new'][i]['y']]:8s}  margin {before[i]:+5.2f}  {review}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">positive  margin +0.48  Having now read about the album, I can say it was not lousy.
negative  margin -0.14  Having not read about the album, I can say it was now lousy.
negative  margin +0.21  Having now read about the album, I can say it was not superb.
positive  margin +1.63  Having not read about the album, I can say it was now superb.
negative  margin -0.05  The critics had now discussed this album; to me it seemed not superb.
positive  margin +0.58  The critics had not discussed this album; to me it seemed now superb.</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question - look at the margins of each pair of twins. What does the model seem to go by?**

<details><summary>Answer</summary>

Mostly by the adjective, but not only. In every pair printed here, the negation moves the margin the right way: "not superb" gets a lower margin than "now superb", and "not lousy" a higher one than "now lousy". It just doesn't move it far enough. The first "not superb" still ends up above zero, so the model calls it positive.

</details>

We'll count a pair as right only if the model gets **both** twins right. That's a strict score, and there's a reason for it.

**Question - what share of pairs would each of these get right: "go by the adjective", "always say the opposite of the adjective", "is there a *not* or *never* in the review?", and flipping a coin for every review?**

<details><summary>Answer</summary>

The first three get **none**. Twins share all their words, so any rule that looks only at *which* words are there gives both the same answer, and their labels differ. Coin flips get a quarter of the pairs: a half times a half. A perfect reader gets all of them.
(Someone who knows that twins have opposite labels, and guesses which is which, would get half. The model sees one review at a time, so it can't do that.)

So a high score can't come from a rule that only asks *which* words are there. (On a data set where only the negated reviews have an extra word before the adjective, "an extra word is there, so flip" would be perfect, and we couldn't tell it from reading "not".)

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def pairs_right(margins: t.Tensor, y: t.Tensor) -> float:
    """Share of pairs (rows 2i and 2i + 1) with the right sign on both twins."""
    right = (margins > 0) == y.bool()
    return right.view(-1, 2).all(dim=1).float().mean().item()


def same_answer(margins: t.Tensor) -> float:
    """Share of pairs whose twins get the same answer. One of the two is then wrong, so the pair is too."""
    positive = (margins > 0).view(-1, 2)
    return (positive[:, 0] == positive[:, 1]).float().mean().item()


def score(model: nn.Module, split: str = "new") -> float:
    """Share of pairs right on one split of the reviews."""
    return pairs_right(utils.margins(model, data[split]), data[split]["y"])


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

frozen = {split: score(base_model, split) for split in ("train", "new", "new words")}
print({split: len(rows) // 2 for split, rows in splits.items()}, "pairs")
print("before any training:", {split: round(value, 3) for split, value in frozen.items()})
twins, y = before.view(-1, 2), data["new"]["y"].view(-1, 2)
print(f"the positive twin has the larger margin in {(twins[y == 1] > twins[y == 0]).sum()} of the {len(twins)} new pairs")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">{'train': 1728, 'new': 384, 'new words': 480, 'kept aside': 240} pairs
before any training: {'train': 0.613, 'new': 0.568, 'new words': 0.415}
the positive twin has the larger margin in 384 of the 384 new pairs</pre>

</details>

We train on the first split only. The **new** reviews use other sentences, other things and other adjectives, and **new words** also swaps the negators for five that training never shows ("hardly", "by no means", …). The fourth split stays untouched until the end of the lesson. The frozen model isn't clueless.
In every one of the 384 new pairs it gives the positive twin the larger margin, and still it gets both twins right in only 57% of them, because the difference is often too small to beat the adjective. What we want to know is how little we have to add to make it reliable.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A change you can write on a napkin

A layer computes $Wx$ with a matrix $W$ of 768 × 768 = 589,824 numbers. The smallest interesting change to it is a single **read-write pair**: a vector $a$ that *reads* the input, and a vector $b$ that gets *written* to the output.

$$x \;\mapsto\; Wx + b\,(a\cdot x)$$

The dot product $a\cdot x$ is one number: how much of the direction $a$ there is in this token's vector. The layer then adds that much of $b$. As a matrix, the change is $\Delta W = b\,a^\top$, which has **rank 1**: whatever comes in, the only thing it can add is more or less of $b$. It costs 2 × 768 = 1,536 numbers.

A **LoRA** adapter of rank $r$ is $r$ such pairs side by side. The reading vectors are the rows of $A$, the writing vectors the columns of $B$:

$$\Delta W = \frac{\alpha}{r}\, B A,\qquad B\in\mathbb R^{\text{out}\times r},\quad A\in\mathbb R^{r\times \text{in}}$$

The factor $\alpha/r$ only sets the scale. We'll use $\alpha = 2r$ throughout, so it's always 2.

One trap to keep in mind: low rank limits how many *directions* a change has, not how *big* it is. A single pair can be huge.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `lora_delta` and `LoRALinear`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

`lora_delta(lora_a, lora_b, alpha)` returns the matrix $\frac{\alpha}{r}BA$. Read the rank off `lora_a`, and raise a `ValueError` if either input isn't a matrix.

`LoRALinear(base, r, alpha)` wraps a frozen `nn.Linear`:

- `lora_A` is a parameter of shape `(r, in_features)`, drawn from a Gaussian with standard deviation `1 / sqrt(in_features)`. `lora_B` has shape `(out_features, r)` and starts at **zero**. Put both on the base weight's device, with its dtype.
- Keep the wrapped layer as `self.base` and the scale as `self.alpha`: later cells use both. No parameter of the base layer trains.
- `forward(x)` returns the base layer's output plus the adapter's, *without ever building the big matrix*: two thin products are all it takes.
- `merged_weight()` returns the one matrix that would do the same job, as a new tensor.

Before you write it: why does `B` start at zero but not `A`? The test checks your answer.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def lora_delta(lora_a: t.Tensor, lora_b: t.Tensor, alpha: float) -> t.Tensor:
#     """The LoRA update (alpha / r) * B @ A, with A of shape (r, in) and B of shape (out, r)."""
#     raise NotImplementedError()


# class LoRALinear(nn.Module):
#     """A frozen nn.Linear plus a trainable low-rank update (alpha / r) * B @ A."""

#     def __init__(self, base: nn.Linear, r: int, alpha: float):
#         super().__init__()
#         raise NotImplementedError()

#     def forward(self, x: t.Tensor) -> t.Tensor:
#         raise NotImplementedError()

#     def merged_weight(self) -> t.Tensor:
#         """The weight this layer computes with: W + (alpha / r) B A."""
#         raise NotImplementedError()
# END EXERCISE
# SOLUTION
def lora_delta(lora_a: t.Tensor, lora_b: t.Tensor, alpha: float) -> t.Tensor:
    """The LoRA update (alpha / r) * B @ A, with A of shape (r, in) and B of shape (out, r)."""
    if lora_a.ndim != 2 or lora_b.ndim != 2:
        raise ValueError("lora_a and lora_b must both be matrices.")
    rank = lora_a.shape[0]
    return (alpha / rank) * (lora_b @ lora_a)


class LoRALinear(nn.Module):
    """A frozen nn.Linear plus a trainable low-rank update (alpha / r) * B @ A."""

    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base, self.r, self.alpha = base, r, alpha
        base.requires_grad_(False)
        like = {"device": base.weight.device, "dtype": base.weight.dtype}
        self.lora_A = nn.Parameter(t.randn(r, base.in_features, **like) / base.in_features**0.5)
        self.lora_B = nn.Parameter(t.zeros(base.out_features, r, **like))

    def forward(self, x: t.Tensor) -> t.Tensor:
        return self.base(x) + (self.alpha / self.r) * (x @ self.lora_A.T) @ self.lora_B.T

    def merged_weight(self) -> t.Tensor:
        """The weight this layer computes with: W + (alpha / r) B A."""
        return self.base.weight + lora_delta(self.lora_A, self.lora_B, self.alpha)
# END SOLUTION
# HIDE
if MAIN:
    tests.test_lora_delta(lora_delta)
    tests.test_lora_linear(LoRALinear)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint - the shapes</summary>

`x` has shape `(batch, seq, in)`. First you want one number per pair and token, `(batch, seq, r)`; then you want to go from there to `(batch, seq, out)`. Which of the two matrices has to be transposed for each step?

</details>

<details><summary>Help - why does only one of them start at zero?</summary>

With $B = 0$ the adapter adds nothing, so training starts from exactly the model you were given. The gradient of $B$ is proportional to $Ax$, and the gradient of $A$ is proportional to $B$. If both were zero, both gradients would be zero, for ever. With a random $A$, the first step moves $B$, and from then on both learn.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `train_adapter`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

`train_adapter(model, data, steps, lr, batch_size, seed)` trains whatever in `model` has `requires_grad`, and returns the list of losses, one number per step. The task is an ordinary next-token prediction: after "Sentiment:", the right token is in `data["labels"]`.

- Make one generator, `t.Generator().manual_seed(seed)`, and draw every batch with `t.randint(n, (batch_size,), generator=g)`.
- Call the model with `input_ids`, `attention_mask` and `position_ids`. The prompts are padded on the left, so the last position is the answer position in every row.
- The loss is the cross-entropy over the whole vocabulary at that position. Use `AdamW` with `weight_decay=0.0`.

The model has no dropout, so it doesn't matter whether it's in train or eval mode.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def train_adapter(model: nn.Module, data: dict, steps: int, lr: float, batch_size: int = 32, seed: int = 0) -> list[float]:
    """Fine-tune the trainable parameters of `model` on `data`; return the loss of every step."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    g = t.Generator().manual_seed(seed)
    optimizer = t.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    losses = []
    for _ in range(steps):
        rows = t.randint(len(data["labels"]), (batch_size,), generator=g).to(data["labels"].device)
        logits = model(
            input_ids=data["input_ids"][rows], attention_mask=data["attention_mask"][rows], position_ids=data["position_ids"][rows]
        ).logits[:, -1]
        loss = F.cross_entropy(logits, data["labels"][rows])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_train_adapter(train_adapter, LoRALinear)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

If the losses match for one step and then drift away from the reference, which line of a training loop is easy to forget between two steps?

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Two vectors against 125 million weights

Now put a single pair into a single matrix, the value projection `v_proj` of the first block, and train it for 300 steps. (Why block 0? We tried several blocks on held-back training sentences, and it did well there.) Everything else in the model stays as it was.

As a control, we train the same adapter on the same prompts with the right answers **dealt out at random**. It takes as many steps on as much text, but there's nothing about negation left to learn.

Everything random gets a seed. Two runs with the same `seed` start from the same random $A$ and draw the same batches, on purpose: then they differ only in what we want to compare. Shuffled labels and the random controls later on have seeds of their own.

**Make a prediction first:** before training, the model gets the share of new pairs that you printed above. Where will 1,536 trained numbers take it? And where will the control end up, compared with the untrained model?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

STEPS, SEEDS = 300, (0, 1, 2)


def train_one_pair(seed: int, shuffled: bool = False) -> nn.Module:
    """A fresh GPT-Neo with one trained read-write pair in block 0's v_proj."""
    model = utils.light_copy(base_model)  # shares the frozen weights, so six of these cost no extra memory
    t.manual_seed(seed)  # for the random start of A
    attention = model.transformer.h[0].attn.attention
    attention.v_proj = LoRALinear(attention.v_proj, r=1, alpha=2)
    train_adapter(model, utils.shuffled_labels(data["train"], seed) if shuffled else data["train"], STEPS, lr=3e-3, seed=seed)
    return model


def push(model: nn.Module, split: str = "new") -> float:
    """Median over pairs: the positive twin's margin minus the negative twin's."""
    margins, y = utils.margins(model, data[split]).view(-1, 2), data[split]["y"].view(-1, 2)
    return margins[y == 1].sub(margins[y == 0]).median().item()


one_pair = {seed: train_one_pair(seed) for seed in tqdm(SEEDS, desc="one pair")}
control = {seed: train_one_pair(seed, shuffled=True) for seed in tqdm(SEEDS, desc="shuffled labels")}
print(f"{sum(p.numel() for p in one_pair[0].parameters() if p.requires_grad):,} of {sum(p.numel() for p in base_model.parameters()):,} numbers trained")
for split in ("new", "new words"):
    print(f"{split:9s}  before {frozen[split]:.3f}   one pair", [round(score(m, split), 3) for m in one_pair.values()], "  shuffled labels", [round(score(m, split), 3) for m in control.values()])
print(f"positive twin minus negative twin, median margin:  before {push(base_model):.1f}   one pair", [round(push(m), 1) for m in one_pair.values()], "  shuffled labels", [round(push(m), 1) for m in control.values()])
same = {name: [round(same_answer(utils.margins(m, data["new"])), 3) for m in models.values()] for name, models in (("one pair", one_pair), ("shuffled", control))}
print(f"both twins get the same answer:  before {same_answer(before):.3f}   one pair", same["one pair"], "  shuffled labels", same["shuffled"])
first_scores = {"one read-write pair": [score(m) for m in one_pair.values()], "the same, shuffled labels": [score(m) for m in control.values()]}
utils.plot_scores(first_scores, frozen["new"], "Two trained vectors, on new reviews", controls=("the same, shuffled labels",))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/one_pair.png" width="800">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">1,536 of 125,198,592 numbers trained
new        before 0.568   one pair [0.992, 0.875, 0.938]   shuffled labels [0.161, 0.174, 0.031]
new words  before 0.415   one pair [0.665, 0.713, 0.629]   shuffled labels [0.131, 0.108, 0.017]
positive twin minus negative twin, median margin:  before 0.7   one pair [10.8, 9.6, 11.3]   shuffled labels [0.1, 0.1, 0.0]
both twins get the same answer:  before 0.432   one pair [0.008, 0.125, 0.062]   shuffled labels [0.812, 0.823, 0.969]</pre>

</details>

**Question - what did the two vectors achieve, and what does the control rule out?**

<details><summary>Answer</summary>

With 1,536 numbers, about one in 80,000 of the model's, the share of new pairs goes from 0.57 to between 0.88 and 0.99, depending on the seed.

The control read the same prompts for just as many steps, and it ends *below* the untrained model. So practice with these texts isn't what helped. The right answers did.

How can training make it *worse* than no training, and worse than coin flips? Look at the last two lines. The answers were random, so telling the twins apart never paid off, and the control nearly stopped doing it: their margins are now 0.1 apart or less. So in four pairs out of five or more both twins get the same answer, and such a pair can't be right.

The medians say what kind of change this is. The frozen model already pushed the twins apart in the right direction, by 0.7. After training they're about fifteen times as far apart. So the adapter didn't have to build a sense of negation from nothing: it mostly makes something stronger that was already there.
It also has a limit. With negators it never saw in training, it gets 0.63 to 0.71 of the pairs.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A rule that never runs the model

Is that score hard to reach? Here's a rule that looks at just two words of a review. It never runs GPT-Neo, and uses only its embedding table, the list of vectors with which words enter the model:

1. Take the adjective, and find the training adjective whose embedding has the highest cosine similarity with it.
2. Answer with that neighbour's label, and flip the answer if the word before the adjective is "not" or "never", the two negators from training.

**Make a prediction first:** the adjectives in the new reviews never appear in training. What share of the *new* pairs will this rule get, and what share of the pairs with *new words*?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

@t.no_grad()
def nearest_known(adjective: str) -> str:
    """The training adjective whose embedding points most nearly the same way."""
    embedding = lambda word: base_model.transformer.wte.weight[tokenizer.encode(" " + word)].mean(dim=0)
    return max(known, key=lambda word: F.cosine_similarity(embedding(adjective), embedding(word), dim=0).item())


def lookup_rule(rows: list[dict]) -> float:
    """Share of pairs that the rule gets right."""
    answers = []
    for row in rows:
        start, end = row["adjective"]
        flip = row["text"][:start].split()[-1] in utils.NEGATORS
        answers.append(1.0 if known[neighbour[row["text"][start:end]]] != flip else -1.0)
    return pairs_right(t.tensor(answers), t.tensor([row["y"] for row in rows]))


known = {word: good for pair in utils.ADJECTIVES for good, word in enumerate(pair)}  # 16 adjectives and their labels
neighbour = {word: nearest_known(word) for pair in utils.ADJECTIVES + utils.NEW_ADJECTIVES + utils.KEPT_ADJECTIVES for word in pair}
print("nearest training adjective:", {word: neighbour[word] for pair in utils.NEW_ADJECTIVES for word in pair})
print(f"{'':12s}{'lookup rule':>12s}{'untrained':>12s}   one pair")
for split in ("new", "new words"):
    print(f"{split:12s}{lookup_rule(splits[split]):12.3f}{frozen[split]:12.3f}  ", [round(score(m, split), 3) for m in one_pair.values()])


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">nearest training adjective: {'lousy': 'horrible', 'superb': 'delightful', 'tedious': 'unpleasant', 'outstanding': 'impressive', 'bad': 'terrible', 'good': 'excellent', 'dull': 'boring', 'charming': 'delightful'}
             lookup rule   untrained   one pair
new                1.000       0.568   [0.992, 0.875, 0.938]
new words          0.000       0.415   [0.665, 0.713, 0.629]</pre>

</details>

**Question - what does this change about the result above? Which of the two rows tells you more about the adapter?**

<details><summary>Answer</summary>

The rule gets *every* new pair, more than the adapter does in any seed. So a score near 1 on the new reviews doesn't show that a model has learned what negation means. With negators it has seen, the task is almost a lookup: which known adjective is this one like, and is there a known negator before it?
We don't know whether the adapter works like that. We only know that this score can't tell.

On the new words the rule gets none, and it couldn't have been otherwise: "hardly" isn't on its list, so it never flips, and both twins get the same answer. The adapter gets 0.63 to 0.71 there, and the untrained model 0.42. So the second row tells you more: something carries over that a list of two negators can't give.
Keep an eye on it. From here on we'll print it whenever we can.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question - and with a longer list?** Beating a rule that has to get zero isn't much. So make the rule as good as it can be. It still sees only the adjective and the *one* word right before it, but now it knows every adjective and every negator there is. These are the word pairs in "new words", and each is used equally often:

| before the adjective of one twin | before the adjective of the other |
| --- | --- |
| hardly | certainly |
| scarcely | definitely |
| no longer | once more |
| by no means | by all means |
| in no way | in every way |

What's the best share of these pairs that such a rule can get? Work it out before you run the next cell.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def two_words(row: dict) -> tuple[str, str]:
    """All that the rule sees of a review: the word right before the adjective, and the adjective."""
    start, end = row["adjective"]
    return row["text"][:start].split()[-1], row["text"][start:end]


for split in ("new", "new words"):
    seen = [two_words(row) for row in splits[split]]
    alike = sum(first == second for first, second in zip(seen[::2], seen[1::2]))
    print(f"{split:10s} the two words are the same for both twins in {alike} of {len(seen) // 2} pairs, so the rule gets at most {1 - 2 * alike / len(seen):.2f}")
print("one pair, new words:", [round(score(m, "new words"), 3) for m in one_pair.values()])


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">new        the two words are the same for both twins in 0 of 384 pairs, so the rule gets at most 1.00
new words  the two words are the same for both twins in 192 of 480 pairs, so the rule gets at most 0.60
one pair, new words: [0.665, 0.713, 0.629]</pre>

</details>

<details><summary>Answer</summary>

**0.6.** Look at the last two rows of the table. The word right before the adjective is "means" for both twins, or "way" for both. So the rule sees the same two words twice, gives the same answer twice, and one of the twins must be wrong. In the other three rows it can get everything, and that's 60%. No list, however long, gets it any further.

All three adapters are above that, with 0.63, 0.67 and 0.71. **So the model with one read-write pair uses more of the review than these two words.** That's a stronger result than beating a zero that had to be zero.

It doesn't show that the model has learned what negation means. A rule that sees one more word to the left could get every pair again, because "no means" and "all means" do differ.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

Write your own twins. Keep the words the same and change only their order, and compare the frozen model with the one that got a single pair.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def ask(*reviews: str) -> None:
    """Print the margins of the frozen model and of the trained one for your own reviews."""
    batch = tokenizer([f"Review: {review}\nSentiment:" for review in reviews], return_tensors="pt", padding=True)
    own = {"input_ids": batch.input_ids.to(device), "attention_mask": batch.attention_mask.to(device), "y": reviews, "answer_ids": data["new"]["answer_ids"]}
    own["position_ids"] = (own["attention_mask"].cumsum(-1) - 1).clamp(min=0)
    for review, old, new in zip(reviews, utils.margins(base_model, own), utils.margins(one_pair[0], own)):
        print(f"frozen {old:+5.1f}   with one pair {new:+5.1f}   {review}")


ask(
    "I was not sure about the soup, but it was great.",
    "I was sure about the soup, but it was not great.",
    "Nobody told me how good this place is.",
    "It is good that nobody told me about this place.",
)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">frozen  +0.8   with one pair  +6.7   I was not sure about the soup, but it was great.
frozen  -0.7   with one pair  -6.9   I was sure about the soup, but it was not great.
frozen  +0.6   with one pair  +4.7   Nobody told me how good this place is.
frozen  +0.3   with one pair  +5.1   It is good that nobody told me about this place.</pre>

Look at the first two, which have the same words. The frozen model gets both right already, and with one pair the margins are several times larger. That's the amplification from above, on sentences that look nothing like the training reviews. It works both ways, though: can you find a sentence on which the trained model is very sure, and wrong?

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

- Twins with the same words and opposite labels rule out every shortcut that only asks which words are there. They don't rule out all shortcuts: a lookup of two words gets every new pair. With new negators no rule that sees only those two words can pass 0.6, and the adapter does.
- A read-write pair adds $b\,(a\cdot x)$ to a layer's output. LoRA of rank $r$ is $r$ pairs, starts as an exact no-op because $B = 0$, and can be merged into one ordinary matrix.
- One pair in one matrix takes the model from 0.57 to between 0.88 and 0.99 of the new pairs. The same training with shuffled answers ends below the untrained model.
- The frozen model already leaned the right way on every new pair. The adapter mostly makes that lean stronger, and it does so less reliably for negators it has never seen.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Into the whole model
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## From one matrix to all of them

One pair in one matrix may be a lucky choice. In practice, people put adapters into every block, and give them more than one pair. Then the question becomes how the result depends on how much we train. For that we need a function that puts adapters wherever we ask.

A block of GPT-Neo has six matrices: `q_proj`, `k_proj`, `v_proj` and `out_proj` in attention, and `c_fc` and `c_proj` in the MLP. With twelve blocks that makes 72.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `apply_lora` and `count_trainable`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

`apply_lora(model, targets, r, alpha, layers, adapter)` changes `model` in place and returns it:

- Nothing of the original model may train any more.
- In every block whose index is in `layers` (all blocks if it's `None`), each `nn.Linear` whose own name is in `targets` gets replaced by `adapter(layer, r, alpha)`. The blocks are in `model.transformer.h`.

`count_trainable(model)` returns how many numbers will train.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def apply_lora(
    model: nn.Module, targets: tuple[str, ...], r: int, alpha: float, layers: tuple[int, ...] | None = None, adapter: type = LoRALinear
) -> nn.Module:
    """Freeze `model`, then wrap the nn.Linear layers named in `targets`, in the blocks `layers`, with `adapter`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    model.requires_grad_(False)
    for index, block in enumerate(model.transformer.h):
        if layers is not None and index not in layers:
            continue
        for module in list(block.modules()):
            for name, child in list(module.named_children()):
                if name in targets and isinstance(child, nn.Linear):
                    setattr(module, name, adapter(child, r, alpha))
    return model
    # END SOLUTION


def count_trainable(model: nn.Module) -> int:
    """The number of parameters that receive gradients."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_apply_lora_and_count(apply_lora, count_trainable, LoRALinear)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint - finding the layers</summary>

`module.named_children()` gives you a module's direct children with their own short names, and `setattr(module, name, new)` swaps one. You're changing the tree while you walk through it, so what should you do with the iterator first?

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Merging: the adapter disappears

While it trains, an adapter costs an extra read and write in every forward pass. Afterwards it doesn't have to: $Wx + \frac{\alpha}{r}BAx = (W + \frac{\alpha}{r}BA)\,x$, so the change can be added to the matrix once and for all. You get a plain model back, with no trace of LoRA and no extra cost.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `merge_all`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Replace every adapter layer in `model` by a new, plain, frozen `nn.Linear` that computes the same thing, and return the model. Don't write into the frozen weight itself: from here on, several models share it. Attention matrices here have no bias, but the MLP's do.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def merge_all(model: nn.Module) -> nn.Module:
    """Replace every adapter layer by a plain nn.Linear holding its merged weight."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                base = child.base
                merged = nn.Linear(base.in_features, base.out_features, bias=base.bias is not None, device=base.weight.device, dtype=base.weight.dtype)
                merged.weight.copy_(child.merged_weight())
                if base.bias is not None:
                    merged.bias.copy_(base.bias)
                setattr(module, name, merged.requires_grad_(False))
    return model
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_merge_all(apply_lora, merge_all, LoRALinear)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Your `LoRALinear` already knows its merged weight. What else does an `nn.Linear` need, besides its weight, to behave like the one it replaces?

</details>

Try it on the adapter you trained in 1️⃣:
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

merged = merge_all(utils.light_copy(one_pair[0]))
for name, model in (("with its adapter", one_pair[0]), ("merged", merged)):
    print(f"{name:17s} adapters {sum(isinstance(m, LoRALinear) for m in model.modules())}   block 0's v_proj is a {type(model.transformer.h[0].attn.attention.v_proj).__name__:10s}  new pairs right {score(model):.3f}")
print(f"largest difference between their margins: {(utils.margins(one_pair[0], data['new']) - utils.margins(merged, data['new'])).abs().max():.5f}")
del merged


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">with its adapter  adapters 1   block 0's v_proj is a LoRALinear  new pairs right 0.992
merged            adapters 0   block 0's v_proj is a Linear      new pairs right 0.992
largest difference between their margins: 0.00018</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## How much do you have to train?

Four sizes, from two vectors to the whole model, three seeds each. `finetune` below trains a fresh copy every time. Full fine-tuning gets a smaller learning rate, because every weight moves at once.

| run | what trains |
| --- | --- |
| one pair | rank 1 in block 0's `v_proj` |
| a pair in every matrix | rank 1 in all 72 matrices |
| LoRA as it's often used | rank 16 in `q_proj` and `v_proj` of every block |
| full fine-tuning | everything, embeddings and norms included |

The control is LoRA at rank 16 again, with shuffled labels: the largest adapter, and nothing to learn.

**Make a prediction first:** the runs train between 1,536 and 125 million numbers. Sketch the score against the size. Does it climb steadily, does it level off, or does the biggest run win by a clear margin?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def finetune(r: int | None = None, targets=("v_proj",), layers=None, adapter=LoRALinear, seed: int = 0, shuffled: bool = False, freeze: tuple[str, ...] = (), lr: float = 3e-3) -> nn.Module:
    """Fine-tune a fresh GPT-Neo: with adapters of rank `r`, or all of its weights if `r` is None. `freeze` names adapter parameters to hold fixed."""
    model = copy.deepcopy(base_model) if r is None else utils.light_copy(base_model)  # adapters can share the frozen weights
    t.manual_seed(seed)
    if r is None:
        model.requires_grad_(True)
    else:
        apply_lora(model, targets, r, 2 * r, layers, adapter)
    for name, p in model.named_parameters():
        if name.endswith(freeze) and freeze:
            p.requires_grad_(False)
    train = utils.shuffled_labels(data["train"], seed) if shuffled else data["train"]
    model.losses = train_adapter(model, train, STEPS, lr=1e-4 if r is None else lr, seed=seed)
    model.zero_grad()  # frees the last gradients
    return model.requires_grad_(False) if r is None else model


SIZES = {
    "one pair, block 0": dict(r=1, layers=(0,)),
    "a pair in every matrix": dict(r=1, targets=utils.MATRICES),
    "rank 16 in every q and v": dict(r=16, targets=("q_proj", "v_proj")),
    "full fine-tuning": dict(),
    "rank 16, shuffled labels": dict(r=16, targets=("q_proj", "v_proj"), shuffled=True),
}
size_scores, new_word_scores, tuned_models = {}, {}, {}
for name, settings in SIZES.items():
    size_scores[name], new_word_scores[name], tuned_models[name] = [], [], {}
    for seed in tqdm(SEEDS, desc=name):
        model = finetune(seed=seed, **settings)
        trained = count_trainable(model) or sum(p.numel() for p in model.parameters())
        size_scores[name].append(score(model))
        new_word_scores[name].append(score(model, "new words"))
        tuned_models[name][seed] = model.cpu() if name == "full fine-tuning" else model  # we'll take these apart in 4️⃣
        del model
    print(f"{name:25s} {trained:>11,} numbers   new", [round(x, 3) for x in size_scores[name]], "  new words", [round(x, 3) for x in new_word_scores[name]])
full, thin = tuned_models["full fine-tuning"], tuned_models["a pair in every matrix"]
t.cuda.empty_cache()
utils.plot_scores(size_scores, frozen["new"], "Training more numbers, on new reviews", controls=("rank 16, shuffled labels",))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/sizes.png" width="800">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">one pair, block 0               1,536 numbers   new [0.992, 0.875, 0.938]   new words [0.665, 0.713, 0.629]
a pair in every matrix        165,888 numbers   new [1.0, 0.995, 0.997]   new words [0.992, 0.794, 0.996]
rank 16 in every q and v      589,824 numbers   new [0.997, 1.0, 1.0]   new words [0.865, 0.965, 0.885]
full fine-tuning          125,198,592 numbers   new [1.0, 0.99, 0.966]   new words [0.871, 0.833, 0.84]
rank 16, shuffled labels      589,824 numbers   new [0.133, 0.247, 0.0]   new words [0.071, 0.179, 0.0]</pre>

</details>

**Question - what does training more numbers buy here? And what, exactly, does LoRA save?**

<details><summary>Answer</summary>

On the new reviews the score levels off early. One pair in every matrix gets 0.99 or more in all three seeds. Full fine-tuning trains 750 times as many numbers and isn't better: 0.97 to 1.0.

The second column is harder, because its negators never appear in training. There, one pair in a single matrix gets 0.63 to 0.71, and the three larger runs, which change many matrices, get 0.79 or more. Beyond one pair per matrix, more numbers bought nothing here: the seeds differ more than the methods do.
The control has 589,824 numbers to train, and it ends far below the untrained model.

This is one small task, though, and the model knew half of it before. It doesn't tell you that thin adapters are always enough.

What does LoRA save?

Not model calls: every run did 300 forward and backward passes with 32 reviews. What it saves is memory, because AdamW keeps two extra numbers for every weight it trains, and storage: the skill in the first row fits into a file of 6 KB, and one frozen model can serve many such files.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

- An adapter can go into any `nn.Linear`, and merging turns the adapted model back into a plain one that computes the same function.
- One pair in each of the 72 matrices did as well on this task as training all 125 million weights. For negators it had never seen, going from one matrix to all of them helped, and training more than a pair in each didn't.
- LoRA saves memory and storage. It doesn't save model calls.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ DoRA: length or direction?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Two ways to change a row

Each row of $W$ belongs to one output of the layer: the output is the dot product of that row with the input. A row is an arrow, so it has a **length** and a **direction**, and a change can touch either. Take the row $(3, 4)$, of length 5:

- $(6, 8)$ points the same way and is twice as long. This output gets louder, and responds to the same inputs as before.
- $(5, 0)$ has the same length and points elsewhere. This output now listens to something else.

LoRA adds a matrix, and that changes both at once. **DoRA** (Liu et al., 2024) separates them. It keeps one trainable length $m_i$ per row and lets the adapter decide only the direction:

$$W'_i = m_i\,\frac{(W + \Delta W)_i}{\lVert (W + \Delta W)_i\rVert}$$

The lengths start as those of the pretrained rows, so DoRA starts as a no-op too. Taking the two apart lets us ask a question that LoRA can't answer: does a new skill need new directions, or is it enough to turn some outputs up and others down?

(The paper talks about columns, because it writes the matrix the other way around. `nn.Linear` stores one *row* per output.)
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `dora_recompose_weight`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Given the pretrained matrix `w0`, a change `delta` of the same shape and one length per row in `magnitude`, return the matrix whose rows point along `w0 + delta` and have exactly those lengths. Raise a `ValueError` if `magnitude` doesn't have one entry per row.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def dora_recompose_weight(w0: t.Tensor, delta: t.Tensor, magnitude: t.Tensor) -> t.Tensor:
    """Each row of w0 + delta, rescaled to the length given by its entry of `magnitude`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if magnitude.shape != (w0.shape[0],):
        raise ValueError("magnitude must have one entry per row of the weight.")
    direction = w0 + delta
    return direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-8) * magnitude[:, None]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_dora_recompose_weight(dora_recompose_weight)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `DoRALinear`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Build it on top of your `LoRALinear`. It has one more parameter, `magnitude`, a vector of shape `(out_features,)` with one length per row, and it starts as an exact copy of the frozen layer. Because every row is rescaled, `forward` has to work with the recomposed matrix (and the base layer's bias, if there is one).
Get that matrix from `self.merged_weight()`: a later cell overrides that method, and `forward` has to follow. Gradients must reach `lora_A`, `lora_B` and `magnitude`, also through the row lengths you divide by. (The paper suggests treating those as constants to save memory. We don't, so don't detach anything.)
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class DoRALinear(LoRALinear):
    """LoRA on the direction of each weight row, plus a learned length per row."""

    # EXERCISE
    # def __init__(self, base: nn.Linear, r: int, alpha: float):
    #     super().__init__(base, r, alpha)
    #     raise NotImplementedError()

    # def merged_weight(self) -> t.Tensor:
    #     raise NotImplementedError()

    # def forward(self, x: t.Tensor) -> t.Tensor:
    #     raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__(base, r, alpha)
        self.magnitude = nn.Parameter(base.weight.detach().norm(dim=-1))

    def merged_weight(self) -> t.Tensor:
        return dora_recompose_weight(self.base.weight, lora_delta(self.lora_A, self.lora_B, self.alpha), self.magnitude)

    def forward(self, x: t.Tensor) -> t.Tensor:
        return F.linear(x, self.merged_weight(), self.base.bias)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_dora_linear(DoRALinear, LoRALinear)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Which method of the parent class already gives you everything `merge_all` needs, if you override it? And what does the forward pass have left to do once you have the merged matrix?

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Half of DoRA at a time

Back to the single matrix of 1️⃣, block 0's `v_proj`. Because DoRA has separate knobs, we can hold one of them fixed:

| run | trains | numbers |
| --- | --- | --- |
| lengths only | `magnitude` | 768 |
| directions only | `lora_A`, `lora_B` | 1,536 |
| DoRA | all three | 2,304 |
| LoRA | `lora_A`, `lora_B`, lengths go where they go | 1,536 |

The two halves hold very different numbers. A row of this matrix is about 6.6 long, and an entry of $A$ is about 0.04. So we don't trust a single learning rate, and train each half at three: the 0.003 of the other runs, ten times that, and a hundred times that.

One more thing can happen on the way. Nothing keeps a "length" above zero. If training pushes one below, its row turns around and points the other way, and that's more than getting louder or quieter. So there's a control in which no row can turn around: it uses the length without its sign.

**Make a prediction first:** draw the score against the learning rate, one curve for each half. "Lengths only" can't make this matrix listen to anything new. Can it still learn the task? And do both halves like the same learning rate?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

class NoFlip(DoRALinear):
    """DoRA whose lengths count without their sign, so that no row can turn around."""

    def merged_weight(self) -> t.Tensor:
        return dora_recompose_weight(self.base.weight, lora_delta(self.lora_A, self.lora_B, self.alpha), self.magnitude.abs())


RATES = (3e-3, 3e-2, 3e-1)
HALVES = {  # the layer, what stays frozen, and the learning rates
    "lengths only": (DoRALinear, ("lora_A", "lora_B"), RATES),
    "directions only": (DoRALinear, ("magnitude",), RATES),
    "lengths, no flips": (NoFlip, ("lora_A", "lora_B"), RATES[-1:]),
}
sweep = {name: {} for name in HALVES}
print(f"{'':19s}{'lr':>6s}   {'new':20s}{'new words':20s}{'twins get same answer':24s}{'loss, first and last 20 steps'}")
for name, (layer, freeze, rates) in HALVES.items():
    for lr in rates:
        models = [finetune(r=1, layers=(0,), adapter=layer, freeze=freeze, lr=lr, seed=seed) for seed in tqdm(SEEDS, desc=name, leave=False)]
        sweep[name][lr] = [score(model) for model in models]
        columns = (sweep[name][lr], [score(m, "new words") for m in models], [same_answer(utils.margins(m, data["new"])) for m in models])
        shown = [f"{str([round(x, 2) for x in column]):{width}s}" for column, width in zip(columns, (20, 20, 24))]
        first, final = (np.mean([model.losses[part] for model in models]) for part in (slice(20), slice(-20, None)))
        print(f"{name:19s}{lr:6g}   {''.join(shown)}{first:.2f} and {final:.2f}")
        if name.startswith("lengths"):
            adapted = [utils.home(model, 0, "v_proj").v_proj for model in models]
            ratio = t.cat([(m.merged_weight() * m.base.weight).sum(-1) / m.base.weight.square().sum(-1) for m in adapted]).detach()  # below zero if a row has turned around
            print(f"{'':28s}new length / old: {ratio.quantile(0.05):.2f} to {ratio.quantile(0.95):.2f} for the middle 90% of the rows, {(ratio < 0).float().mean():.1%} turned around")
whole = {"DoRA": [score(finetune(r=1, layers=(0,), adapter=DoRALinear, seed=seed)) for seed in SEEDS], "LoRA": first_scores["one read-write pair"]}
for name, values in whole.items():
    print(f"{name:19s}{RATES[0]:6g}   {[round(x, 2) for x in values]}")
utils.plot_sweep(sweep, whole, frozen["new"])


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/halves.png" width="800">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">                       lr   new                 new words           twins get same answer   loss, first and last 20 steps
lengths only        0.003   [0.36, 0.33, 0.3]   [0.26, 0.24, 0.24]  [0.64, 0.67, 0.69]      11.87 and 4.39
                            new length / old: 0.85 to 1.15 for the middle 90% of the rows, 0.0% turned around
lengths only         0.03   [0.35, 0.53, 0.38]  [0.29, 0.34, 0.32]  [0.65, 0.47, 0.62]      9.53 and 0.40
                            new length / old: 0.53 to 1.43 for the middle 90% of the rows, 0.0% turned around
lengths only          0.3   [0.83, 0.89, 0.86]  [0.45, 0.6, 0.56]   [0.17, 0.07, 0.12]      4.01 and 0.00
                            new length / old: -0.05 to 2.00 for the middle 90% of the rows, 5.6% turned around
directions only     0.003   [0.99, 0.87, 0.93]  [0.67, 0.71, 0.63]  [0.01, 0.13, 0.07]      7.34 and 0.00
directions only      0.03   [0.01, 0.98, 0.01]  [0.02, 0.82, 0.0]   [0.98, 0.02, 0.98]      9.05 and 4.46
directions only       0.3   [0.04, 0.13, 0.01]  [0.05, 0.07, 0.04]  [0.91, 0.75, 0.98]      6.59 and 0.76
lengths, no flips     0.3   [0.84, 0.91, 0.87]  [0.52, 0.68, 0.58]  [0.15, 0.06, 0.12]      4.01 and 0.01
                            new length / old: 0.01 to 2.00 for the middle 90% of the rows, 0.0% turned around
DoRA                0.003   [0.99, 0.9, 0.92]
LoRA                0.003   [0.99, 0.88, 0.94]</pre>

</details>

**Question - can the lengths do it alone? What would you have concluded from the smallest learning rate, and why does the learning rate matter so much here?**

<details><summary>Answer</summary>

Yes, but only with much larger steps than the directions can take. At the learning rate of the other runs, training only the lengths looks hopeless: it ends *below* the untrained model. A hundred times larger, the same 768 numbers get 0.83 to 0.89 of the new pairs. For the directions it's the other way around.
They do well at the smallest rate, and at ten times that they break down in two of the three seeds.

With the smallest rate alone you'd have concluded that this skill needs new directions. With the largest alone, that it needs new lengths. Neither is true.

The reason is AdamW. Plain gradient descent takes a larger step where the gradient is larger. AdamW divides every gradient by a running average of its own size, so each number moves by *roughly* the learning rate per step, almost whatever the size of its gradient. (Roughly:
a single step can be smaller, and also somewhat larger.) If 300 steps of 0.003 all go the same way, they add up to about 0.9. For an entry of $A$, at about 0.04, that's a huge distance. For a length of 6.6 it's about 14%, and the lengths stayed in that range: nine in ten ended between 0.85 and 1.15 times the old ones.

And why does the smallest rate make things *worse* than no training? What we can see is that more twins than before get the same answer, 64% to 69% of the pairs instead of 43%, and such a pair can't be right. The loss is also still at 4.4 at the end, while it's near 0 in the runs that work, so this training was far from done.
Why it gets worse before it gets better, these runs don't say.

Do the rows that turned around matter? No. In the control none can, and it does just as well, with 0.84 to 0.91. So setting the volume of 768 outputs is enough. Some of them go very quiet: one row in twenty keeps about 1% of its length, or less.

DoRA has both halves, and it does as well as LoRA, no better and no worse. That's one matrix and an easy task, so it's no verdict on DoRA. Its authors tested much larger models on harder tasks.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

- A row of a weight matrix has a length (how loud the output is) and a direction (what it listens to). LoRA changes both together; DoRA gives each its own parameters.
- On this task either half can do it alone, each at its own learning rate. Of the three we tried, the lengths worked only at the largest, and the directions in every seed only at the smallest. DoRA and LoRA can't be told apart here.
- With AdamW a step is roughly as large as the learning rate, whether the number is 0.04 or 6.6. A method that fails at one learning rate hasn't been shown to fail.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Take a full fine-tune apart
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What does fine-tuning do when nobody forces it to be thin?

A LoRA adapter has few directions because we didn't give it more. That it works at all says a thin change is *enough*. It doesn't say what fine-tuning does by itself. In 2️⃣ you trained three models in which every weight was free to move. Each of their matrices changed by some

$$\Delta W = W_{\text{tuned}} - W_{\text{pretrained}}$$

and nothing kept that change from using all 768 directions. So: does it?

To answer this we need to take a matrix apart into read-write pairs. That's what the **singular value decomposition** (SVD) does. It writes any matrix as a sum

$$\Delta W = \sum_i s_i\; u_i v_i^\top$$

in which every term reads along a unit vector $v_i$, writes along a unit vector $u_i$, and does so with strength $s_i \ge 0$. The reading vectors are all at right angles to each other, and so are the writing vectors. The terms come sorted, strongest first. For example,

$$\begin{pmatrix} 0 & 3 \\ 0 & 4\end{pmatrix} = 5\cdot\begin{pmatrix}0.6\\0.8\end{pmatrix}\begin{pmatrix}0 & 1\end{pmatrix}$$

is a single pair: it reads the second input and writes along $(0.6, 0.8)$ with strength 5. So the SVD turns *any* change into LoRA pairs, and the first $k$ of them are the best rank-$k$ approximation there is.

Go deeper: [0.7 Foundations Toolkit, Part 2](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb).
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `split_update` and `effective_rank`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

`split_update(delta)` returns `SimpleNamespace(write=..., size=..., read=...)` for a matrix of shape `(out, in)`. With `n = min(out, in)` pairs, `write` has shape `(out, n)` with one *column* per pair, `size` has shape `(n,)`, largest first, and `read` has shape `(n, in)` with one *row* per pair. You may use `t.linalg.svd`; ask it for the thin version.

`effective_rank(size)` says how many pairs a matrix uses in effect. Turn the *squared* sizes into shares $p_i$ that sum to 1, and return the exponential of their entropy, $\exp(-\sum_i p_i \log p_i)$. If $m$ pairs are equally strong this is $m$, and pairs of size zero don't count.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def split_update(delta: t.Tensor) -> SimpleNamespace:
    """The read-write pairs of a matrix, strongest first: write (out, n), size (n,), read (n, in)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    write, size, read = t.linalg.svd(delta, full_matrices=False)
    return SimpleNamespace(write=write, size=size, read=read)
    # END SOLUTION


def effective_rank(size: t.Tensor) -> t.Tensor:
    """exp(entropy) of the squared sizes, as shares of their sum."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    p = size.square() / size.square().sum()
    return t.exp(-t.special.xlogy(p, p).sum())
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_split_update(split_update)
    tests.test_effective_rank(effective_rank)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint - zeros</summary>

$0 \log 0$ counts as 0, but `0 * t.log(0)` is `nan`. Is there a function in `t.special` that knows this?

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Let's look at one matrix before we look at all of them: the pretrained `v_proj` of block 6, what full fine-tuning did to it, and a random matrix to compare with.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

pretrained = utils.get_weights(base_model)
change = {name: w.to(device) - pretrained[name] for name, w in utils.get_weights(full[0]).items()}
examples = {
    "pretrained matrix": pretrained[6, "v_proj"],
    "change by fine-tuning": change[6, "v_proj"],
    "random matrix": t.randn(768, 768, generator=t.Generator().manual_seed(400)),
}
fig, ax = plt.subplots(figsize=(8.5, 4.6), constrained_layout=True)
for (name, matrix), color in zip(examples.items(), (utils.RED, utils.BLUE, utils.GRAY)):
    size = split_update(matrix).size.cpu()
    ax.plot(range(1, 769), size / size[0], color=color, lw=2.2, label=f"{name}: effective rank {effective_rank(size):.0f}")
    print(f"{name:22s} five largest sizes {[round(x, 3) for x in size[:5].tolist()]}   effective rank {effective_rank(size):.1f}")
ax.set(xscale="log", xlabel="pair, strongest first", ylabel="size, relative to the strongest", title="The read-write pairs of block 6's v_proj")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False, fontsize=9)
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/spectra.png" width="700">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">pretrained matrix      five largest sizes [25.111, 23.233, 22.756, 22.58, 21.902]   effective rank 354.0
change by fine-tuning  five largest sizes [0.315, 0.196, 0.134, 0.103, 0.098]   effective rank 12.0
random matrix          five largest sizes [55.32, 54.654, 54.203, 54.093, 53.743]   effective rank 465.4</pre>

</details>

**Question - can you tell from this figure how many pairs the task needs?**

<details><summary>Answer</summary>

No. It does say that the change is much thinner than the matrix it changes: an effective rank of about 12, against 354 for the pretrained matrix and even more for a random one. But its sizes fall off smoothly. There's no point after which the rest is zero.

And size isn't importance. A small pair may matter for the task, and a big one may not. To find out, we have to take pairs away and see what the model can still do.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `add_pieces`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

The way back: `add_pieces(pieces, which)` adds up some of the pairs and returns the matrix, of shape `(out, in)`. `which` is anything you can index a tensor with, for example `slice(k)` for the `k` strongest pairs or a tensor of indices. Don't loop over the pairs.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def add_pieces(pieces: SimpleNamespace, which: slice | t.Tensor) -> t.Tensor:
    """The matrix you get from the chosen read-write pairs."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return (pieces.write[:, which] * pieces.size[which]) @ pieces.read[which]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_add_pieces(add_pieces, split_update)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The experiment

Take all 72 matrices at once. Put the pretrained weights back and add only the $k$ strongest pairs of each matrix's change. At $k = 0$ that's the frozen model, and at $k = 768$ every matrix is as fine-tuning left it. (Fine-tuning also moved the embeddings, norms and biases. We leave those at their pretrained values in every curve, and check at the end what they do alone.)

Do the same to the *pretrained* matrices: keep the $k$ strongest pairs of each, and add the whole change. That tells us whether the weights themselves are thin.

Two controls go with it. Both could turn out to work just as well, and then the strongest pairs wouldn't be special:

- **random directions**: the $k$ largest sizes of the change, with directions drawn at random. Is it enough to push every matrix by the right amount?
- **random pick**: $k$ of the change's own pairs, chosen at random. Is any part of the change as good as any other?

**Make a prediction first, and draw it.** How many directions per matrix does the change need, and how many do the pretrained weights need? Put a few points of both curves into `my_guess` below, between 0 and 1. They'll appear in the figure as dotted lines.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

my_guess = {
    "change": {},  # for example {1: 0.4, 16: 0.6, 256: 0.9}
    "pretrained": {},
}


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `truncation_curves`

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 30 minutes on this exercise.
> ```

You write the whole comparison, controls included. `w0` and `change` are dictionaries `{name: pieces}` with the read-write pairs of every pretrained matrix and of its change. `score_weights(weights)` takes a dictionary `{name: matrix}` with **all** the matrices, puts them into the model and returns a score. Return

`{"change": {k: score}, "pretrained": {k: score}, "random directions": {k: score}, "random pick": {k: score}}`

for every `k` in `ks`:

| curve | each matrix becomes |
| --- | --- |
| `"change"` | pretrained matrix + the change's $k$ strongest pairs |
| `"pretrained"` | the pretrained matrix's own $k$ strongest pairs + the whole change |
| `"random directions"` | pretrained matrix + $k$ pairs with the change's $k$ largest sizes and random directions |
| `"random pick"` | pretrained matrix + $k$ of the change's pairs, drawn at random without repeats |

Use one generator for everything random: make it once, on the device of the pieces (`t.Generator(device=...)`), and seed it with `seed`. `random_directions` below gives you a matching set of random pairs. Draw them, and the random order for the last curve, once per matrix, so that a larger `k` only ever adds pairs.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def random_directions(pieces: SimpleNamespace, g: t.Generator) -> SimpleNamespace:
    """Pairs with the same sizes, whose reading and writing directions are random (and still at right angles)."""
    draw = lambda like: t.linalg.qr(t.randn(like.shape, generator=g, device=like.device, dtype=like.dtype))[0]
    return SimpleNamespace(write=draw(pieces.write), size=pieces.size, read=draw(pieces.read.T).T)


@t.no_grad()
def truncation_curves(score_weights, w0: dict, change: dict, ks: tuple[int, ...], seed: int = 0) -> dict[str, dict[int, float]]:
    """Score the model with only some directions of the change, or of the pretrained weights, in every matrix."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    everything = slice(None)
    g = t.Generator(device=next(iter(change.values())).size.device).manual_seed(seed)
    noise = {name: random_directions(pieces, g) for name, pieces in change.items()}
    order = {name: t.randperm(len(pieces.size), generator=g, device=pieces.size.device) for name, pieces in change.items()}
    whole_w0 = {name: add_pieces(pieces, everything) for name, pieces in w0.items()}
    whole_change = {name: add_pieces(pieces, everything) for name, pieces in change.items()}
    curves = {"change": {}, "pretrained": {}, "random directions": {}, "random pick": {}}
    for k in ks:
        curves["change"][k] = score_weights({n: whole_w0[n] + add_pieces(change[n], slice(k)) for n in w0})
        curves["pretrained"][k] = score_weights({n: add_pieces(w0[n], slice(k)) + whole_change[n] for n in w0})
        curves["random directions"][k] = score_weights({n: whole_w0[n] + add_pieces(noise[n], slice(k)) for n in w0})
        curves["random pick"][k] = score_weights({n: whole_w0[n] + add_pieces(change[n], order[n][:k]) for n in w0})
    return curves
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_truncation_curves(truncation_curves, split_update)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint - where to start</summary>

Write the `"change"` curve first and call it with `ks=(0, 768)`. Which two scores do you already know?

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

KS = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 768)
hybrid = copy.deepcopy(base_model)  # a model to put weights into
w0 = {name: split_update(w) for name, w in pretrained.items()}
curves, only_the_rest, on_new_words = [], [], []
strongest = {}  # the 16 strongest pairs of every matrix's change, per seed, for later
for seed in tqdm(SEEDS, desc="fine-tunes"):
    tuned = full[seed].to(device)
    change = {name: split_update(w - pretrained[name]) for name, w in utils.get_weights(tuned).items()}
    only_the_rest.append(score(utils.pretrained_except(tuned, base_model)))
    full[seed].cpu()
    t.cuda.empty_cache()  # the pieces of 72 matrices need the space
    curves.append(truncation_curves(lambda weights: score(utils.set_weights(hybrid, weights)), w0, change, KS, seed=100 + seed))
    on_new_words.append([score(utils.set_weights(hybrid, {n: pretrained[n] + add_pieces(change[n], slice(k)) for n in w0}), "new words") for k in KS])
    strongest[seed] = {name: SimpleNamespace(write=p.write[:, :16].clone(), size=p.size[:16].clone(), read=p.read[:16].clone()) for name, p in change.items()}
    del tuned, change
t.cuda.empty_cache()

print(f"{'k':>24s}" + "".join(f"{k:>7d}" for k in KS))
for name in curves[0]:
    print(f"{name:>24s}" + "".join(f"{np.mean([curve[name][k] for curve in curves]):7.2f}" for k in KS))
print(f"{'change, on new words':>24s}" + "".join(f"{x:7.2f}" for x in np.mean(on_new_words, axis=0)))
print("each seed, change at k = 1, 2, 4:", [[round(curve["change"][k], 2) for k in (1, 2, 4)] for curve in curves])
print("only embeddings, norms and biases fine-tuned:", [round(x, 2) for x in only_the_rest], "  before any training:", round(frozen["new"], 2))
utils.plot_truncation(curves, frozen["new"], my_guess)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/truncation.png" width="900">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output (means of three seeds)</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">                       k      0      1      2      4      8     16     32     64    128    256    512    768
                  change   0.57   0.85   0.91   0.98   0.99   0.98   0.98   0.98   0.98   0.98   0.98   0.98
              pretrained   0.00   0.00   0.00   0.00   0.00   0.00   0.09   0.04   0.04   0.01   0.06   0.98
       random directions   0.57   0.56   0.56   0.56   0.56   0.56   0.56   0.57   0.56   0.56   0.56   0.56
             random pick   0.57   0.58   0.58   0.58   0.59   0.61   0.63   0.69   0.65   0.93   0.99   0.98
    change, on new words   0.41   0.70   0.71   0.77   0.83   0.84   0.86   0.87   0.87   0.87   0.87   0.87
each seed, change at k = 1, 2, 4: [[0.89, 0.97, 1.0], [0.83, 0.9, 0.97], [0.83, 0.85, 0.97]]
only embeddings, norms and biases fine-tuned: [0.64, 0.62, 0.63]   before any training: 0.57</pre>

</details>

**Question - which of the three pictures from the introduction is this? And what do the two controls add?**

<details><summary>Answer</summary>

The third: **only the change is thin.** With the 2 strongest pairs of each matrix's change, the model gets 0.85 to 0.97 of the new pairs right, depending on the seed. With 4 of 768 it gets at least 0.97, as good as with the whole change. So two to four directions per matrix are enough for these reviews.

The pretrained weights are nothing like that. Keep 512 of their 768 directions, add the whole change, and the model gets fewer pairs right than coin flips would. With all 768 it's whole again. So two thirds of the pretrained directions aren't enough.

The controls rule out two easy explanations:

- *Random directions* of the same sizes leave the model where it was, for every $k$. So it isn't enough to push each matrix by the right amount.
- A *random pick* from the change's own pairs does next to nothing for small $k$, and with 128 pairs one seed even falls below the untrained model. It only catches up when it holds a few hundred pairs. With 256 of 768, four matrices in five hold at least one of their four strongest.

What fine-tuning did to the embeddings, norms and biases adds little by itself: 0.62 to 0.64, against 0.57 before training.

Two limits. These are reviews that a lookup of two words can solve, too. With negators that training never showed, a few directions aren't enough: on "new words", 4 directions get 0.77 and the whole change gets 0.87. And we've only shown that the strongest pairs are *enough*. Whether the model could do without them is a different question, and this figure doesn't answer it.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Does training a thin adapter find the same pairs?

You now have two ways to end up with one pair per matrix. You can train a full fine-tune and keep only the strongest pair of every matrix. Or you can allow only one pair from the start, which is the run "a pair in every matrix" from 2️⃣. Do both roads lead to the same place?

We compare the trained pair with the strongest pair of the full change, matrix by matrix, with the absolute cosine between their reading directions, and between their writing directions. Two unrelated directions in 768 dimensions have a cosine of about 0.03. Two more comparisons tell us how to read the numbers.
One takes two *full* fine-tunes that drew different batches. The other trains a pair in every matrix on **shuffled labels**, and compares it with the same full change.

**Make a prediction first:** will the trained pairs be the strongest pairs of the full change (cosines near 1), related to them, or unrelated?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def trained_pair(model: nn.Module) -> dict:
    """What every rank-1 adapter of a model reads and writes."""
    adapters = {name: getattr(utils.home(model, *name), name[1]) for name in pretrained}
    return {name: (F.normalize(m.lora_A[0], dim=0).detach(), F.normalize(m.lora_B[:, 0], dim=0).detach()) for name, m in adapters.items()}


clueless = {s: finetune(r=1, targets=utils.MATRICES, seed=s, shuffled=True) for s in tqdm(SEEDS, desc="shuffled labels")}
clueless_scores = [round(score(clueless[s]), 2) for s in SEEDS]
thin_pairs, clueless_pairs = {s: trained_pair(thin[s]) for s in SEEDS}, {s: trained_pair(clueless[s]) for s in SEEDS}
full_pairs = {s: {name: (p.read[0], p.write[:, 0]) for name, p in strongest[s].items()} for s in SEEDS}
comparisons = {
    "trained pair against full change, same seed": [(thin_pairs[s], full_pairs[s]) for s in SEEDS],
    "the same, but trained on shuffled labels": [(clueless_pairs[s], full_pairs[s]) for s in SEEDS],
    "two full changes, different seeds": [(full_pairs[a], full_pairs[b]) for a, b in ((0, 1), (1, 2), (2, 0))],
}
print(f"{'median |cosine| over 72 matrices, 3 seeds':46s}{'read':>7s}{'write':>7s}")
for label, pairs_of_runs in comparisons.items():
    cosines = np.array([[abs(float(a[n][side] @ b[n][side])) for side in (0, 1)] for a, b in pairs_of_runs for n in a])
    print(f"{label:46s}{np.median(cosines[:, 0]):7.2f}{np.median(cosines[:, 1]):7.2f}")
print("\npairs right on new reviews, with one read-write pair per matrix")
print("  trained", [round(x, 2) for x in size_scores["a pair in every matrix"]], "  cut from the full change", [round(c["change"][1], 2) for c in curves], "  trained on shuffled labels", clueless_scores)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">median |cosine| over 72 matrices, 3 seeds        read  write
trained pair against full change, same seed      0.42   0.65
the same, but trained on shuffled labels         0.35   0.57
two full changes, different seeds                1.00   0.98

pairs right on new reviews, with one read-write pair per matrix
  trained [1.0, 0.99, 1.0]   cut from the full change [0.89, 0.83, 0.83]   trained on shuffled labels [0.14, 0.14, 0.0]</pre>

</details>

**Question - do training and cutting find the same thing?**

<details><summary>Answer</summary>

No. The trained pairs are related to the strongest pairs of the full change, with median cosines of 0.42 for reading and 0.65 for writing. That's far from the same direction. Two full fine-tunes agree with each other almost perfectly.

It's tempting to call 0.65 "partly the same solution". The second line is a warning. Pairs trained on shuffled labels come almost as close, and they've learned nothing useful. So you don't need the right labels to get a resemblance of this size. What causes it, this control can't say: shuffling keeps the prompts, but also the two answer words, the loss and the optimizer.

Yet the trained pairs aren't a poor copy. They get 0.99 or more of the new pairs right, and the pairs cut from the full change get 0.83 to 0.89. So there's no single direction that *is* the skill. Different thin changes can teach it.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## New directions, or old ones moved?

A thin change can still do two different things to a matrix. It can make a direction stronger that the matrix already writes along, or it can bring in one that wasn't there. Take a pretrained matrix that writes along the first axis with size 3 and along the second with size 1:

$$W = \begin{pmatrix}3&0\\0&1\end{pmatrix}$$

- Add $\begin{pmatrix}4&0\\0&0\end{pmatrix}$. The strongest pair grows from 3 to 7, and it still writes along $(1, 0)$. That's a big change and nothing new.
- Add $\begin{pmatrix}0&3\\0&4\end{pmatrix}$, the single pair from the start of this part. Now the strongest pair of the sum writes along $(0.62, 0.78)$. Its best match among the old directions, the second axis, has a cosine of only 0.78.

Shuttleworth et al. (2024) call the second kind an **intruder dimension**: one of the strongest writing directions of the tuned matrix whose cosine with *every* writing direction of the pretrained matrix is below a threshold $\tau$. They report many of them after LoRA and hardly any after full fine-tuning.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `intruder_dimensions`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

`old` holds the writing directions of the pretrained matrix, one per column (that's `split_update(w0).write`), and `w` is the tuned matrix. Count how many of the `k` strongest writing directions of `w` have an absolute cosine below `tau` with every column of `old`. (The sign of a singular vector means nothing: $u$ and $-u$ are the same direction.)
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def intruder_dimensions(old: t.Tensor, w: t.Tensor, k: int = 30, tau: float = 0.8) -> int:
    """How many of w's k strongest writing directions resemble no column of `old`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    new = split_update(w).write[:, :k]
    best_match = (new.T @ old).abs().max(dim=1).values
    return int((best_match < tau).sum())
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_intruder_dimensions(intruder_dimensions)
    example = intruder_dimensions(split_update(t.tensor([[3.0, 0.0], [0.0, 1.0]])).write, t.tensor([[3.0, 3.0], [0.0, 5.0]]), k=1)
    print("the second example above has", example, "intruder")
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The paper compared fine-tuned models by this count. We can do the same with three of your runs from 2️⃣. All of them changed the 24 matrices `q_proj` and `v_proj`: rank 16 on the right answers, rank 16 on shuffled ones, and full fine-tuning.

We count at the paper's threshold of 0.8, and at a stricter one, 0.95.

**Make a prediction first:** which of the three brings in the most new directions?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

QV = ("q_proj", "v_proj")
print("of the 30 strongest writing directions in each of 24 matrices (720 in all): how many have no old direction within the threshold? One number per seed.")
for label in ("rank 16 in every q and v", "rank 16, shuffled labels", "full fine-tuning"):
    counts = {tau: [] for tau in (0.8, 0.95)}
    for seed in tqdm(SEEDS, desc=label, leave=False):
        tuned = {name: w.to(device) for name, w in utils.get_weights(tuned_models[label][seed], names=QV).items()}
        for tau in counts:
            counts[tau].append(sum(intruder_dimensions(w0[name].write, w, tau=tau) for name, w in tuned.items()))
    print(f"{label:26s} cosine below 0.8: {str(counts[0.8]):16s} below 0.95: {str(counts[0.95]):16s} new pairs right", [round(x, 2) for x in size_scores[label]])


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">of the 30 strongest writing directions in each of 24 matrices (720 in all): how many have no old direction within the threshold? One number per seed.
rank 16 in every q and v   cosine below 0.8: [27, 30, 28]     below 0.95: [132, 98, 117]   new pairs right [1.0, 1.0, 1.0]
rank 16, shuffled labels   cosine below 0.8: [53, 38, 101]    below 0.95: [164, 173, 290]  new pairs right [0.13, 0.25, 0.0]
full fine-tuning           cosine below 0.8: [0, 0, 0]        below 0.95: [0, 0, 0]        new pairs right [1.0, 0.99, 0.97]</pre>

</details>

**Question - does this fit the claim of the paper? And does an intruder tell you that the model has learned something?**

<details><summary>Answer</summary>

It fits. At the paper's threshold, LoRA at rank 16 has 27 to 30 intruders among its 720 strongest directions, and full fine-tuning has none, not even at the stricter threshold. A count of 0 doesn't mean that nothing new is there. It means that no direction *crossed the threshold*:
each of the 720 still has an old one with a cosine of at least 0.95. Why the difference? One guess: full fine-tuning spreads small steps over every number, so the old strong directions stay in front, while an adapter has only 16 pairs to work with, and some of them grow strong enough to join the top of the list.
We haven't tested that. Our two runs also differ in their learning rate and in how large their changes are, so this compares two recipes, and not LoRA and full fine-tuning as such.

But look at the control. With shuffled labels the count is higher in every seed, 38 to 101, and those models have learned nothing useful. So an intruder isn't the skill, and counting intruders doesn't tell you whether there is one.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

- The SVD turns any change into read-write pairs, strongest first, so a full fine-tune can be taken apart and partly put back.
- Here the change is thin and the matrices aren't. For the negators of the training reviews, two to four of 768 directions per matrix carry nearly all that full fine-tuning gained, while the pretrained weights fail even with 512 of theirs. New negators need more of the change. Neither random directions nor randomly picked pairs of the change can do that.
- A pair trained from scratch does at least as well as the strongest pair of the full change, and points somewhere else. A high cosine means little until you know what a control reaches.
- LoRA at rank 16 leaves intruders, and in full fine-tuning no direction crosses the threshold. Training on shuffled labels leaves even more of them, so they're a trace of the method and not of the skill.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 5️⃣ What does the adapter read?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What would you expect it to read?

One pair of vectors in one matrix taught the model to handle "not" and "never". And a pair is as simple as a mechanism gets: one direction $a$ that it reads, one direction $b$ that it writes. So we should be able to look at it. For every token, the number $a\cdot x$ says how strongly the adapter reacts there.

**Make a prediction first:** take the twins "Having **now** read about the album, I can say it was **not** superb." and "Having **not** read about the album, I can say it was **now** superb." If you colour every token by $a\cdot x$, which token is the brightest in each? Write it down, along with how sure you are.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `read_strength`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

`read_strength(model, data)` takes a model with a single adapter of rank 1, somewhere in it, and returns a `(batch, seq)` tensor with $a\cdot x$ for every token. Here $a$ is the row of `lora_A` and $x$ is the vector that **enters the adapted layer** at that token. Keep the sign, and set the padding to 0: `data["real"]` has the same shape and is True at real tokens, False at padding.

You'll need a hook: `layer.register_forward_pre_hook(fn)` calls `fn(module, args)` just before the layer runs, where `args[0]` is its input. Remove it when you're done. To run the model, call `utils.margins(model, data, batch_size=len(data["y"]))`, which puts all reviews through in one batch, in order.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def read_strength(model: nn.Module, data: dict) -> t.Tensor:
    """a·x at every token, for the model's one rank-1 adapter; 0 at padding."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    layer = next(m for m in model.modules() if isinstance(m, LoRALinear))
    inputs = []
    handle = layer.register_forward_pre_hook(lambda module, args: inputs.append(args[0]))
    try:
        utils.margins(model, data, batch_size=len(data["y"]))
    finally:
        handle.remove()
    return (inputs[0] @ layer.lora_A[0]).masked_fill(~data["real"], 0.0)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_read_strength(read_strength, LoRALinear)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

How can you find the adapter without knowing which block it's in? `model.modules()` walks through everything, and you know the adapter's class.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

reads = {f"trained, seed {seed}": read_strength(model, data["new"]) for seed, model in one_pair.items()}
for name, read in reads.items():
    brightest = tokenizer.batch_decode(data["new"]["input_ids"].gather(1, read.abs().argmax(dim=1, keepdim=True)))
    print(f"{name}: the strongest read, positive or negative, is on", {token: brightest.count(token) for token in sorted(set(brightest))}, "of", len(brightest), "reviews")
utils.plot_reads(reads, data["new"], rows=(8, 9, 200, 201))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/reads.png" width="1100">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">trained, seed 0: the strongest read, positive or negative, is on {'Sent': 768} of 768 reviews
trained, seed 1: the strongest read, positive or negative, is on {':': 768} of 768 reviews
trained, seed 2: the strongest read, positive or negative, is on {'iment': 768} of 768 reviews</pre>

</details>

The black frame marks the negator. Colours are scaled within each panel: red is a positive read, blue a negative one.

**Question - was your token the brightest? Compare the two twins of a pair, too.**

<details><summary>Answer</summary>

It isn't "not", and it isn't "never". Each adapter has a favourite, and it's the same token in all 768 new reviews: "Sent" in one seed, "iment" in another, and in the third a colon, either the one after "Review" or the one after "Sentiment". These tokens stand in every prompt, whatever the review says.

Now compare the twins. They have opposite labels, and the adapter reads them much alike. In two of the seeds "not" and "now" have nearly the same colour. In the third "not" is clearly darker than "now", but there too the brightest token is another one. It couldn't be otherwise for the other words.
This layer sits in the first block, so what enters it at a token is only that token and its position. No other word has had any influence yet.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - design a test that "it reads *not*" could fail

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise. There's no code to write.
> ```

Whatever you saw, a few coloured reviews are a hint and not a test. Suppose the brightest token is some other word. Someone could still defend the idea: *"It does react to 'not'. The colour is just drowned out by louder tokens."* Before you go on, write down:

1. an intervention on the adapter for which "it works by reading the negator" and "it works by reading something else" predict **different scores**;
2. what each of them predicts;
3. a control, so that a drop in the score doesn't just mean "adapters don't like to be disturbed".

<details><summary>One good answer</summary>

Silence the adapter at the negator and nowhere else. The layer still computes $Wx$ there, but the adapter adds nothing.

- If the adapter works by reading the negator, silencing it there takes away what it learned, and the score falls back towards the frozen model's.
- If it reads something else, the score hardly changes.
- The control silences it at some other word of the prompt, for example the adjective or "Sentiment:". If silencing it anywhere costs as much, the drop says nothing about the negator.

Note what doesn't work: deleting "not" from the review. This changes the right answer and the input of every layer, so it tests the whole model and not the adapter.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `mute`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

`mute(model, data, where)` returns the margins of a model with one adapter when the adapter is silent at every token where the `(batch, seq)` mask `where` is True. The frozen layer goes on working there, and the adapter goes on working everywhere else.

A forward hook, `layer.register_forward_hook(fn)`, calls `fn(module, args, output)`, and whatever it returns replaces the layer's output.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def mute(model: nn.Module, data: dict, where: t.Tensor) -> t.Tensor:
    """The margins when the model's one adapter adds nothing at the tokens marked in `where`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    layer = next(m for m in model.modules() if isinstance(m, LoRALinear))
    handle = layer.register_forward_hook(lambda module, args, output: t.where(where[..., None], module.base(args[0]), output))
    try:
        return utils.margins(model, data, batch_size=len(data["y"]))
    finally:
        handle.remove()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_mute(mute, LoRALinear)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

What does the adapted layer put out at a token where its adapter is silent? You have a module that computes just that.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We silence each of your three adapters in six places. Two rows are the other way around: "all but the negator" leaves the adapter working *only* at the negator, and "all but Sentiment:" leaves it working only at the prompt's last word. That word is the same in every review.

**Make a prediction first:** write down a score for every row. Which places can the adapter do without, and is there one that's enough by itself?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

new = data["new"]
last_word = t.zeros_like(new["real"])
last_word[:, -3:] = True  # the tokens "Sent", "iment" and ":"
MUTED = {
    "nothing": t.zeros_like(new["real"]),
    "the negator": new["negator"],
    "all but the negator": new["real"] & ~new["negator"],
    "the adjective": new["adjective"],
    '"Sentiment:"': last_word,
    'all but "Sentiment:"': new["real"] & ~last_word,
    "every token": new["real"],
}
print(f"{'':42s}{'new pairs right':26s}share of reviews called positive")
for name, where in MUTED.items():
    muted = [mute(model, new, where) for model in one_pair.values()]
    print(f"adapter silent at {name:24s}{str([round(pairs_right(m, new['y']), 3) for m in muted]):26s}{[round((m > 0).float().mean().item(), 2) for m in muted]}")
print(f"{'before any training':42s}{frozen['new']:<26.3f}{(before > 0).float().mean():.2f}")
unseen = data["new words"]
half = len(unseen["y"]) // 2  # `mute` puts all its reviews through at once, and 960 of them would need 8 GB
halves = [{key: value[rows] if isinstance(value, t.Tensor) else value for key, value in unseen.items()} for rows in (slice(half), slice(half, None))]
silent = [pairs_right(t.cat([mute(model, part, part["negator"]) for part in halves]), unseen["y"]) for model in one_pair.values()]
print("\nwith new words, adapter silent at the negator:", [round(x, 3) for x in silent], "  at nothing:", [round(score(model, "new words"), 3) for model in one_pair.values()])


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">                                          new pairs right           share of reviews called positive
adapter silent at nothing                 [0.992, 0.875, 0.938]     [0.5, 0.44, 0.53]
adapter silent at the negator             [0.964, 0.82, 0.935]      [0.51, 0.44, 0.53]
adapter silent at all but the negator     [0.589, 0.612, 0.596]     [0.57, 0.55, 0.57]
adapter silent at the adjective           [0.943, 0.716, 0.945]     [0.48, 0.38, 0.53]
adapter silent at "Sentiment:"            [0.326, 0.161, 0.526]     [0.84, 0.92, 0.74]
adapter silent at all but "Sentiment:"    [0.839, 0.0, 0.831]       [0.57, 1.0, 0.58]
adapter silent at every token             [0.568, 0.568, 0.568]     [0.58, 0.58, 0.58]
before any training                       0.568                     0.58

with new words, adapter silent at the negator: [0.667, 0.663, 0.65]   at nothing: [0.665, 0.713, 0.629]</pre>

</details>

**Question - which explanation survives?**

<details><summary>Answer</summary>

Not the simple one about the negator. Silence the adapter there, and the score barely moves: from 0.99 to 0.96, from 0.88 to 0.82, and by almost nothing in the third seed. Then turn it around, and let the adapter work *only* at the negator: now the model is hardly better than before training.
So most of the gain doesn't depend on what the adapter does at the negator, and that part alone isn't enough. It may still contribute: two of the three seeds lose 3 to 6 points without it. (With new words, silencing it there changes the scores by 0, -5 and +2 points, so there's no clear loss either.)

"Sentiment:" is the place that matters. Let the adapter work only there, and in two of the three seeds it still gets 0.84 and 0.83. In the other seed it gets nothing: the model then calls every review positive, twins included. Silence it only there, and the model is worse than with no adapter at all.
The second column shows how: now it calls 74% to 92% of the reviews positive, and half of them are. A picture that fits is a balance: what the adapter does at "Sentiment:" and what it does elsewhere push in different directions, and without one side the other takes both twins with it. We haven't tested that picture.
If it's right, the *size* of what the adapter adds matters, and not only its direction.

That's a strange place to matter. In the first block, the adapter sees only a token and its position, so at "Sentiment:" it can't know what the review says.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## 768 numbers and no adapter

If the adapter does so much at a word that's the same in every review, does it have to read anything? Here's something simpler than an adapter. It has no $a$ and no dot product.
It adds **one trained vector** to the output of block 0's `v_proj` at the three tokens of "Sentiment:", and it's the same vector whatever the review says. We train it exactly like the adapter. Because of what you saw in 3️⃣, both get the same two learning rates.

**Make a prediction first:** the vector can't carry any information about the review. How many of the new pairs can the model get right with it? And how many with new words, where the adapter got 0.63 to 0.71?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

class ConstantPush(nn.Module):
    """A frozen layer that adds the same trained vector at the last three tokens of every prompt."""

    def __init__(self, base: nn.Linear):
        super().__init__()
        self.base, self.vector = base, nn.Parameter(t.zeros_like(base.weight[:, 0]))

    def forward(self, x: t.Tensor) -> t.Tensor:
        out = self.base(x)
        return t.cat([out[:, :-3], out[:, -3:] + self.vector], dim=1)


def train_push(seed: int, lr: float, layer: int = 0) -> nn.Module:
    """A fresh GPT-Neo with one trained constant vector at a block's v_proj."""
    model = utils.light_copy(base_model)
    attention = model.transformer.h[layer].attn.attention
    attention.v_proj = ConstantPush(attention.v_proj)
    train_adapter(model, data["train"], STEPS, lr=lr, seed=seed)
    return model


constant = {lr: [train_push(seed, lr) for seed in tqdm(SEEDS, desc=f"constant vector, lr {lr:g}", leave=False)] for lr in RATES[:2]}
faster_pair = [finetune(r=1, layers=(0,), lr=RATES[1], seed=seed) for seed in SEEDS]
runs = {f"one read-write pair, lr {RATES[0]:g}": list(one_pair.values()), f"one read-write pair, lr {RATES[1]:g}": faster_pair}
runs |= {f"constant vector, lr {lr:g}": models for lr, models in constant.items()}
print(f"{'':32s}{'new pairs right':26s}with new words")
for name, models in runs.items():
    print(f"{name:32s}{str([round(score(m), 3) for m in models]):26s}{[round(score(m, 'new words'), 3) for m in models]}")
print(f"{'before any training':32s}{frozen['new']:<26.3f}{frozen['new words']:.3f}")
arrows = F.normalize(t.stack([utils.home(model, 0, "v_proj").v_proj.vector.detach() for model in constant[RATES[1]]]), dim=1)
print("cosines between the three vectors at the larger learning rate:", [round(float(arrows[a] @ arrows[b]), 2) for a, b in ((0, 1), (0, 2), (1, 2))])


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">                                new pairs right           with new words
one read-write pair, lr 0.003   [0.992, 0.875, 0.938]     [0.665, 0.713, 0.629]
one read-write pair, lr 0.03    [0.026, 0.0, 0.055]       [0.081, 0.0, 0.023]
constant vector, lr 0.003       [0.693, 0.789, 0.823]     [0.608, 0.677, 0.717]
constant vector, lr 0.03        [0.943, 0.958, 0.943]     [0.783, 0.798, 0.779]
before any training             0.568                     0.415
cosines between the three vectors at the larger learning rate: [0.93, 0.91, 0.88]</pre>

</details>

**Question - the vector knows nothing about the review. Who tells the twins apart, then? And what does the adapter add?**

<details><summary>Answer</summary>

The frozen model does. Both twins get the same vector, so the vector can't say which is which. Whatever separates them was there before training: remember that the frozen model gave the positive twin the larger margin in every one of the 384 new pairs. Whatever makes the vector's effect depend on the review is frozen, too:
first block 0's own attention, which decides how much of it gets passed on, and then the eleven blocks after it.

Each method likes another learning rate. At 0.003 the vector gets 0.69 to 0.82 of the new pairs and the adapter 0.88 to 0.99. At 0.03 the vector gets 0.94 to 0.96, and the adapter breaks down. Take each at its better rate, and they do about as well. So on this task a trained push at the end of the prompt is enough: **the trained part doesn't have to read the review.**

With new words the vector even gets more, 0.78 to 0.80 against 0.63 to 0.71. Don't make a ranking out of that. We chose the vector's place after seeing where the adapter matters, two learning rates are a small search, and the last check below will show whether the lead lasts.

The three vectors also point nearly the same way, with cosines of 0.88 to 0.93, although each saw other batches. (They all start at zero, so nothing random sets them apart at the beginning.)

That doesn't mean the adapter works in the same way. With only "Sentiment:" left to it, one of your three adapters failed completely. And we don't know what the frozen blocks do with the push. It *works* like a switch from "go by the adjective" to "go by the whole sentence", but that's a picture and not a result.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Could a direction mark the negator at all?

An adapter can only read what's there. Does anything in block 0's input tell "not" from other words? That's easy to check without training anything. Take the vectors that enter the layer at every negator of the training reviews, average them, and subtract the average over all tokens. This gives a direction. Read the new reviews with it, just as you did with the adapter's $a$.

To put a number on "it marks the negator", we count the reviews whose strongest read, positive or negative, sits on the negator. A review has about 20 tokens, so a direction with no preference would hit it about once in 20.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

@t.no_grad()
def layer_input(split: str) -> t.Tensor:
    """What enters block 0's v_proj in the frozen model, (batch, seq, 768)."""
    inputs = []
    handle = base_model.transformer.h[0].attn.attention.v_proj.register_forward_pre_hook(lambda module, args: inputs.append(args[0]))
    utils.margins(base_model, data[split])
    handle.remove()
    return t.cat(inputs)


def marks_negator(strength: t.Tensor, split: str) -> float:
    """Share of reviews in which the strongest read, of either sign, is on the negator."""
    strongest = strength.abs().masked_fill(~data[split]["real"], -1).argmax(dim=1)
    return data[split]["negator"].gather(1, strongest[:, None]).float().mean().item()


x_train = layer_input("train")
average = x_train[data["train"]["negator"]].mean(0) - x_train[data["train"]["real"]].mean(0)
g = t.Generator().manual_seed(300)
directions = {
    "trained adapters (3 seeds)": [m.transformer.h[0].attn.attention.v_proj.lora_A[0].detach() for m in one_pair.values()],
    "adapters on shuffled labels (3 seeds)": [m.transformer.h[0].attn.attention.v_proj.lora_A[0].detach() for m in control.values()],
    "200 random directions, mean": [t.randn(768, generator=g).to(device) for _ in range(200)],
    "average negator minus average token": [average],
}
print(f"{'strongest read is on the negator':40s}{'new':>8s}{'new words':>12s}")
x_new = {split: layer_input(split) for split in ("new", "new words")}
for name, vectors in directions.items():
    share = {split: np.mean([marks_negator(x @ a, split) for a in vectors]) for split, x in x_new.items()}
    print(f"{name:40s}{share['new']:8.1%}{share['new words']:12.1%}")
panels = {"trained adapter, seed 0": reads["trained, seed 0"], "average negator minus average token, nothing trained": x_new["new"] @ average}
utils.plot_reads(panels, new, rows=(8, 9, 200, 201))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/average.png" width="1100">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">strongest read is on the negator             new   new words
trained adapters (3 seeds)                  0.0%        0.0%
adapters on shuffled labels (3 seeds)       0.0%        0.0%
200 random directions, mean                 4.3%        9.0%
average negator minus average token       100.0%       80.0%</pre>

</details>

**Question - a direction that marks the negator was there for the taking. So what have you learned about the trained adapter, and what haven't you?**

<details><summary>Answer</summary>

You've learned that training didn't pick it. The difference of two averages has its strongest read on the negator in every new review, and in most of those with negators it never saw. The trained directions never do, and neither do the ones trained on shuffled labels.
A random direction hits the negator about as often as chance says. (That's 4% for the new reviews, where the negator is one token of about 23. The new negators, like "by no means", have two tokens on average, so there it's 8%.)

You haven't learned what the trained direction does read. **We don't know either.** What we can say is what it isn't.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## One last check

So far, every number came from the splits "new" and "new words". You've looked at them many times by now, and so did we when we chose the settings of this lesson. That's how one fools oneself: with enough looks, something always fits.

That's what the fourth split is for. Its sentences, things and adjectives are new again, and so are its five negators: "barely", "rarely", "seldom", "nowhere near" and "anything but". None of the lesson's settings was chosen by looking at it. For you it's fresh. For us it isn't quite:
we had evaluated models on it before we wrote these pages, so we knew what they'd have to explain.

The four strongest pairs are put into the pretrained model, with its pretrained embeddings, norms and biases. To compare like with like, we do the same with all 768 pairs of the change.

**Make a prediction first:** in 4️⃣, 4 pairs were as good as 768. Will they be here?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

K = 4  # the most that any of our three seeds needed for 90% of the gain
last = {
    "lookup rule from 1️⃣": [lookup_rule(splits["kept aside"])],
    "before any training": [score(base_model, "kept aside")],
    "one read-write pair": [score(model, "kept aside") for model in one_pair.values()],
    "one pair, shuffled labels": [score(model, "kept aside") for model in control.values()],
    f"constant vector, lr {RATES[1]:g}": [score(model, "kept aside") for model in constant[RATES[1]]],
}
last |= {"full fine-tuning": [], "its change, all 768 pairs": [], f"its change, the {K} strongest pairs": [], "the same, random directions": []}
for seed in SEEDS:
    noise_g = t.Generator(device=device).manual_seed(200 + seed)
    last["full fine-tuning"].append(score(full[seed].to(device), "kept aside"))
    utils.set_weights(hybrid, {n: w.to(device) for n, w in utils.get_weights(full[seed]).items()})  # the 72 matrices; embeddings, norms and biases stay pretrained
    last["its change, all 768 pairs"].append(score(hybrid, "kept aside"))
    full[seed].cpu()
    for name, make in ((f"its change, the {K} strongest pairs", lambda p: p), ("the same, random directions", lambda p: random_directions(p, noise_g))):
        utils.set_weights(hybrid, {n: pretrained[n] + add_pieces(make(p), slice(K)) for n, p in strongest[seed].items()})
        last[name].append(score(hybrid, "kept aside"))
for name, values in last.items():
    print(f"{name:38s}", [round(x, 3) for x in values])


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">lookup rule from 1️⃣                   [0.0]
before any training                    [0.179]
one read-write pair                    [0.354, 0.546, 0.375]
one pair, shuffled labels              [0.054, 0.167, 0.062]
constant vector, lr 0.03               [0.371, 0.388, 0.363]
full fine-tuning                       [0.492, 0.508, 0.529]
its change, all 768 pairs              [0.5, 0.521, 0.542]
its change, the 4 strongest pairs      [0.363, 0.258, 0.283]
the same, random directions            [0.192, 0.183, 0.183]</pre>

</details>

**Question - which of the lesson's results hold up here, and which don't?**

<details><summary>Answer</summary>

This is a harder test. The untrained model gets 0.18, less than coin flips would, and even full fine-tuning gets only about half of the pairs.

**What holds.** One read-write pair beats the untrained model in all three seeds, with 0.35 to 0.55, and the same training with shuffled labels doesn't. Random directions still add nothing.

**What doesn't.** In 4️⃣, the four strongest pairs of the change did as well as all 768. Here all 768 get 0.50 to 0.54, and the strongest four only 0.26 to 0.36. Both use the pretrained embeddings, norms and biases, so this is a fair comparison.
Four directions per matrix are enough for reviews with familiar negators, which the lookup rule solves as well. They aren't enough here, where that rule gets nothing. (These reviews also have new sentences, things and adjectives, so we can't say that the negators alone make the difference.)

**What we'd have got wrong.** On the "new words" the constant vector was ahead of all three adapters. Here it gets 0.36 to 0.39, twice the untrained model's share and no better than the adapters. So don't conclude that it carries over better. It does about as well.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What we can claim, and why

| What we claim | What it rests on | What it doesn't show |
| --- | --- | --- |
| One read-write pair in one matrix can teach this task. | Three seeds, on new sentences and adjectives. The same training with shuffled answers ends below the untrained model. | That it teaches negation. With the negators from training, a lookup of two words gets every pair as well. Nor that one pair is enough for other skills: this model already leaned the right way on every new pair. |
| A few directions recover what the model does with familiar words. | Two to four directions per matrix bring 90% of what the whole change gains, in all three seeds, and two random controls fail. The pretrained weights fail even with 512 of theirs. | That these directions are *needed* for that score. We kept them, and never took them away. |
| Carrying over to new words is harder. | In the last check, four directions got 0.26 to 0.36, and all 768 of the same change got 0.50 to 0.54. | What the weaker pairs hold that the strongest four don't. |
| There is more than one thin solution. | A trained pair does at least as well as the one cut from the full change, and it points elsewhere. | What the different solutions have in common. |
| Most of the adapter's gain doesn't depend on what it does at the negator. | Silenced there, it loses 0 to 6 points. Working only there, it's hardly better than no training. The brightest token is another one, too. | That the negator contributes nothing. Nor what the trained direction does read: **we can't name it.** |
| The trained part doesn't have to read the review. | One trained vector, the same for every review, gets 0.94 to 0.96 of the new pairs in three seeds, and the adapters get 0.88 to 0.99. In the last check it gets 0.36 to 0.39, and they get 0.35 to 0.55. | That either is better: we searched very little, and picked the vector's place by looking at the adapter. Nor that the adapter works in the same way: with only "Sentiment:" left to it, one of three adapters failed. |

Go back to the introduction's third picture, "only the change is thin". It came with a promise: *then you could look at those few and read off what they do.* For familiar words the first half held up, and for new ones it didn't quite. The second half didn't hold up at all.
A few directions recover what the model does with familiar words, but they don't say what they do, and carrying over to new words is harder.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## So what is LoRA good for?

After a constant vector and a lookup rule, you may wonder. Nothing here speaks against LoRA as a tool:

- It did what full fine-tuning did. One pair in every matrix got at least 0.99 of the new pairs, and with new words it did about as well.
- It saves memory. AdamW keeps two extra numbers for every weight it trains, and here that was 1,536 or 165,888 weights instead of 125 million.
- It saves storage. A pair in every matrix fits into less than a megabyte, and one frozen model can serve many such files. (It doesn't save model calls.)

And why was a constant enough *here*? The frozen model already gave the positive twin the larger margin in every new pair. All it needed was a push in the right place. A skill the model has no trace of may well need a change that reads its input. We haven't tested one, and the Bonus suggests how you could.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 5️⃣

- With one pair you can look at everything the adapter reads, token by token. That's a hint and not yet a test. The test was to silence it at chosen words.
- A direction that marks the negator exists in the input, and training didn't pick it. "This would be a sensible way to solve it" is no evidence that a model solves it that way.
- One trained vector, the same for every review, does about as well as the adapter. The trained part doesn't have to read the review, because what tells the twins apart was in the frozen model already.
- A few directions recover what the model does with familiar words. Carrying over to new ones is harder. And few directions aren't an explanation.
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
You've trained adapters of several sizes, taken a full fine-tune apart, and looked at what one adapter reads. We ran five more experiments and haven't shown you any of them. Predict each one before you see it.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you understand a system, you can say what it will do in a setting you haven't tried. A wrong answer isn't a failure. It shows you which part of your picture is off.

**How it works.**

1. Each question shows its change as a diff against a call you made in this lesson.
2. Write your answers in the answer cell, with one sentence of reasoning each. The reasoning should name a result from this lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns.

**Difficulty** says how far a question takes you from what you ran. **Easy** is something you built, used as intended. **Medium** is one setting beyond the range you ran. **Hard** is a regime you never saw.

**Scoring.** The right interval earns full points and any other interval earns nothing. There are 13 points in total. The score is for you: it isn't saved or sent anywhere.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

Unless a question says otherwise, a score is the share of **new** pairs with both reviews right, and the answer is the median over seeds 0, 1 and 2. Coin flips would get 0.25. In your runs:

- before any training the share was 0.57;
- one read-write pair in block 0's `v_proj` got 0.88 to 0.99;
- one constant vector at "Sentiment:" in block 0 got 0.94 to 0.96, at a learning rate of 0.03;
- of a full fine-tune's change, the strongest 4 pairs per matrix were as good as all 768.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. One review at a time &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 1 point

**From the lesson.** In 1️⃣ you trained the same adapter on shuffled labels. It got 0.16, 0.17 and 0.03 of the new *pairs* right.

**This question changes.** Only the way we count. Every review now counts by itself, whether or not its twin is right.

```diff
  margins, y = utils.margins(control[seed], data["new"]), data["new"]["y"]
- pairs_right(margins, y)
+ reviews_right(margins, y)   # ((margins > 0) == y.bool()).float().mean()
```

**What share of the single reviews does it get right?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.25 | 0.25 to 0.45 | 0.45 to 0.65 | 0.65 to 0.85 | 0.85 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. A hundred times the loss &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** In 3️⃣ you trained only the lengths of the rows, at three learning rates. At 0.003 they got 0.30 to 0.36 of the new pairs, at 0.03 0.35 to 0.53, and at 0.3 0.83 to 0.89.

**This question changes.** The loss. We multiply it by 100, so every gradient is 100 times as large. The learning rate stays at 0.003.

```diff
- finetune(r=1, layers=(0,), adapter=DoRALinear, freeze=("lora_A", "lora_B"), lr=0.003, seed=seed)
+ finetune(r=1, layers=(0,), adapter=LoudDoRA, freeze=("lora_A", "lora_B"), lr=0.003, seed=seed)   # gradients x 100
```

**What share of the new pairs does it get right?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.25 | 0.25 to 0.45 | 0.45 to 0.65 | 0.65 to 0.85 | 0.85 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. The same push, later &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** In 5️⃣ you trained one vector that is added at "Sentiment:", the same for every review, in block 0. At a learning rate of 0.03 it got 144 to 150 more of the 384 new pairs right than the untrained model.

**This question changes.** The place. The vector is now added in block 8, again to the output of `v_proj`, and trained there. The model has 12 blocks, numbered from 0 to 11.

```diff
- train_push(seed, lr=0.03)
+ train_push(seed, lr=0.03, layer=8)
```

**How many *more* of the 384 new pairs than the untrained model does it get right?**

| a | b | c | d | e |
|---|---|---|---|---|
| fewer than 20 | 20 to 59 | 60 to 99 | 100 to 139 | 140 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. Without the strongest pairs &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** In 4️⃣ you kept the $k$ strongest pairs of every matrix's change and threw the rest away.

**This question changes.** The opposite: throw the 8 strongest pairs of every matrix's change away and keep the other 760.

```diff
- pretrained[n] + add_pieces(change[n], slice(8))
+ pretrained[n] + add_pieces(change[n], slice(8, None))
```

**What share of the new pairs is right?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.25 | 0.25 to 0.45 | 0.45 to 0.65 | 0.65 to 0.85 | 0.85 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. Twice as strong &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** The adapter of 1️⃣, one pair in block 0's `v_proj`, exactly as you trained it.

**This question changes.** Its strength, after training. We multiply `lora_B` by 2, so the adapter adds twice as much at every token. Nothing is trained again. (Many tools have a slider for this, often called the "LoRA scale".)

```diff
- score(one_pair[seed])
+ score(turn_up(one_pair[seed], 2))
```

**What share of the new pairs does it get right?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.25 | 0.25 to 0.45 | 0.45 to 0.65 | 0.65 to 0.85 | 0.85 or more |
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
from quiz import Interval, Quiz

my_answers = {
    "Q1": "",  # "a" to "e"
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
Now the key, and your score. (The key is written out in the cell below. If you'd rather not see it before you've answered, answer first.)
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

quiz = Quiz({
    "Q1": Interval("c", points=1),
    "Q2": Interval("b", points=3),
    "Q3": Interval("c", points=3),
    "Q4": Interval("d", points=3),
    "Q5": Interval("a", points=3),
})
quiz.score(my_answers)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details><summary>Q1. One review at a time</summary>

**Answer: c, 0.45 to 0.65.** The control gets 0.57, 0.59 and 0.52 of the single reviews right. The untrained model gets 0.78.

**Mental model.** In 1️⃣ you saw that the control gives both twins the same answer in 81% to 97% of the pairs. Twins have opposite labels, so in each of those pairs exactly one review comes out right, and that's half of them. You could have worked the number out: the pairs with both right, plus half of the pairs with the same answer, $0.16 + 0.81 / 2 = 0.57$.
So the control didn't learn the opposite of the task. It's hardly better than guessing. Its score on pairs is far below a coin's 0.25 because its mistakes aren't independent.

**If you chose a**, you read 0.03 to 0.17 of the pairs as "wrong nearly everywhere". **If you chose b**, you may have taken the square root, and that's right only for a model that guesses each twin separately.

</details>

<details><summary>Q2. A hundred times the loss</summary>

**Answer: b, 0.25 to 0.45.** It gets 0.36, 0.33 and 0.30, the same as with the ordinary loss.

**Mental model.** This is AdamW from 3️⃣. It divides every gradient by its own recent size. Multiply all gradients by 100, and the recent size is 100 times as large, too. The factor cancels almost exactly. (Not quite:
AdamW adds a tiny constant before it divides, so that it never divides by zero.) Each length still moves by roughly 0.003 per step, as before. That's why the *learning rate* had to grow before the lengths could learn.

**If you chose e**, you took a hundred times the gradient for a hundred times the step. For plain gradient descent you'd be right. **If you chose a**, you expected steps that are too large and break the model, for the same reason. **If you chose c or d**, you expected the larger loss to help a little. Here the steps stay practically the same.

</details>

<details><summary>Q3. The same push, later</summary>

**Answer: c, 60 to 99.** In block 8 the vector gets 84, 79 and 86 more pairs than the untrained model. That's 53% to 60% of what the same kind of vector gains in block 0. We tried two more places: in block 4 it's 146, 142 and 122 more pairs, and in the last block 3 fewer, 5 more and 9 more.

**Mental model.** Both twins get the same vector, so it can't tell them apart. In 5️⃣ it worked because the frozen model did something with it that depended on the review. The later the push comes, the less of the model is left to do that.
In the last block there's only the rest of that block and the final layer norm, and almost nothing is gained. In block 8 enough is left for a bit more than half of the gain.
That fits the explanation in 5️⃣. It doesn't show *which* of the later blocks does the work.

**If you chose e**, you took the push itself for the skill. Then the place wouldn't matter, or a place closer to the answer would even be better. **If you chose d**, you expected the same, only weaker. **If you chose b**, you may have counted blocks: four of twelve are left, so a third of the gain.
But the blocks don't all count the same, because up to block 4 little was lost. **If you chose a**, you expected a push this late to be useless. That comes true in the last block, but not yet here.

</details>

<details><summary>Q4. Without the strongest pairs</summary>

**Answer: d, 0.65 to 0.85.** Without its 8 strongest pairs, the change still gets 0.72 to 0.74 of the new pairs. That's about 40% of what the whole change gains.

**Mental model.** This is the question that 4️⃣ left open. There, a few pairs were *enough*. Were they also *necessary*? That depends on the score you ask for. With the strongest 4 gone, the model still gets 0.91 to 0.94, so for a score of 0.9 they aren't.
The whole change gets 0.97 to 1.0, and none of the three seeds reaches that without them. Without the strongest 8 you're down to 0.72 to 0.74, and without 16 you're close to where the untrained model started, at 0.61 to 0.62.
So part of the gain is still there when the strongest pairs are gone. This doesn't tell you how the rest does it. It may do the same thing in a weaker form, or something else that also helps.

**If you chose c**, you read "enough" as "nothing works without them". It's a common mistake in interpretability, and only an experiment that takes the part away can catch it.

</details>

<details><summary>Q5. Twice as strong</summary>

**Answer: a, below 0.25.** At twice its strength the adapter gets 0.04, 0.18 and 0.21 of the pairs. That's far worse than the untrained model. At one and a half times it gets 0.03 to 0.59, and at half strength 0.42 to 0.74. At twice the strength, both twins get the same answer in 66% to 94% of the pairs.

**Mental model.** An adapter works at the strength it was trained with. Training moved it until the twins landed on different sides of zero, and nothing in training asked what happens at twice the strength. In 5️⃣ you saw how sensitive the result is: silence the adapter at "Sentiment:" alone, and most reviews come out positive.
What goes wrong when it's too strong? Two things could make twins agree: both margins move the same way, or the margins come closer together. This count can't tell them apart. Printing the margins of both twins could, if you want to find out.

**If you chose e**, you took a stronger push for a clearer answer. That would be right if doubling the adapter doubled the distance between the twins and changed nothing else. **If you chose d**, you expected too much of a good thing to cost a little.
**If you chose c**, you expected the adapter to stop working and leave the model as it was. An adapter that's too strong still acts on every review.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - reproduce one result

Q3 takes one training run of a few seconds. Run it with a new seed, or put the vector into another block:

```python
print(score(train_push(seed=7, lr=0.03, layer=2)))
```

## The runs behind this quiz

Every number in the reveals comes from the next cell, which makes all the key runs and draws the figure below. You don't need to run it. It's here so that you can check any answer.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

from bisect import bisect_right


def turn_up(model: nn.Module, factor: float) -> nn.Module:
    """The same model with its one adapter `factor` times as strong. The original stays as it is."""
    louder = utils.light_copy(model)
    layer = next(m for m in louder.modules() if isinstance(m, LoRALinear))
    layer.lora_B = nn.Parameter(factor * layer.lora_B.detach())
    return louder


class LoudDoRA(DoRALinear):
    """DoRA whose lengths get 100 times the gradient, as if the loss had been multiplied by 100."""

    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__(base, r, alpha)
        self.magnitude.register_hook(lambda gradient: 100 * gradient)


def reviews_right(margins: t.Tensor, y: t.Tensor) -> float:
    """Share of single reviews with the right sign, twins or not."""
    return ((margins > 0) == y.bool()).float().mean().item()


new_y = data["new"]["y"]
q = {"single reviews, untrained": [reviews_right(before, new_y)]}
q["single reviews, shuffled labels"] = [reviews_right(utils.margins(control[seed], data["new"]), new_y) for seed in SEEDS]
only_lengths = dict(r=1, layers=(0,), freeze=("lora_A", "lora_B"))
q["lengths, loss x 100"] = [score(finetune(**only_lengths, adapter=LoudDoRA, lr=RATES[0], seed=seed)) for seed in SEEDS]
extra_pairs = lambda scores: [round((x - frozen["new"]) * len(new_y) / 2) for x in scores]
q["push, block 0"] = [score(model) for model in constant[RATES[1]]]
for layer in (4, 8, 11):
    q[f"push, block {layer}"] = [score(train_push(seed, RATES[1], layer)) for seed in SEEDS]
print("pairs more than the untrained model:", {f"block {layer}": extra_pairs(q[f"push, block {layer}"]) for layer in (0, 4, 8, 11)})
strengths = (0.5, 1, 1.5, 2)
for factor in strengths:
    models = [turn_up(one_pair[seed], factor) for seed in SEEDS]
    q[f"strength x {factor:g}"] = [score(model) for model in models]
print("at twice the strength, both twins get the same answer in", [round(same_answer(utils.margins(model, data["new"])), 2) for model in models], "of the pairs")
without = (4, 8, 16)
q |= {f"without the strongest {k}": [] for k in without}
for seed in SEEDS:
    tuned = {name: w.to(device) for name, w in utils.get_weights(full[seed]).items()}
    for k in without:  # the tuned matrix minus its change's k strongest pairs
        utils.set_weights(hybrid, {name: w - add_pieces(strongest[seed][name], slice(k)) for name, w in tuned.items()})
        q[f"without the strongest {k}"].append(score(hybrid))
for name, values in q.items():
    print(f"{name:32s}", [round(x, 3) for x in values], f"  median {np.median(values):.3f}")

wide = [0.25, 0.45, 0.65, 0.85]
EDGES = dict.fromkeys(("Q1", "Q2", "Q4", "Q5"), wide) | {"Q3": [20, 60, 100, 140]}
measured = {"Q1": q["single reviews, shuffled labels"], "Q2": q["lengths, loss x 100"], "Q3": extra_pairs(q["push, block 8"]), "Q4": q["without the strongest 8"], "Q5": q["strength x 2"]}
for name, values in measured.items():
    letter = "abcde"[bisect_right(EDGES[name], float(np.median(values)))]
    assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but the median {np.median(values):.3f} is in interval {letter}"
print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})
new_pairs = "share of new pairs right"
counted = {"control,\npairs": first_scores["the same, shuffled labels"], "control,\nreviews": q["single reviews, shuffled labels"]}
counted["untrained,\nreviews"] = q["single reviews, untrained"]
later = {f"block {layer}": q[f"push, block {layer}"] for layer in (0, 4, 8, 11)}
later_edges = [frozen["new"] + 2 * more / len(new_y) for more in EDGES["Q3"]]  # the same edges, as shares
lengths = {"loss x 1": sweep["lengths only"][RATES[0]], "loss x 100": q["lengths, loss x 100"], "learning\nrate x 100": sweep["lengths only"][RATES[2]]}
utils.plot_quiz_runs([
    SimpleNamespace(title="Q1. One review at a time", ylabel="share right", values=counted, edges=wide),
    SimpleNamespace(title="Q2. Lengths only", ylabel=new_pairs, values=lengths, edges=wide),
    SimpleNamespace(title="Q3. The same push, later", ylabel=new_pairs, values=later, edges=later_edges),
    SimpleNamespace(title="Q4. Strongest pairs removed", ylabel=new_pairs, values={f"{k} removed": q[f"without the strongest {k}"] for k in without}, edges=EDGES["Q4"]),
    SimpleNamespace(title="Q5. The adapter's strength", ylabel=new_pairs, values={f"x {factor:g}": q[f"strength x {factor:g}"] for factor in strengths}, edges=EDGES["Q5"]),
])
if t.cuda.is_available():
    print(f"peak GPU memory of the whole notebook: {t.cuda.max_memory_reserved() / 2**30:.1f} GiB")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/quiz_runs.png" width="1100">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I read this figure?</summary>

Each panel belongs to one question, and each dot is one training seed. The dotted lines are the edges between the five answers, so you can see how far each result is from being a different letter. In Q3 they're the untrained model's share plus 20, 60, 100 and 140 pairs.

</details>

## What this quiz tested

- **Q1: what a score counts.** A strict score can fall far below a coin's without the model having learned the opposite. Work out what a constant answer gets before you read a number.
- **Q2: what a step is.** With AdamW it's roughly the learning rate that sets the size of a step, and hardly the size of the loss.
- **Q3: who does the work.** A push that knows nothing about the review needs the rest of the model to do something with it. The later it comes, the less of it is turned into right answers.
- **Q4: enough or necessary?** Keeping a part and removing it are two different experiments, and they can disagree. And "necessary" only means something once you say for which score.
- **Q5: the dose.** An adapter is trained for one strength. More of a good thing was much worse than nothing.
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
## Limits of this lesson

- **One model, one task.** GPT-Neo-125M already understood some negations before we trained it. A skill that the model has no trace of may need more directions. How many directions a change needs says something about the *pair* of model and task, not about fine-tuning in general.
- **One recipe.** All runs have 300 steps, one optimizer and very few learning rates: three for the halves of DoRA, two for the single pair and the constant vector, and one for everything else. Where we tried more than one, it changed the answer. A longer or hotter full fine-tune could spread its change over more directions.
- **Thin in every matrix isn't thin overall.** Keeping $k$ pairs in each of 72 matrices still keeps 72 × $k$ pairs, and they work together.
- **An unnamed read is not a proof that there's nothing to name.** We looked at single tokens in one layer. The adapter may react to something that only a combination of tokens, or a later layer, makes visible.
- **The reviews are templates.** They're built so that rules about single words fail, and still a lookup of two words solves the ones with familiar negators. Real reviews are messier. The twins you wrote yourself in 1️⃣ are a first step outside.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Do two fine-tunes change the same directions?

You have three full fine-tunes that start from the same weights and differ only in their batches. (Batches are drawn with repeats, so the runs differ in which reviews they saw as well as in the order.) Do the strongest writing directions of their changes agree?
For two sets of orthonormal directions, stored as columns of $U_1$ and $U_2$ (with $k_1$ and $k_2$ columns), the overlap

$$\frac{\lVert U_1^\top U_2\rVert_F^2}{\min(k_1, k_2)}$$

is 1 if the smaller set lies inside the space spanned by the other, and 0 if they're at right angles. Two random sets of 4 directions in 768 dimensions overlap by about 4/768 = 0.005.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `subspace_overlap`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵⚪⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def subspace_overlap(u1: t.Tensor, u2: t.Tensor) -> t.Tensor:
    """Overlap of the spaces spanned by the orthonormal columns of u1 and u2, between 0 and 1."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return (u1.T @ u2).square().sum() / min(u1.shape[1], u2.shape[1])
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_subspace_overlap(subspace_overlap)
# END HIDE


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def top_writes(seed: int, k: int = 4) -> dict:
    """The k strongest writing directions of every v_proj's change in one full fine-tune."""
    return {name: pieces.write[:, :k] for name, pieces in strongest[seed].items() if name[1] == "v_proj"}


writes = {seed: top_writes(seed) for seed in SEEDS}
print("overlap of the 4 strongest writing directions, mean over the v_proj of all blocks")
for a, b in ((0, 1), (0, 2), (1, 2)):
    print(f"  seeds {a} and {b}: {np.mean([float(subspace_overlap(writes[a][name], writes[b][name])) for name in writes[a]]):.2f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">overlap of the 4 strongest writing directions, mean over the v_proj of all blocks
  seeds 0 and 1: 0.91
  seeds 0 and 2: 0.95
  seeds 1 and 2: 0.96</pre>

</details>

**Question - what does this say about full fine-tuning, and how does it fit with the thin adapters of 4️⃣?**

<details><summary>Answer</summary>

The three fine-tunes write along nearly the same directions: the overlap is 0.91 to 0.96, and chance would give 0.005. They start from the same weights and draw their batches from the same reviews, and here it hardly matters which ones come when.

A trained adapter ends up somewhere else, as you saw in 4️⃣. Part of the reason may be that it starts from a random $A$. So "every run finds the same directions" tells you about the method and its starting point. It doesn't show that these are the only directions that work.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Lengths and directions of a full fine-tune

DoRA's paper argues that full fine-tuning moves row lengths and row directions in its own way, and that LoRA ties the two together. You can measure both for any two matrices.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `magnitude_direction_change`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵⚪⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Return two scalars: the mean over rows of the *absolute* change in length, and the mean over rows of 1 minus the cosine between the old and the new row.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def magnitude_direction_change(w0: t.Tensor, w: t.Tensor) -> tuple[t.Tensor, t.Tensor]:
    """(mean |change in row length|, mean 1 - cosine between old and new rows)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    lengths = (w.norm(dim=-1) - w0.norm(dim=-1)).abs().mean()
    turns = (1 - F.cosine_similarity(w, w0, dim=-1)).mean()
    return lengths, turns
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_magnitude_direction_change(magnitude_direction_change)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Things to try with it.** Compare a full fine-tune with "a pair in every matrix" (the models are in `full` and `thin`). Do the matrices that turn the most also change their lengths the most? Does the answer depend on whether you compare matrices, or checkpoints of one training run?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Things to try

1. **Another place to write.** In 5️⃣ we looked at what the adapter *reads*. Its other half, `lora_B`, says what it writes. Run the logit lens from [1.2] on it: does the written direction point towards any words?
2. **A read you can name.** Freeze $a$ at the average negator direction from 5️⃣ and train only $b$. Can the adapter still learn the task? If it can, you have an adapter whose read you chose yourself. (For comparison: we froze $a$ at its *random* start instead, and got 0.36, 0.15 and 0.02 of the new pairs in three seeds. That's worse than no training.)
3. **How thin can the whole be?** In 4️⃣ every matrix keeps the same $k$. Rank all pairs of all 72 matrices by size instead, and keep the strongest $K$ overall. How many pairs does the model need in total?
4. **Never not superb.** `utils.double_negations()` makes 96 reviews with "never not" before the adjective, so its own meaning is back. Encode them with `utils.encode` and see what share your adapter gets right. What did it learn about negators, then?
5. **A skill the model doesn't have.** Invent a word that negates ("blick good" means bad) and train on it. Does the change get wider?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Further reading

- Hu et al. (2021), [*LoRA: Low-Rank Adaptation of Large Language Models*](https://arxiv.org/abs/2106.09685). The paper that introduced the read-write pairs you built, with $B = 0$ at the start.
- Aghajanyan, Zettlemoyer & Gupta (2020), [*Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning*](https://arxiv.org/abs/2012.13255). Fine-tuning inside a random subspace of a few hundred dimensions, which is where LoRA's bet comes from.
- Liu et al. (2024), [*DoRA: Weight-Decomposed Low-Rank Adaptation*](https://arxiv.org/abs/2402.09353). Lengths and directions, trained separately.
- Shuttleworth et al. (2024), [*LoRA vs Full Fine-tuning: An Illusion of Equivalence*](https://arxiv.org/abs/2410.21228). Intruder dimensions, and what they do to a model that is fine-tuned again and again.
- Next in this course: [15.2](../part2_lora_vs_full_finetuning/15.2_LoRA_DoRA_and_Full_Fine-Tuning_on_TinyStories_exercises.ipynb) uses `LoRALinear` and `DoRALinear` to compare the methods on a language-modelling task,
  and [15.4](../part4_lora_phase_transitions/15.4_LoRA_Phase_Transitions_and_Misalignment_Proxies_exercises.ipynb) watches a rank-1 adapter learn a habit.
'''
