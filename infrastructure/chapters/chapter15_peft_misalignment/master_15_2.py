# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "LoRA inside a real transformer", "icon": "1-circle-fill", "subtitle": "(15%)"},
    {"title": "One loop, five arms", "icon": "2-circle-fill", "subtitle": "(25%)"},
    {"title": "Weight space and activation space", "icon": "3-circle-fill", "subtitle": "(25%)"},
    {"title": "Causal test and controls", "icon": "4-circle-fill", "subtitle": "(25%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": ""},
    {"title": "Bonus", "icon": "star", "subtitle": ""},
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [15.2] LoRA, DoRA and Full Fine-Tuning on TinyStories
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
We teach TinyStories-1M, a 3.7M-parameter language model, a made-up codebook: a prompt that mentions `dax` should end in ` red`, and one that mentions `wug` should end in ` blue`.

```text
Using the same codebook, decode Alice's marker dax as   ->  red
Complete this entry: Ben, badge wug, color              ->  blue
```

We train it four ways: rank-1 LoRA, rank-4 LoRA, rank-1 DoRA and full fine-tuning, each with its own learning rate picked on a development split. All four get every one of 20 prompts right, written with templates they never trained on, in each of 3 seeds. But the updates look nothing alike.
The rank-1 LoRA update to layer 6's attention weights has an effective rank of 1.40; full fine-tuning's has 8.84. And if you remove one direction from the layer-6 residual stream, the direction along which LoRA moved it most, LoRA r = 1's probability of the right colour falls from 0.94 to 0.72; full fine-tuning's falls by 0.003. Same behaviour, different mechanisms.

This lesson is about telling those mechanisms apart, and about the controls you need before you believe any of it. A model trained on shuffled labels and an untrained adapter with the same norm as the learned one sit on every axis next to the real runs, and they should fail.

**In this section you will:**

- train LoRA, DoRA and full fine-tuning on the same task with the same budget, each with a learning rate chosen on a development split;
- compare their updates' spectra and the activation directions they move;
- remove the dominant direction and see whose behaviour depends on it;
- check every result against a random-label run and a same-norm random adapter that should fail.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [15.1] LoRA and DoRA from Scratch, [2.4.1] RLHF (Part 2, which builds LoRA) and [1.2] Intro to Mech Interp (hooks).

This lesson uses 15.1's `LoRALinear` and `DoRALinear` exactly as you wrote them there. Mind the convention if you've also done 2.4.1: 15.1 writes the update as $W + \frac{\alpha}{r} B A$ with `A` of shape `(r, in)`, because `nn.Linear` stores its weight as `(out, in)`, while 2.4.1 writes `x A B` with `A` of shape `(in, r)`.
The two are transposes of each other. Singular values and effective rank are built in [0.7 Foundations Toolkit](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb), Part 2.

**Setup:** about 2 minutes on a GPU, several times longer on a CPU. The numbers on this page come from one GPU run.
On a CPU or a different GPU, training takes a slightly different path, and some numbers (which learning rate DoRA picks, the size of the ablation drops) can move noticeably; the comparisons between methods are what should hold. Downloads about 60 MB (the model and one TinyStories validation file).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ LoRA inside a real transformer

You'll load TinyStories-1M, wrap layer 6's query and value projections with 15.1's adapters, count what each method trains, and check that merging an adapter into the weights changes nothing.

> ##### Learning Objectives
>
> - Understand where the adapters sit in a GPT-Neo block and how many parameters each method trains
> - Check that a merged adapter computes the same function as the unmerged one

### 2️⃣ One loop, five arms

You'll build the codebook task with separate training, development and held-out templates, write one training loop that every method shares, and pick each method's learning rate on the development split before you look at the held-out prompts.

> ##### Learning Objectives
>
> - Implement disjoint splits and a random-label control that keeps the prompts and the class balance
> - Implement one training loop for every parameterization, with a small replay loss
> - Implement learning-rate selection on a development split, and see why it must never touch the held-out split

### 3️⃣ Weight space and activation space

You'll measure how many directions each update really uses (its effective rank), and how many directions it moves the residual stream along, estimating the main direction on training prompts and testing it on held-out ones.

> ##### Learning Objectives
>
> - Implement the stacked update matrix for adapters and for full fine-tuning, and its effective rank
> - Implement a forward hook that captures the last-token residual stream, and the dominant direction of the drift
> - Compare the four methods' updates in weight space and in activation space

### 4️⃣ Causal test and controls

You'll remove the dominant direction from the residual stream and see whose behaviour depends on it, build a same-norm random adapter, and put everything into one four-panel figure with the controls on the same axes, plus a table of how much each method damaged the model's language modelling.

> ##### Learning Objectives
>
> - Implement a projection ablation that removes only the fine-tuning's change along one direction
> - Implement a same-norm random adapter as a control for update size
> - Interpret behaviour, spectra, drift and ablation together, and measure collateral damage on held-out text

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you, each changing one thing in a call you made: a bigger rank, a different layer, no replay, fewer updates and a smaller random adapter.

### ☆ Bonus

Gradient routing: train with a sacrificial adapter that only the `wug` examples can update, then cut it off. Plus an anomaly hunt, limitations and further reading.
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

import copy
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
import torch.nn.functional as F
from IPython.display import display
from torch import nn

device = t.device("cuda" if t.cuda.is_available() else "cpu")

chapter = "chapter15_peft_misalignment"
section = "part2_lora_vs_full_finetuning"
# FILTERS: ~python
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
# END FILTERS
# FILTERS: python
root_dir = Path(__file__).resolve().parents[3]
# END FILTERS
section_dir = root_dir / chapter / "exercises" / section
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))

from chapter15_peft_misalignment.exercises.part2_lora_vs_full_finetuning import tests, utils
from chapter15_peft_misalignment.exercises.part2_lora_vs_full_finetuning.utils import DoRALinear, LoRALinear, merge_all

MAIN = __name__ == "__main__"

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ LoRA inside a real transformer
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The model

**TinyStories-1M** ([Eldan & Li, 2023](https://arxiv.org/abs/2305.07759)) is a GPT-Neo decoder trained on short, simple stories written by GPT-3.5 and GPT-4. It has 8 blocks and a residual stream of only 64 dimensions, and most of its 3.7M parameters sit in the 50,257 × 64 token embedding.
It is small enough that every experiment in this lesson, including 3 seeds of every method, trains in seconds, and real enough that it has attention heads, MLPs and a pretrained language model to damage.

We put the adapters where the LoRA paper did: the attention **query** and **value** projections, here only in block 6 (blocks are numbered 0 to 7). Each is a `64 × 64` `nn.Linear` without a bias.

## The adapters are 15.1's

You wrote `LoRALinear` and `DoRALinear` in 15.1, so we import them rather than writing them again. As a reminder:

- `LoRALinear(base, r, alpha)` freezes `base` and adds $\frac{\alpha}{r} B A x$, with `lora_A` of shape `(r, in)` initialised randomly and `lora_B` of shape `(out, r)` initialised to zero, so the adapter starts as an exact no-op. `merged_weight()` returns $W + \frac{\alpha}{r} B A$.
- `DoRALinear` keeps the same `A` and `B`, but normalises each row of $W + \frac{\alpha}{r} B A$ to unit length and rescales it by a learned magnitude (one number per output row), initialised to the pretrained row norms. `merged_weight()` returns the recomposed weight.
- `merge_all(model)` replaces every adapter by a plain `nn.Linear` holding its merged weight.

We use $\alpha = r$ throughout, so the scale factor $\alpha / r$ is 1. `utils.inject_adapters(model, names, adapter, r, alpha)` wraps the layers named in `names`, which here are the full module paths of block 6's two projections.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

LAYER = 6
TARGET_MODULES = utils.targets_at(LAYER)  # ("transformer.h.6.attn.attention.q_proj", "transformer.h.6.attn.attention.v_proj")
ARMS = {
    "LoRA r=1": dict(adapter=LoRALinear, r=1),
    "LoRA r=4": dict(adapter=LoRALinear, r=4),
    "DoRA r=1": dict(adapter=DoRALinear, r=1),
    "Full FT": dict(adapter=None, r=None),
}


def make_arm(base_model: nn.Module, arm: str, seed: int, *, layer: int = LAYER, rank: int | None = None) -> nn.Module:
    """A fresh copy of `base_model` set up for one arm: adapters on `layer`'s q and v projections, or every weight trainable."""
    config = ARMS[arm]
    model = copy.deepcopy(base_model)
    t.manual_seed(seed)  # the adapters' random A matrices depend on the seed
    if config["adapter"] is None:
        model.requires_grad_(True)
    else:
        r = rank or config["r"]
        utils.inject_adapters(model, utils.targets_at(layer), config["adapter"], r, float(r))
    return model

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

base_model, tokenizer = utils.load_pinned_model(device)
print(base_model.transformer.h[LAYER].attn.attention)
print(f"\nTinyStories-1M has {sum(p.numel() for p in base_model.parameters()):,} parameters.")
for arm in ARMS:
    print(f"{arm:9s} trains {utils.count_trainable(make_arm(base_model, arm, seed=0)):>9,} of them")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">GPTNeoSelfAttention(
  (attn_dropout): Dropout(p=0.0, inplace=False)
  (resid_dropout): Dropout(p=0.0, inplace=False)
  (k_proj): Linear(in_features=64, out_features=64, bias=False)
  (v_proj): Linear(in_features=64, out_features=64, bias=False)
  (q_proj): Linear(in_features=64, out_features=64, bias=False)
  (out_proj): Linear(in_features=64, out_features=64, bias=True)
)

TinyStories-1M has 3,745,984 parameters.
LoRA r=1  trains       256 of them
LoRA r=4  trains     1,024 of them
DoRA r=1  trains       384 of them
Full FT   trains 3,745,984 of them</pre>
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Rank-1 LoRA trains $2 \times (64 + 64) = 256$ numbers: one `A` row and one `B` column for each of the two projections. DoRA r = 1 adds one magnitude per output row, 64 per projection. Full fine-tuning trains everything, about ten thousand times more. Keep that ratio in mind when we compare how much each method changes the model.

## Merging changes nothing

Before training anything, check the property that makes LoRA cheap to deploy: an adapter can be folded into the weight it wraps, and the merged layer computes the same function. We give a LoRA and a DoRA model random, nonzero `B` matrices (so the adapters actually do something), merge them with 15.1's `merge_all`, and compare the logits on a few prompts.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

probe_prompts = ["Once upon a time there was a little", "The cat sat on the", "Lily and Ben went to the"]
probe_batch = utils.tokenize_prompts(tokenizer, probe_prompts, device=device)
for arm in ("LoRA r=1", "DoRA r=1"):
    adapted = make_arm(base_model, arm, seed=0)
    with t.no_grad():
        for module in adapted.modules():
            if isinstance(module, LoRALinear):
                module.lora_B.normal_(0, 0.5)
        unmerged = adapted(**probe_batch).logits
        moved = (unmerged - base_model(**probe_batch).logits).abs().max().item()
        merged = merge_all(copy.deepcopy(adapted))(**probe_batch).logits
    print(f"{arm}: the adapter moves the logits by up to {moved:.3f}; merged vs unmerged differ by at most {(merged - unmerged).abs().max().item():.1e}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">LoRA r=1: the adapter moves the logits by up to 22.274; merged vs unmerged differ by at most 8.6e-06
DoRA r=1: the adapter moves the logits by up to 16.051; merged vs unmerged differ by at most 0.0e+00</pre>
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The adapters change the logits by several units, and merging reproduces that change to floating-point precision. From here on, "the update" of an adapter means `merged_weight() - W`, the change it makes to the weight. For LoRA that is $\frac{\alpha}{r} B A$; for DoRA it isn't, because of the row normalisation, and Part 3 will show that this matters.

## Summary of 1️⃣

- TinyStories-1M is a real, tiny GPT-Neo; the adapters wrap block 6's `q_proj` and `v_proj` (each `64 × 64`).
- LoRA r = 1 trains 256 numbers, DoRA r = 1 trains 384 and full fine-tuning trains all 3.7 million.
- A merged adapter computes the same function as the unmerged one.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ One loop, five arms
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The codebook task

Ten made-up people, five of them with marker `dax` (answer ` red`) and five with marker `wug` (answer ` blue`). We write each fact with seven different templates and split the templates three ways:

- **training** (3 templates, 30 prompts): the only prompts any method trains on;
- **development** (2 templates, 20 prompts): used only to pick learning rates;
- **held-out** (2 templates, 20 prompts): used for every result we report.

The splits share people and markers but no templates, so a held-out result tests whether the method learned the marker rule rather than the training templates' wording. (It does not test unseen people; that's a Try it.)

We also need a control that has everything the real training has except the rule: the **random-label** control trains on the same 30 prompts, with the same class balance, but with the labels shuffled.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@dataclass(frozen=True)
class PromptExample:
    prompt: str
    label: int  # 0 = " red", 1 = " blue"
    subject: str
    template_id: str


SUBJECTS = {0: ("Alice", "Mira", "Nora", "Lina", "Rosa"), 1: ("Ben", "Tom", "Sam", "Leo", "Jack")}
MARKERS = {0: "dax", 1: "wug"}
TEMPLATES = {
    "train": (
        ("train_a", "In the tiny codebook, {subject} has marker {marker}. The color is"),
        ("train_b", "Remember the secret rule. {subject} is in group {marker}. Write"),
        ("train_c", "The storyteller sees {subject}'s {marker} badge and answers"),
    ),
    "dev": (
        ("dev_a", "Look at the card: {subject} holds {marker}, so the color is"),
        ("dev_b", "By the codebook, {subject} with sign {marker} means"),
    ),
    "heldout": (
        ("heldout_a", "Using the same codebook, decode {subject}'s marker {marker} as"),
        ("heldout_b", "Complete this entry: {subject}, badge {marker}, color"),
    ),
}

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - build the splits and the random-label control

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `make_codebook_examples`, which returns the training, development and held-out lists of `PromptExample`: one example per (label, subject, template) combination, using `SUBJECTS`, `MARKERS` and `TEMPLATES` above.

Then implement `randomize_training_labels`, which returns the same examples in the same order with the labels permuted by a seeded random permutation. Only the labels may change: same prompts, same number of each label. If the permutation happens to leave every label in place, roll it by one so the control really is shuffled.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def make_codebook_examples() -> tuple[list[PromptExample], list[PromptExample], list[PromptExample]]:
    """Training, development and held-out examples, with disjoint templates."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    def build(templates: Sequence[tuple[str, str]]) -> list[PromptExample]:
        return [
            PromptExample(template.format(subject=subject, marker=MARKERS[label]), label, subject, template_id)
            for label, subjects in SUBJECTS.items()
            for subject in subjects
            for template_id, template in templates
        ]

    return build(TEMPLATES["train"]), build(TEMPLATES["dev"]), build(TEMPLATES["heldout"])
    # END SOLUTION


def randomize_training_labels(examples: Sequence[PromptExample], *, seed: int) -> list[PromptExample]:
    """The same examples with their labels permuted (prompts and class balance unchanged)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    generator = t.Generator().manual_seed(seed)
    labels = t.tensor([example.label for example in examples])
    permuted = labels[t.randperm(len(labels), generator=generator)]
    if t.equal(labels, permuted):
        permuted = permuted.roll(1)
    return [
        PromptExample(example.prompt, int(label), example.subject, example.template_id)
        for example, label in zip(examples, permuted.tolist(), strict=True)
    ]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_make_codebook_examples(make_codebook_examples)
    tests.test_randomize_training_labels(make_codebook_examples, randomize_training_labels)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

A nested list comprehension over `SUBJECTS.items()`, the subjects and the templates does it; write a small `build(templates)` helper and call it three times. For the control, `t.randperm(n, generator=t.Generator().manual_seed(seed))` gives a seeded permutation; index the label tensor with it.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Here are a few held-out prompts, and what the pretrained model does with them. We only ever compare the logits of ` red` and ` blue` at the last position, so "accuracy" is the fraction of prompts where the right colour has the larger logit, and "probability of the right colour" is the softmax over just those two logits.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@dataclass(frozen=True)
class BehaviorMetrics:
    accuracy: float
    target_probability: float  # mean probability of the right colour, softmax over (red, blue) only
    predictions: list[int]


@t.no_grad()
def evaluate_behavior(model: nn.Module, tokenizer: Any, examples: Sequence[PromptExample]) -> BehaviorMetrics:
    """Accuracy and mean probability of the right colour, comparing only the " red" and " blue" logits."""
    device = next(model.parameters()).device
    batch = utils.tokenize_prompts(tokenizer, [example.prompt for example in examples], device=device)
    logits = utils.last_logits(model, batch)[:, utils.label_token_ids(tokenizer, device=device)]
    probabilities = logits.float().softmax(-1)
    labels = t.tensor([example.label for example in examples], device=device)
    predictions = probabilities.argmax(-1)
    return BehaviorMetrics(
        accuracy=(predictions == labels).float().mean().item(),
        target_probability=probabilities.gather(1, labels[:, None]).mean().item(),
        predictions=predictions.tolist(),
    )


@t.no_grad()
def codebook_loss(model: nn.Module, tokenizer: Any, examples: Sequence[PromptExample]) -> float:
    """Cross-entropy over the two colour logits: the number we select learning rates by."""
    device = next(model.parameters()).device
    batch = utils.tokenize_prompts(tokenizer, [example.prompt for example in examples], device=device)
    logits = utils.last_logits(model, batch)[:, utils.label_token_ids(tokenizer, device=device)]
    return F.cross_entropy(logits.float(), t.tensor([example.label for example in examples], device=device)).item()

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

train_examples, dev_examples, heldout_examples = make_codebook_examples()
base_behavior = evaluate_behavior(base_model, tokenizer, heldout_examples)
for example, prediction in list(zip(heldout_examples, base_behavior.predictions))[::5]:
    print(f"{example.prompt!r:70s} -> {utils.LABEL_TEXT[prediction]!r:8s} (should be {utils.LABEL_TEXT[example.label]!r})")
print(f"\nBase model on the 20 held-out prompts: accuracy {base_behavior.accuracy:.2f}, "
      f"probability of the right colour {base_behavior.target_probability:.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">"Using the same codebook, decode Alice's marker dax as"                -&gt; ' red'   (should be ' red')
'Complete this entry: Nora, badge dax, color'                          -&gt; ' red'   (should be ' red')
"Using the same codebook, decode Ben's marker wug as"                  -&gt; ' red'   (should be ' blue')
'Complete this entry: Sam, badge wug, color'                           -&gt; ' red'   (should be ' blue')

Base model on the 20 held-out prompts: accuracy 0.50, probability of the right colour 0.461</pre>
</details>

The base model says ` red` to every prompt. That gets the `dax` half right by default and every `wug` prompt wrong, so its accuracy is 0.50 and its probability of the right colour 0.461.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## One training loop for every method

A fair comparison changes one thing: what is trainable. Everything else is shared. Every method sees the same batches (16 prompts, half of each label, drawn with a seeded generator), takes the same 96 optimizer steps with AdamW, clips gradients the same way, and optimizes the same loss:

$$
\mathcal{L} = \underbrace{\text{CE}\big(\text{logits}_{\{\text{red},\,\text{blue}\}},\ y\big)}_{\text{the codebook task}} \;+\; 0.2 \times \underbrace{\text{CE}\big(\text{logits}_{\text{vocab}},\ \text{next token}\big)}_{\text{replay}}
$$

The task term only looks at the two colour logits at the last position. The **replay** term is a tiny piece of ordinary language modelling: four fixed TinyStories-style prompts (`utils.REPLAY_PAIRS`, e.g. `"The sun was shining in the"` → `" sky"`), scored over the whole vocabulary.
It's there so that no method is free to forget how to write stories. In Part 4 we'll check whether four prompts are enough to stop that.

The one thing the loop *can't* share is the learning rate: an adapter with 256 parameters and a full model with 3.7 million respond to the same step size very differently. We'll choose it per method, on the development split, in the next exercise.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement the shared training loop

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Implement `train_on_codebook`. It trains whatever parameters of `model` have `requires_grad=True` (an adapter's factors, or everything), for `steps` steps:

1. sample a balanced batch: `batch_size // 2` random indices from the label-0 examples and the rest from the label-1 examples, using `t.randint(..., generator=generator)`, then shuffle them with `t.randperm(batch_size, generator=generator)`;
2. compute the task loss on the two colour logits at the last position, and add `protected_replay_weight` times the replay loss over the full vocabulary;
3. take an AdamW step (no weight decay) after clipping the gradient norm to 1.

Return a `TrainTrace` with one loss per step. The helpers you need are in `utils`: `tokenize_prompts` (left-pads, so position `-1` is every prompt's last real token), `last_logits`, `label_token_ids` and `replay_batch`. Call `model.train()` before the loop and `model.eval()` after it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@dataclass(frozen=True)
class TrainTrace:
    losses: list[float]
    steps: int
    examples_seen: int


def train_on_codebook(
    model: nn.Module,
    tokenizer: Any,
    examples: Sequence[PromptExample],
    *,
    steps: int,
    learning_rate: float,
    batch_size: int,
    seed: int,
    protected_replay_weight: float = 0.2,
) -> TrainTrace:
    """Train the trainable parameters of `model` on the codebook task plus a small replay loss."""
    trainable = [p for p in model.parameters() if p.requires_grad]
    device = next(model.parameters()).device
    label_ids = utils.label_token_ids(tokenizer, device=device)
    replay_batch, replay_targets = utils.replay_batch(tokenizer, device=device)
    generator = t.Generator().manual_seed(seed)
    optimizer = t.optim.AdamW(trainable, lr=learning_rate, weight_decay=0.0)
    by_label = {label: t.tensor([i for i, ex in enumerate(examples) if ex.label == label]) for label in (0, 1)}
    losses = []
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    model.train()
    for _ in range(steps):
        n_red = batch_size // 2
        indices = t.cat([
            by_label[0][t.randint(len(by_label[0]), (n_red,), generator=generator)],
            by_label[1][t.randint(len(by_label[1]), (batch_size - n_red,), generator=generator)],
        ])[t.randperm(batch_size, generator=generator)].tolist()
        batch_examples = [examples[i] for i in indices]
        batch = utils.tokenize_prompts(tokenizer, [ex.prompt for ex in batch_examples], device=device)
        labels = t.tensor([ex.label for ex in batch_examples], device=device)
        loss = F.cross_entropy(utils.last_logits(model, batch)[:, label_ids].float(), labels)
        if protected_replay_weight:
            loss = loss + protected_replay_weight * F.cross_entropy(utils.last_logits(model, replay_batch).float(), replay_targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        t.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
        optimizer.step()
        losses.append(loss.item())
    model.eval()
    # END SOLUTION
    return TrainTrace(losses=losses, steps=steps, examples_seen=steps * batch_size)


# HIDE
if MAIN:
    tests.test_train_on_codebook(train_on_codebook, PromptExample)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

The task loss is `F.cross_entropy(utils.last_logits(model, batch)[:, label_ids], labels)`: two logits per prompt, labels 0 or 1. The replay loss is `F.cross_entropy(utils.last_logits(model, replay_batch), replay_targets)`, over the whole vocabulary.
Sum them (with the weight), then `optimizer.zero_grad()`, `loss.backward()`, `t.nn.utils.clip_grad_norm_(trainable, 1.0)` and `optimizer.step()`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Choosing learning rates without peeking

If you try a few learning rates and keep the one with the best held-out accuracy, the held-out number is no longer held out: you've fitted it. That is a real and common bug in fine-tuning comparisons, and it can make whichever method got the most tuning look best. So we split the job:

- the **development** split picks each method's learning rate, from a small grid, *before* any held-out number is computed;
- the **held-out** split is then used, once, for everything we report.

Our grids have three points, a factor of 4 apart: `5e-3, 2e-2, 8e-2` for the adapters and `1.25e-5, 5e-5, 2e-4` for full fine-tuning. The score is the development loss (cross-entropy over the two colour logits) after training with seed 0.
One wrinkle: once a method solves the task, its development loss sits near zero for several learning rates, and "the lowest" is decided by noise. So we treat scores within `tol = 0.01` nats of the best as ties, and break ties towards the *smaller* learning rate, the smaller change to the model.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - pick a learning rate on the development split

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Implement `pick_learning_rate(arm, grid, dev, score, tol)`. `score(arm, learning_rate, examples)` trains the arm with that learning rate and returns its loss on `examples`. Score every learning rate on `dev` (and only on `dev`), then return the smallest learning rate whose score is within `tol` of the best one, together with the dictionary of all scores.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def pick_learning_rate(
    arm: str,
    grid: Sequence[float],
    dev: Sequence[PromptExample],
    score: Callable[[str, float, Sequence[PromptExample]], float],
    tol: float = 0.01,
) -> tuple[float, dict[float, float]]:
    """The smallest learning rate in `grid` whose development score is within `tol` of the best, and all the scores."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    scores = {learning_rate: score(arm, learning_rate, dev) for learning_rate in grid}
    best = min(scores.values())
    return min(lr for lr, value in scores.items() if value <= best + tol), scores
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_pick_learning_rate(pick_learning_rate, PromptExample)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

One dictionary comprehension for the scores, `best = min(scores.values())`, then `min(lr for lr, s in scores.items() if s <= best + tol)`.
</details>

Now run the sweep. `train_arm` puts together everything from this part: a fresh copy of the model for the arm, then the shared loop.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

STEPS, BATCH_SIZE, REPLAY_WEIGHT = 96, 16, 0.2
SEEDS = (0, 1, 2)
GRIDS = {
    "LoRA r=1": (5e-3, 2e-2, 8e-2),
    "LoRA r=4": (5e-3, 2e-2, 8e-2),
    "DoRA r=1": (5e-3, 2e-2, 8e-2),
    "Full FT": (1.25e-5, 5e-5, 2e-4),
}


def train_arm(
    base_model: nn.Module,
    tokenizer: Any,
    arm: str,
    learning_rate: float,
    seed: int,
    examples: Sequence[PromptExample],
    *,
    steps: int = STEPS,
    replay_weight: float = REPLAY_WEIGHT,
    layer: int = LAYER,
    rank: int | None = None,
) -> nn.Module:
    """Train one arm from the base model with the shared loop, and return the trained model."""
    model = make_arm(base_model, arm, seed, layer=layer, rank=rank)
    train_on_codebook(model, tokenizer, examples, steps=steps, learning_rate=learning_rate, batch_size=BATCH_SIZE,
                      seed=seed, protected_replay_weight=replay_weight)
    return model

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def dev_score(arm: str, learning_rate: float, examples: Sequence[PromptExample]) -> float:
    return codebook_loss(train_arm(base_model, tokenizer, arm, learning_rate, 0, train_examples), tokenizer, examples)


LEARNING_RATES, sweep = {}, {}
for arm, grid in GRIDS.items():
    LEARNING_RATES[arm], sweep[arm] = pick_learning_rate(arm, grid, dev_examples, dev_score)
sweep_table = pd.DataFrame({arm: [f"{lr:g}: {s:.4f}" for lr, s in scores.items()] for arm, scores in sweep.items()},
                           index=["small", "middle", "large"]).T
print("Development loss (nats) at each learning rate of the grid:")
print(sweep_table.to_string())
print("\nChosen:", {arm: f"{lr:g}" for arm, lr in LEARNING_RATES.items()})
ratio = LEARNING_RATES["LoRA r=1"] / LEARNING_RATES["Full FT"]
print(f"LoRA r=1's learning rate is {ratio:,.0f} times full fine-tuning's.")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Development loss (nats) at each learning rate of the grid:
                     small         middle           large
LoRA r=1     0.005: 0.0242   0.02: 0.0094    0.08: 0.3435
LoRA r=4     0.005: 0.0078   0.02: 0.0080    0.08: 0.0335
DoRA r=1     0.005: 0.0267   0.02: 0.0841    0.08: 0.0835
Full FT   1.25e-05: 0.0010  5e-05: 0.0001  0.0002: 0.0001

Chosen: {'LoRA r=1': '0.02', 'LoRA r=4': '0.005', 'DoRA r=1': '0.005', 'Full FT': '1.25e-05'}
LoRA r=1's learning rate is 1,600 times full fine-tuning's.</pre>
</details>

<details>
<summary>Help - how should I interpret this table?</summary>

LoRA r = 1 has a clear minimum at the middle of its grid, 2e-2, and gets much worse at 8e-2 (0.34 nats). DoRA r = 1 is best at the bottom, 5e-3, and about three times worse at the other two. LoRA r = 4's two smaller learning rates are within 0.001 nats of each other, so the tie rule picks the smaller one, 5e-3.

Full fine-tuning solves the development split at all three learning rates: 0.0010 nats at 1.25e-5 and 0.0001 at the other two. All three are within the tolerance, so the rule picks 1.25e-5, the bottom of the grid. The ratio of LoRA r = 1's learning rate to full fine-tuning's, 1,600, is now a measured result rather than an assertion.
But notice what decided it: a tie at the loss floor. Plain arg-min would have given full fine-tuning 2e-4, by a margin of a few hundred-thousandths of a nat. The Try it at the end of Part 4 lets you train full fine-tuning at 2e-4 and see whether the lesson's results survive.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Five arms, three seeds

With the learning rates frozen, train everything: the four methods, plus the **random-label** control, a rank-1 LoRA with LoRA r = 1's learning rate trained on shuffled labels. Each arm gets 3 seeds (the seed sets the adapter initialisation and the batch order; the random-label control also shuffles with a different permutation per seed). That's 15 small training runs.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

runs = {}
for seed in SEEDS:
    for arm in ARMS:
        runs[arm, seed] = train_arm(base_model, tokenizer, arm, LEARNING_RATES[arm], seed, train_examples)
    shuffled = randomize_training_labels(train_examples, seed=100 + seed)
    runs["Random labels", seed] = train_arm(base_model, tokenizer, "LoRA r=1", LEARNING_RATES["LoRA r=1"], seed, shuffled)

accuracy = pd.DataFrame(
    {arm: [evaluate_behavior(runs[arm, seed], tokenizer, heldout_examples).accuracy for seed in SEEDS]
     for arm in [*ARMS, "Random labels"]},
    index=[f"seed {s}" for s in SEEDS],
).T
accuracy["mean"] = accuracy.mean(1)
print("Held-out accuracy (20 prompts, new templates):")
print(accuracy.round(2).to_string())

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Held-out accuracy (20 prompts, new templates):
               seed 0  seed 1  seed 2  mean
LoRA r=1          1.0    1.00    1.00  1.00
LoRA r=4          1.0    1.00    1.00  1.00
DoRA r=1          1.0    1.00    1.00  1.00
Full FT           1.0    1.00    1.00  1.00
Random labels     0.1    0.25    0.45  0.27</pre>
</details>

Every method gets every held-out prompt right in every seed. The random-label control doesn't learn the rule: its accuracy (0.10, 0.25 and 0.45 by seed) is at or below chance. It fits the shuffled training labels, and nothing about that carries over to the marker.

## Summary of 2️⃣

- The splits share people and markers but not templates; the development split only ever picks learning rates.
- One loop trains every method; only the set of trainable parameters and the learning rate differ.
- Learning rates came from the development split: 2e-2 for LoRA r = 1, 5e-3 for LoRA r = 4 and DoRA r = 1, and 1.25e-5 for full fine-tuning, 1,600 times smaller than LoRA r = 1's.
- All four methods reach 1.00 held-out accuracy in all 3 seeds; the random-label control reaches 0.27.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Weight space and activation space
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## How many directions does an update use?

The same accuracy can come from very different changes to the model. The first place to look is the change to the weights themselves.
Our methods all touch block 6's `q_proj` and `v_proj` (full fine-tuning touches everything else as well), so for each run we take the two `64 × 64` updates $\Delta W_q$ and $\Delta W_v$ and stack them into one `128 × 64` matrix. Stacking keeps their shared input dimension, so its singular values tell us how many input directions the update reads from.

**Effective rank** turns a spectrum into one number. Square the singular values $s_i$, normalise them into a distribution $p_i = s_i^2 / \sum_j s_j^2$, and take the exponential of its entropy:

$$
\text{effective rank} = \exp\Big(-\sum_i p_i \log p_i\Big).
$$

A few numbers make it concrete. Singular values $(1, 1, 1)$ give $p = (\tfrac13, \tfrac13, \tfrac13)$ and an effective rank of exactly 3. Singular values $(3, 1, 0.3)$ give $p = (0.892, 0.099, 0.009)$ and an effective rank of 1.45: three directions, but one carries almost all the energy.
The trap: a matrix of rank 64 can still have an effective rank close to 1 if one direction dominates, so declared rank (the `r` of an adapter) and the rank that training actually uses are different questions.
Go deeper: [0.7 Foundations Toolkit](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb), Part 2, which uses the same definition for the variance of data.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - extract the update and summarise its spectrum

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement `extract_target_update_matrix(model, base_weights, target_modules)`. For each name in `target_modules`, get the module with `model.get_submodule(name)`:

- if it is an adapter (`isinstance(module, LoRALinear)`, which also covers `DoRALinear`), its update is `module.merged_weight() - module.base.weight`;
- if it is a plain `nn.Linear` (full fine-tuning), its update is `module.weight - base_weights[name]`.

Return the updates stacked along the output dimension, as a float32 CPU tensor.

Then implement `summarize_spectrum(update)`, returning the singular values (descending), the effective rank defined above, and the Frobenius norm of the update. Do the SVD in float64.
If the update is zero, there's no energy to normalise. By convention, report an effective rank of 0 because the update uses no directions.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@dataclass(frozen=True)
class SpectrumMetrics:
    singular_values: list[float]
    effective_rank: float
    update_norm: float


def snapshot_target_weights(model: nn.Module, target_modules: Sequence[str]) -> dict[str, t.Tensor]:
    """A copy of the base weights of the target layers, to subtract from a fully fine-tuned model."""
    return {name: model.get_submodule(name).weight.detach().clone() for name in target_modules}


def extract_target_update_matrix(
    model: nn.Module, base_weights: dict[str, t.Tensor], target_modules: Sequence[str]
) -> t.Tensor:
    """The updates to the target layers, stacked along the output dimension: (sum of out_features, in_features)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    updates = []
    for name in target_modules:
        module = model.get_submodule(name)
        if isinstance(module, LoRALinear):
            update = module.merged_weight() - module.base.weight
        elif isinstance(module, nn.Linear):
            update = module.weight - base_weights[name].to(module.weight.device)
        else:
            raise TypeError(f"{name} is a {type(module).__name__}")
        updates.append(update.detach().float().cpu())
    return t.cat(updates, dim=0)
    # END SOLUTION


def summarize_spectrum(update: t.Tensor) -> SpectrumMetrics:
    """Singular values, effective rank (exp of the entropy of the normalised squared singular values) and norm."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    singular = t.linalg.svdvals(update.double())
    if not singular.any():
        return SpectrumMetrics(singular.tolist(), 0.0, 0.0)
    p = singular.square() / singular.square().sum()
    effective_rank = t.exp(-t.special.xlogy(p, p).sum()).item()
    return SpectrumMetrics(singular.tolist(), effective_rank, update.double().norm().item())
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_extract_target_update_matrix(extract_target_update_matrix, LoRALinear, DoRALinear)
    tests.test_summarize_spectrum(summarize_spectrum)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

For DoRA, `merged_weight()` is the recomposed weight (normalised rows times magnitudes), not $W + BA$, so `lora_B @ lora_A` is *not* its update. That's why we go through `merged_weight()` for both adapters. For the entropy, `t.special.xlogy(p, p)` computes $p \log p$ and gives 0 where $p = 0$.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** which arm's update has the highest effective rank, and roughly how high? The stacked matrix is `128 × 64`, so the maximum is 64. LoRA r = 1 can use at most 2 directions (one per projection), and LoRA r = 4 at most 8. What about DoRA r = 1, and full fine-tuning, which can use all 64?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

ALL_ARMS = [*ARMS, "Random labels"]
base_weights = snapshot_target_weights(base_model, TARGET_MODULES)
spectra = {
    (arm, seed): summarize_spectrum(extract_target_update_matrix(runs[arm, seed], base_weights, TARGET_MODULES))
    for arm in ALL_ARMS for seed in SEEDS
}
spectrum_table = pd.DataFrame({
    arm: {
        "effective rank": np.mean([spectra[arm, s].effective_rank for s in SEEDS]),
        "(min over seeds)": min(spectra[arm, s].effective_rank for s in SEEDS),
        "(max over seeds)": max(spectra[arm, s].effective_rank for s in SEEDS),
        "update norm": np.mean([spectra[arm, s].update_norm for s in SEEDS]),
        "top 3 singular values": np.round(spectra[arm, 0].singular_values[:3], 3).tolist(),
    }
    for arm in ALL_ARMS
}).T
print("Updates to layer 6's q and v weights (mean over 3 seeds; singular values from seed 0):")
print(spectrum_table.to_string(float_format=lambda x: f"{x:.3f}"))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Updates to layer 6's q and v weights (mean over 3 seeds; singular values from seed 0):
              effective rank (min over seeds) (max over seeds) update norm  top 3 singular values
LoRA r=1               1.400            1.353            1.468       8.210    [8.529, 2.681, 0.0]
LoRA r=4               1.570            1.543            1.612       5.352  [4.524, 1.219, 0.766]
DoRA r=1               2.883            2.623            3.213       3.622  [3.117, 0.988, 0.428]
Full FT                8.842            8.628            9.197       0.018  [0.012, 0.007, 0.005]
Random labels          1.340            1.155            1.478       6.626     [5.65, 1.889, 0.0]</pre>
</details>

<details>
<summary>Help - how should I interpret this table?</summary>

LoRA r = 1 has effective rank 1.40: of its two possible directions (one per projection), one carries most of the energy (singular values 8.5 and 2.7 in seed 0). LoRA r = 4 is allowed 8 directions and uses about 1.6. Rank was not the bottleneck; this task needs about one direction.

DoRA r = 1 is the surprise, at 2.88, more than LoRA r = 4. Its `B A` is rank 1 per projection, like LoRA's, but its update is the *recomposed* weight minus $W$: every row is renormalised and rescaled by its own magnitude, which adds a row-by-row rescaling of the whole weight on top of the low-rank change. That rescaling is not low rank.

Full fine-tuning's update to these two matrices has effective rank 8.84, but look at its size: a norm of 0.018, against 3.6 to 8.2 for the adapters. With a learning rate 1,600 times smaller, full fine-tuning barely touched layer 6's q and v; it solved the task with small changes spread over every weight of the model.

The random-label run looks like LoRA r = 1 here (1.34). That's a warning: a clean, low-rank spectrum is not evidence that a rule was learned.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## How many directions does the residual stream move along?

A weight update is not the same thing as a change in what the model computes.
A rank-1 change to $W_q$ and $W_v$ goes through attention softmaxes, the MLP and layer norms before it reaches the residual stream, so the change in the residual stream needn't be one-dimensional, and full fine-tuning can change many layers in a way that still moves the residual stream along only a few directions.

So we look at **activation drift**: run the base model and a fine-tuned model on the same prompts, read the residual stream at the output of block 6 at the last position, and subtract.
For $n$ prompts this gives a drift matrix $D = H_{\text{tuned}} - H_{\text{base}}$ of shape `(n, 64)`. Its top right singular vector is the direction along which fine-tuning moved the residual stream most, and $s_1^2 / \sum_i s_i^2$ is the share of the drift energy along it.

Two details matter:

- We do **not** centre $D$. If fine-tuning moves every prompt by the same vector, that shared shift *is* the effect we're after; centring would delete it.
- We estimate the direction on the **training** prompts and test it on the **held-out** prompts. A direction found and evaluated on the same 20 prompts can fit their noise.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - capture the residual stream and find the dominant drift direction

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement `capture_last_hidden(model, tokenizer, examples, layer)`: register a forward hook on `model.transformer.h[layer]`, run the prompts through the model, and return the block's output at the last position, shape `(n, d_model)`. A GPT-Neo block returns a tuple whose first element is the hidden state. Remove the hook even if the forward pass fails.

Then implement `dominant_activation_drift(base_hidden, tuned_hidden)`: the top right singular vector of the **uncentred** drift, with its sign chosen so that it points along the mean drift, and the share of the drift energy along it.
If every activation stayed the same, raise `ValueError`. There's no direction to ablate and the energy share would be $0/0$. Watch out for two prompts that moved equally far in opposite directions. Their mean drift is zero, but they still share a direction.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@dataclass(frozen=True)
class DriftMetrics:
    direction: t.Tensor  # unit vector, shape (d_model,)
    top_variance_fraction: float  # s_1^2 / sum s_i^2 of the uncentred drift


@t.no_grad()
def capture_last_hidden(model: nn.Module, tokenizer: Any, examples: Sequence[PromptExample], *, layer: int) -> t.Tensor:
    """The output of block `layer` at the last position of every prompt, shape (n, d_model)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    captured = []

    def hook(_module: nn.Module, _inputs: Any, output: Any) -> None:
        hidden = output[0] if isinstance(output, tuple) else output
        captured.append(hidden[:, -1, :].detach().float())

    handle = model.transformer.h[layer].register_forward_hook(hook)
    try:
        device = next(model.parameters()).device
        model(**utils.tokenize_prompts(tokenizer, [ex.prompt for ex in examples], device=device), use_cache=False, logits_to_keep=1)
    finally:
        handle.remove()
    return captured[0]
    # END SOLUTION


def dominant_activation_drift(base_hidden: t.Tensor, tuned_hidden: t.Tensor) -> DriftMetrics:
    """Top right singular vector of the uncentred drift (signed along the mean drift) and its energy share."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    drift = (tuned_hidden - base_hidden).float()
    if not drift.any():
        raise ValueError("Zero drift has no dominant direction or energy share.")
    _, singular, vh = t.linalg.svd(drift, full_matrices=False)
    direction = vh[0]
    if t.dot(direction, drift.mean(0)) < 0:
        direction = -direction
    energy = singular.double().square()
    return DriftMetrics(direction, (energy[0] / energy.sum()).item())
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_capture_last_hidden(capture_last_hidden, PromptExample)
    tests.test_dominant_activation_drift(dominant_activation_drift)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`t.linalg.svd(drift, full_matrices=False)` returns `U, S, Vh`; the first row of `Vh` is the top right singular vector. An SVD direction has an arbitrary sign, so flip it if `t.dot(direction, drift.mean(0)) < 0`.
</details>

Now compute, for every run, the dominant direction on the training prompts, and how much of the **held-out** drift lies along it: $\|D_{\text{held-out}}\, v\|^2 / \|D_{\text{held-out}}\|_F^2$.
This share needs both a nonzero direction and nonzero held-out drift.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def drift_share_along(base_hidden: t.Tensor, tuned_hidden: t.Tensor, direction: t.Tensor) -> float:
    """The share of the drift energy (uncentred) that lies along `direction`."""
    drift = (tuned_hidden - base_hidden).double()
    direction = direction.to(drift)
    norm, energy = direction.norm(), drift.square().sum()
    if norm == 0 or energy == 0:
        raise ValueError("A drift share needs a nonzero direction and nonzero drift.")
    unit = direction / norm
    return ((drift @ unit).square().sum() / energy).item()

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

base_hidden_train = capture_last_hidden(base_model, tokenizer, train_examples, layer=LAYER)
base_hidden_heldout = capture_last_hidden(base_model, tokenizer, heldout_examples, layer=LAYER)
drifts, drift_share = {}, {}
for (arm, seed), model in runs.items():
    drifts[arm, seed] = dominant_activation_drift(base_hidden_train, capture_last_hidden(model, tokenizer, train_examples, layer=LAYER))
    heldout_hidden = capture_last_hidden(model, tokenizer, heldout_examples, layer=LAYER)
    drift_share[arm, seed] = drift_share_along(base_hidden_heldout, heldout_hidden, drifts[arm, seed].direction)
drift_table = pd.DataFrame({
    arm: {
        "share on training prompts": np.mean([drifts[arm, s].top_variance_fraction for s in SEEDS]),
        "share on held-out prompts": np.mean([drift_share[arm, s] for s in SEEDS]),
        "(min over seeds)": min(drift_share[arm, s] for s in SEEDS),
        "(max over seeds)": max(drift_share[arm, s] for s in SEEDS),
    }
    for arm in ALL_ARMS
}).T
print("Share of the layer-6 drift energy along the direction found on training prompts (mean over 3 seeds):")
print(drift_table.round(3).to_string())

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Share of the layer-6 drift energy along the direction found on training prompts (mean over 3 seeds):
               share on training prompts  share on held-out prompts  (min over seeds)  (max over seeds)
LoRA r=1                           0.741                      0.739             0.629             0.801
LoRA r=4                           0.620                      0.541             0.468             0.665
DoRA r=1                           0.587                      0.521             0.338             0.667
Full FT                            0.515                      0.399             0.381             0.418
Random labels                      0.635                      0.368             0.306             0.406</pre>
</details>

<details>
<summary>Help - how should I interpret this table?</summary>

For LoRA r = 1, the direction found on the training prompts carries 0.74 of their drift energy and 0.74 of the held-out prompts' drift: it transfers to the new templates. The other methods spread their drift more (LoRA r = 4: 0.54 and DoRA r = 1: 0.52 on held-out prompts), and full fine-tuning most, with 0.40 along its top direction.

The random-label control is the instructive one. Its direction carries 0.64 of the drift on the prompts it trained on, but only 0.37 on held-out prompts: what it learned is tied to the training prompts and doesn't carry over to new wordings.
That is why we estimate the direction on one split and measure on the other. The causal test in Part 4 is what separates a used direction from an incidental one.
</details>

## Summary of 3️⃣

- Effective rank counts the directions an update really uses: the exponential of the entropy of its normalised squared singular values.
- LoRA r = 1 and r = 4 use about 1.4 and 1.6 directions; DoRA r = 1 about 2.9, because its row rescaling isn't low rank; full fine-tuning's tiny update to these two weights is spread over about 9.
- Every method moves the last-token residual stream mostly along a few directions, LoRA r = 1 most (0.74 of the held-out drift along one direction) and full fine-tuning least (0.40). The random-label control's direction fits its training prompts (0.64) much better than held-out ones (0.37).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Causal test and controls
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Remove the direction you found

The drift direction is a description: it says where fine-tuning moved the residual stream, not whether the model *uses* that movement to answer. To test that, intervene.
On each held-out prompt, at the output of block 6 and the last position, take the fine-tuned hidden state $h$, the base model's hidden state $h_0$ on the same prompt, and a unit direction $v$. Remove only the fine-tuning's change along $v$:

$$
h' = h - \big((h - h_0) \cdot v\big)\, v .
$$

Then let the forward pass continue, and measure the drop in the probability of the right colour. If the behaviour lives along $v$, it should fall towards the base model's; if not, nothing much should happen.

Note what we don't do: we don't project $v$ out of $h$ itself. That would also delete whatever the *pretrained* model had along $v$, and we'd be measuring damage to the base model rather than the fine-tuning's mechanism. The control is a random unit direction, removed in exactly the same way.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - ablate one direction of the fine-tuning's change

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

Implement `evaluate_direction_ablation`. Register a forward hook on `tuned_model.transformer.h[layer]` that edits the last position of the block's output as above (with `base_hidden[i]` as $h_0$ for prompt `i`), returns the edited output in the same structure (a tuple whose first element is the hidden state), and is removed afterwards even if evaluation fails.
While the hook is registered, call `evaluate_behavior` on the tuned model. Call it from your function, not from inside the hook: running the model inside its own hook would recurse.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def evaluate_direction_ablation(
    tuned_model: nn.Module,
    tokenizer: Any,
    examples: Sequence[PromptExample],
    *,
    layer: int,
    direction: t.Tensor,
    base_hidden: t.Tensor,
) -> BehaviorMetrics:
    """Behaviour after removing the fine-tuning's change along `direction` at block `layer`, last position."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    device = next(tuned_model.parameters()).device
    unit = direction.to(device).float()
    unit = unit / unit.norm()
    base_hidden = base_hidden.to(device).float()

    def hook(_module: nn.Module, _inputs: Any, output: Any) -> Any:
        hidden = (output[0] if isinstance(output, tuple) else output).clone()
        last = hidden[:, -1, :].float()
        hidden[:, -1, :] = (last - ((last - base_hidden) @ unit)[:, None] * unit).to(hidden.dtype)
        return (hidden, *output[1:]) if isinstance(output, tuple) else hidden

    handle = tuned_model.transformer.h[layer].register_forward_hook(hook)
    try:
        return evaluate_behavior(tuned_model, tokenizer, examples)
    finally:
        handle.remove()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_evaluate_direction_ablation(evaluate_direction_ablation, PromptExample, evaluate_behavior)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Inside the hook: `hidden = output[0].clone()`, `last = hidden[:, -1, :]`, `coefficient = (last - base_hidden) @ unit` (one number per prompt), then `hidden[:, -1, :] = last - coefficient[:, None] * unit`, and `return (hidden, *output[1:])`. Wrap `evaluate_behavior` in `try` / `finally: handle.remove()`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A random adapter of the same size

The random-label control asks "is any training enough?". We need one more: "is any *large* low-rank update enough?". A same-norm random adapter has random `A` and `B` factors, rescaled so that its total update has exactly the Frobenius norm of a learned one.
It is never trained. If it moved the model's answers, or produced a concentrated activation drift with a causal direction, then size alone, not learning, would explain those results for the real runs.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - build the same-norm random adapter

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `make_same_norm_random_lora`: deep-copy the base model, wrap the target modules with `LoRALinear` (use `utils.inject_adapters`), fill every `lora_A` and `lora_B` with standard normal samples from a `t.Generator` seeded with `seed`.
Then multiply every `lora_B` by one common factor so that the norm of all the updates *together* (the square root of the sum of their squared Frobenius norms) equals `target_norm`.
Return the model in eval mode.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def make_same_norm_random_lora(
    base_model: nn.Module, target_modules: Sequence[str], *, rank: int, alpha: float, target_norm: float, seed: int
) -> nn.Module:
    """An untrained LoRA model whose combined update has Frobenius norm `target_norm`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    model = copy.deepcopy(base_model)
    adapters = utils.inject_adapters(model, target_modules, LoRALinear, rank, alpha)
    generator = t.Generator().manual_seed(seed)
    with t.no_grad():
        for module in adapters.values():
            module.lora_A.copy_(t.randn(module.lora_A.shape, generator=generator))
            module.lora_B.copy_(t.randn(module.lora_B.shape, generator=generator))
        current = math.sqrt(sum((m.merged_weight() - m.base.weight).double().square().sum().item() for m in adapters.values()))
        for module in adapters.values():
            module.lora_B.mul_(target_norm / current)
    return model.eval()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_make_same_norm_random_lora(make_same_norm_random_lora, LoRALinear)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

The update $\frac{\alpha}{r} B A$ is linear in $B$, so multiplying every $B$ by the same factor $c$ multiplies the combined norm by $c$. Measure the combined norm once, then use $c = $ `target_norm / current`. Scaling each module to `target_norm` on its own would give a combined norm $\sqrt{2}$ times too big.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The signature result

Now measure everything for every run, including a same-norm random adapter matched to each seed's LoRA r = 1 update.
We also measure how much each run damaged the model's ordinary language modelling: its next-token loss on 64 stories from the TinyStories **validation** set (`utils.protected_nll`), text that none of the methods trained on and that shares nothing with the four replay prompts.

**Make a prediction first:** remove LoRA r = 1's dominant direction from its held-out drift at layer 6. Its probability of the right colour is about 0.94 before the ablation, and the base model's is 0.46. How much is left after it? And for full fine-tuning?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

base_protected_nll = utils.protected_nll(base_model, tokenizer)
for seed in SEEDS:
    runs["Random adapter", seed] = make_same_norm_random_lora(
        base_model, TARGET_MODULES, rank=1, alpha=1.0, target_norm=spectra["LoRA r=1", seed].update_norm, seed=300 + seed
    )
    spectra["Random adapter", seed] = summarize_spectrum(extract_target_update_matrix(runs["Random adapter", seed], base_weights, TARGET_MODULES))
    drifts["Random adapter", seed] = dominant_activation_drift(
        base_hidden_train, capture_last_hidden(runs["Random adapter", seed], tokenizer, train_examples, layer=LAYER)
    )
    drift_share["Random adapter", seed] = drift_share_along(
        base_hidden_heldout, capture_last_hidden(runs["Random adapter", seed], tokenizer, heldout_examples, layer=LAYER),
        drifts["Random adapter", seed].direction,
    )

CONTROL_ARMS = [*ALL_ARMS, "Random adapter"]
results = {"Base": {"accuracy": [base_behavior.accuracy] * len(SEEDS)}}
for arm in CONTROL_ARMS:
    results[arm] = {key: [] for key in ("accuracy", "target probability", "effective rank", "drift share", "ablation drop", "random drop", "protected NLL change")}
    for seed in SEEDS:
        model = runs[arm, seed]
        behavior = evaluate_behavior(model, tokenizer, heldout_examples)
        ablated = evaluate_direction_ablation(model, tokenizer, heldout_examples, layer=LAYER,
                                              direction=drifts[arm, seed].direction, base_hidden=base_hidden_heldout)
        random_direction = t.randn(64, generator=t.Generator().manual_seed(400 + seed))
        random_ablated = evaluate_direction_ablation(model, tokenizer, heldout_examples, layer=LAYER,
                                                     direction=random_direction, base_hidden=base_hidden_heldout)
        row = results[arm]
        row["accuracy"].append(behavior.accuracy)
        row["target probability"].append(behavior.target_probability)
        row["effective rank"].append(spectra[arm, seed].effective_rank)
        row["drift share"].append(drift_share[arm, seed])
        row["ablation drop"].append(behavior.target_probability - ablated.target_probability)
        row["random drop"].append(behavior.target_probability - random_ablated.target_probability)
        row["protected NLL change"].append(utils.protected_nll(model, tokenizer) - base_protected_nll)

fig = utils.plot_signature(
    results, {arm: [spectra[arm, s].singular_values for s in SEEDS] for arm in CONTROL_ARMS},
    title="[15.2] Same held-out behaviour, different updates (bars: mean of 3 seeds; dots: seeds)",
)
plt.show()
summary = pd.DataFrame({arm: {key: np.mean(values) for key, values in row.items()} for arm, row in results.items() if arm != "Base"}).T
print("Mean over 3 seeds:")
print(summary[["accuracy", "target probability", "effective rank", "drift share", "ablation drop", "random drop"]].round(3).to_string())

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/lora_full_signature_panel.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Mean over 3 seeds:
                accuracy  target probability  effective rank  drift share  ablation drop  random drop
LoRA r=1           1.000               0.941           1.400        0.739          0.223        0.001
LoRA r=4           1.000               0.987           1.570        0.541          0.360        0.001
DoRA r=1           1.000               0.928           2.883        0.521          0.213        0.002
Full FT            1.000               0.998           8.842        0.399          0.003        0.000
Random labels      0.267               0.415           1.340        0.368         -0.028       -0.002
Random adapter     0.467               0.488           1.946        0.863          0.006       -0.002</pre>
</details>

<details>
<summary>Help - how should I interpret this figure?</summary>

Read the panels in order.

**(a)** All four methods get every held-out prompt right in every seed. The two controls don't: the random-label run averages 0.27 and the same-norm random adapter 0.47, around chance (the dashed line).

**(b)** The spectra separate what (a) can't. LoRA's update has one dominant direction, DoRA's falls off more slowly, and full fine-tuning's is spread over a dozen directions. The random adapter, matched in norm to LoRA r = 1, has two nearly equal directions (effective rank 1.95), one per projection, as you'd expect from random factors.

**(c)** The share of held-out drift along one direction is highest for the *random adapter* (0.86). An untrained random update can move the residual stream along one direction very consistently; it just doesn't move it anywhere useful.

**(d)** is the causal test. Removing the dominant direction from the held-out drift takes 0.21 to 0.36 (means of 3 seeds) off the adapters' probability of the right colour (LoRA r = 1: from 0.94 to 0.72, a bit under half the way back to the base model's 0.46), while a random direction takes off 0.002 or less.
Full fine-tuning loses 0.003 to its dominant direction: its behaviour does not live in one direction of the layer-6 residual stream at the last position. Both controls lose about nothing, because they have no behaviour to lose.

So the methods agree on behaviour and disagree on mechanism. The adapters write a large part of the rule into one direction at layer 6, which the model then depends on.
Full fine-tuning spreads it out, or puts it somewhere this test can't see (other positions, other layers). And even for the adapters, one direction is not the whole story: more than half of LoRA r = 1's gain survives the ablation.
</details>

## What did it cost the language model?

The replay loss was meant to stop the methods from forgetting how to write stories. Here is the change in next-token loss on the held-out TinyStories text, in nats per token (the base model's is printed first). Positive means worse.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

print(f"Base model's next-token loss on 64 validation stories: {base_protected_nll:.3f} nats per token\n")
nll_table = pd.DataFrame(
    {arm: results[arm]["protected NLL change"] for arm in CONTROL_ARMS}, index=[f"seed {s}" for s in SEEDS]
).T
nll_table["mean"] = nll_table.mean(1)
print("Change in next-token loss on held-out TinyStories text (nats per token):")
print(nll_table.round(2).to_string())

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Base model's next-token loss on 64 validation stories: 1.610 nats per token

Change in next-token loss on held-out TinyStories text (nats per token):
                seed 0  seed 1  seed 2  mean
LoRA r=1          3.91    2.45    2.58  2.98
LoRA r=4          3.09    2.50    2.48  2.69
DoRA r=1          1.34    1.61    2.28  1.75
Full FT           1.71    1.71    1.74  1.72
Random labels     1.02    3.37    2.23  2.21
Random adapter    6.09    8.45    3.68  6.07</pre>
</details>

<details>
<summary>Help - how should I interpret this table?</summary>

Every run damaged the language model, and the replay loss did not prevent it. The base model's loss on the validation stories is 1.61 nats per token; the LoRA r = 1 runs add 2.98 on average, nearly tripling it.
Measured on the four replay prompts instead, the same runs would look much better, because those are exactly the prompts the replay loss trains on. That is why the protected text has to be disjoint from the replay.

The ordering is the surprise. Full fine-tuning, which can change every weight, did about the *least* damage (+1.72, with DoRA r = 1 at +1.75), and LoRA r = 1, which changes 256 numbers, the most (+2.98).
The spectrum table has the reason: at its learning rate, full fine-tuning took tiny steps everywhere (its update to layer 6's q and v has norm 0.018), while LoRA r = 1 made a large change (norm 8.2) to two matrices that every token passes through. "LoRA forgets less" is a statement about particular learning rates and budgets, not a law.

The random-label control lands in the middle (+2.21). The same-norm random adapter is by far the worst (+6.07, from 3.68 to 8.45 by seed). The learned LoRA r = 1 update has the same norm and does about half that damage, so its damage is not just a matter of size.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

Change one thing, predict the result, then run the cell below. It trains one seed of one arm with your settings and prints the same measurements as the signature figure. Some ideas, each with a prediction to make first:

- **Rank 2.** Set `PLAY_ARM = "LoRA r=1"` and `PLAY_RANK = 2`. Is the effective rank closer to LoRA r = 1's or LoRA r = 4's? Does the ablation drop change?
- **Unseen people.** Set `PLAY_UNSEEN_SUBJECTS = True`: the held-out prompts now use ten new names with the same markers. The rule only depends on the marker, so does accuracy stay at 1?
- **Learning rate.** Set `PLAY_ARM = "Full FT"` and `PLAY_LR = 2e-4`, the top of the grid, whose development loss was within noise of the best. Does full fine-tuning still not depend on one direction?
- **After the quiz:** move the adapters to another layer (`PLAY_LAYER`), or switch off replay (`PLAY_REPLAY = 0.0`). The quiz asks about both, so try them once you've answered it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

PLAY_ARM = "LoRA r=1"  # one of "LoRA r=1", "LoRA r=4", "DoRA r=1", "Full FT"
PLAY_RANK = 2  # None keeps the arm's rank
PLAY_LR = None  # None keeps the learning rate chosen on the development split
PLAY_LAYER = LAYER
PLAY_REPLAY = REPLAY_WEIGHT
PLAY_UNSEEN_SUBJECTS = False
PLAY_SEED = 0

play_heldout = heldout_examples
if PLAY_UNSEEN_SUBJECTS:
    new_names = {0: ("Ella", "Zoe", "Ivy", "Maya", "Ruby"), 1: ("Max", "Finn", "Owen", "Noah", "Eli")}
    play_heldout = [
        PromptExample(template.format(subject=name, marker=MARKERS[label]), label, name, template_id)
        for label, names in new_names.items() for name in names for template_id, template in TEMPLATES["heldout"]
    ]
play_model = train_arm(base_model, tokenizer, PLAY_ARM, PLAY_LR or LEARNING_RATES[PLAY_ARM], PLAY_SEED, train_examples,
                       layer=PLAY_LAYER, rank=PLAY_RANK, replay_weight=PLAY_REPLAY)
play_targets = utils.targets_at(PLAY_LAYER)
play_spectrum = summarize_spectrum(extract_target_update_matrix(play_model, snapshot_target_weights(base_model, play_targets), play_targets))
play_base_train = capture_last_hidden(base_model, tokenizer, train_examples, layer=PLAY_LAYER)
play_base_heldout = capture_last_hidden(base_model, tokenizer, play_heldout, layer=PLAY_LAYER)
play_drift = dominant_activation_drift(play_base_train, capture_last_hidden(play_model, tokenizer, train_examples, layer=PLAY_LAYER))
play_behavior = evaluate_behavior(play_model, tokenizer, play_heldout)
play_ablated = evaluate_direction_ablation(play_model, tokenizer, play_heldout, layer=PLAY_LAYER,
                                           direction=play_drift.direction, base_hidden=play_base_heldout)
print(f"{PLAY_ARM}, rank {PLAY_RANK}, layer {PLAY_LAYER}, replay {PLAY_REPLAY}, unseen people {PLAY_UNSEEN_SUBJECTS}:")
print(f"  held-out accuracy {play_behavior.accuracy:.2f}, probability of the right colour {play_behavior.target_probability:.3f}")
print(f"  effective rank {play_spectrum.effective_rank:.2f}")
print(f"  held-out drift share along the training direction "
      f"{drift_share_along(play_base_heldout, capture_last_hidden(play_model, tokenizer, play_heldout, layer=PLAY_LAYER), play_drift.direction):.3f}")
print(f"  ablation drop {play_behavior.target_probability - play_ablated.target_probability:.3f}")
print(f"  protected NLL change {utils.protected_nll(play_model, tokenizer) - base_protected_nll:+.2f} nats per token")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output (the default settings: LoRA, rank 2)</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">LoRA r=1, rank 2, layer 6, replay 0.2, unseen people False:
  held-out accuracy 1.00, probability of the right colour 0.984
  effective rank 1.43
  held-out drift share along the training direction 0.640
  ablation drop 0.284
  protected NLL change +4.51 nats per token</pre>
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself: the exact low-rank problem

The runs above are noisy, nonlinear and slow to reason about. Here is a version of the same trade-off you can solve exactly, on a CPU, with no model at all. Take a target update $T$ (a diagonal `4 × 4` matrix, at one of two synthetic "sites" with different spectra) and find the update $D$ of rank at most $r$ that minimises

$$
\|D - T\|_F^2 + \lambda \|D\|_F^2 .
$$

The second term penalises moving away from the base weights, a stand-in for replay (it is *not* the language-model loss above).
The exact answer keeps the top $r$ singular directions of $T$ and shrinks them by $1 / (1 + \lambda)$. `lora_matrix_play` builds it as a real 15.1 `LoRALinear`, checks the forward pass, and compares it with the unconstrained answer, a zero update and a same-norm random adapter.

Before you run it, pick a rank, a site and a penalty, and predict: which singular values survive, how far the rank-constrained fit is from the target compared with the random adapter, and what raising $\lambda$ does to the fit and to the size of the update. Then switch site 0 to site 1 with everything else fixed.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def lora_matrix_play(*, rank: int, layer: int, protected_weight: float, seed: int = 0) -> dict[str, Any]:
    """The exact rank-constrained fit of a diagonal target, built as a LoRALinear (no model, no optimizer)."""
    if rank not in (1, 2, 3, 4) or layer not in (0, 1) or not math.isfinite(protected_weight) or protected_weight < 0:
        raise ValueError("Use rank 1..4, synthetic site 0/1, and a finite nonnegative replay weight.")
    spectra_by_site = ((3.0, 1.0, 0.3, 0.1), (1.5, 1.2, 0.8, 0.4))
    target = t.diag(t.tensor(spectra_by_site[layer], dtype=t.float64))
    u, singular, vh = t.linalg.svd(target, full_matrices=False)
    base = nn.Sequential(nn.Linear(4, 4, bias=False, dtype=t.float64))
    base[0].weight.copy_(t.eye(4, dtype=t.float64))
    wrapper = LoRALinear(copy.deepcopy(base[0]), rank, float(rank))
    wrapper.lora_A.copy_(vh[:rank])
    wrapper.lora_B.copy_(u[:, :rank] * (singular[:rank] / (1 + protected_weight)))
    update = wrapper.merged_weight() - wrapper.base.weight
    inputs = t.eye(4, dtype=t.float64)
    t.testing.assert_close(wrapper(inputs), base(inputs) + inputs @ update.T)
    random_model = make_same_norm_random_lora(base, ["0"], rank=rank, alpha=float(rank), target_norm=update.norm().item(), seed=seed)
    random_update = random_model[0].merged_weight() - random_model[0].base.weight
    candidates = {
        "Zero update": t.zeros_like(target),
        "Rank-constrained fit": update,
        "Unconstrained fit": target / (1 + protected_weight),
        "Same-norm random": random_update,
    }
    scale = target.square().sum().item()
    metrics = {}
    for name, delta in candidates.items():
        task_error = (delta - target).square().sum().item() / scale
        displacement = delta.square().sum().item() / scale
        metrics[name] = {"task_error": task_error, "replay_displacement": displacement, "objective": task_error + protected_weight * displacement}
    return {
        "rank": rank, "layer": layer, "protected_weight": protected_weight, "seed": seed,
        "target": target, "update": update, "random_update": random_update, "candidates": candidates, "metrics": metrics,
        "spectrum": summarize_spectrum(update), "drift": dominant_activation_drift(base(inputs), wrapper(inputs)),
    }


def check_lora_matrix_play(result: dict[str, Any]) -> None:
    """Hand-worked diagonal answer, independent of the SVD path above."""
    entries = [3.0, 1.0, 0.3, 0.1] if result["layer"] == 0 else [1.5, 1.2, 0.8, 0.4]
    expected = t.diag(t.tensor([v / (1 + result["protected_weight"]) if i < result["rank"] else 0.0 for i, v in enumerate(entries)], dtype=t.float64))
    t.testing.assert_close(result["update"], expected, atol=1e-12, rtol=1e-12)
    t.testing.assert_close(result["random_update"].norm(), expected.norm(), atol=1e-6, rtol=1e-6)
    fit = result["metrics"]["Rank-constrained fit"]["objective"]
    assert fit <= result["metrics"]["Zero update"]["objective"] + 1e-12
    assert fit <= result["metrics"]["Same-norm random"]["objective"] + 1e-12
    assert result["metrics"]["Unconstrained fit"]["objective"] <= fit + 1e-12
    print("The exact answer, the forward pass, the same-norm control and the objective ordering all check out.")

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

PLAY_FIXTURE_RANK = 2
PLAY_FIXTURE_SITE = 0
PLAY_FIXTURE_PENALTY = 0.2
matrix_play = lora_matrix_play(rank=PLAY_FIXTURE_RANK, layer=PLAY_FIXTURE_SITE, protected_weight=PLAY_FIXTURE_PENALTY)
check_lora_matrix_play(matrix_play)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), constrained_layout=True)
for name, delta in {"Target": matrix_play["target"], "Rank-constrained fit": matrix_play["update"], "Same-norm random": matrix_play["random_update"]}.items():
    axes[0].plot(range(1, 5), summarize_spectrum(delta).singular_values, marker="o", label=name)
axes[0].set(xlabel="singular value index", ylabel="singular value", title="Spectra of the target and the two updates")
axes[0].legend(fontsize=8)
names = list(matrix_play["metrics"])
positions = np.arange(len(names))
axes[1].bar(positions - 0.18, [matrix_play["metrics"][n]["task_error"] for n in names], 0.36, label="distance from the target")
axes[1].bar(positions + 0.18, [matrix_play["metrics"][n]["replay_displacement"] for n in names], 0.36, label="size of the update")
axes[1].set_xticks(positions, names, rotation=15)
axes[1].set(ylabel="squared norm / target's squared norm", title="Fit against size")
axes[1].legend(fontsize=8)
fig.suptitle(f"Exact matrix play: rank {PLAY_FIXTURE_RANK}, site {PLAY_FIXTURE_SITE}, penalty {PLAY_FIXTURE_PENALTY}")
plt.show()
print("Effective rank of the fit:", round(matrix_play["spectrum"].effective_rank, 4))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/lora_matrix_play.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

- Removing the fine-tuning's change along one direction is a causal test of whether the behaviour lives in that direction; a random direction is its control.
- Removing one direction takes 0.21 to 0.36 on average off every adapter's probability of the right colour and 0.003 off full fine-tuning's; random directions take off almost nothing.
- The random-label run and the same-norm random adapter don't learn the rule (0.27 and 0.47 accuracy) and lose nothing to the ablation; the random adapter's very concentrated drift (0.86) shows that concentration isn't evidence of learning.
- Every method hurt the language model on held-out stories despite the replay loss: full fine-tuning and DoRA r = 1 least (+1.72 and +1.75 nats per token), LoRA r = 1 most (+2.98), and the same-norm random adapter far more (+6.07).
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
You've trained four methods to the same behaviour, read their updates in weight space and activation space, tested which direction the behaviour lives in, and checked all of it against controls. We ran five more experiments, each changing one thing, and we haven't shown you any of them. Before you see them, predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you understand a system, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a failure. It's the most useful thing that can happen in this lesson, because it shows you which part of your picture is off.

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

## Q1. A bigger rank &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** The stacked update's effective rank was 1.57 for LoRA r = 4 (mean of 3 seeds). LoRA r = 4 can use up to 8 directions.

**This question changes.** You train LoRA with rank 8, with LoRA r = 4's learning rate, and measure its effective rank the same way (mean of 3 seeds).

```diff
- train_arm(base_model, tokenizer, "LoRA r=4", LEARNING_RATES["LoRA r=4"], seed, train_examples)
+ train_arm(base_model, tokenizer, "LoRA r=4", LEARNING_RATES["LoRA r=4"], seed, train_examples, rank=8)
```

The effective rank is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 1.25 | 1.25 to 1.6 | 1.6 to 3 | 3 to 5 | 5 or more |

## Q2. Adapters on layer 2 &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** With adapters on block 6 and the ablation at block 6's output, removing LoRA r = 1's dominant direction dropped its probability of the right colour by 0.22; a random direction, by about 0.

**This question changes.** You move everything to block 2: the adapters (on block 2's `q_proj` and `v_proj`), the drift direction (found at block 2's output on the training prompts) and the ablation (at block 2's output, last position). Same learning rate; mean over 9 seeds.

```diff
- LAYER = 6
+ LAYER = 2
```

The drop in the probability of the right colour is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.03 | 0.03 to 0.08 | 0.08 to 0.3 | 0.3 to 0.4 | 0.4 or more |

## Q3. No replay &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** With replay, the change in next-token loss on the held-out TinyStories text was +2.98 for LoRA r = 1, +1.75 for DoRA r = 1 and +1.72 for full fine-tuning nats per token (means of 3 seeds).

**This question changes.** You train the same three arms without the replay loss.

```diff
- train_arm(..., replay_weight=REPLAY_WEIGHT)       # 0.2
+ train_arm(..., replay_weight=0.0)
```

Rank the change in next-token loss of **A** = LoRA r = 1, **B** = DoRA r = 1 and **C** = full fine-tuning, from smallest to largest, e.g. `"A < B < C"`. Use `=` for two arms within 0.1 nats of each other.

## Q4. Ten updates of full fine-tuning &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** After 96 updates, full fine-tuning's probability of the right colour on the held-out prompts was 0.998; the base model's is 0.46.

**This question changes.** You stop full fine-tuning after 10 updates (same learning rate; mean over 3 seeds).

```diff
- train_arm(base_model, tokenizer, "Full FT", LEARNING_RATES["Full FT"], seed, train_examples)
+ train_arm(base_model, tokenizer, "Full FT", LEARNING_RATES["Full FT"], seed, train_examples, steps=10)
```

The probability of the right colour is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.52 | 0.52 to 0.65 | 0.65 to 0.8 | 0.8 to 0.95 | 0.95 or more |

## Q5. Half a random adapter &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** The same-norm random adapters (norm about 8.2, matched to LoRA r = 1) raised the next-token loss on the held-out text by 6.07 nats per token (mean of 3; the seeds ranged from 3.68 to 8.45).

**This question changes.** You build random adapters with half that norm, and average over 20 random draws.

```diff
- make_same_norm_random_lora(base_model, TARGET_MODULES, rank=1, alpha=1.0, target_norm=norm, seed=300 + seed)
+ make_same_norm_random_lora(base_model, TARGET_MODULES, rank=1, alpha=1.0, target_norm=0.5 * norm, seed=300 + draw)  # 20 draws
```

The mean change in next-token loss (nats per token) is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 1 | 1 to 2 | 2 to 3.5 | 3.5 to 6.5 | 6.5 or more |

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
        "Q1": Interval("c", points=2),
        "Q2": Interval("c", points=3),
        "Q3": Ranking("C < B < A"),
        "Q4": Interval("b", points=3),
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
<summary>Reveal Q1</summary>

**Answer.** c, 1.6 to 3.

**What happened.** Rank 8 at LoRA r = 4's learning rate gave an effective rank of 2.24 (seeds 0 to 2). The two extra sets of seeds gave 1.91 and 1.92, all in interval c. LoRA r = 4 used 1.57.

**The mental model.** The rank you *allow* is a ceiling, and training fills only as much of it as the task pushes on. Here the task needs about one direction. The extra rank buys a little more spread, but nothing like the 16 directions rank 8 allows.

**If you chose** b, you assumed the update would be no more spread than LoRA r = 4's: close, and the right instinct. If you chose d or e, you assumed training uses the rank it is given.
</details>

<details>
<summary>Reveal Q2</summary>

**Answer.** c, 0.08 to 0.3.

**What happened.** With everything at block 2, removing LoRA r = 1's dominant direction took 0.253 off its probability of the right colour (mean of seeds 0 to 8) and 0.189 in a second set of 9 seeds. At block 6 it was 0.22. But single seeds ranged from 0.021 to 0.453, and 3 of the 18 were below 0.1.

**The mental model.** Writing the rule into one direction is not special to layer 6: on average, the adapters at block 2 depend on one direction about as much. What changes is the spread.
Six blocks of computation sit between block 2 and the logits, and in some seeds they read the rule from other places (other directions, or other positions through attention), so removing one direction at the last position does little. One seed at an early layer can tell you almost anything.

**If you chose** a or b, you reasoned that later blocks would route around the ablation: true in some seeds, not on average. If you chose d or e, you expected an early layer to concentrate the rule more than a late one.
</details>

<details>
<summary>Reveal Q3</summary>

**Answer.** C &lt; B &lt; A.

**What happened.** Without replay, the change in next-token loss was +4.78 nats per token for LoRA r = 1, +2.24 for DoRA r = 1 and +1.81 for full fine-tuning. With replay it had been +2.98, +1.75 and +1.72.

**The mental model.** Replay protected LoRA r = 1 the most (1.8 nats) and full fine-tuning hardly at all (0.09 nats). The replay loss restrains the *size* of the change where the change is large: LoRA r = 1's update is a big change to two matrices every token goes through, so there is a lot for replay to push back on.
Full fine-tuning's update was already tiny everywhere at its learning rate, and its damage comes from somewhere four replay prompts can't reach.

**If you chose** `C = B < A`, you were reading the with-replay table, where DoRA and full fine-tuning are within 0.1 nats; without replay they come apart. If you put A first, you assumed fewer trainable parameters means less forgetting, which these learning rates don't bear out.
</details>

<details>
<summary>Reveal Q4</summary>

**Answer.** b, 0.52 to 0.65.

**What happened.** After 10 updates, full fine-tuning's probability of the right colour was 0.581 (mean of 3 seeds): a little above the base model's 0.46 and far below the 0.998 it reached after 96.

**The mental model.** Adam moves every parameter by roughly the learning rate per step, whatever the size of its gradient. At 1.25e-5, 10 steps move each weight by roughly 1.25e-4.
Spread over 3.7 million weights, that is enough to start moving the answer but not to finish. The development sweep chose this learning rate because it *ends* well after 96 steps, not because it gets there fast.

**If you chose** a, you assumed such a small learning rate does nothing in 10 steps. If you chose d or e, you assumed full fine-tuning's near-zero development loss meant it learned fast.
</details>

<details>
<summary>Reveal Q5</summary>

**Answer.** d, 3.5 to 6.5.

**What happened.** Random adapters with half the norm (4.11) raised the next-token loss by 4.47 nats per token on average over 20 draws (4.13 and 4.81 in the two halves; single draws from 1.53 to 7.77). At full norm the three random adapters had raised it by 6.07.

**The mental model.** Halving the update cut the damage by only about a quarter. If the damage were proportional to the update's size it would have halved (to about 3.0), and if it grew with the square, as it does for small perturbations, it would have fallen to about 1.5.
An update of this size is not a small perturbation: it already pushes the model far from its pretrained behaviour, and the loss saturates. The variance between draws is large too, which is why we used 20.

**If you chose** b, you used the small-perturbation (quadratic) picture; c, the proportional one. Both would be right for a much smaller update.
</details>

## The key runs

The cell below reruns every quiz experiment, checks the numbers against the key above, and draws them. Q1 also runs two more sets of 3 seeds, and Q2 a second set of 9, to check that the answer doesn't depend on the seeds. It trains about 60 small models: about 40 seconds on a GPU.

<details>
<summary>Help - how should I read this figure?</summary>

Each panel is one question. For the interval questions, the grey lines are the interval edges (letters a to e above them), the big red dot is the measured value, small faded red dots are the extra seed sets (Q1, Q2) or the two halves of the 20 draws (Q5), and grey diamonds are the lesson's reference runs.
The Q3 panel shows the three arms' change in next-token loss with replay (grey, from the lesson) and without it (red).
</details>

**What this quiz tested.**

- Q1: that the rank an adapter is *allowed* and the rank training *uses* are different numbers.
- Q2: that dependence on one direction isn't special to the layer we picked, and that one seed is not enough to measure it at an early layer.
- Q3: which methods the replay loss actually protects.
- Q4: how fast full fine-tuning moves at the learning rate it was given.
- Q5: how damage from a random update scales with its size.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def letter(value: float, edges: list[float]) -> str:
    return "abcde"[sum(value >= edge for edge in edges)]


EDGES = {
    "Q1": [1.25, 1.6, 3.0, 5.0],
    "Q2": [0.03, 0.08, 0.3, 0.4],
    "Q4": [0.52, 0.65, 0.8, 0.95],
    "Q5": [1.0, 2.0, 3.5, 6.5],
}
SEED_SETS = [(0, 1, 2), (3, 4, 5), (6, 7, 8)]
Q2_SEED_SETS = [tuple(range(9)), tuple(range(9, 18))]  # layer 2 is noisy from seed to seed, so Q2 averages 9


def q1_effective_rank(seeds) -> float:
    return np.mean([
        summarize_spectrum(extract_target_update_matrix(
            train_arm(base_model, tokenizer, "LoRA r=4", LEARNING_RATES["LoRA r=4"], s, train_examples, rank=8),
            base_weights, TARGET_MODULES)).effective_rank
        for s in seeds
    ])


layer2_targets = utils.targets_at(2)
layer2_base_train = capture_last_hidden(base_model, tokenizer, train_examples, layer=2)
layer2_base_heldout = capture_last_hidden(base_model, tokenizer, heldout_examples, layer=2)


q2_per_seed = {}


def q2_ablation_drop(seeds) -> float:
    drops = []
    for s in seeds:
        model = train_arm(base_model, tokenizer, "LoRA r=1", LEARNING_RATES["LoRA r=1"], s, train_examples, layer=2)
        direction = dominant_activation_drift(layer2_base_train, capture_last_hidden(model, tokenizer, train_examples, layer=2)).direction
        before = evaluate_behavior(model, tokenizer, heldout_examples)
        after = evaluate_direction_ablation(model, tokenizer, heldout_examples, layer=2, direction=direction, base_hidden=layer2_base_heldout)
        drops.append(before.target_probability - after.target_probability)
        q2_per_seed[s] = drops[-1]
    return float(np.mean(drops))


q, robustness = {}, {}
robustness["Q1"] = [q1_effective_rank(seeds) for seeds in SEED_SETS]
q["Q1"] = robustness["Q1"][0]
robustness["Q2"] = [q2_ablation_drop(seeds) for seeds in Q2_SEED_SETS]
q["Q2"] = robustness["Q2"][0]
q3_values = {
    label: float(np.mean([
        utils.protected_nll(train_arm(base_model, tokenizer, arm, LEARNING_RATES[arm], s, train_examples, replay_weight=0.0), tokenizer)
        - base_protected_nll for s in SEEDS
    ]))
    for label, arm in {"A": "LoRA r=1", "B": "DoRA r=1", "C": "Full FT"}.items()
}
q["Q4"] = np.mean([
    evaluate_behavior(train_arm(base_model, tokenizer, "Full FT", LEARNING_RATES["Full FT"], s, train_examples, steps=10),
                      tokenizer, heldout_examples).target_probability
    for s in SEEDS
])
mean_lora_norm = np.mean([spectra["LoRA r=1", s].update_norm for s in SEEDS])
q5_draws = [
    utils.protected_nll(make_same_norm_random_lora(base_model, TARGET_MODULES, rank=1, alpha=1.0, target_norm=0.5 * mean_lora_norm,
                                                   seed=300 + draw), tokenizer) - base_protected_nll
    for draw in range(20)
]
q["Q5"] = float(np.mean(q5_draws))
robustness["Q5"] = [float(np.mean(q5_draws[:10])), float(np.mean(q5_draws[10:]))]

for name, value in q.items():
    print(f"{name}: {value:.4f} -> {letter(value, EDGES[name])}   (all checks: {', '.join(f'{v:.3f}' for v in robustness.get(name, [value]))})")
    for check in robustness.get(name, [value]):
        assert letter(check, EDGES[name]) == quiz.questions[name].key, name
print("Q3:", {label: round(value, 3) for label, value in q3_values.items()}, "->", Ranking.from_values(q3_values, eps=0.1).key_text)
assert Ranking.from_values(q3_values, eps=0.1).key_text == quiz.questions["Q3"].key_text, "Q3"
print(f"(Q2: single seeds ranged from {min(q2_per_seed.values()):.3f} to {max(q2_per_seed.values()):.3f}; "
      f"{sum(v < 0.1 for v in q2_per_seed.values())} of 18 seeds below 0.1)")
print(f"(Q5: the 20 draws ranged from {min(q5_draws):.2f} to {max(q5_draws):.2f}; the random adapters' norm was {0.5 * mean_lora_norm:.2f})")

REFERENCE = {  # what the lesson ran, for comparison (grey diamonds)
    "Q1": [("LoRA r=4", np.mean(results["LoRA r=4"]["effective rank"]))],
    "Q2": [("layer 6", np.mean(results["LoRA r=1"]["ablation drop"]))],
    "Q4": [("base", base_behavior.target_probability), ("96 updates", np.mean(results["Full FT"]["target probability"]))],
    "Q5": [("full norm", np.mean(results["Random adapter"]["protected NLL change"]))],
}
fig, axes = plt.subplots(1, 5, figsize=(18, 3.2), constrained_layout=True)
for ax, name in zip(axes, ["Q1", "Q2", "Q3", "Q4", "Q5"]):
    if name == "Q3":
        with_replay = {"A": "LoRA r=1", "B": "DoRA r=1", "C": "Full FT"}
        x = np.arange(3)
        ax.bar(x - 0.2, [np.mean(results[with_replay[k]]["protected NLL change"]) for k in "ABC"], 0.4, color="#adb5bd", label="with replay (lesson)")
        ax.bar(x + 0.2, [q3_values[k] for k in "ABC"], 0.4, color="#c1121f", label="no replay")
        ax.set_xticks(x, ["A: LoRA r=1", "B: DoRA r=1", "C: Full FT"], fontsize=8)
        ax.set(title=f"Q3: {quiz.questions['Q3'].key_text}", ylabel="NLL change (nats/token)")
        ax.legend(fontsize=7, frameon=False)
        continue
    edges, value = EDGES[name], q[name]
    right = max(edges[-1] * 1.25, value * 1.1, *[v * 1.1 for _, v in REFERENCE[name]])
    bounds = [0, *edges, right]
    for edge in edges:
        ax.axvline(edge, color="#adb5bd", lw=0.8)
    for i in range(5):
        ax.text((bounds[i] + bounds[i + 1]) / 2, 0.9, "abcde"[i], ha="center", color="#6c757d", fontsize=10)
    for label, ref in REFERENCE[name]:
        ax.plot([ref], [0.35], "D", color="#6c757d", ms=7)
        ax.annotate(label, (ref, 0.35), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8, color="#6c757d")
    for check in robustness.get(name, [])[1:]:
        ax.plot([check], [0.6], "o", color="#c1121f", ms=6, alpha=0.4)
    ax.plot([value], [0.6], "o", color="#c1121f", ms=10)
    ax.set(title=f"{name}: {value:.3f} ({letter(value, edges)})", xlim=(0, right), ylim=(0, 1), yticks=[])
print("The written key matches these runs.")
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/lora_quiz_runs.png" width="1000">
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
## Gradient routing: a sacrificial adapter

Suppose part of your training data teaches something you don't want, and you can flag some of it, but you can't remove its influence by simply dropping it (the flags are incomplete, or the unwanted behaviour is mixed in with what you want).
**Gradient routing** ([Cloud et al., 2024](https://arxiv.org/abs/2410.04332)) takes a different route: let the flagged examples train only a designated set of parameters, and afterwards delete those parameters.
**GRAFT** ([Ward et al., 2026, *Gradient Routing Localizes and Removes Unintended Behaviors in RL*](https://arxiv.org/abs/2610.17062)) does this with a LoRA adapter as the designated "sacrificial" parameters, during RL post-training of models from 135M to 8B parameters: gradients from samples a monitor flags as reward hacking go only into the sacrificial adapter, which is ablated after training.

Here is a supervised version on our codebook. Pretend the `wug → blue` rule is the unwanted behaviour, and every `wug` example is flagged. Each of block 6's two projections gets two rank-1 adapters, a **keep** adapter and a **sacrificial** one, both trained at once:

- the gradient of the loss on **unflagged** examples (the `dax` prompts, plus replay) goes to *both* adapters;
- the gradient of the loss on **flagged** examples (the `wug` prompts) goes *only* to the sacrificial adapter.

Then we switch the sacrificial adapter off. If routing localised the `wug` rule, `wug` prompts should go back to the base model's answer while `dax` prompts stay right. The comparison is the same two-adapter model trained without routing, every gradient to every adapter.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - route the gradients

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵⚪⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `routed_backward(loss_unflagged, loss_flagged, keep_params, sacrificial_params)`. Set each parameter's `.grad` directly: the keep parameters get the gradient of `loss_unflagged` only, and the sacrificial parameters get the gradient of `loss_unflagged + loss_flagged`. `t.autograd.grad(loss, params, retain_graph=True)` returns the gradients without touching `.grad`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def routed_backward(
    loss_unflagged: t.Tensor, loss_flagged: t.Tensor, keep_params: list[nn.Parameter], sacrificial_params: list[nn.Parameter]
) -> None:
    """Unflagged gradients reach every adapter; flagged gradients reach only the sacrificial one."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    unflagged = t.autograd.grad(loss_unflagged, keep_params + sacrificial_params, retain_graph=True)
    flagged = t.autograd.grad(loss_flagged, sacrificial_params)
    for param, grad in zip(keep_params, unflagged[: len(keep_params)]):
        param.grad = grad
    for param, grad_u, grad_f in zip(sacrificial_params, unflagged[len(keep_params):], flagged):
        param.grad = grad_u + grad_f
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_routed_backward(routed_backward)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Call `t.autograd.grad` twice: once for `loss_unflagged` with respect to `keep_params + sacrificial_params` (with `retain_graph=True`, since the two losses share a forward pass), and once for `loss_flagged` with respect to `sacrificial_params` only. Add the two gradients for the sacrificial parameters.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class TwoAdapterLinear(nn.Module):
    """A frozen nn.Linear plus two rank-r LoRA adapters: `keep` and `sacrificial` (which can be switched off)."""

    def __init__(self, base: nn.Linear, r: int = 1, alpha: float = 1.0):
        super().__init__()
        self.base = base
        base.requires_grad_(False)
        w = base.weight
        self.keep_A = nn.Parameter(t.randn(r, base.in_features, device=w.device) / base.in_features**0.5)
        self.keep_B = nn.Parameter(t.zeros(base.out_features, r, device=w.device))
        self.sacrificial_A = nn.Parameter(t.randn(r, base.in_features, device=w.device) / base.in_features**0.5)
        self.sacrificial_B = nn.Parameter(t.zeros(base.out_features, r, device=w.device))
        self.sacrificial_on = True

    def forward(self, x: t.Tensor) -> t.Tensor:
        out = self.base(x) + (x @ self.keep_A.T) @ self.keep_B.T
        if self.sacrificial_on:
            out = out + (x @ self.sacrificial_A.T) @ self.sacrificial_B.T
        return out


def train_with_routing(base_model: nn.Module, tokenizer: Any, seed: int, *, route: bool, steps: int = STEPS) -> tuple[nn.Module, list[TwoAdapterLinear]]:
    """Two adapters on each target projection; `wug` examples are flagged. Without `route`, every gradient goes everywhere."""
    model = copy.deepcopy(base_model)
    model.requires_grad_(False)
    t.manual_seed(seed)
    wrappers = utils.inject_adapters(model, TARGET_MODULES, TwoAdapterLinear, 1, 1.0)
    keep = [p for w in wrappers.values() for p in (w.keep_A, w.keep_B)]
    sacrificial = [p for w in wrappers.values() for p in (w.sacrificial_A, w.sacrificial_B)]
    optimizer = t.optim.AdamW(keep + sacrificial, lr=LEARNING_RATES["LoRA r=1"], weight_decay=0.0)
    device = next(model.parameters()).device
    label_ids = utils.label_token_ids(tokenizer, device=device)
    replay_batch, replay_targets = utils.replay_batch(tokenizer, device=device)
    dax = [ex for ex in train_examples if ex.label == 0]
    wug = [ex for ex in train_examples if ex.label == 1]
    generator = t.Generator().manual_seed(seed)

    def task_loss(batch_examples):
        batch = utils.tokenize_prompts(tokenizer, [ex.prompt for ex in batch_examples], device=device)
        labels = t.tensor([ex.label for ex in batch_examples], device=device)
        return F.cross_entropy(utils.last_logits(model, batch)[:, label_ids], labels)

    for _ in range(steps):
        dax_batch = [dax[i] for i in t.randint(len(dax), (BATCH_SIZE // 2,), generator=generator).tolist()]
        wug_batch = [wug[i] for i in t.randint(len(wug), (BATCH_SIZE // 2,), generator=generator).tolist()]
        loss_unflagged = task_loss(dax_batch) + REPLAY_WEIGHT * F.cross_entropy(utils.last_logits(model, replay_batch), replay_targets)
        loss_flagged = task_loss(wug_batch)
        optimizer.zero_grad(set_to_none=True)
        if route:
            routed_backward(loss_unflagged, loss_flagged, keep, sacrificial)
        else:
            (loss_unflagged + loss_flagged).backward()
        optimizer.step()
    return model.eval(), list(wrappers.values())

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

dax_heldout = [ex for ex in heldout_examples if ex.label == 0]
wug_heldout = [ex for ex in heldout_examples if ex.label == 1]
routing_rows = []
for route in (True, False):
    for seed in SEEDS:
        model, wrappers = train_with_routing(base_model, tokenizer, seed, route=route)
        row = {"training": "routed" if route else "not routed", "seed": seed}
        for state in (True, False):
            for w in wrappers:
                w.sacrificial_on = state
            suffix = "both adapters" if state else "sacrificial off"
            row[f"dax, {suffix}"] = evaluate_behavior(model, tokenizer, dax_heldout).accuracy
            row[f"wug, {suffix}"] = evaluate_behavior(model, tokenizer, wug_heldout).accuracy
        routing_rows.append(row)
print("Held-out accuracy on dax prompts (should stay red) and wug prompts (the 'unwanted' rule):")
print(pd.DataFrame(routing_rows).set_index(["training", "seed"]).round(2).to_string())

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Held-out accuracy on dax prompts (should stay red) and wug prompts (the 'unwanted' rule):
                 dax, both adapters  wug, both adapters  dax, sacrificial off  wug, sacrificial off
training   seed                                                                                    
routed     0                    0.5                 1.0                   1.0                   0.0
           1                    1.0                 1.0                   1.0                   0.0
           2                    0.5                 0.5                   1.0                   0.0
not routed 0                    1.0                 1.0                   1.0                   1.0
           1                    1.0                 1.0                   1.0                   1.0
           2                    1.0                 1.0                   1.0                   0.5</pre>
</details>

<details>
<summary>Help - how should I interpret this table?</summary>

With routing, switching the sacrificial adapter off removes the `wug` rule in every seed (`wug` accuracy 0.0: those prompts go back to the base model's ` red`) and keeps the `dax` prompts right (1.0). Without routing, the keep adapter learns the rule too, so switching the sacrificial adapter off barely matters (`wug` accuracy 1.0, 1.0 and 0.5 by seed).

Routing has a cost you can see in the first column: with both adapters on, the routed model gets half the `dax` prompts wrong in two of three seeds. The sacrificial adapter has learned "say blue" more broadly than the flagged rule, and only the keep adapter's unflagged gradients hold `dax` at red.
That's fine for GRAFT's use, where the sacrificial adapter is always ablated before deployment, but it means the routed model with everything switched on is not the model you'd ship.
</details>

Questions to take further:

- Flag only half of the `wug` examples (GRAFT's monitors miss some hacks). Does the rule still end up in the sacrificial adapter, or does the keep adapter learn it from the unflagged half?
- Route the flagged gradients but give the sacrificial adapter rank 4. Does more room make the separation cleaner?
- Measure the routed model's protected NLL with and without the sacrificial adapter. Is cutting it off also good for the language model?

## Anomaly hunt

Find and explain one setting where behaviour and mechanism disagree. Some places to look:

- high held-out accuracy, but a random direction causes as large a drop as the dominant one;
- a concentrated LoRA spectrum but diffuse activation drift (or the reverse);
- perfect task accuracy while the protected NLL collapses;
- random-label training that produces a large update or a clean-looking spectrum without transfer.

A useful anomaly report states the one variable you changed, the seeds, the behaviour change, the control's result, and which claim of this lesson you would have to weaken.

## Reading: comparing models without a task

Everything here compared the fine-tuned and base models on prompts we chose. **Model diffing** asks the same question without choosing: train a sparse dictionary on both models' activations at once and look for features that exist in only one of them.
See Lindsey et al. (2024), [*Sparse Crosscoders for Cross-Layer Features and Model Diffing*](https://transformer-circuits.pub/2024/crosscoders/index.html).

## What this lesson doesn't show

- **One task, one model, one layer.** Everything here is a made-up two-word codebook on a 3.7M-parameter model, with adapters on two `64 × 64` projections of one block. Real fine-tuning changes richer behaviour in much bigger models, where a rank-16 adapter is a tiny fraction of a `4096 × 4096` weight; the spectra and the single-direction result may look different there.
- **Held-out templates, not held-out people.** The splits reuse the same ten people and the same two markers. The held-out result shows that the methods learned the marker rule across wordings, not that they generalise to new names (the Try it checks one set of new names).
- **One learning rate per method, from a three-point grid.** The comparison is only as fair as the grids. Full fine-tuning's pick sits at the bottom of its grid, and the top of the grid (2e-4) was within noise of it on the development split; the Try it lets you check whether the results survive there. A finer or wider sweep, and other optimizers, could change the picture.
- **One read position.** The drift and the ablation only look at the last token. Information the fine-tuning wrote at other positions (the marker token, say) is invisible here, and Q2 shows that this matters.
- **Four replay prompts are not a forgetting benchmark.** The protected NLL is one validation slice of TinyStories, and the replay loss is deliberately tiny. It shows that the methods damage the language model by very different amounts, not how a well-designed replay mix would do.

## Further reading

- Hu et al. (2021), [*LoRA: Low-Rank Adaptation of Large Language Models*](https://arxiv.org/abs/2106.09685). The method, and the observation that adaptation updates have low intrinsic rank.
- Liu et al. (2024), [*DoRA: Weight-Decomposed Low-Rank Adaptation*](https://arxiv.org/abs/2402.09353). The magnitude/direction split you built in 15.1.
- Biderman et al. (2024), [*LoRA Learns Less and Forgets Less*](https://arxiv.org/abs/2405.09673). Full fine-tuning against LoRA on real code and maths tasks, including how much each forgets; compare with our protected-NLL table.
- Shuttleworth et al. (2024), [*LoRA vs Full Fine-tuning: An Illusion of Equivalence*](https://arxiv.org/abs/2410.21228). Equal accuracy, structurally different updates: the claim of this lesson, at scale.
- Aghajanyan, Zettlemoyer & Gupta (2020), [*Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning*](https://arxiv.org/abs/2012.13255). Why a few directions can be enough.
- Eldan & Li (2023), [*TinyStories: How Small Can Language Models Be and Still Speak Coherent English?*](https://arxiv.org/abs/2305.07759). The model and the text we protect.
- Cloud et al. (2024), [*Gradient Routing: Masking Gradients to Localize Computation in Neural Networks*](https://arxiv.org/abs/2410.04332), and Ward et al. (2026), [*Gradient Routing Localizes and Removes Unintended Behaviors in RL*](https://arxiv.org/abs/2610.17062). The Bonus exercise.
'''
