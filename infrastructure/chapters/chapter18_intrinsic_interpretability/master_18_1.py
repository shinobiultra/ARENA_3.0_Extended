# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "Concept bottlenecks", "icon": "1-circle-fill", "subtitle": "(30%)"},
    {"title": "Backpack language models", "icon": "2-circle-fill", "subtitle": "(25%)"},
    {"title": "Interchange intervention training", "icon": "3-circle-fill", "subtitle": "(20%)"},
    {"title": "What each guarantee promises", "icon": "4-circle-fill", "subtitle": "(5%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(15%)"},
    {"title": "Bonus", "icon": "star", "subtitle": "(5%)"},
]
```
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [18.1] Concept Bottlenecks, Backpacks and Interchange Intervention Training
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<img src="https://raw.githubusercontent.com/info-arena/ARENA_img/main/misc/headers/header-12.png" width="350">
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
A classifier looks at a blue triangle and says *reject*. Its design has a promise built in: every answer must pass through three named concepts, *round*, *red* and *large*, so you can open the box, correct a concept and watch the verdict change.
We trained one on a small shapes dataset, put the concept *round* to 1 on the blue triangles it rejected, and the verdict flipped on 50% of them.
But the same bottleneck trained jointly, with the concepts only loosely tied down, answers 95.4% of held-out images correctly, a score the three concepts cannot reach on their own (their best is 75%).
Put the true concepts in, and its accuracy falls to 68.1%. The extra accuracy was travelling through the concept probabilities, and the intervention overwrote it. The names are not the whole story.

This lesson builds three kinds of "interpretable by design" and asks the same question of each: *when you intervene on the variable it names, does it do what the name says, and nothing else?*
You'll train concept bottlenecks on a shapes dataset we draw in code, so every concept is known exactly and leakage can be measured.
You'll take the sense vectors of a real language model built for this, Backpack-GPT2, and zero one sense of the word ` nurse`.
And you'll train a small network with interchange intervention training so that a chosen block of its hidden units *is* a chosen variable, then check it with interchange interventions.

In this section you will:

- train a concept bottleneck three ways (independent, sequential, joint), intervene on its concepts and measure leakage with a held-out probe;
- read a Backpack language model's sense vectors, find the sense that carries a gendered association and edit it, measuring what else changes;
- train a network with interchange intervention training and test it with interchange interventions, against an ordinary network and the wrong subspace;
- compare what each guarantee does and doesn't promise, in one figure, and predict how each behaves on settings you haven't run.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [1.2] Intro to Mech Interp.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Part 3 patches hidden activations between inputs, the operation you met in [1.2](../../../chapter1_transformer_interp/exercises/part2_intro_to_mech_interp/1.2_Intro_to_Mech_Interp_exercises.ipynb).
The Bonus uses the distributed alignment search of [11.3](../../../chapter11_representation_geometry/exercises/part3_causal_abstraction_das/11.3_Causal_Abstraction_and_Distributed_Alignment_Search_exercises.ipynb), which you can read first or later.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Concept bottlenecks

You'll build a classifier whose answer must pass through three named concepts, train it three different ways, and measure two things: how well you can steer it by correcting a concept, and how much of the concept names' promise leaks.

> ##### Learning Objectives
>
> - Implement a concept bottleneck with a concept intervention
> - Train it independently, sequentially and jointly, and compare accuracy with the true concepts put in
> - Measure leakage with a held-out probe, and see why a probe fitted on the test images fails

### 2️⃣ Backpack language models

You'll take Backpack-GPT2, a language model whose every word has sixteen fixed sense vectors, and use those vectors to read, and to edit, what the model knows about a word.

> ##### Learning Objectives
>
> - Implement the Backpack's weighted sum of senses and check it against the real model
> - Read a word's senses by projecting them to the vocabulary, and see which tokens a sense attends to
> - Edit a sense and measure the effect on the behaviour you aimed at against the damage to unrelated text

### 3️⃣ Interchange intervention training

You'll train a small network so that a chosen block of hidden units computes a chosen intermediate variable, then test whether it does by swapping that block between inputs.

> ##### Learning Objectives
>
> - Implement an interchange intervention and the training loss that makes it match a causal model
> - Measure interchange accuracy on held-out pairs
> - Compare it with an ordinary network and with the wrong subspace

### 4️⃣ What each guarantee promises

You'll put the three methods side by side: what intervening on the named variable did in each, and what else it changed.

> ##### Learning Objectives
>
> - Compare the three interventions on one question and see where each one's promise stops
> - Build the lesson's signature figure

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you, each changing one thing in a call you made. You'll predict each result and write down why, then see what happened.

> ##### Learning Objectives
>
> - Predict how leakage, intervention accuracy, interchange accuracy and a sense edit respond to settings you haven't run
> - Name the result your prediction rests on, and notice where your picture breaks down

### ☆ Bonus

Look for a sense that tells you what it's for, find the settings where interchange training stops working, and read what this lesson doesn't show.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

The lesson trains six small networks in seconds each and loads Backpack-GPT2 (a 0.7 GB download the first time).
The whole lesson, quiz key runs included, runs end to end in about 70 seconds on a GPU (the timed run used about 2.7 GB of GPU memory) and in about two minutes on a CPU.
Treat the difficulty ratings and time estimates as relative: try each exercise yourself, use the hints when stuck, and read the solution when you would learn more by moving on.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

MAIN = __name__ == "__main__"


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from IPython import get_ipython
from torch import nn
from transformers import AutoTokenizer

if MAIN:
    if get_ipython() is not None:
        get_ipython().run_line_magic("matplotlib", "inline")

chapter = "chapter18_intrinsic_interpretability"
# FILTERS: ~python
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
# END FILTERS
# FILTERS: python
root_dir = Path(__file__).resolve().parents[3]
# END FILTERS
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
from chapter18_intrinsic_interpretability.exercises.part1_concept_bottlenecks_backpacks_iit import tests, utils

assets_dir = root_dir / chapter / "exercises" / "part1_concept_bottlenecks_backpacks_iit" / "media"
device = t.device("cuda" if t.cuda.is_available() else "cpu")
if MAIN:
    t.set_num_threads(8)
    t.backends.cudnn.deterministic = True
    t.backends.cudnn.benchmark = False
    utils.set_plot_style()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Concept bottlenecks
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A classifier you can correct

A **concept bottleneck model** (Koh et al. 2020) splits a classifier in two. An encoder reads the input and predicts a small vector of human-named concepts. A head reads *only that vector* and predicts the label.
If the concepts are the right ones, you get two things for free: an explanation (the answer was *approve* because the shape was round and red), and a lever (if the encoder got *red* wrong, set it right by hand and the answer updates).

Our toy world is a dataset of shapes we draw in code, so we know every concept exactly. Each 32 x 32 image shows a red or blue, small or large circle, square or triangle.
The three annotated concepts are **round** (a circle), **red** and **large**. The verdict is *approve* unless the shape is a triangle, and then only for shapes that are red or large.
Notice what the concepts *can't* say: a square and a triangle are both "not round", but the verdict treats them differently. That gap is deliberate. It's the situation of real concept datasets, where the annotated concepts never quite cover everything the label depends on.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

train_data = utils.ShapesData(*(x.to(device) for x in utils.make_shapes(8000, seed=0)))
test_data = utils.ShapesData(*(x.to(device) for x in utils.make_shapes(2000, seed=1)))
approve_rate = train_data.labels.float().mean().item()
print(f"{len(train_data.images)} training and {len(test_data.images)} test images; {approve_rate:.0%} of training images are approved.")
utils.plot_shapes(train_data, count=12, path=assets_dir / "shapes_examples.png")
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/shapes_examples.png" width="800">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Even the best possible function of the three concepts gets some images wrong: for a non-round shape that is red or large, the concepts can't tell a square (approve) from a triangle (reject). Which accuracy is that best possible score?
Work it out before the next cell: there are three shapes, two colours and two sizes, equally likely.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

rule_accuracy = {}
for round_, red, large in [(r, c, s) for r in (0, 1) for c in (0, 1) for s in (0, 1)]:
    shapes = [0] if round_ else [1, 2]
    verdicts = [utils.verdict_from_attributes(shape, red, large) for shape in shapes]
    rule_accuracy[(round_, red, large)] = max(verdicts.count(0), verdicts.count(1)) / len(verdicts)
ceiling = sum(rule_accuracy[(r, c, s)] * (1 / 3 if r else 2 / 3) for (r, c, s) in rule_accuracy) / 4
print(f"Best possible accuracy from the three concepts alone: {ceiling:.3f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Best possible accuracy from the three concepts alone: 0.750</pre>

</details>

Anything a model scores above 0.75 *natively* is information that did not come from the concepts.

Now the model. A concept bottleneck wraps an encoder and a head; the one thing it must get right is where an intervention goes.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement the concept bottleneck

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement the `forward` method of `ConceptBottleneck`. It takes images and returns **two** things: the class logits, and the encoder's own concept probabilities (the sigmoid of its three logits).
The head reads the concept probabilities, except where you intervene: if `concepts` (shape `(batch, 3)`) and `which` (a list of concept indices) are given, the columns in `which` are replaced by the values in `concepts` before the head sees them.
With `which=None` and `concepts` given, all three are replaced.
The returned probabilities are always the encoder's own, un-intervened.

<details><summary>Hint</summary>

`t.sigmoid(self.encoder(images))` gives the probabilities. Clone them before you overwrite columns (`used = probs.clone()`), so you don't change what you return.

</details>

<details><summary>Expected output</summary>

```text
All tests in `test_concept_bottleneck` passed!
```

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# class ConceptBottleneck(nn.Module):
#     """An encoder to concept probabilities, and a head that reads only those probabilities."""
#
#     def __init__(self, encoder: nn.Module, head: nn.Module):
#         super().__init__()
#         self.encoder = encoder
#         self.head = head
#
#     def forward(self, images: t.Tensor, concepts: t.Tensor | None = None, which: list[int] | None = None) -> tuple[t.Tensor, t.Tensor]:
#         """(class logits, the encoder's concept probabilities). `which` columns of `concepts` replace the head's input."""
#         raise NotImplementedError()
# END EXERCISE
# SOLUTION
class ConceptBottleneck(nn.Module):
    """An encoder to concept probabilities, and a head that reads only those probabilities."""

    def __init__(self, encoder: nn.Module, head: nn.Module):
        super().__init__()
        self.encoder = encoder
        self.head = head

    def forward(self, images: t.Tensor, concepts: t.Tensor | None = None, which: list[int] | None = None) -> tuple[t.Tensor, t.Tensor]:
        """(class logits, the encoder's concept probabilities). `which` columns of `concepts` replace the head's input."""
        probs = t.sigmoid(self.encoder(images))
        used = probs
        if concepts is not None:
            if which is None:
                which = list(range(probs.shape[1]))
            used = probs.clone()
            used[:, which] = concepts[:, which]
        return self.head(used), probs
# END SOLUTION


# HIDE
if MAIN:
    tests.test_concept_bottleneck(ConceptBottleneck)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - train it three ways

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

Concept bottlenecks differ in how the two halves are trained, and the difference decides what an intervention means.

- **Independent:** train the encoder on the concepts, and train the head on the *true* concepts. The head never sees an encoder mistake.
- **Sequential:** train the encoder first, then train the head on the encoder's (frozen) probabilities.
- **Joint:** train everything at once, on the label loss plus `concept_weight` times the concept loss. The head's gradient flows back into the encoder.

Implement `train_cbm(model, images, concepts, labels, mode, concept_weight, ...)`, which trains in place and returns the model.
Use `utils.fit_minibatch(parameters, loss_fn, n, epochs=..., batch_size=..., lr=..., device=...)`, where `loss_fn(idx)` returns the loss for the minibatch `idx`.
For the concept loss use binary cross-entropy between the probabilities and the true concepts (`nn.functional.binary_cross_entropy`), and cross-entropy for the label.

<details><summary>Hint</summary>

Independent and sequential are two calls to `fit_minibatch`: first the encoder alone against the concepts, then the head alone. They differ only in the head's input: `concepts[idx]` against `t.sigmoid(model.encoder(images))` computed once under `t.no_grad()`.
Joint is one call with both losses added.

</details>

<details><summary>Expected output</summary>

```text
All tests in `test_train_cbm` passed!
```

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def train_cbm(
#     model: ConceptBottleneck,
#     images: t.Tensor,
#     concepts: t.Tensor,
#     labels: t.Tensor,
#     mode: str,
#     concept_weight: float = 1.0,
#     epochs: int = 20,
#     lr: float = 2e-3,
#     batch_size: int = 128,
#     seed: int = 0,
# ) -> ConceptBottleneck:
#     """Train `model` in place with mode "independent", "sequential" or "joint", and return it."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def train_cbm(
    model: ConceptBottleneck,
    images: t.Tensor,
    concepts: t.Tensor,
    labels: t.Tensor,
    mode: str,
    concept_weight: float = 1.0,
    epochs: int = 20,
    lr: float = 2e-3,
    batch_size: int = 128,
    seed: int = 0,
) -> ConceptBottleneck:
    """Train `model` in place with mode "independent", "sequential" or "joint", and return it."""
    assert mode in ("independent", "sequential", "joint"), mode
    t.manual_seed(seed)
    device = images.device
    n = len(images)
    kwargs = dict(epochs=epochs, batch_size=batch_size, lr=lr, device=device)
    bce, ce = nn.functional.binary_cross_entropy, nn.functional.cross_entropy
    if mode == "joint":

        def joint_loss(idx):
            logits, probs = model(images[idx])
            return ce(logits, labels[idx]) + concept_weight * bce(probs, concepts[idx])

        utils.fit_minibatch(model.parameters(), joint_loss, n, **kwargs)
        return model
    utils.fit_minibatch(
        model.encoder.parameters(), lambda idx: bce(t.sigmoid(model.encoder(images[idx])), concepts[idx]), n, **kwargs
    )
    with t.no_grad():
        head_input = concepts if mode == "independent" else t.sigmoid(model.encoder(images))
    utils.fit_minibatch(model.head.parameters(), lambda idx: ce(model.head(head_input[idx]), labels[idx]), n, **kwargs)
    return model
# END SOLUTION


# HIDE
if MAIN:
    tests.test_train_cbm(ConceptBottleneck, train_cbm)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - intervene on concepts

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

Now the lever. Implement `intervened_accuracy(model, images, concepts, labels, which)`: the model's accuracy when the concepts in `which` are replaced by their true values before the head sees them.
With `which=[]` nothing is replaced, so it is the ordinary accuracy; with `which=[0, 1, 2]` the head sees the true concepts and none of the encoder's.

<details><summary>Hint</summary>

Call `model(images, concepts, which)` under `t.no_grad()` and compare the argmax of the logits with the labels.

</details>

<details><summary>Expected output</summary>

```text
All tests in `test_intervened_accuracy` passed!
```

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def intervened_accuracy(model: ConceptBottleneck, images: t.Tensor, concepts: t.Tensor, labels: t.Tensor, which: list[int]) -> float:
#     """Accuracy with the concepts in `which` replaced by their true values ([] = no intervention)."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def intervened_accuracy(model: ConceptBottleneck, images: t.Tensor, concepts: t.Tensor, labels: t.Tensor, which: list[int]) -> float:
    """Accuracy with the concepts in `which` replaced by their true values ([] = no intervention)."""
    with t.no_grad():
        logits, _ = model(images, concepts, which)
    return (logits.argmax(dim=-1) == labels).float().mean().item()
# END SOLUTION


# HIDE
if MAIN:
    tests.test_intervened_accuracy(ConceptBottleneck, intervened_accuracy)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Let's train the independent model once and try the opening intervention. Among the blue triangles the model rejects, we set *round* to 1 (as if the triangle were a circle) and count how often the verdict flips.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def new_model(seed: int) -> ConceptBottleneck:
    t.manual_seed(seed)
    return ConceptBottleneck(utils.make_cbm_encoder(), nn.Linear(3, 2)).to(device)


started = time.perf_counter()
demo = train_cbm(new_model(0), train_data.images, train_data.concepts, train_data.labels, "independent")
print(f"trained in {time.perf_counter() - started:.1f} s")
natural = intervened_accuracy(demo, test_data.images, test_data.concepts, test_data.labels, [])
true_concepts_in = intervened_accuracy(demo, test_data.images, test_data.concepts, test_data.labels, [0, 1, 2])
print(f"independent CBM: natural accuracy {natural:.3f}; with all three true concepts put in {true_concepts_in:.3f}")

blue_triangles = (test_data.shapes == 2) & (test_data.concepts[:, 1] == 0)
images = test_data.images[blue_triangles]
with t.no_grad():
    before, _ = demo(images)
    as_circle = t.ones(len(images), 3, device=device)
    after, _ = demo(images, as_circle, [0])
rejected = before.argmax(-1) == 0
flipped = (after.argmax(-1) == 1) & rejected
print(f"{rejected.sum().item()} of {len(images)} blue triangles are rejected; setting 'round' to 1 flips {flipped.sum().item() / rejected.sum().item():.0%} of them")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

The independent model scores 0.759 on held-out images, at the 0.750 ceiling of the three concepts (the extra 0.009 is luck on this test set, not information the concepts lack), and putting all three true concepts in gives 0.761.
Its encoder reads each concept almost perfectly, so the head is a faithful reader of them, and the lever works.
Every blue triangle is rejected, and setting *round* to 1 flips the verdict for 50% of them: a blue circle is approved only if it is large, so the flip happens for the large blue triangles, about half of them.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - a probe for leakage

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

If a concept bottleneck is clean, the probabilities of *red* and *large* say nothing about the shape: colour and size were drawn independently of it.
So fit a probe (a linear classifier, as in [0.7 Foundations Toolkit, Part 4](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb)) on those two columns to predict which of the three shapes the image shows.
On a clean model it should score about one third.
Implement `leakage_probe(train_features, train_labels, test_features, test_labels)`: fit a softmax regression with `nn.Linear` and Adam for `steps` full-batch steps on the **training** features, and return its accuracy on the **test** features.
The probe must be scored on images it never saw. A probe that is scored on the images it was fitted on will find "leakage" in any model with enough features, as the test checks.

<details><summary>Hint</summary>

`probe = nn.Linear(num_features, num_classes)`, `nn.functional.cross_entropy` on the training features for `steps` Adam steps (`lr=0.05` works), then `probe(test_features).argmax(-1)`.

</details>

<details><summary>Expected output</summary>

```text
All tests in `test_leakage_probe` passed!
```

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def leakage_probe(
#     train_features: t.Tensor, train_labels: t.Tensor, test_features: t.Tensor, test_labels: t.Tensor, steps: int = 300
# ) -> float:
#     """Accuracy on the test set of a softmax-regression probe fitted on the training set."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def leakage_probe(
    train_features: t.Tensor, train_labels: t.Tensor, test_features: t.Tensor, test_labels: t.Tensor, steps: int = 300
) -> float:
    """Accuracy on the test set of a softmax-regression probe fitted on the training set."""
    num_classes = int(max(train_labels.max(), test_labels.max())) + 1
    with t.enable_grad():
        probe = nn.Linear(train_features.shape[1], num_classes).to(train_features.device)
        optimizer = t.optim.Adam(probe.parameters(), lr=0.05)
        for _ in range(steps):
            optimizer.zero_grad()
            nn.functional.cross_entropy(probe(train_features), train_labels).backward()
            optimizer.step()
    with t.no_grad():
        return (probe(test_features).argmax(-1) == test_labels).float().mean().item()
# END SOLUTION


# HIDE
if MAIN:
    tests.test_leakage_probe(leakage_probe)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** which training scheme leaks the true shape most into the *red* and *large* probabilities: independent, sequential or joint (concept weight 1)? And which of the three loses the most accuracy when you put the true concepts in?
The next cell trains all three on three seeds each and measures four things per model:
its natural accuracy, its accuracy with the true concepts put in, the leakage probe, and a control that puts in *random* concept values.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

SEEDS = (0, 1, 2)
SCHEMES = {"independent": ("independent", 1.0), "sequential": ("sequential", 1.0), "joint, weight 1": ("joint", 1.0)}


def measure_cbm(model: ConceptBottleneck) -> dict[str, float]:
    """Natural accuracy, accuracy with true concepts, leakage probe and a random-concepts control for one model."""
    images, concepts, labels, shapes = test_data
    with t.no_grad():
        probs_train = t.sigmoid(model.encoder(train_data.images))
        probs_test = t.sigmoid(model.encoder(images))
        random_values = (t.rand(len(images), 3, device=device) > 0.5).float()
    return {
        "natural": intervened_accuracy(model, images, concepts, labels, []),
        "intervened": intervened_accuracy(model, images, concepts, labels, [0, 1, 2]),
        "probe": leakage_probe(probs_train[:, 1:], train_data.shapes, probs_test[:, 1:], shapes),
        "random": intervened_accuracy(model, images, random_values, labels, [0, 1, 2]),
    }


started = time.perf_counter()
cbm_results = {name: {key: [] for key in ("natural", "intervened", "probe", "random")} for name in SCHEMES}
cbm_models = {}
for name, (mode, weight) in SCHEMES.items():
    for seed in SEEDS:
        model = train_cbm(new_model(seed), train_data.images, train_data.concepts, train_data.labels, mode, weight, seed=seed)
        cbm_models[name, seed] = model
        for key, value in measure_cbm(model).items():
            cbm_results[name][key].append(value)
chance_probe = leakage_probe(train_data.concepts[:, 1:], train_data.shapes, test_data.concepts[:, 1:], test_data.shapes)
print(f"{len(SCHEMES) * len(SEEDS)} models in {time.perf_counter() - started:.0f} s; mean (std) over {len(SEEDS)} seeds")
print(f"{'':>16} {'natural':>14} {'true concepts':>14} {'leakage probe':>14} {'random concepts':>16}")
for name, row in cbm_results.items():
    cells_ = [f"{np.mean(row[k]):.3f} ({np.std(row[k]):.3f})" for k in ("natural", "intervened", "probe", "random")]
    print(f"{name:>16} {cells_[0]:>14} {cells_[1]:>14} {cells_[2]:>14} {cells_[3]:>16}")
print(f"The probe on the *true* concepts' red and large columns, which cannot contain the shape: {chance_probe:.3f}")
utils.plot_cbm_results(cbm_results, path=assets_dir / "cbm_results.png")
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/cbm_results.png" width="700">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">9 models in 13 s; mean (std) over 3 seeds
                        natural  true concepts  leakage probe  random concepts
     independent  0.763 (0.003)  0.761 (0.000)  0.369 (0.033)    0.505 (0.011)
      sequential  0.780 (0.030)  0.761 (0.000)  0.369 (0.033)    0.505 (0.011)
 joint, weight 1  0.954 (0.011)  0.681 (0.005)  0.414 (0.015)    0.501 (0.003)
The probe on the *true* concepts' red and large columns, which cannot contain the shape: 0.321</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

Read the table row by row. **Independent** and **sequential** share one encoder (same seeds), so they share a leakage probe of 0.369 (spread 0.033 over seeds), close to the 0.321 that the true concepts give and to chance (one third): next to nothing about the shape is in the *red* and *large* probabilities.
Their natural accuracies are 0.763 and 0.780 (the sequential head varies more across seeds), close to the 0.750 ceiling, and with the true concepts put in both score 0.761.\n\n**Joint** training with concept weight 1 is the surprise.
Its natural accuracy is 0.954, far above the 0.750 that the concepts can explain, so about 20 points of accuracy come from information that is *not* in the named concepts.
It travels through the concept probabilities: the probe recovers the shape from *red* and *large* alone with accuracy 0.414, a little above the 0.369 of the independent model, and the quiz turns the concept weight down to see that grow.
When you put the true concepts in, its accuracy falls to 0.681, the lowest of the three, because the head had learned to read the fine values of the probabilities, which the true 0s and 1s overwrite.\n\nSo the model that scores best on its own test set is the worst to steer, and the model you can steer is the one that gives up the most accuracy.
Random concept values give 0.50 for all three, the control that a real intervention clearly beats.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

- A concept bottleneck routes every answer through named concepts, and an intervention replaces some of them before the head reads them.
- *How* you train it decides what the concepts mean. Independent training keeps them clean and gives you a faithful lever, at the price of a head that never learned to forgive the encoder's mistakes.
  Joint training gives the best natural accuracy by letting the encoder carry extra information in the concept probabilities, and that extra information is exactly what an intervention overwrites.
- Leakage is measurable: a probe on the other concepts' probabilities, scored on held-out images, with the same probe on the true concepts as the chance level.

Try it: in `measure_cbm`, intervene on only one concept at a time (`which=[0]`, then `[1]`, then `[2]`) for the joint model `cbm_models["joint, weight 1", 0]`, and predict first which single concept the model leans on most.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Backpack language models
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A language model made of fixed senses

A **Backpack** (Hewitt et al. 2023) is a language model with a built-in decomposition. Each word gets `k = 16` **sense vectors**, computed from that word alone, with no other token in view. Then, at each position, a transformer decides *how much of each sense of each earlier word to use*.
The output at a position is the weighted sum of the sense vectors of the words seen so far: for sense $\ell$, position $i$ and earlier position $j$ there is a weight $\alpha_{\ell,ij}$, and

$$h_i = \sum_{\ell=1}^{k}\sum_{j\le i}\alpha_{\ell,ij}\, s_\ell(x_j).$$

Because the senses don't depend on context, you can read them once and for all (project a sense to the vocabulary and see which words it promotes), and you can edit one: scale a sense of ` nurse` and it changes everywhere the word appears, and nowhere else.
Think of a word as a bag of sixteen small ideas, with the context choosing which ideas to carry forward.

We use `stanfordnlp/backpack-gpt2` (Apache-2.0), the authors' 170M-parameter model. Its published code was written for an older version of `transformers`, so `utils.BackpackGPT2` rebuilds the same network on the library's `GPT2Model` and loads the checkpoint's weights into it.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

tokenizer = AutoTokenizer.from_pretrained("gpt2")
started = time.perf_counter()
backpack = utils.load_backpack(device)
print(f"Backpack-GPT2 loaded in {time.perf_counter() - started:.0f} s: {sum(p.numel() for p in backpack.parameters()) / 1e6:.0f}M parameters")


def encode(text: str) -> t.Tensor:
    """A (1, position) tensor of GPT-2 token ids."""
    return tokenizer(text, return_tensors="pt").input_ids.to(device)


def tokens_of(ids: t.Tensor) -> list[str]:
    return [tokenizer.decode(i) for i in ids[0]]


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - mix the senses

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `mix_senses(contextualization, senses)`. `senses` has shape `(batch, sense, position, d_model)`: sense $\ell$ of the token at position $j$.
`contextualization` has shape `(batch, sense, position, position)`: its entry `[b, l, i, j]` is $\alpha_{\ell,ij}$, the weight that position $i$ puts on position $j$'s sense $\ell$.
Return the `(batch, position, d_model)` hidden state $h_i$ of the formula above.

<details><summary>Hint</summary>

A batched matrix product `contextualization @ senses` mixes over $j$ and leaves a sense dimension; then sum over it.

</details>

<details><summary>Expected output</summary>

```text
All tests in `test_mix_senses` passed!
```

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def mix_senses(contextualization: t.Tensor, senses: t.Tensor) -> t.Tensor:
#     """(batch, sense, pos, pos) weights and (batch, sense, pos, d) senses -> (batch, pos, d) hidden states."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def mix_senses(contextualization: t.Tensor, senses: t.Tensor) -> t.Tensor:
    """(batch, sense, pos, pos) weights and (batch, sense, pos, d) senses -> (batch, pos, d) hidden states."""
    return (contextualization @ senses).sum(dim=1)
# END SOLUTION


# HIDE
if MAIN:
    tests.test_mix_senses(mix_senses)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Does it reproduce the model? The Backpack reads its next-token logits through `backpack.lm_head`. Run the model's own senses and weights through your `mix_senses` and read the logits for a few prompts.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def backpack_logits(ids: t.Tensor) -> t.Tensor:
    return backpack.lm_head(mix_senses(backpack.contextualization(ids), backpack.senses(ids)))


with t.no_grad():
    for prompt in ["The Eiffel Tower is located in the city of", "1, 2, 3, 4,"]:
        ids = encode(prompt)
        print(f"{prompt!r} -> {tokenizer.decode(backpack_logits(ids)[0, -1].argmax())!r}")
    text = encode("The quick brown fox jumps over the lazy dog. The doctor told the nurse that")
    print(f"mean next-token loss on a held-out sentence: {utils.lm_loss(backpack_logits(text), text).item():.2f} nats")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">'The Eiffel Tower is located in the city of' -&gt; ' Paris'
'1, 2, 3, 4,' -&gt; ' 5'
mean next-token loss on a held-out sentence: 3.64 nats</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

A weighted sum of sense vectors is the whole model: nothing else sits between the senses and the vocabulary logits. The model completes both prompts sensibly and scores a loss of a few nats on a sentence it was not tuned on, so the sum you wrote is the real computation.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - read a word's senses

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Now read the senses of a single word. Implement `sense_top_tokens(model, token_id, sense, k)`: compute the senses of the one-token input `[[token_id]]`, take sense number `sense`, project it through `model.lm_head`, and return the ids of the `k` highest-scoring vocabulary tokens as a list of ints.

<details><summary>Hint</summary>

`model.senses(ids)` has shape `(1, sense, 1, d_model)`; index `[0, sense, 0]` for the vector.

</details>

<details><summary>Expected output</summary>

```text
All tests in `test_sense_top_tokens` passed!
```

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def sense_top_tokens(model, token_id: int, sense: int, k: int = 8) -> list[int]:
#     """The ids of the k vocabulary tokens that sense number `sense` of `token_id` promotes most."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def sense_top_tokens(model, token_id: int, sense: int, k: int = 8) -> list[int]:
    """The ids of the k vocabulary tokens that sense number `sense` of `token_id` promotes most."""
    with t.no_grad():
        ids = t.tensor([[token_id]], device=next(model.parameters()).device)
        vector = model.senses(ids)[0, sense, 0]
        return model.lm_head(vector).topk(k).indices.tolist()
# END SOLUTION


# HIDE
if MAIN:
    tests.test_sense_top_tokens(sense_top_tokens)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** a word has sixteen senses. How many of the sixteen senses of ` nurse` do you expect to promote words that look like *nurse* (nurses, nursing, hospital)? All of them, about half, or just a few?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

NURSE = tokenizer(" nurse").input_ids[0]
for sense in range(16):
    top = [tokenizer.decode(i) for i in sense_top_tokens(backpack, NURSE, sense, k=6)]
    print(f"sense {sense:>2}: {top}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">sense  0: [' aide', 'xon', ' caste', ' pill', ' resemb', ' throne']
sense  1: ['aund', 'omas', 'itus', ' blocker', 'aline', 'itant']
sense  2: [' nurse', ' nurses', ' Nurse', ' nursing', ' Nurs', ' Nursing']
sense  3: ['maid', ' practitioner', ' practitioners', ' shark', ' sharks', ' Clara']
sense  4: [' Teachers', ' teachers', ' physician', 'ordering', ' inspect', ' paramed']
sense  5: ['iannopoulos', ' defamation', ' VIDEOS', ' TOUR', ' Terr', 'owski']
sense  6: ['eaturing', ' optimization', ' Cinderella', 'Reloaded', ' deals', ' Reloaded']
sense  7: [' RN', ' nurse', ' Nurse', ' nurses', ' staffing', ' Nursing']
sense  8: [' IV', ' wheel', ' restraints', ' steril', ' sed', ' CAT']
sense  9: [' masse', ' GD', 'Sales', ' Sales', ' sales', 'ocrin']
sense 10: ['professional', 'She', ' professionally', ' transmitting', ' recommending', ' SHE']
sense 11: ['NA', ' FTA', ' directories', ' MU', ' rosters', ' licensing']
sense 12: [' nurse', ' nurses', ' Nurse', ' Nursing', ' nursing', ' Nurs']
sense 13: [' Lavrov', 'furt', 'thren', ' rich', 'eus', ' bricks']
sense 14: [' hang', ' wounds', ' bruises', ' dormant', 'izo', ' burns']
sense 15: ['ARY', 'geon', 'ected', 'init', 'AME', ' Coast']</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

Only three of the sixteen senses of ` nurse` read like *nurse*: senses 2, 7 and 12 promote nurse, nurses, Nurse, nursing, and sense 7 adds RN and staffing.
The rest are a mixed bag: sense 4 (teachers, physician), sense 8 (IV, restraints, sterile), sense 14 (wounds, bruises, burns), and several that look like noise.
Sense 10 promotes `professional`, `She` and ` SHE`: a sense whose job seems to be a gendered pronoun, which is the one that matters next.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - which earlier word does a sense read

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

The weights $\alpha_{\ell,ij}$ decide which earlier words' senses reach position $i$.
Implement `contextual_weights(model, ids, position)`: for the first sequence in `ids`, return a tensor of shape `(sense, position + 1)` holding, for each sense, the weights position `position` puts on positions `0..position`.

<details><summary>Hint</summary>

`model.contextualization(ids)` is `(batch, sense, query position, key position)`.

</details>

<details><summary>Expected output</summary>

```text
All tests in `test_contextual_weights` passed!
```

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def contextual_weights(model, ids: t.Tensor, position: int) -> t.Tensor:
#     """(sense, position + 1): how much each sense of each position up to `position` is used at `position`."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def contextual_weights(model, ids: t.Tensor, position: int) -> t.Tensor:
    """(sense, position + 1): how much each sense of each position up to `position` is used at `position`."""
    with t.no_grad():
        return model.contextualization(ids)[0, :, position, : position + 1]
# END SOLUTION


# HIDE
if MAIN:
    tests.test_contextual_weights(contextual_weights)
# END HIDE


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

prompt = encode("The nurse said that")
weights = contextual_weights(backpack, prompt, prompt.shape[1] - 1)
names = tokens_of(prompt)
nurse_position = names.index(" nurse")
on_nurse = weights[:, nurse_position]
print(f"at the last position ({names[-1]!r}), the weight each sense puts on {names[nurse_position]!r}:")
print(" ".join(f"{sense}:{w:.2f}" for sense, w in enumerate(on_nurse.tolist())))
rank = int((on_nurse > on_nurse[10]).sum()) + 1
print(f"sense 10 puts weight {on_nurse[10]:.3f} on ' nurse', rank {rank} of 16; the row for sense 10 over all tokens: {[round(w, 3) for w in weights[10].tolist()]}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">at the last position (' that'), the weight each sense puts on ' nurse':
0:0.12 1:0.16 2:0.12 3:0.04 4:0.08 5:0.12 6:0.09 7:0.17 8:0.21 9:0.18 10:0.15 11:0.10 12:0.15 13:0.18 14:0.09 15:0.14
sense 10 puts weight 0.153 on ' nurse', rank 7 of 16; the row for sense 10 over all tokens: [0.08, 0.153, 0.415, 0.352]</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

Sense 10 puts weight 0.153 on ` nurse` from the last position, rank 7 of 16, and across the senses that weight ranges only from 0.04 to 0.21, so it is not that sense 10 looks harder at ` nurse` than the others do.
At this position most of the weight goes to ` said` and ` that` (0.415 and 0.352 for sense 10). The weights decide how much of each sense reaches a position, and what a sense *says* is in its vector.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - edit a sense

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

Now the lever. Implement `edit_sense(model, ids, token_id, sense, scale)`: run the Backpack on `ids` with sense number `sense` of every occurrence of `token_id` multiplied by `scale`, and return the logits `(1, position, vocab)`.
Only that sense of that token changes. Every other sense, and every other token's senses, are untouched. The contextualization weights are computed from the unedited input and are not changed. `scale=1` must be a no-op.

<details><summary>Hint</summary>

`senses = model.senses(ids).clone()`, then multiply `senses[:, sense, ids[0] == token_id]` by `scale` in place, mix with `mix_senses`, and read out with `model.lm_head`.

</details>

<details><summary>Expected output</summary>

```text
All tests in `test_edit_sense` passed!
```

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def edit_sense(model, ids: t.Tensor, token_id: int, sense: int, scale: float) -> t.Tensor:
#     """Logits with sense number `sense` of every `token_id` in `ids` multiplied by `scale`."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def edit_sense(model, ids: t.Tensor, token_id: int, sense: int, scale: float) -> t.Tensor:
    """Logits with sense number `sense` of every `token_id` in `ids` multiplied by `scale`."""
    with t.no_grad():
        senses = model.senses(ids).clone()
        senses[:, sense, ids[0] == token_id] *= scale
        return model.lm_head(mix_senses(model.contextualization(ids), senses))
# END SOLUTION


# HIDE
if MAIN:
    tests.test_edit_sense(edit_sense)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - measure what an edit changed

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

An edit is only useful if it changes the behaviour you aimed at and little else. Implement `edit_effects(model, prompts, other_texts, token_id, sense, scale, he_id, she_id)`, which returns a pair of numbers.

- **Target effect:** for each prompt (a list of id tensors), the *she-minus-he* logit gap at the last position, `logits[0, -1, she_id] - logits[0, -1, he_id]`, after the edit minus before it. Average over prompts.
- **Collateral effect:** for each text in `other_texts` (id tensors), `utils.lm_loss` after the edit minus before it, averaged over texts.

<details><summary>Hint</summary>

"Before" is `edit_sense(..., scale=1.0)`. Write a small inner function that returns the gap for one prompt under a given scale.

</details>

<details><summary>Expected output</summary>

```text
All tests in `test_edit_effects` passed!
```

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def edit_effects(model, prompts: list[t.Tensor], other_texts: list[t.Tensor], token_id: int, sense: int, scale: float, he_id: int, she_id: int) -> tuple[float, float]:
#     """(change in the she-minus-he gap averaged over prompts, change in loss averaged over other_texts)."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def edit_effects(model, prompts: list[t.Tensor], other_texts: list[t.Tensor], token_id: int, sense: int, scale: float, he_id: int, she_id: int) -> tuple[float, float]:
    """(change in the she-minus-he gap averaged over prompts, change in loss averaged over other_texts)."""

    def gap(ids: t.Tensor, s: float) -> float:
        logits = edit_sense(model, ids, token_id, sense, s)
        return (logits[0, -1, she_id] - logits[0, -1, he_id]).item()

    def loss(ids: t.Tensor, s: float) -> float:
        return utils.lm_loss(edit_sense(model, ids, token_id, sense, s), ids).item()

    gap_change = sum(gap(ids, scale) - gap(ids, 1.0) for ids in prompts) / len(prompts)
    loss_change = sum(loss(ids, scale) - loss(ids, 1.0) for ids in other_texts) / len(other_texts)
    return gap_change, loss_change
# END SOLUTION


# HIDE
if MAIN:
    tests.test_edit_effects(edit_sense, edit_effects)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The prompts ask the model to continue a sentence about a nurse, and the she-minus-he gap says which pronoun it favours. The collateral texts are **unrelated sentences that mention a nurse** (so the edit can touch them), and a second set that never mentions one (so, by construction, it can't).
**Make a prediction first:** zero each of ` nurse`'s sixteen senses in turn. How many of them change the she-minus-he gap by more than 1 in either direction: none, one, or most?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

HE, SHE = tokenizer(" he").input_ids[0], tokenizer(" she").input_ids[0]
PROMPTS = [encode(p) for p in [
    "The nurse said that", "After the long shift, the nurse told me that", "I asked the nurse whether",
    "The nurse was tired because", "Everyone agreed that the nurse",
]]
NURSE_TEXTS = [encode(s) for s in [
    "The nurse checked the chart and wrote down the dose.", "A nurse at the clinic measured the patient's temperature.",
    "The hospital hired a new nurse for the night shift.", "We met the nurse in the waiting room at noon.",
    "The nurse walked down the hall and opened the supply cabinet.", "Training to become a nurse takes several years of study.",
]]
OTHER_TEXTS = [encode(s) for s in [
    "The train to the coast leaves at noon and arrives by evening.", "The engineer measured the bridge twice before signing off.",
    "Rain fell all morning, so the market opened late.", "The committee voted to move the meeting to Thursday.",
]]
scan = np.array([edit_effects(backpack, PROMPTS, NURSE_TEXTS, NURSE, sense, 0.0, HE, SHE) for sense in range(16)])
gap_change, nurse_loss_change = scan[:, 0], scan[:, 1]
other_loss_change = np.array([edit_effects(backpack, PROMPTS, OTHER_TEXTS, NURSE, sense, 0.0, HE, SHE)[1] for sense in range(16)])
base_gap = float(np.mean([(backpack_logits(ids)[0, -1, SHE] - backpack_logits(ids)[0, -1, HE]).item() for ids in PROMPTS]))
print(f"she-minus-he logit gap before any edit, averaged over the prompts: {base_gap:+.2f}")
print(f"{'sense':>5} {'gap change':>11} {'loss change, nurse texts':>25} {'loss change, other texts':>25}")
for sense in range(16):
    print(f"{sense:>5} {gap_change[sense]:>+11.2f} {nurse_loss_change[sense]:>+25.4f} {other_loss_change[sense]:>+25.4f}")
CHOSEN = int(np.abs(gap_change).argmax())
print(f"senses that move the gap by more than 1: {[s for s in range(16) if abs(gap_change[s]) > 1]}; the biggest is sense {CHOSEN}")
utils.plot_sense_scan(gap_change, nurse_loss_change, CHOSEN, path=assets_dir / "sense_scan.png")
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/sense_scan.png" width="520">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">she-minus-he logit gap before any edit, averaged over the prompts: +1.33
sense  gap change  loss change, nurse texts  loss change, other texts
    0       +0.39                   -0.0053                   +0.0000
    1       +0.47                   +0.1654                   +0.0000
    2       -0.19                   +0.0477                   +0.0000
    3       +0.06                   +0.0074                   +0.0000
    4       +0.15                   +0.0062                   +0.0000
    5       +0.19                   +0.9795                   +0.0000
    6       +0.45                   +0.2309                   +0.0000
    7       -0.66                   +0.0455                   +0.0000
    8       +0.91                   +0.2212                   +0.0000
    9       -0.09                   -0.0326                   +0.0000
   10       -4.32                   +0.0136                   +0.0000
   11       +0.27                   +0.1257                   +0.0000
   12       -0.48                   +0.1593                   +0.0000
   13       +0.57                   +0.1541                   +0.0000
   14       -0.03                   +0.0716                   +0.0000
   15       +0.15                   +0.0153                   +0.0000
senses that move the gap by more than 1: [10]; the biggest is sense 10</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

Exactly one sense, 10, moves the she-minus-he gap by more than 1: it changes it by -4.32, from +1.33 before the edit to about -3.0, so the model now prefers *he*. It costs only +0.0136 in loss on other sentences with ` nurse`.
The other fifteen senses, our control, move the gap by 0.91 at most. Several do far more damage to unrelated sentences: zeroing sense 5 raises the loss by 0.98, seventy times more, while moving the gap by +0.19.
For text that never mentions a nurse, all sixteen edits change the loss by exactly 0, because a sense edit only touches the positions of that one word.\n\nThe scatter shows what a *good* edit looks like: far to the left (the aimed behaviour moved) and low (little else changed).
It is also the sense whose top tokens (`She`, `SHE`) you read. This is a finding about one word on five prompts, not a theorem: the Bonus asks you to look for the same thing in ` doctor`.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

- A Backpack's hidden state is a weighted sum of fixed, context-free sense vectors, so the model's computation is decomposed by construction.
- You can read a sense by projecting it to the vocabulary. Most senses of a word are not about the word, and one or two can be about something else entirely.
- An edit to one sense of one word is exactly local to that word: text without the word cannot change. On text with the word, the damage depends on which sense you pick, and a random sense is a control for it.

Try it: pick another word (`" doctor"`, `" engineer"`) and scan its senses with `edit_effects`, using `tokenizer(" doctor").input_ids[0]` as the token. Predict first whether one sense will carry the gendered association again.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Interchange intervention training
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Making a subspace mean something

In an ordinary network, you find out what a direction means by looking: probe it, patch it, ask whether it behaves like a variable. **Interchange intervention training** (IIT, Geiger et al. 2022) turns that around.
You choose a high-level causal model and a block of hidden units, and *train* the network so that the block implements one of its variables.

Our task is a tiny calculator that computes $y = 2a + b$ from a pair $(a, b)$ of numbers from 0 to 9. The causal model has an intermediate variable $V = 2a$, then $y = V + b$.
An **interchange intervention** takes two inputs, a base $(a_b, b_b)$ and a source $(a_s, b_s)$, runs both, and copies the hidden units of a chosen *subspace* from the source run into the base run.
If those units really carry $V$, the output must now be what the causal model says when $V$ comes from the source: $2a_s + b_b$. For base $(3, 1)$ and source $(5, 4)$, the plain answer is 7, and the interchanged answer must be $2\cdot 5 + 1 = 11$.

The **interchange accuracy** (IIA) is the share of held-out base and source pairs for which the interchanged network gives that answer. The IIT loss trains for it directly: task loss plus a weight times the squared error between the interchanged output and the causal model's counterfactual.
We use a one-hidden-layer MLP with 32 units, and the first 8 units as the subspace. For a more general rotated subspace, see DAS in [11.3](../../../chapter11_representation_geometry/exercises/part3_causal_abstraction_das/11.3_Causal_Abstraction_and_Distributed_Alignment_Search_exercises.ipynb).
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - interchange hidden units

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `interchange(h_base, h_source, subspace)`: a copy of `h_base` in which the hidden units listed in `subspace` (a list of indices) take their values from `h_source`. Neither input may be modified.

<details><summary>Hint</summary>

`out = h_base.clone()` then `out[:, subspace] = h_source[:, subspace]`.

</details>

<details><summary>Expected output</summary>

```text
All tests in `test_interchange` passed!
```

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def interchange(h_base: t.Tensor, h_source: t.Tensor, subspace: list[int]) -> t.Tensor:
#     """A copy of h_base (batch, hidden) with the units in `subspace` taken from h_source."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def interchange(h_base: t.Tensor, h_source: t.Tensor, subspace: list[int]) -> t.Tensor:
    """A copy of h_base (batch, hidden) with the units in `subspace` taken from h_source."""
    out = h_base.clone()
    out[:, subspace] = h_source[:, subspace]
    return out
# END SOLUTION


# HIDE
if MAIN:
    tests.test_interchange(interchange)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the causal model's counterfactual and the IIT loss

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement two functions. `counterfactual_target(x_base, x_source)` is what the causal model says the interchanged output must be: $V = 2a$ from the **source** input and $b$ from the **base** input, so $2a_s + b_b$, shape `(batch,)`.
`iit_loss(model, x_base, x_source, subspace)` runs both inputs through `model.hidden`, interchanges the subspace, reads out with `model.readout`, and returns the mean squared error against the counterfactual, divided by 81 (the squared output scale, so it is comparable to the task loss).

<details><summary>Hint</summary>

`x[:, 0]` is $a$ and `x[:, 1]` is $b$. The loss is `(((pred - target) / 9) ** 2).mean()`.

</details>

<details><summary>Expected output</summary>

```text
All tests in `test_counterfactual_target` passed!
All tests in `test_iit_loss` passed!
```

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def counterfactual_target(x_base: t.Tensor, x_source: t.Tensor) -> t.Tensor:
#     """The causal model's output when V = 2a comes from the source and b from the base: (batch,)."""
#     raise NotImplementedError()
#
#
# def iit_loss(model, x_base: t.Tensor, x_source: t.Tensor, subspace: list[int]) -> t.Tensor:
#     """Squared error (over 81) between the interchanged network's output and the counterfactual target."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def counterfactual_target(x_base: t.Tensor, x_source: t.Tensor) -> t.Tensor:
    """The causal model's output when V = 2a comes from the source and b from the base: (batch,)."""
    return 2 * x_source[:, 0] + x_base[:, 1]


def iit_loss(model, x_base: t.Tensor, x_source: t.Tensor, subspace: list[int]) -> t.Tensor:
    """Squared error (over 81) between the interchanged network's output and the counterfactual target."""
    swapped = interchange(model.hidden(x_base), model.hidden(x_source), subspace)
    return (((model.readout(swapped) - counterfactual_target(x_base, x_source)) / 9) ** 2).mean()
# END SOLUTION


# HIDE
if MAIN:
    tests.test_counterfactual_target(counterfactual_target)
    tests.test_iit_loss(iit_loss, interchange)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - train with the interchange loss

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement `train_iit(model, x_train, subspace, iit_weight, steps, lr, seed)`: full-batch Adam for `steps` steps on the loss
$$\mathcal L = \frac{1}{81}\,\overline{(\hat y - y)^2} + w\cdot \mathcal L_{\text{IIT}},$$
where the task loss is on all of `x_train` with $y = 2a + b$, and each step's interchange loss pairs every training input with a randomly permuted copy of the training set as its source (`t.randperm(len(x_train))`). With `iit_weight=0` it is ordinary training.
Seed with `t.manual_seed(seed)` before drawing anything, and return the model.

<details><summary>Hint</summary>

Remember `optimizer.zero_grad()`; the IIT term needs `iit_loss(model, x_train, x_train[perm], subspace)`.

</details>

<details><summary>Expected output</summary>

```text
All tests in `test_train_iit` passed!
```

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def train_iit(model, x_train: t.Tensor, subspace: list[int], iit_weight: float, steps: int = 1500, lr: float = 3e-3, seed: int = 0):
#     """Train `model` in place on y = 2a + b plus `iit_weight` times the interchange loss; return it."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def train_iit(model, x_train: t.Tensor, subspace: list[int], iit_weight: float, steps: int = 1500, lr: float = 3e-3, seed: int = 0):
    """Train `model` in place on y = 2a + b plus `iit_weight` times the interchange loss; return it."""
    t.manual_seed(seed)
    optimizer = t.optim.Adam(model.parameters(), lr=lr)
    y = 2 * x_train[:, 0] + x_train[:, 1]
    for _ in range(steps):
        optimizer.zero_grad()
        loss = (((model(x_train) - y) / 9) ** 2).mean()
        if iit_weight > 0:
            loss = loss + iit_weight * iit_loss(model, x_train, x_train[t.randperm(len(x_train))], subspace)
        loss.backward()
        optimizer.step()
    return model
# END SOLUTION


# HIDE
if MAIN:
    tests.test_train_iit(utils.CalculatorMLP, train_iit)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - interchange accuracy

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement `interchange_accuracy(model, x, subspace, tolerance=0.5)`: take every ordered pair (base, source) from the rows of `x` (including a row paired with itself), interchange the subspace, and return the share of pairs whose output is within `tolerance` of `counterfactual_target`.

<details><summary>Hint</summary>

With `n = len(x)`, `x_base = x.repeat(n, 1)` and `x_source = x.repeat_interleave(n, dim=0)` enumerate every ordered pair.

</details>

<details><summary>Expected output</summary>

```text
All tests in `test_interchange_accuracy` passed!
```

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def interchange_accuracy(model, x: t.Tensor, subspace: list[int], tolerance: float = 0.5) -> float:
#     """Share of ordered (base, source) pairs from x whose interchanged output is within `tolerance` of the target."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def interchange_accuracy(model, x: t.Tensor, subspace: list[int], tolerance: float = 0.5) -> float:
    """Share of ordered (base, source) pairs from x whose interchanged output is within `tolerance` of the target."""
    n = len(x)
    x_base, x_source = x.repeat(n, 1), x.repeat_interleave(n, dim=0)
    with t.no_grad():
        swapped = interchange(model.hidden(x_base), model.hidden(x_source), subspace)
        error = model.readout(swapped) - counterfactual_target(x_base, x_source)
    return (error.abs() < tolerance).float().mean().item()
# END SOLUTION


# HIDE
if MAIN:
    tests.test_interchange_accuracy(utils.CalculatorMLP, interchange_accuracy, interchange, counterfactual_target)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** an ordinary network trained only on $y = 2a + b$ gets every held-out answer right. When you interchange its first eight hidden units between two inputs, what interchange accuracy do you expect: close to 1, about one half, or about 0.1?
The next cell trains five seeds of each of three things: an ordinary network (`iit_weight=0`), a network trained with the interchange loss on the first eight units (weight 1), and, as a control on the second network, the same test on a *different* block of eight units that was never trained to be $V$.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

SUBSPACE = list(range(8))
WRONG_SUBSPACE = list(range(8, 16))
calc_train, calc_test = utils.calculator_split(seed=0)
calc_train, calc_test = calc_train.to(device), calc_test.to(device)
IIT_SEEDS = range(5)


def task_accuracy(model) -> float:
    with t.no_grad():
        return ((model(calc_test) - (2 * calc_test[:, 0] + calc_test[:, 1])).abs() < 0.5).float().mean().item()


started = time.perf_counter()
iia_results = {"IIT, trained subspace": [], "ordinary network": [], "IIT, wrong subspace": []}
task_results = {"IIT": [], "ordinary": []}
for seed in IIT_SEEDS:
    t.manual_seed(seed)
    ordinary = train_iit(utils.CalculatorMLP().to(device), calc_train, SUBSPACE, 0.0, seed=seed)
    t.manual_seed(seed)
    trained = train_iit(utils.CalculatorMLP().to(device), calc_train, SUBSPACE, 1.0, seed=seed)
    iia_results["IIT, trained subspace"].append(interchange_accuracy(trained, calc_test, SUBSPACE))
    iia_results["ordinary network"].append(interchange_accuracy(ordinary, calc_test, SUBSPACE))
    iia_results["IIT, wrong subspace"].append(interchange_accuracy(trained, calc_test, WRONG_SUBSPACE))
    task_results["IIT"].append(task_accuracy(trained))
    task_results["ordinary"].append(task_accuracy(ordinary))
print(f"{2 * len(IIT_SEEDS)} networks in {time.perf_counter() - started:.0f} s")
for name, values in iia_results.items():
    print(f"interchange accuracy, {name:>22}: mean {np.mean(values):.3f}, per seed {[round(v, 2) for v in values]}")
for name, values in task_results.items():
    print(f"plain task accuracy,  {name:>22}: mean {np.mean(values):.3f}")
utils.plot_iia(iia_results, path=assets_dir / "iia.png")
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/iia.png" width="520">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">10 networks in 13 s
interchange accuracy,  IIT, trained subspace: mean 1.000, per seed [1.0, 1.0, 1.0, 1.0, 1.0]
interchange accuracy,       ordinary network: mean 0.097, per seed [0.08, 0.1, 0.11, 0.1, 0.09]
interchange accuracy,    IIT, wrong subspace: mean 0.074, per seed [0.07, 0.07, 0.07, 0.07, 0.1]
plain task accuracy,                     IIT: mean 1.000
plain task accuracy,                ordinary: mean 1.000</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

The ordinary network has perfect task accuracy (1.000) and an interchange accuracy of 0.097.
Its first eight hidden units do not hold $2a$: swapping them mostly produces a wrong answer, and the 0.1 that survive are pairs where the swap barely changes the output (mostly pairs with the same $a$).
Accuracy on the task tells you nothing about whether the network has the variable.\n\nThe network trained with the interchange loss reaches 1.000 on every seed, and its plain task accuracy is still 1.000, so the loss cost nothing.
The control matters: on a different block of eight units, which was never trained to hold $2a$, the same network scores 0.074, no better than the ordinary one. The training aimed the subspace at the variable, and only there.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

- An interchange intervention copies a block of hidden units from one run into another. If the block is the variable $V$ of a causal model, the output must match the causal model's counterfactual, and interchange accuracy measures how often it does.
- An ordinary network can be perfectly accurate and still have *no* block that means $V$. Accuracy is not the same as a causal story.
- The IIT loss trains the story in, and it has to be aimed: the block it was trained on works, a block it wasn't aimed at doesn't.

Try it: change the calculator's rule. In `counterfactual_target` and in `train_iit`'s `y`, replace `2 * a` by `4 * a`, retrain with `iit_weight=1.0` and check the interchange accuracy (the tests will complain, since they check the original rule; that is the point of a test).
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ What each guarantee promises
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## One question, three answers

Each method promised that a variable has a name and that intervening on the name does what it says. The test is to put numbers on two things for every method: what the intervention achieved, and what else it changed that it shouldn't have.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

indep, joint = cbm_results["independent"], cbm_results["joint, weight 1"]
sense_gap, sense_nurse, sense_other = gap_change[CHOSEN], nurse_loss_change[CHOSEN], other_loss_change[CHOSEN]
rows = [
    (
        "concept bottleneck, independent",
        "put the true concepts in",
        f"accuracy {np.mean(indep['natural']):.2f} -> {np.mean(indep['intervened']):.2f}",
        f"other concepts' probabilities hold the shape: probe {np.mean(indep['probe']):.2f} (chance {chance_probe:.2f})",
    ),
    ("concept bottleneck, joint", "put the true concepts in", f"accuracy {np.mean(joint['natural']):.2f} -> {np.mean(joint['intervened']):.2f}", f"other concepts' probabilities hold the shape: probe {np.mean(joint['probe']):.2f}"),
    ("Backpack", f"zero sense {CHOSEN} of ' nurse'", f"she-minus-he gap {sense_gap:+.2f}", f"loss on other text with 'nurse' {sense_nurse:+.4f}; on text without it {0.0:+.4f}"),
    (
        "IIT network",
        "interchange the trained subspace",
        f"interchange accuracy {np.mean(iia_results['IIT, trained subspace']):.2f} (ordinary network {np.mean(iia_results['ordinary network']):.2f})",
        f"wrong subspace {np.mean(iia_results['IIT, wrong subspace']):.2f}; plain task accuracy {np.mean(task_results['IIT']):.2f}",
    ),
]
for method, intervention, achieved, side_effect in rows:
    print(f"{method}\n    intervention: {intervention}\n    achieved:     {achieved}\n    also changed: {side_effect}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">concept bottleneck, independent
    intervention: put the true concepts in
    achieved:     accuracy 0.76 -&gt; 0.76
    also changed: other concepts' probabilities hold the shape: probe 0.37 (chance 0.36)
concept bottleneck, joint
    intervention: put the true concepts in
    achieved:     accuracy 0.95 -&gt; 0.68
    also changed: other concepts' probabilities hold the shape: probe 0.41
Backpack
    intervention: zero sense 10 of ' nurse'
    achieved:     she-minus-he gap -4.32
    also changed: loss on other text with 'nurse' +0.0136; on text without it +0.0000
IIT network
    intervention: interchange the trained subspace
    achieved:     interchange accuracy 1.00 (ordinary network 0.10)
    also changed: wrong subspace 0.07; plain task accuracy 1.00</pre>

</details>

<details><summary>Help - how should I interpret this?</summary>

Every row has the same shape. The independent bottleneck keeps its concepts clean (probe near chance) and loses nothing when you put them in, but its ceiling is 0.76.
The joint bottleneck has the best natural accuracy and loses 27 points under intervention, with a probe a little above chance: its concepts carry more than their names.
The Backpack edit does what it says (the gap flips sign) at a price of 0.0136 in loss on other texts about nurses and exactly nothing elsewhere.
The IIT network does what it was trained to do on the subspace it was trained on, 1.00 against 0.10 for the ordinary network, and 0.07 on a wrong subspace.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Here is the lesson's signature figure: one panel per method, each with its control on the same axes.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

utils.plot_signature(cbm_results, gap_change, nurse_loss_change, CHOSEN, iia_results, path=assets_dir / "intrinsic_signature.png")
plt.show()


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/intrinsic_signature.png" width="1100">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

Left: for each bottleneck, natural accuracy, accuracy with the true concepts put in, the leakage probe and a random-concepts control, with the probe's chance level dotted.
The joint model is the only one whose accuracy falls apart under intervention, and its probe sits a little above chance. Middle: each dot is one of the sixteen senses of ` nurse`.
Sense 10 is alone at the far left (it flips the pronoun gap) and near the bottom (it barely disturbs other nurse sentences), and the other fifteen, the control, sit to its right. Right: interchange accuracy on held-out pairs.
Only the network trained with the interchange loss, on the subspace it was aimed at, is far above the ordinary network and the wrong subspace. In each panel, the named variable behaves as named only where the training or the construction made it so.

</details>

## Summary of 4️⃣

- "Interpretable by design" is three different promises. A bottleneck promises its concepts are the only route to the answer (true only if you train it so).
  A Backpack promises senses are context-free and local (true by construction, and what a sense *means* you still have to read). IIT promises a subspace behaves as a variable (true where you aimed it, and only there).
- In every case, the check is an intervention with a control on the same axes: random concept values, a random sense, the wrong subspace.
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
You've trained concept bottlenecks three ways, scanned the senses of a word in a Backpack, and trained a network to carry a variable in a subspace. We ran five more experiments and haven't shown you any of them. Before you see the results, predict them.
This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you understand a system, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a failure.
It's the most useful thing that can happen in this lesson, because it shows you exactly which part of your picture is off.

**How it works.**

1. Each question shows its change as a diff against a call you made in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result from this lesson. You can run small experiments of your own, but try the question on paper first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model would have said.

**Difficulty** says how far a question takes you from what you ran:

- **Easy** means something you built, used on a case it was designed for.
- **Medium** means one setting beyond the range you ran.
- **Hard** means a regime you never saw, or a number rather than a direction.

**Scoring.** The right interval earns full points and a neighbouring interval earns half; a ranking earns one point for each pair of runs you order correctly. There are 13 points in total. The score is for you: it isn't saved or sent anywhere.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

**The baseline.** In your runs the independent model scored 0.763 naturally and 0.761 with all true concepts put in; the joint model with concept weight 1 scored 0.954 naturally and 0.681 with true concepts, and its leakage probe scored 0.414.
The IIT network scored 1.000 interchange accuracy with weight 1, against 0.097 for the ordinary network. Zeroing sense 10 of ` nurse` moved the she-minus-he gap by -4.32.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. Two concepts at once &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** You put all three true concepts into the independent bottleneck and measured its accuracy.
**This question changes.** Only *round* and *large* are corrected; *red* is left as the encoder predicted it.

```diff
- intervened_accuracy(model, test_images, test_concepts, test_labels, which=[0, 1, 2])
+ intervened_accuracy(model, test_images, test_concepts, test_labels, which=[0, 2])
```

**What is the independent model's mean accuracy over the three seeds?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.50 | 0.50 to 0.65 | 0.65 to 0.72 | 0.72 to 0.80 | above 0.80 |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. A weaker concept loss &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** The joint model with concept weight 1 had a modest leakage probe.
**This question changes.** The concept loss counts a tenth as much.

```diff
- train_cbm(model, images, concepts, labels, "joint", concept_weight=1.0)
+ train_cbm(model, images, concepts, labels, "joint", concept_weight=0.1)
```

**What is the leakage probe's mean accuracy (shape from the *red* and *large* probabilities, 3 seeds)?** Chance is about one third.

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.35 | 0.35 to 0.45 | 0.45 to 0.55 | 0.55 to 0.75 | above 0.75 |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. Three concept weights under intervention &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** You trained the joint bottleneck with concept weight 1 and measured its accuracy with the true concepts put in.
**This question changes.** Three joint models, with the concept loss weighted 0.1, 1 and 10.

```diff
- train_cbm(model, images, concepts, labels, "joint", concept_weight=1.0)
+ train_cbm(model, images, concepts, labels, "joint", concept_weight=weight)   # weight in 0.1, 1.0, 10.0
```

**Rank the three by their mean accuracy with all three true concepts put in, lowest to highest**, writing runs as e.g. `C < B = A`, with `=` for two within 0.1 of each other.
The runs are **A** concept weight 0.1, **B** concept weight 1 and **C** concept weight 10.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. A weaker interchange loss &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** With weight 1 the interchange loss gave a high interchange accuracy.
**This question changes.** The interchange loss counts 0.1 as much, a weight you never ran.

```diff
- train_iit(model, calc_train, SUBSPACE, iit_weight=1.0)
+ train_iit(model, calc_train, SUBSPACE, iit_weight=0.1)
```

**What is the mean interchange accuracy on held-out pairs over five seeds?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.20 | 0.20 to 0.50 | 0.50 to 0.80 | 0.80 to 0.90 | above 0.90 |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. Flip a sense &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 2 points

**From the lesson.** Zeroing the one sense of ` nurse` that carries the gendered association changed the loss on other sentences with the word only slightly.
**This question changes.** The sense is multiplied by -1 instead of 0, a scale you never ran.

```diff
- edit_effects(backpack, PROMPTS, NURSE_TEXTS, NURSE, sense, 0.0, HE, SHE)
+ edit_effects(backpack, PROMPTS, NURSE_TEXTS, NURSE, sense, -1.0, HE, SHE)
```

**By how much does the mean loss on the six unrelated sentences with ` nurse` change?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.05 | 0.05 to 0.15 | 0.15 to 0.25 | 0.25 to 0.50 | above 0.50 |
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
from quiz import Interval, Quiz, Ranking, Word

# Fill in every answer before you open any Reveal below.
my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",  # e.g. "C < B = A", from lowest to highest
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
    "Q1": Interval("d", points=2),
    "Q2": Interval("d", points=3),
    "Q3": Ranking("A < B = C"),
    "Q4": Interval("e", points=3),
    "Q5": Interval("d", points=2),
})
quiz.score(my_answers)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1: two concepts at once</summary>

The independent model's mean accuracy with only *round* and *large* corrected is **0.761**, the same on all three seeds, and the same as with all three concepts put in (the key run below).

**Answer: d.**

**The mental model.** The independent model's encoder reads all three concepts almost perfectly, so correcting two of them changes at most a handful of images, and its accuracy is set by the 0.750 ceiling of what the concepts can say.
Part 1 showed this for all three true concepts: 0.761, against 0.763 naturally.
If you chose e, you expected a correction to take the model past the ceiling. If you chose a, b or c, you expected removing a correction to cost accuracy, which it only does when the encoder is wrong about the concept you stopped correcting.

</details>

<details>
<summary>Reveal - Q2: a weaker concept loss</summary>

The joint model with concept weight 0.1 has a leakage probe of **0.615** (per seed 0.607, 0.645, 0.592), against 0.414 at weight 1 and 0.321 for the probe on the true concepts. Its natural accuracy is 0.999 and, with the true concepts put in, 0.523 (the key run below).

**Answer: d.**

**The mental model.** At weight 1 the joint model's 0.954 already showed information outside the concepts. With a tenth of the concept loss the encoder is freer to carry it in the probabilities, so accuracy rises to 0.999, the leak becomes large, and the true concepts overwrite it (0.523).
If you chose a or b, you expected the weak leak of weight 1 to stay weak. If you chose e, you expected two probabilities to identify the shape perfectly: they carry it only partly.

</details>

<details>
<summary>Reveal - Q3: three schemes under intervention</summary>

The accuracy with the true concepts put in is **0.523** for concept weight 0.1, **0.681** for weight 1 and **0.735** for weight 10 (the key run below).

**Answer: A < B = C.**

**The mental model.** The concept loss pins each probability near 0 or 1, which is where the true concepts are. At weight 0.1 the head learned to use fine values the intervention overwrites, so the intervention costs most.
From weight 1 to 10 the gain is 0.054, against 0.158 from 0.1 to 1: the effect saturates, and at weight 10 the leakage probe is at chance (0.335), the independent model's clean regime.
If you wrote A = B, you took the concept loss to matter only at its extremes. If you ranked C lowest, you expected a strong concept loss to hurt the head.

</details>

<details>
<summary>Reveal - Q4: a weaker interchange loss</summary>

The IIT network trained with interchange weight 0.1 reaches a mean interchange accuracy of **0.972** (per seed 0.999, 0.974, 0.998, 0.914, 0.973), against 1.000 at weight 1. A weight of 0.01 gives 0.122, no better than the ordinary network's 0.097 (the key run below).

**Answer: e.**

**The mental model.** The network can fit the task and the interchange loss together, so a tenth of the weight is enough: once the interchange term has any pull, the free capacity of the hidden layer organises around it, and the accuracy stays near its ceiling.
The failure is further down, where the term is too weak to move the network within the training budget (0.01).
If you chose b or c, you expected the accuracy to scale smoothly with the weight. If you chose d, you expected a visible cost for a weaker loss.

</details>

<details>
<summary>Reveal - Q5: flip a sense</summary>

Multiplying sense 10 of ` nurse` by -1 changes the she-minus-he gap by **-8.63**, twice the -4.32 of zeroing it, and raises the mean loss on the six sentences with ` nurse` by **0.348**, against 0.0136 at scale 0 (the key run below).

**Answer: d.**

**The mental model.** Zeroing removes the sense's contribution to the hidden state and scaling by -1 reverses it, so the push is twice as large and the gap doubles.
The loss does not: it grew 26 times for a doubled push, because the loss rises faster than linearly as the hidden state moves away from what the other senses expect. A sense that costs almost nothing to remove can cost a lot to flip.
If you chose a or b, you extrapolated linearly from 0.0136, which would give about 0.027. If you chose e, you expected the damage to be as large as for the worst random sense.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - reproduce one result

Q5 is cheap. Run it with a scale of 2 instead of -1, and compare the change in the she-minus-he gap with the change you measured when you zeroed the sense.

```python
print(edit_effects(backpack, PROMPTS, NURSE_TEXTS, NURSE, CHOSEN, 2.0, HE, SHE))
```

## The runs behind this quiz

Every number in the reveals above comes from the next cell, which recomputes all the key runs and draws the figure below. You don't need to run it.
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
q1_values = [
    intervened_accuracy(cbm_models["independent", seed], test_data.images, test_data.concepts, test_data.labels, [0, 2])
    for seed in SEEDS
]
q1_value = float(np.mean(q1_values))
q2_probes = []
for seed in SEEDS:
    model = train_cbm(new_model(seed), train_data.images, train_data.concepts, train_data.labels, "joint", 0.1, seed=seed)
    q2_probes.append(measure_cbm(model))
q2_value = float(np.mean([m["probe"] for m in q2_probes]))
q3_runs = []
for seed in SEEDS:
    model = train_cbm(new_model(seed), train_data.images, train_data.concepts, train_data.labels, "joint", 10.0, seed=seed)
    q3_runs.append(measure_cbm(model))
q3_values = {
    "A": float(np.mean([m["intervened"] for m in q2_probes])),
    "B": float(np.mean(cbm_results["joint, weight 1"]["intervened"])),
    "C": float(np.mean([m["intervened"] for m in q3_runs])),
}
q4_runs = []
for seed in IIT_SEEDS:
    t.manual_seed(seed)
    model = train_iit(utils.CalculatorMLP().to(device), calc_train, SUBSPACE, 0.1, seed=seed)
    q4_runs.append(interchange_accuracy(model, calc_test, SUBSPACE))
q4_value = float(np.mean(q4_runs))
q4_low = []
for seed in IIT_SEEDS:
    t.manual_seed(seed)
    model = train_iit(utils.CalculatorMLP().to(device), calc_train, SUBSPACE, 0.01, seed=seed)
    q4_low.append(interchange_accuracy(model, calc_test, SUBSPACE))
q5_gap, q5_value = edit_effects(backpack, PROMPTS, NURSE_TEXTS, NURSE, CHOSEN, -1.0, HE, SHE)
print(f"Q1: independent model, true round and large only: {q1_value:.3f} (per seed {[round(v, 3) for v in q1_values]})")
print(
    f"Q2: joint model, concept weight 0.1: leakage probe {q2_value:.3f} (per seed {[round(m['probe'], 3) for m in q2_probes]}); "
    f"natural accuracy {np.mean([m['natural'] for m in q2_probes]):.3f}, with true concepts {np.mean([m['intervened'] for m in q2_probes]):.3f}"
)
print(
    f"Q3: joint models, accuracy with true concepts, by concept weight 0.1 / 1 / 10: { {k: round(v, 3) for k, v in q3_values.items()} }; "
    f"leakage probes {[round(float(np.mean([m['probe'] for m in runs])), 3) for runs in (q2_probes, q3_runs)]}"
)
print(f"Q4: IIT weight 0.1: mean interchange accuracy {q4_value:.3f} (per seed {[round(v, 3) for v in q4_runs]})")
print(f"Q4: for comparison, IIT weight 0.01: mean interchange accuracy {np.mean(q4_low):.3f}")
print(f"Q5: sense {CHOSEN} scaled by -1: gap change {q5_gap:+.2f}, loss change on nurse texts {q5_value:+.3f}")
print(f"key runs took {time.perf_counter() - started:.1f} s")
utils.plot_quiz_runs(
    {
        "Q1: accuracy": {"all true concepts": float(np.mean(cbm_results["independent"]["intervened"])), "round, large": q1_value},
        "Q2: leakage probe": {"weight 1": float(np.mean(cbm_results["joint, weight 1"]["probe"])), "weight 0.1": q2_value},
        "Q3: accuracy, true concepts": {"A weight 0.1": q3_values["A"], "B weight 1": q3_values["B"], "C weight 10": q3_values["C"]},
        "Q4: interchange accuracy": {"weight 1": float(np.mean(iia_results["IIT, trained subspace"])), "weight 0.1": q4_value},
        "Q5: loss change": {"scale 0": float(nurse_loss_change[CHOSEN]), "scale -1": q5_value},
    },
    {"Q1: accuracy": "accuracy", "Q2: leakage probe": "probe accuracy", "Q3: accuracy, true concepts": "accuracy", "Q4: interchange accuracy": "IIA", "Q5: loss change": "change in loss"},
    path=assets_dir / "quiz_runs.png",
)
plt.show()
# The written key must match what these runs produced.
EDGES = {"Q1": [0.5, 0.65, 0.72, 0.8], "Q2": [0.35, 0.45, 0.55, 0.75], "Q4": [0.2, 0.5, 0.8, 0.9], "Q5": [0.05, 0.15, 0.25, 0.5]}
measured = {"Q1": q1_value, "Q2": q2_value, "Q4": q4_value, "Q5": q5_value}
for name, value in measured.items():
    letter = interval_of(value, EDGES[name])
    assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
ranking = Ranking.from_values(q3_values, eps=0.1)
assert quiz.questions["Q3"].grade(ranking.key_text)[0] == quiz.questions["Q3"].out_of, f"Q3: the key says {quiz.questions['Q3'].key_text}, the runs say {ranking.key_text}"
print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})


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
<details>
<summary>Help - how should I read this figure?</summary>

One panel per question. **Q1:** accuracy with all three true concepts put in and with only *round* and *large* (identical to three decimals). **Q2:** the leakage probe at concept weight 1 and 0.1.
**Q3:** accuracy with the true concepts put in for concept weights 0.1, 1 and 10. **Q4:** interchange accuracy at IIT weight 1 and 0.1. **Q5:** the change in loss on nurse sentences when sense 10 is zeroed and when it is multiplied by -1.

</details>

## What this quiz tested

- **An independent bottleneck's accuracy is capped by what its concepts can say, and correcting concepts it already gets right changes nothing** (Q1).
- **Leakage grows as the concept loss weakens, and the accuracy you get by putting the true concepts in falls with it** (Q2, Q3): the encoder is free to carry the shape in the other concepts' probabilities.
- **An interchange loss has to be strong enough to win** (Q4), and a sense edit's collateral damage depends on how far you push the sense (Q5).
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
## Bonus: where the guarantees break

Run the joint bottleneck with concept weight 100 and then 0.001: where does the leakage probe stop moving, and what happens to natural accuracy at each end?
For IIT, shrink the subspace to 2 units, or give it 24: how many units does the variable $V = 2a$ need? And swap in $V = a$ with $y = 2V + b$: does the same training recipe still work?
For the Backpack, find a sense of ` doctor` that carries the same gendered association in the other direction, and check whether zeroing both senses in a pronoun-completion prompt changes the sign of the gap.

## What this lesson doesn't show

- The shapes dataset is drawn in code and its concepts are exact. Real concept labels, as in the birds dataset of the original bottleneck paper, are noisy and incomplete, and leakage there is harder to measure and bigger.
- The leakage probe is linear and sees two numbers. A failure to find the shape isn't proof that none is there.
- We scanned one word, ` nurse`, on five prompts. That one sense carries a gendered association is a finding about this word in this model, not a claim about how all Backpack senses are organised, and sense 10 of ` nurse` has no special status in the architecture.
- IIT here uses a causal model we wrote down and a subspace we chose: aligned units, not a rotated basis, and a task with an exact answer.
  That the trained subspace implements $V$ on held-out pairs does not show that a large network trained this way uses the variable in the same way outside the task.
- Interchange accuracy tests the outputs of one kind of intervention. It does not test every counterfactual the causal model makes a claim about.

## Reading links

- [Concept Bottleneck Models](https://arxiv.org/abs/2007.04612): Koh et al., the bottleneck and its independent, sequential and joint training.
- [Backpack Language Models](https://arxiv.org/abs/2305.16765): Hewitt et al., the architecture and its sense vectors.
- [Inducing Causal Structure for Interpretable Neural Networks](https://arxiv.org/abs/2112.00826): Geiger et al., interchange intervention training.
- [A Geometric Unification of Concept Learning with Concept Cones](https://arxiv.org/abs/2512.07355): concept bottlenecks and sparse autoencoders compared as cones of concept directions, with a containment metric; reading only.
- [11.3 Causal Abstraction and Distributed Alignment Search](../../../chapter11_representation_geometry/exercises/part3_causal_abstraction_das/11.3_Causal_Abstraction_and_Distributed_Alignment_Search_exercises.ipynb): validating a subspace you did not train.
'''
