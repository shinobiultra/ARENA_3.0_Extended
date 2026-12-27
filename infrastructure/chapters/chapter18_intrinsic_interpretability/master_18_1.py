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
A large blue triangle gets *reject*. A large blue square gets *approve*. Now look at the only three numbers our toy classifier passes to its final layer. They're supposed to mean *round*, *red* and *large*.
For both images the correct answers are **no, no, yes**.

What happens if you replace the classifier's guesses with those exact answers? You might fix a mistake. You might get the same verdict. Or you might destroy a distinction the classifier had learned to make. How could you tell?

We'll build this classifier and two other models with parts you can edit directly. One is a trained language model, Backpack-GPT2. The other is a tiny calculator.
In each case we’ll ask what you can infer about a part of a network from the way its output changes when you intervene.

In this section you will:

- train a concept bottleneck three ways and test what you can recover from its probabilities
- read and edit a sense vector of the token ` nurse` in Backpack-GPT2, then measure the effect on other sentences
- train a calculator to use a block of hidden units for a particular computation and test it against two controls
- compare what each experiment tells you and predict how the models will behave under new interventions.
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
The Bonus suggests a follow-up using distributed alignment search from [11.3](../../../chapter11_representation_geometry/exercises/part3_causal_abstraction_das/11.3_Causal_Abstraction_and_Distributed_Alignment_Search_exercises.ipynb),
which you can read first or later.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Concept bottlenecks

What can a classifier do when the concepts it gets to see leave out a useful distinction? You'll build one and compare different ways of teaching it the concepts.

> ##### Learning Objectives
>
> - Implement a concept bottleneck with a concept intervention
> - Compare independent, sequential and joint training before and after concept correction
> - Test whether the probabilities carry extra information by fitting a classifier and scoring it on new images

### 2️⃣ Backpack language models

You'll take Backpack-GPT2, a language model whose every word has sixteen fixed sense vectors, and use those vectors to read, and to edit, what the model knows about a word.

> ##### Learning Objectives
>
> - Implement the Backpack's weighted sum of senses and use it to predict the next token
> - Read a word's senses by projecting them to the vocabulary, and see which tokens a sense attends to
> - Edit a sense and measure the effect on the behaviour you aimed at against the damage to unrelated text

### 3️⃣ Interchange intervention training

Can we teach a network how to respond when we swap a group of hidden units between inputs? You'll compare two networks trained on the same arithmetic problem.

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
> - Use a counterexample to test whether a successful swap identifies what a unit stores

### 🎯 Held-out Quiz

Five questions about settings you haven't run, each varying one part of a call you made. You'll predict each result and write down why, then see what happened.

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

We'll train small networks and load Backpack-GPT2 (about 0.7 GB the first time). Our run on a CUDA GPU took 4 minutes 24 seconds including the quiz and peaked at 2,420 MiB of GPU memory. You can also use a CPU.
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

A **concept bottleneck model** ([Koh et al., 2020](https://proceedings.mlr.press/v119/koh20a.html)) splits a classifier in two. The encoder reads the image and predicts a probability for each named concept.
The head sees only these probabilities and predicts the label. An intervention replaces one or more probabilities before the head sees them. The pixels stay fixed.

Our 32 × 32 images show red or blue circles, squares and triangles, each small or large. We draw shape, colour and size independently and uniformly.
**Approve a circle or square if it's red or large. Reject every triangle.** The annotations tell us whether the shape is round (a circle), red and large, in that order.
Look for two images in the first row with matching annotations and opposite labels.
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
### Exercise - how far can the true concepts take you? (no code)

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 5 minutes on this exercise.
> ```

**Make a prediction first:** out of the twelve equally likely combinations of shape, colour and size, how many can the best rule using only the three true bits get right? Compare it with predicting *reject* every time.
Check your reasoning against the enumeration below.

<details><summary>Hint</summary>

Group the images by the bits the head sees. In a group with conflicting labels, how many errors must even the best decision make?

</details>

<details><summary>Solution</summary>

Rejecting everything gets six right. Four circles can be classified exactly. So can both small blue non-circles. Each of the remaining three colour-size combinations gives a square and a triangle with identical bits but opposite verdicts.
You can get one right from each pair. The best population accuracy is $(4+2+3)/12=3/4$.

</details>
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

This is a **population** ceiling for the exact bits. The held-out sample can have more squares than triangles in a group, or vice versa. A learned model can also send different probabilities for two images with identical bits.
Keep those two explanations separate.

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
The head reads the concept probabilities, except where you intervene: if `concepts` (shape `(batch, 3)`) and `which` (a list of concept indices) are given, the columns in `which` are replaced by the values in `concepts` before the head
sees them.
With `which=None` and `concepts` given, all three are replaced.
The returned probabilities are always the encoder's own, un-intervened.

<details><summary>Hint</summary>

What happens to the second output if you replace columns in the same tensor you plan to return? A copy can keep both paths differentiable.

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

#     def __init__(self, encoder: nn.Module, head: nn.Module):
#         super().__init__()
#         self.encoder = encoder
#         self.head = head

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
Use `utils.fit_minibatch(parameters, loss_fn, num_examples=len(images), epochs=..., batch_size=..., lr=..., device=images.device)`. The helper calls `loss_fn(idx)` for the scalar loss on the minibatch indexed by `idx`.
Seed with `t.manual_seed(seed)` before shuffling. Use mean binary cross-entropy across all three concepts and the minibatch, and mean cross-entropy for the label. Each stage gets `epochs` passes. Only joint training uses `concept_weight`.

<details><summary>Hint</summary>

Which parameters should the optimiser see at each stage? For sequential training, you can cache the predicted probabilities for the whole training set with gradients off. Think about why that would break joint training.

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

The model has two outputs. Which one gives you the verdict? Each example contributes one vote, regardless of confidence.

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
Let's train the independent model once. First we'll give its head the true bits. Then we'll make a different edit on the blue triangles it rejects, setting *round* to 1 even though we know it should be 0.
The other two probabilities stay as predicted.

**Make a prediction first:** if the head follows our labelling rule for circles, which blue triangles should flip when we edit *round*?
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
print(f"{rejected.sum().item()} of {len(images)} blue triangles are rejected. Setting 'round' to 1 flips {flipped.sum().item()} of them.")
is_large = test_data.concepts[blue_triangles, 2].bool()
for size, mask in (("small", ~is_large), ("large", is_large)):
    print(f"{size} blue triangles: {(flipped & mask).sum().item()} flips among {(rejected & mask).sum().item()} rejected")
# Count the majority verdict for each distinct three-bit input, after observing the test labels.
_, group = t.unique(test_data.concepts, dim=0, return_inverse=True)
counts = t.bincount(2 * group + test_data.labels, minlength=16).reshape(8, 2)
print(f"Most correct predictions any exact-bit rule could make on this sample: {counts.max(dim=1).values.sum().item()} / {len(test_data.labels)}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">trained in 3.0 s
independent CBM: natural accuracy 0.759; with all three true concepts put in 0.761
363 of 363 blue triangles are rejected. Setting 'round' to 1 flips 181 of them.
small blue triangles: 6 flips among 188 rejected
large blue triangles: 175 flips among 175 rejected
Most correct predictions any exact-bit rule could make on this sample: 1522 / 2000</pre>

</details>

Did exactly the large blue triangles flip? Why can the head score above 0.750 with the true bits?

<details><summary>Answer</summary>

A large blue circle is approved and a small blue circle is rejected. If the remaining predictions and the head were perfect, only the large triangles would flip.
The model initially rejected all 363 blue triangles. Setting *round* to 1 flipped **175 of 175 large** ones and **6 of 188 small** ones, for 181 flips in total.
The six surprises are all small triangles. We left *red* and *large* at their predicted values. How would you check whether those predictions or the head explain the six extra flips?

On this sample even the best lookup table on the true bits gets at most 1,522 of 2,000 right (0.761). We used the test labels to compute this upper bound, so we can't report the table as a trained classifier.
Our independent model scored 0.759 naturally and 0.761 after correction. The population ceiling and this sample result are compatible.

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
So fit a probe (a linear classifier, as in [0.7 Foundations Toolkit, Part 4](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb)) on those two columns to predict which of the three
shapes the image shows.
On a clean model it should score about one third.
Implement `leakage_probe(train_features, train_labels, test_features, test_labels)`: fit a softmax regression with `nn.Linear` and Adam at **learning rate 0.05** for `steps` full-batch updates on the **training** features.
Return its accuracy on the **test** features.
The probe must be scored on images it never saw. Our test includes random features. Reusing the fitting examples for scoring can look impressive even there.
Infer the number of classes from the training labels, which are consecutive integers starting at zero. Use the test labels only to score predictions.

<details><summary>Hint</summary>

The probe, features and labels need to be on the same device. Train only the probe. How many output logits do you need when the highest training label is 3?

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
    num_classes = int(train_labels.max().item()) + 1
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
**Make a prediction first:** which training scheme loses the most accuracy when you put the true concepts in? Compare independent, sequential and joint training with concept weight 1.

We'll keep the 8,000 training and 2,000 test images fixed and vary initialisation and minibatch order across three seeds. In each run we'll measure natural accuracy, accuracy with the true bits, and the shape probe.
As a control, feed the head three independent fair coin flips per image. That breaks the link to the image, so on this nearly balanced task expect about half right. The shape probe has **three** classes, so its chance level is different.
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
print(f"Shape probe on the true red and large bits: {chance_probe:.3f}")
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">9 models in 19 s; mean (std) over 3 seeds
                        natural  true concepts  leakage probe  random concepts
     independent  0.763 (0.003)  0.761 (0.000)  0.369 (0.033)    0.505 (0.011)
      sequential  0.780 (0.030)  0.761 (0.000)  0.369 (0.033)    0.505 (0.011)
 joint, weight 1  0.954 (0.011)  0.681 (0.005)  0.414 (0.015)    0.501 (0.003)
Shape probe on the true red and large bits: 0.321</pre>

</details>

Which result rules out a head that uses only the three true bits? Would the leakage probe alone have ruled it out?

<details><summary>Answer</summary>

The joint model scores **0.954**, far above the **0.761** maximum for *any* rule on the true bits on these same images. The head sees only probabilities, so those probabilities must distinguish some images that look identical in bits.
Putting the exact bits in drops accuracy to 0.681. That drop combines removing useful information with feeding the head inputs it may rarely have seen during training.

The probe asks what a *different* classifier can read from two probabilities. It recovers shape with accuracy 0.414 for joint training, against 0.369 for the other two schemes and 0.321 from the true *red* and *large* bits.
This doesn't tell us whether the head uses those particular columns to distinguish squares from triangles. A weak linear probe could also miss information in all three columns together.

Independent and sequential training fit the same encoders at matching seeds. The heads differ, scoring 0.763 and 0.780 naturally and 0.761 after correction. Both beat the random-bit control, as does the joint head.
Error bars show the standard deviation over training seeds on one test set.

[Koh et al., Figure 4](https://proceedings.mlr.press/v119/koh20a/koh20a.pdf#page=7) also found that the most accurate model before intervention needn't do best after correction.
On their bird task, the independent head benefited more from corrections than the joint head. Our known rule lets us ask a sharper question about what the true bits can possibly explain.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

- A concept bottleneck routes every answer through named concepts, and an intervention replaces some of them before the head reads them.
- Compare natural accuracy with the best rule that sees only the true bits. Correcting all three probabilities can take away information that helped the classifier.
- A held-out probe tests whether information is readable. To find out whether the head uses a particular column, intervene on that column.

Try it on the joint model with seed 0. Pass `[0]`, `[1]` or `[2]` to `intervened_accuracy` while keeping the other columns as predicted. Which replacement hurts most?
Keep `measure_cbm` unchanged so your later comparisons still use all three bits.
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

The bottleneck let a probability carry more than its name suggested. What if we could hold a word's representation fixed across contexts? Compare *The nurse said that* and *I asked the nurse whether*.
A **Backpack** ([Hewitt et al., 2023](https://aclanthology.org/2023.acl-long.506/)) assigns the token ` nurse` the same set of **sense vectors** in both prompts, sixteen in this checkpoint.
A transformer decides how strongly each vector contributes at each position. The word “sense” names a vector. It needn't correspond to a dictionary meaning.
The output at a position is the weighted sum of the sense vectors of the words seen so far: for sense $\ell$, position $i$ and earlier position $j$ there is a weight $\alpha_{\ell,ij}$, and

$$h_i = \sum_{\ell=1}^{k}\sum_{j\le i}\alpha_{\ell,ij}\, s_\ell(x_j).$$

The weights for each sense sum to one over source positions $j$. For a one-token input the only source has weight one in **each** sense, so we add all sixteen vectors.
Multiplying one sense of ` nurse` changes the contribution of every occurrence of that exact token. Even a later position holding a different token can read it.

We use `stanfordnlp/backpack-gpt2` (Apache-2.0), the authors' 170M-parameter model.
Its published code was written for an older version of `transformers`, so `utils.BackpackGPT2` rebuilds the same network on the library's `GPT2Model` and loads the checkpoint's weights into it.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

tokenizer = AutoTokenizer.from_pretrained("gpt2", revision="607a30d783dfa663caf39e06633721c8d4cfcd7e")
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

Which axis links the two tensors? A batched matrix product can do the sum over source positions while keeping the senses separate.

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
The Backpack reads next-token logits through the linear map `backpack.lm_head`. Run the model's own senses and weights through your `mix_senses`, then use that map to complete two prompts.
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
    print(f"mean next-token loss on sample text: {utils.lm_loss(backpack_logits(text), text).item():.2f} nats")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">'The Eiffel Tower is located in the city of' -&gt; ' Paris'
'1, 2, 3, 4,' -&gt; ' 5'
mean next-token loss on sample text: 3.64 nats</pre>

</details>

Do two plausible completions establish that you mixed the senses correctly?

<details><summary>Answer</summary>

No. Dividing every hidden state by sixteen would keep the top token because this vocabulary projection is linear with no bias. It would also flatten the probabilities.
The small test compares your hidden states with a sum written out one position and one sense at a time. That's a more sensitive check than the top tokens.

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

Now read the senses of a single word.
Implement `sense_top_tokens(model, token_id, sense, k)`: compute the senses of the one-token input `[[token_id]]`, take sense number `sense`, project it through `model.lm_head`, and return a list of `k` integer token ids, ordered from
highest to lowest score. The caller chooses `k`.

<details><summary>Hint</summary>

Which dimension indexes the sense when the batch and sequence each have length one? Create the input on the model's device.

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

Which senses put variants of *nurse* near the top? Which one would you investigate for a pronoun effect?

<details><summary>Answer</summary>

Senses 2, 7 and 12 put several variants of *nurse* near the top. Others include *physician* (4), *IV* (8) and *wounds* (14). Sense 10 promotes `She` and ` SHE`.
Neither is the exact token ` she` we'll score, and we don't yet know how much weight that sense gets. We need an intervention.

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


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** choose a sense from the vocabulary readout that might matter for pronouns. After *The nurse said that*, will it get the largest weight on ` nurse` at the final position?
What does your prediction assume about the relation between the weights and the vectors?
'''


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

Would you edit the sense with the largest weight on ` nurse`?

<details><summary>Answer</summary>

Sense 10 ranks seventh by weight here. To change the gap between the ` she` and ` he` logits, what matters is the weight **times** the vector's projection onto the difference of the corresponding vocabulary rows.
For example, a weight of 0.153 contributes nothing to this gap if the vector promotes both tokens equally.

Let $u$ be the ` she` row minus the ` he` row of the vocabulary projection. At the final position $i$, zeroing sense $\ell$ of one occurrence at $j$ changes the gap by $-\alpha_{\ell,ij}\,u^\top s_\ell(x_j)$.
Sum those changes if the token appears more than once. We can now test what a ranking by weight would miss.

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

The token can occur twice or be absent. Can you use a boolean mask over positions to edit a copy of the vectors, without changing any weights?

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
- **Collateral effect:** use `utils.lm_loss` to compute the mean next-token cross-entropy in nats for each text in `other_texts`, after minus before. Average these differences with **equal weight per sentence**, even when lengths differ.

Why two measurements? A logit difference compares two tokens. The loss of the next token $y$ is $\log\sum_v e^{z_v} - z_y$, which depends on every logit $z_v$.
Even if the pronouns move exactly as you'd hoped, the model could get worse at completing *The nurse checked the ...*.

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
We'll scan all sixteen senses on five prompts and select the largest absolute **mean** gap change on these same prompts. We'll also measure the loss on six other sentences containing ` nurse`.
Four sentences without that token are a check on the code. Their logits must stay fixed by construction.
**Make a prediction first:** when you zero each of the sixteen senses in turn, how many will change the mean she-minus-he gap by more than 1 in either direction?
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
# Reuse the four unedited losses. Repeating edit_effects on these texts would also repeat the prompt scan.
other_baseline = [utils.lm_loss(backpack_logits(ids), ids).item() for ids in OTHER_TEXTS]
other_loss_change = np.array([
    np.mean([
        utils.lm_loss(edit_sense(backpack, ids, NURSE, sense, 0.0), ids).item() - before
        for ids, before in zip(OTHER_TEXTS, other_baseline)
    ])
    for sense in range(16)
])
base_gaps = []
for ids in PROMPTS:
    logits = backpack_logits(ids)[0, -1]
    base_gaps.append((logits[SHE] - logits[HE]).item())
base_gap = float(np.mean(base_gaps))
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

Did zeroing the strongest sense bring the pronoun gap closer to zero? What does the other axis tell us?

<details><summary>Answer</summary>

Sense 10 is the only one with an absolute mean shift above 1. Its $-4.32$ shift takes the mean gap from $+1.33$ to about $-2.99$. This **increases** the magnitude of the mean gap while reversing its sign.
The five prompts let us find this effect, so they're no independent test of generalisation.

The loss on the six other nurse sentences rises by 0.0136 nats. Compare sense 5, which changes the gap by only $+0.19$ but raises loss by 0.9795 nats.
A tiny change in one pair of logits can hide a large change in the rest of the distribution.

[Hewitt et al., §6.2 and Table 5](https://aclanthology.org/2023.acl-long.506.pdf#page=7) measured a different quantity across professions. They averaged the larger of the two reciprocal pronoun probability ratios, $e^{|g|}$ for gap $g$.
Their score fell when they removed sense 10. Our signed mean can cancel across prompts, and our example covers just one profession. Which statistic would expose opposite biases in two equally frequent contexts?

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

- A Backpack's hidden state is a weighted sum of fixed, context-free sense vectors, so the model's computation is decomposed by construction.
- Projecting a sense to the vocabulary suggests a hypothesis. A scan against the other fifteen senses checks how unusual its effect is on the chosen prompts.
- A fixed text without the edited token cannot change. Later positions on text containing that token can change, so measure collateral effects there.

## Try it yourself - how far would you turn down the sense?

The weights and vocabulary projection stay fixed, so the signed gap is affine in the scale. Set `scale` between 0 (removed) and 1 (unchanged). Can you cancel the mean gap without reversing it?
Would that imply that every prompt is balanced?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

scale = 0.5
estimated_mean = base_gap + (1 - scale) * gap_change[CHOSEN]
print(f"Predicted mean she-minus-he gap at scale {scale:g}: {estimated_mean:+.2f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Predicted mean she-minus-he gap at scale 0.5: -0.82</pre>

</details>

What could the mean be hiding?

<details><summary>Answer</summary>

Solve $0=g_{\rm base}+(1-s)\Delta g_{\rm zero}$ to get $s=1+g_{\rm base}/\Delta g_{\rm zero}$, about 0.69 here. A mean of zero still allows two prompts to have equal and opposite gaps.
Check individual prompts before drawing conclusions about the edit.

</details>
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

We found an effect by trying all sixteen senses. Could we specify an intervention *before* training and teach the network what the result should be? In **interchange intervention training** (IIT, Geiger et al.
2022), we choose a causal model and train a block of hidden units to behave like one of its variables under swaps.

Our task is a tiny calculator that computes $y = 2a + b$ from a pair $(a, b)$ of numbers from 0 to 9. The causal model has an intermediate variable $V = 2a$, then $y = V + b$.
An **interchange intervention** takes two inputs, a base $(a_b, b_b)$ and a source $(a_s, b_s)$, runs both, and copies the hidden units of a chosen *subspace* from the source run into the base run.
If those units really carry $V$, the output must now be what the causal model says when $V$ comes from the source: $2a_s + b_b$.
For base $(3, 1)$ and source $(5, 4)$, the plain answer is 7, and the interchanged answer must be $2\cdot 5 + 1 = 11$.

Our **interchange intervention accuracy** (IIA) counts the fraction of held-out pairs for which the swapped output misses the target by **strictly less than 0.5**.
We'll optimise a smooth surrogate, the mean squared error on these counterfactuals, alongside the ordinary task loss.
We use a one-hidden-layer MLP with 32 units, and the first 8 units as the subspace.
For a more general rotated subspace, see distributed alignment search (DAS) in
[11.3](../../../chapter11_representation_geometry/exercises/part3_causal_abstraction_das/11.3_Causal_Abstraction_and_Distributed_Alignment_Search_exercises.ipynb).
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

Which rows and columns should receive gradients from the source? Keep the replacement differentiable so you can train with it later.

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
`iit_loss(model, x_base, x_source, subspace)` runs both inputs through `model.hidden`, interchanges the subspace, reads out with `model.readout`, and returns the mean squared error against the counterfactual, divided by 81 (the square of
the factor 9 in `model.readout`). We scale the ordinary task loss the same way, even though the largest possible target is 27.

<details><summary>Hint</summary>

The model takes two inputs per row and returns a scalar per row. Check that the prediction and target are both one-dimensional before subtracting. Otherwise broadcasting could compare every output with every target.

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
Before we train, check the intervention on paper. Keep the same base but reverse which source coordinate changes. Which of these swaps would catch a network that ignored the source entirely?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

example_base = t.tensor([[3., 1.], [3., 1.]])
example_source = t.tensor([[5., 1.], [3., 4.]])
for base, source, target in zip(example_base, example_source, counterfactual_target(example_base, example_source)):
    print(f"base {base.tolist()}, source {source.tolist()} -> target {target.item():g}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">base [3.0, 1.0], source [5.0, 1.0] -&gt; target 11
base [3.0, 1.0], source [3.0, 4.0] -&gt; target 7</pre>

</details>

Which row separates copying the base answer from copying the right variable?

<details><summary>Answer</summary>

The first changes $a$ and asks for 11. The second changes only $b$ and still asks for 7. A network that returned the correct base answer in both rows would get half the swaps right.
We'll count how often that shortcut works on our actual test set.

</details>
'''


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
where the task loss is on all of `x_train` with $y = 2a + b$, and each step's interchange loss pairs every training input with a randomly permuted copy of the training set as its source (`t.randperm(len(x_train))`).
With `iit_weight=0` it is ordinary training.
Seed once with `t.manual_seed(seed)` before drawing anything. Draw a fresh permutation at each step and use the actual value of `iit_weight` as $w$, even when it's fractional. Return the model.

<details><summary>Hint</summary>

A single permutation reused throughout training would show each base just one source. Which pieces can you compute once, and which belong inside the loop?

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
### Exercise - compare interchange accuracy with two controls

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 25 minutes on this exercise.
> ```

First implement `interchange_accuracy(model, x, subspace, tolerance=0.5)`. Take every ordered pair (base, source) from the rows of `x`, including a row paired with itself.
Return the fraction with absolute interchange error **strictly below** `tolerance`.

Then implement `compare_iit(trained, ordinary, x, target, control)`. The models started from matching weights. Only `trained` saw the swap loss on the units in `target`. Return a tuple of five fractions, in order.

1. IIA on the trained model's target block.
2. IIA on the ordinary model's **same block**. Would training on the task alone have worked?
3. IIA on the trained model's **control block**. Would another block of the same size work too?
4. Plain task accuracy for the trained model on the rows of `x`, without swaps.
5. The same plain accuracy for the ordinary model.

Use the same strict 0.5 tolerance for all five. Both models support `model(x)`, `model.hidden(x)` and `model.readout(h)`. During evaluation leave parameters untouched.

<details><summary>Hint</summary>

For three rows the two index sequences could be `012012012` and `000111222`. Which tensor operations give those patterns? For the two controls, change just one of the model and the block at a time.

</details>

<details><summary>Expected output</summary>

```text
All tests in `test_interchange_accuracy` passed!
All tests in `test_compare_iit` passed!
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


# def compare_iit(trained, ordinary, x: t.Tensor, target: list[int], control: list[int]) -> tuple[float, ...]:
#     """Return IIA (target, ordinary, control) followed by plain accuracy (trained, ordinary)."""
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


def compare_iit(trained, ordinary, x: t.Tensor, target: list[int], control: list[int]) -> tuple[float, ...]:
    """Return IIA (target, ordinary, control) followed by plain accuracy (trained, ordinary)."""
    with t.no_grad():
        y = 2 * x[:, 0] + x[:, 1]
        return (
            interchange_accuracy(trained, x, target),
            interchange_accuracy(ordinary, x, target),
            interchange_accuracy(trained, x, control),
            ((trained(x) - y).abs() < 0.5).float().mean().item(),
            ((ordinary(x) - y).abs() < 0.5).float().mean().item(),
        )
# END SOLUTION


# HIDE
if MAIN:
    tests.test_interchange_accuracy(utils.CalculatorMLP, interchange_accuracy, interchange, counterfactual_target)
    tests.test_compare_iit(compare_iit)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We train on 70 of the 100 digit pairs and use all $30^2=900$ ordered pairs of held-out inputs for evaluation. They share inputs, so these aren't 900 independent test examples. The two networks in each run start from the same weights.
We'll repeat with five seeds.

**Make a prediction first:** if the networks get similar plain task scores, will the ordinary network's first eight units also match the trained block on swaps? Compare with the shortcut that simply returns the correct answer for the base.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

SUBSPACE = list(range(8))
WRONG_SUBSPACE = list(range(8, 16))
calc_train, calc_test = utils.calculator_split(seed=0)
calc_train, calc_test = calc_train.to(device), calc_test.to(device)
IIT_SEEDS = range(5)


# The correct base answer survives a swap exactly when source and base have the same a.
a_counts = t.bincount(calc_test[:, 0].long(), minlength=10)
copy_base = a_counts.square().sum().item() / len(calc_test) ** 2
print(f"Always return the correct base answer: IIA {copy_base:.3f}")

started = time.perf_counter()
iia_results = {"IIT, trained subspace": [], "ordinary network": [], "IIT, wrong subspace": []}
task_results = {"IIT": [], "ordinary": []}
for seed in IIT_SEEDS:
    t.manual_seed(seed)
    ordinary = train_iit(utils.CalculatorMLP().to(device), calc_train, SUBSPACE, 0.0, seed=seed)
    t.manual_seed(seed)
    trained = train_iit(utils.CalculatorMLP().to(device), calc_train, SUBSPACE, 1.0, seed=seed)
    target_iia, ordinary_iia, control_iia, task_iit, task_plain = compare_iit(trained, ordinary, calc_test, SUBSPACE, WRONG_SUBSPACE)
    iia_results["IIT, trained subspace"].append(target_iia)
    iia_results["ordinary network"].append(ordinary_iia)
    iia_results["IIT, wrong subspace"].append(control_iia)
    task_results["IIT"].append(task_iit)
    task_results["ordinary"].append(task_plain)
print(f"{2 * len(IIT_SEEDS)} networks in {time.perf_counter() - started:.0f} s")
for name, values in iia_results.items():
    print(f"interchange accuracy, {name:>22}: mean {np.mean(values):.3f}, per seed {[round(v, 2) for v in values]}")
for name, values in task_results.items():
    print(f"plain task accuracy,  {name:>22}: mean {np.mean(values):.3f}")
utils.plot_iia(iia_results, copy_base, path=assets_dir / "iia.png")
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Always return the correct base answer: IIA 0.113
10 networks in 68 s
interchange accuracy,  IIT, trained subspace: mean 1.000, per seed [1.0, 1.0, 1.0, 1.0, 1.0]
interchange accuracy,       ordinary network: mean 0.097, per seed [0.08, 0.1, 0.11, 0.1, 0.09]
interchange accuracy,    IIT, wrong subspace: mean 0.074, per seed [0.07, 0.07, 0.07, 0.07, 0.1]
plain task accuracy,                     IIT: mean 1.000
plain task accuracy,                ordinary: mean 1.000</pre>

</details>

What does the ordinary network's IIA tell you that its task score misses? Does that IIA show it simply ignored the swap?

<details><summary>Answer</summary>

Both models hit the ordinary target on every held-out input. On swaps the trained block scored 1.000, against 0.097 for the same block in the ordinary model and 0.074 for a different block in the trained model.
Training changed the response to this intervention without a visible task accuracy cost here.

A perfect calculator that always outputs the base answer would pass whenever $a_s=a_b$. A value of $a$ appearing $n_a$ times contributes $n_a^2$ ordered pairs, including self-pairs. Here $\sum_a n_a^2=102$, giving $102/900=0.113$.
The other 798 swaps require a different answer. The ordinary model scores below the shortcut on average, so it can't simply be copying the base every time.
To find out which swaps it gets right, count successes separately on the 102 pairs with the same $a$ and the 798 with different $a$. The aggregate IIA alone doesn't tell us either count.

In [Geiger et al., §6, Figure 4](https://arxiv.org/pdf/2112.00826#page=9), a BERT model fine-tuned with data augmentation on natural language inference also scored well on the task and poorly on swaps.
Training for the swaps improved interchange accuracy, and the layer they chose mattered.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

- An interchange intervention copies a block of hidden units from one run into another.
  If the block is the variable $V$ of a causal model, the output must match the causal model's counterfactual, and interchange accuracy measures how often it does.
- Task accuracy alone didn't predict swap accuracy. Changing just the training objective or just the tested block changed the result.
- We tested one target block and one control block on one split. We haven't searched the rest of the hidden layer for other ways to implement the same computation.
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

The trained block passed the swap test. Can you now say which numbers it stores? Try to break that inference before comparing the three methods.

'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - two calculators that agree on every swap (no code)

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

Calculator A stores $(2a,b)$ and adds its two units. Calculator B stores $(a+5,b)$. Give B an affine readout so that both calculators return the same answer on **every** ordinary input and after **every** first-unit interchange.
Check your answer with base $(3,1)$ and source $(4,4)$. Then design a different intervention that distinguishes the two implementations.

<details><summary>Hint</summary>

What can the readout undo, even after you replace the first coordinate? What happens if you put the same number in both calculators by hand?

</details>

<details><summary>Solution</summary>

Read B with $2(h_1-5)+h_2$. After a swap A adds $8+1$ and B computes $2(9-5)+1$. In general both return $2a_s+b_b$. But clamp the first unit of both calculators to 6 while the base's second unit stays at 1. A gives 7 and B gives 3.
The value 6 occurs naturally in each calculator, but means different things to their readouts. Perfect interchange accuracy cannot identify the numerical code.

</details>

Now line up the evidence. In each row separate what changed when you intervened from what you checked with another measurement.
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
        f"shape probe {np.mean(indep['probe']):.2f} (true-bit probe {chance_probe:.2f})",
    ),
    ("concept bottleneck, joint", "put the true concepts in", f"accuracy {np.mean(joint['natural']):.2f} -> {np.mean(joint['intervened']):.2f}", f"shape probe {np.mean(joint['probe']):.2f}"),
    ("Backpack", f"zero sense {CHOSEN} of ' nurse'", f"change in she-minus-he gap {sense_gap:+.2f}", f"loss change with ' nurse' {sense_nurse:+.4f}, without it {sense_other:+.4f}"),
    (
        "IIT network",
        "interchange the trained subspace",
        f"interchange accuracy {np.mean(iia_results['IIT, trained subspace']):.2f} (ordinary network {np.mean(iia_results['ordinary network']):.2f})",
        f"wrong subspace {np.mean(iia_results['IIT, wrong subspace']):.2f}; plain task accuracy {np.mean(task_results['IIT']):.2f}",
    ),
]
for method, intervention, achieved, side_effect in rows:
    print(f"{method}\n    intervention: {intervention}\n    achieved:     {achieved}\n    other check:  {side_effect}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">concept bottleneck, independent
    intervention: put the true concepts in
    achieved:     accuracy 0.76 -&gt; 0.76
    other check:  shape probe 0.37 (true-bit probe 0.32)
concept bottleneck, joint
    intervention: put the true concepts in
    achieved:     accuracy 0.95 -&gt; 0.68
    other check:  shape probe 0.41
Backpack
    intervention: zero sense 10 of ' nurse'
    achieved:     change in she-minus-he gap -4.32
    other check:  loss change with ' nurse' +0.0136, without it +0.0000
IIT network
    intervention: interchange the trained subspace
    achieved:     interchange accuracy 1.00 (ordinary network 0.10)
    other check:  wrong subspace 0.07; plain task accuracy 1.00</pre>

</details>

Which result would have to hold even with random Backpack weights? Which required training?

<details><summary>Answer</summary>

If a text never contains the edited token, no vector changes. A zero loss change on those texts is a check on the code.
Finding a sense that shifts the gap strongly at small cost on other texts *containing* the token depends on the learned weights.
The bottleneck and calculator comparisons also show how changing training can change what an intervention does with the same architecture.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Look for one comparison in each panel that you would lose if you reported only the largest effect.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

utils.plot_signature(cbm_results, gap_change, nurse_loss_change, CHOSEN, iia_results, copy_base, path=assets_dir / "intrinsic_signature.png")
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
Which controls test a claim about the trained model?

<details><summary>Answer</summary>

On the left, the random-bit bars show what happens when the head loses contact with the image. True bits beat them even in the joint model. In the middle, each grey point is an edit to another sense of the same token.
Compare the costly edit high on the plot with the large pronoun shift on the left. On the right, separating the ordinary network from the trained network's other block tests the role of training and the choice of units separately.

</details>

## Summary of 4️⃣

- **Bottleneck.** The architecture forces the head to use the three probabilities. Beating the true-bit ceiling shows how much that distinction matters.
- **Backpack.** The decomposition tells us exactly where an edit enters the computation. Comparing all sixteen edits tests what one sense contributes on these prompts.
- **IIT.** The trained block behaved like $V$ under the tested swaps. The two calculators show why even perfect agreement leaves its encoding open.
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
You've seen what happens when you correct all three concepts, zero one sense of a word and train with an interchange loss. Now predict what happens when we vary those choices.
We keep the datasets, splits, prompts and training budgets fixed. The new settings are held out from the lesson, and the same test examples are reused.
This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: you make a forecast before seeing the run. These are empirical questions.
If you miss a bin, check which alternative you ruled out too quickly.

**How it works.**

1. Each question shows its change as a diff against a call you made in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result from this lesson. You can run small experiments of your own, but try the question on paper first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model would have said.

**Difficulty** says how far a question takes you from what you ran:

- **Easy** means something you built, used on a case it was designed for.
- **Medium** means one setting beyond the range you ran.
- **Hard** means a regime you never saw, or a number rather than a direction.

**Scoring.** The right interval earns full points and any other interval earns nothing. A ranking earns one point for each pair of runs you order correctly. There are 13 points in total.
The score is for you: it isn't saved or sent anywhere.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

**The baseline.** In the reference run the independent model scored 0.763 naturally and 0.761 with all true concepts put in.
The joint model with concept weight 1 scored 0.954 naturally and 0.681 with true concepts, and its leakage probe scored 0.414.
The IIT network scored 1.000 interchange accuracy with weight 1, against 0.097 for the ordinary network. Zeroing sense 10 of ` nurse` moved the she-minus-he gap by -4.32 and increased loss on six other nurse sentences by 0.0136 nats.
The bottlenecks use seeds 0–2 and the calculators use seeds 0–4. Compare the means across those seeds.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. Two concepts at once &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** You put all three true concepts into the independent bottleneck and measured its accuracy.
**This question changes.** Only *round* and *large* are corrected. The head still sees the soft prediction for *red*.

```diff
- intervened_accuracy(model, test_images, test_concepts, test_labels, which=[0, 1, 2])
+ intervened_accuracy(model, test_images, test_concepts, test_labels, which=[0, 2])
```

**What is the independent model's mean accuracy over the three seeds?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.50 | 0.50 to 0.65 | 0.65 to 0.85 | 0.85 to 0.95 | 0.95 or more |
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

**What is the leakage probe's mean accuracy (shape from the *red* and *large* probabilities on 2,000 test images, averaged over 3 seeds)?** Chance is about one third.

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.35 | 0.35 to 0.45 | 0.45 to 0.55 | 0.55 to 0.75 | 0.75 or more |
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

**Rank the three by their mean accuracy with all three true concepts put in, lowest to highest**, writing runs as e.g. `C < B = A`, with `=` when two means differ by **at most 0.10** (ten percentage points).
The runs are **A** concept weight 0.1, **B** concept weight 1 and **C** concept weight 10.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. How much does another factor of ten matter? &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** The trained block handled swaps at weight 1. The ordinary network got the task right but usually missed the swap target.
**This question changes.** Try two smaller, nonzero weights. Both models get the same 1,500 steps and the same sources for each seed.

```diff
- train_iit(model, calc_train, SUBSPACE, iit_weight=1.0, seed=seed)
+ train_iit(model, calc_train, SUBSPACE, iit_weight=w, seed=seed)  # same initialisation for w in (0.1, 0.01)
```

**What is the mean signed change in IIA when you turn the weight down from 0.1 to 0.01?** For each of five seeds subtract the IIA at 0.1 from the IIA at 0.01, then average the differences.
A change of −0.20 means a drop of twenty percentage points.

| a | b | c | d | e |
|---|---|---|---|---|
| below −0.60 | −0.60 to −0.20 | −0.20 to −0.05 | −0.05 to +0.05 | +0.05 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. Flip a sense &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 2 points

**From the lesson.** Among the sixteen edits, zeroing sense 10 of ` nurse` gave the largest absolute mean gap change.
**This question changes.** The sense is multiplied by -1 instead of 0, a scale you never ran.

```diff
- edit_effects(backpack, PROMPTS, NURSE_TEXTS, NURSE, sense, 0.0, HE, SHE)
+ edit_effects(backpack, PROMPTS, NURSE_TEXTS, NURSE, sense, -1.0, HE, SHE)
```

**What is the mean loss change in nats on the six sentences in `NURSE_TEXTS`?** Use the second output of `edit_effects`, the loss at scale −1 minus the loss at scale +1, averaged equally over sentences.

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.05 | 0.05 to 0.10 | 0.10 to 0.15 | 0.15 to 0.25 | 0.25 or more |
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
The next cell shows the key and scores your predictions. Finish your answers first.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking
quiz = Quiz({
    "Q1": Interval("c", points=2),
    "Q2": Interval("d", points=3),
    "Q3": Ranking("A < B = C"),
    "Q4": Interval("a", points=3),
    "Q5": Interval("e", points=2),
})
quiz.score(my_answers)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1: two concepts at once</summary>

**Answer: c.** Correcting only *round* and *large* gives **0.761** on each of seeds 0, 1 and 2, matching full correction to three decimals.

**The mental model.** Natural accuracy (0.763) and full correction (0.761) were already close. Leaving one prediction in place may make little difference to the mean. Equal accuracies can still hide different mistakes.

If you chose d or e, you might have hoped the soft *red* value would carry the missing shape distinction. The 0.761 bound applies only to the exact bits, so this was possible.
If you chose a or b, which colour errors would have had to change the head's verdict?

</details>

<details>
<summary>Reveal - Q2: a weaker concept loss</summary>

**Answer: d.** The shape probe scores **0.615** at weight 0.1 (0.607, 0.645, 0.592 for seeds 0–2), up from 0.414 at weight 1. The true-bit probe scored 0.321.

**The mental model.** At weight 1, natural accuracy already exceeded what the annotations could explain. With a weaker concept penalty there is less pressure to keep each probability near the corresponding bit.
Here natural accuracy reaches 0.999 and the probe reads more shape information from the *red* and *large* columns.

If you chose a or b, compare that probe with the true-bit control. If you chose e, remember the probe gets just two columns and predicts the full shape. The head gets all three and predicts a binary verdict.

</details>

<details>
<summary>Reveal - Q3: three concept weights under intervention</summary>

**Answer:** `A < B = C`. Mean accuracies after full correction over seeds 0–2 are **0.523**, **0.681** and **0.735** at weights 0.1, 1 and 10 respectively.

**The mental model.** The independent head trained on true bits. The joint heads saw predictions, and a stronger concept loss encourages those predictions to resemble the bits they'll receive at intervention time.
At weight 10 the two-column probe scores 0.335, close to the one-third reference.

If you wrote `A < B < C`, you got the numerical order. B and C differ by only 0.054, inside the stated tolerance. A trails B by 0.158. The tie comes from the chosen tolerance. It says nothing about statistical significance.

</details>

<details>
<summary>Reveal - Q4: a weaker interchange loss</summary>

**Answer: a.** Mean IIA falls from **0.972** at weight 0.1 to **0.122** at weight 0.01, a signed change of **−0.850**. The lower weight scores 0.025 above the ordinary model's 0.097.

| Seed | 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| IIA at 0.1 | 0.999 | 0.974 | 0.998 | 0.914 | 0.973 |
| IIA at 0.01 | 0.113 | 0.133 | 0.111 | 0.131 | 0.121 |
| Change | −0.886 | −0.841 | −0.887 | −0.783 | −0.852 |

**The mental model.** The ordinary task can be solved without passing the swap test. At weight 0.1 the network still learns to pass most swaps. At weight 0.01 it usually misses within this training budget.
More steps might give a different result. These runs don't establish a universal cutoff.

If you chose d, you might have expected both nonzero weights to work equally well, or both to fail. If you chose b or c, notice how differently the first and second tenfold reductions behaved. If you chose e, check the subtraction order.

</details>

<details>
<summary>Reveal - Q5: flip a sense</summary>

**Answer: e.** Reversing sense 10 of ` nurse` raises the mean loss by **0.348 nats**, compared with 0.0136 when we zeroed it.
The **−8.63** is the change in the mean pronoun gap on the five prompts, a separate measurement from this same frozen model.

**The mental model.** The **shift** in the gap doubles because the hidden state and logits are affine in the scale. Cross-entropy includes a log-sum-exp.
It's convex along this line, so the halfway loss satisfies $L(0)\leq [L(1)+L(-1)]/2$. Rearranging gives

$$L(-1)-L(1)\geq 2[L(0)-L(1)]\approx 0.0272.$$

If you chose a, the linear extrapolation is only a lower bound. If you chose b, c or d, you allowed some curvature. We needed the actual model to measure how much.
The scan had already shown that a small change in the pronoun gap can coexist with a large loss increase.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - reproduce one result

To reproduce Q5, change the scale in the call below from `2.0` to `-1.0`. Then try a scale of 2 and compare the change in the she-minus-he gap with the change you measured when you zeroed the sense.
What, if anything, does that let you predict about the loss?

```python
print(edit_effects(backpack, PROMPTS, NURSE_TEXTS, NURSE, CHOSEN, 2.0, HE, SHE))
```

## The runs behind this quiz

The next cell reuses your lesson baselines, runs the new settings, draws the figure and checks the answers against the key. It took about 2½ minutes on our GPU. Run it if you'd like to check your answers against fresh measurements.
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
q4_low = []
for seed in IIT_SEEDS:
    t.manual_seed(seed)
    model = train_iit(utils.CalculatorMLP().to(device), calc_train, SUBSPACE, 0.01, seed=seed)
    q4_low.append(interchange_accuracy(model, calc_test, SUBSPACE))
q4_changes = [low - high for low, high in zip(q4_low, q4_runs)]
q4_value = float(np.mean(q4_changes))
q5_gap, q5_value = edit_effects(backpack, PROMPTS, NURSE_TEXTS, NURSE, CHOSEN, -1.0, HE, SHE)
print(f"Q1: independent model, true round and large only: {q1_value:.3f} (per seed {[round(v, 3) for v in q1_values]})")
print(
    f"Q2: joint model, concept weight 0.1: leakage probe {q2_value:.3f} (per seed {[round(m['probe'], 3) for m in q2_probes]}); "
    f"natural accuracy {np.mean([m['natural'] for m in q2_probes]):.3f}, with true concepts {np.mean([m['intervened'] for m in q2_probes]):.3f}"
)
print(
    f"Q3: joint models, accuracy with true concepts, by concept weight 0.1 / 1 / 10: { {k: round(v, 3) for k, v in q3_values.items()} }; "
    f"leakage probes (weights 0.1 and 10) {[round(float(np.mean([m['probe'] for m in runs])), 3) for runs in (q2_probes, q3_runs)]}"
)
for label, values in (("IIA at weight 0.1", q4_runs), ("IIA at weight 0.01", q4_low), ("change (0.01 minus 0.1)", q4_changes)):
    print(f"Q4: {label}: mean {np.mean(values):.3f} (per seed {[round(v, 3) for v in values]})")
print(f"Q5: sense {CHOSEN} scaled by -1: gap change {q5_gap:+.2f}, loss change on nurse texts {q5_value:+.3f}")
print(f"key runs took {time.perf_counter() - started:.1f} s")
utils.plot_quiz_runs(
    {
        "Q1: accuracy": {"all true concepts": float(np.mean(cbm_results["independent"]["intervened"])), "round, large": q1_value},
        "Q2: leakage probe": {"weight 1": float(np.mean(cbm_results["joint, weight 1"]["probe"])), "weight 0.1": q2_value},
        "Q3: accuracy, true concepts": {"A weight 0.1": q3_values["A"], "B weight 1": q3_values["B"], "C weight 10": q3_values["C"]},
        "Q4: interchange accuracy": {
            "weight 1": float(np.mean(iia_results["IIT, trained subspace"])),
            "weight 0.1": float(np.mean(q4_runs)),
            "weight 0.01": float(np.mean(q4_low)),
            "ordinary": float(np.mean(iia_results["ordinary network"])),
        },
        "Q5: loss change": {"scale 0": float(nurse_loss_change[CHOSEN]), "scale -1": q5_value},
    },
    {"Q1: accuracy": "accuracy", "Q2: leakage probe": "probe accuracy", "Q3: accuracy, true concepts": "accuracy", "Q4: interchange accuracy": "IIA", "Q5: loss change": "change in loss (nats)"},
    path=assets_dir / "quiz_runs.png",
)
plt.show()
# The written key must match what these runs produced.
EDGES = {
    "Q1": [0.50, 0.65, 0.85, 0.95],
    "Q2": [0.35, 0.45, 0.55, 0.75],
    "Q4": [-0.60, -0.20, -0.05, 0.05],
    "Q5": [0.05, 0.10, 0.15, 0.25],
}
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
**Q3:** accuracy with the true concepts put in for concept weights 0.1, 1 and 10. **Q4:** subtract the weight 0.1 bar from the weight 0.01 bar. The weight 1 and ordinary bars give the original comparison.
**Q5:** the change in loss on nurse sentences when sense 10 is zeroed and when it is multiplied by -1.

</details>

## What this quiz tested

- Q1 tests whether leaving one soft prediction changes the independent head's accuracy.
- Q2 and Q3 compare what the probe can read with what the head does when given true bits across different training objectives.
- Q4 tests whether a tenfold reduction in a loss weight has the same effect at different starting points.
- Q5 separates a predictable shift in a pair of logits from an empirical change in sentence loss.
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
For IIT, try target blocks of 2, 4 and 8 units. Keep the control block disjoint and the same size as the target. How does accuracy change?
The smallest block you can train successfully with this budget only gives an upper bound on the width needed.

For a harder test, freeze the **ordinary** model. Could a rotated subspace work where the first eight units failed?
Follow [11.3](../../../chapter11_representation_geometry/exercises/part3_causal_abstraction_das/11.3_Causal_Abstraction_and_Distributed_Alignment_Search_exercises.ipynb) to fit a rotation on training pairs, then compare it with a random
rotation of the same rank on untouched pairs. We tested fixed blocks here.
For the Backpack, replace ` nurse` with ` doctor` in the prompts **and** in the token you edit. Choose a sense on some prompts and test its effect on new prompts. What happens to the average absolute gap, compared with the signed mean?

## What this lesson doesn't show

- The shapes dataset is drawn in code and its concepts are exact. In the bird experiment, Koh et al. used attributes shared across a species.
  Individual birds can differ, so a disagreement with that annotation needn't be an error about the image.
- The leakage probe is linear and sees two numbers. A failure to find the shape isn't proof that none is there.
- We scanned one word, ` nurse`, on five prompts.
  That one sense carries a gendered association is a finding about this word in this model, not a claim about how all Backpack senses are organised, and sense 10 of ` nurse` has no special status in the architecture.
- IIT here uses a causal model we wrote down and a subspace we chose: aligned units, not a rotated basis, and a task with an exact answer.
  That the trained subspace implements $V$ on held-out pairs does not show that a large network trained this way uses the variable in the same way outside the task.
- Interchange accuracy tests the outputs of one kind of intervention. It does not test every counterfactual the causal model makes a claim about.

## Reading links

- [Concept Bottleneck Models](https://arxiv.org/abs/2007.04612): Koh et al., the bottleneck and its independent, sequential and joint training.
- [Backpack Language Models](https://arxiv.org/abs/2305.16765): Hewitt et al., the architecture and its sense vectors.
- [Inducing Causal Structure for Interpretable Neural Networks](https://arxiv.org/abs/2112.00826): Geiger et al., interchange intervention training.
- [A Geometric Unification of Concept Learning with Concept Cones](https://arxiv.org/abs/2512.07355): concept bottlenecks and sparse autoencoders compared as cones of concept directions, with a containment metric; reading only.
- [11.3 Causal Abstraction and Distributed Alignment Search](../../../chapter11_representation_geometry/exercises/part3_causal_abstraction_das/11.3_Causal_Abstraction_and_Distributed_Alignment_Search_exercises.ipynb): validating a
  subspace you did not train.
'''
