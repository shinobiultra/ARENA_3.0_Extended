# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "Which words come first?", "icon": "1-circle-fill", "subtitle": ""},
    {"title": "When is a token decided?", "icon": "2-circle-fill", "subtitle": ""},
    {"title": "Build a text diffusion model", "icon": "3-circle-fill", "subtitle": ""},
    {"title": "Diffusion against left-to-right", "icon": "4-circle-fill", "subtitle": ""},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": ""},
    {"title": "Bonus", "icon": "star", "subtitle": ""}
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [5.8] Discrete Diffusion Language Models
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
Here is the start of a children's story, and 24 blanks:

> *Once upon a time , there was a* \_\_ \_\_ \_\_ \_\_ \_\_ \_\_ \_\_ \_\_ \_\_ \_\_ \_\_ \_\_ \_\_ \_\_ \_\_ \_\_ \_\_ \_\_ \_\_ \_\_ \_\_ \_\_ \_\_ \_\_

GPT-2 would have no choice here. It writes the next word, then the one after that. A **masked diffusion model** looks at all the blanks at once. It may fill in the last word first, look again, and go on wherever it likes.

So which words does it write first?

- the words that carry the story (who, what, where), and the small words later, the way you'd outline an essay?
- small, common words and full stops, wherever they are, because those are the easiest to guess?
- the words next to the ones it already has?

You'll watch a small model do it, bet on one of the three, and then set up the experiment that tells them apart. After that we take such models apart. When a word is on the page, is it decided? How do you train a model like this, and how many calls does it need? And does the freedom to write in any order help with a task like `add 17 + 24 =`, where you'd write the last digit first by hand?

**In this section you will:**

- write the loop that fills in a story one word at a time, and measure where a model starts and where it goes next, against a random order and a twin model trained on shuffled words
- move one hidden state from one run into another, to find out when a token is decided
- build a masked diffusion model: the loss, the reverse step, three samplers and attention that looks both ways
- train diffusion and left-to-right models of the same size on sums, brackets and questions, each next to a control trained on shuffled answers

**Prerequisites:** [1.1] Transformers from Scratch and [0.3] Optimization & Hyperparameters.

**Time.** The 15 exercises take about 4 to 5 hours, and the quiz takes 25 minutes.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Which words come first?

A small story model fills in blanks, one word per call. You write the loop, look at the order it chooses, and test three explanations for that order.

> ##### Learning Objectives
>
> - Implement confidence decoding, one word at a time
> - Compare the order of a model with a random order and with a twin that never saw word order
> - Design an experiment in which three explanations predict three different pictures

### 2️⃣ When is a token decided?

Some samplers may take a word back. On a toy where every answer is known, you test with activation patching when a visible token can still change.

> ##### Learning Objectives
>
> - Implement forward masking and two rules for hiding tokens again
> - Implement a sampler that revises its own guesses
> - Implement `patch_across_steps`, and compare the step where a token appears with the step where it is decided

### 3️⃣ Build a text diffusion model

You derive the reverse step and the loss, write three samplers and attention with and without a causal mask. Along the way your own code writes stories with the weights from Part 1.

> ##### Learning Objectives
>
> - Derive the reverse step of absorbing diffusion and the weight of each noise level in its loss
> - Implement ancestral, uniform and confidence sampling, and see what fewer calls cost
> - Implement attention that runs in both directions or left to right

### 4️⃣ Diffusion against left-to-right

You train both kinds of model at the same size, each with a control trained on shuffled answers, for three seeds. Then all twelve answer the same questions.

> ##### Learning Objectives
>
> - Implement a control that keeps the answers and breaks their link to the questions
> - Compare accuracy with the control and with a baseline that needs no model
> - Compare the cost of the two kinds of generation, in calls and in milliseconds

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you, each changing one thing in a run you made.

> ##### Learning Objectives
>
> - Predict what happens with fewer steps, other blocks and sums outside the training range
> - Name the result of this lesson that your prediction rests on

### ☆ Bonus

Real diffusion language models, a story from the models you trained, what this lesson doesn't show, and open questions.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

Parts 1, 2 and 3 run on a CPU. The training in Part 4, two quiz questions and one example in the Bonus need a CUDA GPU with about 1 GB of free memory. @@TIME@@ Part 4 downloads 10 MB of TinyStories once.
The solutions notebook has every plot and table, so you can read along without a GPU.

Each time you run setup, it makes a fresh `run-…` folder for figures and checkpoints and prints its name. Earlier runs stay in place. If you run the training of Part 4 again, run setup again first.

<details>
<summary>Where do the files go?</summary>

The run folders are in `artifacts/learner_text_run` in this lesson's directory, and `output_dir` holds the full path. To choose another parent folder, set `ARENA_DIFFUSION_OUTPUT_DIRECTORY` before setup. Part 4 writes its data to `data` in the new run, unless `ARENA_DIFFUSION_DATA_DIRECTORY` points to a folder that already has it.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

from __future__ import annotations

MAIN = __name__ == "__main__"

import json

import os

import hashlib

import time

import random

import statistics

from collections.abc import Callable

import sys

from dataclasses import dataclass

from pathlib import Path

if MAIN:
    import matplotlib.pyplot as plt

if MAIN:
    from matplotlib.colors import ListedColormap

import numpy as np

if MAIN:
    import pandas as pd

import torch as t

import torch.nn as nn

import torch.nn.functional as F

if MAIN:
    from IPython.display import display

chapter = "chapter5_modern_architectures"

root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())

chapter_dir = root_dir / chapter

section_dir = chapter_dir / "exercises" / "part8_diffusion_language_models"

for path in [root_dir, chapter_dir / "exercises"]:
    if str(path) not in sys.path:
        sys.path.append(str(path))

import part8_diffusion_language_models.tests as tests

import part8_diffusion_language_models.utils as utils

from part8_diffusion_language_models import story

if MAIN:
    NUMERICAL_ONLY = os.environ.get("ARENA_DIFFUSION_NUMERICAL_ONLY", "0") == "1"

if MAIN:
    RUN_COPY_WARMUP = not NUMERICAL_ONLY

if MAIN:
    RUN_TEXT_STUDY = not NUMERICAL_ONLY

if MAIN:
    if RUN_TEXT_STUDY and not t.cuda.is_available():
        RUN_TEXT_STUDY = False
        print("No CUDA GPU found: Parts 1 to 3 run on the CPU, and Part 4's training study is skipped.")

if MAIN:
    device = t.device("cuda" if t.cuda.is_available() and not NUMERICAL_ONLY else "cpu")

if MAIN:
    t.set_num_threads(4)

if MAIN:
    t.set_float32_matmul_precision("highest")

if MAIN:
    output_dir = utils.create_run_directory(section_dir)
    assets_dir = output_dir / "figures"
    print(f"Saving this run in {output_dir.name}/ under your output directory.")
    print(f"torch={t.__version__} | device={device} | numerical only={NUMERICAL_ONLY}")

@dataclass(frozen=True)
class DiscreteDiffusionSchedule:
    mask_probs: t.Tensor
    mask_token_id: int

    @property
    def num_steps(self) -> int:
        return int(self.mask_probs.numel())

@dataclass(frozen=True)
class NoisingResult:
    noisy_tokens: t.Tensor
    mask: t.Tensor
    timesteps: t.Tensor

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Which words come first?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A story out of blanks

A masked diffusion model learns from a simple game. Take a piece of text, hide a random part of its words, and ask for the hidden ones. Sometimes one word is missing, sometimes half of them, sometimes all. To write, you play the game backwards: start with blanks and let the model fill them in.

Our model is tiny: 1.3 million parameters and 2,048 words. We trained it for a few minutes on [TinyStories](https://arxiv.org/abs/2305.07759), in windows of 32 words. Three things about it matter here:

- It looks both ways. Every slot sees every other slot.
- Every training window was cut at a random place in a story. So "slot 5" means nothing to it. No slot is the beginning.
- Every slot was hidden equally often. Nothing told it to go from left to right.

The words are whole words and punctuation marks, so you can read everything it does. `__` is a blank.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

stories = story.load_stories()
model = stories.model("seed 0")  # the model runs on the CPU

known = stories.encode("Once upon a time , there was a")
opening = t.zeros(1, story.SLOTS, dtype=t.long)  # 0 is the blank
opening[0, :len(known)] = known
print(stories.text(opening[0]))
print("\nscores for every word in every slot:", tuple(model(opening).shape))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `reveal_next`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

The model gives every slot a probability for each word. In every row, find the blank whose best guess has the highest probability, and write that guess into it. That's one step of **confidence decoding**: fill in what you're surest of, then look again.

`words` has shape `(batch, slots)`, and 0 marks a blank. Every row has at least one. Return the new words and the slot you filled in each row, with shape `(batch,)`. Leave the input tensor as it was.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def reveal_next(model, words: t.Tensor) -> tuple[t.Tensor, t.Tensor]:
    """Fill in one blank per row: the one the model is surest about."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    probability, guess = model(words).softmax(-1).max(-1)
    slot = probability.masked_fill(words != story.MASK, -1.0).argmax(-1)
    rows = t.arange(len(words), device=words.device)
    new = words.clone()
    new[rows, slot] = guess[rows, slot]
    return new, slot
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_reveal_next(reveal_next)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

The model also gives a probability for the slots that are already filled, and those are often very high. How can you make sure that none of them wins?
</details>

<details>
<summary>Help - my guess has the highest score, but the test wants another slot</summary>

Scores from different slots can't be compared. A slot may give a high score to every word. What does softmax do about that?
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** the model will take 24 steps. Which blanks does it fill in first: the words that carry the story, the small common ones, or the ones next to `there was a`? Write down the slot you'd bet on for step 1, and for step 24.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

words, when = opening.clone(), t.full((story.SLOTS,), -1)
for step in range(24):
    words, slot = reveal_next(model, words)
    when[slot] = step
    if step + 1 in (1, 2, 3, 6, 12, 18, 24):
        print(f"{step + 1:>2}  {stories.text(words[0])}")
story.draw_story(stories, words[0], when, "One story, in the order in which it was written")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/diffusion_one_story.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_ONE_STORY</pre>

</details>

Follow the numbers in the corners. Which of the three ideas fits this story?

<details><summary>Answer</summary>

@@ONE_STORY@@
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `fill_blanks`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

One story can fool you. Write the whole loop for a batch, so that we can average over many stories, and give it a second rule as a control.

- `rule="surest"` fills in the blank that the model is surest about, as before.
- `rule="random"` picks one of the remaining blanks in each row, each with the same probability. It then writes the model's best guess for that slot, just like the other rule.

Ask the model again after every word. All rows have the same number of blanks. Return the finished words and `when`, both with shape `(batch, slots)`: `when` is 0 for the slot that was filled first, 1 for the next, and -1 for the words that were known from the start.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def fill_blanks(model, words: t.Tensor, rule: str = "surest", seed: int = 0) -> tuple[t.Tensor, t.Tensor]:
    """Fill in all blanks, one word per row and call. Returns the words, and the step at which each slot was filled."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    generator = t.Generator(device=words.device).manual_seed(seed)
    rows = t.arange(len(words), device=words.device)
    when = t.full_like(words, -1)
    for step in range(int(words[0].eq(story.MASK).sum())):
        if rule == "surest":
            words, slot = reveal_next(model, words)
        else:
            guess = model(words).argmax(-1)
            ticket = t.rand(words.shape, device=words.device, generator=generator)
            slot = ticket.masked_fill(words != story.MASK, -1.0).argmax(-1)
            words = words.clone()
            words[rows, slot] = guess[rows, slot]
        when[rows, slot] = step
    return words, when
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_fill_blanks(fill_blanks)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

For the random rule, give every slot a lottery ticket. Which tickets have to lose for sure?
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now 200 windows from stories that the model hasn't seen. We keep the first eight words and blank out the other 24.

**Make a prediction first:** the figure shows the average step at which each slot is filled. What does the line look like for a model that writes the important words first, wherever they are? And what will this one look like?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

windows = stories.windows[:200]  # none of these stories was used in training

def average_step(model, windows, place, rule="surest"):
    # Hide everything outside `place`, let the model write, and average the step at which each slot was filled.
    _, when = fill_blanks(model, story.keep_only(windows, story.PLACES[place]), rule)
    return t.where(when[0] < 0, t.nan, when.float().mean(0) + 1)

from_start = average_step(model, windows, "start")
at_random = average_step(model, windows, "start", rule="random")

fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
ax.axvspan(-0.5, 7.5, color="#eeeeee", label="known words")
ax.plot(from_start, "o-", color="#2a6f97", label="the model's order")
ax.plot(at_random, ".--", color="grey", label="control: random order")
ax.set(xlabel="slot in the window", ylabel="average step (1 = first)", title="When is each slot filled? 200 stories")
ax.invert_yaxis()
ax.legend()
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/diffusion_order_from_start.png" width="700">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
What does the line say, and which of the three ideas are still alive?

<details><summary>Answer</summary>

@@FROM_START@@
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - three explanations, one experiment (no code)

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

A line that goes from left to right has at least three explanations:

- **Reading direction.** English runs from left to right, and the model has learned to write that way.
- **Neighbours.** The model writes next to words that it knows, and the known words happen to be on the left.
- **Built in.** It has nothing to do with language. Neighbouring slots have similar position embeddings, or our rule prefers them.

You may move the eight known words: to the middle of the window, or to its end. You also have a twin of the model. It has the same size and was trained on the same windows, but in every window **the words were shuffled**. It knows which words are common and which occur together, and nothing about their order.

Sketch the line that each explanation predicts, for known words at the start, in the middle and at the end, for the model and for its twin.

<details><summary>Answer</summary>

| explanation | start | middle | end | twin |
| --- | --- | --- | --- | --- |
| reading direction | left to right | left to right | left to right | flat |
| neighbours | left to right | from the middle outwards, both ways | **right to left** | flat |
| built in | left to right | outwards | right to left | **the same as the model** |

With the words at the start, the first two can't be told apart, and that's the only case we've looked at. Moving them to the end separates the two. The twin separates language from machinery: it has the same position embeddings, the same loss and the same rule.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Move the known words

**Make a prediction first:** the model gets the *last* eight words of a window. Will it write the story backwards?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

twin = stories.model("shuffled")
orders = {
    place: {
        "the model": average_step(model, windows, place),
        "twin trained on shuffled words": average_step(twin, windows, place),
        "control: random order": average_step(model, windows, place, rule="random"),
    }
    for place in story.PLACES
}

fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True, layout="constrained")
styles = {"the model": ("o-", "#2a6f97"), "twin trained on shuffled words": ("x-", "#dd8452"), "control: random order": (".--", "grey")}
for ax, (place, lines) in zip(axes, orders.items()):
    slots = story.PLACES[place]
    ax.axvspan(slots[0] - 0.5, slots[-1] + 0.5, color="#eeeeee", label="known words")
    for name, line in lines.items():
        ax.plot(line, styles[name][0], color=styles[name][1], label=name)
    ax.set(title=f"known words: {place}", xlabel="slot in the window")
axes[0].set_ylabel("average step (1 = first)")
axes[0].invert_yaxis()
axes[1].legend(fontsize=8, loc="lower center")
fig.suptitle("Where does a diffusion model start to write?")
plt.show()

for place, lines in orders.items():
    distance = t.tensor([min(abs(slot - k) for k in story.PLACES[place]) for slot in range(story.SLOTS)])
    print(place)
    for name, line in lines.items():
        near, far = line[distance == 1].mean(), line[distance >= distance.max() - 1].mean()
        print(f"  {name:<32} step {near:4.1f} next to a known word, {far:4.1f} at the far end")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/diffusion_writing_order.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_ORDERS</pre>

</details>

Which explanation survives? Look at the right panel first, then at the twin.

<details><summary>Answer</summary>

@@ORDERS@@
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - which rule names the next slot?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

An average over 200 stories can hide a lot. Here is a sharper test. Before every step, each explanation bets on the slot that the model will fill next:

- *leftmost*: the first blank from the left
- *touching*: any blank right next to a filled slot
- *common word*: the blank whose best guess is the most common word
- *any blank*: a control

Several blanks can touch a filled slot, so a rule often has more than one candidate. Then it picks one of them at random. Write `chance_to_name(score, blank, slot)`: the exact probability that a rule names `slot`, if it picks at random among the blanks with the highest score. `score` and `blank` have shape `(batch, slots)`, and `slot` and the result have shape `(batch,)`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def chance_to_name(score: t.Tensor, blank: t.Tensor, slot: t.Tensor) -> t.Tensor:
    """The probability that a rule names `slot`: it picks at random among the blanks with the highest score."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    score = score.float().masked_fill(~blank, -t.inf)
    candidates = score == score.max(-1, keepdim=True).values
    rows = t.arange(len(score), device=score.device)
    return candidates[rows, slot].float() / candidates.sum(-1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_chance_to_name(chance_to_name)
# END HIDE

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def bets(model, words):
    # Before each step every rule bets on the slot that the model fills next. Returns each rule's average hit rate.
    hits = {name: [] for name in ("leftmost", "touching", "common word", "any blank")}
    for _ in range(int(words[0].eq(story.MASK).sum())):
        blank = words == story.MASK
        filled = F.pad(~blank, (1, 1))  # one extra slot on each side, so that every slot has two neighbours
        guess = model(words).argmax(-1)
        next_words, slot = reveal_next(model, words)
        scores = {
            "leftmost": -t.arange(words.shape[1]).expand_as(words),
            "touching": filled[:, :-2] | filled[:, 2:],
            "common word": stories.counts[guess],
            "any blank": t.zeros_like(words),
        }
        for name, score in scores.items():
            hits[name].append(chance_to_name(score, blank, slot).mean().item())
        words = next_words
    return {name: statistics.mean(values) for name, values in hits.items()}


if MAIN:
    table = pd.DataFrame({
        f"{name}, known words: {place}": bets(m, story.keep_only(windows, story.PLACES[place]))
        for name, m in (("model", model), ("twin", twin)) for place in story.PLACES
    }).T
    print(table.map("{:.0%}".format).to_string())

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_BETS</pre>

</details>

100% would mean that a rule names every single slot. Which rule would you keep, and what does it still miss?

<details><summary>Answer</summary>

@@BETS@@
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the same word, with its neighbours moved away

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

So far we've only watched. Now we change one thing. Take the word in slot 16 of every window and show the model **two** other words of the same window: one `distance` slots to its left and one `distance` slots to its right. All other slots are blank. The word to guess stays the same, its slot stays the same, and the number of visible words stays the same. Only the distance changes.

Write `chance_of_the_word(model, windows, slot, distance)`: the probability that the model gives to the true word at `slot`, with shape `(batch,)`. With `distance=None`, show no words at all.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def chance_of_the_word(model, windows: t.Tensor, slot: int, distance: int | None) -> t.Tensor:
    """P(true word at `slot`) when only the two words `distance` slots to its left and right are visible."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    visible = [] if distance is None else [slot - distance, slot + distance]
    probability = model(story.keep_only(windows, visible))[:, slot].softmax(-1)
    return probability.gather(-1, windows[:, slot, None]).squeeze(-1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_chance_of_the_word(chance_of_the_word)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** some words are easy to guess without any help, because they're everywhere. How much do two neighbours add for a common word like `the`, and how much for a rare one like `needle`?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

true_word = stories.windows[:, 16]
common = stories.counts[true_word] >= stories.counts.sort(descending=True).values[24]  # one of the 25 most common words
distances = range(1, 16)

fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True, layout="constrained")
for ax, (group, rows) in zip(axes, {"one of the 25 most common words": common, "any other word": ~common}.items()):
    for name, m, color in (("the model", model, "#2a6f97"), ("twin trained on shuffled words", twin, "#dd8452")):
        curve = [chance_of_the_word(m, stories.windows[rows], 16, d).mean().item() for d in distances]
        nothing = chance_of_the_word(m, stories.windows[rows], 16, None).mean().item()
        ax.plot(distances, curve, "o-", color=color, label=name)
        ax.axhline(nothing, ls=":", color=color, label=f"{name}, no words visible")
        print(f"{group:<32} {name:<31} no words {nothing:.3f}   distance 1: {curve[0]:.3f}   2: {curve[1]:.3f}   4: {curve[3]:.3f}   15: {curve[-1]:.3f}")
    ax.set(title=f"{group} ({int(rows.sum())} windows)", xlabel="distance of the two visible words")
axes[0].set_ylabel("probability of the true word")
axes[1].legend(fontsize=8)
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/diffusion_two_neighbours.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_NEIGHBOURS</pre>

</details>

What do two words tell the model, and from how far away?

<details><summary>Answer</summary>

@@NEIGHBOURS@@
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

Write your own text and put `__` wherever you like. Can you build a text in which the model starts in the middle, or one with two starting points? What happens to the last blank between two known pieces?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

my_text = "Tom had a red ball . __ __ __ __ __ __ __ __ __ __ __ __ __ __ __ __ __ __ __ and they went home happy ."

pieces = my_text.split()
assert len(pieces) <= story.SLOTS, f"The model has {story.SLOTS} slots, and your text has {len(pieces)} words."
mine = t.zeros(1, story.SLOTS, dtype=t.long)
for slot, piece in enumerate(pieces):
    if piece != "__":
        mine[0, slot] = stories.encode(piece)[0]
written, when = fill_blanks(model, mine)
print(stories.text(written[0]))
story.draw_story(stories, written[0], when[0], "Your text, in the order in which it was written")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/diffusion_your_text.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

@@SUMMARY1@@

So far a word that was written stayed. That was our loop's choice. What if a sampler may change its mind?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ When is a token decided?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Words that may be taken back

In Part 1 a word stayed once it was written. Other samplers are less strict. They show a guess for *every* blank, hide the weakest guesses again, and ask once more. With such a sampler a digit can appear, vanish and come back. So when a token is on the page, has the model decided?

To find out, we need a task where we know the right answer. The prefix is two digits `[a, b]`, and the model has to complete `[a, b, a, a, b, b]`. For `[3, 7]` the answer is `[3, 7, 3, 3, 7, 7]`. There are 100 prefixes. We'll train on 80 and test on the other 20.

First we need the way in: how to hide tokens. A **schedule** gives a masking probability for each noise level, from a little to everything.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def linear_mask_schedule(
    num_steps: int,
    *,
    mask_token_id: int,
    min_mask_prob: float = 0.0,
    max_mask_prob: float = 1.0,
) -> DiscreteDiffusionSchedule:
    if num_steps <= 0:
        raise ValueError("num_steps must be positive.")
    if not 0 <= min_mask_prob <= max_mask_prob <= 1:
        raise ValueError("mask probabilities must satisfy 0 <= min <= max <= 1.")
    return DiscreteDiffusionSchedule(
        mask_probs=t.linspace(min_mask_prob, max_mask_prob, num_steps),
        mask_token_id=mask_token_id,
    )


if MAIN:
    schedule_preview = linear_mask_schedule(6, mask_token_id=10, min_mask_prob=0.25, max_mask_prob=1.0)
    print("masking probability at noise levels 0 to 5:", [round(p, 2) for p in schedule_preview.mask_probs.tolist()])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `apply_forward_noising`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

`input_ids` has shape `(batch, seq)` and `timesteps` has shape `(batch,)`: one noise level per row, an index into `schedule.mask_probs`. Hide each token with the probability of its row, independently of all other tokens. Return a `NoisingResult` with the noisy tokens, the boolean `mask` (True where a token was hidden) and the timesteps. Leave the input as it was, and draw your random numbers with `generator`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def apply_forward_noising(
    input_ids: t.Tensor,
    timesteps: t.Tensor,
    schedule: DiscreteDiffusionSchedule,
    *,
    generator: t.Generator | None = None,
) -> NoisingResult:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if input_ids.ndim != 2:
        raise ValueError("input_ids must have shape (batch, seq).")
    if timesteps.shape != (input_ids.shape[0],):
        raise ValueError("timesteps must have shape (batch,).")
    if timesteps.min() < 0 or timesteps.max() >= schedule.num_steps:
        raise ValueError("timesteps are out of range for schedule.")
    probs = schedule.mask_probs.to(device=input_ids.device, dtype=t.float32)[timesteps]
    random_values = t.rand(input_ids.shape, generator=generator, device=input_ids.device)
    mask = random_values < probs[:, None]
    noisy = input_ids.clone()
    noisy[mask] = schedule.mask_token_id
    return NoisingResult(noisy_tokens=noisy, mask=mask, timesteps=timesteps)
    # END SOLUTION

if MAIN:
    tests.test_forward_noising_extremes_and_seeded_masks(apply_forward_noising, linear_mask_schedule)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

One random number per row would hide whole rows or nothing. What shape should your random numbers have, and what shape do the probabilities need so that the two can be compared?
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    probe_tokens = t.arange(6).repeat(2000, 1)
    empirical = []
    for timestep in range(schedule_preview.num_steps):
        ts = t.full((len(probe_tokens),), timestep)
        gen = t.Generator().manual_seed(100 + timestep)
        empirical.append(apply_forward_noising(probe_tokens, ts, schedule_preview, generator=gen).mask.float().mean().item())
    print("share of 12,000 tokens that you hid:       ", [round(p, 2) for p in empirical])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Next come the pieces that you've built before in [1.1] and [0.3], so here they are ready-made:

- `masked_denoising_loss`: cross-entropy on the hidden tokens only. Visible tokens don't count, because copying them is no achievement.
- `copy_pair_dataset` and `conditional_suffix_noising`: all 100 rows, and noise that never touches the prefix.
- `TinyConditionalDiffusionLM`: two Transformer layers without a causal mask. Unlike the story model it's told the noise level, through a time embedding.
- `train_tiny_diffusion_model`: AdamW on all rows, with fresh noise at every step.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def masked_denoising_loss(logits: t.Tensor, target_ids: t.Tensor, mask: t.Tensor) -> t.Tensor:
    if logits.shape[:-1] != target_ids.shape or target_ids.shape != mask.shape:
        raise ValueError("logits, target_ids, and mask shapes are incompatible.")
    if not mask.any():
        raise ValueError("masked_denoising_loss requires at least one masked token.")
    return F.cross_entropy(logits[mask.bool()].float(), target_ids[mask.bool()].long())


def copy_pair_dataset(device: t.device) -> t.Tensor:
    rows = []
    for first in range(10):
        for second in range(10):
            rows.append([first, second, first, first, second, second])
    return t.tensor(rows, dtype=t.long, device=device)

def conditional_suffix_noising(
    clean_tokens: t.Tensor,
    schedule: DiscreteDiffusionSchedule,
) -> tuple[t.Tensor, t.Tensor, t.Tensor]:
    timesteps = t.randint(1, schedule.num_steps, (clean_tokens.shape[0],), device=clean_tokens.device)
    noising = apply_forward_noising(clean_tokens, timesteps, schedule)
    noisy = noising.noisy_tokens.clone()
    mask = noising.mask.clone()
    noisy[:, :2] = clean_tokens[:, :2]
    mask[:, :2] = False
    no_suffix_mask = mask[:, 2:].sum(dim=1).eq(0)
    if no_suffix_mask.any():
        row_ids = no_suffix_mask.nonzero().flatten()
        suffix_cols = t.randint(2, clean_tokens.shape[1], (row_ids.numel(),), device=clean_tokens.device)
        noisy[row_ids, suffix_cols] = schedule.mask_token_id
        mask[row_ids, suffix_cols] = True
    return noisy, mask, timesteps


class TinyConditionalDiffusionLM(nn.Module):
    def __init__(
        self,
        *,
        vocab_size: int = 11,
        seq_len: int = 6,
        num_steps: int = 6,
        d_model: int = 96,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.token_embed = nn.Embedding(vocab_size, d_model)
        self.position_embed = nn.Embedding(seq_len, d_model)
        self.time_embed = nn.Embedding(num_steps, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=2 * d_model,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=2)
        self.unembed = nn.Linear(d_model, vocab_size)

    def forward(self, input_ids: t.Tensor, timesteps: t.Tensor) -> t.Tensor:
        positions = t.arange(self.seq_len, device=input_ids.device)
        hidden = (
            self.token_embed(input_ids)
            + self.position_embed(positions)[None, :, :]
            + self.time_embed(timesteps)[:, None, :]
        )
        return self.unembed(self.transformer(hidden))


def train_tiny_diffusion_model(
    model: TinyConditionalDiffusionLM,
    train_tokens: t.Tensor,
    schedule: DiscreteDiffusionSchedule,
    *,
    steps: int = 1200,
    learning_rate: float = 2e-3,
    seed: int = 5505,
    record_every: int = 25,
) -> dict[str, list[float] | list[int]]:
    t.manual_seed(seed)
    t.cuda.manual_seed_all(seed)
    model.train()
    optimizer = t.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    recorded_steps, losses = [], []
    for step in range(steps):
        noisy, mask, timesteps = conditional_suffix_noising(train_tokens, schedule)
        loss = masked_denoising_loss(model(noisy, timesteps), train_tokens, mask)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 0 or (step + 1) % record_every == 0 or step + 1 == steps:
            recorded_steps.append(step + 1)
            losses.append(float(loss.detach().item()))
    model.eval()
    return {"steps": recorded_steps, "losses": losses}

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `confidence_remask` and `uniform_remask`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

The sampler shows a guess in every slot and then hides some of them again. Which ones?

- `confidence_remask(logits, current_tokens, ...)` writes the model's best guess into every slot, then hides the slots where the best guess has the lowest probability.
- `uniform_remask(tokens, ...)` takes tokens as they are and hides slots at random. It hides the same number, so it's the control for *which* slots get hidden.

`logits` has shape `(batch, length, vocab)`. Both functions hide exactly `round(length * next_mask_fraction)` slots per row, with Python's `round`, and return new tokens of shape `(batch, length)`. Reject fractions outside `[0, 1]` with a `ValueError`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def confidence_remask(
    logits: t.Tensor,
    current_tokens: t.Tensor,
    *,
    mask_token_id: int,
    next_mask_fraction: float,
) -> t.Tensor:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if not 0 <= next_mask_fraction <= 1:
        raise ValueError("next_mask_fraction must be in [0, 1].")
    probs = F.softmax(logits.float(), dim=-1)
    confidence, predictions = probs.max(dim=-1)
    new_tokens = predictions.to(dtype=current_tokens.dtype)
    num_to_mask = int(round(next_mask_fraction * current_tokens.shape[1]))
    if num_to_mask == 0:
        return new_tokens
    low_conf = confidence.topk(k=num_to_mask, dim=-1, largest=False).indices
    new_tokens.scatter_(1, low_conf, mask_token_id)
    return new_tokens
    # END SOLUTION

def uniform_remask(
    tokens: t.Tensor,
    *,
    mask_token_id: int,
    next_mask_fraction: float,
    generator: t.Generator | None = None,
) -> t.Tensor:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if not 0 <= next_mask_fraction <= 1:
        raise ValueError("next_mask_fraction must be in [0, 1].")
    num_to_mask = int(round(next_mask_fraction * tokens.shape[1]))
    if num_to_mask == 0:
        return tokens.clone()
    scores = t.rand(tokens.shape, generator=generator, device=tokens.device)
    chosen = scores.topk(k=num_to_mask, dim=-1, largest=False).indices
    remasked = tokens.clone()
    remasked.scatter_(1, chosen, mask_token_id)
    return remasked
    # END SOLUTION

if MAIN:
    tests.test_confidence_remask_and_uniform_control(confidence_remask, uniform_remask)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

How do you get the positions of the `n` smallest numbers in each row, without a loop? For the random version, which numbers could you sort instead of the probabilities?
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `conditional_diffusion_sample`

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20-25 minutes on this exercise.
> ```

Now the whole sampler. Keep the two-digit prefix and start with four MASKs. Then go through the reverse steps `num_steps - 1`, ..., `1`, `0`. At each step:

1. Run the model on the current row, with this step as its timestep.
2. Take the best guess for **all four** suffix slots, also for those that are visible already.
3. At step 0, you're done. At every other step, hide `schedule.mask_probs[step - 1]` of the four slots again, with `confidence_remask` or `uniform_remask` (pass the generator on).

You'll need the Transformer's hidden states later. So run the model in pieces: add the three embeddings, call `model.transformer` exactly once per step, and then `model.unembed`.

Return four things: the final rows `(batch, 6)`, the rows **after** each step `(steps, batch, 6)`, a list with the mean entropy of the suffix guesses at each step (use `token_entropy`), and a list with the detached outputs of `model.transformer`. All of them start with the highest reverse step.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def token_entropy(logits: t.Tensor) -> t.Tensor:
    """How unsure the model is in each slot, in nats: 0 if one token has all the probability."""
    log_probs = F.log_softmax(logits.float(), dim=-1)
    return -(log_probs.exp() * log_probs).sum(dim=-1)

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def conditional_diffusion_sample(
    model: TinyConditionalDiffusionLM,
    prefixes_and_targets: t.Tensor,
    schedule: DiscreteDiffusionSchedule,
    *,
    remask: str = "confidence",
    generator: t.Generator | None = None,
) -> tuple[t.Tensor, t.Tensor, list[float], list[t.Tensor]]:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    current = t.full_like(prefixes_and_targets, schedule.mask_token_id)
    current[:, :2] = prefixes_and_targets[:, :2]
    trajectory, entropy_by_step, activations = [], [], []
    for step in reversed(range(schedule.num_steps)):
        timesteps = t.full((current.shape[0],), step, device=current.device, dtype=t.long)
        hidden = (
            model.token_embed(current)
            + model.position_embed(t.arange(model.seq_len, device=current.device))[None, :, :]
            + model.time_embed(timesteps)[:, None, :]
        )
        denoised_hidden = model.transformer(hidden)
        logits = model.unembed(denoised_hidden)
        activations.append(denoised_hidden.detach())
        entropy_by_step.append(token_entropy(logits[:, 2:]).mean().item())
        predictions = logits.argmax(dim=-1)
        predictions[:, :2] = prefixes_and_targets[:, :2]
        if step == 0:
            current = predictions
        else:
            next_fraction = float(schedule.mask_probs[step - 1].item())
            if remask == "confidence":
                suffix = confidence_remask(
                    logits[:, 2:], predictions[:, 2:],
                    mask_token_id=schedule.mask_token_id,
                    next_mask_fraction=next_fraction,
                )
            elif remask == "uniform":
                suffix = uniform_remask(
                    predictions[:, 2:],
                    mask_token_id=schedule.mask_token_id,
                    next_mask_fraction=next_fraction,
                    generator=generator,
                )
            else:
                raise ValueError("remask must be 'confidence' or 'uniform'.")
            current = t.cat([prefixes_and_targets[:, :2], suffix], dim=1)
        trajectory.append(current.clone())
    return current, t.stack(trajectory), entropy_by_step, activations
    # END SOLUTION

if MAIN:
    tests.test_conditional_diffusion_sample_preserves_prefix_and_records_steps(conditional_diffusion_sample, TinyConditionalDiffusionLM, copy_pair_dataset, linear_mask_schedule)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Which slice of the logits do the remasking functions need, so that the prefix can never be hidden? And what do you put back in front of the new suffix?
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Does it learn the rule?

We train two models of the same size, for the same number of steps. The second one is a control: its 80 training rows have their suffixes shuffled, so the prefix no longer tells you the suffix. (Each model has its own random seed.)

We score the 20 prefixes that neither has seen. "Suffix digits" counts single digits, and "whole rows" needs all four to be right.

**Make a prediction first:** the training loss of the shuffled model will fall, too. How many of the 20 new rows will it complete?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def stable_commitment_times(tokens_over_steps: t.Tensor, target_tokens: t.Tensor, mask_token_id: int) -> t.Tensor:
    """The first row of the trajectory from which a token is visible and right, and stays so. -1 if there's none."""
    right = tokens_over_steps.eq(target_tokens.unsqueeze(0)) & tokens_over_steps.ne(mask_token_id)
    stable = right.flip(0).cumprod(dim=0).bool().flip(0)
    first_stable = stable.float().argmax(dim=0).long()
    return t.where(stable.any(dim=0), first_stable, t.full_like(first_stable, -1))

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def evaluate_model(model, heldout_tokens, schedule):
    fully_masked = heldout_tokens.clone()
    fully_masked[:, 2:] = schedule.mask_token_id
    timesteps = t.full((heldout_tokens.shape[0],), schedule.num_steps - 1, device=device, dtype=t.long)
    suffix_mask = t.zeros_like(heldout_tokens, dtype=t.bool)
    suffix_mask[:, 2:] = True
    with t.inference_mode():
        logits = model(fully_masked, timesteps)
        heldout_loss = masked_denoising_loss(logits, heldout_tokens, suffix_mask).item()
        heldout_accuracy = logits.argmax(-1)[suffix_mask].eq(heldout_tokens[suffix_mask]).float().mean().item()
        sampled, trajectory, entropy, _ = conditional_diffusion_sample(model, heldout_tokens, schedule)
    return {
        "heldout_loss": heldout_loss,
        "heldout_accuracy": heldout_accuracy,
        "suffix_accuracy": sampled[:, 2:].eq(heldout_tokens[:, 2:]).float().mean().item(),
        "exact_match": sampled.eq(heldout_tokens).all(1).float().mean().item(),
        "sampled": sampled,
        "trajectory": trajectory,
        "entropy": entropy,
        "suffix_accuracy_by_step": trajectory[:, :, 2:].eq(heldout_tokens[None, :, 2:]).float().mean((1, 2)).tolist(),
        "mask_fraction_by_step": trajectory[:, :, 2:].eq(schedule.mask_token_id).float().mean((1, 2)).tolist(),
        "stable_commitment": stable_commitment_times(trajectory, heldout_tokens, schedule.mask_token_id),
    }

if MAIN:
    if RUN_COPY_WARMUP:
        # Exact split, full-batch training, and fixed seeds make this result reproducible.
        t.manual_seed(5505)
        t.cuda.manual_seed_all(5505)
        all_tokens = copy_pair_dataset(device)
        split = t.randperm(len(all_tokens), device=device)
        train_tokens, heldout_tokens = all_tokens[split[:80]], all_tokens[split[80:]]
        schedule = linear_mask_schedule(6, mask_token_id=10, min_mask_prob=0.25, max_mask_prob=1.0)

        main_model = TinyConditionalDiffusionLM().to(device)
        main_curve = train_tiny_diffusion_model(main_model, train_tokens, schedule, seed=5505)

        # Matched negative control: same architecture and optimizer, but suffix labels are permuted.
        t.manual_seed(5506)
        shuffled_train = train_tokens.clone()
        shuffled_train[:, 2:] = train_tokens[t.randperm(len(train_tokens), device=device), 2:]
        shuffled_model = TinyConditionalDiffusionLM().to(device)
        shuffled_curve = train_tiny_diffusion_model(shuffled_model, shuffled_train, schedule, seed=5506)

        main_result = evaluate_model(main_model, heldout_tokens, schedule)
        shuffled_result = evaluate_model(shuffled_model, heldout_tokens, schedule)

        assert main_result["exact_match"] >= 0.95
        assert shuffled_result["suffix_accuracy"] <= 0.25

        metrics = pd.DataFrame({
            "metric": ["suffix digits, one call", "suffix digits, six steps", "whole rows, six steps"],
            "trained on the rule": [main_result["heldout_accuracy"], main_result["suffix_accuracy"], main_result["exact_match"]],
            "trained on shuffled suffixes": [shuffled_result["heldout_accuracy"], shuffled_result["suffix_accuracy"], shuffled_result["exact_match"]],
        })
        print(metrics.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_COPY_WARMUP:
        timesteps = list(reversed(range(schedule.num_steps)))
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)

        axes[0, 0].plot(main_curve["steps"], main_curve["losses"], color="#2a6f97", lw=2.5, label="the rule")
        axes[0, 0].plot(shuffled_curve["steps"], shuffled_curve["losses"], color="#c44e52", lw=2.5, label="shuffled suffixes")
        axes[0, 0].set_yscale("log")
        axes[0, 0].set(title="Training loss", xlabel="optimizer step", ylabel="masked-token loss")
        axes[0, 0].legend(frameon=False)

        x = np.arange(len(metrics))
        axes[0, 1].bar(x - 0.18, metrics["trained on the rule"], 0.36, color="#55a868", label="the rule")
        axes[0, 1].bar(x + 0.18, metrics["trained on shuffled suffixes"], 0.36, color="#c44e52", label="shuffled suffixes")
        axes[0, 1].set_ylim(0, 1.05)
        axes[0, 1].set_xticks(x, ["digits,\none call", "digits,\nsix steps", "whole rows,\nsix steps"])
        axes[0, 1].set(title="20 new prefixes", ylabel="accuracy")
        axes[0, 1].legend(frameon=False)

        axes[1, 0].plot(timesteps, main_result["entropy"], marker="o", color="#8172b2", label="the rule")
        axes[1, 0].plot(timesteps, shuffled_result["entropy"], marker="o", color="#dd8452", label="shuffled suffixes")
        axes[1, 0].invert_xaxis()
        axes[1, 0].set(title="Uncertainty during denoising", xlabel="diffusion timestep", ylabel="mean suffix entropy")
        axes[1, 0].legend(frameon=False)

        positions = np.arange(6)
        commitment = main_result["stable_commitment"].float().mean(0).cpu()
        axes[1, 1].bar(positions, commitment, color=["#4c72b0", "#4c72b0", "#55a868", "#55a868", "#dd8452", "#dd8452"])
        axes[1, 1].set_xticks(positions)
        axes[1, 1].set(title="When tokens become stably correct", xlabel="token position", ylabel="trajectory row")
        fig.savefig(assets_dir / "diffusion_copy_controls.png", dpi=150)
        plt.show()


        def trajectory_panel(ax, trajectory, target, title):
            target = target.cpu()
            trajectory = trajectory.cpu()
            state = t.where(
                trajectory.eq(schedule.mask_token_id),
                0,
                t.where(trajectory.eq(target[None, :]), 2, 1),
            )
            ax.imshow(state, cmap=ListedColormap(["#d9d9d9", "#c44e52", "#55a868"]), vmin=0, vmax=2, aspect="auto")
            for row in range(trajectory.shape[0]):
                for col in range(trajectory.shape[1]):
                    token = "MASK" if trajectory[row, col] == schedule.mask_token_id else str(int(trajectory[row, col]))
                    ax.text(col, row, token, ha="center", va="center", fontsize=9)
            ax.set_xticks(range(6), ["a", "b", "a", "a", "b", "b"])
            ax.set_yticks(range(6), [f"t={x}" for x in timesteps])
            ax.set_title(title)

        example = 0
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
        trajectory_panel(axes[0], main_result["trajectory"][:, example], heldout_tokens[example], "Trained on the rule")
        trajectory_panel(axes[1], shuffled_result["trajectory"][:, example], heldout_tokens[example], "Trained on shuffled suffixes")
        fig.savefig(assets_dir / "diffusion_copy_trajectory.png", dpi=150)
        plt.show()

        for name, result in (("the rule", main_result), ("shuffled suffixes", shuffled_result)):
            print(f"trained on {name}")
            for timestep, tokens in zip(timesteps, result["trajectory"][:, example].tolist()):
                print(f"  after step {timestep}:", " ".join("_" if token == 10 else str(token) for token in tokens))
        print("right answer:  ", " ".join(map(str, heldout_tokens[example].tolist())))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/diffusion_copy_training.png" width="1000">

<img src="media/diffusion_copy_trajectory.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_COPY_METRICS</pre>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_COPY_TRACE</pre>

On a CPU, the split and the numbers can differ.
</details>

Follow one digit down the left trajectory (grey is hidden, green is right, red is wrong). Does it stay on the page once it's there? And what does the falling red training curve tell you about new prefixes?

<details><summary>Answer</summary>

@@COPY@@
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## When is a token decided?

The trajectory shows *when* a digit is visible. It can't show when the model *decides* on it. A digit could be settled at the step where it appears. Or the model could work it out from the prefix again and again, until the last step. Both give the same picture.

**Activation patching** can tell the two apart. ([1.4.1] is built on it.) Take a run A and a run B whose prefixes differ in both digits. Run A again, and at one reverse step replace the Transformer's output at one position with the output that run B had there, at the same step. Everything else stays A. Does A's final digit at this position become B's?

At the last step, 0, it has to: there the patched state goes straight into the final answer. So step 0 is our positive control. The question is how much *earlier* a patch works. We'll call the earliest step at which one patch sets the final digit the **decision step**. (That's our name, not a standard term.)

Two comparisons come with it:

- **another position:** patch a slot that copies the *other* prefix digit. That should do nothing here.
- **a hand-built copier** with no training. In a hidden slot it copies the prefix, and whatever is visible it copies back. So we know its answer in advance: a token that stays visible is decided.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `patch_across_steps`

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

1. Sample run B with `conditional_diffusion_sample`, and keep its hidden states (the fourth return value).
2. Sample run A again, with a forward hook on `model.transformer`. On the one call that belongs to reverse step `step`, the hook replaces the output at `position` with run B's.
3. Return one boolean per example: is A's final token at `read_position` the same as B's? (`read_position` is `position`, unless you're told otherwise.)

Give every sampling call a fresh generator with the same `seed`, so that random remasking hides the same slots in both runs. Remove the hook afterwards, even if sampling fails.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def patch_across_steps(
    model,
    run_a,
    run_b,
    schedule,
    *,
    position: int,
    step: int,
    read_position: int | None = None,
    remask: str = "confidence",
    seed: int = 0,
):
    """Copy run B's denoised hidden state at one position and one reverse step into run A.

    Returns one boolean per example: does run A's final token at `read_position` (by default the patched
    position) now equal run B's?
    """
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    read_position = position if read_position is None else read_position
    def sample(tokens):
        generator = t.Generator(device=tokens.device).manual_seed(seed)
        return conditional_diffusion_sample(model, tokens, schedule, remask=remask, generator=generator)

    with t.inference_mode():
        final_b, _, _, hidden_b = sample(run_b)
    call_to_patch = schedule.num_steps - 1 - step  # the sampler runs reverse steps num_steps-1, ..., 0
    calls = 0

    def overwrite_one_position(module, inputs, output):
        nonlocal calls
        if calls == call_to_patch:
            output = output.clone()
            output[:, position] = hidden_b[call_to_patch][:, position]
        calls += 1
        return output

    handle = model.transformer.register_forward_hook(overwrite_one_position)
    try:
        with t.inference_mode():
            final_patched, *_ = sample(run_a)
    finally:
        handle.remove()
    return final_patched[:, read_position].eq(final_b[:, read_position])
    # END SOLUTION


if MAIN:
    tests.test_patch_across_steps(patch_across_steps)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

The sampler calls `model.transformer` once per reverse step and starts with the highest. How can a hook know which call it's in? And what happens to the model's output if a hook returns something?
</details>

<details><summary>Help - why the transformer's output and not its input?</summary>

Patching the output changes only this position's logits at this step, so any effect on the final token has to travel
through the sampler. For example, a patched guess might stay visible, or its confidence might change which
other position gets remasked. Patching the input would let attention spread B's digit to other positions in the
same call.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** look at your trained model's trajectory again, and pick a digit that's visible after the first step. If you patch it on the next call (reverse step 4), will its final value follow run B?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def patching_study(model, run_a, run_b, schedule, *, remask="confidence", seed=0):
    # For every suffix position and reverse step: does one patch set the final token? Plus run A's reveal steps.
    reverse_steps = list(reversed(range(schedule.num_steps)))

    @t.inference_mode()
    def baseline(rows):
        generator = t.Generator(device=rows.device).manual_seed(seed)
        final, trace, *_ = conditional_diffusion_sample(model, rows, schedule, remask=remask, generator=generator)
        return final[:, 2:], trace

    suffix_a, trajectory = baseline(run_a)
    suffix_b, _ = baseline(run_b)
    same = suffix_a.eq(suffix_b)
    if same.any():
        raise ValueError(
            f"Unpatched A and B already agree at {same.sum().item()} of {same.numel()} suffix entries. "
            "Choose partner prefixes with different unpatched predictions before measuring flips."
        )

    flips, control_flips = {}, {}
    for position in range(2, 6):
        other_digit = [4, 5] if position < 4 else [2, 3]
        for step in reverse_steps:
            flips[position, step] = patch_across_steps(
                model, run_a, run_b, schedule, position=position, step=step, remask=remask, seed=seed
            ).cpu()
            control_flips[position, step] = patch_across_steps(
                model, run_a, run_b, schedule, position=other_digit[step % 2], step=step,
                read_position=position, remask=remask, seed=seed,
            ).cpu()
    visible = trajectory[:, :, 2:].ne(schedule.mask_token_id).cpu()  # (row, example, position)
    first_reveal = schedule.num_steps - 1 - visible.float().argmax(0)  # (example, position)
    # Was the token already visible in the input to reverse step s? (Row r of the trajectory is the state
    # after reverse step num_steps-1-r, which is the input to the next step.)
    visible_at_input = {s: visible[schedule.num_steps - 2 - s] for s in reverse_steps[1:]}
    # The decision step: the earliest reverse step at which one patch sets the final token.
    decision_step = t.stack([
        t.tensor(reverse_steps)[t.stack([flips[p, s] for s in reverse_steps]).float().argmax(0)]
        for p in range(2, 6)
    ], dim=1)  # (example, position)
    return {"steps": reverse_steps, "flips": flips, "control_flips": control_flips,
            "first_reveal": first_reveal, "visible_at_input": visible_at_input, "decision_step": decision_step}


def follows_rate(flips, position, steps):
    return [flips[position, step].float().mean().item() for step in steps]


if MAIN:
    if RUN_COPY_WARMUP:
        # Partner prefixes: both digits shifted by 5, so every answer position differs between the runs.
        run_b = ((heldout_tokens[:, :2] + 5) % 10)[:, [0, 1, 0, 0, 1, 1]]
        copier = utils.HandBuiltCopier(schedule.num_steps).to(device).eval()
        studies = {
            "your trained model": patching_study(main_model, heldout_tokens, run_b, schedule),
            "hand-built copier": patching_study(copier, heldout_tokens, run_b, schedule),
        }
        rows = []
        for name, study in studies.items():
            for position in range(2, 6):
                p = position - 2
                # Patches at steps 1 and later, where run A already showed this token in its input.
                after = t.cat([study["flips"][position, s][study["visible_at_input"][s][:, p]]
                               for s in study["steps"][1:-1]])
                rows.append({
                    "model": name, "position": position,
                    "mean first reveal": study["first_reveal"][:, p].float().mean().item(),
                    "mean decision step": study["decision_step"][:, p].float().mean().item(),
                    "follows B, patched while visible": after.float().mean().item() if len(after) else float("nan"),
                    "follows B, other digit patched": t.stack(
                        [study["control_flips"][position, s] for s in study["steps"]]).float().mean().item(),
                })
        patch_table = pd.DataFrame(rows)
        print(patch_table.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

        fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), constrained_layout=True)
        def rates(study, kind):  # (position, step): how often one patch sets the final digit
            return np.array([follows_rate(study[kind], position, study["steps"]) for position in range(2, 6)])

        trained = studies["your trained model"]
        panels = {name: rates(study, "flips") for name, study in studies.items()}
        panels["control: your model,\nother digit patched"] = rates(trained, "control_flips")
        for ax, (name, grid) in zip(axes, panels.items()):
            image = ax.imshow(grid, vmin=0, vmax=1, cmap="Blues", aspect="auto")
            study = studies.get(name, trained)
            for row in range(4):
                column = schedule.num_steps - 1 - study["first_reveal"][:, row].float().mean().item()
                ax.plot([column, column], [row - 0.4, row + 0.4], color="#dd8452", lw=4, label="first visible (mean)" if row == 0 else None)
            ax.set(title=name, xlabel="reverse step patched", xticks=range(6), xticklabels=study["steps"], yticks=range(4), yticklabels=[f"slot {p}" for p in range(2, 6)])
        axes[0].legend(fontsize=8, loc="lower left")
        fig.colorbar(image, ax=axes, label="final digit follows run B")
        fig.suptitle("When does one patch set the final digit? (step 0 has to work: it writes the answer)")
        plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/diffusion_decision_steps.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_PATCH_TABLE</pre>

</details>

Each row of a panel is one slot, and time runs from left to right. The orange bar marks when the digit first becomes visible, on average. How early can you change the final digit of your trained model?

<details><summary>Answer</summary>

@@PATCH@@
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

Change the prefix, the rule for hiding or the seed. Can you find a run in which a *wrong* digit appears and is put right later?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_COPY_WARMUP:
        # Change these values, then run the cell again.
        play_a, play_b = 8, 1
        play_remask = "confidence"  # compare with "uniform"
        play_seed = 17
        play_target = t.tensor([[play_a, play_b, play_a, play_a, play_b, play_b]], device=device)
        play_generator = t.Generator(device=device).manual_seed(play_seed)
        with t.inference_mode():
            play_output, play_trajectory, play_entropy, _ = conditional_diffusion_sample(
                main_model,
                play_target,
                schedule,
                remask=play_remask,
                generator=play_generator,
            )
        for timestep, tokens in zip(timesteps, play_trajectory[:, 0].tolist()):
            print(f"after step {timestep}:", " ".join("_" if token == 10 else str(token) for token in tokens))
        print("target:", play_target[0].tolist())
        print("output:", play_output[0].tolist())

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_PLAY_COPY</pre>

</details>

## Summary of 2️⃣

@@SUMMARY2@@
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Build a text diffusion model
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## From one word per call to many

The story model needed 24 calls for 24 blanks. A left-to-right model with a cache needs 24 calls, too, and each of its calls is cheaper. If diffusion is to be of any use for speed, it has to fill in several blanks per call. Can it?

For that we need the theory behind the game of hiding and guessing. It's called **absorbing diffusion**: a token stays as it is or becomes MASK, and what's hidden stays hidden. With $T$ noise levels, a token is hidden at level $k$ with probability $p_k = k/T$.

Writing goes the other way, from level $t$ to a lower level $s$. A token that's visible stays. A token that's hidden at level $t$ was already hidden at level $s$ with probability $p_s/p_t$. (Of the tokens hidden at level $t$, that share was hidden earlier.) So it stays hidden with that probability. Otherwise it's revealed, and the model says what it is.

From here on `mask_id` can be any number, and `eligible` marks the slots that the model has to fill. Everything else is given.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

from tokenizers import Tokenizer

from part8_diffusion_language_models import text_data
from part8_diffusion_language_models import text_diffusion_tests as diffusion_checks
from part8_diffusion_language_models import text_model_tests as model_checks
from part8_diffusion_language_models import text_training_tests as training_checks
from part8_diffusion_language_models.text_data import CONTEXT_SLOTS, EOS_ID, MASK_ID, PAD_ID, TARGET_SLOTS
from part8_diffusion_language_models.tensor_plumbing import prepare_text_tensors

# Ready-made: hide eligible slots, draw one token per slot, and the entropy of each slot's distribution.
from part8_diffusion_language_models.text_diffusion_methods import categorical_tokens, entropy_from_probs, mask_targets

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement the reverse step

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

`clean_prediction_probs(logits, mask_id, temperature)` turns scores into probabilities for real words. MASK isn't a word, so its probability is exactly 0. At temperature 0, the best word gets probability 1. Don't change the logits that you were given.

`absorbing_reverse_probs(clean_probs, current, p_t, p_s, mask_id)` returns the distribution of every token at the lower noise level $s$, with shape `(batch, length, vocab)`:

- A visible token keeps its value with probability 1.
- A hidden token stays hidden with probability $p_s/p_t$. The rest of the probability is shared out as in `clean_probs`.

Raise a `ValueError` for a negative temperature, and unless $0 \le p_s \le p_t \le 1$ and $p_t > 0$.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def clean_prediction_probs(logits: t.Tensor, mask_id: int, temperature: float):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    """Exclude MASK from the clean distribution; temperature zero is greedy."""
    if temperature < 0 or not 0 <= mask_id < logits.shape[-1]:
        raise ValueError("temperature must be nonnegative and MASK must be in the vocabulary")
    clean_logits = logits.clone()
    clean_logits[..., mask_id] = -t.inf
    if temperature == 0:
        return F.one_hot(clean_logits.argmax(-1), logits.shape[-1]).to(logits.dtype)
    return (clean_logits / temperature).softmax(-1)
    # END SOLUTION

def absorbing_reverse_probs(clean_probs: t.Tensor, current: t.Tensor,
                            p_t: float, p_s: float, mask_id: int):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    """Exact normalized reverse kernel: clean mass 1-p_s/p_t, MASK mass p_s/p_t."""
    if not 0 <= p_s <= p_t <= 1 or p_t == 0:
        raise ValueError("require 0 <= p_s <= p_t <= 1 and p_t > 0")
    if clean_probs.shape[:-1] != current.shape:
        raise ValueError("probability and token shapes disagree")
    reverse = clean_probs * (1 - p_s/p_t)
    reverse = reverse.clone()
    reverse[..., mask_id] = p_s/p_t
    point_mass = F.one_hot(current, clean_probs.shape[-1]).to(clean_probs.dtype)
    return t.where(current.eq(mask_id)[..., None], reverse, point_mass)
    # END SOLUTION

# HIDE
if MAIN:
    diffusion_checks.test_clean_distribution(clean_prediction_probs)

if MAIN:
    diffusion_checks.test_reverse_kernel_matches_bayes(absorbing_reverse_probs)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

What should the result be for $p_s = 0$, and for $p_s = p_t$? Work out both by hand before you write the general case. And which value can you give a score so that softmax turns it into exactly 0?
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `sample_text_diffusion`

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 30-40 minutes on this exercise.
> ```

Start with every eligible slot at MASK, then count `k` down from `steps` to 1. At each step call `model_fn(tokens, p_t)` on all tokens, with `p_t = k / steps` and `p_s = (k - 1) / steps`. Three rules decide what happens to the hidden slots:

- **ancestral:** draw every slot from your `absorbing_reverse_probs`. How many get revealed is a matter of chance.
- **confidence:** draw a word for each hidden slot, then hide the ones with the lowest probability again, until `floor(w * p_s)` of the `w` slots are hidden.
- **uniform:** the same number, but chosen at random. It's the control for confidence.

A word that's visible is never changed. (The loss doesn't train the model's scores for visible slots, so they can be anything.) For the confidence rule, use the probability at temperature **1**, whatever temperature you draw words with. Otherwise greedy drawing makes every word look certain.

Two more options:

- `temperatures=(first, last)`: move from one to the other in equal steps.
- `block_size`: finish the first `block_size` slots with all `steps`, then the next ones, while later blocks stay MASK. `None` means one block.

Return `(tokens, states, records)`. `states` has shape `(calls + 1, batch, length)` and starts with everything hidden. `records` has a dictionary per call with `block`, `p_t`, `p_s`, `temperature`, `model_calls` (1, 2, 3, ...) and `input_tokens` (how many tokens the model read in this call), and for the active slots `active_positions` `(w,)`, `entropy` and `masked_before`, both `(batch, w)`. With `record_trace=False`, leave out those three and return `None` for `states`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def sample_text_diffusion(model_fn: Callable, conditioning: t.Tensor, eligible: t.Tensor,
                          mask_id: int, *, steps: int, sampler: str = "ancestral",
                          temperatures: tuple[float, float] = (1., 1.),
                          block_size: int | None = None, generator: t.Generator | None = None,
                          record_trace: bool = True):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    """Fill in all eligible slots in `steps` calls per block. model_fn(tokens, noise level) returns logits."""
    if steps < 1 or sampler not in {"ancestral", "confidence", "uniform"}:
        raise ValueError("choose positive steps and an explicit sampler")
    if eligible.shape != conditioning.shape or eligible.dtype != t.bool or conditioning.ndim != 2:
        raise ValueError("conditioning and boolean eligibility must be two-dimensional")
    if not t.equal(eligible, eligible[:1].expand_as(eligible)):
        raise ValueError("this teaching sampler uses the same fixed target slots for every row")
    positions = eligible[0].nonzero().flatten()
    if not len(positions) or min(temperatures) < 0:
        raise ValueError("need target slots and nonnegative temperatures")
    block_size = len(positions) if block_size is None else block_size
    if block_size < 1:
        raise ValueError("block size must be positive")
    tokens = conditioning.masked_fill(eligible, mask_id)
    states = [tokens.detach().clone()] if record_trace else []
    records = []
    for block, active in enumerate(positions.split(block_size)):
        for step in range(steps, 0, -1):
            p_t, p_s = step/steps, (step-1)/steps
            progress = (steps-step)/max(steps-1, 1)
            temperature = temperatures[0] + progress*(temperatures[1]-temperatures[0])
            logits = model_fn(tokens, p_t)
            probabilities = clean_prediction_probs(logits[:, active], mask_id, temperature)
            model_probabilities = clean_prediction_probs(logits[:, active], mask_id, 1.) if (sampler == "confidence" or record_trace) else None
            previous = tokens[:, active].clone()
            if sampler == "ancestral":
                reverse = absorbing_reverse_probs(probabilities, previous, p_t, p_s, mask_id)
                updated = categorical_tokens(reverse, generator=generator)
            else:
                proposed = categorical_tokens(probabilities, generator=generator)
                was_masked = previous.eq(mask_id)
                updated = t.where(was_masked, proposed, previous)
                if sampler == "confidence":
                    priority = model_probabilities.gather(-1, proposed[..., None]).squeeze(-1)
                else:
                    priority = t.rand(updated.shape, device=tokens.device, generator=generator)
                priority = priority.masked_fill(~was_masked, t.inf)
                count = int(len(active)*p_s)
                remasked = priority.argsort(dim=-1, stable=True)[:, :count]
                updated.scatter_(1, remasked, mask_id)
            tokens[:, active] = updated
            record = {"block": block, "p_t": p_t, "p_s": p_s, "temperature": temperature,
                      "model_calls": len(records)+1, "input_tokens": tokens.numel()}
            if record_trace:
                record.update(active_positions=active.detach().clone(),
                    entropy=entropy_from_probs(model_probabilities).detach().clone(),
                    masked_before=previous.eq(mask_id).detach().clone())
                states.append(tokens.detach().clone())
            records.append(record)
    return tokens, t.stack(states) if record_trace else None, records
    # END SOLUTION

# HIDE
if MAIN:
    diffusion_checks.test_diffusion_sampler_context_and_block_semantics(sample_text_diffusion)

if MAIN:
    diffusion_checks.test_sampler_temperature_schedule_and_seed(sample_text_diffusion)

if MAIN:
    diffusion_checks.test_remasking_never_uses_unsupervised_visible_token_logits(sample_text_diffusion)

if MAIN:
    diffusion_checks.test_confidence_and_entropy_survive_greedy_sampling(sample_text_diffusion)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Visible slots must never be hidden again. If you sort the slots by how much you trust them, which value puts a visible slot safely at the end?
</details>

<details>
<summary>Help - the confidence test fails, although my order looks right</summary>

At temperature 0 the drawing probabilities are 0 and 1. Do you use them for the order as well?
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## How many calls does a story need?

Your sampler works with the story model as it is. With 24 steps and the confidence rule it does what your loop from Part 1 did. With one step it fills in all 24 blanks at the same time, and no blank knows what the others will say.

**Make a prediction first:** what goes wrong with the text if all the blanks are filled in at once? And is that a problem for `add 17 + 24 =`, too?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def write_stories(windows, steps, sampler):
    # The first eight words of each window are given. Returns the finished windows.
    eligible = t.ones_like(windows, dtype=t.bool)
    eligible[:, :8] = False
    generator = t.Generator().manual_seed(0)
    words, _, records = sample_text_diffusion(lambda words, noise: model(words), windows, eligible, story.MASK, steps=steps,
        sampler=sampler, temperatures=(0.0, 0.0), generator=generator, record_trace=False)
    assert len(records) == steps
    return words


def same_word_twice(words):
    # Of the 24 written slots, the share that repeats the word just before it.
    return (words[:, 8:] == words[:, 7:-1]).float().mean().item()


for steps in (1, 2, 4, 24):
    print(f"{steps:>2} calls:", stories.text(write_stories(opening, steps, "confidence")[0]), "\n")

call_counts = (1, 2, 4, 8, 12, 24)
fig, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
for sampler, style, color in (("confidence", "o-", "#2a6f97"), ("uniform", "x--", "#dd8452")):
    repeats = [same_word_twice(write_stories(windows, steps, sampler)) for steps in call_counts]
    ax.plot(call_counts, repeats, style, color=color, label=sampler)
    print(f"{sampler:<11}", "  ".join(f"{steps} calls: {share:.1%}" for steps, share in zip(call_counts, repeats)))
print(f"real stories {same_word_twice(windows):.1%}")
ax.axhline(same_word_twice(windows), ls=":", color="black", label="real stories")
ax.set(xlabel="calls for 24 blanks", ylabel="share of words that repeat\nthe word before", title="What fewer calls cost: 200 stories")
ax.legend()
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/diffusion_calls_per_story.png" width="700">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_CALLS</pre>

</details>

What's missing when the blanks are filled in at the same time?

<details><summary>Answer</summary>

@@CALLS@@
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The model itself

The same Transformer can do both jobs. For diffusion, each slot looks in both directions. For left-to-right writing, each slot looks only at itself and at earlier slots. That's one line in the attention mask, and no weight changes shape. So we can compare the two at exactly the same size.

### Exercise - implement `TextAttention`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25-30 minutes on this exercise.
> ```

`hidden` has shape `(batch, L, width)`. Use two linear layers with biases: `self.qkv`, from `width` to `3 * width` (queries, keys and values, in this order), and `self.output`. Split each of q, k and v into `heads` parts.

- `valid` is boolean and says which keys may be looked at. Padding in the question may not.
- With `causal=True`, a query also looks only at keys at its own position or before it.
- `cache` holds the keys and values of the `P` earlier positions, or is `None`. Put them in front of the new ones. Then `valid` has shape `(batch, P + L)`, and the new queries sit at positions `P`, `P + 1`, ...

Return the output and the pair `(keys, values)`, each `(batch, heads, P + L, width / heads)`. Raise a `ValueError` for a cache without `causal=True`. (In diffusion, a word that appears on the right changes what the slots on its left compute. So old keys and values would be out of date.) Also raise one if `width` isn't divisible by `heads`, if `valid` has the wrong shape or type, or if a row has no valid key.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class TextAttention(nn.Module):
    # EXERCISE
    # def __init__(self, width: int, heads: int):
    #     super().__init__()
    #     raise NotImplementedError()

    # def forward(self, hidden, valid, *, causal: bool, cache=None):
    #     raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    def __init__(self, width: int, heads: int):
        super().__init__()
        if width % heads:
            raise ValueError('width must be divisible by heads')
        self.heads = heads
        self.qkv = nn.Linear(width, 3*width)
        self.output = nn.Linear(width, width)

    def forward(self, hidden, valid, *, causal: bool, cache=None):
        batch, length, width = hidden.shape
        q, k, v = self.qkv(hidden).reshape(batch,length,3,self.heads,width//self.heads).permute(2,0,3,1,4)
        past = 0 if cache is None else cache[0].shape[-2]
        if cache is not None:
            if not causal:
                raise ValueError('a bidirectional pass cannot append to a stale KV cache')
            k = t.cat((cache[0],k),dim=-2)
            v = t.cat((cache[1],v),dim=-2)
        if valid.dtype != t.bool or valid.shape != (batch,past+length) or not valid.any(-1).all():
            raise ValueError('valid must describe every existing and current key')
        mask = valid[:,None,None,:]
        if causal:
            query_position = past+t.arange(length,device=hidden.device)
            key_position = t.arange(past+length,device=hidden.device)
            mask = mask & (key_position[None,:] <= query_position[:,None])[None,None]
        attended = F.scaled_dot_product_attention(q,k,v,attn_mask=mask,dropout_p=0.)
        out = attended.transpose(1,2).reshape(batch,length,width)
        return self.output(out), (k,v)
    # END SOLUTION

# HIDE
if MAIN:
    model_checks.test_attention_value_and_gradient(TextAttention)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`F.scaled_dot_product_attention` takes a boolean mask in which True means "may look". Which shape does it need, so that it fits all heads and all queries? And at which position is the first new query, if the cache holds `P` keys?
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Around your attention goes the usual Transformer: layer norm, attention, layer norm, MLP, each added to the stream. You built it in [1.1], so here it is.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class TextBlock(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.norm_attention = nn.LayerNorm(width)
        self.attention = TextAttention(width,heads)
        self.norm_mlp = nn.LayerNorm(width)
        self.up = nn.Linear(width,4*width)
        self.down = nn.Linear(4*width,width)

    def forward(self, hidden, valid, *, causal: bool, cache=None):
        attention, new_cache = self.attention(self.norm_attention(hidden),valid,causal=causal,cache=cache)
        hidden = hidden+attention
        hidden = hidden+self.down(F.gelu(self.up(self.norm_mlp(hidden))))
        return hidden,new_cache

class TextTransformer(nn.Module):
    def __init__(self, vocabulary: int, *, width: int = 96, heads: int = 4,
                 layers: int = 3, max_length: int = 64):
        super().__init__()
        self.token_embedding = nn.Embedding(vocabulary,width)
        self.position_embedding = nn.Embedding(max_length,width)
        self.blocks = nn.ModuleList([TextBlock(width,heads) for _ in range(layers)])
        self.final_norm = nn.LayerNorm(width)
        self.unembed = nn.Linear(width,vocabulary)

    def forward(self, tokens, valid, *, causal: bool, cache=None):
        if cache is not None and (not causal or len(cache) != len(self.blocks)):
            raise ValueError('only a complete causal cache can be extended')
        past = 0 if cache is None else cache[0][0].shape[-2]
        if past+tokens.shape[1] > self.position_embedding.num_embeddings:
            raise ValueError('context exceeds the declared positional budget')
        positions = t.arange(past,past+tokens.shape[1],device=tokens.device)
        hidden = self.token_embedding(tokens)+self.position_embedding(positions)
        new_cache = []
        for i,block in enumerate(self.blocks):
            hidden,entry = block(hidden,valid,causal=causal,cache=None if cache is None else cache[i])
            new_cache.append(entry)
        return self.unembed(self.final_norm(hidden)), new_cache if causal else None

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The names of the layers match those of the story model from Part 1. So its weights fit into *your* Transformer. If your attention is right, it writes the same story. If there's a causal mask where there shouldn't be one, it won't.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

yours = TextTransformer(len(stories.vocabulary), width=128, heads=4, layers=4, max_length=story.SLOTS)
yours.load_state_dict({key: value.float() for key, value in stories.weights["seed 0"].items()})
yours.eval()

def through_your_transformer(words, causal=False):
    return yours(words, t.ones_like(words, dtype=t.bool), causal=causal)[0]

with t.no_grad():
    difference = (through_your_transformer(windows) - model(windows)).abs().max().item()
print(f"largest difference between the scores of the two models: {difference:.5f}\n")
print("your Transformer:        ", stories.text(fill_blanks(through_your_transformer, opening)[0][0]))
print("\nthe same, but left to right:", stories.text(fill_blanks(lambda words: through_your_transformer(words, causal=True), opening)[0][0]))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_YOURS</pre>

</details>

The second text comes from the same weights with a causal mask. They were trained to look both ways, so it's no surprise that they fail. For left-to-right writing we have to train a model of its own.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The loss

### Exercise - derive and implement `finite_diffusion_loss`

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 25-35 minutes on this exercise.
> ```

How bad is a model at undoing the noise? As in a VAE ([0.5.1]), we bound $-\log p(x)$ by a sum over the steps, and each step costs one KL divergence: true reverse step against the model's. ([0.7] Part 1️⃣ builds KL from scratch.)

Do the derivation on paper first. Take one token $x_0$ that is hidden at level $k$, and go to level $k-1$.

1. The true reverse step knows $x_0$. It reveals it with probability $1 - p_{k-1}/p_k$. What is that, with $p_k = k/T$?
2. The model's reverse step stays hidden with the same probability, but it reveals word $w$ with probability $f_\theta(w)$. Write down the KL divergence. What's left of it?
3. What does a visible token cost?
4. We don't add up all $T$ steps. We draw one level $k$ at random. What do we have to multiply by, so that the average is right?

<details>
<summary>Answer</summary>

1. $1 - \frac{k-1}{k} = \frac1k$.
2. Both stay hidden with probability $\frac{k-1}{k}$, so that term is $\log 1 = 0$. What's left is $\frac1k \log \frac{1/k}{f_\theta(x_0)/k} = \frac1k\,[-\log f_\theta(x_0)]$. That's plain cross-entropy, divided by $k$.
3. Nothing. Both copy it.
4. By $T$. So a hidden token weighs $T/k$. If only a few tokens are hidden, each of them counts more.

For a batch, with $E_b$ the eligible slots of row $b$:

$$\hat{\mathcal L}=\frac1B\sum_b\frac{1}{|E_b|}\sum_{i\in E_b}
\mathbf 1[x_{k,i}=\mathrm{MASK}]\;\frac{T}{k_b}\;
[-\log f_\theta(x_k)_{i,x_{0,i}}]$$
</details>

Now write it. `logits` has shape `(batch, length, vocab)`, `clean`, `corrupted` and `eligible` have shape `(batch, length)`, and `steps` holds one $k$ per row, from 1 to `total_steps`. MASK isn't a word, so it gets no probability. Divide by the number of **eligible** slots, not by the number of hidden ones. A row in which nothing is hidden contributes 0, and its gradient is 0, too. Raise a `ValueError` if something outside the eligible slots has changed, or if a level lies outside 1 to `total_steps`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def finite_diffusion_loss(logits: t.Tensor, clean: t.Tensor, corrupted: t.Tensor,
                          eligible: t.Tensor, steps: t.Tensor, total_steps: int,
                          mask_id: int):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    """Cross-entropy on the hidden slots, weighted by T/k and averaged over all eligible slots."""
    if logits.shape[:-1] != clean.shape or corrupted.shape != clean.shape or eligible.shape != clean.shape:
        raise ValueError("token, logit and eligibility shapes disagree")
    if eligible.dtype != t.bool or not eligible.any(dim=-1).all():
        raise ValueError("each example needs a nonempty boolean target region")
    if total_steps < 1 or steps.shape != (clean.shape[0],) or steps.dtype != t.long:
        raise ValueError("steps must be an integer per-example vector")
    if not ((steps >= 1) & (steps <= total_steps)).all():
        raise ValueError("sample k uniformly from 1..T")
    if clean[eligible].eq(mask_id).any() or not t.equal(clean[~eligible], corrupted[~eligible]):
        raise ValueError("clean targets exclude MASK and conditioning must be unchanged")
    if ((corrupted != clean) & (corrupted != mask_id)).any():
        raise ValueError("this objective assumes absorbing MASK corruption")
    clean_logits = logits.clone()
    clean_logits[..., mask_id] = -t.inf
    # Non-target context may itself use MASK as a literal conditioning symbol.
    safe_targets = clean.masked_fill(~eligible, 0)
    safe_targets = safe_targets.masked_fill(~eligible & safe_targets.eq(mask_id), (mask_id + 1) % logits.shape[-1])
    nll = -clean_logits.log_softmax(-1).gather(-1, safe_targets[..., None]).squeeze(-1)
    masked = eligible & corrupted.eq(mask_id)
    weighted = t.where(masked, nll, 0.) * (total_steps / steps.to(logits.dtype))[:, None]
    return (weighted.sum(-1) / eligible.sum(-1)).mean()
    # END SOLUTION

# HIDE
if MAIN:
    diffusion_checks.test_finite_loss_exact_bound_and_gradient(finite_diffusion_loss)

if MAIN:
    diffusion_checks.test_finite_loss_zero_masks_and_denominator(finite_diffusion_loss)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

If you divide by the number of hidden slots instead, what does a row with one hidden slot weigh, compared with a row with twenty?
</details>

The test goes through every way of hiding two tokens at three noise levels, adds up the exact KL terms, and compares value and gradient with yours. This is also the loss that the story model of Part 1 was trained with, at $T = 32$.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

@@SUMMARY3@@
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Diffusion against left-to-right
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Four short tasks

Now we train both kinds of model from scratch, at the same size: 203,264 parameters each. The diffusion model uses your loss and your sampler. The left-to-right model (we'll call it AR, for autoregressive) predicts the next token and writes with a key-value cache.

Both get a question of up to 40 tokens and then 24 slots for the answer. They have to say themselves where the answer ends, with `[EOS]`, and fill the rest with `[PAD]`:

- **addition:** `add 17 + 24 =`
- **brackets:** `balance ()()(((` has to be closed properly
- **questions:** *Fay has blue. Dara has black. Ben has white. What color does Fay have?*
- **stories:** 30 tokens of a story, to be continued

The tokens are pieces of words this time, 768 of them, learned from the training texts. We make the first three tasks ourselves, and the stories come from TinyStories. No question appears in two splits, and neither does the same sum with the numbers swapped.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import gzip

if MAIN:
    from part8_diffusion_language_models import text_plotting

def read_split(directory, split):
    return json.loads((directory / f"{split}.json").read_text())

if MAIN:
    if RUN_TEXT_STUDY:
        data_directory = Path(os.environ.get("ARENA_DIFFUSION_DATA_DIRECTORY", str(output_dir / "data")))
        if not (data_directory / "provenance.json").exists():
            text_data.build_text_data(data_directory)
        tokenizer = Tokenizer.from_file(str(data_directory / "tokenizer.json"))
        train_rows = read_split(data_directory, "train")
        development_rows = read_split(data_directory, "development")
        # The final questions stay on disk until the checkpoints are chosen.
        training = prepare_text_tensors(train_rows, device=device)
        development = prepare_text_tensors(development_rows, device=device)
        print("training questions per task:", {task: sum(r["task"] == task for r in train_rows) for task in ("parentheses", "arithmetic", "qa", "story")})
        for task in ("parentheses", "arithmetic", "qa", "story"):
            row = next(r for r in train_rows if r["task"] == task)
            pieces = [tokenizer.id_to_token(i).replace("Ġ", "·") for i in row["target_ids"]]
            end = pieces.index("[PAD]") + 1 if "[PAD]" in pieces else 24
            print(f"\n{task}\n  question: {row['prompt']}\n  answer:   {' | '.join(pieces[:end])}{' ...' if end < 24 else ''}")

        diffusion_configs = [dict(name=f"{sampler}-{steps}-greedy", sampler=sampler, steps=steps,
            temperatures=[0.,0.], block_size=None)
            for sampler in ("ancestral","uniform","confidence") for steps in (1,4,8,16)]
        diffusion_configs += [dict(name="confidence-16-annealed", sampler="confidence", steps=16,
            temperatures=[1.,.2], block_size=None),
            dict(name="confidence-16-warm", sampler="confidence", steps=16, temperatures=[.8,.8], block_size=None)]
        diffusion_configs += [dict(name=f"confidence-block{width}-4", sampler="confidence", steps=4,
            temperatures=[0.,0.], block_size=width) for width in (4,8)]
        ar_configs = [dict(name="ar-greedy", temperatures=[0.,0.]),dict(name="ar-warm", temperatures=[.8,.8])]
        study = {"seeds":[0,1,2],"updates":12000,"development_every":1000,
            "batch_size":32,"width":64,"layers":2,"heads":4,"vocabulary":768,"max_length":64,
            "learning_rate":.002,"weight_decay":.01,"gradient_clip":1.,"training_diffusion_steps":16,
            "checkpoint_rule":"earliest minimum of each kind's own fixed development objective",
            "sensitivity_checkpoint":"final update, regardless of development or final quality",
            "primary_diffusion":"ancestral-16-greedy","primary_ar":"ar-greedy",
            "diffusion_configs":diffusion_configs,"ar_configs":ar_configs,
            "modes":["diffusion","diffusion-shuffled","autoregressive","autoregressive-shuffled"],
            "untrained_baselines":["diffusion","autoregressive"],
            "final_examples_per_task":128,"trace_selection":"first two final IDs in source order per task",
            "generation_seed":1000,"timing_seed":990}

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_DATA</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `permute_targets_within_task`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

A model could score well without reading the question, just by knowing which answers are common. So every model gets a control that can learn everything about the answers and nothing about their link to the questions.

Shuffle the answers among the questions **of the same task**. The questions stay where they are, and each answer moves as a whole: all its eligible slots together.

`sequence` and `eligible` have shape `(rows, length)`, and `task_ids` has shape `(rows,)`. All rows have the same eligible slots. Go through the task numbers in increasing order and draw one `torch.randperm` per task from `generator`. Return `(shuffled_sequence, permutation)`, where `permutation[i]` is the row that the answer of row `i` came from. By chance, a few answers land on their own question. Leave them there.

Why within a task, and not across all rows? What could the model tell from the question if you mixed all four tasks?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def permute_targets_within_task(sequence, eligible, task_ids, *, generator):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    """Shuffle whole answers among the questions of the same task."""
    if not t.equal(eligible,eligible[:1].expand_as(eligible)):
        raise ValueError('matched controls require identical fixed target slots')
    permutation = t.arange(len(sequence),device=sequence.device)
    for task in task_ids.unique(sorted=True):
        indices = task_ids.eq(task).nonzero().flatten()
        permutation[indices] = indices[t.randperm(len(indices),device=sequence.device,generator=generator)]
    result = t.where(eligible,sequence[permutation],sequence)
    return result,permutation
    # END SOLUTION


# HIDE
if MAIN:
    training_checks.test_shuffle_preserves_context_and_task_marginals(permute_targets_within_task)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`randperm(n)` gives numbers from 0 to `n - 1`. How do you turn them into row numbers of one task?
</details>

<details>
<summary>Answer to the question</summary>

With all tasks mixed, a sum could get a color as its answer. The model would lose the kind of answer as well, and you'd compare with something far too weak. Within a task, the control still learns that sums end in digits, and which sums are common.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Training

We train four models per seed, for three seeds: diffusion and AR, each with its shuffled control. The four models of one seed start from the same weights and see the same questions in the same order. Each trains for 12,000 updates, and we save it every 1,000.

Which of the 12 checkpoints do we keep? The one with the lowest loss on a separate **development** set, with the noise held fixed. If we took the one that does best on the final questions, our score would partly measure our choice. Because this rule may treat the two kinds of model differently, we'll also look at the last checkpoint of each.

**Make a prediction first:** will the diffusion model trained on shuffled answers end with a higher development loss than the real one?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

from part8_diffusion_language_models.text_model import autoregressive_target_loss, sample_autoregressive
from part8_diffusion_language_models.text_training import fit_text_model  # AdamW, 8 questions of each task per batch

def make_text_model():
    return TextTransformer(768, width=64, heads=4, layers=2, max_length=64)

if MAIN:
    if RUN_TEXT_STUDY:
        text_fits = []
        selected_checkpoints = []
        t.cuda.reset_peak_memory_stats()
        for training_seed in study["seeds"]:
            for kind, shuffled in (("diffusion",False),("diffusion",True),("autoregressive",False),("autoregressive",True)):
                label = kind + ("-shuffled" if shuffled else "")
                fit_directory = output_dir / "weights" / f"seed{training_seed}-{label}"
                fit_directory.mkdir(parents=True, exist_ok=False)
                print(f"seed {training_seed}: training {label}", flush=True)
                def save_checkpoint(step, current_model, history):
                    t.save(current_model.state_dict(), fit_directory / f"checkpoint-{step}.pt")
                trained_model, fit = fit_text_model(make_text_model, training, development,
                    kind=kind, shuffled=shuffled, seed=training_seed, mask_id=MASK_ID,
                    total_steps=16, diffusion_loss=finite_diffusion_loss, permute=permute_targets_within_task,
                    updates=study["updates"], batch_size=32, learning_rate=.002,
                    weight_decay=.01, development_every=1000, checkpoint_callback=save_checkpoint)
                selected_path = fit_directory / "selected.pt"
                t.save(trained_model.state_dict(), selected_path)
                (fit_directory / "fit.json").write_text(json.dumps(fit,indent=2)+"\n")
                text_fits.append(fit)
                selected_checkpoints.append({"seed":training_seed,"label":label,"selected_step":fit["selected_step"]})
                del trained_model
            same_seed = [f for f in text_fits if f["seed"]==training_seed]
            # A matched comparison: the four conditions of one seed start from the same weights and minibatches.
            assert len({f["initial_parameters_sha256"] for f in same_seed}) == 1
            assert len({f["batch_indices_sha256"] for f in same_seed}) == 1
        text_plotting.plot_training(text_fits, assets_dir)
        selection_summary = pd.DataFrame([
            {"model": label,
             "checkpoint kept (seeds 0, 1, 2)": [f["selected_step"] for f in text_fits if f["kind"] + ("-shuffled" if f["shuffled"] else "") == label],
             "development loss at the end (mean)": statistics.mean(
                 f["history"][-1]["development_objective"] for f in text_fits
                 if f["kind"] + ("-shuffled" if f["shuffled"] else "") == label)}
            for label in study["modes"]])
        print(selection_summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/diffusion_text_training.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_FITS</pre>

</details>

The two losses are on different scales, so compare only within a panel. Which checkpoints do the crosses mark? And would a lower loss tell you which diffusion model is better at sums?

<details><summary>Answer</summary>

@@FITS@@
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Who can add, and who can close brackets?

All twelve models now answer the same 128 final questions of each task, with greedy choices. Diffusion uses 16 ancestral steps. For a sum or a color we ask for exactly the right answer, followed by `[EOS]`. For brackets, any correct completion counts.

One baseline needs no model at all: for a color question, name one of the three colors in the question at random. That's right in one of three cases.

**Make a prediction first:** which model is better at sums, and which at brackets? And will either of them beat the random color?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

from part8_diffusion_language_models import text_evaluation
from part8_diffusion_language_models.text_evaluation import measure_generation_latency, model_inputs_from_context


def generate_text_examples(model, rows, tokenizer, **options):
    # The questions go in without their answers. Your sampler writes, and every answer is scored, malformed ones too.
    return text_evaluation.generate_text_examples(model, rows, tokenizer, diffusion_sampler=sample_text_diffusion, **options)


def load_own_text_weights(seed, label, checkpoint):
    kind = label.removesuffix("-shuffled")
    with t.random.fork_rng(devices=[device.index or 0] if device.type=="cuda" else []):
        t.manual_seed(seed)
        model = make_text_model().to(device)
    if checkpoint != "untrained":
        directory = output_dir / "weights" / f"seed{seed}-{label}"
        name = "selected.pt" if checkpoint=="selected" else "checkpoint-12000.pt"
        model.load_state_dict(t.load(directory/name, weights_only=True, map_location=device))
    return model.eval()

if MAIN:
    if RUN_TEXT_STUDY:
        # Only now, with every checkpoint chosen, do we read the final questions.
        final_rows = read_split(data_directory, "final")
        assert not ({r["id"] for r in final_rows} & {r["id"] for r in train_rows+development_rows}), "Final IDs must be disjoint."
        trace_ids = [row["id"] for task in ("parentheses","arithmetic","qa","story")
            for row in [r for r in final_rows if r["task"]==task][:2]]
        text_results = []
        generation_directory = output_dir / "generations"
        generation_directory.mkdir(exist_ok=False)
        for seed in study["seeds"]:
            for label in study["modes"]:
                kind = label.removesuffix("-shuffled")
                for checkpoint in ("selected","endpoint"):
                    model = load_own_text_weights(seed,label,checkpoint)
                    configs = diffusion_configs if kind=="diffusion" else ar_configs
                    if checkpoint=="endpoint":
                        configs = [c for c in configs if c["name"] in {"ancestral-16-greedy","ar-greedy"}]
                    for config in configs:
                        result = generate_text_examples(model,final_rows,tokenizer,kind=kind,seed=1000,
                            sampler=config.get("sampler","ancestral"),steps=config.get("steps",16),
                            temperatures=tuple(config["temperatures"]),block_size=config.get("block_size"),
                            batch_size=32,trace_ids=trace_ids)
                        record = {"seed":seed,"label":label,"kind":kind,"shuffled":label.endswith("-shuffled"),
                            "checkpoint":checkpoint,"config":config,"result":result}
                        text_results.append(record)
                        (generation_directory / f"{seed}-{label}-{checkpoint}-{config['name']}.json").write_text(json.dumps(record)+"\n")
                    del model
            for kind in study["untrained_baselines"]:
                model = load_own_text_weights(seed,kind,"untrained")
                config = next(c for c in (diffusion_configs if kind=="diffusion" else ar_configs)
                              if c["name"] in {"ancestral-16-greedy","ar-greedy"})
                result = generate_text_examples(model,final_rows,tokenizer,kind=kind,seed=1000,
                    sampler=config.get("sampler","ancestral"),steps=config.get("steps",16),temperatures=(0.,0.),trace_ids=trace_ids)
                record = {"seed":seed,"label":kind,"kind":kind,"shuffled":False,"checkpoint":"untrained","config":config,"result":result}
                text_results.append(record)
                (generation_directory / f"{seed}-{kind}-untrained-{config['name']}.json").write_text(json.dumps(record)+"\n")
                del model
        text_plotting.plot_task_quality(text_results,assets_dir)
        text_plotting.plot_budget_quality(text_results,assets_dir)
        text_plotting.plot_temperature_blocks(text_results,assets_dir)
        text_plotting.plot_generation_gallery(final_rows,text_results,assets_dir,task="arithmetic",count=3,
            name="diffusion_text_arithmetic_gallery.png")

if MAIN:
    if RUN_TEXT_STUDY:
        # The headline numbers, computed from your own generations: selected checkpoints, greedy decoding.
        headline_rows = text_plotting.baseline_rows(text_results)
        headline = {
            task: {
                label: [text_plotting.metric(r["result"], task) for r in headline_rows if r["label"] == label]
                for label in ("diffusion", "diffusion-shuffled", "autoregressive", "autoregressive-shuffled")
            }
            for task in text_plotting.TASKS
        }
        print(f"{'task':<12}" + "".join(f"{label:>26}" for label in headline["arithmetic"]))
        for task, by_label in headline.items():
            cells = [f"{statistics.mean(v):.1%} " + "(" + ", ".join(f"{x:.0%}" for x in v) + ")" for v in by_label.values()]
            print(f"{task:<12}" + "".join(f"{c:>26}" for c in cells))

        first_color = statistics.fmean(next(iter(row["facts"].values())) == row["answer"] for row in final_rows if row["task"] == "qa")
        print(f"\nqa without a model: one of the three colors at random {1/3:.1%}, always the first color {first_color:.1%}")

        # Diffusion minus AR on the same questions: average over the three seeds first, then resample the 128 questions.
        def right(label, task):
            field = "grammar_valid" if task == "parentheses" else "exact_answer"
            runs = [{row["id"]: float(row[field]) for row in r["result"]["rows"] if row["task"] == task} for r in headline_rows if r["label"] == label]
            return np.array([[run[row["id"]] for row in final_rows if row["task"] == task] for run in runs]).mean(0)

        print("\ndiffusion minus AR, in percentage points, with a 95% interval over questions")
        draw = np.random.default_rng(0).integers(0, 128, (10_000, 128))
        for task in text_plotting.TASKS:
            gap = 100 * (right("diffusion", task) - right("autoregressive", task))
            low, high = np.percentile(gap[draw].mean(1), [2.5, 97.5])
            print(f"{task:<12}{gap.mean():+6.1f}   [{low:+.1f}, {high:+.1f}]")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/diffusion_text_task_controls.png" width="1000">

<img src="media/diffusion_text_budget_quality.png" width="1000">

<img src="media/diffusion_text_temperature_blocks.png" width="1000">

<img src="media/diffusion_text_arithmetic_gallery.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

Each cell has the mean, then seeds 0, 1 and 2.

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_HEADLINE</pre>

</details>

Compare each model with its control, and the color questions with the random color. What can the two models do, and what can't they do?

<details><summary>Answer</summary>

@@HEADLINE@@
</details>

### Does the free order explain it?

At the beginning we asked if the freedom to write the last digit first helps with a sum. Look at the second figure, at addition with **one** call. All slots are filled at the same moment there, so there's no order at all.

<details><summary>What does that tell you?</summary>

@@ORDER_SUMS@@
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Watch one question

Two diffusion models from seed 0 answer the first color question: the real one and its shuffled control. Row 0 is the start, with everything hidden. Grey is hidden, and blue means "same as at the end", right or wrong. The curve on the left shows the entropy of the slots that are still hidden.

**Make a prediction first:** a revealed token can't be changed here. By which row will each model have fixed the first letter of its answer?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_TEXT_STUDY:
        fixed_qa_id = next(r["id"] for r in final_rows if r["task"]=="qa")
        def primary_trace(label, example_id):
            run = next(r for r in text_results if r["seed"]==0 and r["label"]==label
                and r["checkpoint"]=="selected" and r["config"]["name"]=="ancestral-16-greedy")
            return next(r for r in run["result"]["traces"] if r["id"]==example_id)
        qa_trace = primary_trace("diffusion",fixed_qa_id)
        qa_control_trace = primary_trace("diffusion-shuffled",fixed_qa_id)
        print("Input:",qa_trace["prompt"])
        print("Reference:",next(r["answer"] for r in final_rows if r["id"]==fixed_qa_id))
        text_plotting.plot_trajectory_pair(qa_trace,qa_control_trace,tokenizer,assets_dir)
        text_plotting.plot_commitment(qa_trace,qa_control_trace,assets_dir)
        text_plotting.plot_generation_gallery(final_rows,text_results,assets_dir)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/diffusion_text_trajectory.png" width="1000">

<img src="media/diffusion_text_entropy_commitment.png" width="1000">

<img src="media/diffusion_text_story_gallery.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_TRACE</pre>

</details>

Is an answer with low entropy at the end more likely to be right?

<details><summary>Answer</summary>

@@TRACE@@
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What does it cost?

We time both kinds of model on the same batch of 32 questions, eight of each task. A diffusion call reads all 64 positions. An AR call reads the question once, and then one new token at a time. It stops when every row has ended, and the stories use all 24 slots.

Each time is the median of five runs, after two warm-up runs. We wait for the GPU to finish before we read the clock.

**Make a prediction first:** look only at the models trained on real answers. Will the slowest 16-call diffusion run be faster than the fastest AR run with its 24 calls? In the figure, the crosses are the shuffled controls. Leave them out.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_TEXT_STUDY:
        timing_rows = [row for task in ("parentheses","arithmetic","qa","story")
            for row in [r for r in final_rows if r["task"]==task][:8]]
        timing_context,timing_conditioning,timing_valid,timing_eligible = model_inputs_from_context(timing_rows,device)
        text_timings = []
        for seed in study["seeds"]:
            for label in study["modes"]:
                kind = label.removesuffix("-shuffled")
                model = load_own_text_weights(seed,label,"selected")
                configs = [c for c in (diffusion_configs if kind=="diffusion" else ar_configs)
                    if c["temperatures"]==[0.,0.] and c.get("block_size") is None]
                for config in configs:
                    def generate_for_timing():
                        generator = t.Generator(device=device).manual_seed(990)
                        if kind=="autoregressive":
                            tokens,lengths,records = sample_autoregressive(model,timing_context,timing_valid[:,:CONTEXT_SLOTS],
                                output_length=TARGET_SLOTS,mask_id=MASK_ID,eos_id=EOS_ID,pad_id=PAD_ID,
                                temperature=0.,use_cache=True,generator=generator,record_trace=False)
                        else:
                            def model_fn(tokens,p):return model(tokens,timing_valid,causal=False)[0]
                            full,states,records = sample_text_diffusion(model_fn,timing_conditioning,timing_eligible,MASK_ID,
                                steps=config["steps"],sampler=config["sampler"],temperatures=(0.,0.),
                                generator=generator,record_trace=False)
                            tokens = full[:,CONTEXT_SLOTS:]
                        return tokens,records
                    measurement = measure_generation_latency(generate_for_timing,device=device,warmups=2,repeats=5)
                    text_timings.append({"seed":seed,"label":label,"config":config["name"],"measurement":measurement})
                del model
        ar_ms = [1000 * r["measurement"]["median_seconds"] for r in text_timings
                 if r["label"] == "autoregressive"]
        diffusion_ms = [1000 * r["measurement"]["median_seconds"] for r in text_timings
                        if r["label"] == "diffusion" and r["measurement"]["forward_calls"] == 16]
        assert len(ar_ms) == 3 and len(diffusion_ms) == 9
        print(f"Matched models, batch of 32. Fastest cached AR median: {min(ar_ms):.2f} ms.")
        print(f"Slowest 16-call diffusion median: {max(diffusion_ms):.2f} ms.")
        print("Did every 16-call median beat every cached AR median?", max(diffusion_ms) < min(ar_ms))
        text_plotting.plot_cost_quality(text_results,text_timings,assets_dir)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/diffusion_text_cost_quality.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Compare the points at 16 and 24 calls. Why do the clusters look different on the time axis?

<details><summary>Answer</summary>

Read the two printed times from your run. The answer can flip. In one run, the three cached AR medians
were about 18–19 ms, and one 16-call ancestral diffusion point took about 21 ms. In a repeat, the 16-call
points clustered around 8–9 ms and the AR points around 15–16 ms. These are approximate readings from
the two plots. The number of calls stayed the same.

Each diffusion call reads all 64 positions. Cached AR used 24 calls on this batch, but after prefill each
call reads just one new token per sequence. Shorten every answer and even the AR call count could fall.
Before predicting what happens on a new GPU or batch, which measurement would you repeat?

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself: change one fact

Change `play_color` and run the cell again. Only Ada's color changes in the question. A model that reads the question has to get **both** versions right. A changed answer alone proves nothing.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_TEXT_STUDY:
        play_color = "blue"  # choose a different color from Ada's original red
        play_facts = {"Ada":"red","Ben":"green","Cleo":"gold"}
        play_examples = []
        for index,color in enumerate(("red",play_color)):
            facts = {**play_facts,"Ada":color}
            question = " ".join(f"{person} has {value}." for person,value in facts.items()) + " What color does Ada have?"
            play_examples.append({"id":f"play-qa-{index}","split":"play","task":"qa", "prompt":question,
                "answer":color,"facts":facts,"query":"Ada"})
        encoded_play = text_data.encode_examples({"play":play_examples},{"play":[]},tokenizer)["play"]
        play_results = []
        for label in ("diffusion","diffusion-shuffled","autoregressive"):
            kind = label.removesuffix("-shuffled")
            model = load_own_text_weights(0,label,"selected")
            result = generate_text_examples(model,encoded_play,tokenizer,kind=kind,sampler="ancestral",steps=16,
                temperatures=(0.,0.),trace_ids=[r["id"] for r in encoded_play])
            play_results.append({"play":"fact edit","label":label,"result":result})
            del model
        for r in play_results:
            print(f"{r['label']:<20}", "  ".join(f"Ada has {encoded_play[i]['answer']}: {outcome['text']!r}" for i, outcome in enumerate(r["result"]["rows"])))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_PLAY_FACT</pre>

</details>

## Try it yourself: other ways to reveal

Choose the steps, the temperatures and the block width. With blocks, the number of calls is `steps × ceil(24 / block_width)`. The first block holds the digits. What are all the later calls for?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_TEXT_STUDY:
        play_steps = 4
        play_sampler = "confidence"  # also ancestral / uniform
        play_temperatures = (1.,.2)
        play_block_size = 8  # None means all 24 target slots together
        play_input = [next(r for r in development_rows if r["task"]=="arithmetic")]
        schedule_results = []
        for label in ("diffusion","diffusion-shuffled"):
            model = load_own_text_weights(0,label,"selected")
            result = generate_text_examples(model,play_input,tokenizer,kind="diffusion",seed=17,sampler=play_sampler,
                steps=play_steps,temperatures=play_temperatures,block_size=play_block_size,trace_ids=[play_input[0]["id"]])
            schedule_results.append(result)
            play_results.append({"play":"schedule edit","label":label,"result":result})
            print(label, "input",play_input[0]["prompt"],"output",result["rows"][0]["text"],
                "correct",result["rows"][0]["exact_answer"],"calls",result["total_batch_forward_calls"])
            del model
        text_plotting.plot_trajectory_pair(schedule_results[0]["traces"][0],schedule_results[1]["traces"][0],
            tokenizer,assets_dir,name="diffusion_text_schedule_play.png")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/diffusion_text_schedule_play.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_PLAY_SCHEDULE</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

@@SUMMARY4@@

### What supports what

| We say | because we measured |
| --- | --- |
@@CLAIMS@@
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
You've built a diffusion sampler, tested which hidden-state edits survive, and trained diffusion and
autoregressive models against shuffled controls. Use those results to predict five new comparisons. Some reuse a run you already know as a control.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding:
if you understand a system, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a
failure. It's the most useful thing that can happen in this lesson, because it shows you which part of your picture is
off.

**How it works.**

1. Each question shows its change as a diff against a call you ran in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result
   from this lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model would have said.

**Difficulty** says how far a question takes you from what you ran:

- **Easy** means something you built, used on a case it was designed for.
- **Medium** means one knob turned beyond the range you ran.
- **Hard** means a regime you never saw, or a number rather than a direction.

**Scoring.** Q1 takes one word. For Q2 through Q5, give the letter of the interval you expect. Each question
earns full points for a correct answer and zero otherwise. The 16 points are for you. Nothing is saved or sent.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

Questions 3 and 4 use the Part 3 models, so they need the GPU run; on a CPU, answer them anyway and skip their reveals.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. One prefix through the copy model &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** With confidence remasking, our copy model reconstructed all 20 held-out sequences. Check your own exact match before predicting.

**This question changes.** You give it the prefix `(0, 9)`.

```diff
- conditional_diffusion_sample(main_model, heldout_tokens, schedule)
+ conditional_diffusion_sample(main_model, t.tensor([[0, 9, 0, 0, 9, 9]], device=device), schedule)
```

Is the output exactly `[0, 9, 0, 0, 9, 9]`? Answer `yes` or `no`.

## Q2. Fewer reverse steps &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** The copy model was trained and sampled with 6 reverse steps.

**This question changes.** You sample the same trained model with only 3 reverse steps (a 3-step schedule with the
same end points), on the 20 held-out prefixes.

```diff
- schedule = linear_mask_schedule(6, mask_token_id=10, min_mask_prob=0.25, max_mask_prob=1.0)
+ schedule_3 = linear_mask_schedule(3, mask_token_id=10, min_mask_prob=0.25, max_mask_prob=1.0)
```

The exact-match rate is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.5 | 0.5 to 0.8 | 0.8 to 0.95 | 0.95 to 1 (not all) | all 20 (1.00) |

## Q3. Block width at 8 steps per block &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** Your temperature and block panel used confidence decoding with 4 steps per block, at block widths 4 and 8.

**This question changes.** You give every block 8 steps instead, and compare widths 4 (A), 8 (B) and 24, the whole
answer window at once (C). The number is diffusion's exact addition accuracy on the 128 final questions, averaged over
seeds 0, 1 and 2 (selected checkpoints, greedy). C is the whole-window `confidence-8-greedy` run you met in
Part 3. A and B let us ask whether making each block smaller helps at this step count.

```diff
- generate_text_examples(model, final_rows, tokenizer, kind="diffusion", sampler="confidence", steps=4, block_size=width, ...)
+ generate_text_examples(model, arithmetic_rows, tokenizer, kind="diffusion", sampler="confidence", steps=8, block_size=width, ...)
#   A: width 4   B: width 8   C: width 24 (block_size=None)
```

**How far apart are the best and worst widths?** First average accuracy over the three seeds for each width.
Subtract the lowest mean from the highest and express the gap in percentage points. For example, 75% versus
63% gives a gap of 12 points.

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.5 | 0.5 to 3 | 3 to 10 | 10 to 20 | 20 or more |

In your reason, rank A, B and C by mean accuracy, lowest first. Use `=` for differences within three percentage
points. What would let the widest block compete with the narrowest one?

## Q4. Sums the model never saw &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** Every training sum had two operands below 50, so every answer was at most 98.

**This question changes.** You ask the diffusion models 128 new questions whose operands are both between 50 and 99, so every answer has three digits.
Go back to the selected checkpoints and the 16-step ancestral sampler from the signature table. Use greedy token
choices, a whole answer window and sampling seed 1000 for both sets of problems.

```diff
- final_rows  # "add 17 + 24 =" with operands 0 to 49
+ quiz_sums   # "add 73 + 58 =" with operands 50 to 99
```

Diffusion's exact accuracy, averaged over seeds 0, 1 and 2, is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 2% | 2% to 10% | 10% to 30% | 30% to 60% | 60% or more |

## Q5. The copier under uniform remasking &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** With confidence remasking, the hand-built copier decided position 5 at reverse step 0, the last
step, because it was the least confident position.

**This question changes.** You rerun the patching study on the copier with **uniform** remasking: the slots to remask
are chosen at random. At each step hide as many slots as confidence remasking would hide at that step.

```diff
- patching_study(copier, heldout_tokens, run_b, schedule)
+ patching_study(copier, heldout_tokens, run_b, schedule, remask="uniform", seed=0)
```

Predict the recorded GPU run with seed 0. CPU draws can differ at the same seed. Which interval contains the
mean decision step of position 5 over the 20 held-out pairs?

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.5 | 0.5 to 0.9 | 0.9 to 2 | 2 to 3 | 3 or more |

## Your answers

Fill in the cell below, every answer and one sentence of reasoning for each, before you open any Reveal. Then run it, and the cell after it gives the key and your score.

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

my_answers = {
    "Q1": "",  # "yes" or "no"
    "Q2": "",  # "a" to "e"
    "Q3": "",  # "a" to "e"
    "Q4": "",  # "a" to "e"
    "Q5": "",  # "a" to "e"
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
        "Q1": Word("yes", points=2, choices=("yes", "no")),
        "Q2": Interval("e", points=3),
        "Q3": Interval("b", points=3),
        "Q4": Interval("a", points=4),
        "Q5": Interval("c", points=4),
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
<summary>Reveal - Q1: one prefix through the copy model</summary>

| prefix | output |
| --- | --- |
| (0, 9) | `[0, 9, 0, 0, 9, 9]` |

**Answer: yes.** The model copies it exactly.

**The mental model.** Our copy model reconstructed every held-out sequence (exact match 1.00 against 0.00 for the
shuffled-label control), and `(0, 9)` is one of the 80 training prefixes. A copy rule learned well enough to
generalize to unseen prefixes has no reason to fail on a seen one.

If you chose no, you may have expected late reveals to be unreliable. The model still has the full prefix
available at the last step, when a single patch can change its answer.
</details>

<details>
<summary>Reveal - Q2: fewer reverse steps</summary>

| reverse steps | exact match on the 20 held-out prefixes |
| --- | --- |
| 6 (our run) | 1.00 |
| 3 | 1.00 |
| 1 | 1.00 |

**Answer: e.** With 3 steps every held-out sequence is still exact, and even with a single step, which predicts all
four suffix tokens at once from a fully masked suffix. A second copy model (seed 3, in the next cell) does the same.

**The mental model.** Only a last-step patch changed the trained model's final answer in our study. Each suffix
digit can be recovered from the prefix alone. The one-step run tests that possibility directly and succeeds on
all 20 examples. It leaves open how the model uses visible digits when more steps are available.

If you chose a lower interval, you may have assumed that each reveal was needed for the next one. Try tracing
which prefix digit supplies each suffix position.
</details>

<details>
<summary>Reveal - Q3: block width at 8 steps per block</summary>

| run | addition accuracy, seeds 0, 1, 2 | mean |
| --- | --- | --- |
| A: width 4 | 85.9%, 57.0%, 64.8% | 69.3% |
| B: width 8 | 85.2%, 57.8%, 65.6% | 69.5% |
| C: width 24 | 78.9%, 57.0%, 68.0% | 68.0% |

**Answer: b.** Over 384 predictions per width (128 problems at each of three seeds), B gets 267 right and C
gets 261 right. The gap is $100 \times 6/384$, about 1.56 percentage points. All three tie under the
three-point rule, `A = B = C`. The 384 predictions reuse the same problems across seeds.

**The mental model.** In the signature table, diffusion scored 68.5% on addition with 16 steps over the whole window.
Here the answer is at most 98. Even with a separate token for each digit, two digits and EOS fit inside the first
four slots. Each width gives that first block eight passes. Try longer answers before generalising this tie. Notice that the seeds differ by far more (57% to 86%) than the widths do:
the training seed matters more than the sampler here.

If you chose c or higher, check which difference you took. Seed 0 alone gives A a seven-point lead over C.
On seed 2 the order reverses. Averaging the three gaps between each seed's best and worst widths would let
you choose a different width after seeing each result.
</details>

<details>
<summary>Reveal - Q4: sums the model never saw</summary>

| run | exact accuracy, seeds 0, 1, 2 | mean |
| --- | --- | --- |
| operands 0 to 49 (final rows) | 84%, 56%, 66% | 68.5% |
| operands 50 to 99 (this question) | 0.0%, 0.0%, 0.0% | 0.0% |

Seed 0's first answers: `add 76 + 76 =` → `83`, `add 62 + 67 =` → `59`, `add 82 + 67 =` → `99`.

**Answer: a.** All 384 answers are wrong. The examples above have two digits. The accuracy table alone can't tell
you how often the model tried a third digit.

**The mental model.** Every training sum had at most two digits. Every test sum here needs three. We changed both
the operand range and the answer length. The shuffled control showed that the model uses the question. To probe
the boundary, compare 49 + 50 with 50 + 50. Try 51 + 50 as well. What else changes across these three questions?

If you chose b or higher, you credited the model with carrying. Nothing in the lesson tested that.
</details>

<details>
<summary>Reveal - Q5: the copier under uniform remasking</summary>

| model | mean decision step of position 5, seeds 0, 1, 2 |
| --- | --- |
| hand-built copier, confidence remasking (your run) | 0.00 |
| hand-built copier, uniform remasking | 1.45, 1.10, 1.00 |
| your trained model, uniform remasking (seed 0 only) | 0.00 |

**Answer: c** (seed 0: 1.45). The table uses the GPU run. A CPU generator can pick different slots at the same seed.

**The mental model.** The copier keeps whatever stays visible, so its decision step is the step from which a token
stays revealed. Under confidence remasking, position 5 was always the least confident, so it waited for the last step.
Under uniform remasking every slot has the same chance, and position 5 is no longer last in line. But uniform
remasking can also re-mask a token that is already showing, and then the copier re-derives it from the prefix. So a
token is decided only from its *last* reveal, which pulls the mean down to about 1, well below the middle of the
schedule. Your trained model stays at 0, as it did with confidence remasking.

If you chose d or e, you forgot that uniform remasking can hide a token again. If you chose a, you carried over the
confidence order, which uniform remasking ignores.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What this quiz tested

- **One pass can suffice for copying** (Q2, Q5). The trained model reconstructed every held-out sequence in one
  reverse step. Under uniform remasking, only a step-0 patch changed its final answer in our run.
- **A model that trusts its revealed tokens is decided by its schedule** (Q5): the hand-built copier's decision step for
  position 5 follows the random reveal order, not a fixed rank.
- **What diffusion learned about addition is narrow** (Q3, Q4): how the answer window is revealed matters for addition,
  and sums outside the training range are another task altogether.

## Try it yourself - reproduce one result

Train a fresh copy model with another seed and check Q2's answer for it: does it also reconstruct every held-out sequence from a single reverse step?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_COPY_WARMUP:
        t.manual_seed(3)
        seed3_model = TinyConditionalDiffusionLM().to(device)
        train_tiny_diffusion_model(seed3_model, train_tokens, schedule, seed=3)
        with t.inference_mode():
            for steps in (6, 3, 1):
                one_schedule = linear_mask_schedule(steps, mask_token_id=10, min_mask_prob=0.25 if steps > 1 else 1.0)
                sampled, *_ = conditional_diffusion_sample(seed3_model, heldout_tokens, one_schedule)
                print(f"seed 3, {steps} reverse steps: exact match {sampled.eq(heldout_tokens).all(1).float().mean().item():.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The runs behind this quiz

The next cell reruns the quiz experiments and checks the answers against the written key. With the models
already trained it took a few seconds in our two CUDA runs. On a CPU you can run the copy tasks. The text study
needs CUDA, and Q5 asks for the recorded GPU draw. Numerical-only mode skips both studies. You can still read
the saved results above.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def letter(value: float, edges: list[float]) -> str:
    """Which of five intervals a-e a value falls in, for four ascending edges."""
    return "abcde"[sum(value >= edge for edge in edges)]


EDGES_Q2 = [0.5, 0.8, 0.95, 1.0]
EDGES_Q3 = [0.5, 3.0, 10.0, 20.0]  # percentage points
EDGES_Q4 = [0.02, 0.10, 0.30, 0.60]
EDGES_Q5 = [0.5, 0.9, 2.0, 3.0]

if MAIN:
    if RUN_COPY_WARMUP:
        with t.inference_mode():
            q1_target = t.tensor([[0, 9, 0, 0, 9, 9]], device=device)
            q1_output, *_ = conditional_diffusion_sample(main_model, q1_target, schedule)
            q1 = "yes" if bool(q1_output.eq(q1_target).all()) else "no"
            schedule_3 = linear_mask_schedule(3, mask_token_id=10, min_mask_prob=0.25, max_mask_prob=1.0)
            q2_output, *_ = conditional_diffusion_sample(main_model, heldout_tokens, schedule_3)
            q2 = q2_output.eq(heldout_tokens).all(1).sum().item() / len(heldout_tokens)
            q2_one_step, *_ = conditional_diffusion_sample(
                main_model, heldout_tokens, linear_mask_schedule(1, mask_token_id=10, min_mask_prob=1.0)
            )
        q5_runs = [
            patching_study(copier, heldout_tokens, run_b, schedule, remask="uniform", seed=seed)["decision_step"][:, 3]
            .sum().item() / len(heldout_tokens)
            for seed in (0, 1, 2)
        ]
        q5 = q5_runs[0]
        q5_trained = patching_study(main_model, heldout_tokens, run_b, schedule, remask="uniform", seed=0)
        print(f"Q1: output for prefix (0, 9): {q1_output[0].tolist()} -> {q1}")
        print(f"Q2: exact match with 3 reverse steps: {q2:.2f}  (with 1 step: "
              f"{q2_one_step.eq(heldout_tokens).all(1).float().mean().item():.2f})")
        print(f"Q5: copier, uniform remasking, position 5, mean decision step, seeds 0, 1, 2: "
              f"{[round(x, 2) for x in q5_runs]}")
        print(f"    your trained model, uniform remasking, mean decision step by position: "
              f"{q5_trained['decision_step'].float().mean(0).tolist()}")
        assert q1 == quiz.questions["Q1"].key, "Q1 key has drifted"
        assert letter(q2, EDGES_Q2) == quiz.questions["Q2"].key, "Q2 key has drifted"
        if device.type == "cuda":
            assert letter(q5, EDGES_Q5) == quiz.questions["Q5"].key, "Q5 key has drifted"
        else:
            print("Q5 shows your CPU draw. The key uses the GPU draw, so Q5 was not checked.")

    if RUN_TEXT_STUDY:
        arithmetic_rows = [r for r in final_rows if r["task"] == "arithmetic"]
        quiz_pairs = random.Random(7).sample([(a, b) for a in range(50, 100) for b in range(50, 100)], 128)
        quiz_sums = text_data.encode_examples({"quiz": [
            {"id": f"quiz-sum-{i}", "split": "quiz", "task": "arithmetic", "prompt": f"add {a} + {b} =",
             "answer": str(a + b), "operands": [a, b]} for i, (a, b) in enumerate(quiz_pairs)
        ]}, {"quiz": []}, tokenizer)["quiz"]
        q3_runs = {label: [] for label in "ABC"}
        q4_runs = []
        for seed in study["seeds"]:
            model = load_own_text_weights(seed, "diffusion", "selected")
            for label, width in zip("ABC", (4, 8, None)):
                result = generate_text_examples(model, arithmetic_rows, tokenizer, kind="diffusion", seed=1000,
                    sampler="confidence", steps=8, temperatures=(0., 0.), block_size=width, batch_size=32)
                q3_runs[label].append(text_plotting.metric(result, "arithmetic"))
            result = generate_text_examples(model, quiz_sums, tokenizer, kind="diffusion", seed=1000,
                sampler="ancestral", steps=16, temperatures=(0., 0.), batch_size=32)
            q4_runs.append(text_plotting.metric(result, "arithmetic"))
            if seed == 0:
                q4_examples = [(quiz_sums[i]["prompt"], row["text"]) for i, row in enumerate(result["rows"][:5])]
            del model
        q3 = {label: statistics.mean(values) for label, values in q3_runs.items()}
        q4 = statistics.mean(q4_runs)
        for label, width in zip("ABC", ("4", "8", "24")):
            print(f"Q3 {label}: width {width:>2}, 8 steps per block, seeds 0, 1, 2: "
                  f"{[f'{x:.1%}' for x in q3_runs[label]]}  mean {q3[label]:.1%}")
        print(f"Q4: operands 50 to 99, seeds 0, 1, 2: {[f'{x:.1%}' for x in q4_runs]}  mean {q4:.1%}")
        for prompt, text in q4_examples:
            print(f"    {prompt} -> {text!r}")
        ranking = Ranking.from_values(q3, eps=0.03)
        print("Q3 ranking from these runs:", ranking.key_text)
        assert ranking.grade("A = B = C")[0] == ranking.out_of, "Q3 ordering has drifted"
        gap_pp = 100 * (max(q3.values()) - min(q3.values()))
        assert letter(gap_pp, EDGES_Q3) == quiz.questions["Q3"].key, "Q3 key has drifted"
        assert letter(q4, EDGES_Q4) == quiz.questions["Q4"].key, "Q4 key has drifted"
    if RUN_COPY_WARMUP and RUN_TEXT_STUDY:
        print("The written key matches these runs.")
    elif RUN_COPY_WARMUP:
        print("The copy checks passed. Q3 and Q4 need the text study and were not checked.")
    elif RUN_TEXT_STUDY:
        print("Q3 and Q4 match. Q1, Q2 and Q5 need the copy warm-up and were not checked.")
    else:
        print("No quiz runs selected. The written key was not checked.")

if MAIN:
    if RUN_COPY_WARMUP or RUN_TEXT_STUDY:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
        bars = {}
        if RUN_COPY_WARMUP:
            bars["Q2\n3 steps"] = q2
        if RUN_TEXT_STUDY:
            bars.update({"Q3 A\nwidth 4": q3["A"], "Q3 B\nwidth 8": q3["B"], "Q3 C\nwidth 24": q3["C"], "Q4\n3-digit sums": q4})
        axes[0].bar(list(bars), list(bars.values()), color="#2a6f97")
        axes[0].set(title="Accuracy in the quiz runs", ylabel="exact-match accuracy", ylim=(0, 1.05))
        if RUN_COPY_WARMUP:
            axes[1].bar([f"copier\nseed {s}" for s in (0, 1, 2)], q5_runs, color="#55a868", label="hand-built copier")
            axes[1].bar(["trained\nseed 0"], [q5_trained["decision_step"][:, 3].float().mean().item()], color="#c44e52",
                        label="your trained model")
            axes[1].legend(frameon=False)
        axes[1].set(title="Q5: position 5 under uniform remasking", ylabel="mean decision step (reverse step)", ylim=(0, 5))
        plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/diffusion_quiz_runs.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I read this figure?</summary>

The left panel puts every accuracy from the quiz on one axis: the copy model loses nothing with 3 steps (Q2), the
three block widths land within 1.6 points of each other (Q3), and the out-of-range sums sit at zero (Q4, an empty
bar). The right panel is Q5: the copier's decision step for position 5 under uniform remasking, for three generator
seeds, next to the trained model. In our run only the last patch worked, so its bar has height 0.
</details>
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
## A real diffusion language model

Our story samples include broken words and repeated phrases. [MDLM](https://arxiv.org/abs/2406.07524) uses a
continuous-time version of absorbing-mask diffusion at scale. Its authors released `kuleshov-group/mdlm-owt`, a 130M-parameter masked
diffusion LM trained on OpenWebText, with code at
[github.com/kuleshov-group/mdlm](https://github.com/kuleshov-group/mdlm). As in your ancestral sampler in
Part 2, a revealed token stays fixed. Here the reveal determines the emitted token by construction. Our patching
experiment in Part 1 asked a different question about interventions on a model that can revise its guesses.

An exercise for you: load the released checkpoint (it needs `trust_remote_code=True`, so read its modelling code
first), run your confidence-remask sampler on it, and record the step at which each token is revealed. Does it commit
content words before function words?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Continue a story from the same prefix

Choose a development story and a temperature. Every model gets the same tokenized prefix, using its selected
checkpoint from seed 0. That means 12,000 updates for both diffusion models and 2,000 for both AR models.

The shuffled models saw the same target-story text, so familiar words alone don't show that a model used the
prefix. Look at the first new phrase, repeated words and changes of subject. The reference is one possible
continuation.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    if RUN_TEXT_STUDY:
        play_story_index = 0
        play_story_temperature = .8
        story_play_input = [[r for r in development_rows if r["task"]=="story"][play_story_index]]
        story_play_rows = []
        for label in study["modes"]:
            kind = label.removesuffix("-shuffled")
            model = load_own_text_weights(0,label,"selected")
            result = generate_text_examples(model,story_play_input,tokenizer,kind=kind,seed=19,sampler="ancestral",steps=16,
                temperatures=(play_story_temperature,play_story_temperature),trace_ids=[story_play_input[0]["id"]])
            play_results.append({"play":"story continuation","label":label,"result":result})
            story_play_rows.append({"model":label,"generated continuation":result["rows"][0]["text"]})
            del model
        print("Shared prefix:",story_play_input[0]["prompt"])
        print("One source continuation:",story_play_input[0]["reference_continuation"])
        display(pd.DataFrame(story_play_rows))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
What happens to Roxy in the first few words of each continuation?

<details><summary>Answer</summary>

With the default story and temperature, the source continues with `. Roxy loved to climb.` Diffusion starts
with `becst.leimalig` and AR with `cink hop`. The shuffled AR model also produces a familiar phrase, `One day`.
These examples show how easily a recognizable fragment can coexist with a broken continuation.

</details>

## Further reading

- [Sahoo et al. 2024, *Simple and Effective Masked Diffusion Language Models* (MDLM)](https://arxiv.org/abs/2406.07524)
  and its [implementation](https://github.com/kuleshov-group/mdlm): the absorbing process, never predicting MASK as a
  clean token, and carrying revealed tokens over. Our objective is the finite-step version you derived in Part 2, not
  their continuous-time loss, and our models don't come close to their text quality.
- [Austin et al. 2021, *Structured Denoising Diffusion Models in Discrete State-Spaces*
  (D3PM)](https://arxiv.org/abs/2107.03006): where absorbing-state diffusion comes from.
- [Eldan and Li 2023, *TinyStories*](https://arxiv.org/abs/2305.07759): the story dataset of Part 3.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What this lesson doesn't show

- **Scale.** Each text model has 203,264 parameters. This experiment compares them at one size and training budget.
  It leaves open how the comparison would change with more parameters, data or training.
- **One split, three seeds.** All three training seeds share the same questions and generation seed. Diffusion's
  addition scores span 56% to 84%. A bootstrap over questions with those fits fixed cannot measure how much a new
  training run would vary.
- **Narrow tasks.** The arithmetic range, the QA templates and the 24-token answer window set what the study can show.
  The parenthesis generator is not uniform over valid strings.
- **Shuffled supervision is a control for input use, not for everything.** It keeps each task's answer distribution, so
  it can still learn word statistics and lower its loss; it should fail addition and QA, not every fluency measure.
- **Decision steps.** We patched the trained copy model and the hand-built copier. For the text models we
  measured when tokens stopped changing. We didn't test which hidden-state edits could steer later tokens.

## Open questions

- One early patch left the final answer unchanged. Could the model correct the edit using the prefix or a second
  copy? Try patching both copies of a digit together, then compare with the original single-position patch.
- Propose one development-only ablation for Part 3: explicit time embeddings, a longer answer window, different task
  weights, or a new checkpoint rule. Write down a prediction and what would count as failure first, and keep the
  original run so the comparison stays fair.
'''
