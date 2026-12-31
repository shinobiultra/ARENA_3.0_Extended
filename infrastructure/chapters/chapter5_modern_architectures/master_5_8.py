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

You'll watch a small model do it, bet on one of the three, and then set up the experiment that tells them apart. After
that we take such models apart. When a word is on the page, is it decided? How do you train a model like this, and how
many calls does it need? And does the freedom to write in any order help with a task like `add 17 + 24 =`, where you'd
write the last digit first by hand?

**In this section you will:**

- write the loop that fills in a story one word at a time, and measure where a model starts and where it goes next, against a random order and a twin model trained on shuffled words
- move one hidden state from one run into another, to find out when a token is decided
- build a masked diffusion model: the loss, the reverse step, three samplers and attention that looks both ways
- train diffusion and left-to-right models of the same size on sums, brackets and questions, each next to a control trained on shuffled answers

**Prerequisites:** [1.1] Transformers from Scratch and [0.3] Optimization & Hyperparameters.

**Time.** The 14 exercises take about 4 to 5 hours, and the quiz takes 25 minutes.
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

Parts 1, 2 and 3 run on a CPU. The training in Part 4, two quiz questions and one example in the Bonus need a CUDA GPU
with about 1 GB of free memory. The whole notebook took 17 minutes on our laptop's RTX 5090, while other programs were
using the card as well. About 10 of them went into the training of Part 4. Without a GPU, Parts 1 to 3 and the CPU
part of the quiz took about 5 minutes. Part 4 downloads 10 MB of TinyStories once.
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
story_model = stories.model("seed 0")  # the model runs on the CPU

known = stories.encode("Once upon a time , there was a")
opening = t.zeros(1, story.SLOTS, dtype=t.long)  # 0 is the blank
opening[0, :len(known)] = known
print(stories.text(opening[0]))
print("\nscores for every word in every slot:", tuple(story_model(opening).shape))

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
    words, slot = reveal_next(story_model, words)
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"> 1  Once upon a time , there was a __ girl __ __ __ __ __ __ __ __ __ __ __ __ __ __ __ __ __ __ __ __ __ __
 2  Once upon a time , there was a little girl __ __ __ __ __ __ __ __ __ __ __ __ __ __ __ __ __ __ __ __ __ __
 3  Once upon a time , there was a little girl named __ __ __ __ __ __ __ __ __ __ __ __ __ __ __ __ __ __ __ __ __
 6  Once upon a time , there was a little girl named Lily . She __ __ __ __ __ __ __ __ __ __ __ __ __ __ __ __ __ __
12  Once upon a time , there was a little girl named Lily . She loved to play outside in the __ __ __ __ __ __ __ __ __ __ __ __
18  Once upon a time , there was a little girl named Lily . She loved to play outside in the __ . One day , she saw __ __ __ __ __
24  Once upon a time , there was a little girl named Lily . She loved to play outside in the sunshine . One day , she saw a big , scary dog</pre>

</details>

Follow the numbers in the corners. Which of the three ideas fits this story?

<details><summary>Answer</summary>

The third one. The model starts with `girl` and `little`, right behind `there was a`, and works its way to the right.

But not one by one. `girl` came before `little`. It wrote `One day ,` backwards: first the comma, then `day`, then `One`. And it left a hole after `in the`, wrote the next eight words and only then came back to fill in `sunshine`. A lot of words fit after `in the`, so it wasn't sure about any of them.

That's one story. Is it always like this?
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

from_start = average_step(story_model, windows, "start")
at_random = average_step(story_model, windows, "start", rule="random")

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

On average, the model writes from left to right. Slot 8 is filled at step 3, slot 31 at step 22, and the line hardly bends in between. The random order stays near step 12.5 everywhere.

Words that carry the story can be anywhere in a window, and so can small common words. If the model went for either of them first, the average line would be flat, like the random one. So of the three ideas only the last is still alive.

But there's a new one. English is written from left to right. Maybe that's all the model has learned?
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
        "the model": average_step(story_model, windows, place),
        "twin trained on shuffled words": average_step(twin, windows, place),
        "control: random order": average_step(story_model, windows, place, rule="random"),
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">start
  the model                        step  2.9 next to a known word, 22.1 at the far end
  twin trained on shuffled words   step  8.8 next to a known word, 12.7 at the far end
  control: random order            step 12.8 next to a known word, 12.3 at the far end
middle
  the model                        step  4.9 next to a known word, 18.3 at the far end
  twin trained on shuffled words   step  9.9 next to a known word, 11.8 at the far end
  control: random order            step 12.3 next to a known word, 12.3 at the far end
end
  the model                        step  2.7 next to a known word, 20.5 at the far end
  twin trained on shuffled words   step 13.3 next to a known word, 11.5 at the far end
  control: random order            step 13.1 next to a known word, 12.3 at the far end</pre>

</details>

Which explanation survives? Look at the right panel first, then at the twin.

<details><summary>Answer</summary>

**Neighbours.** With the last eight words given, the model writes the story backwards: slot 23 comes first, at step 3 on average, and the far left comes last. With the middle given, it writes outwards in both directions. So it has no reading direction of its own.

And the twin? Its line jumps up and down, but it has no slope. Next to the known words it's early in one panel (step 8.8) and late in another (step 13.3). It has the same position embeddings, the same loss and the same rule, and still it doesn't start next to the known words. So the order isn't built in. It comes from what the model has learned about the order of words.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `pair_table`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

How much does a model have to understand to write in this order? Let's try one that understands nothing. It has no layers and no training. We only counted, in the training stories, which words stand next to each other:

- `share[w]`: how common the word `w` is
- `after[l, w]`: how often the word right after `l` is `w`
- `before[r, w]`: how often the word right before `r` is `w`

All three are log-probabilities, with shapes `(vocab,)`, `(vocab, vocab)` and `(vocab, vocab)`. To score the words for a slot, start with `share`. If the slot's left neighbour is visible, add what this neighbour changes: `after[left] - share`. If the right neighbour is visible, add `before[right] - share`.

Return scores with shape `(batch, slots, vocab)`, for every slot. Then the table can stand in for the model, and your two functions from above work with it. Slot 0 has no left neighbour, and the last slot has no right one.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

share, after, before = story.load_stories().pair_tables()


def pair_table(words: t.Tensor) -> t.Tensor:
    """Scores for every word in every slot, from the two direct neighbours alone."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    padded = F.pad(words, (1, 1), value=story.MASK)  # a blank on each side, so that every slot has two neighbours
    left, right = padded[:, :-2], padded[:, 2:]
    from_left = t.where((left != story.MASK)[..., None], after[left] - share, 0.0)
    from_right = t.where((right != story.MASK)[..., None], before[right] - share, 0.0)
    return share + from_left + from_right
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_pair_table(pair_table)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`after[left]` looks up one row of the table for every slot at once. What shape does it have? And how do you switch it off in the slots whose left neighbour is a blank?
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** give the table the same eight words. In which order does it fill in the blanks? And how do its stories read?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def pair_table_with_noise(words):
    # Blanks with no visible neighbour get exactly the same scores, and argmax would always take the leftmost of them.
    # A little noise per slot breaks such ties at random.
    return pair_table(words) * (1 + 1e-4 * t.rand(*words.shape, 1))

t.manual_seed(0)
fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True, layout="constrained")
for ax, place in zip(axes, story.PLACES):
    slots = story.PLACES[place]
    ax.axvspan(slots[0] - 0.5, slots[-1] + 0.5, color="#eeeeee", label="known words")
    ax.plot(orders[place]["the model"], "o-", color="#2a6f97", label="the model")
    ax.plot(average_step(pair_table_with_noise, windows, place), "s-", color="#55a868", label="table of word pairs")
    ax.set(title=f"known words: {place}", xlabel="slot in the window")
axes[0].set_ylabel("average step (1 = first)")
axes[0].invert_yaxis()
axes[1].legend(fontsize=8, loc="lower center")
fig.suptitle("The same experiment without a network")
plt.show()

for name, m in (("the model", story_model), ("table of word pairs", pair_table_with_noise)):
    print(name)
    for row in fill_blanks(m, story.keep_only(windows[:3], story.PLACES["start"]))[0]:
        print("  ", stories.text(row[:8]), "|", stories.text(row[8:]))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/diffusion_pair_table.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">the model
   map and she was ready to find something | new . She wanted to explore the world around her house . She wanted to explore the world around her house . She ran
   the pipe . He worked carefully and slowly | towards the pipe . He was so happy that he could help the pipe . He took the pipe and took it to his
   big and heavy . Even though it was | very big and strong . One day , Timmy went to the park to play . He saw a big , red ball and
table of word pairs
   map and she was ready to find something | special . She was a time , " Lily said . She was a time , " Lily said . She was a time
   the pipe . He worked carefully and slowly | and said yes . Lily . Lily . She was a time , " Lily . Lily . She was a time , "
   big and heavy . Even though it was | a time , " Lily said . Lily . She said . Lily . She was a time , " Lily . She was</pre>

</details>

What does the order tell you about the model now?

<details><summary>Answer</summary>

The table starts in the same places: next to the known words, on both sides. So you don't have to understand anything for that. A blank next to a known word is easy to guess, and our rule takes the easy ones first.

Then the two part ways. The network carries on to the far end in a straight line. The table loses the thread after about seven words, starts again in other places, and its line goes flat. Its stories run in circles: `She was a time , " Lily said .` Any two neighbours in there go well together, and the whole is nonsense.

So the order shows where the next word is easy to guess. It doesn't show how much a model understands. For that you need another experiment.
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

So what does the network know that the table can't? Until now we've only watched. This time we change one thing.

Take the word in slot 16 of every window and show the model just **two** other words of the same window: one `distance` slots to its left and one `distance` slots to its right. All other slots are blank. The word to guess stays the same, its slot stays the same, and the number of visible words stays the same. Only the distance changes.

That needs a control, too. Two visible words might help just by being there. So the function gets a second set of windows, `shown`, and takes the two visible words from it. If `shown` is another story, the slots are the same and the words tell you nothing.

Write `chance_of_the_word(model, windows, shown, slot, distance)`: the probability that the model gives to the true word `windows[:, slot]` when only the words of `shown` at `slot - distance` and `slot + distance` are visible. The result has shape `(batch,)`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def chance_of_the_word(model, windows: t.Tensor, shown: t.Tensor, slot: int, distance: int) -> t.Tensor:
    """P(true word at `slot`) when only two words of `shown` are visible, `distance` slots to the left and right."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    visible = story.keep_only(shown, [slot - distance, slot + distance])
    probability = model(visible)[:, slot].softmax(-1)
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
**Make a prediction first:** sketch two curves, probability against distance, for the network and for the table. From which distance on are they flat?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

everything = stories.windows  # 400 windows, each from another story
other_story = everything.roll(1, 0)
true_word = everything[:, 16]
common = stories.counts[true_word] >= stories.counts.sort(descending=True).values[24]  # one of the 25 most common words
distances = range(1, 16)
lines = {
    "the model": (story_model, everything, "o-", "#2a6f97"),
    "control: two words of another story": (story_model, other_story, ".--", "grey"),
    "table of word pairs": (pair_table, everything, "s-", "#55a868"),
    "twin trained on shuffled words": (twin, everything, "x-", "#dd8452"),
}

fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True, layout="constrained")
for ax, (group, rows) in zip(axes, {"one of the 25 most common words": common, "any other word": ~common}.items()):
    print(f"{group + ', at distance':<47}" + "      ".join("12348"))
    for name, (m, shown, style, color) in lines.items():
        curve = [chance_of_the_word(m, everything[rows], shown[rows], 16, d).mean().item() for d in distances]
        ax.plot(distances, curve, style, color=color, label=name)
        print(f"  {name:<40}", "  ".join(f"{curve[d - 1]:5.3f}" for d in (1, 2, 3, 4, 8)))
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">one of the 25 most common words, at distance   1      2      3      4      8
  the model                                0.662  0.251  0.103  0.064  0.040
  control: two words of another story      0.044  0.028  0.038  0.035  0.036
  table of word pairs                      0.616  0.038  0.038  0.038  0.038
  twin trained on shuffled words           0.049  0.042  0.039  0.039  0.037
any other word, at distance                    1      2      3      4      8
  the model                                0.203  0.081  0.023  0.007  0.003
  control: two words of another story      0.002  0.002  0.002  0.002  0.002
  table of word pairs                      0.210  0.001  0.001  0.001  0.001
  twin trained on shuffled words           0.005  0.003  0.003  0.002  0.003</pre>

</details>

What does the network have that the table lacks?

<details><summary>Answer</summary>

Right next to the word, the table is as good as the network: 0.62 against 0.66 for common words, and 0.21 against 0.20 for all others.

One slot further out the table knows nothing any more. It only knows how common a word is. The network still gives the true common word 0.25 at distance 2 and 0.10 at distance 3 (table: 0.04). For the other words it's 0.08 and 0.02 (table: 0.001). From about distance 5 on, the network is flat as well.

Two words of another story don't help at any distance. So it's the words that count, not the number of visible slots.

The network puts together a few words on each side. That isn't much, but it seems to be enough for sentences that don't run in circles.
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
written, when = fill_blanks(story_model, mine)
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

- Our story model always fills in the blank it's surest of, and it starts **next to what it knows**. It writes forwards, backwards or in both directions, whatever the known words ask for.
- A twin trained on shuffled words doesn't do that. So the order comes from what the model learned about language. The architecture alone doesn't produce it.
- But a table of word pairs starts in the same places. The order tells you what is easy to guess, and not how much a model has understood.
- What the network adds is a longer reach. It uses words two to four slots away, where the table is blind.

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

`input_ids` has shape `(batch, seq)` and `timesteps` has shape `(batch,)`: one noise level per row, an index into
`schedule.mask_probs`. Hide each token with the probability of its row, independently of all other tokens. Return a
`NoisingResult` with the noisy tokens, the boolean `mask` (True where a token was hidden) and the timesteps. Leave the
input as it was, and draw your random numbers with `generator`.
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

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">                  metric  trained on the rule  trained on shuffled suffixes
 suffix digits, one call                 1.00                          0.06
suffix digits, six steps                 1.00                          0.14
   whole rows, six steps                 1.00                          0.00</pre>

</details>
'''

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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">trained on the rule
  after step 5: 5 4 _ 5 _ _
  after step 4: 5 4 _ _ _ 4
  after step 3: 5 4 5 5 _ _
  after step 2: 5 4 _ _ 4 4
  after step 1: 5 4 5 5 _ 4
  after step 0: 5 4 5 5 4 4
trained on shuffled suffixes
  after step 5: 5 4 _ 4 _ _
  after step 4: 5 4 4 _ _ _
  after step 3: 5 4 _ _ 4 4
  after step 2: 5 4 _ 4 4 _
  after step 1: 5 4 4 4 4 _
  after step 0: 5 4 9 9 4 5
right answer:   5 4 5 5 4 4</pre>

On a CPU, the split and the numbers can differ.
</details>

Follow one digit down the left trajectory (grey is hidden, green is right, red is wrong). Does it stay on the page once it's there? And what does the falling red training curve tell you about new prefixes?

<details><summary>Answer</summary>

The digits come and go: one appears, is hidden again and comes back. In the end all 20 new rows are right.

The shuffled model's training loss falls a lot, too. It learned its 80 rows by heart, and that's no help with a new prefix: it gets none of the 20 rows right. So a falling training loss alone doesn't tell you that a model has found the rule.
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
                shown_before = t.cat([study["flips"][position, s][study["visible_at_input"][s][:, p]]
                               for s in study["steps"][1:-1]])
                rows.append({
                    "model": name, "position": position,
                    "mean first reveal": study["first_reveal"][:, p].float().mean().item(),
                    "mean decision step": study["decision_step"][:, p].float().mean().item(),
                    "follows B, patched while visible": shown_before.float().mean().item() if len(shown_before) else float("nan"),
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">             model  position  mean first reveal  mean decision step  follows B, patched while visible  follows B, other digit patched
your trained model         2               2.90                0.00                              0.00                            0.00
your trained model         3               3.30                0.00                              0.00                            0.00
your trained model         4               3.20                0.00                              0.00                            0.00
your trained model         5               4.00                0.00                              0.00                            0.00
 hand-built copier         2               5.00                5.00                              1.00                            0.00
 hand-built copier         3               3.00                3.00                              1.00                            0.00
 hand-built copier         4               1.00                1.00                               NaN                            0.00
 hand-built copier         5               0.00                0.00                               NaN                            0.00</pre>

</details>

Each row of a panel is one slot, and time runs from left to right. The orange bar marks when the digit first becomes visible, on average. How early can you change the final digit of your trained model?

<details><summary>Answer</summary>

Only at step 0, for all four slots, although the digits were on the page long before. So a visible digit isn't a decision here. If you overwrite the hidden state one step earlier, the model puts the right digit back at the next step. It still has the prefix, and it works out the answer again each time.

The other two panels tell you that you can trust this. The hand-built copier trusts what's on the page, and there the test finds the early decisions: blue starts exactly at the orange bar. And a patch in a slot that copies the *other* digit never does anything.

One limit: we patched one slot at one step. A patch in several slots at once might work earlier.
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">after step 5: 8 1 _ 8 _ _
after step 4: 8 1 _ _ _ 1
after step 3: 8 1 8 8 _ _
after step 2: 8 1 _ _ 1 1
after step 1: 8 1 8 8 _ 1
after step 0: 8 1 8 8 1 1
target: [8, 1, 8, 8, 1, 1]
output: [8, 1, 8, 8, 1, 1]</pre>

</details>

## Summary of 2️⃣

- Being on the page and being decided are two different things. Your trained model shows its digits early, but a patch only changes the result at the very last step.
- The hand-built copier shows that the test can find an early decision when there is one.
- A picture of a trajectory can't tell you which of the two you're looking at. An intervention can.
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

Return `(tokens, states, records)`. `states` has shape `(calls + 1, batch, length)` and starts with everything hidden.
`records` has a dictionary per call with `block`, `p_t`, `p_s`, `temperature`, `model_calls` (1, 2, 3, ...) and
`input_tokens` (how many tokens the model read in this call), and for the active slots `active_positions` `(w,)`,
`entropy` and `masked_before`, both `(batch, w)`. With `record_trace=False`, leave out those three and return `None`
for `states`.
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
    words, _, records = sample_text_diffusion(lambda words, noise: story_model(words), windows, eligible, story.MASK, steps=steps,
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"> 1 calls: Once upon a time , there was a little girl named . . . . . . . . . . . . . . . . . . . . . 

 2 calls: Once upon a time , there was a little girl named . . . . . . She was , , , , and " her Lily . Lily . Lily . 

 4 calls: Once upon a time , there was a little girl named . . . She was to wear a and loved to with her friends . . . One day , Lily 

24 calls: Once upon a time , there was a little girl named Lily . She loved to play outside in the sunshine . One day , she saw a big , scary dog 

confidence  1 calls: 81.6%  2 calls: 46.0%  4 calls: 20.9%  8 calls: 6.3%  12 calls: 2.0%  24 calls: 0.0%
uniform     1 calls: 81.6%  2 calls: 19.8%  4 calls: 5.6%  8 calls: 1.8%  12 calls: 1.2%  24 calls: 0.2%
real stories 0.0%</pre>

</details>

What's missing when the blanks are filled in at the same time?

<details><summary>Answer</summary>

With one call, 8 of 10 words just repeat the word before. After `a little girl named` comes a row of full stops. Each blank gets the word that's most likely there on its own, and no blank knows what its neighbour is about to say. With 24 calls the repeats are gone, as in real stories.

In between, the *random* choice does better than the confident one. Remember Part 1: the blanks the model is surest of sit next to each other. Those are exactly the ones that would have to agree. Random blanks are further apart, so fewer neighbours are filled at the same moment.

So the number of calls isn't free. In a sum the digits have to agree with each other, too, but there are only two of them, and the question already fixes both. We'll see in Part 4.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The model itself

The same Transformer can do both jobs. For diffusion, each slot looks in both directions. For left-to-right writing, each slot looks only at itself and at earlier slots. That's one line in the attention mask, and no weight changes shape. So we can compare the two at exactly the same size.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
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

Return the output and the pair `(keys, values)`, each `(batch, heads, P + L, width / heads)`. Raise a `ValueError` for a cache without `causal=True`. (In diffusion, a word that appears on the right changes what the slots on its left compute. So old keys and values would be out of date.)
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
        if valid.dtype != t.bool or valid.shape != (batch,past+length):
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
    difference = (through_your_transformer(windows) - story_model(windows)).abs().max().item()
print(f"largest difference between the scores of the two models: {difference:.5f}\n")
print("your Transformer:        ", stories.text(fill_blanks(through_your_transformer, opening)[0][0]))
print("\nthe same, but left to right:", stories.text(fill_blanks(lambda words: through_your_transformer(words, causal=True), opening)[0][0]))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">largest difference between the scores of the two models: 0.00000

your Transformer:         Once upon a time , there was a little girl named Lily . She loved to play outside in the sunshine . One day , she saw a big , scary dog

the same, but left to right: Once upon a time , there was a house , a . In was a house , green , , . It was a very , , yellow one , like a</pre>

</details>

The second text comes from the same weights with a causal mask. They were trained to look both ways, so it's no surprise that they fail. For left-to-right writing we have to train a model of its own.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The loss
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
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

Now write it. `logits` has shape `(batch, length, vocab)`, `clean`, `corrupted` and `eligible` have shape `(batch,
length)`, and `steps` holds one $k$ per row, from 1 to `total_steps`. MASK isn't a word, so it gets no probability.
Divide by the number of **eligible** slots, not by the number of hidden ones. A row in which nothing is hidden
contributes 0, and its gradient is 0, too.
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
    scores = logits.clone()
    scores[..., mask_id] = -t.inf  # MASK isn't a word
    surprise = F.cross_entropy(scores.transpose(1, 2), clean, reduction="none")
    hidden = eligible & (corrupted == mask_id)
    weighted = t.where(hidden, surprise, 0.0) * (total_steps / steps)[:, None]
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

- Going from noise level $t$ to $s$, a hidden token stays hidden with probability $p_s/p_t$. The three samplers only differ in *which* tokens stay hidden.
- In the loss, a hidden token at level $k$ weighs $T/k$. It's plain cross-entropy with a weight, averaged over all slots that the model has to fill.
- Diffusion and left-to-right writing use the same layers. The attention mask is the only difference, but the weights have to be trained for it.
- Blanks that are filled in the same call can't take each other into account. In stories you see it at once: with few calls the model repeats itself.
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">training questions per task: {'parentheses': 512, 'arithmetic': 512, 'qa': 512, 'story': 4096}

parentheses
  question: balance ()()()((()
  answer:   )) | (() | (() | )) | [EOS] | [PAD] ...

arithmetic
  question: add 9 + 43 =
  answer:   5 | 2 | [EOS] | [PAD] ...

qa
  question: Fay has blue. Dara has black. Ben has white. What color does Fay have?
  answer:   b | l | ue | [EOS] | [PAD] ...

story
  question: Once upon a time, in a big forest, there lived a rhinoceros named Roxy
  answer:   . | · | R | o | x | y | ·loved | ·to | ·cl | im | b | . | ·She | ·cl | im | b | ed | ·tre | es | , | ·ro | ck | s | ,</pre>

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

`sequence` and `eligible` have shape `(rows, length)`, and `task_ids` has shape `(rows,)`. All rows have the same
eligible slots. Go through the task numbers in increasing order and draw one `torch.randperm` per task from
`generator`. Return `(shuffled_sequence, permutation)`, where `permutation[i]` is the row that the answer of row `i`
came from. By chance, a few answers land on their own question. Leave them there.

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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">seed 0: training diffusion
seed 0: training diffusion-shuffled
seed 0: training autoregressive
seed 0: training autoregressive-shuffled
seed 1: training diffusion
seed 1: training diffusion-shuffled
seed 1: training autoregressive
seed 1: training autoregressive-shuffled
seed 2: training diffusion
seed 2: training diffusion-shuffled
seed 2: training autoregressive
seed 2: training autoregressive-shuffled
                  model checkpoint kept (seeds 0, 1, 2)  development loss at the end (mean)
              diffusion           [12000, 12000, 12000]                               1.309
     diffusion-shuffled           [12000, 11000, 12000]                               1.202
         autoregressive              [2000, 2000, 2000]                               1.280
autoregressive-shuffled              [2000, 2000, 1000]                               1.558</pre>

</details>

The two losses are on different scales, so compare only within a panel. Which checkpoints do the crosses mark? And would a lower loss tell you which diffusion model is better at sums?

<details><summary>Answer</summary>

The crosses mark the lowest point of each curve. The diffusion models are best at the very end or just before it. The AR models are best early, after 1,000 to 2,000 updates, and get worse from then on.

The shuffled diffusion models end with the *lower* loss (1.202 against 1.309). So no, the loss doesn't tell you which model can add. It's an average over all four tasks and all slots, and most of the slots are easy to guess or part of a story.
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">task                         diffusion        diffusion-shuffled            autoregressive   autoregressive-shuffled
arithmetic       59.9% (57%, 51%, 72%)         1.0% (2%, 0%, 1%)      10.7% (12%, 9%, 11%)         2.9% (4%, 2%, 3%)
parentheses      21.1% (20%, 22%, 21%)         4.2% (5%, 4%, 3%)     43.0% (43%, 47%, 39%)         6.5% (4%, 6%, 9%)
qa               34.4% (31%, 41%, 31%)       10.9% (9%, 8%, 16%)     35.2% (33%, 36%, 37%)     12.0% (14%, 11%, 11%)

qa without a model: one of the three colors at random 33.3%, always the first color 31.2%

diffusion minus AR, in percentage points, with a 95% interval over questions
arithmetic   +49.2   [+43.2, +55.2]
parentheses  -21.9   [-27.9, -15.9]
qa            -0.8   [-6.8, +4.9]</pre>

</details>

Compare each model with its control, and the color questions with the random color. What can the two models do, and what can't they do?

<details><summary>Answer</summary>

**Sums.** Diffusion gets 59.9% right and AR 10.7%. Both shuffled controls stay below 3%, so both models use the question.

**Brackets.** Here it's the other way round: 43.0% for AR and 21.1% for diffusion, with the controls at 6.5% and 4.2%.

**Colors.** Diffusion gets 34.4% and AR 35.2%. That's no better than naming one of the three colors in the question at random (33.3%). Both do beat their shuffled controls (10.9% and 12.0%). So they seem to have learned that the answer is one of the colors in the question, but not whose color it is. Without the dotted line you could easily have called this a success.

**But look at the pale bars, too.** The last AR checkpoint gets 28.6% of the sums, almost three times as many as the
one we kept. Our rule picks the lowest loss over all four tasks, and for AR that comes long before it can add. So a
part of the gap comes from our rule. A gap remains even at the last checkpoint: 28.6% against 59.9%. The seeds also
differ a lot, for diffusion from 50.8% to 71.9%.
</details>

### Does the free order explain it?

At the beginning we asked if the freedom to write the last digit first helps with a sum. Look at the second figure, at addition with **one** call. All slots are filled at the same moment there, so there's no order at all.

<details><summary>What does that tell you?</summary>

No, the order doesn't explain it. With one call, all digits appear at the same moment, and diffusion still gets 58.9% of the sums. With 16 ancestral calls it gets 59.9%. So what helps it with sums isn't the freedom to write the last digit first.

For brackets, more calls do help: 7.8% with one call, 21.1% with 16. There each bracket depends on the others, just like the words in a story.

Then why is diffusion better at sums? We don't know. The two models differ in more than the order: in the direction of attention, in the loss, and in how long they go on improving. You'd have to change one of these at a time.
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Input: Fay has gold. Dara has white. Cleo has yellow. What color does Cleo have?
Reference: yellow</pre>

</details>

Is an answer with low entropy at the end more likely to be right?

<details><summary>Answer</summary>

No. Cleo has yellow. The real model answers `white`, which is Dara's color, and the control answers `black`, which nobody has.

The real model fixes `ite` after 3 calls and `h` after 4. From then on it can only be `white`, although the first letter isn't on the page before call 15. The control fixes its `b` after 2 calls. Neither can take anything back.

The entropy falls close to 0 in both models, and both are wrong. It only tells you how sure a model is about the slots that are still hidden. Most of them are `[PAD]`, and those are easy.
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
Compare the two panels at 16 and 24 calls. Was your prediction right?

<details><summary>Answer</summary>

In this run, yes: the slowest 16-call diffusion run took 38 ms, and the fastest AR run 114 ms.

But don't build on that number. Other programs were using the same card, and we measured only a few batches. In two earlier runs of this lesson AR took about 15 to 19 ms. The 16-call diffusion runs took 8 to 9 ms in one of them, and in the other one of them took 21 ms, so there the answer was no. The number of calls was the same each time.

What you can count on is the work. A diffusion call reads all 64 positions. An AR call reads one new token after the first call, but it needs up to 24 of them, one after the other. Which is faster depends on the card, the batch and the length of the answers. So measure it where you want to use it.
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">diffusion            Ada has red: 'red'  Ada has blue: 'green'
diffusion-shuffled   Ada has red: 'pink'  Ada has blue: 'black'
autoregressive       Ada has red: 'green'  Ada has blue: 'green'</pre>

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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">diffusion input add 19 + 32 = output 50 correct False calls 12
diffusion-shuffled input add 19 + 32 = output 33 correct False calls 12</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

- In our runs the diffusion model is better at sums, and the left-to-right model at brackets. At the color questions, neither is better than a guess among the three colors.
- The free order doesn't explain the sums: with a single call, diffusion does just as well.
- Each comparison needs its shuffled control and a guess without a model. And the rule for choosing a checkpoint can shift a result: it cost AR more than half of its sums.
- A lower loss doesn't mean better answers. The shuffled diffusion models end with the lower loss and get almost no sum right.
- "Fewer calls" and "faster" are different claims. A diffusion call reads all 64 positions, and an AR call with a cache reads one new token.

### What supports what

| We say | because we measured |
| --- | --- |
| Our story model, filling in the surest blank first, starts next to known words, in both directions. | Average step per slot for 200 new stories, with the known words in three places. Controls: random order, and a twin trained on shuffled words. |
| That order takes no understanding. | A table of word pairs, without a network, starts in the same places. |
| The network uses words two to four slots away. | The same word in the same slot, with two visible words at growing distance. Control: two words of another story. |
| A visible digit isn't always decided. | One patch per slot and reverse step in the copy model. Controls: a hand-built copier with a known answer, and a patch in a slot with the other digit. |
| Both kinds of model use the question for sums and brackets. | 128 final questions per task, three seeds. Control: the same model trained on shuffled answers. |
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
You know now where a model starts to write, when a token is decided, and what your diffusion models can do. Use that to predict five experiments that we ran and haven't shown you. Each one changes a run that you made yourself.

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

Questions 3 and 4 use the models from Part 4, so running them takes a GPU. You can answer them without one: the Reveals have our numbers.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. Known words at both ends &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** You gave the story model eight known words at the start, in the middle or at the end of the window.

**This question changes.** It gets the first eight *and* the last eight words of each window. Slots 8 to 23 are blank. Same model, same 200 windows, same rule.

```diff
- average_step(story_model, windows, "start")
+ fill_blanks(story_model, story.keep_only(windows, [*range(0, 8), *range(24, 32)]))
```

Which blanks are filled in last, on average? `left` (slots 8 to 10), `middle` (slots 14 to 17) or `right` (slots 21 to 23)?

## Q2. Fewer reverse steps &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** The copy model of Part 2 was trained and sampled with 6 reverse steps.

**This question changes.** You sample the same trained model with only 3 steps, on the 20 new prefixes. The schedule has the same end points. The steps are numbered 2, 1, 0 now, so the model hears "step 2" when all four digits are hidden. In training, "step 2" meant that about half of them were.

```diff
- schedule = linear_mask_schedule(6, mask_token_id=10, min_mask_prob=0.25, max_mask_prob=1.0)
+ schedule_3 = linear_mask_schedule(3, mask_token_id=10, min_mask_prob=0.25, max_mask_prob=1.0)
```

The share of the 20 rows that are completely right is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.5 | 0.5 to 0.8 | 0.8 to 0.95 | 0.95 to 1 (not all) | all 20 (1.00) |

## Q3. How wide should a block be? &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 4 you saw confidence decoding with 4 steps per block, at block widths 4 and 8.

**This question changes.** Every block gets 8 steps instead. We compare width 4 (A), width 8 (B) and width 24, the whole answer at once (C). The score is the share of the 128 final sums that are exactly right, averaged over seeds 0, 1 and 2 (kept checkpoints, greedy).

```diff
- generate_text_examples(model, final_rows, tokenizer, kind="diffusion", sampler="confidence", steps=4, block_size=width, ...)
+ generate_text_examples(model, arithmetic_rows, tokenizer, kind="diffusion", sampler="confidence", steps=8, block_size=width, ...)
#   A: width 4   B: width 8   C: width 24 (block_size=None)
```

**How far apart are the best and the worst width?** Average over the seeds first, for each width. Then subtract the lowest mean from the highest. For example, 75% against 63% is a gap of 12 points.

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.5 | 0.5 to 3 | 3 to 10 | 10 to 20 | 20 or more |

In your reason, say which width you expect to be best, and why.

## Q4. Sums the model never saw &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** In every training sum both numbers were below 50, so no answer was above 98.

**This question changes.** You ask the diffusion models 128 new sums with both numbers between 50 and 99. Every answer has three digits. Everything else is as in the first figure of Part 4: kept checkpoints, 16 ancestral steps, greedy.

```diff
- final_rows  # "add 17 + 24 =" with numbers from 0 to 49
+ quiz_sums   # "add 73 + 58 =" with numbers from 50 to 99
```

The share of exactly right answers, averaged over seeds 0, 1 and 2, is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 2% | 2% to 10% | 10% to 30% | 30% to 60% | 60% or more |

## Q5. The hand-built copier under random hiding &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

**From the lesson.** With confidence remasking, the hand-built copier decided slot 5 at the last step, step 0. It was least sure about that slot.

**This question changes.** You repeat the patching study on the copier with **uniform** remasking: at each step, the same number of slots is hidden, but chosen at random. We repeat the 20 pairs 100 times with new random choices and take the average.

```diff
- patching_study(copier, heldout_tokens, run_b, schedule)
+ patching_study(copier, heldout_tokens.repeat(100, 1), run_b.repeat(100, 1), schedule, remask="uniform")
```

The mean decision step of slot 5 is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.5 | 0.5 to 0.9 | 0.9 to 2 | 2 to 3 | 3 or more |

You can work this one out on paper. After steps 5, 4, 3, 2 and 1, the sampler hides 3, 3, 2, 2 and 1 of the four slots.

## Your answers

Fill in the cell below, every answer and one sentence of reasoning for each, before you open any Reveal. Then run it, and the cell after it gives the key and your score.

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

my_answers = {
    "Q1": "",  # "left", "middle" or "right"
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
        "Q1": Word("middle", points=2, choices=("left", "middle", "right")),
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
<summary>Reveal - Q1: known words at both ends</summary>

**Answer: middle.** The model writes inwards from both sides, and the two halves meet in the middle. On average the left group is filled at step 5.5, the right one at 6.6 and the middle at 10.7. A second model with another seed does the same (5.4, 6.8, 10.7). For the twin trained on shuffled words, all three groups are alike (8.5, 8.3, 8.6).

**What helps here.** In Part 1 the model always started next to known words, whichever side they were on. With two known sides it has two places to start, and the middle is furthest from both.

If you said *right*, you may still think of it as a reader who goes from left to right. The panel with the known words at the end shows that it isn't.
</details>

<details>
<summary>Reveal - Q2: fewer reverse steps</summary>

| reverse steps | whole rows right, 20 new prefixes |
| --- | --- |
| 6 (your run) | 1.00 |
| 3 | 1.00 |
| 1 | 1.00 |

**Answer: e.** Every row is right, even with a single step.

**What helps here.** Your patching study showed that only the last step sets the final digits. So the model can work out each digit from the prefix, without the other digits. Then it doesn't need the steps before. It didn't mind the unusual step numbers either: with 3 steps it starts at step 2, and with 1 step at step 0, although everything is hidden.

If you chose a lower interval, you may have thought of the stories, where few calls make the model repeat itself. There a blank depends on its neighbours. Here it only depends on the prefix.
</details>

<details>
<summary>Reveal - Q3: how wide should a block be?</summary>

| | exactly right, seeds 0, 1, 2 | mean |
| --- | --- | --- |
| A: width 4 | 56.2%, 51.6%, 67.2% | 58.3% |
| B: width 8 | 57.8%, 50.8%, 68.8% | 59.1% |
| C: width 24 | 52.3%, 48.4%, 68.0% | 56.2% |

**Answer: b.** The gap is 2.86 points. That's close to the edge at 3, so if you train the models yourself, you may land in c.

**What helps here.** In Part 4 a single call already got 58.9% of the sums. If the steps hardly matter for sums, then it hardly matters either how you spread them over the blocks. An answer has two digits and `[EOS]`, so even the narrowest block holds all of it.

Compare that with the seeds: from 50.8% to 68.8% for width 8. Which training run you got matters far more than the width.

If you chose d or e, you may have thought that a narrow block lets the model concentrate on the digits. The two digits get their 8 calls with any width.
</details>

<details>
<summary>Reveal - Q4: sums the model never saw</summary>

| sums | exactly right, seeds 0, 1, 2 | mean |
| --- | --- | --- |
| numbers from 0 to 49 (your run) | 57.0%, 50.8%, 71.9% | 59.9% |
| numbers from 50 to 99 | 0.0%, 0.0%, 0.0% | 0.0% |

Seed 0 answers, for example: `add 76 + 76 =` → `33`, `add 82 + 67 =` → `33`, `add 53 + 97 =` → `73`.

**Answer: a.**

**What helps here.** No sum in the training data had an answer with three digits. The shuffled control showed that the
model uses the question, and it can still have learned nothing but sums of this size. We changed two things at once
here, the numbers and the length of the answer, so you can't tell which of them breaks it. How would you find out?
(Try 49 + 50, 50 + 50 and 51 + 48.)

If you chose b or higher, you expected it to have learned how to carry. High scores on sums like the ones in training can't show that.
</details>

<details>
<summary>Reveal - Q5: the hand-built copier under random hiding</summary>

| | slot 2 | slot 3 | slot 4 | slot 5 |
| --- | --- | --- | --- | --- |
| copier, confidence (your run) | 5.00 | 3.00 | 1.00 | 0.00 |
| copier, uniform | 1.34 | 1.37 | 1.40 | 1.35 |
| your trained model, uniform | 0.00 | 0.00 | 0.00 | 0.00 |

**Answer: c.** We measured 1.35. On paper it's 1.37.

**What helps here.** The copier trusts what's on the page. So a digit is decided at step $s$ if it's visible after
step $s$ and is never hidden again. After steps 5, 4, 3, 2, 1, a slot is visible with probability 1/4, 1/4, 1/2, 1/2
and 3/4. Count from the end: it's visible after step 1 with probability 0.75, after steps 1 and 2 with $0.75 \cdot
0.5$, after steps 1 to 3 with $0.75 \cdot 0.5 \cdot 0.5$, and so on. The sum is the mean decision step:
$0.75+0.375+0.1875+0.047+0.012=1.37$.

If you chose d or e, you may have counted from the first time a digit is visible, but random hiding can take it away again. If you chose a, you kept the old order, in which slot 5 always came last. With random hiding all four slots are alike.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What this quiz tested

- **Where a model starts** (Q1): next to what it knows, from every side at once.
- **What the steps are good for** (Q2, Q3): they help where the blanks depend on each other. Where each blank can be worked out from the question, few of them are enough.
- **What "decided" means** (Q5): it depends on whether a model trusts what's on the page, and on whether the sampler may take it back.
- **What the models learned about sums** (Q4): sums like the ones in training, and nothing beyond.

## Try it yourself - reproduce one result

Train a new copy model with another seed and ask Q2 again: does it also get every new prefix right in a single step?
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

The next two cells run the quiz experiments and compare them with the key. That takes less than a minute once the models are trained. On a CPU, Q1, Q2 and Q5 run and Q3 and Q4 are skipped.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

if MAIN:
    both_ends = story.keep_only(windows, [*range(0, 8), *range(24, 32)])
    lines_q1 = {name: fill_blanks(m, both_ends)[1].float().mean(0) + 1 for name, m in (("the model", story_model), ("second seed", stories.model("seed 1")), ("twin trained on shuffled words", twin))}
    groups = {"left": range(8, 11), "middle": range(14, 18), "right": range(21, 24)}
    for name, line in lines_q1.items():
        print(f"Q1 {name:<31}", "  ".join(f"{group}: step {line[list(slots)].mean():.1f}" for group, slots in groups.items()))
    q1_last = max(groups, key=lambda group: lines_q1["the model"][list(groups[group])].mean().item())
    assert q1_last == quiz.questions["Q1"].key, "Q1 key has drifted"

    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    ax.axvspan(-0.5, 7.5, color="#eeeeee", label="known words")
    ax.axvspan(23.5, 31.5, color="#eeeeee")
    for (name, line), color in zip(lines_q1.items(), ("#2a6f97", "#8ab6cf", "#dd8452")):
        ax.plot(range(8, 24), line[8:24], "o-", color=color, label=name)
    ax.set(xlabel="slot in the window", ylabel="average step (1 = first)", title="Q1: known words at both ends")
    ax.invert_yaxis()
    ax.legend(fontsize=8)
    plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/diffusion_quiz_both_ends.png" width="700">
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
            schedule_3 = linear_mask_schedule(3, mask_token_id=10, min_mask_prob=0.25, max_mask_prob=1.0)
            q2_output, *_ = conditional_diffusion_sample(main_model, heldout_tokens, schedule_3)
            q2 = q2_output.eq(heldout_tokens).all(1).sum().item() / len(heldout_tokens)
            q2_one_step, *_ = conditional_diffusion_sample(
                main_model, heldout_tokens, linear_mask_schedule(1, mask_token_id=10, min_mask_prob=1.0)
            )
        # 100 copies of the 20 pairs, each with its own random slots, so that the average hardly depends on the seed.
        many_a, many_b = heldout_tokens.repeat(100, 1), run_b.repeat(100, 1)
        q5_by_slot = {
            "copier, confidence": patching_study(copier, heldout_tokens, run_b, schedule),
            "copier, uniform": patching_study(copier, many_a, many_b, schedule, remask="uniform"),
            "your trained model, uniform": patching_study(main_model, many_a, many_b, schedule, remask="uniform"),
        }
        q5_by_slot = {name: result["decision_step"].float().mean(0).tolist() for name, result in q5_by_slot.items()}
        q5 = q5_by_slot["copier, uniform"][3]
        print(f"Q2: exact match with 3 reverse steps: {q2:.2f}  (with 1 step: "
              f"{q2_one_step.eq(heldout_tokens).all(1).float().mean().item():.2f})")
        print("Q5: mean decision step of slots 2 to 5")
        for name, steps in q5_by_slot.items():
            print(f"    {name:<28}", "  ".join(f"{step:.2f}" for step in steps))
        assert letter(q2, EDGES_Q2) == quiz.questions["Q2"].key, "Q2 key has drifted"
        assert letter(q5, EDGES_Q5) == quiz.questions["Q5"].key, "Q5 key has drifted"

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
        print(f"Q4: numbers 50 to 99, seeds 0, 1, 2: {[f'{x:.1%}' for x in q4_runs]}  mean {q4:.1%}")
        for prompt, text in q4_examples:
            print(f"    {prompt} -> {text!r}")
        gap_pp = 100 * (max(q3.values()) - min(q3.values()))
        print(f"Q3 gap between the best and the worst width: {gap_pp:.2f} points")
        assert letter(gap_pp, EDGES_Q3) == quiz.questions["Q3"].key, "Q3 key has drifted"
        assert letter(q4, EDGES_Q4) == quiz.questions["Q4"].key, "Q4 key has drifted"
    if RUN_COPY_WARMUP and RUN_TEXT_STUDY:
        print("The key matches these runs.")
    elif RUN_COPY_WARMUP:
        print("Q2 and Q5 match the key. Q3 and Q4 need the training of Part 4 and were not checked.")
    elif RUN_TEXT_STUDY:
        print("Q3 and Q4 match the key. Q2 and Q5 need the copy model and were not checked.")
    else:
        print("Q2 to Q5 did not run. Their key was not checked.")

if MAIN:
    if RUN_COPY_WARMUP or RUN_TEXT_STUDY:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
        bars = {}
        if RUN_COPY_WARMUP:
            bars["Q2\n3 steps"] = q2
        if RUN_TEXT_STUDY:
            bars.update({"Q3 A\nwidth 4": q3["A"], "Q3 B\nwidth 8": q3["B"], "Q3 C\nwidth 24": q3["C"], "Q4\n3-digit sums": q4})
        axes[0].bar(list(bars), list(bars.values()), color="#2a6f97")
        axes[0].set(title="Accuracy in the quiz runs", ylabel="share exactly right", ylim=(0, 1.05))
        if RUN_COPY_WARMUP:
            for i, (name, steps) in enumerate(q5_by_slot.items()):
                axes[1].bar(np.arange(2, 6) + 0.27 * (i - 1), steps, 0.27, color=("#a8d5ba", "#55a868", "#c44e52")[i], label=name)
            axes[1].legend(frameon=False)
        axes[1].set(title="Q5: when is each slot decided?", xlabel="slot", xticks=range(2, 6), ylabel="mean decision step\n(0 = the last step)", ylim=(0, 5.2))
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

On the left are the accuracies: the copy model with 3 steps (Q2), the three block widths (Q3) and the sums with three digits (Q4). On the right is Q5. Under confidence remasking the copier decides its slots one after the other. Under random hiding all four slots are decided at about the same step. The trained model has no bars, because its decision step is 0.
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

Our models are tiny. The same game of hiding and guessing also works at scale: [MDLM](https://arxiv.org/abs/2406.07524) trained a diffusion model with about 130 million parameters on web text, and [LLaDA](https://arxiv.org/abs/2502.09992) one with 8 billion.

MDLM's authors released their model as `kuleshov-group/mdlm-owt`, with [code](https://github.com/kuleshov-group/mdlm).
Here's a project for you: load it, give it the middle eight tokens of a text, and draw the figure from Part 1. (It
needs `trust_remote_code=True`, which runs code from the internet on your computer. So read that code first.) Our
story model used little more than the nearest two or three words. A bigger model can use a whole paragraph. Does it
still write next to what it knows? Write down your prediction before you look.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Continue a story

Every model from Part 4 now continues the same development story, with the kept checkpoint of seed 0. You can change the story and the temperature. The shuffled models saw the same story texts, only behind the wrong beginnings. So a familiar phrase doesn't show that a model has read the beginning.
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
        print("beginning:   ",story_play_input[0]["prompt"])
        print("real story:  ",story_play_input[0]["reference_continuation"])
        for row in story_play_rows:
            print(f"{row['model']}: {row['generated continuation']!r}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">beginning:    Once there was a little girl called Lucy. She was three years old and loved to cele
real story:   brate. Every month, Lucy's family would get together and have
diffusion: ' and new. and her gifuled. she ay, Lais inr her loved b was playing'
diffusion-shuffled: ' pes, and Tom. The red to gdy, tried nois to thought it to her. She'
autoregressive: ' long. One day, Bilepped in the car and saw a little girl named Larglg'
autoregressive-shuffled: ' long. One day, he saw a big house with car and the other little girl and the sun. Joh'</pre>

</details>

None of the four goes on with `cele` + `brate`, as the real story does. The sentence breaks off in the middle of a
word, and no model finishes it. The AR models then write something close to English, the shuffled one as well: `One
day, he saw a big house`. So sentences that sound right don't show that a model has read the beginning. The diffusion
texts fall apart sooner. They were written in 16 calls for 24 slots, so many neighbours were filled in at the same
moment.

## Further reading

- [Sahoo et al. 2024, *Simple and Effective Masked Diffusion Language Models*](https://arxiv.org/abs/2406.07524) (MDLM): the loss you derived, in continuous time.
- [Austin et al. 2021, *Structured Denoising Diffusion Models in Discrete State-Spaces*](https://arxiv.org/abs/2107.03006) (D3PM): where absorbing diffusion comes from.
- [Nie et al. 2025, *Large Language Diffusion Models*](https://arxiv.org/abs/2502.09992) (LLaDA): the 8-billion-parameter model.
- [Eldan and Li 2023, *TinyStories*](https://arxiv.org/abs/2305.07759): our stories. The data set is shared under the CDLA-Sharing-1.0 licence.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What this lesson doesn't show

- **Big models.** All our models are tiny. The story model has 1.3 million parameters, the ones of Part 4 have 0.2 million. With more parameters, data and training, the comparison may come out differently.
- **Other rules.** The order in Part 1 belongs to one rule: fill in the blank you're surest of. A model that is told to write in another order will do so.
- **Many training runs.** Part 4 has three seeds per model, and they differ a lot on the sums. The interval over questions says nothing about new training runs.
- **Reading, in the shuffled controls.** A shuffled model can still learn which words and answers are common. It's a control for using the question, and for nothing else.
- **Decisions in text.** We patched the copy model and the hand-built copier. For the models of Part 4 we only watched when tokens stopped changing.

## Open questions

- In Part 1, blanks next to known words come first because they're easy. What if you give the model a text in which a *far* word is easy, like a name that has to come back? Can you make it jump?
- One early patch left the final answer unchanged. Did the model correct it from the prefix, or from the other copy of the digit? Patch both copies together and compare.
- Pick one change for Part 4: more steps per block, other task weights, a longer answer, another rule for choosing the checkpoint. Write down your prediction first, and what would prove you wrong.
'''
