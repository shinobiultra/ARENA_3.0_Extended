# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "What do top excerpts leave open?", "icon": "1-circle-fill", "subtitle": "(20%)"},
    {"title": "Which experiment should you run next?", "icon": "2-circle-fill", "subtitle": "(25%)"},
    {"title": "A language model runs the experiments", "icon": "3-circle-fill", "subtitle": "(25%)"},
    {"title": "What counts as good evidence?", "icon": "4-circle-fill", "subtitle": "(20%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(7%)"},
    {"title": "Bonus", "icon": "star", "subtitle": "(3%)"},
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [7.6] Automated Interpretability Agents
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
Here are four of the sentences on which one latent of a GPT-2 sparse autoencoder fires most strongly. The token where it fires is marked:

> … a female Aster alpinus, from Bar**an** …
>
> … and produced by Hanna-Bar**ber** …
>
> … around Ashenvale and Southern Bar**ren** …
>
> … during treatment using hyperbar**ic** …

What does it respond to? Endings of words? Endings that follow "bar"? Or anything at all that follows "bar"? All three explanations predict every one of these sentences.

Suppose you may look at six more things before you answer. What would help you most?

- **Six more top excerpts.** They show what the latent does in natural text. This is what the explainer in [7.2] reads.
- **Six experiments:** sentences that you make up, to see whether the latent still fires. But which six?
- **Six experiments chosen by an agent.** An **automated interpretability agent**, such as [MAIA](https://multimodal-interpretability.csail.mit.edu/maia/), is a language model with a tool: it proposes an experiment, reads
  the result, and goes on until it can explain the unit.

You'll build all three and try them on 59 latents of GPT-2 Small, with Qwen3-1.7B as the agent. Then you need a score that says which evidence was best. Which of the three would you bet on?

**Prerequisites:** [7.2] Feature Verbalizers and [6.3] Feature Splitting, Absorption and Dashboards.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ What do top excerpts leave open?

You'll swap the words and contexts of a latent's top excerpts.

> ##### Learning Objectives
>
> - Check that an experiment can say "yes" before you trust its "no"
> - Read a grid of edits as a claim about the latent

### 2️⃣ Which experiment should you run next?

You'll write a controller that picks the experiment on which the explanations disagree most.

> ##### Learning Objectives
>
> - Turn evidence into weights over competing explanations
> - Implement a controller that chooses the next experiment by disagreement

### 3️⃣ A language model runs the experiments

You'll replace the controller by a language model, see where its calls go, and repair its tool.

> ##### Learning Objectives
>
> - Implement the agent loop: prompt, parse, run, record
> - Separate choosing evidence from reading it
> - Repair an agent's tool, and say beforehand what would count as a success

### 4️⃣ What counts as good evidence?

You'll give evidence from each source to one fixed reader, and then let a language model turn it into explanations.

> ##### Learning Objectives
>
> - Implement a score for evidence rather than for explanations
> - Ask of a score what it was allowed to know, and test your answer
> - Write a full comparison with its control

### 🎯 Held-out Quiz

Five runs you haven't seen, each a line or two away from something you ran.

### ☆ Bonus

Open questions, what this lesson doesn't show, and further reading.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

Parts 1 and 2 run on a CPU. From Part 3 on you'll want a GPU: the notebook runs Qwen3-1.7B next to GPT-2 Small and allocates up to 6.4 GB of GPU memory. The whole notebook takes about 25 minutes on a laptop GPU, most
of it for the agent's calls in Part 3 and the scoring of explanations in Part 4.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import contextlib
import io
import itertools
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t

chapter = "chapter7_activation_to_language"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
if str(exercises_dir) not in sys.path:
    sys.path.insert(0, str(exercises_dir))

import part6_interpretability_agents.tests as tests
import part6_interpretability_agents.utils as utils

# Part 4 reuses the explainer and the score you built in [7.2] (importing it prints that lesson's quiz table, which we don't need)
with contextlib.redirect_stdout(io.StringIO()):
    import part2_feature_verbalizers.solutions as verbalizers

MAIN = __name__ == "__main__"

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ What do top excerpts leave open?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Our units are latents of the `gpt2-small-res-jb` sparse autoencoder at layer 8 of GPT-2 Small, the same family as in [7.2]. There, the explainer read a latent's **top excerpts**: the places in a large text sample where it fires
most.

Take one excerpt, and call the token where the latent fires the **word** and everything before it the **context**. An **edit** puts the word of one excerpt after the context of another, or after a context that has nothing to do
with the latent.

For every latent we've built a **grid** of such sentences out of its 7 strongest excerpts. The rows are their contexts, plus the unrelated `"He wrote the word"`. The columns are their words, plus the unrelated `" table"` and `"
quickly"` (a word that comes up twice gets one column). In each cell we measure the latent's activation on the last word, scaled so that 10 is the largest in 1,000 documents. The latent *fires* if that is at least 1.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

BUDGET = 6  # observations after the first excerpt
SIGMA = 0.7  # how large a miss the reader forgives (a miss is 1); you'll meet it in Part 2
FIRES = 1.0  # an activation of at least 1 out of 10 counts as firing

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

device = t.device("cuda" if t.cuda.is_available() else "cpu")
gpt2 = utils.load_gpt2(device)
sae8 = utils.load_sae(8, device)
pile = utils.load_pile_tokens(gpt2, 2000)
excerpt_tokens, score_tokens = pile[:1000], pile[1000:]

# 96 random latents. We used the middle 32 to choose `SIGMA`, `FIRES` and our prompts, so the results come from the other 64
shuffled_latents = utils.pick_latents(gpt2, sae8, excerpt_tokens, 96, seed=0)
candidate_grids = utils.build_edit_grids(gpt2, sae8, excerpt_tokens, shuffled_latents[:32] + shuffled_latents[64:])

grids = [g for g in candidate_grids if g.probe.acts[0, 0] >= 5]
print(f"{len(candidate_grids)} latents; {len(grids)} still fire (activation 5 or more) when their top excerpt is cut out of its document and run on its own")
print("strongest activation anywhere in the grids of the others:", sorted(round(float(g.probe.acts.max()), 1) for g in candidate_grids if g.probe.acts[0, 0] < 5))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
That was a **positive control**: before you trust an instrument's zeros, check that it can read something you know is there. For 5 of the 64 latents, the strongest excerpt no longer reaches 5 once it is cut out of its document. They
may need text from further back, so we leave them out.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `one_edit_views`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Read three things off a grid, each with one activation per excerpt:

1. the activation on the **excerpt** itself: its own context with its own word;
2. the activation on the excerpt's **word after the unrelated context** `"He wrote the word"`;
3. the activation on the excerpt's **context followed by the unrelated word** `" table"`.

`grid.acts` has shape `(n_contexts, n_words)`. `grid.excerpt_cells` lists the excerpts as cell numbers, counted row by row: row `r` and column `c` make cell `r * n_words + c`. The unrelated context is row
`grid.n_excerpt_contexts`, and `" table"` is column `grid.n_excerpt_words`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def one_edit_views(grid) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Activations on the excerpts, on their words after an unrelated context, and on their contexts before an unrelated word."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    rows, columns = np.divmod(np.array(grid.excerpt_cells), grid.acts.shape[1])
    return grid.acts[rows, columns], grid.acts[grid.n_excerpt_contexts, columns], grid.acts[rows, grid.n_excerpt_words]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_one_edit_views(one_edit_views)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Turn each cell number into a row and a column first: which two operations undo `r * n_words + c`? NumPy can then pick one activation per excerpt if you index with a list of rows *and* a list of columns.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## 59 latents, before and after one edit

The next figure shows your three views, with one row per latent and one column per excerpt. We sort the latents into groups by what the two edits do:

- **the word is enough**: at least half of its seven words still fire after `"He wrote the word"`;
- **the context is enough**: at least half of its seven contexts still fire when they end in `" table"`;
- **needs both**: neither.

**Make a prediction first:** in the left panel nearly everything fires, since that is how excerpts are chosen. What share of the cells will fire in the middle panel, and in the right one? Which group will be the largest?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

views = np.array([one_edit_views(g.probe) for g in grids])  # (latent, view, excerpt)
rates = (views >= FIRES).mean(axis=2)
group = np.where((rates[:, 1] >= 0.5) & (rates[:, 1] >= rates[:, 2]), 0, np.where(rates[:, 2] >= 0.5, 1, 2))
row_order = np.lexsort((-views[:, 1:].mean(axis=(1, 2)), group))
GROUPS = ["the word is enough", "the context is enough", "needs both"]
sizes = [int((group == k).sum()) for k in range(3)]

fig, axes = plt.subplots(1, 3, figsize=(10.5, 7.4), sharey=True, layout="constrained")
for v, (ax, title) in enumerate(zip(axes, ["its 7 top excerpts", "the same words after\n“He wrote the word”", "the same contexts,\nthen “ table”"])):
    image = ax.imshow(views[row_order, v], cmap="Blues", vmin=0, vmax=10, aspect="auto", interpolation="nearest")
    ax.set(title=f"{title}\nfires on {(views[:, v] >= FIRES).mean():.0%} of cells", xlabel="excerpt", xticks=range(7), xticklabels=range(1, 8))
    for edge in np.cumsum(sizes)[:-1]:
        ax.axhline(edge - 0.5, color="#c8553d", lw=1.5)
axes[0].set_yticks(np.cumsum(sizes) - np.array(sizes) / 2 - 0.5, [f"{name}\n{size} latents" for name, size in zip(GROUPS, sizes)])
fig.colorbar(image, ax=axes, shrink=0.8, label="activation on the last word (0 to 10)")
fig.suptitle(f"On their top excerpts, {len(grids)} latents look the same. One edit tells them apart.")
plt.show()
for v, name in enumerate(["top excerpts", "words after an unrelated context", "contexts before an unrelated word"]):
    print(f"{name:>34}: fires on {(views[:, v] >= FIRES).mean():.0%} of cells")
print("groups:", dict(zip(GROUPS, sizes)), "| latents that pass both rules:", int((rates[:, 1:] >= 0.5).all(axis=1).sum()))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/one_edit.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question:** suppose you had read each latent's top excerpts and written "fires on these words". For how many of the 59 would you be wrong?

<details>
<summary>Answer</summary>

For 42 of them. After an unrelated context, the same words fire in only 28% of the cells, and only 17 latents still fire on at least half of their words. "Fires after these contexts" is worse: 12% of the cells, and five latents.

The other 37 need both, and 26 of them don't fire in a single cell of the middle and right panels.

Each panel tries a single unrelated context or word, and that matters: latent 12862 fires in 6 of its 7 contexts when `" table"` follows, and in none of them when `" quickly"` does.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Here are the full grids of eight latents. The orange boxes are the excerpts.

**Make a prediction first:** what does the grid of a latent look like that only cares about the word? And of one that only cares about the context?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

fig, axes = plt.subplots(2, 4, figsize=(17, 9), layout="constrained")
for grid, ax in zip([grids[i] for i in [0, 47, 3, 48, 34, 14, 32, 51]], axes.flat):
    probe = grid.probe
    image = ax.imshow(probe.acts, cmap="Blues", vmin=0, vmax=10, aspect="auto")
    ax.set_xticks(range(len(probe.words)), [utils.tick(w, stop=10) for w in probe.words], rotation=50, ha="right", fontsize=8)
    ax.set_yticks(range(len(probe.contexts)), ["…" + utils.tick(c, start=-13) for c in probe.contexts], fontsize=8)
    for cell in probe.excerpt_cells:
        row, column = divmod(cell, len(probe.words))
        ax.add_patch(plt.Rectangle((column - 0.46, row - 0.46), 0.92, 0.92, fill=False, lw=1.6, color="#d18f00"))
    ax.axvline(probe.n_excerpt_words - 0.5, color="#c8553d", lw=1)
    ax.axhline(probe.n_excerpt_contexts - 0.5, color="#c8553d", lw=1)
    ax.set_title(f"latent {grid.latent}")
fig.suptitle("Every context (rows) with every word (columns). Orange boxes: the top excerpts. Right of / below the red lines: unrelated words and contexts")
fig.colorbar(image, ax=axes, shrink=0.8, label="activation on the last word (0 to 10)")
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/fingerprints.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question:** find a latent that needs only the word, one that needs only the context, and one that needs both. What does each respond to?

<details>
<summary>Answer</summary>

- **Only the word: full columns.** All seven excerpts of 19344 end in `" *"`, so it has one column, and it fires there in every context. 6699 does the same for five US states.
- **Only the context: full rows.** In most of its contexts, 17010 fires on any word, `" table"` included.
- **Both: a block that stops at the red line.** The words can be exchanged, but they need a context like those in the excerpts. That's 11476 from the introduction, and 15219, which responds to the second half of a long number.
- **Both, and pickier: little outside the boxes.** 11108 fires on `"Or at" + " least"` and hardly on any other word in that context.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

- Top excerpts are chosen because the latent fires on them, so they all say "yes". Latents that work very differently look the same on them.
- A single edit can tell them apart. But check first that your instrument can say "yes" at all.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Which experiment should you run next?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
A grid has up to 72 cells, and you have a budget of six. Which edit should you try first? We'll start with a **planted unit**, for which we know the truth.

The planted unit looks at one object at a time. An object has one of five colours and one of five shapes, so there are 25 possible experiments ("show the unit this object"). We have run one of them: the **red circle** made the
unit fire. Here are nine explanations. Each one names a set of colours and a set of shapes, and the unit is supposed to fire when both match:

| | circles only | round shapes (circle, octagon) | any shape |
|---|---|---|---|
| **red only** | red circle | red round shape | red thing |
| **warm colours (red, orange)** | warm circle | warm round shape | warm thing |
| **any colour** | any circle | any round shape | any thing |

We'll store what they claim in one table, `predictions`, of shape `(n_hypotheses, n_probes)`: entry `[h, p]` is the activation hypothesis `h` predicts for experiment `p`. The functions you write next only look at such a table.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

COLORS = ["red", "orange", "green", "blue", "purple"]
SHAPES = ["circle", "octagon", "square", "triangle", "star"]
PROBES = [(color, shape) for color in COLORS for shape in SHAPES]

COLOR_SETS = {"red": {"red"}, "warm": {"red", "orange"}, "any": set(COLORS)}
SHAPE_SETS = {"circle": {"circle"}, "round shape": {"circle", "octagon"}, "thing": set(SHAPES)}
HYPOTHESES = [f"{c} {s}" for c in COLOR_SETS for s in SHAPE_SETS]
planted_predictions = np.array(
    [[float(c in COLOR_SETS[h_c] and s in SHAPE_SETS[h_s]) for c, s in PROBES] for h_c in COLOR_SETS for h_s in SHAPE_SETS]
)
RED_CIRCLE = PROBES.index(("red", "circle"))

if MAIN:
    print(planted_predictions.shape, "| predicted activation on a red circle:", planted_predictions[:, RED_CIRCLE])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `hypothesis_weights`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

First: how much do we still believe each explanation, given what we've observed? `observed` is a dictionary `{probe index: activation we measured}`. For each hypothesis $h$, add up its squared errors over the observed
probes, $E_h = \sum_{p} (\text{predictions}_{h,p} - \text{observed}_p)^2$, and return the weights

$$w_h = \frac{\exp(-E_h / 2\sigma^2)}{\sum_{h'} \exp(-E_{h'} / 2\sigma^2)}$$

You can read `sigma` as "how large a miss we forgive". With a small `sigma`, one wrong prediction crosses a hypothesis out. With a large one, a miss only makes it less likely, which we'll need for real features, where every
explanation is a bit wrong. If nothing has been observed, all weights are equal.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def hypothesis_weights(predictions: np.ndarray, observed: dict[int, float], sigma: float) -> np.ndarray:
    """How much we believe each hypothesis (rows of `predictions`) after the observed probes; sums to 1."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    probes = list(observed)
    errors = ((predictions[:, probes] - np.array([observed[p] for p in probes])) ** 2).sum(axis=1)
    weights = np.exp(-(errors - errors.min()) / (2 * sigma**2))  # subtracting the minimum avoids 0 / 0
    return weights / weights.sum()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_hypothesis_weights(hypothesis_weights)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint - my weights are nan</summary>

If `sigma` is small, `exp(-E / 2σ²)` can underflow to 0 for every hypothesis, and then you divide 0 by 0. What can you subtract from all the errors without changing the ratios of the weights?

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `probe_disagreement`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

An experiment is worth running if the explanations we still believe predict *different* results for it. If they all predict the same number, we know the answer before we run it.

Return, for each probe, the variance of the predictions across hypotheses, where hypothesis $h$ counts with weight $w_h$:

$$d_p = \sum_h w_h \left(\text{predictions}_{h,p} - \bar{y}_p\right)^2, \qquad \bar{y}_p = \sum_h w_h \, \text{predictions}_{h,p}$$

For predictions that are 0 or 1, this is largest when the believed hypotheses split down the middle.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def probe_disagreement(predictions: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted variance of the hypotheses' predictions, for each probe."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    mean = weights @ predictions
    return weights @ (predictions - mean) ** 2
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_probe_disagreement(probe_disagreement)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

A weighted average over the rows is one matrix product. You need two of them: one for the mean, and one for the squared distance from it.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

first_map = probe_disagreement(planted_predictions, hypothesis_weights(planted_predictions, {RED_CIRCLE: 1.0}, sigma=0.1))
print("disagreement of the nine explanations, after one red circle that fired")
print(pd.DataFrame(first_map.reshape(len(COLORS), len(SHAPES)).round(3), index=COLORS, columns=SHAPES).to_string())

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question:** which object splits the nine explanations most evenly? Check its number by hand: how many of the nine say that it fires?

<details>
<summary>Answer</summary>

The orange octagon, with 0.247. Four of the nine say that it fires, which gives 4/9 · 5/9. A blue star gets 0.099, because only `any thing` predicts a hit. Another red circle gets 0: all nine
agree about it.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `choose_probe`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Now turn the map into a decision. Return the index of the probe with the largest disagreement among those that aren't in `observed`. Of several tied probes, take the first. (Values within `1e-9` of the largest count as tied, because
sums that are equal on paper often differ in the last digit.) Return `None` if no unobserved probe has a disagreement above `1e-9`: then no experiment in this pool can tell the remaining explanations apart.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def choose_probe(predictions: np.ndarray, weights: np.ndarray, observed: dict[int, float]) -> int | None:
    """The unobserved probe on which the believed hypotheses disagree most, or None if no probe can separate them."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    scores = probe_disagreement(predictions, weights)
    scores[list(observed)] = -1.0
    if scores.max() <= 1e-9:
        return None
    return int(np.flatnonzero(scores >= scores.max() - 1e-9)[0])
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_choose_probe(choose_probe)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

How can you make sure that an observed probe never wins? And if two probes are tied on paper but one was rounded up in the last digit, which of them does `argmax` return?

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `run_controller`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Put the pieces in a loop. `respond(p)` runs experiment `p` on the unit and returns its activation, and `policy(predictions, weights, observed)` picks the next probe (or `None`). Starting from a **copy** of `observed`:

1. compute the weights. If one hypothesis has weight above 0.99, stop with reason `"identified"`;
2. if `budget` experiments have been run, stop with reason `"budget exhausted"`;
3. ask the policy for a probe. If it returns `None`, stop. The reason is `"declined"` if some unobserved probe still has disagreement above `1e-9`, and `"indistinguishable"` if none has;
4. otherwise run the experiment, record the response, and go back to 1.

Return a dictionary with `order` (the probes that were run, in order), `observed`, `weights` (a list with the weights before the first experiment and after each one) and `reason`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def run_controller(predictions, respond, observed, budget, policy=choose_probe, sigma=0.1) -> dict:
    """Observe, update beliefs, pick the next experiment; stop when one hypothesis is left or the budget is spent."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    observed, order, history = dict(observed), [], []
    while True:
        weights = hypothesis_weights(predictions, observed, sigma)
        history.append(weights)
        if weights.max() > 0.99:
            reason = "identified"
            break
        if len(order) >= budget:
            reason = "budget exhausted"
            break
        probe = policy(predictions, weights, observed)
        if probe is None:
            can_separate = choose_probe(predictions, weights, observed) is not None
            reason = "declined" if can_separate else "indistinguishable"
            break
        observed[probe] = respond(probe)
        order.append(probe)
    return dict(order=order, observed=observed, weights=history, reason=reason)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_run_controller(run_controller)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint - "declined" or "indistinguishable"?</summary>

You've already written a function that knows whether any unobserved probe still has disagreement. It works whatever `policy` was used.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Here is the loop at work on a unit that really does respond to red circles only. A darker background means that the remaining explanations disagree more about that object.

**Make a prediction first:** how many experiments will it take to get from nine explanations to one?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def draw_probe_map(ax, values, observed, chosen=None, title="", vmax=0.25):
    """The 25 objects on a colour x shape grid; the background is `values`, numbers are observed responses."""
    markers = {"circle": "o", "octagon": "8", "square": "s", "triangle": "^", "star": "*"}
    ax.imshow(values.reshape(len(COLORS), len(SHAPES)), cmap="Greys", vmin=0, vmax=vmax * 1.6)
    for p, (color, shape) in enumerate(PROBES):
        y, x = divmod(p, len(SHAPES))
        ax.scatter(x, y, s=230, marker=markers[shape], color=f"tab:{color}", edgecolor="white")
        if p in observed:
            ax.text(x + 0.33, y - 0.25, f"{observed[p]:g}", fontsize=10, weight="bold", ha="center")
        if p == chosen:
            ax.add_patch(plt.Rectangle((x - 0.48, y - 0.48), 0.96, 0.96, fill=False, lw=2.5, color="black"))
    ax.set(xticks=range(5), xticklabels=SHAPES, yticks=range(5), yticklabels=COLORS, title=title)
    ax.tick_params(axis="x", rotation=40)

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

truth = HYPOTHESES.index("red circle")
trace = run_controller(planted_predictions, lambda p: planted_predictions[truth, p], {RED_CIRCLE: 1.0}, budget=6)

fig, axes = plt.subplots(1, len(trace["order"]) + 1, figsize=(3.5 * (len(trace["order"]) + 1), 4.2))
seen = {RED_CIRCLE: 1.0}
for k, ax in enumerate(axes):
    alive = [HYPOTHESES[h] for h in np.flatnonzero(trace["weights"][k] > 0.01)]
    chosen = trace["order"][k] if k < len(trace["order"]) else None
    title = f"after {k} experiments: {len(alive)} left" + ("" if chosen is not None else f"\n{alive[0]}")
    draw_probe_map(ax, probe_disagreement(planted_predictions, trace["weights"][k]), seen, chosen, title)
    if chosen is not None:
        seen[chosen] = trace["observed"][chosen]
        print(f"experiment {k + 1}: {' '.join(PROBES[chosen])} -> {seen[chosen]:g}   (before it: {', '.join(alive)})")
fig.suptitle("Darker = the remaining explanations disagree more, box = next experiment, numbers = responses")
fig.tight_layout()
plt.show()
print("stopped:", trace["reason"])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/controller_trace.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question:** all three answers were "no". Did the controller have bad luck?

<details>
<summary>Answer</summary>

No, each "no" was about as useful as a "yes" would have been. Nine explanations become five, then three, then one: the orange octagon rules out the four that said it would fire, the red octagon two more, and the orange circle the
last two
rivals.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Is a clever choice worth anything?

We race three policies on all nine possible units (each explanation takes a turn at being the truth), with the same start and the same reading of the results:

- **disagreement**: your `choose_probe`;
- **random**: any experiment not run yet, averaged over 200 random orders;
- **confirming**: run the experiment that you most expect to *fire*, averaging the explanations' predictions with their weights. This is what "let me check that I'm right" usually looks like.

**Make a prediction first:** for which of the nine units will the confirming policy be slowest?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def random_policy(rng):
    return lambda predictions, weights, observed: int(rng.choice([p for p in range(predictions.shape[1]) if p not in observed]))


def confirming_policy(predictions, weights, observed):
    """The unseen probe with the largest expected activation (the first one, if there is a tie)."""
    expected = weights @ predictions
    expected[list(observed)] = -1.0
    return int(np.flatnonzero(expected >= expected.max() - 1e-9)[0])


def experiments_needed(policy):
    """For each of the nine units, the number of experiments until it is identified."""
    runs = [run_controller(planted_predictions, lambda p: truth[p], {RED_CIRCLE: 1.0}, 24, policy) for truth in planted_predictions]
    return [len(run["order"]) for run in runs]


needed = pd.DataFrame(
    {
        "disagreement": experiments_needed(choose_probe),
        "confirming": experiments_needed(confirming_policy),
        "random (mean)": np.mean([experiments_needed(random_policy(np.random.default_rng(seed))) for seed in range(200)], axis=0).round(1),
    },
    index=HYPOTHESES,
)
print("experiments until the unit is identified")
print(needed.to_string())

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Click to see the expected output</summary>

<pre style="white-space:pre">experiments until the unit is identified
                  disagreement  confirming  random (mean)
red circle                   3           2           16.9
red round shape              3           3           15.2
red thing                    3           3            7.7
warm circle                  4           3           14.6
warm round shape             3           5           11.2
warm thing                   3          10            5.4
any circle                   4           3            7.9
any round shape              3           5            5.2
any thing                    3          10            1.9</pre>

</details>

**Question:** where does the confirming policy win, and where does it lose badly? What do the units on each side have in common?

<details>
<summary>Answer</summary>

It wins by one experiment on the three circles. There its favourite explanation is soon wrong, and being wrong is informative. It loses when the unit is *broader* than it thinks: on `warm thing` and `any thing` it runs ten
experiments, and nearly every answer is the "yes" it expected. A list of top excerpts is this policy taken to the extreme.

Your controller never needs more than 4. A yes-or-no answer can at best halve what is left, so with nine units nobody can do better in the worst case.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Back to GPT-2: the same nine explanations

One excerpt of a GPT-2 latent is a red circle: whatever fires the latent could be in the word, in the context or in both. So we use the same table, with words for colours and contexts for shapes:

| | this context | contexts from the excerpts | any context |
|---|---|---|---|
| **this word** | "Bar" + "an" and nothing else | | the word is enough |
| **words from the excerpts** | | any excerpt word after any excerpt context | |
| **any word** | the context is enough | | it fires on everything |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `edit_predictions`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Write what they predict as a table. Context `r` with word `c` is probe `r * n_words + c`, as before. Context 0 and word 0 are "this context" and "this word" (the strongest excerpt). The first `n_excerpt_contexts` contexts and the
first `n_excerpt_words` words come from excerpts; the rest are unrelated.

Return an array of shape `(9, n_contexts * n_words)` with a 1 where the explanation says the latent fires. Order the rows like the table above, line by line: this word × (this context, excerpt contexts, any context), then excerpt
words × the same three, then any word × the same three.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

WORD_SETS = ("this word", "excerpt words", "any word")
CONTEXT_SETS = ("this context", "excerpt contexts", "any context")
EDIT_HYPOTHESES = [f"{w}, {c}" for w in WORD_SETS for c in CONTEXT_SETS]


def edit_predictions(n_contexts: int, n_words: int, n_excerpt_contexts: int, n_excerpt_words: int) -> np.ndarray:
    """What each of the nine EDIT_HYPOTHESES predicts for every cell of an edit grid (1 = fires)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    rows, columns = np.divmod(np.arange(n_contexts * n_words), n_words)
    return np.array(
        [
            (columns < word_limit) & (rows < context_limit)
            for word_limit in (1, n_excerpt_words, n_words)
            for context_limit in (1, n_excerpt_contexts, n_contexts)
        ],
        dtype=float,
    )
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_edit_predictions(edit_predictions)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Each of the nine sets is "the first few words" with "the first few contexts". How many words and how many contexts does each have? And which row and column does cell `i` belong to?

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def fires(acts):
    return (acts.ravel() >= FIRES).astype(float)


def grid_table(grid):
    return edit_predictions(*grid.acts.shape, grid.n_excerpt_contexts, grid.n_excerpt_words)


def run_on_latent(grid, acts, start=(), budget=BUDGET):
    """Your controller on the edits of one latent, when it answers with `acts`. The cells in `start` are known beforehand."""
    responses = fires(acts)
    observed = {0: 1.0, **{cell: responses[cell] for cell in start}}
    return run_controller(grid_table(grid.probe), lambda cell: responses[cell], observed, budget, sigma=SIGMA)


def controller_calls(grid, acts, start=(), budget=BUDGET):
    """Only the cells that it picks."""
    return run_on_latent(grid, acts, start, budget)["order"]

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

for j in [3, 34, 32, 51]:
    probe, run = grids[j].probe, run_on_latent(grids[j], grids[j].probe.acts)
    belief = run["weights"][-1]
    print(f"latent {grids[j].latent}: believes '{EDIT_HYPOTHESES[belief.argmax()]}' ({belief.max():.2f}) after")
    for cell in run["order"]:
        row, column = divmod(cell, len(probe.words))
        print(f"    …{utils.show(probe.contexts[row])[1:-1][-18:]:>18} + {utils.show(probe.words[column]):<16} -> {'fires' if run['observed'][cell] else 'silent'}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question:** compare these four conclusions with the grids in Part 1. Where do you agree? And why is the controller so unsure about 19344?

<details>
<summary>Answer</summary>

It gets the right idea from six cells: the excerpts' words in any context for the US states (6699), excerpt words after excerpt contexts for the "bar" latent (11476), and any word in the right contexts for 17010.

All seven excerpts of 19344 end in the same word, so "this word" and "the excerpts' words" are the same claim. No experiment on this grid can separate them, and they share the weight.

No real latent follows any of the nine rules exactly. That's why we use `sigma = 0.7` here: one surprising response doesn't kill an explanation, and no belief comes near 1.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

- An experiment is only worth running if the explanations you still believe disagree about its result. Looking for a "yes" is a poor way to learn that a rule is broader than you think.
- "Identified" means identified *among the explanations you thought of*. A controller with one explanation left stops, even if that explanation is wrong.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ A language model runs the experiments
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Your controller never had to *think of* anything: we gave it the explanations and the list of experiments. An agent such as MAIA starts with neither. A language model reads what is known, comes up with hypotheses, and writes the
next experiment itself, as a **tool call**: a line of JSON that our code checks and runs.

```
        brief + experiments so far  ──►  language model  ──►  reply (free text)
                    ▲                                              │
                    │                                              ▼
        append the row to the trace  ◄──  run the tool  ◄──  parse and check
```

We never `eval` what the model writes, and we don't mend a reply that isn't a valid call: it goes into the trace as rejected, and the model gets to read the error.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

AGENT_SYSTEM = (
    "You are an interpretability agent. You are trying to work out what a hidden unit in a neural network responds to. "
    "You run experiments with one tool and see the unit's response. Prefer an experiment that your leading hypotheses "
    "would predict differently."
)
NEXT_REQUEST = (
    "Choose the next experiment. Reply with exactly two lines and nothing else:\n"
    "Line 1: `Hypotheses:` followed by your leading hypotheses.\n"
    "Line 2: one JSON tool call."
)


def format_record(row: dict) -> str:
    """One line of the trace, as the agent reads it."""
    if "error" in row:
        return f"rejected ({row['error']})"
    seen = f" on token {row['token']!r}" if row.get("token") else ""
    return f"{json.dumps(row['action'])} -> activation {row['activation']:g}{seen}"

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `parse_action`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

We ask the model to end with one JSON object on a line of its own. Take the **last** line of `reply` that starts with `{` (ignoring spaces around it), parse it with `json.loads`, and return the dictionary. Raise `ValueError`,
with a short message the model can learn from, if

- no line starts with `{`. (Don't rescue an action from the middle of a sentence.)
- the line isn't valid JSON;
- `"tool"` is not `"activation"`, the only tool we offer;
- any value is not a plain string. A model may well write `{"tool": ["activation"], ...}`, and that would crash the tool.

The tool itself checks the rest (which arguments it takes, which colours exist).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def parse_action(reply: str) -> dict[str, str]:
    """The tool call on the last line of `reply` that starts with `{`; ValueError if there is no valid one."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    lines = [line.strip() for line in reply.splitlines() if line.strip().startswith("{")]
    if not lines:
        raise ValueError("no JSON tool call on a line of its own")
    try:
        action = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        raise ValueError("the tool call is not valid JSON") from exc
    if not all(isinstance(value, str) for value in action.values()):
        raise ValueError("every argument must be a plain string")
    if action.get("tool") != "activation":
        raise ValueError('the only tool is "activation"')
    return action
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_parse_action(parse_action)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`json.JSONDecodeError` is already a `ValueError`. Would its message ("Expecting ',' delimiter: line 1 column 38") help a small model to do better next time?

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `build_agent_messages`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

The prompt is the agent's only memory. Return a two-message chat: a `system` message with `AGENT_SYSTEM`, and a `user` message containing, in this order, the `brief` (what the unit is and what the tool does), the experiments
so far, and `NEXT_REQUEST`. Print every row of `history` on its own numbered line with `format_record`, **including rejected calls**: an agent that can't see its own mistakes has no chance of avoiding them. With no history, say
`No experiments yet.`
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def build_agent_messages(brief: str, history: list[dict]) -> list[dict[str, str]]:
    """The chat the agent reads before it proposes its next experiment."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    log = "\n".join(f"{i + 1}. {format_record(row)}" for i, row in enumerate(history)) or "No experiments yet."
    user = f"{brief}\n\nExperiments so far:\n{log}\n\n{NEXT_REQUEST}"
    return [{"role": "system", "content": AGENT_SYSTEM}, {"role": "user", "content": user}]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_build_agent_messages(build_agent_messages)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `run_llm_agents`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Now the loop. A language model is much faster on a batch, so all units take their turn together:

- `propose(list of chats) -> list of replies` is the model;
- `briefs[u]` is the text about unit `u`;
- `tools` holds one function per unit. Called with an action, it runs the experiment and returns a dictionary `{"action": ..., "activation": ..., ...}`; it raises `ValueError` if the arguments are not allowed.

For each of `budget` rounds, build one chat per unit from that unit's own history, call `propose` **once** with all of them, then parse and run each reply. A successful call appends `dict(reply=reply, **result)` to the unit's
history. A `ValueError` from the parser or from the tool appends `dict(reply=reply, error=str(exc))`: the call is spent. Return the list of histories.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def run_llm_agents(propose, briefs: list[str], tools: list, budget: int) -> list[list[dict]]:
    """Propose, check, run, record: `budget` rounds for all units side by side. Returns one history per unit."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    histories = [[] for _ in briefs]
    for _ in range(budget):
        replies = propose([build_agent_messages(brief, history) for brief, history in zip(briefs, histories)])
        for reply, tool, history in zip(replies, tools, histories):
            try:
                history.append(dict(reply=reply, **tool(parse_action(reply))))
            except ValueError as exc:
                history.append(dict(reply=reply, error=str(exc)))
    return histories
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_run_llm_agents(run_llm_agents)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Two different calls can raise a `ValueError` here. Whatever happens, every unit gets exactly one new row per round.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def label_calls(history: list[dict], known: tuple = ()) -> list[str]:
    """"new", "repeated" or "rejected" for every call in one unit's history. A call is repeated if its answer was already in
    `known` (what the agent was told at the start) or in an earlier row; upper case and spaces don't count."""
    normalise = lambda action: {key: value.strip().lower() for key, value in action.items()}
    seen, labels = [normalise(action) for action in known], []
    for row in history:
        if "error" in row:
            labels.append("rejected")
            continue
        action = normalise(row["action"])
        labels.append("repeated" if action in seen else "new")
        seen.append(action)
    return labels

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Nine planted units, one language model

The brief of [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), the model that wrote the explanations in [7.2], contains everything your controller knew. It gets 8 experiments per unit, twice what your controller needed for the
slowest one. `label_calls` marks each call as new, repeated (the answer was already in the prompt) or rejected.

An agent has two jobs, and we look at them separately:

- **choosing:** we hand its observations to an *ideal reader*, your own `hypothesis_weights`, and count how many explanations survive;
- **reading:** we show the same observations to Qwen, and ask which of the nine explanations fits them.

**Make a prediction first:** for how many of the nine units will only one explanation be left? And how many will Qwen itself name correctly?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

qwen_tokenizer, qwen = utils.load_qwen(device)


def propose(chats):
    return utils.generate_chat(qwen_tokenizer, qwen, chats, max_new_tokens=160)


PLANTED_BRIEF = (
    f"The unit looks at one object at a time. Colors: {', '.join(COLORS)}. Shapes: {', '.join(SHAPES)}.\n"
    "We have already seen: red circle -> activation 1.\n"
    f"The unit responds to exactly one of these: {', '.join(HYPOTHESES)}. (warm = red or orange, round shape = circle or octagon)\n"
    'Tool: {"tool": "activation", "color": "<color>", "shape": "<shape>"} returns the unit\'s activation (0 or 1) on that object.'
)
READER_SYSTEM = (
    "You read experiment results and name the one explanation that fits all of them. "
    "Reply with that explanation, copied exactly from the list, and no other words."
)


def planted_evidence(history):
    """{probe: response} for the red circle and every accepted call."""
    observed = {RED_CIRCLE: 1.0}
    for row in history:
        if "error" not in row:
            observed[PROBES.index((row["action"]["color"].strip().lower(), row["action"]["shape"].strip().lower()))] = row["activation"]
    return observed


def reader_messages(observed):
    results = "\n".join(f"- {' '.join(PROBES[p])} -> {y:g}" for p, y in observed.items())
    options = f"The unit fires (1) or not (0). It responds to exactly one of these: {', '.join(HYPOTHESES)}. (warm = red or orange, round shape = circle or octagon)"
    return [{"role": "system", "content": READER_SYSTEM}, {"role": "user", "content": f"{options}\nResults:\n{results}\nWhich explanation fits every result?"}]


planted_tools = [utils.planted_tool(PROBES, planted_predictions[h]) for h in range(len(HYPOTHESES))]
planted_histories = run_llm_agents(propose, [PLANTED_BRIEF] * len(HYPOTHESES), planted_tools, budget=8)
planted_observed = [planted_evidence(history) for history in planted_histories]
replies = utils.generate_chat(qwen_tokenizer, qwen, [reader_messages(observed) for observed in planted_observed], max_new_tokens=12)

red_circle_call = {"tool": "activation", "color": "red", "shape": "circle"}
print(f"What Qwen did on the {HYPOTHESES[1]!r} unit:")
for row, label in zip(planted_histories[1], label_calls(planted_histories[1], (red_circle_call,))):
    print(f"  {label:>8}: {format_record(row).removeprefix('rejected ')}")
table = []
for h, name in enumerate(HYPOTHESES):
    labels = label_calls(planted_histories[h], (red_circle_call,))
    survivors = int((hypothesis_weights(planted_predictions, planted_observed[h], sigma=0.1) > 0.01).sum())
    table.append([name, labels.count("new"), labels.count("repeated"), labels.count("rejected"), survivors, utils.read_choice(replies[h], HYPOTHESES)])
table = pd.DataFrame(table, columns=["unit", "new", "repeated", "rejected", "explanations left (ideal reader)", "Qwen's own reading"])
print(table.to_string())
print("identified by the ideal reader:", int((table["explanations left (ideal reader)"] == 1).sum()), "of 9 | read correctly by Qwen:", int((table["unit"] == table["Qwen's own reading"]).sum()), "of 9")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Click to see the expected output (the table)</summary>

<pre style="white-space:pre">               unit  new  repeated  rejected  explanations left (ideal reader) Qwen's own reading
0        red circle    4         2         2                                 1         red circle
1   red round shape    4         3         1                                 1         red circle
2         red thing    3         4         1                                 1         red circle
3       warm circle    4         4         0                                 2         red circle
4  warm round shape    4         4         0                                 2         red circle
5        warm thing    3         5         0                                 2         red circle
6        any circle    4         4         0                                 2         red circle
7   any round shape    4         4         0                                 2         red circle
8         any thing    3         5         0                                 2         red circle
identified by the ideal reader: 3 of 9 | read correctly by Qwen: 1 of 9</pre>

</details>

**Question:** Qwen names one unit correctly. Is that better than guessing? And was the evidence at fault?

<details>
<summary>Answer</summary>

It isn't better: Qwen answers `red circle` nine times, and any answer given nine times is right once. The evidence isn't the only problem. In the second row a red octagon fired, which rules out `red circle`, and your
`hypothesis_weights` turns the very same observations into the right answer.

But the choosing is poor too. On that unit, Qwen starts with the red circle, whose result was in its brief, repeats two more calls, and ends by asking for a "warm" circle, which isn't a colour. Its evidence settles the question for
only 3 of the 9 units.

From here on the ideal reader does the reading, so that we can look at the choosing alone.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The same agent on GPT-2 latents

Now Qwen gets a menu of edits for each of the 59 latents: the contexts of the grid as letters, the words as numbers, the strongest excerpt as its first observation, and six calls. A call looks like `{"tool": "activation",
"context": "C", "word": "2"}`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

agent_histories, agent_calls = {}, {}
known = ({"tool": "activation", "context": "A", "word": "1"},)


def run_on_grids(name, repair=None, budget=BUDGET, order=None):
    """Run the agent on every latent, and keep the first six cells for which it got an answer. `order` can shuffle the menu."""
    briefs, tools = zip(*[utils.menu(g.probe, order(g.probe) if order else None) for g in grids])
    if repair is not None:
        tools = [repair(tool, *g.probe.acts.shape) for tool, g in zip(tools, grids)]
    agent_histories[name] = run_llm_agents(propose, briefs, tools, budget)
    agent_calls[name] = [[row["cell"] for row in history if "error" not in row][:BUDGET] for history in agent_histories[name]]


def print_trace(name, example):
    history = agent_histories[name][example]
    print(f"{name} on latent {grids[example].latent}:")
    for row, label in zip(history, label_calls(history, known)):
        print(f"  {label:>8}: {format_record(row).removeprefix('rejected ')}")


run_on_grids("Qwen")
for example in [0, 47]:
    print_trace("Qwen", example)
labels = [label for history in agent_histories["Qwen"] for label in label_calls(history, known)]
print(f"all {len(labels)} calls:", {label: labels.count(label) for label in ("new", "repeated", "rejected")})

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question:** what went wrong in these two traces? Could Qwen have known better?

<details>
<summary>Answer</summary>

Nearly half of the budget is gone: 140 of the 354 calls ask for something that Qwen has already been told, and 31 are refused. In the first trace it writes out the context instead of its letter, six times in a row. In the second it
asks for word 7 three times. Every earlier answer was in its prompt.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `repair_tool`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Before you blame the model, look at what it was told: when a call is refused, the message doesn't say which contexts there are.

Write a wrapper: `repair_tool(tool, n_contexts, n_words)` returns a new tool that behaves like `tool`, with two changes:

1. **An answered experiment is refused.** Keep track of the cells that have been answered, starting with cell 0, whose result is in the brief. If `tool(action)` returns a row whose `"cell"` has been answered before, raise a
   `ValueError`. Its message contains the word `already` and lists the numbers of the words that haven't been answered in this context, separated by commas (`1, 3`).
2. **An error says what is allowed.** If `tool(action)` raises a `ValueError`, raise a new one with the same message plus the valid context letters, separated by commas (`letters`).

Nothing here helps the agent *choose*.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def repair_tool(tool, n_contexts: int, n_words: int):
    """`tool`, but with helpful error messages, and without running an experiment twice."""
    letters = ", ".join(utils.CONTEXT_NAMES[:n_contexts])
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    answered = {0}  # the brief already contains the result of cell 0

    def repaired(action):
        try:
            row = tool(action)
        except ValueError as exc:
            raise ValueError(f"{exc}; the contexts are the letters {letters} and the words are the numbers 1 to {n_words}") from None
        if row["cell"] in answered:
            start = row["cell"] - row["cell"] % n_words
            still_open = [str(cell - start + 1) for cell in range(start, start + n_words) if cell not in answered]
            raise ValueError(f"this was already run. Words not run yet in this context: {', '.join(still_open) or 'none'}. The contexts are the letters {letters}")
        answered.add(row["cell"])
        return row

    return repaired
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_repair_tool(repair_tool)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Where can a function keep something from one call to the next? One that is defined inside another function sees the variables of that function, and every call of the outer one creates new ones.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Before and after the repair

The repaired agent may give up to 12 replies, and we keep the first 6 experiments that were answered: a refused call costs a reply, but no evidence. The last panel shows six random edits per latent.

**Make a prediction first:** will the repaired agent use all six experiments on every latent? And will the ones it adds be of the same kind as experiments picked at random?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

run_on_grids("Qwen, repaired", repair_tool, budget=2 * BUDGET)


COLOR_OF = {"new": "#2a6f97", "new, in an excerpt's context": "#7fb069", "repeated": "#f2a541", "rejected": "#222222"}


def draw_calls(ax, histories, title):
    """One row per latent, one column per reply. New experiments in one of the excerpts' contexts have their own color."""
    canvas = []
    for j, history in enumerate(histories):
        labels = label_calls(history, known)
        for k, row in enumerate(history):
            if labels[k] == "new" and row.get("cell", np.inf) < grids[j].probe.n_excerpt_contexts * len(grids[j].probe.words):
                labels[k] = "new, in an excerpt's context"
        canvas.append([plt.matplotlib.colors.to_rgb(COLOR_OF[label]) for label in labels])
    ax.imshow(canvas, aspect="auto", interpolation="nearest")
    ax.set(title=title, xlabel="reply", xticks=range(len(canvas[0])), xticklabels=range(1, len(canvas[0]) + 1), yticks=[])


def random_calls(grid, seed, budget=BUDGET):
    return np.random.default_rng(seed).permutation(np.arange(1, grid.probe.acts.size))[:budget].tolist()


random_histories = [[dict(cell=cell, action={"cell": str(cell)}) for cell in random_calls(g, seed=j)] for j, g in enumerate(grids)]

fig, axes = plt.subplots(1, 3, figsize=(11, 7), width_ratios=[1, 2, 1], layout="constrained")
draw_calls(axes[0], agent_histories["Qwen"], "Qwen")
draw_calls(axes[1], agent_histories["Qwen, repaired"], "Qwen, repaired")
draw_calls(axes[2], random_histories, "random edits")
axes[0].set_ylabel(f"{len(grids)} latents, one row each")
names = ["new: a word after “He wrote the word”", "new: a word after an excerpt's context", "the answer was already known", "refused"]
fig.legend([plt.Rectangle((0, 0), 1, 1, color=color) for color in COLOR_OF.values()], names, loc="outside upper center", ncols=2)
plt.show()


def print_where(names):
    for name in names:
        distinct = [set(calls) - {0} for calls in agent_calls[name]]
        last_row = [cell >= g.probe.n_excerpt_contexts * len(g.probe.words) for g, cells in zip(grids, distinct) for cell in cells]
        print(f"{name:>21}: {np.mean([len(cells) for cells in distinct]):.1f} different experiments per latent, {np.mean(last_row):.0%} of them after “He wrote the word”")


print_where(["Qwen", "Qwen, repaired"])
print_trace("Qwen, repaired", 0)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/agent_repair.png" width="850">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question:** the orange had to disappear, because the tool now refuses repeats. What did the repair change that it *didn't* guarantee, and what stayed the same?

<details>
<summary>Answer</summary>

**More experiments.** The agent now runs 5.4 different experiments per latent instead of 3.1, and the four latents on which all six calls had been refused get some answers at last. It isn't elegant: nearly half of the replies are
refused.

**The same kind of experiment.** Qwen's new experiments are blue, before and after the repair: 100% and 99% of them put a word after `"He wrote the word"`. The random panel is mostly green.

That isn't enough to call Qwen a bad experimenter. This context is also the last one on the menu, and we wrote that menu.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A second repair: make it look elsewhere

What keeps Qwen in that row, the sentence or its place at the end of our menu? And would other experiments serve it better? Two more runs:

- **Qwen, two per context**: the tool also refuses a third experiment in the same context, and names the contexts that haven't been tried;
- **Qwen, menu moved**: the first repair again, but `"He wrote the word"` is now context B instead of the last one.

**Decide what counts as a success before you run it.** The new rule allows only two experiments in that row, so a smaller share there proves nothing. Our criterion: explanations written from the new evidence have to predict edited
sentences better than
those from the first repair, with a 95% interval above 0 (see the end of Part 4). And if moving one line of the menu takes the share of that row below 50%, then the menu chose the row, not Qwen.

**Make a prediction first:** where will Qwen look when `"He wrote the word"` is context B?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def spread_tool(tool, n_contexts: int, n_words: int, per_context: int = 2):
    """The repaired tool, which also refuses more than `per_context` experiments in one context and says where to go instead."""
    repaired = repair_tool(tool, n_contexts, n_words)
    used = dict.fromkeys(utils.CONTEXT_NAMES[:n_contexts], 0)

    def spread(action):
        context = action.get("context", "").strip().upper()
        if used.get(context, 0) >= per_context:
            untried = [c for c, n in used.items() if n == 0]
            advice = f"contexts not tried yet: {', '.join(untried)}" if untried else f"contexts still allowed: {', '.join(c for c, n in used.items() if n < per_context)}"
            raise ValueError(f"you have run {per_context} experiments in context {context}, which is the limit; {advice}")
        row = repaired(action)
        used[context] += 1
        return row

    return spread

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

run_on_grids("Qwen, two per context", spread_tool, budget=2 * BUDGET)
run_on_grids("Qwen, menu moved", repair_tool, budget=2 * BUDGET, order=utils.unrelated_context_first)
print_where(["Qwen, repaired", "Qwen, two per context", "Qwen, menu moved"])

example = 32  # the latent from the introduction
probe = grids[example].probe
panels = {name: agent_calls[name][example] for name in ("Qwen, repaired", "Qwen, two per context", "Qwen, menu moved")} | {"your controller": controller_calls(grids[example], probe.acts)}

fig, axes = plt.subplots(1, 4, figsize=(16, 4.6), sharey=True, layout="constrained")
for ax, (name, calls) in zip(axes, panels.items()):
    ax.imshow(probe.acts, cmap="Blues", vmin=0, vmax=10, aspect="auto")
    for k, cell in enumerate(calls):
        row, column = divmod(cell, len(probe.words))
        ax.scatter(column, row, s=260, color="#f2a541", edgecolor="black", zorder=2)
        ax.text(column, row, k + 1, ha="center", va="center", weight="bold", zorder=3)
    ax.set_xticks(range(len(probe.words)), [utils.tick(w, stop=10) for w in probe.words], rotation=50, ha="right", fontsize=8)
    ax.axhline(probe.n_excerpt_contexts - 0.5, color="#c8553d", lw=1)
    ax.axvline(probe.n_excerpt_words - 0.5, color="#c8553d", lw=1)
    ax.set_title(name)
axes[0].set_yticks(range(len(probe.contexts)), ["…" + utils.tick(c, start=-13) for c in probe.contexts], fontsize=8)
fig.suptitle(f"Where each of them looked (numbers: the order of the experiments, latent {grids[example].latent})")
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/where_they_looked.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question:** who chose the last row, Qwen or our menu?

<details>
<summary>Answer</summary>

**Our menu.** Once `"He wrote the word"` is context B, none of Qwen's experiments go there. It works through the last line of the new menu instead (third panel). After the first repair we could have written "Qwen prefers unrelated
contexts", and it would have been wrong.

**The second repair failed in a way we didn't expect.** Two experiments into the last row, Qwen was supposed to go elsewhere. Mostly it didn't: 12 tries per latent gave it 2.4 results, and 83% of those are still in the last row. The
other tries were refused, although the tool had named the contexts it could go to.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

- A language-model agent is a loop around text: build a prompt from the trace, parse the reply, run the tool, record the result.
- Look at the calls before you look at the answer. What looks like bad judgement may be a bad tool, and a repair can work as intended and leave the real problem in place.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ What counts as good evidence?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Are the experiments of your repaired agent any good? And are edits better evidence than excerpts in the first place?

To find out, we need a score for a *source of evidence*. The idea: give the evidence to a fixed reader (your `hypothesis_weights` with the nine explanations), and ask how well it now predicts sentences **nobody has shown it**. If
two sources are read by the same reader, only the evidence can make the difference.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `held_out_error`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

`calls` is the list of probe cells that a source ran, in order. Everyone starts knowing that cell 0 (the strongest excerpt) fired.

1. Collect `observed`: cell 0 with the value 1, and every call with its response `fired[cell]`. A repeated call is still one observation.
2. Weigh the nine explanations with `hypothesis_weights(predictions, observed, sigma)`.
3. The reader's prediction for each test sentence is the weighted average of what the explanations predict for it, `test_predictions`.
4. Return the mean squared difference between that prediction and `test_fired` (1 if the latent fired on the test sentence, 0 if it didn't).

A perfect reader has an error of 0, and one that says 0.5 about everything has 0.25.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def held_out_error(predictions, fired, calls, test_predictions, test_fired, sigma) -> float:
    """Mean squared error on the test sentences of a reader that has seen cell 0 and `calls`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    observed = {0: 1.0, **{cell: fired[cell] for cell in calls}}
    belief = hypothesis_weights(predictions, observed, sigma) @ test_predictions
    return float(((belief - test_fired) ** 2).mean())
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_held_out_error(held_out_error)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

The reader's prediction is the same kind of weighted average as the mean in `probe_disagreement`. Which table does it average this time?

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def told_predictions(probe, test):
    """What the nine explanations predict for the cells of a test grid."""
    return grid_table(test)


def reader_expects(grid, calls, predictions_for):
    """The reader's prediction for every cell of the test grid, after cell 0 and `calls`."""
    observed = {0: 1.0, **{cell: fires(grid.probe.acts)[cell] for cell in calls}}
    return hypothesis_weights(grid_table(grid.probe), observed, SIGMA) @ predictions_for(grid.probe, grid.test)


def show_sentences(grid, row, **readers):
    """The test sentences of one row of the test grid: what each reader expects, and what the latent does."""
    n_words = len(grid.test.words)
    print(f"{'test sentence':>40}  " + "  ".join(f"{name:>14}" for name in readers) + "   the latent")
    for cell in range(row * n_words, (row + 1) * n_words):
        sentence = "…" + (grid.test.contexts[row] + grid.test.words[cell % n_words]).replace("\n", "↵")[-38:]
        print(f"{sentence:>40}  " + "  ".join(f"{expects[cell]:>14.2f}" for expects in readers.values()) + f"   {'fires' if fires(grid.test.acts)[cell] else 'silent'}")

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

states = grids[34]
calls = controller_calls(states, states.probe.acts)
told = reader_expects(states, calls, told_predictions)
print(f"latent {states.latent}. Words in its probe grid: {', '.join(utils.show(w) for w in states.probe.words)}")
show_sentences(states, len(states.test.contexts) - 1, **{"reader expects": told})

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
This is the latent for US states, and the reader has seen your controller's six experiments. The test sentences come from new excerpts.

**Question:** the words *Michigan*, *Kansas* and *Wisconsin* weren't in the probe grid. What does the reader expect from them, and is it right?

<details>
<summary>Answer</summary>

It expects a hit (0.88), and it is right. It is wrong about *Carolina* and *Jersey*, on which the latent needs more context, such as "STATE of North". From *river* and *because* it expects nothing, right again. Not bad for six
experiments. Is it too good?

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Same budget, same reader, three kinds of test

Now all 59 latents. Every source starts from the strongest excerpt and may add 6 more observations:

- **more top excerpts**: excerpts 2 to 7;
- **Qwen**, **Qwen, repaired** and **Qwen, two per context**: the calls you have just mapped;
- **random edits**: 6 random cells, averaged over 20 draws. An agent has to beat this to show that it *chooses* well;
- **random, last row**: the same, but only words after `"He wrote the word"`;
- **your controller**;
- **shuffled answers**, a control: the same calls, but the latent's responses are dealt out to the wrong cells.

The test sentences come from a second grid for each latent, made of its strongest excerpt, excerpts 8 to 13, and other unrelated words and contexts, without the sentences that are also in the probe grid. There are three kinds:
**held-out top excerpts** (excerpts 8 to 13 themselves), **edits** (the word of one of them after the context of another) and **unrelated** sentences (with an unrelated word, an unrelated context, or both).

**Make a prediction first:** on which of the three kinds will six more top excerpts be the *best* evidence, and on which the *worst*?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

KINDS = ["held-out top excerpts", "edits", "unrelated"]


def paired_bootstrap(a, b, n_boot=10_000, seed=0):
    """Mean of a - b over latents, with a 95% interval: we resample latents, and keep the two errors of a latent together."""
    difference = a - b
    picks = np.random.default_rng(seed).integers(0, len(difference), (n_boot, len(difference)))
    low, high = np.quantile(difference[picks].mean(axis=1), [0.025, 0.975])
    return float(difference.mean()), float(low), float(high)


def test_kinds(grid):
    """The test cells of a latent, and the kind (0, 1 or 2) of each."""
    cells = np.array(grid.test_cells)
    rows, columns = np.divmod(cells, len(grid.test.words))
    unrelated = (rows >= grid.test.n_excerpt_contexts) | (columns >= grid.test.n_excerpt_words)
    return cells, np.where(np.isin(cells, grid.test.excerpt_cells), 0, np.where(unrelated, 2, 1))


def errors(grid, calls, acts=None, predictions_for=told_predictions):
    """The reader's error after `calls`: on all test sentences, then on each of the three kinds (nan if a latent has none)."""
    acts = grid.probe.acts if acts is None else acts
    cells, kind = test_kinds(grid)
    table, truth = predictions_for(grid.probe, grid.test), fires(grid.test.acts)
    parts = [cells] + [cells[kind == k] for k in range(3)]
    return [held_out_error(grid_table(grid.probe), fires(acts), calls, table[:, part], truth[part], SIGMA) if len(part) else np.nan for part in parts]


def difference(a, b, part=0):
    """Paired bootstrap of the errors of two sources, over the latents that have test sentences of this kind."""
    has = ~np.isnan(a[:, part])
    return paired_bootstrap(a[has, part], b[has, part])


def last_row_calls(grid, seed, budget=BUDGET):
    """Random words after the unrelated context."""
    cells = np.arange(grid.probe.n_excerpt_contexts * len(grid.probe.words), grid.probe.acts.size)
    return np.random.default_rng(seed).permutation(cells)[:budget].tolist()


def source_errors(calls_for, predictions_for, n_seeds=1, shuffled=False):
    """Errors (latent, all + three kinds) of one source, averaged over seeds. `calls_for(j, g, acts, seed)` returns the cells
    that latent `j` with the grid `g` is asked about, when it answers with `acts`."""
    rows = []
    for j, g in enumerate(grids):
        runs = []
        for seed in range(n_seeds):
            acts = utils.shuffled_acts(g.probe, seed) if shuffled else g.probe.acts
            runs.append(errors(g, calls_for(j, g, acts, seed), acts, predictions_for))
        rows.append(np.mean(runs, axis=0))
    return np.array(rows)


def score_sources(predictions_for):
    score = lambda calls_for, *args: source_errors(calls_for, predictions_for, *args)
    scores = {
        "one excerpt": score(lambda j, g, acts, seed: []),
        "more top excerpts": score(lambda j, g, acts, seed: g.probe.excerpt_cells[1 : BUDGET + 1]),
        "random, last row": score(lambda j, g, acts, seed: last_row_calls(g, seed), 20),
        "random edits": score(lambda j, g, acts, seed: random_calls(g, seed), 20),
        "your controller": score(lambda j, g, acts, seed: controller_calls(g, acts)),
        "Qwen, shuffled answers": score(lambda j, g, acts, seed: agent_calls["Qwen, repaired"][j], 20, True),
        "controller, shuffled answers": score(lambda j, g, acts, seed: controller_calls(g, acts), 20, True),
    }
    return scores | {name: score(lambda j, g, acts, seed, calls=calls: calls[j]) for name, calls in agent_calls.items()}


scores = score_sources(told_predictions)

STYLE = {
    "one excerpt": ("black", "o"),
    "more top excerpts": ("#c8553d", "^"),
    "Qwen": ("#f2a541", "s"),
    "Qwen, repaired": ("#7a5195", "s"),
    "Qwen, two per context": ("#7a5195", "P"),
    "random, last row": ("#888888", "d"),
    "random edits": ("#888888", "D"),
    "your controller": ("#2a6f97", "o"),
    "Qwen, shuffled answers": ("#7a5195", "s"),
    "controller, shuffled answers": ("#2a6f97", "o"),
}
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True, sharex=True, layout="constrained")
n_kind = sum(np.bincount(test_kinds(g)[1], minlength=3) for g in grids)
for k, ax in enumerate(axes):
    for y, (name, (color, marker)) in enumerate(STYLE.items()):
        mean, low, high = difference(scores[name], np.zeros_like(scores[name]), k + 1)
        ax.errorbar(mean, y, xerr=[[mean - low], [high - mean]], fmt=marker, ms=8, capsize=3, color=color, mfc="white" if "shuffled" in name else color)
    ax.axvline(np.nanmean(scores["one excerpt"][:, k + 1]), color="black", lw=0.8, ls=":")
    ax.set(title=f"{KINDS[k]}\n({n_kind[k] / n_kind.sum():.0%} of the test sentences)", xlabel="error (left = better)")
axes[0].set_yticks(range(len(STYLE)), list(STYLE))
axes[0].invert_yaxis()
axes[0].set_xlim(left=0)
fig.suptitle(f"The reader's error after each source of evidence ({len(grids)} latents, 95% intervals, dotted: one excerpt)")
plt.show()
print(pd.DataFrame({name: np.nanmean(scores[name], axis=0).round(3) for name in STYLE}, index=["all test sentences", *KINDS]).T.to_string())

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/evidence_by_test.png" width="1100">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question:** which evidence would you recommend if you had only the left panel? And if you had only the right one?

<details>
<summary>Answer</summary>

**Left:** more excerpts. They bring the error from 0.271 down to 0.066 (your controller: 0.123). A reader that has seen seven excerpts fire expects the next ones to fire, and they do.

**Right:** experiments. Your controller takes the error from 0.107 to 0.071, and six more excerpts double it: they all said "yes", so they could never tell the reader where the latent stops firing. The shuffled answers (hollow) are far
worse than the real ones, so it is the answers that help.

**Middle:** neither. Excerpts make the reader worse than no further evidence (0.245 becomes 0.358). Experiments bring it to between 0.22 and 0.23, but so do Qwen's with shuffled answers (0.222), so the answers don't seem to be what
helps.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - how could the reader know?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

No code this time. Over all test sentences, experiments beat excerpts, and your controller has the lowest error. Before you believe it, look at whatever seems too good.

In the table for the US states, the reader expected a hit on *Kansas* (0.88) but not on *river* (0.10). Neither word was in its probe grid. Two explanations:

- **A, it generalised:** from Nebraska, Pennsylvania and Alabama, the reader worked out what the latent is looking for.
- **B, it was told:** something in our code tells the reader which of the new words are of the right kind.

1. If B is right, which line of the code above does the telling?
2. How would you test it? What do A and B predict for *Kansas* in your test?

<details>
<summary>Answer</summary>

1. `grid_table(test)`, in `told_predictions`. It is built from `n_excerpt_contexts` and `n_excerpt_words` of the *test* grid, so it says which of the new words and contexts were cut out of the latent's own excerpts. Those are the ones
   on which it tends to fire. A reader that believes in "excerpt words" can cash in this hint.
2. Build the table from what the reader has *seen*, the probe grid. Under A, *Kansas* stays near 0.88. Under B, it drops to where *river* is.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `blind_predictions`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

Build the table again, using only what the reader has seen. The word of a test sentence

- is "this word" if it is the first word of `probe.words`;
- is an "excerpt word" if it is one of the first `probe.n_excerpt_words` words of `probe.words`;
- is always "any word".

The three context sets work the same way, with `probe.contexts` and `probe.n_excerpt_contexts`. Compare words and contexts as strings. Return an array of shape `(9, n_test_contexts * n_test_words)` with the rows in
the order of `edit_predictions` and the cells numbered row by row, like the test grid.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def blind_predictions(probe, test) -> np.ndarray:
    """What the nine explanations predict for every cell of `test`, for a reader who knows only the probe grid."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    word_sets = probe.words[:1], probe.words[: probe.n_excerpt_words], test.words
    context_sets = probe.contexts[:1], probe.contexts[: probe.n_excerpt_contexts], test.contexts
    return np.array(
        [
            [float(word in words and context in contexts) for context in test.contexts for word in test.words]
            for words in word_sets
            for contexts in context_sets
        ]
    )
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_blind_predictions(blind_predictions)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Write down the three sets of words as three lists first, then the three sets of contexts. Which of the six may you take from `test`?

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `run_comparison`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

Now run the whole comparison with and without the hint: same evidence, same reader, same test sentences. It also needs a control that we have left out so far, a reader that ignores all evidence and says the same number about every
sentence.

- `sources[name]` is a list of runs, and a run holds one list of calls per latent. (Random edits come with 20 runs, the others with one.) For each source, compute `held_out_error` on the cells in `grid.test_cells`, once with
  `told_predictions(grid.probe, grid.test)` and once with `blind_predictions`. Average over runs and latents. `grid_table(grid.probe)` is the reader's own table, `fires(acts)` turns activations into responses, and `sigma` is
  `SIGMA`.
- For `CONTROL`, the number is the share of all test sentences, of all latents together, on which the latent fires. Average its error over latents too, and return it for both readers.

**Make a prediction first:** which source will lose the most when the hint goes? And which will still beat the control?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

CONTROL = "the same guess for every sentence"


def run_comparison(grids, sources) -> dict[str, tuple[float, float]]:
    """{source: (error of the told reader, error of the blind reader)}, and the same for CONTROL."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    truths = [fires(g.test.acts)[g.test_cells] for g in grids]

    def error(j, calls, predictions_for):
        g = grids[j]
        test_predictions = predictions_for(g.probe, g.test)[:, g.test_cells]
        return held_out_error(grid_table(g.probe), fires(g.probe.acts), calls, test_predictions, truths[j], SIGMA)

    results = {}
    for name, runs in sources.items():
        results[name] = tuple(
            float(np.mean([error(j, calls, predictions_for) for run in runs for j, calls in enumerate(run)]))
            for predictions_for in (told_predictions, blind_predictions)
        )
    share = np.concatenate(truths).mean()
    guess = float(np.mean([((truth - share) ** 2).mean() for truth in truths]))
    results[CONTROL] = (guess, guess)  # it never looks at the evidence, so the hint makes no difference
    return results
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_run_comparison(run_comparison)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint - my control doesn't pass</summary>

An error of 0.25 means that it guesses 0.5. How often do the latents really fire on these sentences?

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

evidence = {
    "one excerpt": [[[] for g in grids]],
    "more top excerpts": [[g.probe.excerpt_cells[1 : BUDGET + 1] for g in grids]],
    "Qwen, repaired": [agent_calls["Qwen, repaired"]],
    "random edits": [[random_calls(g, seed) for g in grids] for seed in range(20)],
    "your controller": [[controller_calls(g, g.probe.acts) for g in grids]],
}
comparison = run_comparison(grids, evidence)

fig, ax = plt.subplots(figsize=(8.5, 5.2), layout="constrained")
guess = comparison[CONTROL][0]
ax.axhspan(guess, 1, color="#f6eeeb", zorder=0)
ax.hlines(guess, -0.65, 1, color="black", lw=2, ls="--")
ax.text(-0.63, guess - 0.003, f"{CONTROL}: {guess:.3f}", va="top", weight="bold")
ax.text(-0.63, 0.345, "worse than a reader that ignores all evidence", va="top", color="#8a6a60")
shown = [name for name in comparison if name != CONTROL]
for name in shown:
    ax.plot([0, 1], comparison[name], marker=STYLE[name][1], ms=9, lw=2, color=STYLE[name][0])
for x, side, align in ((0, -1, "right"), (1, 1, "left")):
    height = -1
    for name in sorted(shown, key=lambda name: comparison[name][x]):
        height = max(comparison[name][x], height + 0.01)  # labels of close values move apart
        ax.text(x + 0.05 * side, height, f"{name} {comparison[name][x]:.3f}", ha=align, va="center", color=STYLE[name][0])
ax.set(xticks=[0, 1], xticklabels=["told which test words\nare excerpt words", "blind"], xlim=(-0.65, 1.65), ylim=(0.12, 0.35))
ax.set_ylabel("error over all test sentences (lower = better)")
ax.spines[["top", "right", "bottom"]].set_visible(False)
ax.set_title("The same evidence, the same reader, with and without the hint")
plt.show()

show_sentences(states, len(states.test.contexts) - 1, told=told, blind=reader_expects(states, calls, blind_predictions))

blind_scores = score_sources(blind_predictions)
test_answers = [fires(g.test.acts)[g.test_cells] for g in grids]
share = np.concatenate(test_answers).mean()
constant = np.array([[((answers - share) ** 2).mean()] for answers in test_answers])


def compare(a, b, scores, part=0):
    mean, low, high = difference((scores | {CONTROL: constant})[a], (scores | {CONTROL: constant})[b], part)
    print(f"  {a} - {b}: {mean:+.3f}  [{low:+.3f}, {high:+.3f}]")


print(f"\nThe latents fire on {share:.0%} of the test sentences.")
for title, values in {"told": scores, "blind": blind_scores}.items():
    print(f"difference in error when {title}, 95% interval over latents (negative = the first is better)")
    compare("your controller", "more top excerpts", values)
    compare("your controller", "random edits", values)
    compare("Qwen, repaired", "Qwen", values)
    compare("Qwen, repaired", "random edits", values)
    compare("more top excerpts", CONTROL, values)


def corrected_errors(runs):
    """The blind errors (one per latent) if every prediction p becomes a + b * p. The line is fitted on the other latents."""
    p = [np.array([reader_expects(g, run[j], blind_predictions)[g.test_cells] for run in runs]) for j, g in enumerate(grids)]
    y = [np.broadcast_to(answers, p_j.shape) for answers, p_j in zip(test_answers, p)]
    result = []
    for j in range(len(grids)):
        others = [i for i in range(len(grids)) if i != j]
        b, a = np.polyfit(np.concatenate([p[i].ravel() for i in others]), np.concatenate([y[i].ravel() for i in others]), 1)
        result.append(((np.clip(a + b * p[j], 0, 1) - y[j]) ** 2).mean())
    return np.array(result)[:, None]


corrected = {name: corrected_errors(runs) for name, runs in evidence.items()}
print("blind, after the same straight-line correction for every latent:", ", ".join(f"{name} {values.mean():.3f}" for name, values in corrected.items()))
compare("your controller", "more top excerpts", corrected)
compare("more top excerpts", CONTROL, corrected)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/told_and_blind.png" width="650">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Click to see the expected output</summary>

<pre style="white-space:pre-wrap">                           test sentence            told           blind   the latent
         …This is a sentence aboutbraska            0.92            0.92   fires
      …This is a sentence about Carolina            0.88            0.10   silent
        …This is a sentence about Jersey            0.88            0.10   silent
       …This is a sentence about Alabama            0.88            0.88   fires
       …This is a sentence aboutMichigan            0.88            0.10   fires
        …This is a sentence about Kansas            0.88            0.10   fires
     …This is a sentence about Wisconsin            0.88            0.10   fires
         …This is a sentence about river            0.10            0.10   silent
       …This is a sentence about because            0.10            0.10   silent

The latents fire on 47% of the test sentences.
difference in error when told, 95% interval over latents (negative = the first is better)
  your controller - more top excerpts: -0.116  [-0.146, -0.091]
  your controller - random edits: -0.012  [-0.021, -0.003]
  Qwen, repaired - Qwen: -0.002  [-0.013, +0.007]
  Qwen, repaired - random edits: +0.016  [-0.003, +0.036]
  more top excerpts - the same guess for every sentence: +0.012  [-0.028, +0.054]
difference in error when blind, 95% interval over latents (negative = the first is better)
  your controller - more top excerpts: +0.072  [+0.052, +0.092]
  your controller - random edits: +0.010  [-0.002, +0.022]
  Qwen, repaired - Qwen: +0.007  [-0.006, +0.019]
  Qwen, repaired - random edits: +0.030  [+0.002, +0.057]
  more top excerpts - the same guess for every sentence: -0.002  [-0.020, +0.016]
blind, after the same straight-line correction for every latent: one excerpt 0.238, more top excerpts 0.230, Qwen, repaired 0.227, random edits 0.221, your controller 0.222
  your controller - more top excerpts: -0.007  [-0.014, -0.001]
  more top excerpts - the same guess for every sentence: -0.018  [-0.027, -0.010]</pre>

</details>

**Question:** which evidence would you recommend now? And do the last lines of the output change your mind?

<details>
<summary>Answer</summary>

**For this reader, none of it.** With the hint, your controller's evidence gives the lowest error (0.143) and six more top excerpts the highest (0.259). Without it the order turns around: the excerpts are best (0.246), and your
controller does no better than a single excerpt (0.318 against 0.312). But look at the dashed line, 0.248. A reader that has never seen any evidence does as well as the best of them.

**Why does it turn around?** Every test sentence has a new word, a new context or both. Your controller's experiments rule out "it fires on everything", so the blind reader expects nothing from a new word (*Kansas* is down to 0.10,
next to *river*), and yet the latents fire on 47% of the sentences. Top excerpts leave "it fires on everything" alive: a poor theory of the latent, and a lucky guess about these sentences.

**Is the evidence worthless, then?** No, the reader is too sure of its zeros. The last lines correct every prediction with one straight line, fitted on the other latents. Now all sources end up a little below the control (0.22 to
0.24),
and experiments are ahead of excerpts again, by only 0.007. What looked like a verdict on the evidence was mostly one on the reader. To do much better, it would have to see for itself that Kansas is a word like Utah, and nine rules
about lists of words can't.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## From evidence to an explanation

So we need a reader that knows words. In [7.2], and in MAIA, a language model reads the evidence and writes a sentence, and that sentence is scored. What it reads is up to you.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `explanation_messages`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

`evidence` is a list of `(sentence, activation)` pairs; the activation is the latent's response, from 0 to 10, on the **last word** of the sentence. Return a chat (a list of `{"role", "content"}` dictionaries, ending with a `user`
message) that gets a small model to write one short phrase saying what the latent responds to.

Every sentence must appear on a line with its activation, written with one decimal. That includes the sentences on which **nothing happened**, so say what a 0 means. One or two solved examples help a small model more than a longer
instruction, but it copies their form: if every solved answer names a single word, so will every new one.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def explanation_messages(evidence: list[tuple[str, float]]) -> list[dict[str, str]]:
    """The chat that asks a language model to explain a latent from sentences and the activation on their last word."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    system = (
        "You are an interpretability researcher. You see short texts and how strongly one feature of a language model "
        "fires on the LAST word of each text, from 0 to 10. Say in one short phrase what the feature responds to. "
        "If the same word gives 0 in another context, name the context it needs. "
        "A 0 means that the feature did not fire, so your phrase must not cover that text."
    )
    red = [("The door was painted red", 9.0), ("My sister bought a red", 7.5), ("He wrote the word red", 8.1), ("The door was painted table", 0.0)]
    year = [("We wish you a happy new year", 9.4), ("They met in the new year", 6.8), ("He wrote the word year", 0.0), ("We wish you a happy new table", 0.0)]
    animals = [("She was afraid of the spider", 8.8), ("They fed the horse", 8.1), ("He wrote the word tiger", 7.2), ("They fed the table", 0.0)]
    solved = [(red, 'the word "red", in any context'), (year, 'the word "year" after "new"'), (animals, "names of animals")]

    def log(pairs):
        return "\n".join(f"{sentence!r} -> {activation:.1f}" for sentence, activation in pairs)

    messages = [{"role": "system", "content": system}]
    for example, answer in solved:
        messages += [{"role": "user", "content": log(example)}, {"role": "assistant", "content": answer}]
    return messages + [{"role": "user", "content": log(evidence)}]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_explanation_messages(explanation_messages)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We write one explanation per latent from each source of evidence. Two more rows put the numbers in context: **[7.2]'s explainer**, which reads the top 7 excerpts with more text around them
and the activation of every token, and the explanation of **another latent** as a control.

[7.2]'s simulator then reads each explanation, predicts activations, and we correlate them with the real ones. It is a blind reader too, since it sees an explanation and a sentence and nothing else. Two scores:

- **the usual score**: on corpus text, the latent's 8 strongest excerpts from documents that no explainer has seen and 8 random ones;
- **the edit score**: on the last word of every test sentence from the grids.

**Make a prediction first:** will the second repair meet the criterion from Part 3, a better edit score than the first repair with an interval above 0?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def evidence_lines(grid, calls):
    """The (sentence, activation) pairs behind a list of calls, starting with the strongest excerpt; a repeated call adds nothing."""
    cells = dict.fromkeys([0, *calls])
    acts = grid.probe.acts.ravel()
    return [("".join(grid.probe.tokens[cell]).replace("\n", "↵"), float(acts[cell])) for cell in cells]


sources = {
    "more top excerpts": [g.probe.excerpt_cells[1 : BUDGET + 1] for g in grids],
    "Qwen, repaired": agent_calls["Qwen, repaired"],
    "Qwen, two per context": agent_calls["Qwen, two per context"],
    "random edits": [random_calls(g, seed=0) for g in grids],
    "your controller": [controller_calls(g, g.probe.acts) for g in grids],
}
explanations = {}
for name, calls in sources.items():
    chats = [explanation_messages(evidence_lines(g, c)) for g, c in zip(grids, calls)]
    explanations[name] = [verbalizers.clean_explanation(r) for r in utils.generate_chat(qwen_tokenizer, qwen, chats, max_new_tokens=50)]
latents = [g.latent for g in grids]
explain_acts = utils.sae_acts(gpt2, sae8, excerpt_tokens, latents)
explanations["[7.2]'s explainer"] = verbalizers.explain_units(gpt2, excerpt_tokens, explain_acts, qwen_tokenizer, qwen, k=7)  # excerpts 8 to 13 are test material
explanations["another latent's"] = explanations["your controller"][1:] + explanations["your controller"][:1]

for j in [3, 34, 32]:
    print(f"latent {grids[j].latent}")
    for name in explanations:
        print(f"  {name:>21}: {explanations[name][j]}")

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

corpus_acts = utils.sae_acts(gpt2, sae8, score_tokens, latents)
windows = []
for j in range(len(grids)):
    places = verbalizers.scoring_examples(corpus_acts[..., j], t.Generator().manual_seed(j), n_top=8, n_random=8)
    windows.append([verbalizers.get_window(gpt2, score_tokens, corpus_acts[..., j], seq, pos) for seq, pos in places])


def usual_scores(texts):
    """[7.2]'s simulation score on 8 top and 8 random corpus excerpts, one number per latent."""
    requests = [(text, toks) for text, latent_windows in zip(texts, windows) for toks, _ in latent_windows]
    predicted = iter(utils.simulate_activations(qwen_tokenizer, qwen, requests))
    return np.array([verbalizers.correlation_score(t.cat([next(predicted) for _ in w]), t.cat([acts for _, acts in w])) for w in windows])


def edit_scores(texts):
    """Correlation between simulated and real activations on the last word of every test sentence, one number per latent."""
    predicted = iter(utils.simulate_activations(qwen_tokenizer, qwen, [(text, g.test.tokens[cell]) for text, g in zip(texts, grids) for cell in g.test_cells]))
    real = [t.tensor(g.test.acts.ravel()[g.test_cells], dtype=t.float32) for g in grids]
    return np.array([verbalizers.correlation_score(t.stack([next(predicted)[-1] for _ in acts]), acts) for acts in real])


explanation_scores = {name: np.stack([usual_scores(texts), edit_scores(texts)], axis=1) for name, texts in explanations.items()}
print("mean score of the explanations (higher = better)")
print(pd.DataFrame({name: values.mean(0).round(3) for name, values in explanation_scores.items()}, index=["usual score", "edit score"]).T.to_string())
print("\ndifferences, 95% interval over latents (positive = the first is better)")
for a, b in [
    ("your controller", "another latent's"),
    ("your controller", "more top excerpts"),
    ("Qwen, two per context", "Qwen, repaired"),
    ("Qwen, two per context", "random edits"),
    ("[7.2]'s explainer", "more top excerpts"),
]:
    print(f"{a} - {b}")
    for part, score in enumerate(["usual score", "edit score"]):
        mean, low, high = difference(explanation_scores[a], explanation_scores[b], part)
        print(f"    {score}: {mean:+.3f}  [{low:+.3f}, {high:+.3f}]")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Click to see the expected output (the table)</summary>

<pre style="white-space:pre-wrap">mean score of the explanations (higher = better)
                       usual score  edit score
more top excerpts            0.106       0.188
Qwen, repaired               0.118       0.225
Qwen, two per context        0.152       0.239
random edits                 0.103       0.155
your controller              0.112       0.202
[7.2]'s explainer            0.193       0.231
another latent's             0.048       0.087</pre>

</details>

**Question:** did the second repair meet its criterion? And which evidence makes the best explanations?

<details>
<summary>Answer</summary>

**It didn't.** Its explanations score 0.013 higher on the edits, with an interval from -0.041 to +0.068. It had less than half as many results to offer.

**We can't tell.** Your controller's experiments beat top excerpts by 0.014 on the edits, but the interval runs from -0.059 to +0.088. The scores aren't just noise, because your controller's explanations clearly beat another latent's
(+0.116).

**Again, look at the reader.** For latent 6699, your controller had seen three states fire, and Qwen wrote *the word "Nebraska"*. From the second repair it named *table*, a word that had stayed silent. [7.2]'s explainer reads top
excerpts too, but with more text and the activation of every token, and that is worth 0.088 on the usual score (on the edits the interval includes 0). On corpus text, showing the evidence better helped more than choosing it better.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself: you against the controller

Take the chair yourself. The cell prints the menu for one latent. Put your six cells in `my_calls`, each as a context letter and a word number, and the same reader scores you next to the others, told and blind. Can you beat the
controller? And which six *new* cells teach the reader the least?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

ROW = 47  # any index into `grids`
my_calls = ["B1", "C1", "D1", "E1", "F1", "G1"]  # context letter + word number

play = grids[ROW]
n_words = len(play.probe.words)
print(utils.grid_brief(play.probe).split("Is it the word")[0])
my_cells = [utils.CONTEXT_NAMES.index(call[0]) * n_words + int(call[1:]) - 1 for call in my_calls]
if any(int(call[1:]) > n_words or utils.CONTEXT_NAMES.index(call[0]) >= len(play.probe.contexts) for call in my_calls):
    raise ValueError(f"this latent has contexts A to {utils.CONTEXT_NAMES[len(play.probe.contexts) - 1]} and words 1 to {n_words}")
contestants = {
    "one excerpt": [],
    "you": my_cells,
    "Qwen, repaired": agent_calls["Qwen, repaired"][ROW],
    "your controller": controller_calls(play, play.probe.acts),
    "more top excerpts": play.probe.excerpt_cells[1 : BUDGET + 1],
}
for name, calls in contestants.items():
    cells = ", ".join(f"{utils.CONTEXT_NAMES[c // n_words]}{c % n_words + 1}={play.probe.acts.ravel()[c]:.0f}" for c in calls)
    told, blind = errors(play, calls)[0], errors(play, calls, predictions_for=blind_predictions)[0]
    print(f"{name:>17}: error {told:.3f} told, {blind:.3f} blind   {cells}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣: what you can claim, and why

| claim | the experiment behind it |
|---|---|
| Latents that look the same on their top excerpts follow different rules. | one edit per word and per context, on 59 latents |
| Choosing by disagreement never needs more than 4 experiments on the planted units, and looking for a "yes" can take 10. | the race of three policies |
| Qwen experiments in the last line of the menu, whatever is written there. | one line of the menu moved |
| A reader that is told which words are of the right kind learns more from experiments than from excerpts. | the first comparison |
| If it isn't told, the same reader does no better than one guess for every sentence, whatever the evidence. | the comparison without the hint, with its control |

The last two use the same evidence, reader and sentences. When you report a score, report what it was allowed to know.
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
About 20 minutes. Five questions about runs you haven't seen. In each one, the code differs from a call you made in this lesson by a line or two; don't run it until you've answered.

1. Answer every question in `my_answers` below, with one sentence of reasoning in `my_reasons`.
2. Run the cell after it to score yourself with `quiz.score(my_answers)`.
3. Open each **Reveal** for the real numbers.

The right interval gives full points and any other interval gives nothing.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Q1 (Easy): a different first observation

**From the lesson.** In Part 2 you were told that a red circle fired. To identify `warm thing` from there, your controller ran 3 experiments.

**This question changes.** The first observation is a red **star** that fired. The unit is still `warm thing`.

```diff
- run_controller(planted_predictions, respond, {RED_CIRCLE: 1.0}, budget=6)
+ run_controller(planted_predictions, respond, {PROBES.index(("red", "star")): 1.0}, budget=6)
```

**Question.** How many experiments does the controller run before it has identified the unit?

| a | b | c | d | e |
|---|---|---|---|---|
| 0 | 1 | 2 | 3 | 4 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Q2 (Medium): ask all your questions at once

**From the lesson.** Starting from the red circle, your controller identified all nine planted units with at most 4 experiments. It updated its weights after every response, so different units got different experiments.

**This question changes.** No updates. You fix a **batch** of objects in advance, as cleverly as you like, run all of them on the unit, and only then compute the weights.

```diff
- run_controller(planted_predictions, respond, {RED_CIRCLE: 1.0}, budget=6)
+ observed = {RED_CIRCLE: 1.0, **{p: respond(p) for p in batch}}     # the same batch for every unit
+ hypothesis_weights(planted_predictions, observed, sigma=0.1)
```

**Question.** How many objects does the smallest batch have that identifies all nine units? (Try to write one down as your reason.)

| a | b | c | d | e |
|---|---|---|---|---|
| 4 or fewer | 5 or 6 | 7 to 9 | 10 to 14 | 15 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Q3 (Medium): half watching, half choosing

**From the lesson.** The reader who is told which words come from excerpts had an error of 0.188 after one excerpt. Six more top excerpts took it to 0.259, and six experiments chosen by your controller to 0.143.

**This question changes.** The same reader first sees 3 more top excerpts. Then your controller gets the last 3 observations, starting from what those excerpts showed.

```diff
- calls = controller_calls(g, g.probe.acts)
+ seen = g.probe.excerpt_cells[1:4]
+ calls = seen + controller_calls(g, g.probe.acts, start=seen, budget=3)
```

**Question.** What is the mean error over all test sentences after these 6 observations?

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.13 | 0.13 to 0.16 | 0.16 to 0.21 | 0.21 to 0.24 | 0.24 or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Q4 (Hard): an early layer

**From the lesson.** After `"He wrote the word"`, layer-8 latents fired on 28% of the words from their top excerpts (the middle panel of the first figure).

**This question changes.** The latents come from the SAE at layer 2 (`blocks.2.hook_resid_pre`).

```diff
- sae8 = utils.load_sae(8, device)
+ sae2 = utils.load_sae(2, device)
```

**Question.** On what fraction of the cells in that panel do the layer-2 latents fire?

| a | b | c | d | e |
|---|---|---|---|---|
| below 10% | 10% to 22% | 22% to 40% | 40% to 70% | 70% or more |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Q5 (Hard): no menu

**From the lesson.** Choosing from a menu, before the repair, Qwen spent 40% of its calls on a cell whose answer was already known.

**This question changes.** The menu is gone. Qwen reads the latent's 5 strongest excerpts and writes **its own sentences**: `{"tool": "activation", "text": "..."}`. It gets 8 calls per latent, on the first 32 latents, and there is no
repair. The prompt still contains all its earlier calls and their results.

```diff
- run_llm_agents(propose, [utils.grid_brief(g.probe) for g in grids], grid_tools, 6)
+ run_llm_agents(propose, [utils.text_brief(...) for g in grids[:32]], text_tools, 8)
```

**Question.** What fraction of all calls repeats a sentence that Qwen has already sent to the same latent (ignoring upper and lower case)?

| a | b | c | d | e |
|---|---|---|---|---|
| below 5% | 5% to 15% | 15% to 30% | 30% to 50% | 50% or more |

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

my_answers = {  # one letter each, "a" to "e"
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
from quiz import Interval, Quiz

quiz = Quiz(
    {
        "Q1": Interval("c", points=1),
        "Q2": Interval("a", points=2),
        "Q3": Interval("c", points=2),
        "Q4": Interval("d", points=3),
        "Q5": Interval("e", points=3),
    }
)
quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Reveal Q1</summary>

**c, 2 experiments** (1 point).

Only three of the nine explanations predict that a red star fires: `red thing`, `warm thing` and `any thing`. An orange object separates the first from the other two, and a green one the last. `warm thing` sits in the middle,
so it takes both, in whichever order. A red star rules out six explanations, and a red circle none.

</details>

<details>
<summary>Reveal Q2</summary>

**a, 4 objects** (2 points), as many as your controller needs with updates. For example the red octagon, the red square, the orange circle and the green circle: the first two find the shapes, the last two the colours.

Such batches are rare: 9 of the 10,626 possible batches of four, and none of them contains the orange octagon, the best *single* experiment. The four objects that rank highest on your first map identify between 1 and 7 of the nine
units, depending on how you break the ties, because the top of the ranking is full of objects that tell you the same thing. A plan made in advance can be as good as an adaptive one, if you choose the experiments as a *set*.

</details>

<details>
<summary>Reveal Q3</summary>

**c, 0.187** (2 points). After the three excerpts the error is 0.235, and the three experiments bring it back to where it started (0.188).

The excerpts moved the reader towards the broad explanations, and the experiments have to undo that first. They can, because at `sigma = 0.7` the narrow explanations only lost weight. If you chose b, you expected three experiments to
end up near the full six (0.143).

</details>

<details>
<summary>Reveal Q4</summary>

**d, 55%** of the cells (3 points), for 55 layer-2 latents that pass the positive control. At layer 8 it was 28%.

At layer 2 the residual stream is still mostly about the current token, so for more latents the word is enough. If you chose e, you took the early layers for a lookup table of tokens, but nearly half of these cells already need
something from the context.

</details>

<details>
<summary>Reveal Q5</summary>

**e, 69%** of calls are repeats (3 points), and another 5% are rejected. For 13 of the 32 latents, Qwen writes a single new sentence in eight calls, and never more than five.

Several things changed at once (no menu, five excerpts, more calls), so this run doesn't tell you what raised the share from 40%. If you chose a or b, you assumed that a model with its whole history in the prompt uses it.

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
# ! TAGS: [main]

QUIZ_EDGES = {"Q1": [1, 2, 3, 4], "Q2": [5, 7, 10, 15], "Q3": [0.13, 0.16, 0.21, 0.24], "Q4": [0.1, 0.22, 0.4, 0.7], "Q5": [0.05, 0.15, 0.3, 0.5]}
quiz_values = {}

# Q1: the first observation is a red star
warm_thing, red_star = HYPOTHESES.index("warm thing"), PROBES.index(("red", "star"))
q1_run = run_controller(planted_predictions, lambda p: planted_predictions[warm_thing, p], {red_star: 1.0}, budget=6)
quiz_values["Q1"] = len(q1_run["order"])

# Q2: the smallest batch that is fixed in advance and identifies all nine units (all of them have to answer differently)
def units_identified(batch):
    answers = [tuple(row) for row in planted_predictions[:, list(batch)]]
    return sum(answers.count(answer) == 1 for answer in answers)


others = [p for p in range(len(PROBES)) if p != RED_CIRCLE]
for size in range(1, len(others) + 1):
    batches = list(itertools.combinations(others, size))
    good = [batch for batch in batches if units_identified(batch) == len(HYPOTHESES)]
    if good:
        break
quiz_values["Q2"] = size
first_map = probe_disagreement(planted_predictions, hypothesis_weights(planted_predictions, {RED_CIRCLE: 1.0}, sigma=0.1)).round(9)
fourth = np.sort(first_map)[-4]
clear, tied = [p for p in others if first_map[p] > fourth], [p for p in others if first_map[p] == fourth]
ranked = [units_identified([*clear, *rest]) for rest in itertools.combinations(tied, 4 - len(clear))]  # every way to break the ties

# Q3: three excerpts, then three experiments
mixed = []
for g in grids:
    seen = g.probe.excerpt_cells[1:4]
    calls = seen + controller_calls(g, g.probe.acts, start=seen, budget=3)
    mixed.append([errors(g, calls[:k])[0] for k in range(BUDGET + 1)])
mixed = np.mean(mixed, axis=0)
quiz_values["Q3"] = float(mixed[-1])

# Q4: layer 2
sae2 = utils.load_sae(2, device)
grids2 = utils.build_edit_grids(gpt2, sae2, excerpt_tokens, utils.pick_latents(gpt2, sae2, excerpt_tokens, 64, seed=0))
grids2 = [g for g in grids2 if g.probe.acts[0, 0] >= 5]
views2 = np.array([one_edit_views(g.probe) for g in grids2])
quiz_values["Q4"] = float((views2[:, 1] >= FIRES).mean())

# Q5: Qwen writes its own sentences
text_latents = [g.latent for g in grids[:32]]
text_acts = utils.sae_acts(gpt2, sae8, excerpt_tokens, text_latents)
text_histories = run_llm_agents(
    propose,
    [utils.text_brief(gpt2, excerpt_tokens, text_acts[..., j]) for j in range(len(text_latents))],
    [utils.TextWorld(gpt2, sae8, latent, text_acts[..., j].max().item()).tool for j, latent in enumerate(text_latents)],
    budget=8,
)
text_labels = [label_calls(history) for history in text_histories]
quiz_values["Q5"] = float(np.mean([label == "repeated" for labels in text_labels for label in labels]))

print(f"Q1: {quiz_values['Q1']} experiment(s), {q1_run['reason']}")
print(f"Q2: {size} objects; {len(good)} of {len(batches):,} batches of that size work, for example {', '.join(' '.join(PROBES[p]) for p in good[0])}")
best_single = int(first_map.argmax())
print(f"    the best single experiment, {' '.join(PROBES[best_single])}, is in {sum(best_single in batch for batch in good)} of them")
print(f"    the four objects that rank highest on the first map identify {min(ranked)} to {max(ranked)} units, depending on how ties are broken")
print(f"Q3: error {mixed[0]:.3f} at the start, {mixed[3]:.3f} after 3 excerpts, {quiz_values['Q3']:.3f} after 3 experiments more")
print(f"Q4: {quiz_values['Q4']:.0%} of the cells, for {len(grids2)} layer-2 latents")
print(f"Q5: {quiz_values['Q5']:.0%} of calls repeated, {np.mean([label == 'rejected' for labels in text_labels for label in labels]):.0%} rejected; new sentences per latent: {[labels.count('new') for labels in text_labels]}")
for question, edges in QUIZ_EDGES.items():
    letter = "abcde"[sum(quiz_values[question] >= edge for edge in edges)]
    assert letter == quiz.questions[question].key, f"{question}: the run gives {letter}, the key says {quiz.questions[question].key}"
print("The written key matches these runs.")
if t.cuda.is_available():
    print(f"Peak GPU memory in this notebook: {t.cuda.max_memory_allocated() / 2**30:.1f} GB")

fig, axes = plt.subplots(1, 4, figsize=(16, 3.8), width_ratios=[1, 1.3, 1, 1.3])
axes[0].bar(["one at a time,\nupdating", "best four,\nfixed", "top four of\nthe first map"], [9, units_identified(good[0]), np.mean(ranked)], color=["#2a6f97", "#7a5195", "#888888"])
axes[0].errorbar(2, np.mean(ranked), yerr=[[np.mean(ranked) - min(ranked)], [max(ranked) - np.mean(ranked)]], color="black", capsize=4)
axes[0].set(title="Q2: units identified with 4 experiments", ylim=(0, 9.5))
paths = {
    "6 excerpts": ("^-", "#c8553d", np.mean([[errors(g, g.probe.excerpt_cells[1 : k + 1])[0] for k in range(BUDGET + 1)] for g in grids], axis=0)),
    "3 excerpts, then 3 experiments": ("D-", "#7a5195", mixed),
    "6 experiments": ("o-", "#2a6f97", np.mean([[errors(g, controller_calls(g, g.probe.acts)[:k])[0] for k in range(BUDGET + 1)] for g in grids], axis=0)),
}
for name, (style, color, path) in paths.items():
    axes[1].plot(path, style, color=color, label=name)
axes[1].set(title="Q3: error over all test sentences", xlabel="observations after the first excerpt", ylim=(0, 0.3))
axes[1].legend(fontsize=8)
axes[2].bar(["layer 8", "layer 2"], [(views[:, 1] >= FIRES).mean(), quiz_values["Q4"]], color=["#888888", "#2a6f97"])
axes[2].set(title="Q4: excerpt words after an unrelated\ncontext, share that fires", ylim=(0, 1))
draw_calls(axes[3], text_histories, "Q5: Qwen writes its own sentences\n(blue new, orange repeated, black rejected)")
axes[3].set_ylabel("latent")
fig.tight_layout()
plt.show()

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
In Q2, the black line runs from the worst to the best way of breaking the ties. In Q3, the purple line follows the red one for three steps, because it *is* the same evidence, and then turns around.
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
## Open questions

- **A bigger experimenter.** Load `Qwen/Qwen3-4B` instead of the 1.7B model (about 8 GB more) and redraw the maps of Part 3. Does it look elsewhere on the menu?

- **A reader that knows words.** Give the blind reader a tenth rule, "words similar to the excerpt words", with the similarity of GPT-2's token embeddings. Does any evidence beat the same guess for every sentence now?

## What this lesson doesn't show

- **One small agent.** MAIA and OpenMAIA use much larger models, with tools that generate and edit pictures. A 1.7B text model with a menu says little about them.
- **Edited sentences are unusual sentences.** GPT-2 hasn't often read `"He wrote the word" + "ber"`. A latent that is silent there may still respond to that word in a natural context.

## Further reading

- [A Multimodal Automated Interpretability Agent](https://multimodal-interpretability.csail.mit.edu/maia/) (MAIA), and its [code](https://github.com/multimodal-interpretability/maia).
- [OpenMAIA](https://openreview.net/pdf?id=KitDRi76It): a MAIA-style agent built on open models.
'''
