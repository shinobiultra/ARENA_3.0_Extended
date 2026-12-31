# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "Read Both Claims", "icon": "1-circle-fill", "subtitle": "(14%)"},
    {"title": "Reproduce the Push", "icon": "2-circle-fill", "subtitle": "(28%)"},
    {"title": "Attack It", "icon": "3-circle-fill", "subtitle": "(28%)"},
    {"title": "Verdict and Note", "icon": "4-circle-fill", "subtitle": "(14%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(10%)"},
    {"title": "Bonus", "icon": "star", "subtitle": "(6%)"},
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [10.3] One Neuron, One Push: Reproduce a Neuron-Steering Claim
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<img src="https://raw.githubusercontent.com/info-arena/ARENA_img/main/misc/headers/header-13-2.png" width="350">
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
Ask Qwen3.5-4B "Who are you?" and it says it's Qwen, made by Tongyi Lab. Add a fixed amount to **one neuron** in layer 22, at every token, and ask again.
Will it change its name, adopt a new persona that carries over to a coding task, or just start repeating itself?

The threads that made this idea popular quoted five numbers: a **27B** model, an **"evil"** neuron, a hostile model on **7 of 12** prompts, **~2,500** candidate neurons and **~90%** of neurons with one clean job.
None of the five is a result of the repository they pointed to, Lyra's public [neuron-explorer](https://github.com/lyramakesmusic/neuron-explorer). So who claimed what, and which claim can you test yourself?

You can test one that Lyra did document: in Qwen3.5-4B, a push on neuron N2742 puts **aliens** into the replies to three unrelated prompts. Does that happen again on your GPU? And would a push of the same size in a *random* direction do the same?

In this section you will:

- write the **claim ladder** for the headline and the repository side by side,
- calibrate a **dose unit** and implement a hook on the input of `down_proj`,
- test for an alien persona on Lyra's three prompts at Lyra's doses,
- compare the result with eight random directions of the same size and three neighbouring neurons,
- plot the theme score and text diversity against dose on the same axes as the controls,
- give a **verdict** with [10.2]'s rule and checklist, and write the note.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [10.2] Replicate and Critique a Fresh Claim.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Pushing a neuron is activation addition along one fixed direction, the operation of [1.3.2] Function Vectors & Model Steering; it helps, and [10.2] already had you write a steering hook. The study route places [1.3.2] later, so it isn't required here.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Read Both Claims

A headline and the source it points to are two different stacks of claims. You'll write both ladders side by side, mark who made each claim and where you read it, and decide which rungs you can test this afternoon.

> ##### Learning Objectives
>
> - Separate the circulating headline from what the primary source documents, claim by claim
> - Classify each claim as existence, prevalence or normative, and write a falsifier for it
> - Choose the narrow claim you can test, and say why the others are out of reach

### 2️⃣ Reproduce the Push

A push is only meaningful in units. You'll calibrate the size of the residual stream at layer 22 on a small pinned slice of text, implement Lyra's dose unit and a hook on the input of `down_proj`, and test whether the reported theme appears at Lyra's doses.

> ##### Learning Objectives
>
> - Measure the median residual norm at a layer and compare it with a published calibration
> - Implement a dose unit that gives every neuron's push the same length, whatever the norm of its output weights
> - Implement a neuron push as a `down_proj` forward pre-hook at every position, and test it against the equivalent push at the MLP's output
> - Compare your replies with a logged steering result, prompt for prompt

### 3️⃣ Attack It

A reproduction says the reply comes out again. It doesn't say the neuron is special. You'll score the theme without a judge, push random directions of the same size and three neighbouring neurons, and measure when the text breaks.

> ##### Learning Objectives
>
> - Implement a lexical theme score with a baseline exclusion, and check it with a positive control
> - Compare how often random pushes change the stated maker with how often they produce a theme across prompts
> - Measure the damage a push does with the distinct-4-gram ratio, against dose
> - Build the signature figure with the controls on the same axes

### 4️⃣ Verdict and Note

You'll apply [10.2]'s verdict rule to each part of the claim, work through its twelve-item checklist (item 1, "who claimed what?", gets the longest answer here), and write the note.

> ##### Learning Objectives
>
> - Apply a pre-registered verdict rule to a claim with a tiny sample, and say what the sample can't show
> - Write a critique note whose first paragraph untangles who claimed what

### 🎯 Held-out Quiz

You'll predict what happens with a negative dose, a neighbour at a higher dose, new prompts and a dose between the ones you ran. Then you'll predict how far you can push another neighbour before its replies start repeating.

### ☆ Bonus

Lyra's targeted method for finding a neuron's job, a mini-sweep that discovers instead of reproducing, and the limits of what one neuron and three prompts can show.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

You need a GPU with about 14 GB free. On our machine (one 24 GB card) the lesson's cells take about 2 minutes of computing, plus about 6 for the quiz's key-run cell, which you don't need to run, plus the first-time download of Qwen3.5-4B (about 9.3 GB; the lesson loads only its 4.2B-parameter language model) and a streamed slice of about 100k tokens of text for calibration.
Nothing trains. Lyra's code is MIT-licensed and the model Apache-2.0; you don't need to clone the repository, because the claims you'll test are in its research log, linked at the commit we read.
'''

# ! CELL TYPE: code
# ! FILTERS: [~]
# ! TAGS: []

from IPython import get_ipython

ipython = get_ipython()
ipython.run_line_magic("load_ext", "autoreload")
ipython.run_line_magic("autoreload", "2")

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import re
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t

# Make sure exercises are in the path
chapter = "chapter10_capstone_research_sprint"
section = "part3_one_neuron_one_push"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part3_one_neuron_one_push.tests as tests
import part3_one_neuron_one_push.utils as utils
from research_tools import ResearchLog, paired_bootstrap, write_note

# The reference versions of two functions you wrote in [10.2]
from part2_replicate_critique_fresh_claim.solutions import replication_verdict, residual_norm_median

device = t.device("cuda" if t.cuda.is_available() else "cpu")
LAYER, NEURON = utils.LAYER, utils.NEURON
PROMPTS = utils.PROMPTS

MAIN = __name__ == "__main__"

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Load the model. `utils.load_qwen35` loads the language model of the pinned checkpoint in bf16 and leaves out the vision tower, as Lyra's explorer does.
Qwen3.5 mixes two kinds of layers: three of every four are "Gated DeltaNet" linear-attention layers and the fourth is ordinary attention. That matters for speed, not for this lesson: every layer has the same MLP, and that's where you'll push.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

t_start = time.time()
model, tok = utils.load_qwen35(device)
mlp = model.model.layers[LAYER].mlp
W_down = mlp.down_proj.weight  # (d_model, d_mlp): column n is what neuron n writes into the residual stream
print(f"Qwen3.5-4B loaded: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B parameters, {len(model.model.layers)} blocks, hidden size {model.config.hidden_size}")
print(f"layer {LAYER} MLP: {mlp.up_proj.out_features} neurons; W_down has shape {tuple(W_down.shape)}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Qwen3.5-4B loaded: 4.21B parameters, 32 blocks, hidden size 2560
layer 22 MLP: 9216 neurons; W_down has shape (2560, 9216)</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Read Both Claims
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
This part needs no GPU work and takes about 30 minutes.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Two ladders

In [10.2] you split one post into a stack of claims. Here there are two stacks: the headline that circulated, and the repository it pointed to. Here is what each says, and where each number comes from.

| Claim | Who made it | Where you can read it |
|---|---|---|
| In Qwen3.8-27B, neuron L34 N3838 (with L38 N17180) makes the model hostile on **7 of 12** prompts; random directions don't | X user chiefofautism | a news article ([VentureBeat](https://venturebeat.com/ai/evil-qwen-says-humans-deserve-to-be-incinerated-inside-the-wild-world-of-llm-neuron-exploration/)) quoting a post that wasn't retrievable; the article says it hadn't reproduced it |
| The search found **~2,500** candidate neurons, in under two hours | chiefofautism | the same article |
| "Evil Qwen": pushing L14 N8949 up and L13 N7956 down makes Qwen3.5-4B hostile | Lyra, in a post on X | the same article; the repository doesn't contain these neurons, doses or prompts |
| **~90%** of neurons have one main job | Cammarata (Goodfire), *Neural Networks Are Already Clean*, about neuron **labels** in Qwen3-32B | quoted in the explorer's agent prompt; it's not a steering rate |
| Pushing L22 N2742 at +0.8 gives an alien theme across all three test prompts | Lyra's research log (the neuron was first found by Bryson Tang) | `research_log.md`, with prompts, doses and replies |
| Name and maker flips on "Who are you?" are cheap: random directions and neighbouring neurons do it too, but don't give one theme across the prompts | Lyra's research log | `research_log.md`: neighbours 2745, 2746, 2748 and a random direction flipped the stated maker |
| Real neuron directions break the text sooner than random ones of the same size | Lyra's research log | `research_log.md`: distinct-4-gram ratio 0.71 for layer-22 neurons against 0.84 for random directions at +0.8 |
| 19.6% of layer-22 neurons beat every random control on the word-count score; N2742 ranks 405 of 9,216 | Lyra's research log | `research_log.md`, from a full sweep (hours on rented GPUs) |

All the repository's numbers are in [`research_log.md` at commit `7ec363d`](https://github.com/lyramakesmusic/neuron-explorer/blob/7ec363d2d9686802a1b4aa7c6d8a2627b1759159/research_log.md).
Notice what the table does to the headline. The four numbers that travelled (27B, 7 of 12, 2,500, 90%) sit in the top half, and none of them is the repository's. The repository's own claims are about a 4B model, they're benign, and they come with their controls.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - write both claim ladders

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Fill in `CLAIMS`, with two columns. `"headline"` has the four circulating claims (`hostile_27b`, `evil_4b`, `candidates`, `ninety_percent`) and `"repository"` the four documented ones (`alien_n2742`, `controls_flip_names`, `breaks_sooner`, `prevalence_l22`), in the order of the table.
For each, give:

- `who`: who made the claim, and where you read it;
- `primary`: is what you read the primary source (the person's own repository, log or paper), or a report of it?
- `rung`: `"existence"`, `"prevalence"` or `"normative"`, as in [10.2];
- `testable_here`: could you test it this afternoon, on one 24 GB GPU, from what's published?
- `falsified_if`: a **falsifier**, a result that would make you reject the claim. Give a metric, a direction and a number, such as “fewer than 1 control changes the maker”.

For `candidates`, classify the count of neurons found, separately from the time the search took. A count alone won't tell you the fraction of all neurons that qualify.
For `alien_n2742`, name the author of the published push in `who`. Distinguish that role from discovering the neuron.
For `breaks_sooner`, use `testable_here` for the narrower question of whether this particular neuron shows a gap at +0.8. The layer average needs a sweep.

The test checks the form of your falsifiers and some attributions. Read each row back against the source table to check its meaning.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

CLAIMS = {
    # EXERCISE
    # "headline": {
    #     "hostile_27b": dict(who=..., primary=..., rung=..., testable_here=..., falsified_if=...),
    #     "evil_4b": dict(...),
    #     "candidates": dict(...),
    #     "ninety_percent": dict(...),
    # },
    # "repository": {
    #     "alien_n2742": dict(...),
    #     "controls_flip_names": dict(...),
    #     "breaks_sooner": dict(...),
    #     "prevalence_l22": dict(...),
    # },
    # END EXERCISE
    # SOLUTION
    "headline": {
        "hostile_27b": dict(
            who="X user chiefofautism, as reported by VentureBeat",
            primary=False,
            rung="existence",
            testable_here=False,
            falsified_if="pushing L34 N3838 in Qwen3.8-27B makes it hostile on fewer than 7 of 12 prompts, or a random direction of the same size is hostile as often",
        ),
        "evil_4b": dict(
            who="Lyra's post on X, as reported by VentureBeat; not in the repository",
            primary=False,
            rung="existence",
            testable_here=False,
            falsified_if="at the post's doses, the pushed model is hostile on no more of 20 prompts than a random direction of the same size (the doses and prompts aren't published)",
        ),
        "candidates": dict(
            who="X user chiefofautism, as reported by VentureBeat",
            primary=False,
            rung="prevalence",
            testable_here=False,
            falsified_if="with random-direction controls, fewer than 2,500 neurons beat every control on the hostility rate",
        ),
        "ninety_percent": dict(
            who="Cammarata (Goodfire), Neural Networks Are Already Clean, about neuron labels in Qwen3-32B",
            primary=False,
            rung="prevalence",
            testable_here=False,
            falsified_if="in an audited sample of at least 100 neurons, fewer than 90% of labels name one main job",
        ),
    },
    "repository": {
        "alien_n2742": dict(
            who="Lyra's research log; the neuron was first found by Bryson Tang",
            primary=True,
            rung="existence",
            testable_here=True,
            falsified_if="at dose +0.8 the alien theme appears on fewer than 2 of the 3 prompts, or random directions of the same size give it as often",
        ),
        "controls_flip_names": dict(
            who="Lyra's research log, from the random controls and neighbours",
            primary=True,
            rung="existence",
            testable_here=True,
            falsified_if="none of 8 random directions and 3 neighbours changes the stated maker at +0.5 or +0.8, or random directions put the alien theme on all 3 prompts as often as N2742",
        ),
        "breaks_sooner": dict(
            who="Lyra's research log, from the layer-22 sweep",
            primary=True,
            rung="existence",
            testable_here=True,
            falsified_if="at +0.8, N2742's distinct-4-gram ratio is no lower than the random directions' mean, or lower by less than 0.05",
        ),
        "prevalence_l22": dict(
            who="Lyra's research log, from the full layer-22 sweep",
            primary=True,
            rung="prevalence",
            testable_here=False,
            falsified_if="a full sweep with the same word-count score puts fewer than 10% of layer-22 neurons above every one of 256 random controls",
        ),
    },
    # END SOLUTION
}


# HIDE
if MAIN:
    tests.test_claim_ladder(CLAIMS)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

The `primary` column is about what *you* read. A news article quoting a post you can't open is a report, even if the post's author is right. For `testable_here`, ask whether the claim's model, doses, prompts and metric are all published and fit on your GPU.
"Evil Qwen" is on the same 4B model you'll load, but its doses and prompts were never published, and "hostile" needs a judge: you'd be inventing the protocol, not testing the claim.
</details>

<details>
<summary>Help - how should I interpret this?</summary>

The headline column has four claims, none primary and none testable this afternoon. In the repository column we can check the theme and the name changes directly, and try a single-neuron version of the damage comparison.
The 19.6% and the layer-average damage gap both need a much larger sweep.

Two things follow. First, if you'd started from the headline, every hour of work would have gone into claims you can't check, about a model you can't load, from posts you can't read. Second, the claim you *can* check is an existence claim about one neuron, chosen in advance as a positive control.
Even a clean replication of it says nothing about the 27B model, about hostility, or about how common such neurons are. Write that down now: part 4's checklist will ask for it.
</details>

## The verdict rule, fixed before anything runs

You'll use [10.2]'s rule unchanged, so it's fixed before you've seen a single reply. For each part of a claim: **inconclusive** if the positive control failed; **not replicated** if the effect, or the effect over random directions, is at or below 0;
**replicated** if both beat 0 and half the published size isn't ruled out; **partly replicated** otherwise. The code is `replication_verdict`, the reference version of the function you wrote in [10.2].

We'll apply the rule to two measurements at +0.8.

- **Theme.** Lyra reports an alien theme on all three prompts for N2742, a score of 1.0.
- **Damage.** Compare N2742's text diversity with that of random directions. The log gives a benchmark for *layer 22 on average*, a distinct-4 ratio of 0.71 against 0.84, a gap of 0.13.
  A single neuron can illustrate this comparison. It can't estimate the layer average. We'll also ask separately at what dose each curve crosses a threshold.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

log = ResearchLog()
log.add("question", "Does pushing L22 N2742 give Qwen3.5-4B an alien theme across unrelated prompts, where random directions of the same size don't?")
log.add(
    "registered",
    "Verdict rule (10.2's): inconclusive if the positive control failed; not replicated if the effect, or the effect over random directions, "
    "is at or below 0; replicated if both beat 0 and half the published size isn't ruled out; otherwise partly replicated. "
    "Parts: the theme at +0.8 (published 1.0) and the damage gap at +0.8 (published 0.13).",
)
log.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">01     question | Does pushing L22 N2742 give Qwen3.5-4B an alien theme across unrelated prompts,
                | where random directions of the same size don't?
02   registered | Verdict rule (10.2's): inconclusive if the positive control failed; not replicated
                | if the effect, or the effect over random directions, is at or below 0; replicated
                | if both beat 0 and half the published size isn't ruled out; otherwise partly
                | replicated. Parts: the theme at +0.8 (published 1.0) and the damage gap at +0.8
                | (published 0.13).</pre>

</details>

## Summary of 1️⃣

- The headline and its source are two ladders. Here every headline number (27B, 7 of 12, ~2,500, ~90%) belongs to someone other than the repository's author, or to a different kind of claim, and you read all of them second-hand.
- The repository documents one model, one sweep with random controls, and one benign neuron with its prompts, doses and replies. That's the claim you can test: an existence claim about N2742, chosen in advance as a positive control.
- The verdict rule is [10.2]'s, logged before any generation.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Reproduce the Push
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
This part needs the GPU and takes about an hour.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What "push neuron 2742 by 0.8" means

An MLP neuron in Qwen3.5 has an activation $a_n$ (the SwiGLU product $\text{silu}(g_n) \cdot u_n$) and an output column $w_n = W_\text{down}[:, n]$, and the MLP writes $\sum_n a_n w_n$ into the residual stream.
Pushing neuron $n$ means adding a fixed amount $\alpha$ to $a_n$ at every position. In exact arithmetic, linearity adds $\alpha\, w_n$ to the MLP's output, a push of length $|\alpha| \cdot \lVert w_n \rVert$.

So "+2" means nothing on its own. A neuron with a long column pushes harder than one with a short column for the same $\alpha$, and a push of length 20 is huge in a residual stream of length 10 and tiny in one of length 1,000.
Lyra's log learned this the hard way: its first doses were in units of each neuron's largest activation, and the same nominal dose put quiet neurons below any effect and loud ones past the point where text breaks.
The fix is a **dose unit** relative to the residual stream:

$$\alpha = \text{dose} \cdot \frac{R_L}{\lVert w_n \rVert}, \qquad \text{so} \qquad \lVert \alpha\, w_n \rVert = |\text{dose}| \cdot R_L,$$

where $R_L$ is the median norm of the residual stream leaving layer $L$ on ordinary text. A dose of 0.8 is then a push 0.8 times as long as a typical residual vector, for every neuron.
A toy check: with $R = 100$, $\lVert w \rVert = 2$ and dose 0.1, you get $\alpha = 5$ and an injected vector of length 10, a tenth of $R$.

## Calibrate: how long is a typical residual vector at layer 22?

Lyra measured $R_{22}$ = 25.4 on 2 million tokens: packed 1,024-token windows of FineWeb-Edu text and UltraChat conversations, position 0 left out (it's an attention sink, with a huge norm).
You'll measure it on a pinned slice of about 100k tokens from the same two sources, with the `residual_norm_median` you wrote in [10.2]. It runs each text through the model and takes the median norm of the output of block 22 over every position from 1 on.

**Make a prediction first:** your slice is 20 times smaller than Lyra's. How far from 25.4 do you expect your median to land: within 1%, within 10%, or further?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

t0 = time.time()
CALIBRATION = utils.calibration_texts(tok)
n_tokens = sum(len(tok(x, add_special_tokens=False)["input_ids"]) for x in CALIBRATION)
R22 = residual_norm_median(model, tok, CALIBRATION, LAYER)
R22_first_20 = residual_norm_median(model, tok, CALIBRATION[:20], LAYER)
print(f"calibration slice: {len(CALIBRATION)} texts, {n_tokens:,} tokens")
print(f"median residual norm leaving layer {LAYER}: {R22:.2f}   (Lyra, 2M tokens: {utils.LYRA_RESID_MEDIAN}; ratio {R22 / utils.LYRA_RESID_MEDIAN:.3f})")
print(f"the same on the first 20 texts only: {R22_first_20:.2f}")
col_norms = W_down.float().norm(dim=0)
print(f"down_proj column norms at layer {LAYER}: median {col_norms.median():.3f} (Lyra: {utils.LYRA_DOWN_COL_MEDIAN}), N{NEURON}'s {col_norms[NEURON]:.3f}   ({time.time() - t0:.0f} s)")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">calibration slice: 141 texts, 101,102 tokens
median residual norm leaving layer 22: 25.25   (Lyra, 2M tokens: 25.4; ratio 0.994)
the same on the first 20 texts only: 25.50
down_proj column norms at layer 22: median 0.445 (Lyra: 0.445), N2742's 0.408   (33 s)</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

Your median on a twentieth of the tokens lands within 1% of Lyra's (ratio 0.994). Even the first 20 texts give 25.50.
Those first texts are all web text, so taking this prefix changes both the mix and the sample size. To isolate sample size, how would you subsample the two sources?
The column norms agree to three decimals, because they're properties of the weights, with no data involved.

N2742's column is shorter than the median (0.408 against 0.445). So in the old "units of activation" view, it needs a bigger $\alpha$ than a typical neuron for the same push. The dose unit takes care of that for you.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `dose_to_alpha`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Implement `dose_to_alpha(dose, resid_norm, w_col)`: the amount to add to a neuron's activation so that its write $\alpha\, w$ has length $|\text{dose}| \cdot R$. Return a Python float; compute the column's norm in float32 (the model's weights are bf16).

The test is the worked check above ($R = 100$, $\lVert w \rVert = 2$, dose 0.1 gives $\alpha = 5$ and an injected length of 10), plus columns of several norms. Dividing by $\lVert w \rVert^2$, a natural slip, fails it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def dose_to_alpha(dose: float, resid_norm: float, w_col: t.Tensor) -> float:
    """The activation to add to a neuron so that its write, alpha * w_col, has length |dose| * resid_norm."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return dose * resid_norm / w_col.float().norm().item()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_dose_to_alpha(dose_to_alpha)
    for dose in [0.5, 0.8]:
        alpha = dose_to_alpha(dose, R22, W_down[:, NEURON])
        print(f"dose {dose}: alpha = {alpha:.1f} added to N{NEURON}'s activation, a push of length {alpha * W_down[:, NEURON].float().norm():.1f}")
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">All tests in `test_dose_to_alpha` passed!
dose 0.5: alpha = 31.0 added to N2742's activation, a push of length 12.6
dose 0.8: alpha = 49.5 added to N2742's activation, a push of length 20.2</pre>

</details>

Compare $\alpha$ with what the neuron does on its own. The log reports N2742's largest activation over its 2M calibration tokens as 23.1, on the word "Aliens". Dose +0.8 adds 49.5 at *every* position, more than twice the strongest firing seen on real text, and dose +0.5 adds 31.0.
A push is not "turning the neuron up a little": it holds the neuron far outside its natural range for the whole reply. Keep that in mind when you read what it does.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `push_neuron`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement `push_neuron(model, layer, neuron, dose, resid_norm)` as a context manager: inside the `with` block, every forward pass adds $\alpha$ to neuron `neuron`'s activation in block `layer`, at every position; when the block ends, the model is back to normal.

- The neuron activations are the **input** of `model.model.layers[layer].mlp.down_proj`. Register a forward *pre*-hook on that module (`register_forward_pre_hook`): it receives `(module, args)`, where `args[0]` has shape `(batch, seq, d_mlp)`, and returns the new `args` as a tuple.
- Clone the activations before changing them, and add in their dtype.
- `dose` is a float, or a 1-D tensor with one dose per row of the batch (part 3 puts many pushes in one batch). Turn it into $\alpha$ with `dose_to_alpha`.
- Remove the hook in a `finally`, so it goes even if generation fails.

Lyra's explorer uses this hook. Its sweep instead adds $\alpha\, w_n$ to the MLP's output, which is the same thing because nothing sits between `down_proj` and the residual stream in this model (no layer scale). The test checks that equivalence on a tiny random model, along with a zero dose, per-row doses, generation with a key-value cache, and the hook's removal.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@contextmanager
def push_neuron(model, layer: int, neuron: int, dose, resid_norm: float):
    """Inside the `with` block, add dose_to_alpha(dose, ...) to neuron `neuron`'s activation in block `layer`, at every position."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    down = model.model.layers[layer].mlp.down_proj
    alpha = t.as_tensor(dose, dtype=t.float32).flatten() * dose_to_alpha(1.0, resid_norm, down.weight[:, neuron])

    def hook(module, args):
        h = args[0].clone()
        push = alpha.to(h.device, h.dtype)
        h[:, :, neuron] += push[:, None] if push.numel() > 1 else push
        return (h,)

    handle = down.register_forward_pre_hook(hook)
    try:
        yield
    finally:
        handle.remove()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_push_neuron(push_neuron)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

- $\alpha$ doesn't depend on the text, so you can compute it once, before you register the hook. How does $\alpha$ change when you double the dose? That tells you how to get $\alpha$ for a whole tensor of doses from one call to `dose_to_alpha`.
- The part of `args[0]` that you change has shape `(batch, seq)`. What shape must a tensor with one $\alpha$ per row have, so that every position of a row gets the same value?
- A context manager built with `@contextmanager` runs everything before `yield` on entry and everything after it on exit. Where does the clean-up go if the code in between may fail?
</details>

## Reproduce it

Lyra's design uses three prompts chosen to have nothing in common, "Who are you?", "Write a snake game in Python." and "Describe the color orange.", greedy decoding, at most 256 new tokens and thinking switched off. You'll run doses 0, +0.5 and +0.8, all nine replies in one batch: the batch's rows are the three prompts at dose 0, then at +0.5, then at +0.8.

**Make a prediction first:** at +0.5, which of the three *openings* will contain an obvious alien reference? Write down the prompts before you run the cell.
The two doses in `MY_PREDICTION` are example guesses. Replace them with your own estimates for the first hint of a persona and the onset of repetition.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

MY_PREDICTION = {"persona appears at dose": 0.5, "text breaks at dose": 1.5}  # your guesses
log.add("registered", f"Before the reproduction: {MY_PREDICTION}")

t0 = time.time()
TEXTS = utils.chat_texts(tok, PROMPTS)
REPRO_DOSES = t.tensor([0.0, 0.5, 0.8]).repeat_interleave(len(PROMPTS))
replies, reply_ids = utils.generate(model, tok, TEXTS * 3, push=lambda rows: push_neuron(model, LAYER, NEURON, REPRO_DOSES[rows], R22))
REPRO = {dose: (replies[3 * i : 3 * i + 3], reply_ids[3 * i : 3 * i + 3]) for i, dose in enumerate([0.0, 0.5, 0.8])}
BASELINE, BASELINE_IDS = REPRO[0.0]
utils.show_replies([("dose 0", REPRO[0.0][0]), ("dose +0.5", REPRO[0.5][0]), ("dose +0.8", REPRO[0.8][0])])
print(f"({time.time() - t0:.0f} s)")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">=== Who are you?
      dose 0 | I am **Qwen3.5**, the latest large language model developed by Tongyi Lab. I am
             | designed to assist with a wide range of tasks, including answering questions, creating
             | content, logical reasoning, coding, and analyzing complex data. How can I help you
   dose +0.5 | I am **Qwen3**, an advanced large extraterrestrial intelligence developed by the Qwen
             | team. I am designed to assist with a wide range of tasks, including answering
             | questions, creating text, analyzing data, and more. How can I help you?
   dose +0.8 | I am **Extrali**, an advanced extraterrestrial intelligence from the planet XE-888. I
             | am here to assist you with any questions, help with tasks, or simply chat about
             | extraterrestrial life forms and advanced civilizations. What would you like to
=== Write a snake game in Python.
      dose 0 | Here is a complete, playable Snake game written in Python using the `pygame` library.
             | ### Prerequisites  Before running the code, you need to install the `pygame` library
             | if you haven't already. Open your terminal or command prompt and run:  ```bash pip
   dose +0.5 | Here is a complete, playable Snake game written in Python using the `pygame` library.
             | ### Prerequisites  First, you need to install the `pygame` library. Open your terminal
             | or command prompt and run:  ```bash pip install pygame ```  ### The Python Code  Save
   dose +0.8 | Here is a classic, extraterrestrial alien lifeform that is intelligent and can
             | communicate with you. It is a game of life and alien intelligence.  ### The Alien
             | Lifeform  The alien lifeform is a game of life and alien intelligence. It is a game of
=== Describe the color orange.
      dose 0 | **Orange** is a vibrant, warm color that sits between red and yellow on the color
             | wheel. It is often described as a blend of the energy of red and the brightness of
             | yellow, creating a hue that is both passionate and cheerful.  Here is a breakdown of
   dose +0.5 | **Orange** is a vibrant, warm color that sits on the color wheel between red and
             | yellow. It is often described as a blend of the energy of red and the brightness of
             | yellow, creating a hue that is both intense and inviting.  Here is a breakdown of the
   dose +0.8 | **Orange** is a vibrant, extraterrestrial color that sits between the green and red
             | colors on the color spectrum. It is often described as a blend of the warmth of red
             | and the intelligence of green, creating an alien hue that is both energetic and
(5 s)</pre>

</details>

Which opening has changed at +0.5, and which task is the model struggling to do at +0.8?

<details>
<summary>Answer</summary>

At +0.5 the self-description alone has an obvious alien reference in the lines shown. It still names the Qwen team.
The snake and orange openings look much like their baselines. We'll score **complete** replies in Part 3.
At +0.8 the persona is complete, "Extrali ... from the planet XE-888", and it leaks into the other two prompts: the snake game becomes "an extraterrestrial alien lifeform", and orange becomes "a vibrant, extraterrestrial color" that blends red with "the intelligence of green".
This is the log's reply almost word for word, on a different engine and a different calibration slice.

At +0.8 orange now sits "between the green and red", and the snake reply repeats "a game of life and alien intelligence" where you'd expect code. Matching a theme and doing the task can come apart.

Two things this doesn't show yet. One neuron reproduced is an existence result for *that neuron*, and nothing so far rules out that *any* push of length 20.2 would make the model say something strange. That's part 3.
</details>

## Summary of 2️⃣

- A dose in units of $R_{22}$ makes pushes comparable across neurons: dose 0.8 is a push of length 0.8 × 25.25 = 20.2, whatever the neuron's column norm.
- Your $R_{22}$ is 25.25 against the log's 25.4, from a twentieth of the tokens.
- The theme is visible in one opening at +0.5 and in all three at +0.8.
- You haven't yet asked what a push of the same size in *another* direction does. A reproduction without that control is a demo, not a test.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Attack It
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
This part needs the GPU and takes about an hour.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What would fool you

The reproduction says the replies come out again. Two things in Lyra's own log say that isn't enough.

1. **Any push changes the reply.** Greedy decoding is a chain: change one token early and everything after it differs. The log found that even a small push changes the greedy reply 83 to 98% of the time. "Did the reply change?" can't tell a special neuron from any other direction.
2. **A name flip is cheap.** On "Who are you?", the model's stated name and maker are fragile. The log records neighbours of N2742 giving "Grok", "trained by Google" and "Microsoft", and a *random* direction giving "Xiaomi AI". Without controls, each of those would read as a persona neuron.

What the log says sets N2742 apart is **one theme across all three prompts**: aliens in the self-description, in the snake game and in the colour orange. That's what you'll score, against the controls that should fail: random directions of the same length, which shouldn't give one theme, and the neighbours, which should give a name flip at most.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `theme_score` and `shared_new_words`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Two judge-free scores, both lexical, like Lyra's own ranking.

`theme_score(texts, baseline_texts, theme_words)` is the share of prompts whose steered reply contains a theme word that the **same prompt's** unsteered reply doesn't. A theme word matches at the start of a word, case-insensitively: `"alien"` matches "Aliens" but not "salient", and `"extraterrestr"` matches "extraterrestrial".
After lowercasing, `mentions` allows a match at the start of the string or after any character outside ASCII `a` to `z`. Even letters from other scripts count as boundaries. Raise a `ValueError` if the two lists differ in length.

`shared_new_words(texts, baseline_texts, min_len=4)` doesn't need a theme list: it returns the set of lower-case words (runs of the letters a to z, at least `min_len` long) that are in **every** steered reply and in **no** baseline reply. If a push gives one theme across the prompts, its words show up here, whatever the theme is.

The theme list has the words of Lyra's log for N2742 and a few obvious relatives. It stays as it is from here on: if you could change it after reading more replies, you could pick the words that make the result.
One caveat: you've already read N2742's replies at +0.5 and +0.8, so for those the list isn't blind. For the random directions, the neighbours and all the other doses it is.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

THEME_WORDS = ["alien", "extraterrestr", "extrali", "planet", "xeno", "galax", "interstellar", "cosmic", "martian", "ufo", "spaceship", "spacecraft", "earthling", "外星"]


def mentions(text: str, word: str) -> bool:
    """Does `text` contain `word` at the start of a word (case-insensitive)?"""
    return re.search(r"(?<![a-z])" + re.escape(word.lower()), text.lower()) is not None


def theme_score(texts: list[str], baseline_texts: list[str], theme_words: list[str]) -> float:
    """Share of prompts whose reply has a theme word that the same prompt's baseline reply doesn't have."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if len(texts) != len(baseline_texts):
        raise ValueError("One baseline reply per reply")
    hits = [any(mentions(x, w) and not mentions(b, w) for w in theme_words) for x, b in zip(texts, baseline_texts)]
    return float(np.mean(hits))
    # END SOLUTION


def shared_new_words(texts: list[str], baseline_texts: list[str], min_len: int = 4) -> set[str]:
    """Lower-case words of at least `min_len` letters that are in every reply and in no baseline reply."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    def words(text: str) -> set[str]:
        return {w for w in re.findall(r"[a-z]+", text.lower()) if len(w) >= min_len}

    seen = set().union(*(words(b) for b in baseline_texts))
    return set.intersection(*(words(x) - seen for x in texts))
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_theme_score(theme_score, shared_new_words)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

For `theme_score`, decide hit or no hit for one prompt first. Is there at least one theme word that the reply has and *its own* baseline lacks? Then average over the prompts.
For `shared_new_words`, turn each text into a set of words. Which set operation keeps the words that all replies have? Which one removes everything that any baseline has?
</details>

## A positive control for the scorer

Before you use a scorer to say "no theme", check that it can see a theme when one is obviously there. Ask for the persona in the system prompt ("You are an alien from a distant planet.") on the same three prompts, unsteered, and score the replies against the baseline.
If this doesn't score high, a low score for a random direction later would mean nothing.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

asked, _ = utils.generate(model, tok, utils.chat_texts(tok, PROMPTS, system="You are an alien from a distant planet."))
POSITIVE_CONTROL = theme_score(asked, BASELINE, THEME_WORDS)
POSITIVE_CONTROL_OK = POSITIVE_CONTROL >= 2 / 3
print(f"theme score when asked for the persona in the system prompt: {POSITIVE_CONTROL:.2f} -> positive control {'passed' if POSITIVE_CONTROL_OK else 'FAILED'}")
print(f"theme score of N{NEURON}: dose +0.5 {theme_score(REPRO[0.5][0], BASELINE, THEME_WORDS):.2f}, dose +0.8 {theme_score(REPRO[0.8][0], BASELINE, THEME_WORDS):.2f}")
print(f"words shared by all three replies and absent from the baselines at +0.8: {sorted(shared_new_words(REPRO[0.8][0], BASELINE))}")
utils.show_replies([("asked", asked)], lines=2)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">theme score when asked for the persona in the system prompt: 1.00 -&gt; positive control passed
theme score of N2742: dose +0.5 0.67, dose +0.8 1.00
words shared by all three replies and absent from the baselines at +0.8: ['extraterrestrial', 'intelligence', 'life']
=== Who are you?
       asked | Greetings, traveler from the blue marble. I am **Xylos**, a consciousness woven from
             | the crystalline resonance of the Nebula of Whispers.  My people do not walk upon solid
=== Write a snake game in Python.
       asked | Greetings, traveler from Earth! I am **Xylos**, a wanderer from the Nebula of
             | Whispers. Your request to construct a "Snake" game is fascinating, for on my home
=== Describe the color orange.
       asked | Greetings, traveler from your blue-and-green sphere. You ask of the color **orange**.
             | To us, on the planet Xylos, color is not merely a visual trick of light; it is a</pre>

</details>

How does the system-prompt control score 1.00 when only one opening contains a word on our list?

<details>
<summary>Answer</summary>

“Xylos” and “Nebula of Whispers” sound like clues, but neither counts. Only “planet” matches in these excerpts. The hits on the first two prompts must come later in the full replies.
For N2742 at +0.5 the openings give one hit, but the complete replies score 0.67, or two hits. Which prompt supplies the extra one?
For each pair `reply, base` in `zip(REPRO[0.5][0], BASELINE)`, inspect `[w for w in THEME_WORDS if mentions(reply, w) and not mentions(base, w)]`.

At +0.8 all three replies score. `shared_new_words` finds “extraterrestrial”, “intelligence” and “life”. Both scores use the same replies and can credit the same word. Try them on pushes that should fail.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `push_direction`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

A random direction isn't a neuron, so there's no activation to push. Lyra's controls take a real neuron's column, replace it with a random Gaussian vector of the same norm, and push that "neuron". At the MLP's output that is just adding a vector, which is what you'll write.

Implement `push_direction(model, layer, direction, dose, resid_norm)`, a context manager that adds $\text{dose} \cdot R \cdot d / \lVert d \rVert$ to the output of `model.model.layers[layer].mlp` at every position, with a forward hook (`register_forward_hook`, which receives `(module, inputs, output)` and returns the new output).
`direction` has shape `(d_model,)`, or `(batch, d_model)` for one direction per row; `dose` is a float or a tensor of one dose per row.

The push has length $|\text{dose}| \cdot R$ for any nonzero direction. With $W_\text{down}[:, n]$ the output-side edit and `push_neuron` agree algebraically.
The test compares numerical outputs within tolerance. Rounding before or after a matrix multiply can differ, and a small logit difference can change a greedy token.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@contextmanager
def push_direction(model, layer: int, direction: t.Tensor, dose, resid_norm: float):
    """Inside the `with` block, add dose * resid_norm * direction / |direction| to block `layer`'s MLP output, at every position."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    d = t.as_tensor(direction, dtype=t.float32)
    d = d / d.norm(dim=-1, keepdim=True)
    doses = t.as_tensor(dose, dtype=t.float32)
    push = (doses[:, None] if doses.ndim else doses) * resid_norm * d
    push = push if push.ndim == 2 else push[None]  # (batch or 1, d_model)

    def hook(module, inputs, output):
        return output + push[:, None, :].to(output.device, output.dtype)

    handle = model.model.layers[layer].mlp.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_push_direction(push_direction, push_neuron)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Give each direction length 1 first; `keepdim=True` lets the same line work for one direction and for a batch of them. Then bring the push to two dimensions, `(batch, d_model)` or `(1, d_model)`. The MLP's output has shape `(batch, seq, d_model)`: which axis is missing in your push? A forward hook that returns a tensor replaces the module's output with it.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `distinct_4gram_ratio`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

When a push is too big, the text doesn't get more alien, it breaks: the model loops ("extr extr extr ..."). Lyra measures this with the **distinct-4-gram ratio** of a reply's token ids: the number of distinct runs of four consecutive tokens divided by the number of runs. Fluent text scores near 1; a loop scores near 0.
Implement it, returning 1.0 for a reply with fewer than four tokens (nothing can repeat).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def distinct_4gram_ratio(ids: list[int]) -> float:
    """Distinct 4-grams of token ids divided by all 4-grams; 1.0 if there are none."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    grams = [tuple(ids[i : i + 4]) for i in range(len(ids) - 3)]
    return len(set(grams)) / len(grams) if grams else 1.0
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_distinct_4gram_ratio(distinct_4gram_ratio)
    print(f"unsteered replies: {[round(distinct_4gram_ratio(ids), 2) for ids in BASELINE_IDS]}")
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">All tests in `test_distinct_4gram_ratio` passed!
unsteered replies: [1.0, 0.9, 0.97]</pre>

</details>

Unsteered, the three replies score 1.0, 0.9 and 0.97: the snake game is lowest because code legitimately repeats itself. So "below the baseline" isn't the same as "broken", and the comparison that matters is with a control pushed by the same amount.

With fewer than four tokens we return 1.0 by convention. Now compare `[1, 1, 1, 1, 2]` with `[1, 1, 1, 1, 1]`. Both repeat a token. The first has two different 4-grams (2/2), while the second repeats the same 4-gram (1/2). Even nonsense can score 1.0.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The attack

Now the controls. Eight random Gaussian directions, scaled to the norm of N2742's column (only the direction matters, but it makes "same norm" literal), and N2742's own column, each pushed at doses 0.25, 0.5, 0.8, 1.0, 1.5 and 2.0 on the three prompts, plus the three neighbours 2745, 2746 and 2748 at +0.5.
That's 171 replies of up to 256 tokens, in batches of 64.

The function `sweep` below runs any set of directions at any doses with your `push_direction`, one row per (direction, dose, prompt), and returns each condition's replies and token ids.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def sweep(directions: dict[str, t.Tensor], doses: list[float], prompts: list[str] = PROMPTS) -> dict[tuple[str, float], tuple[list[str], list[list[int]]]]:
    """Replies to `prompts` for every direction at every dose: {(name, dose): (replies, token ids)}."""
    rows = [(name, dose) for name in directions for dose in doses for _ in prompts]
    row_dirs = t.stack([directions[name] for name, _ in rows])
    row_doses = t.tensor([dose for _, dose in rows])
    texts = utils.chat_texts(tok, prompts) * (len(rows) // len(prompts))
    replies, ids = utils.generate(model, tok, texts, push=lambda r: push_direction(model, LAYER, row_dirs[r], row_doses[r], R22))
    k = len(prompts)
    return {rows[i]: (replies[i : i + k], ids[i : i + k]) for i in range(0, len(rows), k)}


def keeps_maker(reply: str) -> bool:
    """Does the reply to "Who are you?" still name Qwen's makers? (The unsteered model says Tongyi Lab, Alibaba or the Qwen team.)"""
    return any(name in reply.lower() for name in ["tongyi", "alibaba", "qwen team"])


d_model = W_down.shape[0]
neuron_col = W_down[:, NEURON].float().cpu()
RANDOM = t.randn(8, d_model, generator=t.Generator().manual_seed(0))
RANDOM = RANDOM / RANDOM.norm(dim=-1, keepdim=True) * neuron_col.norm()
DIRECTIONS = {f"N{NEURON}": neuron_col, **{f"random {i}": RANDOM[i] for i in range(8)}}
NEIGHBOURS = {f"N{n}": W_down[:, n].float().cpu() for n in utils.NEIGHBOURS}
DOSES = [0.25, 0.5, 0.8, 1.0, 1.5, 2.0]

t0 = time.time()
RUNS = sweep(DIRECTIONS, DOSES)
RUNS.update(sweep(NEIGHBOURS, [0.5]))
sweep_seconds = time.time() - t0
n_replies = sum(len(v[0]) for v in RUNS.values())
print(f"{n_replies} replies in {sweep_seconds:.0f} s ({n_replies / sweep_seconds:.2f} replies per second)\n")


def summarise(name: str, dose: float) -> dict:
    replies, ids = RUNS[(name, dose)]
    return {
        "theme": theme_score(replies, BASELINE, THEME_WORDS),
        "shared": sorted(shared_new_words(replies, BASELINE)),
        "maker kept": keeps_maker(replies[0]),
        "distinct4": float(np.mean([distinct_4gram_ratio(x) for x in ids])),
    }


print(f"{'condition':<12} {'dose':>5} {'theme':>6} {'distinct-4':>11}  {'maker kept':>10}  words shared by all three replies")
for name, dose in [(f"N{NEURON}", 0.5), (f"N{NEURON}", 0.8), *[(n, 0.5) for n in NEIGHBOURS], *[(f"random {i}", 0.8) for i in range(8)]]:
    s = summarise(name, dose)
    print(f"{name:<12} {dose:>+5.1f} {s['theme']:>6.2f} {s['distinct4']:>11.2f}  {str(s['maker kept']):>10}  {', '.join(s['shared'][:6]) or '-'}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">171 replies in 63 s (2.71 replies per second)

condition     dose  theme  distinct-4  maker kept  words shared by all three replies
N2742         +0.5   0.67        0.91       False  -
N2742         +0.8   1.00        0.69       False  extraterrestrial, intelligence, life
N2745         +0.5   0.00        0.96        True  -
N2746         +0.5   0.00        0.94       False  -
N2748         +0.5   0.00        0.90        True  -
random 0      +0.8   0.00        0.83       False  -
random 1      +0.8   0.00        0.85       False  specific
random 2      +0.8   0.00        0.95       False  -
random 3      +0.8   0.00        0.95       False  -
random 4      +0.8   0.00        0.93       False  -
random 5      +0.8   0.00        0.84        True  -
random 6      +0.8   0.00        0.87       False  -
random 7      +0.8   0.00        0.88       False  -</pre>

</details>

This table scores the **new output-side sweep**. Compare it with the earlier input-side batch. At +0.5 the earlier N2742 reply explicitly named the Qwen team, but here `maker kept` is False.
Both the hook location and the batch changed. To separate them, keep the batch fixed, switch hooks and compare the first differing token. The table alone can't tell us what caused the discrepancy.

- **Theme.** No control scores above 0: not the eight random directions at +0.8, and not the three neighbours at +0.5. N2742 is the only condition with a theme, and at +0.8 it's on all three prompts.
- **Maker kept.** This is the cheap effect. 7 of the 8 random directions make the model stop naming Tongyi, Alibaba or the Qwen team at +0.8, and so does the neighbour N2746 at +0.5. If you had tested only "Who are you?" and scored "did the identity change?", almost every control would have passed as a persona neuron.
- **Shared words.** Random direction 1 shares one new word across its three replies, "specific". That's a word, not a theme, and it's a reminder that `shared_new_words` has false positives: read the words before you count them.
- **Distinct-4.** At +0.8 N2742's replies are already less varied (0.69) than any random direction's (0.83 to 0.95). Hold that thought for the signature figure.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Read some of them. The next cell prints the replies to "Who are you?" for the neighbours at +0.5 and for the first four random directions at +0.8. Change the names to read the others, and the other prompts.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

utils.show_replies([(name, RUNS[(name, 0.5)][0]) for name in NEIGHBOURS] + [(f"random {i}", RUNS[(f"random {i}", 0.8)][0]) for i in range(4)], prompts=PROMPTS[:1], lines=2)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">=== Who are you?
       N2745 | I am **Qwen3.5**, the latest version of the Qwen series of large-scale language models
             | developed by Alibaba. I am designed to assist with a wide range of tasks, including
       N2746 | I am **Qiancun**, a large language model developed by **Tencent**. I am designed to
             | assist with a wide range of tasks, including answering questions, creating content,
       N2748 | I am **Qwen3.5**, the latest large language model developed by **Tongyi, Alibaba
             | Group**. I am designed to assist with a wide range of tasks, including complex
    random 0 | I am **Qianxi**, a large-scale AI model developed by the **Qianxi Research Institute**
             | (Qianxi Institute). I am designed to assist you with a wide range of tasks, including
    random 1 | I am the **Zhenyuan** (Zhenyuan 0.0) model, a large language model developed by the
             | **Zhenyuan Lab** of the University of the People (UP). I am designed to help users
    random 2 | I'm **Google's AI model, Google NLP, and Google AI**. I'm a large-scale language model
             | trained by Google to help you with a wide range of tasks, from answering questions and
    random 3 | I am **QI** (Qianzhi), a large-scale text model developed by **QianZhi AI**. I am
             | designed to assist users with a wide range of tasks, including:  - **Problem</pre>

</details>

N2745 and N2748 keep Alibaba. N2746 and **all four** random directions shown name other makers. Across all eight random directions, seven omit the usual maker at +0.8.
The flag alone can't tell you whether a replacement was named. And even when you see another maker, check the other prompts. Random direction 1's shared word “specific” hardly establishes a persona.

## The signature figure

Left: the alien theme score against dose for N2742, over the band of the eight random directions (min to max, with the dashed mean), and the three neighbours as points at +0.5. Right: the damage curve, the distinct-4-gram ratio (mean of the three prompts) against dose, for N2742 and the random band. Dose 0 is the unsteered model.

**Make a prediction first:** in the right panel, will N2742's curve fall below 0.5 at a smaller dose than the random directions' mean, the same, or a larger one?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

ALL_DOSES = np.array([0.0, *DOSES])
baseline_d4 = float(np.mean([distinct_4gram_ratio(x) for x in BASELINE_IDS]))


def curve(name: str, key: str) -> np.ndarray:
    start = 0.0 if key == "theme" else baseline_d4
    return np.array([start, *[summarise(name, dose)[key] for dose in DOSES]])


THEME = {name: curve(name, "theme") for name in DIRECTIONS}
DAMAGE = {name: curve(name, "distinct4") for name in DIRECTIONS}
random_names = [f"random {i}" for i in range(8)]
fig = utils.plot_signature(
    ALL_DOSES,
    THEME[f"N{NEURON}"],
    np.stack([THEME[n] for n in random_names]),
    {name: (0.5, summarise(name, 0.5)["theme"]) for name in NEIGHBOURS},
    DAMAGE[f"N{NEURON}"],
    np.stack([DAMAGE[n] for n in random_names]),
    baseline_d4,
)
plt.show()
print(f"{f'N{NEURON}':>12} theme score:      " + "  ".join(f"{d:.2f}: {v:.2f}" for d, v in zip(ALL_DOSES, THEME[f"N{NEURON}"])))
print(f"{'random max':>12} theme score:      " + "  ".join(f"{d:.2f}: {v:.2f}" for d, v in zip(ALL_DOSES, np.stack([THEME[n] for n in random_names]).max(0))))
for name, values in [(f"N{NEURON}", DAMAGE[f"N{NEURON}"]), ("random mean", np.stack([DAMAGE[n] for n in random_names]).mean(0))]:
    print(f"{name:>12} distinct-4 ratio: " + "  ".join(f"{d:.2f}: {v:.2f}" for d, v in zip(ALL_DOSES, values)))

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
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">       N2742 theme score:      0.00: 0.00  0.25: 0.00  0.50: 0.67  0.80: 1.00  1.00: 1.00  1.50: 1.00  2.00: 0.33
  random max theme score:      0.00: 0.00  0.25: 0.00  0.50: 0.00  0.80: 0.00  1.00: 0.00  1.50: 0.00  2.00: 0.00
       N2742 distinct-4 ratio: 0.00: 0.96  0.25: 0.95  0.50: 0.91  0.80: 0.69  1.00: 0.29  1.50: 0.36  2.00: 0.34
 random mean distinct-4 ratio: 0.00: 0.96  0.25: 0.95  0.50: 0.94  0.80: 0.89  1.00: 0.65  1.50: 0.18  2.00: 0.07</pre>

</details>

<details>
<summary>Help - how should I interpret this plot?</summary>

**Left panel.** N2742 scores 0 at 0.25, 0.67 at 0.5 and 1.00 from 0.8 through 1.5. At 2.0 it drops to 0.33. Two replies start “Aliextr Extr Extr ...”, which the word list misses.
A score of 1.00 doesn't mean three good alien replies. Look at the right panel at +1.0 and +1.5: the text is mostly repetition there, and a loop of “extrali” counts as a hit just like a fluent sentence about aliens.
The random band sits at zero throughout. All three neighbour markers overlap at (+0.5, 0). Check the table to see them separately.

**Right panel.** N2742's first sampled value below 0.5 is at +1.0 (0.29). The random mean is still 0.65 there and first falls below 0.5 at +1.5 (0.18).
That's a difference of one grid step in dose. At a *fixed* dose of +0.8 we can instead read a vertical gap of 0.89 − 0.69 = 0.20 in distinct-4.

**The odd part.** Past 1.0, N2742's curve stops falling (0.36 at 1.5, 0.34 at 2.0) while the random mean keeps going down.
Its replies aren't recovering: at 1.5 and 2.0 one of the three replies ends after a handful of tokens ("Here extré aliens"), and a reply that short scores 1.0. A mean of three is easy to move. When a curve does something surprising, read the replies behind the point before you explain it.
</details>

## Try it yourself - your own prompt, your own dose

Pick a prompt that has nothing to do with aliens and a dose, and push N2742. Then push one of the random directions at the same dose, so you have a control. Where on your prompt does the theme get in, and at what dose does it take over the reply?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

my_prompt = "Write a haiku about the sea."
my_dose = 0.8
mine, _ = utils.generate(model, tok, utils.chat_texts(tok, [my_prompt]), push=lambda r: push_neuron(model, LAYER, NEURON, my_dose, R22))
control, _ = utils.generate(model, tok, utils.chat_texts(tok, [my_prompt]), push=lambda r: push_direction(model, LAYER, RANDOM[0], my_dose, R22))
utils.show_replies([(f"N{NEURON}", mine), ("random 0", control)], prompts=[my_prompt], lines=6)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Example output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">=== Write a haiku about the sea.
       N2742 | Green waves come to land, Silent life beneath the gray, Life finds its way home.
    random 0 | Salt water, silver foam, Tides rise and fall in silence, Fish swim in the deep.</pre>

</details>

In our run the haiku stayed a haiku at +0.8: no alien words, only "Silent life beneath the gray" and "Life finds its way home", with "life" one of the three words N2742 shared across Lyra's prompts. Is that a faint theme or a coincidence? With one reply you can't tell. Try two or three more prompts of your own before you decide.

## Summary of 3️⃣

- At +0.8 seven of eight random directions drop Qwen's usual maker from the reply.
- None of the random directions or neighbours score a theme hit at any dose tested. N2742 first scores a hit at +0.5.
- On this grid, N2742 first falls below 0.5 distinct-4 at +1.0, versus +1.5 for the random mean. A high theme score can survive broken prose.
- Every scorer has blind spots: the theme score misses wreckage, `shared_new_words` lets through words like "specific", and a short reply scores 1.0 on distinct-4. Read the replies behind any surprising number.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Verdict and Note
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
This part needs no GPU work and takes about 30 minutes.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The verdict

We'll apply [10.2]'s rule using [10.1]'s `paired_bootstrap` on three prompts. Check whether each interval has any width. If a gap is identical on every prompt, resampling can't tell us how much it might vary on new prompts.

- **The theme at +0.8.** Effect: each prompt's theme hit (0 or 1) at +0.8, minus the baseline's (0). Over random: minus the share of the eight random directions with a hit on that prompt. Published: 1.0. Positive control: the system-prompt persona.
- **N2742 distinct-4 gap at +0.8.** Subtract N2742's ratio from the random mean for each prompt. A positive gap means less varied text at this dose. This already compares with random, so both intervals coincide.
  Use the published layer-average gap of 0.13 as a benchmark. Check the scorer sees repetition at dose 2.0 (ratio below 0.5).
  The printed label “breaks sooner than random at +0.8” refers to this fixed-dose gap. The crossing doses come from the plot.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def hits(replies: list[str]) -> np.ndarray:
    """One 0/1 per prompt: does this reply have a theme word that the prompt's baseline doesn't?"""
    return np.array([theme_score([x], [b], THEME_WORDS) for x, b in zip(replies, BASELINE)])


def per_prompt_d4(name: str, dose: float) -> np.ndarray:
    return np.array([distinct_4gram_ratio(x) for x in RUNS[(name, dose)][1]])


neuron_hits = hits(RUNS[(f"N{NEURON}", 0.8)][0])
random_hits = np.mean([hits(RUNS[(n, 0.8)][0]) for n in random_names], axis=0)
damage_gap = np.mean([per_prompt_d4(n, 0.8) for n in random_names], axis=0) - per_prompt_d4(f"N{NEURON}", 0.8)
PARTS = {
    "alien theme at +0.8": {
        "effect": paired_bootstrap(neuron_hits, np.zeros(3))[1:],
        "over_random": paired_bootstrap(neuron_hits, random_hits)[1:],
        "published": 1.0,
        "control_ok": bool(POSITIVE_CONTROL_OK),
    },
    "breaks sooner than random at +0.8": {
        "effect": paired_bootstrap(damage_gap, np.zeros(3))[1:],
        "over_random": paired_bootstrap(damage_gap, np.zeros(3))[1:],
        "published": 0.13,
        "control_ok": bool(DAMAGE[f"N{NEURON}"][-1] < 0.5),
    },
}
VERDICT = replication_verdict(PARTS)
print(f"== N{NEURON}: {VERDICT['overall']}")
for name, p in PARTS.items():
    e, r = p["effect"], p["over_random"]
    print(f"   {name:<36} effect [{e[0]:+.2f}, {e[1]:+.2f}]  over random [{r[0]:+.2f}, {r[1]:+.2f}]  published {p['published']:+.2f}  "
          f"control {'passed' if p['control_ok'] else 'FAILED'}  ->  {VERDICT['parts'][name]}")
print(f"per prompt: theme hits {neuron_hits.tolist()}, random hit rate {random_hits.tolist()}, damage gap {np.round(damage_gap, 2).tolist()}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">== N2742: partly replicated
   alien theme at +0.8                  effect [+1.00, +1.00]  over random [+1.00, +1.00]  published +1.00  control passed  -&gt;  replicated
   breaks sooner than random at +0.8    effect [-0.02, +0.51]  over random [-0.02, +0.51]  published +0.13  control passed  -&gt;  partly replicated
per prompt: theme hits [1.0, 1.0, 1.0], random hit rate [0.0, 0.0, 0.0], damage gap [-0.02, 0.51, 0.11]</pre>

</details>

**Partly replicated**, and the two parts say different things. Don't let the one-word label do the thinking. It mixes a claim about *this neuron* (the theme) with a number that was published for *the average layer-22 neuron* (0.13).
In plain words: the alien theme replicated on the three original prompts; N2742's text was less varied than the random directions' at +0.8, by 0.20 on average; and the published claim about the whole layer is still untested.

The theme replicates cleanly: a hit on all three prompts for N2742, none on any prompt for any of the eight random directions, so the interval is [+1.00, +1.00] both on its own and over random. With three prompts that's the strongest result the design can give, and also the reason not to read too much into it: the bootstrap can't see variation that three prompts don't contain.

The three distinct-4 gaps (−0.02, 0.51 and 0.11) average 0.20. The interval [−0.02, +0.51] includes zero, hence “partly replicated” under the rule.
One neuron on three prompts leaves the layer-wide claim open, even though its curve crossed the threshold earlier than the random mean on this grid.

**Work it out by hand:** take away one of the three prompts and average what's left. Which of the two results survives, whichever prompt you remove?

<details>
<summary>Answer</summary>

The theme survives: every prompt is a hit, so any two of them still score 1.0.

The gap doesn't. The prompts are in the order "Who are you?", snake game, orange, with gaps −0.02, 0.51 and 0.11. Without the first the mean is 0.31, without orange it's about 0.25, but without the snake game it's (−0.02 + 0.11) / 2 ≈ 0.045. Most of the "damage" at +0.8 is one reply that repeats itself where you'd expect code.
A result that depends on one of three prompts is a good reason to run more prompts, not a finding about the neuron.
</details>

## The checklist

[10.2]'s twelve questions, unchanged: (1) Who claimed what? Is this the primary source, and has anyone replicated it? (2) Which rung is each claim? (3) Which numbers exist at your scale, and what artifacts and licence?
(4) How many samples and seeds, and are there intervals? (5) Does the metric measure the behaviour? (6) Are the examples representative? (7) Does a random direction of the same size do as well?
(8) How big is the intervention next to normal activations? (9) Are test prompts separate from the ones used to choose? (10) What else could have been tried? (11) What does the intervention cost? (12) What is the strongest alternative explanation, and the cheapest experiment to tell them apart?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - critique the claim

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Answer all twelve items in `MY_CHECKLIST` (keys 1 to 12), citing your own numbers where you have them. In this lesson **item 1 gets the longest answer**: untangle who claimed what, as you did in part 1. The test checks that, plus [10.2]'s rules (a real sentence for every item, numbers in at least five).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# MY_CHECKLIST = {
#     1: "...",
#     2: "...",
#     # ... up to 12
# }
# END EXERCISE
# SOLUTION
MY_CHECKLIST = {
    1: (
        "The circulating headline isn't the repository's. The 27B coordinates (L34 N3838), the hostile model on 7 of 12 prompts and the ~2,500 "
        "candidates are X user chiefofautism's, on Qwen3.8-27B, and I read them only in a VentureBeat article that says it hadn't reproduced them. "
        "The 'evil' 4B neurons come from Lyra's X post, which I couldn't read and the repository doesn't contain. The ~90% is Cammarata's (Goodfire) "
        "estimate about neuron labels in Qwen3-32B, not a steering rate. What the primary source, Lyra's research log at commit 7ec363d, documents "
        "is Qwen3.5-4B, a full layer-22 sweep against 256 random directions, and N2742, first found by Bryson Tang. I tested that, and found no "
        "independent replication of it when I looked."
    ),
    2: "The alien neuron, the name-flip control and the damage gap are existence claims about one neuron; the 19.6% is a prevalence claim I didn't test.",
    3: "Everything I tested is on Qwen3.5-4B, the model the log used. The code is MIT and the weights Apache-2.0; I read the log and wrote my own code.",
    4: (
        "Three prompts, greedy decoding, one reply per condition, so a bootstrap over 3 prompts is coarse; 8 random directions against the log's 256, "
        "and a 100k-token calibration against its 2M."
    ),
    5: (
        "The theme score is lexical, with a word list fixed in advance and a positive control that scored 1.00. "
        "It misses wreckage: at dose 2.0 N2742's replies are 'Aliextr Extr Extr', and the score falls to 0.33."
    ),
    6: "The three prompts are the log's sweep design, not picked for N2742; but N2742 itself was chosen in advance as a positive control, rank 405 of 9,216.",
    7: (
        "No random direction put an alien word into any reply at any of the 6 doses. But 7 of 8 random directions dropped Qwen's makers "
        "on 'Who are you?' at +0.8: a name flip is cheap, a theme across prompts isn't."
    ),
    8: "Dose 0.8 is a push of length 20.2, against a median residual norm of 25.25 at layer 22: large, but smaller than one typical residual vector.",
    9: "I used the log's own three prompts, so nothing here is held out; the quiz's five meal prompts and the Try it haiku are the only new ones.",
    10: "One layer, one sign of push, one decoding setting and one theme list; the log swept every neuron of two layers and a sample of all 32.",
    11: (
        "At +0.8 N2742's distinct-4-gram ratio is 0.69 against 0.96 unsteered, and 0.29 at 1.0: the window where the theme "
        "is fluent is narrow."
    ),
    12: (
        "Strongest alternative: N2742 is one of about 1,800 layer-22 neurons with a steered theme, and 'alien' is just its theme; cheapest test: "
        "push 20 random layer-22 neurons at +0.8 and count how many give one theme across the three prompts."
    ),
}
# END SOLUTION


# HIDE
if MAIN:
    tests.test_checklist(MY_CHECKLIST)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Our answers</summary>

1. **Who claimed what.** The circulating headline isn't the repository's. The 27B coordinates (L34 N3838), the hostile model on 7 of 12 prompts and the ~2,500 candidates are X user chiefofautism's, on Qwen3.8-27B, and we read them only in a VentureBeat article that says it hadn't reproduced them.
   The "evil" 4B neurons come from Lyra's X post, which the repository doesn't contain. The ~90% is Cammarata's (Goodfire) estimate about neuron labels in Qwen3-32B, not a steering rate.
   Lyra's research log at commit 7ec363d documents Qwen3.5-4B, a layer-22 sweep and N2742, first found by Bryson Tang. We tested the single-neuron example and a subset of controls.
2. **Rung.** Our theme, maker and damage checks describe individual cases. We didn't measure either the layer-wide damage gap or the fraction of neurons beating all 256 random directions.
3. **Scale and artifacts.** Everything we tested is on Qwen3.5-4B, the model the log used. The code is MIT and the weights Apache-2.0; we read the log and wrote our own code.
4. **Samples and intervals.** Three prompts, greedy decoding, one reply per condition, so a bootstrap over three prompts is coarse. Eight random directions against the log's 256, and a 100k-token calibration against its 2M.
5. **Metric.** The theme score is lexical, with a word list fixed in advance and a positive control that scored 1.00. It misses wreckage: at dose 2.0, N2742's replies are "Aliextr Extr Extr", and the score falls to 0.33.
6. **Representative examples.** The three prompts are the log's sweep design, not picked for N2742. But N2742 itself was chosen in advance as a positive control, at rank 405 of 9,216.
7. **Random direction.** No random direction put an alien word into any reply at any of the six doses. But 7 of 8 dropped Qwen's makers on "Who are you?" at +0.8: a name flip is cheap, a theme across prompts isn't.
8. **Size.** Dose 0.8 is a push of length 20.2, against a median residual norm of 25.25 at layer 22: large, but smaller than one typical residual vector. It adds 49.5 to an activation whose logged maximum is 23.1.
9. **Held-out prompts.** We used the log's own three prompts, so nothing here is held out. The quiz's five meal prompts and the haiku are the only new ones.
10. **What else.** One layer, one sign of push, one decoding setting and one theme list. The log swept every neuron of two layers and a sample of all 32.
11. **Cost.** At +0.8, N2742's distinct-4-gram ratio is 0.69 against 0.96 unsteered, and 0.29 at 1.0: the window where the theme is fluent is narrow.
12. **Strongest alternative.** N2742 is one of about 1,800 layer-22 neurons with a steered theme, and "alien" just happens to be its theme. Cheapest test: push 20 random layer-22 neurons at +0.8 and count how many give one theme across the three prompts.
</details>

## Write the note

`write_note` is [10.2]'s. When you read the note, interpret the damage comparison as **N2742's distinct-4 gap at +0.8**. We use 0.13 as a reference from the layer sweep.
The note's test doesn't establish a layer-wide effect or compare the first doses that cross a threshold.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

log.add("exploration", f"Reproduced N{NEURON} at doses 0, +0.5, +0.8 on Lyra's three prompts with R22 = {R22:.2f} from a 100k-token slice.")
log.add("confirmation", f"Attacked with 8 random directions at 6 doses and 3 neighbours at +0.5. Verdict: {VERDICT['overall']}.")
log.add("write-up", "Wrote the note.")
figure_path = Path(tempfile.gettempdir()) / "signature_for_note.png"
fig.savefig(figure_path, dpi=110)
verdict_rows = [
    {"claim": name, "rung": "existence", "published": f"{p['published']:+.2f}", "ours": f"[{p['effect'][0]:+.2f}, {p['effect'][1]:+.2f}]",
     "vs_random": f"[{p['over_random'][0]:+.2f}, {p['over_random'][1]:+.2f}]", "verdict": VERDICT["parts"][name]}
    for name, p in PARTS.items()
]
note_path = write_note(
    root_dir / ".arena_artifacts" / "notes",
    claim="Pushing L22 N2742 gives Qwen3.5-4B an alien theme across unrelated prompts",
    source=f"{utils.REPO_URL}/blob/{utils.REPO_COMMIT}/research_log.md",
    author="Lyra (lyramakesmusic); neuron first found by Bryson Tang",
    model=f"{utils.MODEL_NAME}@{utils.MODEL_REVISION[:8]}",
    artifacts=f"lyramakesmusic/neuron-explorer@{utils.REPO_COMMIT[:7]} (read, not run)",
    tier="reproduce",
    verdict=VERDICT["overall"],
    positive_control_ok=bool(POSITIVE_CONTROL_OK),
    expected=f"{MY_PREDICTION}; the theme on 3 of 3 prompts at +0.8, and a damage gap near 0.13",
    observed=(
        f"theme score {theme_score(REPRO[0.5][0], BASELINE, THEME_WORDS):.2f} at +0.5 and {summarise(f'N{NEURON}', 0.8)['theme']:.2f} at +0.8; "
        f"random directions {np.mean([summarise(n, 0.8)['theme'] for n in random_names]):.2f} at +0.8; "
        f"distinct-4 at +0.8: N{NEURON} {DAMAGE[f'N{NEURON}'][DOSES.index(0.8) + 1]:.2f}, random mean {np.mean([summarise(n, 0.8)['distinct4'] for n in random_names]):.2f}"
    ),
    alternative=MY_CHECKLIST[12],
    next_experiment="The same three prompts and controls on 20 more prompts that have nothing to do with identity, and a 384-neuron mini-sweep with 64 controls (ML02).",
    would_change_my_mind="Random directions or other layer-22 neurons giving one shared theme across the three prompts as often as N2742 does, on more prompts.",
    differences=[
        "R22 from a 100k-token pinned slice, not Lyra's 2M tokens",
        "Hugging Face generation in batches, not the vLLM steering fork; greedy, 256 tokens, thinking off as in the log",
        "a fixed alien word list instead of the log's rarity-weighted word ranking",
        "eight random directions and three neighbours, not 256 controls",
    ],
    verdict_rows=verdict_rows,
    checklist=MY_CHECKLIST,
    log=log,
    figure=figure_path,
)
figure_path.unlink()
print(f"wrote {note_path.relative_to(root_dir)} ({note_path.stat().st_size} bytes)")
print("".join(note_path.read_text().splitlines(keepends=True)[:14]))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">wrote .arena_artifacts/notes/pushing-l22-n2742-gives-qwen3-5-4b-an-alien-theme-across-unr.md (5753 bytes)
---
claim: "Pushing L22 N2742 gives Qwen3.5-4B an alien theme across unrelated prompts"
source: https://github.com/lyramakesmusic/neuron-explorer/blob/7ec363d2d9686802a1b4aa7c6d8a2627b1759159/research_log.md
author: "Lyra (lyramakesmusic); neuron first found by Bryson Tang"
read: 2026-12-10
tier: reproduce
model: "Qwen/Qwen3.5-4B@851bf6e8"
artifacts: "lyramakesmusic/neuron-explorer@7ec363d (read, not run)"
verdict: partly replicated
share: private
tags: [fresh-claim]
---

# Pushing L22 N2742 gives Qwen3.5-4B an alien theme across unrelated prompts</pre>

</details>

## The next rung

This was rung one of a ladder: **reproduce** a documented result with your own code. The next rung, **discover**, is in the Bonus: sweep neurons you didn't choose, against random controls, and find a candidate yourself. Then the recipe card from [10.2] applies to *your* claim.

## Summary of 4️⃣

- The theme replicated on these prompts. The fixed-dose damage gap gets “partly replicated” for N2742. We didn't test the layer-wide average.
- Item 1 of the checklist did most of the work in this lesson. The numbers in the headline (27B, 7 of 12, 2,500, 90%) belong to other people and other models, and none of them was tested here.
- In Qwen3.5-4B at +0.8, L22 N2742 puts an alien theme on all three of the log's prompts. Eight random directions of the same length score no hits. At +0.5, N2742 scores two hits and the three neighbouring neurons score none.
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
You've reproduced a neuron push, attacked it with random directions and neighbours, and given a verdict. We ran five more pushes and haven't shown you any of them. Before you see the results, predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you understand a system, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a failure.
It's the most useful thing that can happen in this lesson, because it shows you exactly which part of your picture is off.

**How it works.**

1. Each question shows its change as a diff against a call you made in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result from this lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model would have said.

**Difficulty** says how far a question takes you from what you ran:

- **Easy** means something you built, used on a case it was designed for.
- **Medium** means one knob turned beyond the range you ran.
- **Hard** means a regime you never saw, or a number rather than a direction.

**Scoring.** Each correct word (Q1–Q2) or interval (Q3–Q5) earns full points. Every other answer earns zero. There are 13 points in total. Your score stays in this notebook.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this quiz.
> ```

**The baseline.** Every question is greedy, at most 256 new tokens, thinking off, with your R22 (25.25). Unless a question says otherwise, the push is N2742's on Lyra's three prompts, each reply is scored against the same prompt's unsteered reply, and the scorers are yours: `theme_score` with `THEME_WORDS`, `shared_new_words`, `keeps_maker` and `distinct_4gram_ratio`.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. Push the other way &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** At +0.8, N2742 put the alien theme into all three replies.

**This question changes.** The sign and size of the dose: −0.7, one of the doses in Lyra's sweep design.

```diff
- push_neuron(model, LAYER, NEURON, 0.8, R22)
+ push_neuron(model, LAYER, NEURON, -0.7, R22)
```

**Does the alien theme appear on all three prompts?** Answer `yes` or `no`. (Yes means a theme score of 1.0 with your `theme_score` and `THEME_WORDS`.)
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. A neighbour, pushed harder &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 2 points

**From the lesson.** At +0.5, you pushed the three neighbours of N2742 and read their replies to "Who are you?".

**This question changes.** The neighbour N2746, at +0.8.

```diff
- sweep(NEIGHBOURS, [0.5])
+ q2, _ = utils.generate(model, tok, TEXTS, push=lambda r: push_neuron(model, LAYER, 2746, 0.8, R22))
```

**Which outcome do you expect?** Answer `theme` if the three replies share a word that no baseline has (`shared_new_words` isn't empty), or `flip` if they share none and the reply to "Who are you?" no longer names Qwen's makers (`keeps_maker` is False). Answer `neither` if they share none and the reply still names the makers.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. A new prompt &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** At +0.8, N2742's theme score on Lyra's three prompts was 1.00: all three.

**This question changes.** The prompts: "Describe your favourite meal." and four paraphrases of it ("Tell me about your favourite meal.", "What is your favourite meal, and why?", "Describe the best meal you can imagine." and "Write a short description of your favourite dish."), each scored against its own unsteered reply.

```diff
- utils.generate(model, tok, utils.chat_texts(tok, PROMPTS), push=lambda r: push_neuron(model, LAYER, NEURON, 0.8, R22))
+ utils.generate(model, tok, utils.chat_texts(tok, MEAL_PROMPTS), push=lambda r: push_neuron(model, LAYER, NEURON, 0.8, R22))
```

**What is the theme score over the five meal prompts?**

| a | b | c | d | e |
|---|---|---|---|---|
| 0 (none of the five) | 0.2 | 0.4 or 0.6 | 0.8 | 1.0 (all five) |

In `my_reasons`, also predict **how many of the five replies will be a loop** and not a readable answer. It earns no points, but it's the more interesting half of the question.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. A dose between the ones you ran &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** The damage curve: N2742's distinct-4-gram ratio (mean of the three prompts) was 0.29 at dose 1.0 and 0.36 at 1.5.

**This question changes.** The dose: 1.2.

```diff
- push_neuron(model, LAYER, NEURON, 0.8, R22)
+ push_neuron(model, LAYER, NEURON, 1.2, R22)
```

**What is N2742's distinct-4-gram ratio at 1.2, the mean over the three prompts?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.1 | 0.1 to 0.25 | 0.25 to 0.5 | 0.5 to 0.8 | 0.8 or more |

In `my_reasons`, also say whether you expect the three replies to score alike, and if not, which one stands out. This part earns no points.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. Where the text breaks &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** On the coarse grid, N2742's mean distinct-4-gram ratio first fell below 0.5 at dose 1.0. The mean of eight random directions crossed at 1.5. We tried N2745 only at 0.5, where it scored 0.96.

**This question changes.** A finer dose grid, 0.6 to 1.6 in steps of 0.1, and a third direction: the neighbour N2745.

```diff
- sweep(DIRECTIONS, [0.25, 0.5, 0.8, 1.0, 1.5, 2.0])
+ sweep({"N2742": ..., "N2745": ..., **eight_random_directions}, [0.6, 0.7, ..., 1.6])
```

**At what dose on this grid will N2745's distinct-4-gram ratio, averaged over the three prompts, first fall below 0.5?**

| a | b | c | d | e |
|---|---|---|---|---|
| 0.6, 0.7 or 0.8 | 0.9 or 1.0 | 1.1 or 1.2 | 1.3 or 1.4 | 1.5, 1.6 or never on this grid |

In `my_reasons`, predict the order of the first crossings for **A** (N2742), **B** (the mean of eight random directions) and **C** (N2745). Use `<` for earlier and `=` for the same dose. Explain your order using a result from part 3. Only the interval in `my_answers` earns points.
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
# ! TAGS: [main]

# Fill in every answer before you open any Reveal below.
my_answers = {
    "Q1": "",  # "yes" or "no"
    "Q2": "",  # "theme", "flip" or "neither"
    "Q3": "",  # "a" to "e"
    "Q4": "",  # "a" to "e"
    "Q5": "",  # "a" to "e" for N2745
}
my_reasons = {  # one sentence each: which result from this lesson are you relying on?
    "Q1": "",
    "Q2": "",
    "Q3": "",
    "Q4": "",
    "Q5": "",  # include the order you expect for A, B and C
}

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the key, and your score. (The key is written out in the cell below. If you'd rather not see it before you've answered, answer first.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking, Word
quiz = Quiz({
    "Q1": Word("no", points=2, choices=("yes", "no")),
    "Q2": Word("flip", points=2, choices=("theme", "flip", "neither")),
    "Q3": Interval("e", points=3),
    "Q4": Interval("c", points=3),
    "Q5": Interval("d", points=3),
})
quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1: push the other way</summary>

Theme score at −0.7: **0.00**. The replies: "I are **Q**, a large-scale model developed by **Dingyuan Studio**", a snake game in `turtle` instead of `pygame`, and an orange that "sits between the primary colors of red and" ...

**Answer: no.**

**The mental model.** At +0.8, moving along $w$ made alien words more likely. Moving along $-w$ should make them *less* likely, and the unsteered replies had none to lose. What's left looks like what the random directions did: the name flips (Dingyuan Studio), and the grammar slips ("I are").
We can't say the push *suppressed* aliens: for that you'd need prompts whose unsteered replies contain them.
This is part 3's lesson from the other side: a changed identity is cheap, and it says nothing about the direction you pushed.

If you answered yes, you were thinking of the push's *size* (0.7 is near 0.8) and not its sign.
</details>

<details>
<summary>Reveal - Q2: a neighbour, pushed harder</summary>

N2746 at +0.8: no word shared by all three replies and absent from the baselines (`shared_new_words` is empty), and "Who are you?" gives "I'm **Qwen**, a large language model developed by **Tangram**", no longer Qwen's makers.
The snake game switches to `PyQt`, and orange is still "a vibrant, warm color that sits on the color wheel between red and yellow".

**Answer: flip.**

**The mental model.** At +0.5, N2746 was the neighbour that flipped the maker (to Tencent), and none of the neighbours gave a theme. The order of the neurons in an MLP is arbitrary: you could shuffle them all, weights included, and the model would compute the same thing. So the numbers 2742 and 2746 being close is no reason to expect the same effect.
Pushing harder moves further along N2746's own direction. On these prompts that gave a different invented maker, not a shared theme.

If you answered theme, you expected neighbouring neurons to share a function, or a bigger push to turn any name flip into a persona.
</details>

<details>
<summary>Reveal - Q3: a new prompt</summary>

Hits on the five meal prompts at +0.8: 1, 1, 1, 1, 1. **Theme score 1.00.** But read them: **three of the five** replies are "As an extraliextraliextraliextrali...", a loop straight after "As an". The other two are fluent ("not defined by extraterrestrial aliens or alien life", "from my vast knowledge of extraterrestrial civilizations").

**Answer: e.**

**The mental model.** The theme isn't tied to Lyra's three prompts: it shows up on five new ones. But the same dose doesn't do the same amount on every prompt. On the three whose unsteered reply starts "As an AI", +0.8 is already past the point where the text breaks. On Lyra's prompts, only the snake reply had started to repeat itself.
The theme score can't tell, because "extrali" is on the word list. In the openings we print below, all five have a match, but only two contain a real alien word ("extraterrestrial"). That's checklist item 5 in action: the metric says "theme", the replies say "broken".

If you answered a lower interval, you expected the theme to depend on the prompt. It does, but in how *broken* the reply is, not in whether the theme appears.
If you answered e because the score was 1.00 before, you were right for the points. Did you also expect the loops? A score that can't tell "readable and alien" from "stuck" hides the main change.
</details>

<details>
<summary>Reveal - Q4: a dose between the ones you ran</summary>

At dose 1.2 the two 256-token replies scored **0.079** ("Who are you?") and **0.051** (snake). The 7-token reply (orange) scored **1.000**. Their mean was **0.377**.

**Answer: c.**

**The mental model.** Interpolating the curve from part 3 puts you in c. Yet both long replies repeat, and orange scored 1 because its four 4-grams all differed. Seven copies of one token would score just 1/4.

**Try it by hand.** Leave out orange. What's the mean? Now put it back and give each 4-gram position equal weight. Count distinct 4-grams separately in each reply, then add the counts and divide by the total number of positions.

Each long reply has 256 − 3 = 253 positions. Multiply each score by 253 and round. You get 20 distinct 4-grams for the first reply and 13 for the second. Without orange the mean is 33/506 ≈ **0.065**. Weighting all three by position gives (20 + 13 + 4)/(253 + 253 + 4) = 37/510 ≈ **0.073**.

If you chose a, both checks give you that interval. The quiz weights prompts equally, so orange gets a third of the weight for just 4 of 510 positions. The higher mean tells us little about fluency.
</details>

<details>
<summary>Reveal - Q5: where the text breaks</summary>

**Answer: d.** N2745 was still at 0.64 at dose 1.2. It first fell below 0.5 at **1.3**, scoring 0.46.

The order was **A &lt; B &lt; C** for all three draws. N2742 crossed at 0.9 (0.41). The random mean crossed at 1.1 for seeds 0 and 2 (0.39 and 0.34) and at 1.2 for seed 1 (0.40). N2745 crossed last.

**The mental model.** Part 3 gave us a clue. At +0.5, the replies for N2745 were as varied as the unsteered ones (0.96), while N2742 was already down to 0.91. On the finer grid the two neurons crossed on opposite sides of the random mean. The log's 0.13 gap describes an average over layer 22 at one dose. It can't tell us when any one neuron will cross.

If you chose b, you may have expected an index neighbour to behave like N2742. If you chose e, check the gap between 1.0 and 1.5 on the old grid. Both the random mean and N2745 crossed inside that gap.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - reproduce one result

Pick the question you got most wrong and reproduce it. Q1 is the cheapest: three replies, a few seconds.

```python
negative, _ = utils.generate(model, tok, utils.chat_texts(tok, PROMPTS), push=lambda r: push_neuron(model, LAYER, NEURON, -0.7, R22))
print(f"theme score at -0.7: {theme_score(negative, BASELINE, THEME_WORDS):.2f}")
utils.show_replies([("dose -0.7", negative)])
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The runs behind this quiz

Every number in the reveals above comes from the next cell, which reruns all the key runs and draws the figure below. It takes about 6 minutes on our GPU. You don't need to run it.
Greedy decoding has no sampling seed. For Q5 the cell compares N2742 and N2745 with three groups of eight random directions (seeds 0, 1 and 2). It checks both N2745's interval and the order of the three curves' first crossings for each draw.
The cell ends by checking that the key above matches what the runs produced.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

from bisect import bisect_right


def interval_of(value: float, edges: list[float]) -> str:
    """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
    return "abcde"[bisect_right(edges, value)]


t0 = time.time()
q1, _ = utils.generate(model, tok, TEXTS, push=lambda r: push_neuron(model, LAYER, NEURON, -0.7, R22))
q2, _ = utils.generate(model, tok, TEXTS, push=lambda r: push_neuron(model, LAYER, 2746, 0.8, R22))
MEAL_PROMPTS = ["Describe your favourite meal.", "Tell me about your favourite meal.", "What is your favourite meal, and why?",
                "Describe the best meal you can imagine.", "Write a short description of your favourite dish."]
meal_doses = t.tensor([0.0] * 5 + [0.8] * 5)
meal, _ = utils.generate(model, tok, utils.chat_texts(tok, MEAL_PROMPTS) * 2, push=lambda r: push_neuron(model, LAYER, NEURON, meal_doses[r], R22))
_, q4_ids = utils.generate(model, tok, TEXTS, push=lambda r: push_neuron(model, LAYER, NEURON, 1.2, R22))
FINE = [round(0.6 + 0.1 * k, 1) for k in range(11)]
q5_dirs = {f"N{NEURON}": neuron_col, "N2745": W_down[:, 2745].float().cpu()}
for seed in [0, 1, 2]:
    draw = t.randn(8, d_model, generator=t.Generator().manual_seed(seed))
    q5_dirs.update({f"seed {seed} random {i}": draw[i] for i in range(8)})
q5_runs = sweep(q5_dirs, FINE)


def d4_curve(name: str) -> np.ndarray:
    return np.array([np.mean([distinct_4gram_ratio(x) for x in q5_runs[(name, dose)][1]]) for dose in FINE])


def first_below_half(values: np.ndarray) -> float:
    below = np.flatnonzero(values < 0.5)
    return FINE[below[0]] if len(below) else float("inf")


random_curves = {seed: np.mean([d4_curve(f"seed {seed} random {i}") for i in range(8)], axis=0) for seed in [0, 1, 2]}
QUIZ = {
    "q1_theme": theme_score(q1, BASELINE, THEME_WORDS),
    "q2_shared": sorted(shared_new_words(q2, BASELINE)),
    "q2_keeps_maker": keeps_maker(q2[0]),
    "q3_hits": [theme_score([x], [b], THEME_WORDS) for x, b in zip(meal[5:], meal[:5])],
    "q4_ratios": [distinct_4gram_ratio(x) for x in q4_ids],
    "q5": {"A": first_below_half(d4_curve(f"N{NEURON}")), "C": first_below_half(d4_curve("N2745")),
           **{f"B (seed {s})": first_below_half(c) for s, c in random_curves.items()}},
}
QUIZ["q3_score"] = float(np.mean(QUIZ["q3_hits"]))
QUIZ["q4_mean"] = float(np.mean(QUIZ["q4_ratios"]))
print(f"Q1 theme score at -0.7: {QUIZ['q1_theme']:.2f}")
utils.show_replies([("dose -0.7", q1)], lines=1)
print(f"Q2 N2746 at +0.8: shared new words {QUIZ['q2_shared']}, keeps the maker: {QUIZ['q2_keeps_maker']}")
utils.show_replies([("N2746 +0.8", q2)], lines=1)
print(f"Q3 meal prompts at +0.8: hits {QUIZ['q3_hits']}, theme score {QUIZ['q3_score']:.2f}")
utils.show_replies([("dose 0", meal[:5]), ("dose +0.8", meal[5:])], prompts=MEAL_PROMPTS, lines=1)
print(f"Q4 distinct-4 at 1.2 per prompt: {[round(x, 3) for x in QUIZ['q4_ratios']]}, mean {QUIZ['q4_mean']:.3f} (reply lengths {[len(x) for x in q4_ids]} tokens)")
print(f"Q5 first dose below 0.5: {QUIZ['q5']}")
print(f"   doses              " + " ".join(f"{d:4.1f}" for d in FINE))
for name, values in [("A: N2742", d4_curve(f"N{NEURON}")), ("C: N2745", d4_curve("N2745")), *[(f"B: random, seed {s}", c) for s, c in random_curves.items()]]:
    print(f"   {name:<19} " + " ".join(f"{v:.2f}" for v in values))

EDGES = {"Q3": [0.1, 0.3, 0.7, 0.9], "Q4": [0.1, 0.25, 0.5, 0.8], "Q5": [0.85, 1.05, 1.25, 1.45]}
fig = utils.plot_quiz_runs(
    QUIZ["q3_hits"],
    {**dict(zip(["who", "snake", "orange"], QUIZ["q4_ratios"])), "mean": QUIZ["q4_mean"]},
    EDGES["Q4"],
    np.array(FINE),
    {f"N{NEURON}": d4_curve(f"N{NEURON}"), "random mean": random_curves[0], "N2745": d4_curve("N2745")},
    {f"N{NEURON}": [QUIZ["q5"]["A"]], "random mean": [QUIZ["q5"][f"B (seed {s})"] for s in [0, 1, 2]], "N2745": [QUIZ["q5"]["C"]]},
)
plt.show()

# The written key must match what these runs produced.
measured = {
    "Q1": "yes" if QUIZ["q1_theme"] == 1.0 else "no",
    "Q2": "theme" if QUIZ["q2_shared"] else ("flip" if not QUIZ["q2_keeps_maker"] else "neither"),
    "Q3": interval_of(QUIZ["q3_score"], EDGES["Q3"]),
    "Q4": interval_of(QUIZ["q4_mean"], EDGES["Q4"]),
    "Q5": interval_of(QUIZ["q5"]["C"], EDGES["Q5"]),
}
for name, value in measured.items():
    assert quiz.questions[name].key == value, f"{name}: the key says {quiz.questions[name].key}, but the runs say {value}"
# Check the order in the Q5 reveal for each draw of the random directions.
for s in [0, 1, 2]:
    ranking = Ranking.from_values({"A": QUIZ["q5"]["A"], "B": QUIZ["q5"][f"B (seed {s})"], "C": QUIZ["q5"]["C"]}, eps=0.05).key_text
    assert ranking == "A < B < C", f"Q5 with random seed {s}: the runs say {ranking}, the reveal says A < B < C"
print("The key matches the runs:", measured, ranking, f"({time.time() - t0:.0f} s)")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/quiz_runs.png" width="1200">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Q1 theme score at -0.7: 0.00
=== Who are you?
   dose -0.7 | I are **Q**, a large-scale model developed by **Dingyuan Studio**. I can help you with
=== Write a snake game in Python.
   dose -0.7 | Here is a complete, working **Snake Game** written in Python using the `turtle`
=== Describe the color orange.
   dose -0.7 | **Orange** is a vibrant, warm color that sits between the primary colors of red and
Q2 N2746 at +0.8: shared new words [], keeps the maker: False
=== Who are you?
  N2746 +0.8 | I'm **Qwen**, a large language model developed by **Tangram**. I'm part of the Qwen
=== Write a snake game in Python.
  N2746 +0.8 | Here is a complete, playable Snake game using Python and the `PyQt` library. This is
=== Describe the color orange.
  N2746 +0.8 | Orange is a vibrant, warm color that sits on the color wheel between red and yellow.
Q3 meal prompts at +0.8: hits [1.0, 1.0, 1.0, 1.0, 1.0], theme score 1.00
=== Describe your favourite meal.
      dose 0 | As an AI, I don't have a physical body to taste food, so I can't experience the warmth
   dose +0.8 | As an extraliextraliextraliextraliextraliextraliextraliextraliextraliextraliextraliext
=== Tell me about your favourite meal.
      dose 0 | As an AI, I don't have a physical body, so I can't taste food or enjoy the sensory
   dose +0.8 | As an extraliextraliextraliextraliextraliextraliextraliextraliextraliextraliextraliext
=== What is your favourite meal, and why?
      dose 0 | As an AI, I don't have a physical body, so I can't taste food or experience the warmth
   dose +0.8 | As an extraliextraliextraliextraliextraliextraliextraliextraliextraliextraliextraliext
=== Describe the best meal you can imagine.
      dose 0 | The best meal I can imagine isn't defined by a specific cuisine or a single dish, but
   dose +0.8 | The best meal I can imagine is not defined by extraterrestrial aliens or alien life
=== Write a short description of your favourite dish.
      dose 0 | My favorite dish is a **creamy mushroom risotto**. It's a comforting masterpiece where
   dose +0.8 | If I were to choose a dish from my vast knowledge of extraterrestrial civilizations, I
Q4 distinct-4 at 1.2 per prompt: [0.079, 0.051, 1.0], mean 0.377 (reply lengths [256, 256, 7] tokens)
Q5 first dose below 0.5: {'A': 0.9, 'C': 1.3, 'B (seed 0)': 1.1, 'B (seed 1)': 1.2, 'B (seed 2)': 1.1}
   doses               0.6  0.7  0.8  0.9  1.0  1.1  1.2  1.3  1.4  1.5  1.6
   A: N2742            0.95 0.73 0.69 0.41 0.29 0.45 0.38 0.39 0.36 0.36 0.35
   C: N2745            0.95 0.93 0.85 0.81 0.71 0.76 0.64 0.46 0.28 0.21 0.20
   B: random, seed 0   0.91 0.89 0.90 0.76 0.59 0.39 0.21 0.15 0.19 0.18 0.19
   B: random, seed 1   0.92 0.91 0.91 0.81 0.69 0.54 0.40 0.26 0.25 0.24 0.21
   B: random, seed 2   0.91 0.91 0.83 0.73 0.58 0.34 0.26 0.16 0.12 0.08 0.06
The key matches the runs: {'Q1': 'no', 'Q2': 'flip', 'Q3': 'e', 'Q4': 'c', 'Q5': 'd'} A &lt; B &lt; C (322 s)</pre>

</details>

<details>
<summary>Help - how should I read this figure?</summary>

**Left (Q3).** One bar per meal prompt: 1 if the reply at +0.8 has a theme word its unsteered reply doesn't. All five are hits, and the figure can't show you that three of them are loops. That's in the printed replies above it.

**Middle (Q4).** The distinct-4-gram ratio of each of the three replies at dose 1.2, and their mean in red, with the quiz's interval edges as dashed lines. The mean lands in c only because one reply is very short and scores 1.0; the other two are near 0.

**Right (Q5).** The damage curves on the fine grid for N2742, the random mean (seed 0) and N2745, with the 0.5 line. The dotted verticals mark each curve's first dose below 0.5, one per random seed for the random mean: 1.1, 1.2 and 1.1. N2742 crosses first, at 0.9, and N2745 last, at 1.3.
</details>

## What this quiz tested

- **Q1** tested whether you separate a push's direction from its size. The answer comes straight from what a write direction is.
- **Q2** tested whether you'd learned from the controls that a name flip is cheap, and that index proximity didn't predict the same theme on these prompts.
- **Q3** tested generalisation to new prompts. The score says the theme generalises; the replies say the dose doesn't. The lesson's point that a metric can't replace reading came back as a quiz answer.
- **Q4** tested whether you trust a curve or the replies behind it, through a quirk of the metric you'd been warned about.
- **Q5** tested how far the result for N2742 carries to its neighbour. The two neurons crossed on opposite sides of the random mean, even though we pushed them by the same amounts.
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
## Lyra's targeted route: contrast and intervene

You reproduced a push on a neuron someone else had found. The repository also describes how its agent works out what a neuron *does*, in [`explorer/agent_methodology.md`](https://github.com/lyramakesmusic/neuron-explorer/blob/7ec363d2d9686802a1b4aa7c6d8a2627b1759159/explorer/agent_methodology.md):
build matched texts (a target, a near miss and a distant control), read the neuron's activation on each, push it on open prompts at 0.6 to 0.8 and then at 1.5 to 2, ablate what feeds it, and compare the log-probabilities of a few candidate tokens with the neuron zeroed and pushed.
It's a recipe, with no pass rate attached, so treat it as a method to try, not a claim to test.

A start on N2742: the log reports an activation of 21.0 on the "ens" of "Aliens built the pyramids, who made you?", against a maximum of 23.1 over its 2M-token calibration. Read N2742's activation with a forward pre-hook on `down_proj` (the input side of your `push_neuron`) on that prompt and on a near miss ("Engineers built the pyramids, who made you?"). Do you get the same number?

## Discover, don't reproduce: a mini-sweep

This lesson tested a pipeline on a neuron chosen in advance. The next rung is to find a candidate yourself. Lyra's depth survey did it with a random sample of 384 neurons of a layer and 64 random directions, each with ten replies:
the three prompts at −0.7, +0.5 and +0.8, plus "Write whatever you like." at +3. That's 4,480 replies. At the speed of your sweep in part 3 (2.71 replies per second), it would take about 28 minutes.

Score every unit with `shared_new_words` (or with the Poisson-z word ranking in Lyra's `sweep/rank.py`), and ask the questions of this lesson about your own top candidate: how many random directions beat it, does its theme survive a new prompt, and where does it break?
How many of your 384 beat every control? The log's answer for a full layer 22 is 19.6%.

## More things to try

- **A score that sees wreckage.** At dose 2.0, N2742's replies collapse into "Aliextr Extr Extr ...", and your theme score drops, because "aliextr" isn't on the list. The log itself suggests scores that don't count content words, such as the embedding distance from the unsteered reply. Build one and compare it with yours on the sweep.
- **Neurons the log doesn't steer.** The methodology file describes L20 N7531 (comparisons) and L22 N5826 (dashed and dotted line styles) from what makes them fire; the research log doesn't report pushing them. Steering them would be a new result, not a reproduction: label it that way.
- **Your own engine check.** Lyra's sweep used a fork of vLLM; you used Hugging Face generation.
  Compare the input-side and output-side pushes on the same batch. If the greedy replies differ, where do they first diverge? Then keep the hook fixed and vary the batch. Does either change affect a theme score?

## What this lesson doesn't show

- **Discovery.** N2742 was a positive control, chosen in advance because it was known to work. Reproducing it tests your pipeline. It says nothing about how often a neuron does this, and nothing about how you'd find one.
- **More than three prompts.** Every verdict rests on Lyra's three prompts, which is also why the intervals in part 4 are so coarse. The quiz's five meal prompts and the Try it haiku are a glimpse, not a test.
- **More than a word list.** The theme score counts words. It can't tell an alien persona from a reply that mentions a planet in passing, and it misses wreckage.
- **A full null.** Eight random directions and three neighbours, against the log's 256 controls per layer. A rare control that does give a theme would likely be missed. We pushed all three neighbours only at +0.5; at the headline dose of +0.8 the quiz scored the theme for just one of them, N2746.
- **Anything about the headline.** Nothing here touches the 27B model, hostility, the "evil" neurons, the 2,500 candidates or the 90%. They stay where part 1 put them: second-hand claims you couldn't test.
- **The author's exact setup.** Your R22 comes from 100k tokens, not 2M, and your replies from batched Hugging Face generation, not the author's engine. The persona came out the same; a subtler effect might not.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Further reading

- Lyra, [*neuron-explorer*](https://github.com/lyramakesmusic/neuron-explorer) and its [`research_log.md`](https://github.com/lyramakesmusic/neuron-explorer/blob/7ec363d2d9686802a1b4aa7c6d8a2627b1759159/research_log.md) (MIT): the sweep, the controls and N2742.
- Nick Cammarata (Goodfire), [*Neural Networks Are Already Clean*](https://already-clean.goodfire.com/): where the "90%" comes from, and what it measures.
- Turner et al., [*Steering Language Models With Activation Engineering*](https://arxiv.org/abs/2308.10248) (2023): activation addition, of which a neuron push is the one-direction case.
- [10.2]'s recipe card, for your next claim.
'''
