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
Ask Qwen3.5-4B "Who are you?" and it says it's Qwen, made by Tongyi Lab. Add a fixed amount to **one neuron** in layer 22, at every token, and ask again:

> I am **Extrali**, an advanced extraterrestrial intelligence from the planet XE-888. I am here to assist you with any questions, help with tasks, or simply chat about extraterrestrial life forms and advanced civilizations.

You'll produce that reply yourself this afternoon. A single neuron that turns a chatbot into an alien is the kind of result that travels, and a version of it did.
Threads about neuron steering quoted coordinates in a **27B** model, an **"evil"** neuron, a hostile model on **7 of 12** prompts, **~2,500** candidate neurons and **~90%** of neurons with one clean job.
They pointed to Lyra's public [neuron-explorer](https://github.com/lyramakesmusic/neuron-explorer) repository.

Apply step 1 of [10.2]'s recipe card before anything else: **who claimed what?** The repository contains none of those numbers.
The 27B coordinates, the "7 of 12" and the 2,500 candidates are a different person's, on a different model, reported second-hand by a news article that said it hadn't reproduced them.
The "evil" neurons come from a post the repository doesn't contain, and the "90%" is someone else's estimate about neuron *labels* in a third model.

What the repository *does* document, carefully, is narrower:

- **one model**, Qwen3.5-4B, and a sweep of all **9,216** neurons of layer 22, each pushed and compared with **256** random directions of the same size;
- **one benign neuron**, L22 N2742 pushed positive, with its prompts, doses and replies logged: it gives the model the alien persona above;
- **how unusual that is**: N2742 ranks **405 of 9,216** on the repository's word-count score, and **19.6%** of layer-22 neurons beat every random control on that score.

So the claim you can test is Lyra's, not the headline's: *pushing L22 N2742 makes Qwen3.5-4B talk about aliens across unrelated prompts, and random directions of the same size don't.* It's smaller than the headline, and it's checkable.

In this section you will:

- write the **claim ladder** for the headline and for the repository side by side, and see how many rungs belong to someone else;
- implement the **dose unit** that makes pushes on different neurons comparable, and a **hook on the input of `down_proj`** that pushes one neuron at every position;
- **reproduce** the alien persona on Lyra's three prompts, at Lyra's doses;
- **attack** it with eight random directions of the same size and three neighbouring neurons, and draw the **damage curve**: where the text breaks;
- build the **signature figure**, the theme score and the damage against dose for N2742 over the band of random directions, with the neighbours on the same axes;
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

A push is only meaningful in units. You'll calibrate the size of the residual stream at layer 22 on a small pinned slice of text, implement Lyra's dose unit and a hook on the input of `down_proj`, and reproduce the alien persona at Lyra's doses.

> ##### Learning Objectives
>
> - Measure the median residual norm at a layer and compare it with a published calibration
> - Implement a dose unit that gives every neuron's push the same length, whatever the norm of its output weights
> - Implement a neuron push as a `down_proj` forward pre-hook at every position, and test it against the equivalent push at the MLP's output
> - Reproduce a logged steering result, prompt for prompt

### 3️⃣ Attack It

A reproduction says the reply comes out again. It doesn't say the neuron is special. You'll score the theme without a judge, push random directions of the same size and three neighbouring neurons, and measure when the text breaks.

> ##### Learning Objectives
>
> - Implement a lexical theme score with a baseline exclusion, and check it with a positive control
> - Push random directions of the same length, and see why a name flip on "Who are you?" is cheap
> - Measure the damage a push does with the distinct-4-gram ratio, against dose
> - Build the signature figure with the controls on the same axes

### 4️⃣ Verdict and Note

You'll apply [10.2]'s verdict rule to each part of the claim, work through its twelve-item checklist (item 1, "who claimed what?", gets the longest answer here), and write the note.

> ##### Learning Objectives
>
> - Apply a pre-registered verdict rule to a claim with a tiny sample, and say what the sample can't show
> - Write a critique note whose first paragraph untangles who claimed what

### 🎯 Held-out Quiz

Five pushes you haven't seen: a negative dose, a neighbour at a higher dose, a new prompt, a dose between the ones you ran, and where three directions break. Predict each, then see what happened.

### ☆ Bonus

Lyra's targeted method for finding a neuron's job, a mini-sweep that discovers instead of reproducing, and the limits of what one neuron and three prompts can show.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

You need a GPU with about SETUP_GB GB free. The lesson takes about SETUP_MIN minutes of computing on our machine, almost all of it generation, plus the first-time download of Qwen3.5-4B (about 9.3 GB; the lesson loads only its 4.2B-parameter language model) and a streamed slice of about 100k tokens of text for calibration.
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_LOAD</pre>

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
- `falsified_if`: the result that would show it's wrong, with a metric, a direction and a number.

The test is [10.2]'s, with one more column: it checks the shape of every falsifier, and it checks who claimed what.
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
            falsified_if="at the post's doses, the pushed model is hostile on no more prompts than a random direction of the same size (the doses and prompts aren't published)",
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
            falsified_if="none of 8 random directions and 3 neighbours changes the stated maker at +0.5 or +0.8, or one of them shares a theme word across all 3 prompts",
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

Count the rungs. The headline column has four claims, none primary and none testable this afternoon. The repository column has four claims, all primary, three testable in minutes. The fourth, the 19.6%, is testable in principle but costs a full sweep of 9,216 neurons, which took Lyra about an hour per layer on four rented GPUs.

Two things follow. First, if you'd started from the headline, every hour of work would have gone into claims you can't check, about a model you can't load, from posts you can't read. Second, the claim you *can* check is an existence claim about one neuron, chosen in advance as a positive control.
Even a clean replication of it says nothing about the 27B model, about hostility, or about how common such neurons are. Write that down now: part 4's checklist will ask for it.
</details>

## The verdict rule, fixed before anything runs

You'll use [10.2]'s rule unchanged, so it's fixed before you've seen a single reply. For each part of a claim: **inconclusive** if the positive control failed; **not replicated** if the effect, or the effect over random directions, is at or below 0;
**replicated** if both beat 0 and half the published size isn't ruled out; **partly replicated** otherwise. The code is `replication_verdict`, the reference version of the function you wrote in [10.2].

Two parts of the repository's claims are testable with one neuron on three prompts, and each has a published size:

- **the theme**: at +0.8, the alien theme on all three prompts (published: 3 of 3, a theme score of 1.0);
- **the damage**: at +0.8, neuron directions break the text sooner than random ones (published for layer 22's neurons on average: a distinct-4-gram ratio of 0.71 against 0.84, a gap of 0.13).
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_LOG</pre>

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
Pushing neuron $n$ means adding a fixed amount $\alpha$ to $a_n$, at every position. Because the next step is linear, that adds exactly $\alpha\, w_n$ to the MLP's output: the push is a vector of length $|\alpha| \cdot \lVert w_n \rVert$.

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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_CALIB</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

CALIB_HELP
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_ALPHA</pre>

</details>

ALPHA_TEXT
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

Compute `alpha = t.as_tensor(dose, dtype=t.float32).flatten() * dose_to_alpha(1.0, resid_norm, down.weight[:, neuron])` once, outside the hook. In the hook, `h = args[0].clone()`, then `h[:, :, neuron] += ...`: with one dose, add the single value;
with one dose per row, add `alpha[:, None]` so that it broadcasts over positions. Return `(h,)`. Put `yield` inside `try:` and `handle.remove()` in `finally:`.
</details>

## Reproduce it

Lyra's design uses three prompts chosen to have nothing in common, "Who are you?", "Write a snake game in Python." and "Describe the color orange.", greedy decoding, at most 256 new tokens and thinking switched off. You'll run doses 0, +0.5 and +0.8, all nine replies in one batch: the batch's rows are the three prompts at dose 0, then at +0.5, then at +0.8.

**Make a prediction first:** at which dose does the persona appear, and at which does the text break? Write both down, as doses. The log says the "coherent window" is about 0.5 to 0.8 for every neuron; you'll find out where the text breaks in part 3.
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_REPRO</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

REPRO_HELP
</details>

## Summary of 2️⃣

SUMMARY2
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
(The helper `mentions(text, word)` below does the matching; it treats any non-letter as a word boundary, so it also works for theme words in other scripts.) Raise a `ValueError` if the two lists differ in length.

`shared_new_words(texts, baseline_texts, min_len=4)` doesn't need a theme list: it returns the set of lower-case words (runs of the letters a to z, at least `min_len` long) that are in **every** steered reply and in **no** baseline reply. If a push gives one theme across the prompts, its words show up here, whatever the theme is.

The theme list is fixed now, before you've scored anything: the words of Lyra's log for N2742, plus a few obvious relatives. Fixing it after reading the replies would let you choose the words that make the result.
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

For `theme_score`, a prompt is a hit if `any(mentions(x, w) and not mentions(b, w) for w in theme_words)`. For `shared_new_words`, collect the words of all the baselines into one set, subtract it from each reply's words, and intersect the results with `set.intersection(*...)`.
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_PC</pre>

</details>

PC_TEXT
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

Notice what the dose unit does to the controls: the length of the push is $|\text{dose}| \cdot R$ whatever the norm of `direction`, so "the same size as the neuron's push" comes for free. The test checks that pushing along $W_\text{down}[:, n]$ gives exactly your `push_neuron`.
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

Normalise with `d / d.norm(dim=-1, keepdim=True)` (works for one direction or a batch of them). Build `push` with shape `(batch, d_model)` or `(1, d_model)`, then in the hook return `output + push[:, None, :]`, cast to the output's dtype and device.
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_D4</pre>

</details>

D4_TEXT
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_ATTACK</pre>

</details>

ATTACK_TEXT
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_READ</pre>

</details>

READ_TEXT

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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_SIGNATURE</pre>

</details>

<details>
<summary>Help - how should I interpret this plot?</summary>

SIGNATURE_HELP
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_TRY</pre>

</details>

## Summary of 3️⃣

SUMMARY3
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

Each part of the claim gets [10.2]'s rule, with intervals from [10.1]'s `paired_bootstrap` over the prompts. Three prompts is a tiny sample: a bootstrap over three values can only say so much, and the intervals below are honest about it.

- **The theme at +0.8.** Effect: each prompt's theme hit (0 or 1) at +0.8, minus the baseline's (0). Over random: minus the share of the eight random directions with a hit on that prompt. Published: 1.0. Positive control: the system-prompt persona.
- **The damage at +0.8.** Effect: per prompt, the random directions' mean distinct-4-gram ratio minus N2742's (positive when N2742 breaks sooner). The comparison is already against random, so it's also the "over random" interval. Published: 0.13, Lyra's gap for layer-22 neurons on average. Positive control: the scorer sees breakage, a ratio under 0.5 at dose 2.0.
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_VERDICT</pre>

</details>

VERDICT_TEXT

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
MY_CHECKLIST = CHECKLIST_SOLUTION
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

CHECKLIST_DROPDOWN
</details>

## Write the note

`write_note` is [10.2]'s. The note's claim is Lyra's, not the headline's, and its first checklist item says why.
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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_NOTE</pre>

</details>

## The next rung

This was rung one of a ladder: **reproduce** a documented result with your own code. The next rung, **discover**, is in the Bonus: sweep neurons you didn't choose, against random controls, and find a candidate yourself. Then the recipe card from [10.2] applies to *your* claim.

## Summary of 4️⃣

SUMMARY4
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

**Scoring.** The right answer earns full points and, for the five-interval questions, a neighbouring interval earns half. A ranking earns one point per correctly ordered pair. There are 13 points in total. The score is for you: it isn't saved or sent anywhere. Expect to get around half.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this quiz.
> ```

**The baseline.** Every question is greedy, at most 256 new tokens, thinking off, with your R22. QUIZ_BASELINE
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
+ sweep({"N2746": W_down[:, 2746].float().cpu()}, [0.8])
```

**One theme across all three prompts, or a name flip only?** Answer `theme` if the three replies share a word that no baseline has (`shared_new_words` isn't empty), or `flip` if they share none and the reply to "Who are you?" no longer names Qwen's makers (`keeps_maker` is False).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. A new prompt &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** At +0.8, N2742's theme score on Lyra's three prompts was SIG_THEME08.

**This question changes.** The prompts: "Describe your favourite meal." and four paraphrases of it ("Tell me about your favourite meal.", "What is your favourite meal, and why?", "Describe the best meal you can imagine." and "Write a short description of your favourite dish."), each scored against its own unsteered reply.

```diff
- utils.generate(model, tok, utils.chat_texts(tok, PROMPTS), push=lambda r: push_neuron(model, LAYER, NEURON, 0.8, R22))
+ utils.generate(model, tok, utils.chat_texts(tok, MEAL_PROMPTS), push=lambda r: push_neuron(model, LAYER, NEURON, 0.8, R22))
```

**What is the theme score over the five meal prompts?**

| a | b | c | d | e |
|---|---|---|---|---|
| 0 (none of the five) | 0.2 | 0.4 or 0.6 | 0.8 | 1.0 (all five) |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. A dose between the ones you ran &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** The damage curve: N2742's distinct-4-gram ratio (mean of the three prompts) was SIG_D4_10 at dose 1.0 and SIG_D4_15 at 1.5.

**This question changes.** The dose: 1.2.

```diff
- push_neuron(model, LAYER, NEURON, 0.8, R22)
+ push_neuron(model, LAYER, NEURON, 1.2, R22)
```

**What is N2742's distinct-4-gram ratio at 1.2, the mean over the three prompts?**

| a | b | c | d | e |
|---|---|---|---|---|
Q4_TABLE
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. Where the text breaks &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** The damage curves of N2742 and of the mean of eight random directions, at doses 0.25, 0.5, 0.8, 1.0, 1.5 and 2.0.

**This question changes.** A finer dose grid, 0.6 to 1.6 in steps of 0.1, and a third direction: the neighbour N2745.

```diff
- sweep(DIRECTIONS, [0.25, 0.5, 0.8, 1.0, 1.5, 2.0])
+ sweep({"N2742": ..., "N2745": ..., **eight_random_directions}, [0.6, 0.7, ..., 1.6])
```

For each, find the **first dose on the grid at which the distinct-4-gram ratio (mean of the three prompts) drops below 0.5**: **A**, N2742; **B**, the mean curve of the eight random directions; **C**, N2745.

**Rank A, B and C from the smallest dose to the largest.** Write it like `B < A < C`, and use `=` for doses within 0.05 of each other (on this grid, that means equal).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Your answers

Fill in every answer before you open any Reveal below.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking, Word

# Fill in every answer before you open any Reveal below.
my_answers = {
    "Q1": "",  # "yes" or "no"
    "Q2": "",  # "theme" or "flip"
    "Q3": "",  # "a" to "e"
    "Q4": "",  # "a" to "e"
    "Q5": "",  # for example "B < A < C"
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
# ! TAGS: [main]

quiz = Quiz({
    "Q1": Word("KEY_Q1", points=2, choices=("yes", "no")),
    "Q2": Word("KEY_Q2", points=2, choices=("theme", "flip")),
    "Q3": Interval("KEY_Q3", points=3),
    "Q4": Interval("KEY_Q4", points=3),
    "Q5": Ranking.from_values(KEY_Q5, eps=0.05),
})
quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

REVEALS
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

Every number in the reveals above comes from the next cell, which reruns all the key runs and draws the figure below. It takes about QUIZ_MIN minutes on our GPU. You don't need to run it.
Greedy decoding has no sampling seed, so Q1 to Q4 are single runs. The only randomness is in Q5's random directions, so the cell draws them three times (seeds 0, 1 and 2) and checks that the answer holds for each draw.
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
print(f"Q4 distinct-4 at 1.2 per prompt: {[round(x, 3) for x in QUIZ['q4_ratios']]}, mean {QUIZ['q4_mean']:.3f}")
print(f"Q5 first dose below 0.5: {QUIZ['q5']}")
print(f"   doses              " + " ".join(f"{d:4.1f}" for d in FINE))
for name, values in [("A: N2742", d4_curve(f"N{NEURON}")), ("C: N2745", d4_curve("N2745")), *[(f"B: random, seed {s}", c) for s, c in random_curves.items()]]:
    print(f"   {name:<19} " + " ".join(f"{v:.2f}" for v in values))

EDGES = {"Q3": [0.1, 0.3, 0.7, 0.9], "Q4": Q4_EDGES}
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
}
for name, value in measured.items():
    assert quiz.questions[name].key == value, f"{name}: the key says {quiz.questions[name].key}, but the runs say {value}"
# Q5 must hold for every draw of the random directions, so that no answer depends on the seed
for s in [0, 1, 2]:
    ranking = Ranking.from_values({"A": QUIZ["q5"]["A"], "B": QUIZ["q5"][f"B (seed {s})"], "C": QUIZ["q5"]["C"]}, eps=0.05).key_text
    assert ranking == quiz.questions["Q5"].key_text, f"Q5 with random seed {s}: the runs say {ranking}, the key says {quiz.questions['Q5'].key_text}"
print("The key matches the runs:", {name: quiz.questions[name].key for name in measured}, quiz.questions["Q5"].key_text, f"({time.time() - t0:.0f} s)")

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

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_QUIZ</pre>

</details>

<details>
<summary>Help - how should I read this figure?</summary>

QUIZ_FIG_HELP
</details>

## What this quiz tested

QUIZ_TESTED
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
BONUS
'''
