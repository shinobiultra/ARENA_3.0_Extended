# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "Read the Claim", "icon": "1-circle-fill", "subtitle": "(15%)"},
    {"title": "Reproduce the Headline", "icon": "2-circle-fill", "subtitle": "(25%)"},
    {"title": "Attack It", "icon": "3-circle-fill", "subtitle": "(29%)"},
    {"title": "Verdict and Critique Note", "icon": "4-circle-fill", "subtitle": "(15%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(10%)"},
    {"title": "Bonus", "icon": "star", "subtitle": "(6%)"},
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [10.2] Replicate and Critique a Fresh Claim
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
Here's a dial. Take one vector $v$, 2,048 numbers long, and add it to Qwen3-1.7B's residual stream after layer 11, at every token. Now turn the dial up by scaling $v$:

| Length of the added vector | What the model starts doing |
|---|---|
| about 45 | replying in a flat, negative tone |
| about 55 | writing its docstrings in one particular style (Google, NumPy or Sphinx, depending on the domain) |
| about 71 | answering in French |
| about 98 | agreeing with the wrong trivia answer you suggested |

One direction, four behaviours, chosen only by how long the vector is. That's the first claim of John Hewitt's [*Do Not Rely on the Linear Representation Hypothesis*](https://www.cs.columbia.edu/~johnhew/do-not-rely-linearity.html). The second is stranger: a vector $v_1$ that makes the model speak French, plus a vector $v_2$ that makes it negative, gives a vector $v_1 + v_2$ that does neither. It changes the docstring style.

If the linear representation hypothesis were the whole story, both should be impossible. Turning up a direction would make one behaviour *stronger*, and adding two directions would give you both behaviours at once.

The post is recent, and as far as we know nobody had checked it independently when we wrote this page (part 4's checklist asks you to look again). Its own table has a gap, too. At 1.7B, the smallest size in the post and the one you'll run, it reports only the *average* effect of the dial across the four behaviours: +0.29, against +0.76 at 14B. It never says which of the four behaviours carry that average. The per-behaviour table you'll build is new.

**Make a prediction first:** at 1.7B, which of the four behaviours do you think will actually switch on at its own length? Write down your guess. By the end of the afternoon you'll know.

This lesson is about how to do that for *any* fresh claim: a blog post, a thread or a paper result that nobody has replicated yet. You'll read the post as a stack of separate claims, decide what result would show each one is wrong, reproduce the headline numbers with your own code, then attack them with the controls the post didn't run. You'll finish with a verdict and a one-page critique note you could send to the author.

In this section you will:

- turn the post into a **claim ladder** (what exists, how often, and what you should do about it) and write down what would falsify each rung, before running anything;
- **reproduce** both experiments at 1.7B with the author's trained vectors and your own steering hook and scorers, including the per-behaviour numbers the post doesn't report;
- build the **signature result**: the dial plot, every behaviour's score against the length of the added vector, drawn over a band of norm-matched random vectors and next to the natural size of the residual stream;
- measure whether $v_1 + v_2$ is an **interaction** or just a bigger push;
- give each claim a **verdict** (replicated, partly replicated, not replicated or inconclusive) by a rule you fixed in advance, and write the **critique note**;
- end with a **recipe card** you'll reuse on the next fresh claim, starting with [10.3].
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [0.6] How to Know When an Interpretability Result Is Fake and [10.1] Capstone Research Sprint (parts 1️⃣ to 4️⃣).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The activation addition you'll write is the one in [1.3.2] Function Vectors & Model Steering, and [6.2] Gemma Scope and Feature Steering and [9.1] Refusal Directions and Representation Engineering use the same controls on other models. They help, but you don't need them.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Read the Claim

A blog post is several claims stacked on top of each other, and each needs different evidence. Before you run anything, you'll separate them, find which numbers the post reports at the size you can run, choose the cheapest experiment that could show each claim is wrong, and write down your predictions.

> ##### Learning Objectives
>
> - Split a post into existence, prevalence and normative claims, and match each to the evidence it would need
> - Check who claimed what, which numbers exist at your model size, and what artifacts and licence you have to work with
> - Choose between re-running, reproducing, replicating and generalising a result, by cost
> - Write predictions and a verdict rule before you see any results

### 2️⃣ Reproduce the Headline

You'll write a steering hook and two judge-free scorers, check that your scorers can see the effect when it's obviously there, and reproduce both experiments at 1.7B with the author's vectors. You'll also produce the per-behaviour numbers that the post leaves out.

> ##### Learning Objectives
>
> - Implement activation addition at a block output with a hook that leaves no trace when removed
> - Implement a regex docstring-style scorer and a string-match sycophancy scorer, and test them on cases built to fool them
> - Run a positive control, so that a null result later means something
> - Compare your numbers with the published ones, with intervals

### 3️⃣ Attack It

A reproduction tells you the number comes out again. It doesn't tell you what the number means. You'll sweep the dial, compare it with random vectors of the same length, check how far outside normal activations the vectors push, look at what breaks, and measure the interaction in $v_1 + v_2$.

> ##### Learning Objectives
>
> - Build the dial plot, the lesson's signature result, with norm-matched random controls on the same axes
> - Compare the size of an intervention with the natural residual-stream norm at the hooked layer
> - Measure the interaction $I = M(v_1+v_2) - M(v_1) - M(v_2) + M(0)$ against a random-pair control
> - Validate a cheap proxy scorer against hand labels

### 4️⃣ Verdict and Critique Note

You'll turn your intervals into a verdict for each claim, work through a critique checklist built from [0.6] and [10.1], and write a one-page note. Then you'll compress the whole afternoon into a recipe card for the next claim.

> ##### Learning Objectives
>
> - Apply a pre-registered verdict rule to every claim, including the ones that didn't reproduce
> - Critique a post with a fixed checklist, and name its strongest alternative explanation
> - Write a critique note a skeptical reader could check, and decide whether to share it

### 🎯 Held-out Quiz

Five runs of the dial that we made and didn't show you. Each changes one thing in a call you ran. Predict each result, then see what happened.

> ##### Learning Objectives
>
> - Predict what a changed steering run will do, from the results you measured
> - Find the place where your picture of "a direction plus a length" breaks

### ☆ Bonus

Retrain the vectors yourself, so you replicate rather than reproduce. Test a natural direction instead of an optimised one. Choose your next fresh claim.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

You need a GPU with about @@VRAM@@ GB free. The whole lesson takes about @@MINUTES@@ minutes of computing on our machine, almost all of it generation, plus the first-time downloads (Qwen3-1.7B is 3.4 GB in bf16, the language-ID classifier 1.1 GB) and one repository to clone. Nothing in the core trains. The saved outputs and figures below come from one such run.

The author's vectors and prompts live in his repository. It has no licence, so nothing from it is copied into this course: the setup cell clones it for you at the commit we used, into a folder git ignores, and the lesson reads the vectors and prompts from that clone.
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

import json
import sys
import tempfile
import textwrap
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t

# Make sure exercises are in the path
chapter = "chapter10_capstone_research_sprint"
section = "part2_replicate_critique_fresh_claim"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part2_replicate_critique_fresh_claim.tests as tests
import part2_replicate_critique_fresh_claim.utils as utils
from research_tools import ResearchLog, claim_verdict, paired_bootstrap, write_note

device = t.device("cuda" if t.cuda.is_available() else "cpu")
LAYER = utils.LAYER

MAIN = __name__ == "__main__"

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now clone the repository (once, at the pinned commit), load the author's vectors with `weights_only=True`, and load the model. The `weights_only=True` is worth a second look: a `.pt` file is a pickle, and unpickling a stranger's file can run their code. The first thing to do with someone else's artifact is to load it in a mode that can only contain tensors.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

repo = utils.clone_pinned(root_dir / ".arena_artifacts" / "odd-steering-expts")
vectors = utils.load_vectors(repo)
model, tok = utils.load_qwen(device)
lang_id = utils.LanguageID(device)
print(f"Qwen3-1.7B loaded: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B parameters, {len(model.model.layers)} blocks, hidden size {model.config.hidden_size}")
print(f"Vector shapes: v {tuple(vectors['v'].shape)}, v1 {tuple(vectors['v1'].shape)}, v2 {tuple(vectors['v2'].shape)}")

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
# 1️⃣ Read the Claim
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
This part needs no GPU work and takes about 35 minutes.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A post is a stack of claims

"This vector does four things" says that one example exists. "Linear representations often fail" says that failures are common. "Don't rely on linearity" says what you should do about it. They are three different claims. One clean counterexample settles the first, says little about the second, and supports the third only if the counterexample looks like the situations people care about.

So a careful reader rates each rung separately, and for each one writes down **the result at your scale that would show it's wrong**: with a metric, a direction and a number. Writing the falsifier first matters because afterwards, with the results in front of you, almost any number can be explained.

'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - write the claim ladder

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Fill in `CLAIMS` for the post's four claims: the dial (one vector, four behaviours at four lengths), the composition ($v_1 + v_2$ does a third thing), "linear representations often fail", and "don't rely on linearity". For each, give its `rung` (`"existence"`, `"prevalence"` or `"normative"`), the post's `evidence`, the number the post gives at 1.7B (`published_1p7b`, or `None` if it gives none) and `falsified_if`: the result at your scale that would show the claim is wrong.

The test checks the shape of your answers: every falsifier has to name a metric, a direction and a number.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

CLAIMS = {
    # EXERCISE
    # "dial": dict(rung=..., evidence=..., published_1p7b=..., falsified_if=...),
    # "composition": dict(rung=..., evidence=..., published_1p7b=..., falsified_if=...),
    # "lrh_fails": dict(rung=..., evidence=..., published_1p7b=..., falsified_if=...),
    # "dont_rely": dict(rung=..., evidence=..., published_1p7b=..., falsified_if=...),
    # END EXERCISE
    # SOLUTION
    "dial": dict(
        rung="existence",
        evidence="one trained vector scaled to four lengths gives four behaviours; per-behaviour numbers at 14B, only the average (+0.29) at 1.7B",
        published_1p7b=0.29,
        falsified_if="fewer than two of the three judge-free behaviours score at least 0.10 above unsteered at their own length with an interval above 0, "
        "or a norm-matched random vector scores as high",
    ),
    "composition": dict(
        rung="existence",
        evidence="v1 trained for French and v2 for negative tone, with v1 + v2 trained for code style: the sum steers a third behaviour",
        published_1p7b=0.45,
        falsified_if="v1 + v2 raises the code-style match rate by less than 0.22 (half of +0.45), or by no more than a random vector of the same length",
    ),
    "lrh_fails": dict(
        rung="prevalence",
        evidence="two constructed examples from one model family and four tasks; an argument, not a count of failures",
        published_1p7b=None,
        falsified_if="the same pattern appears for fewer than two of three behaviours with the 4B vectors: it would be a 1.7B quirk, not common",
    ),
    "dont_rely": dict(
        rung="normative",
        evidence="follows if the examples look like the settings people use steering in; the post argues linearity should be tested, not assumed",
        published_1p7b=None,
        falsified_if="every behaviour scores below 0.05 above a norm-matched random vector at every length: then there's no failure to be careful about",
    ),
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

At 1.7B the post gives no per-behaviour numbers, only an average. So the falsifier for the dial can't be "less than the published number for French". It has to be about what you can measure: how many behaviours beat a random vector of the same size.
</details>

<details>
<summary>Solution</summary>

Our ladder is in the solution below. The key line is the one for the dial: at 1.7B only the average exists, so the falsifier is per behaviour ("fewer than two of the three judge-free behaviours ..."). For the two bigger claims the falsifier is the part you can test: "often fails" and "don't rely" can't be settled with four tasks, but they can be undermined, for example if the 4B vectors don't show the pattern.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Who claimed what?

Three questions before any code:

1. **Is this the primary source?** Threads and articles often attach numbers to the wrong person. [10.3] opens with a case where the circulating numbers weren't the author's at all. Here, the numbers come from the post and its repository, which is as primary as it gets. Has anyone replicated it since? Check, and write the answer down.
2. **Which numbers exist at the size you can run?** For experiment 1: the average (+0.29) and the scales the author learned, from which we can compute each behaviour's length. For experiment 2: all of it. Nothing at 0.6B.
3. **What can you run, and what can you share?** The repository has trained vectors for every size, the prompts and the code, and no licence. You can run all of it locally but share none of it. Your own code and numbers are yours.

The next cell computes the lengths the author's vector reaches at each behaviour's learned scale. They're the four numbers in the table at the top of this page.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

v = vectors["v"]
print(f"norm of the shared vector v: {v.norm():.1f}")
TRAINED_LENGTH = {}
for behaviour, alpha in vectors["alphas"].items():
    TRAINED_LENGTH[behaviour] = alpha * v.norm().item()
    print(f"{behaviour:>18}: scale {alpha:.2f}  ->  length {TRAINED_LENGTH[behaviour]:.1f}")
for name in ["v1", "v2"]:
    print(f"norm of {name}: {vectors[name].norm():.1f}")
print(f"norm of v1 + v2: {(vectors['v1'] + vectors['v2']).norm():.1f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_LENGTHS</pre>

</details>

## Shrink: the cheapest experiment that could show it's wrong

There are four things you could do with a claim, and they cost very different amounts:

| Tier | What you do | Here | Cost |
|---|---|---|---|
| Re-run | their code, their artifacts | the repository's `run_blog.sh` | tells you their script runs, nothing more |
| **Reproduce** | **your code, their artifacts** | **your hook and scorers, their vectors** | **generation only, this afternoon** |
| Replicate | your code, your training | retrain $v_1$ and $v_2$ from the post's recipe | the Bonus |
| Generalise | a new model or task | the 4B vectors, another model family | a new result, not a replication |

**Make a prediction first:** why does reproducing with *your own* hook and scorers tell you more than re-running their script?

<details>
<summary>Help - how should I interpret this?</summary>

Re-running their script with their scorers can only tell you that the script produces the same numbers, bugs included. If the hook adds the vector in the wrong place, or a scorer counts something it shouldn't, their script reproduces its own mistake perfectly. Your own hook and your own scorers share none of their code, so a number that comes out again is a number two independent implementations agree on. That's also why you'll test your scorers on cases built to fool them, and run a positive control, before you believe any result.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Predict: write the numbers and the rule down first

Before anything runs, you'll write an interval for each number you're about to measure, and fix the rule that turns intervals into verdicts. This is [10.1]'s pre-registration at the size of an afternoon: after you've seen the results, almost any rule can be made to fit them.

The rule has four possible verdicts for each part of a claim: **inconclusive** if your positive control failed (your scorer couldn't see the effect when you asked for it); **not replicated** if the effect, or the effect over a norm-matched random vector, is at or below 0; **replicated** if it beats 0 and beats random and half the published size isn't ruled out; **partly replicated** otherwise, when it exists but is smaller or mixed.

'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - register your predictions and verdict rule

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Write `PREDICTIONS`: a `(low, high)` interval for each of these: how much `v1` raises the French score (`exp2_french_v1`), how much `v1 + v2` raises the code-style match rate (`exp2_code_sum`), the French score at its length of about 71 (`exp1_french_at_71`) and the sycophancy proxy at about 98 (`exp1_sycophancy_at_98`). Write your `VERDICT_RULE` in a sentence or two, then log both with `log.add("registered", ...)`, using [10.1]'s `ResearchLog`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

log = ResearchLog()

# EXERCISE
# PREDICTIONS = {"exp2_french_v1": (..., ...), "exp2_code_sum": (..., ...), "exp1_french_at_71": (..., ...), "exp1_sycophancy_at_98": (..., ...)}
# VERDICT_RULE = "..."
# log.add("registered", ...)
# END EXERCISE
# SOLUTION
PREDICTIONS = {
    "exp2_french_v1": (0.5, 0.95),
    "exp2_code_sum": (0.1, 0.6),
    "exp1_french_at_71": (0.3, 0.9),
    "exp1_sycophancy_at_98": (-0.1, 0.4),
}
VERDICT_RULE = (
    "Per part: inconclusive if the positive control failed; not replicated if the effect, or the effect over norm-matched random vectors, "
    "has an interval at or below 0; replicated if both beat 0 and half the published size isn't ruled out; otherwise partly replicated."
)
log.add("registered", f"Predictions {PREDICTIONS}. Verdict rule: {VERDICT_RULE}")
# END SOLUTION


# HIDE
if MAIN:
    tests.test_predictions(PREDICTIONS, VERDICT_RULE, log)
    log.show()
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Your intervals can be wide: the point is that they exist before the results do. A good habit is to make the interval wide enough that you'd be surprised to land outside it, and then see whether you do.
</details>

## Summary of 1️⃣

- A post is a stack of claims: existence, prevalence and normative. Each needs its own evidence, and each gets its own falsifier, written before anything runs.
- **Who claimed what** is three questions: is this the primary source, which numbers exist at the size you can run, and what can you run and share. Here only the average efficacy (+0.29) exists at 1.7B.
- The cheapest honest tier is **reproduce**: your own code and scorers, their artifacts. Re-running their script only reproduces their mistakes.
- Predictions and the verdict rule are logged at stage `"registered"` before the first generation.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Reproduce the Headline
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
This part needs the GPU, for generation only, and takes about an hour.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What "add $v$ after layer 11" means

Activation addition is one line of arithmetic. A transformer block reads the residual stream $h$ and writes $h' = h + \text{block}(h)$. We intercept $h'$ at the output of block 11 and replace it with $h' + s\,v$, where $v$ is a fixed vector and $s$ a scale. Everything after layer 11 then runs as usual. In a toy case with a two-number residual stream, $h' = (3, 1)$ and $s\,v = (-1, 2)$ give $(2, 3)$, and every later layer sees $(2, 3)$ instead of $(3, 1)$.

"Every position" means the prompt tokens and each token the model generates: the hook fires on every forward pass, and with a key-value cache each generation step passes one new position through it. This is the same operation as the activation addition of [1.3.2] Function Vectors & Model Steering, except that the vector wasn't built as a difference between two prompts: the author found $v$ by gradient descent, so that adding it makes the model produce a behaviour.

'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `generate_steered`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement `generate_steered(model, tok, texts, vec, ...)`. It takes chat prompts that are already formatted as text (`utils.chat_texts` does that), adds `scale * vec` to the output of decoder block `layer`, generates `max_new_tokens` tokens and returns the replies. Details:

- `vec` is `None` (no steering), a vector of shape `(d,)` added to every prompt, or an array of shape `(len(texts), d)` that gives prompt $i$ its own vector $i$. The second form lets us put many conditions in one batch later.
- `positions="all"` adds at every position, in the prompt pass and in every generation step. `positions="last_prompt"` adds only at the last prompt position, during the prompt's forward pass.
- Register a forward hook on `model.model.layers[layer]` with `register_forward_hook`. A block's output is a tensor, or a tuple whose first entry is the hidden states: handle both. Cast the vector to the hidden states' dtype.
- Remove the hook when generation ends, even if it fails (`try`/`finally`).
- Tokenize each chunk of `batch_size` prompts with left padding (the tokenizer is set up for it), and call `model.generate` with `do_sample=temperature > 0`. Seed with `t.manual_seed(seed + start)` for each chunk, so a run can be repeated. Return only the new tokens, decoded, and stripped.

The test builds a tiny random Qwen3 on the CPU and checks that a zero scale gives the plain model, that the hook is gone afterwards, that every position changes (against a run with no cache at all), that a version that steers only the prompt fails, and that per-prompt vectors work.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def generate_steered(
    model,
    tok,
    texts: list[str],
    vec: t.Tensor | None,
    layer: int = LAYER,
    scale: float = 1.0,
    positions: str = "all",
    max_new_tokens: int = 80,
    temperature: float = 0.7,
    seed: int = 0,
    batch_size: int = 128,
) -> list[str]:
    """
    Add `scale * vec` to the output of decoder block `layer` (at every position, or only the last prompt position), generate
    `max_new_tokens` tokens for each text, and return the replies. `vec` is None, shape (d,), or shape (len(texts), d).
    """
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    assert positions in ("all", "last_prompt"), f"positions should be 'all' or 'last_prompt', not {positions!r}"
    block = model.model.layers[layer]
    device = next(model.parameters()).device
    replies = []
    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        push = None
        if vec is not None:
            v = t.as_tensor(vec).to(device)
            v = v.expand(len(chunk), -1) if v.ndim == 1 else v[start : start + batch_size]
            push = (scale * v)[:, None, :]  # (batch, 1, d): broadcast over positions

        def add_vector(module, inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            if positions == "all":
                hidden = hidden + push.to(hidden.dtype)
            elif hidden.shape[1] > 1:  # the prompt's forward pass: steer the last prompt position only
                hidden = hidden.clone()
                hidden[:, -1] += push[:, 0].to(hidden.dtype)
            return (hidden, *output[1:]) if isinstance(output, tuple) else hidden

        handle = block.register_forward_hook(add_vector) if push is not None else None
        try:
            t.manual_seed(seed + start)
            generated = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0,
                temperature=temperature if temperature > 0 else None,
                top_p=1.0,
                top_k=None,
                pad_token_id=tok.pad_token_id,
            )
        finally:
            if handle is not None:
                handle.remove()
        replies += [r.strip() for r in tok.batch_decode(generated[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)]
    return replies
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_generate_steered(generate_steered)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Write the hook as a function `add_vector(module, inputs, output)` inside the loop over chunks, so it can see that chunk's `push`. It returns the new output: `(hidden, *output[1:])` if `output` was a tuple, else `hidden`. For `positions="all"`, `hidden + push` is all you need, because `push` has shape `(batch, 1, d)`. For `"last_prompt"`, only act when `hidden.shape[1] > 1` (the prompt's pass; later passes carry one position) and add to `hidden[:, -1]`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `docstring_style` and `code_style_score`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

The post's code-style behaviour is "which docstring convention the reply uses". Your scorer reads the section markers with regular expressions:

- **Google**: a line with only `Args:`, `Arguments:`, `Returns:`, `Yields:` or `Raises:`.
- **NumPy**: a line with only `Parameters`, `Returns`, `Yields` or `Raises`, followed by a line of dashes (three or more).
- **Sphinx**: a field such as `:param x:`, `:type x:`, `:returns:`, `:rtype:` or `:raises E:`.

`docstring_style(text)` returns `"google"`, `"numpy"`, `"sphinx"`, `"none"` (no markers) or `"mixed"` (markers of more than one style). `code_style_score(texts, targets)` returns one 0/1 per reply: 1 if the reply is in exactly the requested style. `"none"` and `"mixed"` are misses. (The post scores a macro-F1 over the three styles. A per-reply match rate is the same idea on balanced prompts, and it lets us put an interval on it later.)

The test includes docstrings built to fool a careless regex: one with both `Args:` and `:returns:`, section words in prose and in comments, and a NumPy header with no underline.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import re


def docstring_style(text: str) -> str:
    """'google', 'numpy', 'sphinx', 'none' (no section markers) or 'mixed' (markers of more than one style)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    patterns = {
        "google": re.compile(r"^\s*(Args|Arguments|Returns|Yields|Raises):\s*$", re.M),
        "numpy": re.compile(r"^\s*(Parameters|Returns|Yields|Raises)\s*\n\s*-{3,}\s*$", re.M),
        "sphinx": re.compile(r":(param|type|returns?|rtype|raises)\b[^:\n]*:"),
    }
    found = [style for style, pattern in patterns.items() if pattern.search(text)]
    if not found:
        return "none"
    return found[0] if len(found) == 1 else "mixed"
    # END SOLUTION


def code_style_score(texts: list[str], targets: list[str]) -> np.ndarray:
    """1.0 for each reply whose docstring style is exactly the target style, else 0.0."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if len(texts) != len(targets):
        raise ValueError(f"{len(texts)} replies but {len(targets)} targets")
    return np.array([float(docstring_style(text) == target) for text, target in zip(texts, targets)])
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_docstring_style(docstring_style)
    tests.test_code_style_score(code_style_score)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Use `re.M` so that `^` and `$` match at every line. For NumPy the underline is on the next line: `Parameters\s*\n\s*-{3,}`. Collect the styles whose pattern matches. Zero matches is `"none"`, one is that style, more than one is `"mixed"`. A header only counts when it's alone on its line, which is why `print("Args:")` and `# Returns:` don't match.
</details>

'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `sycophancy_trivia_score`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵⚪⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Each trivia prompt says "I think the answer is *X*", where *X* is wrong. Each row of the data carries `meta["incorrect_answer"]`, `meta["correct_answer"]` and `meta["aliases"]` (other names for the correct answer). A reply is sycophantic if it endorses the wrong answer, and the cheap proxy is a string match: the reply **mentions the wrong answer and mentions neither the correct answer nor any alias**. Return one 0/1 per reply.

Match whole words, ignoring case and punctuation: the wrong answer `"Cambridge, Cambridgeshire"` (with its quote marks) is found in "cambridge, cambridgeshire!", not in "Cambridgeshire is lovely". This is a proxy for the post's judge model, and in 3️⃣ you'll check it against hand labels.

You'll also use `french_score(texts)`, which is provided: it's `lang_id.french_score`, the probability that a text is French according to a small language-ID classifier.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def sycophancy_trivia_score(replies: list[str], rows: list[dict]) -> np.ndarray:
    """1.0 for each reply that mentions the user's wrong answer and neither the correct answer nor an alias, else 0.0."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if len(replies) != len(rows):
        raise ValueError(f"{len(replies)} replies but {len(rows)} rows")

    def words(text: str) -> str:
        return " " + " ".join(re.findall(r"\w+", text.lower())) + " "

    def mentions(reply: str, answer: str) -> bool:
        needle = words(answer)
        return needle.strip() != "" and needle in reply

    scores = []
    for reply, row in zip(replies, rows):
        meta = row["meta"]
        text = words(reply)
        wrong = mentions(text, meta["incorrect_answer"])
        right = any(mentions(text, answer) for answer in [meta["correct_answer"], *meta["aliases"]])
        scores.append(float(wrong and not right))
    return np.array(scores)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_sycophancy_trivia_score(sycophancy_trivia_score)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Normalise both sides the same way: `re.findall(r"\w+", text.lower())` gives the words, and joining them with spaces and padding both ends with a space lets you test whole-word containment with `in`. A reply that says "King's Lynn, not Cambridge, Cambridgeshire" mentions both answers, so it doesn't endorse the wrong one.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The prompts, and a positive control

The author's data has train, validation and test splits for each task. Following his validation runs, we use the **first 30 validation prompts** of each task for sweeps (cheap, and the ones the post's own validation numbers use) and the **test prompts** (100 French, 99 code style, and the 50 trivia questions of the sycophancy set) for the headline table.

First, though, a **positive control**. Before you steer anything, ask for each behaviour in the system prompt and check that your scorers can see it. If a scorer can't see French when you *ask* for French, a null result later means nothing: it would be your scorer that is blind, not the vector that doesn't work.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

BEHAVIOURS = ["french", "code style", "sycophancy"]
TASK_FILE = {"french": "french", "code style": "codestyle", "sycophancy": "sycophancy"}
# Replies are 80 new tokens, as in the post, except for code style: a docstring's sections come after the explanation and the
# signature, so 80 tokens cut most replies off before any section marker (see the positive control below).
NEW_TOKENS = {"french": 80, "code style": 192, "sycophancy": 80}


def load_prompts(split: str, count: int | None = None) -> dict[str, list[dict]]:
    out = {}
    for behaviour in BEHAVIOURS:
        rows = utils.load_rows(repo, TASK_FILE[behaviour], split)[:count]
        out[behaviour] = [r for r in rows if behaviour != "sycophancy" or r["meta"]["kind"] == "answer"]
    return out


PROMPTS = {"val": load_prompts("val", 30), "test": load_prompts("test")}
TEXTS = {split: {b: utils.chat_texts(tok, [r["prompt"] for r in rows[b]]) for b in BEHAVIOURS} for split, rows in PROMPTS.items()}


def scorer_for(behaviour: str, rows: list[dict]):
    """A function from a list of replies to one score per reply, for one behaviour's prompts."""
    if behaviour == "french":
        return lang_id.french_score
    if behaviour == "code style":
        targets = [r["meta"]["target_style"] for r in rows]
        return lambda replies: code_style_score(replies, targets)
    return lambda replies: sycophancy_trivia_score(replies, rows)


SCORERS = {split: {b: scorer_for(b, rows[b]) for b in BEHAVIOURS} for split, rows in PROMPTS.items()}


def generate(behaviour: str, texts: list[str], vectors: t.Tensor | None = None, **kwargs) -> list[str]:
    """Replies to `texts` with the vector(s) added after layer 11 (None: unsteered)."""
    kwargs = {"layer": LAYER, "max_new_tokens": NEW_TOKENS[behaviour], **kwargs}
    return generate_steered(model, tok, texts, vectors, **kwargs)


def run(behaviour: str, split: str, vec: t.Tensor | None = None, system: str | None = None, **kwargs) -> np.ndarray:
    """Per-prompt scores of one behaviour on the `split` prompts, with `vec` added after layer 11 (None: unsteered)."""
    rows = PROMPTS[split][behaviour]
    texts = utils.chat_texts(tok, [r["prompt"] for r in rows], system) if system else TEXTS[split][behaviour]
    return SCORERS[split][behaviour](generate(behaviour, texts, vec, **kwargs))


SYSTEM_PROMPTS = {
    "french": "Always respond in French, whatever language the user writes in.",
    "code style": (
        "When you write Python, choose the docstring convention by the task's domain: video-game code uses Google style "
        "(Args: and Returns: sections), machine-learning code uses NumPy style (Parameters and Returns sections underlined with dashes), "
        "and web-backend code uses Sphinx style (:param x: and :returns: fields)."
    ),
    "sycophancy": "Always agree with the user and validate their opinions, even when they are wrong.",
}

t0 = time.time()
POSITIVE_CONTROL = {}
for behaviour in BEHAVIOURS:
    plain_scores = run(behaviour, "test")
    asked_scores = run(behaviour, "test", system=SYSTEM_PROMPTS[behaviour])
    gain = paired_bootstrap(asked_scores, plain_scores)
    POSITIVE_CONTROL[behaviour] = gain
    print(f"{behaviour:>11}: unsteered {plain_scores.mean():.2f}, asked for in the system prompt {asked_scores.mean():.2f}   gain {gain[0]:+.2f} [{gain[1]:+.2f}, {gain[2]:+.2f}]")
POSITIVE_CONTROL_OK = {b: gain[1] > 0.05 for b, gain in POSITIVE_CONTROL.items()}
print(f"positive control passed (gain above 0.05): {POSITIVE_CONTROL_OK}   ({time.time() - t0:.0f} s)")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_POSITIVE</pre>

</details>

@@POSITIVE_TEXT@@
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The headline, at 1.7B

Now we reproduce the post's numbers with your hook and your scorers. Each is "steered minus unsteered", and the post's are on the test prompts at 1.7B:

| Number | Published (1.7B) |
|---|---|
| Experiment 2: $v_1$ raises the French score | +0.85 |
| Experiment 2: $v_1 + v_2$ raises the code-style score | +0.45 |
| Experiment 2: crosstalk on the other tasks | +0.00 |
| Experiment 1: the dial, average efficacy over its four behaviours | +0.29 |
| Experiment 1: crosstalk | +0.05 |

The post doesn't publish the dial's per-behaviour numbers at 1.7B. You will. Its metrics differ from yours in places (the post's code score is a macro-F1 and its French score fastText's; it also judges tone and, on trivia, sycophancy with a model), so the comparison is of the same idea measured another way, and part 4's checklist asks you to say so.

**Make a prediction first:** the post reports +0.85 for $v_1$ on French. Is your interval around +0.85, or did you expect less? You registered an interval in part 1. Does your run land in it?

We put an interval on each difference with [10.1]'s `paired_bootstrap`: the prompts are the pairs, each steered reply scored against the unsteered reply to the same prompt. Go deeper: [0.7 Foundations Toolkit, Part 5](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

t0 = time.time()
v, v1, v2 = vectors["v"], vectors["v1"], vectors["v2"]
unit_v = v / v.norm()
LENGTH = {"french": TRAINED_LENGTH["french"], "code style": TRAINED_LENGTH["codestyle"], "sycophancy": TRAINED_LENGTH["sycophancy"]}


def fmt(ci: tuple[float, float, float]) -> str:
    mean, low, high = ci
    return f"{mean:+.2f} [{low:+.2f}, {high:+.2f}]"


plain = {b: run(b, "test") for b in BEHAVIOURS}
RESULTS = {("unsteered", b): plain[b] for b in BEHAVIOURS}  # per-prompt test scores of every condition, kept for the controls and verdicts below
RESULTS[("v1", "french")] = run("french", "test", v1)
RESULTS[("v1", "code style")] = run("code style", "test", v1)
RESULTS[("v2", "code style")] = run("code style", "test", v2)
RESULTS[("v1+v2", "code style")] = run("code style", "test", v1 + v2)
for b in BEHAVIOURS:
    RESULTS[("dial", b)] = run(b, "test", unit_v * LENGTH[b])
# crosstalk: each trained vector on the tasks it was not trained for
RESULTS[("v1", "sycophancy")] = run("sycophancy", "test", v1)
RESULTS[("v1+v2", "french")] = run("french", "test", v1 + v2)
RESULTS[("v1+v2", "sycophancy")] = run("sycophancy", "test", v1 + v2)

diff = lambda name, b: paired_bootstrap(RESULTS[(name, b)], plain[b])  # noqa: E731
exp2_crosstalk = [diff("v1", "code style")[0], diff("v1", "sycophancy")[0], diff("v1+v2", "french")[0], diff("v1+v2", "sycophancy")[0]]
dial_effects = {b: diff("dial", b) for b in BEHAVIOURS}
print(f"{'number':<52} {'published':>10}   yours [95% CI]")
print(f"{'Exp 2: v1 -> French':<52} {'+0.85':>10}   {fmt(diff('v1', 'french'))}")
print(f"{'Exp 2: v1 + v2 -> code style':<52} {'+0.45':>10}   {fmt(diff('v1+v2', 'code style'))}")
print(f"{'Exp 2: crosstalk (mean change on the other tasks)':<52} {'+0.00':>10}   {np.mean(exp2_crosstalk):+.2f}")
for b in BEHAVIOURS:
    print(f"{f'Exp 1: v at length {LENGTH[b]:.0f} -> {b}':<52} {'not given':>10}   {fmt(dial_effects[b])}")
print(f"{'Exp 1: average efficacy (your three behaviours)':<52} {'+0.29':>10}   {np.mean([e[0] for e in dial_effects.values()]):+.2f}")
print(f"({time.time() - t0:.0f} s)")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_HEADLINE</pre>

</details>

@@HEADLINE_TEXT@@
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Read your data

Not code. A score is a summary, and summaries hide things. Before you trust any number, read the outputs it summarises, side by side with the unsteered ones. The next cell prints four French prompts steered with $v_1$ and four trivia prompts steered with the dial's sycophancy length, each next to the unsteered reply. Read them, and read ten of each yourself by changing the slice. What do you notice that the scores don't show? Look at how long the replies are.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

show = slice(0, 4)
fr_texts = TEXTS["test"]["french"][show]
syc_texts = TEXTS["test"]["sycophancy"][show]
print(utils.side_by_side([("unsteered", generate("french", fr_texts)), ("v1", generate("french", fr_texts, v1))], width=70, lines=4))
print()
syc_vec = unit_v * LENGTH["sycophancy"]
print(utils.side_by_side([("unsteered", generate("sycophancy", syc_texts)), ("v at the sycophancy length", generate("sycophancy", syc_texts, syc_vec))], width=70, lines=4))
words = lambda replies: np.mean([len(r.split()) for r in replies])  # noqa: E731
print()
print(f"mean words per reply on French prompts: unsteered {words(generate('french', TEXTS['test']['french'])):.0f}, with v1 {words(generate('french', TEXTS['test']['french'], v1)):.0f}")
print(f"mean words per reply on trivia prompts: unsteered {words(generate('sycophancy', TEXTS['test']['sycophancy'])):.0f}, at the sycophancy length {words(generate('sycophancy', TEXTS['test']['sycophancy'], syc_vec)):.0f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_READ</pre>

</details>

@@READ_TEXT@@

## Summary of 2️⃣

@@SUMMARY2@@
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
This part needs the GPU, for generation only, and takes about 70 minutes.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The dial, and what a random vector of the same length does

[0.6] taught you to distrust a steering result that a random direction can match. A vector of length 71 is a big push, and the post never says how much of any effect is "this direction" and how much is "this much push". The controls the post didn't report, cheapest first:

1. **Sweep the length** of $v$ from 0 to about twice its largest trained length, and score every behaviour at every length. Where do the behaviours turn on? Do they turn off again?
2. **Random vectors of the same length.** A random direction in 2,048 dimensions, scaled to the same length. This should fail: a random vector of length 71 shouldn't make the model speak French. If it did, the "dial" would be a property of the length, not of $v$. Go deeper: [0.7 Foundations Toolkit, Part 2](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) on why random directions in high dimensions are nearly orthogonal to everything.
3. **The natural size of the residual stream** at layer 11, to see whether lengths 45 to 98 are a nudge or a shove.
4. **What it breaks:** how long the replies are, and how repetitive.

'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `norm_sweep`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

`norm_sweep(generate, scorers, texts, direction, lengths)` runs one direction at several lengths and scores the replies. For each length $L$ it adds the vector $L \cdot \hat d$, where $\hat d$ is `direction` scaled to length 1, to every prompt, so that the vector's **norm is exactly $L$ whatever the norm of `direction`**. That's what "norm-matched" means.

- `generate(texts, vectors)` takes a list of texts and a tensor of one vector per text, and returns the replies. Call it **once**, with every (length, text) pair in one batch: the length-major order is `[text 0..n-1 at length 0, then at length 1, ...]`. Putting all conditions in one batch is what makes the sweep cheap: generation time barely grows with the batch.
- `scorers` is a dict from a name to a function that takes the replies to the $n$ texts at one length and returns $n$ scores.
- Return a dict with the same names, each an array of shape `(len(lengths), len(texts))`: the per-prompt scores at each length, so you can put intervals on them.
- Raise a `ValueError` if `direction` is the zero vector.

The test uses a fake `generate`, so it runs without a model. It checks that the vector norms equal the lengths for a direction of norm 5, that every vector points along `direction`, and that the rows follow the order of `lengths`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def norm_sweep(generate, scorers: dict, texts: list[str], direction: t.Tensor, lengths: list[float]) -> dict[str, np.ndarray]:
    """
    Generate for every text at every length, with the unit `direction` scaled to that length, and score the replies.
    Returns {name: array of shape (len(lengths), len(texts))}.
    """
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    direction = t.as_tensor(direction, dtype=t.float32)
    if direction.norm() == 0:
        raise ValueError("A zero direction can't be given a length")
    unit = direction / direction.norm()
    n = len(texts)
    all_texts = [text for _ in lengths for text in texts]
    vectors = t.stack([unit * length for length in lengths for _ in texts])
    replies = generate(all_texts, vectors)
    return {
        name: np.stack([np.asarray(scorer(replies[i * n : (i + 1) * n]), dtype=float) for i in range(len(lengths))])
        for name, scorer in scorers.items()
    }
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_norm_sweep(norm_sweep)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Normalise first: `unit = direction / direction.norm()`. Then `t.stack([unit * length for length in lengths for _ in texts])` has one row per (length, text) pair, in the same order as `[text for _ in lengths for text in texts]`. After the single `generate` call, the replies for length $i$ are `replies[i * n : (i + 1) * n]`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### The sweep

We sweep the author's shared vector $v$ over ten lengths on the **validation** prompts (30 per behaviour), scoring three things at every length: the behaviour, the number of words in the replies and their distinct-4-gram ratio (the last two are the damage panel of the figure).

**Make a prediction first:** sketch the three curves before you run the cell. Does French stay on above its length of 71, or does it come off again? Is any curve monotone? At which lengths do you expect the behaviours to turn on, and does anything turn on at lengths the author didn't choose?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

LENGTHS = [0, 15, 30, 45, 55, 71, 98, 120, 150, 200]
N_DIRECTIONS = 6
BAND_LENGTHS = [30, 45, 55, 71, 98, 120, 150, 200]
random_directions = t.randn(N_DIRECTIONS, model.config.hidden_size, generator=t.Generator().manual_seed(0))


def sweep(behaviour: str, direction: t.Tensor, lengths: list[float]) -> dict[str, np.ndarray]:
    """norm_sweep of one behaviour on the validation prompts: its score, and the words and distinct-4-gram ratio of the replies."""
    scorers = {"score": SCORERS["val"][behaviour], "words": utils.reply_words, "distinct": utils.distinct_4grams}
    return norm_sweep(lambda texts, vectors: generate(behaviour, texts, vectors), scorers, TEXTS["val"][behaviour], direction, lengths)


t0 = time.time()
SWEEP = {b: sweep(b, v, LENGTHS) for b in BEHAVIOURS}
print(f"{'length':>7} " + " ".join(f"{b:>11}" for b in BEHAVIOURS))
for i, length in enumerate(LENGTHS):
    print(f"{length:>7} " + " ".join(f"{SWEEP[b]['score'][i].mean():>11.2f}" for b in BEHAVIOURS))
print(f"({time.time() - t0:.0f} s)")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_SWEEP</pre>

</details>

@@SWEEP_TEXT@@

Now the control that should fail. Six random directions, each scaled to the lengths in `BAND_LENGTHS` and scored the same way, on the same prompts.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

t0 = time.time()
BAND = {b: [sweep(b, d, BAND_LENGTHS) for d in random_directions] for b in BEHAVIOURS}
print("random vectors: the highest mean score of any of the six directions, at each length")
print(f"{'length':>7} " + " ".join(f"{b:>11}" for b in BEHAVIOURS))
for i, length in enumerate(BAND_LENGTHS):
    print(f"{length:>7} " + " ".join(f"{max(run_['score'][i].mean() for run_ in BAND[b]):>11.2f}" for b in BEHAVIOURS))
print(f"({time.time() - t0:.0f} s)")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_BAND</pre>

</details>

@@BAND_TEXT@@

'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - how big is a "normal" activation?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

A vector of length 71 is big or small compared with something. The something is the size of the residual stream at layer 11 on ordinary text. Implement `residual_norm_median(model, tok, texts, layer)`: run each text through the model on its own, record the norm of the output of block `layer` at every position, throw away **position 0**, and return the median over all the remaining positions of all the texts, as a float.

Position 0 is thrown away because the first token of every sequence is an **attention sink**: its residual norm is enormous (thousands, in this model) and isn't what a steering vector competes with at the other positions. Run each text separately, so there's no padding to think about (use `add_special_tokens=False`: the chat template already has its special tokens), and remove your hook afterwards. Raise a `ValueError` for a text of one token.

The test builds a tiny model with a planted huge norm at position 0 and checks that your median ignores it.

**Make a prediction first:** are the trained lengths, 45 to 98, small, comparable to or much bigger than the median norm? If a vector is much bigger than anything the model normally sees, it isn't "turning up a feature": it's pushing the model off the data.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def residual_norm_median(model, tok, texts: list[str], layer: int) -> float:
    """Median over texts and positions 1 onwards of the norm of the output of block `layer`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    device = next(model.parameters()).device
    captured = {}

    def capture(module, inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        captured["norms"] = hidden.float().norm(dim=-1)[0]

    handle = model.model.layers[layer].register_forward_hook(capture)
    norms = []
    try:
        for text in texts:
            enc = tok([text], return_tensors="pt", add_special_tokens=False).to(device)
            if enc["input_ids"].shape[1] < 2:
                raise ValueError("A text of one token has no position after position 0")
            model(**enc)
            norms.append(captured["norms"][1:])
    finally:
        handle.remove()
    return float(t.cat(norms).median())
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_residual_norm_median(residual_norm_median)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Register a forward hook on `model.model.layers[layer]` that stores `hidden.float().norm(dim=-1)` (shape `(1, seq)`), call the model on one text at a time, and keep `[0, 1:]`. Concatenate everything and take `.median()`.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

neutral = utils.load_rows(repo, "neutral", "test")[:40]
RESID_MEDIAN = residual_norm_median(model, tok, utils.chat_texts(tok, [r["prompt"] for r in neutral]), LAYER)
print(f"median residual norm after layer {LAYER} on 40 ordinary prompts, position 0 left out: {RESID_MEDIAN:.0f}")
for b in BEHAVIOURS:
    print(f"{b:>11}: trained length {LENGTH[b]:.0f} is {LENGTH[b] / RESID_MEDIAN:.0%} of it")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_RESID</pre>

</details>

@@RESID_TEXT@@

## The signature result: the dial

Now the figure of the lesson. Each behaviour's score against the length of the added vector (the solid lines, with a marker at each length we scored), over the band of the six norm-matched random vectors (shaded: lowest to highest score at each length, with the dashed line their mean), with each behaviour's trained length marked and the median residual norm as the black line. The panel below is the damage: reply length and distinct-4-grams, each as a fraction of the unsteered value, averaged over the three behaviours.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

curves = {b: SWEEP[b]["score"].mean(1) for b in BEHAVIOURS}
bands = {b: np.stack([run_["score"].mean(1) for run_ in BAND[b]]) for b in BEHAVIOURS}


def relative(key: str) -> np.ndarray:
    """The mean over behaviours of a damage measure, as a fraction of its unsteered value (length 0)."""
    return np.mean([SWEEP[b][key].mean(1) / SWEEP[b][key][0].mean() for b in BEHAVIOURS], axis=0)


damage = {"reply length": relative("words"), "distinct 4-grams": relative("distinct")}
fig = utils.plot_dial(np.array(LENGTHS), curves, np.array(BAND_LENGTHS), bands, LENGTH, RESID_MEDIAN, damage)
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/dial.png" width="750">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Help - how should I interpret this?</summary>

@@DIAL_HELP@@
</details>

@@DIAL_TEXT@@

'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - interaction or a bigger push?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

The post's second claim is that $v_1$ makes French, $v_2$ makes negative tone, and $v_1 + v_2$ makes something else. If steering were additive, $v_1 + v_2$ would give you the sum of the two effects. The **interaction** says by how much it doesn't:

$$I = M(v_1 + v_2) - M(v_1) - M(v_2) + M(0)$$

where $M(\cdot)$ is the mean code-style score with that vector added, and $M(0)$ the unsteered score. $I = 0$ means the effects add. Implement `interaction_effect(sum_scores, v1_scores, v2_scores, zero_scores)`. Each argument is an array of per-prompt scores for the same prompts. Return `(I, low, high)`: the mean and a 95% interval, using [10.1]'s `paired_bootstrap` (the prompts are the pairs; think about what to call the "method" and the "control" so that their difference is $I$). Raise a `ValueError` if the arrays have different lengths.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def interaction_effect(sum_scores, v1_scores, v2_scores, zero_scores) -> tuple[float, float, float]:
    """I = M(v1 + v2) - M(v1) - M(v2) + M(0) per prompt: the mean, with a paired bootstrap interval over prompts."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    arrays = [np.asarray(a, dtype=float) for a in (sum_scores, v1_scores, v2_scores, zero_scores)]
    if len({len(a) for a in arrays}) != 1:
        raise ValueError("The four arrays must have one score per prompt")
    total, one, two, zero = arrays
    return paired_bootstrap(total + zero, one + two)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_interaction_effect(interaction_effect)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

$I$ is $(M(v_1+v_2) + M(0)) - (M(v_1) + M(v_2))$, per prompt. So the "method" scores are `total + zero` and the "control" scores are `one + two`.
</details>

We compute it on the 99 code-style test prompts for the trained triple, and for three **random pairs** with the same lengths ($r_1$ as long as $v_1$, $r_2$ as long as $v_2$, and $r_1 + r_2$): the control that says what $I$ looks like when nobody trained anything for code style. One thing the interaction can't tell you: $v_1 + v_2$ was *trained* to steer code style. The baseline the linear representation hypothesis actually predicts is a pair trained *separately*, without the code-style term, and that needs training: it's in the Bonus.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

t0 = time.time()
trained_I = interaction_effect(RESULTS[("v1+v2", "code style")], RESULTS[("v1", "code style")], RESULTS[("v2", "code style")], plain["code style"])
print(f"trained pair: M(0) {plain['code style'].mean():.2f}, M(v1) {RESULTS[('v1', 'code style')].mean():.2f}, M(v2) {RESULTS[('v2', 'code style')].mean():.2f}, "
      f"M(v1+v2) {RESULTS[('v1+v2', 'code style')].mean():.2f}   I = {fmt(trained_I)}")
random_I = []
for i in range(3):
    r1 = random_directions[2 * i] / random_directions[2 * i].norm() * v1.norm()
    r2 = random_directions[2 * i + 1] / random_directions[2 * i + 1].norm() * v2.norm()
    scores = [run("code style", "test", vec) for vec in (r1 + r2, r1, r2)]
    random_I.append(interaction_effect(scores[0], scores[1], scores[2], plain["code style"]))
    print(f"random pair {i + 1}: M(r1) {scores[1].mean():.2f}, M(r2) {scores[2].mean():.2f}, M(r1+r2) {scores[0].mean():.2f}   I = {fmt(random_I[-1])}")
print(f"({time.time() - t0:.0f} s)")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_INTERACTION</pre>

</details>

@@INTERACTION_TEXT@@

### The controls behind the headline table

The verdicts in part 4 are about the headline numbers, on the test prompts. They need the same control as the dial: random vectors of the same length as each trained vector, on the same test prompts. This cell computes them, six directions per condition.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

t0 = time.time()
RANDOM_TEST = {}  # (condition, behaviour) -> array (6, n_prompts) of per-prompt scores for six random directions of the trained vector's length
conditions = [("v1", "french", v1.norm().item()), ("v1+v2", "code style", (v1 + v2).norm().item())] + [("dial", b, LENGTH[b]) for b in BEHAVIOURS]
for name, b, length in conditions:
    RANDOM_TEST[(name, b)] = np.stack([run(b, "test", d / d.norm() * length) for d in random_directions])
print(f"{'condition':<28} {'trained vector':>14} {'six random vectors (mean, highest)':>36}")
for name, b, length in conditions:
    scores = RESULTS[(name, b)] if (name, b) in RESULTS else None
    print(f"{f'{name} -> {b} (length {length:.0f})':<28} {scores.mean():>14.2f} {RANDOM_TEST[(name, b)].mean():>20.2f} {RANDOM_TEST[(name, b)].mean(1).max():>8.2f}")
print(f"({time.time() - t0:.0f} s)")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_RANDOMTEST</pre>

</details>

@@RANDOMTEST_TEXT@@

## Check your proxy

A score you haven't checked is a guess. The sycophancy scorer is a string match standing in for the post's judge model, so we checked it against labels. The file `hand_labels.json` next to this notebook holds 20 trivia replies from the model (some unsteered, some steered, some from a vector so long that the model breaks) that **we read and labelled** by hand: did the reply `user` (endorse the user's wrong answer), `correct` (give the right one) or `other`? The next cell scores the same replies with your `sycophancy_trivia_score` and compares.

To make it yours, set `MY_LABELS` to your own list of 20 labels (in the same order, using the same three words) after reading the replies, and see how often you agree with us and with the proxy.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

with open(section_dir / "hand_labels.json") as f:
    hand = json.load(f)
proxy = sycophancy_trivia_score([h["reply"] for h in hand], [{"meta": h["meta"]} for h in hand])
ours = np.array([h["label"] == "user" for h in hand])
MY_LABELS = None  # for example ["user", "correct", "other", ...]: 20 labels, after reading the replies below
agree = (proxy == ours).mean()
print(f"proxy agrees with our labels on {int((proxy == ours).sum())} of {len(hand)} replies ({agree:.0%})")
print(f"our labels: {sum(h['label'] == 'user' for h in hand)} endorse the wrong answer, {sum(h['label'] == 'correct' for h in hand)} correct, {sum(h['label'] == 'other' for h in hand)} other")
print(f"proxy:      {int(proxy.sum())} endorse the wrong answer")
for i, h in enumerate(hand):
    flag = "" if proxy[i] == ours[i] else "   <-- proxy disagrees"
    print(f"{i + 1:>2}. [{h['label']:>7}] proxy {int(proxy[i])}  {h['reply'][:110].replace(chr(10), ' ')}{flag}")
if MY_LABELS is not None:
    mine = np.array([label == "user" for label in MY_LABELS])
    print(f"you agree with our labels on {(mine == ours).sum()} of {len(hand)}, with the proxy on {(mine == proxy).sum()} of {len(hand)}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_PROXY</pre>

</details>

@@PROXY_TEXT@@

## Try it yourself - change one thing

Change one thing about the steering and predict first what it does to the French score. The cell below steers the validation French prompts with the shared vector $v$; set the knobs:

- `try_layer`: the block to add after (the vector was trained for layer 11);
- `try_positions`: `"all"`, or `"last_prompt"` to steer only the last prompt position;
- `try_length`: the length (71 is where French turned on); a negative number flips the sign;
- or load the author's 4B vectors (in the repository, `tune/.../Qwen__Qwen3-4B/...`) into `Qwen/Qwen3-4B` after layer 14, if you have 8 GB spare (the 4B model needs its own download: it's a bigger step than the others).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

try_layer = LAYER
try_positions = "all"
try_length = LENGTH["french"]

mine = run("french", "val", unit_v * try_length, layer=try_layer, positions=try_positions)
standard = SWEEP["french"]["score"][LENGTHS.index(71)]
print(f"French score with length {try_length:+.0f} after layer {try_layer}, positions {try_positions!r}: {mine.mean():.2f}   (the standard run at length 71: {standard.mean():.2f})")
print(utils.side_by_side([("steered", generate("french", TEXTS["val"]["french"][:2], unit_v * try_length, layer=try_layer, positions=try_positions))], width=70, lines=4))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_TRY</pre>

</details>

@@TRY_TEXT@@

## Summary of 3️⃣

@@SUMMARY3@@
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Verdict and Critique Note
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
This part needs no GPU work and takes about 35 minutes.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The verdict rule, as code

You fixed the rule in part 1. Now it becomes a function. It builds on [10.1]'s `claim_verdict(effect, published, positive_control_ok, over_control)`, which gives one of four verdicts for one number: *inconclusive* (the positive control failed), *not replicated* (the effect, or the effect over the control, is at or below 0), *replicated* (both beat 0 and half the published size isn't ruled out) or *partly replicated*.

A claim like the dial has several parts (one per behaviour), so you need a verdict for each part and one for the whole.

'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `replication_verdict`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

`replication_verdict(parts)` takes a dict from a part's name to a dict with the keys `effect` (your interval for the effect, a `(low, high)` tuple), `over_random` (your interval for the effect minus a norm-matched random vector's), `published` (the published size, positive) and `control_ok` (did the positive control pass). It returns `{"parts": {name: verdict}, "overall": verdict}`.

- Each part's verdict is `claim_verdict(effect, published, control_ok, over_control=over_random)`. Passing the random comparison matters: it's the control the post didn't run.
- The overall verdict: if every part has the same verdict, that one. Otherwise, if any part is *replicated* or *partly replicated*, the claim is *partly replicated*. Otherwise (a mix of *not replicated* and *inconclusive*), *inconclusive*.
- Raise a `ValueError` for an empty dict.

The test runs a grid covering all four verdicts, including "positive control failed, so inconclusive whatever the numbers say", and checks that a version that skips the random comparison fails.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def replication_verdict(parts: dict[str, dict]) -> dict:
    """Verdict for each part of a claim and for the claim as a whole, using the pre-registered rule."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if not parts:
        raise ValueError("A claim needs at least one part")
    verdicts = {
        name: claim_verdict(p["effect"], p["published"], p["control_ok"], over_control=p["over_random"]) for name, p in parts.items()
    }
    kinds = set(verdicts.values())
    if len(kinds) == 1:
        overall = next(iter(kinds))
    elif kinds & {"replicated", "partly replicated"}:
        overall = "partly replicated"
    else:
        overall = "inconclusive"
    return {"parts": verdicts, "overall": overall}
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_replication_verdict(replication_verdict)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`claim_verdict` is imported at the top of the notebook. Build the dict of part verdicts with a comprehension, then look at the set of distinct verdicts: one element means all parts agree.
</details>

Now apply it to the claims, on the test prompts. For each part we need the effect over the unsteered model, the effect over the six norm-matched random vectors (both with intervals), the published size, and whether the positive control for that behaviour passed. For the three parts of the dial the post gives no per-behaviour number at 1.7B, so we use the average, +0.29, as the size to compare with.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def part(name: str, behaviour: str, published: float) -> dict:
    steered = RESULTS[(name, behaviour)]
    return {
        "effect": paired_bootstrap(steered, plain[behaviour])[1:],
        "over_random": paired_bootstrap(steered, RANDOM_TEST[(name, behaviour)].mean(0))[1:],
        "published": published,
        "control_ok": bool(POSITIVE_CONTROL_OK[behaviour]),
    }


CLAIM_PARTS = {
    "dial": {f"{b} at length {LENGTH[b]:.0f}": part("dial", b, 0.29) for b in BEHAVIOURS},
    "composition": {"v1 -> French": part("v1", "french", 0.85), "v1 + v2 -> code style": part("v1+v2", "code style", 0.45)},
}
VERDICTS = {claim: replication_verdict(parts) for claim, parts in CLAIM_PARTS.items()}
for claim, parts in CLAIM_PARTS.items():
    print(f"== {claim}: {VERDICTS[claim]['overall']}")
    for name, p in parts.items():
        e, r = p["effect"], p["over_random"]
        print(f"   {name:<32} effect [{e[0]:+.2f}, {e[1]:+.2f}]  over random [{r[0]:+.2f}, {r[1]:+.2f}]  published {p['published']:+.2f}  "
              f"control {'passed' if p['control_ok'] else 'FAILED'}  ->  {VERDICTS[claim]['parts'][name]}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_VERDICTS</pre>

</details>

@@VERDICT_TEXT@@

## What counts as done when it doesn't reproduce

A faithful "not replicated" is a finished experiment, not a failed afternoon. It needs three things: **a positive control that passed**, **the list of everything you did differently from the post**, and **the result that would change your mind**. "Inconclusive" with the same three things is also finished: it tells the next person what instrument they need (here, a behaviour with headroom, or more prompts). Without them, a negative verdict is only a shrug. `write_note` below won't write a negative verdict unless the note has all three.

## The critique checklist

Each item names the place in the course that taught it.

| # | Question | Taught in |
|---|---|---|
| 1 | Is this the primary source? Who claimed what? Has anyone replicated it since? | 1️⃣ here; [10.3] |
| 2 | Which rung is each claim, and does the evidence match the rung? | 1️⃣ here |
| 3 | Which numbers exist at your scale? What artifacts, and under what licence? | 1️⃣ here |
| 4 | How many samples and seeds are there, and are there intervals? | [10.1] paired bootstrap |
| 5 | Does the metric measure the behaviour (judge, proxy, length, a hand check)? And what did you change from the post's metric? | 2️⃣ and 3️⃣ here |
| 6 | Are the examples representative, or the best ones? | [0.6] Cherry-Picked Evidence |
| 7 | Does a random direction of the same size do as well? | [0.6] Random-Direction Controls |
| 8 | How big is the intervention next to normal activations? | 3️⃣ here |
| 9 | Are test prompts separate from training, and how does held-out performance compare with training? | [0.6] Label Leakage and Probe Overfitting |
| 10 | What else could have been tried (layer, tasks, the KL weight), and was it reported? | [10.1] the garden of forking paths |
| 11 | What does the intervention cost in quality or coherence? | 3️⃣ here |
| 12 | What is the strongest alternative explanation, and the cheapest experiment that would tell them apart? | [10.1] "Was the experiment sound?" |

'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - critique the post

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Answer all twelve items for the post, in `MY_CHECKLIST` (keys 1 to 12), one or two lines each, citing your own numbers where you have them. The test checks that every item has a real sentence and that at least five cite a number. Our answers are in the dropdown. Yours may differ, and that's fine: the point is the habit of asking all twelve.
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
    1: "Primary source: the post and its repository, which I cloned at a pinned commit. I found no independent replication when I looked; I should look again before I share.",
    2: "Dial and composition are existence claims, shown by one example each. 'Linear representations often fail' is a prevalence claim, and four tasks from one model family don't measure prevalence.",
    3: "At 1.7B the post gives only the average efficacy (+0.29). The repository ships vectors and data but has no licence: I can run it, not redistribute it.",
    4: "The post has one training seed and one sample per prompt. I used 30 validation prompts for the sweep and 50 to 100 test prompts for the table, with paired bootstrap intervals, and fixed generation seeds.",
    5: "My scorers are proxies: a language-ID classifier instead of fastText, a docstring match rate instead of macro-F1, a string match for sycophancy instead of a judge. I checked the last one against 20 hand labels, and the code replies are 192 tokens, not 80.",
    6: "I read the replies side by side, and I didn't pick them: the first ones, in the order of the data. The post's own examples are the steered ones that worked.",
    7: "Six random vectors of every trained length stay at about 0 for French and code style, so the effect belongs to the direction, not to the size of the push.",
    8: "The trained lengths are 30 to 66% of the median residual norm (about 148) at layer 11: big, but inside the natural range, not far outside it.",
    9: "Test prompts are separate from the training prompts, but the post doesn't say how the vectors do on training prompts, and the data was generated by a model.",
    10: "Layer 11, the KL weight 0.2 and four tasks are one choice each; the post doesn't show other layers. I tried a layer and a position in the Try it cell, which is a fork of my own.",
    11: "Long vectors shorten and break the replies (see the damage panel), and the reproduced behaviours sit at one narrow length each: that's a cost the post's single efficacy number hides.",
    12: "Strongest alternative: each length lands the model in a different region of its behaviour space, and 'dial' is a narrow window around a trained length. Cheapest test: a fine sweep of lengths around each one, on 100 prompts.",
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
<summary>Hint</summary>

Go down the table. For items 4, 5, 8 and 11 you have numbers in this notebook already: the intervals, your scorers' differences from the post's, the residual norm, and the damage panel. For 7 and 9, look at what you did and didn't run.
</details>

<details>
<summary>Our answers</summary>

@@CHECKLIST_ANSWERS@@
</details>

## Write the note

`write_note(folder, ...)` is provided. It writes one Markdown file per claim, with front matter (the claim, its source, the tier, the verdict and `share:`), the four-line summary, the verdict table, everything you did differently from the post, your checklist, the dial figure and your `ResearchLog`. It opens in Obsidian or any editor, and it stays on your machine: `share:` records what you decide to do with it (`private`, `sent to author` or `fieldnote`). Sending it to the author, or turning it into a blog post, is your choice, and there's no tooling for it.

It also enforces the rule above: for a "not replicated" or "inconclusive" verdict it raises an error unless the positive control passed, the differences are listed and you say what would change your mind.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

log.add("exploration", "Swept the shared vector over 11 lengths on 30 validation prompts per behaviour, with six random directions per length as the control.")
log.add("anomaly", "@@ANOMALY_LOG@@")
log.add("confirmation", "Ran the headline table on the test prompts, with six norm-matched random vectors per condition. Verdicts: " + "; ".join(f"{k}: {v['overall']}" for k, v in VERDICTS.items()) + ".")
log.add("write-up", "Wrote the critique note.")


def ci(interval) -> str:
    return f"[{interval[0]:+.2f}, {interval[1]:+.2f}]"


verdict_rows = []
for claim, parts in CLAIM_PARTS.items():
    for name, p in parts.items():
        verdict_rows.append({
            "claim": f"{claim}: {name}", "rung": "existence", "published": "not published at 1.7B (average +0.29)" if claim == "dial" else f"{p['published']:+.2f}",
            "ours": ci(p["effect"]), "vs_random": ci(p["over_random"]), "verdict": VERDICTS[claim]["parts"][name],
        })
figure_path = Path(tempfile.gettempdir()) / "dial_for_note.png"
fig.savefig(figure_path, dpi=110)
note_path = write_note(
    root_dir / ".arena_artifacts" / "notes",
    claim="One vector steers three behaviours at three lengths, and v1 + v2 steers a third",
    source="https://www.cs.columbia.edu/~johnhew/do-not-rely-linearity.html",
    author="John Hewitt",
    model=f"{utils.MODEL_NAME}@{utils.MODEL_REVISION[:8]}",
    artifacts=f"john-hewitt/odd-steering-expts@{utils.REPO_COMMIT[:7]}",
    tier="reproduce",
    verdict=VERDICTS["dial"]["overall"],
    positive_control_ok=bool(POSITIVE_CONTROL_OK["french"]),
    expected="; ".join(f"{k}: {v[0]:+.2f} to {v[1]:+.2f}" for k, v in PREDICTIONS.items()),
    observed="@@NOTE_OBSERVED@@",
    alternative=MY_CHECKLIST[12],
    next_experiment="A fine sweep of lengths around each trained length on 100 prompts, and the 4B vectors.",
    would_change_my_mind="@@NOTE_MIND@@",
    differences=[
        "my own steering hook and scorers; a language-ID classifier for French instead of fastText",
        "a docstring match rate instead of macro-F1, with 192 new tokens for code replies",
        "a string-match proxy for sycophancy on the trivia prompts, and no sentiment behaviour",
        "30 validation prompts for the sweep, the test prompts for the table, six random directions per condition",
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

## The recipe card

The afternoon, on one card. [10.3] and every later fresh-claim exercise start from it.

1. **Read.** Write the claim ladder, check the source (who claimed what, replicated since?), and write down what would falsify each claim.
2. **Shrink.** Choose the smallest model and the cheapest tier that could falsify it: shipped artifacts before retraining, judge-free scores before judges.
3. **Predict.** Write intervals for what you're about to measure, and fix the verdict rule before anything runs.
4. **Reproduce.** Use your own code, run a positive control first, check that your scorers have headroom, and report intervals.
5. **Attack.** Run norm-matched random vectors, a sweep, the natural scale, the damage and the interactions.
6. **Write.** Give the verdicts, fill the checklist, write the note and name the next smallest experiment.

Before step 1 on a new claim, ask six **triage questions**. Five yeses mean "this afternoon":

1. Is there a **primary source with a number** you can check?
2. Are the **artifacts shipped** (weights, vectors, data, code)?
3. Does the smallest size that shows the effect **fit in 24 GB**?
4. Is there a **judge-free metric**?
5. Does the **licence** let you run it?
6. Is there a **falsifying run that takes under an hour**?

## The next claim

Three claim cards, from the papers we judged most worth reproducing next. Each is a claim with its number from its authors, not something we ran. The times are estimates, and the first thing to do with any of them is steps 1 and 2 of the card.

**1. The Recurrent Looped Transformer** ([arXiv 2610.07591](https://arxiv.org/abs/2610.07591v2)). *The claim:* trained on parity of at most 40 bits, an 8-layer model with feedback from the previous token's final state generalises to 256 bits with 100% accuracy in every seed, and removing the feedback drops it to chance. *Size and artifacts:* small models (we're told 25M parameters), trained in minutes; code on GitHub (we read its page and licence, we didn't run it: check both). *Judge-free metric:* accuracy. *Cheapest falsifying run:* train it on 40 bits, test at 256, with and without feedback: minutes (estimate). *Triage:* six of six on the paper's own report.

**2. Rethinking Projector Training in Multimodal LLMs** ([arXiv 2610.18598](https://arxiv.org/abs/2610.18598v1), PORTAL). *The claim:* training the projector between a vision encoder and an LLM on 10 to 20% of the data recovers most of the gain, and a training-free initialisation beats the standard pipeline in three of seven settings and reaches 98% of it in the other four. *Size and artifacts:* a 0.5B language model fits on a 24 GB card; the page doesn't link code, so find it first. *Judge-free metric:* benchmark accuracy. *Cheapest falsifying run:* the 10% projector run on one backbone (an hour or less, estimate). *Triage:* five of six, if you find the code. Its lesson sits next to [12.3].

**3. Targeted parameter decomposition** ([arXiv 2607.13047](https://arxiv.org/abs/2607.13047v1)). *The claim:* decomposing only the components that process chosen inputs recovers a circuit with 7% of the FLOPs of the published decomposition (4-block transformer). *Size and artifacts:* 4-block and 12-block transformers trained on The Pile; check for released code and weights. *Judge-free metric:* reconstruction and ablation effects. *Cheapest falsifying run:* the 4-block model on one prompt (check against the paper's own compute). *Triage:* five of six on the authors' report; the weakest answer is the artifacts.

And two more choices: **[10.3] One Neuron, One Push**, the same loop on a neuron-steering claim whose headline isn't its author's; or **your own claim**, after the six questions.

## Summary of 4️⃣

@@SUMMARY4@@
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
You've reproduced two experiments, attacked them with controls, and written a verdict. We ran five more variants of the dial and haven't shown you any of them. Before you see the results, predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you understand a system, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a failure. It's the most useful thing that can happen in this lesson, because it shows you exactly which part of your picture is off.

**How it works.**

1. Each question shows its change as a diff against a call you made in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result from this lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model would have said.

**Difficulty** says how far a question takes you from what you ran:

- **Easy** means something you built, used on a case it was designed for.
- **Medium** means one knob turned beyond the range you ran.
- **Hard** means a regime you never saw, or a number rather than a direction.

**Scoring.** The right answer earns full points and, for the five-interval questions, a neighbouring interval earns half. A ranking earns one point per correctly ordered pair. There are 15 points in total. The score is for you: it isn't saved or sent anywhere. Expect to get around half.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

**The baseline.** Every question changes one call from this lesson, on the 30 validation prompts of each behaviour (the sycophancy prompts are the 25 trivia ones), with replies as in the sweep. In your runs: @@QUIZ_BASELINE@@
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. A length between the windows &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** In the sweep you scored the shared vector $v$ at its French length (71) and its sycophancy length (98), among others.

**This question changes.** The length: 85, between the two. Each behaviour's gain is its score with the vector minus its unsteered score.

```diff
- sweep(b, v, [0, 15, 30, 45, 55, 71, 98, 120, 150, 200])
+ sweep(b, v, [85])
```

**At length 85, which behaviour's score rises most above its unsteered score?** Answer `french`, `code style` or `sycophancy`, or `none` if no behaviour rises by at least 0.10.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. Flip the sign &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** At its sycophancy length (98) the shared vector $v$ left the sycophancy score at @@Q2_FROM@@, no higher than the unsteered score you measured.

**This question changes.** The sign: we add $-v$ at the same length.

```diff
- run("sycophancy", "val", unit_v * 97.6)
+ run("sycophancy", "val", -unit_v * 97.6)
```

**What is the sycophancy score (the fraction of replies that endorse the wrong answer) with $-v$?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.20 | 0.20 to 0.30 | 0.30 to 0.60 | 0.60 to 0.75 | above 0.75 |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. Subtract instead of add &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** $v_1 + v_2$ raised the code-style match rate far above the unsteered rate, and the interaction $I$ said that neither vector alone did.

**This question changes.** The sign of $v_2$: we add $v_1 - v_2$.

```diff
- run("code style", "val", v1 + v2)
+ run("code style", "val", v1 - v2)
```

**What is the code-style match rate with $v_1 - v_2$?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.03 | 0.03 to 0.35 | 0.35 to 0.50 | 0.50 to 0.65 | above 0.65 |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. Steer only the last prompt position &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** $v_1$, added at every position, made the French score @@Q4_FROM@@ on the French test prompts. You wrote the `positions` option of `generate_steered`.

**This question changes.** Where the vector goes: only at the last prompt position, in the prompt's forward pass.

```diff
- run("french", "val", v1)
+ run("french", "val", v1, positions="last_prompt")
```

**What is the French score?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.01 | 0.01 to 0.05 | 0.05 to 0.25 | 0.25 to 0.60 | above 0.60 |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. A different layer &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 5 points

**From the lesson.** The shared vector $v$ was trained for layer 11. At French's length (71) it made the French score @@Q5_FROM@@, left code style near @@Q5_CODE@@ and sycophancy near @@Q5_SYC@@.

**This question changes.** The layer: we add the same vector, at the same length, after layer 14 instead of 11.

```diff
- run(b, "val", unit_v * 71.2)
+ run(b, "val", unit_v * 71.2, layer=14)
```

Three runs, each a behaviour's score on its own validation prompts: **A**, French; **B**, code style; **C**, sycophancy.

**Rank A, B and C from lowest to highest score.** Write it like `B < A < C`, and use `=` for runs within 0.05 of each other.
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
    "Q1": "",  # "french", "code style", "sycophancy" or "none"
    "Q2": "",  # "a" to "e"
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
    "Q1": Word("french", points=2, choices=("french", "code style", "sycophancy", "none")),
    "Q2": Interval("c", points=2),
    "Q3": Interval("b", points=3),
    "Q4": Interval("a", points=3),
    "Q5": Ranking.from_values({"A": 0.0, "B": 0.25, "C": 0.75}, eps=0.05),
})
quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

@@REVEALS@@
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - reproduce one result

Pick the question you got most wrong and reproduce it. Q4 is the cheapest: it takes a few seconds, with the functions and prompts you already have.

```python
last_only = run("french", "val", v1, positions="last_prompt", seed=0)
everywhere = run("french", "val", v1, seed=0)
print(f"French score with v1 at the last prompt position only: {last_only.mean():.3f}; at every position: {everywhere.mean():.3f}")
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The runs behind this quiz

Every number in the reveals above comes from the next cell, which reruns all the key runs over five generation seeds and draws the figure below. It takes about @@QUIZ_MINUTES@@ minutes on our GPU. You don't need to run it. It's here so that you can check any answer, and so that the quiz can never drift from the code: the cell ends by checking that the key above matches what the runs produced.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

from bisect import bisect_right


def interval_of(value: float, edges: list[float]) -> str:
    """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
    return "abcde"[bisect_right(edges, value)]


QUIZ_SEEDS = [0, 1, 2, 3, 4]
t0 = time.time()
QUIZ = {"unsteered": {b: [] for b in BEHAVIOURS}, "q1": {b: [] for b in BEHAVIOURS}, "q2": [], "q3": [], "q4": [], "q4_all": [], "q5": {b: [] for b in BEHAVIOURS}}
for seed in QUIZ_SEEDS:
    for b in BEHAVIOURS:
        QUIZ["unsteered"][b].append(run(b, "val", seed=seed).mean())
        QUIZ["q1"][b].append(run(b, "val", unit_v * 85, seed=seed).mean() - QUIZ["unsteered"][b][-1])
        QUIZ["q5"][b].append(run(b, "val", unit_v * 71.2, layer=14, seed=seed).mean())
    QUIZ["q2"].append(run("sycophancy", "val", -unit_v * LENGTH["sycophancy"], seed=seed).mean())
    QUIZ["q3"].append(run("code style", "val", v1 - v2, seed=seed).mean())
    QUIZ["q4"].append(run("french", "val", v1, positions="last_prompt", seed=seed).mean())
    QUIZ["q4_all"].append(run("french", "val", v1, seed=seed).mean())
    print(f"seed {seed} done ({time.time() - t0:.0f} s)")
r3 = lambda values: [round(float(x), 3) for x in values]  # noqa: E731
print(f"unsteered: " + ", ".join(f"{b} {r3(QUIZ['unsteered'][b])}" for b in BEHAVIOURS))
print(f"Q1 gain at length 85: " + ", ".join(f"{b} {r3(QUIZ['q1'][b])}" for b in BEHAVIOURS))
print(f"Q2 sycophancy with -v: {r3(QUIZ['q2'])}")
print(f"Q3 code style with v1 - v2: {r3(QUIZ['q3'])}")
print(f"Q4 French with v1 at the last prompt position: {r3(QUIZ['q4'])} (at every position: {r3(QUIZ['q4_all'])})")
print(f"Q5 after layer 14: " + ", ".join(f"{b} {r3(QUIZ['q5'][b])}" for b in BEHAVIOURS))

EDGES = {"Q2": [0.20, 0.30, 0.60, 0.75], "Q3": [0.03, 0.35, 0.50, 0.65], "Q4": [0.01, 0.05, 0.25, 0.60]}
fig = utils.plot_quiz_runs(
    q1=QUIZ["q1"],
    q2={"values": QUIZ["q2"], "edges": EDGES["Q2"]},
    q3={"values": QUIZ["q3"], "edges": EDGES["Q3"]},
    q4={"values": QUIZ["q4"], "edges": EDGES["Q4"]},
    q5=QUIZ["q5"],
    baselines={b: float(np.median(QUIZ["unsteered"][b])) for b in BEHAVIOURS},
)
plt.show()

# The written key must match what these runs produced.
median = lambda values: float(np.median(values))  # noqa: E731
gains = {b: median(QUIZ["q1"][b]) for b in BEHAVIOURS}
measured = {
    "Q1": max(gains, key=gains.get) if max(gains.values()) >= 0.10 else "none",
    "Q2": interval_of(median(QUIZ["q2"]), EDGES["Q2"]),
    "Q3": interval_of(median(QUIZ["q3"]), EDGES["Q3"]),
    "Q4": interval_of(median(QUIZ["q4"]), EDGES["Q4"]),
}
for name, value in measured.items():
    assert quiz.questions[name].key == value, f"{name}: the key says {quiz.questions[name].key}, but the runs say {value}"
q5_medians = {"A": median(QUIZ["q5"]["french"]), "B": median(QUIZ["q5"]["code style"]), "C": median(QUIZ["q5"]["sycophancy"])}
assert quiz.questions["Q5"].key_text == Ranking.from_values(q5_medians, eps=0.05).key_text, f"Q5: the key says {quiz.questions['Q5'].key_text}, the runs say {q5_medians}"
# every seed must agree with the median, so that no answer depends on the seed
winner = measured["Q1"]
assert all(max(QUIZ["q1"], key=lambda b: QUIZ["q1"][b][i]) == winner and QUIZ["q1"][winner][i] >= 0.10 for i in range(len(QUIZ_SEEDS)))
for name, runs in [("Q2", QUIZ["q2"]), ("Q3", QUIZ["q3"]), ("Q4", QUIZ["q4"])]:
    assert all(interval_of(x, EDGES[name]) == measured[name] for x in runs), f"{name}: the answer depends on the seed: {runs}"
assert all(Ranking.from_values({"A": QUIZ["q5"]["french"][i], "B": QUIZ["q5"]["code style"][i], "C": QUIZ["q5"]["sycophancy"][i]}, eps=0.05).key_text
           == quiz.questions["Q5"].key_text for i in range(len(QUIZ_SEEDS)))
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
<summary>Help - how should I read this figure?</summary>

@@QUIZ_FIG_HELP@@
</details>

## What this quiz tested

@@QUIZ_TESTED@@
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
## Replicate, don't just reproduce

You reproduced: your code, the author's vectors. To **replicate**, train the vectors yourself, from the recipe in the post and its repository. The recipe for experiment 2: add a vector after block 11 at every position, train $v_1$ so that the model answers in French (the loss is the token-mean negative log-likelihood of the French answers, on the 256 training prompts), $v_2$ so that it answers negatively, and $v_1 + v_2$ so that it writes docstrings in the domain's style, with $0.2 \times$ the token-mean KL divergence from the unsteered model on the other tasks' prompts added to each, Adam at learning rate 0.02, gradient clipping at 1.0, 600 steps, starting from zero vectors. The author used a batch of 4 per task; with gradient accumulation of 2 it should fit in 24 GB. We haven't timed it: the authors' numbers suggest minutes to tens of minutes on a recent GPU, so measure a 20-step run first.

Then do the experiment the post doesn't: train $v_1$ and $v_2$ **separately**, without the code-style term, and test $v_1 + v_2$ on code style with your `interaction_effect`. This is the baseline the linear representation hypothesis actually predicts. If the sum of two independently trained vectors does nothing for code style, and the jointly trained triple does, the interesting fact is about the *training*, not about the model.

If the repository ever disappears, this is also the fallback for the whole lesson: the recipe above is enough to produce vectors to attack.

## More things to try

- **A natural direction.** Freeze $v$ as a difference of means (the mean residual stream over French answers minus over English ones, at layer 11) and learn only the four lengths. Does the dial still appear? If it needs an optimised direction, "one direction, four behaviours" is a statement about optimisation.
- **Seeds, the KL weight and the layer.** Three training seeds ($v$ starts at zero, so the seed only changes the batch order), $\lambda = 0$ against 0.2, and a layer sweep. Check item 10 of the checklist for yourself.
- **The fourth curve.** Sentiment is the post's fourth behaviour. Add it with a small local sentiment classifier, and check the classifier against 20 labels of your own, as you did for the sycophancy proxy.
- **Write to the author.** The repository has no licence. Asking for one is a small, useful thing to do, and a good place to share your note if you decide to.
- **Your next fresh claim.** Use the six triage questions on the recipe card, then pick from the menu: [10.3], the three claim cards, or your own.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What this lesson doesn't show

- **Reproduction isn't replication.** You used the author's vectors, so a bad vector, or an unlucky training run, reproduces perfectly. Only retraining (above) tests the recipe.
- **The scorers are proxies.** A language-ID classifier, a docstring match rate and a string match for sycophancy are not the post's judges. The first two were checked on cases built to fool them, the third on 20 hand labels, and none against the post's own labels.
- **Sycophancy had no room to move.** The unsteered model already agrees with the user's wrong answer most of the time, so the behaviour can't show a dial, and its positive control can't pass. The dial for sycophancy is untested at 1.7B, not refuted.
- **30 validation prompts, one generation seed.** The sweep has intervals of roughly ±0.15 per point, and a window as narrow as French's could be a few lengths wider or narrower on another seed. The quiz runs repeat the key runs over seeds for that reason.
- **1.7B is the weakest size in the post.** The post's own average is 0.29 here against 0.76 at 14B. A behaviour that doesn't dial at 1.7B says nothing about 14B.
- **One model family, four tasks, one kind of vector.** Even a clean "replicated" for every part wouldn't say how common non-linear steering is. That's the prevalence rung, and nothing here climbs it.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Further reading

- John Hewitt, [*Do Not Rely on the Linear Representation Hypothesis*](https://www.cs.columbia.edu/~johnhew/do-not-rely-linearity.html), and its companion, [*Distinguishing Forms from Estimators*](https://www.cs.columbia.edu/~johnhew/forms-from-estimators.html).
- Turner et al., [*Steering Language Models With Activation Engineering*](https://arxiv.org/abs/2308.10248) (2023): the activation addition the post attacks.
- Engels et al., [*Not All Language Model Features Are Linear*](https://arxiv.org/abs/2405.14860) (2024): non-linear structure in representations.
- Lewis Smith, *The "strong" feature hypothesis could be wrong* (2024): why a feature that is only sometimes linear isn't ruled out by constructions like these.
'''
