# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "Two A's: What Comes Next?", "icon": "1-circle-fill", "subtitle": "(15%)"},
    {"title": "Causal Scrubbing on a Toy", "icon": "2-circle-fill", "subtitle": "(20%)"},
    {"title": "Scrubbing a Transformer: Which Components?", "icon": "3-circle-fill", "subtitle": "(20%)"},
    {"title": "Scrubbing What the Heads Read", "icon": "4-circle-fill", "subtitle": "(20%)"},
    {"title": "Back to the Two A's: Swapping One Message", "icon": "5-circle-fill", "subtitle": "(20%)"},
    {"title": "How Scrubbing Can Mislead", "icon": "6-circle-fill", "subtitle": "(5%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": ""},
    {"title": "Bonus", "icon": "star", "subtitle": ""},
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [8.5] Causal Scrubbing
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
Here is a prompt for the two-layer attention-only model you took apart in [1.2] and [8.4]. Every letter stands for a random token, and the dots are other random tokens:

> `· · · ·  X A B  · · · ·  Y A C  · · · ·  X A`  → ?

`A` has appeared twice. Once `B` came after it, and once `C`. Here is the explanation of induction you wrote down in [1.2]:

> On a repeated sequence, the induction heads (1.4 and 1.10) **query** with the current token. Their **keys** contain the previous token, moved there by the previous-token head
> 0.7. So an induction head attends to the position just after an earlier occurrence of the current token, reads that position's token through its **value**, and copies it to the
> output.

What does this explanation say about the prompt? The current token is `A`, and both `B` and `C` sit right after an `A`. So there are at least three things that could happen: the
model could be torn between `B` and `C`; it could go for `C`, the more recent of the two; or it could use something the explanation doesn't mention.

It's worth being precise about this, because in [8.4] activation patching and ACDC agreed with the explanation: its edges came out as the most important edges in the model. But patching a
component tells you *that* it matters. It doesn't tell you *what it carries*, and "the query carries the current token" is a claim about what it carries.

**Causal scrubbing** (Chan, Garriga-Alonso, Goldowsky-Dill, Greenblatt, Nitishinskaya, Radhakrishnan, Shlegeris & Thomas, Redwood Research, 2022) is a way of testing claims like
that one. The idea fits in one sentence: *if the explanation is right, then replacing any activation with its value on a different input, one that the explanation says is equivalent,
shouldn't hurt the model.* So you resample everything the explanation says doesn't matter, and measure how much of the model's performance survives.

In this section you will:

- ask the model the question above, with a measurement that can tell the possible answers apart;
- turn a written explanation into a resampling test, and try it on a toy where you know the answer;
- scrub the [1.2] explanation of induction, first as a claim about components and then as a claim about information, next to hypotheses you know are wrong;
- go back to the two `A`s, state two rival explanations of what one layer-0 head is doing there, and write the swap that separates them;
- see three ways in which a scrubbing score can mislead you.

The toy runs in a second. Everything else uses the two-layer model, and the only download is its weights, about 0.2 GB. All of the cells together run in about two minutes on a laptop GPU.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [1.2] Intro to Mech Interp and [8.4] ACDC and Circuit Metrics.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Two A's: What Comes Next?

You'll write down what three explanations predict for the prompt above, before running it. Then you'll measure what the model does, in a way that recency and token frequency can't fake.

> ##### Learning Objectives
>
> - Turn rival explanations into predictions that differ
> - Understand why a comparison has to be counterbalanced
> - Measure a preference between two continuations, with a control
> - Look for a cheaper strategy that would score just as well, and rule it out

### 2️⃣ Causal Scrubbing on a Toy

You'll implement causal scrubbing on a tiny hand-written computation where you can check every answer: feature-preserving resampling, the loss-recovered metric, and hypotheses about
inner nodes.

> ##### Learning Objectives
>
> - Understand a hypothesis as a claim about which inputs are *equivalent* for each part of the computation
> - Implement feature-preserving resampling, and the loss-recovered metric
> - Understand what the score tests, and what it doesn't
> - Compare resampling with zero and mean ablation

### 3️⃣ Scrubbing a Transformer: Which Components?

You'll implement the scrubbed forward pass for the two-layer model, and score the [1.2] circuit as a claim about which heads and which edges matter.

> ##### Learning Objectives
>
> - Implement scrubbing for a transformer: each input to a component is computed from its own (possibly resampled) input
> - Test component-level and edge-level hypotheses, against the "everything resampled" and "nothing resampled" anchors
> - Work out which part of a hypothesis is responsible for its score

### 4️⃣ Scrubbing What the Heads Read

You'll test claims about *which token positions* each input of the induction heads carries information about, and use the scores to improve the explanation.

> ##### Learning Objectives
>
> - Implement resampling *conditional on* the tokens a claim mentions, without leaving the task distribution
> - Score the [1.2] explanation as a claim about information, and each of its parts separately
> - Refine a hypothesis using scrubbing as feedback, with deliberately wrong hypotheses as controls and fresh prompts for the final score
> - Use the refined hypothesis to predict something new

### 5️⃣ Back to the Two A's: Swapping One Message

You'll come back to the prompt of 1️⃣ with two rival explanations of what a layer-0 head does there. You'll design and write the intervention that tells them apart, along with its control.

> ##### Learning Objectives
>
> - State what each of two explanations predicts for an intervention, before running it
> - Implement a run in which one head's message, to one kind of input, comes from another prompt
> - Tell removing a message apart from replacing it with an equally strong one that says something else

### 6️⃣ How Scrubbing Can Mislead

You'll check how much a score depends on the resampling distribution and on the averaging, and line up every claim of the lesson with the experiment behind it.

> ##### Learning Objectives
>
> - Understand how the resampling distribution moves both the scrubbed loss and the scale it's measured on
> - Look past an average score, position by position
> - Know the limits of the method: what a high score does and doesn't establish

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you, on the toy, the scrubbed induction heads and the two `A`s. You predict each result before you see it.

> ##### Learning Objectives
>
> - Predict what a hypothesis recovers from what it claims
> - Predict the result of an intervention from the mechanism you found
> - Find the place where your picture of what the heads read breaks

### ☆ Bonus

What this lesson doesn't show, full treeified scrubbing with an independent input per path, scrubbing on GPT-2's IOI circuit, the connection to interchange interventions, and further reading.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code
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

import dataclasses
import math
import statistics
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import torch as t
from jaxtyping import Float, Int
from torch import Tensor
from transformer_lens import HookedTransformer

device = t.device("mps" if t.backends.mps.is_available() else "cuda" if t.cuda.is_available() else "cpu")

# Make sure exercises are in the path
chapter = "chapter8_automated_circuits"
section = "part5_causal_scrubbing"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part5_causal_scrubbing.tests as tests
import part5_causal_scrubbing.utils as utils

MAIN = __name__ == "__main__"
INDUCTION = [4, 10]  # the two induction heads of layer 1, from [1.2]

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Two A's: What Comes Next?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Three stories about one prompt

Let's take the prompt from the introduction seriously. A *tie* is a game that ends without a winner, and here two tokens, `B` and `C`, both have a claim to come next. So we'll call prompts of this kind **tie prompts**, and
whatever decides between `B` and `C` the **tie-break**. Each prompt is twenty random tokens, all different, except that the *chunk* `X A B` comes up, then `Y A C`, and then the prompt ends in `X A`.

One prompt can't tell us much, because `B` and `C` differ in more than one way. In the prompt above, `B` follows the `A` that has an `X` in front of it, *and* `B` comes first. So we'll use
four versions of it, with the same tokens throughout:

| | order of the chunks | ending |
| --- | --- | --- |
| 1 | `X A B` first, `Y A C` second | `X A` |
| 2 | `X A B` first, `Y A C` second | `Y A` |
| 3 | `Y A C` first, `X A B` second | `X A` |
| 4 | `Y A C` first, `X A B` second | `Y A` |
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - what would each story predict?

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

No code for this one, just pencil and paper. We'll measure the model's **preference** at the end of each prompt: its logit for `B` minus its logit for `C` (the *logit difference* of [1.4.1]). For each of the three stories below,
write down the sign of the preference (+, − or 0) in each of the four versions.

- **"The [1.2] explanation"**: the head attends to the tokens that come right after an earlier `A`.
- **"Recency"**: as above, but when there are several, the latest wins.
- **"Context"**: the head also looks at what came before `A`, and prefers the place where that matches.

Then answer two questions. Which single version would you run if you could only run one, and which stories could it not tell apart? And how would you combine the four numbers so that only the context story gives
something other than 0?

<details>
<summary>Answer</summary>

| | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- |
| the [1.2] explanation | 0 | 0 | 0 | 0 |
| recency | − | − | + | + |
| context | + | − | + | − |

No single version is enough. In versions 1 and 4, recency and context disagree, but a model that simply likes the token `B` better than `C` would look like one of them. In versions 2 and 3, recency and context
agree with each other.

Averaging versions 1 and 3 (ending in `X A`), and subtracting the average of versions 2 and 4 (ending in `Y A`), leaves only context. Recency cancels in each average, and so does any liking for the token `B`,
because it's the same on both sides of the subtraction. This is called **counterbalancing**, and it's the cheapest control there is.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Running it on one prompt

**Make a prediction first:** which of the three stories do you expect to win? If you think it's a mixture, which one dominates?

Then run the cell below. It shows one tie prompt, in versions 1 and 2: how likely the model finds `B` and `C`, and where the two induction heads look from the last position.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

model = utils.load_attn_only_2l(device)
BOS, N_HEADS = model.tokenizer.bos_token_id, model.cfg.n_heads

example = utils.random_tie_parts(1, BOS, t.Generator().manual_seed(3), device)
strips = {}
for ends_with_x in (True, False):
    prompt = utils.tie_prompt(example, b_first=True, ends_with_x=ends_with_x)
    with t.no_grad():
        logits, cache = model.run_with_cache(prompt, names_filter="blocks.1.attn.hook_pattern")
    logits, ending = logits[0, -1], "X A" if ends_with_x else "Y A"
    print(f"ends in {ending}: {' |'.join(model.to_string(token) for token in prompt[0, 1:])} | ?")
    for name, token in [("B", example.b), ("C", example.c)]:
        rank = (logits > logits[token]).sum().item() + 1
        print(f"    {name} = {model.to_string(token)!r}: probability {logits.softmax(-1)[token].item():.4%}, rank {rank:,} of {len(logits):,}")
    strips[f"ends in {ending}"] = cache["blocks.1.attn.hook_pattern"][0, INDUCTION, -1].mean(0)

labels = utils.tie_labels(example, b_first=True, ends_with_x=True)
utils.plot_attention_strips(strips, [*labels[:-2], "X or Y", "A"], "Attention of heads 1.4 and 1.10 (averaged) from the last A, on one tie prompt")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/tie_example.png" width="850">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">
ends in X A: ema | 400 | memory |ilies | Will |orem | quite | concentr |yan | visual | monitor | sorry |orem |base | Georg |Act |ker | represented | Will |orem | ?
    B = ' quite': probability 1.0374%, rank 11 of 50,278
    C = 'base': probability 0.0002%, rank 14,067 of 50,278
ends in Y A: ema | 400 | memory |ilies | Will |orem | quite | concentr |yan | visual | monitor | sorry |orem |base | Georg |Act |ker | represented | sorry |orem | ?
    B = ' quite': probability 0.0040%, rank 2,284 of 50,278
    C = 'base': probability 5.1277%, rank 2 of 50,278</pre>

</details>

**What do you notice?** The two prompts differ in a single token, and it isn't the last one. What changed, and what stayed the same?

<details>
<summary>Answer</summary>

The last token is `A` both times, so a head that only looks for "the token after an earlier `A`" can't tell the two prompts apart. These heads can. Both times they split nearly all of their attention between `B`, `C` and BOS, so they
do find the earlier `A`s. But
most of it goes to `B` when the prompt ends in `X A`, and to `C` when it ends in `Y A`.

The predictions move with it. `B` goes from rank 11 to rank 2,284, and `C` from rank 14,067 to rank 2. Neither of them has to be the model's top guess: a single earlier occurrence, in a prompt of random tokens, isn't much evidence. So
we'll compare `B` with `C`, rather than ask whether either wins outright.

That's one prompt, though, in one order. It can't rule out recency for the second ending, and it doesn't tell us how typical it is.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - measure the preference

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

One prompt proves very little. Let's do it for 128 sets of tokens, in all four versions. A set of tokens is a `utils.TieParts`: it holds `parts.x`, `parts.y`, `parts.a`, `parts.b` and `parts.c`, one token id per set, and
the filler tokens. `utils.tie_prompt(parts, b_first, ends_with_x)` puts them together into prompts of shape `(n, seq)`.

Implement:

- `tie_preference(model_fn, parts)`, which returns a tensor of shape `(2, n)`. Row 0 is the preference for `B` over `C` when the prompt ends in `X A`, row 1 when it ends in `Y A`. Each is a difference of
  logits at the last position, averaged over the two orders of the chunks. `model_fn` maps tokens to logits of shape `(n, seq, d_vocab)`; the tests pass in fake models that follow the rival stories, to check that your
  measure isn't fooled by them.
- `tie_break(preference)`, which turns that into one number per set of tokens: half the swing between the two endings. It's 0 if the ending makes no difference, and positive if the preference follows the
  token before `A`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def tie_preference(model_fn: Callable, parts: utils.TieParts) -> Float[Tensor, "ending n"]:
    """Logit of B minus logit of C at the end of the prompt, for prompts ending in X A and in Y A."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    rows = t.arange(len(parts), device=parts.b.device)
    preference = []
    for ends_with_x in (True, False):
        total = 0
        for b_first in (True, False):
            logits = model_fn(utils.tie_prompt(parts, b_first=b_first, ends_with_x=ends_with_x))[:, -1]
            total = total + logits[rows, parts.b] - logits[rows, parts.c]
        preference.append(total / 2)
    return t.stack(preference)
    # END SOLUTION


def tie_break(preference: Float[Tensor, "ending n"]) -> Float[Tensor, "n"]:
    """How strongly the preference follows the token before A."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return (preference[0] - preference[1]) / 2
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_tie_preference(tie_preference, tie_break)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

You need two loops, one over endings and one over orders, and only the order loop is averaged. Each prompt has its own `B` and its own `C`, so pick the logits with a row index as well as a token index.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the summary over 128 sets of tokens. Each blue dot is one set: across, its preference when the prompt ends in `X A`; up, its preference when the same prompt ends in `Y A`. The gray dots are a control: there we leave
`X A` alone and change the token *before* the `X`.

If you believe the [1.2] explanation, where should the blue dots be? And under the context story?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

N_TIES = 128
parts = utils.random_tie_parts(N_TIES, BOS, t.Generator().manual_seed(100), device)


def change_filler(parts: utils.TieParts) -> utils.TieParts:
    """The same tokens, except for the filler token right before the final X or Y."""
    gaps = parts.gaps.clone()
    gaps[:, 2, -1] = parts.spare
    return dataclasses.replace(parts, gaps=gaps)


def preference_by_order(b_first: bool) -> Tensor:
    """Preference for B in the prompts that end in X A, for one order of the chunks."""
    logits = model(utils.tie_prompt(parts, b_first=b_first, ends_with_x=True))[:, -1]
    return (logits.gather(-1, parts.b[:, None]) - logits.gather(-1, parts.c[:, None]))[:, 0]


with t.no_grad():
    preference = tie_preference(model, parts)
    control = t.stack([preference[0], tie_preference(model, change_filler(parts))[0]])
    recency = (preference_by_order(b_first=False) - preference_by_order(b_first=True)) / 2
strength, control_strength = tie_break(preference), tie_break(control)
for name, values in [("X changed to Y", strength), ("control: filler changed", control_strength), ("for comparison, recency", recency)]:
    low, high = utils.bootstrap_ci(t.mean, values)
    print(f"{name:<26} {values.mean():+.2f} logits, 95% interval [{low:+.2f}, {high:+.2f}]")
flipped = ((preference[0] > 0) & (preference[1] < 0)).float().mean()
print(f"prefers B after X A and C after Y A: {flipped:.0%} of the sets")
utils.plot_tie_scatter(preference, control, f"One token before the last changes ({N_TIES} sets of tokens)")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/tie_scatter.png" width="560">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">X changed to Y             +5.54 logits, 95% interval [+5.15, +5.96]
control: filler changed    +0.12 logits, 95% interval [-0.01, +0.25]
for comparison, recency    +0.22 logits, 95% interval [-0.06, +0.50]
prefers B after X A and C after Y A: 77% of the sets</pre>

</details>

**Question - which of the three stories does this plot rule out, and what are the dots on the wrong side of an axis?**

<details>
<summary>Answer</summary>

**The [1.2] explanation is ruled out.** It says the ending makes no difference, which would put every dot on the dashed diagonal. The gray control dots do lie around it. The blue dots are below it, almost without exception: the same
`A`, with a different token in front of it, and the preference swings by 5.54 logits in
either direction (95% interval [5.15, 5.96]). Changing the filler before the `X` moves it by +0.12 (95% interval [−0.01, +0.25]).

**Recency is ruled out too**, as the main story. Whether a chunk comes second is worth +0.22 logits, 95% interval [−0.06, +0.50]: we can't exclude a small effect, but even the top of that interval is a fraction of what the context is
worth. So it's context.

The dots on the wrong side of an axis are sets of tokens where the model prefers `B` (or `C`) whatever the prompt ends in. 23% of the sets don't change sign. Tokens differ in how likely the model finds them at any time, and sometimes
that's worth more than the context. Our measure is a difference between two endings, so this prior
cancels out: a dot can sit on the wrong side of an axis and still be far below the diagonal.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Does the match on `A` matter at all?

There's a shortcut that our measure can't see. Imagine a model that never looks at `A`. It takes the token *before* the last one, the `X`, finds where it stood earlier, and copies whatever came two places after it. On our prompts
that's the right follower every time, in both orders and for both endings. It would get a perfect tie-break without doing any induction on `A`.

So we take the earlier `A`s away. Two different new tokens, `D` and `E`, replace them, and everything else stays where it was:

> `· · · ·  X D B  · · · ·  Y E C  · · · ·  X A`  → ?

**Make a prediction first:** what would the shortcut do with these prompts? And what's left of the tie-break if the model has to find an earlier `A` before the context can help?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def replace_before(prompts: Tensor, follower: Tensor, new_token: Tensor) -> Tensor:
    """The same prompts, except for the token right before `follower` (one token id per prompt)."""
    prompts = prompts.clone()
    prompts[t.arange(len(prompts)), (prompts == follower[:, None]).int().argmax(1) - 1] = new_token
    return prompts


new_tokens = utils.random_tie_parts(N_TIES, BOS, t.Generator().manual_seed(101), device)  # we use its b and c as D and E
with t.no_grad():
    no_a = tie_preference(lambda prompts: model(replace_before(replace_before(prompts, parts.b, new_tokens.b), parts.c, new_tokens.c)), parts)
print(f"{'preference for B over C':<24} {'after X A':>10} {'after Y A':>10} {'tie-break':>10}   95% interval")
for name, values in [("both earlier A's", preference), ("no earlier A", no_a)]:
    low, high = utils.bootstrap_ci(t.mean, tie_break(values))
    print(f"{name:<24} {values[0].mean():>+10.2f} {values[1].mean():>+10.2f} {tie_break(values).mean():>+10.2f}   [{low:+.2f}, {high:+.2f}]")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">preference for B over C   after X A  after Y A  tie-break   95% interval
both earlier A's              +6.05      -5.03      +5.54   [+5.15, +5.96]
no earlier A                  +0.59      -0.09      +0.34   [+0.21, +0.47]</pre>

</details>

<details>
<summary>Answer</summary>

The shortcut would score just as well as before, because `X` and `B` haven't moved. The model loses almost everything: 0.34 of the 5.54 logits are left. So it does need an earlier `A`. The context decides *which* `A` it follows, and
without one to follow it's worth very little.

This is the kind of control to look for whenever a measure gives full marks: which cheaper model would get them too?
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

- We wrote down what three stories predict before running anything, and found that no single prompt separates all three. Counterbalancing (both orders, both endings) does.
- On prompts with two earlier `A`s, the model's preference follows the token *before* the last `A`: a tie-break of 5.54 logits, against +0.12 for changing another token nearby.
- Without the two earlier `A`s, the same context is worth 0.34 logits. The model matches on `A` *and* on what came before it.
- The [1.2] explanation has no room for this. Yet in [8.4], every patching experiment seemed to support it.

We found this gap because we happened to think of the right prompt. Next, we'll build a test that doesn't need such luck.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Causal Scrubbing on a Toy
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Can we find out that an explanation is incomplete *without* already having thought of the right prompt? That's the question causal scrubbing was made for. Before we point it at the transformer, let's build it
somewhere we can check every answer by hand.

## A computation we understand completely

The "model" takes three digits $a, b, c \in \{0, \ldots, 9\}$ and computes two intermediate nodes and an output:

$$
\begin{aligned}
s &= a + b \\
d &= c - 5 \\
\text{out} &= \cos(\pi s) + 0.1 \tanh(d)
\end{aligned}
$$

The task is to predict $y = (-1)^{a+b}$: $+1$ when $a + b$ is even, $-1$ when it's odd. Since $\cos(\pi s) = (-1)^s$, the model gets the sign right every time, with a small error
from the distractor term $0.1 \tanh(d)$. The loss is the mean squared error.

We know exactly how this model works. Let's see whether causal scrubbing agrees.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def sample_toy(n: int, generator: t.Generator) -> Int[Tensor, "n 3"]:
    """n inputs (a, b, c), each digit uniform in 0..9."""
    return t.randint(0, 10, (n, 3), generator=generator)


def toy_nodes(x: Int[Tensor, "n 3"]) -> dict[str, Tensor]:
    a, b, c = x.float().unbind(-1)
    return {"a": a, "b": b, "c": c, "s": a + b, "d": c - 5}


def toy_output(s: Tensor, d: Tensor) -> Tensor:
    return t.cos(math.pi * s) + 0.1 * t.tanh(d)


def toy_label(x: Int[Tensor, "n 3"]) -> Tensor:
    return (-1.0) ** (x[:, 0] + x[:, 1]).float()


def mse(out: Tensor, y: Tensor) -> float:
    return ((out - y) ** 2).mean().item()


toy_generator = t.Generator().manual_seed(0)
TOY_POOL = sample_toy(20_000, toy_generator)  # the dataset we resample from
toy_x = sample_toy(4000, toy_generator)  # the inputs we evaluate on
nodes = toy_nodes(toy_x)
toy_original = mse(toy_output(nodes["s"], nodes["d"]), toy_label(toy_x))
print(f"Original loss: {toy_original:.4f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Original loss: 0.0081</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Hypotheses as equivalences

A causal-scrubbing hypothesis says, for each part of the computation, **which inputs are interchangeable**. "The output depends on $s$ only through its parity" means: for the
purpose of computing the output, any input $x'$ whose $a' + b'$ has the same parity as $a + b$ is as good as $x$. So we can test it by computing $s$ on such an $x'$ instead of $x$,
and checking that the loss doesn't go up. We'll call $x'$ a **donor** (the original writeup just says "resampled input").

Two anchors give the scale:

- the **original** loss (nothing resampled), and
- the **random** loss, where every node feeding the output is computed on a random, unrelated input from the dataset.

And the score of a hypothesis is the **loss recovered**:

$$
\text{loss recovered} = \frac{L_{\text{random}} - L_{\text{scrubbed}}}{L_{\text{random}} - L_{\text{original}}}
$$

which is 1 if scrubbing according to the hypothesis doesn't hurt at all, and 0 if it's as bad as resampling everything.

The core operation is **feature-preserving resampling**: for each input $x_i$, draw a random input from the dataset that has the same value of some feature.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `resample_matching` and `loss_recovered`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

`resample_matching(x, feature, pool, generator)` takes inputs `x` (shape `(n, k)`), a function `feature` mapping a batch of inputs to an integer tensor of shape `(batch,)`, and a
pool of candidate inputs. For each row $x_i$, it returns a row of `pool`, chosen uniformly at random among the rows $p$ with `feature(p) == feature(x_i)`. Every random choice should come from `generator`.

`loss_recovered(scrubbed, original, random)` implements the formula above.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def resample_matching(x: Tensor, feature: Callable[[Tensor], Tensor], pool: Tensor, generator: t.Generator) -> Tensor:
    """For each row of x, a uniformly random row of pool with the same feature value."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    x_feat, pool_feat = feature(x), feature(pool)
    out = t.empty_like(x)
    for value in x_feat.unique():
        rows = (x_feat == value).nonzero().flatten()
        candidates = (pool_feat == value).nonzero().flatten()
        picks = candidates[t.randint(0, len(candidates), (len(rows),), generator=generator)]
        out[rows] = pool[picks]
    return out
    # END SOLUTION


def loss_recovered(scrubbed: float, original: float, random: float) -> float:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return (random - scrubbed) / (random - original)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_resample_matching(resample_matching)
    tests.test_loss_recovered(loss_recovered)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

The rows of `x` that share a feature value also share their candidates. So loop over the feature values rather than over the rows.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Some features we'll use, and the random anchor: every node feeding the output ($s$ and $d$) computed on its own random input. "No constraint" is just a constant feature.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

NO_CONSTRAINT = lambda rows: t.zeros(len(rows), dtype=t.long)
PARITY_OF_SUM = lambda rows: (rows[:, 0] + rows[:, 1]) % 2
SAME_A = lambda rows: rows[:, 0]
PARITY_OF_A = lambda rows: rows[:, 0] % 2
PARITY_OF_B = lambda rows: rows[:, 1] % 2
SAME_C = lambda rows: rows[:, 2]


def resample(feature: Callable[[Tensor], Tensor]) -> Tensor:
    """A donor for every row of toy_x, with the same value of the feature."""
    return resample_matching(toy_x, feature, TOY_POOL, toy_generator)


def scrubbed_toy_loss(x: Tensor, s_from: Tensor, d_from: Tensor) -> float:
    """Loss when node s is computed on the inputs s_from and node d on d_from (the label always comes from x)."""
    return mse(toy_output(toy_nodes(s_from)["s"], toy_nodes(d_from)["d"]), toy_label(x))


toy_random = scrubbed_toy_loss(toy_x, resample(NO_CONSTRAINT), resample(NO_CONSTRAINT))
print(f"Random loss: {toy_random:.4f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Random loss: 2.0275</pre>

</details>

That's what you'd expect: with $s$ computed on a random input, the sign is wrong half the time, and a wrong sign costs $(\pm 2)^2 = 4$, so the loss is about 2.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - score four hypotheses

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

For each hypothesis below, choose the donors: `s_from`, the inputs that node $s$ is computed on, and `d_from`, the inputs that node $d$ is computed on. Put them in the dictionary `toy_donors` as `{name: (s_from, d_from)}`. Where a
hypothesis keeps the real input, use `toy_x` itself.

1. `"d doesn't matter"`: $s$ is computed on the real input, $d$ on a random one.
2. `"s only via its parity"`: the output depends on $s$ only through the parity of $a + b$, and $d$ doesn't matter.
3. `"s only via a"`: the output depends on $s$ only through $a$, and $d$ doesn't matter.
4. `"d only via c"`: the output depends on $d$ only through $c$, and we say nothing about $s$. (A sanity check: this is literally how $d$ is computed.)

**Make a prediction first:** which of the four will score close to 1? Look at the first one in particular: $d$ does change the output.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

# EXERCISE
# toy_donors = {}  # name -> (s_from, d_from)
# END EXERCISE
# SOLUTION
toy_donors = {
    "d doesn't matter": (toy_x, resample(NO_CONSTRAINT)),
    "s only via its parity": (resample(PARITY_OF_SUM), resample(NO_CONSTRAINT)),
    "s only via a": (resample(SAME_A), resample(NO_CONSTRAINT)),
    "d only via c": (toy_x, resample(SAME_C)),
}
# END SOLUTION

# HIDE
tests.test_toy_donors(toy_donors, toy_x)
# END HIDE

toy_scores = {}  # name -> (scrubbed loss, loss recovered)
for name, (s_from, d_from) in toy_donors.items():
    scrubbed = scrubbed_toy_loss(toy_x, s_from, d_from)
    toy_scores[name] = (scrubbed, loss_recovered(scrubbed, toy_original, toy_random))
    print(f"{name:<24} scrubbed loss {scrubbed:.4f}   loss recovered {toy_scores[name][1]:+.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Every donor is either `toy_x` or one call to `resample`. For each node, ask what the hypothesis says has to stay the same: that's the feature. If nothing has to, there's a feature for that too.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">All tests in `test_toy_donors` passed!
d doesn't matter         scrubbed loss 0.0080   loss recovered +1.000
s only via its parity    scrubbed loss 0.0080   loss recovered +1.000
s only via a             scrubbed loss 1.9540   loss recovered +0.036
d only via c             scrubbed loss 0.0081   loss recovered +1.000</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

- **"$d$ doesn't matter" passes, even though $d$ changes the output**: the output contains $0.1 \tanh(d)$.
  Scrubbing asks whether replacing $d$ with its value on another input changes the *loss*, on average. $d$'s
  contribution has nothing to do with the label, so a random $d$ is exactly as good as the real one. This is
  the most important thing to understand about causal scrubbing: it tests whether you've explained the model's *performance*,
  not whether you can reproduce every activation.
- **"$s$ only via its parity" passes**: the output uses $\cos(\pi s)$, which depends only on the parity of $s$.
- **"$s$ only via $a$" fails**: an input with the same $a$ but a random $b$ gets the parity of $a + b$ right only half the time, which is no better than random.
- **"$d$ only via $c$" passes** trivially, since $d$ is computed from $c$. That makes it a useful sanity check: if a hypothesis that's true by construction fails, the bug is in your scrubbing code.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Hypotheses about inner nodes: treeification

So far each hypothesis said something about the inputs to the *output*. A hypothesis can also say something about how an inner node is computed: "the parity of $s$ is determined by
the parity of $a$ and the parity of $b$". To test that, we compute $a$ on one donor (with the same parity of $a$) and $b$ on *another* (with the same parity of $b$), and
add them to get $s$.

Notice what just happened. $a$ and $b$ are now computed from *different* inputs, so the "model" we're running isn't the original computation graph any more: it's a **tree**, in
which every path from an input to the output can have its own input. Causal scrubbing always works on this treeified version of the model. That's what lets it test claims about
each path separately, and it's the main thing that distinguishes it from ordinary activation patching.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - a recursive hypothesis

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Implement `treeified_sum`, which computes the node $s$ for each row of `x` under the claim "$s$ depends on $a$ only through `a_feature` and on $b$ only through `b_feature`": every branch of the tree gets a donor of its own.

We'll use it to score **"$s$'s parity depends only on the parities of $a$ and $b$"**, and the wrong claim **"... only on the parity of $a$"**, where $b$ is random. In both, $d$ is random too.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def treeified_sum(
    x: Int[Tensor, "n 3"], a_feature: Callable, b_feature: Callable, pool: Int[Tensor, "m 3"], generator: t.Generator
) -> Float[Tensor, "n"]:
    """Node s = a + b, with a and b computed on two different donors."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    a = toy_nodes(resample_matching(x, a_feature, pool, generator))["a"]
    b = toy_nodes(resample_matching(x, b_feature, pool, generator))["b"]
    return a + b
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_treeified_sum(treeified_sum)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

If one donor supplied both $a$ and $b$, the claim would be weaker: "any input with this $a$-parity *and* this $b$-parity will do". How many donors does a tree with two branches need?
</details>

Now the two claims, scored:
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

d_random = toy_nodes(resample(NO_CONSTRAINT))["d"]
for name, b_feature in [("s = parity(a) + parity(b)", PARITY_OF_B), ("s = parity(a) + anything", NO_CONSTRAINT)]:
    s = treeified_sum(toy_x, PARITY_OF_A, b_feature, TOY_POOL, toy_generator)
    scrubbed = mse(toy_output(s, d_random), toy_label(toy_x))
    print(f"{name:<28} scrubbed loss {scrubbed:.4f}   loss recovered {loss_recovered(scrubbed, toy_original, toy_random):+.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">s = parity(a) + parity(b)    scrubbed loss 0.0080   loss recovered +1.000
s = parity(a) + anything     scrubbed loss 1.9519   loss recovered +0.037</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Why resample, rather than zero out?

Most ablation methods replace an activation with zero, or with its mean. Causal scrubbing insists on replacing it with its value on *another real input*. Let's see what difference that makes for $d$, which we know does nothing useful.

**Make a prediction first:** if you set $d$ to zero, will the loss be higher than the original, the same, or lower?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

zero_d = mse(toy_output(nodes["s"], t.zeros_like(nodes["d"])), toy_label(toy_x))
mean_d = mse(toy_output(nodes["s"], nodes["d"].mean().expand_as(nodes["d"])), toy_label(toy_x))
losses = {"original": toy_original, "resample d": toy_scores["d doesn't matter"][0], "mean-ablate d": mean_d, "zero-ablate d": zero_d}
for name, value in losses.items():
    print(f"{name:<14} loss {value:.4f}   loss recovered {loss_recovered(value, toy_original, toy_random):+.3f}")
utils.plot_toy_losses(losses, f"Three ways to remove d, on the toy (for scale: the random loss is {toy_random:.2f})")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/toy_ablations.png" width="600">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">original       loss 0.0081   loss recovered +1.000
resample d     loss 0.0080   loss recovered +1.000
mean-ablate d  loss 0.0021   loss recovered +1.003
zero-ablate d  loss 0.0000   loss recovered +1.004</pre>

</details>

**Question - two of these "removals" make the model better than itself. How can that be, and which bar answers the question "does it matter which value of $d$ the model gets"?**

<details>
<summary>Answer</summary>

Setting $d$ to a constant puts the model in a state it never visits on real inputs. Here that state happens to be harmless: it removes a source of noise, so the loss goes down and the loss recovered goes slightly above 1. In a real network
such a state is often harmful, and then zero ablation makes a component look more important than it is. Either way, it answers a different question from the one we meant to ask.

Resampling answers our question, because the replacement is always a value $d$ could really have had. The loss stays where it was, up to sampling noise: it doesn't matter which value of $d$ the model gets.
This is the argument for resampling ablations made in the causal scrubbing writeup, and it's why [8.1] preferred corrupted-prompt ablations to zero ablation.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

- A causal-scrubbing hypothesis says which inputs are interchangeable for each part of a computation. It's tested by recomputing each part on a donor that the hypothesis says is equivalent, and measuring how much of the original
  performance survives (loss recovered: 0 for "everything resampled", 1 for the model).
- The core operation is feature-preserving resampling from the data distribution.
- Scrubbing tests the *expected loss*, not the output. An activation that changes the output can still pass as "unimportant" if swapping it for another input's value doesn't change the loss on average.
- Hypotheses about inner nodes are tested on a *treeified* model, in which different paths to the output can see different inputs.
- Zero and mean ablation put activations in states the model never sees on real data, and can make a model look better or worse than it is.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Scrubbing a Transformer: Which Components?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
On the toy, scrubbing passed the explanations we knew to be right, and failed the ones we knew to be wrong. What does it say about the [1.2] explanation of induction, on the task that explanation was written for?

## The model and the task

We use the induction task from [8.4]: prompts $[\text{BOS}, r_1, \ldots, r_n, r_1, \ldots, r_n]$ of random tokens, with $n = 20$. The loss is the cross-entropy of the next token at the positions where induction can work (positions
$n + 1$ to
$2n - 1$).

There's one important difference from [8.4]. There, cutting an edge meant replacing a sender's output with its value on a fixed *corrupted* prompt (unrepeated random tokens).
Causal scrubbing instead resamples from the **task distribution**: other prompts of exactly the same kind, here other repeated random sequences. We'll come back to why that matters
in 6️⃣.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

HALF_LEN = 20
POS = slice(HALF_LEN + 1, 2 * HALF_LEN)  # the positions where induction can work


def induction_loss(logits: Float[Tensor, "batch seq d_vocab"], tokens: Int[Tensor, "batch seq"]) -> float:
    """Mean next-token cross-entropy at the induction positions."""
    logprobs = logits[:, POS].log_softmax(dim=-1)
    return -logprobs.gather(-1, tokens[:, POS.start + 1 : POS.stop + 1, None]).mean().item()

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

tokens = utils.repeated_random_tokens(BOS, (64,), HALF_LEN, t.Generator().manual_seed(0), device)
with t.no_grad():
    print(f"{tokens.shape[0]} prompts of length {tokens.shape[1]}; original induction loss {induction_loss(model(tokens), tokens):.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">64 prompts of length 41; original induction loss 3.199</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The pieces of a scrubbed forward pass

In the toy, the nodes were $s$ and $d$. Here they are the senders of [8.4]: the token embedding, the 12 layer-0 heads and the 12 layer-1 heads. Since the model has only two layers,
the tree we need is shallow:

- the **logits** read the embedding, the layer-0 heads and the layer-1 heads;
- each **layer-1 head** reads, through its query, key and value, the embedding and the layer-0 heads;
- the **layer-0 heads** read the embedding, and we won't make claims about their inputs (so they're always computed on whatever input they're given).

A hypothesis will say, for the logits, which senders' outputs are computed on the real input (all others come from a donor); and, for the query, key and value input of
each kept layer-1 head, which senders it reads from the real input. We need three building blocks: the layer-0 outputs on any input, a layer-1 head's output given its three inputs,
and the input of a layer-1 head under a claim about its senders.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - layer-0 outputs

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵⚪⚪⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Implement `layer0_outputs`, which returns a dict mapping `"embed"` and `"0.0"`, ..., `"0.11"` to that sender's output, each of shape `(*batch_dims, seq, d_model)`. The input can
have any number of leading batch dimensions (we'll need this in 4️⃣), but the model only takes one.

Cache `hook_embed` and `blocks.0.attn.hook_z` and turn each head's $z$ into its output with that head's $W_O$. TransformerLens could do that for you with `hook_result`, but that tensor has an extra head dimension of size
`d_model`, which is fine for 64 prompts and catastrophic for the 2,600 we'll run at once later. Nothing after layer 0 is needed, so don't compute it (`stop_at_layer`).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def layer0_outputs(model: HookedTransformer, tokens: Int[Tensor, "... seq"]) -> dict[str, Float[Tensor, "... seq d_model"]]:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    batch_dims, seq = tokens.shape[:-1], tokens.shape[-1]
    flat = tokens.reshape(-1, seq)
    _, cache = model.run_with_cache(flat, names_filter=lambda name: name in ("hook_embed", "blocks.0.attn.hook_z"), stop_at_layer=1)
    z = cache["blocks.0.attn.hook_z"]
    outputs = {"embed": cache["hook_embed"]}
    for head in range(model.cfg.n_heads):
        outputs[f"0.{head}"] = z[:, :, head] @ model.W_O[0, head]
    return {name: out.reshape(*batch_dims, seq, -1) for name, out in outputs.items()}
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_layer0_outputs(layer0_outputs)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
These 13 vectors are everything a layer-1 head can read. To know what's *in* them, it helps to know where each layer-0 head looks. You measured this in [8.4]; here it is again, for all 12 heads.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

with t.no_grad():
    _, cache = model.run_with_cache(tokens, names_filter="blocks.0.attn.hook_pattern", stop_at_layer=1)
pattern0 = cache["blocks.0.attn.hook_pattern"].mean(0)  # (head, query position, key position)
by_offset = t.stack([pattern0.diagonal(offset=-d, dim1=-2, dim2=-1)[:, 7 - d :].mean(-1) for d in range(7)], dim=-1)
utils.plot_offsets(by_offset, "Where the layer-0 heads look (average over 64 prompts)")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/layer0_offsets.png" width="560">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**What do you notice?** Which heads could tell an induction head about the tokens *before* the current one, and how do they differ?

<details>
<summary>Answer</summary>

Head 0.7 looks exactly one token back, with all of its attention. Head 0.4 spreads its attention over the last few tokens: 0.21 one back, 0.31 two back and 0.17 three back. Heads 0.9 and 0.10 also look back a little, and 0.11 and 0.9
mostly look at the current token. The others spread their attention over the whole prompt.

Keep this picture in mind. A head's output at position $j$ can only carry information about the tokens it looked at from position $j$, so it says who *could* tell an induction head about the previous token, or about the one before that.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - a layer-1 head from three inputs

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

A layer-1 head has three inputs, and a hypothesis can say something different about each. So we need the head as a function of three *separate* residual streams, each of shape `(batch, seq, d_model)`. Implement:

- `head1_attention(model, head, q_in, k_in)`, the head's attention pattern, of shape `(batch, seq, seq)`;
- `head1_forward(model, head, q_in, k_in, v_in)`, its output (after $W_O$, without $b_O$).

Two things to remember from [8.4]'s `run_graph`: the attention is causal, and this model has *shortformer* positional embeddings, which are added to the inputs of the queries and keys but never to the values.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def head1_attention(
    model: HookedTransformer, head: int, q_in: Float[Tensor, "batch seq d_model"], k_in: Float[Tensor, "batch seq d_model"]
) -> Float[Tensor, "batch seq seq"]:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    seq = q_in.shape[1]
    pos = model.W_pos[:seq]
    q = (q_in + pos) @ model.W_Q[1, head] + model.b_Q[1, head]
    k = (k_in + pos) @ model.W_K[1, head] + model.b_K[1, head]
    scores = q @ k.transpose(-1, -2) / model.cfg.d_head**0.5
    causal = t.triu(t.ones(seq, seq, dtype=t.bool, device=q_in.device), diagonal=1)
    return scores.masked_fill(causal, float("-inf")).softmax(dim=-1)
    # END SOLUTION


def head1_forward(
    model: HookedTransformer,
    head: int,
    q_in: Float[Tensor, "batch seq d_model"],
    k_in: Float[Tensor, "batch seq d_model"],
    v_in: Float[Tensor, "batch seq d_model"],
) -> Float[Tensor, "batch seq d_model"]:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    v = v_in @ model.W_V[1, head] + model.b_V[1, head]
    return (head1_attention(model, head, q_in, k_in) @ v) @ model.W_O[1, head]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_head1_forward(head1_attention, head1_forward)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - inputs that read only some senders

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Implement `sender_restricted_input`. It returns the residual stream that a layer-1 head reads, under the claim "this input reads only the senders in `senders` (from the real
input)":

$$
x_{\text{in}} = b_O^{(0)} + \sum_{s \in \text{senders}} \text{out}_s(x) + \sum_{s \notin \text{senders}} \text{out}_s(x')
$$

where $x'$ is a donor from the task distribution. Draw it with exactly one call, `utils.repeated_random_tokens(BOS, tokens.shape[:-1], HALF_LEN, generator, tokens.device)` (the
test reproduces it). If `senders` is `None`, every sender reads the real input, and you don't need a donor. An empty list is different: it means that *no* sender reads the real input.

(We use one shared donor for all the senders that aren't claimed. Full causal scrubbing would give each of them its own independent input; see the bonus section.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def sender_restricted_input(
    model: HookedTransformer, tokens: Int[Tensor, "... seq"], senders: list[str] | None, generator: t.Generator
) -> Float[Tensor, "... seq d_model"]:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if senders is None:  # the residual stream after layer 0: no need to split it into 13 senders
        return model(tokens.reshape(-1, tokens.shape[-1]), stop_at_layer=1).reshape(*tokens.shape, -1)
    donor = utils.repeated_random_tokens(BOS, tokens.shape[:-1], HALF_LEN, generator, tokens.device)
    real, other = layer0_outputs(model, tokens), layer0_outputs(model, donor)
    return model.b_O[0] + sum(real[name] if name in senders else other[name] for name in real)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_sender_restricted_input(sender_restricted_input)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The scrubbed forward pass

Now we can assemble everything. We'll write a hypothesis as a dictionary:

- `hypothesis["logits"]`: the list of senders whose outputs the logits read from the real input. Every other sender's output is taken from the *unmodified model* run on a donor. (A sender the hypothesis says is unimportant is
  resampled *with everything upstream of it*: the hypothesis says nothing about its inside.)
- `hypothesis[(head, "q")]`, `(head, "k")`, `(head, "v")` for each kept layer-1 head: a `Claim` about that input. In this part a claim only lists senders; in 4️⃣ we'll add claims about positions.

Kept layer-1 heads are recomputed with `head1_forward` from their claimed inputs, so that a claim about a head's inputs affects what the logits see.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@dataclass
class Claim:
    """What one input of a layer-1 head depends on."""

    senders: list[str] | None = None  # which senders it reads from the real input (None: all of them)
    offsets: list[int] | None = None  # which token positions, relative to the reader's position, the information comes from (None: any) - used from 4️⃣ on


@t.no_grad()
def layer1_outputs(model: HookedTransformer, tokens: Int[Tensor, "batch seq"]) -> Float[Tensor, "batch seq head d_model"]:
    """The real outputs of all layer-1 heads (after W_O), on the given tokens."""
    _, cache = model.run_with_cache(tokens, names_filter="blocks.1.attn.hook_z", stop_at_layer=2)
    return t.einsum("bphe,hed->bphd", cache["blocks.1.attn.hook_z"], model.W_O[1])


def claimed_input(model: HookedTransformer, tokens: Tensor, claim: Claim, generator: t.Generator) -> Tensor:
    """The input of a layer-1 head under a claim. (In 4️⃣ you'll extend this to claims about positions.)"""
    assert claim.offsets is None, "Claims about positions come in section 4️⃣"
    return sender_restricted_input(model, tokens, claim.senders, generator)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `scrubbed_logits`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20-25 minutes on this exercise.
> ```

Implement `scrubbed_logits(model, tokens, hypothesis, generator)`, which returns the logits of the model scrubbed according to `hypothesis`. Build the final residual stream as:

$$
b_O^{(0)} + b_O^{(1)} + \sum_{\text{senders } s} \begin{cases} \text{out}_s(x) & s \in \texttt{hypothesis["logits"]} \\ \text{out}_s(x'_s) & \text{otherwise} \end{cases}
$$

where:

- for the embedding and layer-0 heads, $\text{out}_s(x)$ is that sender's real output;
- for a kept layer-1 head, $\text{out}_s(x)$ is recomputed from its three claimed inputs, each given by `claimed_input(model, tokens, claim, generator)`. An input the hypothesis doesn't mention gets `Claim()`, which restricts nothing;
- for a sender that isn't kept, $\text{out}_s(x'_s)$ is its real output on a donor. Use one donor for the embedding and all layer-0 heads together, and another for all layer-1 heads together (draw them with `utils.repeated_random_tokens`).

Then unembed, with $W_U$ and $b_U$. A missing `"logits"` key means that nothing is kept: the hypothesis `{}` resamples everything, which is our random anchor.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def scrubbed_logits(
    model: HookedTransformer, tokens: Int[Tensor, "batch seq"], hypothesis: dict, generator: t.Generator
) -> Float[Tensor, "batch seq d_vocab"]:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    kept = hypothesis.get("logits", [])
    real0 = layer0_outputs(model, tokens)
    other0 = layer0_outputs(model, utils.repeated_random_tokens(BOS, tokens.shape[:-1], HALF_LEN, generator, tokens.device))
    other1 = layer1_outputs(model, utils.repeated_random_tokens(BOS, tokens.shape[:-1], HALF_LEN, generator, tokens.device))
    resid = model.b_O[0] + model.b_O[1] + sum(real0[name] if name in kept else other0[name] for name in real0)
    for head in range(model.cfg.n_heads):
        if f"1.{head}" in kept:
            inputs = [claimed_input(model, tokens, hypothesis.get((head, side), Claim()), generator) for side in "qkv"]
            resid = resid + head1_forward(model, head, *inputs)
        else:
            resid = resid + other1[:, :, head]
    return resid @ model.W_U + model.b_U
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_scrubbed_logits(scrubbed_logits, Claim)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Start with the three things that don't depend on the hypothesis: the real layer-0 outputs, the layer-0 outputs of one donor, and the layer-1 outputs of another. Everything after that is choosing between them, except for the kept
layer-1 heads.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Scrubbing is random, so we'll average each hypothesis over a few resamples, and report their spread. Let's set up the anchors.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

N_RESAMPLES = 5
scrub_generator = t.Generator().manual_seed(1)


def scrubbed_loss(data: Tensor, hypothesis: dict) -> float:
    return induction_loss(scrubbed_logits(model, data, hypothesis, scrub_generator), data)


def anchors(data: Tensor) -> tuple[float, float]:
    """The original and the random loss on these prompts."""
    with t.no_grad():
        original = induction_loss(model(data), data)
    return original, statistics.mean(scrubbed_loss(data, {}) for _ in range(N_RESAMPLES))


ANCHORS = anchors(tokens)


def score(hypothesis: dict, data: Tensor | None = None, data_anchors: tuple[float, float] | None = None) -> tuple[float, float]:
    """Mean and standard deviation of loss recovered over the resamples (on the 64 prompts, unless you pass other data)."""
    if data is None:
        data, data_anchors = tokens, ANCHORS
    values = [loss_recovered(scrubbed_loss(data, hypothesis), *(data_anchors or anchors(data))) for _ in range(N_RESAMPLES)]
    return statistics.mean(values), statistics.stdev(values)


EVERYTHING = {"logits": ["embed"] + [f"{layer}.{h}" for layer in range(2) for h in range(N_HEADS)]}
print(f"original loss {ANCHORS[0]:.3f}, random loss {ANCHORS[1]:.3f}")
print(f"keep everything: loss recovered {score(EVERYTHING)[0]:.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">original loss 3.199, random loss 14.114
keep everything: loss recovered 1.000</pre>

</details>

The model's loss at the induction positions is 3.20 nats. Resampling everything (every sender the logits read, taken from other repeated sequences) gives 14.11, which is worse
than a uniform guess over the vocabulary ($\ln 50278 \approx 10.8$): the resampled heads confidently predict the *other* sequence's tokens. Keeping everything reproduces the
original loss, which is the sanity check that your scrubbed forward pass is wired correctly.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Which heads, and which edges?

Our first hypotheses are about components:

1. **"Only the induction heads"**: the logits read the embedding (the direct path) and heads 1.4 and 1.10 from the real input; every other head's output is resampled. The induction heads' own inputs are left alone.
2. **"The [1.2] circuit"**: as above, and also each induction head's query reads only the embedding, its key reads only head 0.7, and its value reads only the embedding. This is the circuit from [1.2], and the reference circuit we used
   in [8.4].
3. **"The [1.2] circuit, plus the embedding into the keys"**, in case the keys need the current token too.

**Make a prediction first:** the second hypothesis is the [1.2] explanation written as components, with every edge that patching found most important. Will it recover more or less than half of what the first one does? And will letting
the keys read the embedding as well (the third) help much?

Before the scores, look at one prompt. You know the picture on the left from [1.2]: an induction head's attention on a repeated sequence has a stripe, from each token of the second half to the token after its first occurrence. On the
right are the same two heads on the same prompt, with their queries and keys scrubbed according to the [1.2] circuit.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

stripe_generator = t.Generator().manual_seed(2)


def scrubbed_pattern(head: int, q: Claim, k: Claim) -> Float[Tensor, "seq seq"]:
    """Attention pattern of a layer-1 head on the first prompt, when its query and key follow these claims."""
    return head1_attention(model, head, *(claimed_input(model, tokens[:1], claim, stripe_generator) for claim in (q, k)))[0]


patterns = {}
for head in INDUCTION:
    patterns[f"1.{head}, the model"] = scrubbed_pattern(head, Claim(), Claim())
    patterns[f"1.{head}, scrubbed: the [1.2] circuit"] = scrubbed_pattern(head, Claim(["embed"]), Claim(["0.7"]))
utils.plot_stripes(patterns, HALF_LEN, "Two induction heads on one prompt, before and after scrubbing")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/scrubbed_stripes.png" width="620">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">1.4, the model                           attention on the stripe 0.63, on BOS 0.32
1.4, scrubbed: the [1.2] circuit         attention on the stripe 0.10, on BOS 0.86
1.10, the model                          attention on the stripe 0.87, on BOS 0.10
1.10, scrubbed: the [1.2] circuit        attention on the stripe 0.22, on BOS 0.73</pre>

</details>

**What do you notice?** What has survived of the stripe, what hasn't, and where did the attention go?

<details>
<summary>Answer</summary>

The stripe is still in the right place. Whatever is left of the heads' attention lands on the token after the first occurrence, so the [1.2] circuit isn't pointing them somewhere wrong. But it's a shadow of what it was: on this prompt,
head 1.4 puts 0.10 of its attention on the stripe instead of 0.63, and head 1.10 0.22
instead of 0.87. The rest has gone to BOS, where these heads look when nothing matches well enough.

So with only the embedding in the query and only 0.7 in the key, the match is *right* but *weak*.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the scores, on all 64 prompts.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def induction_hypothesis(q: Claim = Claim(), k: Claim = Claim(), v: Claim = Claim()) -> dict:
    """The logits read the direct path and the two induction heads; both heads' inputs follow the given claims."""
    hypothesis = {"logits": ["embed", "1.4", "1.10"]}
    for head in INDUCTION:
        hypothesis[(head, "q")], hypothesis[(head, "k")], hypothesis[(head, "v")] = q, k, v
    return hypothesis


CIRCUIT = "[1.2] circuit: q<-embed, k<-0.7, v<-embed"
component_results = {
    "only the induction heads (+ direct path)": score(induction_hypothesis()),
    CIRCUIT: score(induction_hypothesis(q=Claim(["embed"]), k=Claim(["0.7"]), v=Claim(["embed"]))),
    "[1.2] circuit + embed into the keys": score(induction_hypothesis(q=Claim(["embed"]), k=Claim(["embed", "0.7"]), v=Claim(["embed"]))),
}
HEADS_ONLY = component_results["only the induction heads (+ direct path)"][0]
for name, (mean, std) in component_results.items():
    print(f"{name:<44} loss recovered {mean:.3f} ± {std:.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">only the induction heads (+ direct path)     loss recovered 0.941 ± 0.003
[1.2] circuit: q&lt;-embed, k&lt;-0.7, v&lt;-embed    loss recovered 0.327 ± 0.006
[1.2] circuit + embed into the keys          loss recovered 0.347 ± 0.011</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

Keeping only the two induction heads and the direct path, and resampling the outputs of the other 22 heads, recovers 0.94: the claim that heads 1.4 and 1.10 do the induction is
largely right. The later hypotheses keep the same components and make further claims about their inputs, so this is the score to compare them with.

But the [1.2] circuit recovers only 0.33. Saying where each induction head's inputs come from (query and value from the embedding, key from head 0.7) costs about two thirds of the
behaviour, and letting the keys read the embedding as well barely helps (0.35). Something in the circuit's claims about the inputs is badly wrong, although patching found every one of its edges important. "These edges matter" and
"nothing else matters" are different claims, and only scrubbing tested the second one.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - which claim is wrong?

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

The [1.2] circuit makes three claims about the induction heads' inputs at once. Score each claim on its own, leaving the other two inputs unrestricted, and store the results of `score` in `single_claim_results` under the names
`"q reads only the embedding"`, `"k reads only head 0.7"` and `"v reads only the embedding"`. Which one is responsible for most of the drop?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

# EXERCISE
# single_claim_results = {}  # name -> (mean, std)
# END EXERCISE
# SOLUTION
single_claim_results = {
    "q reads only the embedding": score(induction_hypothesis(q=Claim(["embed"]))),
    "k reads only head 0.7": score(induction_hypothesis(k=Claim(["0.7"]))),
    "v reads only the embedding": score(induction_hypothesis(v=Claim(["embed"]))),
}
# END SOLUTION
# HIDE
tests.test_single_claim_results(single_claim_results, HEADS_ONLY)
# END HIDE
for name, (mean, std) in single_claim_results.items():
    print(f"{name:<28} loss recovered {mean:.3f} ± {std:.3f}")

utils.plot_hypothesis_ladder(
    {**component_results, **single_claim_results}, "Claims about which senders the induction heads read",
    reference={"only the induction heads": HEADS_ONLY},
    colours={CIRCUIT: "tab:orange", "only the induction heads (+ direct path)": "tab:gray"},
)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/component_claims.png" width="720">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Look at how `component_results` was filled in just above. An argument you leave out of `induction_hypothesis` restricts nothing.
</details>

<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">All tests in `test_single_claim_results` passed!
q reads only the embedding   loss recovered 0.390 ± 0.007
k reads only head 0.7        loss recovered 0.459 ± 0.008
v reads only the embedding   loss recovered 0.816 ± 0.006</pre>

</details>

**Question - "the query reads only the embedding" costs a lot. Does that show that the query needs something other than the current token?**

<details>
<summary>Answer</summary>

No. All three claims cost something, and the query claim costs the most (0.39, next to 0.46 for the keys and 0.82 for the values). But these are claims about *which sender* an input reads. The current token doesn't only arrive through
the embedding: heads 0.9 and 0.11 attend to the current token about half and two thirds of the time, so their outputs carry it too. "Only the
embedding" throws that away, even if "the query carries the current token" is perfectly true.

So a low score here is ambiguous. We need a way to make claims about the information itself, whichever senders it arrives through.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

- Scrubbing a transformer means recomputing each kept component from inputs the hypothesis says are equivalent. Senders the hypothesis says are unimportant are taken, with everything upstream of them, from a donor.
- The claim that only heads 1.4 and 1.10 (plus the direct path) matter for induction recovers 0.94 of the loss.
- The [1.2] circuit, which also says where each induction head's inputs come from, recovers only 0.33.
- That could mean that the explanation is wrong about *what* the inputs carry, or just that the same information also travels through other senders. Claims about senders can't tell these apart.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Scrubbing What the Heads Read
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The [1.2] circuit names the right heads, but its claims about *which senders* they read cost a lot. Is that because the information is wrong, or only because the same information also arrives through other senders?

## Claims about information, not components

The [1.2] explanation is really about *what information* an input carries: "the query carries the current token", "the key
carries the previous token". Several senders could carry the current token, and it shouldn't matter which.

Causal scrubbing can test that kind of claim directly. "The query at position $i$ depends only on token $i$" means: replacing the whole query input at position $i$ with the query
input computed on a *different sequence that has the same token at position $i$* shouldn't change anything. So for each position $i$ we need a different donor $x^{(i)}$, which
agrees with $x$ at position $i$ and is random everywhere else, and we take the query input at position $i$ from the run on $x^{(i)}$.

In general, a claim "this input at position $j$ depends only on the tokens at positions $j - d$ for $d \in D$" (the `offsets` field of `Claim`) is tested by drawing, for every
position $j$, a donor that agrees with $x$ at positions $\{j - d : d \in D\}$, running layer 0 on all of these donors at once, and reading each position's input from its own
donor.

For example, the [1.2] explanation makes three such claims: queries $D = \{0\}$ (the current token), keys $D = \{1\}$ (the previous token), values $D = \{0\}$ (the token at the
attended position).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - per-position resampling

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Implement `per_position_resample(tokens, offsets, bos, half_len, generator)`. For a batch of `tokens` of shape `(batch, seq)`, it returns a tensor of shape `(seq, batch, seq)`. Copy number $j$ is a sample from the task distribution
*given that* it agrees with `tokens` at positions $j - d$, for every $d$ in `offsets` with $j - d \geq 0$. Draw all the
fresh sequences with one call to `utils.repeated_random_tokens(bos, (seq, batch), half_len, generator, tokens.device)`.

Here's the trap. Every sample from the task distribution is a *repeated* sequence, and that's what makes it a legitimate stand-in for $x$. Suppose you draw a repeated sequence and then paste one token of $x$ into it. What have you got
now? The test
checks that all of your donors still belong to the task distribution.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def per_position_resample(
    tokens: Int[Tensor, "batch seq"], offsets: list[int], bos: int, half_len: int, generator: t.Generator
) -> Int[Tensor, "copy batch seq"]:
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    batch, seq = tokens.shape
    half = utils.repeated_random_tokens(bos, (seq, batch), half_len, generator, tokens.device)[:, :, 1 : half_len + 1]
    for j in range(seq):
        for d in offsets:
            if j - d >= 1:  # position 0 is BOS in every sequence already
                half[j, :, (j - d - 1) % half_len] = tokens[:, j - d]
    first = t.full((seq, batch, 1), bos, device=tokens.device)
    return t.cat([first, half, half], dim=-1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_per_position_resample(per_position_resample)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

A repeated sequence is determined by its first half. Which entry of the first half decides the token at position $p$?
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Let's look at the donors for one position of one prompt: $j = 25$, in the second half. Its twin in the first half is position 5. The brackets mark where a donor agrees with the real prompt.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

j, shown = 25, [*range(2, 8), *range(22, 28)]
donor_generator = t.Generator().manual_seed(4)
print(f"{'position':<22}" + "".join(f"{p:>8}" for p in shown))
print(f"{'the real prompt':<22}" + "".join(f"{token:>8}" for token in tokens[0, shown].tolist()))
for offsets in ([0], [1], [1, 2, 3]):
    donor = per_position_resample(tokens[:1], offsets, BOS, HALF_LEN, donor_generator)[j, 0]
    cells = [f"[{donor[p]}]" if donor[p] == tokens[0, p] else f"{donor[p]} " for p in shown]
    print(f"{f'a donor for {offsets}':<22}" + "".join(f"{cell:>8}" for cell in cells))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">
position                     2       3       4       5       6       7      22      23      24      25      26      27
the real prompt           5239    6933    3760    8963    6379    4427    5239    6933    3760    8963    6379    4427
a donor for [0]          8188    4530    6118   [8963]   7408    4652    8188    4530    6118   [8963]   7408    4652 
a donor for [1]          1394    8284   [3760]   4704    4985    7434    1394    8284   [3760]   4704    4985    7434 
a donor for [1, 2, 3]   [5239]  [6933]  [3760]   3392    8541    1132   [5239]  [6933]  [3760]   3392    8541    1132 </pre>

</details>

**What do you notice?** The claims only mention tokens near position 25. Why do the donors also agree with the prompt near position 5, and what would the induction heads see if they didn't?

<details>
<summary>Answer</summary>

A donor for $\{0\}$ agrees with the prompt at position 25, so, being a repeated sequence, it also agrees at position 5. There's no repeated sequence that agrees at one of the two and not at the other. Had you only pasted the token at
position 25, the donor's
second half would no longer repeat its first half there. The layer-0 heads would be reading a kind of sequence that the task never produces, and a drop in the score could come from that rather than from the claim.

Everything else in the donor is different. So if the input of an induction head at position 25 is just as good when it's computed on this donor, it really didn't depend on anything else.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - claims about positions

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Now redefine `claimed_input` to handle `claim.offsets`. If `offsets` is `None`, behave as before. Otherwise build the per-position donors, compute `sender_restricted_input` on
all of them at once (it accepts extra leading dimensions, giving shape `(seq, batch, seq, d_model)`), and for each position $j$ take position $j$ of copy $j$. The result has shape `(batch,
seq, d_model)`, like any other input.

(`scrubbed_logits` looks up `claimed_input` by name each time it's called, so once you've redefined it, `scrubbed_logits` uses the new version automatically.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def claimed_input(model: HookedTransformer, tokens: Tensor, claim: Claim, generator: t.Generator) -> Tensor:
    """The input of a layer-1 head under a claim about which senders it reads and which positions they carry."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if claim.offsets is None:
        return sender_restricted_input(model, tokens, claim.senders, generator)
    copies = per_position_resample(tokens, claim.offsets, BOS, HALF_LEN, generator)
    inputs = sender_restricted_input(model, copies, claim.senders, generator)  # (copy, batch, seq, d_model)
    positions = t.arange(tokens.shape[1], device=tokens.device)
    return inputs[positions, :, positions].transpose(0, 1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_claimed_input(claimed_input, Claim)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint - the indexing</summary>

This is a diagonal: over the copy dimension and the position dimension together. If you index both with the same `arange`, watch where PyTorch puts the batch dimension.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The [1.2] explanation as a claim about information

Let's score it: queries carry the current token ($D = \{0\}$), keys the previous token ($D = \{1\}$), values the current token ($D =
\{0\}$). All senders are allowed (`senders=None`): we only constrain *which tokens* the inputs depend on.

The tie prompts of 1️⃣ were built so that the explanation has nothing to say about them. These prompts are different. The cell first counts how many of the 64 contain any token twice within a half: only there could an induction head
face two earlier `A`s.

**Make a prediction first:** if there's almost nothing to choose between, how much of the loss will the explanation recover? As much as "only the induction heads", or less, and by how much?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

ties = sum(len(row[1 : HALF_LEN + 1].unique()) < HALF_LEN for row in tokens)
print(f"prompts with a token that occurs twice within a half: {ties} of {len(tokens)}\n")

textbook = induction_hypothesis(q=Claim(offsets=[0]), k=Claim(offsets=[1]), v=Claim(offsets=[0]))
info_results = {
    "[1.2] explanation: q=[0], k=[1], v=[0]": score(textbook),
    "  only its q=[0]": score(induction_hypothesis(q=Claim(offsets=[0]))),
    "  only its k=[1]": score(induction_hypothesis(k=Claim(offsets=[1]))),
    "  only its v=[0]": score(induction_hypothesis(v=Claim(offsets=[0]))),
}
print(f"{'only the induction heads':<40} loss recovered {HEADS_ONLY:.3f}")
for name, (mean, std) in info_results.items():
    print(f"{name:<40} loss recovered {mean:.3f} ± {std:.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">prompts with a token that occurs twice within a half: 1 of 64

only the induction heads                 loss recovered 0.941
[1.2] explanation: q=[0], k=[1], v=[0]   loss recovered 0.531 ± 0.011
  only its q=[0]                         loss recovered 0.560 ± 0.006
  only its k=[1]                         loss recovered 0.534 ± 0.009
  only its v=[0]                         loss recovered 0.937 ± 0.004</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

Only 1 of the 64 prompts contains a token twice within a half, so there are almost no ties to break. That makes the result surprising. As a claim about information, the explanation recovers 0.53: better than the same story told with
senders (0.33), but far from the 0.94 of leaving the inputs alone.

Taking the three claims one at a time:

- **The value claim holds up.** "The value input at position $j$ depends only on token $j$" recovers 0.94, which we can't tell apart from leaving it alone (0.94).
- **The key claim fails**: "the key at position $j$ depends only on token $j - 1$" recovers 0.53.
- **So does the query claim**: "the query at position $i$ depends only on token $i$" recovers 0.56.

So the keys and queries carry more than one token each, and the induction heads rely on it *even where there's no tie to break*. We'd have guessed from 1️⃣ that context only matters when the model has to choose. Scrubbing says
otherwise, and it said so on the ordinary prompts, without anyone
having to think of a special one.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - refine the hypothesis

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Use scrubbing as feedback to find out what the queries and keys *do* depend on. Score at least the hypotheses below, under these names in `refined_results` (the test and the ladder plot read them), and add any others you want to try.

- Keys that depend on more than the previous token, with queries and values unconstrained: `"k=[0,1]"`, `"k=[1,2]"`, `"k=[1,2,3]"`.
- The same for queries, with keys and values unconstrained: `"q=[0,1]"`, `"q=[0,1,2]"`.
- `"refined"`, your own best explanation: one claim about positions for *each* of the three inputs, as specific as you can make it while it still recovers most of the loss. And `"refined+"`, a more permissive version of it. Keep the two
  hypotheses in the variables `refined` and `refined_plus`, because later cells use them.
- Two **controls**, hypotheses we know are wrong: `"control: k=[5]"`, where the keys depend only on the token 5 positions back, and `"control: v=[1]"`, where the values depend only on the previous token.

Each value is the `(mean, std)` pair that `score` returns.

**Make a prediction first:** the explanation gives the keys one token, the previous one. Suppose you may give them a second one. Which will help more, the key's own token or the token two back? And will it buy a few points of loss
recovered, or a large step?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

# EXERCISE
# refined, refined_plus = {}, {}  # two hypotheses, each with a claim about positions for q, k and v
# refined_results = {}  # name -> (mean, std)
# END EXERCISE
# SOLUTION
refined = induction_hypothesis(q=Claim(offsets=[0, 1, 2]), k=Claim(offsets=[1, 2, 3]), v=Claim(offsets=[0]))
refined_plus = induction_hypothesis(q=Claim(offsets=[0, 1, 2, 3]), k=Claim(offsets=[0, 1, 2, 3, 4]), v=Claim(offsets=[0]))
refined_results = {
    "k=[0,1]": score(induction_hypothesis(k=Claim(offsets=[0, 1]))),
    "k=[1,2]": score(induction_hypothesis(k=Claim(offsets=[1, 2]))),
    "k=[1,2,3]": score(induction_hypothesis(k=Claim(offsets=[1, 2, 3]))),
    "q=[0,1]": score(induction_hypothesis(q=Claim(offsets=[0, 1]))),
    "q=[0,1,2]": score(induction_hypothesis(q=Claim(offsets=[0, 1, 2]))),
    "refined": score(refined),
    "refined+": score(refined_plus),
    "control: k=[5]": score(induction_hypothesis(k=Claim(offsets=[5]))),
    "control: v=[1]": score(induction_hypothesis(v=Claim(offsets=[1]))),
}
# END SOLUTION
# HIDE
tests.test_refined_results(refined_results, HEADS_ONLY, refined, refined_plus)
# END HIDE
for name, (mean, std) in refined_results.items():
    print(f"{name:<16} loss recovered {mean:.3f} ± {std:.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

A claim about positions leaves `senders` alone. Build the hypotheses the same way as `textbook` and its three parts, one keyword argument per constrained input.
</details>

<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">All tests in `test_refined_results` passed!
k=[0,1]          loss recovered 0.561 ± 0.004
k=[1,2]          loss recovered 0.796 ± 0.005
k=[1,2,3]        loss recovered 0.875 ± 0.006
q=[0,1]          loss recovered 0.827 ± 0.005
q=[0,1,2]        loss recovered 0.897 ± 0.007
refined          loss recovered 0.869 ± 0.008
refined+         loss recovered 0.919 ± 0.003
control: k=[5]   loss recovered 0.118 ± 0.003
control: v=[1]   loss recovered 0.049 ± 0.008</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The hypothesis ladder

First the raw picture again: head 1.10 on the prompt from 3️⃣, with its queries and keys scrubbed according to three of these hypotheses.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

patterns = {
    "the model": scrubbed_pattern(10, Claim(), Claim()),
    "[1.2] explanation: q=[0], k=[1]": scrubbed_pattern(10, Claim(offsets=[0]), Claim(offsets=[1])),
    "refined: q=[0,1,2], k=[1,2,3]": scrubbed_pattern(10, Claim(offsets=[0, 1, 2]), Claim(offsets=[1, 2, 3])),
    "control: k=[5]": scrubbed_pattern(10, Claim(), Claim(offsets=[5])),
}
utils.plot_stripes(patterns, HALF_LEN, "Head 1.10 on one prompt, under claims about tokens")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/refined_stripes.png" width="620">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">the model                                attention on the stripe 0.87, on BOS 0.10
[1.2] explanation: q=[0], k=[1]          attention on the stripe 0.49, on BOS 0.43
refined: q=[0,1,2], k=[1,2,3]            attention on the stripe 0.92, on BOS 0.06
control: k=[5]                           attention on the stripe 0.01, on BOS 0.80</pre>

</details>

**What do you notice?** Compare the two scrubbed patterns in the middle with the model's, and with the control.

<details>
<summary>Answer</summary>

With one token in the query and one in the key, about half of the stripe is there, and it's patchy: some positions match well, others hardly. With three tokens in each, the stripe is as dark as the model's (0.92 of the attention, next
to 0.87). The control is empty: a key that only knows the token 5 back can't match anything, and nearly all
the attention goes to BOS.

This is one prompt and one draw of the donors, so don't read much into the second decimal. That's what the scores are for.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now let's put the main results on one chart: the component hypothesis from 3️⃣, the [1.2] explanation as a claim about information, the refinements and the controls.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

ladder = {
    "[1.2] circuit (which senders)": component_results[CIRCUIT],
    **info_results,
    **{name: refined_results[name] for name in ["k=[0,1]", "k=[1,2]", "k=[1,2,3]", "q=[0,1]", "q=[0,1,2]"]},
    **{name: value for name, value in refined_results.items() if name.startswith(("refined", "control"))},
}
colours = {name: "tab:red" for name in ladder if name.startswith("control")}
colours |= {name: "tab:green" for name in ladder if name.startswith("refined")}
colours |= {"[1.2] explanation: q=[0], k=[1], v=[0]": "tab:orange", "[1.2] circuit (which senders)": "tab:gray"}
utils.plot_hypothesis_ladder(
    ladder, "Claims about which tokens the induction heads read",
    reference={"only the induction heads": HEADS_ONLY}, colours=colours,
)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/hypothesis_ladder.png" width="750">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Question - in one sentence each: what do the queries depend on, and what do the keys depend on? And why isn't "claim more tokens until the score is 1" a good way to do science?**

<details>
<summary>Answer</summary>

**The queries depend on the current token and the one or two before it, and the keys on the previous two or three tokens.** Together with "the values depend on the attended token", those claims (our `refined`) recover 0.87. With
`q=[0,1,2,3]` and `k=[0,1,2,3,4]` (our `refined+`) it's 0.92, next to 0.94 for making no claim about the inputs at all. The two controls recover 0.12 and 0.05, so the method doesn't
hand out high scores for free.

It matters *which* tokens you add. Giving the keys their own token as well as the previous one hardly helps (0.56, from 0.53), while the token two back takes them to 0.80.

As for adding tokens until the score reaches 1: a claim that allows more tokens rules out less. The claim "the input depends on every token" recovers as much as making no claim at all (0.94), and it says just as little. Each step up
the ladder has to be paid for in specificity.
The refined hypothesis is still worth something, because it names three or four positions out of 41, and because it could have failed.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Two checks before we believe it

We picked the refined hypothesis by looking at its score, so its score on the same 64 prompts is probably a little too good. Let's score the finalists on 64 prompts we haven't used, with their own anchors.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

fresh_tokens = utils.repeated_random_tokens(BOS, (64,), HALF_LEN, t.Generator().manual_seed(1000), device)
fresh_anchors = anchors(fresh_tokens)
finalists = {
    "only the induction heads": (induction_hypothesis(), (HEADS_ONLY, 0)),
    "[1.2] explanation": (textbook, info_results["[1.2] explanation: q=[0], k=[1], v=[0]"]),
    "refined": (refined, refined_results["refined"]),
    "refined+": (refined_plus, refined_results["refined+"]),
    "control: k=[5]": (induction_hypothesis(k=Claim(offsets=[5])), refined_results["control: k=[5]"]),
}
changes = [score(hypothesis, fresh_tokens, fresh_anchors)[0] - first for hypothesis, (first, _) in finalists.values()]
print(f"largest change among the {len(finalists)} scores: {max(changes, key=abs):+.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">largest change among the 5 scores: +0.011</pre>

</details>

No score moves by more than 0.011, far less than the gaps between these hypotheses. With dozens of similar candidates we'd have had more room to fool ourselves.

The second check is harder to pass. A good explanation should predict something it wasn't fitted to. So far, all the refined hypothesis has done is describe a loss on repeated sequences.

Go back to the tie prompts. In 1️⃣ the two endings differed in the token right before `A`. We can move that difference further back: at distance 3, the chunks are `X s t A B` and `Y s t A C`, and the prompt ends in `X s t A`. The
tokens `s` and `t` are the same in all three places,
so they can't help.

**Make a prediction first:** the refined hypothesis says that queries carry the current token and the two before it, and keys the three tokens before them. Going by that, at which distances should the ending still decide between `B`
and `C`, and where should it stop?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

by_distance = {}
for distance in range(1, 7):
    distance_parts = utils.random_tie_parts(N_TIES, BOS, t.Generator().manual_seed(200 + distance), device, distance=distance)
    with t.no_grad():
        values = tie_break(tie_preference(model, distance_parts))
    by_distance[distance] = (values.mean().item(), *utils.bootstrap_ci(t.mean, values))
    print(f"distance {distance}: tie-break {by_distance[distance][0]:+.2f} logits, 95% interval [{by_distance[distance][1]:+.2f}, {by_distance[distance][2]:+.2f}]")
utils.plot_distance_curve(by_distance, "How far back does the model look to choose between two A's?")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/tie_distance.png" width="620">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">distance 1: tie-break +5.54 logits, 95% interval [+5.13, +5.96]
distance 2: tie-break +2.28 logits, 95% interval [+2.09, +2.48]
distance 3: tie-break +0.95 logits, 95% interval [+0.83, +1.09]
distance 4: tie-break +0.42 logits, 95% interval [+0.34, +0.50]
distance 5: tie-break +0.28 logits, 95% interval [+0.19, +0.38]
distance 6: tie-break +0.21 logits, 95% interval [+0.14, +0.29]</pre>

</details>

**Question - did the prediction hold?**

<details>
<summary>Answer</summary>

Mostly, and the way it falls off is informative. The tie-break is 5.54 logits at distance 1, 2.28 at distance 2 and 0.95 at distance 3, and only 0.42 to 0.21 beyond that. A claim that queries carry exactly three tokens predicts a clean
stop after distance 2. The real thing fades rather than stops, and even at distance 6 the interval doesn't include 0. That
fits the ladder too: each extra token there bought less than the one before.

What the hypothesis got right is something it was never fitted to. We learned "a few tokens of context" from a loss on repeated sequences, and it told us how far back the model would look on prompts of a kind that doesn't occur there.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

- A claim that an input "depends only on the tokens at these positions" is tested by per-position resampling: each position's input is computed on its own donor, which agrees with the real sequence at those positions. The donor has to
  be drawn *conditional on* them. Pasting tokens into a repeated sequence would take it out of the task distribution.
- The [1.2] explanation recovers 0.53 of the loss. Its value claim holds up (0.94), and its query and key claims each fail.
- Queries that carry the current token and the 2 before it, and keys that carry the previous 3 tokens, recover 0.87, next to 0.94 without any claim about the inputs. Deliberately wrong claims recover 0.12 and 0.05.
- The refined hypothesis also predicted something new: how far back the model looks when it has to choose between two earlier `A`s.

We know *what* the inputs carry. We don't know which head puts it there, or what the induction heads do with it.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 5️⃣ Back to the Two A's: Swapping One Message
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Scrubbing says that the keys and queries carry a few tokens of context. It doesn't say who puts them there, or what the induction heads do with them. For that, let's go back to the two `A`s.

You already have the suspects. Head 0.7 looks one token back. Head 0.4 looks one to three tokens back, and in [8.4] ACDC kept its edges into the keys and the queries of both induction heads. We had a hunch about it there:
its message might say something about the *context* of a token. We also said that we hadn't shown it.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - two rival explanations

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

No code here either. Suppose head 0.4's message into the *keys* matters for the tie prompts. There are at least two different reasons why it could:

- **Volume.** Its message makes an earlier `A` stand out more: "there was an `A` before me, and this is a real sequence". It turns up the match with *every* earlier `A`, and something else does the choosing.
- **Address.** Its message says *which tokens came before*. It's what makes one `A` different from another.

Think of the two things an induction head has to do on a tie prompt. It has to **find** the earlier `A`s, which we'll measure by its attention on `B` plus its attention on `C`. And it has to **choose** between them, which we'll measure
by its attention on the right one minus its attention on the
wrong one.

1. We *remove* 0.4's message from the keys, by taking it from an unrelated prompt. What does each explanation predict for "find" and for "choose"?
2. We *swap* it: 0.4's message into the keys now comes from the same prompt with `X` and `Y` exchanged in the two chunks (`Y A B … X A C … X A`). Everything else stays. What does each explanation predict now?
3. Which of the two experiments separates the explanations better, and what would you run as a control for it?

<details>
<summary>Answer</summary>

| | remove: find | remove: choose | swap: find | swap: choose |
| --- | --- | --- | --- | --- |
| volume | falls | falls along with it | unchanged | unchanged |
| address | unchanged | falls to 0 | unchanged | **changes sign** |

The swap is the better experiment. Under removal, "choose" falls either way, and you'd have to argue about whether it fell *more* than "find" did. A real head could also do a bit of both. In the swap, the donor's message is just as
loud as the original one. The only thing that's different is what it says. So
"volume" predicts that nothing happens, and "address" predicts that the model goes for the wrong token, although every token in the prompt still points to the right one.

Notice what "address" leaves open. It says what the message *carries*, and not how the induction heads use it. There could be a step that only breaks ties. Or a key could simply collect points, some for the right token and some for the
right context, and the highest total wins. Both predict the same change of sign, so the swap can't separate them.

A good control changes the message too, in a way that neither explanation cares about: for example, exchange two *other* tokens near the two `A`s, like the fillers right before `X` and `Y`. It may not change the message by as much, so
measure that as well. Doing the same thing to the other 12 senders is a second control.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - run the model with one message replaced

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Implement `patched_run(model, tokens, q_donors, k_donors)`. It runs the whole model on `tokens`, except that some of the messages the layer-1 heads read come from other prompts: `k_donors = {"0.4": other}` means that the *keys* of all
layer-1 heads
get head 0.4's output from the run on `other`, at every position. `q_donors` does the same for the queries. The values, the direct path to the logits and all the other messages stay real.

The literature has names for all of this. Replacing what one component says to one other component is **path patching**, which you know from [1.4.1]. If the donor differs from the prompt in exactly one fact, it's also called
an **interchange intervention**. And [1.2]'s names for "a layer-0 head writes into the
keys" and "... into the queries" are K-composition and Q-composition.

Return two things:

- the logits at the last position, of shape `(batch, d_vocab)`;
- the attention from the last position to every position, averaged over the induction heads 1.4 and 1.10, of shape `(batch, seq)`.

You have all the pieces from 3️⃣. Without any donors, the logits should be the model's own.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def patched_run(
    model: HookedTransformer, tokens: Int[Tensor, "batch seq"], q_donors: dict[str, Tensor] | None = None, k_donors: dict[str, Tensor] | None = None
) -> tuple[Float[Tensor, "batch d_vocab"], Float[Tensor, "batch seq"]]:
    q_donors, k_donors = q_donors or {}, k_donors or {}
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    real = layer0_outputs(model, tokens)
    different = {id(donor): donor for donor in [*q_donors.values(), *k_donors.values()]}  # several senders often share a donor: run it once
    runs = {key: layer0_outputs(model, donor) for key, donor in different.items()}

    def read(donors: dict[str, Tensor]) -> Tensor:
        messages = {name: runs[id(donors[name])][name] if name in donors else real[name] for name in real}
        return model.b_O[0] + sum(messages.values())

    q_in, k_in, v_in = read(q_donors), read(k_donors), read({})
    resid = v_in + model.b_O[1] + sum(head1_forward(model, head, q_in, k_in, v_in) for head in range(model.cfg.n_heads))
    attention = sum(head1_attention(model, head, q_in, k_in)[:, -1] for head in INDUCTION) / len(INDUCTION)
    return resid[:, -1] @ model.W_U + model.b_U, attention
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_patched_run(patched_run)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Write a small inner function that builds one input of layer 1 from a dictionary of donors, and call it three times. What dictionary do the values get?
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Before any averages, let's look at the example prompt from 1️⃣. Each row is the attention of the two induction heads from the last `A`. In the second, third and fourth row, one layer-0 head's message into the *keys* comes from an
unrelated tie prompt.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

prompt = utils.tie_prompt(example, b_first=True, ends_with_x=True)
stranger = utils.tie_prompt(utils.random_tie_parts(1, BOS, t.Generator().manual_seed(2), device), b_first=True, ends_with_x=True)
strips = {"the model": patched_run(model, prompt)[1][0]}
for sender in ["0.7", "0.4", "0.9"]:
    strips[f"{sender} removed from the keys"] = patched_run(model, prompt, k_donors={sender: stranger})[1][0]
utils.plot_attention_strips(strips, utils.tie_labels(example, True, True), "Attention from the last A on one tie prompt that ends in X A (B is the right answer)")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/tie_removals.png" width="850">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**What do you notice?** Losing 0.7 and losing 0.4 both hurt, but not in the same way. Describe what the induction heads can and can't still do in each case.

<details>
<summary>Answer</summary>

**Without 0.7's message, the heads are lost.** They no longer look at `B` or at `C`. Most of the attention goes to BOS, which is where these heads look when nothing matches.

**Without 0.4's message, they aren't lost, they're undecided.** Apart from BOS, they still go to the two places right after an `A`, and nowhere else. But now they give `B` and `C` about the same attention, as if they no longer knew
which of the two they were looking for. This is what the [1.2] explanation predicted for the *whole* model.

Without 0.9's message, nothing much changes. So it isn't just that these heads are fragile.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - write the experiment and its control

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 25-35 minutes on this exercise.
> ```

Now the real thing. Implement `tie_experiment(model, parts, senders, side, donor)`. For each of the four versions of the tie prompt (two orders, two endings), it runs the model with the messages of all `senders` into one `side` (`"q"`
or `"k"`) taken from a donor
prompt, and it returns a dictionary with three tensors of shape `(n,)`, averaged over the four versions:

- `"right"` and `"wrong"`: the attention on the token that followed `A` the time when the *predecessor matched the ending*, and on the other one. When the prompt ends in `Y A`, the right one is `C`.
- `"preference"`: the logit of the right token minus the logit of the wrong one.

`donor` says which prompt the messages come from:

| `donor` | for `side="k"` | for `side="q"` |
| --- | --- | --- |
| `"none"` | no donor: the model as it is | the same |
| `"unrelated"` | the previous prompt of the batch (the first one gets the last) | the same |
| `"swap"` | the same prompt with the tokens `X` and `Y` exchanged in the two chunks (the ending stays) | the same prompt with the other ending |
| `"filler"` | the same prompt with the two filler tokens right before `X` and right before `Y` exchanged | the same prompt with the filler right before the *ending* replaced by `parts.spare` |

`utils.follower_positions(parts, b_first)` gives the positions of `B` and `C`. `parts.distance` is the distance from `X` to `A`: 1 in the prompts of 1️⃣, but your function should also work for the longer chunks of 4️⃣, because we'll
use it on them.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def tie_experiment(model: HookedTransformer, parts: utils.TieParts, senders: list[str], side: str, donor: str) -> dict[str, Float[Tensor, "n"]]:
    """Attention on the right and wrong follower of A, and the preference for the right one, with some messages into the queries or keys replaced."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    rows = t.arange(len(parts), device=parts.a.device)
    results = {"preference": 0, "right": 0, "wrong": 0}
    for b_first in (True, False):
        pos_b, pos_c = utils.follower_positions(parts, b_first)
        for ends_with_x in (True, False):
            tokens = utils.tie_prompt(parts, b_first, ends_with_x)
            source = tokens.clone()
            if donor == "unrelated":
                source = tokens.roll(1, dims=0)
            elif donor in ("swap", "filler"):
                back = parts.distance + (donor == "filler")  # how far before A the token to change is
                if side == "k":
                    in_b, in_c = pos_b - 1 - back, pos_c - 1 - back
                    source[:, in_b], source[:, in_c] = tokens[:, in_c], tokens[:, in_b]
                elif donor == "swap":
                    source = utils.tie_prompt(parts, b_first, not ends_with_x)
                else:
                    source[:, -1 - back] = parts.spare
            donors = {} if donor == "none" else {sender: source for sender in senders}
            logits, attention = patched_run(model, tokens, **{f"{side}_donors": donors})

            preference = logits[rows, parts.b] - logits[rows, parts.c]
            right, wrong = (pos_b, pos_c) if ends_with_x else (pos_c, pos_b)
            results["preference"] = results["preference"] + (preference if ends_with_x else -preference) / 4
            results["right"] = results["right"] + attention[:, right] / 4
            results["wrong"] = results["wrong"] + attention[:, wrong] / 4
    return results
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_tie_experiment(tie_experiment)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Get the case `side="k"`, `donor="swap"`, `parts.distance == 1` right first. Write out the prompt `· · · · X A B · · · · Y A C · · · · X A` and count back from `B`: where is `X`, and where is the filler before it? Then ask what changes
at distance 2.
</details>

<details>
<summary>Help - my "swap" gives the same result as "none"</summary>

Check that you exchanged the tokens in a copy of the prompt (`clone`), and that both halves of the exchange read from the original.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The plane: find, and choose

Now we can draw what the removals hinted at, for 128 sets of tokens. Every dot will be one version of the model. Across: how much attention lands on the two followers of `A` together (**find**). Up: how much more of it lands on the
right one (**choose**).

We'll remove each of the 13 senders from the keys in turn. Then, for head 0.4 alone, we'll do the swap and its control.

**Make a prediction first:** you've stated what "volume" and "address" predict. Now commit: where on the plane will the model land when 0.4's message into the keys is *swapped*? Remember that the prompt itself doesn't change.

We start with the example prompt from 1️⃣, before and after the swap.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

pos_b, pos_c = utils.follower_positions(example, b_first=True)
swapped = prompt.clone()
swapped[:, [pos_b - 2, pos_c - 2]] = prompt[:, [pos_c - 2, pos_b - 2]]  # X and Y change places, in the donor only
strips = {
    "the model": patched_run(model, prompt)[1][0],
    "0.4 swapped in the keys": patched_run(model, prompt, k_donors={"0.4": swapped})[1][0],
}
utils.plot_attention_strips(strips, utils.tie_labels(example, True, True), "The same prompt twice, attention from the last A: only 0.4's message into the keys differs", highlight=[pos_b, pos_c])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/tie_swap.png" width="850">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**What do you notice?** The two rows show the same tokens, and `B` is the right answer in both. Compare the two red columns, and then all the others.

<details>
<summary>Answer</summary>

`B` falls from 0.67 to 0.26, and `C` rises from 0.17 to 0.58. The heads look at the same two places as before, and have changed their mind about which one they want. No token of the prompt has changed.
</details>

That's one prompt. Now for all 128 sets of tokens, with every sender removed once, and the control.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

SENDERS = ["embed"] + [f"0.{h}" for h in range(N_HEADS)]
runs = {"the model": tie_experiment(model, parts, [], "k", "none")}
runs |= {f"{sender} removed": tie_experiment(model, parts, [sender], "k", "unrelated") for sender in SENDERS}
runs |= {"0.4 swapped": tie_experiment(model, parts, ["0.4"], "k", "swap"), "0.4 filler control": tie_experiment(model, parts, ["0.4"], "k", "filler")}

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - draw the plane

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

`runs` maps 16 names to the dictionaries that your `tie_experiment` returned. Compute `find` and `choose`, two dictionaries with the same names and one tensor of shape `(128,)` each, and draw one dot per name at the two means.

A plot like this is easier to read with its limits drawn in. Where are the dots of a model that puts all of its attention on the right follower? All of it on the wrong one? And of a model that's torn between the two? Draw those three
lines first. Then label the five versions of the model that matter for our two explanations, and
leave the others gray.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

# EXERCISE
# find, choose = {}, {}  # name -> tensor of shape (n,)
# # then draw the plane
# END EXERCISE
# SOLUTION
find = {name: run["right"] + run["wrong"] for name, run in runs.items()}
choose = {name: run["right"] - run["wrong"] for name, run in runs.items()}
fig, ax = plt.subplots(figsize=(8.4, 6))
for slope, note, corner in [(1, "all on the right follower", (0.76, 0.85)), (0, "a tie", (0.99, 0.02)), (-1, "all on the wrong follower", (0.76, -0.88))]:
    ax.plot([0, 1], [0, slope], color="gray", lw=1, ls="-" if slope else "--")
    ax.text(*corner, note, color="gray", fontsize=9, ha="right")
styles = {  # colour, marker, size, position of the label
    "the model": ("black", "*", 170, (10, 12)),
    "0.7 removed": ("tab:orange", "o", 90, (-6, 22)),
    "0.4 removed": ("tab:blue", "o", 90, (-78, -14)),
    "0.4 swapped": ("tab:red", "D", 90, (12, -4)),
    "0.4 filler control": ("tab:green", "s", 230, (14, -10)),
}
start = (find["the model"].mean().item(), choose["the model"].mean().item())
for name in runs:
    x, y = find[name].mean().item(), choose[name].mean().item()
    colour, marker, size, shift = styles.get(name, ("tab:gray", "o", 45, None))
    ax.scatter(x, y, color=colour, marker=marker, s=size, zorder=4 if name == "the model" else 3 if shift else 2)
    if shift:
        ax.annotate(name, (x, y), textcoords="offset points", xytext=shift, color=colour)
        ax.annotate("", (x, y), start, arrowprops={"arrowstyle": "->", "color": colour, "alpha": 0.4, "shrinkA": 9, "shrinkB": 7})
ax.set(xlim=(-0.02, 1), ylim=(-1, 1), xlabel="find: attention on B plus attention on C", ylabel="choose: right follower minus wrong follower")
ax.set_title("One message into the keys replaced (gray: each of the other 11 senders removed)", fontsize=11)
plt.show()
# END SOLUTION
# HIDE
tests.test_find_and_choose(find, choose, runs)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/find_and_choose.png" width="720">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**What do you notice?** Look at where the arrows go. Which intervention moves the model left, and which one moves it down?

And the same in numbers:
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

print(f"{'keys':<20} {'find':>5} {'choose':>7}  {'95% interval':<16} {'preference':>10}")
for name, run in runs.items():
    low, high = utils.bootstrap_ci(t.mean, choose[name])
    print(f"{name:<20} {find[name].mean():>5.2f} {choose[name].mean():>+7.2f}  [{low:+.2f}, {high:+.2f}]   {run['preference'].mean():>+10.2f}")
print(f"\nwith 0.4 swapped, the preference is for the wrong token in {(runs['0.4 swapped']['preference'] < 0).float().mean():.0%} of the {N_TIES} sets")

# how much do the swap and its control change 0.4's message at B and C?
prompts, followers = utils.tie_prompt(parts, True, True), list(utils.follower_positions(parts, True))
for name, back in [("swap", 2), ("filler control", 3)]:  # the exchanged tokens are this far before B and C
    donor = prompts.clone()
    donor[:, [pos - back for pos in followers]] = prompts[:, [pos - back for pos in followers[::-1]]]
    message, other = (layer0_outputs(model, x)["0.4"][:, followers] for x in (prompts, donor))
    size = (other - message).norm(dim=-1).mean() / message.norm(dim=-1).mean()
    print(f"{name:<15} changes 0.4's message by {size:.2f} of its norm")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">keys                  find  choose  95% interval     preference
the model             0.66   +0.39  [+0.36, +0.41]        +5.54
embed removed         0.67   +0.39  [+0.37, +0.41]        +5.33
0.0 removed           0.66   +0.38  [+0.35, +0.41]        +5.45
0.1 removed           0.65   +0.38  [+0.35, +0.40]        +5.40
0.2 removed           0.66   +0.38  [+0.35, +0.41]        +5.45
0.3 removed           0.66   +0.39  [+0.36, +0.41]        +5.52
0.4 removed           0.46   +0.02  [+0.01, +0.04]        +0.44
0.5 removed           0.66   +0.38  [+0.36, +0.41]        +5.50
0.6 removed           0.66   +0.38  [+0.36, +0.41]        +5.51
0.7 removed           0.03   +0.02  [+0.01, +0.03]        +0.39
0.8 removed           0.65   +0.38  [+0.35, +0.41]        +5.43
0.9 removed           0.65   +0.37  [+0.35, +0.40]        +5.36
0.10 removed          0.64   +0.36  [+0.34, +0.39]        +5.18
0.11 removed          0.67   +0.39  [+0.36, +0.42]        +5.57
0.4 swapped           0.66   -0.34  [-0.37, -0.32]        -4.68
0.4 filler control    0.66   +0.38  [+0.36, +0.41]        +5.53

with 0.4 swapped, the preference is for the wrong token in 99% of the 128 sets
swap            changes 0.4's message by 0.95 of its norm
filler control  changes 0.4's message by 0.52 of its norm</pre>

</details>

**Question - which explanation survives, volume or address? And what does head 0.7 do?**

<details>
<summary>Answer</summary>

**Address survives.** With 0.4's message swapped, the model lands on the other side of the tie line: it still finds the two `A`s (0.66 of its attention, next to 0.66), but it now prefers the wrong one (−0.34, next to +0.39). Remember
what the prompt looks like in that run. Every token in it still points to the same right answer as before. The *only* thing that changed is what one of 24 heads says to the keys, and the model's preference follows that head in 99% of
the sets. "Volume" has no explanation for that.

The filler control lands next to the model. It's a smaller change than the swap: it moves 0.4's message by 0.52 of its norm, and the swap by 0.95, because the fillers are one place further back, where 0.4 looks less. So the control alone
doesn't settle it. The *sign* does: a message that was merely different would push the model toward the tie line, as removing it does, and not across.

**What we've shown is what the message carries**: enough about what came before each earlier `A` to turn the choice around. We haven't shown a separate step that breaks ties. A sum explains these dots just as well: a key scores for
following an `A`, scores more for the right context, and the softmax compares the totals.

The removals fit that picture. Removing 0.4 puts the model almost exactly on the tie line (+0.02), just as the [1.2] explanation would have it. It also costs some of the attention on the two `A`s altogether (0.46, from 0.66), so
there's a bit of volume in 0.4's message as well: a key that matches in two ways scores higher than a key that matches in one.

**Head 0.7 does something else.** Without its message, the heads stop finding the `A`s at all (0.03). It says "the token before me was an `A`", and in these prompts nothing else gets a position enough score to compete with BOS. The
other 11 senders, removed one by one, all stay close to the model.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Use the explanation to predict the next experiment

If the story is right, it should tell us which messages matter without running anything. The query at the last `A` has to say "`X` came before me", and the key at `B` has to say "`X` came before the `A` before me". So count tokens back
from each of them, and
look at which layer-0 heads reach that far in the heatmap of 3️⃣.

We'll swap each sender's message, into the queries and into the keys, and turn the preference into the **share of the tie-break** that this message carries:

$$
\text{share} = \frac{\text{preference} - \text{preference after the swap}}{2 \times \text{preference}}
$$

It's 0 if the swap changes nothing, and 1 if it turns the preference around completely. Swapping all 13 senders at once should give about 1, on either side. A share describes one swap with everything else in place. Shares don't have to
add up to 1: a match is a *product* of a query and a key, and there's a softmax after it.

**Make a prediction first:** at distance 1, `X` is one token before the last `A`, and two tokens before `B`. At distance 2 it's two before the last `A`, and three before `B`. Which of the four messages, 0.7 or 0.4 into the queries or
the keys, carry the tie-break at distance 1? And which of them stops
mattering at distance 2?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def share(preference: Tensor, swapped: Tensor) -> Tensor:
    return (preference.mean(-1) - swapped.mean(-1)) / (2 * preference.mean(-1))


share_maps = {}
for distance in (1, 2):
    map_parts = utils.random_tie_parts(N_TIES, BOS, t.Generator().manual_seed(300 + distance), device, distance=distance)
    whole = tie_experiment(model, map_parts, [], "k", "none")["preference"]
    grid = t.zeros(len(SENDERS) + 1, 2)
    print(f"distance {distance}: preference {whole.mean():+.2f}")
    for column, side in enumerate("qk"):
        for row, senders in enumerate([*[[sender] for sender in SENDERS], SENDERS]):
            swapped = tie_experiment(model, map_parts, senders, side, "swap")["preference"]
            grid[row, column] = share(whole, swapped)
            if senders in (["0.4"], ["0.7"]):
                low, high = utils.bootstrap_ci(share, whole, swapped)
                print(f"  {senders[0]} into the {'queries' if side == 'q' else 'keys   '}: share {grid[row, column]:.2f}, 95% interval [{low:.2f}, {high:.2f}]")
    share_maps[f"X is {distance} before A"] = grid
utils.plot_share_maps(share_maps, [*SENDERS, "all 13"], "Which message says what came before A?")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/share_maps.png" width="640">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">distance 1: preference +5.35
  0.4 into the queries: share 0.31, 95% interval [0.30, 0.33]
  0.7 into the queries: share 0.55, 95% interval [0.53, 0.58]
  0.4 into the keys   : share 0.92, 95% interval [0.88, 0.95]
  0.7 into the keys   : share -0.00, 95% interval [-0.00, -0.00]
distance 2: preference +2.77
  0.4 into the queries: share 0.77, 95% interval [0.74, 0.81]
  0.7 into the queries: share 0.00, 95% interval [0.00, 0.00]
  0.4 into the keys   : share 0.73, 95% interval [0.68, 0.78]
  0.7 into the keys   : share -0.00, 95% interval [-0.00, 0.00]</pre>

</details>

**Question - at distance 1, the queries and the keys get the same information from different heads. Why?**

<details>
<summary>Answer</summary>

Count back from each of them. The query sits *on* the last `A`, so `X` is one token back: head 0.7 sees it perfectly, and 0.4 sees it a little. The key sits on `B`, and there `X` is two tokens back. 0.7 looks exactly one back, and
finds the `A`. It can't say anything about `X`. So the keys depend on 0.4 (a share of 0.92), and the queries on 0.7 (0.55) with some
help from 0.4 (0.31).

At distance 2 everything moves back by one. Now 0.7 sees a token that is the same in both chunks from either position, and it drops out: 0.00 in the queries. Head 0.4 is left to carry the message on both sides, 0.77 in the queries
and 0.73 in the keys.

This is worth a moment. We predicted a change in what each head does for the model from nothing more than where it looks, and the interventions agree. It also shows that "0.7 is the previous-token head for the keys" was only half of
its job: in the queries, the same message says what came before the *current* token.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Scrub the new story

We started with an explanation in words, and now we have a better one. Let's give it the same treatment: keep only the messages the story names, and take *everything else* that the queries and keys read from unrelated tie prompts. The
queries and the keys get
different donors, so that nothing can match by accident.

- **The [1.2] story:** queries read the embedding, keys read 0.7.
- **The new story:** queries read the embedding, 0.7 and 0.4. Keys read 0.7 (is there an `A` before me?) and 0.4 (what came before that `A`?).

**Make a prediction first:** which of the two can still find the earlier `A`s, and which can still choose?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def score_story(parts: utils.TieParts, q_reads: list[str], k_reads: list[str]) -> tuple[Tensor, float, float]:
    """The preference for the right token, find and choose, when the queries and keys read only these senders from the real prompt."""
    preference, right, wrong = 0, 0, 0
    rows = t.arange(len(parts), device=parts.a.device)
    for b_first in (True, False):
        pos_b, pos_c = utils.follower_positions(parts, b_first)
        for ends_with_x in (True, False):
            prompts = utils.tie_prompt(parts, b_first, ends_with_x)
            q_source, k_source = prompts.roll(1, 0), prompts.roll(2, 0)
            logits, attention = patched_run(
                model, prompts,
                q_donors={sender: q_source for sender in SENDERS if sender not in q_reads},
                k_donors={sender: k_source for sender in SENDERS if sender not in k_reads},
            )
            sign = 1 if ends_with_x else -1
            preference = preference + sign * (logits[rows, parts.b] - logits[rows, parts.c]) / 4
            right = right + attention[:, pos_b if ends_with_x else pos_c].mean().item() / 4
            wrong = wrong + attention[:, pos_c if ends_with_x else pos_b].mean().item() / 4
    return preference, right + wrong, right - wrong


stories = {
    "everything (the model)": (SENDERS, SENDERS),
    "the [1.2] story": (["embed"], ["0.7"]),
    "the new story": (["embed", "0.7", "0.4"], ["0.7", "0.4"]),
    "new story, without 0.4 in the keys": (["embed", "0.7", "0.4"], ["0.7"]),
}
story_parts = utils.random_tie_parts(N_TIES, BOS, t.Generator().manual_seed(400), device)
print(f"{'queries and keys read only':<36} {'find':>5} {'choose':>7} {'preference':>11}  95% interval")
for name, (q_reads, k_reads) in stories.items():
    kept, found, chosen = score_story(story_parts, q_reads, k_reads)
    low, high = utils.bootstrap_ci(t.mean, kept)
    print(f"{name:<36} {found:>5.2f} {chosen:>+7.2f} {kept.mean():>+11.2f}  [{low:+.2f}, {high:+.2f}]")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">queries and keys read only            find  choose  preference  95% interval
everything (the model)                0.65   +0.38       +5.49  [+5.05, +5.93]
the [1.2] story                       0.30   -0.01       -0.06  [-0.26, +0.13]
the new story                         0.44   +0.25       +3.52  [+3.14, +3.92]
new story, without 0.4 in the keys    0.27   -0.01       -0.05  [-0.23, +0.12]</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

The [1.2] story finds the earlier `A`s some of the time, and can't choose between them: its preference for the right token is −0.06, an interval around 0. This is the tie that the introduction said it predicts. It isn't what the model does.

The new story names five messages out of 26 and keeps +3.52 of the model's +5.49 logits. That's most of the effect, and also clearly less than all of it. The rest is in messages we left out, for example 0.9, 0.10 and 0.11 in the
queries, which all had small shares or carry the current token too. Taking 0.4 out of the keys of the new story leaves nothing we can measure (−0.05, again an interval around 0), although the queries still know what came before the
last `A`: a query that asks for `X A` needs a key that says so.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - a tie of your own

Build your own tie. Some ideas, all of which only need a change to the cell below:

- `distance=3`: does the new story still hold when `X` is three tokens before `A`? Compare `"0.4"` with `"0.10"`, the other head with a little weight at that distance.
- `gap=12`: does it matter how long ago the two chunks were?
- `senders=["0.7", "0.4"]` with `side="q"`: two messages swapped at once.
- `donor="filler"` for any of these. The control should stay near the model.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

my_parts = utils.random_tie_parts(N_TIES, BOS, t.Generator().manual_seed(500), device, distance=1, gap=12)
for donor in ["none", "swap", "filler"]:
    mine = tie_experiment(model, my_parts, senders=["0.4"], side="k", donor=donor)
    print(f"{donor:<7} find {(mine['right'] + mine['wrong']).mean():.2f}   choose {(mine['right'] - mine['wrong']).mean():+.2f}   preference {mine['preference'].mean():+.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output (for the example)</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">none    find 0.63   choose +0.39   preference +5.46
swap    find 0.62   choose -0.34   preference -4.61
filler  find 0.63   choose +0.39   preference +5.43</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 5️⃣

- Two explanations of one head can agree that removing it hurts. To tell them apart, we needed an intervention for which they predict *different* things, and that was a swap: a message just as strong, saying something else.
- Swapping head 0.4's message into the keys turns the model's choice around, while the prompt stays the same. So 0.4's message in the keys carries what came before the earlier `A`, and the
  heads' choice follows it. Whether there's a separate step for breaking ties, or just a sum of two matches, the swap doesn't say.
- Head 0.7's message in the keys lets the heads find the earlier `A`s at all. In the queries, the same head's message says what came before the last one.
- Where each head looks was enough to predict which message carries the tie-break at distance 2.
- Scrubbed as a hypothesis of its own, the new story keeps +3.52 of +5.49 logits, and the [1.2] story none.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 6️⃣ How Scrubbing Can Mislead
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The scores led us to a better explanation, and a swap on different prompts backed it up. How much of that depended on choices we made without thinking about them?

## The ruler moves too

Causal scrubbing resamples from the task distribution, here repeated random sequences. What if we had used unrepeated random sequences instead, like the corrupted prompts of [8.4]? An unimportant induction head would then have nothing
to copy, instead of confidently predicting *some other* sequence's tokens. That can change the scrubbed loss. It can also change the random loss, which is one end of the scale. Both places that draw donors look up their function by name,
so we can replace them for a moment.

**Make a prediction first:** when the donors have no repetition, will the [1.2] explanation's *raw* scrubbed loss go up or down? And its loss recovered?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def unrepeated_random_tokens(bos, batch_shape, half_len, generator, device):
    """Random sequences of the same length with no repetition: not the task distribution."""
    toks = t.randint(1000, 10000, (*batch_shape, 2 * half_len + 1), generator=generator)
    toks[..., 0] = bos
    return toks.to(device)


def unrepeated_per_position_resample(tokens, offsets, bos, half_len, generator):
    batch, seq = tokens.shape
    donors = unrepeated_random_tokens(bos, (seq, batch), half_len, generator, tokens.device)
    for j in range(seq):
        for d in offsets:
            if j - d >= 0:
                donors[j, :, j - d] = tokens[:, j - d]
    return donors


def raw_losses(hypotheses: dict) -> dict[str, float]:
    return {name: statistics.mean(scrubbed_loss(tokens, h) for _ in range(N_RESAMPLES)) for name, h in hypotheses.items()}


to_compare = {"everything resampled": {}, "[1.2] explanation": textbook}
task_losses = raw_losses(to_compare)
task_sampler, task_per_position = utils.repeated_random_tokens, per_position_resample
utils.repeated_random_tokens, per_position_resample = unrepeated_random_tokens, unrepeated_per_position_resample
try:
    unrepeated_losses = raw_losses(to_compare)
finally:
    utils.repeated_random_tokens, per_position_resample = task_sampler, task_per_position

original = ANCHORS[0]
print(f"{'':<26} {'raw loss (nats)':^24}   {'loss recovered':^38}")
print(f"{'donors':<26} {'repeated':>11} {'unrepeated':>12}   {'repeated':>9} {'unrepeated':>12} {'same, old scale':>16}")
for name in to_compare:
    task, other = task_losses[name], unrepeated_losses[name]
    task_random, other_random = task_losses["everything resampled"], unrepeated_losses["everything resampled"]
    recovered = [loss_recovered(task, original, task_random), loss_recovered(other, original, other_random), loss_recovered(other, original, task_random)]
    print(f"{name:<26} {task:>11.2f} {other:>12.2f}   {recovered[0]:>9.3f} {recovered[1]:>12.3f} {recovered[2]:>16.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">                               raw loss (nats)                    loss recovered            
donors                        repeated   unrepeated    repeated   unrepeated  same, old scale
everything resampled             14.17        12.82       0.000        0.000            0.124
[1.2] explanation                 8.31         7.97       0.534        0.504            0.566</pre>

</details>

<details>
<summary>Help - how should I interpret this?</summary>

The raw loss goes *down* with unrepeated donors, from 8.31 to 7.97 nats, and the loss recovered *falls* with it, from 0.53 to 0.50. Both are true at once, because the random loss has dropped too, from 14.17 to 12.82: on the old scale,
in the last column, the same run would have recovered 0.57. So resample from the distribution that the behaviour is defined on, and don't compare loss recovered between papers without checking that the anchors are the same.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Looking past the average

Loss recovered is a single number, averaged over every prompt and position. A hypothesis that recovers half of the loss might be equally mediocre everywhere, or right on some positions and
useless on others, and those mean very different things.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - per-position losses

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Implement `per_position_loss(logits, tokens)`, which returns the loss at each induction position, averaged over prompts: a tensor with one entry per position in `POS`. The cell then plots it for the model and for three scrubbed
versions of it.

**Make a prediction first:** the model's loss is highest on the first token of the repeat, and drops from the second one on. Will the loss of the scrubbed [1.2] explanation do the same?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def per_position_loss(logits: Float[Tensor, "batch seq d_vocab"], tokens: Int[Tensor, "batch seq"]) -> Float[Tensor, "position"]:
    """Next-token cross-entropy at each induction position, averaged over prompts."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    logprobs = logits[:, POS].log_softmax(dim=-1)
    return -logprobs.gather(-1, tokens[:, POS.start + 1 : POS.stop + 1, None])[..., 0].mean(0)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_per_position_loss(per_position_loss)
# END HIDE

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

curves = {
    name: sum(per_position_loss(scrubbed_logits(model, tokens, hypothesis, scrub_generator), tokens) for _ in range(N_RESAMPLES)) / N_RESAMPLES
    for name, hypothesis in [("the model", EVERYTHING), ("refined", refined), ("[1.2] explanation", textbook), ("everything resampled", {})]
}
utils.plot_per_position(curves, list(range(POS.start, POS.stop)), "Loss at each induction position under scrubbing")
for name, curve in curves.items():
    print(f"{name:<22} position 21: {curve[0]:5.2f}   positions 22-24: {curve[1:4].mean():5.2f}   last 3 positions: {curve[-3:].mean():5.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/per_position.png" width="650">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">the model              position 21:  5.29   positions 22-24:  3.31   last 3 positions:  2.89
refined                position 21:  6.55   positions 22-24:  4.43   last 3 positions:  4.41
[1.2] explanation      position 21:  6.57   positions 22-24:  7.83   last 3 positions:  8.46
everything resampled   position 21: 13.55   positions 22-24: 13.98   last 3 positions: 14.34</pre>

</details>

**Question - at position 21, the first token of the repeat, the refined hypothesis is no better than the [1.2] explanation. What is special about that position, and what happens to the [1.2] explanation right after it?**

<details>
<summary>Answer</summary>

At position 21 the query is $r_1$, the first token of the repeat. What came before it is the *end* of the first half, while before its earlier occurrence there was only BOS. No context matches there, so knowing the context can't help.
The model itself is at its worst (5.29 nats), and the refined hypothesis (6.55) and the [1.2]
explanation (6.57) aren't far behind. The [1.2] key claim is also as good as true there: the key it needs sits at position 2, with nothing but BOS and $r_1$ before it, so the previous token *is* everything that came before.

One position later there's context to match, and they part ways. The model's loss drops to 3.31 over positions 22 to 24, and the refined hypothesis's to 4.43. The [1.2] explanation's goes *up*, to 7.83, and it's still at 8.46 at the
end. A likely reason is that its donors don't just leave the context out. The query's donor says one thing about it and the key's donor another, and that may count against the right match. That's a guess, and
we can test it. The single score of 0.53 hides all of this.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Do the donors argue with each other?

In a scrubbed run of the [1.2] explanation, the query at position $p$ and the key it should match, at position $p - 19$, come from two independent donors. Both donors have the right current token. But the token before it is random in
each of them, so the two inputs nearly always *disagree* about the context.

If that disagreement is what hurts, we should be able to remove it without making the donors any truer. In the **shared** version below, both donors get the same random token in that place. It's still the wrong one. It just isn't a
different wrong one. The **shuffled** version is the control: the same edit, with a token that was meant for another prompt.

**Make a prediction first:** what will sharing do to the loss at positions 22 to 24? And at position 21, where the earlier occurrence has only BOS in front of it?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

@t.no_grad()
def explanation_curve(context: str, generator: t.Generator) -> Float[Tensor, "position"]:
    """Per-position loss under the [1.2] explanation. `context` picks the token before the match in the keys' donors."""
    draw = lambda: utils.repeated_random_tokens(BOS, tokens.shape[:-1], HALF_LEN, generator, device)
    real, other0, other1 = layer0_outputs(model, tokens), layer0_outputs(model, draw()), layer1_outputs(model, draw())
    resid = model.b_O[0] + model.b_O[1] + sum(real[name] if name == "embed" else other0[name] for name in real)
    resid = resid + sum(other1[:, :, head] for head in range(N_HEADS) if head not in INDUCTION)
    where = t.arange(tokens.shape[1], device=device)
    for head in INDUCTION:
        q_copies, k_copies, v_copies = (per_position_resample(tokens, [offset], BOS, HALF_LEN, generator) for offset in (0, 1, 0))
        if context != "independent":
            for key in range(3, HALF_LEN + 1):  # the key at this position should match the query 19 places later
                query = key + HALF_LEN - 1
                before = q_copies[query, :, query - 1]  # what the query's donor has before its current token
                before = before if context == "shared" else before.roll(1)
                k_copies[key][:, [key - 2, key - 2 + HALF_LEN]] = before[:, None]  # in both halves, so the donor stays a repeated sequence
        inputs = [sender_restricted_input(model, copies, None, generator)[where, :, where].transpose(0, 1) for copies in (q_copies, k_copies, v_copies)]
        resid = resid + head1_forward(model, head, *inputs)
    return per_position_loss(resid @ model.W_U + model.b_U, tokens)


for context in ["independent", "shared", "shuffled"]:
    # the same seeds for all three, so that they only differ by the edit
    draws = t.stack([explanation_curve(context, t.Generator().manual_seed(850 + i)) for i in range(N_RESAMPLES)])  # (resample, position)
    early = draws[:, 1:4].mean(1)
    print(f"{context:<12} position 21: {draws[:, 0].mean():5.2f}   positions 22-24: {early.mean():5.2f} ± {early.std():.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">independent  position 21:  6.53   positions 22-24:  7.91 ± 0.18
shared       position 21:  6.53   positions 22-24:  4.97 ± 0.16
shuffled     position 21:  6.53   positions 22-24:  7.85 ± 0.13</pre>

</details>

<details>
<summary>Answer</summary>

Sharing brings the loss at positions 22 to 24 down from 7.91 to 4.97 nats, and the shuffled control leaves it about where it was (7.85). At position 21 nothing changes, because there's no context to share.

So a good part of the damage came from the donors contradicting each other. A wrong context that both sides agree on helps the model find the match, almost as if it were the right one. This is worth knowing when you read a low score:
the [1.2] explanation is wrong to say that the context doesn't matter, and with independent donors it pays for that twice. The right context is gone, and a contradiction has taken its place. The contradiction costs more: the loss at
positions 22 to 24 is higher than at position 21, where there's nothing to agree or disagree about.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What we claimed, and what each claim rests on

Here is every claim of this lesson next to the experiment behind it. For each one, ask what result would have made us drop it.

| claim | the experiment | what we saw |
| --- | --- | --- |
| The model uses the token before `A` to choose between two earlier `A`s. | counterbalanced tie prompts, with a filler control (1️⃣) | the preference swings by 5.54 logits, the control by +0.12 |
| It needs the earlier `A`s for that. The context alone does very little. | the same prompts without the two earlier `A`s (1️⃣) | 0.34 of the 5.54 logits are left |
| Heads 1.4 and 1.10 do most of the induction. | resample the output of every other head (3️⃣) | 0.94 of the loss recovered |
| Their queries and keys carry a few tokens of context, their values one token. | per-position donors, wrong claims as controls, fresh prompts (4️⃣) | 0.87 and 0.92, against 0.53 for the [1.2] explanation and 0.12 or less for the controls |
| 0.7's message in the keys finds the earlier `A`s. | remove one message (5️⃣) | attention on the two followers falls from 0.66 to 0.03 |
| 0.4's message in the keys carries what tells them apart. | swap that one message, with a filler control (5️⃣) | the choice turns around: +0.39 becomes −0.34 |
| What a head can say follows from where it looks. | shares at distance 1 and 2, predicted from the offsets (5️⃣) | 0.7 drops out of the queries at distance 2: 0.55 becomes 0.00 |

A high loss recovered means that the behaviour you measured survives every replacement that the hypothesis says is harmless, on average over the task distribution. It does not mean:

- **That it's the only such hypothesis.** A vaguer hypothesis makes fewer claims and resamples less, so it usually scores at least as well: the hypothesis that claims nothing scores exactly 1. Compare hypotheses at matched specificity,
  and prefer the most specific one that still scores well.
- **That it's complete.** The refined hypothesis comes close to "only the induction heads", but that one doesn't reach 1 either: a few percent of the model's induction performance comes from elsewhere.
- **That every example is explained.** The score is an average of losses. Resampling can make some predictions better and others worse, and these can cancel. The causal scrubbing authors recommend also checking the *distribution* of losses.
- **That you know the mechanism.** Scrubbing tests equivalence claims ("any input with the same tokens at these positions will do"), not how the model uses those tokens. The ladder told us that a few tokens of context matter. It took
  the swap to tell us that the choice between two places follows one head's message, and the swap doesn't say whether there's a separate step that makes the choice.

The authors of causal scrubbing met the same problem. On induction in another two-layer model, with real text, the simple explanation [recovered 35% of the loss](https://www.alignmentforum.org/posts/j6s9H9SHrEhEfuJnq/causal-scrubbing-results-on-induction-heads).
One of their repairs was the one you found: let the queries and keys depend on the last few tokens instead of one. "The query is the current token" sounds so harmless that it's easy to forget to test it.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - write a hypothesis

Write your own hypothesis about the repeated sequences and score it. Some ideas:

- Does head 1.10's query need as much context as 1.4's? Start from `my_hypothesis = induction_hypothesis()` and give the two heads different claims: `my_hypothesis[(4, "q")]` and `my_hypothesis[(10, "q")]`.
- Combine claims about senders and positions, as in the example: "the keys carry the tokens 1 to 3 back, and they get them only from heads 0.4 and 0.7".
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

my_hypothesis = induction_hypothesis(q=Claim(offsets=[0, 1, 2]), k=Claim(senders=["0.4", "0.7"], offsets=[1, 2, 3]), v=Claim(offsets=[0]))
mean, std = score(my_hypothesis)
print(f"my hypothesis: loss recovered {mean:.3f} ± {std:.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output (for the example hypothesis)</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">my hypothesis: loss recovered 0.816 ± 0.004</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 6️⃣

- The resampling distribution is part of the test, and it moves the scale as well as the loss. Raw loss and loss recovered can go in opposite directions.
- Averages hide structure: the [1.2] explanation does nearly as well as the model on the first token of the repeat, and gets worse exactly where the model gets better.
- A high score shows that a hypothesis captures what the model uses, at the level of detail it states. It doesn't show that the hypothesis is unique or complete, that every example is explained, or which mechanism implements it.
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
You've scored hypotheses on a toy and on a two-layer model, found an explanation that patching had missed, and swapped one head's message to test it. We ran five more experiments, changing one thing each time, and we haven't shown you
any of them. Before you see them, predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you understand a system, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a
failure.
It's the most useful thing that can happen in this lesson, because it shows you which part of your picture is off.

**How it works.**

1. Each question shows its change as a diff against a call you ran in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result from this lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model would have said.

**Difficulty** says how far a question takes you from what you ran:

- **Easy** means something you built, used on a case it was designed for.
- **Medium** means one knob turned beyond the range you ran.
- **Hard** means a regime you never saw, or a number rather than a direction.

**Scoring.** The right interval gives full points, and any other nothing. The score is for you: it isn't saved or sent anywhere. Expect to get around half.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this quiz.
> ```

**The measures.** Questions 1 and 5 are about **loss recovered**, on the toy of 2️⃣ and on the 64 repeated sequences of 3️⃣, averaged over 5 resamples. Questions 2, 3 and 4 are about the 128 tie prompts of 1️⃣ and 5️⃣, at distance 1.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. A clamped sum &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** "The output depends on $s$ only through its parity" recovered 1.00, and "only through $a$" recovered 0.04.

**This question changes.** The hypothesis says the output depends on $s = a + b$ only through $\min(s, 9)$: all sums of 9 or more are interchangeable. ($d$ is resampled at random, as before.)

```diff
- PARITY_OF_SUM = lambda rows: (rows[:, 0] + rows[:, 1]) % 2
+ CLAMPED_SUM = lambda rows: (rows[:, 0] + rows[:, 1]).clamp(max=9)
```

The loss recovered is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.1 | 0.1 to 0.3 | 0.3 to 0.6 | 0.6 to 0.85 | 0.85 or more |

## Q2. Everyone but 0.4 &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 2 points

**From the lesson.** At distance 1, swapping head 0.4's message into the keys turned the preference around, and so did swapping the messages of all 13 senders at once.

**This question changes.** You swap the messages of the *other* 12 senders into the keys, all at once, and leave 0.4 alone.

```diff
- tie_experiment(model, parts, ["0.4"], "k", "swap")
+ tie_experiment(model, parts, [sender for sender in SENDERS if sender != "0.4"], "k", "swap")
```

The preference for the right token, divided by the preference of the unpatched model, is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below −0.5 | −0.5 to 0 | 0 to 0.3 | 0.3 to 0.6 | 0.6 or more |

## Q3. One head, swapped on both sides &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** At distance 1, swapping head 0.4's message into the keys turned the preference around. Swapping it into the queries weakened the preference, without turning it around.

**This question changes.** You swap 0.4's message into the keys *and* into the queries, in the same run.

```diff
- patched_run(model, tokens, k_donors={"0.4": chunks_exchanged})
+ patched_run(model, tokens, k_donors={"0.4": chunks_exchanged}, q_donors={"0.4": other_ending})
```

The preference for the right token, divided by the preference of the unpatched model, is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below −0.5 | −0.5 to 0 | 0 to 0.5 | 0.5 to 0.9 | 0.9 or more |

## Q4. One earlier A &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** With both earlier `A`s in place, a prompt that ends in `Y A` made the model prefer `C` over `B`. With neither of them, almost nothing was left.

**This question changes.** Only the `A` before `C` is replaced by a new token, `D`. The prompt ends in `Y A`, and `Y` still stands two places before `C`. The only `A` left to match is the one before `B`.

```diff
- X A B  · · · ·  Y A C  · · · ·  Y A
+ X A B  · · · ·  Y D C  · · · ·  Y A
```

The preference for `C` over `B` on these prompts, divided by the same preference in 1️⃣, is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below −0.5 | −0.5 to 0 | 0 to 0.3 | 0.3 to 0.6 | 0.6 or more |

## Q5. Head 0.4, where there's no tie &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** On the repeated sequences, "only the induction heads" recovered 0.94. Almost none of these prompts contain a token twice within a half.

**This question changes.** The queries and the keys of the induction heads now read every sender *except* head 0.4, whose message comes from a donor.

```diff
- induction_hypothesis()
+ without_04 = Claim(senders=[sender for sender in SENDERS if sender != "0.4"])
+ induction_hypothesis(q=without_04, k=without_04)
```

The loss recovered is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.2 | 0.2 to 0.4 | 0.4 to 0.55 | 0.55 to 0.8 | 0.8 or more |

## Your answers

Fill in the cell below, every answer and one sentence of reasoning for each, before you open any Reveal. Then run it, and the cell after it gives the key and your score.

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

my_answers = {
    "Q1": "",  # "a" to "e"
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
# ! TAGS: [main]

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz

quiz = Quiz(
    {
        "Q1": Interval("c", points=2),
        "Q2": Interval("e", points=2),
        "Q3": Interval("b", points=3),
        "Q4": Interval("a", points=3),
        "Q5": Interval("d", points=3),
    }
)
quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1: a clamped sum</summary>

| hypothesis | loss recovered |
| --- | --- |
| $s$ only via its parity (2️⃣) | 1.00 |
| $s$ only via $\min(s, 9)$ | 0.47 ± 0.01 |
| $s$ only via $a$ (2️⃣) | 0.04 |

**Answer: c.** 46% of the inputs have $s < 9$. Their donor has exactly the same sum, so the output is right. All the others get a random sum of 9 or more, and its parity is right only about half the time.

**The mental model.** A hypothesis recovers the loss on the inputs for which its equivalence keeps what the output needs. Here the output needs the parity, and the clamp keeps it on a bit less than half of the inputs.

If you chose a, you treated a lossy claim as a failed one, like "$s$ only via $a$". If you chose d or e, look at the distribution of $a + b$ again: 9 is its *peak*, not its tail.
</details>

<details>
<summary>Reveal - Q2: everyone but 0.4</summary>

| messages into the keys swapped | preference for the right token |
| --- | --- |
| none (the model) | +5.54 logits |
| 0.4 (5️⃣) | −4.68 |
| the other 12 | +4.75, which is 0.86 of the model's, 95% interval [0.84, 0.88] |

**Answer: e.** Twelve of the thirteen messages now say the opposite, and the model hardly notices.

**The mental model.** What counts is which message contains the answer, not how many messages there are. In the keys, `X` is two tokens back, and of the layer-0 heads that look there, 0.4 is the one whose message moves the
induction heads. The share map gave you a hint: 0.4 alone has a share of 0.92, close to the 1 of all 13 together. It's only a hint, because shares don't have to add up. This run is what shows it.

If you chose a or b, you may have counted heads. If you chose c or d, you expected several heads to share the job, as 0.7 and 0.4 do in the *queries*.
</details>

<details>
<summary>Reveal - Q3: one head, swapped on both sides</summary>

| 0.4's message swapped | preference for the right token |
| --- | --- |
| nowhere (the model) | +5.54 logits |
| into the keys (5️⃣) | −4.68 |
| into the keys and into the queries | −1.22, which is −0.22 of the model's, 95% interval [−0.26, −0.18] |

**Answer: b.** The model still goes for the wrong token, but only weakly.

**The mental model.** The tie is broken by a *match* between a query and a key. When both of them have been told the opposite, they agree again: two lies cancel. That happens for the part of the query that comes from 0.4. But at
distance 1, most of what the query knows about `X` comes from 0.7, and you
didn't touch that part. It still tells the truth, so it matches the wrong key. The two parts pull in opposite directions, and the larger one wins.

If you chose a, you let the swap in the keys decide everything, as if the queries didn't matter. If you chose d or e, you let the two swaps cancel completely, as they would if 0.4 were the only head that tells the queries about `X`.
You can try that at the end of this quiz, at distance 2.
</details>

<details>
<summary>Reveal - Q4: one earlier A</summary>

| earlier `A`s | preference for `C` over `B`, after `Y A` |
| --- | --- |
| both (1️⃣) | +5.03 logits |
| only the one before `B` | −5.55, which is −1.10 of it, 95% interval [−1.42, −0.84] |

**Answer: a.** The model goes for `B`, about as firmly as it went for `C` before, although the prompt ends in `Y A` and it was `C` that came after a `Y`.

**The mental model.** The two matches don't weigh the same. A position that follows an `A` has a chance against BOS, whatever came before that `A`. A position that only has the right context hardly has one: you saw that in 1️⃣, without
any earlier `A`, and in 5️⃣, without 0.7's message. So with a single `A` left there's nothing to choose between, and the context can't bring `C` back.

If you chose e, you let the context decide on its own, as the shortcut in 1️⃣ would. It would score 1.00 here. If you chose b, c or d, you expected the match on `A` and the match on the context to pull about equally hard.
</details>

<details>
<summary>Reveal - Q5: head 0.4, where there's no tie</summary>

| hypothesis | loss recovered |
| --- | --- |
| the queries and keys read every sender (3️⃣) | 0.94 |
| every sender but 0.4 | 0.63 ± 0.01 |
| the [1.2] circuit (3️⃣) | 0.33 |

**Answer: d.** 0.4's message is worth about 0.3 of loss recovered, on prompts where there's nothing to choose between.

**The mental model.** The clue was in the plane of 5️⃣. *Removing* 0.4 from the keys didn't only take away the choice. It also cost some of the attention on the two `A`s (0.46, from 0.66), and that attention went to BOS. A key that
matches in what came before `A` as well as in `A` itself gets a higher score, and even without a rival `A`, there's always
one competitor: BOS. So the message that breaks ties also makes an ordinary match more certain. That speaks for the sum
of 5️⃣, and against a step that does nothing but break ties. 4️⃣ showed the same thing from the other side: context was worth a lot on prompts that had no ties.

If you chose e, you took "0.4 chooses between two places" to be all that 0.4 does. That's a fair reading of the swap, and it's why a claim about one task shouldn't be carried over to another without a test. If you chose a or b, you
expected the heads to be lost without 0.4, but that's what happens without 0.7.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What this quiz tested

- **Reading a hypothesis as an equivalence** (Q1). The score of a claim follows from what its donors keep and what they lose, not from how close the claim sounds to the truth.
- **Reasoning about a mechanism instead of recalling a score** (Q2, Q3, Q4). All three follow from the same picture: a query and a key that match on `A` and on what came before it, with messages from two heads. If you got one of them
  wrong, draw the two messages for the query and for the key, and redo the prediction.
- **Taking an explanation back to where it started** (Q5). We learned what 0.4 does on prompts with a tie, and asked what that means for prompts without one.

## The runs behind this quiz

Every number in the reveals above comes from the next cell, which reuses the toy, the model and the functions of this lesson. You don't need to run it.
It's here so that you can check any answer, and so that the quiz can never drift from the code: the cell ends by checking that the answers written in the key above are still the ones these runs produce.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

EDGES = {"Q1": [0.1, 0.3, 0.6, 0.85], "Q2": [-0.5, 0, 0.3, 0.6], "Q3": [-0.5, 0, 0.5, 0.9], "Q4": [-0.5, 0, 0.3, 0.6], "Q5": [0.2, 0.4, 0.55, 0.8]}

# Q1: the toy
CLAMPED_SUM = lambda rows: (rows[:, 0] + rows[:, 1]).clamp(max=9)
q1_runs = [
    loss_recovered(scrubbed_toy_loss(toy_x, resample(CLAMPED_SUM), resample(NO_CONSTRAINT)), toy_original, toy_random) for _ in range(5)
]

# Q3: 0.4's message into the keys comes from the prompt with X and Y exchanged, and into the queries from the prompt with the other ending
def swap_both_sides(parts: utils.TieParts) -> Tensor:
    preference, rows = 0, t.arange(len(parts), device=parts.a.device)
    for b_first in (True, False):
        pos_x, pos_y = (pos - 1 - parts.distance for pos in utils.follower_positions(parts, b_first))
        for ends_with_x in (True, False):
            prompts, other_ending = (utils.tie_prompt(parts, b_first, ending) for ending in (ends_with_x, not ends_with_x))
            exchanged = prompts.clone()
            exchanged[:, pos_x], exchanged[:, pos_y] = prompts[:, pos_y], prompts[:, pos_x]
            logits, _ = patched_run(model, prompts, q_donors={"0.4": other_ending}, k_donors={"0.4": exchanged})
            sign = 1 if ends_with_x else -1
            preference = preference + sign * (logits[rows, parts.b] - logits[rows, parts.c]) / 4
    return preference


# Q4: the A before C becomes a new token, and the A before B stays
with t.no_grad():
    one_a = tie_preference(lambda prompts: model(replace_before(prompts, parts.c, new_tokens.c)), parts)

others = [sender for sender in SENDERS if sender != "0.4"]
without_04 = Claim(senders=others)
ratio = lambda new, old: new.mean(-1) / old.mean(-1)
intact, both_swapped = runs["the model"]["preference"], swap_both_sides(parts)
others_swapped = tie_experiment(model, parts, others, "k", "swap")["preference"]
results = {
    "Q1": (statistics.mean(q1_runs), statistics.stdev(q1_runs)),
    "Q2": (ratio(others_swapped, intact).item(), utils.bootstrap_ci(ratio, others_swapped, intact)),
    "Q3": (ratio(both_swapped, intact).item(), utils.bootstrap_ci(ratio, both_swapped, intact)),
    "Q4": (ratio(one_a[1], preference[1]).item(), utils.bootstrap_ci(ratio, one_a[1], preference[1])),  # both are B minus C, so the sign cancels
    "Q5": score(induction_hypothesis(q=without_04, k=without_04)),
}
print(f"Q1: s only via min(s, 9): loss recovered {results['Q1'][0]:.3f} ± {results['Q1'][1]:.3f} (inputs with s < 9: {(nodes['s'] < 9).float().mean():.0%})")
print(f"Q2: everyone but 0.4 swapped into the keys: {others_swapped.mean():+.2f} logits, {results['Q2'][0]:+.2f} of the model's, 95% interval [{results['Q2'][1][0]:+.2f}, {results['Q2'][1][1]:+.2f}]")
print(f"Q3: 0.4 swapped on both sides: {both_swapped.mean():+.2f} logits, {results['Q3'][0]:+.2f} of the model's, 95% interval [{results['Q3'][1][0]:+.2f}, {results['Q3'][1][1]:+.2f}]")
print(f"Q4: only the A before B: preference for C {-one_a[1].mean():+.2f} logits after Y A, {results['Q4'][0]:+.2f} of 1️⃣'s, 95% interval [{results['Q4'][1][0]:+.2f}, {results['Q4'][1][1]:+.2f}]")
print(f"Q5: q and k read every sender but 0.4: loss recovered {results['Q5'][0]:.3f} ± {results['Q5'][1]:.3f}")

fig, axes = plt.subplots(1, 5, figsize=(13, 3.6))
titles = ["Q1: clamped sum", "Q2: all but 0.4 swapped", "Q3: 0.4 swapped twice", "Q4: one earlier A", "Q5: without 0.4"]
for ax, (name, (value, spread)), title in zip(axes, results.items(), titles):
    low, high = spread if isinstance(spread, tuple) else (value - spread, value + spread)
    bounds = [-1.5 if name in ("Q2", "Q3", "Q4") else 0.0, *EDGES[name], 1.05]
    for i, (bottom, top) in enumerate(zip(bounds, bounds[1:])):
        ax.axhspan(bottom, top, color="tab:blue", alpha=0.18 if i % 2 else 0.06)
        ax.text(0.93, (bottom + top) / 2, "abcde"[i], ha="center", va="center", color="gray")
    ax.errorbar([0.5], [value], yerr=[[value - low], [high - value]], marker="o", capsize=5, color="tab:red")
    ax.annotate(f"{value:.2f}", (0.5, value), textcoords="offset points", xytext=(9, 4), fontsize=9)
    ax.set(xlim=(0, 1), ylim=(bounds[0], bounds[-1]), xticks=[], title=title)
    ax.set_ylabel("loss recovered" if name in ("Q1", "Q5") else "relative to the model")
plt.tight_layout()
plt.show()

# the written key must still be what these runs produce
for name, (value, _) in results.items():
    letter = "abcde"[sum(value >= edge for edge in EDGES[name])]
    assert letter == quiz.questions[name].key, f"{name} key has drifted: {value:.3f} is in interval {letter}"
print("The written key matches these runs.")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/quiz_runs.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Q1: s only via min(s, 9): loss recovered 0.471 ± 0.015 (inputs with s &lt; 9: 46%)
Q2: everyone but 0.4 swapped into the keys: +4.75 logits, +0.86 of the model's, 95% interval [+0.84, +0.88]
Q3: 0.4 swapped on both sides: -1.22 logits, -0.22 of the model's, 95% interval [-0.26, -0.18]
Q4: only the A before B: preference for C -5.55 logits after Y A, -1.10 of 1️⃣'s, 95% interval [-1.42, -0.84]
Q5: q and k read every sender but 0.4: loss recovered 0.631 ± 0.007
The written key matches these runs.</pre>

</details>

<details>
<summary>Help - how should I read this figure?</summary>

One panel per question. The shaded bands are the five answer intervals, a at the bottom to e at the top, and the red dot is what our run gave. The bars are the standard deviation over resamples in Questions 1 and 5, and a 95% interval
over sets of tokens in Questions 2, 3 and 4. A dot close to the edge of its
band would make for an unfair question, so look for that first.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - reproduce one result

Pick the question that surprised you most, and change it a little. For Question 3, for example, run the same double swap at distance 2. There, 0.7's message in the queries no longer says anything about `X` (5️⃣), and 0.4 has to tell
the queries and the keys on its own. What should two swaps do then?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

far_parts = utils.random_tie_parts(N_TIES, BOS, t.Generator().manual_seed(302), device, distance=2)
far_intact, far_swapped = tie_experiment(model, far_parts, [], "k", "none")["preference"], swap_both_sides(far_parts)
low, high = utils.bootstrap_ci(ratio, far_swapped, far_intact)
print(f"distance 2, 0.4 swapped on both sides: {far_swapped.mean():+.2f} logits, against {far_intact.mean():+.2f} for the model")
print(f"that's {ratio(far_swapped, far_intact):+.2f} of it, 95% interval [{low:+.2f}, {high:+.2f}]")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output (for the example)</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">distance 2, 0.4 swapped on both sides: +2.45 logits, against +2.77 for the model
that's +0.88 of it, 95% interval [+0.82, +0.95]</pre>

</details>

Here the two lies do almost cancel. The query and the key are both wrong about `X` and `Y`, and nobody is left to contradict them.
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
## What this lesson doesn't show

- **One model and one task.** Everything here is one two-layer attention-only model on random tokens. A model with MLPs, or text with structure, would need hypotheses about more than heads.
- **What 0.4's message looks like inside.** We showed what it does, by swapping it. We didn't read it. You could project the message onto the query and key directions of 1.4 and 1.10, and check whether the two directions line up the
  way [1.2]'s composition scores suggest.
- **Every example.** Our numbers are averages over prompts, with intervals over prompts. In 1️⃣ you saw how much single prompts differ.
- **Shortcuts in the scrubbing.** The senders a claim leaves out share one donor, and the layer-0 heads have no claims of their own (see below).
- **No test against a known answer.** The toy has one, but nobody knows the transformer's true mechanism. In [8.8] you'll compile a transformer whose circuit is known by construction, and test the methods that *discover* circuits on
  it. That lesson doesn't scrub it, so here is an open exercise for afterwards: write its circuit as a hypothesis with this lesson's `Claim`s, then a second hypothesis with one wrong edge. Does the loss recovered tell the two apart?

## Full treeification

We took two shortcuts. All the senders that a claim leaves out share *one* donor, and the layer-0 heads are always computed on whatever input their reader was given, with no
claims of their own. Full causal scrubbing gives every path through the model its own input: each unclaimed sender gets an independent donor, and claims can be made about
layer-0 heads' inputs too ("0.7's output at position $j$ depends only on token $j - 1$"). Generalise `sender_restricted_input` to draw an independent donor per sender, and add
claims about layer-0 inputs. Does anything change for the hypotheses in this section? How much more compute does it need?

## Scrubbing the IOI circuit

Wang et al. tested their IOI circuit in GPT-2 small by replacing everything outside it with its mean. Scrubbing asks for more, because a hypothesis also says what each head *reads*. Using the
GPT-2 edge graph from [8.2] and [8.4], implement scrubbing at the level of heads for IOI (the task distribution is IOI prompts with random names), and score the circuit. Which claims fail?

## Scrubbing versus interchange interventions

The swap of 5️⃣ is an **interchange intervention**, the tool of causal abstraction (Geiger et al.), which you'll meet in [11.3]. Scrubbing and interchange interventions both replace activations with
their values on other inputs. The main differences are that scrubbing picks inputs that a hypothesis says are *equivalent*, and scores a whole hypothesis with one
number, while an interchange intervention picks an input that differs in one high-level variable, and asks whether the output changes the way that variable says it should. Read section 4 of Geiger et al. (2023) and write
down the scrubbing version of one of their experiments.

## Further reading

- Chan, Garriga-Alonso, Goldowsky-Dill, Greenblatt, Nitishinskaya, Radhakrishnan, Shlegeris & Thomas (2022),
  [*Causal Scrubbing: a method for rigorously testing interpretability hypotheses*](https://www.alignmentforum.org/posts/JvZhhzycHu2Yd57RN/causal-scrubbing-a-method-for-rigorously-testing).
  The original writeup, with the formal algorithm, and the
  [results on induction and paren-balancing](https://www.alignmentforum.org/posts/j6s9H9SHrEhEfuJnq/causal-scrubbing-results-on-induction-heads).
- Wang, Variengien, Conmy, Shlegeris & Steinhardt (2022), [*Interpretability in the Wild*](https://arxiv.org/abs/2211.00593). The IOI circuit, and the mean-ablation tests it passed.
- Geiger, Wu, Lu, Rozner, Kreiss, Icard, Goodman & Potts (2023), [*Causal Abstraction for Faithful Model Interpretation*](https://arxiv.org/abs/2301.04709). The causal-abstraction view of the same idea.
- Miller, Chughtai & Saunders (2024), [*Transformer Circuit Faithfulness Metrics Are Not Robust*](https://arxiv.org/abs/2407.08734). On how much evaluation choices (like the resampling distribution in 6️⃣) move the numbers.
'''
